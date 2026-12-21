//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: orthogonal.cc
// Copyright (C) 2018 Quantum Simulation Technologies, Inc.
//
// Author: Jae Woo Park <jwpk1201@northwestern.edu>
// Maintainer: QSimulate
//
// This file is part of the BAGEL package.
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <http://www.gnu.org/licenses/>.
//

#include <bagel_config.h>
#ifdef COMPILE_SMITH

#include <numeric>
#include <cstdlib>
#include <mutex>
#include <string>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef HAVE_MKL_H
#include "mkl_service.h"
#endif
#include <src/util/parallel/resources.h>
#include <src/util/parallel/thread_budget.h>
#include <src/smith/moint.h>
#include <src/smith/orthogonal.h>
#include <src/smith/smith_opt_config.h>
#include <src/smith/caspt2/smith_opt_runtime.h>
#include <src/smith/caspt2/denominator_view.h>

using namespace std;
using namespace bagel;
using namespace bagel::SMITH;

namespace {
bool parallel_ortho_enabled() {
  return ::bagel::smith_opt::active_config().parallel_ortho_diag;
}

bool ortho_fast_kernels_enabled() {
  const bool enabled = ::bagel::smith_opt::active_config().ortho_fast_kernels;
  if (enabled) {
    static std::once_flag announced;
    std::call_once(announced, []() {
      std::cout << "ORTHO_FAST_KERNELS active (streaming_print_conv, zero_alloc_to_red_orth)" << std::endl;
    });
  }
  return enabled;
}

bool ortho_solver_mem_opt_enabled() {
  return ::bagel::smith_opt::active_config().solver_mem_opt;
}

struct OrthoWorkspace {
  std::vector<double> b0;
  std::vector<double> b1;
  std::vector<double> b2;
  double* buf0(size_t n) { if (b0.size() < n) b0.resize(n); return b0.data(); }
  double* buf1(size_t n) { if (b1.size() < n) b1.resize(n); return b1.data(); }
  double* buf2(size_t n) { if (b2.size() < n) b2.resize(n); return b2.data(); }
};

inline void scale_block_by_dview(
    const int iext, const CASPT2::DenominatorView& dview, const int istate,
    const size_t o0, const size_t n0, const size_t o1, const size_t n1,
    const size_t o2, const size_t n2, const size_t o3, const size_t n3,
    double* data) {
  const double* eig = dview.eig_ptr();
  const double e0val = dview.e0(istate);
  const double* pp = (iext == Excitations::aibj) ? nullptr : dview.phi_ptr(istate, iext);
  size_t pos = 0;
  for (size_t k3 = 0; k3 < n3; ++k3)
    for (size_t k2 = 0; k2 < n2; ++k2)
      for (size_t k1 = 0; k1 < n1; ++k1) {
        const double eo = CASPT2::DenominatorView::outer_energy(iext, e0val, eig, o1 + k1, o2 + k2, o3 + k3);
        if (iext == Excitations::aibj) {
          for (size_t k0 = 0; k0 < n0; ++k0)
            data[pos++] *= (eo - eig[o0 + k0]);
        } else {
          for (size_t k0 = 0; k0 < n0; ++k0)
            data[pos++] *= (eo + pp[o0 + k0]);
        }
      }
}

template<typename... Args>
inline size_t block_offset(const Tensor_<double>& t, const Args&... idx) {
  return std::get<1>(t.storage_window().locate(generate_hash_key(idx...)));
}

inline double apply_denom_update_panel(
    const bool overwrite,
    const bool compute_norm,
    const bool is_imag,
    const double shift,
    const double shift2,
    const CASPT2::DenominatorView* dview,
    const int istate,
    const bool sssr,
    const int nstates,
    const MultiTensor_<double>& rmt,
    const MultiTensor_<double>* dmt,
    MultiTensor_<double>& amp) {
  const int nth = ::bagel::thread_budget::worker_threads();
  constexpr size_t panel = 4096;
  double sum2 = 0.0;
  if (overwrite) {
    for (size_t s = 0; s < amp.nref(); ++s)
      amp.fac(s) = 0.0;
  } else if (compute_norm) {
    for (size_t s = 0; s < amp.nref(); ++s)
      sum2 += amp.fac(s) * amp.fac(s);
  }

  auto run_sector = [&](const int iext, const int pos) {
    const auto rtensor = rmt.at(pos);
    const auto dst = amp.at(pos);
    if (!rtensor || !dst) return;
    const auto dtensor = dview ? nullptr : dmt->at(pos);
    if (dview) {
      RMAWindow<double>::visit_local(
          {&rtensor->storage_window()}, {&dst->storage_window()},
          [&](size_t n, const vector<const double*>& in, const vector<double*>& outp) {
            if (!n) return;
            const double* rp = in[0];
            double* op = outp[0];
            const size_t np = 1 + (n - 1) / panel;
            vector<double> partial(compute_norm ? np : 0, 0.0);
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(np >= 2 && nth > 1)
#endif
            for (size_t p = 0; p < np; ++p) {
              const size_t beg = p * panel;
              const size_t len = min<size_t>(panel, n - beg);
              double d_panel[panel];
              dview->fill_panel(istate, iext, beg, len, d_panel);
              double loc = 0.0;
              if (is_imag) {
                if (overwrite) {
#ifdef _OPENMP
                  #pragma omp simd reduction(+:loc)
#endif
                  for (size_t j = 0; j < len; ++j) {
                    const double dv = d_panel[j];
                    const double val = rp[beg + j] * (-(1.0 / (dv * dv + shift2)));
                    op[beg + j] = val;
                    if (compute_norm) loc += val * val;
                  }
                } else {
#ifdef _OPENMP
                  #pragma omp simd reduction(+:loc)
#endif
                  for (size_t j = 0; j < len; ++j) {
                    const double dv = d_panel[j];
                    const double val = op[beg + j] + rp[beg + j] * (-(1.0 / (dv * dv + shift2)));
                    op[beg + j] = val;
                    if (compute_norm) loc += val * val;
                  }
                }
              } else {
                if (overwrite) {
#ifdef _OPENMP
                  #pragma omp simd reduction(+:loc)
#endif
                  for (size_t j = 0; j < len; ++j) {
                    const double val = rp[beg + j] * (-(1.0 / (d_panel[j] + shift)));
                    op[beg + j] = val;
                    if (compute_norm) loc += val * val;
                  }
                } else {
#ifdef _OPENMP
                  #pragma omp simd reduction(+:loc)
#endif
                  for (size_t j = 0; j < len; ++j) {
                    const double val = op[beg + j] + rp[beg + j] * (-(1.0 / (d_panel[j] + shift)));
                    op[beg + j] = val;
                    if (compute_norm) loc += val * val;
                  }
                }
              }
              if (compute_norm) partial[p] = loc;
            }
            if (compute_norm) {
              for (size_t p = 0; p < np; ++p) sum2 += partial[p];
            }
          });
    } else {
      RMAWindow<double>::visit_local(
          {&rtensor->storage_window(), &dtensor->storage_window()}, {&dst->storage_window()},
          [&](size_t n, const vector<const double*>& in, const vector<double*>& outp) {
            if (!n) return;
            const double* rp = in[0];
            const double* dp = in[1];
            double* op = outp[0];
            if (!compute_norm) {
              if (is_imag) {
                if (overwrite) {
#ifdef _OPENMP
                  #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(n >= 16384 && nth > 1)
#endif
                  for (size_t j = 0; j < n; ++j)
                    op[j] = rp[j] * (-(1.0 / (dp[j] * dp[j] + shift2)));
                } else {
#ifdef _OPENMP
                  #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(n >= 16384 && nth > 1)
#endif
                  for (size_t j = 0; j < n; ++j)
                    op[j] += rp[j] * (-(1.0 / (dp[j] * dp[j] + shift2)));
                }
              } else {
                if (overwrite) {
#ifdef _OPENMP
                  #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(n >= 16384 && nth > 1)
#endif
                  for (size_t j = 0; j < n; ++j)
                    op[j] = rp[j] * (-(1.0 / (dp[j] + shift)));
                } else {
#ifdef _OPENMP
                  #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(n >= 16384 && nth > 1)
#endif
                  for (size_t j = 0; j < n; ++j)
                    op[j] += rp[j] * (-(1.0 / (dp[j] + shift)));
                }
              }
            } else {
              const size_t np = 1 + (n - 1) / panel;
              vector<double> partial(np, 0.0);
#ifdef _OPENMP
              #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(np >= 2 && nth > 1)
#endif
              for (size_t p = 0; p < np; ++p) {
                const size_t beg = p * panel;
                const size_t len = min<size_t>(panel, n - beg);
                double loc = 0.0;
                if (is_imag) {
#ifdef _OPENMP
                  #pragma omp simd reduction(+:loc)
#endif
                  for (size_t j = 0; j < len; ++j) {
                    const double val = overwrite
                        ? (rp[beg + j] * (-(1.0 / (dp[beg + j] * dp[beg + j] + shift2))))
                        : (op[beg + j] + rp[beg + j] * (-(1.0 / (dp[beg + j] * dp[beg + j] + shift2))));
                    op[beg + j] = val;
                    loc += val * val;
                  }
                } else {
#ifdef _OPENMP
                  #pragma omp simd reduction(+:loc)
#endif
                  for (size_t j = 0; j < len; ++j) {
                    const double val = overwrite
                        ? (rp[beg + j] * (-(1.0 / (dp[beg + j] + shift))))
                        : (op[beg + j] + rp[beg + j] * (-(1.0 / (dp[beg + j] + shift))));
                    op[beg + j] = val;
                    loc += val * val;
                  }
                }
                partial[p] = loc;
              }
              for (size_t p = 0; p < np; ++p) sum2 += partial[p];
            }
          });
    }
  };

  for (int iext = Excitations::arbs; iext != Excitations::aibj; ++iext)
    run_sector(iext, iext);
  for (int ist = 0; ist != nstates; ++ist) {
    if (!sssr || ist == istate) {
      const int pos = Excitations::aibj + (sssr ? 0 : ist);
      run_sector(Excitations::aibj, pos);
    }
  }
  return compute_norm ? std::sqrt(sum2) : 0.0;
}

template<class Fn>
void run_parallel_tiles(size_t count, Fn&& fn) {
  const int nth = ::bagel::thread_budget::worker_threads();
#ifdef _OPENMP
  if (nth > 1 && count >= 4) {
    #pragma omp parallel num_threads(nth) proc_bind(close)
    {
      ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(1);
      #pragma omp for schedule(dynamic, 1)
      for (size_t idx = 0; idx < count; ++idx)
        fn(idx);
    }
    return;
  }
#endif
  for (size_t idx = 0; idx < count; ++idx)
    fn(idx);
}

template<class Fn>
void run_parallel_tiles_ws(size_t count, Fn&& fn) {
  const int nth = ::bagel::thread_budget::worker_threads();
#ifdef _OPENMP
  if (nth > 1 && count >= 4) {
    #pragma omp parallel num_threads(nth) proc_bind(close)
    {
      OrthoWorkspace ws;
      ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(1);
      #pragma omp for schedule(dynamic, 1)
      for (size_t idx = 0; idx < count; ++idx)
        fn(idx, ws);
    }
    return;
  }
#endif
  OrthoWorkspace ws;
  for (size_t idx = 0; idx < count; ++idx)
    fn(idx, ws);
}

template<class Fn>
void visit_local_pair(RMAWindow<double>& twin, RMAWindow<double>& swin, bool mutate_src, Fn&& fn) {
  RMAWindow<double>::visit_local({&twin}, {&twin},
      [&](size_t, const vector<const double*>&, const vector<double*>& out_t) {
        double* tbase = out_t[0];
        if (mutate_src) {
          RMAWindow<double>::visit_local({&swin}, {&swin},
              [&](size_t, const vector<const double*>&, const vector<double*>& out_s) {
                fn(tbase, out_s[0]);
              });
        } else {
          fn(tbase, const_cast<double*>(swin.local_data()));
        }
      });
}
}

Orthogonal_Basis::Orthogonal_Basis(shared_ptr<const SMITH_Info<double>> info, const IndexRange c, const IndexRange a, const IndexRange v,
vector<double> f, vector<double> e0, shared_ptr<const Matrix> fact, shared_ptr<const Denom<double>> d, const bool residual) : closed_(c), active_(a), virt_(v), eig_(f), e0all_(e0) {
  nact_ = info->nact();
  if (nact_ == 0 || !info->ciwfn() || !d)
    throw runtime_error("Orthogonal basis / imaginary shift CASPT2 is not supported when nact == 0 "
                        "(missing active-space CI wavefunction or denominator). "
                        "Use orthogonal_basis = false (redundant basis) for zero-active-space references.");
  nclosed_ = info->nclosed();
  nvirt_ = info->nvirt();
  nocc_ = nact_ + nclosed_;
  ncore_ = info->ncore();
  nclo_ = nclosed_ - ncore_;
  norb_ = nocc_ + nvirt_;
  nstates_ = info->ciwfn()->nstates();

  d_ = d;

  fockact_ = fact ? fact->copy() : make_shared<Matrix>(0, 0);
  sssr_ = info->sssr();
  imag_ = info->shift_imag();
  shift_ = info->shift();

  to_denom_[Excitations::arbs] = "xx";
  to_denom_[Excitations::arbi] = "x";
  to_denom_[Excitations::airj] = "h";
  to_denom_[Excitations::risj] = "hh";
  to_denom_[Excitations::airs] = "xh";
  to_denom_[Excitations::arst] = "xxh";
  to_denom_[Excitations::rist] = "xhh";
  to_denom_[Excitations::aibj] = "";

  int keyoffset = closed_.nblock() + active_.nblock() + virt_.nblock();

  // Now we have interms
  // sssr ---- state 0   0 1 2 3 4 5 6 7
  //           state 1   0 1 2 3 4 5 6 7
  //           state 2   0 1 2 3 4 5 6 7 ...
  // msmr ----           0 1 2 3 4 5 6 7(0) 7(1) 7(2)
  if (sssr_) {
    const bool reset_state_key =
        auto_rt::pt2_buffer_reuse_enabled() && imag_ && shift_ != 0.0 && mpi__->size() == 1;
    const int base_keyoffset = keyoffset;
    for (int istate = 0; istate != nstates_; ++istate) {
      int cur_key = reset_state_key ? base_keyoffset : keyoffset;
      for (int iext = Excitations::arbs; iext != Excitations::aibj; ++iext) {
        const size_t ndim = d->shalf(to_denom_.at(iext), istate).ndim();
        const int maxtile = max(((int)(ndim / 255) + 1), info->maxtile());
        interm_.push_back(IndexRange(ndim, maxtile, cur_key));
        if (reset_state_key)
          cur_key += interm_.back().nblock();
        else
          keyoffset += interm_[iext].nblock();
      }
      interm_.push_back(IndexRange(0));
    }
  } else {
    for (int iext = Excitations::arbs; iext != Excitations::aibj; ++iext) {
      const size_t ndim = d->shalf(to_denom_.at(iext), 0).ndim();
      const int maxtile = max(((int)(ndim / 255) + 1), info->maxtile());
      interm_.push_back(IndexRange(ndim, maxtile, keyoffset));
      keyoffset += interm_[iext].nblock();
    }
    interm_.push_back(IndexRange(0));
  }

  const bool lazy_denom = (auto_rt::pt2_denom_mode() == 3) && sssr_ && imag_ && shift_ != 0.0 && mpi__->size() == 1;
  const bool mem_opt = ortho_solver_mem_opt_enabled() && sssr_ && mpi__->size() == 1;
  if (lazy_denom) {
    denom_.assign(nstates_, nullptr);
    data_.assign(nstates_, nullptr);
  } else {
    for (int istate = 0; istate != nstates_; ++istate) {
      auto tmp = make_shared<MultiTensor_<double>>(Excitations::total + (sssr_ ? 0 : nstates_-1));
      for (int iext = Excitations::arbs; iext != Excitations::aibj; ++iext) {
        (*tmp)[iext] = init_data(iext, istate);
      }
      // aibj depends on whether sssr or msmr
      if (sssr_) {
        const int pos = Excitations::aibj;
        if (mem_opt && istate > 0 && denom_[0] && denom_[0]->at(pos)) {
          // Share the identical SS-SR aibj denominator window across states
          (*tmp)[pos] = denom_[0]->at(pos);
        } else {
          (*tmp)[pos] = init_data(Excitations::aibj, istate);
        }
      } else {
        for (int ist = 0; ist != nstates_; ++ist) {
          const int pos = Excitations::aibj + ist;
          (*tmp)[pos] = init_data(Excitations::aibj, istate);
        }
      }

      if (mem_opt) {
        // In mem_opt mode, build denom_ eagerly (sharing aibj across states) and defer data_ allocation until ensure_state_data(istate)
        denom_.push_back(std::move(tmp));
        data_.push_back(nullptr);
      } else {
        data_.push_back(tmp);
        denom_.push_back(tmp->clone());
      }
    }

    set_denom(d);
  }

  if (residual) basis_type_ = Basis_Type::residual;
  else basis_type_ = Basis_Type::amplitude;

  if (!lazy_denom) zero();
}


Orthogonal_Basis::Orthogonal_Basis(const Orthogonal_Basis& o, const bool clone, const bool residual)
  : Orthogonal_Basis(o, clone, residual, SolverDenominators::deep_copy) {}


Orthogonal_Basis::Orthogonal_Basis(const Orthogonal_Basis& o, const bool clone, const bool residual,
                                   SolverDenominators mode) {
  to_denom_ = o.to_denom_;

  closed_ = o.closed_;
  active_ = o.active_;
  virt_ = o.virt_;
  eig_ = o.eig_;
  e0all_ = o.e0all_;
  fockact_ = o.fockact_;

  nact_ = o.nact_;
  nclosed_ = o.nclosed_;
  nvirt_ = o.nvirt_;
  nocc_ = o.nocc_;
  ncore_ = o.ncore_;
  nclo_ = o.nclo_;
  norb_ = o.norb_;
  nstates_ = o.nstates_;

  d_ = o.d_;

  sssr_ = o.sssr_;
  imag_ = o.imag_;
  shift_ = o.shift_;

  interm_ = o.interm_;

  data_.resize(nstates_);
  if (mode != SolverDenominators::share_read_only_deferred) {
    for (int i = 0; i != nstates_; ++i) {
      if (clone) {
        data_[i] = o.data_[i] ? o.data_[i]->clone() : nullptr;
      } else {
        data_[i] = o.data_[i] ? o.data_[i]->copy() : nullptr;
      }
    }
  }

  if (mode == SolverDenominators::share_read_only || mode == SolverDenominators::share_read_only_deferred) {
    // All denominators were filled by the source constructor before this copy.
    // Changes to amplitudes, residuals, and shifts only update data_.
    denom_ = o.denom_;
  } else {
    denom_.resize(nstates_);
    for (int i = 0; i != nstates_; ++i)
      denom_[i] = o.denom_[i] ? o.denom_[i]->copy() : nullptr;
  }

  if (residual) basis_type_ = Basis_Type::residual;
  else basis_type_ = Basis_Type::amplitude;
}


void Orthogonal_Basis::ensure_state_data(const int istate) {
  if (istate < 0 || istate >= static_cast<int>(data_.size())) return;
  if (data_[istate]) return;
  auto tmp = make_shared<MultiTensor_<double>>(Excitations::total + (sssr_ ? 0 : nstates_ - 1));
  for (int iext = Excitations::arbs; iext != Excitations::aibj; ++iext) {
    (*tmp)[iext] = init_data(iext, istate);
  }
  if (sssr_) {
    (*tmp)[Excitations::aibj] = init_data(Excitations::aibj, istate);
  } else {
    for (int ist = 0; ist != nstates_; ++ist) {
      (*tmp)[Excitations::aibj + ist] = init_data(Excitations::aibj, istate);
    }
  }
  if (!(auto_rt::ortho_alloc_v2_enabled() && sssr_ && imag_ && shift_ != 0.0 && mpi__->size() == 1))
    tmp->zero();
  data_[istate] = std::move(tmp);
}


void Orthogonal_Basis::release_state_data(const int istate) {
  if (istate < 0 || istate >= static_cast<int>(data_.size())) return;
  data_[istate].reset();
}


shared_ptr<MultiTensor_<double>> Orthogonal_Basis::detach_state_data(const int istate) {
  if (istate < 0 || istate >= static_cast<int>(data_.size())) return nullptr;
  auto out = std::move(data_[istate]);
  data_[istate].reset();
  return out;
}


void Orthogonal_Basis::attach_state_data(const int istate, shared_ptr<MultiTensor_<double>> mt) {
  if (istate < 0 || istate >= static_cast<int>(data_.size())) return;
  data_[istate] = std::move(mt);
}


vector<IndexRange> Orthogonal_Basis::sector_ranges(const int iext, const int istate) const {
  const int dataindex = sssr_ ? iext + istate * Excitations::total : iext;
  switch (iext) {
    case Excitations::arbs: return {interm_[dataindex], virt_, virt_};
    case Excitations::arbi: return {interm_[dataindex], virt_, closed_, virt_};
    case Excitations::airj: return {interm_[dataindex], closed_, virt_, closed_};
    case Excitations::risj: return {interm_[dataindex], closed_, closed_};
    case Excitations::airs: return {interm_[dataindex], closed_, virt_};
    case Excitations::arst: return {interm_[dataindex], virt_};
    case Excitations::rist: return {interm_[dataindex], closed_};
    case Excitations::aibj: return {closed_, virt_, closed_, virt_};
    default: throw std::logic_error("Invalid Excitation sector in sector_ranges");
  }
}


shared_ptr<Tensor_<double>> Orthogonal_Basis::alloc_sector_tensor(const int iext, const int istate) {
  return init_data(iext, istate);
}


shared_ptr<Tensor_<double>> Orthogonal_Basis::init_data(const int iext, const int istate) {
  // Now we use intermediate indices instead of orbital, and is somewhat complicated...
  // Interm always runs faster.
  unordered_set<size_t> sparse;
  shared_ptr<Tensor_<double>> out;
  const int dataindex = sssr_ ? iext + istate * Excitations::total : iext;
  switch(iext) {
    case Excitations::arbs:
      for (auto& i3 : virt_)
        for (auto& i1 : virt_)
          for (auto& i0o : interm_[dataindex])
            sparse.insert(generate_hash_key(i0o, i1, i3));
      out = make_shared<Tensor_<double>>(vector<IndexRange>{interm_[dataindex], virt_, virt_}, /*kramers=*/false, sparse, /*alloc=*/true);
      break;
    case Excitations::arbi:
      for (auto& i3 : virt_)
        for (auto& i2 : closed_)
          for (auto& i1 : virt_)
            for (auto& i0o : interm_[dataindex])
              sparse.insert(generate_hash_key(i0o, i1, i2, i3));
      out = make_shared<Tensor_<double>>(vector<IndexRange>{interm_[dataindex], virt_, closed_, virt_}, /*kramers=*/false, sparse, /*alloc=*/true);
      break;
    case Excitations::airj:
      for (auto& i2 : closed_)
        for (auto& i1 : virt_)
          for (auto& i0 : closed_)
            for (auto& i0o : interm_[dataindex])
              sparse.insert(generate_hash_key(i0o, i0, i1, i2));
      out = make_shared<Tensor_<double>>(vector<IndexRange>{interm_[dataindex], closed_, virt_, closed_}, /*kramers=*/false, sparse, /*alloc=*/true);
      break;
    case Excitations::risj:
      for (auto& i2 : closed_)
        for (auto& i0 : closed_)
          for (auto& i0o : interm_[dataindex])
            sparse.insert(generate_hash_key(i0o, i0, i2));
      out = make_shared<Tensor_<double>>(vector<IndexRange>{interm_[dataindex], closed_, closed_}, /*kramers=*/false, sparse, /*alloc=*/true);
      break;
    case Excitations::airs:
      for (auto& i1 : virt_)
        for (auto& i0 : closed_)
          for (auto& i0o : interm_[dataindex])
            sparse.insert(generate_hash_key(i0o, i0, i1));
      out = make_shared<Tensor_<double>>(vector<IndexRange>{interm_[dataindex], closed_, virt_}, /*kramers=*/false, sparse, /*alloc=*/true);
      break;
    case Excitations::arst:
      for (auto& i1 : virt_)
        for (auto& i0o : interm_[dataindex])
          sparse.insert(generate_hash_key(i0o, i1));
      out = make_shared<Tensor_<double>>(vector<IndexRange>{interm_[dataindex], virt_}, /*kramers=*/false, sparse, /*alloc=*/true);
      break;
    case Excitations::rist:
      for (auto& i0 : closed_)
        for (auto& i0o : interm_[dataindex])
          sparse.insert(generate_hash_key(i0o, i0));
      out = make_shared<Tensor_<double>>(vector<IndexRange>{interm_[dataindex], closed_}, /*kramers=*/false, sparse, /*alloc=*/true);
      break;
    case Excitations::aibj:
      for (auto& i3 : virt_)
        for (auto& i2 : closed_)
          for (auto& i1 : virt_)
            for (auto& i0 : closed_)
              sparse.insert(generate_hash_key(i0, i1, i2, i3));
      out = make_shared<Tensor_<double>>(vector<IndexRange>{closed_, virt_, closed_, virt_}, /*kramers=*/false, sparse, /*alloc=*/true);
      break;
  }
  return out;
}


shared_ptr<const CASPT2::DenominatorView> Orthogonal_Basis::denom_view() const {
  return CASPT2::DenominatorViewCache::instance().get_or_build(
      d_, static_cast<int>(nstates_), sssr_, eig_, e0all_, closed_, virt_, interm_);
}


void Orthogonal_Basis::ensure_denom_materialized() const {
  if (has_materialized_denom()) return;
  cout << "ORTHO_DENOM_FALLBACK_MATERIALIZED states=" << nstates_ << endl;
  auto* self = const_cast<Orthogonal_Basis*>(this);
  const bool mem_opt = ortho_solver_mem_opt_enabled() && sssr_ && mpi__->size() == 1;
  self->denom_.assign(nstates_, nullptr);
  for (int istate = 0; istate != nstates_; ++istate) {
    auto tmp = make_shared<MultiTensor_<double>>(Excitations::total + (sssr_ ? 0 : nstates_ - 1));
    for (int iext = Excitations::arbs; iext != Excitations::aibj; ++iext)
      (*tmp)[iext] = self->init_data(iext, istate);
    if (sssr_) {
      const int pos = Excitations::aibj;
      if (mem_opt && istate > 0 && self->denom_[0] && self->denom_[0]->at(pos))
        (*tmp)[pos] = self->denom_[0]->at(pos);
      else
        (*tmp)[pos] = self->init_data(Excitations::aibj, istate);
    } else {
      for (int ist = 0; ist != nstates_; ++ist)
        (*tmp)[Excitations::aibj + ist] = self->init_data(Excitations::aibj, istate);
    }
    self->denom_[istate] = std::move(tmp);
  }
  self->set_denom(d_);
}


shared_ptr<MultiTensor_<double>> Orthogonal_Basis::weight_by_denom(const int istate, shared_ptr<const MultiTensor_<double>> original) const {
  auto out = make_shared<MultiTensor_<double>>(Excitations::total + (sssr_ ? 0 : nstates_-1));
  const bool use_dview =
      (auto_rt::pt2_denom_mode() >= 2) && sssr_ && imag_ && shift_ != 0.0 && mpi__->size() == 1;
  if (use_dview) {
    auto dview = denom_view();
    const int nth = ::bagel::thread_budget::worker_threads();
    constexpr size_t panel = 4096;
    auto mul_view = [&](const int iext, const shared_ptr<const Tensor_<double>>& t, shared_ptr<Tensor_<double>>& dst) {
      dst = t->clone();
      RMAWindow<double>::visit_local(
          {&t->storage_window()}, {&dst->storage_window()},
          [&](size_t n, const vector<const double*>& in, const vector<double*>& outp) {
            if (!n) return;
            const double* tp = in[0];
            double* op = outp[0];
            const size_t np = 1 + (n - 1) / panel;
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(np >= 2 && nth > 1)
#endif
            for (size_t p = 0; p < np; ++p) {
              const size_t beg = p * panel;
              const size_t len = min<size_t>(panel, n - beg);
              double d_panel[panel];
              dview->fill_panel(istate, iext, beg, len, d_panel);
#ifdef _OPENMP
              #pragma omp simd
#endif
              for (size_t j = 0; j < len; ++j)
                op[beg + j] = tp[beg + j] * d_panel[j];
            }
          });
    };
    for (int iext = Excitations::arbs; iext != Excitations::aibj; ++iext)
      mul_view(iext, original->at(iext), out->at(iext));
    for (int ist = 0; ist != nstates_; ++ist) {
      if (!sssr_ || ist == istate) {
        const int pos = Excitations::aibj + (sssr_ ? 0 : ist);
        if (original->at(pos))
          mul_view(Excitations::aibj, original->at(pos), out->at(pos));
      }
    }
    return out;
  }
  if (parallel_ortho_enabled() && mpi__->size() == 1) {
    const int nth = ::bagel::thread_budget::worker_threads();
    auto mul_tensor = [nth](const shared_ptr<const Tensor_<double>>& t,
                            const shared_ptr<const Tensor_<double>>& d,
                            shared_ptr<Tensor_<double>>& dst) {
      dst = t->clone();
      RMAWindow<double>::visit_local(
          {&t->storage_window(), &d->storage_window()}, {&dst->storage_window()},
          [nth](size_t n, const vector<const double*>& in, const vector<double*>& outp) {
            const double* tp = in[0];
            const double* dp = in[1];
            double* op = outp[0];
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(nth) if(n >= 16384 && nth > 1)
#endif
            for (size_t j = 0; j < n; ++j)
              op[j] = tp[j] * dp[j];
          });
    };
    for (int iext = Excitations::arbs; iext != Excitations::aibj; ++iext)
      mul_tensor(original->at(iext), denom_[istate]->at(iext), out->at(iext));
    for (int ist = 0; ist != nstates_; ++ist) {
      if (!sssr_ || ist == istate) {
        const int pos = Excitations::aibj + (sssr_ ? 0 : ist);
        if (original->at(pos) && denom_[istate]->at(pos))
          mul_tensor(original->at(pos), denom_[istate]->at(pos), out->at(pos));
      }
    }
    return out;
  }
  for (int iext = Excitations::arbs; iext != Excitations::total; ++iext) {
    const int dataindex = sssr_ ? iext + istate * Excitations::total : iext;
    const shared_ptr<Tensor_<double>> dtensor = denom_[istate]->at(iext);
    shared_ptr<const Tensor_<double>> ttensor = original->at(iext);
    switch(iext) {
      case Excitations::arbs:
        out->at(iext) = ttensor->clone();
        for (auto& i3 : virt_)
          for (auto& i1 : virt_)
            for (auto& i0o : interm_[dataindex]) {
              if (!dtensor->is_local(i0o, i1, i3)) continue;
              const unique_ptr<double[]> ddata = dtensor->get_block(i0o, i1, i3);
              unique_ptr<double[]> tdata = ttensor->get_block(i0o, i1, i3);
              const size_t intermsize = dtensor->get_size(i0o, i1, i3);
              for (size_t i = 0; i != intermsize; ++i) {
                tdata[i] *= ddata[i];
              }
              out->at(iext)->add_block(tdata, i0o, i1, i3);
            }
        break;
      case Excitations::arbi:
        out->at(iext) = ttensor->clone();
        for (auto& i3 : virt_)
          for (auto& i2 : closed_)
            for (auto& i1 : virt_)
              for (auto& i0o : interm_[dataindex]) {
                if (!dtensor->is_local(i0o, i1, i2, i3)) continue;
                const unique_ptr<double[]> ddata = dtensor->get_block(i0o, i1, i2, i3);
                unique_ptr<double[]> tdata = ttensor->get_block(i0o, i1, i2, i3);
                const size_t intermsize = dtensor->get_size(i0o, i1, i2, i3);
                for (size_t i = 0; i != intermsize; ++i) {
                  tdata[i] *= ddata[i];
                }
                out->at(iext)->add_block(tdata, i0o, i1, i2, i3);
              }
        break;
      case Excitations::airj:
        out->at(iext) = ttensor->clone();
        for (auto& i2 : closed_)
          for (auto& i1 : virt_)
            for (auto& i0 : closed_)
              for (auto& i0o : interm_[dataindex]) {
                if (!dtensor->is_local(i0o, i0, i1, i2)) continue;
                const unique_ptr<double[]> ddata = dtensor->get_block(i0o, i0, i1, i2);
                unique_ptr<double[]> tdata = ttensor->get_block(i0o, i0, i1, i2);
                const size_t intermsize = dtensor->get_size(i0o, i0, i1, i2);
                for (size_t i = 0; i != intermsize; ++i) {
                  tdata[i] *= ddata[i];
                }
                out->at(iext)->add_block(tdata, i0o, i0, i1, i2);
              }
        break;
      case Excitations::risj:
        out->at(iext) = ttensor->clone();
        for (auto& i2 : closed_)
          for (auto& i0 : closed_)
            for (auto& i0o : interm_[dataindex]) {
              if (!dtensor->is_local(i0o, i0, i2)) continue;
              const unique_ptr<double[]> ddata = dtensor->get_block(i0o, i0, i2);
              unique_ptr<double[]> tdata = ttensor->get_block(i0o, i0, i2);
              const size_t intermsize = dtensor->get_size(i0o, i0, i2);
              for (size_t i = 0; i != intermsize; ++i) {
                tdata[i] *= ddata[i];
              }
              out->at(iext)->add_block(tdata, i0o, i0, i2);
            }
        break;
      case Excitations::airs:
        out->at(iext) = ttensor->clone();
        for (auto& i1 : virt_)
          for (auto& i0 : closed_)
            for (auto& i0o : interm_[dataindex]) {
              if (!dtensor->is_local(i0o, i0, i1)) continue;
              const unique_ptr<double[]> ddata = dtensor->get_block(i0o, i0, i1);
              unique_ptr<double[]> tdata = ttensor->get_block(i0o, i0, i1);
              const size_t intermsize = dtensor->get_size(i0o, i0, i1);
              for (size_t i = 0; i != intermsize; ++i) {
                tdata[i] *= ddata[i];
              }
              out->at(iext)->add_block(tdata, i0o, i0, i1);
            }
        break;
      case Excitations::arst:
        out->at(iext) = ttensor->clone();
        for (auto& i1 : virt_)
          for (auto& i0o : interm_[dataindex]) {
            if (!dtensor->is_local(i0o, i1)) continue;
            const unique_ptr<double[]> ddata = dtensor->get_block(i0o, i1);
            unique_ptr<double[]> tdata = ttensor->get_block(i0o, i1);
            const size_t intermsize = dtensor->get_size(i0o, i1);
            for (size_t i = 0; i != intermsize; ++i) {
              tdata[i] *= ddata[i];
            }
            out->at(iext)->add_block(tdata, i0o, i1);
          }
        break;
      case Excitations::rist:
        out->at(iext) = ttensor->clone();
        for (auto& i0 : closed_)
          for (auto& i0o : interm_[dataindex]) {
            if (!dtensor->is_local(i0o, i0)) continue;
            const unique_ptr<double[]> ddata = dtensor->get_block(i0o, i0);
            unique_ptr<double[]> tdata = ttensor->get_block(i0o, i0);
            const size_t intermsize = dtensor->get_size(i0o, i0);
            for (size_t i = 0; i != intermsize; ++i) {
              tdata[i] *= ddata[i];
            }
            out->at(iext)->add_block(tdata, i0o, i0);
          }
       break;
      case Excitations::aibj:
        for (int ist = 0; ist != nstates_; ++ist) {
          if (!sssr_ || ist == istate) {
            const int pos = iext + (sssr_ ? 0 : ist);
            if (!original->at(pos) || !denom_[istate]->at(pos)) continue;
            out->at(pos) = original->at(pos)->clone();
            for (auto& i3 : virt_)
              for (auto& i2 : closed_)
                for (auto& i1 : virt_)
                  for (auto& i0 : closed_) {
                    if (!denom_[istate]->at(pos)->is_local(i0, i1, i2, i3)) continue;
                      const unique_ptr<double[]> ddata = denom_[istate]->at(pos)->get_block(i0, i1, i2, i3);
                      unique_ptr<double[]> tdata = original->at(pos)->get_block(i0, i1, i2, i3);
                      const size_t intermsize = denom_[istate]->at(pos)->get_size(i0, i1, i2, i3);
                      for (size_t i = 0; i != intermsize; ++i) {
                        tdata[i] *= ddata[i];
                      }
                      out->at(pos)->add_block(tdata, i0, i1, i2, i3);
                  }
          }
        }
      break;
    }
  }
  mpi__->barrier();
  return out;
}


shared_ptr<MultiTensor_<double>> Orthogonal_Basis::get_contravariant(const int istate, const bool weight) const {
  auto out = make_shared<MultiTensor_<double>>(Excitations::total + (sssr_ ? 0 : nstates_-1));
  for (int iext = Excitations::arbs; iext != Excitations::total; ++iext) {
    const int dataindex = sssr_ ? iext + istate * Excitations::total : iext;
    const shared_ptr<Tensor_<double>> dtensor = data_[istate]->at(iext);
    switch(iext) {
      case Excitations::arbs:
        out->at(iext) = dtensor->copy();
        break;
      case Excitations::arbi:
        out->at(iext) = dtensor->clone();
        if (parallel_ortho_enabled() && mpi__->size() == 1) {
          struct T4 { Index i0o, i1, i2, i3; };
          vector<T4> tiles;
          for (auto& i3 : virt_)
            for (auto& i2 : closed_)
              for (auto& i1 : virt_)
                for (auto& i0o : interm_[dataindex])
                  if (dtensor->is_local(i0o, i1, i2, i3))
                    tiles.push_back(T4{i0o, i1, i2, i3});
          run_parallel_tiles(tiles.size(), [&](size_t idx) {
            const auto& t = tiles[idx];
            unique_ptr<double[]> data0 = dtensor->get_block(t.i0o, t.i1, t.i2, t.i3);
            unique_ptr<double[]> data1 = dtensor->get_block(t.i0o, t.i3, t.i2, t.i1);
            sort_indices<0,3,2,1,2,1,-1,1>(data1, data0, t.i0o.size(), t.i3.size(), t.i2.size(), t.i1.size());
            out->at(iext)->add_block(data0, t.i0o, t.i1, t.i2, t.i3);
          });
        } else {
          for (auto& i3 : virt_)
            for (auto& i2 : closed_)
              for (auto& i1 : virt_)
                for (auto& i0o : interm_[dataindex]) {
                  if (!dtensor->is_local(i0o, i1, i2, i3)) continue;
                  unique_ptr<double[]> data0 = dtensor->get_block(i0o, i1, i2, i3);
                  unique_ptr<double[]> data1 = dtensor->get_block(i0o, i3, i2, i1);
                  sort_indices<0,3,2,1,2,1,-1,1>(data1, data0, i0o.size(), i3.size(), i2.size(), i1.size());
                  out->at(iext)->add_block(data0, i0o, i1, i2, i3);
                }
        }
        break;
      case Excitations::airj:
        out->at(iext) = dtensor->clone();
        if (parallel_ortho_enabled() && mpi__->size() == 1) {
          struct T4 { Index i0o, i0, i1, i2; };
          vector<T4> tiles;
          for (auto& i2 : closed_)
            for (auto& i1 : virt_)
              for (auto& i0 : closed_)
                for (auto& i0o : interm_[dataindex])
                  if (dtensor->is_local(i0o, i0, i1, i2))
                    tiles.push_back(T4{i0o, i0, i1, i2});
          run_parallel_tiles(tiles.size(), [&](size_t idx) {
            const auto& t = tiles[idx];
            unique_ptr<double[]> data0 = dtensor->get_block(t.i0o, t.i0, t.i1, t.i2);
            unique_ptr<double[]> data1 = dtensor->get_block(t.i0o, t.i2, t.i1, t.i0);
            sort_indices<0,3,2,1,2,1,-1,1>(data1, data0, t.i0o.size(), t.i2.size(), t.i1.size(), t.i0.size());
            out->at(iext)->add_block(data0, t.i0o, t.i0, t.i1, t.i2);
          });
        } else {
          for (auto& i2 : closed_)
            for (auto& i1 : virt_)
              for (auto& i0 : closed_)
                for (auto& i0o : interm_[dataindex]) {
                  if (!dtensor->is_local(i0o, i0, i1, i2)) continue;
                  unique_ptr<double[]> data0 = dtensor->get_block(i0o, i0, i1, i2);
                  unique_ptr<double[]> data1 = dtensor->get_block(i0o, i2, i1, i0);
                  sort_indices<0,3,2,1,2,1,-1,1>(data1, data0, i0o.size(), i2.size(), i1.size(), i0.size());
                  out->at(iext)->add_block(data0, i0o, i0, i1, i2);
                }
        }
        break;
      case Excitations::risj:
        out->at(iext) = dtensor->copy();
        break;
      case Excitations::airs:
        out->at(iext) = dtensor->copy();
        break;
      case Excitations::arst:
        out->at(iext) = dtensor->copy();
        break;
      case Excitations::rist:
        out->at(iext) = dtensor->copy();
        break;
      case Excitations::aibj:
        for (int ist = 0; ist != nstates_; ++ist) {
          if (!sssr_ || ist == istate) {
            const int pos = iext + (sssr_ ? 0 : ist);
            if (!data_[istate]->at(pos)) continue;
            out->at(pos) = data_[istate]->at(pos)->clone();
            if (parallel_ortho_enabled() && mpi__->size() == 1) {
              struct T4 { Index i0, i1, i2, i3; };
              vector<T4> tiles;
              auto src = data_[istate]->at(pos);
              for (auto& i3 : virt_)
                for (auto& i2 : closed_)
                  for (auto& i1 : virt_)
                    for (auto& i0 : closed_)
                      if (src->is_local(i0, i1, i2, i3))
                        tiles.push_back(T4{i0, i1, i2, i3});
              run_parallel_tiles(tiles.size(), [&](size_t idx) {
                const auto& t = tiles[idx];
                unique_ptr<double[]> data0 = src->get_block(t.i0, t.i1, t.i2, t.i3);
                unique_ptr<double[]> data1 = src->get_block(t.i0, t.i3, t.i2, t.i1);
                sort_indices<0,3,2,1,8,1,-4,1>(data1, data0, t.i0.size(), t.i3.size(), t.i2.size(), t.i1.size());
                out->at(pos)->add_block(data0, t.i0, t.i1, t.i2, t.i3);
              });
            } else {
              for (auto& i3 : virt_)
                for (auto& i2 : closed_)
                  for (auto& i1 : virt_)
                    for (auto& i0 : closed_) {
                      if (!data_[istate]->at(pos)->is_local(i0, i1, i2, i3)) continue;
                      unique_ptr<double[]> data0 = data_[istate]->at(pos)->get_block(i0, i1, i2, i3);
                      unique_ptr<double[]> data1 = data_[istate]->at(pos)->get_block(i0, i3, i2, i1);
                      sort_indices<0,3,2,1,8,1,-4,1>(data1, data0, i0.size(), i3.size(), i2.size(), i1.size());
                      out->at(pos)->add_block(data0, i0, i1, i2, i3);
                    }
            }
          }
        }
        break;
    }
  }
  mpi__->barrier();

  if (weight && imag_) {
    // weight by denominator, so that we can get the correct energy
    out = weight_by_denom(istate, out);
  }
  return out;
}


void Orthogonal_Basis::set_denom(shared_ptr<const Denom<double>> d) {
  if (parallel_ortho_enabled() && mpi__->size() == 1) {
    static const bool announced = [] {
      cout << "PARALLEL_ORTHO_DIAG active" << endl;
      return true;
    }();
    (void)announced;
    const double* eig_ptr = eig_.data();
    for (int istate = 0; istate != nstates_; ++istate) {
      e0_ = e0all_[istate];
      for (int iext = Excitations::arbs; iext != Excitations::total; ++iext) {
        const int dataindex = sssr_ ? iext + istate * Excitations::total : iext;
        const shared_ptr<Tensor_<double>> dtensor = denom_[istate]->at(iext);
        switch(iext) {
          case Excitations::arbs: {
            struct T3 { Index i0o, i1, i3; };
            vector<T3> tiles;
            for (auto& i3 : virt_)
              for (auto& i1 : virt_)
                for (auto& i0o : interm_[dataindex])
                  if (dtensor->is_local(i0o, i1, i3)) tiles.push_back(T3{i0o, i1, i3});
            const string tag = to_denom_.at(iext);
            run_parallel_tiles(tiles.size(), [&](size_t idx) {
              const auto& t = tiles[idx];
              unique_ptr<double[]> data0(new double[dtensor->get_size(t.i0o, t.i1, t.i3)]);
              size_t iall = 0;
              for (int j3 = t.i3.offset(); j3 != t.i3.offset()+t.i3.size(); ++j3)
                for (int j1 = t.i1.offset(); j1 != t.i1.offset()+t.i1.size(); ++j1) {
                  const double e31 = eig_ptr[j3] + eig_ptr[j1] - e0_;
                  for (int j0o = t.i0o.offset(); j0o != t.i0o.offset()+t.i0o.size(); ++j0o, ++iall)
                    data0[iall] = e31 + d->denom(tag, istate, j0o);
                }
              dtensor->put_block(data0, t.i0o, t.i1, t.i3);
            });
            break;
          }
          case Excitations::arbi: {
            struct T4 { Index i0o, i1, i2, i3; };
            vector<T4> tiles;
            for (auto& i3 : virt_)
              for (auto& i2 : closed_)
                for (auto& i1 : virt_)
                  for (auto& i0o : interm_[dataindex])
                    if (dtensor->is_local(i0o, i1, i2, i3)) tiles.push_back(T4{i0o, i1, i2, i3});
            const string tag = to_denom_.at(iext);
            run_parallel_tiles(tiles.size(), [&](size_t idx) {
              const auto& t = tiles[idx];
              unique_ptr<double[]> data0(new double[dtensor->get_size(t.i0o, t.i1, t.i2, t.i3)]);
              size_t iall = 0;
              for (int j3 = t.i3.offset(); j3 != t.i3.offset()+t.i3.size(); ++j3)
                for (int j2 = t.i2.offset(); j2 != t.i2.offset()+t.i2.size(); ++j2)
                  for (int j1 = t.i1.offset(); j1 != t.i1.offset()+t.i1.size(); ++j1) {
                    const double e321 = eig_ptr[j3] - eig_ptr[j2] + eig_ptr[j1] - e0_;
                    for (int j0o = t.i0o.offset(); j0o != t.i0o.offset()+t.i0o.size(); ++j0o, ++iall)
                      data0[iall] = e321 + d->denom(tag, istate, j0o);
                  }
              dtensor->put_block(data0, t.i0o, t.i1, t.i2, t.i3);
            });
            break;
          }
          case Excitations::airj: {
            struct T4 { Index i0o, i0, i1, i2; };
            vector<T4> tiles;
            for (auto& i2 : closed_)
              for (auto& i1 : virt_)
                for (auto& i0 : closed_)
                  for (auto& i0o : interm_[dataindex])
                    if (dtensor->is_local(i0o, i0, i1, i2)) tiles.push_back(T4{i0o, i0, i1, i2});
            const string tag = to_denom_.at(iext);
            run_parallel_tiles(tiles.size(), [&](size_t idx) {
              const auto& t = tiles[idx];
              unique_ptr<double[]> data0(new double[dtensor->get_size(t.i0o, t.i0, t.i1, t.i2)]);
              size_t iall = 0;
              for (int j2 = t.i2.offset(); j2 != t.i2.offset()+t.i2.size(); ++j2)
                for (int j1 = t.i1.offset(); j1 != t.i1.offset()+t.i1.size(); ++j1)
                  for (int j0 = t.i0.offset(); j0 != t.i0.offset()+t.i0.size(); ++j0) {
                    const double e210 = -eig_ptr[j2] + eig_ptr[j1] - eig_ptr[j0] - e0_;
                    for (int j0o = t.i0o.offset(); j0o != t.i0o.offset()+t.i0o.size(); ++j0o, ++iall)
                      data0[iall] = e210 + d->denom(tag, istate, j0o);
                  }
              dtensor->put_block(data0, t.i0o, t.i0, t.i1, t.i2);
            });
            break;
          }
          case Excitations::risj: {
            struct T3 { Index i0o, i0, i2; };
            vector<T3> tiles;
            for (auto& i2 : closed_)
              for (auto& i0 : closed_)
                for (auto& i0o : interm_[dataindex])
                  if (dtensor->is_local(i0o, i0, i2)) tiles.push_back(T3{i0o, i0, i2});
            const string tag = to_denom_.at(iext);
            run_parallel_tiles(tiles.size(), [&](size_t idx) {
              const auto& t = tiles[idx];
              unique_ptr<double[]> data0(new double[dtensor->get_size(t.i0o, t.i0, t.i2)]);
              size_t iall = 0;
              for (int j2 = t.i2.offset(); j2 != t.i2.offset()+t.i2.size(); ++j2)
                for (int j0 = t.i0.offset(); j0 != t.i0.offset()+t.i0.size(); ++j0) {
                  const double e20 = -eig_ptr[j2] - eig_ptr[j0] - e0_;
                  for (int j0o = t.i0o.offset(); j0o != t.i0o.offset()+t.i0o.size(); ++j0o, ++iall)
                    data0[iall] = e20 + d->denom(tag, istate, j0o);
                }
              dtensor->put_block(data0, t.i0o, t.i0, t.i2);
            });
            break;
          }
          case Excitations::airs: {
            struct T3 { Index i0o, i0, i1; };
            vector<T3> tiles;
            for (auto& i1 : virt_)
              for (auto& i0 : closed_)
                for (auto& i0o : interm_[dataindex])
                  if (dtensor->is_local(i0o, i0, i1)) tiles.push_back(T3{i0o, i0, i1});
            const string tag = to_denom_.at(iext);
            run_parallel_tiles(tiles.size(), [&](size_t idx) {
              const auto& t = tiles[idx];
              unique_ptr<double[]> data0(new double[dtensor->get_size(t.i0o, t.i0, t.i1)]);
              size_t iall = 0;
              for (int j1 = t.i1.offset(); j1 != t.i1.offset()+t.i1.size(); ++j1)
                for (int j0 = t.i0.offset(); j0 != t.i0.offset()+t.i0.size(); ++j0) {
                  const double e10 = eig_ptr[j1] - eig_ptr[j0] - e0_;
                  for (int j0o = t.i0o.offset(); j0o != t.i0o.offset()+t.i0o.size(); ++j0o, ++iall)
                    data0[iall] = e10 + d->denom(tag, istate, j0o);
                }
              dtensor->put_block(data0, t.i0o, t.i0, t.i1);
            });
            break;
          }
          case Excitations::arst: {
            struct T2 { Index i0o, i1; };
            vector<T2> tiles;
            for (auto& i1 : virt_)
              for (auto& i0o : interm_[dataindex])
                if (dtensor->is_local(i0o, i1)) tiles.push_back(T2{i0o, i1});
            const string tag = to_denom_.at(iext);
            run_parallel_tiles(tiles.size(), [&](size_t idx) {
              const auto& t = tiles[idx];
              unique_ptr<double[]> data0(new double[dtensor->get_size(t.i0o, t.i1)]);
              size_t iall = 0;
              for (int j1 = t.i1.offset(); j1 != t.i1.offset()+t.i1.size(); ++j1) {
                const double e1 = eig_ptr[j1] - e0_;
                for (int j0o = t.i0o.offset(); j0o != t.i0o.offset()+t.i0o.size(); ++j0o, ++iall)
                  data0[iall] = e1 + d->denom(tag, istate, j0o);
              }
              dtensor->put_block(data0, t.i0o, t.i1);
            });
            break;
          }
          case Excitations::rist: {
            struct T2 { Index i0o, i0; };
            vector<T2> tiles;
            for (auto& i0 : closed_)
              for (auto& i0o : interm_[dataindex])
                if (dtensor->is_local(i0o, i0)) tiles.push_back(T2{i0o, i0});
            const string tag = to_denom_.at(iext);
            run_parallel_tiles(tiles.size(), [&](size_t idx) {
              const auto& t = tiles[idx];
              unique_ptr<double[]> data0(new double[dtensor->get_size(t.i0o, t.i0)]);
              size_t iall = 0;
              for (int j0 = t.i0.offset(); j0 != t.i0.offset()+t.i0.size(); ++j0) {
                const double e0 = -eig_ptr[j0] - e0_;
                for (int j0o = t.i0o.offset(); j0o != t.i0o.offset()+t.i0o.size(); ++j0o, ++iall)
                  data0[iall] = e0 + d->denom(tag, istate, j0o);
              }
              dtensor->put_block(data0, t.i0o, t.i0);
            });
            break;
          }
          case Excitations::aibj:
            if (ortho_solver_mem_opt_enabled() && sssr_ && mpi__->size() == 1 && istate > 0)
              break;
            for (int ist = 0; ist != nstates_; ++ist) {
              const double e0loc = e0_ - e0all_[ist];
              if (!sssr_ || ist == istate) {
                const int pos = iext + (sssr_ ? 0 : ist);
                auto dt = denom_[istate]->at(pos);
                struct T4 { Index i0, i1, i2, i3; };
                vector<T4> tiles;
                for (auto& i3 : virt_)
                  for (auto& i2 : closed_)
                    for (auto& i1 : virt_)
                      for (auto& i0 : closed_)
                        if (dt->is_local(i0, i1, i2, i3)) tiles.push_back(T4{i0, i1, i2, i3});
                run_parallel_tiles(tiles.size(), [&](size_t idx) {
                  const auto& t = tiles[idx];
                  unique_ptr<double[]> data0(new double[dt->get_size(t.i0, t.i1, t.i2, t.i3)]);
                  size_t iall = 0;
                  for (int j3 = t.i3.offset(); j3 != t.i3.offset()+t.i3.size(); ++j3)
                    for (int j2 = t.i2.offset(); j2 != t.i2.offset()+t.i2.size(); ++j2)
                      for (int j1 = t.i1.offset(); j1 != t.i1.offset()+t.i1.size(); ++j1) {
                        const double e321 = eig_ptr[j3] - eig_ptr[j2] + eig_ptr[j1] + e0loc;
                        for (int j0 = t.i0.offset(); j0 != t.i0.offset()+t.i0.size(); ++j0, ++iall)
                          data0[iall] = e321 - eig_ptr[j0];
                      }
                  dt->put_block(data0, t.i0, t.i1, t.i2, t.i3);
                });
              }
            }
            break;
        }
      }
    }
    mpi__->barrier();
    if (auto_rt::pt2_denom_mode() == 1 && sssr_ && imag_ && shift_ != 0.0 && mpi__->size() == 1) {
      auto dview = denom_view();
      double max_diff = 0.0;
      for (int ist = 0; ist != static_cast<int>(nstates_); ++ist) {
        for (int iext = Excitations::arbs; iext != Excitations::total; ++iext) {
          const double dval = dview->verify_against_tensor(ist, iext, *denom_[ist]->at(iext));
          if (dval > max_diff) max_diff = dval;
        }
      }
      cout << "PT2_DENOM_CHECK PASS states=" << nstates_ << " max_diff=" << scientific << setprecision(3) << max_diff << fixed << endl;
    }
    return;
  }
  for (int istate = 0; istate != nstates_; ++istate) {
    e0_ = e0all_[istate];
    for (int iext = Excitations::arbs; iext != Excitations::total; ++iext) {
      const int dataindex = sssr_ ? iext + istate * Excitations::total : iext;
      const shared_ptr<Tensor_<double>> dtensor = denom_[istate]->at(iext);
      switch(iext) {
        case Excitations::arbs:
          for (auto& i3 : virt_)
            for (auto& i1 : virt_)
              for (auto& i0o : interm_[dataindex]) {
                if (!dtensor->is_local(i0o, i1, i3)) continue;
                unique_ptr<double[]> data0(new double[dtensor->get_size(i0o, i1, i3)]);
                size_t iall = 0;
                for (int j3 = i3.offset(); j3 != i3.offset()+i3.size(); ++j3)
                  for (int j1 = i1.offset(); j1 != i1.offset()+i1.size(); ++j1)
                    for (int j0o = i0o.offset(); j0o != i0o.offset()+i0o.size(); ++j0o, ++iall)
                      data0[iall] = eig_[j3] + eig_[j1] + d->denom(to_denom_.at(iext), istate, j0o) - e0_;
                denom_[istate]->at(iext)->put_block(data0, i0o, i1, i3);
              }
          break;
        case Excitations::arbi:
          for (auto& i3 : virt_)
            for (auto& i2 : closed_)
              for (auto& i1 : virt_)
                for (auto& i0o : interm_[dataindex]) {
                  if (!dtensor->is_local(i0o, i1, i2, i3)) continue;
                  unique_ptr<double[]> data0(new double[dtensor->get_size(i0o, i1, i2, i3)]);
                  size_t iall = 0;
                  for (int j3 = i3.offset(); j3 != i3.offset()+i3.size(); ++j3)
                    for (int j2 = i2.offset(); j2 != i2.offset()+i2.size(); ++j2)
                      for (int j1 = i1.offset(); j1 != i1.offset()+i1.size(); ++j1)
                        for (int j0o = i0o.offset(); j0o != i0o.offset()+i0o.size(); ++j0o, ++iall)
                          data0[iall] = eig_[j3] - eig_[j2] + eig_[j1] + d->denom(to_denom_.at(iext), istate, j0o) - e0_;
                  denom_[istate]->at(iext)->put_block(data0, i0o, i1, i2, i3);
                }
          break;
        case Excitations::airj:
          for (auto& i2 : closed_)
            for (auto& i1 : virt_)
              for (auto& i0 : closed_)
                for (auto& i0o : interm_[dataindex]) {
                  if (!dtensor->is_local(i0o, i0, i1, i2)) continue;
                  unique_ptr<double[]> data0(new double[dtensor->get_size(i0o, i0, i1, i2)]);
                  size_t iall = 0;
                  for (int j2 = i2.offset(); j2 != i2.offset()+i2.size(); ++j2)
                    for (int j1 = i1.offset(); j1 != i1.offset()+i1.size(); ++j1)
                      for (int j0 = i0.offset(); j0 != i0.offset()+i0.size(); ++j0)
                        for (int j0o = i0o.offset(); j0o != i0o.offset()+i0o.size(); ++j0o, ++iall)
                          data0[iall] = - eig_[j2] + eig_[j1] - eig_[j0] + d->denom(to_denom_.at(iext), istate, j0o) - e0_;
                  denom_[istate]->at(iext)->put_block(data0, i0o, i0, i1, i2);
                }
          break;
        case Excitations::risj:
          for (auto& i2 : closed_)
            for (auto& i0 : closed_)
              for (auto& i0o : interm_[dataindex]) {
                if (!dtensor->is_local(i0o, i0, i2)) continue;
                unique_ptr<double[]> data0(new double[dtensor->get_size(i0o, i0, i2)]);
                size_t iall = 0;
                for (int j2 = i2.offset(); j2 != i2.offset()+i2.size(); ++j2)
                  for (int j0 = i0.offset(); j0 != i0.offset()+i0.size(); ++j0)
                    for (int j0o = i0o.offset(); j0o != i0o.offset()+i0o.size(); ++j0o, ++iall)
                      data0[iall] = - eig_[j2] - eig_[j0] + d->denom(to_denom_.at(iext), istate, j0o) - e0_;
                denom_[istate]->at(iext)->put_block(data0, i0o, i0, i2);
              }
          break;
        case Excitations::airs:
          for (auto& i1 : virt_)
            for (auto& i0 : closed_)
              for (auto& i0o : interm_[dataindex]) {
                if (!dtensor->is_local(i0o, i0, i1)) continue;
                unique_ptr<double[]> data0(new double[dtensor->get_size(i0o, i0, i1)]);
                size_t iall = 0;
                for (int j1 = i1.offset(); j1 != i1.offset()+i1.size(); ++j1)
                  for (int j0 = i0.offset(); j0 != i0.offset()+i0.size(); ++j0)
                    for (int j0o = i0o.offset(); j0o != i0o.offset()+i0o.size(); ++j0o, ++iall)
                      data0[iall] = eig_[j1] - eig_[j0] + d->denom(to_denom_.at(iext), istate, j0o) - e0_;
                denom_[istate]->at(iext)->put_block(data0, i0o, i0, i1);
              }
          break;
        case Excitations::arst:
          for (auto& i1 : virt_)
            for (auto& i0o : interm_[dataindex]) {
              if (!dtensor->is_local(i0o, i1)) continue;
              unique_ptr<double[]> data0(new double[dtensor->get_size(i0o, i1)]);
              size_t iall = 0;
              for (int j1 = i1.offset(); j1 != i1.offset()+i1.size(); ++j1)
                for (int j0o = i0o.offset(); j0o != i0o.offset()+i0o.size(); ++j0o, ++iall)
                  data0[iall] = eig_[j1] + d->denom(to_denom_.at(iext), istate, j0o) - e0_;
              denom_[istate]->at(iext)->put_block(data0, i0o, i1);
            }
          break;
        case Excitations::rist:
          for (auto& i0 : closed_)
            for (auto& i0o : interm_[dataindex]) {
              if (!dtensor->is_local(i0o, i0)) continue;
              unique_ptr<double[]> data0(new double[dtensor->get_size(i0o, i0)]);
              size_t iall = 0;
              for (int j0 = i0.offset(); j0 != i0.offset()+i0.size(); ++j0)
                for (int j0o = i0o.offset(); j0o != i0o.offset()+i0o.size(); ++j0o, ++iall)
                  data0[iall] = - eig_[j0] + d->denom(to_denom_.at(iext), istate, j0o) - e0_;
              denom_[istate]->at(iext)->put_block(data0, i0o, i0);
            }
         break;
        case Excitations::aibj:
          if (ortho_solver_mem_opt_enabled() && sssr_ && mpi__->size() == 1 && istate > 0)
            break;
          for (int ist = 0; ist != nstates_; ++ist) {
            double e0loc = e0_ - e0all_[ist];
            if (!sssr_ || ist == istate) {
              const int pos = iext + (sssr_ ? 0 : ist);
              for (auto& i3 : virt_)
                for (auto& i2 : closed_)
                  for (auto& i1 : virt_)
                    for (auto& i0 : closed_) {
                      if (!denom_[istate]->at(pos)->is_local(i0, i1, i2, i3)) continue;
                      unique_ptr<double[]> data0(new double[denom_[istate]->at(pos)->get_size(i0, i1, i2, i3)]);
                      size_t iall = 0;
                      for (int j3 = i3.offset(); j3 != i3.offset()+i3.size(); ++j3)
                        for (int j2 = i2.offset(); j2 != i2.offset()+i2.size(); ++j2)
                          for (int j1 = i1.offset(); j1 != i1.offset()+i1.size(); ++j1)
                            for (int j0 = i0.offset(); j0 != i0.offset()+i0.size(); ++j0, ++iall)
                              data0[iall] = - eig_[j0] - eig_[j2] + eig_[j1] + eig_[j3] + e0loc;
                      denom_[istate]->at(pos)->put_block(data0, i0, i1, i2, i3);
                    }
              }
            }
            break;
      }
    }
  }
  mpi__->barrier();
  if (auto_rt::pt2_denom_mode() == 1 && sssr_ && imag_ && shift_ != 0.0 && mpi__->size() == 1) {
    auto dview = denom_view();
    double max_diff = 0.0;
    for (int ist = 0; ist != static_cast<int>(nstates_); ++ist) {
      for (int iext = Excitations::arbs; iext != Excitations::total; ++iext) {
        const double dval = dview->verify_against_tensor(ist, iext, *denom_[ist]->at(iext));
        if (dval > max_diff) max_diff = dval;
      }
    }
    cout << "PT2_DENOM_CHECK PASS states=" << nstates_ << " max_diff=" << scientific << setprecision(3) << max_diff << fixed << endl;
  }
}


void Orthogonal_Basis::transform_to_orthogonal(shared_ptr<const MultiTensor_<double>> t, int istate) {
  ensure_state_data(istate);
  // we put the transformed data in data_[istate].
  if (parallel_ortho_enabled() && mpi__->size() == 1) {
    const int nth = ::bagel::thread_budget::worker_threads();
    auto& mt = *data_[istate];
    for (size_t s = 0; s < mt.nref(); ++s) {
      mt.fac(s) = 0.0;
      if (!mt.at(s)) continue;
      auto& win = mt.at(s)->storage_window();
      RMAWindow<double>::visit_local({&win}, {&win},
          [nth](size_t n, const vector<const double*>&, const vector<double*>& out) {
            double* p = out[0];
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(n >= 16384 && nth > 1)
#endif
            for (size_t j = 0; j < n; ++j)
              p[j] = 0.0;
          });
    }
  } else {
    data_[istate]->zero();
  }
  const bool allow_b07 =
      auto_rt::pt2_fuse_other_enabled() && sssr_ && imag_ && shift_ != 0.0 && mpi__->size() == 1;
  transform_to_orthogonal_sectors_0_to_6(t, istate, allow_b07);

  for (int ist = 0; ist != nstates_; ++ist) {
    if (!t->at(ist)) continue;
    shared_ptr<const Tensor_<double>> tensor = t->at(ist);
    if (!sssr_ || ist == istate) {
      const int pos = Excitations::aibj + (sssr_ ? 0 : ist);
      auto dst = data_[istate]->at(pos);
      if (!dst) continue;
      auto src = tensor;
      if (ortho_fast_kernels_enabled() && mpi__->size() == 1) {
        struct T4 { size_t n0, n1, n2, n3, s0, s1, doff; };
        vector<T4> tiles;
        for (auto& i3 : virt_)
          for (auto& i2 : closed_)
            for (auto& i1 : virt_)
              for (auto& i0 : closed_)
                if (dst->is_local(i0, i1, i2, i3) && src->exists(i0, i1, i2, i3) && src->exists(i0, i3, i2, i1))
                  tiles.push_back(T4{i0.size(), i1.size(), i2.size(), i3.size(),
                      block_offset(*src, i0, i1, i2, i3),
                      block_offset(*src, i0, i3, i2, i1),
                      block_offset(*dst, i0, i1, i2, i3)});
        const double* sbase = src->storage_window().local_data();
        auto& dwin = dst->storage_window();
        RMAWindow<double>::visit_local({&dwin}, {&dwin},
            [&](size_t, const vector<const double*>&, const vector<double*>& outp) {
              double* dbase = outp[0];
              constexpr double c0 = 2.0 / 12.0;
              constexpr double c1 = 1.0 / 12.0;
              run_parallel_tiles(tiles.size(), [&](size_t idx) {
                const auto& tb = tiles[idx];
                const size_t n0 = tb.n0, n1 = tb.n1, n2 = tb.n2, n3 = tb.n3;
                const double* p0 = sbase + tb.s0;
                const double* p1 = sbase + tb.s1;
                double* pd = dbase + tb.doff;
                for (size_t j3 = 0; j3 < n3; ++j3)
                  for (size_t j2 = 0; j2 < n2; ++j2)
                    for (size_t j1 = 0; j1 < n1; ++j1) {
                      const size_t off0 = n0 * (j1 + n1 * (j2 + n2 * j3));
                      const size_t off1 = n0 * (j3 + n3 * (j2 + n2 * j1));
                      const double* a0 = p0 + off0;
                      const double* a1 = p1 + off1;
                      double* ad = pd + off0;
#ifdef _OPENMP
                      #pragma omp simd
#endif
                      for (size_t j0 = 0; j0 < n0; ++j0)
                        ad[j0] += c0 * a0[j0] + c1 * a1[j0];
                    }
              });
            });
      } else if (parallel_ortho_enabled() && mpi__->size() == 1) {
        struct T4 { Index i0, i1, i2, i3; };
        vector<T4> tiles;
        for (auto& i3 : virt_)
          for (auto& i2 : closed_)
            for (auto& i1 : virt_)
              for (auto& i0 : closed_)
                if (dst->is_local(i0, i1, i2, i3) && src->exists(i0, i1, i2, i3) && src->exists(i0, i3, i2, i1))
                  tiles.push_back(T4{i0, i1, i2, i3});
        run_parallel_tiles(tiles.size(), [&](size_t idx) {
          const auto& tb = tiles[idx];
          unique_ptr<double[]> data0 = src->get_block(tb.i0, tb.i1, tb.i2, tb.i3);
          const unique_ptr<double[]> data1 = src->get_block(tb.i0, tb.i3, tb.i2, tb.i1);
          sort_indices<0,3,2,1,2,12,1,12>(data1, data0, tb.i0.size(), tb.i3.size(), tb.i2.size(), tb.i1.size());
          dst->add_block(data0, tb.i0, tb.i1, tb.i2, tb.i3);
        });
      } else {
        for (auto& i3 : virt_)
          for (auto& i2 : closed_)
            for (auto& i1 : virt_)
              for (auto& i0 : closed_) {
                if (!dst->is_local(i0, i1, i2, i3) || !src->exists(i0, i1, i2, i3) || !src->exists(i0, i3, i2, i1)) continue;
                unique_ptr<double[]> data0 = src->get_block(i0, i1, i2, i3);
                const unique_ptr<double[]> data1 = src->get_block(i0, i3, i2, i1);
                sort_indices<0,3,2,1,2,12,1,12>(data1, data0, i0.size(), i3.size(), i2.size(), i1.size());
                dst->add_block(data0, i0, i1, i2, i3);
              }
      }
    }
  }
  mpi__->barrier();
}


void Orthogonal_Basis::transform_to_orthogonal_fused(
    shared_ptr<const MultiTensor_<double>> work,
    shared_ptr<const Tensor_<double>> t_red,
    shared_ptr<const Orthogonal_Basis> amp,
    const int istate,
    const double e0loc) {
  ensure_state_data(istate);
  const int nth = ::bagel::thread_budget::worker_threads();
  const double shift2 = shift_ * shift_;
  auto& mt = *data_[istate];
  for (size_t s = 0; s < mt.nref(); ++s) mt.fac(s) = 0.0;
  // Sectors 0..6: fuse zeroing + add_shift via dst = shift2 * amp
  for (int iext = Excitations::arbs; iext != Excitations::aibj; ++iext) {
    auto src = amp->data(istate)->at(iext);
    auto dst = mt.at(iext);
    RMAWindow<double>::visit_local({&src->storage_window()}, {&dst->storage_window()},
        [nth, shift2](size_t n, const vector<const double*>& in, const vector<double*>& outp) {
          const double* sp = in[0];
          double* dp = outp[0];
#ifdef _OPENMP
          #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(n >= 16384 && nth > 1)
#endif
          for (size_t j = 0; j < n; ++j)
            dp[j] = shift2 * sp[j];
        });
  }
  transform_to_orthogonal_sectors_0_to_6(work, istate, auto_rt::pt2_fuse_other_enabled());

  // Sector 7 (aibj): unordered virtual pairs (b1 <= b3) fused diagonal + to_orth + add_shift
  auto w_ten = work->at(istate);
  auto a_ten = amp->data(istate)->at(Excitations::aibj);
  auto d_ten = mt.at(Excitations::aibj);
  if (w_ten && t_red && a_ten && d_ten) {
    struct VP {
      size_t n0, n1, n2, n3, o0, o1, o2, o3;
      size_t w0, w1, t0, t1, a0, a1, d0, d1;
      bool diag_pair;
    };
    const int nv = virt_.nblock();
    vector<VP> tiles;
    tiles.reserve(static_cast<size_t>(closed_.nblock() * closed_.nblock() * nv * (nv + 1) / 2));
    for (int b3 = 0; b3 < nv; ++b3) {
      const Index& i3 = virt_.range(b3);
      for (int b1 = 0; b1 <= b3; ++b1) {
        const Index& i1 = virt_.range(b1);
        for (const auto& i2 : closed_) {
          for (const auto& i0 : closed_) {
            if (!d_ten->is_local(i0, i1, i2, i3)) continue;
            const bool dp = (b1 == b3);
            tiles.push_back(VP{
                i0.size(), i1.size(), i2.size(), i3.size(),
                i0.offset(), i1.offset(), i2.offset(), i3.offset(),
                block_offset(*w_ten, i0, i1, i2, i3),
                dp ? size_t(0) : block_offset(*w_ten, i0, i3, i2, i1),
                block_offset(*t_red, i0, i1, i2, i3),
                dp ? size_t(0) : block_offset(*t_red, i0, i3, i2, i1),
                block_offset(*a_ten, i0, i1, i2, i3),
                dp ? size_t(0) : block_offset(*a_ten, i0, i3, i2, i1),
                block_offset(*d_ten, i0, i1, i2, i3),
                dp ? size_t(0) : block_offset(*d_ten, i0, i3, i2, i1),
                dp});
          }
        }
      }
    }
    const double* wbase = w_ten->storage_window().local_data();
    const double* tbase = t_red->storage_window().local_data();
    const double* abase = a_ten->storage_window().local_data();
    const double* eig_ptr = eig_.data();
    auto& dwin = d_ten->storage_window();
    RMAWindow<double>::visit_local({&dwin}, {&dwin},
        [&](size_t, const vector<const double*>&, const vector<double*>& outp) {
          double* dbase = outp[0];
          constexpr double c0 = 2.0 / 12.0;
          constexpr double c1 = 1.0 / 12.0;
          run_parallel_tiles(tiles.size(), [&](size_t idx) {
            const VP& vp = tiles[idx];
            const size_t n0 = vp.n0, n1 = vp.n1, n2 = vp.n2, n3 = vp.n3;
            const size_t o0 = vp.o0, o1 = vp.o1, o2 = vp.o2, o3 = vp.o3;
            const double* pw0 = wbase + vp.w0;
            const double* pt0 = tbase + vp.t0;
            const double* pa0 = abase + vp.a0;
            double* pd0 = dbase + vp.d0;
            const double* ep = eig_ptr + o0;
            if (!vp.diag_pair) {
              const double* pw1 = wbase + vp.w1;
              const double* pt1 = tbase + vp.t1;
              const double* pa1 = abase + vp.a1;
              double* pd1 = dbase + vp.d1;
              for (size_t j3 = 0; j3 < n3; ++j3) {
                const double e3 = eig_ptr[o3 + j3];
                for (size_t j2 = 0; j2 < n2; ++j2) {
                  const double e2 = e0loc - eig_ptr[o2 + j2];
                  for (size_t j1 = 0; j1 < n1; ++j1) {
                    const double e1 = eig_ptr[o1 + j1];
                    const double e321_0 = (e2 + e3) + e1;
                    const double e321_1 = (e2 + e1) + e3;
                    const size_t off0 = n0 * (j1 + n1 * (j2 + n2 * j3));
                    const size_t off1 = n0 * (j3 + n3 * (j2 + n2 * j1));
                    const double* t0p = pt0 + off0;
                    const double* t1p = pt1 + off1;
                    const double* w0p = pw0 + off0;
                    const double* w1p = pw1 + off1;
                    const double* a0p = pa0 + off0;
                    const double* a1p = pa1 + off1;
                    double* d0p = pd0 + off0;
                    double* d1p = pd1 + off1;
#ifdef _OPENMP
                    #pragma omp simd
#endif
                    for (size_t j0 = 0; j0 < n0; ++j0) {
                      const double tv0 = t0p[j0];
                      const double tv1 = t1p[j0];
                      const double eo = ep[j0];
                      const double dv0 = e321_0 - eo;
                      const double dv1 = e321_1 - eo;
                      const double r0 = w0p[j0] + dv0 * (8.0 * tv0 - 4.0 * tv1);
                      const double r1 = w1p[j0] + dv1 * (8.0 * tv1 - 4.0 * tv0);
                      d0p[j0] = (c0 * r0 + c1 * r1) + shift2 * a0p[j0];
                      d1p[j0] = (c0 * r1 + c1 * r0) + shift2 * a1p[j0];
                    }
                  }
                }
              }
            } else {
              for (size_t j3 = 0; j3 < n3; ++j3) {
                const double e3 = eig_ptr[o3 + j3];
                for (size_t j2 = 0; j2 < n2; ++j2) {
                  const double e2 = e0loc - eig_ptr[o2 + j2];
                  for (size_t j1 = 0; j1 < j3; ++j1) {
                    const double e1 = eig_ptr[o1 + j1];
                    const double e321_0 = (e2 + e3) + e1;
                    const double e321_1 = (e2 + e1) + e3;
                    const size_t off0 = n0 * (j1 + n1 * (j2 + n2 * j3));
                    const size_t off1 = n0 * (j3 + n3 * (j2 + n2 * j1));
                    const double* t0p = pt0 + off0;
                    const double* t1p = pt0 + off1;
                    const double* w0p = pw0 + off0;
                    const double* w1p = pw0 + off1;
                    const double* a0p = pa0 + off0;
                    const double* a1p = pa0 + off1;
                    double* d0p = pd0 + off0;
                    double* d1p = pd0 + off1;
#ifdef _OPENMP
                    #pragma omp simd
#endif
                    for (size_t j0 = 0; j0 < n0; ++j0) {
                      const double tv0 = t0p[j0];
                      const double tv1 = t1p[j0];
                      const double eo = ep[j0];
                      const double dv0 = e321_0 - eo;
                      const double dv1 = e321_1 - eo;
                      const double r0 = w0p[j0] + dv0 * (8.0 * tv0 - 4.0 * tv1);
                      const double r1 = w1p[j0] + dv1 * (8.0 * tv1 - 4.0 * tv0);
                      d0p[j0] = (c0 * r0 + c1 * r1) + shift2 * a0p[j0];
                      d1p[j0] = (c0 * r1 + c1 * r0) + shift2 * a1p[j0];
                    }
                  }
                  {
                    const size_t j1 = j3;
                    const double e321_0 = (e2 + e3) + e3;
                    const size_t off0 = n0 * (j1 + n1 * (j2 + n2 * j3));
                    const double* t0p = pt0 + off0;
                    const double* w0p = pw0 + off0;
                    const double* a0p = pa0 + off0;
                    double* d0p = pd0 + off0;
#ifdef _OPENMP
                    #pragma omp simd
#endif
                    for (size_t j0 = 0; j0 < n0; ++j0) {
                      const double tv0 = t0p[j0];
                      const double dv0 = e321_0 - ep[j0];
                      const double r0 = w0p[j0] + dv0 * (8.0 * tv0 - 4.0 * tv0);
                      d0p[j0] = (c0 * r0 + c1 * r0) + shift2 * a0p[j0];
                    }
                  }
                }
              }
            }
          });
        });
  }
  mpi__->barrier();
}


void Orthogonal_Basis::transform_to_orthogonal_sectors_0_to_6(
    shared_ptr<const MultiTensor_<double>> t, const int istate, const bool allow_b07) {
  const bool fast_0_to_2 = (ortho_fast_kernels_enabled() || auto_rt::pt2_fuse_orth_enabled()) && mpi__->size() == 1;
  const bool fast_3_to_6 = allow_b07 && mpi__->size() == 1;
  for (int ist = 0; ist != nstates_; ++ist) {
    if (!t->at(ist)) continue;
    for (int iext = Excitations::arbs; iext != Excitations::aibj; ++iext) {
      const int dataindex = sssr_ ? iext + istate * Excitations::total : iext;
      shared_ptr<const Tensor_<double>> tensor = t->at(ist);
      const MatView ishalf = shalf(iext, ist);
      switch(iext) {
        case Excitations::arbs:
          for (auto& i2 : active_)
            for (auto& i0 : active_) {
              auto create_transp = [this](const MatView shalf, const Index& I0, const Index& I2, const Index& I0o) {
                unique_ptr<double[]> out(new double[I0.size()*I2.size()*I0o.size()]);
                for (int j2 = I2.offset(), k = 0; j2 != I2.offset()+I2.size(); ++j2)
                  for (int j0 = I0.offset(); j0 != I0.offset()+I0.size(); ++j0, ++k)
                    copy_n(shalf.element_ptr(I0o.offset(),(j0-nclosed_)+(j2-nclosed_)*nact_),
                           I0o.size(), out.get()+I0o.size()*k);
                return move(out);
              };
              for (auto& i0o : interm_[dataindex]) {
                unique_ptr<double[]> transp = create_transp(ishalf, i0, i2, i0o);
                auto dst = data_[istate]->at(iext);
                if (fast_0_to_2) {
                  struct T2 { Index i1, i3; size_t soff, doff; };
                  vector<T2> tiles;
                  for (auto& i3 : virt_)
                    for (auto& i1 : virt_)
                      if (dst->is_local(i0o, i1, i3))
                        tiles.push_back(T2{i1, i3, block_offset(*tensor, i0, i1, i2, i3), block_offset(*dst, i0o, i1, i3)});
                  const double* sbase = tensor->storage_window().local_data();
                  auto& dwin = dst->storage_window();
                  RMAWindow<double>::visit_local({&dwin}, {&dwin},
                      [&](size_t, const vector<const double*>&, const vector<double*>& outp) {
                        double* dbase = outp[0];
                        run_parallel_tiles_ws(tiles.size(), [&](size_t idx, OrthoWorkspace& ws) {
                          const auto& tb = tiles[idx];
                          const size_t n0 = i0.size(), n1 = tb.i1.size(), n2 = i2.size(), n3 = tb.i3.size(), n0o = i0o.size();
                          double* data1 = ws.buf0(n0 * n1 * n2 * n3);
                          sort_indices<0,2,1,3,0,1,1,1>(sbase + tb.soff, data1, n0, n1, n2, n3);
                          btas::gemm_impl<true>::call(CblasColMajor, CblasNoTrans, CblasNoTrans, n0o, n1 * n3, n0 * n2,
                                                      sqrt(0.5), transp.get(), n0o, data1, n0 * n2, 1.0, dbase + tb.doff, n0o);
                        });
                      });
                } else if (parallel_ortho_enabled() && mpi__->size() == 1) {
                  struct T2 { Index i1, i3; };
                  vector<T2> tiles;
                  for (auto& i3 : virt_)
                    for (auto& i1 : virt_)
                      if (dst->is_local(i0o, i1, i3)) tiles.push_back(T2{i1, i3});
                  run_parallel_tiles(tiles.size(), [&](size_t idx) {
                    const Index& i1 = tiles[idx].i1;
                    const Index& i3 = tiles[idx].i3;
                    const size_t blocksize = tensor->get_size(i0, i1, i2, i3);
                    const unique_ptr<double[]> data0 = tensor->get_block(i0, i1, i2, i3);
                    unique_ptr<double[]> data1(new double[blocksize]);
                    sort_indices<0,2,1,3,0,1,1,1>(data0, data1, i0.size(), i1.size(), i2.size(), i3.size());
                    unique_ptr<double[]> interm(new double[i1.size()*i3.size()*i0o.size()]);
                    btas::gemm_impl<true>::call(CblasColMajor, CblasNoTrans, CblasNoTrans, i0o.size(), i1.size()*i3.size(), i0.size()*i2.size(),
                                                sqrt(0.5), transp.get(), i0o.size(), data1.get(), i0.size()*i2.size(), 0.0, interm.get(), i0o.size());
                    dst->add_block(interm, i0o, i1, i3);
                  });
                } else {
                  for (auto& i3 : virt_)
                    for (auto& i1 : virt_) {
                      if (!dst->is_local(i0o, i1, i3)) continue;
                      const size_t blocksize = tensor->get_size(i0, i1, i2, i3);
                      const unique_ptr<double[]> data0 = tensor->get_block(i0, i1, i2, i3);
                      unique_ptr<double[]> data1(new double[blocksize]);
                      // i0 i2 to be contracted
                      sort_indices<0,2,1,3,0,1,1,1>(data0, data1, i0.size(), i1.size(), i2.size(), i3.size());
                      unique_ptr<double[]> interm(new double[i1.size()*i3.size()*i0o.size()]);
                      btas::gemm_impl<true>::call(CblasColMajor, CblasNoTrans, CblasNoTrans, i0o.size(), i1.size()*i3.size(), i0.size()*i2.size(),
                                                  sqrt(0.5), transp.get(), i0o.size(), data1.get(), i0.size()*i2.size(), 0.0, interm.get(), i0o.size());
                      dst->add_block(interm, i0o, i1, i3);
                    }
                }
              }
            }
          break;
        case Excitations::arbi:
          for (auto& i0 : active_) {
            auto create_transp = [this](const MatView shalf, const Index& I0, const Index& I0o) {
              unique_ptr<double[]> out(new double[I0.size()*I0o.size()]);
              for (int j0 = I0.offset(), k = 0; j0 != I0.offset()+I0.size(); ++j0, ++k)
                copy_n(shalf.element_ptr(I0o.offset(), j0-nclosed_), I0o.size(), out.get()+I0o.size()*k);
              return move(out);
            };
            for (auto& i0o : interm_[dataindex]) {
              unique_ptr<double[]> transp = create_transp(ishalf, i0, i0o);
              auto dst = data_[istate]->at(iext);
              if (fast_0_to_2) {
                struct T3 { Index i1, i2, i3; size_t s0, s1, doff; };
                vector<T3> tiles;
                for (auto& i3 : virt_)
                  for (auto& i2 : closed_)
                    for (auto& i1 : virt_)
                      if (dst->is_local(i0o, i1, i2, i3))
                        tiles.push_back(T3{i1, i2, i3,
                            block_offset(*tensor, i2, i3, i0, i1),
                            block_offset(*tensor, i2, i1, i0, i3),
                            block_offset(*dst, i0o, i1, i2, i3)});
                const double* sbase = tensor->storage_window().local_data();
                auto& dwin = dst->storage_window();
                RMAWindow<double>::visit_local({&dwin}, {&dwin},
                    [&](size_t, const vector<const double*>&, const vector<double*>& outp) {
                      double* dbase = outp[0];
                      run_parallel_tiles_ws(tiles.size(), [&](size_t idx, OrthoWorkspace& ws) {
                        const auto& tb = tiles[idx];
                        const size_t n0 = i0.size(), n1 = tb.i1.size(), n2 = tb.i2.size(), n3 = tb.i3.size(), n0o = i0o.size();
                        double* data2 = ws.buf0(n0 * n1 * n2 * n3);
                        sort_indices<2,3,0,1,0,1,1,1>(sbase + tb.s0, data2, n2, n3, n0, n1);
                        sort_indices<2,1,0,3,2,3,1,3>(sbase + tb.s1, data2, n2, n1, n0, n3);
                        btas::gemm_impl<true>::call(CblasColMajor, CblasNoTrans, CblasNoTrans, n0o, n1 * n2 * n3, n0,
                                                    1.0, transp.get(), n0o, data2, n0, 1.0, dbase + tb.doff, n0o);
                      });
                    });
              } else if (parallel_ortho_enabled() && mpi__->size() == 1) {
                struct T3 { Index i1, i2, i3; };
                vector<T3> tiles;
                for (auto& i3 : virt_)
                  for (auto& i2 : closed_)
                    for (auto& i1 : virt_)
                      if (dst->is_local(i0o, i1, i2, i3)) tiles.push_back(T3{i1, i2, i3});
                run_parallel_tiles(tiles.size(), [&](size_t idx) {
                  const Index& i1 = tiles[idx].i1;
                  const Index& i2 = tiles[idx].i2;
                  const Index& i3 = tiles[idx].i3;
                  const size_t blocksize = tensor->get_size(i2, i3, i0, i1);
                  const unique_ptr<double[]> data0 = tensor->get_block(i2, i3, i0, i1);
                  unique_ptr<double[]> data2(new double[blocksize]);
                  sort_indices<2,3,0,1,0,1,1,1>(data0, data2, i2.size(), i3.size(), i0.size(), i1.size());
                  const unique_ptr<double[]> data1 = tensor->get_block(i2, i1, i0, i3);
                  sort_indices<2,1,0,3,2,3,1,3>(data1, data2, i2.size(), i1.size(), i0.size(), i3.size());
                  unique_ptr<double[]> interm(new double[i1.size()*i2.size()*i3.size()*i0o.size()]);
                  btas::gemm_impl<true>::call(CblasColMajor, CblasNoTrans, CblasNoTrans, i0o.size(), i1.size()*i2.size()*i3.size(), i0.size(),
                                              1.0, transp.get(), i0o.size(), data2.get(), i0.size(), 0.0, interm.get(), i0o.size());
                  dst->add_block(interm, i0o, i1, i2, i3);
                });
              } else {
                for (auto& i3 : virt_)
                  for (auto& i2 : closed_)
                    for (auto& i1 : virt_) {
                      if (!dst->is_local(i0o, i1, i2, i3)) continue;
                      const size_t blocksize = tensor->get_size(i2, i3, i0, i1);
                      const unique_ptr<double[]> data0 = tensor->get_block(i2, i3, i0, i1);
                      unique_ptr<double[]> data2(new double[blocksize]);
                      // i0 to be contracted
                      sort_indices<2,3,0,1,0,1,1,1>(data0, data2, i2.size(), i3.size(), i0.size(), i1.size());
                      const unique_ptr<double[]> data1 = tensor->get_block(i2, i1, i0, i3);
                      sort_indices<2,1,0,3,2,3,1,3>(data1, data2, i2.size(), i1.size(), i0.size(), i3.size());
                      unique_ptr<double[]> interm(new double[i1.size()*i2.size()*i3.size()*i0o.size()]);
                      btas::gemm_impl<true>::call(CblasColMajor, CblasNoTrans, CblasNoTrans, i0o.size(), i1.size()*i2.size()*i3.size(), i0.size(),
                                                  1.0, transp.get(), i0o.size(), data2.get(), i0.size(), 0.0, interm.get(), i0o.size());
                      dst->add_block(interm, i0o, i1, i2, i3);
                    }
              }
            }
          }
          break;
        case Excitations::airj:
          for (auto& i3 : active_) {
            auto create_transp = [this](const MatView shalf, const Index& I3, const Index& I0o) {
              unique_ptr<double[]> out(new double[I3.size()*I0o.size()]);
              for (int j3 = I3.offset(), k = 0; j3 != I3.offset()+I3.size(); ++j3, ++k)
                copy_n(shalf.element_ptr(I0o.offset(),j3-nclosed_), I0o.size(), out.get()+I0o.size()*k);
              return move(out);
            };
            for (auto& i0o : interm_[dataindex]) {
              unique_ptr<double[]> transp = create_transp(ishalf, i3, i0o);
              auto dst = data_[istate]->at(iext);
              if (fast_0_to_2) {
                struct T3 { Index i0, i1, i2; size_t s0, s1, doff; };
                vector<T3> tiles;
                for (auto& i2 : closed_)
                  for (auto& i1 : virt_)
                    for (auto& i0 : closed_)
                      if (dst->is_local(i0o, i0, i1, i2))
                        tiles.push_back(T3{i0, i1, i2,
                            block_offset(*tensor, i2, i3, i0, i1),
                            block_offset(*tensor, i0, i3, i2, i1),
                            block_offset(*dst, i0o, i0, i1, i2)});
                const double* sbase = tensor->storage_window().local_data();
                auto& dwin = dst->storage_window();
                RMAWindow<double>::visit_local({&dwin}, {&dwin},
                    [&](size_t, const vector<const double*>&, const vector<double*>& outp) {
                      double* dbase = outp[0];
                      run_parallel_tiles_ws(tiles.size(), [&](size_t idx, OrthoWorkspace& ws) {
                        const auto& tb = tiles[idx];
                        const size_t n0 = tb.i0.size(), n1 = tb.i1.size(), n2 = tb.i2.size(), n3 = i3.size(), n0o = i0o.size();
                        double* data2 = ws.buf0(n0 * n1 * n2 * n3);
                        sort_indices<1,2,3,0,0,1,1,1>(sbase + tb.s0, data2, n2, n3, n0, n1);
                        sort_indices<1,0,3,2,2,3,1,3>(sbase + tb.s1, data2, n0, n3, n2, n1);
                        btas::gemm_impl<true>::call(CblasColMajor, CblasNoTrans, CblasNoTrans, n0o, n0 * n1 * n2, n3,
                                                    1.0, transp.get(), n0o, data2, n3, 1.0, dbase + tb.doff, n0o);
                      });
                    });
              } else if (parallel_ortho_enabled() && mpi__->size() == 1) {
                struct T3 { Index i0, i1, i2; };
                vector<T3> tiles;
                for (auto& i2 : closed_)
                  for (auto& i1 : virt_)
                    for (auto& i0 : closed_)
                      if (dst->is_local(i0o, i0, i1, i2)) tiles.push_back(T3{i0, i1, i2});
                run_parallel_tiles(tiles.size(), [&](size_t idx) {
                  const Index& i0 = tiles[idx].i0;
                  const Index& i1 = tiles[idx].i1;
                  const Index& i2 = tiles[idx].i2;
                  const size_t blocksize = tensor->get_size(i2, i3, i0, i1);
                  const unique_ptr<double[]> data0 = tensor->get_block(i2, i3, i0, i1);
                  unique_ptr<double[]> data2(new double[blocksize]);
                  sort_indices<1,2,3,0,0,1,1,1>(data0, data2, i2.size(), i3.size(), i0.size(), i1.size());
                  const unique_ptr<double[]> data1 = tensor->get_block(i0, i3, i2, i1);
                  sort_indices<1,0,3,2,2,3,1,3>(data1, data2, i0.size(), i3.size(), i2.size(), i1.size());
                  unique_ptr<double[]> interm(new double[i0.size()*i1.size()*i2.size()*i0o.size()]);
                  btas::gemm_impl<true>::call(CblasColMajor, CblasNoTrans, CblasNoTrans, i0o.size(), i0.size()*i1.size()*i2.size(), i3.size(),
                                              1.0, transp.get(), i0o.size(), data2.get(), i3.size(), 0.0, interm.get(), i0o.size());
                  dst->add_block(interm, i0o, i0, i1, i2);
                });
              } else {
                for (auto& i2 : closed_)
                  for (auto& i1 : virt_)
                    for (auto& i0 : closed_) {
                      if (!dst->is_local(i0o, i0, i1, i2)) continue;
                      const size_t blocksize = tensor->get_size(i2, i3, i0, i1);
                      const unique_ptr<double[]> data0 = tensor->get_block(i2, i3, i0, i1);
                      unique_ptr<double[]> data2(new double[blocksize]);
                      // i3 to be contracted
                      sort_indices<1,2,3,0,0,1,1,1>(data0, data2, i2.size(), i3.size(), i0.size(), i1.size());
                      const unique_ptr<double[]> data1 = tensor->get_block(i0, i3, i2, i1);
                      sort_indices<1,0,3,2,2,3,1,3>(data1, data2, i0.size(), i3.size(), i2.size(), i1.size());
                      unique_ptr<double[]> interm(new double[i0.size()*i1.size()*i2.size()*i0o.size()]);
                      btas::gemm_impl<true>::call(CblasColMajor, CblasNoTrans, CblasNoTrans, i0o.size(), i0.size()*i1.size()*i2.size(), i3.size(),
                                                  1.0, transp.get(), i0o.size(), data2.get(), i3.size(), 0.0, interm.get(), i0o.size());
                      dst->add_block(interm, i0o, i0, i1, i2);
                    }
              }
            }
          }
          break;
        case Excitations::risj:
          if (fast_3_to_6) {
            auto dst = data_[istate]->at(iext);
            const double* sbase = tensor->storage_window().local_data();
            auto& dwin = dst->storage_window();
            RMAWindow<double>::visit_local({&dwin}, {&dwin},
                [&](size_t, const vector<const double*>&, const vector<double*>& outp) {
                  double* dbase = outp[0];
                  struct T2 { Index i0, i2; size_t soff, doff; };
                  vector<T2> tiles;
                  for (auto& i3 : active_)
                    for (auto& i1 : active_)
                      for (auto& i0o : interm_[dataindex]) {
                        unique_ptr<double[]> transp(new double[i1.size() * i3.size() * i0o.size()]);
                        for (int j3 = i3.offset(), k = 0; j3 != i3.offset() + i3.size(); ++j3)
                          for (int j1 = i1.offset(); j1 != i1.offset() + i1.size(); ++j1, ++k)
                            copy_n(ishalf.element_ptr(i0o.offset(), (j1 - nclosed_) + (j3 - nclosed_) * nact_),
                                   i0o.size(), transp.get() + i0o.size() * k);
                        tiles.clear();
                        for (auto& i2 : closed_)
                          for (auto& i0 : closed_)
                            if (dst->is_local(i0o, i0, i2))
                              tiles.push_back(T2{i0, i2,
                                  block_offset(*tensor, i0, i1, i2, i3),
                                  block_offset(*dst, i0o, i0, i2)});
                        run_parallel_tiles_ws(tiles.size(), [&](size_t idx, OrthoWorkspace& ws) {
                          const auto& tb = tiles[idx];
                          const size_t n0 = tb.i0.size(), n1 = i1.size(), n2 = tb.i2.size(), n3 = i3.size(), n0o = i0o.size();
                          double* data1 = ws.buf0(n0 * n1 * n2 * n3);
                          sort_indices<1,3,0,2,0,1,1,1>(sbase + tb.soff, data1, n0, n1, n2, n3);
                          btas::gemm_impl<true>::call(CblasColMajor, CblasNoTrans, CblasNoTrans, n0o, n0 * n2, n1 * n3,
                                                      sqrt(0.5), transp.get(), n0o, data1, n1 * n3, 1.0, dbase + tb.doff, n0o);
                        });
                      }
                });
            break;
          }
          for (auto& i3 : active_)
            for (auto& i1 : active_) {
              auto create_transp = [this](const MatView shalf, const Index& I1, const Index& I3, const Index& I0o) {
                unique_ptr<double[]> out(new double[I1.size()*I3.size()*I0o.size()]);
                for (int j3 = I3.offset(), k = 0; j3 != I3.offset()+I3.size(); ++j3)
                  for (int j1 = I1.offset(); j1 != I1.offset()+I1.size(); ++j1, ++k)
                    copy_n(shalf.element_ptr(I0o.offset(),(j1-nclosed_)+(j3-nclosed_)*nact_),
                           I0o.size(), out.get()+I0o.size()*k);
                return move(out);
              };
              for (auto& i0o : interm_[dataindex]) {
                unique_ptr<double[]> transp = create_transp(ishalf, i1, i3, i0o);
                for (auto& i2 : closed_)
                  for (auto& i0 : closed_) {
                    if (!data_[istate]->at(iext)->is_local(i0o, i0, i2)) continue;
                    const size_t blocksize = tensor->get_size(i0, i1, i2, i3);
                    const unique_ptr<double[]> data0 = tensor->get_block(i0, i1, i2, i3);
                    unique_ptr<double[]> data1(new double[blocksize]);
                    // i1 i3 to be contracted
                    sort_indices<1,3,0,2,0,1,1,1>(data0, data1, i0.size(), i1.size(), i2.size(), i3.size());
                    unique_ptr<double[]> interm(new double[i0.size()*i2.size()*i0o.size()]);
                    btas::gemm_impl<true>::call(CblasColMajor, CblasNoTrans, CblasNoTrans, i0o.size(), i0.size()*i2.size(), i1.size()*i3.size(),
                                                sqrt(0.5), transp.get(), i0o.size(), data1.get(), i1.size()*i3.size(), 0.0, interm.get(), i0o.size());
                    data_[istate]->at(iext)->add_block(interm, i0o, i0, i2);
                  }
              }
            }
          break;
        case Excitations::airs:
          if (fast_3_to_6) {
            auto dst = data_[istate]->at(iext);
            const double* sbase = tensor->storage_window().local_data();
            auto& dwin = dst->storage_window();
            RMAWindow<double>::visit_local({&dwin}, {&dwin},
                [&](size_t, const vector<const double*>&, const vector<double*>& outp) {
                  double* dbase = outp[0];
                  struct T2 { Index i0, i1; size_t s0, s1, doff; };
                  vector<T2> tiles;
                  for (auto& i3 : active_)
                    for (auto& i2 : active_)
                      for (auto& i0o : interm_[dataindex]) {
                        unique_ptr<double[]> transp(new double[i2.size() * i3.size() * i0o.size() * 2]);
                        for (int j3 = i3.offset(), k = 0; j3 != i3.offset() + i3.size(); ++j3)
                          for (int j2 = i2.offset(); j2 != i2.offset() + i2.size(); ++j2, ++k) {
                            copy_n(ishalf.element_ptr(i0o.offset(), (j2 - nclosed_) + (j3 - nclosed_) * nact_),
                                   i0o.size(), transp.get() + i0o.size() * k);
                            copy_n(ishalf.element_ptr(i0o.offset(), (j2 - nclosed_) + (j3 - nclosed_) * nact_ + nact_ * nact_),
                                   i0o.size(), transp.get() + i0o.size() * (k + i2.size() * i3.size()));
                          }
                        tiles.clear();
                        for (auto& i1 : virt_)
                          for (auto& i0 : closed_)
                            if (dst->is_local(i0o, i0, i1))
                              tiles.push_back(T2{i0, i1,
                                  block_offset(*tensor, i2, i3, i0, i1),
                                  block_offset(*tensor, i0, i3, i2, i1),
                                  block_offset(*dst, i0o, i0, i1)});
                        run_parallel_tiles_ws(tiles.size(), [&](size_t idx, OrthoWorkspace& ws) {
                          const auto& tb = tiles[idx];
                          const size_t n0 = tb.i0.size(), n1 = tb.i1.size(), n2 = i2.size(), n3 = i3.size(), n0o = i0o.size();
                          const size_t bsz = n0 * n1 * n2 * n3;
                          double* data2 = ws.buf0(bsz * 2);
                          sort_indices<2,3,0,1,0,1,1,1>(sbase + tb.s0, data2, n2, n3, n0, n1);
                          sort_indices<0,3,2,1,0,1,1,1>(sbase + tb.s1, data2 + bsz, n0, n3, n2, n1);
                          double* interm = ws.buf1(n0 * n1 * n0o);
                          btas::gemm_impl<true>::call(CblasColMajor, CblasNoTrans, CblasTrans,
                              n0 * n1, n0o, n2 * n3 * 2, 1.0, data2, n0 * n1,
                              transp.get(), n0o, 0.0, interm, n0 * n1);
                          sort_indices<2,0,1,1,1,1,1>(interm, dbase + tb.doff, n0, n1, n0o);
                        });
                      }
                });
            break;
          }
          for (auto& i3 : active_)
            for (auto& i2 : active_) {
              auto create_transp = [this](const MatView shalf, const Index& I2, const Index& I3, const Index& I0o) {
                unique_ptr<double[]> out(new double[I2.size()*I3.size()*I0o.size()*2]);
                for (int j3 = I3.offset(), k = 0; j3 != I3.offset()+I3.size(); ++j3)
                  for (int j2 = I2.offset(); j2 != I2.offset()+I2.size(); ++j2, ++k) {
                    copy_n(shalf.element_ptr(I0o.offset(), (j2-nclosed_)+(j3-nclosed_)*nact_),
                           I0o.size(), out.get()+I0o.size()*k);
                    copy_n(shalf.element_ptr(I0o.offset(), (j2-nclosed_)+(j3-nclosed_)*nact_ + nact_*nact_),
                           I0o.size(), out.get()+I0o.size()*(k+I2.size()*I3.size()));
                  }
                return move(out);
              };
              for (auto& i0o : interm_[dataindex]) {
                unique_ptr<double[]> transp = create_transp(ishalf, i2, i3, i0o);
                for (auto& i1 : virt_)
                  for (auto& i0 : closed_) {
                    if (!data_[istate]->at(iext)->is_local(i0o, i0, i1)) continue;
                    const size_t blocksize = tensor->get_size(i2, i3, i0, i1);
                    const unique_ptr<double[]> data0 = tensor->get_block(i2, i3, i0, i1);
                    const unique_ptr<double[]> data1 = tensor->get_block(i0, i3, i2, i1);
                    unique_ptr<double[]> data2(new double[blocksize*2]);
                    // i2 i3 to be contracted
                    sort_indices<2,3,0,1,0,1,1,1>(data0.get(), data2.get()          , i2.size(), i3.size(), i0.size(), i1.size());
                    sort_indices<0,3,2,1,0,1,1,1>(data1.get(), data2.get()+blocksize, i0.size(), i3.size(), i2.size(), i1.size());
                    unique_ptr<double[]> interm(new double[i0.size()*i1.size()*i0o.size()]);
                    unique_ptr<double[]> interm2(new double[i0.size()*i1.size()*i0o.size()]);
                    btas::gemm_impl<true>::call(CblasColMajor, CblasNoTrans, CblasTrans, i0.size()*i1.size(), i0o.size(), i2.size()*i3.size()*2,
                                                1.0, data2.get(), i0.size()*i1.size(), transp.get(), i0o.size(), 0.0, interm.get(), i0.size()*i1.size());
                    sort_indices<2,0,1,0,1,1,1>(interm.get(), interm2.get(), i0.size(), i1.size(), i0o.size());
                    data_[istate]->at(iext)->add_block(interm2, i0o, i0, i1);
                  }
              }
            }
          break;
        case Excitations::arst:
          if (fast_3_to_6) {
            auto dst = data_[istate]->at(iext);
            const double* sbase = tensor->storage_window().local_data();
            auto& dwin = dst->storage_window();
            RMAWindow<double>::visit_local({&dwin}, {&dwin},
                [&](size_t, const vector<const double*>&, const vector<double*>& outp) {
                  double* dbase = outp[0];
                  struct T1 { Index i1; size_t soff, doff; };
                  vector<T1> tiles;
                  for (auto& i3 : active_)
                    for (auto& i2 : active_)
                      for (auto& i0 : active_)
                        for (auto& i0o : interm_[dataindex]) {
                          unique_ptr<double[]> transp(new double[i0.size() * i2.size() * i3.size() * i0o.size()]);
                          for (int j3 = i3.offset(), k = 0; j3 != i3.offset() + i3.size(); ++j3)
                            for (int j2 = i2.offset(); j2 != i2.offset() + i2.size(); ++j2)
                              for (int j0 = i0.offset(); j0 != i0.offset() + i0.size(); ++j0, ++k)
                                copy_n(ishalf.element_ptr(i0o.offset(), j0 - nclosed_ + nact_ * (j2 - nclosed_ + nact_ * (j3 - nclosed_))),
                                       i0o.size(), transp.get() + i0o.size() * k);
                          tiles.clear();
                          for (auto& i1 : virt_)
                            if (dst->is_local(i0o, i1))
                              tiles.push_back(T1{i1,
                                  block_offset(*tensor, i2, i3, i0, i1),
                                  block_offset(*dst, i0o, i1)});
                          run_parallel_tiles_ws(tiles.size(), [&](size_t idx, OrthoWorkspace& ws) {
                            const auto& tb = tiles[idx];
                            const size_t n0 = i0.size(), n1 = tb.i1.size(), n2 = i2.size(), n3 = i3.size(), n0o = i0o.size();
                            double* data1 = ws.buf0(n0 * n1 * n2 * n3);
                            sort_indices<2,0,1,3,0,1,1,1>(sbase + tb.soff, data1, n2, n3, n0, n1);
                            btas::gemm_impl<true>::call(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                n0o, n1, n0 * n2 * n3, 1.0, transp.get(), n0o, data1, n0 * n2 * n3,
                                1.0, dbase + tb.doff, n0o);
                          });
                        }
                });
            break;
          }
          for (auto& i3 : active_)
            for (auto& i2 : active_)
              for (auto& i0 : active_) {
                auto create_transp = [this](const MatView shalf, const Index& I0, const Index& I2, const Index& I3, const Index& I0o) {
                  unique_ptr<double[]> out(new double[I0.size()*I2.size()*I3.size()*I0o.size()]);
                  for (int j3 = I3.offset(), k = 0; j3 != I3.offset()+I3.size(); ++j3)
                    for (int j2 = I2.offset(); j2 != I2.offset()+I2.size(); ++j2)
                      for (int j0 = I0.offset(); j0 != I0.offset()+I0.size(); ++j0, ++k)
                        copy_n(shalf.element_ptr(I0o.offset(),j0-nclosed_+nact_*(j2-nclosed_+nact_*(j3-nclosed_))),
                               I0o.size(), out.get()+I0o.size()*k);
                  return move(out);
                };
                for (auto& i0o : interm_[dataindex]) {
                  unique_ptr<double[]> transp = create_transp(ishalf, i0, i2, i3, i0o);
                  for (auto& i1 : virt_) {
                    if (!data_[istate]->at(iext)->is_local(i0o, i1)) continue;
                    const size_t blocksize = tensor->get_size(i2, i3, i0, i1);
                    const unique_ptr<double[]> data0 = tensor->get_block(i2, i3, i0, i1);
                    unique_ptr<double[]> data1(new double[blocksize]);
                    // i3 i2 i0 to be contracted
                    sort_indices<2,0,1,3,0,1,1,1>(data0, data1, i2.size(), i3.size(), i0.size(), i1.size());
                    unique_ptr<double[]> interm(new double[i1.size()*i0o.size()]);
                    btas::gemm_impl<true>::call(CblasColMajor, CblasNoTrans, CblasNoTrans, i0o.size(), i1.size(), i0.size()*i2.size()*i3.size(),
                                                1.0, transp.get(), i0o.size(), data1.get(), i0.size()*i2.size()*i3.size(), 0.0, interm.get(), i0o.size());
                    data_[istate]->at(iext)->add_block(interm, i0o, i1);
                  }
                }
              }
          break;
        case Excitations::rist:
          if (fast_3_to_6) {
            auto dst = data_[istate]->at(iext);
            const double* sbase = tensor->storage_window().local_data();
            auto& dwin = dst->storage_window();
            RMAWindow<double>::visit_local({&dwin}, {&dwin},
                [&](size_t, const vector<const double*>&, const vector<double*>& outp) {
                  double* dbase = outp[0];
                  struct T1 { Index i2; size_t soff, doff; };
                  vector<T1> tiles;
                  for (auto& i3 : active_)
                    for (auto& i1 : active_)
                      for (auto& i0 : active_)
                        for (auto& i0o : interm_[dataindex]) {
                          unique_ptr<double[]> transp(new double[i0.size() * i1.size() * i3.size() * i0o.size()]);
                          for (int j3 = i3.offset(), k = 0; j3 != i3.offset() + i3.size(); ++j3)
                            for (int j1 = i1.offset(); j1 != i1.offset() + i1.size(); ++j1)
                              for (int j0 = i0.offset(); j0 != i0.offset() + i0.size(); ++j0, ++k)
                                copy_n(ishalf.element_ptr(i0o.offset(), j0 - nclosed_ + nact_ * (j1 - nclosed_ + nact_ * (j3 - nclosed_))),
                                       i0o.size(), transp.get() + i0o.size() * k);
                          tiles.clear();
                          for (auto& i2 : closed_)
                            if (dst->is_local(i0o, i2))
                              tiles.push_back(T1{i2,
                                  block_offset(*tensor, i2, i3, i0, i1),
                                  block_offset(*dst, i0o, i2)});
                          run_parallel_tiles_ws(tiles.size(), [&](size_t idx, OrthoWorkspace& ws) {
                            const auto& tb = tiles[idx];
                            const size_t n0 = i0.size(), n1 = i1.size(), n2 = tb.i2.size(), n3 = i3.size(), n0o = i0o.size();
                            double* data1 = ws.buf0(n0 * n1 * n2 * n3);
                            sort_indices<2,3,1,0,0,1,1,1>(sbase + tb.soff, data1, n2, n3, n0, n1);
                            btas::gemm_impl<true>::call(CblasColMajor, CblasNoTrans, CblasNoTrans,
                                n0o, n2, n0 * n1 * n3, 1.0, transp.get(), n0o, data1, n0 * n1 * n3,
                                1.0, dbase + tb.doff, n0o);
                          });
                        }
                });
            break;
          }
          for (auto& i3 : active_)
            for (auto& i1 : active_)
              for (auto& i0 : active_) {
                auto create_transp = [this](const MatView shalf, const Index& I0, const Index& I1, const Index& I3, const Index& I0o) {
                  unique_ptr<double[]> out(new double[I0.size()*I1.size()*I3.size()*I0o.size()]);
                  for (int j3 = I3.offset(), k = 0; j3 != I3.offset()+I3.size(); ++j3)
                    for (int j1 = I1.offset(); j1 != I1.offset()+I1.size(); ++j1)
                      for (int j0 = I0.offset(); j0 != I0.offset()+I0.size(); ++j0, ++k)
                        copy_n(shalf.element_ptr(I0o.offset(),j0-nclosed_+nact_*(j1-nclosed_+nact_*(j3-nclosed_))),
                               I0o.size(), out.get()+I0o.size()*k);
                  return move(out);
                };
                for (auto& i0o : interm_[dataindex]) {
                  unique_ptr<double[]> transp = create_transp(ishalf, i0, i1, i3, i0o);
                  for (auto& i2 : closed_) {
                    if (!data_[istate]->at(iext)->is_local(i0o, i2)) continue;
                    const size_t blocksize = tensor->get_size(i2, i3, i0, i1);
                    const unique_ptr<double[]> data0 = tensor->get_block(i2, i3, i0, i1);
                    unique_ptr<double[]> data1(new double[blocksize]);
                    // i3 i1 i0 to be contracted
                    sort_indices<2,3,1,0,0,1,1,1>(data0, data1, i2.size(), i3.size(), i0.size(), i1.size());
                    unique_ptr<double[]> interm(new double[i2.size()*i0o.size()]);
                    btas::gemm_impl<true>::call(CblasColMajor, CblasNoTrans, CblasNoTrans, i0o.size(), i2.size(), i0.size()*i1.size()*i3.size(),
                                                1.0, transp.get(), i0o.size(), data1.get(), i0.size()*i1.size()*i3.size(), 0.0, interm.get(), i0o.size());
                    data_[istate]->at(iext)->add_block(interm, i0o, i2);
                  }
                }
              }
          break;
      }
    }
  }
}


shared_ptr<MultiTensor_<double>> Orthogonal_Basis::transform_to_redundant(const int istate) const {
  const bool allow_b07 =
      auto_rt::pt2_fuse_other_enabled() && sssr_ && imag_ && shift_ != 0.0 && mpi__->size() == 1;
  return transform_to_redundant_impl(istate, 1.0, /*skip_prezero=*/false, allow_b07, nullptr);
}


shared_ptr<MultiTensor_<double>> Orthogonal_Basis::transform_to_redundant_reuse(
    const int istate, shared_ptr<MultiTensor_<double>> reuse) const {
  const bool allow_b07 =
      auto_rt::pt2_fuse_other_enabled() && sssr_ && imag_ && shift_ != 0.0 && mpi__->size() == 1;
  return transform_to_redundant_impl(istate, 1.0, /*skip_prezero=*/false, allow_b07, std::move(reuse));
}


shared_ptr<MultiTensor_<double>> Orthogonal_Basis::scale_and_transform_to_redundant_reuse(
    const int istate, const double inv_norm, shared_ptr<MultiTensor_<double>> reuse) {
  const bool allow_b07 =
      auto_rt::pt2_fuse_other_enabled() && sssr_ && imag_ && shift_ != 0.0 && mpi__->size() == 1;
  return transform_to_redundant_impl(istate, inv_norm, /*skip_prezero=*/true, allow_b07, std::move(reuse));
}


shared_ptr<MultiTensor_<double>> Orthogonal_Basis::transform_to_redundant_impl(
    const int istate, const double inv_norm, const bool skip_prezero,
    const bool allow_b07, shared_ptr<MultiTensor_<double>> reuse) const {
  // we put the transformed data in out.
  shared_ptr<MultiTensor_<double>> out;
  bool can_reuse = reuse && reuse.use_count() == 1 && static_cast<int>(reuse->nref()) == nstates_;
  if (can_reuse) {
    for (int ist = 0; ist != nstates_; ++ist) {
      if (sssr_ && istate != ist) continue;
      if (!reuse->at(ist) || reuse->at(ist).use_count() != 1) {
        can_reuse = false;
        break;
      }
    }
  }
  if (can_reuse) {
    out = std::move(reuse);
    for (size_t s = 0; s < out->nref(); ++s)
      out->fac(s) = 0.0;
  } else {
    out = make_shared<MultiTensor_<double>>(nstates_);
  }
  const bool do_scale = (inv_norm != 1.0);
  if (do_scale) {
    auto& amp_mt = const_cast<MultiTensor_<double>&>(*data_[istate]);
    for (size_t s = 0; s < amp_mt.nref(); ++s)
      amp_mt.fac(s) *= inv_norm;
  }
  const bool use_dview =
      (auto_rt::pt2_denom_mode() >= 2) && sssr_ && imag_ && shift_ != 0.0 && mpi__->size() == 1;
  const bool fast_red = (ortho_fast_kernels_enabled() || skip_prezero) && mpi__->size() == 1;
  const bool fast_other_red = (allow_b07 && mpi__->size() == 1);
  shared_ptr<const CASPT2::DenominatorView> dview = use_dview ? denom_view() : nullptr;
  const double* eig_ptr = eig_.data();
  const double e0_state = e0all_[istate];
  const int nth = ::bagel::thread_budget::worker_threads();
  for (int ist = 0; ist != nstates_; ++ist) {
    if (sssr_ && istate != ist) continue;
    if (can_reuse) {
      auto& win = out->at(ist)->storage_window();
      if (skip_prezero && fast_red) {
        auto dst = out->at(ist);
        vector<pair<size_t, size_t>> zblocks;
        auto push_blk = [&](const Index& i0, const Index& i1, const Index& i2, const Index& i3) {
          size_t rnk = 0, off = 0, bsz = 0;
          std::tie(rnk, off, bsz) = dst->storage_window().locate(generate_hash_key(i0, i1, i2, i3));
          (void)rnk;
          if (bsz > 0) zblocks.emplace_back(off, bsz);
        };
        auto zero_4ext_by_active = [&](int iext) {
          const int di = sssr_ ? iext + istate * Excitations::total : iext;
          return interm_[di].nblock() == 0;
        };
        if (zero_4ext_by_active(Excitations::arbs)) {
          for (const auto& i3 : virt_) for (const auto& i2 : active_)
            for (const auto& i1 : virt_) for (const auto& i0 : active_) push_blk(i0, i1, i2, i3);
        }
        if (zero_4ext_by_active(Excitations::arbi)) {
          for (const auto& i3 : virt_) for (const auto& i2 : closed_)
            for (const auto& i1 : virt_) for (const auto& i0 : active_) push_blk(i0, i1, i2, i3);
        }
        if (zero_4ext_by_active(Excitations::airj)) {
          for (const auto& i3 : active_) for (const auto& i2 : closed_)
            for (const auto& i1 : virt_) for (const auto& i0 : closed_) push_blk(i0, i1, i2, i3);
        }
        for (const auto& i3 : active_) for (const auto& i1 : active_)
          for (const auto& i2 : closed_) for (const auto& i0 : closed_) push_blk(i0, i1, i2, i3);
        for (const auto& i3 : active_) for (const auto& i2 : active_)
          for (const auto& i1 : virt_) for (const auto& i0 : closed_) {
            push_blk(i0, i1, i2, i3);
            push_blk(i2, i1, i0, i3);
          }
        for (const auto& i3 : active_) for (const auto& i2 : active_)
          for (const auto& i0 : active_) for (const auto& i1 : virt_) push_blk(i0, i1, i2, i3);
        for (const auto& i3 : active_) for (const auto& i1 : active_)
          for (const auto& i0 : active_) for (const auto& i2 : closed_) push_blk(i0, i1, i2, i3);
        RMAWindow<double>::visit_local({&win}, {&win},
            [&](size_t, const vector<const double*>&, const vector<double*>& outp) {
              double* tbase = outp[0];
              run_parallel_tiles(zblocks.size(), [&](size_t idx) {
                std::fill_n(tbase + zblocks[idx].first, zblocks[idx].second, 0.0);
              });
            });
      } else {
        RMAWindow<double>::visit_local({&win}, {&win},
            [nth](size_t n, const vector<const double*>&, const vector<double*>& outp) {
              double* p = outp[0];
#ifdef _OPENMP
              #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(n >= 16384 && nth > 1)
#endif
              for (size_t j = 0; j < n; ++j)
                p[j] = 0.0;
            });
      }
    } else {
      (*out)[ist] = init_amplitude();
    }
    for (int iext = Excitations::arbs; iext != Excitations::total; ++iext) {
      const int dataindex = sssr_ ? iext + istate * Excitations::total : iext;
      shared_ptr<Tensor_<double>> tensor = out->at(ist);
      shared_ptr<Tensor_<double>> dtensor = data_[istate]->at(iext);
      const MatView ishalf = (iext != Excitations::aibj) ? shalf(iext, ist) : shalf(0, ist);
      bool need_scale_sector = do_scale;
      switch(iext) {
        case Excitations::arbs:
          if (!fast_red && need_scale_sector) {
            dtensor->scale(inv_norm);
            need_scale_sector = false;
          }
          for (auto& i2 : active_)
            for (auto& i0 : active_) {
              auto create_transp = [this](const MatView shalf, const Index& I0, const Index& I2, const Index& I0o) {
                unique_ptr<double[]> out(new double[I0.size()*I2.size()*I0o.size()]);
                for (int j2 = I2.offset(), k = 0; j2 != I2.offset()+I2.size(); ++j2)
                  for (int j0 = I0.offset(); j0 != I0.offset()+I0.size(); ++j0, ++k)
                    copy_n(shalf.element_ptr(I0o.offset(),(j0-nclosed_)+(j2-nclosed_)*nact_),
                           I0o.size(), out.get()+I0o.size()*k);
                return move(out);
              };
              const auto& io_range = interm_[dataindex].range();
              const bool scale_this_pass = need_scale_sector;
              for (size_t io_idx = 0; io_idx < io_range.size(); ++io_idx) {
                const Index& i0o = io_range[io_idx];
                unique_ptr<double[]> transp = create_transp(ishalf, i0, i2, i0o);
                auto dden = (!use_dview && denom_[istate]) ? denom_[istate]->at(iext) : nullptr;
                if (fast_red) {
                  struct T2 { Index i1, i3; size_t soff, doff; };
                  vector<T2> tiles;
                  for (auto& i3 : virt_)
                    for (auto& i1 : virt_)
                      if (tensor->is_local(i0, i1, i2, i3))
                        tiles.push_back(T2{i1, i3, block_offset(*dtensor, i0o, i1, i3), block_offset(*tensor, i0, i1, i2, i3)});
                  const double* ddbase = (imag_ && !use_dview) ? dden->storage_window().local_data() : nullptr;
                  const double* phi_ptr = (imag_ && use_dview) ? dview->phi_ptr(istate, iext) : nullptr;
                  auto& swin = dtensor->storage_window();
                  auto& twin = tensor->storage_window();
                  const bool ow_tile = skip_prezero && (io_idx == 0);
                  visit_local_pair(twin, swin, scale_this_pass,
                      [&](double* tbase, double* sbase_mut) {
                        run_parallel_tiles_ws(tiles.size(), [&](size_t idx, OrthoWorkspace& ws) {
                          const auto& tb = tiles[idx];
                          const size_t n0 = i0.size(), n1 = tb.i1.size(), n2 = i2.size(), n3 = tb.i3.size(), n0o = i0o.size();
                          const size_t isize = n0o * n1 * n3;
                          double* sblk = sbase_mut + tb.soff;
                          if (scale_this_pass) {
#ifdef _OPENMP
                            #pragma omp simd
#endif
                            for (size_t k = 0; k < isize; ++k) sblk[k] *= inv_norm;
                          }
                          const double* inptr = sblk;
                          if (imag_) {
                            double* tmp = ws.buf0(isize);
                            if (use_dview) {
                              const size_t o0o = i0o.offset(), o1 = tb.i1.offset(), o3 = tb.i3.offset();
                              const double* pp = phi_ptr + o0o;
                              for (size_t k3 = 0; k3 < n3; ++k3) {
                                const double e3 = eig_ptr[o3 + k3] - e0_state;
                                for (size_t k1 = 0; k1 < n1; ++k1) {
                                  const double eo = e3 + eig_ptr[o1 + k1];
                                  const size_t base = n0o * (k1 + n1 * k3);
                                  const double* sp = inptr + base;
                                  double* dp_out = tmp + base;
#ifdef _OPENMP
                                  #pragma omp simd
#endif
                                  for (size_t k0 = 0; k0 < n0o; ++k0)
                                    dp_out[k0] = sp[k0] * (eo + pp[k0]);
                                }
                              }
                            } else {
                              const double* dp = ddbase + tb.soff;
#ifdef _OPENMP
                              #pragma omp simd
#endif
                              for (size_t k = 0; k < isize; ++k)
                                tmp[k] = inptr[k] * dp[k];
                            }
                            inptr = tmp;
                          }
                          double* data0 = ws.buf1(n0 * n1 * n2 * n3);
                          btas::gemm_impl<true>::call(CblasColMajor, CblasConjTrans, CblasNoTrans, n0 * n2, n1 * n3, n0o,
                                                      sqrt(0.5), transp.get(), n0o, inptr, n0o, 0.0, data0, n0 * n2);
                          if (ow_tile)
                            sort_indices<0,2,1,3,0,1,1,1>(data0, tbase + tb.doff, n0, n2, n1, n3);
                          else
                            sort_indices<0,2,1,3,1,1,1,1>(data0, tbase + tb.doff, n0, n2, n1, n3);
                        });
                      });
                } else if (parallel_ortho_enabled() && mpi__->size() == 1) {
                  struct T2 { Index i1, i3; };
                  vector<T2> tiles;
                  for (auto& i3 : virt_)
                    for (auto& i1 : virt_)
                      if (tensor->is_local(i0, i1, i2, i3)) tiles.push_back(T2{i1, i3});
                  run_parallel_tiles(tiles.size(), [&](size_t idx) {
                    const Index& i1 = tiles[idx].i1;
                    const Index& i3 = tiles[idx].i3;
                    const size_t blocksize = tensor->get_size(i0, i1, i2, i3);
                    unique_ptr<double[]> interm = dtensor->get_block(i0o, i1, i3);
                    const size_t interm_size = dtensor->get_size(i0o, i1, i3);
                    if (imag_) {
                      if (use_dview) {
                        scale_block_by_dview(iext, *dview, istate,
                            i0o.offset(), i0o.size(), i1.offset(), i1.size(), i3.offset(), i3.size(), 0, 1,
                            interm.get());
                      } else {
                        const unique_ptr<double[]> denom = dden->get_block(i0o, i1, i3);
                        for (size_t i = 0; i != interm_size; ++i)
                          interm[i] *= denom[i];
                      }
                    }
                    unique_ptr<double[]> data0(new double[blocksize]);
                    btas::gemm_impl<true>::call(CblasColMajor, CblasConjTrans, CblasNoTrans, i0.size()*i2.size(), i1.size()*i3.size(), i0o.size(),
                                                sqrt(0.5), transp.get(), i0o.size(), interm.get(), i0o.size(), 0.0, data0.get(), i0.size()*i2.size());
                    unique_ptr<double[]> data1(new double[blocksize]);
                    sort_indices<0,2,1,3,0,1,1,1>(data0.get(), data1.get(), i0.size(), i2.size(), i1.size(), i3.size());
                    tensor->add_block(data1, i0, i1, i2, i3);
                  });
                } else {
                  for (auto& i3 : virt_)
                    for (auto& i1 : virt_) {
                      if (!tensor->is_local(i0, i1, i2, i3)) continue;
                      const size_t blocksize = tensor->get_size(i0, i1, i2, i3);
                      unique_ptr<double[]> interm = dtensor->get_block(i0o, i1, i3);
                      const size_t interm_size = dtensor->get_size(i0o, i1, i3);
                      if (imag_) {
                        if (use_dview) {
                          scale_block_by_dview(iext, *dview, istate,
                              i0o.offset(), i0o.size(), i1.offset(), i1.size(), i3.offset(), i3.size(), 0, 1,
                              interm.get());
                        } else {
                          const unique_ptr<double[]> denom = dden->get_block(i0o, i1, i3);
                          for (size_t i = 0; i != interm_size; ++i)
                            interm[i] *= denom[i];
                        }
                      }
                      unique_ptr<double[]> data0(new double[blocksize]);
                      btas::gemm_impl<true>::call(CblasColMajor, CblasConjTrans, CblasNoTrans, i0.size()*i2.size(), i1.size()*i3.size(), i0o.size(),
                                                  sqrt(0.5), transp.get(), i0o.size(), interm.get(), i0o.size(), 0.0, data0.get(), i0.size()*i2.size());
                      unique_ptr<double[]> data1(new double[blocksize]);
                      sort_indices<0,2,1,3,0,1,1,1>(data0.get(), data1.get(), i0.size(), i2.size(), i1.size(), i3.size());
                      tensor->add_block(data1, i0, i1, i2, i3);
                    }
                }
              }
              need_scale_sector = false;
            }
          break;
        case Excitations::arbi:
          if (!fast_red && need_scale_sector) {
            dtensor->scale(inv_norm);
            need_scale_sector = false;
          }
          for (auto& i0 : active_) {
            auto create_transp = [this](const MatView shalf, const Index& I0, const Index& I0o) {
              unique_ptr<double[]> out(new double[I0.size()*I0o.size()]);
              for (int j0 = I0.offset(), k = 0; j0 != I0.offset()+I0.size(); ++j0, ++k)
                copy_n(shalf.element_ptr(I0o.offset(), j0-nclosed_), I0o.size(), out.get()+I0o.size()*k);
              return move(out);
            };
            const auto& io_range = interm_[dataindex].range();
            const bool scale_this_pass = need_scale_sector;
            for (size_t io_idx = 0; io_idx < io_range.size(); ++io_idx) {
              const Index& i0o = io_range[io_idx];
              unique_ptr<double[]> transp = create_transp(ishalf, i0, i0o);
              auto dden = (!use_dview && denom_[istate]) ? denom_[istate]->at(iext) : nullptr;
              if (fast_red) {
                struct T3 { Index i1, i2, i3; size_t soff, doff; };
                vector<T3> tiles;
                for (auto& i3 : virt_)
                  for (auto& i2 : closed_)
                    for (auto& i1 : virt_)
                      if (tensor->is_local(i0, i1, i2, i3))
                        tiles.push_back(T3{i1, i2, i3, block_offset(*dtensor, i0o, i1, i2, i3), block_offset(*tensor, i0, i1, i2, i3)});
                const double* ddbase = (imag_ && !use_dview) ? dden->storage_window().local_data() : nullptr;
                const double* phi_ptr = (imag_ && use_dview) ? dview->phi_ptr(istate, iext) : nullptr;
                auto& swin = dtensor->storage_window();
                auto& twin = tensor->storage_window();
                const double beta = (skip_prezero && io_idx == 0) ? 0.0 : 1.0;
                visit_local_pair(twin, swin, scale_this_pass,
                    [&](double* tbase, double* sbase_mut) {
                      run_parallel_tiles_ws(tiles.size(), [&](size_t idx, OrthoWorkspace& ws) {
                        const auto& tb = tiles[idx];
                        const size_t n0 = i0.size(), n1 = tb.i1.size(), n2 = tb.i2.size(), n3 = tb.i3.size(), n0o = i0o.size();
                        const size_t isize = n0o * n1 * n2 * n3;
                        double* sblk = sbase_mut + tb.soff;
                        if (scale_this_pass) {
#ifdef _OPENMP
                          #pragma omp simd
#endif
                          for (size_t k = 0; k < isize; ++k) sblk[k] *= inv_norm;
                        }
                        const double* inptr = sblk;
                        if (imag_) {
                          double* tmp = ws.buf0(isize);
                          if (use_dview) {
                            const size_t o0o = i0o.offset(), o1 = tb.i1.offset(), o2 = tb.i2.offset(), o3 = tb.i3.offset();
                            const double* pp = phi_ptr + o0o;
                            for (size_t k3 = 0; k3 < n3; ++k3) {
                              const double e3 = eig_ptr[o3 + k3] - e0_state;
                              for (size_t k2 = 0; k2 < n2; ++k2) {
                                const double e32 = e3 - eig_ptr[o2 + k2];
                                for (size_t k1 = 0; k1 < n1; ++k1) {
                                  const double eo = e32 + eig_ptr[o1 + k1];
                                  const size_t base = n0o * (k1 + n1 * (k2 + n2 * k3));
                                  const double* sp = inptr + base;
                                  double* dp_out = tmp + base;
#ifdef _OPENMP
                                  #pragma omp simd
#endif
                                  for (size_t k0 = 0; k0 < n0o; ++k0)
                                    dp_out[k0] = sp[k0] * (eo + pp[k0]);
                                }
                              }
                            }
                          } else {
                            const double* dp = ddbase + tb.soff;
#ifdef _OPENMP
                            #pragma omp simd
#endif
                            for (size_t k = 0; k < isize; ++k)
                              tmp[k] = inptr[k] * dp[k];
                          }
                          inptr = tmp;
                        }
                        btas::gemm_impl<true>::call(CblasColMajor, CblasConjTrans, CblasNoTrans, n0, n1 * n2 * n3, n0o,
                                                    1.0, transp.get(), n0o, inptr, n0o, beta, tbase + tb.doff, n0);
                      });
                    });
              } else if (parallel_ortho_enabled() && mpi__->size() == 1) {
                struct T3 { Index i1, i2, i3; };
                vector<T3> tiles;
                for (auto& i3 : virt_)
                  for (auto& i2 : closed_)
                    for (auto& i1 : virt_)
                      if (tensor->is_local(i0, i1, i2, i3)) tiles.push_back(T3{i1, i2, i3});
                run_parallel_tiles(tiles.size(), [&](size_t idx) {
                  const Index& i1 = tiles[idx].i1;
                  const Index& i2 = tiles[idx].i2;
                  const Index& i3 = tiles[idx].i3;
                  const size_t blocksize = tensor->get_size(i0, i1, i2, i3);
                  unique_ptr<double[]> interm = dtensor->get_block(i0o, i1, i2, i3);
                  const size_t interm_size = dtensor->get_size(i0o, i1, i2, i3);
                  if (imag_) {
                    if (use_dview) {
                      scale_block_by_dview(iext, *dview, istate,
                          i0o.offset(), i0o.size(), i1.offset(), i1.size(), i2.offset(), i2.size(), i3.offset(), i3.size(),
                          interm.get());
                    } else {
                      const unique_ptr<double[]> denom = dden->get_block(i0o, i1, i2, i3);
                      for (size_t i = 0; i != interm_size; ++i)
                        interm[i] *= denom[i];
                    }
                  }
                  unique_ptr<double[]> data0(new double[blocksize]);
                  btas::gemm_impl<true>::call(CblasColMajor, CblasConjTrans, CblasNoTrans, i0.size(), i1.size()*i2.size()*i3.size(), i0o.size(),
                                              1.0, transp.get(), i0o.size(), interm.get(), i0o.size(), 0.0, data0.get(), i0.size());
                  tensor->add_block(data0, i0, i1, i2, i3);
                });
              } else {
                for (auto& i3 : virt_)
                  for (auto& i2 : closed_)
                    for (auto& i1 : virt_) {
                      if (!tensor->is_local(i0, i1, i2, i3)) continue;
                      const size_t blocksize = tensor->get_size(i0, i1, i2, i3);
                      unique_ptr<double[]> interm = dtensor->get_block(i0o, i1, i2, i3);
                      const size_t interm_size = dtensor->get_size(i0o, i1, i2, i3);
                      if (imag_) {
                        if (use_dview) {
                          scale_block_by_dview(iext, *dview, istate,
                              i0o.offset(), i0o.size(), i1.offset(), i1.size(), i2.offset(), i2.size(), i3.offset(), i3.size(),
                              interm.get());
                        } else {
                          const unique_ptr<double[]> denom = dden->get_block(i0o, i1, i2, i3);
                          for (size_t i = 0; i != interm_size; ++i)
                            interm[i] *= denom[i];
                        }
                      }
                      unique_ptr<double[]> data0(new double[blocksize]);
                      btas::gemm_impl<true>::call(CblasColMajor, CblasConjTrans, CblasNoTrans, i0.size(), i1.size()*i2.size()*i3.size(), i0o.size(),
                                                  1.0, transp.get(), i0o.size(), interm.get(), i0o.size(), 0.0, data0.get(), i0.size());
                      tensor->add_block(data0, i0, i1, i2, i3);
                    }
              }
            }
            need_scale_sector = false;
          }
          break;
        case Excitations::airj:
          if (!fast_red && need_scale_sector) {
            dtensor->scale(inv_norm);
            need_scale_sector = false;
          }
          for (auto& i3 : active_) {
            auto create_transp = [this](const MatView shalf, const Index& I3, const Index& I0o) {
              unique_ptr<double[]> out(new double[I3.size()*I0o.size()]);
              for (int j3 = I3.offset(), k = 0; j3 != I3.offset()+I3.size(); ++j3, ++k)
                copy_n(shalf.element_ptr(I0o.offset(),j3-nclosed_), I0o.size(), out.get()+I0o.size()*k);
              return move(out);
            };
            const auto& io_range = interm_[dataindex].range();
            const bool scale_this_pass = need_scale_sector;
            for (size_t io_idx = 0; io_idx < io_range.size(); ++io_idx) {
              const Index& i0o = io_range[io_idx];
              unique_ptr<double[]> transp = create_transp(ishalf, i3, i0o);
              auto dden = (!use_dview && denom_[istate]) ? denom_[istate]->at(iext) : nullptr;
              if (fast_red) {
                struct T3 { Index i0, i1, i2; size_t soff, doff; };
                vector<T3> tiles;
                for (auto& i2 : closed_)
                  for (auto& i1 : virt_)
                    for (auto& i0 : closed_)
                      if (dtensor->is_local(i0o, i0, i1, i2))
                        tiles.push_back(T3{i0, i1, i2, block_offset(*dtensor, i0o, i0, i1, i2), block_offset(*tensor, i0, i1, i2, i3)});
                const double* ddbase = (imag_ && !use_dview) ? dden->storage_window().local_data() : nullptr;
                const double* phi_ptr = (imag_ && use_dview) ? dview->phi_ptr(istate, iext) : nullptr;
                auto& swin = dtensor->storage_window();
                auto& twin = tensor->storage_window();
                const double beta = (skip_prezero && io_idx == 0) ? 0.0 : 1.0;
                visit_local_pair(twin, swin, scale_this_pass,
                    [&](double* tbase, double* sbase_mut) {
                      run_parallel_tiles_ws(tiles.size(), [&](size_t idx, OrthoWorkspace& ws) {
                        const auto& tb = tiles[idx];
                        const size_t n0 = tb.i0.size(), n1 = tb.i1.size(), n2 = tb.i2.size(), n3 = i3.size(), n0o = i0o.size();
                        const size_t isize = n0o * n0 * n1 * n2;
                        double* sblk = sbase_mut + tb.soff;
                        if (scale_this_pass) {
#ifdef _OPENMP
                          #pragma omp simd
#endif
                          for (size_t k = 0; k < isize; ++k) sblk[k] *= inv_norm;
                        }
                        const double* inptr = sblk;
                        if (imag_) {
                          double* tmp = ws.buf0(isize);
                          if (use_dview) {
                            const size_t o0o = i0o.offset(), o0 = tb.i0.offset(), o1 = tb.i1.offset(), o2 = tb.i2.offset();
                            const double* pp = phi_ptr + o0o;
                            for (size_t k2 = 0; k2 < n2; ++k2) {
                              const double e2 = -eig_ptr[o2 + k2] - e0_state;
                              for (size_t k1 = 0; k1 < n1; ++k1) {
                                const double e21 = e2 + eig_ptr[o1 + k1];
                                for (size_t k0 = 0; k0 < n0; ++k0) {
                                  const double eo = e21 - eig_ptr[o0 + k0];
                                  const size_t base = n0o * (k0 + n0 * (k1 + n1 * k2));
                                  const double* sp = inptr + base;
                                  double* dp_out = tmp + base;
#ifdef _OPENMP
                                  #pragma omp simd
#endif
                                  for (size_t k0o = 0; k0o < n0o; ++k0o)
                                    dp_out[k0o] = sp[k0o] * (eo + pp[k0o]);
                                }
                              }
                            }
                          } else {
                            const double* dp = ddbase + tb.soff;
#ifdef _OPENMP
                            #pragma omp simd
#endif
                            for (size_t k = 0; k < isize; ++k)
                              tmp[k] = inptr[k] * dp[k];
                          }
                          inptr = tmp;
                        }
                        btas::gemm_impl<true>::call(CblasColMajor, CblasTrans, CblasNoTrans, n0 * n1 * n2, n3, n0o,
                                                    1.0, inptr, n0o, transp.get(), n0o, beta, tbase + tb.doff, n0 * n1 * n2);
                      });
                    });
              } else if (parallel_ortho_enabled() && mpi__->size() == 1) {
                struct T3 { Index i0, i1, i2; };
                vector<T3> tiles;
                for (auto& i2 : closed_)
                  for (auto& i1 : virt_)
                    for (auto& i0 : closed_)
                      if (dtensor->is_local(i0o, i0, i1, i2)) tiles.push_back(T3{i0, i1, i2});
                run_parallel_tiles(tiles.size(), [&](size_t idx) {
                  const Index& i0 = tiles[idx].i0;
                  const Index& i1 = tiles[idx].i1;
                  const Index& i2 = tiles[idx].i2;
                  const size_t blocksize = tensor->get_size(i0, i1, i2, i3);
                  unique_ptr<double[]> interm = dtensor->get_block(i0o, i0, i1, i2);
                  const size_t interm_size = dtensor->get_size(i0o, i0, i1, i2);
                  if (imag_) {
                    if (use_dview) {
                      scale_block_by_dview(iext, *dview, istate,
                          i0o.offset(), i0o.size(), i0.offset(), i0.size(), i1.offset(), i1.size(), i2.offset(), i2.size(),
                          interm.get());
                    } else {
                      const unique_ptr<double[]> denom = dden->get_block(i0o, i0, i1, i2);
                      for (size_t i = 0; i != interm_size; ++i)
                        interm[i] *= denom[i];
                    }
                  }
                  unique_ptr<double[]> interm2(new double[interm_size]);
                  sort_indices<1,2,3,0,0,1,1,1>(interm.get(), interm2.get(), i0o.size(), i0.size(), i1.size(), i2.size());
                  unique_ptr<double[]> data0(new double[blocksize]);
                  btas::gemm_impl<true>::call(CblasColMajor, CblasNoTrans, CblasNoTrans, i0.size()*i1.size()*i2.size(), i3.size(), i0o.size(),
                                              1.0, interm2.get(), i0.size()*i1.size()*i2.size(), transp.get(), i0o.size(), 0.0, data0.get(), i0.size()*i1.size()*i2.size());
                  tensor->add_block(data0, i0, i1, i2, i3);
                });
              } else {
                for (auto& i2 : closed_)
                  for (auto& i1 : virt_)
                    for (auto& i0 : closed_) {
                      if (!dtensor->is_local(i0o, i0, i1, i2)) continue;
                      const size_t blocksize = tensor->get_size(i0, i1, i2, i3);
                      unique_ptr<double[]> interm = dtensor->get_block(i0o, i0, i1, i2);
                      const size_t interm_size = dtensor->get_size(i0o, i0, i1, i2);
                      if (imag_) {
                        if (use_dview) {
                          scale_block_by_dview(iext, *dview, istate,
                              i0o.offset(), i0o.size(), i0.offset(), i0.size(), i1.offset(), i1.size(), i2.offset(), i2.size(),
                              interm.get());
                        } else {
                          const unique_ptr<double[]> denom = dden->get_block(i0o,i0, i1, i2);
                          for (size_t i = 0; i != interm_size; ++i)
                            interm[i] *= denom[i];
                        }
                      }
                      unique_ptr<double[]> interm2(new double[interm_size]);
                      sort_indices<1,2,3,0,0,1,1,1>(interm.get(), interm2.get(), i0o.size(), i0.size(), i1.size(), i2.size());
                      unique_ptr<double[]> data0(new double[blocksize]);
                      btas::gemm_impl<true>::call(CblasColMajor, CblasNoTrans, CblasNoTrans, i0.size()*i1.size()*i2.size(), i3.size(), i0o.size(),
                                                  1.0, interm2.get(), i0.size()*i1.size()*i2.size(), transp.get(), i0o.size(), 0.0, data0.get(), i0.size()*i1.size()*i2.size());
                      tensor->add_block(data0, i0, i1, i2, i3);
                    }
              }
            }
            need_scale_sector = false;
          }
          break;
        case Excitations::risj:
          if (fast_other_red) {
            auto dden = (!use_dview && denom_[istate]) ? denom_[istate]->at(iext) : nullptr;
            const double* ddbase = (imag_ && !use_dview) ? dden->storage_window().local_data() : nullptr;
            const double* phi_ptr = (imag_ && use_dview) ? dview->phi_ptr(istate, iext) : nullptr;
            auto& swin = dtensor->storage_window();
            auto& twin = tensor->storage_window();
            visit_local_pair(twin, swin, need_scale_sector,
                [&](double* tbase, double* sbase_mut) {
                  struct T2 { Index i0, i2; size_t soff, doff; };
                  vector<T2> tiles;
                  for (auto& i3 : active_)
                    for (auto& i1 : active_) {
                      const bool scale_pass = need_scale_sector;
                      for (auto& i0o : interm_[dataindex]) {
                        unique_ptr<double[]> transp(new double[i1.size() * i3.size() * i0o.size()]);
                        for (int j3 = i3.offset(), k = 0; j3 != i3.offset() + i3.size(); ++j3)
                          for (int j1 = i1.offset(); j1 != i1.offset() + i1.size(); ++j1, ++k)
                            copy_n(ishalf.element_ptr(i0o.offset(), (j1 - nclosed_) + (j3 - nclosed_) * nact_),
                                   i0o.size(), transp.get() + i0o.size() * k);
                        tiles.clear();
                        for (auto& i2 : closed_)
                          for (auto& i0 : closed_)
                            if (tensor->is_local(i0, i1, i2, i3))
                              tiles.push_back(T2{i0, i2,
                                  block_offset(*dtensor, i0o, i0, i2),
                                  block_offset(*tensor, i0, i1, i2, i3)});
                        run_parallel_tiles_ws(tiles.size(), [&](size_t idx, OrthoWorkspace& ws) {
                          const auto& tb = tiles[idx];
                          const size_t n0 = tb.i0.size(), n1 = i1.size(), n2 = tb.i2.size(), n3 = i3.size(), n0o = i0o.size();
                          const size_t isize = n0o * n0 * n2;
                          double* sblk = sbase_mut + tb.soff;
                          if (scale_pass) {
#ifdef _OPENMP
                            #pragma omp simd
#endif
                            for (size_t k = 0; k < isize; ++k) sblk[k] *= inv_norm;
                          }
                          const double* inptr = sblk;
                          if (imag_) {
                            double* tmp = ws.buf0(isize);
                            if (use_dview) {
                              const size_t o0o = i0o.offset(), o0 = tb.i0.offset(), o2 = tb.i2.offset();
                              const double* pp = phi_ptr + o0o;
                              for (size_t k2 = 0; k2 < n2; ++k2) {
                                const double e2 = -eig_ptr[o2 + k2] - e0_state;
                                for (size_t k0 = 0; k0 < n0; ++k0) {
                                  const double eo = e2 - eig_ptr[o0 + k0];
                                  const size_t base = n0o * (k0 + n0 * k2);
                                  const double* sp = inptr + base;
                                  double* dp_out = tmp + base;
#ifdef _OPENMP
                                  #pragma omp simd
#endif
                                  for (size_t k0o = 0; k0o < n0o; ++k0o)
                                    dp_out[k0o] = sp[k0o] * (eo + pp[k0o]);
                                }
                              }
                            } else {
                              const double* dp = ddbase + tb.soff;
#ifdef _OPENMP
                              #pragma omp simd
#endif
                              for (size_t k = 0; k < isize; ++k) tmp[k] = inptr[k] * dp[k];
                            }
                            inptr = tmp;
                          }
                          double* interm2 = ws.buf1(isize);
                          sort_indices<1,2,0,0,1,1,1>(inptr, interm2, n0o, n0, n2);
                          double* data0 = ws.buf2(n0 * n1 * n2 * n3);
                          btas::gemm_impl<true>::call(CblasColMajor, CblasNoTrans, CblasNoTrans,
                              n0 * n2, n1 * n3, n0o, sqrt(0.5), interm2, n0 * n2,
                              transp.get(), n0o, 0.0, data0, n0 * n2);
                          sort_indices<0,2,1,3,1,1,1,1>(data0, tbase + tb.doff, n0, n2, n1, n3);
                        });
                      }
                      need_scale_sector = false;
                    }
                });
            break;
          }
          if (need_scale_sector) {
            dtensor->scale(inv_norm);
            need_scale_sector = false;
          }
          for (auto& i3 : active_)
            for (auto& i1 : active_) {
              auto create_transp = [this](const MatView shalf, const Index& I1, const Index& I3, const Index& I0o) {
                unique_ptr<double[]> out(new double[I1.size()*I3.size()*I0o.size()]);
                for (int j3 = I3.offset(), k = 0; j3 != I3.offset()+I3.size(); ++j3)
                  for (int j1 = I1.offset(); j1 != I1.offset()+I1.size(); ++j1, ++k)
                    copy_n(shalf.element_ptr(I0o.offset(),(j1-nclosed_)+(j3-nclosed_)*nact_),
                           I0o.size(), out.get()+I0o.size()*k);
                return move(out);
              };
              for (auto& i0o : interm_[dataindex]) {
                unique_ptr<double[]> transp = create_transp(ishalf, i1, i3, i0o);
                for (auto& i2 : closed_)
                  for (auto& i0 : closed_) {
                    if (!tensor->is_local(i0, i1, i2, i3)) continue;
                    const size_t blocksize = tensor->get_size(i0, i1, i2, i3);
                    unique_ptr<double[]> interm = dtensor->get_block(i0o, i0, i2);
                    const size_t interm_size = dtensor->get_size(i0o, i0, i2);
                    if (imag_) {
                      if (use_dview) {
                        const double* pp = dview->phi_ptr(istate, iext);
                        size_t jall = 0;
                        for (int j2 = i2.offset(); j2 != i2.offset() + i2.size(); ++j2)
                          for (int j0 = i0.offset(); j0 != i0.offset() + i0.size(); ++j0) {
                            const double eo = -eig_ptr[j2] - eig_ptr[j0] - e0_state;
                            for (int j0o = i0o.offset(); j0o != i0o.offset() + i0o.size(); ++j0o, ++jall)
                              interm[jall] *= (eo + pp[j0o]);
                          }
                      } else {
                        const unique_ptr<double[]> denom = denom_[istate]->at(iext)->get_block(i0o, i0, i2);
                        for (size_t i = 0; i != interm_size; ++i)
                          interm[i] *= denom[i];
                      }
                    }
                    unique_ptr<double[]> interm2(new double[interm_size]);
                    sort_indices<1,2,0,0,1,1,1>(interm.get(), interm2.get(), i0o.size(), i0.size(), i2.size());
                    unique_ptr<double[]> data0(new double[blocksize]);
                    btas::gemm_impl<true>::call(CblasColMajor, CblasNoTrans, CblasNoTrans, i0.size()*i2.size(), i1.size()*i3.size(), i0o.size(),
                                                sqrt(0.5), interm2.get(), i0.size()*i2.size(), transp.get(), i0o.size(), 0.0, data0.get(), i0.size()*i2.size());
                    unique_ptr<double[]> data1(new double[blocksize]);
                    sort_indices<0,2,1,3,0,1,1,1>(data0, data1, i0.size(), i2.size(), i1.size(), i3.size());
                    tensor->add_block(data1, i0, i1, i2, i3);
                  }
              }
            }
          break;
        case Excitations::airs:
          if (fast_other_red) {
            auto dden = (!use_dview && denom_[istate]) ? denom_[istate]->at(iext) : nullptr;
            const double* ddbase = (imag_ && !use_dview) ? dden->storage_window().local_data() : nullptr;
            const double* phi_ptr = (imag_ && use_dview) ? dview->phi_ptr(istate, iext) : nullptr;
            auto& swin = dtensor->storage_window();
            auto& twin = tensor->storage_window();
            visit_local_pair(twin, swin, need_scale_sector,
                [&](double* tbase, double* sbase_mut) {
                  struct T2 { Index i0, i1; size_t soff, d0, d1; };
                  vector<T2> tiles;
                  for (auto& i3 : active_)
                    for (auto& i2 : active_) {
                      const bool scale_pass = need_scale_sector;
                      for (auto& i0o : interm_[dataindex]) {
                        unique_ptr<double[]> transp(new double[i2.size() * i3.size() * i0o.size() * 2]);
                        for (int j3 = i3.offset(), k = 0; j3 != i3.offset() + i3.size(); ++j3)
                          for (int j2 = i2.offset(); j2 != i2.offset() + i2.size(); ++j2, ++k) {
                            copy_n(ishalf.element_ptr(i0o.offset(), (j2 - nclosed_) + (j3 - nclosed_) * nact_),
                                   i0o.size(), transp.get() + i0o.size() * k);
                            copy_n(ishalf.element_ptr(i0o.offset(), (j2 - nclosed_) + (j3 - nclosed_) * nact_ + nact_ * nact_),
                                   i0o.size(), transp.get() + i0o.size() * (k + i2.size() * i3.size()));
                          }
                        tiles.clear();
                        for (auto& i1 : virt_)
                          for (auto& i0 : closed_)
                            if (tensor->is_local(i0, i1, i2, i3))
                              tiles.push_back(T2{i0, i1,
                                  block_offset(*dtensor, i0o, i0, i1),
                                  block_offset(*tensor, i0, i1, i2, i3),
                                  block_offset(*tensor, i2, i1, i0, i3)});
                        run_parallel_tiles_ws(tiles.size(), [&](size_t idx, OrthoWorkspace& ws) {
                          const auto& tb = tiles[idx];
                          const size_t n0 = tb.i0.size(), n1 = tb.i1.size(), n2 = i2.size(), n3 = i3.size(), n0o = i0o.size();
                          const size_t isize = n0o * n0 * n1;
                          const size_t bsz = n0 * n1 * n2 * n3;
                          double* sblk = sbase_mut + tb.soff;
                          if (scale_pass) {
#ifdef _OPENMP
                            #pragma omp simd
#endif
                            for (size_t k = 0; k < isize; ++k) sblk[k] *= inv_norm;
                          }
                          const double* inptr = sblk;
                          if (imag_) {
                            double* tmp = ws.buf0(isize);
                            if (use_dview) {
                              const size_t o0o = i0o.offset(), o0 = tb.i0.offset(), o1 = tb.i1.offset();
                              const double* pp = phi_ptr + o0o;
                              for (size_t k1 = 0; k1 < n1; ++k1) {
                                const double e1 = eig_ptr[o1 + k1] - e0_state;
                                for (size_t k0 = 0; k0 < n0; ++k0) {
                                  const double eo = e1 - eig_ptr[o0 + k0];
                                  const size_t base = n0o * (k0 + n0 * k1);
                                  const double* sp = inptr + base;
                                  double* dp_out = tmp + base;
#ifdef _OPENMP
                                  #pragma omp simd
#endif
                                  for (size_t k0o = 0; k0o < n0o; ++k0o)
                                    dp_out[k0o] = sp[k0o] * (eo + pp[k0o]);
                                }
                              }
                            } else {
                              const double* dp = ddbase + tb.soff;
#ifdef _OPENMP
                              #pragma omp simd
#endif
                              for (size_t k = 0; k < isize; ++k) tmp[k] = inptr[k] * dp[k];
                            }
                            inptr = tmp;
                          }
                          double* interm2 = ws.buf1(isize);
                          sort_indices<1,2,0,0,1,1,1>(inptr, interm2, n0o, n0, n1);
                          double* data0 = ws.buf2(bsz * 2);
                          btas::gemm_impl<true>::call(CblasColMajor, CblasNoTrans, CblasNoTrans,
                              n0 * n1, n2 * n3 * 2, n0o, 1.0, interm2, n0 * n1,
                              transp.get(), n0o, 0.0, data0, n0 * n1);
                          double* d0p = tbase + tb.d0;
#ifdef _OPENMP
                          #pragma omp simd
#endif
                          for (size_t k = 0; k < bsz; ++k) d0p[k] += data0[k];
                          sort_indices<2,1,0,3,1,1,1,1>(data0 + bsz, tbase + tb.d1, n0, n1, n2, n3);
                        });
                      }
                      need_scale_sector = false;
                    }
                });
            break;
          }
          if (need_scale_sector) {
            dtensor->scale(inv_norm);
            need_scale_sector = false;
          }
          for (auto& i3 : active_)
            for (auto& i2 : active_) {
              auto create_transp = [this](const MatView shalf, const Index& I2, const Index& I3, const Index& I0o) {
                unique_ptr<double[]> out(new double[I2.size()*I3.size()*I0o.size()*2]);
                for (int j3 = I3.offset(), k = 0; j3 != I3.offset()+I3.size(); ++j3)
                  for (int j2 = I2.offset(); j2 != I2.offset()+I2.size(); ++j2, ++k) {
                    copy_n(shalf.element_ptr(I0o.offset(), (j2-nclosed_)+(j3-nclosed_)*nact_),
                           I0o.size(), out.get()+I0o.size()*k);
                    copy_n(shalf.element_ptr(I0o.offset(), (j2-nclosed_)+(j3-nclosed_)*nact_ + nact_*nact_),
                           I0o.size(), out.get()+I0o.size()*(k+I2.size()*I3.size()));
                  }
                return move(out);
              };
              for (auto& i0o : interm_[dataindex]) {
                unique_ptr<double[]> transp = create_transp(ishalf, i2, i3, i0o);
                for (auto& i1 : virt_)
                  for (auto& i0 : closed_) {
                    if (!tensor->is_local(i0, i1, i2, i3)) continue;
                    const size_t blocksize = tensor->get_size(i0, i1, i2, i3);
                    unique_ptr<double[]> interm = dtensor->get_block(i0o, i0, i1);
                    const size_t interm_size = dtensor->get_size(i0o, i0, i1);
                    if (imag_) {
                      if (use_dview) {
                        const double* pp = dview->phi_ptr(istate, iext);
                        size_t jall = 0;
                        for (int j1 = i1.offset(); j1 != i1.offset() + i1.size(); ++j1)
                          for (int j0 = i0.offset(); j0 != i0.offset() + i0.size(); ++j0) {
                            const double eo = eig_ptr[j1] - eig_ptr[j0] - e0_state;
                            for (int j0o = i0o.offset(); j0o != i0o.offset() + i0o.size(); ++j0o, ++jall)
                              interm[jall] *= (eo + pp[j0o]);
                          }
                      } else {
                        const unique_ptr<double[]> denom = denom_[istate]->at(iext)->get_block(i0o, i0, i1);
                        for (size_t i = 0; i != interm_size; ++i)
                          interm[i] *= denom[i];
                      }
                    }
                    unique_ptr<double[]> interm2(new double[dtensor->get_size(i0o, i0, i1)]);
                    sort_indices<1,2,0,0,1,1,1>(interm.get(), interm2.get(), i0o.size(), i0.size(), i1.size());
                    unique_ptr<double[]> data0(new double[blocksize*2]);
                    btas::gemm_impl<true>::call(CblasColMajor, CblasNoTrans, CblasNoTrans, i0.size()*i1.size(), i2.size()*i3.size()*2, i0o.size(),
                                                1.0, interm2.get(), i0.size()*i1.size(), transp.get(), i0o.size(), 0.0, data0.get(), i0.size()*i1.size());
                    unique_ptr<double[]> data1(new double[blocksize]);
                    unique_ptr<double[]> data2(new double[blocksize]);
                    copy_n(data0.get(), blocksize, data1.get());
                    sort_indices<2,1,0,3,0,1,1,1>(data0.get()+blocksize, data2.get(), i0.size(), i1.size(), i2.size(), i3.size());
                    tensor->add_block(data1, i0, i1, i2, i3);
                    tensor->add_block(data2, i2, i1, i0, i3);
                  }
              }
            }
          break;
        case Excitations::arst:
          if (fast_other_red) {
            auto dden = (!use_dview && denom_[istate]) ? denom_[istate]->at(iext) : nullptr;
            const double* ddbase = (imag_ && !use_dview) ? dden->storage_window().local_data() : nullptr;
            const double* phi_ptr = (imag_ && use_dview) ? dview->phi_ptr(istate, iext) : nullptr;
            auto& swin = dtensor->storage_window();
            auto& twin = tensor->storage_window();
            visit_local_pair(twin, swin, need_scale_sector,
                [&](double* tbase, double* sbase_mut) {
                  struct T1 { Index i1; size_t soff, doff; };
                  vector<T1> tiles;
                  for (auto& i3 : active_)
                    for (auto& i2 : active_)
                      for (auto& i0 : active_) {
                        const bool scale_pass = need_scale_sector;
                        for (auto& i0o : interm_[dataindex]) {
                          unique_ptr<double[]> transp(new double[i0.size() * i2.size() * i3.size() * i0o.size()]);
                          for (int j3 = i3.offset(), k = 0; j3 != i3.offset() + i3.size(); ++j3)
                            for (int j2 = i2.offset(); j2 != i2.offset() + i2.size(); ++j2)
                              for (int j0 = i0.offset(); j0 != i0.offset() + i0.size(); ++j0, ++k)
                                copy_n(ishalf.element_ptr(i0o.offset(), j0 - nclosed_ + nact_ * (j2 - nclosed_ + nact_ * (j3 - nclosed_))),
                                       i0o.size(), transp.get() + i0o.size() * k);
                          tiles.clear();
                          for (auto& i1 : virt_)
                            if (tensor->is_local(i0, i1, i2, i3))
                              tiles.push_back(T1{i1,
                                  block_offset(*dtensor, i0o, i1),
                                  block_offset(*tensor, i0, i1, i2, i3)});
                          run_parallel_tiles_ws(tiles.size(), [&](size_t idx, OrthoWorkspace& ws) {
                            const auto& tb = tiles[idx];
                            const size_t n0 = i0.size(), n1 = tb.i1.size(), n2 = i2.size(), n3 = i3.size(), n0o = i0o.size();
                            const size_t isize = n0o * n1;
                            double* sblk = sbase_mut + tb.soff;
                            if (scale_pass) {
#ifdef _OPENMP
                              #pragma omp simd
#endif
                              for (size_t k = 0; k < isize; ++k) sblk[k] *= inv_norm;
                            }
                            const double* inptr = sblk;
                            if (imag_) {
                              double* tmp = ws.buf0(isize);
                              if (use_dview) {
                                const size_t o0o = i0o.offset(), o1 = tb.i1.offset();
                                const double* pp = phi_ptr + o0o;
                                for (size_t k1 = 0; k1 < n1; ++k1) {
                                  const double eo = eig_ptr[o1 + k1] - e0_state;
                                  const size_t base = n0o * k1;
                                  const double* sp = inptr + base;
                                  double* dp_out = tmp + base;
#ifdef _OPENMP
                                  #pragma omp simd
#endif
                                  for (size_t k0o = 0; k0o < n0o; ++k0o)
                                    dp_out[k0o] = sp[k0o] * (eo + pp[k0o]);
                                }
                              } else {
                                const double* dp = ddbase + tb.soff;
#ifdef _OPENMP
                                #pragma omp simd
#endif
                                for (size_t k = 0; k < isize; ++k) tmp[k] = inptr[k] * dp[k];
                              }
                              inptr = tmp;
                            }
                            double* data0 = ws.buf1(n0 * n1 * n2 * n3);
                            btas::gemm_impl<true>::call(CblasColMajor, CblasConjTrans, CblasNoTrans,
                                n0 * n2 * n3, n1, n0o, 1.0, transp.get(), n0o, inptr, n0o, 0.0, data0, n0 * n2 * n3);
                            sort_indices<0,3,1,2,1,1,1,1>(data0, tbase + tb.doff, n0, n2, n3, n1);
                          });
                        }
                        need_scale_sector = false;
                      }
                });
            break;
          }
          if (need_scale_sector) {
            dtensor->scale(inv_norm);
            need_scale_sector = false;
          }
          for (auto& i3 : active_)
            for (auto& i2 : active_)
              for (auto& i0 : active_) {
                auto create_transp = [this](const MatView shalf, const Index& I0, const Index& I2, const Index& I3, const Index& I0o) {
                  unique_ptr<double[]> out(new double[I0.size()*I2.size()*I3.size()*I0o.size()]);
                  for (int j3 = I3.offset(), k = 0; j3 != I3.offset()+I3.size(); ++j3)
                    for (int j2 = I2.offset(); j2 != I2.offset()+I2.size(); ++j2)
                      for (int j0 = I0.offset(); j0 != I0.offset()+I0.size(); ++j0, ++k)
                        copy_n(shalf.element_ptr(I0o.offset(),j0-nclosed_+nact_*(j2-nclosed_+nact_*(j3-nclosed_))),
                               I0o.size(), out.get()+I0o.size()*k);
                  return move(out);
                };
                for (auto& i0o : interm_[dataindex]) {
                  unique_ptr<double[]> transp = create_transp(ishalf, i0, i2, i3, i0o);
                  for (auto& i1 : virt_) {
                    if (!tensor->is_local(i0, i1, i2, i3)) continue;
                    const size_t blocksize = tensor->get_size(i0, i1, i2, i3);
                    unique_ptr<double[]> interm = dtensor->get_block(i0o, i1);
                    const size_t interm_size = dtensor->get_size(i0o, i1);
                    if (imag_) {
                      if (use_dview) {
                        const double* pp = dview->phi_ptr(istate, iext);
                        size_t jall = 0;
                        for (int j1 = i1.offset(); j1 != i1.offset() + i1.size(); ++j1) {
                          const double eo = eig_ptr[j1] - e0_state;
                          for (int j0o = i0o.offset(); j0o != i0o.offset() + i0o.size(); ++j0o, ++jall)
                            interm[jall] *= (eo + pp[j0o]);
                        }
                      } else {
                        const unique_ptr<double[]> denom = denom_[istate]->at(iext)->get_block(i0o, i1);
                        for (size_t i = 0; i != interm_size; ++i)
                          interm[i] *= denom[i];
                      }
                    }
                    unique_ptr<double[]> data0(new double[blocksize]);
                    btas::gemm_impl<true>::call(CblasColMajor, CblasConjTrans, CblasNoTrans, i0.size()*i2.size()*i3.size(), i1.size(), i0o.size(),
                                                1.0, transp.get(), i0o.size(), interm.get(), i0o.size(), 0.0, data0.get(), i0.size()*i2.size()*i3.size());
                    unique_ptr<double[]> data1(new double[blocksize]);
                    sort_indices<0,3,1,2,0,1,1,1>(data0.get(), data1.get(), i0.size(), i2.size(), i3.size(), i1.size());
                    tensor->add_block(data1, i0, i1, i2, i3);
                  }
                }
              }
          break;
        case Excitations::rist:
          if (fast_other_red) {
            auto dden = (!use_dview && denom_[istate]) ? denom_[istate]->at(iext) : nullptr;
            const double* ddbase = (imag_ && !use_dview) ? dden->storage_window().local_data() : nullptr;
            const double* phi_ptr = (imag_ && use_dview) ? dview->phi_ptr(istate, iext) : nullptr;
            auto& swin = dtensor->storage_window();
            auto& twin = tensor->storage_window();
            visit_local_pair(twin, swin, need_scale_sector,
                [&](double* tbase, double* sbase_mut) {
                  struct T1 { Index i2; size_t soff, doff; };
                  vector<T1> tiles;
                  for (auto& i3 : active_)
                    for (auto& i1 : active_)
                      for (auto& i0 : active_) {
                        const bool scale_pass = need_scale_sector;
                        for (auto& i0o : interm_[dataindex]) {
                          unique_ptr<double[]> transp(new double[i0.size() * i1.size() * i3.size() * i0o.size()]);
                          for (int j3 = i3.offset(), k = 0; j3 != i3.offset() + i3.size(); ++j3)
                            for (int j1 = i1.offset(); j1 != i1.offset() + i1.size(); ++j1)
                              for (int j0 = i0.offset(); j0 != i0.offset() + i0.size(); ++j0, ++k)
                                copy_n(ishalf.element_ptr(i0o.offset(), j0 - nclosed_ + nact_ * (j1 - nclosed_ + nact_ * (j3 - nclosed_))),
                                       i0o.size(), transp.get() + i0o.size() * k);
                          tiles.clear();
                          for (auto& i2 : closed_)
                            if (tensor->is_local(i0, i1, i2, i3))
                              tiles.push_back(T1{i2,
                                  block_offset(*dtensor, i0o, i2),
                                  block_offset(*tensor, i0, i1, i2, i3)});
                          run_parallel_tiles_ws(tiles.size(), [&](size_t idx, OrthoWorkspace& ws) {
                            const auto& tb = tiles[idx];
                            const size_t n0 = i0.size(), n1 = i1.size(), n2 = tb.i2.size(), n3 = i3.size(), n0o = i0o.size();
                            const size_t isize = n0o * n2;
                            double* sblk = sbase_mut + tb.soff;
                            if (scale_pass) {
#ifdef _OPENMP
                              #pragma omp simd
#endif
                              for (size_t k = 0; k < isize; ++k) sblk[k] *= inv_norm;
                            }
                            const double* inptr = sblk;
                            if (imag_) {
                              double* tmp = ws.buf0(isize);
                              if (use_dview) {
                                const size_t o0o = i0o.offset(), o2 = tb.i2.offset();
                                const double* pp = phi_ptr + o0o;
                                for (size_t k2 = 0; k2 < n2; ++k2) {
                                  const double eo = -eig_ptr[o2 + k2] - e0_state;
                                  const size_t base = n0o * k2;
                                  const double* sp = inptr + base;
                                  double* dp_out = tmp + base;
#ifdef _OPENMP
                                  #pragma omp simd
#endif
                                  for (size_t k0o = 0; k0o < n0o; ++k0o)
                                    dp_out[k0o] = sp[k0o] * (eo + pp[k0o]);
                                }
                              } else {
                                const double* dp = ddbase + tb.soff;
#ifdef _OPENMP
                                #pragma omp simd
#endif
                                for (size_t k = 0; k < isize; ++k) tmp[k] = inptr[k] * dp[k];
                              }
                              inptr = tmp;
                            }
                            double* data0 = ws.buf1(n0 * n1 * n2 * n3);
                            btas::gemm_impl<true>::call(CblasColMajor, CblasConjTrans, CblasNoTrans,
                                n0 * n1 * n3, n2, n0o, 1.0, transp.get(), n0o, inptr, n0o, 0.0, data0, n0 * n1 * n3);
                            sort_indices<0,1,3,2,1,1,1,1>(data0, tbase + tb.doff, n0, n1, n3, n2);
                          });
                        }
                        need_scale_sector = false;
                      }
                });
            break;
          }
          if (need_scale_sector) {
            dtensor->scale(inv_norm);
            need_scale_sector = false;
          }
          for (auto& i3 : active_)
            for (auto& i1 : active_)
              for (auto& i0 : active_) {
                auto create_transp = [this](const MatView shalf, const Index& I0, const Index& I1, const Index& I3, const Index& I0o) {
                  unique_ptr<double[]> out(new double[I0.size()*I1.size()*I3.size()*I0o.size()]);
                  for (int j3 = I3.offset(), k = 0; j3 != I3.offset()+I3.size(); ++j3)
                    for (int j1 = I1.offset(); j1 != I1.offset()+I1.size(); ++j1)
                      for (int j0 = I0.offset(); j0 != I0.offset()+I0.size(); ++j0, ++k)
                        copy_n(shalf.element_ptr(I0o.offset(),j0-nclosed_+nact_*(j1-nclosed_+nact_*(j3-nclosed_))),
                               I0o.size(), out.get()+I0o.size()*k);
                  return move(out);
                };
                for (auto& i0o : interm_[dataindex]) {
                  unique_ptr<double[]> transp = create_transp(ishalf, i0, i1, i3, i0o);
                  for (auto& i2 : closed_) {
                    if (!tensor->is_local(i0, i1, i2, i3)) continue;
                    const size_t blocksize = tensor->get_size(i0, i1, i2, i3);
                    unique_ptr<double[]> interm = dtensor->get_block(i0o, i2);
                    const size_t interm_size = dtensor->get_size(i0o, i2);
                    if (imag_) {
                      if (use_dview) {
                        const double* pp = dview->phi_ptr(istate, iext);
                        size_t jall = 0;
                        for (int j2 = i2.offset(); j2 != i2.offset() + i2.size(); ++j2) {
                          const double eo = -eig_ptr[j2] - e0_state;
                          for (int j0o = i0o.offset(); j0o != i0o.offset() + i0o.size(); ++j0o, ++jall)
                            interm[jall] *= (eo + pp[j0o]);
                        }
                      } else {
                        const unique_ptr<double[]> denom = denom_[istate]->at(iext)->get_block(i0o, i2);
                        for (size_t i = 0; i != interm_size; ++i)
                          interm[i] *= denom[i];
                      }
                    }
                    unique_ptr<double[]> data0(new double[blocksize]);
                    btas::gemm_impl<true>::call(CblasColMajor, CblasConjTrans, CblasNoTrans, i0.size()*i1.size()*i3.size(), i2.size(), i0o.size(),
                                                1.0, transp.get(), i0o.size(), interm.get(), i0o.size(), 0.0, data0.get(), i0.size()*i1.size()*i3.size());
                    unique_ptr<double[]> data1(new double[blocksize]);
                    sort_indices<0,1,3,2,0,1,1,1>(data0.get(), data1.get(), i0.size(), i1.size(), i3.size(), i2.size());
                    tensor->add_block(data1, i0, i1, i2, i3);
                  }
                }
              }
          break;
        case Excitations::aibj: {
          const int pos = sssr_ ? iext : iext + ist;
          auto src = data_[istate]->at(pos);
          if (!src) break;
          auto dden = (!use_dview && denom_[istate]) ? denom_[istate]->at(pos) : nullptr;
          auto dst = out->at(ist);
          if (!fast_red && do_scale)
            src->scale(inv_norm);
          if (fast_red) {
            struct T4 { size_t n, n0, n1, n2, n3, o0, o1, o2, o3, soff, doff; };
            vector<T4> tiles;
            for (auto& i3 : virt_)
              for (auto& i2 : closed_)
                for (auto& i1 : virt_)
                  for (auto& i0 : closed_)
                    if (tensor->is_local(i0, i1, i2, i3))
                      tiles.push_back(T4{i0.size() * i1.size() * i2.size() * i3.size(),
                          i0.size(), i1.size(), i2.size(), i3.size(),
                          i0.offset(), i1.offset(), i2.offset(), i3.offset(),
                          block_offset(*src, i0, i1, i2, i3),
                          block_offset(*dst, i0, i1, i2, i3)});
            const double* ddbase = (imag_ && !use_dview) ? dden->storage_window().local_data() : nullptr;
            const double e0loc = e0all_[istate] - e0all_[ist];
            auto& swin = src->storage_window();
            auto& dwin = dst->storage_window();
            visit_local_pair(dwin, swin, do_scale,
                [&](double* dbase, double* sbase_mut) {
                  run_parallel_tiles(tiles.size(), [&](size_t idx) {
                    const auto& tb = tiles[idx];
                    double* sp = sbase_mut + tb.soff;
                    double* dp = dbase + tb.doff;
                    const size_t n = tb.n;
                    if (imag_) {
                      if (use_dview) {
                        const size_t n0 = tb.n0, n1 = tb.n1, n2 = tb.n2, n3 = tb.n3;
                        const size_t o0 = tb.o0, o1 = tb.o1, o2 = tb.o2, o3 = tb.o3;
                        const double* ep = eig_ptr + o0;
                        for (size_t k3 = 0; k3 < n3; ++k3) {
                          const double e3 = eig_ptr[o3 + k3] + e0loc;
                          for (size_t k2 = 0; k2 < n2; ++k2) {
                            const double e32 = e3 - eig_ptr[o2 + k2];
                            for (size_t k1 = 0; k1 < n1; ++k1) {
                              const double e321 = e32 + eig_ptr[o1 + k1];
                              const size_t off = n0 * (k1 + n1 * (k2 + n2 * k3));
                              double* spb = sp + off;
                              double* dpb = dp + off;
                              if (skip_prezero) {
                                if (do_scale) {
#ifdef _OPENMP
                                  #pragma omp simd
#endif
                                  for (size_t k0 = 0; k0 < n0; ++k0) {
                                    const double sv = spb[k0] * inv_norm;
                                    spb[k0] = sv;
                                    dpb[k0] = sv * (e321 - ep[k0]);
                                  }
                                } else {
#ifdef _OPENMP
                                  #pragma omp simd
#endif
                                  for (size_t k0 = 0; k0 < n0; ++k0)
                                    dpb[k0] = spb[k0] * (e321 - ep[k0]);
                                }
                              } else {
                                if (do_scale) {
#ifdef _OPENMP
                                  #pragma omp simd
#endif
                                  for (size_t k0 = 0; k0 < n0; ++k0) {
                                    const double sv = spb[k0] * inv_norm;
                                    spb[k0] = sv;
                                    dpb[k0] += sv * (e321 - ep[k0]);
                                  }
                                } else {
#ifdef _OPENMP
                                  #pragma omp simd
#endif
                                  for (size_t k0 = 0; k0 < n0; ++k0)
                                    dpb[k0] += spb[k0] * (e321 - ep[k0]);
                                }
                              }
                            }
                          }
                        }
                      } else {
                        const double* denp = ddbase + tb.soff;
                        if (skip_prezero) {
                          if (do_scale) {
#ifdef _OPENMP
                            #pragma omp simd
#endif
                            for (size_t k = 0; k < n; ++k) {
                              const double sv = sp[k] * inv_norm;
                              sp[k] = sv;
                              dp[k] = sv * denp[k];
                            }
                          } else {
#ifdef _OPENMP
                            #pragma omp simd
#endif
                            for (size_t k = 0; k < n; ++k)
                              dp[k] = sp[k] * denp[k];
                          }
                        } else {
                          if (do_scale) {
#ifdef _OPENMP
                            #pragma omp simd
#endif
                            for (size_t k = 0; k < n; ++k) {
                              const double sv = sp[k] * inv_norm;
                              sp[k] = sv;
                              dp[k] += sv * denp[k];
                            }
                          } else {
#ifdef _OPENMP
                            #pragma omp simd
#endif
                            for (size_t k = 0; k < n; ++k)
                              dp[k] += sp[k] * denp[k];
                          }
                        }
                      }
                    } else {
                      if (skip_prezero) {
                        if (do_scale) {
                          for (size_t k = 0; k < n; ++k) {
                            const double sv = sp[k] * inv_norm;
                            sp[k] = sv;
                            dp[k] = sv;
                          }
                        } else {
                          for (size_t k = 0; k < n; ++k) dp[k] = sp[k];
                        }
                      } else {
                        if (do_scale) {
                          for (size_t k = 0; k < n; ++k) {
                            const double sv = sp[k] * inv_norm;
                            sp[k] = sv;
                            dp[k] += sv;
                          }
                        } else {
                          for (size_t k = 0; k < n; ++k) dp[k] += sp[k];
                        }
                      }
                    }
                  });
                });
          } else if (parallel_ortho_enabled() && mpi__->size() == 1) {
            struct T4 { Index i0, i1, i2, i3; };
            vector<T4> tiles;
            for (auto& i3 : virt_)
              for (auto& i2 : closed_)
                for (auto& i1 : virt_)
                  for (auto& i0 : closed_)
                    if (tensor->is_local(i0, i1, i2, i3)) tiles.push_back(T4{i0, i1, i2, i3});
            run_parallel_tiles(tiles.size(), [&](size_t idx) {
              const auto& tb = tiles[idx];
              unique_ptr<double[]> data0 = src->get_block(tb.i0, tb.i1, tb.i2, tb.i3);
              if (imag_) {
                if (use_dview) {
                  scale_block_by_dview(Excitations::aibj, *dview, istate,
                      tb.i0.offset(), tb.i0.size(), tb.i1.offset(), tb.i1.size(),
                      tb.i2.offset(), tb.i2.size(), tb.i3.offset(), tb.i3.size(),
                      data0.get());
                } else {
                  const unique_ptr<double[]> denom = dden->get_block(tb.i0, tb.i1, tb.i2, tb.i3);
                  const size_t blocksize = src->get_size(tb.i0, tb.i1, tb.i2, tb.i3);
                  for (size_t i = 0; i != blocksize; ++i)
                    data0[i] *= denom[i];
                }
              }
              dst->add_block(data0, tb.i0, tb.i1, tb.i2, tb.i3);
            });
          } else {
            for (auto& i3 : virt_)
              for (auto& i2 : closed_)
                for (auto& i1 : virt_)
                  for (auto& i0 : closed_) {
                    if (!tensor->is_local(i0, i1, i2, i3)) continue;
                    unique_ptr<double[]> data0 = src->get_block(i0, i1, i2, i3);
                    if (imag_) {
                      if (use_dview) {
                        scale_block_by_dview(Excitations::aibj, *dview, istate,
                            i0.offset(), i0.size(), i1.offset(), i1.size(),
                            i2.offset(), i2.size(), i3.offset(), i3.size(),
                            data0.get());
                      } else {
                        const unique_ptr<double[]> denom = dden->get_block(i0, i1, i2, i3);
                        const size_t blocksize = src->get_size(i0, i1, i2, i3);
                        for (size_t i = 0; i != blocksize; ++i)
                          data0[i] *= denom[i];
                      }
                    }
                    dst->add_block(data0, i0, i1, i2, i3);
                  }
          }
          break;
        }
      }
    }
  }
  mpi__->barrier();

  return out;
}


void Orthogonal_Basis::update_overwrite(shared_ptr<const Orthogonal_Basis> r, const int istate) {
  ensure_state_data(istate);
  const double shift2 = shift_ * shift_;
  const bool use_dview =
      (auto_rt::pt2_denom_mode() >= 2) && sssr_ && imag_ && shift_ != 0.0 && mpi__->size() == 1;
  if ((use_dview || parallel_ortho_enabled()) && mpi__->size() == 1) {
    auto dview = use_dview ? denom_view() : nullptr;
    apply_denom_update_panel(
        /*overwrite=*/true, /*compute_norm=*/false, imag_, shift_, shift2,
        dview.get(), istate, sssr_, static_cast<int>(nstates_),
        *r->data(istate), use_dview ? nullptr : denom_[istate].get(), *data_[istate]);
    return;
  }
  data_[istate]->zero();
  update(r, istate);
}


double Orthogonal_Basis::update_overwrite_with_norm(shared_ptr<const Orthogonal_Basis> r, const int istate) {
  ensure_state_data(istate);
  const double shift2 = shift_ * shift_;
  const bool use_dview =
      (auto_rt::pt2_denom_mode() >= 2) && sssr_ && imag_ && shift_ != 0.0 && mpi__->size() == 1;
  if ((use_dview || parallel_ortho_enabled()) && mpi__->size() == 1) {
    auto dview = use_dview ? denom_view() : nullptr;
    return apply_denom_update_panel(
        /*overwrite=*/true, /*compute_norm=*/true, imag_, shift_, shift2,
        dview.get(), istate, sssr_, static_cast<int>(nstates_),
        *r->data(istate), use_dview ? nullptr : denom_[istate].get(), *data_[istate]);
  }
  data_[istate]->zero();
  update(r, istate);
  return data_[istate]->norm();
}


void Orthogonal_Basis::update(shared_ptr<const Orthogonal_Basis> r, const int istate) {
  ensure_state_data(istate);
  const double shift2 = shift_ * shift_;
  const bool use_dview =
      (auto_rt::pt2_denom_mode() >= 2) && sssr_ && imag_ && shift_ != 0.0 && mpi__->size() == 1;
  if ((use_dview || parallel_ortho_enabled()) && mpi__->size() == 1) {
    auto dview = use_dview ? denom_view() : nullptr;
    apply_denom_update_panel(
        /*overwrite=*/false, /*compute_norm=*/false, imag_, shift_, shift2,
        dview.get(), istate, sssr_, static_cast<int>(nstates_),
        *r->data(istate), use_dview ? nullptr : denom_[istate].get(), *data_[istate]);
    return;
  }

  for (int iext = Excitations::arbs; iext != Excitations::total; ++iext) {
    const shared_ptr<Tensor_<double>> rtensor = r->data(istate)->at(iext);
    const shared_ptr<Tensor_<double>> dtensor = denom_[istate]->at(iext);
    const int dataindex = sssr_ ? iext + istate * Excitations::total : iext;
    switch(iext) {
      case Excitations::arbs:
        for (auto& i3 : virt_)
          for (auto& i1 : virt_)
            for (auto& i0o : interm_[dataindex]) {
              if (!dtensor->is_local(i0o, i1, i3)) continue;
              unique_ptr<double[]> residual = rtensor->get_block(i0o, i1, i3);
              unique_ptr<double[]> denom    = dtensor->get_block(i0o, i1, i3);
              const size_t blocksize = rtensor->get_size(i0o, i1, i3);
              if (imag_) {
                for (size_t j = 0; j != blocksize; ++j) {
                  residual[j] *= -(1.0 / (denom[j] * denom[j] + shift2));
                }
              } else {
                for (size_t j = 0; j != blocksize; ++j) {
                  residual[j] *= -(1.0 / (denom[j] + shift_));
                }
              }
              data_[istate]->at(iext)->add_block(residual, i0o, i1, i3);
            }
        break;
      case Excitations::arbi:
        for (auto& i3 : virt_)
          for (auto& i2 : closed_)
            for (auto& i1 : virt_)
              for (auto& i0o : interm_[dataindex]) {
                if (!dtensor->is_local(i0o, i1, i2, i3)) continue;
                unique_ptr<double[]> residual = rtensor->get_block(i0o, i1, i2, i3);
                unique_ptr<double[]> denom    = dtensor->get_block(i0o, i1, i2, i3);
                const size_t blocksize = rtensor->get_size(i0o, i1, i2, i3);
                if (imag_) {
                  for (size_t j = 0; j != blocksize; ++j) {
                    residual[j] *= -(1.0 / (denom[j] * denom[j] + shift2));
                  }
                } else {
                  for (size_t j = 0; j != blocksize; ++j) {
                    residual[j] *= -(1.0 / (denom[j] + shift_));
                  }
                }
                data_[istate]->at(iext)->add_block(residual, i0o, i1, i2, i3);
              }
        break;
      case Excitations::airj:
        for (auto& i2 : closed_)
          for (auto& i1 : virt_)
            for (auto& i0 : closed_)
              for (auto& i0o : interm_[dataindex]) {
                if (!dtensor->is_local(i0o, i0, i1, i2)) continue;
                unique_ptr<double[]> residual = rtensor->get_block(i0o, i0, i1, i2);
                unique_ptr<double[]> denom    = dtensor->get_block(i0o, i0, i1, i2);
                const size_t blocksize = rtensor->get_size(i0o, i0, i1, i2);
                if (imag_) {
                  for (size_t j = 0; j != blocksize; ++j) {
                    residual[j] *= -(1.0 / (denom[j] * denom[j] + shift2));
                  }
                } else {
                  for (size_t j = 0; j != blocksize; ++j) {
                    residual[j] *= -(1.0 / (denom[j] + shift_));
                  }
                }
                data_[istate]->at(iext)->add_block(residual, i0o, i0, i1, i2);
              }
        break;
      case Excitations::risj:
        for (auto& i2 : closed_)
          for (auto& i0 : closed_)
            for (auto& i0o : interm_[dataindex]) {
              if (!dtensor->is_local(i0o, i0, i2)) continue;
              unique_ptr<double[]> residual = rtensor->get_block(i0o, i0, i2);
              unique_ptr<double[]> denom    = dtensor->get_block(i0o, i0, i2);
              const size_t blocksize = rtensor->get_size(i0o, i0, i2);
              if (imag_) {
                for (size_t j = 0; j != blocksize; ++j) {
                  residual[j] *= -(1.0 / (denom[j] * denom[j] + shift2));
                }
              } else {
                for (size_t j = 0; j != blocksize; ++j) {
                  residual[j] *= -(1.0 / (denom[j] + shift_));
                }
              }
              data_[istate]->at(iext)->add_block(residual, i0o, i0, i2);
            }
        break;
      case Excitations::airs:
        for (auto& i1 : virt_)
          for (auto& i0 : closed_)
            for (auto& i0o : interm_[dataindex]) {
              if (!dtensor->is_local(i0o, i0, i1)) continue;
              unique_ptr<double[]> residual = rtensor->get_block(i0o, i0, i1);
              unique_ptr<double[]> denom    = dtensor->get_block(i0o, i0, i1);
              const size_t blocksize = rtensor->get_size(i0o, i0, i1);
              if (imag_) {
                for (size_t j = 0; j != blocksize; ++j) {
                  residual[j] *= -(1.0 / (denom[j] * denom[j] + shift2));
                }
              } else {
                for (size_t j = 0; j != blocksize; ++j) {
                  residual[j] *= -(1.0 / (denom[j] + shift_));
                }
              }
              data_[istate]->at(iext)->add_block(residual, i0o, i0, i1);
            }
        break;
      case Excitations::arst:
        for (auto& i1 : virt_)
          for (auto& i0o : interm_[dataindex]) {
            if (!dtensor->is_local(i0o, i1)) continue;
            unique_ptr<double[]> residual = rtensor->get_block(i0o, i1);
            unique_ptr<double[]> denom    = dtensor->get_block(i0o, i1);
            const size_t blocksize = rtensor->get_size(i0o, i1);
            if (imag_) {
              for (size_t j = 0; j != blocksize; ++j) {
                residual[j] *= -(1.0 / (denom[j] * denom[j] + shift2));
              }
            } else {
              for (size_t j = 0; j != blocksize; ++j) {
                residual[j] *= -(1.0 / (denom[j] + shift_));
              }
            }
            data_[istate]->at(iext)->add_block(residual, i0o, i1);
          }
        break;
      case Excitations::rist:
        for (auto& i0 : closed_)
          for (auto& i0o : interm_[dataindex]) {
            if (!dtensor->is_local(i0o, i0)) continue;
            unique_ptr<double[]> residual = rtensor->get_block(i0o, i0);
            unique_ptr<double[]> denom    = dtensor->get_block(i0o, i0);
            const size_t blocksize = rtensor->get_size(i0o, i0);
            if (imag_) {
              for (size_t j = 0; j != blocksize; ++j) {
                residual[j] *= -(1.0 / (denom[j] * denom[j] + shift2));
              }
            } else {
              for (size_t j = 0; j != blocksize; ++j) {
                residual[j] *= -(1.0 / (denom[j] + shift_));
              }
            }
            data_[istate]->at(iext)->add_block(residual, i0o, i0);
          }
        break;
      case Excitations::aibj:
        for (int ist = 0; ist != nstates_; ++ist) {
          if (!sssr_ || ist == istate) {
            const int pos = iext + (sssr_ ? 0 : ist);
            if (!data_[istate]->at(pos) || !r->data(istate)->at(pos) || !denom_[istate]->at(pos)) continue;
            for (auto& i3 : virt_)
              for (auto& i2 : closed_)
                for (auto& i1 : virt_)
                  for (auto& i0 : closed_) {
                    if (!denom_[istate]->at(pos)->is_local(i0, i1, i2, i3)) continue;
                    unique_ptr<double[]> residual = r->data(istate)->at(pos)->get_block(i0, i1, i2, i3);
                    unique_ptr<double[]> denom    = denom_[istate]->at(pos)->get_block(i0, i1, i2, i3);
                    const size_t blocksize = r->data(istate)->at(pos)->get_size(i0, i1, i2, i3);
                    if (imag_) {
                      for (size_t j = 0; j != blocksize; ++j) {
                        residual[j] *= -(1.0 / (denom[j] * denom[j] + shift2));
                      }
                    } else {
                      for (size_t j = 0; j != blocksize; ++j) {
                        residual[j] *= -(1.0 / (denom[j] + shift_));
                      }
                    }
                    data_[istate]->at(pos)->add_block(residual, i0, i1, i2, i3);
                  }
          }
        }
        break;
    }
  }
  mpi__->barrier();
}


double Orthogonal_Basis::print_convergence(shared_ptr<const Orthogonal_Basis> s, shared_ptr<const Orthogonal_Basis> r, const int istate, const int iter, const double error, const double timing, std::ostream* os) const {
  std::ostream& out = os ? *os : std::cout;
  if ((ortho_fast_kernels_enabled() || ((auto_rt::pt2_denom_mode() >= 2) && sssr_ && imag_ && shift_ != 0.0)) && mpi__->size() == 1) {
    double etot = 0.0;
    vector<double> esector(Excitations::total, 0.0);
    const int nth = ::bagel::thread_budget::worker_threads();
    const bool is_imag = imag_;
    const bool use_dview =
        (auto_rt::pt2_denom_mode() >= 2) && sssr_ && imag_ && shift_ != 0.0;
    shared_ptr<const CASPT2::DenominatorView> dview = use_dview ? denom_view() : nullptr;
    const double* eig_ptr = eig_.data();
    const double e0_state = e0all_[istate];

    auto diag_sector_dot = [nth, is_imag, istate, &dview](
                               const int iext,
                               const Tensor_<double>& t, const Tensor_<double>* d,
                               const Tensor_<double>& sv, const Tensor_<double>& rv) -> double {
      double acc = 0.0;
      if (dview) {
        RMAWindow<double>::visit_local(
            {&t.storage_window(), &sv.storage_window(), &rv.storage_window()}, {},
            [&](size_t n, const vector<const double*>& in, const vector<double*>&) {
              if (!n) return;
              const double* tp = in[0];
              const double* sp = in[1];
              const double* rp = in[2];
              constexpr size_t panel = 4096;
              const size_t np = 1 + (n - 1) / panel;
              vector<double> partial(np, 0.0);
#ifdef _OPENMP
              #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(np >= 2 && nth > 1)
#endif
              for (size_t p = 0; p < np; ++p) {
                const size_t beg = p * panel;
                const size_t len = min<size_t>(panel, n - beg);
                double d_panel[panel];
                dview->fill_panel(istate, iext, beg, len, d_panel);
                double loc = 0.0;
#ifdef _OPENMP
                #pragma omp simd reduction(+:loc)
#endif
                for (size_t j = 0; j < len; ++j)
                  loc += (tp[beg + j] * d_panel[j]) * (sp[beg + j] + rp[beg + j]);
                partial[p] = loc;
              }
              for (size_t p = 0; p < np; ++p) acc += partial[p];
            });
        return acc;
      }
      RMAWindow<double>::visit_local(
          {&t.storage_window(), &d->storage_window(), &sv.storage_window(), &rv.storage_window()}, {},
          [&](size_t n, const vector<const double*>& in, const vector<double*>&) {
            if (!n) return;
            const double* tp = in[0];
            const double* dp = in[1];
            const double* sp = in[2];
            const double* rp = in[3];
            constexpr size_t panel = 4096;
            const size_t np = 1 + (n - 1) / panel;
            vector<double> partial(np, 0.0);
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(np >= 8 && nth > 1)
#endif
            for (size_t p = 0; p < np; ++p) {
              const size_t beg = p * panel;
              const size_t len = min<size_t>(panel, n - beg);
              double loc = 0.0;
              if (is_imag) {
#ifdef _OPENMP
                #pragma omp simd reduction(+:loc)
#endif
                for (size_t j = 0; j < len; ++j)
                  loc += (tp[beg + j] * dp[beg + j]) * (sp[beg + j] + rp[beg + j]);
              } else {
#ifdef _OPENMP
                #pragma omp simd reduction(+:loc)
#endif
                for (size_t j = 0; j < len; ++j)
                  loc += tp[beg + j] * (sp[beg + j] + rp[beg + j]);
              }
              partial[p] = loc;
            }
            for (size_t p = 0; p < np; ++p) acc += partial[p];
          });
      return acc;
    };

    // Contravariant 4-index sector dot: c0 * t[a0,a1,a2,a3] + c1 * t[a0,a3,a2,a1]
    // rv may be nullptr (treated as exact zero residual, e.g. Schur-eliminated aibj sector).
    auto contra_sector_dot = [nth, is_imag, istate, &dview, eig_ptr, e0_state](
                                 const int iext,
                                 const Tensor_<double>& t, const Tensor_<double>* d,
                                 const Tensor_<double>& sv, const Tensor_<double>* rv,
                                 const IndexRange& r0, const IndexRange& r1,
                                 const IndexRange& r2, const IndexRange& r3,
                                 const double c0, const double c1) -> double {
      struct T4 { size_t n0, n1, n2, n3, o0, o1, o2, o3, off0, off1; };
      vector<T4> tiles;
      for (auto& i3 : r3)
        for (auto& i2 : r2)
          for (auto& i1 : r1)
            for (auto& i0 : r0)
              if (t.is_local(i0, i1, i2, i3))
                tiles.push_back(T4{i0.size(), i1.size(), i2.size(), i3.size(),
                    i0.offset(), i1.offset(), i2.offset(), i3.offset(),
                    block_offset(t, i0, i1, i2, i3),
                    block_offset(t, i0, i3, i2, i1)});
      const double* tb = t.storage_window().local_data();
      const double* db = (is_imag && !dview) ? d->storage_window().local_data() : nullptr;
      const double* phi_p = (dview && iext != Excitations::aibj) ? dview->phi_ptr(istate, iext) : nullptr;
      const double* sb = sv.storage_window().local_data();
      const double* rb = rv ? rv->storage_window().local_data() : nullptr;
      vector<double> partial(tiles.size(), 0.0);
#ifdef _OPENMP
      #pragma omp parallel for schedule(dynamic, 1) num_threads(nth) proc_bind(close) if(tiles.size() >= 4 && nth > 1)
#endif
      for (size_t idx = 0; idx < tiles.size(); ++idx) {
        const auto& ti = tiles[idx];
        const size_t n0 = ti.n0, n1 = ti.n1, n2 = ti.n2, n3 = ti.n3;
        const size_t o0 = ti.o0, o1 = ti.o1, o2 = ti.o2, o3 = ti.o3;
        const double* p0 = tb + ti.off0;
        const double* p1 = tb + ti.off1;
        const double* pd = db ? (db + ti.off0) : nullptr;
        const double* ps = sb + ti.off0;
        const double* pr = rb ? (rb + ti.off0) : nullptr;
        double loc = 0.0;
        for (size_t j3 = 0; j3 < n3; ++j3)
          for (size_t j2 = 0; j2 < n2; ++j2)
            for (size_t j1 = 0; j1 < n1; ++j1) {
              const size_t off_0 = n0 * (j1 + n1 * (j2 + n2 * j3));
              const size_t off_1 = n0 * (j3 + n3 * (j2 + n2 * j1));
              const double* a0 = p0 + off_0;
              const double* a1 = p1 + off_1;
              const double* as = ps + off_0;
              const double* ar = pr ? (pr + off_0) : nullptr;
              if (is_imag) {
                if (dview) {
                  const double eo = CASPT2::DenominatorView::outer_energy(
                      iext, e0_state, eig_ptr, o1 + j1, o2 + j2, o3 + j3);
                  if (iext == Excitations::aibj) {
                    const double* ep = eig_ptr + o0;
                    if (ar) {
#ifdef _OPENMP
                      #pragma omp simd reduction(+:loc)
#endif
                      for (size_t j0 = 0; j0 < n0; ++j0)
                        loc += ((c0 * a0[j0] + c1 * a1[j0]) * (eo - ep[j0])) * (as[j0] + ar[j0]);
                    } else {
#ifdef _OPENMP
                      #pragma omp simd reduction(+:loc)
#endif
                      for (size_t j0 = 0; j0 < n0; ++j0)
                        loc += ((c0 * a0[j0] + c1 * a1[j0]) * (eo - ep[j0])) * as[j0];
                    }
                  } else {
                    const double* pp = phi_p + o0;
                    if (ar) {
#ifdef _OPENMP
                      #pragma omp simd reduction(+:loc)
#endif
                      for (size_t j0 = 0; j0 < n0; ++j0)
                        loc += ((c0 * a0[j0] + c1 * a1[j0]) * (eo + pp[j0])) * (as[j0] + ar[j0]);
                    } else {
#ifdef _OPENMP
                      #pragma omp simd reduction(+:loc)
#endif
                      for (size_t j0 = 0; j0 < n0; ++j0)
                        loc += ((c0 * a0[j0] + c1 * a1[j0]) * (eo + pp[j0])) * as[j0];
                    }
                  }
                } else {
                  const double* ad = pd + off_0;
                  if (ar) {
#ifdef _OPENMP
                    #pragma omp simd reduction(+:loc)
#endif
                    for (size_t j0 = 0; j0 < n0; ++j0)
                      loc += ((c0 * a0[j0] + c1 * a1[j0]) * ad[j0]) * (as[j0] + ar[j0]);
                  } else {
#ifdef _OPENMP
                    #pragma omp simd reduction(+:loc)
#endif
                    for (size_t j0 = 0; j0 < n0; ++j0)
                      loc += ((c0 * a0[j0] + c1 * a1[j0]) * ad[j0]) * as[j0];
                  }
                }
              } else {
                if (ar) {
#ifdef _OPENMP
                  #pragma omp simd reduction(+:loc)
#endif
                  for (size_t j0 = 0; j0 < n0; ++j0)
                    loc += (c0 * a0[j0] + c1 * a1[j0]) * (as[j0] + ar[j0]);
                } else {
#ifdef _OPENMP
                  #pragma omp simd reduction(+:loc)
#endif
                  for (size_t j0 = 0; j0 < n0; ++j0)
                    loc += (c0 * a0[j0] + c1 * a1[j0]) * as[j0];
                }
              }
            }
        partial[idx] = loc;
      }
      double acc = 0.0;
      for (double v : partial) acc += v;
      return acc;
    };

    out << setw(8) << iter;
    for (int ist = 0; ist != nstates_; ++ist) {
      if (!sssr_ || istate == ist) {
        const int pos = Excitations::aibj + (sssr_ ? 0 : ist);
        if (!data_[istate]->at(pos) || !s->data(istate)->at(pos)) continue;
        const Tensor_<double>* dt = dview ? nullptr : denom_[istate]->at(pos).get();
        esector[Excitations::aibj] += contra_sector_dot(
            Excitations::aibj,
            *data_[istate]->at(pos), dt,
            *s->data(istate)->at(pos), r->data(istate)->at(pos).get(),
            closed_, virt_, closed_, virt_, 8.0, -4.0);
      }
    }
    etot += esector[Excitations::aibj];
    out << setprecision(5) << setw(10) << esector[Excitations::aibj];

    for (int iext = Excitations::arbs; iext != Excitations::aibj; ++iext) {
      const int dataindex = sssr_ ? iext + istate * Excitations::total : iext;
      const Tensor_<double>* dt = dview ? nullptr : denom_[istate]->at(iext).get();
      if (iext == Excitations::arbi) {
        esector[iext] = contra_sector_dot(
            iext, *data_[istate]->at(iext), dt,
            *s->data(istate)->at(iext), r->data(istate)->at(iext).get(),
            interm_[dataindex], virt_, closed_, virt_, 2.0, -1.0);
      } else if (iext == Excitations::airj) {
        esector[iext] = contra_sector_dot(
            iext, *data_[istate]->at(iext), dt,
            *s->data(istate)->at(iext), r->data(istate)->at(iext).get(),
            interm_[dataindex], closed_, virt_, closed_, 2.0, -1.0);
      } else {
        esector[iext] = diag_sector_dot(
            iext, *data_[istate]->at(iext), dt,
            *s->data(istate)->at(iext), *r->data(istate)->at(iext));
      }
      out << setprecision(5) << setw(10) << esector[iext];
      etot += esector[iext];
    }

    out << setw(13) << setprecision(7) << etot << setw(11) << error << setw(7) << setprecision(2) << timing << endl;
    return etot;
  }

  shared_ptr<MultiTensor_<double>> tcovar = get_contravariant(istate, true);
  double etot = 0.0;
  vector<double> esector(Excitations::total);

  out << setw(8) << iter;
  for (int ist = 0; ist != nstates_; ++ist) {
    if (!sssr_ || istate == ist) {
      const int pos = Excitations::aibj + (sssr_ ? 0 : ist);
      if (!tcovar->at(pos) || !s->data(istate)->at(pos)) continue;
      esector[Excitations::aibj] += tcovar->at(pos)->dot_product(s->data(istate)->at(pos));
      if (r->data(istate)->at(pos))
        esector[Excitations::aibj] += tcovar->at(pos)->dot_product(r->data(istate)->at(pos));
    }
  }
  etot += esector[Excitations::aibj];
  out << setprecision(5) << setw(10) << esector[Excitations::aibj];
  for (int iext = Excitations::arbs; iext != Excitations::aibj; ++iext) {
    esector[iext] = tcovar->at(iext)->dot_product(s->data(istate)->at(iext)) + tcovar->at(iext)->dot_product(r->data(istate)->at(iext));
    out << setprecision(5) << setw(10) << esector[iext];
    etot += esector[iext];
  }

  out << setw(13) << setprecision(7) << etot << setw(11) << error << setw(7) << setprecision(2) << timing << endl;

  return etot;
}


double Orthogonal_Basis::metric_dot(const Orthogonal_Basis& other, const int istate, const int denom_power) const {
  if (istate < 0 || static_cast<size_t>(istate) >= data_.size() ||
      static_cast<size_t>(istate) >= other.data_.size())
    throw std::out_of_range("Orthogonal_Basis::metric_dot: state index out of range");
  if (!data_[istate] || !other.data_[istate])
    throw std::logic_error("Orthogonal_Basis::metric_dot: missing orthogonal state amplitude data");
  if (denom_power < 0 || denom_power > 2)
    throw std::invalid_argument("Orthogonal_Basis::metric_dot: unsupported denom_power (expected 0, 1, or 2)");
  if (!sssr_ || mpi__->size() != 1)
    throw std::logic_error("Orthogonal_Basis::metric_dot requires SS-SR on single MPI rank");
  const int dpow = imag_ ? denom_power : 0;
  const bool use_dview =
      (dpow > 0) && (auto_rt::pt2_denom_mode() >= 2) && sssr_ && imag_ && shift_ != 0.0 && mpi__->size() == 1;
  shared_ptr<const CASPT2::DenominatorView> dview = use_dview ? denom_view() : nullptr;
  if (dpow > 0 && !dview && !denom_[istate])
    ensure_denom_materialized();
  const double* eig_ptr = eig_.data();
  const double e0_state = e0all_[istate];
  const int nth = ::bagel::thread_budget::worker_threads();

  auto diag_dot = [nth, dpow, istate, &dview](
                      const int iext,
                      const Tensor_<double>& x,
                      const Tensor_<double>& y,
                      const Tensor_<double>* d) -> double {
    double acc = 0.0;
    constexpr size_t panel = 4096;
    if (dpow > 0 && dview) {
      RMAWindow<double>::visit_local(
          {&x.storage_window(), &y.storage_window()}, {},
          [&](size_t n, const vector<const double*>& in, const vector<double*>&) {
            if (!n) return;
            const double* xp = in[0];
            const double* yp = in[1];
            const size_t np = 1 + (n - 1) / panel;
            vector<double> partial(np, 0.0);
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(np >= 2 && nth > 1)
#endif
            for (size_t p = 0; p < np; ++p) {
              const size_t beg = p * panel;
              const size_t len = min<size_t>(panel, n - beg);
              double d_panel[panel];
              dview->fill_panel(istate, iext, beg, len, d_panel);
              double loc = 0.0;
              if (dpow == 2) {
#ifdef _OPENMP
                #pragma omp simd reduction(+:loc)
#endif
                for (size_t j = 0; j < len; ++j) {
                  const double dv = d_panel[j];
                  loc += (xp[beg + j] * dv) * (yp[beg + j] * dv);
                }
              } else {
#ifdef _OPENMP
                #pragma omp simd reduction(+:loc)
#endif
                for (size_t j = 0; j < len; ++j)
                  loc += (xp[beg + j] * d_panel[j]) * yp[beg + j];
              }
              partial[p] = loc;
            }
            for (size_t p = 0; p < np; ++p) acc += partial[p];
          });
      return acc;
    }
    vector<const RMAWindow<double>*> inputs = {&x.storage_window(), &y.storage_window()};
    if (dpow > 0) inputs.push_back(&d->storage_window());
    RMAWindow<double>::visit_local(
        inputs, {},
        [&](size_t n, const vector<const double*>& in, const vector<double*>&) {
          if (!n) return;
          const double* xp = in[0];
          const double* yp = in[1];
          const double* dp = (dpow > 0) ? in[2] : nullptr;
          const size_t np = 1 + (n - 1) / panel;
          vector<double> partial(np, 0.0);
#ifdef _OPENMP
          #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(np >= 8 && nth > 1)
#endif
          for (size_t p = 0; p < np; ++p) {
            const size_t beg = p * panel;
            const size_t len = min<size_t>(panel, n - beg);
            double loc = 0.0;
            if (dpow == 2) {
#ifdef _OPENMP
              #pragma omp simd reduction(+:loc)
#endif
              for (size_t j = 0; j < len; ++j) {
                const double dv = dp[beg + j];
                loc += (xp[beg + j] * dv) * (yp[beg + j] * dv);
              }
            } else if (dpow == 1) {
#ifdef _OPENMP
              #pragma omp simd reduction(+:loc)
#endif
              for (size_t j = 0; j < len; ++j)
                loc += (xp[beg + j] * dp[beg + j]) * yp[beg + j];
            } else {
#ifdef _OPENMP
              #pragma omp simd reduction(+:loc)
#endif
              for (size_t j = 0; j < len; ++j)
                loc += xp[beg + j] * yp[beg + j];
            }
            partial[p] = loc;
          }
          for (size_t p = 0; p < np; ++p) acc += partial[p];
        });
    return acc;
  };

  auto contra_dot = [nth, dpow, istate, &dview, eig_ptr, e0_state](
                        const int iext,
                        const Tensor_<double>& x,
                        const Tensor_<double>& y,
                        const Tensor_<double>* d,
                        const IndexRange& r0, const IndexRange& r1,
                        const IndexRange& r2, const IndexRange& r3,
                        const double c0, const double c1) -> double {
    struct T4 { size_t n0, n1, n2, n3, o0, o1, o2, o3, off0, off1; };
    vector<T4> tiles;
    for (auto& i3 : r3)
      for (auto& i2 : r2)
        for (auto& i1 : r1)
          for (auto& i0 : r0)
            if (x.is_local(i0, i1, i2, i3))
              tiles.push_back(T4{i0.size(), i1.size(), i2.size(), i3.size(),
                  i0.offset(), i1.offset(), i2.offset(), i3.offset(),
                  block_offset(x, i0, i1, i2, i3),
                  block_offset(x, i0, i3, i2, i1)});
    const double* xb = x.storage_window().local_data();
    const double* yb = y.storage_window().local_data();
    const double* db = (dpow > 0 && !dview) ? d->storage_window().local_data() : nullptr;
    const double* phi_p = (dpow > 0 && dview && iext != Excitations::aibj) ? dview->phi_ptr(istate, iext) : nullptr;
    vector<double> partial(tiles.size(), 0.0);
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) num_threads(nth) proc_bind(close) if(tiles.size() >= 4 && nth > 1)
#endif
    for (size_t idx = 0; idx < tiles.size(); ++idx) {
      const auto& ti = tiles[idx];
      const size_t n0 = ti.n0, n1 = ti.n1, n2 = ti.n2, n3 = ti.n3;
      const size_t o0 = ti.o0, o1 = ti.o1, o2 = ti.o2, o3 = ti.o3;
      const double* p0 = xb + ti.off0;
      const double* p1 = xb + ti.off1;
      const double* py = yb + ti.off0;
      const double* pd = db ? (db + ti.off0) : nullptr;
      double loc = 0.0;
      for (size_t j3 = 0; j3 < n3; ++j3)
        for (size_t j2 = 0; j2 < n2; ++j2)
          for (size_t j1 = 0; j1 < n1; ++j1) {
            const size_t off_0 = n0 * (j1 + n1 * (j2 + n2 * j3));
            const size_t off_1 = n0 * (j3 + n3 * (j2 + n2 * j1));
            const double* a0 = p0 + off_0;
            const double* a1 = p1 + off_1;
            const double* ay = py + off_0;
            if (dpow > 0) {
              if (dview) {
                const double eo = CASPT2::DenominatorView::outer_energy(
                    iext, e0_state, eig_ptr, o1 + j1, o2 + j2, o3 + j3);
                if (iext == Excitations::aibj) {
                  const double* ep = eig_ptr + o0;
                  if (dpow == 2) {
#ifdef _OPENMP
                    #pragma omp simd reduction(+:loc)
#endif
                    for (size_t j0 = 0; j0 < n0; ++j0) {
                      const double dv = eo - ep[j0];
                      loc += ((c0 * a0[j0] + c1 * a1[j0]) * dv) * (ay[j0] * dv);
                    }
                  } else {
#ifdef _OPENMP
                    #pragma omp simd reduction(+:loc)
#endif
                    for (size_t j0 = 0; j0 < n0; ++j0)
                      loc += ((c0 * a0[j0] + c1 * a1[j0]) * (eo - ep[j0])) * ay[j0];
                  }
                } else {
                  const double* pp = phi_p + o0;
                  if (dpow == 2) {
#ifdef _OPENMP
                    #pragma omp simd reduction(+:loc)
#endif
                    for (size_t j0 = 0; j0 < n0; ++j0) {
                      const double dv = eo + pp[j0];
                      loc += ((c0 * a0[j0] + c1 * a1[j0]) * dv) * (ay[j0] * dv);
                    }
                  } else {
#ifdef _OPENMP
                    #pragma omp simd reduction(+:loc)
#endif
                    for (size_t j0 = 0; j0 < n0; ++j0)
                      loc += ((c0 * a0[j0] + c1 * a1[j0]) * (eo + pp[j0])) * ay[j0];
                  }
                }
              } else {
                const double* ad = pd + off_0;
                if (dpow == 2) {
#ifdef _OPENMP
                  #pragma omp simd reduction(+:loc)
#endif
                  for (size_t j0 = 0; j0 < n0; ++j0) {
                    const double dv = ad[j0];
                    loc += ((c0 * a0[j0] + c1 * a1[j0]) * dv) * (ay[j0] * dv);
                  }
                } else {
#ifdef _OPENMP
                  #pragma omp simd reduction(+:loc)
#endif
                  for (size_t j0 = 0; j0 < n0; ++j0)
                    loc += ((c0 * a0[j0] + c1 * a1[j0]) * ad[j0]) * ay[j0];
                }
              }
            } else {
#ifdef _OPENMP
              #pragma omp simd reduction(+:loc)
#endif
              for (size_t j0 = 0; j0 < n0; ++j0)
                loc += (c0 * a0[j0] + c1 * a1[j0]) * ay[j0];
            }
          }
      partial[idx] = loc;
    }
    double acc = 0.0;
    for (double v : partial) acc += v;
    return acc;
  };

  double total = 0.0;
  {
    const int pos = Excitations::aibj;
    if (data_[istate]->at(pos) && other.data_[istate]->at(pos)) {
      const Tensor_<double>* dt = (dpow > 0 && !dview) ? denom_[istate]->at(pos).get() : nullptr;
      total += contra_dot(Excitations::aibj,
                          *data_[istate]->at(pos), *other.data_[istate]->at(pos), dt,
                          closed_, virt_, closed_, virt_, 8.0, -4.0);
    }
  }
  for (int iext = Excitations::arbs; iext != Excitations::aibj; ++iext) {
    const int dataindex = iext + istate * Excitations::total;
    const Tensor_<double>* dt = (dpow > 0 && !dview) ? denom_[istate]->at(iext).get() : nullptr;
    if (iext == Excitations::arbi) {
      total += contra_dot(iext, *data_[istate]->at(iext), *other.data_[istate]->at(iext), dt,
                          interm_[dataindex], virt_, closed_, virt_, 2.0, -1.0);
    } else if (iext == Excitations::airj) {
      total += contra_dot(iext, *data_[istate]->at(iext), *other.data_[istate]->at(iext), dt,
                          interm_[dataindex], closed_, virt_, closed_, 2.0, -1.0);
    } else {
      total += diag_dot(iext, *data_[istate]->at(iext), *other.data_[istate]->at(iext), dt);
    }
  }
  return total;
}


// copy of the functions in SpinFreeMethod to initialize transformed tensors
void Orthogonal_Basis::loop_over(function<void(const Index&, const Index&, const Index&, const Index&)> func) const {
  for (auto& i3 : virt_)
    for (auto& i2 : closed_)
      for (auto& i1 : virt_)
        for (auto& i0 : closed_)
          func(i0, i1, i2, i3);
  for (auto& i2 : active_)
    for (auto& i0 : active_)
      for (auto& i3 : virt_)
        for (auto& i1 : virt_)
          func(i0, i1, i2, i3);
  for (auto& i0 : active_)
    for (auto& i3 : virt_)
      for (auto& i2 : closed_)
        for (auto& i1 : virt_)
          func(i0, i1, i2, i3);
  for (auto& i3 : active_)
    for (auto& i2 : closed_)
      for (auto& i1 : virt_)
        for (auto& i0 : closed_)
          func(i0, i1, i2, i3);
  for (auto& i3 : active_)
    for (auto& i1 : active_)
      for (auto& i2 : closed_)
        for (auto& i0 : closed_)
          func(i0, i1, i2, i3);
  for (auto& i3 : active_)
    for (auto& i2 : active_)
      for (auto& i1 : virt_)
        for (auto& i0 : closed_) {
          func(i0, i1, i2, i3);
          func(i2, i1, i0, i3);
        }
  for (auto& i3 : active_)
    for (auto& i2 : active_)
      for (auto& i0 : active_)
        for (auto& i1 : virt_)
          func(i0, i1, i2, i3);
  for (auto& i3 : active_)
    for (auto& i1 : active_)
      for (auto& i0 : active_)
        for (auto& i2 : closed_)
          func(i0, i1, i2, i3);
}


shared_ptr<Tensor_<double>> Orthogonal_Basis::init_amplitude() const {
  unordered_set<size_t> sparse;
  auto put = [&sparse](const Index& i0, const Index& i1, const Index& i2, const Index& i3) {
    sparse.insert(generate_hash_key(i0, i1, i2, i3));
  };
  loop_over(put);

  IndexRange occ(closed_);   occ.merge(active_);
  IndexRange virt(active_);  virt.merge(virt_);

  return make_shared<Tensor_<double>>(vector<IndexRange>{occ, virt, occ, virt}, /*kramers*/false, sparse, /*alloc*/true);
}


#endif
