//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: CASPT2.cc
// Copyright (C) 2014 Quantum Simulation Technologies, Inc.
//
// Author: Toru Shiozaki <shiozaki@qsimulate.com>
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
#include <src/ci/fci/native_csf/native_context.h>

#ifdef COMPILE_SMITH


#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <iomanip>
#include <cstdlib>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <unordered_set>
#include <utility>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef HAVE_MKL_H
#include "mkl_service.h"
#endif
#include <src/smith/caspt2/CASPT2.h>
#include <src/smith/caspt2/residual_gamma.h>
#include <src/util/archive.h>
#include <src/util/parallel/rma_scratch_pool.h>
#include <src/util/parallel/thread_budget.h>
#include <src/smith/caspt2/smith_opt_runtime.h>
#include <src/smith/smith_opt_config.h>
#include <src/smith/caspt2/smith_dag_opt.h>
#include <src/smith/caspt2/smith_v2_runtime.h>
#include <src/smith/caspt2/generated_v2/auto_v2_builder_caspt2_sourceq.h>
#include <src/smith/caspt2/denominator_view.h>
#include <src/smith/caspt2/orthogonal_residual.h>
#include <src/smith/caspt2/subspace_products.h>
#include <src/util/namd/namd_session.h>
#if defined(__has_include)
#if __has_include(<src/smith/caspt2/fast_density_deci.h>)
#include <src/smith/caspt2/fast_density_deci.h>
#define BAGEL_HAVE_FAST_DENSITY_DECI 1
#endif
#endif
#include <src/smith/caspt2/MSCASPT2.h>

using namespace std;
using namespace bagel;
using namespace bagel::SMITH;

namespace {
bool mixed_lambda_source(const SMITH_Info<double>& info, const int nstates) {
  return ::bagel::smith_opt::active_config().lambda_source &&
         nstates > 1 && info.do_ms() && info.sssr() && info.orthogonal_basis() &&
         info.shift_imag() && info.shift() != 0.0 && info.external_rdm().empty();
}

bool solver_mem_opt_enabled() {
  return ::bagel::smith_opt::active_config().solver_mem_opt;
}

bool caspt2_iter_profile_enabled() {
  return ::bagel::smith_opt::active_config().caspt2_iter_profile;
}

double steady_now_sec() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool projected_residual_enabled(const SMITH_Info<double>& info) {
  return ::bagel::smith_opt::active_config().projected_residual &&
         info.sssr() && info.orthogonal_basis() &&
         info.shift_imag() && info.shift() != 0.0 && info.external_rdm().empty();
}

struct OperatorFingerprint {
  int nstates = 0;
  bool sssr = false;
  bool shift_imag = false;
  double shift = 0.0;
  std::vector<double> e0all;
  OperatorFingerprint() = default;
  OperatorFingerprint(const int ns, const bool sr, const bool si, const double sh, std::vector<double> e0)
      : nstates(ns), sssr(sr), shift_imag(si), shift(sh), e0all(std::move(e0)) {}
  bool matches(const OperatorFingerprint& o) const {
    return nstates == o.nstates && sssr == o.sssr && shift_imag == o.shift_imag &&
           shift == o.shift && e0all == o.e0all;
  }
};

struct RecycledBasisPair {
  std::shared_ptr<MultiTensor_<double>> u;
  std::shared_ptr<MultiTensor_<double>> w;  // w = A_l * u, W^T W = I
};

struct StateKrylovCache {
  bool schur_mode = false;
  double max_cond = 1.0;
  std::vector<RecycledBasisPair> pairs;
};

struct ProjectedDiagEntry {
  std::weak_ptr<Orthogonal_Basis> owner;
  std::vector<std::shared_ptr<MultiTensor_<double>>> diag_projected;
  std::vector<uint8_t> state_conv;
  OperatorFingerprint fp;
  std::vector<StateKrylovCache> krylov_recycle;
};

std::mutex& projected_diag_mutex() {
  static std::mutex m;
  return m;
}

std::map<const Orthogonal_Basis*, ProjectedDiagEntry>& projected_diag_store() {
  static std::map<const Orthogonal_Basis*, ProjectedDiagEntry> store;
  return store;
}

void store_projected_diag(const std::shared_ptr<Orthogonal_Basis>& owner,
                          std::vector<std::shared_ptr<MultiTensor_<double>>> diag,
                          std::vector<uint8_t> state_conv,
                          OperatorFingerprint fp = OperatorFingerprint{},
                          std::vector<StateKrylovCache> krylov_recycle = {}) {
  std::lock_guard<std::mutex> lock(projected_diag_mutex());
  auto& store = projected_diag_store();
  for (auto it = store.begin(); it != store.end(); ) {
    if (it->second.owner.expired()) it = store.erase(it);
    else ++it;
  }
  store[owner.get()] = ProjectedDiagEntry{
      owner, std::move(diag), std::move(state_conv), std::move(fp), std::move(krylov_recycle)};
}

std::vector<std::shared_ptr<MultiTensor_<double>>> lookup_projected_diag(const Orthogonal_Basis* owner) {
  std::lock_guard<std::mutex> lock(projected_diag_mutex());
  auto& store = projected_diag_store();
  auto it = store.find(owner);
  if (it == store.end() || it->second.owner.expired()) return {};
  return it->second.diag_projected;
}

bool is_state_converged(const Orthogonal_Basis* owner, int istate) {
  std::lock_guard<std::mutex> lock(projected_diag_mutex());
  auto& store = projected_diag_store();
  auto it = store.find(owner);
  if (it == store.end() || it->second.owner.expired()) return false;
  return istate >= 0 && static_cast<size_t>(istate) < it->second.state_conv.size()
      && (it->second.state_conv[istate] != 0);
}

void erase_projected_diag(const Orthogonal_Basis* owner) {
  std::lock_guard<std::mutex> lock(projected_diag_mutex());
  auto& store = projected_diag_store();
  for (auto it = store.begin(); it != store.end(); ) {
    if (it->first == owner || it->second.owner.expired()) it = store.erase(it);
    else ++it;
  }
}

bool checkout_krylov_state(const Orthogonal_Basis* owner,
                           const OperatorFingerprint& fp,
                           const int istate,
                           const bool schur_mode,
                           StateKrylovCache& out) {
  std::lock_guard<std::mutex> lock(projected_diag_mutex());
  auto& store = projected_diag_store();
  auto it = store.find(owner);
  if (it == store.end() || it->second.owner.expired()) return false;
  if (!it->second.fp.matches(fp)) return false;
  if (istate < 0 || static_cast<size_t>(istate) >= it->second.krylov_recycle.size()) return false;
  auto& slot = it->second.krylov_recycle[static_cast<size_t>(istate)];
  if (!slot.pairs.empty() && slot.schur_mode != schur_mode) return false;
  out = std::move(slot);
  slot = StateKrylovCache{};
  slot.schur_mode = schur_mode;
  out.schur_mode = schur_mode;
  return true;
}

void restore_krylov_state(const Orthogonal_Basis* owner,
                          const OperatorFingerprint& fp,
                          const int istate,
                          StateKrylovCache&& cache) {
  std::lock_guard<std::mutex> lock(projected_diag_mutex());
  auto& store = projected_diag_store();
  auto it = store.find(owner);
  if (it == store.end() || it->second.owner.expired()) return;
  if (!it->second.fp.matches(fp)) return;
  if (istate < 0 || static_cast<size_t>(istate) >= it->second.krylov_recycle.size()) return;
  it->second.krylov_recycle[static_cast<size_t>(istate)] = std::move(cache);
}

struct ScopedKrylovRestore {
  const Orthogonal_Basis* owner = nullptr;
  const OperatorFingerprint* fp = nullptr;
  int istate = -1;
  bool active = false;
  StateKrylovCache cache;

  void engage(const Orthogonal_Basis* o, const OperatorFingerprint* f, const int st, const bool schur_mode) {
    owner = o;
    fp = f;
    istate = st;
    active = checkout_krylov_state(owner, *fp, istate, schur_mode, cache);
  }
  ~ScopedKrylovRestore() {
    if (active && owner && fp)
      restore_krylov_state(owner, *fp, istate, std::move(cache));
  }
};

class RecyclingCASPT2LinearRM : public bagel::SMITH::CASPT2::CASPT2LinearRM {
 public:
  using bagel::SMITH::CASPT2::CASPT2LinearRM::CASPT2LinearRM;
  const MultiTensor_<double>* front_c_ptr() const {
    return c_.empty() ? nullptr : c_.front().get();
  }
  const MultiTensor_<double>* front_sigma_ptr() const {
    return sigma_.empty() ? nullptr : sigma_.front().get();
  }
  std::shared_ptr<MultiTensor_<double>> take_front_sigma() {
    if (!sigma_.empty() && sigma_.front().use_count() == 1) {
      auto out = std::const_pointer_cast<MultiTensor_<double>>(std::move(sigma_.front()));
      sigma_.pop_front();
      return out;
    }
    return sigma_.empty() ? nullptr : sigma_.front()->copy();
  }
  const std::list<std::shared_ptr<const MultiTensor_<double>>>& basis_c() const { return c_; }
  const std::list<std::shared_ptr<const MultiTensor_<double>>>& basis_sigma() const { return sigma_; }
};

double mt_dot_parallel(const MultiTensor_<double>& a, const MultiTensor_<double>& b) {
  const int nth = ::bagel::thread_budget::worker_threads();
  constexpr size_t panel_rows = 4096;
  double sum = 0.0;
  const size_t nsec = std::min(a.nref(), b.nref());
  for (size_t s = 0; s < nsec; ++s) {
    sum += a.fac(s) * b.fac(s);
    if (!a.at(s) || !b.at(s)) continue;
    RMAWindow<double>::visit_local(
        {&a.at(s)->storage_window(), &b.at(s)->storage_window()}, {},
        [&](size_t n, const std::vector<const double*>& in, const std::vector<double*>&) {
          if (!n) return;
          const double* pa = in[0];
          const double* pb = in[1];
          const size_t panels = 1 + (n - 1) / panel_rows;
          std::vector<double> partial(panels, 0.0);
#ifdef _OPENMP
          #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(panels >= 8 && nth > 1)
#endif
          for (size_t k = 0; k < panels; ++k) {
            const size_t beg = k * panel_rows;
            const size_t len = std::min<size_t>(panel_rows, n - beg);
            double loc = 0.0;
#ifdef _OPENMP
            #pragma omp simd reduction(+:loc)
#endif
            for (size_t j = 0; j < len; ++j)
              loc += pa[beg + j] * pb[beg + j];
            partial[k] = loc;
          }
          for (size_t k = 0; k < panels; ++k) sum += partial[k];
        });
  }
  return sum;
}

double mt_norm_parallel(const MultiTensor_<double>& a) {
  return ::bagel::SMITH::CASPT2::parallel_norm_multitensor(a);
}

void mt_axpy_parallel(const double alpha, const MultiTensor_<double>& x, MultiTensor_<double>& y) {
  if (alpha == 0.0) return;
  const int nth = ::bagel::thread_budget::worker_threads();
  const size_t nsec = std::min(x.nref(), y.nref());
  for (size_t s = 0; s < nsec; ++s) {
    y.fac(s) += alpha * x.fac(s);
    if (!x.at(s) || !y.at(s)) continue;
    auto& ywin = y.at(s)->storage_window();
    RMAWindow<double>::visit_local(
        {&x.at(s)->storage_window()}, {&ywin},
        [nth, alpha](size_t n, const std::vector<const double*>& in, const std::vector<double*>& out) {
          const double* px = in[0];
          double* py = out[0];
#ifdef _OPENMP
          #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(n >= 16384 && nth > 1)
#endif
          for (size_t j = 0; j < n; ++j)
            py[j] += alpha * px[j];
        });
  }
}

void mt_scale_parallel(const double alpha, MultiTensor_<double>& x) {
  const int nth = ::bagel::thread_budget::worker_threads();
  for (size_t s = 0; s < x.nref(); ++s) {
    x.fac(s) *= alpha;
    if (!x.at(s)) continue;
    auto& xwin = x.at(s)->storage_window();
    RMAWindow<double>::visit_local(
        {&xwin}, {&xwin},
        [nth, alpha](size_t n, const std::vector<const double*>&, const std::vector<double*>& out) {
          double* px = out[0];
#ifdef _OPENMP
          #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(n >= 16384 && nth > 1)
#endif
          for (size_t j = 0; j < n; ++j)
            px[j] *= alpha;
        });
  }
}

void fill_scaled_tensor_parallel(const double alpha, const Tensor_<double>& src, Tensor_<double>& dst) {
  const int nth = ::bagel::thread_budget::worker_threads();
  auto& dwin = dst.storage_window();
  RMAWindow<double>::visit_local(
      {&src.storage_window()}, {&dwin},
      [nth, alpha](size_t n, const std::vector<const double*>& in, const std::vector<double*>& out) {
        const double* ps = in[0];
        double* pd = out[0];
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(n >= 16384 && nth > 1)
#endif
        for (size_t j = 0; j < n; ++j)
          pd[j] = alpha * ps[j];
      });
}

void tensor_axpy_parallel(const double alpha, const Tensor_<double>& src, Tensor_<double>& dst) {
  if (alpha == 0.0) return;
  const int nth = ::bagel::thread_budget::worker_threads();
  auto& dwin = dst.storage_window();
  RMAWindow<double>::visit_local(
      {&src.storage_window()}, {&dwin},
      [nth, alpha](size_t n, const std::vector<const double*>& in, const std::vector<double*>& out) {
        const double* ps = in[0];
        double* pd = out[0];
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(n >= 16384 && nth > 1)
#endif
        for (size_t j = 0; j < n; ++j)
          pd[j] += alpha * ps[j];
      });
}

template <class Fn>
void loop_over_non_aibj(const IndexRange& closed,
                        const IndexRange& active,
                        const IndexRange& virt,
                        Fn&& fn) {
  for (const auto& i2 : active)
    for (const auto& i0 : active)
      for (const auto& i3 : virt)
        for (const auto& i1 : virt)
          fn(i0, i1, i2, i3);
  for (const auto& i0 : active)
    for (const auto& i3 : virt)
      for (const auto& i2 : closed)
        for (const auto& i1 : virt)
          fn(i0, i1, i2, i3);
  for (const auto& i3 : active)
    for (const auto& i2 : closed)
      for (const auto& i1 : virt)
        for (const auto& i0 : closed)
          fn(i0, i1, i2, i3);
  for (const auto& i3 : active)
    for (const auto& i1 : active)
      for (const auto& i2 : closed)
        for (const auto& i0 : closed)
          fn(i0, i1, i2, i3);
  for (const auto& i3 : active)
    for (const auto& i2 : active)
      for (const auto& i1 : virt)
        for (const auto& i0 : closed) {
          fn(i0, i1, i2, i3);
          fn(i2, i1, i0, i3);
        }
  for (const auto& i3 : active)
    for (const auto& i2 : active)
      for (const auto& i0 : active)
        for (const auto& i1 : virt)
          fn(i0, i1, i2, i3);
  for (const auto& i3 : active)
    for (const auto& i1 : active)
      for (const auto& i0 : active)
        for (const auto& i2 : closed)
          fn(i0, i1, i2, i3);
}

shared_ptr<Tensor_<double>> make_residual_no_aibj(const Tensor_<double>& v2,
                                                  const IndexRange& closed,
                                                  const IndexRange& active,
                                                  const IndexRange& virt) {
  if (active.range().empty() || closed.range().empty() || virt.range().empty())
    return nullptr;
  std::unordered_set<size_t> sparse;
  loop_over_non_aibj(closed, active, virt,
      [&sparse](const Index& i0, const Index& i1, const Index& i2, const Index& i3) {
        sparse.insert(generate_hash_key(i2, i3, i0, i1));
      });
  if (sparse.empty())
    return nullptr;
  return make_shared<Tensor_<double>>(v2.indexrange(), /*kramers*/false, sparse, /*alloc*/true);
}

double fast_dot_product_transpose(const Tensor_<double>& r,
                                  const Tensor_<double>& t2,
                                  const IndexRange& closed,
                                  const IndexRange& active,
                                  const IndexRange& virt,
                                  const bool include_aibj) {
  struct DotBlock {
    size_t m1, m2, roff, toff;
  };
  std::vector<DotBlock> blocks;
  auto add_block = [&](const Index& i0, const Index& i1, const Index& i2, const Index& i3) {
    if (!r.exists(i2, i3, i0, i1) || !t2.exists(i0, i1, i2, i3)) return;
    if (!r.is_local(i2, i3, i0, i1)) return;
    size_t rrank = 0, roff = 0, rsz = 0;
    std::tie(rrank, roff, rsz) = r.storage_window().locate(generate_hash_key(i2, i3, i0, i1));
    (void)rrank;
    if (rsz == 0) return;
    size_t trank = 0, toff = 0, tsz = 0;
    std::tie(trank, toff, tsz) = t2.storage_window().locate(generate_hash_key(i0, i1, i2, i3));
    (void)trank;
    if (tsz != rsz) return;
    blocks.push_back(DotBlock{i0.size() * i1.size(), i2.size() * i3.size(), roff, toff});
  };
  if (include_aibj) {
    for (const auto& i3 : virt)
      for (const auto& i2 : closed)
        for (const auto& i1 : virt)
          for (const auto& i0 : closed)
            add_block(i0, i1, i2, i3);
  }
  loop_over_non_aibj(closed, active, virt, add_block);
  if (blocks.empty()) return 0.0;

  const double* rbase = r.storage_window().local_data();
  const double* tbase = t2.storage_window().local_data();
  const size_t nblk = blocks.size();
  std::vector<double> partial(nblk, 0.0);
  const int nth = ::bagel::thread_budget::worker_threads();
  constexpr size_t tile = 32;
#ifdef _OPENMP
  #pragma omp parallel for schedule(dynamic, 1) num_threads(nth) proc_bind(close) if(nblk >= 4 && nth > 1)
#endif
  for (size_t bi = 0; bi < nblk; ++bi) {
    const DotBlock& b = blocks[bi];
    const size_t m1 = b.m1;
    const size_t m2 = b.m2;
    const double* rp = rbase + b.roff;
    const double* tp = tbase + b.toff;
    double loc = 0.0;
    for (size_t p0 = 0; p0 < m1; p0 += tile) {
      const size_t p_end = std::min(m1, p0 + tile);
      for (size_t q0 = 0; q0 < m2; q0 += tile) {
        const size_t q_end = std::min(m2, q0 + tile);
        for (size_t p = p0; p < p_end; ++p) {
          const double* rrow = rp + m2 * p;
          const double* tcol = tp + p;
          double s = 0.0;
          for (size_t q = q0; q < q_end; ++q)
            s += rrow[q] * tcol[m1 * q];
          loc += s;
        }
      }
    }
    partial[bi] = loc;
  }
  double total = 0.0;
  for (size_t bi = 0; bi < nblk; ++bi) total += partial[bi];
  return total;
}

bool mt_same_layout(const MultiTensor_<double>& a, const MultiTensor_<double>& b) {
  if (a.nref() != b.nref()) return false;
  for (size_t s = 0; s < a.nref(); ++s) {
    const auto xa = a.at(s), xb = b.at(s);
    if (static_cast<bool>(xa) != static_cast<bool>(xb)) return false;
    if (xa && !xa->same_storage_layout(*xb)) return false;
  }
  return true;
}

void mt_project_rhs(const std::vector<RecycledBasisPair>& pairs,
                    const MultiTensor_<double>& g,
                    std::vector<double>& y_out,
                    double& g_norm2_out) {
  const size_t m = pairs.size();
  y_out.assign(m, 0.0);
  g_norm2_out = 0.0;
  const int nth = ::bagel::thread_budget::worker_threads();
  constexpr size_t panel_rows = 4096;
  for (size_t s = 0; s < g.nref(); ++s) {
    const double gf = g.fac(s);
    g_norm2_out += gf * gf;
    for (size_t k = 0; k < m; ++k)
      y_out[k] -= pairs[k].w->fac(s) * gf;
    if (!g.at(s)) continue;
    std::vector<const RMAWindow<double>*> inputs;
    inputs.reserve(m + 1);
    for (size_t k = 0; k < m; ++k)
      inputs.push_back(&pairs[k].w->at(s)->storage_window());
    inputs.push_back(&g.at(s)->storage_window());
    RMAWindow<double>::visit_local(
        inputs, {},
        [&](size_t n, const std::vector<const double*>& view, const std::vector<double*>&) {
          if (!n) return;
          const size_t cols = m + 1;
          const size_t panels = 1 + (n - 1) / panel_rows;
          std::vector<double> partial(panels * cols, 0.0);
          const double* gv = view[m];
#ifdef _OPENMP
          #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(panels >= 4 && nth > 1)
#endif
          for (size_t p = 0; p < panels; ++p) {
            const size_t beg = p * panel_rows;
            const size_t len = std::min<size_t>(panel_rows, n - beg);
            double* outp = partial.data() + p * cols;
            const double* gp = gv + beg;
            double g2 = 0.0;
#ifdef _OPENMP
            #pragma omp simd reduction(+:g2)
#endif
            for (size_t j = 0; j < len; ++j)
              g2 += gp[j] * gp[j];
            outp[m] = g2;
            for (size_t k = 0; k < m; ++k) {
              const double* wp = view[k] + beg;
              double d = 0.0;
#ifdef _OPENMP
              #pragma omp simd reduction(+:d)
#endif
              for (size_t j = 0; j < len; ++j)
                d += wp[j] * gp[j];
              outp[k] = d;
            }
          }
          for (size_t p = 0; p < panels; ++p) {
            const double* outp = partial.data() + p * cols;
            for (size_t k = 0; k < m; ++k)
              y_out[k] -= outp[k];
            g_norm2_out += outp[m];
          }
        });
  }
}

double mt_linear_combine_uw_and_add_rhs(const std::vector<RecycledBasisPair>& pairs,
                                        const std::vector<double>& y,
                                        const MultiTensor_<double>& rhs,
                                        MultiTensor_<double>& x_out,
                                        MultiTensor_<double>& r_out) {
  const size_t m = pairs.size();
  if (m == 0) return mt_norm_parallel(rhs);
  const int nth = ::bagel::thread_budget::worker_threads();
  constexpr size_t panel_rows = 4096;
  double r_norm2 = 0.0;
  for (size_t sec = 0; sec < x_out.nref(); ++sec) {
    double fx = 0.0, fs = 0.0;
    for (size_t k = 0; k < m; ++k) {
      fx += y[k] * pairs[k].u->fac(sec);
      fs += y[k] * pairs[k].w->fac(sec);
    }
    x_out.fac(sec) = fx;
    const double fr = rhs.fac(sec) + fs;
    r_out.fac(sec) = fr;
    r_norm2 += fr * fr;
    if (!x_out.at(sec)) continue;
    std::vector<const RMAWindow<double>*> inputs;
    inputs.reserve(2 * m + 1);
    for (size_t k = 0; k < m; ++k) {
      inputs.push_back(&pairs[k].u->at(sec)->storage_window());
      inputs.push_back(&pairs[k].w->at(sec)->storage_window());
    }
    inputs.push_back(&rhs.at(sec)->storage_window());
    std::vector<RMAWindow<double>*> outputs = {
        &x_out.at(sec)->storage_window(),
        &r_out.at(sec)->storage_window()
    };
    RMAWindow<double>::visit_local(
        inputs, outputs,
        [&](size_t n, const std::vector<const double*>& view, const std::vector<double*>& write) {
          if (!n) return;
          const size_t panels = 1 + (n - 1) / panel_rows;
          std::vector<double> partial(panels, 0.0);
          double* xp = write[0];
          double* rp = write[1];
          const double* gv = view[2 * m];
#ifdef _OPENMP
          #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(panels >= 4 && nth > 1)
#endif
          for (size_t p = 0; p < panels; ++p) {
            const size_t beg = p * panel_rows;
            const size_t len = std::min<size_t>(panel_rows, n - beg);
            const double y0 = y[0];
            const double* u0 = view[0] + beg;
            const double* w0 = view[1] + beg;
            const double* gp = gv + beg;
            double* xo = xp + beg;
            double* ro = rp + beg;
#ifdef _OPENMP
            #pragma omp simd
#endif
            for (size_t j = 0; j < len; ++j) {
              xo[j] = y0 * u0[j];
              ro[j] = gp[j] + y0 * w0[j];
            }
            for (size_t k = 1; k < m; ++k) {
              const double yk = y[k];
              const double* uk = view[2 * k] + beg;
              const double* wk = view[2 * k + 1] + beg;
#ifdef _OPENMP
              #pragma omp simd
#endif
              for (size_t j = 0; j < len; ++j) {
                xo[j] += yk * uk[j];
                ro[j] += yk * wk[j];
              }
            }
            double loc = 0.0;
#ifdef _OPENMP
            #pragma omp simd reduction(+:loc)
#endif
            for (size_t j = 0; j < len; ++j)
              loc += ro[j] * ro[j];
            partial[p] = loc;
          }
          for (size_t p = 0; p < panels; ++p)
            r_norm2 += partial[p];
        });
  }
  return std::sqrt(r_norm2);
}

bool append_orthonormal_pair_move_w(StateKrylovCache& cache,
                                    const MultiTensor_<double>& u_src,
                                    std::shared_ptr<MultiTensor_<double>> w_owned,
                                    const int max_vecs) {
  if (max_vecs <= 0 || static_cast<int>(cache.pairs.size()) >= max_vecs || !w_owned) return false;
  if (!mt_same_layout(u_src, *w_owned)) return false;
  if (!cache.pairs.empty() && !mt_same_layout(*cache.pairs[0].u, u_src)) return false;
  const double w_orig_norm = mt_norm_parallel(*w_owned);
  const double u_orig_norm = mt_norm_parallel(u_src);
  if (!std::isfinite(w_orig_norm) || !std::isfinite(u_orig_norm) ||
      w_orig_norm <= 1.0e-14 || u_orig_norm <= 1.0e-14)
    return false;

  auto u = u_src.copy();
  auto w = std::move(w_owned);
  double wn = w_orig_norm;
  if (!cache.pairs.empty()) {
    // Two-pass Modified Gram-Schmidt in W-space preserving w = A * u identically.
    for (int pass = 0; pass < 2; ++pass) {
      for (const auto& p : cache.pairs) {
        const double alpha = mt_dot_parallel(*p.w, *w);
        if (alpha != 0.0) {
          mt_axpy_parallel(-alpha, *p.w, *w);
          mt_axpy_parallel(-alpha, *p.u, *u);
        }
      }
    }
    wn = mt_norm_parallel(*w);
    const double un = mt_norm_parallel(*u);
    // Keep condition number bounded <= 1e4 so ||A*x0 - W*y|| <= ~1e-11 * ||g||.
    if (!std::isfinite(wn) || !std::isfinite(un) ||
        wn <= 1.0e-4 * w_orig_norm || wn <= 1.0e-14 || un <= 1.0e-14)
      return false;
    cache.max_cond = std::max(cache.max_cond, w_orig_norm / wn);
  }
  const double inv_wn = 1.0 / wn;
  mt_scale_parallel(inv_wn, *u);
  mt_scale_parallel(inv_wn, *w);
  cache.pairs.push_back(RecycledBasisPair{std::move(u), std::move(w)});
  return true;
}

void mt_copy_parallel(const MultiTensor_<double>& src, MultiTensor_<double>& dst) {
  const int nth = ::bagel::thread_budget::worker_threads();
  const size_t nsec = std::min(src.nref(), dst.nref());
  for (size_t s = 0; s < nsec; ++s) {
    dst.fac(s) = src.fac(s);
    if (!src.at(s) || !dst.at(s)) continue;
    auto& dwin = dst.at(s)->storage_window();
    RMAWindow<double>::visit_local(
        {&src.at(s)->storage_window()}, {&dwin},
        [nth](size_t n, const std::vector<const double*>& in, const std::vector<double*>& out) {
          const double* ps = in[0];
          double* pd = out[0];
#ifdef _OPENMP
          #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(n >= 16384 && nth > 1)
#endif
          for (size_t j = 0; j < n; ++j)
            pd[j] = ps[j];
        });
  }
}

void mt_dots_parallel(const std::vector<std::shared_ptr<MultiTensor_<double>>>& basis,
                      const size_t beg,
                      const size_t count,
                      const MultiTensor_<double>& v,
                      std::vector<double>& dots_out) {
  dots_out.assign(count, 0.0);
  if (count == 0) return;
  const int nth = ::bagel::thread_budget::worker_threads();
  constexpr size_t panel_rows = 4096;
  constexpr size_t max_chunk = 16;
  for (size_t c_off = 0; c_off < count; c_off += max_chunk) {
    const size_t m = std::min<size_t>(max_chunk, count - c_off);
    for (size_t s = 0; s < v.nref(); ++s) {
      const double vf = v.fac(s);
      for (size_t k = 0; k < m; ++k)
        dots_out[c_off + k] += basis[beg + c_off + k]->fac(s) * vf;
      if (!v.at(s)) continue;
      bool all_present = true;
      for (size_t k = 0; k < m; ++k) {
        if (!basis[beg + c_off + k]->at(s)) { all_present = false; break; }
      }
      if (!all_present) continue;
      std::vector<const RMAWindow<double>*> inputs;
      inputs.reserve(m + 1);
      for (size_t k = 0; k < m; ++k)
        inputs.push_back(&basis[beg + c_off + k]->at(s)->storage_window());
      inputs.push_back(&v.at(s)->storage_window());
      RMAWindow<double>::visit_local(
          inputs, {},
          [&](size_t n, const std::vector<const double*>& view, const std::vector<double*>&) {
            if (!n) return;
            const size_t panels = 1 + (n - 1) / panel_rows;
            std::vector<double> partial(panels * m, 0.0);
            const double* vv = view[m];
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(panels >= 4 && nth > 1)
#endif
            for (size_t p = 0; p < panels; ++p) {
              const size_t pbeg = p * panel_rows;
              const size_t len = std::min<size_t>(panel_rows, n - pbeg);
              double* outp = partial.data() + p * m;
              const double* vp = vv + pbeg;
              for (size_t k = 0; k < m; ++k) {
                const double* bp = view[k] + pbeg;
                double d = 0.0;
#ifdef _OPENMP
                #pragma omp simd reduction(+:d)
#endif
                for (size_t j = 0; j < len; ++j)
                  d += bp[j] * vp[j];
                outp[k] = d;
              }
            }
            for (size_t p = 0; p < panels; ++p) {
              const double* outp = partial.data() + p * m;
              for (size_t k = 0; k < m; ++k)
                dots_out[c_off + k] += outp[k];
            }
          });
    }
  }
}

void mt_axpy_combo_parallel(const std::vector<std::shared_ptr<MultiTensor_<double>>>& basis,
                            const std::vector<double>& coeffs,
                            MultiTensor_<double>& dst,
                            const double sign = 1.0) {
  const size_t count = std::min(basis.size(), coeffs.size());
  if (count == 0) return;
  const int nth = ::bagel::thread_budget::worker_threads();
  constexpr size_t panel_rows = 4096;
  constexpr size_t max_chunk = 16;
  for (size_t c_off = 0; c_off < count; c_off += max_chunk) {
    const size_t m = std::min<size_t>(max_chunk, count - c_off);
    bool any_nz = false;
    for (size_t k = 0; k < m; ++k) {
      if (coeffs[c_off + k] != 0.0) { any_nz = true; break; }
    }
    if (!any_nz) continue;
    for (size_t s = 0; s < dst.nref(); ++s) {
      double fsum = 0.0;
      for (size_t k = 0; k < m; ++k)
        fsum += (sign * coeffs[c_off + k]) * basis[c_off + k]->fac(s);
      dst.fac(s) += fsum;
      if (!dst.at(s)) continue;
      bool all_present = true;
      for (size_t k = 0; k < m; ++k) {
        if (!basis[c_off + k]->at(s)) { all_present = false; break; }
      }
      if (!all_present) continue;
      std::vector<const RMAWindow<double>*> inputs;
      inputs.reserve(m);
      for (size_t k = 0; k < m; ++k)
        inputs.push_back(&basis[c_off + k]->at(s)->storage_window());
      std::vector<RMAWindow<double>*> outputs = {&dst.at(s)->storage_window()};
      RMAWindow<double>::visit_local(
          inputs, outputs,
          [&](size_t n, const std::vector<const double*>& view, const std::vector<double*>& write) {
            if (!n) return;
            const size_t panels = 1 + (n - 1) / panel_rows;
            double* dp = write[0];
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(panels >= 4 && nth > 1)
#endif
            for (size_t p = 0; p < panels; ++p) {
              const size_t pbeg = p * panel_rows;
              const size_t len = std::min<size_t>(panel_rows, n - pbeg);
              double* dout = dp + pbeg;
              for (size_t k = 0; k < m; ++k) {
                const double ck = sign * coeffs[c_off + k];
                if (ck == 0.0) continue;
                const double* bk = view[k] + pbeg;
#ifdef _OPENMP
                #pragma omp simd
#endif
                for (size_t j = 0; j < len; ++j)
                  dout[j] += ck * bk[j];
              }
            }
          });
    }
  }
}

double mt_combine_r_from_r0(const MultiTensor_<double>& r0,
                            const std::vector<std::shared_ptr<MultiTensor_<double>>>& sigma,
                            const std::vector<double>& alpha,
                            MultiTensor_<double>& r_out) {
  const size_t count = std::min(sigma.size(), alpha.size());
  if (count == 0) {
    mt_copy_parallel(r0, r_out);
    return mt_norm_parallel(r_out);
  }
  const int nth = ::bagel::thread_budget::worker_threads();
  constexpr size_t panel_rows = 4096;
  constexpr size_t max_chunk = 16;
  double r_norm2 = 0.0;
  for (size_t c_off = 0; c_off < count; c_off += max_chunk) {
    const size_t m = std::min<size_t>(max_chunk, count - c_off);
    const bool is_first = (c_off == 0);
    const bool is_last = (c_off + m == count);
    for (size_t s = 0; s < r_out.nref(); ++s) {
      double fr = is_first ? r0.fac(s) : r_out.fac(s);
      for (size_t k = 0; k < m; ++k)
        fr += alpha[c_off + k] * sigma[c_off + k]->fac(s);
      r_out.fac(s) = fr;
      if (is_last) r_norm2 += fr * fr;
      if (!r_out.at(s) || !r0.at(s)) continue;
      bool all_present = true;
      for (size_t k = 0; k < m; ++k) {
        if (!sigma[c_off + k]->at(s)) { all_present = false; break; }
      }
      if (!all_present) continue;
      std::vector<const RMAWindow<double>*> inputs;
      inputs.reserve(m + (is_first ? 1 : 0));
      for (size_t k = 0; k < m; ++k)
        inputs.push_back(&sigma[c_off + k]->at(s)->storage_window());
      if (is_first)
        inputs.push_back(&r0.at(s)->storage_window());
      std::vector<RMAWindow<double>*> outputs = {&r_out.at(s)->storage_window()};
      RMAWindow<double>::visit_local(
          inputs, outputs,
          [&](size_t n, const std::vector<const double*>& view, const std::vector<double*>& write) {
            if (!n) return;
            const size_t panels = 1 + (n - 1) / panel_rows;
            std::vector<double> partial(is_last ? panels : 0, 0.0);
            double* rp = write[0];
            const double* r0p = is_first ? view[m] : nullptr;
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(panels >= 4 && nth > 1)
#endif
            for (size_t p = 0; p < panels; ++p) {
              const size_t pbeg = p * panel_rows;
              const size_t len = std::min<size_t>(panel_rows, n - pbeg);
              double* ro = rp + pbeg;
              if (is_first) {
                const double* r0b = r0p + pbeg;
                const double a0 = alpha[0];
                const double* s0 = view[0] + pbeg;
#ifdef _OPENMP
                #pragma omp simd
#endif
                for (size_t j = 0; j < len; ++j)
                  ro[j] = r0b[j] + a0 * s0[j];
                for (size_t k = 1; k < m; ++k) {
                  const double ak = alpha[k];
                  if (ak == 0.0) continue;
                  const double* sk = view[k] + pbeg;
#ifdef _OPENMP
                  #pragma omp simd
#endif
                  for (size_t j = 0; j < len; ++j)
                    ro[j] += ak * sk[j];
                }
              } else {
                for (size_t k = 0; k < m; ++k) {
                  const double ak = alpha[c_off + k];
                  if (ak == 0.0) continue;
                  const double* sk = view[k] + pbeg;
#ifdef _OPENMP
                  #pragma omp simd
#endif
                  for (size_t j = 0; j < len; ++j)
                    ro[j] += ak * sk[j];
                }
              }
              if (is_last) {
                double loc = 0.0;
#ifdef _OPENMP
                #pragma omp simd reduction(+:loc)
#endif
                for (size_t j = 0; j < len; ++j)
                  loc += ro[j] * ro[j];
                partial[p] = loc;
              }
            }
            if (is_last) {
              for (size_t p = 0; p < panels; ++p)
                r_norm2 += partial[p];
            }
          });
    }
  }
  return std::sqrt(r_norm2);
}

double mt_max_abs_diff(const MultiTensor_<double>& a,
                       const MultiTensor_<double>& b,
                       double& max_ref_out,
                       const int max_sectors = -1) {
  max_ref_out = 0.0;
  double max_diff = 0.0;
  size_t nsec = std::min(a.nref(), b.nref());
  if (max_sectors >= 0)
    nsec = std::min<size_t>(nsec, static_cast<size_t>(max_sectors));
  for (size_t s = 0; s < nsec; ++s) {
    max_diff = std::max(max_diff, std::abs(a.fac(s) - b.fac(s)));
    max_ref_out = std::max(max_ref_out, std::abs(b.fac(s)));
    const auto ta = a.at(s);
    const auto tb = b.at(s);
    if (static_cast<bool>(ta) != static_cast<bool>(tb))
      throw std::runtime_error("mt_max_abs_diff: sector presence mismatch");
    if (!ta) continue;
    const size_t n = ta->storage_window().localsize();
    if (n != tb->storage_window().localsize())
      throw std::runtime_error("mt_max_abs_diff: sector size mismatch");
    const double* pa = ta->storage_window().local_data();
    const double* pb = tb->storage_window().local_data();
    for (size_t j = 0; j < n; ++j) {
      const double d = std::abs(pa[j] - pb[j]);
      if (d > max_diff) max_diff = d;
      const double rv = std::abs(pb[j]);
      if (rv > max_ref_out) max_ref_out = rv;
    }
  }
  return max_diff;
}

double apply_dview_update_mt(const ::bagel::SMITH::CASPT2::DenominatorView& dview,
                             const int istate,
                             const double shift2,
                             const MultiTensor_<double>& rhs,
                             MultiTensor_<double>& amp) {
  const int nth = ::bagel::thread_budget::worker_threads();
  constexpr size_t panel = 4096;
  double sum2 = 0.0;
  for (size_t s = 0; s < amp.nref(); ++s)
    amp.fac(s) = 0.0;
  for (int iext = Excitations::arbs; iext < Excitations::total; ++iext) {
    const auto rtensor = rhs.at(iext);
    const auto dst = amp.at(iext);
    if (!rtensor || !dst) continue;
    RMAWindow<double>::visit_local(
        {&rtensor->storage_window()}, {&dst->storage_window()},
        [&](size_t n, const std::vector<const double*>& in, const std::vector<double*>& outp) {
          if (!n) return;
          const double* rp = in[0];
          double* op = outp[0];
          const size_t np = 1 + (n - 1) / panel;
          std::vector<double> partial(np, 0.0);
#ifdef _OPENMP
          #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(np >= 2 && nth > 1)
#endif
          for (size_t p = 0; p < np; ++p) {
            const size_t beg = p * panel;
            const size_t len = std::min<size_t>(panel, n - beg);
            double d_panel[panel];
            dview.fill_panel(istate, iext, beg, len, d_panel);
            double loc = 0.0;
#ifdef _OPENMP
            #pragma omp simd reduction(+:loc)
#endif
            for (size_t j = 0; j < len; ++j) {
              const double dv = d_panel[j];
              const double val = rp[beg + j] * (-(1.0 / (dv * dv + shift2)));
              op[beg + j] = val;
              loc += val * val;
            }
            partial[p] = loc;
          }
          for (size_t p = 0; p < np; ++p) sum2 += partial[p];
        });
  }
  return std::sqrt(sum2);
}

struct SchurScopedMklLocalThreads {
#ifdef HAVE_MKL_H
  int prev = 0;
  explicit SchurScopedMklLocalThreads(const int n) noexcept : prev(mkl_set_num_threads_local(n)) {}
  ~SchurScopedMklLocalThreads() noexcept { mkl_set_num_threads_local(prev); }
#else
  explicit SchurScopedMklLocalThreads(const int) noexcept {}
  ~SchurScopedMklLocalThreads() noexcept {}
#endif
  SchurScopedMklLocalThreads(const SchurScopedMklLocalThreads&) = delete;
  SchurScopedMklLocalThreads& operator=(const SchurScopedMklLocalThreads&) = delete;
};

struct SchurDenseMat2 {
  std::vector<double> data;
  size_t d0 = 0, d1 = 0;
  size_t off0 = 0, off1 = 0;
  inline double operator()(size_t i0, size_t i1) const { return data[i0 + d0 * i1]; }
  inline double& operator()(size_t i0, size_t i1) { return data[i0 + d0 * i1]; }
};

inline SchurDenseMat2 unpack_schur_mat2(const Tensor_<double>& t,
                                        const IndexRange& r0,
                                        const IndexRange& r1) {
  SchurDenseMat2 m;
  m.d0 = static_cast<size_t>(r0.size());
  m.d1 = static_cast<size_t>(r1.size());
  m.off0 = r0.front().offset();
  m.off1 = r1.front().offset();
  m.data.assign(m.d0 * m.d1, 0.0);
  std::vector<double> buf;
  for (const auto& i1 : r1) {
    const size_t n1 = i1.size();
    const size_t base1 = i1.offset() - m.off1;
    for (const auto& i0 : r0) {
      const size_t n0 = i0.size();
      const size_t base0 = i0.offset() - m.off0;
      if (buf.size() < n0 * n1) buf.resize(n0 * n1);
      t.storage_window().rma_get(buf.data(), generate_hash_key(i0, i1));
      for (size_t j1 = 0; j1 < n1; ++j1)
        std::copy_n(buf.data() + j1 * n0, n0, m.data.data() + base0 + m.d0 * (base1 + j1));
    }
  }
  return m;
}

inline void extract_schur_submat2(const SchurDenseMat2& m,
                                  const Index& i0,
                                  const Index& i1,
                                  double* dst) {
  const size_t n0 = i0.size(), n1 = i1.size();
  const size_t b0 = i0.offset() - m.off0, b1 = i1.offset() - m.off1;
  for (size_t j1 = 0; j1 < n1; ++j1)
    std::copy_n(m.data.data() + b0 + m.d0 * (b1 + j1), n0, dst + j1 * n0);
}

inline size_t locate_block_off4(const Tensor_<double>& t,
                                const Index& i0, const Index& i1,
                                const Index& i2, const Index& i3) {
  size_t rank = 0, off = 0, bsz = 0;
  std::tie(rank, off, bsz) = t.storage_window().locate(generate_hash_key(i0, i1, i2, i3));
  (void)rank;
  (void)bsz;
  return off;
}

// Exact Schur-complement helper for the closed-virt-closed-virt (aibj) sector.
// Because CASPT2_residualq has no aibj->aibj coupling when f1 is canonical in closed/virt,
// A_DD(c3,a4,c1,a2) = D*(D + e0loc) + shift^2 is strictly diagonal, and applying S_D^{-1}
// (2/12, 1/12) to I180 cancels every exchange term analytically, collapsing u_D = S_D^{-1} w_D
// to the exact symmetric sum u_D(p,q) = H(p,q) + H(q,p)^T with zero operand packing.
class AibjSchurContext {
  struct PairCA {
    Index c;
    Index a;
    size_t nc = 0, na = 0, mp = 0;
    size_t bc = 0, ba = 0;
    std::vector<double> delta;    // eig[a] - eig[c], length mp = nc * na
    std::vector<double> neg_q_f;  // -0.25 * f1(c, a), length mp = nc * na
  };

  IndexRange closed_;
  IndexRange active_;
  IndexRange virt_;
  double e0loc_ = 0.0;
  double shift2_ = 0.0;
  SchurDenseMat2 g38_;
  SchurDenseMat2 m181_;  // (nv, nx): -sum_{x0} Gamma16(x0, x1) * f1(x0, a)
  SchurDenseMat2 m199_;  // (nc, nx): -2 * sum_{x0} Gamma38(x1, x0) * f1(c, x0)
  std::vector<PairCA> ca_pairs_;
  std::vector<std::pair<size_t, size_t>> sym_pairs_;  // (p, q) with p <= q

  void build_m187(const Tensor_<double>& t_red, const double* t_base, SchurDenseMat2& m187) const {
    m187.d0 = static_cast<size_t>(virt_.size());
    m187.d1 = static_cast<size_t>(closed_.size());
    m187.off0 = virt_.front().offset();
    m187.off1 = closed_.front().offset();
    m187.data.assign(m187.d0 * m187.d1, 0.0);

    const int nth = ::bagel::thread_budget::worker_threads();
    const size_t nca = ca_pairs_.size();
    ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth) proc_bind(close) if(nca >= 2 && nth > 1)
#endif
    {
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t idx = 0; idx < nca; ++idx) {
        if (exc.has_exception()) continue;
        exc.run([&]() {
          const Index& c1 = ca_pairs_[idx].c;
          const Index& a4 = ca_pairs_[idx].a;
          const size_t nc1 = c1.size(), na4 = a4.size();
          const size_t bc1 = ca_pairs_[idx].bc, ba4 = ca_pairs_[idx].ba;
          for (const auto& x0 : active_) {
            const size_t nx0 = x0.size();
            const size_t bx0 = x0.offset() - g38_.off1;
            for (const auto& x1 : active_) {
              const size_t nx1 = x1.size();
              const size_t bx1 = x1.offset() - g38_.off0;
              const double* p0 = t_base + locate_block_off4(t_red, x1, a4, c1, x0);
              const double* p1 = t_base + locate_block_off4(t_red, c1, a4, x1, x0);
              for (size_t jx0 = 0; jx0 < nx0; ++jx0) {
                for (size_t jc1 = 0; jc1 < nc1; ++jc1) {
                  for (size_t ja4 = 0; ja4 < na4; ++ja4) {
                    double acc = 0.0;
                    const double* p0_line = p0 + nx1 * (ja4 + na4 * (jc1 + nc1 * jx0));
                    const size_t p1_base = jc1 + nc1 * (ja4 + na4 * nx1 * jx0);
                    const size_t p1_step = nc1 * na4;
                    for (size_t jx1 = 0; jx1 < nx1; ++jx1) {
                      const double g = g38_(bx1 + jx1, bx0 + jx0);
                      acc += g * (p0_line[jx1] - 2.0 * p1[p1_base + jx1 * p1_step]);
                    }
                    m187(ba4 + ja4, bc1 + jc1) += acc;
                  }
                }
              }
            }
          }
        });
      }
    }
    exc.rethrow_if_any();
  }

  void compute_H_block(const PairCA& P,
                       const PairCA& Q,
                       const Tensor_<double>& t_red,
                       const double* t_base,
                       const SchurDenseMat2& m187,
                       double* H_out,
                       std::vector<double>& mblk_buf) const {
    const size_t n3 = P.nc, n4 = P.na, n1 = Q.nc, n2 = Q.na;
    const size_t mp = P.mp;
    // Part A: H_A(c3,a4; c1,a2) = (-0.25 * f1(c3,a4)) * m187(a2,c1)
    for (size_t j2 = 0; j2 < n2; ++j2) {
      for (size_t j1 = 0; j1 < n1; ++j1) {
        const double mv = m187(Q.ba + j2, Q.bc + j1);
        double* dst = H_out + mp * (j1 + n1 * j2);
        const double* fp = P.neg_q_f.data();
#ifdef _OPENMP
        #pragma omp simd
#endif
        for (size_t rp = 0; rp < mp; ++rp)
          dst[rp] = fp[rp] * mv;
      }
    }
    // Part B & C: direct zero-pack contractions over active index x1
    const int mdim_b = static_cast<int>(mp * n1);
    const int ndim_c = static_cast<int>(n4 * Q.mp);
    for (const auto& x1 : active_) {
      const size_t nx = x1.size();
      // Part B: -0.25 * sum_{x1} t2(c3,a4,c1,x1) * m181(a2,x1)
      {
        const size_t msz = n2 * nx;
        if (mblk_buf.size() < msz) mblk_buf.resize(msz);
        extract_schur_submat2(m181_, Q.a, x1, mblk_buf.data());
        const double* tp = t_base + locate_block_off4(t_red, P.c, P.a, Q.c, x1);
        dgemm_("N", "T", mdim_b, static_cast<int>(n2), static_cast<int>(nx),
               -0.25, tp, mdim_b, mblk_buf.data(), static_cast<int>(n2),
               1.0, H_out, mdim_b);
      }
      // Part C: +0.125 * sum_{x1} m199(c3,x1) * t2(x1,a4,c1,a2)
      {
        const size_t msz = n3 * nx;
        if (mblk_buf.size() < msz) mblk_buf.resize(msz);
        extract_schur_submat2(m199_, P.c, x1, mblk_buf.data());
        const double* tp = t_base + locate_block_off4(t_red, x1, P.a, Q.c, Q.a);
        dgemm_("N", "N", static_cast<int>(n3), ndim_c, static_cast<int>(nx),
               0.125, mblk_buf.data(), static_cast<int>(n3), tp, static_cast<int>(nx),
               1.0, H_out, static_cast<int>(n3));
      }
    }
  }

 public:
  void init(const Tensor_<double>& f1,
            const Tensor_<double>& g16_ten,
            const Tensor_<double>& g38_ten,
            const IndexRange& closed,
            const IndexRange& active,
            const IndexRange& virt,
            const double* eig,
            const double e0loc,
            const double shift2) {
    closed_ = closed;
    active_ = active;
    virt_ = virt;
    e0loc_ = e0loc;
    shift2_ = shift2;

    const SchurDenseMat2 f_ca = unpack_schur_mat2(f1, closed_, virt_);
    const SchurDenseMat2 f_xa = unpack_schur_mat2(f1, active_, virt_);
    const SchurDenseMat2 f_cx = unpack_schur_mat2(f1, closed_, active_);
    const SchurDenseMat2 g16 = unpack_schur_mat2(g16_ten, active_, active_);
    g38_ = unpack_schur_mat2(g38_ten, active_, active_);

    const size_t nc = static_cast<size_t>(closed_.size());
    const size_t nx = static_cast<size_t>(active_.size());
    const size_t nv = static_cast<size_t>(virt_.size());

    // m181(a, x1) = -sum_{x0} f1(x0, a) * Gamma16(x0, x1)
    m181_.d0 = nv;
    m181_.d1 = nx;
    m181_.off0 = virt_.front().offset();
    m181_.off1 = active_.front().offset();
    m181_.data.assign(nv * nx, 0.0);
    dgemm_("T", "N", static_cast<int>(nv), static_cast<int>(nx), static_cast<int>(nx),
           -1.0, f_xa.data.data(), static_cast<int>(nx), g16.data.data(), static_cast<int>(nx),
           0.0, m181_.data.data(), static_cast<int>(nv));

    // m199(c, x1) = -2 * sum_{x0} f1(c, x0) * Gamma38(x1, x0)
    m199_.d0 = nc;
    m199_.d1 = nx;
    m199_.off0 = closed_.front().offset();
    m199_.off1 = active_.front().offset();
    m199_.data.assign(nc * nx, 0.0);
    dgemm_("N", "T", static_cast<int>(nc), static_cast<int>(nx), static_cast<int>(nx),
           -2.0, f_cx.data.data(), static_cast<int>(nc), g38_.data.data(), static_cast<int>(nx),
           0.0, m199_.data.data(), static_cast<int>(nc));

    ca_pairs_.clear();
    ca_pairs_.reserve(static_cast<size_t>(closed_.nblock()) * static_cast<size_t>(virt_.nblock()));
    for (const auto& a : virt_) {
      for (const auto& c : closed_) {
        PairCA p;
        p.c = c;
        p.a = a;
        p.nc = c.size();
        p.na = a.size();
        p.mp = p.nc * p.na;
        p.bc = c.offset() - f_ca.off0;
        p.ba = a.offset() - f_ca.off1;
        p.delta.resize(p.mp);
        p.neg_q_f.resize(p.mp);
        for (size_t ja = 0; ja < p.na; ++ja) {
          const double ea = eig[a.offset() + ja];
          for (size_t jc = 0; jc < p.nc; ++jc) {
            const size_t rp = jc + p.nc * ja;
            p.delta[rp] = ea - eig[c.offset() + jc];
            p.neg_q_f[rp] = -0.25 * f_ca(p.bc + jc, p.ba + ja);
          }
        }
        ca_pairs_.push_back(std::move(p));
      }
    }

    const size_t np = ca_pairs_.size();
    sym_pairs_.clear();
    sym_pairs_.reserve(np * (np + 1) / 2);
    for (size_t q = 0; q < np; ++q)
      for (size_t p = 0; p <= q; ++p)
        sym_pairs_.emplace_back(p, q);
  }

  // Write t_D = D * (-A_DD^{-1} * b_D) into t_red(aibj) (and x_D = -A_DD^{-1} * b_D into amp_aibj if non-null).
  void write_xd_from_bd(Tensor_<double>& t_red,
                        const Tensor_<double>& b_d,
                        Tensor_<double>* amp_aibj = nullptr) const {
    const int nth = ::bagel::thread_budget::worker_threads();
    const size_t np = ca_pairs_.size();
    const size_t ntot = np * np;
    const double* b_base = b_d.storage_window().local_data();
    auto run_body = [&](double* t_base, double* a_base) {
      ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
      #pragma omp parallel num_threads(nth) proc_bind(close) if(ntot >= 2 && nth > 1)
#endif
      {
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (size_t idx = 0; idx < ntot; ++idx) {
          if (exc.has_exception()) continue;
          exc.run([&]() {
            const size_t p = idx % np;
            const size_t q = idx / np;
            const PairCA& P = ca_pairs_[p];
            const PairCA& Q = ca_pairs_[q];
            const size_t mp = P.mp, mq = Q.mp;
            const double* bp = b_base + locate_block_off4(b_d, P.c, P.a, Q.c, Q.a);
            double* tp = t_base + locate_block_off4(t_red, P.c, P.a, Q.c, Q.a);
            double* ap = a_base ? (a_base + locate_block_off4(*amp_aibj, P.c, P.a, Q.c, Q.a)) : nullptr;
            const double* dp = P.delta.data();
            const double e0l = e0loc_;
            const double s2 = shift2_;
            for (size_t cq = 0; cq < mq; ++cq) {
              const double dq = Q.delta[cq];
              const double* bcol = bp + mp * cq;
              double* tcol = tp + mp * cq;
              if (ap) {
                double* acol = ap + mp * cq;
#ifdef _OPENMP
                #pragma omp simd
#endif
                for (size_t rp = 0; rp < mp; ++rp) {
                  const double D = dp[rp] + dq;
                  const double x = -bcol[rp] / (D * (D + e0l) + s2);
                  acol[rp] = x;
                  tcol[rp] = D * x;
                }
              } else {
#ifdef _OPENMP
                #pragma omp simd
#endif
                for (size_t rp = 0; rp < mp; ++rp) {
                  const double D = dp[rp] + dq;
                  tcol[rp] = -(D / (D * (D + e0l) + s2)) * bcol[rp];
                }
              }
            }
          });
        }
      }
      exc.rethrow_if_any();
    };
    auto& twin = t_red.storage_window();
    RMAWindow<double>::visit_local(
        {&twin}, {&twin},
        [&](size_t, const std::vector<const double*>&, const std::vector<double*>& tout) {
          if (amp_aibj) {
            auto& awin = amp_aibj->storage_window();
            RMAWindow<double>::visit_local(
                {&awin}, {&awin},
                [&](size_t, const std::vector<const double*>&, const std::vector<double*>& aout) {
                  run_body(tout[0], aout[0]);
                });
          } else {
            run_body(tout[0], nullptr);
          }
        });
  }

  // Fused exact A_DR evaluation + S_D^{-1} + (-A_DD^{-1}) + D-scaling:
  // - Iteration mode (b_d == nullptr, amp_aibj == nullptr): overwrites t_red(aibj) = -(D / A_DD) * u_D(t_R).
  // - Recovery mode (b_d != nullptr, amp_aibj != nullptr): overwrites amp_aibj = -(b_D + u_D(t_R)) / A_DD
  //   and t_red(aibj) = D * amp_aibj.
  void eval_aibj_adr_fused(Tensor_<double>& t_red,
                           const Tensor_<double>* b_d = nullptr,
                           Tensor_<double>* amp_aibj = nullptr) const {
    const bool recovery = (b_d != nullptr && amp_aibj != nullptr);
    const int nth = ::bagel::thread_budget::worker_threads();
    const size_t npairs = sym_pairs_.size();
    const bool run_omp = (npairs >= 2 && nth > 1);
    const double* b_base = recovery ? b_d->storage_window().local_data() : nullptr;

    auto run_body = [&](double* t_base, double* a_base) {
      SchurDenseMat2 m187;
      build_m187(t_red, t_base, m187);

      ::bagel::thread_budget::ParallelExceptionSlot exc;
      const double e0l = e0loc_;
      const double s2 = shift2_;
      constexpr size_t tile = 32;
#ifdef _OPENMP
      #pragma omp parallel num_threads(nth) proc_bind(close) if(run_omp)
#endif
      {
        SchurScopedMklLocalThreads mkl_guard(run_omp ? 1 : nth);
        std::vector<double> hpq_buf, hqp_buf, mblk_buf;
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (size_t idx = 0; idx < npairs; ++idx) {
          if (exc.has_exception()) continue;
          exc.run([&]() {
            const size_t p = sym_pairs_[idx].first;
            const size_t q = sym_pairs_[idx].second;
            const PairCA& P = ca_pairs_[p];
            const PairCA& Q = ca_pairs_[q];
            const size_t mp = P.mp, mq = Q.mp;
            const size_t sz = mp * mq;
            if (hpq_buf.size() < sz) hpq_buf.resize(sz);
            compute_H_block(P, Q, t_red, t_base, m187, hpq_buf.data(), mblk_buf);

            double* t_pq = t_base + locate_block_off4(t_red, P.c, P.a, Q.c, Q.a);
            const double* b_pq = recovery ? (b_base + locate_block_off4(*b_d, P.c, P.a, Q.c, Q.a)) : nullptr;
            double* a_pq = recovery ? (a_base + locate_block_off4(*amp_aibj, P.c, P.a, Q.c, Q.a)) : nullptr;
            const double* dp = P.delta.data();
            const double* dq_arr = Q.delta.data();

            if (p < q) {
              if (hqp_buf.size() < sz) hqp_buf.resize(sz);
              compute_H_block(Q, P, t_red, t_base, m187, hqp_buf.data(), mblk_buf);
              double* t_qp = t_base + locate_block_off4(t_red, Q.c, Q.a, P.c, P.a);
              const double* b_qp = recovery ? (b_base + locate_block_off4(*b_d, Q.c, Q.a, P.c, P.a)) : nullptr;
              double* a_qp = recovery ? (a_base + locate_block_off4(*amp_aibj, Q.c, Q.a, P.c, P.a)) : nullptr;
              const double* hpq = hpq_buf.data();
              const double* hqp = hqp_buf.data();

              for (size_t cq0 = 0; cq0 < mq; cq0 += tile) {
                const size_t cq_end = std::min(mq, cq0 + tile);
                for (size_t rp0 = 0; rp0 < mp; rp0 += tile) {
                  const size_t rp_end = std::min(mp, rp0 + tile);
                  for (size_t cq = cq0; cq < cq_end; ++cq) {
                    const double dq = dq_arr[cq];
                    const double* hpq_col = hpq + mp * cq;
                    double* tpq_col = t_pq + mp * cq;
                    if (!recovery) {
                      for (size_t rp = rp0; rp < rp_end; ++rp) {
                        const double u = hpq_col[rp] + hqp[cq + mq * rp];
                        const double D = dp[rp] + dq;
                        const double tv = -(D / (D * (D + e0l) + s2)) * u;
                        tpq_col[rp] = tv;
                        t_qp[cq + mq * rp] = tv;
                      }
                    } else {
                      const double* bpq_col = b_pq + mp * cq;
                      double* apq_col = a_pq + mp * cq;
                      for (size_t rp = rp0; rp < rp_end; ++rp) {
                        const double u = hpq_col[rp] + hqp[cq + mq * rp];
                        const double D = dp[rp] + dq;
                        const double inv_add = -1.0 / (D * (D + e0l) + s2);
                        const double x_pq = (bpq_col[rp] + u) * inv_add;
                        apq_col[rp] = x_pq;
                        tpq_col[rp] = D * x_pq;
                        const double x_qp = (b_qp[cq + mq * rp] + u) * inv_add;
                        a_qp[cq + mq * rp] = x_qp;
                        t_qp[cq + mq * rp] = D * x_qp;
                      }
                    }
                  }
                }
              }
            } else {
              const double* hpp = hpq_buf.data();
              for (size_t cq0 = 0; cq0 < mp; cq0 += tile) {
                const size_t cq_end = std::min(mp, cq0 + tile);
                for (size_t rp0 = 0; rp0 <= cq0; rp0 += tile) {
                  const size_t rp_end = std::min(mp, rp0 + tile);
                  for (size_t cq = cq0; cq < cq_end; ++cq) {
                    const double dq = dp[cq];
                    const double* h_col = hpp + mp * cq;
                    double* t_col = t_pq + mp * cq;
                    const size_t rp_lim = (rp0 == cq0) ? cq : rp_end;
                    if (!recovery) {
                      for (size_t rp = rp0; rp < rp_lim; ++rp) {
                        const double u = h_col[rp] + hpp[cq + mp * rp];
                        const double D = dp[rp] + dq;
                        const double tv = -(D / (D * (D + e0l) + s2)) * u;
                        t_col[rp] = tv;
                        t_pq[cq + mp * rp] = tv;
                      }
                      if (rp0 == cq0) {
                        const double u = 2.0 * h_col[cq];
                        const double D = dq + dq;
                        t_col[cq] = -(D / (D * (D + e0l) + s2)) * u;
                      }
                    } else {
                      const double* b_col = b_pq + mp * cq;
                      double* a_col = a_pq + mp * cq;
                      for (size_t rp = rp0; rp < rp_lim; ++rp) {
                        const double u = h_col[rp] + hpp[cq + mp * rp];
                        const double D = dp[rp] + dq;
                        const double inv_add = -1.0 / (D * (D + e0l) + s2);
                        const double x_pq = (b_col[rp] + u) * inv_add;
                        a_col[rp] = x_pq;
                        t_col[rp] = D * x_pq;
                        const double x_qp = (b_pq[cq + mp * rp] + u) * inv_add;
                        a_pq[cq + mp * rp] = x_qp;
                        t_pq[cq + mp * rp] = D * x_qp;
                      }
                      if (rp0 == cq0) {
                        const double u = 2.0 * h_col[cq];
                        const double D = dq + dq;
                        const double x_cc = -(b_col[cq] + u) / (D * (D + e0l) + s2);
                        a_col[cq] = x_cc;
                        t_col[cq] = D * x_cc;
                      }
                    }
                  }
                }
              }
            }
          });
        }
      }
      exc.rethrow_if_any();
    };

    auto& twin = t_red.storage_window();
    RMAWindow<double>::visit_local(
        {&twin}, {&twin},
        [&](size_t, const std::vector<const double*>&, const std::vector<double*>& tout) {
          if (recovery) {
            auto& awin = amp_aibj->storage_window();
            RMAWindow<double>::visit_local(
                {&awin}, {&awin},
                [&](size_t, const std::vector<const double*>&, const std::vector<double*>& aout) {
                  run_body(tout[0], aout[0]);
                });
          } else {
            run_body(tout[0], nullptr);
          }
        });
  }

  // Exact operator audit for aibj_schur == "check": compares u_D = H_pq + H_qp^T directly against
  // S_D^{-1} w_ref = (2/12)*w_ref(c3,a4,c1,a2) + (1/12)*w_ref(c3,a2,c1,a4) produced by full make_residualq.
  void check_adr_against_w_ref(const Tensor_<double>& t_red, const Tensor_<double>& w_ref) const {
    const int nth = ::bagel::thread_budget::worker_threads();
    const size_t npairs = sym_pairs_.size();
    const bool run_omp = (npairs >= 2 && nth > 1);
    std::vector<double> max_err_v(npairs, 0.0);
    std::vector<double> max_ref_v(npairs, 0.0);

    const double* t_base = t_red.storage_window().local_data();
    const double* w_base = w_ref.storage_window().local_data();
    SchurDenseMat2 m187;
    build_m187(t_red, t_base, m187);

    ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth) proc_bind(close) if(run_omp)
#endif
    {
      SchurScopedMklLocalThreads mkl_guard(run_omp ? 1 : nth);
      std::vector<double> hpq_buf, hqp_buf, mblk_buf;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t idx = 0; idx < npairs; ++idx) {
        if (exc.has_exception()) continue;
        exc.run([&]() {
          const size_t p = sym_pairs_[idx].first;
          const size_t q = sym_pairs_[idx].second;
          const PairCA& P = ca_pairs_[p];
          const PairCA& Q = ca_pairs_[q];
          const size_t mp = P.mp, mq = Q.mp;
          const size_t sz = mp * mq;
          if (hpq_buf.size() < sz) hpq_buf.resize(sz);
          compute_H_block(P, Q, t_red, t_base, m187, hpq_buf.data(), mblk_buf);
          if (p < q) {
            if (hqp_buf.size() < sz) hqp_buf.resize(sz);
            compute_H_block(Q, P, t_red, t_base, m187, hqp_buf.data(), mblk_buf);
          }

          const double* w0 = w_base + locate_block_off4(w_ref, P.c, P.a, Q.c, Q.a);
          const double* w1 = w_base + locate_block_off4(w_ref, P.c, Q.a, Q.c, P.a);
          const double* w0_qp = (p < q) ? (w_base + locate_block_off4(w_ref, Q.c, Q.a, P.c, P.a)) : nullptr;
          const double* w1_qp = (p < q) ? (w_base + locate_block_off4(w_ref, Q.c, P.a, P.c, Q.a)) : nullptr;
          double loc_err = 0.0, loc_ref = 0.0;
          constexpr double c0 = 2.0 / 12.0;
          constexpr double c1 = 1.0 / 12.0;
          for (size_t j2 = 0; j2 < Q.na; ++j2) {
            for (size_t j1 = 0; j1 < Q.nc; ++j1) {
              const size_t cq = j1 + Q.nc * j2;
              for (size_t j4 = 0; j4 < P.na; ++j4) {
                for (size_t j3 = 0; j3 < P.nc; ++j3) {
                  const size_t rp = j3 + P.nc * j4;
                  const double u_got = hpq_buf[rp + mp * cq]
                      + (p < q ? hqp_buf[cq + mq * rp] : hpq_buf[cq + mp * rp]);
                  const size_t o0 = j3 + P.nc * (j4 + P.na * (j1 + Q.nc * j2));
                  const size_t o1 = j3 + P.nc * (j2 + Q.na * (j1 + Q.nc * j4));
                  const double u_ref = c0 * w0[o0] + c1 * w1[o1];
                  loc_ref = std::max(loc_ref, std::abs(u_ref));
                  loc_err = std::max(loc_err, std::abs(u_got - u_ref));
                  if (p < q) {
                    const size_t o0q = j1 + Q.nc * (j2 + Q.na * (j3 + P.nc * j4));
                    const size_t o1q = j1 + Q.nc * (j4 + P.na * (j3 + P.nc * j2));
                    const double u_ref_q = c0 * w0_qp[o0q] + c1 * w1_qp[o1q];
                    loc_ref = std::max(loc_ref, std::abs(u_ref_q));
                    loc_err = std::max(loc_err, std::abs(u_got - u_ref_q));
                  }
                }
              }
            }
          }
          max_err_v[idx] = loc_err;
          max_ref_v[idx] = loc_ref;
        });
      }
    }
    exc.rethrow_if_any();

    double max_err = 0.0, max_ref = 0.0;
    for (size_t idx = 0; idx < npairs; ++idx) {
      max_err = std::max(max_err, max_err_v[idx]);
      max_ref = std::max(max_ref, max_ref_v[idx]);
    }
    const double tol = 1.0e-11 * std::max(1.0, max_ref);
    if (!std::isfinite(max_err) || max_err > tol) {
      std::ostringstream oss;
      oss << "aibj_schur check failed (A_DR operator mismatch): max_err=" << max_err
          << " max_ref=" << max_ref << " tol=" << tol;
      throw std::runtime_error(oss.str());
    }
  }
};

struct PendingLambdaDiag {
  const Orthogonal_Basis* owner = nullptr;
  int nstates = 0;
  std::vector<std::shared_ptr<MultiTensor_<double>>> diag;
  std::vector<double> weights;
  bool active = false;
};

std::mutex& pending_lambda_diag_mutex() {
  static std::mutex m;
  return m;
}

PendingLambdaDiag& pending_lambda_diag() {
  static PendingLambdaDiag p;
  return p;
}

void clear_pending_lambda_diag() {
  std::lock_guard<std::mutex> lock(pending_lambda_diag_mutex());
  pending_lambda_diag() = PendingLambdaDiag{};
}

struct ScopedPendingLambdaDiag {
  ~ScopedPendingLambdaDiag() { clear_pending_lambda_diag(); }
};
}

namespace bagel {
namespace SMITH {
namespace CASPT2 {
struct LambdaBatchCache {
  struct Entry {
    std::shared_ptr<Orthogonal_Basis> l_orthogonal;
    int remaining_uses = 0;
    bool check_mode = false;
  };
  std::mutex mtx;
  std::map<std::pair<int, int>, Entry> entries;
};
}  // namespace CASPT2
}  // namespace SMITH
}  // namespace bagel

CASPT2::CASPT2::CASPT2(shared_ptr<const SMITH_Info<double>> ref) : SpinFreeMethod(ref) {
  eig_ = f1_->diag();
  nstates_ = info_->nact() ? ref->ciwfn()->nstates() : 1;

  const bool defer_t2all = solver_mem_opt_enabled() && mpi__->size() == 1 && info_->sssr()
                        && info_->orthogonal_basis();
  const bool defer_rall = defer_t2all && projected_residual_enabled(*info_);
  // MS-CASPT2: t2 and s as MultiTensor (t2all, sall)
  for (int i = 0; i != nstates_; ++i) {
    auto tmp = make_shared<MultiTensor>(nstates_);
    auto tmp2 = make_shared<MultiTensor>(nstates_);
    for (int j = 0; j != nstates_; ++j)
      if (!info_->sssr() || i == j) {
        if (!defer_t2all)
          (*tmp)[j] = init_amplitude();
        (*tmp2)[j] = init_residual();
      }
    t2all_.push_back(tmp);
    sall_.push_back(tmp2);
    rall_.push_back(defer_rall ? make_shared<MultiTensor>(nstates_) : tmp2->clone());
  }
  energy_.resize(nstates_);
  pt2energy_.resize(nstates_);
}


CASPT2::CASPT2::CASPT2(const CASPT2& cas) : SpinFreeMethod(cas) {
  const double tp0 = caspt2_iter_profile_enabled() ? steady_now_sec() : 0.0;
  info_    = cas.info_;
  virt_    = cas.virt_;
  active_  = cas.active_;
  closed_  = cas.closed_;
  rvirt_   = cas.rvirt_;
  ractive_ = cas.ractive_;
  rclosed_ = cas.rclosed_;
  nstates_ = cas.nstates_;
  heff_    = cas.heff_;
  fockact_ = cas.fockact_;
  e0all_   = cas.e0all_;
  xmsmat_  = cas.xmsmat_;
  energy_  = cas.energy_;
  pt2energy_ = cas.pt2energy_;
  t1_self_norm_ = cas.t1_self_norm_;

  // sall is changed in gradient and nacme codes while the others are not
  t2all_ = cas.t2all_;
  t_orthogonal_ = cas.t_orthogonal_;
  lambda_batch_cache_ = cas.lambda_batch_cache_;
  rall_  = cas.rall_;
  const bool skip_sall_copy = solver_mem_opt_enabled() && mpi__->size() == 1
      && cas.t_orthogonal_ && mixed_lambda_source(*cas.info_, cas.nstates_)
      && projected_residual_enabled(*cas.info_)
      && static_cast<int>(lookup_projected_diag(cas.t_orthogonal_.get()).size()) == cas.nstates_;
  for (int i = 0; i != nstates_; ++i) {
    if (skip_sall_copy)
      sall_.push_back(make_shared<MultiTensor>(nstates_));
    else
      sall_.push_back(cas.sall_[i]->copy());
  }
  h1_ = cas.h1_;
  f1_ = cas.f1_;
  v2_ = cas.v2_;

  rdm0all_ = cas.rdm0all_;
  rdm1all_ = cas.rdm1all_;
  rdm2all_ = cas.rdm2all_;
  rdm3all_ = cas.rdm3all_;
  rdm4fall_ = cas.rdm4fall_;
  rdm4all_ = cas.rdm4all_;
  if (caspt2_iter_profile_enabled()) {
    std::clog << std::fixed << std::setprecision(3)
              << "CASPT2_PHASE_PROFILE tag=property_copy dt=" << (steady_now_sec() - tp0)
              << " skip_sall_copy=" << (skip_sall_copy ? 1 : 0) << std::endl;
  }
}


CASPT2::CASPT2::CASPT2(const CASPT2& parent, StateWorkerTag) : SpinFreeMethod(parent) {
  nstates_ = parent.nstates_;
  heff_ = parent.heff_;
  t_orthogonal_ = parent.t_orthogonal_;
  l_orthogonal_ = parent.l_orthogonal_;
  lambda_batch_cache_.reset();
  energy_.clear();
  rdm0_.reset();
  rdm1_.reset();
  rdm2_.reset();
  rdm3_.reset();
  rdm4_.reset();
  rdm4f_.reset();
  sigma_.reset();
  t2.reset();
  r.reset();
  s.reset();
  n.reset();
  e0_ = 0.0;
}


void CASPT2::CASPT2::solve() {
  if (info_->orthogonal_basis() && (info_->nact() == 0 || !info_->ciwfn() || !denom_))
    throw runtime_error("Orthogonal basis / imaginary shift CASPT2 is not supported when nact == 0 "
                        "(missing active-space CI wavefunction or denominator). "
                        "Use orthogonal_basis = false (redundant basis) for zero-active-space references.");
  if (info_->orthogonal_basis())
    cout << "    * CASPT2 iteration is performed using orthogonal basis" << endl << endl;
  else {
    cout << "    * CASPT2 iteration is performed using redundant basis" << endl << endl;
  }
  Timer timer;
  if (!info_->orthogonal_basis())
    print_iteration();

  const bool iprof = caspt2_iter_profile_enabled();
  const double ts0 = iprof ? steady_now_sec() : 0.0;
  // <proj_jst|H|0_K> set to sall in ms-caspt2
  const auto& solve_opt_cfg = ::bagel::smith_opt::active_config();
  const bool shared_local_src =
      ::bagel::smith_opt::tensor_window_is_local(h1_) &&
      ::bagel::smith_opt::tensor_window_is_local(f1_) &&
      ::bagel::smith_opt::tensor_window_is_local(v2_) &&
      ::bagel::smith_opt::tensor_map_windows_are_local(rdm0all_) &&
      ::bagel::smith_opt::tensor_map_windows_are_local(rdm1all_) &&
      ::bagel::smith_opt::tensor_map_windows_are_local(rdm2all_) &&
      ::bagel::smith_opt::tensor_map_windows_are_local(rdm3all_) &&
      ::bagel::smith_opt::multitensor_vec_windows_are_local(sall_);
  const bool can_solve_state_par =
      info_->sssr() &&
      ::bagel::smith_opt::can_parallel_smith_states(solve_opt_cfg, shared_local_src, nstates_);
  const auto make_fast_sourceq = [](CASPT2& obj, const bool reset, const bool diagonal) -> shared_ptr<Queue> {
    if (::bagel::SMITH::auto_rt::auto_codegen_v2_enabled() && mpi__->size() == 1 &&
        obj.s && obj.h1_ && obj.v2_ && obj.s->storage_window().is_local_storage()) {
      static const bool ann = [] {
        std::cout << "AUTO_CODEGEN_V2 active: CASPT2_sourceq (zero-temp fused)" << std::endl;
        return true;
      }();
      (void)ann;
      array<shared_ptr<const IndexRange>, 3> pindex = {{obj.rclosed_, obj.ractive_, obj.rvirt_}};
      auto resolve_gamma = [&obj](int gid) -> std::shared_ptr<Tensor> {
        std::shared_ptr<Tensor> raw;
        switch (gid) {
          case 6:   raw = obj.Gamma6_();   break;
          case 7:   raw = obj.Gamma7_();   break;
          case 16:  raw = obj.Gamma16_();  break;
          case 29:  raw = obj.Gamma29_();  break;
          case 32:  raw = obj.Gamma32_();  break;
          case 35:  raw = obj.Gamma35_();  break;
          case 38:  raw = obj.Gamma38_();  break;
          case 57:  raw = obj.Gamma57_();  break;
          case 59:  raw = obj.Gamma59_();  break;
          case 60:  raw = obj.Gamma60_();  break;
          case 92:  raw = obj.Gamma92_();  break;
          case 105: raw = obj.Gamma105_(); break;
          default:  return nullptr;
        }
        return ::bagel::SMITH::auto_rt::materialize_future(raw);
      };
      std::map<std::string, std::shared_ptr<Tensor>> tmap{{"s", obj.s}, {"h1", obj.h1_}, {"v2", obj.v2_}};
      return ::bagel::SMITH::v2_gen::build_auto_v2_caspt2_sourceq_general<std::shared_ptr<Queue>>(
          reset, diagonal, obj.e0_, pindex, tmap, resolve_gamma, nullptr, false);
    }
    return obj.make_sourceq(reset, diagonal);
  };

  const size_t red_bytes_est = (!sall_.empty() && sall_[0]->at(0)) ? sall_[0]->at(0)->size_alloc() * sizeof(double) : 0;
  const bool v2_sourceq_zero_temp =
      ::bagel::SMITH::auto_rt::auto_codegen_v2_enabled() && mpi__->size() == 1 && shared_local_src;
  const size_t src_worker_bytes = v2_sourceq_zero_temp
      ? (64ull * 1024 * 1024)
      : std::max<size_t>(32ull * 1024 * 1024, 2 * red_bytes_est);
  const size_t solve_budget_bytes = ::bagel::smith_opt::state_memory_budget_bytes(
      solve_opt_cfg, ::bagel::smith_opt::StateMemoryPhase::Source, src_worker_bytes);
  const auto src_sched = can_solve_state_par
      ? ::bagel::thread_budget::choose_state_schedule(
            nstates_, ::bagel::thread_budget::total_threads(),
            src_worker_bytes, solve_budget_bytes,
            solve_opt_cfg.state_teams, solve_opt_cfg.state_inner_threads)
      : ::bagel::thread_budget::StateSchedule{1, ::bagel::thread_budget::total_threads()};
  if (src_sched.outer_teams > 1) {
    ::bagel::thread_budget::ParallelExceptionSlot exc;
    ::bagel::thread_budget::ScopedNestedBudget nested(src_sched.outer_teams, src_sched.inner_threads);
#ifdef _OPENMP
    #pragma omp parallel num_threads(src_sched.outer_teams) proc_bind(spread)
#endif
    {
      ::bagel::thread_budget::ScopedWorkerBudget wb(src_sched.inner_threads);
      std::unique_ptr<CASPT2> worker;
      exc.run([&]() { worker.reset(new CASPT2(*this, StateWorkerTag{})); });
#ifdef _OPENMP
      #pragma omp barrier
      #pragma omp for schedule(dynamic, 1)
#endif
      for (int istate = 0; istate < nstates_; ++istate) {
        if (exc.has_exception() || !worker) continue;
        exc.run([&]() {
          t2all_[istate]->fac(istate) = 0.0;
          sall_[istate]->fac(istate) = 0.0;
          worker->set_rdm(istate, istate);
          worker->s = sall_[istate]->at(istate);
          shared_ptr<Queue> sourceq = make_fast_sourceq(*worker, false, true);
          while (!sourceq->done())
            sourceq->next_compute();
          worker->s.reset();
        });
      }
    }
    exc.rethrow_if_any();
  } else {
    for (int istate = 0; istate != nstates_; ++istate) { //K states
      t2all_[istate]->fac(istate) = 0.0;
      sall_[istate]->fac(istate)  = 0.0;

      for (int jst=0; jst != nstates_; ++jst) { // <jst|
        if (info_->sssr() && jst != istate)
          continue;
        set_rdm(jst, istate);
        s = sall_[istate]->at(jst);
        shared_ptr<Queue> sourceq = make_fast_sourceq(*this, false, jst == istate);
        while(!sourceq->done())
          sourceq->next_compute();
      }
    }
  }
  if (solver_mem_opt_enabled())
    s.reset();
  const double ts1 = iprof ? steady_now_sec() : 0.0;

  // solve linear equation for t amplitudes
  if (info_->orthogonal_basis()) {
    if (solver_mem_opt_enabled()) {
      auto t_in = std::move(t2all_);
      tie(t_orthogonal_, t2all_) = solve_linear_orthogonal(sall_, std::move(t_in));
    } else {
      tie(t_orthogonal_, t2all_) = solve_linear_orthogonal(sall_, t2all_);
    }
  } else {
    t2all_ = solve_linear(sall_, t2all_);
  }

  timer.tick_print("CASPT2 energy evaluation");
  cout << endl;
  const double tn0 = iprof ? steady_now_sec() : 0.0;

  // The Hylleraas energy returned by the linear solver contains the real
  // level-shift contribution
  //
  //   E_shift = 2 <s|t> + <t|(H0 - E0 + shift S)|t>.
  //
  // The unshifted energy is therefore E_shift - shift <t|S|t>.  The norm
  // <t|S|t> is needed for the reference weight below in any case, so using it
  // here avoids rebuilding the full residual DAG once more for every state.
  // An imaginary shift does not have this simple linear form and retains the
  // explicit unshifted residual evaluation.
  t1_self_norm_.assign(nstates_, 0.0);
  const std::string& ortho_norm_mode = ::bagel::smith_opt::active_config().orthogonal_norm;
  const bool can_ortho_norm =
      (ortho_norm_mode != "off") && info_->sssr() && info_->orthogonal_basis() && t_orthogonal_ && mpi__->size() == 1;
  for (int istate = 0; istate != nstates_; ++istate) {
    double norm = 0.0;
    if (can_ortho_norm) {
      norm = t_orthogonal_->metric_dot(*t_orthogonal_, istate, 2);
      if (ortho_norm_mode == "check") {
        n = init_residual();
        set_rdm(istate, istate);
        t2 = t2all_[istate]->at(istate);
        shared_ptr<Queue> normq = make_normq(true, true);
        while (!normq->done())
          normq->next_compute();
        const double ref_norm = dot_product_transpose(n, t2all_[istate]->at(istate));
        const double diff = std::abs(norm - ref_norm);
        cout << "ORTHO_NORM_CHECK stage=energy state=" << istate
             << " fast=" << setprecision(12) << norm
             << " ref=" << ref_norm << " diff=" << scientific << setprecision(3) << diff << defaultfloat << endl;
        if (!(std::isfinite(norm) && std::isfinite(ref_norm) && diff <= 1.0e-10 * std::max(1.0, std::abs(ref_norm))))
          throw std::runtime_error("ORTHO_NORM_CHECK failed in energy stage");
      }
    } else {
      n = init_residual();
      for (int jst = 0; jst != nstates_; ++jst) { // bra
        for (int ist = 0; ist != nstates_; ++ist) { // ket
          if (info_->sssr() && (jst != istate || ist != istate))
            continue;
          set_rdm(jst, ist);
          t2 = t2all_[istate]->at(ist);
          shared_ptr<Queue> normq = make_normq(true, jst == ist);
          while (!normq->done())
            normq->next_compute();
          norm += dot_product_transpose(n, t2all_[istate]->at(jst));
        }
      }
    }
    t1_self_norm_[istate] = norm;

    const double shifted_energy = energy_[istate] + (*eref_)(istate,istate);
    if (info_->shift_imag() && info_->shift() != 0.0) {
      if (projected_residual_enabled(*info_) && t_orthogonal_ && is_state_converged(t_orthogonal_.get(), istate)) {
        const double shift2 = info_->shift() * info_->shift();
        const bool use_fast_pow1 = (ortho_norm_mode != "off") && info_->sssr() && mpi__->size() == 1;
        double cx = 0.0;
        if (use_fast_pow1) {
          cx = t_orthogonal_->metric_dot(*t_orthogonal_, istate, 1);
          if (ortho_norm_mode == "check") {
            const double ref_cx = detail::real(
                t_orthogonal_->get_contravariant(istate, true)->dot_product(*t_orthogonal_->data(istate)));
            const double diff_cx = std::abs(cx - ref_cx);
            cout << "ORTHO_NORM_CHECK stage=energy_pow1 state=" << istate
                 << " fast=" << setprecision(12) << cx
                 << " ref=" << ref_cx << " diff=" << scientific << setprecision(3) << diff_cx << defaultfloat << endl;
            if (!(std::isfinite(cx) && std::isfinite(ref_cx) && diff_cx <= 1.0e-10 * std::max(1.0, std::abs(ref_cx))))
              throw std::runtime_error("ORTHO_NORM_CHECK (denom_power=1) failed in energy stage");
          }
        } else {
          cx = detail::real(t_orthogonal_->get_contravariant(istate, true)->dot_product(*t_orthogonal_->data(istate)));
        }
        pt2energy_[istate] = shifted_energy - shift2 * cx;
        if (istate + 1 == nstates_)
          cout << "PROJECTED_RESIDUAL_REUSE states=" << nstates_
               << " skipped_unshifted_actions=" << nstates_ << endl;
      } else {
        if (!rall_[istate])
          rall_[istate] = make_shared<MultiTensor>(nstates_);
        for (int jst = 0; jst != nstates_; ++jst) {
          for (int ist = 0; ist != nstates_; ++ist) {
            if (info_->sssr() && (jst != istate || ist != istate)) continue;
            if (!rall_[istate]->at(jst)) rall_[istate]->at(jst) = init_residual();
          }
        }
        rall_[istate]->zero();
        for (int jst = 0; jst != nstates_; ++jst) { // bra
          for (int ist = 0; ist != nstates_; ++ist) { // ket
            if (info_->sssr() && (jst != istate || ist != istate))
              continue;
            set_rdm(jst, ist);
            t2 = t2all_[istate]->at(ist);
            r = rall_[istate]->at(jst);

            e0_ = e0all_[istate];
            shared_ptr<Queue> queue = make_residualq(false, jst == ist);
            while (!queue->done())
              queue->next_compute();
            diagonal(r, t2, jst == ist);
          }
        }
        pt2energy_[istate] = (*eref_)(istate,istate)
                            + 2.0 * detail::real(dot_product_transpose(sall_[istate], t2all_[istate]))
                            + detail::real(dot_product_transpose(rall_[istate], t2all_[istate]));
      }
    } else {
      pt2energy_[istate] = shifted_energy - info_->shift() * norm;
    }
    cout << "    * CASPT2 energy : state " << setw(2) << istate << fixed << setw(20) << setprecision(10) << pt2energy_[istate] << endl;
    if (info_->shift() != 0.0)
      cout << "        w/o shift correction  " << fixed << setw(20) << setprecision(10) << shifted_energy << endl;
    cout << "        reference weight      " << fixed << setw(20) << setprecision(10) << 1.0/(1.0+norm) << endl;
    cout << endl;
  }
  if (solver_mem_opt_enabled()) {
    n.reset();
    t2.reset();
    r.reset();
    // Once all SS-SR states converged with cached projected_diag, diagonal sall_[i]->at(i)
    // is never read again (Heff only checks off-diagonal ist != jst, property copy skips sall_,
    // and solve_gradient rebuilds compact lambda sources directly). Release early to preserve RAM residency.
    if (mpi__->size() == 1 && info_->sssr() && info_->orthogonal_basis() &&
        mixed_lambda_source(*info_, nstates_) && projected_residual_enabled(*info_) &&
        t_orthogonal_ &&
        static_cast<int>(lookup_projected_diag(t_orthogonal_.get()).size()) == nstates_) {
      for (int ist = 0; ist != nstates_; ++ist) {
        if (sall_[ist]) sall_[ist]->at(ist).reset();
      }
      if (solve_opt_cfg.memory_residency != "off" && red_bytes_est >= 64ull * 1024 * 1024) {
        const auto post_plan = ::bagel::thread_budget::query_residency_plan(
            solve_opt_cfg.rma_scratch_enabled ? solve_opt_cfg.rma_scratch_dir : std::string(),
            ::bagel::smith_opt::residency_limit_bytes(solve_opt_cfg), /*force_refresh=*/true);
        if (post_plan.tight)
          ::bagel::rma_scratch::trim_idle(0);
      }
    }
  }
  const double tn1 = iprof ? steady_now_sec() : 0.0;
  double t_heff_src = 0.0, t_heff_dot = 0.0;

  // TODO Implement off-diagonal shift correction for nonrelativistic energy + nuclear gradients
  if (info_->shift() && info_->do_ms() && !info_->shift_diag())
    cout << "    Applying levelshift correction to diagonal elements of the Hamiltonian only.  (Off-diagonals have not been implemented for non-relativistic CASPT2.)" << endl << endl;

  // MS-CASPT2
  if (info_->do_ms() && nstates_ > 1) {
    heff_ = make_shared<Matrix>(nstates_, nstates_);

    const bool shared_local_heff =
        shared_local_src &&
        ::bagel::smith_opt::multitensor_vec_windows_are_local(t2all_);
    const int n_heff_pairs = nstates_ * (nstates_ - 1);
    bool sssr_heff_diag_t2_ok = info_->sssr();
    if (sssr_heff_diag_t2_ok) {
      for (int jst = 0; jst != nstates_ && sssr_heff_diag_t2_ok; ++jst) {
        if (!t2all_[jst] || !t2all_[jst]->at(jst)) sssr_heff_diag_t2_ok = false;
        for (int k = 0; k != nstates_ && sssr_heff_diag_t2_ok; ++k) {
          if (k != jst && t2all_[jst]->at(k)) sssr_heff_diag_t2_ok = false;
        }
      }
    }
    bool fused_heff_done = false;
    bool fused_heff_check_pending = false;
    shared_ptr<Matrix> heff_fused_audit;
#ifdef BAGEL_HAVE_FAST_DENSITY_DECI
    if (solve_opt_cfg.heff_deci3_fusion && sssr_heff_diag_t2_ok &&
        mpi__->size() == 1 && shared_local_heff && info_->nact() > 0) {
      bool no_offdiag_sall = true;
      for (int ist = 0; ist != nstates_ && no_offdiag_sall; ++ist)
        for (int jst = 0; jst != nstates_ && no_offdiag_sall; ++jst)
          if (ist != jst && sall_[ist] && sall_[ist]->at(jst)) no_offdiag_sall = false;
      if (no_offdiag_sall) {
        for (int ist = 0; ist != nstates_; ++ist)
          (*heff_)(ist, ist) = pt2energy_[ist];
        const double thf0 = iprof ? steady_now_sec() : 0.0;
        const bool ok = ::bagel::SMITH::MSCASPT2::fast_dd::compute_heff_offdiag_via_deci3(
            info_, v2_, h1_, f1_, t2all_,
            rdm0all_, rdm1all_, rdm2all_, rdm3all_,
            closed_, active_, virt_, *eref_, pt2energy_, *heff_,
            /*populate_deci_cache=*/info_->grad());
        if (ok) {
          if (iprof) t_heff_src += steady_now_sec() - thf0;
          if (solve_opt_cfg.heff_deci3_check) {
            heff_fused_audit = heff_->copy();
            heff_->zero();
            fused_heff_check_pending = true;
          } else {
            fused_heff_done = true;
          }
        }
      }
    }
#endif
    bool sssr_heff_fast =
        !fused_heff_done && sssr_heff_diag_t2_ok &&
        ::bagel::smith_opt::can_parallel_smith_states(solve_opt_cfg, shared_local_heff, n_heff_pairs);
    const bool fast_heff_offdiag =
        !fused_heff_done && info_->sssr() && mpi__->size() == 1 && shared_local_heff &&
        ::bagel::SMITH::auto_rt::auto_codegen_v2_enabled();
    const size_t heff_wbytes = fast_heff_offdiag
        ? std::max<size_t>(32ull * 1024 * 1024, red_bytes_est / 2)
        : std::max<size_t>(32ull * 1024 * 1024, 2 * red_bytes_est);
    const size_t heff_budget_bytes = ::bagel::smith_opt::state_memory_budget_bytes(
        solve_opt_cfg, ::bagel::smith_opt::StateMemoryPhase::Heff, heff_wbytes);
    const auto heff_sched = sssr_heff_fast
        ? ::bagel::thread_budget::choose_state_schedule(
              n_heff_pairs, ::bagel::thread_budget::total_threads(),
              heff_wbytes, heff_budget_bytes,
              solve_opt_cfg.state_teams, solve_opt_cfg.state_inner_threads)
        : ::bagel::thread_budget::StateSchedule{1, ::bagel::thread_budget::total_threads()};
    if (fused_heff_done) {
      // Off-diagonal Heff and DeciTCache populated by compute_heff_offdiag_via_deci3.
    } else if (sssr_heff_fast && heff_sched.outer_teams > 1) {
      for (int ist = 0; ist != nstates_; ++ist)
        (*heff_)(ist, ist) = pt2energy_[ist];
      vector<pair<int, int>> pairs;
      pairs.reserve(static_cast<size_t>(n_heff_pairs));
      for (int ist = 0; ist != nstates_; ++ist)
        for (int jst = 0; jst != nstates_; ++jst)
          if (ist != jst) pairs.emplace_back(ist, jst);
      const double th0 = iprof ? steady_now_sec() : 0.0;
      ::bagel::thread_budget::ParallelExceptionSlot exc;
      ::bagel::thread_budget::ScopedNestedBudget nested(heff_sched.outer_teams, heff_sched.inner_threads);
#ifdef _OPENMP
      #pragma omp parallel num_threads(heff_sched.outer_teams) proc_bind(spread)
#endif
      {
        ::bagel::thread_budget::ScopedWorkerBudget wb(heff_sched.inner_threads);
        std::unique_ptr<CASPT2> worker;
        exc.run([&]() { worker.reset(new CASPT2(*this, StateWorkerTag{})); });
        shared_ptr<Tensor> sbuf;
        bool sbuf_is_fresh = false;
#ifdef _OPENMP
        #pragma omp barrier
        #pragma omp for schedule(dynamic, 1)
#endif
        for (size_t idx = 0; idx < pairs.size(); ++idx) {
          if (exc.has_exception() || !worker) continue;
          exc.run([&]() {
            const int ist = pairs[idx].first;
            const int jst = pairs[idx].second;
            shared_ptr<Tensor> st = sall_[ist]->at(jst);
            const bool offdiag_only = !static_cast<bool>(st);
            if (!st) {
              if (!sbuf) {
                if (fast_heff_offdiag)
                  sbuf = make_residual_no_aibj(*worker->v2_, worker->closed_, worker->active_, worker->virt_);
                if (!sbuf) sbuf = worker->init_residual();
                sbuf_is_fresh = true;
              }
              worker->set_rdm(jst, ist);
              worker->s = sbuf;
              shared_ptr<Queue> sourceq = make_fast_sourceq(*worker, /*reset=*/!sbuf_is_fresh, /*diagonal=*/false);
              sbuf_is_fresh = false;
              while (!sourceq->done())
                sourceq->next_compute();
              worker->s.reset();
              st = sbuf;
            }
            const auto& t2j = t2all_[jst]->at(jst);
            const double dval = (mpi__->size() == 1 &&
                                 st->storage_window().is_local_storage() &&
                                 t2j->storage_window().is_local_storage())
                ? fast_dot_product_transpose(*st, *t2j, worker->closed_, worker->active_, worker->virt_, /*include_aibj=*/!offdiag_only)
                : worker->dot_product_transpose(st, t2j);
            (*heff_)(jst, ist) = dval + (*eref_)(jst, ist);
          });
        }
      }
      exc.rethrow_if_any();
      if (iprof) t_heff_src += steady_now_sec() - th0;
    } else {
      shared_ptr<Tensor> sbuf_ser;
      bool sbuf_ser_fresh = false;
      for (int ist = 0; ist != nstates_; ++ist) {
        if (fast_heff_offdiag) {
          (*heff_)(ist, ist) = pt2energy_[ist];
          for (int jst = 0; jst != nstates_; ++jst) {
            if (jst == ist) continue;
            const double th0 = iprof ? steady_now_sec() : 0.0;
            shared_ptr<Tensor> st = sall_[ist]->at(jst);
            const bool offdiag_only = !static_cast<bool>(st);
            if (!st) {
              if (!sbuf_ser) {
                sbuf_ser = make_residual_no_aibj(*v2_, closed_, active_, virt_);
                if (!sbuf_ser) sbuf_ser = init_residual();
                sbuf_ser_fresh = true;
              }
              set_rdm(jst, ist);
              s = sbuf_ser;
              shared_ptr<Queue> sourceq = make_fast_sourceq(*this, /*reset=*/!sbuf_ser_fresh, /*diagonal=*/false);
              sbuf_ser_fresh = false;
              while (!sourceq->done())
                sourceq->next_compute();
              s.reset();
              st = sbuf_ser;
            }
            const double th1 = iprof ? steady_now_sec() : 0.0;
            const auto& t2j = t2all_[jst]->at(jst);
            const double dval = (st->storage_window().is_local_storage() &&
                                 t2j->storage_window().is_local_storage())
                ? fast_dot_product_transpose(*st, *t2j, closed_, active_, virt_, /*include_aibj=*/!offdiag_only)
                : dot_product_transpose(st, t2j);
            (*heff_)(jst, ist) = dval + (*eref_)(jst, ist);
            if (iprof) {
              const double th2 = steady_now_sec();
              t_heff_src += th1 - th0;
              t_heff_dot += th2 - th1;
            }
          }
          continue;
        }
        auto sist = make_shared<MultiTensor>(nstates_);
        const double th0 = iprof ? steady_now_sec() : 0.0;
        for (int jst = 0; jst != nstates_; ++jst) {
          if (sall_[ist]->at(jst)) {
            sist->at(jst) = sall_[ist]->at(jst);
          } else {
            set_rdm(jst, ist);
            s = init_residual();
            shared_ptr<Queue> sourceq = make_fast_sourceq(*this, false, jst == ist);
            while(!sourceq->done())
              sourceq->next_compute();
            sist->at(jst) = s;
          }
        }
        const double th1 = iprof ? steady_now_sec() : 0.0;

        for (int jst = 0; jst != nstates_; ++jst) {
          if (ist == jst) {
            // set diagonal elements
            (*heff_)(ist, ist) = pt2energy_[ist];
          } else {
            // set off-diag elements
            // 1/2 [ <1g | H | Oe> + <0g |H | 1e > ]
            (*heff_)(jst, ist) = dot_product_transpose(sist, t2all_[jst]) + (*eref_)(jst, ist);
          }
        }
        if (iprof) {
          const double th2 = steady_now_sec();
          t_heff_src += th1 - th0;
          t_heff_dot += th2 - th1;
        }
      }
    }
    if (fused_heff_check_pending && heff_fused_audit) {
      double max_diff = 0.0;
      double max_ref = 0.0;
      for (int i = 0; i < nstates_; ++i) {
        for (int j = 0; j < nstates_; ++j) {
          const double rv = (*heff_)(i, j);
          const double fv = (*heff_fused_audit)(i, j);
          max_ref = std::max(max_ref, std::abs(rv));
          max_diff = std::max(max_diff, std::abs(fv - rv));
        }
      }
      const double tol = 1.0e-11 * std::max(1.0, max_ref);
      cout << "HEFF_DECI3_CHECK max_diff=" << scientific << setprecision(3) << max_diff
           << " tol=" << tol << defaultfloat << endl;
      if (!std::isfinite(max_diff) || max_diff > tol) {
        std::ostringstream oss;
        oss << "HEFF_DECI3_CHECK failed: max_diff=" << max_diff << " tol=" << tol;
        throw std::runtime_error(oss.str());
      }
      heff_ = heff_fused_audit;
    }
    if (solver_mem_opt_enabled())
      s.reset();
    heff_->symmetrize();

    // print out the effective Hamiltonian
    cout << endl;
    cout << "    * MS-CASPT2 Heff";
    for (int ist = 0; ist != nstates_; ++ist) {
      cout << endl << "      ";
      for (int jst = 0; jst != nstates_; ++jst)
        cout << setw(20) << setprecision(10) << (*heff_)(ist, jst);
    }
    cout << endl << endl;

    VectorB eig(nstates_);
    heff_->diagonalize(eig);
    copy_n(eig.data(), nstates_, pt2energy_.data());

    // print out the eigen vector
    cout << endl;
    cout << "    * MS-CASPT2 rotation matrix";
    for (int ist = 0; ist != nstates_; ++ist) {
      cout << endl << "      ";
      for (int jst = 0; jst != nstates_; ++jst)
        cout << setw(20) << setprecision(10) << (*heff_)(ist, jst);
    }
    cout << endl << endl;

    if (xmsmat_) {
      cout << endl;
      cout << "    * XMS-CASPT2 rotation matrix";
      for (int ist = 0; ist != nstates_; ++ist) {
        cout << endl << "      ";
        for (int jst = 0; jst != nstates_; ++jst)
          cout << setw(20) << setprecision(10) << msrot()->element(ist, jst);
      }
      cout << endl << endl;
    }

    // energy printout
    for (int istate = 0; istate != nstates_; ++istate)
      cout << "    * MS-CASPT2 energy : state " << setw(2) << istate << fixed << setw(20) << setprecision(10) << pt2energy_[istate] << endl;
    cout << endl << endl;
  } else {
    heff_ = make_shared<Matrix>(1,1);
    heff_->element(0,0) = 1.0;
  }
  if (auto* namd_ctx = ::bagel::namd::active_context()) {
    ::bagel::namd::record_pt2_energy_from_smith(
        *namd_ctx, info_->geom(), coeff_, xmsmat_, heff_, info_->ciwfn(),
        t2all_, closed_, active_, virt_, info_->ncore(), pt2energy_);
  }
  if (iprof) {
    std::clog << std::fixed << std::setprecision(3)
              << "CASPT2_PHASE_PROFILE tag=energy_outer sourceq=" << (ts1 - ts0)
              << " normq=" << (tn1 - tn0)
              << " heff_offdiag_sourceq=" << t_heff_src
              << " heff_dot_transpose=" << t_heff_dot << std::endl;
    for (int istate = 0; istate != nstates_; ++istate) {
      std::clog << "CASPT2_ENERGY_FULLPREC state=" << istate
                << " E=" << std::setprecision(17) << pt2energy_[istate] << std::endl;
    }
  }
  energy_ = pt2energy_;

  if (!info_->save_ref_file().empty()) {
    // If XMS is enabled, at this stage the CI vectors in info->ciwfn()
    // are the rotated reference functions
    //  |N~> = ∑_{M} |M> U_{M,N}
    // The XMS-CASPT2 wavefunctions are obtained by transforming the rotated
    // reference functions with the normalized eigenvectors T of the effective
    // Hamiltonian Heff,
    // Eqn.(11) in Shiozaki et al. J. Chem. Phys. 135, 081106 (2011):
    //  |Ψ_N> = ∑_{M} |M~> T_{M,N}
    // After diagonalization, heff_ contains the eigenvectors T of Heff.

    // Compute |Ψ_N> from |M~> and eigenvectors of Heff.
    auto mscaspt2_ciwfn = this->rotate_ciwfn(info_->ciwfn(), *heff_);
    cout << endl;
    if (xmsmat_) {
      cout << "X";
    }
    cout << "MS-CASPT2 CI vectors" << endl;
    mscaspt2_ciwfn->civectors()->print();

    auto mscaspt2_ref = make_shared<Reference>(info_->geom(), make_shared<Coeff>(*info_->coeff()), info_->nclosed(), info_->nact(),
					      info_->nvirt() + info_->nfrozenvirt(),
					      energy_, info_->ref()->rdm1(), info_->ref()->rdm2(),
					      info_->ref()->rdm1_av(), info_->ref()->rdm2_av(), mscaspt2_ciwfn);
    // Save the (X)MS-CASPT2 CI vectors to file.
    cout << endl << "The ";
    if (xmsmat_) {
      cout << "X";
    }
    cout << "MS-CASPT2 references are saved to "
	 << info_->save_ref_file() << ".archive" << endl;
    OArchive archive(info_->save_ref_file());
    archive << mscaspt2_ref;
  }

  // Replace the reference energies with the XMS-CASPT2 energies
  auto new_ref = make_shared<Reference>(info_->geom(), make_shared<Coeff>(*info_->coeff()), info_->nclosed(), info_->nact(),
                                        info_->nvirt() + info_->nfrozenvirt(),
                                        energy_, info_->ref()->rdm1(), info_->ref()->rdm2(),
                                        info_->ref()->rdm1_av(), info_->ref()->rdm2_av(), info_->ref()->ciwfn());

  info_ = make_shared<SMITH_Info<double>>(new_ref, info_);
}


// function to solve linear equation
vector<shared_ptr<MultiTensor_<double>>> CASPT2::CASPT2::solve_linear(vector<shared_ptr<MultiTensor_<double>>> s, vector<shared_ptr<MultiTensor_<double>>> t) {
  Timer mtimer;
  // ms-caspt2: R_K = <proj_jst| H0 - E0_K |1_ist> + <proj_jst| H |0_K> is set to rall
  // loop over state of interest
  bool converged = true;
  const bool iter_profile = caspt2_iter_profile_enabled();
  double pt_zero_norm = 0, pt_to_red = 0, pt_make_q = 0, pt_exec_q = 0, pt_diag = 0,
         pt_to_orth = 0, pt_shift = 0, pt_solver = 0, pt_update = 0;
  size_t pt_iters = 0;
  auto now_sec = []() -> double {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
  };

  for (int i = 0; i != nstates_; ++i) {  // K states
    bool conv = false;
    double error = 0.0;
    e0_ = e0all_[i] - info_->shift();
    energy_[i] = 0.0;
    // set guess vector
    t[i]->zero();
    if (s[i]->rms() < 1.0e-15) {
      print_iteration(0, 0.0, 0.0, mtimer.tick());
      if (i+1 != nstates_) cout << endl;
      continue;
    } else {
      update_amplitude(t[i], s[i]);
    }

    auto solver = make_shared<CASPT2LinearRM>(info_->davidson_subspace(), s[i]);
    // The rotated reference and its RDMs are fixed throughout this SS-SR solve.
    ResidualGammaCache gamma_cache(info_->sssr());
    for (int iter = 0; iter != info_->maxiter(); ++iter) {
      rall_[i]->zero();

      const double norm = t[i]->norm();
      t[i]->scale(1.0/norm);

      // compute residuals named r for each K
      for (int jst = 0; jst != nstates_; ++jst) { // jst bra vector
        for (int ist = 0; ist != nstates_; ++ist) { // ist ket vector
          if (info_->sssr() && (jst != i || ist != i))
            continue;
          // first term <proj_jst| H0 - E0_K |1_ist>
          set_rdm(jst, ist);
          gamma_cache.set_state_pair(jst, ist);
          t2 = t[i]->at(ist);
          r = rall_[i]->at(jst);

          // compute residuals named r for each K
          e0_ = e0all_[i] - info_->shift();
          shared_ptr<Queue> queue = make_residualq(false, jst == ist, &gamma_cache);
          while (!queue->done())
            queue->next_compute();

          diagonal(r, t2, jst == ist);
        }
      }

      // solve using subspace updates
      rall_[i] = solver->compute_residual(t[i], rall_[i]);
      t[i] = solver->civec();

      // energy is now the Hylleraas energy
      energy_[i] = detail::real(dot_product_transpose(s[i], t[i]));
      energy_[i] += detail::real(dot_product_transpose(rall_[i], t[i]));

      // compute rms for state i
      error = rall_[i]->norm() / pow(rall_[i]->size(), 0.25);
      print_iteration(iter, energy_[i], error, mtimer.tick());
      conv = error < info_->thresh();

      if (!conv && iter + 1 < info_->maxiter()) {
        t[i]->zero();
        update_amplitude(t[i], rall_[i]);
      }
      if (conv) break;
    }
    if (i+1 != nstates_) cout << endl;
    converged &= conv;
  }
  print_iteration(!converged);
  return t;
}


tuple<shared_ptr<Orthogonal_Basis>,vector<shared_ptr<MultiTensor_<double>>>>
CASPT2::CASPT2::solve_linear_orthogonal(vector<shared_ptr<MultiTensor_<double>>> s, vector<shared_ptr<MultiTensor_<double>>> t) {
  if (info_->nact() == 0 || !info_->ciwfn() || !denom_)
    throw runtime_error("Orthogonal basis / imaginary shift CASPT2 is not supported when nact == 0 "
                        "(missing active-space CI wavefunction or denominator). "
                        "Use orthogonal_basis = false (redundant basis) for zero-active-space references.");
  Timer mtimer;
  // ms-caspt2: R_K = <proj_jst| H0 - E0_K |1_ist> + <proj_jst| H |0_K> is set to rall
  // loop over state of interest
  bool converged = true;
  cout << endl << "      -------------------------------------------  CASPT2 iteration  ---------------------------------------------------" << endl;
  cout << "       #      aibj      arbs      arbi      airj      risj      airs      arst      rist         Etot      error   time" << endl;
  cout << "      ------------------------------------------------------------------------------------------------------------------" << endl << endl;

  const bool iprof = caspt2_iter_profile_enabled();
  const bool mem_opt = solver_mem_opt_enabled() && info_->sssr() && mpi__->size() == 1;
  const double to0 = iprof ? steady_now_sec() : 0.0;
  using Denominators = Orthogonal_Basis::SolverDenominators;
  const bool share_denom = ::bagel::smith_opt::active_config().share_solver_denom &&
                           info_->sssr() && mpi__->size() == 1;
  const auto denominators = (mem_opt && share_denom) ? Denominators::share_read_only_deferred
                          : (share_denom ? Denominators::share_read_only : Denominators::deep_copy);
  shared_ptr<Orthogonal_Basis> source;
  if (mem_opt && t_orthogonal_ && share_denom) {
    source = make_shared<Orthogonal_Basis>(*t_orthogonal_, /*clone=*/true, /*residual=*/true, Denominators::share_read_only_deferred);
  } else {
    source = make_shared<Orthogonal_Basis>(info_, closed_, active_, virt_, eig_, e0all_, fockact_, denom_, /*residual=*/true);
  }
  auto amplitude = std::shared_ptr<Orthogonal_Basis>(
      new Orthogonal_Basis(*source, /*clone=*/true, /*residual=*/false, denominators),
      [](Orthogonal_Basis* p) { erase_projected_diag(p); delete p; });
  auto residual = make_shared<Orthogonal_Basis>(*source, /*clone=*/true, /*residual=*/true, denominators);
  const double to1 = iprof ? steady_now_sec() : 0.0;
  if (!source->has_materialized_denom()) {
    auto dv = source->denom_view();
    size_t elements = 0;
    for (int i = 0; i != nstates_; ++i)
      elements += dv->total_elements(i);
    cout << "ORTHO_DENOM_LAZY states=" << nstates_
         << " avoided_denom_bytes=" << elements * sizeof(double) << endl;
  } else if (share_denom) {
    size_t elements = 0;
    for (int i = 0; i != nstates_; ++i)
      elements += source->denom(i)->size() - source->denom(i)->nref();
    cout << "ORTHO_DENOM_SHARED states=" << nstates_
         << " avoided_window_bytes=" << 2 * elements * sizeof(double) << endl;
  }

  // Each property copy shares the parent's energy residuals. Keep the A0*T from
  // the unshifted Hylleraas evaluation available to every subsequent property,
  // including a gradient requested after a derivative coupling.
  const bool save_projected_diag = !t_orthogonal_ && projected_residual_enabled(*info_);
  std::vector<std::shared_ptr<MultiTensor_<double>>> saved_diag(save_projected_diag ? nstates_ : 0);
  std::vector<uint8_t> state_conv(nstates_, 0);
  PendingLambdaDiag lambda_diag;
  if (t_orthogonal_) {
    std::lock_guard<std::mutex> lock(pending_lambda_diag_mutex());
    auto& p = pending_lambda_diag();
    if (p.active && p.owner == t_orthogonal_.get() && p.nstates == nstates_ &&
        p.diag.size() == static_cast<size_t>(nstates_)) {
      lambda_diag = std::move(p);
    }
    p = PendingLambdaDiag{};
  }
  const bool retain_energy_action = t_orthogonal_ && mixed_lambda_source(*info_, nstates_) && !lambda_diag.active;
  const bool consume_s = mem_opt && static_cast<bool>(t_orthogonal_);
  const bool use_shared_work = mem_opt && !retain_energy_action;
  const bool phase2_eligible =
      info_->sssr() && info_->shift_imag() && info_->shift() != 0.0 && mpi__->size() == 1;
  const bool use_ws = auto_rt::pt2_buffer_reuse_enabled() && phase2_eligible;
  const bool iter_profile = iprof;

  const auto& opt_cfg = ::bagel::smith_opt::active_config();
  const OperatorFingerprint op_fp{nstates_, info_->sssr(), info_->shift_imag(), info_->shift(), e0all_};
  bool ortho_denom_local = true;
  if (source->has_materialized_denom()) {
    for (int i = 0; i < nstates_ && ortho_denom_local; ++i)
      if (!::bagel::smith_opt::multitensor_windows_are_local(source->denom(i)))
        ortho_denom_local = false;
  }
  const bool shared_local_pt2 =
      ortho_denom_local &&
      ::bagel::smith_opt::tensor_window_is_local(h1_) &&
      ::bagel::smith_opt::tensor_window_is_local(f1_) &&
      ::bagel::smith_opt::tensor_window_is_local(v2_) &&
      ::bagel::smith_opt::tensor_map_windows_are_local(rdm0all_) &&
      ::bagel::smith_opt::tensor_map_windows_are_local(rdm1all_) &&
      ::bagel::smith_opt::tensor_map_windows_are_local(rdm2all_) &&
      ::bagel::smith_opt::tensor_map_windows_are_local(rdm3all_) &&
      ::bagel::smith_opt::tensor_map_windows_are_local(rdm4all_) &&
      ::bagel::smith_opt::tensor_map_windows_are_local(rdm4fall_) &&
      ::bagel::smith_opt::multitensor_vec_windows_are_local(s) &&
      ::bagel::smith_opt::multitensor_vec_windows_are_local(t) &&
      ::bagel::smith_opt::multitensor_vec_windows_are_local(rall_);
  const bool can_state_par =
      info_->sssr() &&
      ::bagel::smith_opt::can_parallel_smith_states(opt_cfg, shared_local_pt2, nstates_);
  const bool use_dview_all =
      (auto_rt::pt2_denom_mode() >= 2) && info_->sssr() && info_->shift_imag() && info_->shift() != 0.0;
  auto dv_all = use_dview_all ? source->denom_view() : nullptr;
  size_t ortho_elems = 0;
  size_t aibj_elems = 0;
  if (dv_all) {
    ortho_elems = dv_all->total_elements(0);
    const auto& asec = dv_all->sector(0, bagel::SMITH::CASPT2::DenominatorView::SEC_AIBJ);
    if (!asec.empty_dummy) aibj_elems = asec.total_size;
  } else if (source->has_materialized_denom() && source->denom(0)) {
    ortho_elems = source->denom(0)->size();
  }
  size_t red_elems = 0;
  for (int k = 0; k < nstates_ && red_elems == 0; ++k) {
    if (k < static_cast<int>(t.size()) && t[k] && t[k]->at(k)) red_elems = t[k]->at(k)->size_alloc();
    else if (k < static_cast<int>(s.size()) && s[k] && s[k]->at(k)) red_elems = s[k]->at(k)->size_alloc();
    else if (k < static_cast<int>(t2all_.size()) && t2all_[k] && t2all_[k]->at(k)) red_elems = t2all_[k]->at(k)->size_alloc();
  }
  if (ortho_elems == 0) ortho_elems = red_elems;

  const bool fuse_red_all = auto_rt::pt2_fuse_red_enabled() && phase2_eligible;
  const bool fuse_orth_all = auto_rt::pt2_fuse_orth_enabled() && phase2_eligible;
  const bool fuse_upd_all = auto_rt::pt2_fuse_update_enabled() && phase2_eligible;
  const bool fused_rm_all = fused_linear_rm_enabled() && mpi__->size() == 1;
  const bool check_aibj_schur = (opt_cfg.aibj_schur == "check");
  auto diag_fock_schur = (opt_cfg.aibj_schur != "off" && phase2_eligible &&
                          closed_.size() > 0 && active_.size() > 0 && virt_.size() > 0)
      ? dagopt::inspect_diag_fock(f1_, closed_, virt_)
      : nullptr;
  // Universal FLOP/bandwidth-based auto gate for exact aibj Schur elimination:
  // paired_r_caca (aibj) has low AI (~0.5 F/B, DRAM-BW bound) and dominates memory traffic &
  // Krylov storage even at ~15-20% of the ortho vector (e.g., Oxazole 20.1% -> 23.1% of exec_q,
  // Stilbene SA5 40.4%, Stilbene TZ 78.5%, TPE 70-85%).
  const double aibj_pct = (ortho_elems > 0)
      ? (100.0 * static_cast<double>(aibj_elems) / static_cast<double>(ortho_elems))
      : 0.0;
  const size_t aibj_bytes = aibj_elems * sizeof(double);
  const bool aibj_schur_size_ok = (opt_cfg.aibj_schur == "auto")
      ? (aibj_elems >= opt_cfg.aibj_schur_min_elems && ortho_elems > 0 &&
         (aibj_pct >= opt_cfg.aibj_schur_min_pct ||
          (aibj_bytes >= 32ull * 1024 * 1024 && aibj_pct >= 10.0)))
      : (aibj_elems > 0);
  const bool use_aibj_schur =
      opt_cfg.aibj_schur != "off" && phase2_eligible && !opt_cfg.smith_iter_energy &&
      info_->maxiter() > 0 && fuse_red_all && fuse_orth_all && fuse_upd_all &&
      fused_rm_all && opt_cfg.subspace_batch && use_dview_all && static_cast<bool>(dv_all) &&
      closed_.size() > 0 && active_.size() > 0 && virt_.size() > 0 &&
      static_cast<bool>(diag_fock_schur) && diag_fock_schur->is_diagonal && aibj_schur_size_ok;

  const bool check_orth_residual = (opt_cfg.orth_residual == "check");
  const bool orth_res_global_ok =
      opt_cfg.orth_residual != "off" && phase2_eligible && static_cast<bool>(dv_all) &&
      opt_cfg.local_rma && shared_local_pt2 && !retain_energy_action &&
      info_->maxiter() > 0 &&
      closed_.size() > 0 && active_.size() > 0 && virt_.size() > 0 &&
      static_cast<size_t>(active_.size()) <= 16;

  const size_t eff_ortho_elems =
      (use_aibj_schur && ortho_elems > aibj_elems) ? (ortho_elems - aibj_elems) : ortho_elems;
  const size_t eff_ortho_bytes = eff_ortho_elems * sizeof(double);
  const size_t red_bytes = red_elems * sizeof(double);
  const bool est_compact_work =
      use_aibj_schur && !check_aibj_schur &&
      ::bagel::SMITH::auto_rt::auto_codegen_v2_enabled() && mpi__->size() == 1;
  const size_t a1_ws_bytes = orth_res_global_ok
      ? bagel::SMITH::CASPT2::OrthogonalResidualContext::estimate_workspace_bytes(
            static_cast<size_t>(closed_.size()),
            static_cast<size_t>(active_.size()),
            static_cast<size_t>(virt_.size()))
      : 0;
  const bool est_pure_a1 = orth_res_global_ok && !check_orth_residual && !check_aibj_schur;
  const size_t work_red_bytes = est_pure_a1
      ? 0
      : ((est_compact_work && red_bytes > aibj_bytes) ? (red_bytes - aibj_bytes) : red_bytes);
  const size_t iter_red_bytes = est_pure_a1 ? std::max<size_t>(red_bytes, a1_ws_bytes) : red_bytes;
  // During Schur iteration, b_d is moved out of source (1x aibj); amp_aibj is allocated only after LinearRM finishes.
  const size_t schur_extra_bytes = use_aibj_schur ? aibj_bytes : 0;

  // Process-wide hard memory-residency planner: keep single-worker Krylov subspace RAM-resident
  // (avoiding SATA /tmp paging on 700+ AO systems) by reclaiming idle pools and, only if still
  // exceeding RAM headroom, clamping LinearRM restart dimension cleanly (>= 4, exact convergence).
  int eff_subspace = std::max<int>(info_->davidson_subspace(), 1);
  const std::string res_scratch_dir =
      (opt_cfg.rma_scratch_enabled) ? opt_cfg.rma_scratch_dir : std::string();
  ::bagel::thread_budget::ResidencyPlan res_plan;
  if (opt_cfg.memory_residency != "off" && mem_opt && eff_ortho_bytes > 0) {
    res_plan = ::bagel::thread_budget::query_residency_plan(
        res_scratch_dir, ::bagel::smith_opt::residency_limit_bytes(opt_cfg),
        /*force_refresh=*/(eff_ortho_bytes >= 64ull * 1024 * 1024));
    if (res_plan.hard_limit_bytes > 0) {
      const size_t single_base_bytes =
          (use_aibj_schur ? 4 : 3) * eff_ortho_bytes + schur_extra_bytes + iter_red_bytes + work_red_bytes;
      const size_t single_full_bytes =
          single_base_bytes + 2 * static_cast<size_t>(eff_subspace) * eff_ortho_bytes;
      if (single_full_bytes > res_plan.headroom_bytes) {
        ::bagel::rma_scratch::trim_idle(0);
        res_plan = ::bagel::thread_budget::query_residency_plan(
            res_scratch_dir, ::bagel::smith_opt::residency_limit_bytes(opt_cfg),
            /*force_refresh=*/true);
      }
      if (single_full_bytes > res_plan.headroom_bytes && eff_subspace > 4) {
        const size_t avail_for_sub = (res_plan.headroom_bytes > single_base_bytes)
            ? (res_plan.headroom_bytes - single_base_bytes) : 0;
        const size_t fit_sub = avail_for_sub / (2 * eff_ortho_bytes);
        const int min_sub = std::min<int>(4, info_->davidson_subspace());
        const int clamped = static_cast<int>(std::max<size_t>(
            static_cast<size_t>(min_sub),
            std::min<size_t>(static_cast<size_t>(eff_subspace), fit_sub)));
        if (clamped < eff_subspace) {
          cout << "    * RESIDENCY_PLANNER: clamped PT2 LinearRM subspace " << eff_subspace
               << " -> " << clamped << " (headroom=" << (res_plan.headroom_bytes >> 20)
               << " MiB, vec=" << (eff_ortho_bytes >> 20) << " MiB)" << endl;
          eff_subspace = clamped;
        }
      }
    }
  }

  const size_t sub_mult = static_cast<size_t>(eff_subspace);
  const size_t worker_bytes =
      (use_aibj_schur ? (4 + 2 * sub_mult) : (3 + 2 * sub_mult)) * eff_ortho_bytes
      + schur_extra_bytes
      + iter_red_bytes + work_red_bytes;
  const size_t state_budget_bytes = ::bagel::smith_opt::state_memory_budget_bytes(
      opt_cfg, ::bagel::smith_opt::StateMemoryPhase::PT2Solver, worker_bytes);
  const auto pt2_sched = can_state_par
      ? ::bagel::thread_budget::choose_state_schedule(
            nstates_, ::bagel::thread_budget::total_threads(),
            worker_bytes, state_budget_bytes,
            opt_cfg.state_teams, opt_cfg.state_inner_threads)
      : ::bagel::thread_budget::StateSchedule{1, ::bagel::thread_budget::total_threads()};

  int effective_max_recycle = 0;
  if (opt_cfg.lambda_recycle && opt_cfg.lambda_recycle_max_vecs > 0 && phase2_eligible &&
      fuse_upd_all && fused_rm_all && opt_cfg.subspace_batch && eff_ortho_elems > 0) {
    const size_t pair_bytes = 2 * eff_ortho_bytes;
    size_t recycle_cap_bytes = 0;
    if (opt_cfg.lambda_recycle_mb_set) {
      recycle_cap_bytes = ::bagel::smith_opt::mib_to_bytes_clamped(opt_cfg.lambda_recycle_mb);
    } else if (opt_cfg.state_memory_mb_set) {
      recycle_cap_bytes = ::bagel::smith_opt::mib_to_bytes_clamped(opt_cfg.state_memory_mb) / 4;
    } else {
      const size_t active_workers_bytes =
          static_cast<size_t>(std::max<int>(pt2_sched.outer_teams, 1)) * worker_bytes;
      size_t extra_avail = 0;
      if (opt_cfg.memory_residency != "off" && res_plan.hard_limit_bytes > 0) {
        extra_avail = (res_plan.headroom_bytes > active_workers_bytes)
            ? (res_plan.headroom_bytes - active_workers_bytes) : 0;
      } else {
        const std::string scratch_dir =
            (opt_cfg.local_rma && opt_cfg.rma_scratch_enabled) ? opt_cfg.rma_scratch_dir : std::string();
        extra_avail = ::bagel::thread_budget::available_extra_worker_bytes(
            active_workers_bytes, 2ull * 1024 * 1024 * 1024, scratch_dir);
      }
      recycle_cap_bytes = std::min<size_t>(extra_avail / 4, 8ull * 1024 * 1024 * 1024);
    }
    const size_t denom_bytes = static_cast<size_t>(std::max<int>(nstates_, 1)) * pair_bytes;
    const size_t per_state_max = denom_bytes ? (recycle_cap_bytes / denom_bytes) : 0;
    effective_max_recycle = static_cast<int>(std::min<size_t>(
        static_cast<size_t>(opt_cfg.lambda_recycle_max_vecs), per_state_max));
  }
  const bool capture_energy_krylov = !t_orthogonal_ && info_->grad() && effective_max_recycle > 0;
  std::vector<StateKrylovCache> saved_krylov(capture_energy_krylov ? nstates_ : 0);

  if (use_aibj_schur) {
    const double pct = ortho_elems ? (100.0 * static_cast<double>(aibj_elems) / static_cast<double>(ortho_elems)) : 0.0;
    const auto saved_flags = cout.flags();
    const auto saved_prec = cout.precision();
    cout << "    * CASPT2 aibj Schur elimination active (mode=" << opt_cfg.aibj_schur
         << ", aibj=" << fixed << setprecision(1) << pct << "% of ortho vector)" << endl;
    cout.flags(saved_flags);
    cout.precision(saved_prec);
  }
  if (orth_res_global_ok) {
    cout << "    * CASPT2 A1 pure-orthogonal inter-sector residual active (mode="
         << opt_cfg.orth_residual << ", verify=" << (opt_cfg.orth_residual_verify ? "on" : "off")
         << ")" << endl;
  }
  if (pt2_sched.outer_teams > 1) {
    if (!use_dview_all) {
      source->ensure_denom_materialized();
      amplitude->ensure_denom_materialized();
      residual->ensure_denom_materialized();
    }
    if (opt_cfg.state_check) {
      if ((f1_ && !f1_->storage_window().is_local_storage()) ||
          (v2_ && !v2_->storage_window().is_local_storage()))
        throw std::runtime_error("state_check failed: f1_/v2_ not local_rma before PT2 state-parallel");
      if (!s.empty() && s[0] && s[0]->at(0) && !s[0]->at(0)->storage_window().is_local_storage())
        throw std::runtime_error("state_check failed: s[0] not local_rma before PT2 state-parallel");
    }
    cout << "    * CASPT2 state-parallel: " << pt2_sched.outer_teams
         << " teams x " << pt2_sched.inner_threads << " inner threads (" << nstates_ << " states)" << endl;
  }

  struct StateProfile {
    double pt_zero_norm = 0, pt_to_red = 0, pt_make_q = 0, pt_exec_q = 0, pt_diag = 0,
           pt_to_orth = 0, pt_shift = 0, pt_solver = 0, pt_update = 0,
           pt_init_src_orth = 0, pt_init_upd = 0;
    double pt_sol_proj = 0, pt_sol_small = 0, pt_sol_comb = 0, pt_sol_alloc = 0;
    double pt_upd_only = 0, pt_print_conv = 0, pt_final_red = 0, pt_save_diag = 0;
    size_t pt_iters = 0;
    size_t pt_recycle_seeded = 0, pt_recycle_zero_iter = 0;
    void add_from(const StateProfile& o) {
      pt_zero_norm += o.pt_zero_norm; pt_to_red += o.pt_to_red;
      pt_make_q += o.pt_make_q; pt_exec_q += o.pt_exec_q; pt_diag += o.pt_diag;
      pt_to_orth += o.pt_to_orth; pt_shift += o.pt_shift;
      pt_solver += o.pt_solver; pt_update += o.pt_update;
      pt_init_src_orth += o.pt_init_src_orth; pt_init_upd += o.pt_init_upd;
      pt_sol_proj += o.pt_sol_proj; pt_sol_small += o.pt_sol_small;
      pt_sol_comb += o.pt_sol_comb; pt_sol_alloc += o.pt_sol_alloc;
      pt_upd_only += o.pt_upd_only; pt_print_conv += o.pt_print_conv;
      pt_final_red += o.pt_final_red; pt_save_diag += o.pt_save_diag;
      pt_iters += o.pt_iters;
      pt_recycle_seeded += o.pt_recycle_seeded;
      pt_recycle_zero_iter += o.pt_recycle_zero_iter;
    }
  };
  auto now_sec = []() -> double {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
  };

  // P0-1: write solved per-state energies into a separate vector and publish to energy_
  // only after joining the parallel region so worker construction never races with parent energy_.
  std::vector<double> solved_energy(nstates_, 0.0);

  auto solve_one_state = [&](CASPT2& obj,
                             bagel::SMITH::CASPT2::SolverWorkspace& ws,
                             shared_ptr<MultiTensor_<double>>& shared_work,
                             const int i,
                             std::ostream& log_out,
                             Timer& stimer,
                             StateProfile& prof,
                             double& energy_out,
                             bool& conv_out) {
    bool conv = false;
    double error = 0.0;
    obj.e0_ = e0all_[i];
    energy_out = 0.0;
    const double shift2 = info_->shift() * info_->shift();
    const double ti0 = iprof ? now_sec() : 0.0;
    // Wave 6 2(b): exact spectator zero-weight skip (max(|heff(i,J)|, |heff(i,I)|) < 1e-14)
    const bool spectator_zero_src =
        static_cast<bool>(t_orthogonal_) && info_->sssr() &&
        (!s[i] || !s[i]->at(i)) &&
        (!lambda_diag.active || lambda_diag.weights[i] == 0.0);
    if (spectator_zero_src) {
      if (lambda_diag.active && lambda_diag.diag[i])
        lambda_diag.diag[i].reset();
      if (consume_s) s[i].reset();
      if (use_ws && !amplitude->data(i))
        amplitude->attach_state_data(i, ws.acquire_for_state(*amplitude, i, /*zero_it=*/true));
      else
        amplitude->ensure_state_data(i);
      if (amplitude->data(i)) parallel_zero_multitensor(*amplitude->data(i));
      if (!t[i]) t[i] = make_shared<MultiTensor>(nstates_);
      for (int ist = 0; ist != nstates_; ++ist) {
        if (!info_->sssr() || ist == i) {
          if (!t[i]->at(ist))
            t[i]->at(ist) = obj.init_amplitude();
          else
            parallel_zero_multitensor(*t[i]);
        }
      }
      state_conv[i] = 1;
      log_out << setw(8) << 0 << setw(93) << "" << setw(11) << setprecision(7) << 0.0
              << setw(7) << setprecision(2) << stimer.tick() << endl;
      if (iprof) prof.pt_init_src_orth += now_sec() - ti0;
      if (i + 1 != nstates_) log_out << endl;
      conv_out = true;
      return;
    }
    if (use_ws && !source->data(i))
      source->attach_state_data(i, ws.acquire_for_state(*source, i, /*zero_it=*/false));
    source->transform_to_orthogonal(s[i], i);
    if (lambda_diag.active && lambda_diag.diag[i]) {
      mt_axpy_parallel(lambda_diag.weights[i], *lambda_diag.diag[i], *source->data(i));
      // In Schur mode, saved_diag[i]->at(aibj) is omitted (r_D == 0 identically => d_D = -shift^2 * x_D);
      // apply directly from t_orthogonal_->data(i)->at(aibj) with zero extra aibj allocation.
      if (!lambda_diag.diag[i]->at(Excitations::aibj) &&
          t_orthogonal_ && t_orthogonal_->data(i) &&
          t_orthogonal_->data(i)->at(Excitations::aibj) &&
          source->data(i)->at(Excitations::aibj)) {
        tensor_axpy_parallel(-shift2 * lambda_diag.weights[i],
                             *t_orthogonal_->data(i)->at(Excitations::aibj),
                             *source->data(i)->at(Excitations::aibj));
      }
      lambda_diag.diag[i].reset();
    }

    const size_t full_ortho_size = source->data(i)->size();
    const double src_rms = lambda_diag.active ? source->data(i)->rms() : s[i]->rms();
    if (consume_s) s[i].reset();
    const double ti1 = iprof ? now_sec() : 0.0;
    const bool fuse_red_b05 = fuse_red_all;
    const bool fuse_orth_b06 = fuse_orth_all;
    const bool fused_rm = fused_rm_all;
    double carried_amp_norm = -1.0;

    if (src_rms < 1.0e-15) {
      if (use_ws && !amplitude->data(i))
        amplitude->attach_state_data(i, ws.acquire_for_state(*amplitude, i, /*zero_it=*/true));
      else
        amplitude->ensure_state_data(i);
      for (int ist = 0; ist != nstates_; ++ist) {
        if ((!info_->sssr() || ist == i) && !t[i]->at(ist))
          t[i]->at(ist) = obj.init_amplitude();
      }
      state_conv[i] = 1;
      if (save_projected_diag)
        saved_diag[i] = source->data(i)->copy();
      amplitude->print_convergence(source, source, i, 0, 0.0, stimer.tick(), &log_out);
      if (use_ws) {
        ws.release_multitensor(source->detach_state_data(i));
        ws.release_multitensor(residual->detach_state_data(i));
      } else if (mem_opt) {
        source->release_state_data(i);
        residual->release_state_data(i);
      }
      if (iprof) {
        prof.pt_init_src_orth += ti1 - ti0;
        prof.pt_init_upd += now_sec() - ti1;
      }
      if (i+1 != nstates_) log_out << endl;
      conv_out = true;
      return;
    }

    // The rotated reference and its RDMs are fixed throughout this SS-SR solve.
    ResidualGammaCache gamma_cache(info_->sssr());
    double e0loc_diag = 0.0;
    if (fuse_orth_b06 || orth_res_global_ok) {
      obj.set_rdm(i, i);
      double sum = 0.0;
      for (const auto& i1 : obj.active_) {
        for (const auto& i0 : obj.active_) {
          if (obj.f1_->is_local(i0, i1)) {
            unique_ptr<double[]> fdata = obj.f1_->get_block(i0, i1);
            unique_ptr<double[]> rdata = obj.rdm1_->get_block(i0, i1);
            sum += blas::dot_product_noconj(fdata.get(), i0.size() * i1.size(), rdata.get());
          }
        }
      }
      if (mpi__->size() > 1) mpi__->allreduce(&sum, 1);
      e0loc_diag = sum - e0all_[i];
    }

    // Per-state exact nonsingularity guard for A_DD(D) = D*(D + e0loc_diag) + shift^2.
    bool state_use_schur = false;
    if (use_aibj_schur) {
      double min_add = shift2 - 0.25 * e0loc_diag * e0loc_diag;
      if (min_add <= 1.0e-8) {
        double max_c = -1.0e300, min_c = 1.0e300;
        for (const auto& cb : closed_)
          for (int k = 0; k < cb.size(); ++k) {
            const double e = eig_[cb.offset() + k];
            if (e > max_c) max_c = e;
            if (e < min_c) min_c = e;
          }
        double max_v = -1.0e300, min_v = 1.0e300;
        for (const auto& vb : virt_)
          for (int k = 0; k < vb.size(); ++k) {
            const double e = eig_[vb.offset() + k];
            if (e > max_v) max_v = e;
            if (e < min_v) min_v = e;
          }
        const double d_lo = 2.0 * (min_v - max_c);
        const double d_hi = 2.0 * (max_v - min_c);
        const double d_vtx = std::min(d_hi, std::max(d_lo, -0.5 * e0loc_diag));
        min_add = d_vtx * (d_vtx + e0loc_diag) + shift2;
      }
      state_use_schur = std::isfinite(min_add) && (min_add > 1.0e-8);
    }

    // Phase 5B A1: exact pure-orthogonal inter-sector-only residual context (zero rdm4f/Gammas/to_red/to_orth).
    bagel::SMITH::CASPT2::OrthogonalResidualContext a1_ctx;
    bool state_use_a1 = false;
    if (orth_res_global_ok && obj.f1_ && denom_) {
      obj.set_rdm(i, i);
      if (obj.rdm1_ && obj.rdm2_ && obj.rdm3_) {
        state_use_a1 = a1_ctx.init(i, *obj.f1_, *obj.rdm1_, *obj.rdm2_, *obj.rdm3_,
                                   *denom_, *dv_all, closed_, active_, virt_,
                                   e0loc_diag, shift2);
      }
    }
    if (state_use_a1)
      a1_ctx.zero_nullspace_mt(*source->data(i));

    const bool want_no_aibj_work =
        state_use_schur && !check_aibj_schur && !check_orth_residual &&
        ::bagel::SMITH::auto_rt::auto_codegen_v2_enabled() && mpi__->size() == 1 &&
        obj.v2_ && obj.v2_->storage_window().is_local_storage() &&
        !obj.active_.range().empty() && !obj.closed_.range().empty() && !obj.virt_.range().empty();
    shared_ptr<MultiTensor_<double>> work;
    auto ensure_work = [&](const bool force_full_aibj = false) {
      const bool no_aibj = want_no_aibj_work && !force_full_aibj;
      auto alloc_buf = [&]() -> shared_ptr<Tensor_<double>> {
        if (no_aibj) {
          auto compact = make_residual_no_aibj(*obj.v2_, obj.closed_, obj.active_, obj.virt_);
          if (compact) return compact;
        }
        return obj.init_residual();
      };
      if (work && work->at(i)) {
        if (!force_full_aibj) return;
        const bool has_aibj = !obj.closed_.range().empty() && !obj.virt_.range().empty() &&
            work->at(i)->exists(obj.closed_.front(), obj.virt_.front(), obj.closed_.front(), obj.virt_.front());
        if (has_aibj) return;
        work->at(i) = obj.init_residual();
        return;
      }
      if (use_shared_work) {
        if (!shared_work) {
          shared_work = make_shared<MultiTensor_<double>>(nstates_);
          shared_work->at(i) = alloc_buf();
        } else {
          // Move the single reusable residual tensor into slot i if its aibj layout matches.
          shared_ptr<Tensor_<double>> buf;
          for (size_t k = 0; k < shared_work->nref(); ++k) {
            if (shared_work->at(k)) { buf = shared_work->at(k); shared_work->at(k).reset(); break; }
          }
          if (buf && !obj.closed_.range().empty() && !obj.virt_.range().empty()) {
            const bool has_aibj = buf->exists(obj.closed_.front(), obj.virt_.front(), obj.closed_.front(), obj.virt_.front());
            if (has_aibj == no_aibj)
              buf.reset();
          }
          shared_work->at(i) = buf ? std::move(buf) : alloc_buf();
        }
        work = shared_work;
      } else {
        work = retain_energy_action ? rall_[i]->clone() : rall_[i];
      }
    };
    if (!state_use_a1)
      ensure_work(false);

    ScopedKrylovRestore krylov_guard;
    if (t_orthogonal_ && effective_max_recycle > 0 && fuse_upd_all && fused_rm && opt_cfg.subspace_batch)
      krylov_guard.engage(t_orthogonal_.get(), &op_fp, i, state_use_schur);

    AibjSchurContext schur_ctx;
    shared_ptr<Tensor_<double>> b_d;
    shared_ptr<MultiTensor_<double>> schur_source;
    if (state_use_schur) {
      b_d = std::move(source->data(i)->at(Excitations::aibj));
      const bool need_v2_schur_ctx = !state_use_a1 || check_orth_residual || check_aibj_schur;
      if (need_v2_schur_ctx) {
        obj.set_rdm(i, i);
        gamma_cache.set_state_pair(i, i);
        auto g16 = gamma_cache.small_gamma(16, [&]() -> std::shared_ptr<Tensor_<double>> { return obj.Gamma16_(); });
        auto g38 = gamma_cache.small_gamma(38, [&]() -> std::shared_ptr<Tensor_<double>> { return obj.Gamma38_(); });
        schur_ctx.init(*obj.f1_, *g16, *g38, closed_, active_, virt_, eig_.data(), e0loc_diag, shift2);
      }

      if (state_use_a1) {
        schur_source = use_ws ? ws.acquire_matching(*source->data(i), /*zero_it=*/false) : source->data(i)->clone();
        a1_ctx.eval_schur_rhs_from_bd(*b_d, *source->data(i), *schur_source);
        if (check_orth_residual) {
          ensure_work(false);
          if (!t[i]->at(i)) t[i]->at(i) = obj.init_amplitude();
          const bool v2_only_aibj = ::bagel::SMITH::auto_rt::auto_codegen_v2_enabled() && mpi__->size() == 1;
          if (!v2_only_aibj)
            parallel_zero_multitensor(*t[i]);
          schur_ctx.write_xd_from_bd(*t[i]->at(i), *b_d);
          parallel_zero_multitensor(*work);
          obj.set_rdm(i, i);
          gamma_cache.set_state_pair(i, i);
          obj.t2 = t[i]->at(i);
          obj.r = work->at(i);
          obj.e0_ = e0all_[i];
          {
            v2_rt::ScopedSkipAibjOutput skip_aibj(true);
            v2_rt::ScopedOnlyAibjInput only_aibj(v2_only_aibj);
            shared_ptr<Queue> rqueue = obj.make_residualq(false, true, &gamma_cache);
            while (!rqueue->done())
              rqueue->next_compute();
          }
          obj.t2.reset();
          obj.r.reset();
          auto ref_schur = source->data(i)->clone();
          residual->attach_state_data(i, std::move(ref_schur));
          residual->transform_to_orthogonal(work, i);
          ref_schur = residual->detach_state_data(i);
          mt_axpy_parallel(1.0, *source->data(i), *ref_schur);
          double max_diff = 0.0, ref_max = 0.0;
          for (int iext = 0; iext < 7; ++iext) {
            auto ta = schur_source->at(iext);
            auto tb = ref_schur->at(iext);
            if (!ta || !tb) continue;
            const double* pa = ta->storage_window().local_data();
            const double* pb = tb->storage_window().local_data();
            const size_t n = ta->storage_window().localsize();
            for (size_t k = 0; k < n; ++k) {
              max_diff = std::max(max_diff, std::abs(pa[k] - pb[k]));
              ref_max = std::max(ref_max, std::abs(pb[k]));
            }
          }
          const double cond = a1_ctx.max_ovlp_cond();
          const double rhs_tol = std::max(1.0e-10, 1.0e-12 * cond * std::max(1.0, ref_max));
          if (!std::isfinite(max_diff) || max_diff > rhs_tol) {
            std::ostringstream oss;
            oss << "orth_residual check failed (Schur RHS state=" << i << "): max_diff="
                << max_diff << " (tol=" << rhs_tol << ", cond=" << cond << ")";
            throw std::runtime_error(oss.str());
          }
        }
      } else {
        if (!t[i]->at(i)) t[i]->at(i) = obj.init_amplitude();
        const bool v2_only_aibj = ::bagel::SMITH::auto_rt::auto_codegen_v2_enabled() && mpi__->size() == 1;
        if (!v2_only_aibj)
          parallel_zero_multitensor(*t[i]);
        schur_ctx.write_xd_from_bd(*t[i]->at(i), *b_d);

        parallel_zero_multitensor(*work);
        obj.t2 = t[i]->at(i);
        obj.r = work->at(i);
        obj.e0_ = e0all_[i];
        {
          v2_rt::ScopedSkipAibjOutput skip_aibj(true);
          v2_rt::ScopedOnlyAibjInput only_aibj(v2_only_aibj);
          shared_ptr<Queue> rqueue = obj.make_residualq(false, true, &gamma_cache);
          while (!rqueue->done())
            rqueue->next_compute();
        }
        obj.t2.reset();
        obj.r.reset();

        schur_source = use_ws ? ws.acquire_matching(*source->data(i), /*zero_it=*/false) : source->data(i)->clone();
        residual->attach_state_data(i, std::move(schur_source));
        residual->transform_to_orthogonal(work, i);
        schur_source = residual->detach_state_data(i);
        mt_axpy_parallel(1.0, *source->data(i), *schur_source);
      }

      if (schur_source->rms() < 1.0e-15) {
        auto amp7 = use_ws ? ws.acquire_matching(*schur_source, /*zero_it=*/true) : schur_source->clone();
        auto amp_aibj = b_d->clone();
        if (state_use_a1) {
          a1_ctx.release_workspace();
          a1_ctx.recover_aibj(*amp7, *b_d, *amp_aibj);
          amp7->at(Excitations::aibj) = std::move(amp_aibj);
          amplitude->attach_state_data(i, std::move(amp7));
          source->data(i)->at(Excitations::aibj) = std::move(b_d);
          t[i] = amplitude->scale_and_transform_to_redundant_reuse(i, 1.0, std::move(t[i]));
        } else {
          const bool v2_only_aibj = ::bagel::SMITH::auto_rt::auto_codegen_v2_enabled() && mpi__->size() == 1;
          if (v2_only_aibj)
            parallel_zero_multitensor(*t[i]);
          schur_ctx.write_xd_from_bd(*t[i]->at(i), *b_d, amp_aibj.get());
          amp7->at(Excitations::aibj) = std::move(amp_aibj);
          amplitude->attach_state_data(i, std::move(amp7));
          source->data(i)->at(Excitations::aibj) = std::move(b_d);
        }
        auto res7 = use_ws ? ws.acquire_matching(*schur_source, /*zero_it=*/true) : schur_source->clone();
        residual->attach_state_data(i, std::move(res7));
        energy_out = amplitude->print_convergence(source, residual, i, 0, 0.0, stimer.tick(), &log_out);
        state_conv[i] = 1;
        if (save_projected_diag) {
          // Leave aibj null: d_D = -shift2 * x_D is applied directly from t_orthogonal_ in lambda_diag.
          auto d = residual->data(i)->copy();
          saved_diag[i] = std::move(d);
        }
        if (use_ws) {
          ws.release_multitensor(std::move(schur_source));
          ws.release_multitensor(source->detach_state_data(i));
          ws.release_multitensor(residual->detach_state_data(i));
        } else if (mem_opt) {
          schur_source.reset();
          source->release_state_data(i);
          residual->release_state_data(i);
        }
        if (iprof) {
          prof.pt_init_src_orth += ti1 - ti0;
          prof.pt_init_upd += now_sec() - ti1;
        }
        if (i+1 != nstates_) log_out << endl;
        conv_out = true;
        return;
      }
    }

    shared_ptr<MultiTensor_<double>> rhs_mt = state_use_schur ? schur_source : source->data(i);
    // In Schur mode with nuclear gradients/NACME, r_D == 0 identically while full 8-sector
    // Davidson drives r_R tighter when r_D dominates ||r_full||; tighten the 7-sector stopping
    // criterion cleanly (at most ~1 cheap 7-sector iter) to keep dF/dN strictly inside tolerance.
    double conv_thresh = (state_use_schur && info_->grad())
        ? std::min(info_->thresh(), std::max(1.0e-13, 0.1 * info_->thresh()))
        : info_->thresh();
    if (t_orthogonal_ && opt_cfg.lambda_batch == "check")
      conv_thresh = std::min(conv_thresh, 1.0e-12);

    // Exact full 8-sector FP64 V2 verification helper (runs on check modes or high metric conditioning).
    auto verify_full_v2_residual = [&](const bool is_schur_end) {
      ensure_work(/*force_full_aibj=*/true);
      parallel_zero_multitensor(*work);
      obj.set_rdm(i, i);
      gamma_cache.set_state_pair(i, i);
      obj.t2 = t[i]->at(i);
      obj.r = work->at(i);
      obj.e0_ = e0all_[i];
      {
        v2_rt::ScopedSkipAibjOutput no_skip(false);
        v2_rt::ScopedOnlyAibjInput no_only(false);
        shared_ptr<Queue> cqueue = obj.make_residualq(false, true, &gamma_cache);
        while (!cqueue->done())
          cqueue->next_compute();
      }
      if (!fuse_orth_b06)
        obj.diagonal(obj.r, obj.t2, true);
      obj.t2.reset();
      obj.r.reset();
      auto saved_res = residual->detach_state_data(i);
      auto chk_res = source->data(i)->clone();
      residual->attach_state_data(i, std::move(chk_res));
      if (fuse_orth_b06) {
        residual->transform_to_orthogonal_fused(work, t[i]->at(i), amplitude, i, e0loc_diag);
      } else {
        residual->transform_to_orthogonal(work, i);
        if (info_->shift() != 0.0)
          residual->add_shift(amplitude, i);
      }
      chk_res = residual->detach_state_data(i);
      residual->attach_state_data(i, std::move(saved_res));
      mt_axpy_parallel(1.0, *source->data(i), *chk_res);
      const double full_err = chk_res->norm() / std::pow(full_ortho_size, 0.25);
      const double cond = state_use_a1 ? a1_ctx.max_ovlp_cond() : 1.0;
      const double amp_norm = parallel_norm_multitensor(*amplitude->data(i));

      if (is_schur_end && (check_aibj_schur || check_orth_residual)) {
        const double rd_norm = chk_res->at(Excitations::aibj)->norm();
        const double bd_norm = source->data(i)->at(Excitations::aibj)->norm();
        const double rd_tol = 1.0e-10 * std::max(1.0, bd_norm);
        const double err_tol = std::max(1.0e-10, 1.0e-11 * cond * std::max(1.0, std::max(error, amp_norm)));
        if (!std::isfinite(rd_norm) || rd_norm > rd_tol ||
            !std::isfinite(full_err) || std::abs(full_err - error) > err_tol) {
          std::ostringstream oss;
          oss << (check_orth_residual ? "orth_residual" : "aibj_schur")
              << " check failed (full 8-sector audit state=" << i << "): rd_norm=" << rd_norm
              << " (tol=" << rd_tol << ") full_err=" << full_err
              << " err=" << error << " (tol=" << err_tol << ", cond=" << cond << ")";
          throw std::runtime_error(oss.str());
        }
      } else if (check_orth_residual) {
        const double err_tol = std::max(1.0e-10, 1.0e-11 * cond * std::max(1.0, std::max(error, amp_norm)));
        if (!std::isfinite(full_err) || std::abs(full_err - error) > err_tol) {
          std::ostringstream oss;
          oss << "orth_residual check failed (full 8-sector audit state=" << i
              << "): full_err=" << full_err << " a1_err=" << error
              << " (tol=" << err_tol << ", cond=" << cond << ")";
          throw std::runtime_error(oss.str());
        }
      } else if (state_use_a1 && opt_cfg.orth_residual_verify) {
        const double verify_tol = std::max(1.0e-7, std::max(10.0 * conv_thresh, 1.0e-9 * cond * std::max(1.0, amp_norm)));
        const auto saved_flags = log_out.flags();
        const auto saved_prec = log_out.precision();
        log_out << "    * ORTH_RESIDUAL_VERIFY state=" << i << " cond=" << scientific << setprecision(2) << cond
                << " a1_err=" << error << " v2_err=" << full_err << endl;
        log_out.flags(saved_flags);
        log_out.precision(saved_prec);
        if (!std::isfinite(full_err) || full_err > verify_tol) {
          std::ostringstream oss;
          oss << "orth_residual final V2 verify failed (state=" << i << ", cond=" << cond
              << "): v2_err=" << full_err << " a1_err=" << error << " (tol=" << verify_tol << ")";
          throw std::runtime_error(oss.str());
        }
      }
    };

    auto finalize_schur_end = [&](const int iter_num) {
      const double tf0 = iter_profile ? now_sec() : 0.0;
      if (state_use_a1) {
        a1_ctx.release_workspace();
        auto amp_aibj = b_d->clone();
        a1_ctx.recover_aibj(*amplitude->data(i), *b_d, *amp_aibj);
        amplitude->data(i)->at(Excitations::aibj) = std::move(amp_aibj);
        source->data(i)->at(Excitations::aibj) = std::move(b_d);
        t[i] = amplitude->scale_and_transform_to_redundant_reuse(i, 1.0, std::move(t[i]));
      } else {
        t[i] = amplitude->scale_and_transform_to_redundant_reuse(i, 1.0, std::move(t[i]));
        auto amp_aibj = b_d->clone();
        schur_ctx.eval_aibj_adr_fused(*t[i]->at(i), b_d.get(), amp_aibj.get());
        amplitude->data(i)->at(Excitations::aibj) = std::move(amp_aibj);
        source->data(i)->at(Excitations::aibj) = std::move(b_d);
      }
      const double tf1 = iter_profile ? now_sec() : 0.0;

      const bool run_v2_verify =
          check_aibj_schur ||
          (state_use_a1 && (check_orth_residual ||
              (conv && opt_cfg.orth_residual_verify && a1_ctx.max_ovlp_cond() > opt_cfg.orth_residual_verify_cond)));
      if (run_v2_verify)
        verify_full_v2_residual(/*is_schur_end=*/true);

      energy_out = amplitude->print_convergence(source, residual, i, iter_num, error, stimer.tick(), &log_out);
      const double tf2 = iter_profile ? now_sec() : 0.0;
      if (conv && save_projected_diag) {
        shared_ptr<MultiTensor_<double>> d;
        if (use_ws && residual->data(i) && residual->data(i).use_count() == 1)
          d = residual->detach_state_data(i);
        else
          d = residual->data(i)->copy();
        mt_axpy_parallel(-shift2, *amplitude->data(i), *d);
        // Leave d->at(aibj) null: r_D == 0 identically, so d_D = -shift2 * x_D is applied
        // directly from t_orthogonal_->data(i)->at(aibj) during lambda_diag setup.
        saved_diag[i] = std::move(d);
      }
      if (iter_profile) {
        const double tf3 = now_sec();
        prof.pt_final_red += tf1 - tf0;
        prof.pt_print_conv += tf2 - tf1;
        prof.pt_save_diag += tf3 - tf2;
      }
    };

    // Exact residual-shifted Krylov recycling: x = x0 + rhs_scale * dx_tilde,
    // solving A * dx_tilde + r0_unit = 0 with r0_unit = (g + W*y) / rhs_scale (||r0_unit||_2 == 1).
    // Scaling r0 to unit norm keeps ||dx_tilde|| = O(1) so overlap_(0,0) = ||c_.front()||^2 never
    // drops below LinearRM's ov->tildex(1e-8) cutoff even when recycling cuts ||r0|| by >100x.
    shared_ptr<MultiTensor_<double>> x0_shift;
    shared_ptr<MultiTensor_<double>> r0_shift;
    shared_ptr<MultiTensor_<double>> solver_rhs = rhs_mt;
    double rhs_scale = 1.0;
    bool seeded_krylov = false;
    bool zero_iter_done = false;
    if (t_orthogonal_ && krylov_guard.active && !krylov_guard.cache.pairs.empty() &&
        fuse_upd_all && fused_rm && opt_cfg.subspace_batch &&
        !opt_cfg.smith_iter_energy && info_->maxiter() > 0 && static_cast<bool>(dv_all) &&
        mt_same_layout(*krylov_guard.cache.pairs[0].w, *rhs_mt)) {
      std::vector<double> y;
      double g_norm2 = 0.0;
      mt_project_rhs(krylov_guard.cache.pairs, *rhs_mt, y, g_norm2);
      double proj_norm2 = 0.0;
      for (double v : y) proj_norm2 += v * v;
      // Require >= 13.4% residual norm reduction (||r0|| <= 0.866 * ||g||) before engaging warm-start.
      if (g_norm2 > 0.0 && proj_norm2 >= 0.25 * g_norm2) {
        auto x0 = use_ws ? ws.acquire_matching(*rhs_mt, /*zero_it=*/false) : rhs_mt->clone();
        auto r0 = use_ws ? ws.acquire_matching(*rhs_mt, /*zero_it=*/false) : rhs_mt->clone();
        const double r0_norm = mt_linear_combine_uw_and_add_rhs(krylov_guard.cache.pairs, y, *rhs_mt, *x0, *r0);
        const double full_scale = std::pow(full_ortho_size, 0.25);
        const double init_err = r0_norm / full_scale;
        const double g_norm = std::sqrt(g_norm2);
        const double safe_tol = 0.05 * conv_thresh * full_scale;
        const bool safe_zero_iter = std::isfinite(r0_norm) &&
            (init_err < 0.25 * conv_thresh) &&
            (krylov_guard.cache.max_cond < 1.0e4) &&
            (krylov_guard.cache.max_cond * 1.0e-13 * g_norm < safe_tol);
        const bool safe_shift = std::isfinite(r0_norm) && (r0_norm > 1.0e-30) &&
            (krylov_guard.cache.max_cond * 1.0e-14 * g_norm < safe_tol);
        if (safe_zero_iter) {
          error = init_err;
          conv = true;
          zero_iter_done = true;
          state_conv[i] = 1;
          ++prof.pt_recycle_seeded;
          ++prof.pt_recycle_zero_iter;
          amplitude->attach_state_data(i, std::move(x0));
          residual->attach_state_data(i, std::move(r0));
          if (state_use_schur) {
            finalize_schur_end(0);
          } else {
            energy_out = amplitude->print_convergence(source, residual, i, 0, error, stimer.tick(), &log_out);
            t[i] = fuse_red_b05
                ? amplitude->scale_and_transform_to_redundant_reuse(i, 1.0, std::move(t[i]))
                : (fused_rm ? amplitude->transform_to_redundant_reuse(i, std::move(t[i]))
                            : amplitude->transform_to_redundant(i));
          }
        } else if (safe_shift) {
          mt_scale_parallel(1.0 / r0_norm, *r0);
          rhs_scale = r0_norm;
          x0_shift = std::move(x0);
          r0_shift = std::move(r0);
          solver_rhs = r0_shift;
          seeded_krylov = true;
          ++prof.pt_recycle_seeded;
        } else {
          if (use_ws) {
            ws.release_multitensor(std::move(x0));
            ws.release_multitensor(std::move(r0));
          }
        }
      }
    }

    if (!seeded_krylov && !zero_iter_done && phase2_eligible && static_cast<bool>(dv_all) &&
        info_->sssr() && mpi__->size() == 1 && !opt_cfg.smith_iter_energy && info_->maxiter() > 0) {
      if (auto* namd_ctx = ::bagel::namd::active_context()) {
        auto init_amp_fn = [&]() -> std::shared_ptr<Tensor_<double>> {
          return obj.init_amplitude();
        };
        auto normq_fn = [&](const std::shared_ptr<Tensor_<double>>& t_red_in)
            -> std::shared_ptr<MultiTensor_<double>> {
          auto n_mt = std::make_shared<MultiTensor_<double>>(nstates_);
          auto n_ten = obj.init_residual();
          obj.set_rdm(i, i);
          obj.n = n_ten;
          obj.t2 = t_red_in;
          std::shared_ptr<Queue> nq = obj.make_normq(true, true);
          while (!nq->done())
            nq->next_compute();
          obj.n.reset();
          obj.t2.reset();
          n_mt->at(i) = std::move(n_ten);
          return n_mt;
        };
        auto eval_op_fn = [&](const MultiTensor_<double>& x_cand, MultiTensor_<double>& mx_out) {
          if (state_use_a1) {
            a1_ctx.apply(const_cast<MultiTensor_<double>&>(x_cand), mx_out, state_use_schur, 1.0);
            return;
          }
          struct DetachGuard {
            Orthogonal_Basis* amp_ob;
            Orthogonal_Basis* res_ob;
            CASPT2* w;
            int st_idx;
            bool res_attached;
            DetachGuard(Orthogonal_Basis* a, Orthogonal_Basis* r, CASPT2* wp, int idx)
                : amp_ob(a), res_ob(r), w(wp), st_idx(idx), res_attached(false) {}
            ~DetachGuard() {
              if (res_attached) res_ob->detach_state_data(st_idx);
              amp_ob->detach_state_data(st_idx);
              w->t2.reset();
              w->r.reset();
            }
          } dg(amplitude.get(), residual.get(), &obj, i);
          amplitude->attach_state_data(
              i, std::shared_ptr<MultiTensor_<double>>(
                     const_cast<MultiTensor_<double>*>(&x_cand), [](MultiTensor_<double>*) {}));
          t[i] = fuse_red_b05
              ? amplitude->scale_and_transform_to_redundant_reuse(i, 1.0, std::move(t[i]))
              : (fused_rm ? amplitude->transform_to_redundant_reuse(i, std::move(t[i]))
                          : amplitude->transform_to_redundant(i));
          if (state_use_schur)
            schur_ctx.eval_aibj_adr_fused(*t[i]->at(i));
          parallel_zero_multitensor(*work);
          obj.set_rdm(i, i);
          gamma_cache.set_state_pair(i, i);
          obj.t2 = t[i]->at(i);
          obj.r = work->at(i);
          obj.e0_ = e0all_[i];
          {
            v2_rt::ScopedSkipAibjOutput skip_aibj(state_use_schur);
            shared_ptr<Queue> rqueue = obj.make_residualq(false, true, &gamma_cache);
            while (!rqueue->done())
              rqueue->next_compute();
          }
          if (!fuse_orth_b06)
            obj.diagonal(obj.r, obj.t2, true);
          obj.t2.reset();
          obj.r.reset();
          residual->attach_state_data(
              i, std::shared_ptr<MultiTensor_<double>>(&mx_out, [](MultiTensor_<double>*) {}));
          dg.res_attached = true;
          if (fuse_orth_b06) {
            residual->transform_to_orthogonal_fused(work, t[i]->at(i), amplitude, i, e0loc_diag);
          } else {
            residual->transform_to_orthogonal(work, i);
            if (info_->shift() != 0.0)
              residual->add_shift(amplitude, i);
          }
        };
        if (::bagel::namd::try_warmstart_pt2_state_from_smith(
                *namd_ctx, static_cast<bool>(t_orthogonal_), i,
                info_->geom(), coeff_, xmsmat_, heff_, info_->ciwfn(),
                closed_, active_, virt_, info_->ncore(), nstates_,
                info_->shift_imag(), info_->shift(), state_use_schur,
                *source, dv_all.get(), *rhs_mt,
                init_amp_fn, normq_fn, eval_op_fn,
                x0_shift, r0_shift, rhs_scale, seeded_krylov)) {
          solver_rhs = r0_shift;
          ++prof.pt_recycle_seeded;
        }
      }
    }

    auto solver = zero_iter_done
        ? shared_ptr<RecyclingCASPT2LinearRM>()
        : make_shared<RecyclingCASPT2LinearRM>(eff_subspace, solver_rhs);
    const bool fuse_upd_b08 =
        !zero_iter_done && fuse_upd_all && fused_rm && solver->is_fused_batch();
    shared_ptr<const bagel::SMITH::CASPT2::DenominatorView> dview_b08 =
        (fuse_upd_b08 && auto_rt::pt2_denom_mode() >= 2) ? dv_all : nullptr;
    const MultiTensor_<double>* dmt_b08 =
        (fuse_upd_b08 && !dview_b08 && !state_use_schur) ? source->denom(i).get() : nullptr;

    auto capture_recycle_from_solver = [&](const bool is_zero_iter_exit) {
      if (effective_max_recycle <= 0 || is_zero_iter_exit || !solver) return;
      StateKrylovCache* target_cache = nullptr;
      if (capture_energy_krylov) {
        saved_krylov[i].schur_mode = state_use_schur;
        target_cache = &saved_krylov[i];
      } else if (t_orthogonal_ && krylov_guard.active) {
        target_cache = &krylov_guard.cache;
      }
      if (!target_cache || static_cast<int>(target_cache->pairs.size()) >= effective_max_recycle) return;
      // Note: for residual-shifted solves (x = x0 + dx, x0 in span(U)), span(U, x) == span(U, dx),
      // so capturing only the converged (dx*, A*dx*) pair preserves exact W = A*U with zero copy of
      // sigma_.front() and zero noisy trailing-vector overhead.
      const MultiTensor_<double>* fc = solver->front_c_ptr();
      if (!fc || !solver->front_sigma_ptr()) return;
      auto fs_owned = solver->take_front_sigma();
      if (fs_owned)
        append_orthonormal_pair_move_w(*target_cache, *fc, std::move(fs_owned), effective_max_recycle);
    };

    auto unscale_and_shift_solution = [&]() {
      if (rhs_scale != 1.0) {
        if (amplitude->data(i)) mt_scale_parallel(rhs_scale, *amplitude->data(i));
        if (residual->data(i)) mt_scale_parallel(rhs_scale, *residual->data(i));
      }
      if (x0_shift && amplitude->data(i))
        mt_axpy_parallel(1.0, *x0_shift, *amplitude->data(i));
    };

    if (!zero_iter_done) {
      if (state_use_schur || seeded_krylov) {
        auto amp_init = use_ws ? ws.acquire_matching(*solver_rhs, /*zero_it=*/false) : solver_rhs->clone();
        carried_amp_norm = apply_dview_update_mt(*dv_all, i, shift2, *solver_rhs, *amp_init);
        amplitude->attach_state_data(i, std::move(amp_init));
      } else if (use_ws && !amplitude->data(i)) {
        amplitude->attach_state_data(i, ws.acquire_for_state(*amplitude, i, /*zero_it=*/false));
        if (fuse_red_b05 || auto_rt::pt2_fuse_update_enabled())
          carried_amp_norm = amplitude->update_overwrite_with_norm(source, i);
        else
          amplitude->update_overwrite(source, i);
      } else if ((fuse_red_b05 || auto_rt::pt2_fuse_update_enabled()) && phase2_eligible) {
        amplitude->ensure_state_data(i);
        carried_amp_norm = amplitude->update_overwrite_with_norm(source, i);
      } else {
        amplitude->update(source, i);
      }
    }
    const double ti2 = iprof ? now_sec() : 0.0;
    if (iprof) {
      prof.pt_init_src_orth += ti1 - ti0;
      prof.pt_init_upd += ti2 - ti1;
    }

    if (!zero_iter_done && !state_use_schur) {
      if (use_ws && !residual->data(i))
        residual->attach_state_data(i, ws.acquire_matching(*solver_rhs, /*zero_it=*/false));
      else if (mem_opt)
        residual->ensure_state_data(i);
    }

    if (!zero_iter_done)
    for (int iter = 0; iter != info_->maxiter(); ++iter) {
      ++prof.pt_iters;
      const double t0 = iter_profile ? now_sec() : 0.0;
      double t1 = t0, t2_ts = t0, t3 = t0, t4 = t0, t5 = t0;
      double inv_norm = 1.0;
      if (state_use_a1) {
        const double norm = (carried_amp_norm >= 0.0)
            ? carried_amp_norm
            : parallel_norm_multitensor(*amplitude->data(i));
        carried_amp_norm = -1.0;
        inv_norm = 1.0 / norm;
        t1 = iter_profile ? now_sec() : 0.0;
        t2_ts = t1;
        if (!residual->data(i)) {
          auto rbuf = solver->take_recycled_or_empty();
          if (!rbuf && use_ws)
            rbuf = ws.acquire_matching(*solver_rhs, /*zero_it=*/false);
          if (!rbuf)
            rbuf = solver->take_recycled_or_clone(*solver_rhs, /*zero_it=*/false);
          residual->attach_state_data(i, std::move(rbuf));
        }
        const double tq1 = iter_profile ? now_sec() : 0.0;
        a1_ctx.apply(*amplitude->data(i), *residual->data(i), state_use_schur, inv_norm);
        const double tq2 = iter_profile ? now_sec() : 0.0;
        if (iter_profile)
          prof.pt_exec_q += tq2 - tq1;
        if (check_orth_residual && iter == 0) {
          // Full V2 operator equivalence + exact adjoint <y|GD|Mx> == <My|GD|x> + nullspace hygiene audit!
          ensure_work(false);
          parallel_zero_multitensor(*work);
          t[i] = amplitude->scale_and_transform_to_redundant_reuse(i, 1.0, std::move(t[i]));
          if (state_use_schur)
            schur_ctx.eval_aibj_adr_fused(*t[i]->at(i));
          obj.set_rdm(i, i);
          gamma_cache.set_state_pair(i, i);
          obj.t2 = t[i]->at(i);
          obj.r = work->at(i);
          obj.e0_ = e0all_[i];
          {
            v2_rt::ScopedSkipAibjOutput skip_aibj(state_use_schur);
            shared_ptr<Queue> cqueue = obj.make_residualq(false, true, &gamma_cache);
            while (!cqueue->done())
              cqueue->next_compute();
          }
          if (!fuse_orth_b06)
            obj.diagonal(obj.r, obj.t2, true);
          obj.t2.reset();
          obj.r.reset();
          auto saved_res = residual->detach_state_data(i);
          auto chk_res = saved_res->clone();
          residual->attach_state_data(i, std::move(chk_res));
          if (fuse_orth_b06) {
            residual->transform_to_orthogonal_fused(work, t[i]->at(i), amplitude, i, e0loc_diag);
          } else {
            residual->transform_to_orthogonal(work, i);
            if (info_->shift() != 0.0)
              residual->add_shift(amplitude, i);
          }
          chk_res = residual->detach_state_data(i);
          residual->attach_state_data(i, std::move(saved_res));

          const int nsec_chk = state_use_schur ? 7 : 8;
          double max_diff = 0.0, ref_max = 0.0;
          for (int iext = 0; iext < nsec_chk; ++iext) {
            auto ta = residual->data(i)->at(iext);
            auto tb = chk_res->at(iext);
            if (!ta || !tb) continue;
            const double* pa = ta->storage_window().local_data();
            const double* pb = tb->storage_window().local_data();
            const size_t n = ta->storage_window().localsize();
            for (size_t k = 0; k < n; ++k) {
              max_diff = std::max(max_diff, std::abs(pa[k] - pb[k]));
              ref_max = std::max(ref_max, std::abs(pb[k]));
            }
          }
          const double cond = a1_ctx.max_ovlp_cond();
          const double op_tol = std::max(1.0e-10, 1.0e-12 * cond * std::max(1.0, ref_max));
          auto my_buf = residual->data(i)->clone();
          a1_ctx.apply(*solver_rhs, *my_buf, state_use_schur, 1.0);
          const double lhs_adj = a1_ctx.gd_dot(*solver_rhs, *residual->data(i), state_use_schur);
          const double rhs_adj = a1_ctx.gd_dot(*my_buf, *amplitude->data(i), state_use_schur);
          const double adj_diff = std::abs(lhs_adj - rhs_adj);
          const double adj_tol = 1.0e-10 * std::max(1.0, std::max(std::abs(lhs_adj), std::abs(rhs_adj)));
          const double null_abs = a1_ctx.max_nullspace_abs(*residual->data(i));
          const auto saved_flags = log_out.flags();
          const auto saved_prec = log_out.precision();
          log_out << "    * ORTH_RESIDUAL_CHECK state=" << i << " schur=" << (state_use_schur ? 1 : 0)
                  << " max_diff=" << scientific << setprecision(3) << max_diff
                  << " (tol=" << op_tol << ", cond=" << cond << ")"
                  << " adj_diff=" << adj_diff << " null_abs=" << null_abs << endl;
          log_out.flags(saved_flags);
          log_out.precision(saved_prec);
          if (!std::isfinite(max_diff) || max_diff > op_tol ||
              !std::isfinite(adj_diff) || adj_diff > adj_tol ||
              !std::isfinite(null_abs) || null_abs > 0.0) {
            std::ostringstream oss;
            oss << "orth_residual check failed (state=" << i << ", schur=" << (state_use_schur ? 1 : 0)
                << "): max_diff=" << max_diff << " (tol=" << op_tol << ", cond=" << cond
                << ") adj_diff=" << adj_diff << " (tol=" << adj_tol << ") null_abs=" << null_abs;
            throw std::runtime_error(oss.str());
          }
        }
        t3 = iter_profile ? now_sec() : 0.0;
        t4 = t3;
        t5 = t3;
      } else {
        if (fuse_red_b05) {
          parallel_zero_multitensor(*work);
          const double norm = (carried_amp_norm >= 0.0)
              ? carried_amp_norm
              : parallel_norm_multitensor(*amplitude->data(i));
          carried_amp_norm = -1.0;
          inv_norm = 1.0 / norm;
        } else if (fused_rm) {
          parallel_zero_multitensor(*work);
          parallel_norm_and_scale_multitensor(*amplitude->data(i));
        } else {
          work->zero();
          const double norm = amplitude->data(i)->norm();
          amplitude->data(i)->scale(1.0/norm);
        }
        t1 = iter_profile ? now_sec() : 0.0;
        t[i] = fuse_red_b05
            ? amplitude->scale_and_transform_to_redundant_reuse(i, inv_norm, std::move(t[i]))
            : (fused_rm ? amplitude->transform_to_redundant_reuse(i, std::move(t[i]))
                        : amplitude->transform_to_redundant(i));
        if (state_use_schur)
          schur_ctx.eval_aibj_adr_fused(*t[i]->at(i));
        t2_ts = iter_profile ? now_sec() : 0.0;

        // compute residuals named r for each K
        const bool run_schur_check_w = state_use_schur && check_aibj_schur && (iter == 0);
        for (int jst = 0; jst != nstates_; ++jst) { // jst bra vector
          for (int ist = 0; ist != nstates_; ++ist) { // ist ket vector
            if (info_->sssr() && (jst != i || ist != i))
              continue;
            // first term <proj_jst| H0 - E0_K |1_ist>
            obj.set_rdm(jst, ist);
            gamma_cache.set_state_pair(jst, ist);
            obj.t2 = t[i]->at(ist);
            obj.r = work->at(jst);

            // compute residuals named r for each K
            obj.e0_ = e0all_[i];
            const double tq0 = iter_profile ? now_sec() : 0.0;
            shared_ptr<Queue> queue = obj.make_residualq(false, jst == ist, &gamma_cache);
            const double tq1 = iter_profile ? now_sec() : 0.0;
            {
              v2_rt::ScopedSkipAibjOutput skip_aibj(state_use_schur && !run_schur_check_w);
              while (!queue->done())
                queue->next_compute();
            }
            const double tq2 = iter_profile ? now_sec() : 0.0;

            if (run_schur_check_w)
              schur_ctx.check_adr_against_w_ref(*t[i]->at(ist), *work->at(jst));
            if (!fuse_orth_b06)
              obj.diagonal(obj.r, obj.t2, jst == ist);
            if (iter_profile) {
              const double tq3 = now_sec();
              prof.pt_make_q += tq1 - tq0;
              prof.pt_exec_q += tq2 - tq1;
              prof.pt_diag += tq3 - tq2;
            }
          }
        }
        if (fused_rm) {
          obj.t2.reset();
          obj.r.reset();
        }
        t3 = iter_profile ? now_sec() : 0.0;
        if (!residual->data(i)) {
          auto rbuf = solver->take_recycled_or_empty();
          if (!rbuf && use_ws)
            rbuf = ws.acquire_matching(*solver_rhs, /*zero_it=*/false);
          if (!rbuf)
            rbuf = solver->take_recycled_or_clone(*solver_rhs, /*zero_it=*/false);
          residual->attach_state_data(i, std::move(rbuf));
        }
        if (fuse_orth_b06)
          residual->transform_to_orthogonal_fused(work, t[i]->at(i), amplitude, i, e0loc_diag);
        else
          residual->transform_to_orthogonal(work, i);
        t4 = iter_profile ? now_sec() : 0.0;
        if (info_->shift() != 0.0 && !fuse_orth_b06)
          residual->add_shift(amplitude, i);
        t5 = iter_profile ? now_sec() : 0.0;
      }
      const bool every_iter_energy = opt_cfg.smith_iter_energy;
      double t6 = t5, t6_pc = t5, t6_upd = t5;
      if (fuse_upd_b08) {
        auto c_in = std::move(amplitude->data(i));
        auto s_in = std::move(residual->data(i));
        auto next_buf = solver->take_recycled_or_empty();
        if (!next_buf && use_ws && !solver->will_recycle_on_next_step())
          next_buf = ws.acquire_matching(*solver_rhs, /*zero_it=*/false);
        const bool mat_res = every_iter_energy || (iter + 1 == info_->maxiter());
        auto step = solver->solve_orthogonal_step(
            std::move(c_in), std::move(s_in), dview_b08.get(), dmt_b08, i,
            shift2, mat_res, /*compute_next_amp=*/true,
            std::move(next_buf), nullptr);
        if (iter_profile) {
          const auto& st_t = solver->last_step_timing();
          prof.pt_sol_proj += st_t.project_s;
          prof.pt_sol_small += st_t.small_s;
          prof.pt_sol_comb += st_t.combine_s;
          prof.pt_sol_alloc += st_t.alloc_s;
        }
        error = (rhs_scale * step.res_norm) / pow(full_ortho_size, 0.25);
        conv = error < conv_thresh;
        t6 = iter_profile ? now_sec() : 0.0;
        if (state_use_schur) {
          const bool is_end = conv || (iter + 1 == info_->maxiter());
          if (is_end) {
            if (!step.residual) {
              residual->data(i) = solver->materialize_current_residual(std::move(step.next_amp));
            } else {
              residual->data(i) = std::move(step.residual);
              if (step.next_amp && use_ws)
                ws.release_multitensor(std::move(step.next_amp));
            }
            if (conv) capture_recycle_from_solver(false);
            // On large-basis systems (aibj >= 256 MiB), release finished LinearRM subspace tensors
            // BEFORE finalize_schur_end allocates amp_aibj so peak RAM stays resident without spill.
            const bool release_ws_before_aibj =
                (opt_cfg.memory_residency != "off") && (aibj_bytes >= 256ull * 1024 * 1024);
            if (use_ws && !release_ws_before_aibj)
              amplitude->data(i) = solver->take_civec_and_release(
                  [&](std::shared_ptr<const MultiTensor_<double>> m) { ws.release_multitensor(std::move(m)); });
            else
              amplitude->data(i) = solver->take_civec();
            if (release_ws_before_aibj) {
              solver.reset();
              if (use_ws) ws = bagel::SMITH::CASPT2::SolverWorkspace(eff_subspace);
              ::bagel::rma_scratch::trim_idle(0);
            }
            unscale_and_shift_solution();
            state_conv[i] = conv ? 1 : 0;
            finalize_schur_end(iter);
            t6_pc = iter_profile ? now_sec() : 0.0;
            if (iter_profile) {
              prof.pt_zero_norm += t1 - t0;
              prof.pt_to_red += t2_ts - t1;
              prof.pt_to_orth += t4 - t3;
              prof.pt_shift += t5 - t4;
              prof.pt_solver += t6 - t5;
              prof.pt_update += t6_pc - t6;
            }
            break;
          } else {
            log_out << setw(8) << iter << setw(93) << "" << setw(11) << setprecision(7) << error
                    << setw(7) << setprecision(2) << stimer.tick() << endl;
            t6_pc = iter_profile ? now_sec() : 0.0;
            if (step.used_fused) {
              amplitude->data(i) = std::move(step.next_amp);
              carried_amp_norm = step.next_amp_norm;
            } else {
              residual->data(i) = std::move(step.residual);
              auto amp7 = use_ws ? ws.acquire_matching(*solver_rhs, /*zero_it=*/false) : solver_rhs->clone();
              carried_amp_norm = apply_dview_update_mt(*dview_b08, i, shift2, *residual->data(i), *amp7);
              amplitude->data(i) = std::move(amp7);
              if (use_ws) ws.release_multitensor(residual->detach_state_data(i));
              else residual->release_state_data(i);
            }
            t6_upd = iter_profile ? now_sec() : 0.0;
          }
        } else if (!step.used_fused) {
          if (conv) capture_recycle_from_solver(false);
          residual->data(i) = std::move(step.residual);
          amplitude->data(i) = (use_ws && conv)
              ? solver->take_civec_and_release([&](std::shared_ptr<const MultiTensor_<double>> m) { ws.release_multitensor(std::move(m)); })
              : solver->civec();
          if (conv || iter + 1 == info_->maxiter())
            unscale_and_shift_solution();
          if (every_iter_energy || conv || iter + 1 == info_->maxiter())
            energy_out = amplitude->print_convergence(source, residual, i, iter, error, stimer.tick(), &log_out);
          else
            log_out << setw(8) << iter << setw(93) << "" << setw(11) << setprecision(7) << error
                    << setw(7) << setprecision(2) << stimer.tick() << endl;
          t6_pc = iter_profile ? now_sec() : 0.0;
          if (!conv && iter + 1 < info_->maxiter()) {
            if (use_ws)
              carried_amp_norm = amplitude->update_overwrite_with_norm(residual, i);
            else {
              amplitude->data(i)->zero();
              amplitude->update(residual, i);
            }
          }
          t6_upd = iter_profile ? now_sec() : 0.0;
        } else if (conv) {
          if (!step.residual) {
            residual->data(i) = solver->materialize_current_residual(std::move(step.next_amp));
          } else {
            residual->data(i) = std::move(step.residual);
            if (step.next_amp && use_ws)
              ws.release_multitensor(std::move(step.next_amp));
          }
          capture_recycle_from_solver(false);
          if (use_ws)
            amplitude->data(i) = solver->take_civec_and_release(
                [&](std::shared_ptr<const MultiTensor_<double>> m) { ws.release_multitensor(std::move(m)); });
          else
            amplitude->data(i) = solver->take_civec();
          unscale_and_shift_solution();
          energy_out = amplitude->print_convergence(source, residual, i, iter, error, stimer.tick(), &log_out);
          t6_pc = iter_profile ? now_sec() : 0.0;
          t6_upd = t6_pc;
        } else if (every_iter_energy || iter + 1 == info_->maxiter()) {
          residual->data(i) = std::move(step.residual);
          auto ctmp = solver->civec();
          amplitude->data(i) = ctmp;
          if (iter + 1 == info_->maxiter())
            unscale_and_shift_solution();
          energy_out = amplitude->print_convergence(source, residual, i, iter, error, stimer.tick(), &log_out);
          t6_pc = iter_profile ? now_sec() : 0.0;
          if (iter + 1 < info_->maxiter()) {
            amplitude->data(i) = std::move(step.next_amp);
            carried_amp_norm = step.next_amp_norm;
            if (use_ws) {
              ws.release_multitensor(std::move(ctmp));
              ws.release_multitensor(residual->detach_state_data(i));
            } else {
              residual->release_state_data(i);
            }
          } else if (step.next_amp && use_ws) {
            ws.release_multitensor(std::move(step.next_amp));
          }
          t6_upd = iter_profile ? now_sec() : 0.0;
        } else {
          log_out << setw(8) << iter << setw(93) << "" << setw(11) << setprecision(7) << error
                  << setw(7) << setprecision(2) << stimer.tick() << endl;
          t6_pc = iter_profile ? now_sec() : 0.0;
          amplitude->data(i) = std::move(step.next_amp);
          carried_amp_norm = step.next_amp_norm;
          t6_upd = t6_pc;
        }
      } else {
        if (fused_rm) {
          auto c_in = std::move(amplitude->data(i));
          auto s_in = std::move(residual->data(i));
          residual->data(i) = solver->compute_residual(std::move(c_in), std::move(s_in));
        } else {
          residual->data(i) = solver->compute_residual(amplitude->data(i), residual->data(i));
        }
        if (iter_profile) {
          const auto& st_t = solver->last_step_timing();
          prof.pt_sol_proj += st_t.project_s;
          prof.pt_sol_small += st_t.small_s;
          prof.pt_sol_comb += st_t.combine_s;
          prof.pt_sol_alloc += st_t.alloc_s;
        }

        // compute rms for state i
        const double res_norm = solver->has_last_residual_norm() ? solver->last_residual_norm() : residual->data(i)->norm();
        error = (rhs_scale * res_norm) / pow(residual->data(i)->size(), 0.25);
        conv = error < conv_thresh;
        if (conv) capture_recycle_from_solver(false);
        // smith_accel: the sector energies printed per iteration need a full contravariant (and, with an
        // imaginary shift, denominator-weighted) copy of the amplitudes, ~13% of an iteration.
        // Convergence is decided by `error`; only the final iteration's energy is used afterwards.
        const bool need_civec = !fused_rm || every_iter_energy || conv || iter + 1 == info_->maxiter();
        if (need_civec) {
          if (fused_rm && !every_iter_energy) {
            if (use_ws && conv)
              amplitude->data(i) = solver->take_civec_and_release(
                  [&](std::shared_ptr<const MultiTensor_<double>> m) { ws.release_multitensor(std::move(m)); });
            else
              amplitude->data(i) = solver->take_civec();
          } else {
            amplitude->data(i) = solver->civec();
          }
          if (conv || iter + 1 == info_->maxiter())
            unscale_and_shift_solution();
        }
        t6 = iter_profile ? now_sec() : 0.0;

        if (every_iter_energy || conv || iter + 1 == info_->maxiter()) {
          energy_out = amplitude->print_convergence(source, residual, i, iter, error, stimer.tick(), &log_out);
        } else {
          log_out << setw(8) << iter << setw(93) << "" << setw(11) << setprecision(7) << error
                  << setw(7) << setprecision(2) << stimer.tick() << endl;
        }
        t6_pc = iter_profile ? now_sec() : 0.0;

        if (!conv && iter + 1 < info_->maxiter()) {
          if (fused_rm) {
            if (!amplitude->data(i)) {
              amplitude->data(i) = solver->take_recycled_or_empty();
              if (!amplitude->data(i) && use_ws)
                amplitude->data(i) = ws.acquire_matching(*solver_rhs, /*zero_it=*/false);
              if (!amplitude->data(i))
                amplitude->data(i) = solver->take_recycled_or_clone(*solver_rhs, /*zero_it=*/false);
            }
            amplitude->update_overwrite(residual, i);
          } else {
            amplitude->data(i)->zero();
            amplitude->update(residual, i);
          }
        }
        t6_upd = iter_profile ? now_sec() : 0.0;
      }
      if (conv) {
        if (save_projected_diag) {
          shared_ptr<MultiTensor_<double>> d;
          if (use_ws && residual->data(i) && residual->data(i).use_count() == 1)
            d = residual->detach_state_data(i);
          else
            d = residual->data(i)->copy();
          d->ax_plus_y(-shift2, amplitude->data(i));
          saved_diag[i] = std::move(d);
        }
      }
      const double t6_sd = iter_profile ? now_sec() : 0.0;
      state_conv[i] = conv ? 1 : 0;
      // P1-7: finalize redundant amplitude from the last variational civec both on convergence
      // and on the final iteration when nonconverged (convergence_throw=false).
      if (conv || iter + 1 == info_->maxiter()) {
        if (state_use_a1)
          a1_ctx.release_workspace();
        t[i] = fuse_red_b05
            ? amplitude->scale_and_transform_to_redundant_reuse(i, 1.0, std::move(t[i]))
            : (fused_rm ? amplitude->transform_to_redundant_reuse(i, std::move(t[i]))
                        : amplitude->transform_to_redundant(i));
        if (state_use_a1 && (check_orth_residual ||
            (conv && opt_cfg.orth_residual_verify && a1_ctx.max_ovlp_cond() > opt_cfg.orth_residual_verify_cond)))
          verify_full_v2_residual(/*is_schur_end=*/false);
        if (iter_profile) {
          const double t7 = now_sec();
          prof.pt_zero_norm += t1 - t0;
          prof.pt_to_red += t2_ts - t1;
          prof.pt_to_orth += t4 - t3;
          prof.pt_shift += t5 - t4;
          prof.pt_solver += t6 - t5;
          prof.pt_update += t7 - t6;
          prof.pt_print_conv += t6_pc - t6;
          prof.pt_upd_only += t6_upd - t6_pc;
          prof.pt_save_diag += t6_sd - t6_upd;
          prof.pt_final_red += t7 - t6_sd;
        }
        break;
      }
      if (iter_profile) {
        const double t7 = now_sec();
        prof.pt_zero_norm += t1 - t0;
        prof.pt_to_red += t2_ts - t1;
        prof.pt_to_orth += t4 - t3;
        prof.pt_shift += t5 - t4;
        prof.pt_solver += t6 - t5;
        prof.pt_update += t7 - t6;
        prof.pt_print_conv += t6_pc - t6;
        prof.pt_upd_only += t6_upd - t6_pc;
        prof.pt_save_diag += t6_sd - t6_upd;
      }
    }
    if (!zero_iter_done && !conv && info_->maxiter() == 0 && amplitude->data(i)) {
      t[i] = fuse_red_b05
          ? amplitude->scale_and_transform_to_redundant_reuse(i, 1.0, std::move(t[i]))
          : (fused_rm ? amplitude->transform_to_redundant_reuse(i, std::move(t[i]))
                      : amplitude->transform_to_redundant(i));
    }
    if (use_ws) {
      if (solver) {
        solver->release_all_to([&](std::shared_ptr<const MultiTensor_<double>> m) {
          ws.release_multitensor(std::move(m));
        });
        solver.reset();
      }
      solver_rhs.reset();
      rhs_mt.reset();
      if (x0_shift) ws.release_multitensor(std::move(x0_shift));
      if (r0_shift) ws.release_multitensor(std::move(r0_shift));
      if (schur_source) ws.release_multitensor(std::move(schur_source));
      ws.release_multitensor(source->detach_state_data(i));
      ws.release_multitensor(residual->detach_state_data(i));
      obj.t2.reset();
      obj.r.reset();
    } else if (mem_opt) {
      solver.reset();
      solver_rhs.reset();
      rhs_mt.reset();
      x0_shift.reset();
      r0_shift.reset();
      schur_source.reset();
      source->release_state_data(i);
      residual->release_state_data(i);
      obj.t2.reset();
      obj.r.reset();
    }
    if (i+1 != nstates_) log_out << endl;
    conv_out = conv;
  };

  StateProfile total_prof;
  if (pt2_sched.outer_teams > 1) {
    vector<string> state_logs(nstates_);
    vector<StateProfile> state_profs(nstates_);
    vector<uint8_t> state_ok(nstates_, 0);
    const auto cout_flags = cout.flags();
    ::bagel::thread_budget::ParallelExceptionSlot exc;
    ::bagel::thread_budget::ScopedNestedBudget nested(pt2_sched.outer_teams, pt2_sched.inner_threads);
#ifdef _OPENMP
    #pragma omp parallel num_threads(pt2_sched.outer_teams) proc_bind(spread)
#endif
    {
      ::bagel::thread_budget::ScopedWorkerBudget wb(pt2_sched.inner_threads);
      std::unique_ptr<CASPT2> worker;
      std::unique_ptr<bagel::SMITH::CASPT2::SolverWorkspace> worker_ws;
      exc.run([&]() {
        worker.reset(new CASPT2(*this, StateWorkerTag{}));
        worker_ws.reset(new bagel::SMITH::CASPT2::SolverWorkspace(eff_subspace));
      });
      shared_ptr<MultiTensor_<double>> worker_shared_work;
#ifdef _OPENMP
      #pragma omp barrier
      #pragma omp for schedule(dynamic, 1)
#endif
      for (int i = 0; i < nstates_; ++i) {
        if (exc.has_exception() || !worker || !worker_ws) continue;
        exc.run([&]() {
          std::ostringstream oss;
          oss.flags(cout_flags);
          Timer stimer;
          bool ok = false;
          solve_one_state(*worker, *worker_ws, worker_shared_work, i, oss, stimer, state_profs[i], solved_energy[i], ok);
          state_ok[i] = ok ? 1 : 0;
          state_logs[i] = oss.str();
        });
      }
    }
    exc.rethrow_if_any();
    for (int i = 0; i < nstates_; ++i) {
      cout << state_logs[i];
      converged &= (state_ok[i] != 0);
      if (iter_profile) total_prof.add_from(state_profs[i]);
    }
  } else {
    bagel::SMITH::CASPT2::SolverWorkspace ws(eff_subspace);
    shared_ptr<MultiTensor_<double>> shared_work;
    for (int i = 0; i != nstates_; ++i) {
      bool ok = false;
      solve_one_state(*this, ws, shared_work, i, cout, mtimer, total_prof, solved_energy[i], ok);
      converged &= ok;
    }
    shared_work.reset();
  }
  if (opt_cfg.memory_residency != "off" && eff_ortho_bytes >= 64ull * 1024 * 1024) {
    const auto post_plan = ::bagel::thread_budget::query_residency_plan(
        res_scratch_dir, ::bagel::smith_opt::residency_limit_bytes(opt_cfg), /*force_refresh=*/true);
    if (post_plan.tight)
      ::bagel::rma_scratch::trim_idle(0);
  }
  energy_ = std::move(solved_energy);
  if (iter_profile) {
    const double tot = total_prof.pt_zero_norm + total_prof.pt_to_red + total_prof.pt_make_q
                     + total_prof.pt_exec_q + total_prof.pt_diag + total_prof.pt_to_orth
                     + total_prof.pt_shift + total_prof.pt_solver + total_prof.pt_update;
    std::clog << std::fixed << std::setprecision(3)
              << "CASPT2_ITER_PROFILE iters=" << total_prof.pt_iters << " total=" << tot << "s"
              << " zero_norm=" << total_prof.pt_zero_norm
              << " to_red=" << total_prof.pt_to_red
              << " make_q=" << total_prof.pt_make_q
              << " exec_q=" << total_prof.pt_exec_q
              << " diag=" << total_prof.pt_diag
              << " to_orth=" << total_prof.pt_to_orth
              << " shift=" << total_prof.pt_shift
              << " solver=" << total_prof.pt_solver
              << " update_print=" << total_prof.pt_update
              << " recycle_seeded=" << total_prof.pt_recycle_seeded
              << " recycle_zero=" << total_prof.pt_recycle_zero_iter << std::endl;
    std::clog << std::fixed << std::setprecision(3)
              << "CASPT2_ITER_DETAIL tag=" << (t_orthogonal_ ? "lambda_ortho" : "energy_ortho")
              << " sol_project=" << total_prof.pt_sol_proj
              << " sol_small=" << total_prof.pt_sol_small
              << " sol_combine=" << total_prof.pt_sol_comb
              << " sol_alloc=" << total_prof.pt_sol_alloc
              << " update=" << total_prof.pt_upd_only
              << " print_conv=" << total_prof.pt_print_conv
              << " final_red=" << total_prof.pt_final_red
              << " save_diag=" << total_prof.pt_save_diag << std::endl;
    std::clog << std::fixed << std::setprecision(3)
              << "CASPT2_PHASE_PROFILE tag=" << (t_orthogonal_ ? "lambda_ortho" : "energy_ortho")
              << " ortho_construct=" << (to1 - to0)
              << " init_src_orth=" << total_prof.pt_init_src_orth
              << " init_update=" << total_prof.pt_init_upd << std::endl;
  }
  if (save_projected_diag || (capture_energy_krylov && converged)) {
    store_projected_diag(
        amplitude,
        (save_projected_diag && converged) ? std::move(saved_diag) : std::vector<std::shared_ptr<MultiTensor_<double>>>{},
        std::move(state_conv),
        op_fp,
        (capture_energy_krylov && converged) ? std::move(saved_krylov) : std::vector<StateKrylovCache>{});
  }
  print_iteration(!converged);
  return make_tuple(amplitude, t);
}


void CASPT2::CASPT2::solve_dm(const int istate, const int jstate) {
  {
    MSCASPT2::MSCASPT2 ms(*this);
    ms.solve_dm(istate, jstate);
    vden1_ = ms.vden1();
  }
}


void CASPT2::CASPT2::clear_lambda_batch_cache() {
  if (lambda_batch_cache_) {
    std::lock_guard<std::mutex> lk(lambda_batch_cache_->mtx);
    lambda_batch_cache_->entries.clear();
  }
  lambda_batch_cache_.reset();
}


void CASPT2::CASPT2::precompute_lambda_batch(const std::vector<std::pair<int, int>>& targets) {
  clear_lambda_batch_cache();

  const auto& opt_cfg = ::bagel::smith_opt::active_config();
  if (opt_cfg.lambda_batch == "off" || targets.size() < 2) return;
  const bool check_batch = (opt_cfg.lambda_batch == "check");
  if (!check_batch && opt_cfg.lambda_batch != "on" &&
      (opt_cfg.orth_residual == "check" || opt_cfg.aibj_schur == "check"))
    return;

  if (!info_ || !info_->grad() || !info_->do_ms() || nstates_ <= 1) return;
  if (!info_->sssr() || !info_->orthogonal_basis() || !info_->shift_imag() || info_->shift() == 0.0) return;
  if (!mpi__ || mpi__->size() != 1 || opt_cfg.smith_iter_energy || info_->maxiter() <= 0) return;
  if (!t_orthogonal_ || !heff_ || !denom_ || !f1_ || !h1_ || !v2_) return;
  if (opt_cfg.orth_residual == "off" || !opt_cfg.local_rma || auto_rt::pt2_denom_mode() < 2) return;
  if (!mixed_lambda_source(*info_, nstates_) || !projected_residual_enabled(*info_)) return;
  if (closed_.size() <= 0 || active_.size() <= 0 || static_cast<size_t>(active_.size()) > 16 || virt_.size() <= 0)
    return;

  std::vector<std::pair<int, int>> uniq_targets;
  std::map<std::pair<int, int>, int> target_counts;
  for (size_t idx = 0; idx < targets.size(); ++idx) {
    const int tj = targets[idx].first;
    const int ti = targets[idx].second;
    if (tj < 0 || tj >= nstates_ || ti < 0 || ti >= nstates_) continue;
    const std::pair<int, int> key(std::min(tj, ti), std::max(tj, ti));
    auto it = target_counts.find(key);
    if (it == target_counts.end()) {
      target_counts.emplace(key, 1);
      uniq_targets.push_back(key);
    } else {
      ++it->second;
    }
  }
  const size_t K = uniq_targets.size();
  if (K < 2) return;

  auto cached_diag = lookup_projected_diag(t_orthogonal_.get());
  if (static_cast<int>(cached_diag.size()) != nstates_) return;
  for (int l = 0; l < nstates_; ++l) {
    if (!cached_diag[l] || !t_orthogonal_->data(l)) return;
    if (!::bagel::smith_opt::multitensor_windows_are_local(cached_diag[l]) ||
        !::bagel::smith_opt::multitensor_windows_are_local(t_orthogonal_->data(l)))
      return;
  }

  const bool shared_local_batch =
      ::bagel::smith_opt::tensor_window_is_local(h1_) &&
      ::bagel::smith_opt::tensor_window_is_local(f1_) &&
      ::bagel::smith_opt::tensor_window_is_local(v2_) &&
      ::bagel::smith_opt::tensor_map_windows_are_local(rdm0all_) &&
      ::bagel::smith_opt::tensor_map_windows_are_local(rdm1all_) &&
      ::bagel::smith_opt::tensor_map_windows_are_local(rdm2all_) &&
      ::bagel::smith_opt::tensor_map_windows_are_local(rdm3all_);
  if (!shared_local_batch) return;

  auto dv_all = t_orthogonal_->denom_view();
  if (!dv_all) return;

  const size_t ortho_elems = dv_all->total_elements(0);
  size_t aibj_elems = 0;
  {
    const auto& asec = dv_all->sector(0, bagel::SMITH::CASPT2::DenominatorView::SEC_AIBJ);
    if (!asec.empty_dummy) aibj_elems = asec.total_size;
  }
  const double aibj_pct = (ortho_elems > 0)
      ? (100.0 * static_cast<double>(aibj_elems) / static_cast<double>(ortho_elems)) : 0.0;
  const size_t aibj_bytes = aibj_elems * sizeof(double);
  const size_t full_ortho_bytes = ortho_elems * sizeof(double);
  auto diag_fock_schur = (opt_cfg.aibj_schur != "off")
      ? dagopt::inspect_diag_fock(f1_, closed_, virt_) : nullptr;
  const bool aibj_schur_size_ok = (opt_cfg.aibj_schur == "auto")
      ? (aibj_elems >= opt_cfg.aibj_schur_min_elems && ortho_elems > 0 &&
         (aibj_pct >= opt_cfg.aibj_schur_min_pct ||
          (aibj_bytes >= 32ull * 1024 * 1024 && aibj_pct >= 10.0)))
      : (aibj_elems > 0);
  const bool use_aibj_schur =
      opt_cfg.aibj_schur != "off" && static_cast<bool>(diag_fock_schur) &&
      diag_fock_schur->is_diagonal && aibj_schur_size_ok;
  const size_t eff_ortho_elems =
      (use_aibj_schur && ortho_elems > aibj_elems) ? (ortho_elems - aibj_elems) : ortho_elems;
  const size_t eff_ortho_bytes = eff_ortho_elems * sizeof(double);
  if (eff_ortho_bytes == 0 || full_ortho_bytes == 0) return;

  int max_block_sub = std::max<int>(
      info_->davidson_subspace(),
      std::min<int>(32, static_cast<int>(K) * 8));
  const size_t cache_out_bytes = K * static_cast<size_t>(nstates_) * full_ortho_bytes;
  const size_t a1_ws_bytes = bagel::SMITH::CASPT2::OrthogonalResidualContext::estimate_workspace_bytes(
      static_cast<size_t>(closed_.size()),
      static_cast<size_t>(active_.size()),
      static_cast<size_t>(virt_.size()));
  const size_t multi_ws_bytes = std::min<size_t>(K, 4) * a1_ws_bytes;
  const size_t base_worker_bytes =
      (3 * K + 2) * eff_ortho_bytes + multi_ws_bytes + (use_aibj_schur ? aibj_bytes : 0);
  const std::string res_scratch_dir =
      opt_cfg.rma_scratch_enabled ? opt_cfg.rma_scratch_dir : std::string();
  ::bagel::thread_budget::ResidencyPlan res_plan;
  if (opt_cfg.memory_residency != "off") {
    res_plan = ::bagel::thread_budget::query_residency_plan(
        res_scratch_dir, ::bagel::smith_opt::residency_limit_bytes(opt_cfg),
        /*force_refresh=*/(full_ortho_bytes >= 64ull * 1024 * 1024));
    if (res_plan.hard_limit_bytes > 0) {
      const size_t one_worker_full = base_worker_bytes + 2 * static_cast<size_t>(max_block_sub) * eff_ortho_bytes;
      if (cache_out_bytes + one_worker_full > (res_plan.headroom_bytes * 4) / 5) {
        ::bagel::rma_scratch::trim_idle(0);
        res_plan = ::bagel::thread_budget::query_residency_plan(
            res_scratch_dir, ::bagel::smith_opt::residency_limit_bytes(opt_cfg),
            /*force_refresh=*/true);
      }
      const size_t safe_budget = (res_plan.headroom_bytes * 4) / 5;
      const int min_sub = std::max<int>(8, static_cast<int>(K) + 2);
      if (cache_out_bytes + base_worker_bytes + 2 * static_cast<size_t>(min_sub) * eff_ortho_bytes > safe_budget) {
        if (opt_cfg.lambda_batch == "auto") {
          cout << "    * CASPT2 lambda_batch skipped (auto residency guard: cache="
               << (cache_out_bytes >> 20) << " MiB, headroom=" << (res_plan.headroom_bytes >> 20)
               << " MiB)" << endl;
          return;
        }
        max_block_sub = min_sub;
      } else {
        const size_t avail_sub = safe_budget - cache_out_bytes - base_worker_bytes;
        const size_t fit_sub = avail_sub / (2 * eff_ortho_bytes);
        max_block_sub = static_cast<int>(std::max<size_t>(
            static_cast<size_t>(min_sub),
            std::min<size_t>(static_cast<size_t>(max_block_sub), fit_sub)));
      }
    }
  }

  const size_t batch_worker_bytes =
      base_worker_bytes + 2 * static_cast<size_t>(max_block_sub) * eff_ortho_bytes;
  const bool can_state_par =
      ::bagel::smith_opt::can_parallel_smith_states(opt_cfg, shared_local_batch, nstates_);
  size_t batch_budget_bytes = ::bagel::smith_opt::state_memory_budget_bytes(
      opt_cfg, ::bagel::smith_opt::StateMemoryPhase::PT2Solver, batch_worker_bytes);
  if (opt_cfg.memory_residency != "off" && res_plan.hard_limit_bytes > 0) {
    const size_t rem_res = (res_plan.headroom_bytes > cache_out_bytes)
        ? (res_plan.headroom_bytes - cache_out_bytes) : 0;
    batch_budget_bytes = std::min<size_t>(batch_budget_bytes, rem_res);
  }
  const auto batch_sched = can_state_par
      ? ::bagel::thread_budget::choose_state_schedule(
            nstates_, ::bagel::thread_budget::total_threads(),
            batch_worker_bytes, batch_budget_bytes,
            opt_cfg.state_teams, opt_cfg.state_inner_threads)
      : ::bagel::thread_budget::StateSchedule{1, ::bagel::thread_budget::total_threads()};

  const double t_batch0 = steady_now_sec();
  const double shift2 = info_->shift() * info_->shift();
  const OperatorFingerprint op_fp{nstates_, info_->sssr(), info_->shift_imag(), info_->shift(), e0all_};

  using Denominators = Orthogonal_Basis::SolverDenominators;
  std::vector<std::shared_ptr<Orthogonal_Basis>> l_orths(K);
  for (size_t k = 0; k < K; ++k) {
    l_orths[k] = std::make_shared<Orthogonal_Basis>(
        *t_orthogonal_, /*clone=*/true, /*residual=*/false, Denominators::share_read_only_deferred);
  }
  auto src_ob = std::make_shared<Orthogonal_Basis>(
      *t_orthogonal_, /*clone=*/true, /*residual=*/true, Denominators::share_read_only_deferred);

  const auto make_fast_lam_sourceq = [](CASPT2& obj, const bool reset, const bool diagonal) -> shared_ptr<Queue> {
    if (::bagel::SMITH::auto_rt::auto_codegen_v2_enabled() && mpi__->size() == 1 &&
        obj.s && obj.h1_ && obj.v2_ && obj.s->storage_window().is_local_storage()) {
      array<shared_ptr<const IndexRange>, 3> pindex = {{obj.rclosed_, obj.ractive_, obj.rvirt_}};
      auto resolve_gamma = [&obj](int gid) -> std::shared_ptr<Tensor> {
        std::shared_ptr<Tensor> raw;
        switch (gid) {
          case 6:   raw = obj.Gamma6_();   break;
          case 7:   raw = obj.Gamma7_();   break;
          case 16:  raw = obj.Gamma16_();  break;
          case 29:  raw = obj.Gamma29_();  break;
          case 32:  raw = obj.Gamma32_();  break;
          case 35:  raw = obj.Gamma35_();  break;
          case 38:  raw = obj.Gamma38_();  break;
          case 57:  raw = obj.Gamma57_();  break;
          case 59:  raw = obj.Gamma59_();  break;
          case 60:  raw = obj.Gamma60_();  break;
          case 92:  raw = obj.Gamma92_();  break;
          case 105: raw = obj.Gamma105_(); break;
          default:  return nullptr;
        }
        return ::bagel::SMITH::auto_rt::materialize_future(raw);
      };
      std::map<std::string, std::shared_ptr<Tensor>> tmap{{"s", obj.s}, {"h1", obj.h1_}, {"v2", obj.v2_}};
      return ::bagel::SMITH::v2_gen::build_auto_v2_caspt2_sourceq_general<std::shared_ptr<Queue>>(
          reset, diagonal, obj.e0_, pindex, tmap, resolve_gamma, nullptr, false);
    }
    return obj.make_sourceq(reset, diagonal);
  };

  auto alloc_zero_mt = [](Orthogonal_Basis& ob, const int st, const bool include_aibj) {
    auto mt = std::make_shared<MultiTensor_<double>>(Excitations::total);
    const int lim = include_aibj ? static_cast<int>(Excitations::total) : static_cast<int>(Excitations::aibj);
    for (int iext = 0; iext < lim; ++iext)
      mt->at(iext) = ob.alloc_sector_tensor(iext, st);
    parallel_zero_multitensor(*mt);
    return mt;
  };

  std::vector<uint8_t> state_ok(nstates_, 0);
  std::vector<size_t> state_op_calls(nstates_, 0);
  std::vector<size_t> state_spectators(nstates_, 0);
  std::vector<size_t> state_zero_iters(nstates_, 0);
  std::vector<std::string> state_logs(nstates_);

  auto solve_state_batch = [&](CASPT2& obj, const int l, std::ostream& log_out) {
    // 1. Identify active targets vs exact spectator zero-weight targets
    std::vector<size_t> active_targets;
    std::vector<double> w_diag;
    active_targets.reserve(K);
    w_diag.reserve(K);
    for (size_t k = 0; k < K; ++k) {
      const double u = (*heff_)(l, uniq_targets[k].first);
      const double v = (*heff_)(l, uniq_targets[k].second);
      if (std::max(std::abs(u), std::abs(v)) < 1.0e-14) {
        l_orths[k]->attach_state_data(l, alloc_zero_mt(*l_orths[k], l, /*include_aibj=*/true));
        ++state_spectators[l];
      } else {
        active_targets.push_back(k);
        w_diag.push_back(2.0 * u * v);
      }
    }
    const size_t n_act = active_targets.size();
    if (n_act == 0) {
      state_ok[l] = 1;
      return;
    }

    // 2. Initialize exact pure-orthogonal operator context ONCE for state l
    obj.e0_ = e0all_[l];
    obj.set_rdm(l, l);
    double e0loc_sum = 0.0;
    for (const auto& i1 : obj.active_) {
      for (const auto& i0 : obj.active_) {
        if (obj.f1_->is_local(i0, i1)) {
          unique_ptr<double[]> fdata = obj.f1_->get_block(i0, i1);
          unique_ptr<double[]> rdata = obj.rdm1_->get_block(i0, i1);
          e0loc_sum += blas::dot_product_noconj(fdata.get(), i0.size() * i1.size(), rdata.get());
        }
      }
    }
    const double e0loc_diag = e0loc_sum - e0all_[l];

    bool state_use_schur = false;
    if (use_aibj_schur) {
      double min_add = shift2 - 0.25 * e0loc_diag * e0loc_diag;
      if (min_add <= 1.0e-8) {
        double max_c = -1.0e300, min_c = 1.0e300;
        for (const auto& cb : closed_)
          for (int q = 0; q < cb.size(); ++q) {
            const double e = eig_[cb.offset() + q];
            if (e > max_c) max_c = e;
            if (e < min_c) min_c = e;
          }
        double max_v = -1.0e300, min_v = 1.0e300;
        for (const auto& vb : virt_)
          for (int q = 0; q < vb.size(); ++q) {
            const double e = eig_[vb.offset() + q];
            if (e > max_v) max_v = e;
            if (e < min_v) min_v = e;
          }
        const double d_lo = 2.0 * (min_v - max_c);
        const double d_hi = 2.0 * (max_v - min_c);
        const double d_vtx = std::min(d_hi, std::max(d_lo, -0.5 * e0loc_diag));
        min_add = d_vtx * (d_vtx + e0loc_diag) + shift2;
      }
      state_use_schur = std::isfinite(min_add) && (min_add > 1.0e-8);
    }

    bagel::SMITH::CASPT2::OrthogonalResidualContext a1_ctx;
    if (!obj.rdm1_ || !obj.rdm2_ || !obj.rdm3_ ||
        !a1_ctx.init(l, *obj.f1_, *obj.rdm1_, *obj.rdm2_, *obj.rdm3_,
                     *denom_, *dv_all, closed_, active_, virt_,
                     e0loc_diag, shift2)) {
      state_ok[l] = 0;
      return;
    }
    if (!check_batch && opt_cfg.orth_residual_verify &&
        a1_ctx.max_ovlp_cond() > opt_cfg.orth_residual_verify_cond) {
      state_ok[l] = 0;
      return;
    }
    // In auto mode, when overlap conditioning is extreme relative to a loose solver threshold
    // (cond(S) * thresh > 100, e.g. cond > 1e10 at thresh = 1e-8), fall back to sequential LinearRM
    // so trajectory-dependent truncation error matches single-RHS BAGEL; "on"/"check" still run batched.
    if (opt_cfg.lambda_batch == "auto" &&
        a1_ctx.max_ovlp_cond() * info_->thresh() > 1.0e2) {
      state_ok[l] = 0;
      return;
    }

    const Tensor_<double>* ref_d_ten = cached_diag[l]->at(Excitations::aibj)
        ? cached_diag[l]->at(Excitations::aibj).get()
        : (t_orthogonal_->data(l)->at(Excitations::aibj)
               ? t_orthogonal_->data(l)->at(Excitations::aibj).get()
               : nullptr);
    const double ref_d_scale = cached_diag[l]->at(Excitations::aibj) ? 1.0 : (-shift2);
    if (state_use_schur && !ref_d_ten) {
      state_ok[l] = 0;
      return;
    }

    // 3. Build orthogonal sources for all active targets (7-sector if Schur, 8-sector otherwise)
    std::vector<std::shared_ptr<MultiTensor_<double>>> rhs(n_act);
    {
      auto s_red_buf = make_residual_no_aibj(*obj.v2_, obj.closed_, obj.active_, obj.virt_);
      if (!s_red_buf) s_red_buf = obj.init_residual();
      auto s_red_mt = std::make_shared<MultiTensor>(nstates_);
      s_red_mt->at(l) = s_red_buf;
      bool s_red_is_fresh = true;

      for (size_t a = 0; a < n_act; ++a) {
        const size_t k = active_targets[a];
        const int tj = uniq_targets[k].first;
        const int ti = uniq_targets[k].second;
        const double u = (*heff_)(l, tj);
        const double v = (*heff_)(l, ti);

        auto mixed1 = obj.rdm1all_->at(l, l)->clone();
        auto mixed2 = obj.rdm2all_->at(l, l)->clone();
        auto mixed3 = obj.rdm3all_->at(l, l)->clone();
        bool any_offdiag = false;
        for (int nst = 0; nst < nstates_; ++nst) {
          if (nst == l) continue;
          const double w = 0.5 * (u * (*heff_)(nst, ti) + v * (*heff_)(nst, tj));
          if (w == 0.0) continue;
          any_offdiag = true;
          obj.set_rdm(l, nst);
          mixed1->ax_plus_y(w, obj.rdm1_);
          mixed2->ax_plus_y(w, obj.rdm2_);
          mixed3->ax_plus_y(w, obj.rdm3_);
        }

        auto r_mt = alloc_zero_mt(*src_ob, l, /*include_aibj=*/!state_use_schur);
        if (any_offdiag) {
          obj.s = s_red_buf;
          swap(obj.rdm1_, mixed1);
          swap(obj.rdm2_, mixed2);
          swap(obj.rdm3_, mixed3);
          auto queue = make_fast_lam_sourceq(obj, /*reset=*/!s_red_is_fresh, /*diagonal=*/false);
          s_red_is_fresh = false;
          while (!queue->done())
            queue->next_compute();
          swap(obj.rdm1_, mixed1);
          swap(obj.rdm2_, mixed2);
          swap(obj.rdm3_, mixed3);
          obj.s.reset();
          src_ob->attach_state_data(l, std::move(r_mt));
          src_ob->transform_to_orthogonal(s_red_mt, l);
          r_mt = src_ob->detach_state_data(l);
        }
        if (w_diag[a] != 0.0) {
          mt_axpy_parallel(w_diag[a], *cached_diag[l], *r_mt);
          if (!state_use_schur && !cached_diag[l]->at(Excitations::aibj) &&
              ref_d_ten && r_mt->at(Excitations::aibj)) {
            tensor_axpy_parallel(-shift2 * w_diag[a], *ref_d_ten, *r_mt->at(Excitations::aibj));
          }
        }
        a1_ctx.zero_nullspace_mt(*r_mt);
        rhs[a] = std::move(r_mt);
      }
      obj.s.reset();
    }

    // 4. Shared Schur RHS correction ONCE per state across all K targets:
    //    b_D^(l,a) = (w_diag[a] * ref_d_scale) * ref_d_ten => ONE eval_schur_corr_from_bd!
    if (state_use_schur) {
      bool any_w_diag = false;
      for (size_t a = 0; a < n_act; ++a) {
        if (w_diag[a] != 0.0) { any_w_diag = true; break; }
      }
      if (any_w_diag) {
        auto schur_corr_base = alloc_zero_mt(*src_ob, l, /*include_aibj=*/false);
        a1_ctx.eval_schur_corr_from_bd(*ref_d_ten, *schur_corr_base);
        for (size_t a = 0; a < n_act; ++a) {
          if (w_diag[a] != 0.0)
            mt_axpy_parallel(w_diag[a] * ref_d_scale, *schur_corr_base, *rhs[a]);
        }
      }
    }

    const size_t full_ortho_size = t_orthogonal_->data(l)->size();
    const double full_scale = std::pow(static_cast<double>(full_ortho_size), 0.25);
    double conv_thresh = (state_use_schur && info_->grad())
        ? std::min(info_->thresh(), std::max(1.0e-13, 0.1 * info_->thresh()))
        : info_->thresh();
    if (check_batch)
      conv_thresh = std::min(conv_thresh, 1.0e-12);

    // 5. Initialize cycle iterates x[a], base residuals r0[a], current residuals r[a],
    //    and seed from PT2_E StateKrylovCache
    bagel::SMITH::CASPT2::SolverWorkspace ws(max_block_sub);
    std::vector<std::shared_ptr<MultiTensor_<double>>> x(n_act);
    std::vector<std::shared_ptr<MultiTensor_<double>>> r0(n_act);
    std::vector<std::shared_ptr<MultiTensor_<double>>> r(n_act);
    std::vector<uint8_t> converged(n_act, 0);

    ScopedKrylovRestore krylov_guard;
    if (opt_cfg.lambda_recycle && opt_cfg.lambda_recycle_max_vecs > 0)
      krylov_guard.engage(t_orthogonal_.get(), &op_fp, l, state_use_schur);

    for (size_t a = 0; a < n_act; ++a) {
      if (rhs[a]->rms() < 1.0e-15) {
        x[a] = alloc_zero_mt(*l_orths[active_targets[a]], l, /*include_aibj=*/!state_use_schur);
        converged[a] = 1;
        ++state_zero_iters[l];
        continue;
      }
      bool seeded = false;
      if (krylov_guard.active && !krylov_guard.cache.pairs.empty() &&
          mt_same_layout(*krylov_guard.cache.pairs[0].w, *rhs[a])) {
        std::vector<double> y;
        double g_norm2 = 0.0;
        mt_project_rhs(krylov_guard.cache.pairs, *rhs[a], y, g_norm2);
        double proj_norm2 = 0.0;
        for (size_t j = 0; j < y.size(); ++j) proj_norm2 += y[j] * y[j];
        if (g_norm2 > 0.0 && proj_norm2 >= 0.25 * g_norm2) {
          auto x0_c = ws.acquire_matching(*rhs[a], /*zero_it=*/false);
          auto r0_c = ws.acquire_matching(*rhs[a], /*zero_it=*/false);
          const double r0_norm = mt_linear_combine_uw_and_add_rhs(
              krylov_guard.cache.pairs, y, *rhs[a], *x0_c, *r0_c);
          const double init_err = r0_norm / full_scale;
          const double g_norm = std::sqrt(g_norm2);
          const double safe_tol = 0.05 * conv_thresh * full_scale;
          const bool safe_zero_iter = std::isfinite(r0_norm) &&
              (init_err < 0.25 * conv_thresh) &&
              (krylov_guard.cache.max_cond < 1.0e4) &&
              (krylov_guard.cache.max_cond * 1.0e-13 * g_norm < safe_tol);
          const bool safe_shift = std::isfinite(r0_norm) && (r0_norm > 1.0e-30) &&
              (krylov_guard.cache.max_cond * 1.0e-14 * g_norm < safe_tol);
          if (safe_zero_iter) {
            x[a] = std::move(x0_c);
            ws.release_multitensor(std::move(r0_c));
            converged[a] = 1;
            seeded = true;
            ++state_zero_iters[l];
          } else if (safe_shift) {
            x[a] = std::move(x0_c);
            r[a] = ws.acquire_matching(*rhs[a], /*zero_it=*/false);
            mt_copy_parallel(*r0_c, *r[a]);
            r0[a] = std::move(r0_c);
            seeded = true;
          } else {
            ws.release_multitensor(std::move(x0_c));
            ws.release_multitensor(std::move(r0_c));
          }
        }
      }
      if (!seeded) {
        x[a] = ws.acquire_matching(*rhs[a], /*zero_it=*/true);
        r0[a] = rhs[a];
        r[a] = ws.acquire_matching(*rhs[a], /*zero_it=*/false);
        mt_copy_parallel(*rhs[a], *r[a]);
      }
    }

    // 6. Exact Shared-Subspace Block-LinearRM:
    //    Maintains strictly orthonormal C (C^T C = I) and UNMODIFIED Sigma = M_l C (1-ULP exact,
    //    zero recursive MGS drift in Sigma!), solving symmetric G * alpha = -Sigma^T r0 via dsyev_.
    const size_t ldG = static_cast<size_t>(max_block_sub);
    std::vector<std::shared_ptr<MultiTensor_<double>>> C_basis, Sigma_basis;
    C_basis.reserve(ldG);
    Sigma_basis.reserve(ldG);
    std::vector<double> G_mat(ldG * ldG, 0.0);
    std::vector<double> H_mat(ldG * n_act, 0.0);
    std::vector<std::vector<double>> last_alpha(n_act);
    bool op_audited = false;

    auto release_subspace = [&]() {
      for (size_t j = 0; j < C_basis.size(); ++j) ws.release_multitensor(std::move(C_basis[j]));
      for (size_t j = 0; j < Sigma_basis.size(); ++j) ws.release_multitensor(std::move(Sigma_basis[j]));
      C_basis.clear();
      Sigma_basis.clear();
      std::fill(G_mat.begin(), G_mat.end(), 0.0);
      std::fill(H_mat.begin(), H_mat.end(), 0.0);
      for (size_t a = 0; a < n_act; ++a) last_alpha[a].clear();
    };

    auto audit_multi_rhs_op = [&](const std::vector<MultiTensor_<double>*>& xin,
                                  const std::vector<MultiTensor_<double>*>& yout) {
      double max_op_diff = 0.0;
      double max_op_ref = 0.0;
      auto y_ref = ws.acquire_matching(*yout[0], /*zero_it=*/false);
      const int nsec_chk = state_use_schur ? 7 : 8;
      for (size_t c = 0; c < xin.size(); ++c) {
        a1_ctx.apply(*xin[c], *y_ref, state_use_schur, 1.0);
        double ref_c = 0.0;
        const double d_c = mt_max_abs_diff(*yout[c], *y_ref, ref_c, nsec_chk);
        if (d_c > max_op_diff) max_op_diff = d_c;
        if (ref_c > max_op_ref) max_op_ref = ref_c;
      }
      ws.release_multitensor(std::move(y_ref));
      const double op_tol = 1.0e-12 * std::max(1.0, max_op_ref);
      const auto saved_flags = log_out.flags();
      const auto saved_prec = log_out.precision();
      log_out << "    * LAMBDA_BATCH_OP_CHECK state=" << l << " nrhs=" << xin.size()
              << " schur=" << (state_use_schur ? 1 : 0)
              << " max_diff=" << scientific << setprecision(3) << max_op_diff
              << " tol=" << op_tol
              << (std::isfinite(max_op_diff) && max_op_diff < op_tol ? " PASS" : " FAIL")
              << endl;
      log_out.flags(saved_flags);
      log_out.precision(saved_prec);
      if (!std::isfinite(max_op_diff) || max_op_diff >= op_tol) {
        std::ostringstream oss;
        oss << "LAMBDA_BATCH_OP_CHECK failed (state=" << l << ", nrhs=" << xin.size()
            << "): max_diff=" << max_op_diff << " >= tol=" << op_tol;
        throw std::runtime_error(oss.str());
      }
      op_audited = true;
    };

    auto refresh_true_residuals_to_r0 = [&](const std::vector<size_t>& idx_list) {
      if (idx_list.empty()) return;
      const size_t nref = idx_list.size();
      std::vector<std::shared_ptr<MultiTensor_<double>>> mx(nref);
      std::vector<MultiTensor_<double>*> x_ptrs(nref), mx_ptrs(nref);
      for (size_t i_r = 0; i_r < nref; ++i_r) {
        const size_t a = idx_list[i_r];
        mx[i_r] = ws.acquire_matching(*rhs[a], /*zero_it=*/false);
        x_ptrs[i_r] = x[a].get();
        mx_ptrs[i_r] = mx[i_r].get();
      }
      a1_ctx.eval_residual_multi_rhs(x_ptrs, mx_ptrs, state_use_schur);
      ++state_op_calls[l];
      for (size_t i_r = 0; i_r < nref; ++i_r) {
        const size_t a = idx_list[i_r];
        auto r_new = ws.acquire_matching(*rhs[a], /*zero_it=*/false);
        mt_copy_parallel(*rhs[a], *r_new);
        mt_axpy_parallel(1.0, *mx[i_r], *r_new);
        ws.release_multitensor(std::move(mx[i_r]));
        const double err = mt_norm_parallel(*r_new) / full_scale;
        if (r0[a] && r0[a].get() != rhs[a].get())
          ws.release_multitensor(std::move(r0[a]));
        if (std::isfinite(err) && err < conv_thresh) {
          converged[a] = 1;
          r0[a].reset();
          ws.release_multitensor(std::move(r_new));
        } else {
          r0[a] = std::move(r_new);
          if (!r[a]) r[a] = ws.acquire_matching(*rhs[a], /*zero_it=*/false);
          mt_copy_parallel(*r0[a], *r[a]);
        }
      }
    };

    auto fold_and_restart = [&](const std::vector<size_t>& idx_list) {
      for (size_t i_a = 0; i_a < idx_list.size(); ++i_a) {
        const size_t a = idx_list[i_a];
        if (!last_alpha[a].empty() && !C_basis.empty()) {
          mt_axpy_combo_parallel(C_basis, last_alpha[a], *x[a], 1.0);
          last_alpha[a].clear();
        }
      }
      release_subspace();
      refresh_true_residuals_to_r0(idx_list);
    };

    for (int iter = 0; iter < info_->maxiter(); ++iter) {
      std::vector<size_t> active_list;
      active_list.reserve(n_act);
      for (size_t a = 0; a < n_act; ++a) {
        if (!converged[a]) active_list.push_back(a);
      }
      if (active_list.empty()) break;

      if (!C_basis.empty() &&
          static_cast<int>(C_basis.size()) + static_cast<int>(active_list.size()) > max_block_sub) {
        fold_and_restart(active_list);
        active_list.clear();
        for (size_t a = 0; a < n_act; ++a) {
          if (!converged[a]) active_list.push_back(a);
        }
        if (active_list.empty()) break;
      }

      // Precondition & strictly orthonormalize candidate directions against ALL C_basis + q_batch!
      std::vector<std::shared_ptr<MultiTensor_<double>>> q_batch;
      std::vector<double> c_dots, q_dots;
      const size_t max_new = static_cast<size_t>(std::max<int>(1, max_block_sub - static_cast<int>(C_basis.size())));
      for (size_t i_a = 0; i_a < active_list.size() && q_batch.size() < max_new; ++i_a) {
        const size_t a = active_list[i_a];
        auto p = ws.acquire_matching(*rhs[a], /*zero_it=*/false);
        const double pn = apply_dview_update_mt(*dv_all, l, shift2, *r[a], *p);
        if (!std::isfinite(pn) || pn <= 1.0e-30) {
          ws.release_multitensor(std::move(p));
          continue;
        }
        a1_ctx.zero_nullspace_mt(*p);
        mt_scale_parallel(1.0 / pn, *p);
        bool keep = true;
        if (!C_basis.empty() || !q_batch.empty()) {
          for (int pass = 0; pass < 2; ++pass) {
            if (!C_basis.empty()) {
              mt_dots_parallel(C_basis, 0, C_basis.size(), *p, c_dots);
              mt_axpy_combo_parallel(C_basis, c_dots, *p, -1.0);
            }
            if (!q_batch.empty()) {
              mt_dots_parallel(q_batch, 0, q_batch.size(), *p, q_dots);
              mt_axpy_combo_parallel(q_batch, q_dots, *p, -1.0);
            }
          }
          const double qn = mt_norm_parallel(*p);
          if (!std::isfinite(qn) || qn <= 1.0e-8) {
            keep = false;
          } else {
            mt_scale_parallel(1.0 / qn, *p);
          }
        }
        if (keep) q_batch.push_back(std::move(p));
        else ws.release_multitensor(std::move(p));
      }
      if (q_batch.empty()) {
        if (!C_basis.empty()) {
          fold_and_restart(active_list);
          continue;
        }
        break;
      }

      const size_t n_cand = q_batch.size();
      std::vector<std::shared_ptr<MultiTensor_<double>>> w_batch(n_cand);
      std::vector<MultiTensor_<double>*> q_ptrs(n_cand), w_ptrs(n_cand);
      for (size_t c = 0; c < n_cand; ++c) {
        w_batch[c] = ws.acquire_matching(*q_batch[c], /*zero_it=*/false);
        q_ptrs[c] = q_batch[c].get();
        w_ptrs[c] = w_batch[c].get();
      }
      a1_ctx.eval_residual_multi_rhs(q_ptrs, w_ptrs, state_use_schur);
      ++state_op_calls[l];
      if (check_batch && !op_audited && n_cand >= 2)
        audit_multi_rhs_op(q_ptrs, w_ptrs);

      // Append UNMODIFIED (C, Sigma = M_l C) pairs and update symmetric G and H
      const size_t m_old = C_basis.size();
      for (size_t c = 0; c < n_cand; ++c) {
        C_basis.push_back(std::move(q_batch[c]));
        Sigma_basis.push_back(std::move(w_batch[c]));
      }
      const size_t m_new = C_basis.size();

      std::vector<double> g_dots;
      for (size_t j = m_old; j < m_new; ++j) {
        mt_dots_parallel(Sigma_basis, 0, j + 1, *Sigma_basis[j], g_dots);
        for (size_t i_g = 0; i_g <= j; ++i_g) {
          G_mat[i_g + ldG * j] = g_dots[i_g];
          G_mat[j + ldG * i_g] = g_dots[i_g];
        }
      }
      std::vector<double> h_dots;
      for (size_t i_a = 0; i_a < active_list.size(); ++i_a) {
        const size_t a = active_list[i_a];
        mt_dots_parallel(Sigma_basis, m_old, n_cand, *r0[a], h_dots);
        for (size_t c = 0; c < n_cand; ++c)
          H_mat[(m_old + c) + ldG * a] = -h_dots[c];
      }

      // Exact symmetric eigendecomposition of tiny m_new x m_new Gram matrix G
      const int mi = static_cast<int>(m_new);
      std::vector<double> g_eig_vecs(m_new * m_new, 0.0);
      for (size_t j = 0; j < m_new; ++j)
        for (size_t i_g = 0; i_g < m_new; ++i_g)
          g_eig_vecs[i_g + m_new * j] = G_mat[i_g + ldG * j];
      std::vector<double> eigs(m_new, 0.0);
      int dsyev_info = 0;
      {
        ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(1);
        double work_q = 0.0;
        int lwork_q = -1;
        ::dsyev_("V", "U", &mi, g_eig_vecs.data(), &mi, eigs.data(), &work_q, &lwork_q, &dsyev_info);
        if (dsyev_info == 0) {
          int lwork = std::max<int>(3 * mi + 64, static_cast<int>(work_q) + 1);
          std::vector<double> lap_work(static_cast<size_t>(lwork), 0.0);
          ::dsyev_("V", "U", &mi, g_eig_vecs.data(), &mi, eigs.data(), lap_work.data(), &lwork, &dsyev_info);
        }
      }
      if (dsyev_info != 0 || !std::isfinite(eigs[m_new - 1]) || eigs[m_new - 1] <= 0.0) {
        fold_and_restart(active_list);
        continue;
      }

      const double max_eig = eigs[m_new - 1];
      const double eig_cut = 1.0e-14 * std::max(1.0e-30, max_eig);
      double min_used_eig = max_eig;
      for (size_t p = 0; p < m_new; ++p) {
        if (eigs[p] > eig_cut && eigs[p] < min_used_eig) min_used_eig = eigs[p];
      }
      const double cond_G = max_eig / std::max(1.0e-30, min_used_eig);

      // Optimal minimum-residual coefficients & exact residual r[a] = r0[a] + Sigma * alpha[a]
      std::vector<size_t> newly_conv;
      double max_alpha_norm = 0.0;
      for (size_t i_a = 0; i_a < active_list.size(); ++i_a) {
        const size_t a = active_list[i_a];
        auto& alp = last_alpha[a];
        alp.assign(m_new, 0.0);
        for (size_t p = 0; p < m_new; ++p) {
          if (eigs[p] <= eig_cut) continue;
          const double* vp = g_eig_vecs.data() + p * m_new;
          double proj = 0.0;
          for (size_t j = 0; j < m_new; ++j) proj += vp[j] * H_mat[j + ldG * a];
          const double coeff = proj / eigs[p];
          for (size_t j = 0; j < m_new; ++j) alp[j] += coeff * vp[j];
        }
        double an2 = 0.0;
        for (size_t j = 0; j < m_new; ++j) an2 += alp[j] * alp[j];
        const double an = std::sqrt(an2);
        if (an > max_alpha_norm) max_alpha_norm = an;
        const double r_norm = mt_combine_r_from_r0(*r0[a], Sigma_basis, alp, *r[a]);
        const double err = r_norm / full_scale;
        if (std::isfinite(err) && err < conv_thresh)
          newly_conv.push_back(a);
      }

      if (!newly_conv.empty()) {
        // Materialize converged solutions x[a] += C * alpha[a] once
        for (size_t i_c = 0; i_c < newly_conv.size(); ++i_c) {
          const size_t a = newly_conv[i_c];
          mt_axpy_combo_parallel(C_basis, last_alpha[a], *x[a], 1.0);
          last_alpha[a].clear();
        }
        const bool need_true_verify =
            check_batch ||
            (a1_ctx.max_ovlp_cond() > 1.0e8) ||
            (cond_G > 1.0e8) ||
            (std::sqrt(std::max(1.0, max_eig)) * max_alpha_norm * 1.0e-13 >= 0.05 * conv_thresh * full_scale);
        if (need_true_verify) {
          refresh_true_residuals_to_r0(newly_conv);
          bool any_rejected = false;
          for (size_t i_c = 0; i_c < newly_conv.size(); ++i_c) {
            if (!converged[newly_conv[i_c]]) { any_rejected = true; break; }
          }
          if (any_rejected) {
            std::vector<size_t> other_unconv;
            for (size_t a = 0; a < n_act; ++a) {
              if (!converged[a] && !last_alpha[a].empty()) {
                mt_axpy_combo_parallel(C_basis, last_alpha[a], *x[a], 1.0);
                last_alpha[a].clear();
                other_unconv.push_back(a);
              }
            }
            release_subspace();
            refresh_true_residuals_to_r0(other_unconv);
          }
        } else {
          for (size_t i_c = 0; i_c < newly_conv.size(); ++i_c)
            converged[newly_conv[i_c]] = 1;
        }
      }
    }

    // Fallback operator audit in check mode if all but <=1 target converged at 0-iter
    if (check_batch && !op_audited && n_act >= 2) {
      const size_t na = std::min<size_t>(n_act, 4);
      std::vector<std::shared_ptr<MultiTensor_<double>>> y_chk(na);
      std::vector<MultiTensor_<double>*> x_ptrs(na), y_ptrs(na);
      for (size_t c = 0; c < na; ++c) {
        y_chk[c] = ws.acquire_matching(*rhs[c], /*zero_it=*/false);
        x_ptrs[c] = rhs[c].get();
        y_ptrs[c] = y_chk[c].get();
      }
      a1_ctx.eval_residual_multi_rhs(x_ptrs, y_ptrs, state_use_schur);
      audit_multi_rhs_op(x_ptrs, y_ptrs);
      for (size_t c = 0; c < na; ++c) ws.release_multitensor(std::move(y_chk[c]));
    }

    bool all_conv = true;
    for (size_t a = 0; a < n_act; ++a) {
      if (!converged[a]) { all_conv = false; break; }
    }
    release_subspace();
    r0.clear();
    r.clear();
    rhs.clear();
    ws = bagel::SMITH::CASPT2::SolverWorkspace(1);
    a1_ctx.release_workspace();
    if (!all_conv) {
      state_ok[l] = 0;
      return;
    }

    // 7. Recover aibj (if Schur) and publish all active targets' orthogonal solutions for state l
    for (size_t a = 0; a < n_act; ++a) {
      if (state_use_schur) {
        auto amp_aibj = ref_d_ten->clone();
        a1_ctx.recover_aibj(*x[a], *ref_d_ten, *amp_aibj, w_diag[a] * ref_d_scale);
        x[a]->at(Excitations::aibj) = std::move(amp_aibj);
      }
      l_orths[active_targets[a]]->attach_state_data(l, std::move(x[a]));
    }
    state_ok[l] = 1;
  };

  if (batch_sched.outer_teams > 1) {
    const auto cout_flags = cout.flags();
    ::bagel::thread_budget::ParallelExceptionSlot exc;
    ::bagel::thread_budget::ScopedNestedBudget nested(batch_sched.outer_teams, batch_sched.inner_threads);
#ifdef _OPENMP
    #pragma omp parallel num_threads(batch_sched.outer_teams) proc_bind(spread)
#endif
    {
      ::bagel::thread_budget::ScopedWorkerBudget wb(batch_sched.inner_threads);
      std::unique_ptr<CASPT2> worker;
      exc.run([&]() { worker.reset(new CASPT2(*this, StateWorkerTag{})); });
#ifdef _OPENMP
      #pragma omp barrier
      #pragma omp for schedule(dynamic, 1)
#endif
      for (int l = 0; l < nstates_; ++l) {
        if (exc.has_exception() || !worker) continue;
        exc.run([&]() {
          std::ostringstream oss;
          oss.flags(cout_flags);
          solve_state_batch(*worker, l, oss);
          state_logs[l] = oss.str();
        });
      }
    }
    exc.rethrow_if_any();
    for (int l = 0; l < nstates_; ++l) {
      if (!state_logs[l].empty()) cout << state_logs[l];
    }
  } else {
    for (int l = 0; l < nstates_; ++l)
      solve_state_batch(*this, l, cout);
  }

  bool all_states_ok = true;
  size_t tot_ops = 0, tot_spec = 0, tot_zero = 0;
  for (int l = 0; l < nstates_; ++l) {
    if (!state_ok[l]) all_states_ok = false;
    tot_ops += state_op_calls[l];
    tot_spec += state_spectators[l];
    tot_zero += state_zero_iters[l];
  }
  if (!all_states_ok) {
    cout << "    * CASPT2 lambda_batch fell back to sequential solver (unmet per-state gate/convergence)" << endl;
    return;
  }

  auto cache = std::make_shared<LambdaBatchCache>();
  for (size_t k = 0; k < K; ++k) {
    LambdaBatchCache::Entry e;
    e.l_orthogonal = std::move(l_orths[k]);
    e.remaining_uses = target_counts[uniq_targets[k]];
    e.check_mode = check_batch;
    cache->entries.emplace(uniq_targets[k], std::move(e));
  }
  lambda_batch_cache_ = std::move(cache);

  const auto saved_flags = cout.flags();
  const auto saved_prec = cout.precision();
  cout << "    * CASPT2 lambda_batch solved K=" << K << " targets (" << nstates_
       << " states, mode=" << opt_cfg.lambda_batch
       << ", schur=" << (use_aibj_schur ? 1 : 0)
       << ", teams=" << batch_sched.outer_teams << "x" << batch_sched.inner_threads
       << ", op_calls=" << tot_ops
       << ", spectators=" << tot_spec
       << ", krylov_zero=" << tot_zero
       << ") in " << fixed << setprecision(3) << (steady_now_sec() - t_batch0) << " s" << endl;
  cout.flags(saved_flags);
  cout.precision(saved_prec);
}


void CASPT2::CASPT2::solve_gradient(const int targetJ, const int targetI, shared_ptr<const NacmType> nacmtype, const bool nocider) {
  Timer timer;
  // First solve lambda equation if this is MS-CASPT2
  assert (!((targetJ != targetI) && (nstates_ == 1)));

  const bool iprof = caspt2_iter_profile_enabled();
  const bool mem_opt = solver_mem_opt_enabled() && info_->sssr() && mpi__->size() == 1;
  ::bagel::namd::ScopedTargetKey namd_lam_tgt(targetJ == targetI ? "force" : "nacme", targetJ, targetI);
  if ((info_->do_ms() && nstates_ > 1) || info_->shift() != 0.0) {
    std::shared_ptr<Orthogonal_Basis> cached_batch_l_orth;
    bool cached_batch_check = false;
    if (lambda_batch_cache_ && info_->orthogonal_basis() && info_->sssr() && mpi__->size() == 1) {
      const std::pair<int, int> key(std::min(targetJ, targetI), std::max(targetJ, targetI));
      std::lock_guard<std::mutex> lk(lambda_batch_cache_->mtx);
      auto it = lambda_batch_cache_->entries.find(key);
      if (it != lambda_batch_cache_->entries.end() && it->second.l_orthogonal) {
        cached_batch_check = it->second.check_mode;
        if (it->second.remaining_uses <= 1) {
          cached_batch_l_orth = std::move(it->second.l_orthogonal);
          lambda_batch_cache_->entries.erase(it);
        } else {
          cached_batch_l_orth = it->second.l_orthogonal;
          --it->second.remaining_uses;
        }
      }
    }
    const bool used_batch_cache = static_cast<bool>(cached_batch_l_orth) && !cached_batch_check;
    if (used_batch_cache) {
      l_orthogonal_ = std::move(cached_batch_l_orth);
      lall_.resize(nstates_);
      for (int i = 0; i < nstates_; ++i) {
        const double u = (*heff_)(i, targetJ);
        const double v = (*heff_)(i, targetI);
        if (std::max(std::abs(u), std::abs(v)) < 1.0e-14) {
          lall_[i] = make_shared<MultiTensor>(nstates_);
          lall_[i]->at(i) = init_amplitude();
        } else {
          lall_[i] = l_orthogonal_->scale_and_transform_to_redundant_reuse(i, 1.0, nullptr);
        }
      }
      if (mem_opt) sall_.clear();
      cout << "    * CASPT2 lambda_batch cache hit for target=(" << targetJ << "," << targetI << ")" << endl;
    } else {
    const double tl0 = iprof ? steady_now_sec() : 0.0;
    // Lambda equation solver
    const bool defer_lall = mem_opt && info_->orthogonal_basis();
    for (int i = 0; i != nstates_; ++i)
      lall_.push_back(defer_lall ? make_shared<MultiTensor>(nstates_) : t2all_[i]->clone());
    if (!info_->orthogonal_basis())
      print_iteration();

    ScopedPendingLambdaDiag pending_lambda_guard;
    // source stores the result of summation over M'
    if (t_orthogonal_ && mixed_lambda_source(*info_, nstates_)) {
      auto cached_diag = projected_residual_enabled(*info_) ? lookup_projected_diag(t_orthogonal_.get()) : std::vector<std::shared_ptr<MultiTensor_<double>>>{};
      const bool use_projected_diag = static_cast<int>(cached_diag.size()) == nstates_;
      int n_spectator_skip = 0;
      for (int l = 0; l < nstates_; ++l) {
        if (std::max(std::abs((*heff_)(l, targetJ)), std::abs((*heff_)(l, targetI))) < 1.0e-14)
          ++n_spectator_skip;
      }
      if (use_projected_diag) {
        std::lock_guard<std::mutex> lock(pending_lambda_diag_mutex());
        auto& p = pending_lambda_diag();
        p.owner = t_orthogonal_.get();
        p.nstates = nstates_;
        p.diag = cached_diag;
        p.weights.assign(nstates_, 0.0);
        for (int l = 0; l < nstates_; ++l) {
          const double u = (*heff_)(l, targetJ);
          const double v = (*heff_)(l, targetI);
          p.weights[l] = (std::max(std::abs(u), std::abs(v)) < 1.0e-14) ? 0.0 : (2.0 * u * v);
        }
        p.active = true;
      }

      const auto& lam_opt_cfg = ::bagel::smith_opt::active_config();
      bool shared_local_lam_src =
          ::bagel::smith_opt::tensor_window_is_local(h1_) &&
          ::bagel::smith_opt::tensor_window_is_local(f1_) &&
          ::bagel::smith_opt::tensor_window_is_local(v2_) &&
          ::bagel::smith_opt::tensor_map_windows_are_local(rdm0all_) &&
          ::bagel::smith_opt::tensor_map_windows_are_local(rdm1all_) &&
          ::bagel::smith_opt::tensor_map_windows_are_local(rdm2all_) &&
          ::bagel::smith_opt::tensor_map_windows_are_local(rdm3all_) &&
          ::bagel::smith_opt::multitensor_vec_windows_are_local(sall_);
      if (!use_projected_diag) {
        shared_local_lam_src = shared_local_lam_src &&
            ::bagel::smith_opt::tensor_map_windows_are_local(rdm4all_) &&
            ::bagel::smith_opt::tensor_map_windows_are_local(rdm4fall_) &&
            ::bagel::smith_opt::multitensor_vec_windows_are_local(rall_) &&
            ::bagel::smith_opt::multitensor_vec_windows_are_local(t2all_);
      }
      const bool can_lam_src_par =
          info_->sssr() &&
          ::bagel::smith_opt::can_parallel_smith_states(lam_opt_cfg, shared_local_lam_src, nstates_);
      size_t lam_red_bytes = 0;
      if (!sall_.empty() && sall_[0] && sall_[0]->at(0))
        lam_red_bytes = sall_[0]->at(0)->size_alloc() * sizeof(double);
      else if (!t2all_.empty() && t2all_[0] && t2all_[0]->at(0))
        lam_red_bytes = t2all_[0]->at(0)->size_alloc() * sizeof(double);
      const bool lam_v2_sourceq =
          ::bagel::SMITH::auto_rt::auto_codegen_v2_enabled() && mpi__->size() == 1 && shared_local_lam_src;
      const bool lam_no_aibj_src =
          use_projected_diag && mem_opt && info_->orthogonal_basis() && info_->sssr() &&
          mpi__->size() == 1 && v2_ && v2_->storage_window().is_local_storage() &&
          !active_.range().empty() && !closed_.range().empty() && !virt_.range().empty();
      const size_t lam_src_worker_bytes = lam_v2_sourceq
          ? std::max<size_t>(32ull * 1024 * 1024, lam_no_aibj_src ? (lam_red_bytes / 2) : lam_red_bytes)
          : std::max<size_t>(32ull * 1024 * 1024, 2 * lam_red_bytes);
      const size_t lam_src_budget_bytes = ::bagel::smith_opt::state_memory_budget_bytes(
          lam_opt_cfg, ::bagel::smith_opt::StateMemoryPhase::Source, lam_src_worker_bytes);
      const auto lam_src_sched = can_lam_src_par
          ? ::bagel::thread_budget::choose_state_schedule(
                nstates_, ::bagel::thread_budget::total_threads(),
                lam_src_worker_bytes, lam_src_budget_bytes,
                lam_opt_cfg.state_teams, lam_opt_cfg.state_inner_threads)
          : ::bagel::thread_budget::StateSchedule{1, ::bagel::thread_budget::total_threads()};

      const auto make_fast_lam_sourceq = [](CASPT2& obj, const bool reset, const bool diagonal) -> shared_ptr<Queue> {
        if (::bagel::SMITH::auto_rt::auto_codegen_v2_enabled() && mpi__->size() == 1 &&
            obj.s && obj.h1_ && obj.v2_ && obj.s->storage_window().is_local_storage()) {
          array<shared_ptr<const IndexRange>, 3> pindex = {{obj.rclosed_, obj.ractive_, obj.rvirt_}};
          auto resolve_gamma = [&obj](int gid) -> std::shared_ptr<Tensor> {
            std::shared_ptr<Tensor> raw;
            switch (gid) {
              case 6:   raw = obj.Gamma6_();   break;
              case 7:   raw = obj.Gamma7_();   break;
              case 16:  raw = obj.Gamma16_();  break;
              case 29:  raw = obj.Gamma29_();  break;
              case 32:  raw = obj.Gamma32_();  break;
              case 35:  raw = obj.Gamma35_();  break;
              case 38:  raw = obj.Gamma38_();  break;
              case 57:  raw = obj.Gamma57_();  break;
              case 59:  raw = obj.Gamma59_();  break;
              case 60:  raw = obj.Gamma60_();  break;
              case 92:  raw = obj.Gamma92_();  break;
              case 105: raw = obj.Gamma105_(); break;
              default:  return nullptr;
            }
            return ::bagel::SMITH::auto_rt::materialize_future(raw);
          };
          std::map<std::string, std::shared_ptr<Tensor>> tmap{{"s", obj.s}, {"h1", obj.h1_}, {"v2", obj.v2_}};
          return ::bagel::SMITH::v2_gen::build_auto_v2_caspt2_sourceq_general<std::shared_ptr<Queue>>(
              reset, diagonal, obj.e0_, pindex, tmap, resolve_gamma, nullptr, false);
        }
        return obj.make_sourceq(reset, diagonal);
      };

      // Fixed-bra derivative of the imaginary-shift Hylleraas energy (covers both
      // gradient targetJ == targetI and NACME / transition-dipole targetJ != targetI).
      // With u_L = R_{L,J} and v_L = R_{L,I}, diagonal weight is 2*u_L*v_L and
      // off-diagonal RDM weight is 0.5*(u_L*v_N + v_L*u_N).
      auto build_one_lambda_source = [&](CASPT2& obj, const int l) {
        const double u = (*heff_)(l, targetJ);
        const double v = (*heff_)(l, targetI);
        // Wave 6 2(b): exact spectator zero-weight skip
        if (std::max(std::abs(u), std::abs(v)) < 1.0e-14) {
          if (sall_[l]) sall_[l]->at(l).reset();
          return;
        }
        const double diagonal_weight = 2.0 * u * v;
        if (lam_no_aibj_src) {
          sall_[l]->at(l).reset();
          sall_[l]->at(l) = make_residual_no_aibj(*obj.v2_, obj.closed_, obj.active_, obj.virt_);
          if (!sall_[l]->at(l)) sall_[l]->at(l) = obj.init_residual();
          obj.s = sall_[l]->at(l);
        } else {
          const bool was_new = !sall_[l]->at(l);
          if (was_new) sall_[l]->at(l) = obj.init_residual();
          obj.s = sall_[l]->at(l);
          if (use_projected_diag) {
            if (!was_new) obj.s->zero();
          } else {
            obj.s->scale(diagonal_weight);
            if (rall_[l] && rall_[l]->at(l)) {
              obj.s->ax_plus_y(diagonal_weight, rall_[l]->at(l));
            } else {
              // Reconstruct unshifted residual on demand if rall_ was deferred cleanly
              obj.set_rdm(l, l);
              obj.t2 = t2all_[l]->at(l);
              obj.r = obj.init_residual();
              obj.e0_ = e0all_[l];
              shared_ptr<Queue> rqueue = obj.make_residualq(true, true);
              while (!rqueue->done()) rqueue->next_compute();
              obj.diagonal(obj.r, obj.t2, true);
              obj.s->ax_plus_y(diagonal_weight, obj.r);
              obj.t2.reset();
              obj.r.reset();
            }
          }
        }

        // set_rdm handles the SMITH bra/ket index order. The source DAG uses
        // ranks 0..3; all its RDM-independent terms are diagonal-only.
        auto mixed1 = obj.rdm1all_->at(l, l)->clone();
        auto mixed2 = obj.rdm2all_->at(l, l)->clone();
        auto mixed3 = obj.rdm3all_->at(l, l)->clone();
        bool any_offdiag = false;
        for (int nstate = 0; nstate < nstates_; ++nstate) {
          if (nstate == l) continue;
          const double weight = 0.5 * (u * (*heff_)(nstate, targetI) + v * (*heff_)(nstate, targetJ));
          if (weight == 0.0) continue;
          any_offdiag = true;
          obj.set_rdm(l, nstate);
          mixed1->ax_plus_y(weight, obj.rdm1_);
          mixed2->ax_plus_y(weight, obj.rdm2_);
          mixed3->ax_plus_y(weight, obj.rdm3_);
        }
        if (any_offdiag) {
          swap(obj.rdm1_, mixed1);
          swap(obj.rdm2_, mixed2);
          swap(obj.rdm3_, mixed3);
          auto queue = make_fast_lam_sourceq(obj, false, false);
          while (!queue->done())
            queue->next_compute();
          swap(obj.rdm1_, mixed1);
          swap(obj.rdm2_, mixed2);
          swap(obj.rdm3_, mixed3);
        }
        obj.s.reset();
      };

      if (lam_src_sched.outer_teams > 1) {
        ::bagel::thread_budget::ParallelExceptionSlot exc;
        ::bagel::thread_budget::ScopedNestedBudget nested(lam_src_sched.outer_teams, lam_src_sched.inner_threads);
#ifdef _OPENMP
        #pragma omp parallel num_threads(lam_src_sched.outer_teams) proc_bind(spread)
#endif
        {
          ::bagel::thread_budget::ScopedWorkerBudget wb(lam_src_sched.inner_threads);
          std::unique_ptr<CASPT2> worker;
          exc.run([&]() { worker.reset(new CASPT2(*this, StateWorkerTag{})); });
#ifdef _OPENMP
          #pragma omp barrier
          #pragma omp for schedule(dynamic, 1)
#endif
          for (int l = 0; l < nstates_; ++l) {
            if (exc.has_exception() || !worker) continue;
            exc.run([&]() { build_one_lambda_source(*worker, l); });
          }
        }
        exc.rethrow_if_any();
      } else {
        for (int l = 0; l < nstates_; ++l)
          build_one_lambda_source(*this, l);
      }
      if (solver_mem_opt_enabled())
        s.reset();
      cout << "    * SS-SR mixed lambda source (" << (targetJ == targetI ? "diag" : "offdiag")
           << "): off-diagonal queues=" << (nstates_ - n_spectator_skip)
           << (use_projected_diag ? " projected_diag_reuse=" : " reused unshifted actions=")
           << (nstates_ - n_spectator_skip);
      if (n_spectator_skip > 0)
        cout << " spectator_skip=" << n_spectator_skip;
      if (lam_src_sched.outer_teams > 1)
        cout << " (state-parallel " << lam_src_sched.outer_teams << "x" << lam_src_sched.inner_threads << ")";
      cout << endl;
    } else if (targetJ == targetI) {
      // Gradient: is special case of targetJ = targetI.
      const int target = targetJ;

      auto source = make_shared<MultiTensor>(nstates_);
      for (auto& i : *source)
        i = init_residual();
      if (info_->orthogonal_basis()) {
        // This should also yield the right results for the real shift.
        // Nevertheless, it requires additional evaluation of residual-like term,
        // and therefore, only applied for orthogonal basis case only
        for (int ist = 0; ist != nstates_; ++ist) { // N states
          sall_[ist]->zero();
          auto sist = make_shared<MultiTensor>(nstates_);
          for (int jst = 0; jst != nstates_; ++jst) { // M states
            set_rdm(jst, ist);
            s = init_residual();
            shared_ptr<Queue> sourceq = make_sourceq(false, jst == ist);
            while(!sourceq->done())
              sourceq->next_compute();
            sist->at(jst) = s;
          }
          source->ax_plus_y((*heff_)(ist, target), sist);
        }

        for (int istate = 0; istate != nstates_; ++istate) { //L states
          for (int jst = 0; jst != nstates_; ++jst) { // M
            if (!info_->sssr() || istate == jst)
              sall_[istate]->at(jst)->ax_plus_y((*heff_)(istate, target), source->at(jst));
          }
        }

        for (int istate = 0; istate != nstates_; ++istate) {  // L states
          for (int jst = 0; jst != nstates_; ++jst) {
            if (info_->sssr() && istate != jst) continue;
            set_rdm(jst, istate);
            s = init_residual();
            shared_ptr<Queue> sourceq = make_sourceq(false, jst == istate);
            while(!sourceq->done())
              sourceq->next_compute();
            sall_[istate]->at(jst)->ax_plus_y((*heff_)(istate, target) * (*heff_)(istate, target), s);
          }
        }

        for (int i = 0; i != nstates_; ++i) {             // L states
          for (int jst = 0; jst != nstates_; ++jst) {   // M states
            for (int ist = 0; ist != nstates_; ++ist) {     // N states
              if (info_->sssr() && (jst != i || ist != i))
                continue;
              set_rdm(jst, ist);
              t2 = t2all_[i]->at(ist);
              r = init_residual();
              e0_ = e0all_[i];
              shared_ptr<Queue> queue = make_residualq(true, jst == ist);
              while (!queue->done())
                queue->next_compute();
              diagonal(r, t2, ist == jst);

              sall_[i]->at(jst)->ax_plus_y(2.0 * (*heff_)(i, target) * (*heff_)(i, target), r);
            }
          }
        }
      } else {
        for (int ist = 0; ist != nstates_; ++ist) {//N states
          auto sist = make_shared<MultiTensor>(nstates_);
          for (int jst = 0; jst != nstates_; ++jst) {
            if (sall_[ist]->at(jst)) {
              sist->at(jst) = sall_[ist]->at(jst);
            } else {
              set_rdm(jst, ist);
              s = init_residual();
              shared_ptr<Queue> sourceq = make_sourceq(false, jst == ist);
              while(!sourceq->done())
                sourceq->next_compute();
              sist->at(jst) = s;
            }
          }
          source->ax_plus_y((*heff_)(ist, target), sist);
        }

        for (int istate = 0; istate != nstates_; ++istate) { //L states
          sall_[istate]->zero();
          for (int jst = 0; jst != nstates_; ++jst)
            if (!info_->sssr() || istate == jst)
              sall_[istate]->at(jst)->ax_plus_y((*heff_)(istate, target), source->at(jst));
          if (info_->shift() != 0.0) {
            // subtract 2*Eshift*T_M^2*<proj|Psi_M> from source term
            n = init_residual();
            for (int jst = 0; jst != nstates_; ++jst) { // bra
              for (int ist = 0; ist != nstates_; ++ist) { // ket
                if (info_->sssr() && (jst != istate || ist != istate))
                  continue;
                set_rdm(jst, ist);
                t2 = t2all_[istate]->at(ist);
                shared_ptr<Queue> normq = make_normq(true, jst == ist);
                while (!normq->done())
                  normq->next_compute();
                sall_[istate]->at(jst)->ax_plus_y(-2.0 * info_->shift() * pow((*heff_)(istate, target), 2.0), n);
              }
            }
          }
        }
      }
    } else {
      auto sourceJ = make_shared<MultiTensor>(nstates_);
      auto sourceI = make_shared<MultiTensor>(nstates_);
      for (auto& i : *sourceJ)
        i = init_residual();
      for (auto& i : *sourceI)
        i = init_residual();
      // NACME case
      if (info_->orthogonal_basis()) {
        // This should also yield the right results for the real shift.
        // Nevertheless, it requires additional evaluation of residual-like term,
        // and therefore, only applied for imaginary case only
        for (int ist = 0; ist != nstates_; ++ist) { // L states
          sall_[ist]->zero();
          auto sist = make_shared<MultiTensor>(nstates_);
          for (int jst = 0; jst != nstates_; ++jst) {
            set_rdm(jst, ist);
            s = init_residual();
            shared_ptr<Queue> sourceq = make_sourceq(false, jst == ist);
            while(!sourceq->done())
              sourceq->next_compute();
            sist->at(jst) = s;
          }
          sourceJ->ax_plus_y((*heff_)(ist, targetI) * 0.5, sist);
          sourceI->ax_plus_y((*heff_)(ist, targetJ) * 0.5, sist);
        }

        for (int istate = 0; istate != nstates_; ++istate) { //L states
          for (int jst = 0; jst != nstates_; ++jst) { // M states
            if (!info_->sssr() || istate == jst) {
              sall_[istate]->at(jst)->ax_plus_y((*heff_)(istate, targetI), sourceI->at(jst));
              sall_[istate]->at(jst)->ax_plus_y((*heff_)(istate, targetJ), sourceJ->at(jst));
            }
          }
        }

        for (int istate = 0; istate != nstates_; ++istate) {  // L states
          for (int jst = 0; jst != nstates_; ++jst) {
            if (info_->sssr() && istate != jst) continue;
            set_rdm(jst, istate);
            s = init_residual();
            shared_ptr<Queue> sourceq = make_sourceq(false, jst == istate);
            while(!sourceq->done())
              sourceq->next_compute();
            sall_[istate]->at(jst)->ax_plus_y((*heff_)(istate, targetI) * (*heff_)(istate, targetJ), s);
          }
        }

        for (int i = 0; i != nstates_; ++i) {             // L states
          for (int jst = 0; jst != nstates_; ++jst) {     // N states
            for (int ist = 0; ist != nstates_; ++ist) {   // M states
              if (info_->sssr() && (jst != i || ist != i))
                continue;
              set_rdm(jst, ist);
              t2 = t2all_[i]->at(ist);
              r = init_residual();
              e0_ = e0all_[i];
              shared_ptr<Queue> queue = make_residualq(true, ist == jst);
              while (!queue->done())
                queue->next_compute();
              diagonal(r, t2, ist == jst);

              sall_[i]->at(jst)->ax_plus_y(2.0 * (*heff_)(i, targetJ) * (*heff_)(i, targetI), r);
            }
          }
        }
      } else {
        for (int ist = 0; ist != nstates_; ++ist) { // L states
          auto sist = make_shared<MultiTensor>(nstates_);
          for (int jst = 0; jst != nstates_; ++jst) {
            if (sall_[ist]->at(jst)) {
              sist->at(jst) = sall_[ist]->at(jst);
            } else {
              set_rdm(jst, ist);
              s = init_residual();
              shared_ptr<Queue> sourceq = make_sourceq(false, jst == ist);
              while(!sourceq->done())
                sourceq->next_compute();
              sist->at(jst) = s;
            }
          }
          sourceJ->ax_plus_y((*heff_)(ist, targetI) * 0.5, sist);
          sourceI->ax_plus_y((*heff_)(ist, targetJ) * 0.5, sist);
        }

        for (int istate = 0; istate != nstates_; ++istate) { //K states
          sall_[istate]->zero();
          for (int jst = 0; jst != nstates_; ++jst)
            if (!info_->sssr() || istate == jst) {
              sall_[istate]->at(jst)->ax_plus_y((*heff_)(istate, targetI), sourceI->at(jst));
              sall_[istate]->at(jst)->ax_plus_y((*heff_)(istate, targetJ), sourceJ->at(jst));
            }
          if (info_->shift() != 0.0) {
            // subtract 2*Eshift*T_M^2*<proj|Psi_M> from source term
            n = init_residual();
            for (int jst = 0; jst != nstates_; ++jst) { // bra
              for (int ist = 0; ist != nstates_; ++ist) { // ket
                if (info_->sssr() && (jst != istate || ist != istate))
                  continue;
                set_rdm(jst, ist);
                t2 = t2all_[istate]->at(ist);
                shared_ptr<Queue> normq = make_normq(true, jst == ist);
                while (!normq->done())
                  normq->next_compute();
                sall_[istate]->at(jst)->ax_plus_y(-2.0 * info_->shift() * (*heff_)(istate, targetJ) * (*heff_)(istate, targetI), n);
              }
            }
          }
        }
      }
    }
    if (iprof) {
      std::clog << std::fixed << std::setprecision(3)
                << "CASPT2_PHASE_PROFILE tag=lambda_sourceq dt=" << (steady_now_sec() - tl0)
                << std::endl;
    }
    // solve linear equation and store lambda in lall
    if (info_->orthogonal_basis()) {
      if (mem_opt) {
        auto s_in = std::move(sall_);
        auto l_in = std::move(lall_);
        tie(l_orthogonal_, lall_) = solve_linear_orthogonal(std::move(s_in), std::move(l_in));
      } else {
        tie(l_orthogonal_, lall_) = solve_linear_orthogonal(sall_, lall_);
      }
      if (cached_batch_check && cached_batch_l_orth && l_orthogonal_) {
        double max_abs_diff = 0.0;
        double max_ref_abs = 0.0;
        for (int l = 0; l < nstates_; ++l) {
          auto mb = cached_batch_l_orth->data(l);
          auto ms = l_orthogonal_->data(l);
          if (!mb || !ms)
            throw std::runtime_error("LAMBDA_BATCH_CHECK failed: null state data");
          double ref_l = 0.0;
          const double d_l = mt_max_abs_diff(*mb, *ms, ref_l, static_cast<int>(Excitations::total));
          if (d_l > max_abs_diff) max_abs_diff = d_l;
          if (ref_l > max_ref_abs) max_ref_abs = ref_l;
        }
        const double check_tol = 1.0e-10;
        const auto saved_flags = cout.flags();
        const auto saved_prec = cout.precision();
        cout << "LAMBDA_BATCH_CHECK target=(" << targetJ << "," << targetI
             << ") max_abs_diff=" << scientific << setprecision(3) << max_abs_diff
             << " max_ref=" << max_ref_abs << " tol=" << check_tol
             << (std::isfinite(max_abs_diff) && max_abs_diff < check_tol ? " PASS" : " FAIL")
             << endl;
        cout.flags(saved_flags);
        cout.precision(saved_prec);
        if (!std::isfinite(max_abs_diff) || max_abs_diff >= check_tol) {
          std::ostringstream oss;
          oss << "LAMBDA_BATCH_CHECK failed for target=(" << targetJ << "," << targetI
              << "): max_abs_diff=" << max_abs_diff << " >= tol=" << check_tol;
          throw std::runtime_error(oss.str());
        }
        l_orthogonal_ = std::move(cached_batch_l_orth);
        for (int i = 0; i < nstates_; ++i) {
          const double u = (*heff_)(i, targetJ);
          const double v = (*heff_)(i, targetI);
          if (std::max(std::abs(u), std::abs(v)) < 1.0e-14) {
            if (!lall_[i]) lall_[i] = make_shared<MultiTensor>(nstates_);
            if (!lall_[i]->at(i)) lall_[i]->at(i) = init_amplitude();
            else parallel_zero_multitensor(*lall_[i]);
          } else {
            lall_[i] = l_orthogonal_->scale_and_transform_to_redundant_reuse(i, 1.0, std::move(lall_[i]));
          }
        }
      }
    } else {
      lall_ = solve_linear(sall_, lall_);
    }
    }

    if (auto* namd_ctx = ::bagel::namd::active_context()) {
      ::bagel::namd::record_pt2_lambda_from_smith(*namd_ctx, targetJ, targetI, lall_, closed_, active_, virt_);
    }

    timer.tick_print("CASPT2 lambda equation");
  }

  if (lall_.empty()) {
    t2 = t2all_[0]->at(0);
    {
      den2 = h1_->clone();
      shared_ptr<Queue> dens2 = make_densityq();
      while (!dens2->done())
        dens2->next_compute();
      den2_ = den2->matrix();
    } {
      den1 = h1_->clone();
      shared_ptr<Queue> dens1 = make_density1q();
      while (!dens1->done())
        dens1->next_compute();
      den1_ = den1->matrix();
    } {
      Den1 = init_residual();
      shared_ptr<Queue> Dens1 = make_density2q();
      while (!Dens1->done())
        Dens1->next_compute();
      Den1_ = Den1;
    }
    timer.tick_print("Correlated density matrix evaluation");

    // then form deci0 - 4
    if (info_->nact()) {
      den0ci = rdm0_->clone();
      den1ci = rdm1_->clone();
      den2ci = rdm2_->clone();
      den3ci = rdm3_->clone();
      den4ci = rdm3_->clone();
      shared_ptr<Queue> dec = make_deciq(/*reset = */true);
      while (!dec->done())
        dec->next_compute();
      timer.tick_print("CI derivative evaluation");

      // when active is divided into the blocks, den4ci is evaluated (activeblock)**2 times
      double den4factor = 1.0 / static_cast<double>(active_.nblock() * active_.nblock());
      den4ci->scale(den4factor);

      // and contract them with rdm derivs
      do_rdm_deriv(1.0);

      timer.tick_print("CI derivative contraction");
    }
    cout << endl;
  } else {
    // in case when CASPT2 is not variational...
    const bool skip_den2 = nocider && ::bagel::smith_opt::active_config().nocider_prune;
    MSCASPT2::MSCASPT2 ms(*this, !skip_den2);
    ms.solve_gradient(targetJ, targetI, nocider);
    den1_ = ms.rdm11();
    den2_ = ms.rdm12();
    if (info_->shift_imag()) {
      correlated_norm_imag_ = ms.nimag();
    }
    if (!skip_den2)
      Den1_ = ms.rdm21();
    else
      Den1_.reset();
    if (!nocider)
      ci_deriv_ = ms.ci_deriv();
    dcheck_ = ms.dcheck();
    if (targetJ != targetI)
      vden1_ = ms.vden1();
    timer.tick();
  }

  correlated_norm_.resize(nstates_);
  if (nstates_ == 1 && info_->shift() == 0.0) {
    n = init_residual();
    shared_ptr<Queue> normq = make_normq();
    while (!normq->done())
      normq->next_compute();
    correlated_norm_[0] = dot_product_transpose(n, t2);
  } else {
    const std::string& ortho_norm_mode = ::bagel::smith_opt::active_config().orthogonal_norm;
    const bool can_ortho_norm =
        (ortho_norm_mode != "off") && info_->sssr() && info_->orthogonal_basis()
        && t_orthogonal_ && l_orthogonal_ && mpi__->size() == 1;
    if (!can_ortho_norm || ortho_norm_mode == "check")
      n = init_residual();
    for (int istate = 0; istate != nstates_; ++istate) {
      double tmp = 0.0;
      double tmp2 = 0.0;
      if (can_ortho_norm) {
        tmp = t_orthogonal_->metric_dot(*l_orthogonal_, istate, 2);
        tmp2 = (static_cast<int>(t1_self_norm_.size()) == nstates_)
            ? t1_self_norm_[istate]
            : t_orthogonal_->metric_dot(*t_orthogonal_, istate, 2);
        if (ortho_norm_mode == "check") {
          set_rdm(istate, istate);
          t2 = t2all_[istate]->at(istate);
          shared_ptr<Queue> normq = make_normq(true, true);
          while (!normq->done())
            normq->next_compute();
          const double ref_tl = dot_product_transpose(n, lall_[istate]->at(istate));
          const double ref_tt = dot_product_transpose(n, t2all_[istate]->at(istate));
          const double diff_tl = std::abs(tmp - ref_tl);
          const double diff_tt = std::abs(tmp2 - ref_tt);
          cout << "ORTHO_NORM_CHECK stage=grad state=" << istate
               << " diff_tl=" << scientific << setprecision(3) << diff_tl
               << " diff_tt=" << diff_tt << defaultfloat << endl;
          if (!(std::isfinite(tmp) && std::isfinite(ref_tl) && diff_tl <= 1.0e-10 * std::max(1.0, std::abs(ref_tl)))
              || !(std::isfinite(tmp2) && std::isfinite(ref_tt) && diff_tt <= 1.0e-10 * std::max(1.0, std::abs(ref_tt))))
            throw std::runtime_error("ORTHO_NORM_CHECK failed in gradient stage");
        }
      } else {
        for (int jst = 0; jst != nstates_; ++jst) { // bra
          for (int ist = 0; ist != nstates_; ++ist) { // ket
            if (info_->sssr() && (jst != istate || ist != istate))
              continue;
            set_rdm(jst, ist);
            t2 = t2all_[istate]->at(ist);
            shared_ptr<Queue> normq = make_normq(true, jst == ist);
            while (!normq->done())
              normq->next_compute();
            tmp += dot_product_transpose(n, lall_[istate]->at(jst));
            tmp2 += dot_product_transpose(n, t2all_[istate]->at(jst));
          }
        }
      }
      correlated_norm_[istate] = tmp;
      if (info_->orthogonal_basis()) {
        const double factor = (*heff_)(istate, targetJ) * (*heff_)(istate, targetI);
        correlated_norm_[istate] += tmp2 * factor;
      }
      if (info_->shift_imag() && info_->shift() != 0.0) {
        correlated_norm_[istate] += correlated_norm_imag_[istate];
      }
    }
  }
  timer.tick_print("T1 norm evaluation");

  // some additional terms to be added
  const int ncore = info_->ncore();
  const int nclosed = info_->nclosed()-info_->ncore();
  const int nact = info_->nact();

  // if block_diag_fock is used, we zero out the off-diagonal blocks of the second-order 1RDM
  if (info_->block_diag_fock()) {
    auto dtmp = den2_->copy();
    this->remove_offdiagonal_block(dtmp, info_->nclosed()-info_->ncore(), info_->nact(), info_->nvirt());
    den2_ = dtmp;
  }

  if (nact) {
    // d_1^(2) -= <1|1><0|E_mn|0>     [Celani-Werner Eq. (A6)]
    auto dtmp = den2_->copy();
    for (int ist = 0; ist != nstates_; ++ist) {
      auto rdmtmp = rdm1all_->at(ist, ist)->matrix();
      for (int i = nclosed; i != nclosed+nact; ++i)
        for (int j = nclosed; j != nclosed+nact; ++j)
          dtmp->element(j, i) -= correlated_norm_[ist] * (*rdmtmp)(j-nclosed, i-nclosed);
    }
    dtmp->symmetrize();
    den2_ = dtmp;
  }

  shared_ptr<const Reference> ref = info_->ref();
  const MatView acoeff = coeff_->slice(nclosed+ncore, nclosed+ncore+nact);

  // code to calculate h+g(d). When add is false, h is not added
  auto focksub = [&](shared_ptr<const Matrix> moden, const MatView coeff, const bool add) {
    shared_ptr<const Matrix> jop = ref->geom()->df()->compute_Jop(make_shared<Matrix>(coeff * *moden ^ coeff));
    auto out = make_shared<Matrix>(acoeff % (add ? (*ref->hcore() + *jop) : *jop) * acoeff);
    shared_ptr<const DFFullDist> full = ref->geom()->df()->compute_half_transform(acoeff)->apply_J()->compute_second_transform(coeff)->swap();
    shared_ptr<DFFullDist> full2 = full->copy();
    full2 = full2->transform_occ1(moden);
    *out += *full->form_2index(full2, -0.5);
    return out;
  };

  if (nact && !nocider) {
    shared_ptr<const Matrix> fock = focksub(ref->rdm1_mat(), coeff_->slice(0, ref->nocc()), true); // f
    shared_ptr<const Matrix> gd2 = focksub(den2_, coeff_->slice(ncore, coeff_->mdim()), false); // g(d2)

    auto* csf=native_csf::current();
    std::shared_ptr<Matrix> rotated, unrotated;
    std::vector<std::vector<double>> excitation;
    if (csf) {
      if (!csf->source) throw std::logic_error("missing native CSF derivative from SMITH");
      rotated=csf->reference(*info_->ciwfn()->civectors());
      unrotated=csf->reference(*info_orig_->ciwfn()->civectors());
      const auto density_ref=csf->reference(*ref->civectors());
      excitation.resize(nstates_);
      for (int s=0;s<nstates_;++s) {
        const double* v=density_ref->element_ptr(0,s);
        csf->table->first(std::vector<double>(v,v+density_ref->ndim()),excitation[s]);
      }
    }
    // <a|sum_pq op_pq E_pq|Psi_s> for every CSF a of a target.
    auto add_one=[&](int target,int state,const Matrix& op) {
      const int rows=csf->source->ndim();
      dgemv_("N",rows,nact*nact,2.0,excitation[state].data(),rows,op.data(),1,
             1.0,csf->source->element_ptr(0,target),1);
    };
    // correct cideriv for fock derivative [Celani-Werner Eq. (C1), some terms in first and second lines]
    // y_I += (g[d^(2)]_ij - Nf_ij) <I|E_ij|0>
    for (int ist = 0; ist != nstates_; ++ist) {
      const Matrix op(*gd2 * (1.0/nstates_) - *fock * correlated_norm_[ist]);
      shared_ptr<const Dvec> deriv = csf ? nullptr : ref->rdm1deriv(ist);
      if (csf) add_one(ist,ist,op);
      else for (int i = 0; i != nact; ++i)
        for (int j = 0; j != nact; ++j)
          ci_deriv_->data(ist)->ax_plus_y(2.0*op(j,i), deriv->data(j+i*nact));
    }

    // y_I += <I|H|0> (for mixed states); taking advantage of the fact that unrotated CI vectors are eigenvectors
    if (targetJ == targetI) {
      // Gradient case. Special case of NACME with targetJ = targetI
      const Matrix ur(xmsmat_ ? *xmsmat_ * *heff_ : *heff_);
      const int target = targetJ;
      for (int ist = 0; ist != nstates_; ++ist)
        for (int jst = 0; jst != nstates_; ++jst)
          if (csf) daxpy_(csf->source->ndim(),2.0*ur(ist,target)*(*heff_)(jst,target)*info_orig_->ref()->energy(ist),
                         unrotated->element_ptr(0,ist),1,csf->source->element_ptr(0,jst),1);
          else ci_deriv_->data(jst)->ax_plus_y(2.0*ur(ist,target)*(*heff_)(jst,target)*info_orig_->ref()->energy(ist), info_orig_->ciwfn()->civectors()->data(ist));
    } else {
      // NACME case. targetJ and target I are separately used
      const Matrix ur(xmsmat_ ? *xmsmat_ * *heff_ : *heff_);
      for (int ist = 0; ist != nstates_; ++ist)
        for (int jst = 0; jst != nstates_; ++jst) {
          double urheff = (ur(ist,targetJ)*(*heff_)(jst,targetI) + ur(ist, targetI)*(*heff_)(jst,targetJ)) * info_orig_->ref()->energy(ist);
          if (csf) daxpy_(csf->source->ndim(), urheff, unrotated->element_ptr(0,ist), 1, csf->source->element_ptr(0,jst), 1);
          else ci_deriv_->data(jst)->ax_plus_y(urheff, info_orig_->ciwfn()->civectors()->data(ist));
        }
    }

    // finally if this is XMS-CASPT2 gradient computation, we compute dcheck and contribution to y
    if (xmsmat_) {
      Matrix wmn(nstates_, nstates_);
      shared_ptr<Tensor> dc = rdm1_->clone();
      for (int i = 0; i != nstates_; ++i)
        for (int j = 0; j != i; ++j) {
          double cy = csf ?
                ddot_(rotated->ndim(),rotated->element_ptr(0,j),1,csf->source->element_ptr(0,i),1)
               -ddot_(rotated->ndim(),rotated->element_ptr(0,i),1,csf->source->element_ptr(0,j),1)
              : info_->ciwfn()->civectors()->data(j)->dot_product(ci_deriv_->data(i))
                    - info_->ciwfn()->civectors()->data(i)->dot_product(ci_deriv_->data(j));
          // If this is Full NACME, <U | dU/dX> contribution should be added
          if ((targetJ != targetI) && (nacmtype->is_full() || nacmtype->is_etf())) {
            cy += (pt2energy_[targetI] - pt2energy_[targetJ])
                * ((*heff_)(i,targetI) * (*heff_)(j,targetJ) - (*heff_)(j,targetI) * (*heff_)(i,targetJ));
          }
          wmn(j,i) = fabs(e0all_[j]-e0all_[i]) > 1.0e-12 ? -0.5 * cy / (e0all_[j]-e0all_[i]) : 0.0;
          wmn(i,j) = wmn(j,i);
          dc->ax_plus_y(wmn(j,i), rdm1all_->at(j, i));
          dc->ax_plus_y(wmn(i,j), rdm1all_->at(i, j));
        }
      dcheck_ = dc->matrix();

      // fill this into CI derivative. (Y contribution is done inside Z-CASSCF together with frozen core)
      shared_ptr<const Matrix> gdc = focksub(dcheck_, acoeff, false);
      for (int ist = 0; ist != nstates_; ++ist) {
        shared_ptr<const Dvec> deriv = csf ? nullptr : ref->rdm1deriv(ist);
        for (int jst = 0; jst != nstates_; ++jst) {
          Matrix op(*fock * wmn(jst, ist));
          if (ist == jst)
            op += *gdc * (1.0/nstates_) * 0.5;
          if (csf) add_one(jst,ist,op);
          else for (int i = 0; i != nact; ++i)
            for (int j = 0; j != nact; ++j)
              ci_deriv_->data(jst)->ax_plus_y(2.0*op(j,i), deriv->data(j+i*nact));
        }
      }

      // also rotate cideriv back to the MS states
      if (csf) csf->source=make_shared<Matrix>(*csf->source ^ *xmsmat_);
      else btas::contract(1.0, *ci_deriv_->copy(), {0,1,2}, (*xmsmat_), {3,2}, 0.0, *ci_deriv_, {0,1,3});
    }
  }

  // restore original energy
  energy_ = pt2energy_;
  timer.tick_print("Postprocessing SMITH");
}


#endif
