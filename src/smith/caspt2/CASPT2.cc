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


#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <iomanip>
#include <limits>
#include <cstdlib>
#include <exception>
#include <map>
#include <memory>
#include <mutex>
#include <set>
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
#include <src/util/parallel/xms_memory_trace.h>
#include <src/smith/caspt2/smith_opt_runtime.h>
#include <src/smith/smith_opt_config.h>
#include <src/smith/gradient_options.h>
#include <src/util/parallel/xms_memory_budget.h>
#include <src/util/parallel/xms_memory_plan.h>
#include <src/smith/caspt2/smith_dag_opt.h>
#include <src/smith/caspt2/smith_v2_runtime.h>
#include <src/smith/caspt2/generated_v2/auto_v2_builder_caspt2_sourceq.h>
#include <src/smith/caspt2/denominator_view.h>
#include <src/smith/caspt2/aibj_stream.h>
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
// Rank-local FP64 windows only. These snapshots exclude deferred sectors and
// shared denominators and must not force either to be materialized.
size_t local_amplitude_elements(const shared_ptr<MultiTensor_<double>>& state) {
  size_t elements = 0;
  if (state)
    for (const auto& t : *state)
      if (t && t->allocated())
        elements += t->storage_window().localsize();
  return elements;
}

void trace_amplitudes(const char* stage, const char* name,
                      const vector<shared_ptr<MultiTensor_<double>>>& red,
                      const shared_ptr<Orthogonal_Basis>& orth) {
  if (!xms_memory::enabled()) return;
  size_t red_elements = 0, orth_elements = 0;
  for (size_t i = 0; i < red.size(); ++i) {
    red_elements += local_amplitude_elements(red[i]);
    if (orth) orth_elements += local_amplitude_elements(orth->data(i));
  }
  xms_memory::event(stage, name, "solved", {red_elements});
  if (orth) xms_memory::event(stage, "orthogonal", "retained", {orth_elements});
}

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

shared_ptr<Tensor_<double>> make_amplitude_no_aibj(const Tensor_<double>& v2,
                                                   const IndexRange& closed,
                                                   const IndexRange& active,
                                                   const IndexRange& virt) {
  if (active.range().empty() || closed.range().empty() || virt.range().empty())
    return nullptr;
  std::unordered_set<size_t> sparse;
  loop_over_non_aibj(closed, active, virt,
      [&sparse](const Index& i0, const Index& i1, const Index& i2, const Index& i3) {
        sparse.insert(generate_hash_key(i0, i1, i2, i3));
      });
  if (sparse.empty())
    return nullptr;
  return make_shared<Tensor_<double>>(v2.indexrange(), /*kramers*/false, sparse, /*alloc*/true);
}

shared_ptr<MultiTensor_<double>> alloc_ortho_7sector(Orthogonal_Basis& ob, const int st, const bool zero_it) {
  auto mt = make_shared<MultiTensor_<double>>(Excitations::total);
  for (int iext = 0; iext < static_cast<int>(Excitations::aibj); ++iext)
    mt->at(iext) = ob.alloc_sector_tensor(iext, st);
  if (zero_it) {
    const int nth = ::bagel::thread_budget::worker_threads();
    for (size_t s = 0; s < mt->nref(); ++s) {
      mt->fac(s) = 0.0;
      if (!mt->at(s)) continue;
      auto& win = mt->at(s)->storage_window();
      if (win.is_local_storage()) {
        RMAWindow<double>::visit_local({&win}, {&win},
            [nth](size_t n, const std::vector<const double*>&, const std::vector<double*>& outp) {
              double* p = outp[0];
#ifdef _OPENMP
              #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(n >= 16384 && nth > 1)
#endif
              for (size_t j = 0; j < n; ++j)
                p[j] = 0.0;
            });
      } else {
        mt->at(s)->zero();
      }
    }
  }
  return mt;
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

inline double lambda_conv_threshold(const double thresh,
                                    const bool schur,
                                    const bool grad,
                                    const bool check) {
  double tol = (schur && grad)
      ? std::min(thresh, std::max(1.0e-13, 0.1 * thresh))
      : thresh;
  if (check)
    tol = std::min(tol, 1.0e-13);
  return tol;
}

// Single-pass in-place y += alpha * x returning exact ||y||_2 (deterministic panel reduction).
double mt_axpy_and_norm_parallel(const double alpha,
                                 const MultiTensor_<double>& x,
                                 MultiTensor_<double>& y) {
  const int nth = ::bagel::thread_budget::worker_threads();
  constexpr size_t panel_rows = 4096;
  const size_t nsec = std::min(x.nref(), y.nref());
  double sum2 = 0.0;
  for (size_t s = 0; s < nsec; ++s) {
    y.fac(s) += alpha * x.fac(s);
    sum2 += y.fac(s) * y.fac(s);
    if (!x.at(s) || !y.at(s)) continue;
    auto& xw = x.at(s)->storage_window();
    auto& yw = y.at(s)->storage_window();
    RMAWindow<double>::visit_local(
        {&xw}, {&yw},
        [&](size_t n, const std::vector<const double*>& view, const std::vector<double*>& write) {
          if (!n) return;
          const size_t panels = 1 + (n - 1) / panel_rows;
          std::vector<double> partial(panels, 0.0);
          const double* xp = view[0];
          double* yp = write[0];
#ifdef _OPENMP
          #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(panels >= 4 && nth > 1)
#endif
          for (size_t p = 0; p < panels; ++p) {
            const size_t pbeg = p * panel_rows;
            const size_t len = std::min<size_t>(panel_rows, n - pbeg);
            const double* xb = xp + pbeg;
            double* yb = yp + pbeg;
            double loc = 0.0;
#ifdef _OPENMP
            #pragma omp simd reduction(+:loc)
#endif
            for (size_t el = 0; el < len; ++el) {
              const double v = yb[el] + alpha * xb[el];
              yb[el] = v;
              loc += v * v;
            }
            partial[p] = loc;
          }
          for (size_t p = 0; p < panels; ++p) sum2 += partial[p];
        });
  }
  return std::sqrt(sum2);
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

// Batched Krylov RHS projection: streams cached W once across all k RHSs,
// writing y_mat_out[i + m * a] = -<w_i, g_a> and g_norm2_out[a] = ||g_a||^2.
void mt_project_rhs_batch(const std::vector<RecycledBasisPair>& pairs,
                          const std::vector<const MultiTensor_<double>*>& gs,
                          std::vector<double>& y_mat_out,
                          std::vector<double>& g_norm2_out) {
  const size_t m = pairs.size();
  const size_t k = gs.size();
  y_mat_out.assign(m * k, 0.0);
  g_norm2_out.assign(k, 0.0);
  if (k == 0) return;
  const int nth = ::bagel::thread_budget::worker_threads();
  constexpr size_t panel_rows = 1024;
  const size_t nsec = gs[0]->nref();
  for (size_t s = 0; s < nsec; ++s) {
    for (size_t a = 0; a < k; ++a) {
      const double gf = gs[a]->fac(s);
      g_norm2_out[a] += gf * gf;
      for (size_t i = 0; i < m; ++i)
        y_mat_out[i + m * a] -= pairs[i].w->fac(s) * gf;
    }
    bool all_present = true;
    for (size_t a = 0; a < k && all_present; ++a)
      if (!gs[a]->at(s)) all_present = false;
    for (size_t i = 0; i < m && all_present; ++i)
      if (!pairs[i].w->at(s)) all_present = false;
    if (!all_present) continue;
    std::vector<const RMAWindow<double>*> inputs;
    inputs.reserve(m + k);
    for (size_t i = 0; i < m; ++i)
      inputs.push_back(&pairs[i].w->at(s)->storage_window());
    for (size_t a = 0; a < k; ++a)
      inputs.push_back(&gs[a]->at(s)->storage_window());
    RMAWindow<double>::visit_local(
        inputs, {},
        [&](size_t n, const std::vector<const double*>& view, const std::vector<double*>&) {
          if (!n) return;
          const size_t stride = (m + 1) * k;
          const size_t panels = 1 + (n - 1) / panel_rows;
          std::vector<double> partial(panels * stride, 0.0);
#ifdef _OPENMP
          #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(panels >= 4 && nth > 1)
#endif
          for (size_t p = 0; p < panels; ++p) {
            const size_t beg = p * panel_rows;
            const size_t len = std::min<size_t>(panel_rows, n - beg);
            double* outp = partial.data() + p * stride;
            for (size_t a = 0; a < k; ++a) {
              const double* gp = view[m + a] + beg;
              double g2 = 0.0;
#ifdef _OPENMP
              #pragma omp simd reduction(+:g2)
#endif
              for (size_t j = 0; j < len; ++j)
                g2 += gp[j] * gp[j];
              outp[m * k + a] = g2;
            }
            if (k == 2) {
              const double* g0 = view[m] + beg;
              const double* g1 = view[m + 1] + beg;
              for (size_t i = 0; i < m; ++i) {
                const double* wp = view[i] + beg;
                double d0 = 0.0, d1 = 0.0;
#ifdef _OPENMP
                #pragma omp simd reduction(+:d0, d1)
#endif
                for (size_t j = 0; j < len; ++j) {
                  const double wv = wp[j];
                  d0 += wv * g0[j];
                  d1 += wv * g1[j];
                }
                outp[i] = d0;
                outp[i + m] = d1;
              }
            } else {
              for (size_t i = 0; i < m; ++i) {
                const double* wp = view[i] + beg;
                for (size_t a = 0; a < k; ++a) {
                  const double* gp = view[m + a] + beg;
                  double d = 0.0;
#ifdef _OPENMP
                  #pragma omp simd reduction(+:d)
#endif
                  for (size_t j = 0; j < len; ++j)
                    d += wp[j] * gp[j];
                  outp[i + m * a] = d;
                }
              }
            }
          }
          for (size_t p = 0; p < panels; ++p) {
            const double* outp = partial.data() + p * stride;
            for (size_t a = 0; a < k; ++a) {
              g_norm2_out[a] += outp[m * k + a];
              for (size_t i = 0; i < m; ++i)
                y_mat_out[i + m * a] -= outp[i + m * a];
            }
          }
        });
  }
}

// Fused canonical Block-LinearRM projection: updates S = C^T C, G = Sigma^T Sigma, and
// H = -Sigma^T r0 for newly appended columns [m_old .. m_old + n_cand - 1] in minimal passes.
// Pass 1 streams (Q, V, R0) once for Q^T Q, V^T V, and -V^T R0;
// Pass 2 streams interleaved (C_j, Sigma_j) once for C^T Q and Sigma^T V.
void mt_project_cs_gsh_parallel(
    const std::vector<std::shared_ptr<MultiTensor_<double>>>& C_basis,
    const std::vector<std::shared_ptr<MultiTensor_<double>>>& Sigma_basis,
    const size_t m_old,
    const size_t n_cand,
    const std::vector<const MultiTensor_<double>*>& active_r0_ptrs,
    const std::vector<size_t>& active_list,
    const size_t ldG,
    std::vector<double>& S_mat,
    std::vector<double>& G_mat,
    std::vector<double>& H_mat,
    std::vector<double>& partial_scratch) {
  const size_t k_act = active_r0_ptrs.size();
  if (n_cand == 0 || k_act == 0) return;
  const int nth = ::bagel::thread_budget::worker_threads();
  constexpr size_t panel_rows = 512;
  const size_t nsec = active_r0_ptrs[0]->nref();
  const size_t m_new = m_old + n_cand;

  for (size_t c = 0; c < n_cand; ++c) {
    const size_t col = m_old + c;
    for (size_t i = 0; i < m_new; ++i) {
      S_mat[i + ldG * col] = 0.0;
      S_mat[col + ldG * i] = 0.0;
      G_mat[i + ldG * col] = 0.0;
      G_mat[col + ldG * i] = 0.0;
    }
    for (size_t a = 0; a < k_act; ++a)
      H_mat[col + ldG * active_list[a]] = 0.0;
  }

  // Scalar fac(s) contributions
  for (size_t s = 0; s < nsec; ++s) {
    for (size_t c = 0; c < n_cand; ++c) {
      const size_t col = m_old + c;
      const double fc = C_basis[col]->fac(s);
      const double fw = Sigma_basis[col]->fac(s);
      for (size_t r = 0; r <= c; ++r) {
        const size_t row = m_old + r;
        const double sv = C_basis[row]->fac(s) * fc;
        const double gv = Sigma_basis[row]->fac(s) * fw;
        S_mat[row + ldG * col] += sv;
        G_mat[row + ldG * col] += gv;
        if (row != col) {
          S_mat[col + ldG * row] += sv;
          G_mat[col + ldG * row] += gv;
        }
      }
      for (size_t a = 0; a < k_act; ++a)
        H_mat[col + ldG * active_list[a]] -= fw * active_r0_ptrs[a]->fac(s);
      for (size_t j = 0; j < m_old; ++j) {
        const double sv = C_basis[j]->fac(s) * fc;
        const double gv = Sigma_basis[j]->fac(s) * fw;
        S_mat[j + ldG * col] += sv;
        S_mat[col + ldG * j] += sv;
        G_mat[j + ldG * col] += gv;
        G_mat[col + ldG * j] += gv;
      }
    }
  }

  // Pass 1: New x New (Q^T Q, V^T V) and New x R0 (-V^T R0) in one stream per sector
  const size_t n_pairs = n_cand * (n_cand + 1) / 2;
  const size_t stride1 = 2 * n_pairs + n_cand * k_act;
  for (size_t s = 0; s < nsec; ++s) {
    bool ok = true;
    for (size_t c = 0; c < n_cand && ok; ++c)
      if (!C_basis[m_old + c]->at(s) || !Sigma_basis[m_old + c]->at(s)) ok = false;
    for (size_t a = 0; a < k_act && ok; ++a)
      if (!active_r0_ptrs[a]->at(s)) ok = false;
    if (!ok) continue;

    std::vector<const RMAWindow<double>*> inputs;
    inputs.reserve(2 * n_cand + k_act);
    for (size_t c = 0; c < n_cand; ++c) inputs.push_back(&C_basis[m_old + c]->at(s)->storage_window());
    for (size_t c = 0; c < n_cand; ++c) inputs.push_back(&Sigma_basis[m_old + c]->at(s)->storage_window());
    for (size_t a = 0; a < k_act; ++a) inputs.push_back(&active_r0_ptrs[a]->at(s)->storage_window());

    RMAWindow<double>::visit_local(
        inputs, {},
        [&](size_t n, const std::vector<const double*>& view, const std::vector<double*>&) {
          if (!n) return;
          const size_t panels = 1 + (n - 1) / panel_rows;
          partial_scratch.assign(panels * stride1, 0.0);
#ifdef _OPENMP
          #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(panels >= 4 && nth > 1)
#endif
          for (size_t p = 0; p < panels; ++p) {
            const size_t pbeg = p * panel_rows;
            const size_t len = std::min<size_t>(panel_rows, n - pbeg);
            double* outp = partial_scratch.data() + p * stride1;
            if (n_cand == 2 && k_act == 2) {
              const double* q0 = view[0] + pbeg;
              const double* q1 = view[1] + pbeg;
              const double* v0 = view[2] + pbeg;
              const double* v1 = view[3] + pbeg;
              const double* r0 = view[4] + pbeg;
              const double* r1 = view[5] + pbeg;
              double s00 = 0.0, s01 = 0.0, s11 = 0.0;
              double g00 = 0.0, g01 = 0.0, g11 = 0.0;
              double h00 = 0.0, h01 = 0.0, h10 = 0.0, h11 = 0.0;
#ifdef _OPENMP
              #pragma omp simd reduction(+:s00, s01, s11, g00, g01, g11, h00, h01, h10, h11)
#endif
              for (size_t el = 0; el < len; ++el) {
                const double a0 = q0[el], a1 = q1[el];
                const double b0 = v0[el], b1 = v1[el];
                const double y0 = r0[el], y1 = r1[el];
                s00 += a0 * a0; s01 += a0 * a1; s11 += a1 * a1;
                g00 += b0 * b0; g01 += b0 * b1; g11 += b1 * b1;
                h00 += b0 * y0; h01 += b0 * y1;
                h10 += b1 * y0; h11 += b1 * y1;
              }
              outp[0] = s00; outp[1] = s01; outp[2] = s11;
              outp[3] = g00; outp[4] = g01; outp[5] = g11;
              outp[6] = h00; outp[7] = h01; outp[8] = h10; outp[9] = h11;
            } else if (n_cand == 1 && k_act == 1) {
              const double* q0 = view[0] + pbeg;
              const double* v0 = view[1] + pbeg;
              const double* r0 = view[2] + pbeg;
              double s00 = 0.0, g00 = 0.0, h00 = 0.0;
#ifdef _OPENMP
              #pragma omp simd reduction(+:s00, g00, h00)
#endif
              for (size_t el = 0; el < len; ++el) {
                const double a0 = q0[el], b0 = v0[el];
                s00 += a0 * a0;
                g00 += b0 * b0;
                h00 += b0 * r0[el];
              }
              outp[0] = s00; outp[1] = g00; outp[2] = h00;
            } else {
              size_t pidx = 0;
              for (size_t c = 0; c < n_cand; ++c) {
                const double* qc = view[c] + pbeg;
                const double* vc = view[n_cand + c] + pbeg;
                for (size_t r = 0; r <= c; ++r) {
                  const double* qr = view[r] + pbeg;
                  const double* vr = view[n_cand + r] + pbeg;
                  double sd = 0.0, gd = 0.0;
#ifdef _OPENMP
                  #pragma omp simd reduction(+:sd, gd)
#endif
                  for (size_t el = 0; el < len; ++el) {
                    sd += qr[el] * qc[el];
                    gd += vr[el] * vc[el];
                  }
                  outp[pidx] = sd;
                  outp[n_pairs + pidx] = gd;
                  ++pidx;
                }
              }
              double* hout = outp + 2 * n_pairs;
              for (size_t c = 0; c < n_cand; ++c) {
                const double* vc = view[n_cand + c] + pbeg;
                for (size_t a = 0; a < k_act; ++a) {
                  const double* ra = view[2 * n_cand + a] + pbeg;
                  double hd = 0.0;
#ifdef _OPENMP
                  #pragma omp simd reduction(+:hd)
#endif
                  for (size_t el = 0; el < len; ++el)
                    hd += vc[el] * ra[el];
                  hout[c * k_act + a] = hd;
                }
              }
            }
          }
          for (size_t p = 0; p < panels; ++p) {
            const double* outp = partial_scratch.data() + p * stride1;
            size_t pidx = 0;
            for (size_t c = 0; c < n_cand; ++c) {
              const size_t col = m_old + c;
              for (size_t r = 0; r <= c; ++r) {
                const size_t row = m_old + r;
                const double sv = outp[pidx];
                const double gv = outp[n_pairs + pidx];
                S_mat[row + ldG * col] += sv;
                G_mat[row + ldG * col] += gv;
                if (row != col) {
                  S_mat[col + ldG * row] += sv;
                  G_mat[col + ldG * row] += gv;
                }
                ++pidx;
              }
            }
            const double* hout = outp + 2 * n_pairs;
            for (size_t c = 0; c < n_cand; ++c) {
              const size_t col = m_old + c;
              for (size_t a = 0; a < k_act; ++a)
                H_mat[col + ldG * active_list[a]] -= hout[c * k_act + a];
            }
          }
        });
  }

  // Pass 2: Old x New (interleaved C_j, Sigma_j streamed once per chunk of <= 6 pairs)
  if (m_old == 0) return;
  constexpr size_t max_pairs = 6;
  for (size_t j_off = 0; j_off < m_old; j_off += max_pairs) {
    const size_t mc = std::min<size_t>(max_pairs, m_old - j_off);
    const size_t stride2 = 2 * mc * n_cand;
    for (size_t s = 0; s < nsec; ++s) {
      bool ok = true;
      for (size_t c = 0; c < n_cand && ok; ++c)
        if (!C_basis[m_old + c]->at(s) || !Sigma_basis[m_old + c]->at(s)) ok = false;
      for (size_t loc = 0; loc < mc && ok; ++loc)
        if (!C_basis[j_off + loc]->at(s) || !Sigma_basis[j_off + loc]->at(s)) ok = false;
      if (!ok) continue;

      std::vector<const RMAWindow<double>*> inputs;
      inputs.reserve(2 * (n_cand + mc));
      for (size_t c = 0; c < n_cand; ++c) inputs.push_back(&C_basis[m_old + c]->at(s)->storage_window());
      for (size_t c = 0; c < n_cand; ++c) inputs.push_back(&Sigma_basis[m_old + c]->at(s)->storage_window());
      for (size_t loc = 0; loc < mc; ++loc) {
        inputs.push_back(&C_basis[j_off + loc]->at(s)->storage_window());
        inputs.push_back(&Sigma_basis[j_off + loc]->at(s)->storage_window());
      }

      RMAWindow<double>::visit_local(
          inputs, {},
          [&](size_t n, const std::vector<const double*>& view, const std::vector<double*>&) {
            if (!n) return;
            const size_t panels = 1 + (n - 1) / panel_rows;
            partial_scratch.assign(panels * stride2, 0.0);
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(panels >= 4 && nth > 1)
#endif
            for (size_t p = 0; p < panels; ++p) {
              const size_t pbeg = p * panel_rows;
              const size_t len = std::min<size_t>(panel_rows, n - pbeg);
              double* outp = partial_scratch.data() + p * stride2;
              if (n_cand == 2) {
                const double* q0 = view[0] + pbeg;
                const double* q1 = view[1] + pbeg;
                const double* v0 = view[2] + pbeg;
                const double* v1 = view[3] + pbeg;
                for (size_t loc = 0; loc < mc; ++loc) {
                  const double* cj = view[4 + 2 * loc] + pbeg;
                  const double* wj = view[4 + 2 * loc + 1] + pbeg;
                  double s0 = 0.0, s1 = 0.0, g0 = 0.0, g1 = 0.0;
#ifdef _OPENMP
                  #pragma omp simd reduction(+:s0, s1, g0, g1)
#endif
                  for (size_t el = 0; el < len; ++el) {
                    const double cv = cj[el];
                    const double wv = wj[el];
                    s0 += cv * q0[el];
                    s1 += cv * q1[el];
                    g0 += wv * v0[el];
                    g1 += wv * v1[el];
                  }
                  outp[4 * loc + 0] = s0;
                  outp[4 * loc + 1] = s1;
                  outp[4 * loc + 2] = g0;
                  outp[4 * loc + 3] = g1;
                }
              } else if (n_cand == 1) {
                const double* q0 = view[0] + pbeg;
                const double* v0 = view[1] + pbeg;
                for (size_t loc = 0; loc < mc; ++loc) {
                  const double* cj = view[2 + 2 * loc] + pbeg;
                  const double* wj = view[2 + 2 * loc + 1] + pbeg;
                  double s0 = 0.0, g0 = 0.0;
#ifdef _OPENMP
                  #pragma omp simd reduction(+:s0, g0)
#endif
                  for (size_t el = 0; el < len; ++el) {
                    s0 += cj[el] * q0[el];
                    g0 += wj[el] * v0[el];
                  }
                  outp[2 * loc + 0] = s0;
                  outp[2 * loc + 1] = g0;
                }
              } else {
                const size_t base = 2 * n_cand;
                for (size_t loc = 0; loc < mc; ++loc) {
                  const double* cj = view[base + 2 * loc] + pbeg;
                  const double* wj = view[base + 2 * loc + 1] + pbeg;
                  double* lo = outp + (2 * n_cand) * loc;
                  for (size_t c = 0; c < n_cand; ++c) {
                    const double* qc = view[c] + pbeg;
                    const double* vc = view[n_cand + c] + pbeg;
                    double sd = 0.0, gd = 0.0;
#ifdef _OPENMP
                    #pragma omp simd reduction(+:sd, gd)
#endif
                    for (size_t el = 0; el < len; ++el) {
                      sd += cj[el] * qc[el];
                      gd += wj[el] * vc[el];
                    }
                    lo[c] = sd;
                    lo[n_cand + c] = gd;
                  }
                }
              }
            }
            for (size_t p = 0; p < panels; ++p) {
              const double* outp = partial_scratch.data() + p * stride2;
              for (size_t loc = 0; loc < mc; ++loc) {
                const size_t row = j_off + loc;
                const double* lo = outp + (2 * n_cand) * loc;
                for (size_t c = 0; c < n_cand; ++c) {
                  const size_t col = m_old + c;
                  const double sv = lo[c];
                  const double gv = lo[n_cand + c];
                  S_mat[row + ldG * col] += sv;
                  S_mat[col + ldG * row] += sv;
                  G_mat[row + ldG * col] += gv;
                  G_mat[col + ldG * row] += gv;
                }
              }
            }
          });
    }
  }
}

// Zero additional full-tensor allocations: in-place sliding-window compaction with exact changed-row Gram refresh:
// Overwrites slots [0 .. r_opt - 1] with C_opt = C * P, Sigma_opt = Sigma * P (using L1-resident
// 256-row panels so reads of old [0..r_opt-1] finish before writes), keeps recent columns
// [keep_beg .. m - 1] disjoint (keep_beg >= r_opt) unmodified, and recomputes exact changed
// (S_oo, S_ok, G_oo, G_ok, H_o) entries while c_opt/w_opt are hot in L1 (zero operator calls!).
void mt_compact_cs_and_refresh_gsh(
    std::vector<std::shared_ptr<MultiTensor_<double>>>& C_basis,
    std::vector<std::shared_ptr<MultiTensor_<double>>>& Sigma_basis,
    const std::vector<double>& P_mat,
    const size_t r_opt,
    const size_t keep_beg,
    const std::vector<const MultiTensor_<double>*>& active_r0_ptrs,
    const std::vector<size_t>& active_list,
    const size_t ldG,
    std::vector<double>& S_mat,
    std::vector<double>& G_mat,
    std::vector<double>& H_mat,
    std::vector<double>& partial_scratch) {
  const size_t m = C_basis.size();
  const size_t k_keep = m - keep_beg;
  const size_t k_act = active_r0_ptrs.size();
  if (r_opt == 0 || r_opt > 4 || keep_beg < r_opt || keep_beg > m)
    throw std::logic_error("mt_compact_cs_and_refresh_gsh: invalid compaction geometry");

  const int nth = ::bagel::thread_budget::worker_threads();
  constexpr size_t panel_rows = 256;
  constexpr size_t max_r = 4;
  const size_t nsec = active_r0_ptrs[0]->nref();
  const size_t n_oo = r_opt * (r_opt + 1) / 2;
  const size_t stride = 2 * n_oo + 2 * r_opt * k_keep + r_opt * k_act;

  std::vector<double> S_oo(n_oo, 0.0), G_oo(n_oo, 0.0);
  std::vector<double> S_ok(r_opt * k_keep, 0.0), G_ok(r_opt * k_keep, 0.0);
  std::vector<double> H_o(r_opt * k_act, 0.0);

  for (size_t s = 0; s < nsec; ++s) {
    double fc[max_r] = {0.0, 0.0, 0.0, 0.0};
    double fw[max_r] = {0.0, 0.0, 0.0, 0.0};
    for (size_t q = 0; q < r_opt; ++q) {
      double sc = 0.0, sw = 0.0;
      for (size_t j = 0; j < m; ++j) {
        const double pj = P_mat[j + m * q];
        sc += pj * C_basis[j]->fac(s);
        sw += pj * Sigma_basis[j]->fac(s);
      }
      fc[q] = sc;
      fw[q] = sw;
    }
    for (size_t q = 0; q < r_opt; ++q) {
      C_basis[q]->fac(s) = fc[q];
      Sigma_basis[q]->fac(s) = fw[q];
    }
    {
      size_t pidx = 0;
      for (size_t q2 = 0; q2 < r_opt; ++q2) {
        for (size_t q1 = 0; q1 <= q2; ++q1) {
          S_oo[pidx] += fc[q1] * fc[q2];
          G_oo[pidx] += fw[q1] * fw[q2];
          ++pidx;
        }
      }
      for (size_t k = 0; k < k_keep; ++k) {
        const double ck = C_basis[keep_beg + k]->fac(s);
        const double wk = Sigma_basis[keep_beg + k]->fac(s);
        for (size_t q = 0; q < r_opt; ++q) {
          S_ok[q + r_opt * k] += fc[q] * ck;
          G_ok[q + r_opt * k] += fw[q] * wk;
        }
      }
      for (size_t a = 0; a < k_act; ++a) {
        const double rf = active_r0_ptrs[a]->fac(s);
        for (size_t q = 0; q < r_opt; ++q)
          H_o[q + r_opt * a] += fw[q] * rf;
      }
    }

    bool ok = true;
    for (size_t j = 0; j < m && ok; ++j)
      if (!C_basis[j]->at(s) || !Sigma_basis[j]->at(s)) ok = false;
    for (size_t a = 0; a < k_act && ok; ++a)
      if (!active_r0_ptrs[a]->at(s)) ok = false;
    if (!ok) continue;

    std::vector<const RMAWindow<double>*> inputs;
    inputs.reserve(2 * m + k_act);
    for (size_t j = 0; j < m; ++j) inputs.push_back(&C_basis[j]->at(s)->storage_window());
    for (size_t j = 0; j < m; ++j) inputs.push_back(&Sigma_basis[j]->at(s)->storage_window());
    for (size_t a = 0; a < k_act; ++a) inputs.push_back(&active_r0_ptrs[a]->at(s)->storage_window());
    std::vector<RMAWindow<double>*> outputs;
    outputs.reserve(2 * r_opt);
    for (size_t q = 0; q < r_opt; ++q) outputs.push_back(&C_basis[q]->at(s)->storage_window());
    for (size_t q = 0; q < r_opt; ++q) outputs.push_back(&Sigma_basis[q]->at(s)->storage_window());

    RMAWindow<double>::visit_local(
        inputs, outputs,
        [&](size_t n, const std::vector<const double*>& view, const std::vector<double*>& write) {
          if (!n) return;
          const size_t panels = 1 + (n - 1) / panel_rows;
          partial_scratch.assign(panels * stride, 0.0);
#ifdef _OPENMP
          #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(panels >= 4 && nth > 1)
#endif
          for (size_t p = 0; p < panels; ++p) {
            const size_t pbeg = p * panel_rows;
            const size_t len = std::min<size_t>(panel_rows, n - pbeg);
            double c_opt[max_r][panel_rows];
            double w_opt[max_r][panel_rows];
            for (size_t q = 0; q < r_opt; ++q) {
              std::fill_n(c_opt[q], len, 0.0);
              std::fill_n(w_opt[q], len, 0.0);
            }
            // Phase 1: accumulate all r_opt optimal panels BEFORE overwriting [0..r_opt-1]
            if (r_opt == 2) {
              for (size_t j = 0; j < m; ++j) {
                const double p0 = P_mat[j];
                const double p1 = P_mat[j + m];
                if (p0 == 0.0 && p1 == 0.0) continue;
                const double* cj = view[j] + pbeg;
                const double* wj = view[m + j] + pbeg;
#ifdef _OPENMP
                #pragma omp simd
#endif
                for (size_t el = 0; el < len; ++el) {
                  const double cv = cj[el];
                  const double wv = wj[el];
                  c_opt[0][el] += p0 * cv;
                  c_opt[1][el] += p1 * cv;
                  w_opt[0][el] += p0 * wv;
                  w_opt[1][el] += p1 * wv;
                }
              }
            } else if (r_opt == 1) {
              for (size_t j = 0; j < m; ++j) {
                const double p0 = P_mat[j];
                if (p0 == 0.0) continue;
                const double* cj = view[j] + pbeg;
                const double* wj = view[m + j] + pbeg;
#ifdef _OPENMP
                #pragma omp simd
#endif
                for (size_t el = 0; el < len; ++el) {
                  c_opt[0][el] += p0 * cj[el];
                  w_opt[0][el] += p0 * wj[el];
                }
              }
            } else {
              for (size_t j = 0; j < m; ++j) {
                const double* cj = view[j] + pbeg;
                const double* wj = view[m + j] + pbeg;
                for (size_t q = 0; q < r_opt; ++q) {
                  const double pq = P_mat[j + m * q];
                  if (pq == 0.0) continue;
                  double* co = c_opt[q];
                  double* wo = w_opt[q];
#ifdef _OPENMP
                  #pragma omp simd
#endif
                  for (size_t el = 0; el < len; ++el) {
                    co[el] += pq * cj[el];
                    wo[el] += pq * wj[el];
                  }
                }
              }
            }

            // Phase 2: write compacted optimal vectors in-place into retired slots [0..r_opt-1]
            for (size_t q = 0; q < r_opt; ++q) {
              std::copy_n(c_opt[q], len, write[q] + pbeg);
              std::copy_n(w_opt[q], len, write[r_opt + q] + pbeg);
            }

            // Phase 3: compute exact changed-row (S_oo, G_oo, S_ok, G_ok, H_o) in L1
            double* outp = partial_scratch.data() + p * stride;
            size_t pidx = 0;
            for (size_t q2 = 0; q2 < r_opt; ++q2) {
              const double* c2 = c_opt[q2];
              const double* w2 = w_opt[q2];
              for (size_t q1 = 0; q1 <= q2; ++q1) {
                const double* c1 = c_opt[q1];
                const double* w1 = w_opt[q1];
                double sd = 0.0, gd = 0.0;
#ifdef _OPENMP
                #pragma omp simd reduction(+:sd, gd)
#endif
                for (size_t el = 0; el < len; ++el) {
                  sd += c1[el] * c2[el];
                  gd += w1[el] * w2[el];
                }
                outp[pidx] = sd;
                outp[n_oo + pidx] = gd;
                ++pidx;
              }
            }
            double* ok_s_out = outp + 2 * n_oo;
            double* ok_g_out = ok_s_out + r_opt * k_keep;
            for (size_t k = 0; k < k_keep; ++k) {
              const double* ck = view[keep_beg + k] + pbeg;
              const double* wk = view[m + keep_beg + k] + pbeg;
              if (r_opt == 2) {
                double s0 = 0.0, s1 = 0.0, g0 = 0.0, g1 = 0.0;
#ifdef _OPENMP
                #pragma omp simd reduction(+:s0, s1, g0, g1)
#endif
                for (size_t el = 0; el < len; ++el) {
                  const double cv = ck[el], wv = wk[el];
                  s0 += c_opt[0][el] * cv; s1 += c_opt[1][el] * cv;
                  g0 += w_opt[0][el] * wv; g1 += w_opt[1][el] * wv;
                }
                ok_s_out[0 + 2 * k] = s0; ok_s_out[1 + 2 * k] = s1;
                ok_g_out[0 + 2 * k] = g0; ok_g_out[1 + 2 * k] = g1;
              } else {
                for (size_t q = 0; q < r_opt; ++q) {
                  const double* cq = c_opt[q];
                  const double* wq = w_opt[q];
                  double sd = 0.0, gd = 0.0;
#ifdef _OPENMP
                  #pragma omp simd reduction(+:sd, gd)
#endif
                  for (size_t el = 0; el < len; ++el) {
                    sd += cq[el] * ck[el];
                    gd += wq[el] * wk[el];
                  }
                  ok_s_out[q + r_opt * k] = sd;
                  ok_g_out[q + r_opt * k] = gd;
                }
              }
            }
            double* ho_out = ok_g_out + r_opt * k_keep;
            for (size_t a = 0; a < k_act; ++a) {
              const double* ra = view[2 * m + a] + pbeg;
              if (r_opt == 2) {
                double h0 = 0.0, h1 = 0.0;
#ifdef _OPENMP
                #pragma omp simd reduction(+:h0, h1)
#endif
                for (size_t el = 0; el < len; ++el) {
                  const double rv = ra[el];
                  h0 += w_opt[0][el] * rv;
                  h1 += w_opt[1][el] * rv;
                }
                ho_out[0 + 2 * a] = h0;
                ho_out[1 + 2 * a] = h1;
              } else {
                for (size_t q = 0; q < r_opt; ++q) {
                  const double* wq = w_opt[q];
                  double hd = 0.0;
#ifdef _OPENMP
                  #pragma omp simd reduction(+:hd)
#endif
                  for (size_t el = 0; el < len; ++el)
                    hd += wq[el] * ra[el];
                  ho_out[q + r_opt * a] = hd;
                }
              }
            }
          }
          for (size_t p = 0; p < panels; ++p) {
            const double* outp = partial_scratch.data() + p * stride;
            for (size_t i = 0; i < n_oo; ++i) {
              S_oo[i] += outp[i];
              G_oo[i] += outp[n_oo + i];
            }
            const double* ok_s_out = outp + 2 * n_oo;
            const double* ok_g_out = ok_s_out + r_opt * k_keep;
            for (size_t i = 0; i < r_opt * k_keep; ++i) {
              S_ok[i] += ok_s_out[i];
              G_ok[i] += ok_g_out[i];
            }
            const double* ho_out = ok_g_out + r_opt * k_keep;
            for (size_t i = 0; i < r_opt * k_act; ++i)
              H_o[i] += ho_out[i];
          }
        });
  }

  // Save kept recent-recent blocks before rewriting S_mat, G_mat, H_mat
  std::vector<double> S_kk(k_keep * k_keep, 0.0), G_kk(k_keep * k_keep, 0.0);
  std::vector<double> H_k(k_keep * k_act, 0.0);
  for (size_t k2 = 0; k2 < k_keep; ++k2) {
    for (size_t k1 = 0; k1 < k_keep; ++k1) {
      S_kk[k1 + k_keep * k2] = S_mat[(keep_beg + k1) + ldG * (keep_beg + k2)];
      G_kk[k1 + k_keep * k2] = G_mat[(keep_beg + k1) + ldG * (keep_beg + k2)];
    }
  }
  for (size_t a = 0; a < k_act; ++a) {
    const size_t t_a = active_list[a];
    for (size_t k = 0; k < k_keep; ++k)
      H_k[k + k_keep * a] = H_mat[(keep_beg + k) + ldG * t_a];
  }

  std::fill(S_mat.begin(), S_mat.end(), 0.0);
  std::fill(G_mat.begin(), G_mat.end(), 0.0);
  std::fill(H_mat.begin(), H_mat.end(), 0.0);
  {
    size_t pidx = 0;
    for (size_t q2 = 0; q2 < r_opt; ++q2) {
      for (size_t q1 = 0; q1 <= q2; ++q1) {
        S_mat[q1 + ldG * q2] = S_oo[pidx];
        S_mat[q2 + ldG * q1] = S_oo[pidx];
        G_mat[q1 + ldG * q2] = G_oo[pidx];
        G_mat[q2 + ldG * q1] = G_oo[pidx];
        ++pidx;
      }
    }
    for (size_t k = 0; k < k_keep; ++k) {
      const size_t col = r_opt + k;
      for (size_t q = 0; q < r_opt; ++q) {
        S_mat[q + ldG * col] = S_ok[q + r_opt * k];
        S_mat[col + ldG * q] = S_ok[q + r_opt * k];
        G_mat[q + ldG * col] = G_ok[q + r_opt * k];
        G_mat[col + ldG * q] = G_ok[q + r_opt * k];
      }
    }
    for (size_t k2 = 0; k2 < k_keep; ++k2) {
      for (size_t k1 = 0; k1 < k_keep; ++k1) {
        S_mat[(r_opt + k1) + ldG * (r_opt + k2)] = S_kk[k1 + k_keep * k2];
        G_mat[(r_opt + k1) + ldG * (r_opt + k2)] = G_kk[k1 + k_keep * k2];
      }
    }
    for (size_t a = 0; a < k_act; ++a) {
      const size_t t_a = active_list[a];
      for (size_t q = 0; q < r_opt; ++q)
        H_mat[q + ldG * t_a] = -H_o[q + r_opt * a];
      for (size_t k = 0; k < k_keep; ++k)
        H_mat[(r_opt + k) + ldG * t_a] = H_k[k + k_keep * a];
    }
  }
}

// Blocked multi-target rank-k update: dsts[j] = (overwrite[j] ? 0 : dsts[j]) + sign * sum_i coeffs[i + ldC * j] * basis[i],
// optionally fusing post-update L2 norms into norms_out on the final chunk.
void mt_block_axpy_parallel(const std::vector<std::shared_ptr<MultiTensor_<double>>>& basis,
                            const size_t count,
                            const std::vector<double>& coeffs,
                            const size_t ldC,
                            const std::vector<MultiTensor_<double>*>& dsts,
                            const double sign = 1.0,
                            std::vector<double>* norms_out = nullptr,
                            const std::vector<uint8_t>* overwrite_dst = nullptr) {
  const size_t k = dsts.size();
  if (k == 0) return;
  if (count == 0) {
    for (size_t j = 0; j < k; ++j) {
      if (overwrite_dst && (*overwrite_dst)[j])
        ::bagel::SMITH::CASPT2::parallel_zero_multitensor(*dsts[j]);
    }
    if (norms_out) {
      norms_out->resize(k);
      for (size_t j = 0; j < k; ++j)
        (*norms_out)[j] = mt_norm_parallel(*dsts[j]);
    }
    return;
  }
  const int nth = ::bagel::thread_budget::worker_threads();
  constexpr size_t panel_rows = 1024;
  constexpr size_t max_c_chunk = 12;
  const size_t nsec = dsts[0]->nref();
  std::vector<double> norm2(norms_out ? k : 0, 0.0);
  for (size_t c_off = 0; c_off < count; c_off += max_c_chunk) {
    const size_t mc = std::min<size_t>(max_c_chunk, count - c_off);
    const bool is_first = (c_off == 0);
    const bool is_last = (c_off + mc == count);
    bool any_nz = false;
    for (size_t j = 0; j < k && !any_nz; ++j)
      for (size_t i = 0; i < mc; ++i)
        if (coeffs[(c_off + i) + ldC * j] != 0.0) { any_nz = true; break; }
    bool any_ow = false;
    if (is_first && overwrite_dst) {
      for (size_t j = 0; j < k; ++j)
        if ((*overwrite_dst)[j]) { any_ow = true; break; }
    }
    if (!any_nz && !any_ow && !(is_last && norms_out)) continue;

    for (size_t s = 0; s < nsec; ++s) {
      for (size_t j = 0; j < k; ++j) {
        double fsum = 0.0;
        for (size_t i = 0; i < mc; ++i)
          fsum += (sign * coeffs[(c_off + i) + ldC * j]) * basis[c_off + i]->fac(s);
        if (is_first && overwrite_dst && (*overwrite_dst)[j])
          dsts[j]->fac(s) = fsum;
        else
          dsts[j]->fac(s) += fsum;
        if (is_last && norms_out)
          norm2[j] += dsts[j]->fac(s) * dsts[j]->fac(s);
      }
      bool all_present = true;
      for (size_t j = 0; j < k && all_present; ++j)
        if (!dsts[j]->at(s)) all_present = false;
      for (size_t i = 0; i < mc && all_present; ++i)
        if (!basis[c_off + i]->at(s)) all_present = false;
      if (!all_present) continue;
      std::vector<const RMAWindow<double>*> inputs;
      inputs.reserve(mc);
      for (size_t i = 0; i < mc; ++i)
        inputs.push_back(&basis[c_off + i]->at(s)->storage_window());
      std::vector<RMAWindow<double>*> outputs;
      outputs.reserve(k);
      for (size_t j = 0; j < k; ++j)
        outputs.push_back(&dsts[j]->at(s)->storage_window());
      RMAWindow<double>::visit_local(
          inputs, outputs,
          [&](size_t n, const std::vector<const double*>& view, const std::vector<double*>& write) {
            if (!n) return;
            const size_t panels = 1 + (n - 1) / panel_rows;
            std::vector<double> partial((is_last && norms_out) ? (panels * k) : 0, 0.0);
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(panels >= 4 && nth > 1)
#endif
            for (size_t p = 0; p < panels; ++p) {
              const size_t pbeg = p * panel_rows;
              const size_t len = std::min<size_t>(panel_rows, n - pbeg);
              if (any_ow) {
                for (size_t j = 0; j < k; ++j) {
                  if ((*overwrite_dst)[j])
                    std::fill_n(write[j] + pbeg, len, 0.0);
                }
              }
              if (any_nz) {
                if (k == 2) {
                  double* d0 = write[0] + pbeg;
                  double* d1 = write[1] + pbeg;
                  for (size_t i = 0; i < mc; ++i) {
                    const double c0 = sign * coeffs[(c_off + i) + ldC * 0];
                    const double c1 = sign * coeffs[(c_off + i) + ldC * 1];
                    if (c0 == 0.0 && c1 == 0.0) continue;
                    const double* bi = view[i] + pbeg;
#ifdef _OPENMP
                    #pragma omp simd
#endif
                    for (size_t el = 0; el < len; ++el) {
                      const double bv = bi[el];
                      d0[el] += c0 * bv;
                      d1[el] += c1 * bv;
                    }
                  }
                } else if (k == 3) {
                  double* d0 = write[0] + pbeg;
                  double* d1 = write[1] + pbeg;
                  double* d2 = write[2] + pbeg;
                  for (size_t i = 0; i < mc; ++i) {
                    const double c0 = sign * coeffs[(c_off + i) + ldC * 0];
                    const double c1 = sign * coeffs[(c_off + i) + ldC * 1];
                    const double c2 = sign * coeffs[(c_off + i) + ldC * 2];
                    if (c0 == 0.0 && c1 == 0.0 && c2 == 0.0) continue;
                    const double* bi = view[i] + pbeg;
#ifdef _OPENMP
                    #pragma omp simd
#endif
                    for (size_t el = 0; el < len; ++el) {
                      const double bv = bi[el];
                      d0[el] += c0 * bv;
                      d1[el] += c1 * bv;
                      d2[el] += c2 * bv;
                    }
                  }
                } else if (k == 4) {
                  double* d0 = write[0] + pbeg;
                  double* d1 = write[1] + pbeg;
                  double* d2 = write[2] + pbeg;
                  double* d3 = write[3] + pbeg;
                  for (size_t i = 0; i < mc; ++i) {
                    const double c0 = sign * coeffs[(c_off + i) + ldC * 0];
                    const double c1 = sign * coeffs[(c_off + i) + ldC * 1];
                    const double c2 = sign * coeffs[(c_off + i) + ldC * 2];
                    const double c3 = sign * coeffs[(c_off + i) + ldC * 3];
                    if (c0 == 0.0 && c1 == 0.0 && c2 == 0.0 && c3 == 0.0) continue;
                    const double* bi = view[i] + pbeg;
#ifdef _OPENMP
                    #pragma omp simd
#endif
                    for (size_t el = 0; el < len; ++el) {
                      const double bv = bi[el];
                      d0[el] += c0 * bv;
                      d1[el] += c1 * bv;
                      d2[el] += c2 * bv;
                      d3[el] += c3 * bv;
                    }
                  }
                } else {
                  for (size_t i = 0; i < mc; ++i) {
                    const double* bi = view[i] + pbeg;
                    for (size_t j = 0; j < k; ++j) {
                      const double cj = sign * coeffs[(c_off + i) + ldC * j];
                      if (cj == 0.0) continue;
                      double* dj = write[j] + pbeg;
#ifdef _OPENMP
                      #pragma omp simd
#endif
                      for (size_t el = 0; el < len; ++el)
                        dj[el] += cj * bi[el];
                    }
                  }
                }
              }
              if (is_last && norms_out) {
                double* np = partial.data() + p * k;
                for (size_t j = 0; j < k; ++j) {
                  const double* dj = write[j] + pbeg;
                  double loc = 0.0;
#ifdef _OPENMP
                  #pragma omp simd reduction(+:loc)
#endif
                  for (size_t el = 0; el < len; ++el)
                    loc += dj[el] * dj[el];
                  np[j] = loc;
                }
              }
            }
            if (is_last && norms_out) {
              for (size_t p = 0; p < panels; ++p)
                for (size_t j = 0; j < k; ++j)
                  norm2[j] += partial[p * k + j];
            }
          });
    }
  }
  if (norms_out) {
    norms_out->resize(k);
    for (size_t j = 0; j < k; ++j)
      (*norms_out)[j] = std::sqrt(norm2[j]);
  }
}

// Fused multi-target residual norm + denominator preconditioning (eliminates r[a] storage!):
// Streams Sigma[0..m-1] ONCE per 512-row L1-resident panel across all 1 <= k <= 4 active targets,
// computes dview panel ONCE per panel, evaluates r_val = r0[a] + Sigma * alpha[a], accumulates
// exact ||r_val||_2, writes p_outs[a] = r_val * (-(1.0 / (dv*dv + shift2))) + ||p_outs[a]||_2,
// and for k == 2 optionally accumulates <p_outs[0], p_outs[1]> in L1 registers for free.
void mt_combine_res_and_precond_batch(const std::vector<const MultiTensor_<double>*>& r0s,
                                      const std::vector<std::shared_ptr<MultiTensor_<double>>>& sigma,
                                      const std::vector<const double*>& alphas,
                                      const ::bagel::SMITH::CASPT2::DenominatorView& dview,
                                      const int istate,
                                      const double shift2,
                                      const std::vector<MultiTensor_<double>*>& p_outs,
                                      std::vector<double>& res_norms_out,
                                      std::vector<double>& p_norms_out,
                                      double* p01_out = nullptr,
                                      std::vector<double>* partial_scratch = nullptr) {
  const size_t k = r0s.size();
  const size_t m = sigma.size();
  res_norms_out.assign(k, 0.0);
  p_norms_out.assign(k, 0.0);
  if (p01_out) *p01_out = 0.0;
  if (k == 0) return;
  if (k > 4)
    throw std::logic_error("mt_combine_res_and_precond_batch: active target count exceeds 4");

  const int nth = ::bagel::thread_budget::worker_threads();
  constexpr size_t panel_rows = 512;
  constexpr size_t max_k = 4;
  std::vector<double> res_norm2(k, 0.0);
  std::vector<double> p_norm2(k, 0.0);
  double p01_acc = 0.0;
  std::vector<double> local_scratch;
  std::vector<double>& pbuf = partial_scratch ? *partial_scratch : local_scratch;
  const bool want_p01 = (k == 2 && p01_out != nullptr);
  const size_t p_stride = 2 * k + (want_p01 ? 1 : 0);

  const size_t nref = r0s[0]->nref();
  for (size_t s = 0; s < nref; ++s) {
    for (size_t a = 0; a < k; ++a) {
      double fr = r0s[a]->fac(s);
      for (size_t j = 0; j < m; ++j)
        fr += alphas[a][j] * sigma[j]->fac(s);
      res_norm2[a] += fr * fr;
      p_outs[a]->fac(s) = 0.0;
    }
    if (s >= static_cast<size_t>(Excitations::total)) continue;
    bool all_present = true;
    for (size_t a = 0; a < k && all_present; ++a)
      if (!r0s[a]->at(s) || !p_outs[a]->at(s)) all_present = false;
    for (size_t j = 0; j < m && all_present; ++j)
      if (!sigma[j]->at(s)) all_present = false;
    if (!all_present) continue;

    std::vector<const RMAWindow<double>*> inputs;
    inputs.reserve(m + k);
    for (size_t j = 0; j < m; ++j)
      inputs.push_back(&sigma[j]->at(s)->storage_window());
    for (size_t a = 0; a < k; ++a)
      inputs.push_back(&r0s[a]->at(s)->storage_window());
    std::vector<RMAWindow<double>*> outputs;
    outputs.reserve(k);
    for (size_t a = 0; a < k; ++a)
      outputs.push_back(&p_outs[a]->at(s)->storage_window());

    const int iext = static_cast<int>(s);
    RMAWindow<double>::visit_local(
        inputs, outputs,
        [&](size_t n, const std::vector<const double*>& view, const std::vector<double*>& write) {
          if (!n) return;
          const size_t panels = 1 + (n - 1) / panel_rows;
          pbuf.assign(panels * p_stride, 0.0);
#ifdef _OPENMP
          #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(panels >= 4 && nth > 1)
#endif
          for (size_t p = 0; p < panels; ++p) {
            const size_t pbeg = p * panel_rows;
            const size_t len = std::min<size_t>(panel_rows, n - pbeg);
            double d_panel[panel_rows];
            double r_buf[max_k][panel_rows];
            dview.fill_panel(istate, iext, pbeg, len, d_panel);
#ifdef _OPENMP
            #pragma omp simd
#endif
            for (size_t el = 0; el < len; ++el) {
              const double dv = d_panel[el];
              d_panel[el] = -(1.0 / (dv * dv + shift2));
            }
            for (size_t a = 0; a < k; ++a) {
              const double* r0p = view[m + a] + pbeg;
              double* rba = r_buf[a];
#ifdef _OPENMP
              #pragma omp simd
#endif
              for (size_t el = 0; el < len; ++el)
                rba[el] = r0p[el];
            }
            for (size_t j = 0; j < m; ++j) {
              const double* sj = view[j] + pbeg;
              if (k == 2) {
                const double a0 = alphas[0][j];
                const double a1 = alphas[1][j];
                if (a0 == 0.0 && a1 == 0.0) continue;
                double* rb0 = r_buf[0];
                double* rb1 = r_buf[1];
#ifdef _OPENMP
                #pragma omp simd
#endif
                for (size_t el = 0; el < len; ++el) {
                  const double sv = sj[el];
                  rb0[el] += a0 * sv;
                  rb1[el] += a1 * sv;
                }
              } else if (k == 3) {
                const double a0 = alphas[0][j];
                const double a1 = alphas[1][j];
                const double a2 = alphas[2][j];
                if (a0 == 0.0 && a1 == 0.0 && a2 == 0.0) continue;
                double* rb0 = r_buf[0];
                double* rb1 = r_buf[1];
                double* rb2 = r_buf[2];
#ifdef _OPENMP
                #pragma omp simd
#endif
                for (size_t el = 0; el < len; ++el) {
                  const double sv = sj[el];
                  rb0[el] += a0 * sv;
                  rb1[el] += a1 * sv;
                  rb2[el] += a2 * sv;
                }
              } else if (k == 4) {
                const double a0 = alphas[0][j];
                const double a1 = alphas[1][j];
                const double a2 = alphas[2][j];
                const double a3 = alphas[3][j];
                if (a0 == 0.0 && a1 == 0.0 && a2 == 0.0 && a3 == 0.0) continue;
                double* rb0 = r_buf[0];
                double* rb1 = r_buf[1];
                double* rb2 = r_buf[2];
                double* rb3 = r_buf[3];
#ifdef _OPENMP
                #pragma omp simd
#endif
                for (size_t el = 0; el < len; ++el) {
                  const double sv = sj[el];
                  rb0[el] += a0 * sv;
                  rb1[el] += a1 * sv;
                  rb2[el] += a2 * sv;
                  rb3[el] += a3 * sv;
                }
              } else {
                const double a0 = alphas[0][j];
                if (a0 == 0.0) continue;
                double* rb0 = r_buf[0];
#ifdef _OPENMP
                #pragma omp simd
#endif
                for (size_t el = 0; el < len; ++el)
                  rb0[el] += a0 * sj[el];
              }
            }
            double* outp = pbuf.data() + p * p_stride;
            if (want_p01) {
              const double* rb0 = r_buf[0];
              const double* rb1 = r_buf[1];
              double* po0 = write[0] + pbeg;
              double* po1 = write[1] + pbeg;
              double r20 = 0.0, r21 = 0.0, p20 = 0.0, p21 = 0.0, d01 = 0.0;
#ifdef _OPENMP
              #pragma omp simd reduction(+:r20, r21, p20, p21, d01)
#endif
              for (size_t el = 0; el < len; ++el) {
                const double rv0 = rb0[el];
                const double rv1 = rb1[el];
                const double dp = d_panel[el];
                const double pv0 = rv0 * dp;
                const double pv1 = rv1 * dp;
                po0[el] = pv0;
                po1[el] = pv1;
                r20 += rv0 * rv0;
                r21 += rv1 * rv1;
                p20 += pv0 * pv0;
                p21 += pv1 * pv1;
                d01 += pv0 * pv1;
              }
              outp[0] = r20; outp[1] = r21;
              outp[2] = p20; outp[3] = p21;
              outp[4] = d01;
            } else {
              for (size_t a = 0; a < k; ++a) {
                const double* rba = r_buf[a];
                double* po = write[a] + pbeg;
                double r2 = 0.0, p2 = 0.0;
#ifdef _OPENMP
                #pragma omp simd reduction(+:r2, p2)
#endif
                for (size_t el = 0; el < len; ++el) {
                  const double rv = rba[el];
                  const double pv = rv * d_panel[el];
                  po[el] = pv;
                  r2 += rv * rv;
                  p2 += pv * pv;
                }
                outp[a] = r2;
                outp[k + a] = p2;
              }
            }
          }
          // Deterministic ordered panel reduction
          for (size_t p = 0; p < panels; ++p) {
            const double* outp = pbuf.data() + p * p_stride;
            for (size_t a = 0; a < k; ++a) {
              res_norm2[a] += outp[a];
              p_norm2[a] += outp[k + a];
            }
            if (want_p01)
              p01_acc += outp[2 * k];
          }
        });
  }
  for (size_t a = 0; a < k; ++a) {
    res_norms_out[a] = std::sqrt(res_norm2[a]);
    p_norms_out[a] = std::sqrt(p_norm2[a]);
  }
  if (p01_out) *p01_out = p01_acc;
}

double mt_max_abs_diff(const MultiTensor_<double>& a,
                       const MultiTensor_<double>& b,
                       double& max_ref_out,
                       const int max_sectors = -1,
                       int* max_sec_out = nullptr,
                       size_t* max_idx_out = nullptr) {
  max_ref_out = 0.0;
  double max_diff = 0.0;
  if (max_sec_out) *max_sec_out = -1;
  if (max_idx_out) *max_idx_out = 0;
  size_t nsec = std::min(a.nref(), b.nref());
  if (max_sectors >= 0)
    nsec = std::min<size_t>(nsec, static_cast<size_t>(max_sectors));
  for (size_t s = 0; s < nsec; ++s) {
    const double fa = a.fac(s);
    const double fb = b.fac(s);
    if (!std::isfinite(fa) || !std::isfinite(fb)) {
      if (max_sec_out) *max_sec_out = static_cast<int>(s);
      return std::numeric_limits<double>::quiet_NaN();
    }
    const double fd = std::abs(fa - fb);
    if (fd > max_diff) {
      max_diff = fd;
      if (max_sec_out) *max_sec_out = static_cast<int>(s);
      if (max_idx_out) *max_idx_out = 0;
    }
    max_ref_out = std::max(max_ref_out, std::abs(fb));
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
      const double va = pa[j];
      const double vb = pb[j];
      if (!std::isfinite(va) || !std::isfinite(vb)) {
        if (max_sec_out) *max_sec_out = static_cast<int>(s);
        if (max_idx_out) *max_idx_out = j;
        return std::numeric_limits<double>::quiet_NaN();
      }
      const double d = std::abs(va - vb);
      if (d > max_diff) {
        max_diff = d;
        if (max_sec_out) *max_sec_out = static_cast<int>(s);
        if (max_idx_out) *max_idx_out = j;
      }
      const double rv = std::abs(vb);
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
  struct ChunkPlan {
    bool source = false; // Column M of the fixed-L source map, never a user request.
    std::vector<std::pair<int, int>> uniq_targets;
    std::map<std::pair<int, int>, int> target_counts;
    int max_block_sub = 12;
    bool solved = false;
    bool failed = false;
  };
  std::mutex exec_mtx;  // serializes lazy chunk execution (strict lock order: exec_mtx -> mtx)
  std::mutex mtx;
  std::map<std::pair<int, int>, Entry> entries;
  std::vector<ChunkPlan> chunks;
  // Own only the orthogonal directions for this operator. Do not cache
  // recovered aibj when the Schur complement is eligible.
  std::vector<std::shared_ptr<Orthogonal_Basis>> directions;
  std::vector<std::vector<double>> source_true_err;
  size_t total_input_targets = 0;
  bool check_mode = false;
  bool allow_singleton_chunks = false;
  bool use_aibj_schur = false;
  bool keep_a1_ctx = false;
  bool keep_schur_corr = false;
  int effective_max_recycle = 0;
  size_t full_ortho_bytes = 0;
  size_t eff_ortho_bytes = 0;
  size_t aibj_bytes = 0;
  size_t a1_setup_bytes = 0;
  size_t a1_rhs_ws_bytes = 0;
  ::bagel::thread_budget::StateSchedule seq_sched;
  int seq_waves = 1;
  bool can_state_par = false;
  std::vector<std::shared_ptr<OrthogonalResidualContext>> a1_ctxs;
  std::vector<std::shared_ptr<MultiTensor_<double>>> schur_corr_bases;
  std::vector<uint8_t> state_use_schur;
  std::vector<double> state_wall_hint;
};

struct FockFactorCache {
  std::mutex mtx;
  bool batch_active = false;
  const void* df_key = nullptr;
  const double* coeff_key = nullptr;
  int act_off = -1;
  int nact = -1;
  size_t bytes = 0;
  size_t builds = 0;
  std::unique_ptr<xms_memory::Workspace> active_charge;
  std::shared_ptr<const DFHalfDist> active_half;
  void clear() {
    std::lock_guard<std::mutex> lk(mtx);
    batch_active = false;
    active_half.reset();
    active_charge.reset();
    df_key = nullptr;
    coeff_key = nullptr;
    act_off = -1;
    nact = -1;
    bytes = 0;
    builds = 0;
  }
};
}  // namespace CASPT2
}  // namespace SMITH
}  // namespace bagel

CASPT2::CASPT2::CASPT2(shared_ptr<const SMITH_Info<double>> ref) : SpinFreeMethod(ref) {
  eig_ = f1_->diag();
  nstates_ = info_->nact() ? ref->ciwfn()->nstates() : 1;

  const bool zero_aibj = ::bagel::SMITH::CASPT2::is_aibj_stream_v2(v2_.get());
  const bool defer_t2all = zero_aibj || (solver_mem_opt_enabled() && mpi__->size() == 1 && info_->sssr()
                        && info_->orthogonal_basis());
  const bool defer_rall = zero_aibj || (defer_t2all && projected_residual_enabled(*info_));
  // MS-CASPT2: t2 and s as MultiTensor (t2all, sall)
  for (int i = 0; i != nstates_; ++i) {
    auto tmp = make_shared<MultiTensor>(nstates_);
    auto tmp2 = make_shared<MultiTensor>(nstates_);
    for (int j = 0; j != nstates_; ++j)
      if (!info_->sssr() || i == j) {
        if (!defer_t2all)
          (*tmp)[j] = init_amplitude();
        if (zero_aibj) {
          (*tmp2)[j] = make_residual_no_aibj(*v2_, closed_, active_, virt_);
          if (!(*tmp2)[j]) (*tmp2)[j] = init_residual();
        } else {
          (*tmp2)[j] = init_residual();
        }
      }
    t2all_.push_back(tmp);
    sall_.push_back(tmp2);
    rall_.push_back(defer_rall ? make_shared<MultiTensor>(nstates_) : tmp2->clone());
  }
  energy_.resize(nstates_);
  pt2energy_.resize(nstates_);
  fock_factor_cache_ = std::make_shared<FockFactorCache>();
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
  aibj_pass2_norm_ = cas.aibj_pass2_norm_;
  aibj_pass2_cx_ = cas.aibj_pass2_cx_;
  aibj_lambda_schur_corr_ = cas.aibj_lambda_schur_corr_;
  aibj_schur_corr_folded_ = cas.aibj_schur_corr_folded_;

  // sall is changed in gradient and nacme codes while the others are not
  t2all_ = cas.t2all_;
  t_orthogonal_ = cas.t_orthogonal_;
  lambda_batch_cache_ = cas.lambda_batch_cache_;
  fock_factor_cache_ = cas.fock_factor_cache_;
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
  fock_factor_cache_.reset();
  energy_.clear();
  aibj_pass2_norm_.clear();
  aibj_pass2_cx_.clear();
  aibj_lambda_schur_corr_.clear();
  aibj_schur_corr_folded_ = false;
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
  const bool zero_aibj = ::bagel::SMITH::CASPT2::is_aibj_stream_v2(v2_.get());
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
        obj.s && obj.h1_ && obj.v2_ && obj.s->storage_window().is_local_storage() &&
        obj.h1_->storage_window().is_local_storage() && obj.v2_->storage_window().is_local_storage()) {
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
          shared_ptr<Queue> sourceq = make_fast_sourceq(*worker, false, !zero_aibj);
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
        shared_ptr<Queue> sourceq = make_fast_sourceq(*this, false, !zero_aibj && (jst == istate));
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
  trace_amplitudes("pt2", "T", t2all_, t_orthogonal_);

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
      ((ortho_norm_mode != "off") || zero_aibj) && info_->sssr() && info_->orthogonal_basis() && t_orthogonal_ && mpi__->size() == 1;
  for (int istate = 0; istate != nstates_; ++istate) {
    double norm = 0.0;
    if (can_ortho_norm) {
      norm = t_orthogonal_->metric_dot(*t_orthogonal_, istate, 2);
      if (zero_aibj && istate < static_cast<int>(aibj_pass2_norm_.size()))
        norm += aibj_pass2_norm_[istate];
      if (ortho_norm_mode == "check" && !zero_aibj) {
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
      if (projected_residual_enabled(*info_) && t_orthogonal_ &&
          (zero_aibj || is_state_converged(t_orthogonal_.get(), istate))) {
        const double shift2 = info_->shift() * info_->shift();
        const bool use_fast_pow1 = ((ortho_norm_mode != "off") || zero_aibj) && info_->sssr() && mpi__->size() == 1;
        double cx = 0.0;
        if (use_fast_pow1) {
          cx = t_orthogonal_->metric_dot(*t_orthogonal_, istate, 1);
          if (zero_aibj && istate < static_cast<int>(aibj_pass2_cx_.size()))
            cx += aibj_pass2_cx_[istate];
          if (ortho_norm_mode == "check" && !zero_aibj) {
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
          if (zero_aibj && istate < static_cast<int>(aibj_pass2_cx_.size()))
            cx += aibj_pass2_cx_[istate];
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
            /*populate_deci_cache=*/info_->grad() && !zero_aibj);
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
  const bool zero_aibj = ::bagel::SMITH::CASPT2::is_aibj_stream_v2(v2_.get());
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

  const auto bcv_store = zero_aibj ? ::bagel::SMITH::CASPT2::get_aibj_bcv_store(v2_.get()) : nullptr;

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
  const bool aibj_schur_size_ok = zero_aibj
      ? (aibj_elems > 0)
      : ((opt_cfg.aibj_schur == "auto")
            ? (aibj_elems >= opt_cfg.aibj_schur_min_elems && ortho_elems > 0 &&
               (aibj_pct >= opt_cfg.aibj_schur_min_pct ||
                (aibj_bytes >= 32ull * 1024 * 1024 && aibj_pct >= 10.0)))
            : (aibj_elems > 0));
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

  if (zero_aibj) {
    if (!use_aibj_schur || !orth_res_global_ok || check_aibj_schur || check_orth_residual)
      throw std::runtime_error("Zero-aibj RI-stream requires A1 pure-orthogonal residual and aibj Schur elimination");
    if (!t_orthogonal_ && (!bcv_store || !bcv_store->valid()))
      throw std::runtime_error("Zero-aibj RI-stream requires a valid AibjBcvStore during PT2 solve");
    if (t_orthogonal_ && !aibj_schur_corr_folded_ && static_cast<int>(aibj_lambda_schur_corr_.size()) != nstates_)
      throw std::runtime_error("Zero-aibj RI-stream lambda solve requires Pass 2 aibj_lambda_schur_corr_");
  }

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
  // During Schur iteration, resident mode moves b_d out of source (1x aibj); Zero-aibj never materializes aibj.
  const size_t schur_extra_bytes = (use_aibj_schur && !zero_aibj) ? aibj_bytes : 0;

  // Process-wide hard memory-residency planner + XMS memory ledger bounding:
  // keep single-worker Krylov subspace RAM-resident (avoiding SATA /tmp paging on 700+ AO
  // systems and bounding 2TPE aug-cc-pVDZ inside 64 GiB) by reclaiming idle pools and clamping
  // LinearRM restart dimension cleanly (>= 3 on large vectors, >= 4 otherwise, exact convergence).
  int eff_subspace = std::max<int>(info_->davidson_subspace(), 1);
  const std::string res_scratch_dir =
      (opt_cfg.rma_scratch_enabled) ? opt_cfg.rma_scratch_dir : std::string();
  ::bagel::thread_budget::ResidencyPlan res_plan;
  auto compute_eff_headroom = [&]() -> size_t {
    size_t h = (opt_cfg.memory_residency != "off" && res_plan.hard_limit_bytes > 0)
        ? res_plan.headroom_bytes
        : std::numeric_limits<size_t>::max();
    if (xms_memory::enabled() && xms_memory::ledger()) {
      const size_t ledger_safe = (xms_memory::ledger()->available() / 5) * 4;
      h = std::min<size_t>(h, ledger_safe);
    }
    return h;
  };
  if (opt_cfg.memory_residency != "off" && mem_opt && eff_ortho_bytes > 0) {
    res_plan = ::bagel::thread_budget::query_residency_plan(
        res_scratch_dir, ::bagel::smith_opt::residency_limit_bytes(opt_cfg),
        /*force_refresh=*/(eff_ortho_bytes >= 64ull * 1024 * 1024));
  }
  size_t eff_headroom = (mem_opt && eff_ortho_bytes > 0) ? compute_eff_headroom() : std::numeric_limits<size_t>::max();
  const bool has_eff_headroom = (eff_headroom != std::numeric_limits<size_t>::max());
  if (has_eff_headroom && mem_opt && eff_ortho_bytes > 0) {
    const size_t single_base_bytes =
        (use_aibj_schur ? 4 : 3) * eff_ortho_bytes + schur_extra_bytes + iter_red_bytes + work_red_bytes;
    const size_t single_full_bytes =
        single_base_bytes + 2 * static_cast<size_t>(eff_subspace) * eff_ortho_bytes;
    if (single_full_bytes > eff_headroom) {
      ::bagel::rma_scratch::trim_idle(0);
      if (opt_cfg.memory_residency != "off") {
        res_plan = ::bagel::thread_budget::query_residency_plan(
            res_scratch_dir, ::bagel::smith_opt::residency_limit_bytes(opt_cfg),
            /*force_refresh=*/true);
      }
      eff_headroom = compute_eff_headroom();
    }
    const int min_sub_floor = (eff_ortho_bytes >= 256ull * 1024 * 1024) ? 3 : 4;
    if (single_full_bytes > eff_headroom && eff_subspace > min_sub_floor) {
      const size_t avail_for_sub = (eff_headroom > single_base_bytes)
          ? (eff_headroom - single_base_bytes) : 0;
      const size_t fit_sub = avail_for_sub / (2 * eff_ortho_bytes);
      const int min_sub = std::min<int>(min_sub_floor, info_->davidson_subspace());
      const int clamped = static_cast<int>(std::max<size_t>(
          static_cast<size_t>(min_sub),
          std::min<size_t>(static_cast<size_t>(eff_subspace), fit_sub)));
      if (clamped < eff_subspace) {
        cout << "    * RESIDENCY_PLANNER: clamped PT2 LinearRM subspace " << eff_subspace
             << " -> " << clamped << " (headroom=" << (eff_headroom >> 20)
             << " MiB, vec=" << (eff_ortho_bytes >> 20) << " MiB)" << endl;
        eff_subspace = clamped;
      }
    }
  }

  const size_t sub_mult = static_cast<size_t>(eff_subspace);
  const size_t worker_bytes =
      (use_aibj_schur ? (4 + 2 * sub_mult) : (3 + 2 * sub_mult)) * eff_ortho_bytes
      + schur_extra_bytes
      + iter_red_bytes + work_red_bytes;
  size_t state_budget_bytes = ::bagel::smith_opt::state_memory_budget_bytes(
      opt_cfg, ::bagel::smith_opt::StateMemoryPhase::PT2Solver, worker_bytes);
  if (has_eff_headroom) {
    const size_t max_extra = (eff_headroom > worker_bytes) ? (eff_headroom - worker_bytes) : 0;
    state_budget_bytes = std::min<size_t>(state_budget_bytes, max_extra);
  }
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
      if (has_eff_headroom) {
        extra_avail = (eff_headroom > active_workers_bytes)
            ? (eff_headroom - active_workers_bytes) : 0;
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

  if (zero_aibj) {
    cout << "    * CASPT2 Zero-aibj RI-stream active (B_cv="
         << ((bcv_store && bcv_store->valid()) ? (bcv_store->bytes() >> 20) : 0)
         << " MiB, 7-sector ortho=" << (eff_ortho_bytes >> 20) << " MiB)" << endl;
  }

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
          (!orth_res_global_ok && v2_ && !v2_->storage_window().is_local_storage()))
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

  // Zero-aibj Pass 1 (pre-PT2): initialize A1 contexts and run ONE batched (ia|jb) sweep
  // across all N states from B_cv to form exact 7-sector Schur RHS vectors without ever
  // materializing v2_aibj or b_d.
  std::vector<std::shared_ptr<bagel::SMITH::CASPT2::OrthogonalResidualContext>> zero_aibj_ctxs;
  std::vector<std::shared_ptr<MultiTensor_<double>>> zero_aibj_schur_sources;
  if (zero_aibj && !t_orthogonal_) {
    const double shift2_p1 = info_->shift() * info_->shift();
    zero_aibj_ctxs.resize(nstates_);
    zero_aibj_schur_sources.resize(nstates_);
    std::vector<const bagel::SMITH::CASPT2::OrthogonalResidualContext*> ctx_ptrs(nstates_, nullptr);
    std::vector<const MultiTensor_<double>*> src_ptrs(nstates_, nullptr);
    std::vector<MultiTensor_<double>*> out_ptrs(nstates_, nullptr);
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
    for (int i = 0; i < nstates_; ++i) {
      set_rdm(i, i);
      double sum = 0.0;
      for (const auto& i1 : active_) {
        for (const auto& i0 : active_) {
          if (f1_->is_local(i0, i1)) {
            unique_ptr<double[]> fdata = f1_->get_block(i0, i1);
            unique_ptr<double[]> rdata = rdm1_->get_block(i0, i1);
            sum += blas::dot_product_noconj(fdata.get(), i0.size() * i1.size(), rdata.get());
          }
        }
      }
      const double e0loc_diag = sum - e0all_[i];
      double min_add = shift2_p1 - 0.25 * e0loc_diag * e0loc_diag;
      if (min_add <= 1.0e-8) {
        const double d_vtx = std::min(d_hi, std::max(d_lo, -0.5 * e0loc_diag));
        min_add = d_vtx * (d_vtx + e0loc_diag) + shift2_p1;
      }
      if (!std::isfinite(min_add) || min_add <= 1.0e-8)
        throw std::runtime_error("Zero-aibj RI-stream requires nonsingular aibj Schur denominator");
      zero_aibj_ctxs[i] = std::make_shared<bagel::SMITH::CASPT2::OrthogonalResidualContext>();
      if (!rdm1_ || !rdm2_ || !rdm3_ ||
          !zero_aibj_ctxs[i]->init(i, *f1_, *rdm1_, *rdm2_, *rdm3_,
                                   *denom_, *dv_all, closed_, active_, virt_,
                                   e0loc_diag, shift2_p1))
        throw std::runtime_error("Zero-aibj RI-stream A1 OrthogonalResidualContext init failed");
      source->attach_state_data(i, alloc_ortho_7sector(*source, i, /*zero_it=*/false));
      source->transform_to_orthogonal(s[i], i);
      zero_aibj_ctxs[i]->zero_nullspace_mt(*source->data(i));
      zero_aibj_schur_sources[i] = alloc_ortho_7sector(*source, i, /*zero_it=*/false);
      ctx_ptrs[i] = zero_aibj_ctxs[i].get();
      src_ptrs[i] = source->data(i).get();
      out_ptrs[i] = zero_aibj_schur_sources[i].get();
    }
    ::bagel::SMITH::CASPT2::eval_schur_rhs_from_bcv_batch(*bcv_store, ctx_ptrs, src_ptrs, out_ptrs);
  }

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
      if (zero_aibj) {
        amplitude->attach_state_data(i, alloc_ortho_7sector(*amplitude, i, /*zero_it=*/true));
      } else if (use_ws && !amplitude->data(i)) {
        amplitude->attach_state_data(i, ws.acquire_for_state(*amplitude, i, /*zero_it=*/true));
      } else {
        amplitude->ensure_state_data(i);
      }
      if (amplitude->data(i)) parallel_zero_multitensor(*amplitude->data(i));
      if (!t[i]) t[i] = make_shared<MultiTensor>(nstates_);
      for (int ist = 0; ist != nstates_; ++ist) {
        if (!info_->sssr() || ist == i) {
          if (!t[i]->at(ist)) {
            if (zero_aibj)
              t[i]->at(ist) = make_amplitude_no_aibj(*obj.v2_, obj.closed_, obj.active_, obj.virt_);
            if (!t[i]->at(ist))
              t[i]->at(ist) = obj.init_amplitude();
          } else {
            parallel_zero_multitensor(*t[i]);
          }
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
    const double lam_diag_weight = lambda_diag.active ? lambda_diag.weights[i] : 0.0;
    if (!(zero_aibj && !t_orthogonal_)) {
      if (zero_aibj) {
        if (!source->data(i))
          source->attach_state_data(i, alloc_ortho_7sector(*source, i, /*zero_it=*/false));
      } else if (use_ws && !source->data(i)) {
        source->attach_state_data(i, ws.acquire_for_state(*source, i, /*zero_it=*/false));
      }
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
    }

    const size_t full_ortho_size = (zero_aibj && dv_all)
        ? (dv_all->total_elements(i) + source->data(i)->nref())
        : source->data(i)->size();
    const double src_rms = lambda_diag.active ? source->data(i)->rms() : s[i]->rms();
    if (consume_s) s[i].reset();
    const double ti1 = iprof ? now_sec() : 0.0;
    const bool fuse_red_b05 = fuse_red_all;
    const bool fuse_orth_b06 = fuse_orth_all;
    const bool fused_rm = fused_rm_all;
    double carried_amp_norm = -1.0;

    // In Zero-aibj mode, an empty 7-sector source still has a nonzero streamed aibj Schur RHS
    // (PT2 energy always, lambda whenever lam_diag_weight != 0), so defer zero-RHS exit to schur_source.
    const bool allow_pre_schur_zero_exit = !zero_aibj || (static_cast<bool>(t_orthogonal_) && lam_diag_weight == 0.0);
    if (allow_pre_schur_zero_exit && src_rms < 1.0e-15) {
      if (zero_aibj) {
        amplitude->attach_state_data(i, alloc_ortho_7sector(*amplitude, i, /*zero_it=*/true));
      } else if (use_ws && !amplitude->data(i)) {
        amplitude->attach_state_data(i, ws.acquire_for_state(*amplitude, i, /*zero_it=*/true));
      } else {
        amplitude->ensure_state_data(i);
      }
      if (!t[i]) t[i] = make_shared<MultiTensor>(nstates_);
      for (int ist = 0; ist != nstates_; ++ist) {
        if ((!info_->sssr() || ist == i) && !t[i]->at(ist)) {
          if (zero_aibj)
            t[i]->at(ist) = make_amplitude_no_aibj(*obj.v2_, obj.closed_, obj.active_, obj.virt_);
          if (!t[i]->at(ist))
            t[i]->at(ist) = obj.init_amplitude();
        }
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
    if (!(zero_aibj && !t_orthogonal_) && (fuse_orth_b06 || orth_res_global_ok)) {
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
    if (zero_aibj && !t_orthogonal_) {
      state_use_schur = true;
    } else if (use_aibj_schur) {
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
    bagel::SMITH::CASPT2::OrthogonalResidualContext local_a1_ctx;
    bagel::SMITH::CASPT2::OrthogonalResidualContext* a1_ctx_ptr = &local_a1_ctx;
    bool state_use_a1 = false;
    if (zero_aibj && !t_orthogonal_) {
      a1_ctx_ptr = zero_aibj_ctxs[i].get();
      state_use_a1 = true;
    } else if (orth_res_global_ok && obj.f1_ && denom_) {
      obj.set_rdm(i, i);
      if (obj.rdm1_ && obj.rdm2_ && obj.rdm3_) {
        state_use_a1 = local_a1_ctx.init(i, *obj.f1_, *obj.rdm1_, *obj.rdm2_, *obj.rdm3_,
                                         *denom_, *dv_all, closed_, active_, virt_,
                                         e0loc_diag, shift2);
      }
    }
    auto& a1_ctx = *a1_ctx_ptr;
    if (zero_aibj && (!state_use_schur || !state_use_a1))
      throw std::runtime_error("Zero-aibj RI-stream requires A1 + aibj Schur on every state");
    if (state_use_a1 && !(zero_aibj && !t_orthogonal_))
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
      if (zero_aibj) {
        if (!t_orthogonal_) {
          schur_source = std::move(zero_aibj_schur_sources[i]);
        } else {
          schur_source = use_ws ? ws.acquire_matching(*source->data(i), /*zero_it=*/true) : source->data(i)->clone();
          mt_axpy_parallel(1.0, *source->data(i), *schur_source);
          if (!aibj_schur_corr_folded_ && lam_diag_weight != 0.0 && aibj_lambda_schur_corr_[i]) {
            mt_axpy_parallel(lam_diag_weight * (-shift2), *aibj_lambda_schur_corr_[i], *schur_source);
          }
          a1_ctx.zero_nullspace_mt(*schur_source);
        }
      } else {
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
      }

      if (schur_source->rms() < 1.0e-15) {
        auto amp7 = use_ws ? ws.acquire_matching(*schur_source, /*zero_it=*/true) : schur_source->clone();
        if (zero_aibj) {
          a1_ctx.release_workspace();
          amplitude->attach_state_data(i, std::move(amp7));
          if (!t[i]) t[i] = make_shared<MultiTensor>(nstates_);
          if (!t[i]->at(i)) {
            t[i]->at(i) = make_amplitude_no_aibj(*obj.v2_, obj.closed_, obj.active_, obj.virt_);
            if (!t[i]->at(i)) t[i]->at(i) = obj.init_amplitude();
          }
          t[i] = amplitude->scale_and_transform_to_redundant_reuse(i, 1.0, std::move(t[i]));
        } else {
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
    double conv_thresh = lambda_conv_threshold(
        info_->thresh(), state_use_schur, info_->grad(),
        t_orthogonal_ && opt_cfg.lambda_batch == "check");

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
      if (zero_aibj) {
        a1_ctx.release_workspace();
        if (!t[i]) t[i] = make_shared<MultiTensor>(nstates_);
        if (!t[i]->at(i)) {
          t[i]->at(i) = make_amplitude_no_aibj(*obj.v2_, obj.closed_, obj.active_, obj.virt_);
          if (!t[i]->at(i)) t[i]->at(i) = obj.init_amplitude();
        }
        t[i] = amplitude->scale_and_transform_to_redundant_reuse(i, 1.0, std::move(t[i]));
      } else if (state_use_a1) {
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
          !zero_aibj && (check_aibj_schur ||
          (state_use_a1 && (check_orth_residual ||
              (conv && opt_cfg.orth_residual_verify && a1_ctx.max_ovlp_cond() > opt_cfg.orth_residual_verify_cond))));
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

    if (!zero_aibj && !seeded_krylov && !zero_iter_done && phase2_eligible && static_cast<bool>(dv_all) &&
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

    const bool check_seq_restart =
        t_orthogonal_ && (opt_cfg.lambda_batch == "check") &&
        state_use_a1 && fuse_upd_b08 && static_cast<bool>(dview_b08);
    double best_check_err = std::numeric_limits<double>::infinity();
    int check_stagnant_iters = 0;
    int check_restarts = 0;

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
        if (!conv && check_seq_restart && iter + 1 < info_->maxiter()) {
          if (std::isfinite(error) && error < 0.99 * best_check_err) {
            best_check_err = error;
            check_stagnant_iters = 0;
          } else {
            ++check_stagnant_iters;
          }
          // LinearRM's hardcoded ov->tildex(1e-8) can stall near 1e-13 check tolerances because
          // new residual corrections shrink to O(1e-12); a unit-norm residual-shifted restart
          // restores O(1) overlap eigenvalues and finishes to < 1e-13 in 2-3 iterations.
          if (check_stagnant_iters >= 3 && check_restarts < 6) {
            if (step.next_amp && use_ws) ws.release_multitensor(std::move(step.next_amp));
            if (step.residual && use_ws) ws.release_multitensor(std::move(step.residual));
            auto cur_x = use_ws
                ? solver->take_civec_and_release(
                      [&](std::shared_ptr<const MultiTensor_<double>> m) { ws.release_multitensor(std::move(m)); })
                : solver->take_civec();
            if (rhs_scale != 1.0)
              mt_scale_parallel(rhs_scale, *cur_x);
            if (x0_shift) {
              mt_axpy_parallel(1.0, *cur_x, *x0_shift);
              if (use_ws) ws.release_multitensor(std::move(cur_x));
            } else {
              x0_shift = std::move(cur_x);
            }
            solver.reset();
            solver_rhs.reset();
            if (r0_shift && use_ws) ws.release_multitensor(std::move(r0_shift));
            r0_shift.reset();

            auto mx = use_ws ? ws.acquire_matching(*rhs_mt, /*zero_it=*/false) : rhs_mt->clone();
            a1_ctx.apply(*x0_shift, *mx, state_use_schur, 1.0);
            const double true_rn = mt_axpy_and_norm_parallel(1.0, *rhs_mt, *mx);
            const double true_err = true_rn / pow(full_ortho_size, 0.25);
            if (std::isfinite(true_err) && true_err < conv_thresh) {
              error = true_err;
              conv = true;
              rhs_scale = 1.0;
              amplitude->data(i) = std::move(x0_shift);
              residual->data(i) = std::move(mx);
              state_conv[i] = 1;
              if (state_use_schur) {
                finalize_schur_end(iter);
              } else {
                energy_out = amplitude->print_convergence(source, residual, i, iter, error, stimer.tick(), &log_out);
                a1_ctx.release_workspace();
                t[i] = amplitude->scale_and_transform_to_redundant_reuse(i, 1.0, std::move(t[i]));
                if (check_orth_residual ||
                    (opt_cfg.orth_residual_verify && a1_ctx.max_ovlp_cond() > opt_cfg.orth_residual_verify_cond))
                  verify_full_v2_residual(/*is_schur_end=*/false);
              }
              break;
            }
            if (!std::isfinite(true_rn)) {
              if (use_ws) ws.release_multitensor(std::move(mx));
              throw std::runtime_error(
                  "LAMBDA_BATCH_CHECK failed: non-finite true residual in sequential reference restart");
            }
            if (true_rn > 1.0e-30) {
              mt_scale_parallel(1.0 / true_rn, *mx);
              r0_shift = std::move(mx);
              rhs_scale = true_rn;
              solver_rhs = r0_shift;
              solver = make_shared<RecyclingCASPT2LinearRM>(eff_subspace, solver_rhs);
              auto amp_new = use_ws ? ws.acquire_matching(*solver_rhs, /*zero_it=*/false) : solver_rhs->clone();
              carried_amp_norm = apply_dview_update_mt(*dview_b08, i, shift2, *solver_rhs, *amp_new);
              amplitude->data(i) = std::move(amp_new);
              if (!state_use_schur && !residual->data(i))
                residual->attach_state_data(i, use_ws ? ws.acquire_matching(*solver_rhs, /*zero_it=*/false) : solver_rhs->clone());
              best_check_err = true_err;
              check_stagnant_iters = 0;
              ++check_restarts;
              continue;
            } else {
              // Tiny finite residual norm <= 1e-30 with ultra-tight conv_thresh; restore cleanly
              r0_shift = std::move(mx);
              rhs_scale = 1.0;
              solver_rhs = r0_shift;
              solver = make_shared<RecyclingCASPT2LinearRM>(eff_subspace, solver_rhs);
              auto amp_new = use_ws ? ws.acquire_matching(*solver_rhs, /*zero_it=*/false) : solver_rhs->clone();
              carried_amp_norm = apply_dview_update_mt(*dview_b08, i, shift2, *solver_rhs, *amp_new);
              amplitude->data(i) = std::move(amp_new);
              check_stagnant_iters = 0;
              ++check_restarts;
              continue;
            }
          }
        }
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
                !zero_aibj && (opt_cfg.memory_residency != "off") && (aibj_bytes >= 256ull * 1024 * 1024);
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
  // Zero-aibj Pass 2 (post-PT2): stream B_cv ONCE across all N states after Krylov workspaces
  // are released to evaluate exact aibj Hylleraas energy, <T_D|S|T_D>, <T_D|D^-1|T_D>, and
  // (when gradients are requested) precomputed unscaled lambda Schur corrections M_RD(-M_DD^-1 T_D).
  // When projected saved_diag is available, fold -shift^2 * corr directly into saved_diag and free
  // the temporary correction tensors immediately (saving N * non_aibj bytes across Lambda/Y/Z).
  if (zero_aibj && !t_orthogonal_) {
    std::vector<const bagel::SMITH::CASPT2::OrthogonalResidualContext*> ctx_ptrs(nstates_, nullptr);
    std::vector<const MultiTensor_<double>*> t_orth7_ptrs(nstates_, nullptr);
    std::vector<MultiTensor_<double>*> lam_corr_ptrs(nstates_, nullptr);
    aibj_lambda_schur_corr_.clear();
    aibj_schur_corr_folded_ = false;
    bool can_fold_into_saved_diag = info_->grad() && save_projected_diag && converged &&
        static_cast<int>(saved_diag.size()) == nstates_;
    for (int i = 0; i < nstates_ && can_fold_into_saved_diag; ++i)
      if (!saved_diag[i]) can_fold_into_saved_diag = false;
    std::vector<std::shared_ptr<MultiTensor>> corr_tmp;
    if (info_->grad()) {
      if (can_fold_into_saved_diag)
        corr_tmp.resize(nstates_);
      else
        aibj_lambda_schur_corr_.resize(nstates_);
    }
    for (int i = 0; i < nstates_; ++i) {
      ctx_ptrs[i] = zero_aibj_ctxs[i].get();
      t_orth7_ptrs[i] = amplitude->data(i).get();
      if (info_->grad()) {
        auto buf = alloc_ortho_7sector(*amplitude, i, /*zero_it=*/true);
        lam_corr_ptrs[i] = buf.get();
        if (can_fold_into_saved_diag)
          corr_tmp[i] = std::move(buf);
        else
          aibj_lambda_schur_corr_[i] = std::move(buf);
      }
    }
    std::vector<bagel::SMITH::CASPT2::AibjPass2StateOut> pass2_outs;
    ::bagel::SMITH::CASPT2::eval_aibj_pass2_batch(
        *bcv_store, ctx_ptrs, t_orth7_ptrs, lam_corr_ptrs, pass2_outs);
    aibj_pass2_norm_.assign(nstates_, 0.0);
    aibj_pass2_cx_.assign(nstates_, 0.0);
    const double shift2_p2 = info_->shift() * info_->shift();
    for (int i = 0; i < nstates_; ++i) {
      solved_energy[i] += pass2_outs[i].e_hylleraas_aibj;
      aibj_pass2_norm_[i] = pass2_outs[i].norm_aibj;
      aibj_pass2_cx_[i] = pass2_outs[i].cx_aibj;
      if (can_fold_into_saved_diag && corr_tmp[i]) {
        mt_axpy_parallel(-shift2_p2, *corr_tmp[i], *saved_diag[i]);
        zero_aibj_ctxs[i]->zero_nullspace_mt(*saved_diag[i]);
        corr_tmp[i].reset();
      }
    }
    if (can_fold_into_saved_diag) {
      corr_tmp.clear();
      aibj_schur_corr_folded_ = true;
    }
    zero_aibj_ctxs.clear();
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
    lambda_batch_cache_->chunks.clear();
    lambda_batch_cache_->directions.clear();
    lambda_batch_cache_->source_true_err.clear();
    lambda_batch_cache_->a1_ctxs.clear();
    lambda_batch_cache_->schur_corr_bases.clear();
    lambda_batch_cache_->state_use_schur.clear();
    lambda_batch_cache_->state_wall_hint.clear();
  }
  lambda_batch_cache_.reset();
  if (fock_factor_cache_) fock_factor_cache_->clear();
}


void CASPT2::CASPT2::transform_lambda_orth_to_redundant(const int targetJ, const int targetI, const bool reuse_lall) {
  if (!l_orthogonal_) return;
  const double t0 = caspt2_iter_profile_enabled() ? steady_now_sec() : 0.0;
  const bool zero_aibj = ::bagel::SMITH::CASPT2::is_aibj_stream_v2(v2_.get());
  lall_.resize(nstates_);
  const auto& opt_cfg = ::bagel::smith_opt::active_config();
  // Ensure shared DenominatorView is materialized on master thread before parallel region
  (void)l_orthogonal_->denom_view();

  bool shared_local_red =
      ::bagel::smith_opt::multitensor_vec_windows_are_local(lall_);
  for (int i = 0; i < nstates_ && shared_local_red; ++i) {
    if (l_orthogonal_->data(i) && !::bagel::smith_opt::multitensor_windows_are_local(l_orthogonal_->data(i)))
      shared_local_red = false;
  }
  size_t red_bytes = 0;
  if (!t2all_.empty() && t2all_[0] && t2all_[0]->at(0))
    red_bytes = t2all_[0]->at(0)->size_alloc() * sizeof(double);
  else if (l_orthogonal_->data(0))
    red_bytes = l_orthogonal_->data(0)->size() * sizeof(double);
  const size_t worker_red_bytes = std::max<size_t>(32ull * 1024 * 1024, red_bytes);
  const int total_p = ::bagel::thread_budget::total_threads();
  const bool can_par =
      info_->sssr() &&
      ::bagel::smith_opt::can_parallel_smith_states(opt_cfg, shared_local_red, nstates_);
  const size_t budget_bytes = ::bagel::smith_opt::state_memory_budget_bytes(
      opt_cfg, ::bagel::smith_opt::StateMemoryPhase::PT2Solver, worker_red_bytes);

  // Handle exact zero-weight spectators upfront so active wave count / tail boosting is exact
  std::vector<int> run_states;
  run_states.reserve(nstates_);
  for (int i = 0; i < nstates_; ++i) {
    const double u = (*heff_)(i, targetJ);
    const double v = (*heff_)(i, targetI);
    if (std::max(std::abs(u), std::abs(v)) < 1.0e-14) {
      if (!reuse_lall || !lall_[i])
        lall_[i] = make_shared<MultiTensor>(nstates_);
      if (!lall_[i]->at(i)) {
        if (zero_aibj)
          lall_[i]->at(i) = make_amplitude_no_aibj(*v2_, closed_, active_, virt_);
        if (!lall_[i]->at(i))
          lall_[i]->at(i) = init_amplitude();
      } else {
        parallel_zero_multitensor(*lall_[i]);
      }
    } else {
      run_states.push_back(i);
    }
  }
  const int n_run = static_cast<int>(run_states.size());
  const auto sched = (can_par && n_run > 1)
      ? ::bagel::thread_budget::choose_state_schedule(
            n_run, total_p, worker_red_bytes, budget_bytes,
            opt_cfg.state_teams, opt_cfg.state_inner_threads)
      : ::bagel::thread_budget::StateSchedule{1, total_p};

  auto run_one = [&](const int i) {
    if (zero_aibj) {
      shared_ptr<MultiTensor> buf = reuse_lall ? std::move(lall_[i]) : nullptr;
      if (!buf || !buf->at(i) || buf.use_count() != 1 || buf->at(i).use_count() != 1) {
        buf = make_shared<MultiTensor>(nstates_);
        buf->at(i) = make_amplitude_no_aibj(*v2_, closed_, active_, virt_);
        if (!buf->at(i)) buf->at(i) = init_amplitude();
      }
      lall_[i] = l_orthogonal_->scale_and_transform_to_redundant_reuse(i, 1.0, std::move(buf));
    } else {
      lall_[i] = l_orthogonal_->scale_and_transform_to_redundant_reuse(
          i, 1.0, reuse_lall ? std::move(lall_[i]) : nullptr);
    }
  };

  int tail_rem = 0, tail_inner = 0;
  bool use_boosted_tail = false;
  if (sched.outer_teams > 1 && n_run > 1) {
    const int T = std::min<int>(sched.outer_teams, n_run);
    tail_rem = n_run % T;
    tail_inner = (tail_rem > 0) ? (total_p / tail_rem) : 0;
    use_boosted_tail = (opt_cfg.state_teams == 0 && opt_cfg.state_inner_threads == 0 &&
                        tail_rem > 0 && tail_inner > sched.inner_threads);
    const int n_full = n_run - (use_boosted_tail ? tail_rem : 0);

    if (n_full > 0) {
      ::bagel::thread_budget::ParallelExceptionSlot exc;
      ::bagel::thread_budget::ScopedNestedBudget nested(T, sched.inner_threads);
#ifdef _OPENMP
      #pragma omp parallel num_threads(T) proc_bind(spread)
#endif
      {
        ::bagel::thread_budget::ScopedWorkerBudget wb(sched.inner_threads);
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (int idx = 0; idx < n_full; ++idx) {
          if (exc.has_exception()) continue;
          exc.run([&]() { run_one(run_states[idx]); });
        }
      }
      exc.rethrow_if_any();
    }
    if (use_boosted_tail) {
      if (tail_rem == 1) {
        ::bagel::thread_budget::ScopedWorkerBudget wb(tail_inner);
        run_one(run_states[n_full]);
      } else {
        ::bagel::thread_budget::ParallelExceptionSlot exc;
        ::bagel::thread_budget::ScopedNestedBudget nested(tail_rem, tail_inner);
#ifdef _OPENMP
        #pragma omp parallel num_threads(tail_rem) proc_bind(spread)
#endif
        {
          ::bagel::thread_budget::ScopedWorkerBudget wb(tail_inner);
#ifdef _OPENMP
          #pragma omp for schedule(dynamic, 1)
#endif
          for (int idx = n_full; idx < n_run; ++idx) {
            if (exc.has_exception()) continue;
            exc.run([&]() { run_one(run_states[idx]); });
          }
        }
        exc.rethrow_if_any();
      }
    }
  } else {
    for (int idx = 0; idx < n_run; ++idx)
      run_one(run_states[idx]);
  }
  if (caspt2_iter_profile_enabled()) {
    std::clog << std::fixed << std::setprecision(3)
              << "CASPT2_PHASE_PROFILE tag=lambda_batch_to_red dt=" << (steady_now_sec() - t0)
              << " teams=" << sched.outer_teams << "x" << sched.inner_threads;
    if (use_boosted_tail)
      std::clog << "+tail:" << tail_rem << "x" << tail_inner;
    std::clog << std::endl;
  }
}


void CASPT2::CASPT2::precompute_lambda_batch(const std::vector<std::pair<int, int>>& targets) {
  clear_lambda_batch_cache();
  if (fock_factor_cache_ && targets.size() >= 2) {
    std::lock_guard<std::mutex> lk(fock_factor_cache_->mtx);
    fock_factor_cache_->batch_active = true;
  }

  const auto& opt_cfg = ::bagel::smith_opt::active_config();
  if (opt_cfg.lambda_batch == "off" || targets.size() < 2) return;
  const auto request = smith_opt::gradient_options();
  if (request.lambda_rhs_tile == 1 && request.gradient_factorization == "direct") return;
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

  // Preserve consumption order while canonicalizing keys; track total unique targets
  std::vector<std::pair<int, int>> valid_targets;
  std::set<std::pair<int, int>> uniq_set;
  valid_targets.reserve(targets.size());
  for (size_t idx = 0; idx < targets.size(); ++idx) {
    const int tj = targets[idx].first;
    const int ti = targets[idx].second;
    if (tj < 0 || tj >= nstates_ || ti < 0 || ti >= nstates_) continue;
    const std::pair<int, int> key(std::min(tj, ti), std::max(tj, ti));
    valid_targets.push_back(key);
    uniq_set.insert(key);
  }
  const size_t K_uniq = uniq_set.size();
  if (K_uniq < 2) return;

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
      ::bagel::smith_opt::tensor_map_windows_are_local(rdm0all_) &&
      ::bagel::smith_opt::tensor_map_windows_are_local(rdm1all_) &&
      ::bagel::smith_opt::tensor_map_windows_are_local(rdm2all_) &&
      ::bagel::smith_opt::tensor_map_windows_are_local(rdm3all_);
  if (!shared_local_batch) return;

  auto dv_all = t_orthogonal_->denom_view();
  if (!dv_all) return;

  const bool zero_aibj = ::bagel::SMITH::CASPT2::is_aibj_stream_v2(v2_.get());
  if (zero_aibj && !aibj_schur_corr_folded_ && static_cast<int>(aibj_lambda_schur_corr_.size()) != nstates_) return;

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
  const bool aibj_schur_size_ok = zero_aibj
      ? (aibj_elems > 0)
      : ((opt_cfg.aibj_schur == "auto")
            ? (aibj_elems >= opt_cfg.aibj_schur_min_elems && ortho_elems > 0 &&
               (aibj_pct >= opt_cfg.aibj_schur_min_pct ||
                (aibj_bytes >= 32ull * 1024 * 1024 && aibj_pct >= 10.0)))
            : (aibj_elems > 0));
  const bool use_aibj_schur =
      opt_cfg.aibj_schur != "off" && opt_cfg.fused_linear_rm && opt_cfg.subspace_batch &&
      static_cast<bool>(diag_fock_schur) && diag_fock_schur->is_diagonal && aibj_schur_size_ok;
  if (full_ortho_bytes == 0) return;

  // Evaluate per-state Schur nonsingularity upfront so memory budgeting never underestimates
  // states that reject Schur (and avoids redundant e0loc checks).
  const double shift2 = info_->shift() * info_->shift();
  std::vector<uint8_t> state_schur(nstates_, 0);
  bool all_states_schur = use_aibj_schur;
  if (use_aibj_schur) {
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
    for (int l = 0; l < nstates_; ++l) {
      double e0loc_sum = 0.0;
      auto r1l = rdm1all_->at(l, l);
      for (const auto& i1 : active_) {
        for (const auto& i0 : active_) {
          if (f1_->is_local(i0, i1)) {
            unique_ptr<double[]> fdata = f1_->get_block(i0, i1);
            unique_ptr<double[]> rdata = r1l->get_block(i0, i1);
            e0loc_sum += blas::dot_product_noconj(fdata.get(), i0.size() * i1.size(), rdata.get());
          }
        }
      }
      const double e0loc_diag = e0loc_sum - e0all_[l];
      double min_add = shift2 - 0.25 * e0loc_diag * e0loc_diag;
      if (min_add <= 1.0e-8) {
        const double d_vtx = std::min(d_hi, std::max(d_lo, -0.5 * e0loc_diag));
        min_add = d_vtx * (d_vtx + e0loc_diag) + shift2;
      }
      const bool has_ref_d = zero_aibj
          ? (aibj_schur_corr_folded_ ||
             (l < static_cast<int>(aibj_lambda_schur_corr_.size()) && static_cast<bool>(aibj_lambda_schur_corr_[l])))
          : (static_cast<bool>(cached_diag[l]->at(Excitations::aibj)) ||
             static_cast<bool>(t_orthogonal_->data(l)->at(Excitations::aibj)));
      const bool ok_s = std::isfinite(min_add) && (min_add > 1.0e-8) && has_ref_d;
      state_schur[l] = ok_s ? 1 : 0;
      if (!ok_s) all_states_schur = false;
    }
  }
  if (zero_aibj && !all_states_schur) return;
  const size_t eff_ortho_elems =
      (all_states_schur && ortho_elems > aibj_elems) ? (ortho_elems - aibj_elems) : ortho_elems;
  const size_t eff_ortho_bytes = eff_ortho_elems * sizeof(double);
  if (eff_ortho_bytes == 0) return;
  const size_t live_sol_bytes = zero_aibj ? eff_ortho_bytes : full_ortho_bytes;
  const size_t live_aibj_bytes = zero_aibj ? 0 : aibj_bytes;

  const size_t nc_sz = static_cast<size_t>(closed_.size());
  const size_t na_sz = static_cast<size_t>(active_.size());
  const size_t nv_sz = static_cast<size_t>(virt_.size());
  const size_t a3 = na_sz * na_sz * na_sz;
  size_t max_rxxh = 0, max_rxhh = 0;
  for (int l = 0; l < nstates_; ++l) {
    max_rxxh = std::max<size_t>(
        max_rxxh, dv_all->retained_meta(l, bagel::SMITH::CASPT2::DenominatorView::SEC_ARST).retained_rank);
    max_rxhh = std::max<size_t>(
        max_rxhh, dv_all->retained_meta(l, bagel::SMITH::CASPT2::DenominatorView::SEC_RIST).retained_rank);
  }
  const size_t a1_ws_est = bagel::SMITH::CASPT2::OrthogonalResidualContext::estimate_workspace_bytes(
      nc_sz, na_sz, nv_sz);
  const size_t est_setup_term = 2 * a3 * a3 * sizeof(double);
  const size_t a1_rhs_ws_bytes = (a1_ws_est > est_setup_term) ? (a1_ws_est - est_setup_term) : 0;
  const size_t a1_setup_bytes = std::max<size_t>(
      est_setup_term,
      2 * (max_rxxh + max_rxhh) * a3 * sizeof(double));
  size_t red_bytes = live_sol_bytes;
  if (!t2all_.empty() && t2all_[0] && t2all_[0]->at(0))
    red_bytes = t2all_[0]->at(0)->size_alloc() * sizeof(double);
  size_t max_vblk = 1;
  for (const auto& vb : virt_)
    max_vblk = std::max<size_t>(max_vblk, static_cast<size_t>(vb.size()));

  const std::string res_scratch_dir =
      opt_cfg.rma_scratch_enabled ? opt_cfg.rma_scratch_dir : std::string();
  ::bagel::thread_budget::ResidencyPlan res_plan;
  if (opt_cfg.memory_residency != "off") {
    res_plan = ::bagel::thread_budget::query_residency_plan(
        res_scratch_dir, ::bagel::smith_opt::residency_limit_bytes(opt_cfg),
        /*force_refresh=*/true);
  }
  auto compute_safe_budget = [&]() -> std::pair<bool, size_t> {
    bool has_lim = false;
    size_t sb = std::numeric_limits<size_t>::max();
    if (opt_cfg.memory_residency != "off" && res_plan.hard_limit_bytes > 0) {
      has_lim = true;
      sb = std::min<size_t>(sb, (res_plan.headroom_bytes * 4) / 5);
    }
    if (xms_memory::enabled() && xms_memory::ledger()) {
      has_lim = true;
      sb = std::min<size_t>(sb, (xms_memory::ledger()->available() / 5) * 4);
    }
    return {has_lim, has_lim ? sb : 0};
  };

  const int total_p = ::bagel::thread_budget::total_threads();
  const bool can_state_par =
      ::bagel::smith_opt::can_parallel_smith_states(opt_cfg, shared_local_batch, nstates_);

  // Exact sequential baseline schedule matching solve_linear_orthogonal (including mem_opt compact source!)
  int seq_subspace = std::max<int>(info_->davidson_subspace(), 1);
  const bool seq_no_aibj_src =
      solver_mem_opt_enabled() && info_->orthogonal_basis() && info_->sssr() &&
      mpi__->size() == 1 && v2_ && v2_->storage_window().is_local_storage() &&
      !active_.range().empty() && !closed_.range().empty() && !virt_.range().empty();
  const size_t seq_red_bytes = (!zero_aibj && seq_no_aibj_src && red_bytes > aibj_bytes)
      ? (red_bytes - aibj_bytes) : red_bytes;
  const size_t seq_iter_red_bytes = std::max<size_t>(seq_red_bytes, a1_ws_est);
  const size_t seq_schur_extra = all_states_schur ? live_aibj_bytes : 0;
  {
    const auto sb_pair = compute_safe_budget();
    const bool has_seq_lim = sb_pair.first;
    const size_t seq_headroom = has_seq_lim ? sb_pair.second : 0;
    const int seq_min_floor = (eff_ortho_bytes >= 256ull * 1024 * 1024) ? 3 : 4;
    if (has_seq_lim) {
      const size_t single_base = (all_states_schur ? 4 : 3) * eff_ortho_bytes + seq_schur_extra + seq_iter_red_bytes;
      const size_t single_full = single_base + 2 * static_cast<size_t>(seq_subspace) * eff_ortho_bytes;
      if (single_full > seq_headroom && seq_subspace > seq_min_floor) {
        const size_t avail_sub = (seq_headroom > single_base) ? (seq_headroom - single_base) : 0;
        const size_t fit_sub = avail_sub / (2 * eff_ortho_bytes);
        const int min_sub = std::min<int>(seq_min_floor, info_->davidson_subspace());
        seq_subspace = static_cast<int>(std::max<size_t>(
            static_cast<size_t>(min_sub),
            std::min<size_t>(static_cast<size_t>(seq_subspace), fit_sub)));
      }
    }
  }
  const size_t seq_worker_bytes =
      (all_states_schur ? (4 + 2 * static_cast<size_t>(seq_subspace))
                        : (3 + 2 * static_cast<size_t>(seq_subspace))) * eff_ortho_bytes
      + seq_schur_extra + seq_iter_red_bytes;
  size_t seq_budget_bytes = ::bagel::smith_opt::state_memory_budget_bytes(
      opt_cfg, ::bagel::smith_opt::StateMemoryPhase::PT2Solver, seq_worker_bytes);
  {
    const auto sb_pair = compute_safe_budget();
    if (sb_pair.first) {
      const size_t max_extra = (sb_pair.second > seq_worker_bytes) ? (sb_pair.second - seq_worker_bytes) : 0;
      seq_budget_bytes = std::min<size_t>(seq_budget_bytes, max_extra);
    }
  }
  const auto seq_sched = can_state_par
      ? ::bagel::thread_budget::choose_state_schedule(
            nstates_, total_p, seq_worker_bytes, seq_budget_bytes,
            opt_cfg.state_teams, opt_cfg.state_inner_threads)
      : ::bagel::thread_budget::StateSchedule{1, total_p};
  const int seq_waves = (nstates_ + seq_sched.outer_teams - 1) / seq_sched.outer_teams;

  struct BatchWidthEval {
    size_t B = 0;
    int sub = 0;
    bool ok_res = false;
    bool ok_wave = false;
    ::bagel::thread_budget::StateSchedule sched{1, 1};
    int waves = 1;
    size_t worker_bytes = 0;
    size_t shared_bytes = 0;
    size_t total_bytes = 0;
  };

  const int base_sub = std::max<int>(info_->davidson_subspace(), 1);
  auto desired_sub_for = [&](const size_t B) -> int {
    return std::min<int>(16, std::max<int>(base_sub, static_cast<int>(B) * 2 + 6));
  };
  auto eval_width = [&](const size_t B, const bool allow_clamp) -> BatchWidthEval {
    BatchWidthEval best;
    best.B = B;
    const int desired_sub = desired_sub_for(B);
    const int clamp_floor = (eff_ortho_bytes >= 256ull * 1024 * 1024)
        ? std::max<int>(3, static_cast<int>(B) + 2)
        : std::max<int>(8, static_cast<int>(B) * 2 + 4);
    const int min_sub = allow_clamp ? std::min<int>(desired_sub, clamp_floor) : desired_sub;
    // Account for persistent a1_setup + multi-RHS workspace + potential single-RHS ws_ overlap
    const size_t multi_ws = a1_setup_bytes + (std::min<size_t>(B, 4) + 1) * a1_rhs_ws_bytes;
    // Lazy x[a] + zero-allocation in-place compaction keep steady non-basis vectors at <= 2*B + 2
    const size_t base_w =
        (2 * B + 2) * eff_ortho_bytes + multi_ws + (use_aibj_schur ? live_aibj_bytes : 0);
    const size_t shared_S = B * static_cast<size_t>(nstates_) * live_sol_bytes;
    const auto sb_pair = compute_safe_budget();
    const bool has_hard = sb_pair.first;
    const size_t safe_budget = sb_pair.second;

    bool have_any_res = false;
    for (int sub = desired_sub; sub >= min_sub; --sub) {
      const size_t w = base_w + 2 * static_cast<size_t>(sub) * eff_ortho_bytes;
      size_t budget = ::bagel::smith_opt::state_memory_budget_bytes(
          opt_cfg, ::bagel::smith_opt::StateMemoryPhase::PT2Solver, w, shared_S);
      bool ok_res = true;
      if (has_hard) {
        if (shared_S + w > safe_budget) {
          ok_res = false;
          budget = 0;
        } else {
          const size_t max_extra = safe_budget - shared_S - w;
          budget = std::min<size_t>(budget, max_extra);
        }
      }
      const auto sched = can_state_par
          ? ::bagel::thread_budget::choose_state_schedule(
                nstates_, total_p, w, budget,
                opt_cfg.state_teams, opt_cfg.state_inner_threads)
          : ::bagel::thread_budget::StateSchedule{1, total_p};
      const int waves = (nstates_ + sched.outer_teams - 1) / sched.outer_teams;
      const bool ok_wave =
          (waves < seq_waves) ||
          (waves == seq_waves && sched.inner_threads >= seq_sched.inner_threads);
      const size_t tot = static_cast<size_t>(sched.outer_teams) * w + shared_S;

      BatchWidthEval cand{B, sub, ok_res, ok_wave, sched, waves, w, shared_S, tot};
      if (ok_res && ok_wave)
        return cand;
      if (!have_any_res && ok_res) {
        best = cand;
        have_any_res = true;
      } else if (!have_any_res && sub == min_sub) {
        best = cand;
      }
    }
    return best;
  };

  // Conservative-first width selection: prefer B=2 baseline; promote B=3/4 only when full
  // desired_sub preserves waves, fits comfortably inside <= headroom/3, keeps total basis <= 1 GiB,
  // and stays below orthogonal_residual.h:4134's 2 MiB Group-1 multi-RHS cutoff.
  const size_t initial_width = std::min<size_t>(2,request.lambda_rhs_tile);
  BatchWidthEval chosen = eval_width(initial_width, /*allow_clamp=*/true);
  if ((!chosen.ok_res || !chosen.ok_wave) &&
      opt_cfg.memory_residency != "off" && res_plan.hard_limit_bytes > 0) {
    ::bagel::rma_scratch::trim_idle(0);
    res_plan = ::bagel::thread_budget::query_residency_plan(
        res_scratch_dir, ::bagel::smith_opt::residency_limit_bytes(opt_cfg),
        /*force_refresh=*/true);
    chosen = eval_width(initial_width, /*allow_clamp=*/true);
  }

  if (chosen.ok_res && chosen.ok_wave && K_uniq >= 3) {
    const size_t max_b_try = std::min<size_t>(K_uniq, request.lambda_rhs_tile);
    for (size_t bc = 3; bc <= max_b_try; ++bc) {
      const BatchWidthEval cand = eval_width(bc, /*allow_clamp=*/false);
      const size_t g1_tile_bytes = 8ull * bc * nc_sz * nc_sz * max_vblk * max_vblk;
      const size_t total_basis_bytes =
          static_cast<size_t>(cand.sched.outer_teams) * 2 * static_cast<size_t>(cand.sub) * eff_ortho_bytes;
      const bool ample_res =
          (opt_cfg.memory_residency == "off" || res_plan.hard_limit_bytes == 0) ||
          (cand.total_bytes <= res_plan.headroom_bytes / 3);
      if (cand.ok_res && cand.ok_wave && ample_res &&
          g1_tile_bytes <= (2ull * 1024 * 1024) &&
          total_basis_bytes <= (1024ull * 1024 * 1024)) {
        chosen = cand;
      }
    }
  }

  if (!chosen.ok_res || (!chosen.ok_wave && opt_cfg.lambda_batch == "auto")) {
    if (check_batch && !chosen.ok_res) {
      std::ostringstream oss;
      oss << "LAMBDA_BATCH_CHECK failed: insufficient residency headroom for minimum B=2 chunk "
          << "(need=" << ((chosen.shared_bytes + chosen.worker_bytes) >> 20) << " MiB, headroom="
          << (res_plan.headroom_bytes >> 20) << " MiB)";
      throw std::runtime_error(oss.str());
    }
    cout << "    * CASPT2 lambda_batch skipped (" << opt_cfg.lambda_batch
         << (!chosen.ok_res ? " residency guard" : " wave guard")
         << ": B=" << chosen.B << " teams=" << chosen.sched.outer_teams << "x" << chosen.sched.inner_threads
         << " [" << chosen.waves << "w] vs seq teams=" << seq_sched.outer_teams << "x" << seq_sched.inner_threads
         << " [" << seq_waves << "w], total=" << (chosen.total_bytes >> 20)
         << " MiB, headroom=" << (res_plan.headroom_bytes >> 20) << " MiB)" << endl;
    return;
  }

  // Partition targets into balanced consecutive consumption chunks (deduplicated WITHIN each chunk
  // so distant duplicates like [A,B,C,A] never violate the <= B live output bound).
  const bool explicit_canonical = (request.gradient_factorization == "canonical") || request.canonical;
  const bool explicit_direct = (request.gradient_factorization == "direct");
  bool canonical = explicit_canonical;
  const size_t N_states = static_cast<size_t>(nstates_);
  if (!explicit_canonical && !explicit_direct && !check_batch && K_uniq >= N_states + 2) {
    const auto dir_bytes = xms_memory::sizing::product({N_states, N_states, eff_ortho_bytes});
    const auto needed = xms_memory::sizing::sum({chosen.total_bytes, dir_bytes});
    auto room = xms_memory::ledger() ? xms_memory::ledger()->available() : UINT64_MAX;
    if (res_plan.hard_limit_bytes)
      room = std::min<uint64_t>(room, res_plan.headroom_bytes);
    if (room == UINT64_MAX || (dir_bytes <= room / 4 && needed <= (room / 5) * 4))
      canonical = true;
  }

  auto cache = std::make_shared<LambdaBatchCache>();
  cache->total_input_targets = valid_targets.size();
  cache->check_mode = check_batch;
  cache->allow_singleton_chunks = (request.lambda_rhs_tile == 1);
  cache->use_aibj_schur = use_aibj_schur;
  cache->full_ortho_bytes = live_sol_bytes;
  cache->eff_ortho_bytes = eff_ortho_bytes;
  cache->aibj_bytes = live_aibj_bytes;
  cache->a1_setup_bytes = a1_setup_bytes;
  cache->a1_rhs_ws_bytes = a1_rhs_ws_bytes;
  cache->seq_sched = seq_sched;
  cache->seq_waves = seq_waves;
  cache->can_state_par = can_state_par;
  cache->state_use_schur = std::move(state_schur);

  if (canonical) {
    // All N columns belong to this same T, denominator view, projected
    // diagonal, state-specific shift, and Schur mask. Replanning a gradient
    // destroys this cache. The underlying RMA windows charge the ledger.
    const size_t N = N_states;
    const auto needed = xms_memory::sizing::sum({chosen.total_bytes,
        xms_memory::sizing::product({N,N,eff_ortho_bytes})});
    auto room = xms_memory::ledger() ? xms_memory::ledger()->available() : UINT64_MAX;
    if (res_plan.hard_limit_bytes)
      room = std::min<uint64_t>(room,res_plan.headroom_bytes / 5 * 4);
    if (needed > room) {
      if (explicit_canonical)
        throw xms_memory::Refused("canonical lambda directions and batch require " +
            std::to_string(needed) + " bytes, available " + std::to_string(room));
      canonical = false;
    }
  }
  const size_t B_max = canonical ? std::min(chosen.B,request.canonical_target_tile) : chosen.B;
  const size_t n_bal = (K_uniq + B_max - 1) / B_max;
  const size_t base_cap = K_uniq / n_bal;
  const size_t rem_cap = K_uniq % n_bal;
  if (canonical) {
    const size_t N = N_states;
    cache->directions.resize(N);
    cache->source_true_err.assign(N, std::vector<double>(N, std::numeric_limits<double>::quiet_NaN()));
    for (size_t first=0; first<N; first+=chosen.B) {
      LambdaBatchCache::ChunkPlan source;
      source.source = true;
      source.max_block_sub = chosen.sub;
      for (size_t m=first; m<std::min(N,first+chosen.B); ++m)
        source.uniq_targets.emplace_back(m,m);
      cache->chunks.push_back(std::move(source));
    }
  }
  const size_t first_target = cache->chunks.size();

  std::vector<LambdaBatchCache::ChunkPlan> raw_chunks;
  size_t cur_chunk_idx = 0;
  auto chunk_cap_for = [&](size_t ci) -> size_t {
    if (ci < n_bal) return std::min<size_t>(B_max, base_cap + (ci < rem_cap ? 1 : 0));
    return B_max;
  };
  LambdaBatchCache::ChunkPlan cur;
  for (size_t idx = 0; idx < valid_targets.size(); ++idx) {
    const auto& key = valid_targets[idx];
    const auto it = cur.target_counts.find(key);
    if (it != cur.target_counts.end()) {
      ++it->second;
      continue;
    }
    const size_t cap = std::max<size_t>((canonical || cache->allow_singleton_chunks) ? 1 : 2, chunk_cap_for(cur_chunk_idx));
    if (cur.uniq_targets.size() >= cap) {
      raw_chunks.push_back(std::move(cur));
      cur = LambdaBatchCache::ChunkPlan{};
      ++cur_chunk_idx;
    }
    cur.uniq_targets.push_back(key);
    cur.target_counts.emplace(key, 1);
  }
  if (!cur.uniq_targets.empty())
    raw_chunks.push_back(std::move(cur));

  for (size_t ci = 0; ci < raw_chunks.size(); ++ci) {
    if (canonical || cache->allow_singleton_chunks || raw_chunks[ci].uniq_targets.size() >= 2) {
      const size_t b_c = raw_chunks[ci].uniq_targets.size();
      const int sub_c = std::min<int>(chosen.sub, desired_sub_for(b_c));
      raw_chunks[ci].max_block_sub = sub_c;
      cache->chunks.push_back(std::move(raw_chunks[ci]));
    } else if (check_batch) {
      const auto& tk = raw_chunks[ci].uniq_targets[0];
      cout << "    * LAMBDA_BATCH_CHECK note: singleton tail target=(" << tk.first << "," << tk.second
           << ") routed to sequential solver" << endl;
    }
  }
  if (cache->chunks.empty()) return;

  // Cross-chunk A1 operator context reuse (ws_/mws_ released between chunks; freed on last chunk)
  const size_t total_ctx_bytes = static_cast<size_t>(nstates_) * a1_setup_bytes;
  cache->keep_a1_ctx = (cache->chunks.size() > 1) &&
      (opt_cfg.memory_residency == "off" || res_plan.hard_limit_bytes == 0 ||
       total_ctx_bytes <= res_plan.headroom_bytes / 8);
  const size_t total_schur_corr_bytes = static_cast<size_t>(nstates_) * eff_ortho_bytes;
  cache->keep_schur_corr = !zero_aibj && cache->keep_a1_ctx && all_states_schur &&
      total_schur_corr_bytes <= (256ull * 1024 * 1024) &&
      (opt_cfg.memory_residency == "off" || res_plan.hard_limit_bytes == 0 ||
       total_schur_corr_bytes <= res_plan.headroom_bytes / 16);
  if (cache->keep_a1_ctx)
    cache->a1_ctxs.resize(nstates_);
  if (cache->keep_schur_corr)
    cache->schur_corr_bases.resize(nstates_);

  // Effective Krylov recycle cap for cross-chunk harvesting (isolated from check mode)
  if (!canonical && !check_batch && cache->chunks.size() > 1 &&
      opt_cfg.lambda_recycle && opt_cfg.lambda_recycle_max_vecs > 0 && eff_ortho_bytes > 0) {
    const size_t pair_bytes = 2 * eff_ortho_bytes;
    size_t recycle_cap_bytes = 0;
    if (opt_cfg.lambda_recycle_mb_set) {
      recycle_cap_bytes = ::bagel::smith_opt::mib_to_bytes_clamped(opt_cfg.lambda_recycle_mb);
    } else if (opt_cfg.state_memory_mb_set) {
      recycle_cap_bytes = ::bagel::smith_opt::mib_to_bytes_clamped(opt_cfg.state_memory_mb) / 4;
    } else {
      const size_t active_bytes = chosen.total_bytes;
      size_t extra_avail = 0;
      if (opt_cfg.memory_residency != "off" && res_plan.hard_limit_bytes > 0) {
        extra_avail = (res_plan.headroom_bytes > active_bytes)
            ? (res_plan.headroom_bytes - active_bytes) : 0;
      } else {
        const std::string scratch_dir =
            (opt_cfg.local_rma && opt_cfg.rma_scratch_enabled) ? opt_cfg.rma_scratch_dir : std::string();
        extra_avail = ::bagel::thread_budget::available_extra_worker_bytes(
            active_bytes, 2ull * 1024 * 1024 * 1024, scratch_dir);
      }
      recycle_cap_bytes = std::min<size_t>(extra_avail / 4, 8ull * 1024 * 1024 * 1024);
    }
    const size_t denom_bytes = static_cast<size_t>(std::max<int>(nstates_, 1)) * pair_bytes;
    const size_t per_state_max = denom_bytes ? (recycle_cap_bytes / denom_bytes) : 0;
    cache->effective_max_recycle = static_cast<int>(std::min<size_t>(
        static_cast<size_t>(opt_cfg.lambda_recycle_max_vecs), per_state_max));
  }

  lambda_batch_cache_ = std::move(cache);

  // Solve the directions once. Only one reconstructed chunk is live at
  // a time, including when late requests duplicate earlier targets.
  for (size_t ci=0; ci<=first_target; ++ci) {
    if (!solve_lambda_batch_chunk(ci)) {
      if (lambda_batch_cache_) {
        std::lock_guard<std::mutex> lk(lambda_batch_cache_->mtx);
        lambda_batch_cache_->entries.clear();
        lambda_batch_cache_->chunks.clear();
        lambda_batch_cache_->directions.clear();
        lambda_batch_cache_->source_true_err.clear();
        lambda_batch_cache_->a1_ctxs.clear();
        lambda_batch_cache_->schur_corr_bases.clear();
        lambda_batch_cache_->state_use_schur.clear();
        lambda_batch_cache_->state_wall_hint.clear();
      }
      lambda_batch_cache_.reset();
      if (explicit_canonical) throw xms_memory::Refused("canonical lambda batch rejected by operator, wave or convergence guard");
      break;
    }
  }
}


bool CASPT2::CASPT2::solve_lambda_batch_chunk(const std::size_t chunk_idx) {
  auto cache = lambda_batch_cache_;
  if (!cache || chunk_idx >= cache->chunks.size()) return false;
  std::lock_guard<std::mutex> exec_lk(cache->exec_mtx);

  const auto& opt_cfg = ::bagel::smith_opt::active_config();
  const bool zero_aibj = ::bagel::SMITH::CASPT2::is_aibj_stream_v2(v2_.get());
  const bool check_batch = cache->check_mode;
  const bool canonical = !cache->directions.empty();
  const bool source = cache->chunks[chunk_idx].source;
  const bool reconstruct = canonical && !source;
  const bool iprof = caspt2_iter_profile_enabled();

  std::vector<std::pair<int, int>> chunk_targets;
  std::map<std::pair<int, int>, int> chunk_counts;
  int req_max_sub = 10;
  bool has_more_chunks = false;
  size_t n_chunks = 0;
  std::vector<std::shared_ptr<bagel::SMITH::CASPT2::OrthogonalResidualContext>> prev_a1_ctxs;
  std::vector<std::shared_ptr<MultiTensor_<double>>> prev_schur_corrs;
  std::vector<double> prev_wall_hints;
  {
    std::lock_guard<std::mutex> lk(cache->mtx);
    n_chunks = cache->chunks.size();
    auto& ch = cache->chunks[chunk_idx];
    if (ch.solved || ch.failed || ch.uniq_targets.empty() || (!canonical && !cache->allow_singleton_chunks && ch.uniq_targets.size()<2)) return ch.solved;
    chunk_targets = ch.uniq_targets;
    chunk_counts = ch.target_counts;
    req_max_sub = ch.max_block_sub;
    for (size_t ci = 0; ci < n_chunks; ++ci) {
      if (ci != chunk_idx && !cache->chunks[ci].solved && !cache->chunks[ci].failed) {
        has_more_chunks = true;
        break;
      }
    }
    if (cache->keep_a1_ctx) prev_a1_ctxs = cache->a1_ctxs;
    if (cache->keep_schur_corr) prev_schur_corrs = cache->schur_corr_bases;
    prev_wall_hints = cache->state_wall_hint;
  }

  const size_t K_c = chunk_targets.size();
  auto cached_diag = lookup_projected_diag(t_orthogonal_.get());
  auto dv_all = t_orthogonal_->denom_view();
  if (static_cast<int>(cached_diag.size()) != nstates_ || !dv_all) return false;

  // Refresh residency plan before each chunk (lazy chunks run while earlier Phase A densities stay live).
  const std::string res_scratch_dir =
      opt_cfg.rma_scratch_enabled ? opt_cfg.rma_scratch_dir : std::string();
  ::bagel::thread_budget::ResidencyPlan res_plan;
  if (opt_cfg.memory_residency != "off") {
    res_plan = ::bagel::thread_budget::query_residency_plan(
        res_scratch_dir, ::bagel::smith_opt::residency_limit_bytes(opt_cfg),
        /*force_refresh=*/true);
  }

  const int total_p = ::bagel::thread_budget::total_threads();
  bool ctx_already_resident = (chunk_idx > 0 && cache->keep_a1_ctx &&
      static_cast<int>(prev_a1_ctxs.size()) == nstates_);
  for (int l = 0; l < nstates_ && ctx_already_resident; ++l)
    if (!prev_a1_ctxs[l]) ctx_already_resident = false;
  const size_t new_setup_per_worker = ctx_already_resident ? 0 : cache->a1_setup_bytes;
  const size_t multi_ws = new_setup_per_worker + (std::min<size_t>(K_c, 4) + 1) * cache->a1_rhs_ws_bytes;
  const size_t base_w =
      (2 * K_c + 2) * cache->eff_ortho_bytes + multi_ws + (cache->use_aibj_schur ? cache->aibj_bytes : 0);
  const size_t shared_S = K_c * static_cast<size_t>(nstates_) * cache->full_ortho_bytes;
  const int chunk_min_floor = (cache->eff_ortho_bytes >= 256ull * 1024 * 1024)
      ? std::max<int>(3, static_cast<int>(K_c) + 2)
      : std::max<int>(8, static_cast<int>(K_c) * 2 + 4);
  const int min_sub = std::min<int>(req_max_sub, chunk_min_floor);

  auto choose_chunk_sched = [&](int& out_sub, ::bagel::thread_budget::StateSchedule& out_sched,
                                bool& out_ok_res, bool& out_ok_wave) {
    out_sub = req_max_sub;
    out_ok_res = false;
    out_ok_wave = false;
    bool has_hard = false;
    size_t safe_budget = std::numeric_limits<size_t>::max();
    if (opt_cfg.memory_residency != "off" && res_plan.hard_limit_bytes > 0) {
      has_hard = true;
      safe_budget = std::min<size_t>(safe_budget, (res_plan.headroom_bytes * 4) / 5);
    }
    if (xms_memory::enabled() && xms_memory::ledger()) {
      has_hard = true;
      safe_budget = std::min<size_t>(safe_budget, (xms_memory::ledger()->available() / 5) * 4);
    }
    if (!has_hard) safe_budget = 0;
    bool have_res = false;
    for (int sub = req_max_sub; sub >= min_sub; --sub) {
      const size_t w = base_w + 2 * static_cast<size_t>(sub) * cache->eff_ortho_bytes;
      size_t budget = ::bagel::smith_opt::state_memory_budget_bytes(
          opt_cfg, ::bagel::smith_opt::StateMemoryPhase::PT2Solver, w, shared_S);
      bool ok_r = true;
      if (has_hard) {
        if (shared_S + w > safe_budget) {
          ok_r = false;
          budget = 0;
        } else {
          budget = std::min<size_t>(budget, safe_budget - shared_S - w);
        }
      }
      const auto sched = cache->can_state_par
          ? ::bagel::thread_budget::choose_state_schedule(
                nstates_, total_p, w, budget,
                opt_cfg.state_teams, opt_cfg.state_inner_threads)
          : ::bagel::thread_budget::StateSchedule{1, total_p};
      const int waves = (nstates_ + sched.outer_teams - 1) / sched.outer_teams;
      const bool ok_w =
          (waves < cache->seq_waves) ||
          (waves == cache->seq_waves && sched.inner_threads >= cache->seq_sched.inner_threads);
      if (ok_r && ok_w) {
        out_sub = sub;
        out_sched = sched;
        out_ok_res = true;
        out_ok_wave = true;
        return;
      }
      if (!have_res && ok_r) {
        out_sub = sub;
        out_sched = sched;
        out_ok_res = true;
        out_ok_wave = false;
        have_res = true;
      } else if (!have_res && sub == min_sub) {
        out_sub = sub;
        out_sched = sched;
      }
    }
  };

  int chunk_max_sub = req_max_sub;
  ::bagel::thread_budget::StateSchedule batch_sched{1, total_p};
  bool ok_res = false, ok_wave = false;
  choose_chunk_sched(chunk_max_sub, batch_sched, ok_res, ok_wave);
  if ((!ok_res || (!ok_wave && opt_cfg.lambda_batch == "auto")) &&
      opt_cfg.memory_residency != "off" && res_plan.hard_limit_bytes > 0) {
    ::bagel::rma_scratch::trim_idle(0);
    res_plan = ::bagel::thread_budget::query_residency_plan(
        res_scratch_dir, ::bagel::smith_opt::residency_limit_bytes(opt_cfg),
        /*force_refresh=*/true);
    choose_chunk_sched(chunk_max_sub, batch_sched, ok_res, ok_wave);
  }

  auto mark_chunk_failed = [&]() {
    std::lock_guard<std::mutex> lk(cache->mtx);
    cache->chunks[chunk_idx].failed = true;
    bool any_pending = false;
    for (size_t ci = 0; ci < cache->chunks.size(); ++ci) {
      if (!cache->chunks[ci].solved && !cache->chunks[ci].failed) {
        any_pending = true;
        break;
      }
    }
    if (!any_pending) {
      cache->a1_ctxs.clear();
      cache->schur_corr_bases.clear();
    }
  };

  if (!ok_res || (!ok_wave && opt_cfg.lambda_batch == "auto")) {
    mark_chunk_failed();
    if (check_batch && !ok_res) {
      std::ostringstream oss;
      oss << "LAMBDA_BATCH_CHECK failed: insufficient residency headroom for lazy chunk "
          << (chunk_idx + 1) << "/" << n_chunks << " (headroom=" << (res_plan.headroom_bytes >> 20) << " MiB)";
      throw std::runtime_error(oss.str());
    }
    const int bw = (nstates_ + batch_sched.outer_teams - 1) / batch_sched.outer_teams;
    cout << "    * CASPT2 lambda_batch chunk " << (chunk_idx + 1) << "/" << n_chunks
         << " fell back to sequential (" << (!ok_res ? "residency guard" : "wave guard")
         << ": teams=" << batch_sched.outer_teams << "x" << batch_sched.inner_threads
         << " [" << bw << "w] vs seq [" << cache->seq_waves << "w], headroom="
         << (res_plan.headroom_bytes >> 20) << " MiB)" << endl;
    return false;
  }

  const double t_chunk0 = steady_now_sec();
  const double shift2 = info_->shift() * info_->shift();
  const OperatorFingerprint op_fp{nstates_, info_->sssr(), info_->shift_imag(), info_->shift(), e0all_};

  using Denominators = Orthogonal_Basis::SolverDenominators;
  std::vector<std::shared_ptr<Orthogonal_Basis>> l_orths(K_c);
  for (size_t k = 0; k < K_c; ++k) {
    l_orths[k] = std::make_shared<Orthogonal_Basis>(
        *t_orthogonal_, /*clone=*/true, /*residual=*/false, Denominators::share_read_only_deferred);
  }
  auto src_ob = std::make_shared<Orthogonal_Basis>(
      *t_orthogonal_, /*clone=*/true, /*residual=*/true, Denominators::share_read_only_deferred);

  const auto make_fast_lam_sourceq = [](CASPT2& obj, const bool reset, const bool diagonal) -> shared_ptr<Queue> {
    if (::bagel::SMITH::auto_rt::auto_codegen_v2_enabled() && mpi__->size() == 1 &&
        obj.s && obj.h1_ && obj.v2_ && obj.s->storage_window().is_local_storage() &&
        obj.h1_->storage_window().is_local_storage() && obj.v2_->storage_window().is_local_storage()) {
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

  auto alloc_mt_for_state = [](Orthogonal_Basis& ob, const int st, const bool include_aibj, const bool zero_it) {
    auto mt = std::make_shared<MultiTensor_<double>>(Excitations::total);
    const int lim = include_aibj ? static_cast<int>(Excitations::total) : static_cast<int>(Excitations::aibj);
    for (int iext = 0; iext < lim; ++iext)
      mt->at(iext) = ob.alloc_sector_tensor(iext, st);
    if (zero_it) parallel_zero_multitensor(*mt);
    return mt;
  };

  struct BatchStateProfile {
    double wall_s = 0.0;
    double setup_s = 0.0, src_s = 0.0, op_s = 0.0, compact_s = 0.0, gram_s = 0.0, comb_s = 0.0;
    double max_true_err = 0.0;
    size_t op_calls = 0, rhs_cols = 0, compactions = 0, restarts = 0, spectators = 0, zero_iters = 0;
  };
  std::vector<uint8_t> state_ok(nstates_, 0);
  std::vector<BatchStateProfile> state_profs(nstates_);
  std::vector<std::string> state_logs(nstates_);
  std::vector<std::shared_ptr<bagel::SMITH::CASPT2::OrthogonalResidualContext>> state_new_ctxs(nstates_);
  std::vector<std::shared_ptr<MultiTensor_<double>>> state_new_schur_corrs(nstates_);
  std::vector<std::vector<double>> state_chunk_src_errs(nstates_);

  auto weight = [&](int l, int m, size_t k) {
    const int j = chunk_targets[k].first, i = chunk_targets[k].second;
    if (source) return m == j ? 1.0 : 0.0;
    const double u = (*heff_)(l,j), v = (*heff_)(l,i);
    return m == l ? 2.0*u*v : 0.5*(u*(*heff_)(m,i) + v*(*heff_)(m,j));
  };

  // Handle all-spectator states upfront so wave-boosted scheduling counts only active states
  std::vector<int> run_states;
  run_states.reserve(nstates_);
  for (int l = 0; l < nstates_; ++l) {
    bool any_active = canonical;
    for (size_t k = 0; k < K_c; ++k) {
      const double u = (*heff_)(l, chunk_targets[k].first);
      const double v = (*heff_)(l, chunk_targets[k].second);
      if (std::max(std::abs(u), std::abs(v)) >= 1.0e-14) {
        any_active = true;
        break;
      }
    }
    if (!any_active) {
      for (size_t k = 0; k < K_c; ++k) {
        l_orths[k]->attach_state_data(l, alloc_mt_for_state(*l_orths[k], l, /*include_aibj=*/!zero_aibj, /*zero_it=*/true));
        ++state_profs[l].spectators;
      }
      state_ok[l] = 1;
    } else {
      run_states.push_back(l);
    }
  }

  auto solve_state_batch = [&](CASPT2& obj, bagel::SMITH::CASPT2::SolverWorkspace& ws,
                               const int l, std::ostream& log_out) {
    const double t_st0 = steady_now_sec();
    BatchStateProfile& prof = state_profs[l];
    // 1. Identify active targets vs exact spectator zero-weight targets (two-coefficient rule)
    std::vector<size_t> active_targets;
    std::vector<double> w_diag;
    active_targets.reserve(K_c);
    w_diag.reserve(K_c);
    for (size_t k = 0; k < K_c; ++k) {
      const double u = (*heff_)(l, chunk_targets[k].first);
      const double v = (*heff_)(l, chunk_targets[k].second);
      if (!canonical && std::max(std::abs(u), std::abs(v)) < 1.0e-14) {
        l_orths[k]->attach_state_data(l, alloc_mt_for_state(*l_orths[k], l, /*include_aibj=*/!zero_aibj, /*zero_it=*/true));
        ++prof.spectators;
      } else {
        active_targets.push_back(k);
        w_diag.push_back(weight(l,l,k));
      }
    }
    const size_t n_act = active_targets.size();
    if (n_act == 0) {
      state_ok[l] = 1;
      return;
    }

    // 2. Acquire cached or initialize exact pure-orthogonal operator context ONCE for state l
    const double t_setup0 = iprof ? steady_now_sec() : 0.0;
    const bool state_use_schur =
        (l < static_cast<int>(cache->state_use_schur.size())) && (cache->state_use_schur[l] != 0);
    std::shared_ptr<bagel::SMITH::CASPT2::OrthogonalResidualContext> a1_ctx_ptr;
    if (cache->keep_a1_ctx && l < static_cast<int>(prev_a1_ctxs.size()) && prev_a1_ctxs[l]) {
      a1_ctx_ptr = prev_a1_ctxs[l];
    } else {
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
      a1_ctx_ptr = std::make_shared<bagel::SMITH::CASPT2::OrthogonalResidualContext>();
      if (!obj.rdm1_ || !obj.rdm2_ || !obj.rdm3_ ||
          !a1_ctx_ptr->init(l, *obj.f1_, *obj.rdm1_, *obj.rdm2_, *obj.rdm3_,
                            *denom_, *dv_all, closed_, active_, virt_,
                            e0loc_diag, shift2)) {
        state_ok[l] = 0;
        return;
      }
      if (cache->keep_a1_ctx && has_more_chunks)
        state_new_ctxs[l] = a1_ctx_ptr;
    }
    auto& a1_ctx = *a1_ctx_ptr;
    struct ScopedA1WsRelease {
      bagel::SMITH::CASPT2::OrthogonalResidualContext* ctx;
      ~ScopedA1WsRelease() { if (ctx) ctx->release_workspace(); }
    } a1_ws_guard{&a1_ctx};

    if (!zero_aibj && !check_batch && opt_cfg.orth_residual_verify &&
        a1_ctx.max_ovlp_cond() > opt_cfg.orth_residual_verify_cond) {
      state_ok[l] = 0;
      return;
    }
    if (opt_cfg.lambda_batch == "auto" &&
        a1_ctx.max_ovlp_cond() * info_->thresh() > 1.0e2) {
      state_ok[l] = 0;
      return;
    }

    const Tensor_<double>* ref_d_ten = zero_aibj
        ? nullptr
        : (cached_diag[l]->at(Excitations::aibj)
               ? cached_diag[l]->at(Excitations::aibj).get()
               : (t_orthogonal_->data(l)->at(Excitations::aibj)
                      ? t_orthogonal_->data(l)->at(Excitations::aibj).get()
                      : nullptr));
    const double ref_d_scale = (zero_aibj || !cached_diag[l]->at(Excitations::aibj)) ? (-shift2) : 1.0;
    const bool have_zero_aibj_corr = zero_aibj &&
        (aibj_schur_corr_folded_ ||
         (l < static_cast<int>(aibj_lambda_schur_corr_.size()) &&
          static_cast<bool>(aibj_lambda_schur_corr_[l])));
    if (zero_aibj && (!state_use_schur || !have_zero_aibj_corr)) {
      state_ok[l] = 0;
      return;
    }
    if (!zero_aibj && state_use_schur && !ref_d_ten) {
      state_ok[l] = 0;
      return;
    }
    if (iprof) prof.setup_s += steady_now_sec() - t_setup0;

    const size_t full_ortho_size = (zero_aibj && dv_all)
        ? (dv_all->total_elements(l) + t_orthogonal_->data(l)->nref())
        : t_orthogonal_->data(l)->size();
    const double full_scale = std::pow(static_cast<double>(full_ortho_size), 0.25);
    const double conv_thresh = lambda_conv_threshold(info_->thresh(), state_use_schur, info_->grad(), check_batch)
                             / (source ? (2.0*nstates_) : 1.0);

    // Exact triangle-inequality certification for canonical target reconstruction:
    //   ||A_l (sum_m w_m x^(m)_l) + sum_m w_m b^(m)_l|| / full_scale <= sum_m |w_m| * err^(m)_l + fp64_pad.
    // Because source_true_err[m][l] is already an exact post-matvec orthogonal residual (no recurrence drift),
    // linear combination roundoff is O(N * eps_mach * sum |w_m|) and does not require a strict 1e8 cond(S) gate.
    std::vector<uint8_t> certified(n_act, 0);
    std::vector<double> cert_bounds(n_act, 0.0);
    bool any_need_rhs = !reconstruct || check_batch;
    if (reconstruct && !check_batch &&
        static_cast<int>(cache->source_true_err.size()) == nstates_ &&
        a1_ctx.max_ovlp_cond() <= 1.0e11) {
      const double fp64_pad = 1.0e-13 * static_cast<double>(std::max(1, nstates_));
      for (size_t a = 0; a < n_act; ++a) {
        bool ok = true;
        double bound = 0.0;
        double sum_abs_w = 0.0;
        for (int m = 0; m < nstates_; ++m) {
          const double w = weight(l, m, active_targets[a]);
          if (w == 0.0) continue;
          if (l >= static_cast<int>(cache->source_true_err[m].size()) ||
              !std::isfinite(cache->source_true_err[m][l])) {
            ok = false;
            break;
          }
          const double aw = std::abs(w);
          sum_abs_w += aw;
          bound += aw * cache->source_true_err[m][l];
        }
        const double total_bound = bound + sum_abs_w * fp64_pad;
        if (ok && std::isfinite(total_bound) && total_bound < 0.75 * conv_thresh) {
          certified[a] = 1;
          cert_bounds[a] = total_bound;
        } else {
          any_need_rhs = true;
        }
      }
    } else if (reconstruct) {
      any_need_rhs = true;
    }

    // 3. Build orthogonal sources for all uncertified active targets (reusing mixed1/2/3 RDM buffers & worker ws)
    const double t_src0 = iprof ? steady_now_sec() : 0.0;
    obj.e0_ = e0all_[l];
    std::vector<std::shared_ptr<MultiTensor_<double>>> rhs(n_act);
    if (any_need_rhs) {
      auto s_red_buf = make_residual_no_aibj(*obj.v2_, obj.closed_, obj.active_, obj.virt_);
      if (!s_red_buf) s_red_buf = obj.init_residual();
      auto s_red_mt = std::make_shared<MultiTensor>(nstates_);
      s_red_mt->at(l) = s_red_buf;
      bool s_red_is_fresh = true;

      auto mixed1 = obj.rdm1all_->at(l, l)->clone();
      auto mixed2 = obj.rdm2all_->at(l, l)->clone();
      auto mixed3 = obj.rdm3all_->at(l, l)->clone();
      bool mixed_dirty = false;

      for (size_t a = 0; a < n_act; ++a) {
        if (certified[a]) continue;
        const size_t k = active_targets[a];
        if (mixed_dirty) {
          mixed1->zero();
          mixed2->zero();
          mixed3->zero();
          mixed_dirty = false;
        }
        bool any_offdiag = false;
        for (int nst = 0; nst < nstates_; ++nst) {
          if (nst == l) continue;
          const double w = weight(l,nst,k);
          if (w == 0.0) continue;
          any_offdiag = true;
          mixed_dirty = true;
          obj.set_rdm(l, nst);
          mixed1->ax_plus_y(w, obj.rdm1_);
          mixed2->ax_plus_y(w, obj.rdm2_);
          mixed3->ax_plus_y(w, obj.rdm3_);
        }

        // transform_to_orthogonal already zeroes every sector when any_offdiag is true
        auto r_mt = alloc_mt_for_state(*src_ob, l, /*include_aibj=*/!state_use_schur, /*zero_it=*/!any_offdiag);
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

    // 4. Shared Schur RHS correction ONCE per state (cached across chunks when small;
    //    already folded into cached_diag[l] when zero_aibj && aibj_schur_corr_folded_).
    if (state_use_schur && any_need_rhs && !(zero_aibj && aibj_schur_corr_folded_)) {
      bool any_w_diag = false;
      for (size_t a = 0; a < n_act; ++a) {
        if (!certified[a] && w_diag[a] != 0.0) { any_w_diag = true; break; }
      }
      if (any_w_diag) {
        std::shared_ptr<MultiTensor_<double>> schur_corr_base;
        if (zero_aibj) {
          schur_corr_base = aibj_lambda_schur_corr_[l];
        } else if (cache->keep_schur_corr && l < static_cast<int>(prev_schur_corrs.size()) && prev_schur_corrs[l]) {
          schur_corr_base = prev_schur_corrs[l];
        } else {
          schur_corr_base = alloc_mt_for_state(*src_ob, l, /*include_aibj=*/false, /*zero_it=*/true);
          a1_ctx.eval_schur_corr_from_bd(*ref_d_ten, *schur_corr_base);
          if (cache->keep_schur_corr && has_more_chunks)
            state_new_schur_corrs[l] = schur_corr_base;
        }
        for (size_t a = 0; a < n_act; ++a) {
          if (!certified[a] && w_diag[a] != 0.0)
            mt_axpy_parallel(w_diag[a] * ref_d_scale, *schur_corr_base, *rhs[a]);
        }
      }
    }
    if (iprof) prof.src_s += steady_now_sec() - t_src0;

    // 5. Initialize lazy iterates x[a] (null until convergence unless Krylov-seeded),
    //    immutable r0[a], and preconditioned candidates p_next[a].
    const int local_max_sub = (n_act == 1)
        ? std::min<int>(chunk_max_sub, std::max<int>(info_->davidson_subspace(), 1))
        : chunk_max_sub;
    std::vector<std::shared_ptr<MultiTensor_<double>>> x(n_act);
    std::vector<std::shared_ptr<MultiTensor_<double>>> r0(n_act);
    std::vector<std::shared_ptr<MultiTensor_<double>>> p_next(n_act);
    std::vector<double> p_norm(n_act, 0.0);
    std::vector<uint8_t> converged(n_act, 0);
    std::vector<uint8_t> was_seeded(n_act, 0);
    std::vector<uint8_t> had_restart(n_act, 0);

    ScopedKrylovRestore krylov_guard;
    if (!canonical && opt_cfg.lambda_recycle && opt_cfg.lambda_recycle_max_vecs > 0)
      krylov_guard.engage(t_orthogonal_.get(), &op_fp, l, state_use_schur);

    if (source)
      state_chunk_src_errs[l].assign(K_c, std::numeric_limits<double>::quiet_NaN());
    std::vector<size_t> nonzero_idx;
    nonzero_idx.reserve(n_act);
    for (size_t a = 0; a < n_act; ++a) {
      if (reconstruct) {
        x[a] = alloc_mt_for_state(*l_orths[active_targets[a]], l, !state_use_schur, true);
        for (int m=0; m<nstates_; ++m) {
          const double w = weight(l,m,active_targets[a]);
          if (w != 0.0) mt_axpy_parallel(w,*cache->directions.at(m)->data(l),*x[a]);
        }
        a1_ctx.zero_nullspace_mt(*x[a]);
        was_seeded[a] = 1;
        if (certified[a]) {
          converged[a] = 1;
          ++prof.zero_iters;
          if (cert_bounds[a] > prof.max_true_err) prof.max_true_err = cert_bounds[a];
        } else {
          nonzero_idx.push_back(a);
        }
      } else if (canonical ? rhs[a]->rms()==0.0 : rhs[a]->rms()<1.0e-15) {
        x[a] = alloc_mt_for_state(*l_orths[active_targets[a]], l, /*include_aibj=*/!state_use_schur, /*zero_it=*/true);
        converged[a] = 1;
        if (source) state_chunk_src_errs[l][active_targets[a]] = 0.0;
        ++prof.zero_iters;
      } else {
        nonzero_idx.push_back(a);
      }
    }

    if (!nonzero_idx.empty() && krylov_guard.active && !krylov_guard.cache.pairs.empty() &&
        mt_same_layout(*krylov_guard.cache.pairs[0].w, *rhs[nonzero_idx[0]])) {
      const size_t m_rec = krylov_guard.cache.pairs.size();
      std::vector<const MultiTensor_<double>*> g_ptrs(nonzero_idx.size());
      for (size_t idx = 0; idx < nonzero_idx.size(); ++idx)
        g_ptrs[idx] = rhs[nonzero_idx[idx]].get();
      std::vector<double> y_mat, g_norm2s;
      mt_project_rhs_batch(krylov_guard.cache.pairs, g_ptrs, y_mat, g_norm2s);

      std::vector<double> y_col(m_rec, 0.0);
      for (size_t idx = 0; idx < nonzero_idx.size(); ++idx) {
        const size_t a = nonzero_idx[idx];
        const double g_norm2 = g_norm2s[idx];
        double proj_norm2 = 0.0;
        for (size_t j = 0; j < m_rec; ++j) {
          y_col[j] = y_mat[j + m_rec * idx];
          proj_norm2 += y_col[j] * y_col[j];
        }
        if (g_norm2 > 0.0 && proj_norm2 >= 0.25 * g_norm2) {
          auto x0_c = ws.acquire_matching(*rhs[a], /*zero_it=*/false);
          auto r0_c = ws.acquire_matching(*rhs[a], /*zero_it=*/false);
          const double r0_norm = mt_linear_combine_uw_and_add_rhs(
              krylov_guard.cache.pairs, y_col, *rhs[a], *x0_c, *r0_c);
          const double init_err = r0_norm / full_scale;
          const double g_norm = std::sqrt(g_norm2);
          const double safe_tol = 0.05 * conv_thresh * full_scale;
          const bool safe_zero_iter = !check_batch && std::isfinite(r0_norm) &&
              (init_err < 0.25 * conv_thresh) &&
              (krylov_guard.cache.max_cond < 1.0e4) &&
              (krylov_guard.cache.max_cond * 1.0e-13 * g_norm < safe_tol);
          const bool safe_shift = std::isfinite(r0_norm) && (r0_norm > 1.0e-30) &&
              (krylov_guard.cache.max_cond * 1.0e-14 * g_norm < safe_tol);
          if (safe_zero_iter) {
            a1_ctx.zero_nullspace_mt(*x0_c);
            x[a] = std::move(x0_c);
            ws.release_multitensor(std::move(r0_c));
            converged[a] = 1;
            was_seeded[a] = 1;
            ++prof.zero_iters;
          } else if (safe_shift) {
            a1_ctx.zero_nullspace_mt(*x0_c);
            a1_ctx.zero_nullspace_mt(*r0_c);
            x[a] = std::move(x0_c);
            r0[a] = std::move(r0_c);
            was_seeded[a] = 1;
          } else {
            ws.release_multitensor(std::move(x0_c));
            ws.release_multitensor(std::move(r0_c));
          }
        }
      }
    }

    for (size_t a = 0; a < n_act; ++a) {
      if (converged[a] || reconstruct) continue;
      if (!was_seeded[a]) {
        // Lazy x[a]: remains nullptr until convergence or genuine restart; r0 aliases rhs
        r0[a] = rhs[a];
      }
      p_next[a] = ws.acquire_matching(*rhs[a], /*zero_it=*/false);
      p_norm[a] = apply_dview_update_mt(*dv_all, l, shift2, *r0[a], *p_next[a]);
    }

    // 6. Canonical-Orthogonalized Sliding-Window Block-LinearRM:
    //    - Zero CGS2 passes; fuses 1/||p|| scaling directly into eval_residual_multi_rhs.
    //    - Maintains S = C^T C, G = Sigma^T Sigma, H = -Sigma^T r0 in fused L1 streams.
    //    - Solves tiny m x m whitened system via S^{-1/2} (cut 1e-12) + G_hat (cut 1e-14).
    //    - In-place optimal-vector compaction with exact changed-row Gram refresh (0 extra op calls!).
    const size_t ldG = static_cast<size_t>(local_max_sub);
    std::vector<std::shared_ptr<MultiTensor_<double>>> C_basis, Sigma_basis;
    C_basis.reserve(ldG);
    Sigma_basis.reserve(ldG);
    std::vector<double> S_mat(ldG * ldG, 0.0);
    std::vector<double> G_mat(ldG * ldG, 0.0);
    std::vector<double> H_mat(ldG * n_act, 0.0);
    std::vector<std::vector<double>> last_alpha(n_act);
    std::vector<std::vector<double>> last_Y(n_act);
    std::vector<double> last_X, last_Ghat;
    size_t last_m = 0, last_ms = 0;
    bool last_s_rank_loss = false, last_g_rank_loss = false;
    double last_cond_S = 1.0, last_cond_Ghat = 1.0;

    // Preallocated scratch buffers (zero per-iteration heap churn)
    std::vector<double> partial_scratch;
    std::vector<double> s_eig_vecs(ldG * ldG, 0.0), s_eigs(ldG, 0.0);
    std::vector<double> gx_tmp(ldG * ldG, 0.0), g_eig_vecs(ldG * ldG, 0.0), g_eigs(ldG, 0.0);
    std::vector<double> h_hat(ldG * n_act, 0.0);
    int lap_lwork = std::max<int>(64, 8 * static_cast<int>(ldG));
    std::vector<double> lap_work(static_cast<size_t>(lap_lwork), 0.0);
    std::vector<const MultiTensor_<double>*> active_r0_ptrs;
    std::vector<const double*> active_alphas;
    std::vector<MultiTensor_<double>*> active_p_ptrs;
    active_r0_ptrs.reserve(n_act);
    active_alphas.reserve(n_act);
    active_p_ptrs.reserve(n_act);

    bool have_p01 = false;
    size_t p01_a0 = 0, p01_a1 = 0;
    double p01_val = 0.0;

    struct HarvestItem {
      size_t a_idx = 0;
      std::shared_ptr<MultiTensor_<double>> u_opt;    // null => use x[a_idx] directly!
      std::shared_ptr<MultiTensor_<double>> w_owned;
    };
    std::vector<HarvestItem> harvest_items;
    bool op_audited = false;

    auto reset_subspace_state = [&]() {
      for (size_t j = 0; j < C_basis.size(); ++j) ws.release_multitensor(std::move(C_basis[j]));
      for (size_t j = 0; j < Sigma_basis.size(); ++j) ws.release_multitensor(std::move(Sigma_basis[j]));
      C_basis.clear();
      Sigma_basis.clear();
      std::fill(S_mat.begin(), S_mat.end(), 0.0);
      std::fill(G_mat.begin(), G_mat.end(), 0.0);
      std::fill(H_mat.begin(), H_mat.end(), 0.0);
      for (size_t a = 0; a < n_act; ++a) {
        last_alpha[a].clear();
        last_Y[a].clear();
      }
      last_X.clear();
      last_Ghat.clear();
      last_m = 0;
      last_ms = 0;
      last_s_rank_loss = false;
      last_g_rank_loss = false;
      last_cond_S = 1.0;
      last_cond_Ghat = 1.0;
    };

    auto reclaim_converged_target = [&](const size_t a) {
      if (p_next[a]) ws.release_multitensor(std::move(p_next[a]));
      p_norm[a] = 0.0;
      if (r0[a]) {
        if (r0[a].get() != rhs[a].get())
          ws.release_multitensor(std::move(r0[a]));
        else
          r0[a].reset();
      }
      // Keep rhs[a] alive in check_batch until after fallback operator audit!
      if (!check_batch && rhs[a])
        ws.release_multitensor(std::move(rhs[a]));
    };

    auto audit_multi_rhs_op = [&](const std::vector<MultiTensor_<double>*>& xin,
                                  const std::vector<MultiTensor_<double>*>& yout,
                                  const bool check_unit_norm) {
      double max_op_diff = 0.0;
      double max_op_ref = 0.0;
      double max_norm_err = 0.0;
      auto y_ref = ws.acquire_matching(*yout[0], /*zero_it=*/false);
      const int nsec_chk = state_use_schur ? 7 : 8;
      for (size_t c = 0; c < xin.size(); ++c) {
        if (check_unit_norm) {
          const double qn = mt_norm_parallel(*xin[c]);
          const double ne = std::abs(qn - 1.0);
          if (!std::isfinite(ne) || ne > max_norm_err) max_norm_err = ne;
          const double nabs = a1_ctx.max_nullspace_abs(*xin[c]);
          if (!std::isfinite(nabs) || nabs > 0.0) {
            ws.release_multitensor(std::move(y_ref));
            std::ostringstream oss;
            oss << "LAMBDA_BATCH_OP_CHECK failed: non-zero nullspace after fused scaling (state="
                << l << ", max_nullspace_abs=" << nabs << ")";
            throw std::runtime_error(oss.str());
          }
        }
        a1_ctx.apply(*xin[c], *y_ref, state_use_schur, 1.0);
        double ref_c = 0.0;
        const double d_c = mt_max_abs_diff(*yout[c], *y_ref, ref_c, nsec_chk);
        if (!std::isfinite(d_c) || d_c > max_op_diff) max_op_diff = d_c;
        if (ref_c > max_op_ref) max_op_ref = ref_c;
      }
      ws.release_multitensor(std::move(y_ref));
      const double op_tol = 1.0e-12 * std::max(1.0, max_op_ref);
      const bool norm_ok = !check_unit_norm || (std::isfinite(max_norm_err) && max_norm_err < 1.0e-12);
      const bool ok = std::isfinite(max_op_diff) && (max_op_diff < op_tol) && norm_ok;
      const auto saved_flags = log_out.flags();
      const auto saved_prec = log_out.precision();
      log_out << "    * LAMBDA_BATCH_OP_CHECK state=" << l << " nrhs=" << xin.size()
              << " schur=" << (state_use_schur ? 1 : 0)
              << " max_diff=" << scientific << setprecision(3) << max_op_diff
              << " tol=" << op_tol;
      if (check_unit_norm)
        log_out << " norm_err=" << max_norm_err;
      log_out << (ok ? " PASS" : " FAIL") << endl;
      log_out.flags(saved_flags);
      log_out.precision(saved_prec);
      if (!ok) {
        std::ostringstream oss;
        oss << "LAMBDA_BATCH_OP_CHECK failed (state=" << l << ", nrhs=" << xin.size()
            << "): max_diff=" << max_op_diff << " >= tol=" << op_tol
            << " norm_err=" << max_norm_err;
        throw std::runtime_error(oss.str());
      }
      op_audited = true;
    };

    auto fold_x_blocked = [&](const std::vector<size_t>& idx_list, const bool reuse_p_for_x) {
      std::vector<MultiTensor_<double>*> dsts;
      std::vector<size_t> fold_ids;
      std::vector<uint8_t> ow_flags;
      dsts.reserve(idx_list.size());
      fold_ids.reserve(idx_list.size());
      ow_flags.reserve(idx_list.size());
      for (size_t i_a = 0; i_a < idx_list.size(); ++i_a) {
        const size_t a = idx_list[i_a];
        if (C_basis.empty() || last_alpha[a].empty()) {
          if (!x[a])
            x[a] = alloc_mt_for_state(*l_orths[active_targets[a]], l, /*include_aibj=*/!state_use_schur, /*zero_it=*/true);
          continue;
        }
        uint8_t ow = 0;
        if (!x[a]) {
          if (reuse_p_for_x && p_next[a])
            x[a] = std::move(p_next[a]);
          else
            x[a] = ws.acquire_matching(*rhs[a], /*zero_it=*/false);
          ow = 1;
        }
        dsts.push_back(x[a].get());
        fold_ids.push_back(a);
        ow_flags.push_back(ow);
      }
      if (dsts.empty()) return;
      const size_t m_cur = C_basis.size();
      std::vector<double> alpha_mat(m_cur * dsts.size(), 0.0);
      for (size_t j = 0; j < fold_ids.size(); ++j) {
        const auto& alp = last_alpha[fold_ids[j]];
        const size_t lim = std::min<size_t>(m_cur, alp.size());
        for (size_t i_m = 0; i_m < lim; ++i_m)
          alpha_mat[i_m + m_cur * j] = alp[i_m];
      }
      mt_block_axpy_parallel(C_basis, m_cur, alpha_mat, m_cur, dsts, 1.0, nullptr, &ow_flags);
      for (size_t j = 0; j < fold_ids.size(); ++j)
        last_alpha[fold_ids[j]].clear();
    };

    // In-place true residual evaluation: mx <- M*x, then mx += rhs and norm in 1 pass (zero r_new!)
    auto refresh_true_residuals_to_r0 = [&](const std::vector<size_t>& idx_list) {
      if (idx_list.empty()) return;
      have_p01 = false;
      const size_t nref = idx_list.size();
      std::vector<std::shared_ptr<MultiTensor_<double>>> mx(nref);
      std::vector<MultiTensor_<double>*> x_ptrs(nref), mx_ptrs(nref);
      for (size_t i_r = 0; i_r < nref; ++i_r) {
        const size_t a = idx_list[i_r];
        if (!x[a])
          x[a] = alloc_mt_for_state(*l_orths[active_targets[a]], l, /*include_aibj=*/!state_use_schur, /*zero_it=*/true);
        mx[i_r] = ws.acquire_matching(*rhs[a], /*zero_it=*/false);
        x_ptrs[i_r] = x[a].get();
        mx_ptrs[i_r] = mx[i_r].get();
      }
      const double top0 = iprof ? steady_now_sec() : 0.0;
      a1_ctx.eval_residual_multi_rhs(x_ptrs, mx_ptrs, state_use_schur);
      if (iprof) prof.op_s += steady_now_sec() - top0;
      ++prof.op_calls;
      prof.rhs_cols += nref;
      for (size_t i_r = 0; i_r < nref; ++i_r) {
        const size_t a = idx_list[i_r];
        const double r_norm = mt_axpy_and_norm_parallel(1.0, *rhs[a], *mx[i_r]);
        const double err = r_norm / full_scale;
        if (r0[a] && r0[a].get() != rhs[a].get())
          ws.release_multitensor(std::move(r0[a]));
        if (std::isfinite(err) && err < conv_thresh) {
          if (err > prof.max_true_err) prof.max_true_err = err;
          if (source) state_chunk_src_errs[l][active_targets[a]] = err;
          converged[a] = 1;
          r0[a].reset();
          ws.release_multitensor(std::move(mx[i_r]));
          reclaim_converged_target(a);
        } else {
          // True-residual verification rejected convergence after folding x_old: mark had_restart
          // so cross-chunk Krylov harvesting can never pair U = x_old + dx with W = M * dx.
          had_restart[a] = 1;
          r0[a] = std::move(mx[i_r]);
          if (!p_next[a]) p_next[a] = ws.acquire_matching(*rhs[a], /*zero_it=*/false);
          p_norm[a] = apply_dview_update_mt(*dv_all, l, shift2, *r0[a], *p_next[a]);
        }
      }
    };

    // Use the actual target RHS, including the diagonal shift and Schur
    // correction. A failed recombination becomes a normal correction solve.
    if (reconstruct) refresh_true_residuals_to_r0(nonzero_idx);

    auto fold_and_restart = [&](const std::vector<size_t>& idx_list) {
      fold_x_blocked(idx_list, /*reuse_p_for_x=*/false);
      for (size_t i_a = 0; i_a < idx_list.size(); ++i_a)
        had_restart[idx_list[i_a]] = 1;
      reset_subspace_state();
      ++prof.restarts;
      refresh_true_residuals_to_r0(idx_list);
    };

    // In-place optimal-vector sliding-window compaction with exact changed-row Gram refresh.
    // Returns false cleanly if numerical safeguards prefer a genuine true-residual restart.
    auto try_compact_subspace = [&](const std::vector<size_t>& active_list, const size_t n_cand_actual) -> bool {
      const size_t m = C_basis.size();
      if (m < 3 || last_m != m || last_ms == 0 || last_X.size() != m * last_ms) return false;
      if (last_s_rank_loss || last_g_rank_loss || last_cond_S > 1.0e8 || last_cond_Ghat > 1.0e8) return false;

      // 1. Build orthonormal optimal coordinate block U_r (m_s x r_opt) via 2-pass MGS on last_Y
      const size_t ms = last_ms;
      std::vector<std::vector<double>> U_cols;
      U_cols.reserve(active_list.size());
      for (size_t i_a = 0; i_a < active_list.size(); ++i_a) {
        const size_t a = active_list[i_a];
        if (last_Y[a].size() != ms) return false;
        std::vector<double> v = last_Y[a];
        double orig_n2 = 0.0;
        for (size_t i = 0; i < ms; ++i) orig_n2 += v[i] * v[i];
        const double orig_n = std::sqrt(orig_n2);
        if (!std::isfinite(orig_n) || orig_n <= 1.0e-14) continue;
        for (int pass = 0; pass < 2; ++pass) {
          for (size_t q = 0; q < U_cols.size(); ++q) {
            double d = 0.0;
            for (size_t i = 0; i < ms; ++i) d += U_cols[q][i] * v[i];
            for (size_t i = 0; i < ms; ++i) v[i] -= d * U_cols[q][i];
          }
        }
        double vn2 = 0.0;
        for (size_t i = 0; i < ms; ++i) vn2 += v[i] * v[i];
        const double vn = std::sqrt(vn2);
        if (!std::isfinite(vn)) return false;
        if (vn <= 1.0e-8 * orig_n) {
          // Codex safeguard: verify dropped optimal component is negligible in RESIDUAL too
          if (last_Ghat.size() != ms * ms) return false;
          double res2 = 0.0;
          for (size_t i = 0; i < ms; ++i) {
            double gv = 0.0;
            for (size_t j = 0; j < ms; ++j) gv += last_Ghat[i + ms * j] * v[j];
            res2 += v[i] * gv;
          }
          if (!std::isfinite(res2) || std::sqrt(std::max(0.0, res2)) / full_scale >= 0.05 * conv_thresh)
            return false;
          continue;
        }
        const double inv_vn = 1.0 / vn;
        for (size_t i = 0; i < ms; ++i) v[i] *= inv_vn;
        U_cols.push_back(std::move(v));
      }
      const size_t r_opt = U_cols.size();
      if (r_opt == 0 || r_opt > 4) return false;

      const size_t max_m_new = static_cast<size_t>(local_max_sub) - n_cand_actual;
      const size_t free_req = std::max<size_t>(n_cand_actual, std::min<size_t>(4, m - r_opt));
      const size_t target_m_new = std::min<size_t>(max_m_new, (m > free_req) ? (m - free_req) : r_opt);
      if (target_m_new < r_opt || target_m_new >= m) return false;
      const size_t k_keep = target_m_new - r_opt;
      const size_t keep_beg = m - k_keep;
      if (keep_beg <= r_opt) return false;

      // 2. Form P = X * U_r (m x r_opt, satisfying P^T S P = I in physical C-space)
      std::vector<double> P_mat(m * r_opt, 0.0);
      for (size_t q = 0; q < r_opt; ++q) {
        for (size_t j = 0; j < m; ++j) {
          double acc = 0.0;
          for (size_t i = 0; i < ms; ++i)
            acc += last_X[j + m * i] * U_cols[q][i];
          if (!std::isfinite(acc)) return false;
          P_mat[j + m * q] = acc;
        }
      }

      // 3. Zero-allocation in-place compaction + exact changed-row (S, G, H) refresh
      const double t_cmp0 = iprof ? steady_now_sec() : 0.0;
      active_r0_ptrs.resize(active_list.size());
      for (size_t i_a = 0; i_a < active_list.size(); ++i_a)
        active_r0_ptrs[i_a] = r0[active_list[i_a]].get();
      mt_compact_cs_and_refresh_gsh(
          C_basis, Sigma_basis, P_mat, r_opt, keep_beg,
          active_r0_ptrs, active_list, ldG, S_mat, G_mat, H_mat, partial_scratch);

      // Release retired middle slots [r_opt .. keep_beg - 1] back into worker ws immediately
      for (size_t j = r_opt; j < keep_beg; ++j) {
        ws.release_multitensor(std::move(C_basis[j]));
        ws.release_multitensor(std::move(Sigma_basis[j]));
      }
      for (size_t k = 0; k < k_keep; ++k) {
        C_basis[r_opt + k] = std::move(C_basis[keep_beg + k]);
        Sigma_basis[r_opt + k] = std::move(Sigma_basis[keep_beg + k]);
      }
      const size_t m_new = r_opt + k_keep;
      C_basis.resize(m_new);
      Sigma_basis.resize(m_new);

      // Update last_alpha to compacted coordinates (A'_opt = U_r^T Y_u) so fold_x_blocked stays exact
      for (size_t i_a = 0; i_a < active_list.size(); ++i_a) {
        const size_t a = active_list[i_a];
        last_alpha[a].assign(m_new, 0.0);
        for (size_t q = 0; q < r_opt; ++q) {
          double d = 0.0;
          for (size_t i = 0; i < ms; ++i) d += U_cols[q][i] * last_Y[a][i];
          last_alpha[a][q] = d;
        }
        last_Y[a].clear();
      }
      last_X.clear();
      last_Ghat.clear();
      last_m = 0;
      last_ms = 0;
      ++prof.compactions;
      if (iprof) prof.compact_s += steady_now_sec() - t_cmp0;

      // Sanity check refreshed optimal diagonal entries
      for (size_t q = 0; q < r_opt; ++q) {
        const double sq = S_mat[q + ldG * q];
        const double gq = G_mat[q + ldG * q];
        if (!std::isfinite(sq) || sq <= 1.0e-14 || !std::isfinite(gq) || gq <= 0.0)
          return false;
      }
      return true;
    };

    for (int iter = 0; iter < info_->maxiter(); ++iter) {
      std::vector<size_t> active_list;
      active_list.reserve(n_act);
      for (size_t a = 0; a < n_act; ++a) {
        if (!converged[a]) active_list.push_back(a);
      }
      if (active_list.empty()) break;

      // 6a. Collect preconditioned candidates (ZERO CGS2!) + selective near-parallel reorth
      std::vector<std::shared_ptr<MultiTensor_<double>>> q_batch;
      std::vector<double> q_norms;
      std::vector<size_t> q_targets;
      q_batch.reserve(active_list.size());
      q_norms.reserve(active_list.size());
      q_targets.reserve(active_list.size());
      for (size_t i_a = 0; i_a < active_list.size(); ++i_a) {
        const size_t a = active_list[i_a];
        if (!p_next[a] || !std::isfinite(p_norm[a]) || p_norm[a] <= 1.0e-30) {
          if (p_next[a]) ws.release_multitensor(std::move(p_next[a]));
          p_norm[a] = 0.0;
          continue;
        }
        if (check_batch) {
          const double nabs = a1_ctx.max_nullspace_abs(*p_next[a]);
          if (!std::isfinite(nabs) || nabs > 0.0) {
            std::ostringstream oss;
            oss << "LAMBDA_BATCH_CHECK failed: non-zero nullspace on candidate p (state=" << l
                << ", max_nullspace_abs=" << nabs << ")";
            throw std::runtime_error(oss.str());
          }
        }
        q_batch.push_back(std::move(p_next[a]));
        q_norms.push_back(p_norm[a]);
        q_targets.push_back(a);
        p_norm[a] = 0.0;
      }

      // Selective intra-block orthogonalization ONLY when |cos(p0, p1)| > 0.999 (never discard 4.5% component!)
      if (q_batch.size() == 2 && have_p01 && p01_a0 == q_targets[0] && p01_a1 == q_targets[1]) {
        const double denom_n = q_norms[0] * q_norms[1];
        if (denom_n > 0.0 && std::abs(p01_val) > 0.999 * denom_n) {
          const double proj = p01_val / (q_norms[0] * q_norms[0]);
          const double new_n1 = mt_axpy_and_norm_parallel(-proj, *q_batch[0], *q_batch[1]);
          if (!std::isfinite(new_n1) || new_n1 <= 1.0e-8 * q_norms[1]) {
            ws.release_multitensor(std::move(q_batch[1]));
            q_batch.pop_back();
            q_norms.pop_back();
            q_targets.pop_back();
          } else {
            q_norms[1] = new_n1;
          }
        }
      }
      have_p01 = false;

      if (q_batch.empty()) {
        if (!C_basis.empty()) {
          fold_and_restart(active_list);
          continue;
        }
        break;
      }

      // 6b. In-place sliding-window compaction if subspace would overflow (checked AFTER screening!)
      const size_t n_cand = q_batch.size();
      if (!C_basis.empty() &&
          static_cast<int>(C_basis.size()) + static_cast<int>(n_cand) > local_max_sub) {
        if (!try_compact_subspace(active_list, n_cand)) {
          for (size_t c = 0; c < q_batch.size(); ++c)
            ws.release_multitensor(std::move(q_batch[c]));
          q_batch.clear();
          fold_and_restart(active_list);
          continue;
        }
      }

      // 6c. Multi-RHS pure-orthogonal operator evaluation with FUSED 1/||p|| in-place normalization!
      std::vector<std::shared_ptr<MultiTensor_<double>>> w_batch(n_cand);
      std::vector<MultiTensor_<double>*> q_ptrs(n_cand), w_ptrs(n_cand);
      std::vector<double> inv_norms(n_cand);
      for (size_t c = 0; c < n_cand; ++c) {
        w_batch[c] = ws.acquire_matching(*q_batch[c], /*zero_it=*/false);
        q_ptrs[c] = q_batch[c].get();
        w_ptrs[c] = w_batch[c].get();
        inv_norms[c] = 1.0 / q_norms[c];
      }
      const double t_op0 = iprof ? steady_now_sec() : 0.0;
      a1_ctx.eval_residual_multi_rhs(q_ptrs, w_ptrs, state_use_schur, inv_norms);
      if (iprof) prof.op_s += steady_now_sec() - t_op0;
      ++prof.op_calls;
      prof.rhs_cols += n_cand;
      if (check_batch && !op_audited && n_cand >= 2)
        audit_multi_rhs_op(q_ptrs, w_ptrs, /*check_unit_norm=*/true);

      // 6d. Append (C, Sigma = M_l C) and update S, G, H in fused single-stream projection
      const double t_gram0 = iprof ? steady_now_sec() : 0.0;
      const size_t m_old = C_basis.size();
      for (size_t c = 0; c < n_cand; ++c) {
        C_basis.push_back(std::move(q_batch[c]));
        Sigma_basis.push_back(std::move(w_batch[c]));
      }
      const size_t m_new = C_basis.size();

      active_r0_ptrs.resize(active_list.size());
      for (size_t i_a = 0; i_a < active_list.size(); ++i_a)
        active_r0_ptrs[i_a] = r0[active_list[i_a]].get();

      mt_project_cs_gsh_parallel(
          C_basis, Sigma_basis, m_old, n_cand,
          active_r0_ptrs, active_list, ldG,
          S_mat, G_mat, H_mat, partial_scratch);

      // Canonical orthogonalization: S = V_s Lambda_s V_s^T -> X = V_{s,keep} Lambda_{s,keep}^{-1/2}
      const int mi = static_cast<int>(m_new);
      for (size_t j = 0; j < m_new; ++j)
        for (size_t i = 0; i < m_new; ++i)
          s_eig_vecs[i + m_new * j] = S_mat[i + ldG * j];
      int dsyev_info = 0;
      {
        ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(1);
        ::dsyev_("V", "U", &mi, s_eig_vecs.data(), &mi, s_eigs.data(), lap_work.data(), &lap_lwork, &dsyev_info);
      }
      if (dsyev_info != 0 || !std::isfinite(s_eigs[m_new - 1]) || s_eigs[m_new - 1] <= 0.0) {
        if (iprof) prof.gram_s += steady_now_sec() - t_gram0;
        fold_and_restart(active_list);
        continue;
      }

      const double max_s = s_eigs[m_new - 1];
      const double s_cut = 1.0e-12 * std::max(1.0e-30, max_s);
      size_t m_s = 0;
      double min_kept_s = max_s;
      for (size_t p = 0; p < m_new; ++p) {
        if (std::isfinite(s_eigs[p]) && s_eigs[p] > s_cut) {
          ++m_s;
          if (s_eigs[p] < min_kept_s) min_kept_s = s_eigs[p];
        }
      }
      if (m_s == 0) {
        if (iprof) prof.gram_s += steady_now_sec() - t_gram0;
        fold_and_restart(active_list);
        continue;
      }
      const bool s_rank_loss = (m_s < m_new);
      const double cond_S = max_s / std::max(1.0e-30, min_kept_s);

      last_X.resize(m_new * m_s);
      {
        size_t col = 0;
        for (size_t p = 0; p < m_new; ++p) {
          if (!std::isfinite(s_eigs[p]) || s_eigs[p] <= s_cut) continue;
          const double inv_sq = 1.0 / std::sqrt(s_eigs[p]);
          for (size_t i = 0; i < m_new; ++i)
            last_X[i + m_new * col] = s_eig_vecs[i + m_new * p] * inv_sq;
          ++col;
        }
      }

      // Whitened Gram: G_hat = X^T G X, H_hat = X^T H
      for (size_t c = 0; c < m_s; ++c) {
        for (size_t i = 0; i < m_new; ++i) {
          double acc = 0.0;
          for (size_t j = 0; j < m_new; ++j)
            acc += G_mat[i + ldG * j] * last_X[j + m_new * c];
          gx_tmp[i + m_new * c] = acc;
        }
      }
      last_Ghat.resize(m_s * m_s);
      for (size_t c = 0; c < m_s; ++c) {
        for (size_t r = 0; r <= c; ++r) {
          double acc = 0.0;
          for (size_t i = 0; i < m_new; ++i)
            acc += last_X[i + m_new * r] * gx_tmp[i + m_new * c];
          last_Ghat[r + m_s * c] = acc;
          last_Ghat[c + m_s * r] = acc;
          g_eig_vecs[r + m_s * c] = acc;
          g_eig_vecs[c + m_s * r] = acc;
        }
      }
      for (size_t i_a = 0; i_a < active_list.size(); ++i_a) {
        const size_t a = active_list[i_a];
        for (size_t r = 0; r < m_s; ++r) {
          double acc = 0.0;
          for (size_t i = 0; i < m_new; ++i)
            acc += last_X[i + m_new * r] * H_mat[i + ldG * a];
          h_hat[r + m_s * i_a] = acc;
        }
      }

      const int ms_i = static_cast<int>(m_s);
      dsyev_info = 0;
      {
        ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(1);
        ::dsyev_("V", "U", &ms_i, g_eig_vecs.data(), &ms_i, g_eigs.data(), lap_work.data(), &lap_lwork, &dsyev_info);
      }
      if (iprof) prof.gram_s += steady_now_sec() - t_gram0;

      if (dsyev_info != 0 || !std::isfinite(g_eigs[m_s - 1]) || g_eigs[m_s - 1] <= 0.0) {
        fold_and_restart(active_list);
        continue;
      }

      const double max_g = g_eigs[m_s - 1];
      const double g_cut = 1.0e-14 * std::max(1.0e-30, max_g);
      bool g_rank_loss = false;
      double min_used_g = max_g;
      for (size_t p = 0; p < m_s; ++p) {
        if (!std::isfinite(g_eigs[p]) || g_eigs[p] <= g_cut) g_rank_loss = true;
        else if (g_eigs[p] < min_used_g) min_used_g = g_eigs[p];
      }
      const double cond_Ghat = g_rank_loss
          ? std::numeric_limits<double>::infinity()
          : (max_g / std::max(1.0e-30, min_used_g));

      last_m = m_new;
      last_ms = m_s;
      last_s_rank_loss = s_rank_loss;
      last_g_rank_loss = g_rank_loss;
      last_cond_S = cond_S;
      last_cond_Ghat = cond_Ghat;

      // 6e. Solve Y = G_hat^+ H_hat, map A = X * Y, and run Fused Residual + Precond (+ free p01!)
      const double t_comb0 = iprof ? steady_now_sec() : 0.0;
      double max_alpha_norm = 0.0;
      active_alphas.resize(active_list.size());
      active_p_ptrs.resize(active_list.size());
      for (size_t i_a = 0; i_a < active_list.size(); ++i_a) {
        const size_t a = active_list[i_a];
        auto& yv = last_Y[a];
        yv.assign(m_s, 0.0);
        for (size_t p = 0; p < m_s; ++p) {
          if (!std::isfinite(g_eigs[p]) || g_eigs[p] <= g_cut) continue;
          const double* vp = g_eig_vecs.data() + p * m_s;
          double proj = 0.0;
          for (size_t r = 0; r < m_s; ++r) proj += vp[r] * h_hat[r + m_s * i_a];
          const double coeff = proj / g_eigs[p];
          for (size_t r = 0; r < m_s; ++r) yv[r] += coeff * vp[r];
        }
        auto& alp = last_alpha[a];
        alp.assign(m_new, 0.0);
        double an2 = 0.0;
        for (size_t i = 0; i < m_new; ++i) {
          double acc = 0.0;
          for (size_t r = 0; r < m_s; ++r) acc += last_X[i + m_new * r] * yv[r];
          alp[i] = acc;
          an2 += acc * acc;
        }
        const double an = std::sqrt(an2);
        if (an > max_alpha_norm) max_alpha_norm = an;
        active_alphas[i_a] = alp.data();
        if (!p_next[a]) p_next[a] = ws.acquire_matching(*rhs[a], /*zero_it=*/false);
        active_p_ptrs[i_a] = p_next[a].get();
      }

      std::vector<double> res_norms, next_p_norms;
      const bool measure_p01 = (active_list.size() == 2);
      double p01_tmp = 0.0;
      mt_combine_res_and_precond_batch(
          active_r0_ptrs, Sigma_basis, active_alphas, *dv_all, l, shift2,
          active_p_ptrs, res_norms, next_p_norms,
          measure_p01 ? &p01_tmp : nullptr, &partial_scratch);
      if (iprof) prof.comb_s += steady_now_sec() - t_comb0;

      if (measure_p01) {
        have_p01 = true;
        p01_a0 = active_list[0];
        p01_a1 = active_list[1];
        p01_val = p01_tmp;
      }

      std::vector<size_t> newly_conv;
      for (size_t i_a = 0; i_a < active_list.size(); ++i_a) {
        const size_t a = active_list[i_a];
        p_norm[a] = next_p_norms[i_a];
        const double err = res_norms[i_a] / full_scale;
        if (std::isfinite(err) && err < conv_thresh)
          newly_conv.push_back(a);
      }

      if (!newly_conv.empty()) {
        const bool need_true_verify =
            canonical || check_batch ||
            s_rank_loss ||
            g_rank_loss ||
            (a1_ctx.max_ovlp_cond() > 1.0e8) ||
            (cond_S > 1.0e8) ||
            (cond_Ghat > 1.0e8) ||
            (std::sqrt(std::max(1.0, max_g)) * max_alpha_norm * 1.0e-13 >= 0.05 * conv_thresh * full_scale);

        // Cross-chunk Krylov harvesting (isolated from check mode; sliding compaction keeps W = M*C exact!)
        const bool can_harvest_now =
            !check_batch && has_more_chunks && !need_true_verify &&
            !s_rank_loss && !g_rank_loss && (cond_S <= 1.0e6) && (cond_Ghat <= 1.0e6) &&
            krylov_guard.active && cache->effective_max_recycle > 0 &&
            (static_cast<int>(krylov_guard.cache.pairs.size() + harvest_items.size()) < cache->effective_max_recycle);
        if (can_harvest_now) {
          for (size_t i_c = 0; i_c < newly_conv.size(); ++i_c) {
            if (static_cast<int>(krylov_guard.cache.pairs.size() + harvest_items.size()) >= cache->effective_max_recycle)
              break;
            const size_t a = newly_conv[i_c];
            if (had_restart[a] || last_alpha[a].empty()) continue;
            HarvestItem hi;
            hi.a_idx = a;
            if (was_seeded[a]) {
              hi.u_opt = ws.acquire_matching(*rhs[a], /*zero_it=*/true);
              mt_axpy_combo_parallel(C_basis, last_alpha[a], *hi.u_opt, 1.0);
            }
            hi.w_owned = ws.acquire_matching(*rhs[a], /*zero_it=*/true);
            mt_axpy_combo_parallel(Sigma_basis, last_alpha[a], *hi.w_owned, 1.0);
            harvest_items.push_back(std::move(hi));
          }
        }

        // Materialize converged solutions x[a] (reusing p_next[a] directly when !need_true_verify & !x[a]!)
        fold_x_blocked(newly_conv, /*reuse_p_for_x=*/!need_true_verify);

        if (need_true_verify) {
          const bool all_remaining_conv = (newly_conv.size() == active_list.size());
          if (all_remaining_conv)
            reset_subspace_state();
          refresh_true_residuals_to_r0(newly_conv);
          bool any_rejected = false;
          for (size_t i_c = 0; i_c < newly_conv.size(); ++i_c) {
            if (!converged[newly_conv[i_c]]) { any_rejected = true; break; }
          }
          if (any_rejected && !all_remaining_conv) {
            std::vector<size_t> other_unconv;
            for (size_t a = 0; a < n_act; ++a) {
              if (!converged[a] && !last_alpha[a].empty()) {
                other_unconv.push_back(a);
                had_restart[a] = 1;
              }
            }
            fold_x_blocked(other_unconv, /*reuse_p_for_x=*/false);
            reset_subspace_state();
            ++prof.restarts;
            refresh_true_residuals_to_r0(other_unconv);
          }
        } else {
          for (size_t i_c = 0; i_c < newly_conv.size(); ++i_c) {
            const size_t a = newly_conv[i_c];
            converged[a] = 1;
            reclaim_converged_target(a);
          }
        }
      }
    }

    // Fallback operator audit in check mode if all but <=1 target converged at 0-iter
    if (check_batch && !op_audited && n_act >= 2) {
      const size_t na = std::min<size_t>(n_act, 4);
      std::vector<std::shared_ptr<MultiTensor_<double>>> x_chk(na), y_chk(na);
      std::vector<MultiTensor_<double>*> x_ptrs(na), y_ptrs(na);
      std::vector<double> inv_chk(na, 1.0);
      for (size_t c = 0; c < na; ++c) {
        x_chk[c] = ws.acquire_matching(*rhs[c], /*zero_it=*/false);
        mt_copy_parallel(*rhs[c], *x_chk[c]);
        const double rn = mt_norm_parallel(*x_chk[c]);
        if (rn > 1.0e-30) inv_chk[c] = 1.0 / rn;
        y_chk[c] = ws.acquire_matching(*rhs[c], /*zero_it=*/false);
        x_ptrs[c] = x_chk[c].get();
        y_ptrs[c] = y_chk[c].get();
      }
      a1_ctx.eval_residual_multi_rhs(x_ptrs, y_ptrs, state_use_schur, inv_chk);
      audit_multi_rhs_op(x_ptrs, y_ptrs, /*check_unit_norm=*/false);
      for (size_t c = 0; c < na; ++c) {
        ws.release_multitensor(std::move(x_chk[c]));
        ws.release_multitensor(std::move(y_chk[c]));
      }
    }

    bool all_conv = true;
    for (size_t a = 0; a < n_act; ++a) {
      if (!converged[a]) { all_conv = false; break; }
    }
    reset_subspace_state();
    for (size_t a = 0; a < n_act; ++a) {
      if (p_next[a]) ws.release_multitensor(std::move(p_next[a]));
      if (r0[a]) {
        if (r0[a].get() != rhs[a].get())
          ws.release_multitensor(std::move(r0[a]));
        else
          r0[a].reset();
      }
      if (rhs[a]) ws.release_multitensor(std::move(rhs[a]));
    }
    p_next.clear();
    r0.clear();
    rhs.clear();
    a1_ctx.release_workspace();

    if (!all_conv) {
      for (size_t a = 0; a < n_act; ++a) {
        if (x[a]) ws.release_multitensor(std::move(x[a]));
      }
      for (size_t hp = 0; hp < harvest_items.size(); ++hp) {
        if (harvest_items[hp].u_opt) ws.release_multitensor(std::move(harvest_items[hp].u_opt));
        if (harvest_items[hp].w_owned) ws.release_multitensor(std::move(harvest_items[hp].w_owned));
      }
      harvest_items.clear();
      state_ok[l] = 0;
      prof.wall_s = steady_now_sec() - t_st0;
      return;
    }

    // Transactional Krylov harvest publication (before Schur aibj recovery preserves 7-sector layout!)
    if (!harvest_items.empty() && krylov_guard.active && cache->effective_max_recycle > 0) {
      for (size_t hp = 0; hp < harvest_items.size(); ++hp) {
        const MultiTensor_<double>& u_ref = harvest_items[hp].u_opt
            ? *harvest_items[hp].u_opt : *x[harvest_items[hp].a_idx];
        append_orthonormal_pair_move_w(
            krylov_guard.cache, u_ref, std::move(harvest_items[hp].w_owned),
            cache->effective_max_recycle);
        if (harvest_items[hp].u_opt)
          ws.release_multitensor(std::move(harvest_items[hp].u_opt));
      }
    }
    harvest_items.clear();

    // 7. Recover aibj (if Schur) and publish all active targets' orthogonal solutions for state l
    if (state_use_schur && opt_cfg.memory_residency != "off" &&
        cache->aibj_bytes >= 256ull * 1024 * 1024) {
      ws = bagel::SMITH::CASPT2::SolverWorkspace(chunk_max_sub);
      ::bagel::rma_scratch::trim_idle(0);
    }
    for (size_t a = 0; a < n_act; ++a) {
      if (!zero_aibj && !source && state_use_schur) {
        auto amp_aibj = ref_d_ten->clone();
        a1_ctx.recover_aibj(*x[a], *ref_d_ten, *amp_aibj, w_diag[a] * ref_d_scale);
        x[a]->at(Excitations::aibj) = std::move(amp_aibj);
      }
      l_orths[active_targets[a]]->attach_state_data(l, std::move(x[a]));
    }
    state_ok[l] = 1;
    prof.wall_s = steady_now_sec() - t_st0;
  };

  // Worker-lifetime SolverWorkspace + Critical-path ordering + Boosted tail wave (e.g. 4c SA5: 4x1 + 1x4!)
  const int n_run = static_cast<int>(run_states.size());
  const int T_full = (n_run > 0) ? std::min<int>(batch_sched.outer_teams, n_run) : 1;
  const int tail_rem = (T_full > 1) ? (n_run % T_full) : 0;
  const int tail_inner = (tail_rem > 0) ? (total_p / tail_rem) : 0;
  const bool use_boosted_tail =
      (T_full > 1 && opt_cfg.state_teams == 0 && opt_cfg.state_inner_threads == 0 &&
       tail_rem > 0 && tail_inner > batch_sched.inner_threads);

  if (static_cast<int>(prev_wall_hints.size()) == nstates_ && n_run > 1) {
    // With boosted tail, put the slowest tail_rem states in the fast multithreaded tail wave!
    // Without boosted tail, put the slowest states first under schedule(dynamic, 1).
    std::stable_sort(run_states.begin(), run_states.end(), [&](const int a, const int b) {
      return use_boosted_tail ? (prev_wall_hints[a] < prev_wall_hints[b])
                              : (prev_wall_hints[a] > prev_wall_hints[b]);
    });
  }

  if (n_run > 0 && T_full > 1) {
    const int n_full = n_run - (use_boosted_tail ? tail_rem : 0);
    const auto cout_flags = cout.flags();
    std::vector<std::unique_ptr<bagel::SMITH::CASPT2::SolverWorkspace>> team_ws(static_cast<size_t>(T_full));

    if (n_full > 0) {
      ::bagel::thread_budget::ParallelExceptionSlot exc;
      ::bagel::thread_budget::ScopedNestedBudget nested(T_full, batch_sched.inner_threads);
#ifdef _OPENMP
      #pragma omp parallel num_threads(T_full) proc_bind(spread)
#endif
      {
        ::bagel::thread_budget::ScopedWorkerBudget wb(batch_sched.inner_threads);
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        std::unique_ptr<CASPT2> worker;
        exc.run([&]() {
          worker.reset(new CASPT2(*this, StateWorkerTag{}));
          team_ws[static_cast<size_t>(tid)].reset(new bagel::SMITH::CASPT2::SolverWorkspace(chunk_max_sub));
        });
#ifdef _OPENMP
        #pragma omp barrier
        #pragma omp for schedule(dynamic, 1)
#endif
        for (int idx = 0; idx < n_full; ++idx) {
          if (exc.has_exception() || !worker || !team_ws[static_cast<size_t>(tid)]) continue;
          const int l = run_states[static_cast<size_t>(idx)];
          exc.run([&]() {
            std::ostringstream oss;
            oss.flags(cout_flags);
            solve_state_batch(*worker, *team_ws[static_cast<size_t>(tid)], l, oss);
            state_logs[l] = oss.str();
          });
        }
      }
      exc.rethrow_if_any();
    }

    if (use_boosted_tail) {
      // Free idle workspaces for non-tail threads while keeping [0..tail_rem-1] HOT for tail wave!
      for (int t = tail_rem; t < T_full; ++t)
        team_ws[static_cast<size_t>(t)].reset();
      if (tail_rem == 1) {
        if (!team_ws[0])
          team_ws[0].reset(new bagel::SMITH::CASPT2::SolverWorkspace(chunk_max_sub));
        ::bagel::thread_budget::ScopedWorkerBudget wb(tail_inner);
        const int l = run_states[static_cast<size_t>(n_full)];
        std::ostringstream oss;
        oss.flags(cout_flags);
        solve_state_batch(*this, *team_ws[0], l, oss);
        state_logs[l] = oss.str();
      } else {
        ::bagel::thread_budget::ParallelExceptionSlot exc;
        ::bagel::thread_budget::ScopedNestedBudget nested(tail_rem, tail_inner);
#ifdef _OPENMP
        #pragma omp parallel num_threads(tail_rem) proc_bind(spread)
#endif
        {
          ::bagel::thread_budget::ScopedWorkerBudget wb(tail_inner);
#ifdef _OPENMP
          const int tid = omp_get_thread_num();
#else
          const int tid = 0;
#endif
          std::unique_ptr<CASPT2> worker;
          exc.run([&]() {
            worker.reset(new CASPT2(*this, StateWorkerTag{}));
            if (!team_ws[static_cast<size_t>(tid)])
              team_ws[static_cast<size_t>(tid)].reset(new bagel::SMITH::CASPT2::SolverWorkspace(chunk_max_sub));
          });
#ifdef _OPENMP
          #pragma omp barrier
          #pragma omp for schedule(dynamic, 1)
#endif
          for (int idx = n_full; idx < n_run; ++idx) {
            if (exc.has_exception() || !worker || !team_ws[static_cast<size_t>(tid)]) continue;
            const int l = run_states[static_cast<size_t>(idx)];
            exc.run([&]() {
              std::ostringstream oss;
              oss.flags(cout_flags);
              solve_state_batch(*worker, *team_ws[static_cast<size_t>(tid)], l, oss);
              state_logs[l] = oss.str();
            });
          }
        }
        exc.rethrow_if_any();
      }
    }
    team_ws.clear();
    for (int l = 0; l < nstates_; ++l) {
      if (!state_logs[l].empty()) cout << state_logs[l];
    }
  } else if (n_run > 0) {
    bagel::SMITH::CASPT2::SolverWorkspace ws_ser(chunk_max_sub);
    for (int idx = 0; idx < n_run; ++idx)
      solve_state_batch(*this, ws_ser, run_states[static_cast<size_t>(idx)], cout);
  }

  bool all_states_ok = true;
  bool any_schur_used = false;
  BatchStateProfile tot;
  double max_state_wall = 0.0, sum_state_wall = 0.0, max_true_err = 0.0;
  for (int l = 0; l < nstates_; ++l) {
    if (!state_ok[l]) all_states_ok = false;
    if (l < static_cast<int>(cache->state_use_schur.size()) && cache->state_use_schur[l])
      any_schur_used = true;
    tot.setup_s += state_profs[l].setup_s;
    tot.src_s += state_profs[l].src_s;
    tot.op_s += state_profs[l].op_s;
    tot.compact_s += state_profs[l].compact_s;
    tot.gram_s += state_profs[l].gram_s;
    tot.comb_s += state_profs[l].comb_s;
    tot.op_calls += state_profs[l].op_calls;
    tot.rhs_cols += state_profs[l].rhs_cols;
    tot.compactions += state_profs[l].compactions;
    tot.restarts += state_profs[l].restarts;
    tot.spectators += state_profs[l].spectators;
    tot.zero_iters += state_profs[l].zero_iters;
    sum_state_wall += state_profs[l].wall_s;
    if (state_profs[l].wall_s > max_state_wall) max_state_wall = state_profs[l].wall_s;
    if (state_profs[l].max_true_err > max_true_err) max_true_err = state_profs[l].max_true_err;
  }
  if (!all_states_ok) {
    mark_chunk_failed();
    if (check_batch) {
      std::ostringstream oss;
      oss << "LAMBDA_BATCH_CHECK failed: chunk " << (chunk_idx + 1) << "/" << n_chunks
          << " did not converge/pass per-state gate on all states";
      throw std::runtime_error(oss.str());
    }
    cout << "    * CASPT2 lambda_batch fell back to sequential solver (unmet per-state gate/convergence)" << endl;
    return false;
  }

  // Transactional publication into shared LambdaBatchCache; release cached contexts once last chunk finishes.
  if (xms_memory::enabled()) {
    size_t elements = 0;
    for (const auto& solution : l_orths)
      for (int l = 0; l < nstates_; ++l)
        elements += local_amplitude_elements(solution->data(l));
    xms_memory::event("lambda", source ? "source_directions" : "orthogonal_chunk", "handoff", {elements});
    if (canonical) {
      size_t retained = 0;
      for (const auto& direction : cache->directions)
        if (direction)
          for (int l=0; l<nstates_; ++l)
            retained += local_amplitude_elements(direction->data(l));
      std::fprintf(stderr,"XMS_MEMORY {\"kind\":\"lambda_batch\",\"source\":%s,\"width\":%zu,"
                   "\"live_solution_bytes\":%zu,\"schur\":%s,\"operator_rhs\":%zu,"
                   "\"states\":%d,\"bytes\":%zu,\"max_true_residual\":%.17g,\"waves\":%d,\"seconds\":%.9f}\n",
                   source ? "true" : "false",K_c,sizeof(double)*(retained+elements),
                   any_schur_used ? "true" : "false",tot.rhs_cols,nstates_,sizeof(double)*elements,max_true_err,
                   (nstates_+batch_sched.outer_teams-1)/batch_sched.outer_teams,steady_now_sec()-t_chunk0);
    }
  }
  {
    std::lock_guard<std::mutex> lk(cache->mtx);
    for (size_t k = 0; k < K_c; ++k) {
      if (source) {
        const int m = chunk_targets[k].first;
        cache->directions.at(m) = std::move(l_orths[k]);
        if (static_cast<int>(cache->source_true_err.size()) == nstates_) {
          for (int l = 0; l < nstates_; ++l) {
            if (k < state_chunk_src_errs[l].size())
              cache->source_true_err[m][l] = state_chunk_src_errs[l][k];
          }
        }
        continue;
      }
      LambdaBatchCache::Entry e;
      e.l_orthogonal = std::move(l_orths[k]);
      e.remaining_uses = chunk_counts[chunk_targets[k]];
      e.check_mode = check_batch;
      cache->entries[chunk_targets[k]] = std::move(e);
    }
    cache->chunks[chunk_idx].solved = true;
    bool any_pending = false;
    for (size_t ci = 0; ci < cache->chunks.size(); ++ci) {
      if (!cache->chunks[ci].solved && !cache->chunks[ci].failed) {
        any_pending = true;
        break;
      }
    }
    if (any_pending) {
      cache->state_wall_hint.resize(nstates_, 0.0);
      for (int l = 0; l < nstates_; ++l)
        cache->state_wall_hint[l] = state_profs[l].wall_s;
      if (cache->keep_a1_ctx) {
        for (int l = 0; l < nstates_; ++l) {
          if (state_new_ctxs[l]) cache->a1_ctxs[l] = std::move(state_new_ctxs[l]);
        }
      }
      if (cache->keep_schur_corr) {
        for (int l = 0; l < nstates_; ++l) {
          if (state_new_schur_corrs[l]) cache->schur_corr_bases[l] = std::move(state_new_schur_corrs[l]);
        }
      }
    } else {
      cache->directions.clear();
      cache->source_true_err.clear();
      cache->a1_ctxs.clear();
      cache->schur_corr_bases.clear();
      cache->state_wall_hint.clear();
    }
  }

  const auto saved_flags = cout.flags();
  const auto saved_prec = cout.precision();
  cout << "    * CASPT2 lambda_batch solved K=" << K_c << " targets (";
  if (n_chunks > 1)
    cout << "chunk " << (chunk_idx + 1) << "/" << n_chunks << ", total_K=" << cache->total_input_targets << ", ";
  cout << nstates_ << " states, mode=" << opt_cfg.lambda_batch
       << ", schur=" << (any_schur_used ? 1 : 0)
       << ", teams=" << batch_sched.outer_teams << "x" << batch_sched.inner_threads;
  if (use_boosted_tail)
    cout << "+tail:" << tail_rem << "x" << tail_inner;
  cout << ", max_sub=" << chunk_max_sub
       << ", op_calls=" << tot.op_calls
       << ", rhs_cols=" << tot.rhs_cols
       << ", compactions=" << tot.compactions
       << ", restarts=" << tot.restarts
       << ", spectators=" << tot.spectators
       << ", krylov_zero=" << tot.zero_iters;
  if (check_batch)
    cout << ", max_true_err=" << scientific << setprecision(2) << max_true_err << fixed;
  cout << ") in " << fixed << setprecision(3) << (steady_now_sec() - t_chunk0) << " s" << endl;
  cout.flags(saved_flags);
  cout.precision(saved_prec);

  if (iprof) {
    const double avg_state_wall = (n_run > 0) ? (sum_state_wall / static_cast<double>(n_run)) : 0.0;
    std::clog << std::fixed << std::setprecision(3)
              << "CASPT2_LAMBDA_BATCH_PROFILE chunk=" << (chunk_idx + 1) << "/" << n_chunks
              << " K=" << K_c << " teams=" << batch_sched.outer_teams << "x" << batch_sched.inner_threads;
    if (use_boosted_tail)
      std::clog << "+tail:" << tail_rem << "x" << tail_inner;
    std::clog << " setup=" << tot.setup_s << " src=" << tot.src_s << " op=" << tot.op_s
              << " compact=" << tot.compact_s << " gram=" << tot.gram_s << " comb=" << tot.comb_s
              << " max_state=" << max_state_wall << " avg_state=" << avg_state_wall
              << " op_calls=" << tot.op_calls << " rhs_cols=" << tot.rhs_cols
              << " compactions=" << tot.compactions << " restarts=" << tot.restarts << std::endl;
  }
  return true;
}


void CASPT2::CASPT2::solve_gradient(const int targetJ, const int targetI, shared_ptr<const NacmType> nacmtype, const bool nocider) {
  Timer timer;
  // First solve lambda equation if this is MS-CASPT2
  assert (!((targetJ != targetI) && (nstates_ == 1)));

  const bool iprof = caspt2_iter_profile_enabled();
  const bool zero_aibj = ::bagel::SMITH::CASPT2::is_aibj_stream_v2(v2_.get());
  const bool mem_opt = solver_mem_opt_enabled() && info_->sssr() && mpi__->size() == 1;
  ::bagel::namd::ScopedTargetKey namd_lam_tgt(targetJ == targetI ? "force" : "nacme", targetJ, targetI);
  if ((info_->do_ms() && nstates_ > 1) || info_->shift() != 0.0) {
    std::shared_ptr<Orthogonal_Basis> cached_batch_l_orth;
    bool cached_batch_check = false;
    if (lambda_batch_cache_ && info_->orthogonal_basis() && info_->sssr() && mpi__->size() == 1) {
      const std::pair<int, int> key(std::min(targetJ, targetI), std::max(targetJ, targetI));
      size_t trigger_chunk = std::numeric_limits<size_t>::max();
      {
        std::lock_guard<std::mutex> lk(lambda_batch_cache_->mtx);
        if (lambda_batch_cache_->entries.find(key) == lambda_batch_cache_->entries.end()) {
          for (size_t ci = 0; ci < lambda_batch_cache_->chunks.size(); ++ci) {
            const auto& ch = lambda_batch_cache_->chunks[ci];
            if (!ch.solved && !ch.failed && ch.target_counts.find(key) != ch.target_counts.end()) {
              trigger_chunk = ci;
              break;
            }
          }
        }
      }
      if (trigger_chunk != std::numeric_limits<size_t>::max()) {
        (void)solve_lambda_batch_chunk(trigger_chunk);
      }
      {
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
    }
    const bool used_batch_cache = static_cast<bool>(cached_batch_l_orth) && !cached_batch_check;
    if (used_batch_cache) {
      l_orthogonal_ = std::move(cached_batch_l_orth);
      transform_lambda_orth_to_redundant(targetJ, targetI, /*reuse_lall=*/false);
      if (mem_opt) sall_.clear();
      cout << "    * CASPT2 lambda_batch cache hit for target=(" << targetJ << "," << targetI << ")" << endl;
    } else {
    const double tl0 = iprof ? steady_now_sec() : 0.0;
    // Lambda equation solver
    const bool defer_lall = zero_aibj || (mem_opt && info_->orthogonal_basis());
    for (int i = 0; i != nstates_; ++i)
      lall_.push_back(defer_lall ? make_shared<MultiTensor>(nstates_) : t2all_[i]->clone());
    if (!info_->orthogonal_basis())
      print_iteration();

    ScopedPendingLambdaDiag pending_lambda_guard;
    // source stores the result of summation over M'
    const bool ss_zero_aibj_lambda = zero_aibj && nstates_ == 1 && info_->sssr() &&
        info_->orthogonal_basis() && info_->shift_imag() && info_->shift() != 0.0;
    if (t_orthogonal_ && (mixed_lambda_source(*info_, nstates_) || ss_zero_aibj_lambda)) {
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
          use_projected_diag && (zero_aibj || mem_opt) && info_->orthogonal_basis() && info_->sssr() &&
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
            obj.s && obj.h1_ && obj.v2_ && obj.s->storage_window().is_local_storage() &&
            obj.h1_->storage_window().is_local_storage() && obj.v2_->storage_window().is_local_storage()) {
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
        int max_diff_state = -1, max_diff_sec = -1;
        size_t max_diff_idx = 0;
        for (int l = 0; l < nstates_; ++l) {
          auto mb = cached_batch_l_orth->data(l);
          auto ms = l_orthogonal_->data(l);
          if (!mb || !ms)
            throw std::runtime_error("LAMBDA_BATCH_CHECK failed: null state data");
          double ref_l = 0.0;
          int sec_l = -1;
          size_t idx_l = 0;
          const double d_l = mt_max_abs_diff(*mb, *ms, ref_l, static_cast<int>(Excitations::total), &sec_l, &idx_l);
          if (!std::isfinite(d_l) || d_l > max_abs_diff) {
            max_abs_diff = d_l;
            max_diff_state = l;
            max_diff_sec = sec_l;
            max_diff_idx = idx_l;
          }
          if (ref_l > max_ref_abs) max_ref_abs = ref_l;
        }
        const double check_tol = 1.0e-10;
        const auto saved_flags = cout.flags();
        const auto saved_prec = cout.precision();
        cout << "LAMBDA_BATCH_CHECK target=(" << targetJ << "," << targetI
             << ") max_abs_diff=" << scientific << setprecision(3) << max_abs_diff
             << " max_ref=" << max_ref_abs << " tol=" << check_tol
             << " loc=(st=" << max_diff_state << ",sec=" << max_diff_sec << ",idx=" << max_diff_idx << ")"
             << (std::isfinite(max_abs_diff) && max_abs_diff < check_tol ? " PASS" : " FAIL")
             << endl;
        cout.flags(saved_flags);
        cout.precision(saved_prec);
        if (!std::isfinite(max_abs_diff) || max_abs_diff >= check_tol) {
          std::ostringstream oss;
          oss << "LAMBDA_BATCH_CHECK failed for target=(" << targetJ << "," << targetI
              << "): max_abs_diff=" << max_abs_diff << " >= tol=" << check_tol
              << " at (st=" << max_diff_state << ",sec=" << max_diff_sec << ",idx=" << max_diff_idx << ")";
          throw std::runtime_error(oss.str());
        }
        l_orthogonal_ = std::move(cached_batch_l_orth);
        transform_lambda_orth_to_redundant(targetJ, targetI, /*reuse_lall=*/true);
      }
    } else {
      lall_ = solve_linear(sall_, lall_);
    }
    }

    if (auto* namd_ctx = ::bagel::namd::active_context()) {
      ::bagel::namd::record_pt2_lambda_from_smith(*namd_ctx, targetJ, targetI, lall_, closed_, active_, virt_);
    }

    trace_amplitudes("lambda", "L", lall_, l_orthogonal_);
    timer.tick_print("CASPT2 lambda equation");
  }

  std::vector<double> tl_norm_aibj;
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
    if (zero_aibj) {
      tl_norm_aibj = ms.tl_norm_aibj();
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
        ((ortho_norm_mode != "off") || zero_aibj) && info_->sssr() && info_->orthogonal_basis()
        && t_orthogonal_ && l_orthogonal_ && mpi__->size() == 1;
    if (!can_ortho_norm || (ortho_norm_mode == "check" && !zero_aibj))
      n = init_residual();
    for (int istate = 0; istate != nstates_; ++istate) {
      double tmp = 0.0;
      double tmp2 = 0.0;
      if (can_ortho_norm) {
        tmp = t_orthogonal_->metric_dot(*l_orthogonal_, istate, 2);
        if (zero_aibj && istate < static_cast<int>(tl_norm_aibj.size()))
          tmp += tl_norm_aibj[istate];
        tmp2 = (static_cast<int>(t1_self_norm_.size()) == nstates_)
            ? t1_self_norm_[istate]
            : (t_orthogonal_->metric_dot(*t_orthogonal_, istate, 2) +
               ((zero_aibj && istate < static_cast<int>(aibj_pass2_norm_.size())) ? aibj_pass2_norm_[istate] : 0.0));
        if (ortho_norm_mode == "check" && !zero_aibj) {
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
  const bool reuse_half = smith_opt::gradient_options().fock_factor_reuse;
  unique_ptr<xms_memory::Workspace> active_charge;
  shared_ptr<const DFHalfDist> active_half;
  size_t factor_calls = 0, factor_builds = 0;
  auto focksub = [&](shared_ptr<const Matrix> moden, const MatView coeff, const bool add) {
    shared_ptr<const Matrix> jop = ref->geom()->df()->compute_Jop(make_shared<Matrix>(coeff * *moden ^ coeff));
    auto out = make_shared<Matrix>(acoeff % (add ? (*ref->hcore() + *jop) : *jop) * acoeff);
    const auto df = ref->geom()->df();
    const auto bytes = xms_memory::sizing::fp64({size_t(df->naux()),size_t(df->nbasis0()),size_t(nact)});
    ++factor_calls;
    shared_ptr<const DFHalfDist> half_use;
    size_t reported_builds = 0;
    bool used_shared = false;
    if (reuse_half && fock_factor_cache_) {
      std::lock_guard<std::mutex> lk(fock_factor_cache_->mtx);
      if (fock_factor_cache_->batch_active) {
        used_shared = true;
        const bool match = fock_factor_cache_->active_half &&
                           fock_factor_cache_->df_key == df.get() &&
                           fock_factor_cache_->coeff_key == coeff_->data() &&
                           fock_factor_cache_->act_off == (nclosed + ncore) &&
                           fock_factor_cache_->nact == nact &&
                           fock_factor_cache_->bytes == size_t(bytes);
        if (!match) {
          fock_factor_cache_->active_half.reset();
          fock_factor_cache_->active_charge.reset();
          fock_factor_cache_->active_charge.reset(new xms_memory::Workspace(bytes));
          fock_factor_cache_->active_half = df->compute_half_transform(acoeff)->apply_J();
          fock_factor_cache_->active_charge->materialized();
          fock_factor_cache_->df_key = df.get();
          fock_factor_cache_->coeff_key = coeff_->data();
          fock_factor_cache_->act_off = nclosed + ncore;
          fock_factor_cache_->nact = nact;
          fock_factor_cache_->bytes = size_t(bytes);
          ++fock_factor_cache_->builds;
        }
        half_use = fock_factor_cache_->active_half;
        reported_builds = fock_factor_cache_->builds;
      }
    }
    if (!used_shared) {
      if (!active_half) {
        active_charge.reset(new xms_memory::Workspace(bytes));
        active_half = df->compute_half_transform(acoeff)->apply_J();
        active_charge->materialized();
        ++factor_builds;
      }
      half_use = active_half;
      reported_builds = factor_builds;
    }
    shared_ptr<const DFFullDist> full = half_use->compute_second_transform(coeff)->swap();
    if (xms_memory::enabled())
      std::fprintf(stderr,"XMS_MEMORY {\"kind\":\"fock_factor\",\"bytes\":%zu,\"calls\":%zu,\"builds\":%zu}\n",
                   size_t(bytes),factor_calls,reported_builds);
    if (!reuse_half) {
      active_half.reset();
      active_charge.reset();
    }
    auto full2 = full->transform_occ1(moden);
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
