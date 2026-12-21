//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: MSCASPT2.cc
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
#ifdef COMPILE_SMITH


#include <src/smith/caspt2/MSCASPT2.h>
#include <src/smith/caspt2/aibj_stream.h>
#include <src/smith/caspt2/fast_density_deci.h>
#include <src/smith/caspt2/orthogonal_residual.h>
#include <src/smith/smith_opt_config.h>
#include <src/smith/caspt2/direct_rdm4.h>
#include <src/ci/fci/rdm4_vjp.h>
#include <src/ci/fci/native_csf/native_context.h>
#include <src/ci/fci/native_csf/csf_ci_kernel.h>
#include <src/smith/caspt2/dshift_contract.h>
#include <src/util/f77.h>
#include <src/util/math/algo.h>
#include <src/util/parallel/thread_budget.h>
#include <src/util/parallel/xms_memory_budget.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace std;
using namespace bagel;
using namespace bagel::SMITH;

namespace bagel {
namespace SMITH {
namespace MSCASPT2 {
namespace detail {

namespace {
std::mutex& factored_deci_mutex() {
  static std::mutex mu;
  return mu;
}
std::unordered_map<const MSCASPT2*, std::shared_ptr<FactoredSSSRDeci>>& factored_deci_map() {
  static std::unordered_map<const MSCASPT2*, std::shared_ptr<FactoredSSSRDeci>> m;
  return m;
}
} // namespace

void set_factored_sssr_deci(const MSCASPT2* self, std::shared_ptr<FactoredSSSRDeci> ptr) {
  std::lock_guard<std::mutex> lk(factored_deci_mutex());
  factored_deci_map()[self] = std::move(ptr);
}

std::shared_ptr<FactoredSSSRDeci> get_factored_sssr_deci(const MSCASPT2* self) {
  std::lock_guard<std::mutex> lk(factored_deci_mutex());
  auto it = factored_deci_map().find(self);
  return (it != factored_deci_map().end()) ? it->second : nullptr;
}

void clear_factored_sssr_deci(const MSCASPT2* self) {
  std::lock_guard<std::mutex> lk(factored_deci_mutex());
  factored_deci_map().erase(self);
}

} // namespace detail
} // namespace MSCASPT2
} // namespace SMITH
} // namespace bagel

namespace {
using Tensor = bagel::SMITH::MSCASPT2::Tensor;
using MultiTensor = bagel::SMITH::MSCASPT2::MultiTensor;
using FlatDeci3 = bagel::SMITH::MSCASPT2::detail::FlatDeci3;
using DeciTCachePayload = bagel::SMITH::MSCASPT2::detail::DeciTCachePayload;
using DeciTCache = bagel::SMITH::MSCASPT2::detail::DeciTCache;
using FactoredSSSRDeci = bagel::SMITH::MSCASPT2::detail::FactoredSSSRDeci;

struct FlatDeciQ {
  bool valid = false;
  double d0 = 0.0;
  std::vector<double> d1, d2, d3, d4;
};

struct DeciTTCachePayload {
  std::vector<FlatDeciQ> entries;
};

// Cross-target cache for state-diagonal Q(T_m, T_m) = make_deciq(T_m, T_m).
// Uses weak_ptr keys only so it never extends Smith / t2all_ lifetimes.
struct DeciTTCache {
  std::mutex mu;
  std::weak_ptr<const CIWfn> ciwfn_key;
  bool had_ciwfn = false;
  std::weak_ptr<const Tensor> f1_key;
  std::vector<std::weak_ptr<const Tensor>> t2_keys;
  size_t cached_nact = 0;
  std::shared_ptr<DeciTTCachePayload> payload;

  static DeciTTCache& instance() {
    static DeciTTCache inst;
    return inst;
  }

  void clear_locked() {
    ciwfn_key.reset();
    had_ciwfn = false;
    f1_key.reset();
    t2_keys.clear();
    cached_nact = 0;
    payload.reset();
  }

  bool matches_locked(
      const std::shared_ptr<const SMITH_Info<double>>& info,
      const std::shared_ptr<const Tensor>& f1,
      const std::vector<std::shared_ptr<MultiTensor>>& t2all,
      const int nstates,
      const size_t nact) {
    if (!payload) return false;
    auto ciwfn_sp = ciwfn_key.lock();
    auto f1_sp = f1_key.lock();
    if (!f1_sp || (had_ciwfn && !ciwfn_sp)) {
      clear_locked();
      return false;
    }
    const std::shared_ptr<const CIWfn> cur_ciwfn = (info && nact > 0) ? info->ciwfn() : std::shared_ptr<const CIWfn>();
    if (ciwfn_sp != cur_ciwfn || f1_sp != f1 || cached_nact != nact ||
        t2_keys.size() != static_cast<size_t>(nstates))
      return false;
    for (int k = 0; k < nstates; ++k) {
      auto tk = t2_keys[k].lock();
      if (!tk || tk != t2all[k]->at(k)) {
        if (!tk) clear_locked();
        return false;
      }
    }
    return true;
  }

  std::shared_ptr<const DeciTTCachePayload> lookup(
      const std::shared_ptr<const SMITH_Info<double>>& info,
      const std::shared_ptr<const Tensor>& f1,
      const std::vector<std::shared_ptr<MultiTensor>>& t2all,
      const int nstates,
      const size_t nact) {
    std::lock_guard<std::mutex> lk(mu);
    if (!matches_locked(info, f1, t2all, nstates, nact)) return nullptr;
    return payload;
  }

  void merge_store(
      const std::shared_ptr<const SMITH_Info<double>>& info,
      const std::shared_ptr<const Tensor>& f1,
      const std::vector<std::shared_ptr<MultiTensor>>& t2all,
      const int nstates,
      const size_t nact,
      const std::vector<FlatDeciQ>& newly_built) {
    std::lock_guard<std::mutex> lk(mu);
    auto next = std::make_shared<DeciTTCachePayload>();
    if (matches_locked(info, f1, t2all, nstates, nact) &&
        payload->entries.size() == static_cast<size_t>(nstates)) {
      next->entries = payload->entries;
    } else {
      next->entries.resize(static_cast<size_t>(nstates));
    }
    for (int k = 0; k < nstates && static_cast<size_t>(k) < newly_built.size(); ++k) {
      if (newly_built[static_cast<size_t>(k)].valid)
        next->entries[static_cast<size_t>(k)] = newly_built[static_cast<size_t>(k)];
    }
    const std::shared_ptr<const CIWfn> cur_ciwfn = (info && nact > 0) ? info->ciwfn() : std::shared_ptr<const CIWfn>();
    ciwfn_key = cur_ciwfn;
    had_ciwfn = static_cast<bool>(cur_ciwfn);
    f1_key = f1;
    t2_keys.resize(static_cast<size_t>(nstates));
    for (int k = 0; k < nstates; ++k)
      t2_keys[k] = t2all[k]->at(k);
    cached_nact = nact;
    payload = std::move(next);
  }
};

struct ScopedFactoredDeci {
  const bagel::SMITH::MSCASPT2::MSCASPT2* owner = nullptr;
  ScopedFactoredDeci() = default;
  void attach(const bagel::SMITH::MSCASPT2::MSCASPT2* self, std::shared_ptr<FactoredSSSRDeci> ptr) {
    if (owner) bagel::SMITH::MSCASPT2::detail::clear_factored_sssr_deci(owner);
    owner = self;
    if (owner && ptr) bagel::SMITH::MSCASPT2::detail::set_factored_sssr_deci(owner, std::move(ptr));
  }
  ~ScopedFactoredDeci() {
    if (owner) bagel::SMITH::MSCASPT2::detail::clear_factored_sssr_deci(owner);
  }
};

bool mscaspt2_batch_queues_enabled() {
  return ::bagel::smith_opt::active_config().batch_queues;
}

// Parallel local linear combination: out = a + scale_b * b using worker_threads().
std::shared_ptr<Tensor> make_linear_comb_local(
    const std::shared_ptr<Tensor>& a, const double scale_b, const std::shared_ptr<Tensor>& b) {
  if (scale_b == 0.0) return a;
  if (a->storage_window().is_local_storage() && b->storage_window().is_local_storage()) {
    auto out = a->clone();
    if (out->storage_window().is_local_storage()) {
      const int nth = ::bagel::thread_budget::worker_threads();
      RMAWindow<double>::visit_local(
          {&a->storage_window(), &b->storage_window()}, {&out->storage_window()},
          [scale_b, nth](size_t n, const std::vector<const double*>& in, const std::vector<double*>& outp) {
            const double* const ap = in[0];
            const double* const bp = in[1];
            double* const op = outp[0];
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && n >= 16384)
#endif
            for (size_t i = 0; i < n; ++i)
              op[i] = ap[i] + scale_b * bp[i];
          });
      return out;
    }
  }
  auto out = a->copy();
  out->ax_plus_y(scale_b, b);
  return out;
}

void ax_plus_y_local(Tensor& dst, const double scale, const Tensor& src) {
  if (scale == 0.0) return;
  if (dst.storage_window().is_local_storage() && src.storage_window().is_local_storage()) {
    const int nth = ::bagel::thread_budget::worker_threads();
    RMAWindow<double>::visit_local(
        {&src.storage_window()}, {&dst.storage_window()},
        [scale, nth](size_t n, const std::vector<const double*>& in, const std::vector<double*>& outp) {
          const double* const sp = in[0];
          double* const dp = outp[0];
#ifdef _OPENMP
          #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && n >= 16384)
#endif
          for (size_t i = 0; i < n; ++i)
            dp[i] += scale * sp[i];
        });
    return;
  }
  dst.ax_plus_y(scale, src);
}

void scale_local(Tensor& dst, const double scale) {
  if (scale == 1.0) return;
  if (dst.storage_window().is_local_storage()) {
    const int nth = ::bagel::thread_budget::worker_threads();
    RMAWindow<double>::visit_local(
        {&dst.storage_window()}, {&dst.storage_window()},
        [scale, nth](size_t n, const std::vector<const double*>&, const std::vector<double*>& outp) {
          double* const dp = outp[0];
#ifdef _OPENMP
          #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && n >= 16384)
#endif
          for (size_t i = 0; i < n; ++i)
            dp[i] *= scale;
        });
    return;
  }
  dst.scale(scale);
}

void fuse_linear_comb_local(Tensor& dst, const std::vector<std::pair<double, const Tensor*>>& terms) {
  if (terms.empty()) return;
  bool all_loc = dst.storage_window().is_local_storage();
  for (const auto& kv : terms)
    if (!kv.second || !kv.second->storage_window().is_local_storage()) {
      all_loc = false;
      break;
    }
  if (!all_loc) {
    for (const auto& kv : terms)
      dst.ax_plus_y(kv.first, *kv.second);
    return;
  }
  std::vector<const RMAWindow<double>*> wins;
  wins.reserve(terms.size());
  std::vector<double> ws;
  ws.reserve(terms.size());
  for (const auto& kv : terms) {
    wins.push_back(&kv.second->storage_window());
    ws.push_back(kv.first);
  }
  const int nth = ::bagel::thread_budget::worker_threads();
  RMAWindow<double>::visit_local(
      wins, {&dst.storage_window()},
      [&ws, nth](size_t n, const std::vector<const double*>& in, const std::vector<double*>& outp) {
        double* const dp = outp[0];
        const size_t nt = in.size();
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && n >= 16384)
#endif
        for (size_t i = 0; i < n; ++i) {
          double acc = 0.0;
          for (size_t t = 0; t < nt; ++t)
            acc += ws[t] * in[t][i];
          dp[i] = acc;
        }
      });
}

// Flat RDM-ordered unpacking from local SMITH Tensor (handles both single-block and multi-block active ranges).
double unpack_rank0_local(const Tensor& src) {
  return (src.storage_window().localsize() > 0) ? src.storage_window().local_data()[0] : 0.0;
}

void unpack_rank2_local(const Tensor& src, const size_t nact, std::vector<double>& dst) {
  const size_t n2 = nact * nact;
  dst.resize(n2);
  if (n2 == 0) return;
  const std::vector<IndexRange> o = src.indexrange();
  const double* const base = src.storage_window().local_data();
  if (o[0].nblock() == 1 && o[1].nblock() == 1 &&
      o[0].front().size() == nact && o[1].front().size() == nact &&
      src.storage_window().localsize() == n2) {
    std::copy_n(base, n2, dst.data());
    return;
  }
  std::fill(dst.begin(), dst.end(), 0.0);
  const int off0 = o[0].front().offset(), off1 = o[1].front().offset();
  for (auto& i1 : o[1].range())
    for (auto& i0 : o[0].range()) {
      const double* const blk = base + std::get<1>(src.storage_window().locate(generate_hash_key(i0, i1)));
      for (size_t io1 = 0; io1 < i1.size(); ++io1)
        std::copy_n(blk + i0.size() * io1, i0.size(),
                    dst.data() + (i0.offset() - off0) + nact * (io1 + i1.offset() - off1));
    }
}

void unpack_rank4_local(const Tensor& src, const size_t nact, std::vector<double>& dst) {
  const size_t n2 = nact * nact, n4 = n2 * n2;
  dst.resize(n4);
  if (n4 == 0) return;
  const std::vector<IndexRange> o = src.indexrange();
  const double* const base = src.storage_window().local_data();
  if (o[0].nblock() == 1 && o[1].nblock() == 1 && o[2].nblock() == 1 && o[3].nblock() == 1 &&
      o[0].front().size() == nact && o[1].front().size() == nact &&
      o[2].front().size() == nact && o[3].front().size() == nact &&
      src.storage_window().localsize() == n4) {
    std::copy_n(base, n4, dst.data());
    return;
  }
  std::fill(dst.begin(), dst.end(), 0.0);
  const int off0 = o[0].front().offset(), off1 = o[1].front().offset();
  const int off2 = o[2].front().offset(), off3 = o[3].front().offset();
  for (auto& i3 : o[3].range())
    for (auto& i2 : o[2].range())
      for (auto& i1 : o[1].range())
        for (auto& i0 : o[0].range()) {
          const double* const blk = base + std::get<1>(src.storage_window().locate(generate_hash_key(i0, i1, i2, i3)));
          for (size_t io3 = 0; io3 < i3.size(); ++io3)
            for (size_t io2 = 0; io2 < i2.size(); ++io2)
              for (size_t io1 = 0; io1 < i1.size(); ++io1)
                std::copy_n(blk + i0.size() * (io1 + i1.size() * (io2 + i2.size() * io3)), i0.size(),
                            dst.data() + (i0.offset() - off0) + nact * ((io1 + i1.offset() - off1)
                            + nact * ((io2 + i2.offset() - off2) + nact * (io3 + i3.offset() - off3))));
        }
}

void unpack_rank6_local(const Tensor& src, const size_t nact, std::vector<double>& dst) {
  const size_t n2 = nact * nact, n6 = n2 * n2 * n2;
  dst.resize(n6);
  if (n6 == 0) return;
  const std::vector<IndexRange> o = src.indexrange();
  const double* const base = src.storage_window().local_data();
  if (o[0].nblock() == 1 && o[1].nblock() == 1 && o[2].nblock() == 1 &&
      o[3].nblock() == 1 && o[4].nblock() == 1 && o[5].nblock() == 1 &&
      o[0].front().size() == nact && o[1].front().size() == nact && o[2].front().size() == nact &&
      o[3].front().size() == nact && o[4].front().size() == nact && o[5].front().size() == nact &&
      src.storage_window().localsize() == n6) {
    const int nth = ::bagel::thread_budget::worker_threads();
    double* const dp = dst.data();
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && n6 >= 16384)
#endif
    for (size_t i = 0; i < n6; ++i)
      dp[i] = base[i];
    return;
  }
  std::fill(dst.begin(), dst.end(), 0.0);
  const int off0 = o[0].front().offset(), off1 = o[1].front().offset();
  const int off2 = o[2].front().offset(), off3 = o[3].front().offset();
  const int off4 = o[4].front().offset(), off5 = o[5].front().offset();
  for (auto& i5 : o[5].range())
    for (auto& i4 : o[4].range())
      for (auto& i3 : o[3].range())
        for (auto& i2 : o[2].range())
          for (auto& i1 : o[1].range())
            for (auto& i0 : o[0].range()) {
              const double* const blk = base + std::get<1>(src.storage_window().locate(generate_hash_key(i0, i1, i2, i3, i4, i5)));
              for (size_t io5 = 0; io5 < i5.size(); ++io5)
                for (size_t io4 = 0; io4 < i4.size(); ++io4)
                  for (size_t io3 = 0; io3 < i3.size(); ++io3)
                    for (size_t io2 = 0; io2 < i2.size(); ++io2)
                      for (size_t io1 = 0; io1 < i1.size(); ++io1)
                        std::copy_n(blk + i0.size() * (io1 + i1.size() * (io2 + i2.size() * (io3 + i3.size() * (io4 + i4.size() * io5)))),
                                    i0.size(),
                                    dst.data() + (i0.offset() - off0) + nact * ((io1 + i1.offset() - off1)
                                    + nact * ((io2 + i2.offset() - off2) + nact * ((io3 + i3.offset() - off3)
                                    + nact * ((io4 + i4.offset() - off4) + nact * (io5 + i5.offset() - off5))))));
            }
}

void pack_flat_to_tensor_local(const double d0, const std::vector<double>& d1, const std::vector<double>& d2,
                               const std::vector<double>& d3, const std::vector<double>& d4, const size_t nact,
                               Tensor& t0, Tensor& t1, Tensor& t2, Tensor& t3, Tensor& t4) {
  if (t0.storage_window().localsize() > 0) {
    RMAWindow<double>::visit_local(
        {&t0.storage_window()}, {&t0.storage_window()},
        [d0](size_t n, const std::vector<const double*>&, const std::vector<double*>& outp) {
          if (n > 0) outp[0][0] = d0;
        });
  }
  auto pack2 = [&](const std::vector<double>& src, Tensor& dst) {
    const size_t n2 = nact * nact;
    const std::vector<IndexRange> o = dst.indexrange();
    RMAWindow<double>::visit_local(
        {&dst.storage_window()}, {&dst.storage_window()},
        [&](size_t n, const std::vector<const double*>&, const std::vector<double*>& outp) {
          double* const base = outp[0];
          if (o[0].nblock() == 1 && o[1].nblock() == 1 &&
              o[0].front().size() == nact && o[1].front().size() == nact && n == n2) {
            std::copy_n(src.data(), n2, base);
            return;
          }
          const int off0 = o[0].front().offset(), off1 = o[1].front().offset();
          for (auto& i1 : o[1].range())
            for (auto& i0 : o[0].range()) {
              double* const blk = base + std::get<1>(dst.storage_window().locate(generate_hash_key(i0, i1)));
              for (size_t io1 = 0; io1 < i1.size(); ++io1)
                std::copy_n(src.data() + (i0.offset() - off0) + nact * (io1 + i1.offset() - off1),
                            i0.size(), blk + i0.size() * io1);
            }
        });
  };
  auto pack4 = [&](const std::vector<double>& src, Tensor& dst) {
    const size_t n4 = nact * nact * nact * nact;
    const std::vector<IndexRange> o = dst.indexrange();
    RMAWindow<double>::visit_local(
        {&dst.storage_window()}, {&dst.storage_window()},
        [&](size_t n, const std::vector<const double*>&, const std::vector<double*>& outp) {
          double* const base = outp[0];
          if (o[0].nblock() == 1 && o[1].nblock() == 1 && o[2].nblock() == 1 && o[3].nblock() == 1 &&
              o[0].front().size() == nact && o[1].front().size() == nact &&
              o[2].front().size() == nact && o[3].front().size() == nact && n == n4) {
            std::copy_n(src.data(), n4, base);
            return;
          }
          const int off0 = o[0].front().offset(), off1 = o[1].front().offset();
          const int off2 = o[2].front().offset(), off3 = o[3].front().offset();
          for (auto& i3 : o[3].range())
            for (auto& i2 : o[2].range())
              for (auto& i1 : o[1].range())
                for (auto& i0 : o[0].range()) {
                  double* const blk = base + std::get<1>(dst.storage_window().locate(generate_hash_key(i0, i1, i2, i3)));
                  for (size_t io3 = 0; io3 < i3.size(); ++io3)
                    for (size_t io2 = 0; io2 < i2.size(); ++io2)
                      for (size_t io1 = 0; io1 < i1.size(); ++io1)
                        std::copy_n(src.data() + (i0.offset() - off0) + nact * ((io1 + i1.offset() - off1)
                                    + nact * ((io2 + i2.offset() - off2) + nact * (io3 + i3.offset() - off3))),
                                    i0.size(), blk + i0.size() * (io1 + i1.size() * (io2 + i2.size() * io3)));
                }
        });
  };
  auto pack6 = [&](const std::vector<double>& src, Tensor& dst) {
    const size_t n2 = nact * nact, n6 = n2 * n2 * n2;
    const std::vector<IndexRange> o = dst.indexrange();
    const int nth = ::bagel::thread_budget::worker_threads();
    RMAWindow<double>::visit_local(
        {&dst.storage_window()}, {&dst.storage_window()},
        [&](size_t n, const std::vector<const double*>&, const std::vector<double*>& outp) {
          double* const base = outp[0];
          if (o[0].nblock() == 1 && o[1].nblock() == 1 && o[2].nblock() == 1 &&
              o[3].nblock() == 1 && o[4].nblock() == 1 && o[5].nblock() == 1 &&
              o[0].front().size() == nact && o[1].front().size() == nact && o[2].front().size() == nact &&
              o[3].front().size() == nact && o[4].front().size() == nact && o[5].front().size() == nact && n == n6) {
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && n6 >= 16384)
#endif
            for (size_t i = 0; i < n6; ++i)
              base[i] = src[i];
            return;
          }
          const int off0 = o[0].front().offset(), off1 = o[1].front().offset();
          const int off2 = o[2].front().offset(), off3 = o[3].front().offset();
          const int off4 = o[4].front().offset(), off5 = o[5].front().offset();
          for (auto& i5 : o[5].range())
            for (auto& i4 : o[4].range())
              for (auto& i3 : o[3].range())
                for (auto& i2 : o[2].range())
                  for (auto& i1 : o[1].range())
                    for (auto& i0 : o[0].range()) {
                      double* const blk = base + std::get<1>(dst.storage_window().locate(generate_hash_key(i0, i1, i2, i3, i4, i5)));
                      for (size_t io5 = 0; io5 < i5.size(); ++io5)
                        for (size_t io4 = 0; io4 < i4.size(); ++io4)
                          for (size_t io3 = 0; io3 < i3.size(); ++io3)
                            for (size_t io2 = 0; io2 < i2.size(); ++io2)
                              for (size_t io1 = 0; io1 < i1.size(); ++io1)
                                std::copy_n(src.data() + (i0.offset() - off0) + nact * ((io1 + i1.offset() - off1)
                                            + nact * ((io2 + i2.offset() - off2) + nact * ((io3 + i3.offset() - off3)
                                            + nact * ((io4 + i4.offset() - off4) + nact * (io5 + i5.offset() - off5))))),
                                            i0.size(), blk + i0.size() * (io1 + i1.size() * (io2 + i2.size() * (io3 + i3.size() * (io4 + i4.size() * io5)))));
                    }
        });
  };
  pack2(d1, t1);
  pack4(d2, t2);
  pack6(d3, t3);
  pack6(d4, t4);
}

FlatDeci3 capture_flat_deci3_local(const Tensor& t0, const Tensor& t1, const Tensor& t2, const Tensor& t3, const size_t nact) {
  FlatDeci3 out;
  out.d0 = unpack_rank0_local(t0);
  unpack_rank2_local(t1, nact, out.d1);
  unpack_rank4_local(t2, nact, out.d2);
  unpack_rank6_local(t3, nact, out.d3);
  return out;
}

// In-place exact Hermitian-adjoint symmetrization X <- X + A(X) on flat RDM-ordered rank-0..3 arrays
// where A swaps every creation/annihilation index pair (p,q)->(q,p).
void symmetrize_rank6_pairs_inplace(std::vector<double>& v, const size_t p, const std::vector<size_t>& swap1) {
  const size_t p2 = p * p, p3 = p2 * p;
  if (v.size() != p3 || p3 == 0) return;
  double* const data = v.data();
  const int nth = ::bagel::thread_budget::worker_threads();
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && p3 >= 16384)
#endif
  for (size_t c = 0; c < p; ++c) {
    const size_t sc = swap1[c];
    if (sc < c) continue;
    if (sc > c) {
      for (size_t b = 0; b < p; ++b) {
        const size_t sb = swap1[b];
        double* const s1 = data + p * (b + p * c);
        double* const s2 = data + p * (sb + p * sc);
        for (size_t a = 0; a < p; ++a) {
          const size_t sa = swap1[a];
          const double sum = s1[a] + s2[sa];
          s1[a] = sum;
          s2[sa] = sum;
        }
      }
    } else {
      for (size_t b = 0; b < p; ++b) {
        const size_t sb = swap1[b];
        if (sb < b) continue;
        double* const s1 = data + p * (b + p * c);
        if (sb > b) {
          double* const s2 = data + p * (sb + p * c);
          for (size_t a = 0; a < p; ++a) {
            const size_t sa = swap1[a];
            const double sum = s1[a] + s2[sa];
            s1[a] = sum;
            s2[sa] = sum;
          }
        } else {
          for (size_t a = 0; a < p; ++a) {
            const size_t sa = swap1[a];
            if (sa < a) continue;
            if (sa == a) {
              s1[a] *= 2.0;
            } else {
              const double sum = s1[a] + s1[sa];
              s1[a] = sum;
              s1[sa] = sum;
            }
          }
        }
      }
    }
  }
}

void symmetrize_adjoint_flat_inplace(double& d0, std::vector<double>& d1, std::vector<double>& d2,
                                     std::vector<double>& d3, std::vector<double>& d4, const size_t nact) {
  d0 *= 2.0;
  if (nact == 0) return;
  const size_t p = nact * nact;
  std::vector<size_t> swap1(p);
  for (size_t q = 0; q < nact; ++q)
    for (size_t r = 0; r < nact; ++r)
      swap1[r + nact * q] = q + nact * r;
  for (size_t a = 0; a < p; ++a) {
    const size_t sa = swap1[a];
    if (sa < a) continue;
    if (sa == a) {
      d1[a] *= 2.0;
    } else {
      const double sum = d1[a] + d1[sa];
      d1[a] = sum;
      d1[sa] = sum;
    }
  }
  for (size_t b = 0; b < p; ++b) {
    const size_t sb = swap1[b];
    if (sb < b) continue;
    if (sb > b) {
      double* const s1 = d2.data() + p * b;
      double* const s2 = d2.data() + p * sb;
      for (size_t a = 0; a < p; ++a) {
        const size_t sa = swap1[a];
        const double sum = s1[a] + s2[sa];
        s1[a] = sum;
        s2[sa] = sum;
      }
    } else {
      double* const s1 = d2.data() + p * b;
      for (size_t a = 0; a < p; ++a) {
        const size_t sa = swap1[a];
        if (sa < a) continue;
        if (sa == a) {
          s1[a] *= 2.0;
        } else {
          const double sum = s1[a] + s1[sa];
          s1[a] = sum;
          s1[sa] = sum;
        }
      }
    }
  }
  symmetrize_rank6_pairs_inplace(d3, p, swap1);
  if (!d4.empty()) symmetrize_rank6_pairs_inplace(d4, p, swap1);
}

// dst += factor * (src + A(src)) for FlatDeci3 (d0..d3)
void add_sym_flat_d3(const double factor, const FlatDeci3& src, const size_t nact,
                     double& d0, std::vector<double>& d1, std::vector<double>& d2, std::vector<double>& d3) {
  if (factor == 0.0) return;
  d0 += 2.0 * factor * src.d0;
  if (nact == 0) return;
  const size_t p = nact * nact, p3 = p * p * p;
  std::vector<size_t> swap1(p);
  for (size_t q = 0; q < nact; ++q)
    for (size_t r = 0; r < nact; ++r)
      swap1[r + nact * q] = q + nact * r;
  for (size_t a = 0; a < p; ++a)
    d1[a] += factor * (src.d1[a] + src.d1[swap1[a]]);
  for (size_t b = 0; b < p; ++b) {
    const size_t sb = swap1[b];
    const double* const s1 = src.d2.data() + p * b;
    const double* const s2 = src.d2.data() + p * sb;
    double* const dst = d2.data() + p * b;
    for (size_t a = 0; a < p; ++a)
      dst[a] += factor * (s1[a] + s2[swap1[a]]);
  }
  const int nth = ::bagel::thread_budget::worker_threads();
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && p3 >= 16384)
#endif
  for (size_t c = 0; c < p; ++c) {
    const size_t sc = swap1[c];
    for (size_t b = 0; b < p; ++b) {
      const size_t sb = swap1[b];
      const double* const s1 = src.d3.data() + p * (b + p * c);
      const double* const s2 = src.d3.data() + p * (sb + p * sc);
      double* const dst = d3.data() + p * (b + p * c);
      for (size_t a = 0; a < p; ++a)
        dst[a] += factor * (s1[a] + s2[swap1[a]]);
    }
  }
}

void add_scaled_flat_vec(std::vector<double>& dst, const double factor, const std::vector<double>& src) {
  if (factor == 0.0 || src.empty()) return;
  const size_t n = dst.size();
  const int nth = ::bagel::thread_budget::worker_threads();
  double* const dp = dst.data();
  const double* const sp = src.data();
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && n >= 16384)
#endif
  for (size_t i = 0; i < n; ++i)
    dp[i] += factor * sp[i];
}

struct HostDeci {
  std::array<std::vector<double>, 5> data;
  size_t total_bytes() const {
    size_t n = 0;
    for (const auto& v : data) n += v.size();
    return n * sizeof(double);
  }
};

HostDeci capture_host_deci(const Tensor& t0, const Tensor& t1, const Tensor& t2,
                           const Tensor& t3, const Tensor& t4) {
  HostDeci out;
  const std::array<const Tensor*, 5> ts = {{&t0, &t1, &t2, &t3, &t4}};
  for (size_t r = 0; r < 5; ++r) {
    RMAWindow<double>::visit_local(
        {&ts[r]->storage_window()}, {},
        [&](size_t n, const std::vector<const double*>& in, const std::vector<double*>&) {
          out.data[r].resize(n);
          if (n) std::copy_n(in[0], n, out.data[r].data());
        });
  }
  return out;
}

void add_host_deci_to(const double factor, const HostDeci& src,
                      Tensor& d0, Tensor& d1, Tensor& d2, Tensor& d3, Tensor& d4) {
  if (factor == 0.0) return;
  const std::array<Tensor*, 5> ds = {{&d0, &d1, &d2, &d3, &d4}};
  for (size_t r = 0; r < 5; ++r) {
    RMAWindow<double>::visit_local(
        {&ds[r]->storage_window()}, {&ds[r]->storage_window()},
        [&](size_t n, const std::vector<const double*>&, const std::vector<double*>& outp) {
          if (src.data[r].size() != n)
            throw std::logic_error("DeciTCache size mismatch in add_host_deci_to");
          if (n) blas::ax_plus_y_n(factor, src.data[r].data(), n, outp[0]);
        });
  }
}

// Direct lock-free accumulation of the diagonal aibj (Task275 + Task276) Den1 block:
//   Den1(j_c3, j_a4, j_c1, j_a2) += sum_s (-4 * L_eff^(s)(j_c1, j_a4, j_c3, j_a2)
//                                        +  8 * L_eff^(s)(j_c1, j_a2, j_c3, j_a4))
// where L_eff^(s) = lall[s]->at(s) + alpha[s] * t2all[s]->at(s).
// Eliminates the 2.1 GiB/state I316 temporary on large basis sets while remaining bit-exact.
bool can_use_direct_den1_aibj(
    const Tensor& Den1,
    const std::vector<std::shared_ptr<MultiTensor>>& lall,
    const std::vector<std::shared_ptr<MultiTensor>>& t2all,
    const int nstates) {
  if (dynamic_cast<const ::bagel::SMITH::MSCASPT2::AibjStreamDen1Tensor*>(&Den1) != nullptr)
    return false;
  if (nstates <= 0 || mpi__->size() != 1 || !Den1.allocated() || !Den1.storage_window().is_local_storage())
    return false;
  if (static_cast<int>(lall.size()) < nstates || static_cast<int>(t2all.size()) < nstates)
    return false;
  const auto& ref_l = lall[0]->at(0);
  if (!ref_l || !ref_l->allocated() || !ref_l->storage_window().is_local_storage())
    return false;
  for (int s = 0; s < nstates; ++s) {
    const auto& ls = lall[s]->at(s);
    const auto& ts = t2all[s]->at(s);
    if (!ls || !ts || !ls->allocated() || !ts->allocated()) return false;
    if (!ls->storage_window().is_local_storage() || !ts->storage_window().is_local_storage()) return false;
    if (!ls->same_storage_layout(*ref_l) || !ts->same_storage_layout(*ref_l)) return false;
  }
  return true;
}

void accumulate_den1_aibj_direct(
    Tensor& Den1,
    const IndexRange& closed,
    const IndexRange& virt,
    const std::vector<std::shared_ptr<MultiTensor>>& lall,
    const std::vector<std::shared_ptr<MultiTensor>>& t2all,
    const std::vector<double>& alpha) {
  const size_t nstates = alpha.size();
  if (nstates == 0) return;

  struct AibjTile {
    size_t nc3, na4, nc1, na2;
    size_t den_off;
    size_t l_off1; // (c1, a4, c3, a2)
    size_t l_off2; // (c1, a2, c3, a4)
  };
  const Tensor& ref_l = *lall[0]->at(0);
  std::vector<AibjTile> tiles;
  tiles.reserve(virt.nblock() * closed.nblock() * virt.nblock() * closed.nblock());
  for (auto& a2 : virt) {
    for (auto& c1 : closed) {
      for (auto& a4 : virt) {
        for (auto& c3 : closed) {
          if (!Den1.is_local(c3, a4, c1, a2)) continue;
          const size_t den_off = std::get<1>(Den1.storage_window().locate(generate_hash_key(c3, a4, c1, a2)));
          const size_t l_off1  = std::get<1>(ref_l.storage_window().locate(generate_hash_key(c1, a4, c3, a2)));
          const size_t l_off2  = std::get<1>(ref_l.storage_window().locate(generate_hash_key(c1, a2, c3, a4)));
          tiles.push_back(AibjTile{c3.size(), a4.size(), c1.size(), a2.size(), den_off, l_off1, l_off2});
        }
      }
    }
  }
  if (tiles.empty()) return;

  std::vector<const double*> l_ptrs(nstates, nullptr);
  std::vector<const double*> t_ptrs(nstates, nullptr);
  for (size_t s = 0; s < nstates; ++s) {
    l_ptrs[s] = lall[s]->at(s)->storage_window().local_data();
    t_ptrs[s] = t2all[s]->at(s)->storage_window().local_data();
  }

  const int nth = ::bagel::thread_budget::worker_threads();
  const int nthreads = (nth > 1 && tiles.size() >= 4) ? nth : 1;

  RMAWindow<double>::visit_local(
      {&Den1.storage_window()}, {&Den1.storage_window()},
      [&](size_t, const std::vector<const double*>&, const std::vector<double*>& out_ptrs) {
        double* const den_base = out_ptrs[0];
#ifdef _OPENMP
        #pragma omp parallel num_threads(nthreads) proc_bind(close) if (nthreads > 1)
#endif
        {
          std::vector<double> tile_buf;
#ifdef _OPENMP
          #pragma omp for schedule(dynamic, 1)
#endif
          for (size_t tidx = 0; tidx < tiles.size(); ++tidx) {
            const auto& tk = tiles[tidx];
            const size_t nc3 = tk.nc3, na4 = tk.na4, nc1 = tk.nc1, na2 = tk.na2;
            const size_t s1_step = nc1 * na4;
            const size_t s2_step = nc1 * na2;
            const size_t c13 = nc3 * nc1;
            if (tile_buf.size() < c13) tile_buf.resize(c13);
            double* const dst = den_base + tk.den_off;
            for (size_t j2 = 0; j2 < na2; ++j2) {
              for (size_t j4 = 0; j4 < na4; ++j4) {
                std::fill_n(tile_buf.data(), c13, 0.0);
                const size_t off1_24 = nc1 * (j4 + na4 * nc3 * j2);
                const size_t off2_24 = nc1 * (j2 + na2 * nc3 * j4);
                for (size_t s = 0; s < nstates; ++s) {
                  const double a = alpha[s];
                  const double* const lp1_24 = l_ptrs[s] + tk.l_off1 + off1_24;
                  const double* const lp2_24 = l_ptrs[s] + tk.l_off2 + off2_24;
                  const double* const tp1_24 = (a != 0.0) ? (t_ptrs[s] + tk.l_off1 + off1_24) : nullptr;
                  const double* const tp2_24 = (a != 0.0) ? (t_ptrs[s] + tk.l_off2 + off2_24) : nullptr;
                  if (tp1_24) {
                    for (size_t j3 = 0; j3 < nc3; ++j3) {
                      const double* const r1 = lp1_24 + j3 * s1_step;
                      const double* const r2 = lp2_24 + j3 * s2_step;
                      const double* const t1 = tp1_24 + j3 * s1_step;
                      const double* const t2 = tp2_24 + j3 * s2_step;
                      double* const acc = tile_buf.data() + j3 * nc1;
#ifdef _OPENMP
                      #pragma omp simd
#endif
                      for (size_t j1 = 0; j1 < nc1; ++j1)
                        acc[j1] += -4.0 * (r1[j1] + a * t1[j1]) + 8.0 * (r2[j1] + a * t2[j1]);
                    }
                  } else {
                    for (size_t j3 = 0; j3 < nc3; ++j3) {
                      const double* const r1 = lp1_24 + j3 * s1_step;
                      const double* const r2 = lp2_24 + j3 * s2_step;
                      double* const acc = tile_buf.data() + j3 * nc1;
#ifdef _OPENMP
                      #pragma omp simd
#endif
                      for (size_t j1 = 0; j1 < nc1; ++j1)
                        acc[j1] += -4.0 * r1[j1] + 8.0 * r2[j1];
                    }
                  }
                }
                for (size_t j1 = 0; j1 < nc1; ++j1) {
                  double* const dst_row = dst + nc3 * (j4 + na4 * (j1 + nc1 * j2));
                  for (size_t j3 = 0; j3 < nc3; ++j3)
                    dst_row[j3] += tile_buf[j3 * nc1 + j1];
                }
              }
            }
          }
        }
      });
}

bool all_finite_array(const double* data, const size_t n) {
  for (size_t i = 0; i < n; ++i)
    if (!std::isfinite(data[i])) return false;
  return true;
}

template <class VecRdmPtr>
bool all_finite_vecrdm(const VecRdmPtr& vec) {
  if (!vec) return true;
  for (const auto& kv : *vec) {
    if (kv.second && !all_finite_array(kv.second->data(), kv.second->size()))
      return false;
  }
  return true;
}

std::shared_ptr<::bagel::SMITH::MSCASPT2::AibjStreamDen1Tensor> make_den1_stream_no_aibj(
    const Tensor& v2,
    const IndexRange& closed,
    const IndexRange& active,
    const IndexRange& virt) {
  std::unordered_set<size_t> sparse;
  auto add_key = [&sparse](const Index& i0, const Index& i1, const Index& i2, const Index& i3) {
    sparse.insert(generate_hash_key(i2, i3, i0, i1));
  };
  for (const auto& i2 : active)
    for (const auto& i0 : active)
      for (const auto& i3 : virt)
        for (const auto& i1 : virt)
          add_key(i0, i1, i2, i3);
  for (const auto& i0 : active)
    for (const auto& i3 : virt)
      for (const auto& i2 : closed)
        for (const auto& i1 : virt)
          add_key(i0, i1, i2, i3);
  for (const auto& i3 : active)
    for (const auto& i2 : closed)
      for (const auto& i1 : virt)
        for (const auto& i0 : closed)
          add_key(i0, i1, i2, i3);
  for (const auto& i3 : active)
    for (const auto& i1 : active)
      for (const auto& i2 : closed)
        for (const auto& i0 : closed)
          add_key(i0, i1, i2, i3);
  for (const auto& i3 : active)
    for (const auto& i2 : active)
      for (const auto& i1 : virt)
        for (const auto& i0 : closed) {
          add_key(i0, i1, i2, i3);
          add_key(i2, i1, i0, i3);
        }
  for (const auto& i3 : active)
    for (const auto& i2 : active)
      for (const auto& i0 : active)
        for (const auto& i1 : virt)
          add_key(i0, i1, i2, i3);
  for (const auto& i3 : active)
    for (const auto& i1 : active)
      for (const auto& i0 : active)
        for (const auto& i2 : closed)
          add_key(i0, i1, i2, i3);
  return std::make_shared<::bagel::SMITH::MSCASPT2::AibjStreamDen1Tensor>(v2.indexrange(), sparse);
}

// ============================================================================
// Wave 2 Zero-aibj Pass 3: Single RI-Streamed Fused Contraction across all N
// states for a gradient target (targetJ, targetI):
//   - tl_norm_aibj[s] = <T_D^(s) | D^2 | L_D^(s)>
//   - dshift_aibj diagonal (exact fast_dshift_aibj)
//   - den2_aibj (exact fast_density_deci Pass 2A + Pass 2B)
//   - deci_aibj (exact deci3(T)_caca, deci3(L)_caca, deci2_caca, + all 22 deciq caca tasks)
//   - fullks_aibj(Q, c, v) (exact 0.5-scaled Fused-Y contraction B_cv * Den1_aibj)
// Zero full aibj allocation (c^2 v^2 never materialized).
// ============================================================================
struct AibjPass3Result {
  bool active = false;
  std::vector<double> tl_norm_aibj;
  std::vector<double> dshift_diag;              // length nmo = C + A + V
  std::vector<double> den2_add;                 // nmo * nmo col-major
  std::vector<double> deci3_d0_T;               // length nstates
  std::vector<double> deci_delta_d0;            // length nstates (post Z+A(Z))
  std::vector<std::vector<double>> deci_delta_d1; // [nstates][A*A] (post Z+A(Z))
  std::shared_ptr<std::vector<double>> fullks_aibj;
};

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void pass3_recover_aibj_simd(
    const size_t C, const size_t n1, const size_t n3,
    const double* ec, const double* ev1, const double* ev3,
    const double e0loc, const double shift2, const double bd_lam_scale,
    const double* V01, const double* HT01, const double* HL01,
    double* to_inout, double* tr, double* lo_inout, double* lr) {
  // On entry: to_inout holds HT10^T and lo_inout holds HL10^T (already contiguous in (i0, j1, i2, j3)).
  for (size_t j3 = 0; j3 < n3; ++j3) {
    const double e3 = ev3[j3];
    for (size_t i2 = 0; i2 < C; ++i2) {
      const double e32 = e3 - ec[i2];
      for (size_t j1 = 0; j1 < n1; ++j1) {
        const double e321 = e32 + ev1[j1];
        const size_t col = C * (j1 + n1 * (i2 + C * j3));
        const double* vp = V01 + col;
        const double* ht0p = HT01 + col;
        const double* hl0p = HL01 + col;
        double* top = to_inout + col;
        double* trp = tr + col;
        double* lop = lo_inout + col;
        double* lrp = lr + col;
#ifdef _OPENMP
        #pragma omp simd
#endif
        for (size_t i0 = 0; i0 < C; ++i0) {
          const double D = e321 - ec[i0];
          const double inv_dd = 1.0 / (D * (D + e0loc) + shift2);
          const double uT = ht0p[i0] + top[i0];
          const double uL = hl0p[i0] + lop[i0];
          const double tov = -(0.5 * vp[i0] + uT) * inv_dd;
          const double lov = -(bd_lam_scale * tov + uL) * inv_dd;
          top[i0] = tov;
          trp[i0] = D * tov;
          lop[i0] = lov;
          lrp[i0] = D * lov;
        }
      }
    }
  }
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void pass3_accum_spin_and_scalars_simd(
    const size_t C, const size_t A,
    const size_t n1, const size_t o1, const size_t n3, const size_t o3,
    const double* ec, const double* ev3,
    const double ws, const double shift2, const double e0_s,
    const bool need_den2, const bool need_deci,
    const double* V01, const double* to, const double* tr,
    const double* lo, const double* lr,
    double* tr_T, double* lr_T, double* lo_T,
    double* Tsp, double* Lsp, double* W01_sum, double* ds_p,
    double& tl_loc, double& s208_loc,
    double& d3T_loc, double& d3L_loc, double& d2_loc, double& dqf_loc) {
  tl_loc = 0.0;
  s208_loc = 0.0;
  d3T_loc = 0.0;
  d3L_loc = 0.0;
  d2_loc = 0.0;
  dqf_loc = 0.0;
  const size_t S = C * n1;
  const bool do_deci = need_deci && (A > 0);
  const double two_ws = 2.0 * ws;
  constexpr size_t B = 8;

  for (size_t j3 = 0; j3 < n3; ++j3) {
    const double ev3_j = ev3[j3];
    double ds_a3 = 0.0;
    for (size_t j1 = 0; j1 < n1; ++j1) {
      const size_t base = C * (j1 + n1 * (C * j3));
      // L1/L2-blocked 8x8 transpose of (i0, i2) -> X_T[i0 + C * i2] = X[base + i0 * S + i2]
      for (size_t b2 = 0; b2 < C; b2 += B) {
        const size_t e2 = std::min(b2 + B, C);
        for (size_t b0 = 0; b0 < C; b0 += B) {
          const size_t e0 = std::min(b0 + B, C);
          for (size_t r = b0; r < e0; ++r) {
            const size_t roff = base + r * S;
            const double* sr_tr = tr + roff;
            const double* sr_lr = lr + roff;
            const double* sr_lo = lo + roff;
            for (size_t c = b2; c < e2; ++c) {
              const size_t tidx = r + C * c;
              tr_T[tidx] = sr_tr[c];
              lr_T[tidx] = sr_lr[c];
              lo_T[tidx] = sr_lo[c];
            }
          }
        }
      }

      double ds_j1_tot = 0.0;
      for (size_t i2 = 0; i2 < C; ++i2) {
        const double ec2_ev3 = ec[i2] + ev3_j;
        const size_t col = base + i2 * S;
        const double* vp = V01 + col;
        const double* top = to + col;
        const double* trp = tr + col;
        const double* lop = lo + col;
        const double* lrp = lr + col;
        const double* tr1p = tr_T + C * i2;
        const double* lr1p = lr_T + C * i2;
        const double* lo1p = lo_T + C * i2;
        double* tspp = Tsp + col;
        double* lspp = Lsp + col;
        double* w01p = (need_den2 && W01_sum) ? (W01_sum + col) : nullptr;
        double ds_row = 0.0;
        double tl_row = 0.0, s208_row = 0.0;
        if (w01p && do_deci) {
          double d3T_r = 0.0, d3L_r = 0.0, d2_r = 0.0, dqf_r = 0.0;
#ifdef _OPENMP
          #pragma omp simd reduction(+:ds_row,tl_row,s208_row,d3T_r,d3L_r,d2_r,dqf_r)
#endif
          for (size_t i0 = 0; i0 < C; ++i0) {
            const double tr0 = trp[i0], tr1 = tr1p[i0];
            const double lr0 = lrp[i0], lr1 = lr1p[i0];
            const double to0 = top[i0];
            const double lo0 = lop[i0], lo1 = lo1p[i0];
            const double lh0 = lr0 + ws * tr0;
            const double lh1 = lr1 + ws * tr1;
            const double tsp_v = 2.0 * tr0 - tr1;
            const double lsp_v = 2.0 * lh0 - lh1;
            tspp[i0] = tsp_v;
            lspp[i0] = lsp_v;
            const double ld2_0 = lr0 + two_ws * tr0;
            const double ld2_1 = lr1 + two_ws * tr1;
            w01p[i0] += 4.0 * ld2_0 - 2.0 * ld2_1;
            tl_row += (8.0 * tr0 - 4.0 * tr1) * lr0;
            const double lam = shift2 * (8.0 * lo0 - 4.0 * lo1) * to0;
            ds_p[i0] += lam;
            ds_row += lam;
            s208_row += 4.0 * tr0 * lsp_v;
            const double v0 = vp[i0];
            d3T_r += v0 * (16.0 * tr0 + 4.0 * tr1);
            d3L_r += v0 * (16.0 * lr0 + 4.0 * lr1);
            d2_r += e0_s * tr0 * (64.0 * lh0 + 16.0 * lh1);
            dqf_r += ec2_ev3 * (256.0 * tr0 * lh0 + 64.0 * tr1 * lh0);
          }
          d3T_loc += d3T_r;
          d3L_loc += d3L_r;
          d2_loc += d2_r;
          dqf_loc += dqf_r;
        } else {
          double d3T_r = 0.0, d3L_r = 0.0, d2_r = 0.0, dqf_r = 0.0;
#ifdef _OPENMP
          #pragma omp simd reduction(+:ds_row,tl_row,s208_row,d3T_r,d3L_r,d2_r,dqf_r)
#endif
          for (size_t i0 = 0; i0 < C; ++i0) {
            const double tr0 = trp[i0], tr1 = tr1p[i0];
            const double lr0 = lrp[i0], lr1 = lr1p[i0];
            const double to0 = top[i0];
            const double lo0 = lop[i0], lo1 = lo1p[i0];
            const double lh0 = lr0 + ws * tr0;
            const double lh1 = lr1 + ws * tr1;
            const double tsp_v = 2.0 * tr0 - tr1;
            const double lsp_v = 2.0 * lh0 - lh1;
            tspp[i0] = tsp_v;
            lspp[i0] = lsp_v;
            if (w01p) {
              const double ld2_0 = lr0 + two_ws * tr0;
              const double ld2_1 = lr1 + two_ws * tr1;
              w01p[i0] += 4.0 * ld2_0 - 2.0 * ld2_1;
            }
            tl_row += (8.0 * tr0 - 4.0 * tr1) * lr0;
            const double lam = shift2 * (8.0 * lo0 - 4.0 * lo1) * to0;
            ds_p[i0] += lam;
            ds_row += lam;
            s208_row += 4.0 * tr0 * lsp_v;
            if (do_deci) {
              const double v0 = vp[i0];
              d3T_r += v0 * (16.0 * tr0 + 4.0 * tr1);
              d3L_r += v0 * (16.0 * lr0 + 4.0 * lr1);
              d2_r += e0_s * tr0 * (64.0 * lh0 + 16.0 * lh1);
              dqf_r += ec2_ev3 * (256.0 * tr0 * lh0 + 64.0 * tr1 * lh0);
            }
          }
          if (do_deci) {
            d3T_loc += d3T_r;
            d3L_loc += d3L_r;
            d2_loc += d2_r;
            dqf_loc += dqf_r;
          }
        }
        tl_loc += tl_row;
        s208_loc += s208_row;
        ds_p[i2] += ds_row;
        ds_j1_tot += ds_row;
      }
      ds_p[C + A + o1 + j1] -= ds_j1_tot;
      ds_a3 += ds_j1_tot;
    }
    ds_p[C + A + o3 + j3] -= ds_a3;
  }
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void pass3_unpack_xvcv_contiguous(
    const std::vector<Index>& ablocks,
    const std::vector<Index>& cblocks,
    const Index& ba2, const Index& ba4,
    const size_t A, const size_t C, const size_t n1, const size_t n3,
    const size_t a_off, const size_t c_off,
    const ::bagel::SMITH::MSCASPT2::fast_dd::impl::LinearTensorView& tv,
    const ::bagel::SMITH::MSCASPT2::fast_dd::impl::LinearTensorView& lv,
    double* T_xvcv, double* L_xvcv) {
  // Layout of T_xvcv / L_xvcv: A x (n1 * C * n3), i.e. (x, j1, i2, j3) matching
  // (bx1, ba2, bc2, ba4) directly so single-block active_ uses pure contiguous memcpy!
  const double alp = lv.alpha;
  const size_t An1 = A * n1;
  for (size_t ibx = 0; ibx < ablocks.size(); ++ibx) {
    const Index& bx1 = ablocks[ibx];
    const size_t ox1 = bx1.offset() - a_off;
    const size_t nx1 = bx1.size();
    const bool full_a = (nx1 == A && ox1 == 0);
    for (size_t ibc = 0; ibc < cblocks.size(); ++ibc) {
      const Index& bc2 = cblocks[ibc];
      const size_t nc2 = bc2.size();
      const size_t o2c = bc2.offset() - c_off;
      const double *pa = nullptr, *pb = nullptr;
      size_t sz4 = 0;
      if (tv.get_ptrs_4d(bx1, ba2, bc2, ba4, pa, pb, sz4) && pa) {
        if (full_a) {
          const size_t chunk = An1 * nc2;
          for (size_t j3 = 0; j3 < n3; ++j3)
            std::copy_n(pa + chunk * j3, chunk, T_xvcv + An1 * (o2c + C * j3));
        } else {
          for (size_t j3 = 0; j3 < n3; ++j3)
            for (size_t j2c = 0; j2c < nc2; ++j2c)
              for (size_t j1 = 0; j1 < n1; ++j1) {
                const double* sp = pa + nx1 * (j1 + n1 * (j2c + nc2 * j3));
                double* dp = T_xvcv + ox1 + A * (j1 + n1 * ((o2c + j2c) + C * j3));
                std::copy_n(sp, nx1, dp);
              }
        }
      }
      if (lv.get_ptrs_4d(bx1, ba2, bc2, ba4, pa, pb, sz4)) {
        if (full_a) {
          const size_t chunk = An1 * nc2;
          for (size_t j3 = 0; j3 < n3; ++j3) {
            double* dp = L_xvcv + An1 * (o2c + C * j3);
            if (pa && pb) {
              const double* spa = pa + chunk * j3;
              const double* spb = pb + chunk * j3;
#ifdef _OPENMP
              #pragma omp simd
#endif
              for (size_t idx = 0; idx < chunk; ++idx) dp[idx] = spa[idx] + alp * spb[idx];
            } else if (pa) {
              std::copy_n(pa + chunk * j3, chunk, dp);
            } else if (pb) {
              const double* spb = pb + chunk * j3;
#ifdef _OPENMP
              #pragma omp simd
#endif
              for (size_t idx = 0; idx < chunk; ++idx) dp[idx] = alp * spb[idx];
            }
          }
        } else {
          for (size_t j3 = 0; j3 < n3; ++j3)
            for (size_t j2c = 0; j2c < nc2; ++j2c)
              for (size_t j1 = 0; j1 < n1; ++j1) {
                const size_t soff = nx1 * (j1 + n1 * (j2c + nc2 * j3));
                double* dp = L_xvcv + ox1 + A * (j1 + n1 * ((o2c + j2c) + C * j3));
                if (pa && pb) {
                  for (size_t jx1 = 0; jx1 < nx1; ++jx1) dp[jx1] = pa[soff + jx1] + alp * pb[soff + jx1];
                } else if (pa) {
                  std::copy_n(pa + soff, nx1, dp);
                } else if (pb) {
                  for (size_t jx1 = 0; jx1 < nx1; ++jx1) dp[jx1] = alp * pb[soff + jx1];
                }
              }
        }
      }
    }
  }
}

AibjPass3Result eval_aibj_pass3_target(
    const ::bagel::SMITH::CASPT2::AibjBcvStore& bcv,
    const std::shared_ptr<const SMITH_Info<double>>& info,
    const std::shared_ptr<const Matrix>& heff,
    const std::vector<double>& e0all,
    const Tensor& f1,
    const std::shared_ptr<const Denom<double>>& denom,
    const std::shared_ptr<Orthogonal_Basis>& t_orth,
    const std::shared_ptr<Orthogonal_Basis>& l_orth,
    const std::vector<std::shared_ptr<MultiTensor>>& t2all,
    const std::vector<std::shared_ptr<MultiTensor>>& lall,
    const std::shared_ptr<Vec<Tensor>>& rdm0all,
    const std::shared_ptr<Vec<Tensor>>& rdm1all,
    const std::shared_ptr<Vec<Tensor>>& rdm2all,
    const std::shared_ptr<Vec<Tensor>>& rdm3all,
    const IndexRange& closed,
    const IndexRange& active,
    const IndexRange& virt,
    const int nstates,
    const int targetJ,
    const int targetI,
    const bool need_den2,
    const bool need_deci) {
  namespace fdd_impl = ::bagel::SMITH::MSCASPT2::fast_dd::impl;
  AibjPass3Result res;
  const size_t C = static_cast<size_t>(closed.size());
  const size_t A = static_cast<size_t>(active.size());
  const size_t V = static_cast<size_t>(virt.size());
  const size_t nmo = C + A + V;
  const size_t q = bcv.naux();
  const size_t nst = static_cast<size_t>(nstates);
  const double shift2 = info->shift() * info->shift();

  res.active = true;
  res.tl_norm_aibj.assign(nst, 0.0);
  res.dshift_diag.assign(nmo, 0.0);
  res.den2_add.assign(nmo * nmo, 0.0);
  res.deci3_d0_T.assign(nst, 0.0);
  res.deci_delta_d0.assign(nst, 0.0);
  res.deci_delta_d1.assign(nst, std::vector<double>(A * A, 0.0));
  if (need_den2)
    res.fullks_aibj = std::make_shared<std::vector<double>>(bcv.total_elements(), 0.0);
  if (C == 0 || V == 0 || nst == 0) return res;

  const auto dv_all = t_orth->denom_view();
  if (!dv_all || !denom)
    throw std::runtime_error("eval_aibj_pass3_target requires DenominatorView and Denom");

  const auto& cblocks = closed.range();
  const auto& ablocks = active.range();
  const auto& vblocks = virt.range();
  const size_t ncb = cblocks.size();
  const size_t nvb = vblocks.size();
  const size_t c_off = cblocks.front().offset();
  const size_t a_off = A > 0 ? ablocks.front().offset() : 0;
  const size_t v_off = vblocks.front().offset();

  // 1. Unpack small Fock subblocks (f1_act, f1_ca, f1_ac, f1_va, f1_av, f1_cv, f1_vc)
  auto unpack_f1_block = [&](const IndexRange& r0, const IndexRange& r1, std::vector<double>& dst) {
    const size_t nr = static_cast<size_t>(r0.size());
    const size_t nc_r = static_cast<size_t>(r1.size());
    dst.assign(nr * nc_r, 0.0);
    if (nr == 0 || nc_r == 0) return;
    const double* fbase = f1.storage_window().local_data();
    const size_t o0_base = r0.front().offset();
    const size_t o1_base = r1.front().offset();
    for (const auto& b1 : r1.range()) {
      const size_t o1 = b1.offset() - o1_base, n1 = b1.size();
      for (const auto& b0 : r0.range()) {
        size_t foff = 0, fsz = 0;
        if (!fdd_impl::locate_2d(f1, b0, b1, foff, fsz)) continue;
        const size_t o0 = b0.offset() - o0_base, n0 = b0.size();
        const double* src = fbase + foff;
        for (size_t j1 = 0; j1 < n1; ++j1)
          std::copy_n(src + n0 * j1, n0, dst.data() + o0 + nr * (o1 + j1));
      }
    }
  };
  std::vector<double> f1_act, f1_ca, f1_ac, f1_va, f1_av, f1_cv, f1_vc;
  unpack_f1_block(active, active, f1_act);
  if (need_deci && A > 0) {
    unpack_f1_block(closed, active, f1_ca);
    unpack_f1_block(active, closed, f1_ac);
    unpack_f1_block(virt, active, f1_va);
    unpack_f1_block(active, virt, f1_av);
    unpack_f1_block(closed, virt, f1_cv);
    unpack_f1_block(virt, closed, f1_vc);
  }
  bool has_f1_cv = false;
  if (need_deci && A > 0) {
    for (double val : f1_cv) if (std::abs(val) > 1.0e-15) { has_f1_cv = true; break; }
    if (!has_f1_cv)
      for (double val : f1_vc) if (std::abs(val) > 1.0e-15) { has_f1_cv = true; break; }
  }

  // 2. Per-state OrthogonalResidualContext + PreparedAibjState + RDM1/M_T/M_L
  std::vector<::bagel::SMITH::CASPT2::OrthogonalResidualContext> ctxs(nst);
  std::vector<::bagel::SMITH::CASPT2::OrthogonalResidualContext::PreparedAibjState> prep_T(nst), prep_L(nst);
  std::vector<double> w_state(nst, 0.0);
  std::vector<double> r0_st(nst, 0.0);
  std::vector<std::vector<double>> G65_st(nst), G16T_st(nst), M_T_st(nst), M_L_st(nst);
  std::vector<fdd_impl::LinearTensorView> tv_st, lv_st;
  tv_st.reserve(nst);
  lv_st.reserve(nst);

  const size_t A2 = A * A;
  for (size_t s = 0; s < nst; ++s) {
    const int si = static_cast<int>(s);
    w_state[s] = (*heff)(si, targetJ) * (*heff)(si, targetI);
    const auto r0t = rdm0all->at(si, si);
    const auto r1t = rdm1all->at(si, si);
    const auto r2t = rdm2all->at(si, si);
    const auto r3t = rdm3all->at(si, si);

    r0_st[s] = fdd_impl::unpack_rdm0(r0t.get());
    std::vector<double> r1_flat;
    fdd_impl::unpack_rdm1(r1t.get(), A, r1_flat);

    double e0loc_sum = 0.0;
    for (size_t x1 = 0; x1 < A; ++x1)
      for (size_t x0 = 0; x0 < A; ++x0)
        e0loc_sum += f1_act[x0 + A * x1] * r1_flat[x0 + A * x1];
    const double e0loc_diag = e0loc_sum - e0all[s];

    if (!ctxs[s].init(si, f1, *r1t, *r2t, *r3t, *denom, *dv_all,
                      closed, active, virt, e0loc_diag, shift2))
      throw std::runtime_error("eval_aibj_pass3_target: OrthogonalResidualContext::init failed");

    ctxs[s].prepare_aibj_state(t_orth->data(si).get(), prep_T[s]);
    ctxs[s].prepare_aibj_state(l_orth->data(si).get(), prep_L[s]);

    G65_st[s].assign(A2, 0.0);
    G16T_st[s].assign(A2, 0.0);
    for (size_t x0 = 0; x0 < A; ++x0)
      for (size_t x1 = 0; x1 < A; ++x1) {
        const double r1_10 = r1_flat[x1 + A * x0];
        const double r1_01 = r1_flat[x0 + A * x1];
        G65_st[s][x1 + A * x0] = r1_10;
        G16T_st[s][x1 + A * x0] = ((x0 == x1) ? (2.0 * r0_st[s]) : 0.0) - r1_01;
      }

    const Tensor& td = *t2all[s]->at(si);
    const Tensor& ld = *lall[s]->at(si);
    tv_st.emplace_back(td, 0.0, nullptr);
    lv_st.emplace_back(ld, w_state[s], &td);

    // Precompute M_T(C, V) and M_L(C, V) matching fast_density_deci.h Pass 1C exact formula
    M_T_st[s].assign(C * V, 0.0);
    M_L_st[s].assign(C * V, 0.0);
    if (A > 0) {
      const auto& tv = tv_st[s];
      const auto& lv = lv_st[s];
      const double alp = lv.alpha;
      for (const auto& ba : vblocks) {
        const size_t na = ba.size(), ao = ba.offset() - v_off;
        for (const auto& bc : cblocks) {
          const size_t nc_b = bc.size(), co = bc.offset() - c_off;
          const size_t nca = nc_b * na;
          std::vector<double> T_airs(A2 * nca, 0.0), T_arbs(A2 * nca, 0.0);
          std::vector<double> L_airs(A2 * nca, 0.0), L_arbs(A2 * nca, 0.0);
          for (const auto& bx1 : ablocks) {
            const size_t o1 = bx1.offset() - a_off, n1b = bx1.size();
            for (const auto& bx0 : ablocks) {
              const size_t o0 = bx0.offset() - a_off, n0b = bx0.size();
              const double *pa = nullptr, *pb = nullptr;
              size_t sz = 0;
              // xvcx: (bx0, ba, bc, bx1)
              if (tv.get_ptrs_4d(bx0, ba, bc, bx1, pa, pb, sz) && pa) {
                for (size_t jx1 = 0; jx1 < n1b; ++jx1)
                  for (size_t jc = 0; jc < nc_b; ++jc)
                    for (size_t ja = 0; ja < na; ++ja) {
                      const size_t soff = n0b * (ja + na * (jc + nc_b * jx1));
                      std::copy_n(pa + soff, n0b,
                                  T_airs.data() + o0 + A * (o1 + jx1) + A2 * (jc + nc_b * ja));
                    }
              }
              if (lv.get_ptrs_4d(bx0, ba, bc, bx1, pa, pb, sz)) {
                for (size_t jx1 = 0; jx1 < n1b; ++jx1)
                  for (size_t jc = 0; jc < nc_b; ++jc)
                    for (size_t ja = 0; ja < na; ++ja) {
                      const size_t soff = n0b * (ja + na * (jc + nc_b * jx1));
                      double* dp = L_airs.data() + o0 + A * (o1 + jx1) + A2 * (jc + nc_b * ja);
                      if (pa && pb) {
                        for (size_t jx0 = 0; jx0 < n0b; ++jx0) dp[jx0] = pa[soff + jx0] + alp * pb[soff + jx0];
                      } else if (pa) {
                        std::copy_n(pa + soff, n0b, dp);
                      } else {
                        for (size_t jx0 = 0; jx0 < n0b; ++jx0) dp[jx0] = alp * pb[soff + jx0];
                      }
                    }
              }
              // cvxx: (bc, ba, bx0, bx1)
              if (tv.get_ptrs_4d(bc, ba, bx0, bx1, pa, pb, sz) && pa) {
                for (size_t jx1 = 0; jx1 < n1b; ++jx1)
                  for (size_t jx0 = 0; jx0 < n0b; ++jx0)
                    for (size_t ja = 0; ja < na; ++ja) {
                      const size_t soff = nc_b * (ja + na * (jx0 + n0b * jx1));
                      const size_t p = (o0 + jx0) + A * (o1 + jx1);
                      for (size_t jc = 0; jc < nc_b; ++jc)
                        T_arbs[p + A2 * (jc + nc_b * ja)] = pa[soff + jc];
                    }
              }
              if (lv.get_ptrs_4d(bc, ba, bx0, bx1, pa, pb, sz)) {
                for (size_t jx1 = 0; jx1 < n1b; ++jx1)
                  for (size_t jx0 = 0; jx0 < n0b; ++jx0)
                    for (size_t ja = 0; ja < na; ++ja) {
                      const size_t soff = nc_b * (ja + na * (jx0 + n0b * jx1));
                      const size_t p = (o0 + jx0) + A * (o1 + jx1);
                      if (pa && pb) {
                        for (size_t jc = 0; jc < nc_b; ++jc)
                          L_arbs[p + A2 * (jc + nc_b * ja)] = pa[soff + jc] + alp * pb[soff + jc];
                      } else if (pa) {
                        for (size_t jc = 0; jc < nc_b; ++jc)
                          L_arbs[p + A2 * (jc + nc_b * ja)] = pa[soff + jc];
                      } else {
                        for (size_t jc = 0; jc < nc_b; ++jc)
                          L_arbs[p + A2 * (jc + nc_b * ja)] = alp * pb[soff + jc];
                      }
                    }
              }
            }
          }
          for (size_t ja = 0; ja < na; ++ja) {
            const size_t ag = ao + ja;
            for (size_t jc = 0; jc < nc_b; ++jc) {
              const size_t cg = co + jc;
              const size_t off_ca = A2 * (jc + nc_b * ja);
              double mt = 0.0, ml = 0.0;
              for (size_t x1 = 0; x1 < A; ++x1)
                for (size_t x0 = 0; x0 < A; ++x0) {
                  const double tc = 2.0 * T_arbs[off_ca + x0 + A * x1] - T_airs[off_ca + x0 + A * x1];
                  const double lc = 2.0 * L_arbs[off_ca + x0 + A * x1] - L_airs[off_ca + x0 + A * x1];
                  mt += G65_st[s][x1 + A * x0] * tc;
                  ml += G65_st[s][x0 + A * x1] * lc;
                }
              M_T_st[s][cg + C * ag] = mt;
              M_L_st[s][cg + C * ag] = ml;
            }
          }
        }
      }
    }
  }

  // 3. Global accumulators across all (vb1, vb3) tiles
  std::vector<double> D_cc(C * C, 0.0), D_vv(V * V, 0.0), D_cv(C * V, 0.0), D_vc(V * C, 0.0);
  std::vector<double> s208_st(nst, 0.0), d0_d3_T_st(nst, 0.0), d0_d3_L_st(nst, 0.0);
  std::vector<double> d0_d2_st(nst, 0.0), d0_dq_fock_st(nst, 0.0);
  std::vector<std::vector<double>> I79_st(nst, std::vector<double>(V * A, 0.0));
  std::vector<std::vector<double>> I190_st(nst, std::vector<double>(A * V, 0.0));
  std::vector<std::vector<double>> I246_st(nst, std::vector<double>(C * A, 0.0));
  std::vector<std::vector<double>> I222_st(nst, std::vector<double>(A * C, 0.0));
  std::vector<std::vector<double>> F_T_st(has_f1_cv ? nst : 0, std::vector<double>(C * V, 0.0));
  std::vector<std::vector<double>> F_L_st(has_f1_cv ? nst : 0, std::vector<double>(C * V, 0.0));

  const int nth_tot = ::bagel::thread_budget::worker_threads();
  size_t max_vb_sz = 0;
  for (size_t vb = 0; vb < nvb; ++vb) max_vb_sz = std::max(max_vb_sz, vblocks[vb].size());
  const size_t one_tile_bytes = C * max_vb_sz * C * max_vb_sz * sizeof(double);
  size_t th_cap = 4ull * 1024ull * 1024ull * 1024ull;
  if (auto* pool = ::bagel::xms_memory::ledger()) {
    const uint64_t avail = pool->available();
    if (avail > 0)
      th_cap = std::min<size_t>(th_cap, std::max<size_t>(512ull * 1024ull * 1024ull, static_cast<size_t>(avail / 4)));
  }
  const size_t per_th_bytes = std::max<size_t>(1, 11ull * one_tile_bytes + (need_den2 ? q * C * max_vb_sz * sizeof(double) : 0ull));
  const int cap_th = std::max<int>(1, static_cast<int>(th_cap / per_th_bytes));

  // Cap D_vv slab buffer (2 * C * max_vb_sz * C * V * 8 per state in chunk) and group vb1 blocks for >95% load balance!
  const size_t dv_slab_one_state = 2ull * C * max_vb_sz * C * V * sizeof(double);
  size_t dv_cap = 5ull * 1024ull * 1024ull * 1024ull;
  if (auto* pool = ::bagel::xms_memory::ledger()) {
    const uint64_t avail = pool->available();
    if (avail > 0) dv_cap = std::min<size_t>(dv_cap, static_cast<size_t>(avail / 4));
  }
  const size_t s_chunk = std::max<size_t>(1, std::min<size_t>(nst, dv_cap / std::max<size_t>(1, dv_slab_one_state)));
  const size_t max_g_by_mem = std::max<size_t>(1, dv_cap / std::max<size_t>(1, s_chunk * dv_slab_one_state));
  const size_t vb1_group = std::max<size_t>(1, std::min<size_t>({nvb, max_g_by_mem, size_t(4)}));
  const int nth = std::max<int>(1, std::min<int>({nth_tot, cap_th, static_cast<int>(vb1_group * nvb)}));

  // Thread-local accumulators persisted across vb1 groups
  struct ThreadAccum {
    std::vector<double> tl_norm, ds_diag, D_cc, D_cv, D_vc;
    std::vector<double> s208, d0_d3_T, d0_d3_L, d0_d2, d0_dq_fock;
    std::vector<std::vector<double>> I79, I190, I246, I222, F_T, F_L;
    std::vector<double> F_tmp;
    std::vector<double> V01, dxarbi01, dxarbi10, HT01, HT10, HL01, HL10;
    std::vector<double> to, tr, lo, lr, Tsp, Lsp, W01_sum;
    std::vector<double> tr_T, lr_T, lo_T, vc_tmp, T_xvcv, L_xvcv, f1_cv_col, f1_vc_col;
  };
  std::vector<ThreadAccum> tls(static_cast<size_t>(nth));
  for (int t = 0; t < nth; ++t) {
    auto& ta = tls[static_cast<size_t>(t)];
    ta.tl_norm.assign(nst, 0.0);
    ta.ds_diag.assign(nmo, 0.0);
    ta.D_cc.assign(C * C, 0.0);
    ta.D_cv.assign(C * V, 0.0);
    ta.D_vc.assign(V * C, 0.0);
    ta.s208.assign(nst, 0.0);
    ta.d0_d3_T.assign(nst, 0.0);
    ta.d0_d3_L.assign(nst, 0.0);
    ta.d0_d2.assign(nst, 0.0);
    ta.d0_dq_fock.assign(nst, 0.0);
    ta.I79.assign(nst, std::vector<double>(V * A, 0.0));
    ta.I190.assign(nst, std::vector<double>(A * V, 0.0));
    ta.I246.assign(nst, std::vector<double>(C * A, 0.0));
    ta.I222.assign(nst, std::vector<double>(A * C, 0.0));
    ta.tr_T.resize(C * C);
    ta.lr_T.resize(C * C);
    ta.lo_T.resize(C * C);
    if (has_f1_cv) {
      ta.F_T.assign(nst, std::vector<double>(C * V, 0.0));
      ta.F_L.assign(nst, std::vector<double>(C * V, 0.0));
    }
  }

  std::vector<std::vector<std::vector<double>>> T_cvcx_grp(vb1_group, std::vector<std::vector<double>>(nst));
  std::vector<std::vector<std::vector<double>>> L_cvcx_grp(vb1_group, std::vector<std::vector<double>>(nst));
  std::vector<std::vector<std::vector<double>>> M_T_grp(vb1_group, std::vector<std::vector<double>>(nst));
  std::vector<std::vector<std::vector<double>>> M_L_grp(vb1_group, std::vector<std::vector<double>>(nst));
  std::vector<std::vector<std::vector<double>>> T_vb1_slab(vb1_group, std::vector<std::vector<double>>(s_chunk));
  std::vector<std::vector<std::vector<double>>> Lsp_vb1_slab(vb1_group, std::vector<std::vector<double>>(s_chunk));
  std::unique_ptr<std::mutex[]> vb1_locks(need_den2 ? new std::mutex[vb1_group] : nullptr);

  for (size_t vb1_base = 0; vb1_base < nvb; vb1_base += vb1_group) {
    const size_t G = std::min<size_t>(vb1_group, nvb - vb1_base);

    // Pre-gather M_T_grp, M_L_grp, T_cvcx_grp, L_cvcx_grp ONCE per (g, state)
    for (size_t g = 0; g < G; ++g) {
      const size_t vb1 = vb1_base + g;
      const Index& ba2 = vblocks[vb1];
      const size_t n1 = ba2.size();
      const size_t o1 = ba2.offset() - v_off;
      const size_t K_vb1 = C * n1 * C;
      for (size_t s = 0; s < nst; ++s) {
        M_T_grp[g][s].resize(C * n1);
        M_L_grp[g][s].resize(C * n1);
        for (size_t j1 = 0; j1 < n1; ++j1) {
          std::copy_n(M_T_st[s].data() + C * (o1 + j1), C, M_T_grp[g][s].data() + C * j1);
          std::copy_n(M_L_st[s].data() + C * (o1 + j1), C, M_L_grp[g][s].data() + C * j1);
        }
        T_cvcx_grp[g][s].assign(K_vb1 * A, 0.0);
        L_cvcx_grp[g][s].assign(K_vb1 * A, 0.0);
        if (A > 0) {
          const auto& tv = tv_st[s];
          const auto& lv = lv_st[s];
          const double alp = lv.alpha;
          for (const auto& bx0 : ablocks) {
            const size_t ox0 = bx0.offset() - a_off, nx0 = bx0.size();
            for (const auto& bc3 : cblocks) {
              const size_t nc3 = bc3.size(), o3c = bc3.offset() - c_off;
              for (const auto& bc1 : cblocks) {
                const size_t nc1 = bc1.size(), o1c = bc1.offset() - c_off;
                const double *pa = nullptr, *pb = nullptr;
                size_t sz = 0;
                if (tv.get_ptrs_4d(bc1, ba2, bc3, bx0, pa, pb, sz) && pa) {
                  for (size_t jx0 = 0; jx0 < nx0; ++jx0)
                    for (size_t j3c = 0; j3c < nc3; ++j3c)
                      for (size_t j1 = 0; j1 < n1; ++j1) {
                        const size_t soff = nc1 * (j1 + n1 * (j3c + nc3 * jx0));
                        double* dp = T_cvcx_grp[g][s].data() + o1c + C * (j1 + n1 * (o3c + j3c)) + K_vb1 * (ox0 + jx0);
                        std::copy_n(pa + soff, nc1, dp);
                      }
                }
                if (lv.get_ptrs_4d(bc1, ba2, bc3, bx0, pa, pb, sz)) {
                  for (size_t jx0 = 0; jx0 < nx0; ++jx0)
                    for (size_t j3c = 0; j3c < nc3; ++j3c)
                      for (size_t j1 = 0; j1 < n1; ++j1) {
                        const size_t soff = nc1 * (j1 + n1 * (j3c + nc3 * jx0));
                        double* dp = L_cvcx_grp[g][s].data() + o1c + C * (j1 + n1 * (o3c + j3c)) + K_vb1 * (ox0 + jx0);
                        if (pa && pb) {
                          for (size_t j1c = 0; j1c < nc1; ++j1c) dp[j1c] = pa[soff + j1c] + alp * pb[soff + j1c];
                        } else if (pa) {
                          std::copy_n(pa + soff, nc1, dp);
                        } else if (pb) {
                          for (size_t j1c = 0; j1c < nc1; ++j1c) dp[j1c] = alp * pb[soff + j1c];
                        }
                      }
                }
              }
            }
          }
        }
      }
    }

    for (size_t s0 = 0; s0 < nst; s0 += s_chunk) {
      const size_t sc = std::min<size_t>(s_chunk, nst - s0);
      for (size_t g = 0; g < G; ++g) {
        const size_t K_vb1 = C * vblocks[vb1_base + g].size() * C;
        for (size_t ds = 0; ds < sc; ++ds) {
          T_vb1_slab[g][ds].resize(K_vb1 * V);
          Lsp_vb1_slab[g][ds].resize(K_vb1 * V);
        }
      }

      const size_t ntasks = G * nvb;
      const bool run_omp = (nth > 1 && ntasks >= 2);
      ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
      #pragma omp parallel num_threads(nth) proc_bind(close) if (run_omp)
#endif
      {
        ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(run_omp ? 1 : nth_tot);
#ifdef _OPENMP
        const int tid = run_omp ? omp_get_thread_num() : 0;
#else
        const int tid = 0;
#endif
        auto& ta = tls[static_cast<size_t>(tid)];
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (size_t tidx = 0; tidx < ntasks; ++tidx) {
          if (exc.has_exception()) continue;
          exc.run([&]() {
            const size_t g = tidx / nvb;
            const size_t vb3 = tidx % nvb;
            const size_t vb1 = vb1_base + g;
            const Index& ba2 = vblocks[vb1];
            const Index& ba4 = vblocks[vb3];
            const size_t n1 = ba2.size();
            const size_t o1 = ba2.offset() - v_off;
            const size_t n3 = ba4.size();
            const size_t o3 = ba4.offset() - v_off;
            const size_t K_vb1 = C * n1 * C;
            const size_t sz = K_vb1 * n3;
            const size_t K_rest = n1 * C * n3;

            // Direct packed vblock_ptr(vb) -> ONE wide BLAS-3 DGEMM builds V01(C*n1, C*n3)!
            const double* B1_ptr = bcv.vblock_ptr(vb1);
            const double* B3_ptr = bcv.vblock_ptr(vb3);
            ta.V01.resize(sz);
            dgemm_("T", "N", static_cast<int>(C * n1), static_cast<int>(C * n3), static_cast<int>(q),
                   1.0, B1_ptr, static_cast<int>(q),
                   B3_ptr, static_cast<int>(q),
                   0.0, ta.V01.data(), static_cast<int>(C * n1));

            if (need_den2) ta.W01_sum.assign(sz, 0.0);
            if (has_f1_cv) {
              ta.f1_cv_col.resize(C * n3);
              ta.f1_vc_col.resize(C * n3);
              for (size_t j3 = 0; j3 < n3; ++j3) {
                for (size_t i2 = 0; i2 < C; ++i2) {
                  ta.f1_cv_col[i2 + C * j3] = f1_cv[i2 + C * (o3 + j3)];
                  ta.f1_vc_col[i2 + C * j3] = f1_vc[(o3 + j3) + V * i2];
                }
              }
            }

            ta.to.resize(sz);
            ta.tr.resize(sz);
            ta.lo.resize(sz);
            ta.lr.resize(sz);
            ta.Tsp.resize(sz);
            ta.Lsp.resize(sz);
            if (A > 0) ta.vc_tmp.resize(C * n3);

            for (size_t ds = 0; ds < sc; ++ds) {
              const size_t s = s0 + ds;
              const auto& ctx = ctxs[s];
              const double* ec = ctx.eig_c();
              const double* ev1 = ctx.eig_v() + o1;
              const double* ev3 = ctx.eig_v() + o3;
              const double e0loc = ctx.e0loc();
              const double ws = w_state[s];
              const double bd_lam_scale = -2.0 * shift2 * ws;
              const double e0_s = e0all[s];

              ctx.eval_H_vpair(prep_T[s], vb1, vb3, ta.dxarbi01, ta.dxarbi10, ta.HT01, ta.HT10);
              ctx.eval_H_vpair(prep_L[s], vb1, vb3, ta.dxarbi01, ta.dxarbi10, ta.HL01, ta.HL10);
              // Transpose HT10/HL10 into contiguous (i0, j1, i2, j3) layout inside ta.to/ta.lo for unit-stride SIMD!
              blas::transpose((vb1 != vb3) ? ta.HT10.data() : ta.HT01.data(),
                              static_cast<int>(C * n3), static_cast<int>(C * n1), ta.to.data());
              blas::transpose((vb1 != vb3) ? ta.HL10.data() : ta.HL01.data(),
                              static_cast<int>(C * n3), static_cast<int>(C * n1), ta.lo.data());

              pass3_recover_aibj_simd(
                  C, n1, n3, ec, ev1, ev3, e0loc, shift2, bd_lam_scale,
                  ta.V01.data(), ta.HT01.data(), ta.HL01.data(),
                  ta.to.data(), ta.tr.data(), ta.lo.data(), ta.lr.data());

              double tl_loc = 0.0, s208_loc = 0.0;
              double d3T_loc = 0.0, d3L_loc = 0.0, d2_loc = 0.0, dqf_loc = 0.0;
              pass3_accum_spin_and_scalars_simd(
                  C, A, n1, o1, n3, o3, ec, ev3, ws, shift2, e0_s, need_den2, need_deci,
                  ta.V01.data(), ta.to.data(), ta.tr.data(), ta.lo.data(), ta.lr.data(),
                  ta.tr_T.data(), ta.lr_T.data(), ta.lo_T.data(),
                  ta.Tsp.data(), ta.Lsp.data(),
                  need_den2 ? ta.W01_sum.data() : nullptr, ta.ds_diag.data(),
                  tl_loc, s208_loc, d3T_loc, d3L_loc, d2_loc, dqf_loc);
              ta.tl_norm[s] += tl_loc;
              ta.s208[s] += s208_loc;
              if (need_deci && A > 0) {
                ta.d0_d3_T[s] += d3T_loc;
                ta.d0_d3_L[s] += d3L_loc;
                ta.d0_d2[s] += d2_loc;
                ta.d0_dq_fock[s] += dqf_loc;
              }

              // Stage columns [o3..o3+n3) for exact V x V D_vv DGEMM after parallel loop
              std::copy_n(ta.tr.data(), sz, T_vb1_slab[g][ds].data() + K_vb1 * o3);
              std::copy_n(ta.Lsp.data(), sz, Lsp_vb1_slab[g][ds].data() + K_vb1 * o3);

              // D_cc directly via particle-exchange symmetry (i0 is already fastest -> ZERO reorder/copy!):
              //   D_cc(i, j) += -8 * sum_{j1, i2, j3} Lsp(i, j1, i2, j3) * T(j, j1, i2, j3)
              dgemm_("N", "T", static_cast<int>(C), static_cast<int>(C), static_cast<int>(K_rest),
                     -8.0, ta.Lsp.data(), static_cast<int>(C),
                     ta.tr.data(), static_cast<int>(C),
                     1.0, ta.D_cc.data(), static_cast<int>(C));

              if (A > 0) {
                const size_t cn1 = C * n1;
                const size_t cn3 = C * n3;
                // D_cv & D_vc via single BLAS-2 DGEMV calls (replaces C*n3 scalar ddot_ calls!)
                dgemv_("T", static_cast<int>(cn1), static_cast<int>(cn3),
                       2.0, ta.Lsp.data(), static_cast<int>(cn1),
                       M_T_grp[g][s].data(), 1, 1.0, ta.D_cv.data() + C * o3, 1);
                dgemv_("T", static_cast<int>(cn1), static_cast<int>(cn3),
                       2.0, ta.Tsp.data(), static_cast<int>(cn1),
                       M_L_grp[g][s].data(), 1, 0.0, ta.vc_tmp.data(), 1);
                for (size_t j3 = 0; j3 < n3; ++j3)
                  for (size_t i2 = 0; i2 < C; ++i2)
                    ta.D_vc[(o3 + j3) + V * i2] += ta.vc_tmp[i2 + C * j3];

                // I79(V, A) & I190_193(A, V) via pre-packed T_cvcx_grp & L_cvcx_grp
                dgemm_("T", "N", static_cast<int>(n3), static_cast<int>(A), static_cast<int>(K_vb1),
                       2.0, ta.Lsp.data(), static_cast<int>(K_vb1),
                       T_cvcx_grp[g][s].data(), static_cast<int>(K_vb1),
                       1.0, ta.I79[s].data() + o3, static_cast<int>(V));
                dgemm_("T", "N", static_cast<int>(A), static_cast<int>(n3), static_cast<int>(K_vb1),
                       2.0, L_cvcx_grp[g][s].data(), static_cast<int>(K_vb1),
                       ta.Tsp.data(), static_cast<int>(K_vb1),
                       1.0, ta.I190[s].data() + A * o3, static_cast<int>(A));

                // I246(C, A) & I222(A, C) directly via particle-exchange symmetry (ZERO T_2b/Lsp_2b reorder!):
                ta.T_xvcv.assign(A * K_rest, 0.0);
                ta.L_xvcv.assign(A * K_rest, 0.0);
                pass3_unpack_xvcv_contiguous(
                    ablocks, cblocks, ba2, ba4, A, C, n1, n3, a_off, c_off,
                    tv_st[s], lv_st[s], ta.T_xvcv.data(), ta.L_xvcv.data());
                dgemm_("N", "T", static_cast<int>(C), static_cast<int>(A), static_cast<int>(K_rest),
                       -2.0, ta.Lsp.data(), static_cast<int>(C),
                       ta.T_xvcv.data(), static_cast<int>(A),
                       1.0, ta.I246[s].data(), static_cast<int>(C));
                dgemm_("N", "T", static_cast<int>(A), static_cast<int>(C), static_cast<int>(K_rest),
                       -2.0, ta.L_xvcv.data(), static_cast<int>(A),
                       ta.Tsp.data(), static_cast<int>(C),
                       1.0, ta.I222[s].data(), static_cast<int>(A));
              }

              // Optional f1(c, v) contraction for deciq I472/I526/I577..I589
              if (has_f1_cv) {
                dgemv_("N", static_cast<int>(C * n1), static_cast<int>(C * n3),
                       1.0, ta.Tsp.data(), static_cast<int>(C * n1),
                       ta.f1_vc_col.data(), 1, 1.0, ta.F_T[s].data() + C * o1, 1);
                dgemv_("N", static_cast<int>(C * n1), static_cast<int>(C * n3),
                       1.0, ta.Lsp.data(), static_cast<int>(C * n1),
                       ta.f1_cv_col.data(), 1, 1.0, ta.F_L[s].data() + C * o1, 1);
              }
            }

            // Fused-Y: F_tmp(Q, C*n1) = B_vb3(Q, C*n3) * W01_sum(C*n1, C*n3)^T -> directly into packed fullks_aibj!
            if (need_den2) {
              const size_t f_elems = q * C * n1;
              ta.F_tmp.resize(f_elems);
              dgemm_("N", "T", static_cast<int>(q), static_cast<int>(C * n1), static_cast<int>(C * n3),
                     1.0, B3_ptr, static_cast<int>(q),
                     ta.W01_sum.data(), static_cast<int>(C * n1),
                     0.0, ta.F_tmp.data(), static_cast<int>(q));
              std::lock_guard<std::mutex> lk(vb1_locks[g]);
              blas::ax_plus_y_n(1.0, ta.F_tmp.data(), f_elems,
                                res.fullks_aibj->data() + bcv.vblock_offset(vb1));
            }
          });
        }
      }
      exc.rethrow_if_any();

      // Exact V x V D_vv BLAS-3 DGEMM using full MKL threads
      {
        ::bagel::thread_budget::ScopedMklLocalThreads mkl_all(nth_tot);
        for (size_t g = 0; g < G; ++g) {
          const size_t K_vb1 = C * vblocks[vb1_base + g].size() * C;
          for (size_t ds = 0; ds < sc; ++ds) {
            dgemm_("T", "N", static_cast<int>(V), static_cast<int>(V), static_cast<int>(K_vb1),
                   8.0, T_vb1_slab[g][ds].data(), static_cast<int>(K_vb1),
                   Lsp_vb1_slab[g][ds].data(), static_cast<int>(K_vb1),
                   1.0, D_vv.data(), static_cast<int>(V));
          }
        }
      }
    }
  }

  // 4. Deterministic thread reduction
  for (int t = 0; t < nth; ++t) {
    const auto& ta = tls[static_cast<size_t>(t)];
    for (size_t i = 0; i < nmo; ++i) res.dshift_diag[i] += ta.ds_diag[i];
    fdd_impl::add_inplace(D_cc, ta.D_cc);
    fdd_impl::add_inplace(D_cv, ta.D_cv);
    fdd_impl::add_inplace(D_vc, ta.D_vc);
    for (size_t s = 0; s < nst; ++s) {
      res.tl_norm_aibj[s] += ta.tl_norm[s];
      s208_st[s] += ta.s208[s];
      d0_d3_T_st[s] += ta.d0_d3_T[s];
      d0_d3_L_st[s] += ta.d0_d3_L[s];
      d0_d2_st[s] += ta.d0_d2[s];
      d0_dq_fock_st[s] += ta.d0_dq_fock[s];
      fdd_impl::add_inplace(I79_st[s], ta.I79[s]);
      fdd_impl::add_inplace(I190_st[s], ta.I190[s]);
      fdd_impl::add_inplace(I246_st[s], ta.I246[s]);
      fdd_impl::add_inplace(I222_st[s], ta.I222[s]);
      if (has_f1_cv) {
        fdd_impl::add_inplace(F_T_st[s], ta.F_T[s]);
        fdd_impl::add_inplace(F_L_st[s], ta.F_L[s]);
      }
    }
  }

  // 5. Finalize den2 blocks (D_xx, D_xv, D_vx, D_xc, D_cx) and assemble den2_add(nmo, nmo)
  std::vector<double> D_xx(A * A, 0.0), D_xv(A * V, 0.0), D_vx(V * A, 0.0), D_xc(A * C, 0.0), D_cx(C * A, 0.0);
  if (A > 0) {
    ::bagel::thread_budget::ScopedMklLocalThreads mkl_all(nth_tot);
    for (size_t s = 0; s < nst; ++s) {
      for (size_t x1 = 0; x1 < A; ++x1)
        for (size_t x0 = 0; x0 < A; ++x0)
          D_xx[x0 + A * x1] += s208_st[s] * G65_st[s][x1 + A * x0];
      dgemm_("N", "T", static_cast<int>(A), static_cast<int>(V), static_cast<int>(A),
             1.0, G16T_st[s].data(), static_cast<int>(A), I79_st[s].data(), static_cast<int>(V),
             1.0, D_xv.data(), static_cast<int>(A));
      dgemm_("T", "N", static_cast<int>(V), static_cast<int>(A), static_cast<int>(A),
             1.0, I190_st[s].data(), static_cast<int>(A), G16T_st[s].data(), static_cast<int>(A),
             1.0, D_vx.data(), static_cast<int>(V));
      dgemm_("T", "N", static_cast<int>(A), static_cast<int>(C), static_cast<int>(A),
             1.0, G65_st[s].data(), static_cast<int>(A), I222_st[s].data(), static_cast<int>(A),
             1.0, D_xc.data(), static_cast<int>(A));
      dgemm_("N", "T", static_cast<int>(C), static_cast<int>(A), static_cast<int>(A),
             1.0, I246_st[s].data(), static_cast<int>(C), G65_st[s].data(), static_cast<int>(A),
             1.0, D_cx.data(), static_cast<int>(C));
    }
  }

  auto scatter_sub = [&](const size_t r0, const size_t c0, const size_t nr, const size_t nc_s,
                         const std::vector<double>& src) {
    for (size_t j = 0; j < nc_s; ++j)
      for (size_t i = 0; i < nr; ++i)
        res.den2_add[(r0 + i) + nmo * (c0 + j)] += src[i + nr * j];
  };
  scatter_sub(0,     0,     C, C, D_cc);
  scatter_sub(0,     C,     C, A, D_cx);
  scatter_sub(0,     C + A, C, V, D_cv);
  scatter_sub(C,     0,     A, C, D_xc);
  scatter_sub(C,     C,     A, A, D_xx);
  scatter_sub(C,     C + A, A, V, D_xv);
  scatter_sub(C + A, 0,     V, C, D_vc);
  scatter_sub(C + A, C,     V, A, D_vx);
  scatter_sub(C + A, C + A, V, V, D_vv);

  // 6. Finalize exact deci_aibj (deci3(T)_caca + post-symmetrized delta_d0, delta_d1)
  if (need_deci && A > 0) {
    for (size_t s = 0; s < nst; ++s) {
      res.deci3_d0_T[s] = d0_d3_T_st[s];

      // I385_caca(x1, x0) = sum_{a4} f1_va(a4, x1)*I190(x0, a4) + sum_{a4} f1_av(x0, a4)*I79(a4, x1)
      std::vector<double> I385_caca(A2, 0.0);
      for (size_t x0 = 0; x0 < A; ++x0)
        for (size_t x1 = 0; x1 < A; ++x1) {
          double acc = 0.0;
          for (size_t a4 = 0; a4 < V; ++a4)
            acc += f1_va[a4 + V * x1] * I190_st[s][x0 + A * a4]
                 + f1_av[x0 + A * a4] * I79_st[s][a4 + V * x1];
          I385_caca[x1 + A * x0] = acc;
        }

      // I471_caca(x1, x0) = sum_{c3} f1_ca(c3, x0)*I246(c3, x1) + sum_{c4} f1_ac(x1, c4)*I222(x0, c4) + I471_cv
      std::vector<double> I471_caca(A2, 0.0);
      for (size_t x0 = 0; x0 < A; ++x0)
        for (size_t x1 = 0; x1 < A; ++x1) {
          double acc = 0.0;
          for (size_t c3 = 0; c3 < C; ++c3)
            acc += f1_ca[c3 + C * x0] * I246_st[s][c3 + C * x1]
                 + f1_ac[x1 + A * c3] * I222_st[s][x0 + A * c3];
          I471_caca[x1 + A * x0] = acc;
        }

      if (has_f1_cv) {
        const auto& tv = tv_st[s];
        const auto& lv = lv_st[s];
        const double alp = lv.alpha;
        const auto& FT = F_T_st[s];
        const auto& FL = F_L_st[s];
        for (const auto& ba : vblocks) {
          const size_t na = ba.size(), ao = ba.offset() - v_off;
          for (const auto& bc : cblocks) {
            const size_t nc_b = bc.size(), co = bc.offset() - c_off;
            for (const auto& bx1 : ablocks) {
              const size_t ox1 = bx1.offset() - a_off, nx1 = bx1.size();
              for (const auto& bx0 : ablocks) {
                const size_t ox0 = bx0.offset() - a_off, nx0 = bx0.size();
                const double *pa = nullptr, *pb = nullptr;
                size_t sz4 = 0;
                // Task393: L_half(x0, a, c, x1) * (-2 * FT(c, a)) -> I471(x1, x0)
                if (lv.get_ptrs_4d(bx0, ba, bc, bx1, pa, pb, sz4)) {
                  for (size_t jx1 = 0; jx1 < nx1; ++jx1)
                    for (size_t jc = 0; jc < nc_b; ++jc)
                      for (size_t ja = 0; ja < na; ++ja) {
                        const double wft = -2.0 * FT[(co + jc) + C * (ao + ja)];
                        const size_t soff = nx0 * (ja + na * (jc + nc_b * jx1));
                        for (size_t jx0 = 0; jx0 < nx0; ++jx0) {
                          const double lv_val = (pa ? pa[soff + jx0] : 0.0) + (pb ? alp * pb[soff + jx0] : 0.0);
                          I471_caca[(ox1 + jx1) + A * (ox0 + jx0)] += wft * lv_val;
                        }
                      }
                }
                // Task396: L_half(c, a, x0, x1) * (+4 * FT(c, a)) -> I471(x1, x0)
                if (lv.get_ptrs_4d(bc, ba, bx0, bx1, pa, pb, sz4)) {
                  for (size_t jx1 = 0; jx1 < nx1; ++jx1)
                    for (size_t jx0 = 0; jx0 < nx0; ++jx0) {
                      double acc = 0.0;
                      for (size_t ja = 0; ja < na; ++ja) {
                        const size_t soff = nc_b * (ja + na * (jx0 + nx0 * jx1));
                        for (size_t jc = 0; jc < nc_b; ++jc) {
                          const double lv_val = (pa ? pa[soff + jc] : 0.0) + (pb ? alp * pb[soff + jc] : 0.0);
                          acc += 4.0 * FT[(co + jc) + C * (ao + ja)] * lv_val;
                        }
                      }
                      I471_caca[(ox1 + jx1) + A * (ox0 + jx0)] += acc;
                    }
                }
                // Task399+401: T(x1, a, c, x0) * (-2 * FL(c, a)) -> I471(x1, x0)
                if (tv.get_ptrs_4d(bx1, ba, bc, bx0, pa, pb, sz4) && pa) {
                  for (size_t jx0 = 0; jx0 < nx0; ++jx0)
                    for (size_t jc = 0; jc < nc_b; ++jc)
                      for (size_t ja = 0; ja < na; ++ja) {
                        const double wfl = -2.0 * FL[(co + jc) + C * (ao + ja)];
                        const size_t soff = nx1 * (ja + na * (jc + nc_b * jx0));
                        for (size_t jx1 = 0; jx1 < nx1; ++jx1)
                          I471_caca[(ox1 + jx1) + A * (ox0 + jx0)] += wfl * pa[soff + jx1];
                      }
                }
                // Task403+405: T(c, a, x1, x0) * (+4 * FL(c, a)) -> I471(x1, x0)
                if (tv.get_ptrs_4d(bc, ba, bx1, bx0, pa, pb, sz4) && pa) {
                  for (size_t jx0 = 0; jx0 < nx0; ++jx0)
                    for (size_t jx1 = 0; jx1 < nx1; ++jx1) {
                      double acc = 0.0;
                      for (size_t ja = 0; ja < na; ++ja) {
                        const size_t soff = nc_b * (ja + na * (jx1 + nx1 * jx0));
                        for (size_t jc = 0; jc < nc_b; ++jc)
                          acc += 4.0 * FL[(co + jc) + C * (ao + ja)] * pa[soff + jc];
                      }
                      I471_caca[(ox1 + jx1) + A * (ox0 + jx0)] += acc;
                    }
                }
              }
            }
          }
        }
      }

      double tr385 = 0.0;
      for (size_t x = 0; x < A; ++x) tr385 += I385_caca[x + A * x];
      const double z0_caca = d0_d3_L_st[s] + d0_d2_st[s] + d0_dq_fock_st[s] + 2.0 * tr385;
      std::vector<double> z1_caca(A2, 0.0);
      for (size_t x1 = 0; x1 < A; ++x1)
        for (size_t x0 = 0; x0 < A; ++x0)
          z1_caca[x0 + A * x1] = s208_st[s] * f1_act[x0 + A * x1]
                               - I385_caca[x1 + A * x0]
                               + I471_caca[x0 + A * x1];

      // Exact Hermitian-adjoint symmetrization Z + A(Z)
      res.deci_delta_d0[s] = 2.0 * z0_caca;
      for (size_t x1 = 0; x1 < A; ++x1)
        for (size_t x0 = 0; x0 < A; ++x0)
          res.deci_delta_d1[s][x0 + A * x1] = z1_caca[x0 + A * x1] + z1_caca[x1 + A * x0];
    }
  }

  return res;
}
}


MSCASPT2::MSCASPT2::MSCASPT2(const CASPT2::CASPT2& cas, const bool alloc_den2) {
  info_    = cas.info_;
  virt_    = cas.virt_;
  active_  = cas.active_;
  closed_  = cas.closed_;
  rvirt_   = cas.rvirt_;
  ractive_ = cas.ractive_;
  rclosed_ = cas.rclosed_;
  heff_    = cas.heff_;
  fockact_ = cas.fockact_;
  e0all_   = cas.e0all_;
  xmsmat_  = cas.xmsmat_;

  t2all_ = cas.t2all_;
  lall_  = cas.lall_;
  rall_  = cas.rall_;
  t_orthogonal_ = cas.t_orthogonal_;
  l_orthogonal_ = cas.l_orthogonal_;
  denom_ = cas.denom_;
  eig_   = cas.eig_;
  h1_ = cas.h1_;
  f1_ = cas.f1_;
  v2_ = cas.v2_;
  den1 = cas.h1_->clone();
  den2 = cas.h1_->clone();
  if (alloc_den2) {
    if (::bagel::SMITH::CASPT2::is_aibj_stream_v2(v2_.get()) &&
        !closed_.range().empty() && !active_.range().empty() && !virt_.range().empty()) {
      Den1 = make_den1_stream_no_aibj(*v2_, closed_, active_, virt_);
    } else {
      Den1 = cas.init_residual();
    }
  }

  rdm0all_ = cas.rdm0all_;
  rdm1all_ = cas.rdm1all_;
  rdm2all_ = cas.rdm2all_;
  rdm3all_ = cas.rdm3all_;
  rdm4fall_ = cas.rdm4fall_;
  rdm4all_ = cas.rdm4all_;

  if (cas.info_ && cas.info_->nact() && cas.info_->ciwfn() && cas.info_->ciwfn()->civectors() &&
      cas.fockact_ && cas.csf_rdm_cache()) {
    csf_ci::StateRdmCacheRegistry::instance().register_cache(
        cas.info_->ciwfn()->civectors(), cas.fockact_, cas.csf_rdm_cache());
  }

  if (info_->nact()) {
    auto rdm0_tpl = (rdm0all_ && rdm0all_->at(0, 0)) ? rdm0all_->at(0, 0) : cas.rdm0_;
    auto rdm1_tpl = (rdm1all_ && rdm1all_->at(0, 0)) ? rdm1all_->at(0, 0) : cas.rdm1_;
    auto rdm2_tpl = (rdm2all_ && rdm2all_->at(0, 0)) ? rdm2all_->at(0, 0) : cas.rdm2_;
    auto rdm3_tpl = (rdm3all_ && rdm3all_->at(0, 0)) ? rdm3all_->at(0, 0) : cas.rdm3_;
    den0ci = rdm0_tpl->clone();
    den1ci = rdm1_tpl->clone();
    den2ci = rdm2_tpl->clone();
    den3ci = rdm3_tpl->clone();
    den4ci = rdm3_tpl->clone();

    // Total tensor (that is summed up)
    den0cit = rdm0_tpl->clone();
    den1cit = rdm1_tpl->clone();
    den2cit = rdm2_tpl->clone();
    den3cit = rdm3_tpl->clone();
    den4cit = rdm3_tpl->clone();
  }

  den0ciall = make_shared<Vec<Tensor>>();
  den1ciall = make_shared<Vec<Tensor>>();
  den2ciall = make_shared<Vec<Tensor>>();
  den3ciall = make_shared<Vec<Tensor>>();
  den4ciall = make_shared<Vec<Tensor>>();
}


MSCASPT2::MSCASPT2::MSCASPT2(const MSCASPT2& parent, StateWorkerTag) {
  info_    = parent.info_;
  virt_    = parent.virt_;
  active_  = parent.active_;
  closed_  = parent.closed_;
  rvirt_   = parent.rvirt_;
  ractive_ = parent.ractive_;
  rclosed_ = parent.rclosed_;
  heff_    = parent.heff_;
  fockact_ = parent.fockact_;
  e0all_   = parent.e0all_;
  xmsmat_  = parent.xmsmat_;
  e0_      = 0.0;

  t2all_ = parent.t2all_;
  lall_  = parent.lall_;
  rall_  = parent.rall_;
  t_orthogonal_ = parent.t_orthogonal_;
  l_orthogonal_ = parent.l_orthogonal_;
  denom_ = parent.denom_;
  eig_   = parent.eig_;
  h1_ = parent.h1_;
  f1_ = parent.f1_;
  v2_ = parent.v2_;

  rdm0all_  = parent.rdm0all_;
  rdm1all_  = parent.rdm1all_;
  rdm2all_  = parent.rdm2all_;
  rdm3all_  = parent.rdm3all_;
  rdm4fall_ = parent.rdm4fall_;
  rdm4all_  = parent.rdm4all_;
}


void MSCASPT2::MSCASPT2::solve_dm(const int targetJ, const int targetI) {
  {
    const int nstates = info_->ciwfn()->nstates();
    const auto& opt_cfg = ::bagel::smith_opt::active_config();
    const bool batch_dm = mscaspt2_batch_queues_enabled() && info_->sssr() && info_->nact();

    shared_ptr<Tensor> resultv = den1->clone();
    if (batch_dm) {
      if (targetJ != targetI) {
        const bool use_fast_dd =
            opt_cfg.fast_density_deci && (mpi__->size() == 1) &&
            ::bagel::smith_opt::tensor_window_is_local(resultv) &&
            ::bagel::smith_opt::multitensor_vec_windows_are_local(t2all_) &&
            ::bagel::smith_opt::tensor_map_windows_are_local(rdm1all_) &&
            ::bagel::smith_opt::tensor_map_windows_are_local(rdm2all_);
        for (int istate = 0; istate != nstates; ++istate) {
          const double isheffJ = (*heff_)(istate, targetJ);
          const double isheffI = (*heff_)(istate, targetI);
          if (use_fast_dd) {
            vector<pair<double, const Tensor*>> t1_v, t2_v;
            for (int jst = 0; jst != nstates; ++jst) {
              if (jst == istate) continue;
              const double jheffJ = (*heff_)(jst, targetJ);
              const double jheffI = (*heff_)(jst, targetI);
              const double ijvJI = (jheffJ * isheffI - jheffI * isheffJ) * 0.5;
              if (ijvJI == 0.0) continue;
              t1_v.emplace_back(ijvJI, rdm1all_->at(istate, jst).get());
              t2_v.emplace_back(ijvJI, rdm2all_->at(istate, jst).get());
            }
            if (t1_v.empty()) continue;
            auto vmixed1 = rdm1all_->at(istate, istate)->clone();
            auto vmixed2 = rdm2all_->at(istate, istate)->clone();
            fuse_linear_comb_local(*vmixed1, t1_v);
            fuse_linear_comb_local(*vmixed2, t2_v);
            ::bagel::SMITH::MSCASPT2::fast_dd::eval_density1_fast(
                *resultv, /*reset=*/false, vmixed1.get(), vmixed2.get(),
                *t2all_[istate]->at(istate), 0.0, nullptr, closed_, active_, virt_);
            continue;
          }
          auto vmixed0 = rdm0all_->at(istate, istate)->clone();
          auto vmixed1 = rdm1all_->at(istate, istate)->clone();
          auto vmixed2 = rdm2all_->at(istate, istate)->clone();
          auto vmixed3 = rdm3all_->at(istate, istate)->clone();
          bool any_voffdiag = false;
          for (int jst = 0; jst != nstates; ++jst) {
            if (jst == istate) continue;
            const double jheffJ = (*heff_)(jst, targetJ);
            const double jheffI = (*heff_)(jst, targetI);
            const double ijvJI = (jheffJ*isheffI - jheffI*isheffJ) * 0.5;
            if (ijvJI == 0.0) continue;
            any_voffdiag = true;
            set_rdm(jst, istate);
            vmixed0->ax_plus_y(ijvJI, rdm0_);
            vmixed1->ax_plus_y(ijvJI, rdm1_);
            vmixed2->ax_plus_y(ijvJI, rdm2_);
            vmixed3->ax_plus_y(ijvJI, rdm3_);
          }
          if (!any_voffdiag) continue;
          l2 = t2all_[istate]->at(istate);
          swap(rdm0_, vmixed0);
          swap(rdm1_, vmixed1);
          swap(rdm2_, vmixed2);
          swap(rdm3_, vmixed3);
          swap(den1, resultv);
          shared_ptr<Queue> queue = make_density1q(false, false);
          while (!queue->done())
            queue->next_compute();
          swap(den1, resultv);
          swap(rdm0_, vmixed0);
          swap(rdm1_, vmixed1);
          swap(rdm2_, vmixed2);
          swap(rdm3_, vmixed3);
        }
      }
    } else {
      for (int jst = 0; jst != nstates; ++jst) { // bra
        const double jheffJ = (*heff_)(jst, targetJ);
        const double jheffI = (*heff_)(jst, targetI);
        for (int ist = 0; ist != nstates; ++ist) { // ket
          set_rdm(jst, ist);
          for (int istate = 0; istate != nstates; ++istate) { // state of T
            if (info_->sssr() && ist != istate)
              continue;
            const double isheffJ = (*heff_)(istate, targetJ);
            const double isheffI = (*heff_)(istate, targetI);
            const double ijvJI = (jheffJ*isheffI - jheffI*isheffJ) * 0.5;
            l2 = t2all_[istate]->at(ist); // careful

            shared_ptr<Queue> queue = make_density1q(true, ist == jst);
            while (!queue->done())
              queue->next_compute();
            resultv->ax_plus_y(ijvJI, den1);
          }
        }
      }
    }
    vden1_ = resultv->matrix();
  }
}


void MSCASPT2::MSCASPT2::add_total(double factor) {
  den0cit->ax_plus_y(factor, den0ci);
  den1cit->ax_plus_y(factor, den1ci);
  den2cit->ax_plus_y(factor, den2ci);
  den3cit->ax_plus_y(factor, den3ci);
  den4cit->ax_plus_y(factor, den4ci);
}


void MSCASPT2::MSCASPT2::zero_total() {
  den0cit->zero();
  den1cit->zero();
  den2cit->zero();
  den3cit->zero();
  den4cit->zero();
}


void MSCASPT2::MSCASPT2::solve_gradient(const int targetJ, const int targetI, const bool nocider) {
  Timer timer;
  const int nstates = info_->nact() ? info_->ciwfn()->nstates() : 1;

  const auto& opt_cfg = ::bagel::smith_opt::active_config();
  const auto bcv_store = ::bagel::SMITH::CASPT2::get_aibj_bcv_store(v2_.get());
  const bool zero_aibj =
      (bcv_store != nullptr) && bcv_store->valid() &&
      (mpi__->size() == 1) && info_->sssr() && info_->orthogonal_basis() &&
      info_->shift_imag() && (info_->shift() != 0.0) &&
      t_orthogonal_ && l_orthogonal_;
  const bool batch_queues = mscaspt2_batch_queues_enabled() && info_->sssr() && info_->nact();
  const bool batch_density12 = batch_queues;
  const bool prune_nocider = nocider && opt_cfg.nocider_prune;
  const bool need_den2 = !prune_nocider && static_cast<bool>(Den1);

  const bool direct4 = caspt2_direct_rdm4(*info_);
  vector<shared_ptr<RDM<3>>> four_weights;
  if (direct4) {
    four_weights.reserve(nstates);
    for (int state = 0; state != nstates; ++state)
      four_weights.push_back(make_shared<RDM<3>>(info_->nact()));
  }

  // Unified correlated density evaluation:
  // In SS-SR batch mode, fuse Phase 1 (off-diag den1/vden1/Den1), Phase 2 (diag den2/direct4),
  // and Phase 3 (diag den1/Den1) per state so states run in parallel with shared Den1,
  // zero Den1->copy(), single reused l2_work buffer, and direct lock-free aibj Den1 accumulation.
  // When fast_density_deci is enabled, Phase 3 uses zero-copy linear view (L + 2*w_s*T) so
  // l_half = L + w_s*T is preserved untouched and reused directly by deci when bounded.
  vector<shared_ptr<Tensor>> l_half_shared;
  if (batch_density12) {
    if (need_den2) {
      if (!Den1->allocated()) Den1->allocate();
      Den1->zero();
    }
    const bool use_direct_aibj = need_den2 && can_use_direct_den1_aibj(*Den1, lall_, t2all_, nstates);

    const bool density_windows_local =
        ::bagel::smith_opt::tensor_window_is_local(den1) &&
        ::bagel::smith_opt::tensor_window_is_local(den2) &&
        (!need_den2 || ::bagel::smith_opt::tensor_window_is_local(Den1)) &&
        ::bagel::smith_opt::tensor_window_is_local(f1_) &&
        ::bagel::smith_opt::multitensor_vec_windows_are_local(t2all_) &&
        ::bagel::smith_opt::multitensor_vec_windows_are_local(lall_) &&
        ::bagel::smith_opt::tensor_map_windows_are_local(rdm0all_) &&
        ::bagel::smith_opt::tensor_map_windows_are_local(rdm1all_) &&
        ::bagel::smith_opt::tensor_map_windows_are_local(rdm2all_) &&
        ::bagel::smith_opt::tensor_map_windows_are_local(rdm3all_) &&
        ::bagel::smith_opt::tensor_map_windows_are_local(rdm4fall_) &&
        (!info_->rdm4_eval() || ::bagel::smith_opt::tensor_map_windows_are_local(rdm4all_));

    const bool use_fast_dd = opt_cfg.fast_density_deci && (mpi__->size() == 1) && density_windows_local;
    const bool use_fast_p2 = use_fast_dd && direct4 && (info_->nact() > 0);
    const bool fast_dd_check = use_fast_dd && opt_cfg.fast_density_deci_check;
    const bool can_density_par =
        !fast_dd_check &&
        ::bagel::smith_opt::can_parallel_smith_states(opt_cfg, density_windows_local, nstates);
    const size_t t2_bytes = (t2all_.empty() || !t2all_[0]->at(0)) ? 0 : t2all_[0]->at(0)->size_alloc() * sizeof(double);
    const size_t den4_bytes = den4ci ? den4ci->size_alloc() * sizeof(double) : 0;
    const size_t nact_s = static_cast<size_t>(info_->nact());
    const size_t nc_s = static_cast<size_t>(closed_.size());
    const size_t nv_s = static_cast<size_t>(virt_.size());
    const size_t fast_p2_worker_bytes =
        (4ull * nact_s * nact_s * nc_s * nv_s + 8ull * nact_s * nact_s * nact_s * nv_s +
         16ull * nv_s * nv_s) * sizeof(double) + 128ull * 1024ull * 1024ull + 4ull * den4_bytes;
    const size_t density_worker_bytes = use_fast_p2
        ? std::max<size_t>(64ull * 1024 * 1024, fast_p2_worker_bytes)
        : (use_fast_dd
            ? std::max<size_t>(64ull * 1024 * 1024, t2_bytes + 4ull * den4_bytes)
            : std::max<size_t>(64ull * 1024 * 1024, (use_direct_aibj ? 2ull : 3ull) * t2_bytes + 4ull * den4_bytes));
    const bool keep_l_half_for_deci =
        use_fast_dd && !use_fast_p2 && !nocider && info_->nact() && info_->orthogonal_basis() &&
        (static_cast<size_t>(nstates) * t2_bytes <= 256ull * 1024ull * 1024ull);
    if (keep_l_half_for_deci)
      l_half_shared.resize(static_cast<size_t>(nstates));
    const size_t density_budget_bytes = ::bagel::smith_opt::state_memory_budget_bytes(
        opt_cfg, ::bagel::smith_opt::StateMemoryPhase::PT2Density, density_worker_bytes,
        keep_l_half_for_deci ? (static_cast<size_t>(nstates) * t2_bytes) : 0ull);
    const auto density_sched = can_density_par
        ? ::bagel::thread_budget::choose_state_schedule(
              nstates, ::bagel::thread_budget::total_threads(),
              density_worker_bytes, density_budget_bytes,
              opt_cfg.state_teams, opt_cfg.state_inner_threads)
        : ::bagel::thread_budget::StateSchedule{1, ::bagel::thread_budget::total_threads()};

    // Local RDM setter without mpi__->barrier() (safe inside OpenMP when windows are local).
    auto set_rdm_nobarrier = [&](MSCASPT2& obj, const int ist, const int jst) {
      obj.rdm0_ = obj.rdm0all_->at(jst, ist);
      obj.rdm1_ = obj.rdm1all_->at(jst, ist);
      obj.rdm2_ = obj.rdm2all_->at(jst, ist);
      obj.rdm3_ = obj.rdm3all_->at(jst, ist);
      obj.rdm4f_ = obj.rdm4fall_->at(jst, ist);
      if (obj.info_->rdm4_eval())
        obj.rdm4_ = obj.rdm4all_->at(jst, ist);
    };

    // Exact self-audit comparator for fast_density_deci == "check"
    auto compare_local_arrays = [](const double* a, const double* b, const size_t n,
                                   const char* label, const int istate,
                                   double& max_abs_out) {
      double ma = 0.0, mr = 0.0;
      for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
          std::ostringstream oss;
          oss << "FAST_DENSITY2_DIRECT4_CHECK FAILED (" << label << ", state=" << istate
              << "): non-finite value at index " << i;
          throw std::runtime_error(oss.str());
        }
        const double d = std::abs(a[i] - b[i]);
        const double r = std::abs(b[i]);
        if (d > ma) ma = d;
        if (r > mr) mr = r;
      }
      if (ma > max_abs_out) max_abs_out = ma;
      const double tol = 1.0e-12 * std::max<double>(1.0, mr);
      if (ma > tol) {
        std::ostringstream oss;
        oss << std::scientific << std::setprecision(3)
            << "FAST_DENSITY2_DIRECT4_CHECK FAILED (" << label << ", state=" << istate
            << "): max_abs=" << ma << " > tol=" << tol << " (max_ref=" << mr << ")";
        throw std::runtime_error(oss.str());
      }
    };
    auto compare_local_tensors = [&](const Tensor& a, const Tensor& b,
                                     const char* label, const int istate,
                                     double& max_abs_out) {
      const size_t na = a.storage_window().localsize();
      const size_t nb = b.storage_window().localsize();
      if (na != nb) {
        std::ostringstream oss;
        oss << "FAST_DENSITY2_DIRECT4_CHECK FAILED (" << label << ", state=" << istate
            << "): size mismatch " << na << " vs " << nb;
        throw std::runtime_error(oss.str());
      }
      compare_local_arrays(a.storage_window().local_data(), b.storage_window().local_data(),
                           na, label, istate, max_abs_out);
    };

    double chk_max_dd1 = 0.0, chk_max_dv1 = 0.0, chk_max_dd2 = 0.0, chk_max_dw4 = 0.0, chk_max_dDen1 = 0.0;
    vector<int> skipped_st(static_cast<size_t>(nstates), 0);
    vector<int> fused_vden_st(static_cast<size_t>(nstates), 0);

    auto eval_density_state = [&](MSCASPT2& obj, const int istate,
                                  shared_ptr<Tensor>& d1_out, shared_ptr<Tensor>& d2_out,
                                  shared_ptr<Tensor>& vd1_out) {
      obj.den1->zero();
      obj.den2->zero();
      shared_ptr<Tensor> resultv = (targetJ != targetI) ? obj.den1->clone() : nullptr;

      // Phase 1: off-diagonal jst != istate contributions (linear in rdm0..3, fused parallel combine)
      bool phase1_empty = false;
      {
        const double isheffJ = (*obj.heff_)(istate, targetJ);
        const double isheffI = (*obj.heff_)(istate, targetI);
        vector<pair<double, const Tensor*>> t0_h, t1_h, t2_h, t3_h;
        vector<pair<double, const Tensor*>> t0_v, t1_v, t2_v, t3_v;
        for (int jst = 0; jst != nstates; ++jst) {
          if (jst == istate) continue;
          const double jheffJ = (*obj.heff_)(jst, targetJ);
          const double jheffI = (*obj.heff_)(jst, targetI);
          const double ijhJI = (jheffJ * isheffI + jheffI * isheffJ) * 0.5;
          const double ijvJI = (jheffJ * isheffI - jheffI * isheffJ) * 0.5;
          if (ijhJI == 0.0 && (targetJ == targetI || ijvJI == 0.0)) continue;
          const Tensor* r0 = obj.rdm0all_->at(istate, jst).get();
          const Tensor* r1 = obj.rdm1all_->at(istate, jst).get();
          const Tensor* r2 = obj.rdm2all_->at(istate, jst).get();
          const Tensor* r3 = obj.rdm3all_->at(istate, jst).get();
          if (ijhJI != 0.0) {
            t0_h.emplace_back(ijhJI, r0);
            t1_h.emplace_back(ijhJI, r1);
            t2_h.emplace_back(ijhJI, r2);
            t3_h.emplace_back(ijhJI, r3);
          }
          if (targetJ != targetI && ijvJI != 0.0) {
            t0_v.emplace_back(ijvJI, r0);
            t1_v.emplace_back(ijvJI, r1);
            t2_v.emplace_back(ijvJI, r2);
            t3_v.emplace_back(ijvJI, r3);
          }
        }
        phase1_empty = t0_h.empty() && t0_v.empty();
        obj.l2 = obj.t2all_[istate]->at(istate);
        if (use_fast_dd) {
          shared_ptr<Tensor> den1_p1_fast = (fast_dd_check && need_den2 && !t0_h.empty()) ? obj.Den1->clone() : nullptr;
          if (!t0_h.empty() && !t0_v.empty()) {
            // Wave 6(a): single-pass fused symmetric den1 + antisymmetric vden1 for NACME
            auto mixed1 = obj.rdm1all_->at(istate, istate)->clone();
            auto mixed2 = obj.rdm2all_->at(istate, istate)->clone();
            auto vmixed1 = obj.rdm1all_->at(istate, istate)->clone();
            auto vmixed2 = obj.rdm2all_->at(istate, istate)->clone();
            fuse_linear_comb_local(*mixed1, t1_h);
            fuse_linear_comb_local(*mixed2, t2_h);
            fuse_linear_comb_local(*vmixed1, t1_v);
            fuse_linear_comb_local(*vmixed2, t2_v);
            ::bagel::SMITH::MSCASPT2::fast_dd::eval_density1_fast(
                *obj.den1, /*reset=*/false, mixed1.get(), mixed2.get(),
                *obj.l2, 0.0, nullptr, obj.closed_, obj.active_, obj.virt_,
                resultv.get(), /*reset_v=*/false, vmixed1.get(), vmixed2.get());
            fused_vden_st[static_cast<size_t>(istate)] = 1;
            if (need_den2) {
              auto mixed0 = obj.rdm0all_->at(istate, istate)->clone();
              auto mixed3 = obj.rdm3all_->at(istate, istate)->clone();
              fuse_linear_comb_local(*mixed0, t0_h);
              fuse_linear_comb_local(*mixed3, t3_h);
              ::bagel::SMITH::MSCASPT2::fast_dd::eval_density2_fast(
                  den1_p1_fast ? *den1_p1_fast : *obj.Den1, /*reset=*/false, /*include_caca=*/false,
                  /*shared_den1_output=*/(!den1_p1_fast && density_sched.outer_teams > 1),
                  mixed0.get(), mixed1.get(), mixed2.get(), mixed3.get(),
                  *obj.l2, 0.0, nullptr, obj.closed_, obj.active_, obj.virt_);
              if (den1_p1_fast) obj.Den1->ax_plus_y(1.0, den1_p1_fast);
            }
          } else {
            if (!t0_h.empty()) {
              auto mixed1 = obj.rdm1all_->at(istate, istate)->clone();
              auto mixed2 = obj.rdm2all_->at(istate, istate)->clone();
              fuse_linear_comb_local(*mixed1, t1_h);
              fuse_linear_comb_local(*mixed2, t2_h);
              ::bagel::SMITH::MSCASPT2::fast_dd::eval_density1_fast(
                  *obj.den1, /*reset=*/false, mixed1.get(), mixed2.get(),
                  *obj.l2, 0.0, nullptr, obj.closed_, obj.active_, obj.virt_);
              if (need_den2) {
                auto mixed0 = obj.rdm0all_->at(istate, istate)->clone();
                auto mixed3 = obj.rdm3all_->at(istate, istate)->clone();
                fuse_linear_comb_local(*mixed0, t0_h);
                fuse_linear_comb_local(*mixed3, t3_h);
                ::bagel::SMITH::MSCASPT2::fast_dd::eval_density2_fast(
                    den1_p1_fast ? *den1_p1_fast : *obj.Den1, /*reset=*/false, /*include_caca=*/false,
                    /*shared_den1_output=*/(!den1_p1_fast && density_sched.outer_teams > 1),
                    mixed0.get(), mixed1.get(), mixed2.get(), mixed3.get(),
                    *obj.l2, 0.0, nullptr, obj.closed_, obj.active_, obj.virt_);
                if (den1_p1_fast) obj.Den1->ax_plus_y(1.0, den1_p1_fast);
              }
            }
            if (!t0_v.empty()) {
              auto vmixed1 = obj.rdm1all_->at(istate, istate)->clone();
              auto vmixed2 = obj.rdm2all_->at(istate, istate)->clone();
              fuse_linear_comb_local(*vmixed1, t1_v);
              fuse_linear_comb_local(*vmixed2, t2_v);
              ::bagel::SMITH::MSCASPT2::fast_dd::eval_density1_fast(
                  *resultv, /*reset=*/false, vmixed1.get(), vmixed2.get(),
                  *obj.l2, 0.0, nullptr, obj.closed_, obj.active_, obj.virt_);
            }
          }
          if (fast_dd_check && (!t0_h.empty() || !t0_v.empty())) {
            if (!t0_h.empty()) {
              auto mixed0 = obj.rdm0all_->at(istate, istate)->clone();
              auto mixed1 = obj.rdm1all_->at(istate, istate)->clone();
              auto mixed2 = obj.rdm2all_->at(istate, istate)->clone();
              auto mixed3 = obj.rdm3all_->at(istate, istate)->clone();
              fuse_linear_comb_local(*mixed0, t0_h);
              fuse_linear_comb_local(*mixed1, t1_h);
              fuse_linear_comb_local(*mixed2, t2_h);
              fuse_linear_comb_local(*mixed3, t3_h);
              obj.rdm0_ = mixed0;
              obj.rdm1_ = mixed1;
              obj.rdm2_ = mixed2;
              obj.rdm3_ = mixed3;
              shared_ptr<Tensor> d1_ref = obj.den1->clone();
              swap(obj.den1, d1_ref);
              shared_ptr<Queue> q1 = obj.make_density1q(false, false);
              while (!q1->done()) q1->next_compute();
              swap(obj.den1, d1_ref);
              compare_local_tensors(*obj.den1, *d1_ref, "Phase1_den1", istate, chk_max_dd1);
              if (need_den2) {
                shared_ptr<Tensor> Den1_ref = obj.Den1->clone();
                swap(obj.Den1, Den1_ref);
                shared_ptr<Queue> q2 = obj.make_density2q(false, false);
                while (!q2->done()) q2->next_compute();
                swap(obj.Den1, Den1_ref);
                compare_local_tensors(*den1_p1_fast, *Den1_ref, "Phase1_Den1", istate, chk_max_dDen1);
              }
            }
            if (!t0_v.empty()) {
              auto vmixed0 = obj.rdm0all_->at(istate, istate)->clone();
              auto vmixed1 = obj.rdm1all_->at(istate, istate)->clone();
              auto vmixed2 = obj.rdm2all_->at(istate, istate)->clone();
              auto vmixed3 = obj.rdm3all_->at(istate, istate)->clone();
              fuse_linear_comb_local(*vmixed0, t0_v);
              fuse_linear_comb_local(*vmixed1, t1_v);
              fuse_linear_comb_local(*vmixed2, t2_v);
              fuse_linear_comb_local(*vmixed3, t3_v);
              obj.rdm0_ = vmixed0;
              obj.rdm1_ = vmixed1;
              obj.rdm2_ = vmixed2;
              obj.rdm3_ = vmixed3;
              shared_ptr<Tensor> vd1_ref = resultv->clone();
              swap(obj.den1, vd1_ref);
              shared_ptr<Queue> qv = obj.make_density1q(false, false);
              while (!qv->done()) qv->next_compute();
              swap(obj.den1, vd1_ref);
              compare_local_tensors(*resultv, *vd1_ref, "Phase1_vden1", istate, chk_max_dv1);
            }
          }
        } else {
          if (!t0_h.empty()) {
            auto mixed0 = obj.rdm0all_->at(istate, istate)->clone();
            auto mixed1 = obj.rdm1all_->at(istate, istate)->clone();
            auto mixed2 = obj.rdm2all_->at(istate, istate)->clone();
            auto mixed3 = obj.rdm3all_->at(istate, istate)->clone();
            fuse_linear_comb_local(*mixed0, t0_h);
            fuse_linear_comb_local(*mixed1, t1_h);
            fuse_linear_comb_local(*mixed2, t2_h);
            fuse_linear_comb_local(*mixed3, t3_h);
            obj.rdm0_ = mixed0;
            obj.rdm1_ = mixed1;
            obj.rdm2_ = mixed2;
            obj.rdm3_ = mixed3;
            shared_ptr<Queue> queue = obj.make_density1q(false, false);
            while (!queue->done())
              queue->next_compute();
            if (need_den2) {
              shared_ptr<Queue> queue2 = obj.make_density2q(false, false);
              while (!queue2->done())
                queue2->next_compute();
            }
          }
          if (!t0_v.empty()) {
            auto vmixed0 = obj.rdm0all_->at(istate, istate)->clone();
            auto vmixed1 = obj.rdm1all_->at(istate, istate)->clone();
            auto vmixed2 = obj.rdm2all_->at(istate, istate)->clone();
            auto vmixed3 = obj.rdm3all_->at(istate, istate)->clone();
            fuse_linear_comb_local(*vmixed0, t0_v);
            fuse_linear_comb_local(*vmixed1, t1_v);
            fuse_linear_comb_local(*vmixed2, t2_v);
            fuse_linear_comb_local(*vmixed3, t3_v);
            obj.rdm0_ = vmixed0;
            obj.rdm1_ = vmixed1;
            obj.rdm2_ = vmixed2;
            obj.rdm3_ = vmixed3;
            swap(obj.den1, resultv);
            shared_ptr<Queue> queue = obj.make_density1q(false, false);
            while (!queue->done())
              queue->next_compute();
            swap(obj.den1, resultv);
          }
        }
      }

      // Phase 2 & Phase 3: diagonal (istate, istate) second-order & first-order densities
      set_rdm_nobarrier(obj, istate, istate);
      const double w_s = (*obj.heff_)(istate, targetJ) * (*obj.heff_)(istate, targetI);
      const auto& l_diag = obj.lall_[istate]->at(istate);
      const auto& t_diag = obj.t2all_[istate]->at(istate);

      // Wave 6(c): exact spectator zero-weight skip when Phase 1 is empty, w_s == 0, and l_diag == 0
      const bool skip_p23 =
          use_fast_dd && phase1_empty && (w_s == 0.0) &&
          ::bagel::SMITH::MSCASPT2::fast_dd::tensor_is_all_zero_local(*l_diag);
      if (skip_p23) {
        skipped_st[static_cast<size_t>(istate)] = 1;
        if (keep_l_half_for_deci)
          l_half_shared[static_cast<size_t>(istate)] = l_diag;
      }

      shared_ptr<Tensor> l2_work;
      if (!skip_p23) {
        // Phase 2: diagonal (istate, istate) second-order density (den2 / direct4)
        if (use_fast_p2) {
          const double alpha_p2 = obj.info_->orthogonal_basis() ? w_s : 0.0;
          ::bagel::SMITH::MSCASPT2::fast_dd::eval_density2_direct4_fast(
              *obj.den2, /*reset=*/true, four_weights[istate].get(),
              obj.rdm0_.get(), obj.rdm1_.get(), obj.rdm2_.get(), obj.rdm3_.get(),
              *t_diag, *l_diag, alpha_p2, t_diag.get(),
              obj.closed_, obj.active_, obj.virt_, /*include_caca=*/!zero_aibj);
        } else {
          if (obj.info_->orthogonal_basis() && w_s != 0.0) {
            l2_work = make_linear_comb_local(l_diag, w_s, t_diag);
          } else {
            l2_work = l_diag;
          }
          obj.l2 = l2_work;
          obj.t2 = t_diag;
          shared_ptr<Queue> queue = direct4
              ? obj.make_densityq_direct4(true, true, four_weights[istate])
              : obj.make_densityq(true, true);
          while (!queue->done())
            queue->next_compute();
        }
      }

      // Phase 2 exact check against legacy make_densityq_direct4 (also audits skip_p23!)
      if (fast_dd_check && (use_fast_p2 || skip_p23)) {
        shared_ptr<Tensor> l2_ref =
            (obj.info_->orthogonal_basis() && w_s != 0.0) ? make_linear_comb_local(l_diag, w_s, t_diag) : l_diag;
        shared_ptr<Tensor> den2_ref = obj.den2->clone();
        shared_ptr<RDM<3>> w4_ref = direct4 ? make_shared<RDM<3>>(obj.info_->nact()) : nullptr;
        obj.l2 = l2_ref;
        obj.t2 = t_diag;
        swap(obj.den2, den2_ref);
        shared_ptr<Queue> qref = direct4
            ? obj.make_densityq_direct4(true, true, w4_ref)
            : obj.make_densityq(true, true);
        while (!qref->done()) qref->next_compute();
        swap(obj.den2, den2_ref);
        obj.l2.reset();
        obj.t2.reset();
        compare_local_tensors(*obj.den2, *den2_ref, "Phase2_den2", istate, chk_max_dd2);
        if (direct4) {
          compare_local_arrays(four_weights[istate]->data(), w4_ref->data(),
                               four_weights[istate]->size(), "Phase2_four_weights", istate, chk_max_dw4);
        }
      }

      // Phase 3: diagonal (istate, istate) first-order lambda + folded T contribution
      if (use_fast_dd) {
        const double alpha_p3 = obj.info_->orthogonal_basis() ? (2.0 * w_s) : w_s;
        shared_ptr<Tensor> den1_p3_fast = fast_dd_check ? obj.den1->clone() : nullptr;
        shared_ptr<Tensor> Den1_p3_fast = (fast_dd_check && need_den2) ? obj.Den1->clone() : nullptr;
        if (!skip_p23) {
          ::bagel::SMITH::MSCASPT2::fast_dd::eval_density1_fast(
              den1_p3_fast ? *den1_p3_fast : *obj.den1, /*reset=*/false,
              obj.rdm1_.get(), obj.rdm2_.get(),
              *l_diag, alpha_p3, t_diag.get(), obj.closed_, obj.active_, obj.virt_);
          if (den1_p3_fast) obj.den1->ax_plus_y(1.0, den1_p3_fast);
          if (need_den2) {
            ::bagel::SMITH::MSCASPT2::fast_dd::eval_density2_fast(
                Den1_p3_fast ? *Den1_p3_fast : *obj.Den1, /*reset=*/false,
                /*include_caca=*/(!use_direct_aibj && !zero_aibj),
                /*shared_den1_output=*/(!Den1_p3_fast && density_sched.outer_teams > 1),
                obj.rdm0_.get(), obj.rdm1_.get(), obj.rdm2_.get(), obj.rdm3_.get(),
                *l_diag, alpha_p3, t_diag.get(), obj.closed_, obj.active_, obj.virt_);
            if (Den1_p3_fast) obj.Den1->ax_plus_y(1.0, Den1_p3_fast);
          }
          if (keep_l_half_for_deci)
            l_half_shared[static_cast<size_t>(istate)] = std::move(l2_work);
        }
        if (fast_dd_check) {
          shared_ptr<Tensor> l2_p3_ref =
              (alpha_p3 != 0.0) ? make_linear_comb_local(l_diag, alpha_p3, t_diag) : l_diag;
          shared_ptr<Tensor> d1_ref = obj.den1->clone();
          obj.l2 = l2_p3_ref;
          swap(obj.den1, d1_ref);
          shared_ptr<Queue> q1 = obj.make_density1q(false, true);
          while (!q1->done()) q1->next_compute();
          swap(obj.den1, d1_ref);
          compare_local_tensors(*den1_p3_fast, *d1_ref, "Phase3_den1", istate, chk_max_dd1);
          if (need_den2) {
            shared_ptr<Tensor> Den1_ref = obj.Den1->clone();
            swap(obj.Den1, Den1_ref);
            shared_ptr<Queue> q2 = obj.make_density2q(false, /*diagonal=*/!use_direct_aibj);
            while (!q2->done()) q2->next_compute();
            swap(obj.Den1, Den1_ref);
            compare_local_tensors(*Den1_p3_fast, *Den1_ref, "Phase3_Den1", istate, chk_max_dDen1);
          }
          obj.l2.reset();
        }
      } else {
        // Reuse l2_work in-place when orthogonal_basis() && w_s != 0 to avoid a second full copy.
        if (obj.info_->orthogonal_basis()) {
          if (w_s != 0.0)
            ax_plus_y_local(*l2_work, w_s, *t_diag);
        } else if (w_s != 0.0) {
          l2_work = make_linear_comb_local(l_diag, w_s, t_diag);
        }
        obj.l2 = l2_work;
        {
          shared_ptr<Queue> queue = obj.make_density1q(false, true);
          while (!queue->done())
            queue->next_compute();
        }
        if (need_den2) {
          shared_ptr<Queue> queue2 = obj.make_density2q(false, /*diagonal=*/!use_direct_aibj);
          while (!queue2->done())
            queue2->next_compute();
        }
      }

      l2_work.reset();
      obj.l2.reset();
      obj.t2.reset();

      d1_out = obj.den1->copy();
      d2_out = obj.den2->copy();
      if (resultv)
        vd1_out = std::move(resultv);
    };

    vector<shared_ptr<Tensor>> den1_st(nstates), den2_st(nstates), vden1_st(nstates);
    if (density_sched.outer_teams > 1) {
      ::bagel::thread_budget::ScopedNestedBudget nested(density_sched.outer_teams, density_sched.inner_threads);
      ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
      #pragma omp parallel num_threads(density_sched.outer_teams) proc_bind(spread)
#endif
      {
        ::bagel::thread_budget::ScopedWorkerBudget wb(density_sched.inner_threads);
        unique_ptr<MSCASPT2> worker;
        exc.run([&]() {
          worker.reset(new MSCASPT2(*this, StateWorkerTag{}));
          worker->den1 = den1->clone();
          worker->den2 = den2->clone();
          worker->Den1 = Den1;
        });
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (int istate = 0; istate < nstates; ++istate) {
          if (exc.has_exception() || !worker) continue;
          exc.run([&]() {
            eval_density_state(*worker, istate, den1_st[istate], den2_st[istate], vden1_st[istate]);
          });
        }
      }
      exc.rethrow_if_any();
    } else {
      for (int istate = 0; istate < nstates; ++istate)
        eval_density_state(*this, istate, den1_st[istate], den2_st[istate], vden1_st[istate]);
    }

    if (fast_dd_check) {
      std::ostringstream chk_oss;
      chk_oss << "FAST_DENSITY2_DIRECT4_CHECK states=" << nstates
              << std::scientific << std::setprecision(3)
              << " max_dd1=" << chk_max_dd1
              << " max_dv1=" << chk_max_dv1
              << " max_dd2=" << chk_max_dd2
              << " max_dw4=" << chk_max_dw4
              << " max_dDen1=" << chk_max_dDen1
              << " PASS";
      cout << chk_oss.str() << endl;
    }

    // Deterministic state-order reduction
    den1->zero();
    den2->zero();
    shared_ptr<Tensor> vden_acc = den1->clone();
    int n_skipped = 0, n_fused_v = 0;
    for (int s = 0; s < nstates; ++s) {
      n_skipped += skipped_st[static_cast<size_t>(s)];
      n_fused_v += fused_vden_st[static_cast<size_t>(s)];
      den1->ax_plus_y(1.0, den1_st[s]);
      den2->ax_plus_y(1.0, den2_st[s]);
      if (vden1_st[s])
        vden_acc->ax_plus_y(1.0, vden1_st[s]);
    }
    den1_ = den1->matrix();
    den2_ = den2->matrix();
    vden1_ = vden_acc->matrix();

    if (use_direct_aibj) {
      vector<double> alpha(nstates, 0.0);
      const double mult = info_->orthogonal_basis() ? 2.0 : 1.0;
      for (int s = 0; s < nstates; ++s)
        alpha[s] = mult * (*heff_)(s, targetJ) * (*heff_)(s, targetI);
      accumulate_den1_aibj_direct(*Den1, closed_, virt_, lall_, t2all_, alpha);
    }
    if (need_den2)
      Den1_ = Den1;

    cout << "MSCASPT2_BATCH_DENSITY12 states=" << nstates
         << " teams=" << density_sched.outer_teams << "x" << density_sched.inner_threads
         << " direct_aibj=" << (use_direct_aibj ? 1 : 0)
         << " fast_dd=" << (use_fast_dd ? 1 : 0)
         << " fast_p2=" << (use_fast_p2 ? 1 : 0)
         << (n_fused_v > 0 ? " fused_vden1=1" : "")
         << (n_skipped > 0 ? (" spectator_skip=" + std::to_string(n_skipped)) : "")
         << (targetJ == targetI ? "" : " offdiag_vden1=1") << endl;
  } else {
    shared_ptr<Tensor> result = den1->clone();
    shared_ptr<Tensor> resultv = den1->clone();
    shared_ptr<Tensor> result2 = need_den2 ? Den1->clone() : nullptr;
    for (int jst = 0; jst != nstates; ++jst) { // bra
      const double jheffJ = (*heff_)(jst, targetJ);
      const double jheffI = (*heff_)(jst, targetI);
      for (int ist = 0; ist != nstates; ++ist) { // ket
        if (info_->nact())
          set_rdm(jst, ist);
        for (int istate = 0; istate != nstates; ++istate) { // state of T
          if (info_->sssr() && ist != istate)
            continue;
          const double isheffJ = (*heff_)(istate, targetJ);
          const double isheffI = (*heff_)(istate, targetI);
          const double ijhJI = (jheffJ*isheffI + jheffI*isheffJ) * 0.5;
          const double ijvJI = (jheffJ*isheffI - jheffI*isheffJ) * 0.5;
          l2 = t2all_[istate]->at(ist); // careful

          shared_ptr<Queue> queue = make_density1q(true, ist == jst);
          while (!queue->done())
            queue->next_compute();
          result->ax_plus_y(ijhJI, den1);
          if (targetJ != targetI)
            resultv->ax_plus_y(ijvJI, den1);

          if (need_den2) {
            shared_ptr<Queue> queue2 = make_density2q(true, ist == jst);
            while (!queue2->done())
              queue2->next_compute();
            result2->ax_plus_y(ijhJI, Den1);
          }
        }
      }
    }
    den1_ = result->matrix();
    vden1_ = resultv->matrix();
    Den1_ = result2;

    // second-order contribution from the lambda terms
    {
      den2->zero();
      shared_ptr<Tensor> result2d = den2->clone();
      result2d->zero();

      for (int jst = 0; jst != nstates; ++jst) { // bra
        for (int ist = 0; ist != nstates; ++ist) { // ket
          if (info_->nact())
            set_rdm(jst, ist);
          for (int istate = 0; istate != nstates; ++istate) { // state of T
            if (info_->sssr() && (jst != istate || ist != istate))
              continue;
            if (info_->orthogonal_basis()) {
              const double ijhJI = (*heff_)(istate, targetJ) * (*heff_)(istate, targetI);
              l2 = lall_[istate]->at(ist)->copy();
              l2->ax_plus_y(ijhJI, t2all_[istate]->at(ist));
            } else {
              l2 = lall_[istate]->at(ist);
            }
            t2 = t2all_[istate]->at(jst);
            shared_ptr<Queue> queue = direct4
                ? make_densityq_direct4(true, ist == jst, four_weights[istate])
                : make_densityq(true, ist == jst);
            while (!queue->done())
              queue->next_compute();
            result2d->ax_plus_y(1.0, den2);
          }
        }
      }
      den2_ = result2d->matrix();
    }

    // first-order contribution from the lambda terms
    {
      den1->zero();
      if (need_den2)
        Den1->zero();
      for (int jst = 0; jst != nstates; ++jst) { // bra
        const double jheffJ = (*heff_)(jst, targetJ);
        const double jheffI = (*heff_)(jst, targetI);
        const double nnhJI = (jheffJ*jheffI + jheffI*jheffJ) * 0.5;
        for (int ist = 0; ist != nstates; ++ist) { // ket
          if (info_->sssr() && jst != ist)
            continue;
          if (info_->nact())
            set_rdm(jst, ist);

          if (info_->orthogonal_basis()) {
            l2 = lall_[jst]->at(ist)->copy();
            l2->ax_plus_y(nnhJI, t2all_[jst]->at(ist));
          } else {
            l2 = lall_[jst]->at(ist);
          }
          shared_ptr<Queue> queue = make_density1q(false, ist == jst);
          while (!queue->done())
            queue->next_compute();

          if (need_den2) {
            shared_ptr<Queue> queue2 = make_density2q(false, ist == jst);
            while (!queue2->done())
              queue2->next_compute();
          }
        }
      }
      den1_->ax_plus_y(1.0, den1->matrix());
      if (need_den2)
        Den1_->ax_plus_y(1.0, Den1);
    }
  }

  // because of the convention...
  den1_->scale(0.5);
  if (need_den2)
    scale_local(*Den1_, 0.5);
  timer.tick_print("Correlated density matrix evaluation");

  // Wave 2 Zero-aibj Pass 3: single RI-streamed sweep for all aibj density,
  // dshift, deci, tl_norm, and Fused-Y fullks_aibj contributions.
  AibjPass3Result pass3_res;
  if (zero_aibj) {
    pass3_res = eval_aibj_pass3_target(
        *bcv_store, info_, heff_, e0all_, *f1_, denom_,
        t_orthogonal_, l_orthogonal_, t2all_, lall_,
        rdm0all_, rdm1all_, rdm2all_, rdm3all_,
        closed_, active_, virt_, nstates, targetJ, targetI,
        need_den2, /*need_deci=*/(!nocider && info_->nact() > 0));
    tl_norm_aibj_ = std::move(pass3_res.tl_norm_aibj);
    const size_t nmo_p3 = static_cast<size_t>(den2_->ndim());
    if (pass3_res.den2_add.size() == nmo_p3 * nmo_p3) {
      blas::ax_plus_y_n(1.0, pass3_res.den2_add.data(), nmo_p3 * nmo_p3, den2_->data());
      std::vector<double>().swap(pass3_res.den2_add);
    }
    if (pass3_res.dshift_diag.size() == nmo_p3) {
      for (size_t p = 0; p < nmo_p3; ++p)
        den2_->element(p, p) += pass3_res.dshift_diag[p];
      std::vector<double>().swap(pass3_res.dshift_diag);
    }
    if (need_den2 && Den1_ && pass3_res.fullks_aibj) {
      if (auto* sden1 = dynamic_cast<AibjStreamDen1Tensor*>(Den1_.get())) {
        std::vector<size_t> voffs(bcv_store->nvirt_blocks(), 0);
        for (size_t vb = 0; vb < bcv_store->nvirt_blocks(); ++vb)
          voffs[vb] = bcv_store->vblock_offset(vb);
        sden1->set_fullks_aibj(
            bcv_store->naux(), bcv_store->closed_blocks(), bcv_store->virt_blocks(),
            std::move(voffs), std::move(pass3_res.fullks_aibj));
      }
    }
    timer.tick_print("Zero-aibj Pass 3 (fused den2/deci/dshift/Y)");
  }

  ScopedFactoredDeci factored_deci_guard;
  if (!nocider && info_->nact()) {
    struct CachedDeci {
      shared_ptr<Tensor> d0, d1, d2, d3, d4;
    };
    auto init_deci_worker = [&](MSCASPT2& worker, const bool need_cit) {
      if (info_->nact() && den0ci) {
        worker.den0ci  = den0ci->clone();
        worker.den1ci  = den1ci->clone();
        worker.den2ci  = den2ci->clone();
        worker.den3ci  = den3ci->clone();
        worker.den4ci  = den4ci->clone();
        if (need_cit) {
          worker.den0cit = den0cit->clone();
          worker.den1cit = den1cit->clone();
          worker.den2cit = den2cit->clone();
          worker.den3cit = den3cit->clone();
          worker.den4cit = den4cit->clone();
        }
      }
    };

    const bool v2_window_local = ::bagel::smith_opt::tensor_window_is_local(v2_);
    const bool deci_windows_local =
        ::bagel::smith_opt::tensor_window_is_local(h1_) &&
        ::bagel::smith_opt::tensor_window_is_local(f1_) &&
        ::bagel::smith_opt::tensor_window_is_local(den0ci) &&
        ::bagel::smith_opt::tensor_window_is_local(den1ci) &&
        ::bagel::smith_opt::tensor_window_is_local(den2ci) &&
        ::bagel::smith_opt::tensor_window_is_local(den3ci) &&
        ::bagel::smith_opt::tensor_window_is_local(den4ci) &&
        ::bagel::smith_opt::tensor_window_is_local(den0cit) &&
        ::bagel::smith_opt::tensor_window_is_local(den1cit) &&
        ::bagel::smith_opt::tensor_window_is_local(den2cit) &&
        ::bagel::smith_opt::tensor_window_is_local(den3cit) &&
        ::bagel::smith_opt::tensor_window_is_local(den4cit) &&
        ::bagel::smith_opt::multitensor_vec_windows_are_local(t2all_) &&
        ::bagel::smith_opt::multitensor_vec_windows_are_local(lall_);

    const size_t nact = info_->nact();
    const size_t n2 = nact * nact, n4 = n2 * n2, n6 = n4 * n2;
    const size_t one_d3_bytes = (1 + n2 + n4 + n6) * sizeof(double);
    const size_t one_dq_bytes = (1 + n2 + n4 + 2 * n6) * sizeof(double);
    constexpr size_t max_cache_bytes = 512ull * 1024ull * 1024ull;

    // Exact Hermitian-adjoint reduction for SS-SR:
    //   deci4q(X) == A(deci3q(X))
    //   Q(L + 2*a*T, T) + Q(T, L) == Q(L + a*T, T) + A(Q(L + a*T, T))
    // cuts deci SMITH queues by 2.0x; factored O(N) handoff eliminates all N(N-1)
    // off-diagonal den0..4ciall RMA tensors and cuts CI_contr FLOPs by 2.7x-4.0x.
    const bool use_deci_adjoint =
        batch_queues && info_->sssr() && (mpi__->size() == 1) && deci_windows_local;
    // The cache ceiling controls reuse across targets. Crossing it must not
    // replace the O(N) handoff with N^2 dense derivative tensors.
    const bool use_factored_sssr = use_deci_adjoint && (nstates >= 2);

    const bool can_deci_par =
        ::bagel::smith_opt::can_parallel_smith_states(opt_cfg, deci_windows_local, nstates) &&
        info_->sssr();
    const size_t t2_bytes = (t2all_.empty() || !t2all_[0]->at(0)) ? 0 : t2all_[0]->at(0)->size_alloc() * sizeof(double);
    const size_t den4_bytes = den4ci ? den4ci->size_alloc() * sizeof(double) : 0;
    // For large amplitude tensors (> 64 MiB total across states), evaluate make_deciq(L_m + a*T_m, T_m)
    // via its exact bilinear split make_deciq(L_m, T_m) + a * make_deciq(T_m, T_m) (caching Q(T_m, T_m)
    // across targets) instead of materializing full-size l_half copies per state worker.
    const bool avoid_l_half_copy =
        use_deci_adjoint && info_->orthogonal_basis() &&
        (static_cast<size_t>(nstates) * t2_bytes > 64ull * 1024ull * 1024ull);
    const size_t deci_worker_bytes = use_deci_adjoint
        ? (avoid_l_half_copy
            ? std::max<size_t>(64ull * 1024 * 1024, 8 * den4_bytes)
            : std::max<size_t>(64ull * 1024 * 1024, 2 * t2_bytes + 8 * den4_bytes))
        : std::max<size_t>(64ull * 1024 * 1024, 3 * t2_bytes + 12 * den4_bytes);
    const size_t deci_extra_reserved = use_factored_sssr
        ? (static_cast<size_t>(nstates) * 3 * den4_bytes)
        : (static_cast<size_t>(nstates) * static_cast<size_t>(nstates) * 3 * den4_bytes);
    const size_t deci_budget_bytes = ::bagel::smith_opt::state_memory_budget_bytes(
        opt_cfg, ::bagel::smith_opt::StateMemoryPhase::Deci, deci_worker_bytes, deci_extra_reserved);
    const auto deci_sched = can_deci_par
        ? ::bagel::thread_budget::choose_state_schedule(
              nstates, ::bagel::thread_budget::total_threads(),
              deci_worker_bytes, deci_budget_bytes,
              opt_cfg.state_teams, opt_cfg.state_inner_threads)
        : ::bagel::thread_budget::StateSchedule{1, ::bagel::thread_budget::total_threads()};
    if (deci_sched.outer_teams > 1 && opt_cfg.state_check) {
      if ((f1_ && !f1_->storage_window().is_local_storage()) ||
          (v2_window_local && v2_ && !v2_->storage_window().is_local_storage()))
        throw std::runtime_error("state_check failed: f1_/v2_ not local_rma before deci state-parallel");
    }

    if (use_deci_adjoint) {
      const bool use_fast_deci = opt_cfg.fast_density_deci && (mpi__->size() == 1) && deci_windows_local;
      const bool use_fast_deci3 = use_fast_deci && v2_window_local;
      const bool can_cross_target_cache = (static_cast<size_t>(nstates) * one_d3_bytes <= max_cache_bytes);
      const bool can_cache_tt = (static_cast<size_t>(nstates) * one_dq_bytes <= max_cache_bytes);
      shared_ptr<const DeciTCachePayload> cached_t;
      if (can_cross_target_cache)
        cached_t = DeciTCache::instance().lookup(info_, v2_, h1_, f1_, t2all_, nstates, nact);
      shared_ptr<const DeciTTCachePayload> cached_tt;
      if (can_cache_tt)
        cached_tt = DeciTTCache::instance().lookup(info_, f1_, t2all_, nstates, nact);

      shared_ptr<vector<FlatDeci3>> built_d3;
      const vector<FlatDeci3>* cached_d3_ptr = nullptr;
      if (cached_t) {
        if (zero_aibj && !cached_t->has_caca_d0 && cached_t->deci3_rdm) {
          built_d3 = make_shared<vector<FlatDeci3>>(*cached_t->deci3_rdm);
          for (int m = 0; m < nstates && static_cast<size_t>(m) < pass3_res.deci3_d0_T.size(); ++m)
            (*built_d3)[m].d0 += pass3_res.deci3_d0_T[static_cast<size_t>(m)];
          cached_t.reset();
          cached_d3_ptr = built_d3.get();
        } else {
          cached_d3_ptr = cached_t->deci3_rdm.get();
        }
      } else {
        built_d3 = make_shared<vector<FlatDeci3>>(nstates);
      }
      vector<FlatDeciQ> built_tt(static_cast<size_t>(nstates));
      const vector<FlatDeciQ>* cached_tt_ptr = cached_tt ? &cached_tt->entries : nullptr;

      auto factored = make_shared<FactoredSSSRDeci>();
      factored->nstates = nstates;
      factored->nact = nact;
      factored->targetJ = targetJ;
      factored->targetI = targetI;
      factored->c_nm.resize(static_cast<size_t>(nstates) * static_cast<size_t>(nstates));
      factored->h_J.resize(nstates);
      factored->h_I.resize(nstates);
      for (int m = 0; m < nstates; ++m) {
        factored->h_J[m] = (*heff_)(m, targetJ);
        factored->h_I[m] = (*heff_)(m, targetI);
      }
      for (int n = 0; n < nstates; ++n)
        for (int m = 0; m < nstates; ++m)
          factored->c_nm[static_cast<size_t>(n) * nstates + m] =
              0.5 * (factored->h_J[n] * factored->h_I[m] + factored->h_I[n] * factored->h_J[m]);
      factored->info_key = info_;
      factored->v2_key = v2_;
      factored->h1_key = h1_;
      factored->f1_key = f1_;
      factored->t2_keys.resize(nstates);
      for (int k = 0; k < nstates; ++k) factored->t2_keys[k] = t2all_[k]->at(k);
      factored->delta_d0.assign(nstates, 0.0);
      factored->delta_d1.resize(nstates);
      factored->delta_d2.resize(nstates);
      factored->delta_d3.resize(nstates);
      factored->delta_d4.resize(nstates);

      const double den4factor = 1.0 / static_cast<double>(active_.nblock() * active_.nblock());

      // Single fused per-state worker: computes deci3(T_m) on cache miss AND diagonal Delta_m
      // with exact Hermitian-adjoint symmetry (2.0x fewer SMITH queues) and zero-temp fast_dd.
      auto eval_sssr_state = [&](MSCASPT2& obj, const int m) {
        const auto& t_diag = obj.t2all_[m]->at(m);
        const auto& l_diag = obj.lall_[m]->at(m);
        const FlatDeci3* d3_m_ptr = nullptr;
        if (cached_d3_ptr) {
          d3_m_ptr = &(*cached_d3_ptr)[m];
        } else {
          if (use_fast_deci3) {
            ::bagel::SMITH::MSCASPT2::fast_dd::eval_deci3_fast(
                *obj.v2_, *obj.h1_, *t_diag, 0.0, nullptr,
                obj.closed_, obj.active_, obj.virt_, /*include_caca=*/!zero_aibj, (*built_d3)[m]);
            if (zero_aibj && static_cast<size_t>(m) < pass3_res.deci3_d0_T.size())
              (*built_d3)[m].d0 += pass3_res.deci3_d0_T[static_cast<size_t>(m)];
          } else {
            obj.l2 = t_diag;
            auto dec3 = obj.make_deci3q(/*zero=*/true);
            while (!dec3->done())
              dec3->next_compute();
            (*built_d3)[m] = capture_flat_deci3_local(*obj.den0ci, *obj.den1ci, *obj.den2ci, *obj.den3ci, nact);
          }
          d3_m_ptr = &(*built_d3)[m];
        }

        double d0 = 0.0;
        vector<double> d1(n2, 0.0), d2(n4, 0.0), d3(n6, 0.0), d4(n6, 0.0);
        const double mmhJI = factored->h_J[m] * factored->h_I[m];

        // When not factoring off-diagonals (e.g., nstates == 1), fold the (m, m) c_mm*(D3+D4) directly.
        if (!use_factored_sssr && mmhJI != 0.0)
          add_sym_flat_d3(mmhJI, *d3_m_ptr, nact, d0, d1, d2, d3);
        if (obj.info_->orthogonal_basis() && mmhJI != 0.0)
          add_sym_flat_d3(mmhJI, *d3_m_ptr, nact, d0, d1, d2, d3);

        // Real-shift extra term (only when !shift_imag)
        if (!obj.info_->shift_imag() && mmhJI != 0.0) {
          if (use_fast_deci) {
            FlatDeci3 r_d2;
            ::bagel::SMITH::MSCASPT2::fast_dd::eval_deci2_fast(
                *t_diag, *t_diag, 0.0, nullptr, 2.0 * obj.info_->shift(),
                obj.closed_, obj.active_, obj.virt_, /*include_caca=*/true, r_d2);
            d0 += mmhJI * r_d2.d0;
            add_scaled_flat_vec(d1, mmhJI, r_d2.d1);
            add_scaled_flat_vec(d2, mmhJI, r_d2.d2);
            add_scaled_flat_vec(d3, mmhJI, r_d2.d3);
          } else {
            obj.e0_ = 2.0 * obj.info_->shift();
            obj.l2 = t_diag;
            obj.t2 = t_diag;
            auto dec2 = obj.make_deci2q(/*zero=*/true);
            while (!dec2->done())
              dec2->next_compute();
            d0 += mmhJI * unpack_rank0_local(*obj.den0ci);
            vector<double> r1, r2, r3;
            unpack_rank2_local(*obj.den1ci, nact, r1);
            unpack_rank4_local(*obj.den2ci, nact, r2);
            unpack_rank6_local(*obj.den3ci, nact, r3);
            add_scaled_flat_vec(d1, mmhJI, r1);
            add_scaled_flat_vec(d2, mmhJI, r2);
            add_scaled_flat_vec(d3, mmhJI, r3);
          }
        }

        auto get_deciq_tt = [&](MSCASPT2& wobj, const int st_m, const shared_ptr<Tensor>& td) -> const FlatDeciQ& {
          const size_t idx_m = static_cast<size_t>(st_m);
          if (cached_tt_ptr && idx_m < cached_tt_ptr->size() && (*cached_tt_ptr)[idx_m].valid)
            return (*cached_tt_ptr)[idx_m];
          FlatDeciQ& slot = built_tt[idx_m];
          if (!slot.valid) {
            wobj.l2 = td;
            wobj.t2 = td;
            auto dec_tt = wobj.make_deciq(/*zero=*/true);
            while (!dec_tt->done())
              dec_tt->next_compute();
            wobj.l2.reset();
            wobj.t2.reset();
            slot.d0 = unpack_rank0_local(*wobj.den0ci);
            unpack_rank2_local(*wobj.den1ci, nact, slot.d1);
            unpack_rank4_local(*wobj.den2ci, nact, slot.d2);
            unpack_rank6_local(*wobj.den3ci, nact, slot.d3);
            unpack_rank6_local(*wobj.den4ci, nact, slot.d4);
            slot.valid = true;
          }
          return slot;
        };

        const bool l_is_zero = (l_diag->norm() == 0.0);
        obj.e0_ = obj.info_->shift_imag() ? obj.e0all_[m] : (obj.e0all_[m] - obj.info_->shift());
        if (!l_is_zero) {
          // Single-pass Hermitian-adjoint accumulation:
          //   Z = deci3q(L_m) + deciq(L_m + a*T_m, T_m) + deci2q(L_m + a*T_m, T_m)
          //   Z + A(Z) == [deci3q(L_m) + deci4q(L_m)] + [Q(L_m + 2*a*T_m, T_m) + Q(T_m, L_m)]
          const bool have_shared_l_half =
              (static_cast<size_t>(m) < l_half_shared.size() && l_half_shared[static_cast<size_t>(m)]);
          const bool split_l_half =
              avoid_l_half_copy && !have_shared_l_half && obj.info_->orthogonal_basis() && (mmhJI != 0.0);
          shared_ptr<Tensor> l_half;
          if (have_shared_l_half) {
            l_half = l_half_shared[static_cast<size_t>(m)];
          } else if (!split_l_half && obj.info_->orthogonal_basis() && mmhJI != 0.0) {
            l_half = make_linear_comb_local(l_diag, mmhJI, t_diag);
          } else {
            l_half = l_diag;
          }

          double z0 = 0.0;
          vector<double> z1, z2, z3, z4;
          if (use_fast_deci) {
            obj.l2 = l_half;
            obj.t2 = t_diag;
            auto dec = obj.make_deciq(/*zero=*/true);
            while (!dec->done())
              dec->next_compute();
            l_half.reset();
            obj.l2.reset();
            obj.t2.reset();

            z0 = unpack_rank0_local(*obj.den0ci);
            unpack_rank2_local(*obj.den1ci, nact, z1);
            unpack_rank4_local(*obj.den2ci, nact, z2);
            unpack_rank6_local(*obj.den3ci, nact, z3);
            unpack_rank6_local(*obj.den4ci, nact, z4);

            if (split_l_half) {
              const FlatDeciQ& qtt = get_deciq_tt(obj, m, t_diag);
              z0 += mmhJI * qtt.d0;
              add_scaled_flat_vec(z1, mmhJI, qtt.d1);
              add_scaled_flat_vec(z2, mmhJI, qtt.d2);
              add_scaled_flat_vec(z3, mmhJI, qtt.d3);
              add_scaled_flat_vec(z4, mmhJI, qtt.d4);
            }

            FlatDeci3 z_d3;
            if (use_fast_deci3) {
              ::bagel::SMITH::MSCASPT2::fast_dd::eval_deci3_fast(
                  *obj.v2_, *obj.h1_, *l_diag, 0.0, nullptr,
                  obj.closed_, obj.active_, obj.virt_, /*include_caca=*/!zero_aibj, z_d3);
            } else {
              obj.l2 = l_diag;
              auto dec3 = obj.make_deci3q(/*zero=*/true);
              while (!dec3->done())
                dec3->next_compute();
              obj.l2.reset();
              z_d3 = capture_flat_deci3_local(*obj.den0ci, *obj.den1ci, *obj.den2ci, *obj.den3ci, nact);
            }
            z0 += z_d3.d0;
            add_scaled_flat_vec(z1, 1.0, z_d3.d1);
            add_scaled_flat_vec(z2, 1.0, z_d3.d2);
            add_scaled_flat_vec(z3, 1.0, z_d3.d3);

            FlatDeci3 z_d2;
            const double alpha_d2 = obj.info_->orthogonal_basis() ? mmhJI : 0.0;
            ::bagel::SMITH::MSCASPT2::fast_dd::eval_deci2_fast(
                *t_diag, *l_diag, alpha_d2, t_diag.get(), obj.e0_,
                obj.closed_, obj.active_, obj.virt_, /*include_caca=*/!zero_aibj, z_d2);
            z0 += z_d2.d0;
            add_scaled_flat_vec(z1, 1.0, z_d2.d1);
            add_scaled_flat_vec(z2, 1.0, z_d2.d2);
            add_scaled_flat_vec(z3, 1.0, z_d2.d3);
          } else {
            obj.l2 = l_diag;
            auto dec = obj.make_deci3q(/*zero=*/true);
            while (!dec->done())
              dec->next_compute();
            obj.l2 = l_half;
            obj.t2 = t_diag;
            dec = obj.make_deciq(/*zero=*/false);
            while (!dec->done())
              dec->next_compute();
            dec = obj.make_deci2q(/*zero=*/false);
            while (!dec->done())
              dec->next_compute();
            l_half.reset();
            obj.l2.reset();
            obj.t2.reset();

            z0 = unpack_rank0_local(*obj.den0ci);
            unpack_rank2_local(*obj.den1ci, nact, z1);
            unpack_rank4_local(*obj.den2ci, nact, z2);
            unpack_rank6_local(*obj.den3ci, nact, z3);
            unpack_rank6_local(*obj.den4ci, nact, z4);

            if (split_l_half) {
              const FlatDeciQ& qtt = get_deciq_tt(obj, m, t_diag);
              z0 += mmhJI * qtt.d0;
              add_scaled_flat_vec(z1, mmhJI, qtt.d1);
              add_scaled_flat_vec(z2, mmhJI, qtt.d2);
              add_scaled_flat_vec(z3, mmhJI, qtt.d3);
              add_scaled_flat_vec(z4, mmhJI, qtt.d4);

              obj.l2 = t_diag;
              obj.t2 = t_diag;
              auto dec2_tt = obj.make_deci2q(/*zero=*/true);
              while (!dec2_tt->done())
                dec2_tt->next_compute();
              obj.l2.reset();
              obj.t2.reset();
              z0 += mmhJI * unpack_rank0_local(*obj.den0ci);
              vector<double> r1, r2, r3, r4;
              unpack_rank2_local(*obj.den1ci, nact, r1);
              unpack_rank4_local(*obj.den2ci, nact, r2);
              unpack_rank6_local(*obj.den3ci, nact, r3);
              unpack_rank6_local(*obj.den4ci, nact, r4);
              add_scaled_flat_vec(z1, mmhJI, r1);
              add_scaled_flat_vec(z2, mmhJI, r2);
              add_scaled_flat_vec(z3, mmhJI, r3);
              add_scaled_flat_vec(z4, mmhJI, r4);
            }
          }
          symmetrize_adjoint_flat_inplace(z0, z1, z2, z3, z4, nact);
          d0 += z0;
          add_scaled_flat_vec(d1, 1.0, z1);
          add_scaled_flat_vec(d2, 1.0, z2);
          add_scaled_flat_vec(d3, 1.0, z3);
          add_scaled_flat_vec(d4, den4factor, z4);
        } else if (obj.info_->orthogonal_basis() && mmhJI != 0.0) {
          // Zero-copy scaling for Q(2*mmhJI*T_m, T_m) == (2*mmhJI) * Q(T_m, T_m)
          const FlatDeciQ& qtt = get_deciq_tt(obj, m, t_diag);
          double z0 = qtt.d0;
          vector<double> z1 = qtt.d1;
          vector<double> z2 = qtt.d2;
          vector<double> z3 = qtt.d3;
          vector<double> z4 = qtt.d4;
          if (use_fast_deci) {
            FlatDeci3 z_d2;
            ::bagel::SMITH::MSCASPT2::fast_dd::eval_deci2_fast(
                *t_diag, *t_diag, 0.0, nullptr, obj.e0_,
                obj.closed_, obj.active_, obj.virt_, /*include_caca=*/!zero_aibj, z_d2);
            z0 += z_d2.d0;
            add_scaled_flat_vec(z1, 1.0, z_d2.d1);
            add_scaled_flat_vec(z2, 1.0, z_d2.d2);
            add_scaled_flat_vec(z3, 1.0, z_d2.d3);
          } else {
            obj.l2 = t_diag;
            obj.t2 = t_diag;
            auto dec = obj.make_deci2q(/*zero=*/true);
            while (!dec->done())
              dec->next_compute();
            obj.l2.reset();
            obj.t2.reset();
            z0 += unpack_rank0_local(*obj.den0ci);
            vector<double> r1, r2, r3, r4;
            unpack_rank2_local(*obj.den1ci, nact, r1);
            unpack_rank4_local(*obj.den2ci, nact, r2);
            unpack_rank6_local(*obj.den3ci, nact, r3);
            unpack_rank6_local(*obj.den4ci, nact, r4);
            add_scaled_flat_vec(z1, 1.0, r1);
            add_scaled_flat_vec(z2, 1.0, r2);
            add_scaled_flat_vec(z3, 1.0, r3);
            add_scaled_flat_vec(z4, 1.0, r4);
          }

          const double sc = 2.0 * mmhJI;
          d0 += sc * z0;
          add_scaled_flat_vec(d1, sc, z1);
          add_scaled_flat_vec(d2, sc, z2);
          add_scaled_flat_vec(d3, sc, z3);
          add_scaled_flat_vec(d4, sc * den4factor, z4);
        }

        if (static_cast<size_t>(m) < l_half_shared.size())
          l_half_shared[static_cast<size_t>(m)].reset();

        if (zero_aibj && static_cast<size_t>(m) < pass3_res.deci_delta_d0.size()) {
          d0 += pass3_res.deci_delta_d0[static_cast<size_t>(m)];
          add_scaled_flat_vec(d1, 1.0, pass3_res.deci_delta_d1[static_cast<size_t>(m)]);
        }

        factored->delta_d0[m] = d0;
        factored->delta_d1[m] = std::move(d1);
        factored->delta_d2[m] = std::move(d2);
        factored->delta_d3[m] = std::move(d3);
        factored->delta_d4[m] = std::move(d4);
      };

      if (deci_sched.outer_teams > 1) {
        ::bagel::thread_budget::ScopedNestedBudget nested(deci_sched.outer_teams, deci_sched.inner_threads);
        ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
        #pragma omp parallel num_threads(deci_sched.outer_teams) proc_bind(spread)
#endif
        {
          ::bagel::thread_budget::ScopedWorkerBudget wb(deci_sched.inner_threads);
          unique_ptr<MSCASPT2> worker;
          exc.run([&]() {
            worker.reset(new MSCASPT2(*this, StateWorkerTag{}));
            init_deci_worker(*worker, /*need_cit=*/false);
          });
#ifdef _OPENMP
          #pragma omp for schedule(dynamic, 1)
#endif
          for (int m = 0; m < nstates; ++m) {
            if (exc.has_exception() || !worker) continue;
            exc.run([&]() { eval_sssr_state(*worker, m); });
          }
        }
        exc.rethrow_if_any();
      } else {
        for (int m = 0; m < nstates; ++m)
          eval_sssr_state(*this, m);
      }

      if (cached_t) {
        factored->deci3_rdm = cached_t->deci3_rdm;
      } else {
        if (can_cross_target_cache) {
          auto built_payload = make_shared<DeciTCachePayload>();
          built_payload->deci3_rdm = built_d3;
          built_payload->has_caca_d0 = true;
          DeciTCache::instance().store(info_, v2_, h1_, f1_, t2all_, nstates, nact, built_payload);
        }
        factored->deci3_rdm = built_d3;
      }
      if (can_cache_tt) {
        bool any_built_tt = false;
        for (const auto& entry : built_tt) {
          if (entry.valid) {
            any_built_tt = true;
            break;
          }
        }
        if (any_built_tt)
          DeciTTCache::instance().merge_store(info_, f1_, t2all_, nstates, nact, built_tt);
      }

      if (use_factored_sssr) {
        factored_deci_guard.attach(this, factored);
      } else {
        // Pack full (nst, mst) den0..4ciall directly for a single state.
        const auto& d3_all = *factored->deci3_rdm;
        const size_t p = n2;
        vector<size_t> swap1(p);
        for (size_t q = 0; q < nact; ++q)
          for (size_t r = 0; r < nact; ++r)
            swap1[r + nact * q] = q + nact * r;
        for (int m = 0; m < nstates; ++m) {
          for (int n = 0; n < nstates; ++n) {
            auto t0 = den0cit->clone();
            auto t1 = den1cit->clone();
            auto t2 = den2cit->clone();
            auto t3 = den3cit->clone();
            auto t4 = den4cit->clone();
            if (n == m) {
              pack_flat_to_tensor_local(factored->delta_d0[m], factored->delta_d1[m], factored->delta_d2[m],
                                        factored->delta_d3[m], factored->delta_d4[m], nact, *t0, *t1, *t2, *t3, *t4);
            } else {
              const double c = factored->c_nm[static_cast<size_t>(n) * nstates + m];
              double od0 = c * (d3_all[n].d0 + d3_all[m].d0);
              vector<double> od1(n2, 0.0), od2(n4, 0.0), od3(n6, 0.0), od4(n6, 0.0);
              if (c != 0.0) {
                for (size_t a = 0; a < p; ++a)
                  od1[a] = c * (d3_all[n].d1[a] + d3_all[m].d1[swap1[a]]);
                for (size_t b = 0; b < p; ++b) {
                  const size_t sb = swap1[b];
                  for (size_t a = 0; a < p; ++a)
                    od2[a + p * b] = c * (d3_all[n].d2[a + p * b] + d3_all[m].d2[swap1[a] + p * sb]);
                }
                const int nth = ::bagel::thread_budget::worker_threads();
#ifdef _OPENMP
                #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && n6 >= 16384)
#endif
                for (size_t c3 = 0; c3 < p; ++c3) {
                  const size_t sc3 = swap1[c3];
                  for (size_t b3 = 0; b3 < p; ++b3) {
                    const size_t sb3 = swap1[b3];
                    const double* const s1 = d3_all[n].d3.data() + p * (b3 + p * c3);
                    const double* const s2 = d3_all[m].d3.data() + p * (sb3 + p * sc3);
                    double* const dst = od3.data() + p * (b3 + p * c3);
                    for (size_t a3 = 0; a3 < p; ++a3)
                      dst[a3] = c * (s1[a3] + s2[swap1[a3]]);
                  }
                }
              }
              pack_flat_to_tensor_local(od0, od1, od2, od3, od4, nact, *t0, *t1, *t2, *t3, *t4);
            }
            den0ciall->emplace(n, m, std::move(t0));
            den1ciall->emplace(n, m, std::move(t1));
            den2ciall->emplace(n, m, std::move(t2));
            den3ciall->emplace(n, m, std::move(t3));
            den4ciall->emplace(n, m, std::move(t4));
          }
        }
      }

      cout << "MSCASPT2_BATCH_DECI34 states=" << nstates
           << " cache=" << (cached_t ? "hit" : (can_cross_target_cache ? "miss" : "bypass"))
           << " adjoint=1 factored=" << (use_factored_sssr ? 1 : 0)
           << " fast_dd=" << (use_fast_deci ? 1 : 0) << endl;
      stringstream ss;
      if (deci_sched.outer_teams > 1) {
        ss << "CI derivative evaluation   (state-parallel " << deci_sched.outer_teams
           << "x" << deci_sched.inner_threads << ", " << nstates << " states)";
      } else {
        ss << "CI derivative evaluation   (" << setw(2) << nstates << " /" << setw(2) << nstates << ")";
      }
      timer.tick_print(ss.str());
    } else {
    l_half_shared.clear();
    // Non-local / MS-MR / batch_queues=false fallback (unchanged exact reference path).
    vector<HostDeci> deci3_local_host;
    const vector<HostDeci>* deci3_host_ptr = nullptr;
    if (batch_queues) {
      deci3_local_host.resize(nstates);
      for (int k = 0; k < nstates; ++k) {
        l2 = t2all_[k]->at(k);
        auto dec3 = make_deci3q(/*zero=*/true);
        while (!dec3->done())
          dec3->next_compute();
        deci3_local_host[k] = capture_host_deci(*den0ci, *den1ci, *den2ci, *den3ci, *den4ci);
      }
      deci3_host_ptr = &deci3_local_host;
    }

    auto eval_mst = [&](MSCASPT2& obj, const int mst, vector<CachedDeci>& row_out) {
      const double mheffJ = (*obj.heff_)(mst, targetJ);
      const double mheffI = (*obj.heff_)(mst, targetI);
      shared_ptr<Queue> dec;
      HostDeci deci4_mst_local;
      if (batch_queues) {
        obj.l2 = obj.t2all_[mst]->at(mst);
        auto dec4 = obj.make_deci4q(/*zero=*/true);
        while (!dec4->done())
          dec4->next_compute();
        deci4_mst_local = capture_host_deci(*obj.den0ci, *obj.den1ci, *obj.den2ci, *obj.den3ci, *obj.den4ci);
      }

      row_out.resize(nstates);
      for (int nst = 0; nst != nstates; ++nst) {
        const double nheffJ = (*obj.heff_)(nst, targetJ);
        const double nheffI = (*obj.heff_)(nst, targetI);
        obj.zero_total();

        for (int lst = 0; lst != nstates; ++lst) {
          const double lheffJ = (*obj.heff_)(lst, targetJ);
          const double lheffI = (*obj.heff_)(lst, targetI);
          const double lnhJI  = (lheffJ * nheffI + lheffI * nheffJ) * 0.5;
          const double llhJI  = (lheffJ * lheffI + lheffI * lheffJ) * 0.5;
          const double lmhJI  = (lheffJ * mheffI + lheffI * mheffJ) * 0.5;

          if (!obj.info_->sssr() || nst == lst) {
            if (batch_queues) {
              add_host_deci_to(lmhJI, (*deci3_host_ptr)[nst],
                               *obj.den0cit, *obj.den1cit, *obj.den2cit, *obj.den3cit, *obj.den4cit);
            } else {
              obj.l2 = obj.t2all_[lst]->at(nst);
              dec = obj.make_deci3q(/*zero=*/true);
              while (!dec->done())
                dec->next_compute();
              obj.add_total(lmhJI);
            }
          }

          if (!obj.info_->sssr() || mst == lst) {
            if (batch_queues) {
              add_host_deci_to(lnhJI, deci4_mst_local,
                               *obj.den0cit, *obj.den1cit, *obj.den2cit, *obj.den3cit, *obj.den4cit);
            } else {
              obj.l2 = obj.t2all_[lst]->at(mst);
              dec = obj.make_deci4q(/*zero=*/true);
              while (!dec->done())
                dec->next_compute();
              obj.add_total(lnhJI);
            }
          }

          if ((!obj.info_->sssr() || (mst == lst && nst == lst)) && !obj.info_->shift_imag()) {
            obj.e0_ = 2.0 * obj.info_->shift();
            obj.l2 = obj.t2all_[lst]->at(nst);
            obj.t2 = obj.t2all_[lst]->at(mst);
            dec = obj.make_deci2q(/*zero=*/true);
            while (!dec->done())
              dec->next_compute();
            obj.add_total(llhJI);
          }
        }

        if (!obj.info_->sssr() || nst == mst) {
          const bool l_is_zero = batch_queues && (obj.lall_[mst]->at(nst)->norm() == 0.0);
          if (batch_queues) {
            const double mmhJI = (mheffJ * mheffI + mheffI * mheffJ) * 0.5;
            if (obj.info_->orthogonal_basis()) {
              add_host_deci_to(mmhJI, (*deci3_host_ptr)[mst],
                               *obj.den0cit, *obj.den1cit, *obj.den2cit, *obj.den3cit, *obj.den4cit);
              add_host_deci_to(mmhJI, deci4_mst_local,
                               *obj.den0cit, *obj.den1cit, *obj.den2cit, *obj.den3cit, *obj.den4cit);
            }
            if (l_is_zero) {
              obj.den0ci->zero(); obj.den1ci->zero(); obj.den2ci->zero(); obj.den3ci->zero(); obj.den4ci->zero();
            } else {
              obj.l2 = obj.lall_[mst]->at(nst);
              dec = obj.make_deci3q(/*zero*/true);
              while (!dec->done())
                dec->next_compute();
              dec = obj.make_deci4q(false);
              while (!dec->done())
                dec->next_compute();
            }
          } else {
            if (obj.info_->orthogonal_basis()) {
              obj.l2 = obj.lall_[mst]->at(nst)->copy();
              const double mmhJI  = (mheffJ * mheffI + mheffI * mheffJ) * 0.5;
              obj.l2->ax_plus_y(mmhJI, obj.t2all_[mst]->at(nst));
            } else {
              obj.l2 = obj.lall_[mst]->at(nst);
            }
            dec = obj.make_deci3q(/*zero*/true);
            while (!dec->done())
              dec->next_compute();

            if (obj.info_->orthogonal_basis()) {
              obj.l2 = obj.lall_[nst]->at(mst)->copy();
              const double nnhJI  = (nheffJ * nheffI + nheffI * nheffJ) * 0.5;
              obj.l2->ax_plus_y(nnhJI, obj.t2all_[nst]->at(mst));
            } else {
              obj.l2 = obj.lall_[nst]->at(mst);
            }
            dec = obj.make_deci4q(false);
            while (!dec->done())
              dec->next_compute();
          }

          for (int lst = 0; lst != nstates; ++lst) {
            if (obj.info_->sssr() && (nst != lst || mst != lst))
              continue;

            obj.e0_ = obj.info_->shift_imag() ? obj.e0all_[lst] : obj.e0all_[lst] - obj.info_->shift();
            if (obj.info_->orthogonal_basis()) {
              const double lheffJ = (*obj.heff_)(lst, targetJ);
              const double lheffI = (*obj.heff_)(lst, targetI);
              const double llhJI  = (lheffJ * lheffI + lheffI * lheffJ) * 0.5;
              if (l_is_zero) {
                if (llhJI != 0.0) {
                  obj.l2 = obj.t2all_[lst]->at(nst)->copy();
                  obj.l2->scale(llhJI * 2.0);
                } else {
                  obj.l2 = nullptr;
                }
              } else {
                obj.l2 = obj.lall_[lst]->at(nst)->copy();
                obj.l2->ax_plus_y(llhJI * 2.0, obj.t2all_[lst]->at(nst));
              }
            } else {
              obj.l2 = obj.lall_[lst]->at(nst);
            }
            if (obj.l2) {
              obj.t2 = obj.t2all_[lst]->at(mst);
              dec = obj.make_deciq(false);
              while (!dec->done())
                dec->next_compute();
              dec = obj.make_deci2q(false);
              while (!dec->done())
                dec->next_compute();
            }

            if (!l_is_zero) {
              obj.l2 = obj.t2all_[lst]->at(nst);
              obj.t2 = obj.lall_[lst]->at(mst);
              dec = obj.make_deciq(false);
              while (!dec->done())
                dec->next_compute();
              dec = obj.make_deci2q(false);
              while (!dec->done())
                dec->next_compute();
            }
          }
          obj.add_total(1.0);
        }

        // when active is divided into the blocks, den4cit is evaluated (activeblock)**2 times
        double den4factor = 1.0 / static_cast<double>(obj.active_.nblock() * obj.active_.nblock());
        obj.den4cit->scale(den4factor);

        row_out[nst] = CachedDeci{
            obj.den0cit->copy(), obj.den1cit->copy(), obj.den2cit->copy(),
            obj.den3cit->copy(), obj.den4cit->copy()};
      }
    };

    if (deci_sched.outer_teams > 1) {
      vector<vector<CachedDeci>> all_rows(nstates);
      ::bagel::thread_budget::ScopedNestedBudget nested(deci_sched.outer_teams, deci_sched.inner_threads);
      ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
      #pragma omp parallel num_threads(deci_sched.outer_teams) proc_bind(spread)
#endif
      {
        ::bagel::thread_budget::ScopedWorkerBudget wb(deci_sched.inner_threads);
        unique_ptr<MSCASPT2> worker;
        exc.run([&]() {
          worker.reset(new MSCASPT2(*this, StateWorkerTag{}));
          init_deci_worker(*worker, /*need_cit=*/true);
        });
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (int mst = 0; mst < nstates; ++mst) {
          if (exc.has_exception() || !worker) continue;
          exc.run([&]() { eval_mst(*worker, mst, all_rows[mst]); });
        }
      }
      exc.rethrow_if_any();
      for (int mst = 0; mst != nstates; ++mst) {
        for (int nst = 0; nst != nstates; ++nst) {
          den0ciall->emplace(nst, mst, std::move(all_rows[mst][nst].d0));
          den1ciall->emplace(nst, mst, std::move(all_rows[mst][nst].d1));
          den2ciall->emplace(nst, mst, std::move(all_rows[mst][nst].d2));
          den3ciall->emplace(nst, mst, std::move(all_rows[mst][nst].d3));
          den4ciall->emplace(nst, mst, std::move(all_rows[mst][nst].d4));
        }
      }
      stringstream ss;
      ss << "CI derivative evaluation   (state-parallel " << deci_sched.outer_teams
         << "x" << deci_sched.inner_threads << ", " << nstates << " states)";
      timer.tick_print(ss.str());
    } else {
      for (int mst = 0; mst != nstates; ++mst) {
        vector<CachedDeci> row;
        eval_mst(*this, mst, row);
        for (int nst = 0; nst != nstates; ++nst) {
          den0ciall->emplace(nst, mst, std::move(row[nst].d0));
          den1ciall->emplace(nst, mst, std::move(row[nst].d1));
          den2ciall->emplace(nst, mst, std::move(row[nst].d2));
          den3ciall->emplace(nst, mst, std::move(row[nst].d3));
          den4ciall->emplace(nst, mst, std::move(row[nst].d4));
        }
        stringstream ss; ss << "CI derivative evaluation   (" << setw(2) << mst+1 << " /" << setw(2) << nstates << ")";
        timer.tick_print(ss.str());
      }
    }
    }
  }

  // If we have imaginary shift, construct additional density due to the shift
  if (info_->shift_imag() && info_->shift() != 0.0) {
    shared_ptr<Matrix> dshift;
    // smith_accel: smith_opt.dshift_mode = gen (default) | legacy | check
    const std::string& dshift_mode = opt_cfg.dshift_mode;
    const bool dshift_legacy = (dshift_mode == "legacy");
    const bool dshift_need_ci = !prune_nocider || dshift_legacy || (dshift_mode == "check") || !info_->sssr();
    tie(dshift, etensor1_, etensor2_, etensor3_, etensor4_, nimag_) =
        make_d2_imag(direct4 ? &four_weights : nullptr, dshift_legacy, dshift_need_ci);
    if (dshift_mode == "check") {
      timer.tick_print("dshift (generated)");
      shared_ptr<Matrix> dl;
      shared_ptr<VecRDM<1>> l1;
      shared_ptr<VecRDM<2>> l2;
      shared_ptr<VecRDM<3>> l3, l4;
      vector<double> nl;
      tie(dl, l1, l2, l3, l4, nl) = make_d2_imag(nullptr, /*legacy=*/true, /*need_ci=*/true);
      timer.tick_print("dshift (legacy, check mode)");
      if (!all_finite_array(dshift->data(), dshift->size()) || !all_finite_array(dl->data(), dl->size()) ||
          !all_finite_vecrdm(etensor1_) || !all_finite_vecrdm(etensor2_) ||
          !all_finite_vecrdm(etensor3_) || !all_finite_vecrdm(etensor4_) ||
          !all_finite_vecrdm(l1) || !all_finite_vecrdm(l2) || !all_finite_vecrdm(l3) || !all_finite_vecrdm(l4) ||
          !all_finite_array(nimag_.data(), nimag_.size()) || !all_finite_array(nl.data(), nl.size())) {
        throw std::runtime_error("dshift check failed: non-finite values in generated or legacy dshift output");
      }
      double d[5] = {0.0}, r[5] = {0.0};
      d[0] = dshift_contract::max_abs_diff(dshift->data(), dl->data(), dl->size());
      r[0] = dshift_contract::max_abs(dl->data(), dl->size());
      dshift_contract::vec_max_abs_diff(etensor1_, l1, d[1], r[1]);
      dshift_contract::vec_max_abs_diff(etensor2_, l2, d[2], r[2]);
      dshift_contract::vec_max_abs_diff(etensor3_, l3, d[3], r[3]);
      dshift_contract::vec_max_abs_diff(etensor4_, l4, d[4], r[4]);
      double dn = 0.0, rn = 0.0;
      for (size_t i = 0; i != nl.size(); ++i) {
        dn = max(dn, fabs(nl[i] - nimag_[i]));
        rn = max(rn, fabs(nl[i]));
      }
      const char* names[5] = {"dshift", "e1", "e2", "e3", "e4"};
      cout << "    * dshift check (generated vs legacy): max|diff| (max|legacy|)" << endl;
      for (int i = 0; i != 5; ++i)
        cout << "      o " << setw(8) << names[i] << scientific << setprecision(3) << setw(12) << d[i] << "  (" << r[i] << ")" << endl;
      cout << "      o    nimag" << scientific << setprecision(3) << setw(12) << dn << "  (" << rn << ")" << defaultfloat << endl;

      // Conditioning-aware tolerance for CI-derivative tensors e1..e3 (which come
      // from V^T W V with W = -2X + Q and amplify legacy O(eps_mach) divided-diff /
      // reduction-order rounding by ||V||^2 * |phi| and 1/|phi_i - phi_j|), while
      // keeping dshift, e4, and nimag strictly at 1e-10.
      double v_cond_w = 0.0;
      double gap_cond_w = 0.0;
      if (info_->nact() > 0 && t_orthogonal_) {
        const int nst_chk = info_->sssr() ? nstates : 1;
        for (int iext = Excitations::arbs; iext < Excitations::aibj; ++iext) {
          for (int ist = 0; ist < nst_chk; ++ist) {
            const MatView V = t_orthogonal_->shalf(iext, ist);
            const size_t nr = static_cast<size_t>(V.ndim());
            const size_t nc = static_cast<size_t>(V.mdim());
            if (nr == 0 || nc == 0) continue;
            vector<double> row_n2(nr, 0.0);
            for (size_t c = 0; c < nc; ++c)
              for (size_t r = 0; r < nr; ++r) {
                const double v = V.element(r, c);
                row_n2[r] += v * v;
              }
            vector<double> row_norm(nr), phi_vals(nr);
            vector<size_t> order(nr);
            double max_rn = 0.0, max_rn_phi = 0.0;
            for (size_t r = 0; r < nr; ++r) {
              row_norm[r] = std::sqrt(row_n2[r]);
              phi_vals[r] = t_orthogonal_->phi(iext, ist, r);
              order[r] = r;
              max_rn = std::max(max_rn, row_norm[r]);
              max_rn_phi = std::max(max_rn_phi, row_norm[r] * (1.0 + std::fabs(phi_vals[r])));
            }
            v_cond_w = std::max(v_cond_w, max_rn_phi * max_rn);
            std::sort(order.begin(), order.end(), [&](const size_t a, const size_t b) {
              return phi_vals[a] < phi_vals[b];
            });
            for (size_t a = 0; a + 1 < nr; ++a) {
              const size_t ia = order[a];
              if (row_norm[ia] <= 1.0e-10) continue;
              for (size_t b = a + 1; b < nr; ++b) {
                const size_t ib = order[b];
                if (row_norm[ib] <= 1.0e-10) continue;
                const double df = phi_vals[ib] - phi_vals[ia];
                if (df <= 1.0e-12) continue;
                const double pscale = 1.0 + std::fabs(phi_vals[ia]) + std::fabs(phi_vals[ib]);
                gap_cond_w = std::max(gap_cond_w, row_norm[ia] * row_norm[ib] * pscale * pscale / df);
                break;
              }
            }
          }
        }
      }
      constexpr double check_tol = 1.0e-10;
      const double shift2_chk = info_->shift() * info_->shift();
      const double eps_mach = 2.220446049250313e-16;
      const double ci_cond_tol = shift2_chk * eps_mach * std::max(100.0 * v_cond_w, 10.0 * gap_cond_w);
      const double ci_check_tol = std::min(2.0e-8, std::max(check_tol, ci_cond_tol));
      cout << "      o   ci_tol" << scientific << setprecision(3) << setw(12) << ci_check_tol
           << "  (v_cond=" << v_cond_w << ", gap_cond=" << gap_cond_w << ")" << defaultfloat << endl;

      for (int i = 0; i != 5; ++i) {
        const double tol_i = (i >= 1 && i <= 3) ? ci_check_tol : check_tol;
        const double bound = tol_i * std::max(1.0, r[i]);
        if (!(d[i] <= bound)) {
          ostringstream oss;
          oss << "dshift check failed (unpruned): " << names[i] << " max|diff|=" << scientific << d[i]
              << " exceeds bound " << bound << " (max|legacy|=" << r[i] << ")";
          throw std::runtime_error(oss.str());
        }
      }
      if (!(dn <= check_tol * std::max(1.0, rn))) {
        ostringstream oss;
        oss << "dshift check failed (unpruned): nimag max|diff|=" << scientific << dn
            << " exceeds bound " << check_tol * std::max(1.0, rn);
        throw std::runtime_error(oss.str());
      }

      if (info_->sssr()) {
        shared_ptr<Matrix> dp;
        shared_ptr<VecRDM<1>> p1;
        shared_ptr<VecRDM<2>> p2;
        shared_ptr<VecRDM<3>> p3, p4;
        vector<double> np;
        tie(dp, p1, p2, p3, p4, np) = make_d2_imag(nullptr, /*legacy=*/false, /*need_ci=*/false);
        timer.tick_print("dshift (pruned nocider, check mode)");
        if (!all_finite_array(dp->data(), dp->size()) || !all_finite_vecrdm(p4) ||
            !all_finite_array(np.data(), np.size())) {
          throw std::runtime_error("dshift check failed: non-finite values in pruned nocider dshift output");
        }
        const double dp_diff = dshift_contract::max_abs_diff(dp->data(), dl->data(), dl->size());
        double dp4_diff = 0.0, rp4 = 0.0;
        dshift_contract::vec_max_abs_diff(p4, l4, dp4_diff, rp4);
        double dnp = 0.0;
        for (size_t i = 0; i != nl.size(); ++i) dnp = max(dnp, fabs(nl[i] - np[i]));
        cout << "    * dshift check (pruned nocider vs legacy): dshift=" << scientific << setprecision(3) << dp_diff
             << " e4=" << dp4_diff << " nimag=" << dnp << defaultfloat << endl;
        if (!(dp_diff <= check_tol * std::max(1.0, r[0])) ||
            !(dp4_diff <= check_tol * std::max(1.0, r[4])) ||
            !(dnp <= check_tol * std::max(1.0, rn))) {
          ostringstream oss;
          oss << "dshift check failed (pruned nocider): dshift=" << scientific << dp_diff
              << " e4=" << dp4_diff << " nimag=" << dnp;
          throw std::runtime_error(oss.str());
        }
      }
    }
    *den2_ += *dshift;
    timer.tick_print("dshift");
  }

  bool direct4_done = false;
  bool do_rdm_deriv_done = false;
  DeferredFusedBatch* deferred_batch = current_deferred_fused_batch();
  if (direct4 && !nocider && info_->nact()) {
    auto factored_ptr = ::bagel::SMITH::MSCASPT2::detail::get_factored_sssr_deci(this);
    const bool csf_wanted = (native_csf::current() != nullptr) || (opt_cfg.ci_csf != "0");
    if (factored_ptr && csf_wanted && opt_cfg.ci_derivative == "packed" && mpi__->size() == 1 &&
        static_cast<int>(four_weights.size()) == nstates) {
      vector<shared_ptr<RDM<2>>> diag_r2_local;
      vector<shared_ptr<RDM<3>>> diag_r3_local;
      const vector<shared_ptr<RDM<2>>>* diag_r2_ptr = nullptr;
      const vector<shared_ptr<RDM<3>>>* diag_r3_ptr = nullptr;
      if (!deferred_batch || !deferred_batch->try_get_shared_rdm23(info_->ciwfn(), nstates, diag_r2_ptr, diag_r3_ptr)) {
        diag_r2_local.resize(static_cast<size_t>(nstates));
        diag_r3_local.resize(static_cast<size_t>(nstates));
        for (int state = 0; state < nstates; ++state) {
          auto lower = feed_rdm(state, state, false);
          diag_r2_local[static_cast<size_t>(state)] = get<1>(lower);
          diag_r3_local[static_cast<size_t>(state)] = get<2>(lower);
        }
        diag_r2_ptr = &diag_r2_local;
        diag_r3_ptr = &diag_r3_local;
      }
      ::bagel::SMITH::MSCASPT2::detail::FusedDirect4Context fused_ctx;
      fused_ctx.four_weights = &four_weights;
      fused_ctx.rdm2_diag = diag_r2_ptr;
      fused_ctx.rdm3_diag = diag_r3_ptr;
      fused_ctx.executed = false;
      factored_ptr->fused_direct4 = &fused_ctx;
      if (deferred_batch) deferred_batch->begin_do_rdm_deriv();
      try {
        do_rdm_deriv(1.0);
      } catch (...) {
        factored_ptr->fused_direct4 = nullptr;
        throw;
      }
      factored_ptr->fused_direct4 = nullptr;
      do_rdm_deriv_done = true;
      if (deferred_batch && deferred_batch->last_call_deferred()) {
        direct4_done = true;
        timer.tick_print("Fused direct4 + CI derivative contraction (deferred)");
      } else if (fused_ctx.executed) {
        const int active_begin = info_->nclosed() - info_->ncore();
        const int nact = info_->nact();
        for (int state = 0; state != nstates; ++state)
          for (int col = 0; col != nact; ++col)
            for (int row = 0; row != nact; ++row)
              den2_->element(active_begin + row, active_begin + col) +=
                  fused_ctx.actions[static_cast<size_t>(state)]->element(row, col);
        direct4_done = true;
        timer.tick_print("Fused direct4 + CI derivative contraction");
      } else {
        timer.tick_print("CI derivative contraction");
      }
    }
  }

  if (direct4 && !direct4_done) {
    const int active_begin = info_->nclosed() - info_->ncore();
    const int nact = info_->nact();
    const auto ci = info_->ciwfn()->civectors();
    const bool can_d4_par = ::bagel::smith_opt::can_parallel_local_states(opt_cfg, nstates);
    auto* parent_native_ctx = native_csf::current();
    const size_t p = static_cast<size_t>(nact) * static_cast<size_t>(nact);
    const size_t h = p * (p + 1) / 2;
    const size_t ndet = ci->det()->size();
    const bool has_csf_hint = (parent_native_ctx != nullptr) || !opt_cfg.rdm4_csf_table.empty();
    const size_t slab_bytes = std::min<size_t>(
        has_csf_hint ? (64ull * 1024 * 1024) : (192ull * 1024 * 1024),
        (has_csf_hint ? std::min<size_t>(ndet, 1024) : ndet) * (h + p) * sizeof(double));
    const size_t first_bytes = has_csf_hint ? 0 : (ndet * p * sizeof(double));
    const size_t d4_worker_bytes = slab_bytes + first_bytes + (has_csf_hint ? (32ull * 1024 * 1024) : (64ull * 1024 * 1024));
    const size_t d4_budget_bytes = ::bagel::smith_opt::state_memory_budget_bytes(
        opt_cfg, ::bagel::smith_opt::StateMemoryPhase::Direct4, d4_worker_bytes, 0);
    ::bagel::thread_budget::StateSchedule d4_sched;
    if (can_d4_par) {
      d4_sched = ::bagel::thread_budget::choose_state_schedule(
          nstates, ::bagel::thread_budget::total_threads(),
          d4_worker_bytes, d4_budget_bytes,
          opt_cfg.state_teams, opt_cfg.state_inner_threads);
    } else {
      d4_sched.outer_teams = 1;
      d4_sched.inner_threads = ::bagel::thread_budget::total_threads();
    }

    if (d4_sched.outer_teams > 1) {
      using LowerTuple = std::tuple<shared_ptr<RDM<1>>, shared_ptr<RDM<2>>, shared_ptr<RDM<3>>, shared_ptr<RDM<4>>>;
      vector<LowerTuple> lowers(nstates);
      for (int state = 0; state != nstates; ++state)
        lowers[state] = feed_rdm(state, state, false);
      vector<shared_ptr<RDM<1>>> actions(nstates);
      ::bagel::thread_budget::ScopedNestedBudget nested(d4_sched.outer_teams, d4_sched.inner_threads);
      ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
      #pragma omp parallel num_threads(d4_sched.outer_teams) proc_bind(spread)
#endif
      {
        ::bagel::thread_budget::ScopedWorkerBudget wb(d4_sched.inner_threads);
        native_csf::TargetScope native_guard(parent_native_ctx);
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (int state = 0; state < nstates; ++state) {
          if (exc.has_exception()) continue;
          exc.run([&]() {
            actions[state] = rdm4_vjp(ci, state, *four_weights[state],
                                      *get<1>(lowers[state]), *get<2>(lowers[state]));
          });
        }
      }
      exc.rethrow_if_any();
      for (int state = 0; state != nstates; ++state)
        for (int col = 0; col != nact; ++col)
          for (int row = 0; row != nact; ++row)
            den2_->element(active_begin + row, active_begin + col) += actions[state]->element(row, col);
    } else {
      for (int state = 0; state != nstates; ++state) {
        // The earlier denominator already consumed the weighted four-RDM. The
        // complete signed orbital-pair derivative is required only at this point.
        auto lower = feed_rdm(state, state, false);
        auto action = rdm4_vjp(ci, state, *four_weights[state], *get<1>(lower), *get<2>(lower));
        for (int col = 0; col != nact; ++col)
          for (int row = 0; row != nact; ++row)
            den2_->element(active_begin + row, active_begin + col) += action->element(row, col);
      }
    }
    timer.tick_print("Direct four-RDM contraction");
  }

  if (!nocider && info_->nact() && !do_rdm_deriv_done) {
    if (deferred_batch) deferred_batch->begin_do_rdm_deriv();
    do_rdm_deriv(1.0);
    if (deferred_batch && deferred_batch->last_call_deferred())
      timer.tick_print("CI derivative contraction (deferred)");
    else
      timer.tick_print("CI derivative contraction");
  }
}

#endif
