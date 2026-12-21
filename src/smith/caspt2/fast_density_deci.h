//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: fast_density_deci.h
// Zero-temporary, tile-parallel direct BLAS-3 replacements for legacy SMITH
// density1q, density2q, deci2q, deci3q queues and exact Heff(i!=j) <-> DeciTCache
// cross-stage fusion.
//

#ifndef BAGEL_SMITH_CASPT2_FAST_DENSITY_DECI_H
#define BAGEL_SMITH_CASPT2_FAST_DENSITY_DECI_H

#include <src/smith/tensor.h>
#include <src/smith/multitensor.h>
#include <src/smith/smith_info.h>
#include <src/smith/smith_opt_config.h>
#include <src/smith/caspt2/density_four_task.h>
#include <src/util/f77.h>
#include <src/util/math/matrix.h>
#include <src/util/parallel/mpi_interface.h>
#include <src/util/parallel/thread_budget.h>
#include <src/util/vec.h>
#include <src/wfn/rdm.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace bagel {
namespace SMITH {
namespace MSCASPT2 {

class MSCASPT2;

namespace detail {

struct FlatDeci3 {
  double d0 = 0.0;
  std::vector<double> d1;
  std::vector<double> d2;
  std::vector<double> d3;
};

struct FusedDirect4Context {
  const std::vector<std::shared_ptr<RDM<3>>>* four_weights = nullptr;
  const std::vector<std::shared_ptr<RDM<2>>>* rdm2_diag = nullptr;
  const std::vector<std::shared_ptr<RDM<3>>>* rdm3_diag = nullptr;
  std::vector<std::shared_ptr<RDM<1>>> actions;
  bool executed = false;
};

struct FactoredSSSRDeci {
  int nstates = 0;
  size_t nact = 0;
  int targetJ = 0;
  int targetI = 0;
  std::vector<double> c_nm; // [n * nstates + m]
  std::vector<double> h_J;  // [m] = H(m, targetJ)
  std::vector<double> h_I;  // [m] = H(m, targetI)
  std::weak_ptr<const SMITH_Info<double>> info_key;
  std::weak_ptr<const Tensor_<double>> v2_key;
  std::weak_ptr<const Tensor_<double>> h1_key;
  std::weak_ptr<const Tensor_<double>> f1_key;
  std::vector<std::weak_ptr<const Tensor_<double>>> t2_keys;
  // Diagonal-only Delta_m (flat RDM layout, BEFORE adding etensor1..4(m, m))
  std::vector<double> delta_d0;
  std::vector<std::vector<double>> delta_d1;
  std::vector<std::vector<double>> delta_d2;
  std::vector<std::vector<double>> delta_d3;
  std::vector<std::vector<double>> delta_d4;
  // Target-independent D3_k = deci3(T_k) in flat RDM layout
  std::shared_ptr<const std::vector<FlatDeci3>> deci3_rdm;
  // Optional non-owning direct4 payload fused onto the same Stage A E_hi slabs
  FusedDirect4Context* fused_direct4 = nullptr;
};

void set_factored_sssr_deci(const MSCASPT2* self, std::shared_ptr<FactoredSSSRDeci> ptr);
std::shared_ptr<FactoredSSSRDeci> get_factored_sssr_deci(const MSCASPT2* self);
void clear_factored_sssr_deci(const MSCASPT2* self);

struct DeciTCachePayload {
  std::shared_ptr<std::vector<FlatDeci3>> deci3_rdm;
  bool has_caca_d0 = true;
};

struct DeciTCache {
  std::mutex mu;
  // Key on info->ciwfn() (not SMITH_Info*) because CASPT2::solve() wraps a new
  // SMITH_Info around the exact same ciwfn/v2/h1/f1/t2all at solve() end (line 2106).
  std::weak_ptr<const CIWfn> ciwfn_key;
  bool had_ciwfn = false;
  std::weak_ptr<const Tensor_<double>> v2_key;
  std::weak_ptr<const Tensor_<double>> h1_key;
  std::weak_ptr<const Tensor_<double>> f1_key;
  std::vector<std::weak_ptr<const Tensor_<double>>> t2_keys;
  size_t cached_nact = 0;
  std::shared_ptr<const DeciTCachePayload> payload;

  static DeciTCache& instance() {
    static DeciTCache inst;
    return inst;
  }

  void clear_locked() {
    ciwfn_key.reset();
    had_ciwfn = false;
    v2_key.reset();
    h1_key.reset();
    f1_key.reset();
    t2_keys.clear();
    cached_nact = 0;
    payload.reset();
  }

  std::shared_ptr<const DeciTCachePayload> lookup(
      const std::shared_ptr<const SMITH_Info<double>>& info,
      const std::shared_ptr<const Tensor_<double>>& v2,
      const std::shared_ptr<const Tensor_<double>>& h1,
      const std::shared_ptr<const Tensor_<double>>& f1,
      const std::vector<std::shared_ptr<MultiTensor_<double>>>& t2all,
      const int nstates,
      const size_t nact) {
    std::lock_guard<std::mutex> lk(mu);
    if (!payload) return nullptr;
    auto ciwfn_sp = ciwfn_key.lock();
    auto v2_sp = v2_key.lock();
    auto h1_sp = h1_key.lock();
    auto f1_sp = f1_key.lock();
    if (!v2_sp || (had_ciwfn && !ciwfn_sp)) {
      clear_locked();
      return nullptr;
    }
    const std::shared_ptr<const CIWfn> cur_ciwfn = (info && nact > 0) ? info->ciwfn() : std::shared_ptr<const CIWfn>();
    if (ciwfn_sp != cur_ciwfn || v2_sp != v2 || h1_sp != h1 || f1_sp != f1 ||
        cached_nact != nact || t2_keys.size() != static_cast<size_t>(nstates))
      return nullptr;
    for (int k = 0; k < nstates; ++k) {
      auto tk = t2_keys[k].lock();
      if (!tk || tk != t2all[k]->at(k)) {
        if (!tk) clear_locked();
        return nullptr;
      }
    }
    return payload;
  }

  void store(
      const std::shared_ptr<const SMITH_Info<double>>& info,
      const std::shared_ptr<const Tensor_<double>>& v2,
      const std::shared_ptr<const Tensor_<double>>& h1,
      const std::shared_ptr<const Tensor_<double>>& f1,
      const std::vector<std::shared_ptr<MultiTensor_<double>>>& t2all,
      const int nstates,
      const size_t nact,
      std::shared_ptr<const DeciTCachePayload> data) {
    std::lock_guard<std::mutex> lk(mu);
    const std::shared_ptr<const CIWfn> cur_ciwfn = (info && nact > 0) ? info->ciwfn() : std::shared_ptr<const CIWfn>();
    ciwfn_key = cur_ciwfn;
    had_ciwfn = static_cast<bool>(cur_ciwfn);
    v2_key = v2;
    h1_key = h1;
    f1_key = f1;
    t2_keys.resize(static_cast<size_t>(nstates));
    for (int k = 0; k < nstates; ++k)
      t2_keys[k] = t2all[k]->at(k);
    cached_nact = nact;
    payload = std::move(data);
  }
};

} // namespace detail

namespace fast_dd {
namespace impl {

inline void blas_dgemm(const char* transa, const char* transb,
                       const size_t m, const size_t n, const size_t k,
                       const double alpha, const double* a, const size_t lda,
                       const double* b, const size_t ldb,
                       const double beta, double* c, const size_t ldc) {
  if (m == 0 || n == 0) return;
  if (k == 0) {
    if (beta == 0.0) {
      for (size_t j = 0; j < n; ++j)
        std::fill_n(c + ldc * j, m, 0.0);
    } else if (beta != 1.0) {
      for (size_t j = 0; j < n; ++j)
        for (size_t i = 0; i < m; ++i)
          c[i + ldc * j] *= beta;
    }
    return;
  }
  const int im = static_cast<int>(m);
  const int in = static_cast<int>(n);
  const int ik = static_cast<int>(k);
  const int ilda = static_cast<int>(lda);
  const int ildb = static_cast<int>(ldb);
  const int ildc = static_cast<int>(ldc);
  ::dgemm_(transa, transb, &im, &in, &ik, &alpha, a, &ilda, b, &ildb, &beta, c, &ildc);
}

inline double blas_ddot(const size_t n, const double* a, const double* b) {
  if (n == 0) return 0.0;
  constexpr size_t max_chunk = 1000000000ull;
  double acc = 0.0;
  size_t off = 0;
  while (off < n) {
    const int chunk = static_cast<int>(std::min<size_t>(max_chunk, n - off));
    const int inc = 1;
    acc += ::ddot_(&chunk, a + off, &inc, b + off, &inc);
    off += static_cast<size_t>(chunk);
  }
  return acc;
}

inline std::mutex& den1_stripe_mutex(const size_t offset) {
  static std::array<std::mutex, 1024> stripes;
  return stripes[(offset >> 6) & 1023ull];
}

inline void add_tile_local(double* const base, const size_t off,
                           const double* const src, const size_t n,
                           const bool use_stripe_lock) {
  if (n == 0) return;
  double* const dst = base + off;
  if (use_stripe_lock) {
    std::lock_guard<std::mutex> lk(den1_stripe_mutex(off));
    for (size_t i = 0; i < n; ++i) dst[i] += src[i];
  } else {
    for (size_t i = 0; i < n; ++i) dst[i] += src[i];
  }
}

inline bool locate_2d(const Tensor_<double>& t, const Index& i0, const Index& i1,
                      size_t& off, size_t& sz) {
  if (!t.exists(i0, i1) || !t.is_local(i0, i1)) {
    off = 0;
    sz = 0;
    return false;
  }
  size_t rank = 0;
  std::tie(rank, off, sz) = t.storage_window().locate(generate_hash_key(i0, i1));
  (void)rank;
  return sz > 0;
}

inline bool locate_4d(const Tensor_<double>& t,
                      const Index& i0, const Index& i1,
                      const Index& i2, const Index& i3,
                      size_t& off, size_t& sz) {
  if (!t.exists(i0, i1, i2, i3) || !t.is_local(i0, i1, i2, i3)) {
    off = 0;
    sz = 0;
    return false;
  }
  size_t rank = 0;
  std::tie(rank, off, sz) = t.storage_window().locate(generate_hash_key(i0, i1, i2, i3));
  (void)rank;
  return sz > 0;
}

// Read-only view of L = a + alpha * b on local storage (zero full-tensor copy).
struct LinearTensorView {
  const Tensor_<double>* a = nullptr;
  const double* a_base = nullptr;
  const Tensor_<double>* b = nullptr;
  const double* b_base = nullptr;
  double alpha = 0.0;
  bool same_layout = false;

  LinearTensorView(const Tensor_<double>& ta, const double alp = 0.0,
                   const Tensor_<double>* tb = nullptr)
      : a(&ta),
        a_base(ta.storage_window().local_data()),
        b((tb != nullptr && alp != 0.0) ? tb : nullptr),
        b_base((tb != nullptr && alp != 0.0) ? tb->storage_window().local_data() : nullptr),
        alpha((tb != nullptr && alp != 0.0) ? alp : 0.0),
        same_layout((tb != nullptr && alp != 0.0) ? ta.same_storage_layout(*tb) : false) {}

  bool has_b() const { return b != nullptr; }

  // Locate block pointer pair (returns false if both a and b are absent/zero).
  bool get_ptrs_4d(const Index& i0, const Index& i1, const Index& i2, const Index& i3,
                   const double*& pa, const double*& pb, size_t& sz) const {
    size_t oa = 0, sa = 0;
    const bool ha = locate_4d(*a, i0, i1, i2, i3, oa, sa);
    pa = ha ? (a_base + oa) : nullptr;
    if (!b) {
      pb = nullptr;
      sz = sa;
      return ha;
    }
    if (same_layout) {
      pb = ha ? (b_base + oa) : nullptr;
      sz = sa;
      return ha;
    }
    size_t ob = 0, sb = 0;
    const bool hb = locate_4d(*b, i0, i1, i2, i3, ob, sb);
    pb = hb ? (b_base + ob) : nullptr;
    sz = ha ? sa : sb;
    return ha || hb;
  }

  void read_4d(const Index& i0, const Index& i1, const Index& i2, const Index& i3,
               double* const dst) const {
    const size_t n = i0.size() * i1.size() * i2.size() * i3.size();
    const double* pa = nullptr;
    const double* pb = nullptr;
    size_t sz = 0;
    if (!get_ptrs_4d(i0, i1, i2, i3, pa, pb, sz)) {
      std::fill_n(dst, n, 0.0);
      return;
    }
    if (pa && pb) {
      const double alp = alpha;
      for (size_t i = 0; i < n; ++i) dst[i] = pa[i] + alp * pb[i];
    } else if (pa) {
      std::copy_n(pa, n, dst);
    } else {
      const double alp = alpha;
      for (size_t i = 0; i < n; ++i) dst[i] = alp * pb[i];
    }
  }
};

// Flat RDM unpackers (handle both single-block and multi-block active_ ranges).
inline double unpack_rdm0(const Tensor_<double>* r0) {
  if (!r0 || r0->storage_window().localsize() == 0) return 0.0;
  return r0->storage_window().local_data()[0];
}

inline void unpack_rdm1(const Tensor_<double>* r1, const size_t nact, std::vector<double>& dst) {
  const size_t n2 = nact * nact;
  dst.assign(n2, 0.0);
  if (!r1 || n2 == 0) return;
  const std::vector<IndexRange> o = r1->indexrange();
  const double* const base = r1->storage_window().local_data();
  if (o[0].nblock() == 1 && o[1].nblock() == 1 &&
      o[0].front().size() == nact && o[1].front().size() == nact &&
      r1->storage_window().localsize() == n2) {
    std::copy_n(base, n2, dst.data());
    return;
  }
  const size_t off0 = o[0].front().offset(), off1 = o[1].front().offset();
  for (const auto& i1 : o[1].range())
    for (const auto& i0 : o[0].range()) {
      size_t boff = 0, bsz = 0;
      if (!locate_2d(*r1, i0, i1, boff, bsz)) continue;
      const double* const blk = base + boff;
      for (size_t io1 = 0; io1 < i1.size(); ++io1)
        std::copy_n(blk + i0.size() * io1, i0.size(),
                    dst.data() + (i0.offset() - off0) + nact * (io1 + i1.offset() - off1));
    }
}

inline void unpack_rdm2(const Tensor_<double>* r2, const size_t nact, std::vector<double>& dst) {
  const size_t n2 = nact * nact, n4 = n2 * n2;
  dst.assign(n4, 0.0);
  if (!r2 || n4 == 0) return;
  const std::vector<IndexRange> o = r2->indexrange();
  const double* const base = r2->storage_window().local_data();
  if (o[0].nblock() == 1 && o[1].nblock() == 1 && o[2].nblock() == 1 && o[3].nblock() == 1 &&
      o[0].front().size() == nact && o[1].front().size() == nact &&
      o[2].front().size() == nact && o[3].front().size() == nact &&
      r2->storage_window().localsize() == n4) {
    std::copy_n(base, n4, dst.data());
    return;
  }
  const size_t off0 = o[0].front().offset(), off1 = o[1].front().offset();
  const size_t off2 = o[2].front().offset(), off3 = o[3].front().offset();
  for (const auto& i3 : o[3].range())
    for (const auto& i2 : o[2].range())
      for (const auto& i1 : o[1].range())
        for (const auto& i0 : o[0].range()) {
          size_t boff = 0, bsz = 0;
          if (!locate_4d(*r2, i0, i1, i2, i3, boff, bsz)) continue;
          const double* const blk = base + boff;
          for (size_t io3 = 0; io3 < i3.size(); ++io3)
            for (size_t io2 = 0; io2 < i2.size(); ++io2)
              for (size_t io1 = 0; io1 < i1.size(); ++io1)
                std::copy_n(blk + i0.size() * (io1 + i1.size() * (io2 + i2.size() * io3)), i0.size(),
                            dst.data() + (i0.offset() - off0) + nact * ((io1 + i1.offset() - off1)
                            + nact * ((io2 + i2.offset() - off2) + nact * (io3 + i3.offset() - off3))));
        }
}

inline void unpack_rdm3(const Tensor_<double>* r3, const size_t nact, std::vector<double>& dst) {
  const size_t n2 = nact * nact, n6 = n2 * n2 * n2;
  dst.assign(n6, 0.0);
  if (!r3 || n6 == 0) return;
  const std::vector<IndexRange> o = r3->indexrange();
  const double* const base = r3->storage_window().local_data();
  const int nth = ::bagel::thread_budget::worker_threads();
  if (o[0].nblock() == 1 && o[1].nblock() == 1 && o[2].nblock() == 1 &&
      o[3].nblock() == 1 && o[4].nblock() == 1 && o[5].nblock() == 1 &&
      o[0].front().size() == nact && o[1].front().size() == nact && o[2].front().size() == nact &&
      o[3].front().size() == nact && o[4].front().size() == nact && o[5].front().size() == nact &&
      r3->storage_window().localsize() == n6) {
    double* const dp = dst.data();
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && n6 >= 16384)
#endif
    for (size_t i = 0; i < n6; ++i) dp[i] = base[i];
    return;
  }
  const size_t off0 = o[0].front().offset(), off1 = o[1].front().offset();
  const size_t off2 = o[2].front().offset(), off3 = o[3].front().offset();
  const size_t off4 = o[4].front().offset(), off5 = o[5].front().offset();
  for (const auto& i5 : o[5].range())
    for (const auto& i4 : o[4].range())
      for (const auto& i3 : o[3].range())
        for (const auto& i2 : o[2].range())
          for (const auto& i1 : o[1].range())
            for (const auto& i0 : o[0].range()) {
              if (!r3->exists(i0, i1, i2, i3, i4, i5) || !r3->is_local(i0, i1, i2, i3, i4, i5)) continue;
              const size_t boff = std::get<1>(r3->storage_window().locate(generate_hash_key(i0, i1, i2, i3, i4, i5)));
              const double* const blk = base + boff;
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

// Zero-copy dot product between flat RDM-ordered (d0, d1, d2, d3) and local SMITH rdm0..3 tensors.
inline double dot_flat_with_rdm_tensors(
    const double d0, const std::vector<double>& d1,
    const std::vector<double>& d2, const std::vector<double>& d3,
    const Tensor_<double>& r0, const Tensor_<double>& r1,
    const Tensor_<double>& r2, const Tensor_<double>& r3,
    const size_t nact) {
  double sum = d0 * unpack_rdm0(&r0);
  const size_t n2 = nact * nact;
  const size_t n4 = n2 * n2;
  const size_t n6 = n4 * n2;
  if (nact == 0) return sum;

  // Rank-2
  {
    const std::vector<IndexRange> o = r1.indexrange();
    const double* const base = r1.storage_window().local_data();
    if (o[0].nblock() == 1 && o[1].nblock() == 1 &&
        o[0].front().size() == nact && o[1].front().size() == nact &&
        r1.storage_window().localsize() == n2) {
      sum += blas_ddot(n2, d1.data(), base);
    } else {
      const size_t off0 = o[0].front().offset(), off1 = o[1].front().offset();
      for (const auto& i1 : o[1].range())
        for (const auto& i0 : o[0].range()) {
          size_t boff = 0, bsz = 0;
          if (!locate_2d(r1, i0, i1, boff, bsz)) continue;
          const double* const blk = base + boff;
          for (size_t io1 = 0; io1 < i1.size(); ++io1)
            sum += blas_ddot(i0.size(),
                             d1.data() + (i0.offset() - off0) + nact * (io1 + i1.offset() - off1),
                             blk + i0.size() * io1);
        }
    }
  }
  // Rank-4
  {
    const std::vector<IndexRange> o = r2.indexrange();
    const double* const base = r2.storage_window().local_data();
    if (o[0].nblock() == 1 && o[1].nblock() == 1 && o[2].nblock() == 1 && o[3].nblock() == 1 &&
        o[0].front().size() == nact && o[1].front().size() == nact &&
        o[2].front().size() == nact && o[3].front().size() == nact &&
        r2.storage_window().localsize() == n4) {
      sum += blas_ddot(n4, d2.data(), base);
    } else {
      const size_t off0 = o[0].front().offset(), off1 = o[1].front().offset();
      const size_t off2 = o[2].front().offset(), off3 = o[3].front().offset();
      for (const auto& i3 : o[3].range())
        for (const auto& i2 : o[2].range())
          for (const auto& i1 : o[1].range())
            for (const auto& i0 : o[0].range()) {
              size_t boff = 0, bsz = 0;
              if (!locate_4d(r2, i0, i1, i2, i3, boff, bsz)) continue;
              const double* const blk = base + boff;
              for (size_t io3 = 0; io3 < i3.size(); ++io3)
                for (size_t io2 = 0; io2 < i2.size(); ++io2)
                  for (size_t io1 = 0; io1 < i1.size(); ++io1)
                    sum += blas_ddot(i0.size(),
                                     d2.data() + (i0.offset() - off0) + nact * ((io1 + i1.offset() - off1)
                                     + nact * ((io2 + i2.offset() - off2) + nact * (io3 + i3.offset() - off3))),
                                     blk + i0.size() * (io1 + i1.size() * (io2 + i2.size() * io3)));
            }
    }
  }
  // Rank-6
  {
    const std::vector<IndexRange> o = r3.indexrange();
    const double* const base = r3.storage_window().local_data();
    if (o[0].nblock() == 1 && o[1].nblock() == 1 && o[2].nblock() == 1 &&
        o[3].nblock() == 1 && o[4].nblock() == 1 && o[5].nblock() == 1 &&
        o[0].front().size() == nact && o[1].front().size() == nact && o[2].front().size() == nact &&
        o[3].front().size() == nact && o[4].front().size() == nact && o[5].front().size() == nact &&
        r3.storage_window().localsize() == n6) {
      sum += blas_ddot(n6, d3.data(), base);
    } else {
      const size_t off0 = o[0].front().offset(), off1 = o[1].front().offset();
      const size_t off2 = o[2].front().offset(), off3 = o[3].front().offset();
      const size_t off4 = o[4].front().offset(), off5 = o[5].front().offset();
      for (const auto& i5 : o[5].range())
        for (const auto& i4 : o[4].range())
          for (const auto& i3 : o[3].range())
            for (const auto& i2 : o[2].range())
              for (const auto& i1 : o[1].range())
                for (const auto& i0 : o[0].range()) {
                  if (!r3.exists(i0, i1, i2, i3, i4, i5) || !r3.is_local(i0, i1, i2, i3, i4, i5)) continue;
                  const size_t boff = std::get<1>(r3.storage_window().locate(generate_hash_key(i0, i1, i2, i3, i4, i5)));
                  const double* const blk = base + boff;
                  for (size_t io5 = 0; io5 < i5.size(); ++io5)
                    for (size_t io4 = 0; io4 < i4.size(); ++io4)
                      for (size_t io3 = 0; io3 < i3.size(); ++io3)
                        for (size_t io2 = 0; io2 < i2.size(); ++io2)
                          for (size_t io1 = 0; io1 < i1.size(); ++io1)
                            sum += blas_ddot(i0.size(),
                                             d3.data() + (i0.offset() - off0) + nact * ((io1 + i1.offset() - off1)
                                             + nact * ((io2 + i2.offset() - off2) + nact * ((io3 + i3.offset() - off3)
                                             + nact * ((io4 + i4.offset() - off4) + nact * (io5 + i5.offset() - off5))))),
                                             blk + i0.size() * (io1 + i1.size() * (io2 + i2.size() * (io3 + i3.size() * (io4 + i4.size() * io5)))));
                }
    }
  }
  return sum;
}

// =========================================================================
// Exact Gamma-on-the-fly scatter helpers (verbatim match to SMITH3 deci2q/3q)
// =========================================================================

// Task472 & Task498: I(x1, x0, x3, x2) -> Gamma111
inline void scatter_G111(const double* const I, const size_t n,
                         double& d0, double* const d1, double* const d2) {
  const size_t n2 = n * n, n3 = n2 * n;
  for (size_t x2 = 0; x2 < n; ++x2) {
    for (size_t x1 = 0; x1 < n; ++x1) {
      for (size_t x3 = 0; x3 < n; ++x3) {
        const size_t b_i = x1 + n * (n * (x3 + n * x2));
        for (size_t x0 = 0; x0 < n; ++x0) {
          const double v = I[b_i + n * x0];
          d2[x0 + n * (x3 + n * (x1 + n * x2))] += v;
          if (x0 == x2) {
            d1[x1 + n * x3] += v;
            if (x1 == x3) d0 += -2.0 * v;
          }
          if (x0 == x3) {
            d1[x1 + n * x2] += -2.0 * v;
            if (x1 == x2) d0 += 4.0 * v;
          }
          if (x1 == x2) d1[x0 + n * x3] += -2.0 * v;
          if (x1 == x3) d1[x0 + n * x2] += v;
        }
      }
    }
  }
  (void)n3;
}

// Task474 & Task502: I(x2, x1, x0, x5, x4, x3) -> Gamma116
inline void scatter_G116(const double* const I, const size_t n,
                         double* const d1, double* const d2, double* const d3) {
  const size_t n2 = n * n, n3 = n2 * n, n4 = n3 * n, n5 = n4 * n;
  const int nth = ::bagel::thread_budget::worker_threads();
  // Rank-6 write: d3(x5,x4,x2,x3,x1,x0) -= I(x2,x1,x0,x5,x4,x3) (disjoint by x0)
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && n >= 6)
#endif
  for (size_t x0 = 0; x0 < n; ++x0) {
    for (size_t x1 = 0; x1 < n; ++x1) {
      for (size_t x3 = 0; x3 < n; ++x3) {
        for (size_t x2 = 0; x2 < n; ++x2) {
          const size_t i_base = x2 + n * x1 + n2 * x0 + n5 * x3;
          const size_t d_base = n2 * x2 + n3 * x3 + n4 * x1 + n5 * x0;
          for (size_t x4 = 0; x4 < n; ++x4) {
            const double* const ip = I + i_base + n4 * x4;
            double* const dp = d3 + d_base + n * x4;
            for (size_t x5 = 0; x5 < n; ++x5)
              dp[x5] -= ip[n3 * x5];
          }
        }
      }
    }
  }
  // Rank-2 & Rank-4 delta contractions (fast O(n^5))
  for (size_t x0 = 0; x0 < n; ++x0) {
    for (size_t x3 = 0; x3 < n; ++x3) {
      for (size_t x4 = 0; x4 < n; ++x4) {
        // x2 == x4, x1 == x3 -> d1(x5, x0) -= I(x4, x3, x0, x5, x4, x3)
        // x2 == x3, x1 == x4 -> d1(x5, x0) += 2 * I(x3, x4, x0, x5, x4, x3)
        const size_t i_a = x4 + n * x3 + n2 * x0 + n4 * x4 + n5 * x3;
        const size_t i_b = x3 + n * x4 + n2 * x0 + n4 * x4 + n5 * x3;
        for (size_t x5 = 0; x5 < n; ++x5)
          d1[x5 + n * x0] += -I[i_a + n3 * x5] + 2.0 * I[i_b + n3 * x5];
      }
    }
  }
  for (size_t x0 = 0; x0 < n; ++x0) {
    for (size_t x2 = 0; x2 < n; ++x2) {
      for (size_t x4 = 0; x4 < n; ++x4) {
        double* const d2_20 = d2 + n2 * x2 + n3 * x0 + n * x4;
        for (size_t x3 = 0; x3 < n; ++x3) {
          // x1 == x3 -> d2(x5, x4, x2, x0) -= I(x2, x3, x0, x5, x4, x3)
          const size_t i_1 = x2 + n * x3 + n2 * x0 + n4 * x4 + n5 * x3;
          for (size_t x5 = 0; x5 < n; ++x5) d2_20[x5] -= I[i_1 + n3 * x5];
          // x1 == x4 -> d2(x5, x0, x2, x3) -= I(x2, x4, x0, x5, x4, x3)
          const size_t i_2 = x2 + n * x4 + n2 * x0 + n4 * x4 + n5 * x3;
          double* const d2_23 = d2 + n * x0 + n2 * x2 + n3 * x3;
          for (size_t x5 = 0; x5 < n; ++x5) d2_23[x5] -= I[i_2 + n3 * x5];
        }
      }
    }
    for (size_t x1 = 0; x1 < n; ++x1) {
      for (size_t x4 = 0; x4 < n; ++x4) {
        double* const d2_410 = d2 + n * x4 + n2 * x1 + n3 * x0;
        for (size_t x3 = 0; x3 < n; ++x3) {
          // x2 == x3 -> d2(x5, x4, x1, x0) += 2 * I(x3, x1, x0, x5, x4, x3)
          const size_t i_3 = x3 + n * x1 + n2 * x0 + n4 * x4 + n5 * x3;
          for (size_t x5 = 0; x5 < n; ++x5) d2_410[x5] += 2.0 * I[i_3 + n3 * x5];
          // x2 == x4 -> d2(x5, x3, x1, x0) -= I(x4, x1, x0, x5, x4, x3)
          const size_t i_4 = x4 + n * x1 + n2 * x0 + n4 * x4 + n5 * x3;
          double* const d2_310 = d2 + n * x3 + n2 * x1 + n3 * x0;
          for (size_t x5 = 0; x5 < n; ++x5) d2_310[x5] -= I[i_4 + n3 * x5];
        }
      }
    }
  }
}

// Task500: I(x2, x1, x0, x5, x4, x3) -> Gamma217
inline void scatter_G217(const double* const I, const size_t n,
                         double* const d1, double* const d2, double* const d3) {
  const size_t n2 = n * n, n3 = n2 * n, n4 = n3 * n, n5 = n4 * n;
  const int nth = ::bagel::thread_budget::worker_threads();
  // Rank-6 write: d3(x2,x5,x4,x3,x1,x0) -= I(x2,x1,x0,x5,x4,x3) (disjoint by x0)
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && n >= 6)
#endif
  for (size_t x0 = 0; x0 < n; ++x0) {
    for (size_t x1 = 0; x1 < n; ++x1) {
      for (size_t x3 = 0; x3 < n; ++x3) {
        for (size_t x4 = 0; x4 < n; ++x4) {
          for (size_t x5 = 0; x5 < n; ++x5) {
            const double* const ip = I + n * x1 + n2 * x0 + n3 * x5 + n4 * x4 + n5 * x3;
            double* const dp = d3 + n * x5 + n2 * x4 + n3 * x3 + n4 * x1 + n5 * x0;
            for (size_t x2 = 0; x2 < n; ++x2)
              dp[x2] -= ip[x2];
          }
        }
      }
    }
  }
  // Rank-2 & Rank-4 delta contractions (verbatim Task500)
  for (size_t x0 = 0; x0 < n; ++x0) {
    for (size_t x3 = 0; x3 < n; ++x3) {
      for (size_t x5 = 0; x5 < n; ++x5) {
        for (size_t x4 = 0; x4 < n; ++x4) {
          // x2==x5 && x1==x3 -> d1(x4,x0) += 2*I(x5,x3,x0,x5,x4,x3)
          d1[x4 + n * x0] += 2.0 * I[x5 + n * x3 + n2 * x0 + n3 * x5 + n4 * x4 + n5 * x3];
          // x2==x3 && x1==x5 -> d1(x4,x0) -= I(x3,x5,x0,x5,x4,x3)
          d1[x4 + n * x0] -= I[x3 + n * x5 + n2 * x0 + n3 * x5 + n4 * x4 + n5 * x3];
        }
        // x4==x5 && x1==x3 -> d1(x2,x0) -= I(x2,x3,x0,x5,x5,x3)
        const double* const ip1 = I + n * x3 + n2 * x0 + n3 * x5 + n4 * x5 + n5 * x3;
        for (size_t x2 = 0; x2 < n; ++x2) d1[x2 + n * x0] -= ip1[x2];
        // x2==x3 && x4==x5 -> d1(x1,x0) += 2*I(x3,x1,x0,x5,x5,x3)
        const size_t base2 = x3 + n2 * x0 + n3 * x5 + n4 * x5 + n5 * x3;
        for (size_t x1 = 0; x1 < n; ++x1) d1[x1 + n * x0] += 2.0 * I[base2 + n * x1];
      }
    }
    for (size_t x3 = 0; x3 < n; ++x3) {
      for (size_t x4 = 0; x4 < n; ++x4) {
        for (size_t x5 = 0; x5 < n; ++x5) {
          // x1==x5 -> d2(x4,x3,x2,x0) -= I(x2,x5,x0,x5,x4,x3)
          const double* const ip_a = I + n * x5 + n2 * x0 + n3 * x5 + n4 * x4 + n5 * x3;
          for (size_t x2 = 0; x2 < n; ++x2)
            d2[x4 + n * (x3 + n * (x2 + n * x0))] -= ip_a[x2];
          // x2==x5 -> d2(x4,x3,x1,x0) += 2*I(x5,x1,x0,x5,x4,x3)
          const size_t b_b = x5 + n2 * x0 + n3 * x5 + n4 * x4 + n5 * x3;
          for (size_t x1 = 0; x1 < n; ++x1)
            d2[x4 + n * (x3 + n * (x1 + n * x0))] += 2.0 * I[b_b + n * x1];
          // x1==x3 -> d2(x2,x5,x4,x0) -= I(x2,x3,x0,x5,x4,x3)
          const double* const ip_c = I + n * x3 + n2 * x0 + n3 * x5 + n4 * x4 + n5 * x3;
          double* const dp_c = d2 + n * x5 + n2 * x4 + n3 * x0;
          for (size_t x2 = 0; x2 < n; ++x2) dp_c[x2] -= ip_c[x2];
          // x2==x3 -> d2(x4,x5,x1,x0) -= I(x3,x1,x0,x5,x4,x3)
          const size_t b_d = x3 + n2 * x0 + n3 * x5 + n4 * x4 + n5 * x3;
          for (size_t x1 = 0; x1 < n; ++x1)
            d2[x4 + n * (x5 + n * (x1 + n * x0))] -= I[b_d + n * x1];
        }
      }
    }
    for (size_t x1 = 0; x1 < n; ++x1) {
      for (size_t x3 = 0; x3 < n; ++x3) {
        double* const dp_e = d2 + n * x3 + n2 * x1 + n3 * x0;
        for (size_t x5 = 0; x5 < n; ++x5) {
          // x4==x5 -> d2(x2,x3,x1,x0) -= I(x2,x1,x0,x5,x5,x3)
          const double* const ip_e = I + n * x1 + n2 * x0 + n3 * x5 + n4 * x5 + n5 * x3;
          for (size_t x2 = 0; x2 < n; ++x2) dp_e[x2] -= ip_e[x2];
        }
      }
    }
  }
}

// Task476 & Task504: I(x0, x1) -> Gamma126
inline void scatter_G126(const double* const I, const size_t n,
                         double& d0, double* const d1) {
  for (size_t x1 = 0; x1 < n; ++x1) {
    for (size_t x0 = 0; x0 < n; ++x0) {
      const double v = I[x0 + n * x1];
      d1[x0 + n * x1] -= v;
      if (x0 == x1) d0 += 2.0 * v;
    }
  }
}

// Task479 & Task515: I(x1, x0, x3, x2) -> Gamma142
inline void scatter_G142(const double* const I, const size_t n,
                         double* const d1, double* const d2) {
  for (size_t x2 = 0; x2 < n; ++x2) {
    for (size_t x1 = 0; x1 < n; ++x1) {
      for (size_t x0 = 0; x0 < n; ++x0) {
        for (size_t x3 = 0; x3 < n; ++x3) {
          const double v = I[x1 + n * (x0 + n * (x3 + n * x2))];
          d2[x3 + n * (x0 + n * (x1 + n * x2))] -= v;
          if (x1 == x2) d1[x3 + n * x0] += 2.0 * v;
        }
      }
    }
  }
}

// Task481 & Task507: I(x1, x0, x3, x2) -> Gamma145
inline void scatter_G145(const double* const I, const size_t n,
                         double* const d1, double* const d2) {
  for (size_t x0 = 0; x0 < n; ++x0) {
    for (size_t x1 = 0; x1 < n; ++x1) {
      for (size_t x2 = 0; x2 < n; ++x2) {
        for (size_t x3 = 0; x3 < n; ++x3) {
          const double v = I[x1 + n * (x0 + n * (x3 + n * x2))];
          d2[x3 + n * (x2 + n * (x1 + n * x0))] += v;
          if (x1 == x2) d1[x3 + n * x0] += v;
        }
      }
    }
  }
}

// Task513: I(x1, x0, x3, x2) -> Gamma139
inline void scatter_G139(const double* const I, const size_t n,
                         double* const d1, double* const d2) {
  for (size_t x0 = 0; x0 < n; ++x0) {
    for (size_t x2 = 0; x2 < n; ++x2) {
      for (size_t x3 = 0; x3 < n; ++x3) {
        const size_t i_base = n * (x0 + n * (x3 + n * x2));
        double* const dp = d2 + n * (x3 + n * (x2 + n * x0));
        for (size_t x1 = 0; x1 < n; ++x1) {
          const double v = I[x1 + i_base];
          dp[x1] += v;
          if (x1 == x3) d1[x2 + n * x0] += -2.0 * v;
          if (x2 == x3) d1[x1 + n * x0] += v;
        }
      }
    }
  }
}

// Task517: I(x1, x0, x3, x2) -> Gamma117
inline void scatter_G117(const double* const I, const size_t n,
                         double* const d1, double* const d2) {
  for (size_t x0 = 0; x0 < n; ++x0) {
    for (size_t x1 = 0; x1 < n; ++x1) {
      for (size_t x3 = 0; x3 < n; ++x3) {
        for (size_t x2 = 0; x2 < n; ++x2) {
          const double v = I[x1 + n * (x0 + n * (x3 + n * x2))];
          d2[x2 + n * (x3 + n * (x1 + n * x0))] -= v;
          if (x1 == x3) d1[x2 + n * x0] -= v;
          if (x2 == x3) d1[x1 + n * x0] += 2.0 * v;
        }
      }
    }
  }
}

// Task485 & Task520: I(x2, x1, x0, x5, x4, x3) -> Gamma169
inline void scatter_G169(const double* const I, const size_t n,
                         double* const d2, double* const d3) {
  const size_t n2 = n * n, n3 = n2 * n, n4 = n3 * n, n5 = n4 * n;
  const int nth = ::bagel::thread_budget::worker_threads();
  // d3(x5, x0, x4, x3, x2, x1) += I(x2, x1, x0, x5, x4, x3) (disjoint by x1)
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && n >= 6)
#endif
  for (size_t x1 = 0; x1 < n; ++x1) {
    for (size_t x2 = 0; x2 < n; ++x2) {
      for (size_t x3 = 0; x3 < n; ++x3) {
        for (size_t x4 = 0; x4 < n; ++x4) {
          for (size_t x0 = 0; x0 < n; ++x0) {
            const size_t ib = x2 + n * x1 + n2 * x0 + n4 * x4 + n5 * x3;
            double* const dp = d3 + n * x0 + n2 * x4 + n3 * x3 + n4 * x2 + n5 * x1;
            for (size_t x5 = 0; x5 < n; ++x5)
              dp[x5] += I[ib + n3 * x5];
          }
        }
      }
    }
  }
  // x2 == x3 -> d2(x5, x0, x4, x1) += I(x3, x1, x0, x5, x4, x3)
  for (size_t x1 = 0; x1 < n; ++x1) {
    for (size_t x4 = 0; x4 < n; ++x4) {
      for (size_t x0 = 0; x0 < n; ++x0) {
        double* const dp = d2 + n * x0 + n2 * x4 + n3 * x1;
        for (size_t x3 = 0; x3 < n; ++x3) {
          const size_t ib = x3 + n * x1 + n2 * x0 + n4 * x4 + n5 * x3;
          for (size_t x5 = 0; x5 < n; ++x5)
            dp[x5] += I[ib + n3 * x5];
        }
      }
    }
  }
}

// Task522: I(x2, x1, x0, x5, x4, x3) -> Gamma167
inline void scatter_G167(const double* const I, const size_t n,
                         double* const d2, double* const d3) {
  const size_t n2 = n * n, n3 = n2 * n, n4 = n3 * n, n5 = n4 * n;
  const int nth = ::bagel::thread_budget::worker_threads();
  // d3(x5, x4, x3, x0, x2, x1) += I(x2, x1, x0, x5, x4, x3) (disjoint by x1)
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && n >= 6)
#endif
  for (size_t x1 = 0; x1 < n; ++x1) {
    for (size_t x2 = 0; x2 < n; ++x2) {
      for (size_t x0 = 0; x0 < n; ++x0) {
        for (size_t x3 = 0; x3 < n; ++x3) {
          for (size_t x4 = 0; x4 < n; ++x4) {
            const size_t ib = x2 + n * x1 + n2 * x0 + n4 * x4 + n5 * x3;
            double* const dp = d3 + n * x4 + n2 * x3 + n3 * x0 + n4 * x2 + n5 * x1;
            for (size_t x5 = 0; x5 < n; ++x5)
              dp[x5] += I[ib + n3 * x5];
          }
        }
      }
    }
  }
  // x2 == x4 -> d2(x5, x1, x3, x0) += I(x4, x1, x0, x5, x4, x3)
  // x3 == x4 -> d2(x5, x0, x2, x1) += I(x2, x1, x0, x5, x4, x4)
  for (size_t x0 = 0; x0 < n; ++x0) {
    for (size_t x3 = 0; x3 < n; ++x3) {
      for (size_t x1 = 0; x1 < n; ++x1) {
        double* const dp = d2 + n * x1 + n2 * x3 + n3 * x0;
        for (size_t x4 = 0; x4 < n; ++x4) {
          const size_t ib = x4 + n * x1 + n2 * x0 + n4 * x4 + n5 * x3;
          for (size_t x5 = 0; x5 < n; ++x5) dp[x5] += I[ib + n3 * x5];
        }
      }
    }
  }
  for (size_t x1 = 0; x1 < n; ++x1) {
    for (size_t x2 = 0; x2 < n; ++x2) {
      for (size_t x0 = 0; x0 < n; ++x0) {
        double* const dp = d2 + n * x0 + n2 * x2 + n3 * x1;
        for (size_t x4 = 0; x4 < n; ++x4) {
          const size_t ib = x2 + n * x1 + n2 * x0 + n4 * x4 + n5 * x4;
          for (size_t x5 = 0; x5 < n; ++x5) dp[x5] += I[ib + n3 * x5];
        }
      }
    }
  }
}

// Task491 & Task528: I(x0, x1) -> d1(x1, x0) += I(x0, x1)
inline void scatter_G148(const double* const I, const size_t n, double* const d1) {
  for (size_t x1 = 0; x1 < n; ++x1)
    for (size_t x0 = 0; x0 < n; ++x0)
      d1[x1 + n * x0] += I[x0 + n * x1];
}

// Task494 & Task533: I(x1, x0, x3, x2) -> d2(x3, x0, x2, x1) += I(x1, x0, x3, x2)
inline void scatter_G170(const double* const I, const size_t n, double* const d2) {
  for (size_t x1 = 0; x1 < n; ++x1)
    for (size_t x2 = 0; x2 < n; ++x2)
      for (size_t x0 = 0; x0 < n; ++x0)
        for (size_t x3 = 0; x3 < n; ++x3)
          d2[x3 + n * (x0 + n * (x2 + n * x1))] += I[x1 + n * (x0 + n * (x3 + n * x2))];
}

// Helper: gather view(all_x, b1, b2, b3) into contiguous dst[x + nact*(i1 + n1*(i2 + n2*i3))]
inline void gather_x0(const LinearTensorView& v, const IndexRange& active, const size_t nact,
                      const Index& b1, const Index& b2, const Index& b3, double* const dst) {
  const size_t n123 = b1.size() * b2.size() * b3.size();
  const size_t a_off = active.front().offset();
  if (active.nblock() == 1) {
    v.read_4d(active.front(), b1, b2, b3, dst);
    return;
  }
  std::fill_n(dst, nact * n123, 0.0);
  for (const auto& bx : active.range()) {
    const double* pa = nullptr;
    const double* pb = nullptr;
    size_t sz = 0;
    if (!v.get_ptrs_4d(bx, b1, b2, b3, pa, pb, sz)) continue;
    const size_t nx = bx.size();
    const size_t xo = bx.offset() - a_off;
    const double alp = v.alpha;
    for (size_t k = 0; k < n123; ++k) {
      double* const dp = dst + xo + nact * k;
      if (pa && pb) {
        const double* const rp = pa + nx * k;
        const double* const qp = pb + nx * k;
        for (size_t ix = 0; ix < nx; ++ix) dp[ix] = rp[ix] + alp * qp[ix];
      } else if (pa) {
        std::copy_n(pa + nx * k, nx, dp);
      } else {
        const double* const qp = pb + nx * k;
        for (size_t ix = 0; ix < nx; ++ix) dp[ix] = alp * qp[ix];
      }
    }
  }
}

// Helper: gather view(b0, b1, b2, all_x) into contiguous dst[i0 + n0*(i1 + n1*(i2 + n2*x))]
inline void gather_x3(const LinearTensorView& v, const Index& b0, const Index& b1, const Index& b2,
                      const IndexRange& active, const size_t nact, double* const dst) {
  const size_t n012 = b0.size() * b1.size() * b2.size();
  const size_t a_off = active.front().offset();
  if (active.nblock() == 1) {
    v.read_4d(b0, b1, b2, active.front(), dst);
    return;
  }
  std::fill_n(dst, n012 * nact, 0.0);
  for (const auto& bx : active.range()) {
    const size_t xo = bx.offset() - a_off;
    v.read_4d(b0, b1, b2, bx, dst + n012 * xo);
  }
}

// Per-thread RAII guard for OpenMP nthreads-var ICV (used around density_four kernels
// that issue `#pragma omp parallel for` without explicit `num_threads(...)`).
struct ScopedOmpNumThreads {
#ifdef _OPENMP
  int prev_;
  bool changed_;
  explicit ScopedOmpNumThreads(const int n) : prev_(omp_get_max_threads()), changed_(false) {
    if (n > 0 && n != prev_) {
      omp_set_num_threads(n);
      changed_ = true;
    }
  }
  ~ScopedOmpNumThreads() {
    if (changed_) omp_set_num_threads(prev_);
  }
#else
  explicit ScopedOmpNumThreads(const int) {}
#endif
  ScopedOmpNumThreads(const ScopedOmpNumThreads&) = delete;
  ScopedOmpNumThreads& operator=(const ScopedOmpNumThreads&) = delete;
};

struct SubIndex {
  Index blk;
  size_t lo;
  size_t len;
  size_t glob_off;
  SubIndex(const Index& b, const size_t lo_, const size_t len_, const size_t g_)
      : blk(b), lo(lo_), len(len_), glob_off(g_) {}
};

inline std::vector<SubIndex> split_index_range(const IndexRange& range, const size_t max_chunk) {
  std::vector<SubIndex> out;
  if (range.nblock() == 0) return out;
  const size_t base_off = range.front().offset();
  const size_t step = (max_chunk > 0) ? max_chunk : static_cast<size_t>(1);
  for (const auto& b : range.range()) {
    const size_t n = b.size();
    const size_t boff = b.offset() - base_off;
    for (size_t lo = 0; lo < n; lo += step) {
      const size_t len = std::min<size_t>(step, n - lo);
      out.emplace_back(b, lo, len, boff + lo);
    }
  }
  return out;
}

inline void add_inplace(std::vector<double>& dst, const std::vector<double>& src) {
  const size_t n = src.size();
  double* const d = dst.data();
  const double* const s = src.data();
  for (size_t i = 0; i < n; ++i) d[i] += s[i];
}

} // namespace impl

// =========================================================================
// 1. Direct BLAS-3 density1q (Task252..258), zero temp RMAWindows, zero rdm3
//    Wave 6: optional fused (vden1, vrdm1, vrdm2) computes both symmetric den1
//    and antisymmetric vden1 in ONE single pass over L/T tiles for NACME!
// =========================================================================
inline void eval_density1_fast(
    Tensor_<double>& den1,
    const bool reset,
    const Tensor_<double>* rdm1,
    const Tensor_<double>* rdm2,
    const Tensor_<double>& l2_a,
    const double alpha,
    const Tensor_<double>* l2_b,
    const IndexRange& closed,
    const IndexRange& active,
    const IndexRange& virt,
    Tensor_<double>* vden1 = nullptr,
    const bool reset_v = false,
    const Tensor_<double>* vrdm1 = nullptr,
    const Tensor_<double>* vrdm2 = nullptr) {
  if (reset) den1.zero();
  if (vden1 && reset_v) vden1->zero();
  const size_t nact = static_cast<size_t>(active.size());
  if (nact == 0) return;
  const size_t n2 = nact * nact, n3 = n2 * nact;
  const bool do_v = (vden1 != nullptr && vrdm1 != nullptr && vrdm2 != nullptr);

  std::vector<double> r1, r2, vr1, vr2;
  impl::unpack_rdm1(rdm1, nact, r1);
  impl::unpack_rdm2(rdm2, nact, r2);
  if (do_v) {
    impl::unpack_rdm1(vrdm1, nact, vr1);
    impl::unpack_rdm2(vrdm2, nact, vr2);
  }
  const impl::LinearTensorView lv(l2_a, alpha, l2_b);
  const size_t a_off = active.front().offset();
  const int nth = ::bagel::thread_budget::worker_threads();

  std::vector<const RMAWindow<double>*> in_wins;
  std::vector<RMAWindow<double>*> out_wins;
  in_wins.push_back(&den1.storage_window());
  out_wins.push_back(&den1.storage_window());
  if (do_v) {
    in_wins.push_back(&vden1->storage_window());
    out_wins.push_back(&vden1->storage_window());
  }

  RMAWindow<double>::visit_local(
      in_wins, out_wins,
      [&](size_t, const std::vector<const double*>&, const std::vector<double*>& outp) {
        double* const den_base = outp[0];
        double* const vden_base = do_v ? outp[1] : nullptr;

        // 1) (c1, x0): Task252/253: den1(c1,x0) += sum_{x3,x2,x1} G12(x3,x2,x0,x1)*L(x3,x2,c1,x1)
        if (closed.nblock() > 0) {
          const size_t n_rhs = do_v ? (2 * nact) : nact;
          std::vector<double> G12_p(n3 * n_rhs, 0.0);
          for (size_t x0 = 0; x0 < nact; ++x0)
            for (size_t x1 = 0; x1 < nact; ++x1)
              for (size_t x2 = 0; x2 < nact; ++x2)
                for (size_t x3 = 0; x3 < nact; ++x3) {
                  double v = -r2[x3 + nact * (x2 + nact * (x0 + nact * x1))];
                  if (x0 == x1) v += 2.0 * r1[x3 + nact * x2];
                  if (x0 == x2) v -= r1[x3 + nact * x1];
                  G12_p[x3 + nact * (x2 + nact * x1) + n3 * x0] = v;
                  if (do_v) {
                    double vv = -vr2[x3 + nact * (x2 + nact * (x0 + nact * x1))];
                    if (x0 == x1) vv += 2.0 * vr1[x3 + nact * x2];
                    if (x0 == x2) vv -= vr1[x3 + nact * x1];
                    G12_p[x3 + nact * (x2 + nact * x1) + n3 * (nact + x0)] = vv;
                  }
                }
          const auto& cblocks = closed.range();
          const size_t ncblk = cblocks.size();
          const int nt_cx = (nth > 1 && ncblk >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), ncblk)) : 1;
#ifdef _OPENMP
          #pragma omp parallel num_threads(nt_cx) proc_bind(close) if (nt_cx > 1)
#endif
          {
            ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(nt_cx > 1 ? 1 : nth);
            std::vector<double> Lp, out_cx;
#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 1)
#endif
            for (size_t ic = 0; ic < ncblk; ++ic) {
              const Index& bc = cblocks[ic];
              const size_t nc = bc.size();
              Lp.assign(n3 * nc, 0.0);
              for (const auto& bx1 : active.range()) {
                const size_t o1 = bx1.offset() - a_off;
                for (const auto& bx2 : active.range()) {
                  const size_t o2 = bx2.offset() - a_off;
                  for (const auto& bx3 : active.range()) {
                    const size_t o3 = bx3.offset() - a_off;
                    const double* pa = nullptr;
                    const double* pb = nullptr;
                    size_t sz = 0;
                    if (!lv.get_ptrs_4d(bx3, bx2, bc, bx1, pa, pb, sz)) continue;
                    const size_t n3b = bx3.size(), n2b = bx2.size(), n1b = bx1.size();
                    const double alp = lv.alpha;
                    for (size_t j1 = 0; j1 < n1b; ++j1)
                      for (size_t jc = 0; jc < nc; ++jc)
                        for (size_t j2 = 0; j2 < n2b; ++j2) {
                          const size_t src_off = n3b * (j2 + n2b * (jc + nc * j1));
                          double* const dp = Lp.data() + o3 + nact * ((o2 + j2) + nact * (o1 + j1)) + n3 * jc;
                          if (pa && pb) {
                            for (size_t j3 = 0; j3 < n3b; ++j3) dp[j3] = pa[src_off + j3] + alp * pb[src_off + j3];
                          } else if (pa) {
                            std::copy_n(pa + src_off, n3b, dp);
                          } else {
                            for (size_t j3 = 0; j3 < n3b; ++j3) dp[j3] = alp * pb[src_off + j3];
                          }
                        }
                  }
                }
              }
              out_cx.assign(nc * n_rhs, 0.0);
              impl::blas_dgemm("T", "N", nc, n_rhs, n3, 1.0, Lp.data(), n3, G12_p.data(), n3, 0.0, out_cx.data(), nc);
              for (const auto& bx0 : active.range()) {
                size_t doff = 0, dsz = 0;
                if (impl::locate_2d(den1, bc, bx0, doff, dsz)) {
                  const size_t o0 = bx0.offset() - a_off;
                  double* const dp = den_base + doff;
                  for (size_t j0 = 0; j0 < bx0.size(); ++j0)
                    for (size_t jc = 0; jc < nc; ++jc)
                      dp[jc + nc * j0] += out_cx[jc + nc * (o0 + j0)];
                }
                if (do_v && impl::locate_2d(*vden1, bc, bx0, doff, dsz)) {
                  const size_t o0 = bx0.offset() - a_off;
                  double* const vdp = vden_base + doff;
                  for (size_t j0 = 0; j0 < bx0.size(); ++j0)
                    for (size_t jc = 0; jc < nc; ++jc)
                      vdp[jc + nc * j0] += out_cx[jc + nc * (nact + o0 + j0)];
                }
              }
            }
          }
        }

        // 2) (c1, a2): Task254/255/256:
        //    den1(c1, a2) += sum_{x1,x0} r1(x1,x0) * (2*L(c1,a2,x1,x0) - L(x1,a2,c1,x0))
        if (closed.nblock() > 0 && virt.nblock() > 0) {
          struct CaTile { Index bc; Index ba; };
          std::vector<CaTile> tiles;
          tiles.reserve(static_cast<size_t>(closed.nblock() * virt.nblock()));
          for (const auto& ba : virt.range())
            for (const auto& bc : closed.range())
              tiles.push_back(CaTile{bc, ba});
          const size_t nt = tiles.size();
          const int nthr = (nth > 1 && nt >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), nt)) : 1;
#ifdef _OPENMP
          #pragma omp parallel num_threads(nthr) proc_bind(close) if (nthr > 1)
#endif
          {
            std::vector<double> out_ca, vout_ca;
#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 1)
#endif
            for (size_t ti = 0; ti < nt; ++ti) {
              const Index& bc = tiles[ti].bc;
              const Index& ba = tiles[ti].ba;
              size_t doff = 0, dsz = 0, vdoff = 0, vdsz = 0;
              const bool has_d = impl::locate_2d(den1, bc, ba, doff, dsz);
              const bool has_v = do_v && impl::locate_2d(*vden1, bc, ba, vdoff, vdsz);
              if (!has_d && !has_v) continue;
              const size_t nc = bc.size(), na = ba.size(), nca = nc * na;
              if (has_d) out_ca.assign(nca, 0.0);
              if (has_v) vout_ca.assign(nca, 0.0);
              const double alp = lv.alpha;
              for (const auto& bx0 : active.range()) {
                const size_t o0 = bx0.offset() - a_off, n0b = bx0.size();
                for (const auto& bx1 : active.range()) {
                  const size_t o1 = bx1.offset() - a_off, n1b = bx1.size();
                  // +2 * L(bc, ba, bx1, bx0) * r1(bx1, bx0)
                  {
                    const double* pa = nullptr;
                    const double* pb = nullptr;
                    size_t sz = 0;
                    if (lv.get_ptrs_4d(bc, ba, bx1, bx0, pa, pb, sz)) {
                      for (size_t j0 = 0; j0 < n0b; ++j0)
                        for (size_t j1 = 0; j1 < n1b; ++j1) {
                          const size_t ridx = (o1 + j1) + nact * (o0 + j0);
                          const double w = 2.0 * r1[ridx];
                          const double vw = has_v ? (2.0 * vr1[ridx]) : 0.0;
                          const size_t slice = nca * (j1 + n1b * j0);
                          if (pa && pb) {
                            for (size_t k = 0; k < nca; ++k) {
                              const double lv_val = pa[slice + k] + alp * pb[slice + k];
                              if (has_d) out_ca[k] += w * lv_val;
                              if (has_v) vout_ca[k] += vw * lv_val;
                            }
                          } else if (pa) {
                            for (size_t k = 0; k < nca; ++k) {
                              const double lv_val = pa[slice + k];
                              if (has_d) out_ca[k] += w * lv_val;
                              if (has_v) vout_ca[k] += vw * lv_val;
                            }
                          } else {
                            for (size_t k = 0; k < nca; ++k) {
                              const double lv_val = alp * pb[slice + k];
                              if (has_d) out_ca[k] += w * lv_val;
                              if (has_v) vout_ca[k] += vw * lv_val;
                            }
                          }
                        }
                    }
                  }
                  // -1 * L(bx1, ba, bc, bx0) * r1(bx1, bx0)
                  {
                    const double* pa = nullptr;
                    const double* pb = nullptr;
                    size_t sz = 0;
                    if (lv.get_ptrs_4d(bx1, ba, bc, bx0, pa, pb, sz)) {
                      for (size_t j0 = 0; j0 < n0b; ++j0) {
                        const double* const rcol = r1.data() + o1 + nact * (o0 + j0);
                        const double* const vrcol = has_v ? (vr1.data() + o1 + nact * (o0 + j0)) : nullptr;
                        for (size_t jc = 0; jc < nc; ++jc)
                          for (size_t ja = 0; ja < na; ++ja) {
                            const size_t off_l = n1b * (ja + na * (jc + nc * j0));
                            double s = 0.0, vs = 0.0;
                            if (pa && pb) {
                              for (size_t j1 = 0; j1 < n1b; ++j1) {
                                const double lv_val = pa[off_l + j1] + alp * pb[off_l + j1];
                                if (has_d) s += rcol[j1] * lv_val;
                                if (has_v) vs += vrcol[j1] * lv_val;
                              }
                            } else if (pa) {
                              for (size_t j1 = 0; j1 < n1b; ++j1) {
                                const double lv_val = pa[off_l + j1];
                                if (has_d) s += rcol[j1] * lv_val;
                                if (has_v) vs += vrcol[j1] * lv_val;
                              }
                            } else {
                              for (size_t j1 = 0; j1 < n1b; ++j1) {
                                const double lv_val = alp * pb[off_l + j1];
                                if (has_d) s += rcol[j1] * lv_val;
                                if (has_v) vs += vrcol[j1] * lv_val;
                              }
                            }
                            if (has_d) out_ca[jc + nc * ja] -= s;
                            if (has_v) vout_ca[jc + nc * ja] -= vs;
                          }
                      }
                    }
                  }
                }
              }
              if (has_d) {
                double* const dp = den_base + doff;
                for (size_t k = 0; k < nca; ++k) dp[k] += out_ca[k];
              }
              if (has_v) {
                double* const vdp = vden_base + vdoff;
                for (size_t k = 0; k < nca; ++k) vdp[k] += vout_ca[k];
              }
            }
          }
        }

        // 3) (x0, a1): Task257/258: den1(x0, a1) += sum_{x3,x2,x1} r2(x3,x0,x2,x1)*L(x3,a1,x2,x1)
        if (virt.nblock() > 0) {
          const size_t n_rhs = do_v ? (2 * nact) : nact;
          std::vector<double> R2_p(n3 * n_rhs, 0.0);
          for (size_t x0 = 0; x0 < nact; ++x0)
            for (size_t x1 = 0; x1 < nact; ++x1)
              for (size_t x2 = 0; x2 < nact; ++x2)
                for (size_t x3 = 0; x3 < nact; ++x3) {
                  const size_t idx3 = x3 + nact * (x2 + nact * x1);
                  const size_t ridx = x3 + nact * (x0 + nact * (x2 + nact * x1));
                  R2_p[idx3 + n3 * x0] = r2[ridx];
                  if (do_v) R2_p[idx3 + n3 * (nact + x0)] = vr2[ridx];
                }
          const auto& vblocks = virt.range();
          const size_t nvblk = vblocks.size();
          const int nt_xa = (nth > 1 && nvblk >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), nvblk)) : 1;
#ifdef _OPENMP
          #pragma omp parallel num_threads(nt_xa) proc_bind(close) if (nt_xa > 1)
#endif
          {
            ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(nt_xa > 1 ? 1 : nth);
            std::vector<double> Lp, out_xa;
#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 1)
#endif
            for (size_t ia = 0; ia < nvblk; ++ia) {
              const Index& ba = vblocks[ia];
              const size_t na = ba.size();
              Lp.assign(n3 * na, 0.0);
              for (const auto& bx1 : active.range()) {
                const size_t o1 = bx1.offset() - a_off;
                for (const auto& bx2 : active.range()) {
                  const size_t o2 = bx2.offset() - a_off;
                  for (const auto& bx3 : active.range()) {
                    const size_t o3 = bx3.offset() - a_off;
                    const double* pa = nullptr;
                    const double* pb = nullptr;
                    size_t sz = 0;
                    if (!lv.get_ptrs_4d(bx3, ba, bx2, bx1, pa, pb, sz)) continue;
                    const size_t n3b = bx3.size(), n2b = bx2.size(), n1b = bx1.size();
                    const double alp = lv.alpha;
                    for (size_t j1 = 0; j1 < n1b; ++j1)
                      for (size_t j2 = 0; j2 < n2b; ++j2)
                        for (size_t ja = 0; ja < na; ++ja) {
                          const size_t src_off = n3b * (ja + na * (j2 + n2b * j1));
                          double* const dp = Lp.data() + o3 + nact * ((o2 + j2) + nact * (o1 + j1)) + n3 * ja;
                          if (pa && pb) {
                            for (size_t j3 = 0; j3 < n3b; ++j3) dp[j3] = pa[src_off + j3] + alp * pb[src_off + j3];
                          } else if (pa) {
                            std::copy_n(pa + src_off, n3b, dp);
                          } else {
                            for (size_t j3 = 0; j3 < n3b; ++j3) dp[j3] = alp * pb[src_off + j3];
                          }
                        }
                  }
                }
              }
              out_xa.assign(n_rhs * na, 0.0);
              impl::blas_dgemm("T", "N", n_rhs, na, n3, 1.0, R2_p.data(), n3, Lp.data(), n3, 0.0, out_xa.data(), n_rhs);
              for (const auto& bx0 : active.range()) {
                const size_t o0 = bx0.offset() - a_off, n0b = bx0.size();
                size_t doff = 0, dsz = 0;
                if (impl::locate_2d(den1, bx0, ba, doff, dsz)) {
                  double* const dp = den_base + doff;
                  for (size_t ja = 0; ja < na; ++ja)
                    for (size_t j0 = 0; j0 < n0b; ++j0)
                      dp[j0 + n0b * ja] += out_xa[(o0 + j0) + n_rhs * ja];
                }
                if (do_v && impl::locate_2d(*vden1, bx0, ba, doff, dsz)) {
                  double* const vdp = vden_base + doff;
                  for (size_t ja = 0; ja < na; ++ja)
                    for (size_t j0 = 0; j0 < n0b; ++j0)
                      vdp[j0 + n0b * ja] += out_xa[(nact + o0 + j0) + n_rhs * ja];
                }
              }
            }
          }
        }
      });
}

// =========================================================================
// 2. Direct BLAS-3 density2q (Task260..281), zero temp RMAWindows
// =========================================================================
inline void eval_density2_fast(
    Tensor_<double>& Den1,
    const bool reset,
    const bool include_caca,
    const bool shared_den1_output,
    const Tensor_<double>* rdm0,
    const Tensor_<double>* rdm1,
    const Tensor_<double>* rdm2,
    const Tensor_<double>* rdm3,
    const Tensor_<double>& l2_a,
    const double alpha,
    const Tensor_<double>* l2_b,
    const IndexRange& closed,
    const IndexRange& active,
    const IndexRange& virt) {
  if (reset) Den1.zero();
  const size_t nact = static_cast<size_t>(active.size());
  if (nact == 0) return;
  const size_t n2 = nact * nact, n3 = n2 * nact, n4 = n2 * n2, n6 = n3 * n3;

  const double r0 = impl::unpack_rdm0(rdm0);
  std::vector<double> r1, r2;
  impl::unpack_rdm1(rdm1, nact, r1);
  impl::unpack_rdm2(rdm2, nact, r2);
  const impl::LinearTensorView lv(l2_a, alpha, l2_b);
  const size_t a_off = active.front().offset();
  const int nth = ::bagel::thread_budget::worker_threads();

  const auto& cblocks = closed.range();
  const auto& ablocks = active.range();
  const auto& vblocks = virt.range();
  const size_t ncblk = cblocks.size();
  const size_t nvblk = vblocks.size();

  RMAWindow<double>::visit_local(
      {&Den1.storage_window()}, {&Den1.storage_window()},
      [&](size_t, const std::vector<const double*>&, const std::vector<double*>& outp) {
        double* const den_base = outp[0];

        // -----------------------------------------------------------------
        // Sector 1: cxcx (Task260/261):
        //   Den1(c2,x1,c1,x0) += 2 * sum_{x3,x2} G1(x0,x3,x1,x2) * L(c1,x3,c2,x2)
        // -----------------------------------------------------------------
        if (ncblk > 0) {
          std::vector<double> Mg(n2 * n2, 0.0); // [x3 + n*x2, x0 + n*x1]
          for (size_t x1 = 0; x1 < nact; ++x1)
            for (size_t x0 = 0; x0 < nact; ++x0)
              for (size_t x2 = 0; x2 < nact; ++x2)
                for (size_t x3 = 0; x3 < nact; ++x3) {
                  double v = r2[x0 + nact * (x3 + nact * (x1 + nact * x2))];
                  if (x0 == x2) {
                    v += r1[x1 + nact * x3];
                    if (x1 == x3) v += -2.0 * r0;
                  }
                  if (x0 == x3) {
                    v += -2.0 * r1[x1 + nact * x2];
                    if (x1 == x2) v += 4.0 * r0;
                  }
                  if (x1 == x2) v += -2.0 * r1[x0 + nact * x3];
                  if (x1 == x3) v += r1[x0 + nact * x2];
                  Mg[(x3 + nact * x2) + n2 * (x0 + nact * x1)] = 2.0 * v;
                }
          const size_t ncc = ncblk * ncblk;
          const int nthr = (nth > 1 && ncc >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), ncc)) : 1;
#ifdef _OPENMP
          #pragma omp parallel num_threads(nthr) proc_bind(close) if (nthr > 1)
#endif
          {
            ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(nthr > 1 ? 1 : nth);
            std::vector<double> Ml, Mc, tile;
#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 1)
#endif
            for (size_t idx = 0; idx < ncc; ++idx) {
              const Index& bc1 = cblocks[idx % ncblk];
              const Index& bc2 = cblocks[idx / ncblk];
              const size_t nc1 = bc1.size(), nc2 = bc2.size();
              Ml.assign(n2 * nc1 * nc2, 0.0);
              const double alp = lv.alpha;
              for (const auto& bx2 : ablocks) {
                const size_t o2 = bx2.offset() - a_off, n2b = bx2.size();
                for (const auto& bx3 : ablocks) {
                  const size_t o3 = bx3.offset() - a_off, n3b = bx3.size();
                  const double* pa = nullptr;
                  const double* pb = nullptr;
                  size_t sz = 0;
                  if (!lv.get_ptrs_4d(bc1, bx3, bc2, bx2, pa, pb, sz)) continue;
                  for (size_t j2 = 0; j2 < n2b; ++j2)
                    for (size_t jc2 = 0; jc2 < nc2; ++jc2)
                      for (size_t j3 = 0; j3 < n3b; ++j3) {
                        const size_t soff = nc1 * (j3 + n3b * (jc2 + nc2 * j2));
                        const size_t row = (o3 + j3) + nact * (o2 + j2);
                        if (pa && pb) {
                          for (size_t jc1 = 0; jc1 < nc1; ++jc1)
                            Ml[row + n2 * (jc1 + nc1 * jc2)] = pa[soff + jc1] + alp * pb[soff + jc1];
                        } else if (pa) {
                          for (size_t jc1 = 0; jc1 < nc1; ++jc1)
                            Ml[row + n2 * (jc1 + nc1 * jc2)] = pa[soff + jc1];
                        } else {
                          for (size_t jc1 = 0; jc1 < nc1; ++jc1)
                            Ml[row + n2 * (jc1 + nc1 * jc2)] = alp * pb[soff + jc1];
                        }
                      }
                }
              }
              Mc.assign(n2 * nc1 * nc2, 0.0);
              impl::blas_dgemm("T", "N", n2, nc1 * nc2, n2, 1.0, Mg.data(), n2, Ml.data(), n2, 0.0, Mc.data(), n2);
              for (const auto& bx0 : ablocks) {
                const size_t o0 = bx0.offset() - a_off, n0b = bx0.size();
                for (const auto& bx1 : ablocks) {
                  size_t doff = 0, dsz = 0;
                  if (!impl::locate_4d(Den1, bc2, bx1, bc1, bx0, doff, dsz)) continue;
                  const size_t o1 = bx1.offset() - a_off, n1b = bx1.size();
                  tile.resize(dsz);
                  for (size_t j0 = 0; j0 < n0b; ++j0)
                    for (size_t jc1 = 0; jc1 < nc1; ++jc1)
                      for (size_t j1 = 0; j1 < n1b; ++j1)
                        for (size_t jc2 = 0; jc2 < nc2; ++jc2)
                          tile[jc2 + nc2 * (j1 + n1b * (jc1 + nc1 * j0))] =
                              Mc[(o0 + j0) + nact * (o1 + j1) + n2 * (jc1 + nc1 * jc2)];
                  impl::add_tile_local(den_base, doff, tile.data(), dsz, shared_den1_output);
                }
              }
            }
          }
        }

        // -----------------------------------------------------------------
        // Sector 2: cxca (Task264/265/266), ZERO-TEMP FUSED unordered (ic3 <= ic1, ia2):
        //   M(c3,a2,c1,x0) = sum_{x1} L(c3,a2,c1,x1) * G16(x0,x1)
        //   Den1(c3,x0,c1,a2) += -M(c3,a2,c1,x0) + 2*M(c1,a2,c3,x0)
        // -----------------------------------------------------------------
        if (ncblk > 0 && nvblk > 0) {
          std::vector<double> G16(n2, 0.0);
          for (size_t x1 = 0; x1 < nact; ++x1)
            for (size_t x0 = 0; x0 < nact; ++x0)
              G16[x0 + nact * x1] = ((x0 == x1) ? 2.0 * r0 : 0.0) - r1[x0 + nact * x1];
          struct CxcaJob { size_t ic3; size_t ic1; size_t ia2; };
          std::vector<CxcaJob> jobs;
          jobs.reserve((ncblk * (ncblk + 1) / 2) * nvblk);
          for (size_t ia2 = 0; ia2 < nvblk; ++ia2)
            for (size_t ic1 = 0; ic1 < ncblk; ++ic1)
              for (size_t ic3 = 0; ic3 <= ic1; ++ic3)
                jobs.push_back(CxcaJob{ic3, ic1, ia2});
          const size_t nj = jobs.size();
          const int nthr = (nth > 1 && nj >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), nj)) : 1;
#ifdef _OPENMP
          #pragma omp parallel num_threads(nthr) proc_bind(close) if (nthr > 1)
#endif
          {
            ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(nthr > 1 ? 1 : nth);
            std::vector<double> L12, L21, M12, M21, tile;
#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 1)
#endif
            for (size_t ji = 0; ji < nj; ++ji) {
              const Index& bc3 = cblocks[jobs[ji].ic3];
              const Index& bc1 = cblocks[jobs[ji].ic1];
              const Index& ba2 = vblocks[jobs[ji].ia2];
              const size_t nc3 = bc3.size(), nc1 = bc1.size(), na2 = ba2.size();
              const size_t msz = nc3 * na2 * nc1;
              L12.resize(msz * nact);
              M12.resize(msz * nact);
              impl::gather_x3(lv, bc3, ba2, bc1, active, nact, L12.data());
              impl::blas_dgemm("N", "T", msz, nact, nact, 1.0, L12.data(), msz, G16.data(), nact, 0.0, M12.data(), msz);
              const bool same_c = (jobs[ji].ic3 == jobs[ji].ic1);
              if (!same_c) {
                L21.resize(msz * nact);
                M21.resize(msz * nact);
                impl::gather_x3(lv, bc1, ba2, bc3, active, nact, L21.data());
                impl::blas_dgemm("N", "T", msz, nact, nact, 1.0, L21.data(), msz, G16.data(), nact, 0.0, M21.data(), msz);
              }
              const double* const m21p = same_c ? M12.data() : M21.data();
              // Write Den1(bc3, bx0, bc1, ba2)
              for (const auto& bx0 : ablocks) {
                size_t doff = 0, dsz = 0;
                if (!impl::locate_4d(Den1, bc3, bx0, bc1, ba2, doff, dsz)) continue;
                const size_t o0 = bx0.offset() - a_off, n0b = bx0.size();
                tile.resize(dsz);
                for (size_t ja2 = 0; ja2 < na2; ++ja2)
                  for (size_t jc1 = 0; jc1 < nc1; ++jc1)
                    for (size_t j0 = 0; j0 < n0b; ++j0) {
                      const size_t x = o0 + j0;
                      for (size_t jc3 = 0; jc3 < nc3; ++jc3) {
                        const double v1 = M12[jc3 + nc3 * (ja2 + na2 * (jc1 + nc1 * x))];
                        const double v2 = m21p[jc1 + nc1 * (ja2 + na2 * (jc3 + nc3 * x))];
                        tile[jc3 + nc3 * (j0 + n0b * (jc1 + nc1 * ja2))] = -v1 + 2.0 * v2;
                      }
                    }
                impl::add_tile_local(den_base, doff, tile.data(), dsz, shared_den1_output);
              }
              if (!same_c) {
                // Write Den1(bc1, bx0, bc3, ba2)
                for (const auto& bx0 : ablocks) {
                  size_t doff = 0, dsz = 0;
                  if (!impl::locate_4d(Den1, bc1, bx0, bc3, ba2, doff, dsz)) continue;
                  const size_t o0 = bx0.offset() - a_off, n0b = bx0.size();
                  tile.resize(dsz);
                  for (size_t ja2 = 0; ja2 < na2; ++ja2)
                    for (size_t jc3 = 0; jc3 < nc3; ++jc3)
                      for (size_t j0 = 0; j0 < n0b; ++j0) {
                        const size_t x = o0 + j0;
                        for (size_t jc1 = 0; jc1 < nc1; ++jc1) {
                          const double v1 = M21[jc1 + nc1 * (ja2 + na2 * (jc3 + nc3 * x))];
                          const double v2 = M12[jc3 + nc3 * (ja2 + na2 * (jc1 + nc1 * x))];
                          tile[jc1 + nc1 * (j0 + n0b * (jc3 + nc3 * ja2))] = -v1 + 2.0 * v2;
                        }
                      }
                  impl::add_tile_local(den_base, doff, tile.data(), dsz, shared_den1_output);
                }
              }
            }
          }
        }

        // -----------------------------------------------------------------
        // Sectors 3 & 4: cxxa + xxca (Task267..272) FUSED with shared G35 * L_caxx!
        //   A(c,a, x1,x0) = sum_{x3,x2} L_caxx(c,a,x3,x2) * G35(x3,x2,x1,x0)
        //   B(x0,x1, a,c) = sum_{x3,x2} G32(x3,x0,x1,x2) * L_xacx(x3,a,c,x2)
        //   C(x1,x0, a,c) = sum_{x3,x2} G35(x3,x2,x1,x0) * L_xacx(x3,a,c,x2)
        //   Den1_cxxa(c,x1,x0,a) += B(x0,x1,a,c) - A(c,a,x1,x0)
        //   Den1_xxca(x0,x1,c,a) += 2*A(c,a,x1,x0) - C(x1,x0,a,c)
        // -----------------------------------------------------------------
        if (ncblk > 0 && nvblk > 0) {
          std::vector<double> G35_mat(n2 * n2, 0.0); // [x3 + n*x2, x1 + n*x0]
          std::vector<double> G32_mat(n2 * n2, 0.0); // [x3 + n*x2, x0 + n*x1]
          for (size_t x0 = 0; x0 < nact; ++x0)
            for (size_t x1 = 0; x1 < nact; ++x1)
              for (size_t x2 = 0; x2 < nact; ++x2)
                for (size_t x3 = 0; x3 < nact; ++x3) {
                  double v35 = r2[x3 + nact * (x2 + nact * (x1 + nact * x0))];
                  if (x1 == x2) v35 += r1[x3 + nact * x0];
                  G35_mat[(x3 + nact * x2) + n2 * (x1 + nact * x0)] = v35;

                  double v32 = -r2[x3 + nact * (x0 + nact * (x1 + nact * x2))];
                  if (x1 == x2) v32 += 2.0 * r1[x3 + nact * x0];
                  G32_mat[(x3 + nact * x2) + n2 * (x0 + nact * x1)] = v32;
                }
          const size_t nca_blk = ncblk * nvblk;
          const int nthr = (nth > 1 && nca_blk >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), nca_blk)) : 1;
#ifdef _OPENMP
          #pragma omp parallel num_threads(nthr) proc_bind(close) if (nthr > 1)
#endif
          {
            ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(nthr > 1 ? 1 : nth);
            std::vector<double> Lcaxx, Lxacx, Amat, Bmat, Cmat, tile;
#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 1)
#endif
            for (size_t idx = 0; idx < nca_blk; ++idx) {
              const Index& bc = cblocks[idx % ncblk];
              const Index& ba = vblocks[idx / ncblk];
              const size_t nc = bc.size(), na = ba.size(), nca = nc * na;
              Lcaxx.assign(nca * n2, 0.0);
              Lxacx.assign(n2 * nca, 0.0);
              const double alp = lv.alpha;
              for (const auto& bx2 : ablocks) {
                const size_t o2 = bx2.offset() - a_off, n2b = bx2.size();
                for (const auto& bx3 : ablocks) {
                  const size_t o3 = bx3.offset() - a_off, n3b = bx3.size();
                  // L_caxx(bc, ba, bx3, bx2) -> Lcaxx[c + nc*a, x3 + n*x2]
                  {
                    const double* pa = nullptr;
                    const double* pb = nullptr;
                    size_t sz = 0;
                    if (lv.get_ptrs_4d(bc, ba, bx3, bx2, pa, pb, sz)) {
                      for (size_t j2 = 0; j2 < n2b; ++j2)
                        for (size_t j3 = 0; j3 < n3b; ++j3) {
                          const size_t soff = nca * (j3 + n3b * j2);
                          double* const dp = Lcaxx.data() + nca * ((o3 + j3) + nact * (o2 + j2));
                          if (pa && pb) {
                            for (size_t k = 0; k < nca; ++k) dp[k] = pa[soff + k] + alp * pb[soff + k];
                          } else if (pa) {
                            std::copy_n(pa + soff, nca, dp);
                          } else {
                            for (size_t k = 0; k < nca; ++k) dp[k] = alp * pb[soff + k];
                          }
                        }
                    }
                  }
                  // L_xacx(bx3, ba, bc, bx2) -> Lxacx[x3 + n*x2, a + na*c]
                  {
                    const double* pa = nullptr;
                    const double* pb = nullptr;
                    size_t sz = 0;
                    if (lv.get_ptrs_4d(bx3, ba, bc, bx2, pa, pb, sz)) {
                      for (size_t j2 = 0; j2 < n2b; ++j2)
                        for (size_t jc = 0; jc < nc; ++jc)
                          for (size_t ja = 0; ja < na; ++ja) {
                            const size_t soff = n3b * (ja + na * (jc + nc * j2));
                            double* const dp = Lxacx.data() + o3 + nact * (o2 + j2) + n2 * (ja + na * jc);
                            if (pa && pb) {
                              for (size_t j3 = 0; j3 < n3b; ++j3) dp[j3] = pa[soff + j3] + alp * pb[soff + j3];
                            } else if (pa) {
                              std::copy_n(pa + soff, n3b, dp);
                            } else {
                              for (size_t j3 = 0; j3 < n3b; ++j3) dp[j3] = alp * pb[soff + j3];
                            }
                          }
                    }
                  }
                }
              }
              Amat.assign(nca * n2, 0.0);
              Bmat.assign(n2 * nca, 0.0);
              Cmat.assign(n2 * nca, 0.0);
              impl::blas_dgemm("N", "N", nca, n2, n2, 1.0, Lcaxx.data(), nca, G35_mat.data(), n2, 0.0, Amat.data(), nca);
              impl::blas_dgemm("T", "N", n2, nca, n2, 1.0, G32_mat.data(), n2, Lxacx.data(), n2, 0.0, Bmat.data(), n2);
              impl::blas_dgemm("T", "N", n2, nca, n2, 1.0, G35_mat.data(), n2, Lxacx.data(), n2, 0.0, Cmat.data(), n2);

              // Write Den1_cxxa(bc, bx1, bx0, ba)
              for (const auto& bx0 : ablocks) {
                const size_t o0 = bx0.offset() - a_off, n0b = bx0.size();
                for (const auto& bx1 : ablocks) {
                  const size_t o1 = bx1.offset() - a_off, n1b = bx1.size();
                  {
                    size_t doff = 0, dsz = 0;
                    if (impl::locate_4d(Den1, bc, bx1, bx0, ba, doff, dsz)) {
                      tile.resize(dsz);
                      for (size_t ja = 0; ja < na; ++ja)
                        for (size_t j0 = 0; j0 < n0b; ++j0)
                          for (size_t j1 = 0; j1 < n1b; ++j1)
                            for (size_t jc = 0; jc < nc; ++jc) {
                              const double bv = Bmat[(o0 + j0) + nact * (o1 + j1) + n2 * (ja + na * jc)];
                              const double av = Amat[(jc + nc * ja) + nca * ((o1 + j1) + nact * (o0 + j0))];
                              tile[jc + nc * (j1 + n1b * (j0 + n0b * ja))] = bv - av;
                            }
                      impl::add_tile_local(den_base, doff, tile.data(), dsz, shared_den1_output);
                    }
                  }
                  // Write Den1_xxca(bx0, bx1, bc, ba)
                  {
                    size_t doff = 0, dsz = 0;
                    if (impl::locate_4d(Den1, bx0, bx1, bc, ba, doff, dsz)) {
                      tile.resize(dsz);
                      for (size_t ja = 0; ja < na; ++ja)
                        for (size_t jc = 0; jc < nc; ++jc)
                          for (size_t j1 = 0; j1 < n1b; ++j1)
                            for (size_t j0 = 0; j0 < n0b; ++j0) {
                              const double av = Amat[(jc + nc * ja) + nca * ((o1 + j1) + nact * (o0 + j0))];
                              const double cv = Cmat[(o1 + j1) + nact * (o0 + j0) + n2 * (ja + na * jc)];
                              tile[j0 + n0b * (j1 + n1b * (jc + nc * ja))] = 2.0 * av - cv;
                            }
                      impl::add_tile_local(den_base, doff, tile.data(), dsz, shared_den1_output);
                    }
                  }
                }
              }
            }
          }
        }

        // -----------------------------------------------------------------
        // Sector 5: caxa (Task277/278/279), ZERO-TEMP FUSED unordered (ic2, ia3 <= ia1):
        //   M(x0, a3, c2, a1) = sum_{x1} r1(x1, x0) * L(x1, a3, c2, a1)
        //   Den1(c2, a3, x0, a1) += -M(x0, a3, c2, a1) + 2*M(x0, a1, c2, a3)
        // -----------------------------------------------------------------
        if (ncblk > 0 && nvblk > 0) {
          struct CaxaJob { size_t ic2; size_t ia3; size_t ia1; };
          std::vector<CaxaJob> jobs;
          jobs.reserve(ncblk * (nvblk * (nvblk + 1) / 2));
          for (size_t ia1 = 0; ia1 < nvblk; ++ia1)
            for (size_t ia3 = 0; ia3 <= ia1; ++ia3)
              for (size_t ic2 = 0; ic2 < ncblk; ++ic2)
                jobs.push_back(CaxaJob{ic2, ia3, ia1});
          const size_t nj = jobs.size();
          const int nthr = (nth > 1 && nj >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), nj)) : 1;
#ifdef _OPENMP
          #pragma omp parallel num_threads(nthr) proc_bind(close) if (nthr > 1)
#endif
          {
            ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(nthr > 1 ? 1 : nth);
            std::vector<double> L12, L21, M12, M21, tile;
#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 1)
#endif
            for (size_t ji = 0; ji < nj; ++ji) {
              const Index& bc2 = cblocks[jobs[ji].ic2];
              const Index& ba3 = vblocks[jobs[ji].ia3];
              const Index& ba1 = vblocks[jobs[ji].ia1];
              const size_t nc2 = bc2.size(), na3 = ba3.size(), na1 = ba1.size();
              const size_t nkol = na3 * nc2 * na1;
              L12.resize(nact * nkol);
              M12.resize(nact * nkol);
              impl::gather_x0(lv, active, nact, ba3, bc2, ba1, L12.data());
              impl::blas_dgemm("T", "N", nact, nkol, nact, 1.0, r1.data(), nact, L12.data(), nact, 0.0, M12.data(), nact);
              const bool same_a = (jobs[ji].ia3 == jobs[ji].ia1);
              if (!same_a) {
                L21.resize(nact * nkol);
                M21.resize(nact * nkol);
                impl::gather_x0(lv, active, nact, ba1, bc2, ba3, L21.data());
                impl::blas_dgemm("T", "N", nact, nkol, nact, 1.0, r1.data(), nact, L21.data(), nact, 0.0, M21.data(), nact);
              }
              const double* const m21p = same_a ? M12.data() : M21.data();
              // Write Den1(bc2, ba3, bx0, ba1)
              for (const auto& bx0 : ablocks) {
                size_t doff = 0, dsz = 0;
                if (!impl::locate_4d(Den1, bc2, ba3, bx0, ba1, doff, dsz)) continue;
                const size_t o0 = bx0.offset() - a_off, n0b = bx0.size();
                tile.resize(dsz);
                for (size_t ja1 = 0; ja1 < na1; ++ja1)
                  for (size_t j0 = 0; j0 < n0b; ++j0) {
                    const size_t x = o0 + j0;
                    for (size_t ja3 = 0; ja3 < na3; ++ja3)
                      for (size_t jc2 = 0; jc2 < nc2; ++jc2) {
                        const double v1 = M12[x + nact * (ja3 + na3 * (jc2 + nc2 * ja1))];
                        const double v2 = m21p[x + nact * (ja1 + na1 * (jc2 + nc2 * ja3))];
                        tile[jc2 + nc2 * (ja3 + na3 * (j0 + n0b * ja1))] = -v1 + 2.0 * v2;
                      }
                  }
                impl::add_tile_local(den_base, doff, tile.data(), dsz, shared_den1_output);
              }
              if (!same_a) {
                // Write Den1(bc2, ba1, bx0, ba3)
                for (const auto& bx0 : ablocks) {
                  size_t doff = 0, dsz = 0;
                  if (!impl::locate_4d(Den1, bc2, ba1, bx0, ba3, doff, dsz)) continue;
                  const size_t o0 = bx0.offset() - a_off, n0b = bx0.size();
                  tile.resize(dsz);
                  for (size_t ja3 = 0; ja3 < na3; ++ja3)
                    for (size_t j0 = 0; j0 < n0b; ++j0) {
                      const size_t x = o0 + j0;
                      for (size_t ja1 = 0; ja1 < na1; ++ja1)
                        for (size_t jc2 = 0; jc2 < nc2; ++jc2) {
                          const double v1 = M21[x + nact * (ja1 + na1 * (jc2 + nc2 * ja3))];
                          const double v2 = M12[x + nact * (ja3 + na3 * (jc2 + nc2 * ja1))];
                          tile[jc2 + nc2 * (ja1 + na1 * (j0 + n0b * ja3))] = -v1 + 2.0 * v2;
                        }
                    }
                  impl::add_tile_local(den_base, doff, tile.data(), dsz, shared_den1_output);
                }
              }
            }
          }
        }

        // -----------------------------------------------------------------
        // Sector 6: xaxa (Task280/281):
        //   Den1(x1, a2, x0, a1) += 2 * sum_{x3,x2} r2(x3,x0,x2,x1) * L(x3,a1,x2,a2)
        // -----------------------------------------------------------------
        if (nvblk > 0) {
          std::vector<double> Mg60(n2 * n2, 0.0); // [x3 + n*x2, x0 + n*x1]
          for (size_t x1 = 0; x1 < nact; ++x1)
            for (size_t x0 = 0; x0 < nact; ++x0)
              for (size_t x2 = 0; x2 < nact; ++x2)
                for (size_t x3 = 0; x3 < nact; ++x3)
                  Mg60[(x3 + nact * x2) + n2 * (x0 + nact * x1)] =
                      2.0 * r2[x3 + nact * (x0 + nact * (x2 + nact * x1))];
          const size_t nvv = nvblk * nvblk;
          const int nthr = (nth > 1 && nvv >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), nvv)) : 1;
#ifdef _OPENMP
          #pragma omp parallel num_threads(nthr) proc_bind(close) if (nthr > 1)
#endif
          {
            ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(nthr > 1 ? 1 : nth);
            std::vector<double> Ml, Mc, tile;
#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 1)
#endif
            for (size_t idx = 0; idx < nvv; ++idx) {
              const Index& ba1 = vblocks[idx % nvblk];
              const Index& ba2 = vblocks[idx / nvblk];
              const size_t na1 = ba1.size(), na2 = ba2.size();
              Ml.assign(n2 * na1 * na2, 0.0);
              const double alp = lv.alpha;
              for (const auto& bx2 : ablocks) {
                const size_t o2 = bx2.offset() - a_off, n2b = bx2.size();
                for (const auto& bx3 : ablocks) {
                  const size_t o3 = bx3.offset() - a_off, n3b = bx3.size();
                  const double* pa = nullptr;
                  const double* pb = nullptr;
                  size_t sz = 0;
                  if (!lv.get_ptrs_4d(bx3, ba1, bx2, ba2, pa, pb, sz)) continue;
                  for (size_t ja2 = 0; ja2 < na2; ++ja2)
                    for (size_t j2 = 0; j2 < n2b; ++j2)
                      for (size_t ja1 = 0; ja1 < na1; ++ja1) {
                        const size_t soff = n3b * (ja1 + na1 * (j2 + n2b * ja2));
                        double* const dp = Ml.data() + o3 + nact * (o2 + j2) + n2 * (ja1 + na1 * ja2);
                        if (pa && pb) {
                          for (size_t j3 = 0; j3 < n3b; ++j3) dp[j3] = pa[soff + j3] + alp * pb[soff + j3];
                        } else if (pa) {
                          std::copy_n(pa + soff, n3b, dp);
                        } else {
                          for (size_t j3 = 0; j3 < n3b; ++j3) dp[j3] = alp * pb[soff + j3];
                        }
                      }
                }
              }
              Mc.assign(n2 * na1 * na2, 0.0);
              impl::blas_dgemm("T", "N", n2, na1 * na2, n2, 1.0, Mg60.data(), n2, Ml.data(), n2, 0.0, Mc.data(), n2);
              for (const auto& bx0 : ablocks) {
                const size_t o0 = bx0.offset() - a_off, n0b = bx0.size();
                for (const auto& bx1 : ablocks) {
                  size_t doff = 0, dsz = 0;
                  if (!impl::locate_4d(Den1, bx1, ba2, bx0, ba1, doff, dsz)) continue;
                  const size_t o1 = bx1.offset() - a_off, n1b = bx1.size();
                  tile.resize(dsz);
                  for (size_t ja1 = 0; ja1 < na1; ++ja1)
                    for (size_t j0 = 0; j0 < n0b; ++j0)
                      for (size_t ja2 = 0; ja2 < na2; ++ja2)
                        for (size_t j1 = 0; j1 < n1b; ++j1)
                          tile[j1 + n1b * (ja2 + na2 * (j0 + n0b * ja1))] =
                              Mc[(o0 + j0) + nact * (o1 + j1) + n2 * (ja1 + na1 * ja2)];
                  impl::add_tile_local(den_base, doff, tile.data(), dsz, shared_den1_output);
                }
              }
            }
          }
        }

        // -----------------------------------------------------------------
        // Sector 7: caca (Task275/276, ONLY when include_caca == true):
        //   Den1(c3, a4, c1, a2) += -4*L(c1, a4, c3, a2) + 8*L(c1, a2, c3, a4)
        // -----------------------------------------------------------------
        if (include_caca && ncblk > 0 && nvblk > 0) {
          struct CacaJob { size_t ic3; size_t ic1; size_t ia4; size_t ia2; };
          std::vector<CacaJob> jobs;
          jobs.reserve(ncblk * ncblk * nvblk * nvblk);
          for (size_t ia2 = 0; ia2 < nvblk; ++ia2)
            for (size_t ic1 = 0; ic1 < ncblk; ++ic1)
              for (size_t ia4 = 0; ia4 < nvblk; ++ia4)
                for (size_t ic3 = 0; ic3 < ncblk; ++ic3)
                  jobs.push_back(CacaJob{ic3, ic1, ia4, ia2});
          const size_t nj = jobs.size();
          const int nthr = (nth > 1 && nj >= 4) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), nj)) : 1;
#ifdef _OPENMP
          #pragma omp parallel num_threads(nthr) proc_bind(close) if (nthr > 1)
#endif
          {
            std::vector<double> B1, B2, tile;
#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 1)
#endif
            for (size_t ji = 0; ji < nj; ++ji) {
              const Index& bc3 = cblocks[jobs[ji].ic3];
              const Index& ba4 = vblocks[jobs[ji].ia4];
              const Index& bc1 = cblocks[jobs[ji].ic1];
              const Index& ba2 = vblocks[jobs[ji].ia2];
              size_t doff = 0, dsz = 0;
              if (!impl::locate_4d(Den1, bc3, ba4, bc1, ba2, doff, dsz)) continue;
              const size_t nc3 = bc3.size(), na4 = ba4.size(), nc1 = bc1.size(), na2 = ba2.size();
              B1.resize(dsz);
              B2.resize(dsz);
              tile.resize(dsz);
              lv.read_4d(bc1, ba4, bc3, ba2, B1.data());
              lv.read_4d(bc1, ba2, bc3, ba4, B2.data());
              for (size_t j2 = 0; j2 < na2; ++j2)
                for (size_t j1 = 0; j1 < nc1; ++j1)
                  for (size_t j4 = 0; j4 < na4; ++j4)
                    for (size_t j3 = 0; j3 < nc3; ++j3)
                      tile[j3 + nc3 * (j4 + na4 * (j1 + nc1 * j2))] =
                          -4.0 * B1[j1 + nc1 * (j4 + na4 * (j3 + nc3 * j2))]
                        +  8.0 * B2[j1 + nc1 * (j2 + na2 * (j3 + nc3 * j4))];
              impl::add_tile_local(den_base, doff, tile.data(), dsz, shared_den1_output);
            }
          }
        }

        // -----------------------------------------------------------------
        // Sectors 8 & 9: cxxx (Task262/263, G6) & xxxa (Task273/274, G62)
        // Build r3 once, then G6 and G62 sequentially to bound peak RAM at 1 x n^6.
        // -----------------------------------------------------------------
        if (ncblk > 0 || nvblk > 0) {
          std::vector<double> r3;
          impl::unpack_rdm3(rdm3, nact, r3);

          // Sector 8: cxxx: Den1(c1,x2,x0,x1) += sum_{x5,x4,x3} G6(x5,x4,x2,x3,x1,x0)*L(x5,x4,c1,x3)
          if (ncblk > 0) {
            std::vector<double> Mg6(n6, 0.0); // [x5 + n*(x4 + n*x3), x2 + n*(x1 + n*x0)]
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && nact >= 6)
#endif
            for (size_t x0 = 0; x0 < nact; ++x0) {
              for (size_t x1 = 0; x1 < nact; ++x1) {
                for (size_t x2 = 0; x2 < nact; ++x2) {
                  double* const col = Mg6.data() + n3 * (x2 + nact * (x1 + nact * x0));
                  for (size_t x3 = 0; x3 < nact; ++x3)
                    for (size_t x4 = 0; x4 < nact; ++x4)
                      for (size_t x5 = 0; x5 < nact; ++x5) {
                        double v = -r3[x5 + nact * (x4 + nact * (x2 + nact * (x3 + nact * (x1 + nact * x0))))];
                        if (x1 == x3) {
                          v -= r2[x5 + nact * (x4 + nact * (x2 + nact * x0))];
                          if (x2 == x4) v -= r1[x5 + nact * x0];
                        }
                        if (x1 == x4) {
                          v -= r2[x5 + nact * (x0 + nact * (x2 + nact * x3))];
                          if (x2 == x3) v += 2.0 * r1[x5 + nact * x0];
                        }
                        if (x2 == x3) v += 2.0 * r2[x5 + nact * (x4 + nact * (x1 + nact * x0))];
                        if (x2 == x4) v -= r2[x5 + nact * (x3 + nact * (x1 + nact * x0))];
                        col[x5 + nact * (x4 + nact * x3)] = v;
                      }
                }
              }
            }
            const int nthr = (nth > 1 && ncblk >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), ncblk)) : 1;
#ifdef _OPENMP
            #pragma omp parallel num_threads(nthr) proc_bind(close) if (nthr > 1)
#endif
            {
              ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(nthr > 1 ? 1 : nth);
              std::vector<double> Ml, Mc, tile;
#ifdef _OPENMP
              #pragma omp for schedule(dynamic, 1)
#endif
              for (size_t ic = 0; ic < ncblk; ++ic) {
                const Index& bc = cblocks[ic];
                const size_t nc = bc.size();
                Ml.assign(n3 * nc, 0.0);
                const double alp = lv.alpha;
                for (const auto& bx3 : ablocks) {
                  const size_t o3 = bx3.offset() - a_off, n3b = bx3.size();
                  for (const auto& bx4 : ablocks) {
                    const size_t o4 = bx4.offset() - a_off, n4b = bx4.size();
                    for (const auto& bx5 : ablocks) {
                      const size_t o5 = bx5.offset() - a_off, n5b = bx5.size();
                      const double* pa = nullptr;
                      const double* pb = nullptr;
                      size_t sz = 0;
                      if (!lv.get_ptrs_4d(bx5, bx4, bc, bx3, pa, pb, sz)) continue;
                      for (size_t j3 = 0; j3 < n3b; ++j3)
                        for (size_t jc = 0; jc < nc; ++jc)
                          for (size_t j4 = 0; j4 < n4b; ++j4) {
                            const size_t soff = n5b * (j4 + n4b * (jc + nc * j3));
                            double* const dp = Ml.data() + o5 + nact * ((o4 + j4) + nact * (o3 + j3)) + n3 * jc;
                            if (pa && pb) {
                              for (size_t j5 = 0; j5 < n5b; ++j5) dp[j5] = pa[soff + j5] + alp * pb[soff + j5];
                            } else if (pa) {
                              std::copy_n(pa + soff, n5b, dp);
                            } else {
                              for (size_t j5 = 0; j5 < n5b; ++j5) dp[j5] = alp * pb[soff + j5];
                            }
                          }
                    }
                  }
                }
                Mc.assign(nc * n3, 0.0);
                impl::blas_dgemm("T", "N", nc, n3, n3, 1.0, Ml.data(), n3, Mg6.data(), n3, 0.0, Mc.data(), nc);
                for (const auto& bx1 : ablocks) {
                  const size_t o1 = bx1.offset() - a_off, n1b = bx1.size();
                  for (const auto& bx0 : ablocks) {
                    const size_t o0 = bx0.offset() - a_off, n0b = bx0.size();
                    for (const auto& bx2 : ablocks) {
                      size_t doff = 0, dsz = 0;
                      if (!impl::locate_4d(Den1, bc, bx2, bx0, bx1, doff, dsz)) continue;
                      const size_t o2 = bx2.offset() - a_off, n2b = bx2.size();
                      tile.resize(dsz);
                      for (size_t j1 = 0; j1 < n1b; ++j1)
                        for (size_t j0 = 0; j0 < n0b; ++j0)
                          for (size_t j2 = 0; j2 < n2b; ++j2) {
                            const double* const sp = Mc.data() + nc * ((o2 + j2) + nact * ((o1 + j1) + nact * (o0 + j0)));
                            std::copy_n(sp, nc, tile.data() + nc * (j2 + n2b * (j0 + n0b * j1)));
                          }
                      impl::add_tile_local(den_base, doff, tile.data(), dsz, shared_den1_output);
                    }
                  }
                }
              }
            }
          }

          // Sector 9: xxxa: Den1(x1,x2,x0,a1) += sum_{x5,x4,x3} G62(x5,x0,x4,x3,x2,x1)*L(x5,a1,x4,x3)
          if (nvblk > 0) {
            std::vector<double> Mg62(n6, 0.0); // [x5 + n*(x4 + n*x3), x1 + n*(x2 + n*x0)]
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && nact >= 6)
#endif
            for (size_t x0 = 0; x0 < nact; ++x0) {
              for (size_t x2 = 0; x2 < nact; ++x2) {
                for (size_t x1 = 0; x1 < nact; ++x1) {
                  double* const col = Mg62.data() + n3 * (x1 + nact * (x2 + nact * x0));
                  for (size_t x3 = 0; x3 < nact; ++x3)
                    for (size_t x4 = 0; x4 < nact; ++x4)
                      for (size_t x5 = 0; x5 < nact; ++x5) {
                        double v = r3[x5 + nact * (x0 + nact * (x4 + nact * (x3 + nact * (x2 + nact * x1))))];
                        if (x2 == x3) v += r2[x5 + nact * (x0 + nact * (x4 + nact * x1))];
                        col[x5 + nact * (x4 + nact * x3)] = v;
                      }
                }
              }
            }
            const int nthr = (nth > 1 && nvblk >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), nvblk)) : 1;
#ifdef _OPENMP
            #pragma omp parallel num_threads(nthr) proc_bind(close) if (nthr > 1)
#endif
            {
              ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(nthr > 1 ? 1 : nth);
              std::vector<double> Ml, Mc, tile;
#ifdef _OPENMP
              #pragma omp for schedule(dynamic, 1)
#endif
              for (size_t ia = 0; ia < nvblk; ++ia) {
                const Index& ba = vblocks[ia];
                const size_t na = ba.size();
                Ml.assign(n3 * na, 0.0);
                const double alp = lv.alpha;
                for (const auto& bx3 : ablocks) {
                  const size_t o3 = bx3.offset() - a_off, n3b = bx3.size();
                  for (const auto& bx4 : ablocks) {
                    const size_t o4 = bx4.offset() - a_off, n4b = bx4.size();
                    for (const auto& bx5 : ablocks) {
                      const size_t o5 = bx5.offset() - a_off, n5b = bx5.size();
                      const double* pa = nullptr;
                      const double* pb = nullptr;
                      size_t sz = 0;
                      if (!lv.get_ptrs_4d(bx5, ba, bx4, bx3, pa, pb, sz)) continue;
                      for (size_t j3 = 0; j3 < n3b; ++j3)
                        for (size_t j4 = 0; j4 < n4b; ++j4)
                          for (size_t ja = 0; ja < na; ++ja) {
                            const size_t soff = n5b * (ja + na * (j4 + n4b * j3));
                            double* const dp = Ml.data() + o5 + nact * ((o4 + j4) + nact * (o3 + j3)) + n3 * ja;
                            if (pa && pb) {
                              for (size_t j5 = 0; j5 < n5b; ++j5) dp[j5] = pa[soff + j5] + alp * pb[soff + j5];
                            } else if (pa) {
                              std::copy_n(pa + soff, n5b, dp);
                            } else {
                              for (size_t j5 = 0; j5 < n5b; ++j5) dp[j5] = alp * pb[soff + j5];
                            }
                          }
                    }
                  }
                }
                Mc.assign(n3 * na, 0.0);
                impl::blas_dgemm("T", "N", n3, na, n3, 1.0, Mg62.data(), n3, Ml.data(), n3, 0.0, Mc.data(), n3);
                for (const auto& bx0 : ablocks) {
                  const size_t o0 = bx0.offset() - a_off, n0b = bx0.size();
                  for (const auto& bx2 : ablocks) {
                    const size_t o2 = bx2.offset() - a_off, n2b = bx2.size();
                    for (const auto& bx1 : ablocks) {
                      size_t doff = 0, dsz = 0;
                      if (!impl::locate_4d(Den1, bx1, bx2, bx0, ba, doff, dsz)) continue;
                      const size_t o1 = bx1.offset() - a_off, n1b = bx1.size();
                      tile.resize(dsz);
                      for (size_t ja = 0; ja < na; ++ja)
                        for (size_t j0 = 0; j0 < n0b; ++j0)
                          for (size_t j2 = 0; j2 < n2b; ++j2)
                            for (size_t j1 = 0; j1 < n1b; ++j1)
                              tile[j1 + n1b * (j2 + n2b * (j0 + n0b * ja))] =
                                  Mc[(o1 + j1) + nact * ((o2 + j2) + nact * (o0 + j0)) + n3 * ja];
                      impl::add_tile_local(den_base, doff, tile.data(), dsz, shared_den1_output);
                    }
                  }
                }
              }
            }
          }
        }
      });
}

// =========================================================================
// 2b. Exact local zero check for spectator-state short-circuit
// =========================================================================
inline bool tensor_is_all_zero_local(const Tensor_<double>& t) {
  const auto& win = t.storage_window();
  const size_t n = win.localsize();
  const double* const p = win.local_data();
  if (!p || n == 0) return true;
  const size_t head = std::min<size_t>(n, static_cast<size_t>(64));
  for (size_t i = 0; i < head; ++i) {
    if (p[i] != 0.0) return false;
  }
  if (n <= head) return true;
  const size_t chunk = 4096ull;
  const size_t nchunks = (n - head + chunk - 1ull) / chunk;
  const int nth = ::bagel::thread_budget::worker_threads();
  std::atomic<bool> found_nz(false);
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && nchunks >= 8)
#endif
  for (size_t ci = 0; ci < nchunks; ++ci) {
    if (found_nz.load(std::memory_order_relaxed)) continue;
    const size_t beg = head + ci * chunk;
    const size_t end = std::min<size_t>(n, beg + chunk);
    for (size_t i = beg; i < end; ++i) {
      if (p[i] != 0.0) {
        found_nz.store(true, std::memory_order_relaxed);
        break;
      }
    }
  }
  return !found_nz.load(std::memory_order_relaxed);
}

// =========================================================================
// 2c. Direct BLAS-3 Phase-2 densityq_direct4 (Task28..250 + ContractDensity)
//     Zero l2_work copy (on-the-fly L_eff = l2_a + alpha * l2_b), zero rank-6
//     Gamma allocations (6-DGEMM R3 reuse), zero giant (nv,nv,na,na) /
//     (na,nv,nc,nv) / (nc,nv,nc,na) V2 intermediates, tile-parallel BLAS-3.
// =========================================================================
inline void eval_density2_direct4_fast(
    Tensor_<double>& den2,
    const bool reset,
    RDM<3>* const weight,
    const Tensor_<double>* rdm0,
    const Tensor_<double>* rdm1,
    const Tensor_<double>* rdm2,
    const Tensor_<double>* rdm3,
    const Tensor_<double>& t2,
    const Tensor_<double>& l2_a,
    const double alpha,
    const Tensor_<double>* l2_b,
    const IndexRange& closed,
    const IndexRange& active,
    const IndexRange& virt,
    const bool include_caca = true) {
  if (reset) den2.zero();
  const size_t A = static_cast<size_t>(active.size());
  if (A == 0) return;
  if (!weight || weight->norb() < 0 || static_cast<size_t>(weight->norb()) != A)
    throw std::invalid_argument("eval_density2_direct4_fast requires valid direct4 RDM<3> weight");

  const size_t C = static_cast<size_t>(closed.size());
  const size_t V = static_cast<size_t>(virt.size());
  const size_t A2 = A * A;
  const size_t A3 = A2 * A;
  const size_t A4 = A2 * A2;
  const size_t A6 = A3 * A3;

  const size_t c_off = (closed.nblock() > 0) ? closed.front().offset() : 0;
  const size_t a_off = active.front().offset();
  const size_t v_off = (virt.nblock() > 0) ? virt.front().offset() : 0;

  const auto& cblocks = closed.range();
  const auto& ablocks = active.range();
  const auto& vblocks = virt.range();
  const size_t ncblk = cblocks.size();
  const size_t nvblk = vblocks.size();

  size_t max_nc = 1, max_na = 1;
  for (const auto& b : cblocks) max_nc = std::max<size_t>(max_nc, b.size());
  for (const auto& b : vblocks) max_na = std::max<size_t>(max_na, b.size());

  const int nth = ::bagel::thread_budget::worker_threads();
  const impl::LinearTensorView tv(t2, 0.0, nullptr);
  const impl::LinearTensorView lv(l2_a, alpha, l2_b);

  const double r0v = impl::unpack_rdm0(rdm0);
  std::vector<double> r1, r2, r3;
  impl::unpack_rdm1(rdm1, A, r1);
  impl::unpack_rdm2(rdm2, A, r2);
  impl::unpack_rdm3(rdm3, A, r3);

  auto R1 = [&](const size_t i, const size_t j) -> double {
    return r1[i + A * j];
  };
  auto R2 = [&](const size_t i, const size_t j, const size_t k, const size_t l) -> double {
    return r2[i + A * (j + A * (k + A * l))];
  };
  auto R3 = [&](const size_t i, const size_t j, const size_t k,
                const size_t l, const size_t m, const size_t n) -> double {
    return r3[i + A * (j + A * (k + A * (l + A * (m + A * n))))];
  };

  auto G65 = [&](const size_t x1, const size_t x0) -> double { return R1(x1, x0); };
  auto G16 = [&](const size_t x0, const size_t x1) -> double {
    return ((x0 == x1) ? (2.0 * r0v) : 0.0) - R1(x0, x1);
  };
  auto G60 = [&](const size_t x3, const size_t x0, const size_t x2, const size_t x1) -> double {
    return R2(x3, x0, x2, x1);
  };
  auto G32 = [&](const size_t x3, const size_t x0, const size_t x1, const size_t x2) -> double {
    return ((x1 == x2) ? (2.0 * R1(x3, x0)) : 0.0) - R2(x3, x0, x1, x2);
  };
  auto G35 = [&](const size_t x3, const size_t x2, const size_t x1, const size_t x0) -> double {
    return ((x1 == x2) ? R1(x3, x0) : 0.0) + R2(x3, x2, x1, x0);
  };
  auto G7 = [&](const size_t x2, const size_t x3, const size_t x1, const size_t x0) -> double {
    double v = -R2(x2, x3, x1, x0);
    if (x1 == x3) v -= R1(x2, x0);
    if (x2 == x3) v += 2.0 * R1(x1, x0);
    return v;
  };
  auto G12 = [&](const size_t x3, const size_t x2, const size_t x0, const size_t x1) -> double {
    double v = -R2(x3, x2, x0, x1);
    if (x0 == x1) v += 2.0 * R1(x3, x2);
    if (x0 == x2) v -= R1(x3, x1);
    return v;
  };
  auto G14 = [&](const size_t x0, const size_t x3, const size_t x2, const size_t x1) -> double {
    double v = -R2(x0, x3, x2, x1);
    if (x0 == x3) v += 2.0 * R1(x2, x1);
    if (x2 == x3 && x0 == x1) v += 2.0 * r0v;
    if (x0 == x1) v -= R1(x2, x3);
    if (x2 == x3) v -= R1(x0, x1);
    return v;
  };
  auto G22 = [&](const size_t x3, const size_t x1, const size_t x0, const size_t x2) -> double {
    double v = R2(x3, x1, x0, x2);
    if (x0 == x1) v += R1(x3, x2);
    if (x0 == x2) v -= 2.0 * R1(x3, x1);
    return v;
  };
  auto G29 = [&](const size_t x1, const size_t x3, const size_t x2, const size_t x0) -> double {
    double v = R2(x1, x3, x2, x0);
    if (x1 == x3) v -= 2.0 * R1(x2, x0);
    if (x2 == x3) v += R1(x1, x0);
    return v;
  };
  auto G1 = [&](const size_t x0, const size_t x3, const size_t x1, const size_t x2) -> double {
    double v = R2(x0, x3, x1, x2);
    if (x1 == x3 && x0 == x2) v -= 2.0 * r0v;
    if (x0 == x2) v += R1(x1, x3);
    if (x1 == x2 && x0 == x3) v += 4.0 * r0v;
    if (x0 == x3) v -= 2.0 * R1(x1, x2);
    if (x1 == x2) v -= 2.0 * R1(x0, x3);
    if (x1 == x3) v += R1(x0, x2);
    return v;
  };
  auto G3 = [&](const size_t x1, const size_t x3, const size_t x0, const size_t x2) -> double {
    double v = -R2(x1, x3, x0, x2);
    if (x1 == x3 && x0 == x2) v -= 4.0 * r0v;
    if (x0 == x2) v += 2.0 * R1(x1, x3);
    if (x1 == x2 && x0 == x3) v += 2.0 * r0v;
    if (x0 == x3) v -= R1(x1, x2);
    if (x1 == x2) v -= R1(x0, x3);
    if (x1 == x3) v += 2.0 * R1(x0, x2);
    return v;
  };

  std::vector<double> G65_mat(A2, 0.0);
  std::vector<double> G16_Tmat(A2, 0.0);
  for (size_t x0 = 0; x0 < A; ++x0)
    for (size_t x1 = 0; x1 < A; ++x1) {
      G65_mat[x1 + A * x0] = G65(x1, x0);
      G16_Tmat[x1 + A * x0] = G16(x0, x1);
    }

  // Output 9 dense blocks (col-major: [row + nrow * col])
  std::vector<double> D_cc(C * C, 0.0);
  std::vector<double> D_cx(C * A, 0.0);
  std::vector<double> D_cv(C * V, 0.0);
  std::vector<double> D_xc(A * C, 0.0);
  std::vector<double> D_xx(A * A, 0.0);
  std::vector<double> D_xv(A * V, 0.0);
  std::vector<double> D_vc(V * C, 0.0);
  std::vector<double> D_vx(V * A, 0.0);
  std::vector<double> D_vv(V * V, 0.0);

  // Combined R3 contraction vector for G0 + G31 + G92 (last two indices are (x3, x2))
  std::vector<double> V_r3(A4, 0.0);

  auto add_G0_deltas_and_Vr3 = [&](const std::vector<double>& I1_raw) {
    auto I1 = [&](const size_t x5, const size_t x4, const size_t x1, const size_t x0) -> double {
      return I1_raw[x5 + A * (x4 + A * (x0 + A * x1))];
    };
    for (size_t x4 = 0; x4 < A; ++x4)
      for (size_t x1 = 0; x1 < A; ++x1)
        for (size_t x5 = 0; x5 < A; ++x5)
          for (size_t x0 = 0; x0 < A; ++x0)
            V_r3[x0 + A * (x5 + A * (x1 + A * x4))] += I1(x5, x4, x1, x0);

    double t_a = 0.0, t_b = 0.0;
    for (size_t p = 0; p < A; ++p)
      for (size_t q = 0; q < A; ++q) {
        t_a += I1(q, p, q, p);
        t_b += I1(p, q, q, p);
      }
    const double t_ab = -2.0 * t_a + 4.0 * t_b;

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && A >= 6)
#endif
    for (size_t idx = 0; idx < A2; ++idx) {
      const size_t x2 = idx % A;
      const size_t x3 = idx / A;
      double sr0 = 0.0;
      for (size_t p = 0; p < A; ++p) {
        sr0 += 4.0 * I1(x3, p, p, x2)
             - 2.0 * I1(p, x3, p, x2)
             - 2.0 * I1(x3, p, x2, p)
             + 4.0 * I1(p, x3, x2, p);
      }
      double s = r0v * sr0 + R1(x3, x2) * t_ab;
      for (size_t p = 0; p < A; ++p) {
        for (size_t q = 0; q < A; ++q) {
          s += -2.0 * R1(x3, q) * I1(q, p, p, x2)
             +  1.0 * R1(x3, q) * I1(p, q, p, x2)
             +  1.0 * R1(p, q) * I1(q, x3, p, x2)
             -  2.0 * R1(p, q) * I1(x3, q, p, x2)
             +  1.0 * R1(x3, q) * I1(q, p, x2, p)
             +  1.0 * R1(q, x2) * I1(x3, p, q, p)
             -  2.0 * R1(x3, q) * I1(p, q, x2, p)
             -  2.0 * R1(q, x2) * I1(p, x3, q, p)
             -  2.0 * R1(p, q) * I1(q, x3, x2, p)
             +  1.0 * R1(p, q) * I1(x3, q, x2, p)
             -  2.0 * R1(p, x2) * I1(x3, q, q, p)
             +  1.0 * R1(p, x2) * I1(q, x3, q, p);
        }
      }
      for (size_t p = 0; p < A; ++p) {
        for (size_t q = 0; q < A; ++q) {
          for (size_t r = 0; r < A; ++r) {
            s +=  1.0 * R2(x3, p, q, r) * I1(p, r, q, x2)
               +  1.0 * R2(q, p, x3, x2) * I1(p, r, q, r)
               -  2.0 * R2(q, r, x3, x2) * I1(p, r, q, p)
               +  1.0 * R2(r, p, x3, q) * I1(p, q, x2, r)
               -  2.0 * R2(r, p, x3, x2) * I1(p, q, q, r)
               +  1.0 * R2(r, q, x3, x2) * I1(p, q, p, r)
               +  1.0 * R2(r, p, q, x2) * I1(p, x3, q, r)
               +  1.0 * R2(q, r, p, x2) * I1(x3, r, q, p);
          }
        }
      }
      D_xx[x2 + A * x3] += s;
    }
  };

  auto add_G31_deltas_and_Vr3 = [&](const std::vector<double>& I94_raw) {
    auto I94 = [&](const size_t x5, const size_t x4, const size_t x1, const size_t x0) -> double {
      return I94_raw[x5 + A * (x4 + A * (x0 + A * x1))];
    };
    for (size_t x4 = 0; x4 < A; ++x4)
      for (size_t x1 = 0; x1 < A; ++x1)
        for (size_t x0 = 0; x0 < A; ++x0)
          for (size_t x5 = 0; x5 < A; ++x5)
            V_r3[x5 + A * (x0 + A * (x1 + A * x4))] -= I94(x5, x4, x1, x0);

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && A >= 6)
#endif
    for (size_t idx = 0; idx < A2; ++idx) {
      const size_t x2 = idx % A;
      const size_t x3 = idx / A;
      double s = 0.0;
      for (size_t x0 = 0; x0 < A; ++x0)
        for (size_t x5 = 0; x5 < A; ++x5)
          s += 2.0 * R1(x5, x0) * I94(x5, x3, x2, x0);
      for (size_t x0 = 0; x0 < A; ++x0)
        for (size_t x5 = 0; x5 < A; ++x5)
          for (size_t p = 0; p < A; ++p) {
            s += 2.0 * R2(x5, x0, x3, x2) * I94(x5, p, p, x0)
               - 1.0 * R2(x5, x0, x3, p)  * I94(x5, p, x2, x0)
               - 1.0 * R2(x5, x0, p, x2)  * I94(x5, x3, p, x0);
          }
      D_xx[x2 + A * x3] += s;
    }
  };

  auto add_G34_into_Dxx = [&](const std::vector<double>& I103_raw) {
    auto I103 = [&](const size_t x5, const size_t x4, const size_t x1, const size_t x0) -> double {
      return I103_raw[x5 + A * (x4 + A * (x0 + A * x1))];
    };
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && A >= 4)
#endif
    for (size_t idx = 0; idx < A2; ++idx) {
      const size_t x2 = idx % A;
      const size_t x3 = idx / A;
      double s = 0.0;
      for (size_t x0 = 0; x0 < A; ++x0)
        for (size_t x1 = 0; x1 < A; ++x1)
          for (size_t x4 = 0; x4 < A; ++x4)
            for (size_t x5 = 0; x5 < A; ++x5)
              s += R3(x5, x4, x3, x2, x1, x0) * I103(x5, x4, x1, x0);
      for (size_t x0 = 0; x0 < A; ++x0)
        for (size_t x5 = 0; x5 < A; ++x5)
          s += R1(x5, x0) * I103(x5, x3, x2, x0);
      for (size_t x0 = 0; x0 < A; ++x0)
        for (size_t x5 = 0; x5 < A; ++x5)
          for (size_t p = 0; p < A; ++p) {
            s += R2(x5, x0, x3, x2) * I103(x5, p, p, x0)
               + R2(x5, p, x3, x0)  * I103(x5, p, x2, x0)
               + R2(x5, x2, p, x0)  * I103(x5, x3, p, x0);
          }
      D_xx[x2 + A * x3] += s;
    }
  };

  // =========================================================================
  // PASS 1A: xxcx (arst) & xvxx (rist) -> I16, I175, density_four + 6-DGEMM R3 reuse
  // =========================================================================
  std::vector<double> Tarst_rev(A3 * C, 0.0);
  std::vector<double> Larst_mat(A3 * C, 0.0);
  if (C > 0) {
    const int nt_c = (nth > 1 && ncblk >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), ncblk)) : 1;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) num_threads(nt_c) proc_bind(close) if (nt_c > 1)
#endif
    for (size_t ic = 0; ic < ncblk; ++ic) {
      const Index& bc = cblocks[ic];
      const size_t nc = bc.size();
      const size_t co = bc.offset() - c_off;
      const double alp = lv.alpha;
      for (const auto& bx2 : ablocks) {
        const size_t o2 = bx2.offset() - a_off, n2 = bx2.size();
        for (const auto& bx1 : ablocks) {
          const size_t o1 = bx1.offset() - a_off, n1 = bx1.size();
          for (const auto& bx0 : ablocks) {
            const size_t o0 = bx0.offset() - a_off, n0 = bx0.size();
            const double* pa = nullptr;
            const double* pb = nullptr;
            size_t sz = 0;
            if (tv.get_ptrs_4d(bx0, bx1, bc, bx2, pa, pb, sz) && pa) {
              for (size_t j2 = 0; j2 < n2; ++j2)
                for (size_t jc = 0; jc < nc; ++jc)
                  for (size_t j1 = 0; j1 < n1; ++j1) {
                    const size_t soff = n0 * (j1 + n1 * (jc + nc * j2));
                    const size_t db = (o2 + j2) + A * (o1 + j1) + A3 * (co + jc);
                    for (size_t j0 = 0; j0 < n0; ++j0)
                      Tarst_rev[db + A2 * (o0 + j0)] = pa[soff + j0];
                  }
            }
            if (lv.get_ptrs_4d(bx0, bx1, bc, bx2, pa, pb, sz)) {
              for (size_t j2 = 0; j2 < n2; ++j2)
                for (size_t jc = 0; jc < nc; ++jc)
                  for (size_t j1 = 0; j1 < n1; ++j1) {
                    const size_t soff = n0 * (j1 + n1 * (jc + nc * j2));
                    double* const dp = Larst_mat.data() + o0 + A * ((o1 + j1) + A * (o2 + j2)) + A3 * (co + jc);
                    if (pa && pb) {
                      for (size_t j0 = 0; j0 < n0; ++j0) dp[j0] = pa[soff + j0] + alp * pb[soff + j0];
                    } else if (pa) {
                      std::copy_n(pa + soff, n0, dp);
                    } else {
                      for (size_t j0 = 0; j0 < n0; ++j0) dp[j0] = alp * pb[soff + j0];
                    }
                  }
            }
          }
        }
      }
    }
  }

  std::vector<double> Trist_rev(A3 * V, 0.0);
  std::vector<double> Trist_021(A3 * V, 0.0);
  std::vector<double> Trist_01_2a(A3 * V, 0.0);
  std::vector<double> Lrist_mat(A3 * V, 0.0);
  if (V > 0) {
    const int nt_v = (nth > 1 && nvblk >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), nvblk)) : 1;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) num_threads(nt_v) proc_bind(close) if (nt_v > 1)
#endif
    for (size_t ia = 0; ia < nvblk; ++ia) {
      const Index& ba = vblocks[ia];
      const size_t na = ba.size();
      const size_t ao = ba.offset() - v_off;
      const double alp = lv.alpha;
      for (const auto& bx2 : ablocks) {
        const size_t o2 = bx2.offset() - a_off, n2 = bx2.size();
        for (const auto& bx1 : ablocks) {
          const size_t o1 = bx1.offset() - a_off, n1 = bx1.size();
          for (const auto& bx0 : ablocks) {
            const size_t o0 = bx0.offset() - a_off, n0 = bx0.size();
            const double* pa = nullptr;
            const double* pb = nullptr;
            size_t sz = 0;
            if (tv.get_ptrs_4d(bx0, ba, bx1, bx2, pa, pb, sz) && pa) {
              for (size_t j2 = 0; j2 < n2; ++j2)
                for (size_t j1 = 0; j1 < n1; ++j1)
                  for (size_t ja = 0; ja < na; ++ja) {
                    const size_t soff = n0 * (ja + na * (j1 + n1 * j2));
                    const size_t ag = ao + ja;
                    const size_t d_rev = (o2 + j2) + A * (o1 + j1) + A3 * ag;
                    double* const d_021 = Trist_021.data() + o0 + A * ((o2 + j2) + A * (o1 + j1)) + A3 * ag;
                    double* const d_012 = Trist_01_2a.data() + o0 + A * (o1 + j1) + A2 * ((o2 + j2) + A * ag);
                    for (size_t j0 = 0; j0 < n0; ++j0) {
                      const double v = pa[soff + j0];
                      Trist_rev[d_rev + A2 * (o0 + j0)] = v;
                      d_021[j0] = v;
                      d_012[j0] = v;
                    }
                  }
            }
            if (lv.get_ptrs_4d(bx0, ba, bx1, bx2, pa, pb, sz)) {
              for (size_t j2 = 0; j2 < n2; ++j2)
                for (size_t j1 = 0; j1 < n1; ++j1)
                  for (size_t ja = 0; ja < na; ++ja) {
                    const size_t soff = n0 * (ja + na * (j1 + n1 * j2));
                    double* const dp = Lrist_mat.data() + o0 + A * ((o1 + j1) + A * (o2 + j2)) + A3 * (ao + ja);
                    if (pa && pb) {
                      for (size_t j0 = 0; j0 < n0; ++j0) dp[j0] = pa[soff + j0] + alp * pb[soff + j0];
                    } else if (pa) {
                      std::copy_n(pa + soff, n0, dp);
                    } else {
                      for (size_t j0 = 0; j0 < n0; ++j0) dp[j0] = alp * pb[soff + j0];
                    }
                  }
            }
          }
        }
      }
    }
  }

  // I16, I175 -> density_four::add_weight + low_density -> Task70 transpose -> free immediately!
  {
    std::vector<double> I16(A6, 0.0);
    std::vector<double> I175(A6, 0.0);
    {
      ::bagel::thread_budget::ScopedMklLocalThreads mkl_all(nth);
      if (C > 0)
        impl::blas_dgemm("N", "T", A3, A3, C, 1.0, Larst_mat.data(), A3, Tarst_rev.data(), A3, 0.0, I16.data(), A3);
      if (V > 0)
        impl::blas_dgemm("N", "T", A3, A3, V, 1.0, Lrist_mat.data(), A3, Trist_rev.data(), A3, 0.0, I175.data(), A3);
    }
    std::vector<double> low(A2, 0.0);
    {
      impl::ScopedOmpNumThreads omp_guard(nth);
      density_four::add_weight(A, I16.data(), I175.data(), weight->data());
      density_four::low_density(A, I16.data(), I175.data(), r1.data(), r2.data(), r3.data(), low.data(), 0, 1);
    }
    // Task70 transposes I15(x4, x3) -> den2(x3, x4)
    for (size_t x4 = 0; x4 < A; ++x4)
      for (size_t x3 = 0; x3 < A; ++x3)
        D_xx[x3 + A * x4] += low[x4 + A * x3];
  }
  std::vector<double>().swap(Trist_rev);

  // Tiny contracted tables I22_base, I37_base, I181_base, I240_base
  std::vector<double> I22_base(A * C, 0.0);
  std::vector<double> I37_base(A * C, 0.0);
  std::vector<double> I181_base(A * V, 0.0);
  std::vector<double> I240_base(A * V, 0.0);
  {
    ::bagel::thread_budget::ScopedMklLocalThreads mkl_all(nth);
    if (C > 0) {
      std::vector<double> M_G7(A * A3, 0.0);
      std::vector<double> M_G12(A * A3, 0.0);
      for (size_t x0 = 0; x0 < A; ++x0)
        for (size_t x1 = 0; x1 < A; ++x1)
          for (size_t x2 = 0; x2 < A; ++x2)
            for (size_t x3 = 0; x3 < A; ++x3) {
              M_G7[x3 + A * (x2 + A * (x1 + A * x0))] = G7(x2, x3, x1, x0);
              M_G12[x0 + A * (x3 + A * (x2 + A * x1))] = G12(x3, x2, x0, x1);
            }
      impl::blas_dgemm("N", "N", A, C, A3, 1.0, M_G7.data(), A, Tarst_rev.data(), A3, 0.0, I22_base.data(), A);
      impl::blas_dgemm("N", "N", A, C, A3, 1.0, M_G12.data(), A, Larst_mat.data(), A3, 0.0, I37_base.data(), A);
    }
    if (V > 0) {
      std::vector<double> M_G60_T(A * A3, 0.0);
      std::vector<double> M_G60_L(A * A3, 0.0);
      for (size_t x0 = 0; x0 < A; ++x0)
        for (size_t x1 = 0; x1 < A; ++x1)
          for (size_t x2 = 0; x2 < A; ++x2)
            for (size_t x3 = 0; x3 < A; ++x3) {
              M_G60_T[x3 + A * (x0 + A * (x2 + A * x1))] = G60(x3, x0, x2, x1);
              M_G60_L[x0 + A * (x3 + A * (x2 + A * x1))] = G60(x3, x0, x2, x1);
            }
      impl::blas_dgemm("N", "N", A, V, A3, 1.0, M_G60_T.data(), A, Trist_021.data(), A3, 0.0, I181_base.data(), A);
      impl::blas_dgemm("N", "N", A, V, A3, 1.0, M_G60_L.data(), A, Lrist_mat.data(), A3, 0.0, I240_base.data(), A);
    }
  }

  // 6-DGEMM R3 reuse for ALL 12 G*_arst and G*_rist tables (single A^6 R3_buf)
  std::vector<double> G6_Tarst(A3 * C, 0.0);
  std::vector<double> G9_Tarst(A3 * C, 0.0);
  std::vector<double> G4_Tarst(A3 * C, 0.0);
  std::vector<double> G6_Larst(A3 * C, 0.0);
  std::vector<double> G2_Larst(A3 * C, 0.0);
  std::vector<double> G28_Larst(A3 * C, 0.0);
  std::vector<double> G62_Trist(A3 * V, 0.0);
  std::vector<double> G56_Trist(A3 * V, 0.0);
  std::vector<double> G57_Trist(A3 * V, 0.0);
  std::vector<double> G62_Lrist(A3 * V, 0.0);
  std::vector<double> G37_Lrist(A3 * V, 0.0);
  std::vector<double> G51_Lrist(A3 * V, 0.0);

  {
    std::vector<double> R3_buf(A6, 0.0);
    if (C > 0) {
      // M_arst[a+A*(b+A*c), d+A*(e+A*f)] = R3(a, b, d, c, e, f)
#ifdef _OPENMP
      #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && A >= 5)
#endif
      for (size_t col = 0; col < A3; ++col) {
        const size_t d = col % A;
        const size_t e = (col / A) % A;
        const size_t f = col / A2;
        double* const dst = R3_buf.data() + A3 * col;
        for (size_t c_i = 0; c_i < A; ++c_i)
          for (size_t b = 0; b < A; ++b)
            for (size_t a_i = 0; a_i < A; ++a_i)
              dst[a_i + A * (b + A * c_i)] = R3(a_i, b, d, c_i, e, f);
      }
      {
        ::bagel::thread_budget::ScopedMklLocalThreads mkl_all(nth);
        impl::blas_dgemm("N", "N", A3, C, A3, 1.0, R3_buf.data(), A3, Tarst_rev.data(), A3, 0.0, G9_Tarst.data(), A3);
        impl::blas_dgemm("T", "N", A3, C, A3, 1.0, R3_buf.data(), A3, Larst_mat.data(), A3, 0.0, G2_Larst.data(), A3);
      }
      const size_t n_ac = A3 * C;
      for (size_t i = 0; i < n_ac; ++i) {
        G6_Tarst[i] = -G9_Tarst[i];
        G6_Larst[i] = -G2_Larst[i];
        G28_Larst[i] = G2_Larst[i];
      }
      // M_G4[x5+A*(x3+A*x4), x2+A*(x1+A*x0)] = R3(x2, x5, x3, x4, x1, x0)
#ifdef _OPENMP
      #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && A >= 5)
#endif
      for (size_t col = 0; col < A3; ++col) {
        const size_t x2 = col % A;
        const size_t x1 = (col / A) % A;
        const size_t x0 = col / A2;
        double* const dst = R3_buf.data() + A3 * col;
        for (size_t x4 = 0; x4 < A; ++x4)
          for (size_t x3 = 0; x3 < A; ++x3)
            for (size_t x5 = 0; x5 < A; ++x5)
              dst[x5 + A * (x3 + A * x4)] = R3(x2, x5, x3, x4, x1, x0);
      }
      {
        ::bagel::thread_budget::ScopedMklLocalThreads mkl_all(nth);
        impl::blas_dgemm("N", "N", A3, C, A3, 1.0, R3_buf.data(), A3, Tarst_rev.data(), A3, 0.0, G4_Tarst.data(), A3);
      }
      // Exact R2/R1 delta corrections for all 6 arst tables (parallel over c)
      const int nt_arst = (nth > 1 && C >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), C)) : 1;
#ifdef _OPENMP
      #pragma omp parallel for schedule(static) num_threads(nt_arst) proc_bind(close) if (nt_arst > 1)
#endif
      for (size_t c = 0; c < C; ++c) {
        const double* const tcol = Tarst_rev.data() + A3 * c;
        const double* const lcol = Larst_mat.data() + A3 * c;
        auto tv_c = [&](const size_t x0, const size_t x1, const size_t x2) -> double {
          return tcol[x2 + A * (x1 + A * x0)];
        };
        auto lv_c = [&](const size_t x5, const size_t x4, const size_t x3) -> double {
          return lcol[x5 + A * (x4 + A * x3)];
        };
        double* const g6t = G6_Tarst.data() + A3 * c;
        double* const g9t = G9_Tarst.data() + A3 * c;
        double* const g4t = G4_Tarst.data() + A3 * c;
        double* const g6l = G6_Larst.data() + A3 * c;
        double* const g2l = G2_Larst.data() + A3 * c;
        double* const g28 = G28_Larst.data() + A3 * c;
        for (size_t x3 = 0; x3 < A; ++x3) {
          for (size_t x4 = 0; x4 < A; ++x4) {
            for (size_t x5 = 0; x5 < A; ++x5) {
              double d6 = 0.0, d9 = 0.0, d4 = 0.0;
              for (size_t x0 = 0; x0 < A; ++x0) {
                const double t34 = tv_c(x0, x3, x4);
                const double t43 = tv_c(x0, x4, x3);
                const double r50 = R1(x5, x0);
                d6 += r50 * (-t34 + 2.0 * t43);
                d9 += r50 * (-2.0 * t34 + t43);
                d4 += R1(x3, x0) * (-2.0 * tv_c(x0, x4, x5) + tv_c(x0, x5, x4));
              }
              if (x3 == x5) {
                for (size_t x0 = 0; x0 < A; ++x0)
                  for (size_t p = 0; p < A; ++p)
                    d4 += R1(p, x0) * (tv_c(x0, x4, p) - 2.0 * tv_c(x0, p, x4));
                for (size_t x0 = 0; x0 < A; ++x0)
                  for (size_t x1 = 0; x1 < A; ++x1)
                    for (size_t x2 = 0; x2 < A; ++x2)
                      d4 += R2(x2, x4, x1, x0) * tv_c(x0, x1, x2);
              }
              if (x3 == x4) {
                for (size_t x0 = 0; x0 < A; ++x0)
                  for (size_t p = 0; p < A; ++p)
                    d4 += R1(p, x0) * (-2.0 * tv_c(x0, x5, p) + 4.0 * tv_c(x0, p, x5));
                for (size_t x0 = 0; x0 < A; ++x0)
                  for (size_t x1 = 0; x1 < A; ++x1)
                    for (size_t x2 = 0; x2 < A; ++x2)
                      d4 += -2.0 * R2(x2, x5, x1, x0) * tv_c(x0, x1, x2);
              }
              for (size_t x0 = 0; x0 < A; ++x0) {
                for (size_t p = 0; p < A; ++p) {
                  const double t_x3p = tv_c(x0, x3, p);
                  const double t_x4p = tv_c(x0, x4, p);
                  const double t_px3 = tv_c(x0, p, x3);
                  const double t_px4 = tv_c(x0, p, x4);
                  d6 += -R2(x5, x4, p, x0) * t_x3p
                      - R2(x5, x0, p, x3) * t_x4p
                      + 2.0 * R2(x5, x4, p, x0) * t_px3
                      - R2(x5, x3, p, x0) * t_px4;
                  d9 += R2(x5, x0, p, x4) * t_x3p
                      + R2(x5, x3, p, x0) * t_x4p
                      + R2(x5, x4, p, x0) * t_px3
                      - 2.0 * R2(x5, x3, p, x0) * t_px4;
                  d4 += R2(p, x5, x3, x0) * t_x4p
                      + R2(x3, x4, p, x0) * tv_c(x0, x5, p)
                      + R2(x3, x5, p, x0) * t_px4
                      - 2.0 * R2(x3, x4, p, x0) * tv_c(x0, p, x5);
                }
              }
              g6t[x5 + A * (x4 + A * x3)] += d6;
              g9t[x5 + A * (x3 + A * x4)] += d9;
              g4t[x5 + A * (x3 + A * x4)] += d4;
            }
          }
        }
        for (size_t x0 = 0; x0 < A; ++x0) {
          for (size_t x1 = 0; x1 < A; ++x1) {
            for (size_t x2 = 0; x2 < A; ++x2) {
              double d6l = 0.0, d2l = 0.0, d28 = 0.0;
              for (size_t x5 = 0; x5 < A; ++x5) {
                const double l21 = lv_c(x5, x2, x1);
                const double l12 = lv_c(x5, x1, x2);
                const double r50 = R1(x5, x0);
                d6l += r50 * (-l21 + 2.0 * l12);
                d28 += r50 * (-2.0 * l21 + l12);
                d2l += R1(x5, x2) * (-2.0 * lv_c(x5, x1, x0) + lv_c(x5, x0, x1));
              }
              if (x0 == x2) {
                for (size_t x5 = 0; x5 < A; ++x5)
                  for (size_t p = 0; p < A; ++p)
                    d2l += R1(x5, p) * (-2.0 * lv_c(x5, p, x1) + lv_c(x5, x1, p));
                for (size_t x5 = 0; x5 < A; ++x5)
                  for (size_t x4 = 0; x4 < A; ++x4)
                    for (size_t x3 = 0; x3 < A; ++x3)
                      d2l += R2(x5, x4, x1, x3) * lv_c(x5, x4, x3);
              }
              if (x1 == x2) {
                for (size_t x5 = 0; x5 < A; ++x5)
                  for (size_t p = 0; p < A; ++p)
                    d2l += R1(x5, p) * (4.0 * lv_c(x5, p, x0) - 2.0 * lv_c(x5, x0, p));
                for (size_t x5 = 0; x5 < A; ++x5)
                  for (size_t x4 = 0; x4 < A; ++x4)
                    for (size_t x3 = 0; x3 < A; ++x3)
                      d2l += -2.0 * R2(x5, x4, x0, x3) * lv_c(x5, x4, x3);
              }
              for (size_t x5 = 0; x5 < A; ++x5) {
                for (size_t p = 0; p < A; ++p) {
                  const double l_p1 = lv_c(x5, p, x1);
                  const double l_1p = lv_c(x5, x1, p);
                  const double l_p2 = lv_c(x5, p, x2);
                  const double l_2p = lv_c(x5, x2, p);
                  d6l += -R2(x5, p, x2, x0) * l_p1
                       - R2(x5, x0, x2, p) * l_1p
                       + 2.0 * R2(x5, p, x1, x0) * l_p2
                       - R2(x5, p, x1, x0) * l_2p;
                  d28 += -2.0 * R2(x5, p, x2, x0) * l_p1
                       + R2(x5, p, x2, x0) * l_1p
                       + R2(x5, p, x1, x0) * l_p2
                       + R2(x5, x0, x1, p) * l_2p;
                  d2l += -2.0 * R2(x5, p, x1, x2) * lv_c(x5, p, x0)
                       + R2(x5, p, x1, x2) * lv_c(x5, x0, p)
                       + R2(x5, p, x0, x2) * l_p1
                       + R2(x5, x2, x0, p) * l_1p;
                }
              }
              g6l[x2 + A * (x1 + A * x0)] += d6l;
              g2l[x0 + A * (x1 + A * x2)] += d2l;
              g28[x1 + A * (x2 + A * x0)] += d28;
            }
          }
        }
      }
      // Task77: D_cc += -Larst_mat^T * G6_Tarst
      {
        ::bagel::thread_budget::ScopedMklLocalThreads mkl_all(nth);
        impl::blas_dgemm("T", "N", C, C, A3, -1.0, Larst_mat.data(), A3, G6_Tarst.data(), A3, 1.0, D_cc.data(), C);
      }
    }
    std::vector<double>().swap(Tarst_rev);
    std::vector<double>().swap(Larst_mat);

    if (V > 0) {
      // M_rist[a+A*(b+A*c), d+A*(e+A*f)] = R3(a, d, b, c, e, f)
#ifdef _OPENMP
      #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && A >= 5)
#endif
      for (size_t col = 0; col < A3; ++col) {
        const size_t d = col % A;
        const size_t e = (col / A) % A;
        const size_t f = col / A2;
        double* const dst = R3_buf.data() + A3 * col;
        for (size_t c_i = 0; c_i < A; ++c_i)
          for (size_t b = 0; b < A; ++b)
            for (size_t a_i = 0; a_i < A; ++a_i)
              dst[a_i + A * (b + A * c_i)] = R3(a_i, d, b, c_i, e, f);
      }
      std::vector<double> R2_54_01(A4, 0.0);
      std::vector<double> R2_53_01(A4, 0.0);
      for (size_t x1 = 0; x1 < A; ++x1)
        for (size_t x0 = 0; x0 < A; ++x0) {
          const size_t c01 = x0 + A * x1;
          for (size_t x4 = 0; x4 < A; ++x4)
            for (size_t x5 = 0; x5 < A; ++x5) {
              R2_54_01[x5 + A * x4 + A2 * c01] = R2(x5, x0, x4, x1);
              R2_53_01[x5 + A * x4 + A2 * c01] = R2(x5, x1, x4, x0);
            }
        }
      std::vector<double> D_62T(A3 * V, 0.0);
      std::vector<double> D_57T(A3 * V, 0.0);
      std::vector<double> D_62L(A3 * V, 0.0);
      {
        ::bagel::thread_budget::ScopedMklLocalThreads mkl_all(nth);
        impl::blas_dgemm("N", "N", A3, V, A3, 1.0, R3_buf.data(), A3, Trist_021.data(), A3, 0.0, G62_Trist.data(), A3);
        impl::blas_dgemm("T", "N", A3, V, A3, 1.0, R3_buf.data(), A3, Lrist_mat.data(), A3, 0.0, G62_Lrist.data(), A3);
        impl::blas_dgemm("N", "N", A3, V, A3, 1.0, r3.data(), A3, Trist_021.data(), A3, 0.0, G57_Trist.data(), A3);
        impl::blas_dgemm("N", "N", A2, A * V, A2, 1.0, R2_54_01.data(), A2, Trist_01_2a.data(), A2, 0.0, D_62T.data(), A2);
        impl::blas_dgemm("N", "N", A2, A * V, A2, 1.0, R2_53_01.data(), A2, Trist_01_2a.data(), A2, 0.0, D_57T.data(), A2);
        impl::blas_dgemm("T", "N", A2, A * V, A2, 1.0, R2_54_01.data(), A2, Lrist_mat.data(), A2, 0.0, D_62L.data(), A2);
      }
      const int nt_rist = (nth > 1 && V >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), V)) : 1;
#ifdef _OPENMP
      #pragma omp parallel for schedule(static) num_threads(nt_rist) proc_bind(close) if (nt_rist > 1)
#endif
      for (size_t a = 0; a < V; ++a) {
        double* const g62t = G62_Trist.data() + A3 * a;
        double* const g56t = G56_Trist.data() + A3 * a;
        double* const g57t = G57_Trist.data() + A3 * a;
        double* const g62l = G62_Lrist.data() + A3 * a;
        double* const g37l = G37_Lrist.data() + A3 * a;
        double* const g51l = G51_Lrist.data() + A3 * a;
        for (size_t i = 0; i < A3; ++i) {
          g56t[i] = -g62t[i];
          g37l[i] = -g62l[i];
          g51l[i] = g62l[i];
        }
        const double* const d62t = D_62T.data() + A3 * a;
        const double* const d57t = D_57T.data() + A3 * a;
        const double* const d62l = D_62L.data() + A3 * a;
        const double* const i181a = I181_base.data() + A * a;
        const double* const i240a = I240_base.data() + A * a;
        for (size_t x3 = 0; x3 < A; ++x3)
          for (size_t x4 = 0; x4 < A; ++x4)
            for (size_t x5 = 0; x5 < A; ++x5) {
              g62t[x5 + A * (x4 + A * x3)] += d62t[x5 + A * (x4 + A * x3)];
              double v56 = -d62t[x5 + A * (x3 + A * x4)];
              double v57 =  d57t[x5 + A * (x3 + A * x4)];
              if (x3 == x4) {
                v56 += 2.0 * i181a[x5];
                v57 += i181a[x5];
              }
              g56t[x5 + A * (x3 + A * x4)] += v56;
              g57t[x5 + A * (x4 + A * x3)] += v57;
            }
        for (size_t x1 = 0; x1 < A; ++x1)
          for (size_t x2 = 0; x2 < A; ++x2)
            for (size_t x0 = 0; x0 < A; ++x0) {
              g62l[x0 + A * (x2 + A * x1)] += d62l[x0 + A * (x1 + A * x2)];
              double v37 = -d62l[x0 + A * (x2 + A * x1)];
              double v51 =  d62l[x2 + A * (x0 + A * x1)];
              if (x1 == x2) {
                v37 += 2.0 * i240a[x0];
                v51 += i240a[x0];
              }
              g37l[x0 + A * (x1 + A * x2)] += v37;
              g51l[x2 + A * (x1 + A * x0)] += v51;
            }
      }
      // Task190: D_vv += G62_Trist^T * Lrist_mat
      {
        ::bagel::thread_budget::ScopedMklLocalThreads mkl_all(nth);
        impl::blas_dgemm("T", "N", V, V, A3, 1.0, G62_Trist.data(), A3, Lrist_mat.data(), A3, 1.0, D_vv.data(), V);
      }
    }
  }
  std::vector<double>().swap(Trist_021);
  std::vector<double>().swap(Trist_01_2a);
  std::vector<double>().swap(Lrist_mat);

  // =========================================================================
  // PASS 1B: cxcx (ccaa) — pure BLAS-3 DGEMMs
  // =========================================================================
  std::vector<double> W_T_cxcx(A2 * C * C, 0.0);
  std::vector<double> W_L_cxcx(A2 * C * C, 0.0);
  if (C > 0) {
    std::vector<double> Tcxcx(A2 * C * C, 0.0);
    std::vector<double> Lcxcx(A2 * C * C, 0.0);
    const int nt_cc = (nth > 1 && ncblk >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), ncblk)) : 1;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) num_threads(nt_cc) proc_bind(close) if (nt_cc > 1)
#endif
    for (size_t ic2 = 0; ic2 < ncblk; ++ic2) {
      const Index& bc2 = cblocks[ic2];
      const size_t nc2 = bc2.size();
      const size_t c2o = bc2.offset() - c_off;
      const double alp = lv.alpha;
      for (const auto& bc1 : cblocks) {
        const size_t nc1 = bc1.size();
        const size_t c1o = bc1.offset() - c_off;
        for (const auto& bx1 : ablocks) {
          const size_t o1 = bx1.offset() - a_off, n1 = bx1.size();
          for (const auto& bx0 : ablocks) {
            const size_t o0 = bx0.offset() - a_off, n0 = bx0.size();
            const double* pa = nullptr;
            const double* pb = nullptr;
            size_t sz = 0;
            if (tv.get_ptrs_4d(bc1, bx0, bc2, bx1, pa, pb, sz) && pa) {
              for (size_t jx1 = 0; jx1 < n1; ++jx1)
                for (size_t j2 = 0; j2 < nc2; ++j2)
                  for (size_t jx0 = 0; jx0 < n0; ++jx0) {
                    const size_t soff = nc1 * (jx0 + n0 * (j2 + nc2 * jx1));
                    const size_t p = (o0 + jx0) + A * (o1 + jx1);
                    const size_t col0 = c1o + C * (c2o + j2);
                    for (size_t j1 = 0; j1 < nc1; ++j1)
                      Tcxcx[p + A2 * (col0 + j1)] = pa[soff + j1];
                  }
            }
            if (lv.get_ptrs_4d(bc1, bx0, bc2, bx1, pa, pb, sz)) {
              for (size_t jx1 = 0; jx1 < n1; ++jx1)
                for (size_t j2 = 0; j2 < nc2; ++j2)
                  for (size_t jx0 = 0; jx0 < n0; ++jx0) {
                    const size_t soff = nc1 * (jx0 + n0 * (j2 + nc2 * jx1));
                    const size_t p = (o0 + jx0) + A * (o1 + jx1);
                    const size_t col0 = c1o + C * (c2o + j2);
                    if (pa && pb) {
                      for (size_t j1 = 0; j1 < nc1; ++j1)
                        Lcxcx[p + A2 * (col0 + j1)] = pa[soff + j1] + alp * pb[soff + j1];
                    } else if (pa) {
                      for (size_t j1 = 0; j1 < nc1; ++j1)
                        Lcxcx[p + A2 * (col0 + j1)] = pa[soff + j1];
                    } else {
                      for (size_t j1 = 0; j1 < nc1; ++j1)
                        Lcxcx[p + A2 * (col0 + j1)] = alp * pb[soff + j1];
                    }
                  }
            }
          }
        }
      }
    }

    std::vector<double> I1_raw(A4, 0.0);
    std::vector<double> M_G1(A4, 0.0), M_G3T(A4, 0.0), M_G3L(A4, 0.0);
    for (size_t x1 = 0; x1 < A; ++x1)
      for (size_t x0 = 0; x0 < A; ++x0)
        for (size_t x2 = 0; x2 < A; ++x2)
          for (size_t x3 = 0; x3 < A; ++x3) {
            M_G1[x3 + A * x2 + A2 * (x0 + A * x1)] = -4.0 * G1(x0, x3, x1, x2);
            M_G3T[x2 + A * x3 + A2 * (x0 + A * x1)] = -2.0 * G3(x1, x3, x0, x2);
            M_G3L[x2 + A * x3 + A2 * (x1 + A * x0)] = -2.0 * G3(x3, x1, x2, x0);
          }
    std::vector<double> I4(A2 * C * C, 0.0);
    std::vector<double> G2_p(A2 * C * A, 0.0);
    std::vector<double> G4_p(A2 * C * A, 0.0);
    for (size_t x2 = 0; x2 < A; ++x2)
      for (size_t c1 = 0; c1 < C; ++c1)
        for (size_t x1 = 0; x1 < A; ++x1)
          for (size_t x0 = 0; x0 < A; ++x0) {
            G2_p[x0 + A * x1 + A2 * c1 + (A2 * C) * x2] = G2_Larst[x0 + A * (x1 + A * x2) + A3 * c1];
            G4_p[x0 + A * x1 + A2 * c1 + (A2 * C) * x2] = G4_Tarst[x0 + A * (x2 + A * x1) + A3 * c1];
          }
    {
      ::bagel::thread_budget::ScopedMklLocalThreads mkl_all(nth);
      impl::blas_dgemm("N", "T", A2, A2, C * C, 2.0, Lcxcx.data(), A2, Tcxcx.data(), A2, 0.0, I1_raw.data(), A2);
      impl::blas_dgemm("N", "N", A2, C * C, A2, 1.0, M_G1.data(), A2, Tcxcx.data(), A2, 0.0, I4.data(), A2);
      impl::blas_dgemm("T", "N", C, C, A2 * C, 1.0, Lcxcx.data(), A2 * C, I4.data(), A2 * C, 1.0, D_cc.data(), C);
      impl::blas_dgemm("T", "N", A, C, A2 * C, 2.0, G2_p.data(), A2 * C, Tcxcx.data(), A2 * C, 1.0, D_xc.data(), A);
      impl::blas_dgemm("T", "N", C, A, A2 * C, 2.0, Lcxcx.data(), A2 * C, G4_p.data(), A2 * C, 1.0, D_cx.data(), C);
      impl::blas_dgemm("N", "N", A2, C * C, A2, 1.0, M_G3T.data(), A2, Tcxcx.data(), A2, 0.0, W_T_cxcx.data(), A2);
      impl::blas_dgemm("N", "N", A2, C * C, A2, 1.0, M_G3L.data(), A2, Lcxcx.data(), A2, 0.0, W_L_cxcx.data(), A2);
    }
    add_G0_deltas_and_Vr3(I1_raw);
  }
  std::vector<double>().swap(G2_Larst);
  std::vector<double>().swap(G4_Tarst);

  // Helper to gather (T_airs, T_arbs, L_airs, L_arbs) for a (SubIndex sc, Index ba) tile
  auto gather_cvxx_xvcx_tile = [&](const impl::SubIndex& sc, const Index& ba,
                                   std::vector<double>& T_airs, std::vector<double>& T_arbs,
                                   std::vector<double>& L_airs, std::vector<double>& L_arbs) {
    const size_t nc_sub = sc.len;
    const size_t nc_blk = sc.blk.size();
    const size_t na = ba.size();
    const size_t nca = nc_sub * na;
    const double alp = lv.alpha;
    T_airs.assign(A2 * nca, 0.0);
    T_arbs.assign(A2 * nca, 0.0);
    L_airs.assign(A2 * nca, 0.0);
    L_arbs.assign(A2 * nca, 0.0);
    for (const auto& bx1 : ablocks) {
      const size_t o1 = bx1.offset() - a_off, n1 = bx1.size();
      for (const auto& bx0 : ablocks) {
        const size_t o0 = bx0.offset() - a_off, n0 = bx0.size();
        const double* pa = nullptr;
        const double* pb = nullptr;
        size_t sz = 0;
        // xvcx: (bx0, ba, sc.blk, bx1)
        if (tv.get_ptrs_4d(bx0, ba, sc.blk, bx1, pa, pb, sz) && pa) {
          for (size_t jx1 = 0; jx1 < n1; ++jx1)
            for (size_t jc = 0; jc < nc_sub; ++jc)
              for (size_t ja = 0; ja < na; ++ja) {
                const size_t soff = n0 * (ja + na * ((sc.lo + jc) + nc_blk * jx1));
                double* const dp = T_airs.data() + o0 + A * (o1 + jx1) + A2 * (jc + nc_sub * ja);
                std::copy_n(pa + soff, n0, dp);
              }
        }
        if (lv.get_ptrs_4d(bx0, ba, sc.blk, bx1, pa, pb, sz)) {
          for (size_t jx1 = 0; jx1 < n1; ++jx1)
            for (size_t jc = 0; jc < nc_sub; ++jc)
              for (size_t ja = 0; ja < na; ++ja) {
                const size_t soff = n0 * (ja + na * ((sc.lo + jc) + nc_blk * jx1));
                double* const dp = L_airs.data() + o0 + A * (o1 + jx1) + A2 * (jc + nc_sub * ja);
                if (pa && pb) {
                  for (size_t jx0 = 0; jx0 < n0; ++jx0) dp[jx0] = pa[soff + jx0] + alp * pb[soff + jx0];
                } else if (pa) {
                  std::copy_n(pa + soff, n0, dp);
                } else {
                  for (size_t jx0 = 0; jx0 < n0; ++jx0) dp[jx0] = alp * pb[soff + jx0];
                }
              }
        }
        // cvxx: (sc.blk, ba, bx0, bx1)
        if (tv.get_ptrs_4d(sc.blk, ba, bx0, bx1, pa, pb, sz) && pa) {
          for (size_t jx1 = 0; jx1 < n1; ++jx1)
            for (size_t jx0 = 0; jx0 < n0; ++jx0)
              for (size_t ja = 0; ja < na; ++ja) {
                const size_t soff = sc.lo + nc_blk * (ja + na * (jx0 + n0 * jx1));
                const size_t p = (o0 + jx0) + A * (o1 + jx1);
                const size_t col0 = nc_sub * ja;
                for (size_t jc = 0; jc < nc_sub; ++jc)
                  T_arbs[p + A2 * (col0 + jc)] = pa[soff + jc];
              }
        }
        if (lv.get_ptrs_4d(sc.blk, ba, bx0, bx1, pa, pb, sz)) {
          for (size_t jx1 = 0; jx1 < n1; ++jx1)
            for (size_t jx0 = 0; jx0 < n0; ++jx0)
              for (size_t ja = 0; ja < na; ++ja) {
                const size_t soff = sc.lo + nc_blk * (ja + na * (jx0 + n0 * jx1));
                const size_t p = (o0 + jx0) + A * (o1 + jx1);
                const size_t col0 = nc_sub * ja;
                if (pa && pb) {
                  for (size_t jc = 0; jc < nc_sub; ++jc)
                    L_arbs[p + A2 * (col0 + jc)] = pa[soff + jc] + alp * pb[soff + jc];
                } else if (pa) {
                  for (size_t jc = 0; jc < nc_sub; ++jc)
                    L_arbs[p + A2 * (col0 + jc)] = pa[soff + jc];
                } else {
                  for (size_t jc = 0; jc < nc_sub; ++jc)
                    L_arbs[p + A2 * (col0 + jc)] = alp * pb[soff + jc];
                }
              }
        }
      }
    }
  };

  // =========================================================================
  // PASS 1C: cvxx (arbs) & xvcx (airs) -> M_T, M_L, I94, I103, 8 cross-terms,
  //          U_T_dir/exc, U_L_dir/exc, zero-Q D_cc & D_vv
  // =========================================================================
  std::vector<double> M_T(C * V, 0.0);
  std::vector<double> M_L(C * V, 0.0);
  std::vector<double> U_T_dir(A2 * C * V, 0.0);
  std::vector<double> U_T_exc(A2 * C * V, 0.0);
  std::vector<double> U_L_dir(A2 * C * V, 0.0);
  std::vector<double> U_L_exc(A2 * C * V, 0.0);

  if (C > 0 && V > 0) {
    std::vector<double> M_G32(A4, 0.0), M_G35(A4, 0.0), M_UL_d(A4, 0.0), M_UL_e1(A4, 0.0), M_UL_e2(A4, 0.0);
    for (size_t x1 = 0; x1 < A; ++x1)
      for (size_t x0 = 0; x0 < A; ++x0) {
        const size_t c01 = x0 + A * x1;
        for (size_t x2 = 0; x2 < A; ++x2)
          for (size_t x3 = 0; x3 < A; ++x3) {
            const size_t r32 = x3 + A * x2;
            M_G32[r32 + A2 * c01] = G32(x3, x0, x1, x2);
            M_G35[r32 + A2 * c01] = G35(x3, x2, x1, x0);
            M_UL_d[r32 + A2 * c01] = G35(x0, x1, x3, x2);
            M_UL_e1[r32 + A2 * c01] = G32(x0, x3, x2, x1);
            M_UL_e2[r32 + A2 * c01] = G35(x0, x1, x2, x3);
          }
      }

    // Reorder 8 G* tables into [x0 + A*x1 + A2*(x2 + A*(a or c))] and free originals
    std::vector<double> G37_r(A3 * V, 0.0), G51_r(A3 * V, 0.0), G56_r(A3 * V, 0.0), G57_r(A3 * V, 0.0);
    for (size_t a = 0; a < V; ++a)
      for (size_t x2 = 0; x2 < A; ++x2)
        for (size_t x1 = 0; x1 < A; ++x1)
          for (size_t x0 = 0; x0 < A; ++x0) {
            const size_t idx = x0 + A * x1 + A2 * (x2 + A * a);
            G37_r[idx] = G37_Lrist[x0 + A * (x1 + A * x2) + A3 * a];
            G51_r[idx] = G51_Lrist[x2 + A * (x1 + A * x0) + A3 * a];
            G56_r[idx] = G56_Trist[x0 + A * (x2 + A * x1) + A3 * a];
            G57_r[idx] = G57_Trist[x0 + A * (x1 + A * x2) + A3 * a];
          }
    std::vector<double> G9_r(A3 * C, 0.0), G6T_r(A3 * C, 0.0), G28_r(A3 * C, 0.0), G6L_r(A3 * C, 0.0);
    for (size_t c = 0; c < C; ++c)
      for (size_t x2 = 0; x2 < A; ++x2)
        for (size_t x1 = 0; x1 < A; ++x1)
          for (size_t x0 = 0; x0 < A; ++x0) {
            const size_t idx = x0 + A * x1 + A2 * (x2 + A * c);
            G9_r[idx] = G9_Tarst[x0 + A * (x2 + A * x1) + A3 * c];
            G6T_r[idx] = G6_Tarst[x0 + A * (x1 + A * x2) + A3 * c];
            G28_r[idx] = G28_Larst[x1 + A * (x2 + A * x0) + A3 * c];
            G6L_r[idx] = G6_Larst[x2 + A * (x1 + A * x0) + A3 * c];
          }
    std::vector<double>().swap(G37_Lrist);
    std::vector<double>().swap(G51_Lrist);
    std::vector<double>().swap(G56_Trist);
    std::vector<double>().swap(G57_Trist);
    std::vector<double>().swap(G9_Tarst);
    std::vector<double>().swap(G6_Tarst);
    std::vector<double>().swap(G28_Larst);
    std::vector<double>().swap(G6_Larst);

    const size_t sc1c_max = (ncblk * nvblk < static_cast<size_t>(nth)) ? static_cast<size_t>(4) : max_nc;
    const std::vector<impl::SubIndex> c_sub_1c = impl::split_index_range(closed, sc1c_max);
    struct Tile1C { size_t ic; size_t ia; };
    std::vector<Tile1C> tiles_1c;
    tiles_1c.reserve(c_sub_1c.size() * nvblk);
    for (size_t ia = 0; ia < nvblk; ++ia)
      for (size_t ic = 0; ic < c_sub_1c.size(); ++ic)
        tiles_1c.push_back(Tile1C{ic, ia});

    std::vector<double> I94_raw(A4, 0.0);
    std::vector<double> I103_raw(A4, 0.0);
    const size_t nt1c_tasks = tiles_1c.size();
    const int nt1c = (nth > 1 && nt1c_tasks >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), nt1c_tasks)) : 1;
    struct Loc1C {
      std::vector<double> I94, I103, D_xc, D_cx, D_xv, D_vx;
    };
    std::vector<Loc1C> locs1c(nt1c > 1 ? static_cast<size_t>(nt1c) : 0);

#ifdef _OPENMP
    #pragma omp parallel num_threads(nt1c) proc_bind(close) if (nt1c > 1)
#endif
    {
      ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(nt1c > 1 ? 1 : nth);
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#else
      const int tid = 0;
#endif
      if (nt1c > 1) {
        locs1c[tid].I94.assign(A4, 0.0);
        locs1c[tid].I103.assign(A4, 0.0);
        locs1c[tid].D_xc.assign(A * C, 0.0);
        locs1c[tid].D_cx.assign(C * A, 0.0);
        locs1c[tid].D_xv.assign(A * V, 0.0);
        locs1c[tid].D_vx.assign(V * A, 0.0);
      }
      std::vector<double>& l_I94 = (nt1c > 1) ? locs1c[tid].I94 : I94_raw;
      std::vector<double>& l_I103 = (nt1c > 1) ? locs1c[tid].I103 : I103_raw;
      std::vector<double>& l_Dxc = (nt1c > 1) ? locs1c[tid].D_xc : D_xc;
      std::vector<double>& l_Dcx = (nt1c > 1) ? locs1c[tid].D_cx : D_cx;
      std::vector<double>& l_Dxv = (nt1c > 1) ? locs1c[tid].D_xv : D_xv;
      std::vector<double>& l_Dvx = (nt1c > 1) ? locs1c[tid].D_vx : D_vx;

      std::vector<double> T_airs, T_arbs, L_airs, L_arbs, T_comb, L_comb;
      std::vector<double> ta_ic, ta_bc, la_ic, la_bc, utd, ute, uld, ule;

#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t ti = 0; ti < nt1c_tasks; ++ti) {
        const impl::SubIndex& sc = c_sub_1c[tiles_1c[ti].ic];
        const Index& ba = vblocks[tiles_1c[ti].ia];
        const size_t nc = sc.len;
        const size_t na = ba.size();
        const size_t nca = nc * na;
        const size_t ao = ba.offset() - v_off;

        gather_cvxx_xvcx_tile(sc, ba, T_airs, T_arbs, L_airs, L_arbs);
        T_comb.resize(A2 * nca);
        L_comb.resize(A2 * nca);
        for (size_t k = 0; k < A2 * nca; ++k) {
          T_comb[k] = 2.0 * T_arbs[k] - T_airs[k];
          L_comb[k] = 2.0 * L_arbs[k] - L_airs[k];
        }
        for (size_t ja = 0; ja < na; ++ja) {
          const size_t ag = ao + ja;
          for (size_t jc = 0; jc < nc; ++jc) {
            const size_t cg = sc.glob_off + jc;
            const double* const tc = T_comb.data() + A2 * (jc + nc * ja);
            const double* const lc = L_comb.data() + A2 * (jc + nc * ja);
            double mt = 0.0, ml = 0.0;
            for (size_t x1 = 0; x1 < A; ++x1)
              for (size_t x0 = 0; x0 < A; ++x0) {
                mt += G65(x1, x0) * tc[x0 + A * x1];
                ml += G65(x0, x1) * lc[x0 + A * x1];
              }
            M_T[cg + C * ag] = mt;
            M_L[cg + C * ag] = ml;
          }
        }
        impl::blas_dgemm("N", "T", A2, A2, nca,  1.0, L_airs.data(), A2, T_airs.data(), A2, 1.0, l_I94.data(), A2);
        impl::blas_dgemm("N", "T", A2, A2, nca,  1.0, L_comb.data(), A2, T_arbs.data(), A2, 1.0, l_I103.data(), A2);
        impl::blas_dgemm("N", "T", A2, A2, nca, -1.0, L_arbs.data(), A2, T_airs.data(), A2, 1.0, l_I103.data(), A2);

        for (size_t ja = 0; ja < na; ++ja) {
          const size_t ag = ao + ja;
          const size_t col0 = nc * ja;
          impl::blas_dgemm("T", "N", A, nc, A2,  1.0, G37_r.data() + A3 * ag, A2, T_airs.data() + A2 * col0, A2, 1.0, l_Dxc.data() + A * sc.glob_off, A);
          impl::blas_dgemm("T", "N", A, nc, A2, -1.0, G51_r.data() + A3 * ag, A2, T_arbs.data() + A2 * col0, A2, 1.0, l_Dxc.data() + A * sc.glob_off, A);
          impl::blas_dgemm("T", "N", nc, A, A2,  1.0, L_airs.data() + A2 * col0, A2, G56_r.data() + A3 * ag, A2, 1.0, l_Dcx.data() + sc.glob_off, C);
          impl::blas_dgemm("T", "N", nc, A, A2, -1.0, L_arbs.data() + A2 * col0, A2, G57_r.data() + A3 * ag, A2, 1.0, l_Dcx.data() + sc.glob_off, C);
        }
        ta_ic.resize(A2 * na);
        ta_bc.resize(A2 * na);
        la_ic.resize(A2 * na);
        la_bc.resize(A2 * na);
        for (size_t jc = 0; jc < nc; ++jc) {
          const size_t cg = sc.glob_off + jc;
          for (size_t ja = 0; ja < na; ++ja) {
            const size_t src = A2 * (jc + nc * ja);
            const size_t dst = A2 * ja;
            std::copy_n(T_airs.data() + src, A2, ta_ic.data() + dst);
            std::copy_n(T_arbs.data() + src, A2, ta_bc.data() + dst);
            std::copy_n(L_airs.data() + src, A2, la_ic.data() + dst);
            std::copy_n(L_arbs.data() + src, A2, la_bc.data() + dst);
          }
          impl::blas_dgemm("T", "N", A, na, A2, -1.0, G9_r.data() + A3 * cg, A2, la_ic.data(), A2, 1.0, l_Dxv.data() + A * ao, A);
          impl::blas_dgemm("T", "N", A, na, A2,  1.0, G6T_r.data() + A3 * cg, A2, la_bc.data(), A2, 1.0, l_Dxv.data() + A * ao, A);
          impl::blas_dgemm("T", "N", na, A, A2, -1.0, ta_ic.data(), A2, G28_r.data() + A3 * cg, A2, 1.0, l_Dvx.data() + ao, V);
          impl::blas_dgemm("T", "N", na, A, A2,  1.0, ta_bc.data(), A2, G6L_r.data() + A3 * cg, A2, 1.0, l_Dvx.data() + ao, V);
        }

        utd.assign(A2 * nca, 0.0);
        ute.assign(A2 * nca, 0.0);
        uld.assign(A2 * nca, 0.0);
        ule.assign(A2 * nca, 0.0);
        impl::blas_dgemm("N", "N", A2, nca, A2,  1.0, M_G35.data(),   A2, T_comb.data(), A2, 0.0, utd.data(), A2);
        impl::blas_dgemm("N", "N", A2, nca, A2,  1.0, M_G32.data(),   A2, T_airs.data(), A2, 0.0, ute.data(), A2);
        impl::blas_dgemm("N", "N", A2, nca, A2, -1.0, M_G35.data(),   A2, T_arbs.data(), A2, 1.0, ute.data(), A2);
        impl::blas_dgemm("N", "N", A2, nca, A2,  1.0, M_UL_d.data(),  A2, L_comb.data(), A2, 0.0, uld.data(), A2);
        impl::blas_dgemm("N", "N", A2, nca, A2,  1.0, M_UL_e1.data(), A2, L_airs.data(), A2, 0.0, ule.data(), A2);
        impl::blas_dgemm("N", "N", A2, nca, A2, -1.0, M_UL_e2.data(), A2, L_arbs.data(), A2, 1.0, ule.data(), A2);
        for (size_t ja = 0; ja < na; ++ja) {
          const size_t ag = ao + ja;
          for (size_t jc = 0; jc < nc; ++jc) {
            const size_t cg = sc.glob_off + jc;
            const size_t src = A2 * (jc + nc * ja);
            const size_t dst = A2 * (cg + C * ag);
            std::copy_n(utd.data() + src, A2, U_T_dir.data() + dst);
            std::copy_n(ute.data() + src, A2, U_T_exc.data() + dst);
            std::copy_n(uld.data() + src, A2, U_L_dir.data() + dst);
            std::copy_n(ule.data() + src, A2, U_L_exc.data() + dst);
          }
        }
      }
    }
    if (nt1c > 1) {
      for (int t = 0; t < nt1c; ++t) {
        impl::add_inplace(I94_raw, locs1c[t].I94);
        impl::add_inplace(I103_raw, locs1c[t].I103);
        impl::add_inplace(D_xc, locs1c[t].D_xc);
        impl::add_inplace(D_cx, locs1c[t].D_cx);
        impl::add_inplace(D_xv, locs1c[t].D_xv);
        impl::add_inplace(D_vx, locs1c[t].D_vx);
      }
    }
    add_G31_deltas_and_Vr3(I94_raw);
    add_G34_into_Dxx(I103_raw);

    // Zero-Q D_cc from U_T_dir & U_T_exc (parallel over vblocks)
    {
      const int nt_cc = (nth > 1 && nvblk >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), nvblk)) : 1;
      std::vector<std::vector<double>> loc_cc(nt_cc > 1 ? static_cast<size_t>(nt_cc) : 0);
#ifdef _OPENMP
      #pragma omp parallel num_threads(nt_cc) proc_bind(close) if (nt_cc > 1)
#endif
      {
        ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(nt_cc > 1 ? 1 : nth);
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        if (nt_cc > 1) loc_cc[tid].assign(C * C, 0.0);
        std::vector<double>& l_Dcc = (nt_cc > 1) ? loc_cc[tid] : D_cc;
        std::vector<double> La_i, La_b, Ue, Ud;
        const double alp = lv.alpha;
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (size_t ia = 0; ia < nvblk; ++ia) {
          const Index& ba = vblocks[ia];
          const size_t na = ba.size(), ao = ba.offset() - v_off, Ka = A2 * na;
          La_i.assign(Ka * C, 0.0);
          La_b.assign(Ka * C, 0.0);
          Ue.assign(Ka * C, 0.0);
          Ud.assign(Ka * C, 0.0);
          for (const auto& bc : cblocks) {
            const size_t nc = bc.size(), co = bc.offset() - c_off;
            for (const auto& bx2 : ablocks) {
              const size_t o2 = bx2.offset() - a_off, n2 = bx2.size();
              for (const auto& bx3 : ablocks) {
                const size_t o3 = bx3.offset() - a_off, n3 = bx3.size();
                const double* pa = nullptr;
                const double* pb = nullptr;
                size_t sz = 0;
                if (lv.get_ptrs_4d(bx3, ba, bc, bx2, pa, pb, sz)) {
                  for (size_t jx2 = 0; jx2 < n2; ++jx2)
                    for (size_t jc = 0; jc < nc; ++jc)
                      for (size_t ja = 0; ja < na; ++ja) {
                        const size_t soff = n3 * (ja + na * (jc + nc * jx2));
                        double* const dp = La_i.data() + o3 + A * ((o2 + jx2) + A * ja) + Ka * (co + jc);
                        if (pa && pb) {
                          for (size_t jx3 = 0; jx3 < n3; ++jx3) dp[jx3] = pa[soff + jx3] + alp * pb[soff + jx3];
                        } else if (pa) {
                          std::copy_n(pa + soff, n3, dp);
                        } else {
                          for (size_t jx3 = 0; jx3 < n3; ++jx3) dp[jx3] = alp * pb[soff + jx3];
                        }
                      }
                }
                if (lv.get_ptrs_4d(bc, ba, bx3, bx2, pa, pb, sz)) {
                  for (size_t jx2 = 0; jx2 < n2; ++jx2)
                    for (size_t jx3 = 0; jx3 < n3; ++jx3)
                      for (size_t ja = 0; ja < na; ++ja) {
                        const size_t soff = nc * (ja + na * (jx3 + n3 * jx2));
                        const size_t row = (o3 + jx3) + A * ((o2 + jx2) + A * ja);
                        if (pa && pb) {
                          for (size_t jc = 0; jc < nc; ++jc) La_b[row + Ka * (co + jc)] = pa[soff + jc] + alp * pb[soff + jc];
                        } else if (pa) {
                          for (size_t jc = 0; jc < nc; ++jc) La_b[row + Ka * (co + jc)] = pa[soff + jc];
                        } else {
                          for (size_t jc = 0; jc < nc; ++jc) La_b[row + Ka * (co + jc)] = alp * pb[soff + jc];
                        }
                      }
                }
              }
            }
          }
          for (size_t c = 0; c < C; ++c)
            for (size_t ja = 0; ja < na; ++ja) {
              const size_t uoff = A2 * (c + C * (ao + ja));
              const size_t doff = A2 * ja + Ka * c;
              std::copy_n(U_T_exc.data() + uoff, A2, Ue.data() + doff);
              std::copy_n(U_T_dir.data() + uoff, A2, Ud.data() + doff);
            }
          impl::blas_dgemm("T", "N", C, C, Ka, -1.0, La_i.data(), Ka, Ue.data(), Ka, 1.0, l_Dcc.data(), C);
          impl::blas_dgemm("T", "N", C, C, Ka, -1.0, La_b.data(), Ka, Ud.data(), Ka, 1.0, l_Dcc.data(), C);
        }
      }
      if (nt_cc > 1) {
        for (int t = 0; t < nt_cc; ++t) impl::add_inplace(D_cc, loc_cc[t]);
      }
    }

    // Zero-Q D_vv from U_T_dir & U_T_exc (parallel over closed sub-chunks)
    {
      const std::vector<impl::SubIndex> c_sub_vv = impl::split_index_range(closed, static_cast<size_t>(4));
      const size_t ncvv = c_sub_vv.size();
      const int nt_vv = (nth > 1 && ncvv >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), ncvv)) : 1;
      std::vector<std::vector<double>> loc_vv(nt_vv > 1 ? static_cast<size_t>(nt_vv) : 0);
#ifdef _OPENMP
      #pragma omp parallel num_threads(nt_vv) proc_bind(close) if (nt_vv > 1)
#endif
      {
        ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(nt_vv > 1 ? 1 : nth);
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        if (nt_vv > 1) loc_vv[tid].assign(V * V, 0.0);
        std::vector<double>& l_Dvv = (nt_vv > 1) ? loc_vv[tid] : D_vv;
        std::vector<double> La_i, La_b, Ue, Ud;
        const double alp = lv.alpha;
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (size_t ic = 0; ic < ncvv; ++ic) {
          const impl::SubIndex& sc = c_sub_vv[ic];
          const size_t nc = sc.len, nc_blk = sc.blk.size(), Kc = A2 * nc;
          La_i.assign(Kc * V, 0.0);
          La_b.assign(Kc * V, 0.0);
          Ue.assign(Kc * V, 0.0);
          Ud.assign(Kc * V, 0.0);
          for (const auto& ba : vblocks) {
            const size_t na = ba.size(), ao = ba.offset() - v_off;
            for (const auto& bx2 : ablocks) {
              const size_t o2 = bx2.offset() - a_off, n2 = bx2.size();
              for (const auto& bx3 : ablocks) {
                const size_t o3 = bx3.offset() - a_off, n3 = bx3.size();
                const double* pa = nullptr;
                const double* pb = nullptr;
                size_t sz = 0;
                if (lv.get_ptrs_4d(bx3, ba, sc.blk, bx2, pa, pb, sz)) {
                  for (size_t jx2 = 0; jx2 < n2; ++jx2)
                    for (size_t jc = 0; jc < nc; ++jc)
                      for (size_t ja = 0; ja < na; ++ja) {
                        const size_t soff = n3 * (ja + na * ((sc.lo + jc) + nc_blk * jx2));
                        double* const dp = La_i.data() + o3 + A * ((o2 + jx2) + A * jc) + Kc * (ao + ja);
                        if (pa && pb) {
                          for (size_t jx3 = 0; jx3 < n3; ++jx3) dp[jx3] = pa[soff + jx3] + alp * pb[soff + jx3];
                        } else if (pa) {
                          std::copy_n(pa + soff, n3, dp);
                        } else {
                          for (size_t jx3 = 0; jx3 < n3; ++jx3) dp[jx3] = alp * pb[soff + jx3];
                        }
                      }
                }
                if (lv.get_ptrs_4d(sc.blk, ba, bx3, bx2, pa, pb, sz)) {
                  for (size_t jx2 = 0; jx2 < n2; ++jx2)
                    for (size_t jx3 = 0; jx3 < n3; ++jx3)
                      for (size_t ja = 0; ja < na; ++ja) {
                        const size_t soff = sc.lo + nc_blk * (ja + na * (jx3 + n3 * jx2));
                        const size_t p = (o3 + jx3) + A * (o2 + jx2);
                        const size_t col0 = Kc * (ao + ja);
                        if (pa && pb) {
                          for (size_t jc = 0; jc < nc; ++jc) La_b[p + A2 * jc + col0] = pa[soff + jc] + alp * pb[soff + jc];
                        } else if (pa) {
                          for (size_t jc = 0; jc < nc; ++jc) La_b[p + A2 * jc + col0] = pa[soff + jc];
                        } else {
                          for (size_t jc = 0; jc < nc; ++jc) La_b[p + A2 * jc + col0] = alp * pb[soff + jc];
                        }
                      }
                }
              }
            }
          }
          for (size_t a = 0; a < V; ++a)
            for (size_t jc = 0; jc < nc; ++jc) {
              const size_t uoff = A2 * ((sc.glob_off + jc) + C * a);
              const size_t doff = A2 * jc + Kc * a;
              std::copy_n(U_T_exc.data() + uoff, A2, Ue.data() + doff);
              std::copy_n(U_T_dir.data() + uoff, A2, Ud.data() + doff);
            }
          impl::blas_dgemm("T", "N", V, V, Kc, 1.0, Ue.data(), Kc, La_i.data(), Kc, 1.0, l_Dvv.data(), V);
          impl::blas_dgemm("T", "N", V, V, Kc, 1.0, Ud.data(), Kc, La_b.data(), Kc, 1.0, l_Dvv.data(), V);
        }
      }
      if (nt_vv > 1) {
        for (int t = 0; t < nt_vv; ++t) impl::add_inplace(D_vv, loc_vv[t]);
      }
    }
  } else {
    std::vector<double>().swap(G37_Lrist);
    std::vector<double>().swap(G51_Lrist);
    std::vector<double>().swap(G56_Trist);
    std::vector<double>().swap(G57_Trist);
    std::vector<double>().swap(G9_Tarst);
    std::vector<double>().swap(G6_Tarst);
    std::vector<double>().swap(G28_Larst);
    std::vector<double>().swap(G6_Larst);
  }

  // =========================================================================
  // PASS 2: cvcv (aibj) — Pass 2A (nv-free, 6 terms) + Pass 2B (nc-free, 3 terms)
  // =========================================================================
  if (include_caca && C > 0 && V > 0) {
    // --- Pass 2A: tile-parallel over (bc1, sub_c3, ba2) ---
    const size_t sc3_max = std::max<size_t>(1, std::min<size_t>(4, 524288ull / std::max<size_t>(1, max_nc * max_na * V)));
    const std::vector<impl::SubIndex> c3_subs = impl::split_index_range(closed, sc3_max);
    struct Tile2A { size_t ic1; size_t ic3; size_t ia2; };
    std::vector<Tile2A> tiles_2a;
    tiles_2a.reserve(ncblk * c3_subs.size() * nvblk);
    for (size_t ic1 = 0; ic1 < ncblk; ++ic1)
      for (size_t ic3 = 0; ic3 < c3_subs.size(); ++ic3)
        for (size_t ia2 = 0; ia2 < nvblk; ++ia2)
          tiles_2a.push_back(Tile2A{ic1, ic3, ia2});

    double s208 = 0.0;
    std::vector<double> I79(V * A, 0.0);
    std::vector<double> I190_193(A * V, 0.0);
    const size_t nt2a_tasks = tiles_2a.size();
    const int nt2a = (nth > 1 && nt2a_tasks >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), nt2a_tasks)) : 1;
    struct Loc2A {
      double s208;
      std::vector<double> D_vv, D_cv, D_vc, I79, I190_193;
      Loc2A() : s208(0.0) {}
    };
    std::vector<Loc2A> locs2a(nt2a > 1 ? static_cast<size_t>(nt2a) : 0);

#ifdef _OPENMP
    #pragma omp parallel num_threads(nt2a) proc_bind(close) if (nt2a > 1)
#endif
    {
      ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(nt2a > 1 ? 1 : nth);
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#else
      const int tid = 0;
#endif
      if (nt2a > 1) {
        locs2a[tid].s208 = 0.0;
        locs2a[tid].D_vv.assign(V * V, 0.0);
        locs2a[tid].D_cv.assign(C * V, 0.0);
        locs2a[tid].D_vc.assign(V * C, 0.0);
        locs2a[tid].I79.assign(V * A, 0.0);
        locs2a[tid].I190_193.assign(A * V, 0.0);
      }
      double& l_s208 = (nt2a > 1) ? locs2a[tid].s208 : s208;
      std::vector<double>& l_Dvv = (nt2a > 1) ? locs2a[tid].D_vv : D_vv;
      std::vector<double>& l_Dcv = (nt2a > 1) ? locs2a[tid].D_cv : D_cv;
      std::vector<double>& l_Dvc = (nt2a > 1) ? locs2a[tid].D_vc : D_vc;
      std::vector<double>& l_I79 = (nt2a > 1) ? locs2a[tid].I79 : I79;
      std::vector<double>& l_I190 = (nt2a > 1) ? locs2a[tid].I190_193 : I190_193;

      std::vector<double> T_p, Tsp_p, Lsp_p, mt_tile, ml_tile, T_cvcx_p, L_cvcx_p;
      const double alp = lv.alpha;

#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t ti = 0; ti < nt2a_tasks; ++ti) {
        const Index& bc1 = cblocks[tiles_2a[ti].ic1];
        const impl::SubIndex& sc3 = c3_subs[tiles_2a[ti].ic3];
        const Index& ba2 = vblocks[tiles_2a[ti].ia2];
        const size_t nc1 = bc1.size(), c1o = bc1.offset() - c_off;
        const size_t sc3_len = sc3.len, nc3_blk = sc3.blk.size();
        const size_t na2 = ba2.size(), a2o = ba2.offset() - v_off;
        const size_t nc12 = nc1 * na2;
        const size_t K = nc12 * sc3_len;

        T_p.assign(K * V, 0.0);
        Tsp_p.assign(K * V, 0.0);
        Lsp_p.assign(K * V, 0.0);

        for (const auto& ba4 : vblocks) {
          const size_t na4 = ba4.size(), a4o = ba4.offset() - v_off;
          const double* td = nullptr;
          const double* tsw = nullptr;
          const double* lad = nullptr;
          const double* lbd = nullptr;
          const double* lasw = nullptr;
          const double* lbsw = nullptr;
          const double* dummy = nullptr;
          size_t sz = 0;
          const bool has_td = tv.get_ptrs_4d(bc1, ba2, sc3.blk, ba4, td, dummy, sz) && (td != nullptr);
          const bool has_tsw = tv.get_ptrs_4d(bc1, ba4, sc3.blk, ba2, tsw, dummy, sz) && (tsw != nullptr);
          const bool has_ld = lv.get_ptrs_4d(bc1, ba2, sc3.blk, ba4, lad, lbd, sz);
          const bool has_lsw = lv.get_ptrs_4d(bc1, ba4, sc3.blk, ba2, lasw, lbsw, sz);
          if (!has_td && !has_tsw && !has_ld && !has_lsw) continue;

          if (has_td) {
            for (size_t j4 = 0; j4 < na4; ++j4) {
              double* const tp_col = T_p.data() + K * (a4o + j4);
              double* const tsp_col = Tsp_p.data() + K * (a4o + j4);
              for (size_t j3 = 0; j3 < sc3_len; ++j3) {
                const double* const sp = td + nc12 * ((sc3.lo + j3) + nc3_blk * j4);
                double* const dtp = tp_col + nc12 * j3;
                double* const dtsp = tsp_col + nc12 * j3;
                for (size_t q = 0; q < nc12; ++q) {
                  const double v = sp[q];
                  dtp[q] = v;
                  dtsp[q] = 2.0 * v;
                }
              }
            }
          }
          if (has_tsw) {
            for (size_t j4 = 0; j4 < na4; ++j4) {
              double* const tsp_col = Tsp_p.data() + K * (a4o + j4);
              for (size_t j3 = 0; j3 < sc3_len; ++j3) {
                const size_t c3j = sc3.lo + j3;
                double* const dtsp3 = tsp_col + nc12 * j3;
                for (size_t j2 = 0; j2 < na2; ++j2) {
                  const double* const sp = tsw + nc1 * (j4 + na4 * (c3j + nc3_blk * j2));
                  double* const dtsp = dtsp3 + nc1 * j2;
                  for (size_t j1 = 0; j1 < nc1; ++j1) dtsp[j1] -= sp[j1];
                }
              }
            }
          }
          if (has_ld) {
            if (lad && lbd) {
              for (size_t j4 = 0; j4 < na4; ++j4) {
                double* const lsp_col = Lsp_p.data() + K * (a4o + j4);
                for (size_t j3 = 0; j3 < sc3_len; ++j3) {
                  const size_t soff = nc12 * ((sc3.lo + j3) + nc3_blk * j4);
                  const double* const sa = lad + soff;
                  const double* const sb = lbd + soff;
                  double* const dlsp = lsp_col + nc12 * j3;
                  for (size_t q = 0; q < nc12; ++q) dlsp[q] = 2.0 * (sa[q] + alp * sb[q]);
                }
              }
            } else if (lad) {
              for (size_t j4 = 0; j4 < na4; ++j4) {
                double* const lsp_col = Lsp_p.data() + K * (a4o + j4);
                for (size_t j3 = 0; j3 < sc3_len; ++j3) {
                  const double* const sa = lad + nc12 * ((sc3.lo + j3) + nc3_blk * j4);
                  double* const dlsp = lsp_col + nc12 * j3;
                  for (size_t q = 0; q < nc12; ++q) dlsp[q] = 2.0 * sa[q];
                }
              }
            } else {
              for (size_t j4 = 0; j4 < na4; ++j4) {
                double* const lsp_col = Lsp_p.data() + K * (a4o + j4);
                for (size_t j3 = 0; j3 < sc3_len; ++j3) {
                  const double* const sb = lbd + nc12 * ((sc3.lo + j3) + nc3_blk * j4);
                  double* const dlsp = lsp_col + nc12 * j3;
                  const double two_alp = 2.0 * alp;
                  for (size_t q = 0; q < nc12; ++q) dlsp[q] = two_alp * sb[q];
                }
              }
            }
          }
          if (has_lsw) {
            if (lasw && lbsw) {
              for (size_t j4 = 0; j4 < na4; ++j4) {
                double* const lsp_col = Lsp_p.data() + K * (a4o + j4);
                for (size_t j3 = 0; j3 < sc3_len; ++j3) {
                  const size_t c3j = sc3.lo + j3;
                  double* const dlsp3 = lsp_col + nc12 * j3;
                  for (size_t j2 = 0; j2 < na2; ++j2) {
                    const size_t soff = nc1 * (j4 + na4 * (c3j + nc3_blk * j2));
                    const double* const sa = lasw + soff;
                    const double* const sb = lbsw + soff;
                    double* const dlsp = dlsp3 + nc1 * j2;
                    for (size_t j1 = 0; j1 < nc1; ++j1) dlsp[j1] -= (sa[j1] + alp * sb[j1]);
                  }
                }
              }
            } else if (lasw) {
              for (size_t j4 = 0; j4 < na4; ++j4) {
                double* const lsp_col = Lsp_p.data() + K * (a4o + j4);
                for (size_t j3 = 0; j3 < sc3_len; ++j3) {
                  const size_t c3j = sc3.lo + j3;
                  double* const dlsp3 = lsp_col + nc12 * j3;
                  for (size_t j2 = 0; j2 < na2; ++j2) {
                    const double* const sa = lasw + nc1 * (j4 + na4 * (c3j + nc3_blk * j2));
                    double* const dlsp = dlsp3 + nc1 * j2;
                    for (size_t j1 = 0; j1 < nc1; ++j1) dlsp[j1] -= sa[j1];
                  }
                }
              }
            } else {
              for (size_t j4 = 0; j4 < na4; ++j4) {
                double* const lsp_col = Lsp_p.data() + K * (a4o + j4);
                for (size_t j3 = 0; j3 < sc3_len; ++j3) {
                  const size_t c3j = sc3.lo + j3;
                  double* const dlsp3 = lsp_col + nc12 * j3;
                  for (size_t j2 = 0; j2 < na2; ++j2) {
                    const double* const sb = lbsw + nc1 * (j4 + na4 * (c3j + nc3_blk * j2));
                    double* const dlsp = dlsp3 + nc1 * j2;
                    for (size_t j1 = 0; j1 < nc1; ++j1) dlsp[j1] -= alp * sb[j1];
                  }
                }
              }
            }
          }
        }

        // 1) s208 += 4 * dot(T_p, Lsp_p)
        l_s208 += 4.0 * impl::blas_ddot(K * V, T_p.data(), Lsp_p.data());
        // 2) D_vv += 8 * T_p^T * Lsp_p
        impl::blas_dgemm("T", "N", V, V, K, 8.0, T_p.data(), K, Lsp_p.data(), K, 1.0, l_Dvv.data(), V);
        // 3) D_cv & D_vc via M_T_tile & M_L_tile
        mt_tile.resize(nc12);
        ml_tile.resize(nc12);
        for (size_t j2 = 0; j2 < na2; ++j2) {
          const size_t ag = a2o + j2;
          for (size_t j1 = 0; j1 < nc1; ++j1) {
            mt_tile[j1 + nc1 * j2] = M_T[(c1o + j1) + C * ag];
            ml_tile[j1 + nc1 * j2] = M_L[(c1o + j1) + C * ag];
          }
        }
        for (size_t j3 = 0; j3 < sc3_len; ++j3) {
          impl::blas_dgemm("T", "N", 1, V, nc12, 2.0, mt_tile.data(), nc12,
                           Lsp_p.data() + j3 * nc12, K, 1.0, l_Dcv.data() + (sc3.glob_off + j3), C);
          impl::blas_dgemm("T", "N", V, 1, nc12, 2.0, Tsp_p.data() + j3 * nc12, K,
                           ml_tile.data(), nc12, 1.0, l_Dvc.data() + V * (sc3.glob_off + j3), V);
        }
        // 4) I79 & I190_193 via contiguous K-slice read of cvcx(bc1, ba2, sc3.blk, all_x)
        T_cvcx_p.assign(K * A, 0.0);
        L_cvcx_p.assign(K * A, 0.0);
        for (const auto& bx0 : ablocks) {
          const size_t o0 = bx0.offset() - a_off, n0 = bx0.size();
          const double* pa = nullptr;
          const double* pb = nullptr;
          size_t sz = 0;
          if (tv.get_ptrs_4d(bc1, ba2, sc3.blk, bx0, pa, pb, sz) && pa) {
            for (size_t jx0 = 0; jx0 < n0; ++jx0) {
              const size_t soff = nc12 * (sc3.lo + nc3_blk * jx0);
              std::copy_n(pa + soff, K, T_cvcx_p.data() + K * (o0 + jx0));
            }
          }
          if (lv.get_ptrs_4d(bc1, ba2, sc3.blk, bx0, pa, pb, sz)) {
            for (size_t jx0 = 0; jx0 < n0; ++jx0) {
              const size_t soff = nc12 * (sc3.lo + nc3_blk * jx0);
              double* const dp = L_cvcx_p.data() + K * (o0 + jx0);
              if (pa && pb) {
                for (size_t q = 0; q < K; ++q) dp[q] = pa[soff + q] + alp * pb[soff + q];
              } else if (pa) {
                std::copy_n(pa + soff, K, dp);
              } else {
                for (size_t q = 0; q < K; ++q) dp[q] = alp * pb[soff + q];
              }
            }
          }
        }
        impl::blas_dgemm("T", "N", V, A, K, 2.0, Lsp_p.data(), K, T_cvcx_p.data(), K, 1.0, l_I79.data(), V);
        impl::blas_dgemm("T", "N", A, V, K, 2.0, L_cvcx_p.data(), K, Tsp_p.data(), K, 1.0, l_I190.data(), A);
      }
    }
    if (nt2a > 1) {
      for (int t = 0; t < nt2a; ++t) {
        s208 += locs2a[t].s208;
        impl::add_inplace(D_vv, locs2a[t].D_vv);
        impl::add_inplace(D_cv, locs2a[t].D_cv);
        impl::add_inplace(D_vc, locs2a[t].D_vc);
        impl::add_inplace(I79, locs2a[t].I79);
        impl::add_inplace(I190_193, locs2a[t].I190_193);
      }
    }
    for (size_t x1 = 0; x1 < A; ++x1)
      for (size_t x0 = 0; x0 < A; ++x0)
        D_xx[x0 + A * x1] += s208 * G65(x1, x0);
    {
      ::bagel::thread_budget::ScopedMklLocalThreads mkl_all(nth);
      impl::blas_dgemm("N", "T", A, V, A, 1.0, G16_Tmat.data(), A, I79.data(), V, 1.0, D_xv.data(), A);
      impl::blas_dgemm("T", "N", V, A, A, 1.0, I190_193.data(), A, G16_Tmat.data(), A, 1.0, D_vx.data(), V);
    }
    std::vector<double>().swap(M_T);
    std::vector<double>().swap(M_L);

    // --- Pass 2B: tile-parallel over unordered (sc1, ib2 <= ib4) ---
    const size_t sc1_2b_max = std::max<size_t>(1, std::min<size_t>(max_nc, 1048576ull / std::max<size_t>(1, max_na * max_na * C)));
    const std::vector<impl::SubIndex> c1_2b_subs = impl::split_index_range(closed, sc1_2b_max);
    struct Tile2B { size_t ic1; size_t ib2; size_t ib4; };
    std::vector<Tile2B> tiles_2b;
    tiles_2b.reserve(c1_2b_subs.size() * (nvblk * (nvblk + 1) / 2));
    for (size_t ic1 = 0; ic1 < c1_2b_subs.size(); ++ic1)
      for (size_t ib2 = 0; ib2 < nvblk; ++ib2)
        for (size_t ib4 = ib2; ib4 < nvblk; ++ib4)
          tiles_2b.push_back(Tile2B{ic1, ib2, ib4});

    std::vector<double> I222(A * C, 0.0);
    std::vector<double> I246(C * A, 0.0);
    const size_t nt2b_tasks = tiles_2b.size();
    const int nt2b = (nth > 1 && nt2b_tasks >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), nt2b_tasks)) : 1;
    struct Loc2B {
      std::vector<double> D_cc, I222, I246;
    };
    std::vector<Loc2B> locs2b(nt2b > 1 ? static_cast<size_t>(nt2b) : 0);

#ifdef _OPENMP
    #pragma omp parallel num_threads(nt2b) proc_bind(close) if (nt2b > 1)
#endif
    {
      ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(nt2b > 1 ? 1 : nth);
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#else
      const int tid = 0;
#endif
      if (nt2b > 1) {
        locs2b[tid].D_cc.assign(C * C, 0.0);
        locs2b[tid].I222.assign(A * C, 0.0);
        locs2b[tid].I246.assign(C * A, 0.0);
      }
      std::vector<double>& l_Dcc = (nt2b > 1) ? locs2b[tid].D_cc : D_cc;
      std::vector<double>& l_I222 = (nt2b > 1) ? locs2b[tid].I222 : I222;
      std::vector<double>& l_I246 = (nt2b > 1) ? locs2b[tid].I246 : I246;

      std::vector<double> T_12, T_21, L_12, L_21, Sp, L_airj, T_airj;
      const double alp = lv.alpha;

#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t ti = 0; ti < nt2b_tasks; ++ti) {
        const impl::SubIndex& sc1 = c1_2b_subs[tiles_2b[ti].ic1];
        const size_t ib2 = tiles_2b[ti].ib2;
        const size_t ib4 = tiles_2b[ti].ib4;
        const Index& ba2 = vblocks[ib2];
        const Index& ba4 = vblocks[ib4];
        const size_t nc1 = sc1.len, nc1_blk = sc1.blk.size();
        const size_t na2 = ba2.size(), na4 = ba4.size();
        const size_t K = nc1 * na2 * na4;

        T_12.assign(K * C, 0.0);
        T_21.assign(K * C, 0.0);
        L_12.assign(K * C, 0.0);
        L_21.assign(K * C, 0.0);

        for (const auto& bc3 : cblocks) {
          const size_t nc3 = bc3.size(), c3o = bc3.offset() - c_off;
          const double* pa = nullptr;
          const double* pb = nullptr;
          size_t sz = 0;
          // (bc1, ba2, bc3, ba4) -> T_12, L_12
          if (tv.get_ptrs_4d(sc1.blk, ba2, bc3, ba4, pa, pb, sz) && pa) {
            for (size_t j4 = 0; j4 < na4; ++j4)
              for (size_t j3 = 0; j3 < nc3; ++j3)
                for (size_t j2 = 0; j2 < na2; ++j2) {
                  const double* const sp = pa + sc1.lo + nc1_blk * (j2 + na2 * (j3 + nc3 * j4));
                  double* const dp = T_12.data() + nc1 * (j2 + na2 * j4) + K * (c3o + j3);
                  std::copy_n(sp, nc1, dp);
                }
          }
          if (lv.get_ptrs_4d(sc1.blk, ba2, bc3, ba4, pa, pb, sz)) {
            for (size_t j4 = 0; j4 < na4; ++j4)
              for (size_t j3 = 0; j3 < nc3; ++j3)
                for (size_t j2 = 0; j2 < na2; ++j2) {
                  const size_t soff = sc1.lo + nc1_blk * (j2 + na2 * (j3 + nc3 * j4));
                  double* const dp = L_12.data() + nc1 * (j2 + na2 * j4) + K * (c3o + j3);
                  if (pa && pb) {
                    for (size_t j1 = 0; j1 < nc1; ++j1) dp[j1] = pa[soff + j1] + alp * pb[soff + j1];
                  } else if (pa) {
                    std::copy_n(pa + soff, nc1, dp);
                  } else {
                    for (size_t j1 = 0; j1 < nc1; ++j1) dp[j1] = alp * pb[soff + j1];
                  }
                }
          }
          // (bc1, ba4, bc3, ba2) -> T_21, L_21
          if (tv.get_ptrs_4d(sc1.blk, ba4, bc3, ba2, pa, pb, sz) && pa) {
            for (size_t j2 = 0; j2 < na2; ++j2)
              for (size_t j3 = 0; j3 < nc3; ++j3)
                for (size_t j4 = 0; j4 < na4; ++j4) {
                  const double* const sp = pa + sc1.lo + nc1_blk * (j4 + na4 * (j3 + nc3 * j2));
                  double* const dp = T_21.data() + nc1 * (j2 + na2 * j4) + K * (c3o + j3);
                  std::copy_n(sp, nc1, dp);
                }
          }
          if (lv.get_ptrs_4d(sc1.blk, ba4, bc3, ba2, pa, pb, sz)) {
            for (size_t j2 = 0; j2 < na2; ++j2)
              for (size_t j3 = 0; j3 < nc3; ++j3)
                for (size_t j4 = 0; j4 < na4; ++j4) {
                  const size_t soff = sc1.lo + nc1_blk * (j4 + na4 * (j3 + nc3 * j2));
                  double* const dp = L_21.data() + nc1 * (j2 + na2 * j4) + K * (c3o + j3);
                  if (pa && pb) {
                    for (size_t j1 = 0; j1 < nc1; ++j1) dp[j1] = pa[soff + j1] + alp * pb[soff + j1];
                  } else if (pa) {
                    std::copy_n(pa + soff, nc1, dp);
                  } else {
                    for (size_t j1 = 0; j1 < nc1; ++j1) dp[j1] = alp * pb[soff + j1];
                  }
                }
          }
        }

        auto do_2b = [&](const std::vector<double>& Ta, const std::vector<double>& Tb,
                         const std::vector<double>& La, const std::vector<double>& Lb,
                         const bool swapped) {
          Sp.resize(K * C);
          for (size_t q = 0; q < K * C; ++q) Sp[q] = 2.0 * La[q] - Lb[q];
          impl::blas_dgemm("T", "N", C, C, K, -8.0, Sp.data(), K, Ta.data(), K, 1.0, l_Dcc.data(), C);

          L_airj.assign(K * A, 0.0);
          T_airj.assign(K * A, 0.0);
          const Index& baa = swapped ? ba2 : ba4;
          const Index& bbb = swapped ? ba4 : ba2;
          const size_t naa = baa.size();
          for (const auto& bx1 : ablocks) {
            const size_t o1 = bx1.offset() - a_off, n1 = bx1.size();
            const double* pa = nullptr;
            const double* pb = nullptr;
            size_t sz = 0;
            if (lv.get_ptrs_4d(bx1, baa, sc1.blk, bbb, pa, pb, sz)) {
              for (size_t j2 = 0; j2 < na2; ++j2)
                for (size_t j4 = 0; j4 < na4; ++j4) {
                  const size_t jaa = swapped ? j2 : j4;
                  const size_t jbb = swapped ? j4 : j2;
                  for (size_t j1 = 0; j1 < nc1; ++j1) {
                    const size_t soff = n1 * (jaa + naa * ((sc1.lo + j1) + nc1_blk * jbb));
                    const size_t row = j1 + nc1 * (j2 + na2 * j4);
                    if (pa && pb) {
                      for (size_t jx1 = 0; jx1 < n1; ++jx1)
                        L_airj[row + K * (o1 + jx1)] = pa[soff + jx1] + alp * pb[soff + jx1];
                    } else if (pa) {
                      for (size_t jx1 = 0; jx1 < n1; ++jx1)
                        L_airj[row + K * (o1 + jx1)] = pa[soff + jx1];
                    } else {
                      for (size_t jx1 = 0; jx1 < n1; ++jx1)
                        L_airj[row + K * (o1 + jx1)] = alp * pb[soff + jx1];
                    }
                  }
                }
            }
            if (tv.get_ptrs_4d(bx1, baa, sc1.blk, bbb, pa, pb, sz) && pa) {
              for (size_t j2 = 0; j2 < na2; ++j2)
                for (size_t j4 = 0; j4 < na4; ++j4) {
                  const size_t jaa = swapped ? j2 : j4;
                  const size_t jbb = swapped ? j4 : j2;
                  for (size_t j1 = 0; j1 < nc1; ++j1) {
                    const size_t soff = n1 * (jaa + naa * ((sc1.lo + j1) + nc1_blk * jbb));
                    const size_t row = j1 + nc1 * (j2 + na2 * j4);
                    for (size_t jx1 = 0; jx1 < n1; ++jx1)
                      T_airj[row + K * (o1 + jx1)] = pa[soff + jx1];
                  }
                }
            }
          }
          impl::blas_dgemm("T", "N", C, A, K, -2.0, Sp.data(), K, T_airj.data(), K, 1.0, l_I246.data(), C);
          for (size_t q = 0; q < K * C; ++q) Sp[q] = 2.0 * Ta[q] - Tb[q];
          impl::blas_dgemm("T", "N", A, C, K, -2.0, L_airj.data(), K, Sp.data(), K, 1.0, l_I222.data(), A);
        };
        do_2b(T_12, T_21, L_12, L_21, false);
        if (ib2 < ib4) do_2b(T_21, T_12, L_21, L_12, true);
      }
    }
    if (nt2b > 1) {
      for (int t = 0; t < nt2b; ++t) {
        impl::add_inplace(D_cc, locs2b[t].D_cc);
        impl::add_inplace(I222, locs2b[t].I222);
        impl::add_inplace(I246, locs2b[t].I246);
      }
    }
    {
      ::bagel::thread_budget::ScopedMklLocalThreads mkl_all(nth);
      impl::blas_dgemm("T", "N", A, C, A, 1.0, G65_mat.data(), A, I222.data(), A, 1.0, D_xc.data(), A);
      impl::blas_dgemm("N", "T", C, A, A, 1.0, I246.data(), C, G65_mat.data(), A, 1.0, D_cx.data(), C);
    }
  } else {
    std::vector<double>().swap(M_T);
    std::vector<double>().swap(M_L);
  }

  // =========================================================================
  // PASS 3: xvcv (airj) — Pass 3A (nv-free) + Pass 3B (nc-free + risj cross)
  // =========================================================================
  if (C > 0 && V > 0) {
    // --- Pass 3A: tile-parallel over (sub_c2, ba1) ---
    const size_t sc2_max = std::max<size_t>(1, std::min<size_t>(4, 262144ull / std::max<size_t>(1, A * max_na * V)));
    const std::vector<impl::SubIndex> c2_subs = impl::split_index_range(closed, sc2_max);
    struct Tile3A { size_t ic2; size_t ia1; };
    std::vector<Tile3A> tiles_3a;
    tiles_3a.reserve(c2_subs.size() * nvblk);
    for (size_t ic2 = 0; ic2 < c2_subs.size(); ++ic2)
      for (size_t ia1 = 0; ia1 < nvblk; ++ia1)
        tiles_3a.push_back(Tile3A{ic2, ia1});

    std::vector<double> I252(A2, 0.0);
    const size_t nt3a_tasks = tiles_3a.size();
    const int nt3a = (nth > 1 && nt3a_tasks >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), nt3a_tasks)) : 1;
    struct Loc3A {
      std::vector<double> D_cv, D_vc, D_xv, D_vx, I252, D_vv;
    };
    std::vector<Loc3A> locs3a(nt3a > 1 ? static_cast<size_t>(nt3a) : 0);

#ifdef _OPENMP
    #pragma omp parallel num_threads(nt3a) proc_bind(close) if (nt3a > 1)
#endif
    {
      ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(nt3a > 1 ? 1 : nth);
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#else
      const int tid = 0;
#endif
      if (nt3a > 1) {
        locs3a[tid].D_cv.assign(C * V, 0.0);
        locs3a[tid].D_vc.assign(V * C, 0.0);
        locs3a[tid].D_xv.assign(A * V, 0.0);
        locs3a[tid].D_vx.assign(V * A, 0.0);
        locs3a[tid].I252.assign(A2, 0.0);
        locs3a[tid].D_vv.assign(V * V, 0.0);
      }
      std::vector<double>& l_Dcv = (nt3a > 1) ? locs3a[tid].D_cv : D_cv;
      std::vector<double>& l_Dvc = (nt3a > 1) ? locs3a[tid].D_vc : D_vc;
      std::vector<double>& l_Dxv = (nt3a > 1) ? locs3a[tid].D_xv : D_xv;
      std::vector<double>& l_Dvx = (nt3a > 1) ? locs3a[tid].D_vx : D_vx;
      std::vector<double>& l_I252 = (nt3a > 1) ? locs3a[tid].I252 : I252;
      std::vector<double>& l_Dvv = (nt3a > 1) ? locs3a[tid].D_vv : D_vv;

      std::vector<double> T_d, T_sw, L_d, L_sw, T_sp, L_sp, TG, UT_d_p, UT_e_p, UL_d_p, UL_e_p;
      const double alp = lv.alpha;

#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t ti = 0; ti < nt3a_tasks; ++ti) {
        const impl::SubIndex& sc2 = c2_subs[tiles_3a[ti].ic2];
        const Index& ba1 = vblocks[tiles_3a[ti].ia1];
        const size_t sc2_len = sc2.len, nc2_blk = sc2.blk.size();
        const size_t na1 = ba1.size(), a1o = ba1.offset() - v_off;
        const size_t Ana1 = A * na1;
        const size_t K = Ana1 * sc2_len;

        T_d.assign(K * V, 0.0);
        T_sw.assign(K * V, 0.0);
        L_d.assign(K * V, 0.0);
        L_sw.assign(K * V, 0.0);

        for (const auto& ba3 : vblocks) {
          const size_t na3 = ba3.size(), a3o = ba3.offset() - v_off;
          for (const auto& bx : ablocks) {
            const size_t ox = bx.offset() - a_off, nx = bx.size();
            const double* pa = nullptr;
            const double* pb = nullptr;
            size_t sz = 0;
            if (tv.get_ptrs_4d(bx, ba1, sc2.blk, ba3, pa, pb, sz) && pa) {
              for (size_t j3 = 0; j3 < na3; ++j3)
                for (size_t j2 = 0; j2 < sc2_len; ++j2)
                  for (size_t j1 = 0; j1 < na1; ++j1) {
                    const size_t soff = nx * (j1 + na1 * ((sc2.lo + j2) + nc2_blk * j3));
                    double* const dp = T_d.data() + ox + A * (j1 + na1 * j2) + K * (a3o + j3);
                    std::copy_n(pa + soff, nx, dp);
                  }
            }
            if (tv.get_ptrs_4d(bx, ba3, sc2.blk, ba1, pa, pb, sz) && pa) {
              for (size_t j1 = 0; j1 < na1; ++j1)
                for (size_t j2 = 0; j2 < sc2_len; ++j2)
                  for (size_t j3 = 0; j3 < na3; ++j3) {
                    const size_t soff = nx * (j3 + na3 * ((sc2.lo + j2) + nc2_blk * j1));
                    double* const dp = T_sw.data() + ox + A * (j1 + na1 * j2) + K * (a3o + j3);
                    std::copy_n(pa + soff, nx, dp);
                  }
            }
            if (lv.get_ptrs_4d(bx, ba1, sc2.blk, ba3, pa, pb, sz)) {
              for (size_t j3 = 0; j3 < na3; ++j3)
                for (size_t j2 = 0; j2 < sc2_len; ++j2)
                  for (size_t j1 = 0; j1 < na1; ++j1) {
                    const size_t soff = nx * (j1 + na1 * ((sc2.lo + j2) + nc2_blk * j3));
                    double* const dp = L_d.data() + ox + A * (j1 + na1 * j2) + K * (a3o + j3);
                    if (pa && pb) {
                      for (size_t jx = 0; jx < nx; ++jx) dp[jx] = pa[soff + jx] + alp * pb[soff + jx];
                    } else if (pa) {
                      std::copy_n(pa + soff, nx, dp);
                    } else {
                      for (size_t jx = 0; jx < nx; ++jx) dp[jx] = alp * pb[soff + jx];
                    }
                  }
            }
            if (lv.get_ptrs_4d(bx, ba3, sc2.blk, ba1, pa, pb, sz)) {
              for (size_t j1 = 0; j1 < na1; ++j1)
                for (size_t j2 = 0; j2 < sc2_len; ++j2)
                  for (size_t j3 = 0; j3 < na3; ++j3) {
                    const size_t soff = nx * (j3 + na3 * ((sc2.lo + j2) + nc2_blk * j1));
                    double* const dp = L_sw.data() + ox + A * (j1 + na1 * j2) + K * (a3o + j3);
                    if (pa && pb) {
                      for (size_t jx = 0; jx < nx; ++jx) dp[jx] = pa[soff + jx] + alp * pb[soff + jx];
                    } else if (pa) {
                      std::copy_n(pa + soff, nx, dp);
                    } else {
                      for (size_t jx = 0; jx < nx; ++jx) dp[jx] = alp * pb[soff + jx];
                    }
                  }
            }
          }
        }

        T_sp.resize(K * V);
        L_sp.resize(K * V);
        for (size_t q = 0; q < K * V; ++q) {
          T_sp[q] = 2.0 * T_d[q] - T_sw[q];
          L_sp[q] = 2.0 * L_d[q] - L_sw[q];
        }

        // 1) D_cv & D_vc
        const double* const i181_t = I181_base.data() + A * a1o;
        const double* const i240_t = I240_base.data() + A * a1o;
        for (size_t j2 = 0; j2 < sc2_len; ++j2) {
          impl::blas_dgemm("T", "N", 1, V, Ana1, 1.0, i181_t, Ana1,
                           L_sp.data() + j2 * Ana1, K, 1.0, l_Dcv.data() + (sc2.glob_off + j2), C);
          impl::blas_dgemm("T", "N", V, 1, Ana1, 1.0, T_sp.data() + j2 * Ana1, K,
                           i240_t, Ana1, 1.0, l_Dvc.data() + V * (sc2.glob_off + j2), V);
        }

        // 2) D_xv & D_vx from U_*
        UT_d_p.resize(K * A);
        UT_e_p.resize(K * A);
        UL_d_p.resize(K * A);
        UL_e_p.resize(K * A);
        for (size_t x2 = 0; x2 < A; ++x2)
          for (size_t j2 = 0; j2 < sc2_len; ++j2) {
            const size_t c2g = sc2.glob_off + j2;
            for (size_t j1 = 0; j1 < na1; ++j1) {
              const size_t uoff = A2 * (c2g + C * (a1o + j1));
              const size_t k0 = A * (j1 + na1 * j2) + K * x2;
              for (size_t x3 = 0; x3 < A; ++x3) {
                UT_d_p[k0 + x3] = U_T_dir[uoff + x3 + A * x2];
                UT_e_p[k0 + x3] = U_T_exc[uoff + x3 + A * x2];
                UL_d_p[k0 + x3] = U_L_dir[uoff + x2 + A * x3];
                UL_e_p[k0 + x3] = U_L_exc[uoff + x3 + A * x2];
              }
            }
          }
        impl::blas_dgemm("T", "N", A, V, K, 1.0, UT_d_p.data(), K, L_sw.data(), K, 1.0, l_Dxv.data(), A);
        impl::blas_dgemm("T", "N", A, V, K, 1.0, UT_e_p.data(), K, L_d.data(),  K, 1.0, l_Dxv.data(), A);
        impl::blas_dgemm("T", "N", V, A, K, 1.0, T_sw.data(), K, UL_d_p.data(), K, 1.0, l_Dvx.data(), V);
        impl::blas_dgemm("T", "N", V, A, K, 1.0, T_d.data(),  K, UL_e_p.data(), K, 1.0, l_Dvx.data(), V);

        // 3) I252 += L_sp_A * T_d_A^T
        impl::blas_dgemm("N", "T", A, A, na1 * sc2_len * V, 1.0, L_sp.data(), A, T_d.data(), A, 1.0, l_I252.data(), A);

        // 4) D_vv: Term 2 (Task244/246) + Term 1 swap-trick (Task239/241)
        TG.resize(K * V);
        impl::blas_dgemm("N", "N", A, na1 * sc2_len * V, A, 1.0, G65_mat.data(), A, T_d.data(), A, 0.0, TG.data(), A);
        impl::blas_dgemm("T", "N", V, V, K, 1.0, TG.data(), K, L_sp.data(), K, 1.0, l_Dvv.data(), V);
        // Reuse L_sp as L_sp_sw = 2*L_sw - L_d
        for (size_t q = 0; q < K * V; ++q) L_sp[q] = 2.0 * L_sw[q] - L_d[q];
        impl::blas_dgemm("N", "N", A, na1 * sc2_len * V, A, 1.0, G65_mat.data(), A, T_sw.data(), A, 0.0, TG.data(), A);
        impl::blas_dgemm("T", "N", V, V, K, 1.0, TG.data(), K, L_sp.data(), K, 1.0, l_Dvv.data(), V);
      }
    }
    if (nt3a > 1) {
      for (int t = 0; t < nt3a; ++t) {
        impl::add_inplace(D_cv, locs3a[t].D_cv);
        impl::add_inplace(D_vc, locs3a[t].D_vc);
        impl::add_inplace(D_xv, locs3a[t].D_xv);
        impl::add_inplace(D_vx, locs3a[t].D_vx);
        impl::add_inplace(I252, locs3a[t].I252);
        impl::add_inplace(D_vv, locs3a[t].D_vv);
      }
    }
    for (size_t x2 = 0; x2 < A; ++x2)
      for (size_t x1 = 0; x1 < A; ++x1) {
        double s = 0.0;
        for (size_t x0 = 0; x0 < A; ++x0)
          for (size_t x3 = 0; x3 < A; ++x3)
            s += G60(x3, x0, x2, x1) * I252[x3 + A * x0];
        D_xx[x1 + A * x2] += s;
      }
    // Free U_* immediately before Pass 3B / Pass 4!
    std::vector<double>().swap(U_T_dir);
    std::vector<double>().swap(U_T_exc);
    std::vector<double>().swap(U_L_dir);
    std::vector<double>().swap(U_L_exc);
    std::vector<double>().swap(I181_base);
    std::vector<double>().swap(I240_base);

    // --- Pass 3B: tile-parallel over unordered (ib1 <= ib3) ---
    std::vector<double> M_G60_T(A4, 0.0), M_G60_L(A4, 0.0);
    for (size_t x1 = 0; x1 < A; ++x1)
      for (size_t x0 = 0; x0 < A; ++x0)
        for (size_t x2 = 0; x2 < A; ++x2)
          for (size_t x3 = 0; x3 < A; ++x3) {
            M_G60_T[x3 + A * x2 + A2 * (x0 + A * x1)] = -2.0 * G60(x3, x0, x2, x1);
            M_G60_L[x3 + A * x2 + A2 * (x0 + A * x1)] = -2.0 * G60(x0, x3, x1, x2);
          }

    struct Tile3B { size_t ib1; size_t ib3; };
    std::vector<Tile3B> tiles_3b;
    tiles_3b.reserve(nvblk * (nvblk + 1) / 2);
    for (size_t ib1 = 0; ib1 < nvblk; ++ib1)
      for (size_t ib3 = ib1; ib3 < nvblk; ++ib3)
        tiles_3b.push_back(Tile3B{ib1, ib3});

    const size_t nt3b_tasks = tiles_3b.size();
    const int nt3b = (nth > 1 && nt3b_tasks >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), nt3b_tasks)) : 1;
    struct Loc3B {
      std::vector<double> D_cc, D_cx, D_xc;
    };
    std::vector<Loc3B> locs3b(nt3b > 1 ? static_cast<size_t>(nt3b) : 0);

#ifdef _OPENMP
    #pragma omp parallel num_threads(nt3b) proc_bind(close) if (nt3b > 1)
#endif
    {
      ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(nt3b > 1 ? 1 : nth);
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#else
      const int tid = 0;
#endif
      if (nt3b > 1) {
        locs3b[tid].D_cc.assign(C * C, 0.0);
        locs3b[tid].D_cx.assign(C * A, 0.0);
        locs3b[tid].D_xc.assign(A * C, 0.0);
      }
      std::vector<double>& l_Dcc = (nt3b > 1) ? locs3b[tid].D_cc : D_cc;
      std::vector<double>& l_Dcx = (nt3b > 1) ? locs3b[tid].D_cx : D_cx;
      std::vector<double>& l_Dxc = (nt3b > 1) ? locs3b[tid].D_xc : D_xc;

      std::vector<double> T_13, T_31, L_13, L_31, Lsp, TG, Tr, Lr, GTr, GLr, GTp, GLp;
      const double alp = lv.alpha;

#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t ti = 0; ti < nt3b_tasks; ++ti) {
        const size_t ib1 = tiles_3b[ti].ib1;
        const size_t ib3 = tiles_3b[ti].ib3;
        const Index& ba1 = vblocks[ib1];
        const Index& ba3 = vblocks[ib3];
        const size_t na1 = ba1.size(), na3 = ba3.size();
        const size_t n13 = na1 * na3;
        const size_t K = A * n13;

        T_13.assign(K * C, 0.0);
        T_31.assign(K * C, 0.0);
        L_13.assign(K * C, 0.0);
        L_31.assign(K * C, 0.0);

        for (const auto& bc : cblocks) {
          const size_t nc = bc.size(), co = bc.offset() - c_off;
          for (const auto& bx : ablocks) {
            const size_t ox = bx.offset() - a_off, nx = bx.size();
            const double* pa = nullptr;
            const double* pb = nullptr;
            size_t sz = 0;
            if (tv.get_ptrs_4d(bx, ba1, bc, ba3, pa, pb, sz) && pa) {
              for (size_t j3 = 0; j3 < na3; ++j3)
                for (size_t jc = 0; jc < nc; ++jc)
                  for (size_t j1 = 0; j1 < na1; ++j1) {
                    const size_t soff = nx * (j1 + na1 * (jc + nc * j3));
                    std::copy_n(pa + soff, nx, T_13.data() + ox + A * (j1 + na1 * j3) + K * (co + jc));
                  }
            }
            if (tv.get_ptrs_4d(bx, ba3, bc, ba1, pa, pb, sz) && pa) {
              for (size_t j1 = 0; j1 < na1; ++j1)
                for (size_t jc = 0; jc < nc; ++jc)
                  for (size_t j3 = 0; j3 < na3; ++j3) {
                    const size_t soff = nx * (j3 + na3 * (jc + nc * j1));
                    std::copy_n(pa + soff, nx, T_31.data() + ox + A * (j1 + na1 * j3) + K * (co + jc));
                  }
            }
            if (lv.get_ptrs_4d(bx, ba1, bc, ba3, pa, pb, sz)) {
              for (size_t j3 = 0; j3 < na3; ++j3)
                for (size_t jc = 0; jc < nc; ++jc)
                  for (size_t j1 = 0; j1 < na1; ++j1) {
                    const size_t soff = nx * (j1 + na1 * (jc + nc * j3));
                    double* const dp = L_13.data() + ox + A * (j1 + na1 * j3) + K * (co + jc);
                    if (pa && pb) {
                      for (size_t jx = 0; jx < nx; ++jx) dp[jx] = pa[soff + jx] + alp * pb[soff + jx];
                    } else if (pa) {
                      std::copy_n(pa + soff, nx, dp);
                    } else {
                      for (size_t jx = 0; jx < nx; ++jx) dp[jx] = alp * pb[soff + jx];
                    }
                  }
            }
            if (lv.get_ptrs_4d(bx, ba3, bc, ba1, pa, pb, sz)) {
              for (size_t j1 = 0; j1 < na1; ++j1)
                for (size_t jc = 0; jc < nc; ++jc)
                  for (size_t j3 = 0; j3 < na3; ++j3) {
                    const size_t soff = nx * (j3 + na3 * (jc + nc * j1));
                    double* const dp = L_31.data() + ox + A * (j1 + na1 * j3) + K * (co + jc);
                    if (pa && pb) {
                      for (size_t jx = 0; jx < nx; ++jx) dp[jx] = pa[soff + jx] + alp * pb[soff + jx];
                    } else if (pa) {
                      std::copy_n(pa + soff, nx, dp);
                    } else {
                      for (size_t jx = 0; jx < nx; ++jx) dp[jx] = alp * pb[soff + jx];
                    }
                  }
            }
          }
        }

        auto do_3b = [&](const std::vector<double>& Ta,
                         const std::vector<double>& La, const std::vector<double>& Lb,
                         const bool swapped) {
          Lsp.resize(K * C);
          for (size_t q = 0; q < K * C; ++q) Lsp[q] = 2.0 * La[q] - Lb[q];
          TG.resize(K * C);
          impl::blas_dgemm("N", "N", A, n13 * C, A, 1.0, G65_mat.data(), A, Ta.data(), A, 0.0, TG.data(), A);
          impl::blas_dgemm("T", "N", C, C, K, -1.0, Lsp.data(), K, TG.data(), K, 1.0, l_Dcc.data(), C);

          Tr.assign(A2 * n13, 0.0);
          Lr.assign(A2 * n13, 0.0);
          const Index& baa = swapped ? ba3 : ba1;
          const Index& bbb = swapped ? ba1 : ba3;
          const size_t naa = baa.size();
          for (const auto& bx1 : ablocks) {
            const size_t o1 = bx1.offset() - a_off, n1 = bx1.size();
            for (const auto& bx0 : ablocks) {
              const size_t o0 = bx0.offset() - a_off, n0 = bx0.size();
              const double* pa = nullptr;
              const double* pb = nullptr;
              size_t sz = 0;
              if (tv.get_ptrs_4d(bx0, baa, bx1, bbb, pa, pb, sz) && pa) {
                for (size_t j3 = 0; j3 < na3; ++j3)
                  for (size_t j1 = 0; j1 < na1; ++j1) {
                    const size_t jaa = swapped ? j3 : j1;
                    const size_t jbb = swapped ? j1 : j3;
                    const size_t col = j1 + na1 * j3;
                    for (size_t jx1 = 0; jx1 < n1; ++jx1) {
                      const size_t soff = n0 * (jaa + naa * (jx1 + n1 * jbb));
                      std::copy_n(pa + soff, n0, Tr.data() + o0 + A * (o1 + jx1) + A2 * col);
                    }
                  }
              }
              if (lv.get_ptrs_4d(bx0, baa, bx1, bbb, pa, pb, sz)) {
                for (size_t j3 = 0; j3 < na3; ++j3)
                  for (size_t j1 = 0; j1 < na1; ++j1) {
                    const size_t jaa = swapped ? j3 : j1;
                    const size_t jbb = swapped ? j1 : j3;
                    const size_t col = j1 + na1 * j3;
                    for (size_t jx1 = 0; jx1 < n1; ++jx1) {
                      const size_t soff = n0 * (jaa + naa * (jx1 + n1 * jbb));
                      double* const dp = Lr.data() + o0 + A * (o1 + jx1) + A2 * col;
                      if (pa && pb) {
                        for (size_t jx0 = 0; jx0 < n0; ++jx0) dp[jx0] = pa[soff + jx0] + alp * pb[soff + jx0];
                      } else if (pa) {
                        std::copy_n(pa + soff, n0, dp);
                      } else {
                        for (size_t jx0 = 0; jx0 < n0; ++jx0) dp[jx0] = alp * pb[soff + jx0];
                      }
                    }
                  }
              }
            }
          }
          GTr.resize(A2 * n13);
          GLr.resize(A2 * n13);
          impl::blas_dgemm("N", "N", A2, n13, A2, 1.0, M_G60_T.data(), A2, Tr.data(), A2, 0.0, GTr.data(), A2);
          impl::blas_dgemm("N", "N", A2, n13, A2, 1.0, M_G60_L.data(), A2, Lr.data(), A2, 0.0, GLr.data(), A2);
          GTp.resize(K * A);
          GLp.resize(K * A);
          for (size_t x2 = 0; x2 < A; ++x2)
            for (size_t col = 0; col < n13; ++col) {
              std::copy_n(GTr.data() + A * x2 + A2 * col, A, GTp.data() + A * col + K * x2);
              std::copy_n(GLr.data() + A * x2 + A2 * col, A, GLp.data() + A * col + K * x2);
            }
          impl::blas_dgemm("T", "N", C, A, K, 1.0, La.data(), K, GTp.data(), K, 1.0, l_Dcx.data(), C);
          impl::blas_dgemm("T", "N", A, C, K, 1.0, GLp.data(), K, Ta.data(), K, 1.0, l_Dxc.data(), A);
        };
        do_3b(T_13, L_13, L_31, false);
        if (ib1 < ib3) do_3b(T_31, L_31, L_13, true);
      }
    }
    if (nt3b > 1) {
      for (int t = 0; t < nt3b; ++t) {
        impl::add_inplace(D_cc, locs3b[t].D_cc);
        impl::add_inplace(D_cx, locs3b[t].D_cx);
        impl::add_inplace(D_xc, locs3b[t].D_xc);
      }
    }
  } else {
    std::vector<double>().swap(U_T_dir);
    std::vector<double>().swap(U_T_exc);
    std::vector<double>().swap(U_L_dir);
    std::vector<double>().swap(U_L_exc);
    std::vector<double>().swap(I181_base);
    std::vector<double>().swap(I240_base);
  }

  // =========================================================================
  // PASS 4: cvcx (arbi) — Pass 4A (unordered sc1 <= sc3) + Pass 4B (sc1, ba2)
  // =========================================================================
  if (C > 0 && V > 0) {
    // --- Pass 4A: tile-parallel over unordered (sc1 <= sc3) ---
    const size_t sc_4a = std::max<size_t>(2, std::min<size_t>(10, (C + 7) / 8));
    const std::vector<impl::SubIndex> c_sub_4a = impl::split_index_range(closed, sc_4a);
    const size_t nc4a = c_sub_4a.size();
    struct Tile4A { size_t ib1; size_t ib3; };
    std::vector<Tile4A> tiles_4a;
    tiles_4a.reserve(nc4a * (nc4a + 1) / 2);
    for (size_t ib1 = 0; ib1 < nc4a; ++ib1)
      for (size_t ib3 = ib1; ib3 < nc4a; ++ib3)
        tiles_4a.push_back(Tile4A{ib1, ib3});

    std::vector<double> I43(A2, 0.0);
    const size_t nt4a_tasks = tiles_4a.size();
    const int nt4a = (nth > 1 && nt4a_tasks >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), nt4a_tasks)) : 1;
    struct Loc4A {
      std::vector<double> D_xv, D_vx, D_cv, D_vc, I43, D_vv;
    };
    std::vector<Loc4A> locs4a(nt4a > 1 ? static_cast<size_t>(nt4a) : 0);

#ifdef _OPENMP
    #pragma omp parallel num_threads(nt4a) proc_bind(close) if (nt4a > 1)
#endif
    {
      ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(nt4a > 1 ? 1 : nth);
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#else
      const int tid = 0;
#endif
      if (nt4a > 1) {
        locs4a[tid].D_xv.assign(A * V, 0.0);
        locs4a[tid].D_vx.assign(V * A, 0.0);
        locs4a[tid].D_cv.assign(C * V, 0.0);
        locs4a[tid].D_vc.assign(V * C, 0.0);
        locs4a[tid].I43.assign(A2, 0.0);
        locs4a[tid].D_vv.assign(V * V, 0.0);
      }
      std::vector<double>& l_Dxv = (nt4a > 1) ? locs4a[tid].D_xv : D_xv;
      std::vector<double>& l_Dvx = (nt4a > 1) ? locs4a[tid].D_vx : D_vx;
      std::vector<double>& l_Dcv = (nt4a > 1) ? locs4a[tid].D_cv : D_cv;
      std::vector<double>& l_Dvc = (nt4a > 1) ? locs4a[tid].D_vc : D_vc;
      std::vector<double>& l_I43 = (nt4a > 1) ? locs4a[tid].I43 : I43;
      std::vector<double>& l_Dvv = (nt4a > 1) ? locs4a[tid].D_vv : D_vv;

      std::vector<double> T_13, T_31, L_13, L_31, T_13t, T_31t, L_13t, L_31t;
      std::vector<double> Lsp_ab, Lsp_ba, Tsp_ba, WT_p, WL_p, TG;
      const double alp = lv.alpha;

#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t ti = 0; ti < nt4a_tasks; ++ti) {
        const size_t ib1 = tiles_4a[ti].ib1;
        const size_t ib3 = tiles_4a[ti].ib3;
        const impl::SubIndex& sc1 = c_sub_4a[ib1];
        const impl::SubIndex& sc3 = c_sub_4a[ib3];
        const size_t s1 = sc1.len, nc1_blk = sc1.blk.size();
        const size_t s3 = sc3.len, nc3_blk = sc3.blk.size();
        const size_t K = A * s1 * s3;

        T_13.assign(K * V, 0.0);
        T_31.assign(K * V, 0.0);
        L_13.assign(K * V, 0.0);
        L_31.assign(K * V, 0.0);

        for (const auto& ba : vblocks) {
          const size_t na = ba.size(), ao = ba.offset() - v_off;
          for (const auto& bx : ablocks) {
            const size_t ox = bx.offset() - a_off, nx = bx.size();
            const double* pa = nullptr;
            const double* pb = nullptr;
            size_t sz = 0;
            if (tv.get_ptrs_4d(sc1.blk, ba, sc3.blk, bx, pa, pb, sz) && pa) {
              for (size_t jx = 0; jx < nx; ++jx)
                for (size_t j3 = 0; j3 < s3; ++j3)
                  for (size_t ja = 0; ja < na; ++ja) {
                    const size_t soff = sc1.lo + nc1_blk * (ja + na * ((sc3.lo + j3) + nc3_blk * jx));
                    const size_t base = (ox + jx) + A * s1 * j3 + K * (ao + ja);
                    for (size_t j1 = 0; j1 < s1; ++j1)
                      T_13[base + A * j1] = pa[soff + j1];
                  }
            }
            if (tv.get_ptrs_4d(sc3.blk, ba, sc1.blk, bx, pa, pb, sz) && pa) {
              for (size_t jx = 0; jx < nx; ++jx)
                for (size_t j1 = 0; j1 < s1; ++j1)
                  for (size_t ja = 0; ja < na; ++ja) {
                    const size_t soff = sc3.lo + nc3_blk * (ja + na * ((sc1.lo + j1) + nc1_blk * jx));
                    const size_t base = (ox + jx) + A * j1 + K * (ao + ja);
                    for (size_t j3 = 0; j3 < s3; ++j3)
                      T_31[base + A * s1 * j3] = pa[soff + j3];
                  }
            }
            if (lv.get_ptrs_4d(sc1.blk, ba, sc3.blk, bx, pa, pb, sz)) {
              for (size_t jx = 0; jx < nx; ++jx)
                for (size_t j3 = 0; j3 < s3; ++j3)
                  for (size_t ja = 0; ja < na; ++ja) {
                    const size_t soff = sc1.lo + nc1_blk * (ja + na * ((sc3.lo + j3) + nc3_blk * jx));
                    const size_t base = (ox + jx) + A * s1 * j3 + K * (ao + ja);
                    if (pa && pb) {
                      for (size_t j1 = 0; j1 < s1; ++j1) L_13[base + A * j1] = pa[soff + j1] + alp * pb[soff + j1];
                    } else if (pa) {
                      for (size_t j1 = 0; j1 < s1; ++j1) L_13[base + A * j1] = pa[soff + j1];
                    } else {
                      for (size_t j1 = 0; j1 < s1; ++j1) L_13[base + A * j1] = alp * pb[soff + j1];
                    }
                  }
            }
            if (lv.get_ptrs_4d(sc3.blk, ba, sc1.blk, bx, pa, pb, sz)) {
              for (size_t jx = 0; jx < nx; ++jx)
                for (size_t j1 = 0; j1 < s1; ++j1)
                  for (size_t ja = 0; ja < na; ++ja) {
                    const size_t soff = sc3.lo + nc3_blk * (ja + na * ((sc1.lo + j1) + nc1_blk * jx));
                    const size_t base = (ox + jx) + A * j1 + K * (ao + ja);
                    if (pa && pb) {
                      for (size_t j3 = 0; j3 < s3; ++j3) L_31[base + A * s1 * j3] = pa[soff + j3] + alp * pb[soff + j3];
                    } else if (pa) {
                      for (size_t j3 = 0; j3 < s3; ++j3) L_31[base + A * s1 * j3] = pa[soff + j3];
                    } else {
                      for (size_t j3 = 0; j3 < s3; ++j3) L_31[base + A * s1 * j3] = alp * pb[soff + j3];
                    }
                  }
            }
          }
        }

        auto do_4a = [&](const std::vector<double>& Tab, const std::vector<double>& Tba,
                         const std::vector<double>& Lab, const std::vector<double>& Lba,
                         const size_t sa_lo, const size_t sa, const size_t sb_lo, const size_t sb) {
          Lsp_ab.resize(K * V);
          Lsp_ba.resize(K * V);
          Tsp_ba.resize(K * V);
          for (size_t q = 0; q < K * V; ++q) {
            Lsp_ab[q] = 2.0 * Lab[q] - Lba[q];
            Lsp_ba[q] = 2.0 * Lba[q] - Lab[q];
            Tsp_ba[q] = 2.0 * Tba[q] - Tab[q];
          }
          WT_p.resize(K * A);
          WL_p.resize(K * A);
          for (size_t x2 = 0; x2 < A; ++x2)
            for (size_t jb = 0; jb < sb; ++jb) {
              const size_t cb = sb_lo + jb;
              for (size_t ja = 0; ja < sa; ++ja) {
                const size_t ca = sa_lo + ja;
                const size_t woff = A2 * (ca + C * cb);
                const size_t k0 = A * (ja + sa * jb) + K * x2;
                for (size_t x3 = 0; x3 < A; ++x3) {
                  WT_p[k0 + x3] = W_T_cxcx[woff + x2 + A * x3];
                  WL_p[k0 + x3] = W_L_cxcx[woff + x3 + A * x2];
                }
              }
            }
          impl::blas_dgemm("T", "N", A, V, K, 1.0, WT_p.data(), K, Lab.data(), K, 1.0, l_Dxv.data(), A);
          impl::blas_dgemm("T", "N", V, A, K, 1.0, Tab.data(), K, WL_p.data(), K, 1.0, l_Dvx.data(), V);
          const size_t Asa = A * sa;
          const double* const i22_t = I22_base.data() + A * sa_lo;
          const double* const i37_t = I37_base.data() + A * sa_lo;
          for (size_t jb = 0; jb < sb; ++jb) {
            impl::blas_dgemm("T", "N", 1, V, Asa, 1.0, i22_t, Asa,
                             Lsp_ba.data() + jb * Asa, K, 1.0, l_Dcv.data() + (sb_lo + jb), C);
            impl::blas_dgemm("T", "N", V, 1, Asa, 1.0, Tsp_ba.data() + jb * Asa, K,
                             i37_t, Asa, 1.0, l_Dvc.data() + V * (sb_lo + jb), V);
          }
          impl::blas_dgemm("N", "T", A, A, sa * sb * V, 1.0, Lsp_ab.data(), A, Tab.data(), A, 1.0, l_I43.data(), A);
          TG.resize(K * V);
          impl::blas_dgemm("N", "N", A, sa * sb * V, A, 1.0, G16_Tmat.data(), A, Tab.data(), A, 0.0, TG.data(), A);
          impl::blas_dgemm("T", "N", V, V, K, 1.0, TG.data(), K, Lsp_ab.data(), K, 1.0, l_Dvv.data(), V);
        };

        do_4a(T_13, T_31, L_13, L_31, sc1.glob_off, s1, sc3.glob_off, s3);
        if (ib1 < ib3) {
          auto tr_13 = [&](const std::vector<double>& src, std::vector<double>& dst) {
            dst.resize(K * V);
            for (size_t a = 0; a < V; ++a)
              for (size_t j1 = 0; j1 < s1; ++j1)
                for (size_t j3 = 0; j3 < s3; ++j3)
                  std::copy_n(src.data() + A * (j1 + s1 * j3) + K * a, A,
                              dst.data() + A * (j3 + s3 * j1) + K * a);
          };
          tr_13(T_31, T_31t);
          tr_13(T_13, T_13t);
          tr_13(L_31, L_31t);
          tr_13(L_13, L_13t);
          do_4a(T_31t, T_13t, L_31t, L_13t, sc3.glob_off, s3, sc1.glob_off, s1);
        }
      }
    }
    if (nt4a > 1) {
      for (int t = 0; t < nt4a; ++t) {
        impl::add_inplace(D_xv, locs4a[t].D_xv);
        impl::add_inplace(D_vx, locs4a[t].D_vx);
        impl::add_inplace(D_cv, locs4a[t].D_cv);
        impl::add_inplace(D_vc, locs4a[t].D_vc);
        impl::add_inplace(I43, locs4a[t].I43);
        impl::add_inplace(D_vv, locs4a[t].D_vv);
      }
    }
    for (size_t x2 = 0; x2 < A; ++x2)
      for (size_t x1 = 0; x1 < A; ++x1) {
        double s = 0.0;
        for (size_t x0 = 0; x0 < A; ++x0)
          for (size_t x3 = 0; x3 < A; ++x3)
            s += G14(x0, x3, x2, x1) * I43[x3 + A * x0];
        D_xx[x1 + A * x2] += s;
      }
    std::vector<double>().swap(W_T_cxcx);
    std::vector<double>().swap(W_L_cxcx);
    std::vector<double>().swap(I22_base);
    std::vector<double>().swap(I37_base);

    // Build V_T_dir, V_T_exc, V_L_dir, V_L_exc on-the-fly right before Pass 4B
    std::vector<double> V_T_dir(A2 * C * V, 0.0);
    std::vector<double> V_T_exc(A2 * C * V, 0.0);
    std::vector<double> V_L_dir(A2 * C * V, 0.0);
    std::vector<double> V_L_exc(A2 * C * V, 0.0);
    {
      std::vector<double> M_G29(A4, 0.0), M_G7v(A4, 0.0), M_VL_d1(A4, 0.0), M_VL_d2(A4, 0.0), M_VL_e(A4, 0.0);
      for (size_t x1 = 0; x1 < A; ++x1)
        for (size_t x0 = 0; x0 < A; ++x0) {
          const size_t c01 = x0 + A * x1;
          for (size_t x2 = 0; x2 < A; ++x2)
            for (size_t x3 = 0; x3 < A; ++x3) {
              const size_t r32 = x3 + A * x2;
              M_G29[r32 + A2 * c01] = G29(x1, x3, x2, x0);
              M_G7v[r32 + A2 * c01] = G7(x2, x3, x1, x0);
              M_VL_d1[r32 + A2 * c01] = G22(x0, x3, x2, x1);
              M_VL_d2[r32 + A2 * c01] = G12(x0, x1, x2, x3);
              M_VL_e[r32 + A2 * c01] = G12(x0, x1, x3, x2);
            }
        }
      const size_t scv_max = (ncblk * nvblk < static_cast<size_t>(nth)) ? static_cast<size_t>(4) : max_nc;
      const std::vector<impl::SubIndex> c_sub_v = impl::split_index_range(closed, scv_max);
      struct TileV { size_t ic; size_t ia; };
      std::vector<TileV> tiles_v;
      tiles_v.reserve(c_sub_v.size() * nvblk);
      for (size_t ia = 0; ia < nvblk; ++ia)
        for (size_t ic = 0; ic < c_sub_v.size(); ++ic)
          tiles_v.push_back(TileV{ic, ia});
      const size_t ntv_tasks = tiles_v.size();
      const int ntv = (nth > 1 && ntv_tasks >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), ntv_tasks)) : 1;
#ifdef _OPENMP
      #pragma omp parallel num_threads(ntv) proc_bind(close) if (ntv > 1)
#endif
      {
        ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(ntv > 1 ? 1 : nth);
        std::vector<double> T_airs, T_arbs, L_airs, L_arbs, T_comb, L_comb, vtd, vte, vld, vle;
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (size_t ti = 0; ti < ntv_tasks; ++ti) {
          const impl::SubIndex& sc = c_sub_v[tiles_v[ti].ic];
          const Index& ba = vblocks[tiles_v[ti].ia];
          const size_t nc = sc.len, na = ba.size(), nca = nc * na, ao = ba.offset() - v_off;
          gather_cvxx_xvcx_tile(sc, ba, T_airs, T_arbs, L_airs, L_arbs);
          T_comb.resize(A2 * nca);
          L_comb.resize(A2 * nca);
          for (size_t q = 0; q < A2 * nca; ++q) {
            T_comb[q] = 2.0 * T_arbs[q] - T_airs[q];
            L_comb[q] = 2.0 * L_arbs[q] - L_airs[q];
          }
          vtd.assign(A2 * nca, 0.0);
          vte.assign(A2 * nca, 0.0);
          vld.assign(A2 * nca, 0.0);
          vle.assign(A2 * nca, 0.0);
          impl::blas_dgemm("N", "N", A2, nca, A2,  1.0, M_G29.data(),   A2, T_airs.data(), A2, 0.0, vtd.data(), A2);
          impl::blas_dgemm("N", "N", A2, nca, A2, -1.0, M_G7v.data(),   A2, T_arbs.data(), A2, 1.0, vtd.data(), A2);
          impl::blas_dgemm("N", "N", A2, nca, A2,  1.0, M_G7v.data(),   A2, T_comb.data(), A2, 0.0, vte.data(), A2);
          impl::blas_dgemm("N", "N", A2, nca, A2,  1.0, M_VL_d1.data(), A2, L_airs.data(), A2, 0.0, vld.data(), A2);
          impl::blas_dgemm("N", "N", A2, nca, A2, -1.0, M_VL_d2.data(), A2, L_arbs.data(), A2, 1.0, vld.data(), A2);
          impl::blas_dgemm("N", "N", A2, nca, A2,  1.0, M_VL_e.data(),  A2, L_comb.data(), A2, 0.0, vle.data(), A2);
          for (size_t ja = 0; ja < na; ++ja) {
            const size_t ag = ao + ja;
            for (size_t jc = 0; jc < nc; ++jc) {
              const size_t cg = sc.glob_off + jc;
              const size_t src = A2 * (jc + nc * ja);
              const size_t dst = A2 * (cg + C * ag);
              std::copy_n(vtd.data() + src, A2, V_T_dir.data() + dst);
              std::copy_n(vte.data() + src, A2, V_T_exc.data() + dst);
              std::copy_n(vld.data() + src, A2, V_L_dir.data() + dst);
              std::copy_n(vle.data() + src, A2, V_L_exc.data() + dst);
            }
          }
        }
      }
    }

    // --- Pass 4B: tile-parallel over (sc1, ba2) ---
    const size_t sc1_4b_max = std::max<size_t>(1, std::min<size_t>(4, 262144ull / std::max<size_t>(1, A * max_na * C)));
    const std::vector<impl::SubIndex> c1_4b_subs = impl::split_index_range(closed, sc1_4b_max);
    struct Tile4B { size_t ic1; size_t ia2; };
    std::vector<Tile4B> tiles_4b;
    tiles_4b.reserve(c1_4b_subs.size() * nvblk);
    for (size_t ic1 = 0; ic1 < c1_4b_subs.size(); ++ic1)
      for (size_t ia2 = 0; ia2 < nvblk; ++ia2)
        tiles_4b.push_back(Tile4B{ic1, ia2});

    const size_t nt4b_tasks = tiles_4b.size();
    const int nt4b = (nth > 1 && nt4b_tasks >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), nt4b_tasks)) : 1;
    struct Loc4B {
      std::vector<double> D_cc, D_xc, D_cx;
    };
    std::vector<Loc4B> locs4b(nt4b > 1 ? static_cast<size_t>(nt4b) : 0);

#ifdef _OPENMP
    #pragma omp parallel num_threads(nt4b) proc_bind(close) if (nt4b > 1)
#endif
    {
      ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(nt4b > 1 ? 1 : nth);
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#else
      const int tid = 0;
#endif
      if (nt4b > 1) {
        locs4b[tid].D_cc.assign(C * C, 0.0);
        locs4b[tid].D_xc.assign(A * C, 0.0);
        locs4b[tid].D_cx.assign(C * A, 0.0);
      }
      std::vector<double>& l_Dcc = (nt4b > 1) ? locs4b[tid].D_cc : D_cc;
      std::vector<double>& l_Dxc = (nt4b > 1) ? locs4b[tid].D_xc : D_xc;
      std::vector<double>& l_Dcx = (nt4b > 1) ? locs4b[tid].D_cx : D_cx;

      std::vector<double> T_d, T_sw, L_d, L_sw, TG, L_mix, VL_d_p, VL_e_p, VT_d_p, VT_e_p;
      const double alp = lv.alpha;

#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t ti = 0; ti < nt4b_tasks; ++ti) {
        const impl::SubIndex& sc1 = c1_4b_subs[tiles_4b[ti].ic1];
        const Index& ba2 = vblocks[tiles_4b[ti].ia2];
        const size_t s1 = sc1.len, nc1_blk = sc1.blk.size();
        const size_t na2 = ba2.size(), a2o = ba2.offset() - v_off;
        const size_t K = A * s1 * na2;

        T_d.assign(K * C, 0.0);
        T_sw.assign(K * C, 0.0);
        L_d.assign(K * C, 0.0);
        L_sw.assign(K * C, 0.0);

        for (const auto& bc3 : cblocks) {
          const size_t nc3 = bc3.size(), c3o = bc3.offset() - c_off;
          for (const auto& bx : ablocks) {
            const size_t ox = bx.offset() - a_off, nx = bx.size();
            const double* pa = nullptr;
            const double* pb = nullptr;
            size_t sz = 0;
            if (tv.get_ptrs_4d(sc1.blk, ba2, bc3, bx, pa, pb, sz) && pa) {
              for (size_t jx = 0; jx < nx; ++jx)
                for (size_t j3 = 0; j3 < nc3; ++j3)
                  for (size_t j2 = 0; j2 < na2; ++j2) {
                    const size_t soff = sc1.lo + nc1_blk * (j2 + na2 * (j3 + nc3 * jx));
                    const size_t base = (ox + jx) + A * s1 * j2 + K * (c3o + j3);
                    for (size_t j1 = 0; j1 < s1; ++j1) T_d[base + A * j1] = pa[soff + j1];
                  }
            }
            if (tv.get_ptrs_4d(bc3, ba2, sc1.blk, bx, pa, pb, sz) && pa) {
              for (size_t jx = 0; jx < nx; ++jx)
                for (size_t j1 = 0; j1 < s1; ++j1)
                  for (size_t j2 = 0; j2 < na2; ++j2) {
                    const size_t soff = nc3 * (j2 + na2 * ((sc1.lo + j1) + nc1_blk * jx));
                    const size_t row = (ox + jx) + A * (j1 + s1 * j2);
                    for (size_t j3 = 0; j3 < nc3; ++j3) T_sw[row + K * (c3o + j3)] = pa[soff + j3];
                  }
            }
            if (lv.get_ptrs_4d(sc1.blk, ba2, bc3, bx, pa, pb, sz)) {
              for (size_t jx = 0; jx < nx; ++jx)
                for (size_t j3 = 0; j3 < nc3; ++j3)
                  for (size_t j2 = 0; j2 < na2; ++j2) {
                    const size_t soff = sc1.lo + nc1_blk * (j2 + na2 * (j3 + nc3 * jx));
                    const size_t base = (ox + jx) + A * s1 * j2 + K * (c3o + j3);
                    if (pa && pb) {
                      for (size_t j1 = 0; j1 < s1; ++j1) L_d[base + A * j1] = pa[soff + j1] + alp * pb[soff + j1];
                    } else if (pa) {
                      for (size_t j1 = 0; j1 < s1; ++j1) L_d[base + A * j1] = pa[soff + j1];
                    } else {
                      for (size_t j1 = 0; j1 < s1; ++j1) L_d[base + A * j1] = alp * pb[soff + j1];
                    }
                  }
            }
            if (lv.get_ptrs_4d(bc3, ba2, sc1.blk, bx, pa, pb, sz)) {
              for (size_t jx = 0; jx < nx; ++jx)
                for (size_t j1 = 0; j1 < s1; ++j1)
                  for (size_t j2 = 0; j2 < na2; ++j2) {
                    const size_t soff = nc3 * (j2 + na2 * ((sc1.lo + j1) + nc1_blk * jx));
                    const size_t row = (ox + jx) + A * (j1 + s1 * j2);
                    if (pa && pb) {
                      for (size_t j3 = 0; j3 < nc3; ++j3) L_sw[row + K * (c3o + j3)] = pa[soff + j3] + alp * pb[soff + j3];
                    } else if (pa) {
                      for (size_t j3 = 0; j3 < nc3; ++j3) L_sw[row + K * (c3o + j3)] = pa[soff + j3];
                    } else {
                      for (size_t j3 = 0; j3 < nc3; ++j3) L_sw[row + K * (c3o + j3)] = alp * pb[soff + j3];
                    }
                  }
            }
          }
        }

        // D_cc: Term 2 (L_sw - 2*L_d)^T * TG + Term 1 swap-trick (L_d - 2*L_sw)^T * TG_sw
        TG.resize(K * C);
        L_mix.resize(K * C);
        for (size_t q = 0; q < K * C; ++q) L_mix[q] = L_sw[q] - 2.0 * L_d[q];
        impl::blas_dgemm("N", "N", A, s1 * na2 * C, A, 1.0, G16_Tmat.data(), A, T_d.data(), A, 0.0, TG.data(), A);
        impl::blas_dgemm("T", "N", C, C, K, 1.0, L_mix.data(), K, TG.data(), K, 1.0, l_Dcc.data(), C);
        for (size_t q = 0; q < K * C; ++q) L_mix[q] = L_d[q] - 2.0 * L_sw[q];
        impl::blas_dgemm("N", "N", A, s1 * na2 * C, A, 1.0, G16_Tmat.data(), A, T_sw.data(), A, 0.0, TG.data(), A);
        impl::blas_dgemm("T", "N", C, C, K, 1.0, L_mix.data(), K, TG.data(), K, 1.0, l_Dcc.data(), C);

        // D_xc & D_cx from V_*
        VL_d_p.resize(K * A);
        VL_e_p.resize(K * A);
        VT_d_p.resize(K * A);
        VT_e_p.resize(K * A);
        for (size_t x2 = 0; x2 < A; ++x2)
          for (size_t j2 = 0; j2 < na2; ++j2) {
            const size_t a2g = a2o + j2;
            for (size_t j1 = 0; j1 < s1; ++j1) {
              const size_t voff = A2 * ((sc1.glob_off + j1) + C * a2g);
              const size_t k0 = A * (j1 + s1 * j2) + K * x2;
              for (size_t x3 = 0; x3 < A; ++x3) {
                VL_d_p[k0 + x3] = V_L_dir[voff + x2 + A * x3];
                VL_e_p[k0 + x3] = V_L_exc[voff + x3 + A * x2];
                VT_d_p[k0 + x3] = V_T_dir[voff + x3 + A * x2];
                VT_e_p[k0 + x3] = V_T_exc[voff + x3 + A * x2];
              }
            }
          }
        impl::blas_dgemm("T", "N", A, C, K, 1.0, VL_d_p.data(), K, T_sw.data(), K, 1.0, l_Dxc.data(), A);
        impl::blas_dgemm("T", "N", A, C, K, 1.0, VL_e_p.data(), K, T_d.data(),  K, 1.0, l_Dxc.data(), A);
        impl::blas_dgemm("T", "N", C, A, K, 1.0, L_sw.data(), K, VT_d_p.data(), K, 1.0, l_Dcx.data(), C);
        impl::blas_dgemm("T", "N", C, A, K, 1.0, L_d.data(),  K, VT_e_p.data(), K, 1.0, l_Dcx.data(), C);
      }
    }
    if (nt4b > 1) {
      for (int t = 0; t < nt4b; ++t) {
        impl::add_inplace(D_cc, locs4b[t].D_cc);
        impl::add_inplace(D_xc, locs4b[t].D_xc);
        impl::add_inplace(D_cx, locs4b[t].D_cx);
      }
    }
  } else {
    std::vector<double>().swap(W_T_cxcx);
    std::vector<double>().swap(W_L_cxcx);
    std::vector<double>().swap(I22_base);
    std::vector<double>().swap(I37_base);
  }

  // =========================================================================
  // PASS 5: xvxv (risj) — single streaming pass!
  // =========================================================================
  if (V > 0) {
    std::vector<double> M_G60_4(A4, 0.0);
    for (size_t x1 = 0; x1 < A; ++x1)
      for (size_t x0 = 0; x0 < A; ++x0)
        for (size_t x2 = 0; x2 < A; ++x2)
          for (size_t x3 = 0; x3 < A; ++x3)
            M_G60_4[x3 + A * x2 + A2 * (x0 + A * x1)] = 4.0 * G60(x3, x0, x2, x1);

    const size_t sa1_mem = std::max<size_t>(1, std::min<size_t>(10, 524288ull / std::max<size_t>(1, A2 * V)));
    const size_t sa1_par = std::max<size_t>(4, (V + static_cast<size_t>(nth) - 1) / static_cast<size_t>(nth));
    const size_t sa1_max = std::min<size_t>(sa1_mem, sa1_par);
    const std::vector<impl::SubIndex> v_sub_5 = impl::split_index_range(virt, sa1_max);
    const size_t nt5_tasks = v_sub_5.size();
    const int nt5 = (nth > 1 && nt5_tasks >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), nt5_tasks)) : 1;

    std::vector<double> I285_raw(A4, 0.0);
    struct Loc5 {
      std::vector<double> D_xv, D_vx, I285_raw, D_vv;
    };
    std::vector<Loc5> locs5(nt5 > 1 ? static_cast<size_t>(nt5) : 0);

#ifdef _OPENMP
    #pragma omp parallel num_threads(nt5) proc_bind(close) if (nt5 > 1)
#endif
    {
      ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(nt5 > 1 ? 1 : nth);
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#else
      const int tid = 0;
#endif
      if (nt5 > 1) {
        locs5[tid].D_xv.assign(A * V, 0.0);
        locs5[tid].D_vx.assign(V * A, 0.0);
        locs5[tid].I285_raw.assign(A4, 0.0);
        locs5[tid].D_vv.assign(V * V, 0.0);
      }
      std::vector<double>& l_Dxv = (nt5 > 1) ? locs5[tid].D_xv : D_xv;
      std::vector<double>& l_Dvx = (nt5 > 1) ? locs5[tid].D_vx : D_vx;
      std::vector<double>& l_I285 = (nt5 > 1) ? locs5[tid].I285_raw : I285_raw;
      std::vector<double>& l_Dvv = (nt5 > 1) ? locs5[tid].D_vv : D_vv;

      std::vector<double> T_r, L_r, G62T_p, G62L_p, GT;
      const double alp = lv.alpha;

#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t ti = 0; ti < nt5_tasks; ++ti) {
        const impl::SubIndex& sa1 = v_sub_5[ti];
        const size_t s1 = sa1.len, na1_blk = sa1.blk.size();
        const size_t K = A2 * s1;
        T_r.assign(K * V, 0.0);
        L_r.assign(K * V, 0.0);

        for (const auto& ba2 : vblocks) {
          const size_t na2 = ba2.size(), a2o = ba2.offset() - v_off;
          for (const auto& bx1 : ablocks) {
            const size_t o1 = bx1.offset() - a_off, n1 = bx1.size();
            for (const auto& bx0 : ablocks) {
              const size_t o0 = bx0.offset() - a_off, n0 = bx0.size();
              const double* pa = nullptr;
              const double* pb = nullptr;
              size_t sz = 0;
              if (tv.get_ptrs_4d(bx0, sa1.blk, bx1, ba2, pa, pb, sz) && pa) {
                for (size_t j2 = 0; j2 < na2; ++j2)
                  for (size_t jx1 = 0; jx1 < n1; ++jx1)
                    for (size_t j1 = 0; j1 < s1; ++j1) {
                      const size_t soff = n0 * ((sa1.lo + j1) + na1_blk * (jx1 + n1 * j2));
                      std::copy_n(pa + soff, n0, T_r.data() + o0 + A * ((o1 + jx1) + A * j1) + K * (a2o + j2));
                    }
              }
              if (lv.get_ptrs_4d(bx0, sa1.blk, bx1, ba2, pa, pb, sz)) {
                for (size_t j2 = 0; j2 < na2; ++j2)
                  for (size_t jx1 = 0; jx1 < n1; ++jx1)
                    for (size_t j1 = 0; j1 < s1; ++j1) {
                      const size_t soff = n0 * ((sa1.lo + j1) + na1_blk * (jx1 + n1 * j2));
                      double* const dp = L_r.data() + o0 + A * ((o1 + jx1) + A * j1) + K * (a2o + j2);
                      if (pa && pb) {
                        for (size_t jx0 = 0; jx0 < n0; ++jx0) dp[jx0] = pa[soff + jx0] + alp * pb[soff + jx0];
                      } else if (pa) {
                        std::copy_n(pa + soff, n0, dp);
                      } else {
                        for (size_t jx0 = 0; jx0 < n0; ++jx0) dp[jx0] = alp * pb[soff + jx0];
                      }
                    }
              }
            }
          }
        }

        G62T_p.resize(K * A);
        G62L_p.resize(K * A);
        for (size_t x3 = 0; x3 < A; ++x3)
          for (size_t j1 = 0; j1 < s1; ++j1) {
            const size_t a1g = sa1.glob_off + j1;
            const double* const g62t_a = G62_Trist.data() + A3 * a1g;
            const double* const g62l_a = G62_Lrist.data() + A3 * a1g;
            double* const dt = G62T_p.data() + A2 * j1 + K * x3;
            double* const dl = G62L_p.data() + A2 * j1 + K * x3;
            for (size_t x4 = 0; x4 < A; ++x4)
              for (size_t x5 = 0; x5 < A; ++x5) {
                dt[x5 + A * x4] = 2.0 * g62t_a[x5 + A * (x4 + A * x3)];
                dl[x5 + A * x4] = 2.0 * g62l_a[x5 + A * (x3 + A * x4)];
              }
          }
        impl::blas_dgemm("T", "N", A, V, K, 1.0, G62T_p.data(), K, L_r.data(), K, 1.0, l_Dxv.data(), A);
        impl::blas_dgemm("T", "N", V, A, K, 1.0, T_r.data(), K, G62L_p.data(), K, 1.0, l_Dvx.data(), V);
        impl::blas_dgemm("N", "T", A2, A2, s1 * V, 2.0, L_r.data(), A2, T_r.data(), A2, 1.0, l_I285.data(), A2);
        GT.resize(K * V);
        impl::blas_dgemm("N", "N", A2, s1 * V, A2, 1.0, M_G60_4.data(), A2, T_r.data(), A2, 0.0, GT.data(), A2);
        impl::blas_dgemm("T", "N", V, V, K, 1.0, GT.data(), K, L_r.data(), K, 1.0, l_Dvv.data(), V);
      }
    }
    if (nt5 > 1) {
      for (int t = 0; t < nt5; ++t) {
        impl::add_inplace(D_xv, locs5[t].D_xv);
        impl::add_inplace(D_vx, locs5[t].D_vx);
        impl::add_inplace(I285_raw, locs5[t].I285_raw);
        impl::add_inplace(D_vv, locs5[t].D_vv);
      }
    }
    for (size_t x1 = 0; x1 < A; ++x1)
      for (size_t x0 = 0; x0 < A; ++x0)
        for (size_t x4 = 0; x4 < A; ++x4)
          for (size_t x5 = 0; x5 < A; ++x5)
            V_r3[x5 + A * (x0 + A * (x4 + A * x1))] += I285_raw[x5 + A * x4 + A2 * (x0 + A * x1)];
  }
  std::vector<double>().swap(G62_Trist);
  std::vector<double>().swap(G62_Lrist);

  // Final combined R3 contraction for G0 + G31 + G92 -> D_xx
  {
    std::vector<double> r3_out(A2, 0.0);
    {
      ::bagel::thread_budget::ScopedMklLocalThreads mkl_all(nth);
      impl::blas_dgemm("T", "N", A2, 1, A4, 1.0, r3.data(), A4, V_r3.data(), A4, 0.0, r3_out.data(), A2);
    }
    for (size_t x3 = 0; x3 < A; ++x3)
      for (size_t x2 = 0; x2 < A; ++x2)
        D_xx[x2 + A * x3] += r3_out[x3 + A * x2];
  }

  // Scatter all 9 dense blocks into den2 local storage
  RMAWindow<double>::visit_local(
      {&den2.storage_window()}, {&den2.storage_window()},
      [&](size_t, const std::vector<const double*>&, const std::vector<double*>& outp) {
        double* const den_base = outp[0];
        auto scatter_block = [&](const IndexRange& r0, const IndexRange& r1, const std::vector<double>& mat) {
          if (r0.nblock() == 0 || r1.nblock() == 0) return;
          const size_t nr = static_cast<size_t>(r0.size());
          const size_t o0_base = r0.front().offset();
          const size_t o1_base = r1.front().offset();
          for (const auto& b1 : r1.range()) {
            const size_t o1 = b1.offset() - o1_base;
            const size_t n1 = b1.size();
            for (const auto& b0 : r0.range()) {
              size_t doff = 0, dsz = 0;
              if (!impl::locate_2d(den2, b0, b1, doff, dsz)) continue;
              const size_t o0 = b0.offset() - o0_base;
              const size_t n0 = b0.size();
              double* const dp = den_base + doff;
              for (size_t j1 = 0; j1 < n1; ++j1) {
                const double* const sp = mat.data() + o0 + nr * (o1 + j1);
                double* const dcol = dp + n0 * j1;
                for (size_t j0 = 0; j0 < n0; ++j0) dcol[j0] += sp[j0];
              }
            }
          }
        };
        scatter_block(closed, closed, D_cc);
        scatter_block(closed, active, D_cx);
        scatter_block(closed, virt,   D_cv);
        scatter_block(active, closed, D_xc);
        scatter_block(active, active, D_xx);
        scatter_block(active, virt,   D_xv);
        scatter_block(virt,   closed, D_vc);
        scatter_block(virt,   active, D_vx);
        scatter_block(virt,   virt,   D_vv);
      });
}

// =========================================================================
// 3. Direct BLAS-3 deci3q (Task498..535), zero temp RMAWindows
//    Populates flat out (d0, d1, d2, d3) where out.d0 = d0_offdiag + d0_caca.
//    If d0_offdiag_out != nullptr, writes d0_offdiag (exact for Heff(i!=j)!).
// =========================================================================
inline void eval_deci3_fast(
    const Tensor_<double>& v2,
    const Tensor_<double>& h1,
    const Tensor_<double>& l2_a,
    const double alpha,
    const Tensor_<double>* l2_b,
    const IndexRange& closed,
    const IndexRange& active,
    const IndexRange& virt,
    const bool include_caca,
    detail::FlatDeci3& out,
    double* const d0_offdiag_out = nullptr) {
  const size_t nact = static_cast<size_t>(active.size());
  const size_t n2 = nact * nact, n3 = n2 * nact, n4 = n2 * n2, n6 = n3 * n3;
  out.d0 = 0.0;
  out.d1.assign(n2, 0.0);
  out.d2.assign(n4, 0.0);
  out.d3.assign(n6, 0.0);
  if (d0_offdiag_out) *d0_offdiag_out = 0.0;
  if (nact == 0) return;

  const impl::LinearTensorView lv(l2_a, alpha, l2_b);
  const impl::LinearTensorView vv(v2);
  const double* const h1_base = h1.storage_window().local_data();
  const size_t a_off = active.front().offset();
  const int nth = ::bagel::thread_budget::worker_threads();

  const auto& cblocks = closed.range();
  const auto& ablocks = active.range();
  const auto& vblocks = virt.range();
  const size_t ncblk = cblocks.size();
  const size_t nvblk = vblocks.size();

  double d0_off = 0.0;
  double d0_caca = 0.0;

  // -----------------------------------------------------------------
  // A. cxcx -> I745(x1,x0,x3,x2) -> G111 (Task498/499)
  // -----------------------------------------------------------------
  if (ncblk > 0) {
    std::vector<double> I745(n4, 0.0);
    const size_t ncc = ncblk * ncblk;
    const int nthr = (nth > 1 && ncc >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), ncc)) : 1;
    std::vector<std::vector<double>> loc_I(static_cast<size_t>(nthr), std::vector<double>(n4, 0.0));
#ifdef _OPENMP
    #pragma omp parallel num_threads(nthr) proc_bind(close) if (nthr > 1)
#endif
    {
      ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(nthr > 1 ? 1 : nth);
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#else
      const int tid = 0;
#endif
      double* const iloc = loc_I[static_cast<size_t>(tid)].data();
      std::vector<double> Vp, Lp, Gc;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t idx = 0; idx < ncc; ++idx) {
        const Index& bc1 = cblocks[idx % ncblk];
        const Index& bc2 = cblocks[idx / ncblk];
        const size_t nc1 = bc1.size(), nc2 = bc2.size(), ncc_s = nc1 * nc2;
        Vp.assign(ncc_s * n2, 0.0);
        Lp.assign(ncc_s * n2, 0.0);
        const double alp = lv.alpha;
        for (const auto& bx2 : ablocks) {
          const size_t o2 = bx2.offset() - a_off, n2b = bx2.size();
          for (const auto& bx3 : ablocks) {
            const size_t o3 = bx3.offset() - a_off, n3b = bx3.size();
            {
              const double* pa = nullptr;
              const double* pb = nullptr;
              size_t sz = 0;
              if (vv.get_ptrs_4d(bc1, bx3, bc2, bx2, pa, pb, sz)) {
                for (size_t j2 = 0; j2 < n2b; ++j2)
                  for (size_t jc2 = 0; jc2 < nc2; ++jc2)
                    for (size_t j3 = 0; j3 < n3b; ++j3) {
                      const size_t soff = nc1 * (j3 + n3b * (jc2 + nc2 * j2));
                      double* const dp = Vp.data() + nc1 * jc2 + ncc_s * ((o3 + j3) + nact * (o2 + j2));
                      std::copy_n(pa + soff, nc1, dp);
                    }
              }
            }
            {
              const double* pa = nullptr;
              const double* pb = nullptr;
              size_t sz = 0;
              if (lv.get_ptrs_4d(bc1, bx3, bc2, bx2, pa, pb, sz)) {
                for (size_t j2 = 0; j2 < n2b; ++j2)
                  for (size_t jc2 = 0; jc2 < nc2; ++jc2)
                    for (size_t j3 = 0; j3 < n3b; ++j3) {
                      const size_t soff = nc1 * (j3 + n3b * (jc2 + nc2 * j2));
                      double* const dp = Lp.data() + nc1 * jc2 + ncc_s * ((o3 + j3) + nact * (o2 + j2));
                      if (pa && pb) {
                        for (size_t jc1 = 0; jc1 < nc1; ++jc1) dp[jc1] = pa[soff + jc1] + alp * pb[soff + jc1];
                      } else if (pa) {
                        std::copy_n(pa + soff, nc1, dp);
                      } else {
                        for (size_t jc1 = 0; jc1 < nc1; ++jc1) dp[jc1] = alp * pb[soff + jc1];
                      }
                    }
              }
            }
          }
        }
        // Gc(x3+n*x2, x0+n*x1) = Vp^T * Lp -> iloc(x1,x0,x3,x2) += Gc(x3+n*x2, x0+n*x1)
        Gc.assign(n2 * n2, 0.0);
        impl::blas_dgemm("T", "N", n2, n2, ncc_s, 1.0, Vp.data(), ncc_s, Lp.data(), ncc_s, 0.0, Gc.data(), n2);
        for (size_t x1 = 0; x1 < nact; ++x1)
          for (size_t x0 = 0; x0 < nact; ++x0) {
            const double* const gcol = Gc.data() + n2 * (x0 + nact * x1);
            for (size_t x2 = 0; x2 < nact; ++x2)
              for (size_t x3 = 0; x3 < nact; ++x3)
                iloc[x1 + nact * (x0 + nact * (x3 + nact * x2))] += gcol[x3 + nact * x2];
          }
      }
    }
    for (int t = 0; t < nthr; ++t)
      for (size_t i = 0; i < n4; ++i) I745[i] += loc_I[static_cast<size_t>(t)][i];
    impl::scatter_G111(I745.data(), nact, d0_off, out.d1.data(), out.d2.data());
  }

  // -----------------------------------------------------------------
  // B. Closed 1-block sectors fused over ic:
  //    I748 (Task501 -> G217), I751 (Task503 -> G116), and I775_h1 (Task519 -> G117)
  // -----------------------------------------------------------------
  std::vector<double> I775(n4, 0.0);
  if (ncblk > 0) {
    std::vector<double> I748(n6, 0.0), I751(n6, 0.0);
    // Notice: n6 can be 8 MB for nact=10, so keep per-block GEMMs in serial/MKL-parallel or
    // accumulate with small critical/direct loop (ncblk is small: 1..9).
    std::vector<double> L_c_012, V_c_543, V_54_c_3, H_cx, G6_tmp, G4_tmp;
    for (size_t ic = 0; ic < ncblk; ++ic) {
      const Index& bc = cblocks[ic];
      const size_t nc = bc.size();
      // Gather L(x0,x1,c1,x2) -> L_c_012[c1, x0 + n*(x1 + n*x2)]
      L_c_012.assign(nc * n3, 0.0);
      // Gather V(c1,x5,x4,x3) -> V_c_543[c1, x5 + n*(x4 + n*x3)]
      V_c_543.assign(nc * n3, 0.0);
      // Gather V(x5,x4,c1,x3) -> V_54_c_3[c1, x5 + n*(x4 + n*x3)]
      V_54_c_3.assign(nc * n3, 0.0);
      const double alp = lv.alpha;
      for (const auto& bx2 : ablocks) {
        const size_t o2 = bx2.offset() - a_off, n2b = bx2.size();
        for (const auto& bx1 : ablocks) {
          const size_t o1 = bx1.offset() - a_off, n1b = bx1.size();
          for (const auto& bx0 : ablocks) {
            const size_t o0 = bx0.offset() - a_off, n0b = bx0.size();
            {
              const double* pa = nullptr;
              const double* pb = nullptr;
              size_t sz = 0;
              if (lv.get_ptrs_4d(bx0, bx1, bc, bx2, pa, pb, sz)) {
                for (size_t j2 = 0; j2 < n2b; ++j2)
                  for (size_t jc = 0; jc < nc; ++jc)
                    for (size_t j1 = 0; j1 < n1b; ++j1) {
                      const size_t soff = n0b * (j1 + n1b * (jc + nc * j2));
                      if (pa && pb) {
                        for (size_t j0 = 0; j0 < n0b; ++j0)
                          L_c_012[jc + nc * ((o0 + j0) + nact * ((o1 + j1) + nact * (o2 + j2)))] =
                              pa[soff + j0] + alp * pb[soff + j0];
                      } else if (pa) {
                        for (size_t j0 = 0; j0 < n0b; ++j0)
                          L_c_012[jc + nc * ((o0 + j0) + nact * ((o1 + j1) + nact * (o2 + j2)))] = pa[soff + j0];
                      } else {
                        for (size_t j0 = 0; j0 < n0b; ++j0)
                          L_c_012[jc + nc * ((o0 + j0) + nact * ((o1 + j1) + nact * (o2 + j2)))] = alp * pb[soff + j0];
                      }
                    }
              }
            }
            {
              const double* pa = nullptr;
              const double* pb = nullptr;
              size_t sz = 0;
              if (vv.get_ptrs_4d(bc, bx0, bx1, bx2, pa, pb, sz)) {
                for (size_t j2 = 0; j2 < n2b; ++j2)
                  for (size_t j1 = 0; j1 < n1b; ++j1)
                    for (size_t j0 = 0; j0 < n0b; ++j0) {
                      const size_t soff = nc * (j0 + n0b * (j1 + n1b * j2));
                      std::copy_n(pa + soff, nc,
                                  V_c_543.data() + nc * ((o0 + j0) + nact * ((o1 + j1) + nact * (o2 + j2))));
                    }
              }
            }
            {
              const double* pa = nullptr;
              const double* pb = nullptr;
              size_t sz = 0;
              if (vv.get_ptrs_4d(bx0, bx1, bc, bx2, pa, pb, sz)) {
                for (size_t j2 = 0; j2 < n2b; ++j2)
                  for (size_t jc = 0; jc < nc; ++jc)
                    for (size_t j1 = 0; j1 < n1b; ++j1) {
                      const size_t soff = n0b * (j1 + n1b * (jc + nc * j2));
                      for (size_t j0 = 0; j0 < n0b; ++j0)
                        V_54_c_3[jc + nc * ((o0 + j0) + nact * ((o1 + j1) + nact * (o2 + j2)))] = pa[soff + j0];
                    }
              }
            }
          }
        }
      }
      // Reorder L_c_012(c1, x0,x1,x2) -> L_c_210(c1, x2,x1,x0) so GEMM writes I748/I751 directly!
      // Wait: I748(x2,x1,x0, x5,x4,x3) = 0.5 * L_c_210^T * V_c_543 !!
      // Check column-major layout: M = n3 (x2+n*(x1+n*x0)), N = n3 (x5+n*(x4+n*x3)) -> DIRECTLY I748!
      std::vector<double> L_c_210(nc * n3, 0.0);
      for (size_t x2 = 0; x2 < nact; ++x2)
        for (size_t x1 = 0; x1 < nact; ++x1)
          for (size_t x0 = 0; x0 < nact; ++x0)
            std::copy_n(L_c_012.data() + nc * (x0 + nact * (x1 + nact * x2)), nc,
                        L_c_210.data() + nc * (x2 + nact * (x1 + nact * x0)));
      impl::blas_dgemm("T", "N", n3, n3, nc, 0.5, L_c_210.data(), nc, V_c_543.data(), nc, 1.0, I748.data(), n3);
      impl::blas_dgemm("T", "N", n3, n3, nc, 0.5, L_c_210.data(), nc, V_54_c_3.data(), nc, 1.0, I751.data(), n3);

      // Task519: I775(x1,x0,x3,x2) += sum_{c1} h1(c1,x3) * L(x0,x1,c1,x2)
      H_cx.assign(nc * nact, 0.0);
      for (const auto& bx3 : ablocks) {
        size_t hoff = 0, hsz = 0;
        if (!impl::locate_2d(h1, bc, bx3, hoff, hsz)) continue;
        const size_t o3 = bx3.offset() - a_off;
        std::copy_n(h1_base + hoff, nc * bx3.size(), H_cx.data() + nc * o3);
      }
      G4_tmp.assign(nact * n3, 0.0); // [x3, x0 + n*(x1 + n*x2)]
      impl::blas_dgemm("T", "N", nact, n3, nc, 1.0, H_cx.data(), nc, L_c_012.data(), nc, 0.0, G4_tmp.data(), nact);
      for (size_t x2 = 0; x2 < nact; ++x2)
        for (size_t x1 = 0; x1 < nact; ++x1)
          for (size_t x0 = 0; x0 < nact; ++x0)
            for (size_t x3 = 0; x3 < nact; ++x3)
              I775[x1 + nact * (x0 + nact * (x3 + nact * x2))] +=
                  G4_tmp[x3 + nact * (x0 + nact * (x1 + nact * x2))];
    }
    impl::scatter_G217(I748.data(), nact, out.d1.data(), out.d2.data(), out.d3.data());
    impl::scatter_G116(I751.data(), nact, out.d1.data(), out.d2.data(), out.d3.data());
  }

  // -----------------------------------------------------------------
  // C. cxca -> I754(x0, x1) -> G126 (Task504/505/506), FUSED unordered (ic3 <= ic1, ia2)
  //    I754(x0, x1) = sum_{c3,c1,a2} v2(c3,x1,c1,a2)*(2*L(c1,a2,c3,x0) - L(c3,a2,c1,x0))
  // -----------------------------------------------------------------
  if (ncblk > 0 && nvblk > 0) {
    struct CxcaJob { size_t ic3; size_t ic1; size_t ia2; };
    std::vector<CxcaJob> jobs;
    jobs.reserve((ncblk * (ncblk + 1) / 2) * nvblk);
    for (size_t ia2 = 0; ia2 < nvblk; ++ia2)
      for (size_t ic1 = 0; ic1 < ncblk; ++ic1)
        for (size_t ic3 = 0; ic3 <= ic1; ++ic3)
          jobs.push_back(CxcaJob{ic3, ic1, ia2});
    const size_t nj = jobs.size();
    const int nthr = (nth > 1 && nj >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), nj)) : 1;
    std::vector<std::vector<double>> loc_754(static_cast<size_t>(nthr), std::vector<double>(n2, 0.0));
#ifdef _OPENMP
    #pragma omp parallel num_threads(nthr) proc_bind(close) if (nthr > 1)
#endif
    {
      ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(nthr > 1 ? 1 : nth);
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#else
      const int tid = 0;
#endif
      double* const iloc = loc_754[static_cast<size_t>(tid)].data();
      std::vector<double> L12, L21, V12, V21, Lhat;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t ji = 0; ji < nj; ++ji) {
        const Index& bc3 = cblocks[jobs[ji].ic3];
        const Index& bc1 = cblocks[jobs[ji].ic1];
        const Index& ba2 = vblocks[jobs[ji].ia2];
        const size_t nc3 = bc3.size(), nc1 = bc1.size(), na2 = ba2.size();
        const size_t K = nc3 * nc1 * na2;
        const bool same_c = (jobs[ji].ic3 == jobs[ji].ic1);

        L12.resize(K * nact);
        impl::gather_x3(lv, bc3, ba2, bc1, active, nact, L12.data());
        if (!same_c) {
          L21.resize(K * nact);
          impl::gather_x3(lv, bc1, ba2, bc3, active, nact, L21.data());
        }
        const double* const l21p = same_c ? L12.data() : L21.data();

        // Gather V12[c3 + nc3*(c1 + nc1*a2), x1] = v2(c3, x1, c1, a2)
        V12.assign(K * nact, 0.0);
        for (const auto& bx1 : ablocks) {
          const double* pa = nullptr;
          const double* pb = nullptr;
          size_t sz = 0;
          if (!vv.get_ptrs_4d(bc3, bx1, bc1, ba2, pa, pb, sz)) continue;
          const size_t o1 = bx1.offset() - a_off, n1b = bx1.size();
          for (size_t ja2 = 0; ja2 < na2; ++ja2)
            for (size_t jc1 = 0; jc1 < nc1; ++jc1)
              for (size_t j1 = 0; j1 < n1b; ++j1) {
                const size_t soff = nc3 * (j1 + n1b * (jc1 + nc1 * ja2));
                std::copy_n(pa + soff, nc3, V12.data() + nc3 * (jc1 + nc1 * ja2) + K * (o1 + j1));
              }
        }
        Lhat.resize(K * nact);
        for (size_t x0 = 0; x0 < nact; ++x0)
          for (size_t ja2 = 0; ja2 < na2; ++ja2)
            for (size_t jc1 = 0; jc1 < nc1; ++jc1)
              for (size_t jc3 = 0; jc3 < nc3; ++jc3) {
                const double a = l21p[jc1 + nc1 * (ja2 + na2 * (jc3 + nc3 * x0))];
                const double b = L12[jc3 + nc3 * (ja2 + na2 * (jc1 + nc1 * x0))];
                Lhat[jc3 + nc3 * (jc1 + nc1 * ja2) + K * x0] = 2.0 * a - b;
              }
        impl::blas_dgemm("T", "N", nact, nact, K, 1.0, Lhat.data(), K, V12.data(), K, 1.0, iloc, nact);

        if (!same_c) {
          V21.assign(K * nact, 0.0);
          for (const auto& bx1 : ablocks) {
            const double* pa = nullptr;
            const double* pb = nullptr;
            size_t sz = 0;
            if (!vv.get_ptrs_4d(bc1, bx1, bc3, ba2, pa, pb, sz)) continue;
            const size_t o1 = bx1.offset() - a_off, n1b = bx1.size();
            for (size_t ja2 = 0; ja2 < na2; ++ja2)
              for (size_t jc3 = 0; jc3 < nc3; ++jc3)
                for (size_t j1 = 0; j1 < n1b; ++j1) {
                  const size_t soff = nc1 * (j1 + n1b * (jc3 + nc3 * ja2));
                  std::copy_n(pa + soff, nc1, V21.data() + nc1 * (jc3 + nc3 * ja2) + K * (o1 + j1));
                }
          }
          for (size_t x0 = 0; x0 < nact; ++x0)
            for (size_t ja2 = 0; ja2 < na2; ++ja2)
              for (size_t jc3 = 0; jc3 < nc3; ++jc3)
                for (size_t jc1 = 0; jc1 < nc1; ++jc1) {
                  const double a = L12[jc3 + nc3 * (ja2 + na2 * (jc1 + nc1 * x0))];
                  const double b = L21[jc1 + nc1 * (ja2 + na2 * (jc3 + nc3 * x0))];
                  Lhat[jc1 + nc1 * (jc3 + nc3 * ja2) + K * x0] = 2.0 * a - b;
                }
          impl::blas_dgemm("T", "N", nact, nact, K, 1.0, Lhat.data(), K, V21.data(), K, 1.0, iloc, nact);
        }
      }
    }
    std::vector<double> I754(n2, 0.0);
    for (int t = 0; t < nthr; ++t)
      for (size_t i = 0; i < n2; ++i) I754[i] += loc_754[static_cast<size_t>(t)][i];
    impl::scatter_G126(I754.data(), nact, d0_off, out.d1.data());
  }

  // -----------------------------------------------------------------
  // D. ALL (ic, ia) 2-active sectors FUSED in ONE OpenMP loop:
  //    I760 (Task508..512 -> G145), I763 (Task514 -> G139),
  //    I766 (Task516 -> G142), I775_v2 (Task518 -> G117), I796_h1 (Task531/532 -> G148)
  // -----------------------------------------------------------------
  std::vector<double> I796(n2, 0.0);
  if (ncblk > 0 && nvblk > 0) {
    const size_t nca_blk = ncblk * nvblk;
    const int nthr = (nth > 1 && nca_blk >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), nca_blk)) : 1;
    std::vector<std::vector<double>> loc_760(static_cast<size_t>(nthr), std::vector<double>(n4, 0.0));
    std::vector<std::vector<double>> loc_763(static_cast<size_t>(nthr), std::vector<double>(n4, 0.0));
    std::vector<std::vector<double>> loc_766(static_cast<size_t>(nthr), std::vector<double>(n4, 0.0));
    std::vector<std::vector<double>> loc_775(static_cast<size_t>(nthr), std::vector<double>(n4, 0.0));
    std::vector<std::vector<double>> loc_796(static_cast<size_t>(nthr), std::vector<double>(n2, 0.0));
#ifdef _OPENMP
    #pragma omp parallel num_threads(nthr) proc_bind(close) if (nthr > 1)
#endif
    {
      ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(nthr > 1 ? 1 : nth);
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#else
      const int tid = 0;
#endif
      double* const p760 = loc_760[static_cast<size_t>(tid)].data();
      double* const p763 = loc_763[static_cast<size_t>(tid)].data();
      double* const p766 = loc_766[static_cast<size_t>(tid)].data();
      double* const p775 = loc_775[static_cast<size_t>(tid)].data();
      double* const p796 = loc_796[static_cast<size_t>(tid)].data();
      std::vector<double> L_caxx, L_xacx, V_sum, V_xacx, V_cxxa, V_comb, Gc, H_ca;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t idx = 0; idx < nca_blk; ++idx) {
        const Index& bc = cblocks[idx % ncblk];
        const Index& ba = vblocks[idx / ncblk];
        const size_t nc = bc.size(), na = ba.size(), nca = nc * na;
        // All matrices have K = nca = nc * na (c + nc * a) as rows, col = x_fast + n*x_slow!
        // Specifically:
        //   L_caxx[c+nc*a, x0+n*x1] = L(c, a, x0, x1)
        //   L_xacx[c+nc*a, x0+n*x1] = L(x0, a, c, x1)
        //   V_sum [c+nc*a, x3+n*x2] = v2(c, a, x3, x2) + v2(x3, x2, c, a)
        //   V_xacx[c+nc*a, x3+n*x2] = v2(x3, a, c, x2)
        //   V_cxxa[c+nc*a, x3+n*x2] = v2(c, x3, x2, a)
        L_caxx.assign(nca * n2, 0.0);
        L_xacx.assign(nca * n2, 0.0);
        V_sum.assign(nca * n2, 0.0);
        V_xacx.assign(nca * n2, 0.0);
        V_cxxa.assign(nca * n2, 0.0);
        const double alp = lv.alpha;

        for (const auto& bx2 : ablocks) {
          const size_t o2 = bx2.offset() - a_off, n2b = bx2.size();
          for (const auto& bx3 : ablocks) {
            const size_t o3 = bx3.offset() - a_off, n3b = bx3.size();
            // L(bc, ba, bx3, bx2)
            {
              const double* pa = nullptr;
              const double* pb = nullptr;
              size_t sz = 0;
              if (lv.get_ptrs_4d(bc, ba, bx3, bx2, pa, pb, sz)) {
                for (size_t j2 = 0; j2 < n2b; ++j2)
                  for (size_t j3 = 0; j3 < n3b; ++j3) {
                    const size_t soff = nca * (j3 + n3b * j2);
                    double* const dp = L_caxx.data() + nca * ((o3 + j3) + nact * (o2 + j2));
                    if (pa && pb) {
                      for (size_t k = 0; k < nca; ++k) dp[k] = pa[soff + k] + alp * pb[soff + k];
                    } else if (pa) {
                      std::copy_n(pa + soff, nca, dp);
                    } else {
                      for (size_t k = 0; k < nca; ++k) dp[k] = alp * pb[soff + k];
                    }
                  }
              }
            }
            // L(bx3, ba, bc, bx2)
            {
              const double* pa = nullptr;
              const double* pb = nullptr;
              size_t sz = 0;
              if (lv.get_ptrs_4d(bx3, ba, bc, bx2, pa, pb, sz)) {
                for (size_t j2 = 0; j2 < n2b; ++j2)
                  for (size_t jc = 0; jc < nc; ++jc)
                    for (size_t ja = 0; ja < na; ++ja) {
                      const size_t soff = n3b * (ja + na * (jc + nc * j2));
                      const size_t k = jc + nc * ja;
                      if (pa && pb) {
                        for (size_t j3 = 0; j3 < n3b; ++j3)
                          L_xacx[k + nca * ((o3 + j3) + nact * (o2 + j2))] = pa[soff + j3] + alp * pb[soff + j3];
                      } else if (pa) {
                        for (size_t j3 = 0; j3 < n3b; ++j3)
                          L_xacx[k + nca * ((o3 + j3) + nact * (o2 + j2))] = pa[soff + j3];
                      } else {
                        for (size_t j3 = 0; j3 < n3b; ++j3)
                          L_xacx[k + nca * ((o3 + j3) + nact * (o2 + j2))] = alp * pb[soff + j3];
                      }
                    }
              }
            }
            // V(bc, ba, bx3, bx2) -> add to V_sum
            {
              const double* pa = nullptr;
              const double* pb = nullptr;
              size_t sz = 0;
              if (vv.get_ptrs_4d(bc, ba, bx3, bx2, pa, pb, sz)) {
                for (size_t j2 = 0; j2 < n2b; ++j2)
                  for (size_t j3 = 0; j3 < n3b; ++j3) {
                    const size_t soff = nca * (j3 + n3b * j2);
                    double* const dp = V_sum.data() + nca * ((o3 + j3) + nact * (o2 + j2));
                    for (size_t k = 0; k < nca; ++k) dp[k] += pa[soff + k];
                  }
              }
            }
            // V(bx3, bx2, bc, ba) -> add to V_sum
            {
              const double* pa = nullptr;
              const double* pb = nullptr;
              size_t sz = 0;
              if (vv.get_ptrs_4d(bx3, bx2, bc, ba, pa, pb, sz)) {
                for (size_t ja = 0; ja < na; ++ja)
                  for (size_t jc = 0; jc < nc; ++jc) {
                    const size_t k = jc + nc * ja;
                    for (size_t j2 = 0; j2 < n2b; ++j2) {
                      const size_t soff = n3b * (j2 + n2b * (jc + nc * ja));
                      for (size_t j3 = 0; j3 < n3b; ++j3)
                        V_sum[k + nca * ((o3 + j3) + nact * (o2 + j2))] += pa[soff + j3];
                    }
                  }
              }
            }
            // V(bx3, ba, bc, bx2) -> V_xacx
            {
              const double* pa = nullptr;
              const double* pb = nullptr;
              size_t sz = 0;
              if (vv.get_ptrs_4d(bx3, ba, bc, bx2, pa, pb, sz)) {
                for (size_t j2 = 0; j2 < n2b; ++j2)
                  for (size_t jc = 0; jc < nc; ++jc)
                    for (size_t ja = 0; ja < na; ++ja) {
                      const size_t soff = n3b * (ja + na * (jc + nc * j2));
                      const size_t k = jc + nc * ja;
                      for (size_t j3 = 0; j3 < n3b; ++j3)
                        V_xacx[k + nca * ((o3 + j3) + nact * (o2 + j2))] = pa[soff + j3];
                    }
              }
            }
            // V(bc, bx3, bx2, ba) -> V_cxxa
            {
              const double* pa = nullptr;
              const double* pb = nullptr;
              size_t sz = 0;
              if (vv.get_ptrs_4d(bc, bx3, bx2, ba, pa, pb, sz)) {
                for (size_t ja = 0; ja < na; ++ja)
                  for (size_t j2 = 0; j2 < n2b; ++j2)
                    for (size_t j3 = 0; j3 < n3b; ++j3) {
                      const size_t soff = nc * (j3 + n3b * (j2 + n2b * ja));
                      double* const dp = V_cxxa.data() + nc * ja + nca * ((o3 + j3) + nact * (o2 + j2));
                      std::copy_n(pa + soff, nc, dp);
                    }
              }
            }
          }
        }

        // Now all 4 rank-4 intermediates via 5 small GEMMs: Gc[x3+n*x2, x0+n*x1] -> I[x1,x0,x3,x2]
        Gc.resize(n4);
        auto accum_to_1032 = [nact, n2](const std::vector<double>& G, double* const dst) {
          for (size_t x1 = 0; x1 < nact; ++x1)
            for (size_t x0 = 0; x0 < nact; ++x0) {
              const double* const gc = G.data() + n2 * (x0 + nact * x1);
              for (size_t x2 = 0; x2 < nact; ++x2)
                for (size_t x3 = 0; x3 < nact; ++x3)
                  dst[x1 + nact * (x0 + nact * (x3 + nact * x2))] += gc[x3 + nact * x2];
            }
        };

        // I760: -0.5 * V_sum^T * L_xacx + (V_sum - 0.5*V_xacx)^T * L_caxx
        V_comb.resize(nca * n2);
        for (size_t i = 0; i < nca * n2; ++i) V_comb[i] = V_sum[i] - 0.5 * V_xacx[i];
        impl::blas_dgemm("T", "N", n2, n2, nca, -0.5, V_sum.data(), nca, L_xacx.data(), nca, 0.0, Gc.data(), n2);
        impl::blas_dgemm("T", "N", n2, n2, nca,  1.0, V_comb.data(), nca, L_caxx.data(), nca, 1.0, Gc.data(), n2);
        accum_to_1032(Gc, p760);

        // I763: -0.5 * V_cxxa^T * L_xacx
        impl::blas_dgemm("T", "N", n2, n2, nca, -0.5, V_cxxa.data(), nca, L_xacx.data(), nca, 0.0, Gc.data(), n2);
        accum_to_1032(Gc, p763);

        // I766: +0.5 * V_xacx^T * L_xacx
        impl::blas_dgemm("T", "N", n2, n2, nca,  0.5, V_xacx.data(), nca, L_xacx.data(), nca, 0.0, Gc.data(), n2);
        accum_to_1032(Gc, p766);

        // I775_v2: +0.5 * V_cxxa^T * L_caxx
        impl::blas_dgemm("T", "N", n2, n2, nca,  0.5, V_cxxa.data(), nca, L_caxx.data(), nca, 0.0, Gc.data(), n2);
        accum_to_1032(Gc, p775);

        // Task531+532: I796(x0, x1) += sum_{c,a} h1(c,a) * (2*L_caxx(c,a,x0,x1) - L_xacx(c,a,x0,x1))
        size_t hoff = 0, hsz = 0;
        if (impl::locate_2d(h1, bc, ba, hoff, hsz)) {
          const double* const hp = h1_base + hoff;
          for (size_t x1 = 0; x1 < nact; ++x1)
            for (size_t x0 = 0; x0 < nact; ++x0) {
              const size_t col = nca * (x0 + nact * x1);
              double s = 0.0;
              for (size_t k = 0; k < nca; ++k)
                s += hp[k] * (2.0 * L_caxx[col + k] - L_xacx[col + k]);
              p796[x0 + nact * x1] += s;
            }
        }
      }
    }
    std::vector<double> I760(n4, 0.0), I763(n4, 0.0), I766(n4, 0.0);
    for (int t = 0; t < nthr; ++t) {
      const size_t tu = static_cast<size_t>(t);
      for (size_t i = 0; i < n4; ++i) {
        I760[i] += loc_760[tu][i];
        I763[i] += loc_763[tu][i];
        I766[i] += loc_766[tu][i];
        I775[i] += loc_775[tu][i];
      }
      for (size_t i = 0; i < n2; ++i) I796[i] += loc_796[tu][i];
    }
    impl::scatter_G145(I760.data(), nact, out.d1.data(), out.d2.data());
    impl::scatter_G139(I763.data(), nact, out.d1.data(), out.d2.data());
    impl::scatter_G142(I766.data(), nact, out.d1.data(), out.d2.data());
  }
  if (ncblk > 0)
    impl::scatter_G117(I775.data(), nact, out.d1.data(), out.d2.data());

  // -----------------------------------------------------------------
  // E. Virtual 1-block sectors fused over ia:
  //    I784 (Task521 -> G169), I787 (Task523 -> G167), I802_h1 (Task535 -> G170)
  //    Stream over virtual blocks (or batch all virtual blocks in chunks of <= 64 to maximize BLAS-3!)
  // -----------------------------------------------------------------
  std::vector<double> I802(n4, 0.0);
  if (nvblk > 0) {
    std::vector<double> I784(n6, 0.0), I787(n6, 0.0);
    std::vector<double> L_a_012, L_a_210, V_a_543, V_543_a, H_xa, G4_tmp;
    for (size_t ia = 0; ia < nvblk; ++ia) {
      const Index& ba = vblocks[ia];
      const size_t na = ba.size();
      L_a_012.assign(na * n3, 0.0);
      V_a_543.assign(na * n3, 0.0);
      V_543_a.assign(na * n3, 0.0);
      const double alp = lv.alpha;
      for (const auto& bx2 : ablocks) {
        const size_t o2 = bx2.offset() - a_off, n2b = bx2.size();
        for (const auto& bx1 : ablocks) {
          const size_t o1 = bx1.offset() - a_off, n1b = bx1.size();
          for (const auto& bx0 : ablocks) {
            const size_t o0 = bx0.offset() - a_off, n0b = bx0.size();
            // L(bx0, ba, bx1, bx2)
            {
              const double* pa = nullptr;
              const double* pb = nullptr;
              size_t sz = 0;
              if (lv.get_ptrs_4d(bx0, ba, bx1, bx2, pa, pb, sz)) {
                for (size_t j2 = 0; j2 < n2b; ++j2)
                  for (size_t j1 = 0; j1 < n1b; ++j1)
                    for (size_t ja = 0; ja < na; ++ja) {
                      const size_t soff = n0b * (ja + na * (j1 + n1b * j2));
                      if (pa && pb) {
                        for (size_t j0 = 0; j0 < n0b; ++j0)
                          L_a_012[ja + na * ((o0 + j0) + nact * ((o1 + j1) + nact * (o2 + j2)))] =
                              pa[soff + j0] + alp * pb[soff + j0];
                      } else if (pa) {
                        for (size_t j0 = 0; j0 < n0b; ++j0)
                          L_a_012[ja + na * ((o0 + j0) + nact * ((o1 + j1) + nact * (o2 + j2)))] = pa[soff + j0];
                      } else {
                        for (size_t j0 = 0; j0 < n0b; ++j0)
                          L_a_012[ja + na * ((o0 + j0) + nact * ((o1 + j1) + nact * (o2 + j2)))] = alp * pb[soff + j0];
                      }
                    }
              }
            }
            // V(bx0, ba, bx1, bx2) -> V_a_543[a, x5+n*(x4+n*x3)]
            {
              const double* pa = nullptr;
              const double* pb = nullptr;
              size_t sz = 0;
              if (vv.get_ptrs_4d(bx0, ba, bx1, bx2, pa, pb, sz)) {
                for (size_t j2 = 0; j2 < n2b; ++j2)
                  for (size_t j1 = 0; j1 < n1b; ++j1)
                    for (size_t ja = 0; ja < na; ++ja) {
                      const size_t soff = n0b * (ja + na * (j1 + n1b * j2));
                      for (size_t j0 = 0; j0 < n0b; ++j0)
                        V_a_543[ja + na * ((o0 + j0) + nact * ((o1 + j1) + nact * (o2 + j2)))] = pa[soff + j0];
                    }
              }
            }
            // V(bx0, bx1, bx2, ba) -> V_543_a[a, x5+n*(x4+n*x3)]
            {
              const double* pa = nullptr;
              const double* pb = nullptr;
              size_t sz = 0;
              if (vv.get_ptrs_4d(bx0, bx1, bx2, ba, pa, pb, sz)) {
                for (size_t ja = 0; ja < na; ++ja)
                  for (size_t j2 = 0; j2 < n2b; ++j2)
                    for (size_t j1 = 0; j1 < n1b; ++j1) {
                      const size_t soff = n0b * (j1 + n1b * (j2 + n2b * ja));
                      for (size_t j0 = 0; j0 < n0b; ++j0)
                        V_543_a[ja + na * ((o0 + j0) + nact * ((o1 + j1) + nact * (o2 + j2)))] = pa[soff + j0];
                    }
              }
            }
          }
        }
      }
      L_a_210.resize(na * n3);
      for (size_t x2 = 0; x2 < nact; ++x2)
        for (size_t x1 = 0; x1 < nact; ++x1)
          for (size_t x0 = 0; x0 < nact; ++x0)
            std::copy_n(L_a_012.data() + na * (x0 + nact * (x1 + nact * x2)), na,
                        L_a_210.data() + na * (x2 + nact * (x1 + nact * x0)));
      impl::blas_dgemm("T", "N", n3, n3, na, 0.5, L_a_210.data(), na, V_a_543.data(), na, 1.0, I784.data(), n3);
      impl::blas_dgemm("T", "N", n3, n3, na, 0.5, L_a_210.data(), na, V_543_a.data(), na, 1.0, I787.data(), n3);

      // Task535: I802(x1,x0,x3,x2) += sum_{a1} h1(x3,a1) * L(x0,a1,x1,x2)
      H_xa.assign(na * nact, 0.0); // [a1, x3]
      for (const auto& bx3 : ablocks) {
        size_t hoff = 0, hsz = 0;
        if (!impl::locate_2d(h1, bx3, ba, hoff, hsz)) continue;
        const size_t o3 = bx3.offset() - a_off, n3b = bx3.size();
        const double* const hp = h1_base + hoff;
        for (size_t ja = 0; ja < na; ++ja)
          for (size_t j3 = 0; j3 < n3b; ++j3)
            H_xa[ja + na * (o3 + j3)] = hp[j3 + n3b * ja];
      }
      G4_tmp.assign(nact * n3, 0.0); // [x3, x0 + n*(x1 + n*x2)]
      impl::blas_dgemm("T", "N", nact, n3, na, 1.0, H_xa.data(), na, L_a_012.data(), na, 0.0, G4_tmp.data(), nact);
      for (size_t x2 = 0; x2 < nact; ++x2)
        for (size_t x1 = 0; x1 < nact; ++x1)
          for (size_t x0 = 0; x0 < nact; ++x0)
            for (size_t x3 = 0; x3 < nact; ++x3)
              I802[x1 + nact * (x0 + nact * (x3 + nact * x2))] +=
                  G4_tmp[x3 + nact * (x0 + nact * (x1 + nact * x2))];
    }
    impl::scatter_G169(I784.data(), nact, out.d2.data(), out.d3.data());
    impl::scatter_G167(I787.data(), nact, out.d2.data(), out.d3.data());
  }

  // -----------------------------------------------------------------
  // F. xaca -> I796(x0, x1) -> G148 (Task528/529/530), FUSED unordered (ic2, ia3 <= ia1)
  //    I796(x0, x1) += sum_{a3,c2,a1} (2*L(x0,a3,c2,a1) - L(x0,a1,c2,a3)) * v2(x1,a3,c2,a1)
  // -----------------------------------------------------------------
  if (ncblk > 0 && nvblk > 0) {
    struct XacaJob { size_t ic2; size_t ia3; size_t ia1; };
    std::vector<XacaJob> jobs;
    jobs.reserve(ncblk * (nvblk * (nvblk + 1) / 2));
    for (size_t ia1 = 0; ia1 < nvblk; ++ia1)
      for (size_t ia3 = 0; ia3 <= ia1; ++ia3)
        for (size_t ic2 = 0; ic2 < ncblk; ++ic2)
          jobs.push_back(XacaJob{ic2, ia3, ia1});
    const size_t nj = jobs.size();
    const int nthr = (nth > 1 && nj >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), nj)) : 1;
    std::vector<std::vector<double>> loc_796(static_cast<size_t>(nthr), std::vector<double>(n2, 0.0));
#ifdef _OPENMP
    #pragma omp parallel num_threads(nthr) proc_bind(close) if (nthr > 1)
#endif
    {
      ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(nthr > 1 ? 1 : nth);
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#else
      const int tid = 0;
#endif
      double* const iloc = loc_796[static_cast<size_t>(tid)].data();
      std::vector<double> L12, L21, V12, V21, Lhat;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t ji = 0; ji < nj; ++ji) {
        const Index& bc2 = cblocks[jobs[ji].ic2];
        const Index& ba3 = vblocks[jobs[ji].ia3];
        const Index& ba1 = vblocks[jobs[ji].ia1];
        const size_t nc2 = bc2.size(), na3 = ba3.size(), na1 = ba1.size();
        const size_t K = na3 * nc2 * na1;
        const bool same_a = (jobs[ji].ia3 == jobs[ji].ia1);

        L12.resize(nact * K);
        V12.resize(nact * K);
        impl::gather_x0(lv, active, nact, ba3, bc2, ba1, L12.data());
        impl::gather_x0(vv, active, nact, ba3, bc2, ba1, V12.data());
        if (!same_a) {
          L21.resize(nact * K);
          V21.resize(nact * K);
          impl::gather_x0(lv, active, nact, ba1, bc2, ba3, L21.data());
          impl::gather_x0(vv, active, nact, ba1, bc2, ba3, V21.data());
        }
        const double* const l21p = same_a ? L12.data() : L21.data();
        Lhat.resize(nact * K);
        for (size_t ja1 = 0; ja1 < na1; ++ja1)
          for (size_t jc2 = 0; jc2 < nc2; ++jc2)
            for (size_t ja3 = 0; ja3 < na3; ++ja3) {
              const double* const p1 = L12.data() + nact * (ja3 + na3 * (jc2 + nc2 * ja1));
              const double* const p2 = l21p       + nact * (ja1 + na1 * (jc2 + nc2 * ja3));
              double* const dst = Lhat.data()     + nact * (ja3 + na3 * (jc2 + nc2 * ja1));
              for (size_t x = 0; x < nact; ++x) dst[x] = 2.0 * p1[x] - p2[x];
            }
        impl::blas_dgemm("N", "T", nact, nact, K, 1.0, Lhat.data(), nact, V12.data(), nact, 1.0, iloc, nact);
        if (!same_a) {
          for (size_t ja3 = 0; ja3 < na3; ++ja3)
            for (size_t jc2 = 0; jc2 < nc2; ++jc2)
              for (size_t ja1 = 0; ja1 < na1; ++ja1) {
                const double* const p1 = L21.data() + nact * (ja1 + na1 * (jc2 + nc2 * ja3));
                const double* const p2 = L12.data() + nact * (ja3 + na3 * (jc2 + nc2 * ja1));
                double* const dst = Lhat.data()     + nact * (ja1 + na1 * (jc2 + nc2 * ja3));
                for (size_t x = 0; x < nact; ++x) dst[x] = 2.0 * p1[x] - p2[x];
              }
          impl::blas_dgemm("N", "T", nact, nact, K, 1.0, Lhat.data(), nact, V21.data(), nact, 1.0, iloc, nact);
        }
      }
    }
    for (int t = 0; t < nthr; ++t)
      for (size_t i = 0; i < n2; ++i) I796[i] += loc_796[static_cast<size_t>(t)][i];
  }
  impl::scatter_G148(I796.data(), nact, out.d1.data());

  // -----------------------------------------------------------------
  // G. xaxa -> I802(x1,x0,x3,x2) -> G170 (Task533/534)
  // -----------------------------------------------------------------
  if (nvblk > 0) {
    const size_t nvv = nvblk * nvblk;
    const int nthr = (nth > 1 && nvv >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), nvv)) : 1;
    std::vector<std::vector<double>> loc_802(static_cast<size_t>(nthr), std::vector<double>(n4, 0.0));
#ifdef _OPENMP
    #pragma omp parallel num_threads(nthr) proc_bind(close) if (nthr > 1)
#endif
    {
      ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(nthr > 1 ? 1 : nth);
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#else
      const int tid = 0;
#endif
      double* const iloc = loc_802[static_cast<size_t>(tid)].data();
      std::vector<double> Vp, Lp, Gc;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t idx = 0; idx < nvv; ++idx) {
        const Index& ba1 = vblocks[idx % nvblk];
        const Index& ba2 = vblocks[idx / nvblk];
        const size_t na1 = ba1.size(), na2 = ba2.size(), naa = na1 * na2;
        Vp.assign(naa * n2, 0.0);
        Lp.assign(naa * n2, 0.0);
        const double alp = lv.alpha;
        for (const auto& bx2 : ablocks) {
          const size_t o2 = bx2.offset() - a_off, n2b = bx2.size();
          for (const auto& bx3 : ablocks) {
            const size_t o3 = bx3.offset() - a_off, n3b = bx3.size();
            {
              const double* pa = nullptr;
              const double* pb = nullptr;
              size_t sz = 0;
              if (vv.get_ptrs_4d(bx3, ba1, bx2, ba2, pa, pb, sz)) {
                for (size_t ja2 = 0; ja2 < na2; ++ja2)
                  for (size_t j2 = 0; j2 < n2b; ++j2)
                    for (size_t ja1 = 0; ja1 < na1; ++ja1) {
                      const size_t soff = n3b * (ja1 + na1 * (j2 + n2b * ja2));
                      const size_t k = ja1 + na1 * ja2;
                      for (size_t j3 = 0; j3 < n3b; ++j3)
                        Vp[k + naa * ((o3 + j3) + nact * (o2 + j2))] = pa[soff + j3];
                    }
              }
            }
            {
              const double* pa = nullptr;
              const double* pb = nullptr;
              size_t sz = 0;
              if (lv.get_ptrs_4d(bx3, ba1, bx2, ba2, pa, pb, sz)) {
                for (size_t ja2 = 0; ja2 < na2; ++ja2)
                  for (size_t j2 = 0; j2 < n2b; ++j2)
                    for (size_t ja1 = 0; ja1 < na1; ++ja1) {
                      const size_t soff = n3b * (ja1 + na1 * (j2 + n2b * ja2));
                      const size_t k = ja1 + na1 * ja2;
                      if (pa && pb) {
                        for (size_t j3 = 0; j3 < n3b; ++j3)
                          Lp[k + naa * ((o3 + j3) + nact * (o2 + j2))] = pa[soff + j3] + alp * pb[soff + j3];
                      } else if (pa) {
                        for (size_t j3 = 0; j3 < n3b; ++j3)
                          Lp[k + naa * ((o3 + j3) + nact * (o2 + j2))] = pa[soff + j3];
                      } else {
                        for (size_t j3 = 0; j3 < n3b; ++j3)
                          Lp[k + naa * ((o3 + j3) + nact * (o2 + j2))] = alp * pb[soff + j3];
                      }
                    }
              }
            }
          }
        }
        Gc.assign(n4, 0.0);
        impl::blas_dgemm("T", "N", n2, n2, naa, 1.0, Vp.data(), naa, Lp.data(), naa, 0.0, Gc.data(), n2);
        for (size_t x1 = 0; x1 < nact; ++x1)
          for (size_t x0 = 0; x0 < nact; ++x0) {
            const double* const gc = Gc.data() + n2 * (x0 + nact * x1);
            for (size_t x2 = 0; x2 < nact; ++x2)
              for (size_t x3 = 0; x3 < nact; ++x3)
                iloc[x1 + nact * (x0 + nact * (x3 + nact * x2))] += gc[x3 + nact * x2];
          }
      }
    }
    for (int t = 0; t < nthr; ++t)
      for (size_t i = 0; i < n4; ++i) I802[i] += loc_802[static_cast<size_t>(t)][i];
    impl::scatter_G170(I802.data(), nact, out.d2.data());
  }

  // -----------------------------------------------------------------
  // H. caca -> d0_caca (Task524..527, ONLY when include_caca == true)
  //    d0_caca = sum_{c1,a2,c3,a4} v2(c1,a2,c3,a4)*(16*L(c1,a2,c3,a4) + 4*L(c1,a4,c3,a2))
  // -----------------------------------------------------------------
  if (include_caca && ncblk > 0 && nvblk > 0) {
    struct CacaJob { size_t ic1; size_t ic3; size_t ia2; size_t ia4; };
    std::vector<CacaJob> jobs;
    jobs.reserve(ncblk * ncblk * (nvblk * (nvblk + 1) / 2));
    for (size_t ic3 = 0; ic3 < ncblk; ++ic3)
      for (size_t ic1 = 0; ic1 < ncblk; ++ic1)
        for (size_t ia4 = 0; ia4 < nvblk; ++ia4)
          for (size_t ia2 = 0; ia2 <= ia4; ++ia2)
            jobs.push_back(CacaJob{ic1, ic3, ia2, ia4});
    const size_t nj = jobs.size();
    const int nthr = (nth > 1 && nj >= 4) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), nj)) : 1;
    std::vector<double> loc_s(static_cast<size_t>(nthr), 0.0);
#ifdef _OPENMP
    #pragma omp parallel num_threads(nthr) proc_bind(close) if (nthr > 1)
#endif
    {
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#else
      const int tid = 0;
#endif
      double acc = 0.0;
      std::vector<double> L12, L21, V12, V21;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t ji = 0; ji < nj; ++ji) {
        const Index& bc1 = cblocks[jobs[ji].ic1];
        const Index& ba2 = vblocks[jobs[ji].ia2];
        const Index& bc3 = cblocks[jobs[ji].ic3];
        const Index& ba4 = vblocks[jobs[ji].ia4];
        const size_t nc1 = bc1.size(), na2 = ba2.size(), nc3 = bc3.size(), na4 = ba4.size();
        const size_t sz = nc1 * na2 * nc3 * na4;
        const bool same_a = (jobs[ji].ia2 == jobs[ji].ia4);
        L12.resize(sz);
        V12.resize(sz);
        lv.read_4d(bc1, ba2, bc3, ba4, L12.data());
        vv.read_4d(bc1, ba2, bc3, ba4, V12.data());
        if (!same_a) {
          L21.resize(sz);
          V21.resize(sz);
          lv.read_4d(bc1, ba4, bc3, ba2, L21.data());
          vv.read_4d(bc1, ba4, bc3, ba2, V21.data());
        }
        const double* const l21p = same_a ? L12.data() : L21.data();
        double s_dir = 0.0, s_ex = 0.0;
        for (size_t j4 = 0; j4 < na4; ++j4)
          for (size_t j3 = 0; j3 < nc3; ++j3)
            for (size_t j2 = 0; j2 < na2; ++j2) {
              const size_t o12 = nc1 * (j2 + na2 * (j3 + nc3 * j4));
              const size_t o21 = nc1 * (j4 + na4 * (j3 + nc3 * j2));
              for (size_t j1 = 0; j1 < nc1; ++j1) {
                s_dir += V12[o12 + j1] * L12[o12 + j1];
                s_ex  += V12[o12 + j1] * l21p[o21 + j1];
              }
            }
        acc += 16.0 * s_dir + 4.0 * s_ex;
        if (!same_a) {
          double s_dir2 = 0.0, s_ex2 = 0.0;
          for (size_t j2 = 0; j2 < na2; ++j2)
            for (size_t j3 = 0; j3 < nc3; ++j3)
              for (size_t j4 = 0; j4 < na4; ++j4) {
                const size_t o21 = nc1 * (j4 + na4 * (j3 + nc3 * j2));
                const size_t o12 = nc1 * (j2 + na2 * (j3 + nc3 * j4));
                for (size_t j1 = 0; j1 < nc1; ++j1) {
                  s_dir2 += V21[o21 + j1] * L21[o21 + j1];
                  s_ex2  += V21[o21 + j1] * L12[o12 + j1];
                }
              }
          acc += 16.0 * s_dir2 + 4.0 * s_ex2;
        }
      }
      loc_s[static_cast<size_t>(tid)] = acc;
    }
    for (int t = 0; t < nthr; ++t) d0_caca += loc_s[static_cast<size_t>(t)];
  }

  out.d0 = d0_off + d0_caca;
  if (d0_offdiag_out) *d0_offdiag_out = d0_off;
}

// =========================================================================
// 4. Direct BLAS-3 deci2q (Task472..495), zero temp RMAWindows
//    Evaluates deci2q(t2, l2_a + alpha * l2_b, e0) directly into flat out.
// =========================================================================
inline void eval_deci2_fast(
    const Tensor_<double>& t2,
    const Tensor_<double>& l2_a,
    const double alpha,
    const Tensor_<double>* l2_b,
    const double e0,
    const IndexRange& closed,
    const IndexRange& active,
    const IndexRange& virt,
    const bool include_caca,
    detail::FlatDeci3& out) {
  const size_t nact = static_cast<size_t>(active.size());
  const size_t n2 = nact * nact, n3 = n2 * nact, n4 = n2 * n2, n6 = n3 * n3;
  out.d0 = 0.0;
  out.d1.assign(n2, 0.0);
  out.d2.assign(n4, 0.0);
  out.d3.assign(n6, 0.0);
  if (nact == 0 || e0 == 0.0) return;

  const impl::LinearTensorView lv(l2_a, alpha, l2_b);
  const impl::LinearTensorView tv(t2);
  const size_t a_off = active.front().offset();
  const int nth = ::bagel::thread_budget::worker_threads();

  const auto& cblocks = closed.range();
  const auto& ablocks = active.range();
  const auto& vblocks = virt.range();
  const size_t ncblk = cblocks.size();
  const size_t nvblk = vblocks.size();

  // -----------------------------------------------------------------
  // A. cxcx -> I703(x1,x0,x3,x2) -> G111 (Task472/473)
  // -----------------------------------------------------------------
  if (ncblk > 0) {
    std::vector<double> I703(n4, 0.0);
    const size_t ncc = ncblk * ncblk;
    const int nthr = (nth > 1 && ncc >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), ncc)) : 1;
    std::vector<std::vector<double>> loc_I(static_cast<size_t>(nthr), std::vector<double>(n4, 0.0));
#ifdef _OPENMP
    #pragma omp parallel num_threads(nthr) proc_bind(close) if (nthr > 1)
#endif
    {
      ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(nthr > 1 ? 1 : nth);
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#else
      const int tid = 0;
#endif
      double* const iloc = loc_I[static_cast<size_t>(tid)].data();
      std::vector<double> Tp, Lp, Gc;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t idx = 0; idx < ncc; ++idx) {
        const Index& bc1 = cblocks[idx % ncblk];
        const Index& bc2 = cblocks[idx / ncblk];
        const size_t nc1 = bc1.size(), nc2 = bc2.size(), ncc_s = nc1 * nc2;
        Tp.assign(ncc_s * n2, 0.0);
        Lp.assign(ncc_s * n2, 0.0);
        const double alp = lv.alpha;
        for (const auto& bx2 : ablocks) {
          const size_t o2 = bx2.offset() - a_off, n2b = bx2.size();
          for (const auto& bx3 : ablocks) {
            const size_t o3 = bx3.offset() - a_off, n3b = bx3.size();
            {
              const double* pa = nullptr;
              const double* pb = nullptr;
              size_t sz = 0;
              if (tv.get_ptrs_4d(bc1, bx3, bc2, bx2, pa, pb, sz)) {
                for (size_t j2 = 0; j2 < n2b; ++j2)
                  for (size_t jc2 = 0; jc2 < nc2; ++jc2)
                    for (size_t j3 = 0; j3 < n3b; ++j3) {
                      const size_t soff = nc1 * (j3 + n3b * (jc2 + nc2 * j2));
                      std::copy_n(pa + soff, nc1, Tp.data() + nc1 * jc2 + ncc_s * ((o3 + j3) + nact * (o2 + j2)));
                    }
              }
            }
            {
              const double* pa = nullptr;
              const double* pb = nullptr;
              size_t sz = 0;
              if (lv.get_ptrs_4d(bc1, bx3, bc2, bx2, pa, pb, sz)) {
                for (size_t j2 = 0; j2 < n2b; ++j2)
                  for (size_t jc2 = 0; jc2 < nc2; ++jc2)
                    for (size_t j3 = 0; j3 < n3b; ++j3) {
                      const size_t soff = nc1 * (j3 + n3b * (jc2 + nc2 * j2));
                      double* const dp = Lp.data() + nc1 * jc2 + ncc_s * ((o3 + j3) + nact * (o2 + j2));
                      if (pa && pb) {
                        for (size_t jc1 = 0; jc1 < nc1; ++jc1) dp[jc1] = pa[soff + jc1] + alp * pb[soff + jc1];
                      } else if (pa) {
                        std::copy_n(pa + soff, nc1, dp);
                      } else {
                        for (size_t jc1 = 0; jc1 < nc1; ++jc1) dp[jc1] = alp * pb[soff + jc1];
                      }
                    }
              }
            }
          }
        }
        Gc.assign(n4, 0.0);
        impl::blas_dgemm("T", "N", n2, n2, ncc_s, -2.0 * e0, Tp.data(), ncc_s, Lp.data(), ncc_s, 0.0, Gc.data(), n2);
        for (size_t x1 = 0; x1 < nact; ++x1)
          for (size_t x0 = 0; x0 < nact; ++x0) {
            const double* const gc = Gc.data() + n2 * (x0 + nact * x1);
            for (size_t x2 = 0; x2 < nact; ++x2)
              for (size_t x3 = 0; x3 < nact; ++x3)
                iloc[x1 + nact * (x0 + nact * (x3 + nact * x2))] += gc[x3 + nact * x2];
          }
      }
    }
    for (int t = 0; t < nthr; ++t)
      for (size_t i = 0; i < n4; ++i) I703[i] += loc_I[static_cast<size_t>(t)][i];
    impl::scatter_G111(I703.data(), nact, out.d0, out.d1.data(), out.d2.data());
  }

  // -----------------------------------------------------------------
  // B. xxcx -> I706(x2,x1,x0,x5,x4,x3) -> G116 (Task474/475)
  // -----------------------------------------------------------------
  if (ncblk > 0) {
    std::vector<double> I706(n6, 0.0);
    std::vector<double> L_c_210, T_c_543;
    for (size_t ic = 0; ic < ncblk; ++ic) {
      const Index& bc = cblocks[ic];
      const size_t nc = bc.size();
      L_c_210.assign(nc * n3, 0.0);
      T_c_543.assign(nc * n3, 0.0);
      const double alp = lv.alpha;
      for (const auto& bx2 : ablocks) {
        const size_t o2 = bx2.offset() - a_off, n2b = bx2.size();
        for (const auto& bx1 : ablocks) {
          const size_t o1 = bx1.offset() - a_off, n1b = bx1.size();
          for (const auto& bx0 : ablocks) {
            const size_t o0 = bx0.offset() - a_off, n0b = bx0.size();
            {
              const double* pa = nullptr;
              const double* pb = nullptr;
              size_t sz = 0;
              if (lv.get_ptrs_4d(bx0, bx1, bc, bx2, pa, pb, sz)) {
                for (size_t j2 = 0; j2 < n2b; ++j2)
                  for (size_t jc = 0; jc < nc; ++jc)
                    for (size_t j1 = 0; j1 < n1b; ++j1) {
                      const size_t soff = n0b * (j1 + n1b * (jc + nc * j2));
                      if (pa && pb) {
                        for (size_t j0 = 0; j0 < n0b; ++j0)
                          L_c_210[jc + nc * ((o2 + j2) + nact * ((o1 + j1) + nact * (o0 + j0)))] =
                              pa[soff + j0] + alp * pb[soff + j0];
                      } else if (pa) {
                        for (size_t j0 = 0; j0 < n0b; ++j0)
                          L_c_210[jc + nc * ((o2 + j2) + nact * ((o1 + j1) + nact * (o0 + j0)))] = pa[soff + j0];
                      } else {
                        for (size_t j0 = 0; j0 < n0b; ++j0)
                          L_c_210[jc + nc * ((o2 + j2) + nact * ((o1 + j1) + nact * (o0 + j0)))] = alp * pb[soff + j0];
                      }
                    }
              }
            }
            {
              const double* pa = nullptr;
              const double* pb = nullptr;
              size_t sz = 0;
              if (tv.get_ptrs_4d(bx0, bx1, bc, bx2, pa, pb, sz)) {
                for (size_t j2 = 0; j2 < n2b; ++j2)
                  for (size_t jc = 0; jc < nc; ++jc)
                    for (size_t j1 = 0; j1 < n1b; ++j1) {
                      const size_t soff = n0b * (j1 + n1b * (jc + nc * j2));
                      for (size_t j0 = 0; j0 < n0b; ++j0)
                        T_c_543[jc + nc * ((o0 + j0) + nact * ((o1 + j1) + nact * (o2 + j2)))] = pa[soff + j0];
                    }
              }
            }
          }
        }
      }
      impl::blas_dgemm("T", "N", n3, n3, nc, -e0, L_c_210.data(), nc, T_c_543.data(), nc, 1.0, I706.data(), n3);
    }
    impl::scatter_G116(I706.data(), nact, out.d1.data(), out.d2.data(), out.d3.data());
  }

  // -----------------------------------------------------------------
  // C. caxc -> I709(x0, x1) -> G126 (Task476/477/478), FUSED unordered (ic3 <= ic1, ia2)
  //    I709(x0, x1) = e0 * sum (L(c3,a2,c1,x0) - 2*L(c1,a2,c3,x0)) * T(c1,a2,c3,x1)
  // -----------------------------------------------------------------
  if (ncblk > 0 && nvblk > 0) {
    struct CaxcJob { size_t ic3; size_t ic1; size_t ia2; };
    std::vector<CaxcJob> jobs;
    jobs.reserve((ncblk * (ncblk + 1) / 2) * nvblk);
    for (size_t ia2 = 0; ia2 < nvblk; ++ia2)
      for (size_t ic1 = 0; ic1 < ncblk; ++ic1)
        for (size_t ic3 = 0; ic3 <= ic1; ++ic3)
          jobs.push_back(CaxcJob{ic3, ic1, ia2});
    const size_t nj = jobs.size();
    const int nthr = (nth > 1 && nj >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), nj)) : 1;
    std::vector<std::vector<double>> loc_709(static_cast<size_t>(nthr), std::vector<double>(n2, 0.0));
#ifdef _OPENMP
    #pragma omp parallel num_threads(nthr) proc_bind(close) if (nthr > 1)
#endif
    {
      ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(nthr > 1 ? 1 : nth);
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#else
      const int tid = 0;
#endif
      double* const iloc = loc_709[static_cast<size_t>(tid)].data();
      std::vector<double> L12, L21, T12, T21, Lhat;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t ji = 0; ji < nj; ++ji) {
        const Index& bc3 = cblocks[jobs[ji].ic3];
        const Index& bc1 = cblocks[jobs[ji].ic1];
        const Index& ba2 = vblocks[jobs[ji].ia2];
        const size_t nc3 = bc3.size(), nc1 = bc1.size(), na2 = ba2.size();
        const size_t K = nc3 * na2 * nc1;
        const bool same_c = (jobs[ji].ic3 == jobs[ji].ic1);

        L12.resize(K * nact);
        T12.resize(K * nact);
        impl::gather_x3(lv, bc3, ba2, bc1, active, nact, L12.data());
        impl::gather_x3(tv, bc3, ba2, bc1, active, nact, T12.data());
        if (!same_c) {
          L21.resize(K * nact);
          T21.resize(K * nact);
          impl::gather_x3(lv, bc1, ba2, bc3, active, nact, L21.data());
          impl::gather_x3(tv, bc1, ba2, bc3, active, nact, T21.data());
        }
        const double* const l21p = same_c ? L12.data() : L21.data();
        Lhat.resize(K * nact);
        // For (bc3, ba2, bc1): T12(c3,a2,c1,x1) * (L21(c1,a2,c3,x0) - 2*L12(c3,a2,c1,x0))
        for (size_t x0 = 0; x0 < nact; ++x0)
          for (size_t jc1 = 0; jc1 < nc1; ++jc1)
            for (size_t ja2 = 0; ja2 < na2; ++ja2)
              for (size_t jc3 = 0; jc3 < nc3; ++jc3) {
                const double a = l21p[jc1 + nc1 * (ja2 + na2 * (jc3 + nc3 * x0))];
                const double b = L12[jc3 + nc3 * (ja2 + na2 * (jc1 + nc1 * x0))];
                Lhat[jc3 + nc3 * (ja2 + na2 * (jc1 + nc1 * x0))] = a - 2.0 * b;
              }
        impl::blas_dgemm("T", "N", nact, nact, K, e0, Lhat.data(), K, T12.data(), K, 1.0, iloc, nact);
        if (!same_c) {
          for (size_t x0 = 0; x0 < nact; ++x0)
            for (size_t jc3 = 0; jc3 < nc3; ++jc3)
              for (size_t ja2 = 0; ja2 < na2; ++ja2)
                for (size_t jc1 = 0; jc1 < nc1; ++jc1) {
                  const double a = L12[jc3 + nc3 * (ja2 + na2 * (jc1 + nc1 * x0))];
                  const double b = L21[jc1 + nc1 * (ja2 + na2 * (jc3 + nc3 * x0))];
                  Lhat[jc1 + nc1 * (ja2 + na2 * (jc3 + nc3 * x0))] = a - 2.0 * b;
                }
          impl::blas_dgemm("T", "N", nact, nact, K, e0, Lhat.data(), K, T21.data(), K, 1.0, iloc, nact);
        }
      }
    }
    std::vector<double> I709(n2, 0.0);
    for (int t = 0; t < nthr; ++t)
      for (size_t i = 0; i < n2; ++i) I709[i] += loc_709[static_cast<size_t>(t)][i];
    impl::scatter_G126(I709.data(), nact, out.d0, out.d1.data());
  }

  // -----------------------------------------------------------------
  // D. (ic, ia) FUSED: I715 (Task480 -> G142) & I718 (Task482/483/484 -> G145)
  // -----------------------------------------------------------------
  if (ncblk > 0 && nvblk > 0) {
    const size_t nca_blk = ncblk * nvblk;
    const int nthr = (nth > 1 && nca_blk >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), nca_blk)) : 1;
    std::vector<std::vector<double>> loc_715(static_cast<size_t>(nthr), std::vector<double>(n4, 0.0));
    std::vector<std::vector<double>> loc_718(static_cast<size_t>(nthr), std::vector<double>(n4, 0.0));
#ifdef _OPENMP
    #pragma omp parallel num_threads(nthr) proc_bind(close) if (nthr > 1)
#endif
    {
      ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(nthr > 1 ? 1 : nth);
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#else
      const int tid = 0;
#endif
      double* const p715 = loc_715[static_cast<size_t>(tid)].data();
      double* const p718 = loc_718[static_cast<size_t>(tid)].data();
      std::vector<double> L_caxx, L_xacx, T_caxx, T_xacx, L_comb, Gc;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t idx = 0; idx < nca_blk; ++idx) {
        const Index& bc = cblocks[idx % ncblk];
        const Index& ba = vblocks[idx / ncblk];
        const size_t nc = bc.size(), na = ba.size(), nca = nc * na;
        L_caxx.assign(nca * n2, 0.0);
        L_xacx.assign(nca * n2, 0.0);
        T_caxx.assign(nca * n2, 0.0);
        T_xacx.assign(nca * n2, 0.0);
        const double alp = lv.alpha;
        for (const auto& bx2 : ablocks) {
          const size_t o2 = bx2.offset() - a_off, n2b = bx2.size();
          for (const auto& bx3 : ablocks) {
            const size_t o3 = bx3.offset() - a_off, n3b = bx3.size();
            {
              const double* pa = nullptr;
              const double* pb = nullptr;
              size_t sz = 0;
              if (lv.get_ptrs_4d(bc, ba, bx3, bx2, pa, pb, sz)) {
                for (size_t j2 = 0; j2 < n2b; ++j2)
                  for (size_t j3 = 0; j3 < n3b; ++j3) {
                    const size_t soff = nca * (j3 + n3b * j2);
                    double* const dp = L_caxx.data() + nca * ((o3 + j3) + nact * (o2 + j2));
                    if (pa && pb) {
                      for (size_t k = 0; k < nca; ++k) dp[k] = pa[soff + k] + alp * pb[soff + k];
                    } else if (pa) {
                      std::copy_n(pa + soff, nca, dp);
                    } else {
                      for (size_t k = 0; k < nca; ++k) dp[k] = alp * pb[soff + k];
                    }
                  }
              }
            }
            {
              const double* pa = nullptr;
              const double* pb = nullptr;
              size_t sz = 0;
              if (tv.get_ptrs_4d(bc, ba, bx3, bx2, pa, pb, sz)) {
                for (size_t j2 = 0; j2 < n2b; ++j2)
                  for (size_t j3 = 0; j3 < n3b; ++j3) {
                    const size_t soff = nca * (j3 + n3b * j2);
                    std::copy_n(pa + soff, nca, T_caxx.data() + nca * ((o3 + j3) + nact * (o2 + j2)));
                  }
              }
            }
            {
              const double* pa = nullptr;
              const double* pb = nullptr;
              size_t sz = 0;
              if (lv.get_ptrs_4d(bx3, ba, bc, bx2, pa, pb, sz)) {
                for (size_t j2 = 0; j2 < n2b; ++j2)
                  for (size_t jc = 0; jc < nc; ++jc)
                    for (size_t ja = 0; ja < na; ++ja) {
                      const size_t soff = n3b * (ja + na * (jc + nc * j2));
                      const size_t k = jc + nc * ja;
                      if (pa && pb) {
                        for (size_t j3 = 0; j3 < n3b; ++j3)
                          L_xacx[k + nca * ((o3 + j3) + nact * (o2 + j2))] = pa[soff + j3] + alp * pb[soff + j3];
                      } else if (pa) {
                        for (size_t j3 = 0; j3 < n3b; ++j3)
                          L_xacx[k + nca * ((o3 + j3) + nact * (o2 + j2))] = pa[soff + j3];
                      } else {
                        for (size_t j3 = 0; j3 < n3b; ++j3)
                          L_xacx[k + nca * ((o3 + j3) + nact * (o2 + j2))] = alp * pb[soff + j3];
                      }
                    }
              }
            }
            {
              const double* pa = nullptr;
              const double* pb = nullptr;
              size_t sz = 0;
              if (tv.get_ptrs_4d(bx3, ba, bc, bx2, pa, pb, sz)) {
                for (size_t j2 = 0; j2 < n2b; ++j2)
                  for (size_t jc = 0; jc < nc; ++jc)
                    for (size_t ja = 0; ja < na; ++ja) {
                      const size_t soff = n3b * (ja + na * (jc + nc * j2));
                      const size_t k = jc + nc * ja;
                      for (size_t j3 = 0; j3 < n3b; ++j3)
                        T_xacx[k + nca * ((o3 + j3) + nact * (o2 + j2))] = pa[soff + j3];
                    }
              }
            }
          }
        }
        Gc.resize(n4);
        auto accum_to_1032 = [nact, n2](const std::vector<double>& G, double* const dst) {
          for (size_t x1 = 0; x1 < nact; ++x1)
            for (size_t x0 = 0; x0 < nact; ++x0) {
              const double* const gc = G.data() + n2 * (x0 + nact * x1);
              for (size_t x2 = 0; x2 < nact; ++x2)
                for (size_t x3 = 0; x3 < nact; ++x3)
                  dst[x1 + nact * (x0 + nact * (x3 + nact * x2))] += gc[x3 + nact * x2];
            }
        };
        // I715: -e0 * T_xacx^T * L_xacx
        impl::blas_dgemm("T", "N", n2, n2, nca, -e0, T_xacx.data(), nca, L_xacx.data(), nca, 0.0, Gc.data(), n2);
        accum_to_1032(Gc, p715);

        // I718: e0 * T_caxx^T * (L_xacx - 2*L_caxx) + e0 * T_xacx^T * L_caxx
        L_comb.resize(nca * n2);
        for (size_t i = 0; i < nca * n2; ++i) L_comb[i] = L_xacx[i] - 2.0 * L_caxx[i];
        impl::blas_dgemm("T", "N", n2, n2, nca, e0, T_caxx.data(), nca, L_comb.data(), nca, 0.0, Gc.data(), n2);
        impl::blas_dgemm("T", "N", n2, n2, nca, e0, T_xacx.data(), nca, L_caxx.data(), nca, 1.0, Gc.data(), n2);
        accum_to_1032(Gc, p718);
      }
    }
    std::vector<double> I715(n4, 0.0), I718(n4, 0.0);
    for (int t = 0; t < nthr; ++t) {
      const size_t tu = static_cast<size_t>(t);
      for (size_t i = 0; i < n4; ++i) {
        I715[i] += loc_715[tu][i];
        I718[i] += loc_718[tu][i];
      }
    }
    impl::scatter_G142(I715.data(), nact, out.d1.data(), out.d2.data());
    impl::scatter_G145(I718.data(), nact, out.d1.data(), out.d2.data());
  }

  // -----------------------------------------------------------------
  // E. xaxx -> I727(x2,x1,x0,x5,x4,x3) -> G169 (Task485/486)
  // -----------------------------------------------------------------
  if (nvblk > 0) {
    std::vector<double> I727(n6, 0.0);
    std::vector<double> L_a_210, T_a_543;
    for (size_t ia = 0; ia < nvblk; ++ia) {
      const Index& ba = vblocks[ia];
      const size_t na = ba.size();
      L_a_210.assign(na * n3, 0.0);
      T_a_543.assign(na * n3, 0.0);
      const double alp = lv.alpha;
      for (const auto& bx2 : ablocks) {
        const size_t o2 = bx2.offset() - a_off, n2b = bx2.size();
        for (const auto& bx1 : ablocks) {
          const size_t o1 = bx1.offset() - a_off, n1b = bx1.size();
          for (const auto& bx0 : ablocks) {
            const size_t o0 = bx0.offset() - a_off, n0b = bx0.size();
            {
              const double* pa = nullptr;
              const double* pb = nullptr;
              size_t sz = 0;
              if (lv.get_ptrs_4d(bx0, ba, bx1, bx2, pa, pb, sz)) {
                for (size_t j2 = 0; j2 < n2b; ++j2)
                  for (size_t j1 = 0; j1 < n1b; ++j1)
                    for (size_t ja = 0; ja < na; ++ja) {
                      const size_t soff = n0b * (ja + na * (j1 + n1b * j2));
                      if (pa && pb) {
                        for (size_t j0 = 0; j0 < n0b; ++j0)
                          L_a_210[ja + na * ((o2 + j2) + nact * ((o1 + j1) + nact * (o0 + j0)))] =
                              pa[soff + j0] + alp * pb[soff + j0];
                      } else if (pa) {
                        for (size_t j0 = 0; j0 < n0b; ++j0)
                          L_a_210[ja + na * ((o2 + j2) + nact * ((o1 + j1) + nact * (o0 + j0)))] = pa[soff + j0];
                      } else {
                        for (size_t j0 = 0; j0 < n0b; ++j0)
                          L_a_210[ja + na * ((o2 + j2) + nact * ((o1 + j1) + nact * (o0 + j0)))] = alp * pb[soff + j0];
                      }
                    }
              }
            }
            {
              const double* pa = nullptr;
              const double* pb = nullptr;
              size_t sz = 0;
              if (tv.get_ptrs_4d(bx0, ba, bx1, bx2, pa, pb, sz)) {
                for (size_t j2 = 0; j2 < n2b; ++j2)
                  for (size_t j1 = 0; j1 < n1b; ++j1)
                    for (size_t ja = 0; ja < na; ++ja) {
                      const size_t soff = n0b * (ja + na * (j1 + n1b * j2));
                      for (size_t j0 = 0; j0 < n0b; ++j0)
                        T_a_543[ja + na * ((o0 + j0) + nact * ((o1 + j1) + nact * (o2 + j2)))] = pa[soff + j0];
                    }
              }
            }
          }
        }
      }
      impl::blas_dgemm("T", "N", n3, n3, na, -e0, L_a_210.data(), na, T_a_543.data(), na, 1.0, I727.data(), n3);
    }
    impl::scatter_G169(I727.data(), nact, out.d2.data(), out.d3.data());
  }

  // -----------------------------------------------------------------
  // F. xaca -> I736(x0, x1) -> G148 (Task491/492/493), FUSED unordered (ic2, ia3 <= ia1)
  //    I736(x0, x1) = e0 * sum L(x0,a1,c2,a3) * (T(x1,a3,c2,a1) - 2*T(x1,a1,c2,a3))
  // -----------------------------------------------------------------
  if (ncblk > 0 && nvblk > 0) {
    struct XacaJob { size_t ic2; size_t ia3; size_t ia1; };
    std::vector<XacaJob> jobs;
    jobs.reserve(ncblk * (nvblk * (nvblk + 1) / 2));
    for (size_t ia1 = 0; ia1 < nvblk; ++ia1)
      for (size_t ia3 = 0; ia3 <= ia1; ++ia3)
        for (size_t ic2 = 0; ic2 < ncblk; ++ic2)
          jobs.push_back(XacaJob{ic2, ia3, ia1});
    const size_t nj = jobs.size();
    const int nthr = (nth > 1 && nj >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), nj)) : 1;
    std::vector<std::vector<double>> loc_736(static_cast<size_t>(nthr), std::vector<double>(n2, 0.0));
#ifdef _OPENMP
    #pragma omp parallel num_threads(nthr) proc_bind(close) if (nthr > 1)
#endif
    {
      ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(nthr > 1 ? 1 : nth);
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#else
      const int tid = 0;
#endif
      double* const iloc = loc_736[static_cast<size_t>(tid)].data();
      std::vector<double> L12, L21, T12, T21, That;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t ji = 0; ji < nj; ++ji) {
        const Index& bc2 = cblocks[jobs[ji].ic2];
        const Index& ba3 = vblocks[jobs[ji].ia3];
        const Index& ba1 = vblocks[jobs[ji].ia1];
        const size_t nc2 = bc2.size(), na3 = ba3.size(), na1 = ba1.size();
        const size_t K = na3 * nc2 * na1;
        const bool same_a = (jobs[ji].ia3 == jobs[ji].ia1);

        L12.resize(nact * K);
        T12.resize(nact * K);
        impl::gather_x0(lv, active, nact, ba3, bc2, ba1, L12.data());
        impl::gather_x0(tv, active, nact, ba3, bc2, ba1, T12.data());
        if (!same_a) {
          L21.resize(nact * K);
          T21.resize(nact * K);
          impl::gather_x0(lv, active, nact, ba1, bc2, ba3, L21.data());
          impl::gather_x0(tv, active, nact, ba1, bc2, ba3, T21.data());
        }
        const double* const t21p = same_a ? T12.data() : T21.data();
        That.resize(nact * K);
        for (size_t ja1 = 0; ja1 < na1; ++ja1)
          for (size_t jc2 = 0; jc2 < nc2; ++jc2)
            for (size_t ja3 = 0; ja3 < na3; ++ja3) {
              const double* const p1 = t21p       + nact * (ja1 + na1 * (jc2 + nc2 * ja3));
              const double* const p2 = T12.data() + nact * (ja3 + na3 * (jc2 + nc2 * ja1));
              double* const dst = That.data()     + nact * (ja3 + na3 * (jc2 + nc2 * ja1));
              for (size_t x = 0; x < nact; ++x) dst[x] = p1[x] - 2.0 * p2[x];
            }
        impl::blas_dgemm("N", "T", nact, nact, K, e0, L12.data(), nact, That.data(), nact, 1.0, iloc, nact);
        if (!same_a) {
          for (size_t ja3 = 0; ja3 < na3; ++ja3)
            for (size_t jc2 = 0; jc2 < nc2; ++jc2)
              for (size_t ja1 = 0; ja1 < na1; ++ja1) {
                const double* const p1 = T12.data() + nact * (ja3 + na3 * (jc2 + nc2 * ja1));
                const double* const p2 = T21.data() + nact * (ja1 + na1 * (jc2 + nc2 * ja3));
                double* const dst = That.data()     + nact * (ja1 + na1 * (jc2 + nc2 * ja3));
                for (size_t x = 0; x < nact; ++x) dst[x] = p1[x] - 2.0 * p2[x];
              }
          impl::blas_dgemm("N", "T", nact, nact, K, e0, L21.data(), nact, That.data(), nact, 1.0, iloc, nact);
        }
      }
    }
    std::vector<double> I736(n2, 0.0);
    for (int t = 0; t < nthr; ++t)
      for (size_t i = 0; i < n2; ++i) I736[i] += loc_736[static_cast<size_t>(t)][i];
    impl::scatter_G148(I736.data(), nact, out.d1.data());
  }

  // -----------------------------------------------------------------
  // G. xaxa -> I742(x1,x0,x3,x2) -> G170 (Task494/495)
  // -----------------------------------------------------------------
  if (nvblk > 0) {
    const size_t nvv = nvblk * nvblk;
    const int nthr = (nth > 1 && nvv >= 2) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), nvv)) : 1;
    std::vector<std::vector<double>> loc_742(static_cast<size_t>(nthr), std::vector<double>(n4, 0.0));
#ifdef _OPENMP
    #pragma omp parallel num_threads(nthr) proc_bind(close) if (nthr > 1)
#endif
    {
      ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(nthr > 1 ? 1 : nth);
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#else
      const int tid = 0;
#endif
      double* const iloc = loc_742[static_cast<size_t>(tid)].data();
      std::vector<double> Tp, Lp, Gc;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t idx = 0; idx < nvv; ++idx) {
        const Index& ba1 = vblocks[idx % nvblk];
        const Index& ba2 = vblocks[idx / nvblk];
        const size_t na1 = ba1.size(), na2 = ba2.size(), naa = na1 * na2;
        Tp.assign(naa * n2, 0.0);
        Lp.assign(naa * n2, 0.0);
        const double alp = lv.alpha;
        for (const auto& bx2 : ablocks) {
          const size_t o2 = bx2.offset() - a_off, n2b = bx2.size();
          for (const auto& bx3 : ablocks) {
            const size_t o3 = bx3.offset() - a_off, n3b = bx3.size();
            {
              const double* pa = nullptr;
              const double* pb = nullptr;
              size_t sz = 0;
              if (tv.get_ptrs_4d(bx3, ba1, bx2, ba2, pa, pb, sz)) {
                for (size_t ja2 = 0; ja2 < na2; ++ja2)
                  for (size_t j2 = 0; j2 < n2b; ++j2)
                    for (size_t ja1 = 0; ja1 < na1; ++ja1) {
                      const size_t soff = n3b * (ja1 + na1 * (j2 + n2b * ja2));
                      const size_t k = ja1 + na1 * ja2;
                      for (size_t j3 = 0; j3 < n3b; ++j3)
                        Tp[k + naa * ((o3 + j3) + nact * (o2 + j2))] = pa[soff + j3];
                    }
              }
            }
            {
              const double* pa = nullptr;
              const double* pb = nullptr;
              size_t sz = 0;
              if (lv.get_ptrs_4d(bx3, ba1, bx2, ba2, pa, pb, sz)) {
                for (size_t ja2 = 0; ja2 < na2; ++ja2)
                  for (size_t j2 = 0; j2 < n2b; ++j2)
                    for (size_t ja1 = 0; ja1 < na1; ++ja1) {
                      const size_t soff = n3b * (ja1 + na1 * (j2 + n2b * ja2));
                      const size_t k = ja1 + na1 * ja2;
                      if (pa && pb) {
                        for (size_t j3 = 0; j3 < n3b; ++j3)
                          Lp[k + naa * ((o3 + j3) + nact * (o2 + j2))] = pa[soff + j3] + alp * pb[soff + j3];
                      } else if (pa) {
                        for (size_t j3 = 0; j3 < n3b; ++j3)
                          Lp[k + naa * ((o3 + j3) + nact * (o2 + j2))] = pa[soff + j3];
                      } else {
                        for (size_t j3 = 0; j3 < n3b; ++j3)
                          Lp[k + naa * ((o3 + j3) + nact * (o2 + j2))] = alp * pb[soff + j3];
                      }
                    }
              }
            }
          }
        }
        Gc.assign(n4, 0.0);
        impl::blas_dgemm("T", "N", n2, n2, naa, -2.0 * e0, Tp.data(), naa, Lp.data(), naa, 0.0, Gc.data(), n2);
        for (size_t x1 = 0; x1 < nact; ++x1)
          for (size_t x0 = 0; x0 < nact; ++x0) {
            const double* const gc = Gc.data() + n2 * (x0 + nact * x1);
            for (size_t x2 = 0; x2 < nact; ++x2)
              for (size_t x3 = 0; x3 < nact; ++x3)
                iloc[x1 + nact * (x0 + nact * (x3 + nact * x2))] += gc[x3 + nact * x2];
          }
      }
    }
    std::vector<double> I742(n4, 0.0);
    for (int t = 0; t < nthr; ++t)
      for (size_t i = 0; i < n4; ++i) I742[i] += loc_742[static_cast<size_t>(t)][i];
    impl::scatter_G170(I742.data(), nact, out.d2.data());
  }

  // -----------------------------------------------------------------
  // H. caca -> d0 (Task487..490, ONLY when include_caca == true)
  //    d0 += e0 * sum_{c1,a2,c3,a4} T(c1,a2,c3,a4)*(64*L(c1,a2,c3,a4) + 16*L(c1,a4,c3,a2))
  // -----------------------------------------------------------------
  if (include_caca && ncblk > 0 && nvblk > 0) {
    struct CacaJob { size_t ic1; size_t ic3; size_t ia2; size_t ia4; };
    std::vector<CacaJob> jobs;
    jobs.reserve(ncblk * ncblk * (nvblk * (nvblk + 1) / 2));
    for (size_t ic3 = 0; ic3 < ncblk; ++ic3)
      for (size_t ic1 = 0; ic1 < ncblk; ++ic1)
        for (size_t ia4 = 0; ia4 < nvblk; ++ia4)
          for (size_t ia2 = 0; ia2 <= ia4; ++ia2)
            jobs.push_back(CacaJob{ic1, ic3, ia2, ia4});
    const size_t nj = jobs.size();
    const int nthr = (nth > 1 && nj >= 4) ? static_cast<int>(std::min<size_t>(static_cast<size_t>(nth), nj)) : 1;
    std::vector<double> loc_s(static_cast<size_t>(nthr), 0.0);
#ifdef _OPENMP
    #pragma omp parallel num_threads(nthr) proc_bind(close) if (nthr > 1)
#endif
    {
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#else
      const int tid = 0;
#endif
      double acc = 0.0;
      std::vector<double> L12, L21, T12, T21;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t ji = 0; ji < nj; ++ji) {
        const Index& bc1 = cblocks[jobs[ji].ic1];
        const Index& ba2 = vblocks[jobs[ji].ia2];
        const Index& bc3 = cblocks[jobs[ji].ic3];
        const Index& ba4 = vblocks[jobs[ji].ia4];
        const size_t nc1 = bc1.size(), na2 = ba2.size(), nc3 = bc3.size(), na4 = ba4.size();
        const size_t sz = nc1 * na2 * nc3 * na4;
        const bool same_a = (jobs[ji].ia2 == jobs[ji].ia4);
        L12.resize(sz);
        T12.resize(sz);
        lv.read_4d(bc1, ba2, bc3, ba4, L12.data());
        tv.read_4d(bc1, ba2, bc3, ba4, T12.data());
        if (!same_a) {
          L21.resize(sz);
          T21.resize(sz);
          lv.read_4d(bc1, ba4, bc3, ba2, L21.data());
          tv.read_4d(bc1, ba4, bc3, ba2, T21.data());
        }
        const double* const l21p = same_a ? L12.data() : L21.data();
        double s_dir = 0.0, s_ex = 0.0;
        for (size_t j4 = 0; j4 < na4; ++j4)
          for (size_t j3 = 0; j3 < nc3; ++j3)
            for (size_t j2 = 0; j2 < na2; ++j2) {
              const size_t o12 = nc1 * (j2 + na2 * (j3 + nc3 * j4));
              const size_t o21 = nc1 * (j4 + na4 * (j3 + nc3 * j2));
              for (size_t j1 = 0; j1 < nc1; ++j1) {
                s_dir += T12[o12 + j1] * L12[o12 + j1];
                s_ex  += T12[o12 + j1] * l21p[o21 + j1];
              }
            }
        acc += e0 * (64.0 * s_dir + 16.0 * s_ex);
        if (!same_a) {
          double s_dir2 = 0.0, s_ex2 = 0.0;
          for (size_t j2 = 0; j2 < na2; ++j2)
            for (size_t j3 = 0; j3 < nc3; ++j3)
              for (size_t j4 = 0; j4 < na4; ++j4) {
                const size_t o21 = nc1 * (j4 + na4 * (j3 + nc3 * j2));
                const size_t o12 = nc1 * (j2 + na2 * (j3 + nc3 * j4));
                for (size_t j1 = 0; j1 < nc1; ++j1) {
                  s_dir2 += T21[o21 + j1] * L21[o21 + j1];
                  s_ex2  += T21[o21 + j1] * L12[o12 + j1];
                }
              }
          acc += e0 * (64.0 * s_dir2 + 16.0 * s_ex2);
        }
      }
      loc_s[static_cast<size_t>(tid)] = acc;
    }
    for (int t = 0; t < nthr; ++t) out.d0 += loc_s[static_cast<size_t>(t)];
  }
}

// =========================================================================
// 5. Cross-stage exact Heff(i != j) <-> DeciTCache(deci3(T_j)) fusion
//    EXACT signature agreed with @hardener (#170/#172).
// =========================================================================
inline bool compute_heff_offdiag_via_deci3(
    const std::shared_ptr<const SMITH_Info<double>>& info,
    const std::shared_ptr<const Tensor_<double>>& v2,
    const std::shared_ptr<const Tensor_<double>>& h1,
    const std::shared_ptr<const Tensor_<double>>& f1,
    const std::vector<std::shared_ptr<MultiTensor_<double>>>& t2all,
    const std::shared_ptr<const Vec<Tensor_<double>>>& rdm0all,
    const std::shared_ptr<const Vec<Tensor_<double>>>& rdm1all,
    const std::shared_ptr<const Vec<Tensor_<double>>>& rdm2all,
    const std::shared_ptr<const Vec<Tensor_<double>>>& rdm3all,
    const IndexRange& closed, const IndexRange& active, const IndexRange& virt,
    const Matrix& eref, const std::vector<double>& pt2energy,
    Matrix& heff_out, const bool populate_deci_cache) {
  if (mpi__->size() != 1) return false;
  if (!info || !v2 || !h1 || !rdm0all || !rdm1all || !rdm2all || !rdm3all) return false;
  const size_t nact = static_cast<size_t>(active.size());
  const int nstates = static_cast<int>(t2all.size());
  if (nact == 0 || nstates <= 0) return false;
  if (static_cast<int>(pt2energy.size()) < nstates) return false;
  if (!v2->allocated() || !v2->storage_window().is_local_storage()) return false;
  if (!h1->allocated() || !h1->storage_window().is_local_storage()) return false;

  for (int jst = 0; jst < nstates; ++jst) {
    if (!t2all[jst] || !t2all[jst]->at(jst)) return false;
    const auto& tj = t2all[jst]->at(jst);
    if (!tj->allocated() || !tj->storage_window().is_local_storage()) return false;
    for (int ist = 0; ist < nstates; ++ist) {
      if (ist == jst) continue;
      if (!rdm0all->exist(ist, jst) || !rdm1all->exist(ist, jst) ||
          !rdm2all->exist(ist, jst) || !rdm3all->exist(ist, jst))
        return false;
      const auto r0 = rdm0all->at(ist, jst);
      const auto r1 = rdm1all->at(ist, jst);
      const auto r2 = rdm2all->at(ist, jst);
      const auto r3 = rdm3all->at(ist, jst);
      if (!r0 || !r1 || !r2 || !r3) return false;
      if (!r0->allocated() || !r1->allocated() || !r2->allocated() || !r3->allocated())
        return false;
      if (!r0->storage_window().is_local_storage() ||
          !r1->storage_window().is_local_storage() ||
          !r2->storage_window().is_local_storage() ||
          !r3->storage_window().is_local_storage())
        return false;
    }
  }

  // Exact diagonal elements remain untouched: Heff(i, i) = pt2energy[i]
  for (int ist = 0; ist < nstates; ++ist)
    heff_out(ist, ist) = pt2energy[ist];

  if (nstates == 1 && !populate_deci_cache)
    return true;

  const size_t n2 = nact * nact, n4 = n2 * n2, n6 = n4 * n2;
  const size_t one_d3_bytes = (1 + n2 + n4 + n6) * sizeof(double);
  constexpr size_t max_cache_bytes = 512ull * 1024ull * 1024ull;
  const bool store_cache = populate_deci_cache &&
                           (static_cast<size_t>(nstates) * one_d3_bytes <= max_cache_bytes);

  const auto& opt_cfg = ::bagel::smith_opt::active_config();
  const bool can_par = ::bagel::smith_opt::can_parallel_smith_states(opt_cfg, true, nstates);
  const size_t worker_bytes = std::max<size_t>(32ull * 1024 * 1024, 4ull * one_d3_bytes);
  const size_t budget_bytes = ::bagel::smith_opt::state_memory_budget_bytes(
      opt_cfg, ::bagel::smith_opt::StateMemoryPhase::Heff, worker_bytes,
      store_cache ? (static_cast<size_t>(nstates) * one_d3_bytes) : 0ull);
  ::bagel::thread_budget::StateSchedule sched;
  sched.outer_teams = 1;
  sched.inner_threads = ::bagel::thread_budget::total_threads();
  if (can_par) {
    sched = ::bagel::thread_budget::choose_state_schedule(
        nstates, ::bagel::thread_budget::total_threads(),
        worker_bytes, budget_bytes,
        opt_cfg.state_teams, opt_cfg.state_inner_threads);
  }

  std::shared_ptr<std::vector<detail::FlatDeci3>> cached_vec;
  if (store_cache)
    cached_vec = std::make_shared<std::vector<detail::FlatDeci3>>(static_cast<size_t>(nstates));

  const bool v2_has_caca = (closed.range().empty() || virt.range().empty())
      ? true
      : v2->exists(closed.front(), virt.front(), closed.front(), virt.front());

  auto process_state = [&](const int jst) {
    detail::FlatDeci3 local_d3;
    detail::FlatDeci3& d3 = store_cache ? (*cached_vec)[static_cast<size_t>(jst)] : local_d3;
    double d0_offdiag = 0.0;
    eval_deci3_fast(*v2, *h1, *t2all[jst]->at(jst), 0.0, nullptr,
                    closed, active, virt, /*include_caca=*/(store_cache && v2_has_caca),
                    d3, &d0_offdiag);
    for (int ist = 0; ist < nstates; ++ist) {
      if (ist == jst) continue;
      const auto r0 = rdm0all->at(ist, jst);
      const auto r1 = rdm1all->at(ist, jst);
      const auto r2 = rdm2all->at(ist, jst);
      const auto r3 = rdm3all->at(ist, jst);
      const double dval = impl::dot_flat_with_rdm_tensors(
          d0_offdiag, d3.d1, d3.d2, d3.d3, *r0, *r1, *r2, *r3, nact);
      heff_out(jst, ist) = dval + eref(jst, ist);
    }
  };

  if (sched.outer_teams > 1) {
    ::bagel::thread_budget::ScopedNestedBudget nested(sched.outer_teams, sched.inner_threads);
    ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
    #pragma omp parallel num_threads(sched.outer_teams) proc_bind(spread)
#endif
    {
      ::bagel::thread_budget::ScopedWorkerBudget wb(sched.inner_threads);
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (int jst = 0; jst < nstates; ++jst) {
        if (exc.has_exception()) continue;
        exc.run([&]() { process_state(jst); });
      }
    }
    exc.rethrow_if_any();
  } else {
    for (int jst = 0; jst < nstates; ++jst)
      process_state(jst);
  }

  if (store_cache) {
    auto payload = std::make_shared<detail::DeciTCachePayload>();
    payload->deci3_rdm = std::move(cached_vec);
    payload->has_caca_d0 = v2_has_caca;
    detail::DeciTCache::instance().store(info, v2, h1, f1, t2all, nstates, nact, std::move(payload));
  }

  return true;
}

} // namespace fast_dd
} // namespace MSCASPT2
} // namespace SMITH
} // namespace bagel

#endif
