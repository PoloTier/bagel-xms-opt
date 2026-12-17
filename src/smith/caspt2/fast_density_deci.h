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
#include <src/util/f77.h>
#include <src/util/math/matrix.h>
#include <src/util/parallel/mpi_interface.h>
#include <src/util/parallel/thread_budget.h>
#include <src/util/vec.h>
#include <src/wfn/rdm.h>

#include <algorithm>
#include <array>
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

} // namespace impl

// =========================================================================
// 1. Direct BLAS-3 density1q (Task252..258), zero temp RMAWindows, zero rdm3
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
    const IndexRange& virt) {
  if (reset) den1.zero();
  const size_t nact = static_cast<size_t>(active.size());
  if (nact == 0) return;
  const size_t n2 = nact * nact, n3 = n2 * nact;

  std::vector<double> r1, r2;
  impl::unpack_rdm1(rdm1, nact, r1);
  impl::unpack_rdm2(rdm2, nact, r2);
  const impl::LinearTensorView lv(l2_a, alpha, l2_b);
  const size_t a_off = active.front().offset();
  const int nth = ::bagel::thread_budget::worker_threads();

  RMAWindow<double>::visit_local(
      {&den1.storage_window()}, {&den1.storage_window()},
      [&](size_t, const std::vector<const double*>&, const std::vector<double*>& outp) {
        double* const den_base = outp[0];

        // 1) (c1, x0): Task252/253: den1(c1,x0) += sum_{x3,x2,x1} G12(x3,x2,x0,x1)*L(x3,x2,c1,x1)
        if (closed.nblock() > 0) {
          std::vector<double> G12_p(n3 * nact, 0.0);
          for (size_t x0 = 0; x0 < nact; ++x0)
            for (size_t x1 = 0; x1 < nact; ++x1)
              for (size_t x2 = 0; x2 < nact; ++x2)
                for (size_t x3 = 0; x3 < nact; ++x3) {
                  double v = -r2[x3 + nact * (x2 + nact * (x0 + nact * x1))];
                  if (x0 == x1) v += 2.0 * r1[x3 + nact * x2];
                  if (x0 == x2) v -= r1[x3 + nact * x1];
                  G12_p[x3 + nact * (x2 + nact * x1) + n3 * x0] = v;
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
              out_cx.assign(nc * nact, 0.0);
              impl::blas_dgemm("T", "N", nc, nact, n3, 1.0, Lp.data(), n3, G12_p.data(), n3, 0.0, out_cx.data(), nc);
              for (const auto& bx0 : active.range()) {
                size_t doff = 0, dsz = 0;
                if (!impl::locate_2d(den1, bc, bx0, doff, dsz)) continue;
                const size_t o0 = bx0.offset() - a_off;
                double* const dp = den_base + doff;
                for (size_t j0 = 0; j0 < bx0.size(); ++j0)
                  for (size_t jc = 0; jc < nc; ++jc)
                    dp[jc + nc * j0] += out_cx[jc + nc * (o0 + j0)];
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
            std::vector<double> out_ca;
#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 1)
#endif
            for (size_t ti = 0; ti < nt; ++ti) {
              const Index& bc = tiles[ti].bc;
              const Index& ba = tiles[ti].ba;
              size_t doff = 0, dsz = 0;
              if (!impl::locate_2d(den1, bc, ba, doff, dsz)) continue;
              const size_t nc = bc.size(), na = ba.size(), nca = nc * na;
              out_ca.assign(nca, 0.0);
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
                          const double w = 2.0 * r1[(o1 + j1) + nact * (o0 + j0)];
                          const size_t slice = nca * (j1 + n1b * j0);
                          if (pa && pb) {
                            for (size_t k = 0; k < nca; ++k) out_ca[k] += w * (pa[slice + k] + alp * pb[slice + k]);
                          } else if (pa) {
                            for (size_t k = 0; k < nca; ++k) out_ca[k] += w * pa[slice + k];
                          } else {
                            for (size_t k = 0; k < nca; ++k) out_ca[k] += (w * alp) * pb[slice + k];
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
                        for (size_t jc = 0; jc < nc; ++jc)
                          for (size_t ja = 0; ja < na; ++ja) {
                            const size_t off_l = n1b * (ja + na * (jc + nc * j0));
                            double s = 0.0;
                            if (pa && pb) {
                              for (size_t j1 = 0; j1 < n1b; ++j1) s += rcol[j1] * (pa[off_l + j1] + alp * pb[off_l + j1]);
                            } else if (pa) {
                              for (size_t j1 = 0; j1 < n1b; ++j1) s += rcol[j1] * pa[off_l + j1];
                            } else {
                              for (size_t j1 = 0; j1 < n1b; ++j1) s += rcol[j1] * (alp * pb[off_l + j1]);
                            }
                            out_ca[jc + nc * ja] -= s;
                          }
                      }
                    }
                  }
                }
              }
              double* const dp = den_base + doff;
              for (size_t k = 0; k < nca; ++k) dp[k] += out_ca[k];
            }
          }
        }

        // 3) (x0, a1): Task257/258: den1(x0, a1) += sum_{x3,x2,x1} r2(x3,x0,x2,x1)*L(x3,a1,x2,x1)
        if (virt.nblock() > 0) {
          std::vector<double> R2_p(n3 * nact, 0.0);
          for (size_t x0 = 0; x0 < nact; ++x0)
            for (size_t x1 = 0; x1 < nact; ++x1)
              for (size_t x2 = 0; x2 < nact; ++x2)
                for (size_t x3 = 0; x3 < nact; ++x3)
                  R2_p[x3 + nact * (x2 + nact * x1) + n3 * x0] = r2[x3 + nact * (x0 + nact * (x2 + nact * x1))];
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
              out_xa.assign(nact * na, 0.0);
              impl::blas_dgemm("T", "N", nact, na, n3, 1.0, R2_p.data(), n3, Lp.data(), n3, 0.0, out_xa.data(), nact);
              for (const auto& bx0 : active.range()) {
                size_t doff = 0, dsz = 0;
                if (!impl::locate_2d(den1, bx0, ba, doff, dsz)) continue;
                const size_t o0 = bx0.offset() - a_off, n0b = bx0.size();
                double* const dp = den_base + doff;
                for (size_t ja = 0; ja < na; ++ja)
                  for (size_t j0 = 0; j0 < n0b; ++j0)
                    dp[j0 + n0b * ja] += out_xa[(o0 + j0) + nact * ja];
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

  auto process_state = [&](const int jst) {
    detail::FlatDeci3 local_d3;
    detail::FlatDeci3& d3 = store_cache ? (*cached_vec)[static_cast<size_t>(jst)] : local_d3;
    double d0_offdiag = 0.0;
    eval_deci3_fast(*v2, *h1, *t2all[jst]->at(jst), 0.0, nullptr,
                    closed, active, virt, /*include_caca=*/store_cache,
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
    detail::DeciTCache::instance().store(info, v2, h1, f1, t2all, nstates, nact, std::move(payload));
  }

  return true;
}

} // namespace fast_dd
} // namespace MSCASPT2
} // namespace SMITH
} // namespace bagel

#endif
