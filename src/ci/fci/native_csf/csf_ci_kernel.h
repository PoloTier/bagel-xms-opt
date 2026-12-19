// CPU lowering of the folded CI derivative to ordered singlet CSF generators,
// plus Wave 5C exact A2 canonical 3-pair hi-outer adjoint, StateRdmCache reuse,
// and fused direct4 + CI_contr kernels.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>
#include <src/ci/fci/csf_double_plan.h>
#include <src/ci/fci/csf_rdm4.h>
#include <src/util/f77.h>
#include <src/util/parallel/thread_budget.h>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace csf_ci {
using std::size_t;

// Process-local non-owning (weak_ptr-only) bridge from SpinFreeMethod::csf_rdm_cache()
// to downstream direct4 (rdm4_vjp) and MSCASPT2 CI_contr. Because only weak_ptrs are
// stored, cache lifetime remains strictly bound to the owning CASPT2 instance (zero leaks).
struct StateRdmCacheRegistry {
  std::mutex mu;
  std::weak_ptr<const void> civectors_key;
  std::weak_ptr<const void> fock_key;
  std::weak_ptr<const ::bagel::csf_rdm4::StateRdmCache> cache_ref;

  static StateRdmCacheRegistry& instance() {
    static StateRdmCacheRegistry inst;
    return inst;
  }

  void register_cache(
      const std::shared_ptr<const void>& civectors,
      const std::shared_ptr<const void>& fock,
      const std::shared_ptr<const ::bagel::csf_rdm4::StateRdmCache>& cache) {
    if (!civectors || !fock || !cache) return;
    std::lock_guard<std::mutex> lk(mu);
    civectors_key = civectors;
    fock_key = fock;
    cache_ref = cache;
  }

  // Pass fock == nullptr when only c_ptr / d_ptr are needed (e.g. rdm4_vjp).
  std::shared_ptr<const ::bagel::csf_rdm4::StateRdmCache> lookup(
      const std::shared_ptr<const void>& civectors,
      const std::shared_ptr<const void>& fock) {
    if (!civectors) return nullptr;
    std::lock_guard<std::mutex> lk(mu);
    auto c = cache_ref.lock();
    auto ci = civectors_key.lock();
    auto fk = fock_key.lock();
    if (!c || !ci) {
      civectors_key.reset();
      fock_key.reset();
      cache_ref.reset();
      return nullptr;
    }
    if (ci != civectors) return nullptr;
    if (fock && fk != fock) return nullptr;
    return c;
  }
};

inline size_t choose_canonical_bw(const size_t p, const size_t cols_per_c) {
  if (p <= 8) return p;
  if (cols_per_c >= 8) return std::min<size_t>(p, 2);
  if (cols_per_c >= 4) return std::min<size_t>(p, 4);
  if (cols_per_c >= 2) return std::min<size_t>(p, 5);
  return std::min<size_t>(p, 8);
}

// Wider block-width heuristic for single-team batched contractions: keeps triangular
// zero-padding <= ~8-9% while cutting panel DRAM re-reads 2.5-3x and widening DGEMM N.
inline size_t choose_canonical_bw_batched(const size_t p, const size_t cols_per_c) {
  if (p <= 8) return p;
  const size_t max_pad_bw = std::max<size_t>(2, p / 16 + 1);
  const size_t desired = (cols_per_c >= 6) ? 6 : 8;
  return std::min<size_t>(p, std::min<size_t>(desired, max_pad_bw));
}

inline size_t hi_outer_col(size_t a, size_t b) {
  if (a > b) std::swap(a, b);
  return b * (b + 1) / 2 + a;
}

inline void sort3(size_t& a, size_t& b, size_t& c) {
  if (a > b) std::swap(a, b);
  if (b > c) std::swap(b, c);
  if (a > b) std::swap(a, b);
}

// ---------------------------------------------------------------------------
// Exact A2 3-pair canonical normal-ordered direct4 (rdm4_vjp) helpers
// Reusable by both standalone rdm4_vjp.inc and fused direct4 + CI_contr.
// ---------------------------------------------------------------------------
namespace direct4 {

inline void blas_dgemm(
    const char* transa, const char* transb, const int m, const int n, const int k,
    const double alpha, const double* a, const int lda, const double* b, const int ldb,
    const double beta, double* c, const int ldc) {
  ::dgemm_(transa, transb, &m, &n, &k, &alpha, a, &lda, b, &ldb, &beta, c, &ldc);
}

struct CanonicalRdm4Plan {
  struct Block {
    size_t c0;
    size_t c1;
    size_t nrows;
    std::vector<double> w; // column-major nrows x (c1 - c0)
    Block() : c0(0), c1(0), nrows(0) {}
  };

  size_t n;
  size_t p;
  size_t bw;
  std::vector<size_t> rev;
  std::vector<double> w_tilde; // p*p*p, nonzero only for rev(a) <= rev(b) <= rev(c)
  std::vector<Block> blocks;

  CanonicalRdm4Plan() : n(0), p(0), bw(0) {}
};

inline CanonicalRdm4Plan build_canonical_rdm4_plan(
    const double* const weight, const size_t n, const size_t requested_bw = 0) {
  CanonicalRdm4Plan plan;
  const size_t p = n * n;
  plan.n = n;
  plan.p = p;
  plan.bw = (requested_bw > 0) ? std::min<size_t>(p, requested_bw) : choose_canonical_bw(p, 1);
  plan.rev.resize(p);
  for (size_t q = 0; q < p; ++q)
    plan.rev[q] = (q % n) * n + (q / n);

  const size_t nblocks = (p + plan.bw - 1) / plan.bw;
  plan.blocks.resize(nblocks);
  plan.w_tilde.assign(p * p * p, 0.0);

  // Build canonical 3-pair table W_can(abar <= bbar <= cbar) and sparse W_tilde in parallel by block.
  // Because rev is a bijection on [0, p), distinct cbar values write disjoint c_orig slices of w_tilde.
  const int nth = ::bagel::thread_budget::worker_threads();
  ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
  #pragma omp parallel for schedule(dynamic, 1) num_threads(nth) proc_bind(close) if (nth > 1 && nblocks > 1 && p >= 25)
#endif
  for (size_t g = 0; g < nblocks; ++g) {
    if (exc.has_exception()) continue;
    exc.run([&]() {
      const size_t c0 = g * plan.bw;
      const size_t c1 = std::min<size_t>(p, c0 + plan.bw);
      const size_t dc = c1 - c0;
      const size_t nrows = c1 * (c1 + 1) / 2;
      auto& blk = plan.blocks[g];
      blk.c0 = c0;
      blk.c1 = c1;
      blk.nrows = nrows;
      blk.w.assign(nrows * dc, 0.0);

      for (size_t lc = 0; lc < dc; ++lc) {
        const size_t cbar = c0 + lc;
        const size_t c_orig = plan.rev[cbar];
        double* const col_dst = blk.w.data() + lc * nrows;
        const size_t p_c = p * c_orig;
        for (size_t bbar = 0; bbar <= cbar; ++bbar) {
          const size_t b_orig = plan.rev[bbar];
          const size_t rb = bbar * (bbar + 1) / 2;
          const size_t p_b = p * b_orig;
          const size_t off_bc = p * (b_orig + p_c);
          const size_t off_cb = p * (c_orig + p_b);
          for (size_t abar = 0; abar <= bbar; ++abar) {
            const size_t a_orig = plan.rev[abar];
            double val = 0.0;
            if (abar < bbar && bbar < cbar) {
              const size_t off_ac = p * (a_orig + p_c);
              const size_t off_ca = p * (c_orig + p * a_orig);
              const size_t off_ab = p * (a_orig + p_b);
              const size_t off_ba = p * (b_orig + p * a_orig);
              val = weight[a_orig + off_bc] + weight[a_orig + off_cb]
                  + weight[b_orig + off_ac] + weight[b_orig + off_ca]
                  + weight[c_orig + off_ab] + weight[c_orig + off_ba];
            } else if (abar == bbar && bbar < cbar) {
              const size_t off_aa = p * (a_orig + p * a_orig);
              val = weight[a_orig + off_bc] + weight[a_orig + off_cb] + weight[c_orig + off_aa];
            } else if (abar < bbar && bbar == cbar) {
              const size_t off_ac = p * (a_orig + p_c);
              const size_t off_ba = p * (b_orig + p * a_orig);
              val = weight[a_orig + off_bc] + weight[b_orig + off_ac] + weight[b_orig + off_ba];
            } else {
              val = weight[a_orig + off_bc];
            }
            col_dst[rb + abar] = val;
            plan.w_tilde[a_orig + off_bc] = val;
          }
        }
      }
    });
  }
  exc.rethrow_if_any();
  return plan;
}

// Compact bw-agnostic canonical 3-pair Direct4 triangle (reversed-pair ordering, distinct from CI weights).
// Allows 5.85x smaller capture storage across multi-target batches while reconstructing exact w_tilde on demand.
struct CompactRdm4Can {
  size_t n = 0;
  size_t p = 0;
  bool nonzero = false;
  std::vector<size_t> rev;
  std::vector<size_t> c_off;
  std::vector<double> d4_can;
};

inline CompactRdm4Can build_compact_rdm4_can(const double* const weight, const size_t n) {
  CompactRdm4Can out;
  const size_t p = n * n;
  out.n = n;
  out.p = p;
  if (!weight || p == 0) return out;
  const size_t n6 = p * p * p;
  bool nz = false;
  for (size_t i = 0; i < n6; ++i) {
    if (weight[i] != 0.0) {
      nz = true;
      break;
    }
  }
  if (!nz) return out;
  out.nonzero = true;
  out.rev.resize(p);
  for (size_t q = 0; q < p; ++q)
    out.rev[q] = (q % n) * n + (q / n);
  out.c_off.assign(p + 1, 0);
  for (size_t z = 0; z < p; ++z)
    out.c_off[z + 1] = out.c_off[z] + (z + 1) * (z + 2) / 2;
  out.d4_can.assign(out.c_off[p], 0.0);

  const int nth = ::bagel::thread_budget::worker_threads();
#ifdef _OPENMP
  #pragma omp parallel for schedule(dynamic, 1) num_threads(nth) proc_bind(close) if (nth > 1 && p >= 25)
#endif
  for (size_t cbar = 0; cbar < p; ++cbar) {
    const size_t c_orig = out.rev[cbar];
    const size_t p_c = p * c_orig;
    double* const dst_c = out.d4_can.data() + out.c_off[cbar];
    for (size_t bbar = 0; bbar <= cbar; ++bbar) {
      const size_t b_orig = out.rev[bbar];
      const size_t rb = bbar * (bbar + 1) / 2;
      const size_t p_b = p * b_orig;
      const size_t off_bc = p * (b_orig + p_c);
      const size_t off_cb = p * (c_orig + p_b);
      for (size_t abar = 0; abar <= bbar; ++abar) {
        const size_t a_orig = out.rev[abar];
        double val = 0.0;
        if (abar < bbar && bbar < cbar) {
          const size_t off_ac = p * (a_orig + p_c);
          const size_t off_ca = p * (c_orig + p * a_orig);
          const size_t off_ab = p * (a_orig + p_b);
          const size_t off_ba = p * (b_orig + p * a_orig);
          val = weight[a_orig + off_bc] + weight[a_orig + off_cb]
              + weight[b_orig + off_ac] + weight[b_orig + off_ca]
              + weight[c_orig + off_ab] + weight[c_orig + off_ba];
        } else if (abar == bbar && bbar < cbar) {
          const size_t off_aa = p * (a_orig + p * a_orig);
          val = weight[a_orig + off_bc] + weight[a_orig + off_cb] + weight[c_orig + off_aa];
        } else if (abar < bbar && bbar == cbar) {
          const size_t off_ac = p * (a_orig + p_c);
          const size_t off_ba = p * (b_orig + p * a_orig);
          val = weight[a_orig + off_bc] + weight[b_orig + off_ac] + weight[b_orig + off_ba];
        } else {
          val = weight[a_orig + off_bc];
        }
        dst_c[rb + abar] = val;
      }
    }
  }
  return out;
}

inline void reconstruct_w_tilde(const CompactRdm4Can& can, std::vector<double>& w_tilde) {
  const size_t p = can.p;
  w_tilde.assign(p * p * p, 0.0);
  if (!can.nonzero || p == 0) return;
  const int nth = ::bagel::thread_budget::worker_threads();
#ifdef _OPENMP
  #pragma omp parallel for schedule(dynamic, 1) num_threads(nth) proc_bind(close) if (nth > 1 && p >= 25)
#endif
  for (size_t cbar = 0; cbar < p; ++cbar) {
    const size_t c_orig = can.rev[cbar];
    const size_t p_c = p * c_orig;
    const double* const src_c = can.d4_can.data() + can.c_off[cbar];
    for (size_t bbar = 0; bbar <= cbar; ++bbar) {
      const size_t b_orig = can.rev[bbar];
      const size_t rb = bbar * (bbar + 1) / 2;
      const size_t off_bc = p * (b_orig + p_c);
      for (size_t abar = 0; abar <= bbar; ++abar) {
        const size_t a_orig = can.rev[abar];
        w_tilde[a_orig + off_bc] = src_c[rb + abar];
      }
    }
  }
}

// Batched hi-outer direct4 VJP across k_d4 targets sharing one hot E_hi slab.
// Streams each eij vector once across all k_d4 targets while preserving the exact
// per-(k, i, j) SIMD dot-product summation order of add_rdm4_vjp_slab_hi_outer.
inline void add_rdm4_vjp_slab_hi_outer_batch(
    const double* const e_hi, const double* const projected,
    const int rows, const int p, const size_t k_d4,
    double* const dots, double* const out) {
  if (k_d4 == 0 || rows <= 0 || p <= 0) return;
  const size_t stride = static_cast<size_t>(rows);
  const size_t pu = static_cast<size_t>(p);
  const size_t pp = pu * pu;
#ifdef _OPENMP
  const int nth = ::bagel::thread_budget::worker_threads();
  const bool do_par = (nth > 1 && stride * pu * k_d4 >= 16384);
  #pragma omp parallel num_threads(nth) proc_bind(close) if (do_par)
  {
    ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(do_par ? 1 : 0);
    #pragma omp for schedule(dynamic, 1)
#endif
  for (int idx = 0; idx < p; ++idx) {
    const int j = (p - 1) - idx;
    const size_t ju = static_cast<size_t>(j);
    const size_t col_base = ju * (ju + 1) / 2;
    for (int i = 0; i < j; ++i) {
      const size_t iu = static_cast<size_t>(i);
      const double* const eij = e_hi + stride * (col_base + iu);
      for (size_t k = 0; k < k_d4; ++k) {
        const double* const tjk = projected + stride * (k * pu + ju);
        const double* const tik = projected + stride * (k * pu + iu);
        double to_i = 0.0, to_j = 0.0;
#ifdef _OPENMP
        #pragma omp simd reduction(+:to_i,to_j)
#endif
        for (int d = 0; d < rows; ++d) {
          to_i += eij[d] * tjk[d];
          to_j += eij[d] * tik[d];
        }
        dots[k * pp + ju + pu * iu] = to_i;
        dots[k * pp + iu + pu * ju] = to_j;
      }
    }
    const double* const ejj = e_hi + stride * (col_base + ju);
    for (size_t k = 0; k < k_d4; ++k) {
      const double* const tjk = projected + stride * (k * pu + ju);
      double diag = 0.0;
#ifdef _OPENMP
      #pragma omp simd reduction(+:diag)
#endif
      for (int d = 0; d < rows; ++d) diag += ejj[d] * tjk[d];
      dots[k * pp + ju + pu * ju] = diag;
    }
  }
#ifdef _OPENMP
  }
#endif
  for (size_t k = 0; k < k_d4; ++k) {
    const double* const dk = dots + k * pp;
    double* const ok = out + k * pu;
    for (size_t q = 0; q < pu; ++q) {
      const double* const col = dk + q * pu;
      double acc = 0.0;
      for (size_t r = 0; r < pu; ++r) acc += col[r];
      ok[q] += acc;
    }
  }
}

// Hi-outer version of add_rdm4_vjp_slab: col = j*(j+1)/2 + i for 0 <= i <= j < p.
// Stores unique per-(i,j) dot partials in dots (p x p) so summation order is thread-independent.
inline void add_rdm4_vjp_slab_hi_outer(
    const double* const e_hi, const double* const projected,
    const int rows, const int p, double* const dots, double* const out) {
  const size_t stride = static_cast<size_t>(rows);
  const size_t pu = static_cast<size_t>(p);
#ifdef _OPENMP
  const int nth = ::bagel::thread_budget::worker_threads();
  const bool do_par = (nth > 1 && stride * pu >= 16384);
  #pragma omp parallel num_threads(nth) proc_bind(close) if (do_par)
  {
    ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(do_par ? 1 : 0);
    #pragma omp for schedule(dynamic, 1)
#endif
  for (int idx = 0; idx < p; ++idx) {
    // LPT order: widest j first.
    const int j = (p - 1) - idx;
    const size_t ju = static_cast<size_t>(j);
    const size_t col_base = ju * (ju + 1) / 2;
    const double* const tj = projected + stride * ju;
    for (int i = 0; i < j; ++i) {
      const size_t iu = static_cast<size_t>(i);
      const double* const eij = e_hi + stride * (col_base + iu);
      const double* const ti = projected + stride * iu;
      double to_i = 0.0, to_j = 0.0;
#ifdef _OPENMP
      #pragma omp simd reduction(+:to_i,to_j)
#endif
      for (int d = 0; d < rows; ++d) {
        to_i += eij[d] * tj[d];
        to_j += eij[d] * ti[d];
      }
      dots[ju + pu * iu] = to_i;
      dots[iu + pu * ju] = to_j;
    }
    const double* const ejj = e_hi + stride * (col_base + ju);
    double diag = 0.0;
#ifdef _OPENMP
    #pragma omp simd reduction(+:diag)
#endif
    for (int d = 0; d < rows; ++d) diag += ejj[d] * tj[d];
    dots[ju + pu * ju] = diag;
  }
#ifdef _OPENMP
  }
#endif
  for (size_t q = 0; q < pu; ++q) {
    const double* const col = dots + q * pu;
    double acc = 0.0;
    for (size_t r = 0; r < pu; ++r) acc += col[r];
    out[q] += acc;
  }
}

// Project one hi-outer E slab against CanonicalRdm4Plan and accumulate into out[0..p-1].
// projected must have size >= count * p; proj_blk >= count * plan.bw; dots >= p * p.
inline void project_and_add_hi_outer(
    const CanonicalRdm4Plan& plan,
    const double* const e_hi,
    const int count,
    double* const projected,
    double* const proj_blk,
    double* const dots,
    double* const out) {
  const size_t p = plan.p;
  const size_t stride = static_cast<size_t>(count);
  for (size_t g = 0; g < plan.blocks.size(); ++g) {
    const auto& blk = plan.blocks[g];
    const int dc = static_cast<int>(blk.c1 - blk.c0);
    const int nrows = static_cast<int>(blk.nrows);
    blas_dgemm("N", "N", count, dc, nrows, 1.0, e_hi, count, blk.w.data(), nrows, 0.0, proj_blk, count);
    for (size_t lc = 0; lc < static_cast<size_t>(dc); ++lc) {
      const size_t c_orig = plan.rev[blk.c0 + lc];
      std::copy_n(proj_blk + lc * stride, stride, projected + c_orig * stride);
    }
  }
  add_rdm4_vjp_slab_hi_outer(e_hi, projected, count, static_cast<int>(p), dots, out);
}

inline void subtract_rdm4_axis_product(
    const double* const lhs, const double* const rhs, const int n,
    const size_t inner, const size_t groups, double* const out) {
  const size_t budget = 64ull * 1024 * 1024 / (2 * sizeof(double));
  const size_t limit = static_cast<size_t>(std::numeric_limits<int>::max());
  const size_t nu = static_cast<size_t>(n);
  const size_t panel = std::max<size_t>(1, std::min<size_t>(budget / (inner * nu), limit / inner));
  for (size_t start = 0; start < groups; start += panel) {
    const size_t len = std::min<size_t>(panel, groups - start);
    const int rows = static_cast<int>(inner * len);
    std::vector<double> left(static_cast<size_t>(rows) * nu);
    std::vector<double> right(static_cast<size_t>(rows) * nu);
#ifdef _OPENMP
    const int nth = ::bagel::thread_budget::worker_threads();
    #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && static_cast<size_t>(rows) * nu >= 32768)
#endif
    for (int col = 0; col < n; ++col) {
      double* const lcol = left.data() + static_cast<size_t>(col) * static_cast<size_t>(rows);
      double* const rcol = right.data() + static_cast<size_t>(col) * static_cast<size_t>(rows);
      for (size_t g = 0; g < len; ++g) {
        const size_t source = inner * ((start + g) * nu + static_cast<size_t>(col));
        std::copy_n(lhs + source, inner, lcol + inner * g);
        std::copy_n(rhs + source, inner, rcol + inner * g);
      }
    }
    blas_dgemm("T", "N", n, n, rows, -1.0, left.data(), rows, right.data(), rows, 1.0, out, n);
  }
}

// Six negative adjoints of normal-order updates (exact for arbitrary W, including sparse W_tilde).
inline void subtract_rdm4_normal_order(
    const double* const w, const double* const r2, const double* const r3,
    const int n, double* const out) {
  const size_t nu = static_cast<size_t>(n);
  const size_t p = nu * nu;
  const size_t n3 = p * nu;
  const size_t n4 = p * p;
  std::vector<double> middle(n4, 0.0);
  std::vector<double> crossed(n4, 0.0);
#ifdef _OPENMP
  const int nth_tr = ::bagel::thread_budget::worker_threads();
  const bool do_par_tr = (nth_tr > 1 && n >= 6);
  #pragma omp parallel num_threads(nth_tr) proc_bind(close) if (do_par_tr)
  {
    ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(do_par_tr ? 1 : 0);
    #pragma omp for schedule(static)
#endif
  for (int k = 0; k < n; ++k) {
    const size_t ku = static_cast<size_t>(k);
    double* const mid_k = middle.data() + ku * n3;
    for (size_t j = 0; j < nu; ++j) {
      const double* const w_jjk = w + n3 * (j + nu * (j + nu * ku));
      for (size_t idx = 0; idx < n3; ++idx) mid_k[idx] += w_jjk[idx];
      for (size_t b = 0; b < nu; ++b) {
        double* const cr_kbj = crossed.data() + nu * (ku + nu * (b + nu * j));
        for (size_t i = 0; i < nu; ++i) {
          const double* const w_ibjik = w + nu * (i + nu * (b + nu * (j + nu * (i + nu * ku))));
          for (size_t a = 0; a < nu; ++a) cr_kbj[a] += w_ibjik[a];
        }
      }
    }
  }
#ifdef _OPENMP
  }
#endif

  subtract_rdm4_axis_product(w, r3, n, n3, p, out);
  subtract_rdm4_axis_product(w, r3, n, nu, n4, out);
  blas_dgemm("T", "N", n, n, static_cast<int>(n3), -1.0, crossed.data(), static_cast<int>(n3),
             r2, static_cast<int>(n3), 1.0, out, n);
  subtract_rdm4_axis_product(middle.data(), r2, n, nu, p, out);

  for (size_t i = 0; i < n4; ++i) middle[i] += crossed[i];
#ifdef _OPENMP
  const int nth_dot = ::bagel::thread_budget::worker_threads();
  #pragma omp parallel for schedule(static) num_threads(nth_dot) proc_bind(close) if (nth_dot > 1 && n >= 6)
#endif
  for (size_t q = 0; q < p; ++q) {
    const double* const x = middle.data();
    const double* const y = r3 + n4 * q;
    double dot = 0.0;
#ifdef _OPENMP
    #pragma omp simd reduction(+:dot)
#endif
    for (size_t i = 0; i < n4; ++i) dot += x[i] * y[i];
    out[q] -= dot;
  }
}

} // namespace direct4

// ---------------------------------------------------------------------------
// Exact A2 3-pair canonical normal-ordered CI_contr weights & kernel
// ---------------------------------------------------------------------------
struct CanonicalWeights {
  size_t n;
  size_t p;
  size_t pairs;
  size_t states;
  size_t bw;
  size_t nblocks;
  bool has_three;
  int diag_state; // >= 0 means three_* only stores 1 state (diag_state)
  size_t three_states;

  std::vector<double> zero;        // states
  std::vector<double> one;         // p * states (col-major: col s at s*p)
  std::vector<double> two_col0;    // pairs * states (hi-outer rows)
  std::vector<double> three_col0;  // pairs * three_states (hi-outer rows)
  // For each block g covering c in [c0, c1), dc = c1 - c0, nrows = c1*(c1+1)/2:
  // two_blocks[g] is col-major nrows x (dc * states), column (lc * states + s) belongs to (c0+lc, s).
  std::vector<std::vector<double>> two_blocks;
  // three_blocks[g] is col-major nrows x (dc * three_states), column (lc * three_states + ls).
  std::vector<std::vector<double>> three_blocks;

  CanonicalWeights(const size_t norb, const size_t nst, const bool alloc_three,
                   const int diag_st = -1, const size_t requested_bw = 0)
      : n(norb), p(norb * norb), pairs(p * (p + 1) / 2), states(nst),
        bw(requested_bw > 0 ? std::min<size_t>(p, requested_bw) : choose_canonical_bw(p, nst)),
        nblocks(p > 0 ? (p + bw - 1) / bw : 0),
        has_three(alloc_three), diag_state(diag_st),
        three_states(alloc_three ? ((diag_st >= 0 && static_cast<size_t>(diag_st) < nst) ? 1 : nst) : 0),
        zero(nst, 0.0), one(p * nst, 0.0),
        two_col0(pairs * nst, 0.0),
        three_col0(pairs * three_states, 0.0),
        two_blocks(nblocks),
        three_blocks(alloc_three ? nblocks : 0) {
    for (size_t g = 0; g < nblocks; ++g) {
      const size_t c0 = g * bw;
      const size_t c1 = std::min<size_t>(p, c0 + bw);
      const size_t dc = c1 - c0;
      const size_t nrows = c1 * (c1 + 1) / 2;
      two_blocks[g].assign(nrows * dc * states, 0.0);
      if (alloc_three)
        three_blocks[g].assign(nrows * dc * three_states, 0.0);
    }
  }
};

// Thread-safe per-state packing into CanonicalWeights (distinct `state` indices write disjoint slices).
// Returns true iff d4p had any non-zero entry.
template<class Fock>
bool pack_ci_density_canonical_hi_outer(
    CanonicalWeights& w, const size_t state, const Fock& fock,
    const double den0, const double* const d1p, const double* const d2p,
    const double* const d3p, const double* const d4p,
    const double scale = 1.0) {
  const size_t n = w.n, p = w.p, pairs = w.pairs;
  if (scale == 0.0 || p == 0) return false;
  const size_t n6 = p * p * p;

  bool d4_nz = false;
  if (d4p != nullptr) {
    for (size_t idx = 0; idx < n6; ++idx) {
      if (d4p[idx] != 0.0) {
        d4_nz = true;
        break;
      }
    }
  }
  if (d4_nz && !w.has_three)
    throw std::logic_error("pack_ci_density_canonical_hi_outer: nonzero d4p without allocated three_blocks");
  if (d4_nz && w.diag_state >= 0 && static_cast<size_t>(w.diag_state) != state)
    throw std::logic_error("pack_ci_density_canonical_hi_outer: nonzero d4p on non-diagonal state");

  w.zero[state] = scale * den0;
  double* const w1 = w.one.data() + state * p;
  for (size_t i = 0; i < p; ++i) w1[i] = scale * d1p[i];

  // Compact flat canonical 3-pair storage: offset(z) = z*(z+1)*(z+2)/6, entry(x<=y<=z) = offset(z) + y*(y+1)/2 + x.
  std::vector<size_t> c_off(p + 1, 0);
  for (size_t z = 0; z < p; ++z)
    c_off[z + 1] = c_off[z] + (z + 1) * (z + 2) / 2;
  const size_t total_triples = c_off[p];

  std::vector<double> W3_can(total_triples, 0.0);
  std::vector<double> W4_can;
  if (d4_nz) W4_can.assign(total_triples, 0.0);

  // Single sequential stride-1 sweep over d3p (and d4p) accumulating into compact L2/L3-resident W3_can/W4_can.
  for (size_t c = 0; c < p; ++c) {
    const size_t p_c = p * c;
    for (size_t b = 0; b < p; ++b) {
      const size_t lo_bc = (b < c) ? b : c;
      const size_t hi_bc = (b < c) ? c : b;
      const size_t base_hi = c_off[hi_bc];
      const size_t rb_lo = lo_bc * (lo_bc + 1) / 2;
      const size_t rb_hi = hi_bc * (hi_bc + 1) / 2;
      const double* const s3 = d3p + p * (b + p_c);
      double* const w3_hi_lo = W3_can.data() + base_hi + rb_lo;
      for (size_t a = 0; a <= lo_bc; ++a)
        w3_hi_lo[a] += scale * s3[a];
      for (size_t a = lo_bc + 1; a <= hi_bc; ++a)
        W3_can[base_hi + a * (a + 1) / 2 + lo_bc] += scale * s3[a];
      for (size_t a = hi_bc + 1; a < p; ++a)
        W3_can[c_off[a] + rb_hi + lo_bc] += scale * s3[a];

      if (d4_nz) {
        const double* const s4 = d4p + p * (b + p_c);
        double* const w4_hi_lo = W4_can.data() + base_hi + rb_lo;
        for (size_t a = 0; a <= lo_bc; ++a)
          w4_hi_lo[a] += scale * s4[a];
        for (size_t a = lo_bc + 1; a <= hi_bc; ++a)
          W4_can[base_hi + a * (a + 1) / 2 + lo_bc] += scale * s4[a];
        for (size_t a = hi_bc + 1; a < p; ++a)
          W4_can[c_off[a] + rb_hi + lo_bc] += scale * s4[a];
      }
    }
  }

  double* const w2_c0 = w.two_col0.data() + state * pairs;
  for (size_t b = 0; b < p; ++b) {
    const size_t rb = b * (b + 1) / 2;
    const double* const d2_b = d2p + b * p;
    for (size_t a = 0; a < b; ++a)
      w2_c0[rb + a] = scale * (d2_b[a] + d2p[b + a * p]);
    w2_c0[rb + b] = scale * d2_b[b];
  }

  // Fold W4_can normal-order commutators into w3_col0, W3_can, and w2_col0.
  if (d4_nz) {
    const size_t three_slot = (w.diag_state >= 0) ? 0 : state;
    double* const w3_c0 = w.three_col0.data() + three_slot * pairs;
    std::fill_n(w3_c0, pairs, 0.0);

    for (size_t c = 0; c < p; ++c) {
      const size_t pc = c % n, qc = c / n;
      const double* const w4c = W4_can.data() + c_off[c];
      for (size_t b = 0; b <= c; ++b) {
        const size_t pb = b % n, qb = b / n;
        const size_t rb = b * (b + 1) / 2;
        const bool b_hit = (qc == pb);
        for (size_t a = 0; a <= b; ++a) {
          const double val = w4c[rb + a];
          if (val == 0.0) continue;
          const size_t pa = a % n, qa = a / n;
          const bool a_hit = (qc == pa);
          if (a_hit) w3_c0[hi_outer_col(pc + n * qa, b)] -= val;
          if (b_hit) w3_c0[hi_outer_col(a, pc + n * qb)] -= val;
          for (size_t s = 0; s < n; ++s) {
            const double fcs = fock.element(qc, s);
            if (fcs != 0.0) {
              size_t x = a, y = b, z = pc + n * s;
              sort3(x, y, z);
              W3_can[c_off[z] + y * (y + 1) / 2 + x] -= val * fcs;
            }
            const double fbs = fock.element(qb, s);
            if (fbs != 0.0) {
              const size_t b_new = pb + n * s;
              size_t x = a, y = b_new, z = c;
              sort3(x, y, z);
              W3_can[c_off[z] + y * (y + 1) / 2 + x] -= val * fbs;
              if (a_hit) w2_c0[hi_outer_col(pc + n * qa, b_new)] -= val * fbs;
              if (b_hit) w2_c0[hi_outer_col(a, pc + n * s)] -= val * fbs;
            }
          }
        }
      }
    }

    // Fold w3_col0 from e^{(f)}_{a,b} = M_{a,b} - sum_s f(q_b, s) e_{a, (p_b, s)} into w2_col0.
    for (size_t b = 0; b < p; ++b) {
      const size_t pb = b % n, qb = b / n;
      const size_t rb = b * (b + 1) / 2;
      for (size_t a = 0; a <= b; ++a) {
        const double val = w3_c0[rb + a];
        if (val == 0.0) continue;
        for (size_t s = 0; s < n; ++s) {
          const double fbs = fock.element(qb, s);
          if (fbs != 0.0)
            w2_c0[hi_outer_col(a, pb + n * s)] -= val * fbs;
        }
      }
    }

    // Scatter W4_can into three_blocks[g] for this state's three_slot.
    for (size_t g = 0; g < w.nblocks; ++g) {
      const size_t c0 = g * w.bw;
      const size_t c1 = std::min<size_t>(p, c0 + w.bw);
      const size_t dc = c1 - c0;
      const size_t nrows = c1 * (c1 + 1) / 2;
      double* const dst_blk = w.three_blocks[g].data();
      for (size_t lc = 0; lc < dc; ++lc) {
        const size_t c = c0 + lc;
        const size_t len_c = (c + 1) * (c + 2) / 2;
        double* const col_dst = dst_blk + (lc * w.three_states + three_slot) * nrows;
        std::copy_n(W4_can.data() + c_off[c], len_c, col_dst);
      }
    }
  }

  // Fold W3_can 2-body normal-order commutators into w2_col0.
  for (size_t c = 0; c < p; ++c) {
    const size_t pc = c % n, qc = c / n;
    const double* const w3c = W3_can.data() + c_off[c];
    for (size_t b = 0; b <= c; ++b) {
      const size_t pb = b % n, qb = b / n;
      const size_t rb = b * (b + 1) / 2;
      const bool b_hit = (qc == pb);
      for (size_t a = 0; a <= b; ++a) {
        const double val = w3c[rb + a];
        if (val == 0.0) continue;
        const size_t pa = a % n, qa = a / n;
        if (qc == pa) w2_c0[hi_outer_col(pc + n * qa, b)] -= val;
        if (b_hit)    w2_c0[hi_outer_col(a, pc + n * qb)] -= val;
      }
    }
  }

  // Scatter W3_can into two_blocks[g] for this state.
  for (size_t g = 0; g < w.nblocks; ++g) {
    const size_t c0 = g * w.bw;
    const size_t c1 = std::min<size_t>(p, c0 + w.bw);
    const size_t dc = c1 - c0;
    const size_t nrows = c1 * (c1 + 1) / 2;
    double* const dst_blk = w.two_blocks[g].data();
    for (size_t lc = 0; lc < dc; ++lc) {
      const size_t c = c0 + lc;
      const size_t len_c = (c + 1) * (c + 2) / 2;
      double* const col_dst = dst_blk + (lc * w.states + state) * nrows;
      std::copy_n(W3_can.data() + c_off[c], len_c, col_dst);
    }
  }

  return d4_nz;
}

// Compact bw-agnostic canonical CI weights for one (target, ket-state) pair.
// Preserves the exact ordinary-pair accumulation and 6-step folding sequence of
// pack_ci_density_canonical_hi_outer at 5.77x smaller capture memory than raw RDM tensors.
struct CompactCanonicalState {
  size_t n = 0;
  size_t p = 0;
  size_t pairs = 0;
  bool has_two = false;
  bool has_three = false;
  double zero = 0.0;
  std::vector<double> one;        // p
  std::vector<double> two_col0;   // pairs
  std::vector<double> three_col0; // pairs (when has_three)
  std::vector<double> w3_can;     // total_triples
  std::vector<double> w4_can;     // total_triples (when has_three)
};

template<class Fock>
CompactCanonicalState pack_ci_density_compact_can(
    const size_t n, const Fock& fock,
    const double den0, const double* const d1p, const double* const d2p,
    const double* const d3p, const double* const d4p,
    const double scale = 1.0) {
  CompactCanonicalState out;
  const size_t p = n * n;
  const size_t pairs = p * (p + 1) / 2;
  out.n = n;
  out.p = p;
  out.pairs = pairs;
  if (scale == 0.0 || p == 0) return out;

  const size_t n4 = p * p;
  const size_t n6 = n4 * p;
  bool d4_nz = false;
  if (d4p != nullptr) {
    for (size_t idx = 0; idx < n6; ++idx) {
      if (d4p[idx] != 0.0) {
        d4_nz = true;
        break;
      }
    }
  }
  bool any_nz = (den0 != 0.0) || d4_nz;
  if (!any_nz && d1p) {
    for (size_t i = 0; i < p; ++i) if (d1p[i] != 0.0) { any_nz = true; break; }
  }
  if (!any_nz && d2p) {
    for (size_t i = 0; i < n4; ++i) if (d2p[i] != 0.0) { any_nz = true; break; }
  }
  if (!any_nz && d3p) {
    for (size_t i = 0; i < n6; ++i) if (d3p[i] != 0.0) { any_nz = true; break; }
  }
  if (!any_nz) return out;

  out.has_two = true;
  out.has_three = d4_nz;
  out.zero = scale * den0;
  out.one.assign(p, 0.0);
  if (d1p) {
    for (size_t i = 0; i < p; ++i) out.one[i] = scale * d1p[i];
  }

  std::vector<size_t> c_off(p + 1, 0);
  for (size_t z = 0; z < p; ++z)
    c_off[z + 1] = c_off[z] + (z + 1) * (z + 2) / 2;
  const size_t total_triples = c_off[p];

  out.w3_can.assign(total_triples, 0.0);
  if (d4_nz) out.w4_can.assign(total_triples, 0.0);

  for (size_t c = 0; c < p; ++c) {
    const size_t p_c = p * c;
    for (size_t b = 0; b < p; ++b) {
      const size_t lo_bc = (b < c) ? b : c;
      const size_t hi_bc = (b < c) ? c : b;
      const size_t base_hi = c_off[hi_bc];
      const size_t rb_lo = lo_bc * (lo_bc + 1) / 2;
      const size_t rb_hi = hi_bc * (hi_bc + 1) / 2;
      if (d3p) {
        const double* const s3 = d3p + p * (b + p_c);
        double* const w3_hi_lo = out.w3_can.data() + base_hi + rb_lo;
        for (size_t a = 0; a <= lo_bc; ++a)
          w3_hi_lo[a] += scale * s3[a];
        for (size_t a = lo_bc + 1; a <= hi_bc; ++a)
          out.w3_can[base_hi + a * (a + 1) / 2 + lo_bc] += scale * s3[a];
        for (size_t a = hi_bc + 1; a < p; ++a)
          out.w3_can[c_off[a] + rb_hi + lo_bc] += scale * s3[a];
      }
      if (d4_nz) {
        const double* const s4 = d4p + p * (b + p_c);
        double* const w4_hi_lo = out.w4_can.data() + base_hi + rb_lo;
        for (size_t a = 0; a <= lo_bc; ++a)
          w4_hi_lo[a] += scale * s4[a];
        for (size_t a = lo_bc + 1; a <= hi_bc; ++a)
          out.w4_can[base_hi + a * (a + 1) / 2 + lo_bc] += scale * s4[a];
        for (size_t a = hi_bc + 1; a < p; ++a)
          out.w4_can[c_off[a] + rb_hi + lo_bc] += scale * s4[a];
      }
    }
  }

  out.two_col0.assign(pairs, 0.0);
  if (d2p) {
    for (size_t b = 0; b < p; ++b) {
      const size_t rb = b * (b + 1) / 2;
      const double* const d2_b = d2p + b * p;
      for (size_t a = 0; a < b; ++a)
        out.two_col0[rb + a] = scale * (d2_b[a] + d2p[b + a * p]);
      out.two_col0[rb + b] = scale * d2_b[b];
    }
  }

  if (d4_nz) {
    out.three_col0.assign(pairs, 0.0);
    for (size_t c = 0; c < p; ++c) {
      const size_t pc = c % n, qc = c / n;
      const double* const w4c = out.w4_can.data() + c_off[c];
      for (size_t b = 0; b <= c; ++b) {
        const size_t pb = b % n, qb = b / n;
        const size_t rb = b * (b + 1) / 2;
        const bool b_hit = (qc == pb);
        for (size_t a = 0; a <= b; ++a) {
          const double val = w4c[rb + a];
          if (val == 0.0) continue;
          const size_t pa = a % n, qa = a / n;
          const bool a_hit = (qc == pa);
          if (a_hit) out.three_col0[hi_outer_col(pc + n * qa, b)] -= val;
          if (b_hit) out.three_col0[hi_outer_col(a, pc + n * qb)] -= val;
          for (size_t s = 0; s < n; ++s) {
            const double fcs = fock.element(qc, s);
            if (fcs != 0.0) {
              size_t x = a, y = b, z = pc + n * s;
              sort3(x, y, z);
              out.w3_can[c_off[z] + y * (y + 1) / 2 + x] -= val * fcs;
            }
            const double fbs = fock.element(qb, s);
            if (fbs != 0.0) {
              const size_t b_new = pb + n * s;
              size_t x = a, y = b_new, z = c;
              sort3(x, y, z);
              out.w3_can[c_off[z] + y * (y + 1) / 2 + x] -= val * fbs;
              if (a_hit) out.two_col0[hi_outer_col(pc + n * qa, b_new)] -= val * fbs;
              if (b_hit) out.two_col0[hi_outer_col(a, pc + n * s)] -= val * fbs;
            }
          }
        }
      }
    }
    for (size_t b = 0; b < p; ++b) {
      const size_t pb = b % n, qb = b / n;
      const size_t rb = b * (b + 1) / 2;
      for (size_t a = 0; a <= b; ++a) {
        const double val = out.three_col0[rb + a];
        if (val == 0.0) continue;
        for (size_t s = 0; s < n; ++s) {
          const double fbs = fock.element(qb, s);
          if (fbs != 0.0)
            out.two_col0[hi_outer_col(a, pb + n * s)] -= val * fbs;
        }
      }
    }
  }

  for (size_t c = 0; c < p; ++c) {
    const size_t pc = c % n, qc = c / n;
    const double* const w3c = out.w3_can.data() + c_off[c];
    for (size_t b = 0; b <= c; ++b) {
      const size_t pb = b % n, qb = b / n;
      const size_t rb = b * (b + 1) / 2;
      const bool b_hit = (qc == pb);
      for (size_t a = 0; a <= b; ++a) {
        const double val = w3c[rb + a];
        if (val == 0.0) continue;
        const size_t pa = a % n, qa = a / n;
        if (qc == pa) out.two_col0[hi_outer_col(pc + n * qa, b)] -= val;
        if (b_hit)    out.two_col0[hi_outer_col(a, pc + n * qb)] -= val;
      }
    }
  }

  return out;
}

// Optional fused direct4 payload evaluated on the exact same E_hi slabs as CI_contr.
struct FusedDirect4State {
  const direct4::CanonicalRdm4Plan* plan;
  double* out_p; // length p, initialized to 0 by caller; receives slab projections (caller adds normal-order)
  FusedDirect4State() : plan(nullptr), out_p(nullptr) {}
};

// Independent original scalar-slab reference kernel retained unmodified for check-mode verification.
template<class Table, class Fock, class Gemm>
void contract_canonical_scalar_ref(
    const Table& table, const double* const c, const Fock& fock,
    const CanonicalWeights& w, size_t slab, const double factor,
    double* const result, Gemm gemm,
    const double* const pre_first = nullptr,
    const double* const pre_second_fock = nullptr,
    const FusedDirect4State* const fused_d4 = nullptr) {
  const size_t rows = table.ncsf(), n = table.norb(), p = n * n, pairs = p * (p + 1) / 2;
  const size_t states = w.states;
  const size_t limit = static_cast<size_t>(std::numeric_limits<int>::max());
  if (!slab || !rows || !states || !c || rows > limit || pairs > limit ||
      w.n != n || w.p != p || fock.ndim() != n ||
      (states * (p + 1)) > limit)
    throw std::invalid_argument("incompatible canonical CSF CI panels or LP64 BLAS extent");
  const bool do_fuse_d4 = (fused_d4 != nullptr && fused_d4->plan != nullptr && fused_d4->out_p != nullptr);
  if (do_fuse_d4 && (fused_d4->plan->p != p || fused_d4->plan->bw != w.bw ||
                     fused_d4->plan->blocks.size() != w.nblocks))
    throw std::invalid_argument("fused direct4 plan bw/block mismatch with CanonicalWeights");

  slab = std::min<size_t>(slab, rows);

  std::vector<double> first_owned;
  const double* first_ptr = pre_first;
  if (!first_ptr) {
    first_owned.resize(rows * p);
    table.first(c, first_owned.data());
    first_ptr = first_owned.data();
  }
  std::vector<double> first_T(rows * p);
  ::bagel::csf_double_plan::transpose_first(first_ptr, rows, p, first_T.data());

  std::vector<std::vector<double>> fused_two_blocks;
  if (do_fuse_d4) {
    fused_two_blocks.resize(w.nblocks);
    for (size_t g = 0; g < w.nblocks; ++g) {
      const auto& d4b = fused_d4->plan->blocks[g];
      const size_t dc = d4b.c1 - d4b.c0;
      const size_t nrows = d4b.nrows;
      const size_t ci_words = nrows * dc * states;
      const size_t d4_words = nrows * dc;
      fused_two_blocks[g].resize(ci_words + d4_words);
      std::copy_n(w.two_blocks[g].data(), ci_words, fused_two_blocks[g].data());
      std::copy_n(d4b.w.data(), d4_words, fused_two_blocks[g].data() + ci_words);
    }
  }

  std::vector<double> prod_col0(rows * states, 0.0);
  std::vector<double> prod_e(p * states * rows, 0.0);

  {
    std::vector<double> panel(slab * pairs);
    const size_t max_comb_cols = w.bw * (states + (do_fuse_d4 ? 1 : 0));
    const bool direct_two_write = (!do_fuse_d4 && states == 1);
    std::vector<double> scratch_blk;
    if (!direct_two_write)
      scratch_blk.resize(slab * max_comb_cols);
    std::vector<double> d4_projected, d4_dots;
    if (do_fuse_d4) {
      d4_projected.resize(slab * p);
      d4_dots.resize(p * p);
    }

    for (size_t begin = 0; begin < rows; begin += slab) {
      const size_t count = std::min<size_t>(slab, rows - begin);
      const int count_i = static_cast<int>(count);
      table.double_slab_transposed_hi_outer(first_ptr, first_T.data(), begin, count, panel.data());

      gemm(count_i, static_cast<int>(states), static_cast<int>(pairs),
           panel.data(), w.two_col0.data(), 0.0,
           prod_col0.data() + begin, static_cast<int>(rows));

      for (size_t g = 0; g < w.nblocks; ++g) {
        const size_t c0 = g * w.bw;
        const size_t c1 = std::min<size_t>(p, c0 + w.bw);
        const size_t dc = c1 - c0;
        const size_t nrows = c1 * (c1 + 1) / 2;
        if (direct_two_write) {
          gemm(count_i, static_cast<int>(dc), static_cast<int>(nrows),
               panel.data(), w.two_blocks[g].data(), 0.0,
               prod_e.data() + c0 * rows + begin, static_cast<int>(rows));
        } else if (do_fuse_d4) {
          const size_t ci_cols = dc * states;
          const size_t total_cols = ci_cols + dc;
          gemm(count_i, static_cast<int>(total_cols), static_cast<int>(nrows),
               panel.data(), fused_two_blocks[g].data(), 0.0,
               scratch_blk.data(), count_i);
          for (size_t lc = 0; lc < dc; ++lc) {
            const size_t c_idx = c0 + lc;
            for (size_t s = 0; s < states; ++s) {
              std::copy_n(scratch_blk.data() + (lc * states + s) * count, count,
                          prod_e.data() + (c_idx * states + s) * rows + begin);
            }
            const size_t c_orig = fused_d4->plan->rev[c_idx];
            std::copy_n(scratch_blk.data() + (ci_cols + lc) * count, count,
                        d4_projected.data() + c_orig * count);
          }
        } else {
          const size_t ci_cols = dc * states;
          gemm(count_i, static_cast<int>(ci_cols), static_cast<int>(nrows),
               panel.data(), w.two_blocks[g].data(), 0.0,
               scratch_blk.data(), count_i);
          for (size_t lc = 0; lc < dc; ++lc) {
            const size_t c_idx = c0 + lc;
            for (size_t s = 0; s < states; ++s) {
              std::copy_n(scratch_blk.data() + (lc * states + s) * count, count,
                          prod_e.data() + (c_idx * states + s) * rows + begin);
            }
          }
        }
      }

      if (do_fuse_d4) {
        direct4::add_rdm4_vjp_slab_hi_outer(
            panel.data(), d4_projected.data(), count_i, static_cast<int>(p),
            d4_dots.data(), fused_d4->out_p);
      }
    }

    if (w.has_three && w.three_states > 0) {
      std::vector<double> sec_owned;
      const double* sec_ptr = pre_second_fock;
      if (!sec_ptr) {
        std::vector<double> fweighted(rows);
        gemm(static_cast<int>(rows), 1, static_cast<int>(p),
             first_ptr, fock.data(), 0.0, fweighted.data(), static_cast<int>(rows));
        sec_owned.resize(rows * p);
        table.first(fweighted.data(), sec_owned.data());
#ifdef _OPENMP
        const int nth_fock = ::bagel::thread_budget::worker_threads();
        #pragma omp parallel for schedule(static) num_threads(nth_fock) proc_bind(close) if (nth_fock > 1 && rows * p >= 16384)
#endif
        for (size_t kl = 0; kl < p; ++kl) {
          const size_t k = kl % n, l = kl / n;
          double* const col = sec_owned.data() + kl * rows;
          for (size_t j = 0; j < n; ++j) {
            const double f = fock.element(l, j);
            const double* const lower = first_ptr + (k + n * j) * rows;
            for (size_t r = 0; r < rows; ++r) col[r] -= f * lower[r];
          }
        }
        sec_ptr = sec_owned.data();
      }
      ::bagel::csf_double_plan::transpose_first(sec_ptr, rows, p, first_T.data());

      const size_t three_s0 = (w.diag_state >= 0) ? static_cast<size_t>(w.diag_state) : 0;
      const bool direct_three_write = (states == 1 && w.three_states == 1);
      if (!direct_three_write && scratch_blk.size() < slab * w.bw * w.three_states)
        scratch_blk.resize(slab * w.bw * w.three_states);

      for (size_t begin = 0; begin < rows; begin += slab) {
        const size_t count = std::min<size_t>(slab, rows - begin);
        const int count_i = static_cast<int>(count);
        table.double_slab_transposed_hi_outer(sec_ptr, first_T.data(), begin, count, panel.data());

        gemm(count_i, static_cast<int>(w.three_states), static_cast<int>(pairs),
             panel.data(), w.three_col0.data(), 1.0,
             prod_col0.data() + three_s0 * rows + begin, static_cast<int>(rows));

        for (size_t g = 0; g < w.nblocks; ++g) {
          const size_t c0 = g * w.bw;
          const size_t c1 = std::min<size_t>(p, c0 + w.bw);
          const size_t dc = c1 - c0;
          const size_t nrows = c1 * (c1 + 1) / 2;
          if (direct_three_write) {
            gemm(count_i, static_cast<int>(dc), static_cast<int>(nrows),
                 panel.data(), w.three_blocks[g].data(), 1.0,
                 prod_e.data() + c0 * rows + begin, static_cast<int>(rows));
          } else {
            const size_t t_cols = dc * w.three_states;
            gemm(count_i, static_cast<int>(t_cols), static_cast<int>(nrows),
                 panel.data(), w.three_blocks[g].data(), 0.0,
                 scratch_blk.data(), count_i);
            for (size_t lc = 0; lc < dc; ++lc) {
              const size_t c_idx = c0 + lc;
              for (size_t ls = 0; ls < w.three_states; ++ls) {
                const double* const src = scratch_blk.data() + (lc * w.three_states + ls) * count;
                double* const dst = prod_e.data() + (c_idx * states + (three_s0 + ls)) * rows + begin;
                for (size_t r = 0; r < count; ++r) dst[r] += src[r];
              }
            }
          }
        }
      }
    }
  }

  gemm(static_cast<int>(rows), static_cast<int>(states), static_cast<int>(p),
       first_ptr, w.one.data(), 1.0, prod_col0.data(), static_cast<int>(rows));

  const auto& ops = table.excitations();
  const auto* const off = ops.offsets.data();
  const auto* const col = ops.columns.data();
  const double* const val = ops.values.data();
  constexpr size_t chunk = 64;
  constexpr size_t SB = 8;
  const size_t tiles = (rows - 1) / chunk + 1;
  const size_t s_blocks = (states + SB - 1) / SB;
#ifdef _OPENMP
  const int nth_gather = ::bagel::thread_budget::worker_threads();
  #pragma omp parallel for schedule(dynamic, 2) num_threads(nth_gather) proc_bind(close) if (nth_gather > 1 && rows * p >= 16384)
#endif
  for (size_t task = 0; task < s_blocks * tiles; ++task) {
    const size_t s0 = (task / tiles) * SB;
    const size_t ns = std::min<size_t>(SB, states - s0);
    const size_t begin = chunk * (task % tiles);
    const size_t end = std::min<size_t>(rows, begin + chunk);
    const size_t len = end - begin;
    double sum[SB][chunk];
    for (size_t ls = 0; ls < ns; ++ls) {
      const size_t s = s0 + ls;
      const double* const target = prod_col0.data() + s * rows;
      const double w0 = w.zero[s];
      for (size_t i = 0; i < len; ++i)
        sum[ls][i] = target[begin + i] + w0 * c[begin + i];
    }
    for (size_t ij = 0; ij < p; ++ij) {
      const size_t row_base = ij * rows;
      const double* const p0 = prod_e.data() + (ij * states + s0) * rows;
      for (size_t i = 0; i < len; ++i) {
        const size_t erow = row_base + begin + i;
        const auto k0 = off[erow], k1 = off[erow + 1];
        if (ns == 1) {
          double acc = 0.0;
          for (auto k = k0; k < k1; ++k) acc += val[k] * p0[col[k]];
          sum[0][i] += acc;
        } else {
          double acc[SB];
          for (size_t ls = 0; ls < ns; ++ls) acc[ls] = 0.0;
          for (auto k = k0; k < k1; ++k) {
            const double v = val[k];
            const size_t ck = static_cast<size_t>(col[k]);
            for (size_t ls = 0; ls < ns; ++ls)
              acc[ls] += v * p0[ls * rows + ck];
          }
          for (size_t ls = 0; ls < ns; ++ls) sum[ls][i] += acc[ls];
        }
      }
    }
    for (size_t ls = 0; ls < ns; ++ls) {
      const size_t s = s0 + ls;
      double* const dst = result + s * rows + begin;
      for (size_t i = 0; i < len; ++i) dst[i] += factor * sum[ls][i];
    }
  }
}

// Exact A2 canonical 3-pair hi-outer CI_contr kernel with optional StateRdmCache inputs,
// optional fused direct4 slab projection sharing E_hi, and flat inner slab parallelism
// (eliminating non-divisor nstates tail waves while preserving fixed slab reduction order).
template<class Table, class Fock, class Gemm>
void contract_canonical(
    const Table& table, const double* const c, const Fock& fock,
    const CanonicalWeights& w, size_t slab, const double factor,
    double* const result, Gemm gemm,
    const double* const pre_first = nullptr,
    const double* const pre_second_fock = nullptr,
    const FusedDirect4State* const fused_d4 = nullptr) {
  const size_t rows = table.ncsf(), n = table.norb(), p = n * n, pairs = p * (p + 1) / 2;
  const size_t states = w.states;
  const size_t limit = static_cast<size_t>(std::numeric_limits<int>::max());
  if (!slab || !rows || !states || !c || rows > limit || pairs > limit ||
      w.n != n || w.p != p || fock.ndim() != n ||
      (states * (p + 1)) > limit)
    throw std::invalid_argument("incompatible canonical CSF CI panels or LP64 BLAS extent");
  const bool do_fuse_d4 = (fused_d4 != nullptr && fused_d4->plan != nullptr && fused_d4->out_p != nullptr);
  if (do_fuse_d4 && (fused_d4->plan->p != p || fused_d4->plan->bw != w.bw ||
                     fused_d4->plan->blocks.size() != w.nblocks))
    throw std::invalid_argument("fused direct4 plan bw/block mismatch with CanonicalWeights");

  slab = std::min<size_t>(slab, rows);
  const size_t nslabs = (rows + slab - 1) / slab;
  const int wt = ::bagel::thread_budget::worker_threads();
  const bool use_slab_par = (wt > 1 && nslabs >= 2);
  const int slab_nth = use_slab_par ? std::min<int>(wt, static_cast<int>(nslabs)) : 1;

  // 1. Obtain first = E_ij |c> (zero-copy when provided by StateRdmCache) and transpose once.
  std::vector<double> first_owned;
  const double* first_ptr = pre_first;
  if (!first_ptr) {
    first_owned.resize(rows * p);
    table.first(c, first_owned.data());
    first_ptr = first_owned.data();
  }
  std::vector<double> first_T(rows * p);
  ::bagel::csf_double_plan::transpose_first(first_ptr, rows, p, first_T.data());

  // 2. If fusing direct4, pack [w.two_blocks[g] | d4.blocks[g].w] side-by-side per block g
  //    so ONE DGEMM per block evaluates both CI_contr and direct4 on the same hot E_hi prefix!
  std::vector<std::vector<double>> fused_two_blocks;
  if (do_fuse_d4) {
    fused_two_blocks.resize(w.nblocks);
    for (size_t g = 0; g < w.nblocks; ++g) {
      const auto& d4b = fused_d4->plan->blocks[g];
      const size_t dc = d4b.c1 - d4b.c0;
      const size_t nrows = d4b.nrows;
      const size_t ci_words = nrows * dc * states;
      const size_t d4_words = nrows * dc;
      fused_two_blocks[g].resize(ci_words + d4_words);
      std::copy_n(w.two_blocks[g].data(), ci_words, fused_two_blocks[g].data());
      std::copy_n(d4b.w.data(), d4_words, fused_two_blocks[g].data() + ci_words);
    }
  }

  // 3. Allocate L2-friendly outputs: prod_col0(rows x states) + prod_e(p blocks of rows x states).
  std::vector<double> prod_col0(rows * states, 0.0);
  std::vector<double> prod_e(p * states * rows, 0.0);

  // 4. Primary hi-outer E_slab pass (shared by w.two AND optional fused direct4!).
  //    Direct ldc=rows writes apply to ANY unfused states count because prod_e is (c, state, row).
  const size_t max_comb_cols = w.bw * (states + (do_fuse_d4 ? 1 : 0));
  const bool direct_two_write = !do_fuse_d4;
  std::vector<double> slab_d4_buf;
  if (do_fuse_d4 && use_slab_par)
    slab_d4_buf.assign(nslabs * p, 0.0);

  {
    ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
    #pragma omp parallel num_threads(slab_nth) proc_bind(close) if (use_slab_par)
#endif
    {
      ::bagel::thread_budget::ScopedWorkerBudget wb(use_slab_par ? 1 : wt);
      std::vector<double> panel, scratch_blk, d4_projected, d4_dots;
      exc.run([&]() {
        panel.resize(slab * pairs);
        if (!direct_two_write)
          scratch_blk.resize(slab * max_comb_cols);
        if (do_fuse_d4) {
          d4_projected.resize(slab * p);
          d4_dots.resize(p * p);
        }
      });
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t b = 0; b < nslabs; ++b) {
        if (exc.has_exception() || panel.empty()) continue;
        exc.run([&]() {
          const size_t begin = b * slab;
          const size_t count = std::min<size_t>(slab, rows - begin);
          const int count_i = static_cast<int>(count);
          table.double_slab_transposed_hi_outer(first_ptr, first_T.data(), begin, count, panel.data());

          // col 0: pairs x states
          gemm(count_i, static_cast<int>(states), static_cast<int>(pairs),
               panel.data(), w.two_col0.data(), 0.0,
               prod_col0.data() + begin, static_cast<int>(rows));

          // Canonical triangular blocks g = 0 .. nblocks - 1
          for (size_t g = 0; g < w.nblocks; ++g) {
            const size_t c0 = g * w.bw;
            const size_t c1 = std::min<size_t>(p, c0 + w.bw);
            const size_t dc = c1 - c0;
            const size_t nrows = c1 * (c1 + 1) / 2;
            if (direct_two_write) {
              gemm(count_i, static_cast<int>(dc * states), static_cast<int>(nrows),
                   panel.data(), w.two_blocks[g].data(), 0.0,
                   prod_e.data() + (c0 * states) * rows + begin, static_cast<int>(rows));
            } else {
              const size_t ci_cols = dc * states;
              const size_t total_cols = ci_cols + dc;
              gemm(count_i, static_cast<int>(total_cols), static_cast<int>(nrows),
                   panel.data(), fused_two_blocks[g].data(), 0.0,
                   scratch_blk.data(), count_i);
              for (size_t lc = 0; lc < dc; ++lc) {
                const size_t c_idx = c0 + lc;
                for (size_t s = 0; s < states; ++s) {
                  std::copy_n(scratch_blk.data() + (lc * states + s) * count, count,
                              prod_e.data() + (c_idx * states + s) * rows + begin);
                }
                const size_t c_orig = fused_d4->plan->rev[c_idx];
                std::copy_n(scratch_blk.data() + (ci_cols + lc) * count, count,
                            d4_projected.data() + c_orig * count);
              }
            }
          }

          if (do_fuse_d4) {
            double* const d4_dst = use_slab_par ? (slab_d4_buf.data() + b * p) : fused_d4->out_p;
            direct4::add_rdm4_vjp_slab_hi_outer(
                panel.data(), d4_projected.data(), count_i, static_cast<int>(p),
                d4_dots.data(), d4_dst);
          }
        });
      }
    }
    exc.rethrow_if_any();
    if (do_fuse_d4 && use_slab_par) {
      for (size_t b = 0; b < nslabs; ++b) {
        const double* const sb = slab_d4_buf.data() + b * p;
        for (size_t q = 0; q < p; ++q)
          fused_d4->out_p[q] += sb[q];
      }
    }
  }

  // 5. Optional Fock-weighted three_blocks pass (all primary slabs finished -> safe to reuse first_T!).
  if (w.has_three && w.three_states > 0) {
    std::vector<double> sec_owned;
    const double* sec_ptr = pre_second_fock;
    if (!sec_ptr) {
      std::vector<double> fweighted(rows);
      gemm(static_cast<int>(rows), 1, static_cast<int>(p),
           first_ptr, fock.data(), 0.0, fweighted.data(), static_cast<int>(rows));
      sec_owned.resize(rows * p);
      table.first(fweighted.data(), sec_owned.data());
#ifdef _OPENMP
      const int nth_fock = ::bagel::thread_budget::worker_threads();
      #pragma omp parallel for schedule(static) num_threads(nth_fock) proc_bind(close) if (nth_fock > 1 && rows * p >= 16384)
#endif
      for (size_t kl = 0; kl < p; ++kl) {
        const size_t k = kl % n, l = kl / n;
        double* const col = sec_owned.data() + kl * rows;
        for (size_t j = 0; j < n; ++j) {
          const double f = fock.element(l, j);
          const double* const lower = first_ptr + (k + n * j) * rows;
          for (size_t r = 0; r < rows; ++r) col[r] -= f * lower[r];
        }
      }
      sec_ptr = sec_owned.data();
    }
    ::bagel::csf_double_plan::transpose_first(sec_ptr, rows, p, first_T.data());

    const size_t three_s0 = (w.diag_state >= 0) ? static_cast<size_t>(w.diag_state) : 0;
    const bool direct_three_write = (w.three_states == states && three_s0 == 0);
    ::bagel::thread_budget::ParallelExceptionSlot exc3;
#ifdef _OPENMP
    #pragma omp parallel num_threads(slab_nth) proc_bind(close) if (use_slab_par)
#endif
    {
      ::bagel::thread_budget::ScopedWorkerBudget wb(use_slab_par ? 1 : wt);
      std::vector<double> panel, scratch_blk;
      exc3.run([&]() {
        panel.resize(slab * pairs);
        if (!direct_three_write)
          scratch_blk.resize(slab * w.bw * w.three_states);
      });
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t b = 0; b < nslabs; ++b) {
        if (exc3.has_exception() || panel.empty()) continue;
        exc3.run([&]() {
          const size_t begin = b * slab;
          const size_t count = std::min<size_t>(slab, rows - begin);
          const int count_i = static_cast<int>(count);
          table.double_slab_transposed_hi_outer(sec_ptr, first_T.data(), begin, count, panel.data());

          gemm(count_i, static_cast<int>(w.three_states), static_cast<int>(pairs),
               panel.data(), w.three_col0.data(), 1.0,
               prod_col0.data() + three_s0 * rows + begin, static_cast<int>(rows));

          for (size_t g = 0; g < w.nblocks; ++g) {
            const size_t c0 = g * w.bw;
            const size_t c1 = std::min<size_t>(p, c0 + w.bw);
            const size_t dc = c1 - c0;
            const size_t nrows = c1 * (c1 + 1) / 2;
            if (direct_three_write) {
              gemm(count_i, static_cast<int>(dc * states), static_cast<int>(nrows),
                   panel.data(), w.three_blocks[g].data(), 1.0,
                   prod_e.data() + (c0 * states) * rows + begin, static_cast<int>(rows));
            } else {
              const size_t t_cols = dc * w.three_states;
              gemm(count_i, static_cast<int>(t_cols), static_cast<int>(nrows),
                   panel.data(), w.three_blocks[g].data(), 0.0,
                   scratch_blk.data(), count_i);
              for (size_t lc = 0; lc < dc; ++lc) {
                const size_t c_idx = c0 + lc;
                for (size_t ls = 0; ls < w.three_states; ++ls) {
                  const double* const src = scratch_blk.data() + (lc * w.three_states + ls) * count;
                  double* const dst = prod_e.data() + (c_idx * states + (three_s0 + ls)) * rows + begin;
                  for (size_t r = 0; r < count; ++r) dst[r] += src[r];
                }
              }
            }
          }
        });
      }
    }
    exc3.rethrow_if_any();
  }

  // 6. One-body projection: prod_col0 += first * w.one (single BLAS-3 GEMM across all states!).
  gemm(static_cast<int>(rows), static_cast<int>(states), static_cast<int>(p),
       first_ptr, w.one.data(), 1.0, prod_col0.data(), static_cast<int>(rows));

  // 7. Multi-RHS batched CSR gather with L2-friendly state-stride = rows (SB=16 single pass up to 16 RHS).
  const auto& ops = table.excitations();
  const auto* const off = ops.offsets.data();
  const auto* const col = ops.columns.data();
  const double* const val = ops.values.data();
  constexpr size_t chunk = 64;
  constexpr size_t SB = 16;
  const size_t tiles = (rows - 1) / chunk + 1;
  const size_t s_blocks = (states + SB - 1) / SB;
#ifdef _OPENMP
  const int nth_gather = ::bagel::thread_budget::worker_threads();
  #pragma omp parallel for schedule(dynamic, 2) num_threads(nth_gather) proc_bind(close) if (nth_gather > 1 && rows * p >= 16384)
#endif
  for (size_t task = 0; task < s_blocks * tiles; ++task) {
    const size_t s0 = (task / tiles) * SB;
    const size_t ns = std::min<size_t>(SB, states - s0);
    const size_t begin = chunk * (task % tiles);
    const size_t end = std::min<size_t>(rows, begin + chunk);
    const size_t len = end - begin;
    double sum[SB][chunk];
    for (size_t ls = 0; ls < ns; ++ls) {
      const size_t s = s0 + ls;
      const double* const target = prod_col0.data() + s * rows;
      const double w0 = w.zero[s];
      for (size_t i = 0; i < len; ++i)
        sum[ls][i] = target[begin + i] + w0 * c[begin + i];
    }
    for (size_t ij = 0; ij < p; ++ij) {
      const size_t row_base = ij * rows;
      const double* const p0 = prod_e.data() + (ij * states + s0) * rows;
      for (size_t i = 0; i < len; ++i) {
        const size_t erow = row_base + begin + i;
        const auto k0 = off[erow], k1 = off[erow + 1];
        if (ns == 1) {
          double acc = 0.0;
          for (auto k = k0; k < k1; ++k) acc += val[k] * p0[col[k]];
          sum[0][i] += acc;
        } else {
          double acc[SB];
          for (size_t ls = 0; ls < ns; ++ls) acc[ls] = 0.0;
          for (auto k = k0; k < k1; ++k) {
            const double v = val[k];
            const size_t ck = static_cast<size_t>(col[k]);
            for (size_t ls = 0; ls < ns; ++ls)
              acc[ls] += v * p0[ls * rows + ck];
          }
          for (size_t ls = 0; ls < ns; ++ls) sum[ls][i] += acc[ls];
        }
      }
    }
    for (size_t ls = 0; ls < ns; ++ls) {
      const size_t s = s0 + ls;
      double* const dst = result + s * rows + begin;
      for (size_t i = 0; i < len; ++i) dst[i] += factor * sum[ls][i];
    }
  }
}

// Multi-target batched canonical Fused direct4 + CI_contr kernel for one ket |c>.
// Evaluates C_two CI items + K_3 arbitrary-subset 3-body items + K_d4 direct4 items
// in a single E_hi pass (+ single optional E^(f)_hi pass), with:
//   - independent bw_two and bw_three block widths
//   - col0 fused into the final triangular block (already spanning all `pairs`)
//   - zero-copy direct ldc=rows writes for unfused blocks
//   - batched add_rdm4_vjp_slab_hi_outer_batch with deterministic slab-order reduction
//   - fixed thread-count-independent slab boundaries and flat inner slab parallelism
template<class Table, class Fock, class Gemm>
void contract_canonical_batch(
    const Table& table, const double* const c, const Fock& fock,
    const double* const pre_first, const double* const pre_second_fock,
    const std::vector<const CompactCanonicalState*>& two_items,
    const std::vector<size_t>& three_to_two_slot,
    const std::vector<const direct4::CompactRdm4Can*>& d4_items,
    size_t slab, const double factor,
    double* const ci_out, double* const d4_slab_out, Gemm gemm) {
  const size_t c_two = two_items.size();
  const size_t k_3 = three_to_two_slot.size();
  const size_t k_d4 = d4_items.size();
  if (c_two == 0 && k_d4 == 0) return;

  const size_t rows = table.ncsf(), n = table.norb(), p = n * n, pairs = p * (p + 1) / 2;
  const size_t limit = static_cast<size_t>(std::numeric_limits<int>::max());
  if (!slab || !rows || !p || !c || rows > limit || pairs > limit || fock.ndim() != n ||
      (c_two > 0 && (!ci_out || c_two * (p + 1) > limit)) ||
      (k_d4 > 0 && !d4_slab_out))
    throw std::invalid_argument("incompatible batched canonical CSF CI panels or LP64 BLAS extent");

  for (size_t s = 0; s < c_two; ++s) {
    if (!two_items[s] || !two_items[s]->has_two || two_items[s]->n != n || two_items[s]->p != p)
      throw std::invalid_argument("invalid CompactCanonicalState in contract_canonical_batch");
  }
  for (size_t lt = 0; lt < k_3; ++lt) {
    const size_t slot = three_to_two_slot[lt];
    if (slot >= c_two || !two_items[slot]->has_three)
      throw std::invalid_argument("invalid three_to_two_slot in contract_canonical_batch");
  }
  for (size_t kd = 0; kd < k_d4; ++kd) {
    if (!d4_items[kd] || !d4_items[kd]->nonzero || d4_items[kd]->n != n || d4_items[kd]->p != p)
      throw std::invalid_argument("invalid CompactRdm4Can in contract_canonical_batch");
  }

  slab = std::min<size_t>(slab, rows);
  const size_t nslabs = (rows + slab - 1) / slab;
  const int wt = ::bagel::thread_budget::worker_threads();
  const bool use_slab_par = (wt > 1 && nslabs >= 2);
  const int slab_nth = use_slab_par ? std::min<int>(wt, static_cast<int>(nslabs)) : 1;

  // Compact triangle prefix offsets c_off[z] = z*(z+1)*(z+2)/6 and rev[q] for Direct4 scatter.
  std::vector<size_t> c_off(p + 1, 0);
  for (size_t z = 0; z < p; ++z)
    c_off[z + 1] = c_off[z] + (z + 1) * (z + 2) / 2;
  std::vector<size_t> rev(p);
  for (size_t q = 0; q < p; ++q)
    rev[q] = (q % n) * n + (q / n);

  // Independent block widths tuned to actual active RHS counts (wider N + ~3x fewer panel scans).
  const size_t bw_two = choose_canonical_bw_batched(p, c_two + k_d4);
  const size_t nblocks_two = (p + bw_two - 1) / bw_two;
  const size_t bw_three = (k_3 > 0) ? choose_canonical_bw_batched(p, k_3) : 1;
  const size_t nblocks_three = (k_3 > 0) ? (p + bw_three - 1) / bw_three : 0;

  if ((bw_two + 1) * (c_two + k_d4) > limit || (k_3 > 0 && (bw_three + 1) * k_3 > limit))
    throw std::invalid_argument("batched canonical block width exceeds LP64 BLAS extent");

  // 1. Pack fused two_blocks[g]:
  //    g < last: [CI two_blocks (dc*c_two) | D4 blocks (dc*k_d4)]
  //    g == last: [CI two_blocks (dc*c_two) | two_col0 (c_two) | D4 blocks (dc*k_d4)]
  std::vector<std::vector<double>> two_blocks(nblocks_two);
  {
    ::bagel::thread_budget::ParallelExceptionSlot exc_p;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) num_threads(wt) proc_bind(close) if (wt > 1 && nblocks_two > 1)
#endif
    for (size_t g = 0; g < nblocks_two; ++g) {
      if (exc_p.has_exception()) continue;
      exc_p.run([&]() {
        const size_t c0 = g * bw_two;
        const size_t c1 = std::min<size_t>(p, c0 + bw_two);
        const size_t dc = c1 - c0;
        const size_t nrows = c1 * (c1 + 1) / 2;
        const bool is_last = (g + 1 == nblocks_two);
        const size_t ci_cols = dc * c_two;
        const size_t col0_cols = is_last ? c_two : 0;
        const size_t d4_cols = dc * k_d4;
        const size_t total_cols = ci_cols + col0_cols + d4_cols;
        auto& blk = two_blocks[g];
        blk.assign(nrows * total_cols, 0.0);

        for (size_t lc = 0; lc < dc; ++lc) {
          const size_t c_idx = c0 + lc;
          const size_t len_c = (c_idx + 1) * (c_idx + 2) / 2;
          const size_t off_c = c_off[c_idx];
          for (size_t s = 0; s < c_two; ++s) {
            std::copy_n(two_items[s]->w3_can.data() + off_c, len_c,
                        blk.data() + (lc * c_two + s) * nrows);
          }
        }
        if (is_last && c_two > 0) {
          for (size_t s = 0; s < c_two; ++s) {
            std::copy_n(two_items[s]->two_col0.data(), pairs,
                        blk.data() + (ci_cols + s) * nrows);
          }
        }
        for (size_t kd = 0; kd < k_d4; ++kd) {
          const auto& d4c = *d4_items[kd];
          for (size_t lc = 0; lc < dc; ++lc) {
            const size_t cbar = c0 + lc;
            const size_t len_c = (cbar + 1) * (cbar + 2) / 2;
            std::copy_n(d4c.d4_can.data() + d4c.c_off[cbar], len_c,
                        blk.data() + (ci_cols + col0_cols + kd * dc + lc) * nrows);
          }
        }
      });
    }
    exc_p.rethrow_if_any();
  }

  // 2. Pack three_blocks[g] (with three_col0 fused into the final block g == nblocks_three - 1).
  std::vector<std::vector<double>> three_blocks(nblocks_three);
  bool three_is_identity = (k_3 == c_two);
  if (three_is_identity) {
    for (size_t lt = 0; lt < k_3; ++lt) {
      if (three_to_two_slot[lt] != lt) {
        three_is_identity = false;
        break;
      }
    }
  }
  if (k_3 > 0) {
    ::bagel::thread_budget::ParallelExceptionSlot exc_p3;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) num_threads(wt) proc_bind(close) if (wt > 1 && nblocks_three > 1)
#endif
    for (size_t g = 0; g < nblocks_three; ++g) {
      if (exc_p3.has_exception()) continue;
      exc_p3.run([&]() {
        const size_t c0 = g * bw_three;
        const size_t c1 = std::min<size_t>(p, c0 + bw_three);
        const size_t dc = c1 - c0;
        const size_t nrows = c1 * (c1 + 1) / 2;
        const bool is_last = (g + 1 == nblocks_three);
        const size_t t_cols = dc * k_3;
        const size_t total_cols = t_cols + (is_last ? k_3 : 0);
        auto& blk = three_blocks[g];
        blk.assign(nrows * total_cols, 0.0);
        for (size_t lc = 0; lc < dc; ++lc) {
          const size_t c_idx = c0 + lc;
          const size_t len_c = (c_idx + 1) * (c_idx + 2) / 2;
          const size_t off_c = c_off[c_idx];
          for (size_t lt = 0; lt < k_3; ++lt) {
            const auto& item = *two_items[three_to_two_slot[lt]];
            std::copy_n(item.w4_can.data() + off_c, len_c,
                        blk.data() + (lc * k_3 + lt) * nrows);
          }
        }
        if (is_last) {
          for (size_t lt = 0; lt < k_3; ++lt) {
            const auto& item = *two_items[three_to_two_slot[lt]];
            std::copy_n(item.three_col0.data(), pairs,
                        blk.data() + (t_cols + lt) * nrows);
          }
        }
      });
    }
    exc_p3.rethrow_if_any();
  }

  // 3. First excitation & transpose.
  std::vector<double> first_owned;
  const double* first_ptr = pre_first;
  if (!first_ptr) {
    first_owned.resize(rows * p);
    table.first(c, first_owned.data());
    first_ptr = first_owned.data();
  }
  std::vector<double> first_T(rows * p);
  ::bagel::csf_double_plan::transpose_first(first_ptr, rows, p, first_T.data());

  // 4. Global CI product buffers (allocated only when c_two > 0).
  std::vector<double> prod_col0(c_two * rows, 0.0);
  std::vector<double> prod_e(p * c_two * rows, 0.0);

  // 5. Primary hi-outer E_hi slab pass (shared across ALL c_two CI items + ALL k_d4 direct4 items).
  {
    const size_t max_two_scratch_cols = bw_two * (c_two + k_d4) + c_two;
    std::vector<double> slab_d4_buf;
    if (k_d4 > 0 && use_slab_par)
      slab_d4_buf.assign(nslabs * k_d4 * p, 0.0);

    ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
    #pragma omp parallel num_threads(slab_nth) proc_bind(close) if (use_slab_par)
#endif
    {
      ::bagel::thread_budget::ScopedWorkerBudget wb(use_slab_par ? 1 : wt);
      std::vector<double> panel, scratch_blk, d4_projected, d4_dots;
      exc.run([&]() {
        panel.resize(slab * pairs);
        scratch_blk.resize(slab * max_two_scratch_cols);
        if (k_d4 > 0) {
          d4_projected.resize(k_d4 * p * slab);
          d4_dots.resize(k_d4 * p * p);
        }
      });
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t b = 0; b < nslabs; ++b) {
        if (exc.has_exception() || panel.empty()) continue;
        exc.run([&]() {
          const size_t begin = b * slab;
          const size_t count = std::min<size_t>(slab, rows - begin);
          const int count_i = static_cast<int>(count);
          table.double_slab_transposed_hi_outer(first_ptr, first_T.data(), begin, count, panel.data());

          for (size_t g = 0; g < nblocks_two; ++g) {
            const size_t c0 = g * bw_two;
            const size_t c1 = std::min<size_t>(p, c0 + bw_two);
            const size_t dc = c1 - c0;
            const size_t nrows = c1 * (c1 + 1) / 2;
            const bool is_last = (g + 1 == nblocks_two);
            const size_t ci_cols = dc * c_two;
            const size_t col0_cols = is_last ? c_two : 0;
            const size_t d4_cols = dc * k_d4;
            const size_t total_cols = ci_cols + col0_cols + d4_cols;

            if (k_d4 == 0 && !is_last && c_two > 0) {
              // Direct zero-copy write into prod_e (ldc = rows)
              gemm(count_i, static_cast<int>(ci_cols), static_cast<int>(nrows),
                   panel.data(), two_blocks[g].data(), 0.0,
                   prod_e.data() + (c0 * c_two) * rows + begin, static_cast<int>(rows));
            } else {
              gemm(count_i, static_cast<int>(total_cols), static_cast<int>(nrows),
                   panel.data(), two_blocks[g].data(), 0.0,
                   scratch_blk.data(), count_i);
              for (size_t lc = 0; lc < dc; ++lc) {
                const size_t c_idx = c0 + lc;
                for (size_t s = 0; s < c_two; ++s) {
                  std::copy_n(scratch_blk.data() + (lc * c_two + s) * count, count,
                              prod_e.data() + (c_idx * c_two + s) * rows + begin);
                }
              }
              if (is_last && c_two > 0) {
                for (size_t s = 0; s < c_two; ++s) {
                  std::copy_n(scratch_blk.data() + (ci_cols + s) * count, count,
                              prod_col0.data() + s * rows + begin);
                }
              }
              for (size_t kd = 0; kd < k_d4; ++kd) {
                for (size_t lc = 0; lc < dc; ++lc) {
                  const size_t c_orig = rev[c0 + lc];
                  std::copy_n(scratch_blk.data() + (ci_cols + col0_cols + kd * dc + lc) * count, count,
                              d4_projected.data() + (kd * p + c_orig) * count);
                }
              }
            }
          }

          if (k_d4 > 0) {
            double* const d4_dst = use_slab_par ? (slab_d4_buf.data() + b * k_d4 * p) : d4_slab_out;
            direct4::add_rdm4_vjp_slab_hi_outer_batch(
                panel.data(), d4_projected.data(), count_i, static_cast<int>(p),
                k_d4, d4_dots.data(), d4_dst);
          }
        });
      }
    }
    exc.rethrow_if_any();

    if (k_d4 > 0 && use_slab_par) {
      for (size_t b = 0; b < nslabs; ++b) {
        const double* const sb = slab_d4_buf.data() + b * k_d4 * p;
        for (size_t idx = 0; idx < k_d4 * p; ++idx)
          d4_slab_out[idx] += sb[idx];
      }
    }
  }

  // Free two_blocks immediately before optional three_blocks pass
  std::vector<std::vector<double>>().swap(two_blocks);

  // 6. Optional Fock-weighted E^(f)_hi slab pass (all primary slabs finished -> safe to reuse first_T!).
  if (k_3 > 0) {
    std::vector<double> sec_owned;
    const double* sec_ptr = pre_second_fock;
    if (!sec_ptr) {
      std::vector<double> fweighted(rows);
      gemm(static_cast<int>(rows), 1, static_cast<int>(p),
           first_ptr, fock.data(), 0.0, fweighted.data(), static_cast<int>(rows));
      sec_owned.resize(rows * p);
      table.first(fweighted.data(), sec_owned.data());
#ifdef _OPENMP
      const int nth_fock = ::bagel::thread_budget::worker_threads();
      #pragma omp parallel for schedule(static) num_threads(nth_fock) proc_bind(close) if (nth_fock > 1 && rows * p >= 16384)
#endif
      for (size_t kl = 0; kl < p; ++kl) {
        const size_t k = kl % n, l = kl / n;
        double* const col = sec_owned.data() + kl * rows;
        for (size_t j = 0; j < n; ++j) {
          const double f = fock.element(l, j);
          const double* const lower = first_ptr + (k + n * j) * rows;
          for (size_t r = 0; r < rows; ++r) col[r] -= f * lower[r];
        }
      }
      sec_ptr = sec_owned.data();
    }
    ::bagel::csf_double_plan::transpose_first(sec_ptr, rows, p, first_T.data());

    const size_t max_three_scratch_cols = (bw_three + 1) * k_3;
    ::bagel::thread_budget::ParallelExceptionSlot exc3;
#ifdef _OPENMP
    #pragma omp parallel num_threads(slab_nth) proc_bind(close) if (use_slab_par)
#endif
    {
      ::bagel::thread_budget::ScopedWorkerBudget wb(use_slab_par ? 1 : wt);
      std::vector<double> panel, scratch_blk;
      exc3.run([&]() {
        panel.resize(slab * pairs);
        scratch_blk.resize(slab * max_three_scratch_cols);
      });
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t b = 0; b < nslabs; ++b) {
        if (exc3.has_exception() || panel.empty()) continue;
        exc3.run([&]() {
          const size_t begin = b * slab;
          const size_t count = std::min<size_t>(slab, rows - begin);
          const int count_i = static_cast<int>(count);
          table.double_slab_transposed_hi_outer(sec_ptr, first_T.data(), begin, count, panel.data());

          for (size_t g = 0; g < nblocks_three; ++g) {
            const size_t c0 = g * bw_three;
            const size_t c1 = std::min<size_t>(p, c0 + bw_three);
            const size_t dc = c1 - c0;
            const size_t nrows = c1 * (c1 + 1) / 2;
            const bool is_last = (g + 1 == nblocks_three);
            const size_t t_cols = dc * k_3;
            const size_t total_cols = t_cols + (is_last ? k_3 : 0);

            if (three_is_identity && !is_last) {
              gemm(count_i, static_cast<int>(t_cols), static_cast<int>(nrows),
                   panel.data(), three_blocks[g].data(), 1.0,
                   prod_e.data() + (c0 * c_two) * rows + begin, static_cast<int>(rows));
            } else {
              gemm(count_i, static_cast<int>(total_cols), static_cast<int>(nrows),
                   panel.data(), three_blocks[g].data(), 0.0,
                   scratch_blk.data(), count_i);
              for (size_t lc = 0; lc < dc; ++lc) {
                const size_t c_idx = c0 + lc;
                for (size_t lt = 0; lt < k_3; ++lt) {
                  const size_t dst_slot = three_to_two_slot[lt];
                  const double* const src = scratch_blk.data() + (lc * k_3 + lt) * count;
                  double* const dst = prod_e.data() + (c_idx * c_two + dst_slot) * rows + begin;
                  for (size_t r = 0; r < count; ++r) dst[r] += src[r];
                }
              }
              if (is_last) {
                for (size_t lt = 0; lt < k_3; ++lt) {
                  const size_t dst_slot = three_to_two_slot[lt];
                  const double* const src = scratch_blk.data() + (t_cols + lt) * count;
                  double* const dst = prod_col0.data() + dst_slot * rows + begin;
                  for (size_t r = 0; r < count; ++r) dst[r] += src[r];
                }
              }
            }
          }
        });
      }
    }
    exc3.rethrow_if_any();
  }

  std::vector<std::vector<double>>().swap(three_blocks);
  std::vector<double>().swap(first_T);

  if (c_two == 0) return;

  // 7. One-body projection across all c_two CI items.
  std::vector<double> w_one(p * c_two, 0.0);
  std::vector<double> w_zero(c_two, 0.0);
  for (size_t s = 0; s < c_two; ++s) {
    w_zero[s] = two_items[s]->zero;
    std::copy_n(two_items[s]->one.data(), p, w_one.data() + s * p);
  }
  gemm(static_cast<int>(rows), static_cast<int>(c_two), static_cast<int>(p),
       first_ptr, w_one.data(), 1.0, prod_col0.data(), static_cast<int>(rows));

  // 8. Batched CSR gather (SB=16: single pass over CSR table for up to 16 CI RHS).
  const auto& ops = table.excitations();
  const auto* const off = ops.offsets.data();
  const auto* const col = ops.columns.data();
  const double* const val = ops.values.data();
  constexpr size_t chunk = 64;
  constexpr size_t SB = 16;
  const size_t tiles = (rows - 1) / chunk + 1;
  const size_t s_blocks = (c_two + SB - 1) / SB;
#ifdef _OPENMP
  const int nth_gather = ::bagel::thread_budget::worker_threads();
  #pragma omp parallel for schedule(dynamic, 2) num_threads(nth_gather) proc_bind(close) if (nth_gather > 1 && rows * p >= 16384)
#endif
  for (size_t task = 0; task < s_blocks * tiles; ++task) {
    const size_t s0 = (task / tiles) * SB;
    const size_t ns = std::min<size_t>(SB, c_two - s0);
    const size_t begin = chunk * (task % tiles);
    const size_t end = std::min<size_t>(rows, begin + chunk);
    const size_t len = end - begin;
    double sum[SB][chunk];
    for (size_t ls = 0; ls < ns; ++ls) {
      const size_t s = s0 + ls;
      const double* const target = prod_col0.data() + s * rows;
      const double w0 = w_zero[s];
      for (size_t i = 0; i < len; ++i)
        sum[ls][i] = target[begin + i] + w0 * c[begin + i];
    }
    for (size_t ij = 0; ij < p; ++ij) {
      const size_t row_base = ij * rows;
      const double* const p0 = prod_e.data() + (ij * c_two + s0) * rows;
      for (size_t i = 0; i < len; ++i) {
        const size_t erow = row_base + begin + i;
        const auto k0 = off[erow], k1 = off[erow + 1];
        if (ns == 1) {
          double acc = 0.0;
          for (auto k = k0; k < k1; ++k) acc += val[k] * p0[col[k]];
          sum[0][i] += acc;
        } else {
          double acc[SB];
          for (size_t ls = 0; ls < ns; ++ls) acc[ls] = 0.0;
          for (auto k = k0; k < k1; ++k) {
            const double v = val[k];
            const size_t ck = static_cast<size_t>(col[k]);
            for (size_t ls = 0; ls < ns; ++ls)
              acc[ls] += v * p0[ls * rows + ck];
          }
          for (size_t ls = 0; ls < ns; ++ls) sum[ls][i] += acc[ls];
        }
      }
    }
    for (size_t ls = 0; ls < ns; ++ls) {
      const size_t s = s0 + ls;
      double* const dst = ci_out + s * rows + begin;
      for (size_t i = 0; i < len; ++i) dst[i] += factor * sum[ls][i];
    }
  }
}

// Legacy non-canonical contract preserved for compatibility.
template<class Table, class Fock, class Weights, class Gemm>
void contract(const Table& table, const std::vector<double>& c, const Fock& fock,
              const Weights& w, size_t slab, double factor, double* result, Gemm gemm,
              const int diagonal_state = -1, const bool has_three = true) {
  const size_t rows = table.ncsf(), n = table.norb(), p = n*n, pairs = p*(p+1)/2;
  const size_t states = w.zero.size(), panel_w = p + 1, rhs = panel_w * states;
  const bool narrow_three = (diagonal_state >= 0 && static_cast<size_t>(diagonal_state) < states);
  const size_t diag_col = narrow_three ? static_cast<size_t>(diagonal_state) * panel_w : 0;
  const size_t limit = std::numeric_limits<int>::max();
  if (!slab || !rows || !states || c.size()!=rows || rows>limit || pairs>limit || rhs>limit ||
      w.two.ndim()!=pairs || w.two.mdim()!=rhs ||
      (has_three && (w.three.ndim()!=pairs || w.three.mdim()!=rhs)) ||
      w.one.ndim()!=p || w.one.mdim()!=states || fock.ndim()!=n)
    throw std::invalid_argument("incompatible CSF CI panels or LP64 BLAS extent");
  slab = std::min(slab,rows);
  std::vector<double> first, first_T(rows*p), second_fock, second_fock_T;
  table.first(c,first);
  ::bagel::csf_double_plan::transpose_first(first.data(), rows, p, first_T.data());
  if (has_three) {
    // X_kl = E_kl (sum_ij f_ij E_ij c) - sum_j f_lj E_kj c.
    std::vector<double> fweighted(rows);
    gemm(rows,1,p,first.data(),fock.data(),0.0,fweighted.data(),rows);
    table.first(fweighted,second_fock);
#ifdef _OPENMP
    const int nth_fock = ::bagel::thread_budget::worker_threads();
    #pragma omp parallel for schedule(static) num_threads(nth_fock) proc_bind(close) if (nth_fock > 1 && rows*p >= 16384)
#endif
    for (size_t kl=0; kl<p; ++kl) {
      const auto k=kl%n, l=kl/n;
      double* col=second_fock.data()+kl*rows;
      for (size_t j=0; j<n; ++j) {
        const double f=fock.element(l,j);
        const double* lower=first.data()+(k+n*j)*rows;
        for (size_t r=0; r<rows; ++r) col[r]-=f*lower[r];
      }
    }
    second_fock_T.resize(rows*p);
    ::bagel::csf_double_plan::transpose_first(second_fock.data(), rows, p, second_fock_T.data());
  }

  // Store P in global CSF order, so the final sparse generator can gather from
  // any source row. Recycle one slab for both normal-ordered projections.
  std::vector<double> product(rows*rhs);
  {
    std::vector<double> panel(slab*pairs);
    for (size_t begin=0; begin<rows; begin+=slab) {
      const size_t count=std::min(slab,rows-begin);
      table.double_slab_transposed(first.data(),first_T.data(),begin,count,panel.data());
      gemm(count,rhs,pairs,panel.data(),w.two.data(),0.0,product.data()+begin,rows);
      if (has_three) {
        table.double_slab_transposed(second_fock.data(),second_fock_T.data(),begin,count,panel.data());
        if (narrow_three)
          gemm(count,panel_w,pairs,panel.data(),w.three.data()+pairs*diag_col,1.0,product.data()+begin+rows*diag_col,rows);
        else
          gemm(count,rhs,pairs,panel.data(),w.three.data(),1.0,product.data()+begin,rows);
      }
    }
  }
  for (size_t s=0; s<states; ++s)
    gemm(rows,1,p,first.data(),w.one.element_ptr(0,s),1.0,product.data()+s*(p+1)*rows,rows);

  const auto& ops=table.excitations();
  const auto* const off=ops.offsets.data();
  const auto* const col=ops.columns.data();
  const double* const val=ops.values.data();
  constexpr size_t chunk=64;
  constexpr size_t SB=8;
  const size_t tiles=(rows-1)/chunk+1;
  const size_t s_blocks=(states+SB-1)/SB;
  const size_t stride_s=(p+1)*rows;
#ifdef _OPENMP
  const int nth_gather = ::bagel::thread_budget::worker_threads();
  #pragma omp parallel for schedule(dynamic, 2) num_threads(nth_gather) proc_bind(close) if (nth_gather > 1 && rows*p >= 16384)
#endif
  for (size_t task=0; task<s_blocks*tiles; ++task) {
    const size_t s0=(task/tiles)*SB;
    const size_t ns=std::min<size_t>(SB, states-s0);
    const size_t begin=chunk*(task%tiles), end=std::min<size_t>(rows, begin+chunk);
    const size_t len=end-begin;
    double sum[SB][chunk];
    for (size_t ls=0; ls<ns; ++ls) {
      const size_t s=s0+ls;
      const double* const target=product.data()+s*stride_s;
      const double w0=w.zero[s];
      for (size_t i=0; i<len; ++i)
        sum[ls][i]=target[begin+i]+w0*c[begin+i];
    }
    for (size_t ij=0; ij<p; ++ij) {
      const size_t row_base=ij*rows;
      const double* const p0=product.data()+s0*stride_s+(1+ij)*rows;
      for (size_t i=0; i<len; ++i) {
        const size_t erow=row_base+begin+i;
        const auto k0=off[erow], k1=off[erow+1];
        if (ns==1) {
          double acc=0.0;
          for (auto k=k0; k<k1; ++k) acc+=val[k]*p0[col[k]];
          sum[0][i]+=acc;
        } else {
          double acc[SB];
          for (size_t ls=0; ls<ns; ++ls) acc[ls]=0.0;
          for (auto k=k0; k<k1; ++k) {
            const double v=val[k];
            const size_t ck=static_cast<size_t>(col[k]);
            for (size_t ls=0; ls<ns; ++ls)
              acc[ls]+=v*p0[ls*stride_s+ck];
          }
          for (size_t ls=0; ls<ns; ++ls) sum[ls][i]+=acc[ls];
        }
      }
    }
    for (size_t ls=0; ls<ns; ++ls) {
      const size_t s=s0+ls;
      double* const dst=result+s*rows+begin;
      for (size_t i=0; i<len; ++i) dst[i]+=factor*sum[ls][i];
    }
  }
}
} // namespace csf_ci
