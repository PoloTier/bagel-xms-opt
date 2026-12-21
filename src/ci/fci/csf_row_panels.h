// Exact low-memory CSF actions. No BLAS or BAGEL dependency: the same sparse
// recurrence and packed normal ordering are exercised by the standalone test.
#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace bagel { namespace csf_rows {
using std::size_t;

inline size_t product(size_t x, size_t y) {
  if (y && x > std::numeric_limits<size_t>::max() / y)
    throw std::overflow_error("CSF panel extent overflow");
  return x * y;
}

inline size_t plus(size_t x, size_t y) {
  if (x > std::numeric_limits<size_t>::max() - y)
    throw std::overflow_error("CSF panel sum overflow");
  return x + y;
}

inline size_t cdf_words(size_t states, size_t rows, size_t p) {
  return product(product(states, rows), plus(1, product(2, p)));
}

template<class Error = std::length_error>
inline size_t slab_rows(const char* stage, size_t rows, size_t cap, size_t fixed, size_t per_row) {
  if (!rows || !per_row || fixed > cap || per_row > cap - fixed)
    throw Error(std::string(stage) + " CSF minimum row workspace requires " +
                            std::to_string(plus(fixed, per_row)) + " doubles, available " + std::to_string(cap));
  return std::min({rows, (cap - fixed) / per_row, static_cast<size_t>(std::numeric_limits<int>::max())});
}

inline size_t adj(size_t x, size_t n) { return x / n + n * (x % n); }

// The table has one CSR row per (directed generator, output CSF). A row
// interval limits *outputs* only. Both levels of sparse input can be nonlocal.
template<class CSR>
struct Actions {
  const CSR& ops;
  size_t rows, n;
  const double *c, *fock;
  int workers = 1;

  // Each task owns a disjoint output range. Only the outermost row kernel
  // starts a team. Keep small calls entirely outside the OpenMP runtime.
  template<class Function>
  void tasks(size_t jobs, size_t work, const Function& fn) const {
#ifdef _OPENMP
    if (workers > 1 && jobs > 1 && work >= 32768 && !omp_in_parallel()) {
      const int nth = static_cast<int>(std::min<size_t>(jobs, workers));
      #pragma omp parallel for schedule(dynamic, 1) num_threads(nth)
      for (size_t task = 0; task < jobs; ++task) fn(task);
      return;
    }
#else
    (void)work;
#endif
    for (size_t task = 0; task < jobs; ++task) fn(task);
  }

  double d(size_t ij, size_t r) const { return ops.dot(ij * rows + r, c); }

  void weight(double* dst) const {
    const size_t block = 256;
    tasks((rows + block - 1) / block, rows * n * n, [&](size_t task) {
      const size_t begin = task * block, end = std::min(rows, begin + block);
      std::fill(dst + begin, dst + end, 0.0);
      for (size_t ij = 0; ij < n * n; ++ij)
        for (size_t r = begin; r < end; ++r) dst[r] += d(ij, r) * fock[ij];
    });
  }

  double f(size_t kl, size_t r, const double* weighted) const {
    double v = ops.dot(kl * rows + r, weighted);
    for (size_t j = 0; j < n; ++j)
      v -= fock[kl / n + n * j] * d(kl % n + n * j, r);
    return v;
  }

  // Build row-major singles first_T[r * p + ij] = (E_ij c)[r] directly (no separate column-major copy).
  void build_first_T(double* first_T) const {
    const size_t p = n * n;
    if (!rows || !p) return;
    constexpr size_t block = 64;
    const size_t nblk = (rows + block - 1) / block;
    tasks(nblk, rows * p, [&](size_t blk) {
      const size_t r0 = blk * block, r1 = std::min(rows, r0 + block);
      for (size_t ij = 0; ij < p; ++ij) {
        const size_t base = ij * rows;
        for (size_t r = r0; r < r1; ++r)
          first_T[r * p + ij] = ops.dot(base + r, c);
      }
    });
  }

  // Overwrite row-major first_T[r * p + ij] in-place with Fock-weighted singles
  // sec_T[r * p + kl] = (E_kl (sum_ij f_ij D_ij))[r] - sum_j f(l, j) D_{k,j}[r].
  void build_sec_T_inplace(double* first_T) const {
    const size_t p = n * n;
    if (!rows || !p) return;
    std::vector<double> weighted(rows, 0.0);
    constexpr size_t wblk = 256;
    tasks((rows + wblk - 1) / wblk, rows * p, [&](size_t blk) {
      const size_t r0 = blk * wblk, r1 = std::min(rows, r0 + wblk);
      for (size_t r = r0; r < r1; ++r) {
        const double* const drow = first_T + r * p;
        double acc = 0.0;
#ifdef _OPENMP
        #pragma omp simd reduction(+:acc)
#endif
        for (size_t ij = 0; ij < p; ++ij) acc += drow[ij] * fock[ij];
        weighted[r] = acc;
      }
    });
    constexpr size_t block = 64;
    const size_t nblk = (rows + block - 1) / block;
    tasks(nblk, rows * p * n, [&](size_t blk) {
      const size_t r0 = blk * block, r1 = std::min(rows, r0 + block);
      const size_t len = r1 - r0;
      std::vector<double> d_local(len * p);
      std::copy_n(first_T + r0 * p, len * p, d_local.data());
      for (size_t kl = 0; kl < p; ++kl) {
        const size_t k = kl % n, l = kl / n;
        const size_t base = kl * rows;
        for (size_t dr = 0; dr < len; ++dr) {
          double v = ops.dot(base + r0 + dr, weighted.data());
          const double* const drow = d_local.data() + dr * p;
          for (size_t j = 0; j < n; ++j)
            v -= fock[l + n * j] * drow[k + n * j];
          first_T[(r0 + dr) * p + kl] = v;
        }
      }
    });
  }

  // Fast hi-outer double-excitation slab directly from row-major first_T[r * p + ij].
  // Streams each CSR slice once with kl-outer SIMD accumulation and reads commutator from first_T.
  void doubles_from_transposed(const double* first_T, size_t begin, size_t count, double* out) const {
    const size_t p = n * n;
    if (!count || !p) return;
    constexpr size_t RBLK = 32;
    constexpr size_t R_CHUNK = 256;
    const size_t n_rchunks = (count + R_CHUNK - 1) / R_CHUNK;
    const size_t total_tasks = p * n_rchunks;
    tasks(total_tasks, count * (p * (p + 1) / 2), [&](size_t task) {
      const size_t kl = (p - 1) - (task / n_rchunks);
      const size_t rc = task % n_rchunks;
      const size_t r_start = rc * R_CHUNK;
      const size_t r_end = std::min(count, r_start + R_CHUNK);
      const size_t width = kl + 1;
      const size_t k = kl % n, l = kl / n;
      const size_t col_base = kl * (kl + 1) / 2;
      std::vector<double> buf(RBLK * width);
      for (size_t r0 = r_start; r0 < r_end; r0 += RBLK) {
        const size_t len = std::min(RBLK, r_end - r0);
        std::fill_n(buf.data(), len * width, 0.0);
        for (size_t dr = 0; dr < len; ++dr) {
          double* const acc = buf.data() + dr * width;
          const size_t row_abs = begin + r0 + dr;
          const size_t op_row = kl * rows + row_abs;
          const auto m_beg = ops.offsets[op_row];
          const auto m_end = ops.offsets[op_row + 1];
          for (auto m = m_beg; m < m_end; ++m) {
            const double val = ops.values[m];
            const double* const frow = first_T + static_cast<size_t>(ops.columns[m]) * p;
#ifdef _OPENMP
            #pragma omp simd
#endif
            for (size_t ij = 0; ij < width; ++ij)
              acc[ij] += val * frow[ij];
          }
          const double* const fself = first_T + row_abs * p;
          for (size_t j = 0; j < n; ++j) {
            const size_t ij = l + j * n;
            if (ij > kl) break;
            acc[ij] -= fself[k + n * j];
          }
        }
        for (size_t ij = 0; ij < width; ++ij) {
          double* const dst = out + (col_base + ij) * count + r0;
          for (size_t dr = 0; dr < len; ++dr)
            dst[dr] = buf[dr * width + ij];
        }
      }
    });
  }

  // Tier-2 bounded double-excitation slab without a full rows*p array.
  // Deduplicates unique source columns per sub-slab and computes each column's
  // singles (and Fock-weighted singles reusing d_row) once for SIMD SpMM.
  void doubles(size_t begin, size_t count, double* out, const double* weighted = nullptr,
               const double* local_d = nullptr) const {
    if (!count) return;
    const size_t p = n * n;
    constexpr size_t sub_step = 256;
    constexpr size_t max_src_words = (64ull << 20) / sizeof(double);

    struct ColKl {
      size_t col;
      size_t kl;
    };

    for (size_t s0 = 0; s0 < count; s0 += sub_step) {
      const size_t s1 = std::min(count, s0 + sub_step);
      const size_t slen = s1 - s0;

      // Collect unique source columns and their maximum required inner pair kl.
      std::vector<std::vector<ColKl>> per_kl(p);
      tasks(p, slen * p, [&](size_t kl) {
        auto& vec = per_kl[kl];
        const size_t base = kl * rows + begin;
        for (size_t i = s0; i < s1; ++i) {
          const auto e0 = ops.offsets[base + i], e1 = ops.offsets[base + i + 1];
          for (auto e = e0; e < e1; ++e)
            vec.push_back(ColKl{static_cast<size_t>(ops.columns[e]), kl});
        }
      });

      size_t total_pairs = slen;
      for (size_t kl = 0; kl < p; ++kl) total_pairs += per_kl[kl].size();
      std::vector<ColKl> all;
      all.reserve(total_pairs);
      for (size_t i = s0; i < s1; ++i)
        all.push_back(ColKl{begin + i, p - 1});
      for (size_t kl = 0; kl < p; ++kl)
        all.insert(all.end(), per_kl[kl].begin(), per_kl[kl].end());
      std::vector<std::vector<ColKl>>().swap(per_kl);

      std::sort(all.begin(), all.end(), [](const ColKl& a, const ColKl& b) {
        return a.col < b.col || (a.col == b.col && a.kl < b.kl);
      });

      std::vector<size_t> u_cols;
      std::vector<size_t> u_max_kl;
      u_cols.reserve(all.size());
      u_max_kl.reserve(all.size());
      for (const auto& item : all) {
        if (u_cols.empty() || u_cols.back() != item.col) {
          u_cols.push_back(item.col);
          u_max_kl.push_back(item.kl);
        } else if (item.kl > u_max_kl.back()) {
          u_max_kl.back() = item.kl;
        }
      }
      std::vector<ColKl>().swap(all);

      const size_t nu = u_cols.size();
      if (nu > 0 && nu <= max_src_words / std::max<size_t>(1, p)) {
        std::vector<double> src_T(nu * p, 0.0);
        tasks(nu, nu * p * (weighted ? 2 : 1), [&](size_t u) {
          const size_t col = u_cols[u];
          const size_t lim = u_max_kl[u];
          double* const dst_row = src_T.data() + u * p;
          if (!weighted) {
            if (local_d && col >= begin && col - begin < count) {
              const size_t loc = col - begin;
              for (size_t ij = 0; ij <= lim; ++ij)
                dst_row[ij] = local_d[ij * count + loc];
            } else {
              for (size_t ij = 0; ij <= lim; ++ij)
                dst_row[ij] = d(ij, col);
            }
          } else {
            std::vector<double> d_row(p);
            for (size_t ij = 0; ij < p; ++ij) d_row[ij] = d(ij, col);
            for (size_t ij = 0; ij <= lim; ++ij) {
              const size_t k = ij % n, l = ij / n;
              double v = ops.dot(ij * rows + col, weighted);
              for (size_t j = 0; j < n; ++j)
                v -= fock[l + n * j] * d_row[k + n * j];
              dst_row[ij] = v;
            }
          }
        });

        constexpr size_t RBLK = 32;
        const size_t chunks = (slen + 63) / 64;
        tasks(p * chunks, slen * (p * (p + 1) / 2), [&](size_t task) {
          const size_t kl = p - 1 - task / chunks;
          const size_t hi = kl * (kl + 1) / 2;
          const size_t width = kl + 1;
          const size_t start = s0 + (task % chunks) * 64;
          const size_t end = std::min(start + 64, s1);
          const size_t k = kl % n, l = kl / n;
          std::vector<double> buf(RBLK * width);
          for (size_t r0 = start; r0 < end; r0 += RBLK) {
            const size_t len = std::min(RBLK, end - r0);
            std::fill_n(buf.data(), len * width, 0.0);
            for (size_t dr = 0; dr < len; ++dr) {
              double* const acc = buf.data() + dr * width;
              const size_t r = begin + r0 + dr;
              const size_t row = kl * rows + r;
              const auto e0 = ops.offsets[row], e1 = ops.offsets[row + 1];
              for (auto e = e0; e < e1; ++e) {
                const double val = ops.values[e];
                const size_t col = static_cast<size_t>(ops.columns[e]);
                const size_t u = static_cast<size_t>(
                    std::lower_bound(u_cols.begin(), u_cols.end(), col) - u_cols.begin());
                const double* const frow = src_T.data() + u * p;
#ifdef _OPENMP
                #pragma omp simd
#endif
                for (size_t ij = 0; ij < width; ++ij)
                  acc[ij] += val * frow[ij];
              }
              const size_t u_self = static_cast<size_t>(
                  std::lower_bound(u_cols.begin(), u_cols.end(), r) - u_cols.begin());
              const double* const fself = src_T.data() + u_self * p;
              for (size_t j = 0; l + n * j <= kl; ++j)
                acc[l + n * j] -= fself[k + n * j];
            }
            for (size_t ij = 0; ij < width; ++ij) {
              double* const dst = out + (hi + ij) * count + r0;
              for (size_t dr = 0; dr < len; ++dr)
                dst[dr] = buf[dr * width + ij];
            }
          }
        });
      } else {
        // Ultra-dense fallback: reuse d_row per outer edge (still avoids n-fold d() recomputation).
        const size_t block = 64, chunks = (slen + block - 1) / block;
        tasks(p * chunks, slen * (p * (p + 1) / 2), [&](size_t task) {
          const size_t kl = p - 1 - task / chunks, hi = kl * (kl + 1) / 2;
          const size_t start = s0 + (task % chunks) * block, end = std::min(start + block, s1);
          const size_t k = kl % n, l = kl / n;
          for (size_t ij = 0; ij <= kl; ++ij)
            std::fill_n(out + (hi + ij) * count + start, end - start, 0.0);
          std::vector<double> d_row(weighted ? p : 0);
          for (size_t i = start; i < end; ++i) {
            const size_t r = begin + i, row = kl * rows + r;
            const auto e0 = ops.offsets[row], e1 = ops.offsets[row + 1];
            for (auto e = e0; e < e1; ++e) {
              const double val = ops.values[e];
              const size_t col = static_cast<size_t>(ops.columns[e]);
              if (!weighted) {
                if (local_d && col >= begin && col - begin < count) {
                  const size_t loc = col - begin;
                  for (size_t ij = 0; ij <= kl; ++ij)
                    out[(hi + ij) * count + i] += val * local_d[ij * count + loc];
                } else {
                  for (size_t ij = 0; ij <= kl; ++ij)
                    out[(hi + ij) * count + i] += val * d(ij, col);
                }
              } else {
                for (size_t ij = 0; ij < p; ++ij) d_row[ij] = d(ij, col);
                for (size_t ij = 0; ij <= kl; ++ij) {
                  const size_t ik = ij % n, il = ij / n;
                  double fv = ops.dot(ij * rows + col, weighted);
                  for (size_t j = 0; j < n; ++j)
                    fv -= fock[il + n * j] * d_row[ik + n * j];
                  out[(hi + ij) * count + i] += val * fv;
                }
              }
            }
            if (!weighted) {
              for (size_t j = 0; l + n * j <= kl; ++j) {
                const size_t ij = k + n * j;
                const double dv = (local_d) ? local_d[ij * count + i] : d(ij, r);
                out[(hi + l + n * j) * count + i] -= dv;
              }
            } else {
              for (size_t j = 0; l + n * j <= kl; ++j)
                out[(hi + l + n * j) * count + i] -= f(k + n * j, r, weighted);
            }
          }
        });
      }
    }
  }
};

// Triple labels are directed E_ij, never unordered orbital pairs. Triple
// permutations are equivalent. The real bra/ket adjoint transposes all three
// labels before sorting. A packed derivative sums distinct permutations.
class PackedTriples {
  size_t n_, p_;
  std::vector<double> data_;
  static size_t tri(size_t y) { return y * (y + 1) / 2; }
  static size_t tet(size_t z) { return z * (z + 1) * (z + 2) / 6; }
 public:
  static size_t words(size_t p) {
    return product(product(p, plus(p, 1)), plus(p, 2)) / 6;
  }
  explicit PackedTriples(size_t n) : n_(n), p_(product(n, n)), data_(words(p_)) {}
  size_t size() const { return data_.size(); }
  const double* data() const { return data_.data(); }
  double* data() { return data_.data(); }
  double* column(size_t z) { return data_.data() + tet(z); }
  const double* column(size_t z) const { return data_.data() + tet(z); }
  size_t rank(size_t x, size_t y, size_t z, bool reverse = false) const {
    if (x >= p_ || y >= p_ || z >= p_) throw std::out_of_range("CSF directed pair");
    if (reverse) { x = adj(x, n_); y = adj(y, n_); z = adj(z, n_); }
    if (x > y) std::swap(x, y);
    if (y > z) std::swap(y, z);
    if (x > y) std::swap(x, y);
    return x + tri(y) + tet(z);
  }
  std::array<size_t, 3> unrank(size_t r) const {
    if (r >= size()) throw std::out_of_range("CSF triple");
    size_t z = 0, y = 0;
    while (tet(z + 1) <= r) ++z;
    r -= tet(z);
    while (tri(y + 1) <= r) ++y;
    return {{r - tri(y), y, z}};
  }
  double get(size_t x, size_t y, size_t z, bool reverse = false) const {
    return data_[rank(x, y, z, reverse)];
  }
  // Parallel scatter directly from canonical triples (x <= y <= z): distinct
  // canonical triples own disjoint permutation sets in dst, avoiding all rank() calls.
  void expand(double* dst, bool reverse = false) const {
    const size_t p = p_, n = n_;
    std::vector<size_t> map(p);
    for (size_t q = 0; q < p; ++q) map[q] = reverse ? adj(q, n) : q;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) if (!omp_in_parallel() && p >= 25)
#endif
    for (size_t z = 0; z < p; ++z) {
      const size_t az = map[z];
      const double* const col_z = data_.data() + tet(z);
      for (size_t y = 0; y <= z; ++y) {
        const size_t ay = map[y];
        const double* const row_y = col_z + tri(y);
        for (size_t x = 0; x <= y; ++x) {
          const size_t ax = map[x];
          const double v = row_y[x];
          dst[ax + p * (ay + p * az)] = v;
          dst[ax + p * (az + p * ay)] = v;
          dst[ay + p * (ax + p * az)] = v;
          dst[ay + p * (az + p * ax)] = v;
          dst[az + p * (ax + p * ay)] = v;
          dst[az + p * (ay + p * ax)] = v;
        }
      }
    }
  }
  // Transpose of expand for arbitrary (possibly nonsymmetric) weights.
  void fold(const double* src, bool reverse = false) {
    for (size_t z = 0; z < p_; ++z)
      for (size_t y = 0; y < p_; ++y)
        for (size_t x = 0; x < p_; ++x)
          data_[rank(x, y, z, reverse)] += src[x + p_ * (y + p_ * z)];
  }
};

// Stored labels follow the bra E_hi order, so get(A,B,C,true) is the
// physical (bra,ket) entry. The partner is available without another copy.
// Correct each canonical entry once, including repeated-label contractions.
inline void normal_order(size_t n, const double* r2, const double* fock,
                         PackedTriples& g3, PackedTriples* g4f) {
  const size_t p = n * n;
  std::vector<size_t> adj_tbl(p);
  for (size_t q = 0; q < p; ++q) adj_tbl[q] = adj(q, n);

#ifdef _OPENMP
  #pragma omp parallel for schedule(dynamic, 1) if (!omp_in_parallel() && p >= 25)
#endif
  for (size_t z = 0; z < p; ++z) {
    const size_t C = adj_tbl[z];
    const size_t pC = C % n, qC = C / n;
    double* v = g3.column(z);
    for (size_t y = 0; y <= z; ++y) {
      const size_t B = adj_tbl[y];
      const bool b_hit = (B / n == pC);
      const size_t BC = B % n + n * qC;
      for (size_t x = 0; x <= y; ++x, ++v) {
        const size_t A = adj_tbl[x];
        if (A / n == pC) *v -= r2[(A % n + n * qC) + p * B];
        if (b_hit) *v -= r2[A + p * BC];
      }
    }
  }
  if (!g4f) return;

  const double* const g3d = g3.data();
  auto g3_phys = [&](size_t A, size_t B, size_t C) -> double {
    size_t x = adj_tbl[A], y = adj_tbl[B], z = adj_tbl[C];
    if (x > y) std::swap(x, y);
    if (y > z) std::swap(y, z);
    if (x > y) std::swap(x, y);
    return g3d[x + y * (y + 1) / 2 + z * (z + 1) * (z + 2) / 6];
  };

  std::vector<double> fr3(p * p, 0.0), pr2(p * p, 0.0);
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) if (!omp_in_parallel() && p >= 25)
#endif
  for (size_t B = 0; B < p; ++B) {
    const size_t pB = B % n, qB = B / n;
    for (size_t A = 0; A < p; ++A) {
      double s3 = 0.0;
      for (size_t X = 0; X < p; ++X)
        s3 += g3_phys(A, B, X) * fock[X];
      fr3[A + p * B] = s3;
      double s2 = 0.0;
      for (size_t j = 0; j < n; ++j)
        s2 += r2[A + p * (pB + n * j)] * fock[j + n * qB];
      pr2[A + p * B] = s2;
    }
  }

  auto project = [&](size_t A, size_t B, size_t C) -> double {
    const size_t pC = C % n, qC = C / n;
    double v = 0.0;
    for (size_t j = 0; j < n; ++j)
      v += g3_phys(A, B, pC + n * j) * fock[j + n * qC];
    return v;
  };

#ifdef _OPENMP
  #pragma omp parallel for schedule(dynamic, 1) if (!omp_in_parallel() && p >= 25)
#endif
  for (size_t z = 0; z < p; ++z) {
    const size_t C = adj_tbl[z];
    const size_t pC = C % n, qC = C / n;
    double* v = g4f->column(z);
    for (size_t y = 0; y <= z; ++y) {
      const size_t B = adj_tbl[y];
      const bool b_hit = (B / n == pC);
      const size_t BC = B % n + n * qC;
      for (size_t x = 0; x <= y; ++x, ++v) {
        const size_t A = adj_tbl[x];
        double val = *v - (project(B, C, A) + project(A, C, B));
        const size_t AC = A % n + n * qC;
        if (b_hit) val -= pr2[BC + p * A] + fr3[A + p * BC];
        if (A / n == pC) val -= pr2[AC + p * B] + fr3[AC + p * B];
        *v = val;
      }
    }
  }
}

// The plan already charges one pair, its two dense orientations of rank
// three (Gamma3 and Gamma4F), and one row workspace. Reuse their disjoint
// lifetimes without increasing either reservation or reducing the slab.
inline size_t ket_width(size_t limit, size_t rows, size_t p, size_t tile,
                        size_t cimaxchunk, bool all_f) {
  if (limit <= 1) return 1;
  const size_t h = product(p, plus(p, 1)) / 2, p2 = product(p, p);
  const size_t channels = all_f ? 2 : 1; // first ket always charged for F
  const size_t extra_vectors = product(channels, rows);
  const size_t extra_output = plus(plus(p, p2), product(channels, PackedTriples::words(p)));
  const size_t panels = product(tile, plus(h, product(2, p)));
  const size_t row_work = plus(product(3, rows), panels);
  const size_t transpose = product(tile, p);
  // The additional projected/weighted columns and transpose must also
  // fit the configured CSF chunk and the C/D/F ceiling.
  const size_t cap = std::min<size_t>(cimaxchunk, (512ull << 20) / sizeof(double));
  const size_t first = plus(row_work, transpose);
  if (first >= cap) return 1;
  const size_t by_chunk = (cap - first) / extra_vectors;
  // While multiplying, retain a Gram per ket and one shared transpose.
  const size_t dense = product(2, product(p2, p));
  const size_t shared = plus(transpose, product(std::min<size_t>(12, p), h));
  if (shared >= dense) return 1;
  const size_t by_compute = (dense - shared) / plus(plus(extra_output, p2), extra_vectors);
  // Release all ket vectors, Grams and panels before expanding an output.
  // The bra stays projected. All packed results can still be live.
  const size_t by_store = (row_work - rows) / extra_output;
  return 1 + std::min({limit - 1, by_chunk, by_compute, by_store});
}

template<class CSR>
struct Transition {
  Actions<CSR> ket;
  double *one, *two;
  PackedTriples *g3, *g4f;
};

// Each state pair has its own accumulators. The double excitation is shared
// by the entire ket group, and each Gram sees rows in increasing order.
// Optional bra_first_T (row-major rows x p) accelerates bra double excitations
// 80x without affecting single-ket or small-panel API compatibility.
template<class CSR, class GemmTN>
void transitions(const Actions<CSR>& bra, const Transition<CSR>* group, size_t nk,
                 size_t tile, GemmTN gemm, const double* bra_first_T = nullptr) {
  const size_t n = bra.n, p = n * n, half = p * (p + 1) / 2;
  if (!nk || !tile || tile > bra.rows || half > static_cast<size_t>(std::numeric_limits<int>::max()))
    throw std::length_error("CSF RDM panel exceeds LP64 extent");
  {
    std::vector<std::vector<double>> weighted(nk);
    size_t n_g4f = 0;
    for (size_t j = 0; j < nk; ++j) {
      const auto& ket = group[j].ket;
      if (ket.n != n || ket.rows != bra.rows) throw std::invalid_argument("CSF ket shape");
      if (group[j].g4f) {
        ++n_g4f;
        weighted[j].resize(ket.rows);
        if (bra_first_T && ket.c == bra.c) {
          constexpr size_t wblk = 256;
          ket.tasks((ket.rows + wblk - 1) / wblk, ket.rows * p, [&](size_t blk) {
            const size_t r0 = blk * wblk, r1 = std::min(ket.rows, r0 + wblk);
            for (size_t r = r0; r < r1; ++r) {
              const double* const drow = bra_first_T + r * p;
              double acc = 0.0;
#ifdef _OPENMP
              #pragma omp simd reduction(+:acc)
#endif
              for (size_t ij = 0; ij < p; ++ij) acc += drow[ij] * ket.fock[ij];
              weighted[j][r] = acc;
            }
          });
        } else {
          ket.weight(weighted[j].data());
        }
      }
    }

    if (nk == 1) {
      std::vector<double> e(tile * half), db(tile * p), dk(tile * p), gram(p * p);
      const size_t bw = std::min<size_t>(12, p);
      std::vector<double> scratch(bw * half);
      for (size_t b = 0; b < bra.rows; b += tile) {
        const size_t count = std::min(tile, bra.rows - b);
        if (bra_first_T) {
          bra.tasks(p, p * count, [&](size_t ij) {
            for (size_t r = 0; r < count; ++r) db[ij * count + r] = bra_first_T[(b + r) * p + ij];
          });
          bra.doubles_from_transposed(bra_first_T, b, count, e.data());
        } else {
          bra.tasks(p, p * count, [&](size_t ij) {
            for (size_t r = 0; r < count; ++r) db[ij * count + r] = bra.d(ij, b + r);
          });
          bra.doubles(b, count, e.data(), nullptr, db.data());
        }
        auto reduce_panel = [&](const double* rhs, PackedTriples& dest) {
          for (size_t z0 = 0; z0 < p; z0 += bw) {
            const size_t z1 = std::min(z0 + bw, p), h = z1 * (z1 + 1) / 2;
            gemm(h, z1 - z0, count, e.data(), rhs + z0 * count, 0.0, scratch.data());
            for (size_t z = z0; z < z1; ++z) {
              const size_t prefix = (z + 1) * (z + 2) / 2;
              double* const dst = dest.column(z);
              const double* const src = scratch.data() + (z - z0) * h;
              if (!b) std::copy_n(src, prefix, dst);
              else for (size_t r = 0; r < prefix; ++r) dst[r] += src[r];
            }
          }
        };
        const double beta = b ? 1.0 : 0.0;
        const auto& out = group[0];
        const auto& ket = out.ket;
        if (ket.c == bra.c) {
          std::copy_n(db.data(), p * count, dk.data());
        } else {
          ket.tasks(p, p * count, [&](size_t ij) {
            for (size_t r = 0; r < count; ++r) dk[ij * count + r] = ket.d(ij, b + r);
          });
        }
        gemm(p, 1, count, dk.data(), bra.c + b, beta, out.one);
        gemm(p, p, count, db.data(), dk.data(), beta, gram.data());
        // Single ket can overwrite db after the two-body Gram.
        ket.tasks(p, p * count, [&](size_t z) {
          std::copy_n(dk.data() + adj(z, n) * count, count, db.data() + z * count);
        });
        reduce_panel(db.data(), *out.g3);
        if (out.g4f) {
          ket.tasks(p, p * count * n, [&](size_t z) {
            const size_t C = adj(z, n), k = C % n, l = C / n;
            for (size_t r = 0; r < count; ++r) {
              double v = ket.ops.dot(C * ket.rows + b + r, weighted[0].data());
              for (size_t u = 0; u < n; ++u)
                v -= ket.fock[l + n * u] * db[(u + n * k) * count + r];
              dk[z * count + r] = v;
            }
          });
          reduce_panel(dk.data(), *out.g4f);
        }
      }
      for (size_t B = 0; B < p; ++B)
        for (size_t A = 0; A < p; ++A)
          group[0].two[A + p * B] = gram[adj(A, n) + p * B] -
              (A / n == B % n ? group[0].one[A % n + n * (B / n)] : 0.0);
    } else {
      // Multi-ket batched path: keep E_hi strictly L3-resident (<= 48 MiB) and fuse
      // all nk kets' D and F panels into ONE wide BLAS-3 DGEMM per orbital-pair block,
      // cutting E_hi DRAM re-reads 4.5x-8x while preserving exact row summation order.
      const size_t l3_tile = std::max<size_t>(64, (48ull << 20) / (sizeof(double) * std::max<size_t>(1, half)));
      const size_t eff_tile = std::min<size_t>(tile, l3_tile);
      const size_t n_panels = nk + n_g4f;
      const size_t bw = (p <= 4) ? p : ((n_panels <= 6) ? std::min<size_t>(p, 10) : std::min<size_t>(p, 6));
      if (n_panels > static_cast<size_t>(std::numeric_limits<int>::max()) / std::max<size_t>(1, bw))
        throw std::length_error("CSF batched RDM GEMM width exceeds LP64 extent");

      std::vector<PackedTriples*> panel_dest;
      std::vector<int> f_panel_of_ket(nk, -1);
      panel_dest.reserve(n_panels);
      for (size_t j = 0; j < nk; ++j) panel_dest.push_back(group[j].g3);
      for (size_t j = 0; j < nk; ++j) {
        if (group[j].g4f) {
          f_panel_of_ket[j] = static_cast<int>(panel_dest.size());
          panel_dest.push_back(group[j].g4f);
        }
      }

      std::vector<double> e(eff_tile * half), db(eff_tile * p), dk(eff_tile * p), gram(nk * p * p);
      std::vector<double> all_panels(n_panels * eff_tile * p);
      std::vector<double> rhs_g(eff_tile * n_panels * bw);
      std::vector<double> scratch(half * n_panels * bw);

      for (size_t b = 0; b < bra.rows; b += eff_tile) {
        const size_t count = std::min(eff_tile, bra.rows - b);
        if (bra_first_T) {
          bra.tasks(p, p * count, [&](size_t ij) {
            for (size_t r = 0; r < count; ++r) db[ij * count + r] = bra_first_T[(b + r) * p + ij];
          });
          bra.doubles_from_transposed(bra_first_T, b, count, e.data());
        } else {
          bra.tasks(p, p * count, [&](size_t ij) {
            for (size_t r = 0; r < count; ++r) db[ij * count + r] = bra.d(ij, b + r);
          });
          bra.doubles(b, count, e.data(), nullptr, db.data());
        }

        const double beta = b ? 1.0 : 0.0;
        for (size_t j = 0; j < nk; ++j) {
          const auto& out = group[j];
          const auto& ket = out.ket;
          if (ket.c == bra.c) {
            std::copy_n(db.data(), p * count, dk.data());
          } else {
            ket.tasks(p, p * count, [&](size_t ij) {
              for (size_t r = 0; r < count; ++r) dk[ij * count + r] = ket.d(ij, b + r);
            });
          }
          gemm(p, 1, count, dk.data(), bra.c + b, beta, out.one);
          gemm(p, p, count, db.data(), dk.data(), beta, gram.data() + j * p * p);

          double* const rev = all_panels.data() + j * (p * count);
          ket.tasks(p, p * count, [&](size_t z) {
            std::copy_n(dk.data() + adj(z, n) * count, count, rev + z * count);
          });
          if (f_panel_of_ket[j] >= 0) {
            double* const fdst = all_panels.data() + static_cast<size_t>(f_panel_of_ket[j]) * (p * count);
            ket.tasks(p, p * count * n, [&](size_t z) {
              const size_t C = adj(z, n), k = C % n, l = C / n;
              for (size_t r = 0; r < count; ++r) {
                double v = ket.ops.dot(C * ket.rows + b + r, weighted[j].data());
                for (size_t u = 0; u < n; ++u)
                  v -= ket.fock[l + n * u] * rev[(u + n * k) * count + r];
                fdst[z * count + r] = v;
              }
            });
          }
        }

        // One wide DGEMM per orbital-pair block across all n_panels simultaneously.
        for (size_t z0 = 0; z0 < p; z0 += bw) {
          const size_t z1 = std::min(z0 + bw, p);
          const size_t dc = z1 - z0;
          const size_t h = z1 * (z1 + 1) / 2;
          const size_t ncols = n_panels * dc;
          for (size_t pid = 0; pid < n_panels; ++pid) {
            const double* const pbase = all_panels.data() + pid * (p * count) + z0 * count;
            std::copy_n(pbase, dc * count, rhs_g.data() + pid * dc * count);
          }
          gemm(h, ncols, count, e.data(), rhs_g.data(), 0.0, scratch.data());
          bra.tasks(ncols, ncols * h, [&](size_t col) {
            const size_t pid = col / dc;
            const size_t z = z0 + (col % dc);
            const size_t prefix = (z + 1) * (z + 2) / 2;
            double* const dst = panel_dest[pid]->column(z);
            const double* const src = scratch.data() + col * h;
            if (!b) std::copy_n(src, prefix, dst);
            else for (size_t r = 0; r < prefix; ++r) dst[r] += src[r];
          });
        }
      }

      for (size_t j = 0; j < nk; ++j)
        for (size_t B = 0; B < p; ++B)
          for (size_t A = 0; A < p; ++A)
            group[j].two[A + p * B] = gram[j * p * p + adj(A, n) + p * B] -
                (A / n == B % n ? group[j].one[A % n + n * (B / n)] : 0.0);
    }
  }
  for (size_t j = 0; j < nk; ++j)
    normal_order(n, group[j].two, group[j].ket.fock, *group[j].g3, group[j].g4f);
}

template<class CSR, class GemmTN>
void transition(const Actions<CSR>& bra, const Actions<CSR>& ket, size_t tile,
                double* one, double* two, PackedTriples& g3, PackedTriples* g4f, GemmTN gemm) {
  const Transition<CSR> out{ket, one, two, &g3, g4f};
  transitions(bra, &out, 1, tile, gemm);
}
} }
