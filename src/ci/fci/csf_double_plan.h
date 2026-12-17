// Spin-free double-excitation slab builder for singlet CSF tables.
// Uses kl-outer transposed SpMM so each CSR excitation slice is streamed ONCE
// instead of (kl+1) times (~50x less CSR traffic on CAS(12,10)) while preserving
// exact floating-point summation order and full nested OpenMP thread budgets.
#pragma once
#include <src/util/parallel/thread_budget.h>
#include <algorithm>
#include <cstddef>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace bagel { namespace csf_double_plan {

// Transpose column-major first[ij * rows + r] into row-major first_T[r * pairs + ij].
inline void transpose_first(const double* first, std::size_t rows, std::size_t pairs, double* first_T) {
  if (rows == 0 || pairs == 0) return;
  constexpr std::size_t TILE = 32;
  const std::size_t n_rblocks = (rows + TILE - 1) / TILE;
  const int wt = ::bagel::thread_budget::worker_threads();
  const bool use_omp = (wt > 1) && (rows * pairs >= 16384);
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(wt) if (use_omp)
#endif
  for (std::size_t rb = 0; rb < n_rblocks; ++rb) {
    const std::size_t r0 = rb * TILE;
    const std::size_t r1 = std::min(rows, r0 + TILE);
    for (std::size_t p0 = 0; p0 < pairs; p0 += TILE) {
      const std::size_t p1 = std::min(pairs, p0 + TILE);
      for (std::size_t ij = p0; ij < p1; ++ij) {
        const double* src = first + ij * rows;
        for (std::size_t r = r0; r < r1; ++r) {
          first_T[r * pairs + ij] = src[r];
        }
      }
    }
  }
}

// first[p+n*q] holds E_pq C; first_T holds its transpose [r * pairs + ij].
// Only the column pairs ij <= kl are stored in packed (count x pairs*(pairs+1)/2).
template<class Excitations>
void fill_from_transposed(const Excitations& ops, const double* first, const double* first_T,
                          std::size_t n, std::size_t rows,
                          std::size_t start, std::size_t count, double* packed) {
  const std::size_t pairs = n * n;
  if (pairs == 0 || rows == 0 || count == 0) return;
  constexpr std::size_t RBLK = 32;
  constexpr std::size_t R_CHUNK = 256;
  const std::size_t n_rchunks = (count + R_CHUNK - 1) / R_CHUNK;
  const std::size_t total_tasks = pairs * n_rchunks;
  const int wt = ::bagel::thread_budget::worker_threads();
  const bool use_omp = (wt > 1) && (count * pairs >= 4096);
  ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
  #pragma omp parallel num_threads(wt) if (use_omp)
#endif
  {
    std::vector<double> buf;
    exc.run([&]() { buf.resize(RBLK * pairs); });
#ifdef _OPENMP
    #pragma omp for schedule(dynamic, 1)
#endif
    for (std::size_t task = 0; task < total_tasks; ++task) {
      if (exc.has_exception() || buf.empty()) continue;
      // LPT order: schedule widest kl (width = kl + 1) first.
      const std::size_t kl = (pairs - 1) - (task / n_rchunks);
      const std::size_t rc = task % n_rchunks;
      const std::size_t r_start = rc * R_CHUNK;
      const std::size_t r_end = std::min(count, r_start + R_CHUNK);
      const std::size_t width = kl + 1;
      const std::size_t k = kl % n;
      const std::size_t l = kl / n;
      for (std::size_t r0 = r_start; r0 < r_end; r0 += RBLK) {
        const std::size_t len = std::min(RBLK, r_end - r0);
        std::fill_n(buf.data(), len * width, 0.0);
        for (std::size_t dr = 0; dr < len; ++dr) {
          double* acc = buf.data() + dr * width;
          const std::size_t row_abs = start + r0 + dr;
          const std::size_t op_row = kl * rows + row_abs;
          const auto m_beg = ops.offsets[op_row];
          const auto m_end = ops.offsets[op_row + 1];
          for (auto m = m_beg; m < m_end; ++m) {
            const double val = ops.values[m];
            const double* f = first_T + static_cast<std::size_t>(ops.columns[m]) * pairs;
#ifdef _OPENMP
            #pragma omp simd
#endif
            for (std::size_t ij = 0; ij < width; ++ij) {
              acc[ij] += val * f[ij];
            }
          }
          for (std::size_t j = 0; j < n; ++j) {
            const std::size_t ij = l + j * n;
            if (ij > kl) break;
            acc[ij] -= first[(k + n * j) * rows + row_abs];
          }
        }
        for (std::size_t ij = 0; ij < width; ++ij) {
          const std::size_t col = ij * (2 * pairs - ij + 1) / 2 + (kl - ij);
          double* dst = packed + col * count + r0;
          for (std::size_t dr = 0; dr < len; ++dr) {
            dst[dr] = buf[dr * width + ij];
          }
        }
      }
    }
  }
  exc.rethrow_if_any();
}

// first[p+n*q] holds E_pq C. Only the column pairs ij <= kl are stored.
template<class Excitations>
void fill(const Excitations& ops, const double* first, std::size_t n, std::size_t rows,
          std::size_t start, std::size_t count, double* packed) {
  const std::size_t pairs = n * n;
  if (pairs == 0 || rows == 0 || count == 0) return;
  std::vector<double> first_T(rows * pairs);
  transpose_first(first, rows, pairs, first_T.data());
  fill_from_transposed(ops, first, first_T.data(), n, rows, start, count, packed);
}

// hi-outer packed layout: col = kl * (kl + 1) / 2 + ij for 0 <= ij <= kl < pairs.
// Every prefix [0, c1*(c1+1)/2) contains all pairs (ij <= kl < c1) contiguously so
// canonical 3-pair (abar <= bbar <= cbar) blocked DGEMMs run without gather/scatter!
template<class Excitations>
void fill_from_transposed_hi_outer(const Excitations& ops, const double* first, const double* first_T,
                                   std::size_t n, std::size_t rows,
                                   std::size_t start, std::size_t count, double* packed) {
  const std::size_t pairs = n * n;
  if (pairs == 0 || rows == 0 || count == 0) return;
  constexpr std::size_t RBLK = 32;
  constexpr std::size_t R_CHUNK = 256;
  const std::size_t n_rchunks = (count + R_CHUNK - 1) / R_CHUNK;
  const std::size_t total_tasks = pairs * n_rchunks;
  const int wt = ::bagel::thread_budget::worker_threads();
  const bool use_omp = (wt > 1) && (count * pairs >= 4096);
  ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
  #pragma omp parallel num_threads(wt) if (use_omp)
#endif
  {
    std::vector<double> buf;
    exc.run([&]() { buf.resize(RBLK * pairs); });
#ifdef _OPENMP
    #pragma omp for schedule(dynamic, 1)
#endif
    for (std::size_t task = 0; task < total_tasks; ++task) {
      if (exc.has_exception() || buf.empty()) continue;
      // LPT order: schedule widest kl (width = kl + 1) first.
      const std::size_t kl = (pairs - 1) - (task / n_rchunks);
      const std::size_t rc = task % n_rchunks;
      const std::size_t r_start = rc * R_CHUNK;
      const std::size_t r_end = std::min<std::size_t>(count, r_start + R_CHUNK);
      const std::size_t width = kl + 1;
      const std::size_t k = kl % n;
      const std::size_t l = kl / n;
      const std::size_t col_base = kl * (kl + 1) / 2;
      for (std::size_t r0 = r_start; r0 < r_end; r0 += RBLK) {
        const std::size_t len = std::min<std::size_t>(RBLK, r_end - r0);
        std::fill_n(buf.data(), len * width, 0.0);
        for (std::size_t dr = 0; dr < len; ++dr) {
          double* acc = buf.data() + dr * width;
          const std::size_t row_abs = start + r0 + dr;
          const std::size_t op_row = kl * rows + row_abs;
          const auto m_beg = ops.offsets[op_row];
          const auto m_end = ops.offsets[op_row + 1];
          for (auto m = m_beg; m < m_end; ++m) {
            const double val = ops.values[m];
            const double* f = first_T + static_cast<std::size_t>(ops.columns[m]) * pairs;
#ifdef _OPENMP
            #pragma omp simd
#endif
            for (std::size_t ij = 0; ij < width; ++ij) {
              acc[ij] += val * f[ij];
            }
          }
          for (std::size_t j = 0; j < n; ++j) {
            const std::size_t ij = l + j * n;
            if (ij > kl) break;
            acc[ij] -= first[(k + n * j) * rows + row_abs];
          }
        }
        for (std::size_t ij = 0; ij < width; ++ij) {
          double* dst = packed + (col_base + ij) * count + r0;
          for (std::size_t dr = 0; dr < len; ++dr) {
            dst[dr] = buf[dr * width + ij];
          }
        }
      }
    }
  }
  exc.rethrow_if_any();
}

} }
