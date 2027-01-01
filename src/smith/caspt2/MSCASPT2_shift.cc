//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: MSCASPT2_shift.cc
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

#include <src/smith/caspt2/MSCASPT2.h>
#include <src/smith/smith_opt_config.h>
#include <src/smith/caspt2/dshift_contract.h>
#include <src/smith/caspt2/smith_opt_runtime.h>
#include <src/smith/caspt2/denominator_view.h>
#include <src/util/parallel/resources.h>
#include <src/util/parallel/thread_budget.h>
#include <src/util/parallel/xms_memory_budget.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <mutex>
#include <sstream>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef HAVE_MKL_H
#include "mkl_service.h"
#endif

using namespace std;
using namespace bagel;
using namespace bagel::SMITH;

namespace {
bool dshift_fast_enabled() {
  const bool enabled = ::bagel::smith_opt::active_config().dshift_fast;
  if (enabled) {
    static std::once_flag announced;
    std::call_once(announced, []() {
      std::cout << "DSHIFT_FAST active (exact_lowrank_arst_rist_omp_algebraic)" << std::endl;
    });
  }
  return enabled;
}

template<typename... Args>
inline size_t dshift_block_offset(const Tensor_<double>& t, const Args&... idx) {
  return std::get<1>(t.storage_window().locate(generate_hash_key(idx...)));
}

struct DegPair {
  size_t i;
  size_t j;
};

vector<DegPair> find_degenerate_pairs(const double* phi, const size_t n) {
  vector<DegPair> pairs;
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(phi[i]))
      throw std::runtime_error("dshift: non-finite denominator eigenvalue phi");
  }
  if (n <= 1) return pairs;
  vector<size_t> order(n);
  for (size_t i = 0; i < n; ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](const size_t a, const size_t b) {
    return phi[a] < phi[b];
  });
  for (size_t a = 0; a < n; ++a) {
    const size_t ia = order[a];
    const double pa = phi[ia];
    for (size_t b = a + 1; b < n; ++b) {
      const size_t ib = order[b];
      if (phi[ib] - pa > 1.0e-12) break;
      const size_t lo = std::min(ia, ib);
      const size_t hi = std::max(ia, ib);
      pairs.push_back(DegPair{lo, hi});
    }
  }
  return pairs;
}

// Convert B = shift2 * L_left * T^T and optional C = shift2 * (L_left * c_ext) * T^T
// in-place into exact symmetric Z (smallz) and W = -2*largex + largeq, preserving
// the exact |phi_i - phi_j| <= 1e-12 off-diagonal zeroing rule without dividing by phi_i - phi_j.
void finalize_zw_inplace(Matrix& B_to_Z, Matrix* C_to_W, const double* phi) {
  const size_t n = B_to_Z.ndim();
  if (n == 0) return;
  double* bz = B_to_Z.data();
  double* cw = C_to_W ? C_to_W->data() : nullptr;
  for (size_t i = 0; i < n; ++i) {
    const double bii = bz[i + n * i];
    bz[i + n * i] = -bii;
    if (cw) {
      const double cii = cw[i + n * i];
      cw[i + n * i] = 4.0 * phi[i] * bii + 2.0 * cii;
    }
  }
  for (size_t j = 0; j < n; ++j) {
    const double pj = phi[j];
    for (size_t i = j + 1; i < n; ++i) {
      const double pi = phi[i];
      const double bsum = bz[i + n * j] + bz[j + n * i];
      const bool nondeg = (std::abs(pi - pj) > 1.0e-12);
      const double zij = nondeg ? (-0.5 * bsum) : 0.0;
      bz[i + n * j] = zij;
      bz[j + n * i] = zij;
      if (cw) {
        const double csum = cw[i + n * j] + cw[j + n * i];
        const double wij = (nondeg ? 1.0 : 0.5) * (pi + pj) * bsum + csum;
        cw[i + n * j] = wij;
        cw[j + n * i] = wij;
      }
    }
  }
}

// In-place cache-blocked M <- M + M^T for square column-major m x m matrix.
void symmetrize_add_transpose_inplace(double* M, const size_t m, const int inner_nth) {
  constexpr size_t BS = 32;
  const size_t nb = (m + BS - 1) / BS;
#ifdef _OPENMP
  #pragma omp parallel for schedule(dynamic, 1) num_threads(inner_nth) proc_bind(close) if (inner_nth > 1 && m * m >= dshift_contract::ParallelThreshold)
#endif
  for (size_t bj = 0; bj < nb; ++bj) {
    const size_t j0 = bj * BS;
    const size_t j1 = std::min(m, j0 + BS);
    // Diagonal tile
    for (size_t j = j0; j < j1; ++j) {
      M[j + m * j] *= 2.0;
      for (size_t i = j + 1; i < j1; ++i) {
        const double s = M[i + m * j] + M[j + m * i];
        M[i + m * j] = s;
        M[j + m * i] = s;
      }
    }
    // Strictly lower tiles paired with upper transpose tiles
    for (size_t bi = bj + 1; bi < nb; ++bi) {
      const size_t i0 = bi * BS;
      const size_t i1 = std::min(m, i0 + BS);
      for (size_t j = j0; j < j1; ++j) {
        for (size_t i = i0; i < i1; ++i) {
          const double s = M[i + m * j] + M[j + m * i];
          M[i + m * j] = s;
          M[j + m * i] = s;
        }
      }
    }
  }
}

void fast_dshift_simple2_alg(
    const Tensor_<double>& t, const Tensor_<double>& l,
    const Tensor_<double>* d, const CASPT2::DenominatorView* dview,
    const int istate, const int iext,
    const IndexRange& interm, const IndexRange& r0, const IndexRange& r1,
    const double s0, const double s1,
    const size_t ncore, const double shift2,
    const double* phi_vec, const bool need_w,
    Matrix& dshift, Matrix& B_mat, Matrix* C_mat, double& nimag_st) {
  const long nint = interm.size();
  (void)iext;
  if (nint == 0) return;
  struct Tile2 { Index i0, i1; };
  vector<Tile2> tiles;
  for (auto& i1 : r1)
    for (auto& i0 : r0)
      tiles.push_back(Tile2{i0, i1});
  if (tiles.empty()) return;

  const double* tb = t.storage_window().local_data();
  const double* lb = l.storage_window().local_data();
  const double* db = dview ? nullptr : d->storage_window().local_data();
  const double* eig_ptr = dview ? dview->eig_ptr() : nullptr;
  const double e0_state = dview ? dview->e0(istate) : 0.0;
  const size_t nmo = dshift.ndim();
  const int nth = ::bagel::thread_budget::worker_threads();
  const int nthreads = (nth > 1 && tiles.size() >= 4) ? nth : 1;
  const size_t nn = static_cast<size_t>(nint) * static_cast<size_t>(nint);

  vector<vector<double>> loc_dshift(nthreads, vector<double>(nmo, 0.0));
  vector<vector<double>> loc_B(nthreads, vector<double>(nn, 0.0));
  vector<vector<double>> loc_C;
  if (need_w) loc_C.assign(nthreads, vector<double>(nn, 0.0));
  vector<double> loc_nimag(nthreads, 0.0);

  ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
  #pragma omp parallel num_threads(nthreads) proc_bind(close) if(nthreads > 1)
#endif
  {
#ifdef _OPENMP
    const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
    const int tid = 0;
#endif
    ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(nthreads > 1 ? 1 : 0);
    double* ds = loc_dshift[tid].data();
    double* lb_acc = loc_B[tid].data();
    double* lc_acc = need_w ? loc_C[tid].data() : nullptr;
    double nm = 0.0;
    vector<double> T, L, LC;
    const int n = static_cast<int>(nint);
    const double one = 1.0;

#ifdef _OPENMP
    #pragma omp for schedule(dynamic, 1)
#endif
    for (size_t idx = 0; idx < tiles.size(); ++idx) {
      if (exc.has_exception()) continue;
      exc.run([&]() {
        const Index& i0 = tiles[idx].i0;
        const Index& i1 = tiles[idx].i1;
        const size_t n0 = i0.size(), n1 = i1.size();
        const size_t ncol = n0 * n1;
        const size_t matsz = static_cast<size_t>(nint) * ncol;
        if (T.size() < matsz) {
          T.resize(matsz);
          L.resize(matsz);
          if (need_w) LC.resize(matsz);
        }

        for (auto& io : interm) {
          const size_t rows = io.size(), off = io.offset();
          const size_t boff = dshift_block_offset(t, io, i0, i1);
          const double* tp = tb + boff;
          const double* lp = lb + boff;
          const double* dp = db ? (db + boff) : nullptr;
          for (size_t c1 = 0; c1 < n1; ++c1) {
            const size_t j1i = i1.offset() + c1 - ncore;
            const double e1 = eig_ptr ? (-s1 * eig_ptr[i1.offset() + c1] - e0_state) : 0.0;
            double sum1 = 0.0;
            for (size_t c0 = 0; c0 < n0; ++c0) {
              const size_t j0i = i0.offset() + c0 - ncore;
              const double eo = eig_ptr ? (e1 - s0 * eig_ptr[i0.offset() + c0]) : 0.0;
              const size_t col = c0 + n0 * c1;
              const size_t src0 = rows * col;
              const size_t dst0 = off + static_cast<size_t>(nint) * col;
              double sum0 = 0.0;
              if (need_w) {
                if (eig_ptr) {
                  for (size_t r = 0; r < rows; ++r) {
                    const double tv = tp[src0 + r];
                    const double lv = lp[src0 + r];
                    T[dst0 + r] = tv;
                    L[dst0 + r] = lv;
                    LC[dst0 + r] = lv * eo;
                    sum0 += shift2 * lv * tv;
                  }
                } else {
                  const double* pp = phi_vec + off;
                  for (size_t r = 0; r < rows; ++r) {
                    const double tv = tp[src0 + r];
                    const double lv = lp[src0 + r];
                    const double ce = dp[src0 + r] - pp[r];
                    T[dst0 + r] = tv;
                    L[dst0 + r] = lv;
                    LC[dst0 + r] = lv * ce;
                    sum0 += shift2 * lv * tv;
                  }
                }
              } else {
                for (size_t r = 0; r < rows; ++r) {
                  const double tv = tp[src0 + r];
                  const double lv = lp[src0 + r];
                  T[dst0 + r] = tv;
                  L[dst0 + r] = lv;
                  sum0 += shift2 * lv * tv;
                }
              }
              ds[j0i] += s0 * sum0;
              sum1 += sum0;
            }
            ds[j1i] += s1 * sum1;
            nm -= sum1;
          }
        }
        const int k = static_cast<int>(ncol);
        if (n > 0 && k > 0) {
          dgemm_("N", "T", n, n, k, shift2, L.data(), n, T.data(), n, one, lb_acc, n);
          if (need_w)
            dgemm_("N", "T", n, n, k, shift2, LC.data(), n, T.data(), n, one, lc_acc, n);
        }
      });
    }
    loc_nimag[tid] = nm;
  }
  exc.rethrow_if_any();

  double* b_out = B_mat.data();
  double* c_out = need_w ? C_mat->data() : nullptr;
  for (int tid = 0; tid < nthreads; ++tid) {
    for (size_t p = 0; p < nmo; ++p)
      dshift.element(p, p) += loc_dshift[tid][p];
    for (size_t q = 0; q < nn; ++q) {
      b_out[q] += loc_B[tid][q];
      if (c_out) c_out[q] += loc_C[tid][q];
    }
    nimag_st += loc_nimag[tid];
  }
}

void fast_dshift_simple1_alg(
    const Tensor_<double>& t, const Tensor_<double>& l,
    const Tensor_<double>* d, const CASPT2::DenominatorView* dview,
    const int istate, const int iext,
    const IndexRange& interm, const IndexRange& r0,
    const double s0,
    const size_t ncore, const double shift2,
    const double* phi_vec, const bool need_w,
    Matrix& dshift, Matrix& B_mat, Matrix* C_mat, double& nimag_st) {
  const long nint = interm.size();
  (void)iext;
  if (nint == 0) return;
  vector<Index> tiles;
  for (auto& i0 : r0)
    tiles.push_back(i0);
  if (tiles.empty()) return;

  const double* tb = t.storage_window().local_data();
  const double* lb = l.storage_window().local_data();
  const double* db = dview ? nullptr : d->storage_window().local_data();
  const double* eig_ptr = dview ? dview->eig_ptr() : nullptr;
  const double e0_state = dview ? dview->e0(istate) : 0.0;
  const size_t nmo = dshift.ndim();
  const int nth = ::bagel::thread_budget::worker_threads();
  const int nthreads = (nth > 1 && tiles.size() >= 4) ? nth : 1;
  const size_t nn = static_cast<size_t>(nint) * static_cast<size_t>(nint);

  vector<vector<double>> loc_dshift(nthreads, vector<double>(nmo, 0.0));
  vector<vector<double>> loc_B(nthreads, vector<double>(nn, 0.0));
  vector<vector<double>> loc_C;
  if (need_w) loc_C.assign(nthreads, vector<double>(nn, 0.0));
  vector<double> loc_nimag(nthreads, 0.0);

  ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
  #pragma omp parallel num_threads(nthreads) proc_bind(close) if(nthreads > 1)
#endif
  {
#ifdef _OPENMP
    const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
    const int tid = 0;
#endif
    ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(nthreads > 1 ? 1 : 0);
    double* ds = loc_dshift[tid].data();
    double* lb_acc = loc_B[tid].data();
    double* lc_acc = need_w ? loc_C[tid].data() : nullptr;
    double nm = 0.0;
    vector<double> T, L, LC;
    const int n = static_cast<int>(nint);
    const double one = 1.0;

#ifdef _OPENMP
    #pragma omp for schedule(dynamic, 1)
#endif
    for (size_t idx = 0; idx < tiles.size(); ++idx) {
      if (exc.has_exception()) continue;
      exc.run([&]() {
        const Index& i0 = tiles[idx];
        const size_t n0 = i0.size();
        const size_t matsz = static_cast<size_t>(nint) * n0;
        if (T.size() < matsz) {
          T.resize(matsz);
          L.resize(matsz);
          if (need_w) LC.resize(matsz);
        }

        for (auto& io : interm) {
          const size_t rows = io.size(), off = io.offset();
          const size_t boff = dshift_block_offset(t, io, i0);
          const double* tp = tb + boff;
          const double* lp = lb + boff;
          const double* dp = db ? (db + boff) : nullptr;
          for (size_t c0 = 0; c0 < n0; ++c0) {
            const size_t j0i = i0.offset() + c0 - ncore;
            const double eo = eig_ptr ? (-s0 * eig_ptr[i0.offset() + c0] - e0_state) : 0.0;
            const size_t src0 = rows * c0;
            const size_t dst0 = off + static_cast<size_t>(nint) * c0;
            double sum0 = 0.0;
            if (need_w) {
              if (eig_ptr) {
                for (size_t r = 0; r < rows; ++r) {
                  const double tv = tp[src0 + r];
                  const double lv = lp[src0 + r];
                  T[dst0 + r] = tv;
                  L[dst0 + r] = lv;
                  LC[dst0 + r] = lv * eo;
                  sum0 += shift2 * lv * tv;
                }
              } else {
                const double* pp = phi_vec + off;
                for (size_t r = 0; r < rows; ++r) {
                  const double tv = tp[src0 + r];
                  const double lv = lp[src0 + r];
                  const double ce = dp[src0 + r] - pp[r];
                  T[dst0 + r] = tv;
                  L[dst0 + r] = lv;
                  LC[dst0 + r] = lv * ce;
                  sum0 += shift2 * lv * tv;
                }
              }
            } else {
              for (size_t r = 0; r < rows; ++r) {
                const double tv = tp[src0 + r];
                const double lv = lp[src0 + r];
                T[dst0 + r] = tv;
                L[dst0 + r] = lv;
                sum0 += shift2 * lv * tv;
              }
            }
            ds[j0i] += s0 * sum0;
            nm -= sum0;
          }
        }
        const int k = static_cast<int>(n0);
        if (n > 0 && k > 0) {
          dgemm_("N", "T", n, n, k, shift2, L.data(), n, T.data(), n, one, lb_acc, n);
          if (need_w)
            dgemm_("N", "T", n, n, k, shift2, LC.data(), n, T.data(), n, one, lc_acc, n);
        }
      });
    }
    loc_nimag[tid] = nm;
  }
  exc.rethrow_if_any();

  double* b_out = B_mat.data();
  double* c_out = need_w ? C_mat->data() : nullptr;
  for (int tid = 0; tid < nthreads; ++tid) {
    for (size_t p = 0; p < nmo; ++p)
      dshift.element(p, p) += loc_dshift[tid][p];
    for (size_t q = 0; q < nn; ++q) {
      b_out[q] += loc_B[tid][q];
      if (c_out) c_out[q] += loc_C[tid][q];
    }
    nimag_st += loc_nimag[tid];
  }
}

void fast_dshift_covar3_alg(
    const Tensor_<double>& t, const Tensor_<double>& l,
    const Tensor_<double>* d, const CASPT2::DenominatorView* dview,
    const int istate, const int iext,
    const IndexRange& interm, const IndexRange& r0, const IndexRange& r1, const IndexRange& r2,
    const double s0, const double s1, const double s2,
    const size_t ncore, const double shift2,
    const double* phi_vec, const bool need_w,
    Matrix& dshift, Matrix& B_mat, Matrix* C_mat, double& nimag_st) {
  const long nint = interm.size();
  (void)iext;
  if (nint == 0) return;
  struct Tile3 { Index i0, i1, i2; };
  vector<Tile3> tiles;
  for (auto& i2 : r2)
    for (auto& i1 : r1)
      for (auto& i0 : r0)
        tiles.push_back(Tile3{i0, i1, i2});
  if (tiles.empty()) return;

  const double* tb = t.storage_window().local_data();
  const double* lb = l.storage_window().local_data();
  const double* db = dview ? nullptr : d->storage_window().local_data();
  const double* eig_ptr = dview ? dview->eig_ptr() : nullptr;
  const double e0_state = dview ? dview->e0(istate) : 0.0;
  const size_t nmo = dshift.ndim();
  const int nth = ::bagel::thread_budget::worker_threads();
  const int nthreads = (nth > 1 && tiles.size() >= 4) ? nth : 1;
  const size_t nn = static_cast<size_t>(nint) * static_cast<size_t>(nint);

  vector<vector<double>> loc_dshift(nthreads, vector<double>(nmo, 0.0));
  vector<vector<double>> loc_B(nthreads, vector<double>(nn, 0.0));
  vector<vector<double>> loc_C;
  if (need_w) loc_C.assign(nthreads, vector<double>(nn, 0.0));
  vector<double> loc_nimag(nthreads, 0.0);

  ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
  #pragma omp parallel num_threads(nthreads) proc_bind(close) if(nthreads > 1)
#endif
  {
#ifdef _OPENMP
    const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
    const int tid = 0;
#endif
    ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(nthreads > 1 ? 1 : 0);
    double* ds = loc_dshift[tid].data();
    double* lb_acc = loc_B[tid].data();
    double* lc_acc = need_w ? loc_C[tid].data() : nullptr;
    double nm = 0.0;
    vector<double> T, Lo, LoC;
    const int n = static_cast<int>(nint);
    const double one = 1.0;

#ifdef _OPENMP
    #pragma omp for schedule(dynamic, 1)
#endif
    for (size_t idx = 0; idx < tiles.size(); ++idx) {
      if (exc.has_exception()) continue;
      exc.run([&]() {
        const Index& i0 = tiles[idx].i0;
        const Index& i1 = tiles[idx].i1;
        const Index& i2 = tiles[idx].i2;
        const size_t n0 = i0.size(), n1 = i1.size(), n2 = i2.size();
        const size_t ncol = n0 * n1 * n2;
        const size_t matsz = static_cast<size_t>(nint) * ncol;
        if (T.size() < matsz) {
          T.resize(matsz);
          Lo.resize(matsz);
          if (need_w) LoC.resize(matsz);
        }

        for (auto& io : interm) {
          const size_t rows = io.size(), off = io.offset();
          const size_t boff = dshift_block_offset(t, io, i0, i1, i2);
          const size_t swoff = dshift_block_offset(t, io, i2, i1, i0);
          const double* tp = tb + boff;
          const double* lp = lb + boff;
          const double* dp = db ? (db + boff) : nullptr;
          const double* lswp = lb + swoff;
          for (size_t c2 = 0; c2 < n2; ++c2) {
            const size_t j2i = i2.offset() + c2 - ncore;
            const double e2 = eig_ptr ? (-s2 * eig_ptr[i2.offset() + c2] - e0_state) : 0.0;
            double sum2 = 0.0;
            for (size_t c1 = 0; c1 < n1; ++c1) {
              const size_t j1i = i1.offset() + c1 - ncore;
              const double e21 = eig_ptr ? (e2 - s1 * eig_ptr[i1.offset() + c1]) : 0.0;
              double sum1 = 0.0;
              for (size_t c0 = 0; c0 < n0; ++c0) {
                const size_t j0i = i0.offset() + c0 - ncore;
                const double eo = eig_ptr ? (e21 - s0 * eig_ptr[i0.offset() + c0]) : 0.0;
                const size_t col = c0 + n0 * (c1 + n1 * c2);
                const size_t col_sw = c2 + n2 * (c1 + n1 * c0);
                const size_t src0 = rows * col;
                const size_t sw0 = rows * col_sw;
                const size_t dst0 = off + static_cast<size_t>(nint) * col;
                double sum0 = 0.0;
                if (need_w) {
                  if (eig_ptr) {
                    for (size_t r = 0; r < rows; ++r) {
                      const double tv = tp[src0 + r];
                      const double lov = 2.0 * lp[src0 + r] - lswp[sw0 + r];
                      T[dst0 + r] = tv;
                      Lo[dst0 + r] = lov;
                      LoC[dst0 + r] = lov * eo;
                      sum0 += shift2 * lov * tv;
                    }
                  } else {
                    const double* pp = phi_vec + off;
                    for (size_t r = 0; r < rows; ++r) {
                      const double tv = tp[src0 + r];
                      const double lov = 2.0 * lp[src0 + r] - lswp[sw0 + r];
                      const double ce = dp[src0 + r] - pp[r];
                      T[dst0 + r] = tv;
                      Lo[dst0 + r] = lov;
                      LoC[dst0 + r] = lov * ce;
                      sum0 += shift2 * lov * tv;
                    }
                  }
                } else {
                  for (size_t r = 0; r < rows; ++r) {
                    const double tv = tp[src0 + r];
                    const double lov = 2.0 * lp[src0 + r] - lswp[sw0 + r];
                    T[dst0 + r] = tv;
                    Lo[dst0 + r] = lov;
                    sum0 += shift2 * lov * tv;
                  }
                }
                ds[j0i] += s0 * sum0;
                sum1 += sum0;
              }
              ds[j1i] += s1 * sum1;
              sum2 += sum1;
            }
            ds[j2i] += s2 * sum2;
            nm -= sum2;
          }
        }
        const int k = static_cast<int>(ncol);
        if (n > 0 && k > 0) {
          dgemm_("N", "T", n, n, k, shift2, Lo.data(), n, T.data(), n, one, lb_acc, n);
          if (need_w)
            dgemm_("N", "T", n, n, k, shift2, LoC.data(), n, T.data(), n, one, lc_acc, n);
        }
      });
    }
    loc_nimag[tid] = nm;
  }
  exc.rethrow_if_any();

  double* b_out = B_mat.data();
  double* c_out = need_w ? C_mat->data() : nullptr;
  for (int tid = 0; tid < nthreads; ++tid) {
    for (size_t p = 0; p < nmo; ++p)
      dshift.element(p, p) += loc_dshift[tid][p];
    for (size_t q = 0; q < nn; ++q) {
      b_out[q] += loc_B[tid][q];
      if (c_out) c_out[q] += loc_C[tid][q];
    }
    nimag_st += loc_nimag[tid];
  }
}

void fast_dshift_aibj(
    const Tensor_<double>& t, const Tensor_<double>& l,
    const IndexRange& closed, const IndexRange& virt, const size_t ncore, const double shift2,
    Matrix& dshift, double& nimag_istate, double& nimag_is) {
  struct Tile4 { size_t o0, o1, o2, o3, n0, n1, n2, n3, off0, off1; };
  vector<Tile4> tiles;
  for (auto& i3 : virt)
    for (auto& i2 : closed)
      for (auto& i1 : virt)
        for (auto& i0 : closed)
          if (t.is_local(i0, i1, i2, i3))
            tiles.push_back(Tile4{
                static_cast<size_t>(i0.offset() - ncore), static_cast<size_t>(i1.offset() - ncore),
                static_cast<size_t>(i2.offset() - ncore), static_cast<size_t>(i3.offset() - ncore),
                i0.size(), i1.size(), i2.size(), i3.size(),
                dshift_block_offset(t, i0, i1, i2, i3),
                dshift_block_offset(l, i0, i3, i2, i1)});
  if (tiles.empty()) return;

  const double* tb = t.storage_window().local_data();
  const double* lb = l.storage_window().local_data();
  const size_t nmo = dshift.ndim();
  const int nth = ::bagel::thread_budget::worker_threads();
  const int nthreads = (nth > 1 && tiles.size() >= 4) ? nth : 1;

  vector<vector<double>> loc_dshift(nthreads, vector<double>(nmo, 0.0));
  vector<double> loc_nimag(nthreads, 0.0);

  ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
  #pragma omp parallel num_threads(nthreads) proc_bind(close) if(nthreads > 1)
#endif
  {
#ifdef _OPENMP
    const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
    const int tid = 0;
#endif
    double* ds = loc_dshift[tid].data();
    double nm = 0.0;
#ifdef _OPENMP
    #pragma omp for schedule(dynamic, 1)
#endif
    for (size_t idx = 0; idx < tiles.size(); ++idx) {
      if (exc.has_exception()) continue;
      exc.run([&]() {
        const auto& tb4 = tiles[idx];
        const size_t n0 = tb4.n0, n1 = tb4.n1, n2 = tb4.n2, n3 = tb4.n3;
        const double* pt = tb + tb4.off0;
        const double* pl0 = lb + tb4.off0;
        const double* pl1 = lb + tb4.off1;
        for (size_t j3 = 0; j3 < n3; ++j3) {
          double sum3 = 0.0;
          for (size_t j2 = 0; j2 < n2; ++j2) {
            double sum2 = 0.0;
            for (size_t j1 = 0; j1 < n1; ++j1) {
              const size_t base0 = n0 * (j1 + n1 * (j2 + n2 * j3));
              const size_t base1 = n0 * (j3 + n3 * (j2 + n2 * j1));
              const double* at = pt + base0;
              const double* al0 = pl0 + base0;
              const double* al1 = pl1 + base1;
              double sum1 = 0.0;
              for (size_t j0 = 0; j0 < n0; ++j0) {
                const double lam = shift2 * (8.0 * al0[j0] - 4.0 * al1[j0]) * at[j0];
                ds[tb4.o0 + j0] += lam;
                sum1 += lam;
              }
              ds[tb4.o1 + j1] -= sum1;
              sum2 += sum1;
            }
            ds[tb4.o2 + j2] += sum2;
            sum3 += sum2;
          }
          ds[tb4.o3 + j3] -= sum3;
          nm += sum3;
        }
      });
    }
    loc_nimag[tid] = nm;
  }
  exc.rethrow_if_any();

  for (int tid = 0; tid < nthreads; ++tid) {
    for (size_t p = 0; p < nmo; ++p)
      dshift.element(p, p) += loc_dshift[tid][p];
    nimag_istate += loc_nimag[tid];
    nimag_is -= loc_nimag[tid];
  }
}

// Reusable scratch workspace for fused per-state arst/rist projection & contraction.
struct Simple1StateScratch {
  vector<double> T_mat;
  vector<double> L_mat;
  vector<double> P_mat;
  vector<double> R_mat;
  vector<double> A_cat;
  vector<double> B_cat;
  vector<double> Mbuf;
};

// Exact projected M_Z = V^T Z V and (if use_ci) M_W = V^T (-2X + Q) V for SS-SR arst/rist.
// Automatically selects low-rank factorized projection (rank k = nvirt or nclo) whenever
// cheaper than dense n x n projection and degeneracy rank <= n/2, with exact sparse
// degenerate-pair correction on |phi_i - phi_j| <= 1e-12.
template <typename OnMZ, typename OnMW>
void eval_simple1_projected_zw(
    const Tensor_<double>& t, const Tensor_<double>& l,
    const Tensor_<double>* dp_raw, const CASPT2::DenominatorView* dview,
    const int istate, const int iext,
    const IndexRange& interm, const IndexRange& r0,
    const double s0, const size_t ncore, const double shift2,
    const MatView& V, const double* phi_vec, const bool use_ci,
    Matrix& dshift_out, double& nimag_st,
    Simple1StateScratch& ws,
    OnMZ&& on_mz, OnMW&& on_mw) {
  const size_t n = static_cast<size_t>(interm.size());
  (void)iext;
  const size_t m = static_cast<size_t>(V.mdim());
  const size_t k = static_cast<size_t>(r0.size());
  if (n == 0 || m == 0 || k == 0) return;

  const int inner_nth = ::bagel::thread_budget::worker_threads();
  const vector<DegPair> deg_pairs = find_degenerate_pairs(phi_vec, n);

  vector<size_t> deg_idx;
  vector<size_t> deg_pos;
  if (!deg_pairs.empty()) {
    deg_pos.assign(n, static_cast<size_t>(-1));
    for (const auto& pr : deg_pairs) {
      if (deg_pos[pr.i] == static_cast<size_t>(-1)) {
        deg_pos[pr.i] = deg_idx.size();
        deg_idx.push_back(pr.i);
      }
      if (deg_pos[pr.j] == static_cast<size_t>(-1)) {
        deg_pos[pr.j] = deg_idx.size();
        deg_idx.push_back(pr.j);
      }
    }
  }
  const size_t r_deg = deg_idx.size();

  const double dn = static_cast<double>(n);
  const double dm = static_cast<double>(m);
  const double dk = static_cast<double>(k);
  const double dr = static_cast<double>(r_deg);
  const double flops_fact = use_ci
      ? (2.0 * dm * dk * (4.0 * dn + 3.0 * dm) + 4.0 * dr * dm * (dr + dm))
      : (2.0 * dm * dk * (2.0 * dn + dm) + 2.0 * dr * dm * (dr + dm));
  const double flops_dense = use_ci
      ? (4.0 * dn * dn * dk + 4.0 * dn * dm * (dn + dm))
      : (2.0 * dn * dn * dk + 2.0 * dn * dm * (dn + dm));

  const bool use_factorized = (r_deg <= n / 2) && (flops_fact < flops_dense);
  if (ws.Mbuf.size() < m * m) ws.Mbuf.resize(m * m);

  if (!use_factorized) {
    // Exact dense algebraic path (still avoids largey/largex and division by phi_i - phi_j).
    Matrix B_mat(n, n, true);
    Matrix C_mat;
    if (use_ci) C_mat = Matrix(n, n, true);
    fast_dshift_simple1_alg(t, l, dp_raw, dview, istate, iext, interm, r0, s0, ncore, shift2,
                            phi_vec, use_ci, dshift_out, B_mat, use_ci ? &C_mat : nullptr, nimag_st);
    finalize_zw_inplace(B_mat, use_ci ? &C_mat : nullptr, phi_vec);
    const int ni = static_cast<int>(n), mi = static_cast<int>(m), ldv = static_cast<int>(V.ndim());
    const double one = 1.0, zero = 0.0;
    vector<double> Qbuf(n * m);
    dgemm_("T", "N", ni, mi, ni, one, B_mat.data(), ni, V.data(), ldv, zero, Qbuf.data(), ni);
    dgemm_("T", "N", mi, mi, ni, one, Qbuf.data(), ni, V.data(), ldv, zero, ws.Mbuf.data(), mi);
    on_mz(ws.Mbuf.data());
    if (use_ci) {
      dgemm_("T", "N", ni, mi, ni, one, C_mat.data(), ni, V.data(), ldv, zero, Qbuf.data(), ni);
      dgemm_("T", "N", mi, mi, ni, one, Qbuf.data(), ni, V.data(), ldv, zero, ws.Mbuf.data(), mi);
      on_mw(ws.Mbuf.data());
    }
    return;
  }

  // Exact low-rank factorized path:
  //   V^T Z V = -0.5*shift2 * (UL * UT^T + UT * UL^T) + V_deg^T dZ_deg V_deg
  //   V^T W V = shift2 * (UP * UT^T + UL * UR^T + transpose) + V_deg^T dW_deg V_deg
  const size_t nk = n * k;
  if (ws.T_mat.size() < nk) ws.T_mat.resize(nk);
  if (ws.L_mat.size() < nk) ws.L_mat.resize(nk);
  if (use_ci) {
    if (ws.P_mat.size() < nk) ws.P_mat.resize(nk);
    if (ws.R_mat.size() < nk) ws.R_mat.resize(nk);
  }

  const double* tb = t.storage_window().local_data();
  const double* lb = l.storage_window().local_data();
  const double* db = dview ? nullptr : dp_raw->storage_window().local_data();
  const double* eig_ptr = dview ? dview->eig_ptr() : nullptr;
  const double e0_state = dview ? dview->e0(istate) : 0.0;

  // Pack contiguous n x k matrices and accumulate diagonal dshift & nimag.
  struct ExtTile { Index idx; size_t col_off; };
  vector<ExtTile> tiles;
  {
    size_t col_off = 0;
    for (auto& i0 : r0) {
      tiles.push_back(ExtTile{i0, col_off});
      col_off += i0.size();
    }
  }
  const int pack_nth = (inner_nth > 1 && tiles.size() >= 4 && nk >= dshift_contract::ParallelThreshold) ? inner_nth : 1;
  double nm_total = 0.0;
  ::bagel::thread_budget::ParallelExceptionSlot exc_pack;
#ifdef _OPENMP
  #pragma omp parallel num_threads(pack_nth) proc_bind(close) reduction(+:nm_total) if (pack_nth > 1)
#endif
  {
    double nm_loc = 0.0;
#ifdef _OPENMP
    #pragma omp for schedule(static)
#endif
    for (size_t tidx = 0; tidx < tiles.size(); ++tidx) {
      if (exc_pack.has_exception()) continue;
      exc_pack.run([&]() {
        const Index& i0 = tiles[tidx].idx;
        const size_t n0 = i0.size();
        const size_t cbase = tiles[tidx].col_off;
        vector<double> col_sum(n0, 0.0);
        for (auto& io : interm) {
          const size_t rows = io.size(), off = io.offset();
          const size_t boff = dshift_block_offset(t, io, i0);
          const double* tp = tb + boff;
          const double* lp = lb + boff;
          const double* dp = db ? (db + boff) : nullptr;
          const double* pp = phi_vec + off;
          for (size_t c0 = 0; c0 < n0; ++c0) {
            const double eo = eig_ptr ? (-s0 * eig_ptr[i0.offset() + c0] - e0_state) : 0.0;
            const size_t src0 = rows * c0;
            const size_t dst0 = off + n * (cbase + c0);
            double sum0 = 0.0;
            if (use_ci) {
              if (eig_ptr) {
                const double half_eo = 0.5 * eo;
                for (size_t r = 0; r < rows; ++r) {
                  const double tv = tp[src0 + r];
                  const double lv = lp[src0 + r];
                  const double w = pp[r] + half_eo;
                  ws.T_mat[dst0 + r] = tv;
                  ws.L_mat[dst0 + r] = lv;
                  ws.P_mat[dst0 + r] = lv * w;
                  ws.R_mat[dst0 + r] = tv * w;
                  sum0 += shift2 * lv * tv;
                }
              } else {
                for (size_t r = 0; r < rows; ++r) {
                  const double tv = tp[src0 + r];
                  const double lv = lp[src0 + r];
                  const double w = 0.5 * (pp[r] + dp[src0 + r]);
                  ws.T_mat[dst0 + r] = tv;
                  ws.L_mat[dst0 + r] = lv;
                  ws.P_mat[dst0 + r] = lv * w;
                  ws.R_mat[dst0 + r] = tv * w;
                  sum0 += shift2 * lv * tv;
                }
              }
            } else {
              for (size_t r = 0; r < rows; ++r) {
                const double tv = tp[src0 + r];
                const double lv = lp[src0 + r];
                ws.T_mat[dst0 + r] = tv;
                ws.L_mat[dst0 + r] = lv;
                sum0 += shift2 * lv * tv;
              }
            }
            col_sum[c0] += sum0;
          }
        }
        // Distinct tiles have disjoint external orbital ranges -> disjoint dshift diagonal entries.
        for (size_t c0 = 0; c0 < n0; ++c0) {
          const size_t j0i = i0.offset() + c0 - ncore;
          dshift_out.element(j0i, j0i) += s0 * col_sum[c0];
          nm_loc -= col_sum[c0];
        }
      });
    }
    nm_total += nm_loc;
  }
  exc_pack.rethrow_if_any();
  nimag_st += nm_total;

  // Precompute sparse degenerate-pair correction factors if any |phi_i - phi_j| <= 1e-12.
  vector<double> V_deg, dZ_deg, dW_deg, tmp_deg;
  if (r_deg > 0) {
    V_deg.resize(r_deg * m);
    const double* vptr = V.data();
    const size_t ldv_s = static_cast<size_t>(V.ndim());
    for (size_t col = 0; col < m; ++col) {
      const double* vc = vptr + col * ldv_s;
      double* vd = V_deg.data() + col * r_deg;
      for (size_t a = 0; a < r_deg; ++a)
        vd[a] = vc[deg_idx[a]];
    }
    dZ_deg.assign(r_deg * r_deg, 0.0);
    if (use_ci) dW_deg.assign(r_deg * r_deg, 0.0);
    for (const auto& pr : deg_pairs) {
      const size_t i = pr.i, j = pr.j;
      double bsym = 0.0;
      for (size_t e = 0; e < k; ++e) {
        const size_t base = n * e;
        bsym += ws.L_mat[i + base] * ws.T_mat[j + base] + ws.T_mat[i + base] * ws.L_mat[j + base];
      }
      const double dz = 0.5 * shift2 * bsym;
      const size_t a = deg_pos[i], b = deg_pos[j];
      dZ_deg[a + r_deg * b] = dz;
      dZ_deg[b + r_deg * a] = dz;
      if (use_ci) {
        const double dw = -(phi_vec[i] + phi_vec[j]) * dz;
        dW_deg[a + r_deg * b] = dw;
        dW_deg[b + r_deg * a] = dw;
      }
    }
    tmp_deg.resize(r_deg * m);
  }

  const int ni = static_cast<int>(n), mi = static_cast<int>(m), ki = static_cast<int>(k);
  const int ldv = static_cast<int>(V.ndim());
  const int ld_ab = use_ci ? (2 * ki) : ki;
  const size_t ab_sz = static_cast<size_t>(ld_ab) * m;
  if (ws.A_cat.size() < ab_sz) ws.A_cat.resize(ab_sz);
  if (ws.B_cat.size() < ab_sz) ws.B_cat.resize(ab_sz);

  const double one = 1.0, zero = 0.0;
  if (use_ci) {
    // A_cat = [UPt; ULt] (2k x m), B_cat = [UTt; URt] (2k x m)
    dgemm_("T", "N", ki, mi, ni, one, ws.P_mat.data(), ni, V.data(), ldv, zero, ws.A_cat.data(), ld_ab);
    dgemm_("T", "N", ki, mi, ni, one, ws.L_mat.data(), ni, V.data(), ldv, zero, ws.A_cat.data() + ki, ld_ab);
    dgemm_("T", "N", ki, mi, ni, one, ws.T_mat.data(), ni, V.data(), ldv, zero, ws.B_cat.data(), ld_ab);
    dgemm_("T", "N", ki, mi, ni, one, ws.R_mat.data(), ni, V.data(), ldv, zero, ws.B_cat.data() + ki, ld_ab);
    dgemm_("T", "N", mi, mi, ki, -0.5 * shift2, ws.A_cat.data() + ki, ld_ab, ws.B_cat.data(), ld_ab, zero, ws.Mbuf.data(), mi);
  } else {
    dgemm_("T", "N", ki, mi, ni, one, ws.L_mat.data(), ni, V.data(), ldv, zero, ws.A_cat.data(), ld_ab);
    dgemm_("T", "N", ki, mi, ni, one, ws.T_mat.data(), ni, V.data(), ldv, zero, ws.B_cat.data(), ld_ab);
    dgemm_("T", "N", mi, mi, ki, -0.5 * shift2, ws.A_cat.data(), ld_ab, ws.B_cat.data(), ld_ab, zero, ws.Mbuf.data(), mi);
  }
  symmetrize_add_transpose_inplace(ws.Mbuf.data(), m, inner_nth);
  if (r_deg > 0) {
    const int ri = static_cast<int>(r_deg);
    dgemm_("N", "N", ri, mi, ri, one, dZ_deg.data(), ri, V_deg.data(), ri, zero, tmp_deg.data(), ri);
    dgemm_("T", "N", mi, mi, ri, one, V_deg.data(), ri, tmp_deg.data(), ri, one, ws.Mbuf.data(), mi);
  }
  on_mz(ws.Mbuf.data());

  if (use_ci) {
    dgemm_("T", "N", mi, mi, 2 * ki, shift2, ws.A_cat.data(), ld_ab, ws.B_cat.data(), ld_ab, zero, ws.Mbuf.data(), mi);
    symmetrize_add_transpose_inplace(ws.Mbuf.data(), m, inner_nth);
    if (r_deg > 0) {
      const int ri = static_cast<int>(r_deg);
      dgemm_("N", "N", ri, mi, ri, one, dW_deg.data(), ri, V_deg.data(), ri, zero, tmp_deg.data(), ri);
      dgemm_("T", "N", mi, mi, ri, one, V_deg.data(), ri, tmp_deg.data(), ri, one, ws.Mbuf.data(), mi);
    }
    on_mw(ws.Mbuf.data());
  }
}

void scatter_arst_rmat(const double* M, const size_t nact, double* out_Rmat, const int inner_nth) {
  const size_t n2 = nact * nact;
  const size_t m = n2 * nact;
#ifdef _OPENMP
  #pragma omp parallel for collapse(2) schedule(static) num_threads(inner_nth) proc_bind(close) if (inner_nth > 1 && m * m >= dshift_contract::ParallelThreshold)
#endif
  for (size_t j3 = 0; j3 < nact; ++j3) {
    for (size_t j0 = 0; j0 < nact; ++j0) {
      for (size_t j4 = 0; j4 < nact; ++j4) {
        for (size_t j5 = 0; j5 < nact; ++j5) {
          const size_t q = j3 + nact * (j4 + nact * j5);
          const double* src_q = M + m * q + j0;
          double* dst_base = out_Rmat + n2 * (j5 + nact * (j4 + nact * (j0 + nact * j3)));
          for (size_t j2 = 0; j2 < nact; ++j2) {
            const double* src = src_q + n2 * j2;
            double* dst = dst_base + nact * j2;
            for (size_t j1 = 0; j1 < nact; ++j1)
              dst[j1] = src[nact * j1];
          }
        }
      }
    }
  }
}

void scatter_arst_ci(const double* M, const size_t nact, double* out_e3, double* out_e2, const int inner_nth) {
  const size_t n2 = nact * nact;
  const size_t m = n2 * nact;
#ifdef _OPENMP
  #pragma omp parallel num_threads(inner_nth) proc_bind(close) if (inner_nth > 1 && m * m >= dshift_contract::ParallelThreshold)
#endif
  {
#ifdef _OPENMP
    #pragma omp for collapse(2) schedule(static)
#endif
    for (size_t j3 = 0; j3 < nact; ++j3) {
      for (size_t j2 = 0; j2 < nact; ++j2) {
        for (size_t j4 = 0; j4 < nact; ++j4) {
          for (size_t j5 = 0; j5 < nact; ++j5) {
            const size_t q = j3 + nact * (j4 + nact * j5);
            const double* src_q = M + m * q + j2;
            double* dst_base = out_e3 + n2 * (j5 + nact * (j4 + nact * (j2 + nact * j3)));
            for (size_t j1 = 0; j1 < nact; ++j1) {
              const double* src = src_q + n2 * j1;
              double* dst = dst_base + nact * j1;
              for (size_t j0 = 0; j0 < nact; ++j0)
                dst[j0] += src[nact * j0];
            }
          }
        }
      }
    }
#ifdef _OPENMP
    #pragma omp for collapse(2) schedule(static)
#endif
    for (size_t j3 = 0; j3 < nact; ++j3) {
      for (size_t j2 = 0; j2 < nact; ++j2) {
        for (size_t j4 = 0; j4 < nact; ++j4) {
          double* dst = out_e2 + nact * (j4 + nact * (j2 + nact * j3));
          for (size_t j1 = 0; j1 < nact; ++j1) {
            const size_t q = j3 + nact * (j4 + nact * j1);
            const double* src = M + m * q + j2 + n2 * j1;
            for (size_t j0 = 0; j0 < nact; ++j0)
              dst[j0] += src[nact * j0];
          }
        }
      }
    }
  }
}

void scatter_rist_rmat(const double* M, const size_t nact, double* out_Rmat, const int inner_nth) {
  const size_t n2 = nact * nact;
  const size_t m = n2 * nact;
#ifdef _OPENMP
  #pragma omp parallel for collapse(2) schedule(static) num_threads(inner_nth) proc_bind(close) if (inner_nth > 1 && m * m >= dshift_contract::ParallelThreshold)
#endif
  for (size_t j3 = 0; j3 < nact; ++j3) {
    for (size_t j4 = 0; j4 < nact; ++j4) {
      for (size_t j2 = 0; j2 < nact; ++j2) {
        for (size_t j5 = 0; j5 < nact; ++j5) {
          const size_t q = j3 + nact * (j4 + nact * j5);
          const double* src = M + m * q + n2 * j2;
          double* dst = out_Rmat + n2 * (j5 + nact * (j2 + nact * (j4 + nact * j3)));
          std::copy_n(src, n2, dst);
        }
      }
    }
  }
}

void scatter_rist_ci(const double* M, const size_t nact, double* out_e3, double* out_e2, double* out_e1, const int inner_nth) {
  const size_t n2 = nact * nact;
  const size_t m = n2 * nact;
#ifdef _OPENMP
  #pragma omp parallel num_threads(inner_nth) proc_bind(close) if (inner_nth > 1 && m * m >= dshift_contract::ParallelThreshold)
#endif
  {
#ifdef _OPENMP
    #pragma omp for collapse(2) schedule(static)
#endif
    for (size_t j3 = 0; j3 < nact; ++j3) {
      for (size_t j4 = 0; j4 < nact; ++j4) {
        for (size_t j2 = 0; j2 < nact; ++j2) {
          for (size_t j5 = 0; j5 < nact; ++j5) {
            const size_t q = j3 + nact * (j4 + nact * j5);
            const double* src = M + m * q + n2 * j2;
            double* dst = out_e3 + n2 * (j5 + nact * (j2 + nact * (j4 + nact * j3)));
            for (size_t k = 0; k < n2; ++k)
              dst[k] -= src[k];
          }
        }
      }
    }
    // Fused e2 partial traces (zero cross-panel contention):
    //   e2(a, b, c, j3) += sum_x [ -M(a,b,x, j3,x,c) + 2*M(a,b,x, j3,c,x)
    //                              -M(c,x,b, j3,x,a) -   M(a,x,b, j3,c,x) ]
#ifdef _OPENMP
    #pragma omp for collapse(2) schedule(static)
#endif
    for (size_t j3 = 0; j3 < nact; ++j3) {
      for (size_t c = 0; c < nact; ++c) {
        for (size_t b = 0; b < nact; ++b) {
          double* dst = out_e2 + nact * (b + nact * (c + nact * j3));
          for (size_t x = 0; x < nact; ++x) {
            const double* m1 = M + m * (j3 + nact * (x + nact * c)) + nact * (b + nact * x);
            const double* m2 = M + m * (j3 + nact * (c + nact * x)) + nact * (b + nact * x);
            const double* m4 = M + m * (j3 + nact * (c + nact * x)) + nact * (x + nact * b);
            for (size_t a = 0; a < nact; ++a) {
              const double v3 = M[c + nact * (x + nact * b) + m * (j3 + nact * (x + nact * a))];
              dst[a] += -m1[a] + 2.0 * m2[a] - v3 - m4[a];
            }
          }
        }
      }
    }
#ifdef _OPENMP
    #pragma omp for schedule(static)
#endif
    for (size_t j3 = 0; j3 < nact; ++j3) {
      double* dst = out_e1 + nact * j3;
      for (size_t y = 0; y < nact; ++y) {
        for (size_t x = 0; x < nact; ++x) {
          const double* m_same = M + m * (j3 + nact * (x + nact * y)) + nact * (x + nact * y);
          const double* m_swap = M + m * (j3 + nact * (y + nact * x)) + nact * (x + nact * y);
          for (size_t a = 0; a < nact; ++a)
            dst[a] += 2.0 * m_same[a] - m_swap[a];
        }
      }
    }
  }
}

// Contract two 6-index (n^6) tensors over 5 modes leaving `mode` free (zero temporary 8MB buffers).
// !trans_c: C(p, q) += alpha * sum R(..., p, ...) * D(..., q, ...)
//  trans_c: C(p, q) += alpha * sum D(..., p, ...) * R(..., q, ...)
void contract_6_mode(const double alpha, const double* R, const double* D,
                     const int mode, const size_t n, double* C, const size_t ldc,
                     const bool trans_c, const int inner_nth) {
  size_t L = 1;
  for (int d = 0; d < mode; ++d) L *= n;
  size_t O = 1;
  for (int d = mode + 1; d < 6; ++d) O *= n;
  const size_t slice_stride = L * n;
  const double* X = trans_c ? D : R;
  const double* Y = trans_c ? R : D;
  const size_t n2 = n * n;

  if (L >= 64) {
    const int ni = static_cast<int>(n), Li = static_cast<int>(L), ldci = static_cast<int>(ldc);
    for (size_t o = 0; o < O; ++o) {
      dgemm_("T", "N", ni, ni, Li, alpha,
             X + o * slice_stride, Li, Y + o * slice_stride, Li, 1.0, C, ldci);
    }
    return;
  }

  const int par_nth = (inner_nth > 1 && O * n2 >= dshift_contract::ParallelThreshold) ? inner_nth : 1;
  vector<vector<double>> loc_acc(par_nth, vector<double>(n2, 0.0));
#ifdef _OPENMP
  #pragma omp parallel num_threads(par_nth) proc_bind(close) if (par_nth > 1)
#endif
  {
#ifdef _OPENMP
    const int tid = (par_nth > 1) ? omp_get_thread_num() : 0;
#else
    const int tid = 0;
#endif
    double* acc = loc_acc[tid].data();
#ifdef _OPENMP
    #pragma omp for schedule(static)
#endif
    for (size_t o = 0; o < O; ++o) {
      const double* xo = X + o * slice_stride;
      const double* yo = Y + o * slice_stride;
      for (size_t q = 0; q < n; ++q) {
        const double* yq = yo + q * L;
        double* acq = acc + q * n;
        for (size_t p = 0; p < n; ++p) {
          const double* xp = xo + p * L;
          double s = 0.0;
          for (size_t l = 0; l < L; ++l) s += xp[l] * yq[l];
          acq[p] += s;
        }
      }
    }
  }
  for (int tid = 0; tid < par_nth; ++tid) {
    const double* acc = loc_acc[tid].data();
    for (size_t q = 0; q < n; ++q)
      for (size_t p = 0; p < n; ++p)
        C[p + ldc * q] += alpha * acc[p + n * q];
  }
}

// In-place 6-index mode-product with n x n matrix F:
//   trans_f == 'N': E3(..., p, ...) += alpha * sum_q R(..., q, ...) * F(q, p)
//   trans_f == 'T': E3(..., p, ...) += alpha * sum_q R(..., q, ...) * F(p, q)
void apply_fock_mode_6(const double alpha, const double* R, const double* F, const size_t ldf,
                       const char trans_f, const int mode, const size_t n, double* E3,
                       const int inner_nth) {
  size_t L = 1;
  for (int d = 0; d < mode; ++d) L *= n;
  size_t O = 1;
  for (int d = mode + 1; d < 6; ++d) O *= n;
  const size_t slice_stride = L * n;

  if (L >= 64) {
    const int ni = static_cast<int>(n), Li = static_cast<int>(L), ldfi = static_cast<int>(ldf);
    const char tf_str[2] = {trans_f, '\0'};
    for (size_t o = 0; o < O; ++o) {
      dgemm_("N", tf_str, Li, ni, ni, alpha,
             R + o * slice_stride, Li, F, ldfi, 1.0, E3 + o * slice_stride, Li);
    }
    return;
  }

  // Pack F_eff(q, p) = alpha * (trans_f == 'N' ? F(q, p) : F(p, q)) into contiguous n x n
  vector<double> feff(n * n);
  for (size_t p = 0; p < n; ++p)
    for (size_t q = 0; q < n; ++q)
      feff[q + n * p] = alpha * (trans_f == 'N' ? F[q + ldf * p] : F[p + ldf * q]);

  const int par_nth = (inner_nth > 1 && O * slice_stride >= dshift_contract::ParallelThreshold) ? inner_nth : 1;
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(par_nth) proc_bind(close) if (par_nth > 1)
#endif
  for (size_t o = 0; o < O; ++o) {
    const double* ro = R + o * slice_stride;
    double* eo = E3 + o * slice_stride;
    for (size_t p = 0; p < n; ++p) {
      const double* fp = feff.data() + p * n;
      double* ep = eo + p * L;
      for (size_t q = 0; q < n; ++q) {
        const double fq = fp[q];
        const double* rq = ro + q * L;
        for (size_t l = 0; l < L; ++l)
          ep[l] += fq * rq[l];
      }
    }
  }
}

void contract_arst_stage3(
    const size_t n, const double* R,
    const RDM<1>* rdm1, const RDM<2>* rdm2, const RDM<3>* rdm3, const RDM<4>* rdm4,
    const Matrix& fockact, const bool contract_rdm4, const bool use_ci,
    double* dshift_act, const size_t ldd,
    double* e2_ptr, double* e3_ptr, double* e4_ptr,
    const int inner_nth) {
  (void)rdm1;
  if (n == 0) return;
  const size_t n2 = n * n, n3 = n2 * n, n4 = n2 * n2, n6 = n4 * n2;
  const int ni = static_cast<int>(n), n2i = static_cast<int>(n2);

  // (1) e4 += 2 * R
  blas::ax_plus_y_n(2.0, R, n6, e4_ptr);

  // (2) dshift += R * rdm4 (when direct4 is off)
  vector<double> tmp_n2(n2, 0.0);
  if (contract_rdm4 && rdm4) {
    dgemv_("T", static_cast<int>(n6), n2i, 1.0, rdm4->data(), static_cast<int>(n6), R, 1, 0.0, tmp_n2.data(), 1);
    for (size_t j4 = 0; j4 < n; ++j4)
      for (size_t j3 = 0; j3 < n; ++j3)
        dshift_act[j3 + ldd * j4] += tmp_n2[j3 + n * j4];
  }

  // (3) Two 6-index mode contractions with rdm3
  contract_6_mode(1.0, R, rdm3->data(), 2, n, dshift_act, ldd, /*trans_c=*/true, inner_nth);
  contract_6_mode(1.0, R, rdm3->data(), 1, n, dshift_act, ldd, /*trans_c=*/false, inner_nth);

  // (4) dshift(b, c) += R(a, b, c, d, e, f) * rdm2(a, d, e, f)
  std::fill(tmp_n2.begin(), tmp_n2.end(), 0.0);
  const double* d2 = rdm2->data();
  for (size_t o = 0; o < n3; ++o) {
    const double* rs = R + n3 * o;
    const double* d2o = d2 + n * o;
    for (size_t bc = 0; bc < n2; ++bc) {
      const double* rcol = rs + n * bc;
      double s = 0.0;
      for (size_t a = 0; a < n; ++a) s += rcol[a] * d2o[a];
      tmp_n2[bc] += s;
    }
  }
  for (size_t c = 0; c < n; ++c)
    for (size_t b = 0; b < n; ++b)
      dshift_act[b + ldd * c] += tmp_n2[b + n * c];

  // (5) Partial trace T_bc(a, d, e, f) = sum_x R(a, x, x, d, e, f)
  vector<double> T_bc(n4, 0.0);
  for (size_t o = 0; o < n3; ++o) {
    const double* rs = R + n3 * o;
    double* dst = T_bc.data() + n * o;
    for (size_t x = 0; x < n; ++x) {
      const double* rx = rs + n * (x + n * x);
      for (size_t a = 0; a < n; ++a)
        dst[a] += rx[a];
    }
  }
  std::fill(tmp_n2.begin(), tmp_n2.end(), 0.0);
  dgemv_("N", n2i, static_cast<int>(n4), 1.0, rdm3->data(), n2i, T_bc.data(), 1, 0.0, tmp_n2.data(), 1);
  for (size_t j4 = 0; j4 < n; ++j4)
    for (size_t j3 = 0; j3 < n; ++j3)
      dshift_act[j3 + ldd * j4] += tmp_n2[j3 + n * j4];

  if (use_ci) {
    const double* fptr = fockact.data();
    const size_t ldf = fockact.ndim();
    vector<double> f_flat(n2);
    for (size_t c = 0; c < n; ++c)
      for (size_t b = 0; b < n; ++b)
        f_flat[b + n * c] = fptr[b + ldf * c];

    apply_fock_mode_6(2.0, R, fptr, ldf, 'T', 2, n, e3_ptr, inner_nth);
    apply_fock_mode_6(2.0, R, fptr, ldf, 'N', 1, n, e3_ptr, inner_nth);

    // e2(a, d, e, f) += 2 * sum_{b,c} R(a, b, c, d, e, f) * fock(b, c)
    for (size_t o = 0; o < n3; ++o) {
      const double* rs = R + n3 * o;
      double* dst = e2_ptr + n * o;
      for (size_t bc = 0; bc < n2; ++bc) {
        const double fv = 2.0 * f_flat[bc];
        const double* rcol = rs + n * bc;
        for (size_t a = 0; a < n; ++a) dst[a] += fv * rcol[a];
      }
    }

    // e3(j3, j4, a, d, e, f) += 2 * T_bc(a, d, e, f) * fock(j3, j4)
    const int par_nth = (inner_nth > 1 && n6 >= dshift_contract::ParallelThreshold) ? inner_nth : 1;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(par_nth) proc_bind(close) if (par_nth > 1)
#endif
    for (size_t o = 0; o < n4; ++o) {
      const double tv = 2.0 * T_bc[o];
      double* dst = e3_ptr + n2 * o;
      for (size_t k = 0; k < n2; ++k)
        dst[k] += tv * f_flat[k];
    }
  }
  (void)ni;
}

void contract_rist_stage3(
    const size_t n, const double* R,
    const RDM<1>* rdm1, const RDM<2>* rdm2, const RDM<3>* rdm3, const RDM<4>* rdm4,
    const Matrix& fockact, const bool contract_rdm4, const bool use_ci,
    double* dshift_act, const size_t ldd,
    double* e1_ptr, double* e2_ptr, double* e3_ptr, double* e4_ptr,
    const int inner_nth) {
  if (n == 0) return;
  const size_t n2 = n * n, n3 = n2 * n, n4 = n2 * n2, n5 = n4 * n, n6 = n4 * n2;
  const int ni = static_cast<int>(n), n2i = static_cast<int>(n2), n3i = static_cast<int>(n3);
  const int lddi = static_cast<int>(ldd);

  // (1) e4 -= 2 * R
  blas::ax_plus_y_n(-2.0, R, n6, e4_ptr);

  // (2) Single-pass partial traces of R(a, b, c, d, e, f)
  vector<double> T_de(n4, 0.0), T_cd(n4, 0.0), T_be(n4, 0.0), T_bc(n4, 0.0);
  for (size_t f = 0; f < n; ++f) {
    const double* Rf = R + n5 * f;
    // T_de(a, b, c, f) = sum_x R(a, b, c, x, x, f)
    double* tde_f = T_de.data() + n3 * f;
    for (size_t x = 0; x < n; ++x) {
      const double* src = Rf + n3 * (x + n * x);
      for (size_t k = 0; k < n3; ++k) tde_f[k] += src[k];
    }
    // T_cd(a, b, e, f) = sum_x R(a, b, x, x, e, f)
    double* tcd_f = T_cd.data() + n3 * f;
    for (size_t e = 0; e < n; ++e) {
      double* dst = tcd_f + n2 * e;
      for (size_t x = 0; x < n; ++x) {
        const double* src = Rf + n2 * (x + n * (x + n * e));
        for (size_t k = 0; k < n2; ++k) dst[k] += src[k];
      }
    }
    // T_be(a, c, d, f) = sum_x R(a, x, c, d, x, f)
    double* tbe_f = T_be.data() + n3 * f;
    for (size_t x = 0; x < n; ++x) {
      const double* Rxe = Rf + n4 * x + n * x;
      for (size_t d = 0; d < n; ++d) {
        for (size_t c = 0; c < n; ++c) {
          const double* src = Rxe + n2 * (c + n * d);
          double* dst = tbe_f + n * (c + n * d);
          for (size_t a = 0; a < n; ++a) dst[a] += src[a];
        }
      }
    }
    // T_bc(a, d, e, f) = sum_x R(a, x, x, d, e, f)
    double* tbc_f = T_bc.data() + n3 * f;
    for (size_t e = 0; e < n; ++e) {
      for (size_t d = 0; d < n; ++d) {
        double* dst = tbc_f + n * (d + n * e);
        const double* Rde = Rf + n3 * (d + n * e);
        for (size_t x = 0; x < n; ++x) {
          const double* src = Rde + n * (x + n * x);
          for (size_t a = 0; a < n; ++a) dst[a] += src[a];
        }
      }
    }
  }

  vector<double> S1(n4), S2(n2, 0.0);
  for (size_t i = 0; i < n4; ++i)
    S1[i] = -T_de[i] + 2.0 * T_cd[i] - T_bc[i];
  for (size_t f = 0; f < n; ++f) {
    for (size_t x = 0; x < n; ++x) {
      const double* tcd_x = T_cd.data() + n * (x + n * (x + n * f));
      const double* tbc_x = T_bc.data() + n * (x + n * (x + n * f));
      double* s2_f = S2.data() + n * f;
      for (size_t a = 0; a < n; ++a)
        s2_f[a] += 2.0 * tcd_x[a] - tbc_x[a];
    }
  }

  vector<double> tmp_34(n2, 0.0);

  // (3) dshift -= R * rdm4 (when direct4 is off)
  if (contract_rdm4 && rdm4) {
    dgemv_("T", static_cast<int>(n6), n2i, -1.0, rdm4->data(), static_cast<int>(n6), R, 1, 1.0, tmp_34.data(), 1);
  }

  // (4) Four 6-index mode contractions R * rdm3
  const double* d3 = rdm3->data();
  contract_6_mode(-1.0, R, d3, 4, n, dshift_act, ldd, /*trans_c=*/true, inner_nth);
  contract_6_mode(-1.0, R, d3, 2, n, dshift_act, ldd, /*trans_c=*/true, inner_nth);
  contract_6_mode(-1.0, R, d3, 3, n, dshift_act, ldd, /*trans_c=*/false, inner_nth);
  contract_6_mode(-1.0, R, d3, 1, n, dshift_act, ldd, /*trans_c=*/false, inner_nth);

  // (5) Trace * rdm3: S1(p,q,r,f) * rdm3(p,q, j3,j4, r,f) + (-T_be(a,c,d,f)) * rdm3(j3,j4, c,d, a,f)
  for (size_t rf = 0; rf < n2; ++rf) {
    dgemv_("T", n2i, n2i, 1.0, d3 + n4 * rf, n2i, S1.data() + n2 * rf, 1, 1.0, tmp_34.data(), 1);
  }
  vector<double> tmp_cda(n3);
  for (size_t f = 0; f < n; ++f) {
    const double* tbe_f = T_be.data() + n3 * f;
    for (size_t a = 0; a < n; ++a)
      for (size_t d = 0; d < n; ++d)
        for (size_t c = 0; c < n; ++c)
          tmp_cda[c + n * (d + n * a)] = tbe_f[a + n * (c + n * d)];
    dgemv_("N", n2i, n3i, -1.0, d3 + n5 * f, n2i, tmp_cda.data(), 1, 1.0, tmp_34.data(), 1);
  }

  // (6) S2(a, f) * rdm2(j3, j4, a, f)
  const double* d2 = rdm2->data();
  dgemv_("N", n2i, n2i, 1.0, d2, n2i, S2.data(), 1, 1.0, tmp_34.data(), 1);

  for (size_t j4 = 0; j4 < n; ++j4)
    for (size_t j3 = 0; j3 < n; ++j3)
      dshift_act[j3 + ldd * j4] += tmp_34[j3 + n * j4];

  // (7) S1 * rdm2 (two groups) and T_be * rdm2 (two terms)
  for (size_t f = 0; f < n; ++f) {
    // dshift(j3, r) += sum_{pq} rdm2(p,q,j3,f) * S1(p,q,r,f)
    dgemm_("T", "N", ni, ni, n2i, 1.0, d2 + n3 * f, n2i, S1.data() + n3 * f, n2i, 1.0, dshift_act, lddi);
    // dshift(q, j4) += sum_{p,r} S1(p,q,r,f) * rdm2(p,j4,r,f)
    for (size_t r = 0; r < n; ++r) {
      const double* s1_rf = S1.data() + n2 * (r + n * f);
      const double* d2_rf = d2 + n2 * (r + n * f);
      for (size_t j4 = 0; j4 < n; ++j4) {
        const double* d2c = d2_rf + n * j4;
        for (size_t q = 0; q < n; ++q) {
          const double* s1c = s1_rf + n * q;
          double s = 0.0;
          for (size_t p = 0; p < n; ++p) s += s1c[p] * d2c[p];
          dshift_act[q + ldd * j4] += s;
        }
      }
    }
    // T_be * rdm2:
    //   dshift(j3, c) -= sum_{a,d} T_be(a,c,d,f) * rdm2(j3,d,a,f)
    //   dshift(d, j4) -= sum_{a,c} T_be(a,c,d,f) * rdm2(c,j4,a,f)
    const double* tbe_f = T_be.data() + n3 * f;
    const double* d2_f = d2 + n3 * f;
    for (size_t a = 0; a < n; ++a) {
      const double* d2_af = d2_f + n2 * a;
      for (size_t d = 0; d < n; ++d) {
        for (size_t c = 0; c < n; ++c) {
          const double tv = tbe_f[a + n * (c + n * d)];
          for (size_t j3 = 0; j3 < n; ++j3)
            dshift_act[j3 + ldd * c] -= tv * d2_af[j3 + n * d];
          for (size_t j4 = 0; j4 < n; ++j4)
            dshift_act[d + ldd * j4] -= tv * d2_af[c + n * j4];
        }
      }
    }
  }

  // (8) Four full R * rdm2 terms
  {
    // 2655: dshift(d, e) -= R(a,b,c, d,e, f) * rdm2(a,b,c, f)
    vector<double> tmp_de(n2, 0.0);
    for (size_t f = 0; f < n; ++f)
      dgemv_("T", n3i, n2i, -1.0, R + n5 * f, n3i, d2 + n3 * f, 1, 1.0, tmp_de.data(), 1);
    for (size_t e = 0; e < n; ++e)
      for (size_t d = 0; d < n; ++d)
        dshift_act[d + ldd * e] += tmp_de[d + n * e];

    // 2656: dshift(d, c) += 2 * R(a,b, c,d, e,f) * rdm2(a,b, e,f)
    vector<double> tmp_cd(n2, 0.0);
    for (size_t ef = 0; ef < n2; ++ef)
      dgemv_("T", n2i, n2i, 2.0, R + n4 * ef, n2i, d2 + n2 * ef, 1, 1.0, tmp_cd.data(), 1);
    for (size_t c = 0; c < n; ++c)
      for (size_t d = 0; d < n; ++d)
        dshift_act[d + ldd * c] += tmp_cd[c + n * d];

    // 2666: dshift(b, e) -= R(a,b,c,d,e,f) * rdm2(c,d,a,f)
    vector<double> d2_acdf(n4);
    for (size_t f = 0; f < n; ++f)
      for (size_t d = 0; d < n; ++d)
        for (size_t c = 0; c < n; ++c)
          for (size_t a = 0; a < n; ++a)
            d2_acdf[a + n * (c + n * (d + n * f))] = d2[c + n * (d + n * (a + n * f))];
    vector<double> tmp_be(n2, 0.0);
    for (size_t f = 0; f < n; ++f) {
      const double* d2f_p = d2_acdf.data() + n3 * f;
      for (size_t e = 0; e < n; ++e) {
        double* dst_e = tmp_be.data() + n * e;
        const double* Rfe = R + n4 * (e + n * f);
        for (size_t d = 0; d < n; ++d) {
          for (size_t c = 0; c < n; ++c) {
            const double* dv = d2f_p + n * (c + n * d);
            const double* R_slice = Rfe + n2 * (c + n * d);
            for (size_t b = 0; b < n; ++b) {
              const double* rb = R_slice + n * b;
              double s = 0.0;
              for (size_t a = 0; a < n; ++a) s += rb[a] * dv[a];
              dst_e[b] -= s;
            }
          }
        }
      }
    }
    for (size_t e = 0; e < n; ++e)
      for (size_t b = 0; b < n; ++b)
        dshift_act[b + ldd * e] += tmp_be[b + n * e];

    // 2667: dshift(b, c) -= R(a,b,c, d,e,f) * rdm2(a, d,e,f)
    vector<double> tmp_bc(n2, 0.0);
    for (size_t o = 0; o < n3; ++o) {
      const double* rs = R + n3 * o;
      const double* d2o = d2 + n * o;
      for (size_t bc = 0; bc < n2; ++bc) {
        const double* rcol = rs + n * bc;
        double s = 0.0;
        for (size_t a = 0; a < n; ++a) s += rcol[a] * d2o[a];
        tmp_bc[bc] -= s;
      }
    }
    for (size_t c = 0; c < n; ++c)
      for (size_t b = 0; b < n; ++b)
        dshift_act[b + ldd * c] += tmp_bc[b + n * c];
  }

  // (9) Four rdm1 terms: S1 * rdm1 + 2 * T_be * rdm1
  const double* d1 = rdm1->data();
  for (size_t f = 0; f < n; ++f) {
    const double* d1_f = d1 + n * f;
    const double* s1_f = S1.data() + n3 * f;
    const double* tbe_f = T_be.data() + n3 * f;
    for (size_t r = 0; r < n; ++r) {
      for (size_t q = 0; q < n; ++q) {
        const double* s1_qr = s1_f + n * (q + n * r);
        const double* tbe_qr = tbe_f + n * (q + n * r);
        double s_s1 = 0.0, s_be = 0.0;
        for (size_t a = 0; a < n; ++a) {
          s_s1 += s1_qr[a] * d1_f[a];
          s_be += tbe_qr[a] * d1_f[a];
        }
        dshift_act[q + ldd * r] += s_s1;
        dshift_act[r + ldd * q] += 2.0 * s_be;
      }
    }
  }

  if (!use_ci) return;

  // (10) CI-derivative fockact_ terms (26 terms -> e3, e2, e1)
  const double* fptr = fockact.data();
  const size_t ldf = fockact.ndim();
  const int ldfi = static_cast<int>(ldf);
  vector<double> f_flat(n2), f_trans_flat(n2);
  for (size_t c = 0; c < n; ++c) {
    for (size_t b = 0; b < n; ++b) {
      f_flat[b + n * c] = fptr[b + ldf * c];
      f_trans_flat[c + n * b] = fptr[b + ldf * c];
    }
  }

  // Four full R * fock -> e3
  apply_fock_mode_6(-2.0, R, fptr, ldf, 'T', 4, n, e3_ptr, inner_nth);
  apply_fock_mode_6(-2.0, R, fptr, ldf, 'T', 2, n, e3_ptr, inner_nth);
  apply_fock_mode_6(-2.0, R, fptr, ldf, 'N', 3, n, e3_ptr, inner_nth);
  apply_fock_mode_6(-2.0, R, fptr, ldf, 'N', 1, n, e3_ptr, inner_nth);

  // Trace * fock -> e3:
  //   e3(p, q, j3, j4, r, f) += 2 * S1(p, q, r, f) * fock(j3, j4)
  //   e3(j3, j4, c, d, a, f) -= 2 * T_be(a, c, d, f) * fock(j3, j4)
  const int par_nth = (inner_nth > 1 && n6 >= dshift_contract::ParallelThreshold) ? inner_nth : 1;
#ifdef _OPENMP
  #pragma omp parallel num_threads(par_nth) proc_bind(close) if (par_nth > 1)
#endif
  {
#ifdef _OPENMP
    #pragma omp for schedule(static)
#endif
    for (size_t rf = 0; rf < n2; ++rf) {
      const double* s1_rf = S1.data() + n2 * rf;
      double* e3_rf = e3_ptr + n4 * rf;
      for (size_t j34 = 0; j34 < n2; ++j34) {
        const double fv = 2.0 * f_flat[j34];
        double* dst = e3_rf + n2 * j34;
        for (size_t pq = 0; pq < n2; ++pq)
          dst[pq] += fv * s1_rf[pq];
      }
    }
#ifdef _OPENMP
    #pragma omp for collapse(2) schedule(static)
#endif
    for (size_t f = 0; f < n; ++f) {
      for (size_t a = 0; a < n; ++a) {
        const double* tbe_f = T_be.data() + n3 * f;
        double* e3_af = e3_ptr + n4 * (a + n * f);
        for (size_t d = 0; d < n; ++d) {
          for (size_t c = 0; c < n; ++c) {
            const double tv = -2.0 * tbe_f[a + n * (c + n * d)];
            double* dst = e3_af + n2 * (c + n * d);
            for (size_t j34 = 0; j34 < n2; ++j34)
              dst[j34] += tv * f_flat[j34];
          }
        }
      }
    }
  }

  // Trace * fock -> e2:
  for (size_t f = 0; f < n; ++f) {
    // e2(p, q, j3, f) += 2 * sum_r S1(p, q, r, f) * fock(j3, r)
    dgemm_("N", "T", n2i, ni, ni, 2.0, S1.data() + n3 * f, n2i, fptr, ldfi, 1.0, e2_ptr + n3 * f, n2i);
    // e2(p, j4, r, f) += 2 * sum_q S1(p, q, r, f) * fock(q, j4)
    for (size_t r = 0; r < n; ++r) {
      const double* s1_rf = S1.data() + n2 * (r + n * f);
      double* e2_rf = e2_ptr + n2 * (r + n * f);
      for (size_t j4 = 0; j4 < n; ++j4) {
        double* dst = e2_rf + n * j4;
        for (size_t q = 0; q < n; ++q) {
          const double fv = 2.0 * fptr[q + ldf * j4];
          const double* s1q = s1_rf + n * q;
          for (size_t p = 0; p < n; ++p) dst[p] += fv * s1q[p];
        }
      }
    }
    // T_be * fock -> e2 (2684 & 2685)
    const double* tbe_f = T_be.data() + n3 * f;
    double* e2_f = e2_ptr + n3 * f;
    for (size_t a = 0; a < n; ++a) {
      double* e2_af = e2_f + n2 * a;
      for (size_t d = 0; d < n; ++d) {
        for (size_t c = 0; c < n; ++c) {
          const double tv = -2.0 * tbe_f[a + n * (c + n * d)];
          for (size_t j3 = 0; j3 < n; ++j3)
            e2_af[j3 + n * d] += tv * fptr[j3 + ldf * c];
          for (size_t j4 = 0; j4 < n; ++j4)
            e2_af[c + n * j4] += tv * fptr[d + ldf * j4];
        }
      }
    }
  }
  // S2 * fock -> e2 (2698 + 2699)
  for (size_t af = 0; af < n2; ++af) {
    const double sv = 2.0 * S2[af];
    double* dst = e2_ptr + n2 * af;
    for (size_t j34 = 0; j34 < n2; ++j34)
      dst[j34] += sv * f_flat[j34];
  }

  // Four full R * fock -> e2 (2681, 2682, 2692, 2693)
  for (size_t f = 0; f < n; ++f) {
    // 2681: e2(a, b, c, f) -= 2 * sum_{d,e} R(a,b,c, d,e, f) * fock(d, e)
    dgemv_("N", n3i, n2i, -2.0, R + n5 * f, n3i, f_flat.data(), 1, 1.0, e2_ptr + n3 * f, 1);
    // 2682: e2(a, b, e, f) += 4 * sum_{c,d} R(a,b, c,d, e,f) * fock(d, c)
    for (size_t e = 0; e < n; ++e)
      dgemv_("N", n2i, n2i, 4.0, R + n4 * (e + n * f), n2i, f_trans_flat.data(), 1, 1.0, e2_ptr + n2 * (e + n * f), 1);
  }
  // 2692: e2(c, d, a, f) -= 2 * sum_{e,b} R(a, b, c, d, e, f) * fock(b, e)
  for (size_t f = 0; f < n; ++f) {
    double* e2_f = e2_ptr + n3 * f;
    for (size_t e = 0; e < n; ++e) {
      const double* fe = fptr + ldf * e;
      const double* Rfe = R + n4 * (e + n * f);
      for (size_t d = 0; d < n; ++d) {
        for (size_t c = 0; c < n; ++c) {
          const double* R_slice = Rfe + n2 * (c + n * d);
          for (size_t b = 0; b < n; ++b) {
            const double fv = -2.0 * fe[b];
            const double* rb = R_slice + n * b;
            for (size_t a = 0; a < n; ++a)
              e2_f[c + n * (d + n * a)] += fv * rb[a];
          }
        }
      }
    }
  }
  // 2693: e2(a, d, e, f) -= 2 * sum_{b,c} R(a, b, c, d, e, f) * fock(b, c)
  for (size_t o = 0; o < n3; ++o) {
    const double* rs = R + n3 * o;
    double* dst = e2_ptr + n * o;
    for (size_t bc = 0; bc < n2; ++bc) {
      const double fv = -2.0 * f_flat[bc];
      const double* rcol = rs + n * bc;
      for (size_t a = 0; a < n; ++a) dst[a] += fv * rcol[a];
    }
  }

  // Four e1 terms (2686, 2690, 2695, 2697)
  for (size_t f = 0; f < n; ++f) {
    double* e1_f = e1_ptr + n * f;
    const double* s1_f = S1.data() + n3 * f;
    const double* tbe_f = T_be.data() + n3 * f;
    for (size_t r = 0; r < n; ++r) {
      for (size_t q = 0; q < n; ++q) {
        const double fv1 = 2.0 * fptr[q + ldf * r];
        const double fv2 = 4.0 * fptr[r + ldf * q];
        const double* s1_qr = s1_f + n * (q + n * r);
        const double* tbe_qr = tbe_f + n * (q + n * r);
        for (size_t a = 0; a < n; ++a)
          e1_f[a] += fv1 * s1_qr[a] + fv2 * tbe_qr[a];
      }
    }
  }
}
}


namespace {
using FedRdms = tuple<shared_ptr<RDM<1>>,shared_ptr<RDM<2>>,shared_ptr<RDM<3>>,shared_ptr<RDM<4>>>;

template<class RdmMap>
void gather_shift_rdms(FedRdms& entry, const size_t nact, const int ist, const int jst, const bool with_four,
                       const RdmMap& rdm1all_, const RdmMap& rdm2all_, const RdmMap& rdm3all_, const RdmMap& rdm4all_) {
  auto& rdm1 = std::get<0>(entry);
  auto& rdm2 = std::get<1>(entry);
  auto& rdm3 = std::get<2>(entry);
  auto& rdm4 = std::get<3>(entry);

  // collect den1ci
  if (!rdm1) {
    vector<IndexRange> o = rdm1all_->at(jst, ist)->indexrange();
    const int off0 = o[0].front().offset();
    const int off1 = o[1].front().offset();
    auto d1 = make_shared<RDM<1>>(nact);
    for (auto& i1 : o[1].range())
      for (auto& i0 : o[0].range()) {
        auto input = rdm1all_->at(jst, ist)->get_block(i0, i1);
        for (size_t io1 = 0; io1 != i1.size(); ++io1)
          copy_n(&input[0 + i0.size() * io1], i0.size(), d1->element_ptr(i0.offset() - off0, io1 + i1.offset() - off1));
      }
    rdm1 = d1;
  }

  // collect den2ci
  if (!rdm2) {
    vector<IndexRange>o = rdm2all_->at(jst, ist)->indexrange();
    const int off0 = o[0].front().offset();
    const int off1 = o[1].front().offset();
    const int off2 = o[2].front().offset();
    const int off3 = o[3].front().offset();
    auto d2 = make_shared<RDM<2>>(nact);
    for (auto& i3 : o[3].range())
      for (auto& i2 : o[2].range())
        for (auto& i1 : o[1].range())
          for (auto& i0 : o[0].range()) {
            auto input = rdm2all_->at(jst, ist)->get_block(i0, i1, i2, i3);
            for (size_t io3 = 0; io3 != i3.size(); ++io3)
              for (size_t io2 = 0; io2 != i2.size(); ++io2)
                for (size_t io1 = 0; io1 != i1.size(); ++io1)
                  copy_n(&input[0 + i0.size() * (io1 + i1.size() * (io2 + i2.size() * io3))], i0.size(),
                         d2->element_ptr(i0.offset() - off0, io1 + i1.offset() - off1, io2 + i2.offset() - off2, io3 + i3.offset() - off3));
          }
    rdm2 = d2;
  }

  // collect den3ci
  if (!rdm3) {
    vector<IndexRange>o = rdm3all_->at(jst, ist)->indexrange();
    const int off0 = o[0].front().offset();
    const int off1 = o[1].front().offset();
    const int off2 = o[2].front().offset();
    const int off3 = o[3].front().offset();
    const int off4 = o[4].front().offset();
    const int off5 = o[5].front().offset();
    auto d3 = make_shared<RDM<3>>(nact);
    for (auto& i5 : o[5].range())
      for (auto& i4 : o[4].range())
        for (auto& i3 : o[3].range())
          for (auto& i2 : o[2].range())
            for (auto& i1 : o[1].range())
              for (auto& i0 : o[0].range()) {
                auto input = rdm3all_->at(jst, ist)->get_block(i0, i1, i2, i3, i4, i5);
                for (size_t io5 = 0; io5 != i5.size(); ++io5)
                  for (size_t io4 = 0; io4 != i4.size(); ++io4)
                    for (size_t io3 = 0; io3 != i3.size(); ++io3)
                      for (size_t io2 = 0; io2 != i2.size(); ++io2)
                        for (size_t io1 = 0; io1 != i1.size(); ++io1)
                          copy_n(&input[0 + i0.size() * (io1 + i1.size() * (io2 + i2.size() * (io3 + i3.size() * (io4 + i4.size() * io5))))],
                                 i0.size(), d3->element_ptr(i0.offset() - off0, io1 + i1.offset() - off1, io2 + i2.offset() - off2,
                                 io3 + i3.offset() - off3, io4 + i4.offset() - off4, io5 + i5.offset() - off5));
              }
    rdm3 = d3;
  }

  // collect den4ci
  if (with_four && !rdm4) {
    vector<IndexRange>o = rdm4all_->at(jst, ist)->indexrange();
    const int off0 = o[0].front().offset();
    const int off1 = o[1].front().offset();
    const int off2 = o[2].front().offset();
    const int off3 = o[3].front().offset();
    const int off4 = o[4].front().offset();
    const int off5 = o[5].front().offset();
    const int off6 = o[6].front().offset();
    const int off7 = o[7].front().offset();
    auto d4 = make_shared<RDM<4>>(nact);
    for (auto& i7 : o[7].range())
      for (auto& i6 : o[6].range())
        for (auto& i5 : o[5].range())
          for (auto& i4 : o[4].range())
            for (auto& i3 : o[3].range())
              for (auto& i2 : o[2].range())
                for (auto& i1 : o[1].range())
                  for (auto& i0 : o[0].range()) {
                    auto input = rdm4all_->at(jst, ist)->get_block(i0, i1, i2, i3, i4, i5, i6, i7);
                    for (size_t io7 = 0; io7 != i7.size(); ++io7)
                      for (size_t io6 = 0; io6 != i6.size(); ++io6)
                        for (size_t io5 = 0; io5 != i5.size(); ++io5)
                          for (size_t io4 = 0; io4 != i4.size(); ++io4)
                            for (size_t io3 = 0; io3 != i3.size(); ++io3)
                              for (size_t io2 = 0; io2 != i2.size(); ++io2)
                                for (size_t io1 = 0; io1 != i1.size(); ++io1)
                                  copy_n(&input[0 + i0.size() * (io1 + i1.size() * (io2 + i2.size() * (io3 + i3.size() * (io4 + i4.size() * (io5 + i5.size() * (io6 + i6.size() * io7))))))],
                                         i0.size(), d4->element_ptr(i0.offset() - off0, io1 + i1.offset() - off1, io2 + i2.offset() - off2,
                                         io3 + i3.offset() - off3, io4 + i4.offset() - off4, io5 + i5.offset() - off5, io6 + i6.offset() - off6, io7 + i7.offset() - off7));
              }
    rdm4 = d4;
  }

}
// =========================================================================
// Direct zero-alloc BLAS-3 Stage 2 & Stage 3 contractions for SS-SR (is == js)
// sectors: arbs, arbi, airj, risj, airs.
// Eliminates all dshift_contract::contract dynamic allocs/transposes and
// redundant mpi==1 allreduce(), enabling unified single-region state parallelism.
// =========================================================================

void contract_arbs_stage23(
    const size_t n, const Matrix& smallz, const Matrix* largeq, const MatView& Vmat,
    const RDM<3>& rdm3, const Matrix& fockact, const bool use_ci,
    double* dshift_act, const size_t ldd, double* e2_ptr, double* e3_ptr) {
  const size_t m = static_cast<size_t>(Vmat.ndim());
  if (n == 0 || m == 0) return;
  const size_t n2 = n * n, n4 = n2 * n2;
  const int mi = static_cast<int>(m), n2i = static_cast<int>(n2), n4i = static_cast<int>(n4);
  const double one = 1.0, zero = 0.0;

  // Stage 2: Q = Z^T * V (m x n^2), R(j0+n*j1, j2+n*j3) = Q^T * V (n^2 x n^2)
  vector<double> Q(m * n2), R(n4);
  dgemm_("T", "N", mi, n2i, mi, one, smallz.data(), mi, Vmat.data(), mi, zero, Q.data(), mi);
  dgemm_("T", "N", n2i, n2i, mi, one, Q.data(), mi, Vmat.data(), mi, zero, R.data(), n2i);

  // Permute R_perm(j0, j2, j1, j3) = R(j0, j1, j2, j3)
  vector<double> R_perm(n4);
  for (size_t j3 = 0; j3 < n; ++j3)
    for (size_t j1 = 0; j1 < n; ++j1)
      for (size_t j2 = 0; j2 < n; ++j2)
        for (size_t j0 = 0; j0 < n; ++j0)
          R_perm[j0 + n * (j2 + n * (j1 + n * j3))] = R[(j0 + n * j1) + n2 * (j2 + n * j3)];

  // Stage 3: dshift(j4, j5) += sum_k R_perm[k] * rdm3[k, j4+n*j5]
  vector<double> d_tmp(n2, 0.0);
  dgemv_("T", n4i, n2i, one, rdm3.data(), n4i, R_perm.data(), 1, zero, d_tmp.data(), 1);
  for (size_t j5 = 0; j5 < n; ++j5)
    for (size_t j4 = 0; j4 < n; ++j4)
      dshift_act[j4 + ldd * j5] += d_tmp[j4 + n * j5];

  if (use_ci && largeq) {
    // Stage 2 CI: E = (W^T * V)^T * V -> e2(j0, j2, j1, j3) += E(j0+n*j1, j2+n*j3)
    vector<double> E(n4);
    dgemm_("T", "N", mi, n2i, mi, one, largeq->data(), mi, Vmat.data(), mi, zero, Q.data(), mi);
    dgemm_("T", "N", n2i, n2i, mi, one, Q.data(), mi, Vmat.data(), mi, zero, E.data(), n2i);
    for (size_t j3 = 0; j3 < n; ++j3)
      for (size_t j1 = 0; j1 < n; ++j1)
        for (size_t j2 = 0; j2 < n; ++j2)
          for (size_t j0 = 0; j0 < n; ++j0)
            e2_ptr[j0 + n * (j2 + n * (j1 + n * j3))] += E[(j0 + n * j1) + n2 * (j2 + n * j3)];

    // Stage 3 CI: e3(j0, j2, j1, j3, j4, j5) += 2 * R_perm(j0, j2, j1, j3) * fockact(j4, j5)
    for (size_t j5 = 0; j5 < n; ++j5)
      for (size_t j4 = 0; j4 < n; ++j4) {
        const double fv = 2.0 * fockact.element(j4, j5);
        double* const dst = e3_ptr + n4 * (j4 + n * j5);
        for (size_t k = 0; k < n4; ++k) dst[k] += fv * R_perm[k];
      }
  }
}

void contract_arbi_stage23(
    const size_t n, const Matrix& smallz, const Matrix* largeq, const MatView& Vmat,
    const RDM<2>& rdm2, const Matrix& fockact, const bool use_ci,
    double* dshift_act, const size_t ldd, double* e1_ptr, double* e2_ptr) {
  const size_t m = static_cast<size_t>(Vmat.ndim());
  if (n == 0 || m == 0) return;
  const size_t n2 = n * n;
  const int mi = static_cast<int>(m), ni = static_cast<int>(n), n2i = static_cast<int>(n2);
  const double one = 1.0, zero = 0.0;

  // Stage 2: Q = Z^T * V (m x n), R = Q^T * V (n x n)
  vector<double> Q(m * n), R(n2);
  dgemm_("T", "N", mi, ni, mi, one, smallz.data(), mi, Vmat.data(), mi, zero, Q.data(), mi);
  dgemm_("T", "N", ni, ni, mi, one, Q.data(), mi, Vmat.data(), mi, zero, R.data(), ni);

  // Stage 3: dshift(j2, j3) += sum_{j0,j1} R(j0, j1) * rdm2(j0, j1, j2, j3)
  vector<double> d_tmp(n2, 0.0);
  dgemv_("T", n2i, n2i, one, rdm2.data(), n2i, R.data(), 1, zero, d_tmp.data(), 1);
  for (size_t j3 = 0; j3 < n; ++j3)
    for (size_t j2 = 0; j2 < n; ++j2)
      dshift_act[j2 + ldd * j3] += d_tmp[j2 + n * j3];

  if (use_ci && largeq) {
    dgemm_("T", "N", mi, ni, mi, one, largeq->data(), mi, Vmat.data(), mi, zero, Q.data(), mi);
    dgemm_("T", "N", ni, ni, mi, one, Q.data(), mi, Vmat.data(), mi, one, e1_ptr, ni);
    for (size_t j3 = 0; j3 < n; ++j3)
      for (size_t j2 = 0; j2 < n; ++j2) {
        const double fv = 2.0 * fockact.element(j2, j3);
        double* const dst = e2_ptr + n2 * (j2 + n * j3);
        for (size_t k = 0; k < n2; ++k) dst[k] += fv * R[k];
      }
  }
}

void contract_airj_stage23(
    const size_t n, const Matrix& smallz, const Matrix* largeq, const MatView& Vmat,
    const RDM<1>& rdm1, const RDM<2>& rdm2, const Matrix& fockact, const bool use_ci,
    double* dshift_act, const size_t ldd, double* e1_ptr, double* e2_ptr) {
  const size_t m = static_cast<size_t>(Vmat.ndim());
  if (n == 0 || m == 0) return;
  const size_t n2 = n * n;
  const int mi = static_cast<int>(m), ni = static_cast<int>(n), n2i = static_cast<int>(n2);
  const double one = 1.0, zero = 0.0;

  // Stage 2: Q = Z^T * V (m x n), R = Q^T * V (n x n)
  vector<double> Q(m * n), R(n2);
  dgemm_("T", "N", mi, ni, mi, one, smallz.data(), mi, Vmat.data(), mi, zero, Q.data(), mi);
  dgemm_("T", "N", ni, ni, mi, one, Q.data(), mi, Vmat.data(), mi, zero, R.data(), ni);

  // Stage 3 (is == js):
  vector<double> d_tmp(n2, 0.0);
  dgemv_("T", n2i, n2i, -1.0, rdm2.data(), n2i, R.data(), 1, zero, d_tmp.data(), 1);
  double trR = 0.0;
  for (size_t k = 0; k < n; ++k) trR += R[k + n * k];
  const double* const r1 = rdm1.data();
  for (size_t j3 = 0; j3 < n; ++j3) {
    for (size_t j2 = 0; j2 < n; ++j2) {
      double s = d_tmp[j2 + n * j3] + 2.0 * R[j3 + n * j2] + 2.0 * trR * r1[j2 + n * j3];
      for (size_t j0 = 0; j0 < n; ++j0) s -= R[j0 + n * j2] * r1[j0 + n * j3];
      for (size_t j1 = 0; j1 < n; ++j1) s -= R[j3 + n * j1] * r1[j1 + n * j2];
      dshift_act[j2 + ldd * j3] += s;
    }
  }

  if (use_ci && largeq) {
    dgemm_("T", "N", mi, ni, mi, one, largeq->data(), mi, Vmat.data(), mi, zero, Q.data(), mi);
    dgemm_("T", "N", ni, ni, mi, -1.0, Q.data(), mi, Vmat.data(), mi, one, e1_ptr, ni);
    for (size_t j3 = 0; j3 < n; ++j3) {
      for (size_t j2 = 0; j2 < n; ++j2) {
        const double f23 = fockact.element(j2, j3);
        const double fv = -2.0 * f23;
        double* const dst = e2_ptr + n2 * (j2 + n * j3);
        for (size_t k = 0; k < n2; ++k) dst[k] += fv * R[k];
        e1_ptr[j2 + n * j3] += 4.0 * trR * f23;
      }
    }
    for (size_t j3 = 0; j3 < n; ++j3)
      for (size_t j0 = 0; j0 < n; ++j0) {
        double s = 0.0;
        for (size_t j1 = 0; j1 < n; ++j1) s += R[j0 + n * j1] * fockact.element(j1, j3);
        // SS-SR hole block: the two one-sided CI terms must add to -2(RF + FR).
        e1_ptr[j3 + n * j0] -= 2.0 * s;
      }
    for (size_t j2 = 0; j2 < n; ++j2)
      for (size_t j1 = 0; j1 < n; ++j1) {
        double s = 0.0;
        for (size_t j0 = 0; j0 < n; ++j0) s += R[j0 + n * j1] * fockact.element(j2, j0);
        e1_ptr[j1 + n * j2] -= 2.0 * s;
      }
  }
}

void contract_risj_stage23(
    const size_t n, const Matrix& smallz, const Matrix* largeq, const MatView& Vmat,
    const RDM<1>& rdm1, const RDM<2>& rdm2, const RDM<3>& rdm3,
    const Matrix& fockact, const bool use_ci,
    double* dshift_act, const size_t ldd, double* e1_ptr, double* e2_ptr, double* e3_ptr) {
  const size_t m = static_cast<size_t>(Vmat.ndim());
  if (n == 0 || m == 0) return;
  const size_t n2 = n * n, n4 = n2 * n2;
  const int mi = static_cast<int>(m), n2i = static_cast<int>(n2), n4i = static_cast<int>(n4);
  const double one = 1.0, zero = 0.0;

  // Stage 2: Q = Z^T * V, M = Q^T * V, R(j0, j2, j1, j3) = M(j0+n*j1, j2+n*j3)
  vector<double> Q(m * n2), M(n4), R(n4);
  dgemm_("T", "N", mi, n2i, mi, one, smallz.data(), mi, Vmat.data(), mi, zero, Q.data(), mi);
  dgemm_("T", "N", n2i, n2i, mi, one, Q.data(), mi, Vmat.data(), mi, zero, M.data(), n2i);
  for (size_t j3 = 0; j3 < n; ++j3)
    for (size_t j1 = 0; j1 < n; ++j1)
      for (size_t j2 = 0; j2 < n; ++j2)
        for (size_t j0 = 0; j0 < n; ++j0)
          R[j0 + n * (j2 + n * (j1 + n * j3))] = M[(j0 + n * j1) + n2 * (j2 + n * j3)];

  if (use_ci && largeq) {
    dgemm_("T", "N", mi, n2i, mi, one, largeq->data(), mi, Vmat.data(), mi, zero, Q.data(), mi);
    dgemm_("T", "N", n2i, n2i, mi, one, Q.data(), mi, Vmat.data(), mi, zero, M.data(), n2i);
    for (size_t j3 = 0; j3 < n; ++j3)
      for (size_t j1 = 0; j1 < n; ++j1)
        for (size_t j2 = 0; j2 < n; ++j2)
          for (size_t j0 = 0; j0 < n; ++j0) {
            const double v = M[(j0 + n * j1) + n2 * (j2 + n * j3)];
            e2_ptr[j0 + n * (j2 + n * (j1 + n * j3))] += v;
            if (j2 == j1) e1_ptr[j0 + n * j3] += v;
            if (j1 == j3) e1_ptr[j0 + n * j2] += -2.0 * v;
            if (j0 == j2) e1_ptr[j1 + n * j3] += -2.0 * v;
            if (j0 == j3) e1_ptr[j1 + n * j2] += v;
          }
  }

  // Stage 3 (is == js): 4 partial traces + collapsed W2 matrix (exact match to 50 terms!)
  vector<double> T_bc(n2, 0.0), T_cd(n2, 0.0), T_ab(n2, 0.0), T_ad(n2, 0.0);
  for (size_t d = 0; d < n; ++d)
    for (size_t c = 0; c < n; ++c)
      for (size_t b = 0; b < n; ++b)
        for (size_t a = 0; a < n; ++a) {
          const double v = R[a + n * (b + n * (c + n * d))];
          if (b == c) T_bc[a + n * d] += v;
          if (c == d) T_cd[a + n * b] += v;
          if (a == b) T_ab[c + n * d] += v;
          if (a == d) T_ad[b + n * c] += v;
        }
  double tr_abcd = 0.0, tr_adbc = 0.0;
  for (size_t y = 0; y < n; ++y) {
    tr_abcd += T_ab[y + n * y];
    tr_adbc += T_ad[y + n * y];
  }
  vector<double> W2(n2);
  for (size_t q = 0; q < n; ++q)
    for (size_t p = 0; p < n; ++p)
      W2[p + n * q] = T_bc[p + n * q] - 2.0 * T_cd[p + n * q] - 2.0 * T_ab[p + n * q] + T_ad[q + n * p];

  // O(n^6) dshift += R * rdm3, and O(n^4) dshift += W2 * rdm2
  vector<double> d_tmp(n2, 0.0);
  dgemv_("T", n4i, n2i, one, rdm3.data(), n4i, R.data(), 1, zero, d_tmp.data(), 1);
  dgemv_("T", n2i, n2i, one, rdm2.data(), n2i, W2.data(), 1, one, d_tmp.data(), 1);

  const double* const r1 = rdm1.data();
  const double* const r2 = rdm2.data();
  const double tr_coeff = 4.0 * tr_abcd - 2.0 * tr_adbc;
  for (size_t j3 = 0; j3 < n; ++j3)
    for (size_t j2 = 0; j2 < n; ++j2)
      d_tmp[j2 + n * j3] += tr_coeff * r1[j2 + n * j3];

  // O(n^5) & O(n^4) terms into d_tmp (and e1/e2 when use_ci)
  for (size_t j4 = 0; j4 < n; ++j4) {
    for (size_t j1 = 0; j1 < n; ++j1) {
      for (size_t j5 = 0; j5 < n; ++j5) {
        for (size_t j0 = 0; j0 < n; ++j0) {
          const double r = R[j0 + n * (j5 + n * (j1 + n * j4))];
          d_tmp[j5 + n * j1] += r * r1[j0 + n * j4];
          d_tmp[j4 + n * j1] += -2.0 * r * r1[j0 + n * j5];
          d_tmp[j5 + n * j0] += -2.0 * r * r1[j1 + n * j4];
          d_tmp[j4 + n * j0] += r * r1[j1 + n * j5];
          for (size_t j3 = 0; j3 < n; ++j3) {
            d_tmp[j5 + n * j3] += r * r2[j1 + n * (j4 + n * (j0 + n * j3))];
            d_tmp[j4 + n * j3] += r * r2[j0 + n * (j5 + n * (j1 + n * j3))];
          }
          for (size_t j2 = 0; j2 < n; ++j2) {
            d_tmp[j2 + n * j1] += r * r2[j0 + n * (j5 + n * (j2 + n * j4))];
            d_tmp[j2 + n * j0] += r * r2[j2 + n * (j5 + n * (j1 + n * j4))];
          }
          if (use_ci) {
            e1_ptr[j0 + n * j4] += 2.0 * r * fockact.element(j5, j1);
            e1_ptr[j0 + n * j5] += -4.0 * r * fockact.element(j4, j1);
            e1_ptr[j1 + n * j4] += -4.0 * r * fockact.element(j5, j0);
            e1_ptr[j1 + n * j5] += 2.0 * r * fockact.element(j4, j0);
            for (size_t j3 = 0; j3 < n; ++j3) {
              e2_ptr[j1 + n * (j4 + n * (j0 + n * j3))] += 2.0 * r * fockact.element(j5, j3);
              e2_ptr[j0 + n * (j5 + n * (j1 + n * j3))] += 2.0 * r * fockact.element(j4, j3);
            }
            for (size_t j2 = 0; j2 < n; ++j2) {
              e2_ptr[j0 + n * (j5 + n * (j2 + n * j4))] += 2.0 * r * fockact.element(j2, j1);
              e2_ptr[j2 + n * (j5 + n * (j1 + n * j4))] += 2.0 * r * fockact.element(j2, j0);
            }
          }
        }
      }
    }
  }
  for (size_t b = 0; b < n; ++b) {
    for (size_t a = 0; a < n; ++a) {
      d_tmp[b + n * a] += -2.0 * W2[a + n * b];
      for (size_t c = 0; c < n; ++c) {
        d_tmp[b + n * c] += W2[a + n * b] * r1[a + n * c];
        d_tmp[a + n * b] += r1[a + n * c] * W2[b + n * c];
      }
    }
  }
  for (size_t j3 = 0; j3 < n; ++j3)
    for (size_t j2 = 0; j2 < n; ++j2)
      dshift_act[j2 + ldd * j3] += d_tmp[j2 + n * j3];

  if (use_ci) {
    const double tr_ci = 8.0 * tr_abcd - 4.0 * tr_adbc;
    for (size_t j3 = 0; j3 < n; ++j3) {
      for (size_t j2 = 0; j2 < n; ++j2) {
        const size_t col = j2 + n * j3;
        const double f23 = fockact.element(j2, j3);
        const double fv = 2.0 * f23;
        double* const e3_col = e3_ptr + n4 * col;
        for (size_t k = 0; k < n4; ++k) e3_col[k] += fv * R[k];
        double* const e2_col = e2_ptr + n2 * col;
        for (size_t k = 0; k < n2; ++k) e2_col[k] += fv * W2[k];
        e1_ptr[col] += tr_ci * f23;
      }
    }
    for (size_t c = 0; c < n; ++c)
      for (size_t a = 0; a < n; ++a) {
        double s = 0.0;
        for (size_t b = 0; b < n; ++b)
          s += W2[a + n * b] * fockact.element(b, c) + fockact.element(a, b) * W2[b + n * c];
        e1_ptr[a + n * c] += 2.0 * s;
      }
  }
}

void contract_airs_stage23(
    const size_t n, const Matrix& smallz, const Matrix* largeq, const MatView& Vmat,
    const RDM<1>& rdm1, const RDM<2>& rdm2, const RDM<3>& rdm3,
    const Matrix& fockact, const bool use_ci, const bool disable_airs_proj,
    double* dshift_act, const size_t ldd, double* e1_ptr, double* e2_ptr, double* e3_ptr) {
  const size_t m = static_cast<size_t>(Vmat.ndim());
  if (n == 0 || m == 0) return;
  const size_t n2 = n * n, n4 = n2 * n2;
  const int mi = static_cast<int>(m), p = static_cast<int>(n2), n4i = static_cast<int>(n4);
  const double one = 1.0, zero = 0.0;

  // Stage 2 (is == js): build RmatA and RmatC (and CI e2/e1 updates)
  vector<double> RA(n4, 0.0), RC(n4, 0.0);
  const double* const ai = Vmat.data();
  const double* const bi = ai + n2 * m;
  vector<double> ui(n2 * m), tmp(n2 * m), uprod(n4), bprod(n4);
  for (size_t i = 0; i < ui.size(); ++i) ui[i] = 2.0 * ai[i] - bi[i];

  auto project = [&](const double* const h) {
    if (!disable_airs_proj) {
      dgemm_("N", "N", mi, p, mi, one, h, mi, ui.data(), mi, zero, tmp.data(), mi);
      dgemm_("T", "N", p, p, mi, one, ui.data(), mi, tmp.data(), mi, zero, uprod.data(), p);
      dgemm_("N", "N", mi, p, mi, one, h, mi, bi, mi, zero, tmp.data(), mi);
      dgemm_("T", "N", p, p, mi, one, bi, mi, tmp.data(), mi, zero, bprod.data(), p);
    } else {
      // Explicit QmatA = H^T * (2A-B), QmatB = H^T * (-A), QmatC = H^T * B
      vector<double> qa(m * n2), qb(m * n2), qc(m * n2);
      dgemm_("T", "N", mi, p, mi, one, h, mi, ui.data(), mi, zero, qa.data(), mi);
      dgemm_("T", "N", mi, p, mi, -1.0, h, mi, ai, mi, zero, qb.data(), mi);
      dgemm_("T", "N", mi, p, mi, one, h, mi, bi, mi, zero, qc.data(), mi);
      dgemm_("T", "N", p, p, mi, one, qa.data(), mi, ai, mi, zero, uprod.data(), p);
      dgemm_("T", "N", p, p, mi, one, qb.data(), mi, bi, mi, one, uprod.data(), p);
      dgemm_("T", "N", p, p, mi, one, qc.data(), mi, bi, mi, zero, bprod.data(), p);
      // Store directly: in disable_airs_proj, uprod holds K_A directly, bprod holds K_C directly!
    }
  };

  project(smallz.data());
  for (size_t q = 0; q < n2; ++q) {
    const size_t k = q % n, l = q / n;
    for (size_t j = 0; j < n; ++j)
      for (size_t i = 0; i < n; ++i) {
        const size_t idx = i + n * j + n2 * q;
        const double c = bprod[idx];
        const double a = disable_airs_proj ? uprod[idx] : (0.5 * (uprod[idx] - c));
        RA[i + n * (j + n * (l + n * k))] = a;
        RC[i + n * (j + n * (l + n * k))] = c;
      }
  }
  if (use_ci && largeq) {
    project(largeq->data());
    for (size_t q = 0; q < n2; ++q) {
      const size_t k = q % n, l = q / n;
      for (size_t j = 0; j < n; ++j)
        for (size_t i = 0; i < n; ++i) {
          const size_t idx = i + n * j + n2 * q;
          const double c = bprod[idx];
          const double a = disable_airs_proj ? uprod[idx] : (0.5 * (uprod[idx] - c));
          e2_ptr[i + n * (j + n * (l + n * k))] += a;
          e2_ptr[j + n * (l + n * (k + n * i))] -= c;
          if (j == l) {
            e1_ptr[i + n * k] += a;
            e1_ptr[k + n * i] += 2.0 * c;
          }
        }
    }
  }

  // Stage 3 (is == js): combine Reff(a,b,c,d) = RA(a,b,c,d) - RC(d,a,b,c) -> 2x less rdm3/e3 work!
  vector<double> Reff(n4);
  for (size_t d = 0; d < n; ++d)
    for (size_t c = 0; c < n; ++c)
      for (size_t b = 0; b < n; ++b)
        for (size_t a = 0; a < n; ++a)
          Reff[a + n * (b + n * (c + n * d))] =
              RA[a + n * (b + n * (c + n * d))] - RC[d + n * (a + n * (b + n * c))];

  vector<double> d_tmp(n2, 0.0);
  dgemv_("T", n4i, p, one, rdm3.data(), n4i, Reff.data(), 1, zero, d_tmp.data(), 1);

  // Combined partial trace M_tr(p, q) = sum_x [RA(p, x, x, q) + 2*RC(q, x, x, p)]
  vector<double> M_tr(n2, 0.0);
  for (size_t j5 = 0; j5 < n; ++j5)
    for (size_t x = 0; x < n; ++x)
      for (size_t j0 = 0; j0 < n; ++j0) {
        M_tr[j0 + n * j5] += RA[j0 + n * (x + n * (x + n * j5))];
        M_tr[j5 + n * j0] += 2.0 * RC[j0 + n * (x + n * (x + n * j5))];
      }
  // d_tmp(j2, j3) += sum_k rdm2(j2, j3, k) * M_tr[k]
  dgemv_("N", p, p, one, rdm2.data(), p, M_tr.data(), 1, one, d_tmp.data(), 1);

  const double* const r1 = rdm1.data();
  const double* const r2 = rdm2.data();
  for (size_t j5 = 0; j5 < n; ++j5) {
    for (size_t j4 = 0; j4 < n; ++j4) {
      for (size_t j1 = 0; j1 < n; ++j1) {
        for (size_t j0 = 0; j0 < n; ++j0) {
          const size_t i4 = j0 + n * (j1 + n * (j4 + n * j5));
          const double ra = RA[i4];
          const double rc = RC[i4];
          d_tmp[j1 + n * j4] += ra * r1[j0 + n * j5];
          d_tmp[j4 + n * j1] += 2.0 * rc * r1[j5 + n * j0];
          for (size_t k = 0; k < n; ++k) {
            d_tmp[k + n * j4] += ra * r2[j0 + n * (j1 + n * (k + n * j5))];
            d_tmp[j1 + n * k] += ra * r2[j0 + n * (k + n * (j4 + n * j5))];
            d_tmp[k + n * j1] -= rc * r2[k + n * (j4 + n * (j5 + n * j0))];
            d_tmp[j4 + n * k] -= rc * r2[j1 + n * (k + n * (j5 + n * j0))];
          }
          if (use_ci) {
            e1_ptr[j0 + n * j5] += 2.0 * ra * fockact.element(j1, j4);
            e1_ptr[j5 + n * j0] += 4.0 * rc * fockact.element(j4, j1);
            for (size_t k = 0; k < n; ++k) {
              e2_ptr[j0 + n * (j1 + n * (k + n * j5))] += 2.0 * ra * fockact.element(k, j4);
              e2_ptr[j0 + n * (k + n * (j4 + n * j5))] += 2.0 * ra * fockact.element(j1, k);
              e2_ptr[k + n * (j4 + n * (j5 + n * j0))] -= 2.0 * rc * fockact.element(k, j1);
              e2_ptr[j1 + n * (k + n * (j5 + n * j0))] -= 2.0 * rc * fockact.element(j4, k);
            }
          }
        }
      }
    }
  }
  for (size_t j3 = 0; j3 < n; ++j3)
    for (size_t j2 = 0; j2 < n; ++j2)
      dshift_act[j2 + ldd * j3] += d_tmp[j2 + n * j3];

  if (use_ci) {
    for (size_t j3 = 0; j3 < n; ++j3) {
      for (size_t j2 = 0; j2 < n; ++j2) {
        const size_t col = j2 + n * j3;
        const double fv = 2.0 * fockact.element(j2, j3);
        double* const e3_col = e3_ptr + n4 * col;
        for (size_t k = 0; k < n4; ++k) e3_col[k] += fv * Reff[k];
        for (size_t k = 0; k < n2; ++k) e2_ptr[col + n2 * k] += fv * M_tr[k];
      }
    }
  }
}

} // namespace


tuple<shared_ptr<RDM<1>>,shared_ptr<RDM<2>>,shared_ptr<RDM<3>>,shared_ptr<RDM<4>>> MSCASPT2::MSCASPT2::feed_rdm(const int ist, const int jst, const bool with_four) const {
  FedRdms entry;
  gather_shift_rdms(entry, info_->nact(), ist, jst, with_four, rdm1all_, rdm2all_, rdm3all_, rdm4all_);
  return entry;
}


tuple<shared_ptr<Matrix>,shared_ptr<VecRDM<1>>,shared_ptr<VecRDM<2>>,shared_ptr<VecRDM<3>>,shared_ptr<VecRDM<3>>,vector<double>>
  MSCASPT2::MSCASPT2::make_d2_imag(vector<shared_ptr<RDM<3>>>* direct4_weights, const bool legacy, const bool need_ci) const {
  const bool use_ci = need_ci || legacy || !info_->sssr();
  const size_t nact = info_->nact();
  const int nstates = nact ? info_->ciwfn()->nstates() : 1;
  const size_t nclosed = info_->nclosed();
  const size_t ncore = info_->ncore();
  const size_t nclo = nclosed - ncore;

  Timer timer(1);

  if (direct4_weights) {
    if (legacy || !info_->sssr() || direct4_weights->size() != static_cast<size_t>(nstates))
      throw std::logic_error("direct fourth-RDM shift density requires generated SS-SR state weights");
    for (const auto& weight : *direct4_weights)
      if (!weight || static_cast<size_t>(weight->norb()) != nact)
        throw std::logic_error("direct fourth-RDM shift weight has incompatible active dimensions");
  }

  // Store the collected ranks by state pair when the complete cache fits. A later
  // rank-four consumer adds just that tensor to a previously populated entry.
  unique_ptr<xms_memory::Workspace> feed_workspace;
  map<pair<int,int>, FedRdms> feed_rdm_cache;
  size_t feed_words = 0;
  bool cache_feed_rdm = !legacy && dshift_contract::feed_rdm_cache_fits(
      nact, nstates, info_->sssr(), direct4_weights == nullptr, &feed_words);
  if (cache_feed_rdm && xms_memory::ledger()) {
    try {
      feed_workspace.reset(new xms_memory::Workspace(feed_words * sizeof(double)));
    } catch (const xms_memory::Refused&) {
      // Optional memoization. The uncached route gathers one pair per worker.
      cache_feed_rdm = false;
    }
  }
  if (xms_memory::enabled())
    xms_memory::event("dshift",direct4_weights ? "feed123" : "feed1234",
                      cache_feed_rdm ? "admitted" : "bypass",{cache_feed_rdm ? feed_words : 0});
  const bool full_feed = ::bagel::smith_opt::active_config().dshift_full_feed;
  const bool all_ranks = !direct4_weights && (legacy || full_feed);
  auto feed_rdm_cached = [&](const int bra, const int ket, const bool needs_four) -> FedRdms {
    if (direct4_weights && needs_four)
      throw std::logic_error("explicit fourth-RDM shift consumer has no direct projection");
    FedRdms scratch;
    FedRdms& entry = cache_feed_rdm ? feed_rdm_cache[std::make_pair(bra, ket)] : scratch;
    gather_shift_rdms(entry, nact, bra, ket, all_ranks || needs_four, rdm1all_, rdm2all_, rdm3all_, rdm4all_);
    return entry;
  };

  shared_ptr<Matrix> dshift = den2_->clone();
  auto e1 = make_shared<VecRDM<1>>();
  auto e2 = make_shared<VecRDM<2>>();
  auto e3 = make_shared<VecRDM<3>>();
  auto e4 = make_shared<VecRDM<3>>();
  vector<double> nimag;
  nimag.resize(nstates);

  for (int i = 0; i != nstates; ++i)
    nimag[i] = 0.0;

  if (nact) {
    for (size_t is = 0; is != nstates; ++is)
      for (size_t js = 0; js != nstates; ++js)
        if (!info_->sssr() || is == js) {
          if (use_ci) {
            e1->emplace(is, js, make_shared<RDM<1>>(nact));
            e2->emplace(is, js, make_shared<RDM<2>>(nact));
            e3->emplace(is, js, make_shared<RDM<3>>(nact));
          }
          e4->emplace(is, js, make_shared<RDM<3>>(nact));
        }
  }

  const auto& opt_cfg = ::bagel::smith_opt::active_config();
  const double shift2 = info_->shift() * info_->shift();
  const bool use_dview =
      (auto_rt::pt2_denom_mode() >= 2) && info_->sssr() && info_->shift_imag() && info_->shift() != 0.0 && mpi__->size() == 1;
  shared_ptr<const CASPT2::DenominatorView> dview = use_dview ? t_orthogonal_->denom_view() : nullptr;
  const bool use_fast_dshift = !legacy && mpi__->size() == 1 && (dshift_fast_enabled() || use_dview);

  bool dshift_windows_local = true;
  for (int st = 0; st < nstates && dshift_windows_local; ++st) {
    if (!::bagel::smith_opt::multitensor_windows_are_local(t_orthogonal_->data(st)) ||
        !::bagel::smith_opt::multitensor_windows_are_local(l_orthogonal_->data(st)))
      dshift_windows_local = false;
  }
  if (dshift_windows_local) {
    if (!::bagel::smith_opt::tensor_map_windows_are_local(rdm1all_) ||
        !::bagel::smith_opt::tensor_map_windows_are_local(rdm2all_) ||
        !::bagel::smith_opt::tensor_map_windows_are_local(rdm3all_) ||
        (!direct4_weights && !::bagel::smith_opt::tensor_map_windows_are_local(rdm4all_)))
      dshift_windows_local = false;
  }
  const bool want_state_par =
      ::bagel::smith_opt::can_parallel_smith_states(opt_cfg, dshift_windows_local, nstates) &&
      info_->sssr() && !legacy;
  if (use_fast_dshift && !use_dview && want_state_par) {
    t_orthogonal_->ensure_denom_materialized();
    for (int st = 0; st < nstates && dshift_windows_local; ++st) {
      if (!::bagel::smith_opt::multitensor_windows_are_local(t_orthogonal_->denom(st)))
        dshift_windows_local = false;
    }
  }
  const bool state_par_dshift =
      ::bagel::smith_opt::can_parallel_smith_states(opt_cfg, dshift_windows_local, nstates) &&
      info_->sssr() && !legacy;

  auto make_phi_vec = [&](const int ext, const int st) -> vector<double> {
    const size_t sz = t_orthogonal_->shalf(ext, st).ndim();
    vector<double> out(sz);
    for (size_t j = 0; j < sz; ++j)
      out[j] = t_orthogonal_->phi(ext, st, j);
    return out;
  };

  auto run_stage1_par = [&](const size_t extra_worker_bytes, auto&& fn) {
    if (state_par_dshift) {
      const int total_p = ::bagel::thread_budget::total_threads();
      const size_t nmo = dshift->ndim();
      const size_t wbytes = nmo * nmo * sizeof(double) + extra_worker_bytes + 8ull * 1024ull * 1024ull;
      const size_t extra_reserved = static_cast<size_t>(nstates) * nmo * nmo * sizeof(double);
      const size_t budget_bytes = ::bagel::smith_opt::state_memory_budget_bytes(
          opt_cfg, ::bagel::smith_opt::StateMemoryPhase::DShift, wbytes, extra_reserved);
      const auto sched = ::bagel::thread_budget::choose_state_schedule(
          static_cast<int>(nstates), total_p, wbytes, budget_bytes,
          opt_cfg.state_teams, opt_cfg.state_inner_threads);
      if (sched.outer_teams > 1) {
        vector<Matrix> loc_dshift;
        loc_dshift.reserve(nstates);
        for (int s = 0; s < nstates; ++s)
          loc_dshift.emplace_back(nmo, nmo, true);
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
          for (int istate = 0; istate < static_cast<int>(nstates); ++istate) {
            if (exc.has_exception()) continue;
            exc.run([&]() { fn(istate, loc_dshift[istate]); });
          }
        }
        exc.rethrow_if_any();
        for (int s = 0; s < nstates; ++s)
          *dshift += loc_dshift[s];
        return;
      }
    }
    for (int istate = 0; istate != static_cast<int>(nstates); ++istate)
      fn(istate, *dshift);
  };

  // Unified single-region state-parallel fast path across ALL 8 sectors (SS-SR, mpi==1):
  // Eliminates 5 serial Stage 2/3 sector loops (arbs/arbi/airj/risj/airs), all dynamic
  // dshift_contract::contract allocations, all redundant mpi==1 allreduce() calls, and
  // 7 per-sector OpenMP fork/joins. Legacy & dshift_mode="check" paths remain intact below.
  const bool unified_sssr_fast =
      use_fast_dshift && info_->sssr() && !legacy && (mpi__->size() == 1) &&
      !opt_cfg.dshift_disable_trace;
  if (unified_sssr_fast) {
    const size_t nmo = dshift->ndim();
    const size_t nact2 = nact * nact;
    const size_t nact3 = nact2 * nact;
    const size_t nact6 = nact3 * nact3;
    const bool need_rdm4 = (direct4_weights == nullptr);
    const bool disable_airs_proj = opt_cfg.dshift_disable_airs_projection;

    // Pre-extract read-only pointers & phi vectors for all (sector, state) before OMP.
    array<vector<const Tensor_<double>*>, Excitations::total> t_all, l_all, dp_all;
    array<vector<vector<double>>, Excitations::total> phi_all;
    size_t max_nint_s1 = 0, max_nint_other = 0;
    for (int ext = Excitations::arbs; ext < Excitations::total; ++ext) {
      t_all[ext].resize(static_cast<size_t>(nstates), nullptr);
      l_all[ext].resize(static_cast<size_t>(nstates), nullptr);
      dp_all[ext].resize(static_cast<size_t>(nstates), nullptr);
      phi_all[ext].resize(static_cast<size_t>(nstates));
      for (int is = 0; is < nstates; ++is) {
        t_all[ext][is] = t_orthogonal_->data(is)->at(ext).get();
        l_all[ext][is] = l_orthogonal_->data(is)->at(ext).get();
        if (ext != Excitations::aibj && !use_dview)
          dp_all[ext][is] = t_orthogonal_->denom(is)->at(ext).get();
        if (ext != Excitations::aibj) {
          phi_all[ext][is] = make_phi_vec(ext, is);
          if (ext == Excitations::arst || ext == Excitations::rist)
            max_nint_s1 = std::max<size_t>(max_nint_s1, phi_all[ext][is].size());
          else
            max_nint_other = std::max<size_t>(max_nint_other, phi_all[ext][is].size());
        }
      }
    }

    vector<RDM<1>*> e1_v(static_cast<size_t>(nstates), nullptr);
    vector<RDM<2>*> e2_v(static_cast<size_t>(nstates), nullptr);
    vector<RDM<3>*> e3_v(static_cast<size_t>(nstates), nullptr);
    vector<RDM<3>*> e4_v(static_cast<size_t>(nstates), nullptr);
    if (nact > 0) {
      for (int is = 0; is < nstates; ++is) {
        if (use_ci) {
          e1_v[is] = e1->at(is, is).get();
          e2_v[is] = e2->at(is, is).get();
          e3_v[is] = e3->at(is, is).get();
        }
        e4_v[is] = e4->at(is, is).get();
      }
    }

    vector<FedRdms> rdm_st;
    if (nact > 0 && cache_feed_rdm) {
      rdm_st.resize(static_cast<size_t>(nstates));
      for (int is = 0; is < nstates; ++is)
        rdm_st[is] = feed_rdm_cached(is, is, need_rdm4);
    }

    const size_t k_ext = std::max<size_t>(
        static_cast<size_t>(t_orthogonal_->virt().size()),
        static_cast<size_t>(t_orthogonal_->closed().size()));
    const size_t rdm_pair_bytes =
        (nact2 + nact2 * nact2 + nact6 + (need_rdm4 ? nact6 * nact2 : 0ull)) * sizeof(double);
    const size_t fact_bytes = (4ull * max_nint_s1 * k_ext + 4ull * k_ext * nact3) * sizeof(double);
    const size_t dense_bytes = (2ull * max_nint_s1 * max_nint_s1 + max_nint_s1 * nact3) * sizeof(double);
    const size_t other_bytes = 4ull * max_nint_other * max_nint_other * sizeof(double);
    const size_t wbytes =
        2ull * nact6 * sizeof(double) +
        std::max<size_t>(std::max<size_t>(fact_bytes, dense_bytes), other_bytes) +
        nmo * nmo * sizeof(double) + (!cache_feed_rdm ? rdm_pair_bytes : 0ull) +
        8ull * 1024ull * 1024ull;
    const size_t extra_reserved =
        (cache_feed_rdm ? static_cast<size_t>(nstates) * rdm_pair_bytes : 0ull) +
        static_cast<size_t>(nstates) * nmo * nmo * sizeof(double);

    int outer_uni = 1, inner_uni = ::bagel::thread_budget::worker_threads();
    if (state_par_dshift) {
      const size_t budget_bytes = ::bagel::smith_opt::state_memory_budget_bytes(
          opt_cfg, ::bagel::smith_opt::StateMemoryPhase::DShift, wbytes, extra_reserved);
      const auto sched = ::bagel::thread_budget::choose_state_schedule(
          static_cast<int>(nstates), ::bagel::thread_budget::total_threads(), wbytes, budget_bytes,
          opt_cfg.state_teams, opt_cfg.state_inner_threads);
      outer_uni = sched.outer_teams;
      inner_uni = sched.inner_threads;
    }

    auto run_all_sectors_state = [&](const int is, Matrix& dshift_out,
                                     Simple1StateScratch& ws, vector<double>& rmat_buf) {
      // 1) aibj (runs even when nact == 0; skipped when Zero-aibj Pass 3 already handled it)
      if (t_all[Excitations::aibj][is] && l_all[Excitations::aibj][is] &&
          t_all[Excitations::aibj][is]->allocated() && l_all[Excitations::aibj][is]->allocated()) {
        fast_dshift_aibj(*t_all[Excitations::aibj][is], *l_all[Excitations::aibj][is],
                         t_orthogonal_->closed(), t_orthogonal_->virt(),
                         ncore, shift2, dshift_out, nimag[is], nimag[is]);
      }

      if (nact == 0) return;

      FedRdms rdms;
      if (cache_feed_rdm) {
        rdms = rdm_st[static_cast<size_t>(is)];
      } else {
        gather_shift_rdms(rdms, nact, is, is, need_rdm4, rdm1all_, rdm2all_, rdm3all_, rdm4all_);
      }
      shared_ptr<RDM<1>> rdm1;
      shared_ptr<RDM<2>> rdm2;
      shared_ptr<RDM<3>> rdm3;
      shared_ptr<RDM<4>> rdm4;
      tie(rdm1, rdm2, rdm3, rdm4) = rdms;
      const int nth = ::bagel::thread_budget::worker_threads();
      double* const dshift_act = dshift_out.element_ptr(nclo, nclo);
      const size_t ldd = dshift_out.ndim();
      double* const e1p = use_ci ? e1_v[is]->data() : nullptr;
      double* const e2p = use_ci ? e2_v[is]->data() : nullptr;
      double* const e3p = use_ci ? e3_v[is]->data() : nullptr;
      double* const e4p = e4_v[is]->data();

      // 2) arbs
      {
        const int ext = Excitations::arbs;
        const size_t interm_size = phi_all[ext][is].size();
        if (interm_size > 0) {
          Matrix smallz(interm_size, interm_size, true);
          unique_ptr<Matrix> largeq(use_ci ? new Matrix(interm_size, interm_size, true) : nullptr);
          const size_t dataindex = ext + static_cast<size_t>(is) * Excitations::total;
          fast_dshift_simple2_alg(*t_all[ext][is], *l_all[ext][is], dp_all[ext][is], dview.get(), is, ext,
                                  t_orthogonal_->interm(dataindex), t_orthogonal_->virt(), t_orthogonal_->virt(),
                                  -1.0, -1.0, ncore, shift2, phi_all[ext][is].data(), use_ci,
                                  dshift_out, smallz, largeq.get(), nimag[is]);
          finalize_zw_inplace(smallz, largeq.get(), phi_all[ext][is].data());
          contract_arbs_stage23(nact, smallz, largeq.get(), t_orthogonal_->shalf(ext, is),
                                *rdm3, *fockact_, use_ci, dshift_act, ldd, e2p, e3p);
        }
      }
      // 3) arbi
      {
        const int ext = Excitations::arbi;
        const size_t interm_size = phi_all[ext][is].size();
        if (interm_size > 0) {
          Matrix smallz(interm_size, interm_size, true);
          unique_ptr<Matrix> largeq(use_ci ? new Matrix(interm_size, interm_size, true) : nullptr);
          const size_t dataindex = ext + static_cast<size_t>(is) * Excitations::total;
          fast_dshift_covar3_alg(*t_all[ext][is], *l_all[ext][is], dp_all[ext][is], dview.get(), is, ext,
                                 t_orthogonal_->interm(dataindex),
                                 t_orthogonal_->virt(), t_orthogonal_->closed(), t_orthogonal_->virt(),
                                 -1.0, +1.0, -1.0, ncore, shift2, phi_all[ext][is].data(), use_ci,
                                 dshift_out, smallz, largeq.get(), nimag[is]);
          finalize_zw_inplace(smallz, largeq.get(), phi_all[ext][is].data());
          contract_arbi_stage23(nact, smallz, largeq.get(), t_orthogonal_->shalf(ext, is),
                                *rdm2, *fockact_, use_ci, dshift_act, ldd, e1p, e2p);
        }
      }
      // 4) airj
      {
        const int ext = Excitations::airj;
        const size_t interm_size = phi_all[ext][is].size();
        if (interm_size > 0) {
          Matrix smallz(interm_size, interm_size, true);
          unique_ptr<Matrix> largeq(use_ci ? new Matrix(interm_size, interm_size, true) : nullptr);
          const size_t dataindex = ext + static_cast<size_t>(is) * Excitations::total;
          fast_dshift_covar3_alg(*t_all[ext][is], *l_all[ext][is], dp_all[ext][is], dview.get(), is, ext,
                                 t_orthogonal_->interm(dataindex),
                                 t_orthogonal_->closed(), t_orthogonal_->virt(), t_orthogonal_->closed(),
                                 +1.0, -1.0, +1.0, ncore, shift2, phi_all[ext][is].data(), use_ci,
                                 dshift_out, smallz, largeq.get(), nimag[is]);
          finalize_zw_inplace(smallz, largeq.get(), phi_all[ext][is].data());
          contract_airj_stage23(nact, smallz, largeq.get(), t_orthogonal_->shalf(ext, is),
                                *rdm1, *rdm2, *fockact_, use_ci, dshift_act, ldd, e1p, e2p);
        }
      }
      // 5) risj
      {
        const int ext = Excitations::risj;
        const size_t interm_size = phi_all[ext][is].size();
        if (interm_size > 0) {
          Matrix smallz(interm_size, interm_size, true);
          unique_ptr<Matrix> largeq(use_ci ? new Matrix(interm_size, interm_size, true) : nullptr);
          const size_t dataindex = ext + static_cast<size_t>(is) * Excitations::total;
          fast_dshift_simple2_alg(*t_all[ext][is], *l_all[ext][is], dp_all[ext][is], dview.get(), is, ext,
                                  t_orthogonal_->interm(dataindex), t_orthogonal_->closed(), t_orthogonal_->closed(),
                                  +1.0, +1.0, ncore, shift2, phi_all[ext][is].data(), use_ci,
                                  dshift_out, smallz, largeq.get(), nimag[is]);
          finalize_zw_inplace(smallz, largeq.get(), phi_all[ext][is].data());
          contract_risj_stage23(nact, smallz, largeq.get(), t_orthogonal_->shalf(ext, is),
                                *rdm1, *rdm2, *rdm3, *fockact_, use_ci, dshift_act, ldd, e1p, e2p, e3p);
        }
      }
      // 6) airs
      {
        const int ext = Excitations::airs;
        const size_t interm_size = phi_all[ext][is].size();
        if (interm_size > 0) {
          Matrix smallz(interm_size, interm_size, true);
          unique_ptr<Matrix> largeq(use_ci ? new Matrix(interm_size, interm_size, true) : nullptr);
          const size_t dataindex = ext + static_cast<size_t>(is) * Excitations::total;
          fast_dshift_simple2_alg(*t_all[ext][is], *l_all[ext][is], dp_all[ext][is], dview.get(), is, ext,
                                  t_orthogonal_->interm(dataindex), t_orthogonal_->closed(), t_orthogonal_->virt(),
                                  +1.0, -1.0, ncore, shift2, phi_all[ext][is].data(), use_ci,
                                  dshift_out, smallz, largeq.get(), nimag[is]);
          finalize_zw_inplace(smallz, largeq.get(), phi_all[ext][is].data());
          contract_airs_stage23(nact, smallz, largeq.get(), t_orthogonal_->shalf(ext, is),
                                *rdm1, *rdm2, *rdm3, *fockact_, use_ci, disable_airs_proj,
                                dshift_act, ldd, e1p, e2p, e3p);
        }
      }
      // 7) arst (fused low-rank Stage 1+2+3)
      {
        const int ext = Excitations::arst;
        const size_t dataindex = ext + static_cast<size_t>(is) * Excitations::total;
        const MatView Vmat = t_orthogonal_->shalf(ext, is);
        eval_simple1_projected_zw(
            *t_all[ext][is], *l_all[ext][is], dp_all[ext][is], dview.get(), is, ext,
            t_orthogonal_->interm(dataindex), t_orthogonal_->virt(),
            -1.0, ncore, shift2, Vmat, phi_all[ext][is].data(), use_ci,
            dshift_out, nimag[is], ws,
            [&](const double* mz_ptr) {
              scatter_arst_rmat(mz_ptr, nact, rmat_buf.data(), nth);
              contract_arst_stage3(
                  nact, rmat_buf.data(),
                  rdm1.get(), rdm2.get(), rdm3.get(), rdm4.get(),
                  *fockact_, need_rdm4, use_ci, dshift_act, ldd, e2p, e3p, e4p, nth);
            },
            [&](const double* mw_ptr) {
              scatter_arst_ci(mw_ptr, nact, e3p, e2p, nth);
            });
      }
      // 8) rist (fused low-rank Stage 1+2+3)
      {
        const int ext = Excitations::rist;
        const size_t dataindex = ext + static_cast<size_t>(is) * Excitations::total;
        const MatView Vmat = t_orthogonal_->shalf(ext, is);
        eval_simple1_projected_zw(
            *t_all[ext][is], *l_all[ext][is], dp_all[ext][is], dview.get(), is, ext,
            t_orthogonal_->interm(dataindex), t_orthogonal_->closed(),
            +1.0, ncore, shift2, Vmat, phi_all[ext][is].data(), use_ci,
            dshift_out, nimag[is], ws,
            [&](const double* mz_ptr) {
              scatter_rist_rmat(mz_ptr, nact, rmat_buf.data(), nth);
              contract_rist_stage3(
                  nact, rmat_buf.data(),
                  rdm1.get(), rdm2.get(), rdm3.get(), rdm4.get(),
                  *fockact_, need_rdm4, use_ci, dshift_act, ldd, e1p, e2p, e3p, e4p, nth);
            },
            [&](const double* mw_ptr) {
              scatter_rist_ci(mw_ptr, nact, e3p, e2p, e1p, nth);
            });
      }
    };

    if (outer_uni > 1) {
      vector<Matrix> loc_dshift;
      loc_dshift.reserve(static_cast<size_t>(nstates));
      for (int s = 0; s < nstates; ++s)
        loc_dshift.emplace_back(nmo, nmo, true);
      ::bagel::thread_budget::ScopedNestedBudget nested(outer_uni, inner_uni);
      ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
      #pragma omp parallel num_threads(outer_uni) proc_bind(spread)
#endif
      {
        ::bagel::thread_budget::ScopedWorkerBudget wb(inner_uni);
        Simple1StateScratch ws;
        vector<double> rmat_buf;
        exc.run([&]() { rmat_buf.resize(nact6); });
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (int is = 0; is < nstates; ++is) {
          if (exc.has_exception()) continue;
          exc.run([&]() { run_all_sectors_state(is, loc_dshift[static_cast<size_t>(is)], ws, rmat_buf); });
        }
      }
      exc.rethrow_if_any();
      for (int s = 0; s < nstates; ++s)
        *dshift += loc_dshift[static_cast<size_t>(s)];
    } else {
      Simple1StateScratch ws;
      vector<double> rmat_buf(nact6);
      for (int is = 0; is < nstates; ++is)
        run_all_sectors_state(is, *dshift, ws, rmat_buf);
    }

    if (direct4_weights && nact > 0) {
      for (int is = 0; is < nstates; ++is)
        direct4_weights->at(static_cast<size_t>(is))->ax_plus_y(0.5, *e4->at(is, is));
    }
    stringstream ss_ds;
    ss_ds << "dshift unified (8 sectors, " << outer_uni << "x" << inner_uni << ")";
    timer.tick_print(ss_ds.str());
    return tie(dshift, e1, e2, e3, e4, nimag);
  }

  for (int iext = Excitations::arbs; iext != Excitations::total; ++iext) {
    const bool fused_simple1 = use_fast_dshift && info_->sssr() && !legacy && mpi__->size() == 1 &&
        !opt_cfg.dshift_disable_trace && (iext == Excitations::arst || iext == Excitations::rist);

    auto smallzall = make_shared<Vec<Matrix>>();
    auto largexall = make_shared<Vec<Matrix>>();
    auto largeyall = make_shared<Vec<Matrix>>();
    auto largeqall = make_shared<Vec<Matrix>>();

    if (iext != Excitations::aibj && !fused_simple1) {
      for (int istate = 0; istate != nstates; ++istate) {
        if (!info_->sssr() && istate != 0) continue;        // if ms-mr, only one needed
        const size_t interm_size = t_orthogonal_->shalf(iext, istate).ndim();
        const bool local_mat = (mpi__->world_size() == 1);
        smallzall->emplace(istate, make_shared<Matrix>(interm_size, interm_size, local_mat));
        if (use_fast_dshift) {
          if (use_ci)
            largeqall->emplace(istate, make_shared<Matrix>(interm_size, interm_size, local_mat));
        } else {
          largexall->emplace(istate, make_shared<Matrix>(interm_size, interm_size, local_mat));
          largeyall->emplace(istate, make_shared<Matrix>(interm_size, interm_size, local_mat));
          largeqall->emplace(istate, make_shared<Matrix>(interm_size, interm_size, local_mat));
        }
      }
    }

    auto finalize_sector_zw = [&](const int ext) {
      if (use_fast_dshift) {
        for (int istate = 0; istate != nstates; ++istate) {
          if (!info_->sssr() && istate != 0) continue;
          shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(istate) : smallzall->at(0);
          Matrix* largeq = use_ci ? (info_->sssr() ? largeqall->at(istate).get() : largeqall->at(0).get()) : nullptr;
          const vector<double> phi_vec = make_phi_vec(ext, istate);
          finalize_zw_inplace(*smallz, largeq, phi_vec.data());
        }
        return;
      }
      for (int istate = 0; istate != nstates; ++istate) {
        if (!info_->sssr() && istate != 0) continue;
        smallzall->at(istate)->allreduce();
        largeyall->at(istate)->allreduce();
        largeqall->at(istate)->allreduce();

        shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(istate) : smallzall->at(0);
        shared_ptr<Matrix> largex = info_->sssr() ? largexall->at(istate) : largexall->at(0);
        shared_ptr<Matrix> largey = info_->sssr() ? largeyall->at(istate) : largeyall->at(0);

        const size_t interm_size = t_orthogonal_->shalf(ext, istate).ndim();

        for (size_t j0o = 0; j0o != interm_size; ++j0o) {
          for (size_t j1o = 0; j1o != interm_size; ++j1o) {
            if (j1o == j0o) continue;
            const double fdiff = t_orthogonal_->phi(ext, istate, j1o) - t_orthogonal_->phi(ext, istate, j0o);
            smallz->element(j1o, j0o) = fabs(fdiff) > 1.0e-12 ? -0.5 * (largey->element(j1o, j0o) - largey->element(j0o, j1o)) / fdiff : 0.0;
          }
        }
        for (size_t j0o = 0; j0o != interm_size; ++j0o) {
          for (size_t j1o = 0; j1o != interm_size; ++j1o) {
            largex->element(j1o, j0o) = 0.25 * (largey->element(j1o, j0o) + 2.0 * smallz->element(j1o, j0o) * t_orthogonal_->phi(ext, istate, j1o))
                                      + 0.25 * (largey->element(j0o, j1o) + 2.0 * smallz->element(j0o, j1o) * t_orthogonal_->phi(ext, istate, j0o));
          }
        }
      }
    };

    switch (iext) {
      case Excitations::arbs:
        if (use_fast_dshift && state_par_dshift) {
          vector<const Tensor_<double>*> t_v(nstates), l_v(nstates), dp_v(nstates, nullptr);
          vector<Matrix*> sz_v(nstates), lq_v(nstates, nullptr);
          vector<vector<double>> phi_v(nstates);
          size_t max_nint = 0;
          for (int st = 0; st < nstates; ++st) {
            t_v[st] = t_orthogonal_->data(st)->at(iext).get();
            l_v[st] = l_orthogonal_->data(st)->at(iext).get();
            if (!use_dview) dp_v[st] = t_orthogonal_->denom(st)->at(iext).get();
            sz_v[st] = smallzall->at(st).get();
            if (use_ci) lq_v[st] = largeqall->at(st).get();
            phi_v[st] = make_phi_vec(iext, st);
            max_nint = std::max(max_nint, phi_v[st].size());
          }
          run_stage1_par(4ull * max_nint * max_nint * sizeof(double), [&](int st, Matrix& dshift_out) {
            const size_t dataindex = iext + static_cast<size_t>(st) * Excitations::total;
            fast_dshift_simple2_alg(*t_v[st], *l_v[st], dp_v[st], dview.get(), st, iext,
                                    t_orthogonal_->interm(dataindex), t_orthogonal_->virt(), t_orthogonal_->virt(),
                                    -1.0, -1.0, ncore, shift2, phi_v[st].data(), use_ci,
                                    dshift_out, *sz_v[st], lq_v[st], nimag[st]);
          });
        } else {
        for (int istate = 0; istate != nstates; ++istate) { // state of T
          const shared_ptr<Tensor_<double>> l = l_orthogonal_->data(istate)->at(iext);
          const shared_ptr<Tensor_<double>> t = t_orthogonal_->data(istate)->at(iext);

          const size_t dataindex = info_->sssr() ? iext + istate * Excitations::total : iext;
          shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(istate) : smallzall->at(0);
          Matrix* largeq_ptr = (use_fast_dshift && !use_ci) ? nullptr : (info_->sssr() ? largeqall->at(istate).get() : largeqall->at(0).get());

          // smith_accel: amplitude-pair terms as dgemm over all intermediate tiles (pair block below kept for legacy mode)
          if (use_fast_dshift) {
            const Tensor_<double>* dp_raw = use_dview ? nullptr : t_orthogonal_->denom(istate)->at(iext).get();
            const vector<double> phi_vec = make_phi_vec(iext, info_->sssr() ? istate : 0);
            fast_dshift_simple2_alg(*t, *l, dp_raw, dview.get(), istate, iext,
                                    t_orthogonal_->interm(dataindex), t_orthogonal_->virt(), t_orthogonal_->virt(),
                                    -1.0, -1.0, ncore, shift2, phi_vec.data(), use_ci,
                                    *dshift, *smallz, largeq_ptr, nimag[istate]);
            continue;
          }
          shared_ptr<Matrix> largey = info_->sssr() ? largeyall->at(istate) : largeyall->at(0);
          shared_ptr<Matrix> largeq = info_->sssr() ? largeqall->at(istate) : largeqall->at(0);
          const shared_ptr<Tensor_<double>> d = t_orthogonal_->denom(istate)->at(iext);
          if (!legacy && mpi__->rank() == 0)
            dshift_contract::amplitude_pair_terms(*t, *l, *d, t_orthogonal_->interm(dataindex), shift2, *largey, *largeq, false, {t_orthogonal_->virt(), t_orthogonal_->virt()});
          for (auto& i3 : t_orthogonal_->virt())
            for (auto& i1 : t_orthogonal_->virt())
              for (auto& i0o : t_orthogonal_->interm(dataindex)) {
                if (!t->is_local(i0o, i1, i3)) continue;
                const unique_ptr<double[]> amplitude = t->get_block(i0o, i1, i3);
                const unique_ptr<double[]> lambda    = l->get_block(i0o, i1, i3);
                const unique_ptr<double[]> denom     = d->get_block(i0o, i1, i3);
                for (size_t j3 = i3.offset(), jall = 0; j3 != i3.offset()+i3.size(); ++j3) {
                  const size_t j3i = j3 - ncore;
                  for (size_t j1 = i1.offset(); j1 != i1.offset()+i1.size(); ++j1) {
                    const size_t j1i = j1 - ncore;
                    for (size_t j0o = i0o.offset(); j0o != i0o.offset()+i0o.size(); ++j0o, ++jall) {
                      const double Lambda = shift2 * lambda[jall] * amplitude[jall];
                      dshift->element(j1i, j1i) -= Lambda;
                      dshift->element(j3i, j3i) -= Lambda;
                      smallz->element(j0o, j0o) -= Lambda;
                      nimag[istate] -= Lambda;
                    }
                  }
                }
                if (legacy) {
                for (auto& i1o : t_orthogonal_->interm(dataindex)) {
                  const unique_ptr<double[]> amplitudek = t->get_block(i1o, i1, i3);
                  const unique_ptr<double[]> lambdak    = l->get_block(i1o, i1, i3);
                  const unique_ptr<double[]> denomk     = d->get_block(i1o, i1, i3);
                  for (size_t j3 = i3.offset(), jall = 0; j3 != i3.offset()+i3.size(); ++j3) {
                    for (size_t j1 = i1.offset(); j1 != i1.offset()+i1.size(); ++j1) {
                      for (size_t j0o = i0o.offset(); j0o != i0o.offset()+i0o.size(); ++j0o, ++jall) {
                        for (size_t j1o = i1o.offset(); j1o != i1o.offset()+i1o.size(); ++j1o) {
                          const size_t kall = j1o - i1o.offset() + i1o.size() * (j1 - i1.offset() + i1.size() * (j3 - i3.offset()));
                          const double lt = lambda[jall] * amplitudek[kall] * shift2 * denom[jall];
                          const double tl = amplitude[jall] * lambdak[kall] * shift2 * denomk[kall];
                          largey->element(j0o, j1o) += lambda[jall] * amplitudek[kall] * shift2 * (denom[jall] - denomk[kall]);
                          largeq->element(j0o, j1o) += (lt + tl);
                        }
                      }
                    }
                  }
                }
                }
              }
        }
        }
        finalize_sector_zw(iext);

        for (size_t is = 0; is != nstates; ++is) {
          shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(is) : smallzall->at(0);
          shared_ptr<Matrix> largeq = (!use_fast_dshift || use_ci) ? (info_->sssr() ? largeqall->at(is) : largeqall->at(0)) : nullptr;
          shared_ptr<Matrix> largex = !use_fast_dshift ? (info_->sssr() ? largexall->at(is) : largexall->at(0)) : nullptr;
          const size_t interm_size = t_orthogonal_->shalf(iext, is).ndim();
          for (size_t js = 0; js != nstates; ++js) {
            if (info_->sssr() && is != js) continue;
            shared_ptr<RDM<1>> rdm1;
            shared_ptr<RDM<2>> rdm2;
            shared_ptr<RDM<3>> rdm3;
            shared_ptr<RDM<4>> rdm4;
            tie(rdm1, rdm2, rdm3, rdm4) = feed_rdm_cached(js, is, false);
            {
              MatView VmatI = t_orthogonal_->shalf(iext, is);
              MatView VmatJ = t_orthogonal_->shalf(iext, js);
              auto Qmat = make_shared<Matrix>((*smallz) % VmatI);
              shared_ptr<Matrix> Pmat = use_ci
                  ? make_shared<Matrix>((use_fast_dshift ? (*largeq) : (-2.0 * (*largex) + (*largeq))) % VmatI)
                  : nullptr;
              auto Rmat = make_shared<RDM<2>>(nact);
              // (2) form R_{tv,uw} = Q^U_{tv} V^{U}_{uw}
              if (legacy) {
              for (size_t j0 = 0; j0 != nact; ++j0) {
                for (size_t j1 = 0; j1 != nact; ++j1) {
                  const int jall = j1 + nact * j0;
                  if (jall % mpi__->size() != mpi__->rank()) continue;
                  for (size_t j2 = 0; j2 != nact; ++j2) {
                    for (size_t j3 = 0; j3 != nact; ++j3) {
                      for (size_t j0o = 0; j0o != interm_size; ++j0o) {
                        const double VrsO = VmatJ.element(j0o, j2 + j3 * nact);
                        Rmat->element(j0, j1, j2, j3) += Qmat->element(j0o, j0 + j1 * nact) * VrsO;
                        e2->at(js, is)->element(j0, j2, j1, j3) += Pmat->element(j0o, j0 + j1 * nact) * VrsO;
                      }
                    }
                  }
                }
              }
              } else if (mpi__->rank() == 0) {
                // smith_accel: 2 delta-eliminated contractions replacing the loop nest above
                // Rmat(j0,j1,j2,j3) += 1 Qmat(j0o,j0,j1) * VmatJ(j0o,j2,j3)
                dshift_contract::contract(1.0, dshift_contract::matrix(Qmat->data(), Qmat->ndim(), {4}, {interm_size}, {0, 1}, {nact, nact}), dshift_contract::matrix(VmatJ.data(), VmatJ.ndim(), {4}, {interm_size}, {2, 3}, {nact, nact}), dshift_contract::dense(Rmat->data(), {0, 1, 2, 3}, nact));
                if (use_ci) {
                  // e2[js,is](j0,j2,j1,j3) += 1 Pmat(j0o,j0,j1) * VmatJ(j0o,j2,j3)
                  dshift_contract::contract(1.0, dshift_contract::matrix(Pmat->data(), Pmat->ndim(), {4}, {interm_size}, {0, 1}, {nact, nact}), dshift_contract::matrix(VmatJ.data(), VmatJ.ndim(), {4}, {interm_size}, {2, 3}, {nact, nact}), dshift_contract::dense(e2->at(js, is)->data(), {0, 2, 1, 3}, nact));
                }
              }
              Rmat->allreduce();
              // (3) form d^{(2)}_{rs} and e3
              if (legacy) {
              for (size_t j0 = 0; j0 != nact; ++j0)
                for (size_t j1 = 0; j1 != nact; ++j1) {
                  const int jall = j1 + nact * j0;
                  if (jall % mpi__->size() != mpi__->rank()) continue;
                  for (size_t j2 = 0; j2 != nact; ++j2)
                    for (size_t j3 = 0; j3 != nact; ++j3)
                      for (size_t j4 = 0; j4 != nact; ++j4) {
                        const size_t j4i = j4 + nclo;
                        for (size_t j5 = 0; j5 != nact; ++j5) {
                          const size_t j5i = j5 + nclo;
                          dshift->element(j4i, j5i) += Rmat->element(j0, j1, j2, j3) * rdm3->element(j0, j2, j1, j3, j4, j5);
                          e3->at(js, is)->element(j0, j2, j1, j3, j4, j5) += 2.0 * Rmat->element(j0, j1, j2, j3) * fockact_->element(j4, j5);
                        }
                      }
                }
              } else if (mpi__->rank() == 0) {
                // smith_accel: 2 delta-eliminated contractions replacing the loop nest above
                // dshift(j4,j5) += 1 Rmat(j0,j1,j2,j3) * rdm3(j0,j2,j1,j3,j4,j5)
                dshift_contract::contract(1.0, dshift_contract::dense(Rmat->data(), {0, 1, 2, 3}, nact), dshift_contract::dense(rdm3->data(), {0, 2, 1, 3, 4, 5}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {4}, {nact}, {5}, {nact}));
                if (use_ci) {
                  // e3[js,is](j0,j2,j1,j3,j4,j5) += 2 Rmat(j0,j1,j2,j3) * fockact_(j4,j5)
                  dshift_contract::contract(2.0, dshift_contract::dense(Rmat->data(), {0, 1, 2, 3}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {4}, {nact}, {5}, {nact}), dshift_contract::dense(e3->at(js, is)->data(), {0, 2, 1, 3, 4, 5}, nact));
                }
              }
            }
          }
        }
        timer.tick_print("dshift arbs");
        break;
      case Excitations::arbi:
        if (use_fast_dshift && state_par_dshift) {
          vector<const Tensor_<double>*> t_v(nstates), l_v(nstates), dp_v(nstates, nullptr);
          vector<Matrix*> sz_v(nstates), lq_v(nstates, nullptr);
          vector<vector<double>> phi_v(nstates);
          size_t max_nint = 0;
          for (int st = 0; st < nstates; ++st) {
            t_v[st] = t_orthogonal_->data(st)->at(iext).get();
            l_v[st] = l_orthogonal_->data(st)->at(iext).get();
            if (!use_dview) dp_v[st] = t_orthogonal_->denom(st)->at(iext).get();
            sz_v[st] = smallzall->at(st).get();
            if (use_ci) lq_v[st] = largeqall->at(st).get();
            phi_v[st] = make_phi_vec(iext, st);
            max_nint = std::max(max_nint, phi_v[st].size());
          }
          run_stage1_par(4ull * max_nint * max_nint * sizeof(double), [&](int st, Matrix& dshift_out) {
            const size_t dataindex = iext + static_cast<size_t>(st) * Excitations::total;
            fast_dshift_covar3_alg(*t_v[st], *l_v[st], dp_v[st], dview.get(), st, iext,
                                   t_orthogonal_->interm(dataindex),
                                   t_orthogonal_->virt(), t_orthogonal_->closed(), t_orthogonal_->virt(),
                                   -1.0, +1.0, -1.0,
                                   ncore, shift2, phi_v[st].data(), use_ci,
                                   dshift_out, *sz_v[st], lq_v[st], nimag[st]);
          });
        } else {
        for (int istate = 0; istate != nstates; ++istate) { // state of T
          const shared_ptr<Tensor_<double>> l = l_orthogonal_->data(istate)->at(iext);
          const shared_ptr<Tensor_<double>> t = t_orthogonal_->data(istate)->at(iext);

          const size_t dataindex = info_->sssr() ? iext + istate * Excitations::total : iext;
          shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(istate) : smallzall->at(0);
          Matrix* largeq_ptr = (use_fast_dshift && !use_ci) ? nullptr : (info_->sssr() ? largeqall->at(istate).get() : largeqall->at(0).get());

          // smith_accel: amplitude-pair terms as dgemm over all intermediate tiles (pair block below kept for legacy mode)
          if (use_fast_dshift) {
            const Tensor_<double>* dp_raw = use_dview ? nullptr : t_orthogonal_->denom(istate)->at(iext).get();
            const vector<double> phi_vec = make_phi_vec(iext, info_->sssr() ? istate : 0);
            fast_dshift_covar3_alg(*t, *l, dp_raw, dview.get(), istate, iext,
                                   t_orthogonal_->interm(dataindex),
                                   t_orthogonal_->virt(), t_orthogonal_->closed(), t_orthogonal_->virt(),
                                   -1.0, +1.0, -1.0,
                                   ncore, shift2, phi_vec.data(), use_ci,
                                   *dshift, *smallz, largeq_ptr, nimag[istate]);
            continue;
          }
          shared_ptr<Matrix> largey = info_->sssr() ? largeyall->at(istate) : largeyall->at(0);
          shared_ptr<Matrix> largeq = info_->sssr() ? largeqall->at(istate) : largeqall->at(0);
          const shared_ptr<Tensor_<double>> d = t_orthogonal_->denom(istate)->at(iext);
          if (!legacy && mpi__->rank() == 0)
            dshift_contract::amplitude_pair_terms(*t, *l, *d, t_orthogonal_->interm(dataindex), shift2, *largey, *largeq, true, {t_orthogonal_->virt(), t_orthogonal_->closed(), t_orthogonal_->virt()});
          for (auto& i3 : t_orthogonal_->virt())
            for (auto& i2 : t_orthogonal_->closed())
              for (auto& i1 : t_orthogonal_->virt())
                for (auto& i0o : t_orthogonal_->interm(dataindex)) {
                  if (!t->is_local(i0o, i1, i2, i3)) continue;
                  const unique_ptr<double[]> amplitude = t->get_block(i0o, i1, i2, i3);
                  const unique_ptr<double[]> lambda    = l->get_block(i0o, i1, i2, i3);
                  const unique_ptr<double[]> denom     = d->get_block(i0o, i1, i2, i3);
                  unique_ptr<double[]> tcovar          = t->get_block(i0o, i1, i2, i3);
                  unique_ptr<double[]> lcovar          = l->get_block(i0o, i1, i2, i3);
                  {
                    const unique_ptr<double[]> amplitude2 = t->get_block(i0o, i3, i2, i1);
                    const unique_ptr<double[]> lambda2    = l->get_block(i0o, i3, i2, i1);
                    sort_indices<0,3,2,1,2,1,-1,1>(amplitude2, tcovar, i0o.size(), i3.size(), i2.size(), i1.size());
                    sort_indices<0,3,2,1,2,1,-1,1>(lambda2, lcovar, i0o.size(), i3.size(), i2.size(), i1.size());
                  }
                  for (size_t j3 = i3.offset(), jall = 0; j3 != i3.offset()+i3.size(); ++j3) {
                    const size_t j3i = j3 - ncore;
                    for (size_t j2 = i2.offset(); j2 != i2.offset()+i2.size(); ++j2) {
                      const size_t j2i = j2 - ncore;
                      for (size_t j1 = i1.offset(); j1 != i1.offset()+i1.size(); ++j1) {
                        const size_t j1i = j1 - ncore;
                        for (size_t j0o = i0o.offset(); j0o != i0o.offset()+i0o.size(); ++j0o, ++jall) {
                          const double Lambda = shift2 * lcovar[jall] * amplitude[jall];
                          dshift->element(j1i, j1i) -= Lambda;
                          dshift->element(j2i, j2i) += Lambda;
                          dshift->element(j3i, j3i) -= Lambda;
                          smallz->element(j0o, j0o) -= Lambda;
                          nimag[istate] -= Lambda;
                        }
                      }
                    }
                  }
                  if (legacy) {
                  for (auto& i1o : t_orthogonal_->interm(dataindex)) {
                    const unique_ptr<double[]> amplitudek = t->get_block(i1o, i1, i2, i3);
                    const unique_ptr<double[]> lambdak    = l->get_block(i1o, i1, i2, i3);
                    const unique_ptr<double[]> denomk     = d->get_block(i1o, i1, i2, i3);
                    for (size_t j3 = i3.offset(), jall = 0; j3 != i3.offset()+i3.size(); ++j3) {
                      for (size_t j2 = i2.offset(); j2 != i2.offset()+i2.size(); ++j2) {
                        for (size_t j1 = i1.offset(); j1 != i1.offset()+i1.size(); ++j1) {
                          for (size_t j0o = i0o.offset(); j0o != i0o.offset()+i0o.size(); ++j0o, ++jall) {
                            for (size_t j1o = i1o.offset(); j1o != i1o.offset()+i1o.size(); ++j1o) {
                              const size_t kall = j1o - i1o.offset() + i1o.size() * (j1 - i1.offset() + i1.size() * (j2 - i2.offset() + i2.size() * (j3 - i3.offset())));
                              const double lt = lcovar[jall] * amplitudek[kall] * shift2 * denom[jall];
                              const double tl = tcovar[jall] * lambdak[kall] * shift2 * denomk[kall];
                              largey->element(j0o, j1o) += lcovar[jall] * amplitudek[kall] * shift2 * (denom[jall] - denomk[kall]);
                              largeq->element(j0o, j1o) += (lt + tl);
                            }
                          }
                        }
                      }
                    }
                  }
                  }
                }
        }
        }
        finalize_sector_zw(iext);
        for (size_t is = 0; is != nstates; ++is) {
          shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(is) : smallzall->at(0);
          shared_ptr<Matrix> largeq = (!use_fast_dshift || use_ci) ? (info_->sssr() ? largeqall->at(is) : largeqall->at(0)) : nullptr;
          shared_ptr<Matrix> largex = !use_fast_dshift ? (info_->sssr() ? largexall->at(is) : largexall->at(0)) : nullptr;
          const size_t interm_size = t_orthogonal_->shalf(iext, is).ndim();
          for (size_t js = 0; js != nstates; ++js) {
            if (info_->sssr() && is != js) continue;
            shared_ptr<RDM<1>> rdm1;
            shared_ptr<RDM<2>> rdm2;
            shared_ptr<RDM<3>> rdm3;
            shared_ptr<RDM<4>> rdm4;
            tie(rdm1, rdm2, rdm3, rdm4) = feed_rdm_cached(js, is, false);
            {
              MatView VmatI = t_orthogonal_->shalf(iext, is);
              MatView VmatJ = t_orthogonal_->shalf(iext, js);
              auto Qmat = make_shared<Matrix>((*smallz) % VmatI);
              shared_ptr<Matrix> Pmat = use_ci
                  ? make_shared<Matrix>((use_fast_dshift ? (*largeq) : (-2.0 * (*largex) + (*largeq))) % VmatI)
                  : nullptr;
              auto Rmat = make_shared<RDM<1>>(nact);
              // (2) form R_{tv,uw} = Q^U_{tv} V^{U}_{uw}
              if (legacy) {
              for (size_t j0 = 0; j0 != nact; ++j0) {
                for (size_t j1 = 0; j1 != nact; ++j1) {
                  const int jall = j1 + nact * j0;
                  if (jall % mpi__->size() != mpi__->rank()) continue;
                  for (size_t j0o = 0; j0o != interm_size; ++j0o) {
                    const double VrO = VmatJ.element(j0o, j1);
                    Rmat->element(j0, j1) += Qmat->element(j0o, j0) * VrO;
                    e1->at(js, is)->element(j0, j1) += Pmat->element(j0o, j0) * VrO;
                  }
                }
              }
              } else if (mpi__->rank() == 0) {
                // smith_accel: 2 delta-eliminated contractions replacing the loop nest above
                // Rmat(j0,j1) += 1 Qmat(j0o,j0) * VmatJ(j0o,j1)
                dshift_contract::contract(1.0, dshift_contract::matrix(Qmat->data(), Qmat->ndim(), {2}, {interm_size}, {0}, {nact}), dshift_contract::matrix(VmatJ.data(), VmatJ.ndim(), {2}, {interm_size}, {1}, {nact}), dshift_contract::dense(Rmat->data(), {0, 1}, nact));
                if (use_ci) {
                  // e1[js,is](j0,j1) += 1 Pmat(j0o,j0) * VmatJ(j0o,j1)
                  dshift_contract::contract(1.0, dshift_contract::matrix(Pmat->data(), Pmat->ndim(), {2}, {interm_size}, {0}, {nact}), dshift_contract::matrix(VmatJ.data(), VmatJ.ndim(), {2}, {interm_size}, {1}, {nact}), dshift_contract::dense(e1->at(js, is)->data(), {0, 1}, nact));
                }
              }
              Rmat->allreduce();
              // (3) form d^{(2)}_{rs} and e3
              if (legacy) {
              for (size_t j0 = 0; j0 != nact; ++j0)
                for (size_t j1 = 0; j1 != nact; ++j1) {
                  const int jall = j1 + nact * j0;
                  if (jall % mpi__->size() != mpi__->rank()) continue;
                  for (size_t j2 = 0; j2 != nact; ++j2) {
                    const size_t j2i = j2 + nclo;
                    for (size_t j3 = 0; j3 != nact; ++j3) {
                      const size_t j3i = j3 + nclo;
                      dshift->element(j2i, j3i) += Rmat->element(j0, j1) * rdm2->element(j0, j1, j2, j3);
                      e2->at(js, is)->element(j0, j1, j2, j3) += 2.0 * Rmat->element(j0, j1) * fockact_->element(j2, j3);
                    }
                  }
                }
              } else if (mpi__->rank() == 0) {
                // smith_accel: 2 delta-eliminated contractions replacing the loop nest above
                // dshift(j2,j3) += 1 Rmat(j0,j1) * rdm2(j0,j1,j2,j3)
                dshift_contract::contract(1.0, dshift_contract::dense(Rmat->data(), {0, 1}, nact), dshift_contract::dense(rdm2->data(), {0, 1, 2, 3}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {2}, {nact}, {3}, {nact}));
                if (use_ci) {
                  // e2[js,is](j0,j1,j2,j3) += 2 Rmat(j0,j1) * fockact_(j2,j3)
                  dshift_contract::contract(2.0, dshift_contract::dense(Rmat->data(), {0, 1}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {2}, {nact}, {3}, {nact}), dshift_contract::dense(e2->at(js, is)->data(), {0, 1, 2, 3}, nact));
                }
              }
            }
          }
        }
        timer.tick_print("dshift arbi");
        break;
      case Excitations::airj:
        if (use_fast_dshift && state_par_dshift) {
          vector<const Tensor_<double>*> t_v(nstates), l_v(nstates), dp_v(nstates, nullptr);
          vector<Matrix*> sz_v(nstates), lq_v(nstates, nullptr);
          vector<vector<double>> phi_v(nstates);
          size_t max_nint = 0;
          for (int st = 0; st < nstates; ++st) {
            t_v[st] = t_orthogonal_->data(st)->at(iext).get();
            l_v[st] = l_orthogonal_->data(st)->at(iext).get();
            if (!use_dview) dp_v[st] = t_orthogonal_->denom(st)->at(iext).get();
            sz_v[st] = smallzall->at(st).get();
            if (use_ci) lq_v[st] = largeqall->at(st).get();
            phi_v[st] = make_phi_vec(iext, st);
            max_nint = std::max(max_nint, phi_v[st].size());
          }
          run_stage1_par(4ull * max_nint * max_nint * sizeof(double), [&](int st, Matrix& dshift_out) {
            const size_t dataindex = iext + static_cast<size_t>(st) * Excitations::total;
            fast_dshift_covar3_alg(*t_v[st], *l_v[st], dp_v[st], dview.get(), st, iext,
                                   t_orthogonal_->interm(dataindex),
                                   t_orthogonal_->closed(), t_orthogonal_->virt(), t_orthogonal_->closed(),
                                   +1.0, -1.0, +1.0,
                                   ncore, shift2, phi_v[st].data(), use_ci,
                                   dshift_out, *sz_v[st], lq_v[st], nimag[st]);
          });
        } else {
        for (int istate = 0; istate != nstates; ++istate) { // state of T
          const shared_ptr<Tensor_<double>> l = l_orthogonal_->data(istate)->at(iext);
          const shared_ptr<Tensor_<double>> t = t_orthogonal_->data(istate)->at(iext);

          const size_t dataindex = info_->sssr() ? iext + istate * Excitations::total : iext;
          shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(istate) : smallzall->at(0);
          Matrix* largeq_ptr = (use_fast_dshift && !use_ci) ? nullptr : (info_->sssr() ? largeqall->at(istate).get() : largeqall->at(0).get());

          // smith_accel: amplitude-pair terms as dgemm over all intermediate tiles (pair block below kept for legacy mode)
          if (use_fast_dshift) {
            const Tensor_<double>* dp_raw = use_dview ? nullptr : t_orthogonal_->denom(istate)->at(iext).get();
            const vector<double> phi_vec = make_phi_vec(iext, info_->sssr() ? istate : 0);
            fast_dshift_covar3_alg(*t, *l, dp_raw, dview.get(), istate, iext,
                                   t_orthogonal_->interm(dataindex),
                                   t_orthogonal_->closed(), t_orthogonal_->virt(), t_orthogonal_->closed(),
                                   +1.0, -1.0, +1.0,
                                   ncore, shift2, phi_vec.data(), use_ci,
                                   *dshift, *smallz, largeq_ptr, nimag[istate]);
            continue;
          }
          shared_ptr<Matrix> largey = info_->sssr() ? largeyall->at(istate) : largeyall->at(0);
          shared_ptr<Matrix> largeq = info_->sssr() ? largeqall->at(istate) : largeqall->at(0);
          const shared_ptr<Tensor_<double>> d = t_orthogonal_->denom(istate)->at(iext);
          if (!legacy && mpi__->rank() == 0)
            dshift_contract::amplitude_pair_terms(*t, *l, *d, t_orthogonal_->interm(dataindex), shift2, *largey, *largeq, true, {t_orthogonal_->closed(), t_orthogonal_->virt(), t_orthogonal_->closed()});
          for (auto& i2 : t_orthogonal_->closed())
            for (auto& i1 : t_orthogonal_->virt())
              for (auto& i0 : t_orthogonal_->closed())
                for (auto& i0o : t_orthogonal_->interm(dataindex)) {
                  if (!t->is_local(i0o, i0, i1, i2)) continue;
                  const unique_ptr<double[]> amplitude = t->get_block(i0o, i0, i1, i2);
                  const unique_ptr<double[]> lambda    = l->get_block(i0o, i0, i1, i2);
                  const unique_ptr<double[]> denom     = d->get_block(i0o, i0, i1, i2);
                  unique_ptr<double[]> tcovar          = t->get_block(i0o, i0, i1, i2);
                  unique_ptr<double[]> lcovar          = l->get_block(i0o, i0, i1, i2);
                  {
                    const unique_ptr<double[]> amplitude2 = t->get_block(i0o, i2, i1, i0);
                    const unique_ptr<double[]> lambda2    = l->get_block(i0o, i2, i1, i0);
                    sort_indices<0,3,2,1,2,1,-1,1>(amplitude2, tcovar, i0o.size(), i2.size(), i1.size(), i0.size());
                    sort_indices<0,3,2,1,2,1,-1,1>(lambda2, lcovar, i0o.size(), i2.size(), i1.size(), i0.size());
                  }
                  for (size_t j2 = i2.offset(), jall = 0; j2 != i2.offset()+i2.size(); ++j2) {
                    const size_t j2i = j2 - ncore;
                    for (size_t j1 = i1.offset(); j1 != i1.offset()+i1.size(); ++j1) {
                      const size_t j1i = j1 - ncore;
                      for (size_t j0 = i0.offset(); j0 != i0.offset()+i0.size(); ++j0) {
                        const size_t j0i = j0 - ncore;
                        for (size_t j0o = i0o.offset(); j0o != i0o.offset()+i0o.size(); ++j0o, ++jall) {
                          const double Lambda = shift2 * lcovar[jall] * amplitude[jall];
                          dshift->element(j0i, j0i) += Lambda;
                          dshift->element(j1i, j1i) -= Lambda;
                          dshift->element(j2i, j2i) += Lambda;
                          smallz->element(j0o, j0o) -= Lambda;
                          nimag[istate] -= Lambda;
                        }
                      }
                    }
                  }
                  if (legacy) {
                  for (auto& i1o : t_orthogonal_->interm(dataindex)) {
                    const unique_ptr<double[]> amplitudek = t->get_block(i1o, i0, i1, i2);
                    const unique_ptr<double[]> lambdak    = l->get_block(i1o, i0, i1, i2);
                    const unique_ptr<double[]> denomk     = d->get_block(i1o, i0, i1, i2);
                    for (size_t j2 = i2.offset(), jall = 0; j2 != i2.offset()+i2.size(); ++j2) {
                      for (size_t j1 = i1.offset(); j1 != i1.offset()+i1.size(); ++j1) {
                        for (size_t j0 = i0.offset(); j0 != i0.offset()+i0.size(); ++j0) {
                          for (size_t j0o = i0o.offset(); j0o != i0o.offset()+i0o.size(); ++j0o, ++jall) {
                            for (size_t j1o = i1o.offset(); j1o != i1o.offset()+i1o.size(); ++j1o) {
                              const size_t kall = j1o - i1o.offset() + i1o.size() * (j0 - i0.offset() + i0.size() * (j1 - i1.offset() + i1.size() * (j2 - i2.offset())));
                              const double lt = lcovar[jall] * amplitudek[kall] * shift2 * denom[jall];
                              const double tl = tcovar[jall] * lambdak[kall] * shift2 * denomk[kall];
                              largey->element(j0o, j1o) += lcovar[jall] * amplitudek[kall] * shift2 * (denom[jall] - denomk[kall]);
                              largeq->element(j0o, j1o) += (lt + tl);
                            }
                          }
                        }
                      }
                    }
                  }
                  }
                }
        }
        }
        finalize_sector_zw(iext);
        for (size_t is = 0; is != nstates; ++is) {
          shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(is) : smallzall->at(0);
          shared_ptr<Matrix> largeq = (!use_fast_dshift || use_ci) ? (info_->sssr() ? largeqall->at(is) : largeqall->at(0)) : nullptr;
          shared_ptr<Matrix> largex = !use_fast_dshift ? (info_->sssr() ? largexall->at(is) : largexall->at(0)) : nullptr;
          const size_t interm_size = t_orthogonal_->shalf(iext, is).ndim();
          for (size_t js = 0; js != nstates; ++js) {
            if (info_->sssr() && is != js) continue;
            shared_ptr<RDM<1>> rdm1;
            shared_ptr<RDM<2>> rdm2;
            shared_ptr<RDM<3>> rdm3;
            shared_ptr<RDM<4>> rdm4;
            tie(rdm1, rdm2, rdm3, rdm4) = feed_rdm_cached(js, is, false);
            {
              MatView VmatI = t_orthogonal_->shalf(iext, is);
              MatView VmatJ = t_orthogonal_->shalf(iext, js);
              auto Qmat = make_shared<Matrix>((*smallz) % VmatI);
              shared_ptr<Matrix> Pmat = use_ci
                  ? make_shared<Matrix>((use_fast_dshift ? (*largeq) : (-2.0 * (*largex) + (*largeq))) % VmatI)
                  : nullptr;
              auto Rmat = make_shared<RDM<1>>(nact);
              // (2) form R_{tv,uw} = Q^U_{tv} V^{U}_{uw}
              if (legacy) {
              for (size_t j0 = 0; j0 != nact; ++j0) {
                for (size_t j1 = 0; j1 != nact; ++j1) {
                  const int jall = j1 + nact * j0;
                  if (jall % mpi__->size() != mpi__->rank()) continue;
                  for (size_t j0o = 0; j0o != interm_size; ++j0o) {
                    const double VrO = VmatJ.element(j0o, j1);
                    Rmat->element(j0, j1) += Qmat->element(j0o, j0) * VrO;
                    e1->at(js, is)->element(j0, j1) += -Pmat->element(j0o, j0) * VrO;
                  }
                }
              }
              } else if (mpi__->rank() == 0) {
                // smith_accel: 2 delta-eliminated contractions replacing the loop nest above
                // Rmat(j0,j1) += 1 Qmat(j0o,j0) * VmatJ(j0o,j1)
                dshift_contract::contract(1.0, dshift_contract::matrix(Qmat->data(), Qmat->ndim(), {2}, {interm_size}, {0}, {nact}), dshift_contract::matrix(VmatJ.data(), VmatJ.ndim(), {2}, {interm_size}, {1}, {nact}), dshift_contract::dense(Rmat->data(), {0, 1}, nact));
                if (use_ci) {
                  // e1[js,is](j0,j1) += -1 Pmat(j0o,j0) * VmatJ(j0o,j1)
                  dshift_contract::contract(-1.0, dshift_contract::matrix(Pmat->data(), Pmat->ndim(), {2}, {interm_size}, {0}, {nact}), dshift_contract::matrix(VmatJ.data(), VmatJ.ndim(), {2}, {interm_size}, {1}, {nact}), dshift_contract::dense(e1->at(js, is)->data(), {0, 1}, nact));
                }
              }
              Rmat->allreduce();
              // (3) form d^{(2)}_{rs} and e3
              if (legacy) {
              for (size_t j0 = 0; j0 != nact; ++j0)
                for (size_t j1 = 0; j1 != nact; ++j1) {
                  const int jall = j1 + nact * j0;
                  if (jall % mpi__->size() != mpi__->rank()) continue;
                  for (size_t j2 = 0; j2 != nact; ++j2) {
                    const size_t j2i = j2 + nclo;
                    for (size_t j3 = 0; j3 != nact; ++j3) {
                      const size_t j3i = j3 + nclo;
                      dshift->element(j2i, j3i) += -1.0 * Rmat->element(j0, j1) * rdm2->element(j0, j1, j2, j3);
                      if (j1 == j2 && j0 == j3 && is == js) dshift->element(j2i, j3i) +=  2.0 * Rmat->element(j0, j1);
                      if (j1 == j2)                         dshift->element(j2i, j3i) += -1.0 * Rmat->element(j0, j1) * rdm1->element(j0, j3);
                      if (j0 == j3)                         dshift->element(j2i, j3i) += -1.0 * Rmat->element(j0, j1) * rdm1->element(j1, j2);
                      if (j0 == j1 && is == js)             dshift->element(j2i, j3i) +=  2.0 * Rmat->element(j0, j1) * rdm1->element(j2, j3);
                      e2->at(js, is)->element(j0, j1, j2, j3) += -1.0 * Rmat->element(j0, j1) * fockact_->element(j2, j3) * 2.0;
                      if (j1 == j2)                         e1->at(js, is)->element(info_->sssr() ? j3 : j0, info_->sssr() ? j0 : j3) += -1.0 * Rmat->element(j0, j1) * fockact_->element(j2, j3) * 2.0;
                      if (j0 == j3)                         e1->at(js, is)->element(j1, j2) += -1.0 * Rmat->element(j0, j1) * fockact_->element(j2, j3) * 2.0;
                      if (j0 == j1 && is == js)             e1->at(js, is)->element(j2, j3) +=  2.0 * Rmat->element(j0, j1) * fockact_->element(j2, j3) * 2.0;
                    }
                  }
                }
              } else if (mpi__->rank() == 0) {
                // smith_accel: 9 delta-eliminated contractions replacing the loop nest above
                // dshift(j2,j3) += -1 Rmat(j0,j1) * rdm2(j0,j1,j2,j3)
                dshift_contract::contract(-1.0, dshift_contract::dense(Rmat->data(), {0, 1}, nact), dshift_contract::dense(rdm2->data(), {0, 1, 2, 3}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {2}, {nact}, {3}, {nact}));
                // dshift(j1,j3) += -1 Rmat(j0,j1) * rdm1(j0,j3)
                dshift_contract::contract(-1.0, dshift_contract::dense(Rmat->data(), {0, 1}, nact), dshift_contract::dense(rdm1->data(), {0, 2}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {1}, {nact}, {2}, {nact}));
                // dshift(j2,j0) += -1 Rmat(j0,j1) * rdm1(j1,j2)
                dshift_contract::contract(-1.0, dshift_contract::dense(Rmat->data(), {0, 1}, nact), dshift_contract::dense(rdm1->data(), {1, 2}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {2}, {nact}, {0}, {nact}));
                if (use_ci) {
                  // e2[js,is](j0,j1,j2,j3) += -2 Rmat(j0,j1) * fockact_(j2,j3)
                  dshift_contract::contract(-2.0, dshift_contract::dense(Rmat->data(), {0, 1}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {2}, {nact}, {3}, {nact}), dshift_contract::dense(e2->at(js, is)->data(), {0, 1, 2, 3}, nact));
                  // SS-SR requires the transpose of the RF term here. Preserve the MS branch.
                  if (info_->sssr())
                    dshift_contract::contract(-2.0, dshift_contract::dense(Rmat->data(), {0, 1}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {1}, {nact}, {2}, {nact}), dshift_contract::dense(e1->at(js, is)->data(), {2, 0}, nact));
                  else
                    dshift_contract::contract(-2.0, dshift_contract::dense(Rmat->data(), {0, 1}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {1}, {nact}, {2}, {nact}), dshift_contract::dense(e1->at(js, is)->data(), {0, 2}, nact));
                  // e1[js,is](j1,j2) += -2 Rmat(j0,j1) * fockact_(j2,j0)
                  dshift_contract::contract(-2.0, dshift_contract::dense(Rmat->data(), {0, 1}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {2}, {nact}, {0}, {nact}), dshift_contract::dense(e1->at(js, is)->data(), {1, 2}, nact));
                }
                if (is == js) {
                  // dshift(j1,j0) += 2 Rmat(j0,j1)  if is==js
                  dshift_contract::contract1(2.0, dshift_contract::dense(Rmat->data(), {0, 1}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {1}, {nact}, {0}, {nact}));
                  // dshift(j2,j3) += 2 Rmat(j0,j0) * rdm1(j2,j3)  if is==js
                  dshift_contract::contract(2.0, dshift_contract::dense(Rmat->data(), {0, 0}, nact), dshift_contract::dense(rdm1->data(), {1, 2}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {1}, {nact}, {2}, {nact}));
                  if (use_ci) {
                    // e1[js,is](j2,j3) += 4 Rmat(j0,j0) * fockact_(j2,j3)  if is==js
                    dshift_contract::contract(4.0, dshift_contract::dense(Rmat->data(), {0, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {1}, {nact}, {2}, {nact}), dshift_contract::dense(e1->at(js, is)->data(), {1, 2}, nact));
                  }
                }
              }
            }
          }
        }
        timer.tick_print("dshift airj");
        break;
      case Excitations::risj:
        if (use_fast_dshift && state_par_dshift) {
          vector<const Tensor_<double>*> t_v(nstates), l_v(nstates), dp_v(nstates, nullptr);
          vector<Matrix*> sz_v(nstates), lq_v(nstates, nullptr);
          vector<vector<double>> phi_v(nstates);
          size_t max_nint = 0;
          for (int st = 0; st < nstates; ++st) {
            t_v[st] = t_orthogonal_->data(st)->at(iext).get();
            l_v[st] = l_orthogonal_->data(st)->at(iext).get();
            if (!use_dview) dp_v[st] = t_orthogonal_->denom(st)->at(iext).get();
            sz_v[st] = smallzall->at(st).get();
            if (use_ci) lq_v[st] = largeqall->at(st).get();
            phi_v[st] = make_phi_vec(iext, st);
            max_nint = std::max(max_nint, phi_v[st].size());
          }
          run_stage1_par(4ull * max_nint * max_nint * sizeof(double), [&](int st, Matrix& dshift_out) {
            const size_t dataindex = iext + static_cast<size_t>(st) * Excitations::total;
            fast_dshift_simple2_alg(*t_v[st], *l_v[st], dp_v[st], dview.get(), st, iext,
                                    t_orthogonal_->interm(dataindex), t_orthogonal_->closed(), t_orthogonal_->closed(),
                                    +1.0, +1.0, ncore, shift2, phi_v[st].data(), use_ci,
                                    dshift_out, *sz_v[st], lq_v[st], nimag[st]);
          });
        } else {
        for (int istate = 0; istate != nstates; ++istate) { // state of T
          const shared_ptr<Tensor_<double>> l = l_orthogonal_->data(istate)->at(iext);
          const shared_ptr<Tensor_<double>> t = t_orthogonal_->data(istate)->at(iext);

          const size_t dataindex = info_->sssr() ? iext + istate * Excitations::total : iext;
          shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(istate) : smallzall->at(0);
          Matrix* largeq_ptr = (use_fast_dshift && !use_ci) ? nullptr : (info_->sssr() ? largeqall->at(istate).get() : largeqall->at(0).get());

          if (use_fast_dshift) {
            const Tensor_<double>* dp_raw = use_dview ? nullptr : t_orthogonal_->denom(istate)->at(iext).get();
            const vector<double> phi_vec = make_phi_vec(iext, info_->sssr() ? istate : 0);
            fast_dshift_simple2_alg(*t, *l, dp_raw, dview.get(), istate, iext,
                                    t_orthogonal_->interm(dataindex), t_orthogonal_->closed(), t_orthogonal_->closed(),
                                    +1.0, +1.0, ncore, shift2, phi_vec.data(), use_ci,
                                    *dshift, *smallz, largeq_ptr, nimag[istate]);
            continue;
          }
          shared_ptr<Matrix> largey = info_->sssr() ? largeyall->at(istate) : largeyall->at(0);
          shared_ptr<Matrix> largeq = info_->sssr() ? largeqall->at(istate) : largeqall->at(0);
          const shared_ptr<Tensor_<double>> d = t_orthogonal_->denom(istate)->at(iext);

          // smith_accel: amplitude-pair terms as dgemm over all intermediate tiles (pair block below kept for legacy mode)
          if (!legacy && mpi__->rank() == 0)
            dshift_contract::amplitude_pair_terms(*t, *l, *d, t_orthogonal_->interm(dataindex), shift2, *largey, *largeq, false, {t_orthogonal_->closed(), t_orthogonal_->closed()});
          for (auto& i2 : t_orthogonal_->closed())
            for (auto& i0 : t_orthogonal_->closed())
              for (auto& i0o : t_orthogonal_->interm(dataindex)) {
                if (!t->is_local(i0o, i0, i2)) continue;
                const unique_ptr<double[]> amplitude = t->get_block(i0o, i0, i2);
                const unique_ptr<double[]> lambda    = l->get_block(i0o, i0, i2);
                const unique_ptr<double[]> denom     = d->get_block(i0o, i0, i2);
                for (size_t j2 = i2.offset(), jall = 0; j2 != i2.offset()+i2.size(); ++j2) {
                  const size_t j2i = j2 - ncore;
                  for (size_t j0 = i0.offset(); j0 != i0.offset()+i0.size(); ++j0) {
                    const size_t j0i = j0 - ncore;
                    for (size_t j0o = i0o.offset(); j0o != i0o.offset()+i0o.size(); ++j0o, ++jall) {
                      const double Lambda = shift2 * lambda[jall] * amplitude[jall];
                      dshift->element(j0i, j0i) += Lambda;
                      dshift->element(j2i, j2i) += Lambda;
                      smallz->element(j0o, j0o) -= Lambda;
                      nimag[istate] -= Lambda;
                    }
                  }
                }
                if (legacy) {
                for (auto& i1o : t_orthogonal_->interm(dataindex)) {
                  const unique_ptr<double[]> amplitudek = t->get_block(i1o, i0, i2);
                  const unique_ptr<double[]> lambdak    = l->get_block(i1o, i0, i2);
                  const unique_ptr<double[]> denomk     = d->get_block(i1o, i0, i2);
                  for (size_t j2 = i2.offset(), jall = 0; j2 != i2.offset()+i2.size(); ++j2) {
                    for (size_t j0 = i0.offset(); j0 != i0.offset()+i0.size(); ++j0) {
                      for (size_t j0o = i0o.offset(); j0o != i0o.offset()+i0o.size(); ++j0o, ++jall) {
                        for (size_t j1o = i1o.offset(); j1o != i1o.offset()+i1o.size(); ++j1o) {
                          const size_t kall = j1o - i1o.offset() + i1o.size() * (j0 - i0.offset() + i0.size() * (j2 - i2.offset()));
                          const double lt = lambda[jall] * amplitudek[kall] * shift2 * denom[jall];
                          const double tl = amplitude[jall] * lambdak[kall] * shift2 * denomk[kall];
                          largey->element(j0o, j1o) += lambda[jall] * amplitudek[kall] * shift2 * (denom[jall] - denomk[kall]);
                          largeq->element(j0o, j1o) += (lt + tl);
                        }
                      }
                    }
                  }
                }
                }
              }
        }
        }
        finalize_sector_zw(iext);
        for (size_t is = 0; is != nstates; ++is) {
          shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(is) : smallzall->at(0);
          shared_ptr<Matrix> largeq = (!use_fast_dshift || use_ci) ? (info_->sssr() ? largeqall->at(is) : largeqall->at(0)) : nullptr;
          shared_ptr<Matrix> largex = !use_fast_dshift ? (info_->sssr() ? largexall->at(is) : largexall->at(0)) : nullptr;
          const size_t interm_size = t_orthogonal_->shalf(iext, is).ndim();
          for (size_t js = 0; js != nstates; ++js) {
            if (info_->sssr() && is != js) continue;
            shared_ptr<RDM<1>> rdm1;
            shared_ptr<RDM<2>> rdm2;
            shared_ptr<RDM<3>> rdm3;
            shared_ptr<RDM<4>> rdm4;
            tie(rdm1, rdm2, rdm3, rdm4) = feed_rdm_cached(js, is, false);
            {
              MatView VmatI = t_orthogonal_->shalf(iext, is);
              MatView VmatJ = t_orthogonal_->shalf(iext, js);
              auto Qmat = make_shared<Matrix>((*smallz) % VmatI);
              shared_ptr<Matrix> Pmat = use_ci
                  ? make_shared<Matrix>((use_fast_dshift ? (*largeq) : (-2.0 * (*largex) + (*largeq))) % VmatI)
                  : nullptr;
              auto Rmat = make_shared<RDM<2>>(nact);
              // (2) form R_{tv,uw} = Q^U_{tv} V^{U}_{uw}
              if (legacy) {
              for (size_t j0 = 0; j0 != nact; ++j0) {
                for (size_t j1 = 0; j1 != nact; ++j1) {
                  const int jall = j1 + nact * j0;
                  if (jall % mpi__->size() != mpi__->rank()) continue;
                  for (size_t j2 = 0; j2 != nact; ++j2) {
                    for (size_t j3 = 0; j3 != nact; ++j3) {
                      for (size_t j0o = 0; j0o != interm_size; ++j0o) {
                        const double VrsO = VmatJ.element(j0o, j2 + j3 * nact);
                        Rmat->element(j0, j2, j1, j3) += Qmat->element(j0o, j0 + j1 * nact) * VrsO;
                        e2->at(js, is)->element(j0, j2, j1, j3) += Pmat->element(j0o, j0 + j1 * nact) * VrsO;
                        if (j2 == j1) e1->at(js, is)->element(j0, j3) +=  1.0 * Pmat->element(j0o, j0 + j1 * nact) * VrsO;
                        if (j1 == j3) e1->at(js, is)->element(j0, j2) += -2.0 * Pmat->element(j0o, j0 + j1 * nact) * VrsO;
                        if (j0 == j2) e1->at(js, is)->element(j1, j3) += -2.0 * Pmat->element(j0o, j0 + j1 * nact) * VrsO;
                        if (j0 == j3) e1->at(js, is)->element(j1, j2) +=  1.0 * Pmat->element(j0o, j0 + j1 * nact) * VrsO;
                      }
                    }
                  }
                }
              }
              } else if (mpi__->rank() == 0) {
                // smith_accel: 6 delta-eliminated contractions replacing the loop nest above
                // Rmat(j0,j2,j1,j3) += 1 Qmat(j0o,j0,j1) * VmatJ(j0o,j2,j3)
                dshift_contract::contract(1.0, dshift_contract::matrix(Qmat->data(), Qmat->ndim(), {4}, {interm_size}, {0, 1}, {nact, nact}), dshift_contract::matrix(VmatJ.data(), VmatJ.ndim(), {4}, {interm_size}, {2, 3}, {nact, nact}), dshift_contract::dense(Rmat->data(), {0, 2, 1, 3}, nact));
                if (use_ci) {
                  // e2[js,is](j0,j2,j1,j3) += 1 Pmat(j0o,j0,j1) * VmatJ(j0o,j2,j3)
                  dshift_contract::contract(1.0, dshift_contract::matrix(Pmat->data(), Pmat->ndim(), {4}, {interm_size}, {0, 1}, {nact, nact}), dshift_contract::matrix(VmatJ.data(), VmatJ.ndim(), {4}, {interm_size}, {2, 3}, {nact, nact}), dshift_contract::dense(e2->at(js, is)->data(), {0, 2, 1, 3}, nact));
                  // e1[js,is](j0,j3) += 1 Pmat(j0o,j0,j1) * VmatJ(j0o,j1,j3)
                  dshift_contract::contract(1.0, dshift_contract::matrix(Pmat->data(), Pmat->ndim(), {3}, {interm_size}, {0, 1}, {nact, nact}), dshift_contract::matrix(VmatJ.data(), VmatJ.ndim(), {3}, {interm_size}, {1, 2}, {nact, nact}), dshift_contract::dense(e1->at(js, is)->data(), {0, 2}, nact));
                  // e1[js,is](j0,j2) += -2 Pmat(j0o,j0,j1) * VmatJ(j0o,j2,j1)
                  dshift_contract::contract(-2.0, dshift_contract::matrix(Pmat->data(), Pmat->ndim(), {3}, {interm_size}, {0, 1}, {nact, nact}), dshift_contract::matrix(VmatJ.data(), VmatJ.ndim(), {3}, {interm_size}, {2, 1}, {nact, nact}), dshift_contract::dense(e1->at(js, is)->data(), {0, 2}, nact));
                  // e1[js,is](j1,j3) += -2 Pmat(j0o,j0,j1) * VmatJ(j0o,j0,j3)
                  dshift_contract::contract(-2.0, dshift_contract::matrix(Pmat->data(), Pmat->ndim(), {3}, {interm_size}, {0, 1}, {nact, nact}), dshift_contract::matrix(VmatJ.data(), VmatJ.ndim(), {3}, {interm_size}, {0, 2}, {nact, nact}), dshift_contract::dense(e1->at(js, is)->data(), {1, 2}, nact));
                  // e1[js,is](j1,j2) += 1 Pmat(j0o,j0,j1) * VmatJ(j0o,j2,j0)
                  dshift_contract::contract(1.0, dshift_contract::matrix(Pmat->data(), Pmat->ndim(), {3}, {interm_size}, {0, 1}, {nact, nact}), dshift_contract::matrix(VmatJ.data(), VmatJ.ndim(), {3}, {interm_size}, {2, 0}, {nact, nact}), dshift_contract::dense(e1->at(js, is)->data(), {1, 2}, nact));
                }
              }
              Rmat->allreduce();
              // (3) form d^{(2)}_{rs} and e3
              if (legacy) {
              for (size_t j4 = 0; j4 != nact; ++j4)
                for (size_t j1 = 0; j1 != nact; ++j1) {
                  const int jall = j1 + nact * j4;
                  if (jall % mpi__->size() != mpi__->rank()) continue;
                  for (size_t j5 = 0; j5 != nact; ++j5)
                    for (size_t j0 = 0; j0 != nact; ++j0)
                      for (size_t j2 = 0; j2 != nact; ++j2) {
                        const size_t j2i = j2 + nclo;
                        for (size_t j3 = 0; j3 != nact; ++j3) {
                          const size_t j3i = j3 + nclo;
                          const double factor = Rmat->element(j0, j5, j1, j4);
                          dshift->element(j2i, j3i) += factor * rdm3->element(j0, j5, j1, j4, j2, j3);
                          if (j2 == j5)                                     dshift->element(j2i, j3i) += factor * rdm2->element(j1, j4, j0, j3);
                          if (j2 == j4)                                     dshift->element(j2i, j3i) += factor * rdm2->element(j0, j5, j1, j3);
                          if (j1 == j5)                                     dshift->element(j2i, j3i) += factor * rdm2->element(j0, j4, j2, j3);
                          if (j1 == j5 && j2 == j4)                         dshift->element(j2i, j3i) += factor * rdm1->element(j0, j3);
                          if (j1 == j4)                                     dshift->element(j2i, j3i) += factor * -2.0 * rdm2->element(j0, j5, j2, j3);
                          if (j1 == j4 && j2 == j5)                         dshift->element(j2i, j3i) += factor * -2.0 * rdm1->element(j0, j3);
                          if (j1 == j3)                                     dshift->element(j2i, j3i) += factor * rdm2->element(j0, j5, j2, j4);
                          if (j1 == j3 && j2 == j5)                         dshift->element(j2i, j3i) += factor * rdm1->element(j0, j4);
                          if (j1 == j3 && j2 == j4)                         dshift->element(j2i, j3i) += factor * -2.0 * rdm1->element(j0, j5);
                          if (j0 == j5)                                     dshift->element(j2i, j3i) += factor * -2.0 * rdm2->element(j1, j4, j2, j3);
                          if (j0 == j5 && j2 == j4)                         dshift->element(j2i, j3i) += factor * -2.0 * rdm1->element(j1, j3);
                          if (j1 == j3 && j0 == j5)                         dshift->element(j2i, j3i) += factor * -2.0 * rdm1->element(j2, j4);
                          if (j1 == j3 && j0 == j5 && j2 == j4 && is == js) dshift->element(j2i, j3i) += factor *  4.0;
                          if (j0 == j4)                                     dshift->element(j2i, j3i) += factor * rdm2->element(j1, j5, j2, j3);
                          if (j0 == j4 && j2 == j5)                         dshift->element(j2i, j3i) += factor * rdm1->element(j1, j3);
                          if (j1 == j3 && j0 == j4)                         dshift->element(j2i, j3i) += factor * rdm1->element(j2, j5);
                          if (j1 == j3 && j0 == j4 && j2 == j5 && is == js) dshift->element(j2i, j3i) += factor * -2.0;
                          if (j0 == j3)                                     dshift->element(j2i, j3i) += factor * rdm2->element(j2, j5, j1, j4);
                          if (j0 == j3 && j2 == j5)                         dshift->element(j2i, j3i) += factor * -2.0 * rdm1->element(j1, j4);
                          if (j0 == j3 && j2 == j4)                         dshift->element(j2i, j3i) += factor * rdm1->element(j1, j5);
                          if (j1 == j5 && j0 == j3)                         dshift->element(j2i, j3i) += factor * rdm1->element(j2, j4);
                          if (j0 == j3 && j1 == j5 && j2 == j4 && is == js) dshift->element(j2i, j3i) += factor * -2.0;
                          if (j0 == j3 && j1 == j4)                         dshift->element(j2i, j3i) += factor * -2.0 * rdm1->element(j2, j5);
                          if (j1 == j4 && j2 == j5 && j0 == j3 && is == js) dshift->element(j2i, j3i) += factor *  4.0;
                          if (j0 == j5 && j1 == j4)                         dshift->element(j2i, j3i) += factor *  4.0 * rdm1->element(j2, j3);
                          if (j0 == j4 && j1 == j5)                         dshift->element(j2i, j3i) += factor * -2.0 * rdm1->element(j2, j3);
                          e3->at(js,is)->element(j0, j5, j1, j4, j2, j3) += 2.0 * factor * fockact_->element(j2, j3);
                          if (j2 == j5)                                     e2->at(js,is)->element(j1, j4, j0, j3) += 2.0 * factor * fockact_->element(j2, j3);
                          if (j2 == j4)                                     e2->at(js,is)->element(j0, j5, j1, j3) += 2.0 * factor * fockact_->element(j2, j3);
                          if (j1 == j5)                                     e2->at(js,is)->element(j0, j4, j2, j3) += 2.0 * factor * fockact_->element(j2, j3);
                          if (j1 == j5 && j2 == j4)                         e1->at(js,is)->element(j0, j3)         += 2.0 * factor * fockact_->element(j2, j3);
                          if (j1 == j4)                                     e2->at(js,is)->element(j0, j5, j2, j3) += 2.0 * -2.0 * factor * fockact_->element(j2, j3);
                          if (j1 == j4 && j2 == j5)                         e1->at(js,is)->element(j0, j3)         += 2.0 * -2.0 * factor * fockact_->element(j2, j3);
                          if (j1 == j3)                                     e2->at(js,is)->element(j0, j5, j2, j4) += 2.0 * factor * fockact_->element(j2, j3);
                          if (j1 == j3 && j2 == j5)                         e1->at(js,is)->element(j0, j4)         += 2.0 * factor * fockact_->element(j2, j3);
                          if (j1 == j3 && j2 == j4)                         e1->at(js,is)->element(j0, j5)         += 2.0 * -2.0 * factor * fockact_->element(j2, j3);
                          if (j0 == j5)                                     e2->at(js,is)->element(j1, j4, j2, j3) += 2.0 * -2.0 * factor * fockact_->element(j2, j3);
                          if (j0 == j5 && j2 == j4)                         e1->at(js,is)->element(j1, j3)         += 2.0 * -2.0 * factor * fockact_->element(j2, j3);
                          if (j1 == j3 && j0 == j5)                         e1->at(js,is)->element(j2, j4)         += 2.0 * -2.0 * factor * fockact_->element(j2, j3);
                          if (j0 == j4)                                     e2->at(js,is)->element(j1, j5, j2, j3) += 2.0 * factor * fockact_->element(j2, j3);
                          if (j0 == j4 && j2 == j5)                         e1->at(js,is)->element(j1, j3)         += 2.0 * factor * fockact_->element(j2, j3);
                          if (j1 == j3 && j0 == j4)                         e1->at(js,is)->element(j2, j5)         += 2.0 * factor * fockact_->element(j2, j3);
                          if (j0 == j3)                                     e2->at(js,is)->element(j2, j5, j1, j4) += 2.0 * factor * fockact_->element(j2, j3);
                          if (j0 == j3 && j2 == j5)                         e1->at(js,is)->element(j1, j4)         += 2.0 * -2.0 * factor * fockact_->element(j2, j3);
                          if (j0 == j3 && j2 == j4)                         e1->at(js,is)->element(j1, j5)         += 2.0 * factor * fockact_->element(j2, j3);
                          if (j1 == j5 && j0 == j3)                         e1->at(js,is)->element(j2, j4)         += 2.0 * factor * fockact_->element(j2, j3);
                          if (j0 == j3 && j1 == j4)                         e1->at(js,is)->element(j2, j5)         += 2.0 * -2.0 * factor * fockact_->element(j2, j3);
                          if (j0 == j5 && j1 == j4)                         e1->at(js,is)->element(j2, j3)         += 2.0 *  4.0 * factor * fockact_->element(j2, j3);
                          if (j0 == j4 && j1 == j5)                         e1->at(js,is)->element(j2, j3)         += 2.0 * -2.0 * factor * fockact_->element(j2, j3);
                        }
                      }
                }
              } else if (mpi__->rank() == 0) {
                // smith_accel: 50 delta-eliminated contractions replacing the loop nest above
                // dshift(j2,j3) += 1 Rmat(j0,j5,j1,j4) * rdm3(j0,j5,j1,j4,j2,j3)
                dshift_contract::contract(1.0, dshift_contract::dense(Rmat->data(), {3, 2, 1, 0}, nact), dshift_contract::dense(rdm3->data(), {3, 2, 1, 0, 4, 5}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {4}, {nact}, {5}, {nact}));
                // dshift(j5,j3) += 1 Rmat(j0,j5,j1,j4) * rdm2(j1,j4,j0,j3)
                dshift_contract::contract(1.0, dshift_contract::dense(Rmat->data(), {3, 2, 1, 0}, nact), dshift_contract::dense(rdm2->data(), {1, 0, 3, 4}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {2}, {nact}, {4}, {nact}));
                // dshift(j4,j3) += 1 Rmat(j0,j5,j1,j4) * rdm2(j0,j5,j1,j3)
                dshift_contract::contract(1.0, dshift_contract::dense(Rmat->data(), {3, 2, 1, 0}, nact), dshift_contract::dense(rdm2->data(), {3, 2, 1, 4}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {0}, {nact}, {4}, {nact}));
                // dshift(j2,j3) += 1 Rmat(j0,j1,j1,j4) * rdm2(j0,j4,j2,j3)
                dshift_contract::contract(1.0, dshift_contract::dense(Rmat->data(), {2, 1, 1, 0}, nact), dshift_contract::dense(rdm2->data(), {2, 0, 3, 4}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {3}, {nact}, {4}, {nact}));
                // dshift(j4,j3) += 1 Rmat(j0,j1,j1,j4) * rdm1(j0,j3)
                dshift_contract::contract(1.0, dshift_contract::dense(Rmat->data(), {2, 1, 1, 0}, nact), dshift_contract::dense(rdm1->data(), {2, 3}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {0}, {nact}, {3}, {nact}));
                // dshift(j2,j3) += -2 Rmat(j0,j5,j4,j4) * rdm2(j0,j5,j2,j3)
                dshift_contract::contract(-2.0, dshift_contract::dense(Rmat->data(), {2, 1, 0, 0}, nact), dshift_contract::dense(rdm2->data(), {2, 1, 3, 4}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {3}, {nact}, {4}, {nact}));
                // dshift(j5,j3) += -2 Rmat(j0,j5,j4,j4) * rdm1(j0,j3)
                dshift_contract::contract(-2.0, dshift_contract::dense(Rmat->data(), {2, 1, 0, 0}, nact), dshift_contract::dense(rdm1->data(), {2, 3}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {1}, {nact}, {3}, {nact}));
                // dshift(j2,j1) += 1 Rmat(j0,j5,j1,j4) * rdm2(j0,j5,j2,j4)
                dshift_contract::contract(1.0, dshift_contract::dense(Rmat->data(), {3, 2, 1, 0}, nact), dshift_contract::dense(rdm2->data(), {3, 2, 4, 0}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {4}, {nact}, {1}, {nact}));
                // dshift(j5,j1) += 1 Rmat(j0,j5,j1,j4) * rdm1(j0,j4)
                dshift_contract::contract(1.0, dshift_contract::dense(Rmat->data(), {3, 2, 1, 0}, nact), dshift_contract::dense(rdm1->data(), {3, 0}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {2}, {nact}, {1}, {nact}));
                // dshift(j4,j1) += -2 Rmat(j0,j5,j1,j4) * rdm1(j0,j5)
                dshift_contract::contract(-2.0, dshift_contract::dense(Rmat->data(), {3, 2, 1, 0}, nact), dshift_contract::dense(rdm1->data(), {3, 2}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {0}, {nact}, {1}, {nact}));
                // dshift(j2,j3) += -2 Rmat(j5,j5,j1,j4) * rdm2(j1,j4,j2,j3)
                dshift_contract::contract(-2.0, dshift_contract::dense(Rmat->data(), {2, 2, 1, 0}, nact), dshift_contract::dense(rdm2->data(), {1, 0, 3, 4}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {3}, {nact}, {4}, {nact}));
                // dshift(j4,j3) += -2 Rmat(j5,j5,j1,j4) * rdm1(j1,j3)
                dshift_contract::contract(-2.0, dshift_contract::dense(Rmat->data(), {2, 2, 1, 0}, nact), dshift_contract::dense(rdm1->data(), {1, 3}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {0}, {nact}, {3}, {nact}));
                // dshift(j2,j1) += -2 Rmat(j5,j5,j1,j4) * rdm1(j2,j4)
                dshift_contract::contract(-2.0, dshift_contract::dense(Rmat->data(), {2, 2, 1, 0}, nact), dshift_contract::dense(rdm1->data(), {3, 0}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {3}, {nact}, {1}, {nact}));
                // dshift(j2,j3) += 1 Rmat(j4,j5,j1,j4) * rdm2(j1,j5,j2,j3)
                dshift_contract::contract(1.0, dshift_contract::dense(Rmat->data(), {0, 2, 1, 0}, nact), dshift_contract::dense(rdm2->data(), {1, 2, 3, 4}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {3}, {nact}, {4}, {nact}));
                // dshift(j5,j3) += 1 Rmat(j4,j5,j1,j4) * rdm1(j1,j3)
                dshift_contract::contract(1.0, dshift_contract::dense(Rmat->data(), {0, 2, 1, 0}, nact), dshift_contract::dense(rdm1->data(), {1, 3}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {2}, {nact}, {3}, {nact}));
                // dshift(j2,j1) += 1 Rmat(j4,j5,j1,j4) * rdm1(j2,j5)
                dshift_contract::contract(1.0, dshift_contract::dense(Rmat->data(), {0, 2, 1, 0}, nact), dshift_contract::dense(rdm1->data(), {3, 2}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {3}, {nact}, {1}, {nact}));
                // dshift(j2,j0) += 1 Rmat(j0,j5,j1,j4) * rdm2(j2,j5,j1,j4)
                dshift_contract::contract(1.0, dshift_contract::dense(Rmat->data(), {3, 2, 1, 0}, nact), dshift_contract::dense(rdm2->data(), {4, 2, 1, 0}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {4}, {nact}, {3}, {nact}));
                // dshift(j5,j0) += -2 Rmat(j0,j5,j1,j4) * rdm1(j1,j4)
                dshift_contract::contract(-2.0, dshift_contract::dense(Rmat->data(), {3, 2, 1, 0}, nact), dshift_contract::dense(rdm1->data(), {1, 0}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {2}, {nact}, {3}, {nact}));
                // dshift(j4,j0) += 1 Rmat(j0,j5,j1,j4) * rdm1(j1,j5)
                dshift_contract::contract(1.0, dshift_contract::dense(Rmat->data(), {3, 2, 1, 0}, nact), dshift_contract::dense(rdm1->data(), {1, 2}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {0}, {nact}, {3}, {nact}));
                // dshift(j2,j0) += 1 Rmat(j0,j1,j1,j4) * rdm1(j2,j4)
                dshift_contract::contract(1.0, dshift_contract::dense(Rmat->data(), {2, 1, 1, 0}, nact), dshift_contract::dense(rdm1->data(), {3, 0}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {3}, {nact}, {2}, {nact}));
                // dshift(j2,j0) += -2 Rmat(j0,j5,j4,j4) * rdm1(j2,j5)
                dshift_contract::contract(-2.0, dshift_contract::dense(Rmat->data(), {2, 1, 0, 0}, nact), dshift_contract::dense(rdm1->data(), {3, 1}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {3}, {nact}, {2}, {nact}));
                // dshift(j2,j3) += 4 Rmat(j5,j5,j4,j4) * rdm1(j2,j3)
                dshift_contract::contract(4.0, dshift_contract::dense(Rmat->data(), {1, 1, 0, 0}, nact), dshift_contract::dense(rdm1->data(), {2, 3}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {2}, {nact}, {3}, {nact}));
                // dshift(j2,j3) += -2 Rmat(j4,j1,j1,j4) * rdm1(j2,j3)
                dshift_contract::contract(-2.0, dshift_contract::dense(Rmat->data(), {0, 1, 1, 0}, nact), dshift_contract::dense(rdm1->data(), {2, 3}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {2}, {nact}, {3}, {nact}));
                if (use_ci) {
                // e3[js,is](j0,j5,j1,j4,j2,j3) += 2 Rmat(j0,j5,j1,j4) * fockact_(j2,j3)
                dshift_contract::contract(2.0, dshift_contract::dense(Rmat->data(), {3, 2, 1, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {4}, {nact}, {5}, {nact}), dshift_contract::dense(e3->at(js, is)->data(), {3, 2, 1, 0, 4, 5}, nact));
                // e2[js,is](j1,j4,j0,j3) += 2 Rmat(j0,j5,j1,j4) * fockact_(j5,j3)
                dshift_contract::contract(2.0, dshift_contract::dense(Rmat->data(), {3, 2, 1, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {2}, {nact}, {4}, {nact}), dshift_contract::dense(e2->at(js, is)->data(), {1, 0, 3, 4}, nact));
                // e2[js,is](j0,j5,j1,j3) += 2 Rmat(j0,j5,j1,j4) * fockact_(j4,j3)
                dshift_contract::contract(2.0, dshift_contract::dense(Rmat->data(), {3, 2, 1, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {0}, {nact}, {4}, {nact}), dshift_contract::dense(e2->at(js, is)->data(), {3, 2, 1, 4}, nact));
                // e2[js,is](j0,j4,j2,j3) += 2 Rmat(j0,j1,j1,j4) * fockact_(j2,j3)
                dshift_contract::contract(2.0, dshift_contract::dense(Rmat->data(), {2, 1, 1, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {3}, {nact}, {4}, {nact}), dshift_contract::dense(e2->at(js, is)->data(), {2, 0, 3, 4}, nact));
                // e1[js,is](j0,j3) += 2 Rmat(j0,j1,j1,j4) * fockact_(j4,j3)
                dshift_contract::contract(2.0, dshift_contract::dense(Rmat->data(), {2, 1, 1, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {0}, {nact}, {3}, {nact}), dshift_contract::dense(e1->at(js, is)->data(), {2, 3}, nact));
                // e2[js,is](j0,j5,j2,j3) += -4 Rmat(j0,j5,j4,j4) * fockact_(j2,j3)
                dshift_contract::contract(-4.0, dshift_contract::dense(Rmat->data(), {2, 1, 0, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {3}, {nact}, {4}, {nact}), dshift_contract::dense(e2->at(js, is)->data(), {2, 1, 3, 4}, nact));
                // e1[js,is](j0,j3) += -4 Rmat(j0,j5,j4,j4) * fockact_(j5,j3)
                dshift_contract::contract(-4.0, dshift_contract::dense(Rmat->data(), {2, 1, 0, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {1}, {nact}, {3}, {nact}), dshift_contract::dense(e1->at(js, is)->data(), {2, 3}, nact));
                // e2[js,is](j0,j5,j2,j4) += 2 Rmat(j0,j5,j1,j4) * fockact_(j2,j1)
                dshift_contract::contract(2.0, dshift_contract::dense(Rmat->data(), {3, 2, 1, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {4}, {nact}, {1}, {nact}), dshift_contract::dense(e2->at(js, is)->data(), {3, 2, 4, 0}, nact));
                // e1[js,is](j0,j4) += 2 Rmat(j0,j5,j1,j4) * fockact_(j5,j1)
                dshift_contract::contract(2.0, dshift_contract::dense(Rmat->data(), {3, 2, 1, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {2}, {nact}, {1}, {nact}), dshift_contract::dense(e1->at(js, is)->data(), {3, 0}, nact));
                // e1[js,is](j0,j5) += -4 Rmat(j0,j5,j1,j4) * fockact_(j4,j1)
                dshift_contract::contract(-4.0, dshift_contract::dense(Rmat->data(), {3, 2, 1, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {0}, {nact}, {1}, {nact}), dshift_contract::dense(e1->at(js, is)->data(), {3, 2}, nact));
                // e2[js,is](j1,j4,j2,j3) += -4 Rmat(j5,j5,j1,j4) * fockact_(j2,j3)
                dshift_contract::contract(-4.0, dshift_contract::dense(Rmat->data(), {2, 2, 1, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {3}, {nact}, {4}, {nact}), dshift_contract::dense(e2->at(js, is)->data(), {1, 0, 3, 4}, nact));
                // e1[js,is](j1,j3) += -4 Rmat(j5,j5,j1,j4) * fockact_(j4,j3)
                dshift_contract::contract(-4.0, dshift_contract::dense(Rmat->data(), {2, 2, 1, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {0}, {nact}, {3}, {nact}), dshift_contract::dense(e1->at(js, is)->data(), {1, 3}, nact));
                // e1[js,is](j2,j4) += -4 Rmat(j5,j5,j1,j4) * fockact_(j2,j1)
                dshift_contract::contract(-4.0, dshift_contract::dense(Rmat->data(), {2, 2, 1, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {3}, {nact}, {1}, {nact}), dshift_contract::dense(e1->at(js, is)->data(), {3, 0}, nact));
                // e2[js,is](j1,j5,j2,j3) += 2 Rmat(j4,j5,j1,j4) * fockact_(j2,j3)
                dshift_contract::contract(2.0, dshift_contract::dense(Rmat->data(), {0, 2, 1, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {3}, {nact}, {4}, {nact}), dshift_contract::dense(e2->at(js, is)->data(), {1, 2, 3, 4}, nact));
                // e1[js,is](j1,j3) += 2 Rmat(j4,j5,j1,j4) * fockact_(j5,j3)
                dshift_contract::contract(2.0, dshift_contract::dense(Rmat->data(), {0, 2, 1, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {2}, {nact}, {3}, {nact}), dshift_contract::dense(e1->at(js, is)->data(), {1, 3}, nact));
                // e1[js,is](j2,j5) += 2 Rmat(j4,j5,j1,j4) * fockact_(j2,j1)
                dshift_contract::contract(2.0, dshift_contract::dense(Rmat->data(), {0, 2, 1, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {3}, {nact}, {1}, {nact}), dshift_contract::dense(e1->at(js, is)->data(), {3, 2}, nact));
                // e2[js,is](j2,j5,j1,j4) += 2 Rmat(j0,j5,j1,j4) * fockact_(j2,j0)
                dshift_contract::contract(2.0, dshift_contract::dense(Rmat->data(), {3, 2, 1, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {4}, {nact}, {3}, {nact}), dshift_contract::dense(e2->at(js, is)->data(), {4, 2, 1, 0}, nact));
                // e1[js,is](j1,j4) += -4 Rmat(j0,j5,j1,j4) * fockact_(j5,j0)
                dshift_contract::contract(-4.0, dshift_contract::dense(Rmat->data(), {3, 2, 1, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {2}, {nact}, {3}, {nact}), dshift_contract::dense(e1->at(js, is)->data(), {1, 0}, nact));
                // e1[js,is](j1,j5) += 2 Rmat(j0,j5,j1,j4) * fockact_(j4,j0)
                dshift_contract::contract(2.0, dshift_contract::dense(Rmat->data(), {3, 2, 1, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {0}, {nact}, {3}, {nact}), dshift_contract::dense(e1->at(js, is)->data(), {1, 2}, nact));
                // e1[js,is](j2,j4) += 2 Rmat(j0,j1,j1,j4) * fockact_(j2,j0)
                dshift_contract::contract(2.0, dshift_contract::dense(Rmat->data(), {2, 1, 1, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {3}, {nact}, {2}, {nact}), dshift_contract::dense(e1->at(js, is)->data(), {3, 0}, nact));
                // e1[js,is](j2,j5) += -4 Rmat(j0,j5,j4,j4) * fockact_(j2,j0)
                dshift_contract::contract(-4.0, dshift_contract::dense(Rmat->data(), {2, 1, 0, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {3}, {nact}, {2}, {nact}), dshift_contract::dense(e1->at(js, is)->data(), {3, 1}, nact));
                // e1[js,is](j2,j3) += 8 Rmat(j5,j5,j4,j4) * fockact_(j2,j3)
                dshift_contract::contract(8.0, dshift_contract::dense(Rmat->data(), {1, 1, 0, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {2}, {nact}, {3}, {nact}), dshift_contract::dense(e1->at(js, is)->data(), {2, 3}, nact));
                // e1[js,is](j2,j3) += -4 Rmat(j4,j1,j1,j4) * fockact_(j2,j3)
                dshift_contract::contract(-4.0, dshift_contract::dense(Rmat->data(), {0, 1, 1, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {2}, {nact}, {3}, {nact}), dshift_contract::dense(e1->at(js, is)->data(), {2, 3}, nact));
                }
                if (is == js) {
                  // dshift(j4,j1) += 4 Rmat(j5,j5,j1,j4)  if is==js
                  dshift_contract::contract1(4.0, dshift_contract::dense(Rmat->data(), {2, 2, 1, 0}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {0}, {nact}, {1}, {nact}));
                  // dshift(j5,j1) += -2 Rmat(j4,j5,j1,j4)  if is==js
                  dshift_contract::contract1(-2.0, dshift_contract::dense(Rmat->data(), {0, 2, 1, 0}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {2}, {nact}, {1}, {nact}));
                  // dshift(j4,j0) += -2 Rmat(j0,j1,j1,j4)  if is==js
                  dshift_contract::contract1(-2.0, dshift_contract::dense(Rmat->data(), {2, 1, 1, 0}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {0}, {nact}, {2}, {nact}));
                  // dshift(j5,j0) += 4 Rmat(j0,j5,j4,j4)  if is==js
                  dshift_contract::contract1(4.0, dshift_contract::dense(Rmat->data(), {2, 1, 0, 0}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {1}, {nact}, {2}, {nact}));
                }
              }
            }
          }
        }
        timer.tick_print("dshift risj");
        break;
      case Excitations::airs:
        if (use_fast_dshift && state_par_dshift) {
          vector<const Tensor_<double>*> t_v(nstates), l_v(nstates), dp_v(nstates, nullptr);
          vector<Matrix*> sz_v(nstates), lq_v(nstates, nullptr);
          vector<vector<double>> phi_v(nstates);
          size_t max_nint = 0;
          for (int st = 0; st < nstates; ++st) {
            t_v[st] = t_orthogonal_->data(st)->at(iext).get();
            l_v[st] = l_orthogonal_->data(st)->at(iext).get();
            if (!use_dview) dp_v[st] = t_orthogonal_->denom(st)->at(iext).get();
            sz_v[st] = smallzall->at(st).get();
            if (use_ci) lq_v[st] = largeqall->at(st).get();
            phi_v[st] = make_phi_vec(iext, st);
            max_nint = std::max(max_nint, phi_v[st].size());
          }
          run_stage1_par(4ull * max_nint * max_nint * sizeof(double), [&](int st, Matrix& dshift_out) {
            const size_t dataindex = iext + static_cast<size_t>(st) * Excitations::total;
            fast_dshift_simple2_alg(*t_v[st], *l_v[st], dp_v[st], dview.get(), st, iext,
                                    t_orthogonal_->interm(dataindex), t_orthogonal_->closed(), t_orthogonal_->virt(),
                                    +1.0, -1.0, ncore, shift2, phi_v[st].data(), use_ci,
                                    dshift_out, *sz_v[st], lq_v[st], nimag[st]);
          });
        } else {
        for (int istate = 0; istate != nstates; ++istate) { // state of T
          const shared_ptr<Tensor_<double>> l = l_orthogonal_->data(istate)->at(iext);
          const shared_ptr<Tensor_<double>> t = t_orthogonal_->data(istate)->at(iext);

          const size_t dataindex = info_->sssr() ? iext + istate * Excitations::total : iext;
          shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(istate) : smallzall->at(0);
          Matrix* largeq_ptr = (use_fast_dshift && !use_ci) ? nullptr : (info_->sssr() ? largeqall->at(istate).get() : largeqall->at(0).get());

          if (use_fast_dshift) {
            const Tensor_<double>* dp_raw = use_dview ? nullptr : t_orthogonal_->denom(istate)->at(iext).get();
            const vector<double> phi_vec = make_phi_vec(iext, info_->sssr() ? istate : 0);
            fast_dshift_simple2_alg(*t, *l, dp_raw, dview.get(), istate, iext,
                                    t_orthogonal_->interm(dataindex), t_orthogonal_->closed(), t_orthogonal_->virt(),
                                    +1.0, -1.0, ncore, shift2, phi_vec.data(), use_ci,
                                    *dshift, *smallz, largeq_ptr, nimag[istate]);
            continue;
          }
          shared_ptr<Matrix> largey = info_->sssr() ? largeyall->at(istate) : largeyall->at(0);
          shared_ptr<Matrix> largeq = info_->sssr() ? largeqall->at(istate) : largeqall->at(0);
          const shared_ptr<Tensor_<double>> d = t_orthogonal_->denom(istate)->at(iext);

          // smith_accel: amplitude-pair terms as dgemm over all intermediate tiles (pair block below kept for legacy mode)
          if (!legacy && mpi__->rank() == 0)
            dshift_contract::amplitude_pair_terms(*t, *l, *d, t_orthogonal_->interm(dataindex), shift2, *largey, *largeq, false, {t_orthogonal_->closed(), t_orthogonal_->virt()});
          for (auto& i1 : t_orthogonal_->virt())
            for (auto& i0 : t_orthogonal_->closed())
              for (auto& i0o : t_orthogonal_->interm(dataindex)) {
                if (!t->is_local(i0o, i0, i1)) continue;
                const unique_ptr<double[]> amplitude = t->get_block(i0o, i0, i1);
                const unique_ptr<double[]> lambda    = l->get_block(i0o, i0, i1);
                const unique_ptr<double[]> denom     = d->get_block(i0o, i0, i1);
                for (size_t j1 = i1.offset(), jall = 0; j1 != i1.offset()+i1.size(); ++j1) {
                  const size_t j1i = j1 - ncore;
                  for (size_t j0 = i0.offset(); j0 != i0.offset()+i0.size(); ++j0) {
                    const size_t j0i = j0 - ncore;
                    for (size_t j0o = i0o.offset(); j0o != i0o.offset()+i0o.size(); ++j0o, ++jall) {
                      const double Lambda = shift2 * lambda[jall] * amplitude[jall];
                      dshift->element(j0i, j0i) += Lambda;
                      dshift->element(j1i, j1i) -= Lambda;
                      smallz->element(j0o, j0o) -= Lambda;
                      nimag[istate] -= Lambda;
                    }
                  }
                }
                if (legacy) {
                for (auto& i1o : t_orthogonal_->interm(dataindex)) {
                  const unique_ptr<double[]> amplitudek = t->get_block(i1o, i0, i1);
                  const unique_ptr<double[]> lambdak    = l->get_block(i1o, i0, i1);
                  const unique_ptr<double[]> denomk     = d->get_block(i1o, i0, i1);
                  for (size_t j1 = i1.offset(), jall = 0; j1 != i1.offset()+i1.size(); ++j1) {
                    for (size_t j0 = i0.offset(); j0 != i0.offset()+i0.size(); ++j0) {
                      for (size_t j0o = i0o.offset(); j0o != i0o.offset()+i0o.size(); ++j0o, ++jall) {
                        for (size_t j1o = i1o.offset(); j1o != i1o.offset()+i1o.size(); ++j1o) {
                          const size_t kall = j1o - i1o.offset() + i1o.size() * (j0 - i0.offset() + i0.size() * (j1 - i1.offset()));
                          const double lt = lambda[jall] * amplitudek[kall] * shift2 * denom[jall];
                          const double tl = amplitude[jall] * lambdak[kall] * shift2 * denomk[kall];
                          largey->element(j0o, j1o) += lambda[jall] * amplitudek[kall] * shift2 * (denom[jall] - denomk[kall]);
                          largeq->element(j0o, j1o) += (lt + tl);
                        }
                      }
                    }
                  }
                }
                }
              }
        }
        }
        finalize_sector_zw(iext);
        for (size_t is = 0; is != nstates; ++is) {
          shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(is) : smallzall->at(0);
          shared_ptr<Matrix> largeq = (!use_fast_dshift || use_ci) ? (info_->sssr() ? largeqall->at(is) : largeqall->at(0)) : nullptr;
          shared_ptr<Matrix> largex = !use_fast_dshift ? (info_->sssr() ? largexall->at(is) : largexall->at(0)) : nullptr;
          const size_t interm_size = t_orthogonal_->shalf(iext, is).ndim();
          for (size_t js = 0; js != nstates; ++js) {
            if (info_->sssr() && is != js) continue;
            shared_ptr<RDM<1>> rdm1;
            shared_ptr<RDM<2>> rdm2;
            shared_ptr<RDM<3>> rdm3;
            shared_ptr<RDM<4>> rdm4;
            tie(rdm1, rdm2, rdm3, rdm4) = feed_rdm_cached(js, is, false);
            shared_ptr<RDM<1>> rdm1c;
            shared_ptr<RDM<2>> rdm2c;
            shared_ptr<RDM<3>> rdm3c;
            shared_ptr<RDM<4>> rdm4c;
            tie(rdm1c, rdm2c, rdm3c, rdm4c) = feed_rdm_cached(is, js, false);
            {
              auto RmatA = make_shared<RDM<2>>(nact);
              auto RmatC = make_shared<RDM<2>>(nact);
              if (legacy || ::bagel::smith_opt::active_config().dshift_disable_airs_projection) {
                shared_ptr<Matrix> VmatAI, VmatBI;
                shared_ptr<Matrix> VmatAJ, VmatBJ;
                {
                  auto VmatI = make_shared<Matrix>(t_orthogonal_->shalf(iext, is));
                  VmatAI = VmatI->get_submatrix(0,           0, interm_size, nact * nact);
                  VmatBI = VmatI->get_submatrix(0, nact * nact, interm_size, nact * nact);
                  auto VmatJ = make_shared<Matrix>(t_orthogonal_->shalf(iext, js));
                  VmatAJ = VmatJ->get_submatrix(0,           0, interm_size, nact * nact);
                  VmatBJ = VmatJ->get_submatrix(0, nact * nact, interm_size, nact * nact);
                }
                auto QmatA = make_shared<Matrix>(*smallz % (2.0 * (*VmatAI) - (*VmatBI)));
                auto QmatB = make_shared<Matrix>(*smallz % (-1.0 * (*VmatAI)));
                auto QmatC = make_shared<Matrix>(*smallz % (*VmatBI));
                shared_ptr<Matrix> PmatA, PmatB, PmatC;
                if (use_ci) {
                  const Matrix wmat = use_fast_dshift ? (*largeq) : (-2.0 * (*largex) + (*largeq));
                  PmatA = make_shared<Matrix>(wmat % (2.0 * (*VmatAI) - (*VmatBI)));
                  PmatB = make_shared<Matrix>(wmat % (-1.0 * (*VmatAI)));
                  PmatC = make_shared<Matrix>(wmat % (*VmatBI));
                }
                if (legacy) {
                for (size_t j0 = 0; j0 != nact; ++j0) {
                  for (size_t j1 = 0; j1 != nact; ++j1) {
                    const int jall = j1 + nact * j0;
                    if (jall % mpi__->size() != mpi__->rank()) continue;
                    for (size_t j2 = 0; j2 != nact; ++j2) {
                      for (size_t j3 = 0; j3 != nact; ++j3) {
                        for (size_t j0o = 0; j0o != interm_size; ++j0o) {
                          const double VrsO = VmatAJ->element(j0o, j2 + j3 * nact);
                          const double VrsS = VmatBJ->element(j0o, j2 + j3 * nact);
                          RmatA->element(j0, j1, j3, j2) += QmatA->element(j0o, j0 + j1 * nact) * VrsO + QmatB->element(j0o, j0 + j1 * nact) * VrsS;
                          RmatC->element(j0, j1, j3, j2) += QmatC->element(j0o, j0 + j1 * nact) * VrsS;
                          e2->at(js, is)->element(j0, j1, j3, j2)       += (PmatA->element(j0o, j0 + j1 * nact) * VrsO + PmatB->element(j0o, j0 + j1 * nact) * VrsS);
                          if (j1 == j3) e1->at(js, is)->element(j0, j2) += (PmatA->element(j0o, j0 + j1 * nact) * VrsO + PmatB->element(j0o, j0 + j1 * nact) * VrsS);
                          e2->at(is, js)->element(j1, j3, j2, j0)       += -1.0 * PmatC->element(j0o, j0 + j1 * nact) * VrsS;
                          if (j1 == j3) e1->at(is, js)->element(j2, j0) +=  2.0 * PmatC->element(j0o, j0 + j1 * nact) * VrsS;
                        }
                      }
                    }
                  }
                }
                } else if (mpi__->rank() == 0) {
                  // smith_accel: 9 delta-eliminated contractions replacing the loop nest above
                  // RmatA(j0,j1,j3,j2) += 1 QmatA(j0o,j0,j1) * VmatAJ(j0o,j2,j3)
                  dshift_contract::contract(1.0, dshift_contract::matrix(QmatA->data(), QmatA->ndim(), {4}, {interm_size}, {0, 1}, {nact, nact}), dshift_contract::matrix(VmatAJ->data(), VmatAJ->ndim(), {4}, {interm_size}, {2, 3}, {nact, nact}), dshift_contract::dense(RmatA->data(), {0, 1, 3, 2}, nact));
                  // RmatA(j0,j1,j3,j2) += 1 QmatB(j0o,j0,j1) * VmatBJ(j0o,j2,j3)
                  dshift_contract::contract(1.0, dshift_contract::matrix(QmatB->data(), QmatB->ndim(), {4}, {interm_size}, {0, 1}, {nact, nact}), dshift_contract::matrix(VmatBJ->data(), VmatBJ->ndim(), {4}, {interm_size}, {2, 3}, {nact, nact}), dshift_contract::dense(RmatA->data(), {0, 1, 3, 2}, nact));
                  // RmatC(j0,j1,j3,j2) += 1 QmatC(j0o,j0,j1) * VmatBJ(j0o,j2,j3)
                  dshift_contract::contract(1.0, dshift_contract::matrix(QmatC->data(), QmatC->ndim(), {4}, {interm_size}, {0, 1}, {nact, nact}), dshift_contract::matrix(VmatBJ->data(), VmatBJ->ndim(), {4}, {interm_size}, {2, 3}, {nact, nact}), dshift_contract::dense(RmatC->data(), {0, 1, 3, 2}, nact));
                  if (use_ci) {
                    // e2[js,is](j0,j1,j3,j2) += 1 PmatA(j0o,j0,j1) * VmatAJ(j0o,j2,j3)
                    dshift_contract::contract(1.0, dshift_contract::matrix(PmatA->data(), PmatA->ndim(), {4}, {interm_size}, {0, 1}, {nact, nact}), dshift_contract::matrix(VmatAJ->data(), VmatAJ->ndim(), {4}, {interm_size}, {2, 3}, {nact, nact}), dshift_contract::dense(e2->at(js, is)->data(), {0, 1, 3, 2}, nact));
                    // e2[js,is](j0,j1,j3,j2) += 1 PmatB(j0o,j0,j1) * VmatBJ(j0o,j2,j3)
                    dshift_contract::contract(1.0, dshift_contract::matrix(PmatB->data(), PmatB->ndim(), {4}, {interm_size}, {0, 1}, {nact, nact}), dshift_contract::matrix(VmatBJ->data(), VmatBJ->ndim(), {4}, {interm_size}, {2, 3}, {nact, nact}), dshift_contract::dense(e2->at(js, is)->data(), {0, 1, 3, 2}, nact));
                    // e1[js,is](j0,j2) += 1 PmatA(j0o,j0,j1) * VmatAJ(j0o,j2,j1)
                    dshift_contract::contract(1.0, dshift_contract::matrix(PmatA->data(), PmatA->ndim(), {3}, {interm_size}, {0, 1}, {nact, nact}), dshift_contract::matrix(VmatAJ->data(), VmatAJ->ndim(), {3}, {interm_size}, {2, 1}, {nact, nact}), dshift_contract::dense(e1->at(js, is)->data(), {0, 2}, nact));
                    // e1[js,is](j0,j2) += 1 PmatB(j0o,j0,j1) * VmatBJ(j0o,j2,j1)
                    dshift_contract::contract(1.0, dshift_contract::matrix(PmatB->data(), PmatB->ndim(), {3}, {interm_size}, {0, 1}, {nact, nact}), dshift_contract::matrix(VmatBJ->data(), VmatBJ->ndim(), {3}, {interm_size}, {2, 1}, {nact, nact}), dshift_contract::dense(e1->at(js, is)->data(), {0, 2}, nact));
                    // e2[is,js](j1,j3,j2,j0) += -1 PmatC(j0o,j0,j1) * VmatBJ(j0o,j2,j3)
                    dshift_contract::contract(-1.0, dshift_contract::matrix(PmatC->data(), PmatC->ndim(), {4}, {interm_size}, {0, 1}, {nact, nact}), dshift_contract::matrix(VmatBJ->data(), VmatBJ->ndim(), {4}, {interm_size}, {2, 3}, {nact, nact}), dshift_contract::dense(e2->at(is, js)->data(), {1, 3, 2, 0}, nact));
                    // e1[is,js](j2,j0) += 2 PmatC(j0o,j0,j1) * VmatBJ(j0o,j2,j1)
                    dshift_contract::contract(2.0, dshift_contract::matrix(PmatC->data(), PmatC->ndim(), {3}, {interm_size}, {0, 1}, {nact, nact}), dshift_contract::matrix(VmatBJ->data(), VmatBJ->ndim(), {3}, {interm_size}, {2, 1}, {nact, nact}), dshift_contract::dense(e1->at(is, js)->data(), {2, 0}, nact));
                  }
                }
              } else {
                // U=2A-B gives K_A=(U_I^T H U_J - B_I^T H B_J)/2, K_C=B_I^T H B_J.
                const size_t pairs = nact*nact, ranks = mpi__->size(), rank = mpi__->rank();
                const size_t count = pairs / ranks + (rank < pairs % ranks);
                const size_t first = rank * (pairs / ranks) + std::min(rank, pairs % ranks);
                if (interm_size && count) {
                  const auto vi = t_orthogonal_->shalf(iext, is);
                  const auto vj = t_orthogonal_->shalf(iext, js);
                  const int m = vi.ndim(), p = pairs, cols = count;
                  assert(vj.ndim() == m && vi.mdim() == 2*p && vj.mdim() == 2*p);
                  const double* const ai = vi.data();
                  const double* const bi = ai + pairs*interm_size;
                  const double* const bj = vj.data() + (pairs+first)*interm_size;
                  std::vector<double> ui(pairs*interm_size), other;
                  for (size_t i = 0; i != ui.size(); ++i)
                    ui[i] = 2.0 * ai[i] - bi[i];
                  const double* uj = ui.data() + first*interm_size;
                  if (is != js) {
                    const double* const aj = vj.data() + first*interm_size;
                    other.resize(count*interm_size);
                    for (size_t i = 0; i != other.size(); ++i)
                      other[i] = 2.0 * aj[i] - bj[i];
                    uj = other.data();
                  }
                  std::vector<double> tmp(count*interm_size), uprod(count*pairs), bprod(count*pairs);
                  auto project = [&](const double* h) {
                    dgemm_("N", "N", m, cols, m, 1.0, h, m, uj, m, 0.0, tmp.data(), m);
                    dgemm_("T", "N", p, cols, m, 1.0, ui.data(), m, tmp.data(), m, 0.0, uprod.data(), p);
                    dgemm_("N", "N", m, cols, m, 1.0, h, m, bj, m, 0.0, tmp.data(), m);
                    dgemm_("T", "N", p, cols, m, 1.0, bi, m, tmp.data(), m, 0.0, bprod.data(), p);
                  };
                  project(smallz->data());
                  for (size_t q = 0; q != count; ++q) {
                    const size_t k = (first+q) % nact, l = (first+q) / nact;
                    for (size_t j = 0; j != nact; ++j)
                      for (size_t i = 0; i != nact; ++i) {
                        const size_t index = i + nact*j + pairs*q;
                        RmatA->element(i,j,l,k) = 0.5 * (uprod[index] - bprod[index]);
                        RmatC->element(i,j,l,k) = bprod[index];
                      }
                  }
                  if (use_ci) {
                    if (use_fast_dshift) {
                      project(largeq->data());
                    } else {
                      const Matrix weight = -2.0 * (*largex) + (*largeq);
                      project(weight.data());
                    }
                    auto& e2ji = *e2->at(js,is);
                    auto& e2ij = *e2->at(is,js);
                    auto& e1ji = *e1->at(js,is);
                    auto& e1ij = *e1->at(is,js);
                    for (size_t q = 0; q != count; ++q) {
                      const size_t k = (first+q) % nact, l = (first+q) / nact;
                      for (size_t j = 0; j != nact; ++j)
                        for (size_t i = 0; i != nact; ++i) {
                          const size_t index = i + nact*j + pairs*q;
                          const double c = bprod[index], a = 0.5 * (uprod[index] - c);
                          e2ji.element(i,j,l,k) += a;
                          e2ij.element(j,l,k,i) -= c;
                          if (j == l) {
                            e1ji.element(i,k) += a;
                            e1ij.element(k,i) += 2.0 * c;
                          }
                        }
                    }
                  }
                }
              }
              RmatA->allreduce();
              RmatC->allreduce();
              // (3) form d^{(2)}_{rs} and e3
              if (legacy) {
              for (size_t j4 = 0; j4 != nact; ++j4)
                for (size_t j1 = 0; j1 != nact; ++j1) {
                  const int jall = j1 + nact * j4;
                  if (jall % mpi__->size() != mpi__->rank()) continue;
                  for (size_t j5 = 0; j5 != nact; ++j5)
                    for (size_t j0 = 0; j0 != nact; ++j0)
                      for (size_t j2 = 0; j2 != nact; ++j2) {
                        const size_t j2i = j2 + nclo;
                        for (size_t j3 = 0; j3 != nact; ++j3) {
                          const size_t j3i = j3 + nclo;
                          dshift->element(j2i, j3i) += RmatA->element(j0, j1, j4, j5) * rdm3->element(j0, j1, j4, j5, j2, j3);
                          if (j3 == j4)             dshift->element(j2i, j3i) += RmatA->element(j0, j1, j4, j5) * rdm2->element(j0, j1, j2, j5);
                          if (j1 == j2)             dshift->element(j2i, j3i) += RmatA->element(j0, j1, j4, j5) * rdm2->element(j0, j3, j4, j5);
                          if (j1 == j2 && j3 == j4) dshift->element(j2i, j3i) += RmatA->element(j0, j1, j4, j5) * rdm1->element(j0, j5);
                          if (j1 == j4)             dshift->element(j2i, j3i) += RmatA->element(j0, j1, j4, j5) * rdm2->element(j2, j3, j0, j5);
                          dshift->element(j2i, j3i) -= RmatC->element(j0, j1, j4, j5) * rdm3c->element(j1, j4, j5, j0, j2, j3);
                          if (j3 == j1)             dshift->element(j2i, j3i) += -1.0 * RmatC->element(j0, j1, j4, j5) * rdm2c->element(j2, j4, j5, j0);
                          if (j4 == j2)             dshift->element(j2i, j3i) += -1.0 * RmatC->element(j0, j1, j4, j5) * rdm2c->element(j1, j3, j5, j0);
                          if (j3 == j1 && j4 == j2) dshift->element(j2i, j3i) +=  2.0 * RmatC->element(j0, j1, j4, j5) * rdm1c->element(j5, j0);
                          if (j4 == j1)             dshift->element(j2i, j3i) +=  2.0 * RmatC->element(j0, j1, j4, j5) * rdm2c->element(j2, j3, j5, j0);
                          e3->at(js,is)->element(j0, j1, j4, j5, j2, j3) += 2.0 * RmatA->element(j0, j1, j4, j5) * fockact_->element(j2, j3);
                          if (j3 == j4)             e2->at(js,is)->element(j0, j1, j2, j5) += 2.0 * RmatA->element(j0, j1, j4, j5) * fockact_->element(j2, j3);
                          if (j1 == j2)             e2->at(js,is)->element(j0, j3, j4, j5) += 2.0 * RmatA->element(j0, j1, j4, j5) * fockact_->element(j2, j3);
                          if (j1 == j2 && j3 == j4) e1->at(js,is)->element(j0, j5)         += 2.0 * RmatA->element(j0, j1, j4, j5) * fockact_->element(j2, j3);
                          if (j1 == j4)             e2->at(js,is)->element(j2, j3, j0, j5) += 2.0 * RmatA->element(j0, j1, j4, j5) * fockact_->element(j2, j3);
                          e3->at(is,js)->element(j1, j4, j5, j0, j2, j3) -= 2.0 * RmatC->element(j0, j1, j4, j5) * fockact_->element(j2, j3);
                          if (j3 == j1)             e2->at(is,js)->element(j2, j4, j5, j0) += 2.0 * -1.0 * RmatC->element(j0, j1, j4, j5) * fockact_->element(j2, j3);
                          if (j4 == j2)             e2->at(is,js)->element(j1, j3, j5, j0) += 2.0 * -1.0 * RmatC->element(j0, j1, j4, j5) * fockact_->element(j2, j3);
                          if (j3 == j1 && j4 == j2) e1->at(is,js)->element(j5, j0)         += 2.0 *  2.0 * RmatC->element(j0, j1, j4, j5) * fockact_->element(j2, j3);
                          if (j4 == j1)             e2->at(is,js)->element(j2, j3, j5, j0) += 2.0 *  2.0 * RmatC->element(j0, j1, j4, j5) * fockact_->element(j2, j3);
                        }
                      }
                }
              } else if (mpi__->rank() == 0) {
                // smith_accel: 20 delta-eliminated contractions replacing the loop nest above
                // dshift(j2,j3) += 1 RmatA(j0,j1,j4,j5) * rdm3(j0,j1,j4,j5,j2,j3)
                dshift_contract::contract(1.0, dshift_contract::dense(RmatA->data(), {3, 1, 0, 2}, nact), dshift_contract::dense(rdm3->data(), {3, 1, 0, 2, 4, 5}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {4}, {nact}, {5}, {nact}));
                // dshift(j2,j4) += 1 RmatA(j0,j1,j4,j5) * rdm2(j0,j1,j2,j5)
                dshift_contract::contract(1.0, dshift_contract::dense(RmatA->data(), {3, 1, 0, 2}, nact), dshift_contract::dense(rdm2->data(), {3, 1, 4, 2}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {4}, {nact}, {0}, {nact}));
                // dshift(j1,j3) += 1 RmatA(j0,j1,j4,j5) * rdm2(j0,j3,j4,j5)
                dshift_contract::contract(1.0, dshift_contract::dense(RmatA->data(), {3, 1, 0, 2}, nact), dshift_contract::dense(rdm2->data(), {3, 4, 0, 2}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {1}, {nact}, {4}, {nact}));
                // dshift(j1,j4) += 1 RmatA(j0,j1,j4,j5) * rdm1(j0,j5)
                dshift_contract::contract(1.0, dshift_contract::dense(RmatA->data(), {3, 1, 0, 2}, nact), dshift_contract::dense(rdm1->data(), {3, 2}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {1}, {nact}, {0}, {nact}));
                // dshift(j2,j3) += 1 RmatA(j0,j4,j4,j5) * rdm2(j2,j3,j0,j5)
                dshift_contract::contract(1.0, dshift_contract::dense(RmatA->data(), {2, 0, 0, 1}, nact), dshift_contract::dense(rdm2->data(), {3, 4, 2, 1}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {3}, {nact}, {4}, {nact}));
                // dshift(j2,j3) += -1 RmatC(j0,j1,j4,j5) * rdm3c(j1,j4,j5,j0,j2,j3)
                dshift_contract::contract(-1.0, dshift_contract::dense(RmatC->data(), {3, 1, 0, 2}, nact), dshift_contract::dense(rdm3c->data(), {1, 0, 2, 3, 4, 5}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {4}, {nact}, {5}, {nact}));
                // dshift(j2,j1) += -1 RmatC(j0,j1,j4,j5) * rdm2c(j2,j4,j5,j0)
                dshift_contract::contract(-1.0, dshift_contract::dense(RmatC->data(), {3, 1, 0, 2}, nact), dshift_contract::dense(rdm2c->data(), {4, 0, 2, 3}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {4}, {nact}, {1}, {nact}));
                // dshift(j4,j3) += -1 RmatC(j0,j1,j4,j5) * rdm2c(j1,j3,j5,j0)
                dshift_contract::contract(-1.0, dshift_contract::dense(RmatC->data(), {3, 1, 0, 2}, nact), dshift_contract::dense(rdm2c->data(), {1, 4, 2, 3}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {0}, {nact}, {4}, {nact}));
                // dshift(j4,j1) += 2 RmatC(j0,j1,j4,j5) * rdm1c(j5,j0)
                dshift_contract::contract(2.0, dshift_contract::dense(RmatC->data(), {3, 1, 0, 2}, nact), dshift_contract::dense(rdm1c->data(), {2, 3}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {0}, {nact}, {1}, {nact}));
                // dshift(j2,j3) += 2 RmatC(j0,j4,j4,j5) * rdm2c(j2,j3,j5,j0)
                dshift_contract::contract(2.0, dshift_contract::dense(RmatC->data(), {2, 0, 0, 1}, nact), dshift_contract::dense(rdm2c->data(), {3, 4, 1, 2}, nact), dshift_contract::matrix(dshift->element_ptr(nclo, nclo), dshift->ndim(), {3}, {nact}, {4}, {nact}));
                if (use_ci) {
                // e3[js,is](j0,j1,j4,j5,j2,j3) += 2 RmatA(j0,j1,j4,j5) * fockact_(j2,j3)
                dshift_contract::contract(2.0, dshift_contract::dense(RmatA->data(), {3, 1, 0, 2}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {4}, {nact}, {5}, {nact}), dshift_contract::dense(e3->at(js, is)->data(), {3, 1, 0, 2, 4, 5}, nact));
                // e2[js,is](j0,j1,j2,j5) += 2 RmatA(j0,j1,j4,j5) * fockact_(j2,j4)
                dshift_contract::contract(2.0, dshift_contract::dense(RmatA->data(), {3, 1, 0, 2}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {4}, {nact}, {0}, {nact}), dshift_contract::dense(e2->at(js, is)->data(), {3, 1, 4, 2}, nact));
                // e2[js,is](j0,j3,j4,j5) += 2 RmatA(j0,j1,j4,j5) * fockact_(j1,j3)
                dshift_contract::contract(2.0, dshift_contract::dense(RmatA->data(), {3, 1, 0, 2}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {1}, {nact}, {4}, {nact}), dshift_contract::dense(e2->at(js, is)->data(), {3, 4, 0, 2}, nact));
                // e1[js,is](j0,j5) += 2 RmatA(j0,j1,j4,j5) * fockact_(j1,j4)
                dshift_contract::contract(2.0, dshift_contract::dense(RmatA->data(), {3, 1, 0, 2}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {1}, {nact}, {0}, {nact}), dshift_contract::dense(e1->at(js, is)->data(), {3, 2}, nact));
                // e2[js,is](j2,j3,j0,j5) += 2 RmatA(j0,j4,j4,j5) * fockact_(j2,j3)
                dshift_contract::contract(2.0, dshift_contract::dense(RmatA->data(), {2, 0, 0, 1}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {3}, {nact}, {4}, {nact}), dshift_contract::dense(e2->at(js, is)->data(), {3, 4, 2, 1}, nact));
                // e3[is,js](j1,j4,j5,j0,j2,j3) += -2 RmatC(j0,j1,j4,j5) * fockact_(j2,j3)
                dshift_contract::contract(-2.0, dshift_contract::dense(RmatC->data(), {3, 1, 0, 2}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {4}, {nact}, {5}, {nact}), dshift_contract::dense(e3->at(is, js)->data(), {1, 0, 2, 3, 4, 5}, nact));
                // e2[is,js](j2,j4,j5,j0) += -2 RmatC(j0,j1,j4,j5) * fockact_(j2,j1)
                dshift_contract::contract(-2.0, dshift_contract::dense(RmatC->data(), {3, 1, 0, 2}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {4}, {nact}, {1}, {nact}), dshift_contract::dense(e2->at(is, js)->data(), {4, 0, 2, 3}, nact));
                // e2[is,js](j1,j3,j5,j0) += -2 RmatC(j0,j1,j4,j5) * fockact_(j4,j3)
                dshift_contract::contract(-2.0, dshift_contract::dense(RmatC->data(), {3, 1, 0, 2}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {0}, {nact}, {4}, {nact}), dshift_contract::dense(e2->at(is, js)->data(), {1, 4, 2, 3}, nact));
                // e1[is,js](j5,j0) += 4 RmatC(j0,j1,j4,j5) * fockact_(j4,j1)
                dshift_contract::contract(4.0, dshift_contract::dense(RmatC->data(), {3, 1, 0, 2}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {0}, {nact}, {1}, {nact}), dshift_contract::dense(e1->at(is, js)->data(), {2, 3}, nact));
                // e2[is,js](j2,j3,j5,j0) += 4 RmatC(j0,j4,j4,j5) * fockact_(j2,j3)
                dshift_contract::contract(4.0, dshift_contract::dense(RmatC->data(), {2, 0, 0, 1}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {3}, {nact}, {4}, {nact}), dshift_contract::dense(e2->at(is, js)->data(), {3, 4, 1, 2}, nact));
                }
              }
            }
          }
        }
        timer.tick_print("dshift airs");
        break;
      case Excitations::arst:
        if (fused_simple1) {
          if (nact > 0) {
            const size_t nact2 = nact * nact;
            const size_t nact3 = nact2 * nact;
            const size_t nact6 = nact3 * nact3;
            const size_t k_ext = t_orthogonal_->virt().size();
            vector<const Tensor_<double>*> t_v(nstates), l_v(nstates), dp_v(nstates, nullptr);
            vector<vector<double>> phi_v(nstates);
            vector<RDM<2>*> e2_v(nstates, nullptr);
            vector<RDM<3>*> e3_v(nstates, nullptr), e4_v(nstates, nullptr);
            size_t max_nint = 0;
            for (int is = 0; is < nstates; ++is) {
              t_v[is] = t_orthogonal_->data(is)->at(iext).get();
              l_v[is] = l_orthogonal_->data(is)->at(iext).get();
              if (!use_dview) dp_v[is] = t_orthogonal_->denom(is)->at(iext).get();
              phi_v[is] = make_phi_vec(iext, is);
              max_nint = std::max(max_nint, phi_v[is].size());
              if (use_ci) {
                e2_v[is] = e2->at(is, is).get();
                e3_v[is] = e3->at(is, is).get();
              }
              e4_v[is] = e4->at(is, is).get();
            }

            const size_t rdm_pair_bytes =
                (nact2 + nact2 * nact2 + nact6 + (!direct4_weights ? nact6 * nact2 : 0)) * sizeof(double);
            const size_t fact_bytes = (4ull * max_nint * k_ext + 4ull * k_ext * nact3) * sizeof(double);
            const size_t dense_bytes = (2ull * max_nint * max_nint + max_nint * nact3) * sizeof(double);
            const size_t nmo = dshift->ndim();
            const size_t wbytes =
                2ull * nact6 * sizeof(double) + std::max(fact_bytes, dense_bytes) +
                nmo * nmo * sizeof(double) + (!cache_feed_rdm ? rdm_pair_bytes : 0ull) +
                4ull * 1024ull * 1024ull;
            const size_t extra_reserved =
                (cache_feed_rdm ? static_cast<size_t>(nstates) * rdm_pair_bytes : 0ull) +
                static_cast<size_t>(nstates) * nmo * nmo * sizeof(double);

            int outer_arst = 1, inner_arst = ::bagel::thread_budget::worker_threads();
            if (state_par_dshift) {
              const size_t budget_bytes = ::bagel::smith_opt::state_memory_budget_bytes(
                  opt_cfg, ::bagel::smith_opt::StateMemoryPhase::DShift, wbytes, extra_reserved);
              const auto sched = ::bagel::thread_budget::choose_state_schedule(
                  static_cast<int>(nstates), ::bagel::thread_budget::total_threads(), wbytes, budget_bytes,
                  opt_cfg.state_teams, opt_cfg.state_inner_threads);
              outer_arst = sched.outer_teams;
              inner_arst = sched.inner_threads;
            }

            vector<FedRdms> rdm_st;
            if (cache_feed_rdm) {
              rdm_st.resize(nstates);
              for (int is = 0; is < nstates; ++is)
                rdm_st[is] = feed_rdm_cached(is, is, direct4_weights == nullptr);
            }

            auto run_arst_fused_state = [&](const int is, Matrix& dshift_out, Simple1StateScratch& ws,
                                            vector<double>& rmat_buf) {
              FedRdms rdms;
              if (cache_feed_rdm) {
                rdms = rdm_st[is];
              } else {
                gather_shift_rdms(rdms, nact, is, is, direct4_weights == nullptr,
                                  rdm1all_, rdm2all_, rdm3all_, rdm4all_);
              }
              shared_ptr<RDM<1>> rdm1;
              shared_ptr<RDM<2>> rdm2;
              shared_ptr<RDM<3>> rdm3;
              shared_ptr<RDM<4>> rdm4;
              tie(rdm1, rdm2, rdm3, rdm4) = rdms;
              const size_t dataindex = iext + static_cast<size_t>(is) * Excitations::total;
              const MatView Vmat = t_orthogonal_->shalf(iext, is);
              const int nth = ::bagel::thread_budget::worker_threads();
              eval_simple1_projected_zw(
                  *t_v[is], *l_v[is], dp_v[is], dview.get(), is, iext,
                  t_orthogonal_->interm(dataindex), t_orthogonal_->virt(),
                  -1.0, ncore, shift2, Vmat, phi_v[is].data(), use_ci,
                  dshift_out, nimag[is], ws,
                  [&](const double* mz_ptr) {
                    scatter_arst_rmat(mz_ptr, nact, rmat_buf.data(), nth);
                    contract_arst_stage3(
                        nact, rmat_buf.data(),
                        rdm1.get(), rdm2.get(), rdm3.get(), rdm4.get(),
                        *fockact_, direct4_weights == nullptr, use_ci,
                        dshift_out.element_ptr(nclo, nclo), dshift_out.ndim(),
                        use_ci ? e2_v[is]->data() : nullptr,
                        use_ci ? e3_v[is]->data() : nullptr,
                        e4_v[is]->data(), nth);
                  },
                  [&](const double* mw_ptr) {
                    scatter_arst_ci(mw_ptr, nact, e3_v[is]->data(), e2_v[is]->data(), nth);
                  });
            };

            if (outer_arst > 1) {
              vector<Matrix> loc_dshift;
              loc_dshift.reserve(nstates);
              for (int s = 0; s < nstates; ++s)
                loc_dshift.emplace_back(nmo, nmo, true);
              ::bagel::thread_budget::ScopedNestedBudget nested(outer_arst, inner_arst);
              ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
              #pragma omp parallel num_threads(outer_arst) proc_bind(spread)
#endif
              {
                ::bagel::thread_budget::ScopedWorkerBudget wb(inner_arst);
                Simple1StateScratch ws;
                vector<double> rmat_buf;
                exc.run([&]() { rmat_buf.resize(nact6); });
#ifdef _OPENMP
                #pragma omp for schedule(dynamic, 1)
#endif
                for (int is = 0; is < nstates; ++is) {
                  if (exc.has_exception()) continue;
                  exc.run([&]() { run_arst_fused_state(is, loc_dshift[is], ws, rmat_buf); });
                }
              }
              exc.rethrow_if_any();
              for (int s = 0; s < nstates; ++s)
                *dshift += loc_dshift[s];
            } else {
              Simple1StateScratch ws;
              vector<double> rmat_buf(nact6);
              for (int is = 0; is < nstates; ++is)
                run_arst_fused_state(is, *dshift, ws, rmat_buf);
            }
          }
        } else {
        if (use_fast_dshift && state_par_dshift) {
          vector<const Tensor_<double>*> t_v(nstates), l_v(nstates), dp_v(nstates, nullptr);
          vector<Matrix*> sz_v(nstates), lq_v(nstates, nullptr);
          vector<vector<double>> phi_v(nstates);
          size_t max_nint = 0;
          for (int st = 0; st < nstates; ++st) {
            t_v[st] = t_orthogonal_->data(st)->at(iext).get();
            l_v[st] = l_orthogonal_->data(st)->at(iext).get();
            if (!use_dview) dp_v[st] = t_orthogonal_->denom(st)->at(iext).get();
            sz_v[st] = smallzall->at(st).get();
            if (use_ci) lq_v[st] = largeqall->at(st).get();
            phi_v[st] = make_phi_vec(iext, st);
            max_nint = std::max(max_nint, phi_v[st].size());
          }
          run_stage1_par(4ull * max_nint * max_nint * sizeof(double), [&](int st, Matrix& dshift_out) {
            const size_t dataindex = iext + static_cast<size_t>(st) * Excitations::total;
            fast_dshift_simple1_alg(*t_v[st], *l_v[st], dp_v[st], dview.get(), st, iext,
                                    t_orthogonal_->interm(dataindex), t_orthogonal_->virt(),
                                    -1.0, ncore, shift2, phi_v[st].data(), use_ci,
                                    dshift_out, *sz_v[st], lq_v[st], nimag[st]);
          });
        } else {
        for (int istate = 0; istate != nstates; ++istate) { // state of T
          const shared_ptr<Tensor_<double>> l = l_orthogonal_->data(istate)->at(iext);
          const shared_ptr<Tensor_<double>> t = t_orthogonal_->data(istate)->at(iext);

          const size_t dataindex = info_->sssr() ? iext + istate * Excitations::total : iext;
          shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(istate) : smallzall->at(0);
          Matrix* largeq_ptr = (use_fast_dshift && !use_ci) ? nullptr : (info_->sssr() ? largeqall->at(istate).get() : largeqall->at(0).get());

          if (use_fast_dshift) {
            const Tensor_<double>* dp_raw = use_dview ? nullptr : t_orthogonal_->denom(istate)->at(iext).get();
            const vector<double> phi_vec = make_phi_vec(iext, info_->sssr() ? istate : 0);
            fast_dshift_simple1_alg(*t, *l, dp_raw, dview.get(), istate, iext,
                                    t_orthogonal_->interm(dataindex), t_orthogonal_->virt(),
                                    -1.0, ncore, shift2, phi_vec.data(), use_ci,
                                    *dshift, *smallz, largeq_ptr, nimag[istate]);
            continue;
          }
          shared_ptr<Matrix> largey = info_->sssr() ? largeyall->at(istate) : largeyall->at(0);
          shared_ptr<Matrix> largeq = info_->sssr() ? largeqall->at(istate) : largeqall->at(0);
          const shared_ptr<Tensor_<double>> d = t_orthogonal_->denom(istate)->at(iext);

          // smith_accel: amplitude-pair terms as dgemm over all intermediate tiles (pair block below kept for legacy mode)
          if (!legacy && mpi__->rank() == 0)
            dshift_contract::amplitude_pair_terms(*t, *l, *d, t_orthogonal_->interm(dataindex), shift2, *largey, *largeq, false, {t_orthogonal_->virt()});
          for (auto& i0 : t_orthogonal_->virt())
            for (auto& i0o : t_orthogonal_->interm(dataindex)) {
              if (!t->is_local(i0o, i0)) continue;
              const unique_ptr<double[]> amplitude = t->get_block(i0o, i0);
              const unique_ptr<double[]> lambda    = l->get_block(i0o, i0);
              const unique_ptr<double[]> denom     = d->get_block(i0o, i0);
              for (size_t j0 = i0.offset(), jall = 0; j0 != i0.offset()+i0.size(); ++j0) {
                const size_t j0i = j0 - ncore;
                for (size_t j0o = i0o.offset(); j0o != i0o.offset()+i0o.size(); ++j0o, ++jall) {
                  const double Lambda = shift2 * lambda[jall] * amplitude[jall];
                  dshift->element(j0i, j0i) -= Lambda;
                  smallz->element(j0o, j0o) -= Lambda;
                  nimag[istate] -= Lambda;
                }
              }
              if (legacy) {
              for (auto& i1o : t_orthogonal_->interm(dataindex)) {
                const unique_ptr<double[]> amplitudek = t->get_block(i1o, i0);
                const unique_ptr<double[]> lambdak    = l->get_block(i1o, i0);
                const unique_ptr<double[]> denomk     = d->get_block(i1o, i0);
                for (size_t j0 = i0.offset(), jall = 0; j0 != i0.offset()+i0.size(); ++j0) {
                  for (size_t j0o = i0o.offset(); j0o != i0o.offset()+i0o.size(); ++j0o, ++jall) {
                    for (size_t j1o = i1o.offset(); j1o != i1o.offset()+i1o.size(); ++j1o) {
                      const size_t kall = j1o - i1o.offset() + i1o.size() * (j0 - i0.offset());
                      const double lt = lambda[jall] * amplitudek[kall] * shift2 * denom[jall];
                      const double tl = amplitude[jall] * lambdak[kall] * shift2 * denomk[kall];
                      largey->element(j0o, j1o) += lambda[jall] * amplitudek[kall] * shift2 * (denom[jall] - denomk[kall]);
                      largeq->element(j0o, j1o) += (lt + tl);
                    }
                  }
                }
              }
              }
            }
        }
        }
        finalize_sector_zw(iext);
        {
        vector<FedRdms> rdm_st;
        vector<Matrix*> sz_v, lx_v, lq_v;
        vector<RDM<2>*> e2_v;
        vector<RDM<3>*> e3_v, e4_v;
        vector<Matrix> loc_dshift;
        int outer_arst = 1, inner_arst = 1;
        if (state_par_dshift && cache_feed_rdm) {
          const size_t nact6 = nact * nact * nact * nact * nact * nact;
          const size_t wbytes = 3ull * nact6 * sizeof(double) + 4ull * 1024ull * 1024ull;
          const size_t extra_reserved = static_cast<size_t>(nstates) * dshift->ndim() * dshift->mdim() * sizeof(double);
          const size_t budget_bytes = ::bagel::smith_opt::state_memory_budget_bytes(
              opt_cfg, ::bagel::smith_opt::StateMemoryPhase::DShift, wbytes, extra_reserved);
          const auto sched = ::bagel::thread_budget::choose_state_schedule(
              static_cast<int>(nstates), ::bagel::thread_budget::total_threads(), wbytes, budget_bytes,
              opt_cfg.state_teams, opt_cfg.state_inner_threads);
          outer_arst = sched.outer_teams;
          inner_arst = sched.inner_threads;
          if (outer_arst > 1) {
            rdm_st.resize(nstates);
            sz_v.resize(nstates, nullptr); lx_v.resize(nstates, nullptr); lq_v.resize(nstates, nullptr);
            e2_v.resize(nstates, nullptr); e3_v.resize(nstates, nullptr); e4_v.resize(nstates, nullptr);
            for (int is = 0; is < nstates; ++is) {
              rdm_st[is] = feed_rdm_cached(is, is, direct4_weights == nullptr);
              sz_v[is] = smallzall->at(is).get();
              if (!use_fast_dshift) lx_v[is] = largexall->at(is).get();
              if (!use_fast_dshift || use_ci) lq_v[is] = largeqall->at(is).get();
              if (use_ci) {
                e2_v[is] = e2->at(is, is).get();
                e3_v[is] = e3->at(is, is).get();
              }
              e4_v[is] = e4->at(is, is).get();
            }
            loc_dshift.reserve(nstates);
            for (int s = 0; s < nstates; ++s)
              loc_dshift.emplace_back(dshift->ndim(), dshift->mdim(), true);
          }
        }
        auto run_arst_pair = [&](const size_t is, const size_t js, Matrix& dshift_out,
                                 const Matrix& smallz_ref, const Matrix* largex_ptr, const Matrix* largeq_ptr,
                                 const FedRdms& rdms, RDM<2>* e2_ptr, RDM<3>* e3_ptr, RDM<3>* e4_ptr) {
            const size_t interm_size = t_orthogonal_->shalf(iext, is).ndim();
            shared_ptr<RDM<1>> rdm1;
            shared_ptr<RDM<2>> rdm2;
            shared_ptr<RDM<3>> rdm3;
            shared_ptr<RDM<4>> rdm4;
            tie(rdm1, rdm2, rdm3, rdm4) = rdms;
            {
              MatView VmatI = t_orthogonal_->shalf(iext, is);
              MatView VmatJ = t_orthogonal_->shalf(iext, js);
              auto Qmat = make_shared<Matrix>(smallz_ref % VmatI);
              shared_ptr<Matrix> Pmat = use_ci
                  ? make_shared<Matrix>((use_fast_dshift ? (*largeq_ptr) : (-2.0 * (*largex_ptr) + (*largeq_ptr))) % VmatI)
                  : nullptr;
              auto Rmat = make_shared<RDM<3>>(nact);
              if (legacy) {
              for (size_t j0 = 0; j0 != nact; ++j0) {
                for (size_t j1 = 0; j1 != nact; ++j1) {
                  const int jall = j1 + nact * j0;
                  if (jall % mpi__->size() != mpi__->rank()) continue;
                  for (size_t j2 = 0; j2 != nact; ++j2) {
                    for (size_t j3 = 0; j3 != nact; ++j3) {
                      for (size_t j4 = 0; j4 != nact; ++j4) {
                        for (size_t j5 = 0; j5 != nact; ++j5) {
                          for (size_t j0o = 0; j0o != interm_size; ++j0o) {
                            const double VrstO = VmatJ.element(j0o, j3 + nact * (j4 + nact * j5));
                            Rmat->element(j1, j2, j5, j4, j0, j3) += Qmat->element(j0o, j0 + nact * (j1 + nact * j2)) * VrstO;
                            e3_ptr->element(j0, j1, j5, j4, j2, j3) += Pmat->element(j0o, j2 + nact * (j0 + nact * j1)) * VrstO;
                            if (j1 == j5) e2_ptr->element(j0, j4, j2, j3) += Pmat->element(j0o, j2 + nact * (j0 + nact * j1)) * VrstO;
                          }
                        }
                      }
                    }
                  }
                }
              }
              } else if (!::bagel::smith_opt::active_config().dshift_disable_trace) {
                // Reuse each (h,abc)^T (h,def) panel for every matching density and partial trace.
                // Each MPI rank contributes distinct column panels to the existing output allreduces.
                if (nact && interm_size && static_cast<size_t>(mpi__->rank()) < nact) {
                  const int rows = nact * nact * nact, cols = nact * nact, k = interm_size;
                  const double one = 1.0, zero = 0.0;
                  std::vector<double> product(static_cast<size_t>(rows) * cols);
                  double* const out_Rmat = Rmat->data();
                  double* const out_e3_js_is = use_ci ? e3_ptr->data() : nullptr;
                  double* const out_e2_js_is = use_ci ? e2_ptr->data() : nullptr;
                  const int inner_nth = ::bagel::thread_budget::worker_threads();
                  for (size_t panel = mpi__->rank(); panel < nact; panel += mpi__->size()) {
                    {
                      const int lda = Qmat->ndim(), ldb = VmatJ.ndim();
                      dgemm_("T", "N", &rows, &cols, &k, &one, Qmat->data(), &lda,
                             VmatJ.data() + panel * cols * ldb, &ldb, &zero, product.data(), &rows);
                      #pragma omp parallel num_threads(inner_nth) proc_bind(close) if (inner_nth > 1 && product.size() >= dshift_contract::ParallelThreshold)
                      {
                        #pragma omp for collapse(2) schedule(static)
                        for (size_t j3 = 0; j3 < nact; ++j3)
                          for (size_t j0 = 0; j0 < nact; ++j0)
                            for (size_t j4 = 0; j4 < nact; ++j4)
                              for (size_t j2 = 0; j2 < nact; ++j2)
                                for (size_t j1 = 0; j1 < nact; ++j1) {
                                  out_Rmat[j1 + nact * (j2 + nact * (panel + nact * (j4 + nact * (j0 + nact * j3))))] += product[j0 + nact * (j1 + nact * (j2 + nact * (j3 + nact * j4)))];
                                }
                      }
                    }
                    if (use_ci) {
                      const int lda = Pmat->ndim(), ldb = VmatJ.ndim();
                      dgemm_("T", "N", &rows, &cols, &k, &one, Pmat->data(), &lda,
                             VmatJ.data() + panel * cols * ldb, &ldb, &zero, product.data(), &rows);
                      #pragma omp parallel num_threads(inner_nth) proc_bind(close) if (inner_nth > 1 && product.size() >= dshift_contract::ParallelThreshold)
                      {
                        #pragma omp for collapse(2) schedule(static)
                        for (size_t j3 = 0; j3 < nact; ++j3)
                          for (size_t j2 = 0; j2 < nact; ++j2)
                            for (size_t j4 = 0; j4 < nact; ++j4)
                              for (size_t j1 = 0; j1 < nact; ++j1)
                                for (size_t j0 = 0; j0 < nact; ++j0) {
                                  out_e3_js_is[j0 + nact * (j1 + nact * (panel + nact * (j4 + nact * (j2 + nact * j3))))] += product[j2 + nact * (j0 + nact * (j1 + nact * (j3 + nact * j4)))];
                                }
                        #pragma omp for collapse(2) schedule(static)
                        for (size_t j3 = 0; j3 < nact; ++j3)
                          for (size_t j2 = 0; j2 < nact; ++j2)
                            for (size_t j4 = 0; j4 < nact; ++j4)
                              for (size_t j0 = 0; j0 < nact; ++j0) {
                                out_e2_js_is[j0 + nact * (j4 + nact * (j2 + nact * j3))] += product[j2 + nact * (j0 + nact * (panel + nact * (j3 + nact * j4)))];
                              }
                      }
                    }
                  }
                }
              } else if (mpi__->rank() == 0) {
                // smith_accel: 3 delta-eliminated contractions replacing the loop nest above
                // Rmat(j1,j2,j5,j4,j0,j3) += 1 Qmat(j0o,j0,j1,j2) * VmatJ(j0o,j3,j4,j5)
                dshift_contract::contract(1.0, dshift_contract::matrix(Qmat->data(), Qmat->ndim(), {6}, {interm_size}, {0, 1, 2}, {nact, nact, nact}), dshift_contract::matrix(VmatJ.data(), VmatJ.ndim(), {6}, {interm_size}, {3, 4, 5}, {nact, nact, nact}), dshift_contract::dense(Rmat->data(), {1, 2, 5, 4, 0, 3}, nact));
                if (use_ci) {
                  // e3[js,is](j0,j1,j5,j4,j2,j3) += 1 Pmat(j0o,j2,j0,j1) * VmatJ(j0o,j3,j4,j5)
                  dshift_contract::contract(1.0, dshift_contract::matrix(Pmat->data(), Pmat->ndim(), {6}, {interm_size}, {2, 0, 1}, {nact, nact, nact}), dshift_contract::matrix(VmatJ.data(), VmatJ.ndim(), {6}, {interm_size}, {3, 4, 5}, {nact, nact, nact}), dshift_contract::dense(e3_ptr->data(), {0, 1, 5, 4, 2, 3}, nact));
                  // e2[js,is](j0,j4,j2,j3) += 1 Pmat(j0o,j2,j0,j1) * VmatJ(j0o,j3,j4,j1)
                  dshift_contract::contract(1.0, dshift_contract::matrix(Pmat->data(), Pmat->ndim(), {5}, {interm_size}, {2, 0, 1}, {nact, nact, nact}), dshift_contract::matrix(VmatJ.data(), VmatJ.ndim(), {5}, {interm_size}, {3, 4, 1}, {nact, nact, nact}), dshift_contract::dense(e2_ptr->data(), {0, 4, 2, 3}, nact));
                }
              }
              Rmat->allreduce();
              if (legacy) {
              for (size_t j7 = 0; j7 != nact; ++j7)
                for (size_t j0 = 0; j0 != nact; ++j0) {
                  const int jall = j0 + nact * j7;
                  if (jall % mpi__->size() != mpi__->rank()) continue;
                  for (size_t j6 = 0; j6 != nact; ++j6)
                    for (size_t j5 = 0; j5 != nact; ++j5)
                      for (size_t j2 = 0; j2 != nact; ++j2)
                        for (size_t j1 = 0; j1 != nact; ++j1) {
                          e4_ptr->element(j1, j2, j5, j6, j0, j7) += 2.0 * Rmat->element(j1, j2, j5, j6, j0, j7);
                          for (size_t j4 = 0; j4 != nact; ++j4) {
                            size_t j4i = j4 + nclo;
                            for (size_t j3 = 0; j3 != nact; ++j3) {
                              size_t j3i = j3 + nclo;
                              dshift_out.element(j3i, j4i) += Rmat->element(j1, j2, j5, j6, j0, j7) * rdm4->element(j1, j2, j5, j6, j0, j7, j3, j4);
                              if (j4 == j5)             dshift_out.element(j3i, j4i) += Rmat->element(j1, j2, j5, j6, j0, j7) * rdm3->element(j1, j2, j3, j6, j0, j7);
                              if (j2 == j3)             dshift_out.element(j3i, j4i) += Rmat->element(j1, j2, j5, j6, j0, j7) * rdm3->element(j1, j4, j5, j6, j0, j7);
                              if (j2 == j3 && j4 == j5) dshift_out.element(j3i, j4i) += Rmat->element(j1, j2, j5, j6, j0, j7) * rdm2->element(j1, j6, j0, j7);
                              if (j2 == j5)             dshift_out.element(j3i, j4i) += Rmat->element(j1, j2, j5, j6, j0, j7) * rdm3->element(j3, j4, j1, j6, j0, j7);
                              if (j4 == j5)             e3_ptr->element(j1, j2, j3, j6, j0, j7) += 2.0 * Rmat->element(j1, j2, j5, j6, j0, j7) * fockact_->element(j3, j4);
                              if (j2 == j3)             e3_ptr->element(j1, j4, j5, j6, j0, j7) += 2.0 * Rmat->element(j1, j2, j5, j6, j0, j7) * fockact_->element(j3, j4);
                              if (j2 == j3 && j4 == j5) e2_ptr->element(j1, j6, j0, j7)         += 2.0 * Rmat->element(j1, j2, j5, j6, j0, j7) * fockact_->element(j3, j4);
                              if (j2 == j5)             e3_ptr->element(j3, j4, j1, j6, j0, j7) += 2.0 * Rmat->element(j1, j2, j5, j6, j0, j7) * fockact_->element(j3, j4);
                            }
                          }
                        }
                }
              } else if (mpi__->rank() == 0) {
                // smith_accel: 10 delta-eliminated contractions replacing the loop nest above
                // e4[js,is](j1,j2,j5,j6,j0,j7) += 2 Rmat(j1,j2,j5,j6,j0,j7)
                dshift_contract::contract1(2.0, dshift_contract::dense(Rmat->data(), {5, 4, 3, 2, 1, 0}, nact), dshift_contract::dense(e4_ptr->data(), {5, 4, 3, 2, 1, 0}, nact));
                // dshift(j3,j4) += 1 Rmat(j1,j2,j5,j6,j0,j7) * rdm4(j1,j2,j5,j6,j0,j7,j3,j4)
                if (!direct4_weights)
                  dshift_contract::contract(1.0, dshift_contract::dense(Rmat->data(), {5, 4, 3, 2, 1, 0}, nact), dshift_contract::dense(rdm4->data(), {5, 4, 3, 2, 1, 0, 7, 6}, nact), dshift_contract::matrix(dshift_out.element_ptr(nclo, nclo), dshift_out.ndim(), {7}, {nact}, {6}, {nact}));
                // dshift(j3,j5) += 1 Rmat(j1,j2,j5,j6,j0,j7) * rdm3(j1,j2,j3,j6,j0,j7)
                dshift_contract::contract(1.0, dshift_contract::dense(Rmat->data(), {5, 4, 3, 2, 1, 0}, nact), dshift_contract::dense(rdm3->data(), {5, 4, 6, 2, 1, 0}, nact), dshift_contract::matrix(dshift_out.element_ptr(nclo, nclo), dshift_out.ndim(), {6}, {nact}, {3}, {nact}));
                // dshift(j2,j4) += 1 Rmat(j1,j2,j5,j6,j0,j7) * rdm3(j1,j4,j5,j6,j0,j7)
                dshift_contract::contract(1.0, dshift_contract::dense(Rmat->data(), {5, 4, 3, 2, 1, 0}, nact), dshift_contract::dense(rdm3->data(), {5, 6, 3, 2, 1, 0}, nact), dshift_contract::matrix(dshift_out.element_ptr(nclo, nclo), dshift_out.ndim(), {4}, {nact}, {6}, {nact}));
                // dshift(j2,j5) += 1 Rmat(j1,j2,j5,j6,j0,j7) * rdm2(j1,j6,j0,j7)
                dshift_contract::contract(1.0, dshift_contract::dense(Rmat->data(), {5, 4, 3, 2, 1, 0}, nact), dshift_contract::dense(rdm2->data(), {5, 2, 1, 0}, nact), dshift_contract::matrix(dshift_out.element_ptr(nclo, nclo), dshift_out.ndim(), {4}, {nact}, {3}, {nact}));
                // dshift(j3,j4) += 1 Rmat(j1,j5,j5,j6,j0,j7) * rdm3(j3,j4,j1,j6,j0,j7)
                dshift_contract::contract(1.0, dshift_contract::dense(Rmat->data(), {4, 3, 3, 2, 1, 0}, nact), dshift_contract::dense(rdm3->data(), {6, 5, 4, 2, 1, 0}, nact), dshift_contract::matrix(dshift_out.element_ptr(nclo, nclo), dshift_out.ndim(), {6}, {nact}, {5}, {nact}));
                if (use_ci) {
                  // e3[js,is](j1,j2,j3,j6,j0,j7) += 2 Rmat(j1,j2,j5,j6,j0,j7) * fockact_(j3,j5)
                  dshift_contract::contract(2.0, dshift_contract::dense(Rmat->data(), {5, 4, 3, 2, 1, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {6}, {nact}, {3}, {nact}), dshift_contract::dense(e3_ptr->data(), {5, 4, 6, 2, 1, 0}, nact));
                  // e3[js,is](j1,j4,j5,j6,j0,j7) += 2 Rmat(j1,j2,j5,j6,j0,j7) * fockact_(j2,j4)
                  dshift_contract::contract(2.0, dshift_contract::dense(Rmat->data(), {5, 4, 3, 2, 1, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {4}, {nact}, {6}, {nact}), dshift_contract::dense(e3_ptr->data(), {5, 6, 3, 2, 1, 0}, nact));
                  // e2[js,is](j1,j6,j0,j7) += 2 Rmat(j1,j2,j5,j6,j0,j7) * fockact_(j2,j5)
                  dshift_contract::contract(2.0, dshift_contract::dense(Rmat->data(), {5, 4, 3, 2, 1, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {4}, {nact}, {3}, {nact}), dshift_contract::dense(e2_ptr->data(), {5, 2, 1, 0}, nact));
                  // e3[js,is](j3,j4,j1,j6,j0,j7) += 2 Rmat(j1,j5,j5,j6,j0,j7) * fockact_(j3,j4)
                  dshift_contract::contract(2.0, dshift_contract::dense(Rmat->data(), {4, 3, 3, 2, 1, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {6}, {nact}, {5}, {nact}), dshift_contract::dense(e3_ptr->data(), {6, 5, 4, 2, 1, 0}, nact));
                }
              }
            }
        };
        if (outer_arst > 1) {
          ::bagel::thread_budget::ScopedNestedBudget nested(outer_arst, inner_arst);
          ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
          #pragma omp parallel num_threads(outer_arst) proc_bind(spread)
#endif
          {
            ::bagel::thread_budget::ScopedWorkerBudget wb(inner_arst);
#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 1)
#endif
            for (int is = 0; is < static_cast<int>(nstates); ++is) {
              if (exc.has_exception()) continue;
              exc.run([&]() {
                run_arst_pair(is, is, loc_dshift[is], *sz_v[is], lx_v[is], lq_v[is],
                              rdm_st[is], e2_v[is], e3_v[is], e4_v[is]);
              });
            }
          }
          exc.rethrow_if_any();
          for (size_t s = 0; s != nstates; ++s)
            *dshift += loc_dshift[s];
        } else {
          for (size_t is = 0; is != nstates; ++is) {
            shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(is) : smallzall->at(0);
            const Matrix* largeq_ptr = (!use_fast_dshift || use_ci) ? (info_->sssr() ? largeqall->at(is).get() : largeqall->at(0).get()) : nullptr;
            const Matrix* largex_ptr = !use_fast_dshift ? (info_->sssr() ? largexall->at(is).get() : largexall->at(0).get()) : nullptr;
            for (size_t js = 0; js != nstates; ++js) {
              if (info_->sssr() && is != js) continue;
              run_arst_pair(is, js, *dshift, *smallz, largex_ptr, largeq_ptr,
                            feed_rdm_cached(js, is, direct4_weights == nullptr),
                            use_ci ? e2->at(js, is).get() : nullptr,
                            use_ci ? e3->at(js, is).get() : nullptr,
                            e4->at(js, is).get());
            }
          }
        }
        }
        }
        timer.tick_print("dshift arst");
        break;
      case Excitations::rist:
        if (fused_simple1) {
          if (nact > 0) {
            const size_t nact2 = nact * nact;
            const size_t nact3 = nact2 * nact;
            const size_t nact6 = nact3 * nact3;
            const size_t k_ext = t_orthogonal_->closed().size();
            vector<const Tensor_<double>*> t_v(nstates), l_v(nstates), dp_v(nstates, nullptr);
            vector<vector<double>> phi_v(nstates);
            vector<RDM<1>*> e1_v(nstates, nullptr);
            vector<RDM<2>*> e2_v(nstates, nullptr);
            vector<RDM<3>*> e3_v(nstates, nullptr), e4_v(nstates, nullptr);
            size_t max_nint = 0;
            for (int is = 0; is < nstates; ++is) {
              t_v[is] = t_orthogonal_->data(is)->at(iext).get();
              l_v[is] = l_orthogonal_->data(is)->at(iext).get();
              if (!use_dview) dp_v[is] = t_orthogonal_->denom(is)->at(iext).get();
              phi_v[is] = make_phi_vec(iext, is);
              max_nint = std::max(max_nint, phi_v[is].size());
              if (use_ci) {
                e1_v[is] = e1->at(is, is).get();
                e2_v[is] = e2->at(is, is).get();
                e3_v[is] = e3->at(is, is).get();
              }
              e4_v[is] = e4->at(is, is).get();
            }

            const size_t rdm_pair_bytes =
                (nact2 + nact2 * nact2 + nact6 + (!direct4_weights ? nact6 * nact2 : 0)) * sizeof(double);
            const size_t fact_bytes = (4ull * max_nint * k_ext + 4ull * k_ext * nact3) * sizeof(double);
            const size_t dense_bytes = (2ull * max_nint * max_nint + max_nint * nact3) * sizeof(double);
            const size_t nmo = dshift->ndim();
            const size_t wbytes =
                2ull * nact6 * sizeof(double) + std::max(fact_bytes, dense_bytes) +
                nmo * nmo * sizeof(double) + (!cache_feed_rdm ? rdm_pair_bytes : 0ull) +
                4ull * 1024ull * 1024ull;
            const size_t extra_reserved =
                (cache_feed_rdm ? static_cast<size_t>(nstates) * rdm_pair_bytes : 0ull) +
                static_cast<size_t>(nstates) * nmo * nmo * sizeof(double);

            int outer_rist = 1, inner_rist = ::bagel::thread_budget::worker_threads();
            if (state_par_dshift) {
              const size_t budget_bytes = ::bagel::smith_opt::state_memory_budget_bytes(
                  opt_cfg, ::bagel::smith_opt::StateMemoryPhase::DShift, wbytes, extra_reserved);
              const auto sched = ::bagel::thread_budget::choose_state_schedule(
                  static_cast<int>(nstates), ::bagel::thread_budget::total_threads(), wbytes, budget_bytes,
                  opt_cfg.state_teams, opt_cfg.state_inner_threads);
              outer_rist = sched.outer_teams;
              inner_rist = sched.inner_threads;
            }

            vector<FedRdms> rdm_st;
            if (cache_feed_rdm) {
              rdm_st.resize(nstates);
              for (int is = 0; is < nstates; ++is)
                rdm_st[is] = feed_rdm_cached(is, is, direct4_weights == nullptr);
            }

            auto run_rist_fused_state = [&](const int is, Matrix& dshift_out, Simple1StateScratch& ws,
                                            vector<double>& rmat_buf) {
              FedRdms rdms;
              if (cache_feed_rdm) {
                rdms = rdm_st[is];
              } else {
                gather_shift_rdms(rdms, nact, is, is, direct4_weights == nullptr,
                                  rdm1all_, rdm2all_, rdm3all_, rdm4all_);
              }
              shared_ptr<RDM<1>> rdm1;
              shared_ptr<RDM<2>> rdm2;
              shared_ptr<RDM<3>> rdm3;
              shared_ptr<RDM<4>> rdm4;
              tie(rdm1, rdm2, rdm3, rdm4) = rdms;
              const size_t dataindex = iext + static_cast<size_t>(is) * Excitations::total;
              const MatView Vmat = t_orthogonal_->shalf(iext, is);
              const int nth = ::bagel::thread_budget::worker_threads();
              eval_simple1_projected_zw(
                  *t_v[is], *l_v[is], dp_v[is], dview.get(), is, iext,
                  t_orthogonal_->interm(dataindex), t_orthogonal_->closed(),
                  +1.0, ncore, shift2, Vmat, phi_v[is].data(), use_ci,
                  dshift_out, nimag[is], ws,
                  [&](const double* mz_ptr) {
                    scatter_rist_rmat(mz_ptr, nact, rmat_buf.data(), nth);
                    contract_rist_stage3(
                        nact, rmat_buf.data(),
                        rdm1.get(), rdm2.get(), rdm3.get(), rdm4.get(),
                        *fockact_, direct4_weights == nullptr, use_ci,
                        dshift_out.element_ptr(nclo, nclo), dshift_out.ndim(),
                        use_ci ? e1_v[is]->data() : nullptr,
                        use_ci ? e2_v[is]->data() : nullptr,
                        use_ci ? e3_v[is]->data() : nullptr,
                        e4_v[is]->data(), nth);
                  },
                  [&](const double* mw_ptr) {
                    scatter_rist_ci(mw_ptr, nact, e3_v[is]->data(), e2_v[is]->data(), e1_v[is]->data(), nth);
                  });
            };

            if (outer_rist > 1) {
              vector<Matrix> loc_dshift;
              loc_dshift.reserve(nstates);
              for (int s = 0; s < nstates; ++s)
                loc_dshift.emplace_back(nmo, nmo, true);
              ::bagel::thread_budget::ScopedNestedBudget nested(outer_rist, inner_rist);
              ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
              #pragma omp parallel num_threads(outer_rist) proc_bind(spread)
#endif
              {
                ::bagel::thread_budget::ScopedWorkerBudget wb(inner_rist);
                Simple1StateScratch ws;
                vector<double> rmat_buf;
                exc.run([&]() { rmat_buf.resize(nact6); });
#ifdef _OPENMP
                #pragma omp for schedule(dynamic, 1)
#endif
                for (int is = 0; is < nstates; ++is) {
                  if (exc.has_exception()) continue;
                  exc.run([&]() { run_rist_fused_state(is, loc_dshift[is], ws, rmat_buf); });
                }
              }
              exc.rethrow_if_any();
              for (int s = 0; s < nstates; ++s)
                *dshift += loc_dshift[s];
            } else {
              Simple1StateScratch ws;
              vector<double> rmat_buf(nact6);
              for (int is = 0; is < nstates; ++is)
                run_rist_fused_state(is, *dshift, ws, rmat_buf);
            }
          }
        } else {
        if (use_fast_dshift && state_par_dshift) {
          vector<const Tensor_<double>*> t_v(nstates), l_v(nstates), dp_v(nstates, nullptr);
          vector<Matrix*> sz_v(nstates), lq_v(nstates, nullptr);
          vector<vector<double>> phi_v(nstates);
          size_t max_nint = 0;
          for (int st = 0; st < nstates; ++st) {
            t_v[st] = t_orthogonal_->data(st)->at(iext).get();
            l_v[st] = l_orthogonal_->data(st)->at(iext).get();
            if (!use_dview) dp_v[st] = t_orthogonal_->denom(st)->at(iext).get();
            sz_v[st] = smallzall->at(st).get();
            if (use_ci) lq_v[st] = largeqall->at(st).get();
            phi_v[st] = make_phi_vec(iext, st);
            max_nint = std::max(max_nint, phi_v[st].size());
          }
          run_stage1_par(4ull * max_nint * max_nint * sizeof(double), [&](int st, Matrix& dshift_out) {
            const size_t dataindex = iext + static_cast<size_t>(st) * Excitations::total;
            fast_dshift_simple1_alg(*t_v[st], *l_v[st], dp_v[st], dview.get(), st, iext,
                                    t_orthogonal_->interm(dataindex), t_orthogonal_->closed(),
                                    +1.0, ncore, shift2, phi_v[st].data(), use_ci,
                                    dshift_out, *sz_v[st], lq_v[st], nimag[st]);
          });
        } else {
        for (int istate = 0; istate != nstates; ++istate) { // state of T
          const shared_ptr<Tensor_<double>> l = l_orthogonal_->data(istate)->at(iext);
          const shared_ptr<Tensor_<double>> t = t_orthogonal_->data(istate)->at(iext);

          const size_t dataindex = info_->sssr() ? iext + istate * Excitations::total : iext;
          shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(istate) : smallzall->at(0);
          Matrix* largeq_ptr = (use_fast_dshift && !use_ci) ? nullptr : (info_->sssr() ? largeqall->at(istate).get() : largeqall->at(0).get());

          if (use_fast_dshift) {
            const Tensor_<double>* dp_raw = use_dview ? nullptr : t_orthogonal_->denom(istate)->at(iext).get();
            const vector<double> phi_vec = make_phi_vec(iext, info_->sssr() ? istate : 0);
            fast_dshift_simple1_alg(*t, *l, dp_raw, dview.get(), istate, iext,
                                    t_orthogonal_->interm(dataindex), t_orthogonal_->closed(),
                                    +1.0, ncore, shift2, phi_vec.data(), use_ci,
                                    *dshift, *smallz, largeq_ptr, nimag[istate]);
            continue;
          }
          shared_ptr<Matrix> largey = info_->sssr() ? largeyall->at(istate) : largeyall->at(0);
          shared_ptr<Matrix> largeq = info_->sssr() ? largeqall->at(istate) : largeqall->at(0);
          const shared_ptr<Tensor_<double>> d = t_orthogonal_->denom(istate)->at(iext);

          // smith_accel: amplitude-pair terms as dgemm over all intermediate tiles (pair block below kept for legacy mode)
          if (!legacy && mpi__->rank() == 0)
            dshift_contract::amplitude_pair_terms(*t, *l, *d, t_orthogonal_->interm(dataindex), shift2, *largey, *largeq, false, {t_orthogonal_->closed()});
          for (auto& i0 : t_orthogonal_->closed())
            for (auto& i0o : t_orthogonal_->interm(dataindex)) {
              if (!t->is_local(i0o, i0)) continue;
              const unique_ptr<double[]> amplitude = t->get_block(i0o, i0);
              const unique_ptr<double[]> lambda    = l->get_block(i0o, i0);
              const unique_ptr<double[]> denom     = d->get_block(i0o, i0);
              for (size_t j0 = i0.offset(), jall = 0; j0 != i0.offset()+i0.size(); ++j0) {
                const size_t j0i = j0 - ncore;
                for (size_t j0o = i0o.offset(); j0o != i0o.offset()+i0o.size(); ++j0o, ++jall) {
                  const double Lambda = shift2 * lambda[jall] * amplitude[jall];
                  dshift->element(j0i, j0i) += Lambda;
                  smallz->element(j0o, j0o) -= Lambda;
                  nimag[istate] -= Lambda;
                }
              }
              if (legacy) {
              for (auto& i1o : t_orthogonal_->interm(dataindex)) {
                const unique_ptr<double[]> amplitudek = t->get_block(i1o, i0);
                const unique_ptr<double[]> lambdak    = l->get_block(i1o, i0);
                const unique_ptr<double[]> denomk     = d->get_block(i1o, i0);
                for (size_t j0 = i0.offset(), jall = 0; j0 != i0.offset()+i0.size(); ++j0) {
                  for (size_t j0o = i0o.offset(); j0o != i0o.offset()+i0o.size(); ++j0o, ++jall) {
                    for (size_t j1o = i1o.offset(); j1o != i1o.offset()+i1o.size(); ++j1o) {
                      const size_t kall = j1o - i1o.offset() + i1o.size() * (j0 - i0.offset());
                      const double lt = lambda[jall] * amplitudek[kall] * shift2 * denom[jall];
                      const double tl = amplitude[jall] * lambdak[kall] * shift2 * denomk[kall];
                      largey->element(j0o, j1o) += lambda[jall] * amplitudek[kall] * shift2 * (denom[jall] - denomk[kall]);
                      largeq->element(j0o, j1o) += (lt + tl);
                    }
                  }
                }
              }
              }
            }
        }
        }
        finalize_sector_zw(iext);
        {
        vector<FedRdms> rdm_st;
        vector<Matrix*> sz_v, lx_v, lq_v;
        vector<RDM<1>*> e1_v;
        vector<RDM<2>*> e2_v;
        vector<RDM<3>*> e3_v, e4_v;
        vector<Matrix> loc_dshift;
        int outer_rist = 1, inner_rist = 1;
        if (state_par_dshift && cache_feed_rdm) {
          const size_t nact6 = nact * nact * nact * nact * nact * nact;
          const size_t wbytes = 3ull * nact6 * sizeof(double) + 4ull * 1024ull * 1024ull;
          const size_t extra_reserved = static_cast<size_t>(nstates) * dshift->ndim() * dshift->mdim() * sizeof(double);
          const size_t budget_bytes = ::bagel::smith_opt::state_memory_budget_bytes(
              opt_cfg, ::bagel::smith_opt::StateMemoryPhase::DShift, wbytes, extra_reserved);
          const auto sched = ::bagel::thread_budget::choose_state_schedule(
              static_cast<int>(nstates), ::bagel::thread_budget::total_threads(), wbytes, budget_bytes,
              opt_cfg.state_teams, opt_cfg.state_inner_threads);
          outer_rist = sched.outer_teams;
          inner_rist = sched.inner_threads;
          if (outer_rist > 1) {
            rdm_st.resize(nstates);
            sz_v.resize(nstates, nullptr); lx_v.resize(nstates, nullptr); lq_v.resize(nstates, nullptr);
            e1_v.resize(nstates, nullptr); e2_v.resize(nstates, nullptr); e3_v.resize(nstates, nullptr); e4_v.resize(nstates, nullptr);
            for (int is = 0; is < nstates; ++is) {
              rdm_st[is] = feed_rdm_cached(is, is, direct4_weights == nullptr);
              sz_v[is] = smallzall->at(is).get();
              if (!use_fast_dshift) lx_v[is] = largexall->at(is).get();
              if (!use_fast_dshift || use_ci) lq_v[is] = largeqall->at(is).get();
              if (use_ci) {
                e1_v[is] = e1->at(is, is).get();
                e2_v[is] = e2->at(is, is).get();
                e3_v[is] = e3->at(is, is).get();
              }
              e4_v[is] = e4->at(is, is).get();
            }
            loc_dshift.reserve(nstates);
            for (int s = 0; s < nstates; ++s)
              loc_dshift.emplace_back(dshift->ndim(), dshift->mdim(), true);
          }
        }
        auto run_rist_pair = [&](const size_t is, const size_t js, Matrix& dshift_out,
                                 const Matrix& smallz_ref, const Matrix* largex_ptr, const Matrix* largeq_ptr,
                                 const FedRdms& rdms, RDM<1>* e1_ptr, RDM<2>* e2_ptr, RDM<3>* e3_ptr, RDM<3>* e4_ptr) {
            const size_t interm_size = t_orthogonal_->shalf(iext, is).ndim();
            shared_ptr<RDM<1>> rdm1;
            shared_ptr<RDM<2>> rdm2;
            shared_ptr<RDM<3>> rdm3;
            shared_ptr<RDM<4>> rdm4;
            tie(rdm1, rdm2, rdm3, rdm4) = rdms;
            {
              MatView VmatI = t_orthogonal_->shalf(iext, is);
              MatView VmatJ = t_orthogonal_->shalf(iext, js);
              auto Qmat = make_shared<Matrix>(smallz_ref % VmatI);
              shared_ptr<Matrix> Pmat = use_ci
                  ? make_shared<Matrix>((use_fast_dshift ? (*largeq_ptr) : (-2.0 * (*largex_ptr) + (*largeq_ptr))) % VmatI)
                  : nullptr;
              auto Rmat = make_shared<RDM<3>>(nact);
              if (legacy) {
              for (size_t j0 = 0; j0 != nact; ++j0) {
                for (size_t j1 = 0; j1 != nact; ++j1) {
                  const int jall = j0 + nact * j1;
                  if (jall % mpi__->size() != mpi__->rank()) continue;
                  for (size_t j2 = 0; j2 != nact; ++j2) {
                    for (size_t j3 = 0; j3 != nact; ++j3) {
                      for (size_t j4 = 0; j4 != nact; ++j4) {
                        for (size_t j5 = 0; j5 != nact; ++j5) {
                          for (size_t j0o = 0; j0o != interm_size; ++j0o) {
                            const double VrstO = VmatJ.element(j0o, j3 + nact * (j4 + nact * j5));
                            Rmat->element(j0, j1, j5, j2, j4, j3) += Qmat->element(j0o, j0 + nact * (j1 + nact * j2)) * VrstO;
                            e3_ptr->element(j0, j1, j5, j2, j4, j3) += -1.0 * Pmat->element(j0o, j0 + nact * (j1 + nact * j2)) * VrstO;
                            if (j2 == j4)             e2_ptr->element(j0, j1, j5, j3) += -1.0 * Pmat->element(j0o, j0 + nact * (j1 + nact * j2)) * VrstO;
                            if (j2 == j5)             e2_ptr->element(j0, j1, j4, j3) +=  2.0 * Pmat->element(j0o, j0 + nact * (j1 + nact * j2)) * VrstO;
                            if (j1 == j4)             e2_ptr->element(j5, j2, j0, j3) += -1.0 * Pmat->element(j0o, j0 + nact * (j1 + nact * j2)) * VrstO;
                            if (j1 == j4 && j2 == j5) e1_ptr->element(j0, j3)         +=  2.0 * Pmat->element(j0o, j0 + nact * (j1 + nact * j2)) * VrstO;
                            if (j1 == j5)             e2_ptr->element(j0, j2, j4, j3) += -1.0 * Pmat->element(j0o, j0 + nact * (j1 + nact * j2)) * VrstO;
                            if (j1 == j5 && j2 == j4) e1_ptr->element(j0, j3)         += -1.0 * Pmat->element(j0o, j0 + nact * (j1 + nact * j2)) * VrstO;
                          }
                        }
                      }
                    }
                  }
                }
              }
              } else if (!::bagel::smith_opt::active_config().dshift_disable_trace) {
                // Reuse each (h,abc)^T (h,def) panel for every matching density and partial trace.
                // Each MPI rank contributes distinct column panels to the existing output allreduces.
                if (nact && interm_size && static_cast<size_t>(mpi__->rank()) < nact) {
                  const int rows = nact * nact * nact, cols = nact * nact, k = interm_size;
                  const double one = 1.0, zero = 0.0;
                  std::vector<double> product(static_cast<size_t>(rows) * cols);
                  double* const out_Rmat = Rmat->data();
                  double* const out_e3_js_is = use_ci ? e3_ptr->data() : nullptr;
                  double* const out_e2_js_is = use_ci ? e2_ptr->data() : nullptr;
                  double* const out_e1_js_is = use_ci ? e1_ptr->data() : nullptr;
                  const int inner_nth = ::bagel::thread_budget::worker_threads();
                  for (size_t panel = mpi__->rank(); panel < nact; panel += mpi__->size()) {
                    {
                      const int lda = Qmat->ndim(), ldb = VmatJ.ndim();
                      dgemm_("T", "N", &rows, &cols, &k, &one, Qmat->data(), &lda,
                             VmatJ.data() + panel * cols * ldb, &ldb, &zero, product.data(), &rows);
                      #pragma omp parallel num_threads(inner_nth) proc_bind(close) if (inner_nth > 1 && product.size() >= dshift_contract::ParallelThreshold)
                      {
                        #pragma omp for collapse(2) schedule(static)
                        for (size_t j3 = 0; j3 < nact; ++j3)
                          for (size_t j4 = 0; j4 < nact; ++j4)
                            for (size_t j2 = 0; j2 < nact; ++j2)
                              for (size_t j1 = 0; j1 < nact; ++j1)
                                for (size_t j0 = 0; j0 < nact; ++j0) {
                                  out_Rmat[j0 + nact * (j1 + nact * (panel + nact * (j2 + nact * (j4 + nact * j3))))] += product[j0 + nact * (j1 + nact * (j2 + nact * (j3 + nact * j4)))];
                                }
                      }
                    }
                    if (use_ci) {
                      const int lda = Pmat->ndim(), ldb = VmatJ.ndim();
                      dgemm_("T", "N", &rows, &cols, &k, &one, Pmat->data(), &lda,
                             VmatJ.data() + panel * cols * ldb, &ldb, &zero, product.data(), &rows);
                      #pragma omp parallel num_threads(inner_nth) proc_bind(close) if (inner_nth > 1 && product.size() >= dshift_contract::ParallelThreshold)
                      {
                        #pragma omp for collapse(2) schedule(static)
                        for (size_t j3 = 0; j3 < nact; ++j3)
                          for (size_t j4 = 0; j4 < nact; ++j4)
                            for (size_t j2 = 0; j2 < nact; ++j2)
                              for (size_t j1 = 0; j1 < nact; ++j1)
                                for (size_t j0 = 0; j0 < nact; ++j0) {
                                  out_e3_js_is[j0 + nact * (j1 + nact * (panel + nact * (j2 + nact * (j4 + nact * j3))))] -= product[j0 + nact * (j1 + nact * (j2 + nact * (j3 + nact * j4)))];
                                }
                        #pragma omp for collapse(2) schedule(static)
                        for (size_t j3 = 0; j3 < nact; ++j3)
                          for (size_t j1 = 0; j1 < nact; ++j1)
                            for (size_t j0 = 0; j0 < nact; ++j0) {
                              double sum = 0.0;
                              for (size_t j2 = 0; j2 < nact; ++j2)
                                sum += product[j0 + nact * (j1 + nact * (j2 + nact * (j3 + nact * j2)))];
                              out_e2_js_is[j0 + nact * (j1 + nact * (panel + nact * j3))] -= sum;
                            }
                        #pragma omp for collapse(2) schedule(static)
                        for (size_t j3 = 0; j3 < nact; ++j3)
                          for (size_t j4 = 0; j4 < nact; ++j4)
                            for (size_t j1 = 0; j1 < nact; ++j1)
                              for (size_t j0 = 0; j0 < nact; ++j0) {
                                out_e2_js_is[j0 + nact * (j1 + nact * (j4 + nact * j3))] += 2.0 * product[j0 + nact * (j1 + nact * (panel + nact * (j3 + nact * j4)))];
                              }
                        #pragma omp for collapse(2) schedule(static)
                        for (size_t j3 = 0; j3 < nact; ++j3)
                          for (size_t j0 = 0; j0 < nact; ++j0)
                            for (size_t j2 = 0; j2 < nact; ++j2) {
                              double sum = 0.0;
                              for (size_t j1 = 0; j1 < nact; ++j1)
                                sum += product[j0 + nact * (j1 + nact * (j2 + nact * (j3 + nact * j1)))];
                              out_e2_js_is[panel + nact * (j2 + nact * (j0 + nact * j3))] -= sum;
                            }
                        #pragma omp for collapse(2) schedule(static)
                        for (size_t j3 = 0; j3 < nact; ++j3)
                          for (size_t j0 = 0; j0 < nact; ++j0) {
                            double sum = 0.0;
                            for (size_t j1 = 0; j1 < nact; ++j1)
                              sum += product[j0 + nact * (j1 + nact * (panel + nact * (j3 + nact * j1)))];
                            out_e1_js_is[j0 + nact * j3] += 2.0 * sum;
                          }
                        #pragma omp for collapse(2) schedule(static)
                        for (size_t j3 = 0; j3 < nact; ++j3)
                          for (size_t j4 = 0; j4 < nact; ++j4)
                            for (size_t j2 = 0; j2 < nact; ++j2)
                              for (size_t j0 = 0; j0 < nact; ++j0) {
                                out_e2_js_is[j0 + nact * (j2 + nact * (j4 + nact * j3))] -= product[j0 + nact * (panel + nact * (j2 + nact * (j3 + nact * j4)))];
                              }
                        #pragma omp for collapse(2) schedule(static)
                        for (size_t j3 = 0; j3 < nact; ++j3)
                          for (size_t j0 = 0; j0 < nact; ++j0) {
                            double sum = 0.0;
                            for (size_t j2 = 0; j2 < nact; ++j2)
                              sum += product[j0 + nact * (panel + nact * (j2 + nact * (j3 + nact * j2)))];
                            out_e1_js_is[j0 + nact * j3] -= sum;
                          }
                      }
                    }
                  }
                }
              } else if (mpi__->rank() == 0) {
                // smith_accel: 8 delta-eliminated contractions replacing the loop nest above
                // Rmat(j0,j1,j5,j2,j4,j3) += 1 Qmat(j0o,j0,j1,j2) * VmatJ(j0o,j3,j4,j5)
                dshift_contract::contract(1.0, dshift_contract::matrix(Qmat->data(), Qmat->ndim(), {6}, {interm_size}, {0, 1, 2}, {nact, nact, nact}), dshift_contract::matrix(VmatJ.data(), VmatJ.ndim(), {6}, {interm_size}, {3, 4, 5}, {nact, nact, nact}), dshift_contract::dense(Rmat->data(), {0, 1, 5, 2, 4, 3}, nact));
                if (use_ci) {
                  // e3[js,is](j0,j1,j5,j2,j4,j3) += -1 Pmat(j0o,j0,j1,j2) * VmatJ(j0o,j3,j4,j5)
                  dshift_contract::contract(-1.0, dshift_contract::matrix(Pmat->data(), Pmat->ndim(), {6}, {interm_size}, {0, 1, 2}, {nact, nact, nact}), dshift_contract::matrix(VmatJ.data(), VmatJ.ndim(), {6}, {interm_size}, {3, 4, 5}, {nact, nact, nact}), dshift_contract::dense(e3_ptr->data(), {0, 1, 5, 2, 4, 3}, nact));
                  // e2[js,is](j0,j1,j5,j3) += -1 Pmat(j0o,j0,j1,j2) * VmatJ(j0o,j3,j2,j5)
                  dshift_contract::contract(-1.0, dshift_contract::matrix(Pmat->data(), Pmat->ndim(), {5}, {interm_size}, {0, 1, 2}, {nact, nact, nact}), dshift_contract::matrix(VmatJ.data(), VmatJ.ndim(), {5}, {interm_size}, {3, 2, 4}, {nact, nact, nact}), dshift_contract::dense(e2_ptr->data(), {0, 1, 4, 3}, nact));
                  // e2[js,is](j0,j1,j4,j3) += 2 Pmat(j0o,j0,j1,j2) * VmatJ(j0o,j3,j4,j2)
                  dshift_contract::contract(2.0, dshift_contract::matrix(Pmat->data(), Pmat->ndim(), {5}, {interm_size}, {0, 1, 2}, {nact, nact, nact}), dshift_contract::matrix(VmatJ.data(), VmatJ.ndim(), {5}, {interm_size}, {3, 4, 2}, {nact, nact, nact}), dshift_contract::dense(e2_ptr->data(), {0, 1, 4, 3}, nact));
                  // e2[js,is](j5,j2,j0,j3) += -1 Pmat(j0o,j0,j1,j2) * VmatJ(j0o,j3,j1,j5)
                  dshift_contract::contract(-1.0, dshift_contract::matrix(Pmat->data(), Pmat->ndim(), {5}, {interm_size}, {0, 1, 2}, {nact, nact, nact}), dshift_contract::matrix(VmatJ.data(), VmatJ.ndim(), {5}, {interm_size}, {3, 1, 4}, {nact, nact, nact}), dshift_contract::dense(e2_ptr->data(), {4, 2, 0, 3}, nact));
                  // e1[js,is](j0,j3) += 2 Pmat(j0o,j0,j1,j2) * VmatJ(j0o,j3,j1,j2)
                  dshift_contract::contract(2.0, dshift_contract::matrix(Pmat->data(), Pmat->ndim(), {4}, {interm_size}, {0, 1, 2}, {nact, nact, nact}), dshift_contract::matrix(VmatJ.data(), VmatJ.ndim(), {4}, {interm_size}, {3, 1, 2}, {nact, nact, nact}), dshift_contract::dense(e1_ptr->data(), {0, 3}, nact));
                  // e2[js,is](j0,j2,j4,j3) += -1 Pmat(j0o,j0,j1,j2) * VmatJ(j0o,j3,j4,j1)
                  dshift_contract::contract(-1.0, dshift_contract::matrix(Pmat->data(), Pmat->ndim(), {5}, {interm_size}, {0, 1, 2}, {nact, nact, nact}), dshift_contract::matrix(VmatJ.data(), VmatJ.ndim(), {5}, {interm_size}, {3, 4, 1}, {nact, nact, nact}), dshift_contract::dense(e2_ptr->data(), {0, 2, 4, 3}, nact));
                  // e1[js,is](j0,j3) += -1 Pmat(j0o,j0,j1,j2) * VmatJ(j0o,j3,j2,j1)
                  dshift_contract::contract(-1.0, dshift_contract::matrix(Pmat->data(), Pmat->ndim(), {4}, {interm_size}, {0, 1, 2}, {nact, nact, nact}), dshift_contract::matrix(VmatJ.data(), VmatJ.ndim(), {4}, {interm_size}, {3, 2, 1}, {nact, nact, nact}), dshift_contract::dense(e1_ptr->data(), {0, 3}, nact));
                }
              }
              Rmat->allreduce();
              if (legacy) {
              for (size_t j7 = 0; j7 != nact; ++j7)
                for (size_t j0 = 0; j0 != nact; ++j0) {
                  const int jall = j0 + nact * j7;
                  if (jall % mpi__->size() != mpi__->rank()) continue;
                  for (size_t j6 = 0; j6 != nact; ++j6)
                    for (size_t j5 = 0; j5 != nact; ++j5)
                      for (size_t j2 = 0; j2 != nact; ++j2)
                        for (size_t j1 = 0; j1 != nact; ++j1) {
                          e4_ptr->element(j0, j1, j5, j2, j6, j7) -= 2.0 * Rmat->element(j0, j1, j5, j2, j6, j7);
                          for (size_t j4 = 0; j4 != nact; ++j4) {
                            size_t j4i = j4 + nclo;
                            for (size_t j3 = 0; j3 != nact; ++j3) {
                              size_t j3i = j3 + nclo;
                              dshift_out.element(j3i, j4i) -= Rmat->element(j0, j1, j5, j2, j6, j7) * rdm4->element(j0, j1, j5, j2, j6, j7, j3, j4);
                              if (j4 == j6)                         dshift_out.element(j3i, j4i) += -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * rdm3->element(j0, j1, j5, j2, j3, j7);
                              if (j4 == j5)                         dshift_out.element(j3i, j4i) += -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * rdm3->element(j0, j1, j3, j2, j6, j7);
                              if (j2 == j6)                         dshift_out.element(j3i, j4i) += -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * rdm3->element(j0, j1, j3, j4, j5, j7);
                              if (j2 == j6 && j4 == j5)             dshift_out.element(j3i, j4i) += -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * rdm2->element(j0, j1, j3, j7);
                              if (j2 == j5)                         dshift_out.element(j3i, j4i) +=  2.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * rdm3->element(j0, j1, j3, j4, j6, j7);
                              if (j2 == j5 && j4 == j6)             dshift_out.element(j3i, j4i) +=  2.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * rdm2->element(j0, j1, j3, j7);
                              if (j2 == j3)                         dshift_out.element(j3i, j4i) += -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * rdm3->element(j0, j1, j5, j4, j6, j7);
                              if (j2 == j3 && j4 == j6)             dshift_out.element(j3i, j4i) += -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * rdm2->element(j0, j1, j5, j7);
                              if (j2 == j3 && j4 == j5)             dshift_out.element(j3i, j4i) +=  2.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * rdm2->element(j0, j1, j6, j7);
                              if (j1 == j6)                         dshift_out.element(j3i, j4i) += -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * rdm3->element(j3, j4, j5, j2, j0, j7);
                              if (j1 == j6 && j4 == j5)             dshift_out.element(j3i, j4i) += -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * rdm2->element(j3, j2, j0, j7);
                              if (j1 == j6 && j2 == j3)             dshift_out.element(j3i, j4i) += -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * rdm2->element(j5, j4, j0, j7);
                              if (j1 == j6 && j2 == j3 && j4 == j5) dshift_out.element(j3i, j4i) +=  2.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * rdm1->element(j0, j7);
                              if (j1 == j5)                         dshift_out.element(j3i, j4i) += -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * rdm3->element(j0, j2, j3, j4, j6, j7);
                              if (j1 == j5 && j4 == j6)             dshift_out.element(j3i, j4i) += -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * rdm2->element(j0, j2, j3, j7);
                              if (j2 == j3 && j1 == j5)             dshift_out.element(j3i, j4i) += -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * rdm2->element(j0, j4, j6, j7);
                              if (j2 == j3 && j1 == j5 && j4 == j6) dshift_out.element(j3i, j4i) += -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * rdm1->element(j0, j7);
                              if (j1 == j3)                         dshift_out.element(j3i, j4i) += -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * rdm3->element(j0, j4, j5, j2, j6, j7);
                              if (j1 == j3 && j4 == j6)             dshift_out.element(j3i, j4i) += -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * rdm2->element(j5, j2, j0, j7);
                              if (j1 == j3 && j4 == j5)             dshift_out.element(j3i, j4i) += -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * rdm2->element(j0, j2, j6, j7);
                              if (j2 == j6 && j1 == j3)             dshift_out.element(j3i, j4i) += -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * rdm2->element(j0, j4, j5, j7);
                              if (j2 == j6 && j1 == j3 && j4 == j5) dshift_out.element(j3i, j4i) += -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * rdm1->element(j0, j7);
                              if (j1 == j3 && j2 == j5)             dshift_out.element(j3i, j4i) +=  2.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * rdm2->element(j0, j4, j6, j7);
                              if (j4 == j6 && j2 == j5 && j1 == j3) dshift_out.element(j3i, j4i) +=  2.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * rdm1->element(j0, j7);
                              if (j1 == j6 && j2 == j5)             dshift_out.element(j3i, j4i) +=  2.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * rdm2->element(j3, j4, j0, j7);
                              if (j1 == j5 && j2 == j6)             dshift_out.element(j3i, j4i) += -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * rdm2->element(j3, j4, j0, j7);
                              if (j4 == j6)                         e3_ptr->element(j0, j1, j5, j2, j3, j7) += 2.0 * -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * fockact_->element(j3, j4);
                              if (j4 == j5)                         e3_ptr->element(j0, j1, j3, j2, j6, j7) += 2.0 * -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * fockact_->element(j3, j4);
                              if (j2 == j6)                         e3_ptr->element(j0, j1, j3, j4, j5, j7) += 2.0 * -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * fockact_->element(j3, j4);
                              if (j2 == j6 && j4 == j5)             e2_ptr->element(j0, j1, j3, j7)         += 2.0 * -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * fockact_->element(j3, j4);
                              if (j2 == j5)                         e3_ptr->element(j0, j1, j3, j4, j6, j7) += 2.0 *  2.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * fockact_->element(j3, j4);
                              if (j2 == j5 && j4 == j6)             e2_ptr->element(j0, j1, j3, j7)         += 2.0 *  2.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * fockact_->element(j3, j4);
                              if (j2 == j3)                         e3_ptr->element(j0, j1, j5, j4, j6, j7) += 2.0 * -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * fockact_->element(j3, j4);
                              if (j2 == j3 && j4 == j6)             e2_ptr->element(j0, j1, j5, j7)         += 2.0 * -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * fockact_->element(j3, j4);
                              if (j2 == j3 && j4 == j5)             e2_ptr->element(j0, j1, j6, j7)         += 2.0 *  2.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * fockact_->element(j3, j4);
                              if (j1 == j6)                         e3_ptr->element(j3, j4, j5, j2, j0, j7) += 2.0 * -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * fockact_->element(j3, j4);
                              if (j1 == j6 && j4 == j5)             e2_ptr->element(j3, j2, j0, j7)         += 2.0 * -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * fockact_->element(j3, j4);
                              if (j1 == j6 && j2 == j3)             e2_ptr->element(j5, j4, j0, j7)         += 2.0 * -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * fockact_->element(j3, j4);
                              if (j1 == j6 && j2 == j3 && j4 == j5) e1_ptr->element(j0, j7)                 += 2.0 *  2.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * fockact_->element(j3, j4);
                              if (j1 == j5)                         e3_ptr->element(j0, j2, j3, j4, j6, j7) += 2.0 * -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * fockact_->element(j3, j4);
                              if (j1 == j5 && j4 == j6)             e2_ptr->element(j0, j2, j3, j7)         += 2.0 * -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * fockact_->element(j3, j4);
                              if (j2 == j3 && j1 == j5)             e2_ptr->element(j0, j4, j6, j7)         += 2.0 * -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * fockact_->element(j3, j4);
                              if (j2 == j3 && j1 == j5 && j4 == j6) e1_ptr->element(j0, j7)                 += 2.0 * -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * fockact_->element(j3, j4);
                              if (j1 == j3)                         e3_ptr->element(j0, j4, j5, j2, j6, j7) += 2.0 * -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * fockact_->element(j3, j4);
                              if (j1 == j3 && j4 == j6)             e2_ptr->element(j5, j2, j0, j7)         += 2.0 * -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * fockact_->element(j3, j4);
                              if (j1 == j3 && j4 == j5)             e2_ptr->element(j0, j2, j6, j7)         += 2.0 * -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * fockact_->element(j3, j4);
                              if (j2 == j6 && j1 == j3)             e2_ptr->element(j0, j4, j5, j7)         += 2.0 * -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * fockact_->element(j3, j4);
                              if (j2 == j6 && j1 == j3 && j4 == j5) e1_ptr->element(j0, j7)                 += 2.0 * -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * fockact_->element(j3, j4);
                              if (j1 == j3 && j2 == j5)             e2_ptr->element(j0, j4, j6, j7)         += 2.0 *  2.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * fockact_->element(j3, j4);
                              if (j4 == j6 && j2 == j5 && j1 == j3) e1_ptr->element(j0, j7)                 += 2.0 *  2.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * fockact_->element(j3, j4);
                              if (j1 == j6 && j2 == j5)             e2_ptr->element(j3, j4, j0, j7)         += 2.0 *  2.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * fockact_->element(j3, j4);
                              if (j1 == j5 && j2 == j6)             e2_ptr->element(j3, j4, j0, j7)         += 2.0 * -1.0 * Rmat->element(j0, j1, j5, j2, j6, j7) * fockact_->element(j3, j4);
                            }
                          }
                        }
                }
              } else if (mpi__->rank() == 0) {
                // smith_accel: 54 delta-eliminated contractions replacing the loop nest above
                // e4[js,is](j0,j1,j5,j2,j6,j7) += -2 Rmat(j0,j1,j5,j2,j6,j7)
                dshift_contract::contract1(-2.0, dshift_contract::dense(Rmat->data(), {1, 5, 3, 4, 2, 0}, nact), dshift_contract::dense(e4_ptr->data(), {1, 5, 3, 4, 2, 0}, nact));
                // dshift(j3,j4) += -1 Rmat(j0,j1,j5,j2,j6,j7) * rdm4(j0,j1,j5,j2,j6,j7,j3,j4)
                if (!direct4_weights)
                  dshift_contract::contract(-1.0, dshift_contract::dense(Rmat->data(), {1, 5, 3, 4, 2, 0}, nact), dshift_contract::dense(rdm4->data(), {1, 5, 3, 4, 2, 0, 7, 6}, nact), dshift_contract::matrix(dshift_out.element_ptr(nclo, nclo), dshift_out.ndim(), {7}, {nact}, {6}, {nact}));
                // dshift(j3,j6) += -1 Rmat(j0,j1,j5,j2,j6,j7) * rdm3(j0,j1,j5,j2,j3,j7)
                dshift_contract::contract(-1.0, dshift_contract::dense(Rmat->data(), {1, 5, 3, 4, 2, 0}, nact), dshift_contract::dense(rdm3->data(), {1, 5, 3, 4, 6, 0}, nact), dshift_contract::matrix(dshift_out.element_ptr(nclo, nclo), dshift_out.ndim(), {6}, {nact}, {2}, {nact}));
                // dshift(j3,j5) += -1 Rmat(j0,j1,j5,j2,j6,j7) * rdm3(j0,j1,j3,j2,j6,j7)
                dshift_contract::contract(-1.0, dshift_contract::dense(Rmat->data(), {1, 5, 3, 4, 2, 0}, nact), dshift_contract::dense(rdm3->data(), {1, 5, 6, 4, 2, 0}, nact), dshift_contract::matrix(dshift_out.element_ptr(nclo, nclo), dshift_out.ndim(), {6}, {nact}, {3}, {nact}));
                // dshift(j3,j4) += -1 Rmat(j0,j1,j5,j6,j6,j7) * rdm3(j0,j1,j3,j4,j5,j7)
                dshift_contract::contract(-1.0, dshift_contract::dense(Rmat->data(), {1, 4, 3, 2, 2, 0}, nact), dshift_contract::dense(rdm3->data(), {1, 4, 6, 5, 3, 0}, nact), dshift_contract::matrix(dshift_out.element_ptr(nclo, nclo), dshift_out.ndim(), {6}, {nact}, {5}, {nact}));
                // dshift(j3,j5) += -1 Rmat(j0,j1,j5,j6,j6,j7) * rdm2(j0,j1,j3,j7)
                dshift_contract::contract(-1.0, dshift_contract::dense(Rmat->data(), {1, 4, 3, 2, 2, 0}, nact), dshift_contract::dense(rdm2->data(), {1, 4, 5, 0}, nact), dshift_contract::matrix(dshift_out.element_ptr(nclo, nclo), dshift_out.ndim(), {5}, {nact}, {3}, {nact}));
                // dshift(j3,j4) += 2 Rmat(j0,j1,j5,j5,j6,j7) * rdm3(j0,j1,j3,j4,j6,j7)
                dshift_contract::contract(2.0, dshift_contract::dense(Rmat->data(), {1, 4, 3, 3, 2, 0}, nact), dshift_contract::dense(rdm3->data(), {1, 4, 6, 5, 2, 0}, nact), dshift_contract::matrix(dshift_out.element_ptr(nclo, nclo), dshift_out.ndim(), {6}, {nact}, {5}, {nact}));
                // dshift(j3,j6) += 2 Rmat(j0,j1,j5,j5,j6,j7) * rdm2(j0,j1,j3,j7)
                dshift_contract::contract(2.0, dshift_contract::dense(Rmat->data(), {1, 4, 3, 3, 2, 0}, nact), dshift_contract::dense(rdm2->data(), {1, 4, 5, 0}, nact), dshift_contract::matrix(dshift_out.element_ptr(nclo, nclo), dshift_out.ndim(), {5}, {nact}, {2}, {nact}));
                // dshift(j2,j4) += -1 Rmat(j0,j1,j5,j2,j6,j7) * rdm3(j0,j1,j5,j4,j6,j7)
                dshift_contract::contract(-1.0, dshift_contract::dense(Rmat->data(), {1, 5, 3, 4, 2, 0}, nact), dshift_contract::dense(rdm3->data(), {1, 5, 3, 6, 2, 0}, nact), dshift_contract::matrix(dshift_out.element_ptr(nclo, nclo), dshift_out.ndim(), {4}, {nact}, {6}, {nact}));
                // dshift(j2,j6) += -1 Rmat(j0,j1,j5,j2,j6,j7) * rdm2(j0,j1,j5,j7)
                dshift_contract::contract(-1.0, dshift_contract::dense(Rmat->data(), {1, 5, 3, 4, 2, 0}, nact), dshift_contract::dense(rdm2->data(), {1, 5, 3, 0}, nact), dshift_contract::matrix(dshift_out.element_ptr(nclo, nclo), dshift_out.ndim(), {4}, {nact}, {2}, {nact}));
                // dshift(j2,j5) += 2 Rmat(j0,j1,j5,j2,j6,j7) * rdm2(j0,j1,j6,j7)
                dshift_contract::contract(2.0, dshift_contract::dense(Rmat->data(), {1, 5, 3, 4, 2, 0}, nact), dshift_contract::dense(rdm2->data(), {1, 5, 2, 0}, nact), dshift_contract::matrix(dshift_out.element_ptr(nclo, nclo), dshift_out.ndim(), {4}, {nact}, {3}, {nact}));
                // dshift(j3,j4) += -1 Rmat(j0,j6,j5,j2,j6,j7) * rdm3(j3,j4,j5,j2,j0,j7)
                dshift_contract::contract(-1.0, dshift_contract::dense(Rmat->data(), {1, 2, 3, 4, 2, 0}, nact), dshift_contract::dense(rdm3->data(), {6, 5, 3, 4, 1, 0}, nact), dshift_contract::matrix(dshift_out.element_ptr(nclo, nclo), dshift_out.ndim(), {6}, {nact}, {5}, {nact}));
                // dshift(j3,j5) += -1 Rmat(j0,j6,j5,j2,j6,j7) * rdm2(j3,j2,j0,j7)
                dshift_contract::contract(-1.0, dshift_contract::dense(Rmat->data(), {1, 2, 3, 4, 2, 0}, nact), dshift_contract::dense(rdm2->data(), {5, 4, 1, 0}, nact), dshift_contract::matrix(dshift_out.element_ptr(nclo, nclo), dshift_out.ndim(), {5}, {nact}, {3}, {nact}));
                // dshift(j2,j4) += -1 Rmat(j0,j6,j5,j2,j6,j7) * rdm2(j5,j4,j0,j7)
                dshift_contract::contract(-1.0, dshift_contract::dense(Rmat->data(), {1, 2, 3, 4, 2, 0}, nact), dshift_contract::dense(rdm2->data(), {3, 5, 1, 0}, nact), dshift_contract::matrix(dshift_out.element_ptr(nclo, nclo), dshift_out.ndim(), {4}, {nact}, {5}, {nact}));
                // dshift(j2,j5) += 2 Rmat(j0,j6,j5,j2,j6,j7) * rdm1(j0,j7)
                dshift_contract::contract(2.0, dshift_contract::dense(Rmat->data(), {1, 2, 3, 4, 2, 0}, nact), dshift_contract::dense(rdm1->data(), {1, 0}, nact), dshift_contract::matrix(dshift_out.element_ptr(nclo, nclo), dshift_out.ndim(), {4}, {nact}, {3}, {nact}));
                // dshift(j3,j4) += -1 Rmat(j0,j5,j5,j2,j6,j7) * rdm3(j0,j2,j3,j4,j6,j7)
                dshift_contract::contract(-1.0, dshift_contract::dense(Rmat->data(), {1, 3, 3, 4, 2, 0}, nact), dshift_contract::dense(rdm3->data(), {1, 4, 6, 5, 2, 0}, nact), dshift_contract::matrix(dshift_out.element_ptr(nclo, nclo), dshift_out.ndim(), {6}, {nact}, {5}, {nact}));
                // dshift(j3,j6) += -1 Rmat(j0,j5,j5,j2,j6,j7) * rdm2(j0,j2,j3,j7)
                dshift_contract::contract(-1.0, dshift_contract::dense(Rmat->data(), {1, 3, 3, 4, 2, 0}, nact), dshift_contract::dense(rdm2->data(), {1, 4, 5, 0}, nact), dshift_contract::matrix(dshift_out.element_ptr(nclo, nclo), dshift_out.ndim(), {5}, {nact}, {2}, {nact}));
                // dshift(j2,j4) += -1 Rmat(j0,j5,j5,j2,j6,j7) * rdm2(j0,j4,j6,j7)
                dshift_contract::contract(-1.0, dshift_contract::dense(Rmat->data(), {1, 3, 3, 4, 2, 0}, nact), dshift_contract::dense(rdm2->data(), {1, 5, 2, 0}, nact), dshift_contract::matrix(dshift_out.element_ptr(nclo, nclo), dshift_out.ndim(), {4}, {nact}, {5}, {nact}));
                // dshift(j2,j6) += -1 Rmat(j0,j5,j5,j2,j6,j7) * rdm1(j0,j7)
                dshift_contract::contract(-1.0, dshift_contract::dense(Rmat->data(), {1, 3, 3, 4, 2, 0}, nact), dshift_contract::dense(rdm1->data(), {1, 0}, nact), dshift_contract::matrix(dshift_out.element_ptr(nclo, nclo), dshift_out.ndim(), {4}, {nact}, {2}, {nact}));
                // dshift(j1,j4) += -1 Rmat(j0,j1,j5,j2,j6,j7) * rdm3(j0,j4,j5,j2,j6,j7)
                dshift_contract::contract(-1.0, dshift_contract::dense(Rmat->data(), {1, 5, 3, 4, 2, 0}, nact), dshift_contract::dense(rdm3->data(), {1, 6, 3, 4, 2, 0}, nact), dshift_contract::matrix(dshift_out.element_ptr(nclo, nclo), dshift_out.ndim(), {5}, {nact}, {6}, {nact}));
                // dshift(j1,j6) += -1 Rmat(j0,j1,j5,j2,j6,j7) * rdm2(j5,j2,j0,j7)
                dshift_contract::contract(-1.0, dshift_contract::dense(Rmat->data(), {1, 5, 3, 4, 2, 0}, nact), dshift_contract::dense(rdm2->data(), {3, 4, 1, 0}, nact), dshift_contract::matrix(dshift_out.element_ptr(nclo, nclo), dshift_out.ndim(), {5}, {nact}, {2}, {nact}));
                // dshift(j1,j5) += -1 Rmat(j0,j1,j5,j2,j6,j7) * rdm2(j0,j2,j6,j7)
                dshift_contract::contract(-1.0, dshift_contract::dense(Rmat->data(), {1, 5, 3, 4, 2, 0}, nact), dshift_contract::dense(rdm2->data(), {1, 4, 2, 0}, nact), dshift_contract::matrix(dshift_out.element_ptr(nclo, nclo), dshift_out.ndim(), {5}, {nact}, {3}, {nact}));
                // dshift(j1,j4) += -1 Rmat(j0,j1,j5,j6,j6,j7) * rdm2(j0,j4,j5,j7)
                dshift_contract::contract(-1.0, dshift_contract::dense(Rmat->data(), {1, 4, 3, 2, 2, 0}, nact), dshift_contract::dense(rdm2->data(), {1, 5, 3, 0}, nact), dshift_contract::matrix(dshift_out.element_ptr(nclo, nclo), dshift_out.ndim(), {4}, {nact}, {5}, {nact}));
                // dshift(j1,j5) += -1 Rmat(j0,j1,j5,j6,j6,j7) * rdm1(j0,j7)
                dshift_contract::contract(-1.0, dshift_contract::dense(Rmat->data(), {1, 4, 3, 2, 2, 0}, nact), dshift_contract::dense(rdm1->data(), {1, 0}, nact), dshift_contract::matrix(dshift_out.element_ptr(nclo, nclo), dshift_out.ndim(), {4}, {nact}, {3}, {nact}));
                // dshift(j1,j4) += 2 Rmat(j0,j1,j5,j5,j6,j7) * rdm2(j0,j4,j6,j7)
                dshift_contract::contract(2.0, dshift_contract::dense(Rmat->data(), {1, 4, 3, 3, 2, 0}, nact), dshift_contract::dense(rdm2->data(), {1, 5, 2, 0}, nact), dshift_contract::matrix(dshift_out.element_ptr(nclo, nclo), dshift_out.ndim(), {4}, {nact}, {5}, {nact}));
                // dshift(j1,j6) += 2 Rmat(j0,j1,j5,j5,j6,j7) * rdm1(j0,j7)
                dshift_contract::contract(2.0, dshift_contract::dense(Rmat->data(), {1, 4, 3, 3, 2, 0}, nact), dshift_contract::dense(rdm1->data(), {1, 0}, nact), dshift_contract::matrix(dshift_out.element_ptr(nclo, nclo), dshift_out.ndim(), {4}, {nact}, {2}, {nact}));
                // dshift(j3,j4) += 2 Rmat(j0,j6,j5,j5,j6,j7) * rdm2(j3,j4,j0,j7)
                dshift_contract::contract(2.0, dshift_contract::dense(Rmat->data(), {1, 2, 3, 3, 2, 0}, nact), dshift_contract::dense(rdm2->data(), {5, 4, 1, 0}, nact), dshift_contract::matrix(dshift_out.element_ptr(nclo, nclo), dshift_out.ndim(), {5}, {nact}, {4}, {nact}));
                // dshift(j3,j4) += -1 Rmat(j0,j5,j5,j6,j6,j7) * rdm2(j3,j4,j0,j7)
                dshift_contract::contract(-1.0, dshift_contract::dense(Rmat->data(), {1, 3, 3, 2, 2, 0}, nact), dshift_contract::dense(rdm2->data(), {5, 4, 1, 0}, nact), dshift_contract::matrix(dshift_out.element_ptr(nclo, nclo), dshift_out.ndim(), {5}, {nact}, {4}, {nact}));
                if (use_ci) {
                // e3[js,is](j0,j1,j5,j2,j3,j7) += -2 Rmat(j0,j1,j5,j2,j6,j7) * fockact_(j3,j6)
                dshift_contract::contract(-2.0, dshift_contract::dense(Rmat->data(), {1, 5, 3, 4, 2, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {6}, {nact}, {2}, {nact}), dshift_contract::dense(e3_ptr->data(), {1, 5, 3, 4, 6, 0}, nact));
                // e3[js,is](j0,j1,j3,j2,j6,j7) += -2 Rmat(j0,j1,j5,j2,j6,j7) * fockact_(j3,j5)
                dshift_contract::contract(-2.0, dshift_contract::dense(Rmat->data(), {1, 5, 3, 4, 2, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {6}, {nact}, {3}, {nact}), dshift_contract::dense(e3_ptr->data(), {1, 5, 6, 4, 2, 0}, nact));
                // e3[js,is](j0,j1,j3,j4,j5,j7) += -2 Rmat(j0,j1,j5,j6,j6,j7) * fockact_(j3,j4)
                dshift_contract::contract(-2.0, dshift_contract::dense(Rmat->data(), {1, 4, 3, 2, 2, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {6}, {nact}, {5}, {nact}), dshift_contract::dense(e3_ptr->data(), {1, 4, 6, 5, 3, 0}, nact));
                // e2[js,is](j0,j1,j3,j7) += -2 Rmat(j0,j1,j5,j6,j6,j7) * fockact_(j3,j5)
                dshift_contract::contract(-2.0, dshift_contract::dense(Rmat->data(), {1, 4, 3, 2, 2, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {5}, {nact}, {3}, {nact}), dshift_contract::dense(e2_ptr->data(), {1, 4, 5, 0}, nact));
                // e3[js,is](j0,j1,j3,j4,j6,j7) += 4 Rmat(j0,j1,j5,j5,j6,j7) * fockact_(j3,j4)
                dshift_contract::contract(4.0, dshift_contract::dense(Rmat->data(), {1, 4, 3, 3, 2, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {6}, {nact}, {5}, {nact}), dshift_contract::dense(e3_ptr->data(), {1, 4, 6, 5, 2, 0}, nact));
                // e2[js,is](j0,j1,j3,j7) += 4 Rmat(j0,j1,j5,j5,j6,j7) * fockact_(j3,j6)
                dshift_contract::contract(4.0, dshift_contract::dense(Rmat->data(), {1, 4, 3, 3, 2, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {5}, {nact}, {2}, {nact}), dshift_contract::dense(e2_ptr->data(), {1, 4, 5, 0}, nact));
                // e3[js,is](j0,j1,j5,j4,j6,j7) += -2 Rmat(j0,j1,j5,j2,j6,j7) * fockact_(j2,j4)
                dshift_contract::contract(-2.0, dshift_contract::dense(Rmat->data(), {1, 5, 3, 4, 2, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {4}, {nact}, {6}, {nact}), dshift_contract::dense(e3_ptr->data(), {1, 5, 3, 6, 2, 0}, nact));
                // e2[js,is](j0,j1,j5,j7) += -2 Rmat(j0,j1,j5,j2,j6,j7) * fockact_(j2,j6)
                dshift_contract::contract(-2.0, dshift_contract::dense(Rmat->data(), {1, 5, 3, 4, 2, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {4}, {nact}, {2}, {nact}), dshift_contract::dense(e2_ptr->data(), {1, 5, 3, 0}, nact));
                // e2[js,is](j0,j1,j6,j7) += 4 Rmat(j0,j1,j5,j2,j6,j7) * fockact_(j2,j5)
                dshift_contract::contract(4.0, dshift_contract::dense(Rmat->data(), {1, 5, 3, 4, 2, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {4}, {nact}, {3}, {nact}), dshift_contract::dense(e2_ptr->data(), {1, 5, 2, 0}, nact));
                // e3[js,is](j3,j4,j5,j2,j0,j7) += -2 Rmat(j0,j6,j5,j2,j6,j7) * fockact_(j3,j4)
                dshift_contract::contract(-2.0, dshift_contract::dense(Rmat->data(), {1, 2, 3, 4, 2, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {6}, {nact}, {5}, {nact}), dshift_contract::dense(e3_ptr->data(), {6, 5, 3, 4, 1, 0}, nact));
                // e2[js,is](j3,j2,j0,j7) += -2 Rmat(j0,j6,j5,j2,j6,j7) * fockact_(j3,j5)
                dshift_contract::contract(-2.0, dshift_contract::dense(Rmat->data(), {1, 2, 3, 4, 2, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {5}, {nact}, {3}, {nact}), dshift_contract::dense(e2_ptr->data(), {5, 4, 1, 0}, nact));
                // e2[js,is](j5,j4,j0,j7) += -2 Rmat(j0,j6,j5,j2,j6,j7) * fockact_(j2,j4)
                dshift_contract::contract(-2.0, dshift_contract::dense(Rmat->data(), {1, 2, 3, 4, 2, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {4}, {nact}, {5}, {nact}), dshift_contract::dense(e2_ptr->data(), {3, 5, 1, 0}, nact));
                // e1[js,is](j0,j7) += 4 Rmat(j0,j6,j5,j2,j6,j7) * fockact_(j2,j5)
                dshift_contract::contract(4.0, dshift_contract::dense(Rmat->data(), {1, 2, 3, 4, 2, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {4}, {nact}, {3}, {nact}), dshift_contract::dense(e1_ptr->data(), {1, 0}, nact));
                // e3[js,is](j0,j2,j3,j4,j6,j7) += -2 Rmat(j0,j5,j5,j2,j6,j7) * fockact_(j3,j4)
                dshift_contract::contract(-2.0, dshift_contract::dense(Rmat->data(), {1, 3, 3, 4, 2, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {6}, {nact}, {5}, {nact}), dshift_contract::dense(e3_ptr->data(), {1, 4, 6, 5, 2, 0}, nact));
                // e2[js,is](j0,j2,j3,j7) += -2 Rmat(j0,j5,j5,j2,j6,j7) * fockact_(j3,j6)
                dshift_contract::contract(-2.0, dshift_contract::dense(Rmat->data(), {1, 3, 3, 4, 2, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {5}, {nact}, {2}, {nact}), dshift_contract::dense(e2_ptr->data(), {1, 4, 5, 0}, nact));
                // e2[js,is](j0,j4,j6,j7) += -2 Rmat(j0,j5,j5,j2,j6,j7) * fockact_(j2,j4)
                dshift_contract::contract(-2.0, dshift_contract::dense(Rmat->data(), {1, 3, 3, 4, 2, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {4}, {nact}, {5}, {nact}), dshift_contract::dense(e2_ptr->data(), {1, 5, 2, 0}, nact));
                // e1[js,is](j0,j7) += -2 Rmat(j0,j5,j5,j2,j6,j7) * fockact_(j2,j6)
                dshift_contract::contract(-2.0, dshift_contract::dense(Rmat->data(), {1, 3, 3, 4, 2, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {4}, {nact}, {2}, {nact}), dshift_contract::dense(e1_ptr->data(), {1, 0}, nact));
                // e3[js,is](j0,j4,j5,j2,j6,j7) += -2 Rmat(j0,j1,j5,j2,j6,j7) * fockact_(j1,j4)
                dshift_contract::contract(-2.0, dshift_contract::dense(Rmat->data(), {1, 5, 3, 4, 2, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {5}, {nact}, {6}, {nact}), dshift_contract::dense(e3_ptr->data(), {1, 6, 3, 4, 2, 0}, nact));
                // e2[js,is](j5,j2,j0,j7) += -2 Rmat(j0,j1,j5,j2,j6,j7) * fockact_(j1,j6)
                dshift_contract::contract(-2.0, dshift_contract::dense(Rmat->data(), {1, 5, 3, 4, 2, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {5}, {nact}, {2}, {nact}), dshift_contract::dense(e2_ptr->data(), {3, 4, 1, 0}, nact));
                // e2[js,is](j0,j2,j6,j7) += -2 Rmat(j0,j1,j5,j2,j6,j7) * fockact_(j1,j5)
                dshift_contract::contract(-2.0, dshift_contract::dense(Rmat->data(), {1, 5, 3, 4, 2, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {5}, {nact}, {3}, {nact}), dshift_contract::dense(e2_ptr->data(), {1, 4, 2, 0}, nact));
                // e2[js,is](j0,j4,j5,j7) += -2 Rmat(j0,j1,j5,j6,j6,j7) * fockact_(j1,j4)
                dshift_contract::contract(-2.0, dshift_contract::dense(Rmat->data(), {1, 4, 3, 2, 2, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {4}, {nact}, {5}, {nact}), dshift_contract::dense(e2_ptr->data(), {1, 5, 3, 0}, nact));
                // e1[js,is](j0,j7) += -2 Rmat(j0,j1,j5,j6,j6,j7) * fockact_(j1,j5)
                dshift_contract::contract(-2.0, dshift_contract::dense(Rmat->data(), {1, 4, 3, 2, 2, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {4}, {nact}, {3}, {nact}), dshift_contract::dense(e1_ptr->data(), {1, 0}, nact));
                // e2[js,is](j0,j4,j6,j7) += 4 Rmat(j0,j1,j5,j5,j6,j7) * fockact_(j1,j4)
                dshift_contract::contract(4.0, dshift_contract::dense(Rmat->data(), {1, 4, 3, 3, 2, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {4}, {nact}, {5}, {nact}), dshift_contract::dense(e2_ptr->data(), {1, 5, 2, 0}, nact));
                // e1[js,is](j0,j7) += 4 Rmat(j0,j1,j5,j5,j6,j7) * fockact_(j1,j6)
                dshift_contract::contract(4.0, dshift_contract::dense(Rmat->data(), {1, 4, 3, 3, 2, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {4}, {nact}, {2}, {nact}), dshift_contract::dense(e1_ptr->data(), {1, 0}, nact));
                // e2[js,is](j3,j4,j0,j7) += 4 Rmat(j0,j6,j5,j5,j6,j7) * fockact_(j3,j4)
                dshift_contract::contract(4.0, dshift_contract::dense(Rmat->data(), {1, 2, 3, 3, 2, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {5}, {nact}, {4}, {nact}), dshift_contract::dense(e2_ptr->data(), {5, 4, 1, 0}, nact));
                // e2[js,is](j3,j4,j0,j7) += -2 Rmat(j0,j5,j5,j6,j6,j7) * fockact_(j3,j4)
                dshift_contract::contract(-2.0, dshift_contract::dense(Rmat->data(), {1, 3, 3, 2, 2, 0}, nact), dshift_contract::matrix(fockact_->data(), fockact_->ndim(), {5}, {nact}, {4}, {nact}), dshift_contract::dense(e2_ptr->data(), {5, 4, 1, 0}, nact));
                }
              }
            }
        };
        if (outer_rist > 1) {
          ::bagel::thread_budget::ScopedNestedBudget nested(outer_rist, inner_rist);
          ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
          #pragma omp parallel num_threads(outer_rist) proc_bind(spread)
#endif
          {
            ::bagel::thread_budget::ScopedWorkerBudget wb(inner_rist);
#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 1)
#endif
            for (int is = 0; is < static_cast<int>(nstates); ++is) {
              if (exc.has_exception()) continue;
              exc.run([&]() {
                run_rist_pair(is, is, loc_dshift[is], *sz_v[is], lx_v[is], lq_v[is],
                              rdm_st[is], e1_v[is], e2_v[is], e3_v[is], e4_v[is]);
              });
            }
          }
          exc.rethrow_if_any();
          for (size_t s = 0; s != nstates; ++s)
            *dshift += loc_dshift[s];
        } else {
          for (size_t is = 0; is != nstates; ++is) {
            shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(is) : smallzall->at(0);
            const Matrix* largeq_ptr = (!use_fast_dshift || use_ci) ? (info_->sssr() ? largeqall->at(is).get() : largeqall->at(0).get()) : nullptr;
            const Matrix* largex_ptr = !use_fast_dshift ? (info_->sssr() ? largexall->at(is).get() : largexall->at(0).get()) : nullptr;
            for (size_t js = 0; js != nstates; ++js) {
              if (info_->sssr() && is != js) continue;
              run_rist_pair(is, js, *dshift, *smallz, largex_ptr, largeq_ptr,
                            feed_rdm_cached(js, is, direct4_weights == nullptr),
                            use_ci ? e1->at(js, is).get() : nullptr,
                            use_ci ? e2->at(js, is).get() : nullptr,
                            use_ci ? e3->at(js, is).get() : nullptr,
                            e4->at(js, is).get());
            }
          }
        }
        }
        }
        timer.tick_print("dshift rist");
        break;
      case Excitations::aibj:
        if (use_fast_dshift && state_par_dshift) {
          vector<const Tensor_<double>*> t_v(nstates), l_v(nstates);
          for (int st = 0; st < nstates; ++st) {
            t_v[st] = t_orthogonal_->data(st)->at(iext).get();
            l_v[st] = l_orthogonal_->data(st)->at(iext).get();
          }
          run_stage1_par(0, [&](int st, Matrix& dshift_out) {
            if (t_v[st] && l_v[st] && t_v[st]->allocated() && l_v[st]->allocated())
              fast_dshift_aibj(*t_v[st], *l_v[st], t_orthogonal_->closed(), t_orthogonal_->virt(),
                               ncore, shift2, dshift_out, nimag[st], nimag[st]);
          });
        } else {
        for (int istate = 0; istate != nstates; ++istate) { // state of T
          for (int is = 0; is != nstates; ++is) {
            if (info_->sssr() && is != istate) continue;
            const int pos = iext + (info_->sssr() ? 0 : is);
            const shared_ptr<Tensor_<double>> l = l_orthogonal_->data(istate)->at(pos);
            const shared_ptr<Tensor_<double>> t = t_orthogonal_->data(istate)->at(pos);
            if (!t || !l || !t->allocated() || !l->allocated()) continue;
            if (use_fast_dshift) {
              fast_dshift_aibj(*t, *l, t_orthogonal_->closed(), t_orthogonal_->virt(),
                               ncore, shift2, *dshift, nimag[istate], nimag[is]);
              continue;
            }
            const shared_ptr<Tensor_<double>> d = t_orthogonal_->denom(istate)->at(pos);
            for (auto& i3 : t_orthogonal_->virt())
              for (auto& i2 : t_orthogonal_->closed())
                for (auto& i1 : t_orthogonal_->virt())
                  for (auto& i0 : t_orthogonal_->closed()) {
                    if (!t->is_local(i0, i1, i2, i3)) continue;
                    const unique_ptr<double[]> amplitude = t->get_block(i0, i1, i2, i3);
                    const unique_ptr<double[]> lambda    = l->get_block(i0, i1, i2, i3);
                    const unique_ptr<double[]> denom     = d->get_block(i0, i1, i2, i3);
                    unique_ptr<double[]> lcovar          = l->get_block(i0, i1, i2, i3);
                    {
                      const unique_ptr<double[]> lambda2    = l->get_block(i0, i3, i2, i1);
                      sort_indices<0,3,2,1,8,1,-4,1>(lambda2, lcovar, i0.size(), i3.size(), i2.size(), i1.size());
                    }
                    for (size_t j3 = i3.offset(), jall = 0; j3 != i3.offset()+i3.size(); ++j3) {
                      const size_t j3i = j3 - ncore;
                      for (size_t j2 = i2.offset(); j2 != i2.offset()+i2.size(); ++j2) {
                        const size_t j2i = j2 - ncore;
                        for (size_t j1 = i1.offset(); j1 != i1.offset()+i1.size(); ++j1) {
                          const size_t j1i = j1 - ncore;
                          for (size_t j0 = i0.offset(); j0 != i0.offset()+i0.size(); ++j0, ++jall) {
                            const size_t j0i = j0 - ncore;
                            const double Lambda = shift2 * lcovar[jall] * amplitude[jall];
                            dshift->element(j0i, j0i) += Lambda;
                            dshift->element(j1i, j1i) -= Lambda;
                            dshift->element(j2i, j2i) += Lambda;
                            dshift->element(j3i, j3i) -= Lambda;
                            nimag[istate] += Lambda;
                            nimag[is] -= Lambda;
                          }
                        }
                      }
                    }
                  }
          }
        }
        }
        timer.tick_print("dshift aibj");
        break;
    }
  }
  dshift->allreduce();
  for (size_t is = 0; is != nstates; ++is)
    for (size_t js = 0; js != nstates; ++js)
      if (!info_->sssr() || is == js) {
        if (use_ci) {
          e1->at(is,js)->allreduce();
          e2->at(is,js)->allreduce();
          e3->at(is,js)->allreduce();
        }
        e4->at(is,js)->allreduce();
        // e4_ss = 2*(R_arst - R_rist). Each rank receives the same summed weight.
        if (direct4_weights)
          direct4_weights->at(is)->ax_plus_y(0.5, *e4->at(is,js));
      }
  mpi__->allreduce(nimag.data(), nimag.size());

  return tie(dshift, e1, e2, e3, e4, nimag);
}

#endif
