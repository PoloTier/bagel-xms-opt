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
#include <mutex>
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
      std::cout << "DSHIFT_FAST active (omp_fused_arbs_arbi_airj_aibj)" << std::endl;
    });
  }
  return enabled;
}

template<typename... Args>
inline size_t dshift_block_offset(const Tensor_<double>& t, const Args&... idx) {
  return std::get<1>(t.storage_window().locate(generate_hash_key(idx...)));
}

void fast_dshift_simple2(
    const Tensor_<double>& t, const Tensor_<double>& l,
    const Tensor_<double>* d, const CASPT2::DenominatorView* dview,
    const int istate, const int iext,
    const IndexRange& interm, const IndexRange& r0, const IndexRange& r1,
    const double s0, const double s1,
    const size_t ncore, const double shift2,
    Matrix& dshift, Matrix& smallz, Matrix& largey, Matrix& largeq, double& nimag_st) {
  const long nint = interm.size();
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
  const double* phi_ptr = dview ? dview->phi_ptr(istate, iext) : nullptr;
  const size_t nmo = dshift.ndim();
  const int nth = ::bagel::thread_budget::worker_threads();
  const int nthreads = (nth > 1 && tiles.size() >= 4) ? nth : 1;

  vector<vector<double>> loc_dshift(nthreads, vector<double>(nmo, 0.0));
  vector<vector<double>> loc_smallz(nthreads, vector<double>(nint, 0.0));
  vector<vector<double>> loc_largey(nthreads, vector<double>(nint * nint, 0.0));
  vector<vector<double>> loc_largeq(nthreads, vector<double>(nint * nint, 0.0));
  vector<double> loc_nimag(nthreads, 0.0);

#ifdef _OPENMP
  #pragma omp parallel num_threads(nthreads) proc_bind(close) if(nthreads > 1)
#endif
  {
#ifdef _OPENMP
    const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
    const int tid = 0;
#endif
#ifdef HAVE_MKL_H
    const int old_mkl = (nthreads > 1) ? mkl_set_num_threads_local(1) : 0;
#endif
    double* ds = loc_dshift[tid].data();
    double* sz_d = loc_smallz[tid].data();
    double* ly = loc_largey[tid].data();
    double* lq = loc_largeq[tid].data();
    double nm = 0.0;
    vector<double> T, L, Y, Z, XT(nint * nint);
    const int n = static_cast<int>(nint);
    const double one = 1.0, zero = 0.0, minus = -shift2;

#ifdef _OPENMP
    #pragma omp for schedule(dynamic, 1)
#endif
    for (size_t idx = 0; idx < tiles.size(); ++idx) {
      const Index& i0 = tiles[idx].i0;
      const Index& i1 = tiles[idx].i1;
      const size_t n0 = i0.size(), n1 = i1.size();
      const size_t ncol = n0 * n1;
      const size_t matsz = static_cast<size_t>(nint) * ncol;
      if (T.size() < matsz) { T.resize(matsz); L.resize(matsz); Y.resize(matsz); Z.resize(matsz); }

      for (auto& io : interm) {
        const size_t rows = io.size(), off = io.offset();
        const size_t boff = dshift_block_offset(t, io, i0, i1);
        const double* tp = tb + boff;
        const double* lp = lb + boff;
        const double* dp = db ? (db + boff) : nullptr;
        const double* pp = phi_ptr ? (phi_ptr + off) : nullptr;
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
            for (size_t r = 0; r < rows; ++r) {
              const double tv = tp[src0 + r];
              const double lv = lp[src0 + r];
              const double dv = pp ? (eo + pp[r]) : dp[src0 + r];
              T[dst0 + r] = tv;
              L[dst0 + r] = lv;
              Y[dst0 + r] = tv * dv;
              Z[dst0 + r] = lv * dv;
              const double lam = shift2 * lv * tv;
              sum0 += lam;
              sz_d[off + r] -= lam;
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
        dgemm_("N", "T", n, n, k, shift2, Z.data(), n, T.data(), n, zero, XT.data(), n);
        for (size_t q = 0; q < static_cast<size_t>(nint * nint); ++q) {
          ly[q] += XT[q];
          lq[q] += XT[q];
        }
        dgemm_("N", "T", n, n, k, minus, L.data(), n, Y.data(), n, one, ly, n);
        dgemm_("N", "T", n, n, k, shift2, T.data(), n, Z.data(), n, one, lq, n);
      }
    }
    loc_nimag[tid] = nm;
#ifdef HAVE_MKL_H
    if (nthreads > 1) mkl_set_num_threads_local(old_mkl);
#endif
  }

  for (int tid = 0; tid < nthreads; ++tid) {
    for (size_t p = 0; p < nmo; ++p)
      dshift.element(p, p) += loc_dshift[tid][p];
    for (long r = 0; r < nint; ++r)
      smallz.element(r, r) += loc_smallz[tid][r];
    double* ly_out = largey.data();
    double* lq_out = largeq.data();
    const size_t nn = static_cast<size_t>(nint * nint);
    for (size_t q = 0; q < nn; ++q) {
      ly_out[q] += loc_largey[tid][q];
      lq_out[q] += loc_largeq[tid][q];
    }
    nimag_st += loc_nimag[tid];
  }
}

void fast_dshift_simple1(
    const Tensor_<double>& t, const Tensor_<double>& l,
    const Tensor_<double>* d, const CASPT2::DenominatorView* dview,
    const int istate, const int iext,
    const IndexRange& interm, const IndexRange& r0,
    const double s0,
    const size_t ncore, const double shift2,
    Matrix& dshift, Matrix& smallz, Matrix& largey, Matrix& largeq, double& nimag_st) {
  const long nint = interm.size();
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
  const double* phi_ptr = dview ? dview->phi_ptr(istate, iext) : nullptr;
  const size_t nmo = dshift.ndim();
  const int nth = ::bagel::thread_budget::worker_threads();
  const int nthreads = (nth > 1 && tiles.size() >= 4) ? nth : 1;

  vector<vector<double>> loc_dshift(nthreads, vector<double>(nmo, 0.0));
  vector<vector<double>> loc_smallz(nthreads, vector<double>(nint, 0.0));
  vector<vector<double>> loc_largey(nthreads, vector<double>(nint * nint, 0.0));
  vector<vector<double>> loc_largeq(nthreads, vector<double>(nint * nint, 0.0));
  vector<double> loc_nimag(nthreads, 0.0);

#ifdef _OPENMP
  #pragma omp parallel num_threads(nthreads) proc_bind(close) if(nthreads > 1)
#endif
  {
#ifdef _OPENMP
    const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
    const int tid = 0;
#endif
#ifdef HAVE_MKL_H
    const int old_mkl = (nthreads > 1) ? mkl_set_num_threads_local(1) : 0;
#endif
    double* ds = loc_dshift[tid].data();
    double* sz_d = loc_smallz[tid].data();
    double* ly = loc_largey[tid].data();
    double* lq = loc_largeq[tid].data();
    double nm = 0.0;
    vector<double> T, L, Y, Z, XT(nint * nint);
    const int n = static_cast<int>(nint);
    const double one = 1.0, zero = 0.0, minus = -shift2;

#ifdef _OPENMP
    #pragma omp for schedule(dynamic, 1)
#endif
    for (size_t idx = 0; idx < tiles.size(); ++idx) {
      const Index& i0 = tiles[idx];
      const size_t n0 = i0.size();
      const size_t matsz = static_cast<size_t>(nint) * n0;
      if (T.size() < matsz) { T.resize(matsz); L.resize(matsz); Y.resize(matsz); Z.resize(matsz); }

      for (auto& io : interm) {
        const size_t rows = io.size(), off = io.offset();
        const size_t boff = dshift_block_offset(t, io, i0);
        const double* tp = tb + boff;
        const double* lp = lb + boff;
        const double* dp = db ? (db + boff) : nullptr;
        const double* pp = phi_ptr ? (phi_ptr + off) : nullptr;
        for (size_t c0 = 0; c0 < n0; ++c0) {
          const size_t j0i = i0.offset() + c0 - ncore;
          const double eo = eig_ptr ? (-s0 * eig_ptr[i0.offset() + c0] - e0_state) : 0.0;
          const size_t src0 = rows * c0;
          const size_t dst0 = off + static_cast<size_t>(nint) * c0;
          double sum0 = 0.0;
          for (size_t r = 0; r < rows; ++r) {
            const double tv = tp[src0 + r];
            const double lv = lp[src0 + r];
            const double dv = pp ? (eo + pp[r]) : dp[src0 + r];
            T[dst0 + r] = tv;
            L[dst0 + r] = lv;
            Y[dst0 + r] = tv * dv;
            Z[dst0 + r] = lv * dv;
            const double lam = shift2 * lv * tv;
            sum0 += lam;
            sz_d[off + r] -= lam;
          }
          ds[j0i] += s0 * sum0;
          nm -= sum0;
        }
      }
      const int k = static_cast<int>(n0);
      if (n > 0 && k > 0) {
        dgemm_("N", "T", n, n, k, shift2, Z.data(), n, T.data(), n, zero, XT.data(), n);
        for (size_t q = 0; q < static_cast<size_t>(nint * nint); ++q) {
          ly[q] += XT[q];
          lq[q] += XT[q];
        }
        dgemm_("N", "T", n, n, k, minus, L.data(), n, Y.data(), n, one, ly, n);
        dgemm_("N", "T", n, n, k, shift2, T.data(), n, Z.data(), n, one, lq, n);
      }
    }
    loc_nimag[tid] = nm;
#ifdef HAVE_MKL_H
    if (nthreads > 1) mkl_set_num_threads_local(old_mkl);
#endif
  }

  for (int tid = 0; tid < nthreads; ++tid) {
    for (size_t p = 0; p < nmo; ++p)
      dshift.element(p, p) += loc_dshift[tid][p];
    for (long r = 0; r < nint; ++r)
      smallz.element(r, r) += loc_smallz[tid][r];
    double* ly_out = largey.data();
    double* lq_out = largeq.data();
    const size_t nn = static_cast<size_t>(nint * nint);
    for (size_t q = 0; q < nn; ++q) {
      ly_out[q] += loc_largey[tid][q];
      lq_out[q] += loc_largeq[tid][q];
    }
    nimag_st += loc_nimag[tid];
  }
}

void fast_dshift_covar3(
    const Tensor_<double>& t, const Tensor_<double>& l,
    const Tensor_<double>* d, const CASPT2::DenominatorView* dview,
    const int istate, const int iext,
    const IndexRange& interm, const IndexRange& r0, const IndexRange& r1, const IndexRange& r2,
    const double s0, const double s1, const double s2,
    const size_t ncore, const double shift2,
    Matrix& dshift, Matrix& smallz, Matrix& largey, Matrix& largeq, double& nimag_st) {
  const long nint = interm.size();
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
  const double* phi_ptr = dview ? dview->phi_ptr(istate, iext) : nullptr;
  const size_t nmo = dshift.ndim();
  const int nth = ::bagel::thread_budget::worker_threads();
  const int nthreads = (nth > 1 && tiles.size() >= 4) ? nth : 1;

  vector<vector<double>> loc_dshift(nthreads, vector<double>(nmo, 0.0));
  vector<vector<double>> loc_smallz(nthreads, vector<double>(nint, 0.0));
  vector<vector<double>> loc_largey(nthreads, vector<double>(nint * nint, 0.0));
  vector<vector<double>> loc_largeq(nthreads, vector<double>(nint * nint, 0.0));
  vector<double> loc_nimag(nthreads, 0.0);

#ifdef _OPENMP
  #pragma omp parallel num_threads(nthreads) proc_bind(close) if(nthreads > 1)
#endif
  {
#ifdef _OPENMP
    const int tid = (nthreads > 1) ? omp_get_thread_num() : 0;
#else
    const int tid = 0;
#endif
#ifdef HAVE_MKL_H
    const int old_mkl = (nthreads > 1) ? mkl_set_num_threads_local(1) : 0;
#endif
    double* ds = loc_dshift[tid].data();
    double* sz_d = loc_smallz[tid].data();
    double* ly = loc_largey[tid].data();
    double* lq = loc_largeq[tid].data();
    double nm = 0.0;
    vector<double> T, Lo, To, X, Y, Z, XT(nint * nint);
    const int n = static_cast<int>(nint);
    const double one = 1.0, zero = 0.0, minus = -shift2;

#ifdef _OPENMP
    #pragma omp for schedule(dynamic, 1)
#endif
    for (size_t idx = 0; idx < tiles.size(); ++idx) {
      const Index& i0 = tiles[idx].i0;
      const Index& i1 = tiles[idx].i1;
      const Index& i2 = tiles[idx].i2;
      const size_t n0 = i0.size(), n1 = i1.size(), n2 = i2.size();
      const size_t ncol = n0 * n1 * n2;
      const size_t matsz = static_cast<size_t>(nint) * ncol;
      if (T.size() < matsz) {
        T.resize(matsz); Lo.resize(matsz); To.resize(matsz);
        X.resize(matsz); Y.resize(matsz); Z.resize(matsz);
      }

      for (auto& io : interm) {
        const size_t rows = io.size(), off = io.offset();
        const size_t boff = dshift_block_offset(t, io, i0, i1, i2);
        const size_t swoff = dshift_block_offset(t, io, i2, i1, i0);
        const double* tp = tb + boff;
        const double* lp = lb + boff;
        const double* dp = db ? (db + boff) : nullptr;
        const double* pp = phi_ptr ? (phi_ptr + off) : nullptr;
        const double* tswp = tb + swoff;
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
              for (size_t r = 0; r < rows; ++r) {
                const double tv = tp[src0 + r];
                const double lv = lp[src0 + r];
                const double dv = pp ? (eo + pp[r]) : dp[src0 + r];
                const double lov = 2.0 * lv - lswp[sw0 + r];
                const double tov = 2.0 * tv - tswp[sw0 + r];
                T[dst0 + r] = tv;
                Lo[dst0 + r] = lov;
                To[dst0 + r] = tov;
                X[dst0 + r] = lov * dv;
                Y[dst0 + r] = tv * dv;
                Z[dst0 + r] = lv * dv;
                const double lam = shift2 * lov * tv;
                sum0 += lam;
                sz_d[off + r] -= lam;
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
        dgemm_("N", "T", n, n, k, shift2, X.data(), n, T.data(), n, zero, XT.data(), n);
        for (size_t q = 0; q < static_cast<size_t>(nint * nint); ++q) {
          ly[q] += XT[q];
          lq[q] += XT[q];
        }
        dgemm_("N", "T", n, n, k, minus, Lo.data(), n, Y.data(), n, one, ly, n);
        dgemm_("N", "T", n, n, k, shift2, To.data(), n, Z.data(), n, one, lq, n);
      }
    }
    loc_nimag[tid] = nm;
#ifdef HAVE_MKL_H
    if (nthreads > 1) mkl_set_num_threads_local(old_mkl);
#endif
  }

  for (int tid = 0; tid < nthreads; ++tid) {
    for (size_t p = 0; p < nmo; ++p)
      dshift.element(p, p) += loc_dshift[tid][p];
    for (long r = 0; r < nint; ++r)
      smallz.element(r, r) += loc_smallz[tid][r];
    double* ly_out = largey.data();
    double* lq_out = largeq.data();
    const size_t nn = static_cast<size_t>(nint * nint);
    for (size_t q = 0; q < nn; ++q) {
      ly_out[q] += loc_largey[tid][q];
      lq_out[q] += loc_largeq[tid][q];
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
    }
    loc_nimag[tid] = nm;
  }

  for (int tid = 0; tid < nthreads; ++tid) {
    for (size_t p = 0; p < nmo; ++p)
      dshift.element(p, p) += loc_dshift[tid][p];
    nimag_istate += loc_nimag[tid];
    nimag_is -= loc_nimag[tid];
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
  map<pair<int,int>, FedRdms> feed_rdm_cache;
  const bool cache_feed_rdm = !legacy && dshift_contract::feed_rdm_cache_fits(nact, nstates, info_->sssr());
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
  const bool state_par_dshift = (opt_cfg.state_parallel != "off") && info_->sssr() && !legacy
      && mpi__ && mpi__->world_size() == 1 && nstates > 1;
  if (use_fast_dshift && !use_dview && state_par_dshift)
    t_orthogonal_->ensure_denom_materialized();

  auto run_stage1_par = [&](auto&& fn) {
    if (state_par_dshift) {
      const int total_p = ::bagel::thread_budget::total_threads();
      const size_t nmo = dshift->ndim();
      const size_t wbytes = nmo * nmo * sizeof(double) + 16ull * 1024ull * 1024ull;
      const auto sched = ::bagel::thread_budget::choose_state_schedule(
          static_cast<int>(nstates), total_p, wbytes,
          opt_cfg.state_memory_mb * 1024ull * 1024ull,
          opt_cfg.state_teams, opt_cfg.state_inner_threads);
      if (sched.outer_teams > 1) {
        vector<Matrix> loc_dshift;
        loc_dshift.reserve(nstates);
        for (size_t s = 0; s != nstates; ++s)
          loc_dshift.emplace_back(nmo, nmo, true);
        ::bagel::thread_budget::ScopedNestedBudget nested(sched.outer_teams, sched.inner_threads);
#ifdef _OPENMP
        #pragma omp parallel num_threads(sched.outer_teams) proc_bind(spread)
#endif
        {
          ::bagel::thread_budget::ScopedWorkerBudget wb(sched.inner_threads);
#ifdef _OPENMP
          #pragma omp for schedule(dynamic, 1)
#endif
          for (int istate = 0; istate < static_cast<int>(nstates); ++istate)
            fn(istate, loc_dshift[istate]);
        }
        for (size_t s = 0; s != nstates; ++s)
          *dshift += loc_dshift[s];
        return;
      }
    }
    for (int istate = 0; istate != static_cast<int>(nstates); ++istate)
      fn(istate, *dshift);
  };

  for (int iext = Excitations::arbs; iext != Excitations::total; ++iext) {
    auto smallzall = make_shared<Vec<Matrix>>();
    auto largexall = make_shared<Vec<Matrix>>();
    auto largeyall = make_shared<Vec<Matrix>>();
    auto largeqall = make_shared<Vec<Matrix>>();

    for (int istate = 0; istate != nstates; ++istate) {
      if (!info_->sssr() && istate != 0) continue;        // if ms-mr, only one needed
      const size_t interm_size = (iext != Excitations::aibj) ? t_orthogonal_->shalf(iext, istate).ndim() : 1;
      auto temp = make_shared<Matrix>(interm_size, interm_size, mpi__->world_size() == 1);
      smallzall->emplace(istate, temp->copy());
      largexall->emplace(istate, temp->copy());
      largeyall->emplace(istate, temp->copy());
      largeqall->emplace(istate, temp->copy());
    }

    switch (iext) {
      case Excitations::arbs:
        for (int istate = 0; istate != nstates; ++istate) { // state of T
          const shared_ptr<Tensor_<double>> l = l_orthogonal_->data(istate)->at(iext);
          const shared_ptr<Tensor_<double>> t = t_orthogonal_->data(istate)->at(iext);

          const size_t dataindex = info_->sssr() ? iext + istate * Excitations::total : iext;
          shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(istate) : smallzall->at(0);
          shared_ptr<Matrix> largey = info_->sssr() ? largeyall->at(istate) : largeyall->at(0);
          shared_ptr<Matrix> largeq = info_->sssr() ? largeqall->at(istate) : largeqall->at(0);

          // smith_accel: amplitude-pair terms as dgemm over all intermediate tiles (pair block below kept for legacy mode)
          if (use_fast_dshift) {
            const Tensor_<double>* dp_raw = use_dview ? nullptr : t_orthogonal_->denom(istate)->at(iext).get();
            fast_dshift_simple2(*t, *l, dp_raw, dview.get(), istate, iext,
                                t_orthogonal_->interm(dataindex), t_orthogonal_->virt(), t_orthogonal_->virt(),
                                -1.0, -1.0, ncore, shift2, *dshift, *smallz, *largey, *largeq, nimag[istate]);
            continue;
          }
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
        for (int istate = 0; istate != nstates; ++istate) {
          if (!info_->sssr() && istate != 0) continue;
          smallzall->at(istate)->allreduce();
          largeyall->at(istate)->allreduce();
          largeqall->at(istate)->allreduce();

          shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(istate) : smallzall->at(0);
          shared_ptr<Matrix> largex = info_->sssr() ? largexall->at(istate) : largexall->at(0);
          shared_ptr<Matrix> largey = info_->sssr() ? largeyall->at(istate) : largeyall->at(0);

          const size_t interm_size = t_orthogonal_->shalf(iext, istate).ndim();

          for (size_t j0o = 0; j0o != interm_size; ++j0o) {
            for (size_t j1o = 0; j1o != interm_size; ++j1o) {
              if (j1o == j0o) continue;
              const double fdiff = t_orthogonal_->phi(iext, istate, j1o) - t_orthogonal_->phi(iext, istate, j0o);
              smallz->element(j1o, j0o) = fabs(fdiff) > 1.0e-12 ? -0.5 * (largey->element(j1o, j0o) - largey->element(j0o, j1o)) / fdiff : 0.0;
            }
          }
          for (size_t j0o = 0; j0o != interm_size; ++j0o) {
            for (size_t j1o = 0; j1o != interm_size; ++j1o) {
              largex->element(j1o, j0o) = 0.25 * (largey->element(j1o, j0o) + 2.0 * smallz->element(j1o, j0o) * t_orthogonal_->phi(iext, istate, j1o))
                                        + 0.25 * (largey->element(j0o, j1o) + 2.0 * smallz->element(j0o, j1o) * t_orthogonal_->phi(iext, istate, j0o));
            }
          }
        }

        for (size_t is = 0; is != nstates; ++is) {
          shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(is) : smallzall->at(0);
          shared_ptr<Matrix> largey = info_->sssr() ? largeyall->at(is) : largeyall->at(0);
          shared_ptr<Matrix> largeq = info_->sssr() ? largeqall->at(is) : largeqall->at(0);
          shared_ptr<Matrix> largex = info_->sssr() ? largexall->at(is) : largexall->at(0);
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
              shared_ptr<Matrix> Pmat = use_ci ? make_shared<Matrix>((-2.0 * (*largex) + (*largeq)) % VmatI) : nullptr;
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
        for (int istate = 0; istate != nstates; ++istate) { // state of T
          const shared_ptr<Tensor_<double>> l = l_orthogonal_->data(istate)->at(iext);
          const shared_ptr<Tensor_<double>> t = t_orthogonal_->data(istate)->at(iext);

          const size_t dataindex = info_->sssr() ? iext + istate * Excitations::total : iext;
          shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(istate) : smallzall->at(0);
          shared_ptr<Matrix> largey = info_->sssr() ? largeyall->at(istate) : largeyall->at(0);
          shared_ptr<Matrix> largeq = info_->sssr() ? largeqall->at(istate) : largeqall->at(0);

          // smith_accel: amplitude-pair terms as dgemm over all intermediate tiles (pair block below kept for legacy mode)
          if (use_fast_dshift) {
            const Tensor_<double>* dp_raw = use_dview ? nullptr : t_orthogonal_->denom(istate)->at(iext).get();
            fast_dshift_covar3(*t, *l, dp_raw, dview.get(), istate, iext,
                               t_orthogonal_->interm(dataindex),
                               t_orthogonal_->virt(), t_orthogonal_->closed(), t_orthogonal_->virt(),
                               -1.0, +1.0, -1.0,
                               ncore, shift2, *dshift, *smallz, *largey, *largeq, nimag[istate]);
            continue;
          }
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
        for (int istate = 0; istate != nstates; ++istate) {
          if (!info_->sssr() && istate != 0) continue;
          smallzall->at(istate)->allreduce();
          largeyall->at(istate)->allreduce();
          largeqall->at(istate)->allreduce();

          shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(istate) : smallzall->at(0);
          shared_ptr<Matrix> largex = info_->sssr() ? largexall->at(istate) : largexall->at(0);
          shared_ptr<Matrix> largey = info_->sssr() ? largeyall->at(istate) : largeyall->at(0);

          const size_t interm_size = t_orthogonal_->shalf(iext, istate).ndim();

          for (size_t j0o = 0; j0o != interm_size; ++j0o) {
            for (size_t j1o = 0; j1o != interm_size; ++j1o) {
              if (j1o == j0o) continue;
              const double fdiff = t_orthogonal_->phi(iext, istate, j1o) - t_orthogonal_->phi(iext, istate, j0o);
              smallz->element(j1o, j0o) = fabs(fdiff) > 1.0e-12 ? -0.5 * (largey->element(j1o, j0o) - largey->element(j0o, j1o)) / fdiff : 0.0;
            }
          }
          for (size_t j0o = 0; j0o != interm_size; ++j0o) {
            for (size_t j1o = 0; j1o != interm_size; ++j1o) {
              largex->element(j1o, j0o) = 0.25 * (largey->element(j1o, j0o) + 2.0 * smallz->element(j1o, j0o) * t_orthogonal_->phi(iext, istate, j1o))
                                        + 0.25 * (largey->element(j0o, j1o) + 2.0 * smallz->element(j0o, j1o) * t_orthogonal_->phi(iext, istate, j0o));
            }
          }
        }
        for (size_t is = 0; is != nstates; ++is) {
          shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(is) : smallzall->at(0);
          shared_ptr<Matrix> largey = info_->sssr() ? largeyall->at(is) : largeyall->at(0);
          shared_ptr<Matrix> largeq = info_->sssr() ? largeqall->at(is) : largeqall->at(0);
          shared_ptr<Matrix> largex = info_->sssr() ? largexall->at(is) : largexall->at(0);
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
              shared_ptr<Matrix> Pmat = use_ci ? make_shared<Matrix>((-2.0 * (*largex) + (*largeq)) % VmatI) : nullptr;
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
        for (int istate = 0; istate != nstates; ++istate) { // state of T
          const shared_ptr<Tensor_<double>> l = l_orthogonal_->data(istate)->at(iext);
          const shared_ptr<Tensor_<double>> t = t_orthogonal_->data(istate)->at(iext);

          const size_t dataindex = info_->sssr() ? iext + istate * Excitations::total : iext;
          shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(istate) : smallzall->at(0);
          shared_ptr<Matrix> largey = info_->sssr() ? largeyall->at(istate) : largeyall->at(0);
          shared_ptr<Matrix> largeq = info_->sssr() ? largeqall->at(istate) : largeqall->at(0);

          // smith_accel: amplitude-pair terms as dgemm over all intermediate tiles (pair block below kept for legacy mode)
          if (use_fast_dshift) {
            const Tensor_<double>* dp_raw = use_dview ? nullptr : t_orthogonal_->denom(istate)->at(iext).get();
            fast_dshift_covar3(*t, *l, dp_raw, dview.get(), istate, iext,
                               t_orthogonal_->interm(dataindex),
                               t_orthogonal_->closed(), t_orthogonal_->virt(), t_orthogonal_->closed(),
                               +1.0, -1.0, +1.0,
                               ncore, shift2, *dshift, *smallz, *largey, *largeq, nimag[istate]);
            continue;
          }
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
        for (int istate = 0; istate != nstates; ++istate) {
          if (!info_->sssr() && istate != 0) continue;
          smallzall->at(istate)->allreduce();
          largeyall->at(istate)->allreduce();
          largeqall->at(istate)->allreduce();

          shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(istate) : smallzall->at(0);
          shared_ptr<Matrix> largex = info_->sssr() ? largexall->at(istate) : largexall->at(0);
          shared_ptr<Matrix> largey = info_->sssr() ? largeyall->at(istate) : largeyall->at(0);

          const size_t interm_size = t_orthogonal_->shalf(iext, istate).ndim();

          for (size_t j0o = 0; j0o != interm_size; ++j0o) {
            for (size_t j1o = 0; j1o != interm_size; ++j1o) {
              if (j1o == j0o) continue;
              const double fdiff = t_orthogonal_->phi(iext, istate, j1o) - t_orthogonal_->phi(iext, istate, j0o);
              smallz->element(j1o, j0o) = fabs(fdiff) > 1.0e-12 ? -0.5 * (largey->element(j1o, j0o) - largey->element(j0o, j1o)) / fdiff : 0.0;
            }
          }
          for (size_t j0o = 0; j0o != interm_size; ++j0o) {
            for (size_t j1o = 0; j1o != interm_size; ++j1o) {
              largex->element(j1o, j0o) = 0.25 * (largey->element(j1o, j0o) + 2.0 * smallz->element(j1o, j0o) * t_orthogonal_->phi(iext, istate, j1o))
                                        + 0.25 * (largey->element(j0o, j1o) + 2.0 * smallz->element(j0o, j1o) * t_orthogonal_->phi(iext, istate, j0o));
            }
          }
        }
        for (size_t is = 0; is != nstates; ++is) {
          shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(is) : smallzall->at(0);
          shared_ptr<Matrix> largey = info_->sssr() ? largeyall->at(is) : largeyall->at(0);
          shared_ptr<Matrix> largeq = info_->sssr() ? largeqall->at(is) : largeqall->at(0);
          shared_ptr<Matrix> largex = info_->sssr() ? largexall->at(is) : largexall->at(0);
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
              shared_ptr<Matrix> Pmat = use_ci ? make_shared<Matrix>((-2.0 * (*largex) + (*largeq)) % VmatI) : nullptr;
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
                      if (j1 == j2)                         e1->at(js, is)->element(j0, j3) += -1.0 * Rmat->element(j0, j1) * fockact_->element(j2, j3) * 2.0;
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
                  // e1[js,is](j0,j3) += -2 Rmat(j0,j1) * fockact_(j1,j3)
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
        for (int istate = 0; istate != nstates; ++istate) { // state of T
          const shared_ptr<Tensor_<double>> l = l_orthogonal_->data(istate)->at(iext);
          const shared_ptr<Tensor_<double>> t = t_orthogonal_->data(istate)->at(iext);

          const size_t dataindex = info_->sssr() ? iext + istate * Excitations::total : iext;
          shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(istate) : smallzall->at(0);
          shared_ptr<Matrix> largey = info_->sssr() ? largeyall->at(istate) : largeyall->at(0);
          shared_ptr<Matrix> largeq = info_->sssr() ? largeqall->at(istate) : largeqall->at(0);

          if (use_fast_dshift) {
            const Tensor_<double>* dp_raw = use_dview ? nullptr : t_orthogonal_->denom(istate)->at(iext).get();
            fast_dshift_simple2(*t, *l, dp_raw, dview.get(), istate, iext,
                                t_orthogonal_->interm(dataindex), t_orthogonal_->closed(), t_orthogonal_->closed(),
                                +1.0, +1.0, ncore, shift2, *dshift, *smallz, *largey, *largeq, nimag[istate]);
            continue;
          }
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
        for (int istate = 0; istate != nstates; ++istate) {
          if (!info_->sssr() && istate != 0) continue;
          smallzall->at(istate)->allreduce();
          largeyall->at(istate)->allreduce();
          largeqall->at(istate)->allreduce();

          shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(istate) : smallzall->at(0);
          shared_ptr<Matrix> largex = info_->sssr() ? largexall->at(istate) : largexall->at(0);
          shared_ptr<Matrix> largey = info_->sssr() ? largeyall->at(istate) : largeyall->at(0);

          const size_t interm_size = t_orthogonal_->shalf(iext, istate).ndim();

          for (size_t j0o = 0; j0o != interm_size; ++j0o) {
            for (size_t j1o = 0; j1o != interm_size; ++j1o) {
              if (j1o == j0o) continue;
              const double fdiff = t_orthogonal_->phi(iext, istate, j1o) - t_orthogonal_->phi(iext, istate, j0o);
              smallz->element(j1o, j0o) = fabs(fdiff) > 1.0e-12 ? -0.5 * (largey->element(j1o, j0o) - largey->element(j0o, j1o)) / fdiff : 0.0;
            }
          }
          for (size_t j0o = 0; j0o != interm_size; ++j0o) {
            for (size_t j1o = 0; j1o != interm_size; ++j1o) {
              largex->element(j1o, j0o) = 0.25 * (largey->element(j1o, j0o) + 2.0 * smallz->element(j1o, j0o) * t_orthogonal_->phi(iext, istate, j1o))
                                        + 0.25 * (largey->element(j0o, j1o) + 2.0 * smallz->element(j0o, j1o) * t_orthogonal_->phi(iext, istate, j0o));
            }
          }
        }
        for (size_t is = 0; is != nstates; ++is) {
          shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(is) : smallzall->at(0);
          shared_ptr<Matrix> largey = info_->sssr() ? largeyall->at(is) : largeyall->at(0);
          shared_ptr<Matrix> largeq = info_->sssr() ? largeqall->at(is) : largeqall->at(0);
          shared_ptr<Matrix> largex = info_->sssr() ? largexall->at(is) : largexall->at(0);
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
              shared_ptr<Matrix> Pmat = use_ci ? make_shared<Matrix>((-2.0 * (*largex) + (*largeq)) % VmatI) : nullptr;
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
        for (int istate = 0; istate != nstates; ++istate) { // state of T
          const shared_ptr<Tensor_<double>> l = l_orthogonal_->data(istate)->at(iext);
          const shared_ptr<Tensor_<double>> t = t_orthogonal_->data(istate)->at(iext);

          const size_t dataindex = info_->sssr() ? iext + istate * Excitations::total : iext;
          shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(istate) : smallzall->at(0);
          shared_ptr<Matrix> largey = info_->sssr() ? largeyall->at(istate) : largeyall->at(0);
          shared_ptr<Matrix> largeq = info_->sssr() ? largeqall->at(istate) : largeqall->at(0);

          if (use_fast_dshift) {
            const Tensor_<double>* dp_raw = use_dview ? nullptr : t_orthogonal_->denom(istate)->at(iext).get();
            fast_dshift_simple2(*t, *l, dp_raw, dview.get(), istate, iext,
                                t_orthogonal_->interm(dataindex), t_orthogonal_->closed(), t_orthogonal_->virt(),
                                +1.0, -1.0, ncore, shift2, *dshift, *smallz, *largey, *largeq, nimag[istate]);
            continue;
          }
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
        for (int istate = 0; istate != nstates; ++istate) {
          if (!info_->sssr() && istate != 0) continue;
          smallzall->at(istate)->allreduce();
          largeyall->at(istate)->allreduce();
          largeqall->at(istate)->allreduce();

          shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(istate) : smallzall->at(0);
          shared_ptr<Matrix> largex = info_->sssr() ? largexall->at(istate) : largexall->at(0);
          shared_ptr<Matrix> largey = info_->sssr() ? largeyall->at(istate) : largeyall->at(0);

          const size_t interm_size = t_orthogonal_->shalf(iext, istate).ndim();

          for (size_t j0o = 0; j0o != interm_size; ++j0o) {
            for (size_t j1o = 0; j1o != interm_size; ++j1o) {
              if (j1o == j0o) continue;
              const double fdiff = t_orthogonal_->phi(iext, istate, j1o) - t_orthogonal_->phi(iext, istate, j0o);
              smallz->element(j1o, j0o) = fabs(fdiff) > 1.0e-12 ? -0.5 * (largey->element(j1o, j0o) - largey->element(j0o, j1o)) / fdiff : 0.0;
            }
          }
          for (size_t j0o = 0; j0o != interm_size; ++j0o) {
            for (size_t j1o = 0; j1o != interm_size; ++j1o) {
              largex->element(j1o, j0o) = 0.25 * (largey->element(j1o, j0o) + 2.0 * smallz->element(j1o, j0o) * t_orthogonal_->phi(iext, istate, j1o))
                                        + 0.25 * (largey->element(j0o, j1o) + 2.0 * smallz->element(j0o, j1o) * t_orthogonal_->phi(iext, istate, j0o));
            }
          }
        }
        for (size_t is = 0; is != nstates; ++is) {
          shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(is) : smallzall->at(0);
          shared_ptr<Matrix> largey = info_->sssr() ? largeyall->at(is) : largeyall->at(0);
          shared_ptr<Matrix> largeq = info_->sssr() ? largeqall->at(is) : largeqall->at(0);
          shared_ptr<Matrix> largex = info_->sssr() ? largexall->at(is) : largexall->at(0);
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
                shared_ptr<Matrix> PmatA = use_ci ? make_shared<Matrix>((-2.0 * (*largex) + (*largeq)) % (2.0 * (*VmatAI) - (*VmatBI))) : nullptr;
                shared_ptr<Matrix> PmatB = use_ci ? make_shared<Matrix>((-2.0 * (*largex) + (*largeq)) % (-1.0 * (*VmatAI))) : nullptr;
                shared_ptr<Matrix> PmatC = use_ci ? make_shared<Matrix>((-2.0 * (*largex) + (*largeq)) % (*VmatBI)) : nullptr;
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
                    const Matrix weight = -2.0 * (*largex) + (*largeq);
                    project(weight.data());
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
        if (use_fast_dshift && state_par_dshift) {
          vector<const Tensor_<double>*> t_v(nstates), l_v(nstates), dp_v(nstates, nullptr);
          vector<Matrix*> sz_v(nstates), ly_v(nstates), lq_v(nstates);
          for (int st = 0; st != static_cast<int>(nstates); ++st) {
            t_v[st] = t_orthogonal_->data(st)->at(iext).get();
            l_v[st] = l_orthogonal_->data(st)->at(iext).get();
            if (!use_dview) dp_v[st] = t_orthogonal_->denom(st)->at(iext).get();
            sz_v[st] = smallzall->at(st).get();
            ly_v[st] = largeyall->at(st).get();
            lq_v[st] = largeqall->at(st).get();
          }
          run_stage1_par([&](int st, Matrix& dshift_out) {
            const size_t dataindex = iext + static_cast<size_t>(st) * Excitations::total;
            fast_dshift_simple1(*t_v[st], *l_v[st], dp_v[st], dview.get(), st, iext,
                                t_orthogonal_->interm(dataindex), t_orthogonal_->virt(),
                                -1.0, ncore, shift2, dshift_out, *sz_v[st], *ly_v[st], *lq_v[st], nimag[st]);
          });
        } else {
        for (int istate = 0; istate != nstates; ++istate) { // state of T
          const shared_ptr<Tensor_<double>> l = l_orthogonal_->data(istate)->at(iext);
          const shared_ptr<Tensor_<double>> t = t_orthogonal_->data(istate)->at(iext);

          const size_t dataindex = info_->sssr() ? iext + istate * Excitations::total : iext;
          shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(istate) : smallzall->at(0);
          shared_ptr<Matrix> largey = info_->sssr() ? largeyall->at(istate) : largeyall->at(0);
          shared_ptr<Matrix> largeq = info_->sssr() ? largeqall->at(istate) : largeqall->at(0);

          if (use_fast_dshift) {
            const Tensor_<double>* dp_raw = use_dview ? nullptr : t_orthogonal_->denom(istate)->at(iext).get();
            fast_dshift_simple1(*t, *l, dp_raw, dview.get(), istate, iext,
                                t_orthogonal_->interm(dataindex), t_orthogonal_->virt(),
                                -1.0, ncore, shift2, *dshift, *smallz, *largey, *largeq, nimag[istate]);
            continue;
          }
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
        for (int istate = 0; istate != nstates; ++istate) {
          if (!info_->sssr() && istate != 0) continue;
          smallzall->at(istate)->allreduce();
          largeyall->at(istate)->allreduce();
          largeqall->at(istate)->allreduce();

          shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(istate) : smallzall->at(0);
          shared_ptr<Matrix> largex = info_->sssr() ? largexall->at(istate) : largexall->at(0);
          shared_ptr<Matrix> largey = info_->sssr() ? largeyall->at(istate) : largeyall->at(0);

          const size_t interm_size = t_orthogonal_->shalf(iext, istate).ndim();

          for (size_t j0o = 0; j0o != interm_size; ++j0o) {
            for (size_t j1o = 0; j1o != interm_size; ++j1o) {
              if (j1o == j0o) continue;
              const double fdiff = t_orthogonal_->phi(iext, istate, j1o) - t_orthogonal_->phi(iext, istate, j0o);
              smallz->element(j1o, j0o) = fabs(fdiff) > 1.0e-12 ? -0.5 * (largey->element(j1o, j0o) - largey->element(j0o, j1o)) / fdiff : 0.0;
            }
          }
          for (size_t j0o = 0; j0o != interm_size; ++j0o) {
            for (size_t j1o = 0; j1o != interm_size; ++j1o) {
              largex->element(j1o, j0o) = 0.25 * (largey->element(j1o, j0o) + 2.0 * smallz->element(j1o, j0o) * t_orthogonal_->phi(iext, istate, j1o))
                                        + 0.25 * (largey->element(j0o, j1o) + 2.0 * smallz->element(j0o, j1o) * t_orthogonal_->phi(iext, istate, j0o));
            }
          }
        }
        {
        vector<FedRdms> rdm_st;
        vector<Matrix*> sz_v, lx_v, ly_v, lq_v;
        vector<RDM<2>*> e2_v;
        vector<RDM<3>*> e3_v, e4_v;
        vector<Matrix> loc_dshift;
        int outer_arst = 1, inner_arst = 1;
        if (state_par_dshift) {
          rdm_st.resize(nstates);
          sz_v.resize(nstates); lx_v.resize(nstates); ly_v.resize(nstates); lq_v.resize(nstates);
          e2_v.resize(nstates, nullptr); e3_v.resize(nstates, nullptr); e4_v.resize(nstates, nullptr);
          for (size_t is = 0; is != nstates; ++is) {
            rdm_st[is] = feed_rdm_cached(is, is, direct4_weights == nullptr);
            sz_v[is] = smallzall->at(is).get();
            lx_v[is] = largexall->at(is).get();
            ly_v[is] = largeyall->at(is).get();
            lq_v[is] = largeqall->at(is).get();
            if (use_ci) {
              e2_v[is] = e2->at(is, is).get();
              e3_v[is] = e3->at(is, is).get();
            }
            e4_v[is] = e4->at(is, is).get();
          }
          const size_t nact6 = nact * nact * nact * nact * nact * nact;
          const size_t wbytes = 3ull * nact6 * sizeof(double) + 4ull * 1024ull * 1024ull;
          const auto sched = ::bagel::thread_budget::choose_state_schedule(
              static_cast<int>(nstates), ::bagel::thread_budget::total_threads(), wbytes,
              opt_cfg.state_memory_mb * 1024ull * 1024ull,
              opt_cfg.state_teams, opt_cfg.state_inner_threads);
          outer_arst = sched.outer_teams;
          inner_arst = sched.inner_threads;
          if (outer_arst > 1) {
            loc_dshift.reserve(nstates);
            for (size_t s = 0; s != nstates; ++s)
              loc_dshift.emplace_back(dshift->ndim(), dshift->mdim(), true);
          }
        }
        auto run_arst_pair = [&](const size_t is, const size_t js, Matrix& dshift_out,
                                 const Matrix& smallz_ref, const Matrix& largex_ref, const Matrix& largeq_ref,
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
              shared_ptr<Matrix> Pmat = use_ci ? make_shared<Matrix>((-2.0 * largex_ref + largeq_ref) % VmatI) : nullptr;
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
#ifdef _OPENMP
          #pragma omp parallel num_threads(outer_arst) proc_bind(spread)
#endif
          {
            ::bagel::thread_budget::ScopedWorkerBudget wb(inner_arst);
#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 1)
#endif
            for (int is = 0; is < static_cast<int>(nstates); ++is)
              run_arst_pair(is, is, loc_dshift[is], *sz_v[is], *lx_v[is], *lq_v[is],
                            rdm_st[is], e2_v[is], e3_v[is], e4_v[is]);
          }
          for (size_t s = 0; s != nstates; ++s)
            *dshift += loc_dshift[s];
        } else {
          for (size_t is = 0; is != nstates; ++is) {
            shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(is) : smallzall->at(0);
            shared_ptr<Matrix> largeq = info_->sssr() ? largeqall->at(is) : largeqall->at(0);
            shared_ptr<Matrix> largex = info_->sssr() ? largexall->at(is) : largexall->at(0);
            for (size_t js = 0; js != nstates; ++js) {
              if (info_->sssr() && is != js) continue;
              run_arst_pair(is, js, *dshift, *smallz, *largex, *largeq,
                            feed_rdm_cached(js, is, direct4_weights == nullptr),
                            use_ci ? e2->at(js, is).get() : nullptr,
                            use_ci ? e3->at(js, is).get() : nullptr,
                            e4->at(js, is).get());
            }
          }
        }
        }
        timer.tick_print("dshift arst");
        break;
      case Excitations::rist:
        if (use_fast_dshift && state_par_dshift) {
          vector<const Tensor_<double>*> t_v(nstates), l_v(nstates), dp_v(nstates, nullptr);
          vector<Matrix*> sz_v(nstates), ly_v(nstates), lq_v(nstates);
          for (int st = 0; st != static_cast<int>(nstates); ++st) {
            t_v[st] = t_orthogonal_->data(st)->at(iext).get();
            l_v[st] = l_orthogonal_->data(st)->at(iext).get();
            if (!use_dview) dp_v[st] = t_orthogonal_->denom(st)->at(iext).get();
            sz_v[st] = smallzall->at(st).get();
            ly_v[st] = largeyall->at(st).get();
            lq_v[st] = largeqall->at(st).get();
          }
          run_stage1_par([&](int st, Matrix& dshift_out) {
            const size_t dataindex = iext + static_cast<size_t>(st) * Excitations::total;
            fast_dshift_simple1(*t_v[st], *l_v[st], dp_v[st], dview.get(), st, iext,
                                t_orthogonal_->interm(dataindex), t_orthogonal_->closed(),
                                +1.0, ncore, shift2, dshift_out, *sz_v[st], *ly_v[st], *lq_v[st], nimag[st]);
          });
        } else {
        for (int istate = 0; istate != nstates; ++istate) { // state of T
          const shared_ptr<Tensor_<double>> l = l_orthogonal_->data(istate)->at(iext);
          const shared_ptr<Tensor_<double>> t = t_orthogonal_->data(istate)->at(iext);

          const size_t dataindex = info_->sssr() ? iext + istate * Excitations::total : iext;
          shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(istate) : smallzall->at(0);
          shared_ptr<Matrix> largey = info_->sssr() ? largeyall->at(istate) : largeyall->at(0);
          shared_ptr<Matrix> largeq = info_->sssr() ? largeqall->at(istate) : largeqall->at(0);

          if (use_fast_dshift) {
            const Tensor_<double>* dp_raw = use_dview ? nullptr : t_orthogonal_->denom(istate)->at(iext).get();
            fast_dshift_simple1(*t, *l, dp_raw, dview.get(), istate, iext,
                                t_orthogonal_->interm(dataindex), t_orthogonal_->closed(),
                                +1.0, ncore, shift2, *dshift, *smallz, *largey, *largeq, nimag[istate]);
            continue;
          }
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
        for (int istate = 0; istate != nstates; ++istate) {
          if (!info_->sssr() && istate != 0) continue;
          smallzall->at(istate)->allreduce();
          largeyall->at(istate)->allreduce();
          largeqall->at(istate)->allreduce();

          shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(istate) : smallzall->at(0);
          shared_ptr<Matrix> largex = info_->sssr() ? largexall->at(istate) : largexall->at(0);
          shared_ptr<Matrix> largey = info_->sssr() ? largeyall->at(istate) : largeyall->at(0);

          const size_t interm_size = t_orthogonal_->shalf(iext, istate).ndim();

          for (size_t j0o = 0; j0o != interm_size; ++j0o) {
            for (size_t j1o = 0; j1o != interm_size; ++j1o) {
              if (j1o == j0o) continue;
              const double fdiff = t_orthogonal_->phi(iext, istate, j1o) - t_orthogonal_->phi(iext, istate, j0o);
              smallz->element(j1o, j0o) = fabs(fdiff) > 1.0e-12 ? -0.5 * (largey->element(j1o, j0o) - largey->element(j0o, j1o)) / fdiff : 0.0;
            }
          }
          for (size_t j0o = 0; j0o != interm_size; ++j0o) {
            for (size_t j1o = 0; j1o != interm_size; ++j1o) {
              largex->element(j1o, j0o) = 0.25 * (largey->element(j1o, j0o) + 2.0 * smallz->element(j1o, j0o) * t_orthogonal_->phi(iext, istate, j1o))
                                        + 0.25 * (largey->element(j0o, j1o) + 2.0 * smallz->element(j0o, j1o) * t_orthogonal_->phi(iext, istate, j0o));
            }
          }
        }
        {
        vector<FedRdms> rdm_st;
        vector<Matrix*> sz_v, lx_v, ly_v, lq_v;
        vector<RDM<1>*> e1_v;
        vector<RDM<2>*> e2_v;
        vector<RDM<3>*> e3_v, e4_v;
        vector<Matrix> loc_dshift;
        int outer_rist = 1, inner_rist = 1;
        if (state_par_dshift) {
          rdm_st.resize(nstates);
          sz_v.resize(nstates); lx_v.resize(nstates); ly_v.resize(nstates); lq_v.resize(nstates);
          e1_v.resize(nstates, nullptr); e2_v.resize(nstates, nullptr); e3_v.resize(nstates, nullptr); e4_v.resize(nstates, nullptr);
          for (size_t is = 0; is != nstates; ++is) {
            rdm_st[is] = feed_rdm_cached(is, is, direct4_weights == nullptr);
            sz_v[is] = smallzall->at(is).get();
            lx_v[is] = largexall->at(is).get();
            ly_v[is] = largeyall->at(is).get();
            lq_v[is] = largeqall->at(is).get();
            if (use_ci) {
              e1_v[is] = e1->at(is, is).get();
              e2_v[is] = e2->at(is, is).get();
              e3_v[is] = e3->at(is, is).get();
            }
            e4_v[is] = e4->at(is, is).get();
          }
          const size_t nact6 = nact * nact * nact * nact * nact * nact;
          const size_t wbytes = 3ull * nact6 * sizeof(double) + 4ull * 1024ull * 1024ull;
          const auto sched = ::bagel::thread_budget::choose_state_schedule(
              static_cast<int>(nstates), ::bagel::thread_budget::total_threads(), wbytes,
              opt_cfg.state_memory_mb * 1024ull * 1024ull,
              opt_cfg.state_teams, opt_cfg.state_inner_threads);
          outer_rist = sched.outer_teams;
          inner_rist = sched.inner_threads;
          if (outer_rist > 1) {
            loc_dshift.reserve(nstates);
            for (size_t s = 0; s != nstates; ++s)
              loc_dshift.emplace_back(dshift->ndim(), dshift->mdim(), true);
          }
        }
        auto run_rist_pair = [&](const size_t is, const size_t js, Matrix& dshift_out,
                                 const Matrix& smallz_ref, const Matrix& largex_ref, const Matrix& largeq_ref,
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
              shared_ptr<Matrix> Pmat = use_ci ? make_shared<Matrix>((-2.0 * largex_ref + largeq_ref) % VmatI) : nullptr;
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
#ifdef _OPENMP
          #pragma omp parallel num_threads(outer_rist) proc_bind(spread)
#endif
          {
            ::bagel::thread_budget::ScopedWorkerBudget wb(inner_rist);
#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 1)
#endif
            for (int is = 0; is < static_cast<int>(nstates); ++is)
              run_rist_pair(is, is, loc_dshift[is], *sz_v[is], *lx_v[is], *lq_v[is],
                            rdm_st[is], e1_v[is], e2_v[is], e3_v[is], e4_v[is]);
          }
          for (size_t s = 0; s != nstates; ++s)
            *dshift += loc_dshift[s];
        } else {
          for (size_t is = 0; is != nstates; ++is) {
            shared_ptr<Matrix> smallz = info_->sssr() ? smallzall->at(is) : smallzall->at(0);
            shared_ptr<Matrix> largeq = info_->sssr() ? largeqall->at(is) : largeqall->at(0);
            shared_ptr<Matrix> largex = info_->sssr() ? largexall->at(is) : largexall->at(0);
            for (size_t js = 0; js != nstates; ++js) {
              if (info_->sssr() && is != js) continue;
              run_rist_pair(is, js, *dshift, *smallz, *largex, *largeq,
                            feed_rdm_cached(js, is, direct4_weights == nullptr),
                            use_ci ? e1->at(js, is).get() : nullptr,
                            use_ci ? e2->at(js, is).get() : nullptr,
                            use_ci ? e3->at(js, is).get() : nullptr,
                            e4->at(js, is).get());
            }
          }
        }
        }
        timer.tick_print("dshift rist");
        break;
      case Excitations::aibj:
        for (int istate = 0; istate != nstates; ++istate) { // state of T
          for (int is = 0; is != nstates; ++is) {
            if (info_->sssr() && is != istate) continue;
            const int pos = iext + (info_->sssr() ? 0 : is);
            const shared_ptr<Tensor_<double>> l = l_orthogonal_->data(istate)->at(pos);
            const shared_ptr<Tensor_<double>> t = t_orthogonal_->data(istate)->at(pos);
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
