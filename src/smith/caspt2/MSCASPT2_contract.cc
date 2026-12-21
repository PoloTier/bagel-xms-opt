//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: MSCASPT2_contract.cc
// Copyright (C) 2017 Quantum Simulation Technologies, Inc.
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
#include <src/smith/caspt2/fast_density_deci.h>
#include <src/smith/smith_opt_config.h>
#include <src/ci/fci/ci_deriv_pairs.h>
#include <src/ci/fci/csf_rdm4.h>
#include <src/ci/fci/native_csf/native_context.h>
#include <src/ci/fci/native_csf/csf_ci_rows.h>
#include <src/util/parallel/xms_memory_budget.h>
#include <src/util/parallel/thread_budget.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace std;
using namespace bagel;
using namespace bagel::SMITH;

namespace {

using Tensor = bagel::SMITH::MSCASPT2::Tensor;
using MultiTensor = bagel::SMITH::MSCASPT2::MultiTensor;
using FlatDeci3 = bagel::SMITH::MSCASPT2::detail::FlatDeci3;
using FactoredSSSRDeci = bagel::SMITH::MSCASPT2::detail::FactoredSSSRDeci;

struct V3CSFCache {
  std::mutex mu;
  std::weak_ptr<const SMITH_Info<double>> info_key;
  std::weak_ptr<const Tensor> v2_key;
  std::weak_ptr<const Tensor> h1_key;
  std::weak_ptr<const Tensor> f1_key;
  std::vector<std::weak_ptr<const Tensor>> t2_keys;
  std::weak_ptr<const Dvec> ci_key;
  std::weak_ptr<const csf_rdm4::Table> table_key;
  int cached_nstates = 0;
  size_t cached_nact = 0;
  size_t cached_rows = 0;
  std::shared_ptr<const std::vector<double>> payload; // [nstates * rows]

  static V3CSFCache& instance() {
    static V3CSFCache inst;
    return inst;
  }

  void clear_locked() {
    info_key.reset();
    v2_key.reset();
    h1_key.reset();
    f1_key.reset();
    t2_keys.clear();
    ci_key.reset();
    table_key.reset();
    cached_nstates = 0;
    cached_nact = 0;
    cached_rows = 0;
    payload.reset();
  }

  std::shared_ptr<const std::vector<double>> lookup(
      const std::shared_ptr<const SMITH_Info<double>>& info,
      const std::shared_ptr<const Tensor>& v2,
      const std::shared_ptr<const Tensor>& h1,
      const std::shared_ptr<const Tensor>& f1,
      const std::vector<std::shared_ptr<MultiTensor>>& t2all,
      const std::shared_ptr<const Dvec>& ci,
      const std::shared_ptr<const csf_rdm4::Table>& table,
      const int nstates, const size_t nact, const size_t rows) {
    std::lock_guard<std::mutex> lk(mu);
    if (!payload) return nullptr;
    auto info_sp = info_key.lock();
    auto v2_sp = v2_key.lock();
    auto h1_sp = h1_key.lock();
    auto f1_sp = f1_key.lock();
    auto ci_sp = ci_key.lock();
    auto tab_sp = table_key.lock();
    if (!info_sp || !v2_sp || !ci_sp || !tab_sp) {
      clear_locked();
      return nullptr;
    }
    if (info_sp != info || v2_sp != v2 || h1_sp != h1 || f1_sp != f1 ||
        ci_sp != ci || tab_sp != table ||
        cached_nstates != nstates || cached_nact != nact || cached_rows != rows ||
        static_cast<int>(t2_keys.size()) != nstates || static_cast<int>(t2all.size()) < nstates)
      return nullptr;
    for (int k = 0; k < nstates; ++k) {
      auto tk = t2_keys[k].lock();
      if (!tk || !t2all[k] || tk != t2all[k]->at(k)) {
        if (!tk) clear_locked();
        return nullptr;
      }
    }
    return payload;
  }

  void store(
      const std::shared_ptr<const SMITH_Info<double>>& info,
      const std::shared_ptr<const Tensor>& v2,
      const std::shared_ptr<const Tensor>& h1,
      const std::shared_ptr<const Tensor>& f1,
      const std::vector<std::shared_ptr<MultiTensor>>& t2all,
      const std::shared_ptr<const Dvec>& ci,
      const std::shared_ptr<const csf_rdm4::Table>& table,
      const int nstates, const size_t nact, const size_t rows,
      std::shared_ptr<const std::vector<double>> data) {
    std::lock_guard<std::mutex> lk(mu);
    info_key = info;
    v2_key = v2;
    h1_key = h1;
    f1_key = f1;
    t2_keys.resize(nstates);
    for (int k = 0; k < nstates; ++k)
      t2_keys[k] = t2all[k]->at(k);
    ci_key = ci;
    table_key = table;
    cached_nstates = nstates;
    cached_nact = nact;
    cached_rows = rows;
    payload = std::move(data);
  }
};

// Target-independent U4 cache: U_{n,m} = L(D4_m) |c_n> ([n * nstates + m] * rows), <= 64 MiB.
struct U4CSFCache {
  std::mutex mu;
  std::weak_ptr<const SMITH_Info<double>> info_key;
  std::weak_ptr<const Tensor> v2_key;
  std::weak_ptr<const Tensor> h1_key;
  std::weak_ptr<const Tensor> f1_key;
  std::vector<std::weak_ptr<const Tensor>> t2_keys;
  std::weak_ptr<const Dvec> ci_key;
  std::weak_ptr<const csf_rdm4::Table> table_key;
  int cached_nstates = 0;
  size_t cached_nact = 0;
  size_t cached_rows = 0;
  std::shared_ptr<const std::vector<double>> payload; // [nstates * nstates * rows]

  static U4CSFCache& instance() {
    static U4CSFCache inst;
    return inst;
  }

  void clear_locked() {
    info_key.reset();
    v2_key.reset();
    h1_key.reset();
    f1_key.reset();
    t2_keys.clear();
    ci_key.reset();
    table_key.reset();
    cached_nstates = 0;
    cached_nact = 0;
    cached_rows = 0;
    payload.reset();
  }

  std::shared_ptr<const std::vector<double>> lookup(
      const std::shared_ptr<const SMITH_Info<double>>& info,
      const std::shared_ptr<const Tensor>& v2,
      const std::shared_ptr<const Tensor>& h1,
      const std::shared_ptr<const Tensor>& f1,
      const std::vector<std::shared_ptr<MultiTensor>>& t2all,
      const std::shared_ptr<const Dvec>& ci,
      const std::shared_ptr<const csf_rdm4::Table>& table,
      const int nstates, const size_t nact, const size_t rows) {
    std::lock_guard<std::mutex> lk(mu);
    if (!payload) return nullptr;
    auto info_sp = info_key.lock();
    auto v2_sp = v2_key.lock();
    auto h1_sp = h1_key.lock();
    auto f1_sp = f1_key.lock();
    auto ci_sp = ci_key.lock();
    auto tab_sp = table_key.lock();
    if (!info_sp || !v2_sp || !ci_sp || !tab_sp) {
      clear_locked();
      return nullptr;
    }
    if (info_sp != info || v2_sp != v2 || h1_sp != h1 || f1_sp != f1 ||
        ci_sp != ci || tab_sp != table ||
        cached_nstates != nstates || cached_nact != nact || cached_rows != rows ||
        static_cast<int>(t2_keys.size()) != nstates || static_cast<int>(t2all.size()) < nstates)
      return nullptr;
    for (int k = 0; k < nstates; ++k) {
      auto tk = t2_keys[k].lock();
      if (!tk || !t2all[k] || tk != t2all[k]->at(k)) {
        if (!tk) clear_locked();
        return nullptr;
      }
    }
    return payload;
  }

  void store(
      const std::shared_ptr<const SMITH_Info<double>>& info,
      const std::shared_ptr<const Tensor>& v2,
      const std::shared_ptr<const Tensor>& h1,
      const std::shared_ptr<const Tensor>& f1,
      const std::vector<std::shared_ptr<MultiTensor>>& t2all,
      const std::shared_ptr<const Dvec>& ci,
      const std::shared_ptr<const csf_rdm4::Table>& table,
      const int nstates, const size_t nact, const size_t rows,
      std::shared_ptr<const std::vector<double>> data) {
    std::lock_guard<std::mutex> lk(mu);
    info_key = info;
    v2_key = v2;
    h1_key = h1;
    f1_key = f1;
    t2_keys.resize(static_cast<size_t>(nstates));
    for (int k = 0; k < nstates; ++k)
      t2_keys[static_cast<size_t>(k)] = t2all[static_cast<size_t>(k)]->at(k);
    ci_key = ci;
    table_key = table;
    cached_nstates = nstates;
    cached_nact = nact;
    cached_rows = rows;
    payload = std::move(data);
  }
};

// Choose a fixed logical 256-row slab across all schedules so Direct4 slab reduction
// grouping is thread-count-independent and matches fill_from_transposed_hi_outer's R_CHUNK=256.
size_t choose_fixed_slab_for_inner_par(
    const size_t slab_limit, const size_t rows, const size_t pairs,
    const int nthreads, const size_t budget_bytes) {
  size_t s = std::min<size_t>(slab_limit, 256);
  if (nthreads > 1 && pairs > 0 && budget_bytes > 0) {
    const size_t panel_cap = budget_bytes / 3ull;
    while (s > 128 && static_cast<size_t>(nthreads) * s * pairs * sizeof(double) > panel_cap)
      s /= 2;
  }
  return std::max<size_t>(1, std::min<size_t>(s, rows));
}

FlatDeci3 adjoint_flat_deci3(const FlatDeci3& src, const size_t nact) {
  FlatDeci3 dst;
  dst.d0 = src.d0;
  const size_t p = nact * nact;
  const size_t p2 = p * p;
  const size_t p3 = p2 * p;
  dst.d1.resize(p);
  dst.d2.resize(p2);
  dst.d3.resize(p3);
  if (p == 0) return dst;
  std::vector<size_t> swap1(p);
  for (size_t q = 0; q < nact; ++q)
    for (size_t r = 0; r < nact; ++r)
      swap1[r + nact * q] = q + nact * r;
  for (size_t a = 0; a < p; ++a)
    dst.d1[a] = src.d1[swap1[a]];
  for (size_t b = 0; b < p; ++b) {
    const size_t sb = swap1[b];
    const double* const srow = src.d2.data() + p * sb;
    double* const drow = dst.d2.data() + p * b;
    for (size_t a = 0; a < p; ++a)
      drow[a] = srow[swap1[a]];
  }
  const double* const sp = src.d3.data();
  double* const dp = dst.d3.data();
  for (size_t c = 0; c < p; ++c) {
    const size_t sc = swap1[c];
    for (size_t b = 0; b < p; ++b) {
      const size_t sb = swap1[b];
      const double* const srow = sp + p * (sb + p * sc);
      double* const drow = dp + p * (b + p * c);
      for (size_t a = 0; a < p; ++a)
        drow[a] = srow[swap1[a]];
    }
  }
  return dst;
}

// L1-tiled linear combination of StateRdmCache singles D(s) = E_ij |C_s>:
// out_first[idx] = sum_n coeffs[n] * cache.d_ptr(n)[idx] (zero table->first CSR work!).
void combine_cached_first(
    const csf_rdm4::StateRdmCache& cache, const int nstates,
    const double* const coeffs, std::vector<double>& out_first) {
  const size_t total = cache.rows * cache.p;
  out_first.resize(total);
  std::vector<int> nz_states;
  nz_states.reserve(static_cast<size_t>(nstates));
  for (int n = 0; n < nstates; ++n)
    if (coeffs[n] != 0.0) nz_states.push_back(n);
  if (nz_states.empty()) {
    std::fill(out_first.begin(), out_first.end(), 0.0);
    return;
  }
  constexpr size_t TILE = 256;
  const size_t ntiles = (total + TILE - 1) / TILE;
  const int nth = ::bagel::thread_budget::worker_threads();
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && total >= 16384)
#endif
  for (size_t t = 0; t < ntiles; ++t) {
    const size_t i0 = t * TILE;
    const size_t len = std::min<size_t>(TILE, total - i0);
    double* const dst = out_first.data() + i0;
    {
      const int st0 = nz_states[0];
      const double c0 = coeffs[st0];
      const double* const s0 = cache.d_ptr(st0) + i0;
      for (size_t i = 0; i < len; ++i) dst[i] = c0 * s0[i];
    }
    for (size_t k = 1; k < nz_states.size(); ++k) {
      const int st = nz_states[k];
      const double ck = coeffs[st];
      const double* const sk = cache.d_ptr(st) + i0;
      for (size_t i = 0; i < len; ++i) dst[i] += ck * sk[i];
    }
  }
}

struct PackedCIDensities {
  Matrix two, three, one;
  std::vector<double> zero;

  PackedCIDensities(size_t p, size_t states, bool alloc_three = true)
    : two(p*(p+1)/2, (p+1)*states, true),
      three(alloc_three ? p*(p+1)/2 : 0, alloc_three ? (p+1)*states : 0, true),
      one(p, states, true), zero(states, 0.0) {}
};

// Precomputed CSR graph for folding Fock correction from W3 into W2 (built once per do_rdm_deriv).
struct FockFoldCSR {
  size_t pairs = 0;
  std::vector<size_t> starts;
  std::vector<size_t> sources;
  std::vector<double> values;

  static FockFoldCSR build(const Matrix& fock) {
    FockFoldCSR csr;
    const int n = static_cast<int>(fock.ndim());
    const int p = n * n;
    csr.pairs = static_cast<size_t>(p) * (static_cast<size_t>(p) + 1) / 2;
    csr.starts.assign(csr.pairs + 1, 0);
    for (int ij = 0; ij < p; ++ij)
      for (int kl = ij; kl < p; ++kl) {
        const int k = kl % n;
        for (int m = 0; m < n; ++m)
          ++csr.starts[ci_deriv::column(ij, k + m * n, p) + 1];
      }
    for (size_t q = 0; q < csr.pairs; ++q) csr.starts[q + 1] += csr.starts[q];
    std::vector<size_t> cursor(csr.starts);
    csr.sources.resize(csr.starts.back());
    csr.values.resize(csr.starts.back());
    for (int ij = 0; ij < p; ++ij)
      for (int kl = ij; kl < p; ++kl) {
        const int k = kl % n, l = kl / n;
        const size_t source = ci_deriv::pair_row(ij, p) + static_cast<size_t>(kl - ij);
        for (int m = 0; m < n; ++m) {
          const size_t edge = cursor[ci_deriv::column(ij, k + m * n, p)]++;
          csr.sources[edge] = source;
          csr.values[edge] = fock.element(l, m);
        }
      }
    return csr;
  }
};

void fold_fock_correction(PackedCIDensities& weights, const FockFoldCSR& csr,
                          const int diag_state, const size_t panel_w) {
  const size_t pairs = weights.two.ndim();
  const size_t rhs = weights.two.mdim();
  const size_t u_begin = (diag_state >= 0) ? (static_cast<size_t>(diag_state) * panel_w) : 0;
  const size_t u_end = (diag_state >= 0) ? std::min(rhs, u_begin + panel_w) : rhs;
  if (u_begin >= u_end || pairs == 0) return;
  const size_t n_cols = u_end - u_begin;
  const int nth = ::bagel::thread_budget::worker_threads();
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && pairs * n_cols >= 16384)
#endif
  for (size_t u = u_begin; u < u_end; ++u) {
    double* w2 = weights.two.element_ptr(0, u);
    const double* w3 = weights.three.element_ptr(0, u);
    for (size_t q = 0; q < pairs; ++q) {
      double sum = w2[q];
      for (size_t edge = csr.starts[q]; edge < csr.starts[q + 1]; ++edge)
        sum -= csr.values[edge] * w3[csr.sources[edge]];
      w2[q] = sum;
    }
  }
}

// The first column per target projects directly onto the CI derivative.
// The next a^2 columns are the matrix contracted with E_ij links.
// Returns true if den4 had any non-zero entry (when false, w.three columns stay identically zero).
bool pack_ci_density_raw(PackedCIDensities& w, const int state, const Matrix& fock,
                         const double den0, const double* const d1p, const double* const d2p,
                         const double* const d3p, const double* const d4p,
                         const size_t n, const double scale = 1.0) {
  const size_t p = n * n, cols = p * p, n5 = cols * n, n6 = n5 * n;
  if (scale == 0.0) return false;
  bool den4_nonzero = false;
  if (d4p != nullptr) {
    for (size_t idx = 0; idx < n6; ++idx) {
      if (d4p[idx] != 0.0) {
        den4_nonzero = true;
        break;
      }
    }
  }

  std::vector<double> den3f_buf;
  const double* den3f_ptr = d3p;
  double d3_scale = scale;
  if (den4_nonzero) {
    den3f_buf.resize(n6);
    for (size_t idx = 0; idx < n6; ++idx)
      den3f_buf[idx] = scale * d3p[idx];
    dgemm_("N", "T", n5, n, n, -scale, d4p, n5, fock.data(), n, 1.0, den3f_buf.data(), n5);
    den3f_ptr = den3f_buf.data();
    d3_scale = 1.0;
  }

  std::vector<double> scalar2(cols);
  for (size_t idx = 0; idx < cols; ++idx)
    scalar2[idx] = scale * d2p[idx];
  for (size_t r = 0; r < n; ++r) {
    for (size_t m = 0; m < n; ++m) {
      for (size_t l = 0; l < n; ++l) {
        double* const s2 = scalar2.data() + n * (l + n * (m + n * r));
        for (size_t j = 0; j < n; ++j) {
          const double* const d3a = den3f_ptr + n * (j + n * (j + n * (l + n * (m + n * r))));
          const size_t base_b = m + n * (j + n * (n * (l + n * (j + n * r))));
          if (d3_scale == 1.0) {
            for (size_t i = 0; i < n; ++i)
              s2[i] -= d3a[i] + den3f_ptr[base_b + p * i];
          } else {
            for (size_t i = 0; i < n; ++i)
              s2[i] -= d3_scale * (d3a[i] + den3f_ptr[base_b + p * i]);
          }
        }
      }
    }
  }

  std::vector<double> scalar3;
  if (den4_nonzero) {
    scalar3.assign(cols, 0.0);
    for (size_t j = 0; j < n; ++j) {
      for (size_t r = 0; r < n; ++r) {
        for (size_t m = 0; m < n; ++m) {
          for (size_t l = 0; l < n; ++l) {
            double* const s3 = scalar3.data() + n * (l + n * (m + n * r));
            const size_t base_a = j + n * (r + n * (n * (l + n * (m + n * j))));
            const double* const d4b = d4p + n * (l + n * (j + n * (r + n * (m + n * j))));
            for (size_t i = 0; i < n; ++i)
              s3[i] -= scale * (d4p[base_a + p * i] + d4b[i]);
          }
        }
      }
    }
  }

  w.zero[state] = scale * den0;
  double* const w1 = w.one.element_ptr(0, state);
  for (size_t idx = 0; idx < p; ++idx)
    w1[idx] = scale * d1p[idx];

  const size_t base = static_cast<size_t>(state) * (p + 1);
  // Column u == 0 (scalar2 -> w.two, scalar3 -> w.three)
  {
    double* const w2 = w.two.element_ptr(0, base);
    const double* const a = scalar2.data();
    if (den4_nonzero) {
      double* const w3 = w.three.element_ptr(0, base);
      const double* const b = scalar3.data();
      size_t row = 0;
      for (size_t ij = 0; ij < p; ++ij) {
        for (size_t kl = ij; kl < p; ++kl, ++row) {
          const size_t first = kl + ij * p, second = ij + kl * p;
          if (kl != ij) {
            w2[row] = a[first] + a[second];
            w3[row] = b[first] + b[second];
          } else {
            w2[row] = a[first];
            w3[row] = b[first];
          }
        }
      }
    } else {
      size_t row = 0;
      for (size_t ij = 0; ij < p; ++ij) {
        for (size_t kl = ij; kl < p; ++kl, ++row) {
          const size_t first = kl + ij * p, second = ij + kl * p;
          w2[row] = (kl != ij) ? (a[first] + a[second]) : a[first];
        }
      }
    }
  }

  // Columns u = 1..p for w.two: cache-tiled stride-1 reads from den3f (p fastest) and stride-1 writes to w.two.
  {
    constexpr size_t BR = 64;
    std::vector<double> tile(BR * p);
    const size_t pairs = w.two.ndim();
    double* const w2_base = w.two.element_ptr(0, base + 1);
    size_t row_start = 0;
    size_t cur_ij = 0, cur_kl = 0;
    while (row_start < pairs) {
      const size_t rc = std::min(BR, pairs - row_start);
      for (size_t r = 0; r < rc; ++r) {
        const size_t first = cur_kl + cur_ij * p;
        const double* const src1 = den3f_ptr + first * p;
        double* const tdst = tile.data() + r * p;
        if (cur_kl != cur_ij) {
          const size_t second = cur_ij + cur_kl * p;
          const double* const src2 = den3f_ptr + second * p;
          if (d3_scale == 1.0) {
            for (size_t u0 = 0; u0 < p; ++u0)
              tdst[u0] = src1[u0] + src2[u0];
          } else {
            for (size_t u0 = 0; u0 < p; ++u0)
              tdst[u0] = d3_scale * (src1[u0] + src2[u0]);
          }
        } else {
          if (d3_scale == 1.0) {
            std::copy_n(src1, p, tdst);
          } else {
            for (size_t u0 = 0; u0 < p; ++u0)
              tdst[u0] = d3_scale * src1[u0];
          }
        }
        ++cur_kl;
        if (cur_kl == p) {
          ++cur_ij;
          cur_kl = cur_ij;
        }
      }
      for (size_t u0 = 0; u0 < p; ++u0) {
        double* const dst = w2_base + u0 * pairs + row_start;
        for (size_t r = 0; r < rc; ++r)
          dst[r] = tile[r * p + u0];
      }
      row_start += rc;
    }
  }

  // Columns u = 1..p for w.three (only when den4_nonzero).
  if (den4_nonzero) {
    for (size_t u = 1; u <= p; ++u) {
      double* const w3 = w.three.element_ptr(0, base + u);
      const double* const b = d4p + (u - 1) * cols;
      size_t row = 0;
      for (size_t ij = 0; ij < p; ++ij) {
        for (size_t kl = ij; kl < p; ++kl, ++row) {
          const size_t first = kl + ij * p, second = ij + kl * p;
          w3[row] = scale * ((kl != ij) ? (b[first] + b[second]) : b[first]);
        }
      }
    }
  }

  return den4_nonzero;
}

bool pack_ci_density(PackedCIDensities& w, int state, const Matrix& fock,
                     double den0, const RDM<1>& den1, const RDM<2>& den2,
                     const RDM<3>& den3, const RDM<3>& den4) {
  return pack_ci_density_raw(w, state, fock, den0, den1.data(), den2.data(),
                             den3.data(), den4.data(), den1.norb(), 1.0);
}

// Apply the transpose excitation links. A determinant slice can contribute
// outside itself, so parallel ownership is by target state, not by slice.
void scatter_ci_derivative(const Determinants& det, size_t offset, size_t count, const double* dt,
                           double factor, double* target) {
  const int n = det.norb(), p = n*n;
  const size_t lenb = det.lenb(), end = offset+count;
  for (int ij = 0; ij < p; ++ij) {
    const double* input = dt + ij*count;
    const int i = ij%n, j = ij/n;
    for (const auto& link : det.phia(i,j)) {
      const size_t src = size_t(link.target)*lenb, dest = size_t(link.source)*lenb;
      const size_t first = max(src,offset), last = min(src+lenb,end);
      const double weight = factor*link.sign;
      for (size_t d = first; d < last; ++d)
        target[dest+(d-src)] += weight*input[d-offset];
    }
    const auto& links = det.phib(i,j);
    for (size_t ia = offset/lenb; ia < (end+lenb-1)/lenb; ++ia) {
      const size_t base = ia*lenb;
      if (base >= offset && base+lenb <= end) {
        const double* src = input + (base-offset);
        for (const auto& link : links)
          target[base+link.source] += factor*link.sign*src[link.target];
      } else {
        for (const auto& link : links) {
          const size_t d = base + link.target;
          if (d >= offset && d < end)
            target[base+link.source] += factor*link.sign*input[d-offset];
        }
      }
    }
  }
}

bool weights_three_is_diagonal_only(const PackedCIDensities& w, const int diag_state, const size_t norb2) {
  const size_t states = w.zero.size();
  if (diag_state < 0 || static_cast<size_t>(diag_state) >= states) return false;
  const size_t panel_w = norb2 + 1;
  const size_t pairs = w.three.ndim();
  for (size_t st = 0; st < states; ++st) {
    if (static_cast<int>(st) == diag_state) continue;
    const double* p = w.three.element_ptr(0, st * panel_w);
    const size_t n = pairs * panel_w;
    for (size_t i = 0; i < n; ++i)
      if (p[i] != 0.0) return false;
  }
  return true;
}

void contract_ci_chunk(size_t offset, size_t count, double factor, const Civec& ket,
                       const Dvec& d1, const Matrix& d2f, const Matrix& fock,
                       const PackedCIDensities& weights, Dvec& ci_deriv, bool fold_fock,
                       const int diagonal_state = -1) {
  const auto& det = *d1.det();
  auto packed = ci_deriv::packed_derivatives(d1, offset, count, d2f, fock, fold_fock);
  const int p = d1.ij(), states = weights.zero.size();
  const int pairs = weights.two.ndim();
  const size_t rhs = weights.two.mdim();
  const size_t panel_w = static_cast<size_t>(p) + 1;
  Matrix product(count, rhs, true);
  if (diagonal_state >= 0 && diagonal_state < states) {
    for (size_t first = 0; first < rhs; ) {
      const int width = std::min<size_t>(rhs - first, std::numeric_limits<int>::max());
      dgemm_("N", "N", count, width, pairs, 1.0, packed.first->data(), count,
             weights.two.element_ptr(0, first), pairs, 0.0, product.element_ptr(0, first), count);
      first += width;
    }
    const size_t diag_col = static_cast<size_t>(diagonal_state) * panel_w;
    dgemm_("N", "N", count, panel_w, pairs, 1.0, packed.second->data(), count,
           weights.three.element_ptr(0, diag_col), pairs, 1.0, product.element_ptr(0, diag_col), count);
  } else {
    #include <src/smith/caspt2/ci_deriv_gemms.inc>
  }
  // The first column in each target panel also receives its one-body projection.
  for (int m = 0; m < states; ++m)
    ci_deriv::project_columns(count, p, d1.data()+offset, det.size(), weights.one.element_ptr(0,m), true,
                              product.element_ptr(0,size_t(m)*(p+1)));
  const int nth = ::bagel::thread_budget::worker_threads();
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && count*p >= 16384)
#endif
  for (int m = 0; m < states; ++m) {
    const double* scalar = product.element_ptr(0,size_t(m)*(p+1));
    double* result = ci_deriv.data(m)->data();
    for (size_t d = 0; d < count; ++d)
      result[offset+d] += factor*(scalar[d] + weights.zero[m]*ket.data()[offset+d]);
    scatter_ci_derivative(det, offset, count, scalar+count, factor, result);
  }
}

bool matrices_exact_equal(const std::shared_ptr<const Matrix>& a, const std::shared_ptr<const Matrix>& b) {
  if (a == b) return true;
  if (!a || !b || a->ndim() != b->ndim() || a->mdim() != b->mdim()) return false;
  const size_t n = a->size();
  const double* const pa = a->data();
  const double* const pb = b->data();
  for (size_t i = 0; i < n; ++i)
    if (pa[i] != pb[i]) return false;
  return true;
}

bool try_reserve_first_T(const size_t rows, const size_t p, const size_t ijmax,
                         std::unique_ptr<bagel::xms_memory::Workspace>& ws_out) {
  ws_out.reset();
  const size_t words = bagel::csf_rows::product(rows, p);
  constexpr size_t cap_words = (512ull << 20) / sizeof(double);
  if (words == 0 || words > cap_words) return false;
  // Honor small explicit cimaxchunk limits (e.g. unit-test boundaries where chunk < rows*p)
  // while admitting single-ket first_T (~249 MiB on CAS(12,12)) on production chunks >= 16M doubles.
  if (ijmax > 0 && ijmax < words && ijmax < 16000000ull) return false;
  try {
    ws_out.reset(new bagel::xms_memory::Workspace(words * sizeof(double)));
    return true;
  } catch (const bagel::xms_memory::Refused&) {
    ws_out.reset();
    return false;
  }
}

} // namespace

namespace bagel {
namespace SMITH {
namespace MSCASPT2 {

namespace {
inline DeferredFusedBatch*& tls_deferred_fused_batch() {
  static thread_local DeferredFusedBatch* ptr = nullptr;
  return ptr;
}
} // namespace

struct DeferredSlotData {
  bool captured = false;
  bool has_direct4 = false;
  size_t slot = 0;
  int targetJ = 0;
  int targetI = 0;
  double factor = 1.0;
  std::vector<double> c_nm;
  std::vector<double> h_J;
  std::vector<double> h_I;
  std::vector<csf_ci::CompactCanonicalState> delta_can;
  std::vector<csf_ci::direct4::CompactRdm4Can> d4_can;

  // Independent check-mode scalar reference outputs (never retains raw rank-6 inputs)
  bool has_ref = false;
  std::shared_ptr<Matrix> ref_d4_act_sym;
  std::shared_ptr<Matrix> ref_ci_raw;
};

struct DeferredFusedBatchImpl {
  size_t num_slots = 0;
  bool check_mode = false;
  int expected_nstates = 0;
  size_t current_slot = 0;
  bool defer_capture = false;
  bool record_scalar_ref = false;
  bool last_call_deferred = false;
  bool shared_initialized = false;

  int nstates = 0;
  size_t nact = 0;
  size_t rows = 0;
  size_t ndet = 0;
  size_t slab_limit = 0;
  bool row_panels = false;
  size_t row_work_words = 0;
  size_t row_weights_words = 0;
  double min_de0 = 0.0;
  std::shared_ptr<const csf_rdm4::Table> table;
  std::shared_ptr<const SMITH_Info<double>> info;
  std::shared_ptr<const Matrix> fockact;
  std::shared_ptr<const Matrix> xmsmat;
  std::vector<double> e0all;
  std::shared_ptr<const std::vector<FlatDeci3>> deci3_rdm;
  std::shared_ptr<const csf_rdm4::StateRdmCache> rdm_cache;
  std::vector<std::vector<double>> c_owned;
  std::shared_ptr<const CIWfn> rdm23_ciwfn;
  std::vector<std::shared_ptr<RDM<2>>> rdm2_diag;
  std::vector<std::shared_ptr<RDM<3>>> rdm3_diag;
  std::vector<std::shared_ptr<Matrix>> rdm1_xms;

  // Non-owning weak keys for V3/U4 cache lookup/store (zero RMA lifetime retention)
  std::weak_ptr<const Tensor> v2_key;
  std::weak_ptr<const Tensor> h1_key;
  std::weak_ptr<const Tensor> f1_key;
  std::vector<std::weak_ptr<MultiTensor>> t2_mt_keys;
  std::weak_ptr<const Dvec> ci_key;

  std::vector<DeferredSlotData> slots;
};

DeferredFusedBatch::DeferredFusedBatch(const size_t num_slots, const bool check_mode, const int expected_nstates)
    : impl_(std::make_shared<DeferredFusedBatchImpl>()) {
  impl_->num_slots = num_slots;
  impl_->check_mode = check_mode;
  impl_->expected_nstates = expected_nstates;
  impl_->slots.resize(num_slots);
  for (size_t k = 0; k < num_slots; ++k) impl_->slots[k].slot = k;
}

DeferredFusedBatch::~DeferredFusedBatch() {}

void DeferredFusedBatch::set_current_slot(const size_t slot) {
  if (impl_) impl_->current_slot = slot;
}

void DeferredFusedBatch::set_capture_mode(const bool defer_capture, const bool record_scalar_ref) {
  if (!impl_) return;
  impl_->defer_capture = defer_capture;
  impl_->record_scalar_ref = record_scalar_ref;
  impl_->last_call_deferred = false;
}

void DeferredFusedBatch::begin_do_rdm_deriv() {
  if (impl_) impl_->last_call_deferred = false;
}

bool DeferredFusedBatch::last_call_deferred() const {
  return impl_ ? impl_->last_call_deferred : false;
}

bool DeferredFusedBatch::try_get_shared_rdm23(
    const std::shared_ptr<const CIWfn>& ciwfn, const int nstates,
    const std::vector<std::shared_ptr<RDM<2>>>*& r2_out,
    const std::vector<std::shared_ptr<RDM<3>>>*& r3_out) const {
  if (!impl_ || !impl_->defer_capture || !impl_->rdm23_ciwfn || impl_->rdm23_ciwfn != ciwfn ||
      static_cast<int>(impl_->rdm2_diag.size()) != nstates ||
      static_cast<int>(impl_->rdm3_diag.size()) != nstates)
    return false;
  r2_out = &impl_->rdm2_diag;
  r3_out = &impl_->rdm3_diag;
  return true;
}

bool DeferredFusedBatch::slot_captured(const size_t slot) const {
  return (impl_ && slot < impl_->slots.size()) ? impl_->slots[slot].captured : false;
}

bool DeferredFusedBatch::slot_has_ref(const size_t slot) const {
  return (impl_ && slot < impl_->slots.size()) ? impl_->slots[slot].has_ref : false;
}

size_t DeferredFusedBatch::captured_count() const {
  if (!impl_) return 0;
  size_t cnt = 0;
  for (const auto& s : impl_->slots) if (s.captured) ++cnt;
  return cnt;
}

ScopedDeferredFusedBatch::ScopedDeferredFusedBatch(DeferredFusedBatch* const batch)
    : prev_(tls_deferred_fused_batch()) {
  tls_deferred_fused_batch() = batch;
}

ScopedDeferredFusedBatch::~ScopedDeferredFusedBatch() {
  tls_deferred_fused_batch() = prev_;
}

DeferredFusedBatch* current_deferred_fused_batch() {
  return tls_deferred_fused_batch();
}

std::vector<FusedBatchTargetOutput> DeferredFusedBatch::execute(FusedBatchSharedRef& shared_out) {
  Timer timer;
  std::vector<FusedBatchTargetOutput> outputs;
  if (!impl_ || !impl_->shared_initialized) return outputs;

  std::vector<size_t> cap_slots;
  cap_slots.reserve(impl_->slots.size());
  for (size_t k = 0; k < impl_->slots.size(); ++k) {
    if (impl_->slots[k].captured) cap_slots.push_back(k);
  }
  const size_t K_cap = cap_slots.size();
  if (K_cap == 0) return outputs;

  const int nstates = impl_->nstates;
  const size_t nact = impl_->nact;
  const size_t rows = impl_->rows;
  const size_t ndet = impl_->ndet;
  const size_t p = nact * nact;
  const size_t pairs = p * (p + 1) / 2;
  const size_t total_triples = p * (p + 1) * (p + 2) / 6;
  const auto& table = *impl_->table;
  const auto& fockact = *impl_->fockact;
  const auto& d3_all = *impl_->deci3_rdm;
  const auto& opt_cfg = ::bagel::smith_opt::active_config();
  const bool use_rdm_cache = static_cast<bool>(impl_->rdm_cache);
  const bool use_row_panels = impl_->row_panels;

  // Populate shared reference metadata for caller's affine postprocessing patch.
  shared_out.nstates = nstates;
  shared_out.nact = nact;
  shared_out.rows = rows;
  shared_out.min_de0 = impl_->min_de0;
  shared_out.info = impl_->info;
  shared_out.xmsmat = impl_->xmsmat;
  shared_out.e0all = impl_->e0all;
  shared_out.rdm1_xms = impl_->rdm1_xms;
  shared_out.c_ptrs.resize(static_cast<size_t>(nstates), nullptr);
  shared_out.first_ptrs.resize(static_cast<size_t>(nstates), nullptr);
  shared_out.add_one_body = nullptr;
  if (use_rdm_cache) {
    shared_out.rdm_cache_keepalive = impl_->rdm_cache;
    for (int s = 0; s < nstates; ++s) {
      shared_out.c_ptrs[static_cast<size_t>(s)] = impl_->rdm_cache->c_ptr(s);
      shared_out.first_ptrs[static_cast<size_t>(s)] = impl_->rdm_cache->d_ptr(s);
    }
  } else if (use_row_panels) {
    // Bounded row-panel mode: avoid materializing N * rows * p (~2 GiB on SA8-CAS(12,12))
    // first_owned; keep c_owned alive via shared_ptr and evaluate one-body affine patches
    // directly from the CSF excitation table via Hook #6 (shared_out.add_one_body).
    auto c_keep = std::make_shared<std::vector<std::vector<double>>>(impl_->c_owned);
    shared_out.rdm_cache_keepalive = c_keep;
    for (int s = 0; s < nstates; ++s) {
      shared_out.c_ptrs[static_cast<size_t>(s)] = (*c_keep)[static_cast<size_t>(s)].data();
      shared_out.first_ptrs[static_cast<size_t>(s)] = nullptr;
    }
    auto tbl_sp = impl_->table;
    shared_out.add_one_body = [tbl_sp, c_keep, rows, p](const int ist, const double* const op,
                                                        const double scale, double* const dst) {
      if (!op || !dst || scale == 0.0 || ist < 0 || static_cast<size_t>(ist) >= c_keep->size()) return;
      std::vector<std::pair<size_t, double>> nz;
      nz.reserve(p);
      for (size_t pq = 0; pq < p; ++pq) {
        const double w = scale * op[pq];
        if (w != 0.0) nz.emplace_back(pq, w);
      }
      if (nz.empty()) return;
      const auto& ops = tbl_sp->excitations();
      const double* const c_vec = (*c_keep)[static_cast<size_t>(ist)].data();
      constexpr size_t RBLK = 1024;
      const size_t nblk = (rows + RBLK - 1) / RBLK;
      const int nth = ::bagel::thread_budget::worker_threads();
#ifdef _OPENMP
      #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && !omp_in_parallel() && rows >= RBLK)
#endif
      for (size_t b = 0; b < nblk; ++b) {
        const size_t r0 = b * RBLK;
        const size_t r1 = std::min(rows, r0 + RBLK);
        const size_t len = r1 - r0;
        double acc[RBLK];
        std::fill_n(acc, len, 0.0);
        for (const auto& item : nz) {
          const size_t base = item.first * rows + r0;
          const double w = item.second;
          for (size_t i = 0; i < len; ++i)
            acc[i] += w * ops.dot(base + i, c_vec);
        }
        for (size_t i = 0; i < len; ++i) dst[r0 + i] += acc[i];
      }
    };
  } else {
    shared_out.c_owned = impl_->c_owned;
    shared_out.first_owned.resize(static_cast<size_t>(nstates));
    for (int s = 0; s < nstates; ++s) {
      shared_out.c_ptrs[static_cast<size_t>(s)] = shared_out.c_owned[static_cast<size_t>(s)].data();
      shared_out.first_owned[static_cast<size_t>(s)].resize(rows * p);
      table.first(shared_out.c_ptrs[static_cast<size_t>(s)], shared_out.first_owned[static_cast<size_t>(s)].data());
      shared_out.first_ptrs[static_cast<size_t>(s)] = shared_out.first_owned[static_cast<size_t>(s)].data();
    }
  }

  // Temporarily lock weak keys for V3CSFCache / U4CSFCache lookup (zero RMA ownership retained).
  auto v2_sp = impl_->v2_key.lock();
  auto h1_sp = impl_->h1_key.lock();
  auto f1_sp = impl_->f1_key.lock();
  auto ci_sp = impl_->ci_key.lock();
  std::vector<std::shared_ptr<MultiTensor>> t2_locked;
  bool cache_keys_valid = static_cast<bool>(v2_sp && ci_sp && static_cast<int>(impl_->t2_mt_keys.size()) == nstates);
  if (cache_keys_valid) {
    t2_locked.resize(static_cast<size_t>(nstates));
    for (int s = 0; s < nstates; ++s) {
      t2_locked[static_cast<size_t>(s)] = impl_->t2_mt_keys[static_cast<size_t>(s)].lock();
      if (!t2_locked[static_cast<size_t>(s)] || !t2_locked[static_cast<size_t>(s)]->at(s)) {
        cache_keys_valid = false;
        break;
      }
    }
  }

  constexpr size_t max_v3_cache_bytes = 64ull * 1024ull * 1024ull;
  constexpr size_t max_u4_cache_bytes = 64ull * 1024ull * 1024ull;
  const size_t v3_bytes = rows * static_cast<size_t>(nstates) * sizeof(double);
  const size_t u4_bytes = rows * static_cast<size_t>(nstates) * static_cast<size_t>(nstates) * sizeof(double);
  const bool can_cache_v3 = cache_keys_valid && (v3_bytes <= max_v3_cache_bytes);
  const bool can_cache_u4 = !use_row_panels && cache_keys_valid && (u4_bytes <= max_u4_cache_bytes);

  std::shared_ptr<const std::vector<double>> v3_cached;
  std::shared_ptr<const std::vector<double>> u4_cached;
  if (can_cache_v3)
    v3_cached = V3CSFCache::instance().lookup(impl_->info, v2_sp, h1_sp, f1_sp, t2_locked, ci_sp, impl_->table, nstates, nact, rows);
  if (can_cache_u4)
    u4_cached = U4CSFCache::instance().lookup(impl_->info, v2_sp, h1_sp, f1_sp, t2_locked, ci_sp, impl_->table, nstates, nact, rows);

  // Inspect Term 3 sparsity and distinct adiabatic states across all captured targets.
  std::vector<uint8_t> pair_needed(static_cast<size_t>(nstates) * static_cast<size_t>(nstates), 0);
  size_t n_a_needed = 0;
  std::vector<int> uniq_ids;
  std::vector<std::vector<double>> uniq_h;
  auto ensure_uniq = [&](const int st_id, const std::vector<double>& h_vec) -> size_t {
    for (size_t i = 0; i < uniq_ids.size(); ++i)
      if (uniq_ids[i] == st_id) return i;
    uniq_ids.push_back(st_id);
    uniq_h.push_back(h_vec);
    return uniq_ids.size() - 1;
  };
  for (size_t idx = 0; idx < K_cap; ++idx) {
    const auto& sd = impl_->slots[cap_slots[idx]];
    ensure_uniq(sd.targetJ, sd.h_J);
    ensure_uniq(sd.targetI, sd.h_I);
    for (int n = 0; n < nstates; ++n) {
      for (int m = 0; m < nstates; ++m) {
        const size_t nm = static_cast<size_t>(n) * nstates + m;
        if (sd.c_nm[nm] != 0.0 && !pair_needed[nm]) {
          pair_needed[nm] = 1;
          ++n_a_needed;
        }
      }
    }
  }
  const size_t s_uniq = uniq_ids.size();

  // Dedicated CI memory planner & thread-schedule selection (strictly honors zero headroom & cimaxchunk).
  const int total_p = ::bagel::thread_budget::total_threads();
  const size_t budget_bytes = ::bagel::smith_opt::state_memory_budget_bytes(
      opt_cfg, ::bagel::smith_opt::StateMemoryPhase::CIContract, 0, 0);
  const bool zero_budget = (budget_bytes == 0);
  const bool explicit_state_sched = (opt_cfg.state_teams > 0 || opt_cfg.state_inner_threads > 0);
  const size_t ijmax = impl_->info->cimaxchunk();
  const size_t slab_inner_est = choose_fixed_slab_for_inner_par(impl_->slab_limit, rows, pairs, total_p, budget_bytes);
  const size_t nslabs_inner_est = (rows + slab_inner_est - 1) / slab_inner_est;

  const bool adj_sym = use_row_panels && table.is_adjoint_symmetric();
  std::unique_ptr<xms_memory::Workspace> row_work;
  std::unique_ptr<xms_memory::Workspace> first_T_work;
  bool allow_first_T = false;
  if (use_row_panels) {
    row_work.reset(new xms_memory::Workspace(
        csf_rows::product(sizeof(double), csf_rows::plus(impl_->row_work_words, impl_->row_weights_words))));
    allow_first_T = try_reserve_first_T(rows, p, ijmax, first_T_work);
    std::printf("CI_CSF_ROWS rows=%zu tile=%zu workspace=%zu cimaxchunk=%zu\n",
                rows, impl_->slab_limit, impl_->row_work_words, ijmax);
    if (xms_memory::enabled())
      xms_memory::event("ci", "row_workspace", "allocated", {impl_->row_work_words});
  }

  ::bagel::thread_budget::StateSchedule batch_sched;
  if (zero_budget || use_row_panels) {
    batch_sched.outer_teams = 1;
    batch_sched.inner_threads = (opt_cfg.state_inner_threads > 0)
        ? std::min<int>(total_p, opt_cfg.state_inner_threads) : total_p;
  } else if (!explicit_state_sched && (total_p <= 1 || (rows >= 2048 && nslabs_inner_est >= 2))) {
    batch_sched.outer_teams = 1;
    batch_sched.inner_threads = total_p;
  } else if (::bagel::smith_opt::can_parallel_local_states(opt_cfg, nstates)) {
    const size_t est_wbytes = (rows * (K_cap + 2) * (p + 1) + slab_inner_est * pairs) * sizeof(double);
    batch_sched = ::bagel::thread_budget::choose_state_schedule(
        nstates, total_p, est_wbytes, budget_bytes,
        opt_cfg.state_teams, opt_cfg.state_inner_threads);
  } else {
    batch_sched.outer_teams = 1;
    batch_sched.inner_threads = (opt_cfg.state_inner_threads > 0)
        ? std::min<int>(total_p, opt_cfg.state_inner_threads) : total_p;
  }
  size_t slab_batch = use_row_panels
      ? csf_ci::detail::choose_l3_slab(impl_->slab_limit, rows, pairs, adj_sym)
      : choose_fixed_slab_for_inner_par(
            impl_->slab_limit, rows, pairs, batch_sched.inner_threads,
            budget_bytes / static_cast<size_t>(std::max<int>(1, batch_sched.outer_teams)));

  // Persistent Stage A/B baseline bytes (sum_batch, v3_built, v3_can/d4_adj_can, uncached first).
  const size_t prod_ci_col_bytes = (p + 1) * (use_row_panels ? slab_batch : rows) * sizeof(double);
  const size_t persist_bytes =
      K_cap * static_cast<size_t>(nstates) * rows * sizeof(double)
      + (!v3_cached ? static_cast<size_t>(nstates) * rows * sizeof(double) : 0ull)
      + ((!use_rdm_cache && !use_row_panels) ? static_cast<size_t>(nstates) * rows * p * sizeof(double) : 0ull)
      + static_cast<size_t>(nstates) * total_triples * sizeof(double) *
        ((!v3_cached ? 1ull : 0ull) + ((n_a_needed > 0 && !u4_cached) ? 1ull : 0ull));

  // Hybrid Term 3 selection: T3-A (fused into Stage A + U4 cache) vs T3-B (adiabatic-ket Stage B).
  size_t max_u4_cols_per_ket = 0;
  for (int m = 0; m < nstates; ++m) {
    size_t row_cnt = 0;
    for (int dest_m = 0; dest_m < nstates; ++dest_m)
      if (pair_needed[static_cast<size_t>(m) * nstates + dest_m]) ++row_cnt;
    max_u4_cols_per_ket = std::max(max_u4_cols_per_ket, row_cnt);
  }
  const bool populate_full_u4 = can_cache_u4 && (n_a_needed == static_cast<size_t>(nstates) * static_cast<size_t>(nstates));
  const size_t u4_cols_per_ket = populate_full_u4 ? static_cast<size_t>(nstates) : max_u4_cols_per_ket;
  const size_t t3a_extra_bytes =
      static_cast<size_t>(batch_sched.outer_teams) * u4_cols_per_ket * prod_ci_col_bytes
      + static_cast<size_t>(nstates) * static_cast<size_t>(nstates) * rows * sizeof(double);
  const bool t3a_fits_mem = !zero_budget && !use_row_panels &&
      (persist_bytes + t3a_extra_bytes <= budget_bytes) &&
      (t3a_extra_bytes <= budget_bytes / 2ull);
  const size_t n_a_work = populate_full_u4 ? (static_cast<size_t>(nstates) * static_cast<size_t>(nstates)) : n_a_needed;
  const size_t n_b_work = s_uniq * static_cast<size_t>(nstates);
  bool use_t3a = (n_a_needed == 0) ? false : (static_cast<bool>(u4_cached) || ((n_a_work <= n_b_work + s_uniq * 4) && t3a_fits_mem));

  // Enforce cimaxchunk (doubles) workspace ceiling on active CI columns + panel.
  const size_t v3_cols = v3_cached ? 0ull : 1ull;
  if (use_t3a && !u4_cached && ijmax > 0) {
    const size_t min_t3a_doubles = (1ull + v3_cols + u4_cols_per_ket) * (p + 1) * rows + slab_batch * pairs;
    if (min_t3a_doubles > ijmax)
      use_t3a = false;
  }

  // Choose K_chunk strictly within budget_bytes, cimaxchunk, and LP64 BLAS limits.
  const size_t active_u4_cols = (use_t3a && !u4_cached) ? u4_cols_per_ket : 0ull;
  const size_t slab_copies_per_team = use_row_panels ? 1ull : static_cast<size_t>(batch_sched.inner_threads);
  const size_t fixed_ws_per_team =
      ((!use_row_panels || allow_first_T) ? rows * p * sizeof(double) : 0ull)
      + slab_copies_per_team * slab_batch * pairs * sizeof(double)
      + (v3_cols + active_u4_cols) * (prod_ci_col_bytes + total_triples * sizeof(double));
  const size_t fixed_ws_total =
      persist_bytes
      + (active_u4_cols > 0 ? static_cast<size_t>(nstates) * static_cast<size_t>(nstates) * rows * sizeof(double) : 0ull)
      + static_cast<size_t>(batch_sched.outer_teams) * fixed_ws_per_team;
  const size_t per_target_bytes = static_cast<size_t>(batch_sched.outer_teams) * (
      prod_ci_col_bytes
      + 3ull * total_triples * sizeof(double)
      + slab_copies_per_team * slab_batch * (p + 18) * sizeof(double));
  const size_t lp64_lim = static_cast<size_t>(std::numeric_limits<int>::max()) / std::max<size_t>(1, p + 1);
  const size_t lp64_max_k = (lp64_lim > static_cast<size_t>(nstates) + 2)
      ? (lp64_lim - static_cast<size_t>(nstates) - 2) : 1;
  size_t K_chunk = std::min<size_t>(K_cap, lp64_max_k);
  if (zero_budget) {
    K_chunk = 1;
  } else if (per_target_bytes > 0) {
    const size_t avail_for_k = (budget_bytes > fixed_ws_total) ? (budget_bytes - fixed_ws_total) : 0;
    const size_t mem_k = std::max<size_t>(1, avail_for_k / per_target_bytes);
    K_chunk = std::min<size_t>(K_chunk, mem_k);
  }
  if (ijmax > 0) {
    const size_t ci_col_doubles = (p + 1) * (use_row_panels ? slab_batch : rows);
    const size_t fixed_ci_doubles = (v3_cols + active_u4_cols) * ci_col_doubles + slab_batch * pairs;
    const size_t cimax_k = (ijmax > fixed_ci_doubles && ci_col_doubles > 0)
        ? std::max<size_t>(1, (ijmax - fixed_ci_doubles) / ci_col_doubles) : 1;
    K_chunk = std::min<size_t>(K_chunk, cimax_k);
    const size_t total_ci_doubles = (K_chunk + v3_cols + active_u4_cols) * ci_col_doubles;
    if (total_ci_doubles + slab_batch * pairs > ijmax && pairs > 0) {
      if (use_row_panels) {
        const size_t per_r = pairs + (K_chunk + v3_cols + active_u4_cols) * (p + 1);
        slab_batch = csf_rows::slab_rows<xms_memory::Refused>("deferred CI", slab_batch, ijmax, 0, per_r);
      } else {
        const size_t rem = (ijmax > total_ci_doubles) ? (ijmax - total_ci_doubles) : 0;
        slab_batch = csf_rows::slab_rows<xms_memory::Refused>("deferred CI",slab_batch,rem,0,pairs);
      }
    }
  }
  const size_t n_chunks = (K_cap + K_chunk - 1) / K_chunk;

  // Effective thread count honoring explicit single-team budgets (P1-5).
  const int helper_nth = explicit_state_sched
      ? std::max<int>(1, batch_sched.outer_teams * batch_sched.inner_threads)
      : total_p;

  // Pack target-independent v3_can[m] (if v3 miss) and adjoint d4_adj_can[m] (if Term 3 needed & u4 miss) ONCE.
  std::vector<csf_ci::CompactCanonicalState> v3_can;
  if (!v3_cached) {
    v3_can.resize(static_cast<size_t>(nstates));
    ::bagel::thread_budget::ParallelExceptionSlot exc_v3;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(helper_nth) proc_bind(close) if (helper_nth > 1 && nstates > 1)
#endif
    for (int m = 0; m < nstates; ++m) {
      if (exc_v3.has_exception()) continue;
      exc_v3.run([&]() {
        v3_can[static_cast<size_t>(m)] = csf_ci::pack_ci_density_compact_can(
            nact, fockact, d3_all[m].d0,
            d3_all[m].d1.data(), d3_all[m].d2.data(), d3_all[m].d3.data(), nullptr, 1.0);
      });
    }
    exc_v3.rethrow_if_any();
  }

  std::vector<csf_ci::CompactCanonicalState> d4_adj_can;
  if (n_a_needed > 0 && !u4_cached) {
    d4_adj_can.resize(static_cast<size_t>(nstates));
    ::bagel::thread_budget::ParallelExceptionSlot exc_d4;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(helper_nth) proc_bind(close) if (helper_nth > 1 && nstates > 1)
#endif
    for (int m = 0; m < nstates; ++m) {
      if (exc_d4.has_exception()) continue;
      exc_d4.run([&]() {
        const FlatDeci3 d4_m = adjoint_flat_deci3(d3_all[m], nact);
        d4_adj_can[static_cast<size_t>(m)] = csf_ci::pack_ci_density_compact_can(
            nact, fockact, d4_m.d0, d4_m.d1.data(), d4_m.d2.data(), d4_m.d3.data(), nullptr, 1.0);
      });
    }
    exc_d4.rethrow_if_any();
  }

  if (use_row_panels) {
    std::fprintf(stdout,
                 "CI CSF batched gradient: targets=%zu det=%zu csf=%zu states=%d slab=%zu chunks=%zu teams=%dx%d t3=%s rdm_cache=%s v3_cache=%s u4_cache=%s row_panels=1 first_T=%d adj_sym=%d\n",
                 K_cap, ndet, rows, nstates, slab_batch, n_chunks,
                 batch_sched.outer_teams, batch_sched.inner_threads,
                 (n_a_needed == 0) ? "none" : (use_t3a ? "A_fused" : "B_adiabatic"),
                 use_rdm_cache ? "hit" : "miss",
                 v3_cached ? "hit" : (can_cache_v3 ? "miss" : "bypass"),
                 u4_cached ? "hit" : (use_t3a && populate_full_u4 ? "miss" : "bypass"),
                 allow_first_T ? 1 : 0, adj_sym ? 1 : 0);
  } else {
    std::fprintf(stdout,
                 "CI CSF batched gradient: targets=%zu det=%zu csf=%zu states=%d slab=%zu chunks=%zu teams=%dx%d t3=%s rdm_cache=%s v3_cache=%s u4_cache=%s\n",
                 K_cap, ndet, rows, nstates, slab_batch, n_chunks,
                 batch_sched.outer_teams, batch_sched.inner_threads,
                 (n_a_needed == 0) ? "none" : (use_t3a ? "A_fused" : "B_adiabatic"),
                 use_rdm_cache ? "hit" : "miss",
                 v3_cached ? "hit" : (can_cache_v3 ? "miss" : "bypass"),
                 u4_cached ? "hit" : (use_t3a && populate_full_u4 ? "miss" : "bypass"));
  }

  auto gemm = [](int m, int n, int k, const double* a, const double* b, double beta, double* c, int ldc) {
    dgemm_("N", "N", m, n, k, 1.0, a, m, b, k, beta, c, ldc);
  };

  std::vector<std::vector<double>> sum_batch(K_cap, std::vector<double>(rows * static_cast<size_t>(nstates), 0.0));
  std::vector<std::vector<std::vector<double>>> d4_actions(K_cap);
  for (size_t idx = 0; idx < K_cap; ++idx) {
    if (impl_->slots[cap_slots[idx]].has_direct4)
      d4_actions[idx].assign(static_cast<size_t>(nstates), std::vector<double>(p, 0.0));
  }

  std::shared_ptr<std::vector<double>> v3_built;
  if (!v3_cached)
    v3_built = std::make_shared<std::vector<double>>(rows * static_cast<size_t>(nstates), 0.0);
  std::shared_ptr<std::vector<double>> u4_built;
  if (n_a_needed > 0 && use_t3a && !u4_cached)
    u4_built = std::make_shared<std::vector<double>>(rows * static_cast<size_t>(nstates) * static_cast<size_t>(nstates), 0.0);

  enum TwoKind { TK_DELTA = 0, TK_V3 = 1, TK_U4 = 2 };
  struct TwoMapEntry {
    TwoKind kind;
    size_t index; // delta -> idx in [0, K_cap), v3 -> m, u4 -> dest_m
  };

  // Stage A: for each target chunk, evaluate ket m = 0 .. nstates-1 (E_hi & E^(f)_hi generated ONCE per ket/chunk!).
  for (size_t c_beg = 0; c_beg < K_cap; c_beg += K_chunk) {
    const size_t c_end = std::min<size_t>(K_cap, c_beg + K_chunk);
    const bool first_chunk = (c_beg == 0);

    auto eval_stage_a_ket = [&](const int m) {
      std::vector<const csf_ci::CompactCanonicalState*> two_items;
      std::vector<TwoMapEntry> two_map;
      std::vector<size_t> three_to_two;
      std::vector<const csf_ci::direct4::CompactRdm4Can*> d4_items;
      std::vector<size_t> d4_map;

      for (size_t idx = c_beg; idx < c_end; ++idx) {
        const auto& sd = impl_->slots[cap_slots[idx]];
        const auto& dcan = sd.delta_can[static_cast<size_t>(m)];
        if (dcan.has_two) {
          const size_t s_slot = two_items.size();
          two_items.push_back(&dcan);
          two_map.push_back(TwoMapEntry{TK_DELTA, idx});
          if (dcan.has_three)
            three_to_two.push_back(s_slot);
        }
        if (sd.has_direct4 && sd.d4_can[static_cast<size_t>(m)].nonzero) {
          d4_items.push_back(&sd.d4_can[static_cast<size_t>(m)]);
          d4_map.push_back(idx);
        }
      }
      if (first_chunk && !v3_cached && v3_can[static_cast<size_t>(m)].has_two) {
        two_items.push_back(&v3_can[static_cast<size_t>(m)]);
        two_map.push_back(TwoMapEntry{TK_V3, static_cast<size_t>(m)});
      }
      if (first_chunk && n_a_needed > 0 && use_t3a && !u4_cached) {
        for (int dest_m = 0; dest_m < nstates; ++dest_m) {
          const size_t nm = static_cast<size_t>(m) * nstates + dest_m;
          if (!populate_full_u4 && !pair_needed[nm]) continue;
          if (d4_adj_can[static_cast<size_t>(dest_m)].has_two) {
            two_items.push_back(&d4_adj_can[static_cast<size_t>(dest_m)]);
            two_map.push_back(TwoMapEntry{TK_U4, static_cast<size_t>(dest_m)});
          }
        }
      }

      if (two_items.empty() && d4_items.empty()) return;

      std::vector<double> ci_tmp(two_items.size() * rows, 0.0);
      std::vector<double> d4_tmp(d4_items.size() * p, 0.0);
      const double* const pre_first = shared_out.first_ptrs[static_cast<size_t>(m)];
      const double* const pre_sec = (use_rdm_cache && !three_to_two.empty()) ? impl_->rdm_cache->f_ptr(m) : nullptr;

      if (use_row_panels) {
        csf_ci::contract_canonical_rows_batch(
            table, shared_out.c_ptrs[static_cast<size_t>(m)], fockact,
            two_items, three_to_two, d4_items,
            slab_batch, 1.0,
            two_items.empty() ? nullptr : ci_tmp.data(),
            d4_items.empty() ? nullptr : d4_tmp.data(),
            gemm, allow_first_T);
      } else {
        csf_ci::contract_canonical_batch(
            table, shared_out.c_ptrs[static_cast<size_t>(m)], fockact,
            pre_first, pre_sec, two_items, three_to_two, d4_items,
            slab_batch, 1.0,
            two_items.empty() ? nullptr : ci_tmp.data(),
            d4_items.empty() ? nullptr : d4_tmp.data(),
            gemm);
      }

      // Scatter CI outputs (each ket m owns disjoint state slice m in sum_batch[idx], v3_built[m], u4_built[m, *])
      for (size_t s = 0; s < two_map.size(); ++s) {
        const double* const src = ci_tmp.data() + s * rows;
        if (two_map[s].kind == TK_DELTA) {
          const size_t idx = two_map[s].index;
          const double fac = impl_->slots[cap_slots[idx]].factor;
          double* const dst = sum_batch[idx].data() + static_cast<size_t>(m) * rows;
          for (size_t r = 0; r < rows; ++r) dst[r] += fac * src[r];
        } else if (two_map[s].kind == TK_V3) {
          double* const dst = v3_built->data() + static_cast<size_t>(m) * rows;
          std::copy_n(src, rows, dst);
        } else {
          const size_t dest_m = two_map[s].index;
          double* const dst = u4_built->data() + (static_cast<size_t>(m) * nstates + dest_m) * rows;
          std::copy_n(src, rows, dst);
        }
      }

      // Exact original FP64 Direct4 order: slab accumulation FIRST, then subtract_rdm4_normal_order AFTER!
      if (!d4_items.empty()) {
        const double* const r2_ptr = impl_->rdm2_diag[static_cast<size_t>(m)]->data();
        const double* const r3_ptr = impl_->rdm3_diag[static_cast<size_t>(m)]->data();
        std::vector<double> w_tilde;
        for (size_t kd = 0; kd < d4_items.size(); ++kd) {
          const size_t idx = d4_map[kd];
          double* const act_m = d4_actions[idx][static_cast<size_t>(m)].data();
          std::copy_n(d4_tmp.data() + kd * p, p, act_m);
          csf_ci::direct4::reconstruct_w_tilde(*d4_items[kd], w_tilde);
          csf_ci::direct4::subtract_rdm4_normal_order(w_tilde.data(), r2_ptr, r3_ptr, static_cast<int>(nact), act_m);
        }
      }
    };

    if (batch_sched.outer_teams > 1) {
      ::bagel::thread_budget::ScopedNestedBudget nested(batch_sched.outer_teams, batch_sched.inner_threads);
      ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
      #pragma omp parallel num_threads(batch_sched.outer_teams) proc_bind(spread)
#endif
      {
        ::bagel::thread_budget::ScopedWorkerBudget wb(batch_sched.inner_threads);
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (int m = 0; m < nstates; ++m) {
          if (exc.has_exception()) continue;
          exc.run([&]() { eval_stage_a_ket(m); });
        }
      }
      exc.rethrow_if_any();
    } else {
      ::bagel::thread_budget::ScopedWorkerBudget wb(batch_sched.inner_threads);
      for (int m = 0; m < nstates; ++m)
        eval_stage_a_ket(m);
    }
  }

  if (!v3_cached && can_cache_v3)
    V3CSFCache::instance().store(impl_->info, v2_sp, h1_sp, f1_sp, t2_locked, ci_sp, impl_->table, nstates, nact, rows, v3_built);
  if (n_a_needed > 0 && use_t3a && !u4_cached && populate_full_u4)
    U4CSFCache::instance().store(impl_->info, v2_sp, h1_sp, f1_sp, t2_locked, ci_sp, impl_->table, nstates, nact, rows, u4_built);

  // Release temporary strong cache keys now that Stage A cache publication is complete.
  v2_sp.reset();
  h1_sp.reset();
  f1_sp.reset();
  ci_sp.reset();
  t2_locked.clear();

  // In check mode, track max partial/term magnitude across Terms 1/2/3 before cancellation
  // so relative <= 1e-13 tolerance reflects true FP64 rounding floor.
  std::vector<double> check_term_scale(impl_->check_mode ? K_cap : 0, 0.0);
  if (impl_->check_mode) {
    for (size_t idx = 0; idx < K_cap; ++idx) {
      double m1 = 0.0;
      for (double v : sum_batch[idx]) m1 = std::max(m1, std::fabs(v));
      check_term_scale[idx] = std::max(check_term_scale[idx], m1);
    }
  }

  // Term 2 across all K_cap targets: sum_batch[idx][m] += factor * sum_n c_nm[n, m] * v3[n]
  {
    const double* const v3_ptr = v3_cached ? v3_cached->data() : v3_built->data();
    const size_t total_tm = K_cap * static_cast<size_t>(nstates);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(helper_nth) proc_bind(close) if (helper_nth > 1 && total_tm > 1 && rows * total_tm >= 16384)
#endif
    for (size_t tm = 0; tm < total_tm; ++tm) {
      const size_t idx = tm / static_cast<size_t>(nstates);
      const int m = static_cast<int>(tm % static_cast<size_t>(nstates));
      const auto& sd = impl_->slots[cap_slots[idx]];
      double* const dst = sum_batch[idx].data() + static_cast<size_t>(m) * rows;
      for (int n = 0; n < nstates; ++n) {
        const double w_nm = sd.factor * sd.c_nm[static_cast<size_t>(n) * nstates + m];
        if (w_nm == 0.0) continue;
        const double* const src = v3_ptr + static_cast<size_t>(n) * rows;
        for (size_t r = 0; r < rows; ++r) dst[r] += w_nm * src[r];
      }
    }
    if (impl_->check_mode) {
      for (size_t idx = 0; idx < K_cap; ++idx) {
        double m2 = 0.0;
        for (double v : sum_batch[idx]) m2 = std::max(m2, std::fabs(v));
        check_term_scale[idx] = std::max(check_term_scale[idx], m2);
      }
    }
  }

  // Term 3 across all K_cap targets: T3-A (U_{n,m} linear combination) or T3-B (adiabatic-ket Stage B).
  if (n_a_needed > 0) {
    if (use_t3a) {
      const double* const u4_ptr = u4_cached ? u4_cached->data() : u4_built->data();
      const size_t total_tm = K_cap * static_cast<size_t>(nstates);
#ifdef _OPENMP
      #pragma omp parallel for schedule(static) num_threads(helper_nth) proc_bind(close) if (helper_nth > 1 && total_tm > 1 && rows * total_tm >= 16384)
#endif
      for (size_t tm = 0; tm < total_tm; ++tm) {
        const size_t idx = tm / static_cast<size_t>(nstates);
        const int m = static_cast<int>(tm % static_cast<size_t>(nstates));
        const auto& sd = impl_->slots[cap_slots[idx]];
        double* const dst = sum_batch[idx].data() + static_cast<size_t>(m) * rows;
        for (int n = 0; n < nstates; ++n) {
          const double w_nm = sd.factor * sd.c_nm[static_cast<size_t>(n) * nstates + m];
          if (w_nm == 0.0) continue;
          // U_{n,m} = L(D4_m) |c_n> stored at (n * nstates + m) * rows
          const double* const src = u4_ptr + (static_cast<size_t>(n) * nstates + m) * rows;
          for (size_t r = 0; r < rows; ++r) dst[r] += w_nm * src[r];
        }
      }
      if (impl_->check_mode) {
        for (size_t idx = 0; idx < K_cap; ++idx) {
          const auto& sd = impl_->slots[cap_slots[idx]];
          double m3 = 0.0;
          for (int m = 0; m < nstates; ++m) {
            for (int n = 0; n < nstates; ++n) {
              const double w_nm = std::fabs(sd.factor * sd.c_nm[static_cast<size_t>(n) * nstates + m]);
              if (w_nm == 0.0) continue;
              const double* const src = u4_ptr + (static_cast<size_t>(n) * nstates + m) * rows;
              for (size_t r = 0; r < rows; ++r) m3 = std::max(m3, w_nm * std::fabs(src[r]));
            }
          }
          check_term_scale[idx] = std::max(check_term_scale[idx], m3);
        }
      }
    } else {
      // T3-B: compute W^{(A)}_m = L(D4_m) |C^{(A)}> once per distinct adiabatic state A in uniq_ids.
      const int t3b_threads = explicit_state_sched ? batch_sched.inner_threads : total_p;
      size_t slab_t3b = use_row_panels
          ? csf_ci::detail::choose_l3_slab(impl_->slab_limit, rows, pairs, adj_sym)
          : choose_fixed_slab_for_inner_par(impl_->slab_limit, rows, pairs, t3b_threads, budget_bytes);
      if (ijmax > 0 && pairs > 0) {
        if (use_row_panels) {
          const size_t per_r = pairs + static_cast<size_t>(nstates) * (p + 1);
          if (slab_t3b * per_r > ijmax)
            slab_t3b = csf_rows::slab_rows<xms_memory::Refused>("deferred CI T3-B", slab_t3b, ijmax, 0, per_r);
        } else {
          const size_t t3b_ci_doubles = static_cast<size_t>(nstates) * (p + 1) * rows;
          if (t3b_ci_doubles + slab_t3b * pairs > ijmax) {
            const size_t rem = (ijmax > t3b_ci_doubles) ? (ijmax - t3b_ci_doubles) : 0;
            slab_t3b = csf_rows::slab_rows<xms_memory::Refused>("deferred CI T3-B",slab_t3b,rem,0,pairs);
          }
        }
      }
      ::bagel::thread_budget::ScopedWorkerBudget wb_t3b(t3b_threads);
      std::vector<std::vector<double>> w_adiab(s_uniq, std::vector<double>(static_cast<size_t>(nstates) * rows, 0.0));
      const std::vector<size_t> empty_three;
      const std::vector<const csf_ci::direct4::CompactRdm4Can*> empty_d4;
      for (size_t u = 0; u < s_uniq; ++u) {
        const int st_id = uniq_ids[u];
        const auto& h_u = uniq_h[u];
        std::vector<uint8_t> need_m(static_cast<size_t>(nstates), 0);
        for (size_t idx = 0; idx < K_cap; ++idx) {
          const auto& sd = impl_->slots[cap_slots[idx]];
          if (sd.targetJ == st_id) {
            for (int m = 0; m < nstates; ++m) if (sd.h_I[m] != 0.0) need_m[static_cast<size_t>(m)] = 1;
          }
          if (sd.targetI == st_id) {
            for (int m = 0; m < nstates; ++m) if (sd.h_J[m] != 0.0) need_m[static_cast<size_t>(m)] = 1;
          }
        }
        std::vector<const csf_ci::CompactCanonicalState*> d4_items_u;
        std::vector<int> active_m;
        for (int m = 0; m < nstates; ++m) {
          if (need_m[static_cast<size_t>(m)] && d4_adj_can[static_cast<size_t>(m)].has_two) {
            d4_items_u.push_back(&d4_adj_can[static_cast<size_t>(m)]);
            active_m.push_back(m);
          }
        }
        if (d4_items_u.empty()) continue;

        std::vector<double> c_u(rows, 0.0);
        for (int n = 0; n < nstates; ++n) {
          const double hn = h_u[static_cast<size_t>(n)];
          if (hn == 0.0) continue;
          const double* const pn = shared_out.c_ptrs[static_cast<size_t>(n)];
          for (size_t r = 0; r < rows; ++r) c_u[r] += hn * pn[r];
        }
        std::vector<double> first_u;
        if (use_rdm_cache)
          combine_cached_first(*impl_->rdm_cache, nstates, h_u.data(), first_u);

        std::vector<double> tmp_u(d4_items_u.size() * rows, 0.0);
        if (use_row_panels) {
          csf_ci::contract_canonical_rows_batch(
              table, c_u.data(), fockact,
              d4_items_u, empty_three, empty_d4,
              slab_t3b, 1.0, tmp_u.data(), nullptr, gemm, allow_first_T);
        } else {
          csf_ci::contract_canonical_batch(
              table, c_u.data(), fockact,
              use_rdm_cache ? first_u.data() : nullptr, nullptr,
              d4_items_u, empty_three, empty_d4,
              slab_t3b, 1.0, tmp_u.data(), nullptr, gemm);
        }
        for (size_t a = 0; a < active_m.size(); ++a) {
          std::copy_n(tmp_u.data() + a * rows, rows,
                      w_adiab[u].data() + static_cast<size_t>(active_m[a]) * rows);
        }
      }

      // Combine into sum_batch[idx]:
      //   Force (J == I): factor * h_I[m] * W^{(I)}_m
      //   NACME (J != I): factor * 0.5 * (h_I[m] * W^{(J)}_m + h_J[m] * W^{(I)}_m)
      auto find_u = [&](const int st_id) -> size_t {
        for (size_t u = 0; u < s_uniq; ++u) if (uniq_ids[u] == st_id) return u;
        throw std::logic_error("missing adiabatic state in T3-B lookup");
      };
      const size_t total_tm = K_cap * static_cast<size_t>(nstates);
#ifdef _OPENMP
      #pragma omp parallel for schedule(static) num_threads(helper_nth) proc_bind(close) if (helper_nth > 1 && total_tm > 1 && rows * total_tm >= 16384)
#endif
      for (size_t tm = 0; tm < total_tm; ++tm) {
        const size_t idx = tm / static_cast<size_t>(nstates);
        const int m = static_cast<int>(tm % static_cast<size_t>(nstates));
        const auto& sd = impl_->slots[cap_slots[idx]];
        double* const dst = sum_batch[idx].data() + static_cast<size_t>(m) * rows;
        const size_t uJ = find_u(sd.targetJ);
        const size_t uI = find_u(sd.targetI);
        if (sd.targetJ == sd.targetI) {
          const double w = sd.factor * sd.h_I[static_cast<size_t>(m)];
          if (w == 0.0) continue;
          const double* const src = w_adiab[uI].data() + static_cast<size_t>(m) * rows;
          for (size_t r = 0; r < rows; ++r) dst[r] += w * src[r];
        } else {
          const double wJ = sd.factor * 0.5 * sd.h_I[static_cast<size_t>(m)];
          const double wI = sd.factor * 0.5 * sd.h_J[static_cast<size_t>(m)];
          const double* const srcJ = w_adiab[uJ].data() + static_cast<size_t>(m) * rows;
          const double* const srcI = w_adiab[uI].data() + static_cast<size_t>(m) * rows;
          if (wJ != 0.0 && wI != 0.0) {
            for (size_t r = 0; r < rows; ++r) dst[r] += wJ * srcJ[r] + wI * srcI[r];
          } else if (wJ != 0.0) {
            for (size_t r = 0; r < rows; ++r) dst[r] += wJ * srcJ[r];
          } else if (wI != 0.0) {
            for (size_t r = 0; r < rows; ++r) dst[r] += wI * srcI[r];
          }
        }
      }
      if (impl_->check_mode) {
        for (size_t idx = 0; idx < K_cap; ++idx) {
          const auto& sd = impl_->slots[cap_slots[idx]];
          const size_t uJ = find_u(sd.targetJ), uI = find_u(sd.targetI);
          double m3 = 0.0;
          for (int m = 0; m < nstates; ++m) {
            if (sd.targetJ == sd.targetI) {
              const double w = std::fabs(sd.factor * sd.h_I[static_cast<size_t>(m)]);
              if (w == 0.0) continue;
              const double* const src = w_adiab[uI].data() + static_cast<size_t>(m) * rows;
              for (size_t r = 0; r < rows; ++r) m3 = std::max(m3, w * std::fabs(src[r]));
            } else {
              const double wJ = sd.factor * 0.5 * sd.h_I[static_cast<size_t>(m)];
              const double wI = sd.factor * 0.5 * sd.h_J[static_cast<size_t>(m)];
              const double* const srcJ = w_adiab[uJ].data() + static_cast<size_t>(m) * rows;
              const double* const srcI = w_adiab[uI].data() + static_cast<size_t>(m) * rows;
              for (size_t r = 0; r < rows; ++r) m3 = std::max(m3, std::fabs(wJ * srcJ[r] + wI * srcI[r]));
            }
          }
          check_term_scale[idx] = std::max(check_term_scale[idx], m3);
        }
      }
    }
  }

  if (use_row_panels && xms_memory::enabled())
    xms_memory::event("ci", "row_workspace", "last_read");

  // Assemble outputs & run strict <= 1e-13 (abs/rel) check-mode parity audit against independent scalar ref.
  outputs.resize(K_cap);
  std::string first_check_err;
  for (size_t idx = 0; idx < K_cap; ++idx) {
    const size_t slot = cap_slots[idx];
    const auto& sd = impl_->slots[slot];
    auto& out = outputs[idx];
    out.slot = slot;
    out.captured = true;
    out.has_direct4 = sd.has_direct4;
    if (sd.has_direct4) {
      auto d4_mat = std::make_shared<Matrix>(static_cast<int>(nact), static_cast<int>(nact), true);
      for (int m = 0; m < nstates; ++m) {
        const double* const act_m = d4_actions[idx][static_cast<size_t>(m)].data();
        for (size_t col = 0; col < nact; ++col)
          for (size_t row = 0; row < nact; ++row)
            d4_mat->element(static_cast<int>(row), static_cast<int>(col)) += act_m[row + nact * col];
      }
      d4_mat->symmetrize();
      out.d4_act_sym = std::move(d4_mat);
    }
    out.ci_raw = std::make_shared<Matrix>(static_cast<int>(rows), nstates, true);
    std::copy(sum_batch[idx].begin(), sum_batch[idx].end(), out.ci_raw->data());

    if (impl_->check_mode) {
      if (!sd.has_ref || !sd.ref_ci_raw || (sd.has_direct4 && !sd.ref_d4_act_sym))
        throw std::runtime_error("CI_CONTRACT_BATCH_CHECK failed: missing independent scalar reference for slot " + std::to_string(slot));
      double max_dd4 = 0.0, max_ref_d4 = 0.0;
      if (sd.has_direct4) {
        const size_t n2 = out.d4_act_sym->size();
        const double* const a = out.d4_act_sym->data();
        const double* const b = sd.ref_d4_act_sym->data();
        for (size_t i = 0; i < n2; ++i) {
          if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
            throw std::runtime_error("CI_CONTRACT_BATCH_CHECK failed: non-finite direct4 entry");
          max_dd4 = std::max(max_dd4, std::fabs(a[i] - b[i]));
          max_ref_d4 = std::max(max_ref_d4, std::fabs(b[i]));
        }
      }
      double max_dci = 0.0, max_ref_ci = 0.0;
      {
        const size_t nci = out.ci_raw->size();
        const double* const a = out.ci_raw->data();
        const double* const b = sd.ref_ci_raw->data();
        for (size_t i = 0; i < nci; ++i) {
          if (!std::isfinite(a[i]) || !std::isfinite(b[i]))
            throw std::runtime_error("CI_CONTRACT_BATCH_CHECK failed: non-finite CI contraction entry");
          max_dci = std::max(max_dci, std::fabs(a[i] - b[i]));
          max_ref_ci = std::max(max_ref_ci, std::fabs(b[i]));
        }
      }
      const double d4_scale = std::max(1.0, max_ref_d4);
      const double ci_scale = std::max(1.0, std::max(max_ref_ci, check_term_scale[idx]));
      const double d4_tol = 1.0e-13 * d4_scale;
      const double ci_tol = 1.0e-13 * ci_scale;
      const bool ok = (max_dd4 <= d4_tol) && (max_dci <= ci_tol);
      std::ostringstream oss;
      oss << "CI_CONTRACT_BATCH_CHECK slot=" << slot << " targets=" << K_cap
          << std::scientific << std::setprecision(3)
          << " max_dd4=" << max_dd4 << " (ref=" << max_ref_d4 << " tol=" << d4_tol << ")"
          << " max_dci=" << max_dci << " (ref=" << max_ref_ci << " scale=" << ci_scale << " tol=" << ci_tol << ")"
          << (ok ? " PASS" : " FAIL");
      std::cout << oss.str() << std::endl;
      if (!ok && first_check_err.empty())
        first_check_err = oss.str();
    }
  }
  if (!first_check_err.empty())
    throw std::runtime_error(first_check_err);

  bool any_d4 = false;
  for (const auto& out : outputs) if (out.has_direct4) { any_d4 = true; break; }
  if (any_d4) {
    for (int m = 0; m < nstates; ++m)
      std::printf("NATIVE_CSF_RDM4_VJP state=%d rows=%zu\n", m, rows);
  }
  std::printf("CSF_PT2_SOURCE rows=%zu roots=%d\n", rows, nstates);
  timer.tick_print("Fused direct4 + CI derivative contraction (batched)");
  return outputs;
}

} // namespace MSCASPT2
} // namespace SMITH
} // namespace bagel

void MSCASPT2::MSCASPT2::do_rdm_deriv(double factor) {
  Timer timer(1);
  const int nstates = info_->ciwfn()->nstates();
  const auto factored = ::bagel::SMITH::MSCASPT2::detail::get_factored_sssr_deci(this);

  std::shared_ptr<Vec<double>> den0cirdm;
  std::shared_ptr<VecRDM<1>> den1cirdm;
  std::shared_ptr<VecRDM<2>> den2cirdm;
  std::shared_ptr<VecRDM<3>> den3cirdm;
  std::shared_ptr<VecRDM<3>> den4cirdm;
  auto ensure_denci = [&]() {
    if (!den0cirdm)
      tie(den0cirdm, den1cirdm, den2cirdm, den3cirdm, den4cirdm) = feed_denci();
  };
  if (!factored)
    ensure_denci();

  auto* native = native_csf::current();
  if (!native) ci_deriv_ = make_shared<Dvec>(info_->ref()->ciwfn()->det(), nstates);
  const size_t nact  = info_->nact();
  const size_t norb2 = nact * nact;
  const size_t ndet = info_->ref()->ciwfn()->det()->size();
  const size_t ijmax = info_->cimaxchunk();
  if (info_->cimaxchunk() <= 0)
    throw xms_memory::Refused("cimaxchunk must be positive");
  const size_t ijnum = ndet * norb2 * norb2;
  const size_t requested_passes = ndet < 1000 ? 1 : ((mpi__->size() > ((ijnum-1) / ijmax + 1)) && (mpi__->size() != 1)) ? mpi__->size() : (ijnum - 1) / ijmax + 1;
  // Each compact GEMM has a determinant row count and leading dimension
  // representable by the configured LP64 BLAS, even with a large cimaxchunk.
  const size_t max_blas_rows = std::numeric_limits<int>::max();
  const size_t npass = std::max(requested_passes, (ndet-1)/max_blas_rows+1);
  const size_t nsize = (ndet - 1) / npass + 1;

  const auto& opt_cfg = ::bagel::smith_opt::active_config();
  const std::string& mode = opt_cfg.ci_derivative;
  const bool fold_fock = opt_cfg.ci_fock_fold && mode == "packed";
  const std::string csf_mode = native ? "1" : opt_cfg.ci_csf;
  const FockFoldCSR fock_csr = fold_fock ? FockFoldCSR::build(*fockact_) : FockFoldCSR();
  // The same packed densities serve the determinant backend across all row slabs of a bra.
  auto make_weights = [&](int nst, bool fold, int& diag_state_out) {
    ensure_denci();
    std::unique_ptr<PackedCIDensities> weights(new PackedCIDensities(norb2, nstates));
    bool offdiag_three_zero = true;
    for (int mst = 0; mst < nstates; ++mst) {
      const bool d4_nz = pack_ci_density(*weights, mst, *fockact_, *den0cirdm->at(nst, mst), *den1cirdm->at(nst, mst),
                                         *den2cirdm->at(nst, mst), *den3cirdm->at(nst, mst), *den4cirdm->at(nst, mst));
      if (mst != nst && d4_nz)
        offdiag_three_zero = false;
    }
    const bool use_diag_only = opt_cfg.ci_three_diagonal && info_->sssr() &&
        (offdiag_three_zero || weights_three_is_diagonal_only(*weights, nst, norb2));
    diag_state_out = use_diag_only ? nst : -1;
    if (fold)
      fold_fock_correction(*weights, fock_csr, diag_state_out, norb2 + 1);
    return weights;
  };
  auto make_canonical_weights = [&](int nst) {
    ensure_denci();
    const size_t n6 = norb2 * norb2 * norb2;
    bool any_d4_nz = false;
    bool offdiag_d4_zero = true;
    std::vector<uint8_t> mst_d4_nz(static_cast<size_t>(nstates), 0);
    for (int mst = 0; mst < nstates; ++mst) {
      const double* const d4p = den4cirdm->at(nst, mst)->data();
      for (size_t i = 0; i < n6; ++i) {
        if (d4p[i] != 0.0) {
          mst_d4_nz[static_cast<size_t>(mst)] = 1;
          any_d4_nz = true;
          if (mst != nst) offdiag_d4_zero = false;
          break;
        }
      }
    }
    const int diag_state = (any_d4_nz && opt_cfg.ci_three_diagonal && info_->sssr() && offdiag_d4_zero) ? nst : -1;
    std::unique_ptr<csf_ci::CanonicalWeights> weights(
        new csf_ci::CanonicalWeights(nact, static_cast<size_t>(nstates), any_d4_nz, diag_state));
    for (int mst = 0; mst < nstates; ++mst) {
      csf_ci::pack_ci_density_canonical_hi_outer(
          *weights, static_cast<size_t>(mst), *fockact_,
          *den0cirdm->at(nst, mst),
          den1cirdm->at(nst, mst)->data(),
          den2cirdm->at(nst, mst)->data(),
          den3cirdm->at(nst, mst)->data(),
          mst_d4_nz[static_cast<size_t>(mst)] ? den4cirdm->at(nst, mst)->data() : nullptr,
          1.0);
    }
    return weights;
  };
  std::shared_ptr<Dvec> csf_check;
  if (csf_mode!="0") {
    const char* path = !opt_cfg.ci_csf_table.empty() ? opt_cfg.ci_csf_table.c_str()
        : (!opt_cfg.rdm4_csf_table.empty() ? opt_cfg.rdm4_csf_table.c_str() : nullptr);
    if (native) path=native->table_path.c_str();
    const auto det=info_->ref()->ciwfn()->det();
    const auto ci=info_->ref()->civectors();
    std::string reason;
    std::shared_ptr<const csf_rdm4::Table> table;
    if (mpi__->size()!=1) reason="requires single MPI rank";
    else if (mode!="packed") reason="requires packed weights";
    else if (det->nelea()!=det->neleb()) reason="reference is outside singlet sector";
    else if (!path || !*path) reason="no CSF table";
    else {
      try {
        table=csf_rdm4::load(path,nact,det->nelea(),det->neleb(),ndet);
      } catch (const std::invalid_argument& e) {
        reason=e.what();
      }
    }
    std::shared_ptr<const csf_rdm4::StateRdmCache> rdm_cache;
    bool use_rdm_cache = false;
    std::vector<std::vector<double>> projected(nstates);
    std::vector<const double*> c_ptrs(static_cast<size_t>(nstates), nullptr);
    double max_residual=0.0;
    size_t slab=0;
    bool row_panels = false;
    size_t row_work_words = 0;
    size_t row_weights_words = 0;
    std::unique_ptr<xms_memory::Workspace> row_work;
    if (table) {
      const size_t rows=table->ncsf();
      const size_t pairs=norb2*(norb2+1)/2, rhs=size_t(nstates)*(norb2+1);
      const size_t fixed=rhs+2*norb2+2*nstates+1;
      // The CI work budget covers the slab and CI-row panels. The operator
      // table and packed density weights have their own lifetimes.
      if (rows>max_blas_rows || pairs>max_blas_rows || rhs>max_blas_rows)
        reason="LP64 extent";
      else if (rows>ijmax/fixed || pairs>ijmax-rows*fixed ||
               (native && csf_rows::cdf_words(nstates,rows,norb2) > (512ull<<20)/sizeof(double))) {
        // Projected C, final sources, V3, active-state temporary and three
        // auxiliary CI vectors. Product panels and the shared E_hi slab
        // scale with tile width, including the fused direct4 projection.
        const size_t nout = std::max<size_t>(2,nstates);
        const size_t row_fixed = csf_rows::plus(csf_rows::product(4*nout+3,rows),norb2*norb2);
        const size_t per_row = pairs+nout*(norb2+1)+norb2;
        size_t cap = std::min<size_t>(ijmax,csf_rows::plus(row_fixed,(192ull<<20)/sizeof(double)));
        // Weight construction and the direct4 normal-order workspace are
        // separate from cimaxchunk. Budget them against live headroom.
        const size_t weights = csf_rows::product(2*nout+8,csf_rows::product(norb2*norb2,norb2));
        if (auto* pool = xms_memory::ledger()) {
          auto avail = xms_memory::fresh_capacity(csf_rows::product(sizeof(double),csf_rows::plus(cap,weights)));
          avail.intersect(pool->available());
          cap = std::min<size_t>(cap,xms_memory::remaining(avail.bytes/sizeof(double),weights));
        }
        slab = csf_rows::slab_rows<xms_memory::Refused>("CI",rows,cap,row_fixed,per_row);
        row_work_words = row_fixed+slab*per_row;
        row_weights_words = weights;
        row_panels = true;
      } else slab=std::min({rows,nsize,(ijmax-rows*fixed)/pairs});
      rdm_cache = csf_ci::StateRdmCacheRegistry::instance().lookup(ci, fockact_);
      use_rdm_cache = !row_panels && reason.empty() && rdm_cache && rdm_cache->table == table &&
          rdm_cache->rows == rows && rdm_cache->n == nact &&
          rdm_cache->p == norb2 && rdm_cache->nstates == nstates;
      if (row_panels && native) {
        // Native references are already validated at the CI boundary.
        // Avoid the determinant-sized roundtrip scratch in Table::project.
        for (int s=0; s<nstates; ++s) {
          projected[s].resize(rows);
          table->compress(ci->data(s)->data(),projected[s].data());
          c_ptrs[static_cast<size_t>(s)] = projected[s].data();
        }
      } else if (use_rdm_cache && native) {
        for (int s=0; s<nstates; ++s)
          c_ptrs[static_cast<size_t>(s)] = rdm_cache->c_ptr(s);
      } else {
        for (int s=0; s<nstates && reason.empty(); ++s) {
          const double residual=table->project(ci->data(s)->data(),projected[s]);
          if (!(residual<=1.0e-8)) {
            reason="reference singlet projection";
            std::fprintf(stdout,"CI CSF projection rejected: state=%d residual=%.12e\n",s,residual);
          }
          max_residual=std::max(max_residual,residual);
          c_ptrs[static_cast<size_t>(s)] = use_rdm_cache ? rdm_cache->c_ptr(s) : projected[s].data();
        }
      }
    }
    if (!reason.empty()) {
      if (native || csf_mode=="check") throw std::runtime_error("cannot check CSF CI derivative: "+reason);
      std::cout << "    * CI CSF determinant fallback: " << reason << std::endl;
    } else {
      const size_t rows=table->ncsf();
      std::vector<double> sum(rows*nstates,0.0);
      auto gemm=[](int m,int n,int k,const double* a,const double* b,double beta,double* c,int ldc) {
        dgemm_("N","N",m,n,k,1.0,a,m,b,k,beta,c,ldc);
      };
      const bool can_csf_par = !row_panels && ::bagel::smith_opt::can_parallel_local_states(opt_cfg, nstates);
      const size_t pairs = norb2 * (norb2 + 1) / 2;
      std::unique_ptr<xms_memory::Workspace> first_T_work;
      bool allow_first_T = false;
      bool row_work_active = false;
      auto activate_unbatched_row_panels = [&]() {
        if (!row_panels || row_work_active) return;
        row_work.reset(new xms_memory::Workspace(
            csf_rows::product(sizeof(double), csf_rows::plus(row_work_words, row_weights_words))));
        std::printf("CI_CSF_ROWS rows=%zu tile=%zu workspace=%zu cimaxchunk=%zu\n",
                    rows, slab, row_work_words, ijmax);
        if (xms_memory::enabled())
          xms_memory::event("ci", "row_workspace", "allocated", {row_work_words});
        allow_first_T = try_reserve_first_T(rows, norb2, ijmax, first_T_work);
        row_work_active = true;
      };

      if (factored && factored->deci3_rdm && factored->nstates == nstates && factored->nact == nact) {
        // Exact O(N^2) -> O(N) factored SS-SR CSF contraction with Wave 5C:
        //   1. StateRdmCache reuse (zero project/first/second_fock CSR)
        //   2. A2 exact 3-pair canonical normal-ordered hi-outer adjoint (~2.7-2.85x DGEMM cut)
        //   3. Fused direct4 + CI_contr sharing hot E_hi slabs in Stage A
        auto* fused_d4_ctx = factored->fused_direct4;
        const bool do_fused_d4 = (fused_d4_ctx != nullptr &&
            fused_d4_ctx->four_weights != nullptr &&
            fused_d4_ctx->rdm2_diag != nullptr &&
            fused_d4_ctx->rdm3_diag != nullptr &&
            static_cast<int>(fused_d4_ctx->four_weights->size()) == nstates &&
            static_cast<int>(fused_d4_ctx->rdm2_diag->size()) == nstates &&
            static_cast<int>(fused_d4_ctx->rdm3_diag->size()) == nstates);

        // Issue #2 Phase A1 deferred capture (strictly after ALL CSF table/projection/LP64/factored checks).
        auto* deferred_batch = ::bagel::SMITH::MSCASPT2::current_deferred_fused_batch();
        const bool is_force = (factored->targetJ == factored->targetI);
        const bool add_imag = info_->shift_imag() && info_->shift() != 0.0;
        const size_t n4 = norb2 * norb2, n6 = n4 * norb2;
        const auto& d3_all = *factored->deci3_rdm;

        // Admit deferred multi-target row-panel batching whenever compact canonical capture
        // fits both cimaxchunk and live ledger headroom (preserves tiny-chunk unbatched tests).
        const size_t est_capture_words = csf_rows::product(
            2 * static_cast<size_t>(nstates),
            csf_rows::plus(csf_rows::product(3, csf_rows::PackedTriples::words(norb2)),
                           csf_rows::plus(csf_rows::product(2, pairs), norb2)));
        bool allow_row_deferred = !row_panels;
        if (row_panels && ijmax >= est_capture_words) {
          auto* pool = xms_memory::ledger();
          allow_row_deferred = (!pool || pool->available() >= csf_rows::product(sizeof(double), est_capture_words));
        }

        if (allow_row_deferred && deferred_batch && deferred_batch->impl() && deferred_batch->impl()->defer_capture &&
            native != nullptr && info_->sssr() && csf_mode != "check" && opt_cfg.ci_csf != "check") {
          auto* bimpl = deferred_batch->impl();
          const size_t cur_slot = bimpl->current_slot;
          std::string skip_reason;
          if (cur_slot >= bimpl->slots.size())
            skip_reason = "invalid batch slot";
          else if (bimpl->expected_nstates > 0 && nstates != bimpl->expected_nstates)
            skip_reason = "extract_state nstates mismatch";
          else if (xmsmat_ && (!rdm1all_ || static_cast<int>(e0all_.size()) != nstates))
            skip_reason = "missing XMS metadata";
          else if (add_imag && (!etensor1_ || !etensor2_ || !etensor3_ || !etensor4_))
            skip_reason = "missing imaginary-shift tensors";

          // Codex P0 #1: XMS energy-gap conditioning guard prevents FP64 cancellation in split wmn.
          double min_de0 = std::numeric_limits<double>::infinity();
          if (skip_reason.empty() && xmsmat_) {
            for (int i = 0; i < nstates; ++i) {
              for (int j = 0; j < i; ++j) {
                const double de = std::fabs(e0all_[static_cast<size_t>(j)] - e0all_[static_cast<size_t>(i)]);
                if (de > 1.0e-12 && de < min_de0) min_de0 = de;
              }
            }
            if (std::isfinite(min_de0) && min_de0 < 1.0e-4)
              skip_reason = "near-degenerate XMS e0 gap";
          }
          if (!std::isfinite(min_de0)) min_de0 = 1.0;

          if (skip_reason.empty() && bimpl->shared_initialized) {
            if (bimpl->nstates != nstates || bimpl->nact != nact || bimpl->rows != rows ||
                bimpl->row_panels != row_panels ||
                bimpl->table != table || bimpl->info->ciwfn()->civectors() != ci ||
                !matrices_exact_equal(bimpl->fockact, fockact_) ||
                !matrices_exact_equal(bimpl->xmsmat, xmsmat_) ||
                bimpl->e0all != e0all_) {
              skip_reason = "batch reference mismatch across targets";
            }
          }

          if (!skip_reason.empty()) {
            std::cout << "    * CI CSF batch defer bypassed (" << skip_reason << "), using unbatched path" << std::endl;
          } else {
            // Pack compact canonical triangles (5.77x smaller than raw rank-6 inputs) into local candidate first
            // so any exception leaves both bimpl and native->source untouched.
            ::bagel::SMITH::MSCASPT2::DeferredSlotData cand;
            cand.slot = cur_slot;
            cand.captured = true;
            cand.has_direct4 = do_fused_d4;
            cand.targetJ = factored->targetJ;
            cand.targetI = factored->targetI;
            cand.factor = factor;
            cand.c_nm = factored->c_nm;
            cand.h_J = factored->h_J;
            cand.h_I = factored->h_I;
            cand.delta_can.resize(static_cast<size_t>(nstates));
            if (do_fused_d4)
              cand.d4_can.resize(static_cast<size_t>(nstates));

            const int nth_cap = ::bagel::thread_budget::worker_threads();
            const bool par_cap = (nth_cap > 1 && nstates > 1);
            ::bagel::thread_budget::ParallelExceptionSlot exc_cap;
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(nth_cap) proc_bind(close) if (par_cap)
#endif
            for (int m = 0; m < nstates; ++m) {
              if (exc_cap.has_exception()) continue;
              exc_cap.run([&]() {
                ::bagel::thread_budget::ScopedWorkerBudget wb(par_cap ? 1 : nth_cap);
                const double* d1p = factored->delta_d1[m].data();
                const double* d2p = factored->delta_d2[m].data();
                const double* d3p = factored->delta_d3[m].data();
                const double* d4p = factored->delta_d4[m].data();
                std::vector<double> d1_buf, d2_buf, d3_buf, d4_buf;
                if (add_imag) {
                  d1_buf = factored->delta_d1[m];
                  d2_buf = factored->delta_d2[m];
                  d3_buf = factored->delta_d3[m];
                  d4_buf = factored->delta_d4[m];
                  const double* const e1 = etensor1_->at(m, m)->data();
                  const double* const e2 = etensor2_->at(m, m)->data();
                  const double* const e3 = etensor3_->at(m, m)->data();
                  const double* const e4 = etensor4_->at(m, m)->data();
                  for (size_t i = 0; i < norb2; ++i) d1_buf[i] += e1[i];
                  for (size_t i = 0; i < n4; ++i)    d2_buf[i] += e2[i];
                  for (size_t i = 0; i < n6; ++i)    d3_buf[i] += e3[i];
                  for (size_t i = 0; i < n6; ++i)    d4_buf[i] += e4[i];
                  d1p = d1_buf.data();
                  d2p = d2_buf.data();
                  d3p = d3_buf.data();
                  d4p = d4_buf.data();
                }
                cand.delta_can[static_cast<size_t>(m)] = csf_ci::pack_ci_density_compact_can(
                    nact, *fockact_, factored->delta_d0[m], d1p, d2p, d3p, d4p, 1.0);
                if (do_fused_d4) {
                  cand.d4_can[static_cast<size_t>(m)] = csf_ci::direct4::build_compact_rdm4_can(
                      fused_d4_ctx->four_weights->at(static_cast<size_t>(m))->data(), nact);
                }
              });
            }
            exc_cap.rethrow_if_any();

            if (!bimpl->shared_initialized) {
              bimpl->nstates = nstates;
              bimpl->nact = nact;
              bimpl->rows = rows;
              bimpl->ndet = ndet;
              bimpl->slab_limit = slab;
              bimpl->row_panels = row_panels;
              bimpl->row_work_words = row_work_words;
              bimpl->row_weights_words = row_weights_words;
              bimpl->min_de0 = min_de0;
              bimpl->table = table;
              bimpl->info = info_;
              bimpl->fockact = fockact_;
              bimpl->xmsmat = xmsmat_;
              bimpl->e0all = e0all_;
              bimpl->deci3_rdm = factored->deci3_rdm;
              if (use_rdm_cache) {
                bimpl->rdm_cache = rdm_cache;
              } else {
                bimpl->c_owned.resize(static_cast<size_t>(nstates));
                for (int s = 0; s < nstates; ++s)
                  bimpl->c_owned[static_cast<size_t>(s)].assign(c_ptrs[static_cast<size_t>(s)], c_ptrs[static_cast<size_t>(s)] + rows);
              }
              if (xmsmat_) {
                bimpl->rdm1_xms.resize(static_cast<size_t>(nstates) * static_cast<size_t>(nstates));
                for (int j = 0; j < nstates; ++j)
                  for (int i = 0; i < nstates; ++i)
                    bimpl->rdm1_xms[static_cast<size_t>(j) * nstates + i] = rdm1all_->at(j, i)->matrix();
              }
              bimpl->v2_key = v2_;
              bimpl->h1_key = h1_;
              bimpl->f1_key = f1_;
              bimpl->ci_key = ci;
              bimpl->t2_mt_keys.resize(static_cast<size_t>(nstates));
              for (int s = 0; s < nstates; ++s)
                bimpl->t2_mt_keys[static_cast<size_t>(s)] = t2all_[static_cast<size_t>(s)];
              bimpl->shared_initialized = true;
            }
            if (do_fused_d4 && bimpl->rdm2_diag.empty()) {
              bimpl->rdm23_ciwfn = info_->ciwfn();
              bimpl->rdm2_diag = *fused_d4_ctx->rdm2_diag;
              bimpl->rdm3_diag = *fused_d4_ctx->rdm3_diag;
            }
            bimpl->slots[cur_slot] = std::move(cand);
            bimpl->last_call_deferred = true;

            // Install zero placeholder ONLY after capture succeeded so CASPT2::solve_gradient computes exact partial terms.
            native->source = make_shared<Matrix>(rows, nstates, true);
            native->table = table;
            return;
          }
        }

        activate_unbatched_row_panels();

        const bool use_scalar_ref =
            (deferred_batch != nullptr && deferred_batch->impl() != nullptr && deferred_batch->impl()->record_scalar_ref);

        constexpr size_t max_v3_cache_bytes = 64ull * 1024ull * 1024ull;
        const size_t v3_bytes = rows * static_cast<size_t>(nstates) * sizeof(double);
        const bool can_cache_v3 = !use_scalar_ref && (v3_bytes <= max_v3_cache_bytes);
        std::shared_ptr<const std::vector<double>> v3_cached;
        if (can_cache_v3)
          v3_cached = V3CSFCache::instance().lookup(info_, v2_, h1_, f1_, t2all_, ci, table, nstates, nact, rows);

        if (do_fused_d4) {
          fused_d4_ctx->actions.resize(static_cast<size_t>(nstates));
          for (int m = 0; m < nstates; ++m)
            fused_d4_ctx->actions[static_cast<size_t>(m)] = make_shared<RDM<1>>(nact);
        }

        shared_ptr<vector<double>> v3_built;
        if (!v3_cached)
          v3_built = make_shared<vector<double>>(rows * static_cast<size_t>(nstates), 0.0);

        const size_t stage_a_panels = v3_cached ? 1 : 2;
        const size_t rhs_a = stage_a_panels * (norb2 + 1);
        const size_t slab_a_est = std::min<size_t>(slab, 1024);
        const size_t first_mult = use_rdm_cache ? 1 : 3;
        const size_t csf_wbytes = (rows * (rhs_a + first_mult * norb2 + stage_a_panels)
                                   + slab_a_est * pairs
                                   + (stage_a_panels + (do_fused_d4 ? 2 : 0)) * (pairs * norb2 / 3)
                                   + (do_fused_d4 ? n6 : 0)) * sizeof(double);
        const size_t csf_budget_bytes = ::bagel::smith_opt::state_memory_budget_bytes(
            opt_cfg, ::bagel::smith_opt::StateMemoryPhase::CIContract, csf_wbytes, 0);
        const int total_p = ::bagel::thread_budget::total_threads();
        ::bagel::thread_budget::StateSchedule csf_sched;
        if (can_csf_par) {
          csf_sched = ::bagel::thread_budget::choose_state_schedule(
              nstates, total_p, csf_wbytes, csf_budget_bytes,
              opt_cfg.state_teams, opt_cfg.state_inner_threads);
          // Issue #2 Bottleneck #2: eliminate non-divisor nstates tail-wave imbalance (eta < 0.85)
          // by switching to 1 x P inner slab-parallel while preserving 100%-efficient divisor schedules
          // (5x1@5c, 8x1@8c, 4x1@SA8, 8x2@16c) and strictly honoring explicit state_teams/inner overrides.
          if (!use_scalar_ref && opt_cfg.state_teams == 0 && opt_cfg.state_inner_threads == 0 &&
              csf_sched.outer_teams > 1 && total_p > 1 && rows >= static_cast<size_t>(total_p) * 256) {
            const int waves = (nstates + csf_sched.outer_teams - 1) / csf_sched.outer_teams;
            const double eta = static_cast<double>(nstates * csf_sched.inner_threads)
                             / static_cast<double>(total_p * waves);
            if (eta < 0.85) {
              const size_t slab_try = choose_fixed_slab_for_inner_par(slab, rows, pairs, total_p, csf_budget_bytes);
              const size_t nslabs_try = (rows + slab_try - 1) / slab_try;
              if (nslabs_try >= static_cast<size_t>(total_p) * 2) {
                csf_sched.outer_teams = 1;
                csf_sched.inner_threads = total_p;
              }
            }
          }
        } else {
          csf_sched.outer_teams = 1;
          csf_sched.inner_threads = (opt_cfg.state_inner_threads > 0)
              ? std::min<int>(total_p, opt_cfg.state_inner_threads) : total_p;
        }
        // Row contraction shares one E panel across the team. The resident
        // kernel's private-slab heuristic would rescan the CSR table once
        // per smaller slab despite the reservation above.
        const size_t slab_a = row_panels ? slab : use_scalar_ref
            ? std::min<size_t>(slab, csf_sched.outer_teams > 1 ? 1024 : 2048)
            : choose_fixed_slab_for_inner_par(
                  slab, rows, pairs, csf_sched.inner_threads,
                  csf_budget_bytes / static_cast<size_t>(std::max<int>(1, csf_sched.outer_teams)));
        const size_t stage_a_bw = csf_ci::choose_canonical_bw(norb2, stage_a_panels + (do_fused_d4 ? 1 : 0));

        std::fprintf(stdout,"CI CSF gradient: det=%zu csf=%zu states=%d slab=%zu teams=%dx%d projection_max=%.12e check=%d factored=1 canonical=1 rdm_cache=%s fused_d4=%d v3_cache=%s%s\n",
                     ndet,rows,nstates,slab_a,csf_sched.outer_teams,csf_sched.inner_threads,max_residual,csf_mode=="check",
                     use_rdm_cache ? "hit" : "miss", do_fused_d4 ? 1 : 0,
                     v3_cached ? "hit" : (can_cache_v3 ? "miss" : "bypass"),
                     use_scalar_ref ? " scalar_ref=1" : "");

        auto run_contract = [&](const double* c_ket, const csf_ci::CanonicalWeights& w_in,
                                const size_t s_in, const double fac_in, double* out_in,
                                const double* pf_in, const double* ps_in,
                                const csf_ci::FusedDirect4State* f4_in) {
          if (row_panels) {
            csf_ci::contract_canonical_rows(*table,c_ket,*fockact_,w_in,std::min(slab,s_in),fac_in,out_in,gemm,f4_in,allow_first_T);
          } else if (use_scalar_ref) {
            csf_ci::contract_canonical_scalar_ref(*table, c_ket, *fockact_, w_in, s_in, fac_in, out_in, gemm, pf_in, ps_in, f4_in);
          } else {
            csf_ci::contract_canonical(*table, c_ket, *fockact_, w_in, s_in, fac_in, out_in, gemm, pf_in, ps_in, f4_in);
          }
        };

        auto eval_stage_a_state = [&](const int m) {
          const double* d1p = factored->delta_d1[m].data();
          const double* d2p = factored->delta_d2[m].data();
          const double* d3p = factored->delta_d3[m].data();
          const double* d4p = factored->delta_d4[m].data();
          std::vector<double> d1_buf, d2_buf, d3_buf, d4_buf;
          if (add_imag) {
            d1_buf = factored->delta_d1[m];
            d2_buf = factored->delta_d2[m];
            d3_buf = factored->delta_d3[m];
            d4_buf = factored->delta_d4[m];
            const double* const e1 = etensor1_->at(m, m)->data();
            const double* const e2 = etensor2_->at(m, m)->data();
            const double* const e3 = etensor3_->at(m, m)->data();
            const double* const e4 = etensor4_->at(m, m)->data();
            for (size_t i = 0; i < norb2; ++i) d1_buf[i] += e1[i];
            for (size_t i = 0; i < n4; ++i)    d2_buf[i] += e2[i];
            for (size_t i = 0; i < n6; ++i)    d3_buf[i] += e3[i];
            for (size_t i = 0; i < n6; ++i)    d4_buf[i] += e4[i];
            d1p = d1_buf.data();
            d2p = d2_buf.data();
            d3p = d3_buf.data();
            d4p = d4_buf.data();
          }

          bool d4_nz = false;
          for (size_t i = 0; i < n6; ++i) {
            if (d4p[i] != 0.0) {
              d4_nz = true;
              break;
            }
          }

          csf_ci::direct4::CanonicalRdm4Plan d4_plan;
          csf_ci::FusedDirect4State f4s;
          if (do_fused_d4) {
            d4_plan = csf_ci::direct4::build_canonical_rdm4_plan(
                fused_d4_ctx->four_weights->at(static_cast<size_t>(m))->data(), nact, stage_a_bw);
            f4s.plan = &d4_plan;
            f4s.out_p = fused_d4_ctx->actions[static_cast<size_t>(m)]->data();
          }

          const double* const pre_first = use_rdm_cache ? rdm_cache->d_ptr(m) : nullptr;
          const double* const pre_sec = (use_rdm_cache && d4_nz) ? rdm_cache->f_ptr(m) : nullptr;
          double* const dst_m = sum.data() + static_cast<size_t>(m) * rows;
          if (!v3_cached) {
            csf_ci::CanonicalWeights w(nact, 2, /*alloc_three=*/d4_nz, d4_nz ? 0 : -1, stage_a_bw);
            csf_ci::pack_ci_density_canonical_hi_outer(
                w, 0, *fockact_, factored->delta_d0[m], d1p, d2p, d3p, d4_nz ? d4p : nullptr, 1.0);
            csf_ci::pack_ci_density_canonical_hi_outer(
                w, 1, *fockact_, d3_all[m].d0, d3_all[m].d1.data(), d3_all[m].d2.data(), d3_all[m].d3.data(), nullptr, 1.0);
            std::vector<double> out2(rows * 2, 0.0);
            run_contract(c_ptrs[static_cast<size_t>(m)], w, slab_a, 1.0, out2.data(),
                         pre_first, pre_sec, do_fused_d4 ? &f4s : nullptr);
            double* const v3_m = v3_built->data() + static_cast<size_t>(m) * rows;
            for (size_t r = 0; r < rows; ++r) {
              dst_m[r] += factor * out2[r];
              v3_m[r] = out2[rows + r];
            }
          } else {
            csf_ci::CanonicalWeights w(nact, 1, /*alloc_three=*/d4_nz, d4_nz ? 0 : -1, stage_a_bw);
            csf_ci::pack_ci_density_canonical_hi_outer(
                w, 0, *fockact_, factored->delta_d0[m], d1p, d2p, d3p, d4_nz ? d4p : nullptr, 1.0);
            run_contract(c_ptrs[static_cast<size_t>(m)], w, slab_a, factor, dst_m,
                         pre_first, pre_sec, do_fused_d4 ? &f4s : nullptr);
          }

          if (do_fused_d4) {
            csf_ci::direct4::subtract_rdm4_normal_order(
                d4_plan.w_tilde.data(),
                fused_d4_ctx->rdm2_diag->at(static_cast<size_t>(m))->data(),
                fused_d4_ctx->rdm3_diag->at(static_cast<size_t>(m))->data(),
                static_cast<int>(nact),
                fused_d4_ctx->actions[static_cast<size_t>(m)]->data());
          }

          // For off-diagonal NACME (targetJ != targetI), run Term 3 L(D4_m)|C_tilde_m>
          // right inside the same state-parallel worker (has_three=false, 1 panel, canonical hi-outer).
          if (!is_force) {
            std::vector<double> coeffs_m(static_cast<size_t>(nstates), 0.0);
            bool any_c = false;
            for (int n = 0; n < nstates; ++n) {
              const double c = factored->c_nm[static_cast<size_t>(n) * nstates + m];
              coeffs_m[static_cast<size_t>(n)] = c;
              if (c != 0.0) any_c = true;
            }
            if (any_c) {
              std::vector<double> c_tilde(rows, 0.0);
              for (int n = 0; n < nstates; ++n) {
                const double c = coeffs_m[static_cast<size_t>(n)];
                if (c == 0.0) continue;
                const double* const pn = c_ptrs[static_cast<size_t>(n)];
                for (size_t r = 0; r < rows; ++r)
                  c_tilde[r] += c * pn[r];
              }
              std::vector<double> first_tilde;
              if (use_rdm_cache)
                combine_cached_first(*rdm_cache, nstates, coeffs_m.data(), first_tilde);
              const FlatDeci3 d4_m = adjoint_flat_deci3(d3_all[m], nact);
              csf_ci::CanonicalWeights w_d4(nact, 1, /*alloc_three=*/false);
              csf_ci::pack_ci_density_canonical_hi_outer(
                  w_d4, 0, *fockact_, d4_m.d0, d4_m.d1.data(), d4_m.d2.data(), d4_m.d3.data(), nullptr, 1.0);
              run_contract(c_tilde.data(), w_d4, slab_a, factor, dst_m,
                           use_rdm_cache ? first_tilde.data() : nullptr, nullptr, nullptr);
            }
          }
        };

        if (csf_sched.outer_teams > 1) {
          ::bagel::thread_budget::ScopedNestedBudget nested(csf_sched.outer_teams, csf_sched.inner_threads);
          ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
          #pragma omp parallel num_threads(csf_sched.outer_teams) proc_bind(spread)
#endif
          {
            ::bagel::thread_budget::ScopedWorkerBudget wb(csf_sched.inner_threads);
#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 1)
#endif
            for (int m = 0; m < nstates; ++m) {
              if (exc.has_exception()) continue;
              exc.run([&]() { eval_stage_a_state(m); });
            }
          }
          exc.rethrow_if_any();
        } else {
          ::bagel::thread_budget::ScopedWorkerBudget wb(csf_sched.inner_threads);
          for (int m = 0; m < nstates; ++m)
            eval_stage_a_state(m);
        }

        if (do_fused_d4) {
          fused_d4_ctx->executed = true;
          if (native) {
            for (int m = 0; m < nstates; ++m)
              std::printf("NATIVE_CSF_RDM4_VJP state=%d rows=%zu\n", m, rows);
          }
        }

        if (!v3_cached && can_cache_v3)
          V3CSFCache::instance().store(info_, v2_, h1_, f1_, t2all_, ci, table, nstates, nact, rows, v3_built);

        // Term 2: sum[m] += factor * sum_n c_nm * v3[n]
        const double* const v3_ptr = v3_cached ? v3_cached->data() : v3_built->data();
        const int nth_t2 = ::bagel::thread_budget::worker_threads();
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(nth_t2) proc_bind(close) if (nth_t2 > 1 && rows * static_cast<size_t>(nstates) >= 16384)
#endif
        for (int m = 0; m < nstates; ++m) {
          double* const dst = sum.data() + static_cast<size_t>(m) * rows;
          for (int n = 0; n < nstates; ++n) {
            const double w_nm = factor * factored->c_nm[static_cast<size_t>(n) * nstates + m];
            if (w_nm == 0.0) continue;
            const double* const src = v3_ptr + static_cast<size_t>(n) * rows;
            for (size_t r = 0; r < rows; ++r)
              dst[r] += w_nm * src[r];
          }
        }

        // Stage B for Force (targetJ == targetI): rank-1 Term 3 on a single ket |C^{(I)}>!
        if (is_force) {
          const int stage_b_nth = (opt_cfg.state_teams > 0 || opt_cfg.state_inner_threads > 0)
              ? csf_sched.inner_threads : total_p;
          ::bagel::thread_budget::ScopedWorkerBudget wb_b(stage_b_nth);
          std::vector<int> active_m;
          active_m.reserve(nstates);
          for (int m = 0; m < nstates; ++m)
            if (factored->h_I[m] != 0.0)
              active_m.push_back(m);
          if (!active_m.empty()) {
            std::vector<double> c_I(rows, 0.0);
            for (int n = 0; n < nstates; ++n) {
              const double hn = factored->h_I[n];
              if (hn == 0.0) continue;
              const double* const pn = c_ptrs[static_cast<size_t>(n)];
              for (size_t r = 0; r < rows; ++r)
                c_I[r] += hn * pn[r];
            }
            std::vector<double> first_I;
            if (use_rdm_cache)
              combine_cached_first(*rdm_cache, nstates, factored->h_I.data(), first_I);
            const size_t n_active = active_m.size();
            csf_ci::CanonicalWeights w_d4(nact, n_active, /*alloc_three=*/false);
            const int nth_pack = ::bagel::thread_budget::worker_threads();
            ::bagel::thread_budget::ParallelExceptionSlot exc_pack;
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(nth_pack) proc_bind(close) if (nth_pack > 1 && n_active > 1)
#endif
            for (size_t idx = 0; idx < n_active; ++idx) {
              if (exc_pack.has_exception()) continue;
              exc_pack.run([&]() {
                const int m = active_m[idx];
                const FlatDeci3 d4_m = adjoint_flat_deci3(d3_all[m], nact);
                csf_ci::pack_ci_density_canonical_hi_outer(
                    w_d4, idx, *fockact_, d4_m.d0,
                    d4_m.d1.data(), d4_m.d2.data(), d4_m.d3.data(), nullptr, factored->h_I[m]);
              });
            }
            exc_pack.rethrow_if_any();
            const size_t slab_b = row_panels ? slab : use_scalar_ref
                ? std::min<size_t>(slab, 2048)
                : choose_fixed_slab_for_inner_par(slab, rows, pairs, ::bagel::thread_budget::worker_threads(), csf_budget_bytes);
            if (n_active == static_cast<size_t>(nstates)) {
              run_contract(c_I.data(), w_d4, slab_b, factor, sum.data(),
                           use_rdm_cache ? first_I.data() : nullptr, nullptr, nullptr);
            } else {
              std::vector<double> tmp(rows * n_active, 0.0);
              run_contract(c_I.data(), w_d4, slab_b, factor, tmp.data(),
                           use_rdm_cache ? first_I.data() : nullptr, nullptr, nullptr);
              for (size_t idx = 0; idx < n_active; ++idx) {
                double* const dst = sum.data() + static_cast<size_t>(active_m[idx]) * rows;
                const double* const src = tmp.data() + idx * rows;
                for (size_t r = 0; r < rows; ++r)
                  dst[r] += src[r];
              }
            }
          }
        }

        // In check mode Call 2, record independent scalar reference outputs for Phase A2 audit.
        if (use_scalar_ref) {
          auto* bimpl = deferred_batch->impl();
          const size_t cur_slot = bimpl->current_slot;
          if (cur_slot < bimpl->slots.size()) {
            auto& sd = bimpl->slots[cur_slot];
            if (do_fused_d4) {
              auto d4_ref = make_shared<Matrix>(static_cast<int>(nact), static_cast<int>(nact), true);
              for (int m = 0; m < nstates; ++m)
                for (size_t col = 0; col < nact; ++col)
                  for (size_t row = 0; row < nact; ++row)
                    d4_ref->element(static_cast<int>(row), static_cast<int>(col)) +=
                        fused_d4_ctx->actions[static_cast<size_t>(m)]->element(row, col);
              d4_ref->symmetrize();
              sd.ref_d4_act_sym = std::move(d4_ref);
            }
            sd.ref_ci_raw = make_shared<Matrix>(static_cast<int>(rows), nstates, true);
            std::copy(sum.begin(), sum.end(), sd.ref_ci_raw->data());
            sd.has_ref = true;
          }
        }
      } else {
        activate_unbatched_row_panels();
        const size_t rhs = static_cast<size_t>(nstates) * (norb2 + 1);
        const size_t slab_par_est = std::min<size_t>(slab, 2048);
        const size_t csf_wbytes = (rows * (rhs + (use_rdm_cache ? 1 : 3) * norb2 + static_cast<size_t>(nstates))
                                   + slab_par_est * pairs + 2 * (pairs * norb2 / 3) * static_cast<size_t>(nstates)) * sizeof(double);
        const size_t csf_extra_reserved = static_cast<size_t>(nstates) * rows * static_cast<size_t>(nstates) * sizeof(double);
        const size_t csf_budget_bytes = ::bagel::smith_opt::state_memory_budget_bytes(
            opt_cfg, ::bagel::smith_opt::StateMemoryPhase::CIContract, csf_wbytes, csf_extra_reserved);
        const int total_p = ::bagel::thread_budget::total_threads();
        ::bagel::thread_budget::StateSchedule csf_sched;
        if (can_csf_par) {
          csf_sched = ::bagel::thread_budget::choose_state_schedule(
              nstates, total_p, csf_wbytes, csf_budget_bytes,
              opt_cfg.state_teams, opt_cfg.state_inner_threads);
          if (opt_cfg.state_teams == 0 && opt_cfg.state_inner_threads == 0 &&
              csf_sched.outer_teams > 1 && total_p > 1 && rows >= static_cast<size_t>(total_p) * 256) {
            const int waves = (nstates + csf_sched.outer_teams - 1) / csf_sched.outer_teams;
            const double eta = static_cast<double>(nstates * csf_sched.inner_threads)
                             / static_cast<double>(total_p * waves);
            if (eta < 0.85) {
              const size_t slab_try = choose_fixed_slab_for_inner_par(slab, rows, pairs, total_p, csf_budget_bytes);
              if ((rows + slab_try - 1) / slab_try >= static_cast<size_t>(total_p) * 2) {
                csf_sched.outer_teams = 1;
                csf_sched.inner_threads = total_p;
              }
            }
          }
        } else {
          csf_sched.outer_teams = 1;
          csf_sched.inner_threads = (opt_cfg.state_inner_threads > 0)
              ? std::min<int>(total_p, opt_cfg.state_inner_threads) : total_p;
        }
        const size_t slab_par = row_panels ? slab : choose_fixed_slab_for_inner_par(
            slab, rows, pairs, csf_sched.inner_threads,
            csf_budget_bytes / static_cast<size_t>(std::max<int>(1, csf_sched.outer_teams)));
        std::fprintf(stdout,"CI CSF gradient: det=%zu csf=%zu states=%d slab=%zu teams=%dx%d projection_max=%.12e check=%d canonical=1 rdm_cache=%s\n",
                     ndet,rows,nstates,slab_par,csf_sched.outer_teams,csf_sched.inner_threads,max_residual,csf_mode=="check",use_rdm_cache ? "hit" : "miss");
        if (csf_sched.outer_teams > 1) {
          ensure_denci();
          std::vector<std::vector<double>> loc_sums(nstates);
          ::bagel::thread_budget::ScopedNestedBudget nested(csf_sched.outer_teams, csf_sched.inner_threads);
          ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
          #pragma omp parallel num_threads(csf_sched.outer_teams) proc_bind(spread)
#endif
          {
            ::bagel::thread_budget::ScopedWorkerBudget wb(csf_sched.inner_threads);
#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 1)
#endif
            for (int s = 0; s < nstates; ++s) {
              if (exc.has_exception()) continue;
              exc.run([&]() {
                auto weights = make_canonical_weights(s);
                loc_sums[s].assign(rows * nstates, 0.0);
                csf_ci::contract_canonical(
                    *table, c_ptrs[static_cast<size_t>(s)], *fockact_, *weights, slab_par, factor,
                    loc_sums[s].data(), gemm,
                    use_rdm_cache ? rdm_cache->d_ptr(s) : nullptr,
                    use_rdm_cache ? rdm_cache->f_ptr(s) : nullptr,
                    nullptr);
              });
            }
          }
          exc.rethrow_if_any();
          const size_t total_out = rows * static_cast<size_t>(nstates);
          const int nth_red = ::bagel::thread_budget::worker_threads();
#ifdef _OPENMP
          #pragma omp parallel for schedule(static) num_threads(nth_red) proc_bind(close) if (nth_red > 1 && total_out >= 16384)
#endif
          for (size_t idx = 0; idx < total_out; ++idx) {
            double acc = 0.0;
            for (int s = 0; s < nstates; ++s) acc += loc_sums[s][idx];
            sum[idx] = acc;
          }
        } else {
          ::bagel::thread_budget::ScopedWorkerBudget wb(csf_sched.inner_threads);
          for (int s=0; s<nstates; ++s) {
            auto weights = make_canonical_weights(s);
            if (row_panels) {
              csf_ci::contract_canonical_rows(*table,c_ptrs[static_cast<size_t>(s)],*fockact_,*weights,
                                              slab,factor,sum.data(),gemm,nullptr,allow_first_T);
              continue;
            }
            csf_ci::contract_canonical(
                *table, c_ptrs[static_cast<size_t>(s)], *fockact_, *weights, slab_par, factor,
                sum.data(), gemm,
                use_rdm_cache ? rdm_cache->d_ptr(s) : nullptr,
                use_rdm_cache ? rdm_cache->f_ptr(s) : nullptr,
                nullptr);
          }
        }
      }
      if (row_work_active && xms_memory::enabled())
        xms_memory::event("ci","row_workspace","last_read");
      if (native) {
        native->source=make_shared<Matrix>(rows,nstates,true);
        copy(sum.begin(),sum.end(),native->source->data());
        native->table=table;
        printf("CSF_PT2_SOURCE rows=%zu roots=%d\n",rows,nstates);
        return;
      }
      auto target=csf_mode=="check" ? std::make_shared<Dvec>(det,nstates) : ci_deriv_;
      for (int s=0; s<nstates; ++s) table->expand(sum.data()+rows*s,target->data(s)->data());
      if (csf_mode!="check") return;
      csf_check=std::move(target);
    }
  }
  ensure_denci();
  cout << "    * CI Fock correction: " << (fold_fock ? "folded weights" : "determinant columns") << endl;
  for (int nst = 0; nst != nstates; ++nst) {
    if (npass > 1)
      cout << "       - CI derivative contraction (state " << setw(2) << nst + 1 << ") will be done with " << npass << " passes" << endl;

    std::shared_ptr<Dvec> d1;
    std::unique_ptr<PackedCIDensities> weights;
    int diag_state = -1;
    if (mode == "packed") {
      // Dvec stores the complete CI columns consecutively, including across passes.
      d1 = info_->ref()->rdm1deriv(nst);
      rdm2fderiv_ = ci_deriv::fock_projection(*d1, *fockact_);
      weights = make_weights(nst, fold_fock, diag_state);
    } else {
      rdm2fderiv_ = SpinFreeMethod<double>::feed_rdm_2fderiv(info_, fockact_, nst);
    }

    if (npass > 1)
      timer.tick_print("Fock-weighted 2RDM derivative");

    // embarrasingly parallel mode. npass > 1 -> distribute among the nodes.
    // otherwise just do using all the nodes.
    const int nproc = npass > 1 ? 1 : mpi__->size();
    const int ncomm = mpi__->size() / nproc;
    const int icomm = mpi__->rank() / nproc;
    mpi__->split(ncomm);

    for (size_t ipass = 0; ipass != npass; ++ipass) {
      if (ipass % ncomm == icomm && ncomm != icomm) {
        const size_t ioffset = ipass * nsize;
        if (ioffset >= ndet) continue;
        const size_t isize = std::min(nsize, ndet-ioffset);
        if (weights) {
          contract_ci_chunk(ioffset, isize, factor, *info_->ref()->civectors()->data(nst),
                            *d1, *rdm2fderiv_, *fockact_, *weights, *ci_deriv_, fold_fock, diag_state);
        } else {
          tie(rdm0deriv_, rdm1deriv_, rdm2deriv_, rdm3fderiv_)
            = SpinFreeMethod<double>::feed_rdm_deriv(info_, fockact_, nst, ioffset, isize, rdm2fderiv_);
          for (int mst = 0; mst != nstates; ++mst) {
            den0cirdmt = den0cirdm->at(nst, mst);
            den1cirdmt = den1cirdm->at(nst, mst);
            den2cirdmt = den2cirdm->at(nst, mst);
            den3cirdmt = den3cirdm->at(nst, mst);
            den4cirdmt = den4cirdm->at(nst, mst);

            shared_ptr<VectorB> bdata = contract_rdm_deriv(info_->ciwfn(), ioffset, isize, fockact_);
            blas::ax_plus_y_n(factor, bdata->data(), ndet, ci_deriv_->data(mst)->data());
          }
        }

        if (npass > 1) {
          stringstream ss; ss << "Multipassing (" << setw(2) << ipass + 1 << " / " << npass << ")";
          timer.tick_print(ss.str());
        }
      }
    }
    mpi__->merge();
  }

  if (npass > 1)
    for (int mst = 0; mst != nstates; ++mst)
      mpi__->allreduce(ci_deriv_->data(mst)->data(), ndet);
  if (csf_check) {
    double max_abs=0, max_scaled=0;
    for (int s=0; s<nstates; ++s) {
      double dn=0, norm=0;
      for (size_t r=0; r<ndet; ++r) {
        const double d=ci_deriv_->data(s)->data()[r], c=csf_check->data(s)->data()[r];
        if (!std::isfinite(d) || !std::isfinite(c)) throw std::runtime_error("nonfinite CI derivative");
        const double error=c-d;
        dn+=error*error;
        norm+=d*d;
        max_abs=std::max(max_abs,std::abs(error));
      }
      max_scaled=std::max(max_scaled,std::sqrt(dn)/std::max(1.0,std::sqrt(norm)));
    }
    std::fprintf(stdout,"CI CSF gradient check: max_abs=%.12e max_scaled_norm=%.12e\n",max_abs,max_scaled);
    if (!(max_scaled<=2.0e-8)) throw std::runtime_error("CSF CI derivative differs from determinant reference");
  }

}


tuple<shared_ptr<Vec<double>>,shared_ptr<VecRDM<1>>,shared_ptr<VecRDM<2>>,shared_ptr<VecRDM<3>>,shared_ptr<VecRDM<3>>> MSCASPT2::MSCASPT2::feed_denci() {
  const int nstates = info_->ciwfn()->nstates();
  const size_t nact  = info_->nact();

  auto den0cirdm = make_shared<Vec<double>>();
  auto den1cirdm = make_shared<VecRDM<1>>();
  auto den2cirdm = make_shared<VecRDM<2>>();
  auto den3cirdm = make_shared<VecRDM<3>>();
  auto den4cirdm = make_shared<VecRDM<3>>();

  if (auto factored = ::bagel::SMITH::MSCASPT2::detail::get_factored_sssr_deci(this)) {
    if (factored->deci3_rdm && factored->nstates == nstates && factored->nact == nact) {
      const int npairs = nstates * nstates;
      const bool add_imag = info_->shift_imag() && info_->shift() != 0.0;
      const size_t p = nact * nact;
      const size_t n4 = p * p;
      const size_t n6 = n4 * p;
      std::vector<size_t> swap1(p);
      for (size_t q = 0; q < nact; ++q)
        for (size_t r = 0; r < nact; ++r)
          swap1[r + nact * q] = q + nact * r;

      vector<shared_ptr<double>> d0_out(npairs);
      vector<shared_ptr<RDM<1>>> d1_out(npairs);
      vector<shared_ptr<RDM<2>>> d2_out(npairs);
      vector<shared_ptr<RDM<3>>> d3_out(npairs), d4_out(npairs);

      const auto& d3_all = *factored->deci3_rdm;
      const int nth = ::bagel::thread_budget::worker_threads();
      ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
      #pragma omp parallel for schedule(dynamic, 1) num_threads(nth) proc_bind(close) if (nth > 1 && npairs > 1)
#endif
      for (int idx = 0; idx < npairs; ++idx) {
        if (exc.has_exception()) continue;
        exc.run([&]() {
          const int nst = idx / nstates;
          const int mst = idx % nstates;
          const double c = factored->c_nm[static_cast<size_t>(nst) * nstates + mst];
          const auto& dn = d3_all[nst];
          const auto& dm = d3_all[mst];

          const double d0v = (nst == mst ? factored->delta_d0[mst] : 0.0) + c * (dn.d0 + dm.d0);
          d0_out[idx] = make_shared<double>(d0v);

          auto d1 = make_shared<RDM<1>>(nact);
          auto d2 = make_shared<RDM<2>>(nact);
          auto d3 = make_shared<RDM<3>>(nact);
          auto d4 = make_shared<RDM<3>>(nact);

          double* const p1 = d1->data();
          double* const p2 = d2->data();
          double* const p3 = d3->data();
          double* const p4 = d4->data();

          if (nst == mst) {
            std::copy_n(factored->delta_d1[mst].data(), p, p1);
            std::copy_n(factored->delta_d2[mst].data(), n4, p2);
            std::copy_n(factored->delta_d3[mst].data(), n6, p3);
            std::copy_n(factored->delta_d4[mst].data(), n6, p4);
          }
          if (c != 0.0) {
            for (size_t a = 0; a < p; ++a)
              p1[a] += c * (dn.d1[a] + dm.d1[swap1[a]]);
            for (size_t b = 0; b < p; ++b) {
              const size_t sb = swap1[b];
              const double* const s1 = dn.d2.data() + p * b;
              const double* const s2 = dm.d2.data() + p * sb;
              double* const dst = p2 + p * b;
              for (size_t a = 0; a < p; ++a)
                dst[a] += c * (s1[a] + s2[swap1[a]]);
            }
            for (size_t c3 = 0; c3 < p; ++c3) {
              const size_t sc3 = swap1[c3];
              for (size_t b3 = 0; b3 < p; ++b3) {
                const size_t sb3 = swap1[b3];
                const double* const s1 = dn.d3.data() + p * (b3 + p * c3);
                const double* const s2 = dm.d3.data() + p * (sb3 + p * sc3);
                double* const dst = p3 + p * (b3 + p * c3);
                for (size_t a3 = 0; a3 < p; ++a3)
                  dst[a3] += c * (s1[a3] + s2[swap1[a3]]);
              }
            }
          }
          if (add_imag && nst == mst) {
            *d1 += *etensor1_->at(mst, mst);
            *d2 += *etensor2_->at(mst, mst);
            *d3 += *etensor3_->at(mst, mst);
            *d4 += *etensor4_->at(mst, mst);
          }
          d1_out[idx] = std::move(d1);
          d2_out[idx] = std::move(d2);
          d3_out[idx] = std::move(d3);
          d4_out[idx] = std::move(d4);
        });
      }
      exc.rethrow_if_any();

      for (int nst = 0; nst < nstates; ++nst) {
        for (int mst = 0; mst < nstates; ++mst) {
          const int idx = nst * nstates + mst;
          den0cirdm->emplace(nst, mst, std::move(d0_out[idx]));
          den1cirdm->emplace(nst, mst, std::move(d1_out[idx]));
          den2cirdm->emplace(nst, mst, std::move(d2_out[idx]));
          den3cirdm->emplace(nst, mst, std::move(d3_out[idx]));
          den4cirdm->emplace(nst, mst, std::move(d4_out[idx]));
        }
      }
      return tie(den0cirdm, den1cirdm, den2cirdm, den3cirdm, den4cirdm);
    }
  }

  const bool all_local = (mpi__ && mpi__->size() == 1) &&
      ::bagel::smith_opt::tensor_map_windows_are_local(den0ciall) &&
      ::bagel::smith_opt::tensor_map_windows_are_local(den1ciall) &&
      ::bagel::smith_opt::tensor_map_windows_are_local(den2ciall) &&
      ::bagel::smith_opt::tensor_map_windows_are_local(den3ciall) &&
      ::bagel::smith_opt::tensor_map_windows_are_local(den4ciall);

  if (all_local) {
    const int npairs = nstates * nstates;
    const bool add_imag = info_->shift_imag() && info_->shift() != 0.0;
    vector<const Tensor*> t0_v(npairs), t1_v(npairs), t2_v(npairs), t3_v(npairs), t4_v(npairs);
    vector<const RDM<1>*> e1_v(npairs, nullptr);
    vector<const RDM<2>*> e2_v(npairs, nullptr);
    vector<const RDM<3>*> e3_v(npairs, nullptr), e4_v(npairs, nullptr);
    for (int nst = 0; nst < nstates; ++nst) {
      for (int mst = 0; mst < nstates; ++mst) {
        const int idx = nst * nstates + mst;
        t0_v[idx] = den0ciall->at(nst, mst).get();
        t1_v[idx] = den1ciall->at(nst, mst).get();
        t2_v[idx] = den2ciall->at(nst, mst).get();
        t3_v[idx] = den3ciall->at(nst, mst).get();
        t4_v[idx] = den4ciall->at(nst, mst).get();
        if (add_imag && (!info_->sssr() || nst == mst)) {
          e1_v[idx] = etensor1_->at(nst, mst).get();
          e2_v[idx] = etensor2_->at(nst, mst).get();
          e3_v[idx] = etensor3_->at(nst, mst).get();
          e4_v[idx] = etensor4_->at(nst, mst).get();
        }
      }
    }

    vector<shared_ptr<double>> d0_out(npairs);
    vector<shared_ptr<RDM<1>>> d1_out(npairs);
    vector<shared_ptr<RDM<2>>> d2_out(npairs);
    vector<shared_ptr<RDM<3>>> d3_out(npairs), d4_out(npairs);

    const size_t nact2 = nact * nact;
    const size_t nact4 = nact2 * nact2;
    const size_t nact6 = nact4 * nact2;
    const int nth = ::bagel::thread_budget::worker_threads();
    ::bagel::thread_budget::ParallelExceptionSlot exc;

    auto copy_rank2 = [&](const Tensor& src, RDM<1>& dst) {
      const vector<IndexRange> o = src.indexrange();
      const double* const base = src.storage_window().local_data();
      if (o[0].nblock() == 1 && o[1].nblock() == 1 &&
          o[0].front().size() == nact && o[1].front().size() == nact &&
          src.storage_window().localsize() == nact2) {
        std::copy_n(base, nact2, dst.data());
        return;
      }
      const int off0 = o[0].front().offset(), off1 = o[1].front().offset();
      for (auto& i1 : o[1].range())
        for (auto& i0 : o[0].range()) {
          const double* const blk = base + std::get<1>(src.storage_window().locate(generate_hash_key(i0, i1)));
          for (size_t io1 = 0; io1 < i1.size(); ++io1)
            std::copy_n(blk + i0.size() * io1, i0.size(), dst.element_ptr(i0.offset() - off0, io1 + i1.offset() - off1));
        }
    };

    auto copy_rank4 = [&](const Tensor& src, RDM<2>& dst) {
      const vector<IndexRange> o = src.indexrange();
      const double* const base = src.storage_window().local_data();
      if (o[0].nblock() == 1 && o[1].nblock() == 1 && o[2].nblock() == 1 && o[3].nblock() == 1 &&
          o[0].front().size() == nact && o[1].front().size() == nact &&
          o[2].front().size() == nact && o[3].front().size() == nact &&
          src.storage_window().localsize() == nact4) {
        std::copy_n(base, nact4, dst.data());
        return;
      }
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
                                dst.element_ptr(i0.offset() - off0, io1 + i1.offset() - off1,
                                                io2 + i2.offset() - off2, io3 + i3.offset() - off3));
            }
    };

    auto copy_rank6 = [&](const Tensor& src, RDM<3>& dst) {
      const vector<IndexRange> o = src.indexrange();
      const double* const base = src.storage_window().local_data();
      if (o[0].nblock() == 1 && o[1].nblock() == 1 && o[2].nblock() == 1 &&
          o[3].nblock() == 1 && o[4].nblock() == 1 && o[5].nblock() == 1 &&
          o[0].front().size() == nact && o[1].front().size() == nact &&
          o[2].front().size() == nact && o[3].front().size() == nact &&
          o[4].front().size() == nact && o[5].front().size() == nact &&
          src.storage_window().localsize() == nact6) {
        std::copy_n(base, nact6, dst.data());
        return;
      }
      const int off0 = o[0].front().offset(), off1 = o[1].front().offset(), off2 = o[2].front().offset();
      const int off3 = o[3].front().offset(), off4 = o[4].front().offset(), off5 = o[5].front().offset();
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
                                        i0.size(), dst.element_ptr(i0.offset() - off0, io1 + i1.offset() - off1, io2 + i2.offset() - off2,
                                                                   io3 + i3.offset() - off3, io4 + i4.offset() - off4, io5 + i5.offset() - off5));
                }
    };

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) num_threads(nth) proc_bind(close) if (nth > 1 && npairs > 1)
#endif
    for (int idx = 0; idx < npairs; ++idx) {
      if (exc.has_exception()) continue;
      exc.run([&]() {
        d0_out[idx] = make_shared<double>(t0_v[idx]->storage_window().local_data()[0]);
        auto d1 = make_shared<RDM<1>>(nact);
        copy_rank2(*t1_v[idx], *d1);
        auto d2 = make_shared<RDM<2>>(nact);
        copy_rank4(*t2_v[idx], *d2);
        auto d3 = make_shared<RDM<3>>(nact);
        copy_rank6(*t3_v[idx], *d3);
        auto d4 = make_shared<RDM<3>>(nact);
        copy_rank6(*t4_v[idx], *d4);
        if (e1_v[idx]) {
          *d1 += *e1_v[idx];
          *d2 += *e2_v[idx];
          *d3 += *e3_v[idx];
          *d4 += *e4_v[idx];
        }
        d1_out[idx] = std::move(d1);
        d2_out[idx] = std::move(d2);
        d3_out[idx] = std::move(d3);
        d4_out[idx] = std::move(d4);
      });
    }
    exc.rethrow_if_any();

    for (int nst = 0; nst < nstates; ++nst) {
      for (int mst = 0; mst < nstates; ++mst) {
        const int idx = nst * nstates + mst;
        den0cirdm->emplace(nst, mst, std::move(d0_out[idx]));
        den1cirdm->emplace(nst, mst, std::move(d1_out[idx]));
        den2cirdm->emplace(nst, mst, std::move(d2_out[idx]));
        den3cirdm->emplace(nst, mst, std::move(d3_out[idx]));
        den4cirdm->emplace(nst, mst, std::move(d4_out[idx]));
      }
    }
    return tie(den0cirdm, den1cirdm, den2cirdm, den3cirdm, den4cirdm);
  }

  for (int nst = 0; nst != nstates; ++nst) {
    for (int mst = 0; mst != nstates; ++mst) {
        den0cit = den0ciall->at(nst, mst);
        den1cit = den1ciall->at(nst, mst);
        den2cit = den2ciall->at(nst, mst);
        den3cit = den3ciall->at(nst, mst);
        den4cit = den4ciall->at(nst, mst);
        mpi__->barrier();

        // collect den0ci
        {
          unique_ptr<double[]> d0data = den0cit->get_block();
          auto d0 = make_shared<double>(d0data[0]);
          den0cirdm->emplace(nst, mst, d0);
        }

        // collect den1ci
        {
          vector<IndexRange> o = den1cit->indexrange();
          const int off0 = o[0].front().offset();
          const int off1 = o[1].front().offset();
          auto d1 = make_shared<RDM<1>>(nact);
          for (auto& i1 : o[1].range())
            for (auto& i0 : o[0].range()) {
              auto input = den1cit->get_block(i0, i1);
              for (size_t io1 = 0; io1 != i1.size(); ++io1)
                copy_n(&input[0 + i0.size() * io1], i0.size(), d1->element_ptr(i0.offset() - off0, io1 + i1.offset() - off1));
            }
          den1cirdm->emplace(nst, mst, d1);
        }

        // collect den2ci
        {
          vector<IndexRange>o = den2cit->indexrange();
          const int off0 = o[0].front().offset();
          const int off1 = o[1].front().offset();
          const int off2 = o[2].front().offset();
          const int off3 = o[3].front().offset();
          auto d2 = make_shared<RDM<2>>(nact);
          for (auto& i3 : o[3].range())
            for (auto& i2 : o[2].range())
              for (auto& i1 : o[1].range())
                for (auto& i0 : o[0].range()) {
                  auto input = den2cit->get_block(i0, i1, i2, i3);
                  for (size_t io3 = 0; io3 != i3.size(); ++io3)
                    for (size_t io2 = 0; io2 != i2.size(); ++io2)
                      for (size_t io1 = 0; io1 != i1.size(); ++io1)
                        copy_n(&input[0 + i0.size() * (io1 + i1.size() * (io2 + i2.size() * io3))], i0.size(),
                               d2->element_ptr(i0.offset() - off0, io1 + i1.offset() - off1, io2 + i2.offset() - off2, io3 + i3.offset() - off3));
                }
          den2cirdm->emplace(nst, mst, d2);
        }

        // collect den3ci
        {
          vector<IndexRange>o = den3cit->indexrange();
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
                      auto input = den3cit->get_block(i0, i1, i2, i3, i4, i5);
                      for (size_t io5 = 0; io5 != i5.size(); ++io5)
                        for (size_t io4 = 0; io4 != i4.size(); ++io4)
                          for (size_t io3 = 0; io3 != i3.size(); ++io3)
                            for (size_t io2 = 0; io2 != i2.size(); ++io2)
                              for (size_t io1 = 0; io1 != i1.size(); ++io1)
                                copy_n(&input[0 + i0.size() * (io1 + i1.size() * (io2 + i2.size() * (io3 + i3.size() * (io4 + i4.size() * io5))))],
                                       i0.size(), d3->element_ptr(i0.offset() - off0, io1 + i1.offset() - off1, io2 + i2.offset() - off2,
                                       io3 + i3.offset() - off3, io4 + i4.offset() - off4, io5 + i5.offset() - off5));
                    }
          den3cirdm->emplace(nst, mst, d3);
        }

        // collect den4ci
        {
          vector<IndexRange>o = den4cit->indexrange();
          const int off0 = o[0].front().offset();
          const int off1 = o[1].front().offset();
          const int off2 = o[2].front().offset();
          const int off3 = o[3].front().offset();
          const int off4 = o[4].front().offset();
          const int off5 = o[5].front().offset();
          auto d4 = make_shared<RDM<3>>(nact);
          for (auto& i5 : o[5].range())
            for (auto& i4 : o[4].range())
              for (auto& i3 : o[3].range())
                for (auto& i2 : o[2].range())
                  for (auto& i1 : o[1].range())
                    for (auto& i0 : o[0].range()) {
                      auto input = den4cit->get_block(i0, i1, i2, i3, i4, i5);
                      for (size_t io5 = 0; io5 != i5.size(); ++io5)
                        for (size_t io4 = 0; io4 != i4.size(); ++io4)
                          for (size_t io3 = 0; io3 != i3.size(); ++io3)
                            for (size_t io2 = 0; io2 != i2.size(); ++io2)
                              for (size_t io1 = 0; io1 != i1.size(); ++io1)
                                copy_n(&input[0 + i0.size() * (io1 + i1.size() * (io2 + i2.size() * (io3 + i3.size() * (io4 + i4.size() * io5))))],
                                       i0.size(), d4->element_ptr(i0.offset() - off0, io1 + i1.offset() - off1, io2 + i2.offset() - off2,
                                       io3 + i3.offset() - off3, io4 + i4.offset() - off4, io5 + i5.offset() - off5));
                    }
          den4cirdm->emplace(nst, mst, d4);
        }
        // All determinant batches contract the same density for this reference pair.
        if (info_->shift_imag() && info_->shift() != 0.0 && (!info_->sssr() || nst == mst)) {
          *den1cirdm->at(nst, mst) += *etensor1_->at(nst, mst);
          *den2cirdm->at(nst, mst) += *etensor2_->at(nst, mst);
          *den3cirdm->at(nst, mst) += *etensor3_->at(nst, mst);
          *den4cirdm->at(nst, mst) += *etensor4_->at(nst, mst);
        }
    }
  }

  return tie(den0cirdm, den1cirdm, den2cirdm, den3cirdm, den4cirdm);
}


shared_ptr<VectorB> MSCASPT2::MSCASPT2::contract_rdm_deriv(shared_ptr<const CIWfn> ciwfn, int offset, int size, shared_ptr<const Matrix> fock) {
  const size_t ndet = ci_deriv_->data(0)->size();
  const size_t nact  = info_->nact();
  auto out = make_shared<VectorB>(ndet);

  // rdm0deriv contraction
  {
    blas::ax_plus_y_n(*den0cirdmt, rdm0deriv_->data(), size, out->data()+offset);
  }

  // rdm1deriv contraction
  {
    const size_t nact2 = nact * nact;
    dgemv_("N", size, nact2, 1.0, rdm1deriv_->data(), size, den1cirdmt->data(), 1, 1.0, out->data()+offset, 1);
  }

  // rdm2deriv contraction
  {
    const size_t nact2 = nact * nact;
    const size_t nact4 = nact2 * nact2;
    dgemv_("N", size, nact4, 1.0, rdm2deriv_->data(), size, den2cirdmt->data(), 1, 1.0, out->data()+offset, 1);
  }

  // rdm3, 4 deriv contraction
  {
    const size_t nact2 = nact * nact;
    const size_t nact4 = nact2 * nact2;
    const size_t nact5 = nact4 * nact;
    shared_ptr<RDM<3>> den3cif = den4cirdmt->clone();
    dgemm_("N", "T", nact5, nact, nact, -1.0, den4cirdmt->data(), nact5, fock->data(), nact, 1.0, den3cif->data(), nact5);

    const size_t nact6 = nact4 * nact2;
    blas::ax_plus_y_n(1.0, den3cirdmt->data(), nact6, den3cif->data());

    {
      shared_ptr<RDM<2>> den3cis = den2cirdmt->clone();
      for (int i = 0; i != nact; ++i)
        for (int j = 0; j != nact; ++j)
          for (int l = 0; l != nact; ++l)
            for (int m = 0; m != nact; ++m)
              for (int n = 0; n != nact; ++n) {
                den3cis->element(i,l,m,n) += den3cif->element(i,j,j,l,m,n);
                den3cis->element(i,l,m,n) += den3cif->element(m,j,i,l,j,n);
              }
      dgemv_("N", size, nact4, -1.0, rdm2deriv_->data(), size, den3cis->data(), 1, 1.0, out->data()+offset, 1);
    }

    {
      shared_ptr<RDM<2>> den3cis = den2cirdmt->clone();
      for (int i = 0; i != nact; ++i)
        for (int j = 0; j != nact; ++j)
          for (int l = 0; l != nact; ++l)
            for (int m = 0; m != nact; ++m)
              for (int n = 0; n != nact; ++n) {
                den3cis->element(i,l,m,n) += den4cirdmt->element(j,n,i,l,m,j);
                den3cis->element(i,l,m,n) += den4cirdmt->element(i,l,j,n,m,j);
              }
      dgemv_("N", size, nact4, -1.0, rdm3fderiv_->data(), size, den3cis->data(), 1, 1.0, out->data()+offset, 1);
    }

    {
      shared_ptr<Matrix> dtensor = rdm1deriv_->clone();
      // TODO these operations should be made half (nact4 -> nunique)
      dgemm_("N", "T", size, nact2, nact4, 1.0, rdm2deriv_->data(), size, den3cif->data(), nact2, 1.0, dtensor->data(), size);
      dgemm_("N", "N", size, nact2, nact4, 1.0, rdm3fderiv_->data(), size, den4cirdmt->data(), nact4, 1.0, dtensor->data(), size);

      {
        const size_t lena = ciwfn->det()->lena();
        const size_t lenb = ciwfn->det()->lenb();

        for (size_t ij = 0; ij != nact2; ++ij) {
          const size_t j = ij / nact;
          const size_t i = ij - j * nact;

          for (auto& iter : ciwfn->det()->phia(i, j)) {
            const size_t iaJ = iter.source;
            const size_t iaK = iter.target;
            const double sign = static_cast<double>(iter.sign);
            for (size_t ib = 0; ib != lenb; ++ib) {
              const size_t iK = ib + iaK * lenb;
              const size_t iJ = ib + iaJ * lenb;
              if ((iK - offset) < size && iK >= offset)
                (*out)[iJ] += sign * dtensor->element(iK - offset, ij);
            }
          }

          for (size_t ia = 0; ia != lena; ++ia) {
            for (auto& iter : ciwfn->det()->phib(i, j)) {
              const size_t ibJ = iter.source;
              const size_t ibK = iter.target;
              const double sign = static_cast<double>(iter.sign);
              const size_t iK = ibK + ia * lenb;
              const size_t iJ = ibJ + ia * lenb;
              if ((iK - offset) < size && iK >= offset)
                (*out)[iJ] += sign * dtensor->element(iK - offset, ij);
            }
          }
        }
      }
    }
  }

  return out;
}

#endif
