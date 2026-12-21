#pragma once
#include <src/ci/fci/csf_row_panels.h>
#include <src/ci/fci/native_csf/csf_ci_kernel.h>

namespace csf_ci {

namespace detail {

template<class T>
auto check_adjoint_sym_impl(const T& t, int) -> decltype(t.is_adjoint_symmetric()) {
  return t.is_adjoint_symmetric();
}

template<class T>
bool check_adjoint_sym_impl(const T&, long) {
  return false;
}

template<class T>
bool is_adjoint_symmetric(const T& t) {
  return check_adjoint_sym_impl(t, 0);
}

struct PushEdge {
  std::uint32_t dst_r;
  std::uint32_t j;
  std::uint32_t i;
  double val;
};

struct PushScratch {
  std::vector<std::vector<PushEdge>> buckets;
};

// Exact O(nnz) destination-striped transpose-push scatter using E_{p,q}^T == E_{q,p}.
// Walks only the p*count outgoing rows of this slab (1.0x nnz total across all slabs,
// independent of tile size), with zero atomics and deterministic increasing (j, i, k) order.
template<class CSR>
void scatter_slab_transpose_push(
    const CSR& ops, const size_t rows, const size_t n, const size_t p,
    const size_t begin, const size_t count, const size_t states, const size_t* const dst_slots,
    const double factor, const double* const prod, double* const result,
    PushScratch& scratch) {
  if (!count || !states || !rows || !p) return;
  const int wt = ::bagel::thread_budget::worker_threads();
#ifdef _OPENMP
  const bool in_par = (omp_in_parallel() != 0);
#else
  const bool in_par = false;
#endif
  const int T = (!in_par && wt > 1 && p > 1 && rows >= 256) ? static_cast<int>(std::min<size_t>(wt, p)) : 1;
  const size_t NB = (T > 1) ? std::min<size_t>(rows, std::max<size_t>(static_cast<size_t>(T) * 4, 32)) : 1;
  const size_t stripe_len = (rows + NB - 1) / NB;

  if (T == 1) {
    for (size_t j = 0; j < p; ++j) {
      const size_t j_adj = (j / n) + n * (j % n);
      const size_t base = j_adj * rows + begin;
      for (size_t i = 0; i < count; ++i) {
        const auto k0 = ops.offsets[base + i], k1 = ops.offsets[base + i + 1];
        if (k0 == k1) continue;
        const double* const p_ji = prod + (j * states) * count + i;
        for (auto k = k0; k < k1; ++k) {
          const size_t dst_r = static_cast<size_t>(ops.columns[k]);
          const double w = factor * ops.values[k];
          if (!dst_slots) {
            for (size_t s = 0; s < states; ++s)
              result[s * rows + dst_r] += w * p_ji[s * count];
          } else {
            for (size_t s = 0; s < states; ++s)
              result[dst_slots[s] * rows + dst_r] += w * p_ji[s * count];
          }
        }
      }
    }
    return;
  }

  const size_t total_buckets = static_cast<size_t>(T) * NB;
  if (scratch.buckets.size() != total_buckets)
    scratch.buckets.resize(total_buckets);

#ifdef _OPENMP
  #pragma omp parallel num_threads(T) proc_bind(close)
#endif
  {
#ifdef _OPENMP
    const int tid = omp_get_thread_num();
#else
    const int tid = 0;
#endif
    const size_t j0 = (static_cast<size_t>(tid) * p) / static_cast<size_t>(T);
    const size_t j1 = (static_cast<size_t>(tid + 1) * p) / static_cast<size_t>(T);
    auto* const my_b = scratch.buckets.data() + static_cast<size_t>(tid) * NB;
    for (size_t b = 0; b < NB; ++b) my_b[b].clear();
    for (size_t j = j0; j < j1; ++j) {
      const size_t j_adj = (j / n) + n * (j % n);
      const size_t base = j_adj * rows + begin;
      for (size_t i = 0; i < count; ++i) {
        const auto k0 = ops.offsets[base + i], k1 = ops.offsets[base + i + 1];
        for (auto k = k0; k < k1; ++k) {
          const std::uint32_t dst_r = static_cast<std::uint32_t>(ops.columns[k]);
          my_b[dst_r / stripe_len].push_back(
              PushEdge{dst_r, static_cast<std::uint32_t>(j), static_cast<std::uint32_t>(i), ops.values[k]});
        }
      }
    }
  }

#ifdef _OPENMP
  #pragma omp parallel for schedule(dynamic, 1) num_threads(T) proc_bind(close)
#endif
  for (size_t b = 0; b < NB; ++b) {
    for (int tid = 0; tid < T; ++tid) {
      const auto& vec = scratch.buckets[static_cast<size_t>(tid) * NB + b];
      for (const auto& e : vec) {
        const double w = factor * e.val;
        const double* const p_ji = prod + (static_cast<size_t>(e.j) * states) * count + e.i;
        if (!dst_slots) {
          for (size_t s = 0; s < states; ++s)
            result[s * rows + e.dst_r] += w * p_ji[s * count];
        } else {
          for (size_t s = 0; s < states; ++s)
            result[dst_slots[s] * rows + e.dst_r] += w * p_ji[s * count];
        }
      }
    }
  }
}

// Fallback segmented gather for arbitrary nonsymmetric synthetic CSR tables.
template<class CSR>
void gather_slab_segmented(
    const CSR& ops, const size_t rows, const size_t p,
    const size_t begin, const size_t count, const size_t states, const size_t* const dst_slots,
    const double factor, const double* const prod, double* const result) {
  if (!count || !states || !rows || !p) return;
  constexpr size_t block_rows = 256;
#ifdef _OPENMP
  const int nth = ::bagel::thread_budget::worker_threads();
  #pragma omp parallel for schedule(static) num_threads(nth) if (nth > 1 && !omp_in_parallel() && rows * p >= 16384)
#endif
  for (size_t first = 0; first < rows; first += block_rows) {
    const size_t end = std::min(rows, first + block_rows);
    for (size_t j = 0; j < p; ++j) {
      for (size_t r = first; r < end; ++r) {
        const size_t q = j * rows + r;
        for (auto k = ops.offsets[q]; k < ops.offsets[q + 1]; ++k) {
          const size_t col = static_cast<size_t>(ops.columns[k]);
          if (col < begin || col >= begin + count) continue;
          const double w = factor * ops.values[k];
          const size_t i = col - begin;
          if (!dst_slots) {
            for (size_t s = 0; s < states; ++s)
              result[s * rows + r] += w * prod[(j * states + s) * count + i];
          } else {
            for (size_t s = 0; s < states; ++s)
              result[dst_slots[s] * rows + r] += w * prod[(j * states + s) * count + i];
          }
        }
      }
    }
  }
}

inline size_t choose_l3_slab(const size_t tile, const size_t rows, const size_t pairs, const bool sym) {
  size_t eff = std::min(tile, rows);
  if (sym && pairs > 0) {
    const size_t l3_cap = std::max<size_t>(64, (48ull << 20) / (sizeof(double) * pairs));
    eff = std::min(eff, l3_cap);
    if (pairs >= 4096) eff = std::min<size_t>(eff, 512);
  }
  return std::max<size_t>(1, eff);
}

} // namespace detail

// Bounded counterpart of contract_canonical_scalar_ref. Pack the same
// canonical weights and contract only the owned rows of each E_hi slab.
// Uses exact O(nnz) transpose-push scatter on adjoint-symmetric BGCSF01 tables
// (with segmented-gather fallback for nonsymmetric test tables), fused wide
// [CI | direct4] DGEMMs (eliminating N=1 BLAS-2 calls), and optional Tier-1
// single-ket first_T reuse (overwritten in-place by sec_T).
template<class Table, class Fock, class Gemm>
void contract_canonical_rows(const Table& table, const double* c, const Fock& fock,
                             const CanonicalWeights& w, size_t tile, double factor,
                             double* result, Gemm gemm, const FusedDirect4State* fused = nullptr,
                             const bool allow_first_T = false) {
  const size_t rows = table.ncsf(), n = table.norb(), p = n * n;
  const size_t pairs = p * (p + 1) / 2, states = w.states;
  const size_t limit = static_cast<size_t>(std::numeric_limits<int>::max());
  if (!tile || tile > rows || !states || !c || !result || tile > limit || pairs > limit ||
      states > limit / (p + 1) || w.n != n || w.p != p || fock.ndim() != n)
    throw std::invalid_argument("incompatible CSF row panels or LP64 BLAS extent");
  if (fused && (!fused->plan || !fused->out_p || fused->plan->p != p ||
                fused->plan->bw != w.bw || fused->plan->blocks.size() != w.nblocks))
    throw std::invalid_argument("CSF row direct4 plan mismatch");

  const auto& ops = table.excitations();
  const bool sym = detail::is_adjoint_symmetric(table);
  const size_t eff_tile = detail::choose_l3_slab(tile, rows, pairs, sym);
  const ::bagel::csf_rows::Actions<::bagel::csf_rdm4::CSR> a{
      ops, rows, n, c, fock.data(), ::bagel::thread_budget::worker_threads()};
  const bool three = w.has_three && w.three_states;

  // Fuse [w.two_blocks[g] | fused->plan->blocks[g].w] side-by-side so ONE BLAS-3 DGEMM
  // per block evaluates both CI and direct4 on the hot E_hi prefix (zero gemm(m,1,h) calls).
  std::vector<std::vector<double>> fused_two_blocks;
  if (fused) {
    fused_two_blocks.resize(w.nblocks);
    for (size_t g = 0; g < w.nblocks; ++g) {
      const auto& d4b = fused->plan->blocks[g];
      const size_t dc = d4b.c1 - d4b.c0;
      const size_t h = d4b.nrows;
      const size_t ci_words = h * dc * states;
      const size_t d4_words = h * dc;
      fused_two_blocks[g].resize(ci_words + d4_words);
      std::copy_n(w.two_blocks[g].data(), ci_words, fused_two_blocks[g].data());
      std::copy_n(d4b.w.data(), d4_words, fused_two_blocks[g].data() + ci_words);
    }
  }

  detail::PushScratch push_scratch;
  auto scatter_or_gather = [&](const size_t begin, const size_t count, const size_t ns,
                               const size_t* dst_slots, const double* prod_buf) {
    if (sym)
      detail::scatter_slab_transpose_push(ops, rows, n, p, begin, count, ns, dst_slots,
                                          factor, prod_buf, result, push_scratch);
    else
      detail::gather_slab_segmented(ops, rows, p, begin, count, ns, dst_slots,
                                    factor, prod_buf, result);
  };

  std::vector<double> e(eff_tile * pairs);
  std::vector<double> prod0(eff_tile * states);
  std::vector<double> prod(eff_tile * states * p);
  std::vector<double> scratch_blk(fused ? eff_tile * w.bw * (states + 1) : 0);
  std::vector<double> projected(fused ? eff_tile * p : 0), dots(fused ? p * p : 0);

  if (allow_first_T) {
    // Tier-1: single reused row-major first_T[rows * p] (overwritten in-place by sec_T).
    std::vector<double> first_T(rows * p);
    a.build_first_T(first_T.data());

    // Pass 1: primary E_hi + fused direct4 + one-body + zero-body.
    for (size_t begin = 0; begin < rows; begin += eff_tile) {
      const size_t count = std::min(eff_tile, rows - begin);
      const int m = static_cast<int>(count);
      a.doubles_from_transposed(first_T.data(), begin, count, e.data());
      gemm(m, static_cast<int>(states), static_cast<int>(pairs),
           e.data(), w.two_col0.data(), 0.0, prod0.data(), m);
      for (size_t g = 0; g < w.nblocks; ++g) {
        const size_t c0 = g * w.bw, c1 = std::min(p, c0 + w.bw);
        const size_t dc = c1 - c0, h = c1 * (c1 + 1) / 2;
        if (!fused) {
          gemm(m, static_cast<int>(dc * states), static_cast<int>(h),
               e.data(), w.two_blocks[g].data(), 0.0, prod.data() + c0 * states * count, m);
        } else {
          const size_t ci_cols = dc * states;
          gemm(m, static_cast<int>(ci_cols + dc), static_cast<int>(h),
               e.data(), fused_two_blocks[g].data(), 0.0, scratch_blk.data(), m);
          std::copy_n(scratch_blk.data(), ci_cols * count, prod.data() + c0 * states * count);
          for (size_t lc = 0; lc < dc; ++lc)
            std::copy_n(scratch_blk.data() + (ci_cols + lc) * count, count,
                        projected.data() + fused->plan->rev[c0 + lc] * count);
        }
      }
      if (fused)
        direct4::add_rdm4_vjp_slab_hi_outer(e.data(), projected.data(), m, static_cast<int>(p),
                                             dots.data(), fused->out_p);

      // One-body projection directly from first_T (zero a.d recomputation).
      a.tasks(p, p * count, [&](size_t j) {
        double* const dst = e.data() + j * count;
        for (size_t i = 0; i < count; ++i) dst[i] = first_T[(begin + i) * p + j];
      });
      gemm(m, static_cast<int>(states), static_cast<int>(p), e.data(), w.one.data(), 1.0, prod0.data(), m);
      for (size_t s = 0; s < states; ++s) {
        double* const res = result + s * rows + begin;
        const double* const p0s = prod0.data() + s * count;
        const double w0 = w.zero[s];
        for (size_t i = 0; i < count; ++i) res[i] += factor * (p0s[i] + w0 * c[begin + i]);
      }
      scatter_or_gather(begin, count, states, nullptr, prod.data());
    }

    std::vector<std::vector<double>>().swap(fused_two_blocks);
    std::vector<double>().swap(scratch_blk);
    std::vector<double>().swap(projected);
    std::vector<double>().swap(dots);

    // Pass 2: optional Fock-weighted E^(f)_hi via in-place sec_T overwrite.
    if (three) {
      a.build_sec_T_inplace(first_T.data());
      const size_t ns = w.three_states;
      const size_t s0 = (ns != states) ? static_cast<size_t>(w.diag_state) : 0;
      std::vector<size_t> slot_map(ns);
      for (size_t ls = 0; ls < ns; ++ls) slot_map[ls] = s0 + ls;
      prod0.resize(eff_tile * ns);
      prod.resize(eff_tile * ns * p);
      for (size_t begin = 0; begin < rows; begin += eff_tile) {
        const size_t count = std::min(eff_tile, rows - begin);
        const int m = static_cast<int>(count);
        a.doubles_from_transposed(first_T.data(), begin, count, e.data());
        gemm(m, static_cast<int>(ns), static_cast<int>(pairs),
             e.data(), w.three_col0.data(), 0.0, prod0.data(), m);
        for (size_t g = 0; g < w.nblocks; ++g) {
          const size_t c0 = g * w.bw, c1 = std::min(p, c0 + w.bw);
          const size_t dc = c1 - c0, h = c1 * (c1 + 1) / 2;
          gemm(m, static_cast<int>(dc * ns), static_cast<int>(h),
               e.data(), w.three_blocks[g].data(), 0.0, prod.data() + c0 * ns * count, m);
        }
        for (size_t ls = 0; ls < ns; ++ls) {
          double* const res = result + slot_map[ls] * rows + begin;
          const double* const p0s = prod0.data() + ls * count;
          for (size_t i = 0; i < count; ++i) res[i] += factor * p0s[i];
        }
        scatter_or_gather(begin, count, ns, (ns == states && s0 == 0) ? nullptr : slot_map.data(), prod.data());
      }
    }
    return;
  }

  // Tier-2: strict bounded row-panel path without full rows*p storage.
  std::vector<double> weighted(three ? rows : 0);
  if (three) a.weight(weighted.data());
  for (size_t begin = 0; begin < rows; begin += eff_tile) {
    const size_t count = std::min(eff_tile, rows - begin);
    const int m = static_cast<int>(count);
    auto pass = [&](const bool use_f) {
      const size_t ns = use_f ? w.three_states : states;
      const size_t s0 = (ns != states) ? static_cast<size_t>(w.diag_state) : 0;
      const double beta = use_f ? 1.0 : 0.0;
      a.doubles(begin, count, e.data(), use_f ? weighted.data() : nullptr);
      const auto& col0 = use_f ? w.three_col0 : w.two_col0;
      const auto& blocks = use_f ? w.three_blocks : w.two_blocks;
      gemm(m, static_cast<int>(ns), static_cast<int>(pairs),
           e.data(), col0.data(), beta, prod0.data() + s0 * count, m);
      for (size_t g = 0; g < w.nblocks; ++g) {
        const size_t c0 = g * w.bw, c1 = std::min(p, c0 + w.bw);
        const size_t dc = c1 - c0, h = c1 * (c1 + 1) / 2;
        if (!use_f && fused) {
          const size_t ci_cols = dc * states;
          gemm(m, static_cast<int>(ci_cols + dc), static_cast<int>(h),
               e.data(), fused_two_blocks[g].data(), 0.0, scratch_blk.data(), m);
          std::copy_n(scratch_blk.data(), ci_cols * count, prod.data() + c0 * states * count);
          for (size_t lc = 0; lc < dc; ++lc)
            std::copy_n(scratch_blk.data() + (ci_cols + lc) * count, count,
                        projected.data() + fused->plan->rev[c0 + lc] * count);
        } else if (ns == states) {
          gemm(m, static_cast<int>(dc * ns), static_cast<int>(h),
               e.data(), blocks[g].data(), beta, prod.data() + c0 * states * count, m);
        } else if (ns == 1 && states <= limit / count) {
          gemm(m, static_cast<int>(dc), static_cast<int>(h),
               e.data(), blocks[g].data(), beta,
               prod.data() + (c0 * states + s0) * count, static_cast<int>(states * count));
        } else {
          for (size_t j = c0; j < c1; ++j)
            gemm(m, static_cast<int>(ns), static_cast<int>(h),
                 e.data(), blocks[g].data() + (j - c0) * h * ns, beta,
                 prod.data() + (j * states + s0) * count, m);
        }
      }
      if (fused && !use_f)
        direct4::add_rdm4_vjp_slab_hi_outer(e.data(), projected.data(), m, static_cast<int>(p),
                                             dots.data(), fused->out_p);
    };
    pass(false);
    if (three) pass(true);

    // Parallel first-order singles projection (reusing dead E_hi buffer).
    a.tasks(p, p * count, [&](size_t j) {
      double* const dst = e.data() + j * count;
      for (size_t i = 0; i < count; ++i) dst[i] = a.d(j, begin + i);
    });
    gemm(m, static_cast<int>(states), static_cast<int>(p), e.data(), w.one.data(), 1.0, prod0.data(), m);
    for (size_t s = 0; s < states; ++s) {
      double* const res = result + s * rows + begin;
      const double* const p0s = prod0.data() + s * count;
      const double w0 = w.zero[s];
      for (size_t i = 0; i < count; ++i) res[i] += factor * (p0s[i] + w0 * c[begin + i]);
    }
    scatter_or_gather(begin, count, states, nullptr, prod.data());
  }
}

// Multi-target batched bounded row-panel Fused direct4 + CI_contr kernel for one ket |c>.
// Evaluates C_two CI items + K_3 3-body items + K_d4 direct4 items sharing L3-hot E_hi slabs,
// fused [CI | col0 | D4] wide DGEMMs, O(nnz) destination-striped transpose-push scatter,
// and 2-tier single-excitation reuse (Tier-1 single reused first_T -> in-place sec_T;
// Tier-2 unique-column deduplication for huge active spaces like CAS(14,14)+).
template<class Table, class Fock, class Gemm>
void contract_canonical_rows_batch(
    const Table& table, const double* const c, const Fock& fock,
    const std::vector<const CompactCanonicalState*>& two_items,
    const std::vector<size_t>& three_to_two_slot,
    const std::vector<const direct4::CompactRdm4Can*>& d4_items,
    size_t tile, const double factor,
    double* const ci_out, double* const d4_slab_out, Gemm gemm,
    const bool allow_first_T = false) {
  const size_t c_two = two_items.size();
  const size_t k_3 = three_to_two_slot.size();
  const size_t k_d4 = d4_items.size();
  if (c_two == 0 && k_d4 == 0) return;

  const size_t rows = table.ncsf(), n = table.norb(), p = n * n, pairs = p * (p + 1) / 2;
  const size_t limit = static_cast<size_t>(std::numeric_limits<int>::max());
  if (!tile || !rows || !p || !c || rows > limit || pairs > limit || fock.ndim() != n ||
      (c_two > 0 && (!ci_out || c_two * (p + 1) > limit)) ||
      (k_d4 > 0 && !d4_slab_out))
    throw std::invalid_argument("incompatible batched row CSF CI panels or LP64 BLAS extent");

  for (size_t s = 0; s < c_two; ++s) {
    if (!two_items[s] || !two_items[s]->has_two || two_items[s]->n != n || two_items[s]->p != p)
      throw std::invalid_argument("invalid CompactCanonicalState in contract_canonical_rows_batch");
  }
  for (size_t lt = 0; lt < k_3; ++lt) {
    const size_t slot = three_to_two_slot[lt];
    if (slot >= c_two || !two_items[slot]->has_three)
      throw std::invalid_argument("invalid three_to_two_slot in contract_canonical_rows_batch");
  }
  for (size_t kd = 0; kd < k_d4; ++kd) {
    if (!d4_items[kd] || !d4_items[kd]->nonzero || d4_items[kd]->n != n || d4_items[kd]->p != p)
      throw std::invalid_argument("invalid CompactRdm4Can in contract_canonical_rows_batch");
  }

  const auto& ops = table.excitations();
  const bool sym = detail::is_adjoint_symmetric(table);
  const size_t eff_tile = detail::choose_l3_slab(tile, rows, pairs, sym);
  const int wt = ::bagel::thread_budget::worker_threads();
  const ::bagel::csf_rows::Actions<::bagel::csf_rdm4::CSR> a{ops, rows, n, c, fock.data(), wt};

  std::vector<size_t> c_off(p + 1, 0);
  for (size_t z = 0; z < p; ++z)
    c_off[z + 1] = c_off[z] + (z + 1) * (z + 2) / 2;
  std::vector<size_t> rev(p);
  for (size_t q = 0; q < p; ++q)
    rev[q] = (q % n) * n + (q / n);

  const size_t bw_two = choose_canonical_bw_batched(p, c_two + k_d4);
  const size_t nblocks_two = (p + bw_two - 1) / bw_two;
  const size_t bw_three = (k_3 > 0) ? choose_canonical_bw_batched(p, k_3) : 1;
  const size_t nblocks_three = (k_3 > 0) ? (p + bw_three - 1) / bw_three : 0;
  if ((bw_two + 1) * (c_two + k_d4) > limit || (k_3 > 0 && (bw_three + 1) * k_3 > limit))
    throw std::invalid_argument("batched row canonical block width exceeds LP64 BLAS extent");

  // 1. Pack fused two_blocks[g]: [CI two_blocks | two_col0 (last) | D4 blocks].
  std::vector<std::vector<double>> two_blocks(nblocks_two);
  {
    ::bagel::thread_budget::ParallelExceptionSlot exc_p;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) num_threads(wt) proc_bind(close) if (wt > 1 && !omp_in_parallel() && nblocks_two > 1)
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

  auto pack_three_blocks = [&]() {
    std::vector<std::vector<double>> three_blocks(nblocks_three);
    if (k_3 == 0) return three_blocks;
    ::bagel::thread_budget::ParallelExceptionSlot exc_p3;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) num_threads(wt) proc_bind(close) if (wt > 1 && !omp_in_parallel() && nblocks_three > 1)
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
    return three_blocks;
  };

  std::vector<double> w_one(c_two > 0 ? p * c_two : 0, 0.0);
  std::vector<double> w_zero(c_two, 0.0);
  for (size_t s = 0; s < c_two; ++s) {
    w_zero[s] = two_items[s]->zero;
    std::copy_n(two_items[s]->one.data(), p, w_one.data() + s * p);
  }

  detail::PushScratch push_scratch;
  auto scatter_or_gather = [&](const size_t begin, const size_t count, const size_t ns,
                               const size_t* dst_slots, const double* prod_buf) {
    if (sym)
      detail::scatter_slab_transpose_push(ops, rows, n, p, begin, count, ns, dst_slots,
                                          factor, prod_buf, ci_out, push_scratch);
    else
      detail::gather_slab_segmented(ops, rows, p, begin, count, ns, dst_slots,
                                    factor, prod_buf, ci_out);
  };

  std::vector<double> e(eff_tile * pairs);
  std::vector<double> prod0(c_two > 0 ? eff_tile * c_two : 0);
  std::vector<double> prod(c_two > 0 ? eff_tile * p * c_two : 0);
  const size_t max_two_scratch_cols = bw_two * (c_two + k_d4) + c_two;
  std::vector<double> scratch_blk(eff_tile * max_two_scratch_cols);
  std::vector<double> d4_projected(k_d4 > 0 ? k_d4 * p * eff_tile : 0);
  std::vector<double> d4_dots(k_d4 > 0 ? k_d4 * p * p : 0);

  auto run_two_blocks_gemm = [&](const size_t count) {
    const int m = static_cast<int>(count);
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
        gemm(m, static_cast<int>(ci_cols), static_cast<int>(nrows),
             e.data(), two_blocks[g].data(), 0.0,
             prod.data() + (c0 * c_two) * count, m);
      } else {
        gemm(m, static_cast<int>(total_cols), static_cast<int>(nrows),
             e.data(), two_blocks[g].data(), 0.0,
             scratch_blk.data(), m);
        if (c_two > 0) {
          std::copy_n(scratch_blk.data(), ci_cols * count, prod.data() + (c0 * c_two) * count);
          if (is_last)
            std::copy_n(scratch_blk.data() + ci_cols * count, c_two * count, prod0.data());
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
      direct4::add_rdm4_vjp_slab_hi_outer_batch(
          e.data(), d4_projected.data(), m, static_cast<int>(p),
          k_d4, d4_dots.data(), d4_slab_out);
    }
  };

  if (allow_first_T) {
    // Tier-1: single reused first_T[rows * p] (overwritten in-place by sec_T before Pass 2).
    std::vector<double> first_T(rows * p);
    a.build_first_T(first_T.data());

    for (size_t begin = 0; begin < rows; begin += eff_tile) {
      const size_t count = std::min(eff_tile, rows - begin);
      const int m = static_cast<int>(count);
      a.doubles_from_transposed(first_T.data(), begin, count, e.data());
      run_two_blocks_gemm(count);
      if (c_two > 0) {
        a.tasks(p, p * count, [&](size_t j) {
          double* const dst = e.data() + j * count;
          for (size_t i = 0; i < count; ++i) dst[i] = first_T[(begin + i) * p + j];
        });
        gemm(m, static_cast<int>(c_two), static_cast<int>(p),
             e.data(), w_one.data(), 1.0, prod0.data(), m);
        for (size_t s = 0; s < c_two; ++s) {
          double* const dst = ci_out + s * rows + begin;
          const double* const p0s = prod0.data() + s * count;
          const double w0 = w_zero[s];
          for (size_t i = 0; i < count; ++i) dst[i] += factor * (p0s[i] + w0 * c[begin + i]);
        }
        scatter_or_gather(begin, count, c_two, nullptr, prod.data());
      }
    }

    std::vector<std::vector<double>>().swap(two_blocks);
    std::vector<double>().swap(d4_projected);
    std::vector<double>().swap(d4_dots);

    if (k_3 > 0) {
      auto three_blocks = pack_three_blocks();
      a.build_sec_T_inplace(first_T.data());
      prod0.resize(eff_tile * k_3);
      prod.resize(eff_tile * p * k_3);
      scratch_blk.resize(eff_tile * (bw_three + 1) * k_3);

      bool three_is_identity = (k_3 == c_two);
      for (size_t lt = 0; lt < k_3 && three_is_identity; ++lt)
        if (three_to_two_slot[lt] != lt) three_is_identity = false;
      const size_t* const slot_ptr = three_is_identity ? nullptr : three_to_two_slot.data();

      for (size_t begin = 0; begin < rows; begin += eff_tile) {
        const size_t count = std::min(eff_tile, rows - begin);
        const int m = static_cast<int>(count);
        a.doubles_from_transposed(first_T.data(), begin, count, e.data());
        for (size_t g = 0; g < nblocks_three; ++g) {
          const size_t c0 = g * bw_three;
          const size_t c1 = std::min<size_t>(p, c0 + bw_three);
          const size_t dc = c1 - c0;
          const size_t nrows = c1 * (c1 + 1) / 2;
          const bool is_last = (g + 1 == nblocks_three);
          const size_t t_cols = dc * k_3;
          const size_t total_cols = t_cols + (is_last ? k_3 : 0);
          if (!is_last) {
            gemm(m, static_cast<int>(t_cols), static_cast<int>(nrows),
                 e.data(), three_blocks[g].data(), 0.0,
                 prod.data() + (c0 * k_3) * count, m);
          } else {
            gemm(m, static_cast<int>(total_cols), static_cast<int>(nrows),
                 e.data(), three_blocks[g].data(), 0.0,
                 scratch_blk.data(), m);
            std::copy_n(scratch_blk.data(), t_cols * count, prod.data() + (c0 * k_3) * count);
            std::copy_n(scratch_blk.data() + t_cols * count, k_3 * count, prod0.data());
          }
        }
        for (size_t lt = 0; lt < k_3; ++lt) {
          const size_t dst_s = three_to_two_slot[lt];
          double* const dst = ci_out + dst_s * rows + begin;
          const double* const p0s = prod0.data() + lt * count;
          for (size_t i = 0; i < count; ++i) dst[i] += factor * p0s[i];
        }
        scatter_or_gather(begin, count, k_3, slot_ptr, prod.data());
      }
    }
    return;
  }

  // Tier-2: strict bounded row-panel path (no full rows*p allocation).
  auto three_blocks = pack_three_blocks();
  std::vector<double> weighted(k_3 > 0 ? rows : 0);
  if (k_3 > 0) a.weight(weighted.data());
  if (k_3 > 0 && scratch_blk.size() < eff_tile * (bw_three + 1) * k_3)
    scratch_blk.resize(eff_tile * (bw_three + 1) * k_3);

  for (size_t begin = 0; begin < rows; begin += eff_tile) {
    const size_t count = std::min(eff_tile, rows - begin);
    const int m = static_cast<int>(count);
    a.doubles(begin, count, e.data(), nullptr);
    run_two_blocks_gemm(count);

    if (k_3 > 0) {
      a.doubles(begin, count, e.data(), weighted.data());
      for (size_t g = 0; g < nblocks_three; ++g) {
        const size_t c0 = g * bw_three;
        const size_t c1 = std::min<size_t>(p, c0 + bw_three);
        const size_t dc = c1 - c0;
        const size_t nrows = c1 * (c1 + 1) / 2;
        const bool is_last = (g + 1 == nblocks_three);
        const size_t t_cols = dc * k_3;
        const size_t total_cols = t_cols + (is_last ? k_3 : 0);
        gemm(m, static_cast<int>(total_cols), static_cast<int>(nrows),
             e.data(), three_blocks[g].data(), 0.0,
             scratch_blk.data(), m);
        for (size_t lc = 0; lc < dc; ++lc) {
          const size_t c_idx = c0 + lc;
          for (size_t lt = 0; lt < k_3; ++lt) {
            const size_t dst_slot = three_to_two_slot[lt];
            const double* const src = scratch_blk.data() + (lc * k_3 + lt) * count;
            double* const dst = prod.data() + (c_idx * c_two + dst_slot) * count;
            for (size_t i = 0; i < count; ++i) dst[i] += src[i];
          }
        }
        if (is_last) {
          for (size_t lt = 0; lt < k_3; ++lt) {
            const size_t dst_slot = three_to_two_slot[lt];
            const double* const src = scratch_blk.data() + (t_cols + lt) * count;
            double* const dst = prod0.data() + dst_slot * count;
            for (size_t i = 0; i < count; ++i) dst[i] += src[i];
          }
        }
      }
    }

    if (c_two > 0) {
      a.tasks(p, p * count, [&](size_t j) {
        double* const dst = e.data() + j * count;
        for (size_t i = 0; i < count; ++i) dst[i] = a.d(j, begin + i);
      });
      gemm(m, static_cast<int>(c_two), static_cast<int>(p),
           e.data(), w_one.data(), 1.0, prod0.data(), m);
      for (size_t s = 0; s < c_two; ++s) {
        double* const dst = ci_out + s * rows + begin;
        const double* const p0s = prod0.data() + s * count;
        const double w0 = w_zero[s];
        for (size_t i = 0; i < count; ++i) dst[i] += factor * (p0s[i] + w0 * c[begin + i]);
      }
      scatter_or_gather(begin, count, c_two, nullptr, prod.data());
    }
  }
}

} // namespace csf_ci
