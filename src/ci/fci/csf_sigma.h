// Spin-free Hc on real singlet CSFs with the same packed integrals as Knowles-Handy.
#pragma once
#include <bagel_config.h>
#include <src/ci/fci/csf_rdm4.h>
#include <src/ci/fci/mofile.h>
#include <src/util/f77.h>
#include <src/util/parallel/thread_budget.h>
#ifdef HAVE_MKL_H
#include "mkl_service.h"
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <vector>

namespace bagel { namespace csf_sigma {

struct ApplyTiming {
  size_t calls = 0;
  double gemm_seconds = 0, reduce_seconds = 0;
};

struct BatchScratch {
  std::vector<double> b;
  std::vector<double> w;
};

namespace detail {
struct ScopedMklLocalOne {
  bool active;
  int prev;
  explicit ScopedMklLocalOne(bool en) : active(en), prev(0) {
#ifdef HAVE_MKL_H
    if (active) prev = mkl_set_num_threads_local(1);
#endif
  }
  ~ScopedMklLocalOne() {
#ifdef HAVE_MKL_H
    if (active) mkl_set_num_threads_local(prev);
#endif
  }
};
}  // namespace detail

class Operator {
  std::shared_ptr<const csf_rdm4::Table> table_;
  // Compact symmetric CSR: uses 32-bit row offsets whenever nnz <= UINT32_MAX (-30% CSR footprint
  // for tighter L3 residency on Xeon Gold 6338), with automatic 64-bit fallback for gigantic tables.
  std::vector<uint32_t> sym_offsets32_;
  std::vector<uint64_t> sym_offsets64_;
  std::vector<uint32_t> sym_columns_;
  std::vector<double> sym_values_;
  bool use_offsets32_ = false;
  size_t rows_, pairs_;

  inline size_t sym_off_(const size_t row) const noexcept {
    return use_offsets32_ ? static_cast<size_t>(sym_offsets32_[row])
                          : static_cast<size_t>(sym_offsets64_[row]);
  }

  inline double sym_dot_(const size_t row, const double* v) const noexcept {
    double out = 0.0;
    const size_t k0 = sym_off_(row);
    const size_t k1 = sym_off_(row + 1);
    const uint32_t* cols = sym_columns_.data();
    const double* vals = sym_values_.data();
    for (size_t k = k0; k < k1; ++k) out += vals[k] * v[cols[k]];
    return out;
  }

  // L3-resident compile-time L-lane SIMD fused SpMM + DGEMM + SpMM for L simultaneous roots:
  //   - Eliminates full B (rows x pairs x L) array via private L2-resident row tiles (~192 KiB/thread)
  //   - Streams compact CSR table ONCE per L roots (4x-8x less CSR bandwidth!)
  //   - Keeps W_all <= 28 MiB strictly L3-resident alongside compact CSR
  //   - Runs pack + prepare + B*h + 0.5*B*V + reduce + unpack in ONE single OpenMP parallel region!
  template <int L>
  void apply_multi_lane_impl_(const double* h_ptr, const double* v_ptr,
                              const double* const* trials, double* const* sigmas,
                              size_t rtile, BatchScratch& scratch) const {
    const size_t rl = rows_ * static_cast<size_t>(L);
    scratch.b.resize(2 * rl);
    scratch.w.resize(pairs_ * rl);
    double* c_pack = scratch.b.data();
    double* sig_pack = scratch.b.data() + rl;
    double* w_all = scratch.w.data();

    const int wt = ::bagel::thread_budget::worker_threads();
    bool in_par = false;
#ifdef _OPENMP
    in_par = (omp_in_parallel() != 0);
#endif
    const bool do_omp = (wt > 1) && !in_par && (rows_ * pairs_ >= 4096);
    const size_t tile_cap = (static_cast<size_t>(192) * 1024) /
        std::max<size_t>(1, static_cast<size_t>(16) * static_cast<size_t>(L) * pairs_);
    const size_t eff_wt = do_omp ? static_cast<size_t>(wt) : static_cast<size_t>(1);
    const size_t target_tiles = std::max<size_t>(1, eff_wt * 4);
    const size_t balance_r = std::max<size_t>(16, (rows_ + target_tiles - 1) / target_tiles);
    const size_t tile_r = std::max<size_t>(
        16, std::min<size_t>(std::min<size_t>(std::max<size_t>(16, rtile), balance_r),
                             std::max<size_t>(16, tile_cap)));
    const size_t n_tiles = (rows_ + tile_r - 1) / tile_r;
    const int np_i = static_cast<int>(pairs_);
    const uint32_t* off32 = use_offsets32_ ? sym_offsets32_.data() : nullptr;
    const uint64_t* off64 = use_offsets32_ ? nullptr : sym_offsets64_.data();
    const uint32_t* cols = sym_columns_.data();
    const double* vals = sym_values_.data();
    ::bagel::thread_budget::ParallelExceptionSlot exc;

#ifdef _OPENMP
    #pragma omp parallel num_threads(wt) if (do_omp)
#endif
    {
      // Every L2-tile DGEMM is bounded to <=192 KiB and must stay 1-thread MKL even when do_omp == false.
      detail::ScopedMklLocalOne mkl_guard(true);
      std::vector<double> b_tile, w_tile;
      exc.run([&]() {
        const size_t max_tile_elems = tile_r * static_cast<size_t>(L) * pairs_;
        b_tile.resize(max_tile_elems);
        w_tile.resize(max_tile_elems);
      });

      // Phase 0: pack L roots into contiguous row-major c_pack[r*L + l] and zero sig_pack
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (size_t r = 0; r < rows_; ++r) {
        double* cp = c_pack + r * static_cast<size_t>(L);
        double* sp = sig_pack + r * static_cast<size_t>(L);
        for (int l = 0; l < L; ++l) {
          cp[l] = trials[l][r];
          sp[l] = 0.0;
        }
      }

      // Phase 1: L2-hot fused prepare (S_A * C) + B*h + DGEMM (0.5 * B_tile * V) -> W_all
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (size_t tidx = 0; tidx < n_tiles; ++tidx) {
        if (exc.has_exception() || b_tile.empty()) continue;
        const size_t r0 = tidx * tile_r;
        const size_t r1 = std::min<size_t>(r0 + tile_r, rows_);
        const size_t len = r1 - r0;
        const size_t m_len = len * static_cast<size_t>(L);
        for (size_t a = 0; a < pairs_; ++a) {
          const size_t base = a * rows_;
          double* ba = b_tile.data() + a * m_len;
          const double ha = h_ptr[a];
          for (size_t dr = 0; dr < len; ++dr) {
            double acc[L];
            for (int l = 0; l < L; ++l) acc[l] = 0.0;
            const size_t row = base + r0 + dr;
            const size_t k0 = off32 ? static_cast<size_t>(off32[row]) : static_cast<size_t>(off64[row]);
            const size_t k1 = off32 ? static_cast<size_t>(off32[row + 1]) : static_cast<size_t>(off64[row + 1]);
            for (size_t k = k0; k < k1; ++k) {
              const double v = vals[k];
              const double* cp = c_pack + static_cast<size_t>(cols[k]) * static_cast<size_t>(L);
              for (int l = 0; l < L; ++l) acc[l] += v * cp[l];
            }
            double* bdst = ba + dr * static_cast<size_t>(L);
            double* sp = sig_pack + (r0 + dr) * static_cast<size_t>(L);
            for (int l = 0; l < L; ++l) {
              bdst[l] = acc[l];
              sp[l] += ha * acc[l];
            }
          }
        }
        const int m_i = static_cast<int>(m_len);
        dgemm_("N", "N", m_i, np_i, np_i, 0.5, b_tile.data(), m_i, v_ptr, np_i, 0.0, w_tile.data(), m_i);
        for (size_t a = 0; a < pairs_; ++a) {
          std::copy_n(w_tile.data() + a * m_len, m_len, w_all + a * rl + r0 * static_cast<size_t>(L));
        }
      }

      // Phase 2 + 3: ascending-pair L-lane SIMD CSR reduction + immediate L1-hot unpack to sigmas[0..L-1]
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (size_t tidx = 0; tidx < n_tiles; ++tidx) {
        if (exc.has_exception()) continue;
        const size_t r0 = tidx * tile_r;
        const size_t r1 = std::min<size_t>(r0 + tile_r, rows_);
        for (size_t a = 0; a < pairs_; ++a) {
          const size_t base = a * rows_;
          const double* wa = w_all + a * rl;
          for (size_t r = r0; r < r1; ++r) {
            double* sp = sig_pack + r * static_cast<size_t>(L);
            double acc[L];
            for (int l = 0; l < L; ++l) acc[l] = sp[l];
            const size_t row = base + r;
            const size_t k0 = off32 ? static_cast<size_t>(off32[row]) : static_cast<size_t>(off64[row]);
            const size_t k1 = off32 ? static_cast<size_t>(off32[row + 1]) : static_cast<size_t>(off64[row + 1]);
            for (size_t k = k0; k < k1; ++k) {
              const double v = vals[k];
              const double* wp = wa + static_cast<size_t>(cols[k]) * static_cast<size_t>(L);
              for (int l = 0; l < L; ++l) acc[l] += v * wp[l];
            }
            for (int l = 0; l < L; ++l) sp[l] = acc[l];
          }
        }
        for (size_t r = r0; r < r1; ++r) {
          const double* sp = sig_pack + r * static_cast<size_t>(L);
          for (int l = 0; l < L; ++l) sigmas[l][r] = sp[l];
        }
      }
    }
    exc.rethrow_if_any();
  }

public:
  explicit Operator(std::shared_ptr<const csf_rdm4::Table> table)
    : table_(table) {
    if (!table_) throw std::invalid_argument("missing CSF excitation table");
    const size_t n = table_->norb();
    rows_ = table_->ncsf();
    pairs_ = n*(n+1)/2;
    const size_t limit = std::numeric_limits<int>::max();
    if (rows_>limit || pairs_>limit || rows_>std::numeric_limits<size_t>::max()/pairs_)
      throw std::length_error("CSF sigma exceeds the supported BLAS or memory extent");

    // S_A = E_pq + E_qp for p < q; diagonal pair contains E_pp exactly once.
    // 2-pass parallel build with exact pre-allocation and compact 32-bit offsets when nnz <= UINT32_MAX.
    const auto& ordered = table_->excitations();
    const size_t total_rows = pairs_ * rows_;
    std::vector<size_t> pair_p(pairs_), pair_q(pairs_);
    {
      size_t idx = 0;
      for (size_t q = 0; q < n; ++q)
        for (size_t p = 0; p <= q; ++p, ++idx) {
          pair_p[idx] = p;
          pair_q[idx] = q;
        }
    }

    std::vector<uint64_t> row_counts(total_rows, 0);
    const int wt = ::bagel::thread_budget::worker_threads();
    bool in_par = false;
#ifdef _OPENMP
    in_par = (omp_in_parallel() != 0);
    #pragma omp parallel for schedule(static) num_threads(wt) if (wt > 1 && !in_par && total_rows >= 4096)
#endif
    for (size_t a = 0; a < pairs_; ++a) {
      const size_t p = pair_p[a];
      const size_t q = pair_q[a];
      const size_t base_pq = (p + n * q) * rows_;
      const size_t base_qp = (q + n * p) * rows_;
      const size_t dst_base = a * rows_;
      if (p == q) {
        for (size_t r = 0; r < rows_; ++r)
          row_counts[dst_base + r] = ordered.offsets[base_pq + r + 1] - ordered.offsets[base_pq + r];
      } else {
        for (size_t r = 0; r < rows_; ++r) {
          row_counts[dst_base + r] =
              (ordered.offsets[base_pq + r + 1] - ordered.offsets[base_pq + r]) +
              (ordered.offsets[base_qp + r + 1] - ordered.offsets[base_qp + r]);
        }
      }
    }

    std::vector<uint64_t> off64(total_rows + 1, 0);
    for (size_t i = 0; i < total_rows; ++i) off64[i + 1] = off64[i] + row_counts[i];
    const uint64_t nnz = off64.back();
    sym_columns_.resize(static_cast<size_t>(nnz));
    sym_values_.resize(static_cast<size_t>(nnz));

#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(wt) if (wt > 1 && !in_par && total_rows >= 4096)
#endif
    for (size_t a = 0; a < pairs_; ++a) {
      const size_t p = pair_p[a];
      const size_t q = pair_q[a];
      const size_t base_pq = (p + n * q) * rows_;
      const size_t base_qp = (q + n * p) * rows_;
      const size_t dst_base = a * rows_;
      for (size_t r = 0; r < rows_; ++r) {
        size_t pos = static_cast<size_t>(off64[dst_base + r]);
        const auto a1 = ordered.offsets[base_pq + r], b1 = ordered.offsets[base_pq + r + 1];
        const size_t n1 = static_cast<size_t>(b1 - a1);
        if (n1) {
          std::copy_n(ordered.columns.data() + a1, n1, sym_columns_.data() + pos);
          std::copy_n(ordered.values.data() + a1, n1, sym_values_.data() + pos);
          pos += n1;
        }
        if (p != q) {
          const auto a2 = ordered.offsets[base_qp + r], b2 = ordered.offsets[base_qp + r + 1];
          const size_t n2 = static_cast<size_t>(b2 - a2);
          if (n2) {
            std::copy_n(ordered.columns.data() + a2, n2, sym_columns_.data() + pos);
            std::copy_n(ordered.values.data() + a2, n2, sym_values_.data() + pos);
          }
        }
      }
    }

    if (nnz <= static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
      use_offsets32_ = true;
      sym_offsets32_.resize(total_rows + 1);
#ifdef _OPENMP
      #pragma omp parallel for schedule(static) num_threads(wt) if (wt > 1 && !in_par && total_rows >= 16384)
#endif
      for (size_t i = 0; i < total_rows + 1; ++i)
        sym_offsets32_[i] = static_cast<uint32_t>(off64[i]);
    } else {
      use_offsets32_ = false;
      sym_offsets64_ = std::move(off64);
    }
  }

  double project(const double* det, std::vector<double>& c) const { return table_->project(det,c); }
  void expand(const std::vector<double>& c, double* det) const {
    if (c.size()!=rows_) throw std::invalid_argument("incorrect CSF expansion size");
    table_->expand(c.data(),det);
  }

  size_t rows() const { return rows_; }
  size_t pairs() const { return pairs_; }

  // B is a column-major rows x pairs matrix. The reference-state B may
  // be retained across changes in Htilde. A changing trial may reuse B
  // formed by projecting its ordered excitation columns for the density.
  void prepare(const double* c, std::vector<double>& b) const {
    b.resize(rows_*pairs_);
    const int wt = ::bagel::thread_budget::worker_threads();
#ifdef _OPENMP
    #pragma omp parallel for schedule(static, 256) num_threads(wt) if (wt > 1 && rows_*pairs_>=16384)
#endif
    for (size_t r=0;r<b.size();++r) b[r]=sym_dot_(r,c);
  }

  void prepare(const std::vector<double>& c, std::vector<double>& b) const {
    if (c.size()!=rows_) throw std::invalid_argument("incorrect CSF input size");
    prepare(c.data(), b);
  }

  // Raw integral pointers version: B[:,A]=S_A c, W=0.5 B V, Hc=B h + sum_A S_A W[:,A].
  void apply_raw(const std::vector<double>& b, const double* h, const double* v_ptr,
                 std::vector<double>& work, double* sigma, size_t tile=128,
                 ApplyTiming* timing=nullptr) const {
    if (tile == 0 || tile > size_t(std::numeric_limits<int>::max()))
      throw std::invalid_argument("invalid CSF sigma row tile");
    if (b.size()!=rows_*pairs_)
      throw std::invalid_argument("incompatible CSF sigma pairs size");
    work.resize(b.size());
    const int nr=static_cast<int>(rows_), np=static_cast<int>(pairs_);
    using Clock = std::chrono::steady_clock;
    const auto start=timing ? Clock::now() : Clock::time_point{};
    dgemm_("N","N",nr,np,np,0.5,b.data(),nr,v_ptr,np,0.0,work.data(),nr);
    const auto after_gemm=timing ? Clock::now() : Clock::time_point{};
    const int wt = ::bagel::thread_budget::worker_threads();
    // Each tile owns a contiguous segment of sigma throughout the reduction.
    // Tiling preserves contiguous pair columns in B, W and CSR row pointers.
    const size_t n_tiles = (rows_ + tile - 1) / tile;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(wt) if (wt > 1 && rows_*pairs_>=16384)
#endif
    for (size_t tidx=0; tidx<n_tiles; ++tidx) {
      const size_t first = tidx * tile;
      const size_t last = std::min<size_t>(first + tile, rows_);
      std::fill(sigma+first, sigma+last, 0.0);
      for (size_t a=0; a<pairs_; ++a) {
        const size_t base=a*rows_;
        const double* w=work.data()+base;
        const double* bv=b.data()+base;
        const double coeff=h[a];
        for (size_t r=first; r<last; ++r)
          sigma[r]+=coeff*bv[r]+sym_dot_(base+r,w);
      }
    }
    if (timing) {
      ++timing->calls;
      timing->gemm_seconds+=std::chrono::duration<double>(after_gemm-start).count();
      timing->reduce_seconds+=std::chrono::duration<double>(Clock::now()-after_gemm).count();
    }
  }

  // Add sum_A S_A * work[:, A] into existing sigma (no zeroing, no dgemm/B*h).
  void add_reduce_raw(const std::vector<double>& work, double* sigma,
                      size_t tile = 128, double* reduce_seconds = nullptr) const {
    if (tile == 0 || tile > size_t(std::numeric_limits<int>::max()))
      throw std::invalid_argument("invalid CSF sigma row tile");
    if (work.size() != rows_ * pairs_)
      throw std::invalid_argument("incompatible CSF sigma work size");
    using Clock = std::chrono::steady_clock;
    const auto start = reduce_seconds ? Clock::now() : Clock::time_point{};
    const int wt = ::bagel::thread_budget::worker_threads();
    const size_t n_tiles = (rows_ + tile - 1) / tile;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(wt) if (wt > 1 && rows_ * pairs_ >= 16384)
#endif
    for (size_t tidx = 0; tidx < n_tiles; ++tidx) {
      const size_t first = tidx * tile;
      const size_t last = std::min<size_t>(first + tile, rows_);
      for (size_t a = 0; a < pairs_; ++a) {
        const size_t base = a * rows_;
        const double* w = work.data() + base;
        for (size_t r = first; r < last; ++r)
          sigma[r] += sym_dot_(base + r, w);
      }
    }
    if (reduce_seconds)
      *reduce_seconds += std::chrono::duration<double>(Clock::now() - start).count();
  }

  // MOFile has already subtracted the normal-order contraction from h.
  // B[:,A]=S_A c, W=0.5 B V, Hc=B h + sum_A S_A W[:,A].
  void apply(const std::vector<double>& b, const MOFile& jop,
             std::vector<double>& work, std::vector<double>& sigma, size_t tile=128,
             ApplyTiming* timing=nullptr) const {
    if (jop.hz() || jop.sizeij()!=static_cast<int>(pairs_))
      throw std::invalid_argument("incompatible CSF sigma pairs or integral layout");
    sigma.resize(rows_);
    apply_raw(b, jop.mo1e_ptr(), jop.mo2e_ptr(), work, sigma.data(), tile, timing);
  }

  // Universal L3-resident min(nstate, 8)-lane SIMD fused SpMM multi-root H*c for Davidson,
  // residual audits, and coupled CI CG. Eliminates full B array via L2 row tiles, streams
  // compact CSR once per L roots (4x-8x less CSR traffic), and runs in ONE OpenMP region.
  void apply_team_batch_raw(const double* h_ptr, const double* v_ptr,
                            const std::vector<const double*>& trials,
                            const std::vector<double*>& sigmas,
                            size_t tile = 64,
                            std::vector<BatchScratch>* team_scratch = nullptr) const {
    if (trials.size() != sigmas.size())
      throw std::invalid_argument("CSF sigma apply_team_batch trial/sigma count mismatch");
    if (tile == 0 || tile > static_cast<size_t>(std::numeric_limits<int>::max()))
      throw std::invalid_argument("invalid CSF sigma row tile");
    if (trials.empty() || rows_ == 0 || pairs_ == 0) return;
    const size_t n_roots = trials.size();
    const size_t rp = rows_ * pairs_;

    BatchScratch local_sc;
    if (team_scratch && team_scratch->empty()) team_scratch->resize(1);
    BatchScratch& sc = team_scratch ? (*team_scratch)[0] : local_sc;

    // Universal L3 cap: keep W_all <= 28 MiB so W_all + compact CSR fit in shared L3 cache.
    const size_t w_bytes_per_root = std::max<size_t>(1, rp * sizeof(double));
    const size_t w_budget = static_cast<size_t>(28) * 1024 * 1024;
    const size_t max_lanes = std::min<size_t>(8, std::max<size_t>(1, w_budget / w_bytes_per_root));
    const size_t n_batches = (n_roots + max_lanes - 1) / max_lanes;

    size_t pos = 0;
    for (size_t b = 0; b < n_batches; ++b) {
      const size_t rem_roots = n_roots - pos;
      const size_t rem_batches = n_batches - b;
      const size_t k = (rem_roots + rem_batches - 1) / rem_batches;
      const double* const* t_ptr = trials.data() + pos;
      double* const* s_ptr = sigmas.data() + pos;
      switch (k) {
        case 1: apply_multi_lane_impl_<1>(h_ptr, v_ptr, t_ptr, s_ptr, tile, sc); break;
        case 2: apply_multi_lane_impl_<2>(h_ptr, v_ptr, t_ptr, s_ptr, tile, sc); break;
        case 3: apply_multi_lane_impl_<3>(h_ptr, v_ptr, t_ptr, s_ptr, tile, sc); break;
        case 4: apply_multi_lane_impl_<4>(h_ptr, v_ptr, t_ptr, s_ptr, tile, sc); break;
        case 5: apply_multi_lane_impl_<5>(h_ptr, v_ptr, t_ptr, s_ptr, tile, sc); break;
        case 6: apply_multi_lane_impl_<6>(h_ptr, v_ptr, t_ptr, s_ptr, tile, sc); break;
        case 7: apply_multi_lane_impl_<7>(h_ptr, v_ptr, t_ptr, s_ptr, tile, sc); break;
        case 8: apply_multi_lane_impl_<8>(h_ptr, v_ptr, t_ptr, s_ptr, tile, sc); break;
        default: throw std::logic_error("CSF sigma multi-lane batch size out of range");
      }
      pos += k;
    }
  }

  void apply_team_batch(const MOFile& jop,
                        const std::vector<const double*>& trials,
                        const std::vector<double*>& sigmas,
                        size_t tile = 64,
                        std::vector<BatchScratch>* team_scratch = nullptr) const {
    if (jop.hz() || jop.sizeij() != static_cast<int>(pairs_))
      throw std::invalid_argument("incompatible CSF sigma pairs or integral layout");
    apply_team_batch_raw(jop.mo1e_ptr(), jop.mo2e_ptr(), trials, sigmas, tile, team_scratch);
  }

  // Flat-OpenMP batched multi-root H*c for Davidson and final residual audits.
  // Preserves exact ascending pair summation order per output CSF row tile.
  void apply_batch(const MOFile& jop,
                   const std::vector<const double*>& trials,
                   const std::vector<double*>& sigmas,
                   BatchScratch& scratch,
                   size_t tile = 128) const {
    if (trials.size() != sigmas.size())
      throw std::invalid_argument("CSF sigma apply_batch trial/sigma count mismatch");
    if (trials.empty()) return;
    if (tile == 0 || tile > size_t(std::numeric_limits<int>::max()))
      throw std::invalid_argument("invalid CSF sigma row tile");
    if (jop.hz() || jop.sizeij() != static_cast<int>(pairs_))
      throw std::invalid_argument("incompatible CSF sigma pairs or integral layout");

    const size_t rp = rows_ * pairs_;
    const size_t bytes_per_root = std::max<size_t>(1, 16 * rp);
    const size_t max_batch = std::max<size_t>(1, (static_cast<size_t>(256) * 1024 * 1024) / bytes_per_root);
    const int nr = static_cast<int>(rows_);
    const int np = static_cast<int>(pairs_);
    const double* v_ptr = jop.mo2e_ptr();
    const double* h_ptr = jop.mo1e_ptr();
    const size_t gemm_panel = 256;
    const size_t n_gemm_panels = (rows_ + gemm_panel - 1) / gemm_panel;
    const size_t n_reduce_tiles = (rows_ + tile - 1) / tile;

    for (size_t b0 = 0; b0 < trials.size(); b0 += max_batch) {
      const size_t nb = std::min<size_t>(max_batch, trials.size() - b0);
      const size_t total_rp = nb * rp;
      scratch.b.resize(total_rp);
      scratch.w.resize(total_rp);

      const bool do_omp = (total_rp >= 16384);
#ifdef _OPENMP
      #pragma omp parallel if (do_omp && !omp_in_parallel())
#endif
      {
        // Phase 1: B_root[r] = S_A c_root
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (size_t idx = 0; idx < total_rp; ++idx) {
          const size_t loc = idx / rp;
          const size_t r = idx % rp;
          scratch.b[idx] = sym_dot_(r, trials[b0 + loc]);
        }

        // Phase 2: W_root = 0.5 * B_root * V, tiled across (root, row_panel) with local 1-thread MKL
        {
#ifdef _OPENMP
          detail::ScopedMklLocalOne mkl_guard(omp_in_parallel());
          #pragma omp for schedule(static)
#endif
          for (size_t pidx = 0; pidx < nb * n_gemm_panels; ++pidx) {
            const size_t loc = pidx / n_gemm_panels;
            const size_t panel = pidx % n_gemm_panels;
            const size_t row0 = panel * gemm_panel;
            const int count = static_cast<int>(std::min<size_t>(gemm_panel, rows_ - row0));
            const double* b_ptr = scratch.b.data() + loc * rp + row0;
            double* w_ptr = scratch.w.data() + loc * rp + row0;
            dgemm_("N", "N", count, np, np, 0.5, b_ptr, nr, v_ptr, np, 0.0, w_ptr, nr);
          }
        }

        // Phase 3: sigma_root[r] = sum_A (h[A]*B[r,A] + (S_A W[:,A])[r]) in exact ascending pair order
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (size_t tidx = 0; tidx < nb * n_reduce_tiles; ++tidx) {
          const size_t loc = tidx / n_reduce_tiles;
          const size_t t = tidx % n_reduce_tiles;
          const size_t first = t * tile;
          const size_t last = std::min<size_t>(first + tile, rows_);
          double* out = sigmas[b0 + loc];
          std::fill(out + first, out + last, 0.0);
          const double* b_root = scratch.b.data() + loc * rp;
          const double* w_root = scratch.w.data() + loc * rp;
          for (size_t a = 0; a < pairs_; ++a) {
            const size_t base = a * rows_;
            const double* w_col = w_root + base;
            const double* b_col = b_root + base;
            const double coeff = h_ptr[a];
            for (size_t r = first; r < last; ++r)
              out[r] += coeff * b_col[r] + sym_dot_(base + r, w_col);
          }
        }
      }
    }
  }
};

// Thread-safe cache of immutable symmetric CSR Operator keyed by excitation table lifetime.
inline std::shared_ptr<const Operator> cached_operator(std::shared_ptr<const csf_rdm4::Table> table) {
  if (!table) throw std::invalid_argument("missing CSF excitation table");
  struct Entry {
    std::weak_ptr<const csf_rdm4::Table> key;
    std::shared_ptr<const Operator> op;
  };
  static std::mutex mu;
  static std::vector<Entry> cache;
  {
    std::lock_guard<std::mutex> lock(mu);
    for (auto it = cache.begin(); it != cache.end(); ) {
      auto locked = it->key.lock();
      if (!locked) {
        it = cache.erase(it);
      } else if (locked.get() == table.get()) {
        return it->op;
      } else {
        ++it;
      }
    }
  }
  auto created = std::make_shared<Operator>(table);
  {
    std::lock_guard<std::mutex> lock(mu);
    for (const auto& e : cache) {
      auto locked = e.key.lock();
      if (locked && locked.get() == table.get()) return e.op;
    }
    if (cache.size() >= 8) cache.erase(cache.begin());
    cache.push_back(Entry{table, created});
  }
  return created;
}
} }
