// Zero-aibj RI-Streamed Foundation (Wave 3 Packed Per-vb Layout):
//   - AibjBcvStore: owns compact whitened 3-index MO factor B_cv(Q, c_all, v)
//     stored contiguously per virtual block vb as Q x (nc * n_vb) column-major
//     (Q fastest, c_all in [0, nc) middle, jv in [0, n_vb) slowest), matching
//     OrthogonalResidualContext's H01(nc, n1, nc, n3) layout identically so each
//     (vb1 <= vb3) pair evaluates in ONE single wide BLAS-3 DGEMM!
//   - AibjStreamEngine: OpenMP-parallel L3-tiled generator exposing both the
//     wide per-vpair API (eval_vpair_direct / eval_vpair_full) and backward-
//     compatible tile APIs (eval_tile / eval_tile_sym).
//   - AibjStreamV2Tensor: Tensor_<double> holding the 15 non-aibj sectors of v2_
//     in a standard local RMAWindow while carrying AibjBcvStore for Passes 1-3.
#ifndef BAGEL_SMITH_CASPT2_AIBJ_STREAM_H
#define BAGEL_SMITH_CASPT2_AIBJ_STREAM_H

#include <src/smith/indexrange.h>
#include <src/smith/tensor.h>
#include <src/util/f77.h>
#include <src/util/math/algo.h>
#include <src/util/parallel/thread_budget.h>
#include <src/util/parallel/xms_memory_budget.h>
#include <src/util/parallel/xms_memory_plan.h>

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <vector>

namespace bagel {
namespace SMITH {
namespace CASPT2 {

// Compact whitened 3-index MO factor B_cv(Q, c_all, v), packed contiguously per
// virtual block vb as column-major Q x (nc * virt_sz[vb]):
//   vblock_ptr(vb)[P + q * (ic + nc * jv)] = B_cv(P, c_mo(ic), v_mo(vb, jv))
// for P in [0, q), ic in [0, nc), jv in [0, virt_sz[vb]).
class AibjBcvStore {
  size_t q_ = 0;
  size_t nc_ = 0;
  size_t nv_ = 0;
  size_t total_elems_ = 0;
  bool closed_contiguous_ = true;

  std::vector<Index> closed_blocks_;
  std::vector<Index> virt_blocks_;
  std::vector<size_t> closed_sz_;
  std::vector<size_t> closed_local_off_; // offset in [0, nc_)
  std::vector<size_t> closed_mo_off_;    // offset in coeff_ / full (includes ncore)
  std::vector<size_t> virt_sz_;
  std::vector<size_t> virt_local_off_;   // offset in [0, nv_)
  std::vector<size_t> virt_mo_off_;      // offset in coeff_ / full (includes nocc)
  std::vector<size_t> vblock_offsets_;   // [vb], in doubles (each block is q * nc * virt_sz[vb])

  // Member order: charge_ outlives data_ so reservation releases after free.
  std::unique_ptr<xms_memory::Workspace> charge_;
  std::unique_ptr<double[]> data_;

 public:
  AibjBcvStore(const size_t q,
               const std::vector<Index>& closed_blocks,
               const std::vector<Index>& virt_blocks,
               const bool track_workspace = true)
      : q_(q), closed_blocks_(closed_blocks), virt_blocks_(virt_blocks) {
    using namespace xms_memory::sizing;
    const size_t ncb = closed_blocks_.size();
    const size_t nvb = virt_blocks_.size();
    closed_sz_.resize(ncb);
    closed_local_off_.resize(ncb);
    closed_mo_off_.resize(ncb);
    nc_ = 0;
    closed_contiguous_ = (ncb > 0);
    for (size_t cb = 0; cb < ncb; ++cb) {
      closed_sz_[cb] = closed_blocks_[cb].size();
      closed_local_off_[cb] = nc_;
      closed_mo_off_[cb] = closed_blocks_[cb].offset();
      if (cb > 0 && closed_mo_off_[cb] != closed_mo_off_[cb - 1] + closed_sz_[cb - 1])
        closed_contiguous_ = false;
      nc_ += closed_sz_[cb];
    }

    virt_sz_.resize(nvb);
    virt_local_off_.resize(nvb);
    virt_mo_off_.resize(nvb);
    nv_ = 0;
    for (size_t vb = 0; vb < nvb; ++vb) {
      virt_sz_[vb] = virt_blocks_[vb].size();
      virt_local_off_[vb] = nv_;
      virt_mo_off_[vb] = virt_blocks_[vb].offset();
      nv_ += virt_sz_[vb];
    }

    vblock_offsets_.resize(nvb, 0);
    total_elems_ = 0;
    for (size_t vb = 0; vb < nvb; ++vb) {
      vblock_offsets_[vb] = total_elems_;
      total_elems_ = sum({total_elems_, product({q_, nc_, virt_sz_[vb]})});
    }

    if (total_elems_ > 0) {
      if (track_workspace && xms_memory::enabled()) {
        charge_.reset(new xms_memory::Workspace(fp64({total_elems_})));
      }
      data_.reset(new double[total_elems_]);
      if (charge_) charge_->materialized();
    }
  }

  ~AibjBcvStore() { release(); }

  AibjBcvStore(const AibjBcvStore&) = delete;
  AibjBcvStore& operator=(const AibjBcvStore&) = delete;

  // Release B_cv memory & ledger charge immediately after Pass 3 completes.
  void release() noexcept {
    data_.reset();
    charge_.reset();
  }

  bool valid() const noexcept { return data_ != nullptr && total_elems_ > 0; }
  size_t naux() const noexcept { return q_; }
  size_t nclosed() const noexcept { return nc_; }
  size_t nvirt() const noexcept { return nv_; }
  size_t nclosed_blocks() const noexcept { return closed_blocks_.size(); }
  size_t nvirt_blocks() const noexcept { return virt_blocks_.size(); }
  size_t total_elements() const noexcept { return total_elems_; }
  size_t bytes() const noexcept { return data_ ? total_elems_ * sizeof(double) : 0; }
  bool closed_is_contiguous() const noexcept { return closed_contiguous_; }

  const std::vector<Index>& closed_blocks() const noexcept { return closed_blocks_; }
  const std::vector<Index>& virt_blocks() const noexcept { return virt_blocks_; }
  const std::vector<size_t>& closed_sizes() const noexcept { return closed_sz_; }
  const std::vector<size_t>& closed_local_offsets() const noexcept { return closed_local_off_; }
  const std::vector<size_t>& closed_mo_offsets() const noexcept { return closed_mo_off_; }
  const std::vector<size_t>& virt_sizes() const noexcept { return virt_sz_; }
  const std::vector<size_t>& virt_local_offsets() const noexcept { return virt_local_off_; }
  const std::vector<size_t>& virt_mo_offsets() const noexcept { return virt_mo_off_; }

  size_t vblock_offset(const size_t vb) const noexcept { return vblock_offsets_[vb]; }

  // Direct pointer to contiguous column-major Q x (nc * virt_sz[vb]) virtual block:
  //   ptr[P + q * (ic + nc * jv)] for ic in [0, nc), jv in [0, virt_sz[vb]).
  const double* vblock_ptr(const size_t vb) const noexcept {
    return data_.get() + vblock_offsets_[vb];
  }
  double* vblock_ptr_mut(const size_t vb) noexcept {
    return data_.get() + vblock_offsets_[vb];
  }

  // Pointer to a single length-q auxiliary column B_cv(:, ic, jv).
  const double* col_ptr(const size_t cb, const size_t jc,
                        const size_t vb, const size_t jv) const noexcept {
    return vblock_ptr(vb) + q_ * (closed_local_off_[cb] + jc + nc_ * jv);
  }
  const double* col_ptr_flat(const size_t ic, const size_t vb, const size_t jv) const noexcept {
    return vblock_ptr(vb) + q_ * (ic + nc_ * jv);
  }

  // Pack a single (cb, vb) closed-virt tile into contiguous q x (closed_sz[cb] * virt_sz[vb]).
  void pack_tile(const size_t cb, const size_t vb, double* dst) const noexcept {
    const size_t ncb = closed_sz_[cb];
    const size_t nvb = virt_sz_[vb];
    const size_t qnc = q_ * nc_;
    const size_t qncb = q_ * ncb;
    const double* src = vblock_ptr(vb) + q_ * closed_local_off_[cb];
    if (ncb == nc_) {
      std::copy_n(src, qncb * nvb, dst);
      return;
    }
    for (size_t jv = 0; jv < nvb; ++jv) {
      std::copy_n(src + qnc * jv, qncb, dst + qncb * jv);
    }
  }

  // Scatter a packed (q, nc, virt_sz[vb]) contribution directly into
  // DFFullDist fullks(Q, o, m) with leading dim fullks_nocc1 (Pass 3 Fused-Y).
  void add_vblock_to_fullks(const size_t vb,
                            const double* vblock_q_nc_nv,
                            double* fullks_base,
                            const size_t fullks_nocc1,
                            const double scale = 1.0) const noexcept {
    const size_t nvb = virt_sz_[vb];
    const size_t v_mo = virt_mo_off_[vb];
    const size_t qnc = q_ * nc_;
    if (closed_contiguous_) {
      const size_t c_mo0 = closed_mo_off_[0];
      for (size_t jv = 0; jv < nvb; ++jv) {
        double* dst = fullks_base + q_ * (c_mo0 + fullks_nocc1 * (v_mo + jv));
        const double* src = vblock_q_nc_nv + qnc * jv;
        if (scale == 1.0) {
          for (size_t idx = 0; idx < qnc; ++idx) dst[idx] += src[idx];
        } else {
          for (size_t idx = 0; idx < qnc; ++idx) dst[idx] += scale * src[idx];
        }
      }
      return;
    }
    for (size_t jv = 0; jv < nvb; ++jv) {
      const double* src_v = vblock_q_nc_nv + qnc * jv;
      for (size_t cb = 0; cb < closed_blocks_.size(); ++cb) {
        const size_t qncb = q_ * closed_sz_[cb];
        double* dst = fullks_base + q_ * (closed_mo_off_[cb] + fullks_nocc1 * (v_mo + jv));
        const double* src = src_v + q_ * closed_local_off_[cb];
        if (scale == 1.0) {
          for (size_t idx = 0; idx < qncb; ++idx) dst[idx] += src[idx];
        } else {
          for (size_t idx = 0; idx < qncb; ++idx) dst[idx] += scale * src[idx];
        }
      }
    }
  }

  // Backward-compatible per-(cb, vb) scatter helper for Pass 3 Fused-Y.
  void add_tile_to_fullks(const size_t cb, const size_t vb,
                          const double* tile_q_nc_nv,
                          double* fullks_base,
                          const size_t fullks_nocc1,
                          const double scale = 1.0) const noexcept {
    const size_t nc_b = closed_sz_[cb];
    const size_t nv_b = virt_sz_[vb];
    const size_t c_mo = closed_mo_off_[cb];
    const size_t v_mo = virt_mo_off_[vb];
    const size_t qnc = q_ * nc_b;
    for (size_t jv = 0; jv < nv_b; ++jv) {
      double* dst = fullks_base + q_ * (c_mo + fullks_nocc1 * (v_mo + jv));
      const double* src = tile_q_nc_nv + qnc * jv;
      if (scale == 1.0) {
        for (size_t idx = 0; idx < qnc; ++idx) dst[idx] += src[idx];
      } else {
        for (size_t idx = 0; idx < qnc; ++idx) dst[idx] += scale * src[idx];
      }
    }
  }
};

// OpenMP-parallel L3-tiled RI stream engine for aibj integrals (i0 a1 | i2 a3).
// With packed per-vb B_cv(Q, nc, n_vb), each (vb1 <= vb3) pair evaluates ALL
// (nc * n1) x (nc * n3) integrals in ONE single wide BLAS-3 DGEMM:
//   V01_full[ic0 + nc*(j1 + n1*(ic2 + nc*j3))] = (ic0, vb1_j1 | ic2, vb3_j3)
// and V10_full = V01_full^T gives (ic0, vb3_j3 | ic2, vb1_j1) with ZERO second DGEMM!
class AibjStreamEngine {
  const AibjBcvStore& store_;
  std::vector<std::pair<size_t, size_t>> vpairs_; // (vb1 <= vb3)
  size_t max_cb_sz_ = 0;
  size_t max_vb_sz_ = 0;

 public:
  explicit AibjStreamEngine(const AibjBcvStore& store) : store_(store) {
    if (!store_.valid())
      throw std::runtime_error("AibjStreamEngine requires a valid (unreleased) AibjBcvStore");
    const size_t nvb = store_.nvirt_blocks();
    vpairs_.reserve(nvb * (nvb + 1) / 2);
    for (size_t vb1 = 0; vb1 < nvb; ++vb1) {
      max_vb_sz_ = std::max(max_vb_sz_, store_.virt_sizes()[vb1]);
      for (size_t vb3 = vb1; vb3 < nvb; ++vb3)
        vpairs_.push_back(std::make_pair(vb1, vb3));
    }
    for (size_t cb = 0; cb < store_.nclosed_blocks(); ++cb)
      max_cb_sz_ = std::max(max_cb_sz_, store_.closed_sizes()[cb]);
  }

  const AibjBcvStore& store() const noexcept { return store_; }
  size_t num_vpairs() const noexcept { return vpairs_.size(); }
  const std::vector<std::pair<size_t, size_t>>& vpairs() const noexcept { return vpairs_; }

  int num_threads(const size_t nwork = 0, const int max_threads = 0) const noexcept {
    int nth = thread_budget::worker_threads();
    if (max_threads > 0 && max_threads < nth) nth = max_threads;
    const size_t jobs = (nwork > 0) ? nwork : vpairs_.size();
    if (jobs < static_cast<size_t>(nth)) nth = static_cast<int>(jobs);
    return (nth < 1) ? 1 : nth;
  }

  // Direct static wide-DGEMM evaluator for any (vb1, vb3) pair into caller buffers:
  //   V01_out[ic0 + nc*(j1 + n1*(ic2 + nc*j3))] = (ic0, vb1_j1 | ic2, vb3_j3)  [(nc*n1) x (nc*n3)]
  //   V10_out[ic0 + nc*(j3 + n3*(ic2 + nc*j1))] = (ic0, vb3_j3 | ic2, vb1_j1)  [(nc*n3) x (nc*n1)]
  // If V10_out != nullptr and vb1 != vb3, fills V10_out = V01_out^T (ZERO extra DGEMM!).
  static void eval_vpair_full(const AibjBcvStore& store,
                              const size_t vb1, const size_t vb3,
                              double* V01_out,
                              double* V10_out = nullptr) {
    const size_t q = store.naux();
    const size_t nc = store.nclosed();
    const size_t n1 = store.virt_sizes()[vb1];
    const size_t n3 = store.virt_sizes()[vb3];
    const size_t rows = nc * n1;
    const size_t cols = nc * n3;
    dgemm_("T", "N", rows, cols, q, 1.0,
           store.vblock_ptr(vb1), q,
           store.vblock_ptr(vb3), q,
           0.0, V01_out, rows);
    if (V10_out) {
      if (vb1 == vb3) {
        if (V10_out != V01_out) std::copy_n(V01_out, rows * cols, V10_out);
      } else {
        blas::transpose(V01_out, static_cast<int>(rows), static_cast<int>(cols), V10_out);
      }
    }
  }

  // Exact vectorized linear combination:
  //   out(j0, j1, j2, j3) = alpha_direct * V01(j0, j1, j2, j3)
  //                       + alpha_exch   * V10(j0, j3, j2, j1)
  // Works for both full vpairs (n0 = n2 = nc) and sub-tiles (n0 = nc_cb0, n2 = nc_cb2).
  static void combine_direct_exchange(const double* V01, const double* V10,
                                      const size_t n0, const size_t n1,
                                      const size_t n2, const size_t n3,
                                      const double alpha_direct,
                                      const double alpha_exch,
                                      double* out) noexcept {
    for (size_t j3 = 0; j3 < n3; ++j3) {
      for (size_t j2 = 0; j2 < n2; ++j2) {
        for (size_t j1 = 0; j1 < n1; ++j1) {
          const double* p01 = V01 + n0 * (j1 + n1 * (j2 + n2 * j3));
          const double* p10 = V10 + n0 * (j3 + n3 * (j2 + n2 * j1));
          double* dst = out + n0 * (j1 + n1 * (j2 + n2 * j3));
          for (size_t j0 = 0; j0 < n0; ++j0) {
            dst[j0] = alpha_direct * p01[j0] + alpha_exch * p10[j0];
          }
        }
      }
    }
  }

  // Per-thread reusable scratch context handed to for_each_vpair callbacks.
  // Wide buffers (v01_full_buf_, v10_full_buf_) are lazily sized on first use.
  class VpairTileContext {
    const AibjBcvStore& store_;
    size_t vb1_ = 0, vb3_ = 0;
    size_t n1_ = 0, n3_ = 0;
    size_t o1_ = 0, o3_ = 0;
    mutable std::vector<double> v01_full_buf_;
    mutable std::vector<double> v10_full_buf_;
    mutable std::vector<double> v01_buf_;
    mutable std::vector<double> v10_buf_;
    mutable std::vector<double> v01t_buf_;
    mutable std::vector<double> v10t_buf_;
    mutable std::vector<double> pack_a_;
    mutable std::vector<double> pack_b_;

    friend class AibjStreamEngine;

    void set_vpair(const size_t vb1, const size_t vb3) noexcept {
      vb1_ = vb1;
      vb3_ = vb3;
      n1_ = store_.virt_sizes()[vb1];
      n3_ = store_.virt_sizes()[vb3];
      o1_ = store_.virt_local_offsets()[vb1];
      o3_ = store_.virt_local_offsets()[vb3];
    }

   public:
    VpairTileContext(const AibjBcvStore& store, const size_t /*max_tile_elems*/)
        : store_(store) {}

    const AibjBcvStore& store() const noexcept { return store_; }
    size_t vb1() const noexcept { return vb1_; }
    size_t vb3() const noexcept { return vb3_; }
    size_t n1() const noexcept { return n1_; }
    size_t n3() const noexcept { return n3_; }
    size_t o1() const noexcept { return o1_; }
    size_t o3() const noexcept { return o3_; }
    bool is_diag_vpair() const noexcept { return vb1_ == vb3_; }
    size_t full_vpair_elems() const noexcept {
      const size_t nc = store_.nclosed();
      return nc * n1_ * nc * n3_;
    }

    const double* vblock_ptr(const size_t vb) const noexcept {
      return store_.vblock_ptr(vb);
    }

    // FAST WAVE 3 PRIMARY API — ONE single wide BLAS-3 DGEMM for all (nc*n1) x (nc*n3):
    //   V01_full[ic0 + nc*(j1 + n1*(ic2 + nc*j3))] = (ic0, vb1_j1 | ic2, vb3_j3)
    // Note exchange (ic0, vb3_j3 | ic2, vb1_j1) = V01_full[ic2 + nc*(j1 + n1*(ic0 + nc*j3))]
    // (zero v10_full_buf_ allocation if caller reads exchange directly via transpose index!).
    void eval_vpair_direct(const double*& V01_full) const {
      const size_t sz = full_vpair_elems();
      if (v01_full_buf_.size() < sz) v01_full_buf_.resize(sz);
      AibjStreamEngine::eval_vpair_full(store_, vb1_, vb3_, v01_full_buf_.data(), nullptr);
      V01_full = v01_full_buf_.data();
    }

    // FAST WAVE 3 PRIMARY API (with transposed V10_full materialized):
    //   V01_full[ic0 + nc*(j1 + n1*(ic2 + nc*j3))] = (ic0, vb1_j1 | ic2, vb3_j3)  [(nc*n1) x (nc*n3)]
    //   V10_full[ic0 + nc*(j3 + n3*(ic2 + nc*j1))] = (ic0, vb3_j3 | ic2, vb1_j1)  [(nc*n3) x (nc*n1)]
    // Only ONE wide DGEMM + (when vb1 < vb3) ONE fast transpose!
    // When vb1 == vb3, V10_full aliases V01_full with zero transpose/copy.
    void eval_vpair_full(const double*& V01_full, const double*& V10_full) const {
      eval_vpair_direct(V01_full);
      if (vb1_ == vb3_) {
        V10_full = V01_full;
      } else {
        const size_t nc = store_.nclosed();
        const size_t sz = full_vpair_elems();
        if (v10_full_buf_.size() < sz) v10_full_buf_.resize(sz);
        blas::transpose(V01_full, static_cast<int>(nc * n1_), static_cast<int>(nc * n3_), v10_full_buf_.data());
        V10_full = v10_full_buf_.data();
      }
    }

    // Caller-buffer overload of eval_vpair_full (V10_out may be nullptr).
    void eval_vpair_full(double* V01_out, double* V10_out = nullptr) const {
      AibjStreamEngine::eval_vpair_full(store_, vb1_, vb3_, V01_out, V10_out);
    }

    // Backward-compatible per-(cb0, cb2) tile evaluator (backed by packed B_cv).
    void eval_tile(const size_t cb0, const size_t cb2,
                   const double*& V01, const double*& V10) const {
      const size_t q = store_.naux();
      const size_t n0 = store_.closed_sizes()[cb0];
      const size_t n2 = store_.closed_sizes()[cb2];
      const size_t rows01 = n0 * n1_;
      const size_t cols01 = n2 * n3_;
      const size_t sz = rows01 * cols01;
      if (v01_buf_.size() < sz) v01_buf_.resize(sz);

      const bool single_cb = (store_.nclosed_blocks() == 1);
      const double* b01 = nullptr;
      const double* b23 = nullptr;
      if (single_cb) {
        b01 = store_.vblock_ptr(vb1_);
        b23 = store_.vblock_ptr(vb3_);
      } else {
        if (pack_a_.size() < q * rows01) pack_a_.resize(q * rows01);
        if (pack_b_.size() < q * cols01) pack_b_.resize(q * cols01);
        store_.pack_tile(cb0, vb1_, pack_a_.data());
        store_.pack_tile(cb2, vb3_, pack_b_.data());
        b01 = pack_a_.data();
        b23 = pack_b_.data();
      }
      dgemm_("T", "N", rows01, cols01, q, 1.0, b01, q, b23, q, 0.0, v01_buf_.data(), rows01);
      V01 = v01_buf_.data();

      if (vb1_ == vb3_) {
        V10 = V01;
      } else {
        const size_t rows10 = n0 * n3_;
        const size_t cols10 = n2 * n1_;
        if (v10_buf_.size() < sz) v10_buf_.resize(sz);
        const double* b03 = nullptr;
        const double* b21 = nullptr;
        if (single_cb) {
          b03 = store_.vblock_ptr(vb3_);
          b21 = store_.vblock_ptr(vb1_);
        } else {
          if (pack_a_.size() < q * rows10) pack_a_.resize(q * rows10);
          if (pack_b_.size() < q * cols10) pack_b_.resize(q * cols10);
          store_.pack_tile(cb0, vb3_, pack_a_.data());
          store_.pack_tile(cb2, vb1_, pack_b_.data());
          b03 = pack_a_.data();
          b21 = pack_b_.data();
        }
        dgemm_("T", "N", rows10, cols10, q, 1.0, b03, q, b21, q, 0.0, v10_buf_.data(), rows10);
        V10 = v10_buf_.data();
      }
    }

    // Backward-compatible symmetric per-(cb0 <= cb2) tile evaluator.
    void eval_tile_sym(const size_t cb0, const size_t cb2,
                       const double*& V01, const double*& V10,
                       const double*& V01_T, const double*& V10_T) const {
      eval_tile(cb0, cb2, V01, V10);
      if (cb0 == cb2) {
        V01_T = nullptr;
        V10_T = nullptr;
        return;
      }
      const size_t n0 = store_.closed_sizes()[cb0];
      const size_t n2 = store_.closed_sizes()[cb2];
      const size_t sz = n0 * n1_ * n2 * n3_;
      if (v01t_buf_.size() < sz) v01t_buf_.resize(sz);
      blas::transpose(V01, static_cast<int>(n0 * n1_), static_cast<int>(n2 * n3_), v01t_buf_.data());
      V01_T = v01t_buf_.data();
      if (vb1_ == vb3_) {
        V10_T = V01_T;
      } else {
        if (v10t_buf_.size() < sz) v10t_buf_.resize(sz);
        blas::transpose(V10, static_cast<int>(n0 * n3_), static_cast<int>(n2 * n1_), v10t_buf_.data());
        V10_T = v10t_buf_.data();
      }
    }
  };

  // Primary OpenMP driver over symmetric virtual-tile pairs (vb1 <= vb3).
  // Callback signature: void fn(int tid, size_t vb1, size_t vb3, VpairTileContext& ctx)
  template <class Fn>
  void for_each_vpair(Fn&& fn, const int max_threads = 0) const {
    const size_t nvp = vpairs_.size();
    if (nvp == 0) return;
    const int nth = num_threads(nvp, max_threads);
    const bool run_omp = (nth > 1);
    const size_t max_tile_elems = max_cb_sz_ * max_vb_sz_ * max_cb_sz_ * max_vb_sz_;
    thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth) proc_bind(close) if (run_omp)
#endif
    {
      thread_budget::ScopedMklLocalThreads mkl_one(run_omp ? 1 : thread_budget::worker_threads());
#ifdef _OPENMP
      const int tid = run_omp ? omp_get_thread_num() : 0;
#else
      const int tid = 0;
#endif
      VpairTileContext ctx(store_, max_tile_elems);
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t pi = 0; pi < nvp; ++pi) {
        if (exc.has_exception()) continue;
        exc.run([&]() {
          const size_t vb1 = vpairs_[pi].first;
          const size_t vb3 = vpairs_[pi].second;
          ctx.set_vpair(vb1, vb3);
          fn(tid, vb1, vb3, ctx);
        });
      }
    }
    exc.rethrow_if_any();
  }

  // Fine-grained OpenMP driver over all symmetric 4-index tile quads (cb0 <= cb2, vb1 <= vb3).
  template <class Fn>
  void for_each_tile_pair(Fn&& fn, const int max_threads = 0) const {
    const size_t ncb = store_.nclosed_blocks();
    const size_t nvp = vpairs_.size();
    const size_t ncp = ncb * (ncb + 1) / 2;
    const size_t nquads = nvp * ncp;
    if (nquads == 0) return;

    std::vector<std::pair<size_t, size_t>> cpairs;
    cpairs.reserve(ncp);
    for (size_t cb0 = 0; cb0 < ncb; ++cb0)
      for (size_t cb2 = cb0; cb2 < ncb; ++cb2)
        cpairs.push_back(std::make_pair(cb0, cb2));

    const int nth = num_threads(nquads, max_threads);
    const bool run_omp = (nth > 1);
    const size_t max_tile_elems = max_cb_sz_ * max_vb_sz_ * max_cb_sz_ * max_vb_sz_;
    thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth) proc_bind(close) if (run_omp)
#endif
    {
      thread_budget::ScopedMklLocalThreads mkl_one(run_omp ? 1 : thread_budget::worker_threads());
#ifdef _OPENMP
      const int tid = run_omp ? omp_get_thread_num() : 0;
#else
      const int tid = 0;
#endif
      VpairTileContext ctx(store_, max_tile_elems);
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t qi = 0; qi < nquads; ++qi) {
        if (exc.has_exception()) continue;
        exc.run([&]() {
          const size_t vi = qi / ncp;
          const size_t ci = qi % ncp;
          const size_t vb1 = vpairs_[vi].first;
          const size_t vb3 = vpairs_[vi].second;
          const size_t cb0 = cpairs[ci].first;
          const size_t cb2 = cpairs[ci].second;
          ctx.set_vpair(vb1, vb3);
          const double *V01 = nullptr, *V10 = nullptr, *V01_T = nullptr, *V10_T = nullptr;
          ctx.eval_tile_sym(cb0, cb2, V01, V10, V01_T, V10_T);
          fn(tid, cb0, cb2, vb1, vb3, V01, V10, V01_T, V10_T);
        });
      }
    }
    exc.rethrow_if_any();
  }
};

// Standard local-RMA Tensor_<double> holding the 15 non-aibj sectors of v2_
// (all (occ, virt_ext, occ, virt_ext) blocks except (closed, virt, closed, virt)),
// plus the compact AibjBcvStore for Zero-aibj Passes 1-3.
class AibjStreamV2Tensor final : public Tensor_<double> {
  std::shared_ptr<AibjBcvStore> bcv_;
 public:
  AibjStreamV2Tensor(const std::vector<IndexRange>& blocks,
                     const std::unordered_set<size_t>& sparse_non_aibj,
                     std::shared_ptr<AibjBcvStore> bcv)
      : Tensor_<double>(blocks, /*kramers=*/false, sparse_non_aibj, /*alloc=*/true),
        bcv_(std::move(bcv)) {}

  const std::shared_ptr<AibjBcvStore>& bcv_store() const noexcept { return bcv_; }
};

inline std::shared_ptr<AibjBcvStore> get_aibj_bcv_store(const Tensor_<double>* v2) noexcept {
  if (const auto* sv2 = dynamic_cast<const AibjStreamV2Tensor*>(v2))
    return sv2->bcv_store();
  return nullptr;
}

inline bool is_aibj_stream_v2(const Tensor_<double>* v2) noexcept {
  return dynamic_cast<const AibjStreamV2Tensor*>(v2) != nullptr;
}

} // namespace CASPT2
} // namespace SMITH
} // namespace bagel

#endif
