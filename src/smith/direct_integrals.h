// Generated SMITH tasks request the same rank-four blocks as in K2ext.
// When the compact 3-index whitened MO factor B(Q, i, j) fits in the cache
// budget, build it once in a single batched parallel pass for lock-free
// get_block() hits and Wave 2 RI-streamed contractions; otherwise use a
// bounded LRU factor cache with lock-free computation outside the mutex.
#ifndef BAGEL_SMITH_DIRECT_INTEGRALS_H
#define BAGEL_SMITH_DIRECT_INTEGRALS_H

#include <src/df/ao_panels.h>
#include <src/smith/tensor.h>
#include <src/util/f77.h>
#include <src/util/parallel/xms_memory_budget.h>
#include <src/util/parallel/xms_memory_plan.h>
#include <src/util/parallel/thread_budget.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <list>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace bagel {
namespace SMITH {

class DirectIntegralStorage final : public Storage<double> {
  // Geometry, coefficient generation, frozen split and metric are fixed
  // for this K2ext. Keys identify ordered slices in that coefficient matrix.
  using Key = std::array<size_t, 4>;
  struct KeyHash {
    size_t operator()(const Key& k) const noexcept {
      size_t h = k[0] * 0x9e3779b97f4a7c15ull;
      h ^= k[1] + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
      h ^= k[2] + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
      h ^= k[3] + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
      return h;
    }
  };
  struct FactorSlice {
    size_t offset = 0;
    size_t rows = 0;
  };
  struct Buffer {
    // Declare charge before values so values frees before releasing reservation.
    std::unique_ptr<xms_memory::Workspace> charge;
    std::unique_ptr<double[]> values;
    explicit Buffer(size_t n) {
      charge.reset(new xms_memory::Workspace(xms_memory::sizing::fp64({n})));
      values.reset(new double[n]);
      charge->materialized();
    }
    ~Buffer() {
      values.reset();
      charge.reset();
    }
  };
  struct LruEntry {
    std::shared_ptr<const Buffer> buf;
    size_t bytes = 0;
    std::list<Key>::iterator order_it;
  };

  std::vector<IndexRange> blocks_;
  const std::shared_ptr<const DFDist> df_;
  const std::shared_ptr<const Matrix> coeff_;
  const size_t limit_;

  // Mode 1: Prebuilt compact whitened 3-index MO factor B(Q, blocks_[0], blocks_[1]).
  // Immutable after construction -> 100% lock-free concurrent reads.
  std::unique_ptr<xms_memory::Workspace> full_b_charge_;
  std::unique_ptr<double[]> full_b_data_;
  std::unordered_map<Key, FactorSlice, KeyHash> prebuilt_map_;
  bool has_full_b_ = false;

  // Mode 2: Bounded LRU factor cache (mutex held only for metadata lookups/updates).
  mutable std::mutex mutex_;
  mutable std::list<Key> lru_order_;
  mutable std::unordered_map<Key, LruEntry, KeyHash> lru_map_;
  mutable size_t lru_cached_ = 0;

  mutable std::atomic<size_t> cached_{0}, hits_{0}, builds_{0}, requests_{0}, elements_{0};

  // Compute whitened half-transformed MO-AO block H_white(q, ni, n) in one pass.
  void build_half_white(const double* c_left, size_t ldc, size_t ni, double* half_out) const {
    const size_t q = df_->naux(), n = df_->nbasis0();
    if (const auto* panels = dynamic_cast<const xms_memory::PanelDF*>(df_.get())) {
      panels->half_batch(c_left, ldc, ni, half_out, /*apply_j=*/true);
      return;
    }
    if (df_->block().size() != 1)
      throw xms_memory::Refused("direct integrals require a single local real DF source");
    const auto block = df_->block(0);
    if (block->asize() != q || block->astart() != 0)
      throw xms_memory::Refused("direct integrals require a single local real DF source");
    const double* ao = block->data();
    const double* jhalf = df_->data2()->data();
    const int nthreads = thread_budget::worker_threads();
    const size_t k_tile = std::max<size_t>(
        1, std::min<size_t>(ni, (256 * 1024) / std::max<size_t>(1, q * sizeof(double))));
    const int t = (nthreads > 1 && n >= 2) ? std::min<int>(nthreads, static_cast<int>(n)) : 1;
#ifdef _OPENMP
    #pragma omp parallel num_threads(t) if (t > 1)
#endif
    {
      thread_budget::ScopedMklLocalThreads mkl_one(t > 1 ? 1 : nthreads);
      std::vector<double> tmp(q * k_tile);
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (size_t s = 0; s < n; ++s) {
        double* h_s = half_out + q * ni * s;
        dgemm_("N", "N", q, ni, n, 1.0, ao + q * n * s, q, c_left, ldc, 0.0, h_s, q);
        for (size_t k0 = 0; k0 < ni; k0 += k_tile) {
          const size_t kb = std::min(k_tile, ni - k0);
          double* slice = h_s + q * k0;
          dgemm_("N", "N", q, kb, q, 1.0, jhalf, q, slice, q, 0.0, tmp.data(), q);
          std::copy_n(tmp.data(), q * kb, slice);
        }
      }
    }
  }

  void try_prebuild_full_B() {
    using namespace xms_memory::sizing;
    if (blocks_.size() < 2 || !df_ || !coeff_) return;
    const size_t q = df_->naux(), n = df_->nbasis0();
    if (q == 0 || n == 0 || coeff_->ndim() != n) return;

    const std::vector<Index> b0(blocks_[0].begin(), blocks_[0].end());
    const std::vector<Index> b1(blocks_[1].begin(), blocks_[1].end());
    if (b0.empty() || b1.empty()) return;

    size_t total_elems = 0;
    size_t max_ni = 0;
    std::unordered_map<Key, FactorSlice, KeyHash> slices;
    slices.reserve(b0.size() * b1.size());
    for (const auto& i : b0) {
      if (i.size() == 0 || i.offset() + i.size() > coeff_->mdim() || q > lp64 / i.size())
        return;
      max_ni = std::max(max_ni, i.size());
      for (const auto& j : b1) {
        if (j.size() == 0 || j.offset() + j.size() > coeff_->mdim() || i.size() > lp64 / j.size())
          return;
        const size_t rows = i.size() * j.size();
        const Key key{{i.offset(), i.size(), j.offset(), j.size()}};
        if (slices.emplace(key, FactorSlice{total_elems, rows}).second) {
          total_elems = sum({total_elems, product({q, rows})});
        }
      }
    }
    if (total_elems == 0) return;
    const size_t total_bytes = fp64({total_elems});
    if (total_bytes > limit_) return;

    const size_t min_half_bytes = fp64({q, max_ni, n});
    size_t half_cap = 512 * mib;
    if (auto* pool = xms_memory::ledger()) {
      const uint64_t avail = pool->available();
      if (total_bytes + min_half_bytes > avail) return;
      half_cap = std::min<size_t>(half_cap, std::max<size_t>(min_half_bytes, (avail - total_bytes) / 2));
    }

    full_b_charge_.reset(new xms_memory::Workspace(total_bytes));
    full_b_data_.reset(new double[total_elems]);
    full_b_charge_->materialized();

    const int nthreads = thread_budget::worker_threads();
    size_t t_lo = 0;
    while (t_lo < b0.size()) {
      size_t t_hi = t_lo;
      size_t chunk_ni = 0;
      while (t_hi < b0.size()) {
        const size_t next_ni = chunk_ni + b0[t_hi].size();
        if (t_hi > t_lo && (q > lp64 / next_ni || fp64({q, next_ni, n}) > half_cap))
          break;
        chunk_ni = next_ni;
        ++t_hi;
      }

      // Check whether tiles [t_lo, t_hi) are contiguous in coeff_ so we avoid copying.
      bool contiguous = true;
      for (size_t t = t_lo + 1; t < t_hi; ++t) {
        if (b0[t].offset() != b0[t - 1].offset() + b0[t - 1].size()) {
          contiguous = false;
          break;
        }
      }
      std::vector<double> c_pack;
      const double* c_ptr = nullptr;
      size_t ldc = n;
      if (contiguous) {
        c_ptr = coeff_->element_ptr(0, b0[t_lo].offset());
        ldc = coeff_->ndim();
      } else {
        c_pack.resize(n * chunk_ni);
        size_t col = 0;
        for (size_t t = t_lo; t < t_hi; ++t) {
          const size_t ni = b0[t].size();
          std::copy_n(coeff_->element_ptr(0, b0[t].offset()), n * ni, c_pack.data() + n * col);
          col += ni;
        }
        c_ptr = c_pack.data();
        ldc = n;
      }

      const size_t half_elems = product({q, chunk_ni, n});
      xms_memory::Workspace half_charge(fp64({half_elems}));
      std::unique_ptr<double[]> half_buf(new double[half_elems]);
      half_charge.materialized();

      build_half_white(c_ptr, ldc, chunk_ni, half_buf.get());

      struct FillJob {
        size_t i_local_off;
        size_t ni;
        size_t j_off;
        size_t nj;
        size_t dst_off;
      };
      std::vector<FillJob> jobs;
      jobs.reserve((t_hi - t_lo) * b1.size());
      size_t i_local_off = 0;
      for (size_t t = t_lo; t < t_hi; ++t) {
        const auto& i = b0[t];
        for (const auto& j : b1) {
          const Key key{{i.offset(), i.size(), j.offset(), j.size()}};
          const auto& sl = slices.at(key);
          jobs.push_back({i_local_off, i.size(), j.offset(), j.size(), sl.offset});
        }
        i_local_off += i.size();
      }

      const int t_par = (nthreads > 1 && jobs.size() >= 2)
                            ? std::min<int>(nthreads, static_cast<int>(jobs.size()))
                            : 1;
      const size_t lda_half = q * chunk_ni;
      const size_t ldc_coeff = coeff_->ndim();
#ifdef _OPENMP
      #pragma omp parallel num_threads(t_par) if (t_par > 1)
#endif
      {
        thread_budget::ScopedMklLocalThreads mkl_one(t_par > 1 ? 1 : nthreads);
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (size_t idx = 0; idx < jobs.size(); ++idx) {
          const auto& jb = jobs[idx];
          dgemm_("N", "N", q * jb.ni, jb.nj, n, 1.0,
                 half_buf.get() + q * jb.i_local_off, lda_half,
                 coeff_->element_ptr(0, jb.j_off), ldc_coeff,
                 0.0, full_b_data_.get() + jb.dst_off, q * jb.ni);
        }
      }
      t_lo = t_hi;
    }

    prebuilt_map_ = std::move(slices);
    has_full_b_ = true;
    builds_.store(prebuilt_map_.size(), std::memory_order_relaxed);
    cached_.store(total_bytes, std::memory_order_relaxed);
  }

  std::shared_ptr<const Buffer> factor_lru(const Index& i, const Index& j) const {
    using namespace xms_memory::sizing;
    const Key key{{i.offset(), i.size(), j.offset(), j.size()}};
    {
      std::lock_guard<std::mutex> guard(mutex_);
      auto found = lru_map_.find(key);
      if (found != lru_map_.end()) {
        lru_order_.splice(lru_order_.begin(), lru_order_, found->second.order_it);
        hits_.fetch_add(1, std::memory_order_relaxed);
        return found->second.buf;
      }
    }

    const size_t q = df_->naux(), n = df_->nbasis0(), ni = i.size(), nj = j.size();
    if (ni == 0 || nj == 0 || q > lp64 / ni || ni > lp64 / nj ||
        i.offset() + ni > coeff_->mdim() || j.offset() + nj > coeff_->mdim())
      throw xms_memory::Refused("direct integral pair exceeds coefficient or LP64 extent");

    // Compute factor completely outside mutex_ so concurrent threads never serialize.
    const size_t size = product({q, ni, nj});
    const size_t half_elems = product({q, ni, n});
    auto white = std::make_shared<Buffer>(size);
    {
      xms_memory::Workspace half_charge(fp64({half_elems}));
      std::unique_ptr<double[]> half_buf(new double[half_elems]);
      half_charge.materialized();
      build_half_white(coeff_->element_ptr(0, i.offset()), coeff_->ndim(), ni, half_buf.get());
      dgemm_("N", "N", q * ni, nj, n, 1.0, half_buf.get(), q * ni,
             coeff_->element_ptr(0, j.offset()), coeff_->ndim(), 0.0, white->values.get(), q * ni);
    }
    builds_.fetch_add(1, std::memory_order_relaxed);

    const size_t bytes = fp64({size});
    if (bytes <= limit_) {
      std::lock_guard<std::mutex> guard(mutex_);
      auto existing = lru_map_.find(key);
      if (existing != lru_map_.end()) {
        lru_order_.splice(lru_order_.begin(), lru_order_, existing->second.order_it);
        return existing->second.buf;
      }
      while (lru_cached_ + bytes > limit_ && !lru_order_.empty()) {
        const Key victim_key = lru_order_.back();
        lru_order_.pop_back();
        auto vit = lru_map_.find(victim_key);
        if (vit != lru_map_.end()) {
          lru_cached_ -= vit->second.bytes;
          lru_map_.erase(vit);
        }
      }
      if (bytes <= limit_ - lru_cached_) {
        lru_order_.push_front(key);
        lru_map_.emplace(key, LruEntry{white, bytes, lru_order_.begin()});
        lru_cached_ += bytes;
        cached_.store(lru_cached_, std::memory_order_relaxed);
      }
    }
    return white;
  }

 public:
  DirectIntegralStorage(const std::vector<IndexRange>& blocks, std::shared_ptr<const DFDist> df,
                        std::shared_ptr<const Matrix> coeff)
      : blocks_(blocks), df_(std::move(df)), coeff_(std::move(coeff)),
        limit_(xms_memory::factor_cache_bytes()) {
    totalsize_ = local_lo_ = local_hi_ = 0;
    try_prebuild_full_B();
  }

  ~DirectIntegralStorage() override {
    const size_t req = requests_.load(std::memory_order_relaxed);
    const size_t elems = elements_.load(std::memory_order_relaxed);
    const size_t builds = builds_.load(std::memory_order_relaxed);
    const size_t hits = hits_.load(std::memory_order_relaxed);
    const size_t cached = cached_.load(std::memory_order_relaxed);
    lru_map_.clear();
    lru_order_.clear();
    full_b_data_.reset();
    full_b_charge_.reset();
    std::fprintf(stderr,
                 "XMS_MEMORY {\"kind\":\"direct_df\",\"requests\":%zu,\"elements\":%zu,"
                 "\"factor_builds\":%zu,\"factor_hits\":%zu,\"cached\":%zu,\"limit\":%zu,\"v2_window\":0}\n",
                 req, elems, builds, hits, cached, limit_);
  }

  bool is_local(size_t) const override { return true; }

  // Read-only accessors for Wave 2 RI-streamed Schur + Fused-Y consumers.
  bool has_full_factors() const noexcept { return has_full_b_; }
  size_t naux() const noexcept { return df_ ? df_->naux() : 0; }
  const std::vector<IndexRange>& blocks() const noexcept { return blocks_; }
  std::shared_ptr<const DFDist> df() const noexcept { return df_; }
  std::shared_ptr<const Matrix> coeff() const noexcept { return coeff_; }
  const double* factor_data(const Index& i, const Index& j) const noexcept {
    if (!has_full_b_) return nullptr;
    const Key key{{i.offset(), i.size(), j.offset(), j.size()}};
    const auto it = prebuilt_map_.find(key);
    return (it == prebuilt_map_.end()) ? nullptr : (full_b_data_.get() + it->second.offset);
  }

  std::unique_ptr<double[]> get_block(const Index& i, const Index& j, const Index& k, const Index& l) const override {
    using namespace xms_memory::sizing;
    const size_t rows = product({i.size(), j.size()}), cols = product({k.size(), l.size()});
    if (rows > lp64 || cols > lp64) throw xms_memory::Refused("direct integral GEMM exceeds LP64");
    const size_t count = product({rows, cols});
    const size_t q = df_->naux();
    const bool diag = (i == k && j == l);

    // Lock-free fast path when compact whitened 3-index MO factor B is prebuilt.
    if (has_full_b_) {
      const double* left = factor_data(i, j);
      const double* right = diag ? left : factor_data(k, l);
      if (left && right) {
        hits_.fetch_add(diag ? 1 : 2, std::memory_order_relaxed);
        requests_.fetch_add(1, std::memory_order_relaxed);
        elements_.fetch_add(count, std::memory_order_relaxed);
        const size_t out_bytes = fp64({count});
        std::unique_ptr<xms_memory::Workspace> building;
        if (out_bytes >= 8 * mib) building.reset(new xms_memory::Workspace(out_bytes));
        std::unique_ptr<double[]> out(new double[count]);
        dgemm_("T", "N", rows, cols, q, 1.0, left, q, right, q, 0.0, out.get(), rows);
        return out;
      }
    }

    // Bounded LRU fallback path.
    std::shared_ptr<const Buffer> left = factor_lru(i, j);
    std::shared_ptr<const Buffer> right = diag ? left : factor_lru(k, l);
    requests_.fetch_add(1, std::memory_order_relaxed);
    elements_.fetch_add(count, std::memory_order_relaxed);
    const size_t out_bytes = fp64({count});
    std::unique_ptr<xms_memory::Workspace> building;
    if (out_bytes >= 8 * mib) building.reset(new xms_memory::Workspace(out_bytes));
    std::unique_ptr<double[]> out(new double[count]);
    dgemm_("T", "N", rows, cols, q, 1.0, left->values.get(), q, right->values.get(), q, 0.0, out.get(), rows);
    return out;
  }

  std::unique_ptr<double[]> get_block(std::vector<Index> ijkl) const override {
    if (ijkl.size() != 4) throw xms_memory::Refused("direct integral read requires four indices");
    return get_block(ijkl[0], ijkl[1], ijkl[2], ijkl[3]);
  }
};

class DirectIntegralTensor final : public Tensor_<double> {
  std::shared_ptr<DirectIntegralStorage> direct_storage_;
 public:
  DirectIntegralTensor(const std::vector<IndexRange>& blocks, std::shared_ptr<const DFDist> df,
                       std::shared_ptr<const Matrix> coeff) {
    range_ = blocks;
    rank_ = 4;
    direct_storage_ = std::make_shared<DirectIntegralStorage>(blocks, std::move(df), std::move(coeff));
    data_ = direct_storage_;
    initialized_ = allocated_ = true; // Readable through the virtual get_block interface only.
  }

  const DirectIntegralStorage& direct_storage() const noexcept { return *direct_storage_; }
};

} // namespace SMITH
} // namespace bagel
#endif
