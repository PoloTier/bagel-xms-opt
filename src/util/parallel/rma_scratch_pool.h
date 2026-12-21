#ifndef BAGEL_UTIL_PARALLEL_RMA_SCRATCH_POOL_H
#define BAGEL_UTIL_PARALLEL_RMA_SCRATCH_POOL_H

#include <bagel_config.h>
#include <src/smith/smith_opt_config.h>
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

#if defined(__linux__) && defined(HAVE_MPI_H)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace bagel {
namespace rma_scratch {

#if defined(__linux__) && defined(HAVE_MPI_H)

namespace detail {

// Unified node used for active_head, anon_pool_head, and file_pool_head so release()
// can move an active mapping into a pool with zero dynamic allocation (P1-9).
struct BlockNode {
  void* base;
  size_t size;
  bool is_anon;
  BlockNode* next;
};

struct ScopedFd {
  int fd = -1;
  explicit ScopedFd(int f) noexcept : fd(f) {}
  ~ScopedFd() noexcept { if (fd >= 0) close(fd); }
  ScopedFd(const ScopedFd&) = delete;
  ScopedFd& operator=(const ScopedFd&) = delete;
};

struct ScopedMmap {
  void* base = nullptr;
  size_t size = 0;
  ScopedMmap(void* b, size_t sz) noexcept : base(b), size(sz) {}
  ~ScopedMmap() noexcept {
    if (base && base != MAP_FAILED) {
      if (munmap(base, size) != 0)
        std::perror("BAGEL_RMA_SCRATCH munmap");
    }
  }
  void* release() noexcept {
    void* out = base;
    base = nullptr;
    size = 0;
    return out;
  }
  ScopedMmap(const ScopedMmap&) = delete;
  ScopedMmap& operator=(const ScopedMmap&) = delete;
};

struct PoolState {
  std::mutex mutex;
  BlockNode* active_head = nullptr;
  BlockNode* anon_pool_head = nullptr;
  BlockNode* file_pool_head = nullptr;
  size_t current_bytes = 0;
  size_t peak_bytes = 0;
  size_t allocations = 0;
  size_t frees = 0;
  size_t pooled_bytes = 0;
  size_t peak_pooled_bytes = 0;
  size_t peak_total_mapped_bytes = 0;
  size_t pool_hits = 0;
  size_t pool_evictions = 0;

  // Separate accounting for anonymous 2MB THP vs file-backed O_TMPFILE scratch
  size_t anon_current_bytes = 0;
  size_t anon_peak_bytes = 0;
  size_t anon_pooled_bytes = 0;
  size_t anon_allocs = 0;
  size_t anon_hits = 0;
  size_t file_current_bytes = 0;
  size_t file_peak_bytes = 0;
  size_t file_pooled_bytes = 0;
  size_t file_allocs = 0;
  size_t file_hits = 0;
  size_t file_spills = 0;

  size_t detail_alloc_calls = 0;
  size_t detail_munmap_calls = 0;
  double detail_fallocate_mmap_ms = 0.0;
  double detail_munmap_ms = 0.0;
  std::atomic<bool> stats_detail_seen{false};
  bool summary_printed = false;

  ~PoolState() {
    flush_and_report();
  }

  static double now_ms() noexcept {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) * 1e3 + static_cast<double>(ts.tv_nsec) * 1e-6;
  }

  void drain_pool_locked(BlockNode*& head, size_t& sub_pooled_bytes, const bool record_detail) noexcept {
    while (head) {
      BlockNode* e = head;
      head = e->next;
      sub_pooled_bytes -= e->size;
      pooled_bytes -= e->size;
      const double tm0 = record_detail ? now_ms() : 0.0;
      if (munmap(e->base, e->size) == 0) {
        if (e->is_anon) {
          thread_budget::note_residency_delta(-static_cast<long long>(e->size));
        }
        if (record_detail) {
          detail_munmap_ms += now_ms() - tm0;
          ++detail_munmap_calls;
        }
      }
      delete e;
    }
  }

  void flush_and_report() noexcept {
    try {
      std::lock_guard<std::mutex> lock(mutex);
      const bool record_detail = stats_detail_seen.load(std::memory_order_relaxed);
      drain_pool_locked(anon_pool_head, anon_pooled_bytes, record_detail);
      drain_pool_locked(file_pool_head, file_pooled_bytes, record_detail);
      if (!summary_printed && (allocations || pool_hits)) {
        summary_printed = true;
        std::fprintf(stderr,
                     "BAGEL_RMA_SCRATCH totals allocations=%zu frees=%zu pool_hits=%zu pool_evictions=%zu "
                     "peak_bytes=%zu peak_pooled_bytes=%zu peak_total_mapped_bytes=%zu live_bytes=%zu\n",
                     allocations, frees, pool_hits, pool_evictions,
                     peak_bytes, peak_pooled_bytes, peak_total_mapped_bytes, current_bytes);
        if (anon_allocs || file_spills || record_detail) {
          std::fprintf(stderr,
                       "BAGEL_RMA_SCRATCH_BACKEND anon_allocs=%zu anon_hits=%zu anon_peak_bytes=%zu "
                       "file_allocs=%zu file_hits=%zu file_peak_bytes=%zu file_spills=%zu\n",
                       anon_allocs, anon_hits, anon_peak_bytes,
                       file_allocs, file_hits, file_peak_bytes, file_spills);
        }
        if (record_detail) {
          std::fprintf(stderr,
                       "BAGEL_RMA_SCRATCH_DETAIL alloc_calls=%zu fallocate_mmap_ms=%.2f munmap_calls=%zu munmap_ms=%.2f\n",
                       detail_alloc_calls, detail_fallocate_mmap_ms,
                       detail_munmap_calls, detail_munmap_ms);
        }
        std::fflush(stderr);
      }
    } catch (...) {
    }
  }
};

inline PoolState& state() {
  static PoolState s;
  return s;
}

inline BlockNode* pop_pooled_list_locked(BlockNode*& head,
                                         size_t& sub_pooled_bytes,
                                         size_t& total_pooled_bytes,
                                         size_t& total_hits,
                                         size_t& sub_hits,
                                         const size_t size) noexcept {
  BlockNode** link = &head;
  while (*link) {
    if ((*link)->size == size) {
      BlockNode* e = *link;
      *link = e->next;
      e->next = nullptr;
      sub_pooled_bytes -= e->size;
      total_pooled_bytes -= e->size;
      ++total_hits;
      ++sub_hits;
      return e;
    }
    link = &(*link)->next;
  }
  return nullptr;
}

inline void register_active_locked(PoolState& s,
                                   BlockNode* item,
                                   const bool reused,
                                   const bool was_spill,
                                   const smith_opt::SmithOptConfig& cfg) noexcept {
  item->next = s.active_head;
  s.active_head = item;
  s.current_bytes += item->size;
  if (s.peak_bytes < s.current_bytes) s.peak_bytes = s.current_bytes;
  if (item->is_anon) {
    s.anon_current_bytes += item->size;
    if (s.anon_peak_bytes < s.anon_current_bytes) s.anon_peak_bytes = s.anon_current_bytes;
    if (!reused) ++s.anon_allocs;
  } else {
    s.file_current_bytes += item->size;
    if (s.file_peak_bytes < s.file_current_bytes) s.file_peak_bytes = s.file_current_bytes;
    if (!reused) {
      ++s.file_allocs;
      if (was_spill) ++s.file_spills;
    }
  }
  if (s.peak_total_mapped_bytes < s.current_bytes + s.pooled_bytes)
    s.peak_total_mapped_bytes = s.current_bytes + s.pooled_bytes;
  if (!reused) ++s.allocations;
  s.summary_printed = false;
  if (s.allocations + s.pool_hits == 1) {
    std::fprintf(stderr,
                 "BAGEL_RMA_SCRATCH active minimum_bytes=%zu directory=%s pool=%d pool_max_mb=%zu "
                 "pool_auto=%d anon_thp=%s anon_max_mb=%zu residency=%s\n",
                 cfg.rma_scratch_min_bytes, cfg.rma_scratch_dir.c_str(),
                 cfg.rma_scratch_pool ? 1 : 0, cfg.rma_scratch_pool_max_mb,
                 cfg.rma_scratch_pool_max_mb_set ? 0 : 1,
                 cfg.rma_scratch_anon_thp.c_str(), cfg.rma_scratch_anon_max_mb,
                 cfg.memory_residency.c_str());
    std::fflush(stderr);
  }
}

inline BlockNode* detach_tail_from_list_locked(BlockNode*& head,
                                               size_t& sub_pooled_bytes,
                                               size_t& total_pooled_bytes,
                                               size_t& evictions,
                                               const size_t target_sub_bytes) noexcept {
  BlockNode* evicted = nullptr;
  while (sub_pooled_bytes > target_sub_bytes && head) {
    BlockNode** tail = &head;
    while ((*tail)->next) tail = &(*tail)->next;
    BlockNode* ev = *tail;
    *tail = nullptr;
    sub_pooled_bytes -= ev->size;
    total_pooled_bytes -= ev->size;
    ++evictions;
    ev->next = evicted;
    evicted = ev;
  }
  return evicted;
}

inline BlockNode* detach_large_mismatched_locked(BlockNode*& head,
                                                 size_t& sub_pooled_bytes,
                                                 size_t& total_pooled_bytes,
                                                 size_t& evictions,
                                                 const size_t min_bytes,
                                                 const size_t keep_size) noexcept {
  BlockNode* evicted = nullptr;
  BlockNode** link = &head;
  while (*link) {
    BlockNode* cur = *link;
    if (cur->size >= min_bytes && cur->size != keep_size) {
      *link = cur->next;
      sub_pooled_bytes -= cur->size;
      total_pooled_bytes -= cur->size;
      ++evictions;
      cur->next = evicted;
      evicted = cur;
    } else {
      link = &cur->next;
    }
  }
  return evicted;
}

inline BlockNode* detach_tail_total_locked(PoolState& s, const size_t target_pooled_bytes) noexcept {
  BlockNode* evicted = nullptr;
  auto splice_front = [&](BlockNode* list) {
    while (list) {
      BlockNode* n = list->next;
      list->next = evicted;
      evicted = list;
      list = n;
    }
  };
  // Evict file-backed idle blocks first, then anonymous idle blocks.
  if (s.pooled_bytes > target_pooled_bytes && s.file_pool_head) {
    const size_t excess = s.pooled_bytes - target_pooled_bytes;
    const size_t file_tgt = (s.file_pooled_bytes > excess) ? (s.file_pooled_bytes - excess) : 0;
    splice_front(detach_tail_from_list_locked(
        s.file_pool_head, s.file_pooled_bytes, s.pooled_bytes, s.pool_evictions, file_tgt));
  }
  if (s.pooled_bytes > target_pooled_bytes && s.anon_pool_head) {
    const size_t excess = s.pooled_bytes - target_pooled_bytes;
    const size_t anon_tgt = (s.anon_pooled_bytes > excess) ? (s.anon_pooled_bytes - excess) : 0;
    splice_front(detach_tail_from_list_locked(
        s.anon_pool_head, s.anon_pooled_bytes, s.pooled_bytes, s.pool_evictions, anon_tgt));
  }
  return evicted;
}

inline void munmap_detached_list(PoolState& s, BlockNode* evicted) noexcept {
  if (!evicted) return;
  const bool record_detail = s.stats_detail_seen.load(std::memory_order_relaxed);
  double total_ms = 0.0;
  size_t ncalls = 0;
  while (evicted) {
    BlockNode* ev = evicted;
    evicted = ev->next;
    const double tm0 = record_detail ? PoolState::now_ms() : 0.0;
    if (munmap(ev->base, ev->size) != 0) {
      std::perror("BAGEL_RMA_SCRATCH munmap");
    } else {
      if (ev->is_anon) {
        thread_budget::note_residency_delta(-static_cast<long long>(ev->size));
      }
      if (record_detail) {
        total_ms += PoolState::now_ms() - tm0;
        ++ncalls;
      }
    }
    delete ev;
  }
  if (record_detail && ncalls > 0) {
    std::lock_guard<std::mutex> lock(s.mutex);
    s.detail_munmap_ms += total_ms;
    s.detail_munmap_calls += ncalls;
  }
}

inline size_t compute_effective_pool_max_bytes(const smith_opt::SmithOptConfig& cfg,
                                               const size_t peak_bytes,
                                               const size_t pooled_bytes,
                                               const size_t probe_size,
                                               const bool is_anon,
                                               size_t* avail_out = nullptr) noexcept {
  const size_t configured = smith_opt::mib_to_bytes_clamped(cfg.rma_scratch_pool_max_mb);
  if (cfg.rma_scratch_pool_max_mb_set) {
    if (avail_out) *avail_out = std::numeric_limits<size_t>::max();
    return configured;
  }
  // Zero-syscall fast path whenever keeping/probing small/medium blocks fits within 2 GiB baseline cap.
  if (probe_size < 64ull * 1024 * 1024 &&
      pooled_bytes <= configured && probe_size <= configured && pooled_bytes + probe_size <= configured) {
    if (avail_out) *avail_out = std::numeric_limits<size_t>::max();
    return configured;
  }
  constexpr size_t huge_block_thresh = 256ull * 1024 * 1024;
  constexpr size_t max_auto_cap = 8ull * 1024 * 1024 * 1024;
  constexpr size_t min_free_keep = 4ull * 1024 * 1024 * 1024;

  size_t avail = 0;
  bool tight = false;
  if (cfg.memory_residency != "off") {
    const auto plan = thread_budget::query_residency_plan(
        cfg.rma_scratch_dir, smith_opt::residency_limit_bytes(cfg), /*force_refresh=*/false);
    if (plan.hard_limit_bytes > 0) {
      avail = plan.headroom_bytes;
      tight = plan.tight;
      if (!is_anon && !plan.scratch_is_tmpfs && plan.scratch_total_bytes > 0) {
        const size_t fs_margin = std::min<size_t>(plan.scratch_total_bytes / 10ull, 2ull * 1024 * 1024 * 1024);
        const size_t fs_avail = (plan.scratch_avail_bytes > fs_margin)
            ? (plan.scratch_avail_bytes - fs_margin) : 0;
        avail = std::min<size_t>(avail, fs_avail);
      }
    } else {
      avail = thread_budget::available_extra_worker_bytes(0, configured, is_anon ? std::string() : cfg.rma_scratch_dir);
    }
  } else {
    avail = thread_budget::available_extra_worker_bytes(0, configured, is_anon ? std::string() : cfg.rma_scratch_dir);
  }
  if (avail_out) *avail_out = avail;

  // Under tight RAM residency pressure, immediately release huge (>= 128 MiB) freed tensors
  // back to the OS instead of hoarding idle mappings that could trigger disk spillover.
  if (tight && probe_size >= 128ull * 1024 * 1024) {
    return 0;
  }

  const size_t total_headroom = (avail <= std::numeric_limits<size_t>::max() - pooled_bytes)
      ? (avail + pooled_bytes) : std::numeric_limits<size_t>::max();
  // Cap huge (>= 256 MiB) idle retention to at most one probe block (within max_auto_cap)
  // so iterative same-size reuse stays fast while multi-GB stale windows cannot pile up.
  const size_t working_target = (probe_size >= huge_block_thresh)
      ? std::max<size_t>(configured, std::min<size_t>(max_auto_cap, probe_size))
      : std::max<size_t>(configured, std::min<size_t>(max_auto_cap, peak_bytes / 2));
  const size_t headroom_cap = total_headroom / 3;
  size_t eff = std::min<size_t>(max_auto_cap, std::min<size_t>(working_target, headroom_cap));
  if (!tight && avail >= min_free_keep && eff < configured)
    eff = configured;
  return eff;
}

}  // namespace detail

inline void trim_idle(const size_t target_pooled_bytes = 0) noexcept {
  try {
    auto& s = detail::state();
    detail::BlockNode* evicted = nullptr;
    {
      std::lock_guard<std::mutex> lock(s.mutex);
      evicted = detail::detach_tail_total_locked(s, target_pooled_bytes);
    }
    detail::munmap_detached_list(s, evicted);
  } catch (...) {
  }
}

inline bool try_allocate(const size_t bytes, void*& base_out, const bool allow_anon = false) {
  base_out = nullptr;
  const auto& cfg = smith_opt::active_config();
  if (!cfg.enabled || !cfg.rma_scratch_enabled)
    return false;
  const bool anon_allowed = allow_anon && (cfg.rma_scratch_anon_thp != "off");
  if (!anon_allowed && cfg.rma_scratch_dir.empty())
    return false;
  if (bytes == 0 || bytes < cfg.rma_scratch_min_bytes)
    return false;
  if (static_cast<off_t>(bytes) < 0 || static_cast<size_t>(static_cast<off_t>(bytes)) != bytes)
    throw std::overflow_error("BAGEL_RMA_SCRATCH: window too large");

  auto& s = detail::state();
  const bool pool_on = cfg.rma_scratch_pool;
  const bool detail_on = cfg.rma_scratch_stats_detail;
  if (detail_on) s.stats_detail_seen.store(true, std::memory_order_relaxed);

  // Fast path: reuse an existing pooled BlockNode in a single lock with zero syscalls and zero heap allocation.
  size_t snap_pooled = 0;
  size_t snap_anon_pooled = 0;
  size_t snap_file_pooled = 0;
  size_t snap_peak = 0;
  detail::BlockNode* mismatched_evicted = nullptr;
  if (pool_on) {
    std::lock_guard<std::mutex> lock(s.mutex);
    detail::BlockNode* node = anon_allowed
        ? detail::pop_pooled_list_locked(s.anon_pool_head, s.anon_pooled_bytes, s.pooled_bytes, s.pool_hits, s.anon_hits, bytes)
        : detail::pop_pooled_list_locked(s.file_pool_head, s.file_pooled_bytes, s.pooled_bytes, s.pool_hits, s.file_hits, bytes);
    if (node) {
      detail::register_active_locked(s, node, /*reused=*/true, /*was_spill=*/false, cfg);
      base_out = node->base;
      return true;
    }
    // On a huge (>= 256 MiB) pool miss, immediately evict stale huge idle blocks of different
    // sizes (e.g. 4.186 GB aibj vs 4.352 GB red) before creating a new multi-GB mapping.
    constexpr size_t huge_block_thresh = 256ull * 1024 * 1024;
    if (bytes >= huge_block_thresh && s.pooled_bytes >= huge_block_thresh) {
      auto splice = [&](detail::BlockNode* list) {
        while (list) {
          detail::BlockNode* nxt = list->next;
          list->next = mismatched_evicted;
          mismatched_evicted = list;
          list = nxt;
        }
      };
      splice(detail::detach_large_mismatched_locked(
          s.file_pool_head, s.file_pooled_bytes, s.pooled_bytes, s.pool_evictions, huge_block_thresh, bytes));
      splice(detail::detach_large_mismatched_locked(
          s.anon_pool_head, s.anon_pooled_bytes, s.pooled_bytes, s.pool_evictions, huge_block_thresh, bytes));
    }
    snap_pooled = s.pooled_bytes;
    snap_anon_pooled = s.anon_pooled_bytes;
    snap_file_pooled = s.file_pooled_bytes;
    snap_peak = s.peak_bytes;
  }
  if (mismatched_evicted)
    detail::munmap_detached_list(s, mismatched_evicted);

  // Decide anonymous 2MB THP vs file-backed O_TMPFILE using the process-wide residency planner.
  bool use_anon = false;
  bool was_spill = false;
  if (anon_allowed) {
    const size_t anon_max_bytes = smith_opt::mib_to_bytes_clamped(cfg.rma_scratch_anon_max_mb);
    if (cfg.rma_scratch_anon_thp == "on" && cfg.memory_residency == "off") {
      use_anon = true;
    } else {
      const size_t explicit_res = smith_opt::residency_limit_bytes(cfg);
      const bool force_refresh = (bytes >= 64ull * 1024 * 1024);
      auto plan = thread_budget::query_residency_plan(cfg.rma_scratch_dir, explicit_res, force_refresh);
      const size_t ram_margin = (bytes <= anon_max_bytes)
          ? (1024ull * 1024 * 1024)
          : std::max<size_t>(2ull * 1024 * 1024 * 1024, plan.hard_limit_bytes / 20ull);
      const size_t need = (bytes <= std::numeric_limits<size_t>::max() - ram_margin)
          ? (bytes + ram_margin) : std::numeric_limits<size_t>::max();
      if (plan.hard_limit_bytes == 0 || need <= plan.headroom_bytes) {
        use_anon = true;
      } else {
        // Reclaim idle pooled anonymous blocks first so hot new tensors stay RAM-resident.
        if (pool_on && snap_anon_pooled > 0) {
          detail::BlockNode* drained = nullptr;
          {
            std::lock_guard<std::mutex> lock(s.mutex);
            drained = detail::detach_tail_from_list_locked(
                s.anon_pool_head, s.anon_pooled_bytes, s.pooled_bytes, s.pool_evictions, 0);
            snap_pooled = s.pooled_bytes;
            snap_anon_pooled = s.anon_pooled_bytes;
          }
          if (drained) {
            detail::munmap_detached_list(s, drained);
            plan = thread_budget::query_residency_plan(cfg.rma_scratch_dir, explicit_res, /*force_refresh=*/true);
          }
        }
        if (plan.hard_limit_bytes == 0 || need <= plan.headroom_bytes) {
          use_anon = true;
        } else if (!cfg.rma_scratch_dir.empty() && !plan.scratch_is_tmpfs) {
          // RAM residency limit reached and scratch_dir is disk-backed: spill only this overflow block.
          use_anon = false;
          was_spill = true;
        } else if (!cfg.rma_scratch_dir.empty() && plan.scratch_is_tmpfs) {
          // tmpfs shares RAM anyway: stay anonymous unless > anon_max_bytes and tmpfs explicitly has extra room.
          use_anon = (bytes <= anon_max_bytes) || (bytes <= plan.headroom_bytes) ||
                     (plan.scratch_avail_bytes <= bytes + 1024ull * 1024 * 1024);
          was_spill = !use_anon;
        } else {
          use_anon = true;
        }
      }
    }
  }

  // If residency planner chose file-backed spill, check the file pool before opening a new O_TMPFILE.
  if (!use_anon && anon_allowed && pool_on && snap_file_pooled > 0) {
    std::lock_guard<std::mutex> lock(s.mutex);
    if (detail::BlockNode* node = detail::pop_pooled_list_locked(
            s.file_pool_head, s.file_pooled_bytes, s.pooled_bytes, s.pool_hits, s.file_hits, bytes)) {
      detail::register_active_locked(s, node, /*reused=*/true, /*was_spill=*/false, cfg);
      base_out = node->base;
      return true;
    }
    snap_pooled = s.pooled_bytes;
  }

  // On a large pool miss under auto sizing, proactively trim idle pooled blocks when headroom is tight.
  if (pool_on && !cfg.rma_scratch_pool_max_mb_set && snap_pooled > 0 && bytes >= 64ull * 1024 * 1024) {
    size_t avail = 0;
    const size_t eff_cap = detail::compute_effective_pool_max_bytes(
        cfg, snap_peak, snap_pooled, bytes, use_anon, &avail);
    if (snap_pooled > eff_cap || avail < bytes + 1024ull * 1024 * 1024) {
      const size_t trim_target = (avail < bytes + 1024ull * 1024 * 1024)
          ? ((snap_pooled > bytes) ? std::min<size_t>(eff_cap, snap_pooled - bytes) : 0)
          : eff_cap;
      detail::BlockNode* evicted = nullptr;
      {
        std::lock_guard<std::mutex> lock(s.mutex);
        evicted = detail::detach_tail_total_locked(s, trim_target);
      }
      detail::munmap_detached_list(s, evicted);
    }
  }

  // Allocate tracking node BEFORE creating the mapping so registration cannot fail after mmap (P1-9).
  std::unique_ptr<detail::BlockNode> node(new detail::BlockNode{nullptr, bytes, use_anon, nullptr});

  const double t0 = detail_on ? detail::PoolState::now_ms() : 0.0;
  void* mapped = MAP_FAILED;
  if (use_anon) {
    mapped = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mapped == MAP_FAILED && pool_on) {
      trim_idle(0);
      mapped = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    }
    if (mapped == MAP_FAILED) {
      const int err = errno;
      if (!cfg.rma_scratch_dir.empty() && !thread_budget::is_tmpfs_path(cfg.rma_scratch_dir)) {
        use_anon = false;
        was_spill = true;
        node->is_anon = false;
      } else {
        throw std::runtime_error(std::string("BAGEL_RMA_SCRATCH: anonymous mmap failed: ") + std::strerror(err));
      }
    } else {
#ifdef MADV_HUGEPAGE
      if (bytes >= 2ull * 1024 * 1024) {
        (void)madvise(mapped, bytes, MADV_HUGEPAGE);
      }
#endif
    }
  }

  if (!use_anon) {
    if (cfg.rma_scratch_dir.empty())
      return false;
    detail::ScopedFd fd(open(cfg.rma_scratch_dir.c_str(), O_TMPFILE | O_RDWR | O_CLOEXEC, 0600));
    if (fd.fd < 0)
      throw std::runtime_error(std::string("BAGEL_RMA_SCRATCH: open O_TMPFILE failed in ") +
                               cfg.rma_scratch_dir + ": " + std::strerror(errno));
    int err = 0;
    do { err = posix_fallocate(fd.fd, 0, static_cast<off_t>(bytes)); } while (err == EINTR);
    if (err == ENOSPC && pool_on) {
      // Reclaim all idle pooled mappings and retry once before failing on ENOSPC.
      trim_idle(0);
      do { err = posix_fallocate(fd.fd, 0, static_cast<off_t>(bytes)); } while (err == EINTR);
    }
    if (err)
      throw std::runtime_error(std::string("BAGEL_RMA_SCRATCH: posix_fallocate failed: ") + std::strerror(err));
    mapped = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd.fd, 0);
    err = errno;
    if (mapped == MAP_FAILED)
      throw std::runtime_error(std::string("BAGEL_RMA_SCRATCH: mmap failed: ") + std::strerror(err));
  }

  detail::ScopedMmap mmap_guard(mapped, bytes);
  const double dt = detail_on ? (detail::PoolState::now_ms() - t0) : 0.0;

  {
    std::lock_guard<std::mutex> lock(s.mutex);
    if (detail_on) {
      s.detail_fallocate_mmap_ms += dt;
      ++s.detail_alloc_calls;
    }
    node->base = mmap_guard.release();
    if (use_anon) {
      thread_budget::note_residency_delta(static_cast<long long>(bytes));
    }
    detail::BlockNode* raw = node.release();
    detail::register_active_locked(s, raw, /*reused=*/false, was_spill, cfg);
    base_out = raw->base;
  }
  return true;
}

inline bool release(void* base) noexcept {
  if (!base) return false;
  try {
    auto& s = detail::state();
    detail::BlockNode* item = nullptr;
    size_t snap_pooled = 0;
    size_t snap_peak = 0;
    {
      std::lock_guard<std::mutex> lock(s.mutex);
      detail::BlockNode** link = &s.active_head;
      while (*link && (*link)->base != base) link = &(*link)->next;
      item = *link;
      if (item) {
        *link = item->next;
        item->next = nullptr;
        s.current_bytes -= item->size;
        if (item->is_anon) s.anon_current_bytes -= item->size;
        else s.file_current_bytes -= item->size;
        ++s.frees;
        snap_pooled = s.pooled_bytes;
        snap_peak = s.peak_bytes;
      }
    }
    if (!item) return false;

    const auto& cfg = smith_opt::active_config();
    const bool pool_on = cfg.enabled && cfg.rma_scratch_enabled && cfg.rma_scratch_pool;
    const bool detail_on = cfg.rma_scratch_stats_detail;
    if (detail_on) s.stats_detail_seen.store(true, std::memory_order_relaxed);
    // Compute effective pool limit outside the mutex so kernel/cgroup queries never block other threads.
    const size_t pool_max_bytes = pool_on
        ? detail::compute_effective_pool_max_bytes(cfg, snap_peak, snap_pooled, item->size, item->is_anon)
        : 0;

    bool kept = false;
    detail::BlockNode* evicted = nullptr;
    if (pool_on && item->size <= pool_max_bytes) {
      std::lock_guard<std::mutex> lock(s.mutex);
      if (s.pooled_bytes + item->size > pool_max_bytes) {
        const size_t keep_budget = pool_max_bytes - item->size;
        evicted = detail::detach_tail_total_locked(s, keep_budget);
      }
      if (s.pooled_bytes + item->size <= pool_max_bytes) {
        // Reuse item node directly without heap allocation inside destructor/release (P1-9).
        if (item->is_anon) {
          item->next = s.anon_pool_head;
          s.anon_pool_head = item;
          s.anon_pooled_bytes += item->size;
        } else {
          item->next = s.file_pool_head;
          s.file_pool_head = item;
          s.file_pooled_bytes += item->size;
        }
        s.pooled_bytes += item->size;
        if (s.peak_pooled_bytes < s.pooled_bytes) s.peak_pooled_bytes = s.pooled_bytes;
        if (s.peak_total_mapped_bytes < s.current_bytes + s.pooled_bytes)
          s.peak_total_mapped_bytes = s.current_bytes + s.pooled_bytes;
        kept = true;
      }
    }
    detail::munmap_detached_list(s, evicted);

    if (!kept) {
      item->next = nullptr;
      detail::munmap_detached_list(s, item);
    }
    return true;
  } catch (...) {
    return false;
  }
}

inline size_t live_bytes() noexcept {
  try {
    auto& s = detail::state();
    std::lock_guard<std::mutex> lock(s.mutex);
    return s.current_bytes;
  } catch (...) {
    return 0;
  }
}

inline size_t mapped_bytes() noexcept {
  try {
    auto& s = detail::state();
    std::lock_guard<std::mutex> lock(s.mutex);
    return s.current_bytes + s.pooled_bytes;
  } catch (...) {
    return 0;
  }
}

inline size_t anon_mapped_bytes() noexcept {
  try {
    auto& s = detail::state();
    std::lock_guard<std::mutex> lock(s.mutex);
    return s.anon_current_bytes + s.anon_pooled_bytes;
  } catch (...) {
    return 0;
  }
}

inline size_t file_mapped_bytes() noexcept {
  try {
    auto& s = detail::state();
    std::lock_guard<std::mutex> lock(s.mutex);
    return s.file_current_bytes + s.file_pooled_bytes;
  } catch (...) {
    return 0;
  }
}

inline void report_and_clear() noexcept {
  detail::state().flush_and_report();
}

#else

inline void trim_idle(const size_t = 0) noexcept {}
inline bool try_allocate(const size_t, void*& base_out, const bool = false) {
  base_out = nullptr;
  return false;
}
inline bool release(void*) noexcept { return false; }
inline size_t live_bytes() noexcept { return 0; }
inline size_t mapped_bytes() noexcept { return 0; }
inline size_t anon_mapped_bytes() noexcept { return 0; }
inline size_t file_mapped_bytes() noexcept { return 0; }
inline void report_and_clear() noexcept {}

#endif

}  // namespace rma_scratch
}  // namespace bagel

#endif  // BAGEL_UTIL_PARALLEL_RMA_SCRATCH_POOL_H
