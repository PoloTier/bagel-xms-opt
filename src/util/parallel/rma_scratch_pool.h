#ifndef BAGEL_UTIL_PARALLEL_RMA_SCRATCH_POOL_H
#define BAGEL_UTIL_PARALLEL_RMA_SCRATCH_POOL_H

#include <bagel_config.h>
#include <src/smith/smith_opt_config.h>
#include <atomic>
#include <cerrno>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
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

// Unified node used for both active_head and pool_head so release() can move
// an active mapping into the pool with zero dynamic allocation (P1-9).
struct BlockNode {
  void* base;
  size_t size;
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
  BlockNode* pool_head = nullptr;
  size_t current_bytes = 0;
  size_t peak_bytes = 0;
  size_t allocations = 0;
  size_t frees = 0;
  size_t pooled_bytes = 0;
  size_t peak_pooled_bytes = 0;
  size_t peak_total_mapped_bytes = 0;
  size_t pool_hits = 0;
  size_t pool_evictions = 0;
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

  void flush_and_report() noexcept {
    try {
      std::lock_guard<std::mutex> lock(mutex);
      const bool record_detail = stats_detail_seen.load(std::memory_order_relaxed);
      while (pool_head) {
        BlockNode* e = pool_head;
        pool_head = e->next;
        pooled_bytes -= e->size;
        const double tm0 = record_detail ? now_ms() : 0.0;
        if (munmap(e->base, e->size) == 0 && record_detail) {
          detail_munmap_ms += now_ms() - tm0;
          ++detail_munmap_calls;
        }
        delete e;
      }
      if (!summary_printed && (allocations || pool_hits)) {
        summary_printed = true;
        std::fprintf(stderr,
                     "BAGEL_RMA_SCRATCH totals allocations=%zu frees=%zu pool_hits=%zu pool_evictions=%zu "
                     "peak_bytes=%zu peak_pooled_bytes=%zu peak_total_mapped_bytes=%zu live_bytes=%zu\n",
                     allocations, frees, pool_hits, pool_evictions,
                     peak_bytes, peak_pooled_bytes, peak_total_mapped_bytes, current_bytes);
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

inline BlockNode* pop_pooled_locked(PoolState& s, const size_t size) noexcept {
  BlockNode** link = &s.pool_head;
  while (*link) {
    if ((*link)->size == size) {
      BlockNode* e = *link;
      *link = e->next;
      e->next = nullptr;
      s.pooled_bytes -= e->size;
      ++s.pool_hits;
      return e;
    }
    link = &(*link)->next;
  }
  return nullptr;
}

inline void register_active_locked(PoolState& s,
                                   BlockNode* item,
                                   const bool reused,
                                   const smith_opt::SmithOptConfig& cfg) noexcept {
  item->next = s.active_head;
  s.active_head = item;
  s.current_bytes += item->size;
  if (s.peak_bytes < s.current_bytes) s.peak_bytes = s.current_bytes;
  if (s.peak_total_mapped_bytes < s.current_bytes + s.pooled_bytes)
    s.peak_total_mapped_bytes = s.current_bytes + s.pooled_bytes;
  if (!reused) ++s.allocations;
  s.summary_printed = false;
  if (s.allocations + s.pool_hits == 1) {
    std::fprintf(stderr, "BAGEL_RMA_SCRATCH active minimum_bytes=%zu directory=%s pool=%d pool_max_mb=%zu\n",
                 cfg.rma_scratch_min_bytes, cfg.rma_scratch_dir.c_str(),
                 cfg.rma_scratch_pool ? 1 : 0, cfg.rma_scratch_pool_max_mb);
    std::fflush(stderr);
  }
}

}  // namespace detail

inline bool try_allocate(const size_t bytes, void*& base_out) {
  base_out = nullptr;
  const auto& cfg = smith_opt::active_config();
  if (!cfg.enabled || !cfg.rma_scratch_enabled || cfg.rma_scratch_dir.empty())
    return false;
  if (bytes == 0 || bytes < cfg.rma_scratch_min_bytes)
    return false;
  if (static_cast<off_t>(bytes) < 0 || static_cast<size_t>(static_cast<off_t>(bytes)) != bytes)
    throw std::overflow_error("BAGEL_RMA_SCRATCH: window too large");

  auto& s = detail::state();
  const bool pool_on = cfg.rma_scratch_pool;
  const bool detail_on = cfg.rma_scratch_stats_detail;
  if (detail_on) s.stats_detail_seen.store(true, std::memory_order_relaxed);

  // Fast path: reuse an existing pooled BlockNode in a single lock with zero heap allocation.
  if (pool_on) {
    std::lock_guard<std::mutex> lock(s.mutex);
    if (detail::BlockNode* node = detail::pop_pooled_locked(s, bytes)) {
      detail::register_active_locked(s, node, /*reused=*/true, cfg);
      base_out = node->base;
      return true;
    }
  }

  // Allocate tracking node BEFORE creating the mapping so registration cannot fail after mmap (P1-9).
  std::unique_ptr<detail::BlockNode> node(new detail::BlockNode{nullptr, bytes, nullptr});

  const double t0 = detail_on ? detail::PoolState::now_ms() : 0.0;
  detail::ScopedFd fd(open(cfg.rma_scratch_dir.c_str(), O_TMPFILE | O_RDWR | O_CLOEXEC, 0600));
  if (fd.fd < 0)
    throw std::runtime_error(std::string("BAGEL_RMA_SCRATCH: open O_TMPFILE failed in ") +
                             cfg.rma_scratch_dir + ": " + std::strerror(errno));
  int err = 0;
  do { err = posix_fallocate(fd.fd, 0, static_cast<off_t>(bytes)); } while (err == EINTR);
  if (err)
    throw std::runtime_error(std::string("BAGEL_RMA_SCRATCH: posix_fallocate failed: ") + std::strerror(err));
  void* mapped = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd.fd, 0);
  err = errno;
  if (mapped == MAP_FAILED)
    throw std::runtime_error(std::string("BAGEL_RMA_SCRATCH: mmap failed: ") + std::strerror(err));
  detail::ScopedMmap mmap_guard(mapped, bytes);
  const double dt = detail_on ? (detail::PoolState::now_ms() - t0) : 0.0;

  {
    std::lock_guard<std::mutex> lock(s.mutex);
    if (detail_on) {
      s.detail_fallocate_mmap_ms += dt;
      ++s.detail_alloc_calls;
    }
    node->base = mmap_guard.release();
    detail::BlockNode* raw = node.release();
    detail::register_active_locked(s, raw, /*reused=*/false, cfg);
    base_out = raw->base;
  }
  return true;
}

inline bool release(void* base) noexcept {
  if (!base) return false;
  try {
    auto& s = detail::state();
    detail::BlockNode* item = nullptr;
    {
      std::lock_guard<std::mutex> lock(s.mutex);
      detail::BlockNode** link = &s.active_head;
      while (*link && (*link)->base != base) link = &(*link)->next;
      item = *link;
      if (item) {
        *link = item->next;
        item->next = nullptr;
      }
    }
    if (!item) return false;

    const auto& cfg = smith_opt::active_config();
    const bool pool_on = cfg.enabled && cfg.rma_scratch_enabled && cfg.rma_scratch_pool;
    const bool detail_on = cfg.rma_scratch_stats_detail;
    if (detail_on) s.stats_detail_seen.store(true, std::memory_order_relaxed);
    const size_t pool_max_bytes = smith_opt::mib_to_bytes_clamped(cfg.rma_scratch_pool_max_mb);

    bool kept = false;
    {
      std::unique_lock<std::mutex> lock(s.mutex);
      s.current_bytes -= item->size;
      ++s.frees;
      if (pool_on && item->size <= pool_max_bytes) {
        while (s.pooled_bytes + item->size > pool_max_bytes && s.pool_head) {
          detail::BlockNode** tail = &s.pool_head;
          while ((*tail)->next) tail = &(*tail)->next;
          detail::BlockNode* ev = *tail;
          *tail = nullptr;
          s.pooled_bytes -= ev->size;
          ++s.pool_evictions;
          void* ebase = ev->base;
          const size_t esize = ev->size;
          delete ev;
          const bool record_detail = s.stats_detail_seen.load(std::memory_order_relaxed);
          lock.unlock();
          const double tm0 = record_detail ? detail::PoolState::now_ms() : 0.0;
          if (munmap(ebase, esize) != 0)
            std::perror("BAGEL_RMA_SCRATCH munmap");
          const double dtm = record_detail ? (detail::PoolState::now_ms() - tm0) : 0.0;
          lock.lock();
          if (record_detail) {
            s.detail_munmap_ms += dtm;
            ++s.detail_munmap_calls;
          }
        }
        if (s.pooled_bytes + item->size <= pool_max_bytes) {
          // Reuse item node directly without heap allocation inside destructor/release (P1-9).
          item->next = s.pool_head;
          s.pool_head = item;
          s.pooled_bytes += item->size;
          if (s.peak_pooled_bytes < s.pooled_bytes) s.peak_pooled_bytes = s.pooled_bytes;
          if (s.peak_total_mapped_bytes < s.current_bytes + s.pooled_bytes)
            s.peak_total_mapped_bytes = s.current_bytes + s.pooled_bytes;
          kept = true;
        }
      }
    }

    if (!kept) {
      const bool record_detail = s.stats_detail_seen.load(std::memory_order_relaxed);
      const double tm0 = record_detail ? detail::PoolState::now_ms() : 0.0;
      if (munmap(item->base, item->size) != 0)
        std::perror("BAGEL_RMA_SCRATCH munmap");
      if (record_detail) {
        const double dtm = detail::PoolState::now_ms() - tm0;
        std::lock_guard<std::mutex> lock(s.mutex);
        s.detail_munmap_ms += dtm;
        ++s.detail_munmap_calls;
      }
      delete item;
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

inline void report_and_clear() noexcept {
  detail::state().flush_and_report();
}

#else

inline bool try_allocate(const size_t, void*& base_out) {
  base_out = nullptr;
  return false;
}
inline bool release(void*) noexcept { return false; }
inline size_t live_bytes() noexcept { return 0; }
inline size_t mapped_bytes() noexcept { return 0; }
inline void report_and_clear() noexcept {}

#endif

}  // namespace rma_scratch
}  // namespace bagel

#endif  // BAGEL_UTIL_PARALLEL_RMA_SCRATCH_POOL_H
