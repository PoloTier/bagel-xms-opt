#ifndef BAGEL_UTIL_PARALLEL_RMA_SCRATCH_POOL_H
#define BAGEL_UTIL_PARALLEL_RMA_SCRATCH_POOL_H

#include <bagel_config.h>
#include <src/smith/smith_opt_config.h>
#include <cerrno>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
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

struct MappingEntry {
  void* base;
  size_t size;
  MappingEntry* next;
};

struct PoolEntry {
  void* base;
  size_t size;
  PoolEntry* next;
};

struct PoolState {
  std::mutex mutex;
  MappingEntry* active_head = nullptr;
  PoolEntry* pool_head = nullptr;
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
  bool stats_detail_seen = false;
  bool summary_printed = false;

  ~PoolState() {
    flush_and_report();
  }

  static double now_ms() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) * 1e3 + static_cast<double>(ts.tv_nsec) * 1e-6;
  }

  void flush_and_report() {
    std::lock_guard<std::mutex> lock(mutex);
    while (pool_head) {
      PoolEntry* e = pool_head;
      pool_head = e->next;
      pooled_bytes -= e->size;
      const double tm0 = stats_detail_seen ? now_ms() : 0.0;
      if (munmap(e->base, e->size) == 0 && stats_detail_seen) {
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
      if (stats_detail_seen) {
        std::fprintf(stderr,
                     "BAGEL_RMA_SCRATCH_DETAIL alloc_calls=%zu fallocate_mmap_ms=%.2f munmap_calls=%zu munmap_ms=%.2f\n",
                     detail_alloc_calls, detail_fallocate_mmap_ms,
                     detail_munmap_calls, detail_munmap_ms);
      }
      std::fflush(stderr);
    }
  }
};

inline PoolState& state() {
  static PoolState s;
  return s;
}

inline void* pop_pooled_locked(PoolState& s, const size_t size) {
  PoolEntry** link = &s.pool_head;
  while (*link) {
    if ((*link)->size == size) {
      PoolEntry* e = *link;
      *link = e->next;
      s.pooled_bytes -= e->size;
      ++s.pool_hits;
      void* base = e->base;
      delete e;
      return base;
    }
    link = &(*link)->next;
  }
  return nullptr;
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
  const size_t pool_max_bytes = cfg.rma_scratch_pool_max_mb * 1024ull * 1024ull;

  void* base = nullptr;
  bool reused = false;
  {
    std::lock_guard<std::mutex> lock(s.mutex);
    if (detail_on) s.stats_detail_seen = true;
    if (pool_on) {
      base = detail::pop_pooled_locked(s, bytes);
      reused = (base != nullptr);
    }
  }

  if (!base) {
    const double t0 = detail_on ? detail::PoolState::now_ms() : 0.0;
    const int fd = open(cfg.rma_scratch_dir.c_str(), O_TMPFILE | O_RDWR | O_CLOEXEC, 0600);
    if (fd < 0)
      throw std::runtime_error(std::string("BAGEL_RMA_SCRATCH: open O_TMPFILE failed in ") +
                               cfg.rma_scratch_dir + ": " + std::strerror(errno));
    int err = 0;
    do { err = posix_fallocate(fd, 0, static_cast<off_t>(bytes)); } while (err == EINTR);
    if (err) {
      close(fd);
      throw std::runtime_error(std::string("BAGEL_RMA_SCRATCH: posix_fallocate failed: ") + std::strerror(err));
    }
    base = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    err = errno;
    close(fd);
    if (base == MAP_FAILED)
      throw std::runtime_error(std::string("BAGEL_RMA_SCRATCH: mmap failed: ") + std::strerror(err));
    if (detail_on) {
      const double dt = detail::PoolState::now_ms() - t0;
      std::lock_guard<std::mutex> lock(s.mutex);
      s.detail_fallocate_mmap_ms += dt;
      ++s.detail_alloc_calls;
    }
  }

  auto* item = new detail::MappingEntry{base, bytes, nullptr};
  {
    std::lock_guard<std::mutex> lock(s.mutex);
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
                   pool_on ? 1 : 0, cfg.rma_scratch_pool_max_mb);
      std::fflush(stderr);
    }
    (void)pool_max_bytes;
  }
  base_out = base;
  return true;
}

inline bool release(void* base) {
  if (!base) return false;
  auto& s = detail::state();
  detail::MappingEntry* item = nullptr;
  {
    std::lock_guard<std::mutex> lock(s.mutex);
    detail::MappingEntry** link = &s.active_head;
    while (*link && (*link)->base != base) link = &(*link)->next;
    item = *link;
    if (item) *link = item->next;
  }
  if (!item) return false;

  const auto& cfg = smith_opt::active_config();
  const bool pool_on = cfg.enabled && cfg.rma_scratch_enabled && cfg.rma_scratch_pool;
  const bool detail_on = cfg.rma_scratch_stats_detail;
  const size_t pool_max_bytes = cfg.rma_scratch_pool_max_mb * 1024ull * 1024ull;

  bool kept = false;
  {
    std::unique_lock<std::mutex> lock(s.mutex);
    if (detail_on) s.stats_detail_seen = true;
    s.current_bytes -= item->size;
    ++s.frees;
    if (pool_on && item->size <= pool_max_bytes) {
      while (s.pooled_bytes + item->size > pool_max_bytes && s.pool_head) {
        detail::PoolEntry** tail = &s.pool_head;
        while ((*tail)->next) tail = &(*tail)->next;
        detail::PoolEntry* ev = *tail;
        *tail = nullptr;
        s.pooled_bytes -= ev->size;
        ++s.pool_evictions;
        void* ebase = ev->base;
        const size_t esize = ev->size;
        delete ev;
        lock.unlock();
        const double tm0 = s.stats_detail_seen ? detail::PoolState::now_ms() : 0.0;
        if (munmap(ebase, esize) != 0)
          std::perror("BAGEL_RMA_SCRATCH munmap");
        lock.lock();
        if (s.stats_detail_seen) {
          s.detail_munmap_ms += detail::PoolState::now_ms() - tm0;
          ++s.detail_munmap_calls;
        }
      }
      if (s.pooled_bytes + item->size <= pool_max_bytes) {
        s.pool_head = new detail::PoolEntry{item->base, item->size, s.pool_head};
        s.pooled_bytes += item->size;
        if (s.peak_pooled_bytes < s.pooled_bytes) s.peak_pooled_bytes = s.pooled_bytes;
        if (s.peak_total_mapped_bytes < s.current_bytes + s.pooled_bytes)
          s.peak_total_mapped_bytes = s.current_bytes + s.pooled_bytes;
        kept = true;
      }
    }
  }

  if (!kept) {
    const double tm0 = s.stats_detail_seen ? detail::PoolState::now_ms() : 0.0;
    if (munmap(item->base, item->size) != 0)
      std::perror("BAGEL_RMA_SCRATCH munmap");
    if (s.stats_detail_seen) {
      const double dtm = detail::PoolState::now_ms() - tm0;
      std::lock_guard<std::mutex> lock(s.mutex);
      s.detail_munmap_ms += dtm;
      ++s.detail_munmap_calls;
    }
  }
  delete item;
  return true;
}

inline void report_and_clear() {
  detail::state().flush_and_report();
}

#else

inline bool try_allocate(const size_t, void*& base_out) {
  base_out = nullptr;
  return false;
}
inline bool release(void*) { return false; }
inline void report_and_clear() {}

#endif

}  // namespace rma_scratch
}  // namespace bagel

#endif  // BAGEL_UTIL_PARALLEL_RMA_SCRATCH_POOL_H
