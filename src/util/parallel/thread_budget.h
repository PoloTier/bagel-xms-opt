//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: thread_budget.h
// Copyright (C) 2026 Quantum Simulation Technologies, Inc.
//
// Two-level OpenMP and thread-local MKL budget helpers for state-parallel execution.
//

#ifndef __SRC_UTIL_PARALLEL_THREAD_BUDGET_H
#define __SRC_UTIL_PARALLEL_THREAD_BUDGET_H

#include <bagel_config.h>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#ifdef __linux__
#include <sys/statvfs.h>
#include <sys/vfs.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef HAVE_MKL_H
#include "mkl_service.h"
#endif
#include <src/util/parallel/resources.h>

namespace bagel {
namespace thread_budget {

namespace detail {
inline int& tls_inner_threads() {
  static thread_local int val = 0;
  return val;
}
inline int& tls_worker_level() {
  static thread_local int val = -1;
  return val;
}
}  // namespace detail

inline int total_threads() {
  if (resources__) {
    const int n = static_cast<int>(resources__->max_num_threads());
    if (n >= 1) return n;
  }
#ifdef _OPENMP
  const int n = omp_get_max_threads();
  return n >= 1 ? n : 1;
#else
  return 1;
#endif
}

// Effective thread budget for an inner OpenMP/BLAS region at the current nesting depth.
// - Outside a ScopedWorkerBudget: total_threads() at level 0, 1 if already inside a parallel region.
// - Inside a ScopedWorkerBudget(k): k at the worker's own active level, 1 if nested deeper.
inline int worker_threads() {
#ifdef _OPENMP
  const int budget = detail::tls_inner_threads();
  const int level = omp_get_active_level();
  if (budget > 0) {
    return (level <= detail::tls_worker_level()) ? budget : 1;
  }
  return (level == 0 && !omp_in_parallel()) ? total_threads() : 1;
#else
  return 1;
#endif
}

// Thread-safe exception capture for OpenMP parallel regions (P1-1).
// Prevents exceptions from escaping parallel regions (which would call std::terminate).
// Usage:
//   ParallelExceptionSlot exc;
//   #pragma omp parallel ...
//   {
//     std::unique_ptr<Worker> worker;
//     exc.run([&]() { worker.reset(new Worker(...)); });
//     #pragma omp for schedule(dynamic, 1)
//     for (int i = 0; i < n; ++i) {
//       if (exc.has_exception() || !worker) continue;
//       exc.run([&]() { ... });
//     }
//   }
//   exc.rethrow_if_any();
class ParallelExceptionSlot {
  std::mutex mu_;
  std::exception_ptr first_;
  std::atomic<bool> failed_{false};
 public:
  ParallelExceptionSlot() = default;
  ParallelExceptionSlot(const ParallelExceptionSlot&) = delete;
  ParallelExceptionSlot& operator=(const ParallelExceptionSlot&) = delete;

  bool has_exception() const noexcept {
    return failed_.load(std::memory_order_acquire);
  }

  void capture_current() noexcept {
    std::exception_ptr cur = std::current_exception();
    if (!cur) return;
    try {
      std::lock_guard<std::mutex> lock(mu_);
      if (!first_) {
        first_ = std::move(cur);
        failed_.store(true, std::memory_order_release);
      }
    } catch (...) {
      failed_.store(true, std::memory_order_release);
    }
  }

  template <typename Fn>
  bool run(Fn&& fn) noexcept {
    if (has_exception()) return false;
    try {
      fn();
      return true;
    } catch (...) {
      capture_current();
      return false;
    }
  }

  void rethrow_if_any() const {
    if (first_) std::rethrow_exception(first_);
  }
};

struct MemorySnapshot {
  size_t job_limit_bytes = 0;   // min(cgroup memory limit, host MemTotal)
  size_t live_bytes = 0;        // current process RSS (or cgroup non-reclaimable usage)
  size_t available_bytes = 0;   // estimated RAM headroom before safety margin
  size_t scratch_total_bytes = 0;
  size_t scratch_avail_bytes = 0;
};

namespace detail {

inline bool read_u64_file(const std::string& path, size_t& out) noexcept {
  try {
    std::ifstream ifs(path);
    if (!ifs) return false;
    std::string tok;
    if (!(ifs >> tok)) return false;
    if (tok == "max" || tok == "unlimited") return false;
    char* endp = nullptr;
    const unsigned long long v = std::strtoull(tok.c_str(), &endp, 10);
    if (endp == tok.c_str() || (endp && *endp != '\0')) return false;
    out = static_cast<size_t>(v);
    return true;
  } catch (...) {
    return false;
  }
}

inline bool read_kb_field(const std::string& path, const char* key, size_t& bytes_out) noexcept {
  try {
    std::ifstream ifs(path);
    if (!ifs) return false;
    const size_t key_len = std::char_traits<char>::length(key);
    std::string line;
    while (std::getline(ifs, line)) {
      if (line.size() >= key_len && line.compare(0, key_len, key) == 0) {
        const char* p = line.c_str() + key_len;
        while (*p && (std::isspace(static_cast<unsigned char>(*p)) || *p == ':')) ++p;
        char* endp = nullptr;
        const unsigned long long kb = std::strtoull(p, &endp, 10);
        if (endp == p) return false;
        constexpr unsigned long long max_kb = std::numeric_limits<size_t>::max() / 1024ull;
        bytes_out = (kb >= max_kb) ? std::numeric_limits<size_t>::max() : static_cast<size_t>(kb * 1024ull);
        return true;
      }
    }
    return false;
  } catch (...) {
    return false;
  }
}

inline bool read_key_bytes_file(const std::string& path, const char* key, size_t& out) noexcept {
  try {
    std::ifstream ifs(path);
    if (!ifs) return false;
    std::string k;
    unsigned long long v = 0;
    while (ifs >> k >> v) {
      if (k == key) {
        out = static_cast<size_t>(v);
        return true;
      }
    }
    return false;
  } catch (...) {
    return false;
  }
}

}  // namespace detail

// Introspect Linux cgroup v1/v2 memory limits, /proc/meminfo, /proc/self/status,
// and optional scratch filesystem free space (pure kernel files, zero env vars).
inline MemorySnapshot query_memory_snapshot(const std::string& scratch_dir = std::string()) noexcept {
  MemorySnapshot snap;
#ifdef __linux__
  try {
    size_t mem_total = 0;
    size_t mem_avail = 0;
    detail::read_kb_field("/proc/meminfo", "MemTotal:", mem_total);
    if (!detail::read_kb_field("/proc/meminfo", "MemAvailable:", mem_avail)) {
      detail::read_kb_field("/proc/meminfo", "MemFree:", mem_avail);
    }
    size_t vm_rss = 0;
    detail::read_kb_field("/proc/self/status", "VmRSS:", vm_rss);

    size_t cg_limit = 0;
    size_t cg_nonreclaim = 0;
    bool have_cg_limit = false;
    {
      std::ifstream cg("/proc/self/cgroup");
      std::string line;
      while (cg && std::getline(cg, line)) {
        const size_t c1 = line.find(':');
        if (c1 == std::string::npos) continue;
        const size_t c2 = line.find(':', c1 + 1);
        if (c2 == std::string::npos) continue;
        const std::string ctrls = line.substr(c1 + 1, c2 - c1 - 1);
        std::string rel = line.substr(c2 + 1);
        if (rel.empty()) rel = "/";
        if (rel[0] != '/') rel.insert(rel.begin(), '/');

        if (ctrls.empty()) {
          // cgroup v2 unified hierarchy: walk from leaf up to root for minimum finite memory.max
          std::string cur = rel;
          while (true) {
            const std::string base = (cur == "/") ? "/sys/fs/cgroup" : ("/sys/fs/cgroup" + cur);
            size_t lim = 0;
            if (detail::read_u64_file(base + "/memory.max", lim) && lim > 0) {
              if (!have_cg_limit || lim < cg_limit) {
                cg_limit = lim;
                have_cg_limit = true;
              }
            }
            if (cur == "/" || cur.empty()) break;
            const size_t slash = cur.find_last_of('/');
            cur = (slash == 0 || slash == std::string::npos) ? "/" : cur.substr(0, slash);
          }
          const std::string leaf = (rel == "/") ? "/sys/fs/cgroup" : ("/sys/fs/cgroup" + rel);
          size_t anon = 0, shmem = 0, cur_bytes = 0;
          const bool has_anon = detail::read_key_bytes_file(leaf + "/memory.stat", "anon", anon);
          const bool has_shmem = detail::read_key_bytes_file(leaf + "/memory.stat", "shmem", shmem);
          if (has_anon || has_shmem) {
            cg_nonreclaim = anon + shmem;
          } else if (detail::read_u64_file(leaf + "/memory.current", cur_bytes)) {
            cg_nonreclaim = cur_bytes;
          }
        } else {
          // cgroup v1: check if "memory" is among comma-separated controllers
          bool is_mem = false;
          size_t pos = 0;
          while (pos < ctrls.size()) {
            const size_t comma = ctrls.find(',', pos);
            const std::string tok = (comma == std::string::npos)
                ? ctrls.substr(pos) : ctrls.substr(pos, comma - pos);
            if (tok == "memory") { is_mem = true; break; }
            if (comma == std::string::npos) break;
            pos = comma + 1;
          }
          if (is_mem) {
            std::string cur = rel;
            while (true) {
              const std::string base = (cur == "/") ? "/sys/fs/cgroup/memory" : ("/sys/fs/cgroup/memory" + cur);
              size_t lim = 0;
              if (detail::read_u64_file(base + "/memory.limit_in_bytes", lim) &&
                  lim > 0 && lim < (1ull << 60)) {
                if (!have_cg_limit || lim < cg_limit) {
                  cg_limit = lim;
                  have_cg_limit = true;
                }
              }
              if (cur == "/" || cur.empty()) break;
              const size_t slash = cur.find_last_of('/');
              cur = (slash == 0 || slash == std::string::npos) ? "/" : cur.substr(0, slash);
            }
            const std::string leaf = (rel == "/") ? "/sys/fs/cgroup/memory" : ("/sys/fs/cgroup/memory" + rel);
            size_t rss_v1 = 0, shmem_v1 = 0, usage_v1 = 0;
            const bool has_rss = detail::read_key_bytes_file(leaf + "/memory.stat", "total_rss", rss_v1) ||
                                 detail::read_key_bytes_file(leaf + "/memory.stat", "rss", rss_v1);
            const bool has_sh = detail::read_key_bytes_file(leaf + "/memory.stat", "total_shmem", shmem_v1) ||
                                detail::read_key_bytes_file(leaf + "/memory.stat", "shmem", shmem_v1);
            if (has_rss || has_sh) {
              cg_nonreclaim = rss_v1 + shmem_v1;
            } else if (detail::read_u64_file(leaf + "/memory.usage_in_bytes", usage_v1)) {
              cg_nonreclaim = usage_v1;
            }
          }
        }
      }
    }

    if (mem_total > 0) {
      const bool cg_active = have_cg_limit && cg_limit < mem_total;
      snap.job_limit_bytes = cg_active ? cg_limit : mem_total;
      snap.live_bytes = cg_active ? std::max(vm_rss, cg_nonreclaim) : vm_rss;
      size_t avail = mem_avail;
      if (cg_active) {
        const size_t cg_avail = (cg_limit > snap.live_bytes) ? (cg_limit - snap.live_bytes) : 0;
        avail = (avail > 0) ? std::min(avail, cg_avail) : cg_avail;
      }
      snap.available_bytes = avail;
    }

    if (!scratch_dir.empty()) {
      struct statvfs st;
      if (statvfs(scratch_dir.c_str(), &st) == 0 && st.f_frsize > 0) {
        const size_t fr = static_cast<size_t>(st.f_frsize);
        snap.scratch_total_bytes = static_cast<size_t>(st.f_blocks) * fr;
        snap.scratch_avail_bytes = static_cast<size_t>(st.f_bavail) * fr;
      }
    }
  } catch (...) {
    snap = MemorySnapshot{};
  }
#else
  (void)scratch_dir;
#endif
  return snap;
}

// Compute safe extra-worker memory headroom:
//   B_available = available - safety - reserved_bytes
// where safety reserves max(20% of job_limit, min(50% of job_limit, 2 GiB)).
// If scratch_dir is provided (for RMA-window phases using tmpfs scratch), also
// caps against free scratch space minus a 10% (up to 2 GiB) scratch safety margin.
// Falls back to fallback_bytes if kernel memory introspection is unavailable.
inline size_t available_extra_worker_bytes(
    const size_t reserved_bytes,
    const size_t fallback_bytes,
    const std::string& scratch_dir = std::string()) noexcept {
  const MemorySnapshot snap = query_memory_snapshot(scratch_dir);
  if (snap.job_limit_bytes == 0) {
    return fallback_bytes;
  }
  const size_t two_gib = 2ull * 1024ull * 1024ull * 1024ull;
  const size_t ram_safety = std::max<size_t>(
      snap.job_limit_bytes / 5,
      std::min<size_t>(snap.job_limit_bytes / 2, two_gib));
  const size_t ram_need = (reserved_bytes > std::numeric_limits<size_t>::max() - ram_safety)
      ? std::numeric_limits<size_t>::max()
      : (ram_safety + reserved_bytes);
  size_t headroom = (snap.available_bytes > ram_need) ? (snap.available_bytes - ram_need) : 0;

  if (!scratch_dir.empty() && snap.scratch_total_bytes > 0) {
    const size_t shm_safety = std::min<size_t>(snap.scratch_total_bytes / 10, two_gib);
    const size_t shm_need = (reserved_bytes > std::numeric_limits<size_t>::max() - shm_safety)
        ? std::numeric_limits<size_t>::max()
        : (shm_safety + reserved_bytes);
    const size_t shm_headroom = (snap.scratch_avail_bytes > shm_need)
        ? (snap.scratch_avail_bytes - shm_need)
        : 0;
    headroom = std::min(headroom, shm_headroom);
  }
  return headroom;
}

// Lightweight CLOCK_MONOTONIC helper for exclusive wall-time stage accounting.
inline double monotonic_now_sec() noexcept {
#ifdef __linux__
  struct timespec ts;
  if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1.0e-9;
  }
#endif
  return 0.0;
}

inline bool is_tmpfs_path(const std::string& dir) noexcept {
#ifdef __linux__
  if (dir.empty()) return false;
  struct statfs sfs;
  if (statfs(dir.c_str(), &sfs) == 0) {
    const unsigned long long ftype = static_cast<unsigned long long>(sfs.f_type);
    // TMPFS_MAGIC = 0x01021994, RAMFS_MAGIC = 0x858458f6
    return (ftype == 0x01021994ull) || (ftype == 0x858458f6ull);
  }
#else
  (void)dir;
#endif
  return false;
}

// Process-wide hard memory-residency snapshot shared across RMA scratch pool,
// PT2 state scheduling, Krylov subspace sizing, and derivative caches.
struct ResidencyPlan {
  size_t job_limit_bytes = 0;        // min(cgroup memory limit, host MemTotal)
  size_t hard_limit_bytes = 0;       // safe RAM residency ceiling (job_limit - safety reserve)
  size_t current_rss_bytes = 0;      // current process/cgroup resident memory
  size_t headroom_bytes = 0;         // safe remaining RAM before hitting hard_limit_bytes
  size_t scratch_total_bytes = 0;
  size_t scratch_avail_bytes = 0;
  bool scratch_is_tmpfs = false;     // true when scratch_dir is RAM-backed tmpfs/ramfs
  bool tight = false;                // true when headroom < 15% of hard_limit_bytes
};

namespace detail {

struct ResidencyCache {
  std::mutex mu;
  double last_ts = -1.0;
  std::string last_dir;
  MemorySnapshot last_snap;
  bool last_is_tmpfs = false;
  std::atomic<long long> pending_delta{0};
};

inline ResidencyCache& residency_cache() {
  static ResidencyCache c;
  return c;
}

}  // namespace detail

// Track incremental anonymous/heap residency changes between throttled kernel refreshes.
inline void note_residency_delta(const long long delta_bytes) noexcept {
  if (delta_bytes == 0) return;
  detail::residency_cache().pending_delta.fetch_add(delta_bytes, std::memory_order_relaxed);
}

inline ResidencyPlan query_residency_plan(
    const std::string& scratch_dir = std::string(),
    const size_t explicit_limit_bytes = 0,
    const bool force_refresh = false) noexcept {
  ResidencyPlan plan;
  try {
    auto& cache = detail::residency_cache();
    MemorySnapshot snap;
    bool is_tmpfs = false;
    long long delta = 0;
    const double now = monotonic_now_sec();
    {
      std::lock_guard<std::mutex> lock(cache.mu);
      const bool stale = force_refresh || (cache.last_ts < 0.0) ||
                         (cache.last_dir != scratch_dir) ||
                         ((now - cache.last_ts) >= 0.025);
      if (stale) {
        cache.last_snap = query_memory_snapshot(scratch_dir);
        cache.last_is_tmpfs = is_tmpfs_path(scratch_dir);
        cache.last_dir = scratch_dir;
        cache.last_ts = now;
        cache.pending_delta.store(0, std::memory_order_relaxed);
      } else {
        delta = cache.pending_delta.load(std::memory_order_relaxed);
      }
      snap = cache.last_snap;
      is_tmpfs = cache.last_is_tmpfs;
    }

    plan.job_limit_bytes = snap.job_limit_bytes;
    plan.scratch_total_bytes = snap.scratch_total_bytes;
    plan.scratch_avail_bytes = snap.scratch_avail_bytes;
    plan.scratch_is_tmpfs = is_tmpfs;

    size_t rss = snap.live_bytes;
    if (delta > 0) {
      const size_t d = static_cast<size_t>(delta);
      rss = (rss <= std::numeric_limits<size_t>::max() - d)
          ? (rss + d) : std::numeric_limits<size_t>::max();
    } else if (delta < 0) {
      const size_t d = static_cast<size_t>(-delta);
      rss = (rss > d) ? (rss - d) : 0;
    }
    plan.current_rss_bytes = rss;

    if (snap.job_limit_bytes > 0) {
      const size_t two_gib = 2ull * 1024ull * 1024ull * 1024ull;
      // Reserve max(18% of job_limit, min(50% of job_limit, 2 GiB)) so OOM killer and OS page cache stay safe.
      const size_t safety = std::max<size_t>(
          (snap.job_limit_bytes / 100ull) * 18ull,
          std::min<size_t>(snap.job_limit_bytes / 2ull, two_gib));
      size_t auto_hard = (snap.job_limit_bytes > safety) ? (snap.job_limit_bytes - safety) : 0;
      if (explicit_limit_bytes > 0) {
        const size_t max_safe = (snap.job_limit_bytes / 10ull) * 9ull;
        plan.hard_limit_bytes = std::min<size_t>(explicit_limit_bytes, max_safe);
      } else {
        plan.hard_limit_bytes = auto_hard;
      }

      size_t by_hard = (plan.hard_limit_bytes > rss) ? (plan.hard_limit_bytes - rss) : 0;
      size_t avail_adj = snap.available_bytes;
      if (delta > 0) {
        const size_t d = static_cast<size_t>(delta);
        avail_adj = (avail_adj > d) ? (avail_adj - d) : 0;
      }
      const size_t avail_safety = std::max<size_t>(
          (snap.job_limit_bytes / 100ull) * 12ull,
          std::min<size_t>(snap.job_limit_bytes / 2ull, two_gib));
      size_t by_avail = (avail_adj > avail_safety) ? (avail_adj - avail_safety) : 0;
      plan.headroom_bytes = std::min<size_t>(by_hard, by_avail);
      plan.tight = (plan.hard_limit_bytes > 0) &&
                   (plan.headroom_bytes < (plan.hard_limit_bytes / 100ull) * 15ull);
    } else if (explicit_limit_bytes > 0) {
      plan.hard_limit_bytes = explicit_limit_bytes;
      plan.headroom_bytes = (explicit_limit_bytes > rss) ? (explicit_limit_bytes - rss) : 0;
      plan.tight = (plan.headroom_bytes < (explicit_limit_bytes / 100ull) * 15ull);
    }
  } catch (...) {
    plan = ResidencyPlan{};
  }
  return plan;
}

struct StateSchedule {
  int outer_teams = 1;
  int inner_threads = 1;
};

// Choose (outer_teams, inner_threads) such that:
//   outer_teams <= n_jobs
//   outer_teams * inner_threads <= total_p
//   (outer_teams - 1) * worker_bytes <= budget_bytes (memory cap for extra workers)
// Semantics of budget_bytes (P1-2):
//   - budget_bytes == 0 with worker_bytes > 0 permits ZERO extra workers (mem_cap = 1).
//   - Explicit req_teams is ALWAYS bounded by mem_cap so memory caps cannot be bypassed.
inline StateSchedule choose_state_schedule(
    const int n_jobs,
    const int total_p,
    const size_t worker_bytes,
    const size_t budget_bytes,
    const int req_teams = 0,
    const int req_inner = 0) {
  StateSchedule out;
  const int P = std::max(1, total_p);
  if (n_jobs <= 1 || P <= 1) {
    out.outer_teams = 1;
    out.inner_threads = (req_inner > 0) ? std::min(P, req_inner) : P;
    return out;
  }
  int mem_cap = n_jobs;
  if (worker_bytes > 0) {
    const size_t extra = budget_bytes / worker_bytes;
    const size_t max_teams = (extra >= static_cast<size_t>(n_jobs))
        ? static_cast<size_t>(n_jobs)
        : (1 + extra);
    mem_cap = static_cast<int>(std::min<size_t>(static_cast<size_t>(n_jobs), max_teams));
    if (mem_cap < 1) mem_cap = 1;
  }
  int teams = (req_teams > 0) ? std::min({req_teams, n_jobs, P, mem_cap})
                              : std::min({n_jobs, P, mem_cap});
  if (teams < 1) teams = 1;
  int inner = (req_inner > 0) ? std::min(P, req_inner) : std::max(1, P / teams);
  if (teams * inner > P) {
    inner = std::max(1, P / teams);
  }
  out.outer_teams = teams;
  out.inner_threads = inner;
  return out;
}

class ScopedMklLocalThreads {
#ifdef HAVE_MKL_H
  int prev_ = 0;
  bool active_ = false;
#endif
 public:
  explicit ScopedMklLocalThreads(const int nthreads) {
#ifdef HAVE_MKL_H
    if (nthreads >= 1) {
      prev_ = mkl_set_num_threads_local(nthreads);
      active_ = true;
    }
#else
    (void)nthreads;
#endif
  }
  ~ScopedMklLocalThreads() {
#ifdef HAVE_MKL_H
    if (active_) {
      mkl_set_num_threads_local(prev_);
    }
#endif
  }
  ScopedMklLocalThreads(const ScopedMklLocalThreads&) = delete;
  ScopedMklLocalThreads& operator=(const ScopedMklLocalThreads&) = delete;
};

class ScopedNestedBudget {
#ifdef _OPENMP
  int prev_levels_ = 1;
  int prev_dynamic_ = 0;
  bool active_ = false;
#endif
 public:
  ScopedNestedBudget(const int outer_teams, const int inner_threads) {
#ifdef _OPENMP
    if (outer_teams > 1 && inner_threads > 1) {
      prev_levels_ = omp_get_max_active_levels();
      prev_dynamic_ = omp_get_dynamic();
      omp_set_dynamic(0);
      if (prev_levels_ < 2)
        omp_set_max_active_levels(2);
      active_ = true;
    }
#else
    (void)outer_teams;
    (void)inner_threads;
#endif
  }
  ~ScopedNestedBudget() {
#ifdef _OPENMP
    if (active_) {
      omp_set_max_active_levels(prev_levels_);
      omp_set_dynamic(prev_dynamic_);
    }
#endif
  }
  ScopedNestedBudget(const ScopedNestedBudget&) = delete;
  ScopedNestedBudget& operator=(const ScopedNestedBudget&) = delete;
};

class ScopedWorkerBudget {
  int prev_inner_ = 0;
  int prev_level_ = -1;
  ScopedMklLocalThreads mkl_guard_;
 public:
  explicit ScopedWorkerBudget(const int inner_threads)
      : prev_inner_(detail::tls_inner_threads()),
        prev_level_(detail::tls_worker_level()),
        mkl_guard_(std::max(1, inner_threads)) {
    detail::tls_inner_threads() = std::max(1, inner_threads);
#ifdef _OPENMP
    detail::tls_worker_level() = omp_get_active_level();
#else
    detail::tls_worker_level() = 0;
#endif
  }
  ~ScopedWorkerBudget() {
    detail::tls_inner_threads() = prev_inner_;
    detail::tls_worker_level() = prev_level_;
  }
  ScopedWorkerBudget(const ScopedWorkerBudget&) = delete;
  ScopedWorkerBudget& operator=(const ScopedWorkerBudget&) = delete;
};

}  // namespace thread_budget
}  // namespace bagel

#endif  // __SRC_UTIL_PARALLEL_THREAD_BUDGET_H
