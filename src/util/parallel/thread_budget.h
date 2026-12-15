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
#include <cstddef>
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

struct StateSchedule {
  int outer_teams = 1;
  int inner_threads = 1;
};

// Choose (outer_teams, inner_threads) such that:
//   outer_teams <= n_jobs
//   outer_teams * inner_threads <= total_p
//   (outer_teams - 1) * worker_bytes <= budget_bytes (memory cap for extra workers)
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
  if (worker_bytes > 0 && budget_bytes > 0) {
    const size_t extra = budget_bytes / worker_bytes;
    mem_cap = static_cast<int>(std::min<size_t>(static_cast<size_t>(n_jobs), 1 + extra));
    if (mem_cap < 1) mem_cap = 1;
  }
  int teams = (req_teams > 0) ? std::min({req_teams, n_jobs, P}) : std::min({n_jobs, P, mem_cap});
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
