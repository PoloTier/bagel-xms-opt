//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: task_exec.h
// Copyright (C) 2026 Quantum Simulation Technologies, Inc.
//
// Author: Toru Shiozaki <shiozaki@qsimulate.com>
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

#ifndef __SRC_SMITH_CASPT2_TASK_EXEC_H
#define __SRC_SMITH_CASPT2_TASK_EXEC_H

#include <bagel_config.h>
#ifdef COMPILE_SMITH

#include <vector>
#include <memory>
#include <thread>
#include <atomic>
#include <cstdlib>
#include <string>
#ifdef HAVE_MKL_H
  #include "mkl_service.h"
#endif
#include <src/util/parallel/resources.h>
#include <src/util/parallel/thread_budget.h>
#include <src/smith/smith_opt_config.h>

namespace bagel {
namespace SMITH {

inline bool use_openmp_task_executor() {
#ifdef _OPENMP
  return ::bagel::smith_opt::active_config().smith_executor != "std";
#else
  return false;
#endif
}

// Run a task's subtasks over the shared-memory thread pool.
// Each subtask computes into its own local buffer and reads read-only input
// tensors, so reads are race-free. Concurrent add_block into a *shared* output
// block (the "gamma"/merged tasks where is_local covers fewer indices than the
// subtask tuple) is made safe by the striped per-block lock in
// RMAWindow::rma_add (single-process fast path). Tasks run one at a time
// (Queue::next_compute), so there is no cross-task interference.
template<class T>
void compute_subtasks(std::vector<std::shared_ptr<T>>& subtasks) {
  const size_t n = subtasks.size();
  const int nth = ::bagel::thread_budget::worker_threads();
  // not worth spawning threads for a single thread or a tiny task
  if (nth <= 1 || n < 16) {
    for (auto& i : subtasks)
      i->compute();
    return;
  }
#ifdef _OPENMP
  if (use_openmp_task_executor()) {
    // The OpenMP runtime keeps its worker team alive across generated Tasks.
    // Dynamic scheduling is needed because tile contractions have very
    // different sizes even when they belong to the same generated Task.
    #pragma omp parallel num_threads(nth) proc_bind(close)
    {
      ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(1);
      #pragma omp for schedule(dynamic, 1)
      for (size_t i = 0; i < n; ++i)
        subtasks[i]->compute();
    }
  } else
#endif
  {
    std::atomic<size_t> counter(0);
    auto worker = [&counter, &subtasks, n]() {
      ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(1);
      for (size_t i = counter.fetch_add(1); i < n; i = counter.fetch_add(1))
        subtasks[i]->compute();
    };
    std::vector<std::thread> threads;
    threads.reserve(nth);
    for (int t = 0; t != nth; ++t)
      threads.emplace_back(worker);
    for (auto& t : threads)
      t.join();
  }
}

}
}

#endif
#endif
