//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: queue.cc
// Copyright (C) 2012 Quantum Simulation Technologies, Inc.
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

#include <bagel_config.h>
#ifdef COMPILE_SMITH

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cxxabi.h>
#include <iomanip>
#include <iostream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <vector>
#include <src/smith/queue.h>
#include <src/util/parallel/mpi_interface.h>
#include <src/smith/smith_opt_config.h>

using namespace std;
using namespace bagel;
using namespace bagel::SMITH;

namespace {
bool queue_liveness_enabled() {
  const bool enabled = ::bagel::smith_opt::active_config().queue_liveness;
  if (enabled) {
    static std::once_flag announced;
    std::call_once(announced, []() {
      std::cout << "QUEUE_LIVENESS_OPT active (consumer-first DFS scheduling)" << std::endl;
    });
  }
  return enabled;
}

struct QueueProfiler {
  std::mutex mu;
  std::map<std::string, std::pair<size_t, double>> stats;
  bool enabled_now() const {
    return ::bagel::smith_opt::active_config().queue_profile;
  }
  QueueProfiler() = default;
  ~QueueProfiler() {
    if (!enabled_now() || stats.empty()) return;
    using Row = std::pair<double, std::pair<size_t, std::string>>;
    std::vector<Row> rows;
    double total = 0.0;
    for (const auto& kv : stats) {
      total += kv.second.second;
      rows.push_back({kv.second.second, {kv.second.first, kv.first}});
    }
    std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.first > b.first; });
    std::clog << "QUEUE_PROFILE total=" << std::fixed << std::setprecision(3) << total << "s tasks=" << rows.size() << "\n";
    const size_t limit = std::min<size_t>(rows.size(), 40);
    for (size_t k = 0; k < limit; ++k) {
      int status = 0;
      char* dem = abi::__cxa_demangle(rows[k].second.second.c_str(), nullptr, nullptr, &status);
      std::string name = (status == 0 && dem) ? std::string(dem) : rows[k].second.second;
      std::free(dem);
      std::clog << "  [" << std::setw(2) << (k + 1) << "] "
                << std::setw(8) << std::setprecision(3) << rows[k].first << "s ("
                << std::setw(5) << std::setprecision(1) << (100.0 * rows[k].first / std::max(total, 1e-9)) << "%, n="
                << std::setw(4) << rows[k].second.first << ") " << name << "\n";
    }
    std::clog << std::flush;
  }
};

QueueProfiler& queue_profiler() {
  static QueueProfiler prof;
  return prof;
}
}  // namespace

shared_ptr<Task> Queue::next_compute() {
  auto i = tasklist_.begin();
  for ( ; i != tasklist_.end(); ++i)
    if ((*i)->ready()) break;

  assert(i != tasklist_.end());
  shared_ptr<Task> out = *i;

  const bool liveness = queue_liveness_enabled();
  std::vector<std::list<std::shared_ptr<Task>>::iterator> was_waiting;
  if (liveness) {
    was_waiting.reserve(tasklist_.size());
    for (auto it = tasklist_.begin(); it != tasklist_.end(); ++it)
      if (it != i && !(*it)->ready())
        was_waiting.push_back(it);
  }

  auto& prof = queue_profiler();
  const bool prof_on = prof.enabled_now();
  const auto t0 = prof_on ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

  // execute
  out->compute();

  // synchronize. This only works because add_block is local...
  mpi__->barrier();

  if (prof_on) {
    const double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::lock_guard<std::mutex> lock(prof.mu);
    auto& e = prof.stats[typeid(*out).name()];
    e.first += 1;
    e.second += dt;
  }

  // delete dependency (to remove intermediate storages)
  for (auto& j : tasklist_) j->delete_dep(out);
  // delete this task from the queue
  tasklist_.erase(i);

  if (liveness) {
    // Promote newly-unblocked consumers to the front of tasklist_ (preserving order)
    // so freshly produced intermediates are consumed while hot and released immediately.
    for (auto rit = was_waiting.rbegin(); rit != was_waiting.rend(); ++rit) {
      if ((**rit)->ready())
        tasklist_.splice(tasklist_.begin(), tasklist_, *rit);
    }
  }
  return out;
}

#endif
