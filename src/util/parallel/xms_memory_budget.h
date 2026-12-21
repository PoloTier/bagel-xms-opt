// Additional memory available at a measurement boundary. All values in bytes.
#ifndef BAGEL_UTIL_PARALLEL_XMS_MEMORY_BUDGET_H
#define BAGEL_UTIL_PARALLEL_XMS_MEMORY_BUDGET_H

#include <algorithm>
#include <cstdint>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <src/util/parallel/xms_memory_trace.h>

namespace bagel {
namespace xms_memory {

struct Capacity {
  bool known = false;
  uint64_t bytes = 0;

  void intersect(uint64_t value) {
    if (!known || value < bytes) bytes = value;
    known = true;
  }
};

inline uint64_t remaining(uint64_t cap, uint64_t used) {
  return used < cap ? cap - used : 0;
}

struct Budget {
  Capacity user_limit, resident, job_remaining, host_remaining;
  uint64_t reserve = 0;
  uint64_t outstanding = 0;  // only allocations not yet covered by measured usage
  uint64_t local_ranks = 1;

  Capacity per_rank() const {
    if (!local_ranks) throw std::invalid_argument("zero local ranks");
    Capacity additional;
    if (user_limit.known) {
      // If the baseline is unknown we cannot prove compliance with an explicit cap.
      additional.intersect(resident.known ? remaining(user_limit.bytes, resident.bytes) : 0);
    }
    if (job_remaining.known) additional.intersect(job_remaining.bytes);
    if (host_remaining.known) additional.intersect(host_remaining.bytes);
    additional.bytes = remaining(remaining(additional.bytes, reserve), outstanding) / local_ranks;
    return additional;
  }
};

// A fixed allowance is measured once, before constructing the first managed
// object. Fresh headroom bounds only the *additional* request. In particular,
// live resident objects are never subtracted from an OS remaining counter.
class Reservations {
  struct Entry { uint64_t bytes; bool pending; };
  mutable std::mutex mutex_;
  std::map<const void*, Entry> objects_;
  const uint64_t limit_;
  uint64_t live_ = 0, pending_ = 0, peak_ = 0;

 public:
  explicit Reservations(uint64_t limit) : limit_(limit) {}

  uint64_t available() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return limit_ - live_;
  }

  void acquire(const void* owner, uint64_t bytes, Capacity fresh = {}) {
    std::lock_guard<std::mutex> lock(mutex_);
    uint64_t available = limit_ - live_;
    if (fresh.known) available = std::min(available, remaining(fresh.bytes, pending_));
    if (bytes > available)
      throw Refused("managed allocation requires " + std::to_string(bytes)
                    + " bytes, available " + std::to_string(available)
                    + " bytes after outstanding reservations");
    if (!objects_.emplace(owner, Entry{bytes, true}).second)
      throw std::logic_error("duplicate XMS memory reservation");
    live_ += bytes;
    pending_ += bytes;
    peak_ = std::max(peak_, live_);
  }

  void materialized(const void* owner) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto& entry = objects_.at(owner);
    if (entry.pending) pending_ -= entry.bytes;
    entry.pending = false;
  }

  void release(const void* owner) noexcept {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto it = objects_.find(owner);
    if (it == objects_.end()) return;
    const Entry entry = it->second;
    live_ -= entry.bytes;
    if (entry.pending) pending_ -= entry.bytes;
    objects_.erase(it);
  }

  struct Stats { uint64_t live, pending, peak; };
  Stats stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return {live_, pending_, peak_};
  }

  // Unwind even if the allocator, worker or scratch writer throws. After
  // commit the caller owns the reservation until release(owner).
  class Ticket {
    Reservations* pool_;
    const void* owner_;
   public:
    Ticket(Reservations* pool, const void* owner, uint64_t bytes, Capacity fresh = {})
        : pool_(pool), owner_(owner) {
      if (pool_) pool_->acquire(owner_, bytes, fresh);
    }
    Ticket(const Ticket&) = delete;
    Ticket& operator=(const Ticket&) = delete;
    ~Ticket() { if (pool_) pool_->release(owner_); }
    void commit(bool materialized = true) {
      if (pool_ && materialized) pool_->materialized(owner_);
      pool_ = nullptr;
    }
  };
};

// Heap workspaces follow the scope of an existing container. Holding both
// tokens across a resize charges the old backing store until the copy ends.
class Workspace {
  Reservations* pool_;
  Reservations::Ticket ticket_;
 public:
  explicit Workspace(uint64_t bytes)
      : pool_(ledger()), ticket_(pool_, this, bytes, pool_ ? fresh_capacity(bytes) : Capacity{}) {}
  void materialized() {
    if (pool_) pool_->materialized(this);
  }
};

}  // namespace xms_memory
}  // namespace bagel
#endif
