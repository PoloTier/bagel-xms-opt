#ifndef BAGEL_GRAD_Z_MEMORY_H
#define BAGEL_GRAD_Z_MEMORY_H

#include <src/grad/z_memory_plan.h>
#include <src/util/input/input.h>
#include <src/util/parallel/xms_memory_trace.h>

namespace bagel { namespace z_memory {

inline const Limits*& local_limits() {
  static thread_local const Limits* limits = nullptr;
  return limits;
}

inline const Limits& current_limits() {
  static const Limits defaults;
  return local_limits() ? *local_limits() : defaults;
}

// Match the lifetime of the CASPT2 gradient driver, including nested calls.
class ScopedLimits {
  Limits limits_;
  const Limits* previous_;
 public:
  explicit ScopedLimits(const std::shared_ptr<const PTree>& options)
      : previous_(local_limits()) {
    if (!options || !options->get<bool>("enabled",true)) return;
    auto read = [&](const char* key, Bytes& dest, Bytes max_value, Bytes unit) {
      auto child = options->get_child_optional(key);
      if (!child) return;
      const auto raw = child->data();
      Bytes value = 0;
      for (const char c : raw) {
        if (c < '0' || c > '9' || value > (max_value - (c-'0'))/10)
          throw xms_memory::Refused(std::string("invalid casscf_opt.") + key + " (positive integer cap required)");
        value = value*10 + (c-'0');
      }
      if (!value || value > max_value)
        throw xms_memory::Refused(std::string("casscf_opt.") + key + " outside [1," + std::to_string(max_value) + "]");
      dest = value*unit;
      limits_.supplied = true;
    };
    read("z_memory_mib",limits_.memory,unlimited/mib,mib);
    read("z_block_max_columns",limits_.columns,lp64,1);
    read("z_target_tile",limits_.targets,lp64,1);
    local_limits() = &limits_;
  }
  // A sequential check is nested in a live batch. Its parent is already
  // charged to the job ledger, so debit only the local method cap here.
  // Standalone sequential targets instead retain any earlier outputs in
  // their own fixed charge, which also participates in the ledger.
  ScopedLimits(Bytes parent, Bytes prior_outputs)
      : limits_(current_limits()), previous_(local_limits()) {
    if (limits_.memory != unlimited)
      limits_.memory -= std::min(parent,limits_.memory);
    limits_.prior_outputs = prior_outputs;
    local_limits() = &limits_;
  }
  ~ScopedLimits() { local_limits() = previous_; }
  ScopedLimits(const ScopedLimits&) = delete;
  ScopedLimits& operator=(const ScopedLimits&) = delete;
};

} }
#endif
