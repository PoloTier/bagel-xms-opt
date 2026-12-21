#ifndef BAGEL_SMITH_GRADIENT_OPTIONS_H
#define BAGEL_SMITH_GRADIENT_OPTIONS_H
#include <src/util/input/input.h>
#include <src/util/parallel/xms_memory_trace.h>
#include <algorithm>
#include <limits>

namespace bagel { namespace smith_opt {

// Scoped to one gradient request. Workers take their immutable settings
// from the batch plan, even when they run on a different OpenMP thread.
struct GradientOptions {
  size_t lambda_rhs_tile = 4, canonical_target_tile = 4;
  bool fock_factor_reuse = true, canonical = false;
  std::string gradient_factorization = "auto";
  GradientOptions() = default;
  explicit GradientOptions(const std::shared_ptr<const PTree>& input) {
    auto sub = input->get_child_optional("smith.smith_opt");
    if (!sub) sub = input->get_child_optional("smith_opt");
    if (!sub) return;
    if (!sub->get<bool>("enabled",true)) {
      fock_factor_reuse = false;
      gradient_factorization = "direct";
      canonical = false;
      return;
    }
    using xms_memory::Refused;
    auto cap = [&](const std::string& key) -> size_t {
      const auto node = sub->get_child_optional(key);
      if (!node) return 4;
      const auto value = node->data();
      size_t n = 0;
      for (const char c : value) {
        if (c<'0' || c>'9' || n > (std::numeric_limits<int>::max()-(c-'0'))/10u)
          throw Refused("smith_opt."+key+" needs a positive integer <= INT_MAX");
        n = n*10+(c-'0');
      }
      if (!n) throw Refused("smith_opt."+key+" must be positive");
      return std::min<size_t>(n,4);
    };
    lambda_rhs_tile = cap("lambda_rhs_tile");
    canonical_target_tile = cap("canonical_target_tile");
    const auto mode = sub->get<std::string>("gradient_factorization","auto");
    if (mode!="auto" && mode!="canonical" && mode!="direct")
      throw Refused("smith_opt.gradient_factorization must be auto, direct or canonical");
    gradient_factorization = mode;
    canonical = mode=="canonical";
    if (canonical && sub->get<std::string>("lambda_batch","auto")=="off")
      throw Refused("smith_opt.gradient_factorization=canonical requires lambda_batch");
    if (auto reuse = sub->get_child_optional("fock_factor_reuse")) {
      if (reuse->data()!="true" && reuse->data()!="false")
        throw Refused("smith_opt.fock_factor_reuse requires a boolean");
      fock_factor_reuse = reuse->data()=="true";
    }
  }
};

inline GradientOptions& gradient_options() {
  static thread_local GradientOptions active;
  return active;
}

class ScopedGradientOptions {
  GradientOptions previous_;
 public:
  explicit ScopedGradientOptions(const std::shared_ptr<const PTree>& input)
      : previous_(gradient_options()) { gradient_options() = GradientOptions(input); }
  ~ScopedGradientOptions() { gradient_options() = previous_; }
  ScopedGradientOptions(const ScopedGradientOptions&) = delete;
  ScopedGradientOptions& operator=(const ScopedGradientOptions&) = delete;
};
} }
#endif
