#ifndef BAGEL_GRAD_GRADEVAL_OPTIONS_H
#define BAGEL_GRAD_GRADEVAL_OPTIONS_H

#include <limits>
#include <set>
#include <src/util/input/input.h>
#include <src/util/parallel/xms_memory_trace.h>

namespace bagel {

struct GradOptions {
  std::string effective_density_storage = "auto", shell_schedule = "auto";
  size_t response_group = SIZE_MAX, target_tile = SIZE_MAX, aux_tile = SIZE_MAX;
  uint64_t memory_mib = UINT64_MAX >> 20, df_tile_memory_mib = UINT64_MAX >> 20;
  int shell_chunk = 16;
  bool audit_triples = false, configured = false;

  explicit GradOptions(std::shared_ptr<const PTree> opt = nullptr) {
    using xms_memory::Refused;
    if (!opt) return;
    configured = true;
    if (!opt->data().empty()) throw Refused("grad_opt must be an object");
    std::set<std::string> seen;
    for (const auto& item : *opt) {
      const auto key = item->key(), val = item->data();
      if (!seen.insert(key).second) throw Refused("duplicate grad_opt." + key);
      auto positive = [&]() -> size_t {
        if (val.empty() || val.find_first_not_of("0123456789") != std::string::npos)
          throw Refused("grad_opt." + key + " requires a positive integer");
        size_t value = 0;
        for (char digit : val) {
          value = 10 * value + (digit - '0');
          if (value > size_t(std::numeric_limits<int>::max()))
            throw Refused("grad_opt." + key + " exceeds INT_MAX");
        }
        if (!value) throw Refused("grad_opt." + key + " must be positive");
        return value;
      };
      if (key == "effective_density_storage") {
        if (val != "resident" && val != "streamed" && val != "auto")
          throw Refused("grad_opt.effective_density_storage requires auto, resident or streamed");
        effective_density_storage = val;
      } else if (key == "shell_schedule") {
        if (val != "dynamic" && val != "weighted" && val != "auto")
          throw Refused("grad_opt.shell_schedule requires auto, dynamic or weighted");
        shell_schedule = val;
      } else if (key == "memory_mib") memory_mib = positive();
      else if (key == "df_tile_memory_mib") df_tile_memory_mib = positive();
      else if (key == "target_tile") target_tile = positive();
      else if (key == "aux_tile") aux_tile = positive();
      else if (key == "response_group") response_group = positive();
      else if (key == "shell_chunk") shell_chunk = positive();
      else if (key == "audit_triples") {
        if (val != "true" && val != "false") throw Refused("grad_opt.audit_triples requires a boolean");
        audit_triples = val == "true";
      } else throw Refused("unknown grad_opt." + key);
    }
  }
};

}  // namespace bagel
#endif
