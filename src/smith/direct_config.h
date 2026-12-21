#ifndef BAGEL_SMITH_DIRECT_CONFIG_H
#define BAGEL_SMITH_DIRECT_CONFIG_H

#include <src/df/ao_panels.h>
#include <src/smith/smith_opt_config.h>
#include <atomic>
#include <cctype>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>

namespace bagel { namespace smith_opt {

// DirectIntegralTensor serves v2 blocks through get_block() without a local
// RMA window. Keep all non-v2 fast paths (auto_codegen=2 for residualq,
// densityq, deciq; A1 orthogonal residual; state_parallel; fused density/deci;
// DAG optimizations) enabled; only disable fusions that require direct raw-v2
// RMA pointers (heff_deci3_fusion). Callers that read v2_->storage_window()
// directly (sourceq V2, eval_deci3_fast) gate on v2_->storage_window().is_local_storage().
inline void select_direct_queues(SmithOptConfig& cfg) {
  if (!xms_memory::direct_integrals()) return;
  cfg.heff_deci3_fusion = false;
}

// ============================================================================
// Wave 2 Zero-aibj RI-Streamed Schur + Fused-Y configuration
// ============================================================================
enum class AibjStreamMode { Off = 0, Auto = 1, On = 2 };

// Auto-activation threshold on full aibj tensor size (8 * c^2 * v^2):
// Fulvene (~15.6 MiB) and Oxazole (~13.9 MiB) stay resident at 0 overhead;
// 1TPE cc-pVDZ (~3.9–6.5 GiB), 1TPE aug-cc-pVDZ (~13.2 GiB), and 2TPE
// (~63.6–214.4 GiB) automatically activate Zero-aibj streaming.
constexpr size_t kAibjStreamAutoThresholdBytes = 512ull * 1024ull * 1024ull;

namespace detail {
inline std::atomic<int>& active_aibj_stream_slot() {
  static std::atomic<int> mode{static_cast<int>(AibjStreamMode::Auto)};
  return mode;
}
inline std::string to_lower_ascii(std::string s) {
  for (size_t i = 0; i < s.size(); ++i)
    s[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
  return s;
}
} // namespace detail

inline AibjStreamMode parse_aibj_stream_mode(const std::shared_ptr<const PTree>& smith_or_method_idata) {
  if (!smith_or_method_idata) return AibjStreamMode::Auto;
  std::shared_ptr<const PTree> sub = smith_or_method_idata->get_child_optional("smith_opt");
  if (!sub) {
    if (auto smith_sub = smith_or_method_idata->get_child_optional("smith"))
      sub = smith_sub->get_child_optional("smith_opt");
  }
  if (!sub) return AibjStreamMode::Auto;
  if (!sub->get<bool>("enabled", true)) return AibjStreamMode::Off;
  const std::string val = detail::to_lower_ascii(sub->get<std::string>("aibj_stream", "auto"));
  if (val == "off" || val == "0" || val == "false") return AibjStreamMode::Off;
  if (val == "auto") return AibjStreamMode::Auto;
  if (val == "on" || val == "1" || val == "true") return AibjStreamMode::On;
  throw std::invalid_argument("smith_opt.aibj_stream must be off, auto, or on");
}

inline AibjStreamMode active_aibj_stream_mode() noexcept {
  return static_cast<AibjStreamMode>(detail::active_aibj_stream_slot().load(std::memory_order_acquire));
}

struct ScopedAibjStreamGuard {
  int prev = static_cast<int>(AibjStreamMode::Auto);
  explicit ScopedAibjStreamGuard(const AibjStreamMode mode)
      : prev(detail::active_aibj_stream_slot().exchange(static_cast<int>(mode), std::memory_order_acq_rel)) {}
  ~ScopedAibjStreamGuard() {
    detail::active_aibj_stream_slot().store(prev, std::memory_order_release);
  }
  ScopedAibjStreamGuard(const ScopedAibjStreamGuard&) = delete;
  ScopedAibjStreamGuard& operator=(const ScopedAibjStreamGuard&) = delete;
};

// Decide whether Zero-aibj RI-streaming should be used.
// - "off"  -> always false
// - "on"   -> true whenever single-rank real SS-SR with aibj_schur eligible
//             (enables <1e-10 exactness parity testing on small Fulvene)
// - "auto" -> true whenever eligible AND 8 * c^2 * v^2 > 512 MiB
inline bool should_stream_aibj(const size_t c, const size_t v,
                               const bool is_real, const bool is_sssr,
                               const bool schur_eligible, const bool direct_df,
                               const AibjStreamMode mode = active_aibj_stream_mode()) noexcept {
  if (mode == AibjStreamMode::Off) return false;
  if (!is_real || !is_sssr || !schur_eligible || direct_df) return false;
  if (mpi__->size() != 1 || c == 0 || v == 0) return false;
  if (mode == AibjStreamMode::On) return true;
  const size_t cv = c * v;
  if (cv == 0) return false;
  if (cv > (kAibjStreamAutoThresholdBytes / 8ull) / cv) return true;
  return (8ull * cv * cv) > kAibjStreamAutoThresholdBytes;
}

// Conservative eligibility check evaluated in K2ext<double>::init() before
// omitting v2_aibj blocks. Guarantees CASPT2 will run A1 + aibj_schur
// without any audit/check/legacy path that requires materialized v2_aibj.
inline bool k2ext_aibj_schur_eligible(const SmithOptConfig& cfg,
                                      const std::string& method,
                                      const bool is_sssr,
                                      const bool orthogonal_basis,
                                      const int maxiter,
                                      const size_t nclosed,
                                      const size_t nact,
                                      const size_t nvirt,
                                      const bool shift_imag,
                                      const double shift) noexcept {
  if (!cfg.enabled || mpi__->size() != 1) return false;
  if (detail::to_lower_ascii(method) != "caspt2") return false;
  if (!is_sssr || !orthogonal_basis || maxiter <= 0) return false;
  if (nclosed == 0 || nact == 0 || nact > 16 || nvirt == 0) return false;
  // OrthogonalResidualContext and CASPT2::solve()'s phase2_eligible require
  // imaginary shift (shift_imag && shift != 0.0); zero/real shift stay on the
  // resident path unconditionally (both "auto" and "on").
  if (!(shift_imag && shift != 0.0)) return false;
  if (cfg.aibj_schur == "off" || cfg.aibj_schur == "check") return false;
  if (cfg.orth_residual == "off" || cfg.orth_residual == "check") return false;
  if (!cfg.local_rma || !cfg.fused_linear_rm || !cfg.subspace_batch || !cfg.pt2_phase2) return false;
  if (!cfg.pt2_fuse_red || !cfg.pt2_fuse_orth || !cfg.pt2_fuse_update) return false;
  if (cfg.smith_iter_energy) return false;
  if (cfg.fast_density_deci_check || cfg.heff_deci3_check) return false;
  if (cfg.dshift_mode == "check" || cfg.dshift_mode == "legacy") return false;
  return true;
}

} } // namespace bagel::smith_opt
#endif
