#ifndef BAGEL_SMITH_SMITH_OPT_CONFIG_H
#define BAGEL_SMITH_SMITH_OPT_CONFIG_H

#include <src/util/input/input.h>
#include <src/util/parallel/mpi_interface.h>
#include <src/util/parallel/thread_budget.h>
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace bagel {
namespace smith_opt {

struct SmithOptConfig {
  bool enabled = false;

  // Codegen V1/V2 controls
  int auto_codegen = 0;         // 0 | 1 | 2
  bool v2_phase2 = false;
  bool v2_pair_k40 = false;
  bool v2_single_zero = false;
  bool v2_pair_direct = false;
  int v2_stream = 0;            // 0=off | 1=ordered | 2=paired | 3=all
  std::vector<std::string> v2_stream_allow;
  bool v2_temp_overwrite = false;
  bool v2_small_work = false;
  bool v2_profile = false;
  bool v2_trace = false;

  // PT2 Phase 2 & solver optimizations
  bool pt2_phase2 = false;
  bool ortho_alloc_v2 = false;
  bool pt2_buffer_reuse = false;
  int pt2_denom = 0;            // 0=off | 1=check | 2=view | 3=lazy
  bool pt2_fuse_red = false;
  bool pt2_fuse_orth = false;
  bool pt2_fuse_other = false;
  bool pt2_fuse_update = false;
  bool solver_mem_opt = false;
  bool share_solver_denom = false;
  bool fused_linear_rm = false;
  bool subspace_batch = false;
  bool lambda_source = false;
  bool projected_residual = false;
  bool residual_cse = false;
  bool factor_residual = false;
  bool batch_queues = false;
  bool parallel_ortho_diag = false;
  bool ortho_fast_kernels = false;
  bool queue_liveness = false;
  bool queue_profile = false;

  // Profiling / diagnostics
  bool profile = false;
  bool caspt2_iter_profile = false;
  bool casa_iter_profile = false;
  bool smith_iter_energy = false;  // false="last", true="every"

  // Imaginary shift (dshift)
  bool dshift_fast = false;
  std::string dshift_mode = "gen";  // "gen" | "legacy" | "check"
  bool dshift_full_feed = false;
  bool dshift_disable_airs_projection = false;
  bool dshift_disable_trace = false;
  double dshift_rdm_cache_mb = 1024.0;

  // RDM / direct 4-RDM / CI-derivative
  bool direct_rdm4 = false;
  std::string sssr_offdiag_rdm4 = "f";  // "f" | "full" | "check"
  std::string sssr_offdiag_rdm4f = "full";  // "diag_only" | "full" | "check" (default "diag_only" when enabled)
  bool fast_density_deci = false;       // zero-temp parallel BLAS-3 density1q/2q/deci2q/3q (default true when enabled)
  bool fast_density_deci_check = false; // audit fast_density_deci (incl. Phase-2 direct4) against legacy queues
  bool heff_deci3_fusion = false;       // fuse Heff(i!=j) via deci3(T_j) + populate DeciTCache (default true when enabled)
  bool heff_deci3_check = false;        // audit fused Heff(i!=j) against reference sourceq
  bool rdm_bra_batch = false;
  int rdm_bra_max_kets = 0;
  int rdm_gram_panel = 0;
  int rdm_gram_outer_panel = 0;
  bool rdm_gram_outer_trace = false;
  std::string rdm4_memory_policy = "";  // "" | "auto" | <plan_name>
  int rdm4_reuse_slab = -1;             // -1=unset, 0|1
  int rdm4_slab_rows = 0;
  std::string rdm4_dispatch_log = "";
  std::string rdm4_csf_table = "";
  std::string ci_derivative = "packed"; // "packed" | "legacy"
  bool ci_fock_fold = false;
  std::string ci_csf = "0";             // "0" | "1" | "check"
  std::string ci_csf_table = "";

  // Legacy DAG / Gamma / CASA / Executor
  bool residual_dag_opt = false;
  bool deciq_dag_opt = false;
  bool densityq_dag_opt = false;
  bool rdag_fock = true;
  bool rdag_cse = true;
  bool rdag_gamma = true;
  bool residual_fused_kernels = false;
  bool density_deci_fused = false;
  bool density_deci_fused_set = false;
  double diag_fock_tol = 0.0;
  bool diag_fock_debug = false;
  size_t residual_gamma_mb = 128;
  int residual_gamma_coalesce = -1;     // -1=auto, 0=off, 1=on
  bool residual_gamma_report = false;
  bool casa_fused = false;
  bool casa_linear_rm = false;
  bool casa_gamma_cache = false;
  std::string smith_executor = "omp";   // "omp" | "std"

  // Native RMA scratch pool & Wave 5 anonymous THP / memory residency planner
  bool rma_scratch_enabled = false;
  std::string rma_scratch_dir = "/dev/shm";
  size_t rma_scratch_min_bytes = 8388608;
  bool rma_scratch_pool = true;
  size_t rma_scratch_pool_max_mb = 2048;
  bool rma_scratch_pool_max_mb_set = false;
  bool rma_scratch_stats_detail = false;
  std::string rma_scratch_anon_thp = "off";  // "off" | "auto" | "on" (default "auto" when enabled)
  size_t rma_scratch_anon_max_mb = 256;      // prefer anon 2MB THP pool below this size (and larger when RAM headroom fits)
  std::string memory_residency = "off";      // "off" | "auto" | "strict" (default "auto" when enabled)
  size_t memory_residency_mb = 0;            // 0 = auto (~82% of job_limit); explicit > 0 caps RAM residency (MiB)
  bool memory_residency_mb_set = false;

  // General multi-module optimizations (pure-JSON controls)
  bool local_rma = false;
  bool ci_three_diagonal = false;
  bool nocider_prune = false;
  std::string orthogonal_norm = "off";  // "off" | "check" | "auto"
  std::string state_parallel = "off";   // "off" | "check" | "auto"
  int state_teams = 0;                  // 0 = auto
  int state_inner_threads = 0;          // 0 = auto
  size_t state_memory_mb = 8192;        // extra worker scratch budget (MiB); 0 = no extra workers
  bool state_memory_mb_set = false;     // true if state_memory_mb explicitly specified in JSON
  bool state_memory_auto = true;        // auto-size per phase from cgroup/host headroom when unset
  size_t pt2_state_memory_mb = 0;       // optional per-phase overrides (MiB)
  bool pt2_state_memory_mb_set = false;
  size_t deci_state_memory_mb = 0;
  bool deci_state_memory_mb_set = false;
  size_t density_state_memory_mb = 0;
  bool density_state_memory_mb_set = false;
  size_t dshift_state_memory_mb = 0;
  bool dshift_state_memory_mb_set = false;
  bool state_check = false;

  // Wave 3 Phase 2 & Wave 5: PT2 Lambda Krylov recycling, exact aibj Schur, V2 runtime & A1 orth residual
  bool lambda_recycle = false;          // default true when enabled
  int lambda_recycle_max_vecs = 6;      // max orthonormal (U_l, A_l U_l) pairs per state
  size_t lambda_recycle_mb = 0;         // 0 = auto; explicit > 0 caps total recycle cache (MiB)
  bool lambda_recycle_mb_set = false;
  std::string aibj_schur = "off";       // "off" | "auto" | "on" | "check"
  double aibj_schur_min_pct = 15.0;     // universal auto gate: min aibj % of ortho vector (default 15%)
  size_t aibj_schur_min_elems = 262144; // universal auto gate: min aibj elems (2 MiB)
  bool v2_plan_cache = false;           // cache V2 tile enumerations & Schur active plans (default true when enabled)
  bool v2_persistent_omp = false;       // single inner OMP region across V2 steps (default true when enabled)
  std::string orth_residual = "off";    // Phase 5B A1: "off" | "auto" | "on" | "check" (default "auto" when enabled)
  bool orth_residual_verify = true;     // exact FP64 residual check when metric conditioning exceeds threshold
  double orth_residual_verify_cond = 1.0e12; // Wave 6: condition-number trigger for final V2 verify (0.0 = always)
  std::string lambda_batch = "off";     // Wave 6: multi-RHS PT2_Lambda batch ("off" | "auto" | "on" | "check")
  std::string ci_contract_batch = "off"; // Issue #2: multi-target Fused direct4 + CI_contr batch ("off" | "auto" | "on" | "check")
};

enum class StateMemoryPhase {
  General = 0,
  Denom,
  Source,
  Heff,
  PT2Solver,
  PT2Density,
  Deci,
  Direct4,
  DShift,
  CIContract
};

namespace detail {
inline std::atomic<const SmithOptConfig*>& active_ptr() {
  static std::atomic<const SmithOptConfig*> ptr{nullptr};
  return ptr;
}
inline const SmithOptConfig& default_config() {
  static const SmithOptConfig def;
  return def;
}
inline std::vector<std::string> split_csv(const std::string& s) {
  std::vector<std::string> out;
  size_t pos = 0;
  while (pos < s.size()) {
    const size_t comma = s.find(',', pos);
    const std::string tok = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
    if (!tok.empty()) out.push_back(tok);
    if (comma == std::string::npos) break;
    pos = comma + 1;
  }
  return out;
}
inline int parse_stream_mode(const std::string& val) {
  if (val == "off" || val == "0") return 0;
  if (val == "ordered" || val == "1") return 1;
  if (val == "paired" || val == "2") return 2;
  if (val == "all" || val == "3") return 3;
  throw std::invalid_argument("smith_opt.v2_stream must be off|ordered|paired|all");
}
inline int parse_denom_mode(const std::string& val) {
  if (val == "off" || val == "0") return 0;
  if (val == "check" || val == "1") return 1;
  if (val == "view" || val == "2") return 2;
  if (val == "lazy" || val == "3") return 3;
  throw std::invalid_argument("smith_opt.pt2_denom must be off|check|view|lazy");
}
}  // namespace detail

inline const SmithOptConfig& active_config() {
  const SmithOptConfig* p = detail::active_ptr().load(std::memory_order_acquire);
  return p ? *p : detail::default_config();
}

struct ScopedSmithOptGuard {
  SmithOptConfig storage;
  const SmithOptConfig* prev = nullptr;
  explicit ScopedSmithOptGuard(const SmithOptConfig& cfg)
      : storage(cfg), prev(detail::active_ptr().exchange(&storage, std::memory_order_acq_rel)) {}
  ~ScopedSmithOptGuard() {
    detail::active_ptr().store(prev, std::memory_order_release);
  }
  ScopedSmithOptGuard(const ScopedSmithOptGuard&) = delete;
  ScopedSmithOptGuard& operator=(const ScopedSmithOptGuard&) = delete;
};

inline SmithOptConfig parse_config(const std::shared_ptr<const PTree>& smith_or_method_idata) {
  SmithOptConfig cfg;
  if (!smith_or_method_idata) return cfg;
  std::shared_ptr<const PTree> sub = smith_or_method_idata->get_child_optional("smith_opt");
  if (!sub) {
    if (auto smith_sub = smith_or_method_idata->get_child_optional("smith")) {
      sub = smith_sub->get_child_optional("smith_opt");
    }
  }
  if (!sub) return cfg;

  cfg.enabled = sub->get<bool>("enabled", true);
  if (!cfg.enabled) return cfg;

  // Defaults matching the verified Phase 2 OPT_FIXED baseline
  cfg.auto_codegen = sub->get<int>("auto_codegen", 2);
  if (cfg.auto_codegen < 0 || cfg.auto_codegen > 2)
    throw std::invalid_argument("smith_opt.auto_codegen must be 0, 1, or 2");

  cfg.v2_phase2 = sub->get<bool>("v2_phase2", true);
  cfg.v2_pair_k40 = sub->get<bool>("v2_pair_k40", true);
  cfg.v2_single_zero = sub->get<bool>("v2_single_zero", cfg.v2_phase2);
  cfg.v2_pair_direct = sub->get<bool>("v2_pair_direct", cfg.v2_phase2);
  cfg.v2_stream = detail::parse_stream_mode(sub->get<std::string>("v2_stream", cfg.v2_phase2 ? "all" : "off"));
  cfg.v2_stream_allow = detail::split_csv(sub->get<std::string>("v2_stream_allow", ""));
  cfg.v2_temp_overwrite = sub->get<bool>("v2_temp_overwrite", cfg.v2_phase2);
  cfg.v2_small_work = sub->get<bool>("v2_small_work", cfg.v2_phase2);
  cfg.v2_profile = sub->get<bool>("v2_profile", false);
  cfg.v2_trace = sub->get<bool>("v2_trace", false);

  cfg.pt2_phase2 = sub->get<bool>("pt2_phase2", true);
  cfg.ortho_alloc_v2 = sub->get<bool>("ortho_alloc_v2", cfg.pt2_phase2);
  cfg.pt2_buffer_reuse = sub->get<bool>("pt2_buffer_reuse", cfg.pt2_phase2);
  cfg.pt2_denom = detail::parse_denom_mode(sub->get<std::string>("pt2_denom", cfg.pt2_phase2 ? "lazy" : "off"));
  cfg.pt2_fuse_red = sub->get<bool>("pt2_fuse_red", cfg.pt2_phase2);
  cfg.pt2_fuse_orth = sub->get<bool>("pt2_fuse_orth", cfg.pt2_phase2);
  cfg.pt2_fuse_other = sub->get<bool>("pt2_fuse_other", cfg.pt2_phase2);
  cfg.pt2_fuse_update = sub->get<bool>("pt2_fuse_update", cfg.pt2_phase2);

  cfg.solver_mem_opt = sub->get<bool>("solver_mem_opt", true);
  cfg.share_solver_denom = sub->get<bool>("share_solver_denom", true);
  cfg.fused_linear_rm = sub->get<bool>("fused_linear_rm", true);
  cfg.subspace_batch = sub->get<bool>("subspace_batch", true);
  cfg.lambda_source = sub->get<bool>("lambda_source", true);
  cfg.projected_residual = sub->get<bool>("projected_residual", true);
  cfg.residual_cse = sub->get<bool>("residual_cse", true);
  cfg.factor_residual = sub->get<bool>("factor_residual", true);
  cfg.batch_queues = sub->get<bool>("batch_queues", true);
  cfg.parallel_ortho_diag = sub->get<bool>("parallel_ortho_diag", true);
  cfg.ortho_fast_kernels = sub->get<bool>("ortho_fast_kernels", true);
  cfg.queue_liveness = sub->get<bool>("queue_liveness", true);
  cfg.queue_profile = sub->get<bool>("queue_profile", false);

  cfg.profile = sub->get<bool>("profile", false);
  cfg.caspt2_iter_profile = sub->get<bool>("caspt2_iter_profile", cfg.profile);
  cfg.casa_iter_profile = sub->get<bool>("casa_iter_profile", cfg.profile);
  const std::string iter_e = sub->get<std::string>("smith_iter_energy", "last");
  if (iter_e != "last" && iter_e != "every")
    throw std::invalid_argument("smith_opt.smith_iter_energy must be last or every");
  cfg.smith_iter_energy = (iter_e == "every");

  cfg.dshift_fast = sub->get<bool>("dshift_fast", true);
  cfg.dshift_mode = sub->get<std::string>("dshift_mode", "gen");
  if (cfg.dshift_mode != "gen" && cfg.dshift_mode != "legacy" && cfg.dshift_mode != "check")
    throw std::invalid_argument("smith_opt.dshift_mode must be gen, legacy, or check");
  cfg.dshift_full_feed = sub->get<bool>("dshift_full_feed", false);
  cfg.dshift_disable_airs_projection = sub->get<bool>("dshift_disable_airs_projection", false);
  cfg.dshift_disable_trace = sub->get<bool>("dshift_disable_trace", false);
  cfg.dshift_rdm_cache_mb = sub->get<double>("dshift_rdm_cache_mb", 1024.0);
  if (!std::isfinite(cfg.dshift_rdm_cache_mb) || cfg.dshift_rdm_cache_mb < 0.0)
    throw std::invalid_argument("smith_opt.dshift_rdm_cache_mb must be non-negative");

  cfg.direct_rdm4 = sub->get<bool>("direct_rdm4", true);
  cfg.sssr_offdiag_rdm4 = sub->get<std::string>("sssr_offdiag_rdm4", "f");
  if (cfg.sssr_offdiag_rdm4 != "f" && cfg.sssr_offdiag_rdm4 != "full" && cfg.sssr_offdiag_rdm4 != "check")
    throw std::invalid_argument("smith_opt.sssr_offdiag_rdm4 must be f, full, or check");
  cfg.sssr_offdiag_rdm4f = sub->get<std::string>("sssr_offdiag_rdm4f", "diag_only");
  if (cfg.sssr_offdiag_rdm4f != "diag_only" && cfg.sssr_offdiag_rdm4f != "full" && cfg.sssr_offdiag_rdm4f != "check")
    throw std::invalid_argument("smith_opt.sssr_offdiag_rdm4f must be diag_only, full, or check");
  {
    std::string fdd_raw = sub->get<std::string>("fast_density_deci", "true");
    std::string fdd;
    fdd.reserve(fdd_raw.size());
    for (char ch : fdd_raw)
      fdd.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    if (fdd == "true" || fdd == "1" || fdd == "on") {
      cfg.fast_density_deci = true;
      cfg.fast_density_deci_check = false;
    } else if (fdd == "false" || fdd == "0" || fdd == "off") {
      cfg.fast_density_deci = false;
      cfg.fast_density_deci_check = false;
    } else if (fdd == "check") {
      cfg.fast_density_deci = true;
      cfg.fast_density_deci_check = true;
    } else {
      throw std::invalid_argument("smith_opt.fast_density_deci must be true/false/1/0/on/off/check");
    }
  }
  cfg.heff_deci3_fusion = sub->get<bool>("heff_deci3_fusion", true);
  cfg.heff_deci3_check = sub->get<bool>("heff_deci3_check", false);
  cfg.rdm_bra_batch = sub->get<bool>("rdm_bra_batch", true);
  cfg.rdm_bra_max_kets = sub->get<int>("rdm_bra_max_kets", 0);
  if (cfg.rdm_bra_max_kets < 0)
    throw std::invalid_argument("smith_opt.rdm_bra_max_kets must be >= 0");
  cfg.rdm_gram_panel = sub->get<int>("rdm_gram_panel", 0);
  cfg.rdm_gram_outer_panel = sub->get<int>("rdm_gram_outer_panel", 0);
  if (cfg.rdm_gram_panel < 0 || cfg.rdm_gram_outer_panel < 0)
    throw std::invalid_argument("smith_opt.rdm_gram_panel and rdm_gram_outer_panel must be >= 0");
  cfg.rdm_gram_outer_trace = sub->get<bool>("rdm_gram_outer_trace", false);
  cfg.rdm4_memory_policy = sub->get<std::string>("rdm4_memory_policy", "auto");
  cfg.rdm4_reuse_slab = sub->get<int>("rdm4_reuse_slab", -1);
  if (cfg.rdm4_reuse_slab < -1 || cfg.rdm4_reuse_slab > 1)
    throw std::invalid_argument("smith_opt.rdm4_reuse_slab must be -1, 0, or 1");
  cfg.rdm4_slab_rows = sub->get<int>("rdm4_slab_rows", 0);
  if (cfg.rdm4_slab_rows < 0)
    throw std::invalid_argument("smith_opt.rdm4_slab_rows must be >= 0");
  cfg.rdm4_dispatch_log = sub->get<std::string>("rdm4_dispatch_log", "");
  cfg.rdm4_csf_table = sub->get<std::string>("rdm4_csf_table", "");
  if (cfg.rdm4_csf_table.empty()) {
    std::string ci_basis = smith_or_method_idata->get<std::string>("ci_basis", "");
    std::transform(ci_basis.begin(), ci_basis.end(), ci_basis.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (ci_basis == "csf") {
      cfg.rdm4_csf_table = smith_or_method_idata->get<std::string>("csf_table", "");
    }
  }
  cfg.ci_derivative = sub->get<std::string>("ci_derivative", "packed");
  if (cfg.ci_derivative != "packed" && cfg.ci_derivative != "legacy")
    throw std::invalid_argument("smith_opt.ci_derivative must be packed or legacy");
  cfg.ci_fock_fold = sub->get<bool>("ci_fock_fold", false);
  cfg.ci_csf = sub->get<std::string>("ci_csf", "0");
  if (cfg.ci_csf != "0" && cfg.ci_csf != "1" && cfg.ci_csf != "check")
    throw std::invalid_argument("smith_opt.ci_csf must be 0, 1, or check");
  cfg.ci_csf_table = sub->get<std::string>("ci_csf_table", "");

  cfg.residual_dag_opt = sub->get<bool>("residual_dag_opt", false);
  cfg.deciq_dag_opt = sub->get<bool>("deciq_dag_opt", false);
  cfg.densityq_dag_opt = sub->get<bool>("densityq_dag_opt", false);
  cfg.rdag_fock = sub->get<bool>("rdag_fock", true);
  cfg.rdag_cse = sub->get<bool>("rdag_cse", true);
  cfg.rdag_gamma = sub->get<bool>("rdag_gamma", true);
  cfg.residual_fused_kernels = sub->get<bool>("residual_fused_kernels", false);
  if (sub->get_child_optional("density_deci_fused")) {
    cfg.density_deci_fused_set = true;
    cfg.density_deci_fused = sub->get<bool>("density_deci_fused", false);
  }
  cfg.diag_fock_tol = sub->get<double>("diag_fock_tol", 0.0);
  if (cfg.diag_fock_tol < 0.0 || !std::isfinite(cfg.diag_fock_tol))
    throw std::invalid_argument("smith_opt.diag_fock_tol must be finite and >= 0");
  cfg.diag_fock_debug = sub->get<bool>("diag_fock_debug", false);
  const int gamma_mb = sub->get<int>("residual_gamma_mb", 128);
  if (gamma_mb < 0)
    throw std::invalid_argument("smith_opt.residual_gamma_mb must be >= 0");
  cfg.residual_gamma_mb = static_cast<size_t>(gamma_mb);
  if (sub->get_child_optional("residual_gamma_coalesce")) {
    cfg.residual_gamma_coalesce = sub->get<bool>("residual_gamma_coalesce", false) ? 1 : 0;
  }
  cfg.residual_gamma_report = sub->get<bool>("residual_gamma_report", false);
  cfg.casa_fused = sub->get<bool>("casa_fused", false);
  cfg.casa_linear_rm = sub->get<bool>("casa_linear_rm", false);
  cfg.casa_gamma_cache = sub->get<bool>("casa_gamma_cache", false);
  cfg.smith_executor = sub->get<std::string>("smith_executor", "omp");
  if (cfg.smith_executor != "omp" && cfg.smith_executor != "std")
    throw std::invalid_argument("smith_opt.smith_executor must be omp or std");

  // Native RMA scratch pool config
  const std::shared_ptr<const PTree> rma = sub->get_child_optional("rma_scratch");
  if (rma) {
    cfg.rma_scratch_enabled = rma->get<bool>("enabled", true);
    cfg.rma_scratch_dir = rma->get<std::string>("dir", "/dev/shm");
    const long long min_b = rma->get<long long>("min_bytes", 8388608LL);
    if (min_b <= 0)
      throw std::invalid_argument("smith_opt.rma_scratch.min_bytes must be > 0");
    cfg.rma_scratch_min_bytes = static_cast<size_t>(min_b);
    cfg.rma_scratch_pool = rma->get<bool>("pool", true);
    if (rma->get_child_optional("pool_max_mb")) {
      cfg.rma_scratch_pool_max_mb_set = true;
      const long long max_mb = rma->get<long long>("pool_max_mb", 2048LL);
      if (max_mb < 0)
        throw std::invalid_argument("smith_opt.rma_scratch.pool_max_mb must be >= 0");
      cfg.rma_scratch_pool_max_mb = static_cast<size_t>(max_mb);
    } else {
      cfg.rma_scratch_pool_max_mb = 2048;
      cfg.rma_scratch_pool_max_mb_set = false;
    }
    cfg.rma_scratch_stats_detail = rma->get<bool>("stats_detail", false);
    cfg.rma_scratch_anon_thp = rma->get<std::string>("anon_thp", "auto");
    if (cfg.rma_scratch_anon_thp != "off" && cfg.rma_scratch_anon_thp != "auto" && cfg.rma_scratch_anon_thp != "on")
      throw std::invalid_argument("smith_opt.rma_scratch.anon_thp must be off, auto, or on");
    const long long anon_mb = rma->get<long long>("anon_max_mb", 256LL);
    if (anon_mb < 0)
      throw std::invalid_argument("smith_opt.rma_scratch.anon_max_mb must be >= 0");
    cfg.rma_scratch_anon_max_mb = static_cast<size_t>(anon_mb);
  } else {
    cfg.rma_scratch_enabled = true;
    cfg.rma_scratch_dir = "/dev/shm";
    cfg.rma_scratch_min_bytes = 8388608;
    cfg.rma_scratch_pool = true;
    cfg.rma_scratch_pool_max_mb = 2048;
    cfg.rma_scratch_pool_max_mb_set = false;
    cfg.rma_scratch_stats_detail = false;
    cfg.rma_scratch_anon_thp = "auto";
    cfg.rma_scratch_anon_max_mb = 256;
  }
  cfg.memory_residency = sub->get<std::string>("memory_residency", "auto");
  if (cfg.memory_residency != "off" && cfg.memory_residency != "auto" && cfg.memory_residency != "strict")
    throw std::invalid_argument("smith_opt.memory_residency must be off, auto, or strict");
  if (sub->get_child_optional("memory_residency_mb")) {
    const long long res_mb = sub->get<long long>("memory_residency_mb", 0LL);
    if (res_mb < 0)
      throw std::invalid_argument("smith_opt.memory_residency_mb must be >= 0");
    cfg.memory_residency_mb = static_cast<size_t>(res_mb);
    cfg.memory_residency_mb_set = true;
  }

  cfg.local_rma = sub->get<bool>("local_rma", true);
  cfg.ci_three_diagonal = sub->get<bool>("ci_three_diagonal", true);
  cfg.nocider_prune = sub->get<bool>("nocider_prune", true);
  cfg.orthogonal_norm = sub->get<std::string>("orthogonal_norm", "auto");
  if (cfg.orthogonal_norm != "off" && cfg.orthogonal_norm != "check" && cfg.orthogonal_norm != "auto")
    throw std::invalid_argument("smith_opt.orthogonal_norm must be off, check, or auto");
  cfg.state_parallel = sub->get<std::string>("state_parallel", "auto");
  if (cfg.state_parallel != "off" && cfg.state_parallel != "check" && cfg.state_parallel != "auto")
    throw std::invalid_argument("smith_opt.state_parallel must be off, check, or auto");
  cfg.state_teams = sub->get<int>("state_teams", 0);
  if (cfg.state_teams < 0)
    throw std::invalid_argument("smith_opt.state_teams must be >= 0");
  cfg.state_inner_threads = sub->get<int>("state_inner_threads", 0);
  if (cfg.state_inner_threads < 0)
    throw std::invalid_argument("smith_opt.state_inner_threads must be >= 0");
  if (sub->get_child_optional("state_memory_mb")) {
    cfg.state_memory_mb_set = true;
    const long long st_mb = sub->get<long long>("state_memory_mb", 8192LL);
    if (st_mb < 0)
      throw std::invalid_argument("smith_opt.state_memory_mb must be >= 0");
    cfg.state_memory_mb = static_cast<size_t>(st_mb);
  }
  cfg.state_memory_auto = sub->get<bool>("state_memory_auto", true);
  auto parse_phase_mem = [&](const char* key, size_t& out_mb, bool& out_set) {
    if (sub->get_child_optional(key)) {
      const long long v = sub->get<long long>(key, 0LL);
      if (v < 0)
        throw std::invalid_argument(std::string("smith_opt.") + key + " must be >= 0");
      out_mb = static_cast<size_t>(v);
      out_set = true;
    }
  };
  parse_phase_mem("pt2_state_memory_mb", cfg.pt2_state_memory_mb, cfg.pt2_state_memory_mb_set);
  parse_phase_mem("deci_state_memory_mb", cfg.deci_state_memory_mb, cfg.deci_state_memory_mb_set);
  parse_phase_mem("density_state_memory_mb", cfg.density_state_memory_mb, cfg.density_state_memory_mb_set);
  parse_phase_mem("dshift_state_memory_mb", cfg.dshift_state_memory_mb, cfg.dshift_state_memory_mb_set);
  cfg.state_check = sub->get<bool>("state_check", cfg.state_parallel == "check");

  cfg.lambda_recycle = sub->get<bool>("lambda_recycle", true);
  cfg.lambda_recycle_max_vecs = sub->get<int>("lambda_recycle_max_vecs", 6);
  if (cfg.lambda_recycle_max_vecs < 0)
    throw std::invalid_argument("smith_opt.lambda_recycle_max_vecs must be >= 0");
  if (sub->get_child_optional("lambda_recycle_mb")) {
    const long long r_mb = sub->get<long long>("lambda_recycle_mb", 0LL);
    if (r_mb < 0)
      throw std::invalid_argument("smith_opt.lambda_recycle_mb must be >= 0");
    cfg.lambda_recycle_mb = static_cast<size_t>(r_mb);
    cfg.lambda_recycle_mb_set = true;
  }
  cfg.aibj_schur = sub->get<std::string>("aibj_schur", "auto");
  if (cfg.aibj_schur != "off" && cfg.aibj_schur != "auto" &&
      cfg.aibj_schur != "on" && cfg.aibj_schur != "check")
    throw std::invalid_argument("smith_opt.aibj_schur must be off, auto, on, or check");
  cfg.aibj_schur_min_pct = sub->get<double>("aibj_schur_min_pct", 15.0);
  if (!std::isfinite(cfg.aibj_schur_min_pct) || cfg.aibj_schur_min_pct < 0.0 || cfg.aibj_schur_min_pct > 100.0)
    throw std::invalid_argument("smith_opt.aibj_schur_min_pct must be in [0, 100]");
  const long long schur_min_el = sub->get<long long>("aibj_schur_min_elems", 262144LL);
  if (schur_min_el < 0)
    throw std::invalid_argument("smith_opt.aibj_schur_min_elems must be >= 0");
  cfg.aibj_schur_min_elems = static_cast<size_t>(schur_min_el);
  cfg.v2_plan_cache = sub->get<bool>("v2_plan_cache", true);
  cfg.v2_persistent_omp = sub->get<bool>("v2_persistent_omp", true);
  cfg.orth_residual = sub->get<std::string>("orth_residual", "auto");
  if (cfg.orth_residual != "off" && cfg.orth_residual != "auto" &&
      cfg.orth_residual != "on" && cfg.orth_residual != "check")
    throw std::invalid_argument("smith_opt.orth_residual must be off, auto, on, or check");
  cfg.orth_residual_verify = sub->get<bool>("orth_residual_verify", true);
  cfg.orth_residual_verify_cond = sub->get<double>("orth_residual_verify_cond", 1.0e12);
  if (!std::isfinite(cfg.orth_residual_verify_cond) || cfg.orth_residual_verify_cond < 0.0)
    throw std::invalid_argument("smith_opt.orth_residual_verify_cond must be finite and >= 0");
  cfg.lambda_batch = sub->get<std::string>("lambda_batch", "auto");
  if (cfg.lambda_batch != "off" && cfg.lambda_batch != "auto" &&
      cfg.lambda_batch != "on" && cfg.lambda_batch != "check")
    throw std::invalid_argument("smith_opt.lambda_batch must be off, auto, on, or check");
  cfg.ci_contract_batch = sub->get<std::string>("ci_contract_batch", "auto");
  if (cfg.ci_contract_batch != "off" && cfg.ci_contract_batch != "auto" &&
      cfg.ci_contract_batch != "on" && cfg.ci_contract_batch != "check")
    throw std::invalid_argument("smith_opt.ci_contract_batch must be off, auto, on, or check");

  return cfg;
}

inline size_t mib_to_bytes_clamped(const size_t mb) noexcept {
  constexpr size_t scale = 1024ull * 1024ull;
  if (mb >= std::numeric_limits<size_t>::max() / scale)
    return std::numeric_limits<size_t>::max();
  return mb * scale;
}

// Single source of truth for whether newly allocated RMAWindows use local non-MPI storage (P0-2).
inline bool local_rma_active(const SmithOptConfig& cfg = active_config()) noexcept {
  return cfg.enabled && cfg.local_rma && mpi__ && mpi__->world_size() == 1 && mpi__->size() == 1;
}

// Eligibility for pure host-memory state parallelism (no RMAWindow allocation/access inside workers),
// such as independent local matrix eigenproblems in Denom_SSSR or direct4/CSF contractions.
inline bool can_parallel_local_states(const SmithOptConfig& cfg, const int n_jobs = 2) noexcept {
  return cfg.enabled && cfg.state_parallel != "off" && n_jobs > 1 &&
         mpi__ && mpi__->world_size() == 1 && mpi__->size() == 1;
}

// Centralized P0-2 eligibility gate for ALL RMAWindow/Tensor-allocating state-parallel paths:
// requires single world rank, active local_rma (so worker allocations never issue concurrent
// MPI_Win_create/allocate/free), and all pre-existing shared RMA windows to be local.
inline bool can_parallel_smith_states(const SmithOptConfig& cfg,
                                      const bool shared_windows_are_local = true,
                                      const int n_jobs = 2) noexcept {
  return can_parallel_local_states(cfg, n_jobs) && cfg.local_rma && shared_windows_are_local;
}

// Duck-typed shared-window locality predicates for SMITH Tensor / MultiTensor / Vec<Tensor>.
template <typename TensorPtr>
inline bool tensor_window_is_local(const TensorPtr& t) {
  return !t || !t->allocated() || t->storage_window().is_local_storage();
}

template <typename MultiTensorPtr>
inline bool multitensor_windows_are_local(const MultiTensorPtr& mt) {
  if (!mt) return true;
  for (size_t i = 0; i < mt->nref(); ++i) {
    if (!tensor_window_is_local(mt->at(i))) return false;
  }
  return true;
}

template <typename VecOfMultiTensorPtr>
inline bool multitensor_vec_windows_are_local(const VecOfMultiTensorPtr& vec) {
  for (const auto& mt : vec) {
    if (!multitensor_windows_are_local(mt)) return false;
  }
  return true;
}

template <typename TensorMapPtr>
inline bool tensor_map_windows_are_local(const TensorMapPtr& map_ptr) {
  if (!map_ptr) return true;
  for (const auto& kv : *map_ptr) {
    if (!tensor_window_is_local(kv.second)) return false;
  }
  return true;
}

inline size_t residency_limit_bytes(const SmithOptConfig& cfg) noexcept {
  return cfg.memory_residency_mb_set ? mib_to_bytes_clamped(cfg.memory_residency_mb) : 0;
}

// Phase-specific extra-worker memory budget (B9 / P1-2 / P1-4 / Wave 5 residency planner):
// 1. Explicit per-phase JSON override (*_state_memory_mb) wins if set.
// 2. Explicit global state_memory_mb wins if set (0 => strictly 0 extra worker bytes).
// 3. Otherwise, when enabled && state_memory_auto, uses kernel cgroup/host memory headroom
//    minus safety margin and (worker_bytes + extra_reserved_bytes), accounting for baseline
//    worker 0 peak + phase-shared allocations so large systems (Stilbene SA5 PT2, TZ deci/density,
//    TPE) scale safely without being wrongly blocked by a flat 8 GiB cap or OOMing 128 GiB jobs.
inline size_t state_memory_budget_bytes(const SmithOptConfig& cfg,
                                        const StateMemoryPhase phase,
                                        const size_t worker_bytes = 0,
                                        const size_t extra_reserved_bytes = 0) noexcept {
  const size_t reserved = (worker_bytes > std::numeric_limits<size_t>::max() - extra_reserved_bytes)
      ? std::numeric_limits<size_t>::max()
      : (worker_bytes + extra_reserved_bytes);
  auto clamp_strict = [&](const size_t explicit_bytes) noexcept -> size_t {
    if (!cfg.enabled || cfg.memory_residency != "strict") return explicit_bytes;
    const auto plan = ::bagel::thread_budget::query_residency_plan(
        cfg.rma_scratch_enabled ? cfg.rma_scratch_dir : std::string(),
        residency_limit_bytes(cfg), /*force_refresh=*/false);
    if (plan.hard_limit_bytes == 0) return explicit_bytes;
    const size_t safe_extra = (plan.headroom_bytes > reserved) ? (plan.headroom_bytes - reserved) : 0;
    return std::min<size_t>(explicit_bytes, safe_extra);
  };

  if (phase == StateMemoryPhase::PT2Solver && cfg.pt2_state_memory_mb_set)
    return clamp_strict(mib_to_bytes_clamped(cfg.pt2_state_memory_mb));
  if (phase == StateMemoryPhase::Deci && cfg.deci_state_memory_mb_set)
    return clamp_strict(mib_to_bytes_clamped(cfg.deci_state_memory_mb));
  if (phase == StateMemoryPhase::PT2Density && cfg.density_state_memory_mb_set)
    return clamp_strict(mib_to_bytes_clamped(cfg.density_state_memory_mb));
  if (phase == StateMemoryPhase::DShift && cfg.dshift_state_memory_mb_set)
    return clamp_strict(mib_to_bytes_clamped(cfg.dshift_state_memory_mb));

  if (cfg.state_memory_mb_set)
    return clamp_strict(mib_to_bytes_clamped(cfg.state_memory_mb));

  const size_t fallback_bytes = mib_to_bytes_clamped(cfg.state_memory_mb);
  if (!cfg.enabled || !cfg.state_memory_auto)
    return fallback_bytes;

  const bool rma_phase =
      (phase == StateMemoryPhase::General || phase == StateMemoryPhase::Source ||
       phase == StateMemoryPhase::Heff || phase == StateMemoryPhase::PT2Solver ||
       phase == StateMemoryPhase::PT2Density || phase == StateMemoryPhase::Deci);
  const bool uses_anon_thp =
      rma_phase && local_rma_active(cfg) && cfg.rma_scratch_enabled && (cfg.rma_scratch_anon_thp != "off");
  if (cfg.memory_residency != "off" && (uses_anon_thp || !rma_phase)) {
    const auto plan = ::bagel::thread_budget::query_residency_plan(
        (rma_phase && cfg.rma_scratch_enabled) ? cfg.rma_scratch_dir : std::string(),
        residency_limit_bytes(cfg), /*force_refresh=*/false);
    if (plan.hard_limit_bytes > 0) {
      return (plan.headroom_bytes > reserved) ? (plan.headroom_bytes - reserved) : 0;
    }
  }
  const std::string scratch_dir =
      (rma_phase && cfg.rma_scratch_enabled && !uses_anon_thp) ? cfg.rma_scratch_dir : std::string();
  return ::bagel::thread_budget::available_extra_worker_bytes(reserved, fallback_bytes, scratch_dir);
}

}  // namespace smith_opt
}  // namespace bagel

#endif  // BAGEL_SMITH_SMITH_OPT_CONFIG_H
