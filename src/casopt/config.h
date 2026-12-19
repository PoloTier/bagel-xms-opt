#ifndef CASSCF_OPT_CASOPT_CONFIG_H
#define CASSCF_OPT_CASOPT_CONFIG_H

#include <src/util/input/input.h>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace bagel {
namespace casopt {

struct CasOptConfig {
  bool enabled = false;
  bool profile = false;

  // DF storage & exact macro caching
  std::string df_store = "native";       // "native" | "packed_whitened"
  int df_aux_tile = 32;
  int df_pair_tile = 2048;
  int memory_mib = 8192;
  bool memory_mib_set = false;
  bool active_cache = false;

  // Denominator
  std::string denominator = "native";    // "native" | "exact_batched" | "fock_diagonal"

  // Micro-Hessian exchange backend
  std::string hessian = "native";        // "native" | "df_projected" | "thc"

  // Macro optimizer model
  std::string optimizer_model = "orbital_ah"; // "auto" | "orbital_ah" | "so_sci_lbfgs" | "relaxed_ah" | "riemannian_lbfgs"
  bool adaptive_micro = false;
  double micro_eta_min = 0.02;
  double micro_eta_max = 0.15;
  int micro_early_budget = 8;
  double trust_radius = 0.4;
  double trust_radius_max = 0.8;
  double trust_accept = 0.10;
  int lbfgs_memory = 10;
  int ci_dense_limit = 1500;
  int ci_csf_limit = 25000;
  double ci_gap_floor = 1.0e-6;
  double ci_schur_grad_thresh = 5.0e-3;
  double ci_krylov_rtol = 1.0e-3;
  bool ci_krylov_rtol_set = false;
  int ci_krylov_maxiter = 16;
  int ci_krylov_recycle = 48;
  bool exact_final = true;
  bool adaptive_fci_thresh = false;

  // ISDF/THC micro-Hessian & Z-preconditioner settings
  int thc_rank = 5;
  double thc_fit_rcond = 1.0e-10;
  int thc_grid_nr = 50;
  int thc_grid_ntheta = 10;
  int thc_grid_nphi = 20;
  bool thc_check_symmetry = true;
  double thc_symmetry_tol = 1.0e-11;

  // Z-CASSCF (CPCASSCF) settings — strictly JSON-controlled, zero getenv()!
  std::string z_operator = "native";          // "native" | "df_cached"
  std::string z_solver = "linear_rm";         // "linear_rm" | "fgmres"
  std::string z_batch = "off";                // "auto" | "on" | "off" | "check"
  std::string z_preconditioner = "diagonal";  // "diagonal" | "thc"
  int z_restart = 16;
  int z_inner_maxiter = 20;
  double z_inner_rtol = 0.1;
  double z_cycle_drop = 1.0e-3;
  bool z_verify_residual = true;
  bool z_profile = false;
  std::string z_csf_table = "";
  std::string z_trial_reuse = "auto";         // "auto" | "on" | "off"
  size_t z_csf_row_tile = 128;
  size_t z_trial_max_bytes = std::numeric_limits<size_t>::max();
  bool z_csf_row_profile = false;
  bool z_csf_check = false;
  bool z_det_audit = false;
  bool z_refine = false;
  bool z_csf_krylov = false;
  bool z_response_cache = false;
  bool z_kh_cache = false;
  bool z_allow_unconverged = false;
  // Opt-in multi-root flat batched CSF sigma; default false keeps per-root working
  // sets L3-resident while reusing csf_sigma::cached_operator(table).
  bool csf_sigma_batch = false;
  // L3-resident team-parallel multi-root NativeCSF sigma (active when csf_sigma_batch=false).
  bool csf_sigma_team = true;
  // Print CI vectors into casscf.log on every intermediate CASSCF macro-iteration (default false: converged step only).
  bool print_ci_all_iters = false;
};

inline CasOptConfig parse_config(const std::shared_ptr<const PTree>& method_idata) {
  CasOptConfig cfg;
  if (!method_idata) return cfg;
  const std::shared_ptr<const PTree> sub = method_idata->get_child_optional("casscf_opt");
  if (!sub) return cfg;

  cfg.enabled = sub->get<bool>("enabled", true);
  if (!cfg.enabled) return cfg;

  cfg.profile = sub->get<bool>("profile", false);
  cfg.df_store = sub->get<std::string>("df_store", "packed_whitened");
  cfg.df_aux_tile = std::max(1, sub->get<int>("df_aux_tile", 32));
  cfg.df_pair_tile = std::max(64, sub->get<int>("df_pair_tile", 2048));
  if (sub->get_child_optional("memory_mib")) {
    cfg.memory_mib_set = true;
    cfg.memory_mib = std::max(512, sub->get<int>("memory_mib", 8192));
  } else {
    cfg.memory_mib_set = false;
    cfg.memory_mib = 8192;
  }
  cfg.active_cache = sub->get<bool>("active_cache", true);

  cfg.denominator = sub->get<std::string>("denominator", "exact_batched");
  cfg.hessian = sub->get<std::string>("hessian", "df_projected");
  cfg.optimizer_model = sub->get<std::string>("optimizer_model", "auto");
  cfg.adaptive_micro = sub->get<bool>("adaptive_micro", true);
  cfg.micro_eta_min = sub->get<double>("micro_eta_min", 0.02);
  cfg.micro_eta_max = sub->get<double>("micro_eta_max", 0.15);
  cfg.micro_early_budget = std::max(1, sub->get<int>("micro_early_budget", 8));
  cfg.trust_radius = sub->get<double>("trust_radius", 0.4);
  cfg.trust_radius_max = sub->get<double>("trust_radius_max", 0.8);
  cfg.trust_accept = sub->get<double>("trust_accept", 0.10);
  cfg.lbfgs_memory = std::max(2, sub->get<int>("lbfgs_memory", 10));
  cfg.ci_dense_limit = std::max(16, sub->get<int>("ci_dense_limit", 1500));
  cfg.ci_csf_limit = std::max(16, sub->get<int>("ci_csf_limit", 25000));
  cfg.ci_gap_floor = sub->get<double>("ci_gap_floor", 1.0e-6);
  cfg.ci_schur_grad_thresh = sub->get<double>("ci_schur_grad_thresh", 5.0e-3);
  cfg.ci_krylov_rtol_set = static_cast<bool>(sub->get_child_optional("ci_krylov_rtol"));
  cfg.ci_krylov_rtol = sub->get<double>("ci_krylov_rtol", 1.0e-3);
  cfg.ci_krylov_maxiter = std::max(4, sub->get<int>("ci_krylov_maxiter", 16));
  cfg.ci_krylov_recycle = std::max(0, sub->get<int>("ci_krylov_recycle", 48));
  cfg.exact_final = sub->get<bool>("exact_final", true);
  // Default false: empirically on SA8 Oxazole early inexact FCI perturbs O(r) RDM/natural-orbital
  // gradients (+3.0s slower CASSCF & dE_pt2=3.5e-9); kept as opt-in JSON knob with tight 1e-6 cap.
  cfg.adaptive_fci_thresh = sub->get<bool>("adaptive_fci_thresh", false);

  cfg.thc_rank = std::max(1, sub->get<int>("thc_rank", 5));
  cfg.thc_fit_rcond = sub->get<double>("thc_fit_rcond", 1.0e-10);
  cfg.thc_grid_nr = std::max(10, sub->get<int>("thc_grid_nr", 50));
  cfg.thc_grid_ntheta = std::max(4, sub->get<int>("thc_grid_ntheta", 10));
  cfg.thc_grid_nphi = std::max(8, sub->get<int>("thc_grid_nphi", 20));
  cfg.thc_check_symmetry = sub->get<bool>("thc_check_symmetry", true);
  cfg.thc_symmetry_tol = sub->get<double>("thc_symmetry_tol", 1.0e-11);

  cfg.z_operator = sub->get<std::string>("z_operator", "df_cached");
  cfg.z_solver = sub->get<std::string>("z_solver", "linear_rm");
  cfg.z_batch = sub->get<std::string>("z_batch", "auto");
  cfg.z_preconditioner = sub->get<std::string>("z_preconditioner", "diagonal");
  cfg.z_restart = std::max(2, sub->get<int>("z_restart", 16));
  cfg.z_inner_maxiter = std::max(1, sub->get<int>("z_inner_maxiter", 20));
  cfg.z_inner_rtol = sub->get<double>("z_inner_rtol", 0.1);
  cfg.z_cycle_drop = sub->get<double>("z_cycle_drop", 1.0e-3);
  cfg.z_verify_residual = sub->get<bool>("z_verify_residual", true);
  cfg.z_profile = sub->get<bool>("z_profile", cfg.profile);
  cfg.z_csf_table = sub->get<std::string>("z_csf_table", "");
  cfg.z_trial_reuse = sub->get<std::string>("z_trial_reuse", "auto");
  const int row_tile = sub->get<int>("z_csf_row_tile", 128);
  if (row_tile < 1) throw std::invalid_argument("casscf_opt.z_csf_row_tile must be >= 1");
  cfg.z_csf_row_tile = static_cast<size_t>(row_tile);
  const int ws_mib = sub->get<int>("z_workspace_mib", -1);
  if (ws_mib > 0) cfg.z_trial_max_bytes = static_cast<size_t>(ws_mib) * 1024ULL * 1024ULL;
  cfg.z_csf_row_profile = sub->get<bool>("z_csf_row_profile", false);
  cfg.z_csf_check = sub->get<bool>("z_csf_check", false);
  cfg.z_det_audit = sub->get<bool>("z_det_audit", false);
  cfg.z_refine = sub->get<bool>("z_refine", false);
  cfg.z_csf_krylov = sub->get<bool>("z_csf_krylov", false);
  cfg.z_response_cache = sub->get<bool>("z_response_cache", true);
  cfg.z_kh_cache = sub->get<bool>("z_kh_cache", true);
  cfg.z_allow_unconverged = sub->get<bool>("z_allow_unconverged", false);
  cfg.csf_sigma_batch = sub->get<bool>("csf_sigma_batch", false);
  cfg.csf_sigma_team = sub->get<bool>("csf_sigma_team", true);
  cfg.print_ci_all_iters = sub->get<bool>("print_ci_all_iters", false);

  // Strict enum validation
  if (cfg.df_store != "native" && cfg.df_store != "packed_whitened")
    throw std::invalid_argument("casscf_opt.df_store invalid: " + cfg.df_store);
  if (cfg.denominator != "native" && cfg.denominator != "exact_batched" && cfg.denominator != "fock_diagonal")
    throw std::invalid_argument("casscf_opt.denominator invalid: " + cfg.denominator);
  if (cfg.hessian != "native" && cfg.hessian != "df_projected" && cfg.hessian != "thc")
    throw std::invalid_argument("casscf_opt.hessian invalid: " + cfg.hessian);
  if (cfg.optimizer_model != "auto" && cfg.optimizer_model != "orbital_ah" && cfg.optimizer_model != "so_sci_lbfgs" &&
      cfg.optimizer_model != "relaxed_ah" && cfg.optimizer_model != "riemannian_lbfgs")
    throw std::invalid_argument("casscf_opt.optimizer_model invalid: " + cfg.optimizer_model);
  if (!(cfg.ci_krylov_rtol > 0.0 && cfg.ci_krylov_rtol < 1.0))
    throw std::invalid_argument("casscf_opt.ci_krylov_rtol must be in (0, 1)");
  if (!(cfg.ci_schur_grad_thresh >= 0.0))
    throw std::invalid_argument("casscf_opt.ci_schur_grad_thresh must be >= 0");
  if (cfg.optimizer_model == "riemannian_lbfgs")
    throw std::invalid_argument("casscf_opt.optimizer_model='riemannian_lbfgs' is not implemented");
  if (cfg.z_operator != "native" && cfg.z_operator != "df_cached")
    throw std::invalid_argument("casscf_opt.z_operator invalid: " + cfg.z_operator);
  if (cfg.z_solver != "linear_rm" && cfg.z_solver != "fgmres")
    throw std::invalid_argument("casscf_opt.z_solver invalid: " + cfg.z_solver);
  if (cfg.z_batch != "auto" && cfg.z_batch != "on" && cfg.z_batch != "off" && cfg.z_batch != "check")
    throw std::invalid_argument("casscf_opt.z_batch invalid: " + cfg.z_batch);
  if (cfg.z_preconditioner != "diagonal" && cfg.z_preconditioner != "thc")
    throw std::invalid_argument("casscf_opt.z_preconditioner invalid: " + cfg.z_preconditioner);
  if (cfg.z_trial_reuse != "auto" && cfg.z_trial_reuse != "on" && cfg.z_trial_reuse != "off")
    throw std::invalid_argument("casscf_opt.z_trial_reuse invalid: " + cfg.z_trial_reuse);
  if (!(cfg.z_cycle_drop > 0.0 && cfg.z_cycle_drop <= 1.0))
    throw std::invalid_argument("casscf_opt.z_cycle_drop must be in (0, 1]");

  return cfg;
}

}  // namespace casopt
}  // namespace bagel

#endif  // CASSCF_OPT_CASOPT_CONFIG_H
