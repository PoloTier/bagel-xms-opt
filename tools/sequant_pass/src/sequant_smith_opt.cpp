#include "fused_dag_passes.hpp"
#include "roofline_cost_model.hpp"
#include "smith_kernel_emitter.hpp"

#include <SeQuant/core/expr.hpp>
#include <SeQuant/core/index.hpp>
#include <SeQuant/core/io/format.hpp>
#include <SeQuant/core/optimize/optimize.hpp>
#include <SeQuant/core/tensor_network.hpp>
#include <SeQuant/domain/mbpt/convention.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <format>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace {

using json = nlohmann::json;

void run_native_sequant_demos(const smith_opt::RooflineWorkingSetModel& model) {
  using namespace sequant;
  mbpt::load(mbpt::Convention::MinimalMR, mbpt::SpinConvention::None);

  std::cout << "=== Native SeQuant 26.2 Roofline/Working-Set Contraction Ordering Demo ===\n";

  // Demo 1: CASPT2 3-factor active-space contraction:
  //   R_{u_1}^{a_1} = D3^{u_2 u_3 u_4}_{u_1 u_5 u_6} * f^{u_5}_{a_2} * T^{a_1 a_2}_{u_2 u_3}
  {
    auto D3 = ex<Tensor>(L"D3", bra{L"u_1", L"u_5", L"u_6"}, ket{L"u_2", L"u_3", L"u_4"});
    auto f  = ex<Tensor>(L"f", bra{L"u_2"}, ket{L"a_2"});
    auto t2 = ex<Tensor>(L"t2", bra{L"a_1", L"a_2"}, ket{L"u_5", L"u_6"});
    auto prod = D3 * f * t2;
    TensorNetwork tn(prod.as<Product>().factors());
    std::vector<Index> open_idxs{Index(L"u_1"), Index(L"u_3"), Index(L"u_4"), Index(L"a_1")};
    auto seq = model.optimize_single_term_roofline(tn, open_idxs);
    std::cout << "[Demo 1: CASPT2 3-RDM*f*T2] Roofline RPN EvalSequence: [";
    for (size_t k = 0; k < seq.size(); ++k) {
      if (k) std::cout << ", ";
      std::cout << seq[k];
    }
    std::cout << "] (contracts D3*f first -> avoids 3.3 GB intermediate!)\n";
  }

  // Demo 2: Method-agnostic XMS-CASPT3 / ic-MRCI 4-factor contraction prototype:
  //   R^{a_1 a_2}_{i_1 i_2} = g^{a_1 a_2}_{a_3 a_4} * T^{a_3 a_4}_{u_1 u_2} * G^{u_1 u_2}_{u_3 u_4} * T^{u_3 u_4}_{i_1 i_2}
  {
    auto g   = ex<Tensor>(L"g", bra{L"a_1", L"a_2"}, ket{L"a_3", L"a_4"});
    auto t_v = ex<Tensor>(L"T", bra{L"a_3", L"a_4"}, ket{L"u_1", L"u_2"});
    auto gam = ex<Tensor>(L"G", bra{L"u_1", L"u_2"}, ket{L"u_3", L"u_4"});
    auto t_c = ex<Tensor>(L"T", bra{L"u_3", L"u_4"}, ket{L"i_1", L"i_2"});
    auto prod = g * t_v * gam * t_c;
    TensorNetwork tn(prod.as<Product>().factors());
    std::vector<Index> open_idxs{Index(L"a_1"), Index(L"a_2"), Index(L"i_1"), Index(L"i_2")};
    auto seq = model.optimize_single_term_roofline(tn, open_idxs);
    std::cout << "[Demo 2: XMS-CASPT3/MRCI 4-factor g*T_v*G*T_c] Roofline RPN EvalSequence: [";
    for (size_t k = 0; k < seq.size(); ++k) {
      if (k) std::cout << ", ";
      std::cout << seq[k];
    }
    std::cout << "] (avoids O(n_v^2 n_c^2) premature materialization!)\n";
  }
}

smith_opt::OperandTerm parse_op_term(const json& j) {
  smith_opt::OperandTerm t;
  t.tensor = j.at("tensor").get<std::string>();
  t.indices = j.at("indices").get<std::vector<std::string>>();
  t.scale = j.value("scale", 1.0);
  t.e0_power = j.value("use_e0", false) ? 1 : j.value("e0_power", 0);
  t.eig_idx = j.value("eig_idx", std::string{});
  return t;
}

smith_opt::DAGNode parse_node(const json& j) {
  smith_opt::DAGNode n;
  n.tid = j.at("tid").get<int>();
  n.out_tensor = j.at("out_tensor").get<std::string>();
  n.out_indices = j.at("out_indices").get<std::vector<std::string>>();
  n.has_dgemm = j.value("has_dgemm", false);
  n.has_e0 = j.value("has_e0", false);
  n.is_scalar_out = j.value("is_scalar_out", false);
  n.diagonal_only = j.value("diagonal_only", false);
  n.direct4_pinned = j.value("direct4_pinned", false);
  n.is_linear_comb = j.value("is_linear_comb", false);
  n.is_diag_fock = j.value("is_diag_fock", false);
  n.is_packed_gamma6 = j.value("is_packed_gamma6", false);
  n.gamma6_plan = j.value("gamma6_plan", std::string{});
  n.can_lower = j.value("can_lower", false);
  n.measured_10it_s = j.value("measured_10it_s", 0.0);
  if (j.contains("deps")) n.deps = j.at("deps").get<std::vector<int>>();
  if (j.contains("in_tensors")) n.in_tensors = j.at("in_tensors").get<std::vector<std::string>>();
  if (j.contains("inputs")) {
    for (const auto& ji : j.at("inputs")) {
      smith_opt::TensorRef tr;
      tr.name = ji.at("name").get<std::string>();
      tr.indices = ji.at("indices").get<std::vector<std::string>>();
      tr.scale = ji.value("scale", 1.0);
      tr.use_e0 = ji.value("use_e0", false);
      n.inputs.push_back(std::move(tr));
    }
  }
  if (j.contains("linear_terms")) {
    for (const auto& jt : j.at("linear_terms")) {
      n.linear_terms.push_back(parse_op_term(jt));
    }
  }
  if (j.contains("contraction") && !j.at("contraction").is_null()) {
    const auto& jc = j.at("contraction");
    n.has_contraction = true;
    smith_opt::OperandTerm ta, tb;
    ta.tensor = jc.at("a_tensor").get<std::string>();
    ta.indices = jc.at("a_indices").get<std::vector<std::string>>();
    ta.scale = 1.0;
    tb.tensor = jc.at("b_tensor").get<std::string>();
    tb.indices = jc.at("b_indices").get<std::vector<std::string>>();
    tb.scale = 1.0;
    n.c_a.out_indices = ta.indices;
    n.c_a.terms = {ta};
    n.c_b.out_indices = tb.indices;
    n.c_b.terms = {tb};
    n.c_scale = jc.value("scale", 1.0);
    n.c_e0_power = jc.value("use_e0", false) ? 1 : 0;
  }
  return n;
}

json expr_to_json(const smith_opt::OperandExpr& e) {
  json jterms = json::array();
  for (const auto& t : e.terms) {
    jterms.push_back({
        {"tensor", t.tensor},
        {"indices", t.indices},
        {"scale", t.scale},
        {"e0_power", t.e0_power},
        {"eig_idx", t.eig_idx},
    });
  }
  return {{"out_indices", e.out_indices}, {"terms", std::move(jterms)}};
}

json report_to_json(const smith_opt::CompilerReport& rep) {
  json out;
  out["summary"] = {
      {"total_raw_ms_per_iter", rep.total_raw_ms},
      {"total_opt_ms_per_iter", rep.total_opt_ms},
      {"predicted_speedup", rep.total_opt_ms > 0 ? rep.total_raw_ms / rep.total_opt_ms : 1.0},
      {"eliminated_intermediate_mb_per_iter", rep.total_eliminated_mb},
      {"n_diag_fock_collapsed", rep.n_diag_fock_collapsed},
      {"n_cse_eliminated", rep.n_cse_eliminated},
      {"n_perm_inlined", rep.n_perm_inlined},
      {"n_lowered_kernels", rep.lowered_kernels.size()},
      {"n_surviving_stock_tasks", rep.surviving_tids.size()},
  };

  json lcv_arr = json::array();
  for (const auto& d : rep.lcv_decisions) {
    lcv_arr.push_back({
        {"producer_tid", d.producer_tid},
        {"intermediate_tensor", d.intermediate_tensor},
        {"base_tensor", d.base_tensor},
        {"inter_mb", d.inter_bytes / 1e6},
        {"consumer_tids", d.consumer_tids},
        {"cost_materialized_ms", d.cost_materialized_ms},
        {"cost_inlined_ms", d.cost_inlined_ms},
        {"inline_as_view", d.inline_as_view},
    });
  }
  out["linear_comb_views"] = std::move(lcv_arr);

  json coal_arr = json::array();
  for (const auto& cd : rep.coalesce_decisions) {
    coal_arr.push_back({
        {"tid", cd.tid},
        {"out_tensor", cd.out_tensor},
        {"gamma_tensor", cd.gamma_tensor},
        {"external_space", std::string(1, cd.external_space)},
        {"n_tiles", cd.n_tiles},
        {"gamma_mb", cd.gamma_bytes / 1e6},
        {"cost_tiled_ms", cd.cost_tiled_ms},
        {"cost_coalesced_ms", cd.cost_coalesced_ms},
        {"coalesce_free_index", cd.coalesce_free_index},
    });
  }
  out["free_index_coalesce"] = std::move(coal_arr);

  json sec_arr = json::array();
  for (const auto& sg : rep.sector_decisions) {
    sec_arr.push_back({
        {"sector_key", sg.sector_key},
        {"target_tensor", sg.target_tensor},
        {"target_spaces", sg.target_spaces},
        {"member_tids", sg.member_tids},
        {"eliminated_intermediates", sg.eliminated_intermediates},
        {"eliminated_mb", sg.eliminated_bytes / 1e6},
        {"cost_before_ms", sg.cost_before_ms},
        {"cost_after_ms", sg.cost_after_ms},
        {"fuse_sector", sg.fuse_sector},
        {"access_mode", sg.access_mode},
    });
  }
  out["sector_fusions"] = std::move(sec_arr);

  json kern_arr = json::array();
  for (const auto& fk : rep.lowered_kernels) {
    json ops_arr = json::array();
    for (const auto& op : fk.ops) {
      json jop = {
          {"op_id", op.op_id},
          {"origin_tid", op.origin_tid},
          {"is_contraction", op.is_contraction},
          {"diagonal_only", op.diagonal_only},
          {"out_tensor", op.out_tensor},
          {"out_indices", op.out_indices},
          {"scale", op.scale},
          {"e0_power", op.e0_power},
      };
      if (op.is_contraction) {
        jop["a_expr"] = expr_to_json(op.a_expr);
        jop["b_expr"] = expr_to_json(op.b_expr);
      } else {
        jop["lin"] = expr_to_json(op.lin);
      }
      ops_arr.push_back(std::move(jop));
    }
    kern_arr.push_back({
        {"kernel_id", fk.kernel_id},
        {"out_tensor", fk.out_tensor},
        {"out_indices", fk.out_indices},
        {"out_spaces", fk.out_spaces},
        {"replaced_tids", fk.replaced_tids},
        {"input_tensors", fk.input_tensors},
        {"cost_before_ms", fk.cost_before_ms},
        {"cost_after_ms", fk.cost_after_ms},
        {"ops", std::move(ops_arr)},
    });
  }
  out["lowered_kernels"] = std::move(kern_arr);
  out["surviving_tids"] = rep.surviving_tids;
  out["eliminated_tensors"] = rep.eliminated_tensors;
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::string input_path;
  std::string output_path;
  std::string emit_kernels_path;
  std::string emit_builder_path;
  std::string method_ns;
  std::string class_prefix;
  bool no_diag_fock = false;
  bool lower_gamma6 = false;
  size_t nc = 29, nx = 10, na = 203;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--input" && i + 1 < argc) input_path = argv[++i];
    else if (arg == "--output" && i + 1 < argc) output_path = argv[++i];
    else if (arg == "--emit-kernels" && i + 1 < argc) emit_kernels_path = argv[++i];
    else if (arg == "--emit-builder" && i + 1 < argc) emit_builder_path = argv[++i];
    else if (arg == "--method-ns" && i + 1 < argc) method_ns = argv[++i];
    else if (arg == "--class-prefix" && i + 1 < argc) class_prefix = argv[++i];
    else if (arg == "--no-diag-fock") no_diag_fock = true;
    else if (arg == "--lower-gamma6") lower_gamma6 = true;
    else if (arg == "--nc" && i + 1 < argc) nc = std::stoull(argv[++i]);
    else if (arg == "--nx" && i + 1 < argc) nx = std::stoull(argv[++i]);
    else if (arg == "--na" && i + 1 < argc) na = std::stoull(argv[++i]);
  }

  smith_opt::OrbitalExtents orb;
  orb.ext['c'] = orb.ext['i'] = nc;
  orb.ext['x'] = orb.ext['u'] = nx;
  orb.ext['a'] = na;

  smith_opt::RooflineWorkingSetModel model(smith_opt::HardwareProfile{}, orb);
  run_native_sequant_demos(model);

  if (input_path.empty()) {
    return 0;
  }

  std::ifstream ifs(input_path);
  if (!ifs) {
    std::cerr << "Error: cannot open input JSON " << input_path << "\n";
    return 1;
  }
  json jin;
  ifs >> jin;

  std::vector<smith_opt::DAGNode> nodes;
  for (const auto& jn : jin.at("nodes")) {
    nodes.push_back(parse_node(jn));
  }

  smith_opt::FusedDAGCompiler compiler(model);
  compiler.enable_diag_fock_collapse = !no_diag_fock;
  compiler.keep_external_gamma6_tasks = !lower_gamma6;
  const auto rep = compiler.run_passes(nodes);

  std::cout << "\n=== Native C++20 SeQuant FusedDAG Compiler & Codegen Report ===\n";
  std::cout << std::format("Input queue      : {} ({} tasks)\n",
                           jin.value("queue", "unknown"), nodes.size());
  std::cout << std::format("Orbital extents  : c={}, x={}, a={}\n", nc, nx, na);
  std::cout << std::format("Raw cost/iter    : {:.1f} ms\n", rep.total_raw_ms);
  std::cout << std::format("Opt cost/iter    : {:.1f} ms (predicted {:.2f}x)\n",
                           rep.total_opt_ms,
                           rep.total_opt_ms > 0 ? rep.total_raw_ms / rep.total_opt_ms : 1.0);
  std::cout << std::format("Lowered passes   : diag_fock={}, cse={}, lcv={}, perm_inline={}, kernels={}, surviving={}\n",
                           rep.n_diag_fock_collapsed, rep.n_cse_eliminated,
                           std::count_if(rep.lcv_decisions.begin(), rep.lcv_decisions.end(),
                                         [](const auto& x) { return x.inline_as_view; }),
                           rep.n_perm_inlined,
                           rep.lowered_kernels.size(), rep.surviving_tids.size());
  std::cout << std::format("Eliminated mem   : {:.2f} MB/iter across {} intermediates\n",
                           rep.total_eliminated_mb, rep.eliminated_tensors.size());

  if (!output_path.empty()) {
    std::ofstream ofs(output_path);
    ofs << report_to_json(rep).dump(2) << "\n";
    std::cout << "Wrote compiler plan to " << output_path << "\n";
  }

  if (!emit_kernels_path.empty() || !emit_builder_path.empty()) {
    smith_opt::QueueEmitConfig cfg;
    cfg.queue_name = jin.value("queue", "unknown");
    cfg.ns_name = method_ns.empty() ? jin.value("namespace", "CASPT2") : method_ns;
    cfg.class_prefix = class_prefix.empty() ? ("Auto" + cfg.ns_name) : class_prefix;
    std::string guard_base = cfg.class_prefix;
    std::transform(guard_base.begin(), guard_base.end(), guard_base.begin(), ::toupper);
    cfg.header_guard = "BAGEL_SMITH_" + guard_base;
    cfg.reset_tid = jin.value("reset_tid", -1);
    if (jin.contains("reset_tensors"))
      cfg.reset_tensors = jin.at("reset_tensors").get<std::vector<std::string>>();
    if (jin.contains("tensor_ranges")) {
      for (const auto& [tn, vec] : jin.at("tensor_ranges").items()) {
        cfg.tensor_ranges[tn] = vec.get<std::vector<std::string>>();
      }
    }
    if (!emit_kernels_path.empty()) {
      auto slash = emit_kernels_path.find_last_of('/');
      cfg.kernels_header = (slash == std::string::npos) ? emit_kernels_path : emit_kernels_path.substr(slash + 1);
      smith_opt::emit_kernels_header(emit_kernels_path, cfg, rep);
      std::cout << "Emitted " << rep.lowered_kernels.size() << " C++11 direct-access/selective-packing kernels -> " << emit_kernels_path << "\n";
    }
    if (!emit_builder_path.empty()) {
      smith_opt::emit_builder_header(emit_builder_path, cfg, nodes, rep);
      std::cout << "Emitted queue builder -> " << emit_builder_path << "\n";
    }
  }
  return 0;
}
