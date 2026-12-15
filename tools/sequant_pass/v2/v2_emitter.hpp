#pragma once
// Emits:
// 1. sequant_pass/v2/plans/<queue>_v2_plan.json (for Gate G2 Python dense oracle)
// 2. overlay/src/smith/caspt2/generated_v2/auto_v2_<queue>.h (pure C++11 plan tables, 0 thread_local AutoWorkspace)
// 3. overlay/src/smith/caspt2/generated_v2/auto_v2_builder_<queue>.h (dual diag/general Queue builders)

#include "v2_schedule.hpp"

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace smith_v2 {

inline nlohmann::json weight_to_json(const Weight& w) {
  nlohmann::json arr = nlohmann::json::array();
  for (const auto& m : w.terms) {
    nlohmann::json atoms = nlohmann::json::array();
    for (const auto& a : m.atoms) {
      std::string k = (a.kind == Atom::Kind::E0) ? "e0" :
                      (a.kind == Atom::Kind::Eig) ? "eig" : "scalar";
      atoms.push_back({{"kind", k}, {"space", std::string(1, space_char(a.space))}, {"id", a.id}});
    }
    arr.push_back({
        {"num", static_cast<int64_t>(m.coeff.num)},
        {"den", static_cast<int64_t>(m.coeff.den)},
        {"atoms", std::move(atoms)},
    });
  }
  return arr;
}

inline nlohmann::json spaces_to_json(const std::vector<Space>& sp) {
  nlohmann::json arr = nlohmann::json::array();
  for (Space s : sp) arr.push_back(std::string(1, space_char(s)));
  return arr;
}

inline nlohmann::json linear_term_to_json(const LinearSourceTerm& lt) {
  return {
      {"tensor", lt.tensor_name},
      {"perm", lt.perm},
      {"weight", weight_to_json(lt.weight)},
      {"guard", guard_name(lt.guard)},
  };
}

inline nlohmann::json operand_view_to_json(const OperandViewSpec& ov) {
  nlohmann::json terms = nlohmann::json::array();
  for (const auto& lt : ov.terms) terms.push_back(linear_term_to_json(lt));
  return {
      {"is_linear_comb", ov.is_linear_comb},
      {"direct_tensor", ov.direct_tensor},
      {"spaces", spaces_to_json(ov.spaces)},
      {"terms", std::move(terms)},
  };
}

inline nlohmann::json gemm_to_json(const GemmSchedule& g) {
  nlohmann::json ke = nlohmann::json::array();
  for (const auto& k : g.k_eigs) ke.push_back({{"k_idx", k.k_idx}, {"space", std::string(1, space_char(k.space))}});
  return {
      {"guard", guard_name(g.guard)},
      {"opA", operand_view_to_json(g.opA)},
      {"opB", operand_view_to_json(g.opB)},
      {"opA_axes", g.opA_axes},
      {"opB_axes", g.opB_axes},
      {"out_spaces", spaces_to_json(g.out_spaces)},
      {"k_spaces", spaces_to_json(g.k_spaces)},
      {"k_eigs", std::move(ke)},
      {"transA", g.transA ? "T" : "N"},
      {"transB", g.transB ? "T" : "N"},
      {"m_axes", g.m_axes},
      {"n_axes", g.n_axes},
      {"k_order", g.k_order},
      {"a_is_identity", g.a_is_identity},
      {"b_is_identity", g.b_is_identity},
      {"c_direct", g.c_direct},
      {"c_unpack_perm", g.c_unpack_perm},
      {"outer_weight", weight_to_json(g.outer_weight)},
      {"is_gamma6", g.gamma6.is_gamma6},
      {"gamma6_tid", g.gamma6.orig_tid},
      {"gamma6_tensor", g.gamma6.gamma_tensor},
      {"predicted_ms", g.predicted_ms},
  };
}

inline std::string ownership_name(StreamOwnership o) {
  switch (o) {
    case StreamOwnership::Ordered:          return "ordered";
    case StreamOwnership::SwapOrbit:        return "swap_orbit";
    case StreamOwnership::PrivateReduction: return "private_reduction";
    case StreamOwnership::RowOwner:         return "row_owner";
  }
  return "ordered";
}

inline nlohmann::json step_to_json(const ScheduledStep& s) {
  std::string kstr;
  switch (s.kind) {
    case ScheduledStep::Kind::AllocTemp:      kstr = "alloc_temp"; break;
    case ScheduledStep::Kind::FreeTemp:       kstr = "free_temp"; break;
    case ScheduledStep::Kind::Gemm:           kstr = "gemm"; break;
    case ScheduledStep::Kind::LinearLoop:     kstr = "linear_loop"; break;
    case ScheduledStep::Kind::ScalarDdot:     kstr = "scalar_ddot"; break;
    case ScheduledStep::Kind::PairedSector:   kstr = "paired_sector"; break;
    case ScheduledStep::Kind::OpaqueExec:     kstr = "opaque_exec"; break;
    case ScheduledStep::Kind::StreamingChain: kstr = "streaming_chain"; break;
  }
  nlohmann::json sj = {
      {"step_id", s.step_id},
      {"kind", kstr},
      {"label", s.label},
      {"target_name", s.target_name},
      {"target_spaces", spaces_to_json(s.target_spaces)},
      {"temp_bytes", s.temp_bytes},
      {"predicted_ms", s.predicted_ms},
  };
  if (s.kind == ScheduledStep::Kind::Gemm) {
    sj["gemm"] = gemm_to_json(s.gemm);
  } else if (s.kind == ScheduledStep::Kind::LinearLoop) {
    nlohmann::json lts = nlohmann::json::array();
    for (const auto& lt : s.linear.terms) lts.push_back(linear_term_to_json(lt));
    sj["linear"] = {{"out_spaces", spaces_to_json(s.linear.out_spaces)}, {"terms", std::move(lts)}};
  } else if (s.kind == ScheduledStep::Kind::ScalarDdot) {
    nlohmann::json ke = nlohmann::json::array();
    for (const auto& k : s.ddot.k_eigs) ke.push_back({{"k_idx", k.k_idx}, {"space", std::string(1, space_char(k.space))}});
    sj["ddot"] = {
        {"guard", guard_name(s.ddot.guard)},
        {"is_unary_trace", s.ddot.is_unary_trace},
        {"opA", operand_view_to_json(s.ddot.opA)},
        {"opB", operand_view_to_json(s.ddot.opB)},
        {"opA_perm_to_k", s.ddot.opA_perm_to_k},
        {"opB_perm_to_k", s.ddot.opB_perm_to_k},
        {"k_spaces", spaces_to_json(s.ddot.k_spaces)},
        {"k_eigs", std::move(ke)},
        {"outer_weight", weight_to_json(s.ddot.outer_weight)},
    };
  } else if (s.kind == ScheduledStep::Kind::PairedSector) {
    nlohmann::json hgs = nlohmann::json::array(), fgs = nlohmann::json::array();
    nlohmann::json hls = nlohmann::json::array(), fls = nlohmann::json::array();
    for (const auto& g : s.paired.half_gemms) hgs.push_back(gemm_to_json(g));
    for (const auto& g : s.paired.full_gemms) fgs.push_back(gemm_to_json(g));
    for (const auto& l : s.paired.half_linear) hls.push_back(linear_term_to_json(l));
    for (const auto& l : s.paired.full_linear) fls.push_back(linear_term_to_json(l));
    sj["paired"] = {
        {"out_spaces", spaces_to_json(s.paired.out_spaces)},
        {"pair_perm", s.paired.pair_perm},
        {"half_gemms", std::move(hgs)},
        {"half_linear", std::move(hls)},
        {"full_gemms", std::move(fgs)},
        {"full_linear", std::move(fls)},
    };
  } else if (s.kind == ScheduledStep::Kind::OpaqueExec) {
    sj["opaque"] = {
        {"op_kind", s.opaque.op_kind},
        {"instance_id", s.opaque.instance_id},
        {"orig_tid", s.opaque.orig_tid},
        {"guard", guard_name(s.opaque.guard)},
        {"inputs", s.opaque.inputs},
        {"bound_outputs", s.opaque.bound_outputs},
        {"written_outputs", s.opaque.written_outputs},
        {"written_slots", s.opaque.written_slots},
        {"out_target", s.opaque.out_target},
    };
  } else if (s.kind == ScheduledStep::Kind::StreamingChain) {
    nlohmann::json prs = nlohmann::json::array();
    for (const auto& pr : s.stream_producers) {
      if (pr.kind == SinkKind::Gemm) {
        prs.push_back({{"kind", "gemm"}, {"gemm", gemm_to_json(pr.gemm)}});
      } else {
        nlohmann::json lts = nlohmann::json::array();
        for (const auto& lt : pr.linear.terms) lts.push_back(linear_term_to_json(lt));
        prs.push_back({{"kind", "linear_loop"}, {"linear", {{"out_spaces", spaces_to_json(pr.linear.out_spaces)}, {"terms", std::move(lts)}}}});
      }
    }
    nlohmann::json sks = nlohmann::json::array();
    for (const auto& sk : s.stream_sinks) {
      nlohmann::json skj = {
          {"kind", sk.kind == SinkKind::Gemm ? "gemm" : "linear"},
          {"target_name", sk.target_name},
          {"target_spaces", spaces_to_json(sk.target_spaces)},
          {"temp_is_opA", sk.temp_is_opA},
          {"use_private", sk.use_private},
          {"private_group", sk.private_group},
      };
      if (sk.kind == SinkKind::Gemm) skj["gemm"] = gemm_to_json(sk.gemm);
      else skj["linear_term"] = linear_term_to_json(sk.linear_term);
      sks.push_back(std::move(skj));
    }
    nlohmann::json fbs = nlohmann::json::array();
    for (const auto& fb : s.stream_fallback_steps) fbs.push_back(step_to_json(fb));
    sj["streaming_chain"] = {
        {"temp_name", s.stream_temp_name},
        {"temp_spaces", spaces_to_json(s.stream_temp_spaces)},
        {"temp_bytes", s.stream_temp_bytes},
        {"ownership", ownership_name(s.stream_ownership)},
        {"outer_axes", s.stream_outer_axes},
        {"inner_axes", s.stream_inner_axes},
        {"producers", std::move(prs)},
        {"sinks", std::move(sks)},
        {"fallback_steps", std::move(fbs)},
        {"unfused_predicted_ms", s.stream_unfused_ms},
    };
  }
  return sj;
}

inline nlohmann::json plan_mode_to_json(const QueuePlan& p) {
  nlohmann::json temps = nlohmann::json::array();
  for (const auto& t : p.temps) {
    temps.push_back({{"name", t.name}, {"spaces", spaces_to_json(t.spaces)}, {"est_bytes", t.est_bytes}});
  }
  nlohmann::json steps = nlohmann::json::array();
  for (const auto& s : p.steps) {
    steps.push_back(step_to_json(s));
  }
  return {
      {"queue_name", p.queue_name},
      {"diag_fock_mode", p.diag_fock_mode},
      {"reset_tid", p.reset_tid},
      {"outputs", p.outputs},
      {"temps", std::move(temps)},
      {"steps", std::move(steps)},
      {"peak_live_bytes", p.peak_live_bytes},
      {"total_allocated_bytes", p.total_allocated_bytes},
      {"total_predicted_ms", p.total_predicted_ms},
      {"any_pair_exchange_proved", p.any_pair_exchange_proved},
      {"pair_proved_sectors", p.pair_proved_sectors},
  };
}

inline void write_plan_json(const std::string& path, const QueuePlan& diag_plan, const QueuePlan& gen_plan) {
  std::filesystem::create_directories(std::filesystem::path(path).parent_path());
  nlohmann::json root = {
      {"schema_version", 2},
      {"queue", diag_plan.queue_name},
      {"class_prefix", diag_plan.class_prefix},
      {"diag_fock", plan_mode_to_json(diag_plan)},
      {"general", plan_mode_to_json(gen_plan)},
  };
  std::ofstream ofs(path);
  ofs << root.dump(2) << "\n";
}

// ---------- C++11 Header Code Emitter (0 thread_local AutoWorkspace) ----------

inline std::string cpp_weight_expr(const Weight& w, const std::unordered_map<std::string, int>& scalar_id_map) {
  // Produces a ::bagel::SMITH::v2_rt::WeightExpr literal
  // Up to 4 monomials, up to 3 atoms per monomial (verified across all 7 SMITH3 queues).
  std::ostringstream os;
  os << "::bagel::SMITH::v2_rt::WeightExpr{" << w.terms.size() << ", {";
  for (size_t i = 0; i < w.terms.size(); ++i) {
    if (i > 0) os << ", ";
    const auto& m = w.terms[i];
    if (m.atoms.size() > 4) throw std::runtime_error("Too many atoms in monomial");
    os << "{" << std::setprecision(17) << m.coeff.to_double() << ", " << m.atoms.size() << ", {";
    for (size_t j = 0; j < 4; ++j) {
      if (j > 0) os << ", ";
      if (j < m.atoms.size()) {
        const auto& a = m.atoms[j];
        int ak = static_cast<int>(a.kind);
        int sp = static_cast<int>(a.space);
        int aid = static_cast<int>(a.id);
        if (a.kind == Atom::Kind::ScalarRef) {
          std::string sname = "S#" + std::to_string(a.id);
          auto it = scalar_id_map.find(sname);
          if (it != scalar_id_map.end()) aid = it->second;
        }
        os << "{" << ak << "," << sp << "," << aid << "}";
      } else {
        os << "{0,0,0}";
      }
    }
    os << "}}";
  }
  os << "}}";
  return os.str();
}

// Actually map Atom::ScalarRef via exact node name in Arena! Wait: let's emit table using scalar temp name.
// Look cleanly: inside QueuePlan, scalar temps have names `t_<id>_<name>`. Wait: Weight has `Atom::id = node_id`!
// So we pass `map<uint32_t, string> mat_names` or populate `scalar_node_to_tensor_slot`!
inline std::string emit_guard_enum(Guard g) {
  return std::to_string(static_cast<int>(g));
}

inline std::string emit_space_array8(const std::vector<Space>& sp) {
  if (sp.size() > 8) throw std::runtime_error("Space vector exceeds max supported rank 8");
  std::ostringstream os;
  os << sp.size() << ", {";
  for (size_t i = 0; i < 8; ++i) {
    if (i > 0) os << ",";
    os << (i < sp.size() ? static_cast<int>(sp[i]) : 0);
  }
  os << "}";
  return os.str();
}

template <typename IntVec>
inline std::string emit_i8_array8(const IntVec& v, int pad = 0) {
  if (v.size() > 8) throw std::runtime_error("Index/axis vector exceeds max supported rank 8");
  std::ostringstream os;
  os << "{";
  for (size_t i = 0; i < 8; ++i) {
    if (i > 0) os << ",";
    os << (i < v.size() ? static_cast<int>(v[i]) : pad);
  }
  os << "}";
  return os.str();
}

inline std::string emit_weight_cpp(
    const Arena& arena,
    const Weight& w,
    const std::unordered_map<std::string, int>& tensor_slot,
    const std::unordered_map<uint32_t, int>& scalar_slot_by_node) {
  if (w.terms.size() > 6) throw std::runtime_error("Too many monomials in weight");
  std::ostringstream os;
  os << "::bagel::SMITH::v2_rt::WeightExpr{" << w.terms.size() << ", {";
  for (size_t i = 0; i < 6; ++i) {
    if (i > 0) os << ", ";
    if (i < w.terms.size()) {
      const auto& m = w.terms[i];
      if (m.atoms.size() > 4) throw std::runtime_error("Too many atoms in monomial");
      os << "{" << std::setprecision(17) << m.coeff.to_double() << ", " << m.atoms.size() << ", {";
      for (size_t j = 0; j < 4; ++j) {
        if (j > 0) os << ", ";
        if (j < m.atoms.size()) {
          const auto& a = m.atoms[j];
          int aid = static_cast<int>(a.id);
          if (a.kind == Atom::Kind::ScalarRef) {
            auto sit = scalar_slot_by_node.find(a.id);
            if (sit != scalar_slot_by_node.end()) {
              aid = sit->second;
            } else {
              const auto& nm = arena.node(a.id).name;
              auto tit = tensor_slot.find(nm);
              if (tit == tensor_slot.end()) throw std::runtime_error("Missing ScalarRef slot for " + nm);
              aid = tit->second;
            }
          }
          os << "{" << static_cast<int>(a.kind) << "," << static_cast<int>(a.space) << "," << aid << "}";
        } else {
          os << "{0,0,0}";
        }
      }
      os << "}}";
    } else {
      os << "{0.0, 0, {{0,0,0},{0,0,0},{0,0,0},{0,0,0}}}";
    }
  }
  os << "}}";
  return os.str();
}

inline std::string emit_linear_term_cpp(
    const Arena& arena,
    const LinearSourceTerm& lt,
    const std::unordered_map<std::string, int>& tensor_slot,
    const std::unordered_map<uint32_t, int>& scalar_slot_by_node) {
  auto slot_of = [&](const std::string& nm) {
    auto it = tensor_slot.find(nm);
    if (it == tensor_slot.end()) throw std::runtime_error("Missing tensor slot for " + nm);
    return it->second;
  };
  std::ostringstream os;
  os << "{" << slot_of(lt.tensor_name) << ", " << static_cast<int>(lt.perm.size())
     << ", " << emit_i8_array8(lt.perm) << ", " << emit_guard_enum(lt.guard) << ", "
     << emit_weight_cpp(arena, lt.weight, tensor_slot, scalar_slot_by_node) << "}";
  return os.str();
}

inline std::string emit_operand_cpp(
    const Arena& arena,
    const OperandViewSpec& ov,
    const std::unordered_map<std::string, int>& tensor_slot,
    const std::unordered_map<uint32_t, int>& scalar_slot_by_node) {
  std::ostringstream os;
  if (!ov.is_linear_comb) {
    int slot = tensor_slot.at(ov.direct_tensor);
    os << "{false, " << slot << ", " << emit_space_array8(ov.spaces) << ", 0, {}}";
  } else {
    if (ov.terms.size() > 8) throw std::runtime_error("Too many LinearCombView terms in OperandView");
    os << "{true, -1, " << emit_space_array8(ov.spaces) << ", " << ov.terms.size() << ", {";
    for (size_t i = 0; i < ov.terms.size(); ++i) {
      if (i > 0) os << ", ";
      os << emit_linear_term_cpp(arena, ov.terms[i], tensor_slot, scalar_slot_by_node);
    }
    os << "}}";
  }
  return os.str();
}

inline std::string emit_gemm_cpp(
    const Arena& arena,
    const GemmSchedule& g,
    int target_slot,
    const std::unordered_map<std::string, int>& tensor_slot,
    const std::unordered_map<uint32_t, int>& scalar_slot_by_node) {
  std::ostringstream os;
  os << "{\n";
  os << "  " << target_slot << ", " << emit_guard_enum(g.guard) << ",\n";
  os << "  " << emit_operand_cpp(arena, g.opA, tensor_slot, scalar_slot_by_node) << ",\n";
  os << "  " << emit_operand_cpp(arena, g.opB, tensor_slot, scalar_slot_by_node) << ",\n";
  os << "  " << g.opA_axes.size() << ", " << emit_i8_array8(g.opA_axes) << ",\n";
  os << "  " << g.opB_axes.size() << ", " << emit_i8_array8(g.opB_axes) << ",\n";
  os << "  " << emit_space_array8(g.out_spaces) << ",\n";
  os << "  " << emit_space_array8(g.k_spaces) << ",\n";
  os << "  " << g.k_eigs.size() << ", {";
  for (size_t i = 0; i < 4; ++i) {
    if (i > 0) os << ", ";
    if (i < g.k_eigs.size()) os << "{" << static_cast<int>(g.k_eigs[i].k_idx) << "," << static_cast<int>(g.k_eigs[i].space) << "}";
    else os << "{0,0}";
  }
  os << "},\n";
  os << "  " << (g.transA ? "true" : "false") << ", " << (g.transB ? "true" : "false") << ",\n";
  os << "  " << g.m_axes.size() << ", " << emit_i8_array8(g.m_axes) << ",\n";
  os << "  " << g.n_axes.size() << ", " << emit_i8_array8(g.n_axes) << ",\n";
  os << "  " << g.k_order.size() << ", " << emit_i8_array8(g.k_order) << ",\n";
  os << "  " << (g.c_direct ? "true" : "false") << ", " << emit_i8_array8(g.c_unpack_perm) << ",\n";
  os << "  " << emit_weight_cpp(arena, g.outer_weight, tensor_slot, scalar_slot_by_node) << ",\n";
  os << "  " << (g.gamma6.is_gamma6 ? "true" : "false") << ", " << g.gamma6.orig_tid << ", "
     << std::setprecision(10) << g.predicted_ms << "\n";
  os << "}";
  return os.str();
}

// Emits both auto_v2_<queue>.h (kernels/tables) and auto_v2_builder_<queue>.h (Queue builders)
inline void emit_cpp11_headers(
    const std::string& gen_dir,
    const Arena& diag_arena,
    const QueuePlan& diag_plan,
    const Arena& gen_arena,
    const QueuePlan& gen_plan) {
  std::filesystem::create_directories(gen_dir);
  const std::string qn = diag_plan.queue_name;
  const std::string header_name = "auto_v2_" + qn + ".h";
  const std::string builder_name = "auto_v2_builder_" + qn + ".h";

  auto collect_external_inputs = [](const Arena& arena, const QueuePlan& p) {
    std::vector<std::string> exts;
    std::unordered_set<std::string> seen;
    for (const auto& o : p.outputs) seen.insert(o);
    for (const auto& t : p.temps) seen.insert(t.name);
    auto add_weight_scalars = [&](const Weight& w) {
      for (const auto& m : w.terms) {
        for (const auto& a : m.atoms) {
          if (a.kind == Atom::Kind::ScalarRef && arena.node(a.id).kind == ValueNode::Kind::Input) {
            const auto& nm = arena.node(a.id).name;
            if (seen.insert(nm).second) exts.push_back(nm);
          }
        }
      }
    };
    auto add_op = [&](const OperandViewSpec& ov) {
      if (!ov.is_linear_comb) {
        if (seen.insert(ov.direct_tensor).second) exts.push_back(ov.direct_tensor);
      } else {
        for (const auto& lt : ov.terms) {
          if (seen.insert(lt.tensor_name).second) exts.push_back(lt.tensor_name);
          add_weight_scalars(lt.weight);
        }
      }
    };
    for (const auto& s : p.steps) {
      if (s.kind == ScheduledStep::Kind::Gemm) {
        add_op(s.gemm.opA);
        add_op(s.gemm.opB);
        add_weight_scalars(s.gemm.outer_weight);
      } else if (s.kind == ScheduledStep::Kind::ScalarDdot) {
        add_op(s.ddot.opA);
        if (!s.ddot.is_unary_trace) add_op(s.ddot.opB);
        add_weight_scalars(s.ddot.outer_weight);
      } else if (s.kind == ScheduledStep::Kind::LinearLoop) {
        for (const auto& lt : s.linear.terms) {
          if (seen.insert(lt.tensor_name).second) exts.push_back(lt.tensor_name);
          add_weight_scalars(lt.weight);
        }
      } else if (s.kind == ScheduledStep::Kind::PairedSector) {
        for (const auto& g : s.paired.half_gemms) { add_op(g.opA); add_op(g.opB); add_weight_scalars(g.outer_weight); }
        for (const auto& l : s.paired.half_linear) {
          if (seen.insert(l.tensor_name).second) exts.push_back(l.tensor_name);
          add_weight_scalars(l.weight);
        }
        for (const auto& g : s.paired.full_gemms) { add_op(g.opA); add_op(g.opB); add_weight_scalars(g.outer_weight); }
        for (const auto& l : s.paired.full_linear) {
          if (seen.insert(l.tensor_name).second) exts.push_back(l.tensor_name);
          add_weight_scalars(l.weight);
        }
      } else if (s.kind == ScheduledStep::Kind::OpaqueExec) {
        for (const auto& inp : s.opaque.inputs) {
          if (seen.insert(inp).second) exts.push_back(inp);
        }
      } else if (s.kind == ScheduledStep::Kind::StreamingChain) {
        for (const auto& pr : s.stream_producers) {
          if (pr.kind == SinkKind::Gemm) {
            add_op(pr.gemm.opA);
            add_op(pr.gemm.opB);
            add_weight_scalars(pr.gemm.outer_weight);
          } else {
            for (const auto& lt : pr.linear.terms) {
              if (seen.insert(lt.tensor_name).second) exts.push_back(lt.tensor_name);
              add_weight_scalars(lt.weight);
            }
          }
        }
        for (const auto& sk : s.stream_sinks) {
          if (sk.kind == SinkKind::Gemm) {
            add_op(sk.gemm.opA);
            add_op(sk.gemm.opB);
            add_weight_scalars(sk.gemm.outer_weight);
          } else {
            if (seen.insert(sk.linear_term.tensor_name).second) exts.push_back(sk.linear_term.tensor_name);
            add_weight_scalars(sk.linear_term.weight);
          }
        }
      }
    }
    std::sort(exts.begin(), exts.end());
    return exts;
  };

  auto emit_mode_namespace = [&](std::ostream& os, const std::string& ns,
                                 const Arena& arena, const QueuePlan& p) {
    // Build unified slot index for outputs, temps, and external tensors!
    std::vector<std::string> slot_names;
    std::unordered_map<std::string, int> tensor_slot;
    std::unordered_map<uint32_t, int> scalar_slot_by_node;

    for (const auto& o : p.outputs) {
      tensor_slot[o] = static_cast<int>(slot_names.size());
      slot_names.push_back(o);
    }
    auto exts = collect_external_inputs(arena, p);
    for (const auto& e : exts) {
      tensor_slot[e] = static_cast<int>(slot_names.size());
      slot_names.push_back(e);
    }
    for (const auto& t : p.temps) {
      int idx = static_cast<int>(slot_names.size());
      tensor_slot[t.name] = idx;
      slot_names.push_back(t.name);
      // Extract node_id from `t_<id>_...`
      if (t.name.rfind("t_", 0) == 0) {
        size_t pos2 = t.name.find('_', 2);
        if (pos2 != std::string::npos) {
          uint32_t nid = static_cast<uint32_t>(std::stoul(t.name.substr(2, pos2 - 2)));
          scalar_slot_by_node[nid] = idx;
        }
      }
    }
    // Also map external rank-0 Gammas (`Gamma102`, etc.) if needed by ScalarRef?
    // Notice `ScalarRef` node ids of Inputs aren't `t_<id>_...` unless mapped cleanly!
    // Wait: fix `scalar_slot_by_node` cleanly: we don't have Arena here, OR we should map `Input` scalars by name?
    // Better: resolve ALL ScalarRef nodes or pass node_id map if needed; wait — any `ScalarRef` in `CASPT2`/`CASA`?
    // In `CASPT2`/`Density`/`Deci`, `ScalarRef` is an internal temp `I*` (`t_<id>_...`).
    // In `CASA`/`MRCI`, `Gamma102`/`Gamma558` are `Input`s, so let's handle `scalar_slot_by_node` cleanly by passing it or storing external names!

    os << "namespace " << ns << " {\n\n";
    os << "static const char* const kTensorNames[] = {\n";
    for (size_t i = 0; i < slot_names.size(); ++i) {
      os << "  \"" << slot_names[i] << "\"" << (i + 1 < slot_names.size() ? "," : "") << "\n";
    }
    os << "};\n";
    os << "static constexpr int kNumSlots = " << slot_names.size() << ";\n";
    os << "static constexpr int kNumOutputs = " << p.outputs.size() << ";\n";
    os << "static constexpr int kFirstExtSlot = " << p.outputs.size() << ";\n";
    os << "static constexpr int kNumExt = " << exts.size() << ";\n";
    os << "static constexpr int kFirstTempSlot = " << (p.outputs.size() + exts.size()) << ";\n";
    os << "static constexpr int kNumTemps = " << p.temps.size() << ";\n\n";

    // Emit temp space metadata
    if (!p.temps.empty()) {
      os << "static const ::bagel::SMITH::v2_rt::TempSpec kTempSpecs[] = {\n";
      for (size_t i = 0; i < p.temps.size(); ++i) {
        os << "  {" << (p.outputs.size() + exts.size() + i) << ", "
           << emit_space_array8(p.temps[i].spaces) << "}"
           << (i + 1 < p.temps.size() ? "," : "") << "\n";
      }
      os << "};\n\n";
    }

    // Emit step descriptors grouped into execution table
    // Group non-opaque steps cleanly; give every Gemm/LinearLoop/ScalarDdot/PairedSector an entry in typed tables!
    std::vector<std::string> gemm_entries;
    std::vector<std::string> linear_entries;
    std::vector<std::string> ddot_entries;
    std::vector<std::string> paired_desc_entries;
    std::vector<std::string> opaque_entries;
    std::vector<std::string> stream_prod_entries;
    std::vector<std::string> stream_sink_entries;
    std::vector<std::string> stream_desc_entries;
    std::vector<std::string> fallback_step_entries;

    auto emit_linear_spec = [&](int tslot, const std::vector<Space>& sp,
                                const std::vector<LinearSourceTerm>& terms, double pred_ms) -> int {
      if (terms.size() > 24) throw std::runtime_error("Too many terms in LinearSpec");
      int idx = static_cast<int>(linear_entries.size());
      std::ostringstream ls;
      ls << "{ " << tslot << ", " << emit_space_array8(sp) << ", "
         << terms.size() << ", {\n";
      for (size_t ti = 0; ti < terms.size(); ++ti) {
        ls << "    " << emit_linear_term_cpp(arena, terms[ti], tensor_slot, scalar_slot_by_node)
           << (ti + 1 < terms.size() ? "," : "") << "\n";
      }
      ls << "  }, " << std::setprecision(10) << pred_ms << " }";
      linear_entries.push_back(ls.str());
      return idx;
    };

    auto emit_nonstream_sub = [&](const ScheduledStep& s) -> int {
      int tslot = s.target_name.empty() ? -1 : tensor_slot.at(s.target_name);
      int sub_idx = 0;
      if (s.kind == ScheduledStep::Kind::AllocTemp || s.kind == ScheduledStep::Kind::FreeTemp) {
        sub_idx = tslot;
      } else if (s.kind == ScheduledStep::Kind::Gemm) {
        sub_idx = static_cast<int>(gemm_entries.size());
        gemm_entries.push_back(emit_gemm_cpp(arena, s.gemm, tslot, tensor_slot, scalar_slot_by_node));
      } else if (s.kind == ScheduledStep::Kind::LinearLoop) {
        sub_idx = emit_linear_spec(tslot, s.linear.out_spaces, s.linear.terms, s.predicted_ms);
      } else if (s.kind == ScheduledStep::Kind::ScalarDdot) {
        sub_idx = static_cast<int>(ddot_entries.size());
        std::ostringstream ds;
        ds << "{ " << tslot << ", " << emit_guard_enum(s.ddot.guard) << ", "
           << (s.ddot.is_unary_trace ? "true" : "false") << ",\n"
           << "  " << emit_operand_cpp(arena, s.ddot.opA, tensor_slot, scalar_slot_by_node) << ",\n"
           << "  " << (s.ddot.is_unary_trace ? "{false,-1,0,{0,0,0,0,0,0,0,0},0,{}}" : emit_operand_cpp(arena, s.ddot.opB, tensor_slot, scalar_slot_by_node)) << ",\n"
           << "  " << emit_i8_array8(s.ddot.opA_perm_to_k) << ", "
           << emit_i8_array8(s.ddot.opB_perm_to_k) << ",\n"
           << "  " << emit_space_array8(s.ddot.k_spaces) << ",\n"
           << "  " << s.ddot.k_eigs.size() << ", {";
        for (size_t i = 0; i < 4; ++i) {
          if (i > 0) ds << ", ";
          if (i < s.ddot.k_eigs.size()) ds << "{" << static_cast<int>(s.ddot.k_eigs[i].k_idx) << "," << static_cast<int>(s.ddot.k_eigs[i].space) << "}";
          else ds << "{0,0}";
        }
        ds << "}, " << emit_weight_cpp(arena, s.ddot.outer_weight, tensor_slot, scalar_slot_by_node)
           << ", " << std::setprecision(10) << s.predicted_ms << " }";
        ddot_entries.push_back(ds.str());
      } else if (s.kind == ScheduledStep::Kind::PairedSector) {
        sub_idx = static_cast<int>(paired_desc_entries.size());
        int hg_start = static_cast<int>(gemm_entries.size());
        for (const auto& g : s.paired.half_gemms) {
          gemm_entries.push_back(emit_gemm_cpp(arena, g, tslot, tensor_slot, scalar_slot_by_node));
        }
        int hg_count = static_cast<int>(s.paired.half_gemms.size());
        int fg_start = static_cast<int>(gemm_entries.size());
        for (const auto& g : s.paired.full_gemms) {
          gemm_entries.push_back(emit_gemm_cpp(arena, g, tslot, tensor_slot, scalar_slot_by_node));
        }
        int fg_count = static_cast<int>(s.paired.full_gemms.size());
        int hl_idx = -1, fl_idx = -1;
        if (!s.paired.half_linear.empty()) {
          hl_idx = emit_linear_spec(tslot, s.paired.out_spaces, s.paired.half_linear, 0.5 * s.predicted_ms);
        }
        if (!s.paired.full_linear.empty()) {
          fl_idx = emit_linear_spec(tslot, s.paired.out_spaces, s.paired.full_linear, s.predicted_ms);
        }
        std::ostringstream ps;
        ps << "{ " << tslot << ", " << emit_space_array8(s.paired.out_spaces) << ", "
           << emit_i8_array8(s.paired.pair_perm) << ", "
           << hg_start << ", " << hg_count << ", "
           << fg_start << ", " << fg_count << ", "
           << hl_idx << ", " << fl_idx << ", "
           << std::setprecision(10) << s.predicted_ms << " }";
        paired_desc_entries.push_back(ps.str());
      } else if (s.kind == ScheduledStep::Kind::OpaqueExec) {
        if (s.opaque.inputs.size() > 6) {
          throw std::runtime_error("OpaqueSpec exceeds fixed 6-slot capacity: " + s.opaque.instance_id);
        }
        sub_idx = static_cast<int>(opaque_entries.size());
        std::ostringstream ops;
        int out_slot = s.opaque.out_target.empty() ? -1 : tensor_slot.at(s.opaque.out_target);
        ops << "{ " << s.opaque.orig_tid << ", " << emit_guard_enum(s.opaque.guard) << ", "
            << out_slot << ", " << s.opaque.inputs.size() << ", {";
        for (size_t i = 0; i < 6; ++i) {
          if (i > 0) ops << ",";
          ops << (i < s.opaque.inputs.size() ? tensor_slot.at(s.opaque.inputs[i]) : -1);
        }
        ops << "}, \"" << s.opaque.instance_id << "\" }";
        opaque_entries.push_back(ops.str());
      }
      return sub_idx;
    };

    std::ostringstream step_rows;
    step_rows << "static const ::bagel::SMITH::v2_rt::StepRef kSteps[] = {\n";

    for (size_t si = 0; si < p.steps.size(); ++si) {
      const auto& s = p.steps[si];
      int sub_idx = 0;
      if (s.kind == ScheduledStep::Kind::StreamingChain) {
        sub_idx = static_cast<int>(stream_desc_entries.size());
        int temp_slot = tensor_slot.at(s.stream_temp_name);
        int prod_start = static_cast<int>(stream_prod_entries.size());
        for (const auto& pr : s.stream_producers) {
          int op_i = 0;
          if (pr.kind == SinkKind::Gemm) {
            op_i = static_cast<int>(gemm_entries.size());
            gemm_entries.push_back(emit_gemm_cpp(arena, pr.gemm, temp_slot, tensor_slot, scalar_slot_by_node));
          } else {
            op_i = emit_linear_spec(temp_slot, pr.linear.out_spaces, pr.linear.terms, pr.linear.predicted_ms);
          }
          stream_prod_entries.push_back("{" + std::to_string(static_cast<int>(pr.kind)) + ", " + std::to_string(op_i) + "}");
        }
        int prod_count = static_cast<int>(s.stream_producers.size());

        int sink_start = static_cast<int>(stream_sink_entries.size());
        int priv_slots[4] = {-1, -1, -1, -1};
        int priv_ranks[4] = {0, 0, 0, 0};
        std::vector<Space> priv_sp_vecs[4];
        int n_priv_groups = 0;

        for (const auto& sk : s.stream_sinks) {
          int tgt_slot = tensor_slot.at(sk.target_name);
          int op_i = 0;
          if (sk.kind == SinkKind::Gemm) {
            op_i = static_cast<int>(gemm_entries.size());
            gemm_entries.push_back(emit_gemm_cpp(arena, sk.gemm, tgt_slot, tensor_slot, scalar_slot_by_node));
          } else {
            op_i = emit_linear_spec(tgt_slot, sk.target_spaces, {sk.linear_term}, 0.0);
          }
          if (sk.use_private && sk.private_group >= 0 && sk.private_group < 4) {
            if (priv_slots[sk.private_group] < 0) {
              priv_slots[sk.private_group] = tgt_slot;
              priv_ranks[sk.private_group] = static_cast<int>(sk.target_spaces.size());
              priv_sp_vecs[sk.private_group] = sk.target_spaces;
            }
            n_priv_groups = std::max(n_priv_groups, sk.private_group + 1);
          }
          std::ostringstream sks;
          sks << "{ " << static_cast<int>(sk.kind) << ", " << op_i << ", " << tgt_slot << ", "
              << emit_space_array8(sk.target_spaces) << ", "
              << (sk.temp_is_opA ? "true" : "false") << ", "
              << (sk.use_private ? "true" : "false") << ", " << sk.private_group << " }";
          stream_sink_entries.push_back(sks.str());
        }
        int sink_count = static_cast<int>(s.stream_sinks.size());

        int fb_start = static_cast<int>(fallback_step_entries.size());
        for (const auto& fb : s.stream_fallback_steps) {
          int fb_sub = emit_nonstream_sub(fb);
          std::ostringstream fbs;
          fbs << "{" << static_cast<int>(fb.kind) << ", " << fb_sub << ", \"" << fb.label << "\", "
              << std::setprecision(10) << fb.predicted_ms << "}";
          fallback_step_entries.push_back(fbs.str());
        }
        int fb_count = static_cast<int>(s.stream_fallback_steps.size());

        auto emit_u8_4 = [](const std::vector<uint8_t>& v) {
          std::ostringstream o;
          o << "{";
          for (size_t i = 0; i < 4; ++i) {
            if (i > 0) o << ",";
            o << (i < v.size() ? static_cast<int>(v[i]) : 0);
          }
          o << "}";
          return o.str();
        };
        std::ostringstream scs;
        scs << "{\n"
            << "  " << temp_slot << ", " << emit_space_array8(s.stream_temp_spaces) << ", "
            << static_cast<int>(s.stream_ownership) << ",\n"
            << "  " << s.stream_outer_axes.size() << ", " << emit_u8_4(s.stream_outer_axes) << ", "
            << s.stream_inner_axes.size() << ", " << emit_u8_4(s.stream_inner_axes) << ",\n"
            << "  " << prod_start << ", " << prod_count << ", "
            << sink_start << ", " << sink_count << ",\n"
            << "  " << n_priv_groups << ", {" << priv_slots[0] << "," << priv_slots[1] << "," << priv_slots[2] << "," << priv_slots[3] << "}, "
            << "{" << priv_ranks[0] << "," << priv_ranks[1] << "," << priv_ranks[2] << "," << priv_ranks[3] << "}, {\n";
        for (int g = 0; g < 4; ++g) {
          scs << "    {";
          for (size_t i = 0; i < 8; ++i) {
            if (i > 0) scs << ",";
            scs << (i < priv_sp_vecs[g].size() ? static_cast<int>(priv_sp_vecs[g][i]) : 0);
          }
          scs << "}" << (g < 3 ? "," : "") << "\n";
        }
        scs << "  },\n"
            << "  " << fb_start << ", " << fb_count << ", "
            << std::setprecision(10) << s.predicted_ms << "\n}";
        stream_desc_entries.push_back(scs.str());
      } else {
        sub_idx = emit_nonstream_sub(s);
      }
      step_rows << "  {" << static_cast<int>(s.kind) << ", " << sub_idx << ", \"" << s.label << "\", "
                << std::setprecision(10) << s.predicted_ms << "}"
                << (si + 1 < p.steps.size() ? "," : "") << "\n";
    }
    step_rows << "};\n\n";

    if (!gemm_entries.empty()) {
      os << "static const ::bagel::SMITH::v2_rt::GemmSpec kGemms[] = {\n";
      for (size_t i = 0; i < gemm_entries.size(); ++i) {
        os << gemm_entries[i] << (i + 1 < gemm_entries.size() ? "," : "") << "\n";
      }
      os << "};\n\n";
    }
    if (!linear_entries.empty()) {
      os << "static const ::bagel::SMITH::v2_rt::LinearSpec kLinears[] = {\n";
      for (size_t i = 0; i < linear_entries.size(); ++i) {
        os << linear_entries[i] << (i + 1 < linear_entries.size() ? "," : "") << "\n";
      }
      os << "};\n\n";
    }
    if (!ddot_entries.empty()) {
      os << "static const ::bagel::SMITH::v2_rt::DdotSpec kDdots[] = {\n";
      for (size_t i = 0; i < ddot_entries.size(); ++i) {
        os << ddot_entries[i] << (i + 1 < ddot_entries.size() ? "," : "") << "\n";
      }
      os << "};\n\n";
    }
    if (!paired_desc_entries.empty()) {
      os << "static const ::bagel::SMITH::v2_rt::PairedSpec kPaireds[] = {\n";
      for (size_t i = 0; i < paired_desc_entries.size(); ++i) {
        os << paired_desc_entries[i] << (i + 1 < paired_desc_entries.size() ? "," : "") << "\n";
      }
      os << "};\n\n";
    }
    if (!opaque_entries.empty()) {
      os << "static const ::bagel::SMITH::v2_rt::OpaqueSpec kOpaques[] = {\n";
      for (size_t i = 0; i < opaque_entries.size(); ++i) {
        os << opaque_entries[i] << (i + 1 < opaque_entries.size() ? "," : "") << "\n";
      }
      os << "};\n\n";
    }
    if (!stream_prod_entries.empty()) {
      os << "static const ::bagel::SMITH::v2_rt::StreamProdSpec kStreamProds[] = {\n";
      for (size_t i = 0; i < stream_prod_entries.size(); ++i) {
        os << "  " << stream_prod_entries[i] << (i + 1 < stream_prod_entries.size() ? "," : "") << "\n";
      }
      os << "};\n\n";
    }
    if (!stream_sink_entries.empty()) {
      os << "static const ::bagel::SMITH::v2_rt::StreamSinkSpec kStreamSinks[] = {\n";
      for (size_t i = 0; i < stream_sink_entries.size(); ++i) {
        os << "  " << stream_sink_entries[i] << (i + 1 < stream_sink_entries.size() ? "," : "") << "\n";
      }
      os << "};\n\n";
    }
    if (!stream_desc_entries.empty()) {
      os << "static const ::bagel::SMITH::v2_rt::StreamChainSpec kStreams[] = {\n";
      for (size_t i = 0; i < stream_desc_entries.size(); ++i) {
        os << stream_desc_entries[i] << (i + 1 < stream_desc_entries.size() ? "," : "") << "\n";
      }
      os << "};\n\n";
    }
    if (!fallback_step_entries.empty()) {
      os << "static const ::bagel::SMITH::v2_rt::StepRef kFallbackSteps[] = {\n";
      for (size_t i = 0; i < fallback_step_entries.size(); ++i) {
        os << "  " << fallback_step_entries[i] << (i + 1 < fallback_step_entries.size() ? "," : "") << "\n";
      }
      os << "};\n\n";
    }

    os << step_rows.str();
    os << "static constexpr int kNumSteps = " << p.steps.size() << ";\n";
    os << "inline ::bagel::SMITH::v2_rt::PlanTable table() {\n"
       << "  ::bagel::SMITH::v2_rt::PlanTable t;\n"
       << "  t.queue_name = \"" << qn << "\";\n"
       << "  t.diag_fock = " << (p.diag_fock_mode ? "true" : "false") << ";\n"
       << "  t.tensor_names = kTensorNames;\n"
       << "  t.num_slots = kNumSlots;\n"
       << "  t.num_outputs = kNumOutputs;\n"
       << "  t.first_ext = kFirstExtSlot;\n"
       << "  t.num_ext = kNumExt;\n"
       << "  t.first_temp = kFirstTempSlot;\n"
       << "  t.num_temps = kNumTemps;\n"
       << "  t.temps = " << (p.temps.empty() ? "nullptr" : "kTempSpecs") << ";\n"
       << "  t.gemms = " << (gemm_entries.empty() ? "nullptr" : "kGemms") << ";\n"
       << "  t.linears = " << (linear_entries.empty() ? "nullptr" : "kLinears") << ";\n"
       << "  t.ddots = " << (ddot_entries.empty() ? "nullptr" : "kDdots") << ";\n"
       << "  t.paireds = " << (paired_desc_entries.empty() ? "nullptr" : "kPaireds") << ";\n"
       << "  t.opaques = " << (opaque_entries.empty() ? "nullptr" : "kOpaques") << ";\n"
       << "  t.steps = kSteps;\n"
       << "  t.num_steps = kNumSteps;\n"
       << "  t.stream_prods = " << (stream_prod_entries.empty() ? "nullptr" : "kStreamProds") << ";\n"
       << "  t.stream_sinks = " << (stream_sink_entries.empty() ? "nullptr" : "kStreamSinks") << ";\n"
       << "  t.streams = " << (stream_desc_entries.empty() ? "nullptr" : "kStreams") << ";\n"
       << "  t.fallback_steps = " << (fallback_step_entries.empty() ? "nullptr" : "kFallbackSteps") << ";\n"
       << "  return t;\n"
       << "}\n\n";
    os << "}  // namespace " << ns << "\n\n";
  };

  // Write auto_v2_<queue>.h
  {
    std::ofstream os(std::filesystem::path(gen_dir) / header_name);
    os << "#pragma once\n"
       << "// Auto-generated by sequant_smith_opt_v2. Pure C++11, zero per-TU workspace.\n\n"
       << "#include <src/smith/caspt2/smith_v2_runtime.h>\n\n"
       << "namespace bagel { namespace SMITH { namespace v2_gen {\n\n";
    emit_mode_namespace(os, qn + "_diag", diag_arena, diag_plan);
    emit_mode_namespace(os, qn + "_general", gen_arena, gen_plan);
    os << "}}}  // namespace bagel::SMITH::v2_gen\n";
  }

  // Write auto_v2_builder_<queue>.h
  {
    std::ofstream os(std::filesystem::path(gen_dir) / builder_name);
    os << "#pragma once\n"
       << "// Auto-generated C++11 dual diag/general queue builder for " << qn << ".\n\n"
       << "#include <src/smith/caspt2/generated_v2/" << header_name << ">\n\n"
       << "namespace bagel { namespace SMITH { namespace v2_gen {\n\n"
       << "template <class QueuePtrT, class TensorMapT, class GammaFnT>\n"
       << "inline QueuePtrT build_auto_v2_" << qn << "_diag(\n"
       << "    const bool reset, const bool diagonal, const double e0,\n"
       << "    const std::shared_ptr<const std::vector<double>>& eig,\n"
       << "    const std::array<std::shared_ptr<const IndexRange>, 3>& pindex,\n"
       << "    const TensorMapT& tensors, GammaFnT&& resolve_gamma,\n"
       << "    void* gamma_cache, bool pair_k40, bool has_weight = false,\n"
       << "    const ::bagel::SMITH::v2_rt::OpaqueCallback& opaque_cb = ::bagel::SMITH::v2_rt::OpaqueCallback()) {\n"
       << "  return ::bagel::SMITH::v2_rt::build_v2_queue(\n"
       << "      " << qn << "_diag::table(), reset, diagonal, e0, eig, pindex, tensors,\n"
       << "      std::forward<GammaFnT>(resolve_gamma), gamma_cache, pair_k40, has_weight, opaque_cb);\n"
       << "}\n\n"
       << "template <class QueuePtrT, class TensorMapT, class GammaFnT>\n"
       << "inline QueuePtrT build_auto_v2_" << qn << "_general(\n"
       << "    const bool reset, const bool diagonal, const double e0,\n"
       << "    const std::array<std::shared_ptr<const IndexRange>, 3>& pindex,\n"
       << "    const TensorMapT& tensors, GammaFnT&& resolve_gamma,\n"
       << "    void* gamma_cache, bool pair_k40, bool has_weight = false,\n"
       << "    const ::bagel::SMITH::v2_rt::OpaqueCallback& opaque_cb = ::bagel::SMITH::v2_rt::OpaqueCallback()) {\n"
       << "  return ::bagel::SMITH::v2_rt::build_v2_queue(\n"
       << "      " << qn << "_general::table(), reset, diagonal, e0, std::shared_ptr<const std::vector<double>>(), pindex, tensors,\n"
       << "      std::forward<GammaFnT>(resolve_gamma), gamma_cache, pair_k40, has_weight, opaque_cb);\n"
       << "}\n\n"
       << "}}}  // namespace bagel::SMITH::v2_gen\n";
  }
}

}  // namespace smith_v2
