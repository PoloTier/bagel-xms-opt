#pragma once
// Imports a v2 exported queue JSON into Arena for a chosen diag_fock_mode (true | false).
// Preserves all guards, rank-0 scalars, opaque boundaries, Gamma6 metadata, and diag-Fock eig weights.

#include "v2_ir.hpp"

#include <nlohmann/json.hpp>

#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace smith_v2 {

inline Rational parse_rat(const nlohmann::json& j) {
  return Rational(static_cast<__int128>(j.at("num").get<int64_t>()),
                  static_cast<__int128>(j.at("den").get<int64_t>()));
}

inline std::vector<Space> parse_spaces(const nlohmann::json& arr) {
  std::vector<Space> out;
  out.reserve(arr.size());
  for (const auto& x : arr) out.push_back(parse_space(x.get<std::string>()));
  return out;
}

inline Weight make_task_weight(Rational scale, int e0_power) {
  Weight w = Weight::constant(scale);
  for (int i = 0; i < e0_power; ++i) w = w * Weight::e0();
  return w;
}

inline void append_sum_term(Arena& arena, uint32_t sum_node_id, Ref ref, Guard guard) {
  if (ref.weight.is_zero()) return;
  ValueNode& sn = arena.node(sum_node_id);
  if (sn.kind != ValueNode::Kind::Sum) {
    throw std::runtime_error("Expected Sum node when appending contribution to " + sn.name);
  }
  sn.terms.push_back(Contribution{std::move(ref), guard});
}

inline Arena import_dag_json(const std::string& json_path, bool diag_fock_mode) {
  std::ifstream ifs(json_path);
  if (!ifs) throw std::runtime_error("Cannot open DAG json: " + json_path);
  nlohmann::json doc;
  ifs >> doc;

  if (doc.at("schema_version").get<int>() != 2) {
    throw std::runtime_error("Expected schema_version == 2 in " + json_path);
  }

  Arena arena;
  arena.queue_name = doc.at("queue").get<std::string>();
  arena.class_prefix = doc.at("class_prefix").get<std::string>();
  arena.diag_fock_mode = diag_fock_mode;
  arena.reset_tid = doc.value("reset_tid", -1);

  std::unordered_set<std::string> output_names;
  for (const auto& o : doc.at("outputs")) {
    output_names.insert(o.get<std::string>());
  }

  std::unordered_map<std::string, uint32_t> tensor_node;
  std::unordered_map<std::string, size_t> output_target_idx;
  const auto& tsp = doc.at("tensor_spaces");

  for (const auto& o : doc.at("outputs")) {
    std::string oname = o.get<std::string>();
    output_target_idx[oname] = arena.outputs.size();
    OutputTarget tgt;
    tgt.name = oname;
    arena.outputs.push_back(std::move(tgt));
  }

  auto get_or_create_tensor = [&](const std::string& name, const std::vector<Space>& expected_sp = {}) -> uint32_t {
    bool is_internal = (!name.empty() && name[0] == 'I');
    if (is_internal) {
      auto it = tensor_node.find(name);
      if (it != tensor_node.end()) return it->second;
      std::vector<Space> sp = !expected_sp.empty() ? expected_sp : (tsp.contains(name) ? parse_spaces(tsp.at(name)) : std::vector<Space>{});
      uint32_t id = arena.make_sum(name, sp);
      tensor_node[name] = id;
      arena.named_nodes.push_back({name, id});
      return id;
    }
    std::vector<Space> sp = !expected_sp.empty() ? expected_sp : (tsp.contains(name) ? parse_spaces(tsp.at(name)) : std::vector<Space>{});
    return arena.make_input(name, sp);
  };

  auto get_target_sum = [&](const std::string& name, const std::vector<Space>& out_sp) -> uint32_t {
    auto oit = output_target_idx.find(name);
    if (oit == output_target_idx.end()) return get_or_create_tensor(name);
    OutputTarget& tgt = arena.outputs[oit->second];
    for (const auto& sec : tgt.sectors) {
      if (sec.spaces == out_sp) return sec.root_sum;
    }
    std::string tag;
    for (Space s : out_sp) tag.push_back(space_char(s));
    if (tag.empty()) tag = "scalar";
    uint32_t sid = arena.make_sum(name + "_" + tag, out_sp);
    tgt.sectors.push_back(OutputSector{out_sp, sid, false, {}});
    return sid;
  };

  for (const auto& t : doc.at("tasks")) {
    const std::string kind = t.at("kind").get<std::string>();
    const Guard guard = parse_guard(t.at("guard").get<std::string>());
    const std::string iid = t.at("instance_id").get<std::string>();

    if (kind == "reset") {
      continue;
    }

    if (kind == "subtask_merged") {
      OpaqueBoundaryData op;
      op.op_kind = kind;
      op.instance_id = iid;
      op.orig_tid = t.value("tid", -1);
      op.guard = guard;
      for (const auto& s : t.at("bound_outputs")) op.bound_outputs.push_back(s.get<std::string>());
      for (const auto& s : t.at("written_outputs")) op.written_outputs.push_back(s.get<std::string>());
      for (const auto& s : t.at("written_slots")) op.written_slots.push_back(s.get<int>());
      for (const auto& in_name : t.at("inputs")) {
        std::string nm = in_name.get<std::string>();
        op.input_names.push_back(nm);
        op.input_nodes.push_back(get_or_create_tensor(nm));
      }
      uint32_t oid = arena.make_opaque(iid, {}, std::move(op));
      arena.opaque_sinks.push_back(oid);
      continue;
    }

    if (kind == "contract_density") {
      OpaqueBoundaryData op;
      op.op_kind = kind;
      op.instance_id = iid;
      op.orig_tid = -1;
      op.guard = guard;
      std::string out_name = t.at("output").get<std::string>();
      op.bound_outputs.push_back(out_name);
      op.written_outputs.push_back(out_name);
      for (const auto& in_name : t.at("inputs")) {
        std::string nm = in_name.get<std::string>();
        op.input_names.push_back(nm);
        op.input_nodes.push_back(get_or_create_tensor(nm));
      }
      uint32_t out_sum = get_or_create_tensor(out_name);
      uint32_t oid = arena.make_opaque(iid, arena.node(out_sum).spaces, std::move(op));
      Ref ref;
      ref.node = oid;
      ref.perm = identity_perm(arena.node(oid).spaces.size());
      ref.weight = Weight::constant(Rational(1));
      append_sum_term(arena, out_sum, std::move(ref), guard);
      continue;
    }

    if (kind == "sort_copy" || kind == "scalar_copy") {
      std::string out_name = t.at("output").get<std::string>();
      std::vector<Space> out_sp = parse_spaces(t.at("out_spaces"));
      uint32_t out_sum = get_target_sum(out_name, out_sp);
      for (const auto& tm : t.at("terms")) {
        std::string in_name = tm.at("in_tensor").get<std::string>();
        std::vector<Space> in_sp = parse_spaces(tm.at("in_spaces"));
        uint32_t in_id = get_or_create_tensor(in_name, in_sp);
        Rational scale = parse_rat(tm.at("scale"));
        int e0p = tm.at("e0_power").get<int>();
        std::vector<uint8_t> perm;
        for (const auto& x : tm.at("out_perm_from_in")) {
          const int ax = x.get<int>();
          if (ax < 0 || ax >= static_cast<int>(in_sp.size())) {
            throw std::runtime_error("Out-of-range permutation index in " + iid);
          }
          perm.push_back(static_cast<uint8_t>(ax));
        }
        if (perm.size() != out_sp.size() || out_sp.size() != in_sp.size()) {
          throw std::runtime_error("Permutation rank mismatch in " + iid);
        }
        {
          std::vector<bool> seen(in_sp.size(), false);
          for (uint8_t p : perm) {
            if (seen[p]) {
              throw std::runtime_error("Non-bijective permutation in " + iid);
            }
            seen[p] = true;
          }
        }
        Weight w = make_task_weight(scale, e0p);
        append_sum_term(arena, out_sum, Ref{in_id, std::move(perm), std::move(w)}, guard);
      }
      continue;
    }

    if (kind == "ddot") {
      std::string out_name = t.at("output").get<std::string>();
      uint32_t out_sum = get_target_sum(out_name, {});
      const auto& c = t.at("contraction");
      std::string in0 = c.at("in0").get<std::string>();
      std::string in1 = c.at("in1").get<std::string>();
      std::vector<std::string> idx0 = c.at("in0_indices").get<std::vector<std::string>>();
      std::vector<std::string> idx1 = c.at("in1_indices").get<std::vector<std::string>>();
      std::vector<Space> sp0 = parse_spaces(c.at("in0_spaces"));
      std::vector<Space> sp1 = parse_spaces(c.at("in1_spaces"));
      Rational scale = parse_rat(c.at("scale"));
      int e0p = c.at("e0_power").get<int>();

      // Diagonal Fock trace detection: ddot(f1(p, q), X(...)) where p,q share Closed or Virt
      // Fold eig directly when diag_fock_mode is active.

      // Actually: represent ALL ddot cleanly; handle diag Fock trace explicitly using rhs_node = UINT32_MAX when diag_fock_mode folds f1(p,q)!
      auto is_diag_f1_trace = [&](const std::string& fname, const std::vector<Space>& fsp) {
        return diag_fock_mode && fname == "f1" && fsp.size() == 2 &&
               fsp[0] == fsp[1] && (fsp[0] == Space::Closed || fsp[0] == Space::Virt);
      };
      if (is_diag_f1_trace(in0, sp0) || is_diag_f1_trace(in1, sp1)) {
        const bool f_is_0 = is_diag_f1_trace(in0, sp0);
        const std::vector<std::string>& f_idx = f_is_0 ? idx0 : idx1;
        const std::vector<Space>& f_sp = f_is_0 ? sp0 : sp1;
        const std::string& x_name = f_is_0 ? in1 : in0;
        const std::vector<std::string>& x_idx = f_is_0 ? idx1 : idx0;
        const std::vector<Space>& x_sp = f_is_0 ? sp1 : sp0;
        uint32_t x_id = get_or_create_tensor(x_name, x_sp);
        // x_idx has p and q mapped to the same contracted trace index k=0 (-1), and any other identical pairs.
        // Build ContractData with rhs_node = UINT32_MAX marking unary diagonal trace!
        ContractData cd;
        std::unordered_map<std::string, int8_t> kmap;
        auto assign_k = [&](const std::string& nm, Space sp) -> int8_t {
          auto it = kmap.find(nm);
          if (it != kmap.end()) return it->second;
          int8_t k = static_cast<int8_t>(-1 - static_cast<int>(cd.k_spaces.size()));
          cd.k_spaces.push_back(sp);
          kmap[nm] = k;
          return k;
        };
        // Identify the two f1 indices to the same trace index k=0
        int8_t trace_k = assign_k(f_idx[0], f_sp[0]);
        kmap[f_idx[1]] = trace_k;
        cd.k_eigs.push_back(KDiagEig{0, f_sp[0]});
        cd.lhs_node = x_id;
        cd.rhs_node = UINT32_MAX;  // Unary diagonal trace marker
        for (size_t i = 0; i < x_idx.size(); ++i) {
          cd.lhs_axes.push_back(assign_k(x_idx[i], x_sp[i]));
        }
        uint32_t cid = arena.make_contract(iid + "_diagtrace", std::move(cd), /*is_ddot=*/true);
        append_sum_term(arena, out_sum, Ref{cid, {}, make_task_weight(scale, e0p)}, guard);
        continue;
      }

      uint32_t id0 = get_or_create_tensor(in0, sp0);
      uint32_t id1 = get_or_create_tensor(in1, sp1);
      ContractData cd;
      std::unordered_map<std::string, int8_t> kmap;
      auto get_k = [&](const std::string& nm, Space sp) -> int8_t {
        auto it = kmap.find(nm);
        if (it != kmap.end()) return it->second;
        int8_t k = static_cast<int8_t>(-1 - static_cast<int>(cd.k_spaces.size()));
        cd.k_spaces.push_back(sp);
        kmap[nm] = k;
        return k;
      };
      cd.lhs_node = id0;
      cd.rhs_node = id1;
      for (size_t i = 0; i < idx0.size(); ++i) cd.lhs_axes.push_back(get_k(idx0[i], sp0[i]));
      for (size_t i = 0; i < idx1.size(); ++i) cd.rhs_axes.push_back(get_k(idx1[i], sp1[i]));
      uint32_t cid = arena.make_contract(iid, std::move(cd), /*is_ddot=*/true);
      append_sum_term(arena, out_sum, Ref{cid, {}, make_task_weight(scale, e0p)}, guard);
      continue;
    }

    if (kind == "dgemm") {
      std::string out_name = t.at("output").get<std::string>();
      std::vector<std::string> out_idx = t.at("out_indices").get<std::vector<std::string>>();
      std::vector<Space> out_sp = parse_spaces(t.at("out_spaces"));
      uint32_t out_sum = get_target_sum(out_name, out_sp);
      const auto& c = t.at("contraction");
      std::string in0 = c.at("in0").get<std::string>();
      std::string in1 = c.at("in1").get<std::string>();
      std::vector<std::string> idx0 = c.at("in0_indices").get<std::vector<std::string>>();
      std::vector<std::string> idx1 = c.at("in1_indices").get<std::vector<std::string>>();
      std::vector<Space> sp0 = parse_spaces(c.at("in0_spaces"));
      std::vector<Space> sp1 = parse_spaces(c.at("in1_spaces"));
      Rational scale = parse_rat(c.at("scale"));
      int e0p = c.at("e0_power").get<int>();

      // Case 1: Rank-0 scalar operand multiplication (e.g., Gamma102 * I295 in CASA, Gamma558 * I1693 in MRCI)
      if (sp0.empty() || sp1.empty()) {
        const bool s_is_0 = sp0.empty();
        uint32_t scalar_id = get_or_create_tensor(s_is_0 ? in0 : in1, {});
        const std::string& tens_name = s_is_0 ? in1 : in0;
        const std::vector<std::string>& t_idx = s_is_0 ? idx1 : idx0;
        const std::vector<Space>& t_sp = s_is_0 ? sp1 : sp0;
        uint32_t tens_id = get_or_create_tensor(tens_name, t_sp);
        std::vector<uint8_t> perm(out_idx.size());
        for (size_t oi = 0; oi < out_idx.size(); ++oi) {
          auto it = std::find(t_idx.begin(), t_idx.end(), out_idx[oi]);
          if (it == t_idx.end()) throw std::runtime_error("Missing axis in scalar multiply: " + iid);
          perm[oi] = static_cast<uint8_t>(std::distance(t_idx.begin(), it));
        }
        Weight w = make_task_weight(scale, e0p) * Weight::scalar(scalar_id);
        append_sum_term(arena, out_sum, Ref{tens_id, std::move(perm), std::move(w)}, guard);
        continue;
      }

      // Case 2: Diagonal Fock contraction folding when diag_fock_mode == true:
      // sum_q f1(p, q) * X(..., q, ...) where p, q share Space::Closed or Space::Virt,
      // p is in out_idx, and q appears exclusively in f1 & X (not in out_idx).
      auto try_fold_diag_fock = [&](const std::string& fnm, const std::vector<std::string>& fidx,
                                    const std::vector<Space>& fsp, const std::string& xnm,
                                    const std::vector<std::string>& xidx,
                                    const std::vector<Space>& xsp) -> bool {
        if (!diag_fock_mode || fnm != "f1" || fsp.size() != 2) return false;
        if (fsp[0] != fsp[1] || (fsp[0] != Space::Closed && fsp[0] != Space::Virt)) return false;
        // Identify which index of f1 is in out_idx (p) and which is contracted (q)
        bool in0_out = std::find(out_idx.begin(), out_idx.end(), fidx[0]) != out_idx.end();
        bool in1_out = std::find(out_idx.begin(), out_idx.end(), fidx[1]) != out_idx.end();
        if (in0_out == in1_out) return false;
        const std::string& p_idx = in0_out ? fidx[0] : fidx[1];
        const std::string& q_idx = in0_out ? fidx[1] : fidx[0];
        if (std::find(xidx.begin(), xidx.end(), q_idx) == xidx.end()) return false;
        // Build permutation from xidx to out_idx (with p_idx reading q_idx in X)
        std::vector<uint8_t> perm(out_idx.size());
        uint32_t p_out_axis = 0;
        for (size_t oi = 0; oi < out_idx.size(); ++oi) {
          const std::string& target = (out_idx[oi] == p_idx) ? q_idx : out_idx[oi];
          if (out_idx[oi] == p_idx) p_out_axis = static_cast<uint32_t>(oi);
          auto it = std::find(xidx.begin(), xidx.end(), target);
          if (it == xidx.end()) return false;
          perm[oi] = static_cast<uint8_t>(std::distance(xidx.begin(), it));
        }
        uint32_t x_id = get_or_create_tensor(xnm, xsp);
        Weight w = make_task_weight(scale, e0p) * Weight::eig(fsp[0], p_out_axis);
        append_sum_term(arena, out_sum, Ref{x_id, std::move(perm), std::move(w)}, guard);
        return true;
      };

      if (try_fold_diag_fock(in0, idx0, sp0, in1, idx1, sp1) ||
          try_fold_diag_fock(in1, idx1, sp1, in0, idx0, sp0)) {
        continue;
      }

      // Case 3: General binary contraction (preserving Gamma6 spec if present)
      ContractData cd;
      cd.out_spaces = out_sp;
      std::unordered_map<std::string, int8_t> amap;
      for (size_t oi = 0; oi < out_idx.size(); ++oi) {
        amap[out_idx[oi]] = static_cast<int8_t>(oi);
      }
      auto map_axis = [&](const std::string& nm, Space sp) -> int8_t {
        auto it = amap.find(nm);
        if (it != amap.end()) return it->second;
        int8_t k = static_cast<int8_t>(-1 - static_cast<int>(cd.k_spaces.size()));
        cd.k_spaces.push_back(sp);
        amap[nm] = k;
        return k;
      };
      cd.lhs_node = get_or_create_tensor(in0, sp0);
      cd.rhs_node = get_or_create_tensor(in1, sp1);
      for (size_t i = 0; i < idx0.size(); ++i) cd.lhs_axes.push_back(map_axis(idx0[i], sp0[i]));
      for (size_t i = 0; i < idx1.size(); ++i) cd.rhs_axes.push_back(map_axis(idx1[i], sp1[i]));

      if (c.value("is_gamma6", false)) {
        const auto& gs = c.at("gamma6_spec");
        cd.gamma6.is_gamma6 = true;
        cd.gamma6.gamma_is_lhs = (gs.at("gamma_slot").get<int>() == 0);
        cd.gamma6.orig_tid = t.value("tid", -1);
        cd.gamma6.gamma_tensor = gs.at("gamma_tensor").get<std::string>();
        for (const auto& v : gs.at("out_perm")) cd.gamma6.out_perm.push_back(static_cast<uint8_t>(v.get<int>()));
        for (const auto& v : gs.at("gamma_perm")) cd.gamma6.gamma_perm.push_back(static_cast<uint8_t>(v.get<int>()));
        for (const auto& v : gs.at("rhs_perm")) cd.gamma6.rhs_perm.push_back(static_cast<uint8_t>(v.get<int>()));
      }

      uint32_t cid = arena.make_contract(iid, std::move(cd), /*is_ddot=*/false);
      std::vector<uint8_t> idp = identity_perm(out_sp.size());
      append_sum_term(arena, out_sum, Ref{cid, std::move(idp), make_task_weight(scale, e0p)}, guard);
      continue;
    }

    throw std::runtime_error("Unsupported task kind in DAG json: " + kind);
  }

  return arena;
}

}  // namespace smith_v2
