#pragma once
// Layout-optimizing Gemm scheduler, LinearCombView recognition, PairedSector emission,
// and liveness-minimizing topological memory planner.

#include "v2_cost.hpp"
#include "v2_ir.hpp"
#include "v2_rewrite.hpp"
#include "v2_schedule.hpp"

#include <algorithm>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace smith_v2 {

// Enumerate all permutations of a small vector (size <= 5 -> <= 120).
template <typename Fn>
inline void for_each_perm(std::vector<uint8_t> items, Fn&& fn) {
  std::sort(items.begin(), items.end());
  do {
    fn(items);
  } while (std::next_permutation(items.begin(), items.end()));
}

inline OperandViewSpec build_operand_view(const Arena& arena, uint32_t node_id,
                                          const std::unordered_map<uint32_t, std::string>& mat_names) {
  OperandViewSpec ov;
  const ValueNode& vn = arena.node(node_id);
  ov.spaces = vn.spaces;
  if (vn.kind == ValueNode::Kind::Input) {
    ov.is_linear_comb = false;
    ov.direct_tensor = vn.name;
    return ov;
  }
  auto mit = mat_names.find(node_id);
  if (mit != mat_names.end()) {
    ov.is_linear_comb = false;
    ov.direct_tensor = mit->second;
    return ov;
  }
  if (vn.kind == ValueNode::Kind::Sum && eligible_operand_view(arena, node_id)) {
    ov.is_linear_comb = true;
    for (const auto& c : vn.terms) {
      ov.terms.push_back(LinearSourceTerm{
          arena.node(c.ref.node).name, c.ref.perm, c.ref.weight, c.guard});
    }
    return ov;
  }
  throw std::runtime_error("Operand node #" + std::to_string(node_id) + " (" + vn.name +
                           ") is neither Input, materialized, nor LinearCombView!");
}

inline uint8_t operand_guard_mask(const OperandViewSpec& ov) {
  if (!ov.is_linear_comb) return 0b1111;
  uint8_t m = 0;
  for (const auto& lt : ov.terms) m |= static_cast<uint8_t>(lt.guard);
  return m;
}

inline Guard narrow_effective_guard(Guard base, const OperandViewSpec& a, const OperandViewSpec& b) {
  const uint8_t m = static_cast<uint8_t>(base) & operand_guard_mask(a) & operand_guard_mask(b);
  if (is_valid_guard_mask(m)) return static_cast<Guard>(m);
  return base;
}

inline bool effective_guard_nonzero(Guard base, const OperandViewSpec& a, const OperandViewSpec& b) {
  return (static_cast<uint8_t>(base) & operand_guard_mask(a) & operand_guard_mask(b)) != 0;
}

// Optimize BLAS layout (operand swap via (AB)^T=B^T A^T, transA, transB, M/N/K axis orderings)
// for a Contract node written to a target tensor whose output axes are mapped by caller_perm.
inline GemmSchedule plan_gemm_layout(
    const Arena& arena,
    const ContractData& cd,
    const std::vector<uint8_t>& caller_perm,  // target[t_ax] = cd_out[caller_perm[t_ax]]
    const Weight& outer_weight,
    Guard guard,
    const std::unordered_map<uint32_t, std::string>& mat_names,
    const CostHardwareProfile& hw) {
  // Remap cd's free axes (>=0) into caller's target coordinates [0..R-1]
  const size_t R = caller_perm.size();
  std::vector<int> cd_to_tgt = invert_perm(caller_perm);
  auto map_axes_to_tgt = [&](const std::vector<int8_t>& raw) {
    std::vector<int8_t> out(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
      out[i] = (raw[i] >= 0) ? static_cast<int8_t>(cd_to_tgt[raw[i]]) : raw[i];
    }
    return out;
  };
  std::vector<int8_t> lhs_axes_tgt = map_axes_to_tgt(cd.lhs_axes);
  std::vector<int8_t> rhs_axes_tgt = map_axes_to_tgt(cd.rhs_axes);

  OperandViewSpec lhs_view = build_operand_view(arena, cd.lhs_node, mat_names);
  OperandViewSpec rhs_view = build_operand_view(arena, cd.rhs_node, mat_names);

  const size_t K = cd.k_spaces.size();
  double best_score = std::numeric_limits<double>::infinity();
  GemmSchedule best;

  // Evaluate both swap=false (A=lhs, B=rhs) and swap=true (A=rhs, B=lhs).
  // For Gamma6, keep standard non-swapped orientation if gamma_is_lhs is set, UNLESS swap helps?
  // Note: keeping swap={false, true} for normal GEMM, and false for Gamma6 preserves Gamma6Spec!
  std::vector<bool> swap_opts = cd.gamma6.is_gamma6 ? std::vector<bool>{false} : std::vector<bool>{false, true};

  for (bool do_swap : swap_opts) {
    const auto& a_axes = do_swap ? rhs_axes_tgt : lhs_axes_tgt;
    const auto& b_axes = do_swap ? lhs_axes_tgt : rhs_axes_tgt;
    const auto& a_view = do_swap ? rhs_view : lhs_view;
    const auto& b_view = do_swap ? lhs_view : rhs_view;

    std::vector<uint8_t> a_free, b_free;
    for (int8_t ax : a_axes) {
      if (ax >= 0) a_free.push_back(static_cast<uint8_t>(ax));
    }
    for (int8_t ax : b_axes) {
      if (ax >= 0) b_free.push_back(static_cast<uint8_t>(ax));
    }
    // Deduplicate while collecting
    std::sort(a_free.begin(), a_free.end());
    a_free.erase(std::unique(a_free.begin(), a_free.end()), a_free.end());
    std::sort(b_free.begin(), b_free.end());
    b_free.erase(std::unique(b_free.begin(), b_free.end()), b_free.end());

    // Enumerate candidate M/N/K axis orderings (cap search cleanly if rank > 4)
    std::vector<std::vector<uint8_t>> m_cands, n_cands, k_cands;
    if (a_free.size() <= 4) {
      for_each_perm(a_free, [&](const auto& p) { m_cands.push_back(p); });
    } else {
      m_cands.push_back(a_free);
    }
    if (b_free.size() <= 4) {
      for_each_perm(b_free, [&](const auto& p) { n_cands.push_back(p); });
    } else {
      n_cands.push_back(b_free);
    }
    std::vector<uint8_t> k_base = identity_perm(K);
    if (K <= 4) {
      for_each_perm(k_base, [&](const auto& p) { k_cands.push_back(p); });
    } else {
      k_cands.push_back(k_base);
    }

    auto make_native_match = [&](const std::vector<int8_t>& op_axes,
                                 const std::vector<int8_t>& expected_axes) -> bool {
      return op_axes == expected_axes;
    };

    for (const auto& m_ax : m_cands) {
      for (const auto& n_ax : n_cands) {
        // Compute c_unpack_perm: c_out[i] reads mn[c_unpack_perm[i]]
        std::vector<int8_t> mn_axes;
        mn_axes.reserve(R);
        for (uint8_t ax : m_ax) mn_axes.push_back(static_cast<int8_t>(ax));
        for (uint8_t ax : n_ax) mn_axes.push_back(static_cast<int8_t>(ax));
        bool is_c_direct = (mn_axes.size() == R);
        for (size_t i = 0; is_c_direct && i < R; ++i) {
          if (mn_axes[i] != static_cast<int8_t>(i)) is_c_direct = false;
        }
        // Only direct-C if no repeated axis mapping & size == R (which is always true for free axes)
        std::vector<uint8_t> c_perm(R);
        if (mn_axes.size() == R) {
          for (size_t i = 0; i < R; ++i) {
            auto it = std::find(mn_axes.begin(), mn_axes.end(), static_cast<int8_t>(i));
            c_perm[i] = static_cast<uint8_t>(std::distance(mn_axes.begin(), it));
          }
        }
        // Early prune: if c_direct is achievable for ANY candidate, don't consider non-direct M/N unless equal!
        // Evaluate pack costs across k_cands, trA, trB:
        for (const auto& k_ord : k_cands) {
          std::vector<int8_t> k_neg(K);
          for (size_t ki = 0; ki < K; ++ki) k_neg[ki] = static_cast<int8_t>(-1 - k_ord[ki]);

          for (bool trA : {false, true}) {
            std::vector<int8_t> expA;
            if (!trA) {
              for (uint8_t ax : m_ax) expA.push_back(static_cast<int8_t>(ax));
              expA.insert(expA.end(), k_neg.begin(), k_neg.end());
            } else {
              expA.insert(expA.end(), k_neg.begin(), k_neg.end());
              for (uint8_t ax : m_ax) expA.push_back(static_cast<int8_t>(ax));
            }
            bool a_id = (!a_view.is_linear_comb) && make_native_match(a_axes, expA) && cd.k_eigs.empty();

            for (bool trB : {false, true}) {
              std::vector<int8_t> expB;
              if (!trB) {
                expB.insert(expB.end(), k_neg.begin(), k_neg.end());
                for (uint8_t ax : n_ax) expB.push_back(static_cast<int8_t>(ax));
              } else {
                for (uint8_t ax : n_ax) expB.push_back(static_cast<int8_t>(ax));
                expB.insert(expB.end(), k_neg.begin(), k_neg.end());
              }
              bool b_id = (!b_view.is_linear_comb) && make_native_match(b_axes, expB);

              // Score layout by pack/unpack tile bytes + Roofline
              double m_el = 1.0, n_el = 1.0, k_el = 1.0;
              double m_tile = 1.0, n_tile = 1.0, k_tile = 1.0;
              for (uint8_t ax : m_ax) {
                m_el *= static_cast<double>(hw.extent(cd.out_spaces[caller_perm[ax]]));
                m_tile *= static_cast<double>(std::min(hw.tile_size, hw.extent(cd.out_spaces[caller_perm[ax]])));
              }
              for (uint8_t ax : n_ax) {
                n_el *= static_cast<double>(hw.extent(cd.out_spaces[caller_perm[ax]]));
                n_tile *= static_cast<double>(std::min(hw.tile_size, hw.extent(cd.out_spaces[caller_perm[ax]])));
              }
              for (Space sp : cd.k_spaces) {
                k_el *= static_cast<double>(hw.extent(sp));
                k_tile *= static_cast<double>(std::min(hw.tile_size, hw.extent(sp)));
              }

              double pack_a_b = a_id ? 0.0 : (a_view.is_linear_comb ? 1.5 : 1.0) * (m_el * k_el * 8.0);
              double pack_b_b = b_id ? 0.0 : (b_view.is_linear_comb ? 1.5 : 1.0) * (k_el * n_el * 8.0);
              // Note: for direct C epilogue, no c_unpack transpose cost!
              double unpack_c_b = is_c_direct ? 0.0 : (m_el * n_el * 8.0);
              double score = hw.estimate_contract_ms(m_el, n_el, k_el, pack_a_b, pack_b_b, unpack_c_b,
                                                     is_c_direct, K > 0);
              // Slight tie-breaker favoring direct_c > a_id/b_id > non-swapped
              if (!is_c_direct) score += 0.05 + 1e-6 * m_tile * n_tile;
              if (!a_id) score += 1e-4;
              if (!b_id) score += 1e-4;
              if (trA) score += 1e-7;  // small preference for "N" when tied
              if (trB) score += 1e-7;
              if (do_swap) score += 1e-8;

              if (score < best_score) {
                best_score = score;
                best.guard = narrow_effective_guard(guard, a_view, b_view);
                best.opA = a_view;
                best.opB = b_view;
                best.opA_axes = a_axes;
                best.opB_axes = b_axes;
                best.out_spaces.resize(R);
                for (size_t i = 0; i < R; ++i) best.out_spaces[i] = cd.out_spaces[caller_perm[i]];
                best.k_spaces.resize(K);
                for (size_t i = 0; i < K; ++i) best.k_spaces[i] = cd.k_spaces[k_ord[i]];
                // Remap k_eigs to new k_ord position
                best.k_eigs.clear();
                std::vector<int> oldk_to_newk(K, -1);
                for (size_t i = 0; i < K; ++i) oldk_to_newk[k_ord[i]] = static_cast<int>(i);
                for (const auto& ke : cd.k_eigs) {
                  best.k_eigs.push_back(KDiagEig{static_cast<uint8_t>(oldk_to_newk[ke.k_idx]), ke.space});
                }
                best.transA = trA;
                best.transB = trB;
                best.m_axes = m_ax;
                best.n_axes = n_ax;
                best.k_order = k_ord;
                best.a_is_identity = a_id;
                best.b_is_identity = b_id;
                best.c_direct = is_c_direct;
                best.c_unpack_perm = c_perm;
                best.outer_weight = outer_weight;
                best.gamma6 = cd.gamma6;
                best.predicted_ms = score;
              }
            }
          }
        }
      }
    }
  }

  return best;
}

inline ScalarDdotSchedule plan_scalar_ddot(
    const Arena& arena,
    const ContractData& cd,
    const Weight& outer_weight,
    Guard guard,
    const std::unordered_map<uint32_t, std::string>& mat_names,
    const CostHardwareProfile& hw) {
  ScalarDdotSchedule sd;
  sd.guard = guard;
  sd.is_unary_trace = (cd.rhs_node == UINT32_MAX);
  sd.k_spaces = cd.k_spaces;
  sd.k_eigs = cd.k_eigs;
  sd.outer_weight = outer_weight;
  sd.opA = build_operand_view(arena, cd.lhs_node, mat_names);
  const size_t K = cd.k_spaces.size();

  // opA_perm_to_k[k] = index in opA matching k_axis (-1 - k)
  sd.opA_perm_to_k.resize(cd.lhs_axes.size());
  if (!sd.is_unary_trace) {
    sd.opB = build_operand_view(arena, cd.rhs_node, mat_names);
    for (size_t k = 0; k < K; ++k) {
      int8_t tag = static_cast<int8_t>(-1 - static_cast<int>(k));
      auto ita = std::find(cd.lhs_axes.begin(), cd.lhs_axes.end(), tag);
      auto itb = std::find(cd.rhs_axes.begin(), cd.rhs_axes.end(), tag);
      sd.opA_perm_to_k[k] = static_cast<uint8_t>(std::distance(cd.lhs_axes.begin(), ita));
      sd.opB_perm_to_k.push_back(static_cast<uint8_t>(std::distance(cd.rhs_axes.begin(), itb)));
    }
  } else {
    for (size_t i = 0; i < cd.lhs_axes.size(); ++i) {
      sd.opA_perm_to_k[i] = static_cast<uint8_t>(-1 - cd.lhs_axes[i]);
    }
  }
  double k_el = hw.elements(sd.k_spaces);
  sd.guard = narrow_effective_guard(guard, sd.opA, sd.is_unary_trace ? sd.opA : sd.opB);
  sd.predicted_ms = (k_el * 16.0 / (hw.bw_dram_gbs * 1e9)) * 1e3;
  return sd;
}

// Schedule contributions of a Sum node (`target_name`) into `steps`, or into a PairedSectorSchedule.
inline void append_sum_steps(
    const Arena& arena,
    const std::string& target_name,
    TargetKind target_kind,
    const std::vector<Space>& target_spaces,
    const std::vector<Contribution>& terms,
    const std::unordered_map<uint32_t, std::string>& mat_names,
    const CostHardwareProfile& hw,
    std::vector<ScheduledStep>& steps) {
  std::vector<LinearSourceTerm> linear_terms;

  for (const auto& c : terms) {
    const ValueNode& cn = arena.node(c.ref.node);
    if (cn.kind == ValueNode::Kind::Contract &&
        (!mat_names.count(cn.id) || mat_names.at(cn.id) == target_name)) {
      GemmSchedule gs = plan_gemm_layout(
          arena, cn.contract, c.ref.perm, c.ref.weight, c.guard, mat_names, hw);
      if (!effective_guard_nonzero(c.guard, gs.opA, gs.opB)) continue;
      ScheduledStep st;
      st.step_id = static_cast<uint32_t>(steps.size());
      st.kind = ScheduledStep::Kind::Gemm;
      st.label = cn.name + "_to_" + target_name;
      st.target_name = target_name;
      st.target_kind = target_kind;
      st.target_spaces = target_spaces;
      st.predicted_ms = gs.predicted_ms;
      st.gemm = std::move(gs);
      steps.push_back(std::move(st));
    } else if (cn.kind == ValueNode::Kind::ScalarDdot &&
               (!mat_names.count(cn.id) || mat_names.at(cn.id) == target_name)) {
      ScalarDdotSchedule sd = plan_scalar_ddot(arena, cn.contract, c.ref.weight, c.guard, mat_names, hw);
      if (!effective_guard_nonzero(c.guard, sd.opA, sd.is_unary_trace ? sd.opA : sd.opB)) continue;
      ScheduledStep st;
      st.step_id = static_cast<uint32_t>(steps.size());
      st.kind = ScheduledStep::Kind::ScalarDdot;
      st.label = cn.name + "_ddot_to_" + target_name;
      st.target_name = target_name;
      st.target_kind = target_kind;
      st.target_spaces = target_spaces;
      st.predicted_ms = sd.predicted_ms;
      st.ddot = std::move(sd);
      steps.push_back(std::move(st));
    } else if (cn.kind == ValueNode::Kind::OpaqueBoundary &&
               (!mat_names.count(cn.id) || target_name == mat_names.at(cn.id))) {
      // ContractDensity (wick) -> populates target_name directly
      ScheduledStep st;
      st.step_id = static_cast<uint32_t>(steps.size());
      st.kind = ScheduledStep::Kind::OpaqueExec;
      st.label = cn.opaque.instance_id + "_to_" + target_name;
      st.target_name = target_name;
      st.target_kind = target_kind;
      st.target_spaces = target_spaces;
      st.opaque.op_kind = cn.opaque.op_kind;
      st.opaque.instance_id = cn.opaque.instance_id;
      st.opaque.orig_tid = cn.opaque.orig_tid;
      st.opaque.guard = c.guard;
      for (uint32_t inp : cn.opaque.input_nodes) {
        auto mit = mat_names.find(inp);
        st.opaque.inputs.push_back(mit != mat_names.end() ? mit->second : arena.node(inp).name);
      }
      st.opaque.bound_outputs = cn.opaque.bound_outputs;
      st.opaque.written_outputs = cn.opaque.written_outputs;
      st.opaque.written_slots = cn.opaque.written_slots;
      st.opaque.out_target = target_name;
      st.predicted_ms = 5.0;
      steps.push_back(std::move(st));
    } else {
      // Input tensor or already-materialized temp Sum / Contract / Ddot (A04 reuse!)
      std::string src_name = mat_names.count(cn.id) ? mat_names.at(cn.id) : cn.name;
      linear_terms.push_back(LinearSourceTerm{src_name, c.ref.perm, c.ref.weight, c.guard});
    }
  }

  if (!linear_terms.empty()) {
    ScheduledStep st;
    st.step_id = static_cast<uint32_t>(steps.size());
    st.kind = ScheduledStep::Kind::LinearLoop;
    st.label = "lin_" + target_name;
    st.target_name = target_name;
    st.target_kind = target_kind;
    st.target_spaces = target_spaces;
    st.linear.out_spaces = target_spaces;
    st.linear.terms = std::move(linear_terms);
    st.linear.predicted_ms = hw.estimate_linear_ms(hw.bytes(target_spaces), st.linear.terms.size());
    st.predicted_ms = st.linear.predicted_ms;
    steps.push_back(std::move(st));
  }
}

inline QueuePlan plan_queue(const Arena& arena, const CostHardwareProfile& hw = {}) {
  QueuePlan plan;
  plan.queue_name = arena.queue_name;
  plan.class_prefix = arena.class_prefix;
  plan.diag_fock_mode = arena.diag_fock_mode;
  plan.reset_tid = arena.reset_tid;
  for (const auto& ot : arena.outputs) plan.outputs.push_back(ot.name);

  UseStats st = compute_use_stats(arena);

  // Identify every intermediate node that MUST be materialized as a TempBuffer:
  // - Any Sum node that is reachable, NOT a protected output sector, AND NOT inlineable LinearCombView
  //   (e.g. opaque inputs, multi-term/contract-bearing intermediate Sums not expanded, rank-0 scalars)
  // - Any Contract/ScalarDdot node that feeds another Contract/ScalarDdot/OpaqueBoundary or is used in >1 Temp/Sector!
  //   Wait: if a Contract/ScalarDdot feeds another Contract/ScalarDdot, or feeds a Weight's ScalarRef, it must be materialized!
  std::unordered_map<uint32_t, std::string> mat_names;
  std::vector<uint32_t> temp_node_ids;

  auto register_temp = [&](uint32_t uid) {
    if (mat_names.count(uid)) return;
    const ValueNode& vn = arena.node(uid);
    if (vn.kind == ValueNode::Kind::Input) return;
    if (st.protected_outputs.count(uid)) return;
    std::string tname = "t_" + std::to_string(uid) + "_" + vn.name;
    // Sanitize C++ identifier characters
    for (char& ch : tname) {
      if (!std::isalnum(static_cast<unsigned char>(ch)) && ch != '_') ch = '_';
    }
    mat_names[uid] = tname;
    temp_node_ids.push_back(uid);
    plan.temps.push_back(TempBufferDecl{tname, vn.spaces, static_cast<size_t>(hw.bytes(vn.spaces))});
  };

  for (uint32_t uid : st.reachable) {
    const ValueNode& vn = arena.node(uid);
    if (vn.kind == ValueNode::Kind::Sum && !st.protected_outputs.count(uid)) {
      // Unmaterialized iff LinearCombView ONLY read by Contract/ScalarDdot (never by OpaqueBoundary or ScalarRef)
      bool need_mat = false;
      if (st.opaque_inputs.count(uid)) need_mat = true;
      else if (vn.spaces.empty()) need_mat = true;  // Rank-0 scalar intermediate
      else if (!eligible_operand_view(arena, uid)) need_mat = true;
      else {
        // Also check if referenced directly by a Sum (not just Contract)
        for (uint32_t cid : st.distinct_consumers[uid]) {
          if (arena.node(cid).kind == ValueNode::Kind::Sum) { need_mat = true; break; }
        }
      }
      if (need_mat) register_temp(uid);
    } else if (vn.kind == ValueNode::Kind::Contract || vn.kind == ValueNode::Kind::ScalarDdot) {
      // Materialize if consumed by another Contract/ScalarDdot or OpaqueBoundary or referenced as ScalarRef
      bool need_mat = st.opaque_inputs.count(uid) > 0;
      if (!need_mat) {
        for (uint32_t cid : st.distinct_consumers[uid]) {
          const ValueNode& cn = arena.node(cid);
          if (cn.kind == ValueNode::Kind::Contract || cn.kind == ValueNode::Kind::ScalarDdot ||
              cn.kind == ValueNode::Kind::OpaqueBoundary) {
            need_mat = true;
            break;
          }
          if (cn.kind == ValueNode::Kind::Sum) {
            for (const auto& t : cn.terms) {
              for (const auto& m : t.ref.weight.terms) {
                for (const auto& a : m.atoms) {
                  if (a.kind == Atom::Kind::ScalarRef && a.id == uid) need_mat = true;
                }
              }
            }
          }
        }
      }
      if (need_mat) register_temp(uid);
    } else if (vn.kind == ValueNode::Kind::OpaqueBoundary && !vn.spaces.empty()) {
      // ContractDensity (wick) writes its own 2-index temp (e.g. I15), consumed with perm {1,0} by LinearLoop into den2!
      register_temp(uid);
    }
  }

  // Decompose EVERY Temp, OutputSector, and OpaqueSink into step-granular StepUnits
  // so dead large TempBuffers (e.g. MRCI 3.14 GB intermediates) are allocated right
  // before production and freed IMMEDIATELY after their last consuming step!
  std::unordered_map<uint32_t, uint32_t> temp_idx_by_node;
  std::unordered_map<std::string, uint32_t> temp_idx_by_name;
  std::vector<size_t> temp_bytes(temp_node_ids.size(), 0);
  std::vector<std::string> temp_name_vec(temp_node_ids.size());
  std::vector<std::vector<Space>> temp_spaces_vec(temp_node_ids.size());
  for (size_t ti = 0; ti < temp_node_ids.size(); ++ti) {
    uint32_t nid = temp_node_ids[ti];
    temp_idx_by_node[nid] = static_cast<uint32_t>(ti);
    temp_idx_by_name[mat_names[nid]] = static_cast<uint32_t>(ti);
    temp_name_vec[ti] = mat_names[nid];
    temp_spaces_vec[ti] = arena.node(nid).spaces;
    temp_bytes[ti] = static_cast<size_t>(hw.bytes(temp_spaces_vec[ti]));
  }

  std::vector<ScheduledStep> raw_steps;

  for (size_t ti = 0; ti < temp_node_ids.size(); ++ti) {
    uint32_t nid = temp_node_ids[ti];
    const ValueNode& vn = arena.node(nid);
    TargetKind tk = vn.spaces.empty() ? TargetKind::ScalarTemp : TargetKind::TempTensor;
    if (vn.kind == ValueNode::Kind::Sum) {
      append_sum_steps(arena, mat_names[nid], tk, vn.spaces, vn.terms, mat_names, hw, raw_steps);
    } else if (vn.kind == ValueNode::Kind::Contract || vn.kind == ValueNode::Kind::ScalarDdot) {
      Contribution single{Ref{vn.id, identity_perm(vn.spaces.size()), Weight::constant(Rational(1))},
                          Guard::Always};
      append_sum_steps(arena, mat_names[nid], tk, vn.spaces, {single}, mat_names, hw, raw_steps);
    } else if (vn.kind == ValueNode::Kind::OpaqueBoundary) {
      Contribution single{Ref{vn.id, identity_perm(vn.spaces.size()), Weight::constant(Rational(1))},
                          vn.opaque.guard};
      append_sum_steps(arena, mat_names[nid], tk, vn.spaces, {single}, mat_names, hw, raw_steps);
    }
  }

  for (const auto& ot : arena.outputs) {
    for (const auto& sec : ot.sectors) {
      const auto& terms = arena.node(sec.root_sum).terms;
      if (sec.pair_exchange_proved) {
        std::vector<Contribution> half_terms;
        std::vector<uint8_t> pi;
        if (prove_sector_pair_exchange(sec.spaces, terms, half_terms, pi)) {
          plan.any_pair_exchange_proved = true;
          std::string sec_tag = ot.name + "_";
          for (Space s : sec.spaces) sec_tag.push_back(space_char(s));
          plan.pair_proved_sectors.push_back(sec_tag);

          ScheduledStep ps;
          ps.kind = ScheduledStep::Kind::PairedSector;
          ps.label = "paired_" + sec_tag;
          ps.target_name = ot.name;
          ps.target_kind = TargetKind::OutputSector;
          ps.target_spaces = sec.spaces;
          ps.paired.out_spaces = sec.spaces;
          ps.paired.pair_perm = pi;
          double paired_ms = 0.0;
          std::vector<ScheduledStep> half_steps;
          append_sum_steps(arena, ot.name, TargetKind::OutputSector, sec.spaces,
                           half_terms, mat_names, hw, half_steps);
          for (auto& hs : half_steps) {
            if (hs.kind == ScheduledStep::Kind::Gemm) {
              paired_ms += hs.gemm.predicted_ms;
              ps.paired.half_gemms.push_back(std::move(hs.gemm));
            } else if (hs.kind == ScheduledStep::Kind::LinearLoop) {
              paired_ms += hs.linear.predicted_ms;
              for (auto& lt : hs.linear.terms) ps.paired.half_linear.push_back(std::move(lt));
            }
          }
          std::vector<ScheduledStep> full_steps;
          append_sum_steps(arena, ot.name, TargetKind::OutputSector, sec.spaces,
                           terms, mat_names, hw, full_steps);
          for (auto& fs : full_steps) {
            if (fs.kind == ScheduledStep::Kind::Gemm) {
              ps.paired.full_gemms.push_back(std::move(fs.gemm));
            } else if (fs.kind == ScheduledStep::Kind::LinearLoop) {
              for (auto& lt : fs.linear.terms) ps.paired.full_linear.push_back(std::move(lt));
            }
          }
          ps.paired.predicted_ms = paired_ms;
          ps.predicted_ms = paired_ms;
          raw_steps.push_back(std::move(ps));
          continue;
        }
      }
      append_sum_steps(arena, ot.name, TargetKind::OutputSector, sec.spaces,
                       terms, mat_names, hw, raw_steps);
    }
  }

  for (uint32_t oid : arena.opaque_sinks) {
    const ValueNode& vn = arena.node(oid);
    ScheduledStep st_op;
    st_op.kind = ScheduledStep::Kind::OpaqueExec;
    st_op.label = vn.opaque.instance_id;
    st_op.target_kind = TargetKind::OutputSector;
    st_op.opaque.op_kind = vn.opaque.op_kind;
    st_op.opaque.instance_id = vn.opaque.instance_id;
    st_op.opaque.orig_tid = vn.opaque.orig_tid;
    st_op.opaque.guard = vn.opaque.guard;
    for (uint32_t inp : vn.opaque.input_nodes) {
      auto mit = mat_names.find(inp);
      st_op.opaque.inputs.push_back(mit != mat_names.end() ? mit->second : arena.node(inp).name);
    }
    st_op.opaque.bound_outputs = vn.opaque.bound_outputs;
    st_op.opaque.written_outputs = vn.opaque.written_outputs;
    st_op.opaque.written_slots = vn.opaque.written_slots;
    st_op.predicted_ms = 0.5;
    raw_steps.push_back(std::move(st_op));
  }

  // Step M-A3: StreamingChain fusion pass with static 3-block ownership prover
  {
    auto collect_ov_temps = [](const OperandViewSpec& ov, const std::unordered_map<std::string, uint32_t>& tmap,
                               const std::unordered_map<uint32_t, uint32_t>& n2t, std::vector<uint32_t>& out) {
      auto add_w = [&](const Weight& w) {
        for (const auto& m : w.terms)
          for (const auto& a : m.atoms)
            if (a.kind == Atom::Kind::ScalarRef) {
              auto it = n2t.find(a.id);
              if (it != n2t.end()) out.push_back(it->second);
            }
      };
      if (!ov.is_linear_comb) {
        auto it = tmap.find(ov.direct_tensor);
        if (it != tmap.end()) out.push_back(it->second);
      } else {
        for (const auto& lt : ov.terms) {
          auto it = tmap.find(lt.tensor_name);
          if (it != tmap.end()) out.push_back(it->second);
          add_w(lt.weight);
        }
      }
    };
    auto collect_step_reads = [&](const ScheduledStep& s, std::vector<uint32_t>& out) {
      auto add_nm = [&](const std::string& nm) {
        auto it = temp_idx_by_name.find(nm);
        if (it != temp_idx_by_name.end()) out.push_back(it->second);
      };
      auto add_w = [&](const Weight& w) {
        for (const auto& m : w.terms)
          for (const auto& a : m.atoms)
            if (a.kind == Atom::Kind::ScalarRef) {
              auto it = temp_idx_by_node.find(a.id);
              if (it != temp_idx_by_node.end()) out.push_back(it->second);
            }
      };
      auto add_g = [&](const GemmSchedule& g) {
        collect_ov_temps(g.opA, temp_idx_by_name, temp_idx_by_node, out);
        collect_ov_temps(g.opB, temp_idx_by_name, temp_idx_by_node, out);
        add_w(g.outer_weight);
      };
      if (s.kind == ScheduledStep::Kind::Gemm) add_g(s.gemm);
      else if (s.kind == ScheduledStep::Kind::LinearLoop) {
        for (const auto& lt : s.linear.terms) { add_nm(lt.tensor_name); add_w(lt.weight); }
      } else if (s.kind == ScheduledStep::Kind::ScalarDdot) {
        collect_ov_temps(s.ddot.opA, temp_idx_by_name, temp_idx_by_node, out);
        if (!s.ddot.is_unary_trace) collect_ov_temps(s.ddot.opB, temp_idx_by_name, temp_idx_by_node, out);
        add_w(s.ddot.outer_weight);
      } else if (s.kind == ScheduledStep::Kind::PairedSector) {
        for (const auto& g : s.paired.half_gemms) add_g(g);
        for (const auto& lt : s.paired.half_linear) { add_nm(lt.tensor_name); add_w(lt.weight); }
        for (const auto& g : s.paired.full_gemms) add_g(g);
        for (const auto& lt : s.paired.full_linear) { add_nm(lt.tensor_name); add_w(lt.weight); }
      } else if (s.kind == ScheduledStep::Kind::OpaqueExec) {
        for (const auto& nm : s.opaque.inputs) add_nm(nm);
      } else if (s.kind == ScheduledStep::Kind::StreamingChain) {
        for (const auto& pr : s.stream_producers) {
          if (pr.kind == SinkKind::Gemm) add_g(pr.gemm);
          else for (const auto& lt : pr.linear.terms) { add_nm(lt.tensor_name); add_w(lt.weight); }
        }
        for (const auto& sk : s.stream_sinks) {
          if (sk.kind == SinkKind::Gemm) add_g(sk.gemm);
          else { add_nm(sk.linear_term.tensor_name); add_w(sk.linear_term.weight); }
        }
      }
    };

    // Candidate temps ordered by decreasing size (>= 1 MiB, rank >= 1)
    std::vector<size_t> cand_order;
    for (size_t ti = 0; ti < temp_node_ids.size(); ++ti) {
      if (temp_bytes[ti] >= 1024ULL * 1024ULL && !temp_spaces_vec[ti].empty()) {
        cand_order.push_back(ti);
      }
    }
    std::sort(cand_order.begin(), cand_order.end(), [&](size_t a, size_t b) {
      return temp_bytes[a] > temp_bytes[b];
    });

    for (size_t ti : cand_order) {
      const std::string& nm = temp_name_vec[ti];
      const std::vector<Space>& tsp = temp_spaces_vec[ti];
      const size_t R_T = tsp.size();
      const uint32_t ti_u = static_cast<uint32_t>(ti);

      // Build current temp->temp reachability graph to prevent cycles
      size_t n_temps = temp_node_ids.size();
      std::vector<std::vector<uint32_t>> adj_t(n_temps);
      for (const auto& s : raw_steps) {
        if (s.target_name.empty()) continue;
        auto wit = temp_idx_by_name.find(s.target_name);
        if (wit == temp_idx_by_name.end()) continue;
        std::vector<uint32_t> rds;
        collect_step_reads(s, rds);
        for (uint32_t r : rds) adj_t[r].push_back(wit->second);
      }
      auto can_reach_any = [&](uint32_t start, const std::vector<uint32_t>& targets) -> bool {
        if (targets.empty()) return false;
        std::vector<bool> vis(n_temps, false);
        std::vector<uint32_t> stq{start};
        vis[start] = true;
        while (!stq.empty()) {
          uint32_t u = stq.back();
          stq.pop_back();
          for (uint32_t t : targets) if (u == t) return true;
          for (uint32_t v : adj_t[u]) {
            if (!vis[v]) { vis[v] = true; stq.push_back(v); }
          }
        }
        return false;
      };

      std::vector<size_t> prod_idxs;
      std::vector<size_t> cons_idxs;
      bool eligible = true;

      auto ov_reads_nm_direct = [&](const OperandViewSpec& ov) {
        return !ov.is_linear_comb && ov.direct_tensor == nm;
      };
      auto ov_mentions_nm_bad = [&](const OperandViewSpec& ov) {
        if (!ov.is_linear_comb) return false;
        for (const auto& lt : ov.terms) if (lt.tensor_name == nm) return true;
        return false;
      };

      for (size_t si = 0; si < raw_steps.size() && eligible; ++si) {
        const auto& s = raw_steps[si];
        if (s.target_name == nm) {
          if (s.kind == ScheduledStep::Kind::Gemm && !s.gemm.gamma6.is_gamma6) {
            if (ov_reads_nm_direct(s.gemm.opA) || ov_reads_nm_direct(s.gemm.opB)) { eligible = false; break; }
            prod_idxs.push_back(si);
          } else if (s.kind == ScheduledStep::Kind::LinearLoop) {
            for (const auto& lt : s.linear.terms) if (lt.tensor_name == nm) { eligible = false; break; }
            if (eligible) prod_idxs.push_back(si);
          } else {
            eligible = false;
          }
          continue;
        }
        // Check reads of nm in non-producer step s
        if (s.kind == ScheduledStep::Kind::Gemm) {
          if (ov_mentions_nm_bad(s.gemm.opA) || ov_mentions_nm_bad(s.gemm.opB)) { eligible = false; break; }
          bool inA = ov_reads_nm_direct(s.gemm.opA);
          bool inB = ov_reads_nm_direct(s.gemm.opB);
          if (inA && inB) { eligible = false; break; }
          if (inA || inB) {
            if (s.gemm.gamma6.is_gamma6) { eligible = false; break; }
            cons_idxs.push_back(si);
          }
        } else if (s.kind == ScheduledStep::Kind::LinearLoop) {
          bool reads_nm = false;
          for (const auto& lt : s.linear.terms) if (lt.tensor_name == nm) { reads_nm = true; break; }
          if (reads_nm) cons_idxs.push_back(si);
        } else {
          std::vector<uint32_t> rds;
          collect_step_reads(s, rds);
          for (uint32_t r : rds) if (r == ti_u) { eligible = false; break; }
        }
      }
      if (!eligible || prod_idxs.empty() || cons_idxs.empty()) continue;

      // Check single distinct non-T temp target across all consumers and acyclicity
      std::string out_temp_target;
      TargetKind out_temp_kind = TargetKind::OutputSector;
      std::vector<Space> out_temp_spaces;
      int temp_sink_targets = 0;
      for (size_t si : cons_idxs) {
        const auto& s = raw_steps[si];
        if (!s.target_name.empty() && temp_idx_by_name.count(s.target_name)) {
          if (s.target_name != out_temp_target) {
            out_temp_target = s.target_name;
            out_temp_kind = s.target_kind;
            out_temp_spaces = s.target_spaces;
            temp_sink_targets++;
          }
        }
      }
      if (temp_sink_targets > 1) continue;
      if (!out_temp_target.empty()) {
        std::vector<uint32_t> external_reads;
        for (size_t pi : prod_idxs) collect_step_reads(raw_steps[pi], external_reads);
        for (size_t ci : cons_idxs) collect_step_reads(raw_steps[ci], external_reads);
        external_reads.erase(std::remove(external_reads.begin(), external_reads.end(), ti_u), external_reads.end());
        uint32_t u_idx = temp_idx_by_name.at(out_temp_target);
        if (can_reach_any(u_idx, external_reads)) continue;
      }

      // Build StreamProducers and StreamSinks templates
      std::vector<StreamProducer> prods;
      double prod_sum_ms = 0.0;
      for (size_t pi : prod_idxs) {
        const auto& ps = raw_steps[pi];
        StreamProducer sp;
        if (ps.kind == ScheduledStep::Kind::Gemm) {
          sp.kind = SinkKind::Gemm;
          sp.gemm = ps.gemm;
        } else {
          sp.kind = SinkKind::Linear;
          sp.linear = ps.linear;
        }
        prod_sum_ms += ps.predicted_ms;
        prods.push_back(std::move(sp));
      }

      std::vector<StreamSink> sinks;
      double sink_sum_ms = 0.0;
      for (size_t ci : cons_idxs) {
        const auto& cs = raw_steps[ci];
        if (cs.kind == ScheduledStep::Kind::Gemm) {
          StreamSink sk;
          sk.kind = SinkKind::Gemm;
          sk.target_name = cs.target_name;
          sk.target_kind = cs.target_kind;
          sk.target_spaces = cs.target_spaces;
          sk.temp_is_opA = (!cs.gemm.opA.is_linear_comb && cs.gemm.opA.direct_tensor == nm);
          sk.gemm = cs.gemm;
          sink_sum_ms += cs.predicted_ms;
          sinks.push_back(std::move(sk));
        } else {
          int n_t_terms = 0;
          for (const auto& lt : cs.linear.terms) if (lt.tensor_name == nm) n_t_terms++;
          double share_ms = cs.linear.terms.empty() ? cs.predicted_ms
              : cs.predicted_ms * (static_cast<double>(n_t_terms) / static_cast<double>(cs.linear.terms.size()));
          sink_sum_ms += share_ms;
          for (const auto& lt : cs.linear.terms) {
            if (lt.tensor_name != nm) continue;
            StreamSink sk;
            sk.kind = SinkKind::Linear;
            sk.target_name = cs.target_name;
            sk.target_kind = cs.target_kind;
            sk.target_spaces = cs.target_spaces;
            sk.linear_term = lt;
            sinks.push_back(std::move(sk));
          }
        }
      }

      const double alloc_ms = hw.estimate_alloc_temp_ms(static_cast<double>(temp_bytes[ti]));
      const double unfused_ms = alloc_ms + prod_sum_ms + sink_sum_ms;

      // Enumerate axis partition candidates: 2-axis subsets of Virt (or Closed), and 1-axis + 1 inner (for RowOwner)
      struct AxisCand {
        std::vector<uint8_t> outer;
        std::vector<uint8_t> inner;
        bool try_swap_orbit;
      };
      std::vector<AxisCand> acands;
      std::vector<uint8_t> virt_axes, closed_axes;
      for (uint8_t ax = 0; ax < R_T; ++ax) {
        if (tsp[ax] == Space::Virt) virt_axes.push_back(ax);
        else if (tsp[ax] == Space::Closed) closed_axes.push_back(ax);
      }
      const auto& pref_axes = (virt_axes.size() >= 2) ? virt_axes :
                              (!virt_axes.empty() ? virt_axes : closed_axes);
      for (size_t i = 0; i < pref_axes.size(); ++i) {
        for (size_t j = i + 1; j < pref_axes.size(); ++j) {
          uint8_t a0 = pref_axes[i], a1 = pref_axes[j];
          if (tsp[a0] == tsp[a1]) acands.push_back({{a0, a1}, {}, true});
          acands.push_back({{a0, a1}, {}, false});
        }
      }
      for (size_t i = 0; i < pref_axes.size(); ++i) {
        uint8_t a0 = pref_axes[i];
        std::vector<uint8_t> inn;
        for (size_t j = 0; j < pref_axes.size(); ++j) {
          if (j != i) { inn.push_back(pref_axes[j]); break; }
        }
        if (hw.tiles(tsp[a0]) >= 4 || inn.empty()) {
          acands.push_back({{a0}, inn, false});
        }
      }

      // Evaluate candidates via static 3-block ownership prover
      bool found_best = false;
      double best_score = 1e30;
      double best_stream_ms = 0.0;
      StreamOwnership best_own = StreamOwnership::Ordered;
      std::vector<uint8_t> best_outer, best_inner;
      std::vector<bool> best_use_private;
      std::vector<int> best_priv_group;

      for (const auto& ac : acands) {
        // Compute slab size in elements/bytes at hw dims
        std::vector<bool> is_stream_ax(R_T, false);
        for (uint8_t ax : ac.outer) is_stream_ax[ax] = true;
        for (uint8_t ax : ac.inner) is_stream_ax[ax] = true;
        double slab_elems = 1.0;
        for (uint8_t ax = 0; ax < R_T; ++ax) {
          size_t ex = hw.extent(tsp[ax]);
          slab_elems *= is_stream_ax[ax]
              ? static_cast<double>(std::min(hw.tile_size, ex))
              : static_cast<double>(ex);
        }
        double slab_bytes = slab_elems * 8.0;
        if (slab_bytes > hw.stream_slab_budget_bytes) continue;

        // Build 3-block jobs for static ownership proof
        struct MockJob { std::vector<std::vector<uint8_t>> tuples; };
        std::vector<MockJob> jobs;
        if (ac.try_swap_orbit) {
          for (uint8_t u = 0; u < 3; ++u) {
            for (uint8_t v = u; v < 3; ++v) {
              MockJob mj;
              mj.tuples.push_back({u, v});
              if (u < v) mj.tuples.push_back({v, u});
              jobs.push_back(std::move(mj));
            }
          }
        } else if (ac.outer.size() == 1) {
          for (uint8_t u = 0; u < 3; ++u) jobs.push_back({{{u}}});
        } else if (ac.outer.size() == 2) {
          for (uint8_t u = 0; u < 3; ++u)
            for (uint8_t v = 0; v < 3; ++v) jobs.push_back({{{u, v}}});
        } else {
          continue;
        }

        // Compute Writes(sink, job) in 3-block universe
        auto compute_sink_writes = [&](const StreamSink& sk, const MockJob& mj) -> std::vector<uint32_t> {
          std::vector<uint32_t> out_tiles_written;
          size_t R_out = sk.target_spaces.size();
          if (R_out == 0) {
            out_tiles_written.push_back(0);
            return out_tiles_written;
          }
          for (const auto& tup : mj.tuples) {
            std::vector<int> pinned(R_out, -1);
            bool conflict_same_axis = false;
            if (sk.kind == SinkKind::Gemm) {
              const auto& opT_axes = sk.temp_is_opA ? sk.gemm.opA_axes : sk.gemm.opB_axes;
              for (size_t k = 0; k < ac.outer.size(); ++k) {
                int8_t tag = opT_axes[ac.outer[k]];
                if (tag >= 0) {
                  if (pinned[tag] >= 0 && pinned[tag] != tup[k]) conflict_same_axis = true;
                  pinned[tag] = tup[k];
                }
              }
            } else {
              for (size_t i = 0; i < R_out; ++i) {
                uint8_t p = sk.linear_term.perm[i];
                for (size_t k = 0; k < ac.outer.size(); ++k) {
                  if (p == ac.outer[k]) {
                    if (pinned[i] >= 0 && pinned[i] != tup[k]) conflict_same_axis = true;
                    pinned[i] = tup[k];
                  }
                }
              }
            }
            if (conflict_same_axis) continue;
            // Enumerate all consistent 3-block tuples
            std::function<void(size_t, uint32_t)> enum_out = [&](size_t d, uint32_t code) {
              if (d == R_out) { out_tiles_written.push_back(code); return; }
              if (pinned[d] >= 0) {
                enum_out(d + 1, code * 3U + static_cast<uint32_t>(pinned[d]));
              } else {
                for (uint32_t b = 0; b < 3; ++b) enum_out(d + 1, code * 3U + b);
              }
            };
            enum_out(0, 0);
          }
          std::sort(out_tiles_written.begin(), out_tiles_written.end());
          out_tiles_written.erase(std::unique(out_tiles_written.begin(), out_tiles_written.end()),
                                  out_tiles_written.end());
          return out_tiles_written;
        };

        auto sets_disjoint = [](const std::vector<std::vector<uint32_t>>& by_job) -> bool {
          std::unordered_set<uint32_t> seen;
          for (const auto& s : by_job) {
            for (uint32_t c : s) {
              if (!seen.insert(c).second) return false;
            }
          }
          return true;
        };

        std::vector<bool> sink_priv(sinks.size(), false);
        std::vector<std::vector<std::vector<uint32_t>>> sink_job_sets(sinks.size());
        for (size_t ski = 0; ski < sinks.size(); ++ski) {
          sink_job_sets[ski].resize(jobs.size());
          for (size_t ji = 0; ji < jobs.size(); ++ji) {
            sink_job_sets[ski][ji] = compute_sink_writes(sinks[ski], jobs[ji]);
          }
          if (!sets_disjoint(sink_job_sets[ski])) sink_priv[ski] = true;
        }

        // Cross-sink collision check on non-private sinks sharing same (target_name, target_spaces)
        std::map<std::pair<std::string, std::vector<Space>>, std::vector<size_t>> target_groups;
        for (size_t ski = 0; ski < sinks.size(); ++ski) {
          target_groups[{sinks[ski].target_name, sinks[ski].target_spaces}].push_back(ski);
        }
        for (const auto& [tg, idxs] : target_groups) {
          std::vector<std::vector<uint32_t>> merged_by_job(jobs.size());
          for (size_t ski : idxs) {
            if (sink_priv[ski]) continue;
            for (size_t ji = 0; ji < jobs.size(); ++ji) {
              merged_by_job[ji].insert(merged_by_job[ji].end(),
                                       sink_job_sets[ski][ji].begin(), sink_job_sets[ski][ji].end());
            }
          }
          for (auto& mv : merged_by_job) {
            std::sort(mv.begin(), mv.end());
            mv.erase(std::unique(mv.begin(), mv.end()), mv.end());
          }
          if (!sets_disjoint(merged_by_job)) {
            for (size_t ski : idxs) sink_priv[ski] = true;
          }
        }

        // Assign private groups & check private_budget
        std::map<std::pair<std::string, std::vector<Space>>, int> priv_group_map;
        std::vector<int> sink_pg(sinks.size(), -1);
        double total_priv_bytes = 0.0;
        bool any_priv = false, any_direct = false;
        for (size_t ski = 0; ski < sinks.size(); ++ski) {
          if (sink_priv[ski]) {
            any_priv = true;
            auto key = std::make_pair(sinks[ski].target_name, sinks[ski].target_spaces);
            auto it = priv_group_map.find(key);
            if (it == priv_group_map.end()) {
              int gid = static_cast<int>(priv_group_map.size());
              priv_group_map[key] = gid;
              sink_pg[ski] = gid;
              total_priv_bytes += hw.bytes(sinks[ski].target_spaces);
            } else {
              sink_pg[ski] = it->second;
            }
          } else {
            any_direct = true;
          }
        }
        if (total_priv_bytes > hw.stream_private_budget_bytes) continue;
        if (priv_group_map.size() > 4) continue;

        StreamOwnership own;
        if (!any_priv) own = ac.try_swap_orbit ? StreamOwnership::SwapOrbit : StreamOwnership::Ordered;
        else if (any_direct) own = StreamOwnership::RowOwner;
        else own = StreamOwnership::PrivateReduction;

        // Roofline streaming estimate: replaces T DRAM/scratch write+read with L2 resident traffic + zero alloc penalty
        double t_bytes = static_cast<double>(temp_bytes[ti]);
        double old_t_io_ms = (t_bytes * (1.0 + static_cast<double>(sinks.size())) /
                              (hw.effective_bw_gbs(t_bytes, t_bytes > hw.rma_scratch_min_bytes) * 1e9)) * 1e3;
        double new_t_io_ms = (t_bytes * (1.0 + static_cast<double>(sinks.size())) /
                              (hw.bw_l2_gbs * 1e9)) * 1e3;
        double priv_merge_ms = any_priv ? ((total_priv_bytes * 8.0) / (hw.bw_dram_gbs * 1e9)) * 1e3 : 0.0;
        double stream_ms = std::max(0.01, unfused_ms - alloc_ms - old_t_io_ms + new_t_io_ms + priv_merge_ms);
        if (stream_ms > hw.stream_min_benefit_ratio * unfused_ms) continue;

        double sc_metric = stream_ms + 0.05 * (total_priv_bytes / (1024.0 * 1024.0)) +
                           (own == StreamOwnership::SwapOrbit ? 0.0 : 0.001);
        if (!found_best || sc_metric < best_score) {
          found_best = true;
          best_score = sc_metric;
          best_stream_ms = stream_ms;
          best_own = own;
          best_outer = ac.outer;
          best_inner = ac.inner;
          best_use_private = std::move(sink_priv);
          best_priv_group = std::move(sink_pg);
        }
      }

      if (!found_best) continue;

      // Commit StreamingChain!
      for (size_t ski = 0; ski < sinks.size(); ++ski) {
        sinks[ski].use_private = best_use_private[ski];
        sinks[ski].private_group = best_priv_group[ski];
      }

      ScheduledStep sc;
      sc.kind = ScheduledStep::Kind::StreamingChain;
      sc.label = "stream_" + nm;
      sc.target_name = out_temp_target;
      sc.target_kind = out_temp_target.empty() ? TargetKind::OutputSector : out_temp_kind;
      sc.target_spaces = out_temp_target.empty() ? tsp : out_temp_spaces;
      sc.stream_temp_name = nm;
      sc.stream_temp_spaces = tsp;
      sc.stream_temp_bytes = temp_bytes[ti];
      sc.stream_ownership = best_own;
      sc.stream_outer_axes = std::move(best_outer);
      sc.stream_inner_axes = std::move(best_inner);
      sc.stream_producers = std::move(prods);
      sc.stream_sinks = std::move(sinks);
      sc.predicted_ms = best_stream_ms;
      sc.stream_unfused_ms = unfused_ms;

      // Exact unfused fallback sequence: [AllocTemp, producers..., consumers..., FreeTemp]
      {
        ScheduledStep al;
        al.kind = ScheduledStep::Kind::AllocTemp;
        al.label = "alloc_" + nm;
        al.target_name = nm;
        al.target_kind = TargetKind::TempTensor;
        al.target_spaces = tsp;
        al.temp_bytes = temp_bytes[ti];
        al.predicted_ms = alloc_ms;
        sc.stream_fallback_steps.push_back(std::move(al));
      }
      for (size_t pi : prod_idxs) sc.stream_fallback_steps.push_back(raw_steps[pi]);
      std::unordered_set<size_t> drop_set(prod_idxs.begin(), prod_idxs.end());
      for (size_t ci : cons_idxs) {
        ScheduledStep& cs = raw_steps[ci];
        if (cs.kind == ScheduledStep::Kind::Gemm) {
          sc.stream_fallback_steps.push_back(cs);
          drop_set.insert(ci);
        } else {
          ScheduledStep fb_lin = cs;
          fb_lin.linear.terms.clear();
          std::vector<LinearSourceTerm> keep_terms;
          for (auto& lt : cs.linear.terms) {
            if (lt.tensor_name == nm) fb_lin.linear.terms.push_back(lt);
            else keep_terms.push_back(std::move(lt));
          }
          fb_lin.linear.predicted_ms = hw.estimate_linear_ms(hw.bytes(cs.target_spaces), fb_lin.linear.terms.size());
          fb_lin.predicted_ms = fb_lin.linear.predicted_ms;
          sc.stream_fallback_steps.push_back(std::move(fb_lin));
          if (keep_terms.empty()) {
            drop_set.insert(ci);
          } else {
            cs.linear.terms = std::move(keep_terms);
            cs.linear.predicted_ms = hw.estimate_linear_ms(hw.bytes(cs.target_spaces), cs.linear.terms.size());
            cs.predicted_ms = cs.linear.predicted_ms;
          }
        }
      }
      {
        ScheduledStep fr;
        fr.kind = ScheduledStep::Kind::FreeTemp;
        fr.label = "free_" + nm;
        fr.target_name = nm;
        fr.target_kind = TargetKind::TempTensor;
        fr.target_spaces = tsp;
        fr.temp_bytes = temp_bytes[ti];
        sc.stream_fallback_steps.push_back(std::move(fr));
      }

      std::vector<ScheduledStep> next_raw;
      next_raw.reserve(raw_steps.size() - drop_set.size() + 1);
      for (size_t si = 0; si < raw_steps.size(); ++si) {
        if (!drop_set.count(si)) next_raw.push_back(std::move(raw_steps[si]));
      }
      next_raw.push_back(std::move(sc));
      raw_steps = std::move(next_raw);
    }
  }

  // Extract read/write Temp indices for each step in raw_steps
  std::vector<int> step_writes_temp(raw_steps.size(), -1);
  std::vector<std::vector<uint32_t>> step_reads_temps(raw_steps.size());
  std::vector<int> temp_rem_producers(temp_node_ids.size(), 0);
  std::vector<int> temp_rem_readers(temp_node_ids.size(), 0);

  auto add_temp_name = [&](const std::string& nm, std::vector<uint32_t>& out) {
    auto it = temp_idx_by_name.find(nm);
    if (it != temp_idx_by_name.end()) out.push_back(it->second);
  };
  auto add_w_temps = [&](const Weight& w, std::vector<uint32_t>& out) {
    for (const auto& m : w.terms) {
      for (const auto& a : m.atoms) {
        if (a.kind == Atom::Kind::ScalarRef) {
          auto it = temp_idx_by_node.find(a.id);
          if (it != temp_idx_by_node.end()) out.push_back(it->second);
        }
      }
    }
  };
  auto add_op_temps = [&](const OperandViewSpec& ov, std::vector<uint32_t>& out) {
    if (!ov.is_linear_comb) {
      add_temp_name(ov.direct_tensor, out);
    } else {
      for (const auto& lt : ov.terms) {
        add_temp_name(lt.tensor_name, out);
        add_w_temps(lt.weight, out);
      }
    }
  };
  auto add_gemm_temps = [&](const GemmSchedule& g, std::vector<uint32_t>& out) {
    add_op_temps(g.opA, out);
    add_op_temps(g.opB, out);
    add_w_temps(g.outer_weight, out);
  };

  for (size_t si = 0; si < raw_steps.size(); ++si) {
    const auto& s = raw_steps[si];
    if (!s.target_name.empty()) {
      auto wit = temp_idx_by_name.find(s.target_name);
      if (wit != temp_idx_by_name.end()) {
        step_writes_temp[si] = static_cast<int>(wit->second);
        temp_rem_producers[wit->second]++;
      }
    }
    auto& rd = step_reads_temps[si];
    if (s.kind == ScheduledStep::Kind::Gemm) add_gemm_temps(s.gemm, rd);
    else if (s.kind == ScheduledStep::Kind::LinearLoop) {
      for (const auto& lt : s.linear.terms) {
        add_temp_name(lt.tensor_name, rd);
        add_w_temps(lt.weight, rd);
      }
    } else if (s.kind == ScheduledStep::Kind::ScalarDdot) {
      add_op_temps(s.ddot.opA, rd);
      if (!s.ddot.is_unary_trace) add_op_temps(s.ddot.opB, rd);
      add_w_temps(s.ddot.outer_weight, rd);
    } else if (s.kind == ScheduledStep::Kind::PairedSector) {
      for (const auto& g : s.paired.half_gemms) add_gemm_temps(g, rd);
      for (const auto& lt : s.paired.half_linear) { add_temp_name(lt.tensor_name, rd); add_w_temps(lt.weight, rd); }
      for (const auto& g : s.paired.full_gemms) add_gemm_temps(g, rd);
      for (const auto& lt : s.paired.full_linear) { add_temp_name(lt.tensor_name, rd); add_w_temps(lt.weight, rd); }
    } else if (s.kind == ScheduledStep::Kind::OpaqueExec) {
      for (const auto& nm : s.opaque.inputs) add_temp_name(nm, rd);
    } else if (s.kind == ScheduledStep::Kind::StreamingChain) {
      for (const auto& pr : s.stream_producers) {
        if (pr.kind == SinkKind::Gemm) add_gemm_temps(pr.gemm, rd);
        else {
          for (const auto& lt : pr.linear.terms) { add_temp_name(lt.tensor_name, rd); add_w_temps(lt.weight, rd); }
        }
      }
      for (const auto& sk : s.stream_sinks) {
        if (sk.kind == SinkKind::Gemm) add_gemm_temps(sk.gemm, rd);
        else { add_temp_name(sk.linear_term.tensor_name, rd); add_w_temps(sk.linear_term.weight, rd); }
      }
      auto self_it = temp_idx_by_name.find(s.stream_temp_name);
      if (self_it != temp_idx_by_name.end()) {
        rd.erase(std::remove(rd.begin(), rd.end(), self_it->second), rd.end());
      }
    }
    std::sort(rd.begin(), rd.end());
    rd.erase(std::unique(rd.begin(), rd.end()), rd.end());
    for (uint32_t ti : rd) temp_rem_readers[ti]++;
  }

  // Step-granular liveness scheduler
  std::vector<bool> step_done(raw_steps.size(), false);
  std::vector<bool> temp_alive(temp_node_ids.size(), false);
  size_t cur_live = 0;

  auto release_dead_temps = [&]() {
    for (size_t ti = 0; ti < temp_node_ids.size(); ++ti) {
      if (temp_alive[ti] && temp_rem_producers[ti] == 0 && temp_rem_readers[ti] == 0) {
        temp_alive[ti] = false;
        size_t b = temp_bytes[ti];
        cur_live -= b;
        ScheduledStep f;
        f.step_id = static_cast<uint32_t>(plan.steps.size());
        f.kind = ScheduledStep::Kind::FreeTemp;
        f.label = "free_" + temp_name_vec[ti];
        f.target_name = temp_name_vec[ti];
        f.target_kind = temp_spaces_vec[ti].empty() ? TargetKind::ScalarTemp : TargetKind::TempTensor;
        f.target_spaces = temp_spaces_vec[ti];
        f.temp_bytes = b;
        plan.steps.push_back(std::move(f));
      }
    }
  };

  for (size_t iter = 0; iter < raw_steps.size(); ++iter) {
    int best_si = -1;
    double best_prio = -1e30;
    for (size_t si = 0; si < raw_steps.size(); ++si) {
      if (step_done[si]) continue;
      bool ready = true;
      for (uint32_t ti : step_reads_temps[si]) {
        if (temp_rem_producers[ti] > 0) { ready = false; break; }
      }
      if (!ready) continue;

      double freed_now = 0.0;
      double drain_progress = 0.0;
      for (uint32_t ti : step_reads_temps[si]) {
        if (temp_alive[ti]) {
          if (temp_rem_readers[ti] == 1) freed_now += static_cast<double>(temp_bytes[ti]);
          drain_progress += static_cast<double>(temp_bytes[ti]) / std::max(1, temp_rem_readers[ti]);
        }
      }
      int wt = step_writes_temp[si];
      double new_alloc_cost = (wt >= 0 && !temp_alive[wt]) ? static_cast<double>(temp_bytes[wt]) : 0.0;
      // Highest priority: steps that write directly to Output/Opaque (wt < 0) or finish an alive Temp or free huge Temps,
      // while deferring brand-new huge Temp allocations until no consumer can progress!
      double output_bonus = (wt < 0) ? 1e12 : (temp_alive[wt] ? 5e11 : 0.0);
      double prio = output_bonus + 10.0 * freed_now + 0.1 * drain_progress - 2.0 * new_alloc_cost;
      if (prio > best_prio) {
        best_prio = prio;
        best_si = static_cast<int>(si);
      }
    }
    if (best_si < 0) {
      throw std::runtime_error("Cyclic dependency detected in v2 step scheduler for " + arena.queue_name);
    }

    step_done[best_si] = true;
    int wt = step_writes_temp[best_si];
    if (wt >= 0 && !temp_alive[wt]) {
      ScheduledStep al;
      al.step_id = static_cast<uint32_t>(plan.steps.size());
      al.kind = ScheduledStep::Kind::AllocTemp;
      al.label = "alloc_" + temp_name_vec[wt];
      al.target_name = temp_name_vec[wt];
      al.target_kind = temp_spaces_vec[wt].empty() ? TargetKind::ScalarTemp : TargetKind::TempTensor;
      al.target_spaces = temp_spaces_vec[wt];
      al.temp_bytes = temp_bytes[wt];
      al.predicted_ms = hw.estimate_alloc_temp_ms(static_cast<double>(temp_bytes[wt]));
      plan.steps.push_back(std::move(al));
      temp_alive[wt] = true;
      cur_live += temp_bytes[wt];
      plan.total_allocated_bytes += temp_bytes[wt];
      plan.peak_live_bytes = std::max(plan.peak_live_bytes, cur_live);
    }

    ScheduledStep s = std::move(raw_steps[best_si]);
    s.step_id = static_cast<uint32_t>(plan.steps.size());
    plan.steps.push_back(std::move(s));

    if (wt >= 0) temp_rem_producers[wt]--;
    for (uint32_t ti : step_reads_temps[best_si]) temp_rem_readers[ti]--;
    release_dead_temps();
  }

  for (const auto& s : plan.steps) plan.total_predicted_ms += s.predicted_ms;
  return plan;
}

}  // namespace smith_v2
