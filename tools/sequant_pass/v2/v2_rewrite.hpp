#pragma once
// General algebraic rewrite passes for v2 DAG compiler:
// 1. Unified Consumer Elimination (single-term aliases, unary diag-Fock trace fusion,
//    single-consumer intermediate expansion preserving OpaqueBoundary & Gamma6 rules).
// 2. Exact Bilinear Star Factoring over sparse coefficient matrices (merges shared-factor
//    contractions into LinearCombView or compact Sum factors strictly reducing FLOPs/GEMMs).
// 3. Linear + Scalar + DiagEig + e0 coalescing inside Sums.

#include "v2_canonical.hpp"
#include "v2_ir.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace smith_v2 {

struct UseStats {
  std::unordered_set<uint32_t> reachable;
  std::unordered_map<uint32_t, int> ref_count;
  std::unordered_map<uint32_t, std::unordered_set<uint32_t>> distinct_consumers;
  std::unordered_set<uint32_t> opaque_inputs;
  std::unordered_set<uint32_t> protected_outputs;
};

inline UseStats compute_use_stats(const Arena& arena) {
  UseStats st;
  for (const auto& ot : arena.outputs) {
    for (const auto& sec : ot.sectors) st.protected_outputs.insert(sec.root_sum);
  }

  std::vector<uint32_t> stack;
  for (const auto& ot : arena.outputs) {
    for (const auto& sec : ot.sectors) stack.push_back(sec.root_sum);
  }
  for (uint32_t oid : arena.opaque_sinks) stack.push_back(oid);

  while (!stack.empty()) {
    uint32_t u = stack.back();
    stack.pop_back();
    if (!st.reachable.insert(u).second) continue;
    const ValueNode& vn = arena.node(u);
    auto record_child = [&](uint32_t child, bool is_opaque_inp) {
      if (child == UINT32_MAX) return;
      st.ref_count[child]++;
      st.distinct_consumers[child].insert(u);
      if (is_opaque_inp) st.opaque_inputs.insert(child);
      stack.push_back(child);
    };
    auto record_weight_scalars = [&](const Weight& w) {
      for (const auto& m : w.terms) {
        for (const auto& a : m.atoms) {
          if (a.kind == Atom::Kind::ScalarRef) record_child(a.id, false);
        }
      }
    };

    if (vn.kind == ValueNode::Kind::Sum) {
      for (const auto& c : vn.terms) {
        record_child(c.ref.node, false);
        record_weight_scalars(c.ref.weight);
      }
    } else if (vn.kind == ValueNode::Kind::Contract || vn.kind == ValueNode::Kind::ScalarDdot) {
      record_child(vn.contract.lhs_node, false);
      if (vn.contract.rhs_node != UINT32_MAX) record_child(vn.contract.rhs_node, false);
    } else if (vn.kind == ValueNode::Kind::OpaqueBoundary) {
      for (uint32_t inp : vn.opaque.input_nodes) record_child(inp, true);
    }
  }
  return st;
}

// Check if a Sum node is an unmaterializable LinearComb of Input tensors with Always guard
// (safe for Sum-in-Sum algebraic expansion without guard/term blowup).
inline bool eligible_sum_expansion(const Arena& arena, uint32_t node_id) {
  const ValueNode& vn = arena.node(node_id);
  if (vn.kind == ValueNode::Kind::Input) return true;
  if (vn.kind != ValueNode::Kind::Sum || vn.terms.empty()) return false;
  for (const auto& c : vn.terms) {
    if (c.guard != Guard::Always) return false;
    if (arena.node(c.ref.node).kind != ValueNode::Kind::Input) return false;
  }
  return true;
}

// Check if a Sum node can stay unmaterialized as an on-the-fly LinearCombView operand
// (permits guarded Input terms up to 8 terms).
inline bool eligible_operand_view(const Arena& arena, uint32_t node_id) {
  const ValueNode& vn = arena.node(node_id);
  if (vn.kind != ValueNode::Kind::Sum || vn.terms.empty() || vn.terms.size() > 8) return false;
  for (const auto& c : vn.terms) {
    if (!is_valid_guard_mask(static_cast<uint8_t>(c.guard))) return false;
    if (arena.node(c.ref.node).kind != ValueNode::Kind::Input) return false;
  }
  return true;
}

inline bool is_linear_comb_of_inputs(const Arena& arena, uint32_t node_id) {
  return eligible_sum_expansion(arena, node_id);
}

// Check whether a Weight only references constant/e0/ScalarRef and at most Eig on axes within `allowed_axes`.
inline bool weight_fits_axes(const Weight& w, const std::vector<bool>& allowed_axis) {
  for (const auto& m : w.terms) {
    for (const auto& a : m.atoms) {
      if (a.kind == Atom::Kind::Eig) {
        if (a.id >= allowed_axis.size() || !allowed_axis[a.id]) return false;
      }
    }
  }
  return true;
}

// Unified consumer elimination pass:
// - Fuses unary diagonal Fock trace over a binary Contract into a single ScalarDdot with k_eigs
// - Folds 1-term Sum operands into consuming Contract / ScalarDdot (lifting scalars/free-eig to caller!)
// - Expands Sum-in-Sum intermediates when safe (distinct_consumers == 1, or small/pure-linear, avoiding exponential blowup)
inline void eliminate_consumers(Arena& arena) {
  for (int pass = 0; pass < 8; ++pass) {
    bool changed = false;
    UseStats st = compute_use_stats(arena);

    // 1. Fuse unary diag-Fock trace over binary Contract: trace(eig, Contract(A, B)) -> ScalarDdot(A, B, k_eigs)
    for (uint32_t uid : st.reachable) {
      ValueNode& un = arena.node(uid);
      if (un.kind != ValueNode::Kind::ScalarDdot || un.contract.rhs_node != UINT32_MAX) continue;
      // Only handle 2D trace where lhs_node is a Sum with a Contract child (or direct Contract)
      uint32_t s_id = un.contract.lhs_node;
      const ValueNode& sn = arena.node(s_id);
      if (sn.kind != ValueNode::Kind::Sum || sn.terms.size() != 1) continue;
      const auto& sterm = sn.terms[0];
      if (sterm.ref.weight.has_atoms()) continue;
      const ValueNode& cn = arena.node(sterm.ref.node);
      if (cn.kind != ValueNode::Kind::Contract || cn.contract.gamma6.is_gamma6) continue;
      if (st.distinct_consumers[s_id].size() > 1) continue;

      Rational c_scale = sterm.ref.weight.constant_val();
      Guard fused_g = sterm.guard;
      if (!c_scale.is_one() || fused_g != Guard::Always) {
        bool all_sum_callers = true;
        for (uint32_t cid : st.distinct_consumers[uid]) {
          if (arena.node(cid).kind != ValueNode::Kind::Sum) {
            all_sum_callers = false;
            break;
          }
        }
        if (!all_sum_callers) continue;
      }

      // Map sn outputs [0..R-1] -> cn outputs via sterm.ref.perm, and un's lhs_axes map sn axes to k_trace!
      ContractData new_cd = cn.contract;
      // Relabel free axes (>=0) of new_cd that get identified by un.contract.lhs_axes to trace k indices!
      // Wait: new_cd currently has free axes 0..R-1, and internal contracted axes -1..-K_int.
      int nK_int = static_cast<int>(new_cd.k_spaces.size());
      size_t R = cn.spaces.size();
      std::vector<int8_t> free_to_trace_k(R, -1);
      // sterm reads cn[sterm.ref.perm[sn_ax]], and un maps sn_ax to trace_k (<0)!
      // Shift trace_k from {-1,-2,...} below internal k indices
      std::vector<Space> extra_k_spaces = un.contract.k_spaces;
      for (size_t sn_ax = 0; sn_ax < un.contract.lhs_axes.size(); ++sn_ax) {
        uint8_t cn_ax = sterm.ref.perm[sn_ax];
        int8_t trace_k_orig = un.contract.lhs_axes[sn_ax];  // -1, -2, ...
        int trace_idx = -1 - trace_k_orig;
        free_to_trace_k[cn_ax] = static_cast<int8_t>(-1 - (nK_int + trace_idx));
      }
      auto map_axis = [&](int8_t ax) -> int8_t {
        if (ax >= 0) return free_to_trace_k[ax];
        return ax;
      };
      for (auto& ax : new_cd.lhs_axes) ax = map_axis(ax);
      for (auto& ax : new_cd.rhs_axes) ax = map_axis(ax);
      new_cd.out_spaces.clear();
      for (Space sp : extra_k_spaces) new_cd.k_spaces.push_back(sp);
      for (const auto& ke : un.contract.k_eigs) {
        new_cd.k_eigs.push_back(KDiagEig{static_cast<uint8_t>(nK_int + ke.k_idx), ke.space});
      }

      un.contract = std::move(new_cd);
      un.spaces.clear();
      un.name += "_fused";
      // Propagate c_scale / guard into all callers referencing uid!
      if (!c_scale.is_one() || fused_g != Guard::Always) {
        for (uint32_t cid : st.distinct_consumers[uid]) {
          ValueNode& caller = arena.node(cid);
          if (caller.kind == ValueNode::Kind::Sum) {
            std::vector<Contribution> kept_terms;
            kept_terms.reserve(caller.terms.size());
            for (auto& t : caller.terms) {
              if (t.ref.node == uid) {
                auto [ok, mg] = intersect_guard(t.guard, fused_g);
                if (!ok) {
                  // Mutually exclusive guards evaluate identically to 0; drop the term.
                  continue;
                }
                t.ref.weight = t.ref.weight.scaled(c_scale);
                t.guard = mg;
              }
              kept_terms.push_back(std::move(t));
            }
            caller.terms = std::move(kept_terms);
          }
        }
      }
      changed = true;
    }

    // 2. Inline 1-term Sum operands into Contract / ScalarDdot (moving perm, Eig on k -> k_eigs,
    // and constant/free-Eig scalars up into a 1-term wrapper Sum or direct callers).
    st = compute_use_stats(arena);
    std::vector<uint32_t> cur_reach(st.reachable.begin(), st.reachable.end());
    for (uint32_t uid : cur_reach) {
      ValueNode& vn = arena.node(uid);
      if (vn.kind != ValueNode::Kind::Contract && vn.kind != ValueNode::Kind::ScalarDdot) continue;
      if (vn.contract.rhs_node == UINT32_MAX) continue;

      auto try_inline_op = [&](uint32_t& op_node, std::vector<int8_t>& op_axes) -> bool {
        const ValueNode& sn = arena.node(op_node);
        if (sn.kind != ValueNode::Kind::Sum || sn.terms.size() != 1) return false;
        const auto& sub = sn.terms[0];
        if (sub.guard != Guard::Always) return false;
        if (arena.node(sub.ref.node).kind == ValueNode::Kind::OpaqueBoundary) return false;
        // Weight on single term must have single monomial (no sum of multiple monomials mixed across free & k)
        if (sub.ref.weight.terms.size() != 1) return false;
        const Monomial& mon = sub.ref.weight.terms[0];
        // Cannot absorb free-axis Eig unless single caller or uniform wrapper; check if ALL atoms are Eig on k-axes OR uniform scalar!
        std::vector<KDiagEig> extra_k_eigs;
        Weight lift_weight = Weight::constant(mon.coeff);
        for (const auto& a : mon.atoms) {
          if (a.kind == Atom::Kind::Eig) {
            int8_t target_ax = op_axes[a.id];
            if (target_ax < 0) {
              extra_k_eigs.push_back(KDiagEig{static_cast<uint8_t>(-1 - target_ax), a.space});
            } else {
              lift_weight = lift_weight * Weight::eig(a.space, static_cast<uint32_t>(target_ax));
            }
          } else if (a.kind == Atom::Kind::E0) {
            lift_weight = lift_weight * Weight::e0();
          } else if (a.kind == Atom::Kind::ScalarRef) {
            lift_weight = lift_weight * Weight::scalar(a.id);
          }
        }
        // Only lift if lift_weight == 1 OR all direct consumers of uid are Sums (which can absorb lift_weight)
        bool all_sum_callers = true;
        for (uint32_t cid : st.distinct_consumers[uid]) {
          if (arena.node(cid).kind != ValueNode::Kind::Sum) { all_sum_callers = false; break; }
        }
        if (!lift_weight.is_one() && !all_sum_callers) return false;

        // Reorder op_axes from sn coords to sub.ref.node coords:
        // sn[j] reads target[sub.ref.perm[j]], so target_ax = sub.ref.perm[j] gets op_axes[j]!
        std::vector<int8_t> new_op_axes(op_axes.size(), 0);
        for (size_t j = 0; j < op_axes.size(); ++j) {
          new_op_axes[sub.ref.perm[j]] = op_axes[j];
        }
        op_node = sub.ref.node;
        op_axes = std::move(new_op_axes);
        for (auto ke : extra_k_eigs) vn.contract.k_eigs.push_back(ke);

        if (!lift_weight.is_one()) {
          for (uint32_t cid : st.distinct_consumers[uid]) {
            ValueNode& caller = arena.node(cid);
            for (auto& ct : caller.terms) {
              if (ct.ref.node == uid) {
                std::vector<int> old_to_caller(vn.spaces.size(), -1);
                for (size_t ci = 0; ci < ct.ref.perm.size(); ++ci) {
                  old_to_caller[ct.ref.perm[ci]] = static_cast<int>(ci);
                }
                ct.ref.weight = ct.ref.weight * lift_weight.remap_eig_axes(old_to_caller);
              }
            }
          }
        }
        return true;
      };

      if (try_inline_op(vn.contract.lhs_node, vn.contract.lhs_axes)) changed = true;
      if (try_inline_op(vn.contract.rhs_node, vn.contract.rhs_axes)) changed = true;
    }

    // 3. Expand Sum-in-Sum intermediates cleanly:
    // Inline sub_sum into parent_sum whenever sub_sum is NOT protected and NOT an opaque_input, AND:
    //   (a) distinct_consumers[sub_sum].size() == 1 (covers both 1-read AND I180-like mirror 2-read in ONE parent!), OR
    //   (b) sub_sum is a LinearComb of Inputs or contains <= 2 terms and all readers are Sums!
    st = compute_use_stats(arena);
    cur_reach.assign(st.reachable.begin(), st.reachable.end());
    for (uint32_t uid : cur_reach) {
      ValueNode& parent = arena.node(uid);
      if (parent.kind != ValueNode::Kind::Sum) continue;
      std::vector<Contribution> next_terms;
      bool p_changed = false;
      for (const auto& c : parent.terms) {
        const ValueNode& child = arena.node(c.ref.node);
        bool can_inline = (child.kind == ValueNode::Kind::Sum && !child.terms.empty() &&
                           child.id != parent.id &&
                           !st.protected_outputs.count(child.id) &&
                           !st.opaque_inputs.count(child.id));
        if (can_inline) {
          bool single_sum_consumer = (st.distinct_consumers[child.id].size() == 1);
          bool pure_lin_inputs = is_linear_comb_of_inputs(arena, child.id) && child.terms.size() <= 4;
          bool small_all_sum_consumer = (child.terms.size() <= 2) &&
              std::all_of(st.distinct_consumers[child.id].begin(), st.distinct_consumers[child.id].end(),
                          [&](uint32_t k) { return arena.node(k).kind == ValueNode::Kind::Sum; });
          // Guard against huge term explosion unless single consumer or pure linear
          if ((single_sum_consumer || pure_lin_inputs || small_all_sum_consumer) &&
              (parent.terms.size() + child.terms.size() <= 512)) {
            bool all_ok = true;
            std::vector<Contribution> expanded;
            for (const auto& sc : child.terms) {
              auto [ok, mg] = intersect_guard(c.guard, sc.guard);
              if (!ok) continue;
              expanded.push_back(Contribution{compose_ref(c.ref, sc.ref), mg});
            }
            if (all_ok) {
              next_terms.insert(next_terms.end(), expanded.begin(), expanded.end());
              p_changed = true;
              continue;
            }
          }
        }
        next_terms.push_back(c);
      }
      if (p_changed) {
        parent.terms = std::move(next_terms);
        simplify_sum(arena, parent.id);
        changed = true;
      }
    }

    if (!changed) break;
    canonicalize_and_cse(arena);
  }
}

// Compute space-volume estimate for deciding whether creating a new Sum intermediate is cheap vs LinearCombView.
inline size_t est_dim(Space s) {
  switch (s) {
    case Space::Closed: return 29;
    case Space::Active: return 10;
    case Space::Virt:   return 203;
  }
  return 10;
}

inline size_t est_elements(const std::vector<Space>& sp) {
  size_t e = 1;
  for (Space s : sp) e *= est_dim(s);
  return e;
}

// Bilinear Star Factoring inside a Sum node:
// Finds groups of >=2 non-Gamma6 Contract terms sharing identical (Guard, FixedNode, FixedAxesInSAndK, KSpaces, KEigs)
// and factors them into ONE Contract(FactoredSumNode, FixedNode) whenever profitable and memory-safe.
inline bool factor_sum_bilinear_once(Arena& arena, uint32_t sum_id) {
  if (arena.node(sum_id).kind != ValueNode::Kind::Sum || arena.node(sum_id).terms.size() < 2) return false;
  const std::vector<Space> sn_spaces = arena.node(sum_id).spaces;
  const std::string sn_name = arena.node(sum_id).name;
  const std::vector<Contribution> sn_terms = arena.node(sum_id).terms;
  const size_t R = sn_spaces.size();

  struct CandidateGroupKey {
    Guard guard;
    uint32_t fixed_node;
    std::vector<int8_t> fixed_axes;  // In S coords (>=0) and K coords (<0)
    std::vector<Space> k_spaces;
    std::vector<KDiagEig> k_eigs;
    bool fixed_was_lhs;
    size_t factored_rank;
    bool operator<(const CandidateGroupKey& o) const {
      return std::tie(guard, fixed_node, fixed_axes, k_spaces, k_eigs, fixed_was_lhs, factored_rank) <
             std::tie(o.guard, o.fixed_node, o.fixed_axes, o.k_spaces, o.k_eigs, o.fixed_was_lhs, o.factored_rank);
    }
  };

  struct TermSideInfo {
    size_t term_idx;
    uint32_t factored_node;
    std::vector<int8_t> factored_axes;  // In S coords (>=0) and normalized K coords (<0)
    Weight weight;                      // Term weight in S coords
  };

  std::map<CandidateGroupKey, std::vector<TermSideInfo>> groups;

  for (size_t ti = 0; ti < sn_terms.size(); ++ti) {
    const auto& c = sn_terms[ti];
    const ValueNode& cn = arena.node(c.ref.node);
    if (cn.kind != ValueNode::Kind::Contract || cn.contract.gamma6.is_gamma6) continue;
    if (cn.contract.rhs_node == UINT32_MAX) continue;

    // Map Contract output axes [0..cn_R-1] -> S output axes [0..R-1]:
    // Notice c.ref.perm[s_ax] = cn_ax, so inv_perm[cn_ax] = s_ax!
    std::vector<int> cn_to_s = invert_perm(c.ref.perm);

    for (bool fixed_is_lhs : {true, false}) {
      uint32_t f_node = fixed_is_lhs ? cn.contract.lhs_node : cn.contract.rhs_node;
      uint32_t v_node = fixed_is_lhs ? cn.contract.rhs_node : cn.contract.lhs_node;
      const auto& f_axes_raw = fixed_is_lhs ? cn.contract.lhs_axes : cn.contract.rhs_axes;
      const auto& v_axes_raw = fixed_is_lhs ? cn.contract.rhs_axes : cn.contract.lhs_axes;

      // Map axes to S coords (>=0) and renumber contracted axes K in order of appearance in fixed!
      std::vector<int> oldk_to_newk(cn.contract.k_spaces.size(), -1);
      int next_k = 0;
      std::vector<int8_t> f_axes(f_axes_raw.size());
      for (size_t i = 0; i < f_axes_raw.size(); ++i) {
        int8_t ax = f_axes_raw[i];
        if (ax >= 0) {
          f_axes[i] = static_cast<int8_t>(cn_to_s[ax]);
        } else {
          int ok = -1 - ax;
          if (oldk_to_newk[ok] < 0) oldk_to_newk[ok] = next_k++;
          f_axes[i] = static_cast<int8_t>(-1 - oldk_to_newk[ok]);
        }
      }
      // Assign any remaining K axes
      for (int8_t ax : v_axes_raw) {
        if (ax < 0) {
          int ok = -1 - ax;
          if (oldk_to_newk[ok] < 0) oldk_to_newk[ok] = next_k++;
        }
      }
      std::vector<int8_t> v_axes(v_axes_raw.size());
      std::vector<bool> v_has_s_axis(R, false);
      for (size_t i = 0; i < v_axes_raw.size(); ++i) {
        int8_t ax = v_axes_raw[i];
        if (ax >= 0) {
          int s_ax = cn_to_s[ax];
          v_axes[i] = static_cast<int8_t>(s_ax);
          v_has_s_axis[s_ax] = true;
        } else {
          v_axes[i] = static_cast<int8_t>(-1 - oldk_to_newk[-1 - ax]);
        }
      }
      // Weight must depend only on scalar atoms or Eig axes present on Factored operand `v`!
      if (!weight_fits_axes(c.ref.weight, v_has_s_axis)) continue;

      std::vector<Space> k_sp(cn.contract.k_spaces.size());
      for (size_t ok = 0; ok < cn.contract.k_spaces.size(); ++ok) {
        k_sp[oldk_to_newk[ok]] = cn.contract.k_spaces[ok];
      }
      std::vector<KDiagEig> k_eigs;
      for (const auto& ke : cn.contract.k_eigs) {
        k_eigs.push_back(KDiagEig{static_cast<uint8_t>(oldk_to_newk[ke.k_idx]), ke.space});
      }
      std::sort(k_eigs.begin(), k_eigs.end());

      CandidateGroupKey gk{c.guard, f_node, std::move(f_axes), std::move(k_sp),
                           std::move(k_eigs), fixed_is_lhs, v_axes.size()};
      groups[std::move(gk)].push_back(TermSideInfo{ti, v_node, std::move(v_axes), c.ref.weight});
    }
  }

  // Pick the highest-benefit valid group (most terms / highest contraction FLOPs saved!)
  const CandidateGroupKey* best_key = nullptr;
  const std::vector<TermSideInfo>* best_items = nullptr;
  double best_score = 0.0;

  for (const auto& [gk, items] : groups) {
    if (items.size() < 2) continue;
    // Disjoint term indices
    std::set<size_t> uniq_ti;
    for (const auto& it : items) uniq_ti.insert(it.term_idx);
    if (uniq_ti.size() != items.size()) continue;

    // Derive canonical factored spaces from items[0].factored_axes
    std::vector<Space> l_sp;
    l_sp.reserve(items[0].factored_axes.size());
    for (int8_t ax : items[0].factored_axes) {
      l_sp.push_back(ax >= 0 ? sn_spaces[ax] : gk.k_spaces[-1 - ax]);
    }
    bool all_inputs = true;
    for (const auto& it : items) {
      if (arena.node(it.factored_node).kind != ValueNode::Kind::Input) {
        all_inputs = false;
        break;
      }
    }
    size_t l_elems = est_elements(l_sp);
    // Allow if LinearCombView (zero extra RAM) OR small intermediate (e.g. <= 2M elements = 16 MB)
    if (!all_inputs && l_elems > 2000000ULL) continue;

    // Score: FLOPs of (items.size() - 1) eliminated contractions of size (S * K)
    size_t total_flops = est_elements(sn_spaces) * est_elements(gk.k_spaces);
    double score = static_cast<double>(items.size() - 1) * static_cast<double>(total_flops);
    if (all_inputs) score *= 2.0;  // LinearCombView fusion is extra valuable
    if (score > best_score) {
      best_score = score;
      best_key = &gk;
      best_items = &items;
    }
  }

  if (!best_key || !best_items) return false;

  // Construct FactoredSum node L in coordinate order of best_items->at(0).factored_axes!
  const auto& ref_axes = best_items->at(0).factored_axes;  // length V_rank, elements are S (>=0) or -1..-K
  size_t V_rank = ref_axes.size();
  std::vector<Contribution> l_terms;
  for (const auto& item : *best_items) {
    // We need L[j] (whose S/K axis is ref_axes[j]) to read item.factored_node[perm[j]]
    // where item.factored_axes[perm[j]] == ref_axes[j]!
    std::vector<uint8_t> perm(V_rank);
    std::vector<bool> used_src(V_rank, false);
    bool perm_ok = true;
    for (size_t j = 0; j < V_rank; ++j) {
      bool found = false;
      for (size_t s_pos = 0; s_pos < V_rank; ++s_pos) {
        if (!used_src[s_pos] && item.factored_axes[s_pos] == ref_axes[j]) {
          perm[j] = static_cast<uint8_t>(s_pos);
          used_src[s_pos] = true;
          found = true;
          break;
        }
      }
      if (!found) { perm_ok = false; break; }
    }
    if (!perm_ok) return false;

    // Remap Eig atoms in item.weight from S coords to L coords [0..V_rank-1]
    std::vector<int> s_to_l(R, -1);
    for (size_t j = 0; j < V_rank; ++j) {
      if (ref_axes[j] >= 0) s_to_l[ref_axes[j]] = static_cast<int>(j);
    }
    Weight w_in_l = item.weight.remap_eig_axes(s_to_l);
    l_terms.push_back(Contribution{Ref{item.factored_node, std::move(perm), std::move(w_in_l)}, Guard::Always});
  }

  std::vector<Space> l_spaces;
  l_spaces.reserve(V_rank);
  for (int8_t ax : ref_axes) {
    l_spaces.push_back(ax >= 0 ? sn_spaces[ax] : best_key->k_spaces[-1 - ax]);
  }
  std::string lname = sn_name + "_bfac";
  uint32_t l_id = arena.make_sum(lname, std::move(l_spaces), std::move(l_terms));
  simplify_sum(arena, l_id);

  // Build unified Contract(L_id, fixed_node) in canonical S coords
  ContractData ncd;
  ncd.out_spaces = sn_spaces;
  ncd.k_spaces = best_key->k_spaces;
  ncd.k_eigs = best_key->k_eigs;
  if (best_key->fixed_was_lhs) {
    ncd.lhs_node = best_key->fixed_node;
    ncd.lhs_axes = best_key->fixed_axes;
    ncd.rhs_node = l_id;
    ncd.rhs_axes = ref_axes;
  } else {
    ncd.lhs_node = l_id;
    ncd.lhs_axes = ref_axes;
    ncd.rhs_node = best_key->fixed_node;
    ncd.rhs_axes = best_key->fixed_axes;
  }
  auto [ccd, cperm] = canonicalize_contract_data(ncd);
  uint32_t cid = arena.make_contract(sn_name + "_bstar", std::move(ccd), /*is_ddot=*/R == 0);

  std::set<size_t> drop_set;
  for (const auto& it : *best_items) drop_set.insert(it.term_idx);
  std::vector<Contribution> next_terms;
  next_terms.reserve(sn_terms.size() - drop_set.size() + 1);
  for (size_t i = 0; i < sn_terms.size(); ++i) {
    if (!drop_set.count(i)) next_terms.push_back(sn_terms[i]);
  }
  next_terms.push_back(Contribution{Ref{cid, std::move(cperm), Weight::constant(Rational(1))}, best_key->guard});
  arena.node(sum_id).terms = std::move(next_terms);
  simplify_sum(arena, sum_id);
  return true;
}

inline void factor_all_sums_bilinear(Arena& arena) {
  for (int iter = 0; iter < 64; ++iter) {
    bool any = false;
    UseStats st = compute_use_stats(arena);
    // Factor output sums first, then reachable internal sums
    std::vector<uint32_t> order;
    for (const auto& ot : arena.outputs) {
      for (const auto& sec : ot.sectors) order.push_back(sec.root_sum);
    }
    for (uint32_t uid : st.reachable) {
      if (arena.node(uid).kind == ValueNode::Kind::Sum && !st.protected_outputs.count(uid)) {
        order.push_back(uid);
      }
    }
    for (uint32_t sid : order) {
      if (factor_sum_bilinear_once(arena, sid)) {
        any = true;
        break;  // Re-canonicalize cleanly so new FactoredSums can pair across rows/cols!
      }
    }
    if (!any) break;
    canonicalize_and_cse(arena);
  }
}

// Run the full rewrite pipeline and run exact pair-exchange proof on every OutputTarget.
inline void run_rewrites(Arena& arena) {
  canonicalize_and_cse(arena);
  eliminate_consumers(arena);
  factor_all_sums_bilinear(arena);
  eliminate_consumers(arena);
  canonicalize_and_cse(arena);

  for (auto& ot : arena.outputs) {
    for (auto& sec : ot.sectors) {
      const auto& terms = arena.node(sec.root_sum).terms;
      std::vector<Contribution> half_terms;
      std::vector<uint8_t> pi;
      sec.pair_exchange_proved = prove_sector_pair_exchange(sec.spaces, terms, half_terms, pi);
      if (sec.pair_exchange_proved) sec.pair_perm = std::move(pi);
    }
  }
}

}  // namespace smith_v2
