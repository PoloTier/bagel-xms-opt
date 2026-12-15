#pragma once
// Destination-independent canonical value numbering, weight/guard simplification,
// and exact algebraic pair-exchange symmetry proving.

#include "v2_ir.hpp"

#include <algorithm>
#include <map>
#include <numeric>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace smith_v2 {

// Construct a canonical ordering for a ContractData node (both Contract and ScalarDdot),
// returning {canonical_ContractData, caller_out_perm_from_canonical}.
// Note: caller_out_perm[orig_out_axis] = canon_out_axis, so applying
// perm = caller_out_perm recovers the caller's output axis ordering from canonical output.
inline std::pair<ContractData, std::vector<uint8_t>> canonicalize_contract_data(const ContractData& in) {
  ContractData cd = in;
  // Normalize unary diag trace as-is (only canon k indices)
  const bool unary = (cd.rhs_node == UINT32_MAX);
  const bool gamma6 = cd.gamma6.is_gamma6;

  auto build_for_order = [&](uint32_t a_node, std::vector<int8_t> a_axes,
                             uint32_t b_node, std::vector<int8_t> b_axes,
                             bool swapped) -> std::pair<ContractData, std::vector<uint8_t>> {
    const size_t R = in.out_spaces.size();
    // Canonical free axis order: free axes appearing in A left-to-right, then free axes in B
    std::vector<int> old_to_canon_out(R, -1);
    std::vector<uint8_t> caller_perm;  // canon[caller_perm[i]] == i? Wait: Ref.perm[i] = node_axis_at_caller_i!
    // Careful with Ref.perm convention:
    // out[i] reads canon[Ref.perm[i]]! So if orig_out[old] = canon[c], then Ref.perm[old] = c!
    int next_out = 0;
    for (int8_t ax : a_axes) {
      if (ax >= 0 && old_to_canon_out[ax] < 0) old_to_canon_out[ax] = next_out++;
    }
    for (int8_t ax : b_axes) {
      if (ax >= 0 && old_to_canon_out[ax] < 0) old_to_canon_out[ax] = next_out++;
    }
    for (size_t i = 0; i < R; ++i) {
      if (old_to_canon_out[i] < 0) old_to_canon_out[i] = next_out++;
    }

    // Canonical contracted axis order: -1, -2, ... in order of first appearance in A then B
    const size_t K = in.k_spaces.size();
    std::vector<int> oldk_to_newk(K, -1);
    int next_k = 0;
    for (int8_t ax : a_axes) {
      if (ax < 0) {
        int ok = -1 - ax;
        if (oldk_to_newk[ok] < 0) oldk_to_newk[ok] = next_k++;
      }
    }
    for (int8_t ax : b_axes) {
      if (ax < 0) {
        int ok = -1 - ax;
        if (oldk_to_newk[ok] < 0) oldk_to_newk[ok] = next_k++;
      }
    }

    ContractData res;
    res.lhs_node = a_node;
    res.rhs_node = b_node;
    res.out_spaces.resize(R);
    caller_perm.resize(R);
    for (size_t old_o = 0; old_o < R; ++old_o) {
      int co = old_to_canon_out[old_o];
      res.out_spaces[co] = in.out_spaces[old_o];
      caller_perm[old_o] = static_cast<uint8_t>(co);
    }
    res.k_spaces.resize(K);
    for (size_t ok = 0; ok < K; ++ok) {
      res.k_spaces[oldk_to_newk[ok]] = in.k_spaces[ok];
    }
    res.lhs_axes.reserve(a_axes.size());
    for (int8_t ax : a_axes) {
      if (ax >= 0) res.lhs_axes.push_back(static_cast<int8_t>(old_to_canon_out[ax]));
      else res.lhs_axes.push_back(static_cast<int8_t>(-1 - oldk_to_newk[-1 - ax]));
    }
    res.rhs_axes.reserve(b_axes.size());
    for (int8_t ax : b_axes) {
      if (ax >= 0) res.rhs_axes.push_back(static_cast<int8_t>(old_to_canon_out[ax]));
      else res.rhs_axes.push_back(static_cast<int8_t>(-1 - oldk_to_newk[-1 - ax]));
    }
    for (const auto& ke : in.k_eigs) {
      res.k_eigs.push_back(KDiagEig{static_cast<uint8_t>(oldk_to_newk[ke.k_idx]), ke.space});
    }
    std::sort(res.k_eigs.begin(), res.k_eigs.end());
    res.gamma6 = in.gamma6;
    if (swapped && res.gamma6.is_gamma6) res.gamma6.gamma_is_lhs = !res.gamma6.gamma_is_lhs;
    return {res, caller_perm};
  };

  // For Gamma6, keep Gamma on lhs so Gamma6 cache orientation stays canonical.
  if (unary) {
    return build_for_order(cd.lhs_node, cd.lhs_axes, cd.rhs_node, cd.rhs_axes, false);
  }
  if (gamma6) {
    if (!cd.gamma6.gamma_is_lhs) {
      return build_for_order(cd.rhs_node, cd.rhs_axes, cd.lhs_node, cd.lhs_axes, true);
    }
    return build_for_order(cd.lhs_node, cd.lhs_axes, cd.rhs_node, cd.rhs_axes, false);
  }

  auto opt1 = build_for_order(cd.lhs_node, cd.lhs_axes, cd.rhs_node, cd.rhs_axes, false);
  auto opt2 = build_for_order(cd.rhs_node, cd.rhs_axes, cd.lhs_node, cd.lhs_axes, true);
  auto key_of = [](const ContractData& x) {
    return std::make_tuple(x.lhs_node, x.rhs_node, x.lhs_axes, x.rhs_axes, x.k_eigs);
  };
  if (key_of(opt2.first) < key_of(opt1.first)) return opt2;
  return opt1;
}

// Transform Ref when composed with an outer Ref: out[i] = weight_outer * old_ref[perm_outer[i]]
// Wait: old_ref reads target_node via old_perm: old_ref[j] = old_weight(j) * target_node[old_perm[j]].
// Therefore new_ref[i] = weight_outer(i) * old_weight(perm_outer[i]) * target_node[old_perm[perm_outer[i]]].
inline Ref compose_ref(const Ref& outer, const Ref& inner) {
  std::vector<uint8_t> new_perm = compose_perm(outer.perm, inner.perm);
  // Remap inner weight's Eig axes: inner axis `a` lands at outer position `i` iff outer.perm[i] == a
  std::vector<int> inner_to_outer(outer.perm.size(), -1);
  for (size_t i = 0; i < outer.perm.size(); ++i) {
    inner_to_outer[outer.perm[i]] = static_cast<int>(i);
  }
  Weight remapped_inner = inner.weight.remap_eig_axes(inner_to_outer);
  return Ref{inner.node, std::move(new_perm), outer.weight * remapped_inner};
}

// Simplify a Sum node's contributions locally:
// 1. Inline single-term aliases pointing to single-term Sum / Input aliases ONLY if guard matches
// 2. Merge identical (guard, node, perm) contributions by adding exact rational weights
// 3. Drop zero weights
inline void simplify_sum(Arena& arena, uint32_t sum_id) {
  ValueNode& sn = arena.node(sum_id);
  if (sn.kind != ValueNode::Kind::Sum) return;

  // Flatten trivial 1-term Sum aliases (preserving non-trivial multi-term Sums for rewrite pass)
  bool changed = true;
  while (changed) {
    changed = false;
    std::vector<Contribution> next;
    for (const auto& c : sn.terms) {
      if (c.ref.weight.is_zero()) continue;
      const ValueNode& target = arena.node(c.ref.node);
      if (target.kind == ValueNode::Kind::Sum && target.terms.size() == 1 &&
          target.id != sum_id) {
        const auto& sub = target.terms[0];
        auto [ok, merged_g] = intersect_guard(c.guard, sub.guard);
        if (ok) {
          next.push_back(Contribution{compose_ref(c.ref, sub.ref), merged_g});
          changed = true;
          continue;
        }
      }
      next.push_back(c);
    }
    sn.terms = std::move(next);
  }

  // Combine identical (guard, node, perm)
  using Key = std::tuple<Guard, uint32_t, std::vector<uint8_t>>;
  std::map<Key, Weight> accum;
  for (const auto& c : sn.terms) {
    if (c.ref.weight.is_zero()) continue;
    Key k{c.guard, c.ref.node, c.ref.perm};
    auto it = accum.find(k);
    if (it == accum.end()) accum.emplace(std::move(k), c.ref.weight);
    else it->second = it->second + c.ref.weight;
  }

  sn.terms.clear();
  for (auto& [k, w] : accum) {
    if (w.is_zero()) continue;
    sn.terms.push_back(Contribution{Ref{std::get<1>(k), std::get<2>(k), std::move(w)}, std::get<0>(k)});
  }
}

// Bottom-up destination-independent value numbering (global CSE across all Contract / ScalarDdot / Sum nodes).
inline void canonicalize_and_cse(Arena& arena) {
  // Repeat until convergence so upstream canonicalization unlocks downstream CSE
  for (int round = 0; round < 6; ++round) {
    bool any_merged = false;

    for (size_t id = 0; id < arena.nodes.size(); ++id) {
      if (arena.nodes[id].kind == ValueNode::Kind::Sum) simplify_sum(arena, static_cast<uint32_t>(id));
    }

    // Key for Contract / ScalarDdot (excluding Gamma6 boundary nodes with distinct Gamma6 tensors/params
    // unless identical Gamma6 node)
    using CKey = std::tuple<bool, uint32_t, uint32_t, std::vector<int8_t>, std::vector<int8_t>,
                            std::vector<KDiagEig>, bool>;
    std::map<CKey, uint32_t> c_table;
    // Remap table: old_id -> {new_id, caller_perm}
    struct Remap { uint32_t node; std::vector<uint8_t> perm; };
    std::unordered_map<uint32_t, Remap> remaps;

    for (size_t id = 0; id < arena.nodes.size(); ++id) {
      ValueNode& vn = arena.nodes[id];
      if (vn.kind != ValueNode::Kind::Contract && vn.kind != ValueNode::Kind::ScalarDdot) continue;
      auto [ccd, perm] = canonicalize_contract_data(vn.contract);
      CKey key{vn.kind == ValueNode::Kind::ScalarDdot, ccd.lhs_node, ccd.rhs_node,
               ccd.lhs_axes, ccd.rhs_axes, ccd.k_eigs, ccd.gamma6.is_gamma6};
      if (ccd.gamma6.is_gamma6) {
        // Gamma6 keeps original instance distinct if different gamma tensor
        // (Actually different gamma tensor has different lhs_node!)
      }
      auto it = c_table.find(key);
      if (it == c_table.end()) {
        vn.contract = std::move(ccd);
        vn.spaces = vn.contract.out_spaces;
        c_table[key] = vn.id;
        if (perm != identity_perm(perm.size())) {
          remaps[vn.id] = Remap{vn.id, perm};
        }
      } else {
        remaps[vn.id] = Remap{it->second, perm};
        any_merged = true;
      }
    }

    // Apply remaps across all Refs in Sums & OpaqueBoundary inputs (careful: ContractData lhs/rhs have no perm)
    // Wait: if a Sum reads a remapped Contract, we update its Ref! If a Contract directly reads a remapped
    // Contract, perm adapts lhs_axes / rhs_axes!
    auto apply_remaps = [&]() {
      for (auto& vn : arena.nodes) {
        if (vn.kind == ValueNode::Kind::Sum) {
          for (auto& c : vn.terms) {
            auto it = remaps.find(c.ref.node);
            if (it != remaps.end()) {
              Ref outer = c.ref;
              Ref inner{it->second.node, it->second.perm, Weight::constant(Rational(1))};
              c.ref = compose_ref(outer, inner);
            }
          }
        } else if (vn.kind == ValueNode::Kind::Contract || vn.kind == ValueNode::Kind::ScalarDdot) {
          auto update_op = [&](uint32_t& op_node, std::vector<int8_t>& op_axes) {
            auto it = remaps.find(op_node);
            if (it != remaps.end()) {
              std::vector<int8_t> new_axes(op_axes.size());
              // Old node[p] was canon[perm[p]]. So canon axis k gets old positions mapped!
              // Careful: new_op_axes[canon_k] = old_op_axes[old_p] where perm[old_p] == canon_k.
              new_axes.assign(op_axes.size(), 0);
              for (size_t old_p = 0; old_p < op_axes.size(); ++old_p) {
                new_axes[it->second.perm[old_p]] = op_axes[old_p];
              }
              op_node = it->second.node;
              op_axes = std::move(new_axes);
            }
          };
          update_op(vn.contract.lhs_node, vn.contract.lhs_axes);
          if (vn.contract.rhs_node != UINT32_MAX) {
            update_op(vn.contract.rhs_node, vn.contract.rhs_axes);
          }
        }
      }
    };
    if (!remaps.empty()) apply_remaps();

    for (size_t id = 0; id < arena.nodes.size(); ++id) {
      if (arena.nodes[id].kind == ValueNode::Kind::Sum) simplify_sum(arena, static_cast<uint32_t>(id));
    }

    // CSE multi-term non-output Sum nodes up to canonical GCD scalar factor & axis permutation
    std::unordered_set<uint32_t> protected_sums;
    for (const auto& ot : arena.outputs) {
      for (const auto& sec : ot.sectors) protected_sums.insert(sec.root_sum);
    }

    // Permutation- and GCD-invariant CSE across non-protected Sum nodes (R <= 4)
    using SKey = std::vector<Contribution>;
    struct SumCanonEntry {
      uint32_t node_id;
      Rational g0;
      std::vector<uint8_t> p_canon;  // canon[k] = node[p_canon[k]]
    };
    std::map<SKey, SumCanonEntry> sum_table;
    struct SumRemap {
      uint32_t target_id;
      Rational ratio;
      std::vector<uint8_t> perm;     // old[i] = ratio * target[perm[i]]
    };
    std::unordered_map<uint32_t, SumRemap> sum_remaps;

    for (size_t id = 0; id < arena.nodes.size(); ++id) {
      const ValueNode& vn = arena.nodes[id];
      if (vn.kind != ValueNode::Kind::Sum || vn.terms.empty()) continue;
      if (protected_sums.count(vn.id)) continue;
      const size_t R = vn.spaces.size();

      auto canonical_for_perm = [&](const std::vector<uint8_t>& p) -> std::pair<SKey, Rational> {
        std::vector<int> inv_p = invert_perm(p);
        std::vector<Contribution> st;
        st.reserve(vn.terms.size());
        for (const auto& c : vn.terms) {
          Ref nr{c.ref.node, compose_perm(p, c.ref.perm), c.ref.weight.remap_eig_axes(inv_p)};
          st.push_back(Contribution{std::move(nr), c.guard});
        }
        std::sort(st.begin(), st.end());
        auto [g0, _] = st[0].ref.weight.extract_rational_gcd();
        if (!g0.is_zero()) {
          Rational inv = Rational(1) / g0;
          for (auto& t : st) t.ref.weight = t.ref.weight.scaled(inv);
        }
        return {std::move(st), g0};
      };

      std::vector<uint8_t> best_p = identity_perm(R);
      auto [best_terms, best_g0] = canonical_for_perm(best_p);
      if (best_g0.is_zero()) continue;

      if (R >= 2 && R <= 4) {
        std::vector<uint8_t> p = identity_perm(R);
        do {
          auto [cand_terms, cand_g0] = canonical_for_perm(p);
          if (!cand_g0.is_zero() && cand_terms < best_terms) {
            best_terms = std::move(cand_terms);
            best_g0 = cand_g0;
            best_p = p;
          }
        } while (std::next_permutation(p.begin(), p.end()));
      }

      auto it = sum_table.find(best_terms);
      if (it == sum_table.end()) {
        sum_table[best_terms] = SumCanonEntry{vn.id, best_g0, best_p};
      } else if (it->second.node_id != vn.id) {
        // old(i) = ratio * target(perm[i]) where perm = compose_perm(inv_best_p, it->second.p_canon)
        std::vector<int> inv_i = invert_perm(best_p);
        std::vector<uint8_t> inv_u8(R);
        for (size_t i = 0; i < R; ++i) inv_u8[i] = static_cast<uint8_t>(inv_i[i]);
        std::vector<uint8_t> p_old_to_target = compose_perm(inv_u8, it->second.p_canon);
        sum_remaps[vn.id] = SumRemap{it->second.node_id, best_g0 / it->second.g0, std::move(p_old_to_target)};
        any_merged = true;
      }
    }
    if (!sum_remaps.empty()) {
      for (auto& vn : arena.nodes) {
        if (vn.kind == ValueNode::Kind::Sum) {
          for (auto& c : vn.terms) {
            auto it = sum_remaps.find(c.ref.node);
            if (it != sum_remaps.end()) {
              Ref inner{it->second.target_id, it->second.perm, Weight::constant(it->second.ratio)};
              c.ref = compose_ref(c.ref, inner);
            }
          }
        } else if (vn.kind == ValueNode::Kind::OpaqueBoundary) {
          for (auto& inp : vn.opaque.input_nodes) {
            auto it = sum_remaps.find(inp);
            if (it != sum_remaps.end() && it->second.ratio.is_one() &&
                it->second.perm == identity_perm(it->second.perm.size())) {
              inp = it->second.target_id;
            }
          }
        } else if (vn.kind == ValueNode::Kind::Contract || vn.kind == ValueNode::Kind::ScalarDdot) {
          // Track which Contract/ScalarDdot nodes have only Sum callers so we can pull
          // non-unit SumRemap scalar factors out of operands into caller Sum weights.
          auto has_only_sum_callers = [&](uint32_t cid) -> bool {
            for (const auto& ot : arena.outputs) {
              for (const auto& sec : ot.sectors) {
                if (sec.root_sum == cid) return false;
              }
            }
            auto weight_uses = [&](const Weight& w) {
              for (const auto& m : w.terms) {
                for (const auto& a : m.atoms) {
                  if (a.kind == Atom::Kind::ScalarRef && a.id == cid) return true;
                }
              }
              return false;
            };
            for (const auto& other : arena.nodes) {
              if (other.kind == ValueNode::Kind::Contract || other.kind == ValueNode::Kind::ScalarDdot) {
                if (other.contract.lhs_node == cid || other.contract.rhs_node == cid) return false;
              } else if (other.kind == ValueNode::Kind::OpaqueBoundary) {
                for (uint32_t inp : other.opaque.input_nodes) {
                  if (inp == cid) return false;
                }
              } else if (other.kind == ValueNode::Kind::Sum) {
                for (const auto& c : other.terms) {
                  if (weight_uses(c.ref.weight)) return false;
                }
              }
            }
            return true;
          };

          const bool can_scale = has_only_sum_callers(vn.id);
          Rational ratio_prod(1);
          auto update_sum_op = [&](uint32_t& op_node, std::vector<int8_t>& op_axes) {
            auto it = sum_remaps.find(op_node);
            if (it != sum_remaps.end() && (it->second.ratio.is_one() || can_scale)) {
              // old_node[old_p] = ratio * target[perm[old_p]], so new_axes[perm[old_p]] = old_axes[old_p]
              std::vector<int8_t> new_axes(op_axes.size(), 0);
              for (size_t old_p = 0; old_p < op_axes.size(); ++old_p) {
                new_axes[it->second.perm[old_p]] = op_axes[old_p];
              }
              op_node = it->second.target_id;
              op_axes = std::move(new_axes);
              ratio_prod = ratio_prod * it->second.ratio;
              any_merged = true;
            }
          };
          update_sum_op(vn.contract.lhs_node, vn.contract.lhs_axes);
          if (vn.contract.rhs_node != UINT32_MAX) {
            update_sum_op(vn.contract.rhs_node, vn.contract.rhs_axes);
          }
          if (!ratio_prod.is_one()) {
            const Weight w_scale = Weight::constant(ratio_prod);
            for (auto& s_node : arena.nodes) {
              if (s_node.kind != ValueNode::Kind::Sum) continue;
              for (auto& c : s_node.terms) {
                if (c.ref.node == vn.id) {
                  c.ref.weight = c.ref.weight * w_scale;
                }
              }
            }
          }
        }
      }
    }

    if (!any_merged) break;
  }
}

// Compute pair-exchanged contribution: given c(p) reading p[0..3], form c'(p) = c(pi(p))
// where pi = {2, 3, 0, 1}. Note: c'(p) reads old c at pi(p), so new_ref = compose(pi_ref, old_ref).
inline Contribution apply_perm_to_contribution(const Contribution& c,
                                               const std::vector<uint8_t>& pi) {
  Ref pi_outer{c.ref.node, pi, Weight::constant(Rational(1))};
  return Contribution{compose_ref(pi_outer, c.ref), c.guard};
}

// Proves whether a rank-4 Sum node is 100% symmetric under pair-exchange pi = {2, 3, 0, 1},
// partitioning ALL its terms cleanly into disjoint mirror pairs {h, apply_perm(h, pi)}.
// Returns true and outputs `half_terms` iff exact bijection succeeds on 100% of terms!
inline bool prove_sector_pair_exchange(const std::vector<Space>& sector_spaces,
                                       const std::vector<Contribution>& terms,
                                       std::vector<Contribution>& out_half_terms,
                                       std::vector<uint8_t>& out_pi) {
  if (sector_spaces.size() != 4 || terms.size() < 2) return false;
  if (sector_spaces[0] != sector_spaces[2] || sector_spaces[1] != sector_spaces[3]) return false;

  const std::vector<uint8_t> pi = {2, 3, 0, 1};

  // Canonicalize each contribution sorted vector so exact structural equality holds.
  std::vector<Contribution> sorted = terms;
  std::sort(sorted.begin(), sorted.end());

  std::vector<bool> used(sorted.size(), false);
  std::vector<Contribution> half;
  for (size_t i = 0; i < sorted.size(); ++i) {
    if (used[i]) continue;
    Contribution mirrored = apply_perm_to_contribution(sorted[i], pi);
    if (mirrored == sorted[i]) {
      // Strictly self-symmetric term without distinct partner -> reject disjoint partition
      return false;
    }
    bool found = false;
    for (size_t j = i + 1; j < sorted.size(); ++j) {
      if (!used[j] && sorted[j] == mirrored) {
        used[i] = true;
        used[j] = true;
        half.push_back(sorted[i]);
        found = true;
        break;
      }
    }
    if (!found) return false;
  }

  out_half_terms = std::move(half);
  out_pi = pi;
  return !out_half_terms.empty();
}

}  // namespace smith_v2
