#ifndef SMITH_OPT_FUSED_DAG_PASSES_HPP
#define SMITH_OPT_FUSED_DAG_PASSES_HPP

#include "roofline_cost_model.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <queue>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace smith_opt {

struct TensorRef {
  std::string name;
  std::vector<std::string> indices;
  double scale = 1.0;
  bool use_e0 = false;
};

struct OperandTerm {
  std::string tensor;
  std::vector<std::string> indices;
  double scale = 1.0;
  int e0_power = 0;
  std::string eig_idx; // empty unless DiagFock-weighted on this index (must belong to indices)
};

struct OperandExpr {
  std::vector<std::string> out_indices;
  std::vector<OperandTerm> terms;
};

struct DAGNode {
  int tid = -1;
  std::string out_tensor;
  std::vector<std::string> out_indices;
  std::vector<std::string> in_tensors;
  std::vector<TensorRef> inputs;
  bool has_dgemm = false;
  bool has_e0 = false;
  bool is_scalar_out = false;
  bool diagonal_only = false;
  bool direct4_pinned = false;
  bool is_linear_comb = false;   // Pure AXPY/sort linear combination of 1 base tensor
  bool is_diag_fock = false;     // Collapsible diagonal closed/virt Fock scaling
  bool is_packed_gamma6 = false; // 6-index 3-RDM active contraction (PackedResidualGamma)
  std::string gamma6_plan;
  bool can_lower = false;
  double measured_10it_s = 0.0;  // Optional empirical calibration from QUEUE_PROFILE
  std::vector<int> deps;

  // Lossless symbolic semantics lifted from SMITH3 task bodies
  std::vector<OperandTerm> linear_terms;
  bool has_contraction = false;
  OperandExpr c_a;
  OperandExpr c_b;
  double c_scale = 1.0;
  int c_e0_power = 0;
};

struct LoweredOp {
  int op_id = 0;
  int origin_tid = -1;
  bool is_contraction = false;
  bool diagonal_only = false;
  std::string out_tensor;
  std::vector<std::string> out_indices;
  OperandExpr lin;
  OperandExpr a_expr;
  OperandExpr b_expr;
  double scale = 1.0;
  int e0_power = 0;
  double est_ms = 0.0;
};

struct AutoFusedKernel {
  int kernel_id = 0;
  std::string class_name;
  std::string out_tensor;
  std::vector<std::string> out_indices;
  std::vector<std::string> out_spaces;
  std::vector<LoweredOp> ops;
  std::vector<int> replaced_tids;
  std::vector<std::string> eliminated_intermediates;
  std::vector<std::string> input_tensors;
  bool uses_e0 = false;
  bool uses_eig_c = false;
  bool uses_eig_a = false;
  bool uses_diagonal_flag = false;
  double cost_before_ms = 0.0;
  double cost_after_ms = 0.0;
};

struct LinearCombDecision {
  int producer_tid = -1;
  std::string intermediate_tensor;
  std::string base_tensor;
  double inter_bytes = 0.0;
  std::vector<int> consumer_tids;
  double cost_materialized_ms = 0.0;
  double cost_inlined_ms = 0.0;
  bool inline_as_view = false;
};

struct CoalesceDecision {
  int tid = -1;
  std::string out_tensor;
  std::string gamma_tensor;
  char external_space = 'a';
  size_t n_tiles = 1;
  double gamma_bytes = 0.0;
  double cost_tiled_ms = 0.0;
  double cost_coalesced_ms = 0.0;
  bool coalesce_free_index = false;
};

struct SectorGroupDecision {
  std::string sector_key; // e.g. "r:c,a,c,a" or "I253:a,x,x,a"
  std::string target_tensor;
  std::vector<std::string> target_spaces;
  std::vector<int> member_tids;
  std::vector<std::string> eliminated_intermediates;
  double eliminated_bytes = 0.0;
  double cost_before_ms = 0.0;
  double cost_after_ms = 0.0;
  bool fuse_sector = false;
  std::string access_mode = "DIRECT_LOCAL_PTR"; // Zero-copy single-rank lowering
};

struct CompilerReport {
  std::vector<LinearCombDecision> lcv_decisions;
  std::vector<CoalesceDecision> coalesce_decisions;
  std::vector<SectorGroupDecision> sector_decisions;
  std::vector<AutoFusedKernel> lowered_kernels;
  std::vector<int> surviving_tids;
  std::vector<std::string> eliminated_tensors;
  std::map<std::string, double> cse_scale_map;
  int n_diag_fock_collapsed = 0;
  int n_cse_eliminated = 0;
  int n_perm_inlined = 0;
  double total_raw_ms = 0.0;
  double total_opt_ms = 0.0;
  double total_eliminated_mb = 0.0;
};

namespace detail {

inline std::vector<std::string> spaces_of(const std::vector<std::string>& idxs) {
  std::vector<std::string> sp;
  sp.reserve(idxs.size());
  for (const auto& ix : idxs) sp.push_back(ix.empty() ? "?" : std::string(1, ix[0]));
  return sp;
}

inline std::string canonical_space_key(const std::string& tname, const std::vector<std::string>& idxs) {
  std::string s = tname + ":";
  for (size_t i = 0; i < idxs.size(); ++i) {
    if (i) s += ",";
    s += idxs[i].empty() ? "?" : std::string(1, idxs[i][0]);
  }
  return s;
}

inline void remap_term_indices(OperandTerm& t, const std::map<std::string, std::string>& m) {
  for (auto& ix : t.indices) {
    auto it = m.find(ix);
    if (it != m.end()) ix = it->second;
  }
  if (!t.eig_idx.empty()) {
    auto it = m.find(t.eig_idx);
    if (it != m.end()) t.eig_idx = it->second;
  }
}

inline void remap_expr_indices(OperandExpr& e, const std::map<std::string, std::string>& m) {
  for (auto& ix : e.out_indices) {
    auto it = m.find(ix);
    if (it != m.end()) ix = it->second;
  }
  for (auto& t : e.terms) remap_term_indices(t, m);
}

inline std::vector<OperandTerm> substitute_expr(
    const OperandExpr& prod,
    const std::vector<std::string>& formal_out,
    const OperandTerm& call_term) {
  std::map<std::string, std::string> rmap;
  for (size_t k = 0; k < formal_out.size() && k < call_term.indices.size(); ++k) {
    rmap[formal_out[k]] = call_term.indices[k];
  }
  std::vector<OperandTerm> out;
  out.reserve(prod.terms.size());
  for (auto t : prod.terms) {
    remap_term_indices(t, rmap);
    t.scale *= call_term.scale;
    t.e0_power += call_term.e0_power;
    if (!call_term.eig_idx.empty()) {
      if (!t.eig_idx.empty()) {
        // Cannot attach two distinct diag-fock weights onto a single OperandTerm
        return {};
      }
      t.eig_idx = call_term.eig_idx;
    }
    out.push_back(std::move(t));
  }
  return out;
}

inline void collect_all_indices(const LoweredOp& op, std::set<std::string>& out) {
  for (const auto& ix : op.out_indices) out.insert(ix);
  auto add_expr = [&](const OperandExpr& e) {
    for (const auto& ix : e.out_indices) out.insert(ix);
    for (const auto& t : e.terms) {
      for (const auto& ix : t.indices) out.insert(ix);
      if (!t.eig_idx.empty()) out.insert(t.eig_idx);
    }
  };
  if (op.is_contraction) {
    add_expr(op.a_expr);
    add_expr(op.b_expr);
  } else {
    add_expr(op.lin);
  }
}

// Safely rename op's output indices to `target_out` without colliding with any contracted dummy indices.
inline void canonicalize_op_out_indices(LoweredOp& op, const std::vector<std::string>& target_out, int unique_salt) {
  if (op.out_indices == target_out) return;
  if (op.out_indices.size() != target_out.size()) return;

  std::set<std::string> forbidden(target_out.begin(), target_out.end());
  std::set<std::string> old_out_set(op.out_indices.begin(), op.out_indices.end());
  std::set<std::string> all_used;
  collect_all_indices(op, all_used);

  // Step 1: alpha-rename any internal/dummy index that collides with target_out
  std::map<std::string, std::string> dummy_map;
  int d_cnt = 0;
  for (const auto& ix : all_used) {
    if (!old_out_set.count(ix) && forbidden.count(ix)) {
      const char sp = ix.empty() ? 'x' : ix[0];
      std::string fresh;
      do {
        fresh = std::string(1, sp) + "_d" + std::to_string(unique_salt) + "_" + std::to_string(d_cnt++);
      } while (forbidden.count(fresh) || all_used.count(fresh));
      dummy_map[ix] = fresh;
      all_used.insert(fresh);
    }
  }
  if (!dummy_map.empty()) {
    if (op.is_contraction) {
      remap_expr_indices(op.a_expr, dummy_map);
      remap_expr_indices(op.b_expr, dummy_map);
    } else {
      remap_expr_indices(op.lin, dummy_map);
    }
  }

  // Step 2: rename old out_indices -> target_out
  std::map<std::string, std::string> out_map;
  for (size_t k = 0; k < op.out_indices.size(); ++k) {
    out_map[op.out_indices[k]] = target_out[k];
  }
  op.out_indices = target_out;
  if (op.is_contraction) {
    remap_expr_indices(op.a_expr, out_map);
    remap_expr_indices(op.b_expr, out_map);
  } else {
    remap_expr_indices(op.lin, out_map);
  }
}

inline std::set<std::string> op_read_tensors(const LoweredOp& op) {
  std::set<std::string> s;
  auto add = [&](const OperandExpr& e) {
    for (const auto& t : e.terms) s.insert(t.tensor);
  };
  if (op.is_contraction) {
    add(op.a_expr);
    add(op.b_expr);
  } else {
    add(op.lin);
  }
  return s;
}

inline bool expr_reads_tensor(const OperandExpr& e, const std::string& tname) {
  for (const auto& t : e.terms) {
    if (t.tensor == tname) return true;
  }
  return false;
}

inline void collect_free_contracted(
    const LoweredOp& op,
    std::vector<std::string>& k_idx,
    std::vector<std::string>& m_idx,
    std::vector<std::string>& n_idx) {
  k_idx.clear();
  m_idx.clear();
  n_idx.clear();
  std::set<std::string> out_set(op.out_indices.begin(), op.out_indices.end());
  std::set<std::string> a_set(op.a_expr.out_indices.begin(), op.a_expr.out_indices.end());
  std::set<std::string> b_set(op.b_expr.out_indices.begin(), op.b_expr.out_indices.end());
  for (const auto& ix : op.a_expr.out_indices) {
    if (out_set.count(ix)) m_idx.push_back(ix);
    else if (b_set.count(ix)) k_idx.push_back(ix);
  }
  for (const auto& ix : op.b_expr.out_indices) {
    if (out_set.count(ix) && !a_set.count(ix)) n_idx.push_back(ix);
  }
}

inline size_t expr_max_rank(const OperandExpr& e) {
  size_t r = e.out_indices.size();
  for (const auto& t : e.terms) r = std::max(r, t.indices.size());
  return r;
}

inline size_t op_max_rank(const LoweredOp& op) {
  size_t r = op.out_indices.size();
  if (op.is_contraction) {
    r = std::max(r, expr_max_rank(op.a_expr));
    r = std::max(r, expr_max_rank(op.b_expr));
  } else {
    r = std::max(r, expr_max_rank(op.lin));
  }
  return r;
}

inline size_t node_max_rank(const DAGNode& n) {
  size_t r = n.out_indices.size();
  for (const auto& inp : n.inputs) r = std::max(r, inp.indices.size());
  for (const auto& lt : n.linear_terms) r = std::max(r, lt.indices.size());
  if (n.has_contraction) {
    r = std::max(r, expr_max_rank(n.c_a));
    r = std::max(r, expr_max_rank(n.c_b));
  }
  return r;
}

}  // namespace detail

class FusedDAGCompiler {
 public:
  static constexpr size_t max_supported_rank = 6;
  RooflineWorkingSetModel model;
  bool enable_diag_fock_collapse = true;
  bool keep_external_gamma6_tasks = true; // CASPT2_residualq uses ResidualGammaCache when gamma6_plan != ""

  explicit FusedDAGCompiler(RooflineWorkingSetModel m = {}) : model(std::move(m)) {}

  double node_flops(const DAGNode& n) const {
    std::set<std::string> idx_set(n.out_indices.begin(), n.out_indices.end());
    for (const auto& inp : n.inputs) {
      idx_set.insert(inp.indices.begin(), inp.indices.end());
    }
    double f = n.has_dgemm ? 2.0 : 1.0;
    for (const auto& ix : idx_set) {
      if (!ix.empty()) f *= static_cast<double>(model.orb.extent(ix[0]));
    }
    return f;
  }

  double op_flops(const LoweredOp& op) const {
    std::set<std::string> idx_set(op.out_indices.begin(), op.out_indices.end());
    auto add_expr = [&](const OperandExpr& e) {
      for (const auto& ix : e.out_indices) idx_set.insert(ix);
      for (const auto& t : e.terms) {
        for (const auto& ix : t.indices) idx_set.insert(ix);
      }
    };
    if (op.is_contraction) {
      add_expr(op.a_expr);
      add_expr(op.b_expr);
    } else {
      add_expr(op.lin);
    }
    double f = op.is_contraction ? 2.0 : 1.0;
    for (const auto& ix : idx_set) {
      if (!ix.empty()) f *= static_cast<double>(model.orb.extent(ix[0]));
    }
    if (!op.is_contraction && op.lin.terms.size() > 1) {
      f *= static_cast<double>(op.lin.terms.size());
    }
    return f;
  }

  OpCostBreakdown estimate_node_raw(const DAGNode& n) const {
    const double out_b = model.orb.tensor_bytes(n.out_indices);
    const double in_a = n.inputs.size() >= 1 ? model.orb.tensor_bytes(n.inputs[0].indices) : 0.0;
    const double in_b = n.inputs.size() >= 2 ? model.orb.tensor_bytes(n.inputs[1].indices) : 0.0;
    const bool is_inter = (!n.out_tensor.empty() && n.out_tensor[0] == 'I');
    size_t rep_tiles = 1;
    double rep_bytes = 0.0;
    if (n.is_packed_gamma6) {
      for (const auto& ix : n.out_indices) {
        if (!ix.empty() && (ix[0] == 'a' || ix[0] == 'c')) {
          rep_tiles = model.orb.tiles_for(ix[0], model.hw.tile_size);
          rep_bytes = std::max(in_a, in_b);
          break;
        }
      }
    }
    return model.estimate_op(node_flops(n), in_a, in_b, out_b,
                             /*materializes_out_new=*/is_inter,
                             /*uses_rma_copy=*/true,
                             rep_tiles, rep_bytes);
  }

  OpCostBreakdown estimate_lowered_op(const LoweredOp& op, bool uses_rma_copy, bool materializes_out_new) const {
    const double out_b = model.orb.tensor_bytes(op.out_indices);
    double in_a = 0.0, in_b = 0.0;
    if (op.is_contraction) {
      in_a = model.orb.tensor_bytes(op.a_expr.out_indices) *
             (op.a_expr.terms.size() > 1 ? 1.6 : 1.0);
      in_b = model.orb.tensor_bytes(op.b_expr.out_indices) *
             (op.b_expr.terms.size() > 1 ? 1.6 : 1.0);
    } else {
      for (const auto& t : op.lin.terms) {
        in_a += model.orb.tensor_bytes(t.indices);
      }
    }
    return model.estimate_op(op_flops(op), in_a, in_b, out_b, materializes_out_new, uses_rma_copy);
  }

  CompilerReport run_passes(const std::vector<DAGNode>& nodes) const {
    CompilerReport rep;

    struct WorkItem {
      DAGNode node;
      LoweredOp op;
      bool alive = true;
      bool lowered = false;
      bool pinned_gamma6 = false;
      double raw_ms = 0.0;
    };

    std::vector<WorkItem> items;
    items.reserve(nodes.size());
    std::map<int, size_t> tid_to_idx;

    for (const auto& n : nodes) {
      WorkItem w;
      w.node = n;
      w.raw_ms = estimate_node_raw(n).total_ms;
      rep.total_raw_ms += w.raw_ms;
      w.pinned_gamma6 = (n.is_packed_gamma6 && keep_external_gamma6_tasks && !n.gamma6_plan.empty());
      if (n.can_lower && !w.pinned_gamma6 && detail::node_max_rank(n) <= max_supported_rank) {
        w.lowered = true;
        w.op.op_id = static_cast<int>(items.size());
        w.op.origin_tid = n.tid;
        w.op.diagonal_only = n.diagonal_only;
        w.op.out_tensor = n.out_tensor;
        w.op.out_indices = n.out_indices;
        if (n.has_contraction) {
          w.op.is_contraction = true;
          w.op.a_expr = n.c_a;
          w.op.b_expr = n.c_b;
          w.op.scale = n.c_scale;
          w.op.e0_power = n.c_e0_power;
        } else {
          w.op.is_contraction = false;
          w.op.lin.out_indices = n.out_indices;
          w.op.lin.terms = n.linear_terms;
        }
        w.op.est_ms = w.raw_ms;
      }
      tid_to_idx[n.tid] = items.size();
      items.push_back(std::move(w));
    }

    auto rebuild_io = [&](std::map<std::string, std::vector<size_t>>& writers,
                          std::map<std::string, std::vector<size_t>>& consumers) {
      writers.clear();
      consumers.clear();
      for (size_t idx = 0; idx < items.size(); ++idx) {
        const auto& w = items[idx];
        if (!w.alive) continue;
        writers[w.node.out_tensor].push_back(idx);
        std::set<std::string> reads;
        if (w.lowered) {
          reads = detail::op_read_tensors(w.op);
        } else {
          for (const auto& inp : w.node.inputs) reads.insert(inp.name);
          for (const auto& tn : w.node.in_tensors) reads.insert(tn);
        }
        for (const auto& nm : reads) consumers[nm].push_back(idx);
      }
    };

    std::set<std::string> elim_set;
    auto mark_eliminated = [&](const std::string& tname, size_t idx) {
      items[idx].alive = false;
      if (elim_set.insert(tname).second) {
        rep.eliminated_tensors.push_back(tname);
      }
    };

    // ------------------------------------------------------------------------
    // Pass 1: Collapse diagonal closed/virtual Fock contractions (f1(c,c)/f1(a,a))
    // ------------------------------------------------------------------------
    if (enable_diag_fock_collapse) {
      for (auto& w : items) {
        if (!w.alive || !w.lowered || !w.op.is_contraction) continue;
        if (w.op.a_expr.terms.size() != 1 || w.op.b_expr.terms.size() != 1) continue;
        const auto& ta = w.op.a_expr.terms[0];
        const auto& tb = w.op.b_expr.terms[0];
        if (!ta.eig_idx.empty() || !tb.eig_idx.empty()) continue;

        auto try_side = [&](const OperandTerm& f_t, const OperandTerm& x_t) -> bool {
          if (f_t.tensor != "f1_" || f_t.indices.size() != 2) return false;
          const char sp0 = f_t.indices[0].empty() ? '?' : f_t.indices[0][0];
          const char sp1 = f_t.indices[1].empty() ? '?' : f_t.indices[1][0];
          if (sp0 != sp1 || (sp0 != 'c' && sp0 != 'a')) return false;
          if (f_t.indices[0] == f_t.indices[1]) return false;

          std::set<std::string> out_set(w.op.out_indices.begin(), w.op.out_indices.end());
          std::set<std::string> x_set(x_t.indices.begin(), x_t.indices.end());
          std::string q, p;
          if (!out_set.count(f_t.indices[0]) && x_set.count(f_t.indices[0]) && out_set.count(f_t.indices[1])) {
            q = f_t.indices[0];
            p = f_t.indices[1];
          } else if (!out_set.count(f_t.indices[1]) && x_set.count(f_t.indices[1]) && out_set.count(f_t.indices[0])) {
            q = f_t.indices[1];
            p = f_t.indices[0];
          } else {
            return false;
          }
          OperandTerm nt = x_t;
          for (auto& ix : nt.indices) {
            if (ix == q) ix = p;
          }
          std::set<std::string> mapped_set(nt.indices.begin(), nt.indices.end());
          if (mapped_set != out_set || nt.indices.size() != w.op.out_indices.size()) return false;

          nt.scale *= w.op.scale * f_t.scale;
          nt.e0_power += w.op.e0_power + f_t.e0_power;
          nt.eig_idx = p;
          w.op.is_contraction = false;
          w.op.lin.out_indices = w.op.out_indices;
          w.op.lin.terms = {nt};
          w.op.a_expr = {};
          w.op.b_expr = {};
          w.op.scale = 1.0;
          w.op.e0_power = 0;
          w.node.is_diag_fock = true;
          ++rep.n_diag_fock_collapsed;
          return true;
        };

        if (!try_side(ta, tb)) try_side(tb, ta);
      }
    }

    // ------------------------------------------------------------------------
    // Pass 2: Cross-task Exact Algebraic CSE on single-writer intermediates
    // ------------------------------------------------------------------------
    for (int round = 0; round < 3; ++round) {
      std::map<std::string, std::vector<size_t>> writers, consumers;
      rebuild_io(writers, consumers);
      bool changed = false;

      // Key: (signature_string) -> list of canonical candidates (checked with exact tolerance)
      struct NormTerm {
        std::string tensor;
        std::vector<std::string> idxs;
        int e0;
        std::string eig;
        double scale;
      };
      struct CseEntry {
        std::string tensor;
        double base_scale;
        size_t idx;
        bool is_contraction = false;
        std::vector<NormTerm> norm_terms;
        int e0_tot = 0;
        std::string a_tensor, b_tensor, eig_a, eig_b;
        std::vector<std::string> ia, ib;
      };
      std::map<std::string, std::vector<CseEntry>> seen;

      for (size_t idx = 0; idx < items.size(); ++idx) {
        const auto& w = items[idx];
        if (!w.alive || !w.lowered) continue;
        const std::string& tname = w.op.out_tensor;
        if (tname.empty() || tname[0] != 'I') continue;
        if (writers[tname].size() != 1) continue;
        // All consumers must be lowered so we can safely rewrite their TensorRefs
        bool all_cons_lowered = true;
        for (size_t cidx : consumers[tname]) {
          if (!items[cidx].lowered) {
            all_cons_lowered = false;
            break;
          }
        }
        if (!all_cons_lowered) continue;

        std::string sig;
        CseEntry entry;
        entry.tensor = tname;
        entry.idx = idx;
        entry.is_contraction = w.op.is_contraction;
        std::map<std::string, std::string> cmap;
        for (size_t k = 0; k < w.op.out_indices.size(); ++k) {
          const char sp = w.op.out_indices[k].empty() ? '?' : w.op.out_indices[k][0];
          cmap[w.op.out_indices[k]] = "O" + std::to_string(k) + "_" + sp;
        }

        if (!w.op.is_contraction) {
          if (w.op.lin.terms.empty()) continue;
          std::vector<NormTerm> nts;
          for (const auto& t : w.op.lin.terms) {
            NormTerm nt;
            nt.tensor = t.tensor;
            nt.e0 = t.e0_power;
            nt.eig = t.eig_idx.empty() ? "" : cmap.at(t.eig_idx);
            nt.scale = t.scale;
            for (const auto& ix : t.indices) nt.idxs.push_back(cmap.at(ix));
            nts.push_back(std::move(nt));
          }
          std::sort(nts.begin(), nts.end(), [](const NormTerm& a, const NormTerm& b) {
            return std::tie(a.tensor, a.idxs, a.e0, a.eig) < std::tie(b.tensor, b.idxs, b.e0, b.eig);
          });
          entry.base_scale = nts[0].scale;
          if (std::abs(entry.base_scale) < 1e-30) continue;
          std::ostringstream os;
          os << "LIN|diag=" << w.op.diagonal_only << "|out=" << w.op.out_indices.size()
             << std::fixed << std::setprecision(12);
          for (const auto& nt : nts) {
            const double ratio = nt.scale / entry.base_scale;
            os << "|(" << nt.tensor << ":";
            for (const auto& x : nt.idxs) os << x << ",";
            os << "e0=" << nt.e0 << ",eig=" << nt.eig << ",r=" << ratio << ")";
          }
          sig = os.str();
          entry.norm_terms = std::move(nts);
        } else {
          if (w.op.a_expr.terms.size() != 1 || w.op.b_expr.terms.size() != 1) continue;
          const auto& ta = w.op.a_expr.terms[0];
          const auto& tb = w.op.b_expr.terms[0];
          int dcnt = 0;
          auto map_idx = [&](const std::string& ix) -> std::string {
            auto it = cmap.find(ix);
            if (it != cmap.end()) return it->second;
            const char sp = ix.empty() ? '?' : ix[0];
            std::string nm = "D" + std::to_string(dcnt++) + "_" + sp;
            cmap[ix] = nm;
            return nm;
          };
          for (const auto& ix : ta.indices) entry.ia.push_back(map_idx(ix));
          for (const auto& ix : tb.indices) entry.ib.push_back(map_idx(ix));
          entry.eig_a = ta.eig_idx.empty() ? "" : map_idx(ta.eig_idx);
          entry.eig_b = tb.eig_idx.empty() ? "" : map_idx(tb.eig_idx);
          entry.a_tensor = ta.tensor;
          entry.b_tensor = tb.tensor;
          entry.base_scale = w.op.scale * ta.scale * tb.scale;
          if (std::abs(entry.base_scale) < 1e-30) continue;
          entry.e0_tot = w.op.e0_power + ta.e0_power + tb.e0_power;
          std::ostringstream os;
          os << "CON|diag=" << w.op.diagonal_only << "|e0=" << entry.e0_tot
             << "|A=" << entry.a_tensor << ":";
          for (const auto& x : entry.ia) os << x << ",";
          os << "eig=" << entry.eig_a << "|B=" << entry.b_tensor << ":";
          for (const auto& x : entry.ib) os << x << ",";
          os << "eig=" << entry.eig_b;
          sig = os.str();
        }

        auto exact_match = [&](const CseEntry& a, const CseEntry& b) -> bool {
          if (a.is_contraction != b.is_contraction) return false;
          if (a.is_contraction) {
            return a.e0_tot == b.e0_tot && a.a_tensor == b.a_tensor && a.b_tensor == b.b_tensor &&
                   a.eig_a == b.eig_a && a.eig_b == b.eig_b && a.ia == b.ia && a.ib == b.ib;
          }
          if (a.norm_terms.size() != b.norm_terms.size()) return false;
          for (size_t k = 0; k < a.norm_terms.size(); ++k) {
            const auto& x = a.norm_terms[k];
            const auto& y = b.norm_terms[k];
            if (std::tie(x.tensor, x.idxs, x.e0, x.eig) != std::tie(y.tensor, y.idxs, y.e0, y.eig))
              return false;
            const double rx = x.scale / a.base_scale;
            const double ry = y.scale / b.base_scale;
            if (std::abs(rx - ry) > 1e-12) return false;
          }
          return true;
        };

        auto& bucket = seen[sig];
        const CseEntry* hit = nullptr;
        for (const auto& cand : bucket) {
          if (exact_match(entry, cand)) {
            hit = &cand;
            break;
          }
        }
        if (!hit) {
          bucket.push_back(std::move(entry));
        } else {
          const double ratio = entry.base_scale / hit->base_scale;
          const std::string& canon_t = hit->tensor;
          auto rewrite_expr = [&](OperandExpr& e) {
            for (auto& t : e.terms) {
              if (t.tensor == tname) {
                t.tensor = canon_t;
                t.scale *= ratio;
              }
            }
          };
          for (size_t cidx : consumers[tname]) {
            auto& cop = items[cidx].op;
            if (cop.is_contraction) {
              rewrite_expr(cop.a_expr);
              rewrite_expr(cop.b_expr);
            } else {
              rewrite_expr(cop.lin);
            }
          }
          rep.cse_scale_map[tname] = ratio;
          mark_eliminated(tname, idx);
          ++rep.n_cse_eliminated;
          changed = true;
        }
      }
      if (!changed) break;
    }

    // ------------------------------------------------------------------------
    // Pass 3: Roofline-guided LinearCombView inlining (fixed-point, up to 4 rounds)
    // ------------------------------------------------------------------------
    std::set<std::string> recorded_lcv;
    for (int round = 0; round < 4; ++round) {
      std::map<std::string, std::vector<size_t>> writers, consumers;
      rebuild_io(writers, consumers);
      bool changed = false;

      for (size_t idx = 0; idx < items.size(); ++idx) {
        const auto& pw = items[idx];
        if (!pw.alive || !pw.lowered || pw.op.is_contraction) continue;
        const std::string& iname = pw.op.out_tensor;
        if (iname.empty() || iname[0] != 'I') continue;
        if (writers[iname].size() != 1) continue;
        if (pw.op.lin.terms.size() > 4) continue;

        const auto& cons = consumers[iname];
        if (cons.empty()) continue;

        bool eligible = true;
        for (size_t cidx : cons) {
          const auto& cw = items[cidx];
          if (!cw.lowered) {
            eligible = false;
            break;
          }
          if (pw.op.diagonal_only && !cw.op.diagonal_only) {
            eligible = false;
            break;
          }
          auto check_expr = [&](const OperandExpr& e) -> bool {
            size_t extra_terms = 0;
            for (const auto& ct : e.terms) {
              if (ct.tensor == iname) {
                auto sub = detail::substitute_expr(pw.op.lin, pw.op.out_indices, ct);
                if (sub.empty()) return false;
                extra_terms += sub.size();
              } else {
                extra_terms += 1;
              }
            }
            return extra_terms <= 6;
          };
          if (cw.op.is_contraction) {
            if (!check_expr(cw.op.a_expr) || !check_expr(cw.op.b_expr)) {
              eligible = false;
              break;
            }
          } else {
            if (!check_expr(cw.op.lin)) {
              eligible = false;
              break;
            }
          }
        }
        if (!eligible) continue;

        const double inter_b = model.orb.tensor_bytes(pw.op.out_indices);
        const auto prod_cost = estimate_lowered_op(pw.op, /*uses_rma_copy=*/true, /*mat=*/true);
        double mat_ms = prod_cost.total_ms;
        double inl_ms = 0.0;
        for (size_t cidx : cons) {
          const auto& cop = items[cidx].op;
          mat_ms += estimate_lowered_op(cop, true, !cop.out_tensor.empty() && cop.out_tensor[0] == 'I').total_ms;
          LoweredOp sim = cop;
          auto apply_sub = [&](OperandExpr& e) {
            std::vector<OperandTerm> nt;
            for (const auto& t : e.terms) {
              if (t.tensor == iname) {
                auto sub = detail::substitute_expr(pw.op.lin, pw.op.out_indices, t);
                nt.insert(nt.end(), sub.begin(), sub.end());
              } else {
                nt.push_back(t);
              }
            }
            e.terms = std::move(nt);
          };
          if (sim.is_contraction) {
            apply_sub(sim.a_expr);
            apply_sub(sim.b_expr);
          } else {
            apply_sub(sim.lin);
          }
          if (detail::op_max_rank(sim) > max_supported_rank) {
            eligible = false;
            break;
          }
          inl_ms += estimate_lowered_op(sim, false, !sim.out_tensor.empty() && sim.out_tensor[0] == 'I').total_ms;
        }

        const bool is_single_source_lcv = pw.node.is_linear_comb || (pw.op.lin.terms.size() <= 2);
        const bool inline_it = (inl_ms < mat_ms);
        if (round == 0 || (inline_it && !recorded_lcv.count(iname))) {
          if (!recorded_lcv.count(iname)) {
            LinearCombDecision d;
            d.producer_tid = pw.node.tid;
            d.intermediate_tensor = iname;
            d.base_tensor = pw.op.lin.terms.empty() ? "" : pw.op.lin.terms[0].tensor;
            d.inter_bytes = inter_b;
            for (size_t cidx : cons) d.consumer_tids.push_back(items[cidx].node.tid);
            d.cost_materialized_ms = mat_ms;
            d.cost_inlined_ms = inl_ms;
            d.inline_as_view = inline_it;
            if (is_single_source_lcv || inline_it) {
              recorded_lcv.insert(iname);
              rep.lcv_decisions.push_back(std::move(d));
            }
          }
        }
        if (!inline_it) continue;

        for (size_t cidx : cons) {
          auto& cop = items[cidx].op;
          auto apply_sub = [&](OperandExpr& e) {
            std::vector<OperandTerm> nt;
            for (const auto& t : e.terms) {
              if (t.tensor == iname) {
                auto sub = detail::substitute_expr(pw.op.lin, pw.op.out_indices, t);
                nt.insert(nt.end(), sub.begin(), sub.end());
              } else {
                nt.push_back(t);
              }
            }
            e.terms = std::move(nt);
          };
          if (cop.is_contraction) {
            apply_sub(cop.a_expr);
            apply_sub(cop.b_expr);
          } else {
            apply_sub(cop.lin);
          }
        }
        rep.total_eliminated_mb += inter_b / 1e6;
        mark_eliminated(iname, idx);
        changed = true;
      }
      if (!changed) break;
    }

    // ------------------------------------------------------------------------
    // Pass 4: Roofline-guided PermConsumerInline (eliminate I consumed only by
    //         a pure permute/AXPY task C, merging I's producers into C.out_tensor)
    // ------------------------------------------------------------------------
    int salt = 1;
    for (int round = 0; round < 256; ++round) {
      std::map<std::string, std::vector<size_t>> writers, consumers;
      rebuild_io(writers, consumers);
      bool changed = false;

      for (const auto& kv : writers) {
        const std::string& iname = kv.first;
        const auto& pidxs = kv.second;
        if (iname.empty() || iname[0] != 'I' || pidxs.empty()) continue;
        if (elim_set.count(iname)) continue;
        const auto& cidxs = consumers[iname];
        if (cidxs.size() != 1) continue;
        const size_t cidx = cidxs[0];
        const auto& cw = items[cidx];
        if (!cw.alive || !cw.lowered || cw.op.is_contraction) continue;
        if (cw.op.out_tensor == iname) continue;
        if (cw.op.lin.terms.empty() || cw.op.lin.terms.size() > 4) continue;
        bool only_reads_i = true;
        for (const auto& t : cw.op.lin.terms) {
          if (t.tensor != iname || !t.eig_idx.empty()) {
            only_reads_i = false;
            break;
          }
        }
        if (!only_reads_i) continue;

        bool all_prods_lowered = true;
        bool self_cycle = false;
        double mat_ms = estimate_lowered_op(cw.op, true, !cw.op.out_tensor.empty() && cw.op.out_tensor[0] == 'I').total_ms;
        double inl_ms = 0.0;
        const size_t n_br = cw.op.lin.terms.size();
        for (size_t pidx : pidxs) {
          const auto& pw = items[pidx];
          if (!pw.alive || !pw.lowered) {
            all_prods_lowered = false;
            break;
          }
          if (detail::op_read_tensors(pw.op).count(cw.op.out_tensor)) {
            self_cycle = true;
            break;
          }
          mat_ms += estimate_lowered_op(pw.op, true, true).total_ms;
          inl_ms += static_cast<double>(n_br) *
                    estimate_lowered_op(pw.op, false, !cw.op.out_tensor.empty() && cw.op.out_tensor[0] == 'I').total_ms;
        }
        if (!all_prods_lowered || self_cycle) continue;

        const double i_bytes = model.orb.tensor_bytes(items[pidxs[0]].op.out_indices);
        // Always profitable when n_br == 1 (eliminates I alloc+write+read with identical FLOPs),
        // or when multi-branch inlining has lower Roofline+scratch cost than materializing I.
        if (n_br > 1 && inl_ms >= mat_ms) continue;

        // Clone each producer of I for each permutation branch in C
        std::vector<WorkItem> new_items;
        for (const auto& br : cw.op.lin.terms) {
          for (size_t pidx : pidxs) {
            WorkItem nw = items[pidx];
            nw.op.out_tensor = cw.op.out_tensor;
            nw.node.out_tensor = cw.op.out_tensor;
            nw.op.diagonal_only = nw.op.diagonal_only || cw.op.diagonal_only;
            nw.op.e0_power += br.e0_power;
            if (nw.op.is_contraction) {
              nw.op.scale *= br.scale;
            } else {
              for (auto& lt : nw.op.lin.terms) {
                lt.scale *= br.scale;
                lt.e0_power += br.e0_power;
              }
              nw.op.e0_power = 0;
            }
            // Remap nw.op from I's formal out_indices to C's branch call indices (br.indices),
            // then canonicalize permutation to cw.op.out_indices!
            // Since br.indices is a permutation of cw.op.out_indices, setting target_out = br.indices
            // re-expresses nw.op in cw.op.out_indices space? Careful!
            // Suppose I[p0, p1] -> br reads I[b0, b1] and accumulates into C_out[c0, c1].
            // If we rename I's formal p_k -> b_k (with dummy alpha-renaming against C_out!),
            // then the op evaluates I[b0, b1] whose index variables ARE elements of C_out!
            // Then setting nw.op.out_indices = cw.op.out_indices puts outputs directly in C_out order!
            std::set<std::string> forbidden(cw.op.out_indices.begin(), cw.op.out_indices.end());
            std::set<std::string> old_out_set(nw.op.out_indices.begin(), nw.op.out_indices.end());
            std::set<std::string> all_used;
            detail::collect_all_indices(nw.op, all_used);
            std::map<std::string, std::string> dummy_map;
            int d_cnt = 0;
            for (const auto& ix : all_used) {
              if (!old_out_set.count(ix) && forbidden.count(ix)) {
                const char sp = ix.empty() ? 'x' : ix[0];
                std::string fresh;
                do {
                  fresh = std::string(1, sp) + "_p" + std::to_string(salt) + "_" + std::to_string(d_cnt++);
                } while (forbidden.count(fresh) || all_used.count(fresh));
                dummy_map[ix] = fresh;
                all_used.insert(fresh);
              }
            }
            if (!dummy_map.empty()) {
              if (nw.op.is_contraction) {
                detail::remap_expr_indices(nw.op.a_expr, dummy_map);
                detail::remap_expr_indices(nw.op.b_expr, dummy_map);
              } else {
                detail::remap_expr_indices(nw.op.lin, dummy_map);
              }
            }
            std::map<std::string, std::string> br_map;
            for (size_t k = 0; k < nw.op.out_indices.size() && k < br.indices.size(); ++k) {
              br_map[nw.op.out_indices[k]] = br.indices[k];
            }
            if (nw.op.is_contraction) {
              detail::remap_expr_indices(nw.op.a_expr, br_map);
              detail::remap_expr_indices(nw.op.b_expr, br_map);
            } else {
              detail::remap_expr_indices(nw.op.lin, br_map);
            }
            nw.op.out_indices = cw.op.out_indices;
            if (!nw.op.is_contraction) nw.op.lin.out_indices = cw.op.out_indices;
            nw.node.out_indices = cw.op.out_indices;
            new_items.push_back(std::move(nw));
            ++salt;
          }
        }

        for (size_t pidx : pidxs) items[pidx].alive = false;
        mark_eliminated(iname, cidx);
        rep.total_eliminated_mb += i_bytes / 1e6;
        ++rep.n_perm_inlined;
        for (auto& nw : new_items) {
          nw.op.op_id = static_cast<int>(items.size());
          items.push_back(std::move(nw));
        }
        changed = true;
        break; // restart after mutating items/writers map
      }
      if (!changed) break;
    }

    // ------------------------------------------------------------------------
    // Pass 5a: FreeIndexCoalesce for surviving high-order 6-index Gamma contractions
    //          (L3-capacity gate: only coalesce when Gamma > 16 MiB L3 cache)
    // ------------------------------------------------------------------------
    for (const auto& w : items) {
      if (!w.alive || !w.node.is_packed_gamma6) continue;
      const auto& n = w.node;
      char ext_sp = 'a';
      for (const auto& ix : n.out_indices) {
        if (!ix.empty() && (ix[0] == 'a' || ix[0] == 'c')) {
          ext_sp = ix[0];
          break;
        }
      }
      const size_t nt = model.orb.tiles_for(ext_sp, model.hw.tile_size);
      if (nt <= 1) continue;

      CoalesceDecision cd;
      cd.tid = n.tid;
      cd.out_tensor = n.out_tensor;
      cd.external_space = ext_sp;
      cd.n_tiles = nt;
      double g_bytes = 0.0, rhs_bytes = 0.0;
      for (const auto& inp : n.inputs) {
        const double b = model.orb.tensor_bytes(inp.indices);
        if (inp.name.rfind("Gamma", 0) == 0) {
          cd.gamma_tensor = inp.name;
          g_bytes = b;
        } else {
          rhs_bytes = b;
        }
      }
      cd.gamma_bytes = g_bytes;
      const double out_b = model.orb.tensor_bytes(n.out_indices);
      cd.cost_tiled_ms = model.estimate_op(node_flops(n), g_bytes, rhs_bytes, out_b,
                                           false, true, nt, g_bytes).total_ms;
      cd.cost_coalesced_ms = model.estimate_op(node_flops(n), g_bytes, rhs_bytes, out_b,
                                               false, false, 1, 0.0).total_ms;
      cd.coalesce_free_index = (g_bytes > model.hw.l3_bytes) && (cd.cost_coalesced_ms < 0.85 * cd.cost_tiled_ms);
      rep.coalesce_decisions.push_back(std::move(cd));
    }

    // ------------------------------------------------------------------------
    // Pass 5b: Consumer-Grouped SectorFusion & AutoFusedKernel Lowering
    //          (Operates STRICTLY on surviving alive items -> ZERO double counting!)
    // ------------------------------------------------------------------------
    std::map<std::string, std::vector<size_t>> by_sector;
    for (size_t idx = 0; idx < items.size(); ++idx) {
      const auto& w = items[idx];
      if (!w.alive || !w.lowered) continue;
      const std::string sig = detail::canonical_space_key(w.op.out_tensor, w.op.out_indices);
      by_sector[sig].push_back(idx);
    }

    int kid = 1;
    std::set<size_t> lowered_item_idxs;
    for (auto& [sig, gidxs] : by_sector) {
      if (gidxs.empty()) continue;

      const auto& first_op = items[gidxs[0]].op;
      const double out_b = model.orb.tensor_bytes(first_op.out_indices);
      double raw_sum_ms = 0.0;
      double fused_flops = 0.0;
      double fused_in_bytes = 0.0;
      bool has_inlined_multi = false;
      std::set<std::string> seen_inputs;

      for (size_t idx : gidxs) {
        const auto& w = items[idx];
        raw_sum_ms += w.raw_ms;
        fused_flops += op_flops(w.op);
        auto add_expr_info = [&](const OperandExpr& e) {
          if (e.terms.size() > 1) has_inlined_multi = true;
          for (const auto& t : e.terms) {
            if (!t.eig_idx.empty()) has_inlined_multi = true;
            const double tb = model.orb.tensor_bytes(t.indices);
            std::string key = t.tensor + ":" + std::to_string(static_cast<size_t>(tb));
            if (seen_inputs.insert(key).second) fused_in_bytes += tb;
          }
        };
        if (w.op.is_contraction) {
          add_expr_info(w.op.a_expr);
          add_expr_info(w.op.b_expr);
        } else {
          add_expr_info(w.op.lin);
        }
      }

      const bool is_inter = (!first_op.out_tensor.empty() && first_op.out_tensor[0] == 'I');
      const double opt_group_ms = model.estimate_op(
          fused_flops, fused_in_bytes, 0.0, out_b,
          /*materializes_out_new=*/is_inter,
          /*uses_rma_copy=*/false).total_ms;

      // Record SectorGroupDecision for Roofline reporting whenever sector is non-trivial
      if (out_b >= 8.0e6 || gidxs.size() >= 2) {
        SectorGroupDecision sg;
        sg.sector_key = sig;
        sg.target_tensor = first_op.out_tensor;
        sg.target_spaces = detail::spaces_of(first_op.out_indices);
        for (size_t idx : gidxs) sg.member_tids.push_back(items[idx].node.tid);
        sg.cost_before_ms = raw_sum_ms;
        sg.cost_after_ms = opt_group_ms;
        sg.fuse_sector = (opt_group_ms < 0.85 * raw_sum_ms) && (raw_sum_ms >= 1.0);
        if (sg.fuse_sector) rep.sector_decisions.push_back(std::move(sg));
      }

      // Lower into AutoFusedKernel: ALL surviving lowerable sectors (whether merged >=2 ops,
      // containing LCV/DiagFock/PermInlined terms, or single large zero-copy ops)!
      // Lowering every surviving lowerable sector removes all per-tile new[]/get_block overhead.
      AutoFusedKernel fk;
      fk.kernel_id = kid++;
      fk.class_name = "AutoKernel_" + std::to_string(fk.kernel_id);
      fk.out_tensor = first_op.out_tensor;
      fk.out_indices = first_op.out_indices;
      fk.out_spaces = detail::spaces_of(first_op.out_indices);
      fk.cost_before_ms = raw_sum_ms;
      fk.cost_after_ms = opt_group_ms;

      std::vector<LoweredOp> sector_ops;
      std::set<int> tid_set;
      for (size_t idx : gidxs) {
        lowered_item_idxs.insert(idx);
        LoweredOp op = items[idx].op;
        detail::canonicalize_op_out_indices(op, fk.out_indices, static_cast<int>(idx) + 1);
        tid_set.insert(items[idx].node.tid);
        sector_ops.push_back(std::move(op));
      }

      std::set<std::string> in_t_set;
      for (auto& op : sector_ops) {
        op.est_ms = estimate_lowered_op(op, false, is_inter).total_ms;
        if (op.diagonal_only) fk.uses_diagonal_flag = true;
        if (op.e0_power > 0) fk.uses_e0 = true;

        auto inspect_expr = [&](const OperandExpr& e) {
          for (const auto& t : e.terms) {
            in_t_set.insert(t.tensor);
            if (t.e0_power > 0) fk.uses_e0 = true;
            if (!t.eig_idx.empty()) {
              if (t.eig_idx[0] == 'c' || t.eig_idx[0] == 'i') fk.uses_eig_c = true;
              else if (t.eig_idx[0] == 'a') fk.uses_eig_a = true;
            }
          }
        };
        if (op.is_contraction) {
          inspect_expr(op.a_expr);
          inspect_expr(op.b_expr);
        } else {
          inspect_expr(op.lin);
        }
        fk.ops.push_back(std::move(op));
      }

      // Group ops inside kernel sharing identical B-operand/contraction indices for L1 reuse
      std::stable_sort(fk.ops.begin(), fk.ops.end(), [](const LoweredOp& a, const LoweredOp& b) {
        if (a.is_contraction != b.is_contraction) return a.is_contraction < b.is_contraction;
        if (!a.is_contraction) return a.origin_tid < b.origin_tid;
        const std::string ba = a.b_expr.terms.empty() ? "" : a.b_expr.terms[0].tensor;
        const std::string bb = b.b_expr.terms.empty() ? "" : b.b_expr.terms[0].tensor;
        if (ba != bb) return ba < bb;
        return a.origin_tid < b.origin_tid;
      });

      fk.replaced_tids.assign(tid_set.begin(), tid_set.end());
      fk.input_tensors.assign(in_t_set.begin(), in_t_set.end());
      rep.lowered_kernels.push_back(std::move(fk));
    }

    // ------------------------------------------------------------------------
    // Final Cost Accounting (strictly over lowered_kernels + unlowered survivors)
    // ------------------------------------------------------------------------
    std::map<int, double> coalesce_cost_by_tid;
    for (const auto& cd : rep.coalesce_decisions) {
      coalesce_cost_by_tid[cd.tid] = cd.coalesce_free_index ? cd.cost_coalesced_ms : cd.cost_tiled_ms;
    }

    double opt_ms = 0.0;
    for (const auto& fk : rep.lowered_kernels) {
      opt_ms += fk.cost_after_ms;
    }
    std::set<int> surv_tid_set;
    for (size_t idx = 0; idx < items.size(); ++idx) {
      const auto& w = items[idx];
      if (!w.alive || lowered_item_idxs.count(idx)) continue;
      surv_tid_set.insert(w.node.tid);
      auto cit = coalesce_cost_by_tid.find(w.node.tid);
      if (cit != coalesce_cost_by_tid.end()) opt_ms += cit->second;
      else opt_ms += w.raw_ms;
    }
    rep.surviving_tids.assign(surv_tid_set.begin(), surv_tid_set.end());
    rep.total_opt_ms = opt_ms;
    return rep;
  }
};

}  // namespace smith_opt

#endif  // SMITH_OPT_FUSED_DAG_PASSES_HPP
