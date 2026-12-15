#ifndef SMITH_OPT_KERNEL_EMITTER_HPP
#define SMITH_OPT_KERNEL_EMITTER_HPP

#include "fused_dag_passes.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace smith_opt {
namespace emitter_detail {

inline int space_slot(const std::string& idx) {
  if (!idx.empty()) {
    if (idx[0] == 'c' || idx[0] == 'i') return 0;
    if (idx[0] == 'x' || idx[0] == 'u') return 1;
    if (idx[0] == 'a') return 2;
  }
  return 0;
}

inline std::string fmt_double(double v) {
  std::ostringstream os;
  os << std::setprecision(17) << std::showpoint << v;
  std::string s = os.str();
  if (s.find('.') == std::string::npos && s.find('e') == std::string::npos && s.find('E') == std::string::npos) {
    s += ".0";
  }
  return s;
}

inline std::string sanitize_ident(const std::string& name) {
  std::string out;
  for (char c : name) {
    if (std::isalnum(static_cast<unsigned char>(c)) || c == '_') out.push_back(c);
    else out.push_back('_');
  }
  return out;
}

inline std::string hash_key_call(const std::vector<std::string>& indices,
                                 const std::string& prefix = "idx_") {
  std::ostringstream os;
  os << "generate_hash_key(";
  for (size_t i = 0; i < indices.size(); ++i) {
    if (i) os << ", ";
    os << prefix << sanitize_ident(indices[i]);
  }
  os << ")";
  return os.str();
}

inline std::string product_sizes(const std::vector<std::string>& indices,
                                 const std::string& prefix = "idx_") {
  if (indices.empty()) return "size_t(1)";
  std::ostringstream os;
  for (size_t i = 0; i < indices.size(); ++i) {
    if (i) os << " * ";
    os << "static_cast<size_t>(" << prefix << sanitize_ident(indices[i]) << ".size())";
  }
  return os.str();
}

inline int find_pos(const std::vector<std::string>& vec, const std::string& val) {
  for (size_t i = 0; i < vec.size(); ++i) {
    if (vec[i] == val) return static_cast<int>(i);
  }
  return -1;
}

// Emit a single accum_Rd call mapping src[t.indices] -> dst[target_indices]
inline void emit_accum_term(
    std::ostream& out,
    const std::string& indent,
    const OperandTerm& t,
    const std::vector<std::string>& target_indices,
    const std::string& src_expr,
    const std::string& dst_expr,
    double extra_scale,
    int extra_e0_power,
    bool overwrite) {
  const size_t rank = target_indices.size();
  const double tot_scale = t.scale * extra_scale;
  const int tot_e0 = t.e0_power + extra_e0_power;

  std::ostringstream sc_expr;
  sc_expr << fmt_double(tot_scale);
  for (int e = 0; e < tot_e0; ++e) sc_expr << " * e0_";

  std::vector<int> perm;
  perm.reserve(rank);
  for (const auto& ix : target_indices) {
    perm.push_back(find_pos(t.indices, ix));
  }
  const int eig_axis = t.eig_idx.empty() ? -1 : find_pos(target_indices, t.eig_idx);
  const std::string eig_arg = (eig_axis >= 0)
      ? ("(eig_->data() + idx_" + sanitize_ident(t.eig_idx) + ".offset())")
      : "nullptr";

  if (rank == 0) {
    out << indent << "auto_rt::accum_0d<" << (overwrite ? "true" : "false") << ">("
        << src_expr << ", " << dst_expr << ", " << sc_expr.str() << ", nullptr);\n";
    return;
  }

  out << indent << "auto_rt::accum_" << rank << "d<";
  for (size_t k = 0; k < rank; ++k) out << perm[k] << ", ";
  out << eig_axis << ", " << (overwrite ? "true" : "false") << ">(\n"
      << indent << "    " << src_expr << ", " << dst_expr << ", " << sc_expr.str() << ",\n"
      << indent << "    ";
  for (size_t k = 0; k < t.indices.size(); ++k) {
    out << "static_cast<size_t>(idx_" << sanitize_ident(t.indices[k]) << ".size()), ";
  }
  out << eig_arg << ");\n";
}

// Emit packing or direct-access pointer setup for OperandExpr into layout (k_idx + free_idx) or (free_idx + k_idx)
struct OperandMatCode {
  std::string ptr_var;
  std::string trans; // "\"N\"" or "\"T\""
  std::string ld;
  double folded_scale = 1.0;
  int folded_e0 = 0;
  bool packed = false;
};

inline bool is_zero_copy_operand(const OperandExpr& expr,
                                 const std::vector<std::string>& mat_nk, // (rows=m, cols=k) if A, or (k, n) if B
                                 const std::vector<std::string>& mat_kt, // (k, m) if A, or (n, k) if B
                                 bool is_A) {
  if (expr.terms.size() != 1) return false;
  const auto& t = expr.terms[0];
  if (!t.eig_idx.empty() || t.e0_power != 0) return false;
  if (is_A) return (t.indices == mat_nk || t.indices == mat_kt);
  return (t.indices == mat_kt || t.indices == mat_nk);
}

inline OperandMatCode emit_operand_prep(
    std::ostream& out,
    const std::string& indent,
    const std::string& tag,        // "a" or "b"
    const std::string& ws_buf,     // "ws.b0" or "ws.b1"
    const OperandExpr& expr,
    const std::vector<std::string>& free_idx, // m_idx for A, n_idx for B
    const std::vector<std::string>& k_idx,
    const std::string& sz_free,
    const std::string& sz_k,
    bool is_A,
    const std::map<std::string, std::string>& view_map) {
  OperandMatCode res;
  std::vector<std::string> layout_fk = free_idx;
  layout_fk.insert(layout_fk.end(), k_idx.begin(), k_idx.end());
  std::vector<std::string> layout_kf = k_idx;
  layout_kf.insert(layout_kf.end(), free_idx.begin(), free_idx.end());

  if (expr.terms.size() == 1) {
    const auto& t = expr.terms[0];
    if (t.eig_idx.empty() && t.e0_power == 0) {
      if (is_A) {
        if (t.indices == layout_fk) {
          res.ptr_var = "ptr_" + tag;
          res.trans = "\"N\"";
          res.ld = sz_free;
          res.folded_scale = t.scale;
          out << indent << "const double* " << res.ptr_var << " = " << view_map.at(t.tensor)
              << ".ptr(" << hash_key_call(t.indices) << ");\n";
          return res;
        }
        if (t.indices == layout_kf) {
          res.ptr_var = "ptr_" + tag;
          res.trans = "\"T\"";
          res.ld = sz_k;
          res.folded_scale = t.scale;
          out << indent << "const double* " << res.ptr_var << " = " << view_map.at(t.tensor)
              << ".ptr(" << hash_key_call(t.indices) << ");\n";
          return res;
        }
      } else {
        if (t.indices == layout_kf) {
          res.ptr_var = "ptr_" + tag;
          res.trans = "\"N\"";
          res.ld = sz_k;
          res.folded_scale = t.scale;
          out << indent << "const double* " << res.ptr_var << " = " << view_map.at(t.tensor)
              << ".ptr(" << hash_key_call(t.indices) << ");\n";
          return res;
        }
        if (t.indices == layout_fk) {
          res.ptr_var = "ptr_" + tag;
          res.trans = "\"T\"";
          res.ld = sz_free;
          res.folded_scale = t.scale;
          out << indent << "const double* " << res.ptr_var << " = " << view_map.at(t.tensor)
              << ".ptr(" << hash_key_call(t.indices) << ");\n";
          return res;
        }
      }
    }
  }

  // Fallback: pack into (k_idx, free_idx) buffer inside thread-local AutoWorkspace
  res.packed = true;
  res.ptr_var = "buf_" + tag;
  res.trans = is_A ? "\"T\"" : "\"N\"";
  res.ld = sz_k;
  out << indent << "double* " << res.ptr_var << " = auto_rt::AutoWorkspace::ensure(" << ws_buf
      << ", " << sz_k << " * " << sz_free << ");\n";
  for (size_t ti = 0; ti < expr.terms.size(); ++ti) {
    const auto& t = expr.terms[ti];
    const std::string sname = "src_" + tag + "_" + std::to_string(ti);
    out << indent << "const double* " << sname << " = " << view_map.at(t.tensor)
        << ".ptr(" << hash_key_call(t.indices) << ");\n";
    emit_accum_term(out, indent, t, layout_kf, sname, res.ptr_var,
                    /*extra_scale=*/1.0, /*extra_e0=*/0, /*overwrite=*/(ti == 0));
  }
  return res;
}

inline std::string expr_signature(const OperandExpr& e) {
  std::ostringstream os;
  for (const auto& ix : e.out_indices) os << ix << ",";
  for (const auto& t : e.terms) {
    os << "|" << t.tensor << "(";
    for (const auto& ix : t.indices) os << ix << ",";
    os << ")s=" << fmt_double(t.scale) << ",e0=" << t.e0_power << ",eig=" << t.eig_idx;
  }
  return os.str();
}

inline void emit_op_body(
    std::ostream& out,
    const std::string& indent,
    const LoweredOp& op,
    const std::string& dst_ptr,
    const std::string& out_sz_expr,
    const std::map<std::string, std::string>& view_map,
    bool allow_k_parallel) {
  if (!op.is_contraction) {
    for (size_t ti = 0; ti < op.lin.terms.size(); ++ti) {
      const auto& t = op.lin.terms[ti];
      const std::string sname = "lsrc_" + std::to_string(ti);
      out << indent << "const double* " << sname << " = " << view_map.at(t.tensor)
          << ".ptr(" << hash_key_call(t.indices) << ");\n";
      emit_accum_term(out, indent, t, op.out_indices, sname, dst_ptr,
                      op.scale, op.e0_power, /*overwrite=*/false);
    }
    return;
  }

  std::vector<std::string> k_idx, m_idx, n_idx;
  detail::collect_free_contracted(op, k_idx, m_idx, n_idx);

  auto emit_single_k_body = [&](const std::string& ind, const std::string& target_buf) {
    const std::string sz_m = product_sizes(m_idx);
    const std::string sz_n = product_sizes(n_idx);
    const std::string sz_k = product_sizes(k_idx);
    const std::string sz_m_int = "static_cast<int>(" + sz_m + ")";
    const std::string sz_n_int = "static_cast<int>(" + sz_n + ")";
    const std::string sz_k_int = "static_cast<int>(" + sz_k + ")";

    auto matA = emit_operand_prep(out, ind, "a", "ws.b0", op.a_expr, m_idx, k_idx, sz_m, sz_k, true, view_map);
    auto matB = emit_operand_prep(out, ind, "b", "ws.b1", op.b_expr, n_idx, k_idx, sz_n, sz_k, false, view_map);

    const double alpha_val = op.scale * matA.folded_scale * matB.folded_scale;
    const int tot_e0 = op.e0_power + matA.folded_e0 + matB.folded_e0;
    std::ostringstream alpha_s;
    alpha_s << fmt_double(alpha_val);
    for (int e = 0; e < tot_e0; ++e) alpha_s << " * e0_";

    std::vector<std::string> mn_idx = m_idx;
    mn_idx.insert(mn_idx.end(), n_idx.begin(), n_idx.end());
    if (mn_idx == op.out_indices) {
      out << ind << "dgemm_(" << matA.trans << ", " << matB.trans << ", "
          << sz_m_int << ", " << sz_n_int << ", " << sz_k_int << ",\n"
          << ind << "       " << alpha_s.str() << ", " << matA.ptr_var << ", static_cast<int>(" << matA.ld << "), "
          << matB.ptr_var << ", static_cast<int>(" << matB.ld << "), 1.0, " << target_buf << ", " << sz_m_int << ");\n";
    } else {
      out << ind << "double* cbuf = auto_rt::AutoWorkspace::ensure(ws.b2, " << sz_m << " * " << sz_n << ");\n";
      out << ind << "dgemm_(" << matA.trans << ", " << matB.trans << ", "
          << sz_m_int << ", " << sz_n_int << ", " << sz_k_int << ",\n"
          << ind << "       " << alpha_s.str() << ", " << matA.ptr_var << ", static_cast<int>(" << matA.ld << "), "
          << matB.ptr_var << ", static_cast<int>(" << matB.ld << "), 0.0, cbuf, " << sz_m_int << ");\n";
      OperandTerm c_term;
      c_term.indices = mn_idx;
      c_term.scale = 1.0;
      c_term.e0_power = 0;
      emit_accum_term(out, ind, c_term, op.out_indices, "cbuf", target_buf, 1.0, 0, false);
    }
  };

  if (k_idx.empty()) {
    emit_single_k_body(indent, dst_ptr);
    return;
  }

  if (allow_k_parallel) {
    // Path B: parallelize across contracted k_tiles when output tensor has < 4 local tiles (e.g. den2[x,x], den2[c,c])
    const size_t nk = k_idx.size();
    out << indent << "std::vector<std::array<Index, " << nk << ">> k_tiles;\n";
    std::string ind = indent;
    for (size_t d = 0; d < nk; ++d) {
      out << ind << "for (const auto& idx_" << sanitize_ident(k_idx[d])
          << " : *range_[" << space_slot(k_idx[d]) << "]) {\n";
      ind += "  ";
    }
    out << ind << "k_tiles.push_back(std::array<Index, " << nk << ">{{";
    for (size_t d = 0; d < nk; ++d) {
      if (d) out << ", ";
      out << "idx_" << sanitize_ident(k_idx[d]);
    }
    out << "}});\n";
    for (size_t d = 0; d < nk; ++d) {
      ind.resize(ind.size() - 2);
      out << ind << "}\n";
    }
    out << indent << "const int nth_k = static_cast<int>(resources__->max_num_threads());\n"
        << indent << "if (nth_k > 1 && k_tiles.size() >= 2 && !omp_in_parallel()) {\n"
        << indent << "  #pragma omp parallel num_threads(nth_k)\n"
        << indent << "  {\n"
        << "#ifdef HAVE_MKL_H\n"
        << indent << "    const int old_mkl = mkl_set_num_threads_local(1);\n"
        << "#endif\n"
        << indent << "    auto_rt::AutoWorkspace& ws = auto_rt::thread_workspace();\n"
        << indent << "    double* lbuf = auto_rt::AutoWorkspace::ensure(ws.k_obuf, " << out_sz_expr << ");\n"
        << indent << "    std::fill_n(lbuf, " << out_sz_expr << ", 0.0);\n"
        << indent << "    #pragma omp for schedule(dynamic, 1)\n"
        << indent << "    for (size_t ki = 0; ki < k_tiles.size(); ++ki) {\n";
    for (size_t d = 0; d < nk; ++d) {
      out << indent << "      const Index& idx_" << sanitize_ident(k_idx[d])
          << " = k_tiles[ki][" << d << "];\n";
    }
    emit_single_k_body(indent + "      ", "lbuf");
    out << indent << "    }\n"
        << "#ifdef HAVE_MKL_H\n"
        << indent << "    mkl_set_num_threads_local(old_mkl);\n"
        << "#endif\n"
        << indent << "    #pragma omp critical\n"
        << indent << "    for (size_t q = 0; q < " << out_sz_expr << "; ++q) " << dst_ptr << "[q] += lbuf[q];\n"
        << indent << "  }\n"
        << indent << "} else {\n"
        << indent << "  for (size_t ki = 0; ki < k_tiles.size(); ++ki) {\n";
    for (size_t d = 0; d < nk; ++d) {
      out << indent << "    const Index& idx_" << sanitize_ident(k_idx[d])
          << " = k_tiles[ki][" << d << "];\n";
    }
    emit_single_k_body(indent + "    ", dst_ptr);
    out << indent << "  }\n"
        << indent << "}\n";
  } else {
    std::string ind = indent;
    for (size_t d = 0; d < k_idx.size(); ++d) {
      out << ind << "for (const auto& idx_" << sanitize_ident(k_idx[d])
          << " : *range_[" << space_slot(k_idx[d]) << "]) {\n";
      ind += "  ";
    }
    emit_single_k_body(ind, dst_ptr);
    for (size_t d = 0; d < k_idx.size(); ++d) {
      ind.resize(ind.size() - 2);
      out << ind << "}\n";
    }
  }
}

}  // namespace emitter_detail

struct QueueEmitConfig {
  std::string queue_name;     // e.g., "CASPT2_residualq"
  std::string header_guard;   // e.g., "BAGEL_SMITH_AUTO_CASPT2_RESIDUALQ"
  std::string ns_name;        // e.g., "CASPT2"
  std::string class_prefix;   // e.g., "AutoCaspt2Res"
  std::string kernels_header; // e.g., "auto_fused_caspt2_residualq.h"
  int reset_tid = -1;
  std::vector<std::string> reset_tensors;
  std::map<std::string, std::vector<std::string>> tensor_ranges;
};

inline void emit_kernels_header(
    const std::string& out_path,
    const QueueEmitConfig& cfg,
    const CompilerReport& rep) {
  std::ofstream out(out_path);
  if (!out) throw std::runtime_error("Cannot open " + out_path);

  const std::string guard = cfg.header_guard + "_KERNELS_H";
  out << "// Automatically generated by native C++20 SeQuant/Roofline compiler (sequant_smith_opt).\n"
      << "// Queue: " << cfg.queue_name << " (" << rep.lowered_kernels.size()
      << " auto-synthesized direct-access / selective-packing C++11 kernels)\n"
      << "#ifndef " << guard << "\n"
      << "#define " << guard << "\n\n"
      << "#include <algorithm>\n"
      << "#include <array>\n"
      << "#include <cstddef>\n"
      << "#include <memory>\n"
      << "#include <vector>\n"
      << "#include <src/smith/caspt2/smith_opt_runtime.h>\n"
      << "#include <src/util/f77.h>\n\n"
      << "namespace bagel {\n"
      << "namespace SMITH {\n"
      << "namespace auto_rt {\n\n";

  for (const auto& fk : rep.lowered_kernels) {
    const std::string cname = cfg.class_prefix + "_K" + std::to_string(fk.kernel_id);
    const size_t R = fk.out_indices.size();

    out << "// Target: " << fk.out_tensor << "[";
    for (size_t i = 0; i < R; ++i) {
      if (i) out << ",";
      out << fk.out_indices[i];
    }
    out << "] | ops=" << fk.ops.size() << " | replaces tasks {";
    for (size_t i = 0; i < fk.replaced_tids.size(); ++i) {
      if (i) out << ",";
      out << fk.replaced_tids[i];
    }
    out << "} | est " << std::fixed << std::setprecision(2) << fk.cost_before_ms
        << " -> " << fk.cost_after_ms << " ms\n";

    out << "class " << cname << " final : public Task {\n"
        << "  std::shared_ptr<Tensor> out_;\n";
    std::map<std::string, std::string> member_map, view_map;
    for (size_t ii = 0; ii < fk.input_tensors.size(); ++ii) {
      const std::string mvar = "in_" + std::to_string(ii) + "_";
      const std::string vvar = "v_" + std::to_string(ii);
      member_map[fk.input_tensors[ii]] = mvar;
      view_map[fk.input_tensors[ii]] = vvar;
      out << "  std::shared_ptr<const Tensor> " << mvar << "; // " << fk.input_tensors[ii] << "\n";
    }
    out << "  std::array<std::shared_ptr<const IndexRange>, 3> range_;\n"
        << "  double e0_ = 0.0;\n"
        << "  std::shared_ptr<const std::vector<double>> eig_;\n"
        << "  bool diagonal_ = true;\n\n"
        << "  void compute_() override {\n"
        << "    if (!out_->allocated()) out_->allocate();\n";
    for (size_t ii = 0; ii < fk.input_tensors.size(); ++ii) {
      out << "    if (in_" << ii << "_) in_" << ii << "_->init();\n";
    }
    out << "    const auto_rt::AutoTensorMutView out_v(out_.get());\n";
    for (size_t ii = 0; ii < fk.input_tensors.size(); ++ii) {
      out << "    const auto_rt::AutoTensorView v_" << ii << "(in_" << ii << "_.get());\n";
    }

    // Build tile list
    out << "    std::vector<std::array<Index, " << R << ">> tiles;\n";
    {
      std::string ind = "    ";
      for (size_t d = 0; d < R; ++d) {
        out << ind << "for (const auto& idx_" << emitter_detail::sanitize_ident(fk.out_indices[d])
            << " : *range_[" << emitter_detail::space_slot(fk.out_indices[d]) << "]) {\n";
        ind += "  ";
      }
      out << ind << "if (out_->is_local(";
      for (size_t d = 0; d < R; ++d) {
        if (d) out << ", ";
        out << "idx_" << emitter_detail::sanitize_ident(fk.out_indices[d]);
      }
      out << "))\n"
          << ind << "  tiles.push_back(std::array<Index, " << R << ">{{";
      for (size_t d = 0; d < R; ++d) {
        if (d) out << ", ";
        out << "idx_" << emitter_detail::sanitize_ident(fk.out_indices[d]);
      }
      out << "}});\n";
      for (size_t d = 0; d < R; ++d) {
        ind.resize(ind.size() - 2);
        out << ind << "}\n";
      }
    }

    out << "    if (tiles.empty()) return;\n";

    auto emit_tile_ops = [&](const std::string& base_ind, bool allow_k_parallel) {
      const std::string out_sz = emitter_detail::product_sizes(fk.out_indices);
      out << base_ind << "const size_t out_sz = " << out_sz << ";\n"
          << base_ind << "double* obuf = auto_rt::AutoWorkspace::ensure(ws.obuf, out_sz);\n"
          << base_ind << "std::fill_n(obuf, out_sz, 0.0);\n";

      // Group consecutive contraction ops that share identical (diagonal_only, k_idx, b_expr) to pack ws.b1 once!
      size_t oi = 0;
      while (oi < fk.ops.size()) {
        const auto& op0 = fk.ops[oi];
        if (!op0.is_contraction || allow_k_parallel) {
          std::string ind = base_ind + "  ";
          out << base_ind << "{\n";
          if (op0.diagonal_only) {
            out << ind << "if (diagonal_) {\n";
            ind += "  ";
          }
          emitter_detail::emit_op_body(out, ind, op0, "obuf", "out_sz", view_map, allow_k_parallel);
          if (op0.diagonal_only) {
            ind.resize(ind.size() - 2);
            out << ind << "}\n";
          }
          out << base_ind << "}\n";
          ++oi;
          continue;
        }

        // Check if consecutive contraction ops share identical k_idx and b_expr (non-empty k_idx)
        std::vector<std::string> k0, m0, n0;
        detail::collect_free_contracted(op0, k0, m0, n0);
        const std::string bsig0 = emitter_detail::expr_signature(op0.b_expr);
        size_t oj = oi + 1;
        while (oj < fk.ops.size() && !k0.empty()) {
          const auto& opj = fk.ops[oj];
          if (!opj.is_contraction || opj.diagonal_only != op0.diagonal_only) break;
          std::vector<std::string> kj, mj, nj;
          detail::collect_free_contracted(opj, kj, mj, nj);
          if (kj != k0 || emitter_detail::expr_signature(opj.b_expr) != bsig0) break;
          ++oj;
        }

        if (oj - oi >= 2) {
          // Shared B-operand CSE loop across oi .. oj-1!
          std::string ind = base_ind + "  ";
          out << base_ind << "{\n";
          if (op0.diagonal_only) {
            out << ind << "if (diagonal_) {\n";
            ind += "  ";
          }
          for (size_t d = 0; d < k0.size(); ++d) {
            out << ind << "for (const auto& idx_" << emitter_detail::sanitize_ident(k0[d])
                << " : *range_[" << emitter_detail::space_slot(k0[d]) << "]) {\n";
            ind += "  ";
          }
          const std::string sz_n0 = emitter_detail::product_sizes(n0);
          const std::string sz_k0 = emitter_detail::product_sizes(k0);
          auto matB = emitter_detail::emit_operand_prep(
              out, ind, "b_shared", "ws.b1", op0.b_expr, n0, k0, sz_n0, sz_k0, false, view_map);
          for (size_t ok = oi; ok < oj; ++ok) {
            const auto& opk = fk.ops[ok];
            std::vector<std::string> kk, mk, nk;
            detail::collect_free_contracted(opk, kk, mk, nk);
            const std::string sz_mk = emitter_detail::product_sizes(mk);
            out << ind << "{\n";
            auto matA = emitter_detail::emit_operand_prep(
                out, ind + "  ", "a", "ws.b0", opk.a_expr, mk, kk, sz_mk, sz_k0, true, view_map);
            const double alpha_val = opk.scale * matA.folded_scale * matB.folded_scale;
            const int tot_e0 = opk.e0_power + matA.folded_e0 + matB.folded_e0;
            std::ostringstream alpha_s;
            alpha_s << emitter_detail::fmt_double(alpha_val);
            for (int e = 0; e < tot_e0; ++e) alpha_s << " * e0_";
            std::vector<std::string> mn_k = mk;
            mn_k.insert(mn_k.end(), nk.begin(), nk.end());
            const std::string sz_mk_int = "static_cast<int>(" + sz_mk + ")";
            const std::string sz_nk_int = "static_cast<int>(" + sz_n0 + ")";
            const std::string sz_kk_int = "static_cast<int>(" + sz_k0 + ")";
            if (mn_k == opk.out_indices) {
              out << ind << "  dgemm_(" << matA.trans << ", " << matB.trans << ", "
                  << sz_mk_int << ", " << sz_nk_int << ", " << sz_kk_int << ",\n"
                  << ind << "         " << alpha_s.str() << ", " << matA.ptr_var << ", static_cast<int>(" << matA.ld << "), "
                  << matB.ptr_var << ", static_cast<int>(" << matB.ld << "), 1.0, obuf, " << sz_mk_int << ");\n";
            } else {
              out << ind << "  double* cbuf = auto_rt::AutoWorkspace::ensure(ws.b2, " << sz_mk << " * " << sz_n0 << ");\n"
                  << ind << "  dgemm_(" << matA.trans << ", " << matB.trans << ", "
                  << sz_mk_int << ", " << sz_nk_int << ", " << sz_kk_int << ",\n"
                  << ind << "         " << alpha_s.str() << ", " << matA.ptr_var << ", static_cast<int>(" << matA.ld << "), "
                  << matB.ptr_var << ", static_cast<int>(" << matB.ld << "), 0.0, cbuf, " << sz_mk_int << ");\n";
              OperandTerm ct;
              ct.indices = mn_k;
              ct.scale = 1.0;
              emitter_detail::emit_accum_term(out, ind + "  ", ct, opk.out_indices, "cbuf", "obuf", 1.0, 0, false);
            }
            out << ind << "}\n";
          }
          for (size_t d = 0; d < k0.size(); ++d) {
            ind.resize(ind.size() - 2);
            out << ind << "}\n";
          }
          if (op0.diagonal_only) {
            ind.resize(ind.size() - 2);
            out << ind << "}\n";
          }
          out << base_ind << "}\n";
          oi = oj;
        } else {
          std::string ind = base_ind + "  ";
          out << base_ind << "{\n";
          if (op0.diagonal_only) {
            out << ind << "if (diagonal_) {\n";
            ind += "  ";
          }
          emitter_detail::emit_op_body(out, ind, op0, "obuf", "out_sz", view_map, false);
          if (op0.diagonal_only) {
            ind.resize(ind.size() - 2);
            out << ind << "}\n";
          }
          out << base_ind << "}\n";
          ++oi;
        }
      }

      out << base_ind << "out_v.add_block(obuf, " << emitter_detail::hash_key_call(fk.out_indices) << ");\n";
    };

    out << "    if (tiles.size() >= 4) {\n"
        << "      auto_rt::run_parallel_tiles(tiles.size(), [&](size_t ti) {\n"
        << "        auto_rt::AutoWorkspace& ws = auto_rt::thread_workspace();\n";
    for (size_t d = 0; d < R; ++d) {
      out << "        const Index& idx_" << emitter_detail::sanitize_ident(fk.out_indices[d])
          << " = tiles[ti][" << d << "];\n";
    }
    emit_tile_ops("        ", /*allow_k_parallel=*/false);
    out << "      });\n"
        << "    } else {\n"
        << "      auto_rt::AutoWorkspace& ws = auto_rt::thread_workspace();\n"
        << "      for (size_t ti = 0; ti < tiles.size(); ++ti) {\n";
    for (size_t d = 0; d < R; ++d) {
      out << "        const Index& idx_" << emitter_detail::sanitize_ident(fk.out_indices[d])
          << " = tiles[ti][" << d << "];\n";
    }
    emit_tile_ops("        ", /*allow_k_parallel=*/true);
    out << "      }\n"
        << "    }\n"
        << "  }\n\n";

    // Public constructor
    out << " public:\n"
        << "  " << cname << "(std::shared_ptr<Tensor> out,\n";
    for (size_t ii = 0; ii < fk.input_tensors.size(); ++ii) {
      out << "        std::shared_ptr<const Tensor> in_" << ii << ",\n";
    }
    out << "        const std::array<std::shared_ptr<const IndexRange>, 3>& range,\n"
        << "        double e0, std::shared_ptr<const std::vector<double>> eig, bool diagonal)\n"
        << "      : out_(std::move(out)),\n";
    for (size_t ii = 0; ii < fk.input_tensors.size(); ++ii) {
      out << "        in_" << ii << "_(std::move(in_" << ii << ")),\n";
    }
    out << "        range_(range), e0_(e0), eig_(std::move(eig)), diagonal_(diagonal) {}\n"
        << "};\n\n";
  }

  out << "}  // namespace auto_rt\n"
      << "}  // namespace SMITH\n"
      << "}  // namespace bagel\n\n"
      << "#endif  // " << guard << "\n";
}

inline void emit_builder_header(
    const std::string& out_path,
    const QueueEmitConfig& cfg,
    const std::vector<DAGNode>& nodes,
    const CompilerReport& rep) {
  std::ofstream out(out_path);
  if (!out) throw std::runtime_error("Cannot open " + out_path);

  const std::string guard = cfg.header_guard + "_BUILDER_H";
  std::map<int, const DAGNode*> node_by_tid;
  for (const auto& n : nodes) node_by_tid[n.tid] = &n;

  // Map every surviving tensor -> its producers, and identify diagonal-only tensors & used Gammas
  std::set<std::string> surviving_tensors;
  std::set<int> all_gamma_ids;
  std::set<int> eager_gamma_ids;
  std::set<std::string> pinned_tensors;
  std::set<std::string> direct4_private_tensors;

  auto record_tname = [&](const std::string& tn, bool eager_gamma) {
    surviving_tensors.insert(tn);
    if (tn.rfind("Gamma", 0) == 0 && tn.size() > 5 && std::isdigit(static_cast<unsigned char>(tn[5]))) {
      int gid = std::stoi(tn.substr(5));
      all_gamma_ids.insert(gid);
      if (eager_gamma) eager_gamma_ids.insert(gid);
    }
  };

  std::set<std::string> non_d4_refs;
  for (const auto& fk : rep.lowered_kernels) {
    record_tname(fk.out_tensor, true);
    non_d4_refs.insert(fk.out_tensor);
    for (const auto& tn : fk.input_tensors) {
      record_tname(tn, true);
      non_d4_refs.insert(tn);
    }
  }
  auto is_unlowered_lazy_surv = [&](const DAGNode* np) {
    if (np->direct4_pinned) return true;
    if (cfg.ns_name == "CASPT2" && np->is_packed_gamma6 && !np->gamma6_plan.empty()) return true;
    return !np->can_lower || detail::node_max_rank(*np) > FusedDAGCompiler::max_supported_rank;
  };
  for (int tid : rep.surviving_tids) {
    const auto* np = node_by_tid.at(tid);
    const bool is_lazy_gamma = is_unlowered_lazy_surv(np);
    record_tname(np->out_tensor, !is_lazy_gamma);
    for (const auto& tn : np->in_tensors) record_tname(tn, !is_lazy_gamma);
    if (np->direct4_pinned) {
      pinned_tensors.insert(np->out_tensor);
      direct4_private_tensors.insert(np->out_tensor);
    } else {
      non_d4_refs.insert(np->out_tensor);
      for (const auto& tn : np->in_tensors) non_d4_refs.insert(tn);
    }
  }
  for (const auto& tn : non_d4_refs) direct4_private_tensors.erase(tn);

  // Check which surviving I* tensors are written ONLY by diagonal_only producers
  std::map<std::string, bool> tensor_diag_only;
  for (const auto& fk : rep.lowered_kernels) {
    if (fk.out_tensor.empty() || fk.out_tensor[0] != 'I') continue;
    bool all_diag = true;
    for (const auto& op : fk.ops) {
      if (!op.diagonal_only) { all_diag = false; break; }
    }
    if (!tensor_diag_only.count(fk.out_tensor)) tensor_diag_only[fk.out_tensor] = all_diag;
    else tensor_diag_only[fk.out_tensor] = tensor_diag_only[fk.out_tensor] && all_diag;
  }
  for (int tid : rep.surviving_tids) {
    const auto* np = node_by_tid.at(tid);
    if (np->out_tensor.empty() || np->out_tensor[0] != 'I') continue;
    if (!tensor_diag_only.count(np->out_tensor)) tensor_diag_only[np->out_tensor] = np->diagonal_only;
    else tensor_diag_only[np->out_tensor] = tensor_diag_only[np->out_tensor] && np->diagonal_only;
  }

  out << "// Automatically generated DAG queue builder for " << cfg.queue_name << "\n"
      << "#ifndef " << guard << "\n"
      << "#define " << guard << "\n\n"
      << "#include <map>\n"
      << "#include <memory>\n"
      << "#include <set>\n"
      << "#include <string>\n"
      << "#include <vector>\n"
      << "#include <src/smith/caspt2/" << cfg.kernels_header << ">\n\n";

  // Gamma dispatcher macro usable cleanly inside the owner class's method
  const std::string macro_name = "AUTO_GAMMA_RESOLVE_" + cfg.class_prefix;
  out << "#define " << macro_name << "(GID, CALL_MACRO) \\\n"
      << "  [&](int auto_gid_) -> std::shared_ptr<bagel::SMITH::Tensor_<double>> { \\\n"
      << "    switch (auto_gid_) { \\\n";
  for (int gid : all_gamma_ids) {
    out << "      case " << gid << ": return CALL_MACRO(" << gid << "); \\\n";
  }
  out << "      default: return nullptr; \\\n"
      << "    } \\\n"
      << "  }(GID)\n\n";

  out << "namespace bagel {\n"
      << "namespace SMITH {\n"
      << "namespace " << cfg.ns_name << " {\n\n";

  const std::string fn_name = "build_auto_" + cfg.class_prefix;
  out << "template <class GetGammaFn";
  if (cfg.ns_name == "CASPT2") out << ", class GetGammaRawFn, class CachePtr";
  out << ">\n"
      << "inline std::shared_ptr<Queue> " << fn_name << "(\n"
      << "    const bool reset,\n"
      << "    const bool diagonal,\n"
      << "    const double e0,\n"
      << "    const std::shared_ptr<const std::vector<double>>& eig,\n"
      << "    const std::array<std::shared_ptr<const IndexRange>, 3>& pindex,\n"
      << "    const std::map<std::string, std::shared_ptr<Tensor>>& ext_tensors,\n"
      << "    GetGammaFn&& get_gamma";
  if (cfg.ns_name == "CASPT2") out << ",\n    GetGammaRawFn get_gamma_raw,\n    CachePtr* cache";
  if (cfg.ns_name == "MSCASPT2") {
    out << ",\n    const std::shared_ptr<const Tensor>& rdm1 = nullptr,\n"
        << "    const std::shared_ptr<const Tensor>& rdm2 = nullptr,\n"
        << "    const std::shared_ptr<const Tensor>& rdm3 = nullptr,\n"
        << "    const std::shared_ptr<RDM<3>>& weight = nullptr";
  }
  out << ") {\n";

  out << "  auto q = std::make_shared<Queue>();\n"
      << "  std::map<std::string, std::shared_ptr<Tensor>> ts = ext_tensors;\n"
      << "  auto get_t = [&](const std::string& nm) -> std::shared_ptr<Tensor> {\n"
      << "    auto it = ts.find(nm);\n"
      << "    return it != ts.end() ? it->second : nullptr;\n"
      << "  };\n";

  // Resolve surviving non-lazy Gamma tensors once per queue build
  for (int gid : eager_gamma_ids) {
    out << "  ts[\"Gamma" << gid << "\"] = get_gamma(" << gid << ");\n";
  }

  // Allocate surviving intermediate I* tensors (with diagonal_only guard if applicable)
  for (const auto& tname : surviving_tensors) {
    if (tname.empty() || tname[0] != 'I') continue;
    if (direct4_private_tensors.count(tname)) continue;
    auto rit = cfg.tensor_ranges.find(tname);
    if (rit == cfg.tensor_ranges.end()) continue;
    const auto& rlist = rit->second;
    const bool is_diag = tensor_diag_only.count(tname) && tensor_diag_only.at(tname);
    std::string ind = "  ";
    if (is_diag) {
      out << "  if (diagonal) {\n";
      ind = "    ";
    }
    out << ind << "ts[\"" << tname << "\"] = std::make_shared<Tensor>(std::vector<IndexRange>{";
    for (size_t i = 0; i < rlist.size(); ++i) {
      if (i) out << ", ";
      out << "*pindex[" << emitter_detail::space_slot(rlist[i]) << "]";
    }
    out << "});\n";
    if (is_diag) out << "  }\n";
  }

  // Create reset task
  out << "  auto reset_vec = std::vector<std::shared_ptr<Tensor>>{";
  for (size_t i = 0; i < cfg.reset_tensors.size(); ++i) {
    if (i) out << ", ";
    out << "get_t(\"" << cfg.reset_tensors[i] << "\")";
  }
  out << "};\n"
      << "  auto task_reset = std::make_shared<Task" << cfg.reset_tid << ">(reset_vec, reset);\n"
      << "  q->add_task(task_reset);\n\n";

  // Map each tensor name -> list of task variable names producing it (for add_dep wiring)
  out << "  std::map<std::string, std::vector<std::shared_ptr<Task>>> prod_tasks;\n"
      << "  auto wire_deps = [&](const std::shared_ptr<Task>& consumer, const std::vector<std::string>& read_names) {\n"
      << "    std::set<const Task*> seen;\n"
      << "    seen.insert(task_reset.get());\n"
      << "    consumer->add_dep(task_reset);\n"
      << "    for (const auto& nm : read_names) {\n"
      << "      auto pit = prod_tasks.find(nm);\n"
      << "      if (pit == prod_tasks.end()) continue;\n"
      << "      for (const auto& pt : pit->second) {\n"
      << "        if (pt && seen.insert(pt.get()).second) consumer->add_dep(pt);\n"
      << "      }\n"
      << "    }\n"
      << "  };\n\n";

  // Track kernel / task dependency nodes to add to q after producer wiring
  struct PendingDep {
    std::string var;
    std::vector<std::string> reads;
    std::string guard_expr;
  };
  std::vector<PendingDep> pending;

  // Instantiate all AutoFusedKernels
  for (const auto& fk : rep.lowered_kernels) {
    const std::string kvar = "ak_" + std::to_string(fk.kernel_id);
    const std::string cname = "auto_rt::" + cfg.class_prefix + "_K" + std::to_string(fk.kernel_id);
    const bool diag_out_tensor = tensor_diag_only.count(fk.out_tensor) && tensor_diag_only.at(fk.out_tensor);
    std::string ind = "  ";
    if (diag_out_tensor) {
      out << "  std::shared_ptr<Task> " << kvar << ";\n"
          << "  if (diagonal) {\n";
      ind = "    ";
    } else {
      out << "  ";
    }
    out << (diag_out_tensor ? "" : "auto ") << kvar << " = std::make_shared<" << cname << ">(\n"
        << ind << "  get_t(\"" << fk.out_tensor << "\"),\n";
    for (const auto& in_t : fk.input_tensors) {
      out << ind << "  get_t(\"" << in_t << "\"),\n";
    }
    out << ind << "  pindex, e0, eig, diagonal);\n"
        << ind << "prod_tasks[\"" << fk.out_tensor << "\"].push_back(" << kvar << ");\n";
    if (diag_out_tensor) out << "  }\n";
    pending.push_back(PendingDep{kvar, fk.input_tensors, diag_out_tensor ? "diagonal" : ""});
  }

  // Handle surviving unlowered / pinned tasks (e.g. direct4 pinned, CASPT2 gamma6, deciq scalar tasks)
  bool emitted_direct4_block = false;
  for (int tid : rep.surviving_tids) {
    const auto* np = node_by_tid.at(tid);
    if (np->direct4_pinned) {
      if (!emitted_direct4_block) {
        emitted_direct4_block = true;
        out << "\n  // Preserved direct4 weight / else branch for I15, I16, I175\n"
            << "  if (weight) {\n"
            << "    const std::vector<IndexRange> d4_idx(6, *pindex[1]);\n"
            << "    auto I16_d = std::make_shared<Tensor>(d4_idx);\n"
            << "    auto I175_d = std::make_shared<Tensor>(d4_idx);\n"
            << "    auto t72_w = std::make_shared<Task72>(std::vector<std::shared_ptr<Tensor>>{I16_d, get_t(\"t2\"), get_t(\"l2\")}, pindex);\n"
            << "    auto t74_w = std::make_shared<Task74>(std::vector<std::shared_ptr<Tensor>>{I175_d, get_t(\"t2\"), get_t(\"l2\")}, pindex);\n"
            << "    auto wick = std::make_shared<density_four::ContractDensity>(get_t(\"I15\"), I16_d, I175_d, rdm1, rdm2, rdm3, weight);\n"
            << "    wick->add_dep(t72_w); wick->add_dep(t74_w);\n"
            << "    t72_w->add_dep(task_reset); t74_w->add_dep(task_reset); wick->add_dep(task_reset);\n"
            << "    q->add_task(t72_w); q->add_task(t74_w); q->add_task(wick);\n"
            << "    prod_tasks[\"I15\"].push_back(wick);\n"
            << "  } else {\n"
            << "    const std::vector<IndexRange> d4_idx(6, *pindex[1]);\n"
            << "    auto I16_d = std::make_shared<Tensor>(d4_idx);\n"
            << "    auto I175_d = std::make_shared<Tensor>(d4_idx);\n"
            << "    auto t71 = std::make_shared<Task71>(std::vector<std::shared_ptr<Tensor>>{get_t(\"I15\"), get_gamma(5), I16_d}, pindex);\n"
            << "    auto t72 = std::make_shared<Task72>(std::vector<std::shared_ptr<Tensor>>{I16_d, get_t(\"t2\"), get_t(\"l2\")}, pindex);\n"
            << "    auto t73 = std::make_shared<Task73>(std::vector<std::shared_ptr<Tensor>>{get_t(\"I15\"), get_gamma(58), I175_d}, pindex);\n"
            << "    auto t74 = std::make_shared<Task74>(std::vector<std::shared_ptr<Tensor>>{I175_d, get_t(\"t2\"), get_t(\"l2\")}, pindex);\n"
            << "    t71->add_dep(t72); t73->add_dep(t74);\n"
            << "    t71->add_dep(task_reset); t72->add_dep(task_reset); t73->add_dep(task_reset); t74->add_dep(task_reset);\n"
            << "    q->add_task(t71); q->add_task(t72); q->add_task(t73); q->add_task(t74);\n"
            << "    prod_tasks[\"I15\"].push_back(t71); prod_tasks[\"I15\"].push_back(t73);\n"
            << "  }\n";
      }
      continue;
    }

    const std::string tvar = "sk_" + std::to_string(tid);
    const std::string g_expr = np->diagonal_only ? "diagonal" : "";
    std::string ind = "  ";
    if (!g_expr.empty()) {
      out << "  std::shared_ptr<Task> " << tvar << ";\n"
          << "  if (" << g_expr << ") {\n";
      ind = "    ";
    } else {
      out << "  ";
    }

    if (np->is_packed_gamma6 && !np->gamma6_plan.empty() && cfg.ns_name == "CASPT2") {
      // in_tensors[0] = GammaXX, in_tensors[1] = rhs (e.g. t2)
      const int gid = std::stoi(np->in_tensors[0].substr(5));
      out << (g_expr.empty() ? "auto " : "  ") << tvar << " = make_residual_gamma_task<Task" << tid << ">("
          << "cache, get_t(\"" << np->out_tensor << "\"), "
          << "[get_gamma_raw]() { return get_gamma_raw(" << gid << "); }, "
          << "get_t(\"" << np->in_tensors[1] << "\"), pindex, " << np->gamma6_plan << ");\n";
    } else {
      out << (g_expr.empty() ? "auto " : "  ") << tvar << " = std::make_shared<Task" << tid
          << ">(std::vector<std::shared_ptr<Tensor>>{get_t(\"" << np->out_tensor << "\")";
      for (const auto& tn : np->in_tensors) {
        if (tn.rfind("Gamma", 0) == 0 && tn.size() > 5 && std::isdigit(static_cast<unsigned char>(tn[5]))) {
          const int gid = std::stoi(tn.substr(5));
          if (!eager_gamma_ids.count(gid)) {
            out << ", get_gamma(" << gid << ")";
            continue;
          }
        }
        out << ", get_t(\"" << tn << "\")";
      }
      out << "}, pindex";
      if (np->has_e0) out << ", e0";
      out << ");\n";
    }
    out << ind << "prod_tasks[\"" << np->out_tensor << "\"].push_back(" << tvar << ");\n";
    if (!g_expr.empty()) out << "  }\n";

    std::vector<std::string> rds = np->in_tensors;
    pending.push_back(PendingDep{tvar, rds, g_expr});
  }

  out << "\n  // Wire exact dataflow dependencies and enqueue all tasks\n";
  for (const auto& pd : pending) {
    if (!pd.guard_expr.empty()) {
      out << "  if (" << pd.var << ") { wire_deps(" << pd.var << ", {";
    } else {
      out << "  wire_deps(" << pd.var << ", {";
    }
    for (size_t i = 0; i < pd.reads.size(); ++i) {
      if (i) out << ", ";
      out << "\"" << pd.reads[i] << "\"";
    }
    if (!pd.guard_expr.empty()) {
      out << "}); q->add_task(" << pd.var << "); }\n";
    } else {
      out << "});\n  q->add_task(" << pd.var << ");\n";
    }
  }

  out << "  return q;\n"
      << "}\n\n"
      << "}  // namespace " << cfg.ns_name << "\n"
      << "}  // namespace SMITH\n"
      << "}  // namespace bagel\n\n"
      << "#endif  // " << guard << "\n";
}

}  // namespace smith_opt

#endif  // SMITH_OPT_KERNEL_EMITTER_HPP
