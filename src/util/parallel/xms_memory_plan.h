// Dimension-only model for real, singlet SS-SR XMS-CASPT2.
// Deliberately independent of BAGEL, BLAS and the machine running the planner.
// No allocation below scales with the number of elements of a scientific array.
#ifndef BAGEL_UTIL_PARALLEL_XMS_MEMORY_PLAN_H
#define BAGEL_UTIL_PARALLEL_XMS_MEMORY_PLAN_H

#include <src/grad/z_memory_plan.h>

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <locale>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace bagel {
namespace xms_memory {

using Count = std::uint64_t;
using Sizes = std::map<std::string, Count>;

struct Dimensions {
  Count n = 0, m = 0, q = 0, closed = 0, frozen = 0, a = 0, e = 0;
  Count states = 0, targets = 0, threads = 0;
  bool native_csf = false;
  Count ci_size = 0;  // observed CI rows per state, zero before table loading
  Count ao_shells = 0, aux_shells = 0;
  Count df_pair_tile = 2048, davidson_subspace = 10;
  Count packed_limit = 16384ull * 1024 * 1024;  // upper bound in CASSecond auto mode
  Count explicit_rdm4 = 0;  // full fourth-order densities per bra
  bool full_rdm4f = false;
  Count ao_width = 0, factor_cache = 0, response_group = 0;
  Count z_columns = z_memory::default_columns, z_targets = z_memory::max_block_rhs, lambda_rhs = 4;
  Count canonical_tile = 0;
  bool direct = false, stream_grad = false, aibj_stream = false;
  Count cimaxchunk = 317520001;  // SMITH row workspace in FP64 elements
  bool rdm_batch = true, check_rdm4f = false, factored_ci = true;
};

struct Stage {
  std::string name, mode = "refused", reason;
  bool feasible = false;
  Count live_bytes = 0, minimum_bytes = 0, moved_bytes = 0;
  Count rhs = 0, teams = 0, inner = 0, waves = 0, passes = 0;
  Count extent = 0, tile = 0, tail = 0, columns = 0;
  Count candidates = 0, over_budget = 0, wave_rejections = 0;
  Sizes objects;
};

struct Plan {
  Dimensions dims;
  Count allowance = 0, peak_bytes = 0;
  bool feasible = true, model_tiles = false;
  std::string peak_stage, reason;
  Sizes sizes;
  std::vector<Stage> stages;
};

namespace sizing {

constexpr Count lp64 = 2147483647;
constexpr Count mib = 1024 * 1024;

inline Count sum(std::initializer_list<Count> terms) {
  Count value = 0;
  for (Count t : terms) {
    if (t > std::numeric_limits<Count>::max() - value)
      throw std::overflow_error("XMS memory size sum exceeds uint64_t");
    value += t;
  }
  return value;
}

inline Count product(std::initializer_list<Count> factors) {
  Count value = 1;
  for (Count f : factors) {
    if (f && value > std::numeric_limits<Count>::max() / f)
      throw std::overflow_error("XMS memory size product exceeds uint64_t");
    value *= f;
  }
  return value;
}

inline Count fp64(std::initializer_list<Count> shape) {
  return product({8, product(shape)});
}

inline Count ceil_div(Count n, Count d) {
  return n / d + (n % d != 0);
}

inline Count choose(Count n, Count k) {
  if (k > n) return 0;
  k = std::min(k, n-k);
  Count value = 1;
  for (Count i = 1; i <= k; ++i) {
    const Count factor = n-k+i;
    // Divide out the exact denominator before checking the product.
    Count a = factor, b = i;
    while (b) {
      const Count r = a % b;
      a = b;
      b = r;
    }
    value = product({value / (i/a), factor/a});
  }
  return value;
}

inline Count triangular(Count n) { return choose(sum({n, 1}), 2); }

} // namespace sizing

// Logical sizes are independent of the storage schedule. Related entries
// (e.g. v2, aibj, v2_other) are alternatives or views and cannot be summed.
inline Sizes logical_sizes(const Dimensions& d) {
  using namespace sizing;
  if ((!d.ao_shells != !d.aux_shells) || d.ao_shells > d.n || d.aux_shells > d.q)
    throw std::invalid_argument("provide both shell counts, each at most its basis function count");
  if (!d.cimaxchunk || d.cimaxchunk > lp64)
    throw std::invalid_argument("cimaxchunk must be in [1,2147483647] doubles");
  if (std::max({d.n,d.q,d.states,d.threads,d.df_pair_tile,d.davidson_subspace}) > lp64)
    throw std::invalid_argument("XMS base dimensions and thread counts must fit LP64 BLAS");
  if (!d.n || !d.q || d.m > d.n || d.closed >= d.m || d.a >= d.m-d.closed ||
      d.frozen > d.closed || !d.a || !d.e || d.e%2 || d.e/2 > d.a ||
      !d.states || !d.threads || !d.df_pair_tile || !d.davidson_subspace)
    throw std::invalid_argument("invalid XMS singlet dimensions: require positive n,q,a,even e,states,threads; "
                                "e/2 <= a, frozen <= closed, closed+a < m <= n");

  const Count n = d.n, q = d.q, a = d.a, i = d.e/2, N = d.states;
  const Count o = d.closed+a, c = d.closed-d.frozen, v = d.m-o;
  const Count h = product({c+a,v+a}), p = product({a,a}), p2 = product({p,p}), p3 = product({p2,p});
  const Count strings = choose(a,i), det = product({strings,strings});
  const Count csf = det - product({choose(a,i-1),choose(a,i+1)});
  const Count rows = d.ci_size ? d.ci_size : (d.native_csf ? csf : det);
  const Count z = sum({product({d.m,d.m}), product({N,rows})});
  const Count pairs = triangular(p), triples = choose(sum({p,2}),3);
  const Count fixed = sum({product({N,sum({p,1})}), product({2,p}), product({2,N}), 1});
  const Count chunk = sum({product({rows,fixed}), pairs});
  // Keep the old full-row requirement for reporting. The executable CSF
  // row path has a different intercept and slope in the slab width.
  const Count ns = std::max<Count>(2,N);
  const Count ci_fixed = sum({product({sum({product({4,ns}),3}),rows}),p2});
  const Count ci_row = sum({pairs,product({ns,p+1}),p});
  const Count rdm_fixed = product({3,rows}), rdm_row = sum({pairs,p,p});
  const Count v2 = fp64({h,h}), aibj = fp64({c,v,c,v});
  const Count non_aibj = fp64({sum({
      product({a,c,v,v}), product({a,c,c,v}), product({a,a,v,v}),
      product({a,a,c,c}), product({2,a,a,c,v}), product({a,a,a,v}), product({a,a,a,c})})});
  const Count B_cv = fp64({q,c,v});
  const Count one_d3 = sum({1,p,p2,p3});
  const Count shell_table = d.ao_shells && d.aux_shells
      ? sum({fp64({3,triangular(d.ao_shells),d.aux_shells}), fp64({2,triangular(d.aux_shells)}),
             fp64({2,d.ao_shells,d.ao_shells})}) : 0;
  // DFIntTask<...,1> on the LP64 release ABI: five two-pointer shared_ptrs
  // plus three 32-bit offsets and alignment padding. The task queue reserves
  // the square but touches only the triangular half for the real operator.
  constexpr Count task_bytes = 96;
  // OrthogonalResidualContext::estimate_workspace_bytes, separating setup.
  const Count work = sum({fp64({5,p,c,c}), fp64({12,p,c,v}), fp64({7,p,a,v}),
                          fp64({4,p,a,c}), fp64({2,a,c,v,c})});
  return {
    {"o",o}, {"c",c}, {"v",v}, {"h",h}, {"p",p}, {"pairs",pairs}, {"triples",triples},
    {"shell_table",shell_table},
    {"shell_pairs",fp64({2,sum({triangular(d.ao_shells),triangular(d.aux_shells)})})},
    {"ao_task_capacity",product({task_bytes,d.ao_shells,d.ao_shells,d.aux_shells})},
    {"ao_task_constructed",product({task_bytes,triangular(d.ao_shells),d.aux_shells})},
    {"det_rows",det}, {"csf_rows",csf}, {"rows",rows}, {"z_length",z},
    {"ci_fixed",fixed}, {"ci_min_doubles",chunk}, {"ci_min",fp64({chunk})},
    {"ci_row_fixed",ci_fixed}, {"ci_per_row",ci_row}, {"ci_row_min_doubles",sum({ci_fixed,ci_row})},
    {"rdm_row_fixed",rdm_fixed}, {"rdm_per_row",rdm_row}, {"rdm_row_min_doubles",sum({rdm_fixed,rdm_row})},
    {"ci_weight_workspace",fp64({sum({ns,ns,8}),p3})},
    {"rdm_pair_workspace",fp64({sum({triples,triples,p3,p3,product({4,p2}),p,p})})},
    {"z_min_basis",fp64({4,z})}, {"ao_df",fp64({q,n,n})}, {"ao_packed",fp64({q,triangular(n)})},
    {"qrs",fp64({q,n,n})}, {"qri",fp64({q,n,o})}, {"qq",fp64({q,q})},
    {"v2",v2}, {"aibj",aibj}, {"v2_other",v2-aibj}, {"non_aibj",non_aibj},
    {"B",fp64({q,h})}, {"B_cv",B_cv},
    {"a1_setup",fp64({2,p3})}, {"a1_rhs",work},
    {"rdm12",fp64({N,N,sum({p,p2})})}, {"rdm_expanded",fp64({N,sum({N,1}),p3})},
    {"rdm_packed",fp64({sum({triangular(N),N}),triples})},
    {"rdm4_diag",fp64({N,p2,p2})}, {"dshift123",fp64({N,sum({p,p2,p3})})},
    {"cdf",fp64({N,rows,sum({1,p,p})})}, {"ci_capture",fp64({3,N,triples})},
    {"ci_factored",fp64({N,sum({one_d3,one_d3,p3})})},
    {"ci_pairs",fp64({N,N,sum({one_d3,p3})})}
  };
}

namespace sizing {

// Bounded search even when a trial dimension is very large. Include all small
// widths, the full extent (where legal), and successive bisections down to 1.
inline std::vector<Count> widths(Count limit) {
  std::vector<Count> result;
  while (limit) {
    result.push_back(limit);
    limit = limit <= 8 ? limit-1 : ceil_div(limit,2);
  }
  return result;
}

struct Shape {
  Count extent, tile, rhs = 1, teams = 1, columns = 0;
};

// A candidate is a simultaneous set. The cap here is for the complete set,
// before allocating any of its objects. Pass an already reconciled allowance.
class Search {
  Plan& plan_;
  Stage best_;
  const char* lp64_error_;
  std::string constraint_;
  using Score = std::tuple<Count,Count,Count,Count,Count,Count>;
  Score score_{};

 public:
  Search(Plan& output, const char* name, const char* lp64_error = nullptr)
    : plan_(output), lp64_error_(lp64_error) {
    best_.name = name;
  }

  void forbid(std::string reason) { constraint_ = std::move(reason); }

  void consider(Sizes objects, Shape x, Count passes, Count moved_bytes, bool by_state = false) {
    const auto& d = plan_.dims;
    const Count inner = d.threads / x.teams;
    const Count waves = by_state ? ceil_div(d.states,x.teams) : 1;
    Count live = 0;
    for (const auto& obj : objects) live = sum({live,obj.second});
    ++best_.candidates;
    if (!best_.minimum_bytes || live < best_.minimum_bytes) best_.minimum_bytes = live;
    if (lp64_error_ || !constraint_.empty()) return;
    if (live > plan_.allowance) {
      ++best_.over_budget;
      return;
    }
    // Lambda candidates visit B=1 first. Never trade its best feasible state
    // waves or inner width for target batching (CASPT2.cc wave guard).
    if (best_.name == "lambda" && x.rhs > 1 && best_.feasible &&
        (waves > best_.waves || (waves == best_.waves && inner < best_.inner))) {
      ++best_.wave_rejections;
      return;
    }
    // Minimize state waves, then prefer the larger inner team. Within that
    // topology compare replays, panel launches, traffic and live storage.
    const Score score(waves, d.threads-inner, passes, ceil_div(x.extent,x.tile), moved_bytes, live);
    if (best_.feasible && score >= score_) return;
    score_ = score;
    best_.feasible = true;
    best_.mode = plan_.model_tiles ? "projected" : "resident";
    best_.objects = std::move(objects);
    best_.live_bytes = live;
    best_.moved_bytes = moved_bytes;
    best_.rhs = x.rhs;
    best_.teams = x.teams;
    best_.inner = inner;
    best_.waves = waves;
    best_.passes = passes;
    best_.extent = x.extent;
    best_.tile = x.tile;
    best_.tail = (x.extent-1) % x.tile + 1;
    best_.columns = x.columns;
  }

  void finish() {
    if (!best_.feasible) {
      best_.reason = lp64_error_ ? std::string("LP64 extent: ") + lp64_error_ :
          !constraint_.empty() ? constraint_ : "no fitting live set among " + std::to_string(best_.candidates) + " candidates";
      best_.reason += ", minimum_bytes=" + std::to_string(best_.minimum_bytes)
                    + ", allowance=" + std::to_string(plan_.allowance);
      if (plan_.feasible) plan_.reason = best_.name + ": " + best_.reason;
      plan_.feasible = false;
    } else {
      best_.reason = "best fitting waves, inner threads, passes, panels, traffic, live bytes (in order)";
      if (best_.live_bytes > plan_.peak_bytes) {
        plan_.peak_bytes = best_.live_bytes;
        plan_.peak_stage = best_.name;
      }
    }
    plan_.stages.push_back(std::move(best_));
  }
};

} // namespace sizing

// The resident estimate includes executable CSF panels. The optional tiled
// estimate is a set of independent design bounds for future kernels. In
// particular it assumes replayable panels, direct4 and Schur eligibility.
// Neither path dispatches kernels or treats a projected fit as a reservation.
inline Plan plan(const Dimensions& d, Count allowance, bool model_tiles = false) {
  using namespace sizing;
  Plan out;
  out.dims = d;
  out.allowance = allowance;
  out.model_tiles = model_tiles;
  out.sizes = logical_sizes(d);
  const Sizes& s = out.sizes;
  const Count N = d.states, K = d.targets, n = d.n, q = d.q, m = d.m;
  const Count o = s.at("o"), h = s.at("h"), rows = s.at("rows"), p = s.at("p");
  const Count z = s.at("z_length"), nd = fp64({N,rows}), mm = fp64({m,m});
  const Count qq = s.at("qq"), half = s.at("qri");
  const auto teams = widths(std::min({d.threads,N,lp64}));
  auto tiles = [&](Count extent) {
    return model_tiles ? widths(std::min(extent,lp64)) : std::vector<Count>{extent};
  };

  Sizes common{{"metric",qq}, {"coeff",fp64({n,m})}, {"reference_ci",nd}};
  if (!model_tiles && !d.ao_width) common["ao_df"] = s.at("ao_df");
  if (!model_tiles && d.ao_width) {
    Search ao(out,"ao", (q > lp64/n || d.ao_width > lp64/n) ? "AO strip stride" : nullptr);
    const Count panel = fp64({q,n,d.ao_width});
    Sizes objects{{"metric_and_eigensolver",product({5,qq})},{"raw_and_white",product({2,panel})}};
    ao.consider(std::move(objects),{n,d.ao_width},1,s.at("ao_df"));
    ao.finish();
    common["raw_panel"] = panel;
  } else {
    Search ao(out,"ao");
    const Count pairs = triangular(n);
    const auto blocks = model_tiles ? tiles(pairs) : std::vector<Count>{std::min(d.df_pair_tile,pairs)};
    for (Count t : blocks) {
      Sizes objects = common;
      if (model_tiles) {
        objects["raw_white_pingpong"] = fp64({2,2,q,t});
      } else {
        // compute_3index releases its task queue before metric and reference
        // construction. Compare the simultaneous sets, both including ao_df.
        // CASSecond skips packing above its own cap, even if the node has
        // plenty of RAM. Within the cap, include the possible packed copy.
        const bool pack = s.at("ao_packed") <= d.packed_limit;
        const Count panel = pack ? fp64({q,d.df_pair_tile}) : 0;
        const Count later = sum({qq,fp64({n,m}),nd,pack ? s.at("ao_packed") : 0,panel});
        if (s.at("ao_task_capacity") > later) {
          objects = {{"ao_df",s.at("ao_df")},{"ao_task_capacity",s.at("ao_task_capacity")}};
        } else if (pack) {
          objects["packed_whitened_df"] = s.at("ao_packed");
          objects["raw_panel"] = panel;
        }
      }
      const Count packed = !model_tiles && s.at("ao_packed") <= d.packed_limit ? s.at("ao_packed") : 0;
      ao.consider(std::move(objects),{pairs,t},1,sum({s.at("ao_df"),packed}));
    }
    ao.finish();
  }

  // K2ext allocates v2 before transforming the factors. Its ext tensor
  // is released before constructing RDMs and iterative vectors.
  // In Zero-aibj mode (d.aibj_stream), K2ext retains compact B_cv and only
  // the 7 non-aibj sectors v2_other (or factor_cache under direct_df).
  const bool zero_aibj = !model_tiles && d.aibj_stream;
  if (zero_aibj) {
    common["B_cv"] = s.at("B_cv");
    if (!d.direct) common["v2_other"] = s.at("v2_other");
    else common["factor_cache"] = std::min(s.at("B"),d.factor_cache);
  } else {
    if (!model_tiles && !d.direct) common["v2"] = s.at("v2");
    if (!model_tiles && d.direct) common["factor_cache"] = std::min(s.at("B"),d.factor_cache);
  }
  {
    Search mo(out,"mo", !model_tiles && h > lp64 ? "MO pair dimension" : nullptr);
    for (Count t : tiles(h)) {
      Sizes objects = common;
      if (model_tiles) {
        objects["B_pingpong"] = fp64({2,2,q,t});
        objects["V_and_transpose"] = fp64({2,t,t});
      } else if (zero_aibj) {
        // Chunked closed-slab K2ext transform (capped at 512 MiB).
        objects["transform_and_copy"] = std::min<Count>(product({2,half}), 512 * mib);
      } else {
        if (!d.direct) objects["B"] = s.at("B");
        objects["transform_and_copy"] = product({2,half});
      }
      const Count mo_traffic = zero_aibj
          ? sum({s.at("v2_other"), s.at("B_cv")})
          : sum({s.at("v2"), product({s.at("B"), ceil_div(h,t)})});
      mo.consider(std::move(objects),{h,t},1,mo_traffic);
    }
    mo.finish();
  }

  common["rdm12"] = s.at("rdm12");
  common["rdm34f"] = model_tiles ? s.at("rdm_packed") :
      (d.native_csf && !d.full_rdm4f ? s.at("rdm_expanded") : fp64({2,N,N,p,p,p}));
  if (!model_tiles && d.explicit_rdm4)
    common["rdm4"] = product({d.explicit_rdm4,s.at("rdm4_diag")});
  // A refused one-row candidate is still reported as the minimum live
  // set for diagnostics. It can never become an executable schedule.
  auto row_tiles = [&](Search& search, const char* stage, Count fixed, Count per, Count cap) {
    const Count minimum = sum({fixed,per});
    if (minimum > cap) {
      search.forbid(std::string(stage) + " CSF minimum row workspace requires " +
                    std::to_string(minimum) + " doubles, available " + std::to_string(cap));
      return std::vector<Count>{1};
    }
    return widths(std::min({rows,lp64,(cap-fixed)/per}));
  };
  const bool native_batch = d.native_csf && d.rdm_batch;
  const bool row_rdm = !model_tiles && native_batch &&
      s.at("cdf") > std::min(fp64({d.cimaxchunk}),512*mib);
  {
    Search rdm(out,"rdm", !model_tiles && (rows > lp64 || (native_batch && s.at("pairs") > lp64))
                           ? "RDM rows or pair columns" : nullptr);
    const auto blocks = row_rdm ?
        row_tiles(rdm,"RDM",s.at("rdm_row_fixed"),s.at("rdm_per_row"),
                  std::min<Count>(d.cimaxchunk,192*mib/8)) : tiles(rows);
    if (row_rdm && (d.explicit_rdm4 || d.check_rdm4f))
      rdm.forbid("CSF RDM cache exceeds budget for explicit rank-four or full-Gram check");
    for (Count t : blocks) {
      Sizes objects = common;
      if (row_rdm) {
        objects["rdm_row_workspace"] = fp64({sum({s.at("rdm_row_fixed"),product({t,s.at("rdm_per_row")})})});
        objects["rdm_pair_workspace"] = s.at("rdm_pair_workspace");
      } else {
        if (native_batch) objects["cdf"] = fp64({N,t,sum({1,p,p})});
        objects["rdm_copy_and_adjoint"] = fp64({2,p,p,p});
      }
      if (objects.count("rdm4")) objects["rdm4_workspace"] = fp64({p,p,p,p});
      rdm.consider(std::move(objects),{rows,t},1,sum({s.at("cdf"),common.at("rdm34f")}));
    }
    rdm.finish();
  }
  if (!model_tiles && K && native_batch && !row_rdm)
    common["retained_cdf"] = s.at("cdf");

  // Use unreduced sector sizes before denominator rank information exists,
  // except when Zero-aibj streaming is active (aibj is never materialized).
  const Count vector_bytes = zero_aibj ? s.at("non_aibj") : (model_tiles ? s.at("v2_other") : s.at("v2"));
  common["T"] = product({N,vector_bytes});
  const auto panel_tiles = tiles(h);
  auto panel_work = [&](Sizes& objects, Count t, Count workers) {
    if (!model_tiles) return;
    objects["B_panels"] = fp64({workers,2,q,t});
    objects["integral_and_recovery"] = fp64({workers,2,t,t});
  };
  for (bool lambda : {false,true}) {
    if (lambda && !K) break;
    Search solver(out,lambda ? "lambda" : "pt2");
    const Count max_rhs = lambda ? std::min({K,d.lambda_rhs,Count(4)}) : 1;
    for (Count b = 1; b <= max_rhs; ++b) {
      const Count base_sub = std::max<Count>(d.davidson_subspace,2*b+6);
      std::vector<Count> subs{base_sub};
      if (zero_aibj) {
        for (Count cand_sub : {Count(4), Count(3), Count(2)})
          if (cand_sub < base_sub) subs.push_back(cand_sub);
      }
      const Count result_width = d.canonical_tile ? std::min(b,d.canonical_tile) : b;
      const Count passes = lambda ? sum({ceil_div(K,result_width),d.canonical_tile ? ceil_div(N,b) : 0}) : 1;
      for (Count sub : subs) for (Count w : teams) for (Count t : panel_tiles) {
        Sizes objects = common;
        if (lambda) {
          objects["lambda"] = product({result_width,N,vector_bytes});
          if (d.canonical_tile) objects["lambda_directions"] = product({N,N,vector_bytes});
        }
        objects["solver_vectors"] = zero_aibj
            ? product({w,sum({b,sub,sub}),vector_bytes})
            : product({w,sum({2*b+2,sub,sub}),vector_bytes});
        objects["residual_setup"] = product({w,s.at("a1_setup")});
        objects["residual_work"] = product({w,lambda ? b+1 : 1,s.at("a1_rhs")});
        if (zero_aibj)
          objects["aibj_tile_scratch"] = std::min<Count>(fp64({d.threads,4,24,24,s.at("c"),s.at("c")}), 256 * mib);
        panel_work(objects,t,w);
        solver.consider(std::move(objects),{h,t,b,w,sub},passes,
                        product({passes,N,vector_bytes}),true);
      }
    }
    solver.finish();
  }
  if (!K) return out;

  // A job count is the length of the request list. Never infer it from N
  // or assume that repeated/reversed requests can share a solution.
  const auto groups = tiles(d.response_group ? std::min(K,d.response_group) : K);
  const bool row_ci = !model_tiles && d.native_csf &&
      (s.at("ci_min_doubles") > d.cimaxchunk || s.at("cdf") > 512*mib);
  const Count capture = d.native_csf && !row_ci ? s.at("ci_capture") : 0;
  const Count weights = !model_tiles && (N < 2 || !d.factored_ci)
                      ? s.at("ci_pairs") : s.at("ci_factored");
  {
    const bool large_ci = s.at("pairs") > lp64 || product({N,sum({p,1})}) > lp64 ||
                          (!model_tiles && rows > lp64);
    Search ci(out,"ci", large_ci ? "CI panel" : nullptr);
    const Count ci_fixed = s.at("ci_row_fixed");
    const auto blocks = row_ci ?
        row_tiles(ci,"CI",ci_fixed,s.at("ci_per_row"),
                  std::min(d.cimaxchunk,sum({ci_fixed,192*mib/8}))) : tiles(rows);
    for (Count b : groups) for (Count t : blocks) {
      Sizes objects = common;
      objects["ci_weights"] = weights;
      objects["ci_capture"] = product({b,capture});
      objects["projected_source"] = product({b,nd});
      if (!model_tiles) objects["retained_D2"] = product({b,zero_aibj ? s.at("non_aibj") : s.at("v2")});
      if (row_ci) {
        objects["ci_row_workspace"] = fp64({sum({ci_fixed,product({t,s.at("ci_per_row")})})});
        objects["ci_weight_workspace"] = s.at("ci_weight_workspace");
      } else {
        objects["fixed_row_panels"] = fp64({t,s.at("ci_fixed")});
        objects["one_slab"] = fp64({s.at("pairs")});
      }
      ci.consider(std::move(objects),{rows,t,b},ceil_div(K,b),product({K,weights}));
    }
    ci.finish();
  }

  // The single-rank cache is tied to halfj, not to the compute_Y call.
  const Count full = fp64({q,o,m});
  if (!model_tiles) {
    if (!zero_aibj) common["full"] = full;
    common["fullo"] = fp64({q,o,o});
  }
  auto response = [&](Count b) {
    Sizes objects = common;
    if (zero_aibj && b >= K) {
      // Single-group / final chunk releases smith_ (B_cv, v2_other, factor_cache, T) before Phase B.
      objects.erase("B_cv");
      objects.erase("v2_other");
      objects.erase("factor_cache");
      objects.erase("T");
    }
    objects["source_and_Y"] = fp64({b,z});
    objects["orbital_densities"] = product({b,5,mm});
    return objects;
  };
  {
    const bool large_y = q > lp64/o || n > lp64/o || K > lp64/m;
    Search y(out,"density_y", !model_tiles && large_y ? "Y transform stride or target width" : nullptr);
    for (Count b : groups) for (Count t : panel_tiles) {
      Sizes objects = response(b);
      if (zero_aibj) {
        // Wave 3 defers halfjj_ until after full_, fullks_, and D2 are released, and chunks
        // PanelDF Y3 exchange to <= 1 GiB, so simultaneous live peak is max(Y4, Y3/Y5).
        const Count d2_bytes = product({b, sum({s.at("non_aibj"), s.at("B_cv")})});
        const Count y4_peak = sum({d2_bytes, half, full, product({b, half})});
        const Count y35_peak = sum({product({sum({Count(2), b}), half}), std::min<Count>(half, 1024 * mib)});
        if (y4_peak >= y35_peak) {
          objects["D2"] = d2_bytes;
          objects["halfj_full_fullks"] = sum({half, full, product({b, half})});
        } else {
          objects["halfj_halfjj_dfback_y3"] = y35_peak;
        }
        const Count slab = std::min(product({o,n}),std::max<Count>(64,32*mib/fp64({q})));
        objects["fullks_slab"] = fp64({q,slab});
      } else {
        objects["D2"] = model_tiles ? fp64({b,t,t}) : product({b, s.at("v2")});
        objects["half_halfj_halfjj"] = product({3,half});
        objects["dfback"] = product({b,half});
        if (!model_tiles) {
          // compute_Y_batch drops one fullks after constructing each dfback.
          // Since n >= m their greatest overlap is b dfbacks + one fullks.
          const Count slab = std::min(product({o,n}),std::max<Count>(64,32*mib/fp64({q})));
          const Count convert = sum({full,fp64({q,slab})});
          // The subsequent Y3/Y5 slabs and thread-private reductions occupy
          // a separate scope. Charge the larger of those two live sets.
          const Count bs = std::min(n,std::max<Count>(8,256*mib/fp64({q,o,b})));
          const Count local = sum({fp64({2,n,b,o}),fp64({q,b})});
          const Count nth = std::min({n,d.threads,std::max<Count>(1,256*mib/local)});
          const Count y35 = sum({fp64({b,n,n}),fp64({n,b,bs}),fp64({q,o,b,bs}),product({local,nth})});
          objects[convert >= y35 ? "fullks_and_metric_slab" : "Y35_slabs_and_private"] = std::max(convert,y35);
        }
      }
      panel_work(objects,t,1);
      y.consider(std::move(objects),{h,t,b},ceil_div(K,b),product({K,zero_aibj ? s.at("non_aibj") : s.at("v2")}));
    }
    y.finish();
  }

  // Wave 1 releases task_->d2_ / smith_->dm2_ right after Y; keep legacy model for non-aibj_stream.
  if (!model_tiles && !zero_aibj) common["last_D2"] = s.at("v2");

  {
    // Block-FGMRES stores both bases, including the extra initial RHS and
    // terminal column. Divide LP64 vector operations, not storage, in the
    // projected model. The release calls BLAS with a single n_dim.
    const Count zmax = std::min<Count>(z_memory::max_block_columns,d.z_columns);
    const Count bmax = std::min({groups.front(),d.z_targets,zmax,Count(z_memory::max_block_rhs)});
    Search zsolve(out,"z", !model_tiles && (z > lp64 || K > lp64 || bmax + zmax + 1 > lp64)
                             ? "Z vector length or ldH" : nullptr);
    for (Count b : widths(bmax)) {
      const auto depths = widths(zmax/b);
      for (Count depth : depths) {
        const Count j = product({depth,b});
        const Count ld = sum({j,b,1});
        Sizes objects = response(b);
        objects["half_and_dfback"] = product({sum({zero_aibj ? Count(2) : Count(3),b}),half});
        objects["V_Z"] = fp64({z,sum({ld,j})});
        objects["solver_work"] = fp64({z,sum({16*b,4})});
        objects["H_and_small_matrices"] = fp64({ld,16*ld+128});
        const Count passes = ceil_div(K,b);
        zsolve.consider(std::move(objects),{z,std::min(z,lp64),b,1,j},passes,
                        fp64({z,K,ceil_div(zmax,j)}));
      }
    }
    zsolve.finish();
  }

  {
    // Target-outer derivative passes. The two orientations of an AO panel
    // are distinct. Scratch includes derivatives, per-thread gradient sums
    // and a conservative upper bound of n atoms for the private vectors.
    Search grad(out,"gradint");
    const auto ao_blocks = tiles(n);
    for (Count b : groups) for (Count t : tiles(q)) for (Count r : ao_blocks) {
      Sizes objects = response(b);
      objects["qq"] = product({b,qq});
      objects["thread_gradients"] = fp64({3,d.threads,b,n});
      objects["ao_matrices"] = fp64({3,b,n,n});
      if (model_tiles) {
        objects["half_and_qri_columns"] = fp64({sum({3,b}),2,t,r,o});
        objects["qrs_orientations"] = fp64({2,b,t,r,r});
        objects["derivative_panel"] = fp64({9,t,r,r});
      } else {
        if (zero_aibj) {
          // Wave 1 drops half_ and frees dfback before separable pair; Wave 2 streams sepd in <= 64 MiB slabs.
          objects["halfj_halfjj"] = product({2,half});
          objects["sepd_slab"] = std::min<Count>(half, 64 * mib);
        } else {
          objects["half_dfback_qri_sepd"] = product({sum({3,b,2}),half});
        }
        objects["qij_and_qijd"] = fp64({3,q,o,o});
        objects["shell_pairs"] = s.at("shell_pairs");
        if (d.stream_grad) {
          objects["qri_group"] = product({b,half});
        } else {
          objects["qrs"] = product({b,s.at("qrs")});
        }
      }
      const Count passes = ceil_div(K,b);
      const Count traffic = sum({product({K,s.at("qrs")}),product({passes,half,ceil_div(n,r)})});
      grad.consider(std::move(objects),{q,t,b,1,r},passes,traffic);
    }
    grad.finish();
  }
  return out;
}

inline std::string to_json(const Plan& plan) {
  // All string fields here are internal identifiers and fixed diagnostics.
  std::ostringstream os;
  os.imbue(std::locale::classic());
  os << std::boolalpha;
  const auto emit_sizes = [&](const Sizes& sizes) {
    bool first = true;
    os << '{';
    for (const auto& entry : sizes) {
      if (!first) os << ',';
      os << '"' << entry.first << "\":" << entry.second;
      first = false;
    }
    os << '}';
  };
  const auto& d = plan.dims;
  os << "{\"dims\":{\"n\":" << d.n << ",\"m\":" << d.m << ",\"q\":" << d.q
     << ",\"closed\":" << d.closed << ",\"frozen\":" << d.frozen << ",\"a\":" << d.a
     << ",\"e\":" << d.e << ",\"states\":" << d.states << ",\"targets\":" << d.targets
     << ",\"threads\":" << d.threads << ",\"native_csf\":" << d.native_csf
     << ",\"ci_size\":" << d.ci_size << ",\"ao_shells\":" << d.ao_shells << ",\"aux_shells\":" << d.aux_shells
     << ",\"df_pair_tile\":" << d.df_pair_tile << ",\"davidson_subspace\":" << d.davidson_subspace
     << ",\"packed_limit\":" << d.packed_limit
     << ",\"cimaxchunk\":" << d.cimaxchunk << ",\"rdm_batch\":" << d.rdm_batch
     << ",\"check_rdm4f\":" << d.check_rdm4f << ",\"factored_ci\":" << d.factored_ci
     << ",\"ao_width\":" << d.ao_width << ",\"direct\":" << d.direct
     << ",\"stream_grad\":" << d.stream_grad << ",\"aibj_stream\":" << d.aibj_stream
     << ",\"response_group\":" << d.response_group
     << ",\"lambda_rhs\":" << d.lambda_rhs << ",\"canonical_tile\":" << d.canonical_tile
     << ",\"explicit_rdm4\":" << d.explicit_rdm4 << ",\"full_rdm4f\":" << d.full_rdm4f
     << "},\"allowance\":" << plan.allowance << ",\"feasible\":" << plan.feasible
     << ",\"model_tiles\":" << plan.model_tiles << ",\"peak_bytes\":" << plan.peak_bytes
     << ",\"peak_stage\":\"" << plan.peak_stage << "\",\"reason\":\"" << plan.reason << "\",\"sizes\":";
  emit_sizes(plan.sizes);
  os << ",\"stages\":[";
  bool first = true;
  for (const Stage& s : plan.stages) {
    if (!first) os << ',';
    os << "{\"name\":\"" << s.name << "\",\"mode\":\"" << s.mode << "\",\"reason\":\"" << s.reason
       << "\",\"feasible\":" << s.feasible << ",\"live_bytes\":" << s.live_bytes
       << ",\"minimum_bytes\":" << s.minimum_bytes << ",\"moved_bytes\":" << s.moved_bytes
       << ",\"rhs\":" << s.rhs << ",\"teams\":" << s.teams << ",\"inner\":" << s.inner
       << ",\"waves\":" << s.waves << ",\"passes\":" << s.passes << ",\"extent\":" << s.extent
       << ",\"tile\":" << s.tile << ",\"tail\":" << s.tail << ",\"columns\":" << s.columns
       << ",\"candidates\":" << s.candidates << ",\"over_budget\":" << s.over_budget
       << ",\"wave_rejections\":" << s.wave_rejections << ",\"objects\":";
    emit_sizes(s.objects);
    os << '}';
    first = false;
  }
  os << "]}";
  return os.str();
}

} // namespace xms_memory
} // namespace bagel
#endif
