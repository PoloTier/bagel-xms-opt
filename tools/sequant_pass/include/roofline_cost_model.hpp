#ifndef SMITH_OPT_ROOFLINE_COST_MODEL_HPP
#define SMITH_OPT_ROOFLINE_COST_MODEL_HPP

#include <SeQuant/core/expr.hpp>
#include <SeQuant/core/index.hpp>
#include <SeQuant/core/optimize/cost_model.hpp>
#include <SeQuant/core/tensor_network.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace smith_opt {

// Hardware parameters calibrated to the target workstation CPU (AMD Ryzen AI 7 H 350,
// 8 pinned physical cores, 8 MiB L2, 16 MiB L3, 15 GiB RAM, 8 MiB RMA scratch threshold).
struct HardwareProfile {
  double r_eff_gflops = 120.0;             // Effective sustained MKL DGEMM throughput (GFLOP/s)
  double bw_l2_gbs = 120.0;                // L2 bandwidth (GB/s)
  double bw_l3_gbs = 65.0;                 // L3 bandwidth (GB/s)
  double bw_dram_gbs = 31.0;               // DRAM triad bandwidth (GB/s)
  double bw_scratch_gbs = 7.5;             // File-backed RMA scratch effective bandwidth (GB/s)
  double l2_bytes = 8.0 * 1024 * 1024;     // 8 MiB
  double l3_bytes = 16.0 * 1024 * 1024;    // 16 MiB
  double ram_budget_bytes = 12.0 * 1024 * 1024 * 1024; // 12 GiB safe working set
  double rma_scratch_min_bytes = 8.0 * 1024 * 1024;    // BAGEL_RMA_SCRATCH_MIN_BYTES = 8 MiB
  double scratch_alloc_penalty_ms = 0.85;  // Pool/mmap + page-fault overhead per >8 MiB alloc (ms)
  double rma_copy_bw_gbs = 14.0;           // Effective rma_get/add_block copy + sort throughput (GB/s)
  double omp_barrier_ms = 0.015;           // OpenMP parallel region launch overhead (ms)
  size_t tile_size = 24;                   // SMITH3 maxtile=24
};

struct OrbitalExtents {
  std::map<char, size_t> ext = {{'c', 29}, {'x', 10}, {'a', 203}, {'i', 29}, {'u', 10}};

  size_t extent(char space) const {
    auto it = ext.find(space);
    return it != ext.end() ? it->second : 1;
  }

  size_t tensor_elements(const std::vector<std::string>& indices) const {
    size_t n = 1;
    for (const auto& idx : indices) {
      if (!idx.empty()) n *= extent(idx[0]);
    }
    return n;
  }

  double tensor_bytes(const std::vector<std::string>& indices) const {
    return static_cast<double>(tensor_elements(indices)) * 8.0;
  }

  size_t tiles_for(char space, size_t tile_sz) const {
    size_t n = extent(space);
    return (n + tile_sz - 1) / tile_sz;
  }
};

struct OpCostBreakdown {
  double flops = 0.0;
  double bytes_moved = 0.0;
  double working_set_bytes = 0.0;
  double compute_ms = 0.0;
  double memory_ms = 0.0;
  double scratch_penalty_ms = 0.0;
  double tile_reread_ms = 0.0;
  double total_ms = 0.0;
};

class RooflineWorkingSetModel {
 public:
  HardwareProfile hw;
  OrbitalExtents orb;

  RooflineWorkingSetModel(HardwareProfile h = {}, OrbitalExtents o = {})
      : hw(std::move(h)), orb(std::move(o)) {}

  // Effective memory bandwidth selected smoothly by working-set tier.
  double effective_bw_gbs(double working_set_bytes, bool uses_scratch) const {
    if (uses_scratch && working_set_bytes > hw.rma_scratch_min_bytes)
      return hw.bw_scratch_gbs;
    if (working_set_bytes <= hw.l2_bytes) return hw.bw_l2_gbs;
    if (working_set_bytes <= hw.l3_bytes) return hw.bw_l3_gbs;
    if (working_set_bytes <= hw.ram_budget_bytes) return hw.bw_dram_gbs;
    return hw.bw_scratch_gbs;
  }

  // Estimate cost of a single binary contraction or linear combination task.
  OpCostBreakdown estimate_op(
      double flops,
      double in_a_bytes,
      double in_b_bytes,
      double out_bytes,
      bool materializes_out_new,
      bool uses_rma_copy,
      size_t repeated_free_tiles = 1,
      double repeated_contracted_bytes = 0.0) const {
    OpCostBreakdown c;
    c.flops = flops;
    c.working_set_bytes = in_a_bytes + in_b_bytes + out_bytes;

    // Raw SMITH3 does get_block + sort + add_block (extra read/write of operands & out).
    const double base_traffic = in_a_bytes + in_b_bytes + 2.0 * out_bytes;
    c.bytes_moved = uses_rma_copy ? (2.0 * (in_a_bytes + in_b_bytes) + 3.0 * out_bytes) : base_traffic;

    // Small-M DGEMM efficiency derating when external tile is small.
    const double eff_gflops = (repeated_free_tiles > 1) ? (0.35 * hw.r_eff_gflops) : hw.r_eff_gflops;
    c.compute_ms = (flops / (eff_gflops * 1e9)) * 1e3;

    const bool scratch = (out_bytes > hw.rma_scratch_min_bytes) || (in_a_bytes > hw.rma_scratch_min_bytes) ||
                         (in_b_bytes > hw.rma_scratch_min_bytes);
    const double bw = uses_rma_copy ? std::min(hw.rma_copy_bw_gbs, effective_bw_gbs(c.working_set_bytes, scratch))
                                    : effective_bw_gbs(c.working_set_bytes, scratch);
    c.memory_ms = (c.bytes_moved / (bw * 1e9)) * 1e3;

    if (materializes_out_new && out_bytes > hw.rma_scratch_min_bytes) {
      c.scratch_penalty_ms = hw.scratch_alloc_penalty_ms * (out_bytes / hw.rma_scratch_min_bytes);
    }

    if (repeated_free_tiles > 1 && repeated_contracted_bytes > 0.0) {
      const double extra_bytes = static_cast<double>(repeated_free_tiles - 1) * repeated_contracted_bytes;
      const double reread_bw = effective_bw_gbs(repeated_contracted_bytes, false);
      c.tile_reread_ms = (extra_bytes / (reread_bw * 1e9)) * 1e3 +
                         static_cast<double>(repeated_free_tiles) * hw.omp_barrier_ms;
    }

    // Smooth Roofline combination: max(compute, memory) + slight overlap overhead + penalties.
    c.total_ms = std::max(c.compute_ms, c.memory_ms) + 0.15 * std::min(c.compute_ms, c.memory_ms) +
                 c.scratch_penalty_ms + c.tile_reread_ms;
    return c;
  }

  // Native SeQuant 26.2 single-term contraction ordering using our Roofline+Working-Set cost model!
  // Plugs directly into sequant::opt::detail::AdditiveModel + run_single_term_opt.
  static double sequant_indices_elements(const auto& idxs) {
    double n = 1.0;
    for (const auto& ix : idxs) {
      const auto ext = ix.space().approximate_size();
      n *= static_cast<double>(ext > 0 ? ext : 10);
    }
    return n;
  }

  template <typename TIdxs>
  auto optimize_single_term_roofline(
      const sequant::TensorNetwork& tn, const TIdxs& target_idxs) const {
    auto cost_fn = [this](const auto& lhs, const auto& rhs, const auto& res) -> double {
      const double lhs_el = sequant_indices_elements(lhs);
      const double rhs_el = sequant_indices_elements(rhs);
      const double res_el = sequant_indices_elements(res);
      // Union of lhs and rhs indices gives contraction FLOP count: 2 * sqrt(lhs * rhs * res)
      // (exact because every contracted index appears once in lhs and once in rhs, while
      // free indices appear once in lhs or rhs and once in res!).
      const double flops = 2.0 * std::sqrt(lhs_el * rhs_el * res_el);
      const auto bd = estimate_op(flops, lhs_el * 8.0, rhs_el * 8.0, res_el * 8.0,
                                  /*materializes_out_new=*/true, /*uses_rma_copy=*/false);
      return bd.total_ms;
    };
    auto footprint_fn = [this](const auto& res) -> double {
      const double bytes = sequant_indices_elements(res) * 8.0;
      double pen = (bytes / (hw.bw_dram_gbs * 1e9)) * 1e3;
      if (bytes > hw.rma_scratch_min_bytes)
        pen += hw.scratch_alloc_penalty_ms * (bytes / hw.rma_scratch_min_bytes);
      return pen;
    };
    using ModelT = sequant::opt::detail::AdditiveModel<decltype(cost_fn), decltype(footprint_fn)>;
    ModelT model{cost_fn, footprint_fn, /*volatile_mask=*/0, /*volatile_weight=*/0.0,
                 /*footprint_weight=*/0.25, /*subnet_cse=*/true, /*prune_outer_products=*/true};
    return sequant::opt::detail::run_single_term_opt(model, tn, target_idxs);
  }
};

}  // namespace smith_opt

#endif  // SMITH_OPT_ROOFLINE_COST_MODEL_HPP
