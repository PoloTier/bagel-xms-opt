#pragma once
// CPU Roofline + Working-Set + RMA-allocation cost model for v2 planner.
// Calibrated consistently with v1 RooflineWorkingSetModel (AMD Zen / Ryzen / EPYC tiers).

#include "v2_ir.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace smith_v2 {

struct CostHardwareProfile {
  double r_eff_large_gflops = 120.0;
  double r_eff_small_gflops = 42.0;
  double bw_l2_gbs = 120.0;
  double bw_l3_gbs = 65.0;
  double bw_dram_gbs = 31.0;
  double bw_scratch_gbs = 7.5;
  double l2_bytes = 8.0 * 1024 * 1024;
  double l3_bytes = 16.0 * 1024 * 1024;
  double rma_scratch_min_bytes = 8.0 * 1024 * 1024;
  bool use_disk_scratch = true;
  double rma_copy_bw_gbs = 14.0;
  double scratch_alloc_penalty_ms = 0.85;
  double m_budget_bytes = 4.0 * 1024 * 1024 * 1024;  // 4 GiB live intermediate ceiling per queue
  double stream_slab_budget_bytes = 2.0 * 1024 * 1024;     // 2 MiB per streaming slab
  double stream_private_budget_bytes = 2.0 * 1024 * 1024;  // 2 MiB private target reduction ceiling
  double stream_min_benefit_ratio = 0.90;
  size_t tile_size = 24;
  size_t n_closed = 29;
  size_t n_active = 10;
  size_t n_virt = 203;

  size_t extent(Space s) const {
    switch (s) {
      case Space::Closed: return n_closed;
      case Space::Active: return n_active;
      case Space::Virt:   return n_virt;
    }
    return n_active;
  }

  size_t tiles(Space s) const {
    size_t e = extent(s);
    return (e + tile_size - 1) / tile_size;
  }

  double elements(const std::vector<Space>& sp) const {
    double n = 1.0;
    for (Space s : sp) n *= static_cast<double>(extent(s));
    return n;
  }

  double bytes(const std::vector<Space>& sp) const {
    return elements(sp) * 8.0;
  }

  double tile_elements(const std::vector<Space>& sp) const {
    double n = 1.0;
    for (Space s : sp) n *= static_cast<double>(std::min(tile_size, extent(s)));
    return n;
  }

  double effective_bw_gbs(double working_set_bytes, bool uses_scratch) const {
    if (use_disk_scratch && uses_scratch && working_set_bytes > rma_scratch_min_bytes) return bw_scratch_gbs;
    if (working_set_bytes <= l2_bytes) return bw_l2_gbs;
    if (working_set_bytes <= l3_bytes) return bw_l3_gbs;
    return bw_dram_gbs;
  }

  double estimate_contract_ms(double m_elems, double n_elems, double k_elems,
                              double pack_a_bytes, double pack_b_bytes, double unpack_c_bytes,
                              bool direct_c, bool has_k_loop) const {
    double flops = 2.0 * m_elems * n_elems * k_elems;
    double gflops = (m_elems * n_elems >= 4096.0 && k_elems >= 16.0)
                        ? r_eff_large_gflops
                        : r_eff_small_gflops;
    double compute_ms = (flops / (gflops * 1e9)) * 1e3;

    double total_bytes = (m_elems * k_elems + k_elems * n_elems) * 8.0 + m_elems * n_elems * 8.0 +
                         pack_a_bytes + pack_b_bytes + (direct_c ? 0.0 : 2.0 * unpack_c_bytes);
    double ws_bytes = (m_elems * k_elems + k_elems * n_elems + m_elems * n_elems) * 8.0;
    double max_op_bytes = std::max(std::max(m_elems * k_elems, k_elems * n_elems), m_elems * n_elems) * 8.0;
    bool scratch = use_disk_scratch && (max_op_bytes > rma_scratch_min_bytes);
    double bw = effective_bw_gbs(ws_bytes, scratch);
    double pack_pen = (pack_a_bytes + pack_b_bytes + unpack_c_bytes) / (rma_copy_bw_gbs * 1e9) * 1e3;
    double mem_ms = (total_bytes / (bw * 1e9)) * 1e3 + pack_pen;
    (void)has_k_loop;
    return std::max(compute_ms, mem_ms) + 0.15 * std::min(compute_ms, mem_ms);
  }

  double estimate_alloc_temp_ms(double bytes) const {
    if (bytes <= 0.0) return 0.0;
    const bool scratch = use_disk_scratch && (bytes > rma_scratch_min_bytes);
    const double bw = effective_bw_gbs(bytes, scratch);
    const double zero_ms = (bytes / (bw * 1e9)) * 1e3;
    return scratch ? (scratch_alloc_penalty_ms + zero_ms) : zero_ms;
  }

  double estimate_linear_ms(double out_bytes, size_t n_terms) const {
    const double total_bytes = out_bytes * static_cast<double>(n_terms + 2);
    const bool scratch = use_disk_scratch && (out_bytes > rma_scratch_min_bytes);
    const double bw = effective_bw_gbs(total_bytes, scratch);
    return (total_bytes / (bw * 1e9)) * 1e3;
  }
};

}  // namespace smith_v2
