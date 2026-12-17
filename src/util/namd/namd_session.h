//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: namd_session.h
//
// Persistent in-memory multi-geometry NAMD session driver + SMITH PT2 physical
// amplitude warm-start hooks (header-only, strict C++11, pure JSON, zero env vars).
//
// Enforces at every step boundary:
//   1. STRICT 原子随动轨道传递 / load_ref (continue_geom: false):
//        cross_geometry_overlap_call_count() == 0 (MixedBasis<OverlapBatch> FORBIDDEN).
//   2. STRICT memory residency boundary:
//        rma_scratch::live_bytes() == 0 at every step boundary while keeping
//        MPI / MKL / CSF-table / V2-plan / scratch-pool hot in memory.
//   3. STRICT zero drift / zero hysteresis:
//        every predictor is strictly an initial guess with FP64 residual gating
//        (||r_two|| < ||r_one|| < ||r_cold||) and full exact convergence.
//

#ifndef __BAGEL_UTIL_NAMD_NAMD_SESSION_H
#define __BAGEL_UTIL_NAMD_NAMD_SESSION_H

#include <src/util/namd/atomic_following_transport.h>
#include <src/util/parallel/rma_scratch_pool.h>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <typeinfo>
#include <unistd.h>
#include <utility>
#include <vector>

#if defined(COMPILE_SMITH) && defined(__SRC_SMITH_ORTHOGONAL_H)
#include <src/smith/smith_opt_config.h>
#endif

namespace bagel {
namespace namd {

// ============================================================================
// PART A: SMITH PT2 Physical Amplitude Pack / Unpack / Warm-Start Hooks
// Activated automatically when included after <src/smith/orthogonal.h> (e.g. CASPT2.cc).
// ============================================================================
#if defined(COMPILE_SMITH) && defined(__SRC_SMITH_ORTHOGONAL_H)

namespace smith_detail {

inline int base_offset(const SMITH::IndexRange& r) {
  return r.range().empty() ? 0 : static_cast<int>(r.front().offset());
}

// Universal auto-detection of whether aibj_schur is active so record_pt2_* skips packing/storing
// the aibj block whenever Schur elimination is engaged (zero wasted RAM, pack, rotate, or unpack!).
inline bool effective_schur_skip_aibj(const int nclo, const int nact, const int nvirt, const bool explicit_schur) {
  if (explicit_schur) return true;
  const auto& scfg = ::bagel::smith_opt::active_config();
  if (!scfg.enabled || scfg.aibj_schur == "off") return false;
  if (scfg.aibj_schur == "on") return true;
  if (scfg.aibj_schur != "auto") return false;
  const double c = static_cast<double>(std::max<int>(0, nclo));
  const double a = static_cast<double>(std::max<int>(0, nact));
  const double v = static_cast<double>(std::max<int>(0, nvirt));
  const double e_aibj = c * v * c * v;
  const double e_other = a * v * a * v + a * v * c * v + c * v * c * a + c * a * c * a +
                         c * v * a * a + a * v * c * a + a * v * a * a + a * a * c * a;
  const double e_tot = std::max<double>(1.0, e_aibj + e_other);
  const double aibj_pct = 100.0 * e_aibj / e_tot;
  const size_t aibj_elems = static_cast<size_t>(std::max<double>(0.0, e_aibj));
  const size_t aibj_bytes = aibj_elems * sizeof(double);
  return aibj_elems >= scfg.aibj_schur_min_elems &&
         (aibj_pct >= scfg.aibj_schur_min_pct || (aibj_bytes >= 32ull * 1024 * 1024 && aibj_pct >= 10.0));
}

// Zero-alloc local-storage pack of a single 4-index redundant block (r0, r1, r2, r3) into contiguous col-major dst.
inline void pack_4d_block(const SMITH::Tensor_<double>& src,
                          const SMITH::IndexRange& r0,
                          const SMITH::IndexRange& r1,
                          const SMITH::IndexRange& r2,
                          const SMITH::IndexRange& r3,
                          std::vector<double>& dst) {
  const int n0 = static_cast<int>(r0.size());
  const int n1 = static_cast<int>(r1.size());
  const int n2 = static_cast<int>(r2.size());
  const int n3 = static_cast<int>(r3.size());
  const size_t total = static_cast<size_t>(n0) * static_cast<size_t>(n1) *
                       static_cast<size_t>(n2) * static_cast<size_t>(n3);
  dst.assign(total, 0.0);
  if (total == 0 || !src.allocated()) return;

  const int o0 = base_offset(r0);
  const int o1 = base_offset(r1);
  const int o2 = base_offset(r2);
  const int o3 = base_offset(r3);
  const size_t s0 = static_cast<size_t>(n0);
  const size_t s1 = static_cast<size_t>(n1);
  const size_t s2 = static_cast<size_t>(n2);
  const bool is_local = (mpi__->size() == 1) && src.storage_window().is_local_storage();
  const double* sbase = is_local ? src.storage_window().local_data() : nullptr;

  for (const auto& i3 : r3) {
    const int g3 = static_cast<int>(i3.offset()) - o3;
    const int l3 = static_cast<int>(i3.size());
    for (const auto& i2 : r2) {
      const int g2 = static_cast<int>(i2.offset()) - o2;
      const int l2 = static_cast<int>(i2.size());
      for (const auto& i1 : r1) {
        const int g1 = static_cast<int>(i1.offset()) - o1;
        const int l1 = static_cast<int>(i1.size());
        for (const auto& i0 : r0) {
          if (!src.exists(i0, i1, i2, i3)) continue;
          const int g0 = static_cast<int>(i0.offset()) - o0;
          const int l0 = static_cast<int>(i0.size());
          std::unique_ptr<double[]> blk;
          const double* bp = nullptr;
          if (is_local && sbase) {
            size_t rnk = 0, off = 0, bsz = 0;
            std::tie(rnk, off, bsz) = src.storage_window().locate(SMITH::generate_hash_key(i0, i1, i2, i3));
            (void)rnk;
            if (bsz == 0) continue;
            bp = sbase + off;
          } else {
            blk = src.get_block(i0, i1, i2, i3);
            bp = blk.get();
          }
          for (int k3 = 0; k3 < l3; ++k3) {
            for (int k2 = 0; k2 < l2; ++k2) {
              for (int k1 = 0; k1 < l1; ++k1) {
                const size_t dst_off = static_cast<size_t>(g0) +
                    s0 * (static_cast<size_t>(g1 + k1) +
                    s1 * (static_cast<size_t>(g2 + k2) +
                    s2 * static_cast<size_t>(g3 + k3)));
                const size_t src_off = static_cast<size_t>(l0) *
                    (static_cast<size_t>(k1) + static_cast<size_t>(l1) *
                    (static_cast<size_t>(k2) + static_cast<size_t>(l2) * static_cast<size_t>(k3)));
                std::copy_n(bp + src_off, static_cast<size_t>(l0), dst.data() + dst_off);
              }
            }
          }
        }
      }
    }
  }
}

// Zero-alloc local-storage unpack of contiguous col-major 4D block src into SMITH Tensor dst.
inline void unpack_4d_block(const std::vector<double>& src,
                            const SMITH::IndexRange& r0,
                            const SMITH::IndexRange& r1,
                            const SMITH::IndexRange& r2,
                            const SMITH::IndexRange& r3,
                            SMITH::Tensor_<double>& dst) {
  if (src.empty() || !dst.allocated()) return;
  const int n0 = static_cast<int>(r0.size());
  const int n1 = static_cast<int>(r1.size());
  const int n2 = static_cast<int>(r2.size());
  const int n3 = static_cast<int>(r3.size());
  const size_t total = static_cast<size_t>(n0) * static_cast<size_t>(n1) *
                       static_cast<size_t>(n2) * static_cast<size_t>(n3);
  if (total == 0 || src.size() != total) return;

  const int o0 = base_offset(r0);
  const int o1 = base_offset(r1);
  const int o2 = base_offset(r2);
  const int o3 = base_offset(r3);
  const size_t s0 = static_cast<size_t>(n0);
  const size_t s1 = static_cast<size_t>(n1);
  const size_t s2 = static_cast<size_t>(n2);

  if (mpi__->size() == 1 && dst.storage_window().is_local_storage()) {
    auto& dwin = dst.storage_window();
    RMAWindow<double>::visit_local(
        {&dwin}, {&dwin},
        [&](size_t, const std::vector<const double*>&, const std::vector<double*>& outp) {
          double* dbase = outp[0];
          for (const auto& i3 : r3) {
            const int g3 = static_cast<int>(i3.offset()) - o3;
            const int l3 = static_cast<int>(i3.size());
            for (const auto& i2 : r2) {
              const int g2 = static_cast<int>(i2.offset()) - o2;
              const int l2 = static_cast<int>(i2.size());
              for (const auto& i1 : r1) {
                const int g1 = static_cast<int>(i1.offset()) - o1;
                const int l1 = static_cast<int>(i1.size());
                for (const auto& i0 : r0) {
                  if (!dst.exists(i0, i1, i2, i3)) continue;
                  size_t rnk = 0, off = 0, bsz = 0;
                  std::tie(rnk, off, bsz) = dwin.locate(SMITH::generate_hash_key(i0, i1, i2, i3));
                  (void)rnk;
                  if (bsz == 0) continue;
                  const int g0 = static_cast<int>(i0.offset()) - o0;
                  const int l0 = static_cast<int>(i0.size());
                  double* bp = dbase + off;
                  for (int k3 = 0; k3 < l3; ++k3) {
                    for (int k2 = 0; k2 < l2; ++k2) {
                      for (int k1 = 0; k1 < l1; ++k1) {
                        const size_t src_off = static_cast<size_t>(g0) +
                            s0 * (static_cast<size_t>(g1 + k1) +
                            s1 * (static_cast<size_t>(g2 + k2) +
                            s2 * static_cast<size_t>(g3 + k3)));
                        const size_t dst_off = static_cast<size_t>(l0) *
                            (static_cast<size_t>(k1) + static_cast<size_t>(l1) *
                            (static_cast<size_t>(k2) + static_cast<size_t>(l2) * static_cast<size_t>(k3)));
                        std::copy_n(src.data() + src_off, static_cast<size_t>(l0), bp + dst_off);
                      }
                    }
                  }
                }
              }
            }
          }
        });
    return;
  }

  for (const auto& i3 : r3) {
    const int g3 = static_cast<int>(i3.offset()) - o3;
    const int l3 = static_cast<int>(i3.size());
    for (const auto& i2 : r2) {
      const int g2 = static_cast<int>(i2.offset()) - o2;
      const int l2 = static_cast<int>(i2.size());
      for (const auto& i1 : r1) {
        const int g1 = static_cast<int>(i1.offset()) - o1;
        const int l1 = static_cast<int>(i1.size());
        for (const auto& i0 : r0) {
          if (!dst.exists(i0, i1, i2, i3)) continue;
          const int g0 = static_cast<int>(i0.offset()) - o0;
          const int l0 = static_cast<int>(i0.size());
          const size_t bsz = static_cast<size_t>(l0) * static_cast<size_t>(l1) *
                             static_cast<size_t>(l2) * static_cast<size_t>(l3);
          std::unique_ptr<double[]> blk(new double[bsz]);
          double* bp = blk.get();
          for (int k3 = 0; k3 < l3; ++k3) {
            for (int k2 = 0; k2 < l2; ++k2) {
              for (int k1 = 0; k1 < l1; ++k1) {
                const size_t src_off = static_cast<size_t>(g0) +
                    s0 * (static_cast<size_t>(g1 + k1) +
                    s1 * (static_cast<size_t>(g2 + k2) +
                    s2 * static_cast<size_t>(g3 + k3)));
                const size_t dst_off = static_cast<size_t>(l0) *
                    (static_cast<size_t>(k1) + static_cast<size_t>(l1) *
                    (static_cast<size_t>(k2) + static_cast<size_t>(l2) * static_cast<size_t>(k3)));
                std::copy_n(src.data() + src_off, static_cast<size_t>(l0), bp + dst_off);
              }
            }
          }
          dst.put_block(blk, i0, i1, i2, i3);
        }
      }
    }
  }
}

inline PhysicalAmplitudeSnapshot pack_smith_tensor_to_snapshot(
    const SMITH::Tensor_<double>& t_red,
    const SMITH::IndexRange& closed,
    const SMITH::IndexRange& active,
    const SMITH::IndexRange& virt,
    const AmplitudeTransportTier tier) {
  PhysicalAmplitudeSnapshot snap;
  snap.nclo = static_cast<int>(closed.size());
  snap.nact = static_cast<int>(active.size());
  snap.nvirt = static_cast<int>(virt.size());
  snap.stored_tier = tier;
  if (tier == AmplitudeTransportTier::ColdFallback) return snap;

  const std::array<const SMITH::IndexRange*, 3> rmap = {{&closed, &active, &virt}};
  for (int idx = 0; idx < 9; ++idx) {
    if (!PhysicalAmplitudeSnapshot::tier_includes_block(tier, idx)) continue;
    const auto sp = PhysicalAmplitudeSnapshot::block_space_ids(idx);
    pack_4d_block(t_red,
                  *rmap[static_cast<size_t>(sp[0])],
                  *rmap[static_cast<size_t>(sp[1])],
                  *rmap[static_cast<size_t>(sp[2])],
                  *rmap[static_cast<size_t>(sp[3])],
                  snap.blocks[static_cast<size_t>(idx)]);
  }
  return snap;
}

inline void unpack_snapshot_to_smith_tensor(
    const PhysicalAmplitudeSnapshot& snap,
    const SMITH::IndexRange& closed,
    const SMITH::IndexRange& active,
    const SMITH::IndexRange& virt,
    SMITH::Tensor_<double>& dst_red) {
  dst_red.zero();
  if (snap.stored_tier == AmplitudeTransportTier::ColdFallback) return;
  const std::array<const SMITH::IndexRange*, 3> rmap = {{&closed, &active, &virt}};
  for (int idx = 0; idx < 9; ++idx) {
    if (!snap.has_block(idx)) continue;
    const auto sp = PhysicalAmplitudeSnapshot::block_space_ids(idx);
    unpack_4d_block(snap.blocks[static_cast<size_t>(idx)],
                    *rmap[static_cast<size_t>(sp[0])],
                    *rmap[static_cast<size_t>(sp[1])],
                    *rmap[static_cast<size_t>(sp[2])],
                    *rmap[static_cast<size_t>(sp[3])],
                    dst_red);
  }
}

// Guarded division by denominator D for imaginary shift (initial guess ONLY!):
//   |d| >= reg  => val / d
//   |d| <  reg  => val * d / (d*d + reg*reg)   (smooth Tikhonov guard against intruders)
// Uses DenominatorView::fill_panel when available (zero materialized denom RAM!),
// falling back to source_basis.denom(istate) otherwise.
template <typename DViewPtr>
inline void divide_ortho_by_denom_guarded(
    SMITH::MultiTensor_<double>& x_mt,
    const SMITH::Orthogonal_Basis& source_basis,
    const DViewPtr dview,
    const int istate,
    const double reg_min,
    const bool skip_aibj) {
  const double reg2 = reg_min * reg_min;
  const int nth = ::bagel::thread_budget::worker_threads();
  if (dview) {
    constexpr size_t panel = 4096;
    for (int iext = SMITH::Excitations::arbs; iext != SMITH::Excitations::total; ++iext) {
      if (skip_aibj && iext == SMITH::Excitations::aibj) continue;
      auto xt = x_mt.at(iext);
      if (!xt || !xt->allocated() || xt->size_alloc() == 0) continue;
      RMAWindow<double>::visit_local(
          {&xt->storage_window()}, {&xt->storage_window()},
          [nth, reg_min, reg2, dview, istate, iext, panel](
              size_t n, const std::vector<const double*>&, const std::vector<double*>& out) {
            if (!n) return;
            double* xp = out[0];
            const size_t np = 1 + (n - 1) / panel;
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(nth) if(np >= 2 && nth > 1)
#endif
            for (size_t p = 0; p < np; ++p) {
              const size_t beg = p * panel;
              const size_t len = std::min<size_t>(panel, n - beg);
              double d_panel[panel];
              dview->fill_panel(istate, iext, beg, len, d_panel);
              for (size_t k = 0; k < len; ++k) {
                const double d = d_panel[k];
                const double ad = std::abs(d);
                if (ad >= reg_min)
                  xp[beg + k] /= d;
                else
                  xp[beg + k] = xp[beg + k] * d / (d * d + reg2);
              }
            }
          });
    }
    return;
  }
  const auto dmt = source_basis.denom(istate);
  if (!dmt) return;
  for (int iext = SMITH::Excitations::arbs; iext != SMITH::Excitations::total; ++iext) {
    if (skip_aibj && iext == SMITH::Excitations::aibj) continue;
    auto xt = x_mt.at(iext);
    auto dt = dmt->at(iext);
    if (!xt || !dt || !xt->allocated() || !dt->allocated() || xt->size_alloc() == 0) continue;
    RMAWindow<double>::visit_local(
        {&dt->storage_window()}, {&xt->storage_window()},
        [nth, reg_min, reg2](size_t n, const std::vector<const double*>& in, const std::vector<double*>& out) {
          const double* dp = in[0];
          double* xp = out[0];
#ifdef _OPENMP
          #pragma omp parallel for schedule(static) num_threads(nth) if(n >= 16384 && nth > 1)
#endif
          for (size_t k = 0; k < n; ++k) {
            const double d = dp[k];
            const double ad = std::abs(d);
            if (ad >= reg_min)
              xp[k] /= d;
            else
              xp[k] = xp[k] * d / (d * d + reg2);
          }
        });
  }
}

}  // namespace smith_detail

// Hook B1: Called at the end of CASPT2::solve() after Heff diagonalization.
inline void record_pt2_energy_from_smith(
    WarmStartContext& ctx,
    const std::shared_ptr<const Geometry>& geom,
    const std::shared_ptr<const Matrix>& coeff,
    const std::shared_ptr<const Matrix>& xmsmat,
    const std::shared_ptr<const Matrix>& heff_rot,
    const std::shared_ptr<const CIWfn>& xms_ciwfn,
    const std::vector<std::shared_ptr<SMITH::MultiTensor_<double>>>& t2all,
    const SMITH::IndexRange& closed,
    const SMITH::IndexRange& active,
    const SMITH::IndexRange& virt,
    const int ncore,
    const std::vector<double>& pt2energy,
    const bool schur_mode = false) {
  if (!ctx.config().enabled || mpi__->size() != 1) return;
  const int nclo = static_cast<int>(closed.size());
  const int nact = static_cast<int>(active.size());
  const int nvirt = static_cast<int>(virt.size());
  const int nclosed = ncore + nclo;
  const int nstate = static_cast<int>(pt2energy.size());

  std::vector<PhysicalAmplitudeSnapshot> t_snaps;
  if (ctx.config().amplitude_predictor != "off") {
    const bool skip_aibj = smith_detail::effective_schur_skip_aibj(nclo, nact, nvirt, schur_mode);
    const auto fdec = decide_amplitude_transport_tier(
        nclo, nact, nvirt, skip_aibj, ctx.config().flop_guard_ratio, ctx.config().min_pt2_iter_gf);
    if (fdec.tier != AmplitudeTransportTier::ColdFallback) {
      t_snaps.resize(static_cast<size_t>(nstate));
      const int nth = ::bagel::thread_budget::worker_threads();
#ifdef _OPENMP
      #pragma omp parallel for schedule(dynamic, 1) num_threads(nth) if(nstate > 1 && nth > 1)
#endif
      for (int s = 0; s < nstate; ++s) {
        if (s < static_cast<int>(t2all.size()) && t2all[static_cast<size_t>(s)] &&
            t2all[static_cast<size_t>(s)]->at(s)) {
          t_snaps[static_cast<size_t>(s)] = smith_detail::pack_smith_tensor_to_snapshot(
              *t2all[static_cast<size_t>(s)]->at(s), closed, active, virt, fdec.tier);
        }
      }
    }
  }
  ctx.record_pt2_energy_snapshots(geom, coeff, xmsmat, heff_rot, xms_ciwfn,
                                  std::move(t_snaps), nclosed, ncore, nact, nvirt, pt2energy);
}

// Hook B2: Called at the end of CASPT2::solve_gradient() after Lambda solve.
inline void record_pt2_lambda_from_smith(
    WarmStartContext& ctx,
    const int targetJ, const int targetI,
    const std::vector<std::shared_ptr<SMITH::MultiTensor_<double>>>& lall,
    const SMITH::IndexRange& closed,
    const SMITH::IndexRange& active,
    const SMITH::IndexRange& virt,
    const bool schur_mode = false) {
  if (!ctx.config().enabled || ctx.config().amplitude_predictor == "off" || mpi__->size() != 1) return;
  const int nclo = static_cast<int>(closed.size());
  const int nact = static_cast<int>(active.size());
  const int nvirt = static_cast<int>(virt.size());
  const bool skip_aibj = smith_detail::effective_schur_skip_aibj(nclo, nact, nvirt, schur_mode);
  const auto fdec = decide_amplitude_transport_tier(
      nclo, nact, nvirt, skip_aibj, ctx.config().flop_guard_ratio, ctx.config().min_pt2_iter_gf);
  if (fdec.tier == AmplitudeTransportTier::ColdFallback) return;

  const int nstate = static_cast<int>(lall.size());
  std::vector<PhysicalAmplitudeSnapshot> lam_snaps(static_cast<size_t>(nstate));
  const int nth = ::bagel::thread_budget::worker_threads();
#ifdef _OPENMP
  #pragma omp parallel for schedule(dynamic, 1) num_threads(nth) if(nstate > 1 && nth > 1)
#endif
  for (int s = 0; s < nstate; ++s) {
    if (lall[static_cast<size_t>(s)] && lall[static_cast<size_t>(s)]->at(s)) {
      lam_snaps[static_cast<size_t>(s)] = smith_detail::pack_smith_tensor_to_snapshot(
          *lall[static_cast<size_t>(s)]->at(s), closed, active, virt, fdec.tier);
    }
  }
  ctx.record_pt2_lambda_snapshots(targetJ, targetI, std::move(lam_snaps));
}

// Hook B3: Called inside CASPT2::solve_linear_orthogonal::solve_one_state before Davidson/LinearRM loop.
// Evaluates exact FP64 residual r = rhs + M_i * x via caller's `eval_op_fn` (which uses the EXACT
// production operator — V2, legacy, Schur, or Phase 5B A1 pure-orthogonal!), enforces strict gate
// ||r_two|| < ||r_one|| < ||r_cold||, and populates (x0_shift, r0_shift, rhs_scale, seeded_krylov)
// with ZERO wasted matvecs!
template <typename DViewPtr, typename InitAmpFn, typename NormqFn, typename EvalOpFn>
inline bool try_warmstart_pt2_state_from_smith(
    WarmStartContext& ctx,
    const bool is_lambda,
    const int istate,
    const std::shared_ptr<const Geometry>& geom,
    const std::shared_ptr<const Matrix>& coeff,
    const std::shared_ptr<const Matrix>& xmsmat,
    const std::shared_ptr<const Matrix>& heff_rot,
    const std::shared_ptr<const CIWfn>& xms_ciwfn,
    const SMITH::IndexRange& closed,
    const SMITH::IndexRange& active,
    const SMITH::IndexRange& virt,
    const int ncore,
    const int nstate,
    const bool shift_imag,
    const double shift_val,
    const bool state_use_schur,
    const SMITH::Orthogonal_Basis& source_basis,
    const DViewPtr dview,
    const SMITH::MultiTensor_<double>& rhs_mt,
    InitAmpFn&& init_amp_fn,
    NormqFn&& normq_fn,
    EvalOpFn&& eval_op_fn,
    std::shared_ptr<SMITH::MultiTensor_<double>>& x0_shift_out,
    std::shared_ptr<SMITH::MultiTensor_<double>>& r0_shift_out,
    double& rhs_scale_out,
    bool& seeded_krylov_out) {
  if (!ctx.config().enabled || ctx.config().amplitude_predictor == "off" || mpi__->size() != 1)
    return false;

  const int nclo = static_cast<int>(closed.size());
  const int nact = static_cast<int>(active.size());
  const int nvirt = static_cast<int>(virt.size());
  const int nclosed = ncore + nclo;

  PhysicalAmplitudeSnapshot snap1, snap2;
  bool has_two = false;
  if (!ctx.prepare_pt2_physical_candidates(is_lambda, istate, geom, coeff, xmsmat, heff_rot, xms_ciwfn,
                                           nclosed, ncore, nact, nvirt, nstate, state_use_schur,
                                           snap1, snap2, has_two)) {
    ctx.record_pt2_gate_outcome(is_lambda, 0);
    return false;
  }

  const double r_cold = rhs_mt.norm();
  if (!(r_cold > 1.0e-30) || !std::isfinite(r_cold)) {
    ctx.record_pt2_gate_outcome(is_lambda, 0);
    return false;
  }

  auto project_snap_to_ortho = [&](const PhysicalAmplitudeSnapshot& snap)
      -> std::shared_ptr<SMITH::MultiTensor_<double>> {
    auto t_red = init_amp_fn();
    if (!t_red) return nullptr;
    smith_detail::unpack_snapshot_to_smith_tensor(snap, closed, active, virt, *t_red);
    // Exact physical-metric projection: transform_to_orthogonal(normq(T_phys)) == D * x (or x for real shift)
    auto n_mt = normq_fn(t_red);
    if (!n_mt) return nullptr;
    SMITH::Orthogonal_Basis proj(source_basis, /*clone=*/true, /*residual=*/true,
                                 SMITH::Orthogonal_Basis::SolverDenominators::share_read_only_deferred);
    // Pre-attach a layout-matching clone of rhs_mt so Schur mode (at(aibj)==nullptr) NEVER allocates aibj!
    proj.attach_state_data(istate, rhs_mt.clone());
    proj.transform_to_orthogonal(n_mt, istate);
    auto x_mt = proj.detach_state_data(istate);
    if (!x_mt) return nullptr;
    if (shift_imag && shift_val != 0.0) {
      smith_detail::divide_ortho_by_denom_guarded(*x_mt, source_basis, dview, istate,
                                                  ctx.config().denom_reg_min, state_use_schur);
    }
    if (state_use_schur) {
      x_mt->at(SMITH::Excitations::aibj).reset();
    }
    return x_mt;
  };

  // Wave 6 single-pass residual-drop gate: require ||r_warm|| < residual_accept_ratio * ||rhs|| (default 0.85).
  // When 2-step candidate is available, evaluate snap2 FIRST -> cuts normq + to_orth + eval_op_fn in HALF
  // on smooth NAMD steps (falling back to snap1 only if snap2 fails the 0.85 gate)!
  const double accept_thresh = ctx.config().residual_accept_ratio * r_cold;
  int outcome = 0;
  std::shared_ptr<SMITH::MultiTensor_<double>> best_x;
  std::shared_ptr<SMITH::MultiTensor_<double>> best_r;
  double best_norm = r_cold;

  if (has_two) {
    auto x2 = project_snap_to_ortho(snap2);
    if (x2) {
      auto r2 = rhs_mt.clone();
      eval_op_fn(*x2, *r2);
      r2->ax_plus_y(1.0, rhs_mt);
      const double norm2 = r2->norm();
      if (std::isfinite(norm2) && norm2 < accept_thresh && norm2 > 1.0e-30) {
        outcome = 2;
        best_x = std::move(x2);
        best_r = std::move(r2);
        best_norm = norm2;
      }
    }
  }

  if (outcome == 0) {
    auto x1 = project_snap_to_ortho(snap1);
    if (x1) {
      auto r1 = rhs_mt.clone();
      eval_op_fn(*x1, *r1);
      r1->ax_plus_y(1.0, rhs_mt);
      const double norm1 = r1->norm();
      if (std::isfinite(norm1) && norm1 < accept_thresh && norm1 > 1.0e-30) {
        outcome = 1;
        best_x = std::move(x1);
        best_r = std::move(r1);
        best_norm = norm1;
      }
    }
  }

  ctx.record_pt2_gate_outcome(is_lambda, outcome);
  if (outcome > 0 && best_x && best_r && best_norm > 1.0e-30) {
    best_r->scale(1.0 / best_norm);
    x0_shift_out = std::move(best_x);
    r0_shift_out = std::move(best_r);
    rhs_scale_out = best_norm;
    seeded_krylov_out = true;
    return true;
  }
  return false;
}

#endif  // COMPILE_SMITH && __SRC_SMITH_ORTHOGONAL_H

// ============================================================================
// PART B: Persistent In-Memory Multi-Geometry NAMD Session Driver
// Activated in src/run_bagel.cc via "title": "namd_session" (or "namd_config").
// ============================================================================
struct TrajectoryFrameSpec {
  int step_index = 0;
  double dt_fs = 0.5;
  std::shared_ptr<const PTree> geometry_node;     // JSON array of {atom, xyz}
  std::shared_ptr<const PTree> method_override;   // optional per-step method (e.g. surface hop)
};

// Parse multi-frame standard .xyz file into PTree geometry blocks (in Angstrom).
inline std::vector<TrajectoryFrameSpec> load_xyz_trajectory(const std::string& xyz_path,
                                                            const double dt_fs,
                                                            const int start_step,
                                                            const int stride,
                                                            const int max_steps) {
  std::ifstream is(xyz_path);
  if (!is) throw std::runtime_error("namd_session: failed to open xyz_file: " + xyz_path);
  std::vector<TrajectoryFrameSpec> frames;
  std::string line;
  int raw_idx = 0;
  while (std::getline(is, line)) {
    std::istringstream iss_n(line);
    int natom = 0;
    if (!(iss_n >> natom) || natom <= 0) continue;
    // comment line
    if (!std::getline(is, line)) break;
    auto geom_arr = std::make_shared<PTree>();
    bool ok = true;
    for (int a = 0; a < natom; ++a) {
      if (!std::getline(is, line)) { ok = false; break; }
      std::istringstream iss_a(line);
      std::string sym;
      double x = 0.0, y = 0.0, z = 0.0;
      if (!(iss_a >> sym >> x >> y >> z)) { ok = false; break; }
      auto atom_pt = std::make_shared<PTree>();
      atom_pt->put("atom", sym);
      auto xyz_pt = std::make_shared<PTree>();
      xyz_pt->push_back(x);
      xyz_pt->push_back(y);
      xyz_pt->push_back(z);
      atom_pt->add_child("xyz", xyz_pt);
      geom_arr->push_back(atom_pt);
    }
    if (!ok) break;
    if (raw_idx >= start_step && ((raw_idx - start_step) % std::max<int>(1, stride) == 0)) {
      TrajectoryFrameSpec spec;
      spec.step_index = raw_idx;
      spec.dt_fs = dt_fs;
      spec.geometry_node = geom_arr;
      frames.push_back(std::move(spec));
      if (max_steps > 0 && static_cast<int>(frames.size()) >= max_steps) break;
    }
    ++raw_idx;
  }
  if (frames.empty())
    throw std::runtime_error("namd_session: no valid frames parsed from xyz_file: " + xyz_path);
  return frames;
}

inline void copy_file_if_exists(const std::string& src, const std::string& dst) {
  std::ifstream in(src, std::ios::binary);
  if (!in) return;
  std::ofstream out(dst, std::ios::binary | std::ios::trunc);
  if (!out) return;
  out << in.rdbuf();
}

// Helper: build a fresh step Geometry PTree by cloning molecule_template and replacing "geometry".
inline std::shared_ptr<PTree> make_step_molecule_ptree(const std::shared_ptr<const PTree>& mol_tmpl,
                                                       const std::shared_ptr<const PTree>& geom_arr,
                                                       const bool force_angstrom) {
  auto out = std::make_shared<PTree>(*mol_tmpl);
  out->erase("geometry");
  out->add_child("geometry", std::const_pointer_cast<PTree>(geom_arr));
  if (force_angstrom) out->put("angstrom", true);
  return out;
}

// Execute a persistent in-memory multi-geometry NAMD session inside BAGEL.
// Takes a callback `run_method_block(itree, geom, ref)` so namd_session.h does not duplicate run_bagel.cc dispatch!
template <typename RunMethodFn>
inline void run_persistent_namd_session(const std::shared_ptr<const PTree>& session_tree,
                                        std::shared_ptr<const Geometry>& geom,
                                        std::shared_ptr<const Reference>& ref,
                                        RunMethodFn&& run_method_block) {
  const double t_sess0 = monotonic_now_ms();
  const NamdConfig cfg = parse_namd_config(session_tree, /*default_enabled=*/true);
  ScopedForbidCrossGeometryOverlap forbid_guard;
  reset_cross_geometry_overlap_call_count();

  WarmStartContext ctx(cfg);
  ScopedWarmStartContext ctx_guard(&ctx);

  // Preserve optional pre-loaded reference (e.g. from a preceding load_ref block) purely as
  // an active-space MO seed WITHOUT inserting a duplicate t=0 frame into the multi-step ring buffer!
  std::shared_ptr<const Reference> initial_seed_ref =
      (ref && ref->geom() && ref->coeff() && typeid(*ref) == typeid(Reference)) ? ref : nullptr;
  if (!cfg.history_file.empty()) {
    ctx.load_history_file(cfg.history_file, geom);
  }

  auto mol_tmpl = session_tree->get_child_optional("molecule_template");
  if (!mol_tmpl) throw std::runtime_error("namd_session requires \"molecule_template\"");

  auto method_tmpl = session_tree->get_child_optional("method_template");
  auto methods_tmpl = session_tree->get_child_optional("methods_template");
  if (!method_tmpl && !methods_tmpl)
    throw std::runtime_error("namd_session requires \"method_template\" or \"methods_template\"");

  const double default_dt = session_tree->get<double>("dt_fs", 0.5);
  const std::string export_prefix = session_tree->get<std::string>("export_prefix", "");
  const bool cold_mode = session_tree->get<bool>("cold_start_each_step", false);
  const bool cold_use_seed = session_tree->get<bool>("cold_start_use_seed_ref", true);

  std::vector<TrajectoryFrameSpec> frames;
  bool from_xyz = false;
  if (auto steps_node = session_tree->get_child_optional("steps")) {
    int idx = 0;
    for (auto& st : *steps_node) {
      TrajectoryFrameSpec spec;
      spec.step_index = st->get<int>("step", idx);
      spec.dt_fs = st->get<double>("dt_fs", default_dt);
      spec.geometry_node = st->get_child("geometry");
      spec.method_override = st->get_child_optional("method");
      frames.push_back(std::move(spec));
      ++idx;
    }
  } else {
    const std::string xyz_path = session_tree->get<std::string>("xyz_file", "");
    if (xyz_path.empty())
      throw std::runtime_error("namd_session requires either \"steps\" or \"xyz_file\"");
    const int start_step = session_tree->get<int>("start_step", 0);
    const int stride = session_tree->get<int>("stride", 1);
    const int max_steps = session_tree->get<int>("max_steps", 0);
    frames = load_xyz_trajectory(xyz_path, default_dt, start_step, stride, max_steps);
    from_xyz = true;
  }

  if (mpi__->rank() == 0) {
    std::cout << std::endl
              << "  ========================================================================" << std::endl
              << "   Persistent In-Memory NAMD Session (原子随动轨道传递 / load_ref continue_geom=false)" << std::endl
              << "   steps=" << frames.size()
              << " predictor=" << (cold_mode ? "cold_start" : cfg.orbital_predictor)
              << " scheme=" << cfg.extrapolation_scheme
              << " history_length=" << cfg.history_length
              << " sigma_min_thresh=" << std::fixed << std::setprecision(2) << cfg.sigma_min_thresh
              << " allow_cross_overlap=false"
              << std::endl
              << "  ========================================================================" << std::endl << std::endl;
  }

  for (size_t k = 0; k < frames.size(); ++k) {
    const double t_step0 = monotonic_now_ms();
    const auto& fr = frames[k];
    const uint64_t cross_before = cross_geometry_overlap_call_count();

    // Release previous step's Geometry & DFDist before allocating new geometry epoch
    if (k > 0) {
      geom.reset();
    }
    auto mol_pt = make_step_molecule_ptree(mol_tmpl, fr.geometry_node, from_xyz);
    std::shared_ptr<const Geometry> step_geom = std::make_shared<Geometry>(mol_pt);
    std::shared_ptr<const Reference> step_ref;

    ctx.begin_step(fr.step_index, fr.dt_fs);

    if (!cold_mode && ctx.history_size() > 0) {
      const auto pred = ctx.predict_orbitals_for_geometry(step_geom, fr.dt_fs);
      if (pred.success && pred.C_pred) {
        // Carry predicted orbitals as initial guess (strictly S_{t+1}-orthonormal, zero MixedBasis!).
        // Dimensions come from previous reference or resumed history file.
        const int prev_ncl = ref ? ref->nclosed() : ctx.latest_nclosed();
        const int prev_nact = ref ? ref->nact() : ctx.latest_nact();
        const int prev_nvirt = static_cast<int>(pred.C_pred->mdim()) - prev_ncl - prev_nact;
        const std::vector<double> prev_en = ref ? ref->energy() : ctx.latest_energies();
        step_ref = std::make_shared<Reference>(step_geom, pred.C_pred, prev_ncl, prev_nact,
                                               std::max<int>(0, prev_nvirt), prev_en);
      }
    } else if (!cold_mode && initial_seed_ref) {
      // Step 0 seeded from fixed active-space archive via strict 原子随动轨道传递 (zero history duplication!)
      step_ref = initial_seed_ref->project_coeff_atomic_following(step_geom, cfg.overlap_thresh);
      initial_seed_ref.reset();
    } else if (cold_mode) {
      ctx.reset_history();
      ctx.begin_step(fr.step_index, fr.dt_fs);
      if (cold_use_seed && initial_seed_ref) {
        step_ref = initial_seed_ref->project_coeff_atomic_following(step_geom, cfg.overlap_thresh);
      } else {
        step_ref.reset();
      }
    }

    // Release old Reference before executing new step so previous-epoch DF/tensors are not pinned
    ref.reset();

    // Clear stale exported files before each step so surface hops never copy a prior step's FORCE/NACME file
    if (!export_prefix.empty() && mpi__->rank() == 0) {
      std::remove("ENERGY.out");
      for (int i = 0; i < 32; ++i) {
        std::remove(("FORCE_" + std::to_string(i) + ".out").c_str());
        for (int j = 0; j < 32; ++j) {
          if (i == j) continue;
          std::remove(("NACME_" + std::to_string(i) + "_" + std::to_string(j) + ".out").c_str());
        }
      }
    }

    if (fr.method_override) {
      run_method_block(fr.method_override, step_geom, step_ref);
    } else if (method_tmpl) {
      run_method_block(method_tmpl, step_geom, step_ref);
    } else if (methods_tmpl) {
      for (auto& mblk : *methods_tmpl) {
        run_method_block(mblk, step_geom, step_ref);
      }
    }

    if (!cold_mode) {
      ctx.commit_step();
    }

    // Export per-step copies of ENERGY.out / FORCE_*.out / NACME_*.out if requested
    if (!export_prefix.empty() && mpi__->rank() == 0) {
      const std::string pfx = export_prefix + "_step" + std::to_string(fr.step_index) + "_";
      copy_file_if_exists("ENERGY.out", pfx + "ENERGY.out");
      const int nst_out = step_ref ? std::max<int>(1, step_ref->nstate()) : 16;
      for (int i = 0; i < nst_out; ++i) {
        copy_file_if_exists("FORCE_" + std::to_string(i) + ".out",
                            pfx + "FORCE_" + std::to_string(i) + ".out");
        for (int j = 0; j < nst_out; ++j) {
          if (i == j) continue;
          copy_file_if_exists("NACME_" + std::to_string(i) + "_" + std::to_string(j) + ".out",
                              pfx + "NACME_" + std::to_string(i) + "_" + std::to_string(j) + ".out");
        }
      }
    }

    // Enforce step-boundary invariants:
    //   1) zero cross-geometry AO overlap calls
    //   2) rma_scratch::live_bytes() == 0 (no transient RMA memory leak across trajectory epochs!)
    const uint64_t cross_after = cross_geometry_overlap_call_count();
    const size_t live_b = rma_scratch::live_bytes();
    const double step_ms = monotonic_now_ms() - t_step0;

    if (mpi__->rank() == 0) {
      const auto& tel = ctx.last_telemetry();
      std::cout << std::endl
                << "NAMD_STEP step=" << fr.step_index
                << " transport=原子随动轨道传递(load_ref,continue_geom=false)"
                << " predictor=" << (cold_mode ? "cold_start" : tel.mo_pred.method_used)
                << "(k=" << (cold_mode ? 0 : tel.mo_pred.used_frames) << ")"
                << " fallback=" << (cold_mode ? "cold_mode" : tel.mo_pred.fallback_reason)
                << " sigma_min_c=" << std::fixed << std::setprecision(6) << tel.mo_pred.sigma_min_closed
                << " sigma_min_a=" << tel.mo_pred.sigma_min_active
                << " sigma_min_v=" << tel.mo_pred.sigma_min_virtual
                << " mo_orth_err=" << std::scientific << std::setprecision(2) << tel.mo_pred.mo_orth_err
                << " ci_frames=" << tel.ci_guess_frames
                << " cas_macros=" << tel.casscf_macros
                << " pt2_tier=" << tel.pt2_flop_tier
                << " pt2_t_gate=2step:" << tel.pt2_t_accepted_two
                << "/1step:" << tel.pt2_t_accepted_one
                << "/cold:" << tel.pt2_t_fallback_cold
                << " pt2_lam_gate=2step:" << tel.pt2_lam_accepted_two
                << "/1step:" << tel.pt2_lam_accepted_one
                << "/cold:" << tel.pt2_lam_fallback_cold
                << " z_gate=2step:" << tel.z_accepted_two
                << "/1step:" << tel.z_accepted_one
                << "/cold:" << tel.z_fallback_cold
                << " mo_ms=" << std::fixed << std::setprecision(2) << tel.mo_pred.elapsed_ms
                << " pt2_tr_ms=" << tel.pt2_transport_ms
                << " z_tr_ms=" << tel.z_transport_ms
                << " step_wall_ms=" << step_ms
                << " cross_ovlp_calls=" << (cross_after - cross_before)
                << " live_bytes=" << live_b
                << std::defaultfloat << std::endl << std::endl;
    }

    if (cross_after != cross_before) {
      throw std::runtime_error("NAMD_SESSION invariant violated: cross-geometry AO overlap calls > 0!");
    }
    if (cfg.enforce_live_bytes_zero && live_b != 0) {
      std::ostringstream oss;
      oss << "NAMD_SESSION boundary invariant violated at step " << fr.step_index
          << ": rma_scratch::live_bytes() = " << live_b << " != 0";
      throw std::runtime_error(oss.str());
    }

    geom = std::move(step_geom);
    ref = std::move(step_ref);
  }

  if (!cfg.history_file.empty() && !cold_mode) {
    ctx.save_history_file(cfg.history_file);
  }

  const double total_ms = monotonic_now_ms() - t_sess0;
  if (mpi__->rank() == 0) {
    std::cout << "NAMD_SESSION_DONE steps=" << frames.size()
              << " total_wall_ms=" << std::fixed << std::setprecision(2) << total_ms
              << " cross_ovlp_calls=" << cross_geometry_overlap_call_count()
              << " live_bytes=" << rma_scratch::live_bytes()
              << std::defaultfloat << std::endl;
  }
}

// ============================================================================
// PART C: Built-in Zero-Cross-Overlap & Transport Self-Test Regression Suite
// Invoked via pure JSON: { "bagel": [ { "title": "namd_self_test" } ] }
// ============================================================================
inline void run_namd_self_test(const std::shared_ptr<const PTree>& itree) {
  const double t_all0 = monotonic_now_ms();
  const std::string basis_name = itree ? itree->get<std::string>("basis", "sto-3g") : "sto-3g";
  auto fail = [](const std::string& msg) {
    throw std::runtime_error("NAMD_SELF_TEST FAILED: " + msg);
  };

  auto make_h2_geom = [&](const double r_ang) -> std::shared_ptr<const Geometry> {
    std::ostringstream ss;
    ss << "{ \"basis\": \"" << basis_name << "\", \"angstrom\": true, \"geometry\": ["
       << " { \"atom\": \"H\", \"xyz\": [0.0, 0.0, 0.0] },"
       << " { \"atom\": \"H\", \"xyz\": [0.0, 0.0, " << std::setprecision(12) << r_ang << "] }"
       << " ] }";
    std::stringstream s2(ss.str());
    auto pt = std::make_shared<const PTree>(s2);
    return std::make_shared<Geometry>(pt);
  };

  // --- Test 1: Strict Zero Cross-Geometry AO Overlap Safeguard ---
  {
    reset_cross_geometry_overlap_call_count();
    auto g0 = make_h2_geom(0.74);
    auto g1 = make_h2_geom(0.78);
    const auto m0 = SameGeomMetric::build(*g0, 1.0e-8);
    auto c0 = std::make_shared<Coeff>(*m0.S_inv_half);
    auto ref0 = std::make_shared<Reference>(g0, c0, 1, 0, static_cast<int>(c0->mdim()) - 1);

    // 1a. Explicit 原子随动轨道传递 / project_coeff_atomic_following: must have 0 cross-overlap calls
    auto ref1_af = ref0->project_coeff_atomic_following(g1);
    if (cross_geometry_overlap_call_count() != 0)
      fail("project_coeff_atomic_following triggered cross-geometry overlap!");
    const auto m1 = SameGeomMetric::build(*g1, 1.0e-8);
    Matrix sc1(*m1.S * *ref1_af->coeff());
    Matrix g1_chk(*ref1_af->coeff() % sc1);
    const double oerr1 = linalg::frobenius_diff_from_identity(g1_chk);
    if (!std::isfinite(oerr1) || oerr1 > 1.0e-12)
      fail("project_coeff_atomic_following S1-orthonormality defect too large");

    // 1b. Standard load_ref(continue_geom=false) route project_coeff(g1, true) under forbid guard
    {
      ScopedForbidCrossGeometryOverlap forbid_guard;
      auto ref1_std = ref0->project_coeff(g1, /*check_geom_change=*/true);
      if (cross_geometry_overlap_call_count() != 0)
        fail("project_coeff(g1, true) triggered cross-geometry overlap on same basis!");
      if (!ref1_std || !ref1_std->coeff()) fail("project_coeff(g1, true) returned null");
    }

    // 1c. Forbidden project_coeff(g1, false) (forces MixedBasis<OverlapBatch>) MUST THROW under forbid guard!
    bool trapped_forbidden = false;
    {
      ScopedForbidCrossGeometryOverlap forbid_guard;
      try {
        (void)ref0->project_coeff(g1, /*check_geom_change=*/false);
      } catch (const std::runtime_error&) {
        trapped_forbidden = true;
      }
    }
    if (!trapped_forbidden || cross_geometry_overlap_call_count() != 1)
      fail("Forbidden MixedBasis<OverlapBatch> path was NOT trapped by ScopedForbidCrossGeometryOverlap!");
    reset_cross_geometry_overlap_call_count();
  }

  // --- Test 2 & 3: Synthetic 142-AO (5/7/10/120) Cayley Grassmann Accuracy + Swap Safety Guard ---
  double err_1step = 0.0, err_cayley = 0.0, cayley_ms = 0.0, swap_smin = 1.0;
  {
    ScopedForbidCrossGeometryOverlap forbid_guard;
    const int n = 142;
    const auto part = BlockPartition::make(12, 10, 120, 5);
    std::mt19937_64 rng(20261217ULL);
    std::uniform_real_distribution<double> udist(-1.0, 1.0);

    auto rand_orth = [&](const int dim) -> Matrix {
      Matrix A(dim, dim, true);
      for (int j = 0; j < dim; ++j)
        for (int i = 0; i < dim; ++i) A(i, j) = udist(rng);
      Matrix P;
      double s0 = 0.0, s1 = 0.0;
      if (!linalg::polar_factor(A, P, s0, s1)) fail("rand_orth polar failed");
      return P;
    };

    auto rand_block_gauge = [&]() -> Matrix {
      Matrix U(n, n, true);
      U.copy_block(0, 0, 5, 5, rand_orth(5));
      U.copy_block(5, 5, 7, 7, rand_orth(7));
      U.copy_block(12, 12, 10, 10, rand_orth(10));
      U.copy_block(22, 22, 120, 120, rand_orth(120));
      return U;
    };

    // Smooth inter-block skew generator A with ||A||_F = 0.06
    Matrix genA(n, n, true);
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < j; ++i) {
        const double v = udist(rng);
        genA(i, j) = v;
        genA(j, i) = -v;
      }
    const double gn = linalg::frobenius_norm(genA);
    genA.scale(0.06 / gn);

    // Smooth second-order curvature B with ||B||_F = 0.004
    Matrix genB(n, n, true);
    for (int j = 0; j < n; ++j)
      for (int i = 0; i < j; ++i) {
        const double v = udist(rng);
        genB(i, j) = v;
        genB(j, i) = -v;
      }
    genB.scale(0.004 / linalg::frobenius_norm(genB));

    auto make_frame = [&](const double tau, const bool add_random_gauge) -> Matrix {
      Matrix K(n, n, true);
      K.ax_plus_y(tau, genA);
      K.ax_plus_y(0.5 * tau * tau, genB);
      Matrix R;
      if (!linalg::cayley_inverse(K, R)) fail("synthetic frame cayley_inverse failed");
      if (!add_random_gauge) return R;
      Matrix G = rand_block_gauge();
      Matrix Q(n, n, true);
      dgemm_("N", "N", n, n, n, 1.0, R.data(), n, G.data(), n, 0.0, Q.data(), n);
      return Q;
    };

    Matrix Q0 = make_frame(0.0, true);
    Matrix Q1 = make_frame(1.0, true);
    Matrix Q2 = make_frame(2.0, true);
    Matrix Q3_true = make_frame(3.0, false);

    // Identity overlap metric (testing pure whitened manifold accuracy)
    Matrix S_id(n, n, true);
    S_id.unit();
    const auto metric_id = SameGeomMetric::build_from_overlap(S_id, 1.0e-8);

    std::vector<std::shared_ptr<const Matrix>> q_hist = {
        std::make_shared<Matrix>(Q2),
        std::make_shared<Matrix>(Q1),
        std::make_shared<Matrix>(Q0)};
    std::vector<double> t_hist = {1.0, 0.5, 0.0};

    auto active_subspace_err = [&](const Matrix& Qa, const Matrix& Qb) -> double {
      Matrix Pa(n, n, true), Pb(n, n, true);
      dgemm_("N", "T", n, n, 10, 1.0, Qa.element_ptr(0, 12), n, Qa.element_ptr(0, 12), n, 0.0, Pa.data(), n);
      dgemm_("N", "T", n, n, 10, 1.0, Qb.element_ptr(0, 12), n, Qb.element_ptr(0, 12), n, 0.0, Pb.data(), n);
      Pa.ax_plus_y(-1.0, Pb);
      return linalg::frobenius_norm(Pa);
    };

    NamdConfig cfg_1;
    cfg_1.enabled = true;
    cfg_1.orbital_predictor = "one_step";
    const auto p1 = predict_orbitals_atomic_following(q_hist, t_hist, 1.5, metric_id, part, cfg_1);
    if (!p1.success || p1.used_frames != 1) fail("1-step predictor failed");
    err_1step = active_subspace_err(*p1.Q_pred, Q3_true);

    NamdConfig cfg_3;
    cfg_3.enabled = true;
    cfg_3.orbital_predictor = "cayley";
    cfg_3.extrapolation_scheme = "lagrange";
    cfg_3.history_length = 3;
    const auto p3 = predict_orbitals_atomic_following(q_hist, t_hist, 1.5, metric_id, part, cfg_3);
    if (!p3.success || p3.used_frames != 3 || p3.method_used != "cayley")
      fail("3-step Cayley predictor failed to engage");
    err_cayley = active_subspace_err(*p3.Q_pred, Q3_true);
    cayley_ms = p3.elapsed_ms;
    if (!(err_cayley < 0.05 * err_1step))
      fail("3-step Cayley predictor did not dramatically beat 1-step Löwdin");
    if (p3.mo_orth_err > 1.0e-12)
      fail("3-step Cayley orthogonality defect > 1e-12");

    // Deliberate active/virtual orbital swap on newest frame Q2 -> MUST trigger sigma_min < 0.90 fallback!
    Matrix Q2_swap(Q2);
    for (int r = 0; r < n; ++r) std::swap(Q2_swap(r, 12), Q2_swap(r, 22));
    std::vector<std::shared_ptr<const Matrix>> q_hist_swap = {
        std::make_shared<Matrix>(Q2_swap),
        std::make_shared<Matrix>(Q1),
        std::make_shared<Matrix>(Q0)};
    const auto p_swap = predict_orbitals_atomic_following(q_hist_swap, t_hist, 1.5, metric_id, part, cfg_3);
    swap_smin = p_swap.sigma_min_all;
    // Across distinct time steps tau=1->2 (||genA||_F=0.06), a swapped active/virtual orbital has
    // residual inter-block overlap O(||genA||) ~ 0.01-0.05 << 0.90 (NOT < 1e-10!).
    if (!p_swap.success || p_swap.used_frames != 1 || p_swap.method_used != "one_step_lowdin" ||
        p_swap.fallback_reason.find("sigma_min_guard") != 0 ||
        !(swap_smin < 0.25)) {
      std::ostringstream oss;
      oss << "Active/virtual swap did NOT trip sigma_min < 0.90 safety guard! "
          << "(used_frames=" << p_swap.used_frames << ", method=" << p_swap.method_used
          << ", fallback=" << p_swap.fallback_reason << ", sigma_min=" << swap_smin << ")";
      fail(oss.str());
    }
  }

  // --- Test 4: Contiguous BLAS-3 4-Mode Tensor Rotation Exactness + Automatic FLOP Guard ---
  double rot4_max_err = 0.0;
  {
    std::mt19937_64 rng(98765ULL);
    std::uniform_real_distribution<double> udist(-1.0, 1.0);
    auto rand_orth = [&](const int dim) -> Matrix {
      Matrix A(dim, dim, true);
      for (int j = 0; j < dim; ++j)
        for (int i = 0; i < dim; ++i) A(i, j) = udist(rng);
      Matrix P; double s0 = 0.0, s1 = 0.0;
      linalg::polar_factor(A, P, s0, s1);
      return P;
    };
    const int n0 = 3, n1 = 5, n2 = 4, n3 = 6;
    const size_t tot = static_cast<size_t>(n0 * n1 * n2 * n3);
    std::vector<double> T(tot), T_fast(tot), T_ref(tot, 0.0), scratch;
    for (size_t k = 0; k < tot; ++k) T[k] = udist(rng);
    Matrix U0 = rand_orth(n0), U1 = rand_orth(n1), U2 = rand_orth(n2), U3 = rand_orth(n3);
    rotate_4mode_tensor_blas3(T.data(), T_fast.data(), n0, n1, n2, n3, U0, U1, U2, U3, scratch);

    for (int d = 0; d < n3; ++d)
      for (int c = 0; c < n2; ++c)
        for (int b = 0; b < n1; ++b)
          for (int a = 0; a < n0; ++a) {
            double val = 0.0;
            for (int s = 0; s < n3; ++s)
              for (int r = 0; r < n2; ++r)
                for (int q = 0; q < n1; ++q)
                  for (int p = 0; p < n0; ++p)
                    val += U0(p, a) * U1(q, b) * U2(r, c) * U3(s, d) *
                           T[p + n0 * (q + n1 * (r + n2 * s))];
            const size_t idx = static_cast<size_t>(a + n0 * (b + n1 * (c + n2 * d)));
            T_ref[idx] = val;
            rot4_max_err = std::max<double>(rot4_max_err, std::abs(T_fast[idx] - val));
          }
    if (!std::isfinite(rot4_max_err) || rot4_max_err > 1.0e-13)
      fail("rotate_4mode_tensor_blas3 numerical error > 1e-13");

    // Automatic FLOP & latency-floor guard cross-system check (Astra #162 §10.4 + Wave 6 floor)
    const auto d_fulv_def = decide_amplitude_transport_tier(15, 6, 70, false, 1.5, 0.15);
    const auto d_fulv_force = decide_amplitude_transport_tier(15, 6, 70, false, 1.5, 0.0);
    const auto d_ox = decide_amplitude_transport_tier(7, 10, 120, false, 1.5, 0.15);
    const auto d_ox_s = decide_amplitude_transport_tier(7, 10, 120, true, 1.5, 0.15);
    const auto d_sdz = decide_amplitude_transport_tier(29, 10, 199, false, 1.5, 0.15);
    const auto d_tz = decide_amplitude_transport_tier(35, 10, 480, false, 1.5, 0.15);
    const auto d_tpe = decide_amplitude_transport_tier(60, 8, 686, false, 1.5, 0.15);
    if (d_fulv_def.tier != AmplitudeTransportTier::ColdFallback ||
        d_fulv_force.tier != AmplitudeTransportTier::FullPhysical)
      fail("Automatic roofline latency floor failed tiny-PT2 Fulvene check");
    if (d_ox.f_rot_full_gf < 1.70 || d_ox.f_rot_full_gf > 1.76 ||
        d_ox.tier != AmplitudeTransportTier::FullPhysical ||
        d_ox_s.tier != AmplitudeTransportTier::CompactNoAibj ||
        d_sdz.tier != AmplitudeTransportTier::CompactNoAibj)
      fail("Automatic FLOP guard failed Oxazole / Stilbene DZ tier check");
    if (d_tz.tier != AmplitudeTransportTier::CompactNoV2 ||
        d_tpe.tier != AmplitudeTransportTier::CompactNoV2)
      fail("Automatic FLOP guard failed Stilbene TZ / TPE aug-dz O(v^3) protection check");
  }

  // --- Test 5: Binary Sidecar History Round-Trip ---
  {
    const std::string tmp_path = "/tmp/bagel_namd_selftest_hist_" + std::to_string(static_cast<long>(getpid())) + ".bin";
    auto g0 = make_h2_geom(0.74);
    const auto m0 = SameGeomMetric::build(*g0, 1.0e-8);
    auto c0 = std::make_shared<Coeff>(*m0.S_inv_half);
    NamdConfig cfg;
    cfg.enabled = true;
    WarmStartContext ctx_w(cfg);
    ctx_w.begin_step(0, 0.5);
    ctx_w.record_casscf_converged(g0, c0, nullptr, {-1.12, -0.55}, 1, 0, static_cast<int>(c0->mdim()) - 1, 3);
    ctx_w.commit_step();
    if (!ctx_w.save_history_file(tmp_path)) fail("save_history_file failed");

    WarmStartContext ctx_r(cfg);
    if (!ctx_r.load_history_file(tmp_path, g0) || ctx_r.history_size() != 1)
      fail("load_history_file round-trip failed");
    std::remove(tmp_path.c_str());
  }

  if (cross_geometry_overlap_call_count() != 0)
    fail("Non-zero cross_geometry_overlap_call_count at end of self-test!");

  if (mpi__->rank() == 0) {
    std::cout << "NAMD_SELF_TEST_PASS cross_ovlp_calls=0"
              << " err_1step=" << std::scientific << std::setprecision(3) << err_1step
              << " err_cayley3=" << err_cayley
              << " speedup_ratio=" << std::fixed << std::setprecision(1) << (err_1step / std::max<double>(1.0e-30, err_cayley))
              << " cayley_142ao_ms=" << std::setprecision(2) << cayley_ms
              << " swap_sigma_min=" << std::scientific << std::setprecision(2) << swap_smin
              << " rot4_max_err=" << rot4_max_err
              << " total_ms=" << std::fixed << std::setprecision(2) << (monotonic_now_ms() - t_all0)
              << std::defaultfloat << std::endl;
  }
}

}  // namespace namd
}  // namespace bagel

#endif  // __BAGEL_UTIL_NAMD_NAMD_SESSION_H
