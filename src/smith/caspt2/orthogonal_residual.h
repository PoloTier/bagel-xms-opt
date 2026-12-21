//
// Exact Pure-Orthogonal Inter-Sector-Only SS-SR XMS-CASPT2 Residual Operator (Phase 5B A1)
//
// Mathematical formulation (zero approximation, exact adjoint M^T G D = G D M):
//   In BAGEL's semicanonical SS-SR orthogonal basis (diagonal closed/virtual Fock,
//   unrestricted dense symmetric active Fock, imaginary shift eta):
//     (M x)_K = (d_K^2 + eta^2) x_K + [d_K * e_loc * x_K for aibj]
//               + G_K^{-1} sum_{L != K} C_{KL} (D_L x_L)
//   where C_{KL} = (R^T A^{red} R)_{KL} = C_{LK}^T across all 13 Fock inter-sector edges:
//     - Group 1 (3 edges): aibj <-> {arbi, airj, airs}   (also supports Tile-Streamed A1-Schur!)
//     - Group 2 (1 edge):  arbi <-> arbs                 (adaptive c<a vs c>=a FLOP factorization)
//     - Group 3 (1 edge):  airj <-> risj                 (adaptive v<a vs v>=a FLOP factorization)
//     - Group 4 (1 edge):  arbi <-> airs                 (fused 2*rx*a x rxh via Y_x * Z_xh)
//     - Group 5 (1 edge):  airj <-> airs                 (fused 2*rh*a x rxh)
//     - Group 6 (3 edges): {arbs, airs, arbi} <-> arst   (ONE Z_xxh in + ONE Z_xxh^T out + shared W_tr_xxh)
//     - Group 7 (3 edges): {risj, airs, airj} <-> rist   (ONE Z_xhh in + ONE Z_xhh^T out + shared W_tr_xhh)
//   Zero Gamma5/Gamma58/rdm4f in iterative solver, zero per-iteration to_red/to_orth,
//   zero full-sector copies of {aibj, arbs, arbi, airj}, retained-rank compressed (r_K <= d_K),
//   strict nullspace zeroing, and single persistent inner OpenMP region.
//
#ifndef BAGEL_SMITH_CASPT2_ORTHOGONAL_RESIDUAL_H
#define BAGEL_SMITH_CASPT2_ORTHOGONAL_RESIDUAL_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <src/smith/denom.h>
#include <src/smith/indexrange.h>
#include <src/smith/multitensor.h>
#include <src/smith/orthogonal.h>
#include <src/smith/smith_opt_config.h>
#include <src/smith/tensor.h>
#include <src/smith/caspt2/aibj_stream.h>
#include <src/smith/caspt2/denominator_view.h>
#include <src/smith/caspt2/orthogonal_scratch.h>
#include <src/util/parallel/xms_memory_budget.h>
#include <src/util/f77.h>
#include <src/util/parallel/mpi_interface.h>
#include <src/util/parallel/rmawindow.h>
#include <src/util/parallel/thread_budget.h>

namespace bagel {
namespace SMITH {
namespace CASPT2 {

class OrthogonalResidualContext {
 public:
  struct SectorAxisInfo {
    size_t nblk;
    size_t total;
    std::vector<size_t> off;   // local 0-based offset within axis
    std::vector<size_t> goff;  // global MO offset (for eig_ lookup)
    std::vector<size_t> sz;
    SectorAxisInfo() : nblk(0), total(0) {}
  };

  struct IntermBlockSlice {
    size_t b0;        // block index in interm_[iext]
    size_t n0;        // block size in interm_[iext]
    size_t o0;        // global offset in [0, full_dim)
    size_t ret_beg;   // starting retained index for first retained entry (if contiguous)
    // Per-local-index mapping: local j in [0, n0) -> retained index in [0, r_K), or kNullIdx if discarded
    std::vector<size_t> local_to_ret;
    bool has_any_ret;
    IntermBlockSlice() : b0(0), n0(0), o0(0), ret_beg(0), has_any_ret(false) {}
  };

  struct SectorTileMap {
    int rank;
    size_t nb[4];
    std::vector<size_t> phys_off;  // flat col-major over (b0, b1, b2, b3)
    SectorTileMap() : rank(0) {
      nb[0] = nb[1] = nb[2] = nb[3] = 1;
    }
    inline size_t off2(size_t b0, size_t b1) const {
      return phys_off[b0 + nb[0] * b1];
    }
    inline size_t off3(size_t b0, size_t b1, size_t b2) const {
      return phys_off[b0 + nb[0] * (b1 + nb[1] * b2)];
    }
    inline size_t off4(size_t b0, size_t b1, size_t b2, size_t b3) const {
      return phys_off[b0 + nb[0] * (b1 + nb[1] * (b2 + nb[2] * b3))];
    }
  };

  enum : size_t { kNullIdx = ~static_cast<size_t>(0) };

 private:
  bool ready_ = false;
  int istate_ = 0;
  size_t nc_ = 0;
  size_t na_ = 0;
  size_t nv_ = 0;
  double e0_ = 0.0;
  double e0loc_ = 0.0;
  double shift2_ = 0.0;
  double max_ovlp_cond_ = 1.0;

  SectorAxisInfo ax_c_;
  SectorAxisInfo ax_v_;
  std::vector<double> eig_c_;
  std::vector<double> eig_v_;

  // Per-sector (0..6) retained active metadata & compact index maps
  std::array<SectorRetainedMeta, 7> meta_;
  std::array<size_t, 7> rdim_;
  std::array<size_t, 7> fdim_;
  std::array<std::vector<double>, 7> phi_ret_;     // length r_K
  std::array<std::vector<size_t>, 7> ret_rows_;    // length r_K -> full row in [0, d_K)
  std::array<std::vector<IntermBlockSlice>, 7> interm_slices_;
  std::array<SectorTileMap, 8> tmap_;

  // Off-diagonal Fock blocks (col-major)
  std::vector<double> F_cx_;  // nc x na
  std::vector<double> F_xa_;  // na x nv
  std::vector<double> F_ca_;  // nc x nv
  bool f_ca_nonzero_ = true;

  // Retained-row Y_K (r_K x d_K) and Z_K = Y_K * S_K (r_K x d_K), all col-major!
  std::vector<double> Y_x_, Y_h_, Y_xx_, Y_hh_, Y_xh_, Y_xxh_, Y_xhh_;
  std::vector<double> Z_x_, Z_h_, Z_xx_, Z_hh_, Z_xh_, Z_xxh_, Z_xhh_;

  // Precomputed compact coupling matrices (all col-major)
  // Group 1 (aibj <-> arbi, airj, airs)
  std::vector<double> M_cx_arbi_;     // nc x rx
  std::vector<double> M_xa_airj_;     // nv x rh
  std::vector<double> v_airs_aibj_;   // rxh

  // Group 2 (arbi <-> arbs)
  bool fuse_fcx_arbs_arbi_ = false;
  std::vector<double> K_arbs_arbi_;       // (rx*na) x rxx
  std::vector<double> K_arbs_arbi_sw_;    // (rx*na) x rxx
  std::vector<double> W_arbs_arbi_;       // (rx*nc) x rxx  (when fuse_fcx_arbs_arbi_)
  std::vector<double> W_arbs_arbi_sw_;    // (rx*nc) x rxx  (when fuse_fcx_arbs_arbi_)

  // Group 3 (airj <-> risj)
  std::vector<double> K_risj_airj_;       // (rh*na) x rhh
  std::vector<double> K_risj_airj_sw_;    // (rh*na) x rhh

  // Group 4 (arbi <-> airs): stacked [KA4; KB4] of shape (2*rx*na) x rxh
  std::vector<double> K_airs_arbi_;       // (2*rx*na) x rxh

  // Group 5 (airj <-> airs): stacked [KA5; KB5] of shape (2*rh*na) x rxh
  std::vector<double> K_airs_airj_;       // (2*rh*na) x rxh

  // Group 6 (arst <-> arbs, airs, arbi)
  std::vector<double> W_tr_xxh_;          // rxxh x na
  std::vector<double> W_arbi_arst_;       // rxxh x rx
  std::vector<double> P_airs_tr_;         // (na*na) x rxh

  // Group 7 (rist <-> risj, airs, airj)
  std::vector<double> W_tr_xhh_risj_;     // rxhh x na
  std::vector<double> W_airj_rist_;       // rxhh x rh

  // Virtual pair task list: (vb1, vb3) with 0 <= vb1 <= vb3 < ax_v_.nblk
  std::vector<std::pair<size_t, size_t>> v_pairs_;
  // Closed pair task list: (cb0, cb2) with 0 <= cb0 <= cb2 < ax_c_.nblk
  std::vector<std::pair<size_t, size_t>> c_pairs_;

  // Reusable per-state workspace across Krylov iterations (zero malloc/page-fault per iter!)
  struct ApplyWorkspace {
    std::vector<double> dx_risj, yr_risj;
    std::vector<double> dx_airs, yr_airs;
    std::vector<double> dx_arst, yr_arst;
    std::vector<double> dx_rist, yr_rist;
    std::vector<double> m_airs, s_ca_aibj;
    std::vector<double> Q_arst, q_tr_arst, q_arbi;
    std::vector<double> U_arst, v_tr_arst, t_arbi_ca;
    std::vector<double> Q_rist, q_tr_risj, q_airj;
    std::vector<double> U_rist, v_tr_rist, t_airj_ca;
    std::vector<double> T_arst_arbs_1, T_arst_arbs_2, T_arbs_f;
    std::vector<double> T_risj_airj;
    std::vector<double> S3_risj, Y3_a, Y3_b;
    std::vector<double> T_airs_arbi, T_airs_airj;
    std::vector<double> S_arbi_airs, S_airj_airs;
    std::vector<std::vector<double>> dx_airj_v;
    std::vector<std::vector<double>> yr_airj_v;

    void clear_and_release() {
      auto drop = [](std::vector<double>& v) { std::vector<double>().swap(v); };
      drop(dx_risj); drop(yr_risj);
      drop(dx_airs); drop(yr_airs);
      drop(dx_arst); drop(yr_arst);
      drop(dx_rist); drop(yr_rist);
      drop(m_airs); drop(s_ca_aibj);
      drop(Q_arst); drop(q_tr_arst); drop(q_arbi);
      drop(U_arst); drop(v_tr_arst); drop(t_arbi_ca);
      drop(Q_rist); drop(q_tr_risj); drop(q_airj);
      drop(U_rist); drop(v_tr_rist); drop(t_airj_ca);
      drop(T_arst_arbs_1); drop(T_arst_arbs_2); drop(T_arbs_f);
      drop(T_risj_airj);
      drop(S3_risj); drop(Y3_a); drop(Y3_b);
      drop(T_airs_arbi); drop(T_airs_airj);
      drop(S_arbi_airs); drop(S_airj_airs);
      std::vector<std::vector<double>>().swap(dx_airj_v);
      std::vector<std::vector<double>>().swap(yr_airj_v);
    }
  };
  mutable ApplyWorkspace ws_;

  // Reusable multi-RHS workspace for Wave 6 Block-LinearRM (chunked B <= 4, released by release_workspace())
  struct MultiRhsWorkspace {
    std::vector<std::vector<double>> dx_arst_v, yr_arst_v, Q_arst_v, U_arst_v;
    std::vector<std::vector<double>> q_tr_arst_v, v_tr_arst_v, q_arbi_v, t_arbi_ca_v;
    std::vector<std::vector<double>> T_arst_arbs_1_v, T_arst_arbs_2_v, T_arbs_f_v;
    std::vector<std::vector<double>> dx_airs_v, yr_airs_v, m_airs_v, s_ca_v;
    std::vector<std::vector<double>> T_airs_arbi_v, T_airs_airj_v, S_arbi_airs_v, S_airj_airs_v;
    std::vector<std::vector<double>> dx_airj_v, yr_airj_v;
    std::vector<std::vector<double>> dx_rist_c, yr_rist_c, Q_rist_c, U_rist_c;
    std::vector<std::vector<double>> q_tr_risj_c, v_tr_rist_c, q_airj_c, t_airj_ca_c;
    std::vector<std::vector<double>> dx_risj_c, yr_risj_c, T_risj_airj_c, S3_risj_c, Y3_a_c, Y3_b_c;

    void clear_and_release() {
      auto drop2 = [](std::vector<std::vector<double>>& v) {
        std::vector<std::vector<double>>().swap(v);
      };
      drop2(dx_arst_v); drop2(yr_arst_v); drop2(Q_arst_v); drop2(U_arst_v);
      drop2(q_tr_arst_v); drop2(v_tr_arst_v); drop2(q_arbi_v); drop2(t_arbi_ca_v);
      drop2(T_arst_arbs_1_v); drop2(T_arst_arbs_2_v); drop2(T_arbs_f_v);
      drop2(dx_airs_v); drop2(yr_airs_v); drop2(m_airs_v); drop2(s_ca_v);
      drop2(T_airs_arbi_v); drop2(T_airs_airj_v); drop2(S_arbi_airs_v); drop2(S_airj_airs_v);
      drop2(dx_airj_v); drop2(yr_airj_v);
      drop2(dx_rist_c); drop2(yr_rist_c); drop2(Q_rist_c); drop2(U_rist_c);
      drop2(q_tr_risj_c); drop2(v_tr_rist_c); drop2(q_airj_c); drop2(t_airj_ca_c);
      drop2(dx_risj_c); drop2(yr_risj_c); drop2(T_risj_airj_c); drop2(S3_risj_c);
      drop2(Y3_a_c); drop2(Y3_b_c);
    }
  };
  mutable MultiRhsWorkspace mws_;

  struct ThreadScratch {
    std::vector<double> t0, t1, t2, t3, t4, t5, t6, t7;
    std::vector<double> H01, H10, dxd01, dxd10, that01, that10;
    std::vector<double> aux0, aux1, aux2, aux3, aux4, aux5;
    std::vector<double> s_ca_loc, t_airj_ca_loc;

    void prepare(const ortho_scratch::Plan& p) {
      // Allocate once at the maximum capacity. A later resize must never
      // trigger geometric growth or coexist with a previous backing store.
      std::vector<double>* tile[] = {&t0,&t1,&t2,&t3,&t4,&t5,&t6,&t7};
      std::vector<double>* aux[] = {&aux0,&aux1,&aux2,&aux3,&aux4};
      for (size_t i = 0; i < p.tile.size(); ++i) tile[i]->resize(p.tile[i]);
      for (size_t i = 0; i < p.aux.size(); ++i) aux[i]->resize(p.aux[i]);
      for (auto* buf : {&H01,&dxd01,&that01}) buf->resize(p.forward);
      for (auto* buf : {&H10,&dxd10,&that10}) buf->resize(p.reverse);
    }
  };

  static inline void call_dgemm(const char* ta, const char* tb,
                                size_t m, size_t n, size_t k,
                                double alpha, const double* A, size_t lda,
                                const double* B, size_t ldb,
                                double beta, double* C, size_t ldc) {
    if (m == 0 || n == 0) return;
    if (k == 0) {
      if (beta == 0.0) {
        for (size_t j = 0; j < n; ++j)
          std::fill_n(C + j * ldc, m, 0.0);
      } else if (beta != 1.0) {
        for (size_t j = 0; j < n; ++j) {
          double* col = C + j * ldc;
          for (size_t i = 0; i < m; ++i) col[i] *= beta;
        }
      }
      return;
    }
    const int mi = static_cast<int>(m);
    const int ni = static_cast<int>(n);
    const int ki = static_cast<int>(k);
    const int ldai = static_cast<int>(lda);
    const int ldbi = static_cast<int>(ldb);
    const int ldci = static_cast<int>(ldc);
    ::dgemm_(ta, tb, &mi, &ni, &ki, &alpha, A, &ldai, B, &ldbi, &beta, C, &ldci);
  }

  static void build_axis_info(const IndexRange& ir, SectorAxisInfo& out) {
    out.nblk = static_cast<size_t>(ir.nblock());
    out.total = static_cast<size_t>(ir.size());
    out.off.resize(out.nblk);
    out.goff.resize(out.nblk);
    out.sz.resize(out.nblk);
    size_t acc = 0;
    for (size_t b = 0; b < out.nblk; ++b) {
      const Index& idx = ir.range(static_cast<int>(b));
      out.off[b] = acc;
      out.goff[b] = static_cast<size_t>(idx.offset());
      out.sz[b] = static_cast<size_t>(idx.size());
      acc += out.sz[b];
    }
  }

  // Build SectorTileMap from DenominatorView::sector(istate, iext) by matching block offsets.
  static bool build_sector_tile_map(const DenomSectorDesc& sec,
                                    const std::vector<size_t>& ax0_goff,
                                    const std::vector<size_t>* ax1_goff,
                                    const std::vector<size_t>* ax2_goff,
                                    const std::vector<size_t>* ax3_goff,
                                    SectorTileMap& out) {
    if (sec.empty_dummy) return false;
    out.rank = sec.rank;
    out.nb[0] = ax0_goff.size();
    out.nb[1] = ax1_goff ? ax1_goff->size() : 1;
    out.nb[2] = ax2_goff ? ax2_goff->size() : 1;
    out.nb[3] = ax3_goff ? ax3_goff->size() : 1;
    const size_t tot = out.nb[0] * out.nb[1] * out.nb[2] * out.nb[3];
    out.phys_off.assign(tot, static_cast<size_t>(kNullIdx));
    auto find_idx = [](const std::vector<size_t>& arr, size_t val) -> size_t {
      for (size_t k = 0; k < arr.size(); ++k)
        if (arr[k] == val) return k;
      return kNullIdx;
    };
    for (size_t i = 0; i < sec.blocks.size(); ++i) {
      const DenomBlockDesc& b = sec.blocks[i];
      const size_t i0 = find_idx(ax0_goff, static_cast<size_t>(b.off[0]));
      const size_t i1 = ax1_goff ? find_idx(*ax1_goff, static_cast<size_t>(b.off[1])) : 0;
      const size_t i2 = ax2_goff ? find_idx(*ax2_goff, static_cast<size_t>(b.off[2])) : 0;
      const size_t i3 = ax3_goff ? find_idx(*ax3_goff, static_cast<size_t>(b.off[3])) : 0;
      if (i0 == kNullIdx || i1 == kNullIdx || i2 == kNullIdx || i3 == kNullIdx)
        return false;
      out.phys_off[i0 + out.nb[0] * (i1 + out.nb[1] * (i2 + out.nb[2] * i3))] = b.phys_off;
    }
    for (size_t k = 0; k < tot; ++k)
      if (out.phys_off[k] == kNullIdx) return false;
    return true;
  }

  static void unpack_mat2(const Tensor_<double>& ten, const IndexRange& r0, const IndexRange& r1,
                          std::vector<double>& out) {
    const size_t d0 = static_cast<size_t>(r0.size());
    const size_t d1 = static_cast<size_t>(r1.size());
    const size_t o0 = static_cast<size_t>(r0.front().offset());
    const size_t o1 = static_cast<size_t>(r1.front().offset());
    out.assign(d0 * d1, 0.0);
    for (const auto& b1 : r1) {
      const size_t n1 = static_cast<size_t>(b1.size());
      const size_t p1 = static_cast<size_t>(b1.offset()) - o1;
      for (const auto& b0 : r0) {
        const size_t n0 = static_cast<size_t>(b0.size());
        const size_t p0 = static_cast<size_t>(b0.offset()) - o0;
        std::unique_ptr<double[]> blk = ten.get_block(b0, b1);
        for (size_t j1 = 0; j1 < n1; ++j1)
          std::copy_n(blk.get() + j1 * n0, n0, out.data() + p0 + d0 * (p1 + j1));
      }
    }
  }

  static void unpack_rdm2(const Tensor_<double>& ten, const IndexRange& act, std::vector<double>& out) {
    const size_t a = static_cast<size_t>(act.size());
    const size_t ao = static_cast<size_t>(act.front().offset());
    out.assign(a * a * a * a, 0.0);
    for (const auto& b3 : act) {
      const size_t n3 = b3.size(), p3 = static_cast<size_t>(b3.offset()) - ao;
      for (const auto& b2 : act) {
        const size_t n2 = b2.size(), p2 = static_cast<size_t>(b2.offset()) - ao;
        for (const auto& b1 : act) {
          const size_t n1 = b1.size(), p1 = static_cast<size_t>(b1.offset()) - ao;
          for (const auto& b0 : act) {
            const size_t n0 = b0.size(), p0 = static_cast<size_t>(b0.offset()) - ao;
            std::unique_ptr<double[]> blk = ten.get_block(b0, b1, b2, b3);
            for (size_t j3 = 0; j3 < n3; ++j3)
              for (size_t j2 = 0; j2 < n2; ++j2)
                for (size_t j1 = 0; j1 < n1; ++j1) {
                  const double* src = blk.get() + n0 * (j1 + n1 * (j2 + n2 * j3));
                  double* dst = out.data() + p0 + a * ((p1 + j1) + a * ((p2 + j2) + a * (p3 + j3)));
                  std::copy_n(src, n0, dst);
                }
          }
        }
      }
    }
  }

  static void unpack_rdm3(const Tensor_<double>& ten, const IndexRange& act, std::vector<double>& out) {
    const size_t a = static_cast<size_t>(act.size());
    const size_t ao = static_cast<size_t>(act.front().offset());
    const size_t a6 = a * a * a * a * a * a;
    out.assign(a6, 0.0);
    for (const auto& b5 : act) {
      const size_t n5 = b5.size(), p5 = static_cast<size_t>(b5.offset()) - ao;
      for (const auto& b4 : act) {
        const size_t n4 = b4.size(), p4 = static_cast<size_t>(b4.offset()) - ao;
        for (const auto& b3 : act) {
          const size_t n3 = b3.size(), p3 = static_cast<size_t>(b3.offset()) - ao;
          for (const auto& b2 : act) {
            const size_t n2 = b2.size(), p2 = static_cast<size_t>(b2.offset()) - ao;
            for (const auto& b1 : act) {
              const size_t n1 = b1.size(), p1 = static_cast<size_t>(b1.offset()) - ao;
              for (const auto& b0 : act) {
                const size_t n0 = b0.size(), p0 = static_cast<size_t>(b0.offset()) - ao;
                std::unique_ptr<double[]> blk = ten.get_block(b0, b1, b2, b3, b4, b5);
                for (size_t j5 = 0; j5 < n5; ++j5)
                  for (size_t j4 = 0; j4 < n4; ++j4)
                    for (size_t j3 = 0; j3 < n3; ++j3)
                      for (size_t j2 = 0; j2 < n2; ++j2)
                        for (size_t j1 = 0; j1 < n1; ++j1) {
                          const double* src = blk.get() + n0 * (j1 + n1 * (j2 + n2 * (j3 + n3 * (j4 + n4 * j5))));
                          double* dst = out.data() + p0 + a * ((p1 + j1) + a * ((p2 + j2)
                                        + a * ((p3 + j3) + a * ((p4 + j4) + a * (p5 + j5)))));
                          std::copy_n(src, n0, dst);
                        }
              }
            }
          }
        }
      }
    }
  }

  // Extract retained rows from MatView shalf (full_dim x full_dim, col-major) -> Y (r_K x full_dim, col-major)
  static void pack_retained_Y(const MatView& shalf, const std::vector<size_t>& rows, std::vector<double>& Y_out) {
    const size_t r = rows.size();
    const size_t n = static_cast<size_t>(shalf.mdim());
    Y_out.assign(r * n, 0.0);
    const double* src = shalf.data();
    const size_t ld = static_cast<size_t>(shalf.ndim());
    for (size_t col = 0; col < n; ++col) {
      const double* scol = src + col * ld;
      double* dcol = Y_out.data() + col * r;
      for (size_t j = 0; j < r; ++j)
        dcol[j] = scol[rows[j]];
    }
  }

  // Compute Z = Y * S where Y is (r x n) col-major, S is (n x n) col-major -> Z is (r x n) col-major
  static void compute_Z(const std::vector<double>& Y, const std::vector<double>& S,
                        size_t r, size_t n, std::vector<double>& Z_out) {
    Z_out.assign(r * n, 0.0);
    call_dgemm("N", "N", r, n, n, 1.0, Y.data(), r, S.data(), n, 0.0, Z_out.data(), r);
  }

  // Gather retained rows of a single external tile (n_ext columns) from x_base, multiplying by
  // D = phi_ret[j] + eo(e) and optionally scaling x in-place by inv_norm!
  inline void gather_dx_tile_3d(int iext, size_t b1, size_t b2,
                                size_t n1, size_t n2,
                                const double* e1_arr, const double* e2_arr,
                                double s1, double s2, double e0_sub,
                                double* x_base, bool do_scale, double inv_norm,
                                double* dst_r_x_n1n2) const {
    const size_t r = rdim_[iext];
    if (r == 0) return;
    const auto& slices = interm_slices_[iext];
    const auto& tm = tmap_[iext];
    const double* phir = phi_ret_[iext].data();
    const size_t next = n1 * n2;
    for (size_t is = 0; is < slices.size(); ++is) {
      const IntermBlockSlice& sl = slices[is];
      double* blk = x_base + tm.off3(sl.b0, b1, b2);
      const size_t n0 = sl.n0;
      if (do_scale) {
        const size_t tot = n0 * next;
#ifdef _OPENMP
        #pragma omp simd
#endif
        for (size_t k = 0; k < tot; ++k) blk[k] *= inv_norm;
      }
      if (!sl.has_any_ret) continue;
      for (size_t j2 = 0; j2 < n2; ++j2) {
        const double v2 = s2 * e2_arr[j2] - e0_sub;
        for (size_t j1 = 0; j1 < n1; ++j1) {
          const double eo = v2 + s1 * e1_arr[j1];
          const size_t col = j1 + n1 * j2;
          const double* scol = blk + n0 * col;
          double* dcol = dst_r_x_n1n2 + r * col;
          for (size_t j0 = 0; j0 < n0; ++j0) {
            const size_t rr = sl.local_to_ret[j0];
            if (rr != kNullIdx)
              dcol[rr] = scol[j0] * (eo + phir[rr]);
          }
        }
      }
    }
  }

  inline void scatter_y_tile_3d(int iext, size_t b1, size_t b2,
                                size_t n1, size_t n2,
                                const double* e1_arr, const double* e2_arr,
                                double s1, double s2, double e0_sub,
                                const double* x_base, const double* yr_r_x_n1n2,
                                double* y_base) const {
    const size_t r = rdim_[iext];
    const auto& slices = interm_slices_[iext];
    const auto& tm = tmap_[iext];
    const double* phir = phi_ret_[iext].data();
    const double s2_eta = shift2_;
    for (size_t is = 0; is < slices.size(); ++is) {
      const IntermBlockSlice& sl = slices[is];
      const size_t off = tm.off3(sl.b0, b1, b2);
      const double* xblk = x_base + off;
      double* yblk = y_base + off;
      const size_t n0 = sl.n0;
      if (!sl.has_any_ret) {
        std::fill_n(yblk, n0 * n1 * n2, 0.0);
        continue;
      }
      for (size_t j2 = 0; j2 < n2; ++j2) {
        const double v2 = s2 * e2_arr[j2] - e0_sub;
        for (size_t j1 = 0; j1 < n1; ++j1) {
          const double eo = v2 + s1 * e1_arr[j1];
          const size_t col = j1 + n1 * j2;
          const double* xcol = xblk + n0 * col;
          double* ycol = yblk + n0 * col;
          const double* yrcol = yr_r_x_n1n2 + r * col;
          for (size_t j0 = 0; j0 < n0; ++j0) {
            const size_t rr = sl.local_to_ret[j0];
            if (rr != kNullIdx) {
              const double d = eo + phir[rr];
              ycol[j0] = (d * d + s2_eta) * xcol[j0] + yrcol[rr];
            } else {
              ycol[j0] = 0.0;
            }
          }
        }
      }
    }
  }

  inline void gather_dx_tile_2d(int iext, size_t b1, size_t n1,
                                const double* e1_arr, double s1, double e0_sub,
                                double* x_base, bool do_scale, double inv_norm,
                                double* dst_r_x_n1) const {
    const size_t r = rdim_[iext];
    if (r == 0) return;
    const auto& slices = interm_slices_[iext];
    const auto& tm = tmap_[iext];
    const double* phir = phi_ret_[iext].data();
    for (size_t is = 0; is < slices.size(); ++is) {
      const IntermBlockSlice& sl = slices[is];
      double* blk = x_base + tm.off2(sl.b0, b1);
      const size_t n0 = sl.n0;
      if (do_scale) {
        const size_t tot = n0 * n1;
#ifdef _OPENMP
        #pragma omp simd
#endif
        for (size_t k = 0; k < tot; ++k) blk[k] *= inv_norm;
      }
      if (!sl.has_any_ret) continue;
      for (size_t j1 = 0; j1 < n1; ++j1) {
        const double eo = s1 * e1_arr[j1] - e0_sub;
        const double* scol = blk + n0 * j1;
        double* dcol = dst_r_x_n1 + r * j1;
        for (size_t j0 = 0; j0 < n0; ++j0) {
          const size_t rr = sl.local_to_ret[j0];
          if (rr != kNullIdx)
            dcol[rr] = scol[j0] * (eo + phir[rr]);
        }
      }
    }
  }

  inline void scatter_y_tile_2d(int iext, size_t b1, size_t n1,
                                const double* e1_arr, double s1, double e0_sub,
                                const double* x_base, const double* yr_r_x_n1,
                                double* y_base) const {
    const size_t r = rdim_[iext];
    const auto& slices = interm_slices_[iext];
    const auto& tm = tmap_[iext];
    const double* phir = phi_ret_[iext].data();
    const double s2_eta = shift2_;
    for (size_t is = 0; is < slices.size(); ++is) {
      const IntermBlockSlice& sl = slices[is];
      const size_t off = tm.off2(sl.b0, b1);
      const double* xblk = x_base + off;
      double* yblk = y_base + off;
      const size_t n0 = sl.n0;
      if (!sl.has_any_ret) {
        std::fill_n(yblk, n0 * n1, 0.0);
        continue;
      }
      for (size_t j1 = 0; j1 < n1; ++j1) {
        const double eo = s1 * e1_arr[j1] - e0_sub;
        const double* xcol = xblk + n0 * j1;
        double* ycol = yblk + n0 * j1;
        const double* yrcol = yr_r_x_n1 + r * j1;
        for (size_t j0 = 0; j0 < n0; ++j0) {
          const size_t rr = sl.local_to_ret[j0];
          if (rr != kNullIdx) {
            const double d = eo + phir[rr];
            ycol[j0] = (d * d + s2_eta) * xcol[j0] + yrcol[rr];
          } else {
            ycol[j0] = 0.0;
          }
        }
      }
    }
  }

  // Gather full-closed arbi slice (rx, n1, nc, n3) for virtual block pair (vb1, vb3)
  void gather_dx_arbi_vpair(size_t vb1, size_t vb3, double* x_base, bool do_scale, double inv_norm,
                            double* dst) const {
    const size_t rx = rdim_[DenominatorView::SEC_ARBI];
    if (rx == 0) return;
    const size_t n1 = ax_v_.sz[vb1], o1 = ax_v_.off[vb1];
    const size_t n3 = ax_v_.sz[vb3], o3 = ax_v_.off[vb3];
    const auto& slices = interm_slices_[DenominatorView::SEC_ARBI];
    const auto& tm = tmap_[DenominatorView::SEC_ARBI];
    const double* phir = phi_ret_[DenominatorView::SEC_ARBI].data();
    const double* ev1 = eig_v_.data() + o1;
    const double* ev3 = eig_v_.data() + o3;
    const size_t nc = nc_;
    for (size_t cb2 = 0; cb2 < ax_c_.nblk; ++cb2) {
      const size_t n2 = ax_c_.sz[cb2], o2 = ax_c_.off[cb2];
      const double* ec2 = eig_c_.data() + o2;
      for (size_t is = 0; is < slices.size(); ++is) {
        const IntermBlockSlice& sl = slices[is];
        double* blk = x_base + tm.off4(sl.b0, vb1, cb2, vb3);
        const size_t n0 = sl.n0;
        if (do_scale) {
          const size_t tot = n0 * n1 * n2 * n3;
#ifdef _OPENMP
          #pragma omp simd
#endif
          for (size_t k = 0; k < tot; ++k) blk[k] *= inv_norm;
        }
        if (!sl.has_any_ret) continue;
        for (size_t j3 = 0; j3 < n3; ++j3) {
          const double e3 = ev3[j3] - e0_;
          for (size_t j2 = 0; j2 < n2; ++j2) {
            const double e32 = e3 - ec2[j2];
            const size_t ic = o2 + j2;
            for (size_t j1 = 0; j1 < n1; ++j1) {
              const double eo = e32 + ev1[j1];
              const double* scol = blk + n0 * (j1 + n1 * (j2 + n2 * j3));
              double* dcol = dst + rx * (j1 + n1 * (ic + nc * j3));
              for (size_t j0 = 0; j0 < n0; ++j0) {
                const size_t rr = sl.local_to_ret[j0];
                if (rr != kNullIdx)
                  dcol[rr] = scol[j0] * (eo + phir[rr]);
              }
            }
          }
        }
      }
    }
  }

  // Scatter arbi slice (rx, n1, nc, n3) with G_arbi^{-1} = (2I + P_v)/3 and (D^2 + shift2)*x!
  // yr_01 is (rx, n1, nc, n3); yr_10 is (rx, n3, nc, n1) (when vb1 < vb3, else yr_10 == yr_01).
  void scatter_y_arbi_vpair(size_t vb1, size_t vb3,
                            const double* x_base, double* y_base,
                            const double* yr_01, const double* yr_10,
                            bool add_diag) const {
    const size_t rx = rdim_[DenominatorView::SEC_ARBI];
    const size_t n1 = ax_v_.sz[vb1], o1 = ax_v_.off[vb1];
    const size_t n3 = ax_v_.sz[vb3], o3 = ax_v_.off[vb3];
    const auto& slices = interm_slices_[DenominatorView::SEC_ARBI];
    const auto& tm = tmap_[DenominatorView::SEC_ARBI];
    const double* phir = phi_ret_[DenominatorView::SEC_ARBI].data();
    const double* ev1 = eig_v_.data() + o1;
    const double* ev3 = eig_v_.data() + o3;
    const size_t nc = nc_;
    const double s2_eta = shift2_;
    constexpr double c23 = 2.0 / 3.0;
    constexpr double c13 = 1.0 / 3.0;

    auto write_one = [&](size_t v_a, size_t v_b, size_t na_l, size_t nb_l,
                         const double* eva, const double* evb,
                         const double* yr_ab, const double* yr_ba) {
      for (size_t cb2 = 0; cb2 < ax_c_.nblk; ++cb2) {
        const size_t n2 = ax_c_.sz[cb2], o2 = ax_c_.off[cb2];
        const double* ec2 = eig_c_.data() + o2;
        for (size_t is = 0; is < slices.size(); ++is) {
          const IntermBlockSlice& sl = slices[is];
          const size_t off = tm.off4(sl.b0, v_a, cb2, v_b);
          const double* xblk = x_base ? (x_base + off) : nullptr;
          double* yblk = y_base + off;
          const size_t n0 = sl.n0;
          if (!sl.has_any_ret) {
            std::fill_n(yblk, n0 * na_l * n2 * nb_l, 0.0);
            continue;
          }
          for (size_t jb = 0; jb < nb_l; ++jb) {
            const double eb = evb[jb] - e0_;
            for (size_t j2 = 0; j2 < n2; ++j2) {
              const double eb2 = eb - ec2[j2];
              const size_t ic = o2 + j2;
              for (size_t ja = 0; ja < na_l; ++ja) {
                const double eo = eb2 + eva[ja];
                const size_t blk_col = ja + na_l * (j2 + n2 * jb);
                const double* xcol = xblk ? (xblk + n0 * blk_col) : nullptr;
                double* ycol = yblk + n0 * blk_col;
                const double* p_ab = yr_ab + rx * (ja + na_l * (ic + nc * jb));
                const double* p_ba = yr_ba + rx * (jb + nb_l * (ic + nc * ja));
                for (size_t j0 = 0; j0 < n0; ++j0) {
                  const size_t rr = sl.local_to_ret[j0];
                  if (rr != kNullIdx) {
                    const double gv = c23 * p_ab[rr] + c13 * p_ba[rr];
                    if (add_diag) {
                      const double d = eo + phir[rr];
                      ycol[j0] = (d * d + s2_eta) * xcol[j0] + gv;
                    } else {
                      ycol[j0] += gv;
                    }
                  } else {
                    ycol[j0] = 0.0;
                  }
                }
              }
            }
          }
        }
      }
    };

    write_one(vb1, vb3, n1, n3, ev1, ev3, yr_01, yr_10);
    if (vb1 < vb3)
      write_one(vb3, vb1, n3, n1, ev3, ev1, yr_10, yr_01);
  }

  // Gather full-closed airj slice (rh, nc, n1, nc) for ONE virtual block vb1
  void gather_dx_airj_vblk(size_t vb1, double* x_base, bool do_scale, double inv_norm,
                           double* dst) const {
    const size_t rh = rdim_[DenominatorView::SEC_AIRJ];
    if (rh == 0) return;
    const size_t n1 = ax_v_.sz[vb1], o1 = ax_v_.off[vb1];
    const double* ev1 = eig_v_.data() + o1;
    const auto& slices = interm_slices_[DenominatorView::SEC_AIRJ];
    const auto& tm = tmap_[DenominatorView::SEC_AIRJ];
    const double* phir = phi_ret_[DenominatorView::SEC_AIRJ].data();
    const size_t nc = nc_;
    for (size_t cb2 = 0; cb2 < ax_c_.nblk; ++cb2) {
      const size_t n2 = ax_c_.sz[cb2], o2 = ax_c_.off[cb2];
      const double* ec2 = eig_c_.data() + o2;
      for (size_t cb0 = 0; cb0 < ax_c_.nblk; ++cb0) {
        const size_t n0c = ax_c_.sz[cb0], o0c = ax_c_.off[cb0];
        const double* ec0 = eig_c_.data() + o0c;
        for (size_t is = 0; is < slices.size(); ++is) {
          const IntermBlockSlice& sl = slices[is];
          double* blk = x_base + tm.off4(sl.b0, cb0, vb1, cb2);
          const size_t n0 = sl.n0;
          if (do_scale) {
            const size_t tot = n0 * n0c * n1 * n2;
#ifdef _OPENMP
            #pragma omp simd
#endif
            for (size_t k = 0; k < tot; ++k) blk[k] *= inv_norm;
          }
          if (!sl.has_any_ret) continue;
          for (size_t j2 = 0; j2 < n2; ++j2) {
            const double e2 = -ec2[j2] - e0_;
            const size_t ic2 = o2 + j2;
            for (size_t j1 = 0; j1 < n1; ++j1) {
              const double e21 = e2 + ev1[j1];
              for (size_t j0c = 0; j0c < n0c; ++j0c) {
                const double eo = e21 - ec0[j0c];
                const size_t ic0 = o0c + j0c;
                const double* scol = blk + n0 * (j0c + n0c * (j1 + n1 * j2));
                double* dcol = dst + rh * (ic0 + nc * (j1 + n1 * ic2));
                for (size_t j0 = 0; j0 < n0; ++j0) {
                  const size_t rr = sl.local_to_ret[j0];
                  if (rr != kNullIdx)
                    dcol[rr] = scol[j0] * (eo + phir[rr]);
                }
              }
            }
          }
        }
      }
    }
  }

  // Compute Group 1a H_01(i0, a1, i2, a3) (size nc * n1 * nc * n3) for (vb1, vb3):
  //   H(i0, a1; i2, a3) = +0.25 * F_ca(i0, a1) * m_airs(i2, a3)
  //                       -0.25 * sum_mu M_cx_arbi(i0, mu) * dx_arbi_01(mu, a1, i2, a3)
  //                       +0.25 * sum_mu dx_airj_vb1(mu, i0, a1, i2) * M_xa_airj(a3, mu)
  void compute_H_vpair(size_t vb1, size_t vb3,
                       const double* m_airs,        // nc x nv
                       const double* dx_arbi_01,    // rx x (n1 * nc * n3)
                       const double* dx_airj_vb1,   // rh x (nc * n1 * nc)
                       double* H_out) const {       // nc x (n1 * nc * n3)
    const size_t nc = nc_;
    const size_t n1 = ax_v_.sz[vb1], o1 = ax_v_.off[vb1];
    const size_t n3 = ax_v_.sz[vb3], o3 = ax_v_.off[vb3];
    const size_t rx = rdim_[DenominatorView::SEC_ARBI];
    const size_t rh = rdim_[DenominatorView::SEC_AIRJ];

    // Part A: +0.25 * F_ca(i0, o1+j1) * m_airs(i2, o3+j3)
    const bool has_part_a = f_ca_nonzero_ && (rdim_[DenominatorView::SEC_AIRS] > 0) && (m_airs != nullptr);
    if (has_part_a) {
      for (size_t j3 = 0; j3 < n3; ++j3) {
        const double* m3 = m_airs + nc * (o3 + j3);
        for (size_t i2 = 0; i2 < nc; ++i2) {
          const double mv = 0.25 * m3[i2];
          for (size_t j1 = 0; j1 < n1; ++j1) {
            const double* f1c = F_ca_.data() + nc * (o1 + j1);
            double* dst = H_out + nc * (j1 + n1 * (i2 + nc * j3));
#ifdef _OPENMP
            #pragma omp simd
#endif
            for (size_t i0 = 0; i0 < nc; ++i0)
              dst[i0] = mv * f1c[i0];
          }
        }
      }
    }
    bool h_init = has_part_a;
    // Part B: -0.25 * M_cx_arbi(nc x rx) * dx_arbi_01(rx x n1*nc*n3)
    if (rx > 0 && dx_arbi_01 != nullptr) {
      call_dgemm("N", "N", nc, n1 * nc * n3, rx,
                 -0.25, M_cx_arbi_.data(), nc, dx_arbi_01, rx,
                 h_init ? 1.0 : 0.0, H_out, nc);
      h_init = true;
    }
    // Part C: +0.25 * dx_airj_vb1(rh x nc*n1*nc)^T * M_xa_airj(vb3: n3 x rh)^T
    // i.e. (nc*n1*nc x rh) * (rh x n3) -> (nc*n1*nc x n3) directly into H_out!
    if (rh > 0 && dx_airj_vb1 != nullptr) {
      call_dgemm("T", "T", nc * n1 * nc, n3, rh,
                 0.25, dx_airj_vb1, rh, M_xa_airj_.data() + o3, nv_,
                 h_init ? 1.0 : 0.0, H_out, nc * n1 * nc);
      h_init = true;
    }
    if (!h_init) std::fill_n(H_out, nc * n1 * nc * n3, 0.0);
  }

 public:
  bool ready() const noexcept { return ready_; }
  double max_ovlp_cond() const noexcept { return max_ovlp_cond_; }
  size_t retained_dim(int iext) const noexcept { return rdim_[static_cast<size_t>(iext)]; }
  size_t full_dim(int iext) const noexcept { return fdim_[static_cast<size_t>(iext)]; }
  void release_workspace() const {
    ws_.clear_and_release();
    mws_.clear_and_release();
  }

  static size_t estimate_workspace_bytes(size_t nc, size_t na, size_t nv) {
    const size_t a2 = na * na;
    const size_t a3 = a2 * na;
    const size_t elems =
        5 * a2 * nc * nc                    // risj + S3_risj + Y3_{a,b}
        + 4 * a2 * nc * nv                  // airs
        + 4 * a3 * nv                       // arst + U/Q
        + 4 * a3 * nc                       // rist + U/Q
        + 8 * a2 * nc * nv                  // T/S airs<->arbi/airj
        + 2 * na * nc * nv * nc             // dx/yr airj_v
        + 3 * a3 * nv                       // T_arst_arbs + T_arbs_f
        + 2 * a3 * a3;                      // Y/Z xxh/xhh setup
    return elems * sizeof(double);
  }

  // Strict Fock diagonality + state setup. Returns false cleanly if ineligible.
  bool init(const int istate,
            const Tensor_<double>& f1,
            const Tensor_<double>& rdm1_ten,
            const Tensor_<double>& rdm2_ten,
            const Tensor_<double>& rdm3_ten,
            const Denom<double>& denom,
            const DenominatorView& dv,
            const IndexRange& closed,
            const IndexRange& active,
            const IndexRange& virt,
            const double e0loc,
            const double shift2,
            const double fock_tol = 1.0e-10) {
    ready_ = false;
    istate_ = istate;
    if (mpi__->size() != 1) {
      std::cerr << "ORTH_RESIDUAL init failed (state=" << istate << "): mpi_size=" << mpi__->size() << " != 1\n";
      return false;
    }
    if (closed.range().empty() || active.range().empty() || virt.range().empty() ||
        active.size() == 0 || closed.size() == 0 || virt.size() == 0) {
      std::cerr << "ORTH_RESIDUAL init failed (state=" << istate << "): empty orbital range (c="
                << closed.size() << ", a=" << active.size() << ", v=" << virt.size() << ")\n";
      return false;
    }
    // Guard a^6 active overlap construction cost (nact <= 16 -> <= 16.7M doubles = 134 MB transient)
    if (static_cast<size_t>(active.size()) > 16) {
      std::cerr << "ORTH_RESIDUAL init failed (state=" << istate << "): nact=" << active.size() << " > 16\n";
      return false;
    }

    build_axis_info(closed, ax_c_);
    build_axis_info(virt, ax_v_);
    nc_ = ax_c_.total;
    na_ = static_cast<size_t>(active.size());
    nv_ = ax_v_.total;
    e0_ = dv.e0(istate);
    e0loc_ = e0loc;
    shift2_ = shift2;
    max_ovlp_cond_ = dv.max_state_ovlp_cond(istate);

    const double* eig_all = dv.eig_ptr();
    eig_c_.resize(nc_);
    for (size_t b = 0; b < ax_c_.nblk; ++b)
      for (size_t j = 0; j < ax_c_.sz[b]; ++j)
        eig_c_[ax_c_.off[b] + j] = eig_all[ax_c_.goff[b] + j];
    eig_v_.resize(nv_);
    for (size_t b = 0; b < ax_v_.nblk; ++b)
      for (size_t j = 0; j < ax_v_.sz[b]; ++j)
        eig_v_[ax_v_.off[b] + j] = eig_all[ax_v_.goff[b] + j];

    // Tier-A diagonality check on closed-closed & virt-virt Fock blocks
    // (aligned with smith_dag_opt.h::inspect_diag_fock for diffuse basis sets).
    {
      std::vector<double> fcc, fvv;
      unpack_mat2(f1, closed, closed, fcc);
      unpack_mat2(f1, virt, virt, fvv);
      bool all_finite = true;
      double max_diag = 0.0;
      double max_diag_err = 0.0;
      double max_off_closed = 0.0;
      double max_off_virt = 0.0;
      double frob_sq = 0.0;
      for (size_t j = 0; j < nc_; ++j) {
        for (size_t i = 0; i < nc_; ++i) {
          const double val = fcc[i + nc_ * j];
          if (!std::isfinite(val) || (i == j && !std::isfinite(eig_c_[i]))) {
            all_finite = false;
            continue;
          }
          if (i == j) {
            max_diag = std::max(max_diag, std::max(std::abs(val), std::abs(eig_c_[i])));
            max_diag_err = std::max(max_diag_err, std::abs(val - eig_c_[i]));
          } else {
            const double av = std::abs(val);
            if (av > max_off_closed) max_off_closed = av;
            frob_sq += val * val;
          }
        }
      }
      for (size_t j = 0; j < nv_; ++j) {
        for (size_t i = 0; i < nv_; ++i) {
          const double val = fvv[i + nv_ * j];
          if (!std::isfinite(val) || (i == j && !std::isfinite(eig_v_[i]))) {
            all_finite = false;
            continue;
          }
          if (i == j) {
            max_diag = std::max(max_diag, std::max(std::abs(val), std::abs(eig_v_[i])));
            max_diag_err = std::max(max_diag_err, std::abs(val - eig_v_[i]));
          } else {
            const double av = std::abs(val);
            if (av > max_off_virt) max_off_virt = av;
            frob_sq += val * val;
          }
        }
      }
      const double max_offdiag = std::max(max_off_closed, max_off_virt);
      const double max_err = std::max(max_diag_err, max_offdiag);
      const double frob_norm = std::sqrt(frob_sq);
      const double base_scale = std::max(1.0, max_diag);
      const double n_orb_scale = std::sqrt(static_cast<double>(std::max<size_t>(1, nc_ + nv_)));
      double eff_tol = fock_tol * base_scale;
      double frob_tol = 1.0e-8 * base_scale * n_orb_scale;
      if (::bagel::smith_opt::active_config().diag_fock_tol > 0.0) {
        eff_tol = ::bagel::smith_opt::active_config().diag_fock_tol;
        frob_tol = std::max(eff_tol, eff_tol * n_orb_scale * 100.0);
      }
      if (!all_finite || max_err > eff_tol || frob_norm > frob_tol) {
        std::cerr << "ORTH_RESIDUAL init failed (state=" << istate
                  << "): closed/virt f1 non-diagonal (finite=" << all_finite
                  << ", max_err=" << max_err
                  << " [diag_err=" << max_diag_err
                  << ", off_closed=" << max_off_closed
                  << ", off_virt=" << max_off_virt << "]"
                  << ", frob=" << frob_norm << " [frob_tol=" << frob_tol << "]"
                  << ", max_diag=" << max_diag << ", tol=" << eff_tol << ")\n";
        return false;
      }
    }

    // Build per-sector tile maps & retained-rank mappings from DenominatorView!
    for (int iext = 0; iext < 7; ++iext) {
      meta_[iext] = dv.retained_meta(istate, iext);
      fdim_[iext] = meta_[iext].full_dim;
      rdim_[iext] = meta_[iext].retained_rank;
      ret_rows_[iext].clear();
      ret_rows_[iext].reserve(rdim_[iext]);
      phi_ret_[iext].clear();
      phi_ret_[iext].reserve(rdim_[iext]);
      const double* phi_full = dv.phi_ptr(istate, iext);
      for (size_t mu = 0; mu < fdim_[iext]; ++mu) {
        if (meta_[iext].is_retained(mu)) {
          ret_rows_[iext].push_back(mu);
          phi_ret_[iext].push_back(phi_full[mu]);
        }
      }
      if (ret_rows_[iext].size() != rdim_[iext]) {
        std::cerr << "ORTH_RESIDUAL init failed (state=" << istate << "): sector " << iext
                  << " ret_rows=" << ret_rows_[iext].size() << " != rdim=" << rdim_[iext] << "\n";
        return false;
      }

      // Build unique axis-0 (interm) blocks directly from DenomSectorDesc!
      const DenomSectorDesc& sec = dv.sector(istate, iext);
      if (sec.empty_dummy) {
        std::cerr << "ORTH_RESIDUAL init failed (state=" << istate << "): sector " << iext << " is empty_dummy\n";
        return false;
      }
      std::vector<std::pair<size_t, size_t>> b0_list;  // (off0, n0)
      for (size_t bi = 0; bi < sec.blocks.size(); ++bi) {
        const size_t o0 = static_cast<size_t>(sec.blocks[bi].off[0]);
        const size_t n0 = static_cast<size_t>(sec.blocks[bi].n[0]);
        bool found = false;
        for (size_t k = 0; k < b0_list.size(); ++k) {
          if (b0_list[k].first == o0) { found = true; break; }
        }
        if (!found) b0_list.emplace_back(o0, n0);
      }
      std::sort(b0_list.begin(), b0_list.end());
      std::vector<size_t> ax0_goff(b0_list.size());
      interm_slices_[iext].resize(b0_list.size());
      // Map global row -> retained idx
      std::vector<size_t> full_to_ret(fdim_[iext], static_cast<size_t>(kNullIdx));
      for (size_t j = 0; j < ret_rows_[iext].size(); ++j)
        full_to_ret[ret_rows_[iext][j]] = j;
      for (size_t b0 = 0; b0 < b0_list.size(); ++b0) {
        ax0_goff[b0] = b0_list[b0].first;
        IntermBlockSlice sl;
        sl.b0 = b0;
        sl.o0 = b0_list[b0].first;
        sl.n0 = b0_list[b0].second;
        sl.local_to_ret.resize(sl.n0, static_cast<size_t>(kNullIdx));
        sl.has_any_ret = false;
        sl.ret_beg = kNullIdx;
        for (size_t j = 0; j < sl.n0; ++j) {
          const size_t rr = (sl.o0 + j < fdim_[iext]) ? full_to_ret[sl.o0 + j] : kNullIdx;
          sl.local_to_ret[j] = rr;
          if (rr != kNullIdx) {
            if (!sl.has_any_ret) sl.ret_beg = rr;
            sl.has_any_ret = true;
          }
        }
        interm_slices_[iext][b0] = std::move(sl);
      }
      bool ok_map = false;
      switch (iext) {
        case DenominatorView::SEC_ARBS:
          ok_map = build_sector_tile_map(sec, ax0_goff, &ax_v_.goff, &ax_v_.goff, nullptr, tmap_[iext]); break;
        case DenominatorView::SEC_ARBI:
          ok_map = build_sector_tile_map(sec, ax0_goff, &ax_v_.goff, &ax_c_.goff, &ax_v_.goff, tmap_[iext]); break;
        case DenominatorView::SEC_AIRJ:
          ok_map = build_sector_tile_map(sec, ax0_goff, &ax_c_.goff, &ax_v_.goff, &ax_c_.goff, tmap_[iext]); break;
        case DenominatorView::SEC_RISJ:
          ok_map = build_sector_tile_map(sec, ax0_goff, &ax_c_.goff, &ax_c_.goff, nullptr, tmap_[iext]); break;
        case DenominatorView::SEC_AIRS:
          ok_map = build_sector_tile_map(sec, ax0_goff, &ax_c_.goff, &ax_v_.goff, nullptr, tmap_[iext]); break;
        case DenominatorView::SEC_ARST:
          ok_map = build_sector_tile_map(sec, ax0_goff, &ax_v_.goff, nullptr, nullptr, tmap_[iext]); break;
        case DenominatorView::SEC_RIST:
          ok_map = build_sector_tile_map(sec, ax0_goff, &ax_c_.goff, nullptr, nullptr, tmap_[iext]); break;
        default: break;
      }
      if (!ok_map) {
        std::cerr << "ORTH_RESIDUAL init failed (state=" << istate << "): tile map build failed for sector " << iext << "\n";
        return false;
      }
    }
    if (!build_sector_tile_map(dv.sector(istate, DenominatorView::SEC_AIBJ),
                               ax_c_.goff, &ax_v_.goff, &ax_c_.goff, &ax_v_.goff,
                               tmap_[DenominatorView::SEC_AIBJ])) {
      std::cerr << "ORTH_RESIDUAL init failed (state=" << istate << "): tile map build failed for SEC_AIBJ\n";
      return false;
    }

    // Unpack off-diagonal Fock blocks & active RDMs (1, 2, 3 — ZERO rdm4f!)
    unpack_mat2(f1, closed, active, F_cx_);
    unpack_mat2(f1, active, virt, F_xa_);
    unpack_mat2(f1, closed, virt, F_ca_);
    f_ca_nonzero_ = false;
    for (double val : F_ca_) {
      if (std::abs(val) > 1.0e-15) { f_ca_nonzero_ = true; break; }
    }

    std::vector<double> r1, r2, r3;
    unpack_mat2(rdm1_ten, active, active, r1);
    unpack_rdm2(rdm2_ten, active, r2);
    unpack_rdm3(rdm3_ten, active, r3);

    const size_t a = na_;
    const size_t nsq = a * a;
    const size_t a3 = a * nsq;
    auto R1 = [&](size_t p, size_t q) -> double { return r1[p + a * q]; };
    auto R2 = [&](size_t p, size_t q, size_t r, size_t s) -> double {
      return r2[p + a * (q + a * (r + a * s))];
    };
    auto R3 = [&](size_t p, size_t q, size_t r, size_t s, size_t t, size_t u) -> double {
      return r3[p + a * (q + a * (r + a * (s + a * (t + a * u))))];
    };

    // Pack retained Y_K from denom.shalf(tag, istate)
    pack_retained_Y(denom.shalf("x", istate), ret_rows_[DenominatorView::SEC_ARBI], Y_x_);
    pack_retained_Y(denom.shalf("h", istate), ret_rows_[DenominatorView::SEC_AIRJ], Y_h_);
    pack_retained_Y(denom.shalf("xx", istate), ret_rows_[DenominatorView::SEC_ARBS], Y_xx_);
    pack_retained_Y(denom.shalf("hh", istate), ret_rows_[DenominatorView::SEC_RISJ], Y_hh_);
    pack_retained_Y(denom.shalf("xh", istate), ret_rows_[DenominatorView::SEC_AIRS], Y_xh_);
    pack_retained_Y(denom.shalf("xxh", istate), ret_rows_[DenominatorView::SEC_ARST], Y_xxh_);
    pack_retained_Y(denom.shalf("xhh", istate), ret_rows_[DenominatorView::SEC_RIST], Y_xhh_);

    const size_t rx = rdim_[DenominatorView::SEC_ARBI];
    const size_t rh = rdim_[DenominatorView::SEC_AIRJ];
    const size_t rxx = rdim_[DenominatorView::SEC_ARBS];
    const size_t rhh = rdim_[DenominatorView::SEC_RISJ];
    const size_t rxh = rdim_[DenominatorView::SEC_AIRS];
    const size_t rxxh = rdim_[DenominatorView::SEC_ARST];
    const size_t rxhh = rdim_[DenominatorView::SEC_RIST];

    // Build exact S_K matrices verbatim from denom.cc:320-600 and compute Z_K = Y_K * S_K!
    {
      // S_x = rdm1
      compute_Z(Y_x_, r1, rx, a, Z_x_);

      // S_h = 2*I - rdm1
      std::vector<double> Sh(nsq, 0.0);
      for (size_t q = 0; q < a; ++q)
        for (size_t p = 0; p < a; ++p)
          Sh[p + a * q] = ((p == q) ? 2.0 : 0.0) - R1(p, q);
      compute_Z(Y_h_, Sh, rh, a, Z_h_);

      // S_xx(p + a*r, q + a*s) = R2(p, q, r, s)
      std::vector<double> Sxx(nsq * nsq, 0.0);
      for (size_t s = 0; s < a; ++s)
        for (size_t r = 0; r < a; ++r)
          for (size_t q = 0; q < a; ++q)
            for (size_t p = 0; p < a; ++p)
              Sxx[(p + a * r) + nsq * (q + a * s)] = R2(p, q, r, s);
      compute_Z(Y_xx_, Sxx, rxx, nsq, Z_xx_);

      // S_hh verbatim from denom.cc:382-399
      std::vector<double> Shh(nsq * nsq, 0.0);
      for (size_t i3 = 0; i3 < a; ++i3)
        for (size_t i2 = 0; i2 < a; ++i2)
          for (size_t i1 = 0; i1 < a; ++i1)
            for (size_t i0 = 0; i0 < a; ++i0)
              Shh[(i1 + a * i3) + nsq * (i0 + a * i2)] = R2(i0, i1, i2, i3);
      for (size_t i2 = 0; i2 < a; ++i2) {
        for (size_t i1 = 0; i1 < a; ++i1) {
          Shh[(i2 + a * i1) + nsq * (i2 + a * i1)] += 4.0;
          Shh[(i2 + a * i1) + nsq * (i1 + a * i2)] -= 2.0;
          for (size_t i0 = 0; i0 < a; ++i0) {
            const double r20 = R1(i2, i0);
            Shh[(i0 + a * i1) + nsq * (i1 + a * i2)] += r20;
            Shh[(i0 + a * i1) + nsq * (i2 + a * i1)] -= 2.0 * r20;
            Shh[(i1 + a * i0) + nsq * (i1 + a * i2)] -= 2.0 * r20;
            Shh[(i1 + a * i0) + nsq * (i2 + a * i1)] += r20;
          }
        }
      }
      compute_Z(Y_hh_, Shh, rhh, nsq, Z_hh_);

      // S_xh verbatim from denom.cc:446-472
      const size_t dxh = 2 * nsq;
      std::vector<double> ovl1(nsq * nsq), ovl4(nsq * nsq);
      for (size_t k = 0; k < nsq * nsq; ++k) {
        ovl1[k] = -r2[k];
        ovl4[k] = r2[k];
      }
      for (size_t i = 0; i < a; ++i)
        for (size_t j = 0; j < a; ++j)
          for (size_t k = 0; k < a; ++k) {
            ovl1[i + a * (i + a * (k + a * j))] += 2.0 * R1(k, j);
            ovl4[k + a * (i + a * (i + a * j))] += R1(k, j);
          }
      std::vector<double> Sxh(dxh * dxh, 0.0);
      for (size_t i3 = 0; i3 < a; ++i3)
        for (size_t i2 = 0; i2 < a; ++i2)
          for (size_t i1 = 0; i1 < a; ++i1)
            for (size_t i0 = 0; i0 < a; ++i0) {
              const size_t idx = i0 + a * (i1 + a * (i2 + a * i3));
              Sxh[(nsq + i2 + a * i1) + dxh * (nsq + i3 + a * i0)] += ovl1[idx];
              const size_t r4 = i0 + a * i1;
              const size_t c4 = i3 + a * i2;
              const double v4 = ovl4[idx];
              Sxh[r4 + dxh * c4] += 2.0 * v4;
              Sxh[(nsq + r4) + dxh * c4] -= v4;
              Sxh[r4 + dxh * (nsq + c4)] -= v4;
            }
      compute_Z(Y_xh_, Sxh, rxh, dxh, Z_xh_);

      // S_xxh verbatim from denom.cc:545-552
      {
        std::vector<double> Sxxh(a3 * a3, 0.0);
        for (size_t i5 = 0; i5 < a; ++i5)
          for (size_t i4 = 0; i4 < a; ++i4)
            for (size_t i3 = 0; i3 < a; ++i3)
              for (size_t i2 = 0; i2 < a; ++i2)
                for (size_t i1 = 0; i1 < a; ++i1)
                  for (size_t i0 = 0; i0 < a; ++i0) {
                    double val = R3(i0, i1, i2, i3, i4, i5);
                    if (i1 == i2) val += R2(i0, i3, i4, i5);
                    Sxxh[(i4 + a * (i0 + a * i1)) + a3 * (i5 + a * (i3 + a * i2))] = val;
                  }
        compute_Z(Y_xxh_, Sxxh, rxxh, a3, Z_xxh_);
      }

      // S_xhh verbatim from denom.cc:582-600
      {
        std::vector<double> ovl_xhh(a3 * a3);
        for (size_t k = 0; k < a3 * a3; ++k) ovl_xhh[k] = -r3[k];
        auto add6 = [&](size_t i0, size_t i1, size_t i2, size_t i3, size_t i4, size_t i5, double val) {
          ovl_xhh[i0 + a * (i1 + a * (i2 + a * (i3 + a * (i4 + a * i5))))] += val;
        };
        for (size_t i5 = 0; i5 < a; ++i5) {
          for (size_t i4 = 0; i4 < a; ++i4) {
            for (size_t i2 = 0; i2 < a; ++i2)
              for (size_t i1 = 0; i1 < a; ++i1)
                for (size_t i0 = 0; i0 < a; ++i0)
                  add6(i0, i1, i2, i4, i4, i5, -R2(i0, i1, i2, i5));
            for (size_t i2 = 0; i2 < a; ++i2) {
              for (size_t i1 = 0; i1 < a; ++i1)
                for (size_t i0 = 0; i0 < a; ++i0)
                  add6(i0, i1, i2, i2, i4, i5, 2.0 * R2(i0, i1, i4, i5));
              for (size_t i0 = 0; i0 < a; ++i0) {
                const double r05 = R1(i0, i5);
                add6(i0, i4, i2, i2, i4, i5, 2.0 * r05);
                add6(i0, i2, i2, i4, i4, i5, -r05);
              }
              for (size_t i3 = 0; i3 < a; ++i3)
                for (size_t i0 = 0; i0 < a; ++i0) {
                  add6(i0, i4, i3, i2, i4, i5, -R2(i0, i5, i3, i2));
                  add6(i0, i3, i3, i2, i4, i5, -R2(i0, i2, i4, i5));
                }
            }
          }
        }
        std::vector<double> Sxhh(a3 * a3, 0.0);
        for (size_t i5 = 0; i5 < a; ++i5)
          for (size_t i4 = 0; i4 < a; ++i4)
            for (size_t i3 = 0; i3 < a; ++i3)
              for (size_t i2 = 0; i2 < a; ++i2)
                for (size_t i1 = 0; i1 < a; ++i1)
                  for (size_t i0 = 0; i0 < a; ++i0)
                    Sxhh[(i0 + a * (i1 + a * i3)) + a3 * (i5 + a * (i4 + a * i2))] =
                        ovl_xhh[i0 + a * (i1 + a * (i2 + a * (i3 + a * (i4 + a * i5))))];
        compute_Z(Y_xhh_, Sxhh, rxhh, a3, Z_xhh_);
      }
    }

    const double s05 = std::sqrt(0.5);

    // Group 1 precomputed couplings:
    // M_cx_arbi(nc x rx) = F_cx(nc x a) * Z_x(rx x a)^T
    M_cx_arbi_.assign(nc_ * rx, 0.0);
    call_dgemm("N", "T", nc_, rx, a, 1.0, F_cx_.data(), nc_, Z_x_.data(), rx, 0.0, M_cx_arbi_.data(), nc_);
    // M_xa_airj(nv x rh) = F_xa(a x nv)^T * Z_h(rh x a)^T
    M_xa_airj_.assign(nv_ * rh, 0.0);
    call_dgemm("T", "T", nv_, rh, a, 1.0, F_xa_.data(), a, Z_h_.data(), rh, 0.0, M_xa_airj_.data(), nv_);
    // v_airs_aibj(rxh) = sum_{r,s} R1(r,s) * (2*Y_xh_0(mu; r,s) - Y_xh_1(mu; r,s))
    v_airs_aibj_.assign(rxh, 0.0);
    for (size_t s = 0; s < a; ++s) {
      for (size_t r = 0; r < a; ++r) {
        const double w = R1(r, s);
        const size_t c0 = r + a * s;
        const double* y0 = Y_xh_.data() + c0 * rxh;
        const double* y1 = Y_xh_.data() + (nsq + c0) * rxh;
        for (size_t mu = 0; mu < rxh; ++mu)
          v_airs_aibj_[mu] += w * (2.0 * y0[mu] - y1[mu]);
      }
    }

    // Group 2 precomputed couplings (arbi <-> arbs):
    // K_arbs_arbi(mu + rx*u, nu)    = -2*sqrt(0.5) * sum_r Y_x(mu, r) * Z_xx(nu; r + a*u)
    // K_arbs_arbi_sw(mu + rx*u, nu) = -2*sqrt(0.5) * sum_r Y_x(mu, r) * Z_xx(nu; u + a*r)
    K_arbs_arbi_.assign(rx * a * rxx, 0.0);
    K_arbs_arbi_sw_.assign(rx * a * rxx, 0.0);
    for (size_t nu = 0; nu < rxx; ++nu) {
      for (size_t u = 0; u < a; ++u) {
        for (size_t mu = 0; mu < rx; ++mu) {
          double acc1 = 0.0, acc2 = 0.0;
          for (size_t r = 0; r < a; ++r) {
            const double yv = Y_x_[mu + rx * r];
            acc1 += yv * Z_xx_[nu + rxx * (r + a * u)];
            acc2 += yv * Z_xx_[nu + rxx * (u + a * r)];
          }
          K_arbs_arbi_[(mu + rx * u) + (rx * a) * nu] = -2.0 * s05 * acc1;
          K_arbs_arbi_sw_[(mu + rx * u) + (rx * a) * nu] = -2.0 * s05 * acc2;
        }
      }
    }
    // Universal adaptive FLOP gate: precontract F_cx when rx*nc*rxx < rx*na*rxx + rx*nc*na
    fuse_fcx_arbs_arbi_ = (nc_ * rxx < a * rxx + nc_ * a);
    if (fuse_fcx_arbs_arbi_) {
      // W_arbs_arbi(mu + rx*i, nu) = sum_u F_cx(i, u) * K_arbs_arbi(mu + rx*u, nu)
      W_arbs_arbi_.assign(rx * nc_ * rxx, 0.0);
      W_arbs_arbi_sw_.assign(rx * nc_ * rxx, 0.0);
      for (size_t nu = 0; nu < rxx; ++nu) {
        call_dgemm("N", "T", rx, nc_, a,
                   1.0, K_arbs_arbi_.data() + nu * (rx * a), rx, F_cx_.data(), nc_,
                   0.0, W_arbs_arbi_.data() + nu * (rx * nc_), rx);
        call_dgemm("N", "T", rx, nc_, a,
                   1.0, K_arbs_arbi_sw_.data() + nu * (rx * a), rx, F_cx_.data(), nc_,
                   0.0, W_arbs_arbi_sw_.data() + nu * (rx * nc_), rx);
      }
    }

    // Group 3 precomputed couplings (airj <-> risj):
    K_risj_airj_.assign(rh * a * rhh, 0.0);
    K_risj_airj_sw_.assign(rh * a * rhh, 0.0);
    for (size_t nu = 0; nu < rhh; ++nu) {
      for (size_t u = 0; u < a; ++u) {
        for (size_t mu = 0; mu < rh; ++mu) {
          double acc1 = 0.0, acc2 = 0.0;
          for (size_t r = 0; r < a; ++r) {
            const double yv = Y_h_[mu + rh * r];
            acc1 += yv * Z_hh_[nu + rhh * (u + a * r)];
            acc2 += yv * Z_hh_[nu + rhh * (r + a * u)];
          }
          K_risj_airj_[(mu + rh * u) + (rh * a) * nu] = 2.0 * s05 * acc1;
          K_risj_airj_sw_[(mu + rh * u) + (rh * a) * nu] = 2.0 * s05 * acc2;
        }
      }
    }

    // Group 4 precomputed couplings (arbi <-> airs): stacked [KA4; KB4] of shape (2*rx*a) x rxh
    // KA4(mu + rx*u, nu) = sum_r Y_x(mu, r) * Z_xh(nu; r + a*u)
    // KB4(mu + rx*u, nu) = sum_r Y_x(mu, r) * Z_xh(nu; nsq + r + a*u)
    const size_t rxa = rx * a;
    K_airs_arbi_.assign((2 * rxa) * rxh, 0.0);
    for (size_t nu = 0; nu < rxh; ++nu) {
      for (size_t u = 0; u < a; ++u) {
        for (size_t mu = 0; mu < rx; ++mu) {
          double accA = 0.0, accB = 0.0;
          for (size_t r = 0; r < a; ++r) {
            const double yv = Y_x_[mu + rx * r];
            accA += yv * Z_xh_[nu + rxh * (r + a * u)];
            accB += yv * Z_xh_[nu + rxh * (nsq + r + a * u)];
          }
          K_airs_arbi_[(mu + rx * u) + (2 * rxa) * nu] = accA;
          K_airs_arbi_[(rxa + mu + rx * u) + (2 * rxa) * nu] = accB;
        }
      }
    }

    // Group 5 precomputed couplings (airj <-> airs): stacked [KA5; KB5] of shape (2*rh*a) x rxh
    {
      const size_t dxh = 2 * nsq;
      std::vector<double> TA_red(nsq * dxh, 0.0), TB_red(nsq * dxh, 0.0);
      for (size_t u = 0; u < a; ++u) {
        for (size_t r3 = 0; r3 < a; ++r3) {
          const size_t row = r3 + a * u;
          for (size_t q = 0; q < a; ++q) {
            for (size_t p = 0; p < a; ++p) {
              const size_t c0 = p + a * q;
              const double g12 = -R2(p, q, r3, u)
                                 + ((r3 == u) ? 2.0 * R1(p, q) : 0.0)
                                 - ((r3 == q) ? R1(p, u) : 0.0);
              const double g22 = R2(p, u, r3, q)
                                 + ((r3 == u) ? R1(p, q) : 0.0)
                                 - ((r3 == q) ? 2.0 * R1(p, u) : 0.0);
              TA_red[row + nsq * c0] = 2.0 * g12;
              TA_red[row + nsq * (nsq + c0)] = -g12;
              TB_red[row + nsq * c0] = -g12;
              TB_red[row + nsq * (nsq + c0)] = g22;
            }
          }
        }
      }
      std::vector<double> TA_xh(nsq * rxh, 0.0), TB_xh(nsq * rxh, 0.0);
      call_dgemm("N", "T", nsq, rxh, dxh, 1.0, TA_red.data(), nsq, Y_xh_.data(), rxh, 0.0, TA_xh.data(), nsq);
      call_dgemm("N", "T", nsq, rxh, dxh, 1.0, TB_red.data(), nsq, Y_xh_.data(), rxh, 0.0, TB_xh.data(), nsq);
      const size_t rha = rh * a;
      K_airs_airj_.assign((2 * rha) * rxh, 0.0);
      for (size_t nu = 0; nu < rxh; ++nu) {
        for (size_t u = 0; u < a; ++u) {
          for (size_t mu = 0; mu < rh; ++mu) {
            double accA = 0.0, accB = 0.0;
            for (size_t r3 = 0; r3 < a; ++r3) {
              const double yv = Y_h_[mu + rh * r3];
              accA += yv * TA_xh[(r3 + a * u) + nsq * nu];
              accB += yv * TB_xh[(r3 + a * u) + nsq * nu];
            }
            K_airs_airj_[(mu + rh * u) + (2 * rha) * nu] = accA;
            K_airs_airj_[(rha + mu + rh * u) + (2 * rha) * nu] = accB;
          }
        }
      }
    }

    // Group 6 precomputed couplings (arst):
    // W_tr_xxh(rxxh x a) = Y_xxh(rxxh x a^3) * R2_mat(a^3 x a)
    {
      std::vector<double> r2_mat(a3 * a, 0.0);
      for (size_t k0 = 0; k0 < a; ++k0)
        for (size_t o1 = 0; o1 < a; ++o1)
          for (size_t o0 = 0; o0 < a; ++o0)
            for (size_t o2 = 0; o2 < a; ++o2)
              r2_mat[(o2 + a * (o0 + a * o1)) + a3 * k0] = R2(k0, o2, o1, o0);
      W_tr_xxh_.assign(rxxh * a, 0.0);
      call_dgemm("N", "N", rxxh, a, a3, 1.0, Y_xxh_.data(), rxxh, r2_mat.data(), a3, 0.0, W_tr_xxh_.data(), rxxh);
    }
    W_arbi_arst_.assign(rxxh * rx, 0.0);
    call_dgemm("N", "T", rxxh, rx, a, 1.0, W_tr_xxh_.data(), rxxh, Y_x_.data(), rx, 0.0, W_arbi_arst_.data(), rxxh);

    P_airs_tr_.assign(nsq * rxh, 0.0);
    for (size_t nu = 0; nu < rxh; ++nu)
      for (size_t k = 0; k < a; ++k)
        for (size_t k0 = 0; k0 < a; ++k0) {
          const size_t c0 = k0 + a * k;
          P_airs_tr_[c0 + nsq * nu] = 2.0 * Y_xh_[nu + rxh * (nsq + c0)] - Y_xh_[nu + rxh * c0];
        }

    // Group 7 precomputed couplings (rist):
    {
      std::vector<double> h2_mat(a3 * a, 0.0);
      std::vector<double> g12_mat(a3 * a, 0.0);
      for (size_t r = 0; r < a; ++r) {
        for (size_t k2 = 0; k2 < a; ++k2) {
          for (size_t k1 = 0; k1 < a; ++k1) {
            for (size_t k0 = 0; k0 < a; ++k0) {
              const size_t row = k0 + a * (k1 + a * k2);
              const double hv = R2(k0, k1, r, k2)
                                - ((r == k2) ? 2.0 * R1(k0, k1) : 0.0)
                                + ((r == k1) ? R1(k0, k2) : 0.0);
              h2_mat[row + a3 * r] = hv;
              g12_mat[row + a3 * r] = -hv;  // exact: Gamma12(k0,k1,r,k2) == -H2(k0,k1,k2; r)!
            }
          }
        }
      }
      W_tr_xhh_risj_.assign(rxhh * a, 0.0);
      call_dgemm("N", "N", rxhh, a, a3, 1.0, Y_xhh_.data(), rxhh, h2_mat.data(), a3, 0.0, W_tr_xhh_risj_.data(), rxhh);
      std::vector<double> W_airj_red(rxhh * a, 0.0);
      call_dgemm("N", "N", rxhh, a, a3, 1.0, Y_xhh_.data(), rxhh, g12_mat.data(), a3, 0.0, W_airj_red.data(), rxhh);
      W_airj_rist_.assign(rxhh * rh, 0.0);
      call_dgemm("N", "T", rxhh, rh, a, 1.0, W_airj_red.data(), rxhh, Y_h_.data(), rh, 0.0, W_airj_rist_.data(), rxhh);
    }

    // Build pair task lists
    v_pairs_.clear();
    v_pairs_.reserve(ax_v_.nblk * (ax_v_.nblk + 1) / 2);
    for (size_t vb3 = 0; vb3 < ax_v_.nblk; ++vb3)
      for (size_t vb1 = 0; vb1 <= vb3; ++vb1)
        v_pairs_.emplace_back(vb1, vb3);
    c_pairs_.clear();
    c_pairs_.reserve(ax_c_.nblk * (ax_c_.nblk + 1) / 2);
    for (size_t cb2 = 0; cb2 < ax_c_.nblk; ++cb2)
      for (size_t cb0 = 0; cb0 <= cb2; ++cb0)
        c_pairs_.emplace_back(cb0, cb2);

    ready_ = true;
    return true;
  }

  // Zero nullspace entries of a MultiTensor_<double> for all sectors 0..6 (exact nullspace hygiene).
  void zero_nullspace_mt(MultiTensor_<double>& mt) const {
    for (int iext = 0; iext < 7; ++iext) {
      if (meta_[iext].null_count == 0) continue;
      auto ten = mt.at(iext);
      if (!ten) continue;
      auto& win = ten->storage_window();
      const auto& slices = interm_slices_[iext];
      const auto& tm = tmap_[iext];
      const size_t n_ext_blks = tm.nb[1] * tm.nb[2] * tm.nb[3];
      // Fast scan over blocks using DenomSectorDesc layout:
      RMAWindow<double>::visit_local({&win}, {&win},
          [&](size_t, const std::vector<const double*>&, const std::vector<double*>& outp) {
            double* base = outp[0];
            for (size_t eblk = 0; eblk < n_ext_blks; ++eblk) {
              // Compute block external size by taking difference or indexing axes
              size_t b1 = 0, b2 = 0, b3 = 0;
              b1 = eblk % tm.nb[1];
              b2 = (eblk / tm.nb[1]) % tm.nb[2];
              b3 = eblk / (tm.nb[1] * tm.nb[2]);
              size_t next = 1;
              switch (iext) {
                case DenominatorView::SEC_ARBS: next = ax_v_.sz[b1] * ax_v_.sz[b2]; break;
                case DenominatorView::SEC_ARBI: next = ax_v_.sz[b1] * ax_c_.sz[b2] * ax_v_.sz[b3]; break;
                case DenominatorView::SEC_AIRJ: next = ax_c_.sz[b1] * ax_v_.sz[b2] * ax_c_.sz[b3]; break;
                case DenominatorView::SEC_RISJ: next = ax_c_.sz[b1] * ax_c_.sz[b2]; break;
                case DenominatorView::SEC_AIRS: next = ax_c_.sz[b1] * ax_v_.sz[b2]; break;
                case DenominatorView::SEC_ARST: next = ax_v_.sz[b1]; break;
                case DenominatorView::SEC_RIST: next = ax_c_.sz[b1]; break;
                default: break;
              }
              for (size_t is = 0; is < slices.size(); ++is) {
                const IntermBlockSlice& sl = slices[is];
                double* blk = base + tm.phys_off[sl.b0 + tm.nb[0] * eblk];
                const size_t n0 = sl.n0;
                if (!sl.has_any_ret) {
                  std::fill_n(blk, n0 * next, 0.0);
                } else {
                  for (size_t col = 0; col < next; ++col) {
                    double* pcol = blk + n0 * col;
                    for (size_t j0 = 0; j0 < n0; ++j0)
                      if (sl.local_to_ret[j0] == kNullIdx) pcol[j0] = 0.0;
                  }
                }
              }
            }
          });
    }
  }

  // Exact A1-Schur RHS builder:
  //   schur_rhs_R = (src_mt ? src_R : 0) + M_{RD} (-M_{DD}^{-1} b_D)
  // Streams over b_d with ZERO t_red / work / residualq / to_orth allocation!
  void eval_schur_rhs_from_bd_impl(const Tensor_<double>& b_d,
                                   const MultiTensor_<double>* src_mt,
                                   MultiTensor_<double>& out_mt) const {
    if (!ready_) throw std::runtime_error("OrthogonalResidualContext::eval_schur_rhs_from_bd not initialized");
    const int nth = ::bagel::thread_budget::worker_threads();
    const size_t nc = nc_, nv = nv_;
    const size_t rx = rdim_[DenominatorView::SEC_ARBI];
    const size_t rh = rdim_[DenominatorView::SEC_AIRJ];
    const size_t rxh = rdim_[DenominatorView::SEC_AIRS];

    // Copy sectors 0..6 from src_mt -> out_mt (or zero out_mt if src_mt == nullptr)
    for (size_t s = 0; s < out_mt.nref(); ++s)
      out_mt.fac(s) = (src_mt && s < src_mt->nref()) ? src_mt->fac(s) : 0.0;
    for (int iext = 0; iext < 7; ++iext) {
      auto d_ten = out_mt.at(iext);
      if (!d_ten) continue;
      if (src_mt && src_mt->at(iext)) {
        auto s_ten = src_mt->at(iext);
        RMAWindow<double>::visit_local({&s_ten->storage_window()}, {&d_ten->storage_window()},
            [nth](size_t n, const std::vector<const double*>& in, const std::vector<double*>& outp) {
              const double* sp = in[0];
              double* dp = outp[0];
#ifdef _OPENMP
              #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(n >= 16384 && nth > 1)
#endif
              for (size_t j = 0; j < n; ++j) dp[j] = sp[j];
            });
      } else {
        auto& dwin = d_ten->storage_window();
        RMAWindow<double>::visit_local({&dwin}, {&dwin},
            [nth](size_t n, const std::vector<const double*>&, const std::vector<double*>& outp) {
              double* dp = outp[0];
#ifdef _OPENMP
              #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(n >= 16384 && nth > 1)
#endif
              for (size_t j = 0; j < n; ++j) dp[j] = 0.0;
            });
      }
    }
    zero_nullspace_mt(out_mt);

    const double* bd_base = b_d.storage_window().local_data();
    double* yarbi_base = const_cast<double*>(out_mt.at(DenominatorView::SEC_ARBI)->storage_window().local_data());
    double* yairj_base = const_cast<double*>(out_mt.at(DenominatorView::SEC_AIRJ)->storage_window().local_data());
    double* yairs_base = const_cast<double*>(out_mt.at(DenominatorView::SEC_AIRS)->storage_window().local_data());

    // Temporary raw airj accumulator (nc x nv x nc with rh) only if rh > 0; wait — we accumulate per-vb1
    // directly into a vector of size rh*nc*nv*nc? Wait: for TPE aug-dz, airj is 324 MB.
    // Even better: accumulate aibj->airj into a temporary vector only per vb? No, airj needs (cb0 <= cb2)
    // G_airj^{-1} = (2I + P_c)/3, which is INDEPENDENT across vb1!
    // Look at that: for a fixed vb1, y_airj(mu, i0, a1, i2) only mixes (i0, i2) within the SAME vb1!
    // So we accumulate per-vb1 raw airj inside a flat vector or per-vb1 buffer, then apply G_airj^{-1}
    // per vb1 cleanly! Wait: for TPE aug-dz (324 MB), 324 MB is tiny compared to 7.65 GB aibj, AND
    // we can allocate it only for the duration of this one-time setup call!
    std::vector<double> yr_airj_all(rh * nc * nv * nc, 0.0);
    std::vector<double> s_ca_all(nc * nv, 0.0);
    std::unique_ptr<std::mutex[]> vb_locks(new std::mutex[ax_v_.nblk]);
    const size_t nvpair = v_pairs_.size();
    const bool run_omp = (nvpair >= 2 && nth > 1);
    ::bagel::thread_budget::ParallelExceptionSlot exc;

#ifdef _OPENMP
    #pragma omp parallel num_threads(nth) proc_bind(close) if(run_omp)
#endif
    {
      ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(run_omp ? 1 : nth);
      std::vector<double> dxd01, dxd10, that01, that10, yrarbi01, yrarbi10, tmp_airj, s_ca_loc(nc * nv, 0.0);
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t pi = 0; pi < nvpair; ++pi) {
        if (exc.has_exception()) continue;
        exc.run([&]() {
          const size_t vb1 = v_pairs_[pi].first;
          const size_t vb3 = v_pairs_[pi].second;
          const size_t n1 = ax_v_.sz[vb1], o1 = ax_v_.off[vb1];
          const size_t n3 = ax_v_.sz[vb3], o3 = ax_v_.off[vb3];
          const double* ev1 = eig_v_.data() + o1;
          const double* ev3 = eig_v_.data() + o3;
          const size_t sz = nc * n1 * nc * n3;
          dxd01.resize(sz);
          that01.resize(sz);
          const auto& tm_d = tmap_[DenominatorView::SEC_AIBJ];
          // Read b_d_01 -> dxd01 = -(D / (D*(D+e0loc)+shift2)) * b_d_01
          for (size_t cb2 = 0; cb2 < ax_c_.nblk; ++cb2) {
            const size_t n2c = ax_c_.sz[cb2], o2c = ax_c_.off[cb2];
            for (size_t cb0 = 0; cb0 < ax_c_.nblk; ++cb0) {
              const size_t n0c = ax_c_.sz[cb0], o0c = ax_c_.off[cb0];
              const double* bblk = bd_base + tm_d.off4(cb0, vb1, cb2, vb3);
              for (size_t j3 = 0; j3 < n3; ++j3) {
                const double e3 = ev3[j3];
                for (size_t j2 = 0; j2 < n2c; ++j2) {
                  const double e32 = e3 - eig_c_[o2c + j2];
                  const size_t ic2 = o2c + j2;
                  for (size_t j1 = 0; j1 < n1; ++j1) {
                    const double e321 = e32 + ev1[j1];
                    const double* sp = bblk + n0c * (j1 + n1 * (j2 + n2c * j3));
                    double* dp = dxd01.data() + o0c + nc * (j1 + n1 * (ic2 + nc * j3));
                    for (size_t j0 = 0; j0 < n0c; ++j0) {
                      const double D = e321 - eig_c_[o0c + j0];
                      dp[j0] = -(D / (D * (D + e0loc_) + shift2_)) * sp[j0];
                    }
                  }
                }
              }
            }
          }
          if (vb1 < vb3) {
            dxd10.resize(sz);
            that10.resize(sz);
            for (size_t cb2 = 0; cb2 < ax_c_.nblk; ++cb2) {
              const size_t n2c = ax_c_.sz[cb2], o2c = ax_c_.off[cb2];
              for (size_t cb0 = 0; cb0 < ax_c_.nblk; ++cb0) {
                const size_t n0c = ax_c_.sz[cb0], o0c = ax_c_.off[cb0];
                const double* bblk = bd_base + tm_d.off4(cb0, vb3, cb2, vb1);
                for (size_t j1 = 0; j1 < n1; ++j1) {
                  const double e1 = ev1[j1];
                  for (size_t j2 = 0; j2 < n2c; ++j2) {
                    const double e12 = e1 - eig_c_[o2c + j2];
                    const size_t ic2 = o2c + j2;
                    for (size_t j3 = 0; j3 < n3; ++j3) {
                      const double e123 = e12 + ev3[j3];
                      const double* sp = bblk + n0c * (j3 + n3 * (j2 + n2c * j1));
                      double* dp = dxd10.data() + o0c + nc * (j3 + n3 * (ic2 + nc * j1));
                      for (size_t j0 = 0; j0 < n0c; ++j0) {
                        const double D = e123 - eig_c_[o0c + j0];
                        dp[j0] = -(D / (D * (D + e0loc_) + shift2_)) * sp[j0];
                      }
                    }
                  }
                }
              }
            }
            for (size_t j3 = 0; j3 < n3; ++j3)
              for (size_t i2 = 0; i2 < nc; ++i2)
                for (size_t j1 = 0; j1 < n1; ++j1) {
                  const double* p0 = dxd01.data() + nc * (j1 + n1 * (i2 + nc * j3));
                  const double* p1 = dxd10.data() + nc * (j3 + n3 * (i2 + nc * j1));
                  double* t0 = that01.data() + nc * (j1 + n1 * (i2 + nc * j3));
                  double* t1 = that10.data() + nc * (j3 + n3 * (i2 + nc * j1));
#ifdef _OPENMP
                  #pragma omp simd
#endif
                  for (size_t i0 = 0; i0 < nc; ++i0) {
                    t0[i0] = 8.0 * p0[i0] - 4.0 * p1[i0];
                    t1[i0] = 8.0 * p1[i0] - 4.0 * p0[i0];
                  }
                }
          } else {
            for (size_t j3 = 0; j3 < n3; ++j3)
              for (size_t i2 = 0; i2 < nc; ++i2)
                for (size_t j1 = 0; j1 < n1; ++j1) {
                  const double* p0 = dxd01.data() + nc * (j1 + n1 * (i2 + nc * j3));
                  const double* p1 = dxd01.data() + nc * (j3 + n3 * (i2 + nc * j1));
                  double* t0 = that01.data() + nc * (j1 + n1 * (i2 + nc * j3));
#ifdef _OPENMP
                  #pragma omp simd
#endif
                  for (size_t i0 = 0; i0 < nc; ++i0)
                    t0[i0] = 8.0 * p0[i0] - 4.0 * p1[i0];
                }
          }

          // Group 1b -> arbi: yrarbi = -0.5 * M_cx_arbi^T * that
          if (rx > 0) {
            yrarbi01.assign(rx * n1 * nc * n3, 0.0);
            call_dgemm("T", "N", rx, n1 * nc * n3, nc,
                       -0.5, M_cx_arbi_.data(), nc, that01.data(), nc,
                       0.0, yrarbi01.data(), rx);
            if (vb1 < vb3) {
              yrarbi10.assign(rx * n3 * nc * n1, 0.0);
              call_dgemm("T", "N", rx, n3 * nc * n1, nc,
                         -0.5, M_cx_arbi_.data(), nc, that10.data(), nc,
                         0.0, yrarbi10.data(), rx);
              scatter_y_arbi_vpair(vb1, vb3, nullptr, yarbi_base, yrarbi01.data(), yrarbi10.data(), /*add_diag=*/false);
            } else {
              scatter_y_arbi_vpair(vb1, vb3, nullptr, yarbi_base, yrarbi01.data(), yrarbi01.data(), /*add_diag=*/false);
            }
          }
          // Group 1b -> airj: +0.5 * M_xa_airj(vb3)^T * that01^T -> (rh x nc*n1*nc)
          if (rh > 0) {
            tmp_airj.resize(rh * nc * n1 * nc);
            call_dgemm("T", "T", rh, nc * n1 * nc, n3,
                       0.5, M_xa_airj_.data() + o3, nv, that01.data(), nc * n1 * nc,
                       0.0, tmp_airj.data(), rh);
            {
              std::lock_guard<std::mutex> lk(vb_locks[vb1]);
              double* dst_v = yr_airj_all.data() + rh * nc * nc * o1;
              const size_t tot = rh * nc * n1 * nc;
              for (size_t k = 0; k < tot; ++k) dst_v[k] += tmp_airj[k];
            }
            if (vb1 < vb3) {
              tmp_airj.resize(rh * nc * n3 * nc);
              call_dgemm("T", "T", rh, nc * n3 * nc, n1,
                         0.5, M_xa_airj_.data() + o1, nv, that10.data(), nc * n3 * nc,
                         0.0, tmp_airj.data(), rh);
              std::lock_guard<std::mutex> lk(vb_locks[vb3]);
              double* dst_v = yr_airj_all.data() + rh * nc * nc * o3;
              const size_t tot = rh * nc * n3 * nc;
              for (size_t k = 0; k < tot; ++k) dst_v[k] += tmp_airj[k];
            }
          }
          // Group 1b -> airs: s_ca(i0, a1) += 0.5 * sum_{i2, a3} that01(i0, a1, i2, a3) * F_ca(i2, a3)
          if (rxh > 0) {
            // Note: F_ca(nc x nv) at col o3..o3+n3-1 is contiguous vector of length nc*n3!
            call_dgemm("N", "N", nc * n1, 1, nc * n3,
                       0.5, that01.data(), nc * n1, F_ca_.data() + nc * o3, nc * n3,
                       1.0, s_ca_loc.data() + nc * o1, nc * n1);
            if (vb1 < vb3) {
              call_dgemm("N", "N", nc * n3, 1, nc * n1,
                         0.5, that10.data(), nc * n3, F_ca_.data() + nc * o1, nc * n1,
                         1.0, s_ca_loc.data() + nc * o3, nc * n3);
            }
          }
        });
      }
#ifdef _OPENMP
      #pragma omp critical
#endif
      {
        for (size_t k = 0; k < nc * nv; ++k) s_ca_all[k] += s_ca_loc[k];
      }
    }
    exc.rethrow_if_any();

    // Apply G_airj^{-1} = (2I + P_c)/3 to yr_airj_all and add into out_mt[airj]!
    if (rh > 0) {
      constexpr double c23 = 2.0 / 3.0;
      constexpr double c13 = 1.0 / 3.0;
      const auto& slices = interm_slices_[DenominatorView::SEC_AIRJ];
      const auto& tm = tmap_[DenominatorView::SEC_AIRJ];
#ifdef _OPENMP
      #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(ax_v_.nblk >= 2 && nth > 1)
#endif
      for (size_t vb1 = 0; vb1 < ax_v_.nblk; ++vb1) {
        const size_t n1 = ax_v_.sz[vb1], o1 = ax_v_.off[vb1];
        const double* src_v = yr_airj_all.data() + rh * nc * nc * o1;  // layout: (rh, i0, j1, i2)
        for (size_t cb2 = 0; cb2 < ax_c_.nblk; ++cb2) {
          const size_t n2c = ax_c_.sz[cb2], o2c = ax_c_.off[cb2];
          for (size_t cb0 = 0; cb0 < ax_c_.nblk; ++cb0) {
            const size_t n0c = ax_c_.sz[cb0], o0c = ax_c_.off[cb0];
            for (size_t is = 0; is < slices.size(); ++is) {
              const IntermBlockSlice& sl = slices[is];
              if (!sl.has_any_ret) continue;
              double* yblk = yairj_base + tm.off4(sl.b0, cb0, vb1, cb2);
              const size_t n0 = sl.n0;
              for (size_t j2 = 0; j2 < n2c; ++j2) {
                const size_t ic2 = o2c + j2;
                for (size_t j1 = 0; j1 < n1; ++j1) {
                  for (size_t j0c = 0; j0c < n0c; ++j0c) {
                    const size_t ic0 = o0c + j0c;
                    double* ycol = yblk + n0 * (j0c + n0c * (j1 + n1 * j2));
                    const double* p0 = src_v + rh * (ic0 + nc * (j1 + n1 * ic2));
                    const double* p1 = src_v + rh * (ic2 + nc * (j1 + n1 * ic0));
                    for (size_t j0 = 0; j0 < n0; ++j0) {
                      const size_t rr = sl.local_to_ret[j0];
                      if (rr != kNullIdx) ycol[j0] += c23 * p0[rr] + c13 * p1[rr];
                    }
                  }
                }
              }
            }
          }
        }
      }
    }

    // Add v_airs_aibj * s_ca_all into out_mt[airs]!
    if (rxh > 0) {
      const auto& slices = interm_slices_[DenominatorView::SEC_AIRS];
      const auto& tm = tmap_[DenominatorView::SEC_AIRS];
      for (size_t vb1 = 0; vb1 < ax_v_.nblk; ++vb1) {
        const size_t n1 = ax_v_.sz[vb1], o1 = ax_v_.off[vb1];
        for (size_t cb0 = 0; cb0 < ax_c_.nblk; ++cb0) {
          const size_t n0c = ax_c_.sz[cb0], o0c = ax_c_.off[cb0];
          for (size_t is = 0; is < slices.size(); ++is) {
            const IntermBlockSlice& sl = slices[is];
            if (!sl.has_any_ret) continue;
            double* yblk = yairs_base + tm.off3(sl.b0, cb0, vb1);
            const size_t n0 = sl.n0;
            for (size_t j1 = 0; j1 < n1; ++j1) {
              for (size_t j0c = 0; j0c < n0c; ++j0c) {
                const double sv = s_ca_all[(o0c + j0c) + nc * (o1 + j1)];
                double* ycol = yblk + n0 * (j0c + n0c * j1);
                for (size_t j0 = 0; j0 < n0; ++j0) {
                  const size_t rr = sl.local_to_ret[j0];
                  if (rr != kNullIdx) ycol[j0] += v_airs_aibj_[rr] * sv;
                }
              }
            }
          }
        }
      }
    }
  }

  void eval_schur_rhs_from_bd(const Tensor_<double>& b_d,
                              const MultiTensor_<double>& src_mt,
                              MultiTensor_<double>& out_mt) const {
    eval_schur_rhs_from_bd_impl(b_d, &src_mt, out_mt);
  }

  // Compute pure Schur correction M_{RD} (-M_{DD}^{-1} x_d_ref) into zeroed corr_out ONCE per state
  // (reused across all K batched lambda targets whose b_D^(k) = alpha_k * x_D^(PT2_E)!).
  void eval_schur_corr_from_bd(const Tensor_<double>& x_d_ref,
                               MultiTensor_<double>& corr_out) const {
    eval_schur_rhs_from_bd_impl(x_d_ref, nullptr, corr_out);
  }

  // =========================================================================
  // Zero-aibj RI-Streamed Helpers & Pass 1 / Pass 2 Entry Points
  // =========================================================================
  struct PreparedAibjState {
    const OrthogonalResidualContext* ctx = nullptr;
    const double* xarbi_base = nullptr;
    std::vector<double> m_airs;                  // nc * nv
    std::vector<std::vector<double>> dx_airj_v;  // [vb1] -> rh * nc * n1 * nc
    bool valid = false;
    bool is_zero = false;
  };

  size_t nc() const noexcept { return nc_; }
  size_t na() const noexcept { return na_; }
  size_t nv() const noexcept { return nv_; }
  double e0loc() const noexcept { return e0loc_; }
  double shift2() const noexcept { return shift2_; }
  const double* eig_c() const noexcept { return eig_c_.data(); }
  const double* eig_v() const noexcept { return eig_v_.data(); }
  const SectorAxisInfo& ax_c() const noexcept { return ax_c_; }
  const SectorAxisInfo& ax_v() const noexcept { return ax_v_; }
  size_t rdim(const int sec) const noexcept { return rdim_[sec]; }

  // Pre-gather 7-sector couplings (m_airs, dx_airj_v) ONCE before Pass 2 / Pass 3 tile sweeps.
  void prepare_aibj_state(const MultiTensor_<double>* amp7_mt, PreparedAibjState& out) const {
    if (!ready_) throw std::runtime_error("OrthogonalResidualContext::prepare_aibj_state not initialized");
    out.ctx = this;
    out.xarbi_base = nullptr;
    out.m_airs.assign(nc_ * nv_, 0.0);
    out.dx_airj_v.clear();
    out.valid = true;
    out.is_zero = (amp7_mt == nullptr);
    if (!amp7_mt) return;

    const auto& t_arbi = amp7_mt->at(DenominatorView::SEC_ARBI);
    const auto& t_airj = amp7_mt->at(DenominatorView::SEC_AIRJ);
    const auto& t_airs = amp7_mt->at(DenominatorView::SEC_AIRS);
    if (!t_arbi && !t_airj && !t_airs) {
      out.is_zero = true;
      return;
    }

    const int nth = ::bagel::thread_budget::worker_threads();
    const size_t nc = nc_, nv = nv_;
    const size_t rh = rdim_[DenominatorView::SEC_AIRJ];
    const size_t rxh = rdim_[DenominatorView::SEC_AIRS];

    out.xarbi_base = t_arbi ? t_arbi->storage_window().local_data() : nullptr;

    if (rxh > 0 && t_airs) {
      double* xairs_base = const_cast<double*>(t_airs->storage_window().local_data());
      std::vector<double> dx_airs(rxh * nc * nv, 0.0);
      for (size_t vb1 = 0; vb1 < ax_v_.nblk; ++vb1) {
        const size_t n1 = ax_v_.sz[vb1], o1 = ax_v_.off[vb1];
        for (size_t cb0 = 0; cb0 < ax_c_.nblk; ++cb0) {
          const size_t n0c = ax_c_.sz[cb0], o0c = ax_c_.off[cb0];
          std::vector<double> tile(rxh * n0c * n1, 0.0);
          gather_dx_tile_3d(DenominatorView::SEC_AIRS, cb0, vb1, n0c, n1,
                            eig_c_.data() + o0c, eig_v_.data() + o1, -1.0, 1.0, e0_,
                            xairs_base, false, 1.0, tile.data());
          for (size_t j1 = 0; j1 < n1; ++j1)
            for (size_t j0c = 0; j0c < n0c; ++j0c)
              std::copy_n(tile.data() + rxh * (j0c + n0c * j1), rxh,
                          dx_airs.data() + rxh * ((o0c + j0c) + nc * (o1 + j1)));
        }
      }
      call_dgemm("T", "N", 1, nc * nv, rxh, 1.0, v_airs_aibj_.data(), rxh, dx_airs.data(), rxh,
                 0.0, out.m_airs.data(), 1);
    }

    out.dx_airj_v.resize(ax_v_.nblk);
    if (rh > 0 && t_airj) {
      double* xairj_base = const_cast<double*>(t_airj->storage_window().local_data());
#ifdef _OPENMP
      #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(ax_v_.nblk >= 2 && nth > 1)
#endif
      for (size_t vb1 = 0; vb1 < ax_v_.nblk; ++vb1) {
        out.dx_airj_v[vb1].assign(rh * nc * ax_v_.sz[vb1] * nc, 0.0);
        gather_dx_airj_vblk(vb1, xairj_base, false, 1.0, out.dx_airj_v[vb1].data());
      }
    }
  }

  // Compute H01(i0, j1, i2, j3) and (when vb1 != vb3) H10(i0, j3, i2, j1) for any (vb1, vb3) pair.
  void eval_H_vpair(const PreparedAibjState& prep,
                    const size_t vb1, const size_t vb3,
                    std::vector<double>& dxarbi01, std::vector<double>& dxarbi10,
                    std::vector<double>& H01, std::vector<double>& H10) const {
    const size_t nc = nc_;
    const size_t n1 = ax_v_.sz[vb1], n3 = ax_v_.sz[vb3];
    const size_t sz = nc * n1 * nc * n3;
    H01.resize(sz);
    if (vb1 != vb3) H10.resize(sz);
    if (prep.is_zero) {
      std::fill_n(H01.data(), sz, 0.0);
      if (vb1 != vb3) std::fill_n(H10.data(), sz, 0.0);
      return;
    }
    const size_t rx = rdim_[DenominatorView::SEC_ARBI];
    const size_t rh = rdim_[DenominatorView::SEC_AIRJ];
    double* xarbi_base = const_cast<double*>(prep.xarbi_base);
    if (rx > 0 && xarbi_base) {
      dxarbi01.resize(rx * n1 * nc * n3);
      gather_dx_arbi_vpair(vb1, vb3, xarbi_base, false, 1.0, dxarbi01.data());
    } else {
      dxarbi01.assign(rx * n1 * nc * n3, 0.0);
    }
    const double* airj1 = (rh > 0 && vb1 < prep.dx_airj_v.size() && !prep.dx_airj_v[vb1].empty())
        ? prep.dx_airj_v[vb1].data() : nullptr;
    compute_H_vpair(vb1, vb3, prep.m_airs.data(), dxarbi01.data(), airj1, H01.data());
    if (vb1 != vb3) {
      if (rx > 0 && xarbi_base) {
        dxarbi10.resize(rx * n3 * nc * n1);
        gather_dx_arbi_vpair(vb3, vb1, xarbi_base, false, 1.0, dxarbi10.data());
      } else {
        dxarbi10.assign(rx * n3 * nc * n1, 0.0);
      }
      const double* airj3 = (rh > 0 && vb3 < prep.dx_airj_v.size() && !prep.dx_airj_v[vb3].empty())
          ? prep.dx_airj_v[vb3].data() : nullptr;
      compute_H_vpair(vb3, vb1, prep.m_airs.data(), dxarbi10.data(), airj3, H10.data());
    }
  }

  void prepare_schur_rhs_target(const MultiTensor_<double>* src_mt,
                                MultiTensor_<double>& out_mt) const {
    const int nth = ::bagel::thread_budget::worker_threads();
    if (src_mt != &out_mt) {
      for (size_t s = 0; s < out_mt.nref(); ++s)
        out_mt.fac(s) = (src_mt && s < src_mt->nref()) ? src_mt->fac(s) : 0.0;
      for (int iext = 0; iext < 7; ++iext) {
        auto d_ten = out_mt.at(iext);
        if (!d_ten) continue;
        if (src_mt && src_mt->at(iext)) {
          auto s_ten = src_mt->at(iext);
          RMAWindow<double>::visit_local({&s_ten->storage_window()}, {&d_ten->storage_window()},
              [nth](size_t n, const std::vector<const double*>& in, const std::vector<double*>& outp) {
                const double* sp = in[0];
                double* dp = outp[0];
#ifdef _OPENMP
                #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(n >= 16384 && nth > 1)
#endif
                for (size_t j = 0; j < n; ++j) dp[j] = sp[j];
              });
        } else {
          auto& dwin = d_ten->storage_window();
          RMAWindow<double>::visit_local({&dwin}, {&dwin},
              [nth](size_t n, const std::vector<const double*>&, const std::vector<double*>& outp) {
                double* dp = outp[0];
#ifdef _OPENMP
                #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(n >= 16384 && nth > 1)
#endif
                for (size_t j = 0; j < n; ++j) dp[j] = 0.0;
              });
        }
      }
    }
    zero_nullspace_mt(out_mt);
  }

  // Accumulate dxd01 (and dxd10 when vb1 < vb3) into arbi/airj/airs Schur RHS accumulators for one (vb1, vb3) pair.
  void accum_dxd_vpair_to_schur_rhs(
      const size_t vb1, const size_t vb3,
      const double* dxd01, const double* dxd10,
      double* yarbi_base,
      std::vector<double>& yr_airj_all,
      std::vector<double>& s_ca_loc,
      std::mutex* vb_locks,
      std::vector<double>& that01, std::vector<double>& that10,
      std::vector<double>& yrarbi01, std::vector<double>& yrarbi10,
      std::vector<double>& tmp_airj) const {
    const size_t nc = nc_, nv = nv_;
    const size_t n1 = ax_v_.sz[vb1], o1 = ax_v_.off[vb1];
    const size_t n3 = ax_v_.sz[vb3], o3 = ax_v_.off[vb3];
    const size_t sz = nc * n1 * nc * n3;
    const size_t rx = rdim_[DenominatorView::SEC_ARBI];
    const size_t rh = rdim_[DenominatorView::SEC_AIRJ];
    const size_t rxh = rdim_[DenominatorView::SEC_AIRS];

    that01.resize(sz);
    if (vb1 < vb3) {
      that10.resize(sz);
      for (size_t j3 = 0; j3 < n3; ++j3)
        for (size_t i2 = 0; i2 < nc; ++i2)
          for (size_t j1 = 0; j1 < n1; ++j1) {
            const double* p0 = dxd01 + nc * (j1 + n1 * (i2 + nc * j3));
            const double* p1 = dxd10 + nc * (j3 + n3 * (i2 + nc * j1));
            double* t0 = that01.data() + nc * (j1 + n1 * (i2 + nc * j3));
            double* t1 = that10.data() + nc * (j3 + n3 * (i2 + nc * j1));
#ifdef _OPENMP
            #pragma omp simd
#endif
            for (size_t i0 = 0; i0 < nc; ++i0) {
              t0[i0] = 8.0 * p0[i0] - 4.0 * p1[i0];
              t1[i0] = 8.0 * p1[i0] - 4.0 * p0[i0];
            }
          }
    } else {
      for (size_t j3 = 0; j3 < n3; ++j3)
        for (size_t i2 = 0; i2 < nc; ++i2)
          for (size_t j1 = 0; j1 < n1; ++j1) {
            const double* p0 = dxd01 + nc * (j1 + n1 * (i2 + nc * j3));
            const double* p1 = dxd01 + nc * (j3 + n3 * (i2 + nc * j1));
            double* t0 = that01.data() + nc * (j1 + n1 * (i2 + nc * j3));
#ifdef _OPENMP
            #pragma omp simd
#endif
            for (size_t i0 = 0; i0 < nc; ++i0)
              t0[i0] = 8.0 * p0[i0] - 4.0 * p1[i0];
          }
    }

    if (rx > 0 && yarbi_base) {
      yrarbi01.assign(rx * n1 * nc * n3, 0.0);
      call_dgemm("T", "N", rx, n1 * nc * n3, nc,
                 -0.5, M_cx_arbi_.data(), nc, that01.data(), nc,
                 0.0, yrarbi01.data(), rx);
      if (vb1 < vb3) {
        yrarbi10.assign(rx * n3 * nc * n1, 0.0);
        call_dgemm("T", "N", rx, n3 * nc * n1, nc,
                   -0.5, M_cx_arbi_.data(), nc, that10.data(), nc,
                   0.0, yrarbi10.data(), rx);
        scatter_y_arbi_vpair(vb1, vb3, nullptr, yarbi_base, yrarbi01.data(), yrarbi10.data(), /*add_diag=*/false);
      } else {
        scatter_y_arbi_vpair(vb1, vb3, nullptr, yarbi_base, yrarbi01.data(), yrarbi01.data(), /*add_diag=*/false);
      }
    }
    if (rh > 0 && !yr_airj_all.empty()) {
      tmp_airj.resize(rh * nc * n1 * nc);
      call_dgemm("T", "T", rh, nc * n1 * nc, n3,
                 0.5, M_xa_airj_.data() + o3, nv, that01.data(), nc * n1 * nc,
                 0.0, tmp_airj.data(), rh);
      {
        std::lock_guard<std::mutex> lk(vb_locks[vb1]);
        double* dst_v = yr_airj_all.data() + rh * nc * nc * o1;
        const size_t tot = rh * nc * n1 * nc;
        for (size_t k = 0; k < tot; ++k) dst_v[k] += tmp_airj[k];
      }
      if (vb1 < vb3) {
        tmp_airj.resize(rh * nc * n3 * nc);
        call_dgemm("T", "T", rh, nc * n3 * nc, n1,
                   0.5, M_xa_airj_.data() + o1, nv, that10.data(), nc * n3 * nc,
                   0.0, tmp_airj.data(), rh);
        std::lock_guard<std::mutex> lk(vb_locks[vb3]);
        double* dst_v = yr_airj_all.data() + rh * nc * nc * o3;
        const size_t tot = rh * nc * n3 * nc;
        for (size_t k = 0; k < tot; ++k) dst_v[k] += tmp_airj[k];
      }
    }
    if (rxh > 0 && !s_ca_loc.empty()) {
      call_dgemm("N", "N", nc * n1, 1, nc * n3,
                 0.5, that01.data(), nc * n1, F_ca_.data() + nc * o3, nc * n3,
                 1.0, s_ca_loc.data() + nc * o1, nc * n1);
      if (vb1 < vb3) {
        call_dgemm("N", "N", nc * n3, 1, nc * n1,
                   0.5, that10.data(), nc * n3, F_ca_.data() + nc * o1, nc * n1,
                   1.0, s_ca_loc.data() + nc * o3, nc * n3);
      }
    }
  }

  void finalize_schur_rhs_airj_airs(const std::vector<double>& yr_airj_all,
                                    const std::vector<double>& s_ca_all,
                                    MultiTensor_<double>& out_mt) const {
    const int nth = ::bagel::thread_budget::worker_threads();
    const size_t nc = nc_;
    const size_t rh = rdim_[DenominatorView::SEC_AIRJ];
    const size_t rxh = rdim_[DenominatorView::SEC_AIRS];
    if (rh > 0 && out_mt.at(DenominatorView::SEC_AIRJ)) {
      double* yairj_base = const_cast<double*>(out_mt.at(DenominatorView::SEC_AIRJ)->storage_window().local_data());
      constexpr double c23 = 2.0 / 3.0;
      constexpr double c13 = 1.0 / 3.0;
      const auto& slices = interm_slices_[DenominatorView::SEC_AIRJ];
      const auto& tm = tmap_[DenominatorView::SEC_AIRJ];
#ifdef _OPENMP
      #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(ax_v_.nblk >= 2 && nth > 1)
#endif
      for (size_t vb1 = 0; vb1 < ax_v_.nblk; ++vb1) {
        const size_t n1 = ax_v_.sz[vb1], o1 = ax_v_.off[vb1];
        const double* src_v = yr_airj_all.data() + rh * nc * nc * o1;
        for (size_t cb2 = 0; cb2 < ax_c_.nblk; ++cb2) {
          const size_t n2c = ax_c_.sz[cb2], o2c = ax_c_.off[cb2];
          for (size_t cb0 = 0; cb0 < ax_c_.nblk; ++cb0) {
            const size_t n0c = ax_c_.sz[cb0], o0c = ax_c_.off[cb0];
            for (size_t is = 0; is < slices.size(); ++is) {
              const IntermBlockSlice& sl = slices[is];
              if (!sl.has_any_ret) continue;
              double* yblk = yairj_base + tm.off4(sl.b0, cb0, vb1, cb2);
              const size_t n0 = sl.n0;
              for (size_t j2 = 0; j2 < n2c; ++j2) {
                const size_t ic2 = o2c + j2;
                for (size_t j1 = 0; j1 < n1; ++j1) {
                  for (size_t j0c = 0; j0c < n0c; ++j0c) {
                    const size_t ic0 = o0c + j0c;
                    double* ycol = yblk + n0 * (j0c + n0c * (j1 + n1 * j2));
                    const double* p0 = src_v + rh * (ic0 + nc * (j1 + n1 * ic2));
                    const double* p1 = src_v + rh * (ic2 + nc * (j1 + n1 * ic0));
                    for (size_t j0 = 0; j0 < n0; ++j0) {
                      const size_t rr = sl.local_to_ret[j0];
                      if (rr != kNullIdx) ycol[j0] += c23 * p0[rr] + c13 * p1[rr];
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
    if (rxh > 0 && out_mt.at(DenominatorView::SEC_AIRS)) {
      double* yairs_base = const_cast<double*>(out_mt.at(DenominatorView::SEC_AIRS)->storage_window().local_data());
      const auto& slices = interm_slices_[DenominatorView::SEC_AIRS];
      const auto& tm = tmap_[DenominatorView::SEC_AIRS];
      for (size_t vb1 = 0; vb1 < ax_v_.nblk; ++vb1) {
        const size_t n1 = ax_v_.sz[vb1], o1 = ax_v_.off[vb1];
        for (size_t cb0 = 0; cb0 < ax_c_.nblk; ++cb0) {
          const size_t n0c = ax_c_.sz[cb0], o0c = ax_c_.off[cb0];
          for (size_t is = 0; is < slices.size(); ++is) {
            const IntermBlockSlice& sl = slices[is];
            if (!sl.has_any_ret) continue;
            double* yblk = yairs_base + tm.off3(sl.b0, cb0, vb1);
            const size_t n0 = sl.n0;
            for (size_t j1 = 0; j1 < n1; ++j1) {
              for (size_t j0c = 0; j0c < n0c; ++j0c) {
                const double sv = s_ca_all[(o0c + j0c) + nc * (o1 + j1)];
                double* ycol = yblk + n0 * (j0c + n0c * j1);
                for (size_t j0 = 0; j0 < n0; ++j0) {
                  const size_t rr = sl.local_to_ret[j0];
                  if (rr != kNullIdx) ycol[j0] += v_airs_aibj_[rr] * sv;
                }
              }
            }
          }
        }
      }
    }
  }

  // Single-state Pass 1 entry point (delegates to multi-state eval_schur_rhs_from_bcv_batch).
  inline void eval_schur_rhs_from_bcv(const AibjBcvStore& bcv,
                                      const MultiTensor_<double>* src_mt,
                                      MultiTensor_<double>& out_mt) const;

  // Exact A1-Schur recovery of amp_aibj = -(bd_scale * b_d + M_{DR} x_7) / M_{DD} directly from orthogonal x_7!
  void recover_aibj(const MultiTensor_<double>& amp7_mt,
                    const Tensor_<double>& b_d,
                    Tensor_<double>& amp_aibj_out,
                    const double bd_scale = 1.0) const {
    if (!ready_) throw std::runtime_error("OrthogonalResidualContext::recover_aibj not initialized");
    const int nth = ::bagel::thread_budget::worker_threads();
    const size_t nc = nc_, nv = nv_;
    const size_t rx = rdim_[DenominatorView::SEC_ARBI];
    const size_t rh = rdim_[DenominatorView::SEC_AIRJ];
    const size_t rxh = rdim_[DenominatorView::SEC_AIRS];

    double* xarbi_base = const_cast<double*>(amp7_mt.at(DenominatorView::SEC_ARBI)->storage_window().local_data());
    double* xairj_base = const_cast<double*>(amp7_mt.at(DenominatorView::SEC_AIRJ)->storage_window().local_data());
    double* xairs_base = const_cast<double*>(amp7_mt.at(DenominatorView::SEC_AIRS)->storage_window().local_data());

    // 1. m_airs(nc x nv) = v_airs_aibj^T * dx_airs
    std::vector<double> m_airs(nc * nv, 0.0);
    if (rxh > 0) {
      std::vector<double> dx_airs(rxh * nc * nv, 0.0);
      for (size_t vb1 = 0; vb1 < ax_v_.nblk; ++vb1) {
        const size_t n1 = ax_v_.sz[vb1], o1 = ax_v_.off[vb1];
        for (size_t cb0 = 0; cb0 < ax_c_.nblk; ++cb0) {
          const size_t n0c = ax_c_.sz[cb0], o0c = ax_c_.off[cb0];
          std::vector<double> tile(rxh * n0c * n1, 0.0);
          gather_dx_tile_3d(DenominatorView::SEC_AIRS, cb0, vb1, n0c, n1,
                            eig_c_.data() + o0c, eig_v_.data() + o1, -1.0, 1.0, e0_,
                            xairs_base, false, 1.0, tile.data());
          for (size_t j1 = 0; j1 < n1; ++j1)
            for (size_t j0c = 0; j0c < n0c; ++j0c)
              std::copy_n(tile.data() + rxh * (j0c + n0c * j1), rxh,
                          dx_airs.data() + rxh * ((o0c + j0c) + nc * (o1 + j1)));
        }
      }
      call_dgemm("T", "N", 1, nc * nv, rxh, 1.0, v_airs_aibj_.data(), rxh, dx_airs.data(), rxh,
                 0.0, m_airs.data(), 1);
    }

    // 2. Gather dx_airj per virtual block (layout: for vb1, rh x nc * n1 * nc)
    std::vector<std::vector<double>> dx_airj_v(ax_v_.nblk);
    if (rh > 0) {
#ifdef _OPENMP
      #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if(ax_v_.nblk >= 2 && nth > 1)
#endif
      for (size_t vb1 = 0; vb1 < ax_v_.nblk; ++vb1) {
        dx_airj_v[vb1].assign(rh * nc * ax_v_.sz[vb1] * nc, 0.0);
        gather_dx_airj_vblk(vb1, xairj_base, false, 1.0, dx_airj_v[vb1].data());
      }
    }

    const double* bd_base = b_d.storage_window().local_data();
    auto& out_win = amp_aibj_out.storage_window();
    const size_t nvpair = v_pairs_.size();
    const bool run_omp = (nvpair >= 2 && nth > 1);
    RMAWindow<double>::visit_local({&out_win}, {&out_win},
        [&](size_t, const std::vector<const double*>&, const std::vector<double*>& outp) {
          double* abase = outp[0];
          ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
          #pragma omp parallel num_threads(nth) proc_bind(close) if(run_omp)
#endif
          {
            ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(run_omp ? 1 : nth);
            std::vector<double> dxarbi01, dxarbi10, H01, H10;
#ifdef _OPENMP
            #pragma omp for schedule(dynamic, 1)
#endif
            for (size_t pi = 0; pi < nvpair; ++pi) {
              if (exc.has_exception()) continue;
              exc.run([&]() {
                const size_t vb1 = v_pairs_[pi].first;
                const size_t vb3 = v_pairs_[pi].second;
                const size_t n1 = ax_v_.sz[vb1], o1 = ax_v_.off[vb1];
                const size_t n3 = ax_v_.sz[vb3], o3 = ax_v_.off[vb3];
                const double* ev1 = eig_v_.data() + o1;
                const double* ev3 = eig_v_.data() + o3;
                const size_t sz = nc * n1 * nc * n3;
                dxarbi01.resize(rx * n1 * nc * n3);
                gather_dx_arbi_vpair(vb1, vb3, xarbi_base, false, 1.0, dxarbi01.data());
                H01.resize(sz);
                compute_H_vpair(vb1, vb3, m_airs.data(), dxarbi01.data(),
                                rh > 0 ? dx_airj_v[vb1].data() : nullptr, H01.data());
                if (vb1 < vb3) {
                  dxarbi10.resize(rx * n3 * nc * n1);
                  gather_dx_arbi_vpair(vb3, vb1, xarbi_base, false, 1.0, dxarbi10.data());
                  H10.resize(sz);
                  compute_H_vpair(vb3, vb1, m_airs.data(), dxarbi10.data(),
                                  rh > 0 ? dx_airj_v[vb3].data() : nullptr, H10.data());
                }
                const auto& tm_d = tmap_[DenominatorView::SEC_AIBJ];
                for (size_t cb2 = 0; cb2 < ax_c_.nblk; ++cb2) {
                  const size_t n2c = ax_c_.sz[cb2], o2c = ax_c_.off[cb2];
                  for (size_t cb0 = 0; cb0 < ax_c_.nblk; ++cb0) {
                    const size_t n0c = ax_c_.sz[cb0], o0c = ax_c_.off[cb0];
                    const size_t off01 = tm_d.off4(cb0, vb1, cb2, vb3);
                    const double* b01 = bd_base + off01;
                    double* a01 = abase + off01;
                    for (size_t j3 = 0; j3 < n3; ++j3) {
                      const double e3 = ev3[j3];
                      for (size_t j2 = 0; j2 < n2c; ++j2) {
                        const double e32 = e3 - eig_c_[o2c + j2];
                        const size_t ic2 = o2c + j2;
                        for (size_t j1 = 0; j1 < n1; ++j1) {
                          const double e321 = e32 + ev1[j1];
                          const size_t b_col = n0c * (j1 + n1 * (j2 + n2c * j3));
                          const double* bp = b01 + b_col;
                          double* ap = a01 + b_col;
                          const double* h0p = H01.data() + o0c + nc * (j1 + n1 * (ic2 + nc * j3));
                          const double* h1_base = (vb1 < vb3) ? H10.data() : H01.data();
                          const size_t h1_stride = nc * n3;
                          const size_t h1_off = ic2 + nc * (j3 + n3 * (o0c + nc * j1));
                          for (size_t j0 = 0; j0 < n0c; ++j0) {
                            const double D = e321 - eig_c_[o0c + j0];
                            const double u = h0p[j0] + h1_base[h1_off + j0 * h1_stride];
                            ap[j0] = -(bd_scale * bp[j0] + u) / (D * (D + e0loc_) + shift2_);
                          }
                        }
                      }
                    }
                    if (vb1 < vb3) {
                      const size_t off10 = tm_d.off4(cb0, vb3, cb2, vb1);
                      const double* b10 = bd_base + off10;
                      double* a10 = abase + off10;
                      for (size_t j1 = 0; j1 < n1; ++j1) {
                        const double e1 = ev1[j1];
                        for (size_t j2 = 0; j2 < n2c; ++j2) {
                          const double e12 = e1 - eig_c_[o2c + j2];
                          const size_t ic2 = o2c + j2;
                          for (size_t j3 = 0; j3 < n3; ++j3) {
                            const double e123 = e12 + ev3[j3];
                            const size_t b_col = n0c * (j3 + n3 * (j2 + n2c * j1));
                            const double* bp = b10 + b_col;
                            double* ap = a10 + b_col;
                            const double* h1p = H10.data() + o0c + nc * (j3 + n3 * (ic2 + nc * j1));
                            const size_t h0_stride = nc * n1;
                            const size_t h0_off = ic2 + nc * (j1 + n1 * (o0c + nc * j3));
                            for (size_t j0 = 0; j0 < n0c; ++j0) {
                              const double D = e123 - eig_c_[o0c + j0];
                              const double u = h1p[j0] + H01[h0_off + j0 * h0_stride];
                              ap[j0] = -(bd_scale * bp[j0] + u) / (D * (D + e0loc_) + shift2_);
                            }
                          }
                        }
                      }
                    }
                  }
                }
              });
            }
          }
          exc.rethrow_if_any();
        });
  }

  // =========================================================================
  // MAIN PURE-ORTHOGONAL OPERATOR ACTION (ALL 13 EDGES, SINGLE OMP REGION!)
  //   - schur_mode == false: Full 8-sector y = (D^2 + eta^2) x + G^{-1} C (D x)
  //   - schur_mode == true:  7-sector Tile-Streamed A1-Schur (ZERO aibj storage!):
  //                          y_R = (M_{RR} - M_{RD} M_{DD}^{-1} M_{DR}) x_R
  //   - If inv_norm != 1.0:  fuses in-place x *= inv_norm on first read (zero extra pass!)
  // =========================================================================
  void apply(MultiTensor_<double>& x_mt,
             MultiTensor_<double>& y_mt,
             const bool schur_mode,
             const double inv_norm = 1.0) const {
    if (!ready_) throw std::runtime_error("OrthogonalResidualContext::apply not initialized");
    const bool do_scale = (inv_norm != 1.0);
    if (do_scale) {
      for (size_t s = 0; s < x_mt.nref(); ++s) x_mt.fac(s) *= inv_norm;
    }
    for (size_t s = 0; s < y_mt.nref(); ++s) y_mt.fac(s) = 0.0;

    const int nth = ::bagel::thread_budget::worker_threads();
    const size_t nc = nc_, na = na_, nv = nv_;
    const size_t nsq = na * na;
    const size_t a3 = na * nsq;
    const size_t rx = rdim_[DenominatorView::SEC_ARBI];
    const size_t rh = rdim_[DenominatorView::SEC_AIRJ];
    const size_t rxx = rdim_[DenominatorView::SEC_ARBS];
    const size_t rhh = rdim_[DenominatorView::SEC_RISJ];
    const size_t rxh = rdim_[DenominatorView::SEC_AIRS];
    const size_t rxxh = rdim_[DenominatorView::SEC_ARST];
    const size_t rxhh = rdim_[DenominatorView::SEC_RIST];
    const double s05 = std::sqrt(0.5);

    double* x_arbs = const_cast<double*>(x_mt.at(DenominatorView::SEC_ARBS)->storage_window().local_data());
    double* x_arbi = const_cast<double*>(x_mt.at(DenominatorView::SEC_ARBI)->storage_window().local_data());
    double* x_airj = const_cast<double*>(x_mt.at(DenominatorView::SEC_AIRJ)->storage_window().local_data());
    double* x_risj = const_cast<double*>(x_mt.at(DenominatorView::SEC_RISJ)->storage_window().local_data());
    double* x_airs = const_cast<double*>(x_mt.at(DenominatorView::SEC_AIRS)->storage_window().local_data());
    double* x_arst = const_cast<double*>(x_mt.at(DenominatorView::SEC_ARST)->storage_window().local_data());
    double* x_rist = const_cast<double*>(x_mt.at(DenominatorView::SEC_RIST)->storage_window().local_data());
    double* x_aibj = (!schur_mode && x_mt.at(DenominatorView::SEC_AIBJ))
        ? const_cast<double*>(x_mt.at(DenominatorView::SEC_AIBJ)->storage_window().local_data()) : nullptr;

    double* y_arbs = const_cast<double*>(y_mt.at(DenominatorView::SEC_ARBS)->storage_window().local_data());
    double* y_arbi = const_cast<double*>(y_mt.at(DenominatorView::SEC_ARBI)->storage_window().local_data());
    double* y_airj = const_cast<double*>(y_mt.at(DenominatorView::SEC_AIRJ)->storage_window().local_data());
    double* y_risj = const_cast<double*>(y_mt.at(DenominatorView::SEC_RISJ)->storage_window().local_data());
    double* y_airs = const_cast<double*>(y_mt.at(DenominatorView::SEC_AIRS)->storage_window().local_data());
    double* y_arst = const_cast<double*>(y_mt.at(DenominatorView::SEC_ARST)->storage_window().local_data());
    double* y_rist = const_cast<double*>(y_mt.at(DenominatorView::SEC_RIST)->storage_window().local_data());
    double* y_aibj = (!schur_mode && y_mt.at(DenominatorView::SEC_AIBJ))
        ? const_cast<double*>(y_mt.at(DenominatorView::SEC_AIBJ)->storage_window().local_data()) : nullptr;

    // Reusable compact dense buffers for small sectors ONLY (ZERO copies of aibj/arbs/arbi!)
    auto ensure_zero = [](std::vector<double>& vec, size_t n) {
      if (vec.size() != n) vec.assign(n, 0.0);
      else if (n > 0) std::fill_n(vec.data(), n, 0.0);
    };
    auto ensure_size = [](std::vector<double>& vec, size_t n) {
      if (vec.size() != n) vec.resize(n);
    };
    ensure_size(ws_.dx_risj, rhh * nc * nc);
    ensure_zero(ws_.yr_risj, rhh * nc * nc);
    ensure_size(ws_.dx_airs, rxh * nc * nv);
    ensure_zero(ws_.yr_airs, rxh * nc * nv);
    ensure_size(ws_.dx_arst, rxxh * nv);
    ensure_zero(ws_.yr_arst, rxxh * nv);
    ensure_size(ws_.dx_rist, rxhh * nc);
    ensure_zero(ws_.yr_rist, rxhh * nc);

    ensure_zero(ws_.m_airs, nc * nv);
    ensure_zero(ws_.s_ca_aibj, nc * nv);
    ensure_size(ws_.Q_arst, a3 * nv);
    ensure_size(ws_.q_tr_arst, na * nv);
    ensure_size(ws_.q_arbi, rx * nv);
    ensure_zero(ws_.U_arst, a3 * nv);
    ensure_zero(ws_.v_tr_arst, na * nv);
    ensure_zero(ws_.t_arbi_ca, rx * nv);
    ensure_size(ws_.Q_rist, a3 * nc);
    ensure_size(ws_.q_tr_risj, na * nc);
    ensure_size(ws_.q_airj, rh * nc);
    ensure_zero(ws_.U_rist, a3 * nc);
    ensure_zero(ws_.v_tr_rist, na * nc);
    ensure_zero(ws_.t_airj_ca, rh * nc);
    ensure_size(ws_.T_arst_arbs_1, rxx * na * nv);
    ensure_size(ws_.T_arst_arbs_2, rxx * na * nv);
    ensure_zero(ws_.T_arbs_f, rxx * na * nv);
    ensure_size(ws_.T_risj_airj, rh * na * nc * nc);
    ensure_zero(ws_.S3_risj, rh * na * nc * nc);
    ensure_size(ws_.Y3_a, rhh * nc * nc);
    ensure_size(ws_.Y3_b, rhh * nc * nc);
    ensure_size(ws_.T_airs_arbi, (2 * rx * na) * nc * nv);
    ensure_size(ws_.T_airs_airj, (2 * rh * na) * nc * nv);
    ensure_zero(ws_.S_arbi_airs, (2 * rx * na) * nc * nv);
    ensure_zero(ws_.S_airj_airs, (2 * rh * na) * nc * nv);

    if (ws_.dx_airj_v.size() != ax_v_.nblk) ws_.dx_airj_v.resize(ax_v_.nblk);
    if (ws_.yr_airj_v.size() != ax_v_.nblk) ws_.yr_airj_v.resize(ax_v_.nblk);
    for (size_t vb = 0; vb < ax_v_.nblk; ++vb) {
      ensure_size(ws_.dx_airj_v[vb], rh * nc * ax_v_.sz[vb] * nc);
      ensure_zero(ws_.yr_airj_v[vb], rh * nc * ax_v_.sz[vb] * nc);
    }

    auto& dx_risj = ws_.dx_risj;
    auto& yr_risj = ws_.yr_risj;
    auto& dx_airs = ws_.dx_airs;
    auto& yr_airs = ws_.yr_airs;
    auto& dx_arst = ws_.dx_arst;
    auto& yr_arst = ws_.yr_arst;
    auto& dx_rist = ws_.dx_rist;
    auto& yr_rist = ws_.yr_rist;
    auto& m_airs = ws_.m_airs;
    auto& s_ca_aibj = ws_.s_ca_aibj;
    auto& Q_arst = ws_.Q_arst;
    auto& q_tr_arst = ws_.q_tr_arst;
    auto& q_arbi = ws_.q_arbi;
    auto& U_arst = ws_.U_arst;
    auto& v_tr_arst = ws_.v_tr_arst;
    auto& t_arbi_ca = ws_.t_arbi_ca;
    auto& Q_rist = ws_.Q_rist;
    auto& q_tr_risj = ws_.q_tr_risj;
    auto& q_airj = ws_.q_airj;
    auto& U_rist = ws_.U_rist;
    auto& v_tr_rist = ws_.v_tr_rist;
    auto& t_airj_ca = ws_.t_airj_ca;
    auto& T_arst_arbs_1 = ws_.T_arst_arbs_1;
    auto& T_arst_arbs_2 = ws_.T_arst_arbs_2;
    auto& T_arbs_f = ws_.T_arbs_f;
    auto& T_risj_airj = ws_.T_risj_airj;
    auto& S3_risj = ws_.S3_risj;
    auto& Y3_a = ws_.Y3_a;
    auto& Y3_b = ws_.Y3_b;
    auto& T_airs_arbi = ws_.T_airs_arbi;
    auto& T_airs_airj = ws_.T_airs_airj;
    auto& S_arbi_airs = ws_.S_arbi_airs;
    auto& S_airj_airs = ws_.S_airj_airs;
    auto& dx_airj_v = ws_.dx_airj_v;
    auto& yr_airj_v = ws_.yr_airj_v;
    std::unique_ptr<std::mutex[]> vb_locks(new std::mutex[ax_v_.nblk]);
    std::unique_ptr<std::mutex[]> cb_locks(new std::mutex[ax_c_.nblk]);

    const size_t nvpair = v_pairs_.size();
    const size_t n_cv = nc * nv;
    const size_t rxa = rx * na;
    const size_t rha = rh * na;
    ::bagel::thread_budget::ParallelExceptionSlot exc;

#ifdef _OPENMP
    #pragma omp parallel num_threads(nth) proc_bind(close) if(nth > 1)
#endif
    {
      ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(1);
      ThreadScratch ts;
      auto& tbuf0 = ts.t0;
      auto& tbuf1 = ts.t1;
      auto& tbuf2 = ts.t2;
      auto& tbuf3 = ts.t3;
      auto& tbuf4 = ts.t4;
      auto& tbuf5 = ts.t5;
      auto& tbuf6 = ts.t6;
      auto& tbuf7 = ts.t7;
      ts.s_ca_loc.assign(n_cv, 0.0);
      auto& s_ca_loc = ts.s_ca_loc;

      // =====================================================================
      // STAGE 1: Pack small sectors (risj, airs, arst, rist) & per-vb dx_airj
      // =====================================================================
      // 1a. Pack dx_arst (rxxh x nv) and dx_airj_v[vb] in parallel over ax_v_.nblk
#ifdef _OPENMP
      #pragma omp for schedule(static) nowait
#endif
      for (size_t vb = 0; vb < ax_v_.nblk; ++vb) {
        if (exc.has_exception()) continue;
        exc.run([&]() {
          const size_t n1 = ax_v_.sz[vb], o1 = ax_v_.off[vb];
          if (rxxh > 0) {
            gather_dx_tile_2d(DenominatorView::SEC_ARST, vb, n1,
                              eig_v_.data() + o1, 1.0, e0_,
                              x_arst, do_scale, inv_norm,
                              dx_arst.data() + rxxh * o1);
          } else if (do_scale) {
            const auto& slices = interm_slices_[DenominatorView::SEC_ARST];
            const auto& tm = tmap_[DenominatorView::SEC_ARST];
            for (size_t is = 0; is < slices.size(); ++is) {
              double* blk = x_arst + tm.off2(slices[is].b0, vb);
              const size_t tot = slices[is].n0 * n1;
              for (size_t k = 0; k < tot; ++k) blk[k] *= inv_norm;
            }
          }
          if (rh > 0) {
            gather_dx_airj_vblk(vb, x_airj, do_scale, inv_norm, dx_airj_v[vb].data());
          } else if (do_scale) {
            const auto& slices = interm_slices_[DenominatorView::SEC_AIRJ];
            const auto& tm = tmap_[DenominatorView::SEC_AIRJ];
            for (size_t cb2 = 0; cb2 < ax_c_.nblk; ++cb2)
              for (size_t cb0 = 0; cb0 < ax_c_.nblk; ++cb0)
                for (size_t is = 0; is < slices.size(); ++is) {
                  double* blk = x_airj + tm.off4(slices[is].b0, cb0, vb, cb2);
                  const size_t tot = slices[is].n0 * ax_c_.sz[cb0] * n1 * ax_c_.sz[cb2];
                  for (size_t k = 0; k < tot; ++k) blk[k] *= inv_norm;
                }
          }
        });
      }

      // 1b. Pack dx_rist (rxhh x nc) and dx_risj (rhh x nc*nc)
#ifdef _OPENMP
      #pragma omp for schedule(static) nowait
#endif
      for (size_t cb2 = 0; cb2 < ax_c_.nblk; ++cb2) {
        if (exc.has_exception()) continue;
        exc.run([&]() {
          const size_t n2 = ax_c_.sz[cb2], o2 = ax_c_.off[cb2];
          if (rxhh > 0) {
            gather_dx_tile_2d(DenominatorView::SEC_RIST, cb2, n2,
                              eig_c_.data() + o2, -1.0, e0_,
                              x_rist, do_scale, inv_norm,
                              dx_rist.data() + rxhh * o2);
          } else if (do_scale) {
            const auto& slices = interm_slices_[DenominatorView::SEC_RIST];
            const auto& tm = tmap_[DenominatorView::SEC_RIST];
            for (size_t is = 0; is < slices.size(); ++is) {
              double* blk = x_rist + tm.off2(slices[is].b0, cb2);
              const size_t tot = slices[is].n0 * n2;
              for (size_t k = 0; k < tot; ++k) blk[k] *= inv_norm;
            }
          }
          for (size_t cb0 = 0; cb0 < ax_c_.nblk; ++cb0) {
            const size_t n0c = ax_c_.sz[cb0], o0c = ax_c_.off[cb0];
            if (rhh > 0) {
              tbuf0.resize(rhh * n0c * n2);
              gather_dx_tile_3d(DenominatorView::SEC_RISJ, cb0, cb2, n0c, n2,
                                eig_c_.data() + o0c, eig_c_.data() + o2, -1.0, -1.0, e0_,
                                x_risj, do_scale, inv_norm, tbuf0.data());
              for (size_t j2 = 0; j2 < n2; ++j2)
                for (size_t j0 = 0; j0 < n0c; ++j0)
                  std::copy_n(tbuf0.data() + rhh * (j0 + n0c * j2), rhh,
                              dx_risj.data() + rhh * ((o0c + j0) + nc * (o2 + j2)));
            } else if (do_scale) {
              const auto& slices = interm_slices_[DenominatorView::SEC_RISJ];
              const auto& tm = tmap_[DenominatorView::SEC_RISJ];
              for (size_t is = 0; is < slices.size(); ++is) {
                double* blk = x_risj + tm.off3(slices[is].b0, cb0, cb2);
                const size_t tot = slices[is].n0 * n0c * n2;
                for (size_t k = 0; k < tot; ++k) blk[k] *= inv_norm;
              }
            }
          }
        });
      }

      // 1c. Pack dx_airs (rxh x nc*nv)
      const size_t n_airs_blks = ax_c_.nblk * ax_v_.nblk;
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (size_t bi = 0; bi < n_airs_blks; ++bi) {
        if (exc.has_exception()) continue;
        exc.run([&]() {
          const size_t cb0 = bi % ax_c_.nblk;
          const size_t vb1 = bi / ax_c_.nblk;
          const size_t n0c = ax_c_.sz[cb0], o0c = ax_c_.off[cb0];
          const size_t n1 = ax_v_.sz[vb1], o1 = ax_v_.off[vb1];
          if (rxh > 0) {
            tbuf0.resize(rxh * n0c * n1);
            gather_dx_tile_3d(DenominatorView::SEC_AIRS, cb0, vb1, n0c, n1,
                              eig_c_.data() + o0c, eig_v_.data() + o1, -1.0, 1.0, e0_,
                              x_airs, do_scale, inv_norm, tbuf0.data());
            for (size_t j1 = 0; j1 < n1; ++j1)
              for (size_t j0 = 0; j0 < n0c; ++j0)
                std::copy_n(tbuf0.data() + rxh * (j0 + n0c * j1), rxh,
                            dx_airs.data() + rxh * ((o0c + j0) + nc * (o1 + j1)));
          } else if (do_scale) {
            const auto& slices = interm_slices_[DenominatorView::SEC_AIRS];
            const auto& tm = tmap_[DenominatorView::SEC_AIRS];
            for (size_t is = 0; is < slices.size(); ++is) {
              double* blk = x_airs + tm.off3(slices[is].b0, cb0, vb1);
              const size_t tot = slices[is].n0 * n0c * n1;
              for (size_t k = 0; k < tot; ++k) blk[k] *= inv_norm;
            }
          }
        });
      }
      // Implicit barrier after 1c: dx_arst, dx_rist, dx_risj, dx_airs, dx_airj_v are ALL ready!

      // =====================================================================
      // STAGE 1.5: Outgoing arst/rist + airs->arbi/airj + airs->arst/rist + risj<->rist
      // =====================================================================
      // Parallel over virtual blocks vb: Q_arst, q_tr_arst, q_arbi, T_arst_arbs_{1,2},
      // m_airs, T_airs_arbi, T_airs_airj, arst->airs, airs->U_arst/v_tr_arst!
#ifdef _OPENMP
      #pragma omp for schedule(static) nowait
#endif
      for (size_t vb = 0; vb < ax_v_.nblk; ++vb) {
        if (exc.has_exception()) continue;
        exc.run([&]() {
          const size_t n1 = ax_v_.sz[vb], o1 = ax_v_.off[vb];
          // 6b: Outgoing arst (ONE Z_xxh^T DGEMM + W_tr_xxh^T + W_arbi_arst^T)
          if (rxxh > 0) {
            const double* da = dx_arst.data() + rxxh * o1;
            double* qa = Q_arst.data() + a3 * o1;
            call_dgemm("T", "N", a3, n1, rxxh, 1.0, Z_xxh_.data(), rxxh, da, rxxh, 0.0, qa, a3);
            call_dgemm("T", "N", na, n1, rxxh, 1.0, W_tr_xxh_.data(), rxxh, da, rxxh, 0.0,
                       q_tr_arst.data() + na * o1, na);
            if (rx > 0) {
              call_dgemm("T", "N", rx, n1, rxxh, 1.0, W_arbi_arst_.data(), rxxh, da, rxxh, 0.0,
                         q_arbi.data() + rx * o1, rx);
            }
            // 6b-i: T_arst_arbs_1(rxx, na, n1) & T_arst_arbs_2(rxx, na, n1)
            if (rxx > 0) {
              // Q_arst has shape (a^2 x na*n1): (k0 + a*k1, k2 + a*j1)!
              call_dgemm("N", "N", rxx, na * n1, nsq, s05, Y_xx_.data(), rxx, qa, nsq,
                         0.0, T_arst_arbs_1.data() + rxx * na * o1, rxx);
              // For T_arst_arbs_2, transpose (k0, k1) -> (k1, k0) inside each (k2, j1) column!
              tbuf0.resize(nsq * na * n1);
              for (size_t col = 0; col < na * n1; ++col) {
                const double* src_c = qa + nsq * col;
                double* dst_c = tbuf0.data() + nsq * col;
                for (size_t k1 = 0; k1 < na; ++k1)
                  for (size_t k0 = 0; k0 < na; ++k0)
                    dst_c[k1 + na * k0] = src_c[k0 + na * k1];
              }
              call_dgemm("N", "N", rxx, na * n1, nsq, s05, Y_xx_.data(), rxx, tbuf0.data(), nsq,
                         0.0, T_arst_arbs_2.data() + rxx * na * o1, rxx);
            }
          }
          // airs-based small transforms for columns (nc * n1)
          if (rxh > 0) {
            const size_t ncols = nc * n1;
            const double* da = dx_airs.data() + rxh * nc * o1;
            // m_airs(nc * n1) = v_airs_aibj^T * dx_airs
            call_dgemm("T", "N", 1, ncols, rxh, 1.0, v_airs_aibj_.data(), rxh, da, rxh,
                       0.0, m_airs.data() + nc * o1, 1);
            // T_airs_arbi(2*rx*a, nc*n1) = K_airs_arbi * dx_airs
            if (rx > 0) {
              call_dgemm("N", "N", 2 * rxa, ncols, rxh, 1.0, K_airs_arbi_.data(), 2 * rxa,
                         da, rxh, 0.0, T_airs_arbi.data() + (2 * rxa) * nc * o1, 2 * rxa);
            }
            // T_airs_airj(2*rh*a, nc*n1) = K_airs_airj * dx_airs
            if (rh > 0) {
              call_dgemm("N", "N", 2 * rha, ncols, rxh, 1.0, K_airs_airj_.data(), 2 * rha,
                         da, rxh, 0.0, T_airs_airj.data() + (2 * rha) * nc * o1, 2 * rha);
            }
            // 6a-ii: airs -> U_arst + v_tr_arst (per j1 in vb!)
            if (rxxh > 0) {
              tbuf0.resize(rxh * na);        // taf(rxh x na)
              tbuf1.resize(2 * nsq * na);    // expanded Y_xh^T * taf -> [e0; e1] per k
              for (size_t j1 = 0; j1 < n1; ++j1) {
                const size_t ga1 = o1 + j1;
                const double* dx_a1 = dx_airs.data() + rxh * nc * ga1;
                // taf(rxh x na) = dx_a1(rxh x nc) * F_cx(nc x na)
                call_dgemm("N", "N", rxh, na, nc, 1.0, dx_a1, rxh, F_cx_.data(), nc, 0.0, tbuf0.data(), rxh);
                // Expand [e0; e1](2*nsq x na) = Y_xh(rxh x 2*nsq)^T * taf(rxh x na)
                call_dgemm("T", "N", 2 * nsq, na, rxh, 1.0, Y_xh_.data(), rxh, tbuf0.data(), rxh,
                           0.0, tbuf1.data(), 2 * nsq);
                double* u_a1 = U_arst.data() + a3 * ga1;
                for (size_t k = 0; k < na; ++k) {
                  const double* e0 = tbuf1.data() + (2 * nsq) * k;
                  const double* e1 = e0 + nsq;
                  for (size_t p2 = 0; p2 < na; ++p2) {
                    for (size_t p1 = 0; p1 < na; ++p1) {
                      const size_t c0 = p1 + na * p2;
                      u_a1[p1 + na * (k + na * p2)] -= e1[c0];
                      u_a1[k + na * (p1 + na * p2)] -= e0[c0];
                    }
                  }
                }
                // v_tr_arst(na, ga1) += sum_{k, nu} P_airs_tr(k0 + a*k, nu) * taf(nu, k)
                double* vtr = v_tr_arst.data() + na * ga1;
                for (size_t k = 0; k < na; ++k) {
                  const double* tk = tbuf0.data() + rxh * k;
                  for (size_t k0 = 0; k0 < na; ++k0) {
                    double acc = 0.0;
                    const size_t row = k0 + na * k;
                    for (size_t nu = 0; nu < rxh; ++nu)
                      acc += P_airs_tr_[row + nsq * nu] * tk[nu];
                    vtr[k0] += acc;
                  }
                }
              }
              // 6b-ii: arst -> airs (exact transpose of 6a-ii!)
              tbuf2.resize(2 * nsq * na);
              tbuf3.resize(rxh * na);  // uk(rxh x na)
              for (size_t j1 = 0; j1 < n1; ++j1) {
                const size_t ga1 = o1 + j1;
                const double* qa = Q_arst.data() + a3 * ga1;
                for (size_t k = 0; k < na; ++k) {
                  double* q0 = tbuf2.data() + (2 * nsq) * k;
                  double* q1 = q0 + nsq;
                  for (size_t p2 = 0; p2 < na; ++p2) {
                    for (size_t p1 = 0; p1 < na; ++p1) {
                      const size_t c0 = p1 + na * p2;
                      q0[c0] = -qa[k + na * (p1 + na * p2)];
                      q1[c0] = -qa[p1 + na * (k + na * p2)];
                    }
                  }
                }
                // uk(rxh x na) = Y_xh(rxh x 2*nsq) * [q0; q1](2*nsq x na)
                call_dgemm("N", "N", rxh, na, 2 * nsq, 1.0, Y_xh_.data(), rxh, tbuf2.data(), 2 * nsq,
                           0.0, tbuf3.data(), rxh);
                // Add P_airs_tr^T * q_tr_arst
                const double* qtr = q_tr_arst.data() + na * ga1;
                for (size_t k = 0; k < na; ++k) {
                  double* ukk = tbuf3.data() + rxh * k;
                  for (size_t k0 = 0; k0 < na; ++k0) {
                    const double qv = qtr[k0];
                    const size_t row = k0 + na * k;
                    for (size_t nu = 0; nu < rxh; ++nu)
                      ukk[nu] += P_airs_tr_[row + nsq * nu] * qv;
                  }
                }
                // yr_airs(rxh, nc, ga1) += uk(rxh x na) * F_cx(nc x na)^T
                call_dgemm("N", "T", rxh, nc, na, 1.0, tbuf3.data(), rxh, F_cx_.data(), nc,
                           1.0, yr_airs.data() + rxh * nc * ga1, rxh);
              }
            }
          }
        });
      }

      // Parallel over closed blocks cb: Q_rist, q_tr_risj, q_airj, T_risj_airj,
      // risj -> U_rist/v_tr_rist, rist -> risj, airs -> U_rist!
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (size_t cb = 0; cb < ax_c_.nblk; ++cb) {
        if (exc.has_exception()) continue;
        exc.run([&]() {
          const size_t n0c = ax_c_.sz[cb], o0c = ax_c_.off[cb];
          // 7b: Outgoing rist
          if (rxhh > 0) {
            const double* dr = dx_rist.data() + rxhh * o0c;
            double* qr = Q_rist.data() + a3 * o0c;
            call_dgemm("T", "N", a3, n0c, rxhh, 1.0, Z_xhh_.data(), rxhh, dr, rxhh, 0.0, qr, a3);
            call_dgemm("T", "N", na, n0c, rxhh, 1.0, W_tr_xhh_risj_.data(), rxhh, dr, rxhh, 0.0,
                       q_tr_risj.data() + na * o0c, na);
            if (rh > 0) {
              call_dgemm("T", "N", rh, n0c, rxhh, 1.0, W_airj_rist_.data(), rxhh, dr, rxhh, 0.0,
                         q_airj.data() + rh * o0c, rh);
            }
          }
          // 3a: T_risj_airj(rh*a, nc*n0c) = K_risj_airj * dx_risj(:, :, cb)
          if (rh > 0 && rhh > 0) {
            call_dgemm("N", "N", rha, nc * n0c, rhh, 1.0, K_risj_airj_.data(), rha,
                       dx_risj.data() + rhh * nc * o0c, rhh,
                       0.0, T_risj_airj.data() + rha * nc * o0c, rha);
          }
          // 7a-i: airs -> U_rist(a3, i2) for i2 in cb!
          if (rxhh > 0 && rxh > 0) {
            tbuf0.resize(rxh * nv);      // dx_airs slice at fixed i2: (rxh x nv)
            tbuf1.resize(rxh * na);      // taf = dx_i2 * F_xa^T: (rxh x na)
            tbuf2.resize(2 * nsq * na);  // Y_xh^T * taf
            for (size_t j0 = 0; j0 < n0c; ++j0) {
              const size_t gi2 = o0c + j0;
              for (size_t a1 = 0; a1 < nv; ++a1)
                std::copy_n(dx_airs.data() + rxh * (gi2 + nc * a1), rxh, tbuf0.data() + rxh * a1);
              call_dgemm("N", "T", rxh, na, nv, 1.0, tbuf0.data(), rxh, F_xa_.data(), na, 0.0, tbuf1.data(), rxh);
              call_dgemm("T", "N", 2 * nsq, na, rxh, 1.0, Y_xh_.data(), rxh, tbuf1.data(), rxh,
                         0.0, tbuf2.data(), 2 * nsq);
              double* ur = U_rist.data() + a3 * gi2;
              for (size_t u = 0; u < na; ++u) {
                const double* e0 = tbuf2.data() + (2 * nsq) * u;
                const double* e1 = e0 + nsq;
                for (size_t r3 = 0; r3 < na; ++r3) {
                  for (size_t r2 = 0; r2 < na; ++r2) {
                    const size_t c0 = r2 + na * r3;
                    ur[r2 + na * (r3 + na * u)] += e0[c0];
                    ur[r2 + na * (u + na * r3)] += e1[c0];
                  }
                }
              }
            }
          }
          // 7a-ii: risj -> U_rist + v_tr_rist for j in cb!
          if (rxhh > 0 && rhh > 0) {
            tbuf0.resize(rhh * na);
            tbuf1.resize(nsq * na);
            for (size_t j0 = 0; j0 < n0c; ++j0) {
              const size_t gj = o0c + j0;
              // tf(rhh x na) = 2*s05 * dx_risj(:, :, gj)(rhh x nc) * F_cx(nc x na)
              call_dgemm("N", "N", rhh, na, nc, 2.0 * s05, dx_risj.data() + rhh * nc * gj, rhh,
                         F_cx_.data(), nc, 0.0, tbuf0.data(), rhh);
              // ehh(nsq x na) = Y_hh(rhh x nsq)^T * tf(rhh x na)
              call_dgemm("T", "N", nsq, na, rhh, 1.0, Y_hh_.data(), rhh, tbuf0.data(), rhh,
                         0.0, tbuf1.data(), nsq);
              double* ur = U_rist.data() + a3 * gj;
              double* vtr = v_tr_rist.data() + na * gj;
              for (size_t u = 0; u < na; ++u) {
                const double* eh = tbuf1.data() + nsq * u;
                for (size_t r3 = 0; r3 < na; ++r3)
                  for (size_t r1 = 0; r1 < na; ++r1)
                    ur[u + na * (r1 + na * r3)] -= eh[r1 + na * r3];
                for (size_t r = 0; r < na; ++r)
                  vtr[r] += eh[r + na * u] - 2.0 * eh[u + na * r];
              }
            }
          }
        });
      }
      // Implicit barrier: Q_arst, q_arbi, T_arst_arbs_{1,2}, Q_rist, q_tr_risj, q_airj,
      // m_airs, T_airs_arbi, T_airs_airj, T_risj_airj are ALL ready!

      // 7b-i (rist -> airs) and 7b-ii (rist -> risj): tiny, run on thread 0 or parallel over cb/vb!
      if (rxhh > 0 && rxh > 0) {
        // Compute uk_rist(rxh, na, nc) -> yr_airs(rxh, nc, nv) += sum_u uk_rist(rxh, u, i) * F_xa(u, a1)
#ifdef _OPENMP
        #pragma omp for schedule(static) nowait
#endif
        for (size_t cb = 0; cb < ax_c_.nblk; ++cb) {
          if (exc.has_exception()) continue;
          exc.run([&]() {
            const size_t n0c = ax_c_.sz[cb], o0c = ax_c_.off[cb];
            tbuf0.resize(2 * nsq * na);
            tbuf1.resize(rxh * na);
            tbuf2.resize(rxh * nv);
            for (size_t j0 = 0; j0 < n0c; ++j0) {
              const size_t gi2 = o0c + j0;
              const double* qr = Q_rist.data() + a3 * gi2;
              for (size_t u = 0; u < na; ++u) {
                double* q0 = tbuf0.data() + (2 * nsq) * u;
                double* q1 = q0 + nsq;
                for (size_t r3 = 0; r3 < na; ++r3) {
                  for (size_t r2 = 0; r2 < na; ++r2) {
                    const size_t c0 = r2 + na * r3;
                    q0[c0] = qr[r2 + na * (r3 + na * u)];
                    q1[c0] = qr[r2 + na * (u + na * r3)];
                  }
                }
              }
              call_dgemm("N", "N", rxh, na, 2 * nsq, 1.0, Y_xh_.data(), rxh, tbuf0.data(), 2 * nsq,
                         0.0, tbuf1.data(), rxh);
              call_dgemm("N", "N", rxh, nv, na, 1.0, tbuf1.data(), rxh, F_xa_.data(), na,
                         0.0, tbuf2.data(), rxh);
              // Scatter into yr_airs(:, gi2, a1) — disjoint across gi2!
              for (size_t a1 = 0; a1 < nv; ++a1) {
                double* dst = yr_airs.data() + rxh * (gi2 + nc * a1);
                const double* src = tbuf2.data() + rxh * a1;
                for (size_t nu = 0; nu < rxh; ++nu) dst[nu] += src[nu];
              }
            }
          });
        }
      }
      if (rxhh > 0 && rhh > 0) {
        // 7b-ii: rist -> risj (tiny: rhh * a * c^2, run in single block or parallel)
#ifdef _OPENMP
        #pragma omp single nowait
#endif
        {
          if (!exc.has_exception()) {
            exc.run([&]() {
              auto& T1 = ts.aux0;
              auto& T2 = ts.aux1;
              auto& t15a = ts.aux2;
              auto& t15b = ts.aux3;
              auto& tmp = ts.aux4;
              T1.assign(rhh * na * nc, 0.0);
              T2.assign(rhh * na * nc, 0.0);
              t15a.resize(nsq * na);
              t15b.resize(nsq * na);
              tmp.resize(rhh * nc);
              for (size_t j = 0; j < nc; ++j) {
                const double* qr = Q_rist.data() + a3 * j;
                const double* qtr = q_tr_risj.data() + na * j;
                for (size_t u = 0; u < na; ++u) {
                  double* d1 = t15a.data() + nsq * u;
                  double* d2 = t15b.data() + nsq * u;
                  for (size_t r3 = 0; r3 < na; ++r3) {
                    for (size_t r1 = 0; r1 < na; ++r1) {
                      double val = -qr[u + na * (r1 + na * r3)];
                      if (r3 == u) val += qtr[r1];
                      if (r1 == u) val -= 2.0 * qtr[r3];
                      d1[r1 + na * r3] = val;
                      d2[r3 + na * r1] = val;
                    }
                  }
                }
                call_dgemm("N", "N", rhh, na, nsq, s05, Y_hh_.data(), rhh, t15a.data(), nsq,
                           0.0, T1.data() + rhh * na * j, rhh);
                call_dgemm("N", "N", rhh, na, nsq, s05, Y_hh_.data(), rhh, t15b.data(), nsq,
                           0.0, T2.data() + rhh * na * j, rhh);
              }
              for (size_t j = 0; j < nc; ++j) {
                // yr_risj(rhh, i, j) += T1(rhh, u, j) * F_cx(i, u)^T
                call_dgemm("N", "T", rhh, nc, na, 1.0, T1.data() + rhh * na * j, rhh, F_cx_.data(), nc,
                           1.0, yr_risj.data() + rhh * nc * j, rhh);
                // yr_risj(rhh, j, i) += T2(rhh, u, j) * F_cx(i, u)^T -> transpose into (i, j)
                call_dgemm("N", "T", rhh, nc, na, 1.0, T2.data() + rhh * na * j, rhh, F_cx_.data(), nc,
                           0.0, tmp.data(), rhh);
                for (size_t i = 0; i < nc; ++i) {
                  double* dst = yr_risj.data() + rhh * (j + nc * i);
                  const double* src = tmp.data() + rhh * i;
                  for (size_t nu = 0; nu < rhh; ++nu) dst[nu] += src[nu];
                }
              }
            });
          }
        }
      }
#ifdef _OPENMP
      #pragma omp barrier
#endif

      // =====================================================================
      // STAGE 2: FUSED L2-RESIDENT (vb1 <= vb3) PASS OVER ALL LARGE SECTORS!
      //   Finishes y_aibj (8-sector) OR Tile-Streamed Schur (ZERO aibj RAM!),
      //   y_arbs (COMPLETE!), y_arbi (COMPLETE with G_arbi^{-1}!),
      //   and feeds airj, airs, arst via minimal per-vb locks!
      // =====================================================================
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t pi = 0; pi < nvpair; ++pi) {
        if (exc.has_exception()) continue;
        exc.run([&]() {
          const size_t vb1 = v_pairs_[pi].first;
          const size_t vb3 = v_pairs_[pi].second;
          const size_t n1 = ax_v_.sz[vb1], o1 = ax_v_.off[vb1];
          const size_t n3 = ax_v_.sz[vb3], o3 = ax_v_.off[vb3];
          const double* ev1 = eig_v_.data() + o1;
          const double* ev3 = eig_v_.data() + o3;
          const bool offdiag = (vb1 < vb3);
          const size_t n13 = n1 * n3;

          // 2.1 Gather dx_arbs_01 (and _10), dx_arbi_01 (and _10)
          std::vector<double>& dx_arbs01 = tbuf0;
          std::vector<double>& dx_arbs10 = tbuf1;
          std::vector<double>& dx_arbi01 = tbuf2;
          std::vector<double>& dx_arbi10 = tbuf3;
          std::vector<double>& yr_arbs01 = tbuf4;
          std::vector<double>& yr_arbs10 = tbuf5;
          std::vector<double>& yr_arbi01 = tbuf6;
          std::vector<double>& yr_arbi10 = tbuf7;

          dx_arbs01.resize(rxx * n13);
          yr_arbs01.assign(rxx * n13, 0.0);
          if (rxx > 0) {
            gather_dx_tile_3d(DenominatorView::SEC_ARBS, vb1, vb3, n1, n3, ev1, ev3, 1.0, 1.0, e0_,
                              x_arbs, do_scale, inv_norm, dx_arbs01.data());
          } else if (do_scale) {
            const auto& slices = interm_slices_[DenominatorView::SEC_ARBS];
            const auto& tm = tmap_[DenominatorView::SEC_ARBS];
            for (size_t is = 0; is < slices.size(); ++is) {
              double* blk = x_arbs + tm.off3(slices[is].b0, vb1, vb3);
              const size_t tot = slices[is].n0 * n13;
              for (size_t k = 0; k < tot; ++k) blk[k] *= inv_norm;
            }
          }
          if (offdiag) {
            dx_arbs10.resize(rxx * n13);
            yr_arbs10.assign(rxx * n13, 0.0);
            if (rxx > 0) {
              gather_dx_tile_3d(DenominatorView::SEC_ARBS, vb3, vb1, n3, n1, ev3, ev1, 1.0, 1.0, e0_,
                                x_arbs, do_scale, inv_norm, dx_arbs10.data());
            } else if (do_scale) {
              const auto& slices = interm_slices_[DenominatorView::SEC_ARBS];
              const auto& tm = tmap_[DenominatorView::SEC_ARBS];
              for (size_t is = 0; is < slices.size(); ++is) {
                double* blk = x_arbs + tm.off3(slices[is].b0, vb3, vb1);
                const size_t tot = slices[is].n0 * n13;
                for (size_t k = 0; k < tot; ++k) blk[k] *= inv_norm;
              }
            }
          }

          dx_arbi01.resize(rx * n1 * nc * n3);
          yr_arbi01.assign(rx * n1 * nc * n3, 0.0);
          if (rx > 0) {
            gather_dx_arbi_vpair(vb1, vb3, x_arbi, do_scale, inv_norm, dx_arbi01.data());
          } else if (do_scale) {
            const auto& slices = interm_slices_[DenominatorView::SEC_ARBI];
            const auto& tm = tmap_[DenominatorView::SEC_ARBI];
            for (size_t cb2 = 0; cb2 < ax_c_.nblk; ++cb2)
              for (size_t is = 0; is < slices.size(); ++is) {
                double* blk = x_arbi + tm.off4(slices[is].b0, vb1, cb2, vb3);
                const size_t tot = slices[is].n0 * n1 * ax_c_.sz[cb2] * n3;
                for (size_t k = 0; k < tot; ++k) blk[k] *= inv_norm;
              }
          }
          if (offdiag) {
            dx_arbi10.resize(rx * n3 * nc * n1);
            yr_arbi10.assign(rx * n3 * nc * n1, 0.0);
            if (rx > 0) {
              gather_dx_arbi_vpair(vb3, vb1, x_arbi, do_scale, inv_norm, dx_arbi10.data());
            } else if (do_scale) {
              const auto& slices = interm_slices_[DenominatorView::SEC_ARBI];
              const auto& tm = tmap_[DenominatorView::SEC_ARBI];
              for (size_t cb2 = 0; cb2 < ax_c_.nblk; ++cb2)
                for (size_t is = 0; is < slices.size(); ++is) {
                  double* blk = x_arbi + tm.off4(slices[is].b0, vb3, cb2, vb1);
                  const size_t tot = slices[is].n0 * n3 * ax_c_.sz[cb2] * n1;
                  for (size_t k = 0; k < tot; ++k) blk[k] *= inv_norm;
                }
            }
          }

          // 2.2 Group 1: aibj <-> {arbi, airj, airs} (8-sector OR Tile-Streamed A1-Schur!)
          {
            const size_t sz_d = nc * n1 * nc * n3;
            auto& H01 = ts.H01;
            auto& H10 = ts.H10;
            H01.resize(sz_d);
            compute_H_vpair(vb1, vb3, m_airs.data(), dx_arbi01.data(),
                            rh > 0 ? dx_airj_v[vb1].data() : nullptr, H01.data());
            if (offdiag) {
              H10.resize(sz_d);
              compute_H_vpair(vb3, vb1, m_airs.data(), dx_arbi10.data(),
                              rh > 0 ? dx_airj_v[vb3].data() : nullptr, H10.data());
            }
            auto& dxd01 = ts.dxd01;
            auto& dxd10 = ts.dxd10;
            auto& that01 = ts.that01;
            auto& that10 = ts.that10;
            dxd01.resize(sz_d);
            that01.resize(sz_d);
            if (offdiag) { dxd10.resize(sz_d); that10.resize(sz_d); }

            if (schur_mode) {
              // Tile-Streamed A1-Schur: dx_D_01 = -(D / M_DD) * (H01 + H10_sw), ZERO aibj RAM!
              const double* h1_base = offdiag ? H10.data() : H01.data();
              for (size_t j3 = 0; j3 < n3; ++j3) {
                const double e3 = ev3[j3];
                for (size_t i2 = 0; i2 < nc; ++i2) {
                  const double e32 = e3 - eig_c_[i2];
                  for (size_t j1 = 0; j1 < n1; ++j1) {
                    const double e321 = e32 + ev1[j1];
                    const double* h0p = H01.data() + nc * (j1 + n1 * (i2 + nc * j3));
                    double* d0p = dxd01.data() + nc * (j1 + n1 * (i2 + nc * j3));
                    const size_t h1_stride = nc * n3;
                    const size_t h1_off = i2 + nc * (j3 + n3 * (nc * j1));
                    for (size_t i0 = 0; i0 < nc; ++i0) {
                      const double D = e321 - eig_c_[i0];
                      const double u = h0p[i0] + h1_base[h1_off + i0 * h1_stride];
                      d0p[i0] = -(D / (D * (D + e0loc_) + shift2_)) * u;
                    }
                  }
                }
              }
              if (offdiag) {
                // Exact pair symmetry: dx_D_10(i0, j3, i2, j1) == dx_D_01(i2, j1, i0, j3)!
                for (size_t j1 = 0; j1 < n1; ++j1)
                  for (size_t i2 = 0; i2 < nc; ++i2)
                    for (size_t j3 = 0; j3 < n3; ++j3) {
                      double* d1p = dxd10.data() + nc * (j3 + n3 * (i2 + nc * j1));
                      const size_t s0 = i2 + nc * (j1 + n1 * (nc * j3));
                      const size_t st = nc * n1;
                      for (size_t i0 = 0; i0 < nc; ++i0)
                        d1p[i0] = dxd01[s0 + i0 * st];
                    }
              }
            } else {
              // Full 8-sector mode: read x_aibj, scale if needed, write y_aibj, build dx_D!
              const auto& tm_d = tmap_[DenominatorView::SEC_AIBJ];
              const double* h1_base = offdiag ? H10.data() : H01.data();
              for (size_t cb2 = 0; cb2 < ax_c_.nblk; ++cb2) {
                const size_t n2c = ax_c_.sz[cb2], o2c = ax_c_.off[cb2];
                for (size_t cb0 = 0; cb0 < ax_c_.nblk; ++cb0) {
                  const size_t n0c = ax_c_.sz[cb0], o0c = ax_c_.off[cb0];
                  const size_t off01 = tm_d.off4(cb0, vb1, cb2, vb3);
                  double* xb01 = x_aibj + off01;
                  double* yb01 = y_aibj + off01;
                  for (size_t j3 = 0; j3 < n3; ++j3) {
                    const double e3 = ev3[j3];
                    for (size_t j2 = 0; j2 < n2c; ++j2) {
                      const double e32 = e3 - eig_c_[o2c + j2];
                      const size_t ic2 = o2c + j2;
                      for (size_t j1 = 0; j1 < n1; ++j1) {
                        const double e321 = e32 + ev1[j1];
                        const size_t b_col = n0c * (j1 + n1 * (j2 + n2c * j3));
                        double* xp = xb01 + b_col;
                        double* yp = yb01 + b_col;
                        const double* h0p = H01.data() + o0c + nc * (j1 + n1 * (ic2 + nc * j3));
                        double* d0p = dxd01.data() + o0c + nc * (j1 + n1 * (ic2 + nc * j3));
                        const size_t h1_stride = nc * n3;
                        const size_t h1_off = ic2 + nc * (j3 + n3 * (o0c + nc * j1));
                        for (size_t j0 = 0; j0 < n0c; ++j0) {
                          double xv = xp[j0];
                          if (do_scale) { xv *= inv_norm; xp[j0] = xv; }
                          const double D = e321 - eig_c_[o0c + j0];
                          const double u = h0p[j0] + h1_base[h1_off + j0 * h1_stride];
                          yp[j0] = (D * (D + e0loc_) + shift2_) * xv + u;
                          d0p[j0] = D * xv;
                        }
                      }
                    }
                  }
                  if (offdiag) {
                    const size_t off10 = tm_d.off4(cb0, vb3, cb2, vb1);
                    double* xb10 = x_aibj + off10;
                    double* yb10 = y_aibj + off10;
                    for (size_t j1 = 0; j1 < n1; ++j1) {
                      const double e1 = ev1[j1];
                      for (size_t j2 = 0; j2 < n2c; ++j2) {
                        const double e12 = e1 - eig_c_[o2c + j2];
                        const size_t ic2 = o2c + j2;
                        for (size_t j3 = 0; j3 < n3; ++j3) {
                          const double e123 = e12 + ev3[j3];
                          const size_t b_col = n0c * (j3 + n3 * (j2 + n2c * j1));
                          double* xp = xb10 + b_col;
                          double* yp = yb10 + b_col;
                          const double* h1p = H10.data() + o0c + nc * (j3 + n3 * (ic2 + nc * j1));
                          double* d1p = dxd10.data() + o0c + nc * (j3 + n3 * (ic2 + nc * j1));
                          const size_t h0_stride = nc * n1;
                          const size_t h0_off = ic2 + nc * (j1 + n1 * (o0c + nc * j3));
                          for (size_t j0 = 0; j0 < n0c; ++j0) {
                            double xv = xp[j0];
                            if (do_scale) { xv *= inv_norm; xp[j0] = xv; }
                            const double D = e123 - eig_c_[o0c + j0];
                            const double u = h1p[j0] + H01[h0_off + j0 * h0_stride];
                            yp[j0] = (D * (D + e0loc_) + shift2_) * xv + u;
                            d1p[j0] = D * xv;
                          }
                        }
                      }
                    }
                  }
                }
              }
            }

            // Build t_hat01 = 8*dxd01 - 4*dxd10 (and t_hat10)
            if (offdiag) {
              for (size_t j3 = 0; j3 < n3; ++j3)
                for (size_t i2 = 0; i2 < nc; ++i2)
                  for (size_t j1 = 0; j1 < n1; ++j1) {
                    const double* p0 = dxd01.data() + nc * (j1 + n1 * (i2 + nc * j3));
                    const double* p1 = dxd10.data() + nc * (j3 + n3 * (i2 + nc * j1));
                    double* t0 = that01.data() + nc * (j1 + n1 * (i2 + nc * j3));
                    double* t1 = that10.data() + nc * (j3 + n3 * (i2 + nc * j1));
#ifdef _OPENMP
                    #pragma omp simd
#endif
                    for (size_t i0 = 0; i0 < nc; ++i0) {
                      t0[i0] = 8.0 * p0[i0] - 4.0 * p1[i0];
                      t1[i0] = 8.0 * p1[i0] - 4.0 * p0[i0];
                    }
                  }
            } else {
              for (size_t j3 = 0; j3 < n3; ++j3)
                for (size_t i2 = 0; i2 < nc; ++i2)
                  for (size_t j1 = 0; j1 < n1; ++j1) {
                    const double* p0 = dxd01.data() + nc * (j1 + n1 * (i2 + nc * j3));
                    const double* p1 = dxd01.data() + nc * (j3 + n3 * (i2 + nc * j1));
                    double* t0 = that01.data() + nc * (j1 + n1 * (i2 + nc * j3));
#ifdef _OPENMP
                    #pragma omp simd
#endif
                    for (size_t i0 = 0; i0 < nc; ++i0)
                      t0[i0] = 8.0 * p0[i0] - 4.0 * p1[i0];
                  }
            }

            // Group 1b: t_hat -> arbi, airj, airs
            if (rx > 0) {
              call_dgemm("T", "N", rx, n1 * nc * n3, nc,
                         -0.5, M_cx_arbi_.data(), nc, that01.data(), nc,
                         1.0, yr_arbi01.data(), rx);
              if (offdiag) {
                call_dgemm("T", "N", rx, n3 * nc * n1, nc,
                           -0.5, M_cx_arbi_.data(), nc, that10.data(), nc,
                           1.0, yr_arbi10.data(), rx);
              }
            }
            if (rh > 0) {
              auto& tmp_aj = ts.aux0;
              tmp_aj.resize(rh * nc * n1 * nc);
              call_dgemm("T", "T", rh, nc * n1 * nc, n3,
                         0.5, M_xa_airj_.data() + o3, nv, that01.data(), nc * n1 * nc,
                         0.0, tmp_aj.data(), rh);
              {
                std::lock_guard<std::mutex> lk(vb_locks[vb1]);
                double* dv = yr_airj_v[vb1].data();
                const size_t tot = tmp_aj.size();
                for (size_t k = 0; k < tot; ++k) dv[k] += tmp_aj[k];
              }
              if (offdiag) {
                tmp_aj.resize(rh * nc * n3 * nc);
                call_dgemm("T", "T", rh, nc * n3 * nc, n1,
                           0.5, M_xa_airj_.data() + o1, nv, that10.data(), nc * n3 * nc,
                           0.0, tmp_aj.data(), rh);
                std::lock_guard<std::mutex> lk(vb_locks[vb3]);
                double* dv = yr_airj_v[vb3].data();
                const size_t tot = tmp_aj.size();
                for (size_t k = 0; k < tot; ++k) dv[k] += tmp_aj[k];
              }
            }
            if (rxh > 0) {
              call_dgemm("N", "N", nc * n1, 1, nc * n3,
                         0.5, that01.data(), nc * n1, F_ca_.data() + nc * o3, nc * n3,
                         1.0, s_ca_loc.data() + nc * o1, nc * n1);
              if (offdiag) {
                call_dgemm("N", "N", nc * n3, 1, nc * n1,
                           0.5, that10.data(), nc * n3, F_ca_.data() + nc * o1, nc * n1,
                           1.0, s_ca_loc.data() + nc * o3, nc * n3);
              }
            }
          }

          // 2.3 Group 2: arbs <-> arbi (adaptive c<a vs c>=a FLOP factorization!)
          if (rx > 0 && rxx > 0) {
            if (fuse_fcx_arbs_arbi_) {
              // Fast Oxazole path (c < a): ONE DGEMM W_arbs_arbi(rx*nc x rxx) * dx_arbs(rxx x n1*n3)!
              auto& tmp_y = ts.aux0;
              tmp_y.resize(rx * nc * n13);
              call_dgemm("N", "N", rx * nc, n13, rxx, 1.0, W_arbs_arbi_.data(), rx * nc,
                         dx_arbs01.data(), rxx, 0.0, tmp_y.data(), rx * nc);
              // Accumulate (rx, nc, n1, n3) -> yr_arbi01(rx, n1, nc, n3)
              for (size_t j3 = 0; j3 < n3; ++j3)
                for (size_t i2 = 0; i2 < nc; ++i2)
                  for (size_t j1 = 0; j1 < n1; ++j1) {
                    const double* sp = tmp_y.data() + rx * (i2 + nc * (j1 + n1 * j3));
                    double* dp = yr_arbi01.data() + rx * (j1 + n1 * (i2 + nc * j3));
                    for (size_t mu = 0; mu < rx; ++mu) dp[mu] += sp[mu];
                  }
              if (offdiag) {
                call_dgemm("N", "N", rx * nc, n13, rxx, 1.0, W_arbs_arbi_.data(), rx * nc,
                           dx_arbs10.data(), rxx, 0.0, tmp_y.data(), rx * nc);
                for (size_t j1 = 0; j1 < n1; ++j1)
                  for (size_t i2 = 0; i2 < nc; ++i2)
                    for (size_t j3 = 0; j3 < n3; ++j3) {
                      const double* sp = tmp_y.data() + rx * (i2 + nc * (j3 + n3 * j1));
                      double* dp = yr_arbi10.data() + rx * (j3 + n3 * (i2 + nc * j1));
                      for (size_t mu = 0; mu < rx; ++mu) dp[mu] += sp[mu];
                    }
              }
              // Reverse arbi -> arbs: pack dx_arbi01 -> (rx*nc x n1*n3), call W^T and W_sw^T!
              auto& d01_rc = ts.aux1;
              auto& d10_rc = ts.aux2;
              d01_rc.resize(rx * nc * n13);
              for (size_t j3 = 0; j3 < n3; ++j3)
                for (size_t j1 = 0; j1 < n1; ++j1)
                  for (size_t i2 = 0; i2 < nc; ++i2)
                    std::copy_n(dx_arbi01.data() + rx * (j1 + n1 * (i2 + nc * j3)), rx,
                                d01_rc.data() + rx * (i2 + nc * (j1 + n1 * j3)));
              if (offdiag) {
                d10_rc.resize(rx * nc * n13);
                for (size_t j1 = 0; j1 < n1; ++j1)
                  for (size_t j3 = 0; j3 < n3; ++j3)
                    for (size_t i2 = 0; i2 < nc; ++i2)
                      std::copy_n(dx_arbi10.data() + rx * (j3 + n3 * (i2 + nc * j1)), rx,
                                  d10_rc.data() + rx * (i2 + nc * (j3 + n3 * j1)));
              }
              // yr_arbs01(nu, j1, j3) += 0.5 * W^T * d01_rc(j1, j3) + 0.5 * W_sw^T * d10_rc_trans(j3, j1)
              call_dgemm("T", "N", rxx, n13, rx * nc, 0.5, W_arbs_arbi_.data(), rx * nc,
                         d01_rc.data(), rx * nc, 1.0, yr_arbs01.data(), rxx);
              auto& tmp_sw = ts.aux3;
              tmp_sw.resize(rxx * n13);
              if (offdiag) {
                call_dgemm("T", "N", rxx, n13, rx * nc, 0.5, W_arbs_arbi_sw_.data(), rx * nc,
                           d10_rc.data(), rx * nc, 0.0, tmp_sw.data(), rxx);
                for (size_t j3 = 0; j3 < n3; ++j3)
                  for (size_t j1 = 0; j1 < n1; ++j1) {
                    const double* sp = tmp_sw.data() + rxx * (j3 + n3 * j1);
                    double* dp = yr_arbs01.data() + rxx * (j1 + n1 * j3);
                    for (size_t nu = 0; nu < rxx; ++nu) dp[nu] += sp[nu];
                  }
                call_dgemm("T", "N", rxx, n13, rx * nc, 0.5, W_arbs_arbi_.data(), rx * nc,
                           d10_rc.data(), rx * nc, 1.0, yr_arbs10.data(), rxx);
                call_dgemm("T", "N", rxx, n13, rx * nc, 0.5, W_arbs_arbi_sw_.data(), rx * nc,
                           d01_rc.data(), rx * nc, 0.0, tmp_sw.data(), rxx);
                for (size_t j1 = 0; j1 < n1; ++j1)
                  for (size_t j3 = 0; j3 < n3; ++j3) {
                    const double* sp = tmp_sw.data() + rxx * (j1 + n1 * j3);
                    double* dp = yr_arbs10.data() + rxx * (j3 + n3 * j1);
                    for (size_t nu = 0; nu < rxx; ++nu) dp[nu] += sp[nu];
                  }
              } else {
                call_dgemm("T", "N", rxx, n13, rx * nc, 0.5, W_arbs_arbi_sw_.data(), rx * nc,
                           d01_rc.data(), rx * nc, 0.0, tmp_sw.data(), rxx);
                for (size_t j3 = 0; j3 < n3; ++j3)
                  for (size_t j1 = 0; j1 < n1; ++j1) {
                    const double* sp = tmp_sw.data() + rxx * (j3 + n1 * j1);
                    double* dp = yr_arbs01.data() + rxx * (j1 + n1 * j3);
                    for (size_t nu = 0; nu < rxx; ++nu) dp[nu] += sp[nu];
                  }
              }
            } else {
              // Large-c factored path (Stilbene/TPE: c >= a): K(rx*a x rxx) then F_cx(c x a)!
              auto fwd_one = [&](const double* da_bs, double* yr_bi, size_t na_l, size_t nb_l) {
                const size_t nab = na_l * nb_l;
                auto& tu = ts.aux0;
                auto& tc = ts.aux1;
                tu.resize(rxa * nab);
                tc.resize(rx * nc);
                call_dgemm("N", "N", rxa, nab, rxx, 1.0, K_arbs_arbi_.data(), rxa, da_bs, rxx, 0.0, tu.data(), rxa);
                for (size_t jb = 0; jb < nb_l; ++jb) {
                  for (size_t ja = 0; ja < na_l; ++ja) {
                    call_dgemm("N", "T", rx, nc, na, 1.0, tu.data() + rxa * (ja + na_l * jb), rx,
                               F_cx_.data(), nc, 0.0, tc.data(), rx);
                    for (size_t i2 = 0; i2 < nc; ++i2) {
                      const double* sp = tc.data() + rx * i2;
                      double* dp = yr_bi + rx * (ja + na_l * (i2 + nc * jb));
                      for (size_t mu = 0; mu < rx; ++mu) dp[mu] += sp[mu];
                    }
                  }
                }
              };
              fwd_one(dx_arbs01.data(), yr_arbi01.data(), n1, n3);
              if (offdiag) fwd_one(dx_arbs10.data(), yr_arbi10.data(), n3, n1);

              auto build_S2 = [&](const double* da_bi, size_t na_l, size_t nb_l, std::vector<double>& S2_out) {
                S2_out.resize(rxa * na_l * nb_l);
                auto& tmp_c = ts.aux0;
                tmp_c.resize(rx * nc);
                for (size_t jb = 0; jb < nb_l; ++jb) {
                  for (size_t ja = 0; ja < na_l; ++ja) {
                    for (size_t i2 = 0; i2 < nc; ++i2)
                      std::copy_n(da_bi + rx * (ja + na_l * (i2 + nc * jb)), rx, tmp_c.data() + rx * i2);
                    call_dgemm("N", "N", rx, na, nc, 1.0, tmp_c.data(), rx, F_cx_.data(), nc,
                               0.0, S2_out.data() + rxa * (ja + na_l * jb), rx);
                  }
                }
              };
              auto& s2_01 = ts.aux1;
              auto& s2_10 = ts.aux2;
              auto& tmp_sw = ts.aux3;
              build_S2(dx_arbi01.data(), n1, n3, s2_01);
              if (offdiag) build_S2(dx_arbi10.data(), n3, n1, s2_10);
              call_dgemm("T", "N", rxx, n13, rxa, 0.5, K_arbs_arbi_.data(), rxa, s2_01.data(), rxa,
                         1.0, yr_arbs01.data(), rxx);
              tmp_sw.resize(rxx * n13);
              const double* s2_partner = offdiag ? s2_10.data() : s2_01.data();
              call_dgemm("T", "N", rxx, n13, rxa, 0.5, K_arbs_arbi_sw_.data(), rxa, s2_partner, rxa,
                         0.0, tmp_sw.data(), rxx);
              for (size_t j3 = 0; j3 < n3; ++j3)
                for (size_t j1 = 0; j1 < n1; ++j1) {
                  const double* sp = tmp_sw.data() + rxx * (j3 + n3 * j1);
                  double* dp = yr_arbs01.data() + rxx * (j1 + n1 * j3);
                  for (size_t nu = 0; nu < rxx; ++nu) dp[nu] += sp[nu];
                }
              if (offdiag) {
                call_dgemm("T", "N", rxx, n13, rxa, 0.5, K_arbs_arbi_.data(), rxa, s2_10.data(), rxa,
                           1.0, yr_arbs10.data(), rxx);
                call_dgemm("T", "N", rxx, n13, rxa, 0.5, K_arbs_arbi_sw_.data(), rxa, s2_01.data(), rxa,
                           0.0, tmp_sw.data(), rxx);
                for (size_t j1 = 0; j1 < n1; ++j1)
                  for (size_t j3 = 0; j3 < n3; ++j3) {
                    const double* sp = tmp_sw.data() + rxx * (j1 + n1 * j3);
                    double* dp = yr_arbs10.data() + rxx * (j3 + n3 * j1);
                    for (size_t nu = 0; nu < rxx; ++nu) dp[nu] += sp[nu];
                  }
              }
            }
          }

          // 2.4 Group 6 (arbs <-> arst):
          //   6b-i (arst -> arbs) into yr_arbs01 (and _10), FINISHES y_arbs completely!
          //   6a-i (arbs -> T_arbs_f) accumulated into T_arbs_f(:, :, vb1/vb3) under vb_locks!
          if (rxx > 0 && rxxh > 0) {
            auto arst_to_arbs = [&](size_t oa, size_t na_l, size_t ob, size_t nb_l, double* yr_ab) {
              // Term 1: sum_{k2} T_arst_1(rxx, k2, oa+ja) * F_xa(k2, ob+jb)
              auto& tmp = ts.aux0;
              tmp.resize(rxx * nb_l);
              for (size_t ja = 0; ja < na_l; ++ja) {
                call_dgemm("N", "N", rxx, nb_l, na, 1.0, T_arst_arbs_1.data() + rxx * na * (oa + ja), rxx,
                           F_xa_.data() + na * ob, na, 0.0, tmp.data(), rxx);
                for (size_t jb = 0; jb < nb_l; ++jb) {
                  const double* sp = tmp.data() + rxx * jb;
                  double* dp = yr_ab + rxx * (ja + na_l * jb);
                  for (size_t nu = 0; nu < rxx; ++nu) dp[nu] += sp[nu];
                }
              }
              // Term 2: sum_{k2} T_arst_2(rxx, k2, ob+jb) * F_xa(k2, oa+ja)
              for (size_t jb = 0; jb < nb_l; ++jb) {
                call_dgemm("N", "N", rxx, na_l, na, 1.0, T_arst_arbs_2.data() + rxx * na * (ob + jb), rxx,
                           F_xa_.data() + na * oa, na, 1.0, yr_ab + rxx * na_l * jb, rxx);
              }
            };
            arst_to_arbs(o1, n1, o3, n3, yr_arbs01.data());
            if (offdiag) arst_to_arbs(o3, n3, o1, n1, yr_arbs10.data());

            // 6a-i: T_arbs_f(rxx, k2, oa+ja) += 2*s05 * sum_{jb} dx_arbs(rxx, ja, jb) * F_xa(k2, ob+jb)
            auto arbs_to_tf = [&](size_t vb_a, size_t oa, size_t na_l, size_t ob, size_t nb_l, const double* da_ab) {
              auto& tmp = ts.aux0;
              tmp.resize(rxx * na_l * na);
              call_dgemm("N", "T", rxx * na_l, na, nb_l, 2.0 * s05, da_ab, rxx * na_l,
                         F_xa_.data() + na * ob, na, 0.0, tmp.data(), rxx * na_l);
              std::lock_guard<std::mutex> lk(vb_locks[vb_a]);
              double* dst_base = T_arbs_f.data() + rxx * na * oa;
              for (size_t ja = 0; ja < na_l; ++ja)
                for (size_t k2 = 0; k2 < na; ++k2) {
                  const double* sp = tmp.data() + rxx * (ja + na_l * k2);
                  double* dp = dst_base + rxx * (k2 + na * ja);
                  for (size_t nu = 0; nu < rxx; ++nu) dp[nu] += sp[nu];
                }
            };
            arbs_to_tf(vb1, o1, n1, o3, n3, dx_arbs01.data());
            if (offdiag) arbs_to_tf(vb3, o3, n3, o1, n1, dx_arbs10.data());
          }

          // Scatter FINISHED y_arbs(vb1, vb3) and (vb3, vb1) directly to y_mt[arbs]!
          scatter_y_tile_3d(DenominatorView::SEC_ARBS, vb1, vb3, n1, n3, ev1, ev3, 1.0, 1.0, e0_,
                            x_arbs, yr_arbs01.data(), y_arbs);
          if (offdiag) {
            scatter_y_tile_3d(DenominatorView::SEC_ARBS, vb3, vb1, n3, n1, ev3, ev1, 1.0, 1.0, e0_,
                              x_arbs, yr_arbs10.data(), y_arbs);
          }

          // 2.5 Group 4: airs <-> arbi (4a into yr_arbi, 4b into S_arbi_airs!)
          if (rx > 0 && rxh > 0) {
            // 4a: G91 (TA4 at (i2, a3_in) * F_xa(u, a1_out)) + G94 (TB4 at (i2, a1_in) * F_xa(u, a3_out))
            auto airs_to_arbi = [&](size_t oa, size_t na_l, size_t ob, size_t nb_l, double* yr_ab) {
              // G94 (TB4 at (i2, ja in oa)) * F_xa(u, jb in ob) -> yr_ab(rx, ja, i2, jb)
              auto& tmp_b = ts.aux0;
              tmp_b.resize(rx * nb_l);
              for (size_t ja = 0; ja < na_l; ++ja) {
                for (size_t i2 = 0; i2 < nc; ++i2) {
                  const double* tb_ptr = T_airs_arbi.data() + rxa + (2 * rxa) * (i2 + nc * (oa + ja));
                  call_dgemm("N", "N", rx, nb_l, na, 1.0, tb_ptr, rx,
                             F_xa_.data() + na * ob, na, 0.0, tmp_b.data(), rx);
                  for (size_t jb = 0; jb < nb_l; ++jb) {
                    const double* sp = tmp_b.data() + rx * jb;
                    double* dp = yr_ab + rx * (ja + na_l * (i2 + nc * jb));
                    for (size_t mu = 0; mu < rx; ++mu) dp[mu] += sp[mu];
                  }
                }
              }
              // G91 (TA4 at (i2, jb in ob)) * F_xa(u, ja in oa) -> yr_ab(rx, ja, i2, jb)
              for (size_t jb = 0; jb < nb_l; ++jb) {
                for (size_t i2 = 0; i2 < nc; ++i2) {
                  const double* ta_ptr = T_airs_arbi.data() + (2 * rxa) * (i2 + nc * (ob + jb));
                  call_dgemm("N", "N", rx, na_l, na, 1.0, ta_ptr, rx,
                             F_xa_.data() + na * oa, na, 1.0, yr_ab + rx * na_l * (i2 + nc * jb), rx);
                }
              }
            };
            airs_to_arbi(o1, n1, o3, n3, yr_arbi01.data());
            if (offdiag) airs_to_arbi(o3, n3, o1, n1, yr_arbi10.data());

            // 4b: arbi -> S_arbi_airs ([sA; sB] stacked per (i2, a))
            auto arbi_to_airs = [&](size_t vb_a, size_t oa, size_t na_l,
                                    size_t vb_b, size_t ob, size_t nb_l,
                                    const double* da_ab) {
              // sB(rx, u, i2, ja in oa) += sum_{jb in ob} da_ab(rx, ja, i2, jb) * F_xa(u, ob+jb)
              {
                auto& sb_loc = ts.aux0;
                sb_loc.resize(rx * na_l * nc * na);
                call_dgemm("N", "T", rx * na_l * nc, na, nb_l, 1.0, da_ab, rx * na_l * nc,
                           F_xa_.data() + na * ob, na, 0.0, sb_loc.data(), rx * na_l * nc);
                std::lock_guard<std::mutex> lk(vb_locks[vb_a]);
                for (size_t ja = 0; ja < na_l; ++ja)
                  for (size_t i2 = 0; i2 < nc; ++i2) {
                    double* dst = S_arbi_airs.data() + rxa + (2 * rxa) * (i2 + nc * (oa + ja));
                    for (size_t u = 0; u < na; ++u) {
                      const double* sp = sb_loc.data() + rx * (ja + na_l * (i2 + nc * u));
                      double* dp = dst + rx * u;
                      for (size_t mu = 0; mu < rx; ++mu) dp[mu] += sp[mu];
                    }
                  }
              }
              // sA(rx, u, i2, jb in ob) += sum_{ja in oa} da_ab(rx, ja, i2, jb) * F_xa(u, oa+ja)
              {
                auto& sa_loc = ts.aux1;
                sa_loc.resize(rxa * nc * nb_l);
                for (size_t jb = 0; jb < nb_l; ++jb) {
                  for (size_t i2 = 0; i2 < nc; ++i2) {
                    const double* src = da_ab + rx * na_l * (i2 + nc * jb);
                    call_dgemm("N", "T", rx, na, na_l, 1.0, src, rx,
                               F_xa_.data() + na * oa, na, 0.0, sa_loc.data() + rxa * (i2 + nc * jb), rx);
                  }
                }
                std::lock_guard<std::mutex> lk(vb_locks[vb_b]);
                for (size_t jb = 0; jb < nb_l; ++jb)
                  for (size_t i2 = 0; i2 < nc; ++i2) {
                    double* dst = S_arbi_airs.data() + (2 * rxa) * (i2 + nc * (ob + jb));
                    const double* sp = sa_loc.data() + rxa * (i2 + nc * jb);
                    for (size_t k = 0; k < rxa; ++k) dst[k] += sp[k];
                  }
              }
            };
            arbi_to_airs(vb1, o1, n1, vb3, o3, n3, dx_arbi01.data());
            if (offdiag) arbi_to_airs(vb3, o3, n3, vb1, o1, n1, dx_arbi10.data());
          }

          // 2.6 Group 6: arst <-> arbi (6b-iii into yr_arbi, 6a-iii into t_arbi_ca!)
          if (rx > 0 && rxxh > 0) {
            auto arst_arbi = [&](size_t vb_a, size_t oa, size_t na_l,
                                 size_t vb_b, size_t ob, size_t nb_l,
                                 const double* da_ab, double* yr_ab) {
              // 6b-iii: yr_ab(mu, ja, i2, jb) += 2*F_ca(i2, ob+jb)*q_arbi(mu, oa+ja) - F_ca(i2, oa+ja)*q_arbi(mu, ob+jb)
              for (size_t jb = 0; jb < nb_l; ++jb) {
                const double* qb = q_arbi.data() + rx * (ob + jb);
                for (size_t i2 = 0; i2 < nc; ++i2) {
                  const double f2b = 2.0 * F_ca_[i2 + nc * (ob + jb)];
                  for (size_t ja = 0; ja < na_l; ++ja) {
                    const double f1a = F_ca_[i2 + nc * (oa + ja)];
                    const double* qa = q_arbi.data() + rx * (oa + ja);
                    double* dp = yr_ab + rx * (ja + na_l * (i2 + nc * jb));
                    for (size_t mu = 0; mu < rx; ++mu)
                      dp[mu] += f2b * qa[mu] - f1a * qb[mu];
                  }
                }
              }
              // 6a-iii: t_arbi_ca(mu, oa+ja) += 2 * sum_{i2, jb} F_ca(i2, ob+jb) * da_ab(mu, ja, i2, jb)
              //         t_arbi_ca(mu, ob+jb) -=     sum_{i2, ja} F_ca(i2, oa+ja) * da_ab(mu, ja, i2, jb)
              auto& ta = ts.aux0;
              auto& tb = ts.aux1;
              ta.assign(rx * na_l, 0.0);
              tb.assign(rx * nb_l, 0.0);
              call_dgemm("N", "N", rx * na_l, 1, nc * nb_l, 2.0, da_ab, rx * na_l,
                         F_ca_.data() + nc * ob, nc * nb_l, 0.0, ta.data(), rx * na_l);
              for (size_t jb = 0; jb < nb_l; ++jb) {
                double* tbp = tb.data() + rx * jb;
                for (size_t i2 = 0; i2 < nc; ++i2) {
                  for (size_t ja = 0; ja < na_l; ++ja) {
                    const double f1a = F_ca_[i2 + nc * (oa + ja)];
                    const double* sp = da_ab + rx * (ja + na_l * (i2 + nc * jb));
                    for (size_t mu = 0; mu < rx; ++mu) tbp[mu] -= f1a * sp[mu];
                  }
                }
              }
              {
                std::lock_guard<std::mutex> lk(vb_locks[vb_a]);
                double* dst = t_arbi_ca.data() + rx * oa;
                for (size_t k = 0; k < rx * na_l; ++k) dst[k] += ta[k];
              }
              {
                std::lock_guard<std::mutex> lk(vb_locks[vb_b]);
                double* dst = t_arbi_ca.data() + rx * ob;
                for (size_t k = 0; k < rx * nb_l; ++k) dst[k] += tb[k];
              }
            };
            arst_arbi(vb1, o1, n1, vb3, o3, n3, dx_arbi01.data(), yr_arbi01.data());
            if (offdiag) arst_arbi(vb3, o3, n3, vb1, o1, n1, dx_arbi10.data(), yr_arbi10.data());
          }

          // 2.7 FINALIZE y_arbi(vb1, vb3) & (vb3, vb1): apply G_arbi^{-1} = (2I + P_v)/3 + (D^2+shift2)*x!
          scatter_y_arbi_vpair(vb1, vb3, x_arbi, y_arbi,
                               yr_arbi01.data(), offdiag ? yr_arbi10.data() : yr_arbi01.data(),
                               /*add_diag=*/true);
        });
      }

      // Reduce thread-local s_ca_loc into s_ca_aibj
#ifdef _OPENMP
      #pragma omp critical
#endif
      {
        for (size_t k = 0; k < n_cv; ++k) s_ca_aibj[k] += s_ca_loc[k];
      }
#ifdef _OPENMP
      #pragma omp barrier
#endif

      // =====================================================================
      // STAGE 3: Finish airj (ALL 4 edges + G_airj^{-1}) & feed risj, airs, rist!
      // =====================================================================
      ts.t_airj_ca_loc.assign(rh * nc, 0.0);
      auto& t_airj_ca_loc = ts.t_airj_ca_loc;
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (size_t vb1 = 0; vb1 < ax_v_.nblk; ++vb1) {
        if (exc.has_exception()) continue;
        exc.run([&]() {
          const size_t n1 = ax_v_.sz[vb1], o1 = ax_v_.off[vb1];
          const double* ev1 = eig_v_.data() + o1;
          if (rh == 0) {
            // Zero output blocks of airj
            const auto& slices = interm_slices_[DenominatorView::SEC_AIRJ];
            const auto& tm = tmap_[DenominatorView::SEC_AIRJ];
            for (size_t cb2 = 0; cb2 < ax_c_.nblk; ++cb2)
              for (size_t cb0 = 0; cb0 < ax_c_.nblk; ++cb0)
                for (size_t is = 0; is < slices.size(); ++is)
                  std::fill_n(y_airj + tm.off4(slices[is].b0, cb0, vb1, cb2),
                              slices[is].n0 * ax_c_.sz[cb0] * n1 * ax_c_.sz[cb2], 0.0);
            return;
          }
          const double* dx_aj = dx_airj_v[vb1].data();  // (rh, i0, j1, i2)
          double* yr_aj = yr_airj_v[vb1].data();        // already holds aibj -> airj!

          // 3a: risj -> airj: sum_u T_risj_airj(rh, u, i0, i2) * F_xa(u, o1+j1)
          if (rhh > 0) {
            tbuf0.resize(rh * n1);
            for (size_t i2 = 0; i2 < nc; ++i2) {
              for (size_t i0 = 0; i0 < nc; ++i0) {
                call_dgemm("N", "N", rh, n1, na, 1.0, T_risj_airj.data() + rha * (i0 + nc * i2), rh,
                           F_xa_.data() + na * o1, na, 0.0, tbuf0.data(), rh);
                for (size_t j1 = 0; j1 < n1; ++j1) {
                  const double* sp = tbuf0.data() + rh * j1;
                  double* dp = yr_aj + rh * (i0 + nc * (j1 + n1 * i2));
                  for (size_t mu = 0; mu < rh; ++mu) dp[mu] += sp[mu];
                }
              }
            }
            // 3b: airj -> S3_risj(rh, u, i0, i2) += sum_{j1} dx_aj(rh, i0, j1, i2) * F_xa(u, o1+j1)
            // Uses BLAS DGEMM per i2 + per-cb2 lock (ZERO per-thread rha*nc*nc allocation!)
            tbuf1.resize(rh * nc * na);
            for (size_t cb2 = 0; cb2 < ax_c_.nblk; ++cb2) {
              const size_t n2c = ax_c_.sz[cb2], o2c = ax_c_.off[cb2];
              for (size_t j2 = 0; j2 < n2c; ++j2) {
                const size_t i2 = o2c + j2;
                const double* dx_i2 = dx_aj + rh * nc * n1 * i2;  // (rh*nc) x n1
                call_dgemm("N", "T", rh * nc, na, n1, 1.0, dx_i2, rh * nc,
                           F_xa_.data() + na * o1, na, 0.0, tbuf1.data(), rh * nc);
                std::lock_guard<std::mutex> lk(cb_locks[cb2]);
                for (size_t i0 = 0; i0 < nc; ++i0) {
                  double* dst = S3_risj.data() + rha * (i0 + nc * i2);
                  for (size_t u = 0; u < na; ++u) {
                    const double* sp = tbuf1.data() + rh * (i0 + nc * u);
                    double* dp = dst + rh * u;
                    for (size_t mu = 0; mu < rh; ++mu) dp[mu] += sp[mu];
                  }
                }
              }
            }
          }

          // 5a & 5b: airs <-> airj
          if (rxh > 0) {
            tbuf0.resize(rh * nc);
            for (size_t j1 = 0; j1 < n1; ++j1) {
              const size_t ga1 = o1 + j1;
              for (size_t i0 = 0; i0 < nc; ++i0) {
                const double* ta_ptr = T_airs_airj.data() + (2 * rha) * (i0 + nc * ga1);
                const double* tb_ptr = ta_ptr + rha;
                // KA5 -> contracts F_cx(i2, u) into yr_aj(mu, i0, j1, i2)
                call_dgemm("N", "T", rh, nc, na, 1.0, ta_ptr, rh, F_cx_.data(), nc, 0.0, tbuf0.data(), rh);
                for (size_t i2 = 0; i2 < nc; ++i2) {
                  const double* sp = tbuf0.data() + rh * i2;
                  double* dp = yr_aj + rh * (i0 + nc * (j1 + n1 * i2));
                  for (size_t mu = 0; mu < rh; ++mu) dp[mu] += sp[mu];
                }
                // KB5 -> contracts F_cx(i0_new, u) into yr_aj(mu, i0_new, j1, i2=i0)
                call_dgemm("N", "T", rh, nc, na, 1.0, tb_ptr, rh, F_cx_.data(), nc,
                           1.0, yr_aj + rh * nc * (j1 + n1 * i0), rh);
              }
              // 5b: airj -> S_airj_airs([sA; sB] at (i0, ga1)) — disjoint across ga1!
              tbuf1.resize(rh * nc);
              for (size_t i0 = 0; i0 < nc; ++i0) {
                double* sa_dst = S_airj_airs.data() + (2 * rha) * (i0 + nc * ga1);
                double* sb_dst = sa_dst + rha;
                // sA(mu, u) = sum_{i2} dx_aj(mu, i0, j1, i2) * F_cx(i2, u)
                for (size_t i2 = 0; i2 < nc; ++i2)
                  std::copy_n(dx_aj + rh * (i0 + nc * (j1 + n1 * i2)), rh, tbuf1.data() + rh * i2);
                call_dgemm("N", "N", rh, na, nc, 1.0, tbuf1.data(), rh, F_cx_.data(), nc, 0.0, sa_dst, rh);
                // sB(mu, u) = sum_{i2} dx_aj(mu, i2, j1, i0) * F_cx(i2, u)
                const double* dx_col = dx_aj + rh * nc * (j1 + n1 * i0);  // (rh x nc)
                call_dgemm("N", "N", rh, na, nc, 1.0, dx_col, rh, F_cx_.data(), nc, 0.0, sb_dst, rh);
              }
            }
          }

          // 7b-iii & 7a-iii: rist <-> airj
          if (rxhh > 0) {
            for (size_t i2 = 0; i2 < nc; ++i2) {
              const double* q2 = q_airj.data() + rh * i2;
              for (size_t j1 = 0; j1 < n1; ++j1) {
                const size_t ga1 = o1 + j1;
                for (size_t i0 = 0; i0 < nc; ++i0) {
                  const double f0 = F_ca_[i0 + nc * ga1];
                  const double f2 = F_ca_[i2 + nc * ga1];
                  const double* q0 = q_airj.data() + rh * i0;
                  double* dp = yr_aj + rh * (i0 + nc * (j1 + n1 * i2));
                  const double* sp0 = dx_aj + rh * (i0 + nc * (j1 + n1 * i2));
                  const double* sp1 = dx_aj + rh * (i2 + nc * (j1 + n1 * i0));
                  double* t2 = t_airj_ca_loc.data() + rh * i2;
                  for (size_t mu = 0; mu < rh; ++mu) {
                    dp[mu] += 2.0 * f0 * q2[mu] - f2 * q0[mu];
                    t2[mu] += f0 * (2.0 * sp0[mu] - sp1[mu]);
                  }
                }
              }
            }
          }

          // Apply G_airj^{-1} = (2I + P_c)/3 + (D^2 + shift2)*x -> write y_mt[airj] ONCE!
          constexpr double c23 = 2.0 / 3.0;
          constexpr double c13 = 1.0 / 3.0;
          const auto& slices = interm_slices_[DenominatorView::SEC_AIRJ];
          const auto& tm = tmap_[DenominatorView::SEC_AIRJ];
          const double* phir = phi_ret_[DenominatorView::SEC_AIRJ].data();
          for (size_t cb2 = 0; cb2 < ax_c_.nblk; ++cb2) {
            const size_t n2c = ax_c_.sz[cb2], o2c = ax_c_.off[cb2];
            for (size_t cb0 = 0; cb0 < ax_c_.nblk; ++cb0) {
              const size_t n0c = ax_c_.sz[cb0], o0c = ax_c_.off[cb0];
              for (size_t is = 0; is < slices.size(); ++is) {
                const IntermBlockSlice& sl = slices[is];
                const size_t off = tm.off4(sl.b0, cb0, vb1, cb2);
                const double* xblk = x_airj + off;
                double* yblk = y_airj + off;
                const size_t n0 = sl.n0;
                if (!sl.has_any_ret) {
                  std::fill_n(yblk, n0 * n0c * n1 * n2c, 0.0);
                  continue;
                }
                for (size_t j2 = 0; j2 < n2c; ++j2) {
                  const double e2 = -eig_c_[o2c + j2] - e0_;
                  const size_t ic2 = o2c + j2;
                  for (size_t j1 = 0; j1 < n1; ++j1) {
                    const double e21 = e2 + ev1[j1];
                    for (size_t j0c = 0; j0c < n0c; ++j0c) {
                      const double eo = e21 - eig_c_[o0c + j0c];
                      const size_t ic0 = o0c + j0c;
                      const size_t blk_col = j0c + n0c * (j1 + n1 * j2);
                      const double* xcol = xblk + n0 * blk_col;
                      double* ycol = yblk + n0 * blk_col;
                      const double* p0 = yr_aj + rh * (ic0 + nc * (j1 + n1 * ic2));
                      const double* p1 = yr_aj + rh * (ic2 + nc * (j1 + n1 * ic0));
                      for (size_t j0 = 0; j0 < n0; ++j0) {
                        const size_t rr = sl.local_to_ret[j0];
                        if (rr != kNullIdx) {
                          const double d = eo + phir[rr];
                          ycol[j0] = (d * d + shift2_) * xcol[j0] + c23 * p0[rr] + c13 * p1[rr];
                        } else {
                          ycol[j0] = 0.0;
                        }
                      }
                    }
                  }
                }
              }
            }
          }
        });
      }

      // Reduce tiny t_airj_ca_loc into t_airj_ca
#ifdef _OPENMP
      #pragma omp critical
#endif
      {
        for (size_t k = 0; k < rh * nc; ++k) t_airj_ca[k] += t_airj_ca_loc[k];
      }
      // Compute Y3_a = 0.5 * K_risj_airj^T * S3_risj and Y3_b = 0.5 * K_risj_airj_sw^T * S3_risj ONCE in parallel!
      if (rh > 0 && rhh > 0) {
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (size_t cb = 0; cb < ax_c_.nblk; ++cb) {
          if (exc.has_exception()) continue;
          exc.run([&]() {
            const size_t n2c = ax_c_.sz[cb], o2c = ax_c_.off[cb];
            const size_t cols = nc * n2c;
            const double* s_ptr = S3_risj.data() + rha * nc * o2c;
            call_dgemm("T", "N", rhh, cols, rha, 0.5, K_risj_airj_.data(), rha, s_ptr, rha,
                       0.0, Y3_a.data() + rhh * nc * o2c, rhh);
            call_dgemm("T", "N", rhh, cols, rha, 0.5, K_risj_airj_sw_.data(), rha, s_ptr, rha,
                       0.0, Y3_b.data() + rhh * nc * o2c, rhh);
          });
        }
      } else {
#ifdef _OPENMP
        #pragma omp barrier
#endif
      }

      // =====================================================================
      // STAGE 4: FINALIZE arst, rist, airs, risj! (ONE Z_xxh, ONE Z_xhh, ONE K4^T, ONE K5^T!)
      // =====================================================================
      // 4a. Finish arst + airs per virtual block vb (100% disjoint across vb!)
#ifdef _OPENMP
      #pragma omp for schedule(static) nowait
#endif
      for (size_t vb = 0; vb < ax_v_.nblk; ++vb) {
        if (exc.has_exception()) continue;
        exc.run([&]() {
          const size_t n1 = ax_v_.sz[vb], o1 = ax_v_.off[vb];
          // Finish U_arst += Y_xx^T * T_arbs_f and apply ONE Z_xxh DGEMM -> yr_arst -> y_arst!
          if (rxxh > 0) {
            if (rxx > 0) {
              // T_arbs_f(:, :, o1..o1+n1-1) has shape (rxx x na*n1); U_arst has shape (nsq x na*n1)!
              call_dgemm("T", "N", nsq, na * n1, rxx, 1.0, Y_xx_.data(), rxx,
                         T_arbs_f.data() + rxx * na * o1, rxx,
                         1.0, U_arst.data() + a3 * o1, nsq);
            }
            double* y_a = yr_arst.data() + rxxh * o1;
            call_dgemm("N", "N", rxxh, n1, a3, 1.0, Z_xxh_.data(), rxxh,
                       U_arst.data() + a3 * o1, a3, 0.0, y_a, rxxh);
            call_dgemm("N", "N", rxxh, n1, na, 1.0, W_tr_xxh_.data(), rxxh,
                       v_tr_arst.data() + na * o1, na, 1.0, y_a, rxxh);
            if (rx > 0) {
              call_dgemm("N", "N", rxxh, n1, rx, 1.0, W_arbi_arst_.data(), rxxh,
                         t_arbi_ca.data() + rx * o1, rx, 1.0, y_a, rxxh);
            }
          }
          scatter_y_tile_2d(DenominatorView::SEC_ARST, vb, n1, eig_v_.data() + o1, 1.0, e0_,
                            x_arst, yr_arst.data() + rxxh * o1, y_arst);

          // Finish yr_airs(:, :, vb): add aibj->airs (v_airs * s_ca_aibj), arbi->airs (K4^T * S4),
          // airj->airs (K5^T * S5), and scatter into y_airs!
          if (rxh > 0) {
            const size_t ncols = nc * n1;
            double* ya = yr_airs.data() + rxh * nc * o1;
            // aibj -> airs
            const double* sc = s_ca_aibj.data() + nc * o1;
            for (size_t col = 0; col < ncols; ++col) {
              const double sv = sc[col];
              double* dp = ya + rxh * col;
              for (size_t nu = 0; nu < rxh; ++nu) dp[nu] += v_airs_aibj_[nu] * sv;
            }
            // arbi -> airs (4b): K_airs_arbi^T * S_arbi_airs
            if (rx > 0) {
              call_dgemm("T", "N", rxh, ncols, 2 * rxa, 1.0, K_airs_arbi_.data(), 2 * rxa,
                         S_arbi_airs.data() + (2 * rxa) * nc * o1, 2 * rxa, 1.0, ya, rxh);
            }
            // airj -> airs (5b): K_airs_airj^T * S_airj_airs
            if (rh > 0) {
              call_dgemm("T", "N", rxh, ncols, 2 * rha, 1.0, K_airs_airj_.data(), 2 * rha,
                         S_airj_airs.data() + (2 * rha) * nc * o1, 2 * rha, 1.0, ya, rxh);
            }
          }
          for (size_t cb0 = 0; cb0 < ax_c_.nblk; ++cb0) {
            const size_t n0c = ax_c_.sz[cb0], o0c = ax_c_.off[cb0];
            tbuf0.resize(rxh * n0c * n1);
            if (rxh > 0) {
              for (size_t j1 = 0; j1 < n1; ++j1)
                for (size_t j0 = 0; j0 < n0c; ++j0)
                  std::copy_n(yr_airs.data() + rxh * ((o0c + j0) + nc * (o1 + j1)), rxh,
                              tbuf0.data() + rxh * (j0 + n0c * j1));
            }
            scatter_y_tile_3d(DenominatorView::SEC_AIRS, cb0, vb, n0c, n1,
                              eig_c_.data() + o0c, eig_v_.data() + o1, -1.0, 1.0, e0_,
                              x_airs, tbuf0.data(), y_airs);
          }
        });
      }

      // 4b. Finish rist + risj per closed block cb (100% disjoint across cb!)
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (size_t cb = 0; cb < ax_c_.nblk; ++cb) {
        if (exc.has_exception()) continue;
        exc.run([&]() {
          const size_t n2c = ax_c_.sz[cb], o2c = ax_c_.off[cb];
          if (rxhh > 0) {
            double* yr = yr_rist.data() + rxhh * o2c;
            call_dgemm("N", "N", rxhh, n2c, a3, 1.0, Z_xhh_.data(), rxhh,
                       U_rist.data() + a3 * o2c, a3, 0.0, yr, rxhh);
            call_dgemm("N", "N", rxhh, n2c, na, 1.0, W_tr_xhh_risj_.data(), rxhh,
                       v_tr_rist.data() + na * o2c, na, 1.0, yr, rxhh);
            if (rh > 0) {
              call_dgemm("N", "N", rxhh, n2c, rh, 1.0, W_airj_rist_.data(), rxhh,
                         t_airj_ca.data() + rh * o2c, rh, 1.0, yr, rxhh);
            }
          }
          scatter_y_tile_2d(DenominatorView::SEC_RIST, cb, n2c, eig_c_.data() + o2c, -1.0, e0_,
                            x_rist, yr_rist.data() + rxhh * o2c, y_rist);

          for (size_t cb0 = 0; cb0 < ax_c_.nblk; ++cb0) {
            const size_t n0c = ax_c_.sz[cb0], o0c = ax_c_.off[cb0];
            tbuf0.resize(rhh * n0c * n2c);
            if (rhh > 0) {
              for (size_t j2 = 0; j2 < n2c; ++j2) {
                const size_t i2 = o2c + j2;
                for (size_t j0 = 0; j0 < n0c; ++j0) {
                  const size_t i0 = o0c + j0;
                  const double* yr_p = yr_risj.data() + rhh * (i0 + nc * i2);
                  double* dst = tbuf0.data() + rhh * (j0 + n0c * j2);
                  if (rh > 0) {
                    const double* ya_p = Y3_a.data() + rhh * (i0 + nc * i2);
                    const double* yb_p = Y3_b.data() + rhh * (i2 + nc * i0);
                    for (size_t nu = 0; nu < rhh; ++nu) dst[nu] = yr_p[nu] + ya_p[nu] + yb_p[nu];
                  } else {
                    std::copy_n(yr_p, rhh, dst);
                  }
                }
              }
            }
            scatter_y_tile_3d(DenominatorView::SEC_RISJ, cb0, cb, n0c, n2c,
                              eig_c_.data() + o0c, eig_c_.data() + o2c, -1.0, -1.0, e0_,
                              x_risj, tbuf0.data(), y_risj);
          }
        });
      }
    }
    exc.rethrow_if_any();
  }

 private:
  // Wave 6 Multi-RHS chunk engine (2 <= B <= 4): single persistent OMP region,
  // BLAS-3 DGEMMs widened across all B RHS simultaneously (streaming all coupling
  // matrices Z_xxh, Z_xhh, K_*, W_*, M_*, Y_*, F_* ONCE per chunk!).
  void eval_residual_multi_rhs_chunk(const std::vector<MultiTensor_<double>*>& x_mts,
                                     const std::vector<MultiTensor_<double>*>& y_mts,
                                     const bool schur_mode,
                                     const std::vector<double>& inv_norms,
                                     const size_t beg,
                                     const size_t B) const {
    const int nth = ::bagel::thread_budget::worker_threads();
    const size_t nc = nc_, na = na_, nv = nv_;
    const size_t nsq = na * na;
    const size_t a3 = na * nsq;
    const size_t rx = rdim_[DenominatorView::SEC_ARBI];
    const size_t rh = rdim_[DenominatorView::SEC_AIRJ];
    const size_t rxx = rdim_[DenominatorView::SEC_ARBS];
    const size_t rhh = rdim_[DenominatorView::SEC_RISJ];
    const size_t rxh = rdim_[DenominatorView::SEC_AIRS];
    const size_t rxxh = rdim_[DenominatorView::SEC_ARST];
    const size_t rxhh = rdim_[DenominatorView::SEC_RIST];
    const size_t rxa = rx * na;
    const size_t rha = rh * na;
    const size_t nvblk = ax_v_.nblk;
    const size_t ncblk = ax_c_.nblk;
    const size_t nvpair = v_pairs_.size();
    const double s05 = std::sqrt(0.5);

    // Reserve the whole team before scaling any input or publishing any
    // output. Keep lazy per-worker ThreadScratch inside the OpenMP region
    // (avoiding eager serial zero-touch across nth threads on team leaders and
    // glibc arena retention of <= 17 MB chunks) and preserve mws_ across
    // Krylov iterations (released via release_workspace() when the solve ends).
    size_t group1_limit = B;
    std::unique_ptr<xms_memory::Workspace> charge;
    if (auto* pool = xms_memory::ledger()) {
      const size_t cb = ncblk ? *std::max_element(ax_c_.sz.begin(),ax_c_.sz.end()) : 0;
      const ortho_scratch::Shape shape{nc,na,nv,cb,rx,rh,rxx,rhh,rxh,rxxh,rxhh,
                                       B,static_cast<size_t>(nth),fuse_fcx_arbs_arbi_};
      const auto desired = ortho_scratch::plan(shape,ax_v_.sz,B);
      const auto fresh = xms_memory::fresh_capacity(desired.bytes);
      auto room = pool->available();
      if (fresh.known)
        room = std::min(room,xms_memory::remaining(fresh.bytes,pool->stats().pending));
      auto p = ortho_scratch::choose(shape,ax_v_.sz,room);
      while (p.step) {
        try {
          charge.reset(new xms_memory::Workspace(p.bytes));
          break;
        } catch (const xms_memory::Refused&) {
          // Another state team can acquire capacity after the snapshot.
          if (p.step == 1) {
            room = std::min(room,pool->available());
            break;
          }
          p = ortho_scratch::plan(shape,ax_v_.sz,p.step-1);
        }
      }
      if (!charge)
        throw xms_memory::Refused("orthogonal residual Group 1 requires smaller orbital tiles or more memory"
            " (LP64 checked), minimum_bytes=" + std::to_string(p.bytes) +
            ", allowance=" + std::to_string(room) + ", rhs=" + std::to_string(B) +
            ", workers=" + std::to_string(nth));
      group1_limit = p.step;
      xms_memory::event("orthogonal_residual","multi_rhs","reserved",{p.bytes/8});
      xms_memory::event("orthogonal_residual","H_dxd_that","reserved",
                        {3,p.forward+p.reverse},static_cast<size_t>(nth));
    }

    std::vector<double> inv_n(B, 1.0);
    std::vector<uint8_t> do_sc(B, 0);
    std::vector<double*> x_arbs(B), x_arbi(B), x_airj(B), x_risj(B), x_airs(B), x_arst(B), x_rist(B), x_aibj(B, nullptr);
    std::vector<double*> y_arbs(B), y_arbi(B), y_airj(B), y_risj(B), y_airs(B), y_arst(B), y_rist(B), y_aibj(B, nullptr);
    for (size_t b = 0; b < B; ++b) {
      MultiTensor_<double>& xm = *x_mts[beg + b];
      MultiTensor_<double>& ym = *y_mts[beg + b];
      if (!inv_norms.empty()) inv_n[b] = inv_norms[beg + b];
      do_sc[b] = (inv_n[b] != 1.0) ? 1 : 0;
      if (do_sc[b]) {
        for (size_t s = 0; s < xm.nref(); ++s) xm.fac(s) *= inv_n[b];
      }
      for (size_t s = 0; s < ym.nref(); ++s) ym.fac(s) = 0.0;
      x_arbs[b] = const_cast<double*>(xm.at(DenominatorView::SEC_ARBS)->storage_window().local_data());
      x_arbi[b] = const_cast<double*>(xm.at(DenominatorView::SEC_ARBI)->storage_window().local_data());
      x_airj[b] = const_cast<double*>(xm.at(DenominatorView::SEC_AIRJ)->storage_window().local_data());
      x_risj[b] = const_cast<double*>(xm.at(DenominatorView::SEC_RISJ)->storage_window().local_data());
      x_airs[b] = const_cast<double*>(xm.at(DenominatorView::SEC_AIRS)->storage_window().local_data());
      x_arst[b] = const_cast<double*>(xm.at(DenominatorView::SEC_ARST)->storage_window().local_data());
      x_rist[b] = const_cast<double*>(xm.at(DenominatorView::SEC_RIST)->storage_window().local_data());
      if (!schur_mode && xm.at(DenominatorView::SEC_AIBJ))
        x_aibj[b] = const_cast<double*>(xm.at(DenominatorView::SEC_AIBJ)->storage_window().local_data());

      y_arbs[b] = const_cast<double*>(ym.at(DenominatorView::SEC_ARBS)->storage_window().local_data());
      y_arbi[b] = const_cast<double*>(ym.at(DenominatorView::SEC_ARBI)->storage_window().local_data());
      y_airj[b] = const_cast<double*>(ym.at(DenominatorView::SEC_AIRJ)->storage_window().local_data());
      y_risj[b] = const_cast<double*>(ym.at(DenominatorView::SEC_RISJ)->storage_window().local_data());
      y_airs[b] = const_cast<double*>(ym.at(DenominatorView::SEC_AIRS)->storage_window().local_data());
      y_arst[b] = const_cast<double*>(ym.at(DenominatorView::SEC_ARST)->storage_window().local_data());
      y_rist[b] = const_cast<double*>(ym.at(DenominatorView::SEC_RIST)->storage_window().local_data());
      if (!schur_mode && ym.at(DenominatorView::SEC_AIBJ))
        y_aibj[b] = const_cast<double*>(ym.at(DenominatorView::SEC_AIBJ)->storage_window().local_data());
    }

    auto ensure_sz = [](std::vector<double>& v, size_t n) {
      if (v.size() != n) v.resize(n);
    };
    auto ensure_z = [](std::vector<double>& v, size_t n) {
      if (v.size() != n) v.assign(n, 0.0);
      else if (n > 0) std::fill_n(v.data(), n, 0.0);
    };
    auto prep_v = [&](std::vector<std::vector<double>>& vv, size_t nblk) {
      if (vv.size() != nblk) vv.resize(nblk);
    };
    prep_v(mws_.dx_arst_v, nvblk); prep_v(mws_.yr_arst_v, nvblk);
    prep_v(mws_.Q_arst_v, nvblk);  prep_v(mws_.U_arst_v, nvblk);
    prep_v(mws_.q_tr_arst_v, nvblk); prep_v(mws_.v_tr_arst_v, nvblk);
    prep_v(mws_.q_arbi_v, nvblk);  prep_v(mws_.t_arbi_ca_v, nvblk);
    prep_v(mws_.T_arst_arbs_1_v, nvblk); prep_v(mws_.T_arst_arbs_2_v, nvblk);
    prep_v(mws_.T_arbs_f_v, nvblk);
    prep_v(mws_.dx_airs_v, nvblk); prep_v(mws_.yr_airs_v, nvblk);
    prep_v(mws_.m_airs_v, nvblk);  prep_v(mws_.s_ca_v, nvblk);
    prep_v(mws_.T_airs_arbi_v, nvblk); prep_v(mws_.T_airs_airj_v, nvblk);
    prep_v(mws_.S_arbi_airs_v, nvblk); prep_v(mws_.S_airj_airs_v, nvblk);
    prep_v(mws_.dx_airj_v, nvblk); prep_v(mws_.yr_airj_v, nvblk);
    for (size_t vb = 0; vb < nvblk; ++vb) {
      const size_t n1 = ax_v_.sz[vb];
      ensure_sz(mws_.dx_arst_v[vb], rxxh * n1 * B);
      ensure_z(mws_.yr_arst_v[vb], rxxh * n1 * B);
      ensure_sz(mws_.Q_arst_v[vb], a3 * n1 * B);
      ensure_z(mws_.U_arst_v[vb], a3 * n1 * B);
      ensure_sz(mws_.q_tr_arst_v[vb], na * n1 * B);
      ensure_z(mws_.v_tr_arst_v[vb], na * n1 * B);
      ensure_sz(mws_.q_arbi_v[vb], rx * n1 * B);
      ensure_z(mws_.t_arbi_ca_v[vb], rx * n1 * B);
      ensure_sz(mws_.T_arst_arbs_1_v[vb], rxx * na * n1 * B);
      ensure_sz(mws_.T_arst_arbs_2_v[vb], rxx * na * n1 * B);
      ensure_z(mws_.T_arbs_f_v[vb], rxx * na * n1 * B);
      ensure_sz(mws_.dx_airs_v[vb], rxh * nc * n1 * B);
      ensure_z(mws_.yr_airs_v[vb], rxh * nc * n1 * B);
      ensure_z(mws_.m_airs_v[vb], nc * n1 * B);
      ensure_z(mws_.s_ca_v[vb], nc * n1 * B);
      ensure_sz(mws_.T_airs_arbi_v[vb], (2 * rxa) * nc * n1 * B);
      ensure_sz(mws_.T_airs_airj_v[vb], (2 * rha) * nc * n1 * B);
      ensure_z(mws_.S_arbi_airs_v[vb], (2 * rxa) * nc * n1 * B);
      ensure_z(mws_.S_airj_airs_v[vb], (2 * rha) * nc * n1 * B);
      ensure_sz(mws_.dx_airj_v[vb], rh * nc * n1 * nc * B);
      ensure_z(mws_.yr_airj_v[vb], rh * nc * n1 * nc * B);
    }

    prep_v(mws_.dx_rist_c, ncblk); prep_v(mws_.yr_rist_c, ncblk);
    prep_v(mws_.Q_rist_c, ncblk);  prep_v(mws_.U_rist_c, ncblk);
    prep_v(mws_.q_tr_risj_c, ncblk); prep_v(mws_.v_tr_rist_c, ncblk);
    prep_v(mws_.q_airj_c, ncblk);  prep_v(mws_.t_airj_ca_c, ncblk);
    prep_v(mws_.dx_risj_c, ncblk); prep_v(mws_.yr_risj_c, ncblk);
    prep_v(mws_.T_risj_airj_c, ncblk); prep_v(mws_.S3_risj_c, ncblk);
    prep_v(mws_.Y3_a_c, ncblk);    prep_v(mws_.Y3_b_c, ncblk);
    for (size_t cb = 0; cb < ncblk; ++cb) {
      const size_t n0c = ax_c_.sz[cb];
      ensure_sz(mws_.dx_rist_c[cb], rxhh * n0c * B);
      ensure_z(mws_.yr_rist_c[cb], rxhh * n0c * B);
      ensure_sz(mws_.Q_rist_c[cb], a3 * n0c * B);
      ensure_z(mws_.U_rist_c[cb], a3 * n0c * B);
      ensure_sz(mws_.q_tr_risj_c[cb], na * n0c * B);
      ensure_z(mws_.v_tr_rist_c[cb], na * n0c * B);
      ensure_sz(mws_.q_airj_c[cb], rh * n0c * B);
      ensure_z(mws_.t_airj_ca_c[cb], rh * n0c * B);
      ensure_sz(mws_.dx_risj_c[cb], rhh * nc * n0c * B);
      ensure_z(mws_.yr_risj_c[cb], rhh * nc * n0c * B);
      ensure_sz(mws_.T_risj_airj_c[cb], rha * nc * n0c * B);
      ensure_z(mws_.S3_risj_c[cb], rha * nc * n0c * B);
      ensure_sz(mws_.Y3_a_c[cb], rhh * nc * n0c * B);
      ensure_sz(mws_.Y3_b_c[cb], rhh * nc * n0c * B);
    }

    auto& dx_arst_v = mws_.dx_arst_v; auto& yr_arst_v = mws_.yr_arst_v;
    auto& Q_arst_v = mws_.Q_arst_v;   auto& U_arst_v = mws_.U_arst_v;
    auto& q_tr_arst_v = mws_.q_tr_arst_v; auto& v_tr_arst_v = mws_.v_tr_arst_v;
    auto& q_arbi_v = mws_.q_arbi_v;   auto& t_arbi_ca_v = mws_.t_arbi_ca_v;
    auto& T_arst_arbs_1_v = mws_.T_arst_arbs_1_v; auto& T_arst_arbs_2_v = mws_.T_arst_arbs_2_v;
    auto& T_arbs_f_v = mws_.T_arbs_f_v;
    auto& dx_airs_v = mws_.dx_airs_v; auto& yr_airs_v = mws_.yr_airs_v;
    auto& m_airs_v = mws_.m_airs_v;   auto& s_ca_v = mws_.s_ca_v;
    auto& T_airs_arbi_v = mws_.T_airs_arbi_v; auto& T_airs_airj_v = mws_.T_airs_airj_v;
    auto& S_arbi_airs_v = mws_.S_arbi_airs_v; auto& S_airj_airs_v = mws_.S_airj_airs_v;
    auto& dx_airj_v = mws_.dx_airj_v; auto& yr_airj_v = mws_.yr_airj_v;
    auto& dx_rist_c = mws_.dx_rist_c; auto& yr_rist_c = mws_.yr_rist_c;
    auto& Q_rist_c = mws_.Q_rist_c;   auto& U_rist_c = mws_.U_rist_c;
    auto& q_tr_risj_c = mws_.q_tr_risj_c; auto& v_tr_rist_c = mws_.v_tr_rist_c;
    auto& q_airj_c = mws_.q_airj_c;   auto& t_airj_ca_c = mws_.t_airj_ca_c;
    auto& dx_risj_c = mws_.dx_risj_c; auto& yr_risj_c = mws_.yr_risj_c;
    auto& T_risj_airj_c = mws_.T_risj_airj_c; auto& S3_risj_c = mws_.S3_risj_c;
    auto& Y3_a_c = mws_.Y3_a_c;       auto& Y3_b_c = mws_.Y3_b_c;

    std::unique_ptr<std::mutex[]> vb_locks(new std::mutex[nvblk]);
    std::unique_ptr<std::mutex[]> cb_locks(new std::mutex[ncblk]);
    ::bagel::thread_budget::ParallelExceptionSlot exc;

    if (charge) charge->materialized();
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth) proc_bind(close) if(nth > 1)
#endif
    {
      ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(1);
      ThreadScratch ts;
      auto& tbuf0 = ts.t0;
      auto& tbuf1 = ts.t1;
      auto& tbuf2 = ts.t2;
      auto& tbuf3 = ts.t3;
      auto& tbuf4 = ts.t4;
      auto& tbuf5 = ts.t5;
      auto& tbuf6 = ts.t6;
      auto& tbuf7 = ts.t7;

      // =====================================================================
      // STAGE 1: Pack small sectors (arst, airj, airs, rist, risj) for all B!
      // =====================================================================
#ifdef _OPENMP
      #pragma omp for schedule(static) nowait
#endif
      for (size_t vb = 0; vb < nvblk; ++vb) {
        if (exc.has_exception()) continue;
        exc.run([&]() {
          const size_t n1 = ax_v_.sz[vb], o1 = ax_v_.off[vb];
          for (size_t b = 0; b < B; ++b) {
            const bool ds = (do_sc[b] != 0);
            const double inv = inv_n[b];
            if (rxxh > 0) {
              gather_dx_tile_2d(DenominatorView::SEC_ARST, vb, n1, eig_v_.data() + o1, 1.0, e0_,
                                x_arst[b], ds, inv, dx_arst_v[vb].data() + b * (rxxh * n1));
            } else if (ds) {
              const auto& slices = interm_slices_[DenominatorView::SEC_ARST];
              const auto& tm = tmap_[DenominatorView::SEC_ARST];
              for (size_t is = 0; is < slices.size(); ++is) {
                double* blk = x_arst[b] + tm.off2(slices[is].b0, vb);
                const size_t tot = slices[is].n0 * n1;
                for (size_t k = 0; k < tot; ++k) blk[k] *= inv;
              }
            }
            if (rh > 0) {
              gather_dx_airj_vblk(vb, x_airj[b], ds, inv, dx_airj_v[vb].data() + b * (rh * nc * n1 * nc));
            } else if (ds) {
              const auto& slices = interm_slices_[DenominatorView::SEC_AIRJ];
              const auto& tm = tmap_[DenominatorView::SEC_AIRJ];
              for (size_t cb2 = 0; cb2 < ncblk; ++cb2)
                for (size_t cb0 = 0; cb0 < ncblk; ++cb0)
                  for (size_t is = 0; is < slices.size(); ++is) {
                    double* blk = x_airj[b] + tm.off4(slices[is].b0, cb0, vb, cb2);
                    const size_t tot = slices[is].n0 * ax_c_.sz[cb0] * n1 * ax_c_.sz[cb2];
                    for (size_t k = 0; k < tot; ++k) blk[k] *= inv;
                  }
            }
            for (size_t cb0 = 0; cb0 < ncblk; ++cb0) {
              const size_t n0c = ax_c_.sz[cb0], o0c = ax_c_.off[cb0];
              if (rxh > 0) {
                tbuf0.resize(rxh * n0c * n1);
                gather_dx_tile_3d(DenominatorView::SEC_AIRS, cb0, vb, n0c, n1,
                                  eig_c_.data() + o0c, eig_v_.data() + o1, -1.0, 1.0, e0_,
                                  x_airs[b], ds, inv, tbuf0.data());
                double* dst_b = dx_airs_v[vb].data() + b * (rxh * nc * n1);
                for (size_t j1 = 0; j1 < n1; ++j1)
                  for (size_t j0 = 0; j0 < n0c; ++j0)
                    std::copy_n(tbuf0.data() + rxh * (j0 + n0c * j1), rxh,
                                dst_b + rxh * ((o0c + j0) + nc * j1));
              } else if (ds) {
                const auto& slices = interm_slices_[DenominatorView::SEC_AIRS];
                const auto& tm = tmap_[DenominatorView::SEC_AIRS];
                for (size_t is = 0; is < slices.size(); ++is) {
                  double* blk = x_airs[b] + tm.off3(slices[is].b0, cb0, vb);
                  const size_t tot = slices[is].n0 * n0c * n1;
                  for (size_t k = 0; k < tot; ++k) blk[k] *= inv;
                }
              }
            }
          }
        });
      }

#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (size_t cb2 = 0; cb2 < ncblk; ++cb2) {
        if (exc.has_exception()) continue;
        exc.run([&]() {
          const size_t n2 = ax_c_.sz[cb2], o2 = ax_c_.off[cb2];
          for (size_t b = 0; b < B; ++b) {
            const bool ds = (do_sc[b] != 0);
            const double inv = inv_n[b];
            if (rxhh > 0) {
              gather_dx_tile_2d(DenominatorView::SEC_RIST, cb2, n2, eig_c_.data() + o2, -1.0, e0_,
                                x_rist[b], ds, inv, dx_rist_c[cb2].data() + b * (rxhh * n2));
            } else if (ds) {
              const auto& slices = interm_slices_[DenominatorView::SEC_RIST];
              const auto& tm = tmap_[DenominatorView::SEC_RIST];
              for (size_t is = 0; is < slices.size(); ++is) {
                double* blk = x_rist[b] + tm.off2(slices[is].b0, cb2);
                const size_t tot = slices[is].n0 * n2;
                for (size_t k = 0; k < tot; ++k) blk[k] *= inv;
              }
            }
            for (size_t cb0 = 0; cb0 < ncblk; ++cb0) {
              const size_t n0c = ax_c_.sz[cb0], o0c = ax_c_.off[cb0];
              if (rhh > 0) {
                tbuf0.resize(rhh * n0c * n2);
                gather_dx_tile_3d(DenominatorView::SEC_RISJ, cb0, cb2, n0c, n2,
                                  eig_c_.data() + o0c, eig_c_.data() + o2, -1.0, -1.0, e0_,
                                  x_risj[b], ds, inv, tbuf0.data());
                double* dst_b = dx_risj_c[cb2].data() + b * (rhh * nc * n2);
                for (size_t j2 = 0; j2 < n2; ++j2)
                  for (size_t j0 = 0; j0 < n0c; ++j0)
                    std::copy_n(tbuf0.data() + rhh * (j0 + n0c * j2), rhh,
                                dst_b + rhh * ((o0c + j0) + nc * j2));
              } else if (ds) {
                const auto& slices = interm_slices_[DenominatorView::SEC_RISJ];
                const auto& tm = tmap_[DenominatorView::SEC_RISJ];
                for (size_t is = 0; is < slices.size(); ++is) {
                  double* blk = x_risj[b] + tm.off3(slices[is].b0, cb0, cb2);
                  const size_t tot = slices[is].n0 * n0c * n2;
                  for (size_t k = 0; k < tot; ++k) blk[k] *= inv;
                }
              }
            }
          }
        });
      }
      // Implicit barrier: Stage 1 complete for all B vectors!

      // =====================================================================
      // STAGE 1.5: B-widened BLAS-3 outgoing arst/rist + airs + risj!
      // =====================================================================
#ifdef _OPENMP
      #pragma omp for schedule(static) nowait
#endif
      for (size_t vb = 0; vb < nvblk; ++vb) {
        if (exc.has_exception()) continue;
        exc.run([&]() {
          const size_t n1 = ax_v_.sz[vb];
          const size_t n1B = n1 * B;
          if (rxxh > 0) {
            const double* da = dx_arst_v[vb].data();
            double* qa = Q_arst_v[vb].data();
            call_dgemm("T", "N", a3, n1B, rxxh, 1.0, Z_xxh_.data(), rxxh, da, rxxh, 0.0, qa, a3);
            call_dgemm("T", "N", na, n1B, rxxh, 1.0, W_tr_xxh_.data(), rxxh, da, rxxh, 0.0,
                       q_tr_arst_v[vb].data(), na);
            if (rx > 0) {
              call_dgemm("T", "N", rx, n1B, rxxh, 1.0, W_arbi_arst_.data(), rxxh, da, rxxh, 0.0,
                         q_arbi_v[vb].data(), rx);
            }
            if (rxx > 0) {
              call_dgemm("N", "N", rxx, na * n1B, nsq, s05, Y_xx_.data(), rxx, qa, nsq,
                         0.0, T_arst_arbs_1_v[vb].data(), rxx);
              tbuf0.resize(nsq * na * n1B);
              for (size_t col = 0; col < na * n1B; ++col) {
                const double* src_c = qa + nsq * col;
                double* dst_c = tbuf0.data() + nsq * col;
                for (size_t k1 = 0; k1 < na; ++k1)
                  for (size_t k0 = 0; k0 < na; ++k0)
                    dst_c[k1 + na * k0] = src_c[k0 + na * k1];
              }
              call_dgemm("N", "N", rxx, na * n1B, nsq, s05, Y_xx_.data(), rxx, tbuf0.data(), nsq,
                         0.0, T_arst_arbs_2_v[vb].data(), rxx);
            }
          }
          if (rxh > 0) {
            const size_t ncols = nc * n1B;
            const double* da = dx_airs_v[vb].data();
            call_dgemm("T", "N", 1, ncols, rxh, 1.0, v_airs_aibj_.data(), rxh, da, rxh,
                       0.0, m_airs_v[vb].data(), 1);
            if (rx > 0) {
              call_dgemm("N", "N", 2 * rxa, ncols, rxh, 1.0, K_airs_arbi_.data(), 2 * rxa,
                         da, rxh, 0.0, T_airs_arbi_v[vb].data(), 2 * rxa);
            }
            if (rh > 0) {
              call_dgemm("N", "N", 2 * rha, ncols, rxh, 1.0, K_airs_airj_.data(), 2 * rha,
                         da, rxh, 0.0, T_airs_airj_v[vb].data(), 2 * rha);
            }
            if (rxxh > 0) {
              tbuf0.resize(rxh * na);
              tbuf1.resize(2 * nsq * na);
              tbuf2.resize(2 * nsq * na);
              tbuf3.resize(rxh * na);
              for (size_t col_v = 0; col_v < n1B; ++col_v) {
                // 6a-ii: airs -> U_arst + v_tr_arst
                const double* dx_a1 = da + rxh * nc * col_v;
                call_dgemm("N", "N", rxh, na, nc, 1.0, dx_a1, rxh, F_cx_.data(), nc, 0.0, tbuf0.data(), rxh);
                call_dgemm("T", "N", 2 * nsq, na, rxh, 1.0, Y_xh_.data(), rxh, tbuf0.data(), rxh,
                           0.0, tbuf1.data(), 2 * nsq);
                double* u_a1 = U_arst_v[vb].data() + a3 * col_v;
                for (size_t k = 0; k < na; ++k) {
                  const double* e0 = tbuf1.data() + (2 * nsq) * k;
                  const double* e1 = e0 + nsq;
                  for (size_t p2 = 0; p2 < na; ++p2)
                    for (size_t p1 = 0; p1 < na; ++p1) {
                      const size_t c0 = p1 + na * p2;
                      u_a1[p1 + na * (k + na * p2)] -= e1[c0];
                      u_a1[k + na * (p1 + na * p2)] -= e0[c0];
                    }
                }
                double* vtr = v_tr_arst_v[vb].data() + na * col_v;
                for (size_t k = 0; k < na; ++k) {
                  const double* tk = tbuf0.data() + rxh * k;
                  for (size_t k0 = 0; k0 < na; ++k0) {
                    double acc = 0.0;
                    const size_t row = k0 + na * k;
                    for (size_t nu = 0; nu < rxh; ++nu)
                      acc += P_airs_tr_[row + nsq * nu] * tk[nu];
                    vtr[k0] += acc;
                  }
                }
                // 6b-ii: arst -> airs
                const double* qa = Q_arst_v[vb].data() + a3 * col_v;
                for (size_t k = 0; k < na; ++k) {
                  double* q0 = tbuf2.data() + (2 * nsq) * k;
                  double* q1 = q0 + nsq;
                  for (size_t p2 = 0; p2 < na; ++p2)
                    for (size_t p1 = 0; p1 < na; ++p1) {
                      const size_t c0 = p1 + na * p2;
                      q0[c0] = -qa[k + na * (p1 + na * p2)];
                      q1[c0] = -qa[p1 + na * (k + na * p2)];
                    }
                }
                call_dgemm("N", "N", rxh, na, 2 * nsq, 1.0, Y_xh_.data(), rxh, tbuf2.data(), 2 * nsq,
                           0.0, tbuf3.data(), rxh);
                const double* qtr = q_tr_arst_v[vb].data() + na * col_v;
                for (size_t k = 0; k < na; ++k) {
                  double* ukk = tbuf3.data() + rxh * k;
                  for (size_t k0 = 0; k0 < na; ++k0) {
                    const double qv = qtr[k0];
                    const size_t row = k0 + na * k;
                    for (size_t nu = 0; nu < rxh; ++nu)
                      ukk[nu] += P_airs_tr_[row + nsq * nu] * qv;
                  }
                }
                call_dgemm("N", "T", rxh, nc, na, 1.0, tbuf3.data(), rxh, F_cx_.data(), nc,
                           1.0, yr_airs_v[vb].data() + rxh * nc * col_v, rxh);
              }
            }
          }
        });
      }

#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (size_t cb = 0; cb < ncblk; ++cb) {
        if (exc.has_exception()) continue;
        exc.run([&]() {
          const size_t n0c = ax_c_.sz[cb], o0c = ax_c_.off[cb];
          const size_t n0cB = n0c * B;
          if (rxhh > 0) {
            const double* dr = dx_rist_c[cb].data();
            double* qr = Q_rist_c[cb].data();
            call_dgemm("T", "N", a3, n0cB, rxhh, 1.0, Z_xhh_.data(), rxhh, dr, rxhh, 0.0, qr, a3);
            call_dgemm("T", "N", na, n0cB, rxhh, 1.0, W_tr_xhh_risj_.data(), rxhh, dr, rxhh, 0.0,
                       q_tr_risj_c[cb].data(), na);
            if (rh > 0) {
              call_dgemm("T", "N", rh, n0cB, rxhh, 1.0, W_airj_rist_.data(), rxhh, dr, rxhh, 0.0,
                         q_airj_c[cb].data(), rh);
            }
          }
          if (rh > 0 && rhh > 0) {
            call_dgemm("N", "N", rha, nc * n0cB, rhh, 1.0, K_risj_airj_.data(), rha,
                       dx_risj_c[cb].data(), rhh, 0.0, T_risj_airj_c[cb].data(), rha);
          }
          // 7a-i: airs -> U_rist for all (b, j0) in cb!
          if (rxhh > 0 && rxh > 0) {
            tbuf0.resize(rxh * nv);
            tbuf1.resize(rxh * na);
            tbuf2.resize(2 * nsq * na);
            for (size_t b = 0; b < B; ++b) {
              for (size_t j0 = 0; j0 < n0c; ++j0) {
                const size_t gi2 = o0c + j0;
                for (size_t vb = 0; vb < nvblk; ++vb) {
                  const size_t n1 = ax_v_.sz[vb], o1 = ax_v_.off[vb];
                  const double* da_vb = dx_airs_v[vb].data() + b * (rxh * nc * n1);
                  for (size_t j1 = 0; j1 < n1; ++j1)
                    std::copy_n(da_vb + rxh * (gi2 + nc * j1), rxh, tbuf0.data() + rxh * (o1 + j1));
                }
                call_dgemm("N", "T", rxh, na, nv, 1.0, tbuf0.data(), rxh, F_xa_.data(), na, 0.0, tbuf1.data(), rxh);
                call_dgemm("T", "N", 2 * nsq, na, rxh, 1.0, Y_xh_.data(), rxh, tbuf1.data(), rxh,
                           0.0, tbuf2.data(), 2 * nsq);
                double* ur = U_rist_c[cb].data() + a3 * (j0 + n0c * b);
                for (size_t u = 0; u < na; ++u) {
                  const double* e0 = tbuf2.data() + (2 * nsq) * u;
                  const double* e1 = e0 + nsq;
                  for (size_t r3 = 0; r3 < na; ++r3)
                    for (size_t r2 = 0; r2 < na; ++r2) {
                      const size_t c0 = r2 + na * r3;
                      ur[r2 + na * (r3 + na * u)] += e0[c0];
                      ur[r2 + na * (u + na * r3)] += e1[c0];
                    }
                }
              }
            }
          }
          // 7a-ii: risj -> U_rist + v_tr_rist for all (b, j0) in cb!
          if (rxhh > 0 && rhh > 0) {
            tbuf0.resize(rhh * na);
            tbuf1.resize(nsq * na);
            for (size_t col_c = 0; col_c < n0cB; ++col_c) {
              call_dgemm("N", "N", rhh, na, nc, 2.0 * s05, dx_risj_c[cb].data() + rhh * nc * col_c, rhh,
                         F_cx_.data(), nc, 0.0, tbuf0.data(), rhh);
              call_dgemm("T", "N", nsq, na, rhh, 1.0, Y_hh_.data(), rhh, tbuf0.data(), rhh,
                         0.0, tbuf1.data(), nsq);
              double* ur = U_rist_c[cb].data() + a3 * col_c;
              double* vtr = v_tr_rist_c[cb].data() + na * col_c;
              for (size_t u = 0; u < na; ++u) {
                const double* eh = tbuf1.data() + nsq * u;
                for (size_t r3 = 0; r3 < na; ++r3)
                  for (size_t r1 = 0; r1 < na; ++r1)
                    ur[u + na * (r1 + na * r3)] -= eh[r1 + na * r3];
                for (size_t r = 0; r < na; ++r)
                  vtr[r] += eh[r + na * u] - 2.0 * eh[u + na * r];
              }
            }
          }
        });
      }
      // Implicit barrier: Q_arst_v, Q_rist_c, T_arst_arbs_{1,2}_v, T_airs_*, T_risj_airj_c ready!

      // 7b-i (rist -> airs, disjoint across gi2) and 7b-ii (rist -> risj, disjoint across b)
      if (rxhh > 0 && rxh > 0) {
#ifdef _OPENMP
        #pragma omp for schedule(static) nowait
#endif
        for (size_t cb = 0; cb < ncblk; ++cb) {
          if (exc.has_exception()) continue;
          exc.run([&]() {
            const size_t n0c = ax_c_.sz[cb], o0c = ax_c_.off[cb];
            tbuf0.resize(2 * nsq * na);
            tbuf1.resize(rxh * na);
            tbuf2.resize(rxh * nv);
            for (size_t b = 0; b < B; ++b) {
              for (size_t j0 = 0; j0 < n0c; ++j0) {
                const size_t gi2 = o0c + j0;
                const double* qr = Q_rist_c[cb].data() + a3 * (j0 + n0c * b);
                for (size_t u = 0; u < na; ++u) {
                  double* q0 = tbuf0.data() + (2 * nsq) * u;
                  double* q1 = q0 + nsq;
                  for (size_t r3 = 0; r3 < na; ++r3)
                    for (size_t r2 = 0; r2 < na; ++r2) {
                      const size_t c0 = r2 + na * r3;
                      q0[c0] = qr[r2 + na * (r3 + na * u)];
                      q1[c0] = qr[r2 + na * (u + na * r3)];
                    }
                }
                call_dgemm("N", "N", rxh, na, 2 * nsq, 1.0, Y_xh_.data(), rxh, tbuf0.data(), 2 * nsq,
                           0.0, tbuf1.data(), rxh);
                call_dgemm("N", "N", rxh, nv, na, 1.0, tbuf1.data(), rxh, F_xa_.data(), na,
                           0.0, tbuf2.data(), rxh);
                for (size_t vb = 0; vb < nvblk; ++vb) {
                  const size_t n1 = ax_v_.sz[vb], o1 = ax_v_.off[vb];
                  double* dst_vb = yr_airs_v[vb].data() + b * (rxh * nc * n1);
                  for (size_t j1 = 0; j1 < n1; ++j1) {
                    double* dst = dst_vb + rxh * (gi2 + nc * j1);
                    const double* src = tbuf2.data() + rxh * (o1 + j1);
                    for (size_t nu = 0; nu < rxh; ++nu) dst[nu] += src[nu];
                  }
                }
              }
            }
          });
        }
      }
      if (rxhh > 0 && rhh > 0) {
#ifdef _OPENMP
        #pragma omp for schedule(static) nowait
#endif
        for (size_t b = 0; b < B; ++b) {
          if (exc.has_exception()) continue;
          exc.run([&]() {
            auto& T1 = ts.aux0;
            auto& T2 = ts.aux1;
            auto& t15a = ts.aux2;
            auto& t15b = ts.aux3;
            auto& tmp = ts.aux4;
            T1.assign(rhh * na * nc, 0.0);
            T2.assign(rhh * na * nc, 0.0);
            t15a.resize(nsq * na);
            t15b.resize(nsq * na);
            tmp.resize(rhh * nc);
            for (size_t cb = 0; cb < ncblk; ++cb) {
              const size_t n0c = ax_c_.sz[cb], o0c = ax_c_.off[cb];
              for (size_t j0 = 0; j0 < n0c; ++j0) {
                const size_t j = o0c + j0;
                const double* qr = Q_rist_c[cb].data() + a3 * (j0 + n0c * b);
                const double* qtr = q_tr_risj_c[cb].data() + na * (j0 + n0c * b);
                for (size_t u = 0; u < na; ++u) {
                  double* d1 = t15a.data() + nsq * u;
                  double* d2 = t15b.data() + nsq * u;
                  for (size_t r3 = 0; r3 < na; ++r3)
                    for (size_t r1 = 0; r1 < na; ++r1) {
                      double val = -qr[u + na * (r1 + na * r3)];
                      if (r3 == u) val += qtr[r1];
                      if (r1 == u) val -= 2.0 * qtr[r3];
                      d1[r1 + na * r3] = val;
                      d2[r3 + na * r1] = val;
                    }
                }
                call_dgemm("N", "N", rhh, na, nsq, s05, Y_hh_.data(), rhh, t15a.data(), nsq,
                           0.0, T1.data() + rhh * na * j, rhh);
                call_dgemm("N", "N", rhh, na, nsq, s05, Y_hh_.data(), rhh, t15b.data(), nsq,
                           0.0, T2.data() + rhh * na * j, rhh);
              }
            }
            // Accumulate into vector b's disjoint slice in yr_risj_c[cb2]!
            for (size_t cb2 = 0; cb2 < ncblk; ++cb2) {
              const size_t n2c = ax_c_.sz[cb2], o2c = ax_c_.off[cb2];
              double* yr_b = yr_risj_c[cb2].data() + b * (rhh * nc * n2c);
              for (size_t j2 = 0; j2 < n2c; ++j2) {
                const size_t j = o2c + j2;
                call_dgemm("N", "T", rhh, nc, na, 1.0, T1.data() + rhh * na * j, rhh, F_cx_.data(), nc,
                           1.0, yr_b + rhh * nc * j2, rhh);
              }
            }
            for (size_t j = 0; j < nc; ++j) {
              call_dgemm("N", "T", rhh, nc, na, 1.0, T2.data() + rhh * na * j, rhh, F_cx_.data(), nc,
                         0.0, tmp.data(), rhh);
              for (size_t cb_i = 0; cb_i < ncblk; ++cb_i) {
                const size_t ni = ax_c_.sz[cb_i], oi = ax_c_.off[cb_i];
                double* yr_b = yr_risj_c[cb_i].data() + b * (rhh * nc * ni);
                for (size_t ji = 0; ji < ni; ++ji) {
                  double* dst = yr_b + rhh * (j + nc * ji);
                  const double* src = tmp.data() + rhh * (oi + ji);
                  for (size_t nu = 0; nu < rhh; ++nu) dst[nu] += src[nu];
                }
              }
            }
          });
        }
      }
#ifdef _OPENMP
      #pragma omp barrier
#endif

      // =====================================================================
      // STAGE 2: FUSED L2-RESIDENT (vb1 <= vb3) PASS ACROSS ALL B VECTORS!
      // =====================================================================
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t pi = 0; pi < nvpair; ++pi) {
        if (exc.has_exception()) continue;
        exc.run([&]() {
          const size_t vb1 = v_pairs_[pi].first;
          const size_t vb3 = v_pairs_[pi].second;
          const size_t n1 = ax_v_.sz[vb1], o1 = ax_v_.off[vb1];
          const size_t n3 = ax_v_.sz[vb3], o3 = ax_v_.off[vb3];
          const double* ev1 = eig_v_.data() + o1;
          const double* ev3 = eig_v_.data() + o3;
          const bool offdiag = (vb1 < vb3);
          const size_t n13 = n1 * n3;
          const size_t n13B = n13 * B;
          const size_t arbi_sz = rx * n1 * nc * n3;
          const size_t arbs_sz = rxx * n13;

          auto& dx_arbs01 = tbuf0;
          auto& dx_arbs10 = tbuf1;
          auto& dx_arbi01 = tbuf2;
          auto& dx_arbi10 = tbuf3;
          auto& yr_arbs01 = tbuf4;
          auto& yr_arbs10 = tbuf5;
          auto& yr_arbi01 = tbuf6;
          auto& yr_arbi10 = tbuf7;

          dx_arbs01.resize(arbs_sz * B);
          yr_arbs01.assign(arbs_sz * B, 0.0);
          if (offdiag) {
            dx_arbs10.resize(arbs_sz * B);
            yr_arbs10.assign(arbs_sz * B, 0.0);
          }
          dx_arbi01.resize(arbi_sz * B);
          yr_arbi01.assign(arbi_sz * B, 0.0);
          if (offdiag) {
            dx_arbi10.resize(arbi_sz * B);
            yr_arbi10.assign(arbi_sz * B, 0.0);
          }

          // 2.1 Gather dx_arbs and dx_arbi for all B vectors
          for (size_t b = 0; b < B; ++b) {
            const bool ds = (do_sc[b] != 0);
            const double inv = inv_n[b];
            if (rxx > 0) {
              gather_dx_tile_3d(DenominatorView::SEC_ARBS, vb1, vb3, n1, n3, ev1, ev3, 1.0, 1.0, e0_,
                                x_arbs[b], ds, inv, dx_arbs01.data() + b * arbs_sz);
            } else if (ds) {
              const auto& slices = interm_slices_[DenominatorView::SEC_ARBS];
              const auto& tm = tmap_[DenominatorView::SEC_ARBS];
              for (size_t is = 0; is < slices.size(); ++is) {
                double* blk = x_arbs[b] + tm.off3(slices[is].b0, vb1, vb3);
                const size_t tot = slices[is].n0 * n13;
                for (size_t k = 0; k < tot; ++k) blk[k] *= inv;
              }
            }
            if (offdiag) {
              if (rxx > 0) {
                gather_dx_tile_3d(DenominatorView::SEC_ARBS, vb3, vb1, n3, n1, ev3, ev1, 1.0, 1.0, e0_,
                                  x_arbs[b], ds, inv, dx_arbs10.data() + b * arbs_sz);
              } else if (ds) {
                const auto& slices = interm_slices_[DenominatorView::SEC_ARBS];
                const auto& tm = tmap_[DenominatorView::SEC_ARBS];
                for (size_t is = 0; is < slices.size(); ++is) {
                  double* blk = x_arbs[b] + tm.off3(slices[is].b0, vb3, vb1);
                  const size_t tot = slices[is].n0 * n13;
                  for (size_t k = 0; k < tot; ++k) blk[k] *= inv;
                }
              }
            }
            if (rx > 0) {
              gather_dx_arbi_vpair(vb1, vb3, x_arbi[b], ds, inv, dx_arbi01.data() + b * arbi_sz);
            } else if (ds) {
              const auto& slices = interm_slices_[DenominatorView::SEC_ARBI];
              const auto& tm = tmap_[DenominatorView::SEC_ARBI];
              for (size_t cb2 = 0; cb2 < ncblk; ++cb2)
                for (size_t is = 0; is < slices.size(); ++is) {
                  double* blk = x_arbi[b] + tm.off4(slices[is].b0, vb1, cb2, vb3);
                  const size_t tot = slices[is].n0 * n1 * ax_c_.sz[cb2] * n3;
                  for (size_t k = 0; k < tot; ++k) blk[k] *= inv;
                }
            }
            if (offdiag) {
              if (rx > 0) {
                gather_dx_arbi_vpair(vb3, vb1, x_arbi[b], ds, inv, dx_arbi10.data() + b * arbi_sz);
              } else if (ds) {
                const auto& slices = interm_slices_[DenominatorView::SEC_ARBI];
                const auto& tm = tmap_[DenominatorView::SEC_ARBI];
                for (size_t cb2 = 0; cb2 < ncblk; ++cb2)
                  for (size_t is = 0; is < slices.size(); ++is) {
                    double* blk = x_arbi[b] + tm.off4(slices[is].b0, vb3, cb2, vb1);
                    const size_t tot = slices[is].n0 * n3 * ax_c_.sz[cb2] * n1;
                    for (size_t k = 0; k < tot; ++k) blk[k] *= inv;
                  }
              }
            }
          }

          // 2.2 Group 1: aibj <-> {arbi, airj, airs} (B-batched when tile fits <= 2 MiB, else chunked!)
          {
            const size_t sz_d = nc * n1 * nc * n3;
            const size_t g1_bstep = ortho_scratch::step(sz_d,B,group1_limit);
            auto& H01 = ts.H01;
            auto& H10 = ts.H10;
            auto& dxd01 = ts.dxd01;
            auto& dxd10 = ts.dxd10;
            auto& that01 = ts.that01;
            auto& that10 = ts.that10;

            auto& tmp_aj_vb1 = ts.aux0;
            auto& tmp_aj_vb3 = ts.aux1;
            auto& tmp_sca_vb1 = ts.aux2;
            auto& tmp_sca_vb3 = ts.aux3;
            if (rh > 0) {
              tmp_aj_vb1.assign(rh * nc * n1 * nc * B, 0.0);
              if (offdiag) tmp_aj_vb3.assign(rh * nc * n3 * nc * B, 0.0);
            }
            if (rxh > 0) {
              tmp_sca_vb1.assign(nc * n1 * B, 0.0);
              if (offdiag) tmp_sca_vb3.assign(nc * n3 * B, 0.0);
            }

            for (size_t b0 = 0; b0 < B; b0 += g1_bstep) {
              const size_t bb = std::min<size_t>(g1_bstep, B - b0);
              H01.resize(sz_d * bb);
              dxd01.resize(sz_d * bb);
              that01.resize(sz_d * bb);
              if (offdiag) {
                H10.resize(sz_d * bb);
                dxd10.resize(sz_d * bb);
                that10.resize(sz_d * bb);
              }
              // Part A: 0.25 * F_ca * m_airs
              for (size_t lb = 0; lb < bb; ++lb) {
                const size_t b = b0 + lb;
                const double* ma3 = m_airs_v[vb3].data() + b * (nc * n3);
                double* h01_b = H01.data() + lb * sz_d;
                for (size_t j3 = 0; j3 < n3; ++j3) {
                  const double* m3 = ma3 + nc * j3;
                  for (size_t i2 = 0; i2 < nc; ++i2) {
                    const double mv = 0.25 * m3[i2];
                    for (size_t j1 = 0; j1 < n1; ++j1) {
                      const double* f1c = F_ca_.data() + nc * (o1 + j1);
                      double* dst = h01_b + nc * (j1 + n1 * (i2 + nc * j3));
#ifdef _OPENMP
                      #pragma omp simd
#endif
                      for (size_t i0 = 0; i0 < nc; ++i0) dst[i0] = mv * f1c[i0];
                    }
                  }
                }
                if (offdiag) {
                  const double* ma1 = m_airs_v[vb1].data() + b * (nc * n1);
                  double* h10_b = H10.data() + lb * sz_d;
                  for (size_t j1 = 0; j1 < n1; ++j1) {
                    const double* m1 = ma1 + nc * j1;
                    for (size_t i2 = 0; i2 < nc; ++i2) {
                      const double mv = 0.25 * m1[i2];
                      for (size_t j3 = 0; j3 < n3; ++j3) {
                        const double* f3c = F_ca_.data() + nc * (o3 + j3);
                        double* dst = h10_b + nc * (j3 + n3 * (i2 + nc * j1));
#ifdef _OPENMP
                        #pragma omp simd
#endif
                        for (size_t i0 = 0; i0 < nc; ++i0) dst[i0] = mv * f3c[i0];
                      }
                    }
                  }
                }
              }
              // Part B: ONE bb-widened BLAS-3 DGEMM -0.25 * M_cx_arbi * dx_arbi!
              if (rx > 0) {
                call_dgemm("N", "N", nc, n1 * nc * n3 * bb, rx,
                           -0.25, M_cx_arbi_.data(), nc, dx_arbi01.data() + b0 * arbi_sz, rx,
                           1.0, H01.data(), nc);
                if (offdiag) {
                  call_dgemm("N", "N", nc, n3 * nc * n1 * bb, rx,
                             -0.25, M_cx_arbi_.data(), nc, dx_arbi10.data() + b0 * arbi_sz, rx,
                             1.0, H10.data(), nc);
                }
              }
              // Part C: +0.25 * dx_airj^T * M_xa_airj^T
              if (rh > 0) {
                for (size_t lb = 0; lb < bb; ++lb) {
                  const size_t b = b0 + lb;
                  call_dgemm("T", "T", nc * n1 * nc, n3, rh,
                             0.25, dx_airj_v[vb1].data() + b * (rh * nc * n1 * nc), rh,
                             M_xa_airj_.data() + o3, nv, 1.0, H01.data() + lb * sz_d, nc * n1 * nc);
                  if (offdiag) {
                    call_dgemm("T", "T", nc * n3 * nc, n1, rh,
                               0.25, dx_airj_v[vb3].data() + b * (rh * nc * n3 * nc), rh,
                               M_xa_airj_.data() + o1, nv, 1.0, H10.data() + lb * sz_d, nc * n3 * nc);
                  }
                }
              }
              // Build dxd01/10 & that01/10 (and write y_aibj when !schur_mode)
              for (size_t lb = 0; lb < bb; ++lb) {
                const size_t b = b0 + lb;
                const double* h01_b = H01.data() + lb * sz_d;
                const double* h10_b = offdiag ? (H10.data() + lb * sz_d) : h01_b;
                double* d01_b = dxd01.data() + lb * sz_d;
                double* d10_b = offdiag ? (dxd10.data() + lb * sz_d) : d01_b;
                double* t01_b = that01.data() + lb * sz_d;
                double* t10_b = offdiag ? (that10.data() + lb * sz_d) : t01_b;
                if (schur_mode) {
                  for (size_t j3 = 0; j3 < n3; ++j3) {
                    const double e3 = ev3[j3];
                    for (size_t i2 = 0; i2 < nc; ++i2) {
                      const double e32 = e3 - eig_c_[i2];
                      for (size_t j1 = 0; j1 < n1; ++j1) {
                        const double e321 = e32 + ev1[j1];
                        const double* h0p = h01_b + nc * (j1 + n1 * (i2 + nc * j3));
                        double* d0p = d01_b + nc * (j1 + n1 * (i2 + nc * j3));
                        const size_t h1_stride = nc * n3;
                        const size_t h1_off = i2 + nc * (j3 + n3 * (nc * j1));
                        for (size_t i0 = 0; i0 < nc; ++i0) {
                          const double D = e321 - eig_c_[i0];
                          const double u = h0p[i0] + h10_b[h1_off + i0 * h1_stride];
                          d0p[i0] = -(D / (D * (D + e0loc_) + shift2_)) * u;
                        }
                      }
                    }
                  }
                  if (offdiag) {
                    for (size_t j1 = 0; j1 < n1; ++j1)
                      for (size_t i2 = 0; i2 < nc; ++i2)
                        for (size_t j3 = 0; j3 < n3; ++j3) {
                          double* d1p = d10_b + nc * (j3 + n3 * (i2 + nc * j1));
                          const size_t s0 = i2 + nc * (j1 + n1 * (nc * j3));
                          const size_t st = nc * n1;
                          for (size_t i0 = 0; i0 < nc; ++i0)
                            d1p[i0] = d01_b[s0 + i0 * st];
                        }
                  }
                } else {
                  const bool ds = (do_sc[b] != 0);
                  const double inv = inv_n[b];
                  const auto& tm_d = tmap_[DenominatorView::SEC_AIBJ];
                  for (size_t cb2 = 0; cb2 < ncblk; ++cb2) {
                    const size_t n2c = ax_c_.sz[cb2], o2c = ax_c_.off[cb2];
                    for (size_t cb0 = 0; cb0 < ncblk; ++cb0) {
                      const size_t n0c = ax_c_.sz[cb0], o0c = ax_c_.off[cb0];
                      const size_t off01 = tm_d.off4(cb0, vb1, cb2, vb3);
                      double* xb01 = x_aibj[b] + off01;
                      double* yb01 = y_aibj[b] + off01;
                      for (size_t j3 = 0; j3 < n3; ++j3) {
                        const double e3 = ev3[j3];
                        for (size_t j2 = 0; j2 < n2c; ++j2) {
                          const double e32 = e3 - eig_c_[o2c + j2];
                          const size_t ic2 = o2c + j2;
                          for (size_t j1 = 0; j1 < n1; ++j1) {
                            const double e321 = e32 + ev1[j1];
                            const size_t b_col = n0c * (j1 + n1 * (j2 + n2c * j3));
                            double* xp = xb01 + b_col;
                            double* yp = yb01 + b_col;
                            const double* h0p = h01_b + o0c + nc * (j1 + n1 * (ic2 + nc * j3));
                            double* d0p = d01_b + o0c + nc * (j1 + n1 * (ic2 + nc * j3));
                            const size_t h1_stride = nc * n3;
                            const size_t h1_off = ic2 + nc * (j3 + n3 * (o0c + nc * j1));
                            for (size_t j0 = 0; j0 < n0c; ++j0) {
                              double xv = xp[j0];
                              if (ds) { xv *= inv; xp[j0] = xv; }
                              const double D = e321 - eig_c_[o0c + j0];
                              const double u = h0p[j0] + h10_b[h1_off + j0 * h1_stride];
                              yp[j0] = (D * (D + e0loc_) + shift2_) * xv + u;
                              d0p[j0] = D * xv;
                            }
                          }
                        }
                      }
                      if (offdiag) {
                        const size_t off10 = tm_d.off4(cb0, vb3, cb2, vb1);
                        double* xb10 = x_aibj[b] + off10;
                        double* yb10 = y_aibj[b] + off10;
                        for (size_t j1 = 0; j1 < n1; ++j1) {
                          const double e1 = ev1[j1];
                          for (size_t j2 = 0; j2 < n2c; ++j2) {
                            const double e12 = e1 - eig_c_[o2c + j2];
                            const size_t ic2 = o2c + j2;
                            for (size_t j3 = 0; j3 < n3; ++j3) {
                              const double e123 = e12 + ev3[j3];
                              const size_t b_col = n0c * (j3 + n3 * (j2 + n2c * j1));
                              double* xp = xb10 + b_col;
                              double* yp = yb10 + b_col;
                              const double* h1p = h10_b + o0c + nc * (j3 + n3 * (ic2 + nc * j1));
                              double* d1p = d10_b + o0c + nc * (j3 + n3 * (ic2 + nc * j1));
                              const size_t h0_stride = nc * n1;
                              const size_t h0_off = ic2 + nc * (j1 + n1 * (o0c + nc * j3));
                              for (size_t j0 = 0; j0 < n0c; ++j0) {
                                double xv = xp[j0];
                                if (ds) { xv *= inv; xp[j0] = xv; }
                                const double D = e123 - eig_c_[o0c + j0];
                                const double u = h1p[j0] + h01_b[h0_off + j0 * h0_stride];
                                yp[j0] = (D * (D + e0loc_) + shift2_) * xv + u;
                                d1p[j0] = D * xv;
                              }
                            }
                          }
                        }
                      }
                    }
                  }
                }
                if (offdiag) {
                  for (size_t j3 = 0; j3 < n3; ++j3)
                    for (size_t i2 = 0; i2 < nc; ++i2)
                      for (size_t j1 = 0; j1 < n1; ++j1) {
                        const double* p0 = d01_b + nc * (j1 + n1 * (i2 + nc * j3));
                        const double* p1 = d10_b + nc * (j3 + n3 * (i2 + nc * j1));
                        double* t0 = t01_b + nc * (j1 + n1 * (i2 + nc * j3));
                        double* t1 = t10_b + nc * (j3 + n3 * (i2 + nc * j1));
#ifdef _OPENMP
                        #pragma omp simd
#endif
                        for (size_t i0 = 0; i0 < nc; ++i0) {
                          t0[i0] = 8.0 * p0[i0] - 4.0 * p1[i0];
                          t1[i0] = 8.0 * p1[i0] - 4.0 * p0[i0];
                        }
                      }
                } else {
                  for (size_t j3 = 0; j3 < n3; ++j3)
                    for (size_t i2 = 0; i2 < nc; ++i2)
                      for (size_t j1 = 0; j1 < n1; ++j1) {
                        const double* p0 = d01_b + nc * (j1 + n1 * (i2 + nc * j3));
                        const double* p1 = d01_b + nc * (j3 + n3 * (i2 + nc * j1));
                        double* t0 = t01_b + nc * (j1 + n1 * (i2 + nc * j3));
#ifdef _OPENMP
                        #pragma omp simd
#endif
                        for (size_t i0 = 0; i0 < nc; ++i0)
                          t0[i0] = 8.0 * p0[i0] - 4.0 * p1[i0];
                      }
                }
              }
              // Group 1b: ONE bb-widened BLAS-3 DGEMM into yr_arbi, plus airj & s_ca!
              if (rx > 0) {
                call_dgemm("T", "N", rx, n1 * nc * n3 * bb, nc,
                           -0.5, M_cx_arbi_.data(), nc, that01.data(), nc,
                           1.0, yr_arbi01.data() + b0 * arbi_sz, rx);
                if (offdiag) {
                  call_dgemm("T", "N", rx, n3 * nc * n1 * bb, nc,
                             -0.5, M_cx_arbi_.data(), nc, that10.data(), nc,
                             1.0, yr_arbi10.data() + b0 * arbi_sz, rx);
                }
              }
              for (size_t lb = 0; lb < bb; ++lb) {
                const size_t b = b0 + lb;
                const double* t01_b = that01.data() + lb * sz_d;
                const double* t10_b = offdiag ? (that10.data() + lb * sz_d) : nullptr;
                if (rh > 0) {
                  call_dgemm("T", "T", rh, nc * n1 * nc, n3,
                             0.5, M_xa_airj_.data() + o3, nv, t01_b, nc * n1 * nc,
                             0.0, tmp_aj_vb1.data() + b * (rh * nc * n1 * nc), rh);
                  if (offdiag) {
                    call_dgemm("T", "T", rh, nc * n3 * nc, n1,
                               0.5, M_xa_airj_.data() + o1, nv, t10_b, nc * n3 * nc,
                               0.0, tmp_aj_vb3.data() + b * (rh * nc * n3 * nc), rh);
                  }
                }
                if (rxh > 0) {
                  call_dgemm("N", "N", nc * n1, 1, nc * n3,
                             0.5, t01_b, nc * n1, F_ca_.data() + nc * o3, nc * n3,
                             1.0, tmp_sca_vb1.data() + b * (nc * n1), nc * n1);
                  if (offdiag) {
                    call_dgemm("N", "N", nc * n3, 1, nc * n1,
                               0.5, t10_b, nc * n3, F_ca_.data() + nc * o1, nc * n1,
                               1.0, tmp_sca_vb3.data() + b * (nc * n3), nc * n3);
                  }
                }
              }
            }
            // Flush Group 1b cross-tile accumulators with ONE lock per vb across all B!
            if (rh > 0 || rxh > 0) {
              {
                std::lock_guard<std::mutex> lk(vb_locks[vb1]);
                if (rh > 0) {
                  double* dv = yr_airj_v[vb1].data();
                  const size_t tot = tmp_aj_vb1.size();
                  for (size_t k = 0; k < tot; ++k) dv[k] += tmp_aj_vb1[k];
                }
                if (rxh > 0) {
                  double* sv = s_ca_v[vb1].data();
                  const size_t tot = tmp_sca_vb1.size();
                  for (size_t k = 0; k < tot; ++k) sv[k] += tmp_sca_vb1[k];
                }
              }
              if (offdiag) {
                std::lock_guard<std::mutex> lk(vb_locks[vb3]);
                if (rh > 0) {
                  double* dv = yr_airj_v[vb3].data();
                  const size_t tot = tmp_aj_vb3.size();
                  for (size_t k = 0; k < tot; ++k) dv[k] += tmp_aj_vb3[k];
                }
                if (rxh > 0) {
                  double* sv = s_ca_v[vb3].data();
                  const size_t tot = tmp_sca_vb3.size();
                  for (size_t k = 0; k < tot; ++k) sv[k] += tmp_sca_vb3[k];
                }
              }
            }
          }

          // 2.3 Group 2: arbs <-> arbi (B-widened BLAS-3 DGEMMs!)
          if (rx > 0 && rxx > 0) {
            if (fuse_fcx_arbs_arbi_) {
              auto& tmp_y = ts.aux0;
              tmp_y.resize(rx * nc * n13B);
              call_dgemm("N", "N", rx * nc, n13B, rxx, 1.0, W_arbs_arbi_.data(), rx * nc,
                         dx_arbs01.data(), rxx, 0.0, tmp_y.data(), rx * nc);
              for (size_t b = 0; b < B; ++b) {
                const double* ty_b = tmp_y.data() + b * (rx * nc * n13);
                double* ybi_b = yr_arbi01.data() + b * arbi_sz;
                for (size_t j3 = 0; j3 < n3; ++j3)
                  for (size_t i2 = 0; i2 < nc; ++i2)
                    for (size_t j1 = 0; j1 < n1; ++j1) {
                      const double* sp = ty_b + rx * (i2 + nc * (j1 + n1 * j3));
                      double* dp = ybi_b + rx * (j1 + n1 * (i2 + nc * j3));
                      for (size_t mu = 0; mu < rx; ++mu) dp[mu] += sp[mu];
                    }
              }
              if (offdiag) {
                call_dgemm("N", "N", rx * nc, n13B, rxx, 1.0, W_arbs_arbi_.data(), rx * nc,
                           dx_arbs10.data(), rxx, 0.0, tmp_y.data(), rx * nc);
                for (size_t b = 0; b < B; ++b) {
                  const double* ty_b = tmp_y.data() + b * (rx * nc * n13);
                  double* ybi_b = yr_arbi10.data() + b * arbi_sz;
                  for (size_t j1 = 0; j1 < n1; ++j1)
                    for (size_t i2 = 0; i2 < nc; ++i2)
                      for (size_t j3 = 0; j3 < n3; ++j3) {
                        const double* sp = ty_b + rx * (i2 + nc * (j3 + n3 * j1));
                        double* dp = ybi_b + rx * (j3 + n3 * (i2 + nc * j1));
                        for (size_t mu = 0; mu < rx; ++mu) dp[mu] += sp[mu];
                      }
                }
              }
              auto& d01_rc = ts.aux1;
              auto& d10_rc = ts.aux2;
              auto& tmp_sw = ts.aux3;
              d01_rc.resize(rx * nc * n13B);
              for (size_t b = 0; b < B; ++b) {
                const double* dbi_b = dx_arbi01.data() + b * arbi_sz;
                double* drc_b = d01_rc.data() + b * (rx * nc * n13);
                for (size_t j3 = 0; j3 < n3; ++j3)
                  for (size_t j1 = 0; j1 < n1; ++j1)
                    for (size_t i2 = 0; i2 < nc; ++i2)
                      std::copy_n(dbi_b + rx * (j1 + n1 * (i2 + nc * j3)), rx,
                                  drc_b + rx * (i2 + nc * (j1 + n1 * j3)));
              }
              if (offdiag) {
                d10_rc.resize(rx * nc * n13B);
                for (size_t b = 0; b < B; ++b) {
                  const double* dbi_b = dx_arbi10.data() + b * arbi_sz;
                  double* drc_b = d10_rc.data() + b * (rx * nc * n13);
                  for (size_t j1 = 0; j1 < n1; ++j1)
                    for (size_t j3 = 0; j3 < n3; ++j3)
                      for (size_t i2 = 0; i2 < nc; ++i2)
                        std::copy_n(dbi_b + rx * (j3 + n3 * (i2 + nc * j1)), rx,
                                    drc_b + rx * (i2 + nc * (j3 + n3 * j1)));
                }
              }
              call_dgemm("T", "N", rxx, n13B, rx * nc, 0.5, W_arbs_arbi_.data(), rx * nc,
                         d01_rc.data(), rx * nc, 1.0, yr_arbs01.data(), rxx);
              tmp_sw.resize(rxx * n13B);
              if (offdiag) {
                call_dgemm("T", "N", rxx, n13B, rx * nc, 0.5, W_arbs_arbi_sw_.data(), rx * nc,
                           d10_rc.data(), rx * nc, 0.0, tmp_sw.data(), rxx);
                for (size_t b = 0; b < B; ++b) {
                  const double* sw_b = tmp_sw.data() + b * arbs_sz;
                  double* ybs_b = yr_arbs01.data() + b * arbs_sz;
                  for (size_t j3 = 0; j3 < n3; ++j3)
                    for (size_t j1 = 0; j1 < n1; ++j1) {
                      const double* sp = sw_b + rxx * (j3 + n3 * j1);
                      double* dp = ybs_b + rxx * (j1 + n1 * j3);
                      for (size_t nu = 0; nu < rxx; ++nu) dp[nu] += sp[nu];
                    }
                }
                call_dgemm("T", "N", rxx, n13B, rx * nc, 0.5, W_arbs_arbi_.data(), rx * nc,
                           d10_rc.data(), rx * nc, 1.0, yr_arbs10.data(), rxx);
                call_dgemm("T", "N", rxx, n13B, rx * nc, 0.5, W_arbs_arbi_sw_.data(), rx * nc,
                           d01_rc.data(), rx * nc, 0.0, tmp_sw.data(), rxx);
                for (size_t b = 0; b < B; ++b) {
                  const double* sw_b = tmp_sw.data() + b * arbs_sz;
                  double* ybs_b = yr_arbs10.data() + b * arbs_sz;
                  for (size_t j1 = 0; j1 < n1; ++j1)
                    for (size_t j3 = 0; j3 < n3; ++j3) {
                      const double* sp = sw_b + rxx * (j1 + n1 * j3);
                      double* dp = ybs_b + rxx * (j3 + n3 * j1);
                      for (size_t nu = 0; nu < rxx; ++nu) dp[nu] += sp[nu];
                    }
                }
              } else {
                call_dgemm("T", "N", rxx, n13B, rx * nc, 0.5, W_arbs_arbi_sw_.data(), rx * nc,
                           d01_rc.data(), rx * nc, 0.0, tmp_sw.data(), rxx);
                for (size_t b = 0; b < B; ++b) {
                  const double* sw_b = tmp_sw.data() + b * arbs_sz;
                  double* ybs_b = yr_arbs01.data() + b * arbs_sz;
                  for (size_t j3 = 0; j3 < n3; ++j3)
                    for (size_t j1 = 0; j1 < n1; ++j1) {
                      const double* sp = sw_b + rxx * (j3 + n1 * j1);
                      double* dp = ybs_b + rxx * (j1 + n1 * j3);
                      for (size_t nu = 0; nu < rxx; ++nu) dp[nu] += sp[nu];
                    }
                }
              }
            } else {
              // Large-c factored path (B-widened K_arbs_arbi DGEMMs!)
              auto fwd_batch = [&](const double* da_bs, double* yr_bi, size_t na_l, size_t nb_l) {
                const size_t nab = na_l * nb_l;
                auto& tu = ts.aux0;
                auto& tc = ts.aux1;
                tu.resize(rxa * nab * B);
                tc.resize(rx * nc);
                call_dgemm("N", "N", rxa, nab * B, rxx, 1.0, K_arbs_arbi_.data(), rxa, da_bs, rxx,
                           0.0, tu.data(), rxa);
                for (size_t b = 0; b < B; ++b) {
                  const double* tu_b = tu.data() + b * (rxa * nab);
                  double* ybi_b = yr_bi + b * arbi_sz;
                  for (size_t jb = 0; jb < nb_l; ++jb) {
                    for (size_t ja = 0; ja < na_l; ++ja) {
                      call_dgemm("N", "T", rx, nc, na, 1.0, tu_b + rxa * (ja + na_l * jb), rx,
                                 F_cx_.data(), nc, 0.0, tc.data(), rx);
                      for (size_t i2 = 0; i2 < nc; ++i2) {
                        const double* sp = tc.data() + rx * i2;
                        double* dp = ybi_b + rx * (ja + na_l * (i2 + nc * jb));
                        for (size_t mu = 0; mu < rx; ++mu) dp[mu] += sp[mu];
                      }
                    }
                  }
                }
              };
              fwd_batch(dx_arbs01.data(), yr_arbi01.data(), n1, n3);
              if (offdiag) fwd_batch(dx_arbs10.data(), yr_arbi10.data(), n3, n1);

              auto build_S2_batch = [&](const double* da_bi, size_t na_l, size_t nb_l, std::vector<double>& S2_out) {
                const size_t nab = na_l * nb_l;
                S2_out.resize(rxa * nab * B);
                auto& tmp_c = ts.aux0;
                tmp_c.resize(rx * nc);
                for (size_t b = 0; b < B; ++b) {
                  const double* dbi_b = da_bi + b * arbi_sz;
                  double* s2_b = S2_out.data() + b * (rxa * nab);
                  for (size_t jb = 0; jb < nb_l; ++jb) {
                    for (size_t ja = 0; ja < na_l; ++ja) {
                      for (size_t i2 = 0; i2 < nc; ++i2)
                        std::copy_n(dbi_b + rx * (ja + na_l * (i2 + nc * jb)), rx, tmp_c.data() + rx * i2);
                      call_dgemm("N", "N", rx, na, nc, 1.0, tmp_c.data(), rx, F_cx_.data(), nc,
                                 0.0, s2_b + rxa * (ja + na_l * jb), rx);
                    }
                  }
                }
              };
              auto& s2_01 = ts.aux1;
              auto& s2_10 = ts.aux2;
              auto& tmp_sw = ts.aux3;
              build_S2_batch(dx_arbi01.data(), n1, n3, s2_01);
              if (offdiag) build_S2_batch(dx_arbi10.data(), n3, n1, s2_10);
              call_dgemm("T", "N", rxx, n13B, rxa, 0.5, K_arbs_arbi_.data(), rxa, s2_01.data(), rxa,
                         1.0, yr_arbs01.data(), rxx);
              tmp_sw.resize(rxx * n13B);
              const double* s2_partner = offdiag ? s2_10.data() : s2_01.data();
              call_dgemm("T", "N", rxx, n13B, rxa, 0.5, K_arbs_arbi_sw_.data(), rxa, s2_partner, rxa,
                         0.0, tmp_sw.data(), rxx);
              for (size_t b = 0; b < B; ++b) {
                const double* sw_b = tmp_sw.data() + b * arbs_sz;
                double* ybs_b = yr_arbs01.data() + b * arbs_sz;
                for (size_t j3 = 0; j3 < n3; ++j3)
                  for (size_t j1 = 0; j1 < n1; ++j1) {
                    const double* sp = sw_b + rxx * (j3 + n3 * j1);
                    double* dp = ybs_b + rxx * (j1 + n1 * j3);
                    for (size_t nu = 0; nu < rxx; ++nu) dp[nu] += sp[nu];
                  }
              }
              if (offdiag) {
                call_dgemm("T", "N", rxx, n13B, rxa, 0.5, K_arbs_arbi_.data(), rxa, s2_10.data(), rxa,
                           1.0, yr_arbs10.data(), rxx);
                call_dgemm("T", "N", rxx, n13B, rxa, 0.5, K_arbs_arbi_sw_.data(), rxa, s2_01.data(), rxa,
                           0.0, tmp_sw.data(), rxx);
                for (size_t b = 0; b < B; ++b) {
                  const double* sw_b = tmp_sw.data() + b * arbs_sz;
                  double* ybs_b = yr_arbs10.data() + b * arbs_sz;
                  for (size_t j1 = 0; j1 < n1; ++j1)
                    for (size_t j3 = 0; j3 < n3; ++j3) {
                      const double* sp = sw_b + rxx * (j1 + n1 * j3);
                      double* dp = ybs_b + rxx * (j3 + n3 * j1);
                      for (size_t nu = 0; nu < rxx; ++nu) dp[nu] += sp[nu];
                    }
                }
              }
            }
          }

          // 2.4 Group 6 (arbs <-> arst) across all B vectors
          if (rxx > 0 && rxxh > 0) {
            auto arst_to_arbs_b = [&](size_t vb_a, size_t oa, size_t na_l,
                                      size_t vb_b, size_t ob, size_t nb_l, double* yr_ab_all) {
              auto& tmp = ts.aux0;
              tmp.resize(rxx * nb_l);
              for (size_t b = 0; b < B; ++b) {
                double* yr_ab = yr_ab_all + b * arbs_sz;
                const double* t1_base = T_arst_arbs_1_v[vb_a].data() + b * (rxx * na * na_l);
                const double* t2_base = T_arst_arbs_2_v[vb_b].data() + b * (rxx * na * nb_l);
                for (size_t ja = 0; ja < na_l; ++ja) {
                  call_dgemm("N", "N", rxx, nb_l, na, 1.0, t1_base + rxx * na * ja, rxx,
                             F_xa_.data() + na * ob, na, 0.0, tmp.data(), rxx);
                  for (size_t jb = 0; jb < nb_l; ++jb) {
                    const double* sp = tmp.data() + rxx * jb;
                    double* dp = yr_ab + rxx * (ja + na_l * jb);
                    for (size_t nu = 0; nu < rxx; ++nu) dp[nu] += sp[nu];
                  }
                }
                for (size_t jb = 0; jb < nb_l; ++jb) {
                  call_dgemm("N", "N", rxx, na_l, na, 1.0, t2_base + rxx * na * jb, rxx,
                             F_xa_.data() + na * oa, na, 1.0, yr_ab + rxx * na_l * jb, rxx);
                }
              }
            };
            arst_to_arbs_b(vb1, o1, n1, vb3, o3, n3, yr_arbs01.data());
            if (offdiag) arst_to_arbs_b(vb3, o3, n3, vb1, o1, n1, yr_arbs10.data());

            auto arbs_to_tf_b = [&](size_t vb_a, size_t na_l, size_t ob, size_t nb_l, const double* da_ab_all) {
              auto& tmp = ts.aux0;
              tmp.resize(rxx * na_l * na * B);
              for (size_t b = 0; b < B; ++b) {
                call_dgemm("N", "T", rxx * na_l, na, nb_l, 2.0 * s05, da_ab_all + b * arbs_sz, rxx * na_l,
                           F_xa_.data() + na * ob, na, 0.0, tmp.data() + b * (rxx * na_l * na), rxx * na_l);
              }
              std::lock_guard<std::mutex> lk(vb_locks[vb_a]);
              for (size_t b = 0; b < B; ++b) {
                const double* tb = tmp.data() + b * (rxx * na_l * na);
                double* dst_base = T_arbs_f_v[vb_a].data() + b * (rxx * na * na_l);
                for (size_t ja = 0; ja < na_l; ++ja)
                  for (size_t k2 = 0; k2 < na; ++k2) {
                    const double* sp = tb + rxx * (ja + na_l * k2);
                    double* dp = dst_base + rxx * (k2 + na * ja);
                    for (size_t nu = 0; nu < rxx; ++nu) dp[nu] += sp[nu];
                  }
              }
            };
            arbs_to_tf_b(vb1, n1, o3, n3, dx_arbs01.data());
            if (offdiag) arbs_to_tf_b(vb3, n3, o1, n1, dx_arbs10.data());
          }

          // Scatter FINISHED y_arbs for all B vectors!
          for (size_t b = 0; b < B; ++b) {
            scatter_y_tile_3d(DenominatorView::SEC_ARBS, vb1, vb3, n1, n3, ev1, ev3, 1.0, 1.0, e0_,
                              x_arbs[b], yr_arbs01.data() + b * arbs_sz, y_arbs[b]);
            if (offdiag) {
              scatter_y_tile_3d(DenominatorView::SEC_ARBS, vb3, vb1, n3, n1, ev3, ev1, 1.0, 1.0, e0_,
                                x_arbs[b], yr_arbs10.data() + b * arbs_sz, y_arbs[b]);
            }
          }

          // 2.5 Group 4 (airs <-> arbi) across all B vectors
          if (rx > 0 && rxh > 0) {
            auto airs_to_arbi_b = [&](size_t vb_a, size_t oa, size_t na_l,
                                      size_t vb_b, size_t ob, size_t nb_l, double* yr_ab_all) {
              auto& tmp_b = ts.aux0;
              tmp_b.resize(rx * nb_l);
              for (size_t b = 0; b < B; ++b) {
                double* yr_ab = yr_ab_all + b * arbi_sz;
                const double* t_va = T_airs_arbi_v[vb_a].data() + b * ((2 * rxa) * nc * na_l);
                const double* t_vb = T_airs_arbi_v[vb_b].data() + b * ((2 * rxa) * nc * nb_l);
                for (size_t ja = 0; ja < na_l; ++ja) {
                  for (size_t i2 = 0; i2 < nc; ++i2) {
                    const double* tb_ptr = t_va + rxa + (2 * rxa) * (i2 + nc * ja);
                    call_dgemm("N", "N", rx, nb_l, na, 1.0, tb_ptr, rx,
                               F_xa_.data() + na * ob, na, 0.0, tmp_b.data(), rx);
                    for (size_t jb = 0; jb < nb_l; ++jb) {
                      const double* sp = tmp_b.data() + rx * jb;
                      double* dp = yr_ab + rx * (ja + na_l * (i2 + nc * jb));
                      for (size_t mu = 0; mu < rx; ++mu) dp[mu] += sp[mu];
                    }
                  }
                }
                for (size_t jb = 0; jb < nb_l; ++jb) {
                  for (size_t i2 = 0; i2 < nc; ++i2) {
                    const double* ta_ptr = t_vb + (2 * rxa) * (i2 + nc * jb);
                    call_dgemm("N", "N", rx, na_l, na, 1.0, ta_ptr, rx,
                               F_xa_.data() + na * oa, na, 1.0, yr_ab + rx * na_l * (i2 + nc * jb), rx);
                  }
                }
              }
            };
            airs_to_arbi_b(vb1, o1, n1, vb3, o3, n3, yr_arbi01.data());
            if (offdiag) airs_to_arbi_b(vb3, o3, n3, vb1, o1, n1, yr_arbi10.data());

            auto arbi_to_airs_b = [&](size_t vb_a, size_t oa, size_t na_l,
                                      size_t vb_b, size_t ob, size_t nb_l, const double* da_ab_all) {
              {
                auto& sb_loc = ts.aux0;
                sb_loc.resize(rx * na_l * nc * na * B);
                for (size_t b = 0; b < B; ++b) {
                  call_dgemm("N", "T", rx * na_l * nc, na, nb_l, 1.0, da_ab_all + b * arbi_sz, rx * na_l * nc,
                             F_xa_.data() + na * ob, na, 0.0, sb_loc.data() + b * (rx * na_l * nc * na), rx * na_l * nc);
                }
                std::lock_guard<std::mutex> lk(vb_locks[vb_a]);
                for (size_t b = 0; b < B; ++b) {
                  const double* sbb = sb_loc.data() + b * (rx * na_l * nc * na);
                  double* dst_vb = S_arbi_airs_v[vb_a].data() + b * ((2 * rxa) * nc * na_l);
                  for (size_t ja = 0; ja < na_l; ++ja)
                    for (size_t i2 = 0; i2 < nc; ++i2) {
                      double* dst = dst_vb + rxa + (2 * rxa) * (i2 + nc * ja);
                      for (size_t u = 0; u < na; ++u) {
                        const double* sp = sbb + rx * (ja + na_l * (i2 + nc * u));
                        double* dp = dst + rx * u;
                        for (size_t mu = 0; mu < rx; ++mu) dp[mu] += sp[mu];
                      }
                    }
                }
              }
              {
                auto& sa_loc = ts.aux1;
                sa_loc.resize(rxa * nc * nb_l * B);
                for (size_t b = 0; b < B; ++b) {
                  const double* dab = da_ab_all + b * arbi_sz;
                  double* sab = sa_loc.data() + b * (rxa * nc * nb_l);
                  for (size_t jb = 0; jb < nb_l; ++jb) {
                    for (size_t i2 = 0; i2 < nc; ++i2) {
                      const double* src = dab + rx * na_l * (i2 + nc * jb);
                      call_dgemm("N", "T", rx, na, na_l, 1.0, src, rx,
                                 F_xa_.data() + na * oa, na, 0.0, sab + rxa * (i2 + nc * jb), rx);
                    }
                  }
                }
                std::lock_guard<std::mutex> lk(vb_locks[vb_b]);
                for (size_t b = 0; b < B; ++b) {
                  const double* sab = sa_loc.data() + b * (rxa * nc * nb_l);
                  double* dst_vb = S_arbi_airs_v[vb_b].data() + b * ((2 * rxa) * nc * nb_l);
                  for (size_t jb = 0; jb < nb_l; ++jb)
                    for (size_t i2 = 0; i2 < nc; ++i2) {
                      double* dst = dst_vb + (2 * rxa) * (i2 + nc * jb);
                      const double* sp = sab + rxa * (i2 + nc * jb);
                      for (size_t k = 0; k < rxa; ++k) dst[k] += sp[k];
                    }
                }
              }
            };
            arbi_to_airs_b(vb1, o1, n1, vb3, o3, n3, dx_arbi01.data());
            if (offdiag) arbi_to_airs_b(vb3, o3, n3, vb1, o1, n1, dx_arbi10.data());
          }

          // 2.6 Group 6 (arst <-> arbi) across all B vectors
          if (rx > 0 && rxxh > 0) {
            auto arst_arbi_b = [&](size_t vb_a, size_t oa, size_t na_l,
                                   size_t vb_b, size_t ob, size_t nb_l,
                                   const double* da_ab_all, double* yr_ab_all) {
              auto& ta = ts.aux0;
              auto& tb = ts.aux1;
              ta.assign(rx * na_l * B, 0.0);
              tb.assign(rx * nb_l * B, 0.0);
              for (size_t b = 0; b < B; ++b) {
                const double* da_ab = da_ab_all + b * arbi_sz;
                double* yr_ab = yr_ab_all + b * arbi_sz;
                const double* qa_v = q_arbi_v[vb_a].data() + b * (rx * na_l);
                const double* qb_v = q_arbi_v[vb_b].data() + b * (rx * nb_l);
                for (size_t jb = 0; jb < nb_l; ++jb) {
                  const double* qb = qb_v + rx * jb;
                  for (size_t i2 = 0; i2 < nc; ++i2) {
                    const double f2b = 2.0 * F_ca_[i2 + nc * (ob + jb)];
                    for (size_t ja = 0; ja < na_l; ++ja) {
                      const double f1a = F_ca_[i2 + nc * (oa + ja)];
                      const double* qa = qa_v + rx * ja;
                      double* dp = yr_ab + rx * (ja + na_l * (i2 + nc * jb));
                      for (size_t mu = 0; mu < rx; ++mu)
                        dp[mu] += f2b * qa[mu] - f1a * qb[mu];
                    }
                  }
                }
                call_dgemm("N", "N", rx * na_l, 1, nc * nb_l, 2.0, da_ab, rx * na_l,
                           F_ca_.data() + nc * ob, nc * nb_l, 0.0, ta.data() + b * (rx * na_l), rx * na_l);
                double* tb_b = tb.data() + b * (rx * nb_l);
                for (size_t jb = 0; jb < nb_l; ++jb) {
                  double* tbp = tb_b + rx * jb;
                  for (size_t i2 = 0; i2 < nc; ++i2)
                    for (size_t ja = 0; ja < na_l; ++ja) {
                      const double f1a = F_ca_[i2 + nc * (oa + ja)];
                      const double* sp = da_ab + rx * (ja + na_l * (i2 + nc * jb));
                      for (size_t mu = 0; mu < rx; ++mu) tbp[mu] -= f1a * sp[mu];
                    }
                }
              }
              {
                std::lock_guard<std::mutex> lk(vb_locks[vb_a]);
                double* dst = t_arbi_ca_v[vb_a].data();
                const size_t tot = ta.size();
                for (size_t k = 0; k < tot; ++k) dst[k] += ta[k];
              }
              {
                std::lock_guard<std::mutex> lk(vb_locks[vb_b]);
                double* dst = t_arbi_ca_v[vb_b].data();
                const size_t tot = tb.size();
                for (size_t k = 0; k < tot; ++k) dst[k] += tb[k];
              }
            };
            arst_arbi_b(vb1, o1, n1, vb3, o3, n3, dx_arbi01.data(), yr_arbi01.data());
            if (offdiag) arst_arbi_b(vb3, o3, n3, vb1, o1, n1, dx_arbi10.data(), yr_arbi10.data());
          }

          // 2.7 Scatter FINISHED y_arbi (G_arbi^{-1} + diag) for all B vectors!
          for (size_t b = 0; b < B; ++b) {
            scatter_y_arbi_vpair(vb1, vb3, x_arbi[b], y_arbi[b],
                                 yr_arbi01.data() + b * arbi_sz,
                                 offdiag ? (yr_arbi10.data() + b * arbi_sz) : (yr_arbi01.data() + b * arbi_sz),
                                 /*add_diag=*/true);
          }
        });
      }
      // Implicit barrier: Stage 2 complete!

      // =====================================================================
      // STAGE 3: Finish airj (ALL 4 edges + G_airj^{-1}) & feed risj, airs, rist!
      // =====================================================================
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (size_t vb1 = 0; vb1 < nvblk; ++vb1) {
        if (exc.has_exception()) continue;
        exc.run([&]() {
          const size_t n1 = ax_v_.sz[vb1], o1 = ax_v_.off[vb1];
          const double* ev1 = eig_v_.data() + o1;
          if (rh == 0) {
            const auto& slices = interm_slices_[DenominatorView::SEC_AIRJ];
            const auto& tm = tmap_[DenominatorView::SEC_AIRJ];
            for (size_t b = 0; b < B; ++b)
              for (size_t cb2 = 0; cb2 < ncblk; ++cb2)
                for (size_t cb0 = 0; cb0 < ncblk; ++cb0)
                  for (size_t is = 0; is < slices.size(); ++is)
                    std::fill_n(y_airj[b] + tm.off4(slices[is].b0, cb0, vb1, cb2),
                                slices[is].n0 * ax_c_.sz[cb0] * n1 * ax_c_.sz[cb2], 0.0);
            return;
          }
          const size_t aj_sz = rh * nc * n1 * nc;

          // 3a & 3b: risj <-> airj
          if (rhh > 0) {
            tbuf0.resize(rh * n1);
            tbuf1.resize(rh * nc * na * B);
            for (size_t cb2 = 0; cb2 < ncblk; ++cb2) {
              const size_t n2c = ax_c_.sz[cb2], o2c = ax_c_.off[cb2];
              for (size_t b = 0; b < B; ++b) {
                const double* t_cb = T_risj_airj_c[cb2].data() + b * (rha * nc * n2c);
                double* yr_aj = yr_airj_v[vb1].data() + b * aj_sz;
                for (size_t j2 = 0; j2 < n2c; ++j2) {
                  const size_t i2 = o2c + j2;
                  for (size_t i0 = 0; i0 < nc; ++i0) {
                    call_dgemm("N", "N", rh, n1, na, 1.0, t_cb + rha * (i0 + nc * j2), rh,
                               F_xa_.data() + na * o1, na, 0.0, tbuf0.data(), rh);
                    for (size_t j1 = 0; j1 < n1; ++j1) {
                      const double* sp = tbuf0.data() + rh * j1;
                      double* dp = yr_aj + rh * (i0 + nc * (j1 + n1 * i2));
                      for (size_t mu = 0; mu < rh; ++mu) dp[mu] += sp[mu];
                    }
                  }
                }
              }
              // 3b: airj -> S3_risj_c[cb2] (BLAS DGEMM per i2, ONE lock per cb2 across all B!)
              tbuf2.assign(rha * nc * n2c * B, 0.0);
              for (size_t b = 0; b < B; ++b) {
                const double* dx_aj = dx_airj_v[vb1].data() + b * aj_sz;
                double* s3_b = tbuf2.data() + b * (rha * nc * n2c);
                for (size_t j2 = 0; j2 < n2c; ++j2) {
                  const size_t i2 = o2c + j2;
                  const double* dx_i2 = dx_aj + rh * nc * n1 * i2;
                  call_dgemm("N", "T", rh * nc, na, n1, 1.0, dx_i2, rh * nc,
                             F_xa_.data() + na * o1, na, 0.0, tbuf1.data(), rh * nc);
                  for (size_t i0 = 0; i0 < nc; ++i0) {
                    double* dst = s3_b + rha * (i0 + nc * j2);
                    for (size_t u = 0; u < na; ++u) {
                      const double* sp = tbuf1.data() + rh * (i0 + nc * u);
                      double* dp = dst + rh * u;
                      for (size_t mu = 0; mu < rh; ++mu) dp[mu] += sp[mu];
                    }
                  }
                }
              }
              std::lock_guard<std::mutex> lk(cb_locks[cb2]);
              double* dst = S3_risj_c[cb2].data();
              const size_t tot = tbuf2.size();
              for (size_t k = 0; k < tot; ++k) dst[k] += tbuf2[k];
            }
          }

          // 5a & 5b: airs <-> airj
          if (rxh > 0) {
            tbuf0.resize(rh * nc);
            tbuf1.resize(rh * nc);
            for (size_t b = 0; b < B; ++b) {
              const double* dx_aj = dx_airj_v[vb1].data() + b * aj_sz;
              double* yr_aj = yr_airj_v[vb1].data() + b * aj_sz;
              const double* t_vb = T_airs_airj_v[vb1].data() + b * ((2 * rha) * nc * n1);
              double* s_vb = S_airj_airs_v[vb1].data() + b * ((2 * rha) * nc * n1);
              for (size_t j1 = 0; j1 < n1; ++j1) {
                for (size_t i0 = 0; i0 < nc; ++i0) {
                  const double* ta_ptr = t_vb + (2 * rha) * (i0 + nc * j1);
                  const double* tb_ptr = ta_ptr + rha;
                  call_dgemm("N", "T", rh, nc, na, 1.0, ta_ptr, rh, F_cx_.data(), nc, 0.0, tbuf0.data(), rh);
                  for (size_t i2 = 0; i2 < nc; ++i2) {
                    const double* sp = tbuf0.data() + rh * i2;
                    double* dp = yr_aj + rh * (i0 + nc * (j1 + n1 * i2));
                    for (size_t mu = 0; mu < rh; ++mu) dp[mu] += sp[mu];
                  }
                  call_dgemm("N", "T", rh, nc, na, 1.0, tb_ptr, rh, F_cx_.data(), nc,
                             1.0, yr_aj + rh * nc * (j1 + n1 * i0), rh);
                }
                for (size_t i0 = 0; i0 < nc; ++i0) {
                  double* sa_dst = s_vb + (2 * rha) * (i0 + nc * j1);
                  double* sb_dst = sa_dst + rha;
                  for (size_t i2 = 0; i2 < nc; ++i2)
                    std::copy_n(dx_aj + rh * (i0 + nc * (j1 + n1 * i2)), rh, tbuf1.data() + rh * i2);
                  call_dgemm("N", "N", rh, na, nc, 1.0, tbuf1.data(), rh, F_cx_.data(), nc, 0.0, sa_dst, rh);
                  const double* dx_col = dx_aj + rh * nc * (j1 + n1 * i0);
                  call_dgemm("N", "N", rh, na, nc, 1.0, dx_col, rh, F_cx_.data(), nc, 0.0, sb_dst, rh);
                }
              }
            }
          }

          // 7b-iii & 7a-iii: rist <-> airj (gather q_airj per b, accumulate t_airj_ca_c[cb2]!)
          if (rxhh > 0) {
            tbuf0.resize(rh * nc);
            for (size_t cb2 = 0; cb2 < ncblk; ++cb2) {
              const size_t n2c = ax_c_.sz[cb2], o2c = ax_c_.off[cb2];
              tbuf1.assign(rh * n2c * B, 0.0);
              for (size_t b = 0; b < B; ++b) {
                // Gather full q_airj(rh x nc) for vector b into tbuf0
                for (size_t cbi = 0; cbi < ncblk; ++cbi) {
                  const size_t nic = ax_c_.sz[cbi], oic = ax_c_.off[cbi];
                  std::copy_n(q_airj_c[cbi].data() + b * (rh * nic), rh * nic, tbuf0.data() + rh * oic);
                }
                const double* dx_aj = dx_airj_v[vb1].data() + b * aj_sz;
                double* yr_aj = yr_airj_v[vb1].data() + b * aj_sz;
                double* t2_b = tbuf1.data() + b * (rh * n2c);
                for (size_t j2 = 0; j2 < n2c; ++j2) {
                  const size_t i2 = o2c + j2;
                  const double* q2 = tbuf0.data() + rh * i2;
                  double* t2 = t2_b + rh * j2;
                  for (size_t j1 = 0; j1 < n1; ++j1) {
                    const size_t ga1 = o1 + j1;
                    for (size_t i0 = 0; i0 < nc; ++i0) {
                      const double f0 = F_ca_[i0 + nc * ga1];
                      const double f2 = F_ca_[i2 + nc * ga1];
                      const double* q0 = tbuf0.data() + rh * i0;
                      double* dp = yr_aj + rh * (i0 + nc * (j1 + n1 * i2));
                      const double* sp0 = dx_aj + rh * (i0 + nc * (j1 + n1 * i2));
                      const double* sp1 = dx_aj + rh * (i2 + nc * (j1 + n1 * i0));
                      for (size_t mu = 0; mu < rh; ++mu) {
                        dp[mu] += 2.0 * f0 * q2[mu] - f2 * q0[mu];
                        t2[mu] += f0 * (2.0 * sp0[mu] - sp1[mu]);
                      }
                    }
                  }
                }
              }
              std::lock_guard<std::mutex> lk(cb_locks[cb2]);
              double* dst = t_airj_ca_c[cb2].data();
              const size_t tot = tbuf1.size();
              for (size_t k = 0; k < tot; ++k) dst[k] += tbuf1[k];
            }
          }

          // Scatter FINISHED y_airj (G_airj^{-1} + diag) for all B vectors!
          constexpr double c23 = 2.0 / 3.0;
          constexpr double c13 = 1.0 / 3.0;
          const auto& slices = interm_slices_[DenominatorView::SEC_AIRJ];
          const auto& tm = tmap_[DenominatorView::SEC_AIRJ];
          const double* phir = phi_ret_[DenominatorView::SEC_AIRJ].data();
          for (size_t b = 0; b < B; ++b) {
            const double* yr_aj = yr_airj_v[vb1].data() + b * aj_sz;
            for (size_t cb2 = 0; cb2 < ncblk; ++cb2) {
              const size_t n2c = ax_c_.sz[cb2], o2c = ax_c_.off[cb2];
              for (size_t cb0 = 0; cb0 < ncblk; ++cb0) {
                const size_t n0c = ax_c_.sz[cb0], o0c = ax_c_.off[cb0];
                for (size_t is = 0; is < slices.size(); ++is) {
                  const IntermBlockSlice& sl = slices[is];
                  const size_t off = tm.off4(sl.b0, cb0, vb1, cb2);
                  const double* xblk = x_airj[b] + off;
                  double* yblk = y_airj[b] + off;
                  const size_t n0 = sl.n0;
                  if (!sl.has_any_ret) {
                    std::fill_n(yblk, n0 * n0c * n1 * n2c, 0.0);
                    continue;
                  }
                  for (size_t j2 = 0; j2 < n2c; ++j2) {
                    const double e2 = -eig_c_[o2c + j2] - e0_;
                    const size_t ic2 = o2c + j2;
                    for (size_t j1 = 0; j1 < n1; ++j1) {
                      const double e21 = e2 + ev1[j1];
                      for (size_t j0c = 0; j0c < n0c; ++j0c) {
                        const double eo = e21 - eig_c_[o0c + j0c];
                        const size_t ic0 = o0c + j0c;
                        const size_t blk_col = j0c + n0c * (j1 + n1 * j2);
                        const double* xcol = xblk + n0 * blk_col;
                        double* ycol = yblk + n0 * blk_col;
                        const double* p0 = yr_aj + rh * (ic0 + nc * (j1 + n1 * ic2));
                        const double* p1 = yr_aj + rh * (ic2 + nc * (j1 + n1 * ic0));
                        for (size_t j0 = 0; j0 < n0; ++j0) {
                          const size_t rr = sl.local_to_ret[j0];
                          if (rr != kNullIdx) {
                            const double d = eo + phir[rr];
                            ycol[j0] = (d * d + shift2_) * xcol[j0] + c23 * p0[rr] + c13 * p1[rr];
                          } else {
                            ycol[j0] = 0.0;
                          }
                        }
                      }
                    }
                  }
                }
              }
            }
          }
        });
      }

      // Compute Y3_a_c and Y3_b_c via B-widened BLAS-3 DGEMMs in parallel over cb!
      if (rh > 0 && rhh > 0) {
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (size_t cb = 0; cb < ncblk; ++cb) {
          if (exc.has_exception()) continue;
          exc.run([&]() {
            const size_t cols = nc * ax_c_.sz[cb] * B;
            call_dgemm("T", "N", rhh, cols, rha, 0.5, K_risj_airj_.data(), rha,
                       S3_risj_c[cb].data(), rha, 0.0, Y3_a_c[cb].data(), rhh);
            call_dgemm("T", "N", rhh, cols, rha, 0.5, K_risj_airj_sw_.data(), rha,
                       S3_risj_c[cb].data(), rha, 0.0, Y3_b_c[cb].data(), rhh);
          });
        }
      }

      // =====================================================================
      // STAGE 4: FINALIZE arst, airs, rist, risj via B-widened BLAS-3 DGEMMs!
      // =====================================================================
#ifdef _OPENMP
      #pragma omp for schedule(static) nowait
#endif
      for (size_t vb = 0; vb < nvblk; ++vb) {
        if (exc.has_exception()) continue;
        exc.run([&]() {
          const size_t n1 = ax_v_.sz[vb], o1 = ax_v_.off[vb];
          const size_t n1B = n1 * B;
          if (rxxh > 0) {
            if (rxx > 0) {
              call_dgemm("T", "N", nsq, na * n1B, rxx, 1.0, Y_xx_.data(), rxx,
                         T_arbs_f_v[vb].data(), rxx, 1.0, U_arst_v[vb].data(), nsq);
            }
            double* y_a = yr_arst_v[vb].data();
            call_dgemm("N", "N", rxxh, n1B, a3, 1.0, Z_xxh_.data(), rxxh,
                       U_arst_v[vb].data(), a3, 0.0, y_a, rxxh);
            call_dgemm("N", "N", rxxh, n1B, na, 1.0, W_tr_xxh_.data(), rxxh,
                       v_tr_arst_v[vb].data(), na, 1.0, y_a, rxxh);
            if (rx > 0) {
              call_dgemm("N", "N", rxxh, n1B, rx, 1.0, W_arbi_arst_.data(), rxxh,
                         t_arbi_ca_v[vb].data(), rx, 1.0, y_a, rxxh);
            }
          }
          for (size_t b = 0; b < B; ++b) {
            scatter_y_tile_2d(DenominatorView::SEC_ARST, vb, n1, eig_v_.data() + o1, 1.0, e0_,
                              x_arst[b], yr_arst_v[vb].data() + b * (rxxh * n1), y_arst[b]);
          }

          if (rxh > 0) {
            const size_t ncols = nc * n1B;
            double* ya = yr_airs_v[vb].data();
            const double* sc = s_ca_v[vb].data();
            for (size_t col = 0; col < ncols; ++col) {
              const double sv = sc[col];
              double* dp = ya + rxh * col;
              for (size_t nu = 0; nu < rxh; ++nu) dp[nu] += v_airs_aibj_[nu] * sv;
            }
            if (rx > 0) {
              call_dgemm("T", "N", rxh, ncols, 2 * rxa, 1.0, K_airs_arbi_.data(), 2 * rxa,
                         S_arbi_airs_v[vb].data(), 2 * rxa, 1.0, ya, rxh);
            }
            if (rh > 0) {
              call_dgemm("T", "N", rxh, ncols, 2 * rha, 1.0, K_airs_airj_.data(), 2 * rha,
                         S_airj_airs_v[vb].data(), 2 * rha, 1.0, ya, rxh);
            }
          }
          for (size_t b = 0; b < B; ++b) {
            const double* ya_b = yr_airs_v[vb].data() + b * (rxh * nc * n1);
            for (size_t cb0 = 0; cb0 < ncblk; ++cb0) {
              const size_t n0c = ax_c_.sz[cb0], o0c = ax_c_.off[cb0];
              tbuf0.resize(rxh * n0c * n1);
              if (rxh > 0) {
                for (size_t j1 = 0; j1 < n1; ++j1)
                  for (size_t j0 = 0; j0 < n0c; ++j0)
                    std::copy_n(ya_b + rxh * ((o0c + j0) + nc * j1), rxh,
                                tbuf0.data() + rxh * (j0 + n0c * j1));
              }
              scatter_y_tile_3d(DenominatorView::SEC_AIRS, cb0, vb, n0c, n1,
                                eig_c_.data() + o0c, eig_v_.data() + o1, -1.0, 1.0, e0_,
                                x_airs[b], tbuf0.data(), y_airs[b]);
            }
          }
        });
      }

#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (size_t cb = 0; cb < ncblk; ++cb) {
        if (exc.has_exception()) continue;
        exc.run([&]() {
          const size_t n2c = ax_c_.sz[cb], o2c = ax_c_.off[cb];
          const size_t n2cB = n2c * B;
          if (rxhh > 0) {
            double* yr = yr_rist_c[cb].data();
            call_dgemm("N", "N", rxhh, n2cB, a3, 1.0, Z_xhh_.data(), rxhh,
                       U_rist_c[cb].data(), a3, 0.0, yr, rxhh);
            call_dgemm("N", "N", rxhh, n2cB, na, 1.0, W_tr_xhh_risj_.data(), rxhh,
                       v_tr_rist_c[cb].data(), na, 1.0, yr, rxhh);
            if (rh > 0) {
              call_dgemm("N", "N", rxhh, n2cB, rh, 1.0, W_airj_rist_.data(), rxhh,
                         t_airj_ca_c[cb].data(), rh, 1.0, yr, rxhh);
            }
          }
          for (size_t b = 0; b < B; ++b) {
            scatter_y_tile_2d(DenominatorView::SEC_RIST, cb, n2c, eig_c_.data() + o2c, -1.0, e0_,
                              x_rist[b], yr_rist_c[cb].data() + b * (rxhh * n2c), y_rist[b]);
            const double* yr_b = yr_risj_c[cb].data() + b * (rhh * nc * n2c);
            const double* ya_b = (rh > 0) ? (Y3_a_c[cb].data() + b * (rhh * nc * n2c)) : nullptr;
            for (size_t cb0 = 0; cb0 < ncblk; ++cb0) {
              const size_t n0c = ax_c_.sz[cb0], o0c = ax_c_.off[cb0];
              const double* yb_b = (rh > 0) ? (Y3_b_c[cb0].data() + b * (rhh * nc * n0c)) : nullptr;
              tbuf0.resize(rhh * n0c * n2c);
              if (rhh > 0) {
                for (size_t j2 = 0; j2 < n2c; ++j2) {
                  const size_t i2 = o2c + j2;
                  for (size_t j0 = 0; j0 < n0c; ++j0) {
                    const size_t i0 = o0c + j0;
                    const double* yr_p = yr_b + rhh * (i0 + nc * j2);
                    double* dst = tbuf0.data() + rhh * (j0 + n0c * j2);
                    if (rh > 0) {
                      const double* ya_p = ya_b + rhh * (i0 + nc * j2);
                      const double* yb_p = yb_b + rhh * (i2 + nc * j0);
                      for (size_t nu = 0; nu < rhh; ++nu) dst[nu] = yr_p[nu] + ya_p[nu] + yb_p[nu];
                    } else {
                      std::copy_n(yr_p, rhh, dst);
                    }
                  }
                }
              }
              scatter_y_tile_3d(DenominatorView::SEC_RISJ, cb0, cb, n0c, n2c,
                                eig_c_.data() + o0c, eig_c_.data() + o2c, -1.0, -1.0, e0_,
                                x_risj[b], tbuf0.data(), y_risj[b]);
            }
          }
        });
      }
    }
    exc.rethrow_if_any();
  }

 public:
  // Wave 6 Multi-RHS pure-orthogonal operator evaluation:
  //   y_mts[k] = M (inv_norms[k] * x_mts[k])  for k = 0 .. K-1
  //   (streams all coupling matrices ONCE per chunk of <= 4 RHS in BLAS-3 DGEMMs!).
  void eval_residual_multi_rhs(const std::vector<MultiTensor_<double>*>& x_mts,
                               const std::vector<MultiTensor_<double>*>& y_mts,
                               const bool schur_mode,
                               const std::vector<double>& inv_norms = std::vector<double>()) const {
    if (!ready_) throw std::runtime_error("OrthogonalResidualContext::eval_residual_multi_rhs not initialized");
    if (x_mts.size() != y_mts.size())
      throw std::invalid_argument("OrthogonalResidualContext::eval_residual_multi_rhs size mismatch");
    const size_t K = x_mts.size();
    if (K == 0) return;
    if (K == 1) {
      const double inv0 = inv_norms.empty() ? 1.0 : inv_norms[0];
      apply(*x_mts[0], *y_mts[0], schur_mode, inv0);
      return;
    }
    constexpr size_t kMaxChunk = 4;
    for (size_t beg = 0; beg < K; beg += kMaxChunk) {
      const size_t B = std::min<size_t>(kMaxChunk, K - beg);
      if (B == 1) {
        const double inv0 = inv_norms.empty() ? 1.0 : inv_norms[beg];
        apply(*x_mts[beg], *y_mts[beg], schur_mode, inv0);
      } else {
        eval_residual_multi_rhs_chunk(x_mts, y_mts, schur_mode, inv_norms, beg, B);
      }
    }
  }

  // Exact <x | G * D | y> inner product (for orth_residual="check" adjoint identity <y|GD|Mx> == <My|GD|x>).
  // Works identically in both full 8-sector mode and 7-sector Schur mode!
  double gd_dot(const MultiTensor_<double>& x_mt,
                const MultiTensor_<double>& y_mt,
                const bool schur_mode) const {
    if (!ready_) throw std::runtime_error("OrthogonalResidualContext::gd_dot not initialized");
    const size_t nc = nc_;
    double total = 0.0;

    // 1. aibj (8I - 4P) * D when !schur_mode
    if (!schur_mode && x_mt.at(DenominatorView::SEC_AIBJ) && y_mt.at(DenominatorView::SEC_AIBJ)) {
      const double* xb = x_mt.at(DenominatorView::SEC_AIBJ)->storage_window().local_data();
      const double* yb = y_mt.at(DenominatorView::SEC_AIBJ)->storage_window().local_data();
      const auto& tm = tmap_[DenominatorView::SEC_AIBJ];
      for (size_t vb3 = 0; vb3 < ax_v_.nblk; ++vb3) {
        const size_t n3 = ax_v_.sz[vb3], o3 = ax_v_.off[vb3];
        for (size_t cb2 = 0; cb2 < ax_c_.nblk; ++cb2) {
          const size_t n2 = ax_c_.sz[cb2], o2 = ax_c_.off[cb2];
          for (size_t vb1 = 0; vb1 < ax_v_.nblk; ++vb1) {
            const size_t n1 = ax_v_.sz[vb1], o1 = ax_v_.off[vb1];
            for (size_t cb0 = 0; cb0 < ax_c_.nblk; ++cb0) {
              const size_t n0 = ax_c_.sz[cb0], o0 = ax_c_.off[cb0];
              const double* x0 = xb + tm.off4(cb0, vb1, cb2, vb3);
              const double* x1 = xb + tm.off4(cb0, vb3, cb2, vb1);
              const double* y0 = yb + tm.off4(cb0, vb1, cb2, vb3);
              for (size_t j3 = 0; j3 < n3; ++j3)
                for (size_t j2 = 0; j2 < n2; ++j2)
                  for (size_t j1 = 0; j1 < n1; ++j1) {
                    const double eo = eig_v_[o3 + j3] - eig_c_[o2 + j2] + eig_v_[o1 + j1];
                    const double* xp0 = x0 + n0 * (j1 + n1 * (j2 + n2 * j3));
                    const double* xp1 = x1 + n0 * (j3 + n3 * (j2 + n2 * j1));
                    const double* yp0 = y0 + n0 * (j1 + n1 * (j2 + n2 * j3));
                    for (size_t j0 = 0; j0 < n0; ++j0)
                      total += (8.0 * xp0[j0] - 4.0 * xp1[j0]) * (eo - eig_c_[o0 + j0]) * yp0[j0];
                  }
            }
          }
        }
      }
    }

    // 2. arbi: (2I - P_v) * D
    if (rdim_[DenominatorView::SEC_ARBI] > 0) {
      const int iext = DenominatorView::SEC_ARBI;
      const double* xb = x_mt.at(iext)->storage_window().local_data();
      const double* yb = y_mt.at(iext)->storage_window().local_data();
      const auto& slices = interm_slices_[iext];
      const auto& tm = tmap_[iext];
      const double* phir = phi_ret_[iext].data();
      for (size_t vb3 = 0; vb3 < ax_v_.nblk; ++vb3) {
        const size_t n3 = ax_v_.sz[vb3], o3 = ax_v_.off[vb3];
        for (size_t cb2 = 0; cb2 < ax_c_.nblk; ++cb2) {
          const size_t n2 = ax_c_.sz[cb2], o2 = ax_c_.off[cb2];
          for (size_t vb1 = 0; vb1 < ax_v_.nblk; ++vb1) {
            const size_t n1 = ax_v_.sz[vb1], o1 = ax_v_.off[vb1];
            for (size_t is = 0; is < slices.size(); ++is) {
              const IntermBlockSlice& sl = slices[is];
              if (!sl.has_any_ret) continue;
              const double* x0 = xb + tm.off4(sl.b0, vb1, cb2, vb3);
              const double* x1 = xb + tm.off4(sl.b0, vb3, cb2, vb1);
              const double* y0 = yb + tm.off4(sl.b0, vb1, cb2, vb3);
              const size_t n0 = sl.n0;
              for (size_t j3 = 0; j3 < n3; ++j3)
                for (size_t j2 = 0; j2 < n2; ++j2)
                  for (size_t j1 = 0; j1 < n1; ++j1) {
                    const double eo = eig_v_[o3 + j3] - eig_c_[o2 + j2] + eig_v_[o1 + j1] - e0_;
                    const double* xp0 = x0 + n0 * (j1 + n1 * (j2 + n2 * j3));
                    const double* xp1 = x1 + n0 * (j3 + n3 * (j2 + n2 * j1));
                    const double* yp0 = y0 + n0 * (j1 + n1 * (j2 + n2 * j3));
                    for (size_t j0 = 0; j0 < n0; ++j0) {
                      const size_t rr = sl.local_to_ret[j0];
                      if (rr != kNullIdx)
                        total += (2.0 * xp0[j0] - xp1[j0]) * (eo + phir[rr]) * yp0[j0];
                    }
                  }
            }
          }
        }
      }
    }

    // 3. airj: (2I - P_c) * D
    if (rdim_[DenominatorView::SEC_AIRJ] > 0) {
      const int iext = DenominatorView::SEC_AIRJ;
      const double* xb = x_mt.at(iext)->storage_window().local_data();
      const double* yb = y_mt.at(iext)->storage_window().local_data();
      const auto& slices = interm_slices_[iext];
      const auto& tm = tmap_[iext];
      const double* phir = phi_ret_[iext].data();
      for (size_t cb2 = 0; cb2 < ax_c_.nblk; ++cb2) {
        const size_t n2 = ax_c_.sz[cb2], o2 = ax_c_.off[cb2];
        for (size_t vb1 = 0; vb1 < ax_v_.nblk; ++vb1) {
          const size_t n1 = ax_v_.sz[vb1], o1 = ax_v_.off[vb1];
          for (size_t cb0 = 0; cb0 < ax_c_.nblk; ++cb0) {
            const size_t n0c = ax_c_.sz[cb0], o0c = ax_c_.off[cb0];
            for (size_t is = 0; is < slices.size(); ++is) {
              const IntermBlockSlice& sl = slices[is];
              if (!sl.has_any_ret) continue;
              const double* x0 = xb + tm.off4(sl.b0, cb0, vb1, cb2);
              const double* x1 = xb + tm.off4(sl.b0, cb2, vb1, cb0);
              const double* y0 = yb + tm.off4(sl.b0, cb0, vb1, cb2);
              const size_t n0 = sl.n0;
              for (size_t j2 = 0; j2 < n2; ++j2)
                for (size_t j1 = 0; j1 < n1; ++j1)
                  for (size_t j0c = 0; j0c < n0c; ++j0c) {
                    const double eo = -eig_c_[o2 + j2] + eig_v_[o1 + j1] - eig_c_[o0c + j0c] - e0_;
                    const double* xp0 = x0 + n0 * (j0c + n0c * (j1 + n1 * j2));
                    const double* xp1 = x1 + n0 * (j2 + n2 * (j1 + n1 * j0c));
                    const double* yp0 = y0 + n0 * (j0c + n0c * (j1 + n1 * j2));
                    for (size_t j0 = 0; j0 < n0; ++j0) {
                      const size_t rr = sl.local_to_ret[j0];
                      if (rr != kNullIdx)
                        total += (2.0 * xp0[j0] - xp1[j0]) * (eo + phir[rr]) * yp0[j0];
                    }
                  }
            }
          }
        }
      }
    }

    // 4. Diagonal-metric sectors: arbs, risj, airs, arst, rist (G_K = I)
    auto diag_sec_dot = [&](int iext, const SectorAxisInfo& a1, const SectorAxisInfo* a2,
                            const double* e1, const double* e2, double s1, double s2) {
      if (rdim_[iext] == 0) return;
      const double* xb = x_mt.at(iext)->storage_window().local_data();
      const double* yb = y_mt.at(iext)->storage_window().local_data();
      const auto& slices = interm_slices_[iext];
      const auto& tm = tmap_[iext];
      const double* phir = phi_ret_[iext].data();
      const size_t nb2 = a2 ? a2->nblk : 1;
      for (size_t b2 = 0; b2 < nb2; ++b2) {
        const size_t n2 = a2 ? a2->sz[b2] : 1;
        const size_t o2 = a2 ? a2->off[b2] : 0;
        for (size_t b1 = 0; b1 < a1.nblk; ++b1) {
          const size_t n1 = a1.sz[b1], o1 = a1.off[b1];
          for (size_t is = 0; is < slices.size(); ++is) {
            const IntermBlockSlice& sl = slices[is];
            if (!sl.has_any_ret) continue;
            const size_t off = a2 ? tm.off3(sl.b0, b1, b2) : tm.off2(sl.b0, b1);
            const double* xp = xb + off;
            const double* yp = yb + off;
            const size_t n0 = sl.n0;
            for (size_t j2 = 0; j2 < n2; ++j2) {
              const double v2 = (a2 ? s2 * e2[o2 + j2] : 0.0) - e0_;
              for (size_t j1 = 0; j1 < n1; ++j1) {
                const double eo = v2 + s1 * e1[o1 + j1];
                const size_t col = j1 + n1 * j2;
                const double* xc = xp + n0 * col;
                const double* yc = yp + n0 * col;
                for (size_t j0 = 0; j0 < n0; ++j0) {
                  const size_t rr = sl.local_to_ret[j0];
                  if (rr != kNullIdx)
                    total += xc[j0] * (eo + phir[rr]) * yc[j0];
                }
              }
            }
          }
        }
      }
    };
    (void)nc;
    diag_sec_dot(DenominatorView::SEC_ARBS, ax_v_, &ax_v_, eig_v_.data(), eig_v_.data(), 1.0, 1.0);
    diag_sec_dot(DenominatorView::SEC_RISJ, ax_c_, &ax_c_, eig_c_.data(), eig_c_.data(), -1.0, -1.0);
    diag_sec_dot(DenominatorView::SEC_AIRS, ax_c_, &ax_v_, eig_c_.data(), eig_v_.data(), -1.0, 1.0);
    diag_sec_dot(DenominatorView::SEC_ARST, ax_v_, nullptr, eig_v_.data(), nullptr, 1.0, 0.0);
    diag_sec_dot(DenominatorView::SEC_RIST, ax_c_, nullptr, eig_c_.data(), nullptr, -1.0, 0.0);
    return total;
  }

  // Max absolute value on discarded nullspace rows across sectors 0..6 (for nullspace hygiene check).
  double max_nullspace_abs(const MultiTensor_<double>& mt) const {
    double max_abs = 0.0;
    for (int iext = 0; iext < 7; ++iext) {
      if (meta_[iext].null_count == 0) continue;
      auto ten = mt.at(iext);
      if (!ten) continue;
      const double* base = ten->storage_window().local_data();
      const auto& slices = interm_slices_[iext];
      const auto& tm = tmap_[iext];
      const size_t n_ext_blks = tm.nb[1] * tm.nb[2] * tm.nb[3];
      for (size_t eblk = 0; eblk < n_ext_blks; ++eblk) {
        const size_t b1 = eblk % tm.nb[1];
        const size_t b2 = (eblk / tm.nb[1]) % tm.nb[2];
        const size_t b3 = eblk / (tm.nb[1] * tm.nb[2]);
        size_t next = 1;
        switch (iext) {
          case DenominatorView::SEC_ARBS: next = ax_v_.sz[b1] * ax_v_.sz[b2]; break;
          case DenominatorView::SEC_ARBI: next = ax_v_.sz[b1] * ax_c_.sz[b2] * ax_v_.sz[b3]; break;
          case DenominatorView::SEC_AIRJ: next = ax_c_.sz[b1] * ax_v_.sz[b2] * ax_c_.sz[b3]; break;
          case DenominatorView::SEC_RISJ: next = ax_c_.sz[b1] * ax_c_.sz[b2]; break;
          case DenominatorView::SEC_AIRS: next = ax_c_.sz[b1] * ax_v_.sz[b2]; break;
          case DenominatorView::SEC_ARST: next = ax_v_.sz[b1]; break;
          case DenominatorView::SEC_RIST: next = ax_c_.sz[b1]; break;
          default: break;
        }
        for (size_t is = 0; is < slices.size(); ++is) {
          const IntermBlockSlice& sl = slices[is];
          const double* blk = base + tm.phys_off[sl.b0 + tm.nb[0] * eblk];
          const size_t n0 = sl.n0;
          for (size_t col = 0; col < next; ++col) {
            const double* pcol = blk + n0 * col;
            for (size_t j0 = 0; j0 < n0; ++j0)
              if (sl.local_to_ret[j0] == kNullIdx)
                max_abs = std::max(max_abs, std::abs(pcol[j0]));
          }
        }
      }
    }
    return max_abs;
  }
};

// ============================================================================
// Zero-aibj Pass 1 (pre-PT2 Schur RHS) & Pass 2 (post-PT2 metrics + lambda
// Schur RHS correction): ONE RI stream over B_cv shared across all N states!
// ============================================================================

namespace detail_aibj_stream {

inline int choose_vpair_threads(const AibjStreamEngine& engine,
                                const size_t nc, const size_t max_vb_sz,
                                const size_t num_vpair_bufs,
                                const size_t max_cap_bytes = 2048ull * 1024ull * 1024ull) {
  size_t cap_bytes = max_cap_bytes;
  if (auto* pool = ::bagel::xms_memory::ledger()) {
    const uint64_t avail = pool->available();
    if (avail > 0)
      cap_bytes = std::min<size_t>(cap_bytes, std::max<size_t>(256ull * 1024ull * 1024ull, static_cast<size_t>(avail / 4)));
  }
  const size_t one_buf = nc * max_vb_sz * nc * max_vb_sz * sizeof(double);
  const size_t per_th = std::max<size_t>(1, num_vpair_bufs * one_buf);
  const int cap_th = std::max<int>(1, static_cast<int>(cap_bytes / per_th));
  return engine.num_threads(0, cap_th);
}

}  // namespace detail_aibj_stream

// Multi-state Pass 1: ONE RI stream over B_cv computes 7-sector Schur RHS
//   out_mts[s] = (src_mts[s] ? *src_mts[s] : 0) + M_{RD}^(s) (-M_{DD}^(s)^{-1} (0.5 * V_aibj))
// for all active states simultaneously with zero aibj allocation.
inline void eval_schur_rhs_from_bcv_batch(
    const AibjBcvStore& bcv,
    const std::vector<const OrthogonalResidualContext*>& ctxs,
    const std::vector<const MultiTensor_<double>*>& src_mts,
    const std::vector<MultiTensor_<double>*>& out_mts) {
  const size_t nst = ctxs.size();
  if (nst == 0) return;
  if (src_mts.size() != nst || out_mts.size() != nst)
    throw std::invalid_argument("eval_schur_rhs_from_bcv_batch: vector size mismatch");

  std::vector<size_t> active;
  active.reserve(nst);
  const OrthogonalResidualContext* ref_ctx = nullptr;
  for (size_t s = 0; s < nst; ++s) {
    if (!ctxs[s] || !out_mts[s]) continue;
    if (!ctxs[s]->ready())
      throw std::runtime_error("eval_schur_rhs_from_bcv_batch: context not initialized");
    if (!ref_ctx) ref_ctx = ctxs[s];
    active.push_back(s);
  }
  if (active.empty()) return;

  const size_t nc = ref_ctx->nc();
  const size_t nv = ref_ctx->nv();
  const auto& ax_c = ref_ctx->ax_c();
  const auto& ax_v = ref_ctx->ax_v();
  if (bcv.nclosed() != nc || bcv.nvirt() != nv ||
      bcv.nclosed_blocks() != ax_c.nblk || bcv.nvirt_blocks() != ax_v.nblk)
    throw std::runtime_error("eval_schur_rhs_from_bcv_batch: B_cv tiling does not match OrthogonalResidualContext");

  const size_t na_st = active.size();
  std::vector<double*> yarbi_bases(na_st, nullptr);
  std::vector<std::vector<double>> yr_airj_all(na_st);
  std::vector<std::unique_ptr<std::mutex[]>> vb_locks(na_st);
  for (size_t k = 0; k < na_st; ++k) {
    const size_t s = active[k];
    const auto* ctx = ctxs[s];
    ctx->prepare_schur_rhs_target(src_mts[s], *out_mts[s]);
    if (out_mts[s]->at(DenominatorView::SEC_ARBI))
      yarbi_bases[k] = const_cast<double*>(out_mts[s]->at(DenominatorView::SEC_ARBI)->storage_window().local_data());
    const size_t rh = ctx->rdim(DenominatorView::SEC_AIRJ);
    if (rh > 0) {
      yr_airj_all[k].assign(rh * nc * nv * nc, 0.0);
      vb_locks[k].reset(new std::mutex[ax_v.nblk]);
    }
  }

  AibjStreamEngine engine(bcv);
  size_t max_vb_sz = 0;
  for (size_t vb = 0; vb < ax_v.nblk; ++vb) max_vb_sz = std::max(max_vb_sz, ax_v.sz[vb]);
  const int nth = detail_aibj_stream::choose_vpair_threads(engine, nc, max_vb_sz, /*bufs=*/5);

  // Thread-local s_ca accumulators [tid][k] for deterministic reduction
  std::vector<std::vector<std::vector<double>>> s_ca_tls(static_cast<size_t>(nth));
  for (int t = 0; t < nth; ++t) {
    s_ca_tls[static_cast<size_t>(t)].resize(na_st);
    for (size_t k = 0; k < na_st; ++k) {
      if (ctxs[active[k]]->rdim(DenominatorView::SEC_AIRS) > 0)
        s_ca_tls[static_cast<size_t>(t)][k].assign(nc * nv, 0.0);
    }
  }

  // Per-thread reusable scratch buffers (allocated once per thread)
  struct ThreadScratch {
    std::vector<double> dxd01, dxd10, that01, that10, yrarbi01, yrarbi10, tmp_airj;
  };
  std::vector<ThreadScratch> tls_ws(static_cast<size_t>(nth));

  engine.for_each_vpair([&](int tid, size_t vb1, size_t vb3, AibjStreamEngine::VpairTileContext& tctx) {
    auto& ws = tls_ws[static_cast<size_t>(tid)];
    const double* V01 = nullptr;
    tctx.eval_vpair_direct(V01);

    const size_t n1 = ax_v.sz[vb1], o1 = ax_v.off[vb1];
    const size_t n3 = ax_v.sz[vb3], o3 = ax_v.off[vb3];
    const size_t sz = nc * n1 * nc * n3;
    ws.dxd01.resize(sz);
    if (vb1 < vb3) ws.dxd10.resize(sz);

    for (size_t k = 0; k < na_st; ++k) {
      const auto* ctx = ctxs[active[k]];
      const double* ec = ctx->eig_c();
      const double* ev1 = ctx->eig_v() + o1;
      const double* ev3 = ctx->eig_v() + o3;
      const double e0loc = ctx->e0loc();
      const double shift2 = ctx->shift2();

      // dxd01 = -(D / (D * (D + e0loc) + shift2)) * (0.5 * V01)
      for (size_t j3 = 0; j3 < n3; ++j3) {
        const double e3 = ev3[j3];
        for (size_t i2 = 0; i2 < nc; ++i2) {
          const double e32 = e3 - ec[i2];
          for (size_t j1 = 0; j1 < n1; ++j1) {
            const double e321 = e32 + ev1[j1];
            const size_t col = nc * (j1 + n1 * (i2 + nc * j3));
            const double* vp = V01 + col;
            double* dp = ws.dxd01.data() + col;
#ifdef _OPENMP
            #pragma omp simd
#endif
            for (size_t i0 = 0; i0 < nc; ++i0) {
              const double D = e321 - ec[i0];
              dp[i0] = -(D / (D * (D + e0loc) + shift2)) * (0.5 * vp[i0]);
            }
          }
        }
      }
      // Exact particle-exchange symmetry: dxd10(i0, j3, i2, j1) = dxd01(i2, j1, i0, j3) = dxd01^T!
      if (vb1 < vb3)
        blas::transpose(ws.dxd01.data(), static_cast<int>(nc * n1), static_cast<int>(nc * n3), ws.dxd10.data());

      ctx->accum_dxd_vpair_to_schur_rhs(
          vb1, vb3, ws.dxd01.data(), (vb1 < vb3) ? ws.dxd10.data() : nullptr,
          yarbi_bases[k], yr_airj_all[k], s_ca_tls[static_cast<size_t>(tid)][k], vb_locks[k].get(),
          ws.that01, ws.that10, ws.yrarbi01, ws.yrarbi10, ws.tmp_airj);
    }
  }, nth);

  // Deterministic reduction of s_ca_tls and final G_airj^{-1} / airs scatter
  for (size_t k = 0; k < na_st; ++k) {
    const size_t s = active[k];
    std::vector<double> s_ca_all;
    if (ctxs[s]->rdim(DenominatorView::SEC_AIRS) > 0) {
      s_ca_all.assign(nc * nv, 0.0);
      for (int t = 0; t < nth; ++t) {
        const auto& loc = s_ca_tls[static_cast<size_t>(t)][k];
        for (size_t idx = 0; idx < nc * nv; ++idx) s_ca_all[idx] += loc[idx];
      }
    }
    ctxs[s]->finalize_schur_rhs_airj_airs(yr_airj_all[k], s_ca_all, *out_mts[s]);
  }
}

inline void OrthogonalResidualContext::eval_schur_rhs_from_bcv(
    const AibjBcvStore& bcv,
    const MultiTensor_<double>* src_mt,
    MultiTensor_<double>& out_mt) const {
  std::vector<const OrthogonalResidualContext*> ctxs{this};
  std::vector<const MultiTensor_<double>*> srcs{src_mt};
  std::vector<MultiTensor_<double>*> outs{&out_mt};
  eval_schur_rhs_from_bcv_batch(bcv, ctxs, srcs, outs);
}

// ============================================================================
// Zero-aibj Pass 2 (post-PT2, pre-Lambda): ONE RI stream over B_cv computes
// exact aibj energy, metric norms, and unscaled lambda Schur RHS correction
// M_{RD} (-M_{DD}^{-1} T_D) for all states simultaneously.
// ============================================================================
struct AibjPass2StateOut {
  double e_hylleraas_aibj = 0.0;  // sum (8*T_red(01) - 4*T_red(10)) * (0.5 * V01)
  double norm_aibj = 0.0;         // <T_D | D^2 | T_D> (dpow=2, for t1_self_norm_)
  double cx_aibj = 0.0;           // <T_D | D   | T_D> (dpow=1, for pt2energy_)
};

inline void eval_aibj_pass2_batch(
    const AibjBcvStore& bcv,
    const std::vector<const OrthogonalResidualContext*>& ctxs,
    const std::vector<const MultiTensor_<double>*>& t_orth7,
    const std::vector<MultiTensor_<double>*>& lambda_schur_corr_out,
    std::vector<AibjPass2StateOut>& outs) {
  const size_t nst = ctxs.size();
  outs.assign(nst, AibjPass2StateOut{});
  if (nst == 0) return;
  if (t_orth7.size() != nst)
    throw std::invalid_argument("eval_aibj_pass2_batch: t_orth7 size mismatch");
  if (!lambda_schur_corr_out.empty() && lambda_schur_corr_out.size() != nst)
    throw std::invalid_argument("eval_aibj_pass2_batch: lambda_schur_corr_out size mismatch");

  std::vector<size_t> active;
  active.reserve(nst);
  const OrthogonalResidualContext* ref_ctx = nullptr;
  for (size_t s = 0; s < nst; ++s) {
    if (!ctxs[s] || !t_orth7[s]) continue;
    if (!ctxs[s]->ready())
      throw std::runtime_error("eval_aibj_pass2_batch: context not initialized");
    if (!ref_ctx) ref_ctx = ctxs[s];
    active.push_back(s);
  }
  if (active.empty()) return;

  const size_t nc = ref_ctx->nc();
  const size_t nv = ref_ctx->nv();
  const auto& ax_c = ref_ctx->ax_c();
  const auto& ax_v = ref_ctx->ax_v();
  if (bcv.nclosed() != nc || bcv.nvirt() != nv ||
      bcv.nclosed_blocks() != ax_c.nblk || bcv.nvirt_blocks() != ax_v.nblk)
    throw std::runtime_error("eval_aibj_pass2_batch: B_cv tiling does not match OrthogonalResidualContext");

  const size_t na_st = active.size();
  std::vector<OrthogonalResidualContext::PreparedAibjState> preps(na_st);
  std::vector<bool> need_corr(na_st, false);
  std::vector<double*> yarbi_bases(na_st, nullptr);
  std::vector<std::vector<double>> yr_airj_all(na_st);
  std::vector<std::unique_ptr<std::mutex[]>> vb_locks(na_st);

  for (size_t k = 0; k < na_st; ++k) {
    const size_t s = active[k];
    const auto* ctx = ctxs[s];
    ctx->prepare_aibj_state(t_orth7[s], preps[k]);
    MultiTensor_<double>* corr_mt =
        (s < lambda_schur_corr_out.size()) ? lambda_schur_corr_out[s] : nullptr;
    if (corr_mt) {
      need_corr[k] = true;
      ctx->prepare_schur_rhs_target(nullptr, *corr_mt);
      if (corr_mt->at(DenominatorView::SEC_ARBI))
        yarbi_bases[k] = const_cast<double*>(corr_mt->at(DenominatorView::SEC_ARBI)->storage_window().local_data());
      const size_t rh = ctx->rdim(DenominatorView::SEC_AIRJ);
      if (rh > 0) {
        yr_airj_all[k].assign(rh * nc * nv * nc, 0.0);
        vb_locks[k].reset(new std::mutex[ax_v.nblk]);
      }
    }
  }

  AibjStreamEngine engine(bcv);
  size_t max_vb_sz = 0;
  for (size_t vb = 0; vb < ax_v.nblk; ++vb) max_vb_sz = std::max(max_vb_sz, ax_v.sz[vb]);
  const int nth = detail_aibj_stream::choose_vpair_threads(engine, nc, max_vb_sz, /*bufs=*/8);

  std::vector<std::vector<AibjPass2StateOut>> scalar_tls(
      static_cast<size_t>(nth), std::vector<AibjPass2StateOut>(na_st));
  std::vector<std::vector<std::vector<double>>> s_ca_tls(static_cast<size_t>(nth));
  for (int t = 0; t < nth; ++t) {
    s_ca_tls[static_cast<size_t>(t)].resize(na_st);
    for (size_t k = 0; k < na_st; ++k) {
      if (need_corr[k] && ctxs[active[k]]->rdim(DenominatorView::SEC_AIRS) > 0)
        s_ca_tls[static_cast<size_t>(t)][k].assign(nc * nv, 0.0);
    }
  }

  struct ThreadScratch {
    std::vector<double> dxarbi01, dxarbi10, H01, H10;
    std::vector<double> to01, tr01, dxd01, dxd10;
    std::vector<double> that01, that10, yrarbi01, yrarbi10, tmp_airj;
  };
  std::vector<ThreadScratch> tls_ws(static_cast<size_t>(nth));

  engine.for_each_vpair([&](int tid, size_t vb1, size_t vb3, AibjStreamEngine::VpairTileContext& tctx) {
    auto& ws = tls_ws[static_cast<size_t>(tid)];
    const double* V01 = nullptr;
    tctx.eval_vpair_direct(V01);

    const size_t n1 = ax_v.sz[vb1], o1 = ax_v.off[vb1];
    const size_t n3 = ax_v.sz[vb3], o3 = ax_v.off[vb3];
    const size_t sz = nc * n1 * nc * n3;
    const double sym_w = (vb1 < vb3) ? 2.0 : 1.0;
    ws.to01.resize(sz);
    ws.tr01.resize(sz);

    for (size_t k = 0; k < na_st; ++k) {
      const auto* ctx = ctxs[active[k]];
      const double* ec = ctx->eig_c();
      const double* ev1 = ctx->eig_v() + o1;
      const double* ev3 = ctx->eig_v() + o3;
      const double e0loc = ctx->e0loc();
      const double shift2 = ctx->shift2();
      const bool do_corr = need_corr[k];
      if (do_corr) {
        ws.dxd01.resize(sz);
        if (vb1 < vb3) ws.dxd10.resize(sz);
      }

      ctx->eval_H_vpair(preps[k], vb1, vb3, ws.dxarbi01, ws.dxarbi10, ws.H01, ws.H10);

      // Recover T_orth and T_red = D * T_orth ONCE on (vb1, vb3)
      const double* h1_base = (vb1 < vb3) ? ws.H10.data() : ws.H01.data();
      const size_t h1_stride = nc * n3;
      for (size_t j3 = 0; j3 < n3; ++j3) {
        const double e3 = ev3[j3];
        for (size_t i2 = 0; i2 < nc; ++i2) {
          const double e32 = e3 - ec[i2];
          for (size_t j1 = 0; j1 < n1; ++j1) {
            const double e321 = e32 + ev1[j1];
            const size_t col = nc * (j1 + n1 * (i2 + nc * j3));
            const double* vp = V01 + col;
            const double* h0p = ws.H01.data() + col;
            const size_t h1_off = i2 + nc * (j3 + n3 * (nc * j1));
            double* top = ws.to01.data() + col;
            double* trp = ws.tr01.data() + col;
            double* dp = do_corr ? (ws.dxd01.data() + col) : nullptr;
            for (size_t i0 = 0; i0 < nc; ++i0) {
              const double D = e321 - ec[i0];
              const double inv_dd = 1.0 / (D * (D + e0loc) + shift2);
              const double u = h0p[i0] + h1_base[h1_off + i0 * h1_stride];
              const double to = -(0.5 * vp[i0] + u) * inv_dd;
              const double tr = D * to;
              top[i0] = to;
              trp[i0] = tr;
              if (dp) dp[i0] = -tr * inv_dd;
            }
          }
        }
      }

      // Exact particle-exchange symmetry: T(i0, j3, i2, j1) = T(i2, j1, i0, j3),
      // so (vb1, vb3) + (vb3, vb1) scalar contractions = sym_w * (vb1, vb3) with ZERO V10/to10/tr10!
      double e_loc = 0.0, norm_loc = 0.0, cx_loc = 0.0;
      const size_t ex_step = nc * n1;
      for (size_t j3 = 0; j3 < n3; ++j3) {
        for (size_t i2 = 0; i2 < nc; ++i2) {
          for (size_t j1 = 0; j1 < n1; ++j1) {
            const size_t c01 = nc * (j1 + n1 * (i2 + nc * j3));
            const size_t ex_base = i2 + nc * (j1 + n1 * (nc * j3));
            const double* v0 = V01 + c01;
            const double* o0 = ws.to01.data() + c01;
            const double* r0 = ws.tr01.data() + c01;
            for (size_t i0 = 0; i0 < nc; ++i0) {
              const double r1 = ws.tr01[ex_base + i0 * ex_step];
              const double tc01 = 8.0 * r0[i0] - 4.0 * r1;
              e_loc += tc01 * (0.5 * v0[i0]);
              cx_loc += tc01 * o0[i0];
              norm_loc += tc01 * r0[i0];
            }
          }
        }
      }

      auto& sc = scalar_tls[static_cast<size_t>(tid)][k];
      sc.e_hylleraas_aibj += sym_w * e_loc;
      sc.norm_aibj += sym_w * norm_loc;
      sc.cx_aibj += sym_w * cx_loc;

      if (do_corr) {
        if (vb1 < vb3)
          blas::transpose(ws.dxd01.data(), static_cast<int>(nc * n1), static_cast<int>(nc * n3), ws.dxd10.data());
        ctx->accum_dxd_vpair_to_schur_rhs(
            vb1, vb3, ws.dxd01.data(), (vb1 < vb3) ? ws.dxd10.data() : nullptr,
            yarbi_bases[k], yr_airj_all[k], s_ca_tls[static_cast<size_t>(tid)][k], vb_locks[k].get(),
            ws.that01, ws.that10, ws.yrarbi01, ws.yrarbi10, ws.tmp_airj);
      }
    }
  }, nth);

  for (size_t k = 0; k < na_st; ++k) {
    const size_t s = active[k];
    for (int t = 0; t < nth; ++t) {
      outs[s].e_hylleraas_aibj += scalar_tls[static_cast<size_t>(t)][k].e_hylleraas_aibj;
      outs[s].norm_aibj += scalar_tls[static_cast<size_t>(t)][k].norm_aibj;
      outs[s].cx_aibj += scalar_tls[static_cast<size_t>(t)][k].cx_aibj;
    }
    if (need_corr[k]) {
      std::vector<double> s_ca_all;
      if (ctxs[s]->rdim(DenominatorView::SEC_AIRS) > 0) {
        s_ca_all.assign(nc * nv, 0.0);
        for (int t = 0; t < nth; ++t) {
          const auto& loc = s_ca_tls[static_cast<size_t>(t)][k];
          for (size_t idx = 0; idx < nc * nv; ++idx) s_ca_all[idx] += loc[idx];
        }
      }
      ctxs[s]->finalize_schur_rhs_airj_airs(yr_airj_all[k], s_ca_all, *lambda_schur_corr_out[s]);
    }
  }
}

inline AibjPass2StateOut eval_aibj_pass2(
    const AibjBcvStore& bcv,
    const OrthogonalResidualContext& ctx,
    const MultiTensor_<double>& t_orth7,
    MultiTensor_<double>* lambda_schur_corr_out = nullptr) {
  std::vector<const OrthogonalResidualContext*> ctxs{&ctx};
  std::vector<const MultiTensor_<double>*> ts{&t_orth7};
  std::vector<MultiTensor_<double>*> corrs{lambda_schur_corr_out};
  std::vector<AibjPass2StateOut> outs;
  eval_aibj_pass2_batch(bcv, ctxs, ts, corrs, outs);
  return outs.empty() ? AibjPass2StateOut{} : outs[0];
}

}  // namespace CASPT2
}  // namespace SMITH
}  // namespace bagel

#endif
