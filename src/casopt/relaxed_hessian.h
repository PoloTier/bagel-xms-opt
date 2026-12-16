#ifndef CASSCF_OPT_CASOPT_RELAXED_HESSIAN_H
#define CASSCF_OPT_CASOPT_RELAXED_HESSIAN_H

#include <src/casopt/config.h>
#include <src/casopt/df_projected.h>
#include <src/ci/fci/fci_base.h>
#include <src/multi/casscf/rotfile.h>
#include <src/util/f77.h>
#include <src/util/math/matrix.h>
#include <src/util/parallel/thread_budget.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <vector>

namespace bagel {
namespace casopt {

namespace ci_schur_detail {

// Helper: symmetric pair index 0 <= i <= j < a
inline int pair_idx(int i, int j) {
  if (i > j) std::swap(i, j);
  return i + j * (j + 1) / 2;
}

// Rotate symmetric 2-index (a x a) matrix M: out = U * M * U^T (if forward=true) or U^T * M * U (if forward=false)
inline void rotate_mat2(const int a, const double* U, const double* M, double* out, const bool forward) {
  std::vector<double> tmp(static_cast<size_t>(a) * a);
  if (forward) {
    dgemm_("N", "N", a, a, a, 1.0, U, a, M, a, 0.0, tmp.data(), a);
    dgemm_("N", "T", a, a, a, 1.0, tmp.data(), a, U, a, 0.0, out, a);
  } else {
    dgemm_("T", "N", a, a, a, 1.0, U, a, M, a, 0.0, tmp.data(), a);
    dgemm_("N", "N", a, a, a, 1.0, tmp.data(), a, U, a, 0.0, out, a);
  }
}

// Rotate 4-index (a x a x a x a) tensor T along all 4 modes by U
// (forward: pre = U * nat * U^T, backward: nat = U^T * pre * U)
inline void rotate_ten4(const int a, const double* U, const double* T_in, double* T_out, const bool forward) {
  const int a2 = a * a;
  const int a3 = a2 * a;
  const char* trL = forward ? "N" : "T";
  const char* trR = forward ? "T" : "N";
  std::vector<double> buf1(static_cast<size_t>(a2) * a2);
  std::vector<double> buf2(static_cast<size_t>(a2) * a2);
  const int wt = std::min(::bagel::thread_budget::worker_threads(), std::max(1, a2));
  const bool use_omp = (wt > 1 && a2 >= 16);
  {
    // Avoid 32-thread MKL barrier storms on tiny (a x a x a) GEMMs (e.g. a=10).
    LocalMKLSerialGuard guard(a <= 16);
    dgemm_(trL, "N", a, a3, a, 1.0, U, a, T_in, a, 0.0, buf1.data(), a);
  }
#ifdef _OPENMP
  #pragma omp parallel num_threads(wt) if (use_omp)
#endif
  {
    LocalMKLSerialGuard guard(use_omp || a <= 16);
#ifdef _OPENMP
    #pragma omp for schedule(static)
#endif
    for (int kl = 0; kl < a2; ++kl) {
      dgemm_("N", trR, a, a, a, 1.0,
             buf1.data() + static_cast<size_t>(kl) * a2, a,
             U, a, 0.0,
             buf2.data() + static_cast<size_t>(kl) * a2, a);
    }
  }
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(wt) if (use_omp)
#endif
  for (int ij = 0; ij < a2; ++ij)
    for (int kl = 0; kl < a2; ++kl)
      buf1[kl + static_cast<size_t>(a2) * ij] = buf2[ij + static_cast<size_t>(a2) * kl];
  {
    LocalMKLSerialGuard guard(a <= 16);
    dgemm_(trL, "N", a, a3, a, 1.0, U, a, buf1.data(), a, 0.0, buf2.data(), a);
  }
#ifdef _OPENMP
  #pragma omp parallel num_threads(wt) if (use_omp)
#endif
  {
    LocalMKLSerialGuard guard(use_omp || a <= 16);
#ifdef _OPENMP
    #pragma omp for schedule(static)
#endif
    for (int ij = 0; ij < a2; ++ij) {
      dgemm_("N", trR, a, a, a, 1.0,
             buf2.data() + static_cast<size_t>(ij) * a2, a,
             U, a, 0.0,
             buf1.data() + static_cast<size_t>(ij) * a2, a);
    }
  }
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(wt) if (use_omp)
#endif
  for (int kl = 0; kl < a2; ++kl)
    for (int ij = 0; ij < a2; ++ij)
      T_out[ij + static_cast<size_t>(a2) * kl] = buf1[kl + static_cast<size_t>(a2) * ij];
}

// Forward Steps 1 & 2: orbital trial trot (in A_nat) -> packed pre-natural KH integral derivatives (dhp, dg_pq).
inline void compute_pre_integral_deriv(
    const RotFile& trot,
    const Matrix& coeff,
    const Matrix& cfock,
    const MacroDFCache& cache,
    const Matrix& u_nat,
    std::vector<double>& dhp,
    std::vector<double>& dg_pq) {
  const int n = cache.n;
  const int c = cache.c;
  const int a = cache.a;
  const int v = cache.v;
  const int nocc = c + a;
  const int a2 = a * a;
  const int npair = a * (a + 1) / 2;

  const auto va = trot.va_mat();
  const auto ca = c ? trot.ca_mat() : nullptr;
  const auto vc = c ? trot.vc_mat() : nullptr;
  const MatView ccoeff = coeff.slice(0, c);
  const MatView acoeff = coeff.slice(c, nocc);
  const MatView vcoeff = coeff.slice(nocc, nocc + v);

  const Matrix Ta = c ? (vcoeff * *va - ccoeff * *ca) : (vcoeff * *va);
  const Matrix Tc = c ? (vcoeff * *vc + acoeff * *ca->transpose()) : Matrix(n, 0);

  std::vector<double> dh_nat(static_cast<size_t>(a2), 0.0);
  {
    const auto fcva = cfock.get_submatrix(nocc, c, v, a);
    Matrix m_aa = (*va) % (*fcva);
    if (c > 0) {
      const auto fcca = cfock.get_submatrix(0, c, c, a);
      m_aa -= (*ca) % (*fcca);
    }
    for (int j = 0; j < a; ++j)
      for (int i = 0; i < a; ++i)
        dh_nat[i + a * j] = m_aa(i, j) + m_aa(j, i);
  }
  if (c > 0) {
    std::vector<double> Tc_T(static_cast<size_t>(c) * n);
    for (int mu = 0; mu < n; ++mu)
      for (int k = 0; k < c; ++k)
        Tc_T[k + static_cast<size_t>(c) * mu] = Tc(mu, k);
    std::vector<double> dfc_aa(static_cast<size_t>(a2), 0.0);
    dgemv_("T", c * n, a2, 1.0, cache.B_coup.data(), c * n, Tc_T.data(), 1, 0.0, dfc_aa.data(), 1);
    for (int i = 0; i < a; ++i)
      for (int j = 0; j < a; ++j)
        dh_nat[i + a * j] += dfc_aa[j + a * i];
  }

  std::vector<double> M_4(static_cast<size_t>(a2) * a2, 0.0);
  {
    const size_t an = static_cast<size_t>(a) * n;
    const int wt = std::min(::bagel::thread_budget::worker_threads(), std::max(1, a2));
    const bool use_omp = (wt > 1 && a2 >= 16);
#ifdef _OPENMP
    #pragma omp parallel num_threads(wt) if (use_omp)
#endif
    {
      LocalMKLSerialGuard guard(use_omp || a <= 16);
      std::vector<double> tmp_ji(static_cast<size_t>(a2));
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (int lk = 0; lk < a2; ++lk) {
        const double* Q_col = cache.Q_coup.data() + static_cast<size_t>(lk) * an;
        dgemm_("N", "N", a, a, n, 1.0, Q_col, a, Ta.data(), n, 0.0, tmp_ji.data(), a);
        const int l = lk % a;
        const int k = lk / a;
        double* dst_kl = M_4.data() + static_cast<size_t>(a2) * static_cast<size_t>(k + a * l);
        for (int i = 0; i < a; ++i)
          for (int j = 0; j < a; ++j)
            dst_kl[i + a * j] = tmp_ji[j + a * i];
      }
    }
  }
  std::vector<double> dg_nat(static_cast<size_t>(a2) * a2, 0.0);
  for (int l = 0; l < a; ++l)
    for (int k = 0; k < a; ++k)
      for (int j = 0; j < a; ++j)
        for (int i = 0; i < a; ++i) {
          const size_t idx = i + a * (j + a * (k + a * l));
          dg_nat[idx] = M_4[i + a * (j + a * (k + a * l))]
                      + M_4[j + a * (i + a * (k + a * l))]
                      + M_4[k + a * (l + a * (i + a * j))]
                      + M_4[l + a * (k + a * (i + a * j))];
        }

  std::vector<double> dh_pre(static_cast<size_t>(a2));
  std::vector<double> dg_pre(static_cast<size_t>(a2) * a2);
  rotate_mat2(a, u_nat.data(), dh_nat.data(), dh_pre.data(), /*forward=*/true);
  rotate_ten4(a, u_nat.data(), dg_nat.data(), dg_pre.data(), /*forward=*/true);

  dg_pq.assign(static_cast<size_t>(npair) * npair, 0.0);
  for (int l = 0; l < a; ++l)
    for (int k = 0; k <= l; ++k) {
      const int q = pair_idx(k, l);
      for (int j = 0; j < a; ++j)
        for (int i = 0; i <= j; ++i) {
          const int p = pair_idx(i, j);
          dg_pq[p + static_cast<size_t>(npair) * q] = dg_pre[i + a * (j + a * (k + a * l))];
        }
    }
  dhp.assign(static_cast<size_t>(npair), 0.0);
  for (int j = 0; j < a; ++j)
    for (int i = 0; i <= j; ++i) {
      const int p = pair_idx(i, j);
      double val = dh_pre[i + a * j];
      for (int k = 0; k < a; ++k)
        val -= 0.5 * dg_pre[i + a * (k + a * (k + a * j))];
      dhp[p] = val;
    }
}

// Unpack symmetric S_p pair transition RDMs (g1_p, g2_pq) into full (g1_pre, g2_pre) with KH shift fold.
inline void accumulate_transition_rdms_from_pair_grams(
    const int a,
    const int npair,
    const double ws,
    const double* g1_p,
    const double* g2_pq,
    std::vector<double>& g1_pre,
    std::vector<double>& g2_pre) {
  const int a2 = a * a;
  std::vector<double> g1_s(static_cast<size_t>(a2), 0.0);
  for (int j = 0; j < a; ++j)
    for (int i = 0; i <= j; ++i) {
      const int p = pair_idx(i, j);
      if (i == j) {
        g1_s[i + a * i] = g1_p[p];
      } else {
        g1_s[i + a * j] = g1_s[j + a * i] = 0.5 * g1_p[p];
      }
    }
  for (int idx = 0; idx < a2; ++idx) g1_pre[idx] += ws * g1_s[idx];

  for (int l = 0; l < a; ++l)
    for (int k = 0; k < a; ++k) {
      const int q = pair_idx(k, l);
      const double mq = (k == l) ? 1.0 : 2.0;
      for (int j = 0; j < a; ++j)
        for (int i = 0; i < a; ++i) {
          const int p = pair_idx(i, j);
          const double mp = (i == j) ? 1.0 : 2.0;
          const double g2_sym = 0.5 * (g2_pq[p + static_cast<size_t>(npair) * q] +
                                       g2_pq[q + static_cast<size_t>(npair) * p]) / (mp * mq);
          double kh_shift = 0.0;
          if (j == k) kh_shift += g1_s[i + a * l];
          if (i == k) kh_shift += g1_s[j + a * l];
          if (j == l) kh_shift += g1_s[i + a * k];
          if (i == l) kh_shift += g1_s[j + a * k];
          g2_pre[i + a * (j + a * (k + a * l))] += ws * (g2_sym - 0.25 * kh_shift);
        }
    }
}

// Adjoint Steps 4 & 5: rotate (g1_pre, g2_pre) to A_nat and add -2 * X^T z into sigma_out.
inline void apply_adjoint_rdms_to_sigma(
    const int a,
    const Matrix& coeff,
    const Matrix& cfock,
    const MacroDFCache& cache,
    const Matrix& u_nat,
    const std::vector<double>& g1_pre,
    const std::vector<double>& g2_pre,
    RotFile& sigma_out) {
  const int n = cache.n;
  const int c = cache.c;
  const int v = cache.v;
  const int nocc = c + a;
  const int a2 = a * a;
  const MatView ccoeff = coeff.slice(0, c);
  const MatView acoeff = coeff.slice(c, nocc);
  const MatView vcoeff = coeff.slice(nocc, nocc + v);

  std::vector<double> g1_nat(static_cast<size_t>(a2));
  std::vector<double> g2_nat(static_cast<size_t>(a2) * a2);
  rotate_mat2(a, u_nat.data(), g1_pre.data(), g1_nat.data(), /*forward=*/false);
  rotate_ten4(a, u_nat.data(), g2_pre.data(), g2_nat.data(), /*forward=*/false);

  Matrix g1_mat(a, a);
  std::copy_n(g1_nat.data(), a2, g1_mat.data());

  {
    const auto fcva = cfock.get_submatrix(nocc, c, v, a);
    sigma_out.ax_plus_y_va(-4.0, (*fcva) * g1_mat);
    if (c > 0) {
      const auto fcca = cfock.get_submatrix(0, c, c, a);
      sigma_out.ax_plus_y_ca(+4.0, (*fcca) * g1_mat);
    }
  }

  if (c > 0) {
    std::vector<double> gc_T(static_cast<size_t>(c) * n, 0.0);
    dgemv_("N", c * n, a2, 1.0, cache.B_coup.data(), c * n, g1_nat.data(), 1, 0.0, gc_T.data(), 1);
    Matrix G_c(n, c);
    for (int mu = 0; mu < n; ++mu)
      for (int k = 0; k < c; ++k)
        G_c(mu, k) = gc_T[k + static_cast<size_t>(c) * mu];
    sigma_out.ax_plus_y_vc(-2.0, vcoeff % G_c);
    sigma_out.ax_plus_y_ca(-2.0, *(acoeff % G_c).transpose());
  }

  {
    Matrix G_a(n, a);
    G_a.zero();
    const size_t an = static_cast<size_t>(a) * n;
    std::vector<double> g2_mat(static_cast<size_t>(a2) * a2);
    for (int i = 0; i < a; ++i)
      for (int j = 0; j < a; ++j)
        for (int k = 0; k < a; ++k)
          for (int l = 0; l < a; ++l)
            g2_mat[(l + a * k) + static_cast<size_t>(a2) * (j + a * i)] = g2_nat[i + a * (j + a * (k + a * l))];
    std::vector<double> R_tmp(an * static_cast<size_t>(a2));
    dgemm_("N", "N", static_cast<int>(an), a2, a2, 1.0, cache.Q_coup.data(), static_cast<int>(an), g2_mat.data(), a2, 0.0, R_tmp.data(), static_cast<int>(an));
    for (int i = 0; i < a; ++i) {
      double* dst = G_a.element_ptr(0, i);
      for (int j = 0; j < a; ++j) {
        const double* col = R_tmp.data() + static_cast<size_t>(j + a * i) * an;
        for (int mu = 0; mu < n; ++mu)
          dst[mu] += col[j + static_cast<size_t>(a) * mu];
      }
    }
    sigma_out.ax_plus_y_va(-4.0, vcoeff % G_a);
    if (c > 0)
      sigma_out.ax_plus_y_ca(+4.0, ccoeff % G_a);
  }
}

}  // namespace ci_schur_detail

// Small-CAS Explicit CI Schur Complement for Relaxed Augmented-Hessian CASSCF:
//   H_relaxed * kappa = H_oo * kappa - 2 * sum_s w_s * X_s^T [Pi_s (H_CI - E_s) Pi_s]^+ X_s * kappa
// Operates strictly in the pre-natural determinant space of fci_->jop()/civectors(),
// while mapping orbital trials and transition RDMs across the active natural-orbital
// transformation A_nat = A_pre * U_nat cleanly with zero error!
struct RelaxedCISchur {
  bool ready = false;
  int a = 0;         // nact
  int npair = 0;     // a * (a + 1) / 2
  int ndet = 0;
  int nstate = 0;
  bool equal_weights = true;
  double gap_floor = 1.0e-6;

  // Sparse representation of symmetric single-excitation operators S_p:
  //   p = i + j*(j+1)/2  (0 <= i <= j < a)
  //   S_{(ii)} = E_{ii},   S_{(i<j)} = E_{ij} + E_{ji}
  struct Entry {
    int row;
    int col;
    double val;
  };
  std::vector<std::vector<Entry>> S_ops; // size npair

  // Target-spin eigenstates of H_CI (projected out of SA model space if equal_weights)
  int nvalid = 0;
  std::vector<double> eigvals; // size nvalid (includes core_energy + nuclear_repulsion offset removed -> pure active H_CI)
  std::vector<double> V_valid; // (ndet x nvalid) col-major

  // SA states in determinant space & their active eigenvalues E_s_act = E_s - core_energy - nuc
  std::vector<double> weights;
  std::vector<double> E_state_act;
  std::vector<std::vector<double>> C_state; // [nstate][ndet]
  // Precomputed D_state[s] = [S_0 c^(s), ..., S_{P-1} c^(s)]  (ndet x npair) col-major
  std::vector<std::vector<double>> D_state;

  // Helper: symmetric pair index 0 <= i <= j < a
  static inline int pair_idx(int i, int j) {
    if (i > j) std::swap(i, j);
    return i + j * (j + 1) / 2;
  }

  // Apply sparse S_p to vector x (len ndet), accumulating alpha * S_p * x into y (len ndet)
  void apply_Sp(const int p, const double alpha, const double* x, double* y) const {
    const auto& ops = S_ops[p];
    for (const auto& e : ops) {
      y[e.row] += alpha * e.val * x[e.col];
    }
  }

  // Rotate symmetric 2-index (a x a) matrix M: out = U * M * U^T (if forward=true) or U^T * M * U (if forward=false)
  static void rotate_mat2(const int a, const double* U, const double* M, double* out, const bool forward) {
    std::vector<double> tmp(static_cast<size_t>(a) * a);
    if (forward) {
      dgemm_("N", "N", a, a, a, 1.0, U, a, M, a, 0.0, tmp.data(), a);
      dgemm_("N", "T", a, a, a, 1.0, tmp.data(), a, U, a, 0.0, out, a);
    } else {
      dgemm_("T", "N", a, a, a, 1.0, U, a, M, a, 0.0, tmp.data(), a);
      dgemm_("N", "N", a, a, a, 1.0, tmp.data(), a, U, a, 0.0, out, a);
    }
  }

  // Rotate 4-index (a x a x a x a) tensor T along all 4 modes by U (forward: pre = U * nat * U^T, backward: nat = U^T * pre * U)
  static void rotate_ten4(const int a, const double* U, const double* T_in, double* T_out, const bool forward) {
    const int a2 = a * a;
    const int a3 = a2 * a;
    const char* trL = forward ? "N" : "T";
    const char* trR = forward ? "T" : "N";
    // Mode 0: (a x a^3) -> U_op * T_in
    std::vector<double> buf1(static_cast<size_t>(a2) * a2);
    dgemm_(trL, "N", a, a3, a, 1.0, U, a, T_in, a, 0.0, buf1.data(), a);
    // Mode 1: for each (k, l) slice (a x a): buf1(:, :, kl) * U_op^T
    std::vector<double> buf2(static_cast<size_t>(a2) * a2);
    for (int kl = 0; kl < a2; ++kl) {
      dgemm_("N", trR, a, a, a, 1.0,
             buf1.data() + static_cast<size_t>(kl) * a2, a,
             U, a, 0.0,
             buf2.data() + static_cast<size_t>(kl) * a2, a);
    }
    // Transpose (ij, kl) -> (kl, ij) into buf1
    for (int kl = 0; kl < a2; ++kl)
      for (int ij = 0; ij < a2; ++ij)
        buf1[kl + static_cast<size_t>(a2) * ij] = buf2[ij + static_cast<size_t>(a2) * kl];
    // Mode 2 (now mode 0 of buf1)
    dgemm_(trL, "N", a, a3, a, 1.0, U, a, buf1.data(), a, 0.0, buf2.data(), a);
    // Mode 3 (now mode 1 of buf2)
    for (int ij = 0; ij < a2; ++ij) {
      dgemm_("N", trR, a, a, a, 1.0,
             buf2.data() + static_cast<size_t>(ij) * a2, a,
             U, a, 0.0,
             buf1.data() + static_cast<size_t>(ij) * a2, a);
    }
    // Transpose back (kl, ij) -> (ij, kl) into T_out
    for (int kl = 0; kl < a2; ++kl)
      for (int ij = 0; ij < a2; ++ij)
        T_out[ij + static_cast<size_t>(a2) * kl] = buf1[kl + static_cast<size_t>(a2) * ij];
  }

  // Build exact dense H_CI and diagonalize once per macro iteration.
  // Returns true if built and verified; returns false cleanly if N_det > ci_dense_limit.
  bool build(const std::shared_ptr<const FCI_base>& fci,
             const std::shared_ptr<const Geometry>& geom,
             const int nstate_in,
             const CasOptConfig& cfg) {
    ready = false;
    if (!fci || !fci->det() || !fci->jop() || !fci->civectors()) return false;
    const auto det = fci->det();
    ndet = static_cast<int>(det->size());
    a = fci->norb();
    nstate = nstate_in;
    gap_floor = cfg.ci_gap_floor;
    if (ndet <= 0 || a <= 0 || ndet > cfg.ci_dense_limit) return false;

    // Always use expanded Determinants (compressed=false) so phia(i,j)/phib(i,j) exist for ALL (i,j)!
    const auto detex = det->compress()
        ? std::make_shared<Determinants>(a, fci->nelea(), fci->neleb(), /*compressed=*/false, /*mute=*/true)
        : det;
    const int lena = static_cast<int>(detex->lena());
    const int lenb = static_cast<int>(detex->lenb());
    if (lena * lenb != ndet) return false;

    npair = a * (a + 1) / 2;

    // 1. Build sparse symmetric excitation operators S_p from detex->phia / detex->phib
    S_ops.assign(static_cast<size_t>(npair), {});
    for (int j = 0; j < a; ++j) {
      for (int i = 0; i <= j; ++i) {
        const int p = pair_idx(i, j);
        auto add_E = [&](int orb1, int orb2) {
          for (const auto& it : detex->phia(orb1, orb2)) {
            const int ia_t = static_cast<int>(it.target);
            const int ia_s = static_cast<int>(it.source);
            const double sgn = static_cast<double>(it.sign);
            for (int ib = 0; ib < lenb; ++ib) {
              S_ops[p].push_back({ib + ia_t * lenb, ib + ia_s * lenb, sgn});
            }
          }
          for (const auto& it : detex->phib(orb1, orb2)) {
            const int ib_t = static_cast<int>(it.target);
            const int ib_s = static_cast<int>(it.source);
            const double sgn = static_cast<double>(it.sign);
            for (int ia = 0; ia < lena; ++ia) {
              S_ops[p].push_back({ib_t + ia * lenb, ib_s + ia * lenb, sgn});
            }
          }
        };
        add_E(i, j);
        if (i != j) add_E(j, i);
      }
    }

    // 2. Extract pre-natural active 1e/2e integrals from fci->jop() into h'_p and g_{pq}
    const auto jop = fci->jop();
    std::vector<double> g_pq(static_cast<size_t>(npair) * npair, 0.0);
    for (int l = 0; l < a; ++l)
      for (int k = 0; k <= l; ++k) {
        const int q = pair_idx(k, l);
        for (int j = 0; j < a; ++j)
          for (int i = 0; i <= j; ++i) {
            const int p = pair_idx(i, j);
            g_pq[p + static_cast<size_t>(npair) * q] = jop->mo2e(i, j, k, l);
          }
      }
    std::vector<double> hp(static_cast<size_t>(npair), 0.0);
    for (int j = 0; j < a; ++j)
      for (int i = 0; i <= j; ++i) {
        const int p = pair_idx(i, j);
        double val = jop->mo1e(i, j);
        if (jop->hz()) {
          // HZ stores bare h_eff -> convert to KH modified h'_ij = h_ij - 0.5 sum_k (ik|kj)
          for (int k = 0; k < a; ++k)
            val -= 0.5 * jop->mo2e(i, k, k, j);
        }
        hp[p] = val;
      }

    // 3. Assemble dense symmetric H_CI = sum_p hp[p] * S_p + 0.5 * sum_{p,q} g_pq * S_p * S_q
    Matrix H_ci(ndet, ndet);
    H_ci.zero();
    for (int p = 0; p < npair; ++p) {
      const double hval = hp[p];
      if (hval != 0.0) {
        for (const auto& e : S_ops[p])
          H_ci(e.row, e.col) += hval * e.val;
      }
    }
    // 2e term: for each p, form M_p = sum_q g_{pq} S_q (dense ndet x ndet) then add 0.5 * S_p * M_p
    std::vector<double> M_p(static_cast<size_t>(ndet) * ndet);
    for (int p = 0; p < npair; ++p) {
      std::fill(M_p.begin(), M_p.end(), 0.0);
      for (int q = 0; q < npair; ++q) {
        const double gval = g_pq[p + static_cast<size_t>(npair) * q];
        if (gval == 0.0) continue;
        for (const auto& e : S_ops[q])
          M_p[e.row + static_cast<size_t>(ndet) * e.col] += gval * e.val;
      }
      // H_ci(row, col) += 0.5 * sum_k S_p(row, k) * M_p(k, col)
      // Wait: col-major -> loop over col for cache-friendly access on M_p and H_ci!
      const auto& ops = S_ops[p];
      for (int col = 0; col < ndet; ++col) {
        const double* mcol = M_p.data() + static_cast<size_t>(ndet) * col;
        double* hcol = H_ci.element_ptr(0, col);
        for (const auto& e : ops) {
          hcol[e.row] += 0.5 * e.val * mcol[e.col];
        }
      }
    }
    H_ci.symmetrize();

    // 4. Verify H_ci * c^(s) == E_s_act * c^(s) to guarantee 100% convention match!
    const double nuc_core = geom->nuclear_repulsion() + fci->core_energy();
    weights.resize(static_cast<size_t>(nstate));
    E_state_act.resize(static_cast<size_t>(nstate));
    C_state.resize(static_cast<size_t>(nstate));
    equal_weights = true;
    const auto civecs = fci->civectors();
    double max_res = 0.0;
    std::vector<double> hc_tmp(static_cast<size_t>(ndet));
    for (int s = 0; s < nstate; ++s) {
      weights[s] = fci->weight(s);
      if (s > 0 && std::fabs(weights[s] - weights[0]) > 1.0e-12) equal_weights = false;
      E_state_act[s] = fci->energy(s) - nuc_core;
      C_state[s].assign(civecs->data(s)->data(), civecs->data(s)->data() + ndet);
      dgemv_("N", ndet, ndet, 1.0, H_ci.data(), ndet, C_state[s].data(), 1, 0.0, hc_tmp.data(), 1);
      double res2 = 0.0;
      for (int I = 0; I < ndet; ++I) {
        const double d = hc_tmp[I] - E_state_act[s] * C_state[s][I];
        res2 += d * d;
      }
      max_res = std::max(max_res, std::sqrt(res2 / static_cast<double>(std::max(1, ndet))));
    }
    const double res_limit = std::max(1.0e-6, 100.0 * fci->thresh());
    if (!std::isfinite(max_res) || max_res > res_limit) {
      if (mpi__->rank() == 0) {
        std::cout << "    * CASOPT RelaxedCISchur skipped: H_CI eigen-residual_rms "
                  << std::scientific << max_res << " > " << res_limit << std::endl;
      }
      return false;
    }

    // 5. Diagonalize H_CI once and filter to the target spin sector cleanly!
    VectorB evals(ndet);
    H_ci.diagonalize(evals);

    // Filter eigenvectors: keep ONLY those in the target spin sector (via exact <S^2> expectation,
    // which NEVER throws on triplet/quintet eigenstates!) and, when equal_weights, exclude SA states.
    eigvals.clear();
    std::vector<int> kept_cols;
    kept_cols.reserve(static_cast<size_t>(ndet));
    auto probe = std::make_shared<Civec>(detex);
    std::copy_n(C_state[0].data(), ndet, probe->data());
    const double target_s2 = probe->spin_expectation();
    for (int col = 0; col < ndet; ++col) {
      const double* v = H_ci.element_ptr(0, col);
      // Overlap with SA model space
      double ov2 = 0.0;
      for (int s = 0; s < nstate; ++s) {
        const double ov = ddot_(ndet, v, 1, C_state[s].data(), 1);
        ov2 += ov * ov;
      }
      if (equal_weights && ov2 > 0.5) continue;

      // Spin-sector filter using exact <v|S^2|v>
      std::copy_n(v, ndet, probe->data());
      const double s2 = probe->spin_expectation();
      if (std::fabs(s2 - target_s2) > 1.0e-3) continue;

      // Project out any tiny residual overlap with SA model space
      if (equal_weights) {
        for (int s = 0; s < nstate; ++s) {
          const double ov = ddot_(ndet, probe->data(), 1, C_state[s].data(), 1);
          daxpy_(ndet, -ov, C_state[s].data(), 1, probe->data(), 1);
        }
      }
      const double nrm2 = probe->norm();
      if (nrm2 < 0.5) continue;
      probe->scale(1.0 / nrm2);
      std::copy_n(probe->data(), ndet, H_ci.element_ptr(0, col));
      kept_cols.push_back(col);
      eigvals.push_back(evals(col));
    }

    nvalid = static_cast<int>(kept_cols.size());
    // Audit B3 exact-math safeguard: reject singular/crossing external response
    // denominators explicitly instead of silently zeroing out physical directions.
    for (int s = 0; s < nstate; ++s) {
      if (weights[s] == 0.0) continue;
      for (int k = 0; k < nvalid; ++k) {
        const double denom = eigvals[k] - E_state_act[s];
        if (std::fabs(denom) <= gap_floor || (equal_weights && denom <= gap_floor)) {
          if (mpi__->rank() == 0 && cfg.profile) {
            std::cout << "    * CASOPT RelaxedCISchur skipped this macro-step: near-singular CI gap "
                      << std::scientific << denom << " <= " << gap_floor << std::endl;
          }
          return false;
        }
      }
    }
    V_valid.resize(static_cast<size_t>(ndet) * static_cast<size_t>(nvalid));
    for (int k = 0; k < nvalid; ++k) {
      std::copy_n(H_ci.element_ptr(0, kept_cols[k]), ndet,
                  V_valid.data() + static_cast<size_t>(ndet) * k);
    }

    // 6. Precompute D_state[s](ndet, npair) = S_p * c^(s)
    D_state.resize(static_cast<size_t>(nstate));
    for (int s = 0; s < nstate; ++s) {
      D_state[s].assign(static_cast<size_t>(ndet) * npair, 0.0);
      for (int p = 0; p < npair; ++p) {
        apply_Sp(p, 1.0, C_state[s].data(), D_state[s].data() + static_cast<size_t>(ndet) * p);
      }
    }

    ready = true;
    return true;
  }

  // Add exact CI Schur complement contribution:
  //   sigma_out += -2 * sum_s w_s * X_s^T [Pi_s (H_CI - E_s) Pi_s]^+ X_s * trot
  // where trot and sigma_out are in the POST-natural active basis A_nat = A_pre * U_nat.
  void add_ci_schur_to_sigma(
      const RotFile& trot,
      const Matrix& coeff,
      const Matrix& cfock,
      const MacroDFCache& cache,
      const Matrix& u_nat,
      RotFile& sigma_out) const {
    if (!ready || !cache.ci_factors_ready || nvalid == 0) return;
    const int a2 = a * a;

    std::vector<double> dhp, dg_pq;
    ci_schur_detail::compute_pre_integral_deriv(trot, coeff, cfock, cache, u_nat, dhp, dg_pq);

    // Step 3: Solve exact target-spin CI response z_s = A_s^{-1} (Pi_s dH c^(s))
    std::vector<double> g1_pre(static_cast<size_t>(a2), 0.0);
    std::vector<double> g2_pre(static_cast<size_t>(a2) * a2, 0.0);

    std::vector<double> W_mat(static_cast<size_t>(ndet) * npair);
    std::vector<double> b_s(static_cast<size_t>(ndet));
    std::vector<double> y_eig(static_cast<size_t>(nvalid));
    std::vector<double> z_s(static_cast<size_t>(ndet));
    std::vector<double> Z_mat(static_cast<size_t>(ndet) * npair);
    std::vector<double> g1_p(static_cast<size_t>(npair));
    std::vector<double> g2_pq(static_cast<size_t>(npair) * npair);

    for (int s = 0; s < nstate; ++s) {
      const double ws = weights[s];
      if (ws == 0.0) continue;
      dgemv_("N", ndet, npair, 1.0, D_state[s].data(), ndet, dhp.data(), 1, 0.0, b_s.data(), 1);
      dgemm_("N", "N", ndet, npair, npair, 1.0, D_state[s].data(), ndet, dg_pq.data(), npair, 0.0, W_mat.data(), ndet);
      for (int p = 0; p < npair; ++p) {
        apply_Sp(p, 0.5, W_mat.data() + static_cast<size_t>(ndet) * p, b_s.data());
      }

      if (equal_weights) {
        for (int r = 0; r < nstate; ++r) {
          const double ov = ddot_(ndet, b_s.data(), 1, C_state[r].data(), 1);
          daxpy_(ndet, -ov, C_state[r].data(), 1, b_s.data(), 1);
        }
      } else {
        const double ov = ddot_(ndet, b_s.data(), 1, C_state[s].data(), 1);
        daxpy_(ndet, -ov, C_state[s].data(), 1, b_s.data(), 1);
      }

      dgemv_("T", ndet, nvalid, 1.0, V_valid.data(), ndet, b_s.data(), 1, 0.0, y_eig.data(), 1);
      for (int k = 0; k < nvalid; ++k) {
        const double denom = eigvals[k] - E_state_act[s];
        y_eig[k] /= denom;
      }
      dgemv_("N", ndet, nvalid, 1.0, V_valid.data(), ndet, y_eig.data(), 1, 0.0, z_s.data(), 1);

      dgemv_("T", ndet, npair, 1.0, D_state[s].data(), ndet, z_s.data(), 1, 0.0, g1_p.data(), 1);
      std::fill(Z_mat.begin(), Z_mat.end(), 0.0);
      for (int p = 0; p < npair; ++p) {
        apply_Sp(p, 1.0, z_s.data(), Z_mat.data() + static_cast<size_t>(ndet) * p);
      }
      dgemm_("T", "N", npair, npair, ndet, 1.0, Z_mat.data(), ndet, D_state[s].data(), ndet, 0.0, g2_pq.data(), npair);

      ci_schur_detail::accumulate_transition_rdms_from_pair_grams(
          a, npair, ws, g1_p.data(), g2_pq.data(), g1_pre, g2_pre);
    }

    ci_schur_detail::apply_adjoint_rdms_to_sigma(a, coeff, cfock, cache, u_nat, g1_pre, g2_pre, sigma_out);
  }
};

}  // namespace casopt
}  // namespace bagel

#endif  // CASSCF_OPT_CASOPT_RELAXED_HESSIAN_H
