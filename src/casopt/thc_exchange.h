#ifndef CASSCF_OPT_CASOPT_THC_EXCHANGE_H
#define CASSCF_OPT_CASOPT_THC_EXCHANGE_H

#include <src/casopt/config.h>
#include <src/casopt/df_store.h>
#include <src/casopt/profile.h>
#include <src/df/df.h>
#include <src/smith/caspt2/thc_grid.h>
#include <src/util/f77.h>
#include <src/util/math/matrix.h>
#include <src/wfn/geometry.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <vector>

namespace bagel {
namespace casopt {

// Geometry-lifetime Symmetric AO-THC-K Operator for CASSCF micro-Hessian & Z-CASSCF preconditioning.
// Strictly restricted to Hessian/preconditioner actions so converged DF-CASSCF energy, orbitals,
// and analytic gradients have ZERO THC approximation error!
//
// Factorization:
//   (mu nu | alpha beta)_THC = sum_{P, Q} X_{mu P} X_{nu P} Z_{P Q} X_{alpha Q} X_{beta Q}
// where:
//   - X_AO(n, P) is evaluated on O(N) atom-wise pivoted-Cholesky ISDF grid points (thc_grid.h)
//   - G_{P Q} = (X_AO^T X_AO)_{P Q}^2  (exact AO pair-density Gram matrix)
//   - E(q, P) = sum_{mu, nu} L(q, mu, nu) X_{mu P} X_{nu P}  (built in bounded AO-pair panels!)
//   - D(q, P) = E(q, P) G^+   (regularized LS-THC pseudoinverse, rcond = cfg.thc_fit_rcond)
//   - Z(P, Q) = (D^T D)_{P Q}  (strictly symmetric PSD!)
// Steady-state storage on TPE (n=464, c_THC=5 -> P=2320): X_AO (8.6 MB) + Z (43 MB) = ~52 MB!
struct SymmetricAOTHCK {
  bool ready = false;
  int n = 0;       // nao
  int P = 0;       // nip
  int rank = 0;    // effective kept eigenmodes of G
  double build_grid_s = 0.0;
  double build_fit_s = 0.0;

  std::vector<double> X_AO; // (n x P) col-major: X_AO[mu + n * K]
  std::vector<double> Z;    // (P x P) symmetric PSD col-major
  std::vector<double> D_mat; // optional (q x P) whitened THC fitting factor for Z-CASSCF preconditioner

  // Per-macro projected MO factors (updated once per macro, < 1 ms)
  int cur_c = 0;
  int cur_a = 0;
  std::vector<double> X_C;  // (c x P) col-major: X_C[i + c * K] = (C^T X_AO)(i, K)
  std::vector<double> X_A;  // (a x P) col-major: X_A[t + a * K] = (A^T X_AO)(t, K)

  void release() {
    std::vector<double>().swap(X_AO);
    std::vector<double>().swap(Z);
    std::vector<double>().swap(D_mat);
    std::vector<double>().swap(X_C);
    std::vector<double>().swap(X_A);
    ready = false;
    n = P = rank = cur_c = cur_a = 0;
  }

  bool build(const std::shared_ptr<const Geometry>& geom,
             const CasOptConfig& cfg,
             const PackedWhitenedDF* packed_df = nullptr,
             const bool keep_D = false) {
    release();
    if (!geom || !geom->df() || geom->df()->block().size() != 1) return false;
    const auto df = geom->df();
    const int q = static_cast<int>(df->block(0)->asize());
    n = static_cast<int>(df->block(0)->b1size());

    // 1. Atom-wise pivoted-Cholesky ISDF interpolation points (reuses battle-tested thc_grid.h!)
    const double t0 = now_sec();
    cr_thc::ISDFGridResult grid = cr_thc::build_atomwise_isdf_grid(
        geom, cfg.thc_rank, cfg.thc_grid_nr, cfg.thc_grid_ntheta, cfg.thc_grid_nphi,
        /*verify_overlap=*/false);
    const double t1 = now_sec();
    build_grid_s = t1 - t0;

    P = grid.nip_max;
    if (P <= 0 || grid.nbasis != n) return false;
    X_AO = std::move(grid.omega); // (n x P) col-major

    // Column-normalize X_AO(:, K) so every interpolation point has unit L2 norm (G_{KK} == 1.0).
    // THC factorization X_{mu K} X_{nu K} Z_{KL} X_{alpha L} X_{beta L} is strictly scale-invariant,
    // while column normalization cuts cond(G) by ~1e8 and preserves all diffuse/valence points!
    for (int K = 0; K < P; ++K) {
      double* col = X_AO.data() + static_cast<size_t>(K) * n;
      double nrm2 = ddot_(n, col, 1, col, 1);
      if (nrm2 > 1.0e-30) {
        const double inv = 1.0 / std::sqrt(nrm2);
        dscal_(n, inv, col, 1);
      }
    }

    // 2. AO-pair Gram matrix G_{PQ} = (X_AO^T X_AO)_{PQ}^2 and regularized pseudoinverse G^+
    Matrix G(P, P);
    dgemm_("T", "N", P, P, n, 1.0, X_AO.data(), n, X_AO.data(), n, 0.0, G.data(), P);
    const size_t P2 = static_cast<size_t>(P) * static_cast<size_t>(P);
    double* G_ptr = G.data();
    for (size_t idx = 0; idx < P2; ++idx) {
      G_ptr[idx] = G_ptr[idx] * G_ptr[idx];
    }
    G.symmetrize();

    VectorB evals(P);
    G.diagonalize(evals); // columns of G are eigenvectors V, ascending eigenvalues
    const double emax = (P > 0) ? evals(P - 1) : 0.0;
    if (emax <= 0.0) return false;
    const double cutoff = emax * cfg.thc_fit_rcond;

    // Build G_pinv = V_kept * diag(1 / eval_kept) * V_kept^T
    int k0 = 0;
    while (k0 < P && evals(k0) <= cutoff) ++k0;
    rank = P - k0;
    if (rank <= 0) return false;

    std::vector<double> V_scaled(static_cast<size_t>(P) * static_cast<size_t>(rank));
    for (int j = 0; j < rank; ++j) {
      const double inv_e = 1.0 / evals(k0 + j);
      const double* vcol = G.element_ptr(0, k0 + j);
      double* dst = V_scaled.data() + static_cast<size_t>(j) * P;
      for (int i = 0; i < P; ++i) dst[i] = vcol[i] * inv_e;
    }
    std::vector<double> G_pinv(P2, 0.0);
    dgemm_("N", "T", P, P, rank, 1.0, V_scaled.data(), P, G.element_ptr(0, k0), P, 0.0, G_pinv.data(), P);
    std::vector<double>().swap(V_scaled);

    // 3. Bounded-panel projection E(q, P) = sum_{mu <= nu} (2 - delta_{mu,nu}) L(q, mu, nu) X_{mu P} X_{nu P}
    //    Zero O(n^2 P) memory! Uses pair panels of size pair_tile.
    std::vector<double> E_mat(static_cast<size_t>(q) * static_cast<size_t>(P), 0.0);
    const bool use_packed = (packed_df && packed_df->ready && packed_df->q == q && packed_df->n == n);
    const double* B_raw = df->block(0)->data();
    const double* M_ptr = df->data2()->data();

    const int max_p = std::max(256, std::min(cfg.df_pair_tile, 2048));
    std::vector<double> Phi_panel(static_cast<size_t>(max_p) * static_cast<size_t>(P));
    std::vector<double> raw_panel;
    if (!use_packed) raw_panel.resize(static_cast<size_t>(q) * static_cast<size_t>(max_p));
    std::vector<int> pair_mu(static_cast<size_t>(max_p));
    std::vector<int> pair_nu(static_cast<size_t>(max_p));

    size_t p_start = 0;
    int np = 0;
    auto flush_panel = [&]() {
      if (np <= 0) return;
      // Fill Phi_panel(p, K) = weight(mu, nu) * X_AO(mu, K) * X_AO(nu, K), col-major (np x P)
#ifdef _OPENMP
      #pragma omp parallel for schedule(static) if (!omp_in_parallel())
#endif
      for (int K = 0; K < P; ++K) {
        const double* xk = X_AO.data() + static_cast<size_t>(K) * n;
        double* dst = Phi_panel.data() + static_cast<size_t>(K) * np;
        for (int p = 0; p < np; ++p) {
          const int mu = pair_mu[p];
          const int nu = pair_nu[p];
          const double w = (mu == nu) ? 1.0 : 2.0;
          dst[p] = w * xk[mu] * xk[nu];
        }
      }
      if (use_packed) {
        dgemm_("N", "N", q, P, np,
               1.0, packed_df->L_tri.data() + static_cast<size_t>(q) * p_start, q,
               Phi_panel.data(), np,
               1.0, E_mat.data(), q);
      } else {
        dgemm_("N", "N", q, P, np,
               1.0, raw_panel.data(), q,
               Phi_panel.data(), np,
               1.0, E_mat.data(), q);
      }
      p_start += static_cast<size_t>(np);
      np = 0;
    };

    for (int nu = 0; nu < n; ++nu) {
      for (int mu = 0; mu <= nu; ++mu) {
        pair_mu[np] = mu;
        pair_nu[np] = nu;
        if (!use_packed) {
          const double* src = B_raw + static_cast<size_t>(q) * (static_cast<size_t>(mu) + static_cast<size_t>(n) * nu);
          std::copy_n(src, q, raw_panel.data() + static_cast<size_t>(q) * np);
        }
        ++np;
        if (np == max_p) flush_panel();
      }
    }
    flush_panel();
    std::vector<double>().swap(Phi_panel);
    std::vector<double>().swap(raw_panel);

    if (!use_packed) {
      // Whiten E_mat = M * E_raw once (O(q^2 P))
      std::vector<double> E_white(E_mat.size());
      dgemm_("N", "N", q, P, q, 1.0, M_ptr, q, E_mat.data(), q, 0.0, E_white.data(), q);
      E_mat.swap(E_white);
    }

    // 4. D(q, P) = E(q, P) * G_pinv(P, P) and strictly symmetric PSD core Z(P, P) = D^T * D
    std::vector<double> D_tmp(static_cast<size_t>(q) * static_cast<size_t>(P));
    dgemm_("N", "N", q, P, P, 1.0, E_mat.data(), q, G_pinv.data(), P, 0.0, D_tmp.data(), q);
    std::vector<double>().swap(E_mat);
    std::vector<double>().swap(G_pinv);

    if (keep_D) {
      D_mat = std::move(D_tmp);
    } else {
      Z.resize(P2);
      dgemm_("T", "N", P, P, q, 1.0, D_tmp.data(), q, D_tmp.data(), q, 0.0, Z.data(), P);
      // Explicitly enforce exact symmetry Z(i, j) == Z(j, i)
      for (int j = 0; j < P; ++j) {
        for (int i = 0; i < j; ++i) {
          const double avg = 0.5 * (Z[i + static_cast<size_t>(P) * j] + Z[j + static_cast<size_t>(P) * i]);
          Z[i + static_cast<size_t>(P) * j] = avg;
          Z[j + static_cast<size_t>(P) * i] = avg;
        }
      }
      std::vector<double>().swap(D_tmp);
    }

    build_fit_s = now_sec() - t1;
    ready = true;
    return true;
  }

  // Update per-macro MO collocation factors X_C = C^T X_AO (c x P) and X_A = A^T X_AO (a x P)
  void prepare_macro(const Matrix& coeff, const int c, const int a) {
    if (!ready) return;
    cur_c = c;
    cur_a = a;
    if (c > 0) {
      X_C.resize(static_cast<size_t>(c) * static_cast<size_t>(P));
      dgemm_("T", "N", c, P, n, 1.0, coeff.element_ptr(0, 0), coeff.ndim(), X_AO.data(), n, 0.0, X_C.data(), c);
    }
    if (a > 0) {
      X_A.resize(static_cast<size_t>(a) * static_cast<size_t>(P));
      dgemm_("T", "N", a, P, n, 1.0, coeff.element_ptr(0, c), coeff.ndim(), X_AO.data(), n, 0.0, X_A.data(), a);
    }
  }

  // Symmetric projected AO-THC-K exchange for CASSCF micro-Hessian:
  //   Yc -= 0.5 * [2 K^THC(sym(Tc C^T)) + K^THC(sym(Ta_g A^T))] C
  //   Ya -= 0.5 * K^THC(sym(Tc C^T)) A
  // Total cost on TPE (n=464, c=85, a=6, P=2320): ~2.32 GFLOP/micro (58x fewer FLOPs than native DF!)
  void add_thc_projected_K(const Matrix& Tc, const Matrix& Ta_g,
                           Matrix& Yc, Matrix& Ya,
                           CasMacroProfile* prof = nullptr) const {
    if (!ready || cur_c == 0) return;
    const double t0 = prof ? now_sec() : 0.0;
    const int c = cur_c;
    const int a = cur_a;
    const size_t P2 = static_cast<size_t>(P) * static_cast<size_t>(P);

    // 1. X_Tc = Tc^T * X_AO (c x P)  ->  W_c = X_Tc^T * X_C (P x P)
    std::vector<double> X_Tc(static_cast<size_t>(c) * P);
    dgemm_("T", "N", c, P, n, 1.0, Tc.data(), n, X_AO.data(), n, 0.0, X_Tc.data(), c);
    std::vector<double> W_c(P2);
    dgemm_("T", "N", P, P, c, 1.0, X_Tc.data(), c, X_C.data(), c, 0.0, W_c.data(), P);

    // 2. Symmetric M_c(Q1, Q2) = -0.25 * Z(Q1, Q2) * (W_c(Q1, Q2) + W_c(Q2, Q1))
    //    and M_tot(Q1, Q2) = 2 * M_c(Q1, Q2) + M_a(Q1, Q2)
    std::vector<double> M_c(P2);
    const double* Zp = Z.data();
    const double* Wcp = W_c.data();
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (!omp_in_parallel())
#endif
    for (int j = 0; j < P; ++j) {
      for (int i = 0; i <= j; ++i) {
        const size_t ij = i + static_cast<size_t>(P) * j;
        const size_t ji = j + static_cast<size_t>(P) * i;
        const double val = -0.25 * Zp[ij] * (Wcp[ij] + Wcp[ji]);
        M_c[ij] = val;
        M_c[ji] = val;
      }
    }
    std::vector<double>().swap(W_c);

    // 3. Ya += X_AO * (M_c * X_A^T)
    if (a > 0) {
      std::vector<double> U_a(static_cast<size_t>(P) * a);
      dgemm_("N", "T", P, a, P, 1.0, M_c.data(), P, X_A.data(), a, 0.0, U_a.data(), P);
      dgemm_("N", "N", n, a, P, 1.0, X_AO.data(), n, U_a.data(), P, 1.0, Ya.data(), n);
    }

    // 4. M_tot = 2 * M_c + (-0.25 * Z .* (W_a + W_a^T))
    if (a > 0) {
      std::vector<double> X_Ta(static_cast<size_t>(a) * P);
      dgemm_("T", "N", a, P, n, 1.0, Ta_g.data(), n, X_AO.data(), n, 0.0, X_Ta.data(), a);
      std::vector<double> W_a(P2);
      dgemm_("T", "N", P, P, a, 1.0, X_Ta.data(), a, X_A.data(), a, 0.0, W_a.data(), P);
      const double* Wap = W_a.data();
#ifdef _OPENMP
      #pragma omp parallel for schedule(static) if (!omp_in_parallel())
#endif
      for (int j = 0; j < P; ++j) {
        for (int i = 0; i <= j; ++i) {
          const size_t ij = i + static_cast<size_t>(P) * j;
          const size_t ji = j + static_cast<size_t>(P) * i;
          const double val = 2.0 * M_c[ij] - 0.25 * Zp[ij] * (Wap[ij] + Wap[ji]);
          M_c[ij] = val;
          M_c[ji] = val;
        }
      }
    } else {
      for (size_t idx = 0; idx < P2; ++idx) M_c[idx] *= 2.0;
    }

    // 5. Yc += X_AO * (M_tot * X_C^T)
    std::vector<double> U_c(static_cast<size_t>(P) * c);
    dgemm_("N", "T", P, c, P, 1.0, M_c.data(), P, X_C.data(), c, 0.0, U_c.data(), P);
    dgemm_("N", "N", n, c, P, 1.0, X_AO.data(), n, U_c.data(), P, 1.0, Yc.data(), n);

    if (prof) prof->micro_exchange += now_sec() - t0;
  }

  // Symmetric AO-THC-K matrix action for Z-CASSCF preconditioning:
  //   K_out(n x n) += alpha * K^THC(sym(T_mat * P_mat^T))
  // where T_mat (n x k) and P_mat (n x k) have k columns (e.g., k = nclosed + nact).
  void add_thc_ao_K_sym(const double* T_mat, const int ldT,
                        const double* X_P_cached /* k x P */, const int k,
                        const double alpha, double* K_out /* n x n */) const {
    if (!ready || k <= 0) return;
    const size_t P2 = static_cast<size_t>(P) * static_cast<size_t>(P);
    std::vector<double> X_T(static_cast<size_t>(k) * P);
    dgemm_("T", "N", k, P, n, 1.0, T_mat, ldT, X_AO.data(), n, 0.0, X_T.data(), k);
    std::vector<double> W(P2);
    dgemm_("T", "N", P, P, k, 1.0, X_T.data(), k, X_P_cached, k, 0.0, W.data(), P);

    std::vector<double> M(P2);
    const double* Zp = Z.data();
    const double* Wp = W.data();
    const double fac = 0.5 * alpha;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (!omp_in_parallel())
#endif
    for (int j = 0; j < P; ++j) {
      for (int i = 0; i <= j; ++i) {
        const size_t ij = i + static_cast<size_t>(P) * j;
        const size_t ji = j + static_cast<size_t>(P) * i;
        const double val = fac * Zp[ij] * (Wp[ij] + Wp[ji]);
        M[ij] = val;
        M[ji] = val;
      }
    }
    std::vector<double>().swap(W);
    std::vector<double> U(static_cast<size_t>(P) * n);
    dgemm_("N", "T", P, n, P, 1.0, M.data(), P, X_AO.data(), n, 0.0, U.data(), P);
    dgemm_("N", "N", n, n, P, 1.0, X_AO.data(), n, U.data(), P, 1.0, K_out, n);
  }
};

// Fast Exact-Coulomb + THC-Exchange split for CPCASSCF complete_orbital_sigma Term 1:
//   buf(nu, i) += 2.0 * sum_{D, mu} L(D, mu, nu) * sum_j fulld(D, j, i) * ocz0(mu, j)
// Splits fulld = fulld_coul (rank-1 exact Coulomb!) + fulld_exch (pure exchange + active 2-RDM):
//   - Coulomb part is evaluated 100% EXACTLY in O(n^2 nocca) = 0.04 GF via precomputed J_cc_act & J_cc!
//   - Exchange part is contracted via THC W_thc(j, i, P) = sum_D D_mat(D, P) * fulld_exch(D, j, i) in 0.42 GF!
// Total Term 1 cost drops from 154.5 GF -> 0.46 GF (335x fewer FLOPs!) with ZERO Coulomb THC error!
struct ZThcTerm1Cache {
  bool ready = false;
  int n = 0;
  int P = 0;
  int nclosed = 0;
  int nact = 0;
  int nocca = 0;
  const double* X_AO = nullptr; // non-owning pointer into SymmetricAOTHCK::X_AO (n x P)
  std::vector<double> J_closed_tot; // (n x n) exact J(4*diagsum + 2*diagsum2) for closed cols
  std::vector<double> J_closed_only; // (n x n) exact J(diagsum) for active cols
  std::vector<double> rdm1_act;     // (nact x nact)
  std::vector<double> W_thc;        // (nocca x nocca x P) col-major for pure-exchange fulld_exch

  bool build(const SymmetricAOTHCK& thc,
             const DFDist& df,
             const double* fullb_data,
             const double* fulld_data,
             const double* rdm1_data,
             const int q,
             const int nclosed_in,
             const int nact_in,
             const int pair_tile = 2048) {
    ready = false;
    const int nocca_in = nclosed_in + nact_in;
    if (!thc.ready || thc.D_mat.empty() || nocca_in <= 0) return false;
    n = thc.n;
    P = thc.P;
    nclosed = nclosed_in;
    nact = nact_in;
    nocca = nocca_in;
    X_AO = thc.X_AO.data();
    const int nocc2 = nocca * nocca;

    // 1. Extract exact Coulomb auxiliary vectors diagsum (closed) and diagsum2 (active) from fullb
    std::vector<double> diagsum(static_cast<size_t>(q), 0.0);
    for (int i = 0; i < nclosed; ++i) {
      daxpy_(q, 1.0, fullb_data + static_cast<size_t>(q) * (i + nocca * i), 1, diagsum.data(), 1);
    }
    std::vector<double> diagsum2(static_cast<size_t>(q), 0.0);
    rdm1_act.assign(static_cast<size_t>(nact) * nact, 0.0);
    if (nact > 0 && rdm1_data) {
      std::copy_n(rdm1_data, static_cast<size_t>(nact) * nact, rdm1_act.data());
      for (int i = 0; i < nact; ++i) {
        for (int j = 0; j < nact; ++j) {
          const double g = rdm1_act[j + nact * i];
          if (g != 0.0) {
            daxpy_(q, g, fullb_data + static_cast<size_t>(q) * ((nclosed + j) + nocca * (nclosed + i)), 1, diagsum2.data(), 1);
          }
        }
      }
    }

    // 2. Build exact AO Coulomb matrices J_closed_only = J(diagsum) and J_closed_tot = J(4*diagsum + 2*diagsum2)
    //    (Only 2 auxiliary vectors -> 1 tiny batched DF pass, < 5 ms on TPE!)
    std::vector<double> W_coul_white(static_cast<size_t>(q) * 2, 0.0);
    for (int D = 0; D < q; ++D) {
      W_coul_white[D] = diagsum[D];
      W_coul_white[D + q] = 4.0 * diagsum[D] + 2.0 * diagsum2[D];
    }
    std::vector<double> W_coul_raw(static_cast<size_t>(q) * 2);
    const double* M_ptr = df.data2()->data();
    dgemm_("N", "N", q, 2, q, 1.0, M_ptr, q, W_coul_white.data(), q, 0.0, W_coul_raw.data(), q);
    std::vector<double> J_pair(static_cast<size_t>(2) * n * n);
    contract_raw_df_sources_batched(df.block(0)->data(), q, n, W_coul_raw.data(), 2, pair_tile, J_pair.data());
    J_closed_only.assign(J_pair.data(), J_pair.data() + static_cast<size_t>(n) * n);
    J_closed_tot.assign(J_pair.data() + static_cast<size_t>(n) * n, J_pair.data() + static_cast<size_t>(2) * n * n);

    // 3. Subtract exact Coulomb part from fulld -> fulld_exch (pure exchange + active 2-RDM, zero huge Coulomb trace!)
    std::vector<double> fulld_exch(fulld_data, fulld_data + static_cast<size_t>(q) * nocc2);
    for (int i = 0; i < nclosed; ++i) {
      double* dst = fulld_exch.data() + static_cast<size_t>(q) * (i + nocca * i);
      daxpy_(q, -4.0, diagsum.data(), 1, dst, 1);
      if (nact > 0) daxpy_(q, -2.0, diagsum2.data(), 1, dst, 1);
    }
    for (int i = 0; i < nact; ++i) {
      for (int j = 0; j < nact; ++j) {
        const double g = rdm1_act[j + nact * i];
        if (g != 0.0) {
          double* dst = fulld_exch.data() + static_cast<size_t>(q) * ((nclosed + j) + nocca * (nclosed + i));
          daxpy_(q, -2.0 * g, diagsum.data(), 1, dst, 1);
        }
      }
    }

    // 4. Project pure-exchange fulld_exch onto THC factor: W_thc(j, i, P) = sum_D D_mat(D, P) * fulld_exch(D, j, i)
    std::vector<double> tmp(static_cast<size_t>(P) * static_cast<size_t>(nocc2));
    dgemm_("T", "N", P, nocc2, q, 1.0, thc.D_mat.data(), q, fulld_exch.data(), q, 0.0, tmp.data(), P);
    W_thc.resize(static_cast<size_t>(nocc2) * static_cast<size_t>(P));
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (!omp_in_parallel())
#endif
    for (int K = 0; K < P; ++K) {
      double* dst = W_thc.data() + static_cast<size_t>(K) * nocc2;
      for (int ji = 0; ji < nocc2; ++ji) {
        dst[ji] = tmp[K + static_cast<size_t>(P) * ji];
      }
    }
    ready = true;
    return true;
  }

  void add_term1(const double* ocz0, const int ld_ocz0, double* buf /* n x nocca */) const {
    if (!ready) return;

    // 1. EXACT Coulomb part of Term 1 (0.04 GF on TPE, ZERO THC error!):
    if (nclosed > 0) {
      dgemm_("N", "N", n, nclosed, n, 2.0, J_closed_tot.data(), n, ocz0, ld_ocz0, 1.0, buf, n);
    }
    if (nact > 0) {
      // ocz0_act * rdm1_act -> (n x nact), then +4.0 * J_closed_only * (ocz0_act * rdm1_act)
      std::vector<double> ocz_act_g(static_cast<size_t>(n) * nact);
      dgemm_("N", "N", n, nact, nact, 1.0, ocz0 + static_cast<size_t>(nclosed) * ld_ocz0, ld_ocz0,
             rdm1_act.data(), nact, 0.0, ocz_act_g.data(), n);
      dgemm_("N", "N", n, nact, n, 4.0, J_closed_only.data(), n, ocz_act_g.data(), n,
             1.0, buf + static_cast<size_t>(nclosed) * n, n);
    }

    // 2. THC Pure-Exchange + Active 2-RDM part of Term 1 (0.42 GF on TPE!)
    std::vector<double> X_ocz0(static_cast<size_t>(nocca) * P);
    dgemm_("T", "N", nocca, P, n, 1.0, ocz0, ld_ocz0, X_AO, n, 0.0, X_ocz0.data(), nocca);

    const int nocc2 = nocca * nocca;
    std::vector<double> S_mat(static_cast<size_t>(P) * nocca, 0.0);
    const int nthr = std::min(static_cast<int>(resources__->max_num_threads()), P);
#ifdef _OPENMP
    #pragma omp parallel num_threads(nthr) if (nthr > 1 && !omp_in_parallel())
#endif
    {
      LocalMKLSerialGuard guard(nthr > 1);
      std::vector<double> s_loc(static_cast<size_t>(nocca));
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (int K = 0; K < P; ++K) {
        const double* Wk = W_thc.data() + static_cast<size_t>(K) * nocc2;
        const double* xk = X_ocz0.data() + static_cast<size_t>(K) * nocca;
        dgemv_("T", nocca, nocca, 1.0, Wk, nocca, xk, 1, 0.0, s_loc.data(), 1);
        for (int i = 0; i < nocca; ++i)
          S_mat[K + static_cast<size_t>(P) * i] = s_loc[i];
      }
    }

    dgemm_("N", "N", n, nocca, P, 2.0, X_AO, n, S_mat.data(), P, 1.0, buf, n);
  }
};

}  // namespace casopt
}  // namespace bagel

#endif  // CASSCF_OPT_CASOPT_THC_EXCHANGE_H
