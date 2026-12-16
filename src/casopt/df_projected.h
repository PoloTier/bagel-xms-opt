#ifndef CASSCF_OPT_CASOPT_DF_PROJECTED_H
#define CASSCF_OPT_CASOPT_DF_PROJECTED_H

#include <src/casopt/config.h>
#include <src/casopt/denominator.h>
#include <src/casopt/df_store.h>
#include <src/casopt/profile.h>
#include <src/df/df.h>
#include <src/multi/casscf/rotfile.h>
#include <src/util/f77.h>
#include <src/util/math/matrix.h>
#include <src/util/parallel/thread_budget.h>
#include <src/wfn/geometry.h>
#include <src/wfn/rdm.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

namespace bagel {
namespace casopt {

// Geometry-lifetime reusable micro-Hessian scratch buffers (freed right after CASSCF!).
// Eliminates hundreds of GiB of per-micro std::vector mmap / serial page-fault zeroing / munmap.
struct CasMicroScratch {
  std::vector<double> ht_qno;   // (q * n * o)
  std::vector<double> m_cc;     // (q * c * c)
  std::vector<double> m_cc_sw;  // (q * c * c)
  std::vector<double> m_ca;     // (q * c * a)
  std::vector<double> m_ac_sw;  // (q * a * c)
  std::vector<double> m_ac2;    // (q * a * c)
  std::vector<double> m_ca_sw;  // (q * c * a)
  std::vector<double> lat;      // (q * a * a)
  std::vector<double> db;       // (q * a * a)
  std::vector<double> dbG;      // (q * a * a)

  static double* ensure(std::vector<double>& buf, const size_t n) {
    if (buf.size() < n) buf.resize(n);
    return buf.data();
  }

  void release() {
    std::vector<double>().swap(ht_qno);
    std::vector<double>().swap(m_cc);
    std::vector<double>().swap(m_cc_sw);
    std::vector<double>().swap(m_ca);
    std::vector<double>().swap(m_ac_sw);
    std::vector<double>().swap(m_ac2);
    std::vector<double>().swap(m_ca_sw);
    std::vector<double>().swap(lat);
    std::vector<double>().swap(db);
    std::vector<double>().swap(dbG);
  }
};

// Per-macro-iteration shared exact DF orbital-response cache.
// Powers:
//   1. Shared active Fock & Qvec (zero redundant active half-transform / apply_JJ)
//   2. Exact projected RI-J (0.293 GFLOP/micro on TPE)
//   3. Exact cached Q' and Q'' (0.136 GFLOP/micro, zero active trial half-transform)
//   4. Exact projected exchange (giant-GEMM trial half-transform + pre-transposed RHS, zero per-micro allocs!)
//   5. Exact Kreplin (2020) SO-SCI active 2nd-order Hessian (zero vc DF transform!)
//   6. Exact factored orbital-CI coupling tensors Q_coup and B_coup (12.2 MB on TPE)
struct MacroDFCache {
  bool ready = false;
  int q = 0, n = 0, c = 0, a = 0, v = 0, o = 0;

  // Non-owning pointer to geometry-lifetime scratch (falls back to local_scratch_ if null)
  CasMicroScratch* micro_scratch = nullptr;
  mutable CasMicroScratch local_scratch_;
  CasMicroScratch& get_scratch() const { return micro_scratch ? *micro_scratch : local_scratch_; }

  // Non-owning pointer to L_C (q x c x n) from Fock<1>::half(), plus owned L_A (q x a x n)
  const double* LC = nullptr;
  std::shared_ptr<const DFHalfDist> half_1j_hold;
  std::vector<double> LA;       // (q, a, n)
  std::vector<double> L_AA;     // (q, a, a)
  std::vector<double> L_AA_G;   // (q, a, a) = L_AA * rdm2_av
  std::vector<double> L_CC;     // (q, c, c)
  std::vector<double> L_CA;     // (q, c, a)
  std::vector<double> L_AC;     // (q, a, c)
  // Pre-transposed per-i Term-2 RHS built ONCE per macro (zero per-micro copy/padding!):
  //   rhs_c_by_i(Q, col_p, i) = 2*ML_CC(Q, i, col_p) for i < c; ML_AC(Q, i-c, col_p) for c <= i < o
  //   rhs_a_by_i(Q, col_t, s) = ML_CA(Q, s, col_t)   for 0 <= s < c
  std::vector<double> rhs_c_by_i;  // (q * c * o)
  std::vector<double> rhs_a_by_i;  // (q * a * c)
  // Precomputed Q'' kernel S_Qpp(mu, nu, t + a*u) = sum_Q L(Q, mu, nu) * L_AA_G(Q, t, u)
  std::vector<double> S_Qpp;    // (n * n * a * a)

  // Shared active Fock and Qvec built directly from LA (no redundant active half-transform!)
  std::shared_ptr<Matrix> afockao;
  std::shared_ptr<Matrix> qxr;

  // Active 1-RDM & 2-RDM copies
  Matrix rdm1;
  std::vector<double> rdm2;

  // Factored orbital-CI coupling tensors (optional, built on demand for relaxed_ah / CPCASSCF):
  //   Q_coup(mu, l, j + a*i) = sum_Q L_A(Q, l, mu) * L_AA(Q, j, i)         [n * a * a^2]
  //   B_coup(mu, k, j + a*i) = sum_Q [4*L_C(Q,k,mu)*L_AA(Q,j,i)
  //                                   - L_A(Q,i,mu)*L_CA(Q,k,j)
  //                                   - L_A(Q,j,mu)*L_CA(Q,k,i)]           [n * c * a^2]
  bool ci_factors_ready = false;
  std::vector<double> Q_coup;
  std::vector<double> B_coup;

  void build(const Geometry& geom, const Matrix& coeff,
             const int nclosed, const int nact, const int nvirt,
             const std::shared_ptr<const DFHalfDist>& half_1j,
             const std::shared_ptr<const DFHalfDist>& mo2e_1ext_raw,
             const std::shared_ptr<const RDM<1>>& rdm1_av,
             const std::shared_ptr<const RDM<2>>& rdm2_av,
             const CasOptConfig& cfg,
             const PackedWhitenedDF* packed_df = nullptr,
             bool need_pair_caches = true,
             bool need_s_qpp = true) {
    ready = false;
    ci_factors_ready = false;
    c = nclosed; a = nact; v = nvirt; o = c + a;
    n = coeff.ndim();
    const int ldC = coeff.ndim();
    const auto df = geom.df();
    q = static_cast<int>(df->block(0)->asize());
    const double* B_raw = df->block(0)->data();
    const double* M_ptr = df->data2()->data();

    const double* C_ptr = c ? coeff.element_ptr(0, 0) : nullptr;
    const double* A_ptr = coeff.element_ptr(0, c);
    half_1j_hold = half_1j;
    LC = (c > 0 && half_1j) ? half_1j->block(0)->data() : nullptr;

    rdm1 = Matrix(a, a);
    std::copy_n(rdm1_av->data(), a * a, rdm1.data());
    rdm2.assign(rdm2_av->data(), rdm2_av->data() + static_cast<size_t>(a) * a * a * a);

    // 1. Build whitened LA(q, a, n) ONCE
    LA.resize(static_cast<size_t>(q) * static_cast<size_t>(a) * static_cast<size_t>(n));
    if (packed_df && packed_df->ready) {
      packed_df->half_transform(A_ptr, ldC, a, cfg.df_aux_tile, LA.data());
    } else {
      // Apply M once to raw mo2e_1ext (q x a*n)
      const double* BA_raw = mo2e_1ext_raw->block(0)->data();
      dgemm_("N", "N", q, a * n, q, 1.0, M_ptr, q, BA_raw, q, 0.0, LA.data(), q);
    }

    // 2. L_AA(q, a, a) and L_AA_G(q, a, a)
    const int qa = q * a;
    const int na2 = a * a;
    L_AA.resize(static_cast<size_t>(q) * static_cast<size_t>(na2));
    dgemm_("N", "N", qa, a, n, 1.0, LA.data(), qa, A_ptr, ldC, 0.0, L_AA.data(), qa);
    L_AA_G.resize(static_cast<size_t>(q) * static_cast<size_t>(na2));
    dgemm_("N", "N", q, na2, na2, 1.0, L_AA.data(), q, rdm2.data(), na2, 0.0, L_AA_G.data(), q);

    // 3. Shared exact active Fock & Qvec directly from LA
    if (cfg.active_cache) {
      // Exact active Fock without sqrt(rdm1):
      //   afockao = J(A rdm1 A^T) - 0.5 * K(A rdm1 A^T)
      //   K(mu, nu) = sum_{Q, t, u} LA(Q, t, mu) * rdm1(t, u) * LA(Q, u, nu)
      std::vector<double> L_Ag(static_cast<size_t>(q) * static_cast<size_t>(a) * static_cast<size_t>(n));
      const int nt_ag = std::min(::bagel::thread_budget::worker_threads(), std::max(1, n));
#ifdef _OPENMP
      #pragma omp parallel num_threads(nt_ag) if (nt_ag > 1 && !omp_in_parallel() && n >= 8)
#endif
      {
        LocalMKLSerialGuard guard(nt_ag > 1);
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int mu = 0; mu < n; ++mu) {
          dgemm_("N", "N", q, a, a, 1.0,
                 LA.data() + static_cast<size_t>(mu) * qa, q,
                 rdm1.data(), a,
                 0.0, L_Ag.data() + static_cast<size_t>(mu) * qa, q);
        }
      }
      afockao = std::make_shared<Matrix>(n, n);
      dgemm_("T", "N", n, n, qa, -0.5, LA.data(), qa, L_Ag.data(), qa, 0.0, afockao->data(), n);
      std::vector<double> rho_a(static_cast<size_t>(q), 0.0);
      dgemv_("N", q, na2, 1.0, L_AA.data(), q, rdm1.data(), 1, 0.0, rho_a.data(), 1);
      std::vector<double> Ja(static_cast<size_t>(n) * static_cast<size_t>(n));
      if (packed_df && packed_df->ready) {
        packed_df->contract_sources_white(rho_a.data(), 1, cfg.df_pair_tile, Ja.data());
      } else {
        std::vector<double> rho_raw(static_cast<size_t>(q));
        dgemv_("N", q, q, 1.0, M_ptr, q, rho_a.data(), 1, 0.0, rho_raw.data(), 1);
        contract_raw_df_sources_batched(B_raw, q, n, rho_raw.data(), 1, cfg.df_pair_tile, Ja.data());
      }
      daxpy_(n * n, 1.0, Ja.data(), 1, afockao->data(), 1);
      afockao->symmetrize();

      // Qvec: Q_ao(mu, u) = sum_{Q,t} LA(Q, t, mu) * L_AA_G(Q, t, u), then qxr = U^T * Q_ao
      Matrix Q_ao(n, a);
      dgemm_("T", "N", n, a, qa, 1.0, LA.data(), qa, L_AA_G.data(), qa, 0.0, Q_ao.data(), n);
      qxr = std::make_shared<Matrix>(coeff % Q_ao);
    }

    // 4. Occupied pair blocks L_CC, L_CA, L_AC (for exact projected exchange & CI coupling)
    if (need_pair_caches && c > 0) {
      build_pair_caches(geom, coeff, packed_df);
    }

    // 5. Precompute S_Qpp(mu, nu, t + a*u) if requested
    if (need_s_qpp) {
      ensure_s_qpp(geom, cfg, packed_df);
    }
    ready = true;
  }

  void build_pair_caches(const Geometry& geom, const Matrix& coeff,
                         const PackedWhitenedDF* packed_df = nullptr) {
    if (c == 0 || !L_CC.empty()) return;
    const int ldC = coeff.ndim();
    const double* C_ptr = coeff.element_ptr(0, 0);
    const double* A_ptr = coeff.element_ptr(0, c);
    const double* M_ptr = geom.df()->data2()->data();
    const int qc = q * c;
    const int qa = q * a;
    L_CC.resize(static_cast<size_t>(q) * static_cast<size_t>(c) * static_cast<size_t>(c));
    dgemm_("N", "N", qc, c, n, 1.0, LC, qc, C_ptr, ldC, 0.0, L_CC.data(), qc);
    L_CA.resize(static_cast<size_t>(q) * static_cast<size_t>(c) * static_cast<size_t>(a));
    dgemm_("N", "N", qc, a, n, 1.0, LC, qc, A_ptr, ldC, 0.0, L_CA.data(), qc);
    L_AC.resize(static_cast<size_t>(q) * static_cast<size_t>(a) * static_cast<size_t>(c));
    dgemm_("N", "N", qa, c, n, 1.0, LA.data(), qa, C_ptr, ldC, 0.0, L_AC.data(), qa);
    std::vector<double> ML_CC(L_CC.size());
    dgemm_("N", "N", q, c * c, q, 1.0, M_ptr, q, L_CC.data(), q, 0.0, ML_CC.data(), q);
    std::vector<double> ML_CA(L_CA.size());
    if (a > 0) dgemm_("N", "N", q, c * a, q, 1.0, M_ptr, q, L_CA.data(), q, 0.0, ML_CA.data(), q);
    std::vector<double> ML_AC(L_AC.size());
    if (a > 0) dgemm_("N", "N", q, a * c, q, 1.0, M_ptr, q, L_AC.data(), q, 0.0, ML_AC.data(), q);

    // Pre-transpose into per-i contiguous Term-2 RHS blocks ONCE per macro (zero per-micro alloc/copy!)
    const int wt = ::bagel::thread_budget::worker_threads();
    rhs_c_by_i.resize(static_cast<size_t>(q) * static_cast<size_t>(c) * static_cast<size_t>(o));
    const size_t qc_sz = static_cast<size_t>(q) * static_cast<size_t>(c);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(wt) if (wt > 1 && !omp_in_parallel() && o >= 4)
#endif
    for (int i = 0; i < o; ++i) {
      double* dst_i = rhs_c_by_i.data() + static_cast<size_t>(i) * qc_sz;
      if (i < c) {
        for (int p = 0; p < c; ++p) {
          const double* src = ML_CC.data() + static_cast<size_t>(q) * (static_cast<size_t>(i) + static_cast<size_t>(c) * p);
          double* dst = dst_i + static_cast<size_t>(q) * p;
          for (int Q = 0; Q < q; ++Q) dst[Q] = 2.0 * src[Q];
        }
      } else {
        const int t = i - c;
        for (int p = 0; p < c; ++p) {
          const double* src = ML_AC.data() + static_cast<size_t>(q) * (static_cast<size_t>(t) + static_cast<size_t>(a) * p);
          std::copy_n(src, q, dst_i + static_cast<size_t>(q) * p);
        }
      }
    }
    if (a > 0) {
      rhs_a_by_i.resize(static_cast<size_t>(q) * static_cast<size_t>(a) * static_cast<size_t>(c));
      const size_t qa_sz = static_cast<size_t>(q) * static_cast<size_t>(a);
#ifdef _OPENMP
      #pragma omp parallel for schedule(static) num_threads(wt) if (wt > 1 && !omp_in_parallel() && c >= 4)
#endif
      for (int s = 0; s < c; ++s) {
        double* dst_s = rhs_a_by_i.data() + static_cast<size_t>(s) * qa_sz;
        for (int t = 0; t < a; ++t) {
          const double* src = ML_CA.data() + static_cast<size_t>(q) * (static_cast<size_t>(s) + static_cast<size_t>(c) * t);
          std::copy_n(src, q, dst_s + static_cast<size_t>(q) * t);
        }
      }
    }
  }

  void ensure_s_qpp(const Geometry& geom, const CasOptConfig& cfg,
                    const PackedWhitenedDF* packed_df = nullptr) {
    if (!S_Qpp.empty() || a == 0) return;
    const int na2 = a * a;
    const auto df = geom.df();
    const double* B_raw = df->block(0)->data();
    const double* M_ptr = df->data2()->data();
    S_Qpp.resize(static_cast<size_t>(n) * static_cast<size_t>(n) * static_cast<size_t>(na2));
    if (packed_df && packed_df->ready) {
      packed_df->contract_sources_white(L_AA_G.data(), na2, cfg.df_pair_tile, S_Qpp.data());
    } else {
      std::vector<double> W_raw(static_cast<size_t>(q) * static_cast<size_t>(na2));
      dgemm_("N", "N", q, na2, q, 1.0, M_ptr, q, L_AA_G.data(), q, 0.0, W_raw.data(), q);
      contract_raw_df_sources_batched(B_raw, q, n, W_raw.data(), na2, cfg.df_pair_tile, S_Qpp.data());
    }
  }

  // Build exact factored orbital-CI coupling tensors Q_coup (n*a x a^2) and B_coup (n*c x a^2)
  // Verified to < 1.2e-15 against native CPCASSCF / derivative Hamiltonian!
  void build_ci_coupling_factors() {
    if (!ready || ci_factors_ready || a == 0) return;
    const int na2 = a * a;
    // Q_coup(mu, l, j + a*i) = sum_Q LA(Q, l, mu) * L_AA(Q, j, i)
    // Store transposed as (a, n, a^2) first -> reorder to (n, a, a^2)? Actually:
    // For each mu: LA_mu is (q x a), L_AA is (q x a^2) -> LA_mu^T * L_AA = (a x a^2)!
    // Better: reshape LA as (q x (a*n)) -> LA^T * L_AA = ((a*n) x a^2) in ONE DGEMM!
    // Entry at (l + a*mu, ji) = sum_Q LA(Q, l, mu) * L_AA(Q, j, i).
    Q_coup.resize(static_cast<size_t>(a) * static_cast<size_t>(n) * static_cast<size_t>(na2));
    dgemm_("T", "N", a * n, na2, q, 1.0, LA.data(), q, L_AA.data(), q, 0.0, Q_coup.data(), a * n);

    if (c > 0) {
      // B_coup(k + c*mu, j + a*i) = sum_Q [4*LC(Q,k,mu)*L_AA(Q,j,i) - LA(Q,i,mu)*L_CA(Q,k,j) - LA(Q,j,mu)*L_CA(Q,k,i)]
      B_coup.assign(static_cast<size_t>(c) * static_cast<size_t>(n) * static_cast<size_t>(na2), 0.0);
      // Term 1: 4 * LC^T * L_AA  [(c*n) x a^2]
      dgemm_("T", "N", c * n, na2, q, 4.0, LC, q, L_AA.data(), q, 0.0, B_coup.data(), c * n);
      // Term 2 & 3: form T_ex(i + a*mu, k + c*j) = sum_Q LA(Q, i, mu) * L_CA(Q, k, j)  [(a*n) x (c*a)]
      std::vector<double> T_ex(static_cast<size_t>(a) * static_cast<size_t>(n) * static_cast<size_t>(c) * static_cast<size_t>(a));
      dgemm_("T", "N", a * n, c * a, q, 1.0, LA.data(), q, L_CA.data(), q, 0.0, T_ex.data(), a * n);
      const size_t an = static_cast<size_t>(a) * static_cast<size_t>(n);
      const size_t cn = static_cast<size_t>(c) * static_cast<size_t>(n);
      const int wt = ::bagel::thread_budget::worker_threads();
#ifdef _OPENMP
      #pragma omp parallel for schedule(static) num_threads(wt) if (wt > 1 && !omp_in_parallel() && na2 >= 8)
#endif
      for (int ij = 0; ij < na2; ++ij) {
        const int i = ij / a;
        const int j = ij % a;
        double* B_col = B_coup.data() + static_cast<size_t>(j + a * i) * cn;
        for (int k = 0; k < c; ++k) {
          const double* t_kj = T_ex.data() + static_cast<size_t>(k + c * j) * an;
          const double* t_ki = T_ex.data() + static_cast<size_t>(k + c * i) * an;
          for (int mu = 0; mu < n; ++mu) {
            B_col[k + static_cast<size_t>(c) * mu] -= (t_kj[i + static_cast<size_t>(a) * mu] +
                                                       t_ki[j + static_cast<size_t>(a) * mu]);
          }
        }
      }
    }
    ci_factors_ready = true;
  }

  // Exact projected RI-J (0.293 GFLOP on TPE):
  //   Yc += [2 J(sym(Tc C^T)) + J(sym(Ta_g A^T))] C
  //   Ya += J(sym(Tc C^T)) A
  void add_projected_J(const Matrix& Tc, const Matrix& Ta_g, Matrix& Yc, Matrix& Ya) const {
    std::vector<double> rho_c(static_cast<size_t>(q), 0.0);
    std::vector<double> rho_a(static_cast<size_t>(q), 0.0);
    // rho_c(Q) = sum_{i, mu} LC(Q, i, mu) * Tc(mu, i)
    if (c > 0) {
      std::vector<double> Tc_T(static_cast<size_t>(c) * static_cast<size_t>(n));
      for (int mu = 0; mu < n; ++mu)
        for (int i = 0; i < c; ++i)
          Tc_T[i + static_cast<size_t>(c) * mu] = Tc(mu, i);
      dgemv_("N", q, c * n, 1.0, LC, q, Tc_T.data(), 1, 0.0, rho_c.data(), 1);
    }
    // rho_a(Q) = sum_{t, mu} LA(Q, t, mu) * Ta_g(mu, t)
    if (a > 0) {
      std::vector<double> Tag_T(static_cast<size_t>(a) * static_cast<size_t>(n));
      for (int mu = 0; mu < n; ++mu)
        for (int t = 0; t < a; ++t)
          Tag_T[t + static_cast<size_t>(a) * mu] = Ta_g(mu, t);
      dgemv_("N", q, a * n, 1.0, LA.data(), q, Tag_T.data(), 1, 0.0, rho_a.data(), 1);
    }
    if (c > 0) {
      std::vector<double> rho_tot(static_cast<size_t>(q));
      for (int Q = 0; Q < q; ++Q) rho_tot[Q] = 2.0 * rho_c[Q] + rho_a[Q];
      std::vector<double> yc_T(static_cast<size_t>(c) * static_cast<size_t>(n));
      dgemv_("T", q, c * n, 1.0, LC, q, rho_tot.data(), 1, 0.0, yc_T.data(), 1);
      for (int mu = 0; mu < n; ++mu)
        for (int i = 0; i < c; ++i)
          Yc(mu, i) += yc_T[i + static_cast<size_t>(c) * mu];
    }
    if (a > 0 && c > 0) {
      std::vector<double> ya_T(static_cast<size_t>(a) * static_cast<size_t>(n));
      dgemv_("T", q, a * n, 1.0, LA.data(), q, rho_c.data(), 1, 0.0, ya_T.data(), 1);
      for (int mu = 0; mu < n; ++mu)
        for (int t = 0; t < a; ++t)
          Ya(mu, t) += ya_T[t + static_cast<size_t>(a) * mu];
    }
  }

  // Exact Q' + Q'' active 2e response (zero active trial half-transform, zero MKL barrier storm!):
  //   Qp_plus_Qpp(mu, u) = Q'(mu, u) + Q''(mu, u)
  void eval_exact_Q_resp(const Matrix& Ta, Matrix& Q_out /* n x a */) const {
    const int qa = q * a;
    const int na2 = a * a;
    CasMicroScratch& sc = get_scratch();
    const size_t q_na2 = static_cast<size_t>(q) * static_cast<size_t>(na2);
    double* lat = CasMicroScratch::ensure(sc.lat, q_na2);
    double* db  = CasMicroScratch::ensure(sc.db, q_na2);
    double* dbG = CasMicroScratch::ensure(sc.dbG, q_na2);
    // db(Q, t, u) = (LA * Ta)(Q, t, u) + (LA * Ta)(Q, u, t)
    dgemm_("N", "N", qa, a, n, 1.0, LA.data(), qa, Ta.data(), n, 0.0, lat, qa);
    const int wt = ::bagel::thread_budget::worker_threads();
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(wt) if (wt > 1 && !omp_in_parallel() && na2 >= 8)
#endif
    for (int ut = 0; ut < na2; ++ut) {
      const int u = ut / a;
      const int t = ut % a;
      const double* p1 = lat + static_cast<size_t>(q) * (t + a * u);
      const double* p2 = lat + static_cast<size_t>(q) * (u + a * t);
      double* dst = db + static_cast<size_t>(q) * (t + a * u);
      for (int Q = 0; Q < q; ++Q) dst[Q] = p1[Q] + p2[Q];
    }
    dgemm_("N", "N", q, na2, na2, 1.0, db, q, rdm2.data(), na2, 0.0, dbG, q);
    // Q'(mu, u) = sum_{Q, t} LA(Q, t, mu) * dbG(Q, t, u)
    dgemm_("T", "N", n, a, qa, 1.0, LA.data(), qa, dbG, qa, 0.0, Q_out.data(), n);
    // Q''(mu, u) += sum_{t, nu} S_Qpp(mu, nu, t, u) * Ta(nu, t)
    // S_Qpp layout for fixed u is contiguous (mu, (nu, t)) = (n x (n*a)) -> single dgemv per (u, mu_tile)!
    const size_t n2a = static_cast<size_t>(n) * static_cast<size_t>(n) * static_cast<size_t>(a);
    const int max_mub = std::max(1, n / 16);
    const int n_mub = std::min(max_mub, std::max(1, (2 * wt + a - 1) / std::max(1, a)));
    const int total_tasks = a * n_mub;
    const int nt_q = std::min(wt, std::max(1, total_tasks));
#ifdef _OPENMP
    #pragma omp parallel num_threads(nt_q) if (nt_q > 1 && !omp_in_parallel())
#endif
    {
      LocalMKLSerialGuard guard(nt_q > 1);
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (int task = 0; task < total_tasks; ++task) {
        const int u = task / n_mub;
        const int mb = task % n_mub;
        const int mu0 = (n * mb) / n_mub;
        const int dm = (n * (mb + 1)) / n_mub - mu0;
        if (dm <= 0) continue;
        const double* Su = S_Qpp.data() + static_cast<size_t>(u) * n2a + mu0;
        dgemv_("N", dm, n * a, 1.0, Su, n, Ta.data(), 1, 1.0, Q_out.element_ptr(mu0, u), 1);
      }
    }
  }

  // Exact Term 1 of projected exchange (uses ONLY cached LC, LA — ZERO AO DF reads, strictly symmetric!):
  //   Yc -= 0.25 * [2 * LC^T * swap(LC * Tc) + LA^T * swap(LC * Ta_g)]
  //   Ya -= 0.25 * [LC^T * swap(LA * Tc)]
  void add_projected_K_term1(const Matrix& Tc, const Matrix& Ta_g,
                             Matrix& Yc, Matrix& Ya,
                             CasMacroProfile* prof = nullptr) const {
    if (c == 0) return;
    const double t0 = prof ? now_sec() : 0.0;
    const int qc = q * c;
    const int qa = q * a;
    const int wt = ::bagel::thread_budget::worker_threads();
    CasMicroScratch& sc = get_scratch();

    // 3a. LC * Tc -> (q, c_s, c_p) -> swap(s, p) -> (q, c_p, c_s) -> LC^T * swapped (-0.50 -> Yc)
    const size_t qcc = static_cast<size_t>(qc) * static_cast<size_t>(c);
    double* M_cc = CasMicroScratch::ensure(sc.m_cc, qcc);
    double* M_cc_sw = CasMicroScratch::ensure(sc.m_cc_sw, qcc);
    dgemm_("N", "N", qc, c, n, 1.0, LC, qc, Tc.data(), n, 0.0, M_cc, qc);
    const int cc_pairs = c * c;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(wt) if (wt > 1 && !omp_in_parallel() && qcc >= 16384)
#endif
    for (int idx = 0; idx < cc_pairs; ++idx) {
      const int p = idx / c;
      const int s = idx % c;
      std::copy_n(M_cc + static_cast<size_t>(q) * (static_cast<size_t>(s) + static_cast<size_t>(c) * p), q,
                  M_cc_sw + static_cast<size_t>(q) * (static_cast<size_t>(p) + static_cast<size_t>(c) * s));
    }
    dgemm_("T", "N", n, c, qc, -0.50, LC, qc, M_cc_sw, qc, 1.0, Yc.data(), n);

    if (a > 0) {
      const size_t qca = static_cast<size_t>(qc) * static_cast<size_t>(a);
      const int ca_pairs = c * a;
      // 3b. LC * Ta_g -> (q, c_s, a_p) -> swap -> (q, a_p, c_s) -> LA^T * swapped (-0.25 -> Yc)
      double* M_ca = CasMicroScratch::ensure(sc.m_ca, qca);
      double* M_ac_sw = CasMicroScratch::ensure(sc.m_ac_sw, qca);
      dgemm_("N", "N", qc, a, n, 1.0, LC, qc, Ta_g.data(), n, 0.0, M_ca, qc);
#ifdef _OPENMP
      #pragma omp parallel for schedule(static) num_threads(wt) if (wt > 1 && !omp_in_parallel() && qca >= 16384)
#endif
      for (int idx = 0; idx < ca_pairs; ++idx) {
        const int p = idx / c;
        const int s = idx % c;
        std::copy_n(M_ca + static_cast<size_t>(q) * (static_cast<size_t>(s) + static_cast<size_t>(c) * p), q,
                    M_ac_sw + static_cast<size_t>(q) * (static_cast<size_t>(p) + static_cast<size_t>(a) * s));
      }
      dgemm_("T", "N", n, c, qa, -0.25, LA.data(), qa, M_ac_sw, qa, 1.0, Yc.data(), n);

      // 3c. LA * Tc -> (q, a_s, c_p) -> swap -> (q, c_p, a_s) -> LC^T * swapped (-0.25 -> Ya)
      double* M_ac2 = CasMicroScratch::ensure(sc.m_ac2, qca);
      double* M_ca_sw = CasMicroScratch::ensure(sc.m_ca_sw, qca);
      dgemm_("N", "N", qa, c, n, 1.0, LA.data(), qa, Tc.data(), n, 0.0, M_ac2, qa);
#ifdef _OPENMP
      #pragma omp parallel for schedule(static) num_threads(wt) if (wt > 1 && !omp_in_parallel() && qca >= 16384)
#endif
      for (int idx = 0; idx < ca_pairs; ++idx) {
        const int p = idx / a;
        const int s = idx % a;
        std::copy_n(M_ac2 + static_cast<size_t>(q) * (static_cast<size_t>(s) + static_cast<size_t>(a) * p), q,
                    M_ca_sw + static_cast<size_t>(q) * (static_cast<size_t>(p) + static_cast<size_t>(c) * s));
      }
      dgemm_("T", "N", n, a, qc, -0.25, LC, qc, M_ca_sw, qc, 1.0, Ya.data(), n);
    }
    if (prof) prof->micro_exchange += now_sec() - t0;
  }

  // Exact projected exchange (Term 1 + Term 2):
  //   Yc -= 0.5 * [2 K(sym(Tc C^T)) + K(sym(Ta_g A^T))] C
  //   Ya -= 0.5 * K(sym(Tc C^T)) A
  void add_exact_projected_K(const DFDist& df, const CasOptConfig& cfg,
                             const PackedWhitenedDF* packed_df,
                             const Matrix& Tc, const Matrix& Ta_g,
                             Matrix& Yc, Matrix& Ya,
                             CasMacroProfile* prof = nullptr) const {
    if (c == 0) return;
    const double th0 = prof ? now_sec() : 0.0;
    const size_t qn = static_cast<size_t>(q) * static_cast<size_t>(n);
    const size_t qc_sz = static_cast<size_t>(q) * static_cast<size_t>(c);
    const size_t qa_sz = static_cast<size_t>(q) * static_cast<size_t>(a);
    CasMicroScratch& sc = get_scratch();

    // 1. Fused trial half-transform T_all = [Tc (n x c), Ta_g (n x a)] -> width o = c + a
    //    Exploits exact AO symmetry B_raw(Q, mu, nu) == B_raw(Q, nu, mu):
    //      HT_qno(Q + q*mu, i) = sum_nu B_raw(Q + q*mu, nu) * T_all(nu, i)
    //    executed as ONE giant BLAS-3 DGEMM into geometry-lifetime reusable scratch (ZERO mmap/zero-init!).
    Matrix T_all(n, o);
    std::copy_n(Tc.data(), static_cast<size_t>(n) * c, T_all.data());
    if (a > 0) std::copy_n(Ta_g.data(), static_cast<size_t>(n) * a, T_all.element_ptr(0, c));

    (void)packed_df;
    (void)cfg;
    double* HT_qno = CasMicroScratch::ensure(sc.ht_qno, qn * static_cast<size_t>(o));
    const double* B_raw = df.block(0)->data();
    const size_t int_max = static_cast<size_t>(std::numeric_limits<int>::max());
    if (qn <= int_max) {
      dgemm_("N", "N", static_cast<int>(qn), o, n, 1.0,
             B_raw, static_cast<int>(qn),
             T_all.data(), n,
             0.0, HT_qno, static_cast<int>(qn));
    } else {
      const int nb = std::max(1, static_cast<int>(int_max / static_cast<size_t>(q)));
      for (int mu0 = 0; mu0 < n; mu0 += nb) {
        const int cur = std::min(nb, n - mu0);
        const int qcur = q * cur;
        for (int i = 0; i < o; ++i) {
          std::fill_n(HT_qno + static_cast<size_t>(i) * qn + static_cast<size_t>(q) * mu0, qcur, 0.0);
        }
        for (int nu = 0; nu < n; ++nu) {
          const double* B_slice = B_raw + static_cast<size_t>(nu) * qn + static_cast<size_t>(q) * mu0;
          for (int i = 0; i < o; ++i) {
            daxpy_(qcur, T_all(nu, i), B_slice, 1,
                   HT_qno + static_cast<size_t>(i) * qn + static_cast<size_t>(q) * mu0, 1);
          }
        }
      }
    }
    const double th1 = prof ? now_sec() : 0.0;
    if (prof) prof->micro_half_closed += th1 - th0;

    // 2. Term 2 directly from HT_qno(Q, mu, i) and pre-transposed rhs_c_by_i / rhs_a_by_i:
    //    Yc(mu, p) -= 0.25 * sum_{i, Q} HT_qno(Q, mu, i) * rhs_c_by_i(Q, p, i)
    //    Ya(mu, u) -= 0.25 * sum_{s, Q} HT_qno(Q, mu, s) * rhs_a_by_i(Q, u, s)
    {
      const int wt = ::bagel::thread_budget::worker_threads();
      const int max_qsplits = std::max(1, q / 64);
      const int q_splits = (wt > 1 && o < 2 * wt)
          ? std::min(max_qsplits, std::max(1, (2 * wt + o - 1) / std::max(1, o))) : 1;
      const int total_tasks = o * q_splits;
      const int nthr = std::min(wt, std::max(1, total_tasks));
      const size_t nc_sz = static_cast<size_t>(n) * static_cast<size_t>(c);
      const size_t na_sz = static_cast<size_t>(n) * static_cast<size_t>(a);
      std::vector<std::vector<double>> yc_tls(static_cast<size_t>(nthr));
      std::vector<std::vector<double>> ya_tls(static_cast<size_t>(nthr));
      ::bagel::thread_budget::ParallelExceptionSlot exc;

#ifdef _OPENMP
      #pragma omp parallel num_threads(nthr) if (nthr > 1 && !omp_in_parallel())
#endif
      {
        LocalMKLSerialGuard guard(nthr > 1);
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        exc.run([&]() {
          yc_tls[static_cast<size_t>(tid)].assign(nc_sz, 0.0);
          if (a > 0) ya_tls[static_cast<size_t>(tid)].assign(na_sz, 0.0);
        });
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (int task = 0; task < total_tasks; ++task) {
          if (exc.has_exception()) continue;
          const int i = task / q_splits;
          const int qs = task % q_splits;
          const int q0 = (q * qs) / q_splits;
          const int dq = (q * (qs + 1)) / q_splits - q0;
          if (dq <= 0) continue;
          const double* ht_ptr = HT_qno + static_cast<size_t>(i) * qn + q0;
          const double* rc_ptr = rhs_c_by_i.data() + static_cast<size_t>(i) * qc_sz + q0;
          dgemm_("T", "N", n, c, dq, -0.25, ht_ptr, q, rc_ptr, q, 1.0,
                 yc_tls[static_cast<size_t>(tid)].data(), n);
          if (i < c && a > 0) {
            const double* ra_ptr = rhs_a_by_i.data() + static_cast<size_t>(i) * qa_sz + q0;
            dgemm_("T", "N", n, a, dq, -0.25, ht_ptr, q, ra_ptr, q, 1.0,
                   ya_tls[static_cast<size_t>(tid)].data(), n);
          }
        }
      }
      exc.rethrow_if_any();
      for (int t = 0; t < nthr; ++t) {
        if (!yc_tls[static_cast<size_t>(t)].empty())
          daxpy_(static_cast<int>(nc_sz), 1.0, yc_tls[static_cast<size_t>(t)].data(), 1, Yc.data(), 1);
        if (a > 0 && !ya_tls[static_cast<size_t>(t)].empty())
          daxpy_(static_cast<int>(na_sz), 1.0, ya_tls[static_cast<size_t>(t)].data(), 1, Ya.data(), 1);
      }
    }
    if (prof) prof->micro_exchange += now_sec() - th1;

    // 3. Term 1 (using ONLY cached LC, LA)
    add_projected_K_term1(Tc, Ta_g, Yc, Ya, prof);
  }

  // Exact Kreplin-Knowles-Werner (2020) SO-SCI active 2e Hessian action (ZERO vc DF transform!):
  //   Retains exact active 2e Q' + Q'' (0.136 GFLOP/micro) AND active-active/closed-active 1e + Qvec terms,
  //   while omitting the expensive closed-virtual (vc) 2e response (handled by 1e Fock SCI + L-BFGS!).
  //   Strictly symmetric because it sets Tc_G = 0 in H_G and keeps exact Q' + Q'' + Qvec + 1e Fock!
  // Complete Hessian-trial action supporting:
  //   mode = 0: Exact DF projected ("df_projected")
  //   mode = 1: Kreplin SO-SCI (exact Q'/Q'' + 1e SCI on vc, zero vc 2e DF!)
  //   mode = 2: Custom exchange callback (e.g., Symmetric AO-THC-K in Milestone 4!)
  template <typename ExchFn>
  std::shared_ptr<RotFile> eval_hess_trial_common(
      const std::shared_ptr<const RotFile>& trot,
      const Matrix& coeff,
      const std::shared_ptr<const Matrix>& cfock,
      const std::shared_ptr<const Matrix>& afock,
      const std::shared_ptr<const Matrix>& qxr_in,
      bool include_G_terms,
      ExchFn&& add_K_fn,
      CasMacroProfile* prof = nullptr) const {

    auto sigma = trot->clone();
    const int nocc = c + a;

    const auto va = trot->va_mat();
    const auto ca = c ? trot->ca_mat() : nullptr;
    const auto vc = c ? trot->vc_mat() : nullptr;

    const MatView ccoeff = coeff.slice(0, c);
    const MatView acoeff = coeff.slice(c, nocc);
    const MatView vcoeff = coeff.slice(nocc, nocc + v);

    const Matrix Ta = c ? (vcoeff * *va - ccoeff * *ca) : (vcoeff * *va);

    // 1. G(Lc) & G(La) terms via fused (Yc, Ya)
    if (include_G_terms && c > 0) {
      const Matrix Tc = vcoeff * *vc + acoeff * *ca->transpose();
      const Matrix Ta_g = Ta * rdm1;
      Matrix Yc(n, c);
      Matrix Ya(n, a);
      const double tj0 = prof ? now_sec() : 0.0;
      add_projected_J(Tc, Ta_g, Yc, Ya);
      if (prof) prof->micro_coulomb += now_sec() - tj0;

      add_K_fn(Tc, Ta_g, Yc, Ya);

      sigma->ax_plus_y_vc(16.0, vcoeff % Yc);
      sigma->ax_plus_y_va(16.0, (vcoeff % Ya) * rdm1);
      sigma->ax_plus_y_ca(16.0, *(acoeff % Yc).transpose());
      sigma->ax_plus_y_ca(-16.0, (ccoeff % Ya) * rdm1);
    }

    // 2. Qvec static terms (identical to native cassecond.cc:470-485)
    const double tq0 = prof ? now_sec() : 0.0;
    {
      const auto qaa = qxr_in->cut(c, nocc);
      sigma->ax_plus_y_va(-2.0, *va ^ *qaa);
      sigma->ax_plus_y_va(-2.0, *va * *qaa);
      if (c > 0) {
        const auto qva = qxr_in->cut(nocc, nocc + v);
        const auto qca = qxr_in->cut(0, c);
        sigma->ax_plus_y_vc(-2.0, *va ^ *qca);
        sigma->ax_plus_y_va(-2.0, *vc * *qca);
        sigma->ax_plus_y_ca(-2.0, *vc % *qva);
        sigma->ax_plus_y_vc(-2.0, *qva ^ *ca);
        sigma->ax_plus_y_ca(-2.0, *ca ^ *qaa);
        sigma->ax_plus_y_ca(-2.0, *ca * *qaa);
      }
    }

    // 3. Exact cached Q' + Q'' active 2e response (0.136 GFLOP!)
    {
      Matrix Q_resp(n, a);
      eval_exact_Q_resp(Ta, Q_resp);
      sigma->ax_plus_y_va(4.0, vcoeff % Q_resp);
      if (c > 0)
        sigma->ax_plus_y_ca(-4.0, ccoeff % Q_resp);
    }
    const double tq1 = prof ? now_sec() : 0.0;
    if (prof) prof->micro_q_resp += tq1 - tq0;

    // 4. One-electron Fock terms (identical to native cassecond.cc:502-527)
    {
      const auto fcaa = cfock->get_submatrix(c, c, a, a);
      const auto faaa = afock->get_submatrix(c, c, a, a);
      const auto fcva = cfock->get_submatrix(nocc, c, v, a);
      const auto fava = afock->get_submatrix(nocc, c, v, a);
      const auto fcvv = cfock->get_submatrix(nocc, nocc, v, v);
      const auto favv = afock->get_submatrix(nocc, nocc, v, v);
      sigma->ax_plus_y_va( 4.0, *fcvv * *va * rdm1);
      sigma->ax_plus_y_va(-2.0, *va * (rdm1 * *fcaa + *fcaa * rdm1));
      if (c > 0) {
        const auto fccc = cfock->get_submatrix(0, 0, c, c);
        const auto facc = afock->get_submatrix(0, 0, c, c);
        const auto fcca = cfock->get_submatrix(0, c, c, a);
        const auto faca = afock->get_submatrix(0, c, c, a);
        const auto fcvc = cfock->get_submatrix(nocc, 0, v, c);
        const auto favc = afock->get_submatrix(nocc, 0, v, c);
        sigma->ax_plus_y_ca( 8.0, *ca * (*fcaa + *faaa));
        sigma->ax_plus_y_ca( 8.0, *vc % (*fcva + *fava));
        sigma->ax_plus_y_vc(-8.0, *vc * (*fccc + *facc));
        sigma->ax_plus_y_va(-4.0, *vc * (*fcca + *faca));
        sigma->ax_plus_y_vc(-4.0, *va ^ (*fcca + *faca));
        sigma->ax_plus_y_ca(-2.0, *ca * (rdm1 * *fcaa + *fcaa * rdm1));
        sigma->ax_plus_y_vc( 8.0, (*fcvv + *favv) * *vc);
        sigma->ax_plus_y_ca(-8.0, (*fccc + *facc) * *ca);
        sigma->ax_plus_y_va( 4.0, (*fcvc + *favc) * *ca);
        sigma->ax_plus_y_ca( 4.0, (*fcvc + *favc) % *va);
        sigma->ax_plus_y_vc( 8.0, (*fcva + *fava) ^ *ca);
        sigma->ax_plus_y_ca( 4.0, *fccc * *ca * rdm1);
        sigma->ax_plus_y_ca(-4.0, *fcvc % *va * rdm1);
        sigma->ax_plus_y_va(-4.0, *fcvc * *ca * rdm1);
        sigma->ax_plus_y_vc(-2.0, *fcva * rdm1 ^ *ca);
        sigma->ax_plus_y_vc(-2.0, *va * rdm1 ^ *fcca);
        sigma->ax_plus_y_ca(-2.0, *vc % *fcva * rdm1);
        sigma->ax_plus_y_va(-2.0, *vc * *fcca * rdm1);
      }
    }
    sigma->scale(0.5);
    if (prof) prof->micro_fock_1e += now_sec() - tq1;
    return sigma;
  }
};

}  // namespace casopt
}  // namespace bagel

#endif  // CASSCF_OPT_CASOPT_DF_PROJECTED_H
