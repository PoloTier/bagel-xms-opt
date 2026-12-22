#ifndef CASSCF_OPT_CASOPT_DF_PROJECTED_H
#define CASSCF_OPT_CASOPT_DF_PROJECTED_H

#include <src/casopt/config.h>
#include <src/casopt/denominator.h>
#include <src/casopt/df_store.h>
#include <src/casopt/profile.h>
#include <src/df/ao_panels.h>
#include <src/df/df.h>
#include <src/multi/casscf/rotfile.h>
#include <src/util/f77.h>
#include <src/util/math/matrix.h>
#include <src/util/parallel/thread_budget.h>
#include <src/util/parallel/xms_memory_trace.h>
#include <src/util/parallel/xms_memory_budget.h>
#include <src/util/parallel/xms_memory_plan.h>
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
  std::shared_ptr<xms_memory::Workspace> joint_charge;
  std::vector<double> joint_pairs;  // q * (c+a)^2, transposed in place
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

  double* joint_workspace(size_t count) {
    if (joint_pairs.size() < count) {
      std::vector<double>().swap(joint_pairs);
      joint_charge.reset();
      joint_charge = std::make_shared<xms_memory::Workspace>(xms_memory::sizing::fp64({count}));
      joint_pairs.resize(count);
      joint_charge->materialized();
    }
    return joint_pairs.data();
  }

  void release() {
    std::vector<double>().swap(joint_pairs);
    joint_charge.reset();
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
  // Pre-packed contiguous Term-2 RHS built ONCE per macro (enables 2 giant BLAS-3 DGEMMs,
  // zero per-micro yc_tls alloc/zero/reduce!):
  //   rhs_c_qo((Q, i), p) = 2*ML_CC(Q, i, p) for i < c; ML_AC(Q, i-c, p) for c <= i < o   [(q*o) x c]
  //   rhs_a_qc((Q, s), u) = ML_CA(Q, s, u)   for 0 <= s < c                               [(q*c) x a]
  std::vector<double> rhs_c_qo;
  std::vector<double> rhs_a_qc;
  // For automatic Q contraction, the occupied weights are column-major
  // within Q and fixed for the lifetime of this macro iteration.
  std::shared_ptr<xms_memory::Workspace> weights_charge;
  std::unique_ptr<double[]> q_weights;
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
             const std::shared_ptr<const DFHalfDist>& active_half, bool white_active,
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
    const auto* panel_df = dynamic_cast<const xms_memory::PanelDF*>(df.get());
    q = static_cast<int>(df->naux());
    const double* B_raw = panel_df ? nullptr : df->block(0)->data();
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
    } else if (white_active) {
      std::copy_n(active_half->block(0)->data(), LA.size(), LA.data());
    } else {
      // Apply M once to raw mo2e_1ext (q x a*n)
      const double* BA_raw = active_half->block(0)->data();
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
      } else if (panel_df && panel_df->has_q_cache()) {
        panel_df->contract_q_sources(rho_a.data(), 1, Ja.data());
      } else {
        std::vector<double> rho_raw(static_cast<size_t>(q));
        dgemv_("N", q, q, 1.0, M_ptr, q, rho_a.data(), 1, 0.0, rho_raw.data(), 1);
        if (panel_df) {
          panel_df->coulomb_batch(rho_raw.data(), 1, Ja.data());
        } else {
          contract_raw_df_sources_batched(B_raw, q, n, rho_raw.data(), 1, cfg.df_pair_tile, Ja.data());
        }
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
    if (c == 0 || !L_CC.empty() || q_weights) return;
    const int ldC = coeff.ndim();
    const double* C_ptr = coeff.element_ptr(0, 0);
    const double* A_ptr = coeff.element_ptr(0, c);
    const double* M_ptr = geom.df()->data2()->data();
    const int qc = q * c;
    const int qa = q * a;
    const auto* panels = dynamic_cast<const xms_memory::PanelDF*>(geom.df().get());
    const bool white = panels && panels->has_q_cache() &&
                       xms_memory::k_panel_mode() == xms_memory::PanelMode::automatic;
    const bool pack = white && a > 0 && a <= c && o <= std::numeric_limits<int>::max()/q &&
                      o <= std::numeric_limits<int>::max()/n;
    // L_CC is dead as soon as W has been packed. Use the joint J/K1
    // workspace for this product instead of holding another q*c*c array.
    if (!pack) L_CC.resize(size_t(qc)*c);
    const size_t count = pack ? xms_memory::sizing::product({size_t(q), size_t(o), size_t(o)}) : 0;
    double* cc = pack ? get_scratch().joint_workspace(count) : L_CC.data();
    dgemm_("N", "N", qc, c, n, 1.0, LC, qc, C_ptr, ldC, 0.0, cc, qc);
    L_CA.resize(static_cast<size_t>(q) * static_cast<size_t>(c) * static_cast<size_t>(a));
    dgemm_("N", "N", qc, a, n, 1.0, LC, qc, A_ptr, ldC, 0.0, L_CA.data(), qc);
    L_AC.resize(static_cast<size_t>(q) * static_cast<size_t>(a) * static_cast<size_t>(c));
    dgemm_("N", "N", qa, c, n, 1.0, LA.data(), qa, C_ptr, ldC, 0.0, L_AC.data(), qa);
    if (pack) {
      weights_charge = std::make_shared<xms_memory::Workspace>(xms_memory::sizing::fp64({count}));
      q_weights.reset(new double[count]);
      const int workers = thread_budget::worker_threads();
#ifdef _OPENMP
      #pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1 && !omp_in_parallel())
#endif
      for (int first = 0; first < q; first += 32) {
        const int width = std::min(32, q-first);
        for (int j = 0; j < o; ++j) {
          for (int i = 0; i < o; ++i) {
            const double* src = j < c ?
                (i < c ? cc + size_t(qc)*j + size_t(q)*i : L_AC.data() + size_t(qa)*j + size_t(q)*(i-c)) :
                (i < c ? L_CA.data() + size_t(qc)*(j-c) + size_t(q)*i : nullptr);
            const double scale = i < c && j < c ? 2.0 : 1.0;
            for (int p = 0; p < width; ++p)
              q_weights[i + size_t(o)*(j + size_t(o)*(first+p))] = src ? scale*src[first+p] : 0.0;
          }
        }
      }
      weights_charge->materialized();
      std::vector<double>().swap(L_AC);
    }
    if (white) return;
    std::vector<double> ML_CC(L_CC.size());
    dgemm_("N", "N", q, c * c, q, 1.0, M_ptr, q, L_CC.data(), q, 0.0, ML_CC.data(), q);
    std::vector<double> ML_CA(L_CA.size());
    if (a > 0) dgemm_("N", "N", q, c * a, q, 1.0, M_ptr, q, L_CA.data(), q, 0.0, ML_CA.data(), q);
    std::vector<double> ML_AC(L_AC.size());
    if (a > 0) dgemm_("N", "N", q, a * c, q, 1.0, M_ptr, q, L_AC.data(), q, 0.0, ML_AC.data(), q);

    // Pre-pack contiguous (q * o) x c and (q * c) x a Term-2 RHS ONCE per macro!
    const int wt = ::bagel::thread_budget::worker_threads();
    const size_t qo_sz = static_cast<size_t>(q) * static_cast<size_t>(o);
    const size_t qc_sz = static_cast<size_t>(q) * static_cast<size_t>(c);
    const size_t qa_sz = static_cast<size_t>(q) * static_cast<size_t>(a);
    rhs_c_qo.resize(qo_sz * static_cast<size_t>(c));
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(wt) if (wt > 1 && !omp_in_parallel() && c >= 4)
#endif
    for (int p = 0; p < c; ++p) {
      double* dst_p = rhs_c_qo.data() + static_cast<size_t>(p) * qo_sz;
      const double* src_cc = ML_CC.data() + static_cast<size_t>(p) * qc_sz;
      for (size_t idx = 0; idx < qc_sz; ++idx) dst_p[idx] = 2.0 * src_cc[idx];
      if (a > 0) {
        const double* src_ac = ML_AC.data() + static_cast<size_t>(p) * qa_sz;
        std::copy_n(src_ac, qa_sz, dst_p + qc_sz);
      }
    }
    if (a > 0) {
      // ML_CA is already in exact (q * c) x a contiguous column-major layout!
      rhs_a_qc = std::move(ML_CA);
    }
  }

  void ensure_s_qpp(const Geometry& geom, const CasOptConfig& cfg,
                    const PackedWhitenedDF* packed_df = nullptr) {
    if (!S_Qpp.empty() || a == 0) return;
    const int na2 = a * a;
    const auto df = geom.df();
    const auto* panel_df = dynamic_cast<const xms_memory::PanelDF*>(df.get());
    const double* B_raw = panel_df ? nullptr : df->block(0)->data();
    const double* M_ptr = df->data2()->data();
    S_Qpp.resize(static_cast<size_t>(n) * static_cast<size_t>(n) * static_cast<size_t>(na2));
    if (packed_df && packed_df->ready) {
      packed_df->contract_sources_white(L_AA_G.data(), na2, cfg.df_pair_tile, S_Qpp.data());
    } else if (panel_df && panel_df->has_q_cache()) {
      panel_df->contract_q_sources(L_AA_G.data(), na2, S_Qpp.data());
    } else {
      std::vector<double> W_raw(static_cast<size_t>(q) * static_cast<size_t>(na2));
      dgemm_("N", "N", q, na2, q, 1.0, M_ptr, q, L_AA_G.data(), q, 0.0, W_raw.data(), q);
      if (panel_df) {
        panel_df->coulomb_batch(W_raw.data(), static_cast<size_t>(na2), S_Qpp.data());
      } else {
        contract_raw_df_sources_batched(B_raw, q, n, W_raw.data(), na2, cfg.df_pair_tile, S_Qpp.data());
      }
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

  // For each auxiliary row let U=[LC,LA], T=[Tc,Ta_g]. Both J and the
  // first exchange term use M=U^T T. J needs only the two diagonal traces,
  // K needs the transposed occupied pairs. Keep Q contiguous and replace M
  // by the combined weights in place, so LC is read only twice.
  void add_projected_JK1(const Matrix& T, Matrix& Yc, Matrix& Ya, CasMacroProfile* prof) const {
    const double t0 = prof ? now_sec() : 0.0;
    const int qc = q*c, qa = q*a;
    const size_t count = xms_memory::sizing::product({size_t(q), size_t(o), size_t(o)});
    double* mc = get_scratch().joint_workspace(count);
    double* ma = mc + size_t(qc)*o;
    dgemm_("N", "N", qc, o, n, 1.0, LC, qc, T.data(), n, 0.0, mc, qc);
    dgemm_("N", "N", qa, o, n, 1.0, LA.data(), qa, T.data(), n, 0.0, ma, qa);

    const int wt = thread_budget::worker_threads();
    // Each nondiagonal CC pair has a single owner. The two mixed blocks
    // are exchanged in pairs. No active-active exchange appears in K1.
#ifdef _OPENMP
    #pragma omp parallel num_threads(wt) if(wt > 1 && !omp_in_parallel() && count >= 16384)
#endif
    {
#ifdef _OPENMP
      #pragma omp for schedule(static,1)
#endif
      for (int j = 0; j < c; ++j) {
        for (int i = 0; i < j; ++i) {
          double* x = mc + size_t(qc)*j + size_t(q)*i;
          double* y = mc + size_t(qc)*i + size_t(q)*j;
          for (int Q = 0; Q < q; ++Q) {
            const double old = x[Q];
            x[Q] = -0.5*y[Q];
            y[Q] = -0.5*old;
          }
        }
        for (int i = 0; i < a; ++i) {
          double* x = mc + size_t(qc)*(c+i) + size_t(q)*j;
          double* y = ma + size_t(qa)*j + size_t(q)*i;
          for (int Q = 0; Q < q; ++Q) {
            const double old = x[Q];
            x[Q] = -0.25*y[Q];
            y[Q] = -0.25*old;
          }
        }
      }
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (int Q = 0; Q < q; ++Q) {
        double rc = 0.0, ra = 0.0;
        for (int i = 0; i < c; ++i) rc += mc[Q + size_t(q)*(c+1)*i];
        double* aa = ma + size_t(qa)*c;
        for (int i = 0; i < a; ++i) ra += aa[Q + size_t(q)*(a+1)*i];
        for (int i = 0; i < c; ++i) {
          double& d = mc[Q + size_t(q)*(c+1)*i];
          d = 2.0*rc + ra - 0.5*d;
        }
        for (int j = 0; j < a; ++j)
          for (int i = 0; i < a; ++i)
            aa[Q + size_t(qa)*j + size_t(q)*i] = i == j ? rc : 0.0;
      }
    }

    Matrix out(n, o);
    dgemm_("T", "N", n, o, qc, 1.0, LC, qc, mc, qc, 0.0, out.data(), n);
    dgemm_("T", "N", n, o, qa, 1.0, LA.data(), qa, ma, qa, 1.0, out.data(), n);
    daxpy_(n*c, 1.0, out.data(), 1, Yc.data(), 1);
    daxpy_(n*a, 1.0, out.element_ptr(0,c), 1, Ya.data(), 1);
    if (prof) prof->micro_jk1 += now_sec() - t0;
  }

  // Exact projected Coulomb and exchange (Term 1 + Term 2):
  //   Yc -= 0.5 * [2 K(sym(Tc C^T)) + K(sym(Ta_g A^T))] C
  //   Ya -= 0.5 * K(sym(Tc C^T)) A
  void add_exact_projected_JK(const DFDist& df, const CasOptConfig& cfg,
                             const PackedWhitenedDF* packed_df,
                             const Matrix& Tc, const Matrix& Ta_g,
                             Matrix& Yc, Matrix& Ya,
                             CasMacroProfile* prof = nullptr) const {
    if (c == 0) return;
    const auto* panel_df = dynamic_cast<const xms_memory::PanelDF*>(&df);
    const bool joint = bool(q_weights);
    if (!joint) {
      const double tj = prof ? now_sec() : 0.0;
      add_projected_J(Tc, Ta_g, Yc, Ya);
      if (prof) prof->micro_coulomb += now_sec() - tj;
    }
    const double th0 = prof ? now_sec() : 0.0;
    CasMicroScratch& sc = get_scratch();

    // 1. Fused trial half-transform T_all = [Tc (n x c), Ta_g (n x a)] -> width o = c + a
    //    Outputs HT_qon(Q, i, mu) = sum_nu B_raw(Q, nu, mu) * T_all(nu, i) in contiguous
    //    (q * o) x n layout directly into geometry-lifetime scratch (zero mmap, zero INT_MAX limit!).
    Matrix T_all(n, o);
    std::copy_n(Tc.data(), static_cast<size_t>(n) * c, T_all.data());
    if (a > 0) std::copy_n(Ta_g.data(), static_cast<size_t>(n) * a, T_all.element_ptr(0, c));

    (void)packed_df;
    (void)cfg;
    if (panel_df && rhs_c_qo.empty()) {
      if (!panel_df->try_add_cached_projected_k(c, a, T_all.data(), L_CC.data(), L_AC.data(),
                                                L_CA.data(), Yc.data(), a ? Ya.data() : nullptr, q_weights.get()))
        throw xms_memory::Refused("missing Q cache for prewhitened projected exchange");
      if (prof) prof->micro_exchange += now_sec() - th0;
      if (joint) add_projected_JK1(T_all, Yc, Ya, prof);
      else add_projected_K_term1(Tc, Ta_g, Yc, Ya, prof);
      return;
    }
    if (panel_df && panel_df->try_add_projected_k(c, a, T_all.data(), rhs_c_qo.data(), rhs_a_qc.data(),
                                                  Yc.data(), a ? Ya.data() : nullptr, xms_memory::k_panel_mode())) {
      if (prof) prof->micro_exchange += now_sec() - th0;
      add_projected_K_term1(Tc, Ta_g, Yc, Ya, prof);
      return;
    }
    const size_t qo_sz = static_cast<size_t>(q) * static_cast<size_t>(o);
    double* HT_qon = CasMicroScratch::ensure(sc.ht_qno, qo_sz * static_cast<size_t>(n));
    if (panel_df) {
      panel_df->half_batch(T_all.data(), static_cast<size_t>(n), static_cast<size_t>(o), HT_qon, /*apply_j=*/false);
    } else {
      const double* B_raw = df.block(0)->data();
      raw_half_transform_direct(B_raw, q, n, T_all.data(), n, o, HT_qon);
    }
    const double th1 = prof ? now_sec() : 0.0;
    if (prof) prof->micro_half_closed += th1 - th0;

    // 2. Term 2 as TWO giant multi-threaded BLAS-3 DGEMMs (zero per-micro yc_tls alloc/zero/reduce!):
    //    Yc(mu, p) -= 0.25 * sum_{(Q, i)} HT_qon(Q + q*i, mu) * rhs_c_qo(Q + q*i, p)
    //    Ya(mu, u) -= 0.25 * sum_{(Q, s)} HT_qon(Q + q*s, mu) * rhs_a_qc(Q + q*s, u)
    {
      const int qo_i = q * o;
      const int qc_i = q * c;
      dgemm_("T", "N", n, c, qo_i, -0.25,
             HT_qon, qo_i, rhs_c_qo.data(), qo_i,
             1.0, Yc.data(), n);
      if (a > 0) {
        dgemm_("T", "N", n, a, qc_i, -0.25,
               HT_qon, qo_i, rhs_a_qc.data(), qc_i,
               1.0, Ya.data(), n);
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
      CasMacroProfile* prof = nullptr, bool callback_includes_j = false) const {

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
      if (!callback_includes_j) {
        const double tj0 = prof ? now_sec() : 0.0;
        add_projected_J(Tc, Ta_g, Yc, Ya);
        if (prof) prof->micro_coulomb += now_sec() - tj0;
      }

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
