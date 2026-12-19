#ifndef CASSCF_OPT_CASOPT_CSF_RELAXED_HESSIAN_H
#define CASSCF_OPT_CASOPT_CSF_RELAXED_HESSIAN_H

#include <src/casopt/config.h>
#include <src/casopt/df_projected.h>
#include <src/casopt/relaxed_hessian.h>
#include <src/ci/fci/csf_rdm4.h>
#include <src/ci/fci/csf_sigma.h>
#include <src/ci/fci/fci_base.h>
#include <src/ci/fci/native_csf/native_context.h>
#include <src/ci/fci/native_csf/native_solver.h>
#include <src/multi/casscf/rotfile.h>
#include <src/util/f77.h>
#include <src/util/math/matrix.h>
#include <src/util/parallel/mpi_interface.h>
#include <src/util/parallel/thread_budget.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace bagel {
namespace casopt {

// Exact Matrix-Free Coupled Orbital-CI Schur Complement in NativeCSF Space:
//   H_relaxed * kappa = H_oo * kappa - 2 * sum_s w_s * X_s^T [Pi_s (H_CI - E_s) Pi_s]^{-1} X_s * kappa
// Scales cleanly to large singlet active spaces (TPE CAS(8,8), Oxazole CAS(12,10),
// Stilbene SA5 CAS(10,10)) where dense ndet x ndet H_CI is infeasible, using:
//   - cached reference pair arrays B_ref[s] = S_p c^(s) (zero prepare in RHS/RDM)
//   - lockstep multi-state preconditioned CG powered by L3-resident apply_team_batch
//   - per-macro zero-extra-sigma recycled Ritz subspace (Q, H*Q) across micro-iterations
//   - exact positivity / near-degeneracy detection (never silently truncates directions)
struct CsfRelaxedCISchur {
  bool ready = false;
  int a = 0;
  int npair = 0;
  size_t ncsf = 0;
  int nstate = 0;
  bool equal_weights = true;
  double gap_floor = 1.0e-6;
  double krylov_rtol = 1.0e-5;
  int krylov_maxiter = 30;
  int max_recycle = 32;

  std::shared_ptr<const csf_rdm4::Table> table;
  std::shared_ptr<const csf_sigma::Operator> op;
  std::shared_ptr<const MOFile> jop;

  std::vector<double> weights;
  std::vector<double> E_state_act;
  std::vector<double> diag_H;
  std::vector<std::vector<double>> C_csf;
  std::vector<std::vector<double>> B_ref;

  // Per-macro recycled orthonormal basis Q (orthogonal to SA manifold) and exact H*Q.
  mutable int r_sub = 0;
  mutable std::vector<std::vector<double>> Q_sub;
  mutable std::vector<std::vector<double>> HQ_sub;
  mutable std::vector<double> T_eigvals;
  mutable std::vector<double> T_eigvecs;
  mutable bool T_dirty = false;
  mutable bool singular_detected = false;
  mutable size_t total_cg_iters = 0;
  mutable size_t total_schur_calls = 0;
  mutable size_t total_build_sigma_calls = 0;
  mutable size_t total_cg_sigma_calls = 0;
  double last_sigma_sec = 0.0;
  mutable std::vector<csf_sigma::BatchScratch> cg_team_scratch;

  void reset_solve_state() const {
    r_sub = 0;
    Q_sub.clear();
    HQ_sub.clear();
    T_eigvals.clear();
    T_eigvecs.clear();
    T_dirty = false;
    singular_detected = false;
    total_cg_iters = 0;
    total_schur_calls = 0;
    total_cg_sigma_calls = 0;
  }

  void project_sa(double* v) const {
    const int n = static_cast<int>(ncsf);
    // Twice-applied MGS guarantees machine-precision orthogonality to SA manifold.
    for (int pass = 0; pass < 2; ++pass) {
      for (int r = 0; r < nstate; ++r) {
        const double ov = ddot_(n, v, 1, C_csf[r].data(), 1);
        daxpy_(n, -ov, C_csf[r].data(), 1, v, 1);
      }
    }
  }

  void refresh_subspace_eig() const {
    if (!T_dirty || r_sub <= 0) return;
    const int r = r_sub;
    const int n = static_cast<int>(ncsf);
    Matrix T(r, r, true);
    for (int j = 0; j < r; ++j) {
      for (int i = 0; i <= j; ++i) {
        const double val = 0.5 * (ddot_(n, Q_sub[i].data(), 1, HQ_sub[j].data(), 1) +
                                  ddot_(n, Q_sub[j].data(), 1, HQ_sub[i].data(), 1));
        T(i, j) = T(j, i) = val;
      }
    }
    VectorB evals(r);
    T.diagonalize(evals);
    T_eigvals.assign(evals.data(), evals.data() + r);
    T_eigvecs.assign(T.data(), T.data() + static_cast<size_t>(r) * r);
    T_dirty = false;
  }

  void try_recycle_solution(const std::vector<double>& z, const std::vector<double>& hz) const {
    if (r_sub >= max_recycle) return;
    const int n = static_cast<int>(ncsf);
    const double z_nrm = std::sqrt(ddot_(n, z.data(), 1, z.data(), 1));
    if (!(z_nrm > 1.0e-14) || !std::isfinite(z_nrm)) return;

    std::vector<double> q(z);
    std::vector<double> hq(hz);
    // Project out SA eigenstates (exact: H C_r = E_r C_r) and existing Q_sub (twice for MGS2).
    for (int pass = 0; pass < 2; ++pass) {
      for (int r = 0; r < nstate; ++r) {
        const double ov = ddot_(n, q.data(), 1, C_csf[r].data(), 1);
        daxpy_(n, -ov, C_csf[r].data(), 1, q.data(), 1);
        daxpy_(n, -ov * E_state_act[r], C_csf[r].data(), 1, hq.data(), 1);
      }
      for (int j = 0; j < r_sub; ++j) {
        const double ov = ddot_(n, q.data(), 1, Q_sub[j].data(), 1);
        daxpy_(n, -ov, Q_sub[j].data(), 1, q.data(), 1);
        daxpy_(n, -ov, HQ_sub[j].data(), 1, hq.data(), 1);
      }
    }
    const double nrm = std::sqrt(ddot_(n, q.data(), 1, q.data(), 1));
    if (nrm > 1.0e-3 * z_nrm && nrm > 1.0e-12 && std::isfinite(nrm)) {
      const double inv = 1.0 / nrm;
      dscal_(n, inv, q.data(), 1);
      dscal_(n, inv, hq.data(), 1);
      Q_sub.push_back(std::move(q));
      HQ_sub.push_back(std::move(hq));
      ++r_sub;
      T_dirty = true;
    }
  }

  bool build(const std::shared_ptr<const FCI_base>& fci,
             const std::shared_ptr<const Geometry>& geom,
             const std::shared_ptr<const PTree>& idata,
             const int nstate_in,
             const CasOptConfig& cfg) {
    ready = false;
    singular_detected = false;
    r_sub = 0;
    Q_sub.clear();
    HQ_sub.clear();
    T_eigvals.clear();
    T_eigvecs.clear();
    T_dirty = false;
    total_cg_iters = 0;
    total_schur_calls = 0;
    total_build_sigma_calls = 0;
    total_cg_sigma_calls = 0;

    if (!mpi__ || mpi__->size() != 1) return false;
    if (!idata || !native_csf::requested(idata)) return false;
    if (!fci || !fci->det() || !fci->jop() || !fci->civectors()) return false;
    if (fci->jop()->hz() || fci->nelea() != fci->neleb() || nstate_in < 1) return false;

    const std::string path = idata->get<std::string>("csf_table", "");
    if (path.empty()) return false;
    a = fci->norb();
    if (a <= 0) return false;

    table = csf_rdm4::load(path.c_str(), static_cast<size_t>(a),
                           static_cast<size_t>(fci->nelea()),
                           static_cast<size_t>(fci->neleb()),
                           fci->det()->size());
    ncsf = table->ncsf();
    if (ncsf <= static_cast<size_t>(nstate_in) || ncsf > static_cast<size_t>(cfg.ci_csf_limit))
      return false;

    nstate = nstate_in;
    npair = a * (a + 1) / 2;
    gap_floor = cfg.ci_gap_floor;
    krylov_rtol = cfg.ci_krylov_rtol;
    krylov_maxiter = cfg.ci_krylov_maxiter;
    max_recycle = cfg.ci_krylov_recycle;
    jop = fci->jop();
    op = csf_sigma::cached_operator(table);

    const double nuc_core = geom->nuclear_repulsion() + fci->core_energy();
    weights.resize(static_cast<size_t>(nstate));
    E_state_act.resize(static_cast<size_t>(nstate));
    equal_weights = true;
    for (int s = 0; s < nstate; ++s) {
      weights[s] = fci->weight(s);
      if (s > 0 && std::fabs(weights[s] - weights[0]) > 1.0e-12) equal_weights = false;
      E_state_act[s] = fci->energy(s) - nuc_core;
    }
    // SPD CG requires equal-weights SA projection (all lower states projected out).
    if (!equal_weights) return false;

    const auto civecs = fci->civectors();
    const auto cached_roots = fci->csf_roots();
    const bool have_cached_roots = cached_roots &&
        cached_roots->ndim() == ncsf && cached_roots->mdim() == nstate;
    C_csf.resize(static_cast<size_t>(nstate));
    B_ref.resize(static_cast<size_t>(nstate));

    // Build cached B_ref[s] = S_p C_csf[s]. Reuse Davidson's independent residual audit
    // when jop & csf_roots match (eliminating redundant 8-root H*c every macro!); otherwise
    // verify exact determinant-RMS eigen-residual ||H c^(s) - E_s c^(s)||_2 / sqrt(ndet).
    const double res_limit = std::max(1.0e-6, 100.0 * fci->thresh());
    const bool reuse_audit = have_cached_roots && fci->csf_audit_valid_for(jop.get(), res_limit);
    std::vector<double> max_res_s(static_cast<size_t>(nstate), 0.0);
    const int total_p = ::bagel::thread_budget::total_threads();
    const size_t bytes_per_state = std::max<size_t>(1, (reuse_audit ? 8 : 16) * ncsf * static_cast<size_t>(npair));
    const int l3_cap = std::max(1, static_cast<int>((28ULL * 1024 * 1024) / bytes_per_state));
    const int min_inner = (bytes_per_state >= 4ULL * 1024 * 1024) ? 8 : 1;
    const int inner_cap = std::max(1, total_p / min_inner);
    const int n_teams = (nstate > 1 && total_p > 1 && ncsf * static_cast<size_t>(npair) >= 4096)
        ? std::min({nstate, total_p, l3_cap, inner_cap}) : 1;
    const int inner_t = std::max(1, total_p / n_teams);
    const double inv_sqrt_ndet = 1.0 / std::sqrt(static_cast<double>(std::max<size_t>(1, table->ndet())));
    const double t_sig0 = now_sec();

    auto init_one_state = [&](const int s, std::vector<double>& work, std::vector<double>& hc) {
      C_csf[s].resize(ncsf);
      if (have_cached_roots) {
        std::copy_n(cached_roots->element_ptr(0, s), ncsf, C_csf[s].data());
      } else {
        table->compress(civecs->data(s)->data(), C_csf[s].data());
      }
      op->prepare(C_csf[s], B_ref[s]);
      if (!reuse_audit) {
        hc.resize(ncsf);
        op->apply_raw(B_ref[s], jop->mo1e_ptr(), jop->mo2e_ptr(), work, hc.data(), 64);
        double res2 = 0.0;
        for (size_t i = 0; i < ncsf; ++i) {
          const double d = hc[i] - E_state_act[s] * C_csf[s][i];
          res2 += d * d;
        }
        max_res_s[s] = std::sqrt(res2) * inv_sqrt_ndet;
      }
    };

    if (n_teams > 1) {
      ::bagel::thread_budget::ScopedNestedBudget nested(n_teams, inner_t);
      ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
      #pragma omp parallel num_threads(n_teams) proc_bind(spread)
#endif
      {
        ::bagel::thread_budget::ScopedWorkerBudget wb(inner_t);
        std::vector<double> work, hc;
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int s = 0; s < nstate; ++s) {
          if (exc.has_exception()) continue;
          exc.run([&]() { init_one_state(s, work, hc); });
        }
      }
      exc.rethrow_if_any();
    } else {
      std::vector<double> work, hc;
      for (int s = 0; s < nstate; ++s) init_one_state(s, work, hc);
    }
    const double t_build_sec = now_sec() - t_sig0;

    double max_res = 0.0;
    if (reuse_audit) {
      max_res = fci->last_csf_audit_max_rms();
      last_sigma_sec = (fci->last_csf_sigma_sec() > 0.0) ? fci->last_csf_sigma_sec() : t_build_sec;
      total_build_sigma_calls = 0;
    } else {
      for (int s = 0; s < nstate; ++s) {
        if (!std::isfinite(max_res_s[s])) {
          max_res = max_res_s[s];
          break;
        }
        max_res = std::max(max_res, max_res_s[s]);
      }
      last_sigma_sec = t_build_sec;
      total_build_sigma_calls = static_cast<size_t>(nstate);
    }
    if (!std::isfinite(max_res) || max_res > res_limit) {
      if (mpi__->rank() == 0 && cfg.profile) {
        std::cout << "    * CASOPT CsfRelaxedCISchur skipped: H_CI eigen-residual_rms "
                  << std::scientific << max_res << " > " << res_limit << std::endl;
      }
      return false;
    }

    diag_H = native_csf::hamiltonian_diagonal(*table, *jop);
    ready = true;
    return true;
  }

  // Add exact matrix-free NativeCSF CI Schur complement contribution:
  //   sigma_out += -2 * sum_s w_s * X_s^T [Pi_s (H_CI - E_s) Pi_s]^{-1} X_s * trot
  // Returns true if exact Schur contribution was applied; false if a near-singular
  // or non-positive external CI curvature was detected (sigma_out left untouched).
  bool add_ci_schur_to_sigma(
      const RotFile& trot,
      const Matrix& coeff,
      const Matrix& cfock,
      const MacroDFCache& cache,
      const Matrix& u_nat,
      RotFile& sigma_out) const {
    if (!ready || !cache.ci_factors_ready || singular_detected) return false;
    ++total_schur_calls;

    const int n_i = static_cast<int>(ncsf);
    const int a2 = a * a;

    // Steps 1 & 2: Forward orbital -> packed pre-natural integral derivatives (dhp, dg_pq).
    std::vector<double> dhp, dg_pq;
    ci_schur_detail::compute_pre_integral_deriv(trot, coeff, cfock, cache, u_nat, dhp, dg_pq);

    // Step 3a: Build RHS b[s] = Pi_SA (dH * C_csf[s]) from cached B_ref[s] (zero prepare!).
    std::vector<std::vector<double>> b_vec(static_cast<size_t>(nstate), std::vector<double>(ncsf, 0.0));
    const int total_p = ::bagel::thread_budget::total_threads();
    const size_t bytes_per_state = std::max<size_t>(1, 16 * ncsf * static_cast<size_t>(npair));
    const int l3_cap = std::max(1, static_cast<int>((28ULL * 1024 * 1024) / bytes_per_state));
    const int min_inner = (bytes_per_state >= 4ULL * 1024 * 1024) ? 8 : 1;
    const int inner_cap = std::max(1, total_p / min_inner);
    const int state_teams = (nstate > 1 && total_p > 1 && ncsf * static_cast<size_t>(npair) >= 4096)
        ? std::min({nstate, total_p, l3_cap, inner_cap}) : 1;
    const int state_inner = std::max(1, total_p / state_teams);

    if (state_teams > 1) {
      ::bagel::thread_budget::ScopedNestedBudget nested(state_teams, state_inner);
      ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
      #pragma omp parallel num_threads(state_teams) proc_bind(spread)
#endif
      {
        ::bagel::thread_budget::ScopedWorkerBudget wb(state_inner);
        std::vector<double> work;
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int s = 0; s < nstate; ++s) {
          if (exc.has_exception()) continue;
          exc.run([&]() {
            if (weights[s] == 0.0) return;
            op->apply_raw(B_ref[s], dhp.data(), dg_pq.data(), work, b_vec[s].data(), 64);
            project_sa(b_vec[s].data());
          });
        }
      }
      exc.rethrow_if_any();
    } else {
      std::vector<double> work;
      for (int s = 0; s < nstate; ++s) {
        if (weights[s] == 0.0) continue;
        op->apply_raw(B_ref[s], dhp.data(), dg_pq.data(), work, b_vec[s].data(), 64);
        project_sa(b_vec[s].data());
      }
    }

    // Step 3b: Initialize z[s] and exact residual r[s] from recycled Ritz subspace (if available).
    std::vector<std::vector<double>> z_vec(static_cast<size_t>(nstate), std::vector<double>(ncsf, 0.0));
    std::vector<std::vector<double>> r_vec(static_cast<size_t>(nstate));
    std::vector<double> b_norm(static_cast<size_t>(nstate), 0.0);
    std::vector<double> tol(static_cast<size_t>(nstate), 0.0);
    std::vector<uint8_t> done(static_cast<size_t>(nstate), 0);

    if (r_sub > 0) refresh_subspace_eig();
    for (int s = 0; s < nstate; ++s) {
      if (weights[s] == 0.0) {
        done[s] = 1;
        continue;
      }
      b_norm[s] = std::sqrt(ddot_(n_i, b_vec[s].data(), 1, b_vec[s].data(), 1));
      if (!std::isfinite(b_norm[s])) {
        singular_detected = true;
        return false;
      }
      if (!(b_norm[s] > 1.0e-30)) {
        done[s] = 1;
        continue;
      }
      tol[s] = krylov_rtol * b_norm[s];
      r_vec[s] = b_vec[s];

      if (r_sub > 0) {
        const int r = r_sub;
        std::vector<double> proj(static_cast<size_t>(r), 0.0);
        for (int i = 0; i < r; ++i)
          proj[i] = ddot_(n_i, Q_sub[i].data(), 1, b_vec[s].data(), 1);
        std::vector<double> y_eig(static_cast<size_t>(r), 0.0);
        dgemv_("T", r, r, 1.0, T_eigvecs.data(), r, proj.data(), 1, 0.0, y_eig.data(), 1);
        bool ritz_spd = true;
        for (int k = 0; k < r; ++k) {
          const double d = T_eigvals[k] - E_state_act[s];
          if (d > gap_floor) {
            y_eig[k] /= d;
          } else {
            ritz_spd = false;
            break;
          }
        }
        if (ritz_spd) {
          std::vector<double> y(static_cast<size_t>(r), 0.0);
          dgemv_("N", r, r, 1.0, T_eigvecs.data(), r, y_eig.data(), 1, 0.0, y.data(), 1);
          for (int i = 0; i < r; ++i) {
            if (y[i] == 0.0) continue;
            daxpy_(n_i, y[i], Q_sub[i].data(), 1, z_vec[s].data(), 1);
            daxpy_(n_i, -y[i], HQ_sub[i].data(), 1, r_vec[s].data(), 1);
            daxpy_(n_i, y[i] * E_state_act[s], Q_sub[i].data(), 1, r_vec[s].data(), 1);
          }
          project_sa(r_vec[s].data());
          const double r_nrm = std::sqrt(ddot_(n_i, r_vec[s].data(), 1, r_vec[s].data(), 1));
          if (!std::isfinite(r_nrm)) {
            singular_detected = true;
            return false;
          }
          if (r_nrm <= tol[s]) done[s] = 1;
        }
      }
    }

    // Step 3c: Lockstep multi-state preconditioned CG powered by L3-resident apply_team_batch.
    std::vector<std::vector<double>> w_vec(static_cast<size_t>(nstate));
    std::vector<std::vector<double>> p_vec(static_cast<size_t>(nstate));
    std::vector<std::vector<double>> hp_vec(static_cast<size_t>(nstate));
    std::vector<double> rz(static_cast<size_t>(nstate), 0.0);

    auto apply_precond = [&](const int s, const std::vector<double>& r_in, std::vector<double>& w_out) {
      w_out.resize(ncsf);
      const double es = E_state_act[s];
      for (size_t i = 0; i < ncsf; ++i) {
        const double d = std::max(diag_H[i] - es, 0.05);
        w_out[i] = r_in[i] / d;
      }
      project_sa(w_out.data());
    };

    for (int s = 0; s < nstate; ++s) {
      if (done[s]) continue;
      apply_precond(s, r_vec[s], w_vec[s]);
      p_vec[s] = w_vec[s];
      hp_vec[s].resize(ncsf);
      rz[s] = ddot_(n_i, r_vec[s].data(), 1, w_vec[s].data(), 1);
      const double r_init_nrm = std::sqrt(ddot_(n_i, r_vec[s].data(), 1, r_vec[s].data(), 1));
      if (!std::isfinite(r_init_nrm) || !std::isfinite(rz[s]) || rz[s] < 0.0 ||
          (r_init_nrm > tol[s] && !(rz[s] > 0.0))) {
        singular_detected = true;
        return false;
      }
      if (!(rz[s] > 0.0)) done[s] = 1;
    }

    std::vector<int> active_states;
    std::vector<const double*> active_trials;
    std::vector<double*> active_sigmas;
    active_states.reserve(static_cast<size_t>(nstate));
    active_trials.reserve(static_cast<size_t>(nstate));
    active_sigmas.reserve(static_cast<size_t>(nstate));

    for (int it = 0; it < krylov_maxiter; ++it) {
      active_states.clear();
      active_trials.clear();
      active_sigmas.clear();
      for (int s = 0; s < nstate; ++s) {
        if (done[s]) continue;
        active_states.push_back(s);
        active_trials.push_back(p_vec[s].data());
        active_sigmas.push_back(hp_vec[s].data());
      }
      if (active_states.empty()) break;

      op->apply_team_batch(*jop, active_trials, active_sigmas, 64, &cg_team_scratch);
      ++total_cg_iters;
      total_cg_sigma_calls += active_trials.size();

      for (size_t aidx = 0; aidx < active_states.size(); ++aidx) {
        const int s = active_states[aidx];
        const double es = E_state_act[s];
        // Ap = Pi_SA (H*p - E_s * p)
        daxpy_(n_i, -es, p_vec[s].data(), 1, hp_vec[s].data(), 1);
        project_sa(hp_vec[s].data());
        const double pAp = ddot_(n_i, p_vec[s].data(), 1, hp_vec[s].data(), 1);
        const double p2 = ddot_(n_i, p_vec[s].data(), 1, p_vec[s].data(), 1);
        if (!std::isfinite(pAp) || !std::isfinite(p2) || !(pAp > gap_floor * p2)) {
          // Exact positivity guard: external state is degenerate or below SA manifold.
          // Abort Schur cleanly on this crossing macro-step instead of truncating directions.
          singular_detected = true;
          return false;
        }
        const double alpha = rz[s] / pAp;
        if (!std::isfinite(alpha)) {
          singular_detected = true;
          return false;
        }
        daxpy_(n_i, alpha, p_vec[s].data(), 1, z_vec[s].data(), 1);
        daxpy_(n_i, -alpha, hp_vec[s].data(), 1, r_vec[s].data(), 1);
        project_sa(r_vec[s].data());
        const double r_nrm = std::sqrt(ddot_(n_i, r_vec[s].data(), 1, r_vec[s].data(), 1));
        if (!std::isfinite(r_nrm)) {
          singular_detected = true;
          return false;
        }
        if (r_nrm <= tol[s]) {
          done[s] = 1;
          continue;
        }
        apply_precond(s, r_vec[s], w_vec[s]);
        const double rz_new = ddot_(n_i, r_vec[s].data(), 1, w_vec[s].data(), 1);
        if (!std::isfinite(rz_new) || !(rz_new > 0.0)) {
          singular_detected = true;
          return false;
        }
        const double beta = rz_new / rz[s];
        for (size_t i = 0; i < ncsf; ++i)
          p_vec[s][i] = w_vec[s][i] + beta * p_vec[s][i];
        rz[s] = rz_new;
      }
    }

    // Reject diverged or corrupted CG solves before accumulating into sigma_out.
    for (int s = 0; s < nstate; ++s) {
      if (done[s] || weights[s] == 0.0 || !(b_norm[s] > 1.0e-30)) continue;
      const double final_rnrm = std::sqrt(ddot_(n_i, r_vec[s].data(), 1, r_vec[s].data(), 1));
      if (!std::isfinite(final_rnrm) || final_rnrm > b_norm[s]) {
        singular_detected = true;
        return false;
      }
    }

    // Recycle converged solutions into (Q_sub, HQ_sub) with ZERO extra H*v calls:
    //   H * z_s = E_s * z_s + b_s - r_s (exact because z_s, r_s, b_s are orthogonal to C_csf).
    if (r_sub < max_recycle) {
      std::vector<double> hz_tmp(ncsf);
      for (int s = 0; s < nstate; ++s) {
        if (r_sub >= max_recycle) break;
        if (weights[s] == 0.0 || !(b_norm[s] > 1.0e-30) || r_vec[s].empty()) continue;
        const double es = E_state_act[s];
        for (size_t i = 0; i < ncsf; ++i)
          hz_tmp[i] = es * z_vec[s][i] + b_vec[s][i] - r_vec[s][i];
        try_recycle_solution(z_vec[s], hz_tmp);
      }
    }

    // Step 3d: Build transition RDMs (g1_pre, g2_pre) from z_vec[s] and cached B_ref[s].
    std::vector<double> g1_pre(static_cast<size_t>(a2), 0.0);
    std::vector<double> g2_pre(static_cast<size_t>(a2) * a2, 0.0);
    std::vector<std::vector<double>> g1_all(static_cast<size_t>(nstate), std::vector<double>(static_cast<size_t>(npair), 0.0));
    std::vector<std::vector<double>> g2_all(static_cast<size_t>(nstate), std::vector<double>(static_cast<size_t>(npair) * npair, 0.0));

    auto rdm_one_state = [&](const int s, std::vector<double>& Z_mat) {
      if (weights[s] == 0.0 || !(b_norm[s] > 1.0e-30)) return;
      dgemv_("T", n_i, npair, 1.0, B_ref[s].data(), n_i, z_vec[s].data(), 1, 0.0, g1_all[s].data(), 1);
      op->prepare(z_vec[s], Z_mat);
      dgemm_("T", "N", npair, npair, n_i, 1.0, Z_mat.data(), n_i, B_ref[s].data(), n_i, 0.0, g2_all[s].data(), npair);
    };

    if (state_teams > 1) {
      ::bagel::thread_budget::ScopedNestedBudget nested(state_teams, state_inner);
      ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
      #pragma omp parallel num_threads(state_teams) proc_bind(spread)
#endif
      {
        ::bagel::thread_budget::ScopedWorkerBudget wb(state_inner);
        std::vector<double> Z_mat;
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int s = 0; s < nstate; ++s) {
          if (exc.has_exception()) continue;
          exc.run([&]() { rdm_one_state(s, Z_mat); });
        }
      }
      exc.rethrow_if_any();
    } else {
      std::vector<double> Z_mat;
      for (int s = 0; s < nstate; ++s) rdm_one_state(s, Z_mat);
    }

    for (int s = 0; s < nstate; ++s) {
      if (weights[s] == 0.0 || !(b_norm[s] > 1.0e-30)) continue;
      ci_schur_detail::accumulate_transition_rdms_from_pair_grams(
          a, npair, weights[s], g1_all[s].data(), g2_all[s].data(), g1_pre, g2_pre);
    }

    // Steps 4 & 5: Rotate back to A_nat and add -2 * X^T z to sigma_out.
    ci_schur_detail::apply_adjoint_rdms_to_sigma(a, coeff, cfock, cache, u_nat, g1_pre, g2_pre, sigma_out);
    return true;
  }
};

}  // namespace casopt
}  // namespace bagel

#endif  // CASSCF_OPT_CASOPT_CSF_RELAXED_HESSIAN_H
