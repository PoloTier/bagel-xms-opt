// Block Davidson for a real spin-free Hamiltonian in the complete singlet CSF space.
#pragma once
#include <src/ci/fci/native_csf/native_solver.h>
#include <src/ci/fci/csf_sigma.h>
#include <src/util/math/davidson.h>
#include <iomanip>
#include <numeric>
#include <random>

namespace bagel { namespace native_csf {

struct ReferenceRoots {
  std::vector<double> energies;
  std::shared_ptr<Matrix> coefficients;
  double audit_max_rms = 0.0;
  double audit_sigma_sec = 0.0;
  size_t davidson_sigma_calls = 0;
  size_t audit_sigma_calls = 0;
};

struct DirectAuditResult {
  bool accepted = false;
  std::vector<double> energies;
  std::shared_ptr<Matrix> coefficients;
  double max_rms = 0.0;
  double max_orth_err = 0.0;
  double sigma_sec = 0.0;
  size_t sigma_calls = 0;
};

// A3 exact post-semicanonical Givens CI transport verification:
// Checks orthonormality, runs ONE exact H'*C pass, checks Rayleigh-quotient residual
// ||H'C_s - E'_s C_s||_2 / sqrt(ndet) < tolerance, non-decreasing root order, and
// state/state-averaged energy invariance. Falls back cleanly to Davidson if any check fails.
inline DirectAuditResult try_direct_root_audit(
    std::shared_ptr<const csf_rdm4::Table> table, const MOFile& jop,
    int states, double tolerance, double core,
    const std::shared_ptr<const Matrix>& guess,
    const std::vector<double>& weights,
    const std::vector<double>& prev_energies,
    double prev_energy_av) {
  DirectAuditResult res;
  if (!table || !guess || states < 1 || !(tolerance > 0.0)) return res;
  const size_t rows = table->ncsf();
  if (static_cast<size_t>(states) > rows || guess->ndim() != rows || guess->mdim() != static_cast<size_t>(states))
    return res;

  // 1. Check exact root orthonormality: max|C^T C - I| < 1e-10
  Matrix ovl(states, states, true);
  dgemm_("T", "N", states, states, static_cast<int>(rows), 1.0,
         guess->data(), static_cast<int>(rows),
         guess->data(), static_cast<int>(rows),
         0.0, ovl.data(), states);
  double max_orth = 0.0;
  for (int j = 0; j < states; ++j) {
    for (int i = 0; i < states; ++i) {
      const double target = (i == j) ? 1.0 : 0.0;
      const double err = std::abs(ovl.element(i, j) - target);
      if (!std::isfinite(err)) return res;
      if (err > max_orth) max_orth = err;
    }
  }
  res.max_orth_err = max_orth;
  if (max_orth > 1.0e-10) return res;

  // 2. Single exact H' * C pass
  auto op = csf_sigma::cached_operator(table);
  const bool use_batch = casopt::active_config().csf_sigma_batch;
  const bool use_team = !use_batch && casopt::active_config().csf_sigma_team;
  std::vector<std::vector<double>> root_imgs(static_cast<size_t>(states), std::vector<double>(rows, 0.0));
  const auto t0 = std::chrono::steady_clock::now();
  if (use_team || (use_batch && states > 1)) {
    std::vector<const double*> root_ptrs(static_cast<size_t>(states));
    std::vector<double*> img_ptrs(static_cast<size_t>(states));
    for (int s = 0; s < states; ++s) {
      root_ptrs[static_cast<size_t>(s)] = guess->element_ptr(0, s);
      img_ptrs[static_cast<size_t>(s)] = root_imgs[static_cast<size_t>(s)].data();
    }
    if (use_batch) {
      csf_sigma::BatchScratch batch_scratch;
      op->apply_batch(jop, root_ptrs, img_ptrs, batch_scratch);
    } else {
      std::vector<csf_sigma::BatchScratch> team_scratch;
      op->apply_team_batch(jop, root_ptrs, img_ptrs, 64, &team_scratch);
    }
  } else {
    std::vector<double> c(rows), pairs, work, image;
    for (int s = 0; s < states; ++s) {
      std::copy_n(guess->element_ptr(0, s), rows, c.data());
      op->prepare(c, pairs);
      op->apply(pairs, jop, work, image);
      std::copy_n(image.data(), rows, root_imgs[static_cast<size_t>(s)].data());
    }
  }
  res.sigma_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  res.sigma_calls = static_cast<size_t>(states);

  // 3. Rayleigh quotients, exact determinant-RMS residuals, root ordering & energy invariance
  std::vector<double> energies(static_cast<size_t>(states), 0.0);
  double max_rms = 0.0;
  const double inv_ndet = 1.0 / static_cast<double>(table->ndet());
  for (int s = 0; s < states; ++s) {
    const double* vec = guess->element_ptr(0, s);
    const double* img = root_imgs[static_cast<size_t>(s)].data();
    const double e_act = ddot_(static_cast<int>(rows), vec, 1, img, 1);
    if (!std::isfinite(e_act)) return res;
    double sq = 0.0;
    for (size_t i = 0; i < rows; ++i) {
      const double r = img[i] - e_act * vec[i];
      sq += r * r;
    }
    const double rms = std::sqrt(sq * inv_ndet);
    if (!std::isfinite(rms) || rms >= tolerance) return res;
    if (rms > max_rms) max_rms = rms;
    energies[static_cast<size_t>(s)] = e_act + core;
    if (s > 0 && energies[static_cast<size_t>(s)] < energies[static_cast<size_t>(s - 1)] - 1.0e-12)
      return res;
  }

  // Verify invariance against pre-semicanonical energies when supplied
  const double e_tol = std::max(1.0e-9, 100.0 * tolerance);
  if (prev_energies.size() == static_cast<size_t>(states)) {
    for (int s = 0; s < states; ++s) {
      if (std::abs(energies[static_cast<size_t>(s)] - prev_energies[static_cast<size_t>(s)]) > e_tol)
        return res;
    }
  }
  if (weights.size() == static_cast<size_t>(states) && std::isfinite(prev_energy_av)) {
    double e_av = 0.0;
    for (int s = 0; s < states; ++s) e_av += weights[static_cast<size_t>(s)] * energies[static_cast<size_t>(s)];
    if (std::abs(e_av - prev_energy_av) > std::max(1.0e-10, 10.0 * tolerance))
      return res;
  }

  res.accepted = true;
  res.energies = std::move(energies);
  res.coefficients = std::make_shared<Matrix>(*guess);
  res.max_rms = max_rms;
  return res;
}

inline ReferenceRoots reference_roots(std::shared_ptr<const csf_rdm4::Table> table, const MOFile& jop,
    int states, int maxiter, int subspace, int nguess, double tolerance, double core,
    const std::shared_ptr<const Matrix>& previous) {
  const size_t rows=table->ncsf();
  if (states<1 || static_cast<size_t>(states)>rows || maxiter<1 || subspace<2 || !(tolerance>0))
    throw std::invalid_argument("invalid native CSF Davidson parameters");
  if (previous && (previous->ndim()!=rows || previous->mdim()!=states))
    throw std::invalid_argument("incompatible CSF reference guess dimensions");
  auto op = csf_sigma::cached_operator(table);
  const bool use_batch = casopt::active_config().csf_sigma_batch;
  const bool use_team = !use_batch && casopt::active_config().csf_sigma_team;
  std::vector<double> c(rows), pairs, work, image;
  csf_sigma::BatchScratch batch_scratch;
  std::vector<csf_sigma::BatchScratch> team_scratch;
  const auto diagonal=hamiltonian_diagonal(*table,jop);
  size_t dav_sigma_calls = 0;
  auto apply=[&](const double* trial) {
    std::copy_n(trial,rows,c.data());
    op->prepare(c,pairs);
    op->apply(pairs,jop,work,image);
  };
  std::vector<std::shared_ptr<const Matrix>> trials(states),images(states);
  if (previous) {
    for (int s=0; s<states; ++s) trials[s]=previous->get_submatrix(0,s,rows,1);
  } else {
    // Diagonalise the selected low-diagonal CSF model. Add a deterministic,
    // full-space component to seed other spatial symmetries on cold starts.
    const size_t m=std::min(rows,std::max<size_t>(states+8,std::max(states,nguess)));
    std::vector<size_t> order(rows);
    std::iota(order.begin(),order.end(),size_t{0});
    std::partial_sort(order.begin(),order.begin()+m,order.end(),[&](size_t a,size_t b){
      return diagonal[a]==diagonal[b] ? a<b : diagonal[a]<diagonal[b];
    });
    Matrix model(m,m,true);
    if (use_team || (use_batch && m > 1)) {
      std::vector<std::vector<double>> unit_vecs(m, std::vector<double>(rows, 0.0));
      std::vector<std::vector<double>> unit_imgs(m, std::vector<double>(rows, 0.0));
      std::vector<const double*> t_ptrs(m);
      std::vector<double*> s_ptrs(m);
      for (size_t j = 0; j < m; ++j) {
        unit_vecs[j][order[j]] = 1.0;
        t_ptrs[j] = unit_vecs[j].data();
        s_ptrs[j] = unit_imgs[j].data();
      }
      if (use_batch) op->apply_batch(jop, t_ptrs, s_ptrs, batch_scratch);
      else op->apply_team_batch(jop, t_ptrs, s_ptrs, 64, &team_scratch);
      dav_sigma_calls += m;
      for (size_t j = 0; j < m; ++j)
        for (size_t i = 0; i < m; ++i)
          model.element(i, j) = unit_imgs[j][order[i]];
    } else {
      std::vector<double> unit(rows,0.);
      for (size_t j=0; j<m; ++j) {
        unit[order[j]]=1.;
        apply(unit.data());
        ++dav_sigma_calls;
        for (size_t i=0; i<m; ++i) model.element(i,j)=image[order[i]];
        unit[order[j]]=0.;
      }
    }
    VectorB eigenvalues(m);
    model.diagonalize(eigenvalues);
    std::mt19937_64 rng(1729);
    std::uniform_real_distribution<double> random(-1.,1.);
    for (int s=0; s<states; ++s) {
      auto guess=std::make_shared<Matrix>(rows,1,true);
      if (m<rows) {
        const double scale=0.02/std::sqrt(double(rows));
        for (size_t i=0; i<rows; ++i) guess->data()[i]=scale*random(rng);
      }
      for (size_t a=0; a<m; ++a) guess->data()[order[a]]+=model.element(a,s);
      guess->scale(1./guess->norm());
      trials[s]=guess;
    }
  }
  DavidsonDiag<Matrix> davidson(states,subspace);
  std::cout<<"NATIVE_CSF_FCI rows="<<rows<<" states="<<states<<" guess="
           <<(previous ? "previous_reference" : "csf_model")<<std::endl;
  std::cout<<"  === FCI iteration ==="<<std::endl<<std::endl;
  for (int iter=0; iter<maxiter; ++iter) {
    const auto start=std::chrono::steady_clock::now();
    if (use_batch || use_team) {
      std::vector<const double*> active_trials;
      std::vector<double*> active_sigmas;
      active_trials.reserve(states);
      active_sigmas.reserve(states);
      for (int s = 0; s < states; ++s) {
        images[s].reset();
        if (!trials[s]) continue;
        auto sigma = std::make_shared<Matrix>(rows, 1, true);
        active_trials.push_back(trials[s]->data());
        active_sigmas.push_back(sigma->data());
        images[s] = sigma;
      }
      if (use_batch) op->apply_batch(jop, active_trials, active_sigmas, batch_scratch);
      else op->apply_team_batch(jop, active_trials, active_sigmas, 64, &team_scratch);
      dav_sigma_calls += active_trials.size();
    } else {
      for (int s=0; s<states; ++s) {
        images[s].reset();
        if (!trials[s]) continue;
        apply(trials[s]->data());
        ++dav_sigma_calls;
        auto sigma=std::make_shared<Matrix>(rows,1,true);
        std::copy_n(image.data(),rows,sigma->data());
        images[s]=sigma;
      }
    }
    auto energies=davidson.compute(trials,images);
    auto residuals=davidson.residual();
    bool converged=true;
    for (int s=0; s<states; ++s) {
      // Use the equivalent norm in the determinant-sized physical metric.
      const double err=residuals[s]->norm()/std::sqrt(double(table->ndet()));
      if (!std::isfinite(err) || !std::isfinite(energies[s])) throw std::runtime_error("nonfinite native CSF FCI residual");
      const bool done=err<tolerance;
      double elapsed=s==0 ? std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count() : 0.;
      std::cout<<std::setw(7)<<iter<<std::setw(3)<<s<<std::setw(2)<<(done ? "*" : " ")
               <<std::setw(17)<<std::fixed<<std::setprecision(8)<<energies[s]+core<<"   "
               <<std::setw(10)<<std::scientific<<std::setprecision(2)<<err<<std::fixed
               <<std::setw(10)<<std::setprecision(2)<<elapsed<<std::endl;
      trials[s].reset();
      if (done) continue;
      converged=false;
      auto& v=*residuals[s];
      for (size_t k=0; k<rows; ++k) v.data()[k]/=std::min(energies[s]-diagonal[k],-0.1);
      v.scale(1./v.norm());
      trials[s]=residuals[s];
    }
    if (!converged) continue;
    auto roots=davidson.civec();
    auto out=std::make_shared<Matrix>(rows,states,true);
    // Reapply H after the final subspace rotation. This independent audit is
    // also valid for a one-step solve when the model spans the singlet space.
    double max_rms=0.;
    const auto t_audit0 = std::chrono::steady_clock::now();
    if (use_team || (use_batch && states > 1)) {
      std::vector<const double*> root_ptrs(states);
      std::vector<std::vector<double>> root_imgs(states, std::vector<double>(rows, 0.0));
      std::vector<double*> img_ptrs(states);
      for (int s = 0; s < states; ++s) {
        root_ptrs[s] = roots[s]->data();
        img_ptrs[s] = root_imgs[s].data();
      }
      if (use_batch) op->apply_batch(jop, root_ptrs, img_ptrs, batch_scratch);
      else op->apply_team_batch(jop, root_ptrs, img_ptrs, 64, &team_scratch);
      for (int s = 0; s < states; ++s) {
        const double* vec = roots[s]->data();
        double square = 0.0;
        for (size_t i = 0; i < rows; ++i) {
          const double residual = root_imgs[s][i] - energies[s] * vec[i];
          square += residual * residual;
        }
        const double rms = std::sqrt(square / table->ndet());
        if (!std::isfinite(rms) || rms >= tolerance)
          throw std::runtime_error("native CSF FCI failed independent residual audit");
        max_rms = std::max(max_rms, rms);
        std::copy_n(vec, rows, out->element_ptr(0, s));
        energies[s] += core;
      }
    } else {
      for (int s=0;s<states;++s) {
        const double* vec=roots[s]->data();
        apply(vec);
        double square=0.;
        for (size_t i=0;i<rows;++i) {
          const double residual=image[i]-energies[s]*vec[i];
          square+=residual*residual;
        }
        const double rms=std::sqrt(square/table->ndet());
        if (!std::isfinite(rms) || rms>=tolerance) throw std::runtime_error("native CSF FCI failed independent residual audit");
        max_rms=std::max(max_rms,rms);
        std::copy_n(vec,rows,out->element_ptr(0,s));
        energies[s]+=core;
      }
    }
    const double audit_sigma_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_audit0).count();
    std::printf("NATIVE_CSF_FCI_DONE roots=%d iterations=%d true_max_rms=%.16e threshold=%.16e\n",states,iter+1,max_rms,tolerance);
    ReferenceRoots ret;
    ret.energies = std::move(energies);
    ret.coefficients = std::move(out);
    ret.audit_max_rms = max_rms;
    ret.audit_sigma_sec = audit_sigma_sec;
    ret.davidson_sigma_calls = dav_sigma_calls;
    ret.audit_sigma_calls = static_cast<size_t>(states);
    return ret;
  }
  throw std::runtime_error("native CSF FCI did not converge within maxiter_fci");
}

} }
