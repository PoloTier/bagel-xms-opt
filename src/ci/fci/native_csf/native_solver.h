// Real singlet Z-response vectors in orbital and spin-adapted CI coordinates.
// Strictly JSON-controlled via casopt::active_config() (zero getenv()).
#pragma once
#include <src/casopt/context.h>
#include <src/ci/fci/csf_rdm4.h>
#include <src/ci/fci/mofile.h>
#include <src/util/f77.h>
#include <src/util/math/linearRM.h>
#include <src/util/math/pairfile.h>
#include <chrono>
#include <cstdio>

namespace bagel { namespace native_csf {

using Vector = PairFile<Matrix,Matrix>;

// Each column is a state. Match the two orthogonality conventions in CPCASSCF.
inline void project(Matrix& ci, const Matrix& references, bool project_all) {
  if (ci.ndim()!=references.ndim() || ci.mdim()!=references.mdim())
    throw std::invalid_argument("native CSF projector dimensions disagree");
  const int n=ci.ndim();
  for (int s=0; s<ci.mdim(); ++s) {
    double* out=ci.element_ptr(0,s);
    const int first=project_all ? 0 : s;
    const int last=project_all ? references.mdim() : s+1;
    for (int j=first; j<last; ++j) {
      const double* ref=references.element_ptr(0,j);
      daxpy_(n, -ddot_(n,ref,1,out,1), ref,1,out,1);
    }
  }
}

inline std::vector<double> hamiltonian_diagonal(const csf_rdm4::Table& table, const MOFile& jop) {
  const size_t n=table.norb(), rows=table.ncsf(), pairs=n*(n+1)/2;
  if (jop.hz() || jop.sizeij()!=static_cast<int>(pairs))
    throw std::invalid_argument("native CSF diagonal requires real packed spatial integrals");
  const double* h=jop.mo1e_ptr();
  const double* v=jop.mo2e_ptr();
  std::vector<double> result(rows);
  const int wt = ::bagel::thread_budget::worker_threads();

  const auto& plan = table.diagonal_plan();
  if (plan.fast_exact) {
    const size_t off_pairs = plan.off_pairs;
    std::vector<double> h_diag(n);
    std::vector<double> v_dd(n);
    std::vector<double> v_d_off(off_pairs);
    std::vector<double> v_off(off_pairs);
    for (size_t p = 0; p < n; ++p) {
      const size_t pp = p * (p + 1) / 2 + p;
      h_diag[p] = h[pp];
      v_dd[p] = 0.5 * v[pairs * pp + pp];
    }
    size_t oidx = 0;
    for (size_t q = 1; q < n; ++q) {
      const size_t qq = q * (q + 1) / 2 + q;
      for (size_t p = 0; p < q; ++p, ++oidx) {
        const size_t pp = p * (p + 1) / 2 + p;
        const size_t pq = q * (q + 1) / 2 + p;
        v_d_off[oidx] = v[pairs * qq + pp];
        v_off[oidx] = v[pairs * pq + pq];
      }
    }
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(wt) if (wt > 1 && rows >= 1024)
#endif
    for (size_t row = 0; row < rows; ++row) {
      const double* occ = plan.diag_occ.data() + row * n;
      const double* off = plan.off_v_coeff.data() + row * off_pairs;
      double val = 0.0;
      for (size_t p = 0; p < n; ++p) {
        const double np = occ[p];
        val += np * (h_diag[p] + np * v_dd[p]);
      }
      size_t k = 0;
      for (size_t q = 1; q < n; ++q) {
        const double nq = occ[q];
        for (size_t p = 0; p < q; ++p, ++k) {
          val += occ[p] * nq * v_d_off[k];
        }
      }
      double off_sum = 0.0;
#ifdef _OPENMP
      #pragma omp simd reduction(+:off_sum)
#endif
      for (size_t idx = 0; idx < off_pairs; ++idx) {
        off_sum += off[idx] * v_off[idx];
      }
      result[row] = val + off_sum;
    }
    return result;
  }

  const auto& ops=table.excitations();
  struct Link { size_t column, pair; double value; };
#ifdef _OPENMP
  #pragma omp parallel num_threads(wt) if (wt > 1 && rows>=1024)
#endif
  {
    std::vector<Link> links;
#ifdef _OPENMP
    #pragma omp for schedule(static)
#endif
    for (size_t row=0; row<rows; ++row) {
      links.clear();
      double value=0;
      for (size_t q=0; q<n; ++q) for (size_t p=0; p<n; ++p) {
        const size_t high=std::max(p,q), low=std::min(p,q);
        const size_t pair=high*(high+1)/2+low;
        const auto op_row=(p+n*q)*rows+row;
        for (auto k=ops.offsets[op_row]; k<ops.offsets[op_row+1]; ++k) {
          const auto col=ops.columns[k];
          const double coeff=ops.values[k];
          if (col==row) value+=h[pair]*coeff;
          links.push_back({col,pair,coeff});
        }
      }
      std::sort(links.begin(),links.end(),[](const Link& a,const Link& b){return a.column<b.column;});
      for (size_t first=0; first<links.size();) {
        size_t last=first+1;
        while (last<links.size() && links[last].column==links[first].column) ++last;
        for (size_t a=first; a<last; ++a) {
          const auto& la=links[a];
          const auto va=v+pairs*la.pair;
          value+=0.5*la.value*la.value*va[la.pair];
          for (size_t b=first; b<a; ++b)
            value+=la.value*va[links[b].pair]*links[b].value;
        }
        first=last;
      }
      result[row]=value;
    }
  }
  return result;
}

inline std::shared_ptr<Matrix> ci_denominator(const csf_rdm4::Table& table, const MOFile& jop,
                                              const std::vector<double>& active_energies, double lambda) {
  const auto diagonal=hamiltonian_diagonal(table,jop);
  auto out=std::make_shared<Matrix>(diagonal.size(),active_energies.size(),true);
  for (size_t s=0; s<active_energies.size(); ++s) {
    double* column=out->element_ptr(0,s);
    for (size_t i=0; i<diagonal.size(); ++i) {
      const double d=diagonal[i]-active_energies[s];
      column[i]=std::copysign(std::max(std::abs(d),1.e-8),d)/(lambda*lambda);
    }
  }
  return out;
}

inline void precondition(Vector& v, const Matrix& orb_denom, const Matrix& ci_denom,
                         const Matrix& references, bool project_all) {
  *v.first()/=orb_denom;
  *v.second()/=ci_denom;
  project(*v.second(),references,project_all);
}

template<class Apply,class Precondition>
std::shared_ptr<Vector> solve(const std::shared_ptr<Vector>& source, int budget, double tolerance,
                              double lambda, size_t ndet, Apply apply, Precondition precond) {
  using Clock=std::chrono::steady_clock;
  const int states=source->second()->mdim();
  if (budget<3 || !(tolerance>0) || !std::isfinite(tolerance) || !states || !ndet || !(lambda>0) || !std::isfinite(lambda))
    throw std::invalid_argument("invalid native CSF response parameters");
  double orbital=0,ci=0;
  auto measure=[&](const Vector& r) {
    orbital=r.first()->rms();
    ci=lambda*r.second()->norm()/std::sqrt(static_cast<double>(ndet)*states);
    if (!std::isfinite(orbital+ci)) throw std::runtime_error("nonfinite native CSF residual");
    return orbital+ci;
  };
  auto normalise=[](Vector& v) {
    const double norm=v.norm();
    if (!(norm>0) || !std::isfinite(norm)) throw std::runtime_error("invalid native CSF search direction");
    v.scale(1./norm);
    return norm;
  };
  auto solution=source->clone();
  solution->zero();
  auto defect=source->copy();
  const double cycle_drop = casopt::active_config().z_cycle_drop;
  int steps=0, cycles=0;
  double audits_s=0;
  while (measure(*defect)>=tolerance && budget-steps-cycles>=2) {
    const double start=orbital+ci;
    ++cycles;
    auto rhs=defect->copy();
    auto trial=rhs->copy();
    precond(trial);
    const double scale=normalise(*trial);
    rhs->scale(1./scale);
    const int available=budget-steps-cycles;
    LinearRM<Vector> history(std::max(3,available),rhs);
    double best=start, inner=start;
    int stale=0,local=0;
    do {
      auto image=apply(trial);
      auto residual=history.compute_residual(trial,image);
      ++local;
      ++steps;
      residual->scale(scale);
      inner=measure(*residual);
      if (inner<0.99*best) {best=inner; stale=0;} else ++stale;
      if (inner<std::max(tolerance,start*cycle_drop) || stale>=12 || local>=available) break;
      trial=residual;
      precond(trial);
      normalise(*trial);
    } while (true);
    solution->ax_plus_y(scale,history.civec());
    const auto begin=Clock::now();
    defect=apply(solution);
    *defect+=*source;
    measure(*defect);
    audits_s+=std::chrono::duration<double>(Clock::now()-begin).count();
    std::printf("Z_NATIVE_CYCLE cycle=%d inner_steps=%d start_rms=%.16e inner_rms=%.16e true_orbital=%.16e true_ci=%.16e\n",
                cycles,local,start,inner,orbital,ci);
    std::fflush(stdout);
  }
  const bool converged=measure(*defect)<tolerance;
  std::printf("Z_NATIVE_RESIDUAL threshold=%.16e orbital_rms=%.16e scaled_ci_rms=%.16e iterations=%d audits=%d audit_seconds=%.6f converged=%d\n",
              tolerance,orbital,ci,steps,cycles,audits_s,int(converged));
  if (!converged) throw std::runtime_error("native CSF response exceeded the Hessian action budget");
  return solution;
}

} }
