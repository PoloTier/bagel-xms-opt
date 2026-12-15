// Restarted defect correction for the constrained, lambda-scaled Z equation.
#pragma once
#include <src/grad/z_csf_history.h>
#include <chrono>
#include <cstdio>

namespace bagel {
enum class ZAction { Inner, NativeInner, Verify };

template<class Apply, class Precondition, class Monitor>
std::shared_ptr<PairFile<Matrix,Dvec>> refine_z(
    const std::shared_ptr<PairFile<Matrix,Dvec>>& source, int budget, double tolerance,
    double lambda, bool want_compact, Apply apply, Precondition precondition, Monitor monitor,
    double& orbital_rms, double& ci_rms) {
  using V = PairFile<Matrix,Dvec>;
  using Clock = std::chrono::steady_clock;
  auto solution = source->clone();
  solution->zero();
  auto defect = source->copy(); // r(0) = b exactly.
  auto measure = [&](const std::shared_ptr<V>& residual) {
    orbital_rms = residual->first()->rms();
    ci_rms = lambda*residual->second()->rms();
    if (!std::isfinite(orbital_rms+ci_rms)) throw std::runtime_error("nonfinite Z refinement defect");
    return orbital_rms+ci_rms;
  };
  std::shared_ptr<const csf_rdm4::Table> table;
  if (want_compact) {
    const std::string& cfg_path = casopt::active_config().z_csf_table;
    const char* path = !cfg_path.empty() ? cfg_path.c_str()
        : (native_csf::current() ? native_csf::current()->table_path.c_str() : nullptr);
    if (!path || !*path || mpi__->size()!=1)
      throw std::invalid_argument("compact refinement requires casscf_opt.z_csf_table (or ci_basis=csf) and a single MPI rank");
    const auto d=source->second()->det();
    table=csf_rdm4::load(path,d->norb(),d->nelea(),d->neleb(),d->size());
  }
  int steps=0, audits=0, cycles=0, compact_steps=0;
  double audit_seconds=0.0, max_compact_discard=0.0, inner_metric=measure(defect);
  while (measure(defect)>=tolerance && budget-steps-audits>=2) {
    ++cycles;
    const double start_metric=orbital_rms+ci_rms;
    auto rhs=defect->copy();
    bool compact=want_compact;
    double perp_rms=0.0;
    if (table) {
      double sum2=0.0;
      // A tiny true residual need not be relatively spin-pure. Only omit its
      // complement in an inner solve when its absolute physical RMS fits the
      // outer tolerance. The verification still uses the full determinant RHS.
      std::vector<double> c(table->ncsf());
      for (size_t s=0; s<rhs->second()->ij(); ++s) {
        const auto input=defect->second()->data(s);
        auto output=rhs->second()->data(s);
        table->compress(input->data(),c.data());
        table->expand(c.data(),output->data());
        for (size_t k=0; k<input->size(); ++k) {
          const double d=input->data()[k]-output->data()[k];
          sum2+=d*d;
        }
      }
      perp_rms=lambda*std::sqrt(sum2/rhs->second()->size());
      if (!(perp_rms<=0.1*tolerance)) {
        compact=false;
        rhs=defect->copy();
      }
    }
    auto trial=rhs->copy();
    precondition(trial);
    const double scale=trial->norm();
    if (!(scale>0.0) || !std::isfinite(scale))
      throw std::runtime_error("invalid preconditioned Z correction norm");
    // A y = -r/scale. LinearRM already includes the minus sign.
    rhs->scale(1.0/scale);
    trial->scale(1.0/scale);
    ZKrylovHistory history(budget,rhs,compact);
    const double relative_target=1.e-3;
    double best=start_metric;
    int stale=0, local=0;
    do {
      auto image=apply(trial, want_compact && !compact ? ZAction::NativeInner : ZAction::Inner);
      auto residual=history.compute_residual(trial,image);
      ++local;
      ++steps;
      if (compact) ++compact_steps;
      residual->scale(scale);
      inner_metric=measure(residual);
      if (inner_metric < 0.99*best) { best=inner_metric; stale=0; }
      else ++stale;
      if (inner_metric < std::max(relative_target*start_metric,tolerance) ||
          stale>=12 || budget-steps-audits<=1) break;
      monitor(steps-1,orbital_rms,ci_rms);
      trial=residual;
      precondition(trial);
      const double norm=trial->norm();
      if (!(norm>0.0) || !std::isfinite(norm))
        throw std::runtime_error("invalid preconditioned Z search direction");
      trial->scale(1.0/norm);
    } while (true);
    solution->ax_plus_y(scale,history.civec(false));
    max_compact_discard=std::max(max_compact_discard,history.max_discarded_rel());
    const auto t0=Clock::now();
    defect=apply(solution,ZAction::Verify);
    *defect+=*source;
    ++audits;
    audit_seconds+=std::chrono::duration<double>(Clock::now()-t0).count();
    measure(defect);
    monitor(steps-1,orbital_rms,ci_rms);
    if (mpi__->rank()==0)
      std::printf("Z_REFINE_CYCLE cycle=%d history=%s inner_steps=%d scale=%.16e start_rms=%.16e inner_rms=%.16e true_orbital=%.16e true_ci=%.16e spin_perp_rms=%.16e\n",
                  cycles,compact?"csf":"determinant",local,scale,start_metric,inner_metric,orbital_rms,ci_rms,perp_rms);
  }
  const bool converged=measure(defect)<tolerance;
  if (mpi__->rank()==0) {
    if (table)
      std::printf("Z CSF Krylov: mode=csf det_rows=%zu csf_rows=%zu states=%zu iterations=%d max_discarded_rel=%.9g\n",
                  source->second()->det()->size(),table->ncsf(),source->second()->ij(),compact_steps,max_compact_discard);
    std::printf("Z_REFINE cycles=%d compact_steps=%d determinant_steps=%d inner_h_calls=%d true_h_calls=%d total_h_calls=%d converged=%d\n",
                cycles,compact_steps,steps-compact_steps,steps,audits,steps+audits,int(converged));
    std::printf("Z_TRUE_RESIDUAL threshold=%.16e orbital_rms=%.16e scaled_ci_rms=%.16e iteration_sum=%.16e seconds=%.6f\n",
                tolerance,orbital_rms,ci_rms,inner_metric,audit_seconds);
  }
  if (!converged) throw std::runtime_error("Z refinement exhausted the Hessian action budget above the true residual threshold");
  return solution;
}
}
