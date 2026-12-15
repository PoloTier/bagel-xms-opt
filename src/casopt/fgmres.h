#ifndef CASSCF_OPT_CASOPT_FGMRES_H
#define CASSCF_OPT_CASOPT_FGMRES_H

#include <src/util/math/pairfile.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

namespace bagel {
namespace casopt {

// Right-Preconditioned Restarted Flexible GMRES (Saad 1993) for solving:
//     A * x + source = 0   <==>   A * x = -source
// (matching BAGEL CPCASSCF's convention where LinearRM minimizes ||source + A * x||!).
//
// Guarantees:
//   - Outer matrix-vector products use the 100% EXACT DF operator A.
//   - Preconditioner M_k^{-1} may vary across iterations (e.g., inner THC-preconditioned GMRES).
//   - Convergence is certified strictly on the TRUE outer residual ||source + A * x||!
template <typename Vec, typename ApplyExactFn, typename PrecondFn, typename MonitorFn>
std::shared_ptr<Vec> solve_fgmres_z(
    const std::shared_ptr<const Vec>& source,
    const int max_outer_matvecs,
    const int restart_m,
    const double zthresh,
    const double lambda,
    ApplyExactFn&& apply_exact,
    PrecondFn&& apply_precond,
    MonitorFn&& monitor,
    double& out_orb_rms,
    double& out_ci_rms,
    size_t& out_outer_calls,
    bool* out_converged = nullptr) {

  if (out_converged) *out_converged = false;
  auto x = source->clone();
  x->zero();

  // Initial residual r = -source - A * x = -source
  auto r = source->copy();
  r->scale(-1.0);

  out_orb_rms = r->first()->rms();
  out_ci_rms = r->second()->rms() * lambda;
  out_outer_calls = 0;
  if (std::isfinite(out_orb_rms) && std::isfinite(out_ci_rms) && out_orb_rms + out_ci_rms < zthresh) {
    if (out_converged) *out_converged = true;
    return x;
  }

  const int m = std::max(2, restart_m);

  while (static_cast<int>(out_outer_calls) < max_outer_matvecs) {
    double beta = r->norm();
    if (!std::isfinite(beta)) break;
    if (beta < 1.0e-30) {
      out_orb_rms = r->first()->rms();
      out_ci_rms = r->second()->rms() * lambda;
      if (std::isfinite(out_orb_rms) && std::isfinite(out_ci_rms) && out_orb_rms + out_ci_rms < zthresh) {
        if (out_converged) *out_converged = true;
      }
      break;
    }

    std::vector<std::shared_ptr<Vec>> V(static_cast<size_t>(m + 1));
    std::vector<std::shared_ptr<Vec>> Z(static_cast<size_t>(m));
    std::vector<double> H(static_cast<size_t>(m + 1) * static_cast<size_t>(m), 0.0);
    std::vector<double> cs(static_cast<size_t>(m), 0.0);
    std::vector<double> sn(static_cast<size_t>(m), 0.0);
    std::vector<double> g(static_cast<size_t>(m + 1), 0.0);

    V[0] = r->copy();
    V[0]->scale(1.0 / beta);
    g[0] = beta;

    int k_done = 0;
    for (int j = 0; j < m && static_cast<int>(out_outer_calls) < max_outer_matvecs; ++j) {
      // Right preconditioning: Z[j] = M_j^{-1}(V[j])
      Z[j] = apply_precond(V[j]);
      if (Z[j]->norm() < 1.0e-30) {
        Z[j] = V[j]->copy();
      }

      // Outer EXACT operator action: w = A * Z[j]
      auto w = apply_exact(Z[j]);
      ++out_outer_calls;

      // Modified Gram-Schmidt with re-orthogonalization for full machine-precision orthogonality
      for (int pass = 0; pass < 2; ++pass) {
        for (int i = 0; i <= j; ++i) {
          const double hij = w->dot_product(*V[i]);
          H[i + static_cast<size_t>(m + 1) * j] += hij;
          w->ax_plus_y(-hij, V[i]);
        }
      }
      const double h_next = w->norm();
      H[(j + 1) + static_cast<size_t>(m + 1) * j] = h_next;
      if (h_next > 1.0e-30) {
        V[j + 1] = w->copy();
        V[j + 1]->scale(1.0 / h_next);
      } else {
        V[j + 1] = w->clone();
        V[j + 1]->zero();
      }

      // Apply previous Givens rotations to column j of H
      for (int i = 0; i < j; ++i) {
        const double h1 = H[i + static_cast<size_t>(m + 1) * j];
        const double h2 = H[(i + 1) + static_cast<size_t>(m + 1) * j];
        H[i + static_cast<size_t>(m + 1) * j] = cs[i] * h1 + sn[i] * h2;
        H[(i + 1) + static_cast<size_t>(m + 1) * j] = -sn[i] * h1 + cs[i] * h2;
      }

      // Compute new Givens rotation eliminating H(j+1, j)
      const double hjj = H[j + static_cast<size_t>(m + 1) * j];
      const double hj1 = H[(j + 1) + static_cast<size_t>(m + 1) * j];
      const double denom = std::hypot(hjj, hj1);
      if (denom > 1.0e-30) {
        cs[j] = hjj / denom;
        sn[j] = hj1 / denom;
      } else {
        cs[j] = 1.0;
        sn[j] = 0.0;
      }
      H[j + static_cast<size_t>(m + 1) * j] = cs[j] * hjj + sn[j] * hj1;
      H[(j + 1) + static_cast<size_t>(m + 1) * j] = 0.0;

      const double gj = g[j];
      g[j] = cs[j] * gj;
      g[j + 1] = -sn[j] * gj;

      k_done = j + 1;

      // Estimate upper-bound RMS from |g[j+1]| to avoid premature restart; monitor progress
      const double est_res = std::fabs(g[j + 1]);
      const double inv_sqrt_orb = 1.0 / std::sqrt(static_cast<double>(std::max<size_t>(1, source->first()->size())));
      monitor(static_cast<int>(out_outer_calls) - 1, est_res * inv_sqrt_orb, 0.0);

      // Early exit from cycle if Krylov residual norm is already well below zthresh
      if (est_res * inv_sqrt_orb < 0.25 * zthresh || h_next < 1.0e-28) {
        break;
      }
    }

    // Back-substitution for y in H(0:k_done, 0:k_done) * y = g(0:k_done)
    std::vector<double> y(static_cast<size_t>(k_done), 0.0);
    for (int i = k_done - 1; i >= 0; --i) {
      double sum = g[i];
      for (int j = i + 1; j < k_done; ++j)
        sum -= H[i + static_cast<size_t>(m + 1) * j] * y[j];
      const double diag = H[i + static_cast<size_t>(m + 1) * i];
      y[i] = (std::fabs(diag) > 1.0e-30) ? (sum / diag) : 0.0;
    }
    for (int j = 0; j < k_done; ++j) {
      x->ax_plus_y(y[j], Z[j]);
    }

    // Compute TRUE outer residual r = -source - A * x to guarantee exact convergence!
    auto Ax = apply_exact(x);
    ++out_outer_calls;
    r = source->copy();
    *r += *Ax;
    r->scale(-1.0);
    out_orb_rms = r->first()->rms();
    out_ci_rms = r->second()->rms() * lambda;
    monitor(static_cast<int>(out_outer_calls) - 1, out_orb_rms, out_ci_rms);
    if (!std::isfinite(out_orb_rms) || !std::isfinite(out_ci_rms)) break;
    if (out_orb_rms + out_ci_rms < zthresh) {
      if (out_converged) *out_converged = true;
      break;
    }
  }
  return x;
}

// Compact inner GMRES (no restart, diagonally right-preconditioned) used inside FGMRES
// to invert the fast THC-approximated Z-CASSCF operator to relative tolerance inner_rtol!
template <typename Vec, typename ApplyApproxFn, typename DiagPrecondFn>
std::shared_ptr<Vec> solve_inner_gmres_z(
    const std::shared_ptr<const Vec>& rhs,
    const int max_inner_iters,
    const double inner_rtol,
    ApplyApproxFn&& apply_approx,
    DiagPrecondFn&& apply_diag) {

  auto x = rhs->clone();
  x->zero();
  const double beta = rhs->norm();
  if (beta < 1.0e-30) return x;

  const int m = std::max(1, max_inner_iters);
  std::vector<std::shared_ptr<Vec>> V(static_cast<size_t>(m + 1));
  std::vector<std::shared_ptr<Vec>> Z(static_cast<size_t>(m));
  std::vector<double> H(static_cast<size_t>(m + 1) * static_cast<size_t>(m), 0.0);
  std::vector<double> cs(static_cast<size_t>(m), 0.0);
  std::vector<double> sn(static_cast<size_t>(m), 0.0);
  std::vector<double> g(static_cast<size_t>(m + 1), 0.0);

  V[0] = rhs->copy();
  V[0]->scale(1.0 / beta);
  g[0] = beta;

  int k_done = 0;
  for (int j = 0; j < m; ++j) {
    Z[j] = apply_diag(V[j]);
    auto w = apply_approx(Z[j]);
    for (int pass = 0; pass < 2; ++pass) {
      for (int i = 0; i <= j; ++i) {
        const double hij = w->dot_product(*V[i]);
        H[i + static_cast<size_t>(m + 1) * j] += hij;
        w->ax_plus_y(-hij, V[i]);
      }
    }
    const double h_next = w->norm();
    H[(j + 1) + static_cast<size_t>(m + 1) * j] = h_next;
    if (h_next > 1.0e-30) {
      V[j + 1] = w->copy();
      V[j + 1]->scale(1.0 / h_next);
    } else {
      V[j + 1] = w->clone();
      V[j + 1]->zero();
    }
    for (int i = 0; i < j; ++i) {
      const double h1 = H[i + static_cast<size_t>(m + 1) * j];
      const double h2 = H[(i + 1) + static_cast<size_t>(m + 1) * j];
      H[i + static_cast<size_t>(m + 1) * j] = cs[i] * h1 + sn[i] * h2;
      H[(i + 1) + static_cast<size_t>(m + 1) * j] = -sn[i] * h1 + cs[i] * h2;
    }
    const double hjj = H[j + static_cast<size_t>(m + 1) * j];
    const double hj1 = H[(j + 1) + static_cast<size_t>(m + 1) * j];
    const double denom = std::hypot(hjj, hj1);
    if (denom > 1.0e-30) {
      cs[j] = hjj / denom;
      sn[j] = hj1 / denom;
    } else {
      cs[j] = 1.0;
      sn[j] = 0.0;
    }
    H[j + static_cast<size_t>(m + 1) * j] = cs[j] * hjj + sn[j] * hj1;
    H[(j + 1) + static_cast<size_t>(m + 1) * j] = 0.0;

    const double gj = g[j];
    g[j] = cs[j] * gj;
    g[j + 1] = -sn[j] * gj;
    k_done = j + 1;

    if (std::fabs(g[j + 1]) <= inner_rtol * beta || h_next < 1.0e-28) break;
  }

  std::vector<double> y(static_cast<size_t>(k_done), 0.0);
  for (int i = k_done - 1; i >= 0; --i) {
    double sum = g[i];
    for (int j = i + 1; j < k_done; ++j)
      sum -= H[i + static_cast<size_t>(m + 1) * j] * y[j];
    const double diag = H[i + static_cast<size_t>(m + 1) * i];
    y[i] = (std::fabs(diag) > 1.0e-30) ? (sum / diag) : 0.0;
  }
  for (int j = 0; j < k_done; ++j) {
    x->ax_plus_y(y[j], Z[j]);
  }
  return x;
}

}  // namespace casopt
}  // namespace bagel

#endif  // CASSCF_OPT_CASOPT_FGMRES_H
