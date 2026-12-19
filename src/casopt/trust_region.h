#ifndef CASSCF_OPT_CASOPT_TRUST_REGION_H
#define CASSCF_OPT_CASOPT_TRUST_REGION_H

#include <src/casopt/config.h>
#include <src/multi/casscf/rotfile.h>
#include <src/util/f77.h>
#include <src/util/math/matrix.h>

#include <algorithm>
#include <cmath>
#include <deque>
#include <iostream>
#include <limits>
#include <list>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace bagel {
namespace casopt {

// Exact isometric transport of a RotFile under an active-space natural-orbital
// orthogonal transformation A_new = A_old * U_nat:
//   va_new = va_old * U_nat   (v x a)
//   ca_new = ca_old * U_nat   (c x a)
//   vc_new = vc_old           (invariant)
inline void transport_rotfile_natorb(RotFile& r, const int c, const int a, const int v, const Matrix& u_nat) {
  if (a <= 0) return;
  if (v > 0) {
    auto va = r.va_mat();
    Matrix va_new = (*va) * u_nat;
    std::copy_n(va_new.data(), static_cast<size_t>(v) * a, r.ptr_va());
  }
  if (c > 0) {
    auto ca = r.ca_mat();
    Matrix ca_new = (*ca) * u_nat;
    std::copy_n(ca_new.data(), static_cast<size_t>(c) * a, r.ptr_ca());
  }
}

// Compute orthogonal orbital update R = exp(unpack(step)) matching CASSecond exactly.
inline Matrix rotfile_exp_matrix(const RotFile& step) {
  std::shared_ptr<const Matrix> a = step.unpack();
  Matrix w(*a * *a);
  VectorB eig(a->ndim());
  w.diagonalize(eig);
  Matrix wc(w);
  Matrix ws(w);
  for (int i = 0; i != a->ndim(); ++i) {
    const double tau = std::sqrt(std::fabs(eig(i)));
    blas::scale_n(std::cos(tau), wc.element_ptr(0, i), wc.ndim());
    blas::scale_n(tau > 1.0e-15 ? std::sin(tau) / tau : 1.0, ws.element_ptr(0, i), ws.ndim());
  }
  return (wc ^ w) + (ws ^ w) * (*a);
}

// Safe trust-region Augmented Hessian subspace solver with:
//   - dynamic configurable trust radius max_step_
//   - safe capacity (never throws when miter reaches max_micro_iter - 1)
//   - exact quadratic model reduction dm = g^T s + 0.5 * s^T H s
class TrustRegionAugHess {
  protected:
    std::vector<std::shared_ptr<const RotFile>> c_;
    std::vector<std::shared_ptr<const RotFile>> sigma_;
    int max_;
    int size_;
    std::shared_ptr<const RotFile> grad_;
    std::shared_ptr<Matrix> mat_;
    VectorB prod_;
    VectorB vec_;
    VectorB eig_;
    double max_step_;
    double last_mu_min_ = 0.0;
    double best_err_ = std::numeric_limits<double>::infinity();
    int best_size_ = 0;
    VectorB best_vec_;
    double best_lambda_ = 1.0;
    double best_dm_ = 0.0;

    double& mat(int i, int j) { return mat_->element(i, j); }
    double mat(int i, int j) const { return mat_->element(i, j); }

    // Exact Moré-Sorensen / RFO trust-region subproblem solver in the Krylov subspace:
    // Finds level shift alpha >= max(0, -mu_min) and step x = U * x_eig solving
    //   (H_sub + alpha I) x = -g_sub,   ||x||_2 <= max_step_,
    // handling negative curvature and exact hard-case saddle points with zero blow-up!
    // Recovers exact RFO parameters: lambda >= 1, epsilon = -alpha / lambda (so -lambda*epsilon == alpha).
    void solve_tr_rfo_(double& lambda_out, double& eps_out, double& step_out) {
      const int m = size_;
      Matrix H(m, m);
      for (int j = 0; j < m; ++j)
        for (int i = 0; i < m; ++i)
          H(i, j) = 0.5 * (mat(i, j) + mat(j, i));

      VectorB mu(m);
      H.diagonalize(mu); // columns of H are orthonormal eigenvectors U; mu ascending

      std::vector<double> gt(m, 0.0);
      double g2 = 0.0;
      for (int k = 0; k < m; ++k) {
        double s = 0.0;
        for (int i = 0; i < m; ++i) s += H(i, k) * prod_(i);
        gt[k] = s;
        g2 += s * s;
      }
      const double gnorm = std::sqrt(g2);
      const double mu_min = mu(0);
      last_mu_min_ = mu_min;
      if (gnorm <= 1.0e-30) {
        if (mu_min < -1.0e-12) {
          // Strict zero-gradient negative-curvature hard case: step along u_0 to trust boundary
          const double delta = max_step_;
          for (int i = 0; i < m; ++i) vec_(i) = delta * H(i, 0);
          lambda_out = 1.0;
          eps_out = mu_min;
          step_out = delta;
          return;
        }
        for (int i = 0; i < m; ++i) vec_(i) = 0.0;
        lambda_out = 1.0;
        eps_out = 0.0;
        step_out = 0.0;
        return;
      }

      const double alpha_min = std::max(0.0, -mu_min);
      const double delta = max_step_;

      // Helper: given alpha > alpha_min, compute ||x(alpha)||_2 and -g^T x(alpha)
      auto eval_alpha = [&](const double alpha, double& xnorm_out, double& mgx_out) {
        double x2 = 0.0;
        double mgx = 0.0;
        for (int k = 0; k < m; ++k) {
          const double d = mu(k) + alpha;
          if (d <= 1.0e-30) {
            if (std::fabs(gt[k]) > 0.0) {
              xnorm_out = 1.0e300;
              mgx_out = 1.0e300;
              return;
            }
            continue;
          }
          const double xk = -gt[k] / d;
          x2 += xk * xk;
          mgx += gt[k] * gt[k] / d;
        }
        xnorm_out = std::sqrt(x2);
        mgx_out = mgx;
      };

      // 1. Check for exact/near hard case at mu_min < 0 (gt near zero on lowest eigenspace)
      const double deg_tol = 1.0e-10 * std::max(1.0, std::fabs(mu(m - 1)));
      double gt_low2 = 0.0;
      for (int k = 0; k < m; ++k) {
        if (mu(k) <= mu_min + deg_tol) gt_low2 += gt[k] * gt[k];
      }
      bool hard_case = false;
      if (mu_min < -1.0e-12 && std::sqrt(gt_low2) <= 1.0e-9 * gnorm) {
        double xperp2 = 0.0;
        for (int k = 0; k < m; ++k) {
          if (mu(k) > mu_min + deg_tol) {
            const double d = mu(k) + alpha_min;
            const double xk = -gt[k] / d;
            xperp2 += xk * xk;
          }
        }
        if (std::sqrt(xperp2) < delta) {
          hard_case = true;
        }
      }

      std::vector<double> xeig(m, 0.0);
      double alpha = 0.0;
      double mgx = 0.0;

      if (hard_case) {
        // Exact saddle-point escape along negative curvature eigenvector u_0
        alpha = alpha_min;
        double xperp2 = 0.0;
        for (int k = 0; k < m; ++k) {
          if (mu(k) > mu_min + deg_tol) {
            const double d = mu(k) + alpha;
            xeig[k] = -gt[k] / d;
            xperp2 += xeig[k] * xeig[k];
            mgx += gt[k] * gt[k] / d;
          }
        }
        const double tau = std::sqrt(std::max(0.0, delta * delta - xperp2));
        xeig[0] = (gt[0] > 0.0) ? -tau : tau;
        mgx += std::fabs(gt[0]) * tau;
      } else {
        // 2. Solve unconstrained RFO (lambda = 1): phi1(alpha) = alpha - sum_k gt_k^2 / (mu_k + alpha) = 0
        double lo = alpha_min;
        double hi = alpha_min + gnorm + 1.0;
        for (int expand = 0; expand < 30; ++expand) {
          double xn = 0.0, mg = 0.0;
          eval_alpha(hi, xn, mg);
          if (hi - mg > 0.0) break;
          hi = alpha_min + 2.0 * (hi - alpha_min) + gnorm;
        }
        for (int it = 0; it < 70; ++it) {
          const double mid = 0.5 * (lo + hi);
          double xn = 0.0, mg = 0.0;
          eval_alpha(mid, xn, mg);
          if (mid - mg < 0.0) lo = mid;
          else hi = mid;
        }
        const double alpha_rfo = 0.5 * (lo + hi);
        double xnorm_rfo = 0.0, mgx_rfo = 0.0;
        eval_alpha(alpha_rfo, xnorm_rfo, mgx_rfo);

        if (xnorm_rfo <= delta) {
          alpha = alpha_rfo;
          mgx = mgx_rfo;
        } else {
          // 3. Enforce trust radius ||x(alpha)||_2 = delta via monotonic bisection on [alpha_rfo, hi_tr]
          double lo_tr = alpha_rfo;
          double hi_tr = std::max(alpha_rfo * 2.0 + 1.0e-12, alpha_min + gnorm / delta);
          for (int expand = 0; expand < 30; ++expand) {
            double xn = 0.0, mg = 0.0;
            eval_alpha(hi_tr, xn, mg);
            if (xn <= delta) break;
            hi_tr = alpha_min + 2.0 * (hi_tr - alpha_min);
          }
          for (int it = 0; it < 70; ++it) {
            const double mid = 0.5 * (lo_tr + hi_tr);
            double xn = 0.0, mg = 0.0;
            eval_alpha(mid, xn, mg);
            if (xn > delta) lo_tr = mid;
            else hi_tr = mid;
          }
          alpha = 0.5 * (lo_tr + hi_tr);
          double xn_final = 0.0;
          eval_alpha(alpha, xn_final, mgx);
        }

        for (int k = 0; k < m; ++k) {
          const double d = mu(k) + alpha;
          xeig[k] = (d > 1.0e-30) ? (-gt[k] / d) : 0.0;
        }
      }

      // Transform back to Krylov basis: vec_ = U * xeig
      double x2 = 0.0;
      for (int i = 0; i < m; ++i) {
        double s = 0.0;
        for (int k = 0; k < m; ++k) s += H(i, k) * xeig[k];
        vec_(i) = s;
        x2 += s * s;
      }
      step_out = std::sqrt(x2);

      // Exact RFO lambda >= 1 and epsilon = -alpha / lambda so -lambda * epsilon == alpha
      if (mgx > 1.0e-30 && alpha > mgx) {
        lambda_out = std::max(1.0, std::sqrt(alpha / mgx));
      } else {
        lambda_out = 1.0;
      }
      eps_out = -alpha / lambda_out;
    }

  public:
    TrustRegionAugHess(const int max_dim, std::shared_ptr<const RotFile> grad, const double max_step = 1.0)
        : max_(max_dim + 4), size_(0), grad_(grad),
          mat_(std::make_shared<Matrix>(max_dim + 5, max_dim + 5)),
          prod_(max_dim + 4), vec_(max_dim + 4), eig_(max_dim + 5),
          max_step_(std::max(1.0e-4, max_step)), best_vec_(max_dim + 4) {
      mat_->zero();
    }

    int size() const { return size_; }
    double last_min_eig() const { return last_mu_min_; }
    bool has_best() const { return best_size_ > 0; }
    double best_err() const { return best_err_; }
    double best_lambda() const { return best_lambda_; }
    double best_dm() const { return best_dm_; }

    void record_best(const double err, const double lambda) {
      if (size_ > 0 && std::isfinite(err) && std::isfinite(lambda) && err < best_err_) {
        best_err_ = err;
        best_size_ = size_;
        for (int i = 0; i < size_; ++i) best_vec_(i) = vec_(i);
        best_lambda_ = lambda;
        best_dm_ = model_reduction();
      }
    }

    std::shared_ptr<RotFile> best_civec() const {
      if (best_size_ <= 0) return civec();
      auto out = c_.front()->clone();
      for (int i = 0; i != best_size_; ++i)
        out->ax_plus_y(best_vec_(i), c_[i]);
      return out;
    }

    void update(std::shared_ptr<const RotFile> c, std::shared_ptr<const RotFile> s) {
      if (size_ + 1 >= max_) throw std::runtime_error("max size reached in TrustRegionAugHess");
      c_.push_back(c);
      sigma_.push_back(s);
      ++size_;
      for (int i = 0; i != size_; ++i) {
        const double val = 0.5 * (s->dot_product(*c_[i]) + c->dot_product(*sigma_[i]));
        mat(size_ - 1, i) = mat(i, size_ - 1) = val;
      }
      prod_(size_ - 1) = grad_->dot_product(*c);
    }

    std::tuple<std::shared_ptr<RotFile>, double, double, double>
    compute_residual(std::shared_ptr<const RotFile> c, std::shared_ptr<const RotFile> s) {
      update(c, s);
      double lambda = 1.0, eps = 0.0, stepsize = 0.0;
      solve_tr_rfo_(lambda, eps, stepsize);
      const double alpha = -lambda * eps; // >= 0

      auto out = std::make_shared<RotFile>(*grad_);
      for (int i = 0; i != size_; ++i) {
        out->ax_plus_y(vec_(i), sigma_[i]);
        out->ax_plus_y(vec_(i) * alpha, c_[i]);
      }
      return std::make_tuple(out, lambda, eps, stepsize);
    }

    double orthog(std::shared_ptr<RotFile>& v) const {
      for (int i = 0; i != size_; ++i)
        v->ax_plus_y(-v->dot_product(*c_[i]), c_[i]);
      const double nrm = v->norm();
      if (nrm > 1.0e-15) v->scale(1.0 / nrm);
      return nrm;
    }

    std::shared_ptr<RotFile> civec() const {
      auto out = c_.front()->clone();
      for (int i = 0; i != size_; ++i)
        out->ax_plus_y(vec_(i), c_[i]);
      return out;
    }

    // Exact quadratic model change: dm = g^T x + 0.5 * x^T H x
    double model_reduction() const {
      double gx = 0.0;
      double xhx = 0.0;
      for (int i = 0; i != size_; ++i) {
        gx += vec_(i) * prod_(i);
        for (int j = 0; j != size_; ++j)
          xhx += vec_(i) * mat(i, j) * vec_(j);
      }
      return gx + 0.5 * xhx;
    }
};

// Basin-safe Eisenstat-Walker adaptive micro-iteration stopping tolerance & budget.
// Never loosens the micro solve on macro 0, during large early steps (grad_rms >= 1e-3),
// or when clamped on the trust-region boundary, preventing multi-state basin jumping
// (e.g. Stilbene SA5) while eliminating wasted micro-iterations inside the converged basin.
struct AdaptiveMicroControl {
  double prev_grad_norm = 0.0;
  bool has_prev = false;

  double compute_tol(const CasOptConfig& cfg, const double grad_norm, const double grad_rms,
                     const double base_thresh_micro, const double base_thresh_microstep,
                     const double stepsize, const double tr_radius = 1.0,
                     const int miter = 10) const {
    const double native_tol = std::max(base_thresh_micro, stepsize * base_thresh_microstep);
    if (!cfg.adaptive_micro) return native_tol;
    // Keep exact tight micro solve during basin selection (macro 0, large gradient,
    // trust-region boundary steps, or first 3 Krylov steps) and in the quadratic endgame.
    if (!has_prev || grad_rms >= 1.0e-3 || grad_rms < 1.0e-4) return native_tol;
    if (stepsize >= 0.85 * tr_radius || miter < 3) return native_tol;
    double eta = cfg.micro_eta_max;
    if (prev_grad_norm > 1.0e-30) {
      eta = 0.25 * std::sqrt(grad_norm / prev_grad_norm);
      eta = std::max(cfg.micro_eta_min, std::min(cfg.micro_eta_max, eta));
    }
    const double adapt_tol = std::min(1.0e-3, eta * grad_norm);
    return std::max(native_tol, adapt_tol);
  }

  int compute_budget(const CasOptConfig& cfg, const double grad_rms,
                     const int max_micro_iter, const bool shrunk_recently) const {
    // Only cap micro budget safely inside the moderate basin (never during macro 0 / basin selection).
    if (!cfg.adaptive_micro || !has_prev || shrunk_recently || grad_rms >= 1.0e-3 || grad_rms < 1.0e-4)
      return max_micro_iter;
    return std::min(max_micro_iter, std::max(cfg.micro_early_budget, 6));
  }

  void record(const double grad_norm) {
    prev_grad_norm = grad_norm;
    has_prev = true;
  }
};

// Kreplin-Knowles-Werner (2020) SO-SCI + Two-Loop L-BFGS state with active natural-orbital
// gauge transport, curvature filtering, descent verification, and monotone rollback.
struct SoSciLbfgsState {
  struct Pair {
    std::shared_ptr<RotFile> s;
    std::shared_ptr<RotFile> y;
    double rho = 0.0;
  };
  std::deque<Pair> history;
  std::shared_ptr<RotFile> last_step;
  std::shared_ptr<RotFile> last_grad;
  std::shared_ptr<Coeff> prev_coeff;
  std::vector<double> prev_energies;
  double prev_energy = 0.0;
  bool has_prev = false;
  double trust_radius = 0.4;
  int consecutive_rejects = 0;

  explicit SoSciLbfgsState(const double init_radius = 0.4) : trust_radius(init_radius) {}

  void clear_history() {
    history.clear();
  }

  void reset_all() {
    history.clear();
    last_step.reset();
    last_grad.reset();
    prev_coeff.reset();
    has_prev = false;
    consecutive_rejects = 0;
  }

  // Transport ALL stored RotFiles into the new post-natural active basis A_new = A_pre * U_nat
  void transport_natorb(const int c, const int a, const int v, const Matrix& u_nat) {
    for (auto& p : history) {
      transport_rotfile_natorb(*p.s, c, a, v, u_nat);
      transport_rotfile_natorb(*p.y, c, a, v, u_nat);
    }
    if (last_step) transport_rotfile_natorb(*last_step, c, a, v, u_nat);
    if (last_grad) transport_rotfile_natorb(*last_grad, c, a, v, u_nat);
  }

  // Push curvature pair (s_{k-1}, y_{k-1} = g_k - g_{k-1}) after an accepted macro step
  void push_pair(const RotFile& grad_k, const int max_mem) {
    if (!has_prev || !last_step || !last_grad) return;
    auto y = grad_k.copy();
    y->ax_plus_y(-1.0, *last_grad);
    const double sy = last_step->dot_product(*y);
    const double sn = last_step->norm();
    const double yn = y->norm();
    if (sy > 1.0e-10 * sn * yn && sn > 1.0e-15) {
      Pair p;
      p.s = last_step->copy();
      p.y = y;
      p.rho = 1.0 / sy;
      history.push_back(std::move(p));
      while (static_cast<int>(history.size()) > max_mem)
        history.pop_front();
    } else if (sy <= 0.0) {
      // Negative curvature along last step: drop oldest pair or clear if severe
      if (!history.empty()) history.pop_front();
    }
  }

  // Two-loop L-BFGS preconditioned by arbitrary positive-definite inner solver:
  //   solve_H0_inv(rhs) must return r = H_0^{-1} rhs with dot(rhs, r) > 0!
  template <typename PrecondFn>
  std::shared_ptr<RotFile> compute_step(const RotFile& grad, PrecondFn&& solve_H0_inv) {
    auto q = grad.copy();
    const int m = static_cast<int>(history.size());
    std::vector<double> alpha(static_cast<size_t>(m), 0.0);

    for (int i = m - 1; i >= 0; --i) {
      alpha[i] = history[i].rho * history[i].s->dot_product(*q);
      q->ax_plus_y(-alpha[i], *history[i].y);
    }

    // Apply SO-SCI (or diagonal/exact) H_0^{-1} preconditioner to q
    std::shared_ptr<RotFile> r = solve_H0_inv(q);

    for (int i = 0; i < m; ++i) {
      const double beta = history[i].rho * history[i].y->dot_product(*r);
      r->ax_plus_y(alpha[i] - beta, *history[i].s);
    }

    // step = -r
    r->scale(-1.0);
    const double gs = grad.dot_product(*r);
    const double gn = grad.norm();
    const double sn = r->norm();
    if (!(gs < -1.0e-12 * gn * sn) || !std::isfinite(sn) || sn == 0.0) {
      // Safeguard: discard stale L-BFGS history and take pure H_0^{-1} descent step
      history.clear();
      r = solve_H0_inv(grad.copy());
      r->scale(-1.0);
    }

    const double step_norm = r->norm();
    if (step_norm > trust_radius && step_norm > 0.0) {
      r->scale(trust_radius / step_norm);
    }
    return r;
  }
};

}  // namespace casopt
}  // namespace bagel

#endif  // CASSCF_OPT_CASOPT_TRUST_REGION_H
