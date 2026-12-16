// Exact active-orbital orthogonal transport of CI determinant vectors:
//   C' = (wedge^{n_alpha} U)^T C (wedge^{n_beta} U)  for A_new = A_old * U
// via exact Givens QR factorization G_m ... G_1 U = D  =>  U^T = D G_m ... G_1.
#pragma once

#include <src/ci/fci/dvec.h>
#include <src/util/math/matrix.h>
#include <src/util/parallel/thread_budget.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace bagel {
namespace native_csf {

inline bool rotate_dvec_active(Dvec& dvec, const Matrix& u_mat) {
  const auto det = dvec.det();
  if (!det) return false;
  const int n = det->norb();
  if (n <= 0 || dvec.ij() == 0) return true;
  if (static_cast<int>(u_mat.ndim()) != n || static_cast<int>(u_mat.mdim()) != n) return false;

  // Verify orthogonality of U and fast-path near-identity matrices.
  double max_id_err = 0.0;
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      const double uij = u_mat(i, j);
      if (!std::isfinite(uij)) return false;
      const double d = std::abs(uij - (i == j ? 1.0 : 0.0));
      if (d > max_id_err) max_id_err = d;
    }
  }
  if (max_id_err <= 1.0e-15) return true;

  double max_orth_err = 0.0;
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i <= j; ++i) {
      double dot = 0.0;
      for (int k = 0; k < n; ++k) dot += u_mat(k, i) * u_mat(k, j);
      const double err = std::abs(dot - (i == j ? 1.0 : 0.0));
      if (err > max_orth_err) max_orth_err = err;
    }
  }
  if (!std::isfinite(max_orth_err) || max_orth_err > 1.0e-8) return false;

  // Factor G_m ... G_1 * U = D (diagonal +/-1), hence U^T = D * G_m ... G_1.
  // Each Givens G_{pq}(c, s) acts on rows (p, q) with 0 <= p < q < n:
  //   row p <-  c * row p + s * row q
  //   row q <- -s * row p + c * row q
  struct Givens {
    int p;
    int q;
    double c;
    double s;
  };
  Matrix r_mat(u_mat);
  std::vector<Givens> rotations;
  rotations.reserve(static_cast<size_t>(n) * static_cast<size_t>(n - 1) / 2);
  for (int p = 0; p < n - 1; ++p) {
    for (int q = n - 1; q > p; --q) {
      const double a = r_mat(p, p);
      const double b = r_mat(q, p);
      if (std::abs(b) <= 1.0e-15) {
        r_mat(q, p) = 0.0;
        continue;
      }
      const double r = std::hypot(a, b);
      const double c = a / r;
      const double s = b / r;
      for (int col = p; col < n; ++col) {
        const double rp = r_mat(p, col);
        const double rq = r_mat(q, col);
        r_mat(p, col) =  c * rp + s * rq;
        r_mat(q, col) = -s * rp + c * rq;
      }
      r_mat(q, p) = 0.0;
      rotations.push_back(Givens{p, q, c, s});
    }
  }

  std::vector<uint8_t> diag_neg(static_cast<size_t>(n), 0);
  bool any_neg = false;
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      if (i == j) {
        if (std::abs(std::abs(r_mat(i, i)) - 1.0) > 1.0e-8) return false;
        if (r_mat(i, i) < 0.0) {
          diag_neg[static_cast<size_t>(i)] = 1;
          any_neg = true;
        }
      } else if (std::abs(r_mat(i, j)) > 1.0e-8) {
        return false;
      }
    }
  }

  const size_t lena = det->lena();
  const size_t lenb = det->lenb();
  std::vector<uint8_t> alpha_flip;
  std::vector<uint8_t> beta_flip;
  if (any_neg) {
    alpha_flip.assign(lena, 0);
    for (size_t ia = 0; ia < lena; ++ia) {
      const auto& bits = det->string_bits_a(ia);
      uint8_t parity = 0;
      for (int orb = 0; orb < n; ++orb) {
        if (diag_neg[static_cast<size_t>(orb)] && bits[orb]) parity ^= 1u;
      }
      alpha_flip[ia] = parity;
    }
    beta_flip.assign(lenb, 0);
    for (size_t ib = 0; ib < lenb; ++ib) {
      const auto& bits = det->string_bits_b(ib);
      uint8_t parity = 0;
      for (int orb = 0; orb < n; ++orb) {
        if (diag_neg[static_cast<size_t>(orb)] && bits[orb]) parity ^= 1u;
      }
      beta_flip[ib] = parity;
    }
  }

  const size_t nstates = dvec.ij();
  const int wt = ::bagel::thread_budget::worker_threads();
  const bool use_omp = (wt > 1) && (nstates > 1) && (lena * lenb >= 256);

#ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(wt) if (use_omp)
#endif
  for (size_t st = 0; st < nstates; ++st) {
    double* data = dvec.data(st)->data();

    // 1. Apply wedge^{n_alpha}(D G_m ... G_1) along alpha (columns of lenb x lena matrix).
    for (size_t rg = 0; rg < rotations.size(); ++rg) {
      const auto& g = rotations[rg];
      const auto& pairs = det->phia(g.p, g.q);
      const double cc = g.c;
      const double gs = g.s;
      for (size_t ip = 0; ip < pairs.size(); ++ip) {
        const auto& it = pairs[ip];
        double* col_i = data + it.source * lenb;
        double* col_j = data + it.target * lenb;
        const double ss = static_cast<double>(it.sign) * gs;
        for (size_t ib = 0; ib < lenb; ++ib) {
          const double vi = col_i[ib];
          const double vj = col_j[ib];
          col_i[ib] =  cc * vi + ss * vj;
          col_j[ib] = -ss * vi + cc * vj;
        }
      }
    }
    if (any_neg) {
      for (size_t ia = 0; ia < lena; ++ia) {
        if (!alpha_flip[ia]) continue;
        double* col = data + ia * lenb;
        for (size_t ib = 0; ib < lenb; ++ib) col[ib] = -col[ib];
      }
    }

    // 2. Apply wedge^{n_beta}(D G_m ... G_1) along beta (rows of lenb x lena matrix).
    for (size_t rg = 0; rg < rotations.size(); ++rg) {
      const auto& g = rotations[rg];
      const auto& pairs = det->phib(g.p, g.q);
      if (pairs.empty()) continue;
      const double cc = g.c;
      const double gs = g.s;
      for (size_t ia = 0; ia < lena; ++ia) {
        double* col = data + ia * lenb;
        for (size_t ip = 0; ip < pairs.size(); ++ip) {
          const auto& it = pairs[ip];
          const double vi = col[it.source];
          const double vj = col[it.target];
          const double ss = static_cast<double>(it.sign) * gs;
          col[it.source] =  cc * vi + ss * vj;
          col[it.target] = -ss * vi + cc * vj;
        }
      }
    }
    if (any_neg) {
      for (size_t ia = 0; ia < lena; ++ia) {
        double* col = data + ia * lenb;
        for (size_t ib = 0; ib < lenb; ++ib) {
          if (beta_flip[ib]) col[ib] = -col[ib];
        }
      }
    }
  }

  return true;
}

}  // namespace native_csf
}  // namespace bagel
