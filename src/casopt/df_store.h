#ifndef CASSCF_OPT_CASOPT_DF_STORE_H
#define CASSCF_OPT_CASOPT_DF_STORE_H

#include <src/casopt/config.h>
#include <src/casopt/denominator.h>
#include <src/df/df.h>
#include <src/util/f77.h>
#include <src/util/parallel/resources.h>
#include <src/util/parallel/thread_budget.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <cstddef>
#include <vector>

namespace bagel {
namespace casopt {

// Geometry-lifetime packed upper-triangle whitened 3-index DF tensor:
//   L_tri(Q, p(mu, nu)) = sum_P M(Q, P) * B_raw(P, mu, nu),   0 <= mu <= nu < n
//   p(mu, nu) = mu + nu * (nu + 1) / 2,  total pairs m = n * (n + 1) / 2.
// Eliminates repeated 237.7 GFLOP apply_J() calls across CASSCF macro/micro steps.
// Allocated on demand inside CASSecond::compute() and freed before CASPT2/grad!
struct PackedWhitenedDF {
  bool ready = false;
  const DFDist* owner_df = nullptr;
  int q = 0;
  int n = 0;
  size_t m = 0;
  std::vector<double> L_tri; // (q x m) col-major

  static size_t packed_bytes(const int q_in, const int n_in) {
    const size_t pairs = static_cast<size_t>(n_in) * static_cast<size_t>(n_in + 1) / 2;
    return static_cast<size_t>(q_in) * pairs * sizeof(double);
  }

  void build(const DFDist& df, const int pair_tile = 2048) {
    owner_df = &df;
    q = static_cast<int>(df.block(0)->asize());
    n = static_cast<int>(df.block(0)->b1size());
    m = static_cast<size_t>(n) * static_cast<size_t>(n + 1) / 2;
    const double* B_raw = df.block(0)->data();
    const double* M_ptr = df.data2()->data();

    L_tri.resize(static_cast<size_t>(q) * m);
    const int max_p = std::max(256, pair_tile);
    std::vector<double> raw_panel(static_cast<size_t>(q) * static_cast<size_t>(max_p));

    size_t p_start = 0;
    int np = 0;
    auto flush = [&]() {
      if (np <= 0) return;
      dgemm_("N", "N", q, np, q,
             1.0, M_ptr, q,
             raw_panel.data(), q,
             0.0, L_tri.data() + static_cast<size_t>(q) * p_start, q);
      p_start += static_cast<size_t>(np);
      np = 0;
    };

    for (int nu = 0; nu < n; ++nu) {
      for (int mu = 0; mu <= nu; ++mu) {
        const double* src = B_raw + static_cast<size_t>(q) * (static_cast<size_t>(mu) + static_cast<size_t>(n) * static_cast<size_t>(nu));
        std::copy_n(src, q, raw_panel.data() + static_cast<size_t>(q) * static_cast<size_t>(np));
        ++np;
        if (np == max_p) flush();
      }
    }
    flush();
    ready = true;
  }

  void release() {
    std::vector<double>().swap(L_tri);
    ready = false;
    owner_df = nullptr;
    q = n = 0;
    m = 0;
  }

  // Exact whitened half-transform:
  //   out_LX(Q, i, nu) = sum_mu L(Q, mu, nu) * X(mu, i)
  // Layout matches BAGEL DFBlock(q, k, n): Q + q * (i + k * nu).
  void half_transform(const double* X, const int ldX, const int k, const int aux_tile,
                      double* out_LX /* q * k * n */) const {
    if (!ready || k <= 0) return;
    const int qt = std::min(q, std::max(16, aux_tile));
    const size_t n2 = static_cast<size_t>(n) * static_cast<size_t>(n);
    std::vector<double> T_tile(static_cast<size_t>(qt) * n2);
    const int nthr = std::min(static_cast<int>(resources__->max_num_threads()), n);

    for (int q0 = 0; q0 < q; q0 += qt) {
      const int dq = std::min(qt, q - q0);
      // 1. Unpack symmetric slice L_tri[q0:q0+dq, p(mu, nu)] -> T_tile(dq, mu, nu)
#ifdef _OPENMP
      #pragma omp parallel for schedule(dynamic, 4) num_threads(nthr) if (nthr > 1 && !omp_in_parallel())
#endif
      for (int nu = 0; nu < n; ++nu) {
        const size_t base_p = static_cast<size_t>(nu) * static_cast<size_t>(nu + 1) / 2;
        for (int mu = 0; mu <= nu; ++mu) {
          const double* src = L_tri.data() + static_cast<size_t>(q) * (base_p + static_cast<size_t>(mu)) + q0;
          double* d1 = T_tile.data() + static_cast<size_t>(dq) * (static_cast<size_t>(mu) + static_cast<size_t>(n) * static_cast<size_t>(nu));
          std::copy_n(src, dq, d1);
          if (mu != nu) {
            double* d2 = T_tile.data() + static_cast<size_t>(dq) * (static_cast<size_t>(nu) + static_cast<size_t>(n) * static_cast<size_t>(mu));
            std::copy_n(src, dq, d2);
          }
        }
      }

      // 2. Contract T_tile(:, :, nu) [dq x n] * X [n x k] -> tmp [dq x k], scatter to out_LX
#ifdef _OPENMP
      #pragma omp parallel num_threads(nthr) if (nthr > 1 && !omp_in_parallel())
#endif
      {
        LocalMKLSerialGuard guard(nthr > 1);
        std::vector<double> tmp_out(static_cast<size_t>(dq) * static_cast<size_t>(k));
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int nu = 0; nu < n; ++nu) {
          const double* T_nu = T_tile.data() + static_cast<size_t>(dq) * static_cast<size_t>(n) * static_cast<size_t>(nu);
          dgemm_("N", "N", dq, k, n, 1.0, T_nu, dq, X, ldX, 0.0, tmp_out.data(), dq);
          for (int i = 0; i < k; ++i) {
            double* dst = out_LX + q0 + static_cast<size_t>(q) * (static_cast<size_t>(i) + static_cast<size_t>(k) * static_cast<size_t>(nu));
            std::copy_n(tmp_out.data() + static_cast<size_t>(dq) * static_cast<size_t>(i), dq, dst);
          }
        }
      }
    }
  }

  // Exact batched source contraction from whitened W_white(q, nw):
  //   S_all[j](mu, nu) = sum_Q L_tri(Q, p(mu, nu)) * W_white(Q, j)
  void contract_sources_white(const double* W_white, const int nw, const int pair_tile,
                              double* S_out_all /* nw * n * n */) const {
    if (!ready || nw <= 0) return;
    const size_t n2 = static_cast<size_t>(n) * static_cast<size_t>(n);
    const int max_p = std::max(256, pair_tile);
    std::vector<double> tile_S(static_cast<size_t>(max_p) * static_cast<size_t>(nw));
    std::vector<int> pair_mu(static_cast<size_t>(max_p));
    std::vector<int> pair_nu(static_cast<size_t>(max_p));

    size_t p_start = 0;
    int np = 0;
    auto flush = [&]() {
      if (np <= 0) return;
      dgemm_("T", "N", np, nw, q,
             1.0, L_tri.data() + static_cast<size_t>(q) * p_start, q,
             W_white, q,
             0.0, tile_S.data(), np);
      const int nt_sc = std::min(static_cast<int>(resources__->max_num_threads()), nw);
#ifdef _OPENMP
      #pragma omp parallel for schedule(static) num_threads(nt_sc) if (nt_sc > 1 && !omp_in_parallel())
#endif
      for (int j = 0; j < nw; ++j) {
        double* Sj = S_out_all + static_cast<size_t>(j) * n2;
        const double* col = tile_S.data() + static_cast<size_t>(j) * static_cast<size_t>(np);
        for (int p = 0; p < np; ++p) {
          const int mu = pair_mu[p];
          const int nu = pair_nu[p];
          const double v = col[p];
          Sj[mu + static_cast<size_t>(n) * nu] = v;
          Sj[nu + static_cast<size_t>(n) * mu] = v;
        }
      }
      p_start += static_cast<size_t>(np);
      np = 0;
    };

    for (int nu = 0; nu < n; ++nu) {
      for (int mu = 0; mu <= nu; ++mu) {
        pair_mu[np] = mu;
        pair_nu[np] = nu;
        ++np;
        if (np == max_p) flush();
      }
    }
    flush();
  }
};

// Direct 1-rank raw AO half-transform (zero DFBlock/BTAS overhead, zero apply_J!):
//   out_RX(Q, i, nu) = sum_mu B_raw(Q, mu, nu) * X(mu, i)
// Respects nested thread budgets via thread_budget::worker_threads() and outputs
// contiguous (q * k) x n column-major layout directly consumable by giant BLAS-3 DGEMMs.
inline void raw_half_transform_direct(
    const double* B_raw, const int q, const int n,
    const double* X, const int ldX, const int k,
    double* out_RX /* q * k * n */) {
  if (k <= 0) return;
  const int wt = ::bagel::thread_budget::worker_threads();
  const int nthr = std::min(wt, std::max(1, n));
#ifdef _OPENMP
  #pragma omp parallel num_threads(nthr) if (nthr > 1 && !omp_in_parallel())
#endif
  {
    LocalMKLSerialGuard guard(nthr > 1);
#ifdef _OPENMP
    #pragma omp for schedule(static)
#endif
    for (int nu = 0; nu < n; ++nu) {
      const double* B_nu = B_raw + static_cast<size_t>(q) * static_cast<size_t>(n) * static_cast<size_t>(nu);
      double* out_nu = out_RX + static_cast<size_t>(q) * static_cast<size_t>(k) * static_cast<size_t>(nu);
      dgemm_("N", "N", q, k, n, 1.0, B_nu, q, X, ldX, 0.0, out_nu, q);
    }
  }
}

}  // namespace casopt
}  // namespace bagel

#endif  // CASSCF_OPT_CASOPT_DF_STORE_H
