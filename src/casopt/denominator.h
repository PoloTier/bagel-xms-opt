#ifndef CASSCF_OPT_CASOPT_DENOMINATOR_H
#define CASSCF_OPT_CASOPT_DENOMINATOR_H

#include <src/casopt/config.h>
#include <src/casopt/profile.h>
#include <src/df/ao_panels.h>
#include <src/df/df.h>
#include <src/multi/casscf/rotfile.h>
#include <src/util/f77.h>
#include <src/util/math/matrix.h>
#include <src/util/parallel/mpi_interface.h>
#include <src/util/parallel/resources.h>
#include <src/wfn/geometry.h>
#include <src/wfn/rdm.h>

#ifdef HAVE_MKL_H
#include "mkl_service.h"
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

namespace bagel {
namespace casopt {

struct LocalMKLSerialGuard {
  bool active;
  int prev;
  explicit LocalMKLSerialGuard(bool en) : active(en), prev(0) {
#ifdef HAVE_MKL_H
    if (active) prev = mkl_set_num_threads_local(1);
#endif
  }
  ~LocalMKLSerialGuard() {
#ifdef HAVE_MKL_H
    if (active) mkl_set_num_threads_local(prev);
#endif
  }
};

// Cheap Fock-diagonal preconditioner (preserves exact converged CASSCF objective;
// alters only preconditioner directions when explicitly selected via JSON).
inline std::shared_ptr<RotFile> compute_denom_fock_diagonal(
    const int nclosed, const int nact, const int nvirt,
    const std::shared_ptr<const Matrix>& cfock,
    const std::shared_ptr<const Matrix>& afock,
    const std::shared_ptr<const RDM<1>>& rdm1_av) {
  auto denom = std::make_shared<RotFile>(nclosed, nact, nvirt);
  const int nocc = nclosed + nact;
  Matrix rdm1(nact, nact);
  std::copy_n(rdm1_av->data(), nact * nact, rdm1.data());
  const Matrix fcd = *cfock->get_submatrix(nclosed, nclosed, nact, nact) * rdm1;
  const Matrix fock = *cfock + *afock;
  for (int i = 0; i != nact; ++i)
    for (int j = 0; j != nclosed; ++j)
      denom->ele_ca(j, i) += 4.0 * fock(i + nclosed, i + nclosed) - 4.0 * fock(j, j)
                           - 2.0 * fcd(i, i) + 2.0 * (*cfock)(j, j) * rdm1(i, i);
  for (int i = 0; i != nclosed; ++i)
    for (int j = 0; j != nvirt; ++j)
      denom->ele_vc(j, i) += 4.0 * fock(j + nocc, j + nocc) - 4.0 * fock(i, i);
  for (int i = 0; i != nact; ++i)
    for (int j = 0; j != nvirt; ++j)
      denom->ele_va(j, i) += 2.0 * (*cfock)(j + nocc, j + nocc) * rdm1(i, i) - 2.0 * fcd(i, i);
  return denom;
}

// Batched packed-triangle contraction of raw AO DF B(q, n, n) with source columns W_raw(q, nw):
//   S_all[j](mu, nu) = sum_Q B(Q, mu, nu) * W_raw(Q, j)   (symmetric n x n for j in [0, nw))
// Streams ONLY the upper triangle mu <= nu of B once per W chunk (193x less DRAM traffic than 97 GEMVs!).
inline void contract_raw_df_sources_batched(
    const double* B_raw, const int q, const int n,
    const double* W_raw, const int nw, const int pair_tile,
    double* S_out_all /* nw * n * n */) {
  if (nw <= 0) return;
  const size_t n2 = static_cast<size_t>(n) * static_cast<size_t>(n);
  const int max_pairs = std::max(256, pair_tile);
  std::vector<double> tile_B(static_cast<size_t>(q) * static_cast<size_t>(max_pairs));
  std::vector<double> tile_S(static_cast<size_t>(max_pairs) * static_cast<size_t>(nw));
  std::vector<int> pair_mu(static_cast<size_t>(max_pairs));
  std::vector<int> pair_nu(static_cast<size_t>(max_pairs));

  auto flush_tile = [&](int np) {
    if (np <= 0) return;
    dgemm_("T", "N", np, nw, q, 1.0, tile_B.data(), q, W_raw, q, 0.0, tile_S.data(), np);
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
        const double val = col[p];
        Sj[mu + static_cast<size_t>(n) * nu] = val;
        Sj[nu + static_cast<size_t>(n) * mu] = val;
      }
    }
  };

  int np = 0;
  for (int nu = 0; nu < n; ++nu) {
    for (int mu = 0; mu <= nu; ++mu) {
      const double* src = B_raw + static_cast<size_t>(q) * (static_cast<size_t>(mu) + static_cast<size_t>(n) * static_cast<size_t>(nu));
      std::copy_n(src, q, tile_B.data() + static_cast<size_t>(q) * static_cast<size_t>(np));
      pair_mu[np] = mu;
      pair_nu[np] = nu;
      ++np;
      if (np == max_pairs) {
        flush_tile(np);
        np = 0;
      }
    }
  }
  flush_tile(np);
}

// Compute diag(X^T * S * X) where S is symmetric (n x n) and X is (n x k), col-major,
// using only ONE GEMM T = S * X followed by column dot products (2x faster than X^T * S * X).
inline void symmetric_mo_diagonal(
    const double* S, const int n,
    const double* X, const int ldx, const int k,
    double* tmp_SX /* n * k */, double* diag_out /* k */) {
  if (k <= 0) return;
  dgemm_("N", "N", n, k, n, 1.0, S, n, X, ldx, 0.0, tmp_SX, n);
  for (int i = 0; i < k; ++i) {
    diag_out[i] = ddot_(n, X + static_cast<size_t>(i) * ldx, 1, tmp_SX + static_cast<size_t>(i) * n, 1);
  }
}

// Exact batched orbital denominator matching native CASSecond::compute_denom() to machine precision,
// while eliminating:
//   - all (nclosed + 2*nact) BLAS-2 dgemv passes over raw AO DF
//   - redundant half = half_1j->apply_J() (237.7 GF on TPE!)
//   - redundant halfa = mo2e_1ext->apply_JJ() (33.6 + 10.5 GF!)
//   - full (nclosed x nclosed) second transform for diagonal w^c_i
//   - full (q x nclosed x nvirt) 440 MB allocation for +12 * vvc
// Also optionally populates whitened L_A (q x a x n), L_AA (q x a x a), L_AA_G (q x a x a),
// and precomputed S_Qpp (n x n x a x a) for Milestone 2 cached Q''!
inline std::shared_ptr<RotFile> compute_denom_exact_batched(
    const std::shared_ptr<const Geometry>& geom,
    const std::shared_ptr<const Matrix>& coeff,
    const int nclosed, const int nact, const int nvirt,
    const std::shared_ptr<const DFHalfDist>& half_1j,     // once metric-applied L_C (may be null if nclosed==0)
    const std::shared_ptr<const DFHalfDist>& half_a_1j,   // once metric-applied L_A (may be null if LA_override != nullptr)
    const std::shared_ptr<const Matrix>& cfock,
    const std::shared_ptr<const Matrix>& afock,
    const std::shared_ptr<const RDM<1>>& rdm1_av,
    const std::shared_ptr<const RDM<2>>& rdm2_av,
    const CasOptConfig& cfg,
    CasMacroProfile* prof = nullptr,
    std::vector<double>* out_S_Qpp = nullptr /* optional n*n*a*a for cached Q'' */,
    const double* LA_override = nullptr,
    const double* L_tri_packed = nullptr /* optional prewhitened upper-triangle (q x m) */,
    std::vector<double>* out_diag_iivv = nullptr /* optional nvirt*nclosed (ii|vv) for SO-SCI */) {

  const double t0 = prof ? now_sec() : 0.0;
  auto denom = compute_denom_fock_diagonal(nclosed, nact, nvirt, cfock, afock, rdm1_av);
  const int nocc = nclosed + nact;
  const int nao = coeff->ndim();
  const int ldC = coeff->ndim();
  const double* C_ptr = nclosed ? coeff->element_ptr(0, 0) : nullptr;
  const double* A_ptr = coeff->element_ptr(0, nclosed);
  const double* V_ptr = coeff->element_ptr(0, nocc);

  const auto df = geom->df();
  const auto* panel_df = dynamic_cast<const xms_memory::PanelDF*>(df.get());
  const int q = static_cast<int>(df->naux());
  const double* B_raw = panel_df ? nullptr : df->block(0)->data();
  const double* M_ptr = df->data2()->data();

  Matrix rdm1(nact, nact);
  std::copy_n(rdm1_av->data(), nact * nact, rdm1.data());

  // ---------------------------------------------------------------------------
  // 1. Closed-virtual exchange diagonal: +12 * sum_Q L_{Q, i, v}^2 (tiled over v)
  // ---------------------------------------------------------------------------
  const double t_vc0 = prof ? now_sec() : 0.0;
  if (nclosed > 0) {
    const double* LC_ptr = half_1j->block(0)->data(); // (q, nclosed, nao)
    const size_t qc = static_cast<size_t>(q) * static_cast<size_t>(nclosed);
    const int bv = std::min(nvirt, std::max(16, static_cast<int>((64ULL * 1024ULL * 1024ULL) / std::max<size_t>(1, qc * sizeof(double)))));
    std::vector<double> tile(qc * static_cast<size_t>(bv));
    for (int v0 = 0; v0 < nvirt; v0 += bv) {
      const int cur = std::min(bv, nvirt - v0);
      dgemm_("N", "N", static_cast<int>(qc), cur, nao,
             1.0, LC_ptr, static_cast<int>(qc),
             V_ptr + static_cast<size_t>(v0) * ldC, ldC,
             0.0, tile.data(), static_cast<int>(qc));
      const int nt_vc = std::min(static_cast<int>(resources__->max_num_threads()), cur);
#ifdef _OPENMP
      #pragma omp parallel num_threads(nt_vc) if (nt_vc > 1 && !omp_in_parallel() && cur * nclosed >= 64)
#endif
      {
        LocalMKLSerialGuard guard(nt_vc > 1);
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int dv = 0; dv < cur; ++dv) {
          const double* col = tile.data() + static_cast<size_t>(dv) * qc;
          for (int i = 0; i < nclosed; ++i) {
            const double* qi = col + static_cast<size_t>(i) * q;
            denom->ele_vc(v0 + dv, i) += 12.0 * ddot_(q, qi, 1, qi, 1);
          }
        }
      }
    }
  }
  const double t_vc1 = prof ? now_sec() : 0.0;
  if (prof) prof->denom_vc += t_vc1 - t_vc0;

  // ---------------------------------------------------------------------------
  // 2. Active-space exact intermediates using ONLY whitened L_A (zero apply_JJ!)
  // ---------------------------------------------------------------------------
  const double t_act0 = prof ? now_sec() : 0.0;
  const double* LA_ptr = LA_override ? LA_override : half_a_1j->block(0)->data(); // (q, nact, nao)
  const size_t qa = static_cast<size_t>(q) * static_cast<size_t>(nact);
  const int na2 = nact * nact;

  // L_AA(q, t, u) = sum_mu L_A(q, t, mu) * A(mu, u)
  std::vector<double> L_AA(static_cast<size_t>(q) * static_cast<size_t>(na2));
  dgemm_("N", "N", static_cast<int>(qa), nact, nao,
         1.0, LA_ptr, static_cast<int>(qa), A_ptr, ldC,
         0.0, L_AA.data(), static_cast<int>(qa));

  // L_AA_G(q, t, u) = sum_{kl} L_AA(q, k, l) * rdm2_av(k, l, t, u)
  std::vector<double> L_AA_G(static_cast<size_t>(q) * static_cast<size_t>(na2));
  dgemm_("N", "N", q, na2, na2,
         1.0, L_AA.data(), q, rdm2_av->data(), na2,
         0.0, L_AA_G.data(), q);

  // Active 4-index e2 = -2 * sum_{klm} (kl|mt) * rdm2(k,l,m,t)
  // Note: (M^2 B_AA)^T B_AA == L_AA^T * L_AA!
  {
    std::vector<double> mo2e(static_cast<size_t>(na2) * static_cast<size_t>(na2));
    dgemm_("T", "N", na2, na2, q,
           1.0, L_AA.data(), q, L_AA.data(), q,
           0.0, mo2e.data(), na2);
    for (int i = 0; i != nact; ++i) {
      const double e2 = -2.0 * ddot_(nact * na2,
                                     mo2e.data() + static_cast<size_t>(i * nact) * na2, 1,
                                     rdm2_av->element_ptr(0, 0, 0, i), 1);
      for (int j = 0; j != nvirt; ++j)
        denom->ele_va(j, i) += e2;
      for (int j = 0; j != nclosed; ++j)
        denom->ele_ca(j, i) += e2;
    }
  }

  // rdmk(k + nact*j, i) = rdm2(k, i, j, i) + rdm2(k, i, i, j)
  Matrix rdmk(na2, nact);
  for (int i = 0; i != nact; ++i)
    for (int j = 0; j != nact; ++j)
      for (int k = 0; k != nact; ++k)
        rdmk(k + nact * j, i) = rdm2_av->element(k, i, j, i) + rdm2_av->element(k, i, i, j);

  // vav = L_A * V  (q x a x nvirt) -> Gram (na2 x nvirt) -> +2.0 * (rdmk^T * Gram)^T to va
  {
    std::vector<double> L_AV(qa * static_cast<size_t>(nvirt));
    dgemm_("N", "N", static_cast<int>(qa), nvirt, nao,
           1.0, LA_ptr, static_cast<int>(qa), V_ptr, ldC,
           0.0, L_AV.data(), static_cast<int>(qa));
    Matrix g_av(na2, nvirt);
    const int nt_av = std::min(static_cast<int>(resources__->max_num_threads()), std::max(1, nvirt));
#ifdef _OPENMP
    #pragma omp parallel num_threads(nt_av) if (nt_av > 1 && !omp_in_parallel() && nvirt >= 8)
#endif
    {
      LocalMKLSerialGuard guard(nt_av > 1);
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (int v = 0; v < nvirt; ++v) {
        const double* slice = L_AV.data() + static_cast<size_t>(v) * qa;
        dgemm_("T", "N", nact, nact, q, 1.0, slice, q, slice, q, 0.0, g_av.element_ptr(0, v), nact);
      }
    }
    // (rdmk^T * g_av)^T is (nvirt x nact)
    Matrix tmp_va(nvirt, nact);
    dgemm_("T", "N", nvirt, nact, na2, 2.0, g_av.data(), na2, rdmk.data(), na2, 0.0, tmp_va.data(), nvirt);
    denom->ax_plus_y_va(1.0, tmp_va);
  }

  // vac = L_A * C  (q x a x nclosed) -> mcaa (nclosed x na2) -> ca terms
  if (nclosed > 0) {
    std::vector<double> L_AC(qa * static_cast<size_t>(nclosed));
    dgemm_("N", "N", static_cast<int>(qa), nclosed, nao,
           1.0, LA_ptr, static_cast<int>(qa), C_ptr, ldC,
           0.0, L_AC.data(), static_cast<int>(qa));
    Matrix mcaa(nclosed, na2);
    const int nt_ac = std::min(static_cast<int>(resources__->max_num_threads()), std::max(1, nclosed));
#ifdef _OPENMP
    #pragma omp parallel num_threads(nt_ac) if (nt_ac > 1 && !omp_in_parallel() && nclosed >= 4)
#endif
    {
      LocalMKLSerialGuard guard(nt_ac > 1);
      std::vector<double> gram_i(static_cast<size_t>(na2));
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (int i = 0; i < nclosed; ++i) {
        const double* slice = L_AC.data() + static_cast<size_t>(i) * qa;
        dgemm_("T", "N", nact, nact, q, 1.0, slice, q, slice, q, 0.0, gram_i.data(), nact);
        for (int p = 0; p < na2; ++p)
          mcaa(i, p) = gram_i[p];
      }
    }
    denom->ax_plus_y_ca(2.0, mcaa * rdmk);
    Matrix mcaad(mcaa);
    dgemm_("N", "N", nclosed * nact, nact, nact, -1.0, mcaa.data(), nclosed * nact, rdm1.data(), nact, 1.0, mcaad.data(), nclosed * nact);
    for (int i = 0; i != nact; ++i)
      blas::ax_plus_y_n(12.0, mcaad.element_ptr(0, i + nact * i), nclosed, denom->ptr_ca() + i * nclosed);
  }
  const double t_act1 = prof ? now_sec() : 0.0;
  if (prof) prof->denom_active += t_act1 - t_act0;

  // ---------------------------------------------------------------------------
  // 3. Batched exact source contraction B_tri^T * (M * W_white)
  //    Columns of W_white:
  //      [0 .. c-1]              : w^c_i = (L_CC)_{:, i, i}
  //      [c .. c+a-1]            : w^Gamma_t = (L_AA_G)_{:, t, t}  (or ALL a^2 if out_S_Qpp requested!)
  //      [c+a .. c+2a-1] (c>0)   : w^gamma_t = (gamma^T L_AA - L_AA)_{:, t, t}
  // ---------------------------------------------------------------------------
  const double t_src0 = prof ? now_sec() : 0.0;
  const int n_gamma_cols = out_S_Qpp ? na2 : nact;
  const int n_rdm1_cols = (nclosed > 0) ? nact : 0;
  const int nw = nclosed + n_gamma_cols + n_rdm1_cols;
  std::vector<double> W_white(static_cast<size_t>(q) * static_cast<size_t>(nw), 0.0);

  // Fill w^c_i = sum_mu L_C(Q, i, mu) * C(mu, i)
  if (nclosed > 0) {
    const double* LC_ptr = half_1j->block(0)->data();
    const size_t qc = static_cast<size_t>(q) * static_cast<size_t>(nclosed);
    const int nthr = std::min(static_cast<int>(resources__->max_num_threads()), nclosed);
#ifdef _OPENMP
    #pragma omp parallel num_threads(nthr) if (nthr > 1 && !omp_in_parallel())
#endif
    {
      LocalMKLSerialGuard guard(nthr > 1);
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (int i = 0; i < nclosed; ++i) {
        double* dst = W_white.data() + static_cast<size_t>(i) * q;
        for (int mu = 0; mu < nao; ++mu) {
          const double cmi = C_ptr[mu + static_cast<size_t>(i) * ldC];
          if (cmi != 0.0) {
            const double* src = LC_ptr + static_cast<size_t>(i) * q + static_cast<size_t>(mu) * qc;
            daxpy_(q, cmi, src, 1, dst, 1);
          }
        }
      }
    }
  }

  // Fill w^Gamma columns
  if (out_S_Qpp) {
    std::copy_n(L_AA_G.data(), static_cast<size_t>(q) * static_cast<size_t>(na2),
                W_white.data() + static_cast<size_t>(nclosed) * q);
  } else {
    for (int t = 0; t < nact; ++t) {
      std::copy_n(L_AA_G.data() + static_cast<size_t>(t + nact * t) * q, q,
                  W_white.data() + static_cast<size_t>(nclosed + t) * q);
    }
  }

  // Fill w^gamma_t = sum_k L_AA(Q, k, t) * rdm1(k, t) - L_AA(Q, t, t)
  if (nclosed > 0) {
    for (int t = 0; t < nact; ++t) {
      double* dst = W_white.data() + static_cast<size_t>(nclosed + n_gamma_cols + t) * q;
      for (int k = 0; k < nact; ++k) {
        const double coef = rdm1(k, t) - ((k == t) ? 1.0 : 0.0);
        if (coef != 0.0) {
          const double* src = L_AA.data() + static_cast<size_t>(k + nact * t) * q;
          daxpy_(q, coef, src, 1, dst, 1);
        }
      }
    }
  }

  // Apply auxiliary metric M once to all nw columns ONLY if not using prewhitened L_tri!
  std::vector<double> W_raw;
  const bool use_q_cache = panel_df && panel_df->has_q_cache();
  if (!L_tri_packed && !use_q_cache) {
    W_raw.resize(static_cast<size_t>(q) * static_cast<size_t>(nw));
    dgemm_("N", "N", q, nw, q, 1.0, M_ptr, q, W_white.data(), q, 0.0, W_raw.data(), q);
  }

  // Chunk over W columns to keep temporary S_chunk <= 256 MiB
  const size_t n2 = static_cast<size_t>(nao) * static_cast<size_t>(nao);
  const size_t mat_bytes = n2 * sizeof(double);
  const int bw = std::min(nw, std::max(1, static_cast<int>((256ULL * 1024ULL * 1024ULL) / std::max<size_t>(1, mat_bytes))));
  std::vector<double> S_chunk(static_cast<size_t>(bw) * n2);
  if (out_S_Qpp) out_S_Qpp->resize(n2 * static_cast<size_t>(na2));
  if (out_diag_iivv) out_diag_iivv->assign(static_cast<size_t>(nvirt) * static_cast<size_t>(nclosed), 0.0);

  const int nthr_proj = std::min(static_cast<int>(resources__->max_num_threads()), bw);
  for (int w0 = 0; w0 < nw; w0 += bw) {
    const int cur = std::min(bw, nw - w0);
    if (L_tri_packed) {
      // Direct contiguous DGEMM over packed prewhitened L_tri(q, m) without any tile_B copy!
      const int max_p = std::max(256, cfg.df_pair_tile);
      std::vector<double> tile_S(static_cast<size_t>(max_p) * static_cast<size_t>(cur));
      std::vector<int> pair_mu(static_cast<size_t>(max_p));
      std::vector<int> pair_nu(static_cast<size_t>(max_p));
      const double* W_cur = W_white.data() + static_cast<size_t>(w0) * q;
      size_t p_start = 0;
      int np = 0;
      auto flush_p = [&]() {
        if (np <= 0) return;
        dgemm_("T", "N", np, cur, q,
               1.0, L_tri_packed + static_cast<size_t>(q) * p_start, q,
               W_cur, q, 0.0, tile_S.data(), np);
        const int nt_sc = std::min(static_cast<int>(resources__->max_num_threads()), cur);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(nt_sc) if (nt_sc > 1 && !omp_in_parallel())
#endif
        for (int j = 0; j < cur; ++j) {
          double* Sj = S_chunk.data() + static_cast<size_t>(j) * n2;
          const double* col = tile_S.data() + static_cast<size_t>(j) * static_cast<size_t>(np);
          for (int p = 0; p < np; ++p) {
            const int mu = pair_mu[p];
            const int nu = pair_nu[p];
            const double val = col[p];
            Sj[mu + static_cast<size_t>(nao) * nu] = val;
            Sj[nu + static_cast<size_t>(nao) * mu] = val;
          }
        }
        p_start += static_cast<size_t>(np);
        np = 0;
      };
      for (int nu = 0; nu < nao; ++nu) {
        for (int mu = 0; mu <= nu; ++mu) {
          pair_mu[np] = mu;
          pair_nu[np] = nu;
          ++np;
          if (np == max_p) flush_p();
        }
      }
      flush_p();
    } else if (use_q_cache) {
      panel_df->contract_q_sources(W_white.data() + static_cast<size_t>(w0)*q, cur, S_chunk.data());
    } else if (panel_df) {
      panel_df->coulomb_batch(W_raw.data() + static_cast<size_t>(w0) * q, static_cast<size_t>(cur), S_chunk.data());
    } else {
      contract_raw_df_sources_batched(B_raw, q, nao, W_raw.data() + static_cast<size_t>(w0) * q, cur, cfg.df_pair_tile, S_chunk.data());
    }

    // Copy S_Qpp if requested (parallel across columns to avoid serial multi-tens-of-MB memcpy)
    if (out_S_Qpp) {
      const int nt_cp = std::min(static_cast<int>(resources__->max_num_threads()), cur);
#ifdef _OPENMP
      #pragma omp parallel for schedule(static) num_threads(nt_cp) if (nt_cp > 1 && !omp_in_parallel())
#endif
      for (int dj = 0; dj < cur; ++dj) {
        const int j = w0 + dj;
        if (j >= nclosed && j < nclosed + na2) {
          const int tu = j - nclosed;
          std::copy_n(S_chunk.data() + static_cast<size_t>(dj) * n2, n2,
                      out_S_Qpp->data() + static_cast<size_t>(tu) * n2);
        }
      }
    }

    // Parallel MO-diagonal projections across columns in S_chunk (each column writes to a disjoint target column!)
    // Collect work items: (dj, kind, idx)
    struct ProjItem { int dj; int kind; int idx; }; // kind: 0=vc(-4), 1=gamma(+2 va & +2 ca), 2=rdm1(+4 ca)
    std::vector<ProjItem> items;
    items.reserve(static_cast<size_t>(cur));
    for (int dj = 0; dj < cur; ++dj) {
      const int j = w0 + dj;
      if (j < nclosed) {
        items.push_back({dj, 0, j});
      } else if (j < nclosed + n_gamma_cols) {
        const int p = j - nclosed;
        if (out_S_Qpp) {
          // Only diagonal t == u contributes to denom!
          const int t = p % nact;
          const int u = p / nact;
          if (t == u) items.push_back({dj, 1, t});
        } else {
          items.push_back({dj, 1, p});
        }
      } else {
        items.push_back({dj, 2, j - nclosed - n_gamma_cols});
      }
    }

    // Parallel MO-diagonal projections across columns in S_chunk.
    // kind==1 (+2 ca) and kind==2 (+4 ca) can share the same active index pi.idx in one chunk,
    // so stage their ca contributions into disjoint buffers and reduce deterministically after the parallel region.
    const size_t ca_size = static_cast<size_t>(nact) * static_cast<size_t>(nclosed);
    std::vector<double> ca_gamma2(ca_size, 0.0);
    std::vector<double> ca_gamma1(ca_size, 0.0);
    const int nt = std::min(nthr_proj, std::max(1, static_cast<int>(items.size())));
#ifdef _OPENMP
    #pragma omp parallel num_threads(nt) if (nt > 1 && !omp_in_parallel())
#endif
    {
      LocalMKLSerialGuard guard(nt > 1);
      std::vector<double> tmp_SX(static_cast<size_t>(nao) * static_cast<size_t>(std::max(nvirt, nclosed)));
      std::vector<double> d_buf(static_cast<size_t>(std::max(nvirt, nclosed)));
#ifdef _OPENMP
      #pragma omp for schedule(dynamic)
#endif
      for (size_t it = 0; it < items.size(); ++it) {
        const ProjItem& pi = items[it];
        const double* Sj = S_chunk.data() + static_cast<size_t>(pi.dj) * n2;
        if (pi.kind == 0) {
          symmetric_mo_diagonal(Sj, nao, V_ptr, ldC, nvirt, tmp_SX.data(), d_buf.data());
          daxpy_(nvirt, -4.0, d_buf.data(), 1, denom->ptr_vc() + static_cast<size_t>(pi.idx) * nvirt, 1);
          if (out_diag_iivv) {
            std::copy_n(d_buf.data(), nvirt, out_diag_iivv->data() + static_cast<size_t>(pi.idx) * nvirt);
          }
        } else if (pi.kind == 1) {
          symmetric_mo_diagonal(Sj, nao, V_ptr, ldC, nvirt, tmp_SX.data(), d_buf.data());
          daxpy_(nvirt, +2.0, d_buf.data(), 1, denom->ptr_va() + static_cast<size_t>(pi.idx) * nvirt, 1);
          if (nclosed > 0) {
            symmetric_mo_diagonal(Sj, nao, C_ptr, ldC, nclosed, tmp_SX.data(), d_buf.data());
            std::copy_n(d_buf.data(), nclosed, ca_gamma2.data() + static_cast<size_t>(pi.idx) * nclosed);
          }
        } else {
          // kind == 2: +4.0 to ca
          if (nclosed > 0) {
            symmetric_mo_diagonal(Sj, nao, C_ptr, ldC, nclosed, tmp_SX.data(), d_buf.data());
            std::copy_n(d_buf.data(), nclosed, ca_gamma1.data() + static_cast<size_t>(pi.idx) * nclosed);
          }
        }
      }
    }
    if (ca_size > 0) {
      daxpy_(ca_size, +2.0, ca_gamma2.data(), 1, denom->ptr_ca(), 1);
      daxpy_(ca_size, +4.0, ca_gamma1.data(), 1, denom->ptr_ca(), 1);
    }
  }

  const double t_src1 = prof ? now_sec() : 0.0;
  if (prof) {
    prof->denom_sources += t_src1 - t_src0;
    prof->denom_total += t_src1 - t0;
  }
  return denom;
}

}  // namespace casopt
}  // namespace bagel

#endif  // CASSCF_OPT_CASOPT_DENOMINATOR_H
