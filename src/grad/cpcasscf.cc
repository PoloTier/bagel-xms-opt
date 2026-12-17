//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: cpcasscf.cc
// Copyright (C) 2012 Quantum Simulation Technologies, Inc.
//
// Author: Toru Shiozaki <shiozaki@qsimulate.com>
// Maintainer: QSimulate
//
// This file is part of the BAGEL package.
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <http://www.gnu.org/licenses/>.
//

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cmath>
#include <chrono>
#include <cerrno>
#include <exception>
#include <limits>
#include <mutex>
#include <sstream>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef HAVE_MKL_H
#include "mkl_service.h"
#endif
#include <src/grad/cpcasscf.h>
#include <src/casopt/context.h>
#include <src/casopt/fgmres.h>
#include <src/casopt/thc_exchange.h>
#include <src/ci/fci/native_csf/native_context.h>
#include <src/ci/fci/native_csf/native_solver.h>
#include <src/ci/fci/csf_sigma.h>
#include <src/grad/z_reference_plan.h>
#include <src/grad/z_csf_history.h>
#include <src/grad/z_refine.h>
#include <src/grad/z_trial_plan.h>
#include <src/util/math/linearRM.h>
#include <src/util/namd/atomic_following_transport.h>
#include <src/util/parallel/thread_budget.h>
#include <src/scf/hf/fock.h>

using namespace std;
using namespace bagel;
using namespace btas;

namespace {

struct ZProfileStats {
  bool enabled = false;
  size_t calls = 0;
  double trial_first = 0, trial_gram = 0, trial_proj = 0, trial_gemm = 0, trial_reduce = 0;
  double amat_total = 0, amat_full = 0, amat_2rdm = 0, amat_coul = 0, amat_exch = 0;
  double orb_tmp01 = 0, orb_fullz = 0, orb_1e = 0, orb_4idx = 0;
  double fin_gemm = 0, fin_reduce = 0, apply_total = 0, solve_total = 0;
  void reset() {
    calls = 0;
    trial_first = trial_gram = trial_proj = trial_gemm = trial_reduce = 0;
    amat_total = amat_full = amat_2rdm = amat_coul = amat_exch = 0;
    orb_tmp01 = orb_fullz = orb_1e = orb_4idx = 0;
    fin_gemm = fin_reduce = apply_total = solve_total = 0;
  }
  void report() const {
    if (!enabled) return;
    std::fprintf(stderr,
        "ZCASSCF_PROFILE calls=%zu solve=%.3fs apply=%.3fs (other_solver=%.3fs)\n"
        "  trial: first=%.3f gram=%.3f proj=%.3f sig_gemm=%.3f sig_red=%.3f (sub=%.3f)\n"
        "  amat : total=%.3f (full=%.3f 2rdm=%.3f coul=%.3f exch=%.3f)\n"
        "  orb  : tmp01=%.3f fullz=%.3f 1e=%.3f 4idx=%.3f (sub=%.3f)\n"
        "  fin  : sig_gemm=%.3f sig_red=%.3f (sub=%.3f)\n",
        calls, solve_total, apply_total, solve_total - apply_total,
        trial_first, trial_gram, trial_proj, trial_gemm, trial_reduce,
        trial_first + trial_gram + trial_proj + trial_gemm + trial_reduce,
        amat_total, amat_full, amat_2rdm, amat_coul, amat_exch,
        orb_tmp01, orb_fullz, orb_1e, orb_4idx,
        orb_tmp01 + orb_fullz + orb_1e + orb_4idx,
        fin_gemm, fin_reduce, fin_gemm + fin_reduce);
    std::fflush(stderr);
  }
};

ZProfileStats& zprof() {
  static thread_local ZProfileStats st;
  return st;
}

inline double znow() {
  using Clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

bool zcasscf_fast_orb_enabled() {
  const auto& cfg = casopt::active_config();
  return cfg.enabled && cfg.z_operator == "df_cached";
}

struct LocalMKLGuard {
  bool active = false;
  int prev = 0;
  explicit LocalMKLGuard(const bool enable) : active(enable) {
#ifdef HAVE_MKL_H
    if (active) prev = mkl_set_num_threads_local(1);
#endif
  }
  ~LocalMKLGuard() {
#ifdef HAVE_MKL_H
    if (active) mkl_set_num_threads_local(prev);
#endif
  }
  LocalMKLGuard(const LocalMKLGuard&) = delete;
  LocalMKLGuard& operator=(const LocalMKLGuard&) = delete;
};

template<typename T, typename U>
bool weak_same_owner(const std::weak_ptr<T>& a, const std::shared_ptr<U>& b) {
  return b && !a.expired() && !a.owner_before(b) && !b.owner_before(a);
}

// Single-rank exact J^-1/2 application avoiding DFDistT multi-copy overhead on 1 MPI rank.
shared_ptr<DFHalfDist> apply_J_half_fast(const shared_ptr<const DFHalfDist>& in) {
  if (mpi__->size() == 1 && in && in->block().size() == 1 && in->df() && in->df()->data2()) {
    const auto& src = in->block(0);
    const size_t naux = in->naux();
    const size_t ncols = src->b1size() * src->b2size();
    const auto data2 = in->df()->data2();
    if (src->asize() == naux && src->astart() == 0 && data2->ndim() == naux && data2->mdim() == naux &&
        naux <= static_cast<size_t>(numeric_limits<int>::max()) &&
        ncols <= static_cast<size_t>(numeric_limits<int>::max())) {
      auto out = make_shared<DFHalfDist>(in->df(), static_cast<int>(in->nocc()));
      auto blk = make_shared<DFBlock>(src->adist_now(), src->adist_now(),
                                      naux, src->b1size(), src->b2size(),
                                      static_cast<int>(src->astart()), static_cast<int>(src->b1start()),
                                      static_cast<int>(src->b2start()), src->averaged());
      if (naux > 0 && ncols > 0) {
        dgemm_("T", "N", static_cast<int>(naux), static_cast<int>(ncols), static_cast<int>(naux),
               1.0, data2->data(), static_cast<int>(naux),
               src->data(), static_cast<int>(naux),
               0.0, blk->data(), static_cast<int>(naux));
      }
      out->add_block(blk);
      return out;
    }
  }
  return in->apply_J();
}

shared_ptr<DFFullDist> apply_J_full_fast(const shared_ptr<const DFFullDist>& in) {
  if (mpi__->size() == 1 && in && in->block().size() == 1 && in->df() && in->df()->data2()) {
    const auto& src = in->block(0);
    const size_t naux = in->naux();
    const size_t ncols = src->b1size() * src->b2size();
    const auto data2 = in->df()->data2();
    if (src->asize() == naux && src->astart() == 0 && data2->ndim() == naux && data2->mdim() == naux &&
        naux <= static_cast<size_t>(numeric_limits<int>::max()) &&
        ncols <= static_cast<size_t>(numeric_limits<int>::max())) {
      auto out = make_shared<DFFullDist>(in->df(), in->nocc1(), in->nocc2());
      auto blk = make_shared<DFBlock>(src->adist_now(), src->adist_now(),
                                      naux, src->b1size(), src->b2size(),
                                      static_cast<int>(src->astart()), static_cast<int>(src->b1start()),
                                      static_cast<int>(src->b2start()), src->averaged());
      if (naux > 0 && ncols > 0) {
        dgemm_("T", "N", static_cast<int>(naux), static_cast<int>(ncols), static_cast<int>(naux),
               1.0, data2->data(), static_cast<int>(naux),
               src->data(), static_cast<int>(naux),
               0.0, blk->data(), static_cast<int>(naux));
      }
      out->add_block(blk);
      return out;
    }
  }
  return in->apply_J();
}

// Direct tiled occupied-column exchange build:
//   K_occ(mu, i) = alpha * sum_{D, sigma} df(D, mu, sigma) * [sum_nu halfjj(D, i, nu) * P(nu, sigma)]
// Exact equivalent of halfjj->compute_Kop_1occ(P, alpha)->transpose(), with zero BTAS copies
// of df, clean OpenMP scaling across sigma, and exact support even when nocc == nbas.
shared_ptr<Matrix> compute_Kop_1occ_direct(const DFDist& df, const DFHalfDist& halfjj,
                                           const Matrix& dmrao, const double alpha) {
  const size_t nbas = halfjj.nbasis();
  const size_t nocc = halfjj.nocc();
  const bool fast_ok = df.block().size() == 1 && halfjj.block().size() == 1 &&
                       df.block(0)->b1size() == nbas && df.block(0)->b2size() == nbas &&
                       halfjj.block(0)->b1size() == nocc && halfjj.block(0)->b2size() == nbas &&
                       df.block(0)->asize() == halfjj.block(0)->asize() &&
                       df.block(0)->astart() == halfjj.block(0)->astart() &&
                       dmrao.ndim() == nbas && dmrao.mdim() == nbas &&
                       df.block(0)->asize() <= static_cast<size_t>(numeric_limits<int>::max()) &&
                       nbas <= static_cast<size_t>(numeric_limits<int>::max()) &&
                       nocc <= static_cast<size_t>(numeric_limits<int>::max()) &&
                       (nocc == 0 || df.block(0)->asize() <= static_cast<size_t>(numeric_limits<int>::max()) / nocc);
  if (!fast_ok) {
    if (nocc != nbas)
      return halfjj.compute_Kop_1occ(make_shared<Matrix>(dmrao), alpha)->transpose();
    return nullptr;
  }

  const size_t asize = df.block(0)->asize();
  auto out = make_shared<Matrix>(nbas, nocc);
  if (asize == 0 || nocc == 0 || nbas == 0) {
    if (!df.serial()) out->allreduce();
    return out;
  }

  const double* df_ptr = df.block(0)->data();
  const double* hjj_ptr = halfjj.block(0)->data();
  const size_t m_dim = asize * nocc;
  const size_t col_bytes = m_dim * sizeof(double);
  const size_t budget_bytes = 256ULL * 1024ULL * 1024ULL;
  size_t max_bs = col_bytes > 0 ? std::max<size_t>(16, budget_bytes / col_bytes) : nbas;
  max_bs = std::min(max_bs, nbas);
  vector<double> T_tile(m_dim * max_bs);

  int nth = std::min(std::max(1, static_cast<int>(resources__->max_num_threads())), static_cast<int>(nbas));
#ifdef _OPENMP
  if (omp_in_parallel()) nth = 1;
#else
  nth = 1;
#endif
  // Cap thread-local accumulation memory if nbas*nocc*nth would be very large
  const size_t mat_elems = nbas * nocc;
  if (nth > 1 && mat_elems * sizeof(double) * static_cast<size_t>(nth) > 256ULL * 1024ULL * 1024ULL) {
    nth = std::max(1, static_cast<int>((256ULL * 1024ULL * 1024ULL) / std::max<size_t>(1, mat_elems * sizeof(double))));
  }
  vector<double> K_all;
  if (nth > 1) K_all.assign(static_cast<size_t>(nth) * mat_elems, 0.0);

  for (size_t s0 = 0; s0 < nbas; s0 += max_bs) {
    const size_t bs = std::min(max_bs, nbas - s0);
    dgemm_("N", "N", static_cast<int>(m_dim), static_cast<int>(bs), static_cast<int>(nbas),
           1.0, hjj_ptr, static_cast<int>(m_dim),
           dmrao.element_ptr(0, s0), static_cast<int>(nbas),
           0.0, T_tile.data(), static_cast<int>(m_dim));

    if (nth > 1 && bs > 1) {
      std::atomic<bool> failed{false};
      std::exception_ptr eptr;
      std::mutex emu;
#ifdef _OPENMP
      #pragma omp parallel num_threads(nth)
#endif
      {
        LocalMKLGuard mkl_guard(true);
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        double* K_loc = K_all.data() + static_cast<size_t>(tid) * mat_elems;
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (size_t s = 0; s < bs; ++s) {
          if (failed.load(std::memory_order_relaxed)) continue;
          try {
            const double* df_s = df_ptr + (s0 + s) * asize * nbas;
            const double* T_s  = T_tile.data() + s * m_dim;
            dgemm_("T", "N", static_cast<int>(nbas), static_cast<int>(nocc), static_cast<int>(asize),
                   alpha, df_s, static_cast<int>(asize),
                   T_s, static_cast<int>(asize),
                   1.0, K_loc, static_cast<int>(nbas));
          } catch (...) {
            failed.store(true, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lk(emu);
            if (!eptr) eptr = std::current_exception();
          }
        }
      }
      if (eptr) std::rethrow_exception(eptr);
    } else {
      for (size_t s = 0; s < bs; ++s) {
        const double* df_s = df_ptr + (s0 + s) * asize * nbas;
        const double* T_s  = T_tile.data() + s * m_dim;
        dgemm_("T", "N", static_cast<int>(nbas), static_cast<int>(nocc), static_cast<int>(asize),
               alpha, df_s, static_cast<int>(asize),
               T_s, static_cast<int>(asize),
               1.0, out->data(), static_cast<int>(nbas));
      }
    }
  }

  if (nth > 1) {
    for (int t = 0; t < nth; ++t)
      blas::ax_plus_y_n(1.0, K_all.data() + static_cast<size_t>(t) * mat_elems, mat_elems, out->data());
  }
  if (!df.serial())
    out->allreduce();
  return out;
}

// Verify mathematically that an existing KnowlesHandy instance already has identical
// active MOs, invariant closed density (C_clo C_clo^T), energies, weights, and CI vectors.
bool can_reuse_native_kh(const shared_ptr<KnowlesHandy>& kh,
                         const shared_ptr<const Reference>& ref,
                         const shared_ptr<const Matrix>& coeff,
                         const shared_ptr<const Dvec>& civector,
                         const shared_ptr<const Overlap>& ovl) {
  if (!kh || !ref || !coeff || !ovl || !ref->ciwfn() || !ref->ciwfn()->det())
    return false;
  const int nclosed = ref->nclosed();
  const int nact = ref->nact();
  const int nocc = nclosed + nact;
  const int nstate = ref->nstate();
  if (nact <= 0 || nstate <= 0)
    return false;
  if (!kh->jop() || kh->jop()->hz() || !kh->jop()->coeff() || !kh->jop()->core_fock() ||
      !kh->jop()->mo2e_1ext() || kh->jop()->mo2e_1ext()->nocc() != static_cast<size_t>(nact) ||
      !kh->denom() || !kh->det() || !kh->det()->compress())
    return false;
  if (kh->norb() != nact || kh->ncore() != nclosed || static_cast<int>(kh->energy().size()) != nstate)
    return false;
  if (kh->nelea() != ref->ciwfn()->det()->nelea() || kh->neleb() != ref->ciwfn()->det()->neleb())
    return false;
  if (kh->jop()->core_fock()->ndim() != coeff->ndim() || kh->jop()->core_fock()->mdim() != coeff->ndim())
    return false;
  const auto c_jop = kh->jop()->coeff();
  if (c_jop->ndim() != coeff->ndim() || c_jop->mdim() < nocc || coeff->mdim() < nocc)
    return false;

  const double eq_w = 1.0 / static_cast<double>(nstate);
  const auto& ref_en = ref->ciwfn()->energies();
  if (static_cast<int>(ref_en.size()) < nstate)
    return false;
  for (int s = 0; s < nstate; ++s) {
    if (std::fabs(kh->weight(s) - eq_w) > 1.0e-13) return false;
    if (std::fabs(kh->energy(s) - ref_en[s]) > 1.0e-13) return false;
  }

  if (civector) {
    const auto kh_ci = kh->civectors();
    if (!kh_ci || kh_ci->ij() != civector->ij() || !kh_ci->det() || !civector->det() ||
        kh_ci->det()->size() != civector->det()->size())
      return false;
    if (kh_ci.get() != civector.get()) {
      for (int s = 0; s < nstate; ++s) {
        const double* a = kh_ci->data(s)->data();
        const double* b = civector->data(s)->data();
        const size_t n = kh_ci->data(s)->size();
        for (size_t k = 0; k < n; ++k)
          if (std::fabs(a[k] - b[k]) > 1.0e-13) return false;
      }
    }
  }

  const size_t nbas = coeff->ndim();
  // Active columns must match identically
  for (int a = 0; a < nact; ++a) {
    const double* ca = coeff->element_ptr(0, nclosed + a);
    const double* cb = c_jop->element_ptr(0, nclosed + a);
    for (size_t mu = 0; mu < nbas; ++mu)
      if (std::fabs(ca[mu] - cb[mu]) > 1.0e-13) return false;
  }

  // Closed subspace must span identical density P_clo = C_clo C_clo^T
  if (nclosed > 0) {
    bool exact_clo = true;
    for (int i = 0; i < nclosed && exact_clo; ++i) {
      const double* ca = coeff->element_ptr(0, i);
      const double* cb = c_jop->element_ptr(0, i);
      for (size_t mu = 0; mu < nbas; ++mu) {
        if (std::fabs(ca[mu] - cb[mu]) > 1.0e-13) {
          exact_clo = false;
          break;
        }
      }
    }
    if (!exact_clo) {
      const MatView c_old = c_jop->slice(0, nclosed);
      const MatView c_new = coeff->slice(0, nclosed);
      const Matrix sc_new(*ovl * c_new);
      const Matrix U(c_old % sc_new);
      const Matrix UtU(U % U);
      for (int j = 0; j < nclosed; ++j)
        for (int i = 0; i < nclosed; ++i)
          if (std::fabs(UtU.element(i, j) - (i == j ? 1.0 : 0.0)) > 1.0e-11)
            return false;
      const Matrix recon(c_old * U);
      for (int i = 0; i < nclosed; ++i) {
        const double* ca = c_new.element_ptr(0, i);
        const double* cr = recon.element_ptr(0, i);
        for (size_t mu = 0; mu < nbas; ++mu)
          if (std::fabs(ca[mu] - cr[mu]) > 1.0e-11) return false;
      }
    }
  }
  return true;
}

// Exact DF Qvec(r, u) = sum_{mu, D, t, x, y} C(mu, r) L^J(D, t, mu) L^J(D, x, y) Gamma(x, y, t, u)
// avoiding Qvec's DFDistT apply_JJ() overhead on single rank.
shared_ptr<Matrix> compute_qvec_fast(const shared_ptr<const Matrix>& coeff,
                                     const shared_ptr<const DFHalfDist>& halfj,
                                     const shared_ptr<const DFFullDist>& fullb,
                                     const shared_ptr<const RDM<2>>& rdm2_av,
                                     const int nclosed, const int nact) {
  if (mpi__->size() != 1 || !coeff || !halfj || !fullb || !rdm2_av || nact <= 0)
    return nullptr;
  if (halfj->block().size() != 1 || fullb->block().size() != 1)
    return nullptr;
  const auto& hb = halfj->block(0);
  const auto& fb = fullb->block(0);
  const size_t naux = hb->asize();
  const size_t nocc = hb->b1size();
  const size_t nbas = hb->b2size();
  const size_t na = static_cast<size_t>(nact);
  const size_t na2 = na * na;
  if (fb->asize() != naux || fb->b1size() != nocc || fb->b2size() != nocc ||
      nocc != static_cast<size_t>(nclosed + nact) || nbas != coeff->ndim() ||
      naux == 0 || naux > static_cast<size_t>(numeric_limits<int>::max()) / std::max<size_t>(1, na) ||
      na2 > static_cast<size_t>(numeric_limits<int>::max()) ||
      nbas > static_cast<size_t>(numeric_limits<int>::max()))
    return nullptr;

  vector<double> fb_aa(naux * na2);
  const double* fb_ptr = fb->data();
  for (int i = 0; i < nact; ++i)
    for (int j = 0; j < nact; ++j)
      copy_n(fb_ptr + naux * (static_cast<size_t>(nclosed + j) + nocc * static_cast<size_t>(nclosed + i)),
             naux, fb_aa.data() + naux * (static_cast<size_t>(j) + na * static_cast<size_t>(i)));

  vector<double> prdm_J(naux * na2);
  dgemm_("N", "N", static_cast<int>(naux), static_cast<int>(na2), static_cast<int>(na2),
         1.0, fb_aa.data(), static_cast<int>(naux),
         rdm2_av->data(), static_cast<int>(na2),
         0.0, prdm_J.data(), static_cast<int>(naux));

  vector<double> hj_act(naux * na * nbas);
  const double* hj_ptr = hb->data();
  const size_t act_col = naux * na;
  const size_t full_col = naux * nocc;
  for (size_t mu = 0; mu < nbas; ++mu)
    copy_n(hj_ptr + naux * static_cast<size_t>(nclosed) + mu * full_col,
           act_col, hj_act.data() + mu * act_col);

  Matrix tmp(nbas, nact);
  dgemm_("T", "N", static_cast<int>(nbas), nact, static_cast<int>(act_col),
         1.0, hj_act.data(), static_cast<int>(act_col),
         prdm_J.data(), static_cast<int>(act_col),
         0.0, tmp.data(), static_cast<int>(nbas));

  return make_shared<Matrix>(*coeff % tmp);
}

inline void pack_zsub_part(const Matrix& m, double* dst) {
  std::copy_n(m.data(), m.size(), dst);
}

inline void unpack_zsub_part(const double* src, Matrix& m) {
  std::copy_n(src, m.size(), m.data());
}

inline void pack_zsub_part(const Dvec& d, double* dst) {
  size_t off = 0;
  for (size_t s = 0; s < d.ij(); ++s) {
    const auto c = d.data(s);
    const size_t sz = c->size();
    std::copy_n(c->data(), sz, dst + off);
    off += sz;
  }
}

inline void unpack_zsub_part(const double* src, Dvec& d) {
  size_t off = 0;
  for (size_t s = 0; s < d.ij(); ++s) {
    auto& c = d.data(s);
    const size_t sz = c->size();
    std::copy_n(src + off, sz, c->data());
    off += sz;
  }
}

template<typename Vec>
struct ZSubspaceCache {
  struct Snapshot {
    struct Data {
      size_t orb_size = 0;
      size_t ci_size = 0;
      size_t n_dim = 0;
      size_t m = 0;
      vector<double> U_mat;  // n_dim x m, col-major
      vector<double> W_mat;  // n_dim x m, col-major, exact W = A U, W^T W = I
      vector<double> QU_mat; // n_dim x m, col-major, exact orthonormal basis of span(U), QU^T QU = I
    };
    shared_ptr<const Data> data;
    mutable vector<double> buf_v;
    mutable vector<double> buf_x;
    mutable vector<double> coeffs;

    bool empty() const { return !data || data->m == 0 || data->n_dim == 0; }
    size_t size() const { return data ? data->m : 0; }

    void pack_vec(const Vec& v, vector<double>& dst) const {
      dst.resize(data->n_dim);
      pack_zsub_part(*v.first(), dst.data());
      pack_zsub_part(*v.second(), dst.data() + data->orb_size);
    }

    void unpack_vec(const vector<double>& src, Vec& v) const {
      unpack_zsub_part(src.data(), *v.first());
      unpack_zsub_part(src.data() + data->orb_size, *v.second());
    }

    // Two-pass exact CGS2 BLAS-2 projection removing span(B): v <- (I - B B^T) v
    void project_out_basis(Vec& v, const vector<double>& B) const {
      if (empty()) return;
      const int n = static_cast<int>(data->n_dim);
      const int m = static_cast<int>(data->m);
      pack_vec(v, buf_v);
      coeffs.resize(data->m);
      for (int pass = 0; pass < 2; ++pass) {
        dgemv_("T", n, m, 1.0, B.data(), n, buf_v.data(), 1, 0.0, coeffs.data(), 1);
        dgemv_("N", n, m, -1.0, B.data(), n, coeffs.data(), 1, 1.0, buf_v.data(), 1);
      }
      unpack_vec(buf_v, v);
    }

    // Two-pass exact projection removing span(W): v <- (I - W W^T) v
    void project_out_W(Vec& v) const {
      if (!empty()) project_out_basis(v, data->W_mat);
    }

    // Two-pass exact projection removing span(U): v <- (I - QU QU^T) v
    void project_out_QU(Vec& v) const {
      if (!empty()) project_out_basis(v, data->QU_mat);
    }

    // Exact GCRO projection: b_perp = (I - W W^T) rhs, x0 = -U W^T rhs (two-pass BLAS-2).
    bool project_rhs(const Vec& rhs, shared_ptr<Vec>& x0, shared_ptr<Vec>& b_perp, double& rel_drop) const {
      rel_drop = 1.0;
      if (empty()) return false;
      const int n = static_cast<int>(data->n_dim);
      const int m = static_cast<int>(data->m);
      pack_vec(rhs, buf_v);
      const double rhs_norm = std::sqrt(ddot_(n, buf_v.data(), 1, buf_v.data(), 1));
      if (!(rhs_norm > 1.0e-30) || !std::isfinite(rhs_norm)) return false;

      buf_x.assign(data->n_dim, 0.0);
      coeffs.resize(data->m);
      for (int pass = 0; pass < 2; ++pass) {
        dgemv_("T", n, m, -1.0, data->W_mat.data(), n, buf_v.data(), 1, 0.0, coeffs.data(), 1);
        dgemv_("N", n, m, 1.0, data->W_mat.data(), n, coeffs.data(), 1, 1.0, buf_v.data(), 1);
        dgemv_("N", n, m, 1.0, data->U_mat.data(), n, coeffs.data(), 1, 1.0, buf_x.data(), 1);
      }
      const double r_norm = std::sqrt(ddot_(n, buf_v.data(), 1, buf_v.data(), 1));
      const double x_norm = std::sqrt(ddot_(n, buf_x.data(), 1, buf_x.data(), 1));
      if (!std::isfinite(r_norm) || !std::isfinite(x_norm)) return false;

      auto cand_r = rhs.clone();
      auto cand_x = rhs.clone();
      unpack_vec(buf_v, *cand_r);
      unpack_vec(buf_x, *cand_x);
      rel_drop = r_norm / rhs_norm;
      x0 = cand_x;
      b_perp = cand_r;
      return true;
    }

    // Exact GCRO full-space reconstruction: x = y - U W^T (b + A y), r = (I - W W^T)(b + A y).
    void reconstruct(const Vec& y, const Vec& b_plus_Ay, shared_ptr<Vec>& x_out, shared_ptr<Vec>& r_out) const {
      r_out = b_plus_Ay.copy();
      x_out = y.copy();
      if (empty()) return;
      const int n = static_cast<int>(data->n_dim);
      const int m = static_cast<int>(data->m);
      pack_vec(b_plus_Ay, buf_v);
      pack_vec(y, buf_x);
      coeffs.resize(data->m);
      for (int pass = 0; pass < 2; ++pass) {
        dgemv_("T", n, m, -1.0, data->W_mat.data(), n, buf_v.data(), 1, 0.0, coeffs.data(), 1);
        dgemv_("N", n, m, 1.0, data->W_mat.data(), n, coeffs.data(), 1, 1.0, buf_v.data(), 1);
        dgemv_("N", n, m, 1.0, data->U_mat.data(), n, coeffs.data(), 1, 1.0, buf_x.data(), 1);
      }
      unpack_vec(buf_v, *r_out);
      unpack_vec(buf_x, *x_out);
    }
  };

  bool valid = false;
  bool project_all = false;
  double lambda = 0.0;
  size_t orb_size = 0;
  size_t ci_size = 0;
  size_t n_dim = 0;
  const void* basis_tag = nullptr;
  size_t max_vectors = 24;
  size_t m_cur = 0;
  vector<double> U_mat; // n_dim x m_cur, col-major
  vector<double> W_mat; // n_dim x m_cur, col-major, exact orthonormal operator images: W = A U, W^T W = I
  shared_ptr<const typename Snapshot::Data> snap_data;

  void clear() {
    valid = false;
    m_cur = 0;
    n_dim = 0;
    U_mat.clear();
    W_mat.clear();
    snap_data.reset();
  }

  bool matches(const bool proj_all, const double lam, const size_t o_sz, const size_t c_sz, const void* tag) const {
    return valid && project_all == proj_all && lambda == lam && orb_size == o_sz && ci_size == c_sz && basis_tag == tag;
  }

  Snapshot snapshot() const {
    Snapshot s;
    s.data = snap_data;
    return s;
  }

  void reset(const bool proj_all, const double lam, const size_t o_sz, const size_t c_sz,
             const void* tag, const size_t total_dof) {
    valid = true;
    project_all = proj_all;
    lambda = lam;
    orb_size = o_sz;
    ci_size = c_sz;
    basis_tag = tag;
    m_cur = 0;
    U_mat.clear();
    W_mat.clear();
    snap_data.reset();
    const size_t imax = static_cast<size_t>(numeric_limits<int>::max());
    if (o_sz == 0 || o_sz > imax || c_sz > imax || o_sz > imax - c_sz) {
      n_dim = 0;
      max_vectors = 0;
      return;
    }
    n_dim = o_sz + c_sz;
    const size_t triple_bytes = std::max<size_t>(1, 3 * n_dim * sizeof(double));
    const size_t mem_cap = std::max<size_t>(4, (256ULL * 1024ULL * 1024ULL) / triple_bytes);
    const size_t dof_cap = (total_dof >= 32) ? std::max<size_t>(4, total_dof / 6) : 0;
    max_vectors = std::min<size_t>(24, std::min(mem_cap, dof_cap));
  }

  // Append an exact (u, w = A u) pair using two-pass BLAS-2 CGS2 on W; keeps cond <= 1e4 so A U == W to ~1e-12.
  void add_pair_flat(const double* u_in, const double* w_in, const size_t soft_limit,
                     vector<double>& u_buf, vector<double>& w_buf, vector<double>& coeffs) {
    if (max_vectors == 0 || n_dim == 0 || m_cur >= soft_limit) return;
    const int n = static_cast<int>(n_dim);
    const double w_orig = std::sqrt(ddot_(n, w_in, 1, w_in, 1));
    if (!(w_orig > 1.0e-30) || !std::isfinite(w_orig)) return;
    u_buf.assign(u_in, u_in + n_dim);
    w_buf.assign(w_in, w_in + n_dim);
    if (m_cur > 0) {
      const int m = static_cast<int>(m_cur);
      coeffs.resize(m_cur);
      for (int pass = 0; pass < 2; ++pass) {
        dgemv_("T", n, m, 1.0, W_mat.data(), n, w_buf.data(), 1, 0.0, coeffs.data(), 1);
        dgemv_("N", n, m, -1.0, W_mat.data(), n, coeffs.data(), 1, 1.0, w_buf.data(), 1);
        dgemv_("N", n, m, -1.0, U_mat.data(), n, coeffs.data(), 1, 1.0, u_buf.data(), 1);
      }
    }
    const double w_new = std::sqrt(ddot_(n, w_buf.data(), 1, w_buf.data(), 1));
    if (w_new > 1.0e-4 * w_orig && std::isfinite(w_new)) {
      const double inv = 1.0 / w_new;
      dscal_(n, inv, w_buf.data(), 1);
      dscal_(n, inv, u_buf.data(), 1);
      const size_t off = m_cur * n_dim;
      U_mat.resize(off + n_dim);
      W_mat.resize(off + n_dim);
      std::copy_n(u_buf.data(), n_dim, U_mat.data() + off);
      std::copy_n(w_buf.data(), n_dim, W_mat.data() + off);
      ++m_cur;
    }
  }

  // Exact BLAS-3 Harmonic-Ritz compression: retains target_k modes with largest ||U v|| / ||W v||,
  // i.e. smallest harmonic Ritz values of A (slowest Z-CASSCF eigenmodes), preserving W = A U, W^T W = I.
  void compress_harmonic_ritz(const size_t target_k) {
    if (m_cur <= target_k || target_k == 0 || n_dim == 0) return;
    const int n = static_cast<int>(n_dim);
    const int m = static_cast<int>(m_cur);
    Matrix M(m_cur, m_cur);
    dgemm_("T", "N", m, m, n, 1.0, U_mat.data(), n, U_mat.data(), n, 0.0, M.data(), m);
    VectorB evals(m_cur);
    M.diagonalize(evals);

    vector<size_t> keep;
    keep.reserve(target_k);
    const size_t start = m_cur - target_k;
    for (size_t r = m_cur; r-- > start; ) {
      if (evals(r) > 0.0 && std::isfinite(evals(r)))
        keep.push_back(r);
    }
    if (keep.empty()) {
      m_cur = 0;
      U_mat.clear();
      W_mat.clear();
      return;
    }
    const size_t k = keep.size();
    const int ik = static_cast<int>(k);
    Matrix V(m_cur, k);
    for (size_t j = 0; j < k; ++j)
      std::copy_n(M.element_ptr(0, keep[j]), m_cur, V.element_ptr(0, j));

    vector<double> U_cand(n_dim * k);
    vector<double> W_cand(n_dim * k);
    dgemm_("N", "N", n, ik, m, 1.0, U_mat.data(), n, V.data(), m, 0.0, U_cand.data(), n);
    dgemm_("N", "N", n, ik, m, 1.0, W_mat.data(), n, V.data(), m, 0.0, W_cand.data(), n);

    m_cur = 0;
    U_mat.clear();
    W_mat.clear();
    U_mat.reserve(n_dim * k);
    W_mat.reserve(n_dim * k);
    vector<double> u_buf, w_buf, coeffs;
    for (size_t j = 0; j < k; ++j)
      add_pair_flat(U_cand.data() + j * n_dim, W_cand.data() + j * n_dim, target_k, u_buf, w_buf, coeffs);
  }

  // Precompute immutable snapshot (U_mat, W_mat, QU_mat) once per target solve so snapshot() is O(1) zero-copy.
  void rebuild_snapshot() {
    snap_data.reset();
    if (m_cur == 0 || n_dim == 0) return;
    auto d = make_shared<typename Snapshot::Data>();
    d->orb_size = orb_size;
    d->ci_size = ci_size;
    d->n_dim = n_dim;
    d->m = m_cur;
    d->U_mat = U_mat;
    d->W_mat = W_mat;
    d->QU_mat.resize(n_dim * m_cur);

    const int n = static_cast<int>(n_dim);
    vector<double> coeffs;
    for (size_t i = 0; i < m_cur; ++i) {
      const double* u_col = U_mat.data() + i * n_dim;
      double* q_col = d->QU_mat.data() + i * n_dim;
      const double u_orig = std::sqrt(ddot_(n, u_col, 1, u_col, 1));
      if (!(u_orig > 1.0e-30) || !std::isfinite(u_orig)) return;
      std::copy_n(u_col, n_dim, q_col);
      if (i > 0) {
        const int ii = static_cast<int>(i);
        coeffs.resize(i);
        for (int pass = 0; pass < 2; ++pass) {
          dgemv_("T", n, ii, 1.0, d->QU_mat.data(), n, q_col, 1, 0.0, coeffs.data(), 1);
          dgemv_("N", n, ii, -1.0, d->QU_mat.data(), n, coeffs.data(), 1, 1.0, q_col, 1);
        }
      }
      const double qn = std::sqrt(ddot_(n, q_col, 1, q_col, 1));
      if (!(qn > 1.0e-14 * u_orig) || !std::isfinite(qn)) return;
      dscal_(n, 1.0 / qn, q_col, 1);
    }
    snap_data = std::move(d);
  }

  void absorb_pairs(const shared_ptr<const Vec>& sol, const shared_ptr<const Vec>& sol_img,
                    const vector<pair<shared_ptr<const Vec>, shared_ptr<const Vec>>>& rec) {
    if (max_vectors == 0 || n_dim == 0) return;
    const size_t soft_limit = max_vectors + 16;
    U_mat.reserve(n_dim * soft_limit);
    W_mat.reserve(n_dim * soft_limit);
    vector<double> u_pack(n_dim), w_pack(n_dim), u_buf, w_buf, coeffs;
    auto add_vec_pair = [&](const shared_ptr<const Vec>& u, const shared_ptr<const Vec>& w) {
      if (!u || !w) return;
      if (u->first()->size() != orb_size || u->second()->size() != ci_size ||
          w->first()->size() != orb_size || w->second()->size() != ci_size)
        return;
      pack_zsub_part(*u->first(), u_pack.data());
      pack_zsub_part(*u->second(), u_pack.data() + orb_size);
      pack_zsub_part(*w->first(), w_pack.data());
      pack_zsub_part(*w->second(), w_pack.data() + orb_size);
      add_pair_flat(u_pack.data(), w_pack.data(), soft_limit, u_buf, w_buf, coeffs);
    };
    if (sol && sol_img)
      add_vec_pair(sol, sol_img);
    // Prioritize latest (tail/slow-mode) Krylov vectors, capped to bound compression cost.
    const size_t max_take = std::min(rec.size(), max_vectors + 12);
    for (size_t k = 0; k < max_take; ++k) {
      const size_t i = rec.size() - 1 - k;
      add_vec_pair(rec[i].first, rec[i].second);
      if (m_cur >= soft_limit)
        compress_harmonic_ritz(max_vectors);
    }
    if (m_cur > max_vectors)
      compress_harmonic_ritz(max_vectors);
    rebuild_snapshot();
  }
};

inline void purify_orb_mat(Matrix& mat, const int nc, const int na, const int nv) {
  for (int g = 0; g < nc; ++g)
    for (int h = 0; h < nc; ++h)
      mat(h, g) = 0.0;
  for (int g = 0; g < na; ++g)
    for (int h = 0; h < na; ++h)
      mat(h + nc, g + nc) = 0.0;
  for (int g = 0; g < nv; ++g)
    for (int h = 0; h < nv; ++h)
      mat(h + nc + na, g + nc + na) = 0.0;
}

inline void project_native_ci_fast(Matrix& ci, const Matrix& refs, const bool project_all) {
  const int n = ci.ndim();
  const int ns = ci.mdim();
  if (n <= 0 || ns <= 0) return;
  if (project_all) {
    // Exact BLAS-3 projection: ci <- ci - refs * (refs^T * ci)
    Matrix ovlp(ns, ns);
    dgemm_("T", "N", ns, ns, n, 1.0, refs.data(), n, ci.data(), n, 0.0, ovlp.data(), ns);
    dgemm_("N", "N", n, ns, ns, -1.0, refs.data(), n, ovlp.data(), ns, 1.0, ci.data(), n);
  } else {
    for (int s = 0; s < ns; ++s) {
      double* out = ci.element_ptr(0, s);
      const double* ref = refs.element_ptr(0, s);
      const double dot = ddot_(n, ref, 1, out, 1);
      if (dot != 0.0) daxpy_(n, -dot, ref, 1, out, 1);
    }
  }
}

inline void precondition_native_fast(native_csf::Vector& v, const Matrix& orb_denom,
                                     const Matrix& ci_denom, const Matrix& refs, const bool project_all) {
  const int wt = std::max<int>(1, ::bagel::thread_budget::worker_threads());
  bool do_par = (wt > 1);
#ifdef _OPENMP
  if (omp_in_parallel()) do_par = false;
#else
  do_par = false;
#endif
  double* op = v.first()->data();
  const double* od = orb_denom.data();
  const size_t osz = v.first()->size();
  double* cp = v.second()->data();
  const double* cd = ci_denom.data();
  const size_t csz = v.second()->size();
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(wt) if (do_par && osz >= 8192)
#endif
  for (size_t i = 0; i < osz; ++i) op[i] /= od[i];
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(wt) if (do_par && csz >= 8192)
#endif
  for (size_t i = 0; i < csz; ++i) cp[i] /= cd[i];
  project_native_ci_fast(*v.second(), refs, project_all);
}

// Exact flat BLAS-2/3 right-preconditioned FGMRES (2-pass CGS2 + Givens QR + independent FP64 defect audit)
// for A x + b = 0 in native CSF coordinates. Avoids LinearRM's O(k^2) std::list BLAS-1 overhead and
// normal-equation kappa(A)^2 squaring while preserving exact residual checks and stdout markers.
template<class Apply, class Precondition>
shared_ptr<native_csf::Vector> solve_native_fgmres(
    const shared_ptr<native_csf::Vector>& source, int budget, double tolerance,
    double lambda, size_t ndet, Apply apply, Precondition precond,
    const int nclosed, const int nact, const int nvirt,
    const Matrix& refs, const bool project_all,
    shared_ptr<const native_csf::Vector>* exact_sol_img_out = nullptr) {
  using Clock = chrono::steady_clock;
  const int states = source->second()->mdim();
  if (budget < 3 || !(tolerance > 0) || !std::isfinite(tolerance) || !states || !ndet || !(lambda > 0) || !std::isfinite(lambda))
    throw invalid_argument("invalid native CSF response parameters");

  const size_t orb_size = source->first()->size();
  const size_t ci_size = source->second()->size();
  const size_t imax = static_cast<size_t>(numeric_limits<int>::max());
  if (orb_size == 0 || orb_size > imax || ci_size > imax || orb_size > imax - ci_size) {
    return native_csf::solve(source, budget, tolerance, lambda, ndet, apply, precond);
  }
  const size_t n_dim = orb_size + ci_size;
  const int i_n = static_cast<int>(n_dim);
  const int i_orb = static_cast<int>(orb_size);
  const int i_ci = static_cast<int>(ci_size);
  const double c_orb = 1.0 / std::sqrt(static_cast<double>(orb_size));
  const double c_ci = lambda / std::sqrt(static_cast<double>(ndet) * static_cast<double>(states));
  const double c_bound = std::hypot(c_orb, c_ci);

  auto measure_flat = [&](const double* r, double& o_rms, double& c_rms) {
    const double o_n2 = ddot_(i_orb, r, 1, r, 1);
    const double c_n2 = (ci_size > 0) ? ddot_(i_ci, r + orb_size, 1, r + orb_size, 1) : 0.0;
    o_rms = std::sqrt(std::max(0.0, o_n2)) * c_orb;
    c_rms = std::sqrt(std::max(0.0, c_n2)) * c_ci;
    if (!std::isfinite(o_rms + c_rms)) throw runtime_error("nonfinite native CSF residual");
    return o_rms + c_rms;
  };
  auto measure_vec = [&](const native_csf::Vector& r, double& o_rms, double& c_rms) {
    o_rms = r.first()->rms();
    c_rms = lambda * r.second()->norm() / std::sqrt(static_cast<double>(ndet) * static_cast<double>(states));
    if (!std::isfinite(o_rms + c_rms)) throw runtime_error("nonfinite native CSF residual");
    return o_rms + c_rms;
  };

  auto solution = source->clone();
  solution->zero();
  vector<double> sol_flat(n_dim, 0.0);
  auto defect = source->copy();
  double orb_rms = 0.0, ci_rms = 0.0;
  double cur_rms = measure_vec(*defect, orb_rms, ci_rms);

  const size_t pair_bytes = std::max<size_t>(1, 2 * n_dim * sizeof(double));
  const size_t m_mem = std::max<size_t>(8, (256ULL * 1024ULL * 1024ULL) / pair_bytes);
  const int max_restart = static_cast<int>(std::min<size_t>(64, m_mem));

  auto trial_vec = source->clone();
  vector<double> V_mat, Z_mat, w_buf(n_dim), r_est(n_dim), H, cs, sn, g, dh, q_res;
  int steps = 0, cycles = 0;
  double audits_s = 0.0;

  while (cur_rms >= tolerance && budget - steps - cycles >= 2) {
    const double start_rms = cur_rms;
    ++cycles;
    const int avail = budget - steps - cycles;
    const int m_max = std::max<int>(1, std::min<int>(avail, max_restart));
    const int ldH = m_max + 1;

    V_mat.resize(n_dim * static_cast<size_t>(m_max + 1));
    Z_mat.resize(n_dim * static_cast<size_t>(m_max));
    H.assign(static_cast<size_t>(ldH) * static_cast<size_t>(m_max), 0.0);
    cs.assign(static_cast<size_t>(m_max), 0.0);
    sn.assign(static_cast<size_t>(m_max), 0.0);
    g.assign(static_cast<size_t>(m_max + 1), 0.0);
    dh.resize(static_cast<size_t>(m_max + 1));

    // r0 = -defect, solve A (delta_x) = r0 so (defect + A delta_x) = 0
    double* v0 = V_mat.data();
    pack_zsub_part(*defect->first(), v0);
    pack_zsub_part(*defect->second(), v0 + orb_size);
    dscal_(i_n, -1.0, v0, 1);
    const double beta = std::sqrt(std::max(0.0, ddot_(i_n, v0, 1, v0, 1)));
    if (!(beta > 1.0e-30) || !std::isfinite(beta)) break;
    dscal_(i_n, 1.0 / beta, v0, 1);
    g[0] = beta;

    int local = 0, m_done = 0;
    double inner_rms = start_rms;
    for (int j = 0; j < m_max; ++j) {
      const double* vj = V_mat.data() + static_cast<size_t>(j) * n_dim;
      unpack_zsub_part(vj, *trial_vec->first());
      unpack_zsub_part(vj + orb_size, *trial_vec->second());
      precond(trial_vec);

      double* zj = Z_mat.data() + static_cast<size_t>(j) * n_dim;
      pack_zsub_part(*trial_vec->first(), zj);
      pack_zsub_part(*trial_vec->second(), zj + orb_size);
      const double z_norm = std::sqrt(std::max(0.0, ddot_(i_n, zj, 1, zj, 1)));
      if (!(z_norm > 1.0e-30) || !std::isfinite(z_norm)) break;
      const double inv_zn = 1.0 / z_norm;
      dscal_(i_n, inv_zn, zj, 1);
      trial_vec->scale(inv_zn);

      auto sigma_vec = apply(trial_vec);
      ++local;
      ++steps;
      pack_zsub_part(*sigma_vec->first(), w_buf.data());
      pack_zsub_part(*sigma_vec->second(), w_buf.data() + orb_size);
      const double w_orig = std::sqrt(std::max(0.0, ddot_(i_n, w_buf.data(), 1, w_buf.data(), 1)));

      // Two-pass CGS2 BLAS-2 Arnoldi orthogonalization against V[:, 0..j]
      double* h_col = H.data() + static_cast<size_t>(j) * static_cast<size_t>(ldH);
      const int ncols = j + 1;
      dgemv_("T", i_n, ncols, 1.0, V_mat.data(), i_n, w_buf.data(), 1, 0.0, h_col, 1);
      dgemv_("N", i_n, ncols, -1.0, V_mat.data(), i_n, h_col, 1, 1.0, w_buf.data(), 1);
      dgemv_("T", i_n, ncols, 1.0, V_mat.data(), i_n, w_buf.data(), 1, 0.0, dh.data(), 1);
      dgemv_("N", i_n, ncols, -1.0, V_mat.data(), i_n, dh.data(), 1, 1.0, w_buf.data(), 1);
      for (int i = 0; i <= j; ++i) h_col[i] += dh[i];

      const double h_next = std::sqrt(std::max(0.0, ddot_(i_n, w_buf.data(), 1, w_buf.data(), 1)));
      const bool happy = !(h_next > 1.0e-14 * std::max(1.0, w_orig)) || !std::isfinite(h_next);
      double* v_next = V_mat.data() + static_cast<size_t>(j + 1) * n_dim;
      if (!happy) {
        h_col[j + 1] = h_next;
        std::copy_n(w_buf.data(), n_dim, v_next);
        dscal_(i_n, 1.0 / h_next, v_next, 1);
      } else {
        h_col[j + 1] = 0.0;
        std::fill_n(v_next, n_dim, 0.0);
      }

      // Apply previous Givens rotations and annihilate h_col[j + 1]
      for (int i = 0; i < j; ++i) {
        const double t0 = cs[i] * h_col[i] + sn[i] * h_col[i + 1];
        const double t1 = -sn[i] * h_col[i] + cs[i] * h_col[i + 1];
        h_col[i] = t0;
        h_col[i + 1] = t1;
      }
      const double r_giv = std::hypot(h_col[j], h_col[j + 1]);
      if (r_giv > 0.0) {
        cs[j] = h_col[j] / r_giv;
        sn[j] = h_col[j + 1] / r_giv;
      } else {
        cs[j] = 1.0;
        sn[j] = 0.0;
      }
      h_col[j] = cs[j] * h_col[j] + sn[j] * h_col[j + 1];
      h_col[j + 1] = 0.0;
      const double g_next = -sn[j] * g[j];
      g[j] = cs[j] * g[j];
      g[j + 1] = g_next;
      m_done = j + 1;

      const double est_nrm = std::fabs(g[j + 1]);
      inner_rms = c_bound * est_nrm;
      if (happy || inner_rms < 2.2 * tolerance) {
        // Reconstruct exact Arnoldi residual vector via inverse Givens (O(j) + 1 BLAS-2 dgemv_)
        q_res.assign(static_cast<size_t>(j + 2), 0.0);
        q_res[j + 1] = g[j + 1];
        for (int i = j; i >= 0; --i) {
          const double a = q_res[i];
          const double b = q_res[i + 1];
          q_res[i] = cs[i] * a - sn[i] * b;
          q_res[i + 1] = sn[i] * a + cs[i] * b;
        }
        dgemv_("N", i_n, j + 2, 1.0, V_mat.data(), i_n, q_res.data(), 1, 0.0, r_est.data(), 1);
        double eo = 0.0, ec = 0.0;
        inner_rms = measure_flat(r_est.data(), eo, ec);
        if (happy || inner_rms < 0.9 * tolerance) break;
      }
    }

    if (m_done == 0) break;

    vector<double> y(static_cast<size_t>(m_done), 0.0);
    for (int i = m_done - 1; i >= 0; --i) {
      double rhs_i = g[i];
      for (int k = i + 1; k < m_done; ++k)
        rhs_i -= H[static_cast<size_t>(i) + static_cast<size_t>(k) * static_cast<size_t>(ldH)] * y[k];
      const double diag = H[static_cast<size_t>(i) + static_cast<size_t>(i) * static_cast<size_t>(ldH)];
      y[i] = (std::fabs(diag) > 1.0e-30) ? (rhs_i / diag) : 0.0;
    }
    dgemv_("N", i_n, m_done, 1.0, Z_mat.data(), i_n, y.data(), 1, 1.0, sol_flat.data(), 1);
    unpack_zsub_part(sol_flat.data(), *solution->first());
    unpack_zsub_part(sol_flat.data() + orb_size, *solution->second());
    solution->first()->antisymmetrize();
    purify_orb_mat(*solution->first(), nclosed, nact, nvirt);
    project_native_ci_fast(*solution->second(), refs, project_all);
    pack_zsub_part(*solution->first(), sol_flat.data());
    pack_zsub_part(*solution->second(), sol_flat.data() + orb_size);

    const auto begin = Clock::now();
    auto img = apply(solution);
    defect = img->copy();
    *defect += *source;
    cur_rms = measure_vec(*defect, orb_rms, ci_rms);
    audits_s += chrono::duration<double>(Clock::now() - begin).count();
    if (exact_sol_img_out) *exact_sol_img_out = img;
    std::printf("Z_NATIVE_CYCLE cycle=%d inner_steps=%d start_rms=%.16e inner_rms=%.16e true_orbital=%.16e true_ci=%.16e\n",
                cycles, local, start_rms, inner_rms, orb_rms, ci_rms);
    std::fflush(stdout);
  }

  const bool converged = cur_rms < tolerance;
  std::printf("Z_NATIVE_RESIDUAL threshold=%.16e orbital_rms=%.16e scaled_ci_rms=%.16e iterations=%d audits=%d audit_seconds=%.6f converged=%d\n",
              tolerance, orb_rms, ci_rms, steps, cycles, audits_s, int(converged));
  if (!converged) throw runtime_error("native CSF response exceeded the Hessian action budget");
  return solution;
}

struct NativeZRefCache {
  shared_ptr<const csf_rdm4::Table> table;
  shared_ptr<const csf_sigma::Operator> op;
  shared_ptr<const Matrix> refs;
  vector<vector<double>> reference;
  vector<vector<double>> pairs;
  vector<double> hdiag;
};

const casopt::ZThcTerm1Cache*& active_zthc_term1() {
  static thread_local const casopt::ZThcTerm1Cache* ptr = nullptr;
  return ptr;
}

struct ScopedZThcTerm1 {
  const casopt::ZThcTerm1Cache* prev;
  explicit ScopedZThcTerm1(const casopt::ZThcTerm1Cache* cur) : prev(active_zthc_term1()) {
    active_zthc_term1() = cur;
  }
  ~ScopedZThcTerm1() { active_zthc_term1() = prev; }
};

struct ScopedMemberZOrbCache {
  const ZOrbitalCache*& cache_slot;
  ZOrbitalWork*& work_slot;
  const ZOrbitalCache* prev_cache;
  ZOrbitalWork* prev_work;
  ScopedMemberZOrbCache(const ZOrbitalCache*& cslot, ZOrbitalWork*& wslot,
                        const ZOrbitalCache* cur_c, ZOrbitalWork* cur_w)
      : cache_slot(cslot), work_slot(wslot), prev_cache(cslot), prev_work(wslot) {
    cache_slot = cur_c;
    work_slot = cur_w;
  }
  ~ScopedMemberZOrbCache() {
    cache_slot = prev_cache;
    work_slot = prev_work;
  }
  ScopedMemberZOrbCache(const ScopedMemberZOrbCache&) = delete;
  ScopedMemberZOrbCache& operator=(const ScopedMemberZOrbCache&) = delete;
};

// E_ij acting on a real CI vector. Each orbital column has a unique writer.
void add_z_excitation(const Determinants& det, const int i, const int j, const double* ci, double* out) {
  const size_t lb = det.lenb(), la = det.lena();
  for (const auto& link : det.phia(i,j)) {
    const double* src = ci + link.target*lb;
    double* dst = out + link.source*lb;
    for (size_t b = 0; b < lb; ++b) dst[b] += link.sign * src[b];
  }
  const auto& beta = det.phib(i,j);
  for (size_t a = 0; a < la; ++a) {
    const double* src = ci + a*lb;
    double* dst = out + a*lb;
    for (const auto& link : beta) dst[link.source] += link.sign * src[link.target];
  }
}

bool z_option(const char* name) {
  const auto& cfg = casopt::active_config();
  if (!cfg.enabled) return false;
  const std::string k(name);
  if (k == "BAGEL_Z_PROFILE") return cfg.z_profile;
  if (k == "BAGEL_Z_CSF_ROW_PROFILE") return cfg.z_csf_row_profile;
  if (k == "BAGEL_Z_CSF_CHECK") return cfg.z_csf_check;
  if (k == "BAGEL_Z_REFINE") return cfg.z_refine;
  if (k == "BAGEL_Z_CSF_KRYLOV") return cfg.z_csf_krylov;
  if (k == "BAGEL_Z_RESPONSE_CACHE") return cfg.z_response_cache;
  if (k == "BAGEL_Z_KH_CACHE") return cfg.z_kh_cache;
  if (k == "BAGEL_Z_VERIFY_RESIDUAL") return cfg.z_verify_residual;
  return false;
}

size_t csf_sigma_tile() {
  return casopt::active_config().z_csf_row_tile;
}

size_t trial_workspace_budget() {
  return casopt::active_config().z_trial_max_bytes;
}

tuple<shared_ptr<RDM<1>>,shared_ptr<RDM<2>>> response_rdms(const Matrix& gram, int n, bool packed_sum) {
  const int q = n*(n+1)/2;
  auto one = make_shared<RDM<1>>(n);
  auto two = make_shared<RDM<2>>(n);
  for (int j = 0; j < n; ++j)
    for (int i = 0; i < n; ++i)
      one->element(i,j) = gram.element(j+i*n, q); // <Z|E_ij|C> = <E_ji Z|C>.
  for (int l = 0; l < n; ++l)
    for (int k = 0; k < n; ++k) {
      const int h = max(k,l);
      const double* raw = gram.element_ptr(0, min(k,l)+h*(h+1)/2);
      const double scale = packed_sum && k != l ? 0.5 : 1.0;
      for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
          // Normal ordering for both (kl) and (lk) with exactly the same 1/2 weights.
          double v = scale * raw[j+i*n];
          if (j == k) v -= 0.5 * one->element(i,l);
          if (j == l) v -= 0.5 * one->element(i,k);
          two->element(i,j,k,l) = v;
        }
    }
  return make_tuple(one,two);
}

// Scope every cache to this reference and this solve. The fixed packed columns
// carry no state weights, so they can serve both Htilde*C and the density Gram.
class ZCSFAction {
  shared_ptr<const csf_rdm4::Table> table_;
  shared_ptr<const csf_sigma::Operator> op_;
  const int n_;
  vector<double> weights_;
  vector<vector<double>> reference_, pairs_;
  vector<double> ordered_, packed_, work_, image_;
  bool fixed_singlet_ = true;
  size_t row_tile_ = csf_sigma_tile();
  bool profile_sigma_ = z_option("BAGEL_Z_CSF_ROW_PROFILE");
  csf_sigma::ApplyTiming fixed_timing_, trial_timing_;
public:
  bool check;
  size_t fixed_states=0, trial_states=0, density_states=0, fallback_fixed=0, fallback_trial=0;
  size_t check_fixed=0, check_trial=0;
  double fixed_residual=0, trial_residual=0, check_abs=0, check_rel=0;
  double fixed_secs=0, trial_secs=0;

  ZCSFAction(const char* path, const Dvec& ref, vector<double> weights)
    : table_(csf_rdm4::load(path,ref.det()->norb(),ref.det()->nelea(),ref.det()->neleb(),ref.det()->size())),
      op_(csf_sigma::cached_operator(table_)), n_(ref.det()->norb()), weights_(std::move(weights)), reference_(ref.ij()), pairs_(ref.ij()),
      check(z_option("BAGEL_Z_CSF_CHECK")) {
    if (ref.ij()!=weights_.size()) throw invalid_argument("Z CSF weights disagree with reference roots");
    for (size_t i=0; i<ref.ij(); ++i) {
      const double r=op_->project(ref.data(i)->data(),reference_[i]);
      fixed_residual=std::max(fixed_residual,r);
      if (!(r<=1.e-8)) fixed_singlet_=false;
    }
    if (fixed_singlet_)
      for (size_t i=0; i<ref.ij(); ++i) op_->prepare(reference_[i],pairs_[i]);
  }

  shared_ptr<Dvec> fixed_sigma(const Dvec& ref, const MOFile& jop) {
    if (!fixed_singlet_) { fallback_fixed+=ref.ij(); return nullptr; }
    const auto start=chrono::steady_clock::now();
    auto result=ref.clone();
    for (size_t i=0; i<ref.ij(); ++i) {
      op_->apply(pairs_[i],jop,work_,image_,row_tile_,profile_sigma_ ? &fixed_timing_ : nullptr);
      op_->expand(image_,result->data(i)->data());
    }
    fixed_states+=ref.ij();
    fixed_secs+=chrono::duration<double>(chrono::steady_clock::now()-start).count();
    return result;
  }

  // A mixed-spin batch is routed back to the determinant solver. This preserves
  // nonsinglet components when its trial space spans more than the target sector.
  bool trial_action(const Dvec& z, const MOFile* jop, shared_ptr<Dvec>& result,
                    shared_ptr<RDM<1>>& one, shared_ptr<RDM<2>>& two) {
    const auto start=chrono::steady_clock::now();
    vector<vector<double>> trial(z.ij());
    bool singlet=fixed_singlet_;
    for (size_t i=0; singlet && i<z.ij(); ++i) {
      const double r=op_->project(z.data(i)->data(),trial[i]);
      trial_residual=std::max(trial_residual,r);
      singlet = r<=1.e-8;
    }
    if (!singlet) {
      if (jop) fallback_trial+=z.ij();
      return false;
    }
    const int nr=table_->ncsf(), p=n_*n_, q=n_*(n_+1)/2;
    Matrix gram(p,q+1,true);
    packed_.resize(size_t(nr)*q);
    if (jop) result=z.clone();
    for (size_t i=0; i<z.ij(); ++i) {
      table_->first(trial[i],ordered_);
      const double beta=i ? 1.0 : 0.0;
      dgemm_("T","N",p,q,nr,weights_[i],ordered_.data(),nr,pairs_[i].data(),nr,beta,gram.data(),p);
      dgemv_("T",nr,p,weights_[i],ordered_.data(),nr,reference_[i].data(),1,beta,gram.element_ptr(0,q),1);
      if (jop) {
        z_trial_plan::project(n_,nr,ordered_.data(),packed_.data());
        op_->apply(packed_,*jop,work_,image_,row_tile_,profile_sigma_ ? &trial_timing_ : nullptr);
        op_->expand(image_,result->data(i)->data());
      }
    }
    tie(one,two)=response_rdms(gram,n_,true);
    if (jop) {
      trial_states+=z.ij();
      density_states+=z.ij();
      trial_secs+=chrono::duration<double>(chrono::steady_clock::now()-start).count();
    }
    return true;
  }

  void compare(const Dvec& candidate, const Dvec& gold, size_t& checked) {
    for (size_t i=0; i<candidate.ij(); ++i) {
      const auto actual=candidate.data(i), expected=gold.data(i);
      double error=0, norm=0;
      for (size_t k=0; k<actual->size(); ++k) {
        const double d=actual->data()[k]-expected->data()[k];
        error+=d*d;
        norm+=expected->data()[k]*expected->data()[k];
        check_abs=std::max(check_abs,std::abs(d));
      }
      check_rel=std::max(check_rel,std::sqrt(error)/std::max(1.e-300,std::sqrt(norm)));
      if (!(std::sqrt(error)<=1.e-8*std::max(1.0,std::sqrt(norm))))
        throw runtime_error("Z CSF Hamiltonian disagrees with determinant action");
    }
    checked+=candidate.ij();
  }

  void report(ostream& out, size_t iterations) const {
    if (profile_sigma_) {
      out << scientific << setprecision(9)
          << "Z_CSF_ROW_TIMING tile=" << row_tile_
          << " fixed_calls=" << fixed_timing_.calls << " trial_calls=" << trial_timing_.calls
          << " fixed_gemm_s=" << fixed_timing_.gemm_seconds << " trial_gemm_s=" << trial_timing_.gemm_seconds
          << " fixed_reduce_s=" << fixed_timing_.reduce_seconds << " trial_reduce_s=" << trial_timing_.reduce_seconds << '\n';
    }
    out << scientific << setprecision(9)
        << "Z_CSF_COUNTS iterations=" << iterations << " fixed_states=" << fixed_states
        << " trial_states=" << trial_states << " density_states=" << density_states
        << " fallback_fixed=" << fallback_fixed << " fallback_trial=" << fallback_trial
        << " check_fixed=" << check_fixed << " check_trial=" << check_trial
        << " check_max_abs=" << check_abs << " check_max_rel_l2=" << check_rel
        << " max_fixed_projection=" << fixed_residual << " max_trial_projection=" << trial_residual
        << " fixed_seconds=" << fixed_secs << " trial_with_density_seconds=" << trial_secs << '\n';
  }
};

} // namespace

// Immutable reference-only DF cache for complete_orbital_sigma and compute_amat_from_rdms.
// Safe to share read-only across Force & NACME targets within a CPCASSCFSharedContext.
struct bagel::ZOrbitalCache {
  bool ready = false;
  size_t naux = 0, nbasis = 0, nmobasis = 0, nocca = 0;
  int nclosed = 0, nact = 0;
  bool rdm1_natural = true;
  size_t tmp01_bm = 0; // L3-resident mu-slab width for orb_tmp01

  // Reference RDMs cached for fused a-slab orb_fullz
  vector<double> rdm1_av_vec; // (nact * nact)
  vector<double> rdm2_av_vec; // (nact^2 * nact^2)

  // For complete_orbital_sigma (orb_tmp01)
  shared_ptr<const DFFullDist> fulld;
  shared_ptr<const DFFullDist> fulld_J;
  shared_ptr<const Matrix> M0; // halfj_->form_2index(fulld, 2.0), (nbasis x nocca)

  // For orb_4idx (active + closed-active slices of fullb)
  vector<double> fb_aa; // (naux x nact*nact)
  vector<double> fb_tr; // (naux)
  vector<double> fb_ca; // (naux*nclosed x nact), fb(D, k, nclosed+a)
  vector<double> fb_ac; // (naux*nclosed x nact), fb(D, nclosed+a, k)

  // For compute_amat_from_rdms (direct J^-1/2 identity using halfj_ & fullb: ZERO apply_JJ / compute_half_transform!)
  shared_ptr<const Matrix> core_fock_act; // coeff_^T * core_fock * acoeff (nmobasis x nact)
  vector<double> hj_act;                  // (naux*nact x nbasis), halfj_(D, nclosed+a, mu)
  vector<double> fb_ai;                   // (naux*nact x nclosed), fullb(D, nclosed+a, i)

  void init(const Geometry& geom, const Reference& ref, const Matrix& coeff,
            const shared_ptr<const DFHalfDist>& halfj, const shared_ptr<const DFFullDist>& fullb,
            const shared_ptr<const FCI>& fci) {
    if (mpi__->size() != 1 || !geom.df() || geom.df()->block().size() != 1
        || !halfj || halfj->block().size() != 1 || !fullb || fullb->block().size() != 1)
      return;
    naux = geom.df()->block(0)->asize();
    nbasis = geom.df()->block(0)->b1size();
    nmobasis = coeff.mdim();
    nocca = ref.nocc();
    nclosed = ref.nclosed();
    nact = ref.nact();
    const size_t imax = static_cast<size_t>(numeric_limits<int>::max());
    if (naux == 0 || nbasis == 0 || nocca == 0 ||
        nbasis > imax || nmobasis > imax || nocca > imax ||
        naux > imax / nbasis || naux > imax / nocca ||
        (nact > 0 && naux > imax / static_cast<size_t>(nact)) ||
        (nclosed > 0 && naux > imax / static_cast<size_t>(nclosed)) ||
        geom.df()->block(0)->b2size() != nbasis || halfj->block(0)->asize() != naux ||
        fullb->block(0)->asize() != naux || halfj->block(0)->b1size() != nocca ||
        halfj->block(0)->b2size() != nbasis || fullb->block(0)->b1size() != nocca ||
        fullb->block(0)->b2size() != nocca)
      return;

    // Choose L3-resident mu-slab width so P_slab (naux * bm * nocca) <= 24 MiB
    // (keeps Oxazole 12.4 MiB as 1 single slab while tiling TZ / TPE-aug-cc-pvdz in L3).
    const size_t col_bytes = std::max<size_t>(1, naux * nocca * sizeof(double));
    tmp01_bm = std::max<size_t>(4, (24ULL * 1024ULL * 1024ULL) / col_bytes);
    tmp01_bm = std::max<size_t>(1, std::min(tmp01_bm, nbasis));

    shared_ptr<RDM<1>> rdm1_av = nact ? ref.rdm1_av()->copy() : nullptr;
    shared_ptr<RDM<2>> rdm2_av = nact ? ref.rdm2_av()->copy() : nullptr;
    if (nact > 0) {
      const size_t na = static_cast<size_t>(nact);
      const size_t na2 = na * na;
      rdm1_av_vec.assign(rdm1_av->data(), rdm1_av->data() + na2);
      rdm2_av_vec.assign(rdm2_av->data(), rdm2_av->data() + na2 * na2);
      const double a = ddot_(static_cast<int>(na2), rdm1_av_vec.data(), 1, rdm1_av_vec.data(), 1);
      double sum = 0.0;
      for (int i = 0; i < nact; ++i)
        sum += rdm1_av_vec[i + na * i] * rdm1_av_vec[i + na * i];
      rdm1_natural = (std::fabs(a - sum) <= numerical_zero__ * 100.0);
    }

    fulld = nact ? fullb->apply_2rdm(*rdm2_av, *rdm1_av, nclosed, nact) : fullb->apply_closed_2RDM();
    if (naux * nocca <= static_cast<size_t>(numeric_limits<int>::max()) &&
        nbasis <= static_cast<size_t>(numeric_limits<int>::max()) &&
        nocca <= static_cast<size_t>(numeric_limits<int>::max())) {
      auto m0 = make_shared<Matrix>(nbasis, nocca);
      if (naux > 0 && nbasis > 0 && nocca > 0) {
        dgemm_("T", "N", static_cast<int>(nbasis), static_cast<int>(nocca), static_cast<int>(naux * nocca),
               2.0, halfj->block(0)->data(), static_cast<int>(naux * nocca),
               fulld->block(0)->data(), static_cast<int>(naux * nocca),
               0.0, m0->data(), static_cast<int>(nbasis));
      }
      M0 = m0;
    } else {
      M0 = halfj->form_2index(fulld, 2.0);
    }
    fulld_J = apply_J_full_fast(fulld);

    if (nact > 0) {
      const size_t na = static_cast<size_t>(nact);
      const size_t nc = static_cast<size_t>(nclosed);
      const double* fb = fullb->block(0)->data();
      fb_aa.resize(naux * na * na);
      for (int i = 0; i < nact; ++i)
        for (int j = 0; j < nact; ++j)
          copy_n(fb + naux * ((nc + j) + nocca * (nc + i)), naux,
                 fb_aa.data() + naux * (static_cast<size_t>(j) + na * static_cast<size_t>(i)));
      fb_tr.assign(naux, 0.0);
      for (int k = 0; k < nclosed; ++k)
        blas::ax_plus_y_n(1.0, fb + naux * (static_cast<size_t>(k) + nocca * static_cast<size_t>(k)), naux, fb_tr.data());
      fb_ca.resize(naux * nc * na);
      fb_ac.resize(naux * nc * na);
      fb_ai.resize(naux * na * nc);
      for (int a = 0; a < nact; ++a)
        for (int k = 0; k < nclosed; ++k) {
          copy_n(fb + naux * (static_cast<size_t>(k) + nocca * (nc + a)), naux,
                 fb_ca.data() + naux * (static_cast<size_t>(k) + nc * static_cast<size_t>(a)));
          copy_n(fb + naux * ((nc + a) + nocca * static_cast<size_t>(k)), naux,
                 fb_ac.data() + naux * (static_cast<size_t>(k) + nc * static_cast<size_t>(a)));
          copy_n(fb + naux * ((nc + a) + nocca * static_cast<size_t>(k)), naux,
                 fb_ai.data() + naux * (static_cast<size_t>(a) + na * static_cast<size_t>(k)));
        }

      const MatView acoeff = coeff.slice(nclosed, nclosed + nact);
      core_fock_act = make_shared<Matrix>(coeff % (*fci->jop()->core_fock() * acoeff));

      hj_act.resize(naux * na * nbasis);
      const double* hj = halfj->block(0)->data();
      const size_t act_col = naux * na;
      const size_t full_col = naux * nocca;
      for (size_t mu = 0; mu < nbasis; ++mu)
        copy_n(hj + naux * nc + mu * full_col, act_col, hj_act.data() + mu * act_col);
    }
    ready = true;
  }
};

// Per-solve mutable scratch buffers for ZOrbitalCache (never shared across solves).
struct bagel::ZOrbitalWork {
  vector<double> P_slab;        // (naux * tmp01_bm * nocca) <= 24 MiB
  vector<double> fullz_buf_all; // (nth * nbasis * nocca)
  vector<double> fz_aa;
  vector<double> fz_tr;
  vector<double> fz_ca;
  vector<double> amat_fulld;
  vector<double> amat_tmp_act;
  vector<double> amat_tmp0;
  vector<double> amat_tmp_cn;
  vector<double> halfd_work;

  void prepare(const ZOrbitalCache& zc) {
    if (!zc.ready) return;
    P_slab.resize(zc.naux * zc.tmp01_bm * zc.nocca);
    const size_t nth = static_cast<size_t>(std::max(1, ::bagel::thread_budget::total_threads()));
    fullz_buf_all.resize(nth * zc.nbasis * zc.nocca);
    if (zc.nact > 0) {
      const size_t na = static_cast<size_t>(zc.nact);
      const size_t nc = static_cast<size_t>(zc.nclosed);
      fz_aa.resize(zc.naux * na * na);
      fz_tr.resize(zc.naux);
      fz_ca.resize(zc.naux * nc * na);
      amat_fulld.resize(zc.naux * na * na);
      amat_tmp_act.resize(zc.nbasis * na);
      if (zc.nclosed > 0) {
        amat_tmp0.resize(zc.naux);
        amat_tmp_cn.resize(nc * zc.nbasis);
        halfd_work.resize(zc.naux * na * nc);
      }
    }
  }
};

// Object-scoped cache shared across Force/NACME Z-CASSCF solves for the same reference.
// Holds no strong reference to halfj_ so lifetime-bound cleanup on CASPT2Grad has zero cycles.
struct bagel::CPCASSCFSharedContext {
  std::mutex mu;
  bool ref_ready = false;
  weak_ptr<const Geometry> geom_key;
  weak_ptr<const Reference> ref_key;
  weak_ptr<const Matrix> coeff_key;
  weak_ptr<const DFHalfDist> halfj_key;
  weak_ptr<const FCI_base> fci_native_key;
  weak_ptr<const Dvec> civector_key;

  // Optional pre-seeded fullb from CASPT2Grad::compute_Y (fullo == fullb)
  weak_ptr<const DFHalfDist> seeded_halfj_key;
  weak_ptr<const Matrix> seeded_coeff_key;
  shared_ptr<const DFFullDist> seeded_fullb;

  // Constructor-level reference objects
  shared_ptr<FCI> fci;
  shared_ptr<const Dvec> civector; // decoupled compressed copy (never aliased to fci->cc_)
  shared_ptr<const Matrix> qvec;
  shared_ptr<const Determinants> detex;

  // Solve-setup reference objects
  shared_ptr<const DFFullDist> fullb;
  shared_ptr<const DFHalfDist> halfjj;
  shared_ptr<const Matrix> orb_denom;
  shared_ptr<const Matrix> fock;
  shared_ptr<const Matrix> fockinact;
  shared_ptr<const Dvec> ci_denom_unscaled;
  shared_ptr<const Matrix> cinv;
  shared_ptr<const Matrix> rdm1_occ;

  // Immutable orbital DF cache
  shared_ptr<const ZOrbitalCache> zorb_cache;

  // Immutable CI caches
  shared_ptr<const NativeZRefCache> native_ref_cache;
  shared_ptr<const ZResponseDensity> det_response_cache;
  shared_ptr<const KHReferenceExcitations> det_kh_cache;

  // Bounded recycled Krylov subspaces
  ZSubspaceCache<PairFile<Matrix, Matrix>> recycle_native;
  ZSubspaceCache<PairFile<Matrix, Dvec>> recycle_det;

  bool matches_ref(const shared_ptr<const Geometry>& geom,
                   const shared_ptr<const Reference>& ref,
                   const shared_ptr<const Matrix>& coeff,
                   const shared_ptr<const DFHalfDist>& halfj,
                   const shared_ptr<FCI_base>& fci_native,
                   const shared_ptr<const Dvec>& civector) const {
    return ref_ready
        && weak_same_owner(geom_key, geom)
        && weak_same_owner(ref_key, ref)
        && weak_same_owner(coeff_key, coeff)
        && weak_same_owner(halfj_key, halfj)
        && ((!fci_native && fci_native_key.expired()) || weak_same_owner(fci_native_key, fci_native))
        && ((!civector && civector_key.expired()) || weak_same_owner(civector_key, civector));
  }

  void reset_ref(const shared_ptr<const Geometry>& geom,
                 const shared_ptr<const Reference>& ref,
                 const shared_ptr<const Matrix>& coeff,
                 const shared_ptr<const DFHalfDist>& halfj,
                 const shared_ptr<FCI_base>& fci_native,
                 const shared_ptr<const Dvec>& civector) {
    ref_ready = true;
    geom_key = geom;
    ref_key = ref;
    coeff_key = coeff;
    halfj_key = halfj;
    fci_native_key = fci_native;
    civector_key = civector;
    fci.reset();
    this->civector.reset();
    qvec.reset();
    detex.reset();
    fullb.reset();
    halfjj.reset();
    orb_denom.reset();
    fock.reset();
    fockinact.reset();
    ci_denom_unscaled.reset();
    cinv.reset();
    rdm1_occ.reset();
    zorb_cache.reset();
    native_ref_cache.reset();
    det_response_cache.reset();
    det_kh_cache.reset();
    recycle_native.clear();
    recycle_det.clear();
  }
};

// A reference and a trial have one CSF per row and one adiabatic root per column.
// All CI-dependent terms of the constrained Hessian use this representation.
class bagel::NativeZAction {
  shared_ptr<const NativeZRefCache> ref_cache_;
  shared_ptr<const csf_rdm4::Table> table_;
  shared_ptr<const csf_sigma::Operator> op_;
  const int n_, rows_, states_;
  vector<double> weights_;
  struct TeamScratch {
    vector<double> ordered;
    vector<double> ordered_ref;
    vector<double> packed;
    vector<double> work;
    vector<double> image;
  };
  vector<TeamScratch> team_scratch_;
  vector<vector<double>> fused_work_;
  bool fused_pending_ = false;
  const size_t tile_ = csf_sigma_tile();

  void check_shape(const Matrix& ci) const {
    if (ci.ndim()!=rows_ || ci.mdim()!=states_)
      throw invalid_argument("native CSF response matrix has incompatible dimensions");
  }

  static void choose_teams(const int n_states, const int rows, const size_t bytes_per_team,
                           int& out_teams, int& out_inner) {
    const int total_p = ::bagel::thread_budget::total_threads();
    bool in_par = false;
#ifdef _OPENMP
    in_par = (omp_in_parallel() != 0);
#endif
    // Keep large CSF workspaces (rows >= 2048 or total multi-state scratch > 24 MiB) single-team
    // L3-resident so all threads cooperate on one state's flat table_->first / dgemm_ / project_ordered /
    // op_->apply_raw without nested OpenMP barriers or L3 thrashing.
    constexpr size_t l3_budget = 24ULL * 1024 * 1024;
    if (n_states <= 1 || total_p <= 1 || in_par || rows < 64 || rows >= 2048 ||
        bytes_per_team > l3_budget / static_cast<size_t>(n_states)) {
      out_teams = 1;
      out_inner = std::max(1, total_p);
      return;
    }
    // Tiny active spaces whose total scratch fits comfortably in L3 use flat 1-level state parallelism.
    out_teams = std::min(n_states, total_p);
    out_inner = 1;
  }

  static void project_ordered(const int norb, const size_t rows, const double* ordered, double* packed, const int wt) {
    const size_t n = static_cast<size_t>(norb);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static, 1) num_threads(wt) if (wt > 1 && norb > 1 && rows >= 512)
#endif
    for (int outer = 0; outer < norb; ++outer) {
      const size_t j = static_cast<size_t>(outer);
      const size_t base = j * (j + 1) / 2;
      for (size_t i = 0; i < j; ++i) {
        const double* src0 = ordered + rows * (i + n * j);
        const double* src1 = ordered + rows * (j + n * i);
        double* dst = packed + rows * (base + i);
        for (size_t d = 0; d < rows; ++d) dst[d] = src0[d] + src1[d];
      }
      copy_n(ordered + rows * (j + n * j), rows, packed + rows * (base + j));
    }
  }

public:
  NativeZAction(shared_ptr<const NativeZRefCache> ref_cache, vector<double> weights)
    : ref_cache_(std::move(ref_cache)), table_(ref_cache_->table), op_(ref_cache_->op),
      n_(table_->norb()), rows_(table_->ncsf()),
      states_(weights.size()), weights_(std::move(weights)), team_scratch_(1) {
    if (!ref_cache_ || !ref_cache_->refs || !states_ || static_cast<int>(ref_cache_->reference.size()) != states_)
      throw invalid_argument("missing native CSF reference");
    check_shape(*ref_cache_->refs);
  }

  // Sum g_ij E_ij|C_s> directly in CSFs before applying the CI/orbital scaling.
  void add_frozen_core(Matrix& source,const Matrix& gzcore,int nclosed) {
    check_shape(source);
    const int p=n_*n_;
    vector<double> g(p);
    for (int j=0;j<n_;++j) for (int i=0;i<n_;++i)
      g[i+j*n_]=gzcore.element(i+nclosed,j+nclosed);
    int n_teams = 1, inner = 1;
    choose_teams(states_, rows_, static_cast<size_t>(rows_) * static_cast<size_t>(p) * sizeof(double),
                 n_teams, inner);
    if (static_cast<int>(team_scratch_.size()) < n_teams) team_scratch_.resize(n_teams);
    for (int t = 0; t < n_teams; ++t)
      team_scratch_[t].ordered.resize(static_cast<size_t>(rows_) * static_cast<size_t>(p));

    if (n_teams > 1) {
      ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
      #pragma omp parallel num_threads(n_teams)
#endif
      {
        LocalMKLGuard mkl_guard(true);
        ::bagel::thread_budget::ScopedWorkerBudget wb(inner);
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        TeamScratch& sc = team_scratch_[tid];
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int s = 0; s < states_; ++s) {
          if (exc.has_exception()) continue;
          exc.run([&]() {
            table_->first(ref_cache_->reference[s].data(), sc.ordered.data());
            dgemv_("N", rows_, p, 1.0, sc.ordered.data(), rows_, g.data(), 1, 1.0, source.element_ptr(0, s), 1);
          });
        }
      }
      exc.rethrow_if_any();
    } else {
      TeamScratch& sc = team_scratch_[0];
      for (int s = 0; s < states_; ++s) {
        table_->first(ref_cache_->reference[s].data(), sc.ordered.data());
        dgemv_("N", rows_, p, 1.0, sc.ordered.data(), rows_, g.data(), 1, 1.0, source.element_ptr(0, s), 1);
      }
    }
  }

  // Called with the unscaled Z in the final step.  These are the full ordered
  // <C|...|Z> densities expected by CASPT2Grad, including normal ordering.
  tuple<shared_ptr<RDM<1>>,shared_ptr<RDM<2>>> final_rdms(const Matrix& z) {
    check_shape(z);
    const int p=n_*n_;
    auto one=make_shared<RDM<1>>(n_);
    auto two=make_shared<RDM<2>>(n_);
    Matrix gram(p,p,true);

    int n_teams = 1, inner = 1;
    choose_teams(states_, rows_, 2ULL * static_cast<size_t>(rows_) * static_cast<size_t>(p) * sizeof(double),
                 n_teams, inner);
    if (static_cast<int>(team_scratch_.size()) < n_teams) team_scratch_.resize(n_teams);
    for (int t = 0; t < n_teams; ++t) {
      team_scratch_[t].ordered.resize(static_cast<size_t>(rows_) * static_cast<size_t>(p));
      team_scratch_[t].ordered_ref.resize(static_cast<size_t>(rows_) * static_cast<size_t>(p));
    }

    if (n_teams > 1) {
      vector<vector<double>> one_st(states_, vector<double>(p, 0.0));
      vector<vector<double>> gram_st(states_, vector<double>(static_cast<size_t>(p) * static_cast<size_t>(p), 0.0));
      ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
      #pragma omp parallel num_threads(n_teams)
#endif
      {
        LocalMKLGuard mkl_guard(true);
        ::bagel::thread_budget::ScopedWorkerBudget wb(inner);
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        TeamScratch& sc = team_scratch_[tid];
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int s = 0; s < states_; ++s) {
          if (exc.has_exception()) continue;
          exc.run([&]() {
            table_->first(z.element_ptr(0, s), sc.ordered.data());
            table_->first(ref_cache_->reference[s].data(), sc.ordered_ref.data());
            dgemv_("T", rows_, p, weights_[s], sc.ordered.data(), rows_, ref_cache_->reference[s].data(), 1, 0.0, one_st[s].data(), 1);
            dgemm_("T", "N", p, p, rows_, weights_[s], sc.ordered_ref.data(), rows_, sc.ordered.data(), rows_, 0.0, gram_st[s].data(), p);
          });
        }
      }
      exc.rethrow_if_any();
      for (int s = 0; s < states_; ++s) {
        blas::ax_plus_y_n(1.0, one_st[s].data(), p, one->data());
        blas::ax_plus_y_n(1.0, gram_st[s].data(), static_cast<size_t>(p) * static_cast<size_t>(p), gram.data());
      }
    } else {
      TeamScratch& sc = team_scratch_[0];
      for (int s = 0; s < states_; ++s) {
        table_->first(z.element_ptr(0, s), sc.ordered.data());
        table_->first(ref_cache_->reference[s].data(), sc.ordered_ref.data());
        const double beta = s ? 1.0 : 0.0;
        dgemv_("T", rows_, p, weights_[s], sc.ordered.data(), rows_, ref_cache_->reference[s].data(), 1, beta, one->data(), 1);
        dgemm_("T", "N", p, p, rows_, weights_[s], sc.ordered_ref.data(), rows_, sc.ordered.data(), rows_, beta, gram.data(), p);
      }
    }
    for (int l=0;l<n_;++l) for (int k=0;k<n_;++k)
      for (int j=0;j<n_;++j) for (int i=0;i<n_;++i)
        two->element(i,j,k,l)=gram.element(j+i*n_,k+l*n_)-(j==k ? one->element(i,l) : 0.0);
    return make_tuple(one,two);
  }

  // <Z|E_ij(S_A)|C> supplies the orbital image. When h != nullptr and total fused work <= 192 MiB,
  // defer the sparse CSR reduction and fuse it linearly with finish_ci() so only ONE CSR reduction
  // pass executes per iteration instead of two (exact 50% reduction in sig_red).
  tuple<shared_ptr<RDM<1>>,shared_ptr<RDM<2>>> trial(const Matrix& z, const MOFile* h, shared_ptr<Matrix>& sigma) {
    check_shape(z);
    const int p=n_*n_, q=n_*(n_+1)/2;
    if (h && (h->hz() || h->sizeij() != static_cast<int>(op_->pairs())))
      throw invalid_argument("incompatible CSF sigma pairs or integral layout");
    Matrix gram(p,q+1,true);
    if (h)
      sigma=make_shared<Matrix>(rows_,states_,true);
    const bool prof = zprof().enabled;
    const size_t rp_bytes = static_cast<size_t>(rows_) * static_cast<size_t>(p) * sizeof(double);
    const size_t rq_bytes = static_cast<size_t>(rows_) * static_cast<size_t>(q) * sizeof(double);
    const size_t total_work_bytes = static_cast<size_t>(states_) * rq_bytes;
    const bool use_fused = (h != nullptr) && (total_work_bytes <= 192ULL * 1024ULL * 1024ULL);
    fused_pending_ = false;
    const size_t per_team_bytes = rp_bytes + (h ? (use_fused ? rq_bytes : 2ULL * rq_bytes) : 0ULL);

    int n_teams = 1, inner = 1;
    choose_teams(states_, rows_, per_team_bytes, n_teams, inner);
    if (static_cast<int>(team_scratch_.size()) < n_teams) team_scratch_.resize(n_teams);
    for (int t = 0; t < n_teams; ++t) {
      team_scratch_[t].ordered.resize(static_cast<size_t>(rows_) * static_cast<size_t>(p));
      if (h) {
        team_scratch_[t].packed.resize(static_cast<size_t>(rows_) * static_cast<size_t>(q));
        if (!use_fused)
          team_scratch_[t].work.resize(static_cast<size_t>(rows_) * static_cast<size_t>(q));
      }
    }
    if (use_fused) {
      if (static_cast<int>(fused_work_.size()) < states_) fused_work_.resize(states_);
      for (int s = 0; s < states_; ++s)
        fused_work_[s].resize(static_cast<size_t>(rows_) * static_cast<size_t>(q));
    }

    if (n_teams > 1) {
      const double t_all0 = prof ? znow() : 0.0;
      const size_t gsz = static_cast<size_t>(p) * static_cast<size_t>(q + 1);
      vector<vector<double>> gram_st(states_, vector<double>(gsz, 0.0));
      vector<double> t_first_s(states_, 0.0), t_gram_s(states_, 0.0), t_proj_s(states_, 0.0);
      vector<double> t_gemm_s(states_, 0.0), t_red_s(states_, 0.0);
      const double* h1_ptr = h ? h->mo1e_ptr() : nullptr;
      const double* h2_ptr = h ? h->mo2e_ptr() : nullptr;

      ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
      #pragma omp parallel num_threads(n_teams)
#endif
      {
        LocalMKLGuard mkl_guard(true);
        ::bagel::thread_budget::ScopedWorkerBudget wb(inner);
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        TeamScratch& sc = team_scratch_[tid];
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int s = 0; s < states_; ++s) {
          if (exc.has_exception()) continue;
          exc.run([&]() {
            const double t0 = prof ? znow() : 0.0;
            table_->first(z.element_ptr(0, s), sc.ordered.data());
            const double t1 = prof ? znow() : 0.0;
            dgemm_("T", "N", p, q, rows_, weights_[s], sc.ordered.data(), rows_,
                   ref_cache_->pairs[s].data(), rows_, 0.0, gram_st[s].data(), p);
            dgemv_("T", rows_, p, weights_[s], sc.ordered.data(), rows_,
                   ref_cache_->reference[s].data(), 1, 0.0, gram_st[s].data() + static_cast<size_t>(p) * q, 1);
            const double t2 = prof ? znow() : 0.0;
            if (h) {
              project_ordered(n_, static_cast<size_t>(rows_), sc.ordered.data(), sc.packed.data(), 1);
              const double t3 = prof ? znow() : 0.0;
              if (use_fused) {
                dgemv_("N", rows_, q, 1.0, sc.packed.data(), rows_, h1_ptr, 1, 0.0, sigma->element_ptr(0, s), 1);
                dgemm_("N", "N", rows_, q, q, 0.5, sc.packed.data(), rows_, h2_ptr, q, 0.0, fused_work_[s].data(), rows_);
                if (prof) {
                  t_proj_s[s] = t3 - t2;
                  t_gemm_s[s] = znow() - t3;
                }
              } else {
                csf_sigma::ApplyTiming at;
                op_->apply_raw(sc.packed, h1_ptr, h2_ptr, sc.work, sigma->element_ptr(0, s), tile_, prof ? &at : nullptr);
                if (prof) {
                  t_proj_s[s] = t3 - t2;
                  t_gemm_s[s] = at.gemm_seconds;
                  t_red_s[s] = at.reduce_seconds;
                }
              }
            }
            if (prof) {
              t_first_s[s] = t1 - t0;
              t_gram_s[s] = t2 - t1;
            }
          });
        }
      }
      exc.rethrow_if_any();
      for (int s = 0; s < states_; ++s)
        blas::ax_plus_y_n(1.0, gram_st[s].data(), gsz, gram.data());
      if (prof) {
        const double wall = znow() - t_all0;
        double sum_f = 0, sum_g = 0, sum_p = 0, sum_m = 0, sum_r = 0;
        for (int s = 0; s < states_; ++s) {
          sum_f += t_first_s[s]; sum_g += t_gram_s[s]; sum_p += t_proj_s[s];
          sum_m += t_gemm_s[s]; sum_r += t_red_s[s];
        }
        const double tot = sum_f + sum_g + sum_p + sum_m + sum_r;
        const double scf = (tot > 0.0) ? (wall / tot) : 0.0;
        zprof().trial_first += sum_f * scf;
        zprof().trial_gram += sum_g * scf;
        zprof().trial_proj += sum_p * scf;
        zprof().trial_gemm += sum_m * scf;
        zprof().trial_reduce += sum_r * scf;
      }
    } else {
      TeamScratch& sc = team_scratch_[0];
      const int wt = ::bagel::thread_budget::worker_threads();
      for (int s = 0; s < states_; ++s) {
        const double t0 = prof ? znow() : 0.0;
        table_->first(z.element_ptr(0, s), sc.ordered.data());
        const double t1 = prof ? znow() : 0.0;
        const double beta = s ? 1.0 : 0.0;
        dgemm_("T", "N", p, q, rows_, weights_[s], sc.ordered.data(), rows_,
               ref_cache_->pairs[s].data(), rows_, beta, gram.data(), p);
        dgemv_("T", rows_, p, weights_[s], sc.ordered.data(), rows_,
               ref_cache_->reference[s].data(), 1, beta, gram.element_ptr(0, q), 1);
        const double t2 = prof ? znow() : 0.0;
        if (h) {
          project_ordered(n_, static_cast<size_t>(rows_), sc.ordered.data(), sc.packed.data(), wt);
          const double t3 = prof ? znow() : 0.0;
          if (use_fused) {
            dgemv_("N", rows_, q, 1.0, sc.packed.data(), rows_, h->mo1e_ptr(), 1, 0.0, sigma->element_ptr(0, s), 1);
            dgemm_("N", "N", rows_, q, q, 0.5, sc.packed.data(), rows_, h->mo2e_ptr(), q, 0.0, fused_work_[s].data(), rows_);
            if (prof) {
              zprof().trial_proj += t3 - t2;
              zprof().trial_gemm += znow() - t3;
            }
          } else {
            csf_sigma::ApplyTiming at;
            op_->apply_raw(sc.packed, h->mo1e_ptr(), h->mo2e_ptr(), sc.work, sigma->element_ptr(0, s), tile_, prof ? &at : nullptr);
            if (prof) {
              zprof().trial_proj += t3 - t2;
              zprof().trial_gemm += at.gemm_seconds;
              zprof().trial_reduce += at.reduce_seconds;
            }
          }
        }
        if (prof) {
          zprof().trial_first += t1 - t0;
          zprof().trial_gram += t2 - t1;
        }
      }
    }
    if (use_fused) fused_pending_ = true;
    return response_rdms(gram,n_,true);
  }

  // Finish (lambda * Htilde[kappa] C + (H-E_s) Z_s) / lambda^2.
  void finish_ci(const Matrix& z, const MOFile& htilde, const FCI& fci, double core_energy,
                 double lambda, Matrix& sigma) {
    const bool do_fused = fused_pending_;
    fused_pending_ = false;
    if (htilde.hz() || htilde.sizeij() != static_cast<int>(op_->pairs()))
      throw invalid_argument("incompatible CSF sigma pairs or integral layout");
    const bool prof = zprof().enabled;
    const size_t q = op_->pairs();
    const int q_int = static_cast<int>(q);
    int n_teams = 1, inner = 1;
    choose_teams(states_, rows_, static_cast<size_t>(rows_) * (q + 1) * sizeof(double),
                 n_teams, inner);
    if (!do_fused) {
      if (static_cast<int>(team_scratch_.size()) < n_teams) team_scratch_.resize(n_teams);
      for (int t = 0; t < n_teams; ++t) {
        team_scratch_[t].work.resize(static_cast<size_t>(rows_) * q);
        team_scratch_[t].image.resize(static_cast<size_t>(rows_));
      }
    }

    if (n_teams > 1) {
      const double t_all0 = prof ? znow() : 0.0;
      vector<double> t_gemm_s(states_, 0.0), t_red_s(states_, 0.0);
      const double* h1_ptr = htilde.mo1e_ptr();
      const double* h2_ptr = htilde.mo2e_ptr();

      ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
      #pragma omp parallel num_threads(n_teams)
#endif
      {
        LocalMKLGuard mkl_guard(true);
        ::bagel::thread_budget::ScopedWorkerBudget wb(inner);
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int s = 0; s < states_; ++s) {
          if (exc.has_exception()) continue;
          exc.run([&]() {
            double* out = sigma.element_ptr(0, s);
            if (do_fused) {
              const double tg0 = prof ? znow() : 0.0;
              dgemm_("N", "N", rows_, q_int, q_int, 0.5 * lambda, ref_cache_->pairs[s].data(), rows_,
                     h2_ptr, q_int, 1.0, fused_work_[s].data(), rows_);
              dgemv_("N", rows_, q_int, lambda, ref_cache_->pairs[s].data(), rows_, h1_ptr, 1, 1.0, out, 1);
              blas::ax_plus_y_n(core_energy - fci.energy(s), z.element_ptr(0, s), rows_, out);
              const double tg1 = prof ? znow() : 0.0;
              double red_sec = 0.0;
              op_->add_reduce_raw(fused_work_[s], out, tile_, prof ? &red_sec : nullptr);
              if (prof) {
                t_gemm_s[s] = tg1 - tg0;
                t_red_s[s] = red_sec;
              }
            } else {
#ifdef _OPENMP
              const int tid = omp_get_thread_num();
#else
              const int tid = 0;
#endif
              TeamScratch& sc = team_scratch_[tid];
              csf_sigma::ApplyTiming at;
              op_->apply_raw(ref_cache_->pairs[s], h1_ptr, h2_ptr, sc.work, sc.image.data(), tile_, prof ? &at : nullptr);
              if (prof) {
                t_gemm_s[s] = at.gemm_seconds;
                t_red_s[s] = at.reduce_seconds;
              }
              blas::ax_plus_y_n(lambda, sc.image.data(), rows_, out);
              blas::ax_plus_y_n(core_energy - fci.energy(s), z.element_ptr(0, s), rows_, out);
            }
          });
        }
      }
      exc.rethrow_if_any();
      if (prof) {
        const double wall = znow() - t_all0;
        double sum_m = 0, sum_r = 0;
        for (int s = 0; s < states_; ++s) { sum_m += t_gemm_s[s]; sum_r += t_red_s[s]; }
        const double tot = sum_m + sum_r;
        const double scf = (tot > 0.0) ? (wall / tot) : 0.0;
        zprof().fin_gemm += sum_m * scf;
        zprof().fin_reduce += sum_r * scf;
      }
    } else {
      const double* h1_ptr = htilde.mo1e_ptr();
      const double* h2_ptr = htilde.mo2e_ptr();
      for (int s = 0; s < states_; ++s) {
        double* out = sigma.element_ptr(0, s);
        if (do_fused) {
          const double tg0 = prof ? znow() : 0.0;
          dgemm_("N", "N", rows_, q_int, q_int, 0.5 * lambda, ref_cache_->pairs[s].data(), rows_,
                 h2_ptr, q_int, 1.0, fused_work_[s].data(), rows_);
          dgemv_("N", rows_, q_int, lambda, ref_cache_->pairs[s].data(), rows_, h1_ptr, 1, 1.0, out, 1);
          blas::ax_plus_y_n(core_energy - fci.energy(s), z.element_ptr(0, s), rows_, out);
          const double tg1 = prof ? znow() : 0.0;
          double red_sec = 0.0;
          op_->add_reduce_raw(fused_work_[s], out, tile_, prof ? &red_sec : nullptr);
          if (prof) {
            zprof().fin_gemm += tg1 - tg0;
            zprof().fin_reduce += red_sec;
          }
        } else {
          TeamScratch& sc = team_scratch_[0];
          csf_sigma::ApplyTiming at;
          op_->apply_raw(ref_cache_->pairs[s], h1_ptr, h2_ptr, sc.work, sc.image.data(), tile_, prof ? &at : nullptr);
          if (prof) {
            zprof().fin_gemm += at.gemm_seconds;
            zprof().fin_reduce += at.reduce_seconds;
          }
          blas::ax_plus_y_n(lambda, sc.image.data(), rows_, out);
          blas::ax_plus_y_n(core_energy - fci.energy(s), z.element_ptr(0, s), rows_, out);
        }
      }
    }
    sigma.scale(1.0/(lambda*lambda));
  }
};

// All trial-dependent statistics and reference intermediates belong to a single solve.
struct bagel::ZKHContext {
  using Clock = chrono::steady_clock;
  bool timed;
  unique_ptr<ZCSFAction> csf;
  shared_ptr<const KHReferenceExcitations> cache;
  KHActionProfile fixed;
  ZTrialProfile trial;
  string mode = "0", reason = "off";
  bool use_shared = false;
  size_t workspace = 0, budget = 0, links = 0;
  size_t iterations = 0;
  double cache_setup = 0.0, loop = 0.0, sigma = 0.0, response_amat = 0.0;
  double fixed_total = 0.0, trial_total = 0.0, linear_rm = 0.0, final_sigma = 0.0;

  explicit ZKHContext(bool profile) : timed(profile) { fixed.timed = trial.kh.timed = trial.timed = timed; }

  static Clock::time_point start(bool enabled) { return enabled ? Clock::now() : Clock::time_point{}; }
  static double seconds(Clock::time_point from) { return chrono::duration<double>(Clock::now()-from).count(); }

  void report() const {
    if (mpi__->rank()) return;
    ostringstream out;
    size_t prebuilt = cache ? cache->states() : 0;
    out << "Z_KH_COUNTS cache=" << int(bool(cache)) << " iterations=" << iterations
        << " fixed_builds=" << fixed.builds + prebuilt << " fixed_uses=" << fixed.uses
        << " trial_builds=" << trial.kh.builds << " cache_bytes=" << (cache ? cache->bytes() : 0) << '\n';
    out << "Z_TRIAL_COUNTS mode=" << mode << " selected=" << int(use_shared) << " reason=" << reason
        << " iterations=" << iterations << " ordered_roots=" << trial.ordered_roots
        << " packed_roots=" << trial.packed_roots << " kh_uses=" << trial.kh.uses
        << " native_builds=" << trial.kh.builds << " workspace_bytes=" << (use_shared ? workspace : 0)
        << " candidate_workspace_bytes=" << workspace << " budget_bytes=" << budget
        << " link_updates_per_state=" << links << '\n';
    if (timed) {
      out << std::fixed << setprecision(8)
          << "Z_TRIAL_PROFILE ordered " << trial.ordered << '\n'
          << "Z_TRIAL_PROFILE project " << trial.project << '\n'
          << "Z_TRIAL_PROFILE apply " << trial.apply << '\n';
      auto bin = [&out](const string& name, double value) {
        out << "Z_KH_PROFILE " << name << " " << std::fixed << setprecision(8) << value << '\n';
      };
      bin("cache_setup", cache_setup);
      bin("iteration_loop", loop);
      bin("iteration_sigma", sigma);
      bin("response_amat", response_amat);
      bin("orb_df_other", sigma - response_amat - fixed_total - trial_total);
      bin("linear_rm", linear_rm);
      bin("iteration_other", loop - sigma - linear_rm);
      bin("final_sigma", final_sigma);
      auto kh = [&bin](const string& name, const KHActionProfile& p, double total) {
        bin(name+"_total", total);
        bin(name+"_forward", p.forward);
        bin(name+"_gemm", p.gemm);
        bin(name+"_scatter", p.scatter);
        bin(name+"_one_electron", p.one_electron);
        bin(name+"_other", total - p.forward - p.gemm - p.scatter - p.one_electron);
      };
      kh("fixed", fixed, fixed_total);
      kh("trial", trial.kh, trial_total);
    }
    if (csf) csf->report(out,iterations);
    cout << out.str();
  }
};

ZResponseDensity::ZResponseDensity(shared_ptr<const Dvec> reference, shared_ptr<const Determinants> det,
                                   const vector<double>& weights)
  : reference_(reference), det_(det), weights_(weights), reference_pairs_(weights.size()) {
  const size_t nd = det_->size();
  const int n = det_->norb();
  if (reference_->ij() != weights_.size() || reference_->lena() != det_->lena() || reference_->lenb() != det_->lenb())
    throw invalid_argument("ZResponseDensity: reference CI dimensions disagree with the weights or determinant space");
  if (!n || !nd || nd > size_t(numeric_limits<int>::max()))
    throw length_error("ZResponseDensity: determinant dimension exceeds the BLAS integer range or is empty");

  // C and the state weights remain fixed through the solve. A rank caches only its assigned roots.
  for (size_t state = mpi__->rank(); state < weights_.size(); state += mpi__->size()) {
    auto fixed = make_shared<Matrix>(nd, n*(n+1)/2, true);
    const double* ci = reference_->data(state)->data();
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic,1) if (!omp_in_parallel() && nd*n*n >= 16384)
#endif
    for (int j = 0; j < n; ++j) {
      for (int i = 0; i <= j; ++i) {
        double* dst = fixed->element_ptr(0, j*(j+1)/2+i);
        add_z_excitation(*det_, i, j, ci, dst);
        if (i != j) {
          add_z_excitation(*det_, j, i, ci, dst);
          for (size_t d = 0; d < nd; ++d) dst[d] *= 0.5;
        }
      }
    }
    reference_pairs_[state] = fixed;
  }
}

bool ZResponseDensity::supports_trial_sigma(const Dvec& trial) const {
  const auto d = trial.det();
  return z_trial_plan::eligible(det_->norb(), det_->size(), trial.ij(), mpi__->size(), numeric_limits<size_t>::max())
      && trial.ij() == reference_->ij() && d->compress() && d->norb() == det_->norb()
      && d->string_bits_a() == det_->string_bits_a() && d->string_bits_b() == det_->string_bits_b();
}

tuple<shared_ptr<RDM<1>>,shared_ptr<RDM<2>>> ZResponseDensity::compute(const Dvec& trial) const {
  return compute_impl(trial, nullptr, nullptr, nullptr, nullptr);
}

tuple<shared_ptr<RDM<1>>,shared_ptr<RDM<2>>> ZResponseDensity::compute_profiled(
    const Dvec& trial, ZTrialProfile& profile) const {
  return compute_impl(trial, nullptr, nullptr, nullptr, &profile);
}

tuple<shared_ptr<RDM<1>>,shared_ptr<RDM<2>>> ZResponseDensity::compute_with_trial_sigma(
    const Dvec& trial, const KnowlesHandy& kh, shared_ptr<const MOFile> jop,
    Dvec& sigma, ZTrialProfile& profile) const {
  if (!supports_trial_sigma(trial) || &sigma == &trial || sigma.data() == trial.data()
      || sigma.det() != trial.det() || sigma.ij() != trial.ij() || !jop)
    throw invalid_argument("ZResponseDensity: incompatible streamed KH inputs");
  profile.kh.timed = profile.timed;
  return compute_impl(trial, &kh, jop, &sigma, &profile);
}

tuple<shared_ptr<RDM<1>>,shared_ptr<RDM<2>>> ZResponseDensity::compute_impl(
    const Dvec& trial, const KnowlesHandy* kh, shared_ptr<const MOFile> jop,
    Dvec* sigma, ZTrialProfile* profile) const {
  if (trial.ij() != reference_->ij() || trial.lena() != det_->lena() || trial.lenb() != det_->lenb())
    throw invalid_argument("ZResponseDensity: incompatible trial CI space");
  const int n = det_->norb(), p = n*n, q = n*(n+1)/2, nd = det_->size();
  // Columns [0,q) hold D(Z)^T D_sym(C). The last column holds D(Z)^T C.
  Matrix gram(p, q+1, true);
  unique_ptr<double[]> trial_pairs, packed;
  shared_ptr<Dvec> e;
  if (kh) {
    packed.reset(new double[size_t(nd)*q]);
    e = make_shared<Dvec>(trial.det(), q);
    sigma->zero();
  }
  const bool timed = profile && profile->timed;
  double beta = 0.0;
  for (size_t state = mpi__->rank(); state < weights_.size(); state += mpi__->size()) {
    if (!trial_pairs) trial_pairs.reset(new double[size_t(nd)*p]);
    const auto ordered_start = ZKHContext::start(timed);
    const double* z = trial.data(state)->data();
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (!omp_in_parallel() && size_t(nd)*p >= 16384)
#endif
    for (int ij = 0; ij < p; ++ij) {
      double* col = trial_pairs.get() + size_t(ij)*nd;
      fill_n(col, nd, 0.0);
      add_z_excitation(*det_, ij%n, ij/n, z, col);
    }
    if (profile) ++profile->ordered_roots;
    if (timed) profile->ordered += ZKHContext::seconds(ordered_start);
    dgemm_("T", "N", p, q, nd, weights_[state], trial_pairs.get(), nd, reference_pairs_[state]->data(), nd,
           beta, gram.data(), p);
    dgemv_("T", nd, p, weights_[state], trial_pairs.get(), nd, reference_->data(state)->data(), 1,
           beta, gram.element_ptr(0,q), 1);
    beta = 1.0;
    if (kh) {
      const auto project_start = ZKHContext::start(timed);
      z_trial_plan::project(n, nd, trial_pairs.get(), packed.get());
      ++profile->packed_roots;
      if (timed) profile->project += ZKHContext::seconds(project_start);

      // This root owns the unweighted ordered excitation until both consumers finish.
      const auto apply_start = ZKHContext::start(timed);
      kh->add_sigma_from_pairs(trial.data(state), sigma->data(state), jop, packed.get(), e, &profile->kh);
      if (timed) profile->apply += ZKHContext::seconds(apply_start);
    }
  }
  if (mpi__->size() > 1) mpi__->allreduce(gram.data(), gram.size());

  return response_rdms(gram,n,false);
}

shared_ptr<CPCASSCFSharedContext> CPCASSCF::create_shared_context() {
  return make_shared<CPCASSCFSharedContext>();
}

void CPCASSCF::seed_shared_fullb(const shared_ptr<CPCASSCFSharedContext>& ctx,
                                 const shared_ptr<const DFHalfDist>& halfj,
                                 const shared_ptr<const Matrix>& coeff,
                                 const shared_ptr<const DFFullDist>& fullb) {
  if (!ctx || !halfj || !coeff || !fullb) return;
  lock_guard<mutex> lk(ctx->mu);
  ctx->seeded_halfj_key = halfj;
  ctx->seeded_coeff_key = coeff;
  ctx->seeded_fullb = fullb;
}

CPCASSCF::CPCASSCF(shared_ptr<const PairFile<Matrix, Dvec>> grad, shared_ptr<const Dvec> civ, shared_ptr<const DFHalfDist> h,
                   shared_ptr<const Reference> r, shared_ptr<FCI_base> f, const int ncore, const bool imag,
                   shared_ptr<const Matrix> coeff,
                   shared_ptr<const DFHalfDist> halfjj,
                   shared_ptr<CPCASSCFSharedContext> shared_ctx)
: grad_(grad), civector_(civ), halfj_(h), halfjj_(halfjj),
  shared_ctx_(shared_ctx ? std::move(shared_ctx) : make_shared<CPCASSCFSharedContext>()),
  ref_(r), geom_(r->geom()), fci_native_(f), ncore_(ncore), imag_(imag), coeff_(coeff ? coeff : ref_->coeff()) {

  lock_guard<mutex> lk(shared_ctx_->mu);
  if (!shared_ctx_->matches_ref(geom_, ref_, coeff_, halfj_, fci_native_, civector_))
    shared_ctx_->reset_ref(geom_, ref_, coeff_, halfj_, fci_native_, civector_);
  if (halfjj_ && !shared_ctx_->halfjj)
    shared_ctx_->halfjj = halfjj_;

  // FCI object in CPCASSCF should be Knowles--Handy (due to form_sigma).
  // Reuse fci_native_ directly when its active MOs and closed subspace density match coeff_
  // (eliminating two redundant full Fock<1> + MO integral rebuilds); otherwise construct with
  // coeff_ directly so KnowlesHandy::update runs once instead of twice.
  // Qvec is deferred to solve() where fullb is already available (0.002s vs DFDistT apply_JJ).
  if (ref_->nact()) {
    if (!shared_ctx_->fci) {
      shared_ptr<const Overlap> ovl;
      auto kh_native = dynamic_pointer_cast<KnowlesHandy>(fci_native_);
      if (kh_native) {
        ovl = make_shared<const Overlap>(geom_);
        if (!shared_ctx_->cinv)
          shared_ctx_->cinv = make_shared<const Matrix>(*coeff_ % *ovl);
      }
      if (kh_native && can_reuse_native_kh(kh_native, ref_, coeff_, civector_, ovl)) {
        shared_ctx_->fci = kh_native;
      } else {
        shared_ptr<const Reference> r_use = (coeff_ != ref_->coeff())
            ? make_shared<const Reference>(*r, make_shared<const Coeff>(*coeff_))
            : r;
        shared_ctx_->fci = make_shared<KnowlesHandy>(fci_native_->conv_to_ciwfn(), r_use);
      }
    }
    fci_ = shared_ctx_->fci;
    qvec_ = shared_ctx_->qvec;
    // Decouple civector_ from fci_->civectors() and ensure compressed Determinants:
    // FCI::conv_to_ciwfn() aliases cc_, and FCI::rdm1deriv() mutates cc_->set_det(detex)
    // without restoring det_ (compress=true), which would otherwise break KH form_sigma_cached.
    // Storing the decoupled copy on shared_ctx_ preserves pointer identity for det_kh_cache across targets.
    if (fci_ && fci_->det() && fci_->civectors())
      fci_->civectors()->set_det(fci_->det());
    if (civector_ && fci_ && fci_->det()) {
      if (!shared_ctx_->civector) {
        auto cv = civector_->copy();
        cv->set_det(fci_->det());
        shared_ctx_->civector = cv;
      }
      civector_ = shared_ctx_->civector;
    }
  }
}


tuple<shared_ptr<Matrix>,shared_ptr<Matrix>, shared_ptr<Matrix>> CPCASSCF::compute_orb_denom_and_fock() const {
  // denominator is calculated as in Theor Chem Acc (1997) 97:88-95
  const int nclosed = ref_->nclosed();
  const int nact = ref_->nact();
  const int nocc = ref_->nocc();
  const int nvirt = ref_->nvirt();
  const int nmobasis = coeff_->mdim();

  auto denom = make_shared<Matrix>(nmobasis, nmobasis);
  denom->fill(1.0e20);

  vector<double> occup;
  if (nact) occup = ref_->rdm1_av()->diag();

  // inactive fock in MO basis (when nact=0 this code is not efficient, but this case is for debugging)
  shared_ptr<const Matrix> core_fock = nact ? fci_->jop()->core_fock()
                                            : make_shared<Fock<1>>(geom_, ref_->hcore(), nullptr, coeff_->slice(0,nclosed), /*grad*/false, /*rhf*/true);
  auto finact = make_shared<Matrix>(*coeff_ % *core_fock * *coeff_);

  shared_ptr<Matrix> fock;
  if (nact) {
    auto rdm1av = make_shared<Matrix>(nact, nact);
    copy_n(ref_->rdm1_av()->data(), rdm1av->size(), rdm1av->data());
    rdm1av->sqrt();
    rdm1av->scale(1.0/sqrt(2.0));

    const MatView acoeff = coeff_->slice(nclosed, nclosed+nact);
    shared_ptr<Matrix> fact_ao;
    if (halfj_ && geom_->df() && halfj_->block().size() == 1 && geom_->df()->block().size() == 1
        && static_cast<int>(halfj_->nocc()) >= nclosed + nact) {
      shared_ptr<const DFHalfDist> half_act_rdm = halfj_->slice_b1(nclosed, nact)->transform_occ(rdm1av);
      fact_ao = half_act_rdm->form_2index(half_act_rdm, -1.0);
      const Matrix ac_rdm(acoeff * *rdm1av);
      auto coeff_coul = make_shared<const Matrix>(*ac_rdm.transpose() * 2.0);
      *fact_ao += *geom_->df()->compute_Jop(half_act_rdm, coeff_coul, /*onlyonce=*/true);
      fact_ao->fill_upper_conjg();
    } else {
      fact_ao = make_shared<Fock<1>>(geom_, fci_->jop()->core_fock()->clone(), nullptr, acoeff * *rdm1av, /*grad*/false, /*rhf*/true);
    }
    fock = make_shared<Matrix>(*finact + *coeff_ % *fact_ao * *coeff_);
  } else {
    fock = finact;
  }

  shared_ptr<Matrix> fact = nact ? qvec_->copy() : nullptr;
  for (int i = 0; i != nact; ++i)
    blas::ax_plus_y_n(occup[i], finact->element_ptr(0,nclosed+i), nmobasis, fact->data()+i*nmobasis);

  for (int i = 0; i != nact; ++i)
    for (int j = 0; j != nvirt; ++j)
      denom->element(j+nocc,i+nclosed) = denom->element(i+nclosed,j+nocc) = -2.0*fact->element(i+nclosed,i) + 2.0*occup[i]*fock->element(j+nocc, j+nocc);

  for (int i = 0; i != nclosed; ++i)
    for (int j = 0; j != nvirt; ++j)
      denom->element(j+nocc,i) = denom->element(i,j+nocc) = 4.0*fock->element(j+nocc, j+nocc) - 4.0*fock->element(i, i);

  for (int i = 0; i != nact; ++i)
    for (int j = 0; j != nclosed; ++j)
      denom->element(j,i+nclosed) = denom->element(i+nclosed,j)
                                  = 4.0*fock->element(nclosed+i,nclosed+i) - 2.0*fact->element(i+nclosed,i) - fock->element(j, j)*(4.0 - 2.0*occup[i]);

  return make_tuple(denom, fock, finact);
}


shared_ptr<Matrix> CPCASSCF::compute_gzcore_occ(const shared_ptr<const Matrix>& zcore,
                                                const shared_ptr<const DFHalfDist>& halfjj) const {
  const size_t nmobasis = coeff_->mdim();
  const size_t nocca = ref_->nocc();
  auto zero_out = make_shared<Matrix>(nmobasis, nocca);
  if (!zcore || nocca == 0 || zcore->rms() == 0.0)
    return zero_out;

  const MatView ocoeff = coeff_->slice(0, nocca);
  auto dmrao = make_shared<Matrix>((*coeff_ * *zcore) ^ *coeff_);
  dmrao->symmetrize();

  shared_ptr<Matrix> k_ao_occ;
  if (geom_->df() && halfjj)
    k_ao_occ = compute_Kop_1occ_direct(*geom_->df(), *halfjj, *dmrao, -0.5);

  if (!k_ao_occ) {
    // Fallback for uncommon multi-block DF layouts with nocc == nbas: exact signed spectral Fock
    Matrix zvec(*zcore);
    VectorB zeig(nmobasis);
    zvec.diagonalize(zeig);
    auto gzfull = make_shared<Matrix>(nmobasis, nmobasis);
    auto zeroao = make_shared<Matrix>(coeff_->ndim(), coeff_->ndim());
    auto add_signed = [&](const bool positive, const double sign) {
      int nvec = 0;
      for (size_t i = 0; i < nmobasis; ++i)
        if (positive ? (zeig(i) > numerical_zero__) : (zeig(i) < -numerical_zero__)) ++nvec;
      if (!nvec) return;
      auto factor = make_shared<Matrix>(nmobasis, nvec);
      int ivec = 0;
      for (size_t i = 0; i < nmobasis; ++i) {
        if (!(positive ? (zeig(i) > numerical_zero__) : (zeig(i) < -numerical_zero__))) continue;
        copy_n(zvec.element_ptr(0, i), nmobasis, factor->element_ptr(0, ivec));
        blas::scale_n(sqrt(fabs(zeig(i))), factor->element_ptr(0, ivec), nmobasis);
        ++ivec;
      }
      auto response_coeff = make_shared<Matrix>(*coeff_ * *factor);
      auto response_fock = make_shared<Fock<1>>(geom_, zeroao, nullptr, response_coeff, false, true,
                                                0.5 * sign, 0.5 * sign);
      *gzfull += *coeff_ % *response_fock * *coeff_;
    };
    add_signed(true, 1.0);
    add_signed(false, -1.0);
    return gzfull->get_submatrix(0, 0, nmobasis, nocca);
  }

  // Exact Coulomb occupied columns: J(P) * C_occ = (halfj^T * J^-1/2 * (df * P))^T
  shared_ptr<Matrix> g_ao_occ;
  if (halfj_->block().size() == 1 && geom_->df()->block().size() == 1) {
    shared_ptr<const VectorB> cd1 = geom_->df()->compute_cd(dmrao, nullptr, /*number_of_j=*/1);
    g_ao_occ = halfj_->compute_Jop_from_cd(cd1)->transpose();
  } else {
    g_ao_occ = make_shared<Matrix>(*geom_->df()->compute_Jop(dmrao) * ocoeff);
  }

  *g_ao_occ += *k_ao_occ;
  return make_shared<Matrix>(*coeff_ % *g_ao_occ);
}


tuple<shared_ptr<const Matrix>, shared_ptr<const Dvec>, shared_ptr<const Matrix>, shared_ptr<const Matrix>>
  CPCASSCF::solve(const double zthresh, const int zmaxiter, shared_ptr<const Matrix> additional_den, const bool project_all) {

  Timer profile_timer;

  // helper function
  auto project_out = [&project_all](shared_ptr<Dvec> a, shared_ptr<const Dvec> b) {
    if (project_all)
      a->project_out_all(b);
    else
      a->project_out(b);
  };

  const size_t nocca = ref_->nocc();
  const int nmobasis = coeff_->mdim();
  const int nclosed = ref_->nclosed();
  const int nact = ref_->nact();
  const int nvirt = ref_->nvirt();
  assert(nact + nclosed == nocca);

  // RI determinant space (cached across targets)
  shared_ptr<const Determinants> detex;
  {
    lock_guard<mutex> lk(shared_ctx_->mu);
    if (!shared_ctx_->detex) {
      shared_ctx_->detex = nact ? make_shared<Determinants>(fci_->norb(), fci_->nelea(), fci_->neleb(), false, /*mute=*/true)
                                : make_shared<Determinants>();
    }
    detex = shared_ctx_->detex;
  }
  assert(!nact || fci_->norb() == nact);

  const MatView ocoeff = coeff_->slice(0, nocca);

  // Occupied DF transform (reused from seeded fullo or cached across targets)
  shared_ptr<const DFFullDist> fullb;
  {
    lock_guard<mutex> lk(shared_ctx_->mu);
    if (!shared_ctx_->fullb) {
      if (shared_ctx_->seeded_fullb
          && weak_same_owner(shared_ctx_->seeded_halfj_key, halfj_)
          && weak_same_owner(shared_ctx_->seeded_coeff_key, coeff_)
          && shared_ctx_->seeded_fullb->nocc1() == static_cast<int>(nocca)
          && shared_ctx_->seeded_fullb->nocc2() == static_cast<int>(nocca)) {
        shared_ctx_->fullb = shared_ctx_->seeded_fullb;
      }
    }
    fullb = shared_ctx_->fullb;
  }
  if (!fullb) {
    fullb = halfj_->compute_second_transform(ocoeff);
    lock_guard<mutex> lk(shared_ctx_->mu);
    shared_ctx_->fullb = fullb;
  }
  if (nact > 0 && !qvec_) {
    shared_ptr<const Matrix> qv;
    {
      lock_guard<mutex> lk(shared_ctx_->mu);
      qv = shared_ctx_->qvec;
    }
    if (!qv) {
      qv = compute_qvec_fast(coeff_, halfj_, fullb, ref_->rdm2_av(), nclosed, nact);
      if (!qv)
        qv = make_shared<Qvec>(coeff_->mdim(), nact, coeff_, nclosed, fci_, ref_->rdm2_av());
      lock_guard<mutex> lk(shared_ctx_->mu);
      shared_ctx_->qvec = qv;
    }
    qvec_ = qv;
  }
  profile_timer.tick_print("Z-CASSCF setup: occupied DF transform");

  // Reference-only orbital denominator, Fock, 1RDM, and C^-1 (cached across targets)
  shared_ptr<const Matrix> orb_denom_const, cinv, rdm1_occ;
  shared_ptr<const Dvec> ci_denom_unscaled;
  {
    lock_guard<mutex> lk(shared_ctx_->mu);
    orb_denom_const = shared_ctx_->orb_denom;
    fock_ = shared_ctx_->fock;
    fockinact_ = shared_ctx_->fockinact;
    cinv = shared_ctx_->cinv;
    rdm1_occ = shared_ctx_->rdm1_occ;
    ci_denom_unscaled = shared_ctx_->ci_denom_unscaled;
  }
  if (!orb_denom_const || !fock_ || !fockinact_) {
    shared_ptr<Matrix> od, fk, fki;
    tie(od, fk, fki) = compute_orb_denom_and_fock();
    orb_denom_const = od;
    fock_ = fk;
    fockinact_ = fki;
    lock_guard<mutex> lk(shared_ctx_->mu);
    shared_ctx_->orb_denom = orb_denom_const;
    shared_ctx_->fock = fock_;
    shared_ctx_->fockinact = fockinact_;
  }
  if (!rdm1_occ) {
    rdm1_occ = ref_->rdm1_mat();
    lock_guard<mutex> lk(shared_ctx_->mu);
    shared_ctx_->rdm1_occ = rdm1_occ;
  }
  if (!cinv) {
    auto ovl = make_shared<const Overlap>(geom_);
    cinv = make_shared<const Matrix>(*coeff_ % *ovl);
    lock_guard<mutex> lk(shared_ctx_->mu);
    shared_ctx_->cinv = cinv;
  }

  shared_ptr<PairFile<Matrix, Dvec>> denom;
  if (!native_csf::current()) {
    if (!ci_denom_unscaled) {
      shared_ptr<Dvec> d1;
      if (nact) {
        d1 = make_shared<Dvec>(fci_->denom(), ref_->nstate());
        const double core_energy = geom_->nuclear_repulsion() + fci_->core_energy();
        for (int i = 0; i != ref_->nstate(); ++i)
          *d1->data(i) -= fci_->energy(i) - core_energy;
      } else {
        // creating Dvec with one element.
        d1 = make_shared<Dvec>(detex, ref_->nstate());
        d1->data(0)->element(0,0) = 1.0e10;
      }
      ci_denom_unscaled = d1;
      lock_guard<mutex> lk(shared_ctx_->mu);
      shared_ctx_->ci_denom_unscaled = ci_denom_unscaled;
    }
    denom = make_shared<PairFile<Matrix, Dvec>>(orb_denom_const->copy(), ci_denom_unscaled->copy());
  }
  profile_timer.tick_print("Z-CASSCF setup: denominator and Fock");

  // frozen core / XMS / imaginary-shift response (exact direct occupied-column build)
  shared_ptr<Matrix> zcore, gzcore_occ, fock_zcore, gzcore_rdm1;
  if (ncore_ || imag_ || additional_den) {
    Timer response_timer;
    assert(ncore_ < nclosed);
    zcore = make_shared<Matrix>(nmobasis, nmobasis);

    if (imag_) {
      for (int i = 0; i != nclosed; ++i) {
        for (int j = 0; j != nclosed; ++j) {
          if (i == j) continue;
          const double fdiff = fock_->element(j,j) - fock_->element(i,i);
          zcore->element(j, i) = fabs(fdiff) < 1.0e-8 ? 0.0 : - .5 * (grad_->first()->element(j, i) - grad_->first()->element(i, j)) / fdiff;
        }
      }
      for (int i = nocca; i != nocca + nvirt; ++i) {
        for (int j = nocca; j != nocca + nvirt; ++j) {
          if (i == j) continue;
          const double fdiff = fock_->element(j,j) - fock_->element(i,i);
          zcore->element(j, i) = fabs(fdiff) < 1.0e-8 ? 0.0 : - .5 * (grad_->first()->element(j, i) - grad_->first()->element(i, j)) / fdiff;
        }
      }
    } else {
      for (int i = 0; i != ncore_; ++i)
        for (int j = ncore_; j != nclosed; ++j) {
          zcore->element(j, i) = - (grad_->first()->element(j, i) - grad_->first()->element(i, j)) / (fock_->element(j,j) - fock_->element(i,i));
          assert(abs(fock_->element(i, j)) < 1.0e-8);
        }
    }

    zcore->symmetrize();
    if (additional_den) {
      zcore->add_block(1.0, 0, 0, nocca, nocca, *additional_den);
    }
    response_timer.tick_print("Z response detail: form zcore");

    // All consumers of gzcore only use its occupied/active columns:
    //   G_occ = C^T (J[P] - 0.5 K[P]) C_occ,   P = C zcore C^T.
    // Compute directly without spectral decomposition or full-rank Fock builds.
    shared_ptr<const DFHalfDist> halfjj_use;
    {
      lock_guard<mutex> lk(shared_ctx_->mu);
      if (!shared_ctx_->halfjj && halfjj_) shared_ctx_->halfjj = halfjj_;
      halfjj_use = shared_ctx_->halfjj;
    }
    if (!halfjj_use) {
      halfjj_use = apply_J_half_fast(halfj_);
      lock_guard<mutex> lk(shared_ctx_->mu);
      shared_ctx_->halfjj = halfjj_use;
    }

    gzcore_occ = compute_gzcore_occ(zcore, halfjj_use);
    fock_zcore = make_shared<Matrix>(*fock_ * *zcore);
    gzcore_rdm1 = make_shared<Matrix>(*gzcore_occ * *rdm1_occ);
    response_timer.tick_print("Z response detail: direct occupied-column response");

    if (mpi__->rank() == 0)
      cout << "    * Z response direct occupied-column build: " << nmobasis << " x " << nocca << endl;
  }
  profile_timer.tick_print("Z-CASSCF setup: frozen-core/XMS response");

  auto add_zcore_orb = [&](Matrix& dst) {
    dst.ax_plus_y(2.0, *fock_zcore);
    dst.add_block(2.0, 0, 0, nmobasis, nocca, *gzcore_rdm1);
  };

  // set zero to redundant rotation
  auto purify = [](Matrix& mat, const int nc, const int na, const int nv) {
    for (int g = 0; g != nc; ++g)
      for (int h = 0; h != nc; ++h)
        mat(h, g) = 0.0;
    for (int g = 0; g != na; ++g)
      for (int h = 0; h != na; ++h)
        mat(h+nc, g+nc) = 0.0;
    for (int g = 0; g != nv; ++g)
      for (int h = 0; h != nv; ++h)
        mat(h+nc+na, g+nc+na) = 0.0;
  };

  zprof().enabled = casopt::active_config().enabled && casopt::active_config().z_profile;
  if (zprof().enabled) zprof().reset();

  shared_ptr<const ZOrbitalCache> zorb_cache;
  ZOrbitalWork zorb_work;
  if (zcasscf_fast_orb_enabled()) {
    {
      lock_guard<mutex> lk(shared_ctx_->mu);
      zorb_cache = shared_ctx_->zorb_cache;
    }
    if (!zorb_cache) {
      auto built = make_shared<ZOrbitalCache>();
      built->init(*geom_, *ref_, *coeff_, halfj_, fullb, fci_);
      zorb_cache = built;
      lock_guard<mutex> lk(shared_ctx_->mu);
      shared_ctx_->zorb_cache = zorb_cache;
      if (zorb_cache->ready && mpi__->rank() == 0)
        cout << "    * CASOPT Z-CASSCF df_cached active (cached_fulld_J, fast_tmp01, cached_amat, active_4idx)" << endl;
    }
    if (zorb_cache && zorb_cache->ready)
      zorb_work.prepare(*zorb_cache);
  }
  ScopedMemberZOrbCache zorb_scope(active_zorb_cache_, active_zorb_work_,
                                   (zorb_cache && zorb_cache->ready) ? zorb_cache.get() : nullptr,
                                   (zorb_cache && zorb_cache->ready) ? &zorb_work : nullptr);

  if (auto* ctx=native_csf::current()) {
    if (!ctx->source || !ctx->table) throw logic_error("native CSF response lacks a CI source");
    const int states=ref_->nstate();
    vector<double> weights(states), energies(states);
    for (int s=0;s<states;++s) {
      weights[s]=fci_->weight(s);
      energies[s]=fci_->energy(s)-geom_->nuclear_repulsion()-fci_->core_energy();
    }
    shared_ptr<const NativeZRefCache> native_cache;
    {
      lock_guard<mutex> lk(shared_ctx_->mu);
      if (shared_ctx_->native_ref_cache && shared_ctx_->native_ref_cache->table.get() == ctx->table.get())
        native_cache = shared_ctx_->native_ref_cache;
    }
    if (!native_cache) {
      auto built = make_shared<NativeZRefCache>();
      built->table = ctx->table;
      built->op = csf_sigma::cached_operator(ctx->table);
      built->refs = ctx->reference(*civector_);
      const int rows = static_cast<int>(ctx->table->ncsf());
      built->reference.resize(states);
      built->pairs.resize(states);
      for (int s = 0; s < states; ++s) {
        const double* c = built->refs->element_ptr(0, s);
        built->reference[s].assign(c, c + rows);
        built->op->prepare(built->reference[s], built->pairs[s]);
      }
      built->hdiag = native_csf::hamiltonian_diagonal(*ctx->table, *fci_->jop());
      native_cache = built;
      lock_guard<mutex> lk(shared_ctx_->mu);
      shared_ctx_->native_ref_cache = native_cache;
    }
    const auto& refs = native_cache->refs;
    NativeZAction action(native_cache, weights);
    auto ci=ctx->source->copy();
    auto orb=grad_->first()->copy();
    for (int s=0;s<states;++s)
      dscal_(ci->ndim(),1.0/weights[s],ci->element_ptr(0,s),1);
    if (zcore) {
      add_zcore_orb(*orb);
      action.add_frozen_core(*ci,*gzcore_occ,nclosed);
    }
    orb->antisymmetrize();
    purify(*orb,nclosed,nact,nvirt);
    native_csf::project(*ci,*refs,project_all);
    const size_t ndet=ctx->table->ndet();
    const double lambda=max(sqrt(static_cast<double>(ndet)*states/orb->size()),1.0);
    ci->scale(1./lambda);
    auto source=make_shared<native_csf::Vector>(orb,ci);
    auto ci_denom=make_shared<Matrix>(native_cache->hdiag.size(), states, true);
    for (int s=0; s<states; ++s) {
      double* column = ci_denom->element_ptr(0, s);
      for (size_t i=0; i<native_cache->hdiag.size(); ++i) {
        const double d = native_cache->hdiag[i] - energies[s];
        column[i] = std::copysign(std::max(std::abs(d), 1.e-8), d) / (lambda * lambda);
      }
    }
    auto apply=[&](const shared_ptr<native_csf::Vector>& v) {
      const bool prof = zprof().enabled;
      const double t0 = prof ? znow() : 0.0;
      auto sigma=form_native_z_sigma(v,fullb,cinv,true,lambda,action);
      sigma->first()->antisymmetrize();
      purify(*sigma->first(),nclosed,nact,nvirt);
      project_native_ci_fast(*sigma->second(),*refs,project_all);
      if (prof) { ++zprof().calls; zprof().apply_total += znow() - t0; }
      return sigma;
    };
    vector<pair<shared_ptr<const native_csf::Vector>, shared_ptr<const native_csf::Vector>>> rec_native;
    const size_t pair_bytes_native = std::max<size_t>(1, 2 * (orb->size() + ci->size()) * sizeof(double));
    const size_t rec_limit_native = std::min<size_t>(40, std::max<size_t>(16, (256ULL * 1024ULL * 1024ULL) / pair_bytes_native));
    const native_csf::Vector* last_native_in_ptr = nullptr;
    shared_ptr<const native_csf::Vector> last_native_out_copy;
    auto record_native = [&](const shared_ptr<const native_csf::Vector>& v_in,
                             const shared_ptr<const native_csf::Vector>& s_out) {
      if (mpi__->size() != 1) return;
      last_native_in_ptr = v_in.get();
      last_native_out_copy = s_out;
      if (rec_native.size() >= rec_limit_native)
        rec_native.erase(rec_native.begin());
      rec_native.emplace_back(v_in->copy(), s_out);
    };
    auto apply_rec=[&](const shared_ptr<native_csf::Vector>& v) {
      auto sigma = apply(v);
      if (mpi__->size() == 1)
        record_native(v, sigma->copy());
      return sigma;
    };
    auto precondition=[&](const shared_ptr<native_csf::Vector>& v) {
      precondition_native_fast(*v,*orb_denom_const,*ci_denom,*refs,project_all);
    };
    auto measure_native=[&](const native_csf::Vector& r, double& o_rms, double& c_rms) {
      o_rms = r.first()->rms();
      c_rms = lambda * r.second()->norm() / std::sqrt(static_cast<double>(ndet) * states);
      if (!std::isfinite(o_rms + c_rms)) throw runtime_error("nonfinite native CSF residual");
      return o_rms + c_rms;
    };

    const size_t orb_free_dof = static_cast<size_t>(nclosed) * static_cast<size_t>(nact)
                              + static_cast<size_t>(nclosed) * static_cast<size_t>(nvirt)
                              + static_cast<size_t>(nact) * static_cast<size_t>(nvirt);
    const size_t csf_rows = ctx->table->ncsf();
    const size_t ci_free_dof = static_cast<size_t>(states)
                             * (csf_rows > static_cast<size_t>(states) ? csf_rows - static_cast<size_t>(states) : 0);
    const size_t total_dof_native = orb_free_dof + ci_free_dof;

    printf("Z_NATIVE_BASIS rows=%zu determinant_rows=%zu states=%d\n",csf_rows,ndet,states);
    if (zprof().enabled) zprof().reset();
    const double tsolve0 = zprof().enabled ? znow() : 0.0;

    ZSubspaceCache<native_csf::Vector>::Snapshot snap;
    if (mpi__->size() == 1) {
      lock_guard<mutex> lk(shared_ctx_->mu);
      if (shared_ctx_->recycle_native.matches(project_all, lambda, orb->size(), ci->size(), ctx->table.get()))
        snap = shared_ctx_->recycle_native.snapshot();
    }
    shared_ptr<native_csf::Vector> x0, b_perp;
    bool used_recycle = false;
    double rel_drop = 1.0;
    if (!snap.empty()) {
      used_recycle = snap.project_rhs(*source, x0, b_perp, rel_drop);
    }
    if (used_recycle) {
      x0->first()->antisymmetrize();
      purify(*x0->first(), nclosed, nact, nvirt);
      project_native_ci_fast(*x0->second(), *refs, project_all);
      b_perp->first()->antisymmetrize();
      purify(*b_perp->first(), nclosed, nact, nvirt);
      project_native_ci_fast(*b_perp->second(), *refs, project_all);
      if (mpi__->rank() == 0)
        cout << "    * Z-CASSCF native GCRO recycle: basis=" << snap.size()
             << " rel_residual=" << scientific << setprecision(3) << rel_drop << defaultfloat << endl;
    }

    shared_ptr<native_csf::Vector> result;
    shared_ptr<const native_csf::Vector> exact_result_img;
    if (used_recycle) {
      const double solve_thresh = (zmaxiter >= 10) ? 0.8 * zthresh : zthresh;
      double r0_orb = 0.0, r0_ci = 0.0;
      const double r0_sum = measure_native(*b_perp, r0_orb, r0_ci);
      if (r0_sum < solve_thresh) {
        const auto t_aud = chrono::steady_clock::now();
        auto full_img = apply(x0);
        auto full_def = full_img->copy();
        *full_def += *source;
        double aud_orb = 0.0, aud_ci = 0.0;
        const double aud_sum = measure_native(*full_def, aud_orb, aud_ci);
        if (aud_sum < zthresh) {
          result = x0;
          exact_result_img = full_img;
          std::printf("Z_NATIVE_RESIDUAL threshold=%.16e orbital_rms=%.16e scaled_ci_rms=%.16e iterations=0 audits=1 audit_seconds=%.6f converged=1\n",
                      zthresh, aud_orb, aud_ci, chrono::duration<double>(chrono::steady_clock::now() - t_aud).count());
        } else {
          auto dx = solve_native_fgmres(full_def, zmaxiter, zthresh, lambda, ndet, apply_rec, precondition,
                                        nclosed, nact, nvirt, *refs, project_all);
          result = x0->copy();
          *result += *dx;
        }
      } else {
        // Exact bijective GCRO deflation: solve A_perp y + b_perp = 0 for y in span(U)^perp,
        // where A_perp = (I - W W^T) A maps span(U)^perp bijectively onto span(W)^perp.
        bool deflate_degen = false;
        auto apply_deflated = [&](const shared_ptr<native_csf::Vector>& v) {
          auto full_sig = apply(v);
          record_native(v, full_sig->copy());
          const double fn = full_sig->norm();
          auto sig_perp = full_sig;
          snap.project_out_W(*sig_perp);
          sig_perp->first()->antisymmetrize();
          purify(*sig_perp->first(), nclosed, nact, nvirt);
          project_native_ci_fast(*sig_perp->second(), *refs, project_all);
          if (fn > 1.0e-30 && sig_perp->norm() < 1.0e-10 * fn)
            deflate_degen = true;
          return sig_perp;
        };
        auto precond_deflated = [&](const shared_ptr<native_csf::Vector>& v) {
          auto raw_r = v->copy();
          precondition(v);
          const double pn_raw = v->norm();
          auto v_proj = v->copy();
          snap.project_out_QU(*v_proj);
          v_proj->first()->antisymmetrize();
          purify(*v_proj->first(), nclosed, nact, nvirt);
          project_native_ci_fast(*v_proj->second(), *refs, project_all);
          if (pn_raw > 1.0e-30 && v_proj->norm() > 1.0e-10 * pn_raw) {
            v->first() = v_proj->first();
            v->second() = v_proj->second();
          } else {
            snap.project_out_QU(*raw_r);
            raw_r->first()->antisymmetrize();
            purify(*raw_r->first(), nclosed, nact, nvirt);
            project_native_ci_fast(*raw_r->second(), *refs, project_all);
            if (raw_r->norm() > 1.0e-30) {
              v->first() = raw_r->first();
              v->second() = raw_r->second();
            } else {
              deflate_degen = true;
            }
          }
        };
        shared_ptr<native_csf::Vector> y_sol;
        bool gcro_ok = false;
        try {
          y_sol = solve_native_fgmres(b_perp, zmaxiter, solve_thresh, lambda, ndet, apply_deflated, precond_deflated,
                                      nclosed, nact, nvirt, *refs, project_all);
          gcro_ok = static_cast<bool>(y_sol) && !deflate_degen;
        } catch (const runtime_error&) {
          gcro_ok = false;
        }
        if (gcro_ok) {
          shared_ptr<const native_csf::Vector> Ay;
          if (last_native_in_ptr == y_sol.get() && last_native_out_copy) {
            Ay = last_native_out_copy;
          } else {
            Ay = apply(y_sol);
          }
          auto b_plus_Ay = source->copy();
          *b_plus_Ay += *Ay;
          shared_ptr<native_csf::Vector> est_res;
          snap.reconstruct(*y_sol, *b_plus_Ay, result, est_res);
          result->first()->antisymmetrize();
          purify(*result->first(), nclosed, nact, nvirt);
          project_native_ci_fast(*result->second(), *refs, project_all);
        } else {
          if (mpi__->rank() == 0)
            cout << "    * Z-CASSCF native GCRO fallback to undeflated solve" << endl;
          result = solve_native_fgmres(source, zmaxiter, zthresh, lambda, ndet, apply_rec, precondition,
                                       nclosed, nact, nvirt, *refs, project_all, &exact_result_img);
          if (!exact_result_img && last_native_in_ptr == result.get() && last_native_out_copy)
            exact_result_img = last_native_out_copy;
        }
      }
      if (!exact_result_img) {
        const auto t_aud = chrono::steady_clock::now();
        auto full_img = apply(result);
        auto full_def = full_img->copy();
        *full_def += *source;
        double aud_orb = 0.0, aud_ci = 0.0;
        double aud_sum = measure_native(*full_def, aud_orb, aud_ci);
        if (aud_sum >= zthresh && zmaxiter >= 3) {
          auto dx_pol = solve_native_fgmres(full_def, zmaxiter, zthresh, lambda, ndet, apply_rec, precondition,
                                            nclosed, nact, nvirt, *refs, project_all);
          *result += *dx_pol;
          full_img = apply(result);
          full_def = full_img->copy();
          *full_def += *source;
          aud_sum = measure_native(*full_def, aud_orb, aud_ci);
        }
        exact_result_img = full_img;
        const bool aud_conv = aud_sum < zthresh;
        std::printf("Z_NATIVE_RECYCLE_AUDIT threshold=%.16e orbital_rms=%.16e scaled_ci_rms=%.16e audit_seconds=%.6f converged=%d\n",
                    zthresh, aud_orb, aud_ci, chrono::duration<double>(chrono::steady_clock::now() - t_aud).count(), int(aud_conv));
        if (!aud_conv)
          throw runtime_error("native CSF recycled response failed true residual verification");
      }
    } else {
      bool used_namd_z = false;
      if (mpi__->size() == 1) {
        if (auto* namd_ctx = ::bagel::namd::active_context()) {
          shared_ptr<native_csf::Vector> z_init, r_init;
          auto proj_ci = [](Matrix& c, const Matrix& r, const bool pa) {
            project_native_ci_fast(c, r, pa);
          };
          if (namd_ctx->try_warmstart_z_native(
                  geom_, coeff_, civector_, ctx->table, *refs,
                  nclosed, nact, nvirt, lambda, project_all,
                  *source, apply_rec, proj_ci, z_init, r_init)) {
            double r0_o = 0.0, r0_c = 0.0;
            const double r0_sum = measure_native(*r_init, r0_o, r0_c);
            if (r0_sum < zthresh) {
              result = z_init;
            } else {
              const double ws_thresh = (zmaxiter >= 10) ? 0.8 * zthresh : zthresh;
              auto dx = solve_native_fgmres(r_init, zmaxiter, ws_thresh, lambda, ndet, apply_rec, precondition,
                                            nclosed, nact, nvirt, *refs, project_all);
              result = z_init->copy();
              *result += *dx;
              result->first()->antisymmetrize();
              purify(*result->first(), nclosed, nact, nvirt);
              project_native_ci_fast(*result->second(), *refs, project_all);
            }
            const auto t_aud = chrono::steady_clock::now();
            auto full_img = apply(result);
            auto full_def = full_img->copy();
            *full_def += *source;
            double aud_orb = 0.0, aud_ci = 0.0;
            double aud_sum = measure_native(*full_def, aud_orb, aud_ci);
            if (aud_sum >= zthresh && zmaxiter >= 3) {
              auto dx_p = solve_native_fgmres(full_def, zmaxiter, zthresh, lambda, ndet, apply_rec, precondition,
                                              nclosed, nact, nvirt, *refs, project_all);
              *result += *dx_p;
              full_img = apply(result);
              full_def = full_img->copy();
              *full_def += *source;
              aud_sum = measure_native(*full_def, aud_orb, aud_ci);
            }
            exact_result_img = full_img;
            const bool aud_conv = aud_sum < zthresh;
            std::printf("Z_NATIVE_RECYCLE_AUDIT threshold=%.16e orbital_rms=%.16e scaled_ci_rms=%.16e audit_seconds=%.6f converged=%d\n",
                        zthresh, aud_orb, aud_ci, chrono::duration<double>(chrono::steady_clock::now() - t_aud).count(), int(aud_conv));
            if (!aud_conv)
              throw runtime_error("native CSF NAMD warm-start response failed true residual verification");
            used_namd_z = true;
          }
        }
      }
      if (!used_namd_z) {
        result = solve_native_fgmres(source, zmaxiter, zthresh, lambda, ndet, apply_rec, precondition,
                                     nclosed, nact, nvirt, *refs, project_all, &exact_result_img);
        if (!exact_result_img && last_native_in_ptr == result.get() && last_native_out_copy)
          exact_result_img = last_native_out_copy;
      }
    }

    if (mpi__->size() == 1) {
      lock_guard<mutex> lk(shared_ctx_->mu);
      if (!shared_ctx_->recycle_native.matches(project_all, lambda, orb->size(), ci->size(), ctx->table.get()))
        shared_ctx_->recycle_native.reset(project_all, lambda, orb->size(), ci->size(), ctx->table.get(), total_dof_native);
      shared_ctx_->recycle_native.absorb_pairs(result, exact_result_img, rec_native);
    }

    if (zprof().enabled) { zprof().solve_total += znow() - tsolve0; zprof().report(); }
    if (ctx->audit) {
      // Independent validation of the Hessian action with the compact RHS expanded once.
      ScopedMemberZOrbCache exact_audit_scope(active_zorb_cache_, active_zorb_work_, nullptr, nullptr);
      auto expanded=make_shared<Dvec>(detex,states);
      auto rhs=make_shared<Dvec>(detex,states);
      for (int s=0;s<states;++s) {
        ctx->table->expand(result->second()->element_ptr(0,s),expanded->data(s)->data());
        ctx->table->expand(ci->element_ptr(0,s),rhs->data(s)->data());
      }
      auto check=form_z_sigma(make_shared<PairFile<Matrix,Dvec>>(result->first(),expanded),
                               fullb,detex,cinv,true,lambda,nullptr,nullptr);
      check->first()->antisymmetrize();
      purify(*check->first(),nclosed,nact,nvirt);
      project_out(check->second(),civector_);
      *check->first()+=*orb;
      *check->second()+=*rhs;
      printf("Z_NATIVE_DETERMINANT_AUDIT threshold=%.16e orbital_rms=%.16e scaled_ci_rms=%.16e\n",
             zthresh,check->first()->rms(),lambda*check->second()->rms());
    }
    result->second()->scale(1./lambda);
    if (auto* namd_ctx = ::bagel::namd::active_context())
      namd_ctx->record_z_converged_native(geom_, coeff_, detex, ctx->table, result->first(), result->second(), nclosed, nact, nvirt);
    auto xmat=form_native_z_sigma(result,fullb,cinv,false,1.,action)->first();
    *xmat+=*grad_->first();
    if (zcore)
      add_zcore_orb(*xmat);
    xmat->symmetrize();
    xmat->scale(0.5);
    tie(ctx->zrdm1,ctx->zrdm2)=action.final_rdms(*result->second());
    return make_tuple(result->first(),shared_ptr<const Dvec>(),xmat,zcore);
  }

  // gradient Y and y
  auto source = make_shared<PairFile<Matrix, Dvec>>(*grad_);
  // divide by weight
  if (source->second()->ij() > 1) {
    for (int ij = 0; ij != source->second()->ij(); ++ij)
      source->second()->data(ij)->scale(1.0/fci_->weight(ij));
  }
  // patch frozen core contributions
  if (zcore) {
    // contributions to Y
    add_zcore_orb(*source->first());
    // contributions to y
    if (nact) {
      for (int istate = 0; istate != ref_->nstate(); ++istate) {
        shared_ptr<const Dvec> rdm1deriv = fci_->rdm1deriv(istate);
        for (int i = 0; i != nact; ++i)
          for (int j = 0; j != nact; ++j)
            source->second()->data(istate)->ax_plus_y(gzcore_occ->element(j+nclosed, i+nclosed), rdm1deriv->data(j+nact*i));
      }
      // Restore compressed det_ on fci_->civectors() after FCI::rdm1deriv() mutated it to detex.
      if (fci_->civectors() && fci_->det())
        fci_->civectors()->set_det(fci_->det());
    }
  }
  // antisymmetrize
  source->first()->antisymmetrize();

  purify(*source->first(), nclosed, nact, nvirt);

  // project out Civector from the gradient
  project_out(source->second(), civector_);

  const double lambda = max(sqrt(static_cast<double>(source->second()->size()) / source->first()->size()), 1.0);
  source->second()->scale(1.0/lambda);
  denom->second()->scale(1.0/(lambda*lambda));

  using ZVector = PairFile<Matrix,Dvec>;
  const bool refine=z_option("BAGEL_Z_REFINE");
  const bool compact=z_option("BAGEL_Z_CSF_KRYLOV");
  const double rhs_init_rms = source->first()->rms() + source->second()->rms() * lambda;
  const bool zero_rhs = !refine && rhs_init_rms < 1.0e-30;

  const size_t orb_free_dof = static_cast<size_t>(nclosed) * static_cast<size_t>(nact)
                            + static_cast<size_t>(nclosed) * static_cast<size_t>(nvirt)
                            + static_cast<size_t>(nact) * static_cast<size_t>(nvirt);
  const size_t det_rows = detex->size();
  const size_t nst_det = static_cast<size_t>(ref_->nstate());
  const size_t ci_free_dof = nst_det * (det_rows > nst_det ? det_rows - nst_det : 0);
  const size_t total_dof_det = orb_free_dof + ci_free_dof;
  const size_t pair_bytes_det = std::max<size_t>(1, 2 * (source->first()->size() + source->second()->size()) * sizeof(double));
  const size_t rec_limit_det = std::min<size_t>(40, std::max<size_t>(16, (256ULL * 1024ULL * 1024ULL) / pair_bytes_det));

  // Bounded GCRO Harmonic-Ritz Krylov subspace recycling across Force/NACME targets (single rank, exact operator match)
  const auto& casopt_cfg = casopt::active_config();
  const bool cfg_use_fgmres = casopt_cfg.enabled && casopt_cfg.z_solver == "fgmres";
  ZSubspaceCache<ZVector>::Snapshot snap;
  shared_ptr<ZVector> x0, b_perp;
  bool used_recycle = false;
  bool use_gcro_deflate = false;
  double rel_drop = 1.0;
  if (!zero_rhs && mpi__->size() == 1) {
    lock_guard<mutex> lk(shared_ctx_->mu);
    if (shared_ctx_->recycle_det.matches(project_all, lambda, source->first()->size(), source->second()->size(), detex.get()))
      snap = shared_ctx_->recycle_det.snapshot();
  }
  if (!snap.empty()) {
    if (snap.project_rhs(*source, x0, b_perp, rel_drop)) {
      // Gate Det LinearRM GCRO deflation on correlated RHS (rel_drop < 0.95): projecting out
      // non-invariant directions hurts symmetric LinearRM convergence when RHS is nearly orthogonal.
      if (rel_drop < 0.95) {
        used_recycle = true;
        use_gcro_deflate = (!refine && !cfg_use_fgmres);
      } else if ((refine || cfg_use_fgmres) && rel_drop < 0.99) {
        used_recycle = true;
      }
    }
  }
  if (used_recycle) {
    x0->first()->antisymmetrize();
    purify(*x0->first(), nclosed, nact, nvirt);
    project_out(x0->second(), civector_);
    b_perp->first()->antisymmetrize();
    purify(*b_perp->first(), nclosed, nact, nvirt);
    project_out(b_perp->second(), civector_);
    if (mpi__->rank() == 0)
      cout << "    * Z-CASSCF " << (use_gcro_deflate ? "GCRO" : "Krylov")
           << " recycle: basis=" << snap.size()
           << " rel_residual=" << scientific << setprecision(3) << rel_drop << defaultfloat << endl;
  }
  double solve_thresh = (used_recycle && zmaxiter >= 10) ? 0.25 * zthresh : zthresh;
  shared_ptr<ZVector> solve_rhs = used_recycle ? b_perp : source;
  bool recycle_already_conv = used_recycle && !refine
      && (solve_rhs->first()->rms() + solve_rhs->second()->rms() * lambda < solve_thresh);

  auto precond_det = [&](const shared_ptr<ZVector>& v, const bool deflate_u, bool& degen_flag) {
    shared_ptr<ZVector> raw_r;
    if (deflate_u) raw_r = v->copy();
    *v /= *denom;
    v->first()->antisymmetrize();
    purify(*v->first(), nclosed, nact, nvirt);
    project_out(v->second(), civector_);
    if (deflate_u) {
      const double pn_raw = v->norm();
      auto v_proj = v->copy();
      snap.project_out_QU(*v_proj);
      v_proj->first()->antisymmetrize();
      purify(*v_proj->first(), nclosed, nact, nvirt);
      project_out(v_proj->second(), civector_);
      if (pn_raw > 1.0e-30 && v_proj->norm() > 1.0e-10 * pn_raw) {
        v->first() = v_proj->first();
        v->second() = v_proj->second();
      } else {
        snap.project_out_QU(*raw_r);
        raw_r->first()->antisymmetrize();
        purify(*raw_r->first(), nclosed, nact, nvirt);
        project_out(raw_r->second(), civector_);
        if (raw_r->norm() > 1.0e-30) {
          v->first() = raw_r->first();
          v->second() = raw_r->second();
        } else {
          degen_flag = true;
        }
      }
    }
  };

  // initial guess (verify GCRO initial direction non-degeneracy before building LinearRM)
  shared_ptr<PairFile<Matrix, Dvec>> z = solve_rhs->copy();
  if (!refine && !zero_rhs && !recycle_already_conv) {
    bool init_degen = false;
    precond_det(z, use_gcro_deflate, init_degen);
    if (init_degen && use_gcro_deflate) {
      use_gcro_deflate = false;
      used_recycle = false;
      solve_rhs = source;
      z = solve_rhs->copy();
      bool dummy_degen = false;
      precond_det(z, false, dummy_degen);
    }
    const double zn = z->norm();
    if (zn > 0.0) z->scale(1.0 / zn);
  }

  double rhs_scale = 1.0;
  shared_ptr<ZVector> rm_rhs = solve_rhs;
  unique_ptr<ZKrylovHistory> solver;
  if (!refine && !zero_rhs && !recycle_already_conv) {
    if (used_recycle) {
      const double rn = solve_rhs->norm();
      if (rn > 1.0e-30 && std::isfinite(rn)) {
        rhs_scale = rn;
        rm_rhs = solve_rhs->copy();
        rm_rhs->scale(1.0 / rhs_scale);
      }
    }
    solver.reset(new ZKrylovHistory(zmaxiter, rm_rhs, compact));
  }
  profile_timer.tick_print("Z-CASSCF setup: source and initial guess");

  const bool profile_kh = z_option("BAGEL_Z_PROFILE");
  ZKHContext kh(profile_kh);
  const string csf_path_str = casopt::active_config().enabled ? casopt::active_config().z_csf_table : string();
  const char* csf_path = csf_path_str.empty() ? nullptr : csf_path_str.c_str();
  int csf_requested=(csf_path && *csf_path) ? 1 : 0;
  if (mpi__->size()>1) {
    mpi__->allreduce(&csf_requested,1);
    if (csf_requested) throw invalid_argument("Z CSF action currently requires one MPI rank");
  }
  if (csf_requested) {
    if (!nact || detex->size()>size_t(numeric_limits<int>::max()))
      throw invalid_argument("Z CSF action requires a nonempty active space within LP64 BLAS limits");
    vector<double> weights(ref_->nstate());
    for (int i=0; i<ref_->nstate(); ++i) weights[i]=fci_->weight(i);
    kh.csf.reset(new ZCSFAction(csf_path,*civector_,std::move(weights)));
    profile_timer.tick_print("Z-CASSCF setup: CSF reference excitations");
  }
  shared_ptr<const ZResponseDensity> response;
  if (z_option("BAGEL_Z_RESPONSE_CACHE") && !kh.csf && nact && detex->size() <= size_t(numeric_limits<int>::max())) {
    {
      lock_guard<mutex> lk(shared_ctx_->mu);
      response = shared_ctx_->det_response_cache;
    }
    if (!response) {
      vector<double> weights(ref_->nstate());
      for (int i = 0; i < ref_->nstate(); ++i) weights[i] = fci_->weight(i);
      response = make_shared<ZResponseDensity>(civector_, detex, weights);
      lock_guard<mutex> lk(shared_ctx_->mu);
      shared_ctx_->det_response_cache = response;
      profile_timer.tick_print("Z-CASSCF setup: reference excitation cache");
    }
  }

  const bool cache_kh = z_option("BAGEL_Z_KH_CACHE") && !kh.csf && nact && z_reference_plan::cache_fixed_ci;
  const string& tr_cfg = casopt::active_config().z_trial_reuse;
  if (casopt::active_config().enabled) {
    kh.mode = (tr_cfg == "on") ? "1" : (tr_cfg == "off" ? "0" : "auto");
  } else {
    kh.mode = "0";
  }
  if (kh.mode != "0" && kh.mode != "1" && kh.mode != "auto")
    throw invalid_argument("BAGEL_Z_TRIAL_REUSE must be 0, 1 or auto");
  if (kh.csf) kh.reason = "csf";
  else if (kh.mode != "0") {
    kh.budget = trial_workspace_budget();
    const auto det = z->second()->det();
    if (!response) kh.reason = "no_ordered_producer";
    else if (mpi__->size() != 1) kh.reason = "distributed_roots";
    else if (!response->supports_trial_sigma(*z->second())) kh.reason = "determinant_layout";
    else {
      const size_t n = det->norb(), nd = det->size(), states = z->second()->ij();
      kh.workspace = z_trial_plan::workspace_bytes(n, nd, states);
      if (!z_trial_plan::eligible(n, nd, states, mpi__->size(), kh.budget)) kh.reason = "workspace";
      else {
        for (size_t ip = 0; ip < n*(n+1)/2; ++ip)
          kh.links += det->phia(ip).size()*det->lenb() + det->phib(ip).size()*det->lena();
        kh.use_shared = kh.mode == "1" || z_trial_plan::select(n, nd, states, mpi__->size(), kh.budget, kh.links);
        kh.reason = kh.use_shared ? "project" : "cost";
      }
    }
  }
  ZKHContext* active_kh = (kh.csf || profile_kh || cache_kh || kh.mode != "0") ? &kh : nullptr;
  if (cache_kh) {
    const auto start = ZKHContext::start(profile_kh);
    {
      lock_guard<mutex> lk(shared_ctx_->mu);
      kh.cache = shared_ctx_->det_kh_cache;
    }
    if (!kh.cache) {
      if (civector_ && fci_->det() && (!civector_->det() || !civector_->det()->compress()))
        civector_->set_det(fci_->det());
      const auto& native = static_cast<const KnowlesHandy&>(*fci_);
      kh.cache = make_shared<KHReferenceExcitations>(native.cache_excitations(civector_));
      lock_guard<mutex> lk(shared_ctx_->mu);
      shared_ctx_->det_kh_cache = kh.cache;
      if (profile_kh) kh.cache_setup = ZKHContext::seconds(start);
      profile_timer.tick_print("Z-CASSCF setup: native KH reference cache");
    }
  }

  cout << "  === CASSCF Z-vector iteration ===" << endl << endl;

  Timer timer;
  const auto loop_start = ZKHContext::start(profile_kh);
  double orbital_rms = 0.0, ci_rms = 0.0;
  shared_ptr<ZVector> result;
  vector<pair<shared_ptr<const ZVector>, shared_ptr<const ZVector>>> rec_det;
  auto record_det = [&](const shared_ptr<const ZVector>& v_in,
                        const shared_ptr<const ZVector>& s_out) {
    if (mpi__->size() != 1) return;
    if (rec_det.size() >= rec_limit_det)
      rec_det.erase(rec_det.begin());
    rec_det.emplace_back(v_in->copy(), s_out);
  };
  if (!used_recycle && !zero_rhs && mpi__->size() == 1) {
    if (auto* namd_ctx = ::bagel::namd::active_context()) {
      auto apply_det_ws = [&](const shared_ptr<ZVector>& v) {
        auto sig = form_z_sigma(v, fullb, detex, cinv, /*antisym*/true, lambda, response.get(), active_kh);
        sig->first()->antisymmetrize();
        purify(*sig->first(), nclosed, nact, nvirt);
        project_out(sig->second(), civector_);
        record_det(v, sig->copy());
        return sig;
      };
      shared_ptr<ZVector> z_init, r_init;
      if (namd_ctx->try_warmstart_z_det(
              geom_, coeff_, civector_, nclosed, nact, nvirt, lambda,
              *source, apply_det_ws, project_out, z_init, r_init)) {
        x0 = z_init;
        b_perp = r_init;
        x0->first()->antisymmetrize();
        purify(*x0->first(), nclosed, nact, nvirt);
        project_out(x0->second(), civector_);
        b_perp->first()->antisymmetrize();
        purify(*b_perp->first(), nclosed, nact, nvirt);
        project_out(b_perp->second(), civector_);
        used_recycle = true;
        use_gcro_deflate = false;
        solve_thresh = (zmaxiter >= 10) ? 0.25 * zthresh : zthresh;
        solve_rhs = b_perp;
        recycle_already_conv = !refine
            && (solve_rhs->first()->rms() + solve_rhs->second()->rms() * lambda < solve_thresh);
        if (!refine && !recycle_already_conv) {
          z = solve_rhs->copy();
          bool dummy_degen = false;
          precond_det(z, false, dummy_degen);
          const double zn = z->norm();
          if (zn > 0.0) z->scale(1.0 / zn);
          const double rn = solve_rhs->norm();
          if (rn > 1.0e-30 && std::isfinite(rn)) {
            rhs_scale = rn;
            rm_rhs = solve_rhs->copy();
            rm_rhs->scale(1.0 / rhs_scale);
          } else {
            rhs_scale = 1.0;
            rm_rhs = solve_rhs;
          }
          solver.reset(new ZKrylovHistory(zmaxiter, rm_rhs, compact));
        }
      }
    }
  }
  const bool use_fgmres = !refine && !zero_rhs && !recycle_already_conv && cfg_use_fgmres;
  bool need_linear_rm = !refine && !zero_rhs && !recycle_already_conv && !use_fgmres;
  if (zero_rhs) {
    result = source->clone();
    result->zero();
  } else if (recycle_already_conv) {
    result = x0->copy();
    orbital_rms = solve_rhs->first()->rms();
    ci_rms = solve_rhs->second()->rms() * lambda;
  } else if (refine) {
    auto apply = [&](const shared_ptr<ZVector>& trial, ZAction kind) {
      const auto t0 = ZKHContext::start(profile_kh);
      const bool scheduled = kind==ZAction::Inner;
      auto image = form_z_sigma(trial,fullb,detex,cinv,true,lambda,
                                scheduled ? response.get() : nullptr,scheduled ? active_kh : nullptr);
      image->first()->antisymmetrize();
      purify(*image->first(),nclosed,nact,nvirt);
      project_out(image->second(),civector_);
      if (kind!=ZAction::Verify) {
        ++kh.iterations;
        record_det(trial, image->copy());
      }
      if (profile_kh) kh.sigma+=ZKHContext::seconds(t0);
      return image;
    };
    auto precondition = [&](const shared_ptr<ZVector>& trial) {
      *trial /= *denom;
      project_out(trial->second(),civector_);
    };
    auto monitor = [&](int it,double orb,double ci) {
      cout << setw(10) << it << " " << setw(17) << setprecision(10) << orb
           << setw(17) << ci << setw(10) << setprecision(2) << timer.tick() << endl;
    };
    result=refine_z(solve_rhs,zmaxiter,zthresh,lambda,compact,apply,precondition,monitor,orbital_rms,ci_rms);
    if (used_recycle) result->ax_plus_y(1.0, x0);
  } else if (use_fgmres) {
    casopt::SymmetricAOTHCK z_thc;
    casopt::ZThcTerm1Cache z_thc_t1;
    const ZOrbitalCache* zc = active_zorb_cache_;
    if (casopt_cfg.z_preconditioner == "thc" && zc && zc->ready && zc->fulld &&
        zc->fulld->block().size() == 1 && fullb && fullb->block().size() == 1 && mpi__->size() == 1) {
      const double tz0 = znow();
      if (z_thc.build(geom_, casopt_cfg, nullptr, /*keep_D=*/true)) {
        const double* rdm1_ptr = nact ? ref_->rdm1_av()->data() : nullptr;
        z_thc_t1.build(z_thc, *geom_->df(), fullb->block(0)->data(), zc->fulld->block(0)->data(),
                       rdm1_ptr, static_cast<int>(zc->naux), nclosed, nact, casopt_cfg.df_pair_tile);
        if (mpi__->rank() == 0) {
          cout << "    * CASOPT Z-FGMRES THC preconditioner built: P=" << z_thc.P
               << " (rank=" << z_thc.rank << ") in " << fixed << setprecision(3)
               << (znow() - tz0) << " s" << endl;
        }
      }
    }
    auto apply_exact = [&](const shared_ptr<const ZVector>& trial) {
      ScopedZThcTerm1 exact_guard(nullptr);
      const auto t0 = ZKHContext::start(profile_kh);
      auto image = form_z_sigma(trial, fullb, detex, cinv, /*antisym*/true, lambda, response.get(), active_kh);
      if (profile_kh) kh.sigma += ZKHContext::seconds(t0);
      image->first()->antisymmetrize();
      purify(*image->first(), nclosed, nact, nvirt);
      project_out(image->second(), civector_);
      record_det(trial, image->copy());
      return image;
    };
    auto apply_diag = [&](const shared_ptr<const ZVector>& rhs) {
      auto out = rhs->copy();
      *out /= *denom;
      out->first()->antisymmetrize();
      purify(*out->first(), nclosed, nact, nvirt);
      project_out(out->second(), civector_);
      return out;
    };
    size_t inner_thc_calls = 0;
    auto apply_thc_approx = [&](const shared_ptr<const ZVector>& trial) {
      ScopedZThcTerm1 thc_guard(&z_thc_t1);
      ++inner_thc_calls;
      auto image = form_z_sigma(trial, fullb, detex, cinv, /*antisym*/true, lambda, response.get(), active_kh);
      image->first()->antisymmetrize();
      purify(*image->first(), nclosed, nact, nvirt);
      project_out(image->second(), civector_);
      return image;
    };
    auto apply_precond = [&](const shared_ptr<const ZVector>& v) -> shared_ptr<ZVector> {
      if (z_thc_t1.ready) {
        return casopt::solve_inner_gmres_z<ZVector>(v, casopt_cfg.z_inner_maxiter, casopt_cfg.z_inner_rtol,
                                                    apply_thc_approx, apply_diag);
      }
      return apply_diag(v);
    };
    auto monitor = [&](int it, double orb, double ci) {
      cout << setw(10) << it << " " << setw(17) << setprecision(10) << orb
           << setw(17) << ci << setw(10) << setprecision(2) << timer.tick() << endl;
    };
    size_t outer_calls = 0;
    bool fgmres_conv = false;
    result = casopt::solve_fgmres_z<ZVector>(solve_rhs, zmaxiter, casopt_cfg.z_restart, zthresh, lambda,
                                             apply_exact, apply_precond, monitor, orbital_rms, ci_rms, outer_calls,
                                             &fgmres_conv);
    kh.iterations = outer_calls;
    if (mpi__->rank() == 0) {
      cout << "    * CASOPT Z-FGMRES finished: outer_exact=" << outer_calls
           << " inner_thc=" << inner_thc_calls
           << " converged=" << (fgmres_conv ? "yes" : "no") << endl;
    }
    z_thc.release();
    if (!fgmres_conv) {
      if (mpi__->rank() == 0) {
        cout << "    * CASOPT Z-FGMRES did not converge (res=" << scientific << setprecision(3)
             << (orbital_rms + ci_rms) << " >= " << zthresh
             << "); falling back to exact LinearRM!" << defaultfloat << endl;
      }
      result.reset();
      kh.iterations = 0;
      orbital_rms = 0.0;
      ci_rms = 0.0;
      z = solve_rhs->copy();
      bool dummy_degen = false;
      precond_det(z, false, dummy_degen);
      const double zn = z->norm();
      if (zn > 0.0) z->scale(1.0 / zn);
      need_linear_rm = true;
    } else if (used_recycle) {
      result->ax_plus_y(1.0, x0);
    }
  }
  if (need_linear_rm) {
    bool gcro_degen = false;
    const double stop_thresh = used_recycle ? solve_thresh : zthresh;
    for (int iter = 0; iter != zmaxiter; ++iter) {
      // given z, computes sigma (before anti-symmetrization)
      const auto sigma_start = ZKHContext::start(profile_kh);
      shared_ptr<PairFile<Matrix, Dvec>> sigma = form_z_sigma(z, fullb, detex, cinv, /*antisym*/true, lambda, response.get(), active_kh);
      if (profile_kh) kh.sigma += ZKHContext::seconds(sigma_start);
      ++kh.iterations;
      sigma->first()->antisymmetrize();
      purify(*sigma->first(), nclosed, nact, nvirt);
      project_out(sigma->second(), civector_);
      record_det(z, sigma->copy());

      if (use_gcro_deflate) {
        const double fn = sigma->norm();
        snap.project_out_W(*sigma);
        sigma->first()->antisymmetrize();
        purify(*sigma->first(), nclosed, nact, nvirt);
        project_out(sigma->second(), civector_);
        if (fn > 1.0e-30 && sigma->norm() < 1.0e-10 * fn) {
          gcro_degen = true;
          break;
        }
      }

      const auto rm_start = ZKHContext::start(profile_kh);
      z = solver->compute_residual(z, sigma);
      if (profile_kh) kh.linear_rm += ZKHContext::seconds(rm_start);

      orbital_rms = rhs_scale * z->first()->rms();
      ci_rms = rhs_scale * z->second()->rms() * lambda;
      cout << setw(10) << iter << " " << setw(17) << setprecision(10) << orbital_rms
           << setw(17) << ci_rms << setw(10) << setprecision(2) << timer.tick() << endl;
      if (orbital_rms + ci_rms < stop_thresh) break;

      precond_det(z, use_gcro_deflate, gcro_degen);
      if (gcro_degen) break;
      const double zn = z->norm();
      if (!(zn > 0.0) || !std::isfinite(zn)) break;
      z->scale(1.0 / zn);
    }
    if (use_gcro_deflate && !gcro_degen) {
      auto y_sol = solver->civec();
      if (rhs_scale != 1.0) y_sol->scale(rhs_scale);
      // Reconstruct exact full-space solution: x = y - U W^T (b + A y)
      auto Ay = form_z_sigma(y_sol, fullb, detex, cinv, /*antisym*/true, lambda, response.get(), active_kh);
      Ay->first()->antisymmetrize();
      purify(*Ay->first(), nclosed, nact, nvirt);
      project_out(Ay->second(), civector_);
      auto b_plus_Ay = source->copy();
      *b_plus_Ay += *Ay;
      shared_ptr<ZVector> est_res;
      snap.reconstruct(*y_sol, *b_plus_Ay, result, est_res);
      result->first()->antisymmetrize();
      purify(*result->first(), nclosed, nact, nvirt);
      project_out(result->second(), civector_);
    } else if (use_gcro_deflate && gcro_degen) {
      if (mpi__->rank() == 0)
        cout << "    * Z-CASSCF Det GCRO fallback to undeflated LinearRM" << endl;
      ZKrylovHistory fb_solver(zmaxiter, source, compact);
      auto fz = source->copy();
      bool dummy_degen = false;
      precond_det(fz, false, dummy_degen);
      const double fzn = fz->norm();
      if (fzn > 0.0 && std::isfinite(fzn)) {
        fz->scale(1.0 / fzn);
        for (int iter = 0; iter != zmaxiter; ++iter) {
          auto fsigma = form_z_sigma(fz, fullb, detex, cinv, /*antisym*/true, lambda, response.get(), active_kh);
          ++kh.iterations;
          fsigma->first()->antisymmetrize();
          purify(*fsigma->first(), nclosed, nact, nvirt);
          project_out(fsigma->second(), civector_);
          record_det(fz, fsigma->copy());
          fz = fb_solver.compute_residual(fz, fsigma);
          orbital_rms = fz->first()->rms();
          ci_rms = fz->second()->rms() * lambda;
          cout << setw(10) << iter << " " << setw(17) << setprecision(10) << orbital_rms
               << setw(17) << ci_rms << setw(10) << setprecision(2) << timer.tick() << endl;
          if (orbital_rms + ci_rms < zthresh) break;
          precond_det(fz, false, dummy_degen);
          const double zn = fz->norm();
          if (!(zn > 0.0) || !std::isfinite(zn)) break;
          fz->scale(1.0 / zn);
        }
        result = fb_solver.civec();
      } else {
        result = source->clone();
        result->zero();
      }
    } else {
      result = solver->civec();
      if (rhs_scale != 1.0) result->scale(rhs_scale);
      if (used_recycle) result->ax_plus_y(1.0, x0);
    }
  }
  if (profile_kh) kh.loop = ZKHContext::seconds(loop_start);
  profile_timer.tick_print("Z-CASSCF iterations");
  if (mpi__->rank()==0)
    std::printf("Z_STOP threshold=%.16e orbital_rms=%.16e scaled_ci_rms=%.16e iterations=%zu\n",
                zthresh,orbital_rms,ci_rms,kh.iterations);

  shared_ptr<const ZVector> exact_result_img;
  const bool need_verify = (!refine && z_option("BAGEL_Z_VERIFY_RESIDUAL")) || used_recycle;
  if (need_verify) {
    const auto t0 = chrono::steady_clock::now();
    // Evaluate b + A z in the common determinant coordinates through the exact native path (bypassing cache).
    auto eval_exact_true = [&](const shared_ptr<const ZVector>& vec) {
      ScopedMemberZOrbCache exact_audit_scope(active_zorb_cache_, active_zorb_work_, nullptr, nullptr);
      ScopedZThcTerm1 exact_thc_audit_scope(nullptr);
      auto img = form_z_sigma(vec, fullb, detex, cinv, true, lambda, nullptr, nullptr);
      img->first()->antisymmetrize();
      purify(*img->first(), nclosed, nact, nvirt);
      project_out(img->second(), civector_);
      return img;
    };
    auto fresh_img = eval_exact_true(result);
    auto fresh = fresh_img->copy();
    *fresh += *source;
    double orb = fresh->first()->rms(), ci = fresh->second()->rms()*lambda;
    const double verify_tol = used_recycle ? zthresh : std::max(zthresh, 1.0e-8);
    const bool allow_unconv_flag = casopt::active_config().z_allow_unconverged;

    // If recurrence or recycling drifted slightly above verify_tol, run one exact unit-scaled defect-correction polish.
    if (!allow_unconv_flag && std::isfinite(orb) && std::isfinite(ci)
        && (orb + ci) > verify_tol && zmaxiter >= 3) {
      const double pol_target = std::min(0.25 * zthresh, 0.5 * verify_tol);
      const int pol_max = std::max(20, zmaxiter);
      const double p_scale_raw = fresh->norm();
      const double p_scale = (p_scale_raw > 1.0e-30 && std::isfinite(p_scale_raw)) ? p_scale_raw : 1.0;
      auto fresh_scaled = fresh->copy();
      if (p_scale != 1.0) fresh_scaled->scale(1.0 / p_scale);
      ZKrylovHistory pol_solver(pol_max, fresh_scaled, compact);
      auto pz = fresh_scaled->copy();
      bool dummy_degen = false;
      precond_det(pz, false, dummy_degen);
      const double pzn = pz->norm();
      if (pzn > 0.0 && std::isfinite(pzn)) {
        pz->scale(1.0 / pzn);
        for (int piter = 0; piter < pol_max; ++piter) {
          auto psigma = form_z_sigma(pz, fullb, detex, cinv, true, lambda, response.get(), active_kh);
          psigma->first()->antisymmetrize();
          purify(*psigma->first(), nclosed, nact, nvirt);
          project_out(psigma->second(), civector_);
          record_det(pz, psigma->copy());
          pz = pol_solver.compute_residual(pz, psigma);
          if (p_scale * (pz->first()->rms() + pz->second()->rms() * lambda) < pol_target) break;
          precond_det(pz, false, dummy_degen);
          const double nrm = pz->norm();
          if (!(nrm > 0.0) || !std::isfinite(nrm)) break;
          pz->scale(1.0 / nrm);
        }
        result->ax_plus_y(p_scale, pol_solver.civec());
        fresh_img = eval_exact_true(result);
        fresh = fresh_img->copy();
        *fresh += *source;
        orb = fresh->first()->rms();
        ci = fresh->second()->rms() * lambda;
      }
    }

    exact_result_img = fresh_img;
    if (mpi__->rank()==0)
      std::printf("Z_TRUE_RESIDUAL threshold=%.16e orbital_rms=%.16e scaled_ci_rms=%.16e "
                  "iteration_sum=%.16e seconds=%.6f\n", zthresh,orb,ci,orbital_rms+ci_rms,
                  chrono::duration<double>(chrono::steady_clock::now()-t0).count());
    if (!allow_unconv_flag &&
        (!std::isfinite(orb) || !std::isfinite(ci) || (orb + ci) > verify_tol)) {
      throw std::runtime_error("Z-CASSCF true residual verification failed: orb+ci exceeds tolerance");
    }
  }
  profile_timer.tick_print("Z-CASSCF true residual audit");

  // Record converged solution and Krylov pairs before scaling result->second() by 1/lambda
  if (!zero_rhs && mpi__->size() == 1) {
    lock_guard<mutex> lk(shared_ctx_->mu);
    if (!shared_ctx_->recycle_det.matches(project_all, lambda, source->first()->size(), source->second()->size(), detex.get()))
      shared_ctx_->recycle_det.reset(project_all, lambda, source->first()->size(), source->second()->size(), detex.get(), total_dof_det);
    shared_ctx_->recycle_det.absorb_pairs(result, exact_result_img, rec_det);
  }

  result->second()->scale(1.0/lambda);
  if (auto* namd_ctx = ::bagel::namd::active_context())
    namd_ctx->record_z_converged_det(geom_, coeff_, result->first(), result->second(), nclosed, nact, nvirt);
  const auto final_start = ZKHContext::start(profile_kh);
  shared_ptr<Matrix> xmat = form_z_sigma(result, fullb, detex, cinv, /*antisym*/false, 1.0, response.get(),
                                         kh.csf ? &kh : nullptr)->first();
  if (profile_kh) kh.final_sigma = ZKHContext::seconds(final_start);
  profile_timer.tick_print("Z-CASSCF final sigma");

  *xmat += *grad_->first();
  if (zcore)
    add_zcore_orb(*xmat);
  xmat->symmetrize();
  xmat->scale(0.5); // due to convention
  profile_timer.tick_print("Z-CASSCF final assembly");
  if (active_kh) kh.report();
  if (zprof().enabled && mpi__->rank() == 0) zprof().report();
  return make_tuple(result->first(), result->second(), xmat, zcore);
}


shared_ptr<PairFile<Matrix,Dvec>>
  CPCASSCF::form_sigma(shared_ptr<const PairFile<Matrix,Dvec>> z,
                       shared_ptr<const DFFullDist> fullb, shared_ptr<const Determinants> detex, shared_ptr<const Matrix> cinv,
                       const bool antisym, const double lambda, const ZResponseDensity* response) const {
  return form_z_sigma(z, fullb, detex, cinv, antisym, lambda, response, nullptr);
}

shared_ptr<Htilde> CPCASSCF::complete_orbital_sigma(const shared_ptr<const Matrix>& z0,
        const shared_ptr<const DFFullDist>& fullb, const shared_ptr<const Matrix>& cinv,
        bool antisym, const shared_ptr<Matrix>& sigmaorb) const {
  const size_t nmobasis = coeff_->mdim();
  const size_t nocca = ref_->nocc();
  const int nclosed = ref_->nclosed();
  const int nact = ref_->nact();

  shared_ptr<RDM<1>> rdm1_av = nact ? ref_->rdm1_av()->copy() : nullptr;
  shared_ptr<RDM<2>> rdm2_av = nact ? ref_->rdm2_av()->copy() : nullptr;

  // computation of Atilde.
  const bool prof = zprof().enabled;
  const double to0 = prof ? znow() : 0.0;
  auto cz0 = make_shared<Matrix>(*coeff_ * *z0);
  auto cz0cinv = make_shared<Matrix>(*cz0 * *cinv);
  const MatView ocz0 = cz0->slice(0, nocca);

  // [G_ij,kl (kl|D)] [(D|jS)+(D|Js)]   (capital denotes a Z transformed index)
  // (D|jx) -> (D|jS)
  const ZOrbitalCache* zc = active_zorb_cache_;
  ZOrbitalWork* zw = active_zorb_work_;
  if (zc && zw && zc->ready) {
    // Term 0: buf0(nu, i) = sum_mu cz0cinv(mu, nu) * M0(mu, i) = cz0cinv^T * M0
    Matrix buf(*cz0cinv % *zc->M0);
    const casopt::ZThcTerm1Cache* zthc = active_zthc_term1();
    if (zthc && zthc->ready) {
      // Fast THC inner preconditioner for Term 1 (0.42 GF vs 154.5 GF on TPE!)
      zthc->add_term1(ocz0.data(), ocz0.ndim(), buf.data());
    } else if (zc->naux > 0 && zc->nbasis > 0 && zc->nocca > 0 &&
               zc->naux * zc->nbasis <= static_cast<size_t>(numeric_limits<int>::max()) &&
               zc->nbasis <= static_cast<size_t>(numeric_limits<int>::max()) &&
               zc->nocca <= static_cast<size_t>(numeric_limits<int>::max())) {
      // Term 1 (exact DF, 24 MiB L3-resident mu-slab + full-MKL AVX-512 contraction):
      //   P_slab(E, mu_loc, i) = sum_j fulld_J(E, j, i) * ocz0(m0 + mu_loc, j)   [<= 24 MiB in L3]
      //   buf(nu, i) += 2.0 * sum_{E, mu_loc} df(E, m0 + mu_loc, nu) * P_slab(E, mu_loc, i)
      const size_t naux = zc->naux, nbas = zc->nbasis, nocc = zc->nocca;
      const size_t bm = zc->tmp01_bm;
      const double* fdj = zc->fulld_J->block(0)->data();
      const double* df_ptr = geom_->df()->block(0)->data();
      const double* ocz_ptr = ocz0.data();
      const int ocz_ld = ocz0.ndim();
      double* P_slab = zw->P_slab.data();
      const int nth = std::max(1, ::bagel::thread_budget::worker_threads());
      bool do_par = (nth > 1 && (nbas >= 8 || nocc >= 4));
#ifdef _OPENMP
      if (omp_in_parallel()) do_par = false;
#else
      do_par = false;
#endif
      const size_t e_tiles = (do_par && nocc < static_cast<size_t>(nth))
          ? std::max<size_t>(1, std::min<size_t>(std::max<size_t>(1, naux / 128),
                                                 (static_cast<size_t>(nth) + nocc - 1) / nocc))
          : 1;
      const size_t de_base = (naux + e_tiles - 1) / e_tiles;
      const size_t n_p_tasks = nocc * e_tiles;
      const int ld_df = static_cast<int>(naux * nbas);

      for (size_t m0 = 0; m0 < nbas; m0 += bm) {
        const size_t cur_bm = std::min(bm, nbas - m0);
        const size_t K_slab = naux * cur_bm;
#ifdef _OPENMP
        #pragma omp parallel num_threads(nth) if(do_par)
#endif
        {
          LocalMKLGuard mkl_guard(do_par);
#ifdef _OPENMP
          #pragma omp for schedule(static)
#endif
          for (size_t tidx = 0; tidx < n_p_tasks; ++tidx) {
            const size_t i = tidx / e_tiles;
            const size_t et = tidx % e_tiles;
            const size_t e0 = et * de_base;
            if (e0 >= naux) continue;
            const size_t cur_de = std::min(de_base, naux - e0);
            dgemm_("N", "T", static_cast<int>(cur_de), static_cast<int>(cur_bm), static_cast<int>(nocc),
                   1.0, fdj + e0 + i * naux * nocc, static_cast<int>(naux),
                   ocz_ptr + m0, ocz_ld,
                   0.0, P_slab + e0 + i * K_slab, static_cast<int>(naux));
          }
        }
        dgemm_("T", "N", static_cast<int>(nbas), static_cast<int>(nocc), static_cast<int>(K_slab),
               2.0, df_ptr + m0 * naux, ld_df,
               P_slab, static_cast<int>(K_slab),
               1.0, buf.data(), static_cast<int>(nbas));
      }
    } else {
      shared_ptr<const DFHalfDist> tmp1 = apply_J_half_fast(geom_->df()->compute_half_transform(ocz0));
      buf += *tmp1->form_2index(zc->fulld, 2.0);
    }
    const Matrix cbuf(*coeff_ % buf);
    sigmaorb->add_block(1.0, 0, 0, nmobasis, nocca, cbuf);
  } else {
    shared_ptr<DFFullDist> tmp0 = halfj_->compute_second_transform(cz0cinv);
    shared_ptr<const DFHalfDist> tmp1 = apply_J_half_fast(geom_->df()->compute_half_transform(ocz0));
    tmp0->ax_plus_y(1.0, tmp1);
    shared_ptr<const DFFullDist> fulld = nact ? fullb->apply_2rdm(*rdm2_av, *rdm1_av, nclosed, nact)
                                              : fullb->apply_closed_2RDM();
    shared_ptr<const Matrix> buf = tmp0->form_2index(fulld, 2.0); // Factor of 2
    const Matrix cbuf(*coeff_ % *buf);
    sigmaorb->add_block(1.0, 0, 0, nmobasis, nocca, cbuf);
  }
  const double to1 = prof ? znow() : 0.0;
  // [G_ij,kl (Kl|D)+(kL|D)] (D|sj)
  // Fused L2-resident a-slab kernel eliminates per-iteration fullz/tmp DFBlock heap allocs
  // and serial symmetrize + apply_2rdm loops while populating orb_4idx slices lock-free.
  shared_ptr<DFFullDist> fullz;
  const bool fused_fullz_ok =
      zc && zw && zc->ready && halfj_ && halfj_->block().size() == 1 &&
      halfj_->block(0)->asize() == zc->naux &&
      halfj_->block(0)->b1size() == nocca &&
      halfj_->block(0)->b2size() == zc->nbasis &&
      zc->naux > 0 && nocca > 0 && zc->nbasis > 0 &&
      zc->nbasis <= static_cast<size_t>(numeric_limits<int>::max()) &&
      nocca <= static_cast<size_t>(numeric_limits<int>::max()) &&
      zc->naux <= static_cast<size_t>(numeric_limits<int>::max()) / std::max<size_t>(1, nocca);
  if (fused_fullz_ok) {
    const size_t naux = zc->naux, nbas = zc->nbasis, nocc = nocca;
    const size_t nc = static_cast<size_t>(nclosed);
    const size_t na = static_cast<size_t>(nact);
    const size_t na2 = na * na;
    const double* hj_ptr = halfj_->block(0)->data();
    const double* ocz_ptr = ocz0.data();
    const int ocz_ld = ocz0.ndim();
    const double* rdm1_ptr = nact ? zc->rdm1_av_vec.data() : nullptr;
    const double* rdm2_ptr = nact ? zc->rdm2_av_vec.data() : nullptr;
    const bool rdm1_nat = zc->rdm1_natural;
    const bool need_4idx = (antisym && nact > 0);

    int nth = std::max(1, ::bagel::thread_budget::worker_threads());
    bool do_par = (nth > 1 && naux > 1);
#ifdef _OPENMP
    if (omp_in_parallel()) do_par = false;
#else
    do_par = false;
#endif
    if (!do_par) nth = 1;

    // Keep fz_slab + tmp_slab <= 1.5 MiB per thread (L2-hot) with >= 2*nth slabs
    const size_t nocc2_bytes = std::max<size_t>(1, nocc * nocc * sizeof(double));
    size_t da = std::max<size_t>(4, (768ULL * 1024ULL) / nocc2_bytes);
    const size_t target_slabs = static_cast<size_t>(nth) * 2;
    da = std::min(da, std::max<size_t>(4, (naux + target_slabs - 1) / target_slabs));
    da = std::min(da, static_cast<size_t>(32));
    da = std::max<size_t>(1, std::min(da, naux));
    const size_t nslabs = (naux + da - 1) / da;
    const size_t bmu = std::min<size_t>(64, nbas);
    const size_t mat_elems = nbas * nocc;
    if (zw->fullz_buf_all.size() < static_cast<size_t>(nth) * mat_elems)
      zw->fullz_buf_all.resize(static_cast<size_t>(nth) * mat_elems);

    std::atomic<bool> failed{false};
    std::exception_ptr eptr;
    std::mutex emu;
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth) if(do_par)
#endif
    {
      LocalMKLGuard mkl_guard(do_par);
#ifdef _OPENMP
      const int tid = do_par ? omp_get_thread_num() : 0;
#else
      const int tid = 0;
#endif
      double* buf_loc = zw->fullz_buf_all.data() + static_cast<size_t>(tid) * mat_elems;
      std::fill_n(buf_loc, mat_elems, 0.0);

      vector<double> hj_tile, fz_slab, tmp_slab, diagsum_c, diagsum_a;
      vector<double> fz_aa_loc, tmp_aa_loc, fz_ca_loc, tmp_ca_loc;
      bool alloc_ok = false;
      try {
        hj_tile.resize(da * nocc * bmu);
        fz_slab.resize(da * nocc * nocc);
        tmp_slab.resize(da * nocc * nocc);
        diagsum_c.resize(da);
        if (nact > 0) {
          diagsum_a.resize(da);
          fz_aa_loc.resize(da * na2);
          tmp_aa_loc.resize(da * na2);
          if (!rdm1_nat && nclosed > 0) {
            fz_ca_loc.resize(da * nc * na);
            tmp_ca_loc.resize(da * nc * na);
          }
        }
        alloc_ok = true;
      } catch (...) {
        failed.store(true, std::memory_order_relaxed);
        std::lock_guard<std::mutex> lk(emu);
        if (!eptr) eptr = std::current_exception();
      }

#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t sidx = 0; sidx < nslabs; ++sidx) {
        if (!alloc_ok || failed.load(std::memory_order_relaxed)) continue;
        try {
          const size_t a0 = sidx * da;
          const size_t cur_da = std::min(da, naux - a0);
          const size_t da_nocc = cur_da * nocc;
          const int i_da = static_cast<int>(cur_da);
          const int i_danocc = static_cast<int>(da_nocc);
          const int i_nocc = static_cast<int>(nocc);

          // Step 1: fz_slab(d, i, j) = sum_mu halfj_(a0+d, i, mu) * ocz0(mu, j)
          for (size_t mu0 = 0; mu0 < nbas; mu0 += bmu) {
            const size_t cur_bmu = std::min(bmu, nbas - mu0);
            for (size_t ml = 0; ml < cur_bmu; ++ml) {
              const double* src_mu = hj_ptr + a0 + (mu0 + ml) * naux * nocc;
              double* dst_mu = hj_tile.data() + ml * da_nocc;
              for (size_t i = 0; i < nocc; ++i)
                copy_n(src_mu + i * naux, cur_da, dst_mu + i * cur_da);
            }
            const double beta = (mu0 == 0) ? 0.0 : 1.0;
            dgemm_("N", "N", i_danocc, i_nocc, static_cast<int>(cur_bmu),
                   1.0, hj_tile.data(), i_danocc,
                   ocz_ptr + mu0, ocz_ld,
                   beta, fz_slab.data(), i_danocc);
          }

          // Step 2: symmetrize fz_slab in L2 (exact DFBlock::symmetrize: A + A^T, diagonal doubled)
          for (size_t i = 0; i < nocc; ++i) {
            double* diag = fz_slab.data() + cur_da * (i + nocc * i);
            for (size_t d = 0; d < cur_da; ++d) diag[d] *= 2.0;
            for (size_t j = i + 1; j < nocc; ++j) {
              double* p1 = fz_slab.data() + cur_da * (i + nocc * j);
              double* p2 = fz_slab.data() + cur_da * (j + nocc * i);
              for (size_t d = 0; d < cur_da; ++d) {
                const double v = p1[d] + p2[d];
                p1[d] = v;
                p2[d] = v;
              }
            }
          }

          // Step 3: closed diagonal sum + optional lock-free scatter for orb_4idx
          std::fill_n(diagsum_c.data(), cur_da, 0.0);
          for (size_t k = 0; k < nc; ++k) {
            const double* fk = fz_slab.data() + cur_da * (k + nocc * k);
            for (size_t d = 0; d < cur_da; ++d) diagsum_c[d] += fk[d];
          }
          if (need_4idx) {
            for (size_t i = 0; i < na; ++i)
              for (size_t j = 0; j < na; ++j)
                copy_n(fz_slab.data() + cur_da * ((nc + j) + nocc * (nc + i)), cur_da,
                       zw->fz_aa.data() + a0 + naux * (j + na * i));
            if (nc > 0) {
              copy_n(diagsum_c.data(), cur_da, zw->fz_tr.data() + a0);
              for (size_t a = 0; a < na; ++a)
                for (size_t k = 0; k < nc; ++k)
                  copy_n(fz_slab.data() + cur_da * (k + nocc * (nc + a)), cur_da,
                         zw->fz_ca.data() + a0 + naux * (k + nc * a));
            }
          }

          // Step 4: exact apply_2rdm / apply_closed_2RDM in L2 -> tmp_slab
          if (nact > 0) {
            for (size_t i = 0; i < na; ++i)
              for (size_t j = 0; j < na; ++j)
                copy_n(fz_slab.data() + cur_da * ((nc + j) + nocc * (nc + i)), cur_da,
                       fz_aa_loc.data() + cur_da * (j + na * i));

            // Active-active: tmp_aa = fz_aa * rdm2 + 2 * rdm1 * diagsum_c
            dgemm_("N", "N", i_da, static_cast<int>(na2), static_cast<int>(na2),
                   1.0, fz_aa_loc.data(), i_da,
                   rdm2_ptr, static_cast<int>(na2),
                   0.0, tmp_aa_loc.data(), i_da);
            for (size_t i = 0; i < na; ++i) {
              for (size_t j = 0; j < na; ++j) {
                double* dst = tmp_slab.data() + cur_da * ((nc + j) + nocc * (nc + i));
                const double* src = tmp_aa_loc.data() + cur_da * (j + na * i);
                if (rdm1_nat) {
                  if (i == j) {
                    const double fac = 2.0 * rdm1_ptr[i + na * i];
                    for (size_t d = 0; d < cur_da; ++d) dst[d] = src[d] + fac * diagsum_c[d];
                  } else {
                    copy_n(src, cur_da, dst);
                  }
                } else {
                  const double fac = 2.0 * rdm1_ptr[j + na * i];
                  for (size_t d = 0; d < cur_da; ++d) dst[d] = src[d] + fac * diagsum_c[d];
                }
              }
            }

            if (nc > 0) {
              // diagsum_a(d) = sum_{j,i} fz_aa_loc(d, j + na*i) * rdm1(j, i)
              dgemv_("N", i_da, static_cast<int>(na2),
                     1.0, fz_aa_loc.data(), i_da,
                     rdm1_ptr, 1, 0.0, diagsum_a.data(), 1);

              // Closed-closed: -2 * fz + delta_{ij} * (4 * diagsum_c + 2 * diagsum_a)
              for (size_t i = 0; i < nc; ++i) {
                for (size_t j = 0; j < nc; ++j) {
                  const double* src = fz_slab.data() + cur_da * (j + nocc * i);
                  double* dst = tmp_slab.data() + cur_da * (j + nocc * i);
                  if (i == j) {
                    for (size_t d = 0; d < cur_da; ++d)
                      dst[d] = -2.0 * src[d] + 4.0 * diagsum_c[d] + 2.0 * diagsum_a[d];
                  } else {
                    for (size_t d = 0; d < cur_da; ++d)
                      dst[d] = -2.0 * src[d];
                  }
                }
              }

              // Closed-active & active-closed exchange
              if (rdm1_nat) {
                for (size_t a = 0; a < na; ++a) {
                  const double fac = -rdm1_ptr[a + na * a];
                  for (size_t k = 0; k < nc; ++k) {
                    const double* src1 = fz_slab.data() + cur_da * (k + nocc * (nc + a));
                    double* dst1 = tmp_slab.data() + cur_da * (k + nocc * (nc + a));
                    const double* src2 = fz_slab.data() + cur_da * ((nc + a) + nocc * k);
                    double* dst2 = tmp_slab.data() + cur_da * ((nc + a) + nocc * k);
                    for (size_t d = 0; d < cur_da; ++d) {
                      dst1[d] = fac * src1[d];
                      dst2[d] = fac * src2[d];
                    }
                  }
                }
              } else {
                const size_t da_nc = cur_da * nc;
                for (size_t a = 0; a < na; ++a)
                  for (size_t k = 0; k < nc; ++k)
                    copy_n(fz_slab.data() + cur_da * (k + nocc * (nc + a)), cur_da,
                           fz_ca_loc.data() + cur_da * (k + nc * a));
                dgemm_("N", "T", static_cast<int>(da_nc), static_cast<int>(na), static_cast<int>(na),
                       -1.0, fz_ca_loc.data(), static_cast<int>(da_nc),
                       rdm1_ptr, static_cast<int>(na),
                       0.0, tmp_ca_loc.data(), static_cast<int>(da_nc));
                for (size_t a = 0; a < na; ++a)
                  for (size_t k = 0; k < nc; ++k) {
                    const double* src = tmp_ca_loc.data() + cur_da * (k + nc * a);
                    copy_n(src, cur_da, tmp_slab.data() + cur_da * (k + nocc * (nc + a)));
                    copy_n(src, cur_da, tmp_slab.data() + cur_da * ((nc + a) + nocc * k));
                  }
              }
            }
          } else {
            // nact == 0: exact apply_closed_2RDM = -2 * fz + delta_{ij} * 4 * diagsum_c
            for (size_t i = 0; i < nc; ++i) {
              for (size_t j = 0; j < nc; ++j) {
                const double* src = fz_slab.data() + cur_da * (j + nocc * i);
                double* dst = tmp_slab.data() + cur_da * (j + nocc * i);
                if (i == j) {
                  for (size_t d = 0; d < cur_da; ++d)
                    dst[d] = -2.0 * src[d] + 4.0 * diagsum_c[d];
                } else {
                  for (size_t d = 0; d < cur_da; ++d)
                    dst[d] = -2.0 * src[d];
                }
              }
            }
          }

          // Step 5: buf_loc(mu, j) += 2.0 * sum_{d, i} halfj_(a0+d, i, mu) * tmp_slab(d, i, j)
          for (size_t mu0 = 0; mu0 < nbas; mu0 += bmu) {
            const size_t cur_bmu = std::min(bmu, nbas - mu0);
            for (size_t ml = 0; ml < cur_bmu; ++ml) {
              const double* src_mu = hj_ptr + a0 + (mu0 + ml) * naux * nocc;
              double* dst_mu = hj_tile.data() + ml * da_nocc;
              for (size_t i = 0; i < nocc; ++i)
                copy_n(src_mu + i * naux, cur_da, dst_mu + i * cur_da);
            }
            dgemm_("T", "N", static_cast<int>(cur_bmu), i_nocc, i_danocc,
                   2.0, hj_tile.data(), i_danocc,
                   tmp_slab.data(), i_danocc,
                   1.0, buf_loc + mu0, static_cast<int>(nbas));
          }
        } catch (...) {
          failed.store(true, std::memory_order_relaxed);
          std::lock_guard<std::mutex> lk(emu);
          if (!eptr) eptr = std::current_exception();
        }
      }
    }
    if (eptr) std::rethrow_exception(eptr);

    Matrix buf(nbas, nocc);
    for (int t = 0; t < nth; ++t)
      blas::ax_plus_y_n(1.0, zw->fullz_buf_all.data() + static_cast<size_t>(t) * mat_elems, mat_elems, buf.data());
    sigmaorb->add_block(1.0, 0, 0, nmobasis, nocca, *coeff_ % buf);
  } else {
    fullz = halfj_->compute_second_transform(ocz0);
    fullz->symmetrize();
    shared_ptr<const DFFullDist> tmp = nact ? fullz->apply_2rdm(*rdm2_av, *rdm1_av, nclosed, nact)
                                            : fullz->apply_closed_2RDM();
    shared_ptr<const Matrix> buf = halfj_->form_2index(tmp, 2.0); // Factor of 2
    // mo transformation of s
    sigmaorb->add_block(1.0, 0, 0, nmobasis, nocca, *coeff_ % *buf);
  }
  const double to2 = prof ? znow() : 0.0;

  // one electron part...
  auto htilde = make_shared<Matrix>(*coeff_ % *ref_->hcore() * *cz0);
  htilde->symmetrize();
  htilde->scale(2.0);
  const Matrix cbuf(htilde->slice(0, nocca) * *ref_->rdm1_mat());
  sigmaorb->add_block(2.0, 0, 0, nmobasis, nocca, cbuf);
  const double to3 = prof ? znow() : 0.0;
  if (prof) {
    zprof().orb_tmp01 += to1 - to0;
    zprof().orb_fullz += to2 - to1;
    zprof().orb_1e += to3 - to2;
  }

  if (antisym) {
    // At this point
    // htilde = Z^daggerh + hZ
    // fullb  = (D|ij)
    // fullz  = (D|ir)Z_rj + (D|rj)Z_ri

    // internal core fock operator...
    // [htilde + (kl|D)(D|ij) (2delta_ij - delta_ik)]_active

    if (zc && zw && zc->ready && nact > 0 && (fused_fullz_ok || (fullz && fullz->block().size() == 1))) {
      const size_t naux = zc->naux;
      double* fz_aa = zw->fz_aa.data();
      if (!fused_fullz_ok) {
        const double* fz = fullz->block(0)->data();
        for (int i = 0; i < nact; ++i)
          for (int j = 0; j < nact; ++j)
            copy_n(fz + naux * ((nclosed + j) + nocca * (nclosed + i)), naux,
                   fz_aa + naux * (j + nact * i));
      }

      // Htilde2(lk, ji) = 2.0 * (M(lk, ji) + M(ji, lk)), where M = fz_aa^T * fb_aa
      const int na2 = nact * nact;
      Matrix M(na2, na2);
      dgemm_("T", "N", na2, na2, static_cast<int>(naux),
             1.0, fz_aa, static_cast<int>(naux),
             zc->fb_aa.data(), static_cast<int>(naux),
             0.0, M.data(), na2);
      auto Htilde2 = make_shared<Matrix>(na2, na2);
      for (int c = 0; c < na2; ++c)
        for (int r = 0; r < na2; ++r)
          Htilde2->element(r, c) = 2.0 * (M.element(r, c) + M.element(c, r));

      // Htilde1(j, i) = 2.0 * (htilde(J, I) + 2*Coul(j, i) - Ex(j, i))
      auto Htilde1 = make_shared<Matrix>(nact, nact, true);
      if (nclosed > 0) {
        double* fz_tr = zw->fz_tr.data();
        double* fz_ca = zw->fz_ca.data();
        if (!fused_fullz_ok) {
          const double* fz = fullz->block(0)->data();
          fill_n(fz_tr, naux, 0.0);
          for (int k = 0; k < nclosed; ++k)
            blas::ax_plus_y_n(1.0, fz + naux * (k + nocca * k), naux, fz_tr);
          for (int a = 0; a < nact; ++a)
            for (int k = 0; k < nclosed; ++k)
              copy_n(fz + naux * (k + nocca * (nclosed + a)), naux,
                     fz_ca + naux * (k + nclosed * a));
        }

        vector<double> coul(na2, 0.0);
        dgemv_("T", static_cast<int>(naux), na2, 1.0, zc->fb_aa.data(), static_cast<int>(naux), fz_tr, 1, 0.0, coul.data(), 1);
        dgemv_("T", static_cast<int>(naux), na2, 1.0, fz_aa, static_cast<int>(naux), zc->fb_tr.data(), 1, 1.0, coul.data(), 1);

        Matrix ex(nact, nact);
        const int nk = static_cast<int>(naux * nclosed);
        // fullz is symmetrized so fz(D, J, k) == fz(D, k, J) == fz_ca(Dk, j)
        dgemm_("T", "N", nact, nact, nk, 1.0, zc->fb_ac.data(), nk, fz_ca, nk, 0.0, ex.data(), nact);
        dgemm_("T", "N", nact, nact, nk, 1.0, fz_ca, nk, zc->fb_ca.data(), nk, 1.0, ex.data(), nact);

        for (int i = 0; i < nact; ++i)
          for (int j = 0; j < nact; ++j)
            (*Htilde1)(j, i) = 2.0 * (htilde->element(nclosed + j, nclosed + i) + 2.0 * coul[j + nact * i] - ex.element(j, i));
      } else {
        for (int i = 0; i < nact; ++i)
          for (int j = 0; j < nact; ++j)
            (*Htilde1)(j, i) = 2.0 * htilde->element(nclosed + j, nclosed + i);
      }

      auto out_ht = make_shared<Htilde>(ref_, 0, nact, Htilde1, Htilde2);
      if (prof) zprof().orb_4idx += znow() - to3;
      return out_ht;
    }

    // first form 4 index
    shared_ptr<Matrix> buf = fullz->form_4index(fullb, 1.0);
    buf->symmetrize();
    buf->scale(2.0);

    auto Htilde2 = make_shared<Matrix>(nact*nact, nact*nact);
    for (int i = nclosed, ii = 0; i != nocca; ++i, ++ii)
      for (int j = nclosed, jj = 0; j != nocca; ++j, ++jj)
        for (int k = nclosed, kk = 0; k != nocca; ++k, ++kk)
          copy_n(buf->element_ptr(nclosed+nocca*k,j+nocca*i), nocca-nclosed, Htilde2->element_ptr(nact*kk, jj+nact*ii));

    auto Htilde1 = make_shared<Matrix>(nact,nact, true);
    for (int i = nclosed, ii = 0; i != nocca; ++i, ++ii) {
      for (int j = nclosed, jj = 0; j != nocca; ++j, ++jj) {
        (*Htilde1)(jj, ii) = htilde->element(j,i);
        for (int k = 0; k != nclosed; ++k)
          (*Htilde1)(jj, ii) += 2.0*buf->element(k+nocca*k, j+nocca*i) - buf->element(k+nocca*i, j+nocca*k);
      }
    }
    // factor of 2 in the equation
    *Htilde1 *= 2.0;
    *Htilde2 *= 2.0;

    auto out_ht = make_shared<Htilde>(ref_,0,nact,Htilde1,Htilde2);
    if (prof) zprof().orb_4idx += znow() - to3;
    return out_ht;
  } else {
    // TODO I need to understand... (this is what Molpro does, and it works).
    Matrix qone(nocca, nocca);
    if (nclosed)
      qone.add_block(2.0, 0, 0, nocca, nclosed, fock_->get_submatrix(0, 0, nocca, nclosed));

    if (nact) {
      qone.add_block(1.0, 0, nclosed, nocca, nact, qvec_->get_submatrix(0, 0, nocca, nact));
      Matrix rdm1mat(nact, nact);
      copy_n(rdm1_av->data(), rdm1_av->size(), rdm1mat.data());
      qone.add_block(1.0, 0, nclosed, nocca, nact, *fockinact_->get_submatrix(0,nclosed,nocca,nact) * rdm1mat);
    }
    qone.symmetrize();
    const MatView oz0 = z0->slice(0, nocca);
    sigmaorb->add_block(4.0, 0, 0, nmobasis, nocca, oz0 * qone);
  }
  return nullptr;
}

shared_ptr<PairFile<Matrix,Matrix>> CPCASSCF::form_native_z_sigma(shared_ptr<const PairFile<Matrix,Matrix>> trial,
        shared_ptr<const DFFullDist> fullb, shared_ptr<const Matrix> cinv, bool antisym, double lambda,
        NativeZAction& action) const {
  shared_ptr<Matrix> ci;
  shared_ptr<RDM<1>> one;
  shared_ptr<RDM<2>> two;
  tie(one,two)=action.trial(*trial->second(),antisym ? fci_->jop().get() : nullptr,ci);
  auto orb=compute_amat_from_rdms(one,two);
  orb->scale(1.0/lambda);
  auto htilde=complete_orbital_sigma(trial->first(),fullb,cinv,antisym,orb);
  if (antisym)
    action.finish_ci(*trial->second(),*htilde,*fci_,geom_->nuclear_repulsion()+fci_->core_energy(),lambda,*ci);
  return make_shared<PairFile<Matrix,Matrix>>(orb,ci);
}

shared_ptr<PairFile<Matrix,Dvec>>
  CPCASSCF::form_z_sigma(shared_ptr<const PairFile<Matrix,Dvec>> z, shared_ptr<const DFFullDist> fullb,
                         shared_ptr<const Determinants> detex, shared_ptr<const Matrix> cinv, const bool antisym,
                         const double lambda, const ZResponseDensity* response, ZKHContext* kh) const {
  const size_t nmobasis = coeff_->mdim();
  const int nact = ref_->nact();
  shared_ptr<const Matrix> z0 = z->first();
  shared_ptr<const Dvec>   z1 = z->second();
  // orbital part that depends on ci-z
  const bool timed = kh && kh->timed;
  const auto amat_start = ZKHContext::start(timed);
  shared_ptr<Dvec> trial_sigma;
  shared_ptr<Matrix> sigmaorb;
  if (nact && kh && kh->csf) {
    shared_ptr<RDM<1>> one;
    shared_ptr<RDM<2>> two;
    const bool used=kh->csf->trial_action(*z1,antisym ? fci_->jop().get() : nullptr,trial_sigma,one,two);
    sigmaorb=used ? compute_amat_from_rdms(one,two) : compute_amat(z1,civector_,detex,response);
    if (antisym && timed) kh->response_amat+=ZKHContext::seconds(amat_start);
  } else if (antisym && nact && response && kh) {
    const double previous_kh = kh->trial.project + kh->trial.apply;
    shared_ptr<RDM<1>> one;
    shared_ptr<RDM<2>> two;
    if (kh->use_shared) {
      trial_sigma = z1->clone();
      const auto& native = static_cast<const KnowlesHandy&>(*fci_);
      tie(one, two) = response->compute_with_trial_sigma(*z1, native, fci_->jop(), *trial_sigma, kh->trial);
    } else {
      tie(one, two) = response->compute_profiled(*z1, kh->trial);
    }
    sigmaorb = compute_amat_from_rdms(one, two);
    if (timed) {
      const double streamed_kh = kh->trial.project + kh->trial.apply - previous_kh;
      kh->trial_total += streamed_kh;
      kh->response_amat += ZKHContext::seconds(amat_start) - streamed_kh;
    }
  } else {
    sigmaorb = nact ? compute_amat(z1, civector_, detex, response) : make_shared<Matrix>(nmobasis,nmobasis);
    if (timed) kh->response_amat += ZKHContext::seconds(amat_start);
  }
  sigmaorb->scale(1.0/lambda);

  auto top=complete_orbital_sigma(z0,fullb,cinv,antisym,sigmaorb);
  shared_ptr<Dvec> sigmaci;
  if (antisym) {
    vector<int> tmp(z1->ij(), 0);

    if (nact) {
      const auto& native = static_cast<const KnowlesHandy&>(*fci_);
      const auto fixed_start = ZKHContext::start(timed);
      if (kh && kh->csf) sigmaci=kh->csf->fixed_sigma(*civector_,*top);
      if (kh && kh->csf && kh->csf->check && !kh->iterations) {
        if (sigmaci) kh->csf->compare(*sigmaci,*fci_->form_sigma(civector_,top,tmp),kh->csf->check_fixed);
        if (trial_sigma) kh->csf->compare(*trial_sigma,*fci_->form_sigma(z1,fci_->jop(),tmp),kh->csf->check_trial);
      }
      if (!sigmaci)
        sigmaci = kh ? native.form_sigma_cached(civector_, top, tmp, z_reference_plan::fixed_ci_cache(kh->cache.get()), &kh->fixed)
                     : fci_->form_sigma(civector_, top, tmp);
      if (timed) kh->fixed_total += ZKHContext::seconds(fixed_start);
      sigmaci->scale(lambda);
      if (!trial_sigma) {
        const auto trial_start = ZKHContext::start(timed);
        trial_sigma = kh ? native.form_sigma_cached(z1, fci_->jop(), tmp, z_reference_plan::trial_ci_cache(kh->cache.get()), &kh->trial.kh)
                         : fci_->form_sigma(z1, fci_->jop(), tmp);
        if (timed) kh->trial_total += ZKHContext::seconds(trial_start);
      }
      *sigmaci += *trial_sigma;
      trial_sigma.reset();

      const double core_energy = geom_->nuclear_repulsion() + fci_->core_energy();
      for (int i = 0; i != z1->ij(); ++i)
        blas::ax_plus_y_n(-(fci_->energy(i)-core_energy), z1->data(i)->data(), z1->data(i)->size(), sigmaci->data(i)->data());
      sigmaci->scale(1.0/(lambda*lambda));
    } else {
      sigmaci = civector_->clone(); // always zero when nact=0
    }

  }
  return make_shared<PairFile<Matrix, Dvec>>(sigmaorb, sigmaci);
}



// computes A matrix (scaled by 2 here)
shared_ptr<Matrix> CPCASSCF::compute_amat(shared_ptr<const Dvec> zvec, shared_ptr<const Dvec> dvec, shared_ptr<const Determinants> o,
                                        const ZResponseDensity* response) const {

  const int nact = ref_->nact();
  // compute RDMs
  shared_ptr<RDM<1>> rdm1t;
  shared_ptr<RDM<2>> rdm2;
  if (response) {
    tie(rdm1t, rdm2) = response->compute(*zvec);
  } else {
    shared_ptr<RDM<2>> rdm2t;
    tie(rdm1t, rdm2t) = fci_->compute_rdm12_av_from_dvec(zvec, dvec, o);
    rdm2 = rdm2t->clone();
    for (int i = 0; i != nact; ++i)
      for (int j = 0; j != nact; ++j) {
        blas::ax_plus_y_n(0.5, rdm2t->element_ptr(0,0,j,i), nact*nact, rdm2->element_ptr(0,0,j,i));
        blas::ax_plus_y_n(0.5, rdm2t->element_ptr(0,0,i,j), nact*nact, rdm2->element_ptr(0,0,j,i));
      }
  }
  return compute_amat_from_rdms(rdm1t, rdm2);
}

shared_ptr<Matrix> CPCASSCF::compute_amat_from_rdms(shared_ptr<RDM<1>> rdm1t, shared_ptr<RDM<2>> rdm2) const {
  const bool prof = zprof().enabled;
  const double ta0 = prof ? znow() : 0.0;
  const size_t nmobasis = coeff_->mdim();

  auto amat = make_shared<Matrix>(nmobasis, nmobasis);
  const int nclosed = ref_->nclosed();
  const int nact = ref_->nact();

  const MatView acoeff = coeff_->slice(nclosed, nclosed+nact);

  auto rdm1mat = make_shared<Matrix>(nact, nact);
  copy_n(rdm1t->data(), rdm1t->size(), rdm1mat->data());
  rdm1mat->symmetrize();

  // core Fock operator
  const ZOrbitalCache* zc = active_zorb_cache_;
  ZOrbitalWork* zw = active_zorb_work_;
  if (zc && zw && zc->ready && nact > 0 && !zc->hj_act.empty() &&
      halfj_ && halfj_->block().size() == 1 && halfj_->block(0)->asize() == zc->naux &&
      zc->naux <= static_cast<size_t>(numeric_limits<int>::max()) / static_cast<size_t>(nact)) {
    const size_t naux = zc->naux, nbas = zc->nbasis, nocca = zc->nocca;
    const int na2 = nact * nact;
    const int i_naux = static_cast<int>(naux);
    const int i_nbas = static_cast<int>(nbas);
    const int i_nmo = static_cast<int>(nmobasis);
    const int i_naux_act = static_cast<int>(naux * static_cast<size_t>(nact));

    amat->add_block(2.0, 0, nclosed, nmobasis, nact, *zc->core_fock_act * *rdm1mat);
    const double ta1 = prof ? znow() : 0.0;
    const double ta2 = prof ? znow() : 0.0;

    // 2RDM contribution via exact J^-1/2 identity (ZERO DFBlock alloc, ZERO apply_JJ!):
    //   fulld_J(D, t, u) = sum_{x,y} fb_aa(D, x, y) * rdm2(x, y, t, u)
    //   tmp_act(mu, u) = sum_{D, t} hj_act(D, t, mu) * fulld_J(D, t, u)
    dgemm_("N", "N", i_naux, na2, na2,
           1.0, zc->fb_aa.data(), i_naux,
           rdm2->data(), na2,
           0.0, zw->amat_fulld.data(), i_naux);
    dgemm_("T", "N", i_nbas, nact, i_naux_act,
           1.0, zc->hj_act.data(), i_naux_act,
           zw->amat_fulld.data(), i_naux_act,
           0.0, zw->amat_tmp_act.data(), i_nbas);
    Matrix tmp_mo(nmobasis, nact);
    dgemm_("T", "N", i_nmo, nact, i_nbas,
           1.0, coeff_->data(), i_nbas,
           zw->amat_tmp_act.data(), i_nbas,
           0.0, tmp_mo.data(), i_nmo);
    amat->add_block(2.0, 0, nclosed, nmobasis, nact, tmp_mo);
    const double ta3 = prof ? znow() : 0.0;

    if (nclosed) {
      // Coulomb via exact J^-1/2 identity using halfj_ directly (ZERO half_closed_df!):
      //   tmp0(D) = sum_{a,b} fb_aa(D, a, b) * rdm1(a, b)
      //   fockz(mu, i) = sum_D halfj_(D, i, mu) * tmp0(D)
      dgemv_("N", i_naux, na2, 1.0,
             zc->fb_aa.data(), i_naux,
             rdm1mat->data(), 1, 0.0, zw->amat_tmp0.data(), 1);
      Matrix fockz(nbas, nclosed);
      const double* hj_ptr = halfj_->block(0)->data();
      double* tmp_cn = zw->amat_tmp_cn.data();
      const int nth_c = std::max(1, ::bagel::thread_budget::worker_threads());
      bool do_par_c = (nth_c > 1 && nbas >= 16);
#ifdef _OPENMP
      if (omp_in_parallel()) do_par_c = false;
      #pragma omp parallel num_threads(nth_c) if(do_par_c)
#endif
      {
        LocalMKLGuard mkl_guard(do_par_c);
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (size_t mu = 0; mu < nbas; ++mu) {
          dgemv_("T", i_naux, nclosed, 1.0,
                 hj_ptr + mu * naux * nocca, i_naux,
                 zw->amat_tmp0.data(), 1, 0.0, tmp_cn + mu * static_cast<size_t>(nclosed), 1);
        }
      }
      for (int i = 0; i < nclosed; ++i)
        for (size_t mu = 0; mu < nbas; ++mu)
          fockz.element(mu, i) = tmp_cn[static_cast<size_t>(i) + mu * static_cast<size_t>(nclosed)];

      const double ta4 = prof ? znow() : 0.0;
      // Exchange via exact J^-1/2 identity (ZERO half_oc_jj / apply_JJ!):
      //   halfd_J(D, b, i) = sum_a fb_ai(D, a, i) * rdm1mat(a, b)
      //   fockz(mu, i) += -0.5 * sum_{D, b} hj_act(D, b, mu) * halfd_J(D, b, i)
      const double* fbai = zc->fb_ai.data();
      double* hd = zw->halfd_work.data();
      const int nth = std::min(std::max(1, ::bagel::thread_budget::worker_threads()), nclosed);
      bool do_par = (nth > 1 && nclosed >= 4);
#ifdef _OPENMP
      if (omp_in_parallel()) do_par = false;
      #pragma omp parallel num_threads(nth) if(do_par)
#endif
      {
        LocalMKLGuard mkl_guard(do_par);
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int i = 0; i < nclosed; ++i) {
          dgemm_("N", "N", i_naux, nact, nact,
                 1.0, fbai + static_cast<size_t>(i) * naux * static_cast<size_t>(nact), i_naux,
                 rdm1mat->data(), nact,
                 0.0, hd + static_cast<size_t>(i) * naux * static_cast<size_t>(nact), i_naux);
        }
      }
      dgemm_("T", "N", i_nbas, nclosed, i_naux_act,
             -0.5, zc->hj_act.data(), i_naux_act,
             hd, i_naux_act,
             1.0, fockz.data(), i_nbas);
      amat->add_block(4.0, 0, 0, nmobasis, nclosed, *coeff_ % fockz);
      if (prof) {
        const double ta5 = znow();
        zprof().amat_coul += ta4 - ta3;
        zprof().amat_exch += ta5 - ta4;
      }
    }
    if (prof) {
      zprof().amat_full += ta2 - ta1;
      zprof().amat_2rdm += ta3 - ta2;
      zprof().amat_total += znow() - ta0;
    }
    return amat;
  }

  shared_ptr<const Matrix> core_fock = fci_->jop()->core_fock();
  amat->add_block(2.0, 0, nclosed, nmobasis, nact, *coeff_ % (*core_fock * acoeff * *rdm1mat));

  // Half transformed DF vector (independent audit/fallback path; bypass DFDistT on 1 rank)
  const double ta1 = prof ? znow() : 0.0;
  shared_ptr<const DFHalfDist> half = fci_->jop()->mo2e_1ext();
  shared_ptr<const DFFullDist> full = apply_J_half_fast(apply_J_half_fast(half))->compute_second_transform(acoeff);
  const double ta2 = prof ? znow() : 0.0;
  shared_ptr<const DFFullDist> fulld = full->apply_2rdm(*rdm2);
  amat->add_block(2.0, 0, nclosed, nmobasis, nact, *coeff_ % *half->form_2index(fulld, 1.0));
  const double ta3 = prof ? znow() : 0.0;

  // additing f^z_ri contribution
  if (nclosed) {
    shared_ptr<const Matrix> aden = make_shared<Matrix>(acoeff * *rdm1mat ^ acoeff);
    shared_ptr<const Matrix> adenj = make_shared<Matrix>(*rdm1mat ^ acoeff);

    const MatView ocoeff = coeff_->slice(0, nclosed);
    // coulomb
    Matrix fockz(*geom_->df()->compute_Jop(half, adenj, /*only once*/false) * ocoeff);
    const double ta4 = prof ? znow() : 0.0;
    // exchange
    shared_ptr<DFFullDist> halfd = half->compute_second_transform(ocoeff);
    halfd = halfd->transform_occ1(rdm1mat);
    fockz += *half->form_2index(apply_J_full_fast(apply_J_full_fast(halfd)), -0.5);
    // add to amat
    amat->add_block(4.0, 0, 0, nmobasis, nclosed, *coeff_ % fockz);
    if (prof) {
      const double ta5 = znow();
      zprof().amat_coul += ta4 - ta3;
      zprof().amat_exch += ta5 - ta4;
    }
  }
  if (prof) {
    zprof().amat_full += ta2 - ta1;
    zprof().amat_2rdm += ta3 - ta2;
    zprof().amat_total += znow() - ta0;
  }

  return amat;
}
