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
#include <src/df/ao_panels.h>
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
#include <src/grad/z_memory.h>
#include <src/util/math/linearRM.h>
#include <src/util/namd/atomic_following_transport.h>
#include <src/util/parallel/thread_budget.h>
#include <src/util/parallel/xms_memory_budget.h>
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
      !kh->jop()->has_1ext(static_cast<size_t>(nact)) ||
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

inline void subtract_ci_references(double* ci, const double* refs, double* overlap, int n, int ns) {
  dgemm_("T", "N", ns, ns, n, 1.0, refs, n, ci, n, 0.0, overlap, ns);
  dgemm_("N", "N", n, ns, ns, -1.0, refs, n, overlap, ns, 1.0, ci, n);
}

inline void project_native_ci_fast(Matrix& ci, const Matrix& refs, const bool project_all) {
  const int n = ci.ndim();
  const int ns = ci.mdim();
  if (n <= 0 || ns <= 0) return;
  if (project_all) {
    // Exact BLAS-3 projection: ci <- ci - refs * (refs^T * ci)
    Matrix ovlp(ns, ns);
    subtract_ci_references(ci.data(), refs.data(), ovlp.data(), n, ns);
  } else {
    for (int s = 0; s < ns; ++s) {
      double* out = ci.element_ptr(0, s);
      const double* ref = refs.element_ptr(0, s);
      const double dot = ddot_(n, ref, 1, out, 1);
      if (dot != 0.0) daxpy_(n, -dot, ref, 1, out, 1);
    }
  }
}

// All-root CI response is restricted to the complement of C. For P = I - C C^T
// a large unprojected source can leave C^T P b = (I - C^T C) C^T b plus roundoff.
// Krylov must not try to invert that near-null component. Reapply P only to
// the correction RHS and Arnoldi images, never to the source or audited image.
class NativeCiComplement {
  const Matrix* refs_;
  vector<double> overlap_;
 public:
  NativeCiComplement(const Matrix* refs, size_t ci_size) : refs_(refs) {
    if (!refs_) return;
    if (!ci_size || refs_->size() != ci_size || ci_size > static_cast<size_t>(numeric_limits<int>::max()))
      throw logic_error("invalid native CI projection dimensions");
    const size_t states = refs_->mdim();
    overlap_.resize(states * states);
  }

  void project(double* ci) {
    if (refs_)
      subtract_ci_references(ci, refs_->data(), overlap_.data(), refs_->ndim(), refs_->mdim());
  }

  double assess(size_t target, int cycle, const double* residual, double* scratch,
                double orbital, double ci, double scale, double tol, double& inner_tol) {
    const double original = orbital + ci;
    if (!refs_) return original;
    const int size = static_cast<int>(refs_->size());
    std::copy_n(residual, size, scratch);
    project(scratch);
    double norm2 = 0.0;
    for (const double x : overlap_) norm2 += x * x;
    const double reference = scale * std::sqrt(norm2);
    const double tangent = scale * std::sqrt(ddot_(size, scratch, 1, scratch, 1));
    if (!std::isfinite(reference) || !std::isfinite(orbital + tangent))
      throw runtime_error("nonfinite native CI projection residual");
    // Reserve the reference contribution by the triangle inequality. It can
    // change on the next exact action, so even an exhausted estimate merely
    // requests a normal inner solve and never determines acceptance.
    inner_tol = reference < tol ? tol - reference : tol;
    const double joint = std::max(original, orbital + tangent);
    if (mpi__->rank() == 0 && zprof().enabled)
      std::printf("Z_NATIVE_PROJECTION target=%zu cycle=%d reference_rms=%.16e tangent_ci=%.16e "
                  "original=%.16e joint=%.16e threshold=%.16e inner_budget=%.16e\n",
                  target, cycle, reference, tangent, original, joint, tol, inner_tol);
    return joint;
  }
};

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

// A fresh OS sample already includes materialized arrays. Intersect it
// with the uncommitted ledger balance, never subtract the live set twice.
z_memory::Bytes z_available(z_memory::Bytes request) {
  auto* ledger = xms_memory::ledger();
  if (!ledger) return z_memory::unlimited;
  const auto fresh = xms_memory::fresh_capacity(std::max(request,8*z_memory::mib));
  return fresh.known ? std::min(fresh.bytes,ledger->available()) : ledger->available();
}

bool z_bounded() {
  return z_memory::current_limits().supplied || xms_memory::enabled();
}

// Bound the action buffers that can overlap one solve. Existing Y/dfback,
// half transforms and caller-owned gradients stay in the job-wide ledger.
z_memory::Problem z_problem(size_t n, size_t m, size_t q, size_t occupied,
                            size_t a, size_t states, size_t ci, size_t total,
                            size_t rhs, bool native_single = false,
                            bool is_native_csf = false,
                            bool is_panel_df = false) {
  using z_memory::product;
  using z_memory::sum;
  const size_t mm = product({m,m});
  const size_t z = sum({mm,ci});
  if (!z || z > z_memory::lp64 || !states || rhs > z_memory::lp64)
    throw xms_memory::Refused("Z-CASSCF response length or RHS count exceeds LP64");
  const size_t nth = std::max(1,thread_budget::total_threads());
  const bool native_op = native_single || is_native_csf;
  const size_t q_pair = product({a,sum({a,1})}) / 2;
  // NativeZAction stores ref_cache_->pairs (ci * a*(a+1)/2) once and one
  // fused_w_batches_ slab (ci * a*(a+1)/2) per concurrent RHS, while tiling
  // per-thread CSF excitation panels to <= 256 KiB (32768 doubles).
  const auto ci_fixed = native_op ? product({ci,q_pair}) : product({2,ci,a,a});
  const auto ci_per = native_op
      ? sum({product({ci,q_pair}),product({2,ci}),product({nth,32768})})
      : product({ci,a,a});
  // Per-state reference pairs, occupied DF caches (fullb + fulld on PanelDF;
  // + fulld_J on dense DFDist), bounded Term-1 buffer (<= 2 GiB chunked
  // direct tiles or half_batch on PanelDF; <= 32 MiB P_slab on dense DFDist),
  // and all retained results across target tiles.
  const auto output = sum({2*mm,z,product({a,a}),product({a,a,a,a})});
  const auto p_slab_fixed = std::min<z_memory::Bytes>(product({q,occupied,n}), 4ULL * 1024ULL * 1024ULL);
  const auto term1_elems = is_panel_df
      ? std::min<z_memory::Bytes>(product({q,occupied,n}), 256ULL * 1024ULL * 1024ULL)
      : p_slab_fixed;
  const auto full_occ_mult = is_panel_df ? 2ULL : 3ULL;
  const auto fixed = product({8,sum({product({total,output}),
      ci_fixed, product({full_occ_mult,q,occupied,occupied}),
      term1_elems, product({4,n,n})})});
  // Per-RHS batch buffers (ocz0/buf_batch, P_slab min-row, thread-private fullz
  // reductions, AO products, and native/determinant CI excitation slabs).
  const auto per = product({8,sum({product({q,occupied}),product({4,n,occupied}),
      product({nth,n,occupied}),product({8,n,n}),product({2,q,occupied,a}),ci_per})});
  return {z,rhs,fixed,per,native_single};
}

z_memory::Plan z_select(const z_memory::Problem& problem, size_t steps = z_memory::max_block_columns,
                        size_t retained = 0) {
  auto limits = z_memory::current_limits();
  const auto requested = z_memory::candidate(problem.length,1,1,
      retained ? 0 : z_memory::solver_work(problem,1),problem.native_single);
  auto avail = z_available(requested.total);
  if (retained) avail += std::min<z_memory::Bytes>(retained,z_memory::unlimited-avail);
  // When xms_memory bounds the run without an explicit z_memory_mib cap,
  // use the live job allowance instead of z_memory::choose()'s 384 MiB fallback
  // so large diffuse bases get full FGMRES(96) matching xms_memory_plan.h.
  if (limits.memory == z_memory::unlimited && xms_memory::enabled() && avail != z_memory::unlimited)
    limits.memory = avail;
  auto p = z_memory::choose(problem,limits,avail,steps,retained);
  if (!p.rhs)
    throw xms_memory::Refused("Z-CASSCF no fitting restart (tried one RHS and one column), minimum_bytes="
        + std::to_string(p.minimum) + ", allowance=" + std::to_string(p.allowance)
        + ", minimum_basis_bytes=" + std::to_string(requested.basis)
        + ", basis_limit=" + std::to_string(p.basis_limit));
  return p;
}

void z_report(const char* stage, const z_memory::Plan& p, size_t length,
              size_t capacity = 0) {
  if (z_bounded() && mpi__->rank() == 0)
    std::printf("Z_MEMORY stage=%s length=%zu rhs=%zu columns=%zu v_columns=%zu basis_bytes=%zu "
                "capacity_bytes=%zu fixed_bytes=%zu qr_bytes=%zu live_bytes=%zu allowance=%zu\n",
                stage,length,size_t(p.rhs),size_t(p.columns),size_t(p.v_columns),size_t(p.basis),
                capacity,size_t(p.fixed),size_t(p.qr),size_t(p.total),size_t(p.allowance));
}

// The determinant sequential guard uses LinearRM. It can retain both the
// trial and its image up to maxiter. Include the fallback and polish, which
// can coexist with the original history, before constructing any of them.
z_memory::Plan z_sequential(const z_memory::Problem& p, int maxiter) {
  if (p.native_single) return z_select(p);
  z_memory::Plan plan;
  if (!z_bounded()) return plan;
  const auto& cfg = casopt::active_config();
  using z_memory::product;
  using z_memory::sum;
  const size_t depth = std::max({20,maxiter,cfg.z_restart,cfg.z_inner_maxiter});
  plan.rhs = 1;
  plan.columns = depth;
  plan.v_columns = depth;
  plan.basis = product({8,p.length,4,depth});
  plan.qr = product({8,16,depth,depth});
  plan.fixed = z_memory::solver_work(p,1);
  plan.total = sum({plan.fixed,plan.basis,plan.qr});
  plan.allowance = std::min(z_available(plan.total),z_memory::current_limits().memory);
  if (plan.total > plan.allowance)
    throw xms_memory::Refused("Z-CASSCF sequential determinant history and fallback minimum_bytes="
        + std::to_string(plan.total) + ", allowance=" + std::to_string(plan.allowance));
  return plan;
}

void resize_z_basis(const char* name, vector<double>& basis, const size_t n_dim,
                    const size_t columns, unique_ptr<xms_memory::Workspace>& backing) {
  const size_t limit = numeric_limits<int>::max();
  if (!n_dim || !columns || n_dim > limit || columns > limit || n_dim > basis.max_size() / columns)
    throw xms_memory::Refused("Z basis extent exceeds vector or LP64 limits");
  const size_t count = n_dim * columns;
  if (count > basis.capacity() && xms_memory::enabled()) {
    // Keep the old capacity charged through vector growth. Reserve exactly
    // the requested length so a restart cannot implicitly double the basis.
    unique_ptr<xms_memory::Workspace> next(new xms_memory::Workspace(sizeof(double) * count));
    basis.reserve(count);
    basis.resize(count);
    next->materialized();
    backing.swap(next);
  } else {
    basis.resize(count);
  }
  if (!xms_memory::enabled()) return;
  xms_memory::event("Z", name, "resized", {n_dim, basis.size() / n_dim});
  // resize() need not return memory after a restart retires some RHSs.
  if (basis.capacity() > basis.size())
    xms_memory::event("Z", name, "unused_capacity", {basis.capacity() - basis.size()});
}

// Exact flat BLAS-2/3 right-preconditioned FGMRES (2-pass CGS2 + Givens QR + independent FP64 defect audit)
// for A x + b = 0 in native CSF coordinates. Avoids LinearRM's O(k^2) std::list BLAS-1 overhead and
// normal-equation kappa(A)^2 squaring while preserving exact residual checks and stdout markers.
template<class Apply, class Precondition>
shared_ptr<native_csf::Vector> solve_native_fgmres(
    const z_memory::Plan& storage,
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
    if (!std::isfinite(o_n2) || !std::isfinite(c_n2))
      throw runtime_error("nonfinite native CSF residual");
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
  auto trial_vec = source->clone();
  vector<double> w_buf(n_dim), r_est(n_dim);
  int steps = 0, cycles = 0;
  double audits_s = 0.0;
  NativeCiComplement complement(project_all ? &refs : nullptr, ci_size);
  double inner_tol = tolerance;
  auto assess_defect = [&]() {
    measure_vec(*defect, orb_rms, ci_rms);
    return complement.assess(0, cycles, defect->second()->data(), r_est.data() + orb_size,
                             orb_rms, ci_rms, c_ci, tolerance, inner_tol);
  };
  double cur_rms = assess_defect();

  while (cur_rms >= tolerance && budget - steps - cycles >= 2) {
    const double start_rms = cur_rms;
    ++cycles;
    const int avail = budget - steps - cycles;
    const auto cycle = z_select({n_dim,1,0,0,true},avail,storage.fixed);
    const int m_max = static_cast<int>(cycle.columns);
    const int ldH = m_max + 1;

    if (xms_memory::enabled())
      xms_memory::replan("z_restart", -1, -1, -1, -1, -1, 1);
    xms_memory::Workspace qr(cycle.qr);
    unique_ptr<xms_memory::Workspace> v_backing, z_backing;
    vector<double> V_mat, Z_mat, H, cs, sn, g, dh, q_res;
    resize_z_basis("V", V_mat, n_dim, m_max + 1, v_backing);
    resize_z_basis("Z", Z_mat, n_dim, m_max, z_backing);
    z_report("native_restart",cycle,n_dim,sizeof(double)*(V_mat.capacity()+Z_mat.capacity()));
    H.assign(static_cast<size_t>(ldH) * static_cast<size_t>(m_max), 0.0);
    cs.assign(static_cast<size_t>(m_max), 0.0);
    sn.assign(static_cast<size_t>(m_max), 0.0);
    g.assign(static_cast<size_t>(m_max + 1), 0.0);
    dh.resize(static_cast<size_t>(m_max + 1));
    qr.materialized();

    // r0 = -defect, solve A (delta_x) = r0 so (defect + A delta_x) = 0
    double* v0 = V_mat.data();
    pack_zsub_part(*defect->first(), v0);
    pack_zsub_part(*defect->second(), v0 + orb_size);
    complement.project(v0 + orb_size);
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
      complement.project(w_buf.data() + orb_size);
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
        if (happy || inner_rms < 0.9 * inner_tol) break;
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
    cur_rms = assess_defect();
    audits_s += chrono::duration<double>(Clock::now() - begin).count();
    if (exact_sol_img_out) *exact_sol_img_out = img;
    std::printf("Z_NATIVE_CYCLE cycle=%d inner_steps=%d start_rms=%.16e inner_rms=%.16e true_orbital=%.16e true_ci=%.16e\n",
                cycles, local, start_rms, inner_rms, orb_rms, ci_rms);
    std::fflush(stdout);
  }

  if (cycles) xms_memory::event("Z", "basis", "scope_exit");
  const bool converged = cur_rms < tolerance;
  std::printf("Z_NATIVE_RESIDUAL threshold=%.16e orbital_rms=%.16e scaled_ci_rms=%.16e iterations=%d audits=%d audit_seconds=%.6f converged=%d\n",
              tolerance, orb_rms, ci_rms, steps, cycles, audits_s, int(converged));
  if (!converged) throw runtime_error("native CSF response exceeded the Hessian action budget");
  return solution;
}

// Backward-stable small dense least squares min_Y ||G - H Y||_F via Householder QR
// (with exact truncated SVD fallback if R is near-singular).
// Inputs: H (m x k, col-major, ldH), G (m x p, col-major, ldG), m >= k >= 1, p >= 1.
// Outputs: Y (k x p, col-major, ldY = k), Q_res = G - H Y (m x p, col-major, ldQ = m).
void solve_block_lsq(const int m, const int k, const int p,
                     const double* H, const int ldH,
                     const double* G, const int ldG,
                     vector<double>& Y, vector<double>& Q_res) {
  const size_t mu = static_cast<size_t>(m);
  const size_t ku = static_cast<size_t>(k);
  const size_t pu = static_cast<size_t>(p);
  Y.assign(ku * pu, 0.0);
  Q_res.assign(mu * pu, 0.0);
  for (size_t c = 0; c < pu; ++c)
    std::copy_n(G + c * static_cast<size_t>(ldG), mu, Q_res.data() + c * mu);
  if (m <= 0 || k <= 0 || p <= 0) return;

  vector<double> R(mu * ku, 0.0);
  for (size_t c = 0; c < ku; ++c)
    std::copy_n(H + c * static_cast<size_t>(ldH), mu, R.data() + c * mu);
  vector<double> QtG = Q_res;

  vector<double> v(mu, 0.0);
  for (int j = 0; j < k; ++j) {
    const int len = m - j;
    if (len <= 0) break;
    double* rj = R.data() + static_cast<size_t>(j) * mu + static_cast<size_t>(j);
    const double nrm = std::sqrt(std::max(0.0, ddot_(len, rj, 1, rj, 1)));
    if (!(nrm > 1.0e-300)) continue;
    const double sgn = (rj[0] >= 0.0) ? 1.0 : -1.0;
    const double u0 = rj[0] + sgn * nrm;
    v[0] = 1.0;
    double v2 = 1.0;
    for (int i = 1; i < len; ++i) {
      const double vi = rj[i] / u0;
      v[static_cast<size_t>(i)] = vi;
      v2 += vi * vi;
    }
    const double beta = 2.0 / v2;
    rj[0] = -sgn * nrm;
    for (int i = 1; i < len; ++i) rj[i] = 0.0;

    for (int c = j + 1; c < k; ++c) {
      double* rc = R.data() + static_cast<size_t>(c) * mu + static_cast<size_t>(j);
      const double dot = ddot_(len, v.data(), 1, rc, 1);
      if (dot != 0.0) daxpy_(len, -beta * dot, v.data(), 1, rc, 1);
    }
    for (int c = 0; c < p; ++c) {
      double* gc = QtG.data() + static_cast<size_t>(c) * mu + static_cast<size_t>(j);
      const double dot = ddot_(len, v.data(), 1, gc, 1);
      if (dot != 0.0) daxpy_(len, -beta * dot, v.data(), 1, gc, 1);
    }
  }

  double max_diag = 0.0, min_diag = std::numeric_limits<double>::infinity();
  for (int i = 0; i < k; ++i) {
    const double d = std::fabs(R[static_cast<size_t>(i) + static_cast<size_t>(i) * mu]);
    max_diag = std::max(max_diag, d);
    min_diag = std::min(min_diag, d);
  }

  bool used_svd = false;
  if (max_diag > 1.0e-30 && min_diag > 1.0e-12 * max_diag) {
    for (int c = 0; c < p; ++c) {
      double* yc = Y.data() + static_cast<size_t>(c) * ku;
      const double* gc = QtG.data() + static_cast<size_t>(c) * mu;
      for (int i = k - 1; i >= 0; --i) {
        double rhs = gc[i];
        for (int j = i + 1; j < k; ++j)
          rhs -= R[static_cast<size_t>(i) + static_cast<size_t>(j) * mu] * yc[j];
        const double diag = R[static_cast<size_t>(i) + static_cast<size_t>(i) * mu];
        yc[i] = (std::fabs(diag) > 1.0e-300) ? (rhs / diag) : 0.0;
      }
    }
  } else if (max_diag > 1.0e-30) {
    // Rank-deficient / near-singular fallback via exact SVD of H (m x k)
    vector<double> A_svd(mu * ku, 0.0);
    for (size_t c = 0; c < ku; ++c)
      std::copy_n(H + c * static_cast<size_t>(ldH), mu, A_svd.data() + c * mu);
    vector<double> S_svd(ku, 0.0);
    vector<double> U_svd(mu * ku, 0.0);
    vector<double> VT_svd(ku * ku, 0.0);
    int info = 0;
    double work_q = 0.0;
    dgesvd_("S", "S", m, k, A_svd.data(), m, S_svd.data(), U_svd.data(), m, VT_svd.data(), k, &work_q, -1, info);
    if (info != 0 || !std::isfinite(work_q) || work_q < 1.0)
      throw runtime_error("invalid Z-CASSCF SVD workspace query");
    // Keep dgesvd within its charged scratch. 128*m exceeds its minimum
    // max(3*k+m,5*k) for the tall matrices used here.
    const int lwork = static_cast<int>(std::min(128.0*m,work_q + 16.0));
    vector<double> work_svd(static_cast<size_t>(lwork), 0.0);
    dgesvd_("S", "S", m, k, A_svd.data(), m, S_svd.data(), U_svd.data(), m, VT_svd.data(), k, work_svd.data(), lwork, info);
    if (info == 0 && S_svd[0] > 1.0e-30) {
      used_svd = true;
      vector<double> UtG(ku * pu, 0.0);
      dgemm_("T", "N", k, p, m, 1.0, U_svd.data(), m, Q_res.data(), m, 0.0, UtG.data(), k);
      const double cutoff = 1.0e-13 * S_svd[0];
      for (int c = 0; c < p; ++c) {
        double* col = UtG.data() + static_cast<size_t>(c) * ku;
        for (int i = 0; i < k; ++i)
          col[i] = (S_svd[static_cast<size_t>(i)] > cutoff) ? (col[i] / S_svd[static_cast<size_t>(i)]) : 0.0;
      }
      dgemm_("T", "N", k, p, k, 1.0, VT_svd.data(), k, UtG.data(), k, 0.0, Y.data(), k);
    }
  }
  (void)used_svd;

  // Exact residual Q_res = G - H * Y in the orthonormal V basis
  dgemm_("N", "N", m, p, k, -1.0, H, ldH, Y.data(), k, 1.0, Q_res.data(), m);
}

struct BlockFgmresResult {
  vector<vector<double>> sol_flat;
  vector<vector<double>> exact_img_flat;
  vector<double> orb_rms;
  vector<double> ci_rms;
  vector<int> steps;
  vector<int> cycles;
  vector<double> audit_seconds;
  vector<bool> converged;
  size_t total_mv;
  BlockFgmresResult() : total_mv(0) {}
};

// Right-preconditioned multi-RHS Block-FGMRES with column equilibration, dynamic rank-revealing
// deflation, per-target stopping/retirement, and exact batched FP64 residual verification.
template<class ApplyBatch, class PrecondOne, class CleanSol>
BlockFgmresResult solve_block_fgmres_flat(
    const z_memory::Plan& storage,
    const size_t n_dim, const size_t orb_size, const size_t ci_size,
    const double c_orb, const double c_ci,
    const vector<vector<double>>& sources_flat,
    const vector<vector<double>>& init_x_flat,
    const vector<vector<double>>& init_defect_flat,
    const vector<double>& tols,
    const vector<int>& max_steps_per_target,
    const bool log_native_cycles,
    ApplyBatch apply_batch,
    PrecondOne precond_one,
    CleanSol clean_sol,
    const Matrix* all_ci_refs = nullptr) {
  using Clock = chrono::steady_clock;
  const size_t K = sources_flat.size();
  BlockFgmresResult out;
  out.sol_flat = init_x_flat;
  out.exact_img_flat.resize(K);
  out.orb_rms.assign(K, 0.0);
  out.ci_rms.assign(K, 0.0);
  out.steps.assign(K, 0);
  out.cycles.assign(K, 0);
  out.audit_seconds.assign(K, 0.0);
  out.converged.assign(K, false);
  if (K == 0 || n_dim == 0) return out;

  const int i_n = static_cast<int>(n_dim);
  const int i_orb = static_cast<int>(orb_size);
  const int i_ci = static_cast<int>(ci_size);
  const double c_bound = std::hypot(c_orb, c_ci);

  auto measure_flat = [&](const double* r, double& o_rms, double& c_rms) {
    const double o_n2 = ddot_(i_orb, r, 1, r, 1);
    const double c_n2 = (ci_size > 0) ? ddot_(i_ci, r + orb_size, 1, r + orb_size, 1) : 0.0;
    if (!std::isfinite(o_n2) || !std::isfinite(c_n2))
      throw runtime_error("nonfinite Block-FGMRES Z-CASSCF residual");
    o_rms = std::sqrt(std::max(0.0, o_n2)) * c_orb;
    c_rms = std::sqrt(std::max(0.0, c_n2)) * c_ci;
    if (!std::isfinite(o_rms + c_rms)) throw runtime_error("nonfinite Block-FGMRES Z-CASSCF residual");
    return o_rms + c_rms;
  };

  vector<vector<double>> defects = init_defect_flat;
  vector<double> cur_rms(K, 0.0);
  vector<double> r_est(n_dim), inner_tols = tols;
  NativeCiComplement complement(all_ci_refs, ci_size);
  auto assess_defect = [&](size_t k) {
    measure_flat(defects[k].data(), out.orb_rms[k], out.ci_rms[k]);
    return complement.assess(k, out.cycles[k], defects[k].data() + orb_size, r_est.data() + orb_size,
                             out.orb_rms[k], out.ci_rms[k], c_ci, tols[k], inner_tols[k]);
  };
  vector<bool> audited(K, false);
  vector<size_t> active;
  for (size_t k = 0; k < K; ++k) {
    cur_rms[k] = assess_defect(k);
    if (cur_rms[k] < tols[k]) {
      out.converged[k] = true;
      const double x_nrm = std::sqrt(std::max(0.0, ddot_(i_n, out.sol_flat[k].data(), 1, out.sol_flat[k].data(), 1)));
      if (x_nrm == 0.0) {
        out.exact_img_flat[k].assign(n_dim, 0.0);
        audited[k] = true;
      }
    } else {
      active.push_back(k);
    }
  }

  vector<vector<double>> img_active_vecs;
  bool had_basis = false;

  while (!active.empty()) {
    // Filter out targets that have exhausted their step budget
    vector<size_t> next_active;
    int min_avail = std::numeric_limits<int>::max();
    for (size_t k : active) {
      const int rem = max_steps_per_target[k] - out.steps[k] - out.cycles[k];
      if (rem >= 2) {
        next_active.push_back(k);
        // Reserve one exact Hessian application for this cycle's audit.
        min_avail = std::min(min_avail, rem - 1);
      }
    }
    active.swap(next_active);
    if (active.empty()) break;

    // Old V/Z and QR storage was destroyed at the end of the last cycle.
    // Keep the fixed charge for all original sources, including retired RHSs.
    const auto cycle = z_select({n_dim,active.size(),0,0,false},min_avail,storage.fixed);
    vector<size_t> deferred(active.begin() + cycle.rhs,active.end());
    active.resize(cycle.rhs);
    const size_t p0 = active.size();
    const int i_p0 = static_cast<int>(p0);
    const size_t max_z_cols = cycle.columns;
    const size_t ldH = max_z_cols + p0 + 1;

    vector<double> start_rms(p0, 0.0);
    for (size_t l = 0; l < p0; ++l) {
      const size_t k = active[l];
      start_rms[l] = cur_rms[k];
      ++out.cycles[k];
    }

    if (xms_memory::enabled())
      xms_memory::replan("z_restart", -1, -1, -1, -1, -1, p0);
    xms_memory::Workspace qr(cycle.qr);
    unique_ptr<xms_memory::Workspace> v_backing, z_backing;
    vector<double> V_mat, Z_mat, H_mat, W_flat, H_tmp, dH_tmp, H_small, G_small, Y_small, Q_res;
    vector<vector<double>> w_blk_vecs;
    resize_z_basis("V", V_mat, n_dim, ldH, v_backing);
    resize_z_basis("Z", Z_mat, n_dim, max_z_cols, z_backing);
    had_basis = true;
    z_report("block_restart",cycle,n_dim,sizeof(double)*(V_mat.capacity()+Z_mat.capacity()));
    H_mat.assign(ldH * max_z_cols, 0.0);
    qr.materialized();

    // Step 0: column-equilibrated 2-pass CGS2 QR of [-defect[active[0..p0-1]]]
    vector<double> scales(p0, 0.0);
    vector<double> G_init(p0 * p0, 0.0); // row-stride p0, only first r0 rows used
    size_t r0 = 0;
    vector<double> u_buf(n_dim), c_tmp(p0);
    for (size_t l = 0; l < p0; ++l) {
      const size_t k = active[l];
      const double* def_k = defects[k].data();
      if (all_ci_refs) {
        std::copy_n(def_k, n_dim, r_est.data());
        complement.project(r_est.data() + orb_size);
        def_k = r_est.data();
      }
      const double sc = std::sqrt(std::max(0.0, ddot_(i_n, def_k, 1, def_k, 1)));
      scales[l] = sc;
      if (!(sc > 1.0e-30) || !std::isfinite(sc)) continue;
      const double inv_sc = -1.0 / sc;
      for (size_t idx = 0; idx < n_dim; ++idx) u_buf[idx] = inv_sc * def_k[idx];
      if (r0 > 0) {
        const int i_r0 = static_cast<int>(r0);
        for (int pass = 0; pass < 2; ++pass) {
          dgemv_("T", i_n, i_r0, 1.0, V_mat.data(), i_n, u_buf.data(), 1, 0.0, c_tmp.data(), 1);
          dgemv_("N", i_n, i_r0, -1.0, V_mat.data(), i_n, c_tmp.data(), 1, 1.0, u_buf.data(), 1);
          for (size_t i = 0; i < r0; ++i) G_init[i + l * p0] += c_tmp[i];
        }
      }
      const double rn = std::sqrt(std::max(0.0, ddot_(i_n, u_buf.data(), 1, u_buf.data(), 1)));
      if (rn > 1.0e-13 && std::isfinite(rn)) {
        double* vcol = V_mat.data() + r0 * n_dim;
        std::copy_n(u_buf.data(), n_dim, vcol);
        dscal_(i_n, 1.0 / rn, vcol, 1);
        G_init[r0 + l * p0] = rn;
        ++r0;
      }
    }
    if (r0 == 0) break;
    for (size_t l = 0; l < p0; ++l) {
      for (size_t i = 0; i < r0; ++i) G_init[i + l * p0] *= scales[l];
    }

    size_t v_start = 0, v_end = r0, nv = r0, nz = 0;
    int local_block_steps = 0;
    vector<double> inner_rms = start_rms;
    bool have_lsq = false;

    while (v_start < v_end && nz < max_z_cols && local_block_steps < min_avail) {
      const size_t b_want = std::min<size_t>(v_end - v_start, max_z_cols - nz);
      vector<const double*> z_ptrs;
      z_ptrs.reserve(b_want);
      for (size_t c = 0; c < b_want; ++c) {
        double* z_dst = Z_mat.data() + (nz + z_ptrs.size()) * n_dim;
        std::copy_n(V_mat.data() + (v_start + c) * n_dim, n_dim, z_dst);
        precond_one(z_dst);
        const double zn = std::sqrt(std::max(0.0, ddot_(i_n, z_dst, 1, z_dst, 1)));
        if (zn > 1.0e-30 && std::isfinite(zn)) {
          dscal_(i_n, 1.0 / zn, z_dst, 1);
          z_ptrs.push_back(z_dst);
        }
      }
      const size_t b_kept = z_ptrs.size();
      if (b_kept == 0) break;

      apply_batch(z_ptrs, w_blk_vecs);
      out.total_mv += b_kept;
      ++local_block_steps;
      for (size_t k : active) ++out.steps[k];

      W_flat.resize(n_dim * b_kept);
      vector<double> w_orig(b_kept, 0.0);
      for (size_t c = 0; c < b_kept; ++c) {
        double* wcol = W_flat.data() + c * n_dim;
        std::copy_n(w_blk_vecs[c].data(), n_dim, wcol);
        complement.project(wcol + orb_size);
        w_orig[c] = std::sqrt(std::max(0.0, ddot_(i_n, wcol, 1, wcol, 1)));
      }

      // 2-pass BLAS-3 CGS2 orthogonalization of W_flat against V[:, 0:nv]
      const int i_nv = static_cast<int>(nv);
      const int i_bk = static_cast<int>(b_kept);
      H_tmp.assign(nv * b_kept, 0.0);
      dH_tmp.assign(nv * b_kept, 0.0);
      dgemm_("T", "N", i_nv, i_bk, i_n, 1.0, V_mat.data(), i_n, W_flat.data(), i_n, 0.0, H_tmp.data(), i_nv);
      dgemm_("N", "N", i_n, i_bk, i_nv, -1.0, V_mat.data(), i_n, H_tmp.data(), i_nv, 1.0, W_flat.data(), i_n);
      dgemm_("T", "N", i_nv, i_bk, i_n, 1.0, V_mat.data(), i_n, W_flat.data(), i_n, 0.0, dH_tmp.data(), i_nv);
      dgemm_("N", "N", i_n, i_bk, i_nv, -1.0, V_mat.data(), i_n, dH_tmp.data(), i_nv, 1.0, W_flat.data(), i_n);
      for (size_t c = 0; c < b_kept; ++c) {
        double* hdst = H_mat.data() + (nz + c) * ldH;
        const double* h1 = H_tmp.data() + c * nv;
        const double* h2 = dH_tmp.data() + c * nv;
        for (size_t i = 0; i < nv; ++i) hdst[i] = h1[i] + h2[i];
      }

      // In-block 2-pass CGS2 QR with rank-revealing deflation
      size_t r_new = 0;
      vector<double> c_in(b_kept, 0.0);
      for (size_t c = 0; c < b_kept; ++c) {
        double* wcol = W_flat.data() + c * n_dim;
        double* hdst = H_mat.data() + (nz + c) * ldH + nv;
        if (r_new > 0) {
          const int i_rn = static_cast<int>(r_new);
          const double* V_new = V_mat.data() + nv * n_dim;
          for (int pass = 0; pass < 2; ++pass) {
            dgemv_("T", i_n, i_rn, 1.0, V_new, i_n, wcol, 1, 0.0, c_in.data(), 1);
            dgemv_("N", i_n, i_rn, -1.0, V_new, i_n, c_in.data(), 1, 1.0, wcol, 1);
            for (size_t i = 0; i < r_new; ++i) hdst[i] += c_in[i];
          }
        }
        const double hn = std::sqrt(std::max(0.0, ddot_(i_n, wcol, 1, wcol, 1)));
        if (hn > 1.0e-14 * std::max(1.0, w_orig[c]) && std::isfinite(hn)) {
          double* vdst = V_mat.data() + (nv + r_new) * n_dim;
          std::copy_n(wcol, n_dim, vdst);
          dscal_(i_n, 1.0 / hn, vdst, 1);
          hdst[r_new] = hn;
          ++r_new;
        }
      }

      v_start = v_end;
      nv += r_new;
      v_end = nv;
      nz += b_kept;

      // Exact small least-squares solve min_Y ||G_small - H_small Y||_F
      H_small.assign(nv * nz, 0.0);
      for (size_t c = 0; c < nz; ++c)
        std::copy_n(H_mat.data() + c * ldH, nv, H_small.data() + c * nv);
      G_small.assign(nv * p0, 0.0);
      for (size_t l = 0; l < p0; ++l)
        std::copy_n(G_init.data() + l * p0, r0, G_small.data() + l * nv);

      solve_block_lsq(static_cast<int>(nv), static_cast<int>(nz), i_p0,
                      H_small.data(), static_cast<int>(nv),
                      G_small.data(), static_cast<int>(nv),
                      Y_small, Q_res);
      have_lsq = true;

      size_t n_conv = 0;
      double max_unconv_ratio = 0.0;
      const int i_nv_now = static_cast<int>(nv);
      for (size_t l = 0; l < p0; ++l) {
        const size_t k = active[l];
        const double* ql = Q_res.data() + l * nv;
        const double q_nrm = std::sqrt(std::max(0.0, ddot_(i_nv_now, ql, 1, ql, 1)));
        inner_rms[l] = c_bound * q_nrm;
        if (r_new == 0 || inner_rms[l] < 2.5 * tols[k]) {
          dgemv_("N", i_n, i_nv_now, 1.0, V_mat.data(), i_n, ql, 1, 0.0, r_est.data(), 1);
          double eo = 0.0, ec = 0.0;
          inner_rms[l] = measure_flat(r_est.data(), eo, ec);
        }
        if (inner_rms[l] < 0.85 * inner_tols[k]) {
          ++n_conv;
        } else {
          max_unconv_ratio = std::max(max_unconv_ratio, inner_rms[l] / std::max(1.0e-30, tols[k]));
        }
      }
      if (r_new == 0 || n_conv == p0) break;
      if (n_conv > 0 && n_conv < p0 && local_block_steps >= 4 && max_unconv_ratio > 50.0) break;
    }

    if (!have_lsq || nz == 0) break;

    // Reconstruct delta_X = Z_mat(:, 0:nz) * Y_small in one BLAS-3 DGEMM
    vector<double> dX(n_dim * p0, 0.0);
    dgemm_("N", "N", i_n, i_p0, static_cast<int>(nz), 1.0, Z_mat.data(), i_n,
           Y_small.data(), static_cast<int>(nz), 0.0, dX.data(), i_n);

    vector<const double*> sol_ptrs_active(p0, nullptr);
    for (size_t l = 0; l < p0; ++l) {
      const size_t k = active[l];
      daxpy_(i_n, 1.0, dX.data() + l * n_dim, 1, out.sol_flat[k].data(), 1);
      clean_sol(out.sol_flat[k].data());
      sol_ptrs_active[l] = out.sol_flat[k].data();
    }

    // Exact batched FP64 residual audit
    const auto aud_t0 = Clock::now();
    apply_batch(sol_ptrs_active, img_active_vecs);
    const double aud_dt = chrono::duration<double>(Clock::now() - aud_t0).count();
    const double aud_share = aud_dt / static_cast<double>(p0);

    vector<size_t> still_active = std::move(deferred);
    for (size_t l = 0; l < p0; ++l) {
      const size_t k = active[l];
      out.audit_seconds[k] += aud_share;
      out.exact_img_flat[k] = std::move(img_active_vecs[l]);
      audited[k] = true;
      for (size_t idx = 0; idx < n_dim; ++idx)
        defects[k][idx] = out.exact_img_flat[k][idx] + sources_flat[k][idx];
      cur_rms[k] = assess_defect(k);
      if (log_native_cycles && mpi__->rank() == 0) {
        std::printf("Z_NATIVE_CYCLE target=%zu cycle=%d inner_steps=%d start_rms=%.16e inner_rms=%.16e true_orbital=%.16e true_ci=%.16e\n",
                    k, out.cycles[k], local_block_steps, start_rms[l], inner_rms[l], out.orb_rms[k], out.ci_rms[k]);
        std::fflush(stdout);
      }
      if (cur_rms[k] < tols[k]) {
        out.converged[k] = true;
      } else {
        still_active.push_back(k);
      }
    }
    active.swap(still_active);
  }

  // Independently audit any warm-started target that entered pre-converged
  vector<size_t> need_aud;
  vector<const double*> aud_ptrs;
  for (size_t k = 0; k < K; ++k) {
    if (!audited[k]) {
      need_aud.push_back(k);
      aud_ptrs.push_back(out.sol_flat[k].data());
    }
  }
  if (!need_aud.empty()) {
    const auto aud_t0 = Clock::now();
    apply_batch(aud_ptrs, img_active_vecs);
    const double aud_share = chrono::duration<double>(Clock::now() - aud_t0).count() / static_cast<double>(need_aud.size());
    for (size_t l = 0; l < need_aud.size(); ++l) {
      const size_t k = need_aud[l];
      out.audit_seconds[k] += aud_share;
      out.exact_img_flat[k] = std::move(img_active_vecs[l]);
      for (size_t idx = 0; idx < n_dim; ++idx)
        defects[k][idx] = out.exact_img_flat[k][idx] + sources_flat[k][idx];
      cur_rms[k] = assess_defect(k);
      out.converged[k] = (cur_rms[k] < tols[k]);
    }
  }

  if (had_basis) xms_memory::event("Z", "basis", "scope_exit");
  return out;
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

void add_xms_density(Matrix& zcore, const Matrix& dcheck, int nclosed, int nact) {
  const int occ = nclosed + nact;
  if (dcheck.ndim() != occ || dcheck.mdim() != occ)
    throw logic_error("XMS dcheck must be padded to the occupied space");
  for (int j = 0; j < occ; ++j)
    for (int i = 0; i <= j; ++i) {
      const double d = dcheck.element(i, j), dt = dcheck.element(j, i);
      if (!std::isfinite(d) || !std::isfinite(dt) || (i < nclosed && (d != 0.0 || dt != 0.0)) ||
          std::abs(d - dt) > 1.e-10 * max(1.0, std::abs(d)))
        throw logic_error("XMS CI response requires a symmetric active-space dcheck");
    }
  zcore.add_block(1.0, 0, 0, occ, occ, dcheck);
}

// After division by the SA weight, varying both sides of <C|E_pq|C>
// gives G[Zsc + D] + G[Zsc + D]^T. For XMS, SMITH already included
// one G[D] in the CI source. Only D (dcheck) is confined to the active
// block, so its contribution can be removed using the existing KH ERIs.
Matrix zcore_ci_operator(const Matrix& gzcore, int nclosed, int nact,
                         const shared_ptr<const Matrix>& dcheck, const FCI& fci, int nstate) {
  const int occ = nclosed + nact;
  if (gzcore.ndim() < occ || gzcore.mdim() != occ)
    throw logic_error("Invalid occupied columns in Z CI response");

  const auto active = fci.jop();
  if (dcheck) {
    for (int s = 0; s < nstate; ++s)
      if (!(std::abs(fci.weight(s) - 1.0 / nstate) < 1.e-13))
        throw logic_error("XMS CI response requires equal state weights");
    if (!active || active->hz() || active->nocc() != nact || active->sizeij() != nact * (nact + 1) / 2)
      throw logic_error("XMS CI response requires packed active KH integrals");
  }
  const auto eri = [&](int i, int j, int k, int l) {
    return active->mo2e(min(i, j), max(i, j), min(k, l), max(k, l));
  };
  Matrix g(nact, nact);
  for (int j = 0; j < nact; ++j)
    for (int i = 0; i <= j; ++i) {
      double gd = 0.0;
      if (dcheck)
        for (int l = 0; l < nact; ++l)
          for (int k = 0; k < nact; ++k)
            gd += dcheck->element(nclosed + k, nclosed + l) * (eri(i, j, k, l) - 0.5 * eri(i, k, j, l));
      const int u = i + nclosed, v = j + nclosed;
      const double value = gzcore.element(u, v) + gzcore.element(v, u) - gd;
      if (!std::isfinite(value)) throw runtime_error("Nonfinite Z CI response operator");
      g(i, j) = g(j, i) = value;
    }
  return g;
}

void add_det_zcore_ci(Dvec& source, const Matrix& g, const FCI& fci) {
  for (int s = 0; s < source.ij(); ++s) {
    const auto deriv = fci.rdm1deriv(s);
    for (size_t ij = 0; ij < g.size(); ++ij)
      source.data(s)->ax_plus_y(g.data()[ij], deriv->data(ij));
  }
  // FCI::rdm1deriv switches the CI vectors to the expanded determinant list.
  if (fci.civectors() && fci.det())
    fci.civectors()->set_det(fci.det());
}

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
    if (mpi__->size() != 1 || !geom.df()
        || !halfj || halfj->block().size() != 1 || !fullb || fullb->block().size() != 1)
      return;
    naux = geom.df()->naux();
    nbasis = geom.df()->nbasis0();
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
        geom.df()->nbasis1() != nbasis || halfj->block(0)->asize() != naux ||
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
    if (geom.df()->block().size() == 1)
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

  // Reusable batch scratch buffers (sized on demand by complete_orbital_sigma_batch)
  vector<double> P_slab_batch;
  vector<double> fullz_buf_batch;
  vector<double> fz_aa_batch;
  vector<double> fz_tr_batch;
  vector<double> fz_ca_batch;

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

  struct LaneMeta {
    int b;
    int s;
    LaneMeta() : b(0), s(0) {}
    LaneMeta(int bb, int ss) : b(bb), s(ss) {}
  };
  vector<size_t> pair_p_;
  vector<size_t> pair_q_;
  vector<double> c_pack_scratch_;
  vector<vector<double>> fused_w_batches_;
  vector<vector<double>> fused_sig_batches_;
  vector<vector<LaneMeta>> fused_meta_batches_;
  bool fused_batch_pending_ = false;
  bool force_unfused_ = false;

  template <int L>
  void trial_lane_impl_(const vector<const Matrix*>& zs, const LaneMeta* meta,
                        const MOFile* h, vector<double>& gram_all_targets,
                        double* w_batch, double* sig_pack) {
    const auto& exc_csr = table_->excitations();
    const uint64_t* exc_off = exc_csr.offsets.data();
    const uint32_t* exc_col = exc_csr.columns.data();
    const double* exc_val = exc_csr.values.data();
    const size_t n_u = static_cast<size_t>(n_);
    const size_t rows_u = static_cast<size_t>(rows_);
    const size_t p_u = n_u * n_u;
    const size_t q_u = n_u * (n_u + 1) / 2;
    const size_t gsz = p_u * (q_u + 1);
    const size_t B = zs.size();
    const int p_i = static_cast<int>(p_u);
    const int q_i = static_cast<int>(q_u);
    const int rows_i = rows_;
    const double* h1_ptr = h ? h->mo1e_ptr() : nullptr;
    const double* h2_ptr = h ? h->mo2e_ptr() : nullptr;

    c_pack_scratch_.resize(rows_u * static_cast<size_t>(L));
    double* c_pack = c_pack_scratch_.data();
    const double* z_cols[L];
    for (int l = 0; l < L; ++l)
      z_cols[l] = zs[static_cast<size_t>(meta[l].b)]->element_ptr(0, meta[l].s);

    const int wt = std::max(1, ::bagel::thread_budget::worker_threads());
    bool in_par = false;
#ifdef _OPENMP
    in_par = (omp_in_parallel() != 0);
#endif
    const bool do_omp = (wt > 1) && !in_par && (rows_u * q_u * static_cast<size_t>(L) >= 8192);
    const size_t nth_eff = do_omp ? static_cast<size_t>(wt) : 1;

    const size_t per_row_bytes =
        (static_cast<size_t>(L) * p_u + (h ? 2 * static_cast<size_t>(L) * q_u : 0)) * sizeof(double);
    const size_t tile_cap = (256ULL * 1024ULL) / std::max<size_t>(1, per_row_bytes);
    const size_t target_tiles = std::max<size_t>(1, nth_eff * 4);
    const size_t balance_r = std::max<size_t>(16, (rows_u + target_tiles - 1) / target_tiles);
    const size_t tile_r = std::max<size_t>(
        16, std::min<size_t>(std::min<size_t>(balance_r, std::max<size_t>(16, tile_cap)), 128));
    const size_t n_tiles = (rows_u + tile_r - 1) / tile_r;

    vector<double> gram_threads(nth_eff * B * gsz, 0.0);
    ::bagel::thread_budget::ParallelExceptionSlot exc;

#ifdef _OPENMP
    #pragma omp parallel num_threads(wt) if (do_omp)
#endif
    {
      LocalMKLGuard mkl_guard(true);
#ifdef _OPENMP
      const size_t tid = do_omp ? static_cast<size_t>(omp_get_thread_num()) : 0;
#else
      const size_t tid = 0;
#endif
      double* gram_tid = gram_threads.data() + tid * B * gsz;
      vector<double> ord_tile, b_tile, w_tile;
      exc.run([&]() {
        ord_tile.resize(static_cast<size_t>(L) * tile_r * p_u);
        if (h) {
          b_tile.resize(tile_r * static_cast<size_t>(L) * q_u);
          w_tile.resize(tile_r * static_cast<size_t>(L) * q_u);
        }
      });

#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (size_t r = 0; r < rows_u; ++r) {
        double* cp = c_pack + r * static_cast<size_t>(L);
        for (int l = 0; l < L; ++l) cp[l] = z_cols[l][r];
      }

#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (size_t tidx = 0; tidx < n_tiles; ++tidx) {
        if (exc.has_exception() || ord_tile.empty()) continue;
        const size_t r0 = tidx * tile_r;
        const size_t r1 = std::min<size_t>(r0 + tile_r, rows_u);
        const size_t len = r1 - r0;
        const int len_i = static_cast<int>(len);
        const size_t m_len = len * static_cast<size_t>(L);
        if (h) std::fill_n(sig_pack + r0 * static_cast<size_t>(L), m_len, 0.0);

        for (size_t a = 0; a < q_u; ++a) {
          const size_t po = pair_p_[a];
          const size_t qo = pair_q_[a];
          const size_t pq = po + n_u * qo;
          const size_t base_pq = pq * rows_u;
          const double h1a = h ? h1_ptr[a] : 0.0;
          double* ba = h ? (b_tile.data() + a * m_len) : nullptr;
          if (po == qo) {
            for (size_t dr = 0; dr < len; ++dr) {
              double acc[L];
              for (int l = 0; l < L; ++l) acc[l] = 0.0;
              const uint64_t k0 = exc_off[base_pq + r0 + dr];
              const uint64_t k1 = exc_off[base_pq + r0 + dr + 1];
              for (uint64_t k = k0; k < k1; ++k) {
                const double v = exc_val[k];
                const double* cp = c_pack + static_cast<size_t>(exc_col[k]) * static_cast<size_t>(L);
                for (int l = 0; l < L; ++l) acc[l] += v * cp[l];
              }
              for (int l = 0; l < L; ++l)
                ord_tile[(static_cast<size_t>(l) * p_u + pq) * len + dr] = acc[l];
              if (h) {
                double* bd = ba + dr * static_cast<size_t>(L);
                double* sp = sig_pack + (r0 + dr) * static_cast<size_t>(L);
                for (int l = 0; l < L; ++l) {
                  bd[l] = acc[l];
                  sp[l] += h1a * acc[l];
                }
              }
            }
          } else {
            const size_t qp = qo + n_u * po;
            const size_t base_qp = qp * rows_u;
            for (size_t dr = 0; dr < len; ++dr) {
              double acc1[L], acc2[L];
              for (int l = 0; l < L; ++l) { acc1[l] = 0.0; acc2[l] = 0.0; }
              const uint64_t k0 = exc_off[base_pq + r0 + dr];
              const uint64_t k1 = exc_off[base_pq + r0 + dr + 1];
              for (uint64_t k = k0; k < k1; ++k) {
                const double v = exc_val[k];
                const double* cp = c_pack + static_cast<size_t>(exc_col[k]) * static_cast<size_t>(L);
                for (int l = 0; l < L; ++l) acc1[l] += v * cp[l];
              }
              const uint64_t m0 = exc_off[base_qp + r0 + dr];
              const uint64_t m1 = exc_off[base_qp + r0 + dr + 1];
              for (uint64_t k = m0; k < m1; ++k) {
                const double v = exc_val[k];
                const double* cp = c_pack + static_cast<size_t>(exc_col[k]) * static_cast<size_t>(L);
                for (int l = 0; l < L; ++l) acc2[l] += v * cp[l];
              }
              for (int l = 0; l < L; ++l) {
                ord_tile[(static_cast<size_t>(l) * p_u + pq) * len + dr] = acc1[l];
                ord_tile[(static_cast<size_t>(l) * p_u + qp) * len + dr] = acc2[l];
              }
              if (h) {
                double* bd = ba + dr * static_cast<size_t>(L);
                double* sp = sig_pack + (r0 + dr) * static_cast<size_t>(L);
                for (int l = 0; l < L; ++l) {
                  const double sv = acc1[l] + acc2[l];
                  bd[l] = sv;
                  sp[l] += h1a * sv;
                }
              }
            }
          }
        }

        for (int l = 0; l < L; ++l) {
          const size_t b = static_cast<size_t>(meta[l].b);
          const size_t s = static_cast<size_t>(meta[l].s);
          const double w = weights_[s];
          const double* ord_l = ord_tile.data() + static_cast<size_t>(l) * p_u * len;
          double* g_dst = gram_tid + b * gsz;
          dgemm_("T", "N", p_i, q_i, len_i, w, ord_l, len_i,
                 ref_cache_->pairs[s].data() + r0, rows_i, 1.0, g_dst, p_i);
          dgemv_("T", len_i, p_i, w, ord_l, len_i,
                 ref_cache_->reference[s].data() + r0, 1, 1.0, g_dst + p_u * q_u, 1);
        }

        if (h) {
          const int m_i = static_cast<int>(m_len);
          dgemm_("N", "N", m_i, q_i, q_i, 0.5, b_tile.data(), m_i, h2_ptr, q_i, 0.0, w_tile.data(), m_i);
          const size_t rl = rows_u * static_cast<size_t>(L);
          for (size_t a = 0; a < q_u; ++a)
            std::copy_n(w_tile.data() + a * m_len, m_len, w_batch + a * rl + r0 * static_cast<size_t>(L));
        }
      }
    }
    exc.rethrow_if_any();

    for (size_t tid = 0; tid < nth_eff; ++tid)
      blas::ax_plus_y_n(1.0, gram_threads.data() + tid * B * gsz, B * gsz, gram_all_targets.data());
  }

  template <int L>
  void finish_ci_lane_impl_(const vector<const Matrix*>& zs, const vector<const MOFile*>& htildes,
                            const LaneMeta* meta, const vector<double>& state_energies,
                            const double core_energy, const double lambda,
                            double* w_batch, double* sig_pack,
                            vector<shared_ptr<Matrix>>& sigmas) {
    const auto& exc_csr = table_->excitations();
    const uint64_t* exc_off = exc_csr.offsets.data();
    const uint32_t* exc_col = exc_csr.columns.data();
    const double* exc_val = exc_csr.values.data();
    const size_t n_u = static_cast<size_t>(n_);
    const size_t rows_u = static_cast<size_t>(rows_);
    const size_t q_u = n_u * (n_u + 1) / 2;
    const size_t rl = rows_u * static_cast<size_t>(L);
    const int q_i = static_cast<int>(q_u);
    const int rows_i = rows_;
    const double inv_lam2 = 1.0 / (lambda * lambda);

    const double* h1_ptrs[L];
    const double* h2_ptrs[L];
    const double* z_cols[L];
    double* sig_cols[L];
    double e_shifts[L];
    for (int l = 0; l < L; ++l) {
      const size_t b = static_cast<size_t>(meta[l].b);
      const size_t s = static_cast<size_t>(meta[l].s);
      h1_ptrs[l] = htildes[b]->mo1e_ptr();
      h2_ptrs[l] = htildes[b]->mo2e_ptr();
      z_cols[l] = zs[b]->element_ptr(0, static_cast<int>(s));
      sig_cols[l] = sigmas[b]->element_ptr(0, static_cast<int>(s));
      e_shifts[l] = core_energy - state_energies[s];
    }

    const int wt = std::max(1, ::bagel::thread_budget::worker_threads());
    bool in_par = false;
#ifdef _OPENMP
    in_par = (omp_in_parallel() != 0);
#endif
    const bool do_omp = (wt > 1) && !in_par && (rows_u * q_u * static_cast<size_t>(L) >= 8192);
    const size_t nth_eff = do_omp ? static_cast<size_t>(wt) : 1;
    const size_t target_tiles = std::max<size_t>(1, nth_eff * 4);
    const size_t balance_r = std::max<size_t>(16, (rows_u + target_tiles - 1) / target_tiles);
    const size_t tile_r = std::max<size_t>(16, std::min<size_t>(balance_r, std::max<size_t>(16, tile_)));
    const size_t n_tiles = (rows_u + tile_r - 1) / tile_r;

    ::bagel::thread_budget::ParallelExceptionSlot exc;

#ifdef _OPENMP
    #pragma omp parallel num_threads(wt) if (do_omp)
#endif
    {
      LocalMKLGuard mkl_guard(true);
      vector<double> w_tmp, s_tmp;
      exc.run([&]() {
        w_tmp.resize(tile_r * q_u);
        s_tmp.resize(tile_r);
      });

      // Phase 1: add 0.5*lambda*B_C*V_tilde into w_batch and lambda*B_C*h_tilde + (E_core - E_s)*Z into sig_pack
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (size_t tidx = 0; tidx < n_tiles; ++tidx) {
        if (exc.has_exception() || w_tmp.empty()) continue;
        const size_t r0 = tidx * tile_r;
        const size_t r1 = std::min<size_t>(r0 + tile_r, rows_u);
        const size_t len = r1 - r0;
        const int len_i = static_cast<int>(len);
        for (int l = 0; l < L; ++l) {
          const size_t s = static_cast<size_t>(meta[l].s);
          const double* bc_ptr = ref_cache_->pairs[s].data() + r0;
          dgemm_("N", "N", len_i, q_i, q_i, 0.5 * lambda, bc_ptr, rows_i,
                 h2_ptrs[l], q_i, 0.0, w_tmp.data(), len_i);
          dgemv_("N", len_i, q_i, lambda, bc_ptr, rows_i,
                 h1_ptrs[l], 1, 0.0, s_tmp.data(), 1);
          const double es = e_shifts[l];
          const double* zc = z_cols[l] + r0;
          for (size_t dr = 0; dr < len; ++dr)
            sig_pack[(r0 + dr) * static_cast<size_t>(L) + static_cast<size_t>(l)] += s_tmp[dr] + es * zc[dr];
          for (size_t a = 0; a < q_u; ++a) {
            const double* src = w_tmp.data() + a * len;
            double* dst = w_batch + a * rl + r0 * static_cast<size_t>(L) + static_cast<size_t>(l);
            for (size_t dr = 0; dr < len; ++dr)
              dst[dr * static_cast<size_t>(L)] += src[dr];
          }
        }
      }

      // Phase 2: ascending-pair L-lane SIMD CSR reduction + unpack & scale
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (size_t tidx = 0; tidx < n_tiles; ++tidx) {
        if (exc.has_exception()) continue;
        const size_t r0 = tidx * tile_r;
        const size_t r1 = std::min<size_t>(r0 + tile_r, rows_u);
        for (size_t a = 0; a < q_u; ++a) {
          const size_t po = pair_p_[a];
          const size_t qo = pair_q_[a];
          const size_t base_pq = (po + n_u * qo) * rows_u;
          const double* wa = w_batch + a * rl;
          if (po == qo) {
            for (size_t r = r0; r < r1; ++r) {
              double* sp = sig_pack + r * static_cast<size_t>(L);
              double acc[L];
              for (int l = 0; l < L; ++l) acc[l] = sp[l];
              const uint64_t k0 = exc_off[base_pq + r];
              const uint64_t k1 = exc_off[base_pq + r + 1];
              for (uint64_t k = k0; k < k1; ++k) {
                const double v = exc_val[k];
                const double* wp = wa + static_cast<size_t>(exc_col[k]) * static_cast<size_t>(L);
                for (int l = 0; l < L; ++l) acc[l] += v * wp[l];
              }
              for (int l = 0; l < L; ++l) sp[l] = acc[l];
            }
          } else {
            const size_t base_qp = (qo + n_u * po) * rows_u;
            for (size_t r = r0; r < r1; ++r) {
              double* sp = sig_pack + r * static_cast<size_t>(L);
              double acc[L];
              for (int l = 0; l < L; ++l) acc[l] = sp[l];
              const uint64_t k0 = exc_off[base_pq + r];
              const uint64_t k1 = exc_off[base_pq + r + 1];
              for (uint64_t k = k0; k < k1; ++k) {
                const double v = exc_val[k];
                const double* wp = wa + static_cast<size_t>(exc_col[k]) * static_cast<size_t>(L);
                for (int l = 0; l < L; ++l) acc[l] += v * wp[l];
              }
              const uint64_t m0 = exc_off[base_qp + r];
              const uint64_t m1 = exc_off[base_qp + r + 1];
              for (uint64_t k = m0; k < m1; ++k) {
                const double v = exc_val[k];
                const double* wp = wa + static_cast<size_t>(exc_col[k]) * static_cast<size_t>(L);
                for (int l = 0; l < L; ++l) acc[l] += v * wp[l];
              }
              for (int l = 0; l < L; ++l) sp[l] = acc[l];
            }
          }
        }
        for (size_t r = r0; r < r1; ++r) {
          const double* sp = sig_pack + r * static_cast<size_t>(L);
          for (int l = 0; l < L; ++l) sig_cols[l][r] = inv_lam2 * sp[l];
        }
      }
    }
    exc.rethrow_if_any();
  }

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
    const size_t n_u = static_cast<size_t>(n_);
    const size_t q_u = n_u * (n_u + 1) / 2;
    pair_p_.resize(q_u);
    pair_q_.resize(q_u);
    size_t idx = 0;
    for (size_t q = 0; q < n_u; ++q)
      for (size_t p = 0; p <= q; ++p, ++idx) {
        pair_p_[idx] = p;
        pair_q_[idx] = q;
      }
  }

  void set_force_unfused(const bool v) { force_unfused_ = v; }

  // Sum g_ij E_ij|C_s> directly in CSFs before applying the CI/orbital scaling.
  void add_zcore_ci(Matrix& source, const Matrix& g) {
    check_shape(source);
    const int p=n_*n_;
    assert(g.ndim() == n_ && g.mdim() == n_);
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
    const size_t q_u = static_cast<size_t>(n_) * static_cast<size_t>(n_ + 1) / 2;
    const size_t total_work_bytes = static_cast<size_t>(states_) * static_cast<size_t>(rows_) * q_u * sizeof(double);
    if (!force_unfused_ && states_ >= 2 && rows_ > 0 && q_u > 0 &&
        (!h || total_work_bytes <= 384ULL * 1024ULL * 1024ULL)) {
      vector<const Matrix*> zs(1, &z);
      vector<shared_ptr<RDM<1>>> ones;
      vector<shared_ptr<RDM<2>>> twos;
      vector<shared_ptr<Matrix>> sigs;
      trial_batch(zs, h, ones, twos, sigs);
      if (h) sigma = sigs[0];
      return make_tuple(ones[0], twos[0]);
    }
    const int p=n_*n_, q=n_*(n_+1)/2;
    if (h && (h->hz() || h->sizeij() != static_cast<int>(op_->pairs())))
      throw invalid_argument("incompatible CSF sigma pairs or integral layout");
    Matrix gram(p,q+1,true);
    if (h)
      sigma=make_shared<Matrix>(rows_,states_,true);
    const bool prof = zprof().enabled;
    const size_t rp_bytes = static_cast<size_t>(rows_) * static_cast<size_t>(p) * sizeof(double);
    const size_t rq_bytes = static_cast<size_t>(rows_) * static_cast<size_t>(q) * sizeof(double);
    const bool use_fused = (!force_unfused_) && (h != nullptr) && (total_work_bytes <= 192ULL * 1024ULL * 1024ULL);
    fused_pending_ = false;
    fused_batch_pending_ = false;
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
    if (fused_batch_pending_) {
      vector<const Matrix*> zs(1, &z);
      vector<const MOFile*> hs(1, &htilde);
      vector<shared_ptr<Matrix>> sigs(1, shared_ptr<Matrix>(&sigma, [](Matrix*){}));
      finish_ci_batch(zs, hs, fci, core_energy, lambda, sigs);
      return;
    }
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

  // Multi-RHS L-lane SIMD (L=1..8) fused trial + finish_ci streaming the excitation CSR ONCE per <= 8 roots.
  void trial_batch(const vector<const Matrix*>& zs, const MOFile* h,
                   vector<shared_ptr<RDM<1>>>& ones, vector<shared_ptr<RDM<2>>>& twos,
                   vector<shared_ptr<Matrix>>& sigmas) {
    const size_t B = zs.size();
    ones.resize(B);
    twos.resize(B);
    sigmas.clear();
    if (h) sigmas.resize(B);
    fused_batch_pending_ = false;
    fused_pending_ = false;
    if (B == 0) return;
    for (size_t b = 0; b < B; ++b) check_shape(*zs[b]);
    if (h && (h->hz() || h->sizeij() != static_cast<int>(op_->pairs())))
      throw invalid_argument("incompatible CSF sigma pairs or integral layout");

    const size_t p_u = static_cast<size_t>(n_) * static_cast<size_t>(n_);
    const size_t q_u = static_cast<size_t>(n_) * static_cast<size_t>(n_ + 1) / 2;
    const size_t total_roots = B * static_cast<size_t>(states_);
    const size_t total_work_bytes = total_roots * static_cast<size_t>(rows_) * q_u * sizeof(double);
    if (force_unfused_ || rows_ == 0 || q_u == 0 || (h && total_work_bytes > 384ULL * 1024ULL * 1024ULL)) {
      // Unfused memory-safe fallback per target
      const bool prev_force = force_unfused_;
      force_unfused_ = true;
      for (size_t b = 0; b < B; ++b) {
        shared_ptr<Matrix> sig_b;
        tie(ones[b], twos[b]) = trial(*zs[b], h, sig_b);
        if (h) sigmas[b] = sig_b;
      }
      force_unfused_ = prev_force;
      return;
    }

    const bool prof = zprof().enabled;
    const double t0 = prof ? znow() : 0.0;
    const size_t gsz = p_u * (q_u + 1);
    vector<double> gram_all(B * gsz, 0.0);

    // Group roots state-first so distinct targets sharing state s sit in the same L-lane batch
    vector<LaneMeta> all_meta;
    all_meta.reserve(total_roots);
    for (int s = 0; s < states_; ++s)
      for (size_t b = 0; b < B; ++b)
        all_meta.push_back(LaneMeta(static_cast<int>(b), s));

    const size_t n_batches = (total_roots + 7) / 8;
    fused_meta_batches_.resize(n_batches);
    if (h) {
      fused_w_batches_.resize(n_batches);
      fused_sig_batches_.resize(n_batches);
      for (size_t b = 0; b < B; ++b)
        sigmas[b] = make_shared<Matrix>(rows_, states_, true);
    }

    size_t pos = 0;
    for (size_t bid = 0; bid < n_batches; ++bid) {
      const size_t rem_roots = total_roots - pos;
      const size_t rem_batches = n_batches - bid;
      const size_t L = (rem_roots + rem_batches - 1) / rem_batches;
      fused_meta_batches_[bid].assign(all_meta.begin() + pos, all_meta.begin() + pos + L);
      double* wb = nullptr;
      double* sp = nullptr;
      if (h) {
        fused_w_batches_[bid].resize(q_u * static_cast<size_t>(rows_) * L);
        fused_sig_batches_[bid].resize(static_cast<size_t>(rows_) * L);
        wb = fused_w_batches_[bid].data();
        sp = fused_sig_batches_[bid].data();
      }
      const LaneMeta* mptr = fused_meta_batches_[bid].data();
      switch (L) {
        case 1: trial_lane_impl_<1>(zs, mptr, h, gram_all, wb, sp); break;
        case 2: trial_lane_impl_<2>(zs, mptr, h, gram_all, wb, sp); break;
        case 3: trial_lane_impl_<3>(zs, mptr, h, gram_all, wb, sp); break;
        case 4: trial_lane_impl_<4>(zs, mptr, h, gram_all, wb, sp); break;
        case 5: trial_lane_impl_<5>(zs, mptr, h, gram_all, wb, sp); break;
        case 6: trial_lane_impl_<6>(zs, mptr, h, gram_all, wb, sp); break;
        case 7: trial_lane_impl_<7>(zs, mptr, h, gram_all, wb, sp); break;
        case 8: trial_lane_impl_<8>(zs, mptr, h, gram_all, wb, sp); break;
        default: throw logic_error("NativeZAction multi-lane batch width out of range");
      }
      pos += L;
    }

    for (size_t b = 0; b < B; ++b) {
      Matrix gram_b(static_cast<int>(p_u), static_cast<int>(q_u + 1), true);
      std::copy_n(gram_all.data() + b * gsz, gsz, gram_b.data());
      tie(ones[b], twos[b]) = response_rdms(gram_b, n_, true);
    }
    if (h) fused_batch_pending_ = true;
    if (prof) zprof().trial_first += znow() - t0;
  }

  void finish_ci_batch(const vector<const Matrix*>& zs, const vector<const MOFile*>& htildes,
                       const FCI& fci, const double core_energy, const double lambda,
                       vector<shared_ptr<Matrix>>& sigmas) {
    const size_t B = zs.size();
    if (B == 0) return;
    const bool do_batch_fused = fused_batch_pending_;
    fused_batch_pending_ = false;
    if (!do_batch_fused) {
      for (size_t b = 0; b < B; ++b)
        finish_ci(*zs[b], *htildes[b], fci, core_energy, lambda, *sigmas[b]);
      return;
    }
    for (size_t b = 0; b < B; ++b) {
      if (htildes[b]->hz() || htildes[b]->sizeij() != static_cast<int>(op_->pairs()))
        throw invalid_argument("incompatible CSF sigma pairs or integral layout");
    }

    const bool prof = zprof().enabled;
    const double t0 = prof ? znow() : 0.0;
    vector<double> state_energies(static_cast<size_t>(states_), 0.0);
    for (int s = 0; s < states_; ++s) state_energies[static_cast<size_t>(s)] = fci.energy(s);

    const size_t n_batches = fused_meta_batches_.size();
    for (size_t bid = 0; bid < n_batches; ++bid) {
      const size_t L = fused_meta_batches_[bid].size();
      const LaneMeta* mptr = fused_meta_batches_[bid].data();
      double* wb = fused_w_batches_[bid].data();
      double* sp = fused_sig_batches_[bid].data();
      switch (L) {
        case 1: finish_ci_lane_impl_<1>(zs, htildes, mptr, state_energies, core_energy, lambda, wb, sp, sigmas); break;
        case 2: finish_ci_lane_impl_<2>(zs, htildes, mptr, state_energies, core_energy, lambda, wb, sp, sigmas); break;
        case 3: finish_ci_lane_impl_<3>(zs, htildes, mptr, state_energies, core_energy, lambda, wb, sp, sigmas); break;
        case 4: finish_ci_lane_impl_<4>(zs, htildes, mptr, state_energies, core_energy, lambda, wb, sp, sigmas); break;
        case 5: finish_ci_lane_impl_<5>(zs, htildes, mptr, state_energies, core_energy, lambda, wb, sp, sigmas); break;
        case 6: finish_ci_lane_impl_<6>(zs, htildes, mptr, state_energies, core_energy, lambda, wb, sp, sigmas); break;
        case 7: finish_ci_lane_impl_<7>(zs, htildes, mptr, state_energies, core_energy, lambda, wb, sp, sigmas); break;
        case 8: finish_ci_lane_impl_<8>(zs, htildes, mptr, state_energies, core_energy, lambda, wb, sp, sigmas); break;
        default: throw logic_error("NativeZAction finish_ci multi-lane batch width out of range");
      }
    }
    if (prof) zprof().fin_reduce += znow() - t0;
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

void ZResponseDensity::compute_batch(
    const vector<const Dvec*>& trials,
    const KnowlesHandy* kh, shared_ptr<const MOFile> jop,
    vector<shared_ptr<Dvec>>* sigmas,
    vector<shared_ptr<RDM<1>>>& ones,
    vector<shared_ptr<RDM<2>>>& twos,
    ZTrialProfile* profile) const {
  const size_t B = trials.size();
  ones.resize(B);
  twos.resize(B);
  if (B == 0) return;
  for (size_t b = 0; b < B; ++b) {
    if (!trials[b] || trials[b]->ij() != reference_->ij() ||
        trials[b]->lena() != det_->lena() || trials[b]->lenb() != det_->lenb())
      throw invalid_argument("ZResponseDensity::compute_batch: incompatible trial CI space");
  }
  const int n = det_->norb(), p = n * n, q = n * (n + 1) / 2, nd = det_->size();
  vector<Matrix> grams(B, Matrix(p, q + 1, true));
  unique_ptr<double[]> trial_pairs, packed;
  shared_ptr<Dvec> e;
  const bool do_sigma = (kh != nullptr && jop && sigmas != nullptr);
  if (do_sigma) {
    packed.reset(new double[static_cast<size_t>(nd) * static_cast<size_t>(q)]);
    e = make_shared<Dvec>(trials[0]->det(), q);
    sigmas->resize(B);
    for (size_t b = 0; b < B; ++b) {
      (*sigmas)[b] = trials[b]->clone();
      (*sigmas)[b]->zero();
    }
  }
  const bool timed = profile && profile->timed;
  double beta = 0.0;
  for (size_t state = mpi__->rank(); state < weights_.size(); state += mpi__->size()) {
    if (!trial_pairs) trial_pairs.reset(new double[static_cast<size_t>(nd) * static_cast<size_t>(p)]);
    const double* ref_pairs_s = reference_pairs_[state]->data();
    const double* ref_c_s = reference_->data(state)->data();
    const double ws = weights_[state];
    for (size_t b = 0; b < B; ++b) {
      const auto ordered_start = ZKHContext::start(timed);
      const double* z = trials[b]->data(state)->data();
#ifdef _OPENMP
      #pragma omp parallel for schedule(static) if (!omp_in_parallel() && static_cast<size_t>(nd) * static_cast<size_t>(p) >= 16384)
#endif
      for (int ij = 0; ij < p; ++ij) {
        double* col = trial_pairs.get() + static_cast<size_t>(ij) * static_cast<size_t>(nd);
        fill_n(col, nd, 0.0);
        add_z_excitation(*det_, ij % n, ij / n, z, col);
      }
      if (profile) ++profile->ordered_roots;
      if (timed) profile->ordered += ZKHContext::seconds(ordered_start);
      dgemm_("T", "N", p, q, nd, ws, trial_pairs.get(), nd, ref_pairs_s, nd, beta, grams[b].data(), p);
      dgemv_("T", nd, p, ws, trial_pairs.get(), nd, ref_c_s, 1, beta, grams[b].element_ptr(0, q), 1);
      if (do_sigma) {
        const auto project_start = ZKHContext::start(timed);
        z_trial_plan::project(n, nd, trial_pairs.get(), packed.get());
        if (profile) ++profile->packed_roots;
        if (timed) profile->project += ZKHContext::seconds(project_start);
        const auto apply_start = ZKHContext::start(timed);
        kh->add_sigma_from_pairs(trials[b]->data(state), (*sigmas)[b]->data(state), jop,
                                 packed.get(), e, profile ? &profile->kh : nullptr);
        if (timed) profile->apply += ZKHContext::seconds(apply_start);
      }
    }
    beta = 1.0;
  }
  for (size_t b = 0; b < B; ++b) {
    if (mpi__->size() > 1) mpi__->allreduce(grams[b].data(), grams[b].size());
    tie(ones[b], twos[b]) = response_rdms(grams[b], n, false);
  }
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

vector<shared_ptr<Matrix>> CPCASSCF::compute_gzcore_occ_batch(
    const vector<shared_ptr<const Matrix>>& zcores,
    const shared_ptr<const DFHalfDist>& halfjj) const {
  const size_t K = zcores.size();
  const size_t nmobasis = coeff_->mdim();
  const size_t nocca = ref_->nocc();
  vector<shared_ptr<Matrix>> outs(K);
  vector<size_t> active;
  for (size_t k = 0; k < K; ++k) {
    if (zcores[k] && nocca > 0 && zcores[k]->rms() > 0.0) {
      active.push_back(k);
    } else {
      outs[k] = make_shared<Matrix>(nmobasis, nocca);
    }
  }
  const size_t M = active.size();
  if (M == 0) return outs;
  if (M == 1) {
    outs[active[0]] = compute_gzcore_occ(zcores[active[0]], halfjj);
    return outs;
  }

  const size_t nbas = coeff_->ndim();
  const size_t imax = static_cast<size_t>(numeric_limits<int>::max());
  const bool fast_ok =
      mpi__->size() == 1 && geom_->df() && halfj_ && halfjj &&
      geom_->df()->block().size() == 1 && halfj_->block().size() == 1 && halfjj->block().size() == 1 &&
      geom_->df()->data2() &&
      geom_->df()->block(0)->b1size() == nbas && geom_->df()->block(0)->b2size() == nbas &&
      halfj_->block(0)->b1size() == nocca && halfj_->block(0)->b2size() == nbas &&
      halfjj->block(0)->b1size() == nocca && halfjj->block(0)->b2size() == nbas &&
      geom_->df()->block(0)->asize() == halfj_->block(0)->asize() &&
      geom_->df()->block(0)->asize() == halfjj->block(0)->asize() &&
      geom_->df()->block(0)->astart() == 0 && halfj_->block(0)->astart() == 0 && halfjj->block(0)->astart() == 0 &&
      geom_->df()->block(0)->asize() == geom_->df()->naux() &&
      geom_->df()->data2()->ndim() == geom_->df()->naux() &&
      geom_->df()->data2()->mdim() == geom_->df()->naux() &&
      geom_->df()->naux() <= imax && nbas <= imax && nmobasis <= imax &&
      M * nocca <= imax && geom_->df()->naux() <= imax / nocca && nbas <= imax / nocca;
  if (!fast_ok) {
    for (size_t m = 0; m < M; ++m)
      outs[active[m]] = compute_gzcore_occ(zcores[active[m]], halfjj);
    return outs;
  }

  const size_t asize = geom_->df()->naux();
  vector<shared_ptr<Matrix>> dmraos(M);
  for (size_t m = 0; m < M; ++m) {
    dmraos[m] = make_shared<Matrix>((*coeff_ * *zcores[active[m]]) ^ *coeff_);
    dmraos[m]->symmetrize();
  }

  const double* df_ptr = geom_->df()->block(0)->data();
  const double* hj_ptr = halfj_->block(0)->data();
  const double* hjj_ptr = halfjj->block(0)->data();
  const size_t m_dim = asize * nocca;
  const size_t col_bytes = std::max<size_t>(1, m_dim * M * sizeof(double));
  size_t max_bs = std::max<size_t>(8, (256ULL * 1024ULL * 1024ULL) / col_bytes);
  max_bs = std::min<size_t>(max_bs, nbas);
  vector<double> dmrao_slab(nbas * M * max_bs);
  vector<double> T_tile(m_dim * M * max_bs);

  const size_t mat_elems = nbas * M * nocca;
  const size_t cd_elems = asize * M;
  int nth = std::min<int>(std::max<int>(1, static_cast<int>(resources__->max_num_threads())), static_cast<int>(nbas));
#ifdef _OPENMP
  if (omp_in_parallel()) nth = 1;
#else
  nth = 1;
#endif
  if (nth > 1 && (mat_elems + cd_elems) * sizeof(double) * static_cast<size_t>(nth) > 256ULL * 1024ULL * 1024ULL) {
    nth = std::max<int>(1, static_cast<int>((256ULL * 1024ULL * 1024ULL) / std::max<size_t>(1, (mat_elems + cd_elems) * sizeof(double))));
  }
  vector<double> K_all(static_cast<size_t>(nth) * mat_elems, 0.0);
  vector<double> cd_all(static_cast<size_t>(nth) * cd_elems, 0.0);

  for (size_t s0 = 0; s0 < nbas; s0 += max_bs) {
    const size_t bs = std::min<size_t>(max_bs, nbas - s0);
    for (size_t s = 0; s < bs; ++s) {
      for (size_t m = 0; m < M; ++m) {
        std::copy_n(dmraos[m]->element_ptr(0, s0 + s), nbas,
                    dmrao_slab.data() + (m + M * s) * nbas);
      }
    }
    dgemm_("N", "N", static_cast<int>(m_dim), static_cast<int>(M * bs), static_cast<int>(nbas),
           -0.5, hjj_ptr, static_cast<int>(m_dim),
           dmrao_slab.data(), static_cast<int>(nbas),
           0.0, T_tile.data(), static_cast<int>(m_dim));

    const bool do_par = (nth > 1 && bs > 1);
    ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth) if (do_par)
#endif
    {
      LocalMKLGuard mkl_guard(do_par);
#ifdef _OPENMP
      const int tid = do_par ? omp_get_thread_num() : 0;
#else
      const int tid = 0;
#endif
      double* K_loc = K_all.data() + static_cast<size_t>(tid) * mat_elems;
      double* cd_loc = cd_all.data() + static_cast<size_t>(tid) * cd_elems;
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (size_t s = 0; s < bs; ++s) {
        if (exc.has_exception()) continue;
        exc.run([&]() {
          const double* df_s = df_ptr + (s0 + s) * asize * nbas;
          const double* d_s = dmrao_slab.data() + s * nbas * M;
          const double* T_s = T_tile.data() + s * m_dim * M;
          dgemm_("N", "N", static_cast<int>(asize), static_cast<int>(M), static_cast<int>(nbas),
                 1.0, df_s, static_cast<int>(asize), d_s, static_cast<int>(nbas),
                 1.0, cd_loc, static_cast<int>(asize));
          dgemm_("T", "N", static_cast<int>(nbas), static_cast<int>(M * nocca), static_cast<int>(asize),
                 1.0, df_s, static_cast<int>(asize), T_s, static_cast<int>(asize),
                 1.0, K_loc, static_cast<int>(nbas));
        });
      }
    }
    exc.rethrow_if_any();
  }

  for (int t = 1; t < nth; ++t) {
    blas::ax_plus_y_n(1.0, K_all.data() + static_cast<size_t>(t) * mat_elems, mat_elems, K_all.data());
    blas::ax_plus_y_n(1.0, cd_all.data() + static_cast<size_t>(t) * cd_elems, cd_elems, cd_all.data());
  }

  vector<double> cd1_all(asize * M, 0.0);
  dgemm_("N", "N", static_cast<int>(asize), static_cast<int>(M), static_cast<int>(asize),
         1.0, geom_->df()->data2()->data(), static_cast<int>(asize),
         cd_all.data(), static_cast<int>(asize),
         0.0, cd1_all.data(), static_cast<int>(asize));

  vector<double> J_all(nocca * nbas * M, 0.0);
  dgemm_("T", "N", static_cast<int>(nocca * nbas), static_cast<int>(M), static_cast<int>(asize),
         1.0, hj_ptr, static_cast<int>(asize),
         cd1_all.data(), static_cast<int>(asize),
         0.0, J_all.data(), static_cast<int>(nocca * nbas));

  for (size_t m = 0; m < M; ++m) {
    double* gk_m = K_all.data() + m * nbas * nocca;
    const double* j_m = J_all.data() + m * nocca * nbas;
    for (size_t i = 0; i < nocca; ++i)
      for (size_t mu = 0; mu < nbas; ++mu)
        gk_m[mu + nbas * i] += j_m[i + nocca * mu];
  }

  vector<double> gmo_all(nmobasis * M * nocca, 0.0);
  dgemm_("T", "N", static_cast<int>(nmobasis), static_cast<int>(M * nocca), static_cast<int>(nbas),
         1.0, coeff_->data(), static_cast<int>(nbas),
         K_all.data(), static_cast<int>(nbas),
         0.0, gmo_all.data(), static_cast<int>(nmobasis));

  for (size_t m = 0; m < M; ++m) {
    auto out = make_shared<Matrix>(nmobasis, nocca);
    std::copy_n(gmo_all.data() + m * nmobasis * nocca, nmobasis * nocca, out->data());
    outs[active[m]] = std::move(out);
  }
  return outs;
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

  auto* native = native_csf::current();
  if (native && !native->table) throw logic_error("native CSF response lacks a table");
  const size_t ci_length = native ? z_memory::product({native->table->ncsf(),size_t(ref_->nstate())})
                                  : grad_->second()->size();
  const bool is_panel_df_single = (dynamic_cast<const xms_memory::PanelDF*>(geom_->df().get()) != nullptr);
  auto shape = z_problem(coeff_->ndim(),nmobasis,geom_->naux(),nocca,nact,ref_->nstate(),
                         ci_length,1,1,native != nullptr,native != nullptr,is_panel_df_single);
  shape.fixed = z_memory::sum({shape.fixed,z_memory::current_limits().prior_outputs});
  const auto storage = z_sequential(shape,zmaxiter);
  z_report(native ? "native" : "sequential_det",storage,shape.length);
  unique_ptr<xms_memory::Workspace> work(new xms_memory::Workspace(native ? storage.fixed : storage.total));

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
    if (ncore_ < 0 || ncore_ > nclosed) throw logic_error("invalid frozen core size in Z response");
    zcore = make_shared<Matrix>(nmobasis, nmobasis);

    if (imag_) {
      for (int i = 0; i != nclosed; ++i) {
        for (int j = 0; j != nclosed; ++j) {
          // Frozen-frozen rotations preserve the doubly occupied projector.
          // Their antisymmetric derivative is zero. Dividing roundoff by a
          // small core gap would spuriously drive the physical response.
          if (i == j || (i < ncore_ && j < ncore_)) continue;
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
    if (additional_den)
      add_xms_density(*zcore, *additional_den, nclosed, nact);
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

  work->materialized();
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
      const Matrix g = zcore_ci_operator(*gzcore_occ, nclosed, nact, additional_den, *fci_, ref_->nstate());
      action.add_zcore_ci(*ci, g);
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
      if (mpi__->size() == 1 && !z_bounded())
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
    if (mpi__->size() == 1 && !z_bounded()) {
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
          auto dx = solve_native_fgmres(storage, full_def, zmaxiter, zthresh, lambda, ndet, apply_rec, precondition,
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
          y_sol = solve_native_fgmres(storage, b_perp, zmaxiter, solve_thresh, lambda, ndet, apply_deflated, precond_deflated,
                                      nclosed, nact, nvirt, *refs, project_all);
          gcro_ok = static_cast<bool>(y_sol) && !deflate_degen;
        } catch (const xms_memory::Refused&) {
          throw;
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
          result = solve_native_fgmres(storage, source, zmaxiter, zthresh, lambda, ndet, apply_rec, precondition,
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
          auto dx_pol = solve_native_fgmres(storage, full_def, zmaxiter, zthresh, lambda, ndet, apply_rec, precondition,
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
              auto dx = solve_native_fgmres(storage, r_init, zmaxiter, ws_thresh, lambda, ndet, apply_rec, precondition,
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
              auto dx_p = solve_native_fgmres(storage, full_def, zmaxiter, zthresh, lambda, ndet, apply_rec, precondition,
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
        result = solve_native_fgmres(storage, source, zmaxiter, zthresh, lambda, ndet, apply_rec, precondition,
                                     nclosed, nact, nvirt, *refs, project_all, &exact_result_img);
        if (!exact_result_img && last_native_in_ptr == result.get() && last_native_out_copy)
          exact_result_img = last_native_out_copy;
      }
    }

    if (z_bounded()) {
      if (!exact_result_img) exact_result_img = apply(result);
      auto residual = exact_result_img->copy();
      *residual += *source;
      double orb_error = 0.0, ci_error = 0.0;
      const double error = measure_native(*residual,orb_error,ci_error);
      if (mpi__->rank() == 0)
        std::printf("Z_TRUE_RESIDUAL threshold=%.16e orbital_rms=%.16e scaled_ci_rms=%.16e native=1\n",
                    zthresh,orb_error,ci_error);
      if (error > zthresh) throw runtime_error("native Z-CASSCF true residual exceeds tolerance");
    } else if (mpi__->size() == 1) {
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
      const Matrix g = zcore_ci_operator(*gzcore_occ, nclosed, nact, additional_den, *fci_, ref_->nstate());
      add_det_zcore_ci(*source->second(), g, *fci_);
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
  if (!zero_rhs && mpi__->size() == 1 && !z_bounded()) {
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
    if (mpi__->size() != 1 || z_bounded()) return;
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
  bool seq_converged = refine || zero_rhs || recycle_already_conv;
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
        geom_->df() && geom_->df()->block().size() == 1 &&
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
        cout << "    * CASOPT Z-FGMRES residual above tolerance (res=" << scientific << setprecision(3)
             << (orbital_rms + ci_rms) << " >= " << zthresh
             << "); switching to exact fallback solver" << defaultfloat << endl;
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
    } else {
      seq_converged = true;
      if (used_recycle)
        result->ax_plus_y(1.0, x0);
    }
  }
  // Bounded restarted K=1 FGMRES helper for sequential determinant fallback and defect polish.
  // Eliminates LinearRM's un-restarted kappa(A)^2 normal-equation stagnation and tildex(1e-8) drift.
  auto run_det_fgmres_single = [&](const shared_ptr<const ZVector>& rhs_vec,
                                   const shared_ptr<const ZVector>& init_x_vec,
                                   const shared_ptr<const ZVector>& init_def_vec,
                                   const double tol, const int max_steps,
                                   shared_ptr<ZVector>& sol_out,
                                   double& out_orb, double& out_ci,
                                   bool& out_conv) -> bool {
    const size_t orb_size = rhs_vec->first()->size();
    const size_t ci_size = rhs_vec->second()->size();
    const size_t imax = static_cast<size_t>(numeric_limits<int>::max());
    if (orb_size == 0 || orb_size > imax || ci_size > imax || orb_size > imax - ci_size)
      return false;
    const size_t n_dim = orb_size + ci_size;
    const double c_orb = 1.0 / std::sqrt(static_cast<double>(orb_size));
    const double c_ci = (ci_size > 0) ? (lambda / std::sqrt(static_cast<double>(ci_size))) : 0.0;

    solver.reset();
    if (z_bounded() && !native) {
      work.reset();
      work.reset(new xms_memory::Workspace(storage.fixed));
      work->materialized();
    }

    auto unpack_det_one = [&](const double* flat) -> shared_ptr<ZVector> {
      auto v = source->clone();
      unpack_zsub_part(flat, *v->first());
      unpack_zsub_part(flat + orb_size, *v->second());
      return v;
    };
    auto apply_one_det = [&](const vector<const double*>& z_cols, vector<vector<double>>& w_cols) {
      const size_t B = z_cols.size();
      w_cols.resize(B);
      for (size_t b = 0; b < B; ++b) {
        auto v = unpack_det_one(z_cols[b]);
        const auto t0 = ZKHContext::start(profile_kh);
        auto sig = form_z_sigma(v, fullb, detex, cinv, /*antisym*/true, lambda, response.get(), active_kh);
        if (profile_kh) kh.sigma += ZKHContext::seconds(t0);
        ++kh.iterations;
        sig->first()->antisymmetrize();
        purify(*sig->first(), nclosed, nact, nvirt);
        project_out(sig->second(), civector_);
        record_det(v, sig->copy());
        w_cols[b].resize(n_dim);
        pack_zsub_part(*sig->first(), w_cols[b].data());
        pack_zsub_part(*sig->second(), w_cols[b].data() + orb_size);
      }
    };
    auto precond_one_det = [&](double* col) {
      auto v = unpack_det_one(col);
      *v /= *denom;
      v->first()->antisymmetrize();
      purify(*v->first(), nclosed, nact, nvirt);
      project_out(v->second(), civector_);
      pack_zsub_part(*v->first(), col);
      pack_zsub_part(*v->second(), col + orb_size);
    };
    auto clean_one_det = [&](double* col) {
      auto v = unpack_det_one(col);
      v->first()->antisymmetrize();
      purify(*v->first(), nclosed, nact, nvirt);
      project_out(v->second(), civector_);
      pack_zsub_part(*v->first(), col);
      pack_zsub_part(*v->second(), col + orb_size);
    };

    vector<vector<double>> src_flat(1, vector<double>(n_dim, 0.0));
    vector<vector<double>> x0_flat(1, vector<double>(n_dim, 0.0));
    vector<vector<double>> def_flat(1, vector<double>(n_dim, 0.0));
    pack_zsub_part(*rhs_vec->first(), src_flat[0].data());
    pack_zsub_part(*rhs_vec->second(), src_flat[0].data() + orb_size);
    if (init_x_vec) {
      pack_zsub_part(*init_x_vec->first(), x0_flat[0].data());
      pack_zsub_part(*init_x_vec->second(), x0_flat[0].data() + orb_size);
    }
    pack_zsub_part(*init_def_vec->first(), def_flat[0].data());
    pack_zsub_part(*init_def_vec->second(), def_flat[0].data() + orb_size);

    vector<double> tols(1, tol);
    vector<int> maxits(1, max_steps);
    BlockFgmresResult bres = solve_block_fgmres_flat(
        storage, n_dim, orb_size, ci_size, c_orb, c_ci,
        src_flat, x0_flat, def_flat, tols, maxits,
        /*log_native_cycles=*/false,
        apply_one_det, precond_one_det, clean_one_det);
    sol_out = unpack_det_one(bres.sol_flat[0].data());
    out_orb = bres.orb_rms[0];
    out_ci = bres.ci_rms[0];
    out_conv = bres.converged[0];
    return true;
  };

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
      if (orbital_rms + ci_rms < stop_thresh) {
        seq_converged = true;
        break;
      }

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
        cout << "    * Z-CASSCF Det GCRO fallback to restarted FGMRES" << endl;
      if (!(zmaxiter >= 3 && run_det_fgmres_single(source, nullptr, source, zthresh, zmaxiter,
                                                   result, orbital_rms, ci_rms, seq_converged))) {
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
            if (orbital_rms + ci_rms < zthresh) {
              seq_converged = true;
              break;
            }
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
      }
    } else {
      result = solver->civec();
      if (rhs_scale != 1.0) result->scale(rhs_scale);
      if (used_recycle) result->ax_plus_y(1.0, x0);
    }
    const bool allow_unconv_seq = !z_bounded() && casopt::active_config().z_allow_unconverged;
    if (!seq_converged && !allow_unconv_seq && zmaxiter >= 3) {
      if (mpi__->rank() == 0)
        cout << "    * Z-CASSCF Det LinearRM residual above tolerance (res=" << scientific << setprecision(3)
             << (orbital_rms + ci_rms) << " >= " << zthresh
             << "); switching to restarted FGMRES" << defaultfloat << endl;
      shared_ptr<ZVector> cur_init = result;
      shared_ptr<ZVector> cur_def = source;
      if (cur_init) {
        auto cur_img = form_z_sigma(cur_init, fullb, detex, cinv, /*antisym*/true, lambda, response.get(), active_kh);
        ++kh.iterations;
        cur_img->first()->antisymmetrize();
        purify(*cur_img->first(), nclosed, nact, nvirt);
        project_out(cur_img->second(), civector_);
        *cur_img += *source;
        const double dn = cur_img->norm();
        const double sn = source->norm();
        if (std::isfinite(dn) && dn < sn) {
          cur_def = cur_img;
        } else {
          cur_init.reset();
        }
      }
      run_det_fgmres_single(source, cur_init, cur_def, zthresh, std::max(40, zmaxiter),
                            result, orbital_rms, ci_rms, seq_converged);
    }
  }
  if (profile_kh) kh.loop = ZKHContext::seconds(loop_start);
  profile_timer.tick_print("Z-CASSCF iterations");
  if (mpi__->rank()==0)
    std::printf("Z_STOP threshold=%.16e orbital_rms=%.16e scaled_ci_rms=%.16e iterations=%zu\n",
                zthresh,orbital_rms,ci_rms,kh.iterations);

  shared_ptr<const ZVector> exact_result_img;
  const bool need_verify = z_bounded() || (!refine && z_option("BAGEL_Z_VERIFY_RESIDUAL")) || used_recycle;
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
    const double verify_tol = zthresh;
    const bool allow_unconv_flag = !z_bounded() && casopt::active_config().z_allow_unconverged;

    // If recurrence or recycling drifted slightly above verify_tol, run restarted K=1 FGMRES defect-correction polish.
    if (!allow_unconv_flag && std::isfinite(orb) && std::isfinite(ci)
        && (orb + ci) > verify_tol && zmaxiter >= 3) {
      const double pol_target = std::min(0.25 * zthresh, 0.5 * verify_tol);
      const int pol_max = std::max(40, zmaxiter);
      shared_ptr<ZVector> dx;
      double pol_orb = 0.0, pol_ci = 0.0;
      bool pol_conv = false;
      if (run_det_fgmres_single(fresh, nullptr, fresh, pol_target, pol_max, dx, pol_orb, pol_ci, pol_conv) && dx) {
        result->ax_plus_y(1.0, dx);
        result->first()->antisymmetrize();
        purify(*result->first(), nclosed, nact, nvirt);
        project_out(result->second(), civector_);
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
  } else if (!casopt::active_config().z_allow_unconverged) {
    if (!seq_converged || !std::isfinite(orbital_rms) || !std::isfinite(ci_rms) ||
        (orbital_rms + ci_rms) > zthresh) {
      throw std::runtime_error("Z-CASSCF sequential solve failed to converge within tolerance");
    }
  }
  profile_timer.tick_print("Z-CASSCF true residual audit");

  // Record converged solution and Krylov pairs before scaling result->second() by 1/lambda
  if (!zero_rhs && mpi__->size() == 1 && !z_bounded()) {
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


vector<ZBatchResult> CPCASSCF::solve_batch(const vector<ZBatchTarget>& targets, const string& batch_mode) {
  const size_t total_K = targets.size();
  vector<ZBatchResult> final_outs(total_K);
  if (total_K == 0) return final_outs;

  struct ScopedGradSwap {
    shared_ptr<const PairFile<Matrix, Dvec>>& slot;
    shared_ptr<const PairFile<Matrix, Dvec>> prev;
    ScopedGradSwap(shared_ptr<const PairFile<Matrix, Dvec>>& s, const shared_ptr<const PairFile<Matrix, Dvec>>& cur)
        : slot(s), prev(s) { slot = cur; }
    ~ScopedGradSwap() { slot = prev; }
    ScopedGradSwap(const ScopedGradSwap&) = delete;
    ScopedGradSwap& operator=(const ScopedGradSwap&) = delete;
  };

  z_memory::Bytes parent_workspace = 0, prior_outputs = 0;
  auto run_seq_one = [&](const ZBatchTarget& t, const double use_thresh, const int use_maxiter,
                         const shared_ptr<CPCASSCFSharedContext>& use_ctx) -> ZBatchResult {
    z_memory::ScopedLimits nested(parent_workspace,parent_workspace ? 0 : prior_outputs);
    native_csf::TargetScope nat_scope(t.native_ctx);
    unique_ptr<::bagel::namd::ScopedTargetKey> namd_key;
    if (!t.namd_jobtitle.empty())
      namd_key.reset(new ::bagel::namd::ScopedTargetKey(t.namd_jobtitle, t.namd_istate, t.namd_jstate));
    ZBatchResult r;
    if (use_ctx.get() == shared_ctx_.get()) {
      ScopedGradSwap gswap(grad_, t.grad);
      tie(r.zmat, r.zvec, r.xmat, r.smallz) = solve(use_thresh, use_maxiter, t.additional_den, t.project_all);
    } else {
      CPCASSCF single(t.grad, civector_, halfj_, ref_, fci_native_, ncore_, imag_, coeff_, halfjj_, use_ctx);
      tie(r.zmat, r.zvec, r.xmat, r.smallz) = single.solve(use_thresh, use_maxiter, t.additional_den, t.project_all);
    }
    if (t.native_ctx) {
      r.zrdm1 = t.native_ctx->zrdm1;
      r.zrdm2 = t.native_ctx->zrdm2;
    }
    if (z_bounded() && !parent_workspace) {
      const auto elements = z_memory::sum({r.zmat ? r.zmat->size() : 0,
          r.zvec ? r.zvec->size() : 0, r.xmat ? r.xmat->size() : 0,
          r.smallz ? r.smallz->size() : 0, r.zrdm1 ? r.zrdm1->size() : 0,
          r.zrdm2 ? r.zrdm2->size() : 0});
      prior_outputs = z_memory::sum({prior_outputs,z_memory::product({8,elements})});
    }
    return r;
  };

  const bool check_mode = (batch_mode == "check");
  const bool allow_single_bounded = z_bounded() && !check_mode;
  const bool want_batch = (batch_mode != "off") && (mpi__->size() == 1) &&
      (total_K >= 2 || (allow_single_bounded && total_K == 1));
  const auto& casopt_cfg = casopt::active_config();

  if (!want_batch) {
    for (size_t k = 0; k < total_K; ++k)
      final_outs[k] = run_seq_one(targets[k], targets[k].thresh, targets[k].maxiter, shared_ctx_);
    if (check_mode && mpi__->rank() == 0)
      std::printf("Z_BATCH_CHECK targets=%zu skipped_single_target=1 pass=1\n", total_K);
    return final_outs;
  }

  // Group targets into homogeneous operator buckets (is_native, project_all, native_table_ptr)
  struct BucketKey {
    bool is_native;
    bool project_all;
    const void* table_ptr;
    BucketKey(bool n, bool p, const void* tp) : is_native(n), project_all(p), table_ptr(tp) {}
    bool operator==(const BucketKey& o) const {
      return is_native == o.is_native && project_all == o.project_all && table_ptr == o.table_ptr;
    }
  };
  vector<BucketKey> bucket_keys;
  vector<vector<size_t>> buckets;
  for (size_t k = 0; k < total_K; ++k) {
    const bool is_nat = (targets[k].native_ctx != nullptr);
    const void* tptr = is_nat ? static_cast<const void*>(targets[k].native_ctx->table.get()) : nullptr;
    BucketKey key(is_nat, targets[k].project_all, tptr);
    size_t bidx = bucket_keys.size();
    for (size_t i = 0; i < bucket_keys.size(); ++i) {
      if (bucket_keys[i] == key) { bidx = i; break; }
    }
    if (bidx == bucket_keys.size()) {
      bucket_keys.push_back(key);
      buckets.push_back(vector<size_t>());
    }
    buckets[bidx].push_back(k);
  }

  // Shared reference setup (done ONCE across all buckets/targets)
  const size_t nocca = ref_->nocc();
  const int nmobasis = coeff_->mdim();
  const int nclosed = ref_->nclosed();
  const int nact = ref_->nact();
  const int nvirt = ref_->nvirt();
  const MatView ocoeff = coeff_->slice(0, nocca);

  shared_ptr<const Determinants> detex;
  {
    lock_guard<mutex> lk(shared_ctx_->mu);
    if (!shared_ctx_->detex) {
      shared_ctx_->detex = nact ? make_shared<Determinants>(fci_->norb(), fci_->nelea(), fci_->neleb(), false, /*mute=*/true)
                                : make_shared<Determinants>();
    }
    detex = shared_ctx_->detex;
  }

  // Tile only within an existing operator/projection bucket. Keep original
  // indices for target-specific thresholds, history keys and final scatter.
  struct Tile {
    vector<size_t> indices;
    BucketKey key;
    z_memory::Plan storage;
    size_t length;
  };
  const bool is_panel_df = (dynamic_cast<const xms_memory::PanelDF*>(geom_->df().get()) != nullptr);
  vector<Tile> tiles;
  z_memory::Bytes fixed = 0;
  for (size_t i = 0; i < buckets.size(); ++i) {
    const auto& ids = buckets[i];
    const auto& key = bucket_keys[i];
    const bool det_auto_seq = !key.is_native && batch_mode == "auto" && detex && detex->size() > 4096;
    const bool det_legacy = !key.is_native && (det_auto_seq || z_option("BAGEL_Z_REFINE") ||
        (casopt_cfg.enabled && (!casopt_cfg.z_csf_table.empty() || casopt_cfg.z_preconditioner == "thc")));
    if ((!allow_single_bounded && ids.size() == 1) || det_legacy) {
      for (const size_t k : ids)
        final_outs[k] = run_seq_one(targets[k],targets[k].thresh,targets[k].maxiter,shared_ctx_);
      continue;
    }
    const auto& first = targets[ids.front()];
    if (key.is_native && !first.native_ctx->table)
      throw logic_error("native CSF batch response lacks a CSF table");
    const size_t ci = key.is_native ?
        z_memory::product({first.native_ctx->table->ncsf(),size_t(ref_->nstate())}) :
        first.grad->second()->size();
    auto problem = z_problem(coeff_->ndim(),nmobasis,geom_->naux(),nocca,nact,
                             ref_->nstate(),ci,total_K,ids.size(),false,key.is_native,is_panel_df);
    // When z_target_tile is not explicitly set, cap wide blocks so each FGMRES cycle
    // retains >= 16 Krylov steps per RHS (preventing 4-step restart stagnation on SA8).
    const auto& z_lim = z_memory::current_limits();
    const size_t auto_tile_cap = (z_lim.targets == z_memory::lp64)
        ? std::max<size_t>(1, static_cast<size_t>(std::min<z_memory::Bytes>(z_memory::max_block_columns, z_lim.columns)) / 16)
        : static_cast<size_t>(z_memory::lp64);
    for (size_t offset = 0; offset < ids.size(); ) {
      const size_t rem = ids.size() - offset;
      const size_t rem_groups = (rem + auto_tile_cap - 1) / auto_tile_cap;
      problem.rhs = (rem + rem_groups - 1) / rem_groups;
      const auto storage = z_select(problem);
      const auto begin = ids.begin() + offset;
      tiles.push_back({vector<size_t>(begin,begin+storage.rhs),key,storage,problem.length});
      fixed = std::max(fixed,storage.fixed);
      offset += storage.rhs;
    }
  }
  if (tiles.empty()) return final_outs;
  parent_workspace = fixed;
  xms_memory::Workspace batch_work(fixed);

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

  auto max_abs_mat = [](const shared_ptr<const Matrix>& a, const shared_ptr<const Matrix>& b) -> double {
    if (!a && !b) return 0.0;
    if (!a || !b || a->size() != b->size()) return 1.0e99;
    double mx = 0.0;
    for (size_t i = 0; i < a->size(); ++i)
      mx = std::max(mx, std::fabs(a->data()[i] - b->data()[i]));
    return mx;
  };
  auto max_abs_dvec = [](const shared_ptr<const Dvec>& a, const shared_ptr<const Dvec>& b) -> double {
    if (!a && !b) return 0.0;
    if (!a || !b || a->ij() != b->ij()) return 1.0e99;
    double mx = 0.0;
    for (size_t s = 0; s < a->ij(); ++s) {
      const auto da = a->data(s), db = b->data(s);
      if (da->size() != db->size()) return 1.0e99;
      for (size_t i = 0; i < da->size(); ++i)
        mx = std::max(mx, std::fabs(da->data()[i] - db->data()[i]));
    }
    return mx;
  };

  batch_work.materialized();
  for (const auto& tile : tiles) {
    const vector<size_t>& idxs = tile.indices;
    const size_t K = idxs.size();
    const bool is_native = tile.key.is_native;
    const bool project_all = tile.key.project_all;
    auto storage = tile.storage;
    z_report("block",storage,tile.length);
    storage.fixed = fixed;

    // Batched zcore + direct occupied-column gzcore_occ across all K targets in bucket
    vector<shared_ptr<Matrix>> zcores(K);
    vector<shared_ptr<const Matrix>> zcores_const(K);
    vector<shared_ptr<Matrix>> gzcore_occs(K), fock_zcores(K), gzcore_rdm1s(K);
    bool any_zcore = false;
    for (size_t k = 0; k < K; ++k) {
      const ZBatchTarget& tk = targets[idxs[k]];
      if (ncore_ || imag_ || tk.additional_den) {
        any_zcore = true;
        if (ncore_ < 0 || ncore_ > nclosed) throw logic_error("invalid frozen core size in Z response");
        auto zc_mat = make_shared<Matrix>(nmobasis, nmobasis);
        if (imag_) {
          for (int i = 0; i != nclosed; ++i) {
            for (int j = 0; j != nclosed; ++j) {
              // Frozen-frozen rotations preserve the doubly occupied projector.
              // Their antisymmetric derivative is zero. Dividing roundoff by a
              // small core gap would spuriously drive the physical response.
              if (i == j || (i < ncore_ && j < ncore_)) continue;
              const double fdiff = fock_->element(j, j) - fock_->element(i, i);
              zc_mat->element(j, i) = fabs(fdiff) < 1.0e-8 ? 0.0 : -0.5 * (tk.grad->first()->element(j, i) - tk.grad->first()->element(i, j)) / fdiff;
            }
          }
          for (int i = static_cast<int>(nocca); i != static_cast<int>(nocca) + nvirt; ++i) {
            for (int j = static_cast<int>(nocca); j != static_cast<int>(nocca) + nvirt; ++j) {
              if (i == j) continue;
              const double fdiff = fock_->element(j, j) - fock_->element(i, i);
              zc_mat->element(j, i) = fabs(fdiff) < 1.0e-8 ? 0.0 : -0.5 * (tk.grad->first()->element(j, i) - tk.grad->first()->element(i, j)) / fdiff;
            }
          }
        } else {
          for (int i = 0; i != ncore_; ++i)
            for (int j = ncore_; j != nclosed; ++j) {
              zc_mat->element(j, i) = -(tk.grad->first()->element(j, i) - tk.grad->first()->element(i, j)) / (fock_->element(j, j) - fock_->element(i, i));
              assert(abs(fock_->element(i, j)) < 1.0e-8);
            }
        }
        zc_mat->symmetrize();
        if (tk.additional_den)
          add_xms_density(*zc_mat, *tk.additional_den, nclosed, nact);
        zcores[k] = zc_mat;
        zcores_const[k] = zc_mat;
      }
    }
    if (any_zcore) {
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
      gzcore_occs = compute_gzcore_occ_batch(zcores_const, halfjj_use);
      for (size_t k = 0; k < K; ++k) {
        if (zcores[k]) {
          fock_zcores[k] = make_shared<Matrix>(*fock_ * *zcores[k]);
          gzcore_rdm1s[k] = make_shared<Matrix>(*gzcore_occs[k] * *rdm1_occ);
        }
      }
      if (mpi__->rank() == 0)
        cout << "    * Z response batched direct occupied-column build: " << K << " targets (" << nmobasis << " x " << nocca << ")" << endl;
    }

    auto add_zcore_orb_k = [&](const size_t k, Matrix& dst) {
      if (!zcores[k]) return;
      dst.ax_plus_y(2.0, *fock_zcores[k]);
      dst.add_block(2.0, 0, 0, nmobasis, nocca, *gzcore_rdm1s[k]);
    };

    vector<double> eff_tols(K, 0.0);
    vector<int> eff_maxiters(K, 100);
    for (size_t k = 0; k < K; ++k) {
      const ZBatchTarget& tk = targets[idxs[k]];
      const double chk_tol = is_native ? 1.0e-13 : 1.0e-12;
      const int chk_maxiter = is_native ? 300 : 250;
      eff_tols[k] = check_mode ? std::min(tk.thresh, chk_tol) : tk.thresh;
      eff_maxiters[k] = check_mode ? std::max(tk.maxiter, chk_maxiter) : tk.maxiter;
    }

    zprof().enabled = casopt_cfg.enabled && casopt_cfg.z_profile;
    if (zprof().enabled) zprof().reset();

    if (is_native) {
      native_csf::Context* ctx0 = targets[idxs[0]].native_ctx;
      if (!ctx0 || !ctx0->table) throw logic_error("native CSF batch response lacks a CSF table");
      const int states = ref_->nstate();
      vector<double> weights(static_cast<size_t>(states)), energies(static_cast<size_t>(states));
      for (int s = 0; s < states; ++s) {
        weights[static_cast<size_t>(s)] = fci_->weight(s);
        energies[static_cast<size_t>(s)] = fci_->energy(s) - geom_->nuclear_repulsion() - fci_->core_energy();
      }
      shared_ptr<const NativeZRefCache> native_cache;
      {
        lock_guard<mutex> lk(shared_ctx_->mu);
        if (shared_ctx_->native_ref_cache && shared_ctx_->native_ref_cache->table.get() == ctx0->table.get())
          native_cache = shared_ctx_->native_ref_cache;
      }
      if (!native_cache) {
        auto built = make_shared<NativeZRefCache>();
        built->table = ctx0->table;
        built->op = csf_sigma::cached_operator(ctx0->table);
        built->refs = ctx0->reference(*civector_);
        const int rows = static_cast<int>(ctx0->table->ncsf());
        built->reference.resize(static_cast<size_t>(states));
        built->pairs.resize(static_cast<size_t>(states));
        for (int s = 0; s < states; ++s) {
          const double* c = built->refs->element_ptr(0, s);
          built->reference[static_cast<size_t>(s)].assign(c, c + rows);
          built->op->prepare(built->reference[static_cast<size_t>(s)], built->pairs[static_cast<size_t>(s)]);
        }
        built->hdiag = native_csf::hamiltonian_diagonal(*ctx0->table, *fci_->jop());
        native_cache = built;
        lock_guard<mutex> lk(shared_ctx_->mu);
        shared_ctx_->native_ref_cache = native_cache;
      }
      const auto& refs = native_cache->refs;
      NativeZAction action(native_cache, weights);

      const size_t orb_size = static_cast<size_t>(nmobasis) * static_cast<size_t>(nmobasis);
      const size_t csf_rows = ctx0->table->ncsf();
      const size_t ci_size = csf_rows * static_cast<size_t>(states);
      const size_t n_dim = orb_size + ci_size;
      const size_t ndet = ctx0->table->ndet();
      const double lambda = std::max(std::sqrt(static_cast<double>(ndet) * static_cast<double>(states) / static_cast<double>(orb_size)), 1.0);
      const double c_orb = 1.0 / std::sqrt(static_cast<double>(orb_size));
      const double c_ci = lambda / std::sqrt(static_cast<double>(ndet) * static_cast<double>(states));

      auto ci_denom = make_shared<Matrix>(static_cast<int>(native_cache->hdiag.size()), states, true);
      for (int s = 0; s < states; ++s) {
        double* column = ci_denom->element_ptr(0, s);
        for (size_t i = 0; i < native_cache->hdiag.size(); ++i) {
          const double d = native_cache->hdiag[i] - energies[static_cast<size_t>(s)];
          column[i] = std::copysign(std::max(std::abs(d), 1.0e-8), d) / (lambda * lambda);
        }
      }

      vector<shared_ptr<native_csf::Vector>> sources(K);
      vector<vector<double>> sources_flat(K, vector<double>(n_dim, 0.0));
      for (size_t k = 0; k < K; ++k) {
        const ZBatchTarget& tk = targets[idxs[k]];
        if (!tk.native_ctx || !tk.native_ctx->source)
          throw logic_error("native CSF batch response lacks a CI source");
        auto ci = tk.native_ctx->source->copy();
        auto orb = tk.grad->first()->copy();
        for (int s = 0; s < states; ++s)
          dscal_(ci->ndim(), 1.0 / weights[static_cast<size_t>(s)], ci->element_ptr(0, s), 1);
        if (zcores[k]) {
          add_zcore_orb_k(k, *orb);
          const Matrix g = zcore_ci_operator(*gzcore_occs[k], nclosed, nact, tk.additional_den, *fci_, ref_->nstate());
            action.add_zcore_ci(*ci, g);
        }
        orb->antisymmetrize();
        purify_orb_mat(*orb, nclosed, nact, nvirt);
        project_native_ci_fast(*ci, *refs, project_all);
        ci->scale(1.0 / lambda);
        sources[k] = make_shared<native_csf::Vector>(orb, ci);
        pack_zsub_part(*orb, sources_flat[k].data());
        pack_zsub_part(*ci, sources_flat[k].data() + orb_size);
      }

      if (mpi__->rank() == 0) {
        std::printf("Z_NATIVE_BASIS rows=%zu determinant_rows=%zu states=%d\n", csf_rows, ndet, states);
        cout << "    * Z-CASSCF Block-FGMRES (native CSF): solving " << K << " targets simultaneously" << endl;
      }

      auto unpack_native = [&](const double* flat) -> shared_ptr<native_csf::Vector> {
        auto o = make_shared<Matrix>(nmobasis, nmobasis);
        auto c = make_shared<Matrix>(static_cast<int>(csf_rows), states, true);
        unpack_zsub_part(flat, *o);
        unpack_zsub_part(flat + orb_size, *c);
        return make_shared<native_csf::Vector>(o, c);
      };

      auto apply_batch_native = [&](const vector<const double*>& z_cols, vector<vector<double>>& w_cols) {
        const size_t B = z_cols.size();
        const bool prof = zprof().enabled;
        const double t0 = prof ? znow() : 0.0;
        vector<shared_ptr<const native_csf::Vector>> trials(B);
        for (size_t b = 0; b < B; ++b) trials[b] = unpack_native(z_cols[b]);
        vector<shared_ptr<native_csf::Vector>> sigs = form_native_z_sigma_batch(trials, fullb, cinv, true, lambda, action);
        w_cols.resize(B);
        for (size_t b = 0; b < B; ++b) {
          sigs[b]->first()->antisymmetrize();
          purify_orb_mat(*sigs[b]->first(), nclosed, nact, nvirt);
          project_native_ci_fast(*sigs[b]->second(), *refs, project_all);
          w_cols[b].resize(n_dim);
          pack_zsub_part(*sigs[b]->first(), w_cols[b].data());
          pack_zsub_part(*sigs[b]->second(), w_cols[b].data() + orb_size);
        }
        if (prof) { zprof().calls += B; zprof().apply_total += znow() - t0; }
      };

      auto precond_one_native = [&](double* col) {
        auto v = unpack_native(col);
        precondition_native_fast(*v, *orb_denom_const, *ci_denom, *refs, project_all);
        v->first()->antisymmetrize();
        purify_orb_mat(*v->first(), nclosed, nact, nvirt);
        pack_zsub_part(*v->first(), col);
        pack_zsub_part(*v->second(), col + orb_size);
      };

      auto clean_sol_native = [&](double* col) {
        auto v = unpack_native(col);
        v->first()->antisymmetrize();
        purify_orb_mat(*v->first(), nclosed, nact, nvirt);
        project_native_ci_fast(*v->second(), *refs, project_all);
        pack_zsub_part(*v->first(), col);
        pack_zsub_part(*v->second(), col + orb_size);
      };

      // Optional per-target NAMD warm-start (exact residual gate per target)
      vector<vector<double>> init_x_flat(K, vector<double>(n_dim, 0.0));
      vector<vector<double>> init_def_flat = sources_flat;
      if (!check_mode) {
        if (auto* namd_ctx = ::bagel::namd::active_context()) {
          auto apply_single_ws = [&](const shared_ptr<native_csf::Vector>& v) {
            auto sig = form_native_z_sigma(v, fullb, cinv, true, lambda, action);
            sig->first()->antisymmetrize();
            purify_orb_mat(*sig->first(), nclosed, nact, nvirt);
            project_native_ci_fast(*sig->second(), *refs, project_all);
            return sig;
          };
          auto proj_ci = [](Matrix& c, const Matrix& r, const bool pa) {
            project_native_ci_fast(c, r, pa);
          };
          for (size_t k = 0; k < K; ++k) {
            const ZBatchTarget& tk = targets[idxs[k]];
            if (tk.namd_jobtitle.empty()) continue;
            ::bagel::namd::ScopedTargetKey namd_key(tk.namd_jobtitle, tk.namd_istate, tk.namd_jstate);
            shared_ptr<native_csf::Vector> z_init, r_init;
            if (namd_ctx->try_warmstart_z_native(
                    geom_, coeff_, civector_, ctx0->table, *refs,
                    nclosed, nact, nvirt, lambda, project_all,
                    *sources[k], apply_single_ws, proj_ci, z_init, r_init)) {
              pack_zsub_part(*z_init->first(), init_x_flat[k].data());
              pack_zsub_part(*z_init->second(), init_x_flat[k].data() + orb_size);
              pack_zsub_part(*r_init->first(), init_def_flat[k].data());
              pack_zsub_part(*r_init->second(), init_def_flat[k].data() + orb_size);
            }
          }
        }
      }

      // Direct operator parity audit in "check" mode against uncached orbital + unfused CSR
      double op_max_diff = 0.0;
      if (check_mode) {
        vector<vector<double>> z_test(K);
        vector<const double*> z_ptrs(K);
        for (size_t k = 0; k < K; ++k) {
          z_test[k] = sources_flat[k];
          precond_one_native(z_test[k].data());
          const double zn = std::sqrt(std::max(0.0, ddot_(static_cast<int>(n_dim), z_test[k].data(), 1, z_test[k].data(), 1)));
          if (zn > 1.0e-30) dscal_(static_cast<int>(n_dim), 1.0 / zn, z_test[k].data(), 1);
          z_ptrs[k] = z_test[k].data();
        }
        vector<vector<double>> w_bat;
        apply_batch_native(z_ptrs, w_bat);
        action.set_force_unfused(true);
        {
          ScopedMemberZOrbCache uncached_scope(active_zorb_cache_, active_zorb_work_, nullptr, nullptr);
          for (size_t k = 0; k < K; ++k) {
            auto v = unpack_native(z_ptrs[k]);
            auto s_ref = form_native_z_sigma(v, fullb, cinv, true, lambda, action);
            s_ref->first()->antisymmetrize();
            purify_orb_mat(*s_ref->first(), nclosed, nact, nvirt);
            project_native_ci_fast(*s_ref->second(), *refs, project_all);
            vector<double> w_ref(n_dim);
            pack_zsub_part(*s_ref->first(), w_ref.data());
            pack_zsub_part(*s_ref->second(), w_ref.data() + orb_size);
            for (size_t i = 0; i < n_dim; ++i)
              op_max_diff = std::max(op_max_diff, std::fabs(w_bat[k][i] - w_ref[i]));
          }
        }
        action.set_force_unfused(false);
      }

      const double tsolve0 = zprof().enabled ? znow() : 0.0;
      BlockFgmresResult bres = solve_block_fgmres_flat(
          storage, n_dim, orb_size, ci_size, c_orb, c_ci,
          sources_flat, init_x_flat, init_def_flat, eff_tols, eff_maxiters,
          /*log_native_cycles=*/true,
          apply_batch_native, precond_one_native, clean_sol_native, project_all ? refs.get() : nullptr);
      if (zprof().enabled) { zprof().solve_total += znow() - tsolve0; zprof().report(); }

      vector<shared_ptr<const native_csf::Vector>> sols_scaled(K);
      vector<pair<shared_ptr<const native_csf::Vector>, shared_ptr<const native_csf::Vector>>> absorb_list;
      for (size_t k = 0; k < K; ++k) {
        const ZBatchTarget& tk = targets[idxs[k]];
        std::printf("Z_NATIVE_RESIDUAL threshold=%.16e orbital_rms=%.16e scaled_ci_rms=%.16e iterations=%d audits=%d audit_seconds=%.6f converged=%d\n",
                    eff_tols[k], bres.orb_rms[k], bres.ci_rms[k], bres.steps[k], bres.cycles[k],
                    bres.audit_seconds[k], int(bres.converged[k]));
        if (!bres.converged[k])
          throw runtime_error("native CSF Block-FGMRES response exceeded the Hessian action budget");
        if (z_bounded() && mpi__->rank() == 0)
          std::printf("Z_TRUE_RESIDUAL threshold=%.16e orbital_rms=%.16e scaled_ci_rms=%.16e native=1 target=%zu\n",
                      eff_tols[k],bres.orb_rms[k],bres.ci_rms[k],idxs[k]);

        auto sol_k = unpack_native(bres.sol_flat[k].data());
        auto img_k = unpack_native(bres.exact_img_flat[k].data());
        if (!z_bounded()) absorb_list.emplace_back(sol_k->copy(), img_k);

        if (tk.native_ctx->audit) {
          ScopedMemberZOrbCache exact_audit_scope(active_zorb_cache_, active_zorb_work_, nullptr, nullptr);
          auto expanded = make_shared<Dvec>(detex, states);
          auto rhs_det = make_shared<Dvec>(detex, states);
          for (int s = 0; s < states; ++s) {
            ctx0->table->expand(sol_k->second()->element_ptr(0, s), expanded->data(s)->data());
            ctx0->table->expand(sources[k]->second()->element_ptr(0, s), rhs_det->data(s)->data());
          }
          auto check = form_z_sigma(make_shared<PairFile<Matrix, Dvec>>(sol_k->first(), expanded),
                                    fullb, detex, cinv, true, lambda, nullptr, nullptr);
          check->first()->antisymmetrize();
          purify_orb_mat(*check->first(), nclosed, nact, nvirt);
          if (project_all) check->second()->project_out_all(civector_);
          else check->second()->project_out(civector_);
          *check->first() += *sources[k]->first();
          *check->second() += *rhs_det;
          std::printf("Z_NATIVE_DETERMINANT_AUDIT threshold=%.16e orbital_rms=%.16e scaled_ci_rms=%.16e\n",
                      eff_tols[k], check->first()->rms(), lambda * check->second()->rms());
        }

        sol_k->second()->scale(1.0 / lambda);
        if (!check_mode && !tk.namd_jobtitle.empty()) {
          if (auto* namd_ctx = ::bagel::namd::active_context()) {
            ::bagel::namd::ScopedTargetKey namd_key(tk.namd_jobtitle, tk.namd_istate, tk.namd_jstate);
            namd_ctx->record_z_converged_native(geom_, coeff_, detex, ctx0->table, sol_k->first(), sol_k->second(), nclosed, nact, nvirt);
          }
        }
        sols_scaled[k] = sol_k;
      }

      // Batched final xmat build (antisym=false, lambda=1.0)
      vector<shared_ptr<native_csf::Vector>> x_sigs = form_native_z_sigma_batch(sols_scaled, fullb, cinv, false, 1.0, action);
      for (size_t k = 0; k < K; ++k) {
        const size_t orig = idxs[k];
        const ZBatchTarget& tk = targets[orig];
        shared_ptr<Matrix> xmat = x_sigs[k]->first();
        *xmat += *tk.grad->first();
        add_zcore_orb_k(k, *xmat);
        xmat->symmetrize();
        xmat->scale(0.5);
        shared_ptr<RDM<1>> zr1;
        shared_ptr<RDM<2>> zr2;
        tie(zr1, zr2) = action.final_rdms(*sols_scaled[k]->second());
        tk.native_ctx->zrdm1 = zr1;
        tk.native_ctx->zrdm2 = zr2;
        ZBatchResult r;
        r.zmat = sols_scaled[k]->first();
        r.xmat = xmat;
        r.smallz = zcores[k];
        r.zrdm1 = zr1;
        r.zrdm2 = zr2;
        final_outs[orig] = std::move(r);
      }

      // Absorb converged solutions into recycled subspace for any subsequent batch
      if (!z_bounded()) {
        const size_t orb_free_dof = static_cast<size_t>(nclosed) * static_cast<size_t>(nact)
                                  + static_cast<size_t>(nclosed) * static_cast<size_t>(nvirt)
                                  + static_cast<size_t>(nact) * static_cast<size_t>(nvirt);
        const size_t ci_free_dof = static_cast<size_t>(states)
                                 * (csf_rows > static_cast<size_t>(states) ? csf_rows - static_cast<size_t>(states) : 0);
        lock_guard<mutex> lk(shared_ctx_->mu);
        if (!shared_ctx_->recycle_native.matches(project_all, lambda, orb_size, ci_size, ctx0->table.get()))
          shared_ctx_->recycle_native.reset(project_all, lambda, orb_size, ci_size, ctx0->table.get(), orb_free_dof + ci_free_dof);
        shared_ctx_->recycle_native.absorb_pairs(nullptr, nullptr, absorb_list);
      }

      if (check_mode) {
        double max_dz = 0.0, max_dx = 0.0, max_drdm = 0.0, max_dsm = 0.0;
        auto fresh_ctx = CPCASSCF::create_shared_context();
        for (size_t k = 0; k < K; ++k) {
          const size_t orig = idxs[k];
          const ZBatchTarget& tk = targets[orig];
          auto saved_r1 = tk.native_ctx->zrdm1;
          auto saved_r2 = tk.native_ctx->zrdm2;
          ZBatchResult seq_r = run_seq_one(tk, eff_tols[k], eff_maxiters[k], fresh_ctx);
          tk.native_ctx->zrdm1 = saved_r1;
          tk.native_ctx->zrdm2 = saved_r2;
          max_dz = std::max(max_dz, max_abs_mat(final_outs[orig].zmat, seq_r.zmat));
          max_dx = std::max(max_dx, max_abs_mat(final_outs[orig].xmat, seq_r.xmat));
          max_dsm = std::max(max_dsm, max_abs_mat(final_outs[orig].smallz, seq_r.smallz));
          if (final_outs[orig].zrdm1 && seq_r.zrdm1) {
            for (size_t i = 0; i < final_outs[orig].zrdm1->size(); ++i)
              max_drdm = std::max(max_drdm, std::fabs(final_outs[orig].zrdm1->data()[i] - seq_r.zrdm1->data()[i]));
          }
          if (final_outs[orig].zrdm2 && seq_r.zrdm2) {
            for (size_t i = 0; i < final_outs[orig].zrdm2->size(); ++i)
              max_drdm = std::max(max_drdm, std::fabs(final_outs[orig].zrdm2->data()[i] - seq_r.zrdm2->data()[i]));
          }
        }
        const bool pass = (op_max_diff < 1.0e-11) &&
                          (std::max(max_dz, std::max(max_dx, std::max(max_drdm, max_dsm))) < 1.0e-9);
        if (mpi__->rank() == 0) {
          std::printf("Z_BATCH_CHECK mode=native targets=%zu op_max_diff=%.3e sol_max_dz=%.3e sol_max_dx=%.3e sol_max_dci=%.3e sol_max_dsmallz=%.3e pass=%d\n",
                      K, op_max_diff, max_dz, max_dx, max_drdm, max_dsm, int(pass));
          std::fflush(stdout);
        }
        if (!pass)
          throw runtime_error("Z_BATCH_CHECK (native CSF) failed exact parity vs sequential solve");
      }
    } else {
      // Determinant multi-RHS Block-FGMRES path
      using ZVector = PairFile<Matrix, Dvec>;
      auto project_out = [&project_all](shared_ptr<Dvec> a, shared_ptr<const Dvec> b) {
        if (project_all) a->project_out_all(b);
        else a->project_out(b);
      };

      if (!ci_denom_unscaled) {
        shared_ptr<Dvec> d1;
        if (nact) {
          d1 = make_shared<Dvec>(fci_->denom(), ref_->nstate());
          const double core_energy = geom_->nuclear_repulsion() + fci_->core_energy();
          for (int i = 0; i != ref_->nstate(); ++i)
            *d1->data(i) -= fci_->energy(i) - core_energy;
        } else {
          d1 = make_shared<Dvec>(detex, ref_->nstate());
          d1->data(0)->element(0, 0) = 1.0e10;
        }
        ci_denom_unscaled = d1;
        lock_guard<mutex> lk(shared_ctx_->mu);
        shared_ctx_->ci_denom_unscaled = ci_denom_unscaled;
      }
      auto denom = make_shared<PairFile<Matrix, Dvec>>(orb_denom_const->copy(), ci_denom_unscaled->copy());

      const size_t orb_size = static_cast<size_t>(nmobasis) * static_cast<size_t>(nmobasis);
      const size_t ci_size = targets[idxs[0]].grad->second()->size();
      const size_t n_dim = orb_size + ci_size;
      const double lambda = std::max(std::sqrt(static_cast<double>(ci_size) / static_cast<double>(orb_size)), 1.0);
      denom->second()->scale(1.0 / (lambda * lambda));
      const double c_orb = 1.0 / std::sqrt(static_cast<double>(orb_size));
      const double c_ci = (ci_size > 0) ? (lambda / std::sqrt(static_cast<double>(ci_size))) : 0.0;

      vector<shared_ptr<ZVector>> sources(K);
      vector<vector<double>> sources_flat(K, vector<double>(n_dim, 0.0));
      for (size_t k = 0; k < K; ++k) {
        const ZBatchTarget& tk = targets[idxs[k]];
        auto src = make_shared<ZVector>(*tk.grad);
        if (src->second()->ij() > 1) {
          for (size_t ij = 0; ij < src->second()->ij(); ++ij)
            src->second()->data(ij)->scale(1.0 / fci_->weight(static_cast<int>(ij)));
        }
        if (zcores[k]) {
          add_zcore_orb_k(k, *src->first());
          if (nact) {
            const Matrix g = zcore_ci_operator(*gzcore_occs[k], nclosed, nact, tk.additional_den, *fci_, ref_->nstate());
            add_det_zcore_ci(*src->second(), g, *fci_);
          }
        }
        src->first()->antisymmetrize();
        purify_orb_mat(*src->first(), nclosed, nact, nvirt);
        project_out(src->second(), civector_);
        src->second()->scale(1.0 / lambda);
        sources[k] = src;
        pack_zsub_part(*src->first(), sources_flat[k].data());
        pack_zsub_part(*src->second(), sources_flat[k].data() + orb_size);
      }

      const bool profile_kh = z_option("BAGEL_Z_PROFILE");
      ZKHContext kh(profile_kh);
      shared_ptr<const ZResponseDensity> response;
      if (z_option("BAGEL_Z_RESPONSE_CACHE") && nact && detex->size() <= static_cast<size_t>(numeric_limits<int>::max())) {
        {
          lock_guard<mutex> lk(shared_ctx_->mu);
          response = shared_ctx_->det_response_cache;
        }
        if (!response) {
          vector<double> weights(static_cast<size_t>(ref_->nstate()));
          for (int i = 0; i < ref_->nstate(); ++i) weights[static_cast<size_t>(i)] = fci_->weight(i);
          response = make_shared<ZResponseDensity>(civector_, detex, weights);
          lock_guard<mutex> lk(shared_ctx_->mu);
          shared_ctx_->det_response_cache = response;
        }
      }
      const bool cache_kh = z_option("BAGEL_Z_KH_CACHE") && nact && z_reference_plan::cache_fixed_ci;
      const string& tr_cfg = casopt_cfg.z_trial_reuse;
      kh.mode = casopt_cfg.enabled ? ((tr_cfg == "on") ? "1" : (tr_cfg == "off" ? "0" : "auto")) : "0";
      if (kh.mode != "0") {
        kh.budget = trial_workspace_budget();
        const auto det = sources[0]->second()->det();
        if (!response) kh.reason = "no_ordered_producer";
        else if (!response->supports_trial_sigma(*sources[0]->second())) kh.reason = "determinant_layout";
        else {
          const size_t n = det->norb(), nd = det->size(), states = sources[0]->second()->ij();
          kh.workspace = z_trial_plan::workspace_bytes(n, nd, states);
          if (!z_trial_plan::eligible(n, nd, states, mpi__->size(), kh.budget)) kh.reason = "workspace";
          else {
            for (size_t ip = 0; ip < n * (n + 1) / 2; ++ip)
              kh.links += det->phia(ip).size() * det->lenb() + det->phib(ip).size() * det->lena();
            kh.use_shared = kh.mode == "1" || z_trial_plan::select(n, nd, states, mpi__->size(), kh.budget, kh.links);
            kh.reason = kh.use_shared ? "project" : "cost";
          }
        }
      }
      ZKHContext* active_kh = (profile_kh || cache_kh || kh.mode != "0") ? &kh : nullptr;
      if (cache_kh) {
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
        }
      }

      if (mpi__->rank() == 0) {
        cout << "  === CASSCF Z-vector iteration (Block-FGMRES, " << K << " targets) ===" << endl << endl;
      }

      auto unpack_det = [&](const double* flat) -> shared_ptr<ZVector> {
        auto v = sources[0]->clone();
        unpack_zsub_part(flat, *v->first());
        unpack_zsub_part(flat + orb_size, *v->second());
        return v;
      };

      auto apply_batch_det = [&](const vector<const double*>& z_cols, vector<vector<double>>& w_cols) {
        const size_t B = z_cols.size();
        const auto t0 = ZKHContext::start(profile_kh);
        vector<shared_ptr<const ZVector>> trials(B);
        for (size_t b = 0; b < B; ++b) trials[b] = unpack_det(z_cols[b]);
        vector<shared_ptr<ZVector>> sigs = form_z_sigma_batch(trials, fullb, detex, cinv, true, lambda, response.get(), active_kh);
        if (profile_kh) kh.sigma += ZKHContext::seconds(t0);
        kh.iterations += B;
        w_cols.resize(B);
        for (size_t b = 0; b < B; ++b) {
          sigs[b]->first()->antisymmetrize();
          purify_orb_mat(*sigs[b]->first(), nclosed, nact, nvirt);
          project_out(sigs[b]->second(), civector_);
          w_cols[b].resize(n_dim);
          pack_zsub_part(*sigs[b]->first(), w_cols[b].data());
          pack_zsub_part(*sigs[b]->second(), w_cols[b].data() + orb_size);
        }
      };

      auto precond_one_det = [&](double* col) {
        auto v = unpack_det(col);
        *v /= *denom;
        v->first()->antisymmetrize();
        purify_orb_mat(*v->first(), nclosed, nact, nvirt);
        project_out(v->second(), civector_);
        pack_zsub_part(*v->first(), col);
        pack_zsub_part(*v->second(), col + orb_size);
      };

      auto clean_sol_det = [&](double* col) {
        auto v = unpack_det(col);
        v->first()->antisymmetrize();
        purify_orb_mat(*v->first(), nclosed, nact, nvirt);
        project_out(v->second(), civector_);
        pack_zsub_part(*v->first(), col);
        pack_zsub_part(*v->second(), col + orb_size);
      };

      vector<vector<double>> init_x_flat(K, vector<double>(n_dim, 0.0));
      vector<vector<double>> init_def_flat = sources_flat;
      if (!check_mode) {
        if (auto* namd_ctx = ::bagel::namd::active_context()) {
          auto apply_det_ws = [&](const shared_ptr<ZVector>& v) {
            auto sig = form_z_sigma(v, fullb, detex, cinv, true, lambda, response.get(), active_kh);
            sig->first()->antisymmetrize();
            purify_orb_mat(*sig->first(), nclosed, nact, nvirt);
            project_out(sig->second(), civector_);
            return sig;
          };
          for (size_t k = 0; k < K; ++k) {
            const ZBatchTarget& tk = targets[idxs[k]];
            if (tk.namd_jobtitle.empty()) continue;
            ::bagel::namd::ScopedTargetKey namd_key(tk.namd_jobtitle, tk.namd_istate, tk.namd_jstate);
            shared_ptr<ZVector> z_init, r_init;
            if (namd_ctx->try_warmstart_z_det(
                    geom_, coeff_, civector_, nclosed, nact, nvirt, lambda,
                    *sources[k], apply_det_ws, project_out, z_init, r_init)) {
              pack_zsub_part(*z_init->first(), init_x_flat[k].data());
              pack_zsub_part(*z_init->second(), init_x_flat[k].data() + orb_size);
              pack_zsub_part(*r_init->first(), init_def_flat[k].data());
              pack_zsub_part(*r_init->second(), init_def_flat[k].data() + orb_size);
            }
          }
        }
      }

      double op_max_diff = 0.0;
      if (check_mode) {
        vector<vector<double>> z_test(K);
        vector<const double*> z_ptrs(K);
        for (size_t k = 0; k < K; ++k) {
          z_test[k] = sources_flat[k];
          precond_one_det(z_test[k].data());
          const double zn = std::sqrt(std::max(0.0, ddot_(static_cast<int>(n_dim), z_test[k].data(), 1, z_test[k].data(), 1)));
          if (zn > 1.0e-30) dscal_(static_cast<int>(n_dim), 1.0 / zn, z_test[k].data(), 1);
          z_ptrs[k] = z_test[k].data();
        }
        vector<vector<double>> w_bat;
        apply_batch_det(z_ptrs, w_bat);
        {
          ScopedMemberZOrbCache uncached_scope(active_zorb_cache_, active_zorb_work_, nullptr, nullptr);
          for (size_t k = 0; k < K; ++k) {
            auto v = unpack_det(z_ptrs[k]);
            auto s_ref = form_z_sigma(v, fullb, detex, cinv, true, lambda, nullptr, nullptr);
            s_ref->first()->antisymmetrize();
            purify_orb_mat(*s_ref->first(), nclosed, nact, nvirt);
            project_out(s_ref->second(), civector_);
            vector<double> w_ref(n_dim);
            pack_zsub_part(*s_ref->first(), w_ref.data());
            pack_zsub_part(*s_ref->second(), w_ref.data() + orb_size);
            for (size_t i = 0; i < n_dim; ++i)
              op_max_diff = std::max(op_max_diff, std::fabs(w_bat[k][i] - w_ref[i]));
          }
        }
      }

      BlockFgmresResult bres = solve_block_fgmres_flat(
          storage, n_dim, orb_size, ci_size, c_orb, c_ci,
          sources_flat, init_x_flat, init_def_flat, eff_tols, eff_maxiters,
          /*log_native_cycles=*/false,
          apply_batch_det, precond_one_det, clean_sol_det);

      vector<shared_ptr<ZVector>> sols(K);
      vector<shared_ptr<const ZVector>> exact_imgs(K);
      const bool need_verify = z_bounded() || z_option("BAGEL_Z_VERIFY_RESIDUAL") || check_mode;
      const bool allow_unconv_flag = !z_bounded() && casopt_cfg.z_allow_unconverged;

      auto eval_exact_true_det = [&](const shared_ptr<const ZVector>& vec) {
        ScopedMemberZOrbCache exact_audit_scope(active_zorb_cache_, active_zorb_work_, nullptr, nullptr);
        ScopedZThcTerm1 exact_thc_audit_scope(nullptr);
        auto img = form_z_sigma(vec, fullb, detex, cinv, true, lambda, nullptr, nullptr);
        img->first()->antisymmetrize();
        purify_orb_mat(*img->first(), nclosed, nact, nvirt);
        project_out(img->second(), civector_);
        return img;
      };

      for (size_t k = 0; k < K; ++k) {
        if (mpi__->rank() == 0)
          std::printf("Z_STOP threshold=%.16e orbital_rms=%.16e scaled_ci_rms=%.16e iterations=%d\n",
                      eff_tols[k], bres.orb_rms[k], bres.ci_rms[k], bres.steps[k]);
        if (!allow_unconv_flag && !need_verify && !bres.converged[k])
          throw runtime_error("determinant Block-FGMRES Z-CASSCF did not converge");
        sols[k] = unpack_det(bres.sol_flat[k].data());
        exact_imgs[k] = unpack_det(bres.exact_img_flat[k].data());

        if (need_verify) {
          const double verify_tol = eff_tols[k];
          const bool trust_batch_audit = !check_mode && !active_zthc_term1() && bres.converged[k] &&
              std::isfinite(bres.orb_rms[k]) && std::isfinite(bres.ci_rms[k]) &&
              (bres.orb_rms[k] + bres.ci_rms[k]) <= verify_tol;
          if (trust_batch_audit) {
            if (mpi__->rank() == 0)
              std::printf("Z_TRUE_RESIDUAL threshold=%.16e orbital_rms=%.16e scaled_ci_rms=%.16e "
                          "iteration_sum=%.16e seconds=%.6f\n",
                          eff_tols[k], bres.orb_rms[k], bres.ci_rms[k], bres.orb_rms[k] + bres.ci_rms[k],
                          bres.audit_seconds[k]);
          } else {
            const auto t0 = chrono::steady_clock::now();
            auto fresh_img = eval_exact_true_det(sols[k]);
            auto fresh = fresh_img->copy();
            *fresh += *sources[k];
            double orb = fresh->first()->rms(), ci = fresh->second()->rms() * lambda;
            if (!allow_unconv_flag && std::isfinite(orb) && std::isfinite(ci) && (orb + ci) > verify_tol && eff_maxiters[k] >= 3) {
              // Exact defect-correction polish for target k
              vector<vector<double>> pol_src(1, vector<double>(n_dim, 0.0));
              vector<vector<double>> pol_x0(1, vector<double>(n_dim, 0.0));
              pack_zsub_part(*fresh->first(), pol_src[0].data());
              pack_zsub_part(*fresh->second(), pol_src[0].data() + orb_size);
              vector<double> pol_tols(1, 0.25 * verify_tol);
              vector<int> pol_max(1, std::max(40, eff_maxiters[k]));
              BlockFgmresResult pres = solve_block_fgmres_flat(
                  storage, n_dim, orb_size, ci_size, c_orb, c_ci,
                  pol_src, pol_x0, pol_src, pol_tols, pol_max, false,
                  apply_batch_det, precond_one_det, clean_sol_det);
              auto dx = unpack_det(pres.sol_flat[0].data());
              *sols[k] += *dx;
              fresh_img = eval_exact_true_det(sols[k]);
              fresh = fresh_img->copy();
              *fresh += *sources[k];
              orb = fresh->first()->rms();
              ci = fresh->second()->rms() * lambda;
            }
            exact_imgs[k] = fresh_img;
            if (mpi__->rank() == 0)
              std::printf("Z_TRUE_RESIDUAL threshold=%.16e orbital_rms=%.16e scaled_ci_rms=%.16e "
                          "iteration_sum=%.16e seconds=%.6f\n",
                          eff_tols[k], orb, ci, bres.orb_rms[k] + bres.ci_rms[k],
                          chrono::duration<double>(chrono::steady_clock::now() - t0).count());
            if (!allow_unconv_flag && (!std::isfinite(orb) || !std::isfinite(ci) || (orb + ci) > verify_tol))
              throw runtime_error("Z-CASSCF Block-FGMRES true residual verification failed: orb+ci exceeds tolerance");
          }
        }
      }

      // Absorb converged solutions before scaling by 1/lambda
      if (!z_bounded()) {
        vector<pair<shared_ptr<const ZVector>, shared_ptr<const ZVector>>> absorb_list;
        for (size_t k = 0; k < K; ++k) absorb_list.emplace_back(sols[k]->copy(), exact_imgs[k]);
        const size_t orb_free_dof = static_cast<size_t>(nclosed) * static_cast<size_t>(nact)
                                  + static_cast<size_t>(nclosed) * static_cast<size_t>(nvirt)
                                  + static_cast<size_t>(nact) * static_cast<size_t>(nvirt);
        const size_t det_rows = detex->size();
        const size_t nst_det = static_cast<size_t>(ref_->nstate());
        const size_t ci_free_dof = nst_det * (det_rows > nst_det ? det_rows - nst_det : 0);
        lock_guard<mutex> lk(shared_ctx_->mu);
        if (!shared_ctx_->recycle_det.matches(project_all, lambda, orb_size, ci_size, detex.get()))
          shared_ctx_->recycle_det.reset(project_all, lambda, orb_size, ci_size, detex.get(), orb_free_dof + ci_free_dof);
        shared_ctx_->recycle_det.absorb_pairs(nullptr, nullptr, absorb_list);
      }

      vector<shared_ptr<const ZVector>> sols_scaled(K);
      for (size_t k = 0; k < K; ++k) {
        const ZBatchTarget& tk = targets[idxs[k]];
        sols[k]->second()->scale(1.0 / lambda);
        if (!check_mode && !tk.namd_jobtitle.empty()) {
          if (auto* namd_ctx = ::bagel::namd::active_context()) {
            ::bagel::namd::ScopedTargetKey namd_key(tk.namd_jobtitle, tk.namd_istate, tk.namd_jstate);
            namd_ctx->record_z_converged_det(geom_, coeff_, sols[k]->first(), sols[k]->second(), nclosed, nact, nvirt);
          }
        }
        sols_scaled[k] = sols[k];
      }

      // Batched final xmat build (antisym=false, lambda=1.0)
      vector<shared_ptr<ZVector>> x_sigs = form_z_sigma_batch(sols_scaled, fullb, detex, cinv, false, 1.0, response.get(), nullptr);
      for (size_t k = 0; k < K; ++k) {
        const size_t orig = idxs[k];
        const ZBatchTarget& tk = targets[orig];
        shared_ptr<Matrix> xmat = x_sigs[k]->first();
        *xmat += *tk.grad->first();
        add_zcore_orb_k(k, *xmat);
        xmat->symmetrize();
        xmat->scale(0.5);
        ZBatchResult r;
        r.zmat = sols_scaled[k]->first();
        r.zvec = sols_scaled[k]->second();
        r.xmat = xmat;
        r.smallz = zcores[k];
        final_outs[orig] = std::move(r);
      }
      if (active_kh) kh.report();
      if (zprof().enabled && mpi__->rank() == 0) zprof().report();

      if (check_mode) {
        double max_dz = 0.0, max_dx = 0.0, max_dci = 0.0, max_dsm = 0.0;
        auto fresh_ctx = CPCASSCF::create_shared_context();
        for (size_t k = 0; k < K; ++k) {
          const size_t orig = idxs[k];
          const ZBatchTarget& tk = targets[orig];
          ZBatchResult seq_r = run_seq_one(tk, eff_tols[k], eff_maxiters[k], fresh_ctx);
          max_dz = std::max(max_dz, max_abs_mat(final_outs[orig].zmat, seq_r.zmat));
          max_dx = std::max(max_dx, max_abs_mat(final_outs[orig].xmat, seq_r.xmat));
          max_dci = std::max(max_dci, max_abs_dvec(final_outs[orig].zvec, seq_r.zvec));
          max_dsm = std::max(max_dsm, max_abs_mat(final_outs[orig].smallz, seq_r.smallz));
        }
        const bool pass = (op_max_diff < 1.0e-11) &&
                          (std::max(max_dz, std::max(max_dx, std::max(max_dci, max_dsm))) < 1.0e-9);
        if (mpi__->rank() == 0) {
          std::printf("Z_BATCH_CHECK mode=det targets=%zu op_max_diff=%.3e sol_max_dz=%.3e sol_max_dx=%.3e sol_max_dci=%.3e sol_max_dsmallz=%.3e pass=%d\n",
                      K, op_max_diff, max_dz, max_dx, max_dci, max_dsm, int(pass));
          std::fflush(stdout);
        }
        if (!pass)
          throw runtime_error("Z_BATCH_CHECK (det) failed exact parity vs sequential solve");
      }
    }
  }
  return final_outs;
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
    } else if (geom_->df() && geom_->df()->block().size() == 1 &&
               zc->naux > 0 && zc->nbasis > 0 && zc->nocca > 0 &&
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
    } else if (const auto* panel_df = dynamic_cast<const xms_memory::PanelDF*>(geom_->df().get())) {
      if (ocz0.ndim() != zc->nbasis ||
          !panel_df->try_add_z_response(1, zc->nocca, ocz0.data(), zc->fulld->block(0)->data(),
                                        buf.data(), xms_memory::z_panel_mode())) {
        // Bounded <= 2 GiB j-chunked PanelDF::half_batch(..., apply_j=true) contracted directly
        // with zc->fulld (1 pass when half <= 2 GiB; strictly <= 2 GiB on 2TPE).
        const size_t naux = zc->naux, nbas = zc->nbasis, nocc = zc->nocca;
        const size_t kTerm1PanelCap = 2ULL * 1024ULL * 1024ULL * 1024ULL;
        const size_t col_bytes = std::max<size_t>(1, sizeof(double) * naux * nbas);
        const size_t bj = std::max<size_t>(1, std::min<size_t>(nocc, kTerm1PanelCap / col_bytes));
        const double* fd_ptr = zc->fulld->block(0)->data();
        vector<double> H_buf(naux * bj * nbas);
        for (size_t j0 = 0; j0 < nocc; j0 += bj) {
          const size_t cur_bj = std::min<size_t>(bj, nocc - j0);
          panel_df->half_batch(ocz0.element_ptr(0, static_cast<int>(j0)), ocz0.ndim(), cur_bj, H_buf.data(), /*apply_j=*/true);
          dgemm_("T", "N",
                 static_cast<int>(nbas), static_cast<int>(nocc), static_cast<int>(naux * cur_bj),
                 2.0, H_buf.data(), static_cast<int>(naux * cur_bj),
                 fd_ptr + naux * j0, static_cast<int>(naux * nocc),
                 1.0, buf.data(), static_cast<int>(nbas));
        }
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

vector<shared_ptr<Htilde>> CPCASSCF::complete_orbital_sigma_batch(
    const vector<shared_ptr<const Matrix>>& z0_list,
    const shared_ptr<const DFFullDist>& fullb, const shared_ptr<const Matrix>& cinv,
    const bool antisym, const vector<shared_ptr<Matrix>>& sigmaorb_list) const {
  const size_t B = z0_list.size();
  vector<shared_ptr<Htilde>> htildes(B);
  if (B == 0) return htildes;

  const ZOrbitalCache* zc = active_zorb_cache_;
  ZOrbitalWork* zw = active_zorb_work_;
  const casopt::ZThcTerm1Cache* zthc = active_zthc_term1();
  const size_t nmobasis = coeff_->mdim();
  const size_t nocca = ref_->nocc();
  const int nclosed = ref_->nclosed();
  const int nact = ref_->nact();
  const size_t imax = static_cast<size_t>(numeric_limits<int>::max());

  const bool have_single_df_block = geom_->df() && geom_->df()->block().size() == 1;
  const bool fast_batch_ok =
      B >= 2 && zc && zw && zc->ready && !zthc &&
      geom_->df() &&
      halfj_ && halfj_->block().size() == 1 &&
      halfj_->block(0)->asize() == zc->naux &&
      halfj_->block(0)->b1size() == nocca &&
      halfj_->block(0)->b2size() == zc->nbasis &&
      zc->naux > 0 && nocca > 0 && zc->nbasis > 0 &&
      zc->naux <= imax / zc->nbasis &&
      zc->naux <= imax / nocca &&
      B <= imax / std::max<size_t>(1, nmobasis) &&
      B <= imax / std::max<size_t>(1, nocca) &&
      (nact == 0 || B <= imax / std::max<size_t>(1, static_cast<size_t>(nact) * static_cast<size_t>(nact)));
  if (!fast_batch_ok) {
    for (size_t b = 0; b < B; ++b)
      htildes[b] = complete_orbital_sigma(z0_list[b], fullb, cinv, antisym, sigmaorb_list[b]);
    return htildes;
  }

  const bool prof = zprof().enabled;
  const double to0 = prof ? znow() : 0.0;
  const size_t naux = zc->naux, nbas = zc->nbasis, nocc = nocca;
  const size_t nc = static_cast<size_t>(nclosed);
  const size_t na = static_cast<size_t>(nact);
  const size_t na2 = na * na;

  // Pack Z0_all (nmobasis x B*nmobasis) -> cz0_all = coeff_ * Z0_all (nbas x B*nmobasis)
  vector<double> Z0_all(nmobasis * B * nmobasis);
  for (size_t b = 0; b < B; ++b)
    std::copy_n(z0_list[b]->data(), nmobasis * nmobasis, Z0_all.data() + b * nmobasis * nmobasis);
  vector<double> cz0_all(nbas * B * nmobasis, 0.0);
  dgemm_("N", "N", static_cast<int>(nbas), static_cast<int>(B * nmobasis), static_cast<int>(nmobasis),
         1.0, coeff_->data(), static_cast<int>(nbas),
         Z0_all.data(), static_cast<int>(nmobasis),
         0.0, cz0_all.data(), static_cast<int>(nbas));

  // Extract ocz0_batch (nbas x B*nocc) and compute Term 0: buf_batch[:, b*nocc:(b+1)*nocc] = (cz0[b]*cinv)^T * M0
  vector<double> ocz0_batch(nbas * B * nocc);
  vector<double> buf_batch(nbas * B * nocc, 0.0);
  vector<double> cz0cinv_buf(nbas * nbas);
  for (size_t b = 0; b < B; ++b) {
    const double* cz_b = cz0_all.data() + b * nbas * nmobasis;
    std::copy_n(cz_b, nbas * nocc, ocz0_batch.data() + b * nbas * nocc);
    dgemm_("N", "N", static_cast<int>(nbas), static_cast<int>(nbas), static_cast<int>(nmobasis),
           1.0, cz_b, static_cast<int>(nbas),
           cinv->data(), static_cast<int>(nmobasis),
           0.0, cz0cinv_buf.data(), static_cast<int>(nbas));
    dgemm_("T", "N", static_cast<int>(nbas), static_cast<int>(nocc), static_cast<int>(nbas),
           1.0, cz0cinv_buf.data(), static_cast<int>(nbas),
           zc->M0->data(), static_cast<int>(nbas),
           0.0, buf_batch.data() + b * nbas * nocc, static_cast<int>(nbas));
  }

  // Term 1 (exact DF, L3-resident mu-slab streaming df ONCE across all B vectors in BLAS-3 DGEMM!)
  {
    const size_t bnocc = B * nocc;
    if (have_single_df_block) {
      const size_t col_bytes = std::max<size_t>(1, naux * bnocc * sizeof(double));
      size_t bm = std::max<size_t>(4, (32ULL * 1024ULL * 1024ULL) / col_bytes);
      bm = std::max<size_t>(1, std::min<size_t>(bm, nbas));
      zw->P_slab_batch.resize(naux * bm * bnocc);
      double* P_slab = zw->P_slab_batch.data();
      const double* fdj = zc->fulld_J->block(0)->data();
      const double* df_ptr = geom_->df()->block(0)->data();
      const int nth = std::max<int>(1, ::bagel::thread_budget::worker_threads());
      bool do_par = (nth > 1 && (nbas >= 8 || bnocc >= 4));
#ifdef _OPENMP
      if (omp_in_parallel()) do_par = false;
#else
      do_par = false;
#endif
      const size_t e_tiles = (do_par && bnocc < static_cast<size_t>(nth))
          ? std::max<size_t>(1, std::min<size_t>(std::max<size_t>(1, naux / 128),
                                                 (static_cast<size_t>(nth) + bnocc - 1) / bnocc))
          : 1;
      const size_t de_base = (naux + e_tiles - 1) / e_tiles;
      const size_t n_p_tasks = bnocc * e_tiles;
      const int ld_df = static_cast<int>(naux * nbas);

      for (size_t m0 = 0; m0 < nbas; m0 += bm) {
        const size_t cur_bm = std::min<size_t>(bm, nbas - m0);
        const size_t K_slab = naux * cur_bm;
#ifdef _OPENMP
        #pragma omp parallel num_threads(nth) if (do_par)
#endif
        {
          LocalMKLGuard mkl_guard(do_par);
#ifdef _OPENMP
          #pragma omp for schedule(static)
#endif
          for (size_t tidx = 0; tidx < n_p_tasks; ++tidx) {
            const size_t bi = tidx / e_tiles;
            const size_t b = bi / nocc;
            const size_t i = bi % nocc;
            const size_t et = tidx % e_tiles;
            const size_t e0 = et * de_base;
            if (e0 >= naux) continue;
            const size_t cur_de = std::min<size_t>(de_base, naux - e0);
            dgemm_("N", "T", static_cast<int>(cur_de), static_cast<int>(cur_bm), static_cast<int>(nocc),
                   1.0, fdj + e0 + i * naux * nocc, static_cast<int>(naux),
                   ocz0_batch.data() + b * nbas * nocc + m0, static_cast<int>(nbas),
                   0.0, P_slab + e0 + bi * K_slab, static_cast<int>(naux));
          }
        }
        dgemm_("T", "N", static_cast<int>(nbas), static_cast<int>(bnocc), static_cast<int>(K_slab),
               2.0, df_ptr + m0 * naux, ld_df,
               P_slab, static_cast<int>(K_slab),
               1.0, buf_batch.data(), static_cast<int>(nbas));
      }
    } else if (const auto* panel_df = dynamic_cast<const xms_memory::PanelDF*>(geom_->df().get())) {
      if (!panel_df->try_add_z_response(B, nocc, ocz0_batch.data(), zc->fulld->block(0)->data(),
                                        buf_batch.data(), xms_memory::z_panel_mode())) {
        // Single batched triangular PanelDF::half_batch pass across chunks of B vectors when
        // one_half_bytes <= 2 GiB; otherwise bounded <= 2 GiB j-chunked half_batch per target.
        const size_t qnocc = naux * nocc;
        const size_t one_half_bytes = sizeof(double) * qnocc * nbas;
        const size_t kTerm1PanelCap = 2ULL * 1024ULL * 1024ULL * 1024ULL;
        const double* fd_ptr = zc->fulld->block(0)->data();
        if (one_half_bytes > kTerm1PanelCap) {
          const size_t col_bytes = std::max<size_t>(1, sizeof(double) * naux * nbas);
          const size_t bj = std::max<size_t>(1, std::min<size_t>(nocc, kTerm1PanelCap / col_bytes));
          vector<double> H_buf(naux * bj * nbas);
          for (size_t b = 0; b < B; ++b) {
            const double* ocz_b = ocz0_batch.data() + b * nbas * nocc;
            double* out_b = buf_batch.data() + b * nbas * nocc;
            for (size_t j0 = 0; j0 < nocc; j0 += bj) {
              const size_t cur_bj = std::min<size_t>(bj, nocc - j0);
              panel_df->half_batch(ocz_b + j0 * nbas, nbas, cur_bj, H_buf.data(), /*apply_j=*/true);
              dgemm_("T", "N",
                     static_cast<int>(nbas), static_cast<int>(nocc), static_cast<int>(naux * cur_bj),
                     2.0, H_buf.data(), static_cast<int>(naux * cur_bj),
                     fd_ptr + naux * j0, static_cast<int>(qnocc),
                     1.0, out_b, static_cast<int>(nbas));
            }
          }
        } else {
          size_t half_cap = kTerm1PanelCap;
          if (auto* ledger = xms_memory::ledger()) {
            const size_t avail = ledger->available();
            half_cap = std::min<size_t>(half_cap, avail / 4);
          }
          const size_t lp64_b = std::max<size_t>(1, imax / std::max<size_t>(1, qnocc));
          const size_t b_chunk = std::max<size_t>(1, std::min<size_t>({B, lp64_b, half_cap / std::max<size_t>(1, one_half_bytes)}));
          for (size_t b0 = 0; b0 < B; b0 += b_chunk) {
            const size_t cur_b = std::min<size_t>(b_chunk, B - b0);
            const size_t cur_cols = cur_b * nocc;
            const size_t h_elems = naux * cur_cols * nbas;
            unique_ptr<xms_memory::Workspace> h_work;
            if (xms_memory::enabled() && cur_b > 1)
              h_work.reset(new xms_memory::Workspace(sizeof(double) * (cur_b - 1) * qnocc * nbas));
            vector<double> H_chunk(h_elems);
            if (h_work) h_work->materialized();
            panel_df->half_batch(ocz0_batch.data() + b0 * nbas * nocc, nbas, cur_cols, H_chunk.data(), /*apply_j=*/true);
            const int ld_h = static_cast<int>(naux * cur_cols);
            const int i_nbas = static_cast<int>(nbas);
            const int i_nocc = static_cast<int>(nocc);
            const int i_qnocc = static_cast<int>(qnocc);
            for (size_t db = 0; db < cur_b; ++db) {
              dgemm_("T", "N", i_nbas, i_nocc, i_qnocc,
                     2.0, H_chunk.data() + db * qnocc, ld_h,
                     fd_ptr, i_qnocc,
                     1.0, buf_batch.data() + (b0 + db) * nbas * nocc, i_nbas);
            }
          }
        }
      }
    } else {
      Matrix ocz_b(nbas, nocc);
      for (size_t b = 0; b < B; ++b) {
        std::copy_n(ocz0_batch.data() + b * nbas * nocc, nbas * nocc, ocz_b.data());
        shared_ptr<const DFHalfDist> tmp1 = apply_J_half_fast(geom_->df()->compute_half_transform(ocz_b));
        shared_ptr<const Matrix> t1_buf = tmp1->form_2index(zc->fulld, 2.0);
        blas::ax_plus_y_n(1.0, t1_buf->data(), nbas * nocc, buf_batch.data() + b * nbas * nocc);
      }
    }

    vector<double> cbuf_batch(nmobasis * bnocc, 0.0);
    dgemm_("T", "N", static_cast<int>(nmobasis), static_cast<int>(bnocc), static_cast<int>(nbas),
           1.0, coeff_->data(), static_cast<int>(nbas),
           buf_batch.data(), static_cast<int>(nbas),
           0.0, cbuf_batch.data(), static_cast<int>(nmobasis));
    for (size_t b = 0; b < B; ++b) {
      blas::ax_plus_y_n(1.0, cbuf_batch.data() + b * nmobasis * nocc,
                        nmobasis * nocc, sigmaorb_list[b]->data());
    }
  }
  const double to1 = prof ? znow() : 0.0;

  // Term 2 (orb_fullz): stream halfj_ ONCE per (a_slab, mu0) tile across all B vectors!
  const bool need_4idx = (antisym && nact > 0);
  if (need_4idx) {
    zw->fz_aa_batch.resize(B * naux * na2);
    if (nc > 0) {
      zw->fz_tr_batch.resize(B * naux);
      zw->fz_ca_batch.resize(B * naux * nc * na);
    }
  }
  {
    const double* hj_ptr = halfj_->block(0)->data();
    const double* rdm1_ptr = nact ? zc->rdm1_av_vec.data() : nullptr;
    const double* rdm2_ptr = nact ? zc->rdm2_av_vec.data() : nullptr;
    const bool rdm1_nat = zc->rdm1_natural;

    int nth = std::max<int>(1, ::bagel::thread_budget::worker_threads());
    bool do_par = (nth > 1 && naux > 1);
#ifdef _OPENMP
    if (omp_in_parallel()) do_par = false;
#else
    do_par = false;
#endif
    if (!do_par) nth = 1;

    const size_t bnocc2_bytes = std::max<size_t>(1, B * nocc * nocc * sizeof(double));
    size_t da = std::max<size_t>(2, (768ULL * 1024ULL) / bnocc2_bytes);
    const size_t target_slabs = static_cast<size_t>(nth) * 2;
    da = std::min<size_t>(da, std::max<size_t>(2, (naux + target_slabs - 1) / target_slabs));
    da = std::min<size_t>(da, static_cast<size_t>(32));
    da = std::max<size_t>(1, std::min<size_t>(da, naux));
    const size_t nslabs = (naux + da - 1) / da;
    const size_t bmu = std::min<size_t>(64, nbas);
    const size_t bnocc = B * nocc;
    const size_t mat_elems = nbas * bnocc;
    if (nth > 1 && mat_elems * sizeof(double) * static_cast<size_t>(nth) > 256ULL * 1024ULL * 1024ULL) {
      nth = std::max<int>(1, static_cast<int>((256ULL * 1024ULL * 1024ULL) / std::max<size_t>(1, mat_elems * sizeof(double))));
      do_par = (nth > 1 && naux > 1);
    }
    zw->fullz_buf_batch.assign(static_cast<size_t>(nth) * mat_elems, 0.0);

    ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth) if (do_par)
#endif
    {
      LocalMKLGuard mkl_guard(do_par);
#ifdef _OPENMP
      const int tid = do_par ? omp_get_thread_num() : 0;
#else
      const int tid = 0;
#endif
      double* buf_loc = zw->fullz_buf_batch.data() + static_cast<size_t>(tid) * mat_elems;
      vector<double> hj_tile, fz_slab, tmp_slab, diagsum_c, diagsum_a;
      vector<double> fz_aa_loc, tmp_aa_loc, fz_ca_loc, tmp_ca_loc;
      exc.run([&]() {
        hj_tile.resize(da * nocc * bmu);
        fz_slab.resize(da * nocc * bnocc);
        tmp_slab.resize(da * nocc * bnocc);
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
      });

#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t sidx = 0; sidx < nslabs; ++sidx) {
        if (exc.has_exception() || hj_tile.empty()) continue;
        exc.run([&]() {
          const size_t a0 = sidx * da;
          const size_t cur_da = std::min<size_t>(da, naux - a0);
          const size_t da_nocc = cur_da * nocc;
          const int i_da = static_cast<int>(cur_da);
          const int i_danocc = static_cast<int>(da_nocc);
          const int i_bnocc = static_cast<int>(bnocc);

          // Step 1: fz_slab(d, i, j + b*nocc) = sum_mu halfj_(a0+d, i, mu) * ocz0_batch(mu, j + b*nocc)
          for (size_t mu0 = 0; mu0 < nbas; mu0 += bmu) {
            const size_t cur_bmu = std::min<size_t>(bmu, nbas - mu0);
            for (size_t ml = 0; ml < cur_bmu; ++ml) {
              const double* src_mu = hj_ptr + a0 + (mu0 + ml) * naux * nocc;
              double* dst_mu = hj_tile.data() + ml * da_nocc;
              for (size_t i = 0; i < nocc; ++i)
                copy_n(src_mu + i * naux, cur_da, dst_mu + i * cur_da);
            }
            const double beta = (mu0 == 0) ? 0.0 : 1.0;
            dgemm_("N", "N", i_danocc, i_bnocc, static_cast<int>(cur_bmu),
                   1.0, hj_tile.data(), i_danocc,
                   ocz0_batch.data() + mu0, static_cast<int>(nbas),
                   beta, fz_slab.data(), i_danocc);
          }

          // Steps 2-4 per target b inside L2 cache
          for (size_t b = 0; b < B; ++b) {
            double* fz_b = fz_slab.data() + b * da_nocc * nocc;
            double* tmp_b = tmp_slab.data() + b * da_nocc * nocc;
            for (size_t i = 0; i < nocc; ++i) {
              double* diag = fz_b + cur_da * (i + nocc * i);
              for (size_t d = 0; d < cur_da; ++d) diag[d] *= 2.0;
              for (size_t j = i + 1; j < nocc; ++j) {
                double* p1 = fz_b + cur_da * (i + nocc * j);
                double* p2 = fz_b + cur_da * (j + nocc * i);
                for (size_t d = 0; d < cur_da; ++d) {
                  const double v = p1[d] + p2[d];
                  p1[d] = v;
                  p2[d] = v;
                }
              }
            }

            std::fill_n(diagsum_c.data(), cur_da, 0.0);
            for (size_t k = 0; k < nc; ++k) {
              const double* fk = fz_b + cur_da * (k + nocc * k);
              for (size_t d = 0; d < cur_da; ++d) diagsum_c[d] += fk[d];
            }
            if (need_4idx) {
              double* dst_aa = zw->fz_aa_batch.data() + b * naux * na2;
              for (size_t i = 0; i < na; ++i)
                for (size_t j = 0; j < na; ++j)
                  copy_n(fz_b + cur_da * ((nc + j) + nocc * (nc + i)), cur_da,
                         dst_aa + a0 + naux * (j + na * i));
              if (nc > 0) {
                copy_n(diagsum_c.data(), cur_da, zw->fz_tr_batch.data() + b * naux + a0);
                double* dst_ca = zw->fz_ca_batch.data() + b * naux * nc * na;
                for (size_t a = 0; a < na; ++a)
                  for (size_t k = 0; k < nc; ++k)
                    copy_n(fz_b + cur_da * (k + nocc * (nc + a)), cur_da,
                           dst_ca + a0 + naux * (k + nc * a));
              }
            }

            if (nact > 0) {
              for (size_t i = 0; i < na; ++i)
                for (size_t j = 0; j < na; ++j)
                  copy_n(fz_b + cur_da * ((nc + j) + nocc * (nc + i)), cur_da,
                         fz_aa_loc.data() + cur_da * (j + na * i));
              dgemm_("N", "N", i_da, static_cast<int>(na2), static_cast<int>(na2),
                     1.0, fz_aa_loc.data(), i_da,
                     rdm2_ptr, static_cast<int>(na2),
                     0.0, tmp_aa_loc.data(), i_da);
              for (size_t i = 0; i < na; ++i) {
                for (size_t j = 0; j < na; ++j) {
                  double* dst = tmp_b + cur_da * ((nc + j) + nocc * (nc + i));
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
                dgemv_("N", i_da, static_cast<int>(na2),
                       1.0, fz_aa_loc.data(), i_da,
                       rdm1_ptr, 1, 0.0, diagsum_a.data(), 1);
                for (size_t i = 0; i < nc; ++i) {
                  for (size_t j = 0; j < nc; ++j) {
                    const double* src = fz_b + cur_da * (j + nocc * i);
                    double* dst = tmp_b + cur_da * (j + nocc * i);
                    if (i == j) {
                      for (size_t d = 0; d < cur_da; ++d)
                        dst[d] = -2.0 * src[d] + 4.0 * diagsum_c[d] + 2.0 * diagsum_a[d];
                    } else {
                      for (size_t d = 0; d < cur_da; ++d)
                        dst[d] = -2.0 * src[d];
                    }
                  }
                }
                if (rdm1_nat) {
                  for (size_t a = 0; a < na; ++a) {
                    const double fac = -rdm1_ptr[a + na * a];
                    for (size_t k = 0; k < nc; ++k) {
                      const double* src1 = fz_b + cur_da * (k + nocc * (nc + a));
                      double* dst1 = tmp_b + cur_da * (k + nocc * (nc + a));
                      const double* src2 = fz_b + cur_da * ((nc + a) + nocc * k);
                      double* dst2 = tmp_b + cur_da * ((nc + a) + nocc * k);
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
                      copy_n(fz_b + cur_da * (k + nocc * (nc + a)), cur_da,
                             fz_ca_loc.data() + cur_da * (k + nc * a));
                  dgemm_("N", "T", static_cast<int>(da_nc), static_cast<int>(na), static_cast<int>(na),
                         -1.0, fz_ca_loc.data(), static_cast<int>(da_nc),
                         rdm1_ptr, static_cast<int>(na),
                         0.0, tmp_ca_loc.data(), static_cast<int>(da_nc));
                  for (size_t a = 0; a < na; ++a)
                    for (size_t k = 0; k < nc; ++k) {
                      const double* src = tmp_ca_loc.data() + cur_da * (k + nc * a);
                      copy_n(src, cur_da, tmp_b + cur_da * (k + nocc * (nc + a)));
                      copy_n(src, cur_da, tmp_b + cur_da * ((nc + a) + nocc * k));
                    }
                }
              }
            } else {
              for (size_t i = 0; i < nc; ++i) {
                for (size_t j = 0; j < nc; ++j) {
                  const double* src = fz_b + cur_da * (j + nocc * i);
                  double* dst = tmp_b + cur_da * (j + nocc * i);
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
          }

          // Step 5: buf_loc(mu, j + b*nocc) += 2.0 * sum_{d, i} halfj_(a0+d, i, mu) * tmp_slab(d, i, j + b*nocc)
          for (size_t mu0 = 0; mu0 < nbas; mu0 += bmu) {
            const size_t cur_bmu = std::min<size_t>(bmu, nbas - mu0);
            for (size_t ml = 0; ml < cur_bmu; ++ml) {
              const double* src_mu = hj_ptr + a0 + (mu0 + ml) * naux * nocc;
              double* dst_mu = hj_tile.data() + ml * da_nocc;
              for (size_t i = 0; i < nocc; ++i)
                copy_n(src_mu + i * naux, cur_da, dst_mu + i * cur_da);
            }
            dgemm_("T", "N", static_cast<int>(cur_bmu), i_bnocc, i_danocc,
                   2.0, hj_tile.data(), i_danocc,
                   tmp_slab.data(), i_danocc,
                   1.0, buf_loc + mu0, static_cast<int>(nbas));
          }
        });
      }
    }
    exc.rethrow_if_any();

    for (int t = 1; t < nth; ++t)
      blas::ax_plus_y_n(1.0, zw->fullz_buf_batch.data() + static_cast<size_t>(t) * mat_elems,
                        mat_elems, zw->fullz_buf_batch.data());
    vector<double> cbuf_batch(nmobasis * bnocc, 0.0);
    dgemm_("T", "N", static_cast<int>(nmobasis), static_cast<int>(bnocc), static_cast<int>(nbas),
           1.0, coeff_->data(), static_cast<int>(nbas),
           zw->fullz_buf_batch.data(), static_cast<int>(nbas),
           0.0, cbuf_batch.data(), static_cast<int>(nmobasis));
    for (size_t b = 0; b < B; ++b) {
      blas::ax_plus_y_n(1.0, cbuf_batch.data() + b * nmobasis * nocc,
                        nmobasis * nocc, sigmaorb_list[b]->data());
    }
  }
  const double to2 = prof ? znow() : 0.0;

  // Term 3 (orb_1e): batched hcore * cz0_all -> coeff_^T * (...)
  vector<Matrix> htilde_mats;
  htilde_mats.reserve(B);
  {
    vector<double> h_cz0(nbas * B * nmobasis, 0.0);
    dgemm_("N", "N", static_cast<int>(nbas), static_cast<int>(B * nmobasis), static_cast<int>(nbas),
           1.0, ref_->hcore()->data(), static_cast<int>(nbas),
           cz0_all.data(), static_cast<int>(nbas),
           0.0, h_cz0.data(), static_cast<int>(nbas));
    vector<double> hmo_all(nmobasis * B * nmobasis, 0.0);
    dgemm_("T", "N", static_cast<int>(nmobasis), static_cast<int>(B * nmobasis), static_cast<int>(nbas),
           1.0, coeff_->data(), static_cast<int>(nbas),
           h_cz0.data(), static_cast<int>(nbas),
           0.0, hmo_all.data(), static_cast<int>(nmobasis));
    shared_ptr<const Matrix> rdm1_occ = ref_->rdm1_mat();
    for (size_t b = 0; b < B; ++b) {
      Matrix ht(nmobasis, nmobasis);
      std::copy_n(hmo_all.data() + b * nmobasis * nmobasis, nmobasis * nmobasis, ht.data());
      ht.symmetrize();
      ht.scale(2.0);
      const Matrix cbuf(ht.slice(0, nocca) * *rdm1_occ);
      sigmaorb_list[b]->add_block(2.0, 0, 0, nmobasis, nocca, cbuf);
      htilde_mats.push_back(std::move(ht));
    }
  }
  const double to3 = prof ? znow() : 0.0;
  if (prof) {
    zprof().orb_tmp01 += to1 - to0;
    zprof().orb_fullz += to2 - to1;
    zprof().orb_1e += to3 - to2;
  }

  // Term 4 (orb_4idx when antisym, or qone when !antisym)
  if (antisym) {
    if (nact > 0) {
      const int i_na2 = static_cast<int>(na2);
      const int i_naux = static_cast<int>(naux);
      // Batch M_all = fb_aa^T * [fz_aa_0 | ... | fz_aa_{B-1}] -> M_b(r, c) = M_all(c, r + b*na2)
      vector<double> M_all(na2 * B * na2, 0.0);
      dgemm_("T", "N", i_na2, static_cast<int>(B * na2), i_naux,
             1.0, zc->fb_aa.data(), i_naux,
             zw->fz_aa_batch.data(), i_naux,
             0.0, M_all.data(), i_na2);
      vector<double> coul_a(na2 * B, 0.0);
      vector<double> ex_a(na * B * na, 0.0);
      if (nclosed > 0) {
        dgemm_("T", "N", i_na2, static_cast<int>(B), i_naux,
               1.0, zc->fb_aa.data(), i_naux,
               zw->fz_tr_batch.data(), i_naux,
               0.0, coul_a.data(), i_na2);
        const int nk = static_cast<int>(naux * nc);
        dgemm_("T", "N", nact, static_cast<int>(B * na), nk,
               1.0, zc->fb_ac.data(), nk,
               zw->fz_ca_batch.data(), nk,
               0.0, ex_a.data(), nact);
      }
      for (size_t b = 0; b < B; ++b) {
        const double* mb = M_all.data() + b * na2 * na2;
        auto Htilde2 = make_shared<Matrix>(na2, na2);
        for (size_t c = 0; c < na2; ++c)
          for (size_t r = 0; r < na2; ++r)
            Htilde2->element(r, c) = 2.0 * (mb[c + na2 * r] + mb[r + na2 * c]);

        auto Htilde1 = make_shared<Matrix>(nact, nact, true);
        if (nclosed > 0) {
          vector<double> coul(coul_a.data() + b * na2, coul_a.data() + (b + 1) * na2);
          dgemv_("T", i_naux, i_na2, 1.0,
                 zw->fz_aa_batch.data() + b * naux * na2, i_naux,
                 zc->fb_tr.data(), 1, 1.0, coul.data(), 1);
          Matrix ex(nact, nact);
          std::copy_n(ex_a.data() + b * na * na, na * na, ex.data());
          const int nk = static_cast<int>(naux * nc);
          dgemm_("T", "N", nact, nact, nk,
                 1.0, zw->fz_ca_batch.data() + b * naux * nc * na, nk,
                 zc->fb_ca.data(), nk,
                 1.0, ex.data(), nact);
          for (int i = 0; i < nact; ++i)
            for (int j = 0; j < nact; ++j)
              (*Htilde1)(j, i) = 2.0 * (htilde_mats[b].element(nclosed + j, nclosed + i)
                                      + 2.0 * coul[static_cast<size_t>(j) + na * static_cast<size_t>(i)]
                                      - ex.element(j, i));
        } else {
          for (int i = 0; i < nact; ++i)
            for (int j = 0; j < nact; ++j)
              (*Htilde1)(j, i) = 2.0 * htilde_mats[b].element(nclosed + j, nclosed + i);
        }
        htildes[b] = make_shared<Htilde>(ref_, 0, nact, Htilde1, Htilde2);
      }
      if (prof) zprof().orb_4idx += znow() - to3;
    } else {
      for (size_t b = 0; b < B; ++b)
        htildes[b] = make_shared<Htilde>(ref_, 0, 0, make_shared<Matrix>(0, 0), make_shared<Matrix>(0, 0));
    }
  } else {
    Matrix qone(nocca, nocca);
    if (nclosed)
      qone.add_block(2.0, 0, 0, nocca, nclosed, fock_->get_submatrix(0, 0, nocca, nclosed));
    if (nact) {
      qone.add_block(1.0, 0, nclosed, nocca, nact, qvec_->get_submatrix(0, 0, nocca, nact));
      Matrix rdm1mat(nact, nact);
      copy_n(zc->rdm1_av_vec.data(), na2, rdm1mat.data());
      qone.add_block(1.0, 0, nclosed, nocca, nact, *fockinact_->get_submatrix(0, nclosed, nocca, nact) * rdm1mat);
    }
    qone.symmetrize();
    for (size_t b = 0; b < B; ++b) {
      const MatView oz0 = z0_list[b]->slice(0, nocca);
      sigmaorb_list[b]->add_block(4.0, 0, 0, nmobasis, nocca, oz0 * qone);
    }
  }
  return htildes;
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

vector<shared_ptr<PairFile<Matrix,Matrix>>> CPCASSCF::form_native_z_sigma_batch(
    const vector<shared_ptr<const PairFile<Matrix,Matrix>>>& trials,
    const shared_ptr<const DFFullDist>& fullb, const shared_ptr<const Matrix>& cinv,
    const bool antisym, const double lambda, NativeZAction& action) const {
  const size_t B = trials.size();
  vector<shared_ptr<PairFile<Matrix,Matrix>>> outs(B);
  if (B == 0) return outs;
  vector<const Matrix*> ci_ptrs(B);
  vector<shared_ptr<const Matrix>> z0_list(B);
  for (size_t b = 0; b < B; ++b) {
    ci_ptrs[b] = trials[b]->second().get();
    z0_list[b] = trials[b]->first();
  }
  vector<shared_ptr<RDM<1>>> ones;
  vector<shared_ptr<RDM<2>>> twos;
  vector<shared_ptr<Matrix>> cis;
  action.trial_batch(ci_ptrs, antisym ? fci_->jop().get() : nullptr, ones, twos, cis);
  vector<shared_ptr<Matrix>> orbs = compute_amat_from_rdms_batch(ones, twos);
  const double inv_lam = 1.0 / lambda;
  for (size_t b = 0; b < B; ++b) orbs[b]->scale(inv_lam);
  vector<shared_ptr<Htilde>> htildes = complete_orbital_sigma_batch(z0_list, fullb, cinv, antisym, orbs);
  if (antisym) {
    vector<const MOFile*> h_ptrs(B);
    for (size_t b = 0; b < B; ++b) h_ptrs[b] = htildes[b].get();
    action.finish_ci_batch(ci_ptrs, h_ptrs, *fci_, geom_->nuclear_repulsion() + fci_->core_energy(), lambda, cis);
  }
  for (size_t b = 0; b < B; ++b)
    outs[b] = make_shared<PairFile<Matrix,Matrix>>(orbs[b], antisym ? cis[b] : nullptr);
  return outs;
}

vector<shared_ptr<PairFile<Matrix,Dvec>>> CPCASSCF::form_z_sigma_batch(
    const vector<shared_ptr<const PairFile<Matrix,Dvec>>>& trials,
    const shared_ptr<const DFFullDist>& fullb, const shared_ptr<const Determinants>& detex,
    const shared_ptr<const Matrix>& cinv, const bool antisym, const double lambda,
    const ZResponseDensity* response, ZKHContext* kh) const {
  const size_t B = trials.size();
  vector<shared_ptr<PairFile<Matrix,Dvec>>> outs(B);
  if (B == 0) return outs;
  if (B == 1 || (kh && kh->csf)) {
    for (size_t b = 0; b < B; ++b)
      outs[b] = form_z_sigma(trials[b], fullb, detex, cinv, antisym, lambda, response, kh);
    return outs;
  }

  const size_t nmobasis = coeff_->mdim();
  const int nact = ref_->nact();
  const bool timed = kh && kh->timed;
  vector<shared_ptr<const Matrix>> z0_list(B);
  vector<const Dvec*> z1_ptrs(B);
  for (size_t b = 0; b < B; ++b) {
    z0_list[b] = trials[b]->first();
    z1_ptrs[b] = trials[b]->second().get();
  }

  const auto amat_start = ZKHContext::start(timed);
  vector<shared_ptr<Dvec>> trial_sigmas;
  vector<shared_ptr<Matrix>> sigmaorbs(B);
  if (nact > 0) {
    vector<shared_ptr<RDM<1>>> ones(B);
    vector<shared_ptr<RDM<2>>> twos(B);
    if (response) {
      const double prev_kh = (kh ? (kh->trial.project + kh->trial.apply) : 0.0);
      const bool use_shared = (antisym && kh && kh->use_shared);
      const KnowlesHandy* native_ptr = use_shared ? &static_cast<const KnowlesHandy&>(*fci_) : nullptr;
      response->compute_batch(z1_ptrs, native_ptr, use_shared ? fci_->jop() : nullptr,
                              use_shared ? &trial_sigmas : nullptr, ones, twos,
                              kh ? &kh->trial : nullptr);
      sigmaorbs = compute_amat_from_rdms_batch(ones, twos);
      if (timed) {
        const double streamed_kh = kh->trial.project + kh->trial.apply - prev_kh;
        kh->trial_total += streamed_kh;
        kh->response_amat += ZKHContext::seconds(amat_start) - streamed_kh;
      }
    } else {
      for (size_t b = 0; b < B; ++b)
        sigmaorbs[b] = compute_amat(trials[b]->second(), civector_, detex, nullptr);
      if (timed) kh->response_amat += ZKHContext::seconds(amat_start);
    }
  } else {
    for (size_t b = 0; b < B; ++b)
      sigmaorbs[b] = make_shared<Matrix>(nmobasis, nmobasis);
  }
  const double inv_lam = 1.0 / lambda;
  for (size_t b = 0; b < B; ++b) sigmaorbs[b]->scale(inv_lam);

  vector<shared_ptr<Htilde>> tops = complete_orbital_sigma_batch(z0_list, fullb, cinv, antisym, sigmaorbs);

  vector<shared_ptr<Dvec>> sigmacis(B);
  if (antisym) {
    if (nact > 0) {
      const auto& native = static_cast<const KnowlesHandy&>(*fci_);
      const double core_energy = geom_->nuclear_repulsion() + fci_->core_energy();
      const double inv_lam2 = 1.0 / (lambda * lambda);
      vector<int> conv_zeros(trials[0]->second()->ij(), 0);
      for (size_t b = 0; b < B; ++b) {
        const auto fixed_start = ZKHContext::start(timed);
        shared_ptr<Dvec> sigci = kh
            ? native.form_sigma_cached(civector_, tops[b], conv_zeros, z_reference_plan::fixed_ci_cache(kh->cache.get()), &kh->fixed)
            : fci_->form_sigma(civector_, tops[b], conv_zeros);
        if (timed) kh->fixed_total += ZKHContext::seconds(fixed_start);
        sigci->scale(lambda);
        shared_ptr<Dvec> tsig = (b < trial_sigmas.size()) ? trial_sigmas[b] : nullptr;
        if (!tsig) {
          const auto trial_start = ZKHContext::start(timed);
          tsig = kh
              ? native.form_sigma_cached(trials[b]->second(), fci_->jop(), conv_zeros, z_reference_plan::trial_ci_cache(kh->cache.get()), &kh->trial.kh)
              : fci_->form_sigma(trials[b]->second(), fci_->jop(), conv_zeros);
          if (timed) kh->trial_total += ZKHContext::seconds(trial_start);
        }
        *sigci += *tsig;
        for (size_t i = 0; i < trials[b]->second()->ij(); ++i) {
          blas::ax_plus_y_n(-(fci_->energy(static_cast<int>(i)) - core_energy),
                            trials[b]->second()->data(i)->data(),
                            trials[b]->second()->data(i)->size(),
                            sigci->data(i)->data());
        }
        sigci->scale(inv_lam2);
        sigmacis[b] = std::move(sigci);
      }
    } else {
      for (size_t b = 0; b < B; ++b)
        sigmacis[b] = civector_->clone();
    }
  }
  for (size_t b = 0; b < B; ++b)
    outs[b] = make_shared<PairFile<Matrix,Dvec>>(sigmaorbs[b], sigmacis[b]);
  return outs;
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

vector<shared_ptr<Matrix>> CPCASSCF::compute_amat_from_rdms_batch(
    const vector<shared_ptr<RDM<1>>>& ones,
    const vector<shared_ptr<RDM<2>>>& twos) const {
  const size_t B = ones.size();
  vector<shared_ptr<Matrix>> amats(B);
  if (B == 0) return amats;

  const ZOrbitalCache* zc = active_zorb_cache_;
  ZOrbitalWork* zw = active_zorb_work_;
  const size_t nmobasis = coeff_->mdim();
  const int nclosed = ref_->nclosed();
  const int nact = ref_->nact();
  const size_t imax = static_cast<size_t>(numeric_limits<int>::max());
  const bool fast_ok =
      B >= 2 && zc && zw && zc->ready && nact > 0 && !zc->hj_act.empty() &&
      halfj_ && halfj_->block().size() == 1 && halfj_->block(0)->asize() == zc->naux &&
      zc->naux <= imax / static_cast<size_t>(nact) &&
      B <= imax / std::max<size_t>(1, static_cast<size_t>(nact) * static_cast<size_t>(nact)) &&
      (nclosed == 0 || B <= imax / static_cast<size_t>(nclosed));
  if (!fast_ok) {
    for (size_t b = 0; b < B; ++b)
      amats[b] = compute_amat_from_rdms(ones[b], twos[b]);
    return amats;
  }

  const bool prof = zprof().enabled;
  const double ta0 = prof ? znow() : 0.0;
  const size_t naux = zc->naux, nbas = zc->nbasis, nocca = zc->nocca;
  const size_t na = static_cast<size_t>(nact);
  const size_t na2 = na * na;
  const size_t nc = static_cast<size_t>(nclosed);
  const int i_naux = static_cast<int>(naux);
  const int i_nbas = static_cast<int>(nbas);
  const int i_nmo = static_cast<int>(nmobasis);
  const int i_naux_act = static_cast<int>(naux * na);

  for (size_t b = 0; b < B; ++b) amats[b] = make_shared<Matrix>(nmobasis, nmobasis);

  // Symmetrize & pack rdm1 (nact x B*nact) and rdm2 (na2 x B*na2)
  vector<double> rdm1_all(na2 * B);
  vector<double> rdm2_all(na2 * na2 * B);
  for (size_t b = 0; b < B; ++b) {
    Matrix r1(nact, nact);
    copy_n(ones[b]->data(), na2, r1.data());
    r1.symmetrize();
    copy_n(r1.data(), na2, rdm1_all.data() + b * na2);
    copy_n(twos[b]->data(), na2 * na2, rdm2_all.data() + b * na2 * na2);
  }

  // Core Fock: one BLAS-3 DGEMM core_fock_act * rdm1_all
  vector<double> cf_all(nmobasis * B * na, 0.0);
  dgemm_("N", "N", i_nmo, static_cast<int>(B * na), nact,
         2.0, zc->core_fock_act->data(), i_nmo,
         rdm1_all.data(), nact,
         0.0, cf_all.data(), i_nmo);

  // 2RDM contribution: one fb_aa * rdm2_all, one hj_act^T * fulld_all, one coeff^T * tmp_act_all
  vector<double> fulld_all(naux * B * na2, 0.0);
  dgemm_("N", "N", i_naux, static_cast<int>(B * na2), static_cast<int>(na2),
         1.0, zc->fb_aa.data(), i_naux,
         rdm2_all.data(), static_cast<int>(na2),
         0.0, fulld_all.data(), i_naux);
  vector<double> tmp_act_all(nbas * B * na, 0.0);
  dgemm_("T", "N", i_nbas, static_cast<int>(B * na), i_naux_act,
         1.0, zc->hj_act.data(), i_naux_act,
         fulld_all.data(), i_naux_act,
         0.0, tmp_act_all.data(), i_nbas);
  dgemm_("T", "N", i_nmo, static_cast<int>(B * na), i_nbas,
         2.0, coeff_->data(), i_nbas,
         tmp_act_all.data(), i_nbas,
         1.0, cf_all.data(), i_nmo);
  for (size_t b = 0; b < B; ++b) {
    blas::ax_plus_y_n(1.0, cf_all.data() + b * nmobasis * na,
                      nmobasis * na, amats[b]->element_ptr(0, nclosed));
  }
  const double ta3 = prof ? znow() : 0.0;

  if (nclosed > 0) {
    // Coulomb: tmp0_all(naux, B) = fb_aa * rdm1_all, stream halfj_ ONCE across all B vectors
    vector<double> tmp0_all(naux * B, 0.0);
    dgemm_("N", "N", i_naux, static_cast<int>(B), static_cast<int>(na2),
           1.0, zc->fb_aa.data(), i_naux,
           rdm1_all.data(), static_cast<int>(na2),
           0.0, tmp0_all.data(), i_naux);
    vector<double> tmp_cn(nc * B * nbas, 0.0);
    const double* hj_ptr = halfj_->block(0)->data();
    const int nth_c = std::max<int>(1, ::bagel::thread_budget::worker_threads());
    bool do_par_c = (nth_c > 1 && nbas >= 16);
#ifdef _OPENMP
    if (omp_in_parallel()) do_par_c = false;
    #pragma omp parallel num_threads(nth_c) if (do_par_c)
#endif
    {
      LocalMKLGuard mkl_guard(do_par_c);
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (size_t mu = 0; mu < nbas; ++mu) {
        dgemm_("T", "N", nclosed, static_cast<int>(B), i_naux,
               1.0, hj_ptr + mu * naux * nocca, i_naux,
               tmp0_all.data(), i_naux,
               0.0, tmp_cn.data() + mu * nc * B, nclosed);
      }
    }
    vector<double> fockz_all(nbas * B * nc, 0.0);
    for (size_t b = 0; b < B; ++b) {
      double* fz_b = fockz_all.data() + b * nbas * nc;
      for (size_t i = 0; i < nc; ++i)
        for (size_t mu = 0; mu < nbas; ++mu)
          fz_b[mu + nbas * i] = tmp_cn[i + nc * (b + B * mu)];
    }

    const double ta4 = prof ? znow() : 0.0;
    // Exchange: parallel over closed i, one fb_ai[i] * rdm1_all -> one hj_act^T * hd_all
    vector<double> hd_all(naux * na * B * nc, 0.0);
    const double* fbai = zc->fb_ai.data();
    const int nth = std::min<int>(std::max<int>(1, ::bagel::thread_budget::worker_threads()), nclosed);
    bool do_par = (nth > 1 && nclosed >= 4);
#ifdef _OPENMP
    if (omp_in_parallel()) do_par = false;
    #pragma omp parallel num_threads(nth) if (do_par)
#endif
    {
      LocalMKLGuard mkl_guard(do_par);
      vector<double> hd_tmp(naux * B * na);
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (int i = 0; i < nclosed; ++i) {
        dgemm_("N", "N", i_naux, static_cast<int>(B * na), nact,
               1.0, fbai + static_cast<size_t>(i) * naux * na, i_naux,
               rdm1_all.data(), nact,
               0.0, hd_tmp.data(), i_naux);
        for (size_t b = 0; b < B; ++b) {
          copy_n(hd_tmp.data() + b * naux * na, naux * na,
                 hd_all.data() + (b * nc + static_cast<size_t>(i)) * naux * na);
        }
      }
    }
    dgemm_("T", "N", i_nbas, static_cast<int>(B * nc), i_naux_act,
           -0.5, zc->hj_act.data(), i_naux_act,
           hd_all.data(), i_naux_act,
           1.0, fockz_all.data(), i_nbas);
    vector<double> fmo_all(nmobasis * B * nc, 0.0);
    dgemm_("T", "N", i_nmo, static_cast<int>(B * nc), i_nbas,
           4.0, coeff_->data(), i_nbas,
           fockz_all.data(), i_nbas,
           0.0, fmo_all.data(), i_nmo);
    for (size_t b = 0; b < B; ++b) {
      blas::ax_plus_y_n(1.0, fmo_all.data() + b * nmobasis * nc,
                        nmobasis * nc, amats[b]->data());
    }
    if (prof) {
      const double ta5 = znow();
      zprof().amat_coul += ta4 - ta3;
      zprof().amat_exch += ta5 - ta4;
    }
  }
  if (prof) {
    zprof().amat_2rdm += ta3 - ta0;
    zprof().amat_total += znow() - ta0;
  }
  return amats;
}
