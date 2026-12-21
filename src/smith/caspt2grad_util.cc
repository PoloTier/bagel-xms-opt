//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: caspt2grad_util.cc
// Copyright (C) 2013 Quantum Simulation Technologies, Inc.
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

#include <bagel_config.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <limits>
#include <mutex>
#include <typeinfo>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef HAVE_MKL_H
#include "mkl_service.h"
#endif
#include <src/casopt/context.h>
#include <src/grad/cpcasscf.h>
#include <src/scf/hf/fock.h>
#include <src/smith/caspt2grad.h>
#ifdef COMPILE_SMITH
#include <src/smith/caspt2/MSCASPT2.h>
#endif
#include <src/util/f77.h>
#include <src/df/ao_panels.h>
#include <src/util/parallel/resources.h>

using namespace std;
using namespace bagel;
using namespace bagel::SMITH;

namespace bagel {
namespace caspt2grad_cache {

struct TargetCache {
  std::mutex mu;
  std::weak_ptr<const Matrix> coeff_key;
  std::weak_ptr<const Reference> ref_key;
  std::weak_ptr<const Geometry> geom_key;

  // Cached reference-only Yrs quantities (single rank)
  std::shared_ptr<const DFFullDist> full;         // halfj->compute_second_transform(coeff_)
  std::shared_ptr<const DFFullDist> fullo;        // halfj->compute_second_transform(ocmat)
  std::shared_ptr<const Matrix> hmo;              // coeff_^T * hcore * coeff_
  std::shared_ptr<const Matrix> fock_d0sa_mo;     // coeff_^T * Fock(D0SA) * coeff_
  std::shared_ptr<const Matrix> rdm1_occ;         // ref_->rdm1_mat()

  // Cached reference-only GradInt / Effective-density quantities (single rank)
  std::shared_ptr<const DFFullDist> qij;          // halfjj->compute_second_transform(ocoeff)
  std::shared_ptr<const DFFullDist> qijd2;        // qij->apply_2rdm(rdm2_av, rdm1_av) or closed
  std::shared_ptr<const Matrix> d0mo;             // d0occ^T * ocoeff
  std::shared_ptr<const VectorB> cd0;             // df->compute_cd(d0ao)

  // Per-target handoff from Y5 -> Effective densities
  const DFFullDist* last_fullks_ptr = nullptr;
  std::shared_ptr<const DFHalfDist> last_dfback;

  // Shared Z-CASSCF context across targets (lifetime bound to halfj_)
  std::shared_ptr<CPCASSCFSharedContext> z_ctx;
};

std::shared_ptr<TargetCache> find(const DFHalfDist* halfj_key);

}  // namespace caspt2grad_cache
}  // namespace bagel

namespace {

inline double ynow() {
  using Clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

struct LocalMKLGuardUtil {
  bool active = false;
  int prev = 0;
  explicit LocalMKLGuardUtil(const bool enable) : active(enable) {
#ifdef HAVE_MKL_H
    if (active) prev = mkl_set_num_threads_local(1);
#endif
  }
  ~LocalMKLGuardUtil() {
#ifdef HAVE_MKL_H
    if (active) mkl_set_num_threads_local(prev);
#endif
  }
  LocalMKLGuardUtil(const LocalMKLGuardUtil&) = delete;
  LocalMKLGuardUtil& operator=(const LocalMKLGuardUtil&) = delete;
};

template<typename T>
bool weak_same_owner_util(const std::weak_ptr<T>& a, const std::shared_ptr<T>& b) {
  return !a.expired() && !a.owner_before(b) && !b.owner_before(a);
}

struct ContractD1Timing {
  double t_2e = 0.0;
  double t_1e = 0.0;
  bool direct_used = false;
};

ContractD1Timing& last_d1_timing() {
  static thread_local ContractD1Timing st;
  return st;
}

shared_ptr<DFFullDist> apply_J_full_fast_util(const shared_ptr<const DFFullDist>& in) {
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

// Fused exact equivalent of apply_J_full_fast_util(in)->back_transform(coeff) without allocating
// a second full-size DFFullDist intermediate: transforms index 2 (p -> mu) directly into DFHalfDist,
// then applies data2^T along index 0 in-place in 32 MiB column slabs.
shared_ptr<DFHalfDist> apply_J_and_back_transform_fast_util(const shared_ptr<const DFFullDist>& in,
                                                            const shared_ptr<const Matrix>& coeff) {
  if (mpi__->size() == 1 && in && coeff && in->block().size() == 1 && in->df() && in->df()->data2()) {
    const auto& src = in->block(0);
    const size_t naux = in->naux();
    const size_t b1 = src->b1size();
    const size_t b2 = src->b2size();
    const size_t nbas = coeff->ndim();
    const auto data2 = in->df()->data2();
    if (src->asize() == naux && src->astart() == 0 && src->b2start() == 0 &&
        coeff->mdim() == b2 && nbas == in->df()->nindex2() &&
        data2->ndim() == naux && data2->mdim() == naux &&
        naux <= static_cast<size_t>(numeric_limits<int>::max()) &&
        nbas <= static_cast<size_t>(numeric_limits<int>::max()) &&
        b2 <= static_cast<size_t>(numeric_limits<int>::max()) &&
        (b1 == 0 || naux <= static_cast<size_t>(numeric_limits<int>::max()) / b1)) {
      auto out = make_shared<DFHalfDist>(in->df(), in->nocc1());
      auto blk = make_shared<DFBlock>(src->adist_now(), src->adist_now(),
                                      naux, b1, nbas,
                                      static_cast<int>(src->astart()), static_cast<int>(src->b1start()),
                                      0, src->averaged());
      const size_t m_dim = naux * b1;
      const size_t total_cols = b1 * nbas;
      if (m_dim > 0 && nbas > 0 && b2 > 0) {
        // Step 1: blk(D, i, mu) = sum_p src(D, i, p) * coeff(mu, p)
        dgemm_("N", "T", static_cast<int>(m_dim), static_cast<int>(nbas), static_cast<int>(b2),
               1.0, src->data(), static_cast<int>(m_dim),
               coeff->data(), static_cast<int>(nbas),
               0.0, blk->data(), static_cast<int>(m_dim));
        // Step 2: blk(D', i, mu) <- sum_D data2(D, D') * blk(D, i, mu) in-place by column slabs
        const size_t max_slab_cols = std::max<size_t>(64, (32ULL * 1024ULL * 1024ULL) / std::max<size_t>(1, naux * sizeof(double)));
        const size_t slab_cols = std::min(total_cols, std::min(max_slab_cols, static_cast<size_t>(numeric_limits<int>::max())));
        vector<double> slab_buf(naux * slab_cols);
        for (size_t c0 = 0; c0 < total_cols; c0 += slab_cols) {
          const size_t cur_cols = std::min(slab_cols, total_cols - c0);
          double* col_ptr = blk->data() + c0 * naux;
          dgemm_("T", "N", static_cast<int>(naux), static_cast<int>(cur_cols), static_cast<int>(naux),
                 1.0, data2->data(), static_cast<int>(naux),
                 col_ptr, static_cast<int>(naux),
                 0.0, slab_buf.data(), static_cast<int>(naux));
          const size_t n_elems = naux * cur_cols;
          int nth_cp = std::max(1, static_cast<int>(resources__->max_num_threads()));
#ifdef _OPENMP
          if (omp_in_parallel() || cur_cols < 32) nth_cp = 1;
#else
          nth_cp = 1;
#endif
          if (nth_cp > 1) {
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(nth_cp)
#endif
            for (size_t c = 0; c < cur_cols; ++c) {
              std::copy_n(slab_buf.data() + c * naux, naux, col_ptr + c * naux);
            }
          } else {
            std::copy_n(slab_buf.data(), n_elems, col_ptr);
          }
        }
      }
      out->add_block(blk);
      return out;
    }
  }
  return apply_J_full_fast_util(in)->back_transform(coeff);
}

// Direct single-rank BLAS-3 equivalent of out(0:nmobasis, 0:ncols) += scale * full->form_2index(other, 1.0)
void add_form_2index_fast_util(Matrix& out, const shared_ptr<const DFFullDist>& full,
                               const shared_ptr<const DFFullDist>& other, const double scale) {
  if (mpi__->size() == 1 && full && other && full->block().size() == 1 && other->block().size() == 1) {
    const auto& b0 = full->block(0);
    const auto& b1 = other->block(0);
    const size_t asize = b0->asize();
    const size_t occ1 = b0->b1size();
    const size_t m = b0->b2size();
    const size_t n = b1->b2size();
    if (asize == b1->asize() && occ1 == b1->b1size() &&
        out.ndim() == m && out.mdim() >= n &&
        m <= static_cast<size_t>(numeric_limits<int>::max()) &&
        n <= static_cast<size_t>(numeric_limits<int>::max()) &&
        (occ1 == 0 || asize <= static_cast<size_t>(numeric_limits<int>::max()) / occ1)) {
      const size_t k = asize * occ1;
      if (m > 0 && n > 0 && k > 0) {
        dgemm_("T", "N", static_cast<int>(m), static_cast<int>(n), static_cast<int>(k),
               scale, b0->data(), static_cast<int>(k),
               b1->data(), static_cast<int>(k),
               1.0, out.data(), static_cast<int>(out.ndim()));
      }
      return;
    }
  }
  auto tmp = full->form_2index(other, scale);
  out.add_block(1.0, 0, 0, tmp->ndim(), tmp->mdim(), tmp);
}

// Compute out(mu, i) = alpha * sum_{D, sigma} df(D, mu, sigma) * half(D, i, sigma)
// Exact equivalent of df->form_2index(half, alpha) (when nocc != nbas) with zero BTAS copies
// and exact support for nocc == nbas, scaling cleanly across OpenMP threads over sigma.
shared_ptr<Matrix> contract_df_with_half_sigma(const DFDist& df, const shared_ptr<const DFHalfDist>& half, const double alpha) {
  const size_t nbas = half->nbasis();
  const size_t nocc = half->nocc();
  const bool fast_ok = df.block().size() == 1 && half->block().size() == 1 &&
                       df.block(0)->b1size() == nbas && df.block(0)->b2size() == nbas &&
                       half->block(0)->b1size() == nocc && half->block(0)->b2size() == nbas &&
                       df.block(0)->asize() == half->block(0)->asize() &&
                       df.block(0)->astart() == half->block(0)->astart() &&
                       df.block(0)->asize() <= static_cast<size_t>(numeric_limits<int>::max()) &&
                       nbas <= static_cast<size_t>(numeric_limits<int>::max()) &&
                       nocc <= static_cast<size_t>(numeric_limits<int>::max());
  if (!fast_ok) {
    return df.form_2index(half, alpha);
  }
  const size_t asize = df.block(0)->asize();
  auto out = make_shared<Matrix>(nbas, nocc);
  if (asize == 0 || nbas == 0 || nocc == 0) {
    if (!df.serial()) out->allreduce();
    return out;
  }

  const double* df_ptr = df.block(0)->data();
  const double* h_ptr = half->block(0)->data();
  const size_t mat_elems = nbas * nocc;
  int nth = std::min(std::max(1, static_cast<int>(resources__->max_num_threads())), static_cast<int>(nbas));
#ifdef _OPENMP
  if (omp_in_parallel()) nth = 1;
#else
  nth = 1;
#endif
  if (nth > 1 && mat_elems * sizeof(double) * static_cast<size_t>(nth) > 256ULL * 1024ULL * 1024ULL) {
    nth = std::max(1, static_cast<int>((256ULL * 1024ULL * 1024ULL) / std::max<size_t>(1, mat_elems * sizeof(double))));
  }

  if (nth > 1 && nbas > 1) {
    vector<double> K_all(static_cast<size_t>(nth) * mat_elems, 0.0);
    std::atomic<bool> failed{false};
    std::exception_ptr eptr;
    std::mutex emu;
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth)
#endif
    {
      LocalMKLGuardUtil mkl_guard(true);
#ifdef _OPENMP
      const int tid = omp_get_thread_num();
#else
      const int tid = 0;
#endif
      double* K_loc = K_all.data() + static_cast<size_t>(tid) * mat_elems;
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (size_t s = 0; s < nbas; ++s) {
        if (failed.load(std::memory_order_relaxed)) continue;
        try {
          const double* df_s = df_ptr + s * asize * nbas;
          const double* h_s  = h_ptr  + s * asize * nocc;
          dgemm_("T", "N", static_cast<int>(nbas), static_cast<int>(nocc), static_cast<int>(asize),
                 alpha, df_s, static_cast<int>(asize),
                 h_s, static_cast<int>(asize),
                 1.0, K_loc, static_cast<int>(nbas));
        } catch (...) {
          failed.store(true, std::memory_order_relaxed);
          std::lock_guard<std::mutex> lk(emu);
          if (!eptr) eptr = std::current_exception();
        }
      }
    }
    if (eptr) std::rethrow_exception(eptr);
    for (int t = 0; t < nth; ++t)
      blas::ax_plus_y_n(1.0, K_all.data() + static_cast<size_t>(t) * mat_elems, mat_elems, out->data());
  } else {
    for (size_t s = 0; s < nbas; ++s) {
      const double* df_s = df_ptr + s * asize * nbas;
      const double* h_s  = h_ptr  + s * asize * nocc;
      dgemm_("T", "N", static_cast<int>(nbas), static_cast<int>(nocc), static_cast<int>(asize),
             alpha, df_s, static_cast<int>(asize),
             h_s, static_cast<int>(asize),
             1.0, out->data(), static_cast<int>(nbas));
    }
  }
  if (!df.serial())
    out->allreduce();
  return out;
}

// Compute K_occ(mu, i) = alpha * sum_{D, sigma} df(D, mu, sigma) * [sum_nu halfjj(D, i, nu) * dmrao(nu, sigma)]
shared_ptr<Matrix> compute_Kop_1occ_direct_util(const DFDist& df, const DFHalfDist& halfjj,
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
    return halfjj.compute_Kop_1occ(make_shared<Matrix>(dmrao), alpha)->transpose();
  }
  const size_t asize = df.block(0)->asize();
  auto out = make_shared<Matrix>(nbas, nocc);
  if (asize == 0 || nbas == 0 || nocc == 0) {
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

  const size_t mat_elems = nbas * nocc;
  int nth = std::min(std::max(1, static_cast<int>(resources__->max_num_threads())), static_cast<int>(nbas));
#ifdef _OPENMP
  if (omp_in_parallel()) nth = 1;
#else
  nth = 1;
#endif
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
        LocalMKLGuardUtil mkl_guard(true);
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

}  // namespace

shared_ptr<Matrix> CASPT2Grad::diagonal_D1() const {
#ifdef COMPILE_SMITH
  vector<IndexRange> ind = d2_->indexrange();
  if (!(ind[0] == ind[2] && ind[1] == ind[3])) throw logic_error("wrong");

  Tensor interm(vector<IndexRange>{ind[0], ind[3]});
  interm.allocate();

  for (auto& i3 : ind[3])
    for (auto& i1 : ind[1])
      for (auto& i0 : ind[0]) {
        if (!interm.is_local(i0, i3) || !d2_->exists(i0, i1, i1, i3)) continue;
        unique_ptr<double[]> in = d2_->get_block(i0, i1, i1, i3);
        unique_ptr<double[]> buf(new double[i0.size()*i3.size()]);
        fill_n(buf.get(), i0.size()*i3.size(), 0.0);
        for (int j3 = 0; j3 != i3.size(); ++j3)
          for (int j1 = 0; j1 != i1.size(); ++j1)
            blas::ax_plus_y_n(1.0, in.get()+i0.size()*(j1+i1.size()*(j1+i1.size()*j3)),
                              i0.size(), buf.get()+i0.size()*j3);
        interm.add_block(buf, i0, i3);
      }
  return interm.matrix();
#else
  return coeff_->clone(); // dummy
#endif
}


shared_ptr<Matrix> CASPT2Grad::spin_density_unrelaxed() const {
#ifdef COMPILE_SMITH
  const int nele_act = fci_->det()->nelea() + fci_->det()->neleb();
  const int nclosed = ref_->nclosed();
  const int nact = ref_->nact();
  const int nocc = ref_->nocc();
  const int nmo = d11_->mdim();

  const double sp1 = fci_->det()->nspin()*0.5 + 1.0;

  auto out1 = make_shared<Matrix>(*d11_);
  auto out0 = out1->clone();
  shared_ptr<const Matrix> d0 = ref_->rdm1_mat(target_);
  out0->add_block(1.0, 0, 0, nocc, nocc, d0);
  out0->scale((4.0 - nele_act) * 0.5);
  out1->scale((4.0 - nele_act) * 0.5);

  // Correcting for first order RDMs
  // two-body part
  out1->add_block(-2.0, ncore_, nclosed, nocc-ncore_, nmo-nclosed, diagonal_D1());
  // closed part
  out1->add_block(-4.0, ncore_, nclosed, nclosed-ncore_, nmo-nclosed, d11_->get_submatrix(ncore_, nclosed, nclosed-ncore_, nmo-nclosed));

  // Correcting for zeroth order RDMs
  // closed part
  out0->add_block(nele_act*0.5-2.0, 0, 0, nclosed, nclosed, d0->get_submatrix(0, 0, nclosed, nclosed));
  // two-body part
  shared_ptr<const RDM<2>> rdm2 = ref_->rdm2(target());
  for (int i = 0; i != nact; ++i)
    for (int j = 0; j != nact; ++j)
      for (int k = 0; k != nact; ++k)
        (*out0)(j+nclosed,i+nclosed) -= rdm2->element(j,k,k,i);

  // scale with 1/(S+1)
  out0->scale(1.0 / sp1);
  out1->scale(1.0 / sp1);
  // finally symmetrize
  out0->symmetrize();
  out1->symmetrize();

  // add second-order contribution
  assert(target() == 0); // this is assumed in CASPT2 when computing the norm
  // CAUTION - this is because spin-free d(2) includes the <1|1>d(0) term, but the alpha spin one does not.
  shared_ptr<const Matrix> d0active = ref_->rdm1(target_)->rdm1_mat(nclosed, false)->resize(nmo,nmo);
  auto out2 = make_shared<Matrix>(*sd1_ - (*out0 + *d0active) * wf1norm_[target()]);

  if (fabs(out2->trace()) > 1.0e-8)
    cout << "  **** warning **** Trace of the second-order CASPT2 spin-density matrix is nonzero: "
         << setprecision(10) << out2->trace() << endl;
  if ((*out1 - *sd11_).rms() > 1.0e-8)
    cout << "  **** warning **** First order CASPT2 spin-density matrix has inconsistency: "
         << (*out1 - *sd11_).rms() << endl;

  // returns an AO matrix
  return make_shared<Matrix>(*coeff_ * (*out0 + *out1 + *out2) ^ *coeff_);
#else
  return coeff_->clone(); // dummy
#endif
}


// relaxation part of the spin density
shared_ptr<Matrix> CASPT2Grad::spin_density_relax(shared_ptr<const RDM<1>> zrdm1, shared_ptr<const RDM<2>> zrdm2, shared_ptr<const Matrix> zmat) const {
#ifdef COMPILE_SMITH
  // zrdm1 and 2 are defined only withtin the active space
  const int nele_act = fci_->det()->nelea() + fci_->det()->neleb();
  const int nclosed = ref_->nclosed();
  const int nact = ref_->nact();
  const int nocc = ref_->nocc();
  const int nmo  = nocc + ref_->nvirt();

  shared_ptr<const RDM<1>> rdm1 = ref_->rdm1_av();
  shared_ptr<const RDM<2>> rdm2 = ref_->rdm2_av();
  Matrix rdmsa(nact, nact);

  auto out = make_shared<Matrix>(nmo, nmo);

  for (int i = 0; i != nact; ++i)
    for (int j = 0; j != nact; ++j) {
      (*out)(j+nclosed, i+nclosed) = (4 - nele_act) * 0.5 * zrdm1->element(j, i);
      rdmsa(j, i) = (4 - nele_act) * 0.5 * rdm1->element(j, i);
      for (int k = 0; k != nact; ++k) {
        (*out)(j+nclosed, i+nclosed) -= zrdm2->element(j, k, k, i);
        rdmsa(j, i) -= rdm2->element(j, k, k, i);
      }
    }
  // add to the block
  out->add_block(2.0, 0, nclosed, nmo, nact, (zmat->slice(nclosed, nocc) * rdmsa));

  // scale with 1/(S+1) that is common in both contributions
  out->scale(1.0 / (fci_->det()->nspin()*0.5 + 1.0));
  // finally symmetrize
  out->symmetrize();
  return make_shared<Matrix>(*coeff_ * *out ^ *coeff_);
#else
  return zmat->clone(); // dummy
#endif
}


shared_ptr<DFFullDist> CASPT2Grad::contract_D1(shared_ptr<const DFFullDist> full) const {
#ifdef COMPILE_SMITH
  const int nclosed = ref_->nclosed();
  const int nocc = ref_->nocc();
  const int nall = nocc + ref_->nvirt();

  const double t0 = ynow();
  shared_ptr<DFFullDist> out = full->clone();
  double* optr = out->block(0)->data();
  const double* iptr = full->block(0)->data();
  const size_t asize = full->block(0)->asize();
  const size_t nocc1 = static_cast<size_t>(full->nocc1());

  vector<IndexRange> ind = d2_->indexrange();
  assert(ind[0] == ind[2] && ind[1] == ind[3]);

  const bool can_direct =
      mpi__->size() == 1 &&
      full->block().size() == 1 && out->block().size() == 1 &&
      full->block(0)->astart() == 0 && asize == full->naux() &&
      asize <= static_cast<size_t>(numeric_limits<int>::max()) &&
      d2_ && d2_->allocated() && d2_->storage_window().initialized() &&
      typeid(d2_->storage_window()) == typeid(SMITH::Storage<double>) &&
      ind.size() == 4 && ind[0] == ind[2] && ind[1] == ind[3];

  last_d1_timing().direct_used = can_direct;

  if (can_direct) {
    // Obtain immutable direct view into d2_ storage ONCE outside OpenMP (fences safely).
    const double* const d2_base = d2_->storage_window().local_data();

    struct D2Term {
      size_t k_off, k_sz, l_off, l_sz;
      const double* dptr;
      bool trans; // false => d2_(k,l,i,j) [NoTrans], true => d2_(i,j,k,l) [Trans]
    };
    struct OutTask {
      size_t i_off, i_sz, j_off, j_sz;
      size_t work;
      vector<D2Term> terms;
    };

    vector<OutTask> tasks;
    tasks.reserve(static_cast<size_t>(ind[0].nblock()) * static_cast<size_t>(ind[1].nblock()));
    size_t max_ij_area = 0;
    size_t max_kl_area = 0;

    for (const auto& j : ind[1]) {
      if (j.size() == 0) continue;
      for (const auto& i : ind[0]) {
        if (i.size() == 0) continue;
        OutTask task{i.offset(), i.size(), j.offset(), j.size(), 0, {}};
        for (const auto& l : ind[1]) {
          if (l.size() == 0) continue;
          for (const auto& k : ind[0]) {
            if (k.size() == 0) continue;
            if (d2_->exists(k, l, i, j)) {
              size_t rk = 0, off = 0, sz = 0;
              tie(rk, off, sz) = d2_->storage_window().locate(SMITH::generate_hash_key(k, l, i, j));
              assert(rk == 0 && sz == k.size() * l.size() * i.size() * j.size());
              task.terms.push_back(D2Term{k.offset(), k.size(), l.offset(), l.size(), d2_base + off, false});
              task.work += sz;
              max_kl_area = std::max(max_kl_area, k.size() * l.size());
            } else if (d2_->exists(i, j, k, l)) {
              size_t rk = 0, off = 0, sz = 0;
              tie(rk, off, sz) = d2_->storage_window().locate(SMITH::generate_hash_key(i, j, k, l));
              assert(rk == 0 && sz == i.size() * j.size() * k.size() * l.size());
              task.terms.push_back(D2Term{k.offset(), k.size(), l.offset(), l.size(), d2_base + off, true});
              task.work += sz;
              max_kl_area = std::max(max_kl_area, k.size() * l.size());
            }
          }
        }
        if (!task.terms.empty()) {
          max_ij_area = std::max(max_ij_area, i.size() * j.size());
          tasks.push_back(std::move(task));
        }
      }
    }

    // LPT order: schedule heaviest (i, j) output blocks first within each auxiliary slab.
    std::sort(tasks.begin(), tasks.end(), [](const OutTask& a, const OutTask& b) {
      return a.work > b.work;
    });

    if (!tasks.empty() && asize > 0) {
      int nth = std::max(1, static_cast<int>(resources__->max_num_threads()));
#ifdef _OPENMP
      if (omp_in_parallel()) nth = 1;
#else
      nth = 1;
#endif
      // Partition into exclusive 2D output tiles (a_tile, (i, j)_block) so 16/24/32 cores
      // stay balanced while keeping thread-local panels L2-resident and each a_tile slab L3-resident.
      const size_t min_tiles = static_cast<size_t>(nth) * 4;
      const size_t target_atiles = (tasks.size() >= min_tiles) ? 1 : ((min_tiles + tasks.size() - 1) / tasks.size());
      size_t da = (asize + target_atiles - 1) / target_atiles;
      const size_t full_slice_bytes = nocc1 * static_cast<size_t>(full->nocc2()) * sizeof(double);
      if (full_slice_bytes > 0) {
        const size_t l3_da = std::max<size_t>(32, (32ULL * 1024ULL * 1024ULL) / full_slice_bytes);
        da = std::min(da, l3_da);
      }
      const size_t max_area = std::max<size_t>(1, std::max(max_ij_area, max_kl_area));
      const size_t l2_da = std::max<size_t>(32, (128ULL * 1024ULL) / max_area);
      da = std::min(da, std::max<size_t>(128, l2_da));
      da = std::min(da, static_cast<size_t>(256));
      da = ((da + 7) / 8) * 8;
      da = std::max<size_t>(16, std::min(da, asize));

      const size_t natiles = (asize + da - 1) / da;
      const size_t ntasks = tasks.size();
      const size_t nwork = natiles * ntasks;
      const bool do_par = (nth > 1 && nwork > 1);

      std::atomic<bool> failed{false};
      std::exception_ptr eptr;
      std::mutex emu;
#ifdef _OPENMP
      #pragma omp parallel num_threads(nth) if(do_par)
#endif
      {
        LocalMKLGuardUtil mkl_guard(do_par);
        vector<double> out_buf;
        vector<double> in_panel;
        bool alloc_ok = false;
        try {
          out_buf.resize(da * max_ij_area);
          in_panel.resize(da * max_kl_area);
          alloc_ok = true;
        } catch (...) {
          failed.store(true, std::memory_order_relaxed);
          std::lock_guard<std::mutex> lk(emu);
          if (!eptr) eptr = std::current_exception();
        }

#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (size_t idx = 0; idx < nwork; ++idx) {
          if (!alloc_ok || failed.load(std::memory_order_relaxed)) continue;
          try {
            const size_t at = idx / ntasks;
            const size_t ti = idx % ntasks;
            const size_t a0 = at * da;
            const size_t cur_da = std::min(da, asize - a0);
            const OutTask& task = tasks[ti];

            const int M = static_cast<int>(cur_da);
            const int N = static_cast<int>(task.i_sz * task.j_sz);

            for (size_t term_idx = 0; term_idx < task.terms.size(); ++term_idx) {
              const D2Term& term = task.terms[term_idx];
              const int K = static_cast<int>(term.k_sz * term.l_sz);

              // Direct view whenever stride allows; pack into reusable thread-local panel only when required.
              const double* a_ptr = nullptr;
              int lda = 0;
              if (term.l_sz == 1) {
                a_ptr = iptr + a0 + asize * (term.k_off + nocc1 * term.l_off);
                lda = static_cast<int>(asize);
              } else if (cur_da == asize && term.k_off == 0 && term.k_sz == nocc1) {
                a_ptr = iptr + asize * (nocc1 * term.l_off);
                lda = static_cast<int>(asize);
              } else {
                double* dst = in_panel.data();
                for (size_t el = 0; el < term.l_sz; ++el) {
                  const double* col_base = iptr + a0 + asize * (term.k_off + nocc1 * (term.l_off + el));
                  for (size_t ek = 0; ek < term.k_sz; ++ek) {
                    std::copy_n(col_base + asize * ek, cur_da, dst);
                    dst += cur_da;
                  }
                }
                a_ptr = in_panel.data();
                lda = M;
              }

              const double beta = (term_idx == 0) ? 0.0 : 1.0;
              if (!term.trans) {
                dgemm_("N", "N", M, N, K, 1.0, a_ptr, lda, term.dptr, K, beta, out_buf.data(), M);
              } else {
                dgemm_("N", "T", M, N, K, 1.0, a_ptr, lda, term.dptr, N, beta, out_buf.data(), M);
              }
            }

            // Exclusive write-back into output slice [a0, a0+cur_da) x [i_off, i_off+i_sz) x [j_off, j_off+j_sz).
            const double* src = out_buf.data();
            for (size_t ej = 0; ej < task.j_sz; ++ej) {
              double* dst_base = optr + a0 + asize * (task.i_off + nocc1 * (task.j_off + ej));
              for (size_t ei = 0; ei < task.i_sz; ++ei) {
                std::copy_n(src, cur_da, dst_base + asize * ei);
                src += cur_da;
              }
            }
          } catch (...) {
            failed.store(true, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lk(emu);
            if (!eptr) eptr = std::current_exception();
          }
        }
      }
      if (eptr) std::rethrow_exception(eptr);
    }
  } else {
    // Distributed fallback (multi-rank MPI), still checking d2_->exists BEFORE input->get_block!
    shared_ptr<const StaticDist> adist = ref_->geom()->df()->adist_now();
    const IndexRange aux(adist);

    auto input = make_shared<Tensor>(vector<IndexRange>{aux, ind[0], ind[1]});
    input->allocate();
    auto output = input->clone();

    for (auto& a : aux) {
      tuple<size_t, size_t> loc = adist->locate(a.offset());
      if (get<0>(loc) != mpi__->rank())
        continue;
      for (auto& j : ind[1])
        for (auto& i : ind[0]) {
          unique_ptr<double[]> buf(new double[a.size()*i.size()*j.size()]);
          for (int ej = 0; ej != j.size(); ++ej)
            for (int ei = 0; ei != i.size(); ++ei)
              copy_n(iptr + get<1>(loc)+asize*(i.offset()+ei+full->nocc1()*(j.offset()+ej)), a.size(), buf.get()+a.size()*(ei+i.size()*ej));
          input->put_block(buf, a, i, j);
        }
    }
    mpi__->barrier();

    for (auto& j : ind[1])
      for (auto& i : ind[0])
        for (auto& a : aux) {
          if (!output->is_local(a, i, j)) continue;
          unique_ptr<double[]> buf(new double[a.size()*i.size()*j.size()]);
          fill_n(buf.get(), a.size()*i.size()*j.size(), 0.0);
          bool touched = false;
          for (auto& l : ind[1]) {
            for (auto& k : ind[0]) {
              const bool has_klij = d2_->exists(k, l, i, j);
              const bool has_ijkl = !has_klij && d2_->exists(i, j, k, l);
              if (!has_klij && !has_ijkl) continue;
              unique_ptr<double[]> in = input->get_block(a, k, l);
              if (has_klij) {
                unique_ptr<double[]> d = d2_->get_block(k, l, i, j);
                btas::gemm_impl<true>::call(CblasColMajor, CblasNoTrans, CblasNoTrans, a.size(), i.size()*j.size(), k.size()*l.size(),
                                            1.0, in.get(), a.size(), d.get(), k.size()*l.size(), 1.0, buf.get(), a.size());
              } else {
                unique_ptr<double[]> d = d2_->get_block(i, j, k, l);
                btas::gemm_impl<true>::call(CblasColMajor, CblasNoTrans, CblasTrans, a.size(), i.size()*j.size(), k.size()*l.size(),
                                            1.0, in.get(), a.size(), d.get(), i.size()*j.size(), 1.0, buf.get(), a.size());
              }
              touched = true;
            }
          }
          if (touched)
            output->add_block(buf, a, i, j);
        }
    mpi__->barrier();

    for (auto& a : aux) {
      tuple<size_t, size_t> loc = adist->locate(a.offset());
      if (get<0>(loc) != mpi__->rank())
        continue;
      for (auto& j : ind[1])
        for (auto& i : ind[0]) {
          unique_ptr<double[]> buf = output->get_block(a, i, j);
          for (int ej = 0; ej != j.size(); ++ej)
            for (int ei = 0; ei != i.size(); ++ei)
              copy_n(buf.get()+a.size()*(ei+i.size()*ej), a.size(), optr + get<1>(loc)+asize*(i.offset()+ei+full->nocc1()*(j.offset()+ej)));
        }
    }
    mpi__->barrier();
  }

  // Zero-aibj Fused-Y: scatter pre-contracted (Q, c, v) aibj contribution into fullks
  if (const auto* sden1 = dynamic_cast<const SMITH::MSCASPT2::AibjStreamDen1Tensor*>(d2_.get())) {
    if (sden1->has_fullks_aibj())
      sden1->scatter_fullks_aibj(optr, nocc1, 1.0);
  }

  const double t1 = ynow();

  // Exact factored & parallel one-body part (exclusive output slices per loop)
  if (nclosed > 0 && asize > 0) {
    auto is_cc   = [&](const int i) { return i < nclosed; };
    auto is_act  = [&](const int i) { return i >= nclosed && i < nocc; };
    auto is_virt = [&](const int i) { return i >= nocc; };
    auto is_exc  = [&](const int i, const int j) { return is_virt(i) || (is_act(i) && is_cc(j)); };

    // T1: v(a) = sum_{(t,l) exc} 2 * d11(l,t) * full(a, l, t) -> add to out(:, s, s) for s < nclosed
    // T3 helper: w(a) = sum_{s < nclosed} full(a, s, s)
    vector<double> v(asize, 0.0);
    vector<double> w(asize, 0.0);
    for (int s = 0; s < nclosed; ++s)
      blas::ax_plus_y_n(1.0, iptr + asize * (static_cast<size_t>(s) + nocc1 * static_cast<size_t>(s)), asize, w.data());
    for (int t = 0; t < nall; ++t)
      for (int l = 0; l < nocc; ++l)
        if (is_exc(t, l)) {
          const double fac = 2.0 * d11_->element(l, t);
          if (fac != 0.0)
            blas::ax_plus_y_n(fac, iptr + asize * (static_cast<size_t>(l) + nocc1 * static_cast<size_t>(t)), asize, v.data());
        }
    for (int s = 0; s < nclosed; ++s)
      blas::ax_plus_y_n(1.0, v.data(), asize, optr + asize * (static_cast<size_t>(s) + nocc1 * static_cast<size_t>(s)));

    int nth1 = std::max(1, static_cast<int>(resources__->max_num_threads()));
#ifdef _OPENMP
    if (omp_in_parallel()) nth1 = 1;
#else
    nth1 = 1;
#endif

    // T3 + T4: each thread owns an exclusive t slice optr(:, :, t)
    const bool par_t = (nth1 > 1 && nall >= 8);
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth1) if(par_t)
#endif
    {
      LocalMKLGuardUtil mkl_guard(par_t);
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (int t = 0; t < nall; ++t) {
        for (int l = 0; l < nocc; ++l) {
          if (!is_exc(t, l)) continue;
          const double dlt = d11_->element(l, t);
          if (dlt == 0.0) continue;
          blas::ax_plus_y_n(2.0 * dlt, w.data(), asize,
                            optr + asize * (static_cast<size_t>(l) + nocc1 * static_cast<size_t>(t)));
        }
        for (int s = 0; s < nclosed; ++s) {
          double* dst = optr + asize * (static_cast<size_t>(s) + nocc1 * static_cast<size_t>(t));
          for (int l = 0; l < nocc; ++l) {
            if (!is_exc(t, l)) continue;
            const double dlt = d11_->element(l, t);
            if (dlt == 0.0) continue;
            blas::ax_plus_y_n(-dlt, iptr + asize * (static_cast<size_t>(l) + nocc1 * static_cast<size_t>(s)), asize, dst);
          }
        }
      }
    }

    // T2: each thread owns exclusive (l, s) columns optr(:, l, s)
    const int nsl = nclosed * nocc;
    const bool par_sl = (nth1 > 1 && nsl >= 8);
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth1) if(par_sl)
#endif
    {
      LocalMKLGuardUtil mkl_guard(par_sl);
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (int sl = 0; sl < nsl; ++sl) {
        const int s = sl / nocc;
        const int l = sl % nocc;
        double* dst = optr + asize * (static_cast<size_t>(l) + nocc1 * static_cast<size_t>(s));
        for (int t = 0; t < nall; ++t) {
          if (!is_exc(t, l)) continue;
          const double dlt = d11_->element(l, t);
          if (dlt == 0.0) continue;
          blas::ax_plus_y_n(-dlt, iptr + asize * (static_cast<size_t>(s) + nocc1 * static_cast<size_t>(t)), asize, dst);
        }
      }
    }
  }

  const double t2 = ynow();
  last_d1_timing().t_2e = t1 - t0;
  last_d1_timing().t_1e = t2 - t1;
  return out;
#else
  return full->clone(); // dummy
#endif
}


void CASPT2Grad::augment_Y(shared_ptr<Matrix> d0ms, shared_ptr<Matrix> g0, shared_ptr<Dvec> g1, shared_ptr<const DFHalfDist> halfj, const int istate, const int jstate, const double egap) {
#ifdef COMPILE_SMITH
  const int nmobasis = coeff_->mdim();

  g0->add_block(egap, 0, 0, nmobasis, nmobasis, *vd1_);

  for (int ist = 0; ist != nstates_; ++ist) {
    for (int jst = 0; jst != nstates_; ++jst) {
      if (ist != jst) {
        const double fac = .5 * (msrot(ist, istate) * msrot(jst, jstate) - msrot(ist, jstate) * msrot(jst, istate)) * egap;
        g1->data(jst)->ax_plus_y(fac, fci_->civectors()->data(ist));
      }
    }
  }
#endif
}


tuple<shared_ptr<Matrix>, shared_ptr<const DFFullDist>>
  CASPT2Grad::compute_Y(shared_ptr<const DFHalfDist> half, shared_ptr<const DFHalfDist> halfj, shared_ptr<const DFHalfDist> halfjj, const bool nacme) {
#ifdef COMPILE_SMITH
  const bool prof = opt_cfg_.profile || (casopt::active_config().enabled && casopt::active_config().profile);
  const double t_start = prof ? ynow() : 0.0;

  const int nclosed = ref_->nclosed();
  const int nact = ref_->nact();
  const int nocc = ref_->nocc();
  const int nmobasis = coeff_->mdim();

  const MatView ocmat = coeff_->slice(0, nocc);
  const MatView ocoeff = coeff_->slice(0, nocc);

  // Reference-only Yrs cache scoped to halfj lifetime on single rank
  shared_ptr<caspt2grad_cache::TargetCache> tcache = (mpi__->size() == 1 && halfj) ? caspt2grad_cache::find(halfj.get()) : nullptr;
  shared_ptr<const DFFullDist> full, fullo;
  shared_ptr<const Matrix> hmo, fock_d0sa_mo, rdm1_occ;
  bool cache_hit = false;

  if (tcache) {
    lock_guard<mutex> lk(tcache->mu);
    const bool same_ref = weak_same_owner_util(tcache->coeff_key, coeff_)
                       && weak_same_owner_util(tcache->ref_key, ref_)
                       && weak_same_owner_util(tcache->geom_key, geom_);
    if (!same_ref) {
      tcache->coeff_key = coeff_;
      tcache->ref_key = ref_;
      tcache->geom_key = geom_;
      tcache->full.reset();
      tcache->fullo.reset();
      tcache->hmo.reset();
      tcache->fock_d0sa_mo.reset();
      tcache->rdm1_occ.reset();
      tcache->qij.reset();
      tcache->qijd2.reset();
      tcache->d0mo.reset();
      tcache->cd0.reset();
      tcache->last_fullks_ptr = nullptr;
      tcache->last_dfback.reset();
    } else {
      full = tcache->full;
      fullo = tcache->fullo;
      hmo = tcache->hmo;
      fock_d0sa_mo = tcache->fock_d0sa_mo;
      rdm1_occ = tcache->rdm1_occ;
      cache_hit = static_cast<bool>(full && fullo && hmo && fock_d0sa_mo);
    }
  }

  if (!full)
    full = halfj->compute_second_transform(coeff_);
  if (!fullo) {
    if (mpi__->size() == 1 && full->block().size() == 1 && full->nocc1() == nocc && full->nocc2() >= nocc) {
      const auto& src = full->block(0);
      auto fullo_mut = make_shared<DFFullDist>(full->df(), nocc, nocc);
      auto blk = make_shared<DFBlock>(src->adist_now(), src->adist_now(),
                                      src->asize(), nocc, nocc,
                                      static_cast<int>(src->astart()), 0, 0, src->averaged());
      std::copy_n(src->data(), src->asize() * static_cast<size_t>(nocc) * static_cast<size_t>(nocc), blk->data());
      fullo_mut->add_block(blk);
      fullo = fullo_mut;
    } else {
      fullo = halfj->compute_second_transform(ocmat);
    }
  }
  if (!rdm1_occ)
    rdm1_occ = ref_->rdm1_mat();
  if (!hmo)
    hmo = make_shared<Matrix>(*coeff_ % *ref_->hcore() * *coeff_);
  if (!fock_d0sa_mo) {
    auto dkl = rdm1_occ->copy(); // D0SA
    dkl->sqrt();
    dkl->scale(1.0 / sqrt(2.0));
    const bool df_single_or_panel =
        geom_->df() && (geom_->df()->block().size() == 1 ||
                        dynamic_cast<const xms_memory::PanelDF*>(geom_->df().get()) != nullptr);
    if (halfj && df_single_or_panel && halfj->block().size() == 1
        && nocc > 0 && static_cast<int>(halfj->nocc()) == nocc) {
      // Exact equivalent of Fock<1>(geom_, hcore->clone(), nullptr, ocoeff * *dkl, false, true)
      // reusing halfj without redundant compute_half_transform + apply_J.
      shared_ptr<const DFHalfDist> half_dkl = halfj->transform_occ(dkl);
      auto fock_ao = half_dkl->form_2index(half_dkl, -1.0);
      const Matrix oc_dkl(ocoeff * *dkl);
      auto coeff_coul = make_shared<const Matrix>(*oc_dkl.transpose() * 2.0);
      *fock_ao += *geom_->df()->compute_Jop(half_dkl, coeff_coul, /*onlyonce=*/true);
      fock_ao->fill_upper_conjg();
      fock_d0sa_mo = make_shared<Matrix>(*coeff_ % *fock_ao * *coeff_);
    } else {
      Fock<1> fock(geom_, ref_->hcore()->clone(), nullptr, ocoeff * *dkl, /*grad*/false, /*rhf*/true);
      fock_d0sa_mo = make_shared<Matrix>(*coeff_ % fock * *coeff_);
    }
  }
  if (tcache && !cache_hit) {
    lock_guard<mutex> lk(tcache->mu);
    tcache->full = full;
    tcache->fullo = fullo;
    tcache->hmo = hmo;
    tcache->fock_d0sa_mo = fock_d0sa_mo;
    tcache->rdm1_occ = rdm1_occ;
  }
  const double t_setup = prof ? ynow() : 0.0;

  // Y_rs = 2[Y1 + Y2 + Y3(ri) + Y4 + Y5(ri)]
  shared_ptr<Matrix> out = make_shared<Matrix>(nmobasis, nmobasis);

  {
    // 2 Y1 = h(d0 + d1 + d2) * 2
    auto d0 = make_shared<Matrix>(nmobasis, nmobasis);
    if (nact)
      d0->add_block(1.0, nclosed, nclosed, nact, nact, *d10ms_);
    if (nacme) {
      d0->symmetrize();
    } else {
      for (int i = 0; i != nclosed; ++i)
        d0->element(i,i) = 2.0;
    }
    *out += *hmo * (*d1_ + *d11_ + *d0) * 2.0;
  }
  const double t_y1 = prof ? ynow() : 0.0;

  {
    // Y2 = Y2_rs = Y2_ri + Y2_ra, reusing cached Fock(D0SA) in MO basis
    *out += *fock_d0sa_mo * *d1_ * 2.0;
  }
  const double t_y2 = prof ? ynow() : 0.0;

  {
    // 2 Y3 = 2 Y3_ri * dm0_ji
    auto dmrao = make_shared<Matrix>((*coeff_ * *d1_) ^ *coeff_);
    shared_ptr<Matrix> j_ao_occ;
    const bool df_single_or_panel_y3 =
        geom_->df() && (geom_->df()->block().size() == 1 ||
                        dynamic_cast<const xms_memory::PanelDF*>(geom_->df().get()) != nullptr);
    if (halfj && df_single_or_panel_y3 && halfj->block().size() == 1) {
      shared_ptr<const VectorB> cd1 = geom_->df()->compute_cd(dmrao, nullptr, /*number_of_j=*/1);
      j_ao_occ = halfj->compute_Jop_from_cd(cd1)->transpose();
    } else {
      j_ao_occ = make_shared<Matrix>(*geom_->df()->compute_Jop(dmrao) * ocoeff);
    }
    auto kopi = compute_Kop_1occ_direct_util(*geom_->df(), *halfjj, *dmrao, -0.5);

    auto tmp = make_shared<Matrix>(*coeff_ % (*j_ao_occ + *kopi));
    if (nact) {
      *tmp *= *rdm1_occ; // D0SA
    } else {
      *tmp *= 2.0;
    }
    out->add_block(2.0, 0, 0, nmobasis, nocc, tmp);
  }
  const double t_y3 = prof ? ynow() : 0.0;

  // fullks will be reused for gradient contraction
  shared_ptr<const DFFullDist> fullks;
  double t_y4_d1 = 0.0, t_y4_2idx = 0.0, t_y4_d0 = 0.0;
  {
    // 2 Y4 =  2 K^{kl}_{rt} D^{lk}_{ts} = 2 (kr|lj) D0_(lj,ki) +  2 (kr|lt) D1_(lt,ks)
    fullks = contract_D1(full);
    t_y4_d1 = prof ? ynow() : 0.0;
    add_form_2index_fast_util(*out, full, fullks, 2.0);
    t_y4_2idx = prof ? ynow() : 0.0;
    // D0 part
    if (nacme) {
      shared_ptr<DFFullDist> fulld = fullo->apply_2rdm_tran(*d20ms_, *d10ms_, nclosed, nact);
      // DFBlock::symmetrize() forms A + A^T without 0.5 scaling, so factor 0.5 gives 0.5*(fulld + fulld->swap()).
      fulld->symmetrize();
      add_form_2index_fast_util(*out, full, fulld, 1.0);
    } else {
      shared_ptr<const DFFullDist> fulld = nact ? fullo->apply_2rdm(*d20ms_, *d10ms_, nclosed, nact) : fullo->apply_closed_2RDM();
      add_form_2index_fast_util(*out, full, fulld, 2.0);
    }
    t_y4_d0 = prof ? ynow() : 0.0;
  }

  {
    // 2 Y5 = 2 Y5_ri = 2 Ybar (Gyorffy)
    shared_ptr<const DFHalfDist> dfback = apply_J_and_back_transform_fast_util(fullks, coeff_);
    if (tcache) {
      lock_guard<mutex> lk(tcache->mu);
      tcache->last_fullks_ptr = fullks.get();
      tcache->last_dfback = dfback;
    }
    auto y5ri_ao = contract_df_with_half_sigma(*ref_->geom()->df(), dfback, 1.0);
    out->add_block(2.0, 0, 0, nmobasis, nocc, *coeff_ % *y5ri_ao);
  }
  const double t_y5 = prof ? ynow() : 0.0;

  if (prof && mpi__->rank() == 0) {
    const auto& d1t = last_d1_timing();
    std::printf("    * Yrs profile (s): setup=%.3f (cache=%s) Y1=%.3f Y2=%.3f Y3=%.3f "
                "Y4_D1=%.3f (direct=%d 2e=%.3f 1e=%.3f) Y4_2idx=%.3f Y4_D0=%.3f Y5=%.3f total=%.3f\n",
                t_setup - t_start, cache_hit ? "hit" : "miss",
                t_y1 - t_setup, t_y2 - t_y1, t_y3 - t_y2,
                t_y4_d1 - t_y3, int(d1t.direct_used), d1t.t_2e, d1t.t_1e,
                t_y4_2idx - t_y4_d1, t_y4_d0 - t_y4_2idx,
                t_y5 - t_y4_d0, t_y5 - t_start);
    std::fflush(stdout);
  }

  return make_tuple(out, fullks);
#else
  return tuple<shared_ptr<Matrix>, shared_ptr<const DFFullDist>>();
#endif
}
