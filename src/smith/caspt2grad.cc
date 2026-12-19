//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: caspt2grad.cc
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
#include <iomanip>
#include <limits>
#include <mutex>
#include <sstream>
#include <typeinfo>
#include <unordered_map>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef HAVE_MKL_H
#include "mkl_service.h"
#endif
#include <src/ci/fci/native_csf/native_context.h>


#include <src/scf/hf/fock.h>
#include <src/grad/cpcasscf.h>
#include <src/casopt/context.h>
#include <src/grad/gradeval.h>
#include <src/multi/casscf/cassecond.h>
#include <src/multi/casscf/casnoopt.h>
#include <src/multi/casscf/qvec.h>
#include <src/smith/smith.h>
#include <src/smith/caspt2grad.h>
#ifdef COMPILE_SMITH
#include <src/smith/caspt2/MSCASPT2.h>
#endif
#include <src/prop/multipole.h>
#include <src/prop/hyperfine.h>
#include <src/prop/moprint.h>
#include <src/util/f77.h>
#include <src/util/namd/atomic_following_transport.h>
#include <src/util/parallel/resources.h>
#include <src/util/parallel/thread_budget.h>


using namespace std;
using namespace bagel;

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

namespace {
struct Registry {
  std::mutex mu;
  std::unordered_map<const DFHalfDist*, std::shared_ptr<TargetCache>> entries;
};

std::shared_ptr<Registry> get_registry() {
  static auto reg = std::make_shared<Registry>();
  return reg;
}
}  // namespace

std::shared_ptr<TargetCache> find(const DFHalfDist* halfj_key) {
  if (!halfj_key) return nullptr;
  auto reg = get_registry();
  std::lock_guard<std::mutex> lk(reg->mu);
  auto it = reg->entries.find(halfj_key);
  return (it != reg->entries.end()) ? it->second : nullptr;
}

}  // namespace caspt2grad_cache
}  // namespace bagel

namespace {

shared_ptr<DFHalfDist> apply_J_half_fast_grad(const shared_ptr<const DFHalfDist>& in) {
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

shared_ptr<Matrix> form_aux_2index_fast_grad(const shared_ptr<const ParallelDF>& a,
                                             const shared_ptr<const ParallelDF>& b,
                                             const double fac) {
  if (mpi__->size() == 1 && a && b && a->block().size() == 1 && b->block().size() == 1 &&
      a->block(0)->asize() == a->naux() && b->block(0)->asize() == b->naux() &&
      a->block(0)->b1size() == b->block(0)->b1size() &&
      a->block(0)->b2size() == b->block(0)->b2size()) {
    return a->block(0)->form_aux_2index(b->block(0), fac);
  }
  return a->form_aux_2index(b, fac);
}

inline double grad_now() {
  using Clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

struct LocalMKLGuardGrad {
  bool active;
  int prev;
  explicit LocalMKLGuardGrad(const bool enable) : active(enable), prev(0) {
#ifdef HAVE_MKL_H
    if (active) prev = mkl_set_num_threads_local(1);
#endif
  }
  ~LocalMKLGuardGrad() {
#ifdef HAVE_MKL_H
    if (active) mkl_set_num_threads_local(prev);
#endif
  }
  LocalMKLGuardGrad(const LocalMKLGuardGrad&) = delete;
  LocalMKLGuardGrad& operator=(const LocalMKLGuardGrad&) = delete;
};

template<typename T>
bool weak_same_owner_grad(const std::weak_ptr<T>& a, const std::shared_ptr<T>& b) {
  return !a.expired() && !a.owner_before(b) && !b.owner_before(a);
}

shared_ptr<DFHalfDist> apply_J_and_back_transform_fast_grad(const shared_ptr<const DFFullDist>& in,
                                                            const shared_ptr<const Matrix>& coeff) {
  if (mpi__->size() == 1 && in && coeff && in->block().size() == 1 && in->df() && in->df()->data2()) {
    const auto& src = in->block(0);
    const size_t naux = in->naux();
    const size_t b1 = src->b1size();
    const size_t b2 = src->b2size();
    const size_t nbas = coeff->ndim();
    const auto data2 = in->df()->data2();
    const size_t imax = static_cast<size_t>(numeric_limits<int>::max());
    if (src->asize() == naux && src->astart() == 0 && src->b2start() == 0 &&
        coeff->mdim() == b2 && nbas == in->df()->nindex2() &&
        data2->ndim() == naux && data2->mdim() == naux &&
        naux <= imax && nbas <= imax && b2 <= imax &&
        (b1 == 0 || naux <= imax / b1)) {
      auto out = make_shared<DFHalfDist>(in->df(), in->nocc1());
      auto blk = make_shared<DFBlock>(src->adist_now(), src->adist_now(),
                                      naux, b1, nbas,
                                      static_cast<int>(src->astart()), static_cast<int>(src->b1start()),
                                      0, src->averaged());
      const size_t m_dim = naux * b1;
      const size_t total_cols = b1 * nbas;
      if (m_dim > 0 && nbas > 0 && b2 > 0) {
        dgemm_("N", "T", static_cast<int>(m_dim), static_cast<int>(nbas), static_cast<int>(b2),
               1.0, src->data(), static_cast<int>(m_dim),
               coeff->data(), static_cast<int>(nbas),
               0.0, blk->data(), static_cast<int>(m_dim));
        const size_t max_slab_cols = std::max<size_t>(64, (32ULL * 1024ULL * 1024ULL) / std::max<size_t>(1, naux * sizeof(double)));
        const size_t slab_cols = std::min<size_t>(total_cols, std::min<size_t>(max_slab_cols, imax));
        vector<double> slab_buf(naux * slab_cols);
        for (size_t c0 = 0; c0 < total_cols; c0 += slab_cols) {
          const size_t cur_cols = std::min<size_t>(slab_cols, total_cols - c0);
          double* col_ptr = blk->data() + c0 * naux;
          dgemm_("T", "N", static_cast<int>(naux), static_cast<int>(cur_cols), static_cast<int>(naux),
                 1.0, data2->data(), static_cast<int>(naux),
                 col_ptr, static_cast<int>(naux),
                 0.0, slab_buf.data(), static_cast<int>(naux));
          int nth_cp = std::max<int>(1, static_cast<int>(resources__->max_num_threads()));
#ifdef _OPENMP
          if (omp_in_parallel() || cur_cols < 32) nth_cp = 1;
#else
          nth_cp = 1;
#endif
          if (nth_cp > 1) {
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) num_threads(nth_cp)
#endif
            for (size_t c = 0; c < cur_cols; ++c)
              std::copy_n(slab_buf.data() + c * naux, naux, col_ptr + c * naux);
          } else {
            std::copy_n(slab_buf.data(), naux * cur_cols, col_ptr);
          }
        }
      }
      out->add_block(blk);
      return out;
    }
  }
  return in->apply_J()->back_transform(coeff);
}

void add_form_2index_fast_grad(Matrix& out, const shared_ptr<const DFFullDist>& full,
                               const shared_ptr<const DFFullDist>& other, const double scale) {
  const size_t imax = static_cast<size_t>(numeric_limits<int>::max());
  if (mpi__->size() == 1 && full && other && full->block().size() == 1 && other->block().size() == 1) {
    const auto& b0 = full->block(0);
    const auto& b1 = other->block(0);
    const size_t asize = b0->asize();
    const size_t occ1 = b0->b1size();
    const size_t m = b0->b2size();
    const size_t n = b1->b2size();
    if (asize == b1->asize() && occ1 == b1->b1size() &&
        out.ndim() == m && out.mdim() >= n &&
        m <= imax && n <= imax && (occ1 == 0 || asize <= imax / occ1)) {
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

#ifdef COMPILE_SMITH
// Multi-target direct-tiled D1 contraction: packs each (a_tile, k, l) slice of `full` ONCE
// across all K targets and shares the closed-shell 1-body vector w(a).
vector<shared_ptr<DFFullDist>> contract_D1_batch_direct(
    const shared_ptr<const DFFullDist>& full,
    const int nclosed, const int nocc, const int nall,
    const vector<CASPT2Grad::YBatchInput>& targets) {
  const size_t K = targets.size();
  vector<shared_ptr<DFFullDist>> outs(K);
  vector<double*> optrs(K, nullptr);
  for (size_t k = 0; k < K; ++k) {
    outs[k] = full->clone();
    optrs[k] = outs[k]->block(0)->data();
  }
  const double* iptr = full->block(0)->data();
  const size_t asize = full->block(0)->asize();
  const size_t nocc1 = static_cast<size_t>(full->nocc1());

  vector<SMITH::IndexRange> ind = targets[0].d2->indexrange();
  vector<const double*> d2_bases(K, nullptr);
  for (size_t k = 0; k < K; ++k)
    d2_bases[k] = targets[k].d2->storage_window().local_data();

  struct D2TermBatch {
    size_t k_off, k_sz, l_off, l_sz;
    vector<const double*> dptrs;
    vector<char> trans;
    D2TermBatch() : k_off(0), k_sz(0), l_off(0), l_sz(0) {}
  };
  struct OutTaskBatch {
    size_t i_off, i_sz, j_off, j_sz;
    size_t work;
    vector<D2TermBatch> terms;
    OutTaskBatch() : i_off(0), i_sz(0), j_off(0), j_sz(0), work(0) {}
  };

  vector<OutTaskBatch> tasks;
  tasks.reserve(static_cast<size_t>(ind[0].nblock()) * static_cast<size_t>(ind[1].nblock()));
  size_t max_ij_area = 0;
  size_t max_kl_area = 0;

  for (const auto& j : ind[1]) {
    if (j.size() == 0) continue;
    for (const auto& i : ind[0]) {
      if (i.size() == 0) continue;
      OutTaskBatch task;
      task.i_off = i.offset();
      task.i_sz = i.size();
      task.j_off = j.offset();
      task.j_sz = j.size();
      for (const auto& l : ind[1]) {
        if (l.size() == 0) continue;
        for (const auto& k : ind[0]) {
          if (k.size() == 0) continue;
          D2TermBatch term;
          term.k_off = k.offset();
          term.k_sz = k.size();
          term.l_off = l.offset();
          term.l_sz = l.size();
          term.dptrs.assign(K, nullptr);
          term.trans.assign(K, 0);
          bool any_hit = false;
          for (size_t t = 0; t < K; ++t) {
            const auto& d2t = targets[t].d2;
            if (d2t->exists(k, l, i, j)) {
              size_t rk = 0, off = 0, sz = 0;
              tie(rk, off, sz) = d2t->storage_window().locate(SMITH::generate_hash_key(k, l, i, j));
              assert(rk == 0 && sz == k.size() * l.size() * i.size() * j.size());
              term.dptrs[t] = d2_bases[t] + off;
              term.trans[t] = 0;
              task.work += sz;
              any_hit = true;
            } else if (d2t->exists(i, j, k, l)) {
              size_t rk = 0, off = 0, sz = 0;
              tie(rk, off, sz) = d2t->storage_window().locate(SMITH::generate_hash_key(i, j, k, l));
              assert(rk == 0 && sz == i.size() * j.size() * k.size() * l.size());
              term.dptrs[t] = d2_bases[t] + off;
              term.trans[t] = 1;
              task.work += sz;
              any_hit = true;
            }
          }
          if (any_hit) {
            max_kl_area = std::max<size_t>(max_kl_area, k.size() * l.size());
            task.terms.push_back(std::move(term));
          }
        }
      }
      if (!task.terms.empty()) {
        max_ij_area = std::max<size_t>(max_ij_area, i.size() * j.size());
        tasks.push_back(std::move(task));
      }
    }
  }

  std::sort(tasks.begin(), tasks.end(), [](const OutTaskBatch& a, const OutTaskBatch& b) {
    return a.work > b.work;
  });

  if (!tasks.empty() && asize > 0) {
    int nth = std::max<int>(1, static_cast<int>(resources__->max_num_threads()));
#ifdef _OPENMP
    if (omp_in_parallel()) nth = 1;
#else
    nth = 1;
#endif
    const size_t min_tiles = static_cast<size_t>(nth) * 4;
    const size_t target_atiles = (tasks.size() >= min_tiles) ? 1 : ((min_tiles + tasks.size() - 1) / tasks.size());
    size_t da = (asize + target_atiles - 1) / target_atiles;
    const size_t full_slice_bytes = nocc1 * static_cast<size_t>(full->nocc2()) * sizeof(double);
    if (full_slice_bytes > 0) {
      const size_t l3_da = std::max<size_t>(32, (32ULL * 1024ULL * 1024ULL) / full_slice_bytes);
      da = std::min<size_t>(da, l3_da);
    }
    const size_t eff_area = std::max<size_t>(1, K * max_ij_area + max_kl_area);
    const size_t l2_da = std::max<size_t>(32, (256ULL * 1024ULL) / eff_area);
    da = std::min<size_t>(da, std::max<size_t>(128, l2_da));
    da = std::min<size_t>(da, static_cast<size_t>(256));
    da = ((da + 7) / 8) * 8;
    da = std::max<size_t>(16, std::min<size_t>(da, asize));

    const size_t natiles = (asize + da - 1) / da;
    const size_t ntasks = tasks.size();
    const size_t nwork = natiles * ntasks;
    const bool do_par = (nth > 1 && nwork > 1);

    ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth) if (do_par)
#endif
    {
      LocalMKLGuardGrad mkl_guard(do_par);
      vector<double> out_bufs;
      vector<double> in_panel;
      vector<char> touched(K, 0);
      exc.run([&]() {
        out_bufs.resize(K * da * max_ij_area);
        in_panel.resize(da * max_kl_area);
      });

#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t idx = 0; idx < nwork; ++idx) {
        if (exc.has_exception() || out_bufs.empty()) continue;
        exc.run([&]() {
          const size_t at = idx / ntasks;
          const size_t ti = idx % ntasks;
          const size_t a0 = at * da;
          const size_t cur_da = std::min<size_t>(da, asize - a0);
          const OutTaskBatch& task = tasks[ti];

          const int M = static_cast<int>(cur_da);
          const size_t ij_area = task.i_sz * task.j_sz;
          const int N = static_cast<int>(ij_area);
          std::fill(touched.begin(), touched.end(), 0);

          for (size_t term_idx = 0; term_idx < task.terms.size(); ++term_idx) {
            const D2TermBatch& term = task.terms[term_idx];
            const int K_kl = static_cast<int>(term.k_sz * term.l_sz);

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

            for (size_t t = 0; t < K; ++t) {
              if (!term.dptrs[t]) continue;
              const double beta = touched[t] ? 1.0 : 0.0;
              double* obuf = out_bufs.data() + t * cur_da * ij_area;
              if (!term.trans[t]) {
                dgemm_("N", "N", M, N, K_kl, 1.0, a_ptr, lda, term.dptrs[t], K_kl, beta, obuf, M);
              } else {
                dgemm_("N", "T", M, N, K_kl, 1.0, a_ptr, lda, term.dptrs[t], N, beta, obuf, M);
              }
              touched[t] = 1;
            }
          }

          for (size_t t = 0; t < K; ++t) {
            if (!touched[t]) continue;
            const double* src = out_bufs.data() + t * cur_da * ij_area;
            double* optr = optrs[t];
            for (size_t ej = 0; ej < task.j_sz; ++ej) {
              double* dst_base = optr + a0 + asize * (task.i_off + nocc1 * (task.j_off + ej));
              for (size_t ei = 0; ei < task.i_sz; ++ei) {
                std::copy_n(src, cur_da, dst_base + asize * ei);
                src += cur_da;
              }
            }
          }
        });
      }
    }
    exc.rethrow_if_any();
  }

  // Exact factored & parallel one-body part sharing w(a) and full reads across all K targets
  if (nclosed > 0 && asize > 0) {
    auto is_cc = [&](const int i) { return i < nclosed; };
    auto is_act = [&](const int i) { return i >= nclosed && i < nocc; };
    auto is_virt = [&](const int i) { return i >= nocc; };
    auto is_exc = [&](const int i, const int j) { return is_virt(i) || (is_act(i) && is_cc(j)); };

    vector<double> w(asize, 0.0);
    for (int s = 0; s < nclosed; ++s)
      blas::ax_plus_y_n(1.0, iptr + asize * (static_cast<size_t>(s) + nocc1 * static_cast<size_t>(s)), asize, w.data());

    vector<vector<double>> vs(K, vector<double>(asize, 0.0));
    for (int t = 0; t < nall; ++t) {
      for (int l = 0; l < nocc; ++l) {
        if (!is_exc(t, l)) continue;
        const double* f_lt = iptr + asize * (static_cast<size_t>(l) + nocc1 * static_cast<size_t>(t));
        for (size_t k = 0; k < K; ++k) {
          const double fac = 2.0 * targets[k].d11->element(l, t);
          if (fac != 0.0)
            blas::ax_plus_y_n(fac, f_lt, asize, vs[k].data());
        }
      }
    }
    for (size_t k = 0; k < K; ++k)
      for (int s = 0; s < nclosed; ++s)
        blas::ax_plus_y_n(1.0, vs[k].data(), asize, optrs[k] + asize * (static_cast<size_t>(s) + nocc1 * static_cast<size_t>(s)));

    int nth1 = std::max<int>(1, static_cast<int>(resources__->max_num_threads()));
#ifdef _OPENMP
    if (omp_in_parallel()) nth1 = 1;
#else
    nth1 = 1;
#endif

    const bool par_t = (nth1 > 1 && nall >= 8);
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth1) if (par_t)
#endif
    {
      LocalMKLGuardGrad mkl_guard(par_t);
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (int t = 0; t < nall; ++t) {
        for (int l = 0; l < nocc; ++l) {
          if (!is_exc(t, l)) continue;
          const size_t col_lt = asize * (static_cast<size_t>(l) + nocc1 * static_cast<size_t>(t));
          for (size_t k = 0; k < K; ++k) {
            const double dlt = targets[k].d11->element(l, t);
            if (dlt != 0.0)
              blas::ax_plus_y_n(2.0 * dlt, w.data(), asize, optrs[k] + col_lt);
          }
        }
        for (int s = 0; s < nclosed; ++s) {
          const size_t col_st = asize * (static_cast<size_t>(s) + nocc1 * static_cast<size_t>(t));
          for (int l = 0; l < nocc; ++l) {
            if (!is_exc(t, l)) continue;
            const double* f_ls = iptr + asize * (static_cast<size_t>(l) + nocc1 * static_cast<size_t>(s));
            for (size_t k = 0; k < K; ++k) {
              const double dlt = targets[k].d11->element(l, t);
              if (dlt != 0.0)
                blas::ax_plus_y_n(-dlt, f_ls, asize, optrs[k] + col_st);
            }
          }
        }
      }
    }

    const int nsl = nclosed * nocc;
    const bool par_sl = (nth1 > 1 && nsl >= 8);
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth1) if (par_sl)
#endif
    {
      LocalMKLGuardGrad mkl_guard(par_sl);
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (int sl = 0; sl < nsl; ++sl) {
        const int s = sl / nocc;
        const int l = sl % nocc;
        const size_t col_ls = asize * (static_cast<size_t>(l) + nocc1 * static_cast<size_t>(s));
        for (int t = 0; t < nall; ++t) {
          if (!is_exc(t, l)) continue;
          const double* f_st = iptr + asize * (static_cast<size_t>(s) + nocc1 * static_cast<size_t>(t));
          for (size_t k = 0; k < K; ++k) {
            const double dlt = targets[k].d11->element(l, t);
            if (dlt != 0.0)
              blas::ax_plus_y_n(-dlt, f_st, asize, optrs[k] + col_ls);
          }
        }
      }
    }
  }
  return outs;
}
#endif

}  // namespace

CASPT2Grad::CASPT2Grad(shared_ptr<const PTree> inp, shared_ptr<const Geometry> geom, shared_ptr<const Reference> ref)
  : Method(inp, geom, ref), opt_cfg_(smith_opt::parse_config(inp)) {
#ifdef COMPILE_SMITH
  Timer timer;
  smith_opt::ScopedSmithOptGuard opt_guard(opt_cfg_);

  native_csf::Context reference_context;
  const bool use_csf=native_csf::requested(inp);
  native_csf::TargetScope ref_scope(use_csf ? &reference_context : nullptr);
  if (use_csf) {
    reference_context.table_path=inp->get<string>("csf_table");
    if (mpi__->size()!=1 || inp->get<int>("nspin",0)!=0 || inp->get<bool>("hyperfine",false))
      throw invalid_argument("ci_basis=csf requires a real singlet gradient on one MPI rank");
    auto options=inp->get_child("smith");
    if (!options->get<bool>("xms",false) || inp->get<int>("nstate",1)<2 || !options->get<bool>("ms",true))
      throw invalid_argument("ci_basis=csf gradient requires a multistate XMS-CASPT2 reference");
  }
  // compute CASSCF first
  if (inp->get<string>("algorithm", "") != "noopt") {
    auto cas = make_shared<CASSecond>(inp, geom, ref);
    cas->compute();
    ref_ = cas->conv_to_ref();
    fci_ = cas->fci();
    thresh_ = cas->thresh();
  } else {
    auto cas = make_shared<CASNoopt>(inp, geom, ref);
    cas->compute();
    ref_ = cas->conv_to_ref();
    if (ref_->nact())
      fci_ = cas->fci();
    thresh_ = cas->thresh();
  }

  // The response solve can be tightened independently of the CASSCF and PT2 amplitudes.
  thresh_ = inp->get<double>("zthresh", thresh_);
  if (!(thresh_ > 0.0) || !std::isfinite(thresh_))
    throw std::invalid_argument("CASPT2 gradient zthresh must be finite and positive");

  // gradient/property calculation
  do_hyperfine_ = inp->get<bool>("hyperfine", false);
  timer.tick_print("Reference calculation");

  cout << endl << "  === DF-CASPT2Grad calculation ===" << endl << endl;

#else
  throw logic_error("CASPT2 gradients require SMITH-generated code. Please compile BAGEL with --enable-smith");
#endif
}


// compute smith and set rdms and ci deriv to a member
void CASPT2Grad::compute() {
#ifdef COMPILE_SMITH
  smith_opt::ScopedSmithOptGuard opt_guard(opt_cfg_);

  // construct SMITH here
  shared_ptr<PTree> smithinput = idata_->get_child("smith");
  if (!smithinput->get_child_optional("smith_opt")) {
    if (auto opt_node = idata_->get_child_optional("smith_opt"))
      smithinput->add_child("smith_opt", opt_node);
  }

  if (native_csf::requested(idata_)) {
    smithinput->put("ci_basis","csf");
    smithinput->put("csf_table",idata_->get<string>("csf_table"));
  }
  smithinput->put("_grad", true);
  smithinput->put("_hyperfine", do_hyperfine_);

  smith_ = make_shared<Smith>(smithinput, ref_->geom(), ref_);
  // CPCASSCF uses the reference's full virtual count for the zcore
  // block. A truncated MO coefficient matrix has fewer columns.
  if (smithinput->get<int>("nfrozenvirt",0)>0)
    throw invalid_argument("Analytic XMS-CASPT2 gradients/NACME require nfrozenvirt=0 for CPCASSCF");
  smith_->compute();
#endif
}


template<>
void GradEval<CASPT2Grad>::compute_dipole() const {
#ifdef COMPILE_SMITH
  const int nmobasis = ref_->coeff()->mdim();
  const int nclosed = ref_->nclosed();
  const int nact = ref_->nact();
  const int nstate = ref_->nstate();

  vector<vector<double>> state_dipole;
  vector<vector<double>> transition_dipole;

  for (int istate = 0; istate != nstate; ++istate) {
    task_->compute_gradient(istate, istate, make_shared<NacmType>("interstate"), /*nocider=*/true);

    {
      auto d0ms = make_shared<Matrix>(nmobasis, nmobasis);
      if (nact)
        d0ms->add_block(1.0, nclosed, nclosed, nact, nact, task_->d10ms());
      for (int i = 0; i != nclosed; ++i)
        d0ms->element(i,i) = 2.0;
      {
        const string dmlabel = "CASPT2 unrelaxed dipole moment: " + to_string(istate);
        auto dtotao = make_shared<Matrix>(*(task_->smith()->algo()->coeff()) * (*d0ms + *(task_->d11()) + *(task_->d1())) ^ *(task_->smith()->algo()->coeff()));
        Dipole dipole(geom_, dtotao, dmlabel);
        auto moment = dipole.compute();
        state_dipole.push_back(moment);
      }
    }
  }

  for (int istate = 1; istate != nstate; ++istate) {
    for (int jstate = 0; jstate != istate; ++jstate) {
      task_->compute_gradient(istate, jstate, make_shared<NacmType>("interstate"), /*nocider=*/true);

      {
        auto d0ms = make_shared<Matrix>(nmobasis, nmobasis);
        if (nact)
          d0ms->add_block(1.0, nclosed, nclosed, nact, nact, task_->d10ms());
        {
          const string dmlabel = "CASPT2 unrelaxed dipole moment: " + to_string(istate) + " - " + to_string(jstate);
          auto dtotao = make_shared<Matrix>(*(task_->smith()->algo()->coeff()) * (*d0ms + *(task_->d11()) + *(task_->d1())) ^ *(task_->smith()->algo()->coeff()));
          Dipole dipole(geom_, dtotao, dmlabel);
          auto moment = dipole.compute();
          transition_dipole.push_back(moment);
        }
      }
    }
  }

  cout << "  * CASPT2 dipole moments" << endl << endl;
  for (int istate = 0; istate != nstate; ++istate) {
    cout << "    * State   " << setw(11) << istate << " : ";
    cout << "  (" << setw(12) << setprecision(6) << state_dipole[istate][0] << ", " << setw(12) << state_dipole[istate][1]
      << ", " << setw(12) << state_dipole[istate][2] << ") a.u." << endl << endl;
  }

  for (int istate = 1, counter = 0; istate != nstate; ++istate) {
    for (int jstate = 0; jstate != istate; ++jstate, ++counter) {
      cout << "    * Transition   " << setw(2) << istate << " -" << setw(2) << jstate << " : ";
        cout << "  (" << setw(12) << setprecision(6) << transition_dipole[counter][0] << ", " << setw(12) << transition_dipole[counter][1]
             << ", " << setw(12) << transition_dipole[counter][2] << ") a.u." << endl;
      const double egap = energyvec()[istate] - energyvec()[jstate];
      auto moment = transition_dipole[counter];
      const double r2 = moment[0] * moment[0] + moment[1] * moment[1] + moment[2] * moment[2];
      const double fnm = (2.0 / 3.0) * egap * r2;

      cout << "    * Oscillator strength : " << setprecision(6) << setw(10) << fnm << " a.u." << endl << endl;
    }
  }
#endif
}


void CASPT2Grad::compute_gradient(const int istate, const int jstate, shared_ptr<const NacmType> nacmtype, const bool nocider) {
#ifdef COMPILE_SMITH
  smith_opt::ScopedSmithOptGuard opt_guard(opt_cfg_);
  const int nclosed = ref_->nclosed();
  const int nact = ref_->nact();
  const int nocc = ref_->nocc();

  target_ = istate;

  smith_->compute_gradient(istate, jstate, nacmtype, nocider);

  coeff_ = smith_->coeff();

  if (nact && !nocider && !native_csf::current())
    cideriv_ = smith_->cideriv()->copy();
  ncore_   = smith_->algo()->info()->ncore();
  wf1norm_ = smith_->wf1norm();
  msrot_   = smith_->msrot();
  nstates_ = wf1norm_.size();
  assert(msrot_->ndim() == nstates_ && msrot_->mdim() == nstates_);
  assert(nstates_ == smith_->algo()->info()->ciwfn()->nstates());

  Timer timer;

  // save correlated density matrices d(1), d(2), and ci derivatives
  auto d1tmp = make_shared<Matrix>(*smith_->dm1());
  auto d11tmp = make_shared<Matrix>(*smith_->dm11());
  d1tmp->symmetrize();
  d11tmp->symmetrize();
  // a factor of 2 from the Hylleraas functional (which is not included in the generated code)
  d11tmp->scale(2.0);

  auto d1set = [this](shared_ptr<const Matrix> d1t) {
    if (!ncore_) {
      return d1t->copy();
    } else {
      auto out = make_shared<Matrix>(coeff_->mdim(), coeff_->mdim());
      out->copy_block(ncore_, ncore_, coeff_->mdim()-ncore_, coeff_->mdim()-ncore_, d1t);
      return out;
    }
  };
  d1_ = d1set(d1tmp);
  d11_ = d1set(d11tmp);

  // XMS density matrix
  if (smith_->dcheck()) {
    shared_ptr<const Matrix> dc = smith_->dcheck();
    assert(dc->ndim() == nact && dc->mdim() == nact);
    auto tmp = make_shared<Matrix>(nocc, nocc);
    tmp->add_block(1.0, nclosed, nclosed, nact, nact, dc);
    dcheck_ = tmp;
  }

  // spin density matrices
  if (do_hyperfine_) {
    auto sd11tmp = make_shared<Matrix>(*smith_->sdm11());
    sd11tmp->symmetrize();
    sd11tmp->scale(2.0);
    sd1_ = d1set(smith_->sdm1());
    sd11_ = d1set(sd11tmp);
  }

  if (nact) {
    d10ms_ = make_shared<RDM<1>>(nact);
    d20ms_ = make_shared<RDM<2>>(nact);
    for (int ist = 0; ist != nstates_; ++ist) {
      const double ims = msrot(ist, jstate);
      for (int jst = 0; jst != nstates_; ++jst) {
        const double jms = msrot(jst, istate);
        shared_ptr<const RDM<1>> rdm1t;
        shared_ptr<const RDM<2>> rdm2t;
        tie(rdm1t, rdm2t) = ref_->rdm12(jst, ist, /*recompute*/true);
        d10ms_->ax_plus_y(ims*jms, *rdm1t);
        d20ms_->ax_plus_y(ims*jms, *rdm2t);
      }
    }
  }

  d2_ = smith_->dm2();

  if (istate != jstate) {
    auto vd1tmp = make_shared<Matrix>(*smith_->vd1());
    vd1_ = d1set(vd1tmp);

    auto d10IJ = make_shared<Matrix>(*(ref_->rdm1_mat_tr(d10ms_)->resize(coeff_->mdim(),coeff_->mdim())));
    *vd1_ += *d10IJ;
    cout << "    * NACME Target states: " << istate << " - " << jstate << endl;

    const double energy1 = smith_->algo()->energy(istate);
    const double energy2 = smith_->algo()->energy(jstate);
    cout << "    * Energy gap is:       " << setprecision(10) << (energy1 - energy2) * au2eV__ << " eV" << endl;
    // Unchanged numerics (full NACME scaled by 1/(E_j - E_i) -> <i|d/dR j>); marker printed so that
    // drivers can verify the convention, which multi/casscf/casgrad.cc now shares. Only for
    // nacmtype full: interstate/etf/noweight are not the full derivative coupling (and this
    // function is also called with "interstate" for transition dipoles). Printed after the gap
    // line: parsers expect "Target states" and "Energy gap" adjacent.
    if (nacmtype->is_full())
      cout << "    * NACME convention: <target|d/dR target2> (nacmtype full)" << endl;
    cout << endl;
  } else {
    energy_ = smith_->algo()->energy(istate);
    cout << "    * CASPT2 energy:  " << setprecision(12) << setw(15) << energy_ << endl;
  }

#endif
}


template<>
vector<double> GradEval<CASPT2Grad>::energyvec() const {
#ifdef COMPILE_SMITH
  return task_->smith()->algo()->energyvec();
#else
  return vector<double>();
#endif
}


tuple<shared_ptr<const DFHalfDist>, shared_ptr<const DFHalfDist>, shared_ptr<const DFHalfDist>> CASPT2Grad::half_transforms() {
  // target-independent (depends only on the reference orbitals), so build once and cache
  if (!half_) {
    const MatView ocoeff = coeff_->slice(0, ref_->nocc());
    half_ = ref_->geom()->df()->compute_half_transform(ocoeff);
    auto raw_halfj = apply_J_half_fast_grad(half_);
    halfjj_ = apply_J_half_fast_grad(raw_halfj);

    // Pair a lifetime-bound TargetCache with halfj_ via a custom deleter so all
    // cross-target caches (Yrs transforms, GradInt intermediates, Z-CASSCF shared
    // context & recycled Krylov subspace) are freed immediately when CASPT2Grad dies.
    auto reg = caspt2grad_cache::get_registry();
    const DFHalfDist* raw_key = raw_halfj.get();
    auto entry = make_shared<caspt2grad_cache::TargetCache>();
    entry->z_ctx = CPCASSCF::create_shared_context();
    shared_ptr<const DFHalfDist> wrapped(raw_key, [raw_halfj, reg, raw_key](const DFHalfDist*) mutable {
      {
        std::lock_guard<std::mutex> lk(reg->mu);
        reg->entries.erase(raw_key);
      }
      raw_halfj.reset();
    });
    {
      std::lock_guard<std::mutex> lk(reg->mu);
      reg->entries[raw_key] = std::move(entry);
    }
    halfj_ = std::move(wrapped);
  }
  return make_tuple(half_, halfj_, halfjj_);
}


vector<CASPT2Grad::YBatchOutput> CASPT2Grad::compute_Y_batch(
    shared_ptr<const DFHalfDist> half,
    shared_ptr<const DFHalfDist> halfj,
    shared_ptr<const DFHalfDist> halfjj,
    const vector<YBatchInput>& targets,
    const bool check_parity) {
  const size_t K = targets.size();
  vector<YBatchOutput> outs(K);
  if (K == 0) return outs;
#ifdef COMPILE_SMITH
  const bool prof = opt_cfg_.profile || (casopt::active_config().enabled && casopt::active_config().profile);
  const double t_start = prof ? grad_now() : 0.0;

  const int nclosed = ref_->nclosed();
  const int nact = ref_->nact();
  const int nocc = ref_->nocc();
  const int nall = nocc + ref_->nvirt();
  const int nmobasis = coeff_->mdim();
  const size_t nbas = coeff_->ndim();
  const size_t imax = static_cast<size_t>(numeric_limits<int>::max());

  auto run_seq_fallback = [&](vector<YBatchOutput>& dst) {
    auto saved_d1 = d1_;
    auto saved_d11 = d11_;
    auto saved_d2 = d2_;
    auto saved_d10 = d10ms_;
    auto saved_d20 = d20ms_;
    shared_ptr<caspt2grad_cache::TargetCache> tc = (mpi__->size() == 1 && halfj) ? caspt2grad_cache::find(halfj.get()) : nullptr;
    try {
      for (size_t k = 0; k < K; ++k) {
        d1_ = targets[k].d1;
        d11_ = targets[k].d11;
        d2_ = targets[k].d2;
        d10ms_ = targets[k].d10ms ? make_shared<RDM<1>>(*targets[k].d10ms) : nullptr;
        d20ms_ = targets[k].d20ms ? make_shared<RDM<2>>(*targets[k].d20ms) : nullptr;
        tie(dst[k].yrs, dst[k].fulld1) = compute_Y(half, halfj, halfjj, targets[k].nacme);
        if (tc) {
          lock_guard<mutex> lk(tc->mu);
          if (tc->last_fullks_ptr == dst[k].fulld1.get() && tc->last_dfback) {
            dst[k].dfback_d1 = std::move(tc->last_dfback);
            tc->last_fullks_ptr = nullptr;
          }
        }
        if (!dst[k].dfback_d1 && dst[k].fulld1)
          dst[k].dfback_d1 = apply_J_and_back_transform_fast_grad(dst[k].fulld1, coeff_);
      }
    } catch (...) {
      d1_ = saved_d1; d11_ = saved_d11; d2_ = saved_d2; d10ms_ = saved_d10; d20ms_ = saved_d20;
      throw;
    }
    d1_ = saved_d1; d11_ = saved_d11; d2_ = saved_d2; d10ms_ = saved_d10; d20ms_ = saved_d20;
  };

  bool d2_direct_ok = true;
  vector<SMITH::IndexRange> ind0;
  for (size_t k = 0; k < K; ++k) {
    const auto& d2k = targets[k].d2;
    if (!d2k || !d2k->allocated() || !d2k->storage_window().initialized() ||
        typeid(d2k->storage_window()) != typeid(SMITH::Storage<double>)) {
      d2_direct_ok = false;
      break;
    }
    vector<SMITH::IndexRange> ind = d2k->indexrange();
    if (ind.size() != 4 || !(ind[0] == ind[2]) || !(ind[1] == ind[3])) {
      d2_direct_ok = false;
      break;
    }
    if (k == 0) ind0 = ind;
    else if (!(ind[0] == ind0[0]) || !(ind[1] == ind0[1])) {
      d2_direct_ok = false;
      break;
    }
  }

  const bool fast_ok =
      d2_direct_ok &&
      mpi__->size() == 1 &&
      geom_->df() && halfj && halfjj && geom_->df()->data2() &&
      geom_->df()->block().size() == 1 && halfj->block().size() == 1 && halfjj->block().size() == 1 &&
      geom_->df()->block(0)->astart() == 0 && halfj->block(0)->astart() == 0 && halfjj->block(0)->astart() == 0 &&
      geom_->df()->block(0)->asize() == geom_->df()->naux() &&
      halfj->block(0)->asize() == geom_->df()->naux() &&
      halfjj->block(0)->asize() == geom_->df()->naux() &&
      geom_->df()->block(0)->b1size() == nbas && geom_->df()->block(0)->b2size() == nbas &&
      halfj->block(0)->b1size() == static_cast<size_t>(nocc) && halfj->block(0)->b2size() == nbas &&
      halfjj->block(0)->b1size() == static_cast<size_t>(nocc) && halfjj->block(0)->b2size() == nbas &&
      geom_->df()->data2()->ndim() == geom_->df()->naux() &&
      geom_->df()->data2()->mdim() == geom_->df()->naux() &&
      nocc > 0 && nmobasis > 0 && nbas > 0 &&
      geom_->df()->naux() <= imax / static_cast<size_t>(nocc) &&
      nbas <= imax / static_cast<size_t>(nocc) &&
      K <= imax / static_cast<size_t>(nmobasis) &&
      K <= imax / static_cast<size_t>(nocc);

  if (!fast_ok) {
    run_seq_fallback(outs);
    return outs;
  }

  const MatView ocmat = coeff_->slice(0, nocc);
  const MatView ocoeff = coeff_->slice(0, nocc);

  // Reference-only Yrs cache scoped to halfj lifetime on single rank
  shared_ptr<caspt2grad_cache::TargetCache> tcache = caspt2grad_cache::find(halfj.get());
  shared_ptr<const DFFullDist> full, fullo;
  shared_ptr<const Matrix> hmo, fock_d0sa_mo, rdm1_occ;
  bool cache_hit = false;

  if (tcache) {
    lock_guard<mutex> lk(tcache->mu);
    const bool same_ref = weak_same_owner_grad(tcache->coeff_key, coeff_)
                       && weak_same_owner_grad(tcache->ref_key, ref_)
                       && weak_same_owner_grad(tcache->geom_key, geom_);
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
    if (full->block().size() == 1 && full->nocc1() == nocc && full->nocc2() >= nocc) {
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
    auto dkl = rdm1_occ->copy();
    dkl->sqrt();
    dkl->scale(1.0 / sqrt(2.0));
    shared_ptr<const DFHalfDist> half_dkl = halfj->transform_occ(dkl);
    auto fock_ao = half_dkl->form_2index(half_dkl, -1.0);
    const Matrix oc_dkl(ocoeff * *dkl);
    auto coeff_coul = make_shared<const Matrix>(*oc_dkl.transpose() * 2.0);
    *fock_ao += *geom_->df()->compute_Jop(half_dkl, coeff_coul, /*onlyonce=*/true);
    fock_ao->fill_upper_conjg();
    fock_d0sa_mo = make_shared<Matrix>(*coeff_ % *fock_ao * *coeff_);
  }
  if (tcache && !cache_hit) {
    lock_guard<mutex> lk(tcache->mu);
    tcache->full = full;
    tcache->fullo = fullo;
    tcache->hmo = hmo;
    tcache->fock_d0sa_mo = fock_d0sa_mo;
    tcache->rdm1_occ = rdm1_occ;
  }
  if (full->block().size() != 1 || full->block(0)->astart() != 0 || full->block(0)->asize() != full->naux()) {
    run_seq_fallback(outs);
    return outs;
  }
  const double t_setup = prof ? grad_now() : 0.0;

  // Batched Y1 + Y2 in BLAS-3 DGEMMs (reads hmo and fock_d0sa_mo ONCE across all K targets)
  const size_t nmo_u = static_cast<size_t>(nmobasis);
  const size_t nmo2 = nmo_u * nmo_u;
  {
    vector<double> D_y1(nmo2 * K, 0.0);
    vector<double> D_y2(nmo2 * K, 0.0);
    for (size_t k = 0; k < K; ++k) {
      auto d0 = make_shared<Matrix>(nmobasis, nmobasis);
      if (nact)
        d0->add_block(1.0, nclosed, nclosed, nact, nact, *targets[k].d10ms);
      if (targets[k].nacme) {
        d0->symmetrize();
      } else {
        for (int i = 0; i < nclosed; ++i)
          d0->element(i, i) = 2.0;
      }
      Matrix dtot(*targets[k].d1 + *targets[k].d11 + *d0);
      std::copy_n(dtot.data(), nmo2, D_y1.data() + k * nmo2);
      std::copy_n(targets[k].d1->data(), nmo2, D_y2.data() + k * nmo2);
    }
    vector<double> Y_all(nmo2 * K, 0.0);
    dgemm_("N", "N", nmobasis, static_cast<int>(K * nmo_u), nmobasis,
           2.0, hmo->data(), nmobasis, D_y1.data(), nmobasis, 0.0, Y_all.data(), nmobasis);
    dgemm_("N", "N", nmobasis, static_cast<int>(K * nmo_u), nmobasis,
           2.0, fock_d0sa_mo->data(), nmobasis, D_y2.data(), nmobasis, 1.0, Y_all.data(), nmobasis);
    for (size_t k = 0; k < K; ++k) {
      outs[k].yrs = make_shared<Matrix>(nmobasis, nmobasis);
      std::copy_n(Y_all.data() + k * nmo2, nmo2, outs[k].yrs->data());
    }
  }
  const double t_y12 = prof ? grad_now() : 0.0;

  // Batched Y4 (D1 contraction streaming `full` ONCE + 2index + D0) + Y5 Step 1 (dfback)
  {
    vector<shared_ptr<DFFullDist>> fullks = contract_D1_batch_direct(full, nclosed, nocc, nall, targets);
    for (size_t k = 0; k < K; ++k) {
      add_form_2index_fast_grad(*outs[k].yrs, full, fullks[k], 2.0);
      if (targets[k].nacme) {
        if (nact) {
          shared_ptr<DFFullDist> fulld = fullo->apply_2rdm_tran(*targets[k].d20ms, *targets[k].d10ms, nclosed, nact);
          fulld->symmetrize();
          add_form_2index_fast_grad(*outs[k].yrs, full, fulld, 1.0);
        }
      } else {
        shared_ptr<const DFFullDist> fulld = nact
            ? fullo->apply_2rdm(*targets[k].d20ms, *targets[k].d10ms, nclosed, nact)
            : fullo->apply_closed_2RDM();
        add_form_2index_fast_grad(*outs[k].yrs, full, fulld, 2.0);
      }
      outs[k].dfback_d1 = apply_J_and_back_transform_fast_grad(fullks[k], coeff_);
      fullks[k].reset(); // free DFFullDist immediately now that dfback_d1 is materialized
    }
  }
  const double t_y4 = prof ? grad_now() : 0.0;

  // Fused Y3 (Coulomb + Exchange) + Y5 Step 2: ONE SINGLE stream of df, halfjj, and halfj across all K targets!
  {
    const size_t asize = geom_->df()->naux();
    const size_t nocc_u = static_cast<size_t>(nocc);
    const double* df_ptr = geom_->df()->block(0)->data();
    const double* hj_ptr = halfj->block(0)->data();
    const double* hjj_ptr = halfjj->block(0)->data();

    vector<shared_ptr<Matrix>> dmraos(K);
    vector<const double*> dfback_ptrs(K, nullptr);
    for (size_t k = 0; k < K; ++k) {
      dmraos[k] = make_shared<Matrix>((*coeff_ * *targets[k].d1) ^ *coeff_);
      dfback_ptrs[k] = outs[k].dfback_d1->block(0)->data();
    }

    const size_t m_dim = asize * nocc_u;
    const size_t col_bytes = std::max<size_t>(1, m_dim * K * sizeof(double));
    size_t max_bs = std::max<size_t>(8, (256ULL * 1024ULL * 1024ULL) / col_bytes);
    max_bs = std::min<size_t>(max_bs, nbas);
    vector<double> dmrao_slab(nbas * K * max_bs);
    vector<double> T_tile(m_dim * K * max_bs);

    const size_t mat_elems = nbas * K * nocc_u;
    const size_t cd_elems = asize * K;
    const size_t per_th_bytes = (2 * mat_elems + cd_elems) * sizeof(double);
    int nth = std::min<int>(std::max<int>(1, static_cast<int>(resources__->max_num_threads())), static_cast<int>(nbas));
#ifdef _OPENMP
    if (omp_in_parallel()) nth = 1;
#else
    nth = 1;
#endif
    if (nth > 1 && per_th_bytes * static_cast<size_t>(nth) > 256ULL * 1024ULL * 1024ULL) {
      nth = std::max<int>(1, static_cast<int>((256ULL * 1024ULL * 1024ULL) / std::max<size_t>(1, per_th_bytes)));
    }
    vector<double> K_y3_all(static_cast<size_t>(nth) * mat_elems, 0.0);
    vector<double> Y5_all(static_cast<size_t>(nth) * mat_elems, 0.0);
    vector<double> cd_all(static_cast<size_t>(nth) * cd_elems, 0.0);

    for (size_t s0 = 0; s0 < nbas; s0 += max_bs) {
      const size_t bs = std::min<size_t>(max_bs, nbas - s0);
      for (size_t s = 0; s < bs; ++s) {
        for (size_t k = 0; k < K; ++k) {
          std::copy_n(dmraos[k]->element_ptr(0, s0 + s), nbas,
                      dmrao_slab.data() + (k + K * s) * nbas);
        }
      }
      // Stream halfjj ONCE per slab across all K targets (alpha = -0.5 absorbed here)
      dgemm_("N", "N", static_cast<int>(m_dim), static_cast<int>(K * bs), static_cast<int>(nbas),
             -0.5, hjj_ptr, static_cast<int>(m_dim),
             dmrao_slab.data(), static_cast<int>(nbas),
             0.0, T_tile.data(), static_cast<int>(m_dim));

      const bool do_par = (nth > 1 && bs > 1);
      ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
      #pragma omp parallel num_threads(nth) if (do_par)
#endif
      {
        LocalMKLGuardGrad mkl_guard(do_par);
#ifdef _OPENMP
        const int tid = do_par ? omp_get_thread_num() : 0;
#else
        const int tid = 0;
#endif
        double* K_loc = K_y3_all.data() + static_cast<size_t>(tid) * mat_elems;
        double* Y5_loc = Y5_all.data() + static_cast<size_t>(tid) * mat_elems;
        double* cd_loc = cd_all.data() + static_cast<size_t>(tid) * cd_elems;
        vector<double> dfb_pack;
        exc.run([&]() {
          if (K > 1) dfb_pack.resize(m_dim * K);
        });
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (size_t s = 0; s < bs; ++s) {
          if (exc.has_exception()) continue;
          exc.run([&]() {
            const size_t sigma = s0 + s;
            const double* df_s = df_ptr + sigma * asize * nbas;
            const double* d_s = dmrao_slab.data() + s * nbas * K;
            const double* T_s = T_tile.data() + s * m_dim * K;
            const double* dfb_s = nullptr;
            if (K == 1) {
              dfb_s = dfback_ptrs[0] + sigma * m_dim;
            } else {
              for (size_t k = 0; k < K; ++k)
                std::copy_n(dfback_ptrs[k] + sigma * m_dim, m_dim, dfb_pack.data() + k * m_dim);
              dfb_s = dfb_pack.data();
            }
            // Y3 Coulomb: cd_loc(E, k) += df_s(E, mu) * d_s(mu, k)
            dgemm_("N", "N", static_cast<int>(asize), static_cast<int>(K), static_cast<int>(nbas),
                   1.0, df_s, static_cast<int>(asize), d_s, static_cast<int>(nbas),
                   1.0, cd_loc, static_cast<int>(asize));
            // Y3 Exchange: K_loc(mu, i + k*nocc) += df_s^T * T_s
            dgemm_("T", "N", static_cast<int>(nbas), static_cast<int>(K * nocc_u), static_cast<int>(asize),
                   1.0, df_s, static_cast<int>(asize), T_s, static_cast<int>(asize),
                   1.0, K_loc, static_cast<int>(nbas));
            // Y5: Y5_loc(mu, i + k*nocc) += df_s^T * dfb_s
            dgemm_("T", "N", static_cast<int>(nbas), static_cast<int>(K * nocc_u), static_cast<int>(asize),
                   1.0, df_s, static_cast<int>(asize), dfb_s, static_cast<int>(asize),
                   1.0, Y5_loc, static_cast<int>(nbas));
          });
        }
      }
      exc.rethrow_if_any();
    }

    for (int t = 1; t < nth; ++t) {
      blas::ax_plus_y_n(1.0, K_y3_all.data() + static_cast<size_t>(t) * mat_elems, mat_elems, K_y3_all.data());
      blas::ax_plus_y_n(1.0, Y5_all.data() + static_cast<size_t>(t) * mat_elems, mat_elems, Y5_all.data());
      blas::ax_plus_y_n(1.0, cd_all.data() + static_cast<size_t>(t) * cd_elems, cd_elems, cd_all.data());
    }

    // Complete Y3 Coulomb: cd1 = data2 * cd, J_all = halfj^T * cd1 (reads halfj ONCE for all K targets)
    vector<double> cd1_all(asize * K, 0.0);
    dgemm_("N", "N", static_cast<int>(asize), static_cast<int>(K), static_cast<int>(asize),
           1.0, geom_->df()->data2()->data(), static_cast<int>(asize),
           cd_all.data(), static_cast<int>(asize),
           0.0, cd1_all.data(), static_cast<int>(asize));
    vector<double> J_all(nocc_u * nbas * K, 0.0);
    dgemm_("T", "N", static_cast<int>(nocc_u * nbas), static_cast<int>(K), static_cast<int>(asize),
           1.0, hj_ptr, static_cast<int>(asize),
           cd1_all.data(), static_cast<int>(asize),
           0.0, J_all.data(), static_cast<int>(nocc_u * nbas));
    for (size_t k = 0; k < K; ++k) {
      double* jk_k = K_y3_all.data() + k * nbas * nocc_u;
      const double* j_k = J_all.data() + k * nocc_u * nbas;
      for (size_t i = 0; i < nocc_u; ++i)
        for (size_t mu = 0; mu < nbas; ++mu)
          jk_k[mu + nbas * i] += j_k[i + nocc_u * mu];
    }

    // Batched MO transforms for Y3 and Y5
    vector<double> jk_mo_all(nmo_u * K * nocc_u, 0.0);
    vector<double> y5_mo_all(nmo_u * K * nocc_u, 0.0);
    dgemm_("T", "N", nmobasis, static_cast<int>(K * nocc_u), static_cast<int>(nbas),
           1.0, coeff_->data(), static_cast<int>(nbas),
           K_y3_all.data(), static_cast<int>(nbas),
           0.0, jk_mo_all.data(), nmobasis);
    dgemm_("T", "N", nmobasis, static_cast<int>(K * nocc_u), static_cast<int>(nbas),
           2.0, coeff_->data(), static_cast<int>(nbas),
           Y5_all.data(), static_cast<int>(nbas),
           0.0, y5_mo_all.data(), nmobasis);

    for (size_t k = 0; k < K; ++k) {
      auto tmp = make_shared<Matrix>(nmobasis, nocc);
      std::copy_n(jk_mo_all.data() + k * nmo_u * nocc_u, nmo_u * nocc_u, tmp->data());
      if (nact) *tmp *= *rdm1_occ;
      else *tmp *= 2.0;
      outs[k].yrs->add_block(2.0, 0, 0, nmobasis, nocc, tmp);
      blas::ax_plus_y_n(1.0, y5_mo_all.data() + k * nmo_u * nocc_u, nmo_u * nocc_u, outs[k].yrs->data());
    }
  }
  const double t_end = prof ? grad_now() : 0.0;

  if (prof && mpi__->rank() == 0) {
    std::printf("    * Yrs batch profile (K=%zu, s): setup=%.3f (cache=%s) Y12=%.3f Y4+dfback=%.3f fused_Y3+Y5=%.3f total=%.3f\n",
                K, t_setup - t_start, cache_hit ? "hit" : "miss",
                t_y12 - t_setup, t_y4 - t_y12, t_end - t_y4, t_end - t_start);
    std::fflush(stdout);
  }

  if (check_parity) {
    vector<YBatchOutput> seq_outs(K);
    run_seq_fallback(seq_outs);
    double max_dyrs = 0.0, max_ddf = 0.0;
    for (size_t k = 0; k < K; ++k) {
      for (size_t i = 0; i < outs[k].yrs->size(); ++i)
        max_dyrs = std::max(max_dyrs, std::fabs(outs[k].yrs->data()[i] - seq_outs[k].yrs->data()[i]));
      const auto& b0 = outs[k].dfback_d1->block(0);
      const auto& b1 = seq_outs[k].dfback_d1->block(0);
      for (size_t i = 0; i < b0->size(); ++i)
        max_ddf = std::max(max_ddf, std::fabs(b0->data()[i] - b1->data()[i]));
    }
    const bool pass = (max_dyrs < 1.0e-11 && max_ddf < 1.0e-11);
    if (mpi__->rank() == 0) {
      std::printf("Y_BATCH_CHECK targets=%zu max_dyrs=%.3e max_ddfback=%.3e pass=%d\n",
                  K, max_dyrs, max_ddf, int(pass));
      std::fflush(stdout);
    }
    if (!pass)
      throw runtime_error("Y_BATCH_CHECK failed exact parity vs sequential compute_Y");
  }
#endif
  return outs;
}


#ifdef COMPILE_SMITH
namespace {

struct PreparedCASPT2GradTarget {
  bool needs_grad = false;
  string jobtitle;
  shared_ptr<const GradInfo> gradinfo;
  double egap = 0.0;
  double energy = 0.0;
  GradContractTarget target;
  size_t orig_idx = 0;
};

PreparedCASPT2GradTarget prepare_caspt2_grad_target(
    const shared_ptr<CASPT2Grad>& task,
    const shared_ptr<const Geometry>& geom,
    const shared_ptr<const Reference>& eval_ref,
    vector<double>& dipole_out,
    const string& jobtitle,
    const shared_ptr<const GradInfo>& gradinfo) {
  PreparedCASPT2GradTarget prep;
  prep.jobtitle = jobtitle;
  prep.gradinfo = gradinfo;

  smith_opt::ScopedSmithOptGuard opt_guard(task->opt_config());
  const int istate = gradinfo->target_state();
  const int jstate = (jobtitle == "nacme") ? gradinfo->target_state2() : istate;
  ::bagel::namd::ScopedTargetKey namd_z_tgt(jobtitle, istate, jstate);

  native_csf::Context ctx;
  const bool native=native_csf::requested(task->idata()) && gradinfo->cider_eval();
  if (native) {
    ctx.table_path=task->idata()->get<string>("csf_table");
    ctx.audit=task->idata()->get<bool>("csf_audit",false);
  }
  native_csf::TargetScope scope(native ? &ctx : nullptr);
  task->compute_gradient(istate, jstate, gradinfo->nacmtype(), !gradinfo->cider_eval());

  Timer timer;

  shared_ptr<const Reference> ref = task->ref();
  auto fci = task->fci();

  const double egap = task->smith()->algo()->energy(jstate) - task->smith()->algo()->energy(istate);
  prep.egap = egap;
  prep.energy = (jobtitle == "force") ? task->energy() : 0.0;

  const int nclosed = ref->nclosed();
  const int nact = ref->nact();

  // second order density matrix
  shared_ptr<const Matrix> d1 = task->d1();
  // first order density matrices
  shared_ptr<const Matrix> d11 = task->d11();
  shared_ptr<const Dvec> cider = nact ? task->cideriv() : nullptr;

  shared_ptr<const Matrix> coeff = task->coeff();

  const int ncore = task->ncore();
  const int nocc  = ref->nocc();
  const int nmobasis = coeff->mdim();

  // d0 including core
  auto d0ms = make_shared<Matrix>(nmobasis, nmobasis);
  if (nact)
    d0ms->add_block(1.0, nclosed, nclosed, nact, nact, task->d10ms());
  if (jobtitle == "nacme") {
    d0ms->symmetrize();
  } else {
    for (int i = 0; i != nclosed; ++i)
      d0ms->element(i,i) = 2.0;
  }

  const MatView ocoeff = coeff->slice(0, nocc);

  if (jobtitle == "nacme") {
    const string tdmlabel = "Transition dipole moment between " + to_string(istate) + " - " + to_string(jstate);
    auto dtotao = make_shared<Matrix>(*coeff * (*d0ms + *d11 + *d1) ^ *coeff);
    Dipole dipole(geom, dtotao, tdmlabel);
    auto moment = dipole.compute();

    const double r2 = moment[0] * moment[0] + moment[1] * moment[1] + moment[2] * moment[2];
    const double fnm = (2.0 / 3.0) * egap * r2;

    cout << "    * Oscillator strength for transition between " << istate << " - "
      << jstate << setprecision(6) << setw(10) << fnm << " a.u." << endl << endl;
  } else {
    auto dtotao = make_shared<Matrix>(*coeff * (*d0ms + *d11 + *d1) ^ *coeff);
    Dipole dipole(geom, dtotao, "CASPT2 unrelaxed");
    dipole.compute();
  }

  if (!gradinfo->cider_eval()) {
    prep.needs_grad = false;
    return prep;
  }

  // compute Yrs (the reference DF half-transforms are target-independent and cached)
  shared_ptr<const DFHalfDist> half, halfj, halfjj;
  tie(half, halfj, halfjj) = task->half_transforms();
  shared_ptr<caspt2grad_cache::TargetCache> tcache = caspt2grad_cache::find(halfj.get());
  shared_ptr<Matrix> yrs;
  shared_ptr<const DFFullDist> fulld1; // (gamma| ir) D(ir,js)
  tie(yrs, fulld1) = task->compute_Y(half, halfj, halfjj, /*nacme=*/(jobtitle=="nacme"));

  timer.tick_print("Yrs evaluation");

  // solve CPCASSCF
  shared_ptr<Matrix> g0 = yrs;
  shared_ptr<Dvec> g1 = native ? nullptr : nact ? cider->copy() : make_shared<Dvec>(make_shared<Determinants>(), 1);

  if (jobtitle == "nacme" && (gradinfo->nacmtype()->is_full() || gradinfo->nacmtype()->is_etf())) {
    if (native) {
      g0->add_block(egap, 0, 0, nmobasis, nmobasis, *task->vd1());
      if (nact) {
        if (!ctx.source) throw logic_error("missing native CSF derivative before NACME augment_Y");
        const auto refs = ctx.reference(*ref->ciwfn()->civectors());
        const int nst = ref->nstate();
        for (int ist = 0; ist != nst; ++ist)
          for (int jst = 0; jst != nst; ++jst)
            if (ist != jst) {
              const double fac = 0.5 * (task->msrot(ist, istate) * task->msrot(jst, jstate)
                                      - task->msrot(ist, jstate) * task->msrot(jst, istate)) * egap;
              daxpy_(ctx.source->ndim(), fac, refs->element_ptr(0, ist), 1, ctx.source->element_ptr(0, jst), 1);
            }
      }
    } else {
      task->augment_Y(d0ms, g0, g1, halfj, istate, jstate, egap);
    }
  }

  timer.tick_print("Yrs non-Lagrangian terms");

  auto grad = make_shared<PairFile<Matrix, Dvec>>(g0, g1);

  shared_ptr<const Dvec> civector;
  if (nact) {
    civector = ref->ciwfn()->civectors();
  } else {
    auto civec = make_shared<Dvec>(make_shared<Determinants>(), 1);
    civec->data(0)->element(0,0) = 1.0;
    civector = civec;
  }
  shared_ptr<CPCASSCFSharedContext> z_ctx;
  if (tcache) {
    shared_ptr<const DFFullDist> fullo_seed;
    {
      lock_guard<mutex> lk(tcache->mu);
      z_ctx = tcache->z_ctx;
      fullo_seed = tcache->fullo;
    }
    if (z_ctx && fullo_seed)
      CPCASSCF::seed_shared_fullb(z_ctx, halfj, coeff, fullo_seed);
  }
  Timer ztimer;
  casopt::ScopedConfigGuard casopt_guard(task->idata());
  auto cp = make_shared<CPCASSCF>(grad, civector, halfj, ref, fci, ncore, task->smith()->algo()->info()->shift_imag(), coeff, halfjj, z_ctx);
  ztimer.tick_print("Z-CASSCF object construction");
  shared_ptr<const Matrix> zmat, xmat, smallz;
  shared_ptr<const Dvec> zvec;
  tie(zmat, zvec, xmat, smallz) = cp->solve(task->thresh(), gradinfo->maxziter(), task->dcheck(), /*xms*/!!task->dcheck());
  ztimer.tick_print("Z-CASSCF solve (nested)");

  timer.tick_print("Z-CASSCF solution");

  // form relaxed 1RDM
  // form Zd + dZ^+
  shared_ptr<const Matrix> d0sa = nact ? ref->rdm1_mat()->resize(nmobasis, nmobasis) : d0ms;
  auto dm = make_shared<Matrix>(*zmat * *d0sa + (*d0sa ^ *zmat));
  auto dtot = make_shared<Matrix>(*d0ms + *d11 + *d1 + *dm);
  if (smallz)
    *dtot += *smallz;

  // form zdensity
  shared_ptr<const RDM<1>> zrdm1;
  shared_ptr<const RDM<2>> zrdm2;
  if (nact) {
    if (native) {
      zrdm1=ctx.zrdm1;
      zrdm2=ctx.zrdm2;
    } else {
      auto detex=make_shared<Determinants>(nact,fci->nelea(),fci->neleb(),false,true);
      tie(zrdm1,zrdm2)=fci->compute_rdm12_av_from_dvec(ref->ciwfn()->civectors(),zvec,detex);
    }

    shared_ptr<Matrix> zrdm1_mat = zrdm1->rdm1_mat(nclosed, false)->resize(nmobasis, nmobasis);
    zrdm1_mat->symmetrize();
    dtot->ax_plus_y(1.0, zrdm1_mat);
  }

  // compute relaxed dipole to check
  auto dtotao = make_shared<Matrix>(*coeff * *dtot ^ *coeff);
  {
    Dipole dipole(geom, dtotao, "CASPT2 relaxed");
    dipole_out = dipole.compute();
  }

  // print relaxed density if requested
  if (gradinfo->density_print()) {
    auto density_print = make_shared<MOPrint>(gradinfo->moprint_info(), geom, eval_ref, /*is_density=*/true, make_shared<const ZMatrix>(*dtotao, 1.0));
    density_print->compute();
  }

  // xmat in the AO basis
  auto xmatao = make_shared<Matrix>(*coeff * *xmat ^ *coeff);
  shared_ptr<Matrix> qxmatao;
  if (jobtitle == "nacme") {
    auto qxmat = task->vd1()->resize(nmobasis, nmobasis);

    if (gradinfo->nacmtype()->is_full())
      qxmat->scale(egap);
    else
      qxmat->zero();

    qxmatao = make_shared<Matrix>(*coeff * *qxmat ^ *coeff);
  }

  // two-body part
  // first make occ-occ part (copy-and-paste from src/casscf/supercigrad.cc)
  shared_ptr<const DFFullDist> qij, qijd2;
  if (tcache && mpi__->size() == 1) {
    lock_guard<mutex> lk(tcache->mu);
    qij = tcache->qij;
    qijd2 = tcache->qijd2;
  }
  if (!qij) {
    qij = halfjj->compute_second_transform(ocoeff);
    if (tcache && mpi__->size() == 1) {
      lock_guard<mutex> lk(tcache->mu);
      tcache->qij = qij;
    }
  }
  shared_ptr<DFHalfDist> qri;
  {
    shared_ptr<const Matrix> ztrans = make_shared<Matrix>(*coeff * zmat->slice(0,nocc));
    if (nact) {
      RDM<2> D(*task->d20ms()+*zrdm2);
      RDM<1> dd(*task->d10ms()+*zrdm1);
      // symetrize dd (zrdm1 needs symmetrization)
      for (int i = 0; i != nact; ++i)
        for (int j = 0; j != nact; ++j)
          dd(j,i) = dd(i,j) = 0.5*(dd(j,i)+dd(i,j));
      shared_ptr<DFFullDist> qijd;
      if (jobtitle == "nacme")
        qijd = qij->apply_2rdm_tran(D, dd, nclosed, nact);
      else
        qijd = qij->apply_2rdm(D, dd, nclosed, nact);

      qijd->ax_plus_y(2.0, halfjj->compute_second_transform(ztrans)->apply_2rdm(*ref->rdm2_av(), *ref->rdm1_av(), nclosed, nact));
      qri = qijd->back_transform(ocoeff);

      if (!qijd2) {
        qijd2 = qij->apply_2rdm(*ref->rdm2_av(), *ref->rdm1_av(), nclosed, nact);
        if (tcache && mpi__->size() == 1) {
          lock_guard<mutex> lk(tcache->mu);
          tcache->qijd2 = qijd2;
        }
      }
      qri->ax_plus_y(2.0, qijd2->back_transform(ztrans));

    } else {
      if (!qijd2) {
        qijd2 = qij->apply_closed_2RDM();
        if (tcache && mpi__->size() == 1) {
          lock_guard<mutex> lk(tcache->mu);
          tcache->qijd2 = qijd2;
        }
      }
      shared_ptr<DFFullDist> qijd = qijd2->copy();
      qijd->ax_plus_y(2.0, halfjj->compute_second_transform(ztrans)->apply_closed_2RDM());
      qri = qijd->back_transform(ocoeff);

      qri->ax_plus_y(2.0, qijd2->back_transform(ztrans));
    }
  }

  // computing hyperfine coupling
  if (task->do_hyperfine()) {
    shared_ptr<Matrix> dhfcc = task->spin_density_unrelaxed();
    { // for the time being, print unrelaxed HFCC
      HyperFine hfcc(geom, dhfcc, fci->det()->nspin(), "CASPT2 unrelaxed");
      hfcc.compute();
    }
    dhfcc->ax_plus_y(1.0, task->spin_density_relax(zrdm1, zrdm2, zmat));
    HyperFine hfcc(geom, dhfcc, fci->det()->nspin(), "CASPT2 relaxed");
    hfcc.compute();
  }

  // D1 part. Reuse dfback already computed in compute_Y Y5 when available!
  {
    shared_ptr<const DFHalfDist> dfback_d1;
    if (tcache) {
      lock_guard<mutex> lk(tcache->mu);
      if (tcache->last_fullks_ptr == fulld1.get() && tcache->last_dfback) {
        dfback_d1 = std::move(tcache->last_dfback);
        tcache->last_fullks_ptr = nullptr;
      }
    }
    if (!dfback_d1)
      dfback_d1 = fulld1->apply_J()->back_transform(coeff);
    qri->ax_plus_y(2.0, dfback_d1);
  }

  // contributions from non-separable part
  shared_ptr<Matrix> qq = form_aux_2index_fast_grad(qri, halfjj, 1.0);

  // separable part: see Gyorffy appendix
  // Strictly linear in d1bas, so combine d1 + smallz into a single pass when smallz is present!
  vector<shared_ptr<const Matrix>> da;
  vector<shared_ptr<const VectorB>> ca;

  auto separable_pair = [&](shared_ptr<const Matrix> d0occ, shared_ptr<const Matrix> d1bas) {
    shared_ptr<const Matrix> d0mo;
    shared_ptr<const VectorB> cd0;
    if (tcache && mpi__->size() == 1 && nact > 0) {
      lock_guard<mutex> lk(tcache->mu);
      d0mo = tcache->d0mo;
      cd0 = tcache->cd0;
    }
    if (!d0mo || !cd0) {
      d0mo = make_shared<Matrix>(*d0occ ^ ocoeff);
      shared_ptr<const Matrix> d0ao = make_shared<Matrix>(ocoeff * *d0mo);
      cd0 = geom->df()->compute_cd(d0ao);
      if (tcache && mpi__->size() == 1 && nact > 0) {
        lock_guard<mutex> lk(tcache->mu);
        tcache->d0mo = d0mo;
        tcache->cd0 = cd0;
      }
    }
    shared_ptr<const Matrix> d1ao = make_shared<Matrix>((*coeff * *d1bas) ^ *coeff);
    shared_ptr<const VectorB> cd1 = geom->df()->compute_cd(d1ao);
    ca.push_back(cd0);
    da.push_back(d1ao);

    shared_ptr<DFHalfDist> sepd = halfjj->apply_density(d1ao);
    sepd = sepd->transform_occ(d0occ);

    qri->ax_plus_y(-1.0, sepd);
    qri->add_direct_product(cd1, d0mo, 1.0);

    *qq += (*cd0 ^ *cd1) * 2.0;
    *qq += *form_aux_2index_fast_grad(halfjj, sepd, -1.0);
    return make_tuple(cd0, d1ao);
  };

  shared_ptr<const Matrix> d0occ = d0sa->get_submatrix(0, 0, nocc, nocc);
  shared_ptr<const Matrix> d1_combined = smallz ? make_shared<Matrix>(*d1 + *smallz) : d1;
  separable_pair(d0occ, d1_combined);

  // back transform the rest
  shared_ptr<DFDist> qrs = qri->back_transform(ocoeff);
  qrs->add_direct_product(ca, da, 1.0);

  timer.tick_print("Effective densities");

  prep.needs_grad = true;
  prep.target.d = std::move(dtotao);
  prep.target.w = std::move(xmatao);
  prep.target.o = std::move(qrs);
  prep.target.o2 = std::move(qq);
  prep.target.v = std::move(qxmatao);
  return prep;
}

}  // namespace
#endif


template<>
shared_ptr<GradFile> GradEval<CASPT2Grad>::compute(const string jobtitle, shared_ptr<const GradInfo> gradinfo) {
#ifdef COMPILE_SMITH
  PreparedCASPT2GradTarget prep = prepare_caspt2_grad_target(task_, geom_, ref_, dipole_, jobtitle, gradinfo);
  if (!prep.needs_grad)
    return make_shared<GradFile>(geom_->natom());

  Timer gtimer;
  shared_ptr<GradFile> gradient = contract_gradient(prep.target.d, prep.target.w, prep.target.o, prep.target.o2, prep.target.v);

  if ((jobtitle == "nacme") && !(gradinfo->nacmtype()->is_noweight()))
    gradient->scale(1.0 / prep.egap);
  gradient->print();
  gtimer.tick_print("Gradient integral contraction");

  energy_ = (jobtitle == "force") ? prep.energy : 0.0;
  return gradient;
#else
  throw logic_error("CASPT2 gradients require SMITH-generated code. Please compile BAGEL with --enable-smith");
  return nullptr;
#endif
}


template<>
vector<shared_ptr<GradFile>> GradEval<CASPT2Grad>::compute_batch(const vector<pair<string, shared_ptr<const GradInfo>>>& jobs) {
#ifdef COMPILE_SMITH
  vector<shared_ptr<GradFile>> outs(jobs.size());
  if (jobs.empty()) return outs;

  // Hyperfine properties read single-target spin densities directly from task_
  if (task_->do_hyperfine()) {
    for (size_t idx = 0; idx < jobs.size(); ++idx)
      outs[idx] = compute(jobs[idx].first, jobs[idx].second);
    return outs;
  }

  const size_t nbas = geom_->nbasis();
  const size_t naux = geom_->naux();
  const size_t qrs_bytes = naux * nbas * nbas * sizeof(double);
  size_t ci_capture_bytes = 0;
  if (native_csf::requested(task_->idata()) && task_->ref() && task_->ref()->nact() > 0) {
    const size_t p_act = static_cast<size_t>(task_->ref()->nact()) * static_cast<size_t>(task_->ref()->nact());
    const size_t triples_act = p_act * (p_act + 1) * (p_act + 2) / 6;
    ci_capture_bytes = 3ULL * static_cast<size_t>(std::max<int>(1, task_->ref()->nstate())) * triples_act * sizeof(double);
  }
  const size_t per_target_batch_bytes = qrs_bytes + ci_capture_bytes;
  size_t max_batch_bytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;
  const auto mem_snap = ::bagel::thread_budget::query_memory_snapshot();
  if (mem_snap.available_bytes > 0)
    max_batch_bytes = std::min<size_t>(max_batch_bytes, static_cast<size_t>(mem_snap.available_bytes / 4));
  const size_t max_k = (per_target_batch_bytes > 0)
      ? std::max<size_t>(1, max_batch_bytes / per_target_batch_bytes) : std::max<size_t>(1, jobs.size());

  struct LambdaBatchGuard {
    shared_ptr<Smith> smith;
    bool active;
    LambdaBatchGuard(const shared_ptr<Smith>& s, const bool en) : smith(s), active(en) {}
    ~LambdaBatchGuard() {
      if (active && smith) smith->clear_lambda_batch_cache();
    }
    LambdaBatchGuard(const LambdaBatchGuard&) = delete;
    LambdaBatchGuard& operator=(const LambdaBatchGuard&) = delete;
  };

  struct PhaseAState {
    size_t orig_idx;
    string jobtitle;
    shared_ptr<const GradInfo> gradinfo;
    int istate;
    int jstate;
    double egap;
    double energy;
    unique_ptr<native_csf::Context> native_ctx;
    shared_ptr<const Matrix> d1;
    shared_ptr<const Matrix> d11;
    shared_ptr<const CASPT2Grad::Tensor> d2;
    shared_ptr<const RDM<1>> d10ms;
    shared_ptr<const RDM<2>> d20ms;
    shared_ptr<const Matrix> dcheck;
    shared_ptr<const Matrix> vd1;
    shared_ptr<const Dvec> cider;
    shared_ptr<Matrix> d0ms;
    PhaseAState() : orig_idx(0), istate(0), jstate(0), egap(0.0), energy(0.0) {}
  };

  auto run_3phase_chunk = [&](const vector<size_t>& chunk_idxs) {
    const size_t K = chunk_idxs.size();
    if (K == 0) return;

    smith_opt::SmithOptConfig smith_opt_cfg = task_->smith()->opt_config();
    const bool use_native = native_csf::requested(task_->idata());
    // Guard against OOB column access in native CSF NACME augmentation when extract_state trims SMITH nstates.
    if (use_native && task_->ref() && task_->ref()->nact() > 0 &&
        task_->smith() && task_->smith()->algo() && task_->smith()->algo()->info() &&
        task_->smith()->algo()->info()->ciwfn()) {
      const int smith_nstates = task_->smith()->algo()->info()->ciwfn()->nstates();
      if (smith_nstates != task_->ref()->nstate())
        throw invalid_argument("native CSF batch gradient/NACME does not support extract_state when SMITH nstates != CASSCF nstate");
    }
    const string ci_batch_mode = smith_opt_cfg.enabled ? smith_opt_cfg.ci_contract_batch : string("off");
    const bool want_ci_batch = (K >= 2) && use_native && (mpi__->size() == 1) && (ci_batch_mode != "off");
    const bool check_ci_batch = want_ci_batch && (ci_batch_mode == "check");
    // In CI check mode, disable sequential Krylov recycling across Call 1/Call 2 so any uncached/fallback
    // sequential lambda solve starts from an identical deterministic state on both passes.
    if (check_ci_batch)
      smith_opt_cfg.lambda_recycle = false;
    smith_opt::ScopedSmithOptGuard opt_guard(smith_opt_cfg);

    // ===================== PHASE A1: Batched PT2_Lam + per-target lightweight SMITH tensors =====================
    vector<pair<int, int>> batch_pairs;
    batch_pairs.reserve(K);
    for (size_t k = 0; k < K; ++k) {
      const size_t idx = chunk_idxs[k];
      const string& jt = jobs[idx].first;
      const auto& gi = jobs[idx].second;
      const int ist = gi->target_state();
      const int jst = (jt == "nacme") ? gi->target_state2() : ist;
      batch_pairs.emplace_back(ist, jst);
    }

    struct CheckRefTarget {
      bool valid = false;
      shared_ptr<const Matrix> d1;
      shared_ptr<const Matrix> dcheck;
      shared_ptr<const Matrix> source;
    };
    vector<CheckRefTarget> check_refs(check_ci_batch ? K : 0);
    unique_ptr<SMITH::MSCASPT2::DeferredFusedBatch> ci_batch;
    if (want_ci_batch) {
      ci_batch.reset(new SMITH::MSCASPT2::DeferredFusedBatch(K, check_ci_batch, task_->ref()->nstate()));
    }

    vector<PhaseAState> states(K);
    {
      LambdaBatchGuard lam_guard(task_->smith(), K >= 2);
      if (K >= 2) {
        if (check_ci_batch) {
          // Consecutively duplicate each target (including when lambda_batch=="check") so check-mode
          // Call 1 (deferred) and Call 2 (scalar ref) consume the bit-identical cached lambda solution.
          vector<pair<int, int>> lambda_pairs;
          lambda_pairs.reserve(2 * K);
          for (size_t k = 0; k < K; ++k) {
            lambda_pairs.push_back(batch_pairs[k]);
            lambda_pairs.push_back(batch_pairs[k]);
          }
          task_->smith()->precompute_lambda_batch(lambda_pairs);
        } else {
          task_->smith()->precompute_lambda_batch(batch_pairs);
        }
      }

      SMITH::MSCASPT2::ScopedDeferredFusedBatch ci_batch_scope(ci_batch.get());
      for (size_t k = 0; k < K; ++k) {
        const size_t idx = chunk_idxs[k];
        PhaseAState& st = states[k];
        st.orig_idx = idx;
        st.jobtitle = jobs[idx].first;
        st.gradinfo = jobs[idx].second;
        st.istate = batch_pairs[k].first;
        st.jstate = batch_pairs[k].second;

        ::bagel::namd::ScopedTargetKey namd_tgt(st.jobtitle, st.istate, st.jstate);
        if (use_native) {
          st.native_ctx.reset(new native_csf::Context());
          st.native_ctx->table_path = task_->idata()->get<string>("csf_table");
          st.native_ctx->audit = task_->idata()->get<bool>("csf_audit", false);
        }
        {
          native_csf::TargetScope nat_scope(st.native_ctx.get());
          if (ci_batch) {
            ci_batch->set_current_slot(k);
            ci_batch->set_capture_mode(/*defer_capture=*/true, /*record_scalar_ref=*/false);
          }
          task_->compute_gradient(st.istate, st.jstate, st.gradinfo->nacmtype(), /*nocider=*/false);
        }

        shared_ptr<const Reference> ref = task_->ref();
        const int nclosed = ref->nclosed();
        const int nact = ref->nact();
        shared_ptr<const Matrix> coeff = task_->coeff();
        const int nmobasis = coeff->mdim();

        st.egap = task_->smith()->algo()->energy(st.jstate) - task_->smith()->algo()->energy(st.istate);
        st.energy = (st.jobtitle == "force") ? task_->energy() : 0.0;
        st.d1 = task_->d1();
        st.d11 = task_->d11();
        st.d2 = task_->d2();
        st.d10ms = task_->d10ms();
        st.d20ms = task_->d20ms();
        st.dcheck = task_->dcheck();
        if (st.jobtitle == "nacme")
          st.vd1 = task_->vd1();
        if (nact && !use_native)
          st.cider = task_->cideriv();

        st.d0ms = make_shared<Matrix>(nmobasis, nmobasis);
        if (nact)
          st.d0ms->add_block(1.0, nclosed, nclosed, nact, nact, st.d10ms);
        if (st.jobtitle == "nacme") {
          st.d0ms->symmetrize();
        } else {
          for (int i = 0; i != nclosed; ++i)
            st.d0ms->element(i, i) = 2.0;
        }

        // In check mode, immediately run the independent unsplit reference pass while lambda_batch_cache is live.
        if (check_ci_batch && ci_batch && ci_batch->slot_captured(k)) {
          unique_ptr<native_csf::Context> ref_ctx(new native_csf::Context());
          ref_ctx->table_path = task_->idata()->get<string>("csf_table");
          ref_ctx->audit = false;
          native_csf::TargetScope ref_scope(ref_ctx.get());
          ci_batch->set_current_slot(k);
          ci_batch->set_capture_mode(/*defer_capture=*/false, /*record_scalar_ref=*/true);
          task_->compute_gradient(st.istate, st.jstate, st.gradinfo->nacmtype(), /*nocider=*/false);
          check_refs[k].valid = true;
          check_refs[k].d1 = task_->d1();
          check_refs[k].dcheck = task_->dcheck();
          check_refs[k].source = ref_ctx->source;
        }
      }
    } // LambdaBatchGuard releases lambda_batch_cache RMA memory BEFORE Phase A2 starts!

    // ===================== PHASE A2: Batched Fused direct4 + CI_contr + exact affine patch =====================
    if (ci_batch && ci_batch->captured_count() > 0) {
      Timer a2_patch_timer;
      SMITH::MSCASPT2::FusedBatchSharedRef shared_ref;
      vector<SMITH::MSCASPT2::FusedBatchTargetOutput> batch_outs = ci_batch->execute(shared_ref);

      if (!shared_ref.info || shared_ref.nact == 0 || shared_ref.nstates <= 0 || shared_ref.rows == 0)
        throw logic_error("invalid shared reference metadata returned from batched Fused direct4 + CI_contr");

      shared_ptr<const Reference> ref_xms = shared_ref.info->ref();
      shared_ptr<const Matrix> coeff = task_->coeff();
      const int nclosed_full = shared_ref.info->nclosed();
      const int nact = static_cast<int>(shared_ref.nact);
      const int nstates = shared_ref.nstates;
      const int rows = static_cast<int>(shared_ref.rows);
      const MatView acoeff = coeff->slice(nclosed_full, nclosed_full + nact);

      auto focksub_gen = [&](shared_ptr<const Matrix> moden, const MatView cview, const bool add) {
        shared_ptr<const Matrix> jop = ref_xms->geom()->df()->compute_Jop(make_shared<Matrix>(cview * *moden ^ cview));
        auto out = make_shared<Matrix>(acoeff % (add ? (*ref_xms->hcore() + *jop) : *jop) * acoeff);
        shared_ptr<const DFFullDist> full = ref_xms->geom()->df()->compute_half_transform(acoeff)->apply_J()->compute_second_transform(cview)->swap();
        shared_ptr<DFFullDist> full2 = full->copy();
        full2 = full2->transform_occ1(moden);
        *out += *full->form_2index(full2, -0.5);
        return out;
      };

      shared_ptr<const Matrix> fock_act_full = shared_ref.xmsmat
          ? focksub_gen(ref_xms->rdm1_mat(), coeff->slice(0, ref_xms->nocc()), true)
          : nullptr;
      shared_ptr<const DFFullDist> full_act =
          ref_xms->geom()->df()->compute_half_transform(acoeff)->apply_J()->compute_second_transform(acoeff)->swap();
      auto focksub_act = [&](shared_ptr<const Matrix> moden_act) {
        shared_ptr<const Matrix> jop = ref_xms->geom()->df()->compute_Jop(make_shared<Matrix>(acoeff * *moden_act ^ acoeff));
        auto out = make_shared<Matrix>(acoeff % *jop * acoeff);
        shared_ptr<DFFullDist> full2 = full_act->copy();
        full2 = full2->transform_occ1(moden_act);
        *out += *full_act->form_2index(full2, -0.5);
        return out;
      };

      double fock_act_max = 0.0;
      if (fock_act_full) {
        for (size_t i = 0; i < fock_act_full->size(); ++i)
          fock_act_max = std::max(fock_act_max, std::fabs(fock_act_full->data()[i]));
      }
      string first_affine_err;
      vector<bool> patched(K, false);
      for (const auto& out : batch_outs) {
        if (!out.captured) continue;
        const size_t k = out.slot;
        PhaseAState& st = states[k];
        if (!st.native_ctx || !st.native_ctx->source)
          throw logic_error("missing native CSF source placeholder before Phase A2 affine patch");

        Matrix delta_source(*out.ci_raw);
        if (out.has_direct4 && out.d4_act_sym) {
          const bool sync_task_d1 = (!check_ci_batch && st.d1 && task_->d1() && st.d1.get() == task_->d1().get());
          auto d1_mut = st.d1->copy();
          d1_mut->add_block(1.0, nclosed_full, nclosed_full, nact, nact, out.d4_act_sym);
          if (sync_task_d1)
            const_pointer_cast<Matrix>(task_->d1())->add_block(1.0, nclosed_full, nclosed_full, nact, nact, out.d4_act_sym);
          st.d1 = std::move(d1_mut);

          shared_ptr<const Matrix> dgd2 = focksub_act(out.d4_act_sym);
          if (check_ci_batch) {
            const int ncore_s = shared_ref.info->ncore();
            const int nact_off = nclosed_full - ncore_s;
            const int nmo_nc = coeff->mdim() - ncore_s;
            auto d4_full = make_shared<Matrix>(nmo_nc, nmo_nc);
            d4_full->add_block(1.0, nact_off, nact_off, nact, nact, out.d4_act_sym);
            shared_ptr<const Matrix> gd2_ref = focksub_gen(d4_full, coeff->slice(ncore_s, coeff->mdim()), false);
            double max_fg = 0.0;
            for (size_t i = 0; i < gd2_ref->size(); ++i) {
              const double a = dgd2->data()[i], b = gd2_ref->data()[i];
              if (!std::isfinite(a) || !std::isfinite(b))
                throw runtime_error("CI_CONTRACT_BATCH_CHECK failed: non-finite focksub_act entry");
              max_fg = std::max(max_fg, std::fabs(a - b));
            }
            if (max_fg > 1.0e-13) {
              ostringstream oss;
              oss << "CI_CONTRACT_BATCH_CHECK failed: focksub_act vs focksub_full diff=" << scientific << max_fg << " > 1e-13";
              throw runtime_error(oss.str());
            }
          }
          const Matrix op_gd2(*dgd2 * (1.0 / static_cast<double>(nstates)));
          for (int ist = 0; ist < nstates; ++ist) {
            dgemv_("N", rows, nact * nact, 2.0, shared_ref.first_ptrs[static_cast<size_t>(ist)], rows,
                   op_gd2.data(), 1, 1.0, delta_source.element_ptr(0, ist), 1);
          }
        }

        if (shared_ref.xmsmat) {
          Matrix dwmn(nstates, nstates);
          auto ddc = make_shared<Matrix>(nact, nact);
          for (int i = 0; i < nstates; ++i) {
            for (int j = 0; j < i; ++j) {
              const double dcy =
                  ddot_(rows, shared_ref.c_ptrs[static_cast<size_t>(j)], 1, delta_source.element_ptr(0, i), 1)
                - ddot_(rows, shared_ref.c_ptrs[static_cast<size_t>(i)], 1, delta_source.element_ptr(0, j), 1);
              const double de = shared_ref.e0all[static_cast<size_t>(j)] - shared_ref.e0all[static_cast<size_t>(i)];
              const double w = (std::fabs(de) > 1.0e-12) ? (-0.5 * dcy / de) : 0.0;
              dwmn(j, i) = w;
              dwmn(i, j) = w;
              ddc->ax_plus_y(w, *shared_ref.rdm1_xms[static_cast<size_t>(j) * nstates + i]);
              ddc->ax_plus_y(w, *shared_ref.rdm1_xms[static_cast<size_t>(i) * nstates + j]);
            }
          }
          const bool sync_task_dcheck = (!check_ci_batch && st.dcheck && task_->dcheck() && st.dcheck.get() == task_->dcheck().get());
          auto dcheck_mut = st.dcheck ? st.dcheck->copy() : make_shared<Matrix>(ref_xms->nocc(), ref_xms->nocc());
          dcheck_mut->add_block(1.0, nclosed_full, nclosed_full, nact, nact, ddc);
          if (sync_task_dcheck)
            const_pointer_cast<Matrix>(task_->dcheck())->add_block(1.0, nclosed_full, nclosed_full, nact, nact, ddc);
          st.dcheck = std::move(dcheck_mut);

          shared_ptr<const Matrix> dgdc = focksub_act(ddc);
          for (int ist = 0; ist < nstates; ++ist) {
            for (int jst = 0; jst < nstates; ++jst) {
              Matrix op(*fock_act_full * dwmn(jst, ist));
              if (ist == jst)
                op += *dgdc * (1.0 / static_cast<double>(nstates)) * 0.5;
              dgemv_("N", rows, nact * nact, 2.0, shared_ref.first_ptrs[static_cast<size_t>(ist)], rows,
                     op.data(), 1, 1.0, delta_source.element_ptr(0, jst), 1);
            }
          }
          Matrix delta_rot(delta_source ^ *shared_ref.xmsmat);
          *st.native_ctx->source += delta_rot;
        } else {
          *st.native_ctx->source += delta_source;
        }
        patched[k] = true;

        if (check_ci_batch && check_refs[k].valid) {
          auto max_mat_diff_ref = [](const shared_ptr<const Matrix>& a, const shared_ptr<const Matrix>& b,
                                     const char* lbl, double& ref_max_out) -> double {
            ref_max_out = 0.0;
            if (!a && !b) return 0.0;
            if (!a || !b || a->ndim() != b->ndim() || a->mdim() != b->mdim())
              throw runtime_error(string("CI_CONTRACT_BATCH_AFFINE_CHECK failed: shape mismatch for ") + lbl);
            double md = 0.0, rm = 0.0;
            for (size_t i = 0; i < a->size(); ++i) {
              const double va = a->data()[i], vb = b->data()[i];
              if (!std::isfinite(va) || !std::isfinite(vb))
                throw runtime_error(string("CI_CONTRACT_BATCH_AFFINE_CHECK failed: non-finite ") + lbl);
              md = std::max(md, std::fabs(va - vb));
              rm = std::max(rm, std::fabs(vb));
            }
            ref_max_out = rm;
            return md;
          };
          double ref_d1_max = 0.0, ref_dc_max = 0.0, ref_src_max = 0.0;
          const double max_dd1 = max_mat_diff_ref(st.d1, check_refs[k].d1, "d1", ref_d1_max);
          const double max_ddcheck = max_mat_diff_ref(st.dcheck, check_refs[k].dcheck, "dcheck", ref_dc_max);
          const double max_dsrc = max_mat_diff_ref(st.native_ctx->source, check_refs[k].source, "source", ref_src_max);

          // Exact linear error-propagation bounds for split XMS postprocessing:
          //   dwmn_err ~ O(cy_eps / min_de0), src_err ~ O(2 * nact * ||fock_act|| * dwmn_err)
          const double d1_tol = 1.0e-13 * std::max<double>(1.0, ref_d1_max);
          const double de0_eff = std::max<double>(1.0e-4, shared_ref.min_de0);
          const double cy_eps = 1.0e-13 * std::max<double>(1.0, 0.01 * ref_src_max);
          const double dcheck_tol = shared_ref.xmsmat
              ? std::min<double>(1.0e-9, std::max<double>(1.0e-13, cy_eps / de0_eff))
              : 1.0e-13;
          const double fock_amp = shared_ref.xmsmat
              ? (1.0 + 2.0 * static_cast<double>(nact) * std::max<double>(1.0, fock_act_max))
              : 1.0;
          const double src_tol = std::min<double>(
              1.0e-8,
              std::max<double>(1.0e-13 * std::max<double>(1.0, ref_src_max), fock_amp * dcheck_tol));
          const bool ok = (max_dd1 <= d1_tol) && (max_ddcheck <= dcheck_tol) && (max_dsrc <= src_tol);
          ostringstream oss;
          oss << "CI_CONTRACT_BATCH_AFFINE_CHECK slot=" << k
              << scientific << setprecision(3)
              << " max_dd1=" << max_dd1 << " (tol=" << d1_tol << ")"
              << " max_ddcheck=" << max_ddcheck << " (ref=" << ref_dc_max << " tol=" << dcheck_tol << ")"
              << " max_dsrc=" << max_dsrc << " (ref=" << ref_src_max << " tol=" << src_tol << ")"
              << " min_de0=" << shared_ref.min_de0
              << (ok ? " PASS" : " FAIL");
          cout << oss.str() << endl;
          if (!ok && first_affine_err.empty()) first_affine_err = oss.str();
        }
      }
      if (!first_affine_err.empty())
        throw runtime_error(first_affine_err);

      for (size_t k = 0; k < K; ++k) {
        if (ci_batch->slot_captured(k) && !patched[k])
          throw logic_error("deferred CI slot was captured in Phase A1 but not patched in Phase A2");
      }
      a2_patch_timer.tick_print("Phase A2 affine postprocessing patch");
    }
    ci_batch.reset();
    check_refs.clear();

    // Unrelaxed dipoles / transition dipoles evaluated AFTER Phase A2 patches st.d1.
    {
      shared_ptr<const Matrix> coeff = task_->coeff();
      for (size_t k = 0; k < K; ++k) {
        const PhaseAState& st = states[k];
        if (st.jobtitle == "nacme") {
          const string tdmlabel = "Transition dipole moment between " + to_string(st.istate) + " - " + to_string(st.jstate);
          auto dtotao = make_shared<Matrix>(*coeff * (*st.d0ms + *st.d11 + *st.d1) ^ *coeff);
          Dipole dipole(geom_, dtotao, tdmlabel);
          auto moment = dipole.compute();
          const double r2 = moment[0] * moment[0] + moment[1] * moment[1] + moment[2] * moment[2];
          const double fnm = (2.0 / 3.0) * st.egap * r2;
          cout << "    * Oscillator strength for transition between " << st.istate << " - "
               << st.jstate << setprecision(6) << setw(10) << fnm << " a.u." << endl << endl;
        } else {
          auto dtotao = make_shared<Matrix>(*coeff * (*st.d0ms + *st.d11 + *st.d1) ^ *coeff);
          Dipole dipole(geom_, dtotao, "CASPT2 unrelaxed");
          dipole.compute();
        }
      }
    }

    // ===================== PHASE B: Batched Yrs + Block-FGMRES Z-CASSCF + Effective Densities =====================
    Timer timer;
    shared_ptr<const Reference> ref = task_->ref();
    auto fci = task_->fci();
    shared_ptr<const Matrix> coeff = task_->coeff();
    const int nclosed = ref->nclosed();
    const int nact = ref->nact();
    const int ncore = task_->ncore();
    const int nocc = ref->nocc();
    const int nmobasis = coeff->mdim();
    const MatView ocoeff = coeff->slice(0, nocc);

    shared_ptr<const DFHalfDist> half, halfj, halfjj;
    tie(half, halfj, halfjj) = task_->half_transforms();
    shared_ptr<caspt2grad_cache::TargetCache> tcache = caspt2grad_cache::find(halfj.get());

    casopt::ScopedConfigGuard casopt_guard(task_->idata());
    const string z_batch_mode = casopt::active_config().enabled ? casopt::active_config().z_batch : string("off");

    vector<CASPT2Grad::YBatchInput> y_inputs(K);
    for (size_t k = 0; k < K; ++k) {
      y_inputs[k].nacme = (states[k].jobtitle == "nacme");
      y_inputs[k].d1 = states[k].d1;
      y_inputs[k].d11 = states[k].d11;
      y_inputs[k].d2 = states[k].d2;
      y_inputs[k].d10ms = states[k].d10ms;
      y_inputs[k].d20ms = states[k].d20ms;
    }
    vector<CASPT2Grad::YBatchOutput> y_outs = task_->compute_Y_batch(
        half, halfj, halfjj, y_inputs, /*check_parity=*/(z_batch_mode == "check"));

    // Release SMITH d2_ RMA tensors immediately before Z-CASSCF and qrs assembly
    for (size_t k = 0; k < K; ++k) {
      states[k].d2.reset();
      y_inputs[k].d2.reset();
    }
    timer.tick_print("Yrs evaluation");

    // Non-Lagrangian NACME augment_Y terms (strictly using per-target states[k].vd1)
    vector<ZBatchTarget> z_targets(K);
    for (size_t k = 0; k < K; ++k) {
      PhaseAState& st = states[k];
      shared_ptr<Matrix> g0 = y_outs[k].yrs;
      shared_ptr<Dvec> g1 = use_native ? nullptr : (nact ? st.cider->copy() : make_shared<Dvec>(make_shared<Determinants>(), 1));
      if (st.jobtitle == "nacme" && (st.gradinfo->nacmtype()->is_full() || st.gradinfo->nacmtype()->is_etf())) {
        g0->add_block(st.egap, 0, 0, nmobasis, nmobasis, *st.vd1);
        if (nact) {
          if (use_native) {
            if (!st.native_ctx || !st.native_ctx->source)
              throw logic_error("missing native CSF derivative before NACME augment_Y");
            const auto refs = st.native_ctx->reference(*ref->ciwfn()->civectors());
            const int nst = ref->nstate();
            if (static_cast<int>(st.native_ctx->source->mdim()) != nst || task_->nstates() != nst)
              throw logic_error("native CSF derivative column count does not match CASSCF nstate");
            for (int ist = 0; ist != nst; ++ist)
              for (int jst = 0; jst != nst; ++jst)
                if (ist != jst) {
                  const double fac = 0.5 * (task_->msrot(ist, st.istate) * task_->msrot(jst, st.jstate)
                                          - task_->msrot(ist, st.jstate) * task_->msrot(jst, st.istate)) * st.egap;
                  daxpy_(st.native_ctx->source->ndim(), fac, refs->element_ptr(0, ist), 1, st.native_ctx->source->element_ptr(0, jst), 1);
                }
          } else {
            const int nst = task_->nstates();
            for (int ist = 0; ist != nst; ++ist)
              for (int jst = 0; jst != nst; ++jst)
                if (ist != jst) {
                  const double fac = 0.5 * (task_->msrot(ist, st.istate) * task_->msrot(jst, st.jstate)
                                          - task_->msrot(ist, st.jstate) * task_->msrot(jst, st.istate)) * st.egap;
                  g1->data(jst)->ax_plus_y(fac, fci->civectors()->data(ist));
                }
          }
        }
      }
      z_targets[k].grad = make_shared<PairFile<Matrix, Dvec>>(g0, g1);
      z_targets[k].additional_den = st.dcheck;
      z_targets[k].native_ctx = st.native_ctx.get();
      z_targets[k].project_all = static_cast<bool>(st.dcheck);
      z_targets[k].thresh = task_->thresh();
      z_targets[k].maxiter = st.gradinfo->maxziter();
      z_targets[k].namd_jobtitle = st.jobtitle;
      z_targets[k].namd_istate = st.istate;
      z_targets[k].namd_jstate = st.jstate;
    }
    timer.tick_print("Yrs non-Lagrangian terms");

    shared_ptr<const Dvec> civector;
    if (nact) {
      civector = ref->ciwfn()->civectors();
    } else {
      auto civec = make_shared<Dvec>(make_shared<Determinants>(), 1);
      civec->data(0)->element(0, 0) = 1.0;
      civector = civec;
    }
    shared_ptr<CPCASSCFSharedContext> z_ctx;
    if (tcache) {
      shared_ptr<const DFFullDist> fullo_seed;
      {
        lock_guard<mutex> lk(tcache->mu);
        z_ctx = tcache->z_ctx;
        fullo_seed = tcache->fullo;
      }
      if (z_ctx && fullo_seed)
        CPCASSCF::seed_shared_fullb(z_ctx, halfj, coeff, fullo_seed);
    }

    Timer ztimer;
    auto cp = make_shared<CPCASSCF>(z_targets[0].grad, civector, halfj, ref, fci, ncore,
                                    task_->smith()->algo()->info()->shift_imag(), coeff, halfjj, z_ctx);
    ztimer.tick_print("Z-CASSCF object construction");
    vector<ZBatchResult> z_results = cp->solve_batch(z_targets, z_batch_mode);
    ztimer.tick_print("Z-CASSCF solve (nested)");
    timer.tick_print("Z-CASSCF solution");

    // Effective densities for each target in the chunk
    shared_ptr<const DFFullDist> qij, qijd2;
    if (tcache && mpi__->size() == 1) {
      lock_guard<mutex> lk(tcache->mu);
      qij = tcache->qij;
      qijd2 = tcache->qijd2;
    }
    if (!qij) {
      qij = halfjj->compute_second_transform(ocoeff);
      if (tcache && mpi__->size() == 1) {
        lock_guard<mutex> lk(tcache->mu);
        tcache->qij = qij;
      }
    }

    vector<GradContractTarget> ctargets(K);
    for (size_t k = 0; k < K; ++k) {
      PhaseAState& st = states[k];
      const ZBatchResult& zr = z_results[k];
      shared_ptr<const Matrix> zmat = zr.zmat;
      shared_ptr<const Dvec> zvec = zr.zvec;
      shared_ptr<const Matrix> xmat = zr.xmat;
      shared_ptr<const Matrix> smallz = zr.smallz;

      shared_ptr<const Matrix> d0sa = nact ? ref->rdm1_mat()->resize(nmobasis, nmobasis) : st.d0ms;
      auto dm = make_shared<Matrix>(*zmat * *d0sa + (*d0sa ^ *zmat));
      auto dtot = make_shared<Matrix>(*st.d0ms + *st.d11 + *st.d1 + *dm);
      if (smallz) *dtot += *smallz;

      shared_ptr<const RDM<1>> zrdm1;
      shared_ptr<const RDM<2>> zrdm2;
      if (nact) {
        if (use_native) {
          zrdm1 = zr.zrdm1;
          zrdm2 = zr.zrdm2;
        } else {
          auto detex = make_shared<Determinants>(nact, fci->nelea(), fci->neleb(), false, true);
          tie(zrdm1, zrdm2) = fci->compute_rdm12_av_from_dvec(ref->ciwfn()->civectors(), zvec, detex);
        }
        shared_ptr<Matrix> zrdm1_mat = zrdm1->rdm1_mat(nclosed, false)->resize(nmobasis, nmobasis);
        zrdm1_mat->symmetrize();
        dtot->ax_plus_y(1.0, zrdm1_mat);
      }

      auto dtotao = make_shared<Matrix>(*coeff * *dtot ^ *coeff);
      {
        Dipole dipole(geom_, dtotao, "CASPT2 relaxed");
        dipole_ = dipole.compute();
      }
      if (st.gradinfo->density_print()) {
        auto density_print = make_shared<MOPrint>(st.gradinfo->moprint_info(), geom_, ref_, /*is_density=*/true, make_shared<const ZMatrix>(*dtotao, 1.0));
        density_print->compute();
      }

      auto xmatao = make_shared<Matrix>(*coeff * *xmat ^ *coeff);
      shared_ptr<Matrix> qxmatao;
      if (st.jobtitle == "nacme") {
        auto qxmat = st.vd1->resize(nmobasis, nmobasis);
        if (st.gradinfo->nacmtype()->is_full()) qxmat->scale(st.egap);
        else qxmat->zero();
        qxmatao = make_shared<Matrix>(*coeff * *qxmat ^ *coeff);
      }

      shared_ptr<DFHalfDist> qri;
      {
        shared_ptr<const Matrix> ztrans = make_shared<Matrix>(*coeff * zmat->slice(0, nocc));
        if (nact) {
          RDM<2> D(*st.d20ms + *zrdm2);
          RDM<1> dd(*st.d10ms + *zrdm1);
          for (int i = 0; i != nact; ++i)
            for (int j = 0; j != nact; ++j)
              dd(j, i) = dd(i, j) = 0.5 * (dd(j, i) + dd(i, j));
          shared_ptr<DFFullDist> qijd = (st.jobtitle == "nacme")
              ? qij->apply_2rdm_tran(D, dd, nclosed, nact)
              : qij->apply_2rdm(D, dd, nclosed, nact);
          qijd->ax_plus_y(2.0, halfjj->compute_second_transform(ztrans)->apply_2rdm(*ref->rdm2_av(), *ref->rdm1_av(), nclosed, nact));
          qri = qijd->back_transform(ocoeff);
          if (!qijd2) {
            qijd2 = qij->apply_2rdm(*ref->rdm2_av(), *ref->rdm1_av(), nclosed, nact);
            if (tcache && mpi__->size() == 1) {
              lock_guard<mutex> lk(tcache->mu);
              tcache->qijd2 = qijd2;
            }
          }
          qri->ax_plus_y(2.0, qijd2->back_transform(ztrans));
        } else {
          if (!qijd2) {
            qijd2 = qij->apply_closed_2RDM();
            if (tcache && mpi__->size() == 1) {
              lock_guard<mutex> lk(tcache->mu);
              tcache->qijd2 = qijd2;
            }
          }
          shared_ptr<DFFullDist> qijd = qijd2->copy();
          qijd->ax_plus_y(2.0, halfjj->compute_second_transform(ztrans)->apply_closed_2RDM());
          qri = qijd->back_transform(ocoeff);
          qri->ax_plus_y(2.0, qijd2->back_transform(ztrans));
        }
      }

      if (y_outs[k].dfback_d1) {
        qri->ax_plus_y(2.0, y_outs[k].dfback_d1);
        y_outs[k].dfback_d1.reset();
      } else if (y_outs[k].fulld1) {
        qri->ax_plus_y(2.0, y_outs[k].fulld1->apply_J()->back_transform(coeff));
        y_outs[k].fulld1.reset();
      }

      shared_ptr<Matrix> qq = form_aux_2index_fast_grad(qri, halfjj, 1.0);
      vector<shared_ptr<const Matrix>> da;
      vector<shared_ptr<const VectorB>> ca;
      {
        shared_ptr<const Matrix> d0occ = d0sa->get_submatrix(0, 0, nocc, nocc);
        shared_ptr<const Matrix> d1_combined = smallz ? make_shared<Matrix>(*st.d1 + *smallz) : st.d1;
        shared_ptr<const Matrix> d0mo;
        shared_ptr<const VectorB> cd0;
        if (tcache && mpi__->size() == 1 && nact > 0) {
          lock_guard<mutex> lk(tcache->mu);
          d0mo = tcache->d0mo;
          cd0 = tcache->cd0;
        }
        if (!d0mo || !cd0) {
          d0mo = make_shared<Matrix>(*d0occ ^ ocoeff);
          shared_ptr<const Matrix> d0ao = make_shared<Matrix>(ocoeff * *d0mo);
          cd0 = geom_->df()->compute_cd(d0ao);
          if (tcache && mpi__->size() == 1 && nact > 0) {
            lock_guard<mutex> lk(tcache->mu);
            tcache->d0mo = d0mo;
            tcache->cd0 = cd0;
          }
        }
        shared_ptr<const Matrix> d1ao = make_shared<Matrix>((*coeff * *d1_combined) ^ *coeff);
        shared_ptr<const VectorB> cd1 = geom_->df()->compute_cd(d1ao);
        ca.push_back(cd0);
        da.push_back(d1ao);

        shared_ptr<DFHalfDist> sepd = halfjj->apply_density(d1ao);
        sepd = sepd->transform_occ(d0occ);
        qri->ax_plus_y(-1.0, sepd);
        qri->add_direct_product(cd1, d0mo, 1.0);
        *qq += (*cd0 ^ *cd1) * 2.0;
        *qq += *form_aux_2index_fast_grad(halfjj, sepd, -1.0);
      }

      shared_ptr<DFDist> qrs = qri->back_transform(ocoeff);
      qrs->add_direct_product(ca, da, 1.0);

      ctargets[k].d = std::move(dtotao);
      ctargets[k].w = std::move(xmatao);
      ctargets[k].o = std::move(qrs);
      ctargets[k].o2 = std::move(qq);
      ctargets[k].v = std::move(qxmatao);
    }
    timer.tick_print("Effective densities");

    // ===================== PHASE C: Single-Pass Multi-Target GradInt =====================
    Timer gtimer;
    if (K > 1 && mpi__->rank() == 0)
      cout << "    * GradInt multi-target batch: contracting " << K << " targets in single integral pass" << endl;
    vector<shared_ptr<GradFile>> grads = contract_gradient_batch(ctargets);
    for (size_t k = 0; k < K; ++k) {
      const PhaseAState& st = states[k];
      if ((st.jobtitle == "nacme") && !(st.gradinfo->nacmtype()->is_noweight()))
        grads[k]->scale(1.0 / st.egap);
      grads[k]->print();
      energy_ = (st.jobtitle == "force") ? st.energy : 0.0;
      outs[st.orig_idx] = grads[k];
    }
    gtimer.tick_print("Gradient integral contraction");
  };

  vector<size_t> pending_idxs;
  for (size_t idx = 0; idx < jobs.size(); ++idx) {
    const string& jobtitle = jobs[idx].first;
    const shared_ptr<const GradInfo>& gradinfo = jobs[idx].second;
    if (!gradinfo->cider_eval()) {
      if (!pending_idxs.empty()) {
        run_3phase_chunk(pending_idxs);
        pending_idxs.clear();
      }
      outs[idx] = compute(jobtitle, gradinfo);
      continue;
    }
    pending_idxs.push_back(idx);
    if (pending_idxs.size() >= max_k) {
      run_3phase_chunk(pending_idxs);
      pending_idxs.clear();
    }
  }
  if (!pending_idxs.empty()) {
    run_3phase_chunk(pending_idxs);
    pending_idxs.clear();
  }
  return outs;
#else
  throw logic_error("CASPT2 gradients require SMITH-generated code. Please compile BAGEL with --enable-smith");
  return vector<shared_ptr<GradFile>>();
#endif
}
