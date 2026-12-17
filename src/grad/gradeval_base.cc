//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: gradeval_base.cc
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


#include <bagel_config.h>
#include <algorithm>
#include <array>
#include <numeric>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef HAVE_MKL_H
#include "mkl_service.h"
#endif
#include <src/grad/gradeval_base.h>
#include <src/grad/dkhgrad.h>
#include <src/integral/rys/gradbatch.h>
#include <src/integral/rys/gnaibatch.h>
#include <src/integral/os/goverlapbatch.h>
#include <src/integral/os/gkineticbatch.h>
#ifdef LIBINT_INTERFACE
#include <src/integral/libint/glibint.h>
#endif
#include <src/util/taskqueue.h>
#include <src/util/parallel/resources.h>
#include <src/util/parallel/mpi_interface.h>
#include <src/util/parallel/thread_budget.h>

using namespace std;
using namespace bagel;

namespace {

struct GradMKLGuard {
  bool active = false;
  int prev = 0;
  explicit GradMKLGuard(const bool enable) : active(enable) {
#ifdef HAVE_MKL_H
    if (active) prev = mkl_set_num_threads_local(1);
#endif
  }
  ~GradMKLGuard() {
#ifdef HAVE_MKL_H
    if (active) mkl_set_num_threads_local(prev);
#endif
  }
  GradMKLGuard(const GradMKLGuard&) = delete;
  GradMKLGuard& operator=(const GradMKLGuard&) = delete;
};

}  // namespace

vector<shared_ptr<GradFile>> GradEval_base::contract_gradient_batch(const vector<GradContractTarget>& targets) {
  vector<shared_ptr<GradFile>> outs;
  if (targets.empty()) return outs;

  const size_t ntarget = targets.size();
  const int natom = geom_->natom();
  const size_t nbas = geom_->nbasis();
  const size_t naux = geom_->naux();

  bool fast_ok = (mpi__->size() == 1) && !geom_->hcoreinfo()->dkh() && !geom_->has_finite_nucleus()
                 && natom > 0 && nbas > 0 && naux > 0;
  for (size_t k = 0; fast_ok && k < ntarget; ++k) {
    const auto& t = targets[k];
    if (!t.d || !t.w || !t.o || !t.o2 || t.o->block().size() != 1) {
      fast_ok = false;
      break;
    }
    const auto& blk = t.o->block(0);
    if (blk->asize() != naux || blk->astart() != 0 ||
        blk->b1size() != nbas || blk->b1start() != 0 ||
        blk->b2size() != nbas || blk->b2start() != 0 ||
        t.d->ndim() != nbas || t.d->mdim() != nbas ||
        t.w->ndim() != nbas || t.w->mdim() != nbas ||
        t.o2->ndim() != naux || t.o2->mdim() != naux) {
      fast_ok = false;
      break;
    }
    if (t.v && (t.v->ndim() != nbas || t.v->mdim() != nbas)) {
      fast_ok = false;
      break;
    }
  }

  if (!fast_ok) {
    outs.reserve(ntarget);
    for (size_t k = 0; k < ntarget; ++k) {
      const auto& t = targets[k];
      contract_gradient(t.d, t.w, t.o, t.o2, t.v);
      outs.push_back(make_shared<GradFile>(*grad_));
    }
    return outs;
  }

  // Flat shell tables avoid per-task shared_ptr/vector heap allocations during enumeration.
  struct ShellRef {
    shared_ptr<const Shell> sh;
    int atom;
    int offset;
    bool spherical;
  };
  vector<ShellRef> ao_shells;
  {
    int ia = 0;
    auto oa = geom_->offsets().begin();
    for (auto a = geom_->atoms().begin(); a != geom_->atoms().end(); ++a, ++oa, ++ia) {
      auto o = oa->begin();
      for (auto b = (*a)->shells().begin(); b != (*a)->shells().end(); ++b, ++o)
        ao_shells.push_back({*b, ia, *o, (*b)->spherical()});
    }
  }
  vector<ShellRef> aux_shells;
  {
    int ia = 0;
    auto oa = geom_->aux_offsets().begin();
    for (auto a = geom_->aux_atoms().begin(); a != geom_->aux_atoms().end(); ++a, ++oa, ++ia) {
      if ((*a)->dummy() || (*a)->shells().empty()) continue;
      const bool sph = (*a)->shells().front()->spherical();
      auto o = oa->begin();
      for (auto b = (*a)->shells().begin(); b != (*a)->shells().end(); ++b, ++o)
        aux_shells.push_back({*b, ia, *o, sph});
    }
  }

  struct TripleIdx { size_t i0, i1, i2; };
  const size_t n_ao = ao_shells.size();
  const size_t n_aux = aux_shells.size();
  vector<TripleIdx> triples;
  triples.reserve((n_ao * (n_ao + 1) / 2) * n_aux);
  for (size_t i0 = 0; i0 < n_ao; ++i0) {
    for (size_t i1 = i0; i1 < n_ao; ++i1) {
      for (size_t i2 = 0; i2 < n_aux; ++i2) {
        triples.push_back({i0, i1, i2});
      }
    }
  }

  struct PairIdx { size_t i0, i1; };
  vector<PairIdx> pairs2;
  pairs2.reserve(n_aux * (n_aux + 1) / 2);
  for (size_t i0 = 0; i0 < n_aux; ++i0)
    for (size_t i1 = i0; i1 < n_aux; ++i1)
      pairs2.push_back({i0, i1});

  vector<PairIdx> pairs1;
  pairs1.reserve(n_ao * n_ao);
  for (size_t i0 = 0; i0 < n_ao; ++i0)
    for (size_t i1 = 0; i1 < n_ao; ++i1)
      pairs1.push_back({i0, i1});

  vector<const double*> q_ptrs(ntarget, nullptr);
  bool any_v = false;
  bool any_vnuc = false;
  for (size_t k = 0; k < ntarget; ++k) {
    q_ptrs[k] = targets[k].o->block(0)->data();
    if (targets[k].v) any_v = true;
    else any_vnuc = true;
  }

  const int max_res_t = static_cast<int>(resources__->max_num_threads());
  int nth = std::max<int>(1, std::min<int>(::bagel::thread_budget::worker_threads(), max_res_t));
#ifdef _OPENMP
  if (omp_in_parallel()) nth = 1;
#else
  nth = 1;
#endif
  const size_t g_stride = ntarget * static_cast<size_t>(natom) * 3;
  vector<double> grad_threads(static_cast<size_t>(nth) * g_stride, 0.0);

  ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
  #pragma omp parallel num_threads(nth)
#endif
  {
    GradMKLGuard mkl_guard(true);
#ifdef _OPENMP
    const int tid = omp_get_thread_num();
#else
    const int tid = 0;
#endif
    double* grad_loc = grad_threads.data() + static_cast<size_t>(tid) * g_stride;
    // Thread-local dummy shells eliminate cross-core atomic refcount bouncing on shell_[0]/shell_[1].
    shared_ptr<const Shell> dummy_sph = make_shared<const Shell>(true);
    shared_ptr<const Shell> dummy_cart = make_shared<const Shell>(false);
    vector<double> db_buf;

    // 1. 3-index 2-electron DF derivative integrals (exact GradTask3 math, evaluated ONCE across all K targets)
    const size_t n_triples = triples.size();
#ifdef _OPENMP
    #pragma omp for schedule(dynamic, 16) nowait
#endif
    for (size_t idx = 0; idx < n_triples; ++idx) {
      if (exc.has_exception()) continue;
      exc.run([&]() {
        const TripleIdx& tr = triples[idx];
        const ShellRef& s0 = ao_shells[tr.i0];
        const ShellRef& s1 = ao_shells[tr.i1];
        const ShellRef& s2 = aux_shells[tr.i2];
        const shared_ptr<const Shell>& b3 = s2.spherical ? dummy_sph : dummy_cart;
        const array<shared_ptr<const Shell>, 4> shell = {{b3, s2.sh, s1.sh, s0.sh}};

#ifdef LIBINT_INTERFACE
        GLibint gradbatch(shell);
#else
        GradBatch gradbatch(shell, 0.0);
#endif
        gradbatch.compute();

        const int n2 = s2.sh->nbasis();
        const int n1 = s1.sh->nbasis();
        const int n0 = s0.sh->nbasis();
        const size_t sblock = static_cast<size_t>(n2) * static_cast<size_t>(n1) * static_cast<size_t>(n0);
        if (db_buf.size() < sblock) db_buf.resize(sblock);

        array<int, 4> jatom = {{-1, s2.atom, s1.atom, s0.atom}};
        if (gradbatch.swap0123()) { swap(jatom[0], jatom[2]); swap(jatom[1], jatom[3]); }
        if (gradbatch.swap01()) swap(jatom[0], jatom[1]);
        if (gradbatch.swap23()) swap(jatom[2], jatom[3]);

        const double scale = 0.5 * (s1.sh == s0.sh ? 1.0 : 2.0);
        for (size_t k = 0; k < ntarget; ++k) {
          const double* qptr = q_ptrs[k];
          for (int j0 = 0; j0 < n0; ++j0) {
            const size_t col0 = static_cast<size_t>(s0.offset + j0);
            for (int j1 = 0; j1 < n1; ++j1) {
              const size_t col1 = static_cast<size_t>(s1.offset + j1);
              const double* p1 = qptr + static_cast<size_t>(s2.offset) + naux * (col1 + nbas * col0);
              const double* p2 = qptr + static_cast<size_t>(s2.offset) + naux * (col0 + nbas * col1);
              double* dst = db_buf.data() + static_cast<size_t>(n2) * (static_cast<size_t>(j1) + static_cast<size_t>(n1) * static_cast<size_t>(j0));
              for (int a = 0; a < n2; ++a)
                dst[a] = p1[a] + p2[a];
            }
          }
          for (int iatom = 0; iatom < 4; ++iatom) {
            if (jatom[iatom] < 0) continue;
            double* gdst = grad_loc + (k * static_cast<size_t>(natom) + static_cast<size_t>(jatom[iatom])) * 3;
            for (int icart = 0; icart < 3; ++icart) {
              const double* ppt = gradbatch.data(icart + iatom * 3);
              gdst[icart] += scale * blas::dot_product(ppt, sblock, db_buf.data());
            }
          }
        }
      });
    }

    // 2. 2-index 2-electron metric derivative integrals (exact GradTask2 math, evaluated ONCE across all K targets)
    const size_t n_pairs2 = pairs2.size();
#ifdef _OPENMP
    #pragma omp for schedule(dynamic, 16) nowait
#endif
    for (size_t idx = 0; idx < n_pairs2; ++idx) {
      if (exc.has_exception()) continue;
      exc.run([&]() {
        const PairIdx& pr = pairs2[idx];
        const ShellRef& s0 = aux_shells[pr.i0];
        const ShellRef& s1 = aux_shells[pr.i1];
        const shared_ptr<const Shell>& b3 = s0.spherical ? dummy_sph : dummy_cart;
        const array<shared_ptr<const Shell>, 4> shell = {{s1.sh, b3, s0.sh, b3}};

#ifdef LIBINT_INTERFACE
        GLibint gradbatch(shell);
#else
        GradBatch gradbatch(shell, 0.0);
#endif
        gradbatch.compute();

        int jatom[4] = {s1.atom, -1, s0.atom, -1};
        if (gradbatch.swap0123()) { swap(jatom[0], jatom[2]); swap(jatom[1], jatom[3]); }
        if (gradbatch.swap01()) swap(jatom[0], jatom[1]);
        if (gradbatch.swap23()) swap(jatom[2], jatom[3]);

        const int n0 = s0.sh->nbasis();
        const int n1 = s1.sh->nbasis();
        const double scale = 0.25 * (s1.sh == s0.sh ? 1.0 : 2.0);
        for (size_t k = 0; k < ntarget; ++k) {
          const Matrix& den2 = *targets[k].o2;
          for (int iatom = 0; iatom < 4; ++iatom) {
            if (jatom[iatom] < 0) continue;
            double* gdst = grad_loc + (k * static_cast<size_t>(natom) + static_cast<size_t>(jatom[iatom])) * 3;
            for (int icart = 0; icart < 3; ++icart) {
              const double* ppt = gradbatch.data(icart + iatom * 3);
              double sum = 0.0;
              for (int j0 = s0.offset; j0 < s0.offset + n0; ++j0) {
                for (int j1 = s1.offset; j1 < s1.offset + n1; ++j1, ++ppt) {
                  sum += (*ppt) * (den2.element(j1, j0) + den2.element(j0, j1));
                }
              }
              gdst[icart] -= scale * sum;
            }
          }
        }
      });
    }

    // 3. 1-electron derivative integrals (exact GradTask1 + GradTask1s math, evaluated ONCE across all K targets)
    const size_t n_pairs1 = pairs1.size();
#ifdef _OPENMP
    #pragma omp for schedule(dynamic, 16)
#endif
    for (size_t idx = 0; idx < n_pairs1; ++idx) {
      if (exc.has_exception()) continue;
      exc.run([&]() {
        const PairIdx& pr = pairs1[idx];
        const ShellRef& s0 = ao_shells[pr.i0];
        const ShellRef& s1 = ao_shells[pr.i1];
        const int n1 = s1.sh->nbasis();
        const int n0 = s0.sh->nbasis();
        const array<shared_ptr<const Shell>, 2> shell = {{s1.sh, s0.sh}};

        vector<shared_ptr<const Matrix>> cd(ntarget), cw(ntarget), cv(ntarget);
        for (size_t k = 0; k < ntarget; ++k) {
          cd[k] = targets[k].d->get_submatrix(s1.offset, s0.offset, n1, n0);
          cw[k] = targets[k].w->get_submatrix(s1.offset, s0.offset, n1, n0);
          if (targets[k].v)
            cv[k] = targets[k].v->get_submatrix(s1.offset, s0.offset, n1, n0);
        }

        auto acc_grad = [&](const size_t k, const shared_ptr<const GradFile>& gf, const double sgn) {
          double* gbase = grad_loc + k * static_cast<size_t>(natom) * 3;
          for (int ia = 0; ia < natom; ++ia) {
            gbase[ia * 3 + 0] += sgn * gf->element(0, ia);
            gbase[ia * 3 + 1] += sgn * gf->element(1, ia);
            gbase[ia * 3 + 2] += sgn * gf->element(2, ia);
          }
        };

        // Scope each integral batch strictly so LIFO StackMem releases cleanly before the next batch.
        {
          GNAIBatch nai(shell, geom_, tie(s1.atom, s0.atom));
          nai.compute();
          for (size_t k = 0; k < ntarget; ++k)
            acc_grad(k, nai.compute_gradient(cd[k], -1, -1, natom), 1.0);
        }
        {
          GKineticBatch kin(shell);
          kin.compute();
          for (size_t k = 0; k < ntarget; ++k)
            acc_grad(k, kin.compute_gradient(cd[k], s0.atom, s1.atom, natom), 1.0);
        }
        {
          GOverlapBatch ovl(shell);
          ovl.compute();
          for (size_t k = 0; k < ntarget; ++k)
            acc_grad(k, ovl.compute_gradient(cw[k], s0.atom, s1.atom, natom), -1.0);
        }
        if (any_v) {
          GDerivOverBatch dovl(shell);
          dovl.compute();
          for (size_t k = 0; k < ntarget; ++k) {
            if (!cv[k]) continue;
            acc_grad(k, dovl.compute_gradient(cv[k], s0.atom, s1.atom, natom), 1.0);
          }
        }
      });
    }
  }
  exc.rethrow_if_any();

  shared_ptr<const GradFile> vnuc = any_vnuc ? geom_->compute_grad_vnuc() : nullptr;
  outs.reserve(ntarget);
  for (size_t k = 0; k < ntarget; ++k) {
    auto g = make_shared<GradFile>(natom);
    for (int t = 0; t < nth; ++t) {
      const double* gsrc = grad_threads.data() + static_cast<size_t>(t) * g_stride + k * static_cast<size_t>(natom) * 3;
      for (int ia = 0; ia < natom; ++ia) {
        g->element(0, ia) += gsrc[ia * 3 + 0];
        g->element(1, ia) += gsrc[ia * 3 + 1];
        g->element(2, ia) += gsrc[ia * 3 + 2];
      }
    }
    if (!targets[k].v && vnuc)
      *g += *vnuc;
    g->allreduce();
    outs.push_back(std::move(g));
  }
  return outs;
}

shared_ptr<GradFile> GradEval_base::contract_gradient(const shared_ptr<const Matrix> d, const shared_ptr<const Matrix> w,
                                                      const shared_ptr<const DFDist> o, const shared_ptr<const Matrix> o2,
                                                      const shared_ptr<const Matrix> v, const bool numerical,
                                                      const shared_ptr<const Geometry> g2, const shared_ptr<const DFDist> g2o, const shared_ptr<const Matrix> g2o2) {
  if (!numerical && mpi__->size() == 1 && !geom_->hcoreinfo()->dkh() && !geom_->has_finite_nucleus()
      && !g2 && !g2o && !g2o2 && d && w && o && o2 && o->block().size() == 1) {
    const auto& blk = o->block(0);
    if (blk->asize() == geom_->naux() && blk->astart() == 0 &&
        blk->b1size() == geom_->nbasis() && blk->b1start() == 0 &&
        blk->b2size() == geom_->nbasis() && blk->b2start() == 0 &&
        d->ndim() == geom_->nbasis() && d->mdim() == geom_->nbasis() &&
        w->ndim() == geom_->nbasis() && w->mdim() == geom_->nbasis() &&
        o2->ndim() == geom_->naux() && o2->mdim() == geom_->naux() &&
        (!v || (v->ndim() == geom_->nbasis() && v->mdim() == geom_->nbasis()))) {
      vector<GradContractTarget> single = {{d, w, o, o2, v}};
      grad_ = contract_gradient_batch(single)[0];
      return grad_;
    }
  }

  grad_->zero();

  if (!numerical) {
    vector<shared_ptr<GradTask>> task  = contract_grad2e(o);

    vector<shared_ptr<GradTask>> task2;
    if (geom_->hcoreinfo()->dkh()) {
      auto dkh = make_shared<DKHgrad>(geom_);
      task2 = contract_graddkh1e(dkh->compute(d, w));
    } else {
      task2 = contract_grad1e<GradTask1>(d, w);
    }

    vector<shared_ptr<GradTask>> task3 = contract_grad2e_2index(o2);
    task.insert(task.end(), task2.begin(), task2.end());
    task.insert(task.end(), task3.begin(), task3.end());
    if (v) {
      vector<shared_ptr<GradTask>> task4 = contract_grad1e<GradTask1s>(v, v);
      task.insert(task.end(), task4.begin(), task4.end());
    }

    if (g2 && g2o) {
      vector<shared_ptr<GradTask>> task0 = contract_grad2e(g2o, g2);
      task.insert(task.end(), task0.begin(), task0.end());
    }
    if (g2 && g2o2) {
      vector<shared_ptr<GradTask>> task0 = contract_grad2e_2index(g2o2, g2);
      task.insert(task.end(), task0.begin(), task0.end());
    }

    TaskQueue<shared_ptr<GradTask>> tq(move(task));
    tq.compute();
  } else {
    vector<shared_ptr<GradTask>> task = contract_grad1e<GradTask1s>(v, v);

    TaskQueue<shared_ptr<GradTask>> tq(move(task));
    tq.compute();
  }

  if (!v)
    *grad_ += *geom_->compute_grad_vnuc();

  grad_->allreduce();

  return grad_;
}


template<typename TaskType>
vector<shared_ptr<GradTask>> GradEval_base::contract_grad1e(const shared_ptr<const Matrix> d, const shared_ptr<const Matrix> w) {
  return contract_grad1e<TaskType>(d, d, w);
}


template<typename TaskType>
vector<shared_ptr<GradTask>> GradEval_base::contract_grad1e(const shared_ptr<const Matrix> nmat, const shared_ptr<const Matrix> kmat, const shared_ptr<const Matrix> omat) {
  vector<shared_ptr<GradTask>> out;
  const size_t nshell  = std::accumulate(geom_->atoms().begin(), geom_->atoms().end(), 0,
                                          [](const int& i, const shared_ptr<const Atom>& o) { return i+o->shells().size(); });
  out.reserve(nshell*nshell);

  // TODO perhaps we could reduce operation by a factor of 2
  int cnt = 0;
  int iatom0 = 0;
  auto oa0 = geom_->offsets().begin();
  for (auto a0 = geom_->atoms().begin(); a0 != geom_->atoms().end(); ++a0, ++oa0, ++iatom0) {
    int iatom1 = 0;
    auto oa1 = geom_->offsets().begin();
    for (auto a1 = geom_->atoms().begin(); a1 != geom_->atoms().end(); ++a1, ++oa1, ++iatom1) {

      auto o0 = oa0->begin();
      for (auto b0 = (*a0)->shells().begin(); b0 != (*a0)->shells().end(); ++b0, ++o0) {
        auto o1 = oa1->begin();
        for (auto b1 = (*a1)->shells().begin(); b1 != (*a1)->shells().end(); ++b1, ++o1) {

          // static distribution since this is cheap
          if (cnt++ % mpi__->size() != mpi__->rank()) continue;

          array<shared_ptr<const Shell>,2> input = {{*b1, *b0}};
          vector<int> atom = {iatom0, iatom1};
          vector<int> offset_ = {*o0, *o1};

          out.push_back(make_shared<TaskType>(input, atom, offset_, nmat, kmat, omat, this));
        }
      }
    }
  }

  // if finite nucleus are used, we need to insert additional tasks that are omitted from the 1e part
  if (geom_->has_finite_nucleus()) {
    vector<shared_ptr<GradTask>> task0 = contract_grad1e_fnai(nmat);
    out.insert(out.end(), task0.begin(), task0.end());
  }

  return out;
}


vector<shared_ptr<GradTask>> GradEval_base::contract_graddkh1e(array<shared_ptr<const Matrix>, 4> den) {
  auto geom = make_shared<Molecule>(*geom_);
  geom = geom->uncontract();
  vector<shared_ptr<GradTask>> out;
  const size_t nshell  = std::accumulate(geom->atoms().begin(), geom->atoms().end(), 0,
                                          [](const int& i, const shared_ptr<const Atom>& o) { return i+o->shells().size(); });
  out.reserve(nshell*nshell);

  // TODO perhaps we could reduce operation by a factor of 2
  int cnt = 0;
  int iatom0 = 0;
  auto oa0 = geom->offsets().begin();
  for (auto a0 = geom->atoms().begin(); a0 != geom->atoms().end(); ++a0, ++oa0, ++iatom0) {
    int iatom1 = 0;
    auto oa1 = geom->offsets().begin();
    for (auto a1 = geom->atoms().begin(); a1 != geom->atoms().end(); ++a1, ++oa1, ++iatom1) {

      auto o0 = oa0->begin();
      for (auto b0 = (*a0)->shells().begin(); b0 != (*a0)->shells().end(); ++b0, ++o0) {
        auto o1 = oa1->begin();
        for (auto b1 = (*a1)->shells().begin(); b1 != (*a1)->shells().end(); ++b1, ++o1) {

          // static distribution since this is cheap
          if (cnt++ % mpi__->size() != mpi__->rank()) continue;

          array<shared_ptr<const Shell>,2> input = {{*b1, *b0}};
          vector<int> atom = {iatom0, iatom1};
          vector<int> offset_ = {*o0, *o1};

          out.push_back(make_shared<GradTask1d>(input, atom, offset_, den, this));
        }
      }
    }
  }

  return out;
}


// TODO make a generic code to merge with grad1e (variadic templete? vector?)
vector<shared_ptr<GradTask>> GradEval_base::contract_gradsmall1e(array<shared_ptr<const Matrix>,6> rmat) {
  vector<shared_ptr<GradTask>> out;
  const size_t nshell  = std::accumulate(geom_->atoms().begin(), geom_->atoms().end(), 0,
                                          [](const int& i, const shared_ptr<const Atom>& o) { return i+o->shells().size(); });
  out.reserve(nshell*nshell);

  // TODO perhaps we could reduce operation by a factor of 2
  int cnt = 0;
  int iatom0 = 0;
  auto oa0 = geom_->offsets().begin();
  for (auto a0 = geom_->atoms().begin(); a0 != geom_->atoms().end(); ++a0, ++oa0, ++iatom0) {
    int iatom1 = 0;
    auto oa1 = geom_->offsets().begin();
    for (auto a1 = geom_->atoms().begin(); a1 != geom_->atoms().end(); ++a1, ++oa1, ++iatom1) {

      auto o0 = oa0->begin();
      for (auto b0 = (*a0)->shells().begin(); b0 != (*a0)->shells().end(); ++b0, ++o0) {
        auto o1 = oa1->begin();
        for (auto b1 = (*a1)->shells().begin(); b1 != (*a1)->shells().end(); ++b1, ++o1) {

          // static distribution since this is cheap
          if (cnt++ % mpi__->size() != mpi__->rank()) continue;

          array<shared_ptr<const Shell>,2> input = {{*b1, *b0}};
          vector<int> atom = {iatom0, iatom1};
          vector<int> offset_ = {*o0, *o1};

          out.push_back(make_shared<GradTask1r>(input, atom, offset_, rmat, this));
        }
      }
    }
  }
  return out;
}


vector<shared_ptr<GradTask>> GradEval_base::contract_grad2e(const array<shared_ptr<const DFDist>,6> o, const shared_ptr<const Geometry> geom) {
  shared_ptr<const Geometry> cgeom = geom ? geom : geom_;
  vector<shared_ptr<GradTask>> out;
  const size_t nshell  = std::accumulate(cgeom->atoms().begin(), cgeom->atoms().end(), 0,
                                          [](const int& i, const shared_ptr<const Atom>& o) { return i+o->shells().size(); });
  const size_t nshell2  = std::accumulate(cgeom->aux_atoms().begin(), cgeom->aux_atoms().end(), 0,
                                          [](const int& i, const shared_ptr<const Atom>& o) { return i+o->shells().size(); });

  out.reserve(nshell*nshell*nshell2);

  int iatom0 = 0;
  auto oa0 = cgeom->offsets().begin();
  for (auto a0 = cgeom->atoms().begin(); a0 != cgeom->atoms().end(); ++a0, ++oa0, ++iatom0) {
    int iatom1 = 0;
    auto oa1 = cgeom->offsets().begin();
    for (auto a1 = cgeom->atoms().begin(); a1 != cgeom->atoms().end(); ++a1, ++oa1, ++iatom1) {
      int iatom2 = 0;
      auto oa2 = cgeom->aux_offsets().begin();
      for (auto a2 = cgeom->aux_atoms().begin(); a2 != cgeom->aux_atoms().end(); ++a2, ++oa2, ++iatom2) {
        if ((*a2)->dummy()) continue;
        // dummy shell
        auto b3 = make_shared<const Shell>((*a2)->shells().front()->spherical());

        auto o0 = oa0->begin();
        for (auto b0 = (*a0)->shells().begin(); b0 != (*a0)->shells().end(); ++b0, ++o0) {
          auto o1 = oa1->begin();
          for (auto b1 = (*a1)->shells().begin(); b1 != (*a1)->shells().end(); ++b1, ++o1) {
            auto o2 = oa2->begin();
            for (auto b2 = (*a2)->shells().begin(); b2 != (*a2)->shells().end(); ++b2, ++o2) {
              tuple<size_t, size_t> info = o[0]->adist_now()->locate(*o2);
              if (get<0>(info) != mpi__->rank()) continue;

              array<shared_ptr<const Shell>,4> input = {{b3, *b2, *b1, *b0}};
              vector<int> atoms = {iatom0, iatom1, iatom2};
              vector<int> offs = {*o0, *o1, *o2};

              out.push_back(make_shared<GradTask3r>(input, atoms, offs, o, this));
            }
          }
        }

      }
    }
  }
  return out;
}


vector<shared_ptr<GradTask>> GradEval_base::contract_grad1e_fnai(const array<shared_ptr<const Matrix>,6> o, const shared_ptr<const Geometry> geom) {
  shared_ptr<const Geometry> cgeom = geom ? geom : geom_;
  vector<shared_ptr<GradTask>> out;
  const size_t nshell = std::accumulate(cgeom->atoms().begin(), cgeom->atoms().end(), 0, [](const int& i, const shared_ptr<const Atom>& o) { return i+o->shells().size(); });
  const size_t nfatom = std::accumulate(cgeom->atoms().begin(), cgeom->atoms().end(), 0, [](const int& i, const shared_ptr<const Atom>& o) { return i+(o->finite_nucleus() ? 1 : 0); });
  out.reserve(nshell*nshell*nfatom);

  // loop over atoms
  int iatomf = -1;
  int cnt = 0;
  for (auto& af : cgeom->atoms()) {
    ++iatomf;
    if (!af->finite_nucleus()) continue;
    // construct nuclear shell
    const double fac = - af->atom_charge()*pow(af->atom_exponent()/pi__, 1.5);
    auto b2 = make_shared<Shell>(af->spherical(), af->position(), 0, vector<double>{af->atom_exponent()}, vector<vector<double>>{{fac}}, vector<pair<int,int>>{make_pair(0,1)});

    // dummy shell
    auto b3 = make_shared<Shell>(af->spherical());

    int iatom0 = 0;
    auto oa0 = cgeom->offsets().begin();
    for (auto a0 = cgeom->atoms().begin(); a0 != cgeom->atoms().end(); ++a0, ++oa0, ++iatom0) {
      int iatom1 = 0;
      auto oa1 = cgeom->offsets().begin();
      for (auto a1 = cgeom->atoms().begin(); a1 != cgeom->atoms().end(); ++a1, ++oa1, ++iatom1) {
        auto o0 = oa0->begin();
        for (auto b0 = (*a0)->shells().begin(); b0 != (*a0)->shells().end(); ++b0, ++o0) {
          auto o1 = oa1->begin();
          for (auto b1 = (*a1)->shells().begin(); b1 != (*a1)->shells().end(); ++b1, ++o1) {

            // static distribution since this is cheap
            if (cnt++ % mpi__->size() != mpi__->rank()) continue;

            array<shared_ptr<const Shell>,4> input = {{b3, b2, *b1, *b0}};
            vector<int> atoms = {iatom0, iatom1, iatomf};
            vector<int> offs = {*o0, *o1, 0};

            out.push_back(make_shared<GradTask1rf>(input, atoms, offs, o, this));
          }

        }
      }
    }
  }
  return out;
}


vector<shared_ptr<GradTask>> GradEval_base::contract_grad2e(const shared_ptr<const DFDist> o, const shared_ptr<const Geometry> geom) {
  shared_ptr<const Geometry> cgeom = geom ? geom : geom_;
  vector<shared_ptr<GradTask>> out;
  const size_t nshell  = std::accumulate(cgeom->atoms().begin(), cgeom->atoms().end(), 0,
                                          [](const int& i, const shared_ptr<const Atom>& o) { return i+o->shells().size(); });
  const size_t nshell2  = std::accumulate(cgeom->aux_atoms().begin(), cgeom->aux_atoms().end(), 0,
                                          [](const int& i, const shared_ptr<const Atom>& o) { return i+o->shells().size(); });

  out.reserve(nshell*(nshell+1)*nshell2/2);

  // loop over atoms (using symmetry b0 <-> b1)
  int iatom0 = 0;
  auto oa0 = cgeom->offsets().begin();
  for (auto a0 = cgeom->atoms().begin(); a0 != cgeom->atoms().end(); ++a0, ++oa0, ++iatom0) {
    int iatom1 = iatom0;
    auto oa1 = oa0;
    for (auto a1 = a0; a1 != cgeom->atoms().end(); ++a1, ++oa1, ++iatom1) {
      int iatom2 = 0;
      auto oa2 = cgeom->aux_offsets().begin();
      for (auto a2 = cgeom->aux_atoms().begin(); a2 != cgeom->aux_atoms().end(); ++a2, ++oa2, ++iatom2) {
        if ((*a2)->dummy()) continue;
        // dummy shell
        auto b3 = make_shared<const Shell>((*a2)->shells().front()->spherical());

        auto o0 = oa0->begin();
        for (auto b0 = (*a0)->shells().begin(); b0 != (*a0)->shells().end(); ++b0, ++o0) {
          auto o1 = a0!=a1 ? oa1->begin() : o0;
          for (auto b1 = (a0!=a1 ? (*a1)->shells().begin() : b0); b1 != (*a1)->shells().end(); ++b1, ++o1) {
            auto o2 = oa2->begin();
            for (auto b2 = (*a2)->shells().begin(); b2 != (*a2)->shells().end(); ++b2, ++o2) {
              tuple<size_t, size_t> info = o->adist_now()->locate(*o2);
              if (get<0>(info) != mpi__->rank()) continue;

              array<shared_ptr<const Shell>,4> input = {{b3, *b2, *b1, *b0}};
              vector<int> atoms = {iatom0, iatom1, iatom2};
              vector<int> offs = {*o0, *o1, *o2};

              out.push_back(make_shared<GradTask3>(input, atoms, offs, o, this));
            }
          }
        }

      }
    }
  }
  return out;
}


vector<shared_ptr<GradTask>> GradEval_base::contract_grad2e_2index(const shared_ptr<const Matrix> den, const shared_ptr<const Geometry> geom) {
  shared_ptr<const Geometry> cgeom = geom ? geom : geom_;
  vector<shared_ptr<GradTask>> out;
  const size_t nshell2  = std::accumulate(cgeom->aux_atoms().begin(), cgeom->aux_atoms().end(), 0,
                                          [](const int& i, const shared_ptr<const Atom>& o) { return i+o->shells().size(); });
  out.reserve(nshell2*(nshell2+1)/2);

  // using symmetry (b0 <-> b1)
  int cnt = 0;
  int iatom0 = 0;
  auto oa0 = cgeom->aux_offsets().begin();
  for (auto a0 = cgeom->aux_atoms().begin(); a0 != cgeom->aux_atoms().end(); ++a0, ++oa0, ++iatom0) {
    int iatom1 = iatom0;
    auto oa1 = oa0;
    for (auto a1 = a0; a1 != cgeom->aux_atoms().end(); ++a1, ++oa1, ++iatom1) {
      if ((*a0)->dummy() || (*a1)->dummy()) continue;

      // dummy shell
      auto b3 = make_shared<const Shell>((*a0)->shells().front()->spherical());

      auto o0 = oa0->begin();
      for (auto b0 = (*a0)->shells().begin(); b0 != (*a0)->shells().end(); ++b0, ++o0) {
        auto o1 = a0!=a1 ? oa1->begin() : o0;
        for (auto b1 = (a0!=a1 ? (*a1)->shells().begin() : b0); b1 != (*a1)->shells().end(); ++b1, ++o1) {

          // static distribution since this is cheap
          if (cnt++ % mpi__->size() != mpi__->rank()) continue;

          array<shared_ptr<const Shell>,4> input = {{*b1, b3, *b0, b3}};
          vector<int> atoms = {iatom0, iatom1};
          vector<int> offs = {*o0, *o1};

          out.push_back(make_shared<GradTask2>(input, atoms, offs, den, this));
        }
      }
    }
  }
  return out;
}


vector<shared_ptr<GradTask>> GradEval_base::contract_grad1e_fnai(const shared_ptr<const Matrix> nmat) {
  vector<shared_ptr<GradTask>> out;
  const size_t nshell = std::accumulate(geom_->atoms().begin(), geom_->atoms().end(), 0, [](const int& i, const shared_ptr<const Atom>& o) { return i+o->shells().size(); });
  const size_t nfatom = std::accumulate(geom_->atoms().begin(), geom_->atoms().end(), 0, [](const int& i, const shared_ptr<const Atom>& o) { return i+(o->finite_nucleus() ? 1 : 0); });
  out.reserve(nshell*nshell*nfatom);

  int cnt = 0;

  // loop over finite nucleus
  int iatomf = -1;
  for (auto& af : geom_->atoms()) {
    ++iatomf;
    // skip if this atom is not finite nucleus
    if (!af->finite_nucleus()) continue;

    // construct nuclear shell
    const double fac = - af->atom_charge()*pow(af->atom_exponent()/pi__, 1.5);
    auto nshell = make_shared<Shell>(af->spherical(), af->position(), 0, vector<double>{af->atom_exponent()}, vector<vector<double>>{{fac}}, vector<pair<int,int>>{make_pair(0,1)});

    // construct dummy shell
    auto dummy = make_shared<const Shell>(af->spherical());

    int iatom0 = 0;
    auto oa0 = geom_->offsets().begin();
    for (auto a0 = geom_->atoms().begin(); a0 != geom_->atoms().end(); ++a0, ++oa0, ++iatom0) {
      int iatom1 = 0;
      auto oa1 = geom_->offsets().begin();
      for (auto a1 = geom_->atoms().begin(); a1 != geom_->atoms().end(); ++a1, ++oa1, ++iatom1) {

        auto o0 = oa0->begin();
        for (auto b0 = (*a0)->shells().begin(); b0 != (*a0)->shells().end(); ++b0, ++o0) {
          auto o1 = oa1->begin();
          for (auto b1 = (*a1)->shells().begin(); b1 != (*a1)->shells().end(); ++b1, ++o1) {

            // static distribution since this is cheap
            if (cnt++ % mpi__->size() != mpi__->rank()) continue;

            array<shared_ptr<const Shell>,4> input = {{dummy, nshell, *b1, *b0}};
            vector<int> atom = {iatom0, iatom1, iatomf};
            vector<int> offset_ = {*o0, *o1, 0};

            out.push_back(make_shared<GradTask1f>(input, atom, offset_, nmat, this));
          }
        }
      }
    }
  }
  return out;
}

// explicit instantiation of the template functions
template
std::vector<std::shared_ptr<GradTask>> GradEval_base::contract_grad1e<GradTask1>(const std::shared_ptr<const Matrix> d, const std::shared_ptr<const Matrix> w);
template
std::vector<std::shared_ptr<GradTask>> GradEval_base::contract_grad1e<GradTask1s>(const std::shared_ptr<const Matrix> d, const std::shared_ptr<const Matrix> w);
template
std::vector<std::shared_ptr<GradTask>> GradEval_base::contract_grad1e<GradTask1>(const std::shared_ptr<const Matrix> n, const std::shared_ptr<const Matrix> k,
                                                                                 const std::shared_ptr<const Matrix> o);
template
std::vector<std::shared_ptr<GradTask>> GradEval_base::contract_grad1e<GradTask1s>(const std::shared_ptr<const Matrix> n, const std::shared_ptr<const Matrix> k,
                                                                                  const std::shared_ptr<const Matrix> o);
