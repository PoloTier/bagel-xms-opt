//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: MSCASPT2.cc
// Copyright (C) 2014 Quantum Simulation Technologies, Inc.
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
#ifdef COMPILE_SMITH


#include <src/smith/caspt2/MSCASPT2.h>
#include <src/smith/smith_opt_config.h>
#include <src/smith/caspt2/direct_rdm4.h>
#include <src/ci/fci/rdm4_vjp.h>
#include <src/ci/fci/native_csf/native_context.h>
#include <src/smith/caspt2/dshift_contract.h>
#include <src/util/parallel/thread_budget.h>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <mutex>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace std;
using namespace bagel;
using namespace bagel::SMITH;

namespace {
bool mscaspt2_batch_queues_enabled() {
  return ::bagel::smith_opt::active_config().batch_queues;
}
}


MSCASPT2::MSCASPT2::MSCASPT2(const CASPT2::CASPT2& cas, const bool alloc_den2) {
  info_    = cas.info_;
  virt_    = cas.virt_;
  active_  = cas.active_;
  closed_  = cas.closed_;
  rvirt_   = cas.rvirt_;
  ractive_ = cas.ractive_;
  rclosed_ = cas.rclosed_;
  heff_    = cas.heff_;
  fockact_ = cas.fockact_;
  e0all_   = cas.e0all_;
  xmsmat_  = cas.xmsmat_;

  t2all_ = cas.t2all_;
  lall_  = cas.lall_;
  rall_  = cas.rall_;
  t_orthogonal_ = cas.t_orthogonal_;
  l_orthogonal_ = cas.l_orthogonal_;
  h1_ = cas.h1_;
  f1_ = cas.f1_;
  v2_ = cas.v2_;
  den1 = cas.h1_->clone();
  den2 = cas.h1_->clone();
  if (alloc_den2)
    Den1 = cas.init_residual();

  rdm0all_ = cas.rdm0all_;
  rdm1all_ = cas.rdm1all_;
  rdm2all_ = cas.rdm2all_;
  rdm3all_ = cas.rdm3all_;
  rdm4fall_ = cas.rdm4fall_;
  rdm4all_ = cas.rdm4all_;

  if (info_->nact()) {
    auto rdm0_tpl = (rdm0all_ && rdm0all_->at(0, 0)) ? rdm0all_->at(0, 0) : cas.rdm0_;
    auto rdm1_tpl = (rdm1all_ && rdm1all_->at(0, 0)) ? rdm1all_->at(0, 0) : cas.rdm1_;
    auto rdm2_tpl = (rdm2all_ && rdm2all_->at(0, 0)) ? rdm2all_->at(0, 0) : cas.rdm2_;
    auto rdm3_tpl = (rdm3all_ && rdm3all_->at(0, 0)) ? rdm3all_->at(0, 0) : cas.rdm3_;
    den0ci = rdm0_tpl->clone();
    den1ci = rdm1_tpl->clone();
    den2ci = rdm2_tpl->clone();
    den3ci = rdm3_tpl->clone();
    den4ci = rdm3_tpl->clone();

    // Total tensor (that is summed up)
    den0cit = rdm0_tpl->clone();
    den1cit = rdm1_tpl->clone();
    den2cit = rdm2_tpl->clone();
    den3cit = rdm3_tpl->clone();
    den4cit = rdm3_tpl->clone();
  }

  den0ciall = make_shared<Vec<Tensor>>();
  den1ciall = make_shared<Vec<Tensor>>();
  den2ciall = make_shared<Vec<Tensor>>();
  den3ciall = make_shared<Vec<Tensor>>();
  den4ciall = make_shared<Vec<Tensor>>();
}


MSCASPT2::MSCASPT2::MSCASPT2(const MSCASPT2& parent, StateWorkerTag) {
  info_    = parent.info_;
  virt_    = parent.virt_;
  active_  = parent.active_;
  closed_  = parent.closed_;
  rvirt_   = parent.rvirt_;
  ractive_ = parent.ractive_;
  rclosed_ = parent.rclosed_;
  heff_    = parent.heff_;
  fockact_ = parent.fockact_;
  e0all_   = parent.e0all_;
  xmsmat_  = parent.xmsmat_;
  e0_      = 0.0;

  t2all_ = parent.t2all_;
  lall_  = parent.lall_;
  rall_  = parent.rall_;
  t_orthogonal_ = parent.t_orthogonal_;
  l_orthogonal_ = parent.l_orthogonal_;
  h1_ = parent.h1_;
  f1_ = parent.f1_;
  v2_ = parent.v2_;

  rdm0all_  = parent.rdm0all_;
  rdm1all_  = parent.rdm1all_;
  rdm2all_  = parent.rdm2all_;
  rdm3all_  = parent.rdm3all_;
  rdm4fall_ = parent.rdm4fall_;
  rdm4all_  = parent.rdm4all_;

  if (info_->nact() && parent.den0ci) {
    den0ci  = parent.den0ci->clone();
    den1ci  = parent.den1ci->clone();
    den2ci  = parent.den2ci->clone();
    den3ci  = parent.den3ci->clone();
    den4ci  = parent.den4ci->clone();
    den0cit = parent.den0cit->clone();
    den1cit = parent.den1cit->clone();
    den2cit = parent.den2cit->clone();
    den3cit = parent.den3cit->clone();
    den4cit = parent.den4cit->clone();
  }
}


void MSCASPT2::MSCASPT2::solve_dm(const int targetJ, const int targetI) {
  {
    const int nstates = info_->ciwfn()->nstates();
    const bool batch_dm = mscaspt2_batch_queues_enabled() && info_->sssr() && info_->nact();

    shared_ptr<Tensor> resultv = den1->clone();
    if (batch_dm) {
      if (targetJ != targetI) {
        for (int istate = 0; istate != nstates; ++istate) {
          auto vmixed0 = rdm0all_->at(istate, istate)->clone();
          auto vmixed1 = rdm1all_->at(istate, istate)->clone();
          auto vmixed2 = rdm2all_->at(istate, istate)->clone();
          auto vmixed3 = rdm3all_->at(istate, istate)->clone();
          const double isheffJ = (*heff_)(istate, targetJ);
          const double isheffI = (*heff_)(istate, targetI);
          bool any_voffdiag = false;
          for (int jst = 0; jst != nstates; ++jst) {
            if (jst == istate) continue;
            const double jheffJ = (*heff_)(jst, targetJ);
            const double jheffI = (*heff_)(jst, targetI);
            const double ijvJI = (jheffJ*isheffI - jheffI*isheffJ) * 0.5;
            if (ijvJI == 0.0) continue;
            any_voffdiag = true;
            set_rdm(jst, istate);
            vmixed0->ax_plus_y(ijvJI, rdm0_);
            vmixed1->ax_plus_y(ijvJI, rdm1_);
            vmixed2->ax_plus_y(ijvJI, rdm2_);
            vmixed3->ax_plus_y(ijvJI, rdm3_);
          }
          if (!any_voffdiag) continue;
          l2 = t2all_[istate]->at(istate);
          swap(rdm0_, vmixed0);
          swap(rdm1_, vmixed1);
          swap(rdm2_, vmixed2);
          swap(rdm3_, vmixed3);
          swap(den1, resultv);
          shared_ptr<Queue> queue = make_density1q(false, false);
          while (!queue->done())
            queue->next_compute();
          swap(den1, resultv);
          swap(rdm0_, vmixed0);
          swap(rdm1_, vmixed1);
          swap(rdm2_, vmixed2);
          swap(rdm3_, vmixed3);
        }
      }
    } else {
      for (int jst = 0; jst != nstates; ++jst) { // bra
        const double jheffJ = (*heff_)(jst, targetJ);
        const double jheffI = (*heff_)(jst, targetI);
        for (int ist = 0; ist != nstates; ++ist) { // ket
          set_rdm(jst, ist);
          for (int istate = 0; istate != nstates; ++istate) { // state of T
            if (info_->sssr() && ist != istate)
              continue;
            const double isheffJ = (*heff_)(istate, targetJ);
            const double isheffI = (*heff_)(istate, targetI);
            const double ijvJI = (jheffJ*isheffI - jheffI*isheffJ) * 0.5;
            l2 = t2all_[istate]->at(ist); // careful

            shared_ptr<Queue> queue = make_density1q(true, ist == jst);
            while (!queue->done())
              queue->next_compute();
            resultv->ax_plus_y(ijvJI, den1);
          }
        }
      }
    }
    vden1_ = resultv->matrix();
  }
}


void MSCASPT2::MSCASPT2::add_total(double factor) {
  den0cit->ax_plus_y(factor, den0ci);
  den1cit->ax_plus_y(factor, den1ci);
  den2cit->ax_plus_y(factor, den2ci);
  den3cit->ax_plus_y(factor, den3ci);
  den4cit->ax_plus_y(factor, den4ci);
}


void MSCASPT2::MSCASPT2::zero_total() {
  den0cit->zero();
  den1cit->zero();
  den2cit->zero();
  den3cit->zero();
  den4cit->zero();
}


void MSCASPT2::MSCASPT2::solve_gradient(const int targetJ, const int targetI, const bool nocider) {
  Timer timer;
  const int nstates = info_->nact() ? info_->ciwfn()->nstates() : 1;

  const bool batch_queues = mscaspt2_batch_queues_enabled() && info_->sssr() && info_->nact();
  const bool batch_density12 = batch_queues;
  const bool prune_nocider = nocider && ::bagel::smith_opt::active_config().nocider_prune;
  const bool need_den2 = !prune_nocider && static_cast<bool>(Den1);

  // first-order energy from the energy expression
  if (batch_density12) {
    // SS-SR: for each fixed istate (ist == istate), density1q/density2q are linear in rdm0..3
    // for all off-diagonal jst != istate (where diagonal=false). Fold the diagonal jst == istate
    // contribution into the second (lambda) density1q/density2q loop below.
    // When targetJ != targetI (NACME / transition dipole), accumulate the antisymmetric
    // vden1_ (ijvJI = 0 for jst == istate) with one batched off-diagonal density1q per state.
    den1->zero();
    if (need_den2)
      Den1->zero();
    shared_ptr<Tensor> resultv = den1->clone();
    for (int istate = 0; istate != nstates; ++istate) {
      auto mixed0 = rdm0all_->at(istate, istate)->clone();
      auto mixed1 = rdm1all_->at(istate, istate)->clone();
      auto mixed2 = rdm2all_->at(istate, istate)->clone();
      auto mixed3 = rdm3all_->at(istate, istate)->clone();
      shared_ptr<Tensor> vmixed0, vmixed1, vmixed2, vmixed3;
      if (targetJ != targetI) {
        vmixed0 = rdm0all_->at(istate, istate)->clone();
        vmixed1 = rdm1all_->at(istate, istate)->clone();
        vmixed2 = rdm2all_->at(istate, istate)->clone();
        vmixed3 = rdm3all_->at(istate, istate)->clone();
      }
      const double isheffJ = (*heff_)(istate, targetJ);
      const double isheffI = (*heff_)(istate, targetI);
      bool any_offdiag = false;
      bool any_voffdiag = false;
      for (int jst = 0; jst != nstates; ++jst) {
        if (jst == istate) continue;
        const double jheffJ = (*heff_)(jst, targetJ);
        const double jheffI = (*heff_)(jst, targetI);
        const double ijhJI = (jheffJ*isheffI + jheffI*isheffJ) * 0.5;
        const double ijvJI = (jheffJ*isheffI - jheffI*isheffJ) * 0.5;
        if (ijhJI == 0.0 && (targetJ == targetI || ijvJI == 0.0)) continue;
        set_rdm(jst, istate);
        if (ijhJI != 0.0) {
          any_offdiag = true;
          mixed0->ax_plus_y(ijhJI, rdm0_);
          mixed1->ax_plus_y(ijhJI, rdm1_);
          mixed2->ax_plus_y(ijhJI, rdm2_);
          mixed3->ax_plus_y(ijhJI, rdm3_);
        }
        if (targetJ != targetI && ijvJI != 0.0) {
          any_voffdiag = true;
          vmixed0->ax_plus_y(ijvJI, rdm0_);
          vmixed1->ax_plus_y(ijvJI, rdm1_);
          vmixed2->ax_plus_y(ijvJI, rdm2_);
          vmixed3->ax_plus_y(ijvJI, rdm3_);
        }
      }
      l2 = t2all_[istate]->at(istate);
      if (any_offdiag) {
        swap(rdm0_, mixed0);
        swap(rdm1_, mixed1);
        swap(rdm2_, mixed2);
        swap(rdm3_, mixed3);
        shared_ptr<Queue> queue = make_density1q(false, false);
        while (!queue->done())
          queue->next_compute();
        if (need_den2) {
          shared_ptr<Queue> queue2 = make_density2q(false, false);
          while (!queue2->done())
            queue2->next_compute();
        }
        swap(rdm0_, mixed0);
        swap(rdm1_, mixed1);
        swap(rdm2_, mixed2);
        swap(rdm3_, mixed3);
      }
      if (any_voffdiag) {
        swap(rdm0_, vmixed0);
        swap(rdm1_, vmixed1);
        swap(rdm2_, vmixed2);
        swap(rdm3_, vmixed3);
        swap(den1, resultv);
        shared_ptr<Queue> queue = make_density1q(false, false);
        while (!queue->done())
          queue->next_compute();
        swap(den1, resultv);
        swap(rdm0_, vmixed0);
        swap(rdm1_, vmixed1);
        swap(rdm2_, vmixed2);
        swap(rdm3_, vmixed3);
      }
    }
    den1_ = den1->matrix();
    vden1_ = resultv->matrix();
    if (need_den2)
      Den1_ = Den1->copy();
    cout << "MSCASPT2_BATCH_DENSITY12 states=" << nstates
         << (targetJ == targetI ? "" : " offdiag_vden1=1") << endl;
  } else {
    shared_ptr<Tensor> result = den1->clone();
    shared_ptr<Tensor> resultv = den1->clone();
    shared_ptr<Tensor> result2 = need_den2 ? Den1->clone() : nullptr;
    for (int jst = 0; jst != nstates; ++jst) { // bra
      const double jheffJ = (*heff_)(jst, targetJ);
      const double jheffI = (*heff_)(jst, targetI);
      for (int ist = 0; ist != nstates; ++ist) { // ket
        if (info_->nact())
          set_rdm(jst, ist);
        for (int istate = 0; istate != nstates; ++istate) { // state of T
          if (info_->sssr() && ist != istate)
            continue;
          const double isheffJ = (*heff_)(istate, targetJ);
          const double isheffI = (*heff_)(istate, targetI);
          const double ijhJI = (jheffJ*isheffI + jheffI*isheffJ) * 0.5;
          const double ijvJI = (jheffJ*isheffI - jheffI*isheffJ) * 0.5;
          l2 = t2all_[istate]->at(ist); // careful

          shared_ptr<Queue> queue = make_density1q(true, ist == jst);
          while (!queue->done())
            queue->next_compute();
          result->ax_plus_y(ijhJI, den1);
          if (targetJ != targetI)
            resultv->ax_plus_y(ijvJI, den1);

          if (need_den2) {
            shared_ptr<Queue> queue2 = make_density2q(true, ist == jst);
            while (!queue2->done())
              queue2->next_compute();
            result2->ax_plus_y(ijhJI, Den1);
          }
        }
      }
    }
    den1_ = result->matrix();
    vden1_ = resultv->matrix();
    Den1_ = result2;
  }

  const bool direct4 = caspt2_direct_rdm4(*info_);
  vector<shared_ptr<RDM<3>>> four_weights;
  if (direct4) {
    four_weights.reserve(nstates);
    for (int state = 0; state != nstates; ++state)
      four_weights.push_back(make_shared<RDM<3>>(info_->nact()));
  }

  // second-order contribution from the lambda terms
  {
    den2->zero();
    shared_ptr<Tensor> result2 = den2->clone();
    result2->zero();

    for (int jst = 0; jst != nstates; ++jst) { // bra
      for (int ist = 0; ist != nstates; ++ist) { // ket
        if (info_->nact())
          set_rdm(jst, ist);
        for (int istate = 0; istate != nstates; ++istate) { // state of T
          if (info_->sssr() && (jst != istate || ist != istate))
            continue;
          if (info_->orthogonal_basis()) {
            const double ijhJI = (*heff_)(istate, targetJ) * (*heff_)(istate, targetI);
            l2 = lall_[istate]->at(ist)->copy();
            l2->ax_plus_y(ijhJI, t2all_[istate]->at(ist));
          } else {
            l2 = lall_[istate]->at(ist);
          }
          t2 = t2all_[istate]->at(jst);
          shared_ptr<Queue> queue = direct4
              ? make_densityq_direct4(true, ist == jst, four_weights[istate])
              : make_densityq(true, ist == jst);
          while (!queue->done())
            queue->next_compute();
          result2->ax_plus_y(1.0, den2);
        }
      }
    }
    den2_ = result2->matrix();
  }


  // first-order contribution from the lambda terms
  {
    den1->zero();
    if (need_den2)
      Den1->zero();
    for (int jst = 0; jst != nstates; ++jst) { // bra
      const double jheffJ = (*heff_)(jst, targetJ);
      const double jheffI = (*heff_)(jst, targetI);
      const double nnhJI = (jheffJ*jheffI + jheffI*jheffJ) * 0.5;
      for (int ist = 0; ist != nstates; ++ist) { // ket
        if (info_->sssr() && jst != ist)
          continue;
        if (info_->nact())
          set_rdm(jst, ist);

        if (info_->orthogonal_basis()) {
          l2 = lall_[jst]->at(ist)->copy();
          const double t_weight = batch_density12 ? (2.0 * nnhJI) : nnhJI;
          l2->ax_plus_y(t_weight, t2all_[jst]->at(ist));
        } else if (batch_density12) {
          l2 = lall_[jst]->at(ist)->copy();
          l2->ax_plus_y(nnhJI, t2all_[jst]->at(ist));
        } else {
          l2 = lall_[jst]->at(ist);
        }
        shared_ptr<Queue> queue = make_density1q(false, ist == jst);
        while (!queue->done())
          queue->next_compute();

        if (need_den2) {
          shared_ptr<Queue> queue2 = make_density2q(false, ist == jst);
          while (!queue2->done())
            queue2->next_compute();
        }
      }
    }
    den1_->ax_plus_y(1.0, den1->matrix());
    if (need_den2)
      Den1_->ax_plus_y(1.0, Den1);
  }

  // because of the convention...
  den1_->scale(0.5);
  if (need_den2)
    Den1_->scale(0.5);
  timer.tick_print("Correlated density matrix evaluation");

  if (!nocider && info_->nact()) {
    struct CachedDeci {
      shared_ptr<Tensor> d0, d1, d2, d3, d4;
    };
    auto capture_deci_of = [](MSCASPT2& obj) -> CachedDeci {
      return CachedDeci{obj.den0ci->copy(), obj.den1ci->copy(), obj.den2ci->copy(), obj.den3ci->copy(), obj.den4ci->copy()};
    };
    auto add_cached_deci_to = [](MSCASPT2& obj, const CachedDeci& c, double factor) {
      if (factor == 0.0) return;
      obj.den0cit->ax_plus_y(factor, c.d0);
      obj.den1cit->ax_plus_y(factor, c.d1);
      obj.den2cit->ax_plus_y(factor, c.d2);
      obj.den3cit->ax_plus_y(factor, c.d3);
      obj.den4cit->ax_plus_y(factor, c.d4);
    };

    const auto& opt_cfg = ::bagel::smith_opt::active_config();
    const bool can_deci_par = (opt_cfg.state_parallel != "off") && info_->sssr()
                              && mpi__ && mpi__->world_size() == 1 && nstates > 1;
    const size_t t2_bytes = (t2all_.empty() || !t2all_[0]->at(0)) ? 0 : t2all_[0]->at(0)->size_alloc() * sizeof(double);
    const size_t den4_bytes = den4ci ? den4ci->size_alloc() * sizeof(double) : 0;
    const size_t deci_worker_bytes = std::max<size_t>(64ull * 1024 * 1024, 4 * t2_bytes + 12 * den4_bytes);
    const size_t state_budget_bytes = opt_cfg.state_memory_mb * 1024ull * 1024ull;
    const auto deci_sched = can_deci_par
        ? ::bagel::thread_budget::choose_state_schedule(
              nstates, ::bagel::thread_budget::total_threads(),
              deci_worker_bytes, state_budget_bytes,
              opt_cfg.state_teams, opt_cfg.state_inner_threads)
        : ::bagel::thread_budget::StateSchedule{1, ::bagel::thread_budget::total_threads()};
    if (deci_sched.outer_teams > 1 && opt_cfg.state_check) {
      if ((f1_ && !f1_->storage_window().is_local_storage()) ||
          (v2_ && !v2_->storage_window().is_local_storage()))
        throw std::runtime_error("state_check failed: f1_/v2_ not local_rma before deci state-parallel");
    }

    vector<CachedDeci> deci3_cache;
    if (batch_queues) {
      deci3_cache.resize(nstates);
      if (deci_sched.outer_teams > 1) {
        std::exception_ptr first_exc;
        std::mutex exc_mu;
        ::bagel::thread_budget::ScopedNestedBudget nested(deci_sched.outer_teams, deci_sched.inner_threads);
#ifdef _OPENMP
        #pragma omp parallel num_threads(deci_sched.outer_teams) proc_bind(spread)
#endif
        {
          ::bagel::thread_budget::ScopedWorkerBudget wb(deci_sched.inner_threads);
          MSCASPT2 worker(*this, StateWorkerTag{});
#ifdef _OPENMP
          #pragma omp for schedule(dynamic, 1)
#endif
          for (int k = 0; k < nstates; ++k) {
            try {
              worker.l2 = worker.t2all_[k]->at(k);
              auto dec3 = worker.make_deci3q(/*zero=*/true);
              while (!dec3->done())
                dec3->next_compute();
              deci3_cache[k] = capture_deci_of(worker);
            } catch (...) {
              std::lock_guard<std::mutex> lock(exc_mu);
              if (!first_exc) first_exc = std::current_exception();
            }
          }
        }
        if (first_exc) std::rethrow_exception(first_exc);
      } else {
        for (int k = 0; k != nstates; ++k) {
          l2 = t2all_[k]->at(k);
          auto dec3 = make_deci3q(/*zero=*/true);
          while (!dec3->done())
            dec3->next_compute();
          deci3_cache[k] = capture_deci_of(*this);
        }
      }
      cout << "MSCASPT2_BATCH_DECI34 states=" << nstates << endl;
    }

    auto eval_mst = [&](MSCASPT2& obj, const int mst, vector<CachedDeci>& row_out) {
      const double mheffJ = (*obj.heff_)(mst, targetJ);
      const double mheffI = (*obj.heff_)(mst, targetI);
      shared_ptr<Queue> dec;
      CachedDeci deci4_mst;
      if (batch_queues) {
        obj.l2 = obj.t2all_[mst]->at(mst);
        auto dec4 = obj.make_deci4q(/*zero=*/true);
        while (!dec4->done())
          dec4->next_compute();
        deci4_mst = capture_deci_of(obj);
      }

      row_out.resize(nstates);
      for (int nst = 0; nst != nstates; ++nst) {
        const double nheffJ = (*obj.heff_)(nst, targetJ);
        const double nheffI = (*obj.heff_)(nst, targetI);
        obj.zero_total();

        for (int lst = 0; lst != nstates; ++lst) {
          const double lheffJ = (*obj.heff_)(lst, targetJ);
          const double lheffI = (*obj.heff_)(lst, targetI);
          const double lnhJI  = (lheffJ * nheffI + lheffI * nheffJ) * 0.5;
          const double llhJI  = (lheffJ * lheffI + lheffI * lheffJ) * 0.5;
          const double lmhJI  = (lheffJ * mheffI + lheffI * mheffJ) * 0.5;

          if (!obj.info_->sssr() || nst == lst) {
            if (batch_queues) {
              add_cached_deci_to(obj, deci3_cache[nst], lmhJI);
            } else {
              obj.l2 = obj.t2all_[lst]->at(nst);
              dec = obj.make_deci3q(/*zero=*/true);
              while (!dec->done())
                dec->next_compute();
              obj.add_total(lmhJI);
            }
          }

          if (!obj.info_->sssr() || mst == lst) {
            if (batch_queues) {
              add_cached_deci_to(obj, deci4_mst, lnhJI);
            } else {
              obj.l2 = obj.t2all_[lst]->at(mst);
              dec = obj.make_deci4q(/*zero=*/true);
              while (!dec->done())
                dec->next_compute();
              obj.add_total(lnhJI);
            }
          }

          if ((!obj.info_->sssr() || (mst == lst && nst == lst)) && !obj.info_->shift_imag()) {
            obj.e0_ = 2.0 * obj.info_->shift();
            obj.l2 = obj.t2all_[lst]->at(nst);
            obj.t2 = obj.t2all_[lst]->at(mst);
            dec = obj.make_deci2q(/*zero=*/true);
            while (!dec->done())
              dec->next_compute();
            obj.add_total(llhJI);
          }
        }

        if (!obj.info_->sssr() || nst == mst) {
          const bool l_is_zero = batch_queues && (obj.lall_[mst]->at(nst)->norm() == 0.0);
          if (batch_queues) {
            const double mmhJI = (mheffJ * mheffI + mheffI * mheffJ) * 0.5;
            if (obj.info_->orthogonal_basis()) {
              add_cached_deci_to(obj, deci3_cache[mst], mmhJI);
              add_cached_deci_to(obj, deci4_mst, mmhJI);
            }
            if (l_is_zero) {
              obj.den0ci->zero(); obj.den1ci->zero(); obj.den2ci->zero(); obj.den3ci->zero(); obj.den4ci->zero();
            } else {
              obj.l2 = obj.lall_[mst]->at(nst);
              dec = obj.make_deci3q(/*zero*/true);
              while (!dec->done())
                dec->next_compute();
              dec = obj.make_deci4q(false);
              while (!dec->done())
                dec->next_compute();
            }
          } else {
            if (obj.info_->orthogonal_basis()) {
              obj.l2 = obj.lall_[mst]->at(nst)->copy();
              const double mmhJI  = (mheffJ * mheffI + mheffI * mheffJ) * 0.5;
              obj.l2->ax_plus_y(mmhJI, obj.t2all_[mst]->at(nst));
            } else {
              obj.l2 = obj.lall_[mst]->at(nst);
            }
            dec = obj.make_deci3q(/*zero*/true);
            while (!dec->done())
              dec->next_compute();

            if (obj.info_->orthogonal_basis()) {
              obj.l2 = obj.lall_[nst]->at(mst)->copy();
              const double nnhJI  = (nheffJ * nheffI + nheffI * nheffJ) * 0.5;
              obj.l2->ax_plus_y(nnhJI, obj.t2all_[nst]->at(mst));
            } else {
              obj.l2 = obj.lall_[nst]->at(mst);
            }
            dec = obj.make_deci4q(false);
            while (!dec->done())
              dec->next_compute();
          }

          for (int lst = 0; lst != nstates; ++lst) {
            if (obj.info_->sssr() && (nst != lst || mst != lst))
              continue;

            obj.e0_ = obj.info_->shift_imag() ? obj.e0all_[lst] : obj.e0all_[lst] - obj.info_->shift();
            if (obj.info_->orthogonal_basis()) {
              const double lheffJ = (*obj.heff_)(lst, targetJ);
              const double lheffI = (*obj.heff_)(lst, targetI);
              const double llhJI  = (lheffJ * lheffI + lheffI * lheffJ) * 0.5;
              if (l_is_zero) {
                if (llhJI != 0.0) {
                  obj.l2 = obj.t2all_[lst]->at(nst)->copy();
                  obj.l2->scale(llhJI * 2.0);
                } else {
                  obj.l2 = nullptr;
                }
              } else {
                obj.l2 = obj.lall_[lst]->at(nst)->copy();
                obj.l2->ax_plus_y(llhJI * 2.0, obj.t2all_[lst]->at(nst));
              }
            } else {
              obj.l2 = obj.lall_[lst]->at(nst);
            }
            if (obj.l2) {
              obj.t2 = obj.t2all_[lst]->at(mst);
              dec = obj.make_deciq(false);
              while (!dec->done())
                dec->next_compute();
              dec = obj.make_deci2q(false);
              while (!dec->done())
                dec->next_compute();
            }

            if (!l_is_zero) {
              obj.l2 = obj.t2all_[lst]->at(nst);
              obj.t2 = obj.lall_[lst]->at(mst);
              dec = obj.make_deciq(false);
              while (!dec->done())
                dec->next_compute();
              dec = obj.make_deci2q(false);
              while (!dec->done())
                dec->next_compute();
            }
          }
          obj.add_total(1.0);
        }

        // when active is divided into the blocks, den4cit is evaluated (activeblock)**2 times
        double den4factor = 1.0 / static_cast<double>(obj.active_.nblock() * obj.active_.nblock());
        obj.den4cit->scale(den4factor);

        row_out[nst] = CachedDeci{
            obj.den0cit->copy(), obj.den1cit->copy(), obj.den2cit->copy(),
            obj.den3cit->copy(), obj.den4cit->copy()};
      }
    };

    if (deci_sched.outer_teams > 1) {
      vector<vector<CachedDeci>> all_rows(nstates);
      std::exception_ptr first_exc;
      std::mutex exc_mu;
      ::bagel::thread_budget::ScopedNestedBudget nested(deci_sched.outer_teams, deci_sched.inner_threads);
#ifdef _OPENMP
      #pragma omp parallel num_threads(deci_sched.outer_teams) proc_bind(spread)
#endif
      {
        ::bagel::thread_budget::ScopedWorkerBudget wb(deci_sched.inner_threads);
        MSCASPT2 worker(*this, StateWorkerTag{});
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (int mst = 0; mst < nstates; ++mst) {
          try {
            eval_mst(worker, mst, all_rows[mst]);
          } catch (...) {
            std::lock_guard<std::mutex> lock(exc_mu);
            if (!first_exc) first_exc = std::current_exception();
          }
        }
      }
      if (first_exc) std::rethrow_exception(first_exc);
      for (int mst = 0; mst != nstates; ++mst) {
        for (int nst = 0; nst != nstates; ++nst) {
          den0ciall->emplace(nst, mst, std::move(all_rows[mst][nst].d0));
          den1ciall->emplace(nst, mst, std::move(all_rows[mst][nst].d1));
          den2ciall->emplace(nst, mst, std::move(all_rows[mst][nst].d2));
          den3ciall->emplace(nst, mst, std::move(all_rows[mst][nst].d3));
          den4ciall->emplace(nst, mst, std::move(all_rows[mst][nst].d4));
        }
      }
      stringstream ss;
      ss << "CI derivative evaluation   (state-parallel " << deci_sched.outer_teams
         << "x" << deci_sched.inner_threads << ", " << nstates << " states)";
      timer.tick_print(ss.str());
    } else {
      for (int mst = 0; mst != nstates; ++mst) {
        vector<CachedDeci> row;
        eval_mst(*this, mst, row);
        for (int nst = 0; nst != nstates; ++nst) {
          den0ciall->emplace(nst, mst, std::move(row[nst].d0));
          den1ciall->emplace(nst, mst, std::move(row[nst].d1));
          den2ciall->emplace(nst, mst, std::move(row[nst].d2));
          den3ciall->emplace(nst, mst, std::move(row[nst].d3));
          den4ciall->emplace(nst, mst, std::move(row[nst].d4));
        }
        stringstream ss; ss << "CI derivative evaluation   (" << setw(2) << mst+1 << " /" << setw(2) << nstates << ")";
        timer.tick_print(ss.str());
      }
    }
  }

  // If we have imaginary shift, construct additional density due to the shift
  if (info_->shift_imag() && info_->shift() != 0.0) {
    shared_ptr<Matrix> dshift;
    // smith_accel: smith_opt.dshift_mode = gen (default) | legacy | check
    const std::string& dshift_mode = ::bagel::smith_opt::active_config().dshift_mode;
    const bool dshift_legacy = (dshift_mode == "legacy");
    const bool dshift_need_ci = !prune_nocider || dshift_legacy || (dshift_mode == "check") || !info_->sssr();
    tie(dshift, etensor1_, etensor2_, etensor3_, etensor4_, nimag_) =
        make_d2_imag(direct4 ? &four_weights : nullptr, dshift_legacy, dshift_need_ci);
    if (dshift_mode == "check") {
      timer.tick_print("dshift (generated)");
      shared_ptr<Matrix> dl;
      shared_ptr<VecRDM<1>> l1;
      shared_ptr<VecRDM<2>> l2;
      shared_ptr<VecRDM<3>> l3, l4;
      vector<double> nl;
      tie(dl, l1, l2, l3, l4, nl) = make_d2_imag(nullptr, /*legacy=*/true, /*need_ci=*/true);
      timer.tick_print("dshift (legacy, check mode)");
      double d[5] = {0.0}, r[5] = {0.0};
      d[0] = dshift_contract::max_abs_diff(dshift->data(), dl->data(), dl->size());
      r[0] = dshift_contract::max_abs(dl->data(), dl->size());
      dshift_contract::vec_max_abs_diff(etensor1_, l1, d[1], r[1]);
      dshift_contract::vec_max_abs_diff(etensor2_, l2, d[2], r[2]);
      dshift_contract::vec_max_abs_diff(etensor3_, l3, d[3], r[3]);
      dshift_contract::vec_max_abs_diff(etensor4_, l4, d[4], r[4]);
      double dn = 0.0;
      for (size_t i = 0; i != nl.size(); ++i) dn = max(dn, fabs(nl[i] - nimag_[i]));
      const char* names[5] = {"dshift", "e1", "e2", "e3", "e4"};
      cout << "    * dshift check (generated vs legacy): max|diff| (max|legacy|)" << endl;
      for (int i = 0; i != 5; ++i)
        cout << "      o " << setw(8) << names[i] << scientific << setprecision(3) << setw(12) << d[i] << "  (" << r[i] << ")" << endl;
      cout << "      o    nimag" << scientific << setprecision(3) << setw(12) << dn << defaultfloat << endl;
    }
    *den2_ += *dshift;
    timer.tick_print("dshift");
  }

  if (direct4) {
    const int active_begin = info_->nclosed() - info_->ncore();
    const int nact = info_->nact();
    const auto ci = info_->ciwfn()->civectors();
    const auto& opt_cfg = ::bagel::smith_opt::active_config();
    const bool can_d4_par = (opt_cfg.state_parallel != "off") && mpi__
                            && mpi__->world_size() == 1 && nstates > 1;
    auto* parent_native_ctx = native_csf::current();
    const size_t p = static_cast<size_t>(nact) * static_cast<size_t>(nact);
    const size_t h = p * (p + 1) / 2;
    const size_t ndet = ci->det()->size();
    const bool has_csf_hint = (parent_native_ctx != nullptr) || !opt_cfg.rdm4_csf_table.empty();
    const size_t slab_bytes = std::min<size_t>(
        192ull * 1024 * 1024,
        (has_csf_hint ? std::min<size_t>(ndet, 65536) : ndet) * (h + p) * sizeof(double));
    const size_t first_bytes = has_csf_hint ? 0 : (ndet * p * sizeof(double));
    const size_t d4_worker_bytes = slab_bytes + first_bytes + 64ull * 1024 * 1024;
    const size_t state_budget_bytes = opt_cfg.state_memory_mb * 1024ull * 1024ull;
    const auto d4_sched = can_d4_par
        ? ::bagel::thread_budget::choose_state_schedule(
              nstates, ::bagel::thread_budget::total_threads(),
              d4_worker_bytes, state_budget_bytes,
              opt_cfg.state_teams, opt_cfg.state_inner_threads)
        : ::bagel::thread_budget::StateSchedule{1, ::bagel::thread_budget::total_threads()};

    if (d4_sched.outer_teams > 1) {
      using LowerTuple = std::tuple<shared_ptr<RDM<1>>, shared_ptr<RDM<2>>, shared_ptr<RDM<3>>, shared_ptr<RDM<4>>>;
      vector<LowerTuple> lowers(nstates);
      for (int state = 0; state != nstates; ++state)
        lowers[state] = feed_rdm(state, state, false);
      vector<shared_ptr<RDM<1>>> actions(nstates);
      std::exception_ptr first_exc;
      std::mutex exc_mu;
      ::bagel::thread_budget::ScopedNestedBudget nested(d4_sched.outer_teams, d4_sched.inner_threads);
#ifdef _OPENMP
      #pragma omp parallel num_threads(d4_sched.outer_teams) proc_bind(spread)
#endif
      {
        ::bagel::thread_budget::ScopedWorkerBudget wb(d4_sched.inner_threads);
        native_csf::TargetScope native_guard(parent_native_ctx);
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (int state = 0; state < nstates; ++state) {
          try {
            actions[state] = rdm4_vjp(ci, state, *four_weights[state],
                                      *get<1>(lowers[state]), *get<2>(lowers[state]));
          } catch (...) {
            std::lock_guard<std::mutex> lock(exc_mu);
            if (!first_exc) first_exc = std::current_exception();
          }
        }
      }
      if (first_exc) std::rethrow_exception(first_exc);
      for (int state = 0; state != nstates; ++state)
        for (int col = 0; col != nact; ++col)
          for (int row = 0; row != nact; ++row)
            den2_->element(active_begin + row, active_begin + col) += actions[state]->element(row, col);
    } else {
      for (int state = 0; state != nstates; ++state) {
        // The earlier denominator already consumed the weighted four-RDM. The
        // complete signed orbital-pair derivative is required only at this point.
        auto lower = feed_rdm(state, state, false);
        auto action = rdm4_vjp(ci, state, *four_weights[state], *get<1>(lower), *get<2>(lower));
        for (int col = 0; col != nact; ++col)
          for (int row = 0; row != nact; ++row)
            den2_->element(active_begin + row, active_begin + col) += action->element(row, col);
      }
    }
    timer.tick_print("Direct four-RDM contraction");
  }

  if (!nocider && info_->nact()) {
    do_rdm_deriv(1.0);
    timer.tick_print("CI derivative contraction");
  }
}

#endif
