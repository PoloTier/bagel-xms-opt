//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: CASA.cc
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


#include <iostream>
#include <iomanip>
#include <src/smith/casa/CASA.h>
#include <chrono>
#include <cstdlib>
#include <src/util/math/linearRM.h>
#include <src/smith/caspt2/subspace_products.h>
#include <src/smith/caspt2/fused_casa_kernels.h>

using namespace std;
using namespace bagel;
using namespace bagel::SMITH;

CASA::CASA::CASA(shared_ptr<const SMITH_Info<double>> ref) : SpinFreeMethod(ref) {
  eig_ = f1_->diag();
  nstates_ = ref->nact() ? ref->ciwfn()->nstates() : 1;

  // MS-CASA: t2 and s as MultiTensor (t2all, sall)
  for (int i = 0; i != nstates_; ++i) {
    auto tmp = make_shared<MultiTensor>(nstates_);
    auto tmp2 = make_shared<MultiTensor>(nstates_);
    for (int j = 0; j != nstates_; ++j)
      if (!info_->sssr() || i == j) {
        (*tmp)[j] = init_amplitude();
        (*tmp2)[j] = init_residual();
      }
    t2all_.push_back(tmp);
    sall_.push_back(tmp2);
    rall_.push_back(tmp2->clone());
  }
  energy_.resize(nstates_);
  pt2energy_.resize(nstates_);
}


void CASA::CASA::solve() {
  Timer timer;
  print_iteration();

  // <proj_jst|H|0_K> set to sall in ms-caspt2
  for (int istate = 0; istate != nstates_; ++istate) { //K states
    t2all_[istate]->fac(istate) = 0.0;
    sall_[istate]->fac(istate)  = 0.0;

    for (int jst=0; jst != nstates_; ++jst) { // <jst|
      if (info_->sssr() && jst != istate)
        continue;
      set_rdm(jst, istate);
      s = sall_[istate]->at(jst);
      shared_ptr<Queue> sourceq = make_sourceq(false, jst == istate);
      while(!sourceq->done())
        sourceq->next_compute();
    }
  }

  // solve linear equation for t amplitudes
  t2all_ = solve_linear(sall_, t2all_);
  timer.tick_print("CASA energy evaluation");
  cout << endl;

  // Compute and print energy
  for (int istate = 0; istate != nstates_; ++istate) {
    pt2energy_[istate] = energy_[istate]+(*eref_)(istate,istate);
    cout << "    * CASA energy : state " << setw(2) << istate << fixed << setw(20) << setprecision(10) << pt2energy_[istate] <<endl;
  }

  // MS-CASA
  if (info_->do_ms() && nstates_ > 1) {
    heff_ = make_shared<Matrix>(nstates_, nstates_);

    for (int ist = 0; ist != nstates_; ++ist) {
      auto sist = make_shared<MultiTensor>(nstates_);
      for (int jst = 0; jst != nstates_; ++jst) {
        if (sall_[ist]->at(jst)) {
          sist->at(jst) = sall_[ist]->at(jst);
        } else {
          set_rdm(jst, ist);
          s = init_residual();
          shared_ptr<Queue> sourceq = make_sourceq(false, jst == ist);
          while(!sourceq->done())
            sourceq->next_compute();
          sist->at(jst) = s;
        }
      }

      for (int jst = 0; jst != nstates_; ++jst) {
        if (ist == jst) {
          // set diagonal elements
          (*heff_)(ist, ist) = pt2energy_[ist];
        } else {
          // set off-diag elements
          // 1/2 [ <1g | H | Oe> + <0g |H | 1e > ]
          (*heff_)(jst, ist) = dot_product_transpose(sist, t2all_[jst]) + (*eref_)(jst, ist);
        }
      }
    }
    heff_->symmetrize();

    // print out the effective Hamiltonian
    cout << endl;
    cout << "    * MS-CASA Heff";
    for (int ist = 0; ist != nstates_; ++ist) {
      cout << endl << "      ";
      for (int jst = 0; jst != nstates_; ++jst)
        cout << setw(20) << setprecision(10) << (*heff_)(ist, jst);
    }
    cout << endl << endl;

    VectorB eig(nstates_);
    heff_->diagonalize(eig);
    copy_n(eig.data(), nstates_, pt2energy_.data());

    // print out the eigen vector
    cout << endl;
    cout << "    * MS-CASA rotation matrix";
    for (int ist = 0; ist != nstates_; ++ist) {
      cout << endl << "      ";
      for (int jst = 0; jst != nstates_; ++jst)
        cout << setw(20) << setprecision(10) << (*heff_)(ist, jst);
    }
    cout << endl << endl;

    // energy printout
    for (int istate = 0; istate != nstates_; ++istate)
      cout << "    * MS-CASA energy : state " << setw(2) << istate << fixed << setw(20) << setprecision(10) << pt2energy_[istate] << endl;
    cout << endl << endl;
  } else {
    heff_ = make_shared<Matrix>(1,1);
    heff_->element(0,0) = 1.0;
  }
  energy_ = pt2energy_;
}


// function to solve linear equation
vector<shared_ptr<MultiTensor_<double>>> CASA::CASA::solve_linear(vector<shared_ptr<MultiTensor_<double>>> s, vector<shared_ptr<MultiTensor_<double>>> t) {
  Timer mtimer;
  // ms-caspt2: R_K = <proj_jst| H0 - E0_K |1_ist> + <proj_jst| H |0_K> is set to rall
  // loop over state of interest
  bool converged = true;

  e0f_ = e0all_;
  for (int ist = 0; ist != nstates_; ++ist)
    e0all_[ist] = info_->ref()->energy(ist);

  for (int i = 0; i != nstates_; ++i) {  // K states
    bool conv = false;
    double error = 0.0;
    e0_ = e0all_[i] - info_->shift();
    energy_[i] = 0.0;
    // set guess vector
    t[i]->zero();
    if (s[i]->rms() < 1.0e-15) {
      print_iteration(0, 0.0, 0.0, mtimer.tick());
      if (i+1 != nstates_) cout << endl;
      continue;
    } else {
      update_amplitude_casa(t[i], s[i], i);
    }

    const bool use_fused_rm = dagopt::casa_linear_rm_enabled() && mpi__->size() == 1;
    const bool iter_prof = [] { const char* e = std::getenv("BAGEL_CASA_ITER_PROFILE"); return e && std::string(e) == "1"; }();
    auto now_s = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    if (use_fused_rm) {
      static const bool ann = [] { std::cout << "CASA_LINEAR_RM active (in-place CASPT2LinearRM + omp zero/norm)" << std::endl; return true; }();
      (void)ann;
    }
    auto solver = make_shared<CASPT2::CASPT2LinearRM>(info_->davidson_subspace(), s[i]);
    dagopt::active_casa_gamma_cache().clear();
    struct CasaCacheGuard {
      ~CasaCacheGuard() { dagopt::active_casa_gamma_cache().clear(); }
    } casa_cache_guard;
    double pt_zero = 0, pt_exec = 0, pt_diag = 0, pt_sol = 0, pt_upd = 0;
    int iter = 0;
    int iters_done = 0;
    for ( ; iter != info_->maxiter(); ++iter) {
      ++iters_done;
      const double t0 = iter_prof ? now_s() : 0.0;
      if (use_fused_rm) {
        CASPT2::parallel_zero_multitensor(*rall_[i]);
        CASPT2::parallel_norm_and_scale_multitensor(*t[i]);
      } else {
        rall_[i]->zero();
        const double norm = t[i]->norm();
        t[i]->scale(1.0/norm);
      }
      const double t1 = iter_prof ? now_s() : 0.0;

      // compute residuals named r for each K
      for (int jst = 0; jst != nstates_; ++jst) { // jst bra vector
        for (int ist = 0; ist != nstates_; ++ist) { // ist ket vector
          if (info_->sssr() && (jst != i || ist != i))
            continue;
          // first term <proj_jst| H0 - E0_K |1_ist>
          set_rdm(jst, ist);
          dagopt::active_casa_gamma_cache().set_state_pair(jst, ist);
          t2 = t[i]->at(ist);
          r = rall_[i]->at(jst);

          // compute residuals named r for each K
          const double e0save = e0_;
          e0_ = e0all_[i] - e0all_[ist];
          const double tq0 = iter_prof ? now_s() : 0.0;
          shared_ptr<Queue> queue = make_residualq(false, jst == ist);
          while (!queue->done())
            queue->next_compute();
          const double tq1 = iter_prof ? now_s() : 0.0;
          diagonal(r, t2, jst == ist);
          if (iter_prof) {
            const double tq2 = now_s();
            pt_exec += tq1 - tq0;
            pt_diag += tq2 - tq1;
          }
          e0_ = e0save;
        }
      }
      if (use_fused_rm) { t2.reset(); r.reset(); }
      const double t2s = iter_prof ? now_s() : 0.0;

      // solve using subspace updates
      if (use_fused_rm) {
        auto c_in = std::move(t[i]);
        auto s_in = std::move(rall_[i]);
        rall_[i] = solver->compute_residual(std::move(c_in), std::move(s_in));
      } else {
        rall_[i] = solver->compute_residual(t[i], rall_[i]);
      }
      const double res_norm = solver->has_last_residual_norm() ? solver->last_residual_norm() : rall_[i]->norm();
      error = res_norm / pow(rall_[i]->size(), 0.25);
      conv = error < info_->thresh();

      const bool need_e = (!use_fused_rm) || conv || (iter + 1 == info_->maxiter());
      if (need_e) {
        t[i] = use_fused_rm ? solver->take_civec() : solver->civec();
        energy_[i] = detail::real(dot_product_transpose(s[i], t[i]));
        energy_[i] += detail::real(dot_product_transpose(rall_[i], t[i]));
      }
      const double t3s = iter_prof ? now_s() : 0.0;
      print_iteration(iter, energy_[i], error, mtimer.tick());

      // compute delta t2 and update amplitude
      if (!conv) {
        if (use_fused_rm) {
          if (!t[i]) t[i] = solver->take_recycled_or_clone_c(/*zero_it=*/true);
          else CASPT2::parallel_zero_multitensor(*t[i]);
        } else {
          t[i]->zero();
        }
        update_amplitude_casa(t[i], rall_[i], i);
      }
      if (iter_prof) {
        const double t4s = now_s();
        pt_zero += t1 - t0;
        pt_sol += t3s - t2s;
        pt_upd += t4s - t3s;
      }
      if (conv) break;
    }
    if (iter_prof) {
      auto& gc = dagopt::active_casa_gamma_cache();
      std::clog << std::fixed << std::setprecision(3)
                << "CASA_ITER_PROFILE state=" << i << " iters=" << iters_done
                << " zero_norm=" << pt_zero << " exec_q=" << pt_exec
                << " gamma_build=" << gc.build_s()
                << " gamma_builds=" << gc.builds() << " gamma_hits=" << gc.hits()
                << " diag=" << pt_diag << " solver=" << pt_sol << " update=" << pt_upd << std::endl;
    }
    dagopt::active_casa_gamma_cache().clear();
    if (i+1 != nstates_) cout << endl;
    converged &= conv;
  }
  print_iteration(!converged);
  return t;
}


// Update_amplitude is hard-coded to use the Fock matrix, so we substitute in CASPT2 e0 here
void CASA::CASA::update_amplitude_casa(std::shared_ptr<MultiTensor> t, std::shared_ptr<const MultiTensor> r, const int istate) {
  vector<double> e0allsave = e0all_;
  double e0save = e0_;

  e0all_ = e0f_;
  e0_ = e0all_[istate] - info_->shift();

  update_amplitude(t, r);

  e0all_ = e0allsave;
  e0_ = e0save;
}

void CASA::CASA::solve_gradient(const int targetJ, const int targetI, shared_ptr<const NacmType> nacmtype, const bool nocider) {
  throw runtime_error("Gradients are not implemented for CAS/A.");
}

#endif
