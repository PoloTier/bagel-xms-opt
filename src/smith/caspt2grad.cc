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
#include <limits>
#include <mutex>
#include <unordered_map>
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
#include <src/prop/multipole.h>
#include <src/prop/hyperfine.h>
#include <src/prop/moprint.h>
#include <src/util/f77.h>
#include <src/util/namd/atomic_following_transport.h>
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

  const size_t nbas = geom_->nbasis();
  const size_t naux = geom_->naux();
  const size_t qrs_bytes = naux * nbas * nbas * sizeof(double);
  size_t max_batch_bytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;
  const auto mem_snap = ::bagel::thread_budget::query_memory_snapshot();
  if (mem_snap.available_bytes > 0)
    max_batch_bytes = std::min<size_t>(max_batch_bytes, static_cast<size_t>(mem_snap.available_bytes / 4));
  const size_t max_k = (qrs_bytes > 0) ? std::max<size_t>(1, max_batch_bytes / qrs_bytes) : std::max<size_t>(1, jobs.size());

  vector<PreparedCASPT2GradTarget> pending;
  auto flush_pending = [&]() {
    if (pending.empty()) return;
    Timer gtimer;
    vector<GradContractTarget> ctargets;
    ctargets.reserve(pending.size());
    for (const auto& p : pending)
      ctargets.push_back(p.target);
    if (pending.size() > 1 && mpi__->rank() == 0)
      cout << "    * GradInt multi-target batch: contracting " << pending.size() << " targets in single integral pass" << endl;
    vector<shared_ptr<GradFile>> grads = contract_gradient_batch(ctargets);
    for (size_t k = 0; k < pending.size(); ++k) {
      const auto& p = pending[k];
      if ((p.jobtitle == "nacme") && !(p.gradinfo->nacmtype()->is_noweight()))
        grads[k]->scale(1.0 / p.egap);
      grads[k]->print();
      energy_ = (p.jobtitle == "force") ? p.energy : 0.0;
      outs[p.orig_idx] = grads[k];
    }
    gtimer.tick_print("Gradient integral contraction");
    pending.clear();
  };

  for (size_t idx = 0; idx < jobs.size(); ++idx) {
    const string& jobtitle = jobs[idx].first;
    const shared_ptr<const GradInfo>& gradinfo = jobs[idx].second;
    if (!gradinfo->cider_eval()) {
      flush_pending();
      outs[idx] = compute(jobtitle, gradinfo);
      continue;
    }
    PreparedCASPT2GradTarget prep = prepare_caspt2_grad_target(task_, geom_, ref_, dipole_, jobtitle, gradinfo);
    prep.orig_idx = idx;
    if (!prep.needs_grad) {
      flush_pending();
      outs[idx] = make_shared<GradFile>(geom_->natom());
      continue;
    }
    pending.push_back(std::move(prep));
    if (pending.size() >= max_k)
      flush_pending();
  }
  flush_pending();
  return outs;
#else
  throw logic_error("CASPT2 gradients require SMITH-generated code. Please compile BAGEL with --enable-smith");
  return vector<shared_ptr<GradFile>>();
#endif
}
