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

#include <cstdlib>
#include <chrono>
#include <cerrno>
#include <limits>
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
  static ZProfileStats st;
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

struct ZOrbitalCache {
  bool ready = false;
  size_t naux = 0, nbasis = 0, nmobasis = 0, nocca = 0;
  int nclosed = 0, nact = 0;

  // For complete_orbital_sigma (orb_tmp01)
  shared_ptr<const DFFullDist> fulld;
  shared_ptr<const DFFullDist> fulld_J;
  shared_ptr<const Matrix> M0; // halfj_->form_2index(fulld, 2.0), (nbasis x nocca)
  vector<double> P_work;       // (naux * nbasis * nocca)

  // For orb_4idx (active + closed-active slices of fullb)
  vector<double> fb_aa; // (naux x nact*nact)
  vector<double> fb_tr; // (naux)
  vector<double> fb_ca; // (naux*nclosed x nact), fb(D, k, nclosed+a)
  vector<double> fb_ac; // (naux*nclosed x nact), fb(D, nclosed+a, k)
  vector<double> fz_aa;
  vector<double> fz_tr;
  vector<double> fz_ca;

  // For compute_amat_from_rdms
  shared_ptr<const Matrix> core_fock_act;   // coeff_^T * core_fock * acoeff (nmobasis x nact)
  shared_ptr<const DFHalfDist> half_act;    // fci_->jop()->mo2e_1ext()
  shared_ptr<const DFFullDist> full_act_jj; // half_act->apply_JJ()->compute_second_transform(acoeff)
  shared_ptr<const DFFullDist> half_oc_jj;  // half_act->compute_second_transform(ocoeff)->apply_JJ()
  shared_ptr<const DFHalfDist> half_closed_df; // geom_->df()->compute_half_transform(ocoeff), (naux x nclosed x nbasis)
  vector<double> halfd_work; // (naux * nact * nclosed)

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
    if (geom.df()->block(0)->b2size() != nbasis || halfj->block(0)->asize() != naux || fullb->block(0)->asize() != naux)
      return;

    shared_ptr<RDM<1>> rdm1_av = nact ? ref.rdm1_av()->copy() : nullptr;
    shared_ptr<RDM<2>> rdm2_av = nact ? ref.rdm2_av()->copy() : nullptr;
    fulld = nact ? fullb->apply_2rdm(*rdm2_av, *rdm1_av, nclosed, nact) : fullb->apply_closed_2RDM();
    M0 = halfj->form_2index(fulld, 2.0);
    fulld_J = fulld->apply_J();
    P_work.resize(naux * nbasis * nocca);

    if (nact > 0) {
      const double* fb = fullb->block(0)->data();
      fb_aa.resize(naux * nact * nact);
      for (int i = 0; i < nact; ++i)
        for (int j = 0; j < nact; ++j)
          copy_n(fb + naux * ((nclosed + j) + nocca * (nclosed + i)), naux,
                 fb_aa.data() + naux * (j + nact * i));
      fb_tr.assign(naux, 0.0);
      for (int k = 0; k < nclosed; ++k)
        blas::ax_plus_y_n(1.0, fb + naux * (k + nocca * k), naux, fb_tr.data());
      fb_ca.resize(naux * nclosed * nact);
      fb_ac.resize(naux * nclosed * nact);
      for (int a = 0; a < nact; ++a)
        for (int k = 0; k < nclosed; ++k) {
          copy_n(fb + naux * (k + nocca * (nclosed + a)), naux,
                 fb_ca.data() + naux * (k + nclosed * a));
          copy_n(fb + naux * ((nclosed + a) + nocca * k), naux,
                 fb_ac.data() + naux * (k + nclosed * a));
        }
      fz_aa.resize(naux * nact * nact);
      fz_tr.resize(naux);
      fz_ca.resize(naux * nclosed * nact);

      const MatView acoeff = coeff.slice(nclosed, nclosed + nact);
      core_fock_act = make_shared<Matrix>(coeff % (*fci->jop()->core_fock() * acoeff));
      half_act = fci->jop()->mo2e_1ext();
      if (half_act && half_act->block().size() == 1) {
        full_act_jj = half_act->apply_JJ()->compute_second_transform(acoeff);
        if (nclosed > 0) {
          const MatView ocoeff = coeff.slice(0, nclosed);
          half_oc_jj = half_act->compute_second_transform(ocoeff)->apply_JJ();
          half_closed_df = geom.df()->compute_half_transform(ocoeff);
          halfd_work.resize(naux * nact * nclosed);
        }
      }
    }
    ready = true;
  }
};

ZOrbitalCache*& active_zorb_cache() {
  static ZOrbitalCache* ptr = nullptr;
  return ptr;
}

struct ScopedZOrbitalCache {
  ZOrbitalCache* prev;
  explicit ScopedZOrbitalCache(ZOrbitalCache* cur) : prev(active_zorb_cache()) {
    active_zorb_cache() = cur;
  }
  ~ScopedZOrbitalCache() { active_zorb_cache() = prev; }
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
  csf_sigma::Operator op_;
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
      op_(table_), n_(ref.det()->norb()), weights_(std::move(weights)), reference_(ref.ij()), pairs_(ref.ij()),
      check(z_option("BAGEL_Z_CSF_CHECK")) {
    if (ref.ij()!=weights_.size()) throw invalid_argument("Z CSF weights disagree with reference roots");
    for (size_t i=0; i<ref.ij(); ++i) {
      const double r=op_.project(ref.data(i)->data(),reference_[i]);
      fixed_residual=std::max(fixed_residual,r);
      if (!(r<=1.e-8)) fixed_singlet_=false;
    }
    if (fixed_singlet_)
      for (size_t i=0; i<ref.ij(); ++i) op_.prepare(reference_[i],pairs_[i]);
  }

  shared_ptr<Dvec> fixed_sigma(const Dvec& ref, const MOFile& jop) {
    if (!fixed_singlet_) { fallback_fixed+=ref.ij(); return nullptr; }
    const auto start=chrono::steady_clock::now();
    auto result=ref.clone();
    for (size_t i=0; i<ref.ij(); ++i) {
      op_.apply(pairs_[i],jop,work_,image_,row_tile_,profile_sigma_ ? &fixed_timing_ : nullptr);
      op_.expand(image_,result->data(i)->data());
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
      const double r=op_.project(z.data(i)->data(),trial[i]);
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
        op_.apply(packed_,*jop,work_,image_,row_tile_,profile_sigma_ ? &trial_timing_ : nullptr);
        op_.expand(image_,result->data(i)->data());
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

// A reference and a trial have one CSF per row and one adiabatic root per column.
// All CI-dependent terms of the constrained Hessian use this representation.
class bagel::NativeZAction {
  shared_ptr<const csf_rdm4::Table> table_;
  csf_sigma::Operator op_;
  const int n_, rows_, states_;
  vector<double> weights_;
  vector<vector<double>> reference_, pairs_;
  vector<double> trial_, ordered_, packed_, work_, image_;
  const size_t tile_ = csf_sigma_tile();

  void check_shape(const Matrix& ci) const {
    if (ci.ndim()!=rows_ || ci.mdim()!=states_)
      throw invalid_argument("native CSF response matrix has incompatible dimensions");
  }

public:
  NativeZAction(shared_ptr<const csf_rdm4::Table> table, shared_ptr<const Matrix> reference,
                vector<double> weights)
    : table_(std::move(table)), op_(table_), n_(table_->norb()), rows_(table_->ncsf()),
      states_(weights.size()), weights_(std::move(weights)), reference_(states_), pairs_(states_) {
    if (!reference || !states_) throw invalid_argument("missing native CSF reference");
    check_shape(*reference);
    for (int s=0; s<states_; ++s) {
      const double* c=reference->element_ptr(0,s);
      reference_[s].assign(c,c+rows_);
      op_.prepare(reference_[s],pairs_[s]);
    }
  }

  // Sum g_ij E_ij|C_s> directly in CSFs before applying the CI/orbital scaling.
  void add_frozen_core(Matrix& source,const Matrix& gzcore,int nclosed) {
    check_shape(source);
    const int p=n_*n_;
    vector<double> g(p);
    for (int j=0;j<n_;++j) for (int i=0;i<n_;++i)
      g[i+j*n_]=gzcore.element(i+nclosed,j+nclosed);
    for (int s=0;s<states_;++s) {
      table_->first(reference_[s],ordered_);
      dgemv_("N",rows_,p,1.0,ordered_.data(),rows_,g.data(),1,1.0,source.element_ptr(0,s),1);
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
    vector<double> reference_ordered;
    for (int s=0;s<states_;++s) {
      const double* col=z.element_ptr(0,s);
      trial_.assign(col,col+rows_);
      table_->first(trial_,ordered_);
      table_->first(reference_[s],reference_ordered);
      const double beta=s ? 1.0 : 0.0;
      dgemv_("T",rows_,p,weights_[s],ordered_.data(),rows_,reference_[s].data(),1,beta,one->data(),1);
      dgemm_("T","N",p,p,rows_,weights_[s],reference_ordered.data(),rows_,ordered_.data(),rows_,beta,gram.data(),p);
    }
    for (int l=0;l<n_;++l) for (int k=0;k<n_;++k)
      for (int j=0;j<n_;++j) for (int i=0;i<n_;++i)
        two->element(i,j,k,l)=gram.element(j+i*n_,k+l*n_)-(j==k ? one->element(i,l) : 0.0);
    return make_tuple(one,two);
  }

  // <Z|E_ij(S_A)|C> supplies the orbital image. Reuse each trial's ordered
  // excitations for H|Z> when an antisymmetric Hessian image is requested.
  tuple<shared_ptr<RDM<1>>,shared_ptr<RDM<2>>> trial(const Matrix& z, const MOFile* h, shared_ptr<Matrix>& sigma) {
    check_shape(z);
    const int p=n_*n_, q=n_*(n_+1)/2;
    Matrix gram(p,q+1,true);
    if (h) {
      sigma=make_shared<Matrix>(rows_,states_,true);
      packed_.resize(size_t(rows_)*q);
    }
    const bool prof = zprof().enabled;
    for (int s=0;s<states_;++s) {
      const double* col=z.element_ptr(0,s);
      trial_.assign(col,col+rows_);
      const double t0 = prof ? znow() : 0.0;
      table_->first(trial_,ordered_);
      const double t1 = prof ? znow() : 0.0;
      const double beta=s ? 1.0 : 0.0;
      dgemm_("T","N",p,q,rows_,weights_[s],ordered_.data(),rows_,pairs_[s].data(),rows_,beta,gram.data(),p);
      dgemv_("T",rows_,p,weights_[s],ordered_.data(),rows_,reference_[s].data(),1,beta,gram.element_ptr(0,q),1);
      const double t2 = prof ? znow() : 0.0;
      if (h) {
        z_trial_plan::project(n_,rows_,ordered_.data(),packed_.data());
        const double t3 = prof ? znow() : 0.0;
        csf_sigma::ApplyTiming at;
        op_.apply(packed_,*h,work_,image_,tile_,prof ? &at : nullptr);
        copy(image_.begin(),image_.end(),sigma->element_ptr(0,s));
        if (prof) {
          zprof().trial_proj += t3 - t2;
          zprof().trial_gemm += at.gemm_seconds;
          zprof().trial_reduce += at.reduce_seconds;
        }
      }
      if (prof) {
        zprof().trial_first += t1 - t0;
        zprof().trial_gram += t2 - t1;
      }
    }
    return response_rdms(gram,n_,true);
  }

  // Finish (lambda * Htilde[kappa] C + (H-E_s) Z_s) / lambda^2.
  void finish_ci(const Matrix& z, const MOFile& htilde, const FCI& fci, double core_energy,
                 double lambda, Matrix& sigma) {
    const bool prof = zprof().enabled;
    for (int s=0;s<states_;++s) {
      csf_sigma::ApplyTiming at;
      op_.apply(pairs_[s],htilde,work_,image_,tile_,prof ? &at : nullptr);
      if (prof) {
        zprof().fin_gemm += at.gemm_seconds;
        zprof().fin_reduce += at.reduce_seconds;
      }
      double* out=sigma.element_ptr(0,s);
      blas::ax_plus_y_n(lambda,image_.data(),rows_,out);
      blas::ax_plus_y_n(core_energy-fci.energy(s),z.element_ptr(0,s),rows_,out);
    }
    sigma.scale(1.0/(lambda*lambda));
  }
};

// All trial-dependent statistics and reference intermediates belong to a single solve.
struct bagel::ZKHContext {
  using Clock = chrono::steady_clock;
  bool timed;
  unique_ptr<ZCSFAction> csf;
  unique_ptr<KHReferenceExcitations> cache;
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

CPCASSCF::CPCASSCF(shared_ptr<const PairFile<Matrix, Dvec>> grad, shared_ptr<const Dvec> civ, shared_ptr<const DFHalfDist> h,
                   shared_ptr<const Reference> r, shared_ptr<FCI_base> f, const int ncore, const bool imag, shared_ptr<const Matrix> coeff)
: grad_(grad), civector_(civ), halfj_(h), ref_(r), geom_(r->geom()), fci_native_(f), ncore_(ncore), imag_(imag), coeff_(coeff ? coeff : ref_->coeff()) {

  // FCI object in CPCASSCF should be Knowles--Handy (due to form_sigma)
  if (ref_->nact())
    fci_ = make_shared<KnowlesHandy>(fci_native_->conv_to_ciwfn(), r);

  if (ref_->nact() && coeff_ != ref_->coeff())
    fci_->update(coeff_);

  qvec_ = ref_->nact() ? make_shared<Qvec>(coeff_->mdim(), ref_->nact(), coeff_, ref_->nclosed(), fci_, ref_->rdm2_av()) : nullptr;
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
    auto fact_ao = make_shared<Fock<1>>(geom_, fci_->jop()->core_fock()->clone(), nullptr, acoeff * *rdm1av, /*grad*/false, /*rhf*/true);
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

  // RI determinant space
  auto detex = nact ? make_shared<Determinants>(fci_->norb(), fci_->nelea(), fci_->neleb(), false, /*mute=*/true)
                    : make_shared<Determinants>();
  assert(!nact || fci_->norb() == nact);

  const MatView ocoeff = coeff_->slice(0, nocca);

  // some DF vectors
  shared_ptr<const DFFullDist> fullb = halfj_->compute_second_transform(ocoeff);
  profile_timer.tick_print("Z-CASSCF setup: occupied DF transform");

  // making denominator...
  shared_ptr<PairFile<Matrix, Dvec>> denom;
  shared_ptr<Matrix> orb_denom;
  tie(orb_denom,fock_,fockinact_)=compute_orb_denom_and_fock();
  if (!native_csf::current()) {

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
    denom = make_shared<PairFile<Matrix, Dvec>>(orb_denom, d1);
  }
  profile_timer.tick_print("Z-CASSCF setup: denominator and Fock");

  // frozen core contributions
  shared_ptr<Matrix> zcore, gzcore;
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

    // The old implementation evaluated
    //   (F[C sqrt(I + lambda zcore / 2)] - F[C]) / lambda,
    // using two full-rank Fock builds.  Since the two-electron Fock operator is
    // linear in its density, this is exactly J[C zcore C^T] -
    // K[C zcore C^T] / 2.  Factor the generally indefinite zcore into positive
    // and negative low-rank parts and build that response directly.
    Matrix zvec(*zcore);
    VectorB zeig(nmobasis);
    zvec.diagonalize(zeig);

    int npositive = 0;
    int nnegative = 0;
    for (int i = 0; i != nmobasis; ++i) {
      if (zeig(i) > numerical_zero__)
        ++npositive;
      else if (zeig(i) < -numerical_zero__)
        ++nnegative;
    }

    auto spectral_factor = [&](const bool positive, const int nvec) {
      shared_ptr<Matrix> out;
      if (nvec) {
        out = make_shared<Matrix>(nmobasis, nvec);
        int ivec = 0;
        for (int i = 0; i != nmobasis; ++i) {
          const bool selected = positive ? zeig(i) > numerical_zero__ : zeig(i) < -numerical_zero__;
          if (!selected) continue;
          copy_n(zvec.element_ptr(0, i), nmobasis, out->element_ptr(0, ivec));
          blas::scale_n(sqrt(fabs(zeig(i))), out->element_ptr(0, ivec), nmobasis);
          ++ivec;
        }
        assert(ivec == nvec);
      }
      return out;
    };

    auto positive = spectral_factor(true, npositive);
    auto negative = spectral_factor(false, nnegative);
    response_timer.tick_print("Z response detail: spectral factorization");

    gzcore = make_shared<Matrix>(nmobasis, nmobasis);
    auto zeroao = make_shared<Matrix>(coeff_->ndim(), coeff_->ndim());
    auto add_response = [&](shared_ptr<const Matrix> factor, const double sign) {
      if (!factor) return;
      auto response_coeff = make_shared<Matrix>(*coeff_ * *factor);
      auto response_fock = make_shared<Fock<1>>(geom_, zeroao, nullptr, response_coeff, false, true,
                                                0.5 * sign, 0.5 * sign);
      *gzcore += *coeff_ % *response_fock * *coeff_;
    };
    add_response(positive,  1.0);
    add_response(negative, -1.0);
    response_timer.tick_print("Z response detail: low-rank Fock");

    cout << "    * Z response spectral rank: " << npositive + nnegative << " / " << nmobasis
         << " (" << npositive << " positive, " << nnegative << " negative)" << endl;
  }
  profile_timer.tick_print("Z-CASSCF setup: frozen-core/XMS response");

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
  ZOrbitalCache zorb_cache;
  if (zcasscf_fast_orb_enabled()) {
    zorb_cache.init(*geom_, *ref_, *coeff_, halfj_, fullb, fci_);
    if (zorb_cache.ready && mpi__->rank() == 0)
      cout << "    * CASOPT Z-CASSCF df_cached active (cached_fulld_J, fast_tmp01, cached_amat, active_4idx)" << endl;
  }
  ScopedZOrbitalCache zorb_scope(zorb_cache.ready ? &zorb_cache : nullptr);
  if (auto* ctx=native_csf::current()) {
    if (!ctx->source || !ctx->table) throw logic_error("native CSF response lacks a CI source");
    const int states=ref_->nstate();
    const auto refs=ctx->reference(*civector_);
    vector<double> weights(states), energies(states);
    for (int s=0;s<states;++s) {
      weights[s]=fci_->weight(s);
      energies[s]=fci_->energy(s)-geom_->nuclear_repulsion()-fci_->core_energy();
    }
    NativeZAction action(ctx->table,refs,weights);
    auto ci=ctx->source->copy();
    auto orb=grad_->first()->copy();
    for (int s=0;s<states;++s)
      dscal_(ci->ndim(),1.0/weights[s],ci->element_ptr(0,s),1);
    if (zcore) {
      orb->ax_plus_y(2.0,*fock_ * *zcore + *gzcore * *ref_->rdm1_mat()->resize(nmobasis,nmobasis));
      action.add_frozen_core(*ci,*gzcore,nclosed);
    }
    orb->antisymmetrize();
    purify(*orb,nclosed,nact,nvirt);
    native_csf::project(*ci,*refs,project_all);
    const size_t ndet=ctx->table->ndet();
    const double lambda=max(sqrt(static_cast<double>(ndet)*states/orb->size()),1.0);
    ci->scale(1./lambda);
    auto source=make_shared<native_csf::Vector>(orb,ci);
    auto ci_denom=native_csf::ci_denominator(*ctx->table,*fci_->jop(),energies,lambda);
    auto cinv=make_shared<const Matrix>(*coeff_ % Overlap(geom_));
    auto apply=[&](const shared_ptr<native_csf::Vector>& v) {
      const bool prof = zprof().enabled;
      const double t0 = prof ? znow() : 0.0;
      auto sigma=form_native_z_sigma(v,fullb,cinv,true,lambda,action);
      sigma->first()->antisymmetrize();
      purify(*sigma->first(),nclosed,nact,nvirt);
      native_csf::project(*sigma->second(),*refs,project_all);
      if (prof) { ++zprof().calls; zprof().apply_total += znow() - t0; }
      return sigma;
    };
    auto precondition=[&](const shared_ptr<native_csf::Vector>& v) {
      native_csf::precondition(*v,*orb_denom,*ci_denom,*refs,project_all);
    };
    printf("Z_NATIVE_BASIS rows=%zu determinant_rows=%zu states=%d\n",ctx->table->ncsf(),ndet,states);
    if (zprof().enabled) zprof().reset();
    const double tsolve0 = zprof().enabled ? znow() : 0.0;
    auto result=native_csf::solve(source,zmaxiter,zthresh,lambda,ndet,apply,precondition);
    if (zprof().enabled) { zprof().solve_total += znow() - tsolve0; zprof().report(); }
    if (ctx->audit) {
      // Independent validation of the Hessian action with the compact RHS expanded once.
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
    auto xmat=form_native_z_sigma(result,fullb,cinv,false,1.,action)->first();
    *xmat+=*grad_->first();
    if (zcore)
      xmat->ax_plus_y(2.0,*fock_ * *zcore + *gzcore * *ref_->rdm1_mat()->resize(nmobasis,nmobasis));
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
    source->first()->ax_plus_y(2.0, *fock_ * *zcore + *gzcore * *ref_->rdm1_mat()->resize(nmobasis, nmobasis));
    // contributions to y
    if (nact) {
      for (int istate = 0; istate != ref_->nstate(); ++istate) {
        shared_ptr<const Dvec> rdm1deriv = fci_->rdm1deriv(istate);
        for (int i = 0; i != nact; ++i)
          for (int j = 0; j != nact; ++j)
            source->second()->data(istate)->ax_plus_y(gzcore->element(j+nclosed, i+nclosed), rdm1deriv->data(j+nact*i));
      }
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

  const bool refine=z_option("BAGEL_Z_REFINE");
  const bool compact=z_option("BAGEL_Z_CSF_KRYLOV");
  unique_ptr<ZKrylovHistory> solver;
  if (!refine) solver.reset(new ZKrylovHistory(zmaxiter,source,compact));

  // initial guess
  shared_ptr<PairFile<Matrix, Dvec>> z = source->copy();
  if (!refine) {
    *z /= *denom;
    project_out(z->second(), civector_);
    z->scale(1.0/z->norm());
  }

  // inverse matrix of C
  auto ovl = make_shared<const Overlap>(geom_);
  auto cinv = make_shared<const Matrix>(*coeff_ % *ovl);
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
  unique_ptr<ZResponseDensity> response;
  if (z_option("BAGEL_Z_RESPONSE_CACHE") && !kh.csf && nact && detex->size() <= size_t(numeric_limits<int>::max())) {
    vector<double> weights(ref_->nstate());
    for (int i = 0; i < ref_->nstate(); ++i) weights[i] = fci_->weight(i);
    response.reset(new ZResponseDensity(civector_, detex, weights));
    profile_timer.tick_print("Z-CASSCF setup: reference excitation cache");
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
    const auto& native = static_cast<const KnowlesHandy&>(*fci_);
    kh.cache.reset(new KHReferenceExcitations(native.cache_excitations(civector_)));
    if (profile_kh) kh.cache_setup = ZKHContext::seconds(start);
    profile_timer.tick_print("Z-CASSCF setup: native KH reference cache");
  }

  cout << "  === CASSCF Z-vector iteration ===" << endl << endl;

  Timer timer;
  const auto loop_start = ZKHContext::start(profile_kh);
  double orbital_rms = 0.0, ci_rms = 0.0;
  using ZVector = PairFile<Matrix,Dvec>;
  shared_ptr<ZVector> result;
  const auto& casopt_cfg = casopt::active_config();
  const double rhs_init_rms = source->first()->rms() + source->second()->rms() * lambda;
  const bool zero_rhs = !refine && rhs_init_rms < 1.0e-30;
  const bool use_fgmres = !refine && !zero_rhs && casopt_cfg.enabled && casopt_cfg.z_solver == "fgmres";
  bool need_linear_rm = !refine && !zero_rhs && !use_fgmres;
  if (zero_rhs) {
    result = source->clone();
    result->zero();
  } else if (refine) {
    auto apply = [&](const shared_ptr<ZVector>& trial, ZAction kind) {
      const auto t0 = ZKHContext::start(profile_kh);
      const bool scheduled = kind==ZAction::Inner;
      auto image = form_z_sigma(trial,fullb,detex,cinv,true,lambda,
                                scheduled ? response.get() : nullptr,scheduled ? active_kh : nullptr);
      image->first()->antisymmetrize();
      purify(*image->first(),nclosed,nact,nvirt);
      project_out(image->second(),civector_);
      if (kind!=ZAction::Verify) ++kh.iterations;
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
    result=refine_z(source,zmaxiter,zthresh,lambda,compact,apply,precondition,monitor,orbital_rms,ci_rms);
  } else if (use_fgmres) {
    casopt::SymmetricAOTHCK z_thc;
    casopt::ZThcTerm1Cache z_thc_t1;
    ZOrbitalCache* zc = active_zorb_cache();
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
    result = casopt::solve_fgmres_z<ZVector>(source, zmaxiter, casopt_cfg.z_restart, zthresh, lambda,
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
      z = source->copy();
      *z /= *denom;
      project_out(z->second(), civector_);
      const double zn = z->norm();
      if (zn > 0.0) z->scale(1.0 / zn);
      need_linear_rm = true;
    }
  }
  if (need_linear_rm) {
    for (int iter = 0; iter != zmaxiter; ++iter) {
      // given z, computes sigma (before anti-symmetrization)
      const auto sigma_start = ZKHContext::start(profile_kh);
      shared_ptr<PairFile<Matrix, Dvec>> sigma = form_z_sigma(z, fullb, detex, cinv, /*antisym*/true, lambda, response.get(), active_kh);
      if (profile_kh) kh.sigma += ZKHContext::seconds(sigma_start);
      ++kh.iterations;
      sigma->first()->antisymmetrize();
      purify(*sigma->first(), nclosed, nact, nvirt);
      project_out(sigma->second(), civector_);

      const auto rm_start = ZKHContext::start(profile_kh);
      z = solver->compute_residual(z, sigma);
      if (profile_kh) kh.linear_rm += ZKHContext::seconds(rm_start);

      orbital_rms = z->first()->rms();
      ci_rms = z->second()->rms()*lambda;
      cout << setw(10) << iter << " " << setw(17) << setprecision(10) << orbital_rms
           << setw(17) << ci_rms << setw(10) << setprecision(2) << timer.tick() << endl;
      if (orbital_rms+ci_rms < zthresh) break;

      *z /= *denom;
      project_out(z->second(), civector_);
      const double zn = z->norm();
      if (!(zn > 0.0)) break;
      z->scale(1.0/zn);
    }
    result = solver->civec();
  }
  if (profile_kh) kh.loop = ZKHContext::seconds(loop_start);
  profile_timer.tick_print("Z-CASSCF iterations");
  if (mpi__->rank()==0)
    std::printf("Z_STOP threshold=%.16e orbital_rms=%.16e scaled_ci_rms=%.16e iterations=%zu\n",
                zthresh,orbital_rms,ci_rms,kh.iterations);

  if (!refine && z_option("BAGEL_Z_VERIFY_RESIDUAL")) {
    const auto t0 = chrono::steady_clock::now();
    // Evaluate b + A z in the common determinant coordinates through the exact native path (bypassing cache).
    ScopedZOrbitalCache exact_audit_scope(nullptr);
    ScopedZThcTerm1 exact_thc_audit_scope(nullptr);
    auto fresh = form_z_sigma(result,fullb,detex,cinv,true,lambda,nullptr,nullptr);
    fresh->first()->antisymmetrize();
    purify(*fresh->first(),nclosed,nact,nvirt);
    project_out(fresh->second(),civector_);
    *fresh += *source;
    const double orb = fresh->first()->rms(), ci = fresh->second()->rms()*lambda;
    if (mpi__->rank()==0)
      std::printf("Z_TRUE_RESIDUAL threshold=%.16e orbital_rms=%.16e scaled_ci_rms=%.16e "
                  "iteration_sum=%.16e seconds=%.6f\n", zthresh,orb,ci,orbital_rms+ci_rms,
                  chrono::duration<double>(chrono::steady_clock::now()-t0).count());
    const double verify_tol = std::max(100.0 * zthresh, 1.0e-7);
    const char* allow_unconv = std::getenv("BAGEL_Z_ALLOW_UNCONVERGED");
    const bool allow_unconv_flag = (allow_unconv && std::string(allow_unconv) == "1");
    if (!allow_unconv_flag &&
        (!std::isfinite(orb) || !std::isfinite(ci) || (orb + ci) > verify_tol)) {
      throw std::runtime_error("Z-CASSCF true residual verification failed: orb+ci exceeds tolerance");
    }
  }
  result->second()->scale(1.0/lambda);
  const auto final_start = ZKHContext::start(profile_kh);
  shared_ptr<Matrix> xmat = form_z_sigma(result, fullb, detex, cinv, /*antisym*/false, 1.0, response.get(),
                                         kh.csf ? &kh : nullptr)->first();
  if (profile_kh) kh.final_sigma = ZKHContext::seconds(final_start);
  profile_timer.tick_print("Z-CASSCF final sigma");

  *xmat += *grad_->first();
  if (zcore)
    xmat->ax_plus_y(2.0, *fock_ * *zcore + *gzcore * *ref_->rdm1_mat()->resize(nmobasis, nmobasis));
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
  auto cz0cinv = make_shared<Matrix>(*coeff_ * *z0 * *cinv);
  const MatView ocz0 = cz0->slice(0, nocca);

  // [G_ij,kl (kl|D)] [(D|jS)+(D|Js)]   (capital denotes a Z transformed index)
  // (D|jx) -> (D|jS)
  ZOrbitalCache* zc = active_zorb_cache();
  if (zc && zc->ready) {
    // Term 0: buf0(nu, i) = sum_mu cz0cinv(mu, nu) * M0(mu, i) = cz0cinv^T * M0
    Matrix buf(*cz0cinv % *zc->M0);
    const casopt::ZThcTerm1Cache* zthc = active_zthc_term1();
    if (zthc && zthc->ready) {
      // Fast THC inner preconditioner for Term 1 (0.42 GF vs 154.5 GF on TPE!)
      zthc->add_term1(ocz0.data(), ocz0.ndim(), buf.data());
    } else {
      // Term 1 (exact DF): P(E, mu, i) = sum_j fulld_J(E, j, i) * ocz0(mu, j)
      const size_t naux = zc->naux, nbas = zc->nbasis, nocc = zc->nocca;
      const double* fdj = zc->fulld_J->block(0)->data();
      const double* ocz_ptr = ocz0.data();
      const int ocz_ld = ocz0.ndim();
      double* P = zc->P_work.data();
      const int nth = static_cast<int>(resources__->max_num_threads());
#ifdef _OPENMP
      #pragma omp parallel num_threads(nth) if(nth > 1 && nocc >= 4 && !omp_in_parallel())
#endif
      {
#ifdef HAVE_MKL_H
        const int old_mkl = (nth > 1 && nocc >= 4) ? mkl_set_num_threads_local(1) : 0;
#endif
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (size_t i = 0; i < nocc; ++i) {
          dgemm_("N", "T", static_cast<int>(naux), static_cast<int>(nbas), static_cast<int>(nocc),
                 1.0, fdj + i * naux * nocc, static_cast<int>(naux),
                 ocz_ptr, ocz_ld,
                 0.0, P + i * naux * nbas, static_cast<int>(naux));
        }
#ifdef HAVE_MKL_H
        if (nth > 1 && nocc >= 4) mkl_set_num_threads_local(old_mkl);
#endif
      }
      // buf(nu, i) += 2.0 * sum_{E, mu} df(E, mu, nu) * P(E, mu, i)
      const double* df_ptr = geom_->df()->block(0)->data();
      dgemm_("T", "N", static_cast<int>(nbas), static_cast<int>(nocc), static_cast<int>(naux * nbas),
             2.0, df_ptr, static_cast<int>(naux * nbas),
             P, static_cast<int>(naux * nbas),
             1.0, buf.data(), static_cast<int>(nbas));
    }
    const Matrix cbuf(*coeff_ % buf);
    sigmaorb->add_block(1.0, 0, 0, nmobasis, nocca, cbuf);
  } else {
    shared_ptr<DFFullDist> tmp0 = halfj_->compute_second_transform(cz0cinv);
    shared_ptr<const DFHalfDist> tmp1 = geom_->df()->compute_half_transform(ocz0)->apply_J();
    tmp0->ax_plus_y(1.0, tmp1);
    shared_ptr<const DFFullDist> fulld = nact ? fullb->apply_2rdm(*rdm2_av, *rdm1_av, nclosed, nact)
                                              : fullb->apply_closed_2RDM();
    shared_ptr<const Matrix> buf = tmp0->form_2index(fulld, 2.0); // Factor of 2
    const Matrix cbuf(*coeff_ % *buf);
    sigmaorb->add_block(1.0, 0, 0, nmobasis, nocca, cbuf);
  }
  const double to1 = prof ? znow() : 0.0;
  // [G_ij,kl (Kl|D)+(kL|D)] (D|sj)
  shared_ptr<DFFullDist> fullz = halfj_->compute_second_transform(ocz0);
  fullz->symmetrize();
  {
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

    if (zc && zc->ready && nact > 0 && fullz->block().size() == 1) {
      const size_t naux = zc->naux;
      const double* fz = fullz->block(0)->data();
      double* fz_aa = zc->fz_aa.data();
      for (int i = 0; i < nact; ++i)
        for (int j = 0; j < nact; ++j)
          copy_n(fz + naux * ((nclosed + j) + nocca * (nclosed + i)), naux,
                 fz_aa + naux * (j + nact * i));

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
        double* fz_tr = zc->fz_tr.data();
        fill_n(fz_tr, naux, 0.0);
        for (int k = 0; k < nclosed; ++k)
          blas::ax_plus_y_n(1.0, fz + naux * (k + nocca * k), naux, fz_tr);

        vector<double> coul(na2, 0.0);
        dgemv_("T", static_cast<int>(naux), na2, 1.0, zc->fb_aa.data(), static_cast<int>(naux), fz_tr, 1, 0.0, coul.data(), 1);
        dgemv_("T", static_cast<int>(naux), na2, 1.0, fz_aa, static_cast<int>(naux), zc->fb_tr.data(), 1, 1.0, coul.data(), 1);

        double* fz_ca = zc->fz_ca.data();
        for (int a = 0; a < nact; ++a)
          for (int k = 0; k < nclosed; ++k)
            copy_n(fz + naux * (k + nocca * (nclosed + a)), naux,
                   fz_ca + naux * (k + nclosed * a));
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
  ZOrbitalCache* zc = active_zorb_cache();
  if (zc && zc->ready && zc->full_act_jj) {
    amat->add_block(2.0, 0, nclosed, nmobasis, nact, *zc->core_fock_act * *rdm1mat);
    const double ta1 = prof ? znow() : 0.0;
    const double ta2 = prof ? znow() : 0.0;
    shared_ptr<const DFFullDist> fulld = zc->full_act_jj->apply_2rdm(*rdm2);
    amat->add_block(2.0, 0, nclosed, nmobasis, nact, *coeff_ % *zc->half_act->form_2index(fulld, 1.0));
    const double ta3 = prof ? znow() : 0.0;

    if (nclosed) {
      const size_t naux = zc->naux, nbas = zc->nbasis;
      // coulomb: tmp0 = full_act_jj * rdm1mat; fockz(mu, i) = sum_D half_closed_df(D, i, mu) * tmp0(D)
      VectorB tmp0(naux);
      dgemv_("N", static_cast<int>(naux), nact * nact, 1.0,
             zc->full_act_jj->block(0)->data(), static_cast<int>(naux),
             rdm1mat->data(), 1, 0.0, tmp0.data(), 1);
      Matrix fockz(nbas, nclosed);
      if (zc->half_closed_df && zc->half_closed_df->block().size() == 1) {
        // half_closed_df has column-major shape (naux, nclosed, nbas) -> dgemv gives (nclosed x nbas), transpose into (nbas x nclosed)
        Matrix tmp_cn(nclosed, nbas);
        dgemv_("T", static_cast<int>(naux), static_cast<int>(nclosed * nbas), 1.0,
               zc->half_closed_df->block(0)->data(), static_cast<int>(naux),
               tmp0.data(), 1, 0.0, tmp_cn.data(), 1);
        for (int i = 0; i < nclosed; ++i)
          for (size_t mu = 0; mu < nbas; ++mu)
            fockz.element(mu, i) = tmp_cn.element(i, mu);
      } else {
        const MatView ocoeff = coeff_->slice(0, nclosed);
        fockz = *geom_->df()->compute_Jop_from_cd(make_shared<VectorB>(tmp0)) * ocoeff;
      }
      const double ta4 = prof ? znow() : 0.0;
      // exchange: halfd(D, b, i) = sum_a half_oc_jj(D, a, i) * rdm1mat(a, b)
      // fockz(mu, i) += -0.5 * sum_{D, b} half_act(D, b, mu) * halfd(D, b, i)
      const double* hoc = zc->half_oc_jj->block(0)->data();
      double* hd = zc->halfd_work.data();
      for (int i = 0; i < nclosed; ++i) {
        dgemm_("N", "N", static_cast<int>(naux), nact, nact,
               1.0, hoc + static_cast<size_t>(i) * naux * nact, static_cast<int>(naux),
               rdm1mat->data(), nact,
               0.0, hd + static_cast<size_t>(i) * naux * nact, static_cast<int>(naux));
      }
      dgemm_("T", "N", static_cast<int>(nbas), nclosed, static_cast<int>(naux * nact),
             -0.5, zc->half_act->block(0)->data(), static_cast<int>(naux * nact),
             hd, static_cast<int>(naux * nact),
             1.0, fockz.data(), static_cast<int>(nbas));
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

  // Half transformed DF vector
  const double ta1 = prof ? znow() : 0.0;
  shared_ptr<const DFHalfDist> half = fci_->jop()->mo2e_1ext();
  shared_ptr<const DFFullDist> full = half->apply_JJ()->compute_second_transform(acoeff);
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
    fockz += *half->form_2index(halfd->apply_JJ(), -0.5);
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
