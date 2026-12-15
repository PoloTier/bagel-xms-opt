//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: fci_compute.cc
// Copyright (C) 2011 Quantum Simulation Technologies, Inc.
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

#include <src/ci/fci/knowles.h>

BOOST_CLASS_EXPORT_IMPLEMENT(bagel::KnowlesHandy)

using namespace std;
using namespace bagel;

namespace {
void contract_pairs(const double* packed, Dvec& output, const MOFile& jop) {
  const int rows = output.lena()*output.lenb(), pairs = output.ij();
  dgemm_("n", "n", rows, pairs, pairs, 0.5, packed, rows, jop.mo2e_ptr(), pairs, 0.0, output.data(), rows);
}
}

KHReferenceExcitations KnowlesHandy::cache_excitations(shared_ptr<const Dvec> reference) const {
  KHReferenceExcitations out;
  out.reference_ = reference;
  const int ij = norb_*(norb_+1)/2;
  if (reference->det()->norb() != norb_)
    throw invalid_argument("KH reference excitation space does not match the active orbitals");
  for (size_t state = 0; state < reference->ij(); ++state) {
    // Dvec is zero-initialized. Match exactly the standard alpha/beta update order.
    auto d = make_shared<Dvec>(reference->det(), ij);
    sigma_2a1(reference->data(state), d);
    sigma_2a2(reference->data(state), d);
    out.bytes_ += d->size()*sizeof(double);
    out.pairs_.push_back(std::move(d));
  }
  return out;
}

shared_ptr<Dvec> KnowlesHandy::form_sigma(shared_ptr<const Dvec> ccvec, shared_ptr<const MOFile> jop,
                     const vector<int>& conv) const {
  return form_sigma_cached(ccvec, jop, conv, nullptr, nullptr);
}

shared_ptr<Dvec> KnowlesHandy::form_sigma_cached(shared_ptr<const Dvec> ccvec, shared_ptr<const MOFile> jop,
                     const vector<int>& conv, const KHReferenceExcitations* fixed, KHActionProfile* profile) const {
  const int ij = (norb_*(norb_+1))/2;

  const int nstate = ccvec->ij();
  if (fixed && fixed->reference_.get() != ccvec.get())
    throw invalid_argument("KH excitation cache belongs to a different reference CI vector");
  auto sigmavec = make_shared<Dvec>(ccvec->det(), nstate);
  sigmavec->zero();

  // we need two vectors for intermediate quantities
  auto d = fixed ? nullptr : make_shared<Dvec>(ccvec->det(), ij);
  auto e = make_shared<Dvec>(ccvec->det(), ij);


  for (int istate = 0; istate != nstate; ++istate) {
    if (conv[istate]) continue;
    const double* packed = fixed ? fixed->pairs_[istate]->data() : nullptr;
    sigma_root(ccvec->data(istate), sigmavec->data(istate), jop, packed, d, e, profile);
  }
  return sigmavec;
}

void KnowlesHandy::add_sigma_from_pairs(shared_ptr<const Civec> ci, shared_ptr<Civec> sigma,
      shared_ptr<const MOFile> jop, const double* packed, shared_ptr<Dvec> e, KHActionProfile* profile) const {
  if (!packed || !ci || !sigma || !jop || !e || sigma->data() == ci->data() || ci->det() != sigma->det() || e->det() != ci->det() || !ci->det()->compress()
      || e->ij() != size_t(norb_)*(norb_+1)/2 || ci->det()->norb() != norb_)
    throw invalid_argument("KH trial pair input is incompatible with the Hamiltonian action");
  sigma_root(ci, sigma, jop, packed, nullptr, e, profile);
}

void KnowlesHandy::sigma_root(shared_ptr<const Civec> cc, shared_ptr<Civec> sigma,
                              shared_ptr<const MOFile> jop, const double* packed, shared_ptr<Dvec> d,
                              shared_ptr<Dvec> e, KHActionProfile* profile) const {
  Timer timer(3);
  const bool timed = profile && profile->timed;
  sigma_1(cc, sigma, jop);
  if (timed) profile->one_electron += timer.tick();
  if (packed) {
    if (profile) ++profile->uses;
  } else {
    d->zero();
    sigma_2a1(cc, d);
    sigma_2a2(cc, d);
    packed = d->data();
    if (profile) ++profile->builds;
    if (timed) profile->forward += timer.tick();
  }

  contract_pairs(packed, *e, *jop);
  if (timed) profile->gemm += timer.tick();
  sigma_2c1(sigma, e);
  sigma_2c2(sigma, e);
  if (timed) profile->scatter += timer.tick();
  sigma_3(cc, sigma, jop);
  if (timed) profile->one_electron += timer.tick();
}

// The first two are a part of Base because they are needed in the RDM parts
void FCI::sigma_2a1(shared_ptr<const Civec> cc, shared_ptr<Dvec> d) const {
  assert(d->det() == cc->det());
  const int lb = d->lenb();
  const int ij = d->ij();
  const double* const source_base = cc->data();
  for (int ip = 0; ip != ij; ++ip) {
    double* const target_base = d->data(ip)->data();
    for (auto& iter : cc->det()->phia(ip)) {
      const double sign = static_cast<double>(iter.sign);
      double* const target_array = target_base + iter.source*lb;
      blas::ax_plus_y_n(sign, source_base + iter.target*lb, lb, target_array);
    }
  }
}

void FCI::sigma_2a2(shared_ptr<const Civec> cc, shared_ptr<Dvec> d) const {
  assert(d->det() == cc->det());
  const int la = d->lena();
  const int ij = d->ij();
  for (int i = 0; i < la; ++i) {
    const double* const source_array0 = cc->element_ptr(0, i);
    for (int ip = 0; ip != ij; ++ip) {
      double* const target_array0 = d->data(ip)->element_ptr(0, i);
      for (auto& iter : cc->det()->phib(ip)) {
        const double sign = static_cast<double>(iter.sign);
        target_array0[iter.source] += sign * source_array0[iter.target];
      }
    }
  }
}

void KnowlesHandy::sigma_1(shared_ptr<const Civec> cc, shared_ptr<Civec> sigma, shared_ptr<const MOFile> jop) const {
  assert(cc->det() == sigma->det());
  const int ij = (norb_*(norb_+1))/2;
  const int lb = cc->lenb();
  for (int ip = 0; ip != ij; ++ip) {
    const double h = jop->mo1e(ip);
    for (auto& iter : cc->det()->phia(ip)) {
      const double hc = h * iter.sign;
      blas::ax_plus_y_n(hc, cc->element_ptr(0, iter.source), lb, sigma->element_ptr(0, iter.target));
    }
  }
}

void KnowlesHandy::sigma_2c1(shared_ptr<Civec> sigma, shared_ptr<const Dvec> e) const {
  const int lb = e->lenb();
  const int ij = e->ij();
  for (int ip = 0; ip != ij; ++ip) {
    const double* const source_base = e->data(ip)->data();
    for (auto& iter : e->det()->phia(ip)) {
      const double sign = static_cast<double>(iter.sign);
      double* const target_array = sigma->element_ptr(0, iter.target);
      blas::ax_plus_y_n(sign, source_base + lb*iter.source, lb, target_array);
    }
  }
}

void KnowlesHandy::sigma_2c2(shared_ptr<Civec> sigma, shared_ptr<const Dvec> e) const {
  const int la = e->lena();
  const int ij = e->ij();
  for (int i = 0; i < la; ++i) {
    double* const target_array0 = sigma->element_ptr(0, i);
    for (int ip = 0; ip != ij; ++ip) {
      const double* const source_array0 = e->data(ip)->element_ptr(0, i);
      for (auto& iter : e->det()->phib(ip)) {
        const double sign = static_cast<double>(iter.sign);
        target_array0[iter.target] += sign * source_array0[iter.source];
      }
    }
  }
}


void KnowlesHandy::sigma_3(shared_ptr<const Civec> cc, shared_ptr<Civec> sigma, shared_ptr<const MOFile> jop) const {
  const int la = cc->lena();
  const int ij = (norb_*(norb_+1))/2;

  for (int i = 0; i < la; ++i) {
    double* const target_array0 = sigma->element_ptr(0, i);
    const double* const source_array0 = cc->element_ptr(0, i);
    for (int ip = 0; ip != ij; ++ip) {
      const double h = jop->mo1e(ip);
      for (auto& iter : cc->det()->phib(ip)) {
        const double hc = h * iter.sign;
        target_array0[iter.target] += hc * source_array0[iter.source];
      }
    }
  }
}

void KnowlesHandy::sigma_2b(shared_ptr<Dvec> d, shared_ptr<Dvec> e, shared_ptr<const MOFile> jop) const {
  contract_pairs(d->data(), *e, *jop);
}

