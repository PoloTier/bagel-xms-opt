//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: mofile.cc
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

#include <iostream>
#include <iomanip>
#include <algorithm>
#include <cmath>
#include <src/ci/fci/mofile.h>
#include <src/df/ao_panels.h>
#include <src/util/parallel/xms_memory_budget.h>
#include <src/util/parallel/xms_memory_plan.h>
#include <src/scf/hf/fock.h>
#include <src/util/f77.h>
#include <src/util/prim_op.h>

using namespace std;
using namespace bagel;


// A raw consumer can run long after the reference Q cache has been
// released. Keep the current active orbitals so its raw half is always
// reproducible without inverting the (possibly rank deficient) metric.
struct MOFile::ActiveIntegrals {
  shared_ptr<DFHalfDist> raw, white;
  shared_ptr<const Matrix> orbitals;
  mutex raw_mutex;
};


MOFile::MOFile(const shared_ptr<const Reference> ref, const string method)
: geom_(ref->geom()), ref_(ref), coeff_(ref_->coeff()) {

  const bool do_df = geom_->df().get();
  if (!do_df) throw runtime_error("MOFile is implemented only with density fitting");

  hz_ = method == "HZ";
}


MOFile::MOFile(const shared_ptr<const Reference> ref, const shared_ptr<const Matrix> c, const string method)
: hz_(false), geom_(ref->geom()), ref_(ref), coeff_(c) {

  const bool do_df = geom_->df().get();
  if (!do_df) throw runtime_error("MOFile is implemented only with density fitting");

  hz_ = method == "HZ";
}


void MOFile::init(const int nstart, const int nfence, const bool store) {

  // first compute all the AO integrals in core
  nocc_ = nfence - nstart;

  active_ = make_shared<ActiveIntegrals>();
  // core energy is set here
  if (nstart != 0) {
    shared_ptr<const Matrix> hcore = ref_->hcore() ? ref_->hcore() : make_shared<Hcore>(geom_);
    const auto* panels = dynamic_cast<const xms_memory::PanelDF*>(geom_->df().get());
    if (store && nocc_ > 0 && panels && panels->has_q_cache() &&
        static_cast<size_t>(nfence) <= xms_memory::sizing::lp64 / max(panels->naux(), panels->nbasis0())) {
      active_->orbitals = make_shared<Matrix>(coeff_->slice(nstart, nfence));
      core_fock_ = make_shared<Fock<1>>(geom_, hcore, coeff_->slice(0,nfence), nstart, active_->white);
    } else {
      core_fock_ = make_shared<Fock<1>>(geom_, hcore, nullptr, coeff_->slice(0,nstart), store, true);
    }
    shared_ptr<const Matrix> den = coeff_->form_density_rhf(nstart);
    core_energy_ = (*den * (*hcore+*core_fock_)).trace() * 0.5;
  } else {
    core_fock_ = ref_->hcore();
    core_energy_ = 0.0;
  }

  // one electron part
  shared_ptr<const Matrix> buf1e = compute_mo1e(nstart, nfence);

  // two electron part.
  // Return the active ii/ii quantity.
  shared_ptr<const Matrix> buf2e = compute_mo2e(nstart, nfence);

  compress_and_set(buf1e, buf2e);
}


void MOFile::compress_and_set(shared_ptr<const Matrix> buf1e, shared_ptr<const Matrix> buf2e) {

  // mo2e is compressed in KH case, not in HZ case
  const int nocc = nocc_;
  sizeij_ = hz_ ? nocc*nocc : nocc*(nocc+1)/2;
  mo2e_ = make_shared<Matrix>(sizeij_, sizeij_, true);

  if (!hz_) {
    int ij = 0;
    for (int i = 0; i != nocc; ++i) {
      for (int j = 0; j <= i; ++j, ++ij) {
        int kl = 0;
        for (int k = 0; k != nocc; ++k)
          for (int l = 0; l <= k; ++l, ++kl)
            mo2e(kl, ij) = buf2e->element(l+k*nocc, j+i*nocc);
      }
    }
  } else {
    // In this case, there is no compression (this is actually necessary)
    // Is currently ordered like (ij|kl), should be ordered like (ik|jl), with the last index moving the fastest
    // Equivalent to             <ik|jl> --> <ij|kl>
    sort_indices<0,2,1,3,0,1,1,1>(buf2e->data(), mo2e_->data(), nocc_, nocc_, nocc_, nocc_);
  }

  // h'kl = hkl - 0.5 sum_j (kj|jl)
  mo1e_ = make_shared<CSymMatrix>(nocc, true);
  int ij = 0;
  for (int i = 0; i != nocc; ++i) {
    for (int j = 0; j <= i; ++j, ++ij) {
      mo1e(ij) = buf1e->element(j,i);
      if (!hz_) {
        for (int k = 0; k != nocc; ++k)
          mo1e(ij) -= 0.5*buf2e->element(k+i*nocc, k+j*nocc);
      }
    }
  }
}


shared_ptr<DFHalfDist> MOFile::mo2e_1ext() {
  return const_pointer_cast<DFHalfDist>(static_cast<const MOFile&>(*this).mo2e_1ext());
}


shared_ptr<const DFHalfDist> MOFile::mo2e_1ext() const {
  if (!active_) return nullptr;
  lock_guard<mutex> lock(active_->raw_mutex);
  if (!active_->raw && active_->orbitals)
    active_->raw = geom_->df()->compute_half_transform(*active_->orbitals);
  return active_->raw;
}


shared_ptr<const DFHalfDist> MOFile::white_1ext() const {
  return active_ ? active_->white : nullptr;
}


bool MOFile::has_1ext(size_t norb) const {
  if (!active_) return false;
  if (active_->orbitals) return active_->orbitals->mdim() == norb;
  return active_->raw && active_->raw->nocc() == norb;
}


void MOFile::release_white_1ext() const {
  if (active_) active_->white.reset();
}


void MOFile::update_1ext_ints(const shared_ptr<const Matrix>& coeff) {
  assert(has_1ext(nocc_) && coeff->ndim() == nocc_);
  if (active_->white) {
    // transform_occ allocates a fresh block. Keep the old reservation alive
    // until the new, already materialized half replaces the previous one.
    auto charge = make_shared<xms_memory::Workspace>(xms_memory::sizing::fp64(
        {geom_->df()->naux(), static_cast<size_t>(coeff->mdim()), geom_->df()->nbasis0()}));
    auto rotated = active_->white->transform_occ(coeff);
    charge->materialized();
    active_->white = shared_ptr<DFHalfDist>(rotated.get(), [charge,rotated](DFHalfDist*) {});
  }
  if (active_->orbitals) active_->orbitals = make_shared<Matrix>(*active_->orbitals * *coeff);
  if (active_->raw) active_->raw = active_->raw->transform_occ(coeff);
}


shared_ptr<const Matrix> Jop::compute_mo1e(const int nstart, const int nfence) {
  const MatView ocoeff = coeff_->slice(nstart, nfence);
  return make_shared<const Matrix>(ocoeff % *core_fock_ * ocoeff);
}


shared_ptr<const Matrix> Jop::compute_mo2e(const int nstart, const int nfence) {

  assert(nfence-nstart > 0);
  const MatView cdata = coeff_->slice(nstart, nfence);

  if (active_->white) {
    auto full = active_->white->compute_second_transform(cdata);
    return full->form_4index(full, 1.0);
  }

  // first half transformation
  shared_ptr<DFHalfDist> half = geom_->df()->compute_half_transform(cdata);

  // second index transformation and (D|ii) = J^-1/2_DE (E|ii)
  // TODO : DFDistT needs to be modified to handle cases where number of nodes is larger than half->nocc() * cdata.mdim()
  shared_ptr<DFFullDist> buf;
  if (half->nocc() * cdata.mdim() > mpi__->size()) {
    buf = half->compute_second_transform(cdata);
    // The active-only transform must use the same reference metric as the
    // core Fock. The original half remains raw for its other consumers.
    const auto* panels = dynamic_cast<const xms_memory::PanelDF*>(geom_->df().get());
    if (!panels || buf->block().size() != 1 || buf->block(0)->asize() != panels->naux() ||
        !panels->whiten_reference(buf->block(0)->data(), buf->block(0)->b1size()*buf->block(0)->b2size()))
      buf = buf->apply_J();
  } else {
    buf = half->apply_J()->compute_second_transform(cdata);
  }

  // we want to store half-transformed quantity for latter convenience
  active_->raw = half;

  // assembles (ii|ii) = (ii|D)(D|ii)
  return buf->form_4index(buf, 1.0);

}


