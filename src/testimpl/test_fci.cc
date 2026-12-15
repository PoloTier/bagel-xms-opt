//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: test_fci.cc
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


#include <src/ci/fci/harrison.h>
#include <src/ci/fci/knowles.h>
#include <src/ci/fci/distfci.h>
#include <src/ci/fci/ci_deriv_pairs.h>
#include <src/grad/cpcasscf.h>
#include <limits>
#include <random>

std::vector<double> fci_energy(std::string inp) {

  auto ofs = std::make_shared<std::ofstream>(inp + ".testout", std::ios::trunc);
  std::streambuf* backup_stream = std::cout.rdbuf(ofs->rdbuf());

  // a bit ugly to hardwire an input file, but anyway...
  std::string filename = location__ + inp + ".json";
  auto idata = std::make_shared<const PTree>(filename);
  auto keys = idata->get_child("bagel");
  std::shared_ptr<Geometry> geom;
  std::shared_ptr<const Reference> ref;

  std::vector<double> result;

  for (auto& itree : *keys) {
    const std::string method = to_lower(itree->get<std::string>("title", ""));

    if (method == "molecule") {
      geom = std::make_shared<Geometry>(itree);

    } else if (method == "hf") {
      auto scf = std::make_shared<RHF>(itree, geom);
      scf->compute();
      ref = scf->conv_to_ref();
    } else if (method == "rohf"){
      auto scf = std::make_shared<ROHF>(itree, geom);
      scf->compute();
      ref = scf->conv_to_ref();
    } else if (method == "fci") {
      std::shared_ptr<FCI> fci;
      std::shared_ptr<DistFCI> dfci;
      std::string algorithm = itree->get<std::string>("algorithm", "knowles");
      if (algorithm == "harrison") fci = std::make_shared<HarrisonZarrabian>(itree, geom, ref);
      else if (algorithm == "knowles") fci = std::make_shared<KnowlesHandy>(itree, geom, ref);
      else if (algorithm == "dist" || algorithm == "parallel")
        dfci = std::make_shared<DistFCI>(itree, geom, ref);
      else assert(false);

      if (fci) fci->compute();
      else if (dfci) dfci->compute();
      else assert(false);
      result = fci ? fci->energy() : dfci->energy();
#ifndef DISABLE_SERIALIZATION
    } else if (method == "continue") {
      IArchive archive(itree->get<std::string>("archive"));
      Method* ptr;
      archive >> ptr;
      auto fci = std::shared_ptr<Method>(ptr);
      fci->compute();
      result = std::dynamic_pointer_cast<FCI>(fci)->energy();
#endif
    } else {
      throw std::logic_error("unknown method in fci test");
    }
  }
  std::cout.rdbuf(backup_stream);
  return result;
}

std::vector<double> reference_fci_energy() {
  std::vector<double> out(2);
  out[0] = -98.56280393;
  out[1] = -98.36567235;
  return out;
}
std::vector<double> reference_fci_energy2() {
  std::vector<double> out(2);
  out[0] = -3.30315793;
  out[1] = -2.78407879;
  return out;
}


BOOST_AUTO_TEST_SUITE(TEST_FCI)

BOOST_AUTO_TEST_CASE(RDM34_CONTRACTIONS) {
  const int norb = 5, nalpha = 2, nbeta = 3;
  auto det = std::make_shared<Determinants>(norb, nalpha, nbeta, false, true);
  auto ci = std::make_shared<Dvec>(det, 2);
  std::mt19937_64 rng(25044);
  std::uniform_real_distribution<double> random(-1.0, 1.0);
  for (auto& v : *ci) v = random(rng);
  for (int i = 0; i < 2; ++i) ci->data(i)->scale(1.0 / ci->data(i)->norm());
  FCI_bare fci(std::make_shared<CIWfn>(nullptr, 0, norb, 2, std::vector<double>{0.0, 1.0}, ci, det));
  auto fock = std::make_shared<Matrix>(norb, norb, true);
  for (int j = 0; j < norb; ++j)
    for (int i = 0; i <= j; ++i)
      fock->element(i,j) = fock->element(j,i) = random(rng);
  for (int ket = 0; ket < 2; ++ket) {
    fci.compute_rdm12(0, ket);
    std::shared_ptr<RDM<4>> r4;
    std::shared_ptr<RDM<3>> r3, r3f, r4f;
    std::tie(r3, r4) = fci.rdm34(0, ket);
    std::tie(r3f, r4f) = fci.rdm34f(0, ket, fock);
    double max_trace = 0.0, max_fock = 0.0, max_r3 = 0.0;
    for (size_t r = 0; r < r3->size(); ++r) {
      double trace = 0.0, contracted = 0.0;
      for (int j = 0; j < norb; ++j) {
        trace += r4->data()[r + r3->size() * (j + norb*j)];
        for (int i = 0; i < norb; ++i)
          contracted += fock->element(i,j) * r4->data()[r + r3->size() * (i + norb*j)];
      }
      max_trace = std::max(max_trace, std::abs(trace - (nalpha + nbeta - 3) * r3->data()[r]));
      max_fock = std::max(max_fock, std::abs(contracted - r4f->data()[r]));
      max_r3 = std::max(max_r3, std::abs(r3f->data()[r] - r3->data()[r]));
    }
    BOOST_CHECK_SMALL(max_trace, 1.0e-12);
    BOOST_CHECK_SMALL(max_fock, 1.0e-12);
    BOOST_CHECK_SMALL(max_r3, 1.0e-12);
  }
}

BOOST_AUTO_TEST_CASE(RDM34F_BRA_BATCH) {
  const int n = 4, bra = 1;
  auto det = std::make_shared<Determinants>(n, 3, 2, true, true);
  auto ci = std::make_shared<Dvec>(det, 3);
  std::mt19937_64 rng(4337);
  std::uniform_real_distribution<double> random(-1.0, 1.0);
  for (auto& v : *ci) v = random(rng);
  for (int i = 0; i < 3; ++i) ci->data(i)->scale(1.0 / ci->data(i)->norm());
  FCI_bare fci(std::make_shared<CIWfn>(nullptr, 0, n, 3, std::vector<double>{-1., 0., 1.}, ci, det));
  auto fock = std::make_shared<Matrix>(n, n, true);
  for (auto& v : *fock) v = random(rng);

  // An out-of-order request mixes both transition directions with a diagonal and a repeated ket.
  const std::vector<int> kets{2, 0, 1, 2};
  for (int ket = 0; ket < 3; ++ket) fci.compute_rdm12(bra, ket);
  size_t local_slabs = 0;
  const auto batch = fci.rdm34f_bra_batch(bra, kets, fock, 5, &local_slabs);
  BOOST_REQUIRE_EQUAL(batch.size(), kets.size());

  // The 24 determinants give four five-row slabs and a four-row tail, shared by all kets.
  const int slabs = 5, ranks = mpi__->size();
  BOOST_CHECK_EQUAL(local_slabs, size_t(slabs/ranks + (mpi__->rank() < slabs%ranks)));
  int global_slabs = static_cast<int>(local_slabs);
  mpi__->allreduce(&global_slabs, 1);
  BOOST_CHECK_EQUAL(global_slabs, slabs);
  BOOST_TEST_MESSAGE("rank " << mpi__->rank() << " built " << local_slabs << " of " << global_slabs << " determinant slabs");

  for (size_t pos = 0; pos < kets.size(); ++pos) {
    const auto scalar = fci.rdm34f(bra, kets[pos], fock);
    BOOST_CHECK_MESSAGE(compare(*std::get<0>(batch[pos]), *std::get<0>(scalar), 1.0e-12),
                        "3-RDM for ket " << kets[pos] << " at position " << pos);
    BOOST_CHECK_MESSAGE(compare(*std::get<1>(batch[pos]), *std::get<1>(scalar), 1.0e-12),
                        "Fock-weighted 4-RDM for ket " << kets[pos] << " at position " << pos);
  }
}

BOOST_AUTO_TEST_CASE(Z_RESPONSE_DENSITY) {
  const int n = 7;
  auto expanded = std::make_shared<Determinants>(n, 3, 2, false, true);
  auto compressed = std::make_shared<Determinants>(n, 3, 2, true, true);
  std::mt19937_64 rng(8031);
  std::uniform_real_distribution<double> random(-1.0, 1.0);
  // The single-root case also exercises MPI ranks without an assigned reference.
  for (const std::vector<double>& weights : {std::vector<double>{1.0}, std::vector<double>{0.2, 0.3, 0.5}}) {
    auto ref = std::make_shared<Dvec>(compressed, weights.size());
    auto trial = std::make_shared<Dvec>(compressed, weights.size());
    for (auto& x : *ref) x = random(rng);
    for (size_t s = 0; s < weights.size(); ++s) ref->data(s)->scale(1.0/ref->data(s)->norm());
    FCI_bare fci(std::make_shared<CIWfn>(nullptr, 0, n, weights.size(), std::vector<double>(weights.size()), ref, compressed));
    ZResponseDensity cached(ref, expanded, weights);
    for (int iteration = 0; iteration < 2; ++iteration) {
      for (auto& x : *trial) x = random(rng);
      auto actual = cached.compute(*trial);
      RDM<1> one(n);
      RDM<2> full(n), sym(n);
      ref->set_det(expanded);
      trial->set_det(expanded);
      for (size_t s = 0; s < weights.size(); ++s) {
        auto scalar = fci.compute_rdm12_from_civec(trial->data(s), ref->data(s));
        one.ax_plus_y(weights[s], std::get<0>(scalar));
        full.ax_plus_y(weights[s], std::get<1>(scalar));
      }
      ref->set_det(compressed);
      trial->set_det(compressed);
      for (int l = 0; l < n; ++l)
        for (int k = 0; k < n; ++k)
          for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
              sym.element(i,j,k,l) = 0.5*(full.element(i,j,k,l)+full.element(i,j,l,k));
      BOOST_CHECK(compare(*std::get<0>(actual), one, 1.0e-12));
      BOOST_CHECK(compare(*std::get<1>(actual), sym, 1.0e-12));
    }
  }
}

BOOST_AUTO_TEST_CASE(KNOWLES_HANDY) {
    BOOST_CHECK(compare(fci_energy("hf_sto3g_fci_kh"), reference_fci_energy()));
#ifndef DISABLE_SERIALIZATION
//  BOOST_CHECK(compare(fci_energy("hf_sto3g_fci_restart"), reference_fci_energy()));
#endif
    BOOST_CHECK(compare(fci_energy("hhe_svp_fci_kh_trip"), reference_fci_energy2()));
}

BOOST_AUTO_TEST_CASE(HARRISON_ZARRABIAN) {
    BOOST_CHECK(compare(fci_energy("hf_sto3g_fci_hz"), reference_fci_energy()));
    BOOST_CHECK(compare(fci_energy("hhe_svp_fci_hz_trip"), reference_fci_energy2()));
}

#ifdef HAVE_MPI_H
BOOST_AUTO_TEST_CASE(CI_DERIVATIVE_LARGE_LEADING_DIMENSION) {
  // A single column is sufficient to test LP64 overflow without allocating billions of entries.
  const size_t leading = size_t(std::numeric_limits<int>::max()) + 3;
  const std::array<double,3> column{{1.0, -2.0, 4.0}};
  const double weight = 0.25;
  std::array<double,3> out{{-1.0, -1.0, -1.0}};
  ci_deriv::project_columns(out.size(), 1, column.data(), leading, &weight, false, out.data());
  for (size_t i = 0; i < out.size(); ++i) BOOST_CHECK_EQUAL(out[i], weight*column[i]);
  ci_deriv::project_columns(out.size(), 1, column.data(), leading, &weight, true, out.data());
  for (size_t i = 0; i < out.size(); ++i) BOOST_CHECK_EQUAL(out[i], 2.0*weight*column[i]);
}

BOOST_AUTO_TEST_CASE(CI_DERIVATIVE_PAIR_COLUMNS) {
  // Unequal alpha/beta dimensions, nonsymmetric Fock weights, and batch
  // boundaries that cut through beta strings exercise all link orientations.
  const int n = 5, p = n*n;
  auto det = std::make_shared<Determinants>(n, 3, 1, false, true);
  auto ket = std::make_shared<Dvec>(det, 1);
  const size_t ndet = det->size();
  for (size_t d = 0; d < ndet; ++d) ket->data(0)->data()[d] = std::sin(0.73*(d+1));
  auto ci = std::make_shared<CIWfn>(nullptr, 0, n, 1, std::vector<double>{0.0}, ket, det);
  FCI_bare fci(ci);
  auto one = fci.rdm1deriv(0);
  auto full_one = std::make_shared<Matrix>(ndet,p);
  std::copy_n(one->data(), ndet*p, full_one->data());
  auto fock = std::make_shared<Matrix>(n,n);
  for (int i = 0; i < p; ++i) fock->data()[i] = std::cos(0.37*(i+1));

  auto dense_f = fci.rdm2fderiv(0,fock,full_one);
  auto compact_f = ci_deriv::fock_projection(*one,*fock);
  double diff = 0.0;
  for (size_t i = 0; i < dense_f->size(); ++i)
    diff = std::max(diff, std::abs(dense_f->data()[i]-compact_f->data()[i]));
  for (size_t offset = 0; offset < ndet; offset += 13) {
    const size_t size = std::min<size_t>(13,ndet-offset);
    auto dense = fci.rdm3deriv(0,fock,offset,size,full_one,dense_f);
    auto packed = ci_deriv::packed_derivatives(*one,offset,size,*compact_f,*fock);
    for (int i = 0; i < p; ++i)
      for (int j = 0; j < p; ++j)
        for (size_t d = 0; d < size; ++d) {
          const size_t col = ci_deriv::column(i,j,p);
          diff = std::max(diff,std::abs(std::get<0>(dense)->element(d,i+j*p)-packed.first->element(d,col)));
          diff = std::max(diff,std::abs(std::get<1>(dense)->element(d,i+j*p)-packed.second->element(d,col)));
        }
  }
  BOOST_CHECK_SMALL(diff, 1.0e-11);
}

BOOST_AUTO_TEST_CASE(DIST_FCI) {
    BOOST_CHECK(compare(fci_energy("hf_sto3g_fci_dist"), reference_fci_energy()));
}
#endif

BOOST_AUTO_TEST_SUITE_END()
