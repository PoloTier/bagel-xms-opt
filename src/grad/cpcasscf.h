//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: cpcasscf.h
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


#ifndef __SRC_GRAD_CPCASSCF_H
#define __SRC_GRAD_CPCASSCF_H

#include <src/ci/fci/distfci.h>
#include <src/ci/fci/fci.h>
#include <src/ci/fci/knowles.h>
#include <src/util/math/pairfile.h>
#include <src/multi/casscf/qvec.h>

// CP-CASSCF Z vector equation. Note that in addition to orbital derivatives (as in CPHF),
// we have CI derivatives in CP-CASSCF.

namespace bagel {

struct ZKHContext;
class NativeZAction;
struct ZOrbitalCache;
struct ZOrbitalWork;
struct CPCASSCFSharedContext;

struct ZTrialProfile {
  bool timed = false;
  size_t ordered_roots = 0, packed_roots = 0;
  double ordered = 0.0, project = 0.0, apply = 0.0;
  KHActionProfile kh;
};

// Transition densities needed by the orbital response, with the final orbital pair symmetrized.
class ZResponseDensity {
  private:
    std::shared_ptr<const Dvec> reference_;
    std::shared_ptr<const Determinants> det_;
    std::vector<double> weights_;
    std::vector<std::shared_ptr<const Matrix>> reference_pairs_;
    std::tuple<std::shared_ptr<RDM<1>>,std::shared_ptr<RDM<2>>> compute_impl(
        const Dvec& trial, const KnowlesHandy* kh, std::shared_ptr<const MOFile> jop,
        Dvec* sigma, ZTrialProfile* profile) const;

  public:
    ZResponseDensity(std::shared_ptr<const Dvec> reference, std::shared_ptr<const Determinants> det,
                     const std::vector<double>& weights);
    std::tuple<std::shared_ptr<RDM<1>>,std::shared_ptr<RDM<2>>> compute(const Dvec& trial) const;
    bool supports_trial_sigma(const Dvec& trial) const;
    std::tuple<std::shared_ptr<RDM<1>>,std::shared_ptr<RDM<2>>> compute_profiled(
        const Dvec& trial, ZTrialProfile& profile) const;
    std::tuple<std::shared_ptr<RDM<1>>,std::shared_ptr<RDM<2>>> compute_with_trial_sigma(
        const Dvec& trial, const KnowlesHandy& kh, std::shared_ptr<const MOFile> jop,
        Dvec& sigma, ZTrialProfile& profile) const;
};

class CPCASSCF {
  protected:
    std::shared_ptr<const PairFile<Matrix, Dvec>> grad_;
    std::shared_ptr<const Dvec> civector_;

    // half transformed DF integrals (closed+act, J^-1/2 multiplied)
    std::shared_ptr<const DFHalfDist> halfj_;
    // optional precomputed J^-1 half-transform (closed+act) and cross-target shared cache
    std::shared_ptr<const DFHalfDist> halfjj_;
    std::shared_ptr<CPCASSCFSharedContext> shared_ctx_;
    mutable const ZOrbitalCache* active_zorb_cache_ = nullptr;
    mutable ZOrbitalWork* active_zorb_work_ = nullptr;
    std::shared_ptr<const Matrix> qvec_;
    std::shared_ptr<const Matrix> fock_;
    std::shared_ptr<const Matrix> fockinact_;

    std::shared_ptr<const Reference> ref_;
    std::shared_ptr<const Geometry> geom_;

    std::shared_ptr<FCI_base> fci_native_;
    std::shared_ptr<FCI> fci_;

    int ncore_;
    bool imag_;
    std::shared_ptr<const Matrix> coeff_;

    std::shared_ptr<PairFile<Matrix,Dvec>> form_sigma(std::shared_ptr<const PairFile<Matrix,Dvec>> z, std::shared_ptr<const DFFullDist>,
                                                      std::shared_ptr<const Determinants> det, std::shared_ptr<const Matrix>,
                                                      const bool antisym, const double lambda, const ZResponseDensity* response) const;
    std::shared_ptr<PairFile<Matrix,Dvec>> form_z_sigma(std::shared_ptr<const PairFile<Matrix,Dvec>> z, std::shared_ptr<const DFFullDist>,
                                                      std::shared_ptr<const Determinants> det, std::shared_ptr<const Matrix>,
                                                      bool antisym, double lambda, const ZResponseDensity* response, ZKHContext* kh) const;

    // Common density-fitted orbital action; returns the induced active-space Hamiltonian.
    std::shared_ptr<Htilde> complete_orbital_sigma(const std::shared_ptr<const Matrix>& z0,
        const std::shared_ptr<const DFFullDist>& fullb, const std::shared_ptr<const Matrix>& cinv,
        bool antisym, const std::shared_ptr<Matrix>& sigmaorb) const;
    std::shared_ptr<PairFile<Matrix,Matrix>> form_native_z_sigma(std::shared_ptr<const PairFile<Matrix,Matrix>> trial,
        std::shared_ptr<const DFFullDist> fullb, std::shared_ptr<const Matrix> cinv,
        bool antisym, double lambda, NativeZAction& action) const;
    std::shared_ptr<Matrix> compute_amat(std::shared_ptr<const Dvec> z1, std::shared_ptr<const Dvec> c1, std::shared_ptr<const Determinants>,
                                         const ZResponseDensity* response) const;
    std::shared_ptr<Matrix> compute_amat_from_rdms(std::shared_ptr<RDM<1>> one, std::shared_ptr<RDM<2>> two) const;
    std::tuple<std::shared_ptr<Matrix>,std::shared_ptr<Matrix>,std::shared_ptr<Matrix>> compute_orb_denom_and_fock() const;
    std::shared_ptr<Matrix> compute_gzcore_occ(const std::shared_ptr<const Matrix>& zcore,
                                               const std::shared_ptr<const DFHalfDist>& halfjj) const;

  public:
    CPCASSCF(std::shared_ptr<const PairFile<Matrix, Dvec>> grad, std::shared_ptr<const Dvec> c, std::shared_ptr<const DFHalfDist> halfj,
             std::shared_ptr<const Reference> g, std::shared_ptr<FCI_base> f, const int ncore = 0, const bool imag = false,
             std::shared_ptr<const Matrix> coeff = nullptr,
             std::shared_ptr<const DFHalfDist> halfjj = nullptr,
             std::shared_ptr<CPCASSCFSharedContext> shared_ctx = nullptr);

    static std::shared_ptr<CPCASSCFSharedContext> create_shared_context();
    static void seed_shared_fullb(const std::shared_ptr<CPCASSCFSharedContext>& ctx,
                                  const std::shared_ptr<const DFHalfDist>& halfj,
                                  const std::shared_ptr<const Matrix>& coeff,
                                  const std::shared_ptr<const DFFullDist>& fullb);

    // tuple of Z, z, and X.
    std::tuple<std::shared_ptr<const Matrix>, std::shared_ptr<const Dvec>, std::shared_ptr<const Matrix>, std::shared_ptr<const Matrix>>
      solve(const double thresh, const int maxiter = 100, std::shared_ptr<const Matrix> den = nullptr, const bool project_all = false);

};

}

#endif

