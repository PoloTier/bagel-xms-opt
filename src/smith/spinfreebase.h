//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: spinfreebase.h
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


#ifndef __SRC_SMITH_SPINFREEBASE_H
#define __SRC_SMITH_SPINFREEBASE_H

#include <bagel_config.h>
#ifdef COMPILE_SMITH

#include <chrono>
#include <tuple>
#include <utility>
#include <vector>
#include <src/ci/fci/civec.h>
#include <src/ci/fci/csf_rdm4.h>
#include <src/wfn/rdm.h>
#include <src/util/vec.h>
#include <src/smith/denom.h>
#include <src/smith/multitensor.h>
#include <src/smith/smith_info.h>

namespace bagel {
namespace SMITH {

template<typename DataType>
class Amplitude;

// A2 Target-Ket Factorized transition 1/2/3-RDM view for SS-SR MS/XMS-CASPT2 gradients & NACMEs.
// Stores R_K^P = <C_K | E^{(k)} | Psi_P^{(-K)}> = sum_{L != K} U(L, P) Gamma^{(k)}(K, L)
// for each reference bra K in [0, nstates) and each unique target adiabatic state P.
// Eliminates O(N_s^2) off-diagonal 3-RDMs whenever N_u < (N_s - 1) / 2.
struct TargetKetRdm123 {
  std::shared_ptr<RDM<1>> one;
  std::shared_ptr<RDM<2>> two;
  std::shared_ptr<RDM<3>> three;
};

struct TargetKetTransitionView {
  int nstates;
  int nact;
  std::vector<int> unique_targets;
  std::shared_ptr<const Matrix> heff_eigvecs;
  std::vector<std::vector<TargetKetRdm123>> raw_rk;
  std::vector<std::vector<std::shared_ptr<Tensor_<double>>>> tensor1;
  std::vector<std::vector<std::shared_ptr<Tensor_<double>>>> tensor2;
  std::vector<std::vector<std::shared_ptr<Tensor_<double>>>> tensor3;
  size_t local_ebra_slabs;

  TargetKetTransitionView() : nstates(0), nact(0), local_ebra_slabs(0) {}

  // Exact crossover: nstates * N_u < nstates * (nstates - 1) / 2  <=>  2 * N_u < nstates - 1.
  static bool should_use(const int ns, const int n_unique_targets) {
    return ns > 2 && n_unique_targets > 0 && (2 * n_unique_targets < ns - 1);
  }

  int target_slot(const int target_state) const {
    for (size_t u = 0; u < unique_targets.size(); ++u)
      if (unique_targets[u] == target_state) return static_cast<int>(u);
    return -1;
  }

  // Exact weights matching MSCASPT2 off-diagonal sum_{L != K}:
  //   H_K^{J,I} = sum_{L != K} 0.5*(U_{L,J} U_{K,I} + U_{L,I} U_{K,J}) Gamma(K, L)
  //             = (0.5 * U_{K,I}) * R_K^J + (0.5 * U_{K,J}) * R_K^I
  //   V_K^{J,I} = sum_{L != K} 0.5*(U_{L,J} U_{K,I} - U_{L,I} U_{K,J}) Gamma(K, L)
  //             = (0.5 * U_{K,I}) * R_K^J - (0.5 * U_{K,J}) * R_K^I
  std::pair<double, double> symmetric_weights(const int K, const int targetJ, const int targetI) const {
    const double uKI = (*heff_eigvecs)(K, targetI);
    const double uKJ = (*heff_eigvecs)(K, targetJ);
    return std::make_pair(0.5 * uKI, 0.5 * uKJ);
  }

  std::pair<double, double> antisymmetric_weights(const int K, const int targetJ, const int targetI) const {
    const double uKI = (*heff_eigvecs)(K, targetI);
    const double uKJ = (*heff_eigvecs)(K, targetJ);
    return std::make_pair(0.5 * uKI, -0.5 * uKJ);
  }

  std::shared_ptr<RDM<1>> assemble_rdm1(int K, int targetJ, int targetI, bool antisymmetric = false) const;
  std::shared_ptr<RDM<2>> assemble_rdm2(int K, int targetJ, int targetI, bool antisymmetric = false) const;
  std::shared_ptr<RDM<3>> assemble_rdm3(int K, int targetJ, int targetI, bool antisymmetric = false) const;

  std::shared_ptr<Tensor_<double>> assemble_tensor1(int K, int targetJ, int targetI, bool antisymmetric = false) const;
  std::shared_ptr<Tensor_<double>> assemble_tensor2(int K, int targetJ, int targetI, bool antisymmetric = false) const;
  std::shared_ptr<Tensor_<double>> assemble_tensor3(int K, int targetJ, int targetI, bool antisymmetric = false) const;

  // Pairwise Hermitian transpose: <Psi | E^{(k)} | C_K> = (<C_K | E^{(k)} | Psi>)^dagger.
  static std::shared_ptr<RDM<1>> hermitian_transpose_rdm1(const RDM<1>& src);
  static std::shared_ptr<RDM<2>> hermitian_transpose_rdm2(const RDM<2>& src);
  static std::shared_ptr<RDM<3>> hermitian_transpose_rdm3(const RDM<3>& src);
};

template<typename DataType>
class SpinFreeMethod {
  protected:
    using ViewType = typename std::conditional<std::is_same<DataType,double>::value,MatView,ZMatView>::type;
    using MatType = typename std::conditional<std::is_same<DataType,double>::value,Matrix,ZMatrix>::type;
    using VecType = typename std::conditional<std::is_same<DataType,double>::value, VectorB, ZVectorB>::type;
    using CIWfnT  = typename std::conditional<std::is_same<DataType,double>::value,CIWfn,RelCIWfn>::type;

    IndexRange virt_;
    IndexRange active_;
    IndexRange closed_;
    IndexRange all_;

    // TODO these are redundant.
    std::shared_ptr<const IndexRange> rvirt_;
    std::shared_ptr<const IndexRange> ractive_;
    std::shared_ptr<const IndexRange> rclosed_;

    std::shared_ptr<const SMITH_Info<DataType>> info_;
    std::shared_ptr<const SMITH_Info<DataType>> info_orig_;

    std::shared_ptr<const MatType> coeff_;
    std::shared_ptr<const MatType> fockact_;
    double e0_ = 0.0;
    std::vector<double> e0all_;
    double core_energy_ = 0.0;
    std::vector<double> energy_;
    std::shared_ptr<MatType> eref_;
    std::shared_ptr<MatType> xmsmat_;

    std::shared_ptr<Tensor_<DataType>> v2_;
    std::shared_ptr<Tensor_<DataType>> f1_;
    std::shared_ptr<Tensor_<DataType>> h1_;

    // contains the current RDMs to be used in smith
    std::shared_ptr<Tensor_<DataType>> rdm0_;
    std::shared_ptr<Tensor_<DataType>> rdm1_;
    std::shared_ptr<Tensor_<DataType>> rdm2_;
    std::shared_ptr<Tensor_<DataType>> rdm3_;
    std::shared_ptr<Tensor_<DataType>> rdm4_;
    std::shared_ptr<Tensor_<DataType>> rdm4f_;

    // contains all the RDMs (for multistate runs)
    std::shared_ptr<Vec<Tensor_<DataType>>> rdm0all_;
    std::shared_ptr<Vec<Tensor_<DataType>>> rdm1all_;
    std::shared_ptr<Vec<Tensor_<DataType>>> rdm2all_;
    std::shared_ptr<Vec<Tensor_<DataType>>> rdm3all_;
    std::shared_ptr<Vec<Tensor_<DataType>>> rdm4all_;
    std::shared_ptr<Vec<Tensor_<DataType>>> rdm4fall_;
    // Reusable NativeCSF ket intermediates C(s), D(s), F(s) retained for downstream CI_contr/direct4 when bounded.
    std::shared_ptr<const csf_rdm4::StateRdmCache> csf_rdm_cache_;
    // the function to set RDMs to rdm1_, rdm2_, etc
    void set_rdm(const int jst, const int ist);
    // Rank-aware RDM setter with explicit read-trap if a required rank is null/unavailable.
    void set_rdm_ranks(const int ist, const int jst,
                       bool need_rdm3 = true, bool need_rdm4f = true, bool need_rdm4 = false);

    // rdm ci derivatives
    std::shared_ptr<VecType> rdm0deriv_;
    std::shared_ptr<MatType> rdm1deriv_;
    std::shared_ptr<MatType> rdm2deriv_;
    std::shared_ptr<MatType> rdm2fderiv_;
    std::shared_ptr<MatType> rdm3fderiv_;

    std::shared_ptr<Tensor_<DataType>> sigma_;

    // the diagonal denominator
    std::vector<double> eig_;

    // init functions
    void rotate_xms();
    void feed_rdm_denom();
    std::shared_ptr<CIWfnT> rotate_ciwfn(std::shared_ptr<const CIWfnT> input, const MatType& rotation) const;

    // print out reference property matrices if requested
    void reference_prop() const;

    // printing functions called from the solve function of a derived class
    static void print_iteration();
    static void print_iteration(const int i, const double en, const double err, const double tim, const int istate = -1);
    void print_iteration(const bool noconv) const;

    // compute e0 which is defined as Trace(f(x,x), gamma(x,x))
    void compute_e0();

    // denominator objects
    std::shared_ptr<const Denom<DataType>> denom_;

    // update t from the residual and denominator (this function does not zero out).
    void update_amplitude(std::shared_ptr<Tensor_<DataType>> t, std::shared_ptr<const Tensor_<DataType>> r) const;
    void update_amplitude(std::shared_ptr<MultiTensor_<DataType>> t, std::shared_ptr<const MultiTensor_<DataType>> r) const;

    // utility function
    void loop_over(std::function<void(const Index&, const Index&, const Index&, const Index&)>) const;
    // initialize t2 and r amplitude
    std::shared_ptr<Tensor_<DataType>> init_amplitude() const;
    std::shared_ptr<Tensor_<DataType>> init_residual() const;

    static void remove_offdiagonal_block(std::shared_ptr<Matrix> den2, const int nc, const int na, const int nv);
    std::tuple<std::vector<double>, std::vector<double>>
      qrot_energies(const std::vector<std::shared_ptr<Amplitude<DataType>>>& ci, const double core_nuc) const;

  public:
    SpinFreeMethod(std::shared_ptr<const SMITH_Info<DataType>> r);

    IndexRange& virt() { return virt_; }
    IndexRange& all() { return all_; }
    IndexRange& closed() { return closed_; }

    std::shared_ptr<const SMITH_Info<DataType>> info() const { return info_; }
    std::shared_ptr<const MatType> coeff() const { return coeff_; }
    std::shared_ptr<const csf_rdm4::StateRdmCache> csf_rdm_cache() const { return csf_rdm_cache_; }
    void release_csf_rdm_cache() { csf_rdm_cache_.reset(); }

    // Build A2 Target-Ket Factorized transition 1/2/3-RDM view (reuses retained csf_rdm_cache_ when available).
    // Returns nullptr if NativeCSF is unavailable or target_states is empty.
    // When verify_against_pairwise is true and pairwise rdm*all_ are populated, checks exact agreement <= 1e-11.
    std::shared_ptr<TargetKetTransitionView>
      build_target_ket_rdms(const std::vector<int>& target_states,
                            const Matrix& heff_eigvecs,
                            bool build_smith_tensors = true,
                            bool verify_against_pairwise = false) const;

    double e0() const { return e0_; }
    std::vector<double> e0all() const { return e0all_; }
    std::vector<double> energyvec() const { return energy_; }
    double energy(int n) const { return energy_[n]; }

    virtual void solve() = 0;

    DataType dot_product_transpose(std::shared_ptr<const Tensor_<DataType>> r, std::shared_ptr<const Tensor_<DataType>> t2) const;
    DataType dot_product_transpose(std::shared_ptr<const MultiTensor_<DataType>> r, std::shared_ptr<const MultiTensor_<DataType>> t2) const;

    // This static function does up to 2RDM derivatives & fock-weighted 3RDM derivative (CASPT2)
    static std::shared_ptr<MatType> feed_rdm_2fderiv(std::shared_ptr<const SMITH_Info<DataType>> info, std::shared_ptr<const MatType> fockact, const int istate);
    static std::tuple<std::shared_ptr<VecType>, std::shared_ptr<MatType>, std::shared_ptr<MatType>, std::shared_ptr<MatType>>
      feed_rdm_deriv(std::shared_ptr<const SMITH_Info<DataType>> info, std::shared_ptr<const MatType> fockact, const int istate, const size_t offset, const size_t size, std::shared_ptr<const MatType> rdm2fd_in);

};

template<> void SpinFreeMethod<double>::rotate_xms();
template<> void SpinFreeMethod<double>::reference_prop() const;
template<> void SpinFreeMethod<double>::feed_rdm_denom();
template<> std::shared_ptr<CIWfn> SpinFreeMethod<double>::rotate_ciwfn(std::shared_ptr<const CIWfn> input, const Matrix& rotation) const;
template<> void SpinFreeMethod<std::complex<double>>::rotate_xms();
template<> void SpinFreeMethod<std::complex<double>>::reference_prop() const;
template<> void SpinFreeMethod<std::complex<double>>::feed_rdm_denom();
template<> std::shared_ptr<RelCIWfn> SpinFreeMethod<std::complex<double>>::rotate_ciwfn(std::shared_ptr<const RelCIWfn> input, const ZMatrix& rotation) const;
template<> std::shared_ptr<Matrix> SpinFreeMethod<double>::feed_rdm_2fderiv(std::shared_ptr<const SMITH_Info<double>> info, std::shared_ptr<const Matrix> fockact, const int istate);
template<> std::shared_ptr<ZMatrix> SpinFreeMethod<std::complex<double>>::feed_rdm_2fderiv(std::shared_ptr<const SMITH_Info<std::complex<double>>> info, std::shared_ptr<const ZMatrix> fockact, const int istate);
template<>
std::tuple<std::shared_ptr<VectorB>, std::shared_ptr<Matrix>, std::shared_ptr<Matrix>, std::shared_ptr<Matrix>>
  SpinFreeMethod<double>::feed_rdm_deriv(std::shared_ptr<const SMITH_Info<double>> info, std::shared_ptr<const Matrix> fockact,
      const int istate, const size_t offset, const size_t size, std::shared_ptr<const Matrix> rdm2fd_in);
template<>
std::tuple<std::shared_ptr<ZVectorB>, std::shared_ptr<ZMatrix>, std::shared_ptr<ZMatrix>, std::shared_ptr<ZMatrix>>
  SpinFreeMethod<std::complex<double>>::feed_rdm_deriv(std::shared_ptr<const SMITH_Info<std::complex<double>>> info, std::shared_ptr<const ZMatrix> fockact,
      const int istate, const size_t offset, const size_t size, std::shared_ptr<const ZMatrix> rdm2fd_in);
template<>
std::shared_ptr<TargetKetTransitionView>
  SpinFreeMethod<double>::build_target_ket_rdms(const std::vector<int>& target_states,
      const Matrix& heff_eigvecs, bool build_smith_tensors, bool verify_against_pairwise) const;
template<>
std::shared_ptr<TargetKetTransitionView>
  SpinFreeMethod<std::complex<double>>::build_target_ket_rdms(const std::vector<int>& target_states,
      const Matrix& heff_eigvecs, bool build_smith_tensors, bool verify_against_pairwise) const;

extern template class SpinFreeMethod<double>;
extern template class SpinFreeMethod<std::complex<double>>;

}
}

#endif
#endif
