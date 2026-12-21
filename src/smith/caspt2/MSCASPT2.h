//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: MSCASPT2.h
// Copyright (C) 2014 Quantum Simulation Technologies, Inc.
//
// Author: Toru Shiozaki <shiozaki@qsimulate.com>
// Maintainer: QSimulate
//
// This file is part of the BAGEL package.
//
// This program is free software; you can redistribute it and/or modify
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


#ifndef __SRC_SMITH_MSCASPT2_H
#define __SRC_SMITH_MSCASPT2_H

#include <functional>
#include <unordered_set>
#include <vector>
#include <src/smith/caspt2/CASPT2.h>

namespace bagel {
namespace SMITH {
namespace MSCASPT2{

// Compact 7-sector Den1 tensor for Zero-aibj mode: omits (c, v, c, v) blocks
// from the 4-index RMA window while carrying the pre-contracted (Q, c, v)
// Fused-Y contribution fullks_aibj (already scaled by 0.5) directly to CASPT2Grad.
class AibjStreamDen1Tensor final : public Tensor_<double> {
  size_t q_ = 0;
  size_t nc_ = 0;
  bool closed_contiguous_ = false;
  std::vector<Index> closed_blocks_;
  std::vector<Index> virt_blocks_;
  std::vector<size_t> closed_local_off_;
  std::vector<size_t> vblock_offsets_;
  std::shared_ptr<std::vector<double>> fullks_aibj_;
 public:
  AibjStreamDen1Tensor(const std::vector<IndexRange>& blocks,
                       const std::unordered_set<size_t>& sparse_non_aibj)
      : Tensor_<double>(blocks, /*kramers=*/false, sparse_non_aibj, /*alloc=*/true) {}

  void set_fullks_aibj(const size_t q,
                       std::vector<Index> closed_blocks,
                       std::vector<Index> virt_blocks,
                       std::vector<size_t> vblock_offsets,
                       std::shared_ptr<std::vector<double>> data) {
    q_ = q;
    closed_blocks_ = std::move(closed_blocks);
    virt_blocks_ = std::move(virt_blocks);
    vblock_offsets_ = std::move(vblock_offsets);
    fullks_aibj_ = std::move(data);
    closed_local_off_.resize(closed_blocks_.size());
    nc_ = 0;
    closed_contiguous_ = !closed_blocks_.empty();
    for (size_t cb = 0; cb < closed_blocks_.size(); ++cb) {
      closed_local_off_[cb] = nc_;
      if (cb > 0 && closed_blocks_[cb].offset() != closed_blocks_[cb - 1].offset() + closed_blocks_[cb - 1].size())
        closed_contiguous_ = false;
      nc_ += closed_blocks_[cb].size();
    }
  }

  bool has_fullks_aibj() const noexcept {
    return fullks_aibj_ && !fullks_aibj_->empty() && q_ > 0 && nc_ > 0;
  }

  // Packed per-vb layout: ptr[P + q * (ic + nc * jv)] at vblock_offsets_[vb].
  void scatter_fullks_aibj(double* fullks_base, const size_t fullks_nocc1,
                           const double scale = 1.0) const noexcept {
    if (!has_fullks_aibj() || !fullks_base) return;
    const size_t ncb = closed_blocks_.size();
    const size_t nvb = virt_blocks_.size();
    const size_t qnc = q_ * nc_;
    const double* base = fullks_aibj_->data();
    for (size_t vb = 0; vb < nvb; ++vb) {
      const size_t nv_b = virt_blocks_[vb].size();
      const size_t v_mo = virt_blocks_[vb].offset();
      const double* vblk = base + vblock_offsets_[vb];
      if (closed_contiguous_) {
        const size_t c_mo0 = closed_blocks_[0].offset();
        for (size_t jv = 0; jv < nv_b; ++jv) {
          double* dst = fullks_base + q_ * (c_mo0 + fullks_nocc1 * (v_mo + jv));
          const double* src = vblk + qnc * jv;
          if (scale == 1.0) {
            for (size_t idx = 0; idx < qnc; ++idx) dst[idx] += src[idx];
          } else {
            for (size_t idx = 0; idx < qnc; ++idx) dst[idx] += scale * src[idx];
          }
        }
      } else {
        for (size_t jv = 0; jv < nv_b; ++jv) {
          const double* src_v = vblk + qnc * jv;
          for (size_t cb = 0; cb < ncb; ++cb) {
            const size_t qncb = q_ * closed_blocks_[cb].size();
            double* dst = fullks_base + q_ * (closed_blocks_[cb].offset() + fullks_nocc1 * (v_mo + jv));
            const double* src = src_v + q_ * closed_local_off_[cb];
            if (scale == 1.0) {
              for (size_t idx = 0; idx < qncb; ++idx) dst[idx] += src[idx];
            } else {
              for (size_t idx = 0; idx < qncb; ++idx) dst[idx] += scale * src[idx];
            }
          }
        }
      }
    }
  }
};

class MSCASPT2 {
  protected:
    std::shared_ptr<const SMITH_Info<double>> info_;

    IndexRange virt_;
    IndexRange active_;
    IndexRange closed_;
    std::shared_ptr<const IndexRange> rvirt_;
    std::shared_ptr<const IndexRange> ractive_;
    std::shared_ptr<const IndexRange> rclosed_;

    std::shared_ptr<const Matrix> heff_;
    std::shared_ptr<const Matrix> fockact_;
    std::shared_ptr<const Matrix> xmsmat_;
    std::vector<double> e0all_;

    // tensors used by SMITH internally
    double e0_ = 0.0;
    std::shared_ptr<Tensor> t2;
    std::shared_ptr<Tensor> l2;
    std::shared_ptr<Tensor> h1_;
    std::shared_ptr<Tensor> f1_;
    std::shared_ptr<Tensor> v2_;
    std::shared_ptr<Tensor> den1;
    std::shared_ptr<Tensor> den2;
    std::shared_ptr<Tensor> Den1;
    std::shared_ptr<Tensor> deci;
    std::shared_ptr<Tensor> rdm0_;
    std::shared_ptr<Tensor> rdm1_;
    std::shared_ptr<Tensor> rdm2_;
    std::shared_ptr<Tensor> rdm3_;
    std::shared_ptr<Tensor> rdm4_;
    std::shared_ptr<Tensor> rdm4f_;
    std::shared_ptr<Vec<Tensor>> den0ciall;
    std::shared_ptr<Vec<Tensor>> den1ciall;
    std::shared_ptr<Vec<Tensor>> den2ciall;
    std::shared_ptr<Vec<Tensor>> den3ciall;
    std::shared_ptr<Vec<Tensor>> den4ciall;
    std::shared_ptr<Tensor> den0ci;
    std::shared_ptr<Tensor> den1ci;
    std::shared_ptr<Tensor> den2ci;
    std::shared_ptr<Tensor> den3ci;
    std::shared_ptr<Tensor> den4ci;
    std::shared_ptr<Tensor> den0cit;
    std::shared_ptr<Tensor> den1cit;
    std::shared_ptr<Tensor> den2cit;
    std::shared_ptr<Tensor> den3cit;
    std::shared_ptr<Tensor> den4cit;
    std::shared_ptr<double> den0cirdmt;
    std::shared_ptr<RDM<1>> den1cirdmt;
    std::shared_ptr<RDM<2>> den2cirdmt;
    std::shared_ptr<RDM<3>> den3cirdmt;
    std::shared_ptr<RDM<3>> den4cirdmt;

    // storage for output
    std::shared_ptr<Matrix> den1_;
    std::shared_ptr<Matrix> den2_;
    std::shared_ptr<Tensor> Den1_;
    std::shared_ptr<Dvec> ci_deriv_;
    std::shared_ptr<Matrix> dcheck_;
    // for derivative coupling only
    std::shared_ptr<Matrix> vden1_;

    // passed from CASPT2
    std::vector<std::shared_ptr<MultiTensor>> t2all_;
    std::vector<std::shared_ptr<MultiTensor>> lall_;
    std::vector<std::shared_ptr<MultiTensor>> rall_;
    std::shared_ptr<Vec<Tensor>> rdm0all_;
    std::shared_ptr<Vec<Tensor>> rdm1all_;
    std::shared_ptr<Vec<Tensor>> rdm2all_;
    std::shared_ptr<Vec<Tensor>> rdm3all_;
    std::shared_ptr<Vec<Tensor>> rdm4all_;
    std::shared_ptr<Vec<Tensor>> rdm4fall_;
    std::shared_ptr<VectorB> rdm0deriv_;
    std::shared_ptr<Matrix> rdm1deriv_;
    std::shared_ptr<Matrix> rdm2deriv_;
    std::shared_ptr<Matrix> rdm2fderiv_;
    std::shared_ptr<Matrix> rdm3fderiv_;

    // in orthogonal basis
    std::shared_ptr<Orthogonal_Basis> l_orthogonal_;
    std::shared_ptr<Orthogonal_Basis> t_orthogonal_;
    std::shared_ptr<const Denom<double>> denom_;
    std::vector<double> eig_;
    std::vector<double> nimag_;
    std::vector<double> tl_norm_aibj_;

    std::shared_ptr<VecRDM<1>> etensor1_;
    std::shared_ptr<VecRDM<2>> etensor2_;
    std::shared_ptr<VecRDM<3>> etensor3_;
    std::shared_ptr<VecRDM<3>> etensor4_;

    std::shared_ptr<FutureTensor> Gamma0_();
    std::shared_ptr<FutureTensor> Gamma31_();
    std::shared_ptr<FutureTensor> Gamma34_();
    std::shared_ptr<FutureTensor> Gamma92_();
    std::shared_ptr<FutureTensor> Gamma1_();
    std::shared_ptr<FutureTensor> Gamma32_();
    std::shared_ptr<FutureTensor> Gamma35_();
    std::shared_ptr<FutureTensor> Gamma2_();
    std::shared_ptr<FutureTensor> Gamma37_();
    std::shared_ptr<FutureTensor> Gamma3_();
    std::shared_ptr<FutureTensor> Gamma4_();
    std::shared_ptr<FutureTensor> Gamma56_();
    std::shared_ptr<FutureTensor> Gamma57_();
    std::shared_ptr<FutureTensor> Gamma5_();
    std::shared_ptr<FutureTensor> Gamma58_();
    std::shared_ptr<FutureTensor> Gamma6_();
    std::shared_ptr<FutureTensor> Gamma7_();
    std::shared_ptr<FutureTensor> Gamma60_();
    std::shared_ptr<FutureTensor> Gamma9_();
    std::shared_ptr<FutureTensor> Gamma62_();
    std::shared_ptr<FutureTensor> Gamma12_();
    std::shared_ptr<FutureTensor> Gamma65_();
    std::shared_ptr<FutureTensor> Gamma14_();
    std::shared_ptr<FutureTensor> Gamma16_();
    std::shared_ptr<FutureTensor> Gamma22_();
    std::shared_ptr<FutureTensor> Gamma28_();
    std::shared_ptr<FutureTensor> Gamma29_();
    std::shared_ptr<FutureTensor> Gamma51_();

    std::shared_ptr<Queue> make_densityq(const bool reset = true, const bool diagonal = true);
    std::shared_ptr<Queue> make_densityq_direct4(bool reset, bool diagonal, std::shared_ptr<RDM<3>> weight);
    std::shared_ptr<Queue> make_density1q(const bool reset = true, const bool diagonal = true);
    std::shared_ptr<Queue> make_density2q(const bool reset = true, const bool diagonal = true);
    std::shared_ptr<Queue> make_deciq(const bool reset = true, const bool diagonal = true);
    std::shared_ptr<Queue> make_deci2q(const bool reset = true, const bool diagonal = true);
    std::shared_ptr<Queue> make_deci3q(const bool reset = true, const bool diagonal = true);
    std::shared_ptr<Queue> make_deci4q(const bool reset = true, const bool diagonal = true);

    std::tuple<std::shared_ptr<Vec<double>>,std::shared_ptr<VecRDM<1>>,std::shared_ptr<VecRDM<2>>,std::shared_ptr<VecRDM<3>>,std::shared_ptr<VecRDM<3>>> feed_denci();
    std::shared_ptr<VectorB> contract_rdm_deriv(std::shared_ptr<const CIWfn> ciwfn, int offset, int size, std::shared_ptr<const Matrix> fock);
    void zero_total();
    void add_total(double factor);
    void do_rdm_deriv(double factor);

    std::tuple<std::shared_ptr<RDM<1>>,std::shared_ptr<RDM<2>>,std::shared_ptr<RDM<3>>,std::shared_ptr<RDM<4>>> feed_rdm(const int ist, const int jst, const bool with_four = true) const;
    std::tuple<std::shared_ptr<Matrix>,std::shared_ptr<VecRDM<1>>,std::shared_ptr<VecRDM<2>>,std::shared_ptr<VecRDM<3>>,std::shared_ptr<VecRDM<3>>,std::vector<double>>
      make_d2_imag(std::vector<std::shared_ptr<RDM<3>>>* direct4_weights = nullptr,
                   const bool legacy = false,
                   const bool need_ci = true) const;

    // same function as that implemented in SpinFreeMethod
    void set_rdm(const int ist, const int jst) {
      rdm0_ = rdm0all_->at(jst, ist);
      rdm1_ = rdm1all_->at(jst, ist);
      rdm2_ = rdm2all_->at(jst, ist);
      rdm3_ = rdm3all_->at(jst, ist);
      rdm4f_ = rdm4fall_->at(jst, ist);
      if (info_->rdm4_eval())
        rdm4_ = rdm4all_->at(jst, ist);

      mpi__->barrier();
    }

    struct StateWorkerTag {};
    MSCASPT2(const MSCASPT2& parent, StateWorkerTag);

  public:
    MSCASPT2(const CASPT2::CASPT2& cas, const bool alloc_den2 = true);
    ~MSCASPT2() {}

    void solve_gradient(const int targetJ, const int targetI, const bool nocider = false);
    void solve_dm(const int targetJ, const int targetI);

    std::shared_ptr<const Matrix> rdm11() const { return den1_; }
    std::shared_ptr<const Matrix> rdm12() const { return den2_; }
    std::shared_ptr<const Tensor> rdm21() const { return Den1_; }
    std::shared_ptr<const Matrix> vden1() const { return vden1_; }
    std::shared_ptr<Dvec> ci_deriv() const { return ci_deriv_; }
    std::shared_ptr<const Matrix> dcheck() const { return dcheck_; }
    std::vector<double> nimag() const { return nimag_; }
    const std::vector<double>& tl_norm_aibj() const { return tl_norm_aibj_; }
};

// Multi-target batched Fused direct4 + CI derivative contraction (Issue #2).
struct FusedBatchTargetOutput {
  size_t slot = 0;
  bool captured = false;
  bool has_direct4 = false;
  std::shared_ptr<Matrix> d4_act_sym;  // nact x nact, symmetrized sum over states (null if !has_direct4)
  std::shared_ptr<Matrix> ci_raw;      // rows x nstates in XMS-rotated CSF basis
};

struct FusedBatchSharedRef {
  int nstates = 0;
  size_t nact = 0;
  size_t rows = 0;
  double min_de0 = 0.0;
  std::shared_ptr<const SMITH_Info<double>> info;
  std::shared_ptr<const Matrix> xmsmat;
  std::vector<double> e0all;
  std::vector<std::shared_ptr<Matrix>> rdm1_xms;
  std::vector<std::vector<double>> c_owned;
  std::vector<std::vector<double>> first_owned;
  std::shared_ptr<const void> rdm_cache_keepalive;
  std::vector<const double*> c_ptrs;
  std::vector<const double*> first_ptrs;
  std::function<void(int, const double*, double, double*)> add_one_body;
};

struct DeferredFusedBatchImpl;

class DeferredFusedBatch {
  std::shared_ptr<DeferredFusedBatchImpl> impl_;
 public:
  DeferredFusedBatch(size_t num_slots, bool check_mode, int expected_nstates);
  ~DeferredFusedBatch();

  void set_current_slot(size_t slot);
  void set_capture_mode(bool defer_capture, bool record_scalar_ref);
  void begin_do_rdm_deriv();
  bool last_call_deferred() const;
  bool try_get_shared_rdm23(const std::shared_ptr<const CIWfn>& ciwfn, int nstates,
                            const std::vector<std::shared_ptr<RDM<2>>>*& r2_out,
                            const std::vector<std::shared_ptr<RDM<3>>>*& r3_out) const;
  bool slot_captured(size_t slot) const;
  bool slot_has_ref(size_t slot) const;
  size_t captured_count() const;

  std::vector<FusedBatchTargetOutput> execute(FusedBatchSharedRef& shared_out);

  DeferredFusedBatchImpl* impl() const { return impl_.get(); }
};

class ScopedDeferredFusedBatch {
  DeferredFusedBatch* prev_;
 public:
  explicit ScopedDeferredFusedBatch(DeferredFusedBatch* batch);
  ~ScopedDeferredFusedBatch();
  ScopedDeferredFusedBatch(const ScopedDeferredFusedBatch&) = delete;
  ScopedDeferredFusedBatch& operator=(const ScopedDeferredFusedBatch&) = delete;
};

DeferredFusedBatch* current_deferred_fused_batch();

}
}
}
#endif

