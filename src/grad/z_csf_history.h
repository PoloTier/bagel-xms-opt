// Store the CI part of the Z Krylov vectors in one fixed singlet basis.
#pragma once
#include <src/ci/fci/csf_rdm4.h>
#include <src/ci/fci/native_csf/native_context.h>
#include <src/casopt/context.h>
#include <src/ci/fci/dvec.h>
#include <src/util/math/linearRM.h>
#include <src/util/math/pairfile.h>
#include <cstdio>

namespace bagel {

class ZKrylovHistory {
  using Original = PairFile<Matrix,Dvec>;
  using Compact = PairFile<Matrix,Matrix>;
  std::shared_ptr<const csf_rdm4::Table> table_;
  std::shared_ptr<const Determinants> det_;
  std::unique_ptr<LinearRM<Original>> original_;
  std::unique_ptr<LinearRM<Compact>> compact_;
  size_t states_, iterations_ = 0;
  double max_discarded_ = 0.0;

  std::shared_ptr<Compact> pack(const std::shared_ptr<Original>& v) {
    const auto& ci = v->second();
    auto columns = std::make_shared<Matrix>(table_->ncsf(),states_,true);
    std::vector<double> projected;
    for (size_t s=0; s<states_; ++s) {
      const double error = table_->project(ci->data(s)->data(),projected);
      if (!(error <= 1.e-8))
        throw std::runtime_error("Z CSF Krylov: input outside the singlet space at state "
                                 + std::to_string(s) + ", iteration " + std::to_string(iterations_));
      max_discarded_ = std::max(max_discarded_,error);
      std::copy(projected.begin(),projected.end(),columns->element_ptr(0,s));
    }
    return std::make_shared<Compact>(v->first(),columns);
  }

  std::shared_ptr<Original> unpack(const std::shared_ptr<Compact>& v) const {
    auto ci = std::make_shared<Dvec>(det_,states_);
    for (size_t s=0; s<states_; ++s)
      table_->expand(v->second()->element_ptr(0,s),ci->data(s)->data());
    return std::make_shared<Original>(v->first(),ci);
  }

public:
  ZKrylovHistory(int max, const std::shared_ptr<Original>& rhs, bool use_csf)
    : det_(rhs->second()->det()), states_(rhs->second()->ij()) {
    if (!use_csf) {
      original_.reset(new LinearRM<Original>(max,rhs));
      return;
    }
    const std::string& cfg_path = casopt::active_config().z_csf_table;
    const char* path = !cfg_path.empty() ? cfg_path.c_str()
        : (native_csf::current() ? native_csf::current()->table_path.c_str() : nullptr);
    if (!path || !*path || mpi__->size() != 1)
      throw std::invalid_argument("Z CSF Krylov requires casscf_opt.z_csf_table (or ci_basis=csf) and one MPI rank");
    table_ = csf_rdm4::load(path,det_->norb(),det_->nelea(),det_->neleb(),det_->size());
    compact_.reset(new LinearRM<Compact>(max,pack(rhs)));
  }

  std::shared_ptr<Original> compute_residual(const std::shared_ptr<Original>& trial,
                                             const std::shared_ptr<Original>& sigma) {
    if (original_) return original_->compute_residual(trial,sigma);
    const auto c = pack(trial);
    const auto h = pack(sigma);
    ++iterations_;
    return unpack(compact_->compute_residual(c,h));
  }

  double max_discarded_rel() const { return max_discarded_; }

  std::shared_ptr<Original> civec(bool report=true) const {
    if (original_) return original_->civec();
    if (report) std::fprintf(stdout,"Z CSF Krylov: mode=csf det_rows=%zu csf_rows=%zu states=%zu "
                 "iterations=%zu max_discarded_rel=%.9g\n",
                 det_->size(),table_->ncsf(),states_,iterations_,max_discarded_);
    return unpack(compact_->civec());
  }
};
}
