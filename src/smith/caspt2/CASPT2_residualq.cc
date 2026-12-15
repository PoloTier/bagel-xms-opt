//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: CASPT2_residualqq.cc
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


#include <src/smith/caspt2/CASPT2.h>
#include <src/smith/caspt2/residual_gamma.h>
#include <src/smith/caspt2/CASPT2_tasks.h>
#include <src/smith/caspt2/smith_dag_opt.h>
#include <src/smith/caspt2/fused_residual_kernels.h>
#include <src/smith/caspt2/auto_builder_caspt2_residualq.h>
#include <src/smith/caspt2/generated_v2/auto_v2_builder_caspt2_residualq.h>

using namespace std;
using namespace bagel;
using namespace bagel::SMITH;

namespace {

// The generated Gamma factories each return a fresh FutureTensor. Its base
// holds shared storage with the producer output. The combined tensor borrows
// that output, so the axpy needs no third active^4 array. Both producers run
// inside the consuming task, after its dependencies and before its subtasks.
class ShiftedResidualGamma final : public bagel::SMITH::CASPT2::Tensor {
  using Tensor = bagel::SMITH::CASPT2::Tensor;
  std::shared_ptr<Tensor> h_, s_;
  double energy_;

  public:
    ShiftedResidualGamma(std::shared_ptr<Tensor> h, std::shared_ptr<Tensor> s, double e)
      : Tensor(*h), h_(std::move(h)), s_(std::move(s)), energy_(e) {}

    void init() const override {
      if (initialized_) return;
      h_->init();
      s_->init();
      h_->ax_plus_y(-energy_, *s_);
      initialized_ = true;
    }
};

bool factor_residual_gamma() {
  static const bool enabled = [] {
    const char* value = std::getenv("BAGEL_CASPT2_FACTOR_RESIDUAL");
    if (!value || std::string(value) == "0") return false;
    if (std::string(value) == "1") return true;
    throw std::invalid_argument("BAGEL_CASPT2_FACTOR_RESIDUAL must be 0 or 1");
  }();
  return enabled;
}

}  // namespace

shared_ptr<Queue> CASPT2::CASPT2::make_residualq(const bool reset, const bool diagonal) {
  return make_residualq(reset, diagonal, nullptr);
}

shared_ptr<Queue> CASPT2::CASPT2::make_residualq(const bool reset, const bool diagonal, ResidualGammaCache* cache) {

  array<shared_ptr<const IndexRange>,3> pindex = {{rclosed_, ractive_, rvirt_}};
  if (::bagel::SMITH::auto_rt::auto_codegen_v2_enabled() && mpi__->size() == 1) {
    auto auto_df = dagopt::inspect_diag_fock(f1_, closed_, virt_);
    const bool is_diag = (auto_df && auto_df->is_diagonal);
    const bool use_cache = (cache != nullptr && cache->is_eligible() && info_->sssr());
    const bool use_pair = ::bagel::SMITH::auto_rt::v2_pair_k40_enabled();
    if (is_diag) {
      static const bool ann = [&] {
        std::cout << "AUTO_CODEGEN_V2 active: CASPT2_residualq (mode=diag, pair_k40=" << use_pair << ")" << std::endl;
        return true;
      }();
      (void)ann;
    } else {
      static const bool ann = [&] {
        std::cout << "AUTO_CODEGEN_V2 active: CASPT2_residualq (mode=general, pair_k40=" << use_pair << ")" << std::endl;
        return true;
      }();
      (void)ann;
    }
    #define AUTO_V2_CASPT2_RAW_G(N) (this->Gamma##N##_())
    auto resolve_gamma = [this, cache, use_cache](int gid) -> std::shared_ptr<Tensor> {
      if (use_cache) {
        if (auto hit = cache->find_small_gamma(gid)) return hit;
      }
      auto raw = AUTO_GAMMA_RESOLVE_Caspt2Res(gid, AUTO_V2_CASPT2_RAW_G);
      if (!raw) return nullptr;
      if (use_cache && raw->rank() < 6) {
        return cache->small_gamma(gid, [raw]() -> std::shared_ptr<Tensor> { return raw; });
      }
      return ::bagel::SMITH::auto_rt::materialize_future(raw);
    };
    #undef AUTO_V2_CASPT2_RAW_G
    std::map<std::string, std::shared_ptr<Tensor>> tmap{{"r", r}, {"f1", f1_}, {"t2", t2}};
    void* gc = use_cache ? static_cast<void*>(cache) : nullptr;
    if (is_diag) {
      std::shared_ptr<const std::vector<double>> eig_ptr(auto_df, &auto_df->eig);
      return ::bagel::SMITH::v2_gen::build_auto_v2_caspt2_residualq_diag<std::shared_ptr<Queue>>(
          reset, diagonal, this->e0_, eig_ptr, pindex, tmap, resolve_gamma, gc, use_pair);
    } else {
      return ::bagel::SMITH::v2_gen::build_auto_v2_caspt2_residualq_general<std::shared_ptr<Queue>>(
          reset, diagonal, this->e0_, pindex, tmap, resolve_gamma, gc, use_pair);
    }
  }
  if (::bagel::SMITH::auto_rt::auto_codegen_enabled() && mpi__->size() == 1) {
    auto auto_df = dagopt::inspect_diag_fock(f1_, closed_, virt_);
    if (auto_df && auto_df->is_diagonal) {
      static const bool announced_auto = [] {
        std::cout << "AUTO_CODEGEN active: CASPT2_residualq (auto-synthesized C++20 compiler kernels)" << std::endl;
        return true;
      }();
      (void)announced_auto;
      #define AUTO_CASPT2_RAW_G(N) (this->Gamma##N##_())
      #define AUTO_CASPT2_CACHED_G(N) ((cache != nullptr && cache->is_eligible() && info_->sssr()) ? cache->small_gamma((N), [this]() -> std::shared_ptr<Tensor> { return this->Gamma##N##_(); }) : ::bagel::SMITH::auto_rt::materialize_future(this->Gamma##N##_()))
      std::shared_ptr<const std::vector<double>> eig_ptr(auto_df, &auto_df->eig);
      auto auto_q = ::bagel::SMITH::CASPT2::build_auto_Caspt2Res(
          reset, diagonal, this->e0_, eig_ptr, pindex,
          {{"r", r}, {"f1_", f1_}, {"t2", t2}},
          [&](int gid) { return AUTO_GAMMA_RESOLVE_Caspt2Res(gid, AUTO_CASPT2_CACHED_G); },
          [this](int gid) { return AUTO_GAMMA_RESOLVE_Caspt2Res(gid, AUTO_CASPT2_RAW_G); },
          cache);
      #undef AUTO_CASPT2_RAW_G
      #undef AUTO_CASPT2_CACHED_G
      return auto_q;
    }
  }
  static const bool enable_product_cse = [] {
    const char* value = std::getenv("BAGEL_CASPT2_RESIDUAL_CSE");
    if (!value || std::string(value) == "0") return false;
    if (std::string(value) == "1") return true;
    throw std::invalid_argument("BAGEL_CASPT2_RESIDUAL_CSE must be 0 or 1");
  }();
  const bool share_residual_products = enable_product_cse && diagonal && info_->sssr() && mpi__->size() == 1;
  const bool dag_opt_flag = dagopt::residual_dag_opt_enabled() && diagonal && info_->sssr() && mpi__->size() == 1;
  auto sub_flag = [](const char* name) {
    const char* v = std::getenv(name);
    return !v || std::string(v) != "0";
  };
  auto diag_fock = dag_opt_flag ? dagopt::inspect_diag_fock(f1_, closed_, virt_) : nullptr;
  const bool use_dag_fock = dag_opt_flag && diag_fock && diag_fock->is_diagonal && sub_flag("BAGEL_RDAG_FOCK");
  const bool use_dag_cse = dag_opt_flag && diag_fock && diag_fock->is_diagonal && sub_flag("BAGEL_RDAG_CSE");
  const bool use_dag_opt = use_dag_fock && use_dag_cse;
  const bool use_fused_kernels = use_dag_opt && dagopt::residual_fused_kernels_enabled();
  if (use_fused_kernels) {
    static const bool announced_fused = [] {
      std::cout << "RESIDUAL_FUSED_KERNELS active (11 zero-copy fused kernels, 70 tasks -> 11, coalesced Gamma6)" << std::endl;
      return true;
    }();
    (void)announced_fused;
  }
  const bool cache_small_gamma = dag_opt_flag && (cache != nullptr) && sub_flag("BAGEL_RDAG_GAMMA");
  if (dag_opt_flag) {
    static const bool announced_dag = [&] {
      std::cout << "RESIDUAL_DAG_OPT active (fock=" << use_dag_fock << ", cse=" << use_dag_cse
                << ", gamma=" << cache_small_gamma << ")" << std::endl;
      return true;
    }();
    (void)announced_dag;
  }
  auto get_small_gamma = [&](int gid, bagel::SMITH::CASPT2::GammaFactory fn) -> shared_ptr<Tensor> {
    if (cache_small_gamma) return cache->small_gamma(gid, std::move(fn));
    return fn();
  };
  auto get_shifted_gamma = [&](int gid, bagel::SMITH::CASPT2::GammaFactory fh, bagel::SMITH::CASPT2::GammaFactory fs, double e0) -> shared_ptr<Tensor> {
    if (cache_small_gamma) return cache->shifted_gamma(gid, std::move(fh), std::move(fs), e0);
    return make_shared<ShiftedResidualGamma>(fh(), fs(), e0);
  };
  auto residualq = make_shared<Queue>();
  auto tensor37 = vector<shared_ptr<Tensor>>{r};
  auto task37 = make_shared<Task37>(tensor37, reset);
  residualq->add_task(task37);

  vector<IndexRange> I0_index = {closed_, closed_, active_, active_};
  auto I0 = make_shared<Tensor>(I0_index);
  auto tensor38 = vector<shared_ptr<Tensor>>{r, I0};
  auto task38 = make_shared<Task38>(tensor38, pindex);
  task38->add_dep(task37);
  residualq->add_task(task38);

  shared_ptr<Tensor> gamma_for_task39;
  if (factor_residual_gamma())
    gamma_for_task39 = get_shifted_gamma(10039, [this] { return Gamma0_(); }, [this] { return Gamma92_(); }, this->e0_);
  else
    gamma_for_task39 = get_small_gamma(0, [this] { return Gamma0_(); });
  auto tensor39 = vector<shared_ptr<Tensor>>{I0, gamma_for_task39, t2};
  auto task39 = make_shared<Task39>(tensor39, pindex);
  task38->add_dep(task39);
  task39->add_dep(task37);
  residualq->add_task(task39);

  if (!factor_residual_gamma()) {
    auto tensor40 = vector<shared_ptr<Tensor>>{I0, get_small_gamma(92, [this] { return Gamma92_(); }), t2};
    auto task40 = make_shared<Task40>(tensor40, pindex, this->e0_);
    task38->add_dep(task40);
    task40->add_dep(task37);
    residualq->add_task(task40);
  }

  vector<IndexRange> I2_index = {closed_, active_, active_, closed_};
  auto I2 = make_shared<Tensor>(I2_index);
  auto tensor41 = vector<shared_ptr<Tensor>>{r, I2};
  auto task41 = make_shared<Task41>(tensor41, pindex);
  task41->add_dep(task37);
  residualq->add_task(task41);

  vector<IndexRange> I3_index = {closed_, closed_, active_, active_};
  auto I3 = make_shared<Tensor>(I3_index);
  shared_ptr<Task> task42;
  if (use_dag_fock) {
    task42 = make_shared<dagopt::DiagonalFockScaleTask<0,1,1,0,0,2,3,1,3>>(I2, I3, diag_fock, pindex, 1.0);
  } else {
    auto tensor42 = vector<shared_ptr<Tensor>>{I2, f1_, I3};
    task42 = make_shared<Task42>(tensor42, pindex);
  }
  task41->add_dep(task42);
  task42->add_dep(task37);
  residualq->add_task(task42);

  auto tensor43 = vector<shared_ptr<Tensor>>{I3, get_small_gamma(92, [this] { return Gamma92_(); }), t2};
  auto task43 = make_shared<Task43>(tensor43, pindex);
  task42->add_dep(task43);
  task43->add_dep(task37);
  residualq->add_task(task43);

  vector<IndexRange> I6_index = {closed_, active_, active_, active_};
  auto I6 = make_shared<Tensor>(I6_index);
  auto tensor44 = vector<shared_ptr<Tensor>>{I2, f1_, I6};
  auto task44 = make_shared<Task44>(tensor44, pindex);
  task41->add_dep(task44);
  task44->add_dep(task37);
  residualq->add_task(task44);

  auto task45 = make_residual_gamma_task<Task45>(cache, I6, [this] { return Gamma2_(); }, t2, pindex,
      {45, 0, pack_residual_gamma<0,1,3,2,4,5>, pack_residual_rhs<0,1,3,2>, 1.0});
  task44->add_dep(task45);
  task45->add_dep(task37);
  residualq->add_task(task45);

  vector<IndexRange> I9_index = {closed_, closed_, active_, active_};
  auto I9 = make_shared<Tensor>(I9_index);
  auto tensor46 = vector<shared_ptr<Tensor>>{I2, get_small_gamma(3, [this] { return Gamma3_(); }), I9};
  auto task46 = make_shared<Task46>(tensor46, pindex);
  task41->add_dep(task46);
  task46->add_dep(task37);
  residualq->add_task(task46);

  auto tensor47 = vector<shared_ptr<Tensor>>{I9, f1_, t2};
  auto task47 = make_shared<Task47>(tensor47, pindex);
  task46->add_dep(task47);
  task47->add_dep(task37);
  residualq->add_task(task47);

  vector<IndexRange> I11_index = {closed_, active_, active_, active_};
  auto I11 = make_shared<Tensor>(I11_index);
  auto tensor48 = vector<shared_ptr<Tensor>>{r, I11};
  auto task48 = make_shared<Task48>(tensor48, pindex);
  task48->add_dep(task37);
  residualq->add_task(task48);

  vector<IndexRange> I12_index = {closed_, active_, active_, active_};
  auto I12 = make_shared<Tensor>(I12_index);
  auto task49 = make_residual_gamma_task<Task49>(cache, I11, [this] { return Gamma4_(); }, I12, pindex,
      {49, 0, pack_residual_gamma<1,2,3,0,4,5>, pack_residual_rhs<1,3,2,0>, 1.0});
  task48->add_dep(task49);
  task49->add_dep(task37);
  residualq->add_task(task49);

  auto tensor50 = vector<shared_ptr<Tensor>>{I12, f1_, t2};
  auto task50 = make_shared<Task50>(tensor50, pindex);
  task49->add_dep(task50);
  task50->add_dep(task37);
  residualq->add_task(task50);

  auto task51 = make_residual_gamma_task<Task51>(cache, I11, [this] { return Gamma5_(); }, t2, pindex,
      {51, 0, pack_residual_gamma<0,1,3,2,4,5>, pack_residual_rhs<0,1,3,2>, 1.0});
  task48->add_dep(task51);
  task51->add_dep(task37);
  residualq->add_task(task51);

  vector<IndexRange> I17_index = {closed_, active_, active_, active_};
  auto I17 = make_shared<Tensor>(I17_index);
  shared_ptr<Task> task52;
  if (use_dag_fock) {
    task52 = make_shared<dagopt::DiagonalFockScaleTask<0,1,1,1,0,1,2,3,0>>(I11, I17, diag_fock, pindex, 1.0);
  } else {
    auto tensor52 = vector<shared_ptr<Tensor>>{I11, f1_, I17};
    task52 = make_shared<Task52>(tensor52, pindex);
  }
  task48->add_dep(task52);
  task52->add_dep(task37);
  residualq->add_task(task52);

  auto task53 = make_residual_gamma_task<Task53>(cache, I17, [this] { return Gamma6_(); }, t2, pindex,
      {53, 0, pack_residual_gamma<0,1,3,2,4,5>, pack_residual_rhs<0,1,3,2>, -1.0});
  task52->add_dep(task53);
  task53->add_dep(task37);
  residualq->add_task(task53);

  vector<IndexRange> I20_index = {closed_, active_};
  auto I20 = make_shared<Tensor>(I20_index);
  auto tensor54 = vector<shared_ptr<Tensor>>{I11, get_small_gamma(7, [this] { return Gamma7_(); }), I20};
  auto task54 = make_shared<Task54>(tensor54, pindex);
  task48->add_dep(task54);
  task54->add_dep(task37);
  residualq->add_task(task54);

  if (use_fused_kernels) {
    auto task55 = make_shared<dagopt::FusedI20Task>(I20, f1_, t2, pindex);
    task54->add_dep(task55);
    task55->add_dep(task37);
    residualq->add_task(task55);
  } else {
    vector<IndexRange> I21_index = {closed_, virt_, closed_, active_};
    auto I21 = make_shared<Tensor>(I21_index);
    auto tensor55 = vector<shared_ptr<Tensor>>{I20, f1_, I21};
    auto task55 = make_shared<Task55>(tensor55, pindex);
    task54->add_dep(task55);
    task55->add_dep(task37);
    residualq->add_task(task55);

    auto tensor56 = vector<shared_ptr<Tensor>>{I21, t2};
    auto task56 = make_shared<Task56>(tensor56, pindex);
    task55->add_dep(task56);
    task56->add_dep(task37);
    residualq->add_task(task56);
  }

  vector<IndexRange> I26_index = {active_, closed_, active_, active_};
  auto I26 = make_shared<Tensor>(I26_index);
  auto task57 = make_residual_gamma_task<Task57>(cache, I11, [this] { return Gamma9_(); }, I26, pindex,
      {57, 0, pack_residual_gamma<0,1,3,2,4,5>, pack_residual_rhs<0,3,2,1>, 1.0});
  task48->add_dep(task57);
  task57->add_dep(task37);
  residualq->add_task(task57);

  auto tensor58 = vector<shared_ptr<Tensor>>{I26, f1_, t2};
  auto task58 = make_shared<Task58>(tensor58, pindex);
  task57->add_dep(task58);
  task58->add_dep(task37);
  residualq->add_task(task58);

  vector<IndexRange> I29_index = {closed_, active_, active_, active_};
  auto I29 = make_shared<Tensor>(I29_index);
  auto task59 = make_residual_gamma_task<Task59>(cache, I11, [this] { return Gamma6_(); }, I29, pindex,
      {53, 0, pack_residual_gamma<0,1,3,2,4,5>, pack_residual_rhs<1,2,3,0>, 1.0});
  task48->add_dep(task59);
  task59->add_dep(task37);
  residualq->add_task(task59);

  auto tensor60 = vector<shared_ptr<Tensor>>{I29, t2};
  auto task60 = make_shared<Task60>(tensor60, pindex, this->e0_);
  task59->add_dep(task60);
  task60->add_dep(task37);
  residualq->add_task(task60);

  auto tensor61 = vector<shared_ptr<Tensor>>{I29, f1_, t2};
  auto task61 = make_shared<Task61>(tensor61, pindex);
  task59->add_dep(task61);
  task61->add_dep(task37);
  residualq->add_task(task61);

  vector<IndexRange> I31_index = {closed_, closed_, active_, virt_};
  auto I31 = make_shared<Tensor>(I31_index);
  auto tensor62 = vector<shared_ptr<Tensor>>{r, I31};
  auto task62 = make_shared<Task62>(tensor62, pindex);
  task62->add_dep(task37);
  residualq->add_task(task62);

  vector<IndexRange> I32_index = {closed_, closed_, active_, active_};
  auto I32 = make_shared<Tensor>(I32_index);
  auto tensor63 = vector<shared_ptr<Tensor>>{I31, f1_, I32};
  auto task63 = make_shared<Task63>(tensor63, pindex);
  task62->add_dep(task63);
  task63->add_dep(task37);
  residualq->add_task(task63);

  auto tensor64 = vector<shared_ptr<Tensor>>{I32, get_small_gamma(3, [this] { return Gamma3_(); }), t2};
  auto task64 = make_shared<Task64>(tensor64, pindex);
  task63->add_dep(task64);
  task64->add_dep(task37);
  residualq->add_task(task64);

  vector<IndexRange> I35_index = {closed_, active_};
  auto I35 = make_shared<Tensor>(I35_index);
  auto tensor65 = vector<shared_ptr<Tensor>>{I31, f1_, I35};
  auto task65 = make_shared<Task65>(tensor65, pindex);
  task62->add_dep(task65);
  task65->add_dep(task37);
  residualq->add_task(task65);

  auto tensor66 = vector<shared_ptr<Tensor>>{I35, get_small_gamma(12, [this] { return Gamma12_(); }), t2};
  auto task66 = make_shared<Task66>(tensor66, pindex);
  task65->add_dep(task66);
  task66->add_dep(task37);
  residualq->add_task(task66);

  vector<IndexRange> I38_index = {closed_, active_};
  auto I38 = make_shared<Tensor>(I38_index);
  auto tensor67 = vector<shared_ptr<Tensor>>{I31, f1_, I38};
  auto task67 = make_shared<Task67>(tensor67, pindex);
  task62->add_dep(task67);
  task67->add_dep(task37);
  residualq->add_task(task67);

  auto tensor68 = vector<shared_ptr<Tensor>>{I38, get_small_gamma(12, [this] { return Gamma12_(); }), t2};
  auto task68 = make_shared<Task68>(tensor68, pindex);
  task67->add_dep(task68);
  task68->add_dep(task37);
  residualq->add_task(task68);

  vector<IndexRange> I41_index = {closed_, virt_, closed_, active_};
  shared_ptr<Tensor> I41;
  shared_ptr<Task> task70;
  if (use_fused_kernels) {
    auto g14 = get_small_gamma(14, [this] { return Gamma14_(); });
    auto g16 = get_small_gamma(16, [this] { return Gamma16_(); });
    auto task69_fused = make_shared<dagopt::FusedI31DiagGammaTask>(I31, t2, g14, g16, diag_fock, pindex, this->e0_);
    task62->add_dep(task69_fused);
    task69_fused->add_dep(task37);
    residualq->add_task(task69_fused);
  } else {
    I41 = make_shared<Tensor>(I41_index);
    auto tensor69 = vector<shared_ptr<Tensor>>{I31, get_small_gamma(14, [this] { return Gamma14_(); }), I41};
    auto task69 = make_shared<Task69>(tensor69, pindex);
    task62->add_dep(task69);
    task69->add_dep(task37);
    residualq->add_task(task69);

    auto tensor70 = vector<shared_ptr<Tensor>>{I41, t2};
    task70 = make_shared<Task70>(tensor70, pindex);
    task69->add_dep(task70);
    task70->add_dep(task37);
    residualq->add_task(task70);

    vector<IndexRange> I45_index = {closed_, virt_, closed_, active_};
    auto I45 = make_shared<Tensor>(I45_index);
    shared_ptr<Task> task71;
    if (use_dag_fock) {
      task71 = make_shared<dagopt::DiagonalFockScaleTask<0,0,1,2,0,2,3,1,0>>(I31, I45, diag_fock, pindex, 1.0);
    } else {
      auto tensor71 = vector<shared_ptr<Tensor>>{I31, f1_, I45};
      task71 = make_shared<Task71>(tensor71, pindex);
    }
    task62->add_dep(task71);
    task71->add_dep(task37);
    residualq->add_task(task71);

    vector<IndexRange> I46_index = {closed_, virt_, closed_, active_};
    auto I46 = make_shared<Tensor>(I46_index);
    auto tensor72 = vector<shared_ptr<Tensor>>{I45, get_small_gamma(16, [this] { return Gamma16_(); }), I46};
    auto task72 = make_shared<Task72>(tensor72, pindex);
    task71->add_dep(task72);
    task72->add_dep(task37);
    residualq->add_task(task72);

    auto tensor73 = vector<shared_ptr<Tensor>>{I46, t2};
    auto task73 = make_shared<Task73>(tensor73, pindex);
    task72->add_dep(task73);
    task73->add_dep(task37);
    residualq->add_task(task73);

    vector<IndexRange> I51_index = {closed_, virt_, closed_, active_};
    shared_ptr<Tensor> I51 = use_dag_opt ? nullptr : make_shared<Tensor>(I51_index);
    shared_ptr<Task> task74;
    if (use_dag_opt) {
      task74 = make_shared<dagopt::DiagonalFockScaleTask<0,0,1,2,0,2,3,1,1>>(I31, I45, diag_fock, pindex, 1.0);
      task74->add_dep(task72);
    } else {
      auto tensor74 = vector<shared_ptr<Tensor>>{I31, f1_, I51};
      task74 = make_shared<Task74>(tensor74, pindex);
    }
    task62->add_dep(task74);
    task74->add_dep(task37);
    residualq->add_task(task74);

    vector<IndexRange> I52_index = {closed_, virt_, closed_, active_};
    shared_ptr<Tensor> I52 = use_dag_opt ? nullptr : make_shared<Tensor>(I52_index);
    shared_ptr<Task> task75;
    if (!use_dag_opt) {
      auto tensor75 = vector<shared_ptr<Tensor>>{I51, get_small_gamma(16, [this] { return Gamma16_(); }), I52};
      task75 = make_shared<Task75>(tensor75, pindex);
      task74->add_dep(task75);
      task75->add_dep(task37);
      residualq->add_task(task75);
    }

    shared_ptr<Task> task76;
    if (!use_dag_opt) {
      auto tensor76 = vector<shared_ptr<Tensor>>{I52, t2};
      task76 = make_shared<Task76>(tensor76, pindex);
      task75->add_dep(task76);
      task76->add_dep(task37);
      residualq->add_task(task76);
    }

    vector<IndexRange> I54_index = {closed_, virt_, closed_, active_};
    shared_ptr<Tensor> I54 = use_dag_opt ? nullptr : make_shared<Tensor>(I54_index);
    shared_ptr<Task> task77;
    if (use_dag_opt) {
      task77 = make_shared<dagopt::DiagonalFockScaleTask<0,0,1,2,0,2,3,1,3>>(I31, I45, diag_fock, pindex, -1.0);
      task77->add_dep(task72);
    } else {
      auto tensor77 = vector<shared_ptr<Tensor>>{I31, f1_, I54};
      task77 = make_shared<Task77>(tensor77, pindex);
    }
    task62->add_dep(task77);
    task77->add_dep(task37);
    residualq->add_task(task77);

    vector<IndexRange> I55_index = {closed_, virt_, closed_, active_};
    shared_ptr<Tensor> I55 = use_dag_opt ? nullptr : make_shared<Tensor>(I55_index);
    shared_ptr<Task> task78;
    if (!use_dag_opt) {
      auto tensor78 = vector<shared_ptr<Tensor>>{I54, get_small_gamma(16, [this] { return Gamma16_(); }), I55};
      task78 = make_shared<Task78>(tensor78, pindex);
      task77->add_dep(task78);
      task78->add_dep(task37);
      residualq->add_task(task78);
    }

    shared_ptr<Task> task79;
    if (!use_dag_opt) {
      auto tensor79 = vector<shared_ptr<Tensor>>{I55, t2};
      task79 = make_shared<Task79>(tensor79, pindex);
      task78->add_dep(task79);
      task79->add_dep(task37);
      residualq->add_task(task79);
    }

  }

  vector<IndexRange> I63_index = {virt_, closed_, active_, active_};
  auto I63 = make_shared<Tensor>(I63_index);
  auto tensor80 = vector<shared_ptr<Tensor>>{I31, f1_, I63};
  auto task80 = make_shared<Task80>(tensor80, pindex);
  task62->add_dep(task80);
  task80->add_dep(task37);
  residualq->add_task(task80);

  auto tensor81 = vector<shared_ptr<Tensor>>{I63, get_small_gamma(22, [this] { return Gamma22_(); }), t2};
  auto task81 = make_shared<Task81>(tensor81, pindex);
  task80->add_dep(task81);
  task81->add_dep(task37);
  residualq->add_task(task81);

  auto tensor82 = vector<shared_ptr<Tensor>>{I63, get_small_gamma(12, [this] { return Gamma12_(); }), t2};
  auto task82 = make_shared<Task82>(tensor82, pindex);
  task80->add_dep(task82);
  task82->add_dep(task37);
  residualq->add_task(task82);

  vector<IndexRange> I66_index = {virt_, closed_, active_, active_};
  auto I66 = make_shared<Tensor>(I66_index);
  auto tensor83 = vector<shared_ptr<Tensor>>{I31, f1_, I66};
  auto task83 = make_shared<Task83>(tensor83, pindex);
  task62->add_dep(task83);
  task83->add_dep(task37);
  residualq->add_task(task83);

  vector<IndexRange> I67_index = {active_, virt_, closed_, active_};
  auto I67 = make_shared<Tensor>(I67_index);
  auto tensor84 = vector<shared_ptr<Tensor>>{I66, get_small_gamma(12, [this] { return Gamma12_(); }), I67};
  auto task84 = make_shared<Task84>(tensor84, pindex);
  task83->add_dep(task84);
  task84->add_dep(task37);
  residualq->add_task(task84);

  auto tensor85 = vector<shared_ptr<Tensor>>{I67, t2};
  auto task85 = make_shared<Task85>(tensor85, pindex);
  task84->add_dep(task85);
  task85->add_dep(task37);
  residualq->add_task(task85);

  if (use_fused_kernels) {
    vector<IndexRange> I75_index = {virt_, active_};
    auto I75 = make_shared<Tensor>(I75_index);
    auto task86 = make_shared<dagopt::FusedI31T2ContractTask>(I31, t2, I75, pindex);
    task62->add_dep(task86);
    task86->add_dep(task37);
    residualq->add_task(task86);

    auto tensor87 = vector<shared_ptr<Tensor>>{I75, get_small_gamma(16, [this] { return Gamma16_(); }), f1_};
    auto task87 = make_shared<Task87>(tensor87, pindex);
    task86->add_dep(task87);
    task87->add_dep(task37);
    residualq->add_task(task87);
  } else {
    vector<IndexRange> I75_index = {virt_, active_};
    auto I75 = make_shared<Tensor>(I75_index);
    auto tensor86 = vector<shared_ptr<Tensor>>{I31, t2, I75};
    auto task86 = make_shared<Task86>(tensor86, pindex);
    task62->add_dep(task86);
    task86->add_dep(task37);
    residualq->add_task(task86);

    auto tensor87 = vector<shared_ptr<Tensor>>{I75, get_small_gamma(16, [this] { return Gamma16_(); }), f1_};
    auto task87 = make_shared<Task87>(tensor87, pindex);
    task86->add_dep(task87);
    task87->add_dep(task37);
    residualq->add_task(task87);

    vector<IndexRange> I78_index = {virt_, active_};
    auto I78 = make_shared<Tensor>(I78_index);
    auto tensor88 = vector<shared_ptr<Tensor>>{I31, t2, I78};
    auto task88 = make_shared<Task88>(tensor88, pindex);
    task62->add_dep(task88);
    task88->add_dep(task37);
    residualq->add_task(task88);

    auto tensor89 = vector<shared_ptr<Tensor>>{I78, get_small_gamma(16, [this] { return Gamma16_(); }), f1_};
    auto task89 = make_shared<Task89>(tensor89, pindex);
    task88->add_dep(task89);
    task89->add_dep(task37);
    residualq->add_task(task89);
  }

  if (!use_fused_kernels) {
    vector<IndexRange> I269_index = {closed_, virt_, closed_, active_};
    auto I269 = make_shared<Tensor>(I269_index);
    auto tensor90 = vector<shared_ptr<Tensor>>{I31, get_small_gamma(16, [this] { return Gamma16_(); }), I269};
    auto task90 = make_shared<Task90>(tensor90, pindex);
    task62->add_dep(task90);
    task90->add_dep(task37);
    residualq->add_task(task90);

    auto tensor91 = vector<shared_ptr<Tensor>>{I269, t2};
    auto task91 = make_shared<Task91>(tensor91, pindex, this->e0_);
    task90->add_dep(task91);
    task91->add_dep(task37);
    residualq->add_task(task91);
  }

  vector<IndexRange> I80_index = {closed_, active_, active_, virt_};
  auto I80 = make_shared<Tensor>(I80_index);
  auto tensor92 = vector<shared_ptr<Tensor>>{r, I80};
  auto task92 = make_shared<Task92>(tensor92, pindex);
  task92->add_dep(task37);
  residualq->add_task(task92);

  vector<IndexRange> I81_index = {closed_, active_, active_, active_};
  auto I81 = make_shared<Tensor>(I81_index);
  auto tensor93 = vector<shared_ptr<Tensor>>{I80, f1_, I81};
  auto task93 = make_shared<Task93>(tensor93, pindex);
  task92->add_dep(task93);
  task93->add_dep(task37);
  residualq->add_task(task93);

  auto task94 = make_residual_gamma_task<Task94>(cache, I81, [this] { return Gamma28_(); }, t2, pindex,
      {94, 0, pack_residual_gamma<0,1,3,2,4,5>, pack_residual_rhs<0,1,3,2>, -1.0});
  task93->add_dep(task94);
  task94->add_dep(task37);
  residualq->add_task(task94);

  vector<IndexRange> I84_index = {virt_, closed_, active_, active_};
  auto I84 = make_shared<Tensor>(I84_index);
  auto tensor95 = vector<shared_ptr<Tensor>>{I80, get_small_gamma(29, [this] { return Gamma29_(); }), I84};
  auto task95 = make_shared<Task95>(tensor95, pindex);
  task92->add_dep(task95);
  task95->add_dep(task37);
  residualq->add_task(task95);

  auto tensor96 = vector<shared_ptr<Tensor>>{I84, f1_, t2};
  auto task96 = make_shared<Task96>(tensor96, pindex);
  task95->add_dep(task96);
  task96->add_dep(task37);
  residualq->add_task(task96);

  vector<IndexRange> I87_index = {closed_, virt_, active_, active_};
  auto I87 = make_shared<Tensor>(I87_index);
  auto tensor97 = vector<shared_ptr<Tensor>>{I80, get_small_gamma(7, [this] { return Gamma7_(); }), I87};
  auto task97 = make_shared<Task97>(tensor97, pindex);
  task92->add_dep(task97);
  task97->add_dep(task37);
  residualq->add_task(task97);

  auto tensor98 = vector<shared_ptr<Tensor>>{I87, f1_, t2};
  auto task98 = make_shared<Task98>(tensor98, pindex);
  task97->add_dep(task98);
  task98->add_dep(task37);
  residualq->add_task(task98);

  auto tensor99 = vector<shared_ptr<Tensor>>{I80, get_small_gamma(31, [this] { return Gamma31_(); }), t2};
  auto task99 = make_shared<Task99>(tensor99, pindex);
  task92->add_dep(task99);
  task99->add_dep(task37);
  residualq->add_task(task99);

  vector<IndexRange> I92_index = {virt_, closed_, active_, active_};
  auto I92 = make_shared<Tensor>(I92_index);
  shared_ptr<Task> task100;
  if (use_dag_fock) {
    task100 = make_shared<dagopt::DiagonalFockScaleTask<0,1,1,2,1,3,2,0,0>>(I80, I92, diag_fock, pindex, 1.0);
  } else {
    auto tensor100 = vector<shared_ptr<Tensor>>{I80, f1_, I92};
    task100 = make_shared<Task100>(tensor100, pindex);
  }
  task92->add_dep(task100);
  task100->add_dep(task37);
  residualq->add_task(task100);

  auto tensor101 = vector<shared_ptr<Tensor>>{I92, get_small_gamma(32, [this] { return Gamma32_(); }), t2};
  auto task101 = make_shared<Task101>(tensor101, pindex);
  task100->add_dep(task101);
  task101->add_dep(task37);
  residualq->add_task(task101);

  auto tensor102 = vector<shared_ptr<Tensor>>{I92, get_small_gamma(35, [this] { return Gamma35_(); }), t2};
  auto task102 = make_shared<Task102>(tensor102, pindex);
  task100->add_dep(task102);
  task102->add_dep(task37);
  residualq->add_task(task102);

  vector<IndexRange> I95_index = {virt_, closed_, active_, active_};
  auto I95 = make_shared<Tensor>(I95_index);
  shared_ptr<Task> task103;
  if (use_dag_fock) {
    task103 = make_shared<dagopt::DiagonalFockScaleTask<0,1,1,2,1,3,2,0,3>>(I80, I95, diag_fock, pindex, 1.0);
  } else {
    auto tensor103 = vector<shared_ptr<Tensor>>{I80, f1_, I95};
    task103 = make_shared<Task103>(tensor103, pindex);
  }
  task92->add_dep(task103);
  task103->add_dep(task37);
  residualq->add_task(task103);

  auto tensor104 = vector<shared_ptr<Tensor>>{I95, get_small_gamma(32, [this] { return Gamma32_(); }), t2};
  auto task104 = make_shared<Task104>(tensor104, pindex);
  task103->add_dep(task104);
  task104->add_dep(task37);
  residualq->add_task(task104);

  auto tensor105 = vector<shared_ptr<Tensor>>{I95, get_small_gamma(35, [this] { return Gamma35_(); }), t2};
  auto task105 = make_shared<Task105>(tensor105, pindex);
  task103->add_dep(task105);
  task105->add_dep(task37);
  residualq->add_task(task105);

  auto tensor106 = vector<shared_ptr<Tensor>>{I80, get_small_gamma(34, [this] { return Gamma34_(); }), t2};
  auto task106 = make_shared<Task106>(tensor106, pindex);
  task92->add_dep(task106);
  task106->add_dep(task37);
  residualq->add_task(task106);

  vector<IndexRange> I106_index = {virt_, active_, active_, active_};
  auto I106 = make_shared<Tensor>(I106_index);
  auto tensor107 = vector<shared_ptr<Tensor>>{I80, f1_, I106};
  auto task107 = make_shared<Task107>(tensor107, pindex);
  task92->add_dep(task107);
  task107->add_dep(task37);
  residualq->add_task(task107);

  auto task108 = make_residual_gamma_task<Task108>(cache, I106, [this] { return Gamma37_(); }, t2, pindex,
      {108, 2, pack_residual_gamma<0,2,3,1,4,5>, pack_residual_rhs<0,2,3,1>, 1.0});
  task107->add_dep(task108);
  task108->add_dep(task37);
  residualq->add_task(task108);

  vector<IndexRange> I109_index = {closed_, virt_};
  auto I109 = make_shared<Tensor>(I109_index);
  auto tensor109 = vector<shared_ptr<Tensor>>{I80, get_small_gamma(38, [this] { return Gamma38_(); }), I109};
  auto task109 = make_shared<Task109>(tensor109, pindex);
  task92->add_dep(task109);
  task109->add_dep(task37);
  residualq->add_task(task109);

  shared_ptr<Task> task110;
  if (use_fused_kernels) {
    task110 = make_shared<dagopt::FusedI109Task>(I109, f1_, t2, pindex);
    task109->add_dep(task110);
    task110->add_dep(task37);
    residualq->add_task(task110);
  } else {
    vector<IndexRange> I110_index = {closed_, virt_, closed_, virt_};
    auto I110 = make_shared<Tensor>(I110_index);
    auto tensor110 = vector<shared_ptr<Tensor>>{I109, f1_, I110};
    task110 = make_shared<Task110>(tensor110, pindex);
    task109->add_dep(task110);
    task110->add_dep(task37);
    residualq->add_task(task110);

    auto tensor111 = vector<shared_ptr<Tensor>>{I110, t2};
    auto task111 = make_shared<Task111>(tensor111, pindex);
    task110->add_dep(task111);
    task111->add_dep(task37);
    residualq->add_task(task111);
  }

  vector<IndexRange> I115_index = {active_, closed_, virt_, active_};
  auto I115 = make_shared<Tensor>(I115_index);
  auto tensor112 = vector<shared_ptr<Tensor>>{I80, get_small_gamma(35, [this] { return Gamma35_(); }), I115};
  auto task112 = make_shared<Task112>(tensor112, pindex);
  task92->add_dep(task112);
  task112->add_dep(task37);
  residualq->add_task(task112);

  auto tensor113 = vector<shared_ptr<Tensor>>{I115, t2};
  auto task113 = make_shared<Task113>(tensor113, pindex, this->e0_);
  task112->add_dep(task113);
  task113->add_dep(task37);
  residualq->add_task(task113);

  auto tensor114 = vector<shared_ptr<Tensor>>{I115, f1_, t2};
  auto task114 = make_shared<Task114>(tensor114, pindex);
  task112->add_dep(task114);
  task114->add_dep(task37);
  residualq->add_task(task114);

  vector<IndexRange> I118_index = {active_, virt_, closed_, active_};
  auto I118 = make_shared<Tensor>(I118_index);
  auto tensor115 = vector<shared_ptr<Tensor>>{I80, get_small_gamma(32, [this] { return Gamma32_(); }), I118};
  auto task115 = make_shared<Task115>(tensor115, pindex);
  task92->add_dep(task115);
  task115->add_dep(task37);
  residualq->add_task(task115);

  auto tensor116 = vector<shared_ptr<Tensor>>{I118, t2};
  auto task116 = make_shared<Task116>(tensor116, pindex, this->e0_);
  task115->add_dep(task116);
  task116->add_dep(task37);
  residualq->add_task(task116);

  auto tensor117 = vector<shared_ptr<Tensor>>{I118, f1_, t2};
  auto task117 = make_shared<Task117>(tensor117, pindex);
  task115->add_dep(task117);
  task117->add_dep(task37);
  residualq->add_task(task117);

  vector<IndexRange> I120_index = {closed_, active_, active_, virt_};
  auto I120 = make_shared<Tensor>(I120_index);
  auto tensor118 = vector<shared_ptr<Tensor>>{r, I120};
  auto task118 = make_shared<Task118>(tensor118, pindex);
  task118->add_dep(task37);
  residualq->add_task(task118);

  vector<IndexRange> I121_index = {closed_, active_, active_, active_};
  auto I121 = make_shared<Tensor>(I121_index);
  auto tensor119 = vector<shared_ptr<Tensor>>{I120, f1_, I121};
  auto task119 = make_shared<Task119>(tensor119, pindex);
  task118->add_dep(task119);
  task119->add_dep(task37);
  residualq->add_task(task119);

  auto task120 = make_residual_gamma_task<Task120>(cache, I121, [this] { return Gamma6_(); }, t2, pindex,
      {53, 0, pack_residual_gamma<0,1,3,2,4,5>, pack_residual_rhs<0,1,3,2>, 1.0});
  task119->add_dep(task120);
  task120->add_dep(task37);
  residualq->add_task(task120);

  vector<IndexRange> I124_index = {virt_, closed_, active_, active_};
  auto I124 = make_shared<Tensor>(I124_index);
  auto tensor121 = vector<shared_ptr<Tensor>>{I120, get_small_gamma(7, [this] { return Gamma7_(); }), I124};
  auto task121 = make_shared<Task121>(tensor121, pindex);
  task118->add_dep(task121);
  task121->add_dep(task37);
  residualq->add_task(task121);

  if (use_fused_kernels) {
    auto task122 = make_shared<dagopt::FusedI124Task>(I124, f1_, t2, pindex);
    task121->add_dep(task122);
    task122->add_dep(task37);
    residualq->add_task(task122);
  } else {
    vector<IndexRange> I125_index = {closed_, virt_, closed_, active_};
    auto I125 = use_dag_cse ? I41 : make_shared<Tensor>(I125_index);
    auto tensor122 = vector<shared_ptr<Tensor>>{I124, f1_, I125};
    auto task122 = make_shared<Task122>(tensor122, pindex);
    task121->add_dep(task122);
    task122->add_dep(task37);
    residualq->add_task(task122);

    if (use_dag_cse) {
      task122->add_dep(task70);
    } else {
      auto tensor123 = vector<shared_ptr<Tensor>>{I125, t2};
      auto task123 = make_shared<Task123>(tensor123, pindex);
      task122->add_dep(task123);
      task123->add_dep(task37);
      residualq->add_task(task123);
    }
  }

  vector<IndexRange> I130_index = {active_, virt_, closed_, active_};
  auto I130 = use_dag_cse ? I67 : make_shared<Tensor>(I130_index);
  auto tensor124 = vector<shared_ptr<Tensor>>{I120, get_small_gamma(34, [this] { return Gamma34_(); }), I130};
  auto task124 = make_shared<Task124>(tensor124, pindex);
  task118->add_dep(task124);
  task124->add_dep(task37);
  residualq->add_task(task124);

  if (use_dag_cse) {
    task124->add_dep(task85);
  } else {
    auto tensor125 = vector<shared_ptr<Tensor>>{I130, t2};
    auto task125 = make_shared<Task125>(tensor125, pindex);
    task124->add_dep(task125);
    task125->add_dep(task37);
    residualq->add_task(task125);
  }

  vector<IndexRange> I132_index = {virt_, closed_, active_, active_};
  auto I132 = make_shared<Tensor>(I132_index);
  shared_ptr<Task> task126;
  if (use_dag_fock) {
    task126 = make_shared<dagopt::DiagonalFockScaleTask<0,1,1,2,1,2,3,0,0>>(I120, I132, diag_fock, pindex, 1.0);
  } else {
    auto tensor126 = vector<shared_ptr<Tensor>>{I120, f1_, I132};
    task126 = make_shared<Task126>(tensor126, pindex);
  }
  task118->add_dep(task126);
  task126->add_dep(task37);
  residualq->add_task(task126);

  vector<IndexRange> I133_index = {active_, virt_, closed_, active_};
  auto I133 = make_shared<Tensor>(I133_index);
  auto tensor127 = vector<shared_ptr<Tensor>>{I132, get_small_gamma(35, [this] { return Gamma35_(); }), I133};
  auto task127 = make_shared<Task127>(tensor127, pindex);
  task126->add_dep(task127);
  task127->add_dep(task37);
  residualq->add_task(task127);

  auto tensor128 = vector<shared_ptr<Tensor>>{I133, t2};
  auto task128 = make_shared<Task128>(tensor128, pindex);
  task127->add_dep(task128);
  task128->add_dep(task37);
  residualq->add_task(task128);

  vector<IndexRange> I135_index = {virt_, closed_, active_, active_};
  auto I135 = make_shared<Tensor>(I135_index);
  shared_ptr<Task> task129;
  if (use_dag_fock) {
    task129 = make_shared<dagopt::DiagonalFockScaleTask<0,1,1,2,1,2,3,0,3>>(I120, I135, diag_fock, pindex, 1.0);
  } else {
    auto tensor129 = vector<shared_ptr<Tensor>>{I120, f1_, I135};
    task129 = make_shared<Task129>(tensor129, pindex);
  }
  task118->add_dep(task129);
  task129->add_dep(task37);
  residualq->add_task(task129);

  vector<IndexRange> I136_index = {active_, virt_, closed_, active_};
  auto I136 = use_dag_cse ? I67 : make_shared<Tensor>(I136_index);
  auto tensor130 = vector<shared_ptr<Tensor>>{I135, get_small_gamma(35, [this] { return Gamma35_(); }), I136};
  auto task130 = make_shared<Task130>(tensor130, pindex);
  task129->add_dep(task130);
  task130->add_dep(task37);
  residualq->add_task(task130);

  if (use_dag_cse) {
    task130->add_dep(task85);
  } else {
    auto tensor131 = vector<shared_ptr<Tensor>>{I136, t2};
    auto task131 = make_shared<Task131>(tensor131, pindex);
    task130->add_dep(task131);
    task131->add_dep(task37);
    residualq->add_task(task131);
  }

  vector<IndexRange> I146_index = {virt_, active_, active_, active_};
  auto I146 = make_shared<Tensor>(I146_index);
  auto tensor132 = vector<shared_ptr<Tensor>>{I120, f1_, I146};
  auto task132 = make_shared<Task132>(tensor132, pindex);
  task118->add_dep(task132);
  task132->add_dep(task37);
  residualq->add_task(task132);

  auto task133 = make_residual_gamma_task<Task133>(cache, I146, [this] { return Gamma51_(); }, t2, pindex,
      {133, 2, pack_residual_gamma<0,2,3,1,4,5>, pack_residual_rhs<0,2,3,1>, -1.0});
  task132->add_dep(task133);
  task133->add_dep(task37);
  residualq->add_task(task133);

  vector<IndexRange> I149_index = {closed_, virt_};
  auto I149 = make_shared<Tensor>(I149_index);
  auto tensor134 = vector<shared_ptr<Tensor>>{I120, get_small_gamma(38, [this] { return Gamma38_(); }), I149};
  auto task134 = make_shared<Task134>(tensor134, pindex);
  task118->add_dep(task134);
  task134->add_dep(task37);
  residualq->add_task(task134);

  if (use_dag_cse) {
    auto task135 = make_shared<dagopt::ScaledTensorCopyTask>(I149, I109, -2.0);
    task134->add_dep(task135);
    task135->add_dep(task110);
    task135->add_dep(task37);
    residualq->add_task(task135);
  } else {
    vector<IndexRange> I150_index = {closed_, virt_, closed_, virt_};
    auto I150 = make_shared<Tensor>(I150_index);
    auto tensor135 = vector<shared_ptr<Tensor>>{I149, f1_, I150};
    auto task135 = make_shared<Task135>(tensor135, pindex);
    task134->add_dep(task135);
    task135->add_dep(task37);
    residualq->add_task(task135);

    auto tensor136 = vector<shared_ptr<Tensor>>{I150, t2};
    auto task136 = make_shared<Task136>(tensor136, pindex);
    task135->add_dep(task136);
    task136->add_dep(task37);
    residualq->add_task(task136);
  }

  vector<IndexRange> I155_index = {active_, closed_, virt_, active_};
  auto I155 = make_shared<Tensor>(I155_index);
  auto tensor137 = vector<shared_ptr<Tensor>>{I120, get_small_gamma(35, [this] { return Gamma35_(); }), I155};
  auto task137 = make_shared<Task137>(tensor137, pindex);
  task118->add_dep(task137);
  task137->add_dep(task37);
  residualq->add_task(task137);

  auto tensor138 = vector<shared_ptr<Tensor>>{I155, t2};
  auto task138 = make_shared<Task138>(tensor138, pindex, this->e0_);
  task137->add_dep(task138);
  task138->add_dep(task37);
  residualq->add_task(task138);

  if (use_fused_kernels) {
    auto task139 = make_shared<dagopt::FusedI155Task>(I155, f1_, t2, pindex);
    task137->add_dep(task139);
    task139->add_dep(task37);
    residualq->add_task(task139);
  } else {
    vector<IndexRange> I156_index = {active_, virt_, closed_, virt_};
    auto I156 = make_shared<Tensor>(I156_index);
    auto tensor139 = vector<shared_ptr<Tensor>>{I155, f1_, I156};
    auto task139 = make_shared<Task139>(tensor139, pindex);
    task137->add_dep(task139);
    task139->add_dep(task37);
    residualq->add_task(task139);

    auto tensor140 = vector<shared_ptr<Tensor>>{I156, t2};
    auto task140 = make_shared<Task140>(tensor140, pindex);
    task139->add_dep(task140);
    task140->add_dep(task37);
    residualq->add_task(task140);
  }

  vector<IndexRange> I160_index = {virt_, active_, active_, active_};
  auto I160 = make_shared<Tensor>(I160_index);
  auto tensor141 = vector<shared_ptr<Tensor>>{r, I160};
  auto task141 = make_shared<Task141>(tensor141, pindex);
  task141->add_dep(task37);
  residualq->add_task(task141);

  vector<IndexRange> I161_index = {active_, virt_, active_, active_};
  auto I161 = make_shared<Tensor>(I161_index);
  auto task142 = make_residual_gamma_task<Task142>(cache, I160, [this] { return Gamma56_(); }, I161, pindex,
      {142, 2, pack_residual_gamma<0,2,3,1,4,5>, pack_residual_rhs<0,3,2,1>, 1.0});
  task141->add_dep(task142);
  task142->add_dep(task37);
  residualq->add_task(task142);

  auto tensor143 = vector<shared_ptr<Tensor>>{I161, f1_, t2};
  auto task143 = make_shared<Task143>(tensor143, pindex);
  task142->add_dep(task143);
  task143->add_dep(task37);
  residualq->add_task(task143);

  vector<IndexRange> I164_index = {virt_, active_, active_, active_};
  auto I164 = make_shared<Tensor>(I164_index);
  auto task144 = make_residual_gamma_task<Task144>(cache, I160, [this] { return Gamma57_(); }, I164, pindex,
      {144, 2, pack_residual_gamma<0,1,2,3,4,5>, pack_residual_rhs<1,2,3,0>, 1.0});
  task141->add_dep(task144);
  task144->add_dep(task37);
  residualq->add_task(task144);

  auto tensor145 = vector<shared_ptr<Tensor>>{I164, f1_, t2};
  auto task145 = make_shared<Task145>(tensor145, pindex);
  task144->add_dep(task145);
  task145->add_dep(task37);
  residualq->add_task(task145);

  auto task146 = make_residual_gamma_task<Task146>(cache, I160, [this] { return Gamma58_(); }, t2, pindex,
      {146, 2, pack_residual_gamma<0,2,3,1,4,5>, pack_residual_rhs<0,2,3,1>, 1.0});
  task141->add_dep(task146);
  task146->add_dep(task37);
  residualq->add_task(task146);

  vector<IndexRange> I169_index = {virt_, active_, active_, active_};
  auto I169 = make_shared<Tensor>(I169_index);
  shared_ptr<Task> task147;
  if (use_dag_fock) {
    task147 = make_shared<dagopt::DiagonalFockScaleTask<2,1,1,1,0,1,2,3,0>>(I160, I169, diag_fock, pindex, 1.0);
  } else {
    auto tensor147 = vector<shared_ptr<Tensor>>{I160, f1_, I169};
    task147 = make_shared<Task147>(tensor147, pindex);
  }
  task141->add_dep(task147);
  task147->add_dep(task37);
  residualq->add_task(task147);

  auto task148 = make_residual_gamma_task<Task148>(cache, I169, [this] { return Gamma59_(); }, t2, pindex,
      {148, 2, pack_residual_gamma<0,2,3,1,4,5>, pack_residual_rhs<0,2,3,1>, 1.0});
  task147->add_dep(task148);
  task148->add_dep(task37);
  residualq->add_task(task148);

  vector<IndexRange> I172_index = {active_, virt_};
  auto I172 = make_shared<Tensor>(I172_index);
  auto tensor149 = vector<shared_ptr<Tensor>>{I160, get_small_gamma(60, [this] { return Gamma60_(); }), I172};
  auto task149 = make_shared<Task149>(tensor149, pindex);
  task141->add_dep(task149);
  task149->add_dep(task37);
  residualq->add_task(task149);

  vector<IndexRange> I173_index = {active_, virt_, closed_, virt_};
  shared_ptr<Tensor> I173;
  shared_ptr<Task> task151;
  if (use_fused_kernels) {
    auto task150 = make_shared<dagopt::FusedI172Task>(I172, f1_, t2, pindex);
    task149->add_dep(task150);
    task150->add_dep(task37);
    residualq->add_task(task150);
  } else {
    I173 = make_shared<Tensor>(I173_index);
    auto tensor150 = vector<shared_ptr<Tensor>>{I172, f1_, I173};
    auto task150 = make_shared<Task150>(tensor150, pindex);
    task149->add_dep(task150);
    task150->add_dep(task37);
    residualq->add_task(task150);

    auto tensor151 = vector<shared_ptr<Tensor>>{I173, t2};
    task151 = make_shared<Task151>(tensor151, pindex);
    task150->add_dep(task151);
    task151->add_dep(task37);
    residualq->add_task(task151);
  }

  vector<IndexRange> I178_index = {active_, virt_, active_, active_};
  auto I178 = make_shared<Tensor>(I178_index);
  auto task152 = make_residual_gamma_task<Task152>(cache, I160, [this] { return Gamma59_(); }, I178, pindex,
      {148, 2, pack_residual_gamma<0,2,3,1,4,5>, pack_residual_rhs<0,2,3,1>, 1.0});
  task141->add_dep(task152);
  task152->add_dep(task37);
  residualq->add_task(task152);

  auto tensor153 = vector<shared_ptr<Tensor>>{I178, t2};
  auto task153 = make_shared<Task153>(tensor153, pindex, this->e0_);
  task152->add_dep(task153);
  task153->add_dep(task37);
  residualq->add_task(task153);

  auto tensor154 = vector<shared_ptr<Tensor>>{I178, f1_, t2};
  auto task154 = make_shared<Task154>(tensor154, pindex);
  task152->add_dep(task154);
  task154->add_dep(task37);
  residualq->add_task(task154);

  if (use_fused_kernels) {
    vector<IndexRange> I181_index = {virt_, active_};
    auto I181 = make_shared<Tensor>(I181_index);
    auto tensor157 = vector<shared_ptr<Tensor>>{I181, get_small_gamma(16, [this] { return Gamma16_(); }), f1_};
    auto task157 = make_shared<Task157>(tensor157, pindex);
    task157->add_dep(task37);
    residualq->add_task(task157);

    vector<IndexRange> I187_index = {virt_, closed_};
    auto I187 = make_shared<Tensor>(I187_index);
    auto tensor161 = vector<shared_ptr<Tensor>>{I187, get_small_gamma(38, [this] { return Gamma38_(); }), I133};
    auto task161 = make_shared<Task161>(tensor161, pindex);
    task161->add_dep(task128);
    task161->add_dep(task37);
    residualq->add_task(task161);

    vector<IndexRange> I199_index = {closed_, active_};
    auto I199 = make_shared<Tensor>(I199_index);
    auto tensor167 = vector<shared_ptr<Tensor>>{I199, get_small_gamma(38, [this] { return Gamma38_(); }), f1_};
    auto task167 = make_shared<Task167>(tensor167, pindex);
    task167->add_dep(task37);
    residualq->add_task(task167);

    auto task155_fused = make_shared<dagopt::FusedAibjSectorTask>(r, f1_, t2, I181, I187, I199, pindex);
    task155_fused->add_dep(task157);
    task155_fused->add_dep(task161);
    task155_fused->add_dep(task167);
    task155_fused->add_dep(task37);
    residualq->add_task(task155_fused);
  } else {
    vector<IndexRange> I180_index = {virt_, closed_, virt_, closed_};
    auto I180 = make_shared<Tensor>(I180_index);
    auto tensor155 = vector<shared_ptr<Tensor>>{r, I180};
    auto task155 = make_shared<Task155>(tensor155, pindex);
    task155->add_dep(task37);
    residualq->add_task(task155);

    vector<IndexRange> I181_index = {virt_, active_};
    auto I181 = make_shared<Tensor>(I181_index);
    auto tensor156 = vector<shared_ptr<Tensor>>{I180, t2, I181};
    auto task156 = make_shared<Task156>(tensor156, pindex);
    task155->add_dep(task156);
    task156->add_dep(task37);
    residualq->add_task(task156);

    auto tensor157 = vector<shared_ptr<Tensor>>{I181, get_small_gamma(16, [this] { return Gamma16_(); }), f1_};
    auto task157 = make_shared<Task157>(tensor157, pindex);
    task156->add_dep(task157);
    task157->add_dep(task37);
    residualq->add_task(task157);

    vector<IndexRange> I184_index = {virt_, active_};
    auto I184 = make_shared<Tensor>(I184_index);
    auto tensor158 = vector<shared_ptr<Tensor>>{I180, t2, I184};
    auto task158 = make_shared<Task158>(tensor158, pindex);
    task155->add_dep(task158);
    task158->add_dep(task37);
    residualq->add_task(task158);

    auto tensor159 = vector<shared_ptr<Tensor>>{I184, get_small_gamma(16, [this] { return Gamma16_(); }), f1_};
    auto task159 = make_shared<Task159>(tensor159, pindex);
    task158->add_dep(task159);
    task159->add_dep(task37);
    residualq->add_task(task159);

    vector<IndexRange> I187_index = {virt_, closed_};
    auto I187 = make_shared<Tensor>(I187_index);
    auto tensor160 = vector<shared_ptr<Tensor>>{I180, f1_, I187};
    auto task160 = make_shared<Task160>(tensor160, pindex);
    task155->add_dep(task160);
    task160->add_dep(task37);
    residualq->add_task(task160);

    vector<IndexRange> I188_index = {active_, virt_, closed_, active_};
    auto I188 = use_dag_cse ? I133 : make_shared<Tensor>(I188_index);
    auto tensor161 = vector<shared_ptr<Tensor>>{I187, get_small_gamma(38, [this] { return Gamma38_(); }), I188};
    auto task161 = make_shared<Task161>(tensor161, pindex);
    task160->add_dep(task161);
    task161->add_dep(task37);
    residualq->add_task(task161);

    if (use_dag_cse) {
      task161->add_dep(task128);
    } else {
      auto tensor162 = vector<shared_ptr<Tensor>>{I188, t2};
      auto task162 = make_shared<Task162>(tensor162, pindex);
      task161->add_dep(task162);
      task162->add_dep(task37);
      residualq->add_task(task162);
    }

    vector<IndexRange> I190_index = {virt_, closed_};
    auto I190 = make_shared<Tensor>(I190_index);
    auto tensor163 = vector<shared_ptr<Tensor>>{I180, f1_, I190};
    auto task163 = make_shared<Task163>(tensor163, pindex);
    task155->add_dep(task163);
    task163->add_dep(task37);
    residualq->add_task(task163);

    vector<IndexRange> I191_index = {active_, virt_, closed_, active_};
    auto I191 = make_shared<Tensor>(I191_index);
    auto tensor164 = vector<shared_ptr<Tensor>>{I190, get_small_gamma(38, [this] { return Gamma38_(); }), I191};
    auto task164 = make_shared<Task164>(tensor164, pindex);
    task163->add_dep(task164);
    task164->add_dep(task37);
    residualq->add_task(task164);

    auto tensor165 = vector<shared_ptr<Tensor>>{I191, t2};
    auto task165 = make_shared<Task165>(tensor165, pindex);
    task164->add_dep(task165);
    task165->add_dep(task37);
    residualq->add_task(task165);

    vector<IndexRange> I199_index = {closed_, active_};
    auto I199 = make_shared<Tensor>(I199_index);
    auto tensor166 = vector<shared_ptr<Tensor>>{I180, t2, I199};
    auto task166 = make_shared<Task166>(tensor166, pindex);
    task155->add_dep(task166);
    task166->add_dep(task37);
    residualq->add_task(task166);

    auto tensor167 = vector<shared_ptr<Tensor>>{I199, get_small_gamma(38, [this] { return Gamma38_(); }), f1_};
    auto task167 = make_shared<Task167>(tensor167, pindex);
    task166->add_dep(task167);
    task167->add_dep(task37);
    residualq->add_task(task167);

    vector<IndexRange> I202_index = {closed_, active_};
    auto I202 = make_shared<Tensor>(I202_index);
    auto tensor168 = vector<shared_ptr<Tensor>>{I180, t2, I202};
    auto task168 = make_shared<Task168>(tensor168, pindex);
    task155->add_dep(task168);
    task168->add_dep(task37);
    residualq->add_task(task168);

    auto tensor169 = vector<shared_ptr<Tensor>>{I202, get_small_gamma(38, [this] { return Gamma38_(); }), f1_};
    auto task169 = make_shared<Task169>(tensor169, pindex);
    task168->add_dep(task169);
    task169->add_dep(task37);
    residualq->add_task(task169);

  }

  vector<IndexRange> I251_index = {virt_, virt_, active_, active_};
  auto I251 = make_shared<Tensor>(I251_index);
  shared_ptr<Task> task197;
  if (use_fused_kernels) {
    task197 = make_shared<dagopt::FusedI251Task>(I251, get_small_gamma(60, [this] { return Gamma60_(); }), t2, pindex);
  } else {
    auto tensor197 = vector<shared_ptr<Tensor>>{I251, get_small_gamma(60, [this] { return Gamma60_(); }), t2};
    task197 = make_shared<Task197>(tensor197, pindex);
  }
  task197->add_dep(task37);
  residualq->add_task(task197);

  if (use_fused_kernels) {
    vector<IndexRange> I205_index = {virt_, closed_, active_, active_};
    auto I205 = make_shared<Tensor>(I205_index);
    auto tensor172 = vector<shared_ptr<Tensor>>{I205, get_small_gamma(35, [this] { return Gamma35_(); }), I67};
    auto task172 = make_shared<Task172>(tensor172, pindex);
    task172->add_dep(task85);
    task172->add_dep(task37);
    residualq->add_task(task172);

    vector<IndexRange> I208_index = {virt_, closed_, active_, active_};
    auto I208 = make_shared<Tensor>(I208_index);
    auto tensor175 = vector<shared_ptr<Tensor>>{I208, get_small_gamma(32, [this] { return Gamma32_(); }), t2};
    auto task175 = make_shared<Task175>(tensor175, pindex);
    task175->add_dep(task37);
    residualq->add_task(task175);

    auto tensor176 = vector<shared_ptr<Tensor>>{I208, get_small_gamma(35, [this] { return Gamma35_(); }), t2};
    auto task176 = make_shared<Task176>(tensor176, pindex);
    task176->add_dep(task37);
    residualq->add_task(task176);

    vector<IndexRange> I217_index = {virt_, active_};
    auto I217 = make_shared<Tensor>(I217_index);
    auto tensor178 = vector<shared_ptr<Tensor>>{I217, get_small_gamma(60, [this] { return Gamma60_(); }), t2};
    auto task178 = make_shared<Task178>(tensor178, pindex);
    task178->add_dep(task37);
    residualq->add_task(task178);

    vector<IndexRange> I223_index = {closed_, active_};
    auto I223 = make_shared<Tensor>(I223_index);
    auto tensor182 = vector<shared_ptr<Tensor>>{I223, get_small_gamma(38, [this] { return Gamma38_(); }), f1_};
    auto task182 = make_shared<Task182>(tensor182, pindex);
    task182->add_dep(task37);
    residualq->add_task(task182);

    auto g38 = get_small_gamma(38, [this] { return Gamma38_(); });
    auto g79 = get_small_gamma(79, [this] { return Gamma79_(); });
    auto task170_fused = make_shared<dagopt::FusedCaxaSectorTask>(
        r, f1_, t2, I205, I208, I217, I223, I251, g38, g79, diag_fock, pindex, this->e0_);
    task170_fused->add_dep(task172);
    task170_fused->add_dep(task175);
    task170_fused->add_dep(task176);
    task170_fused->add_dep(task178);
    task170_fused->add_dep(task182);
    task170_fused->add_dep(task197);
    task170_fused->add_dep(task37);
    residualq->add_task(task170_fused);
  } else {
    vector<IndexRange> I204_index = {virt_, closed_, active_, virt_};
    auto I204 = make_shared<Tensor>(I204_index);
    auto tensor170 = vector<shared_ptr<Tensor>>{r, I204};
    auto task170 = make_shared<Task170>(tensor170, pindex);
    task170->add_dep(task37);
    residualq->add_task(task170);

    vector<IndexRange> I205_index = {virt_, closed_, active_, active_};
    auto I205 = make_shared<Tensor>(I205_index);
    auto tensor171 = vector<shared_ptr<Tensor>>{I204, f1_, I205};
    auto task171 = make_shared<Task171>(tensor171, pindex);
    task170->add_dep(task171);
    task171->add_dep(task37);
    residualq->add_task(task171);

    vector<IndexRange> I206_index = {active_, virt_, closed_, active_};
    auto I206 = use_dag_cse ? I67 : make_shared<Tensor>(I206_index);
    auto tensor172 = vector<shared_ptr<Tensor>>{I205, get_small_gamma(35, [this] { return Gamma35_(); }), I206};
    auto task172 = make_shared<Task172>(tensor172, pindex);
    task171->add_dep(task172);
    task172->add_dep(task37);
    residualq->add_task(task172);

    if (use_dag_cse) {
      task172->add_dep(task85);
    } else {
      auto tensor173 = vector<shared_ptr<Tensor>>{I206, t2};
      auto task173 = make_shared<Task173>(tensor173, pindex);
      task172->add_dep(task173);
      task173->add_dep(task37);
      residualq->add_task(task173);
    }

    vector<IndexRange> I208_index = {virt_, closed_, active_, active_};
    auto I208 = make_shared<Tensor>(I208_index);
    auto tensor174 = vector<shared_ptr<Tensor>>{I204, f1_, I208};
    auto task174 = make_shared<Task174>(tensor174, pindex);
    task170->add_dep(task174);
    task174->add_dep(task37);
    residualq->add_task(task174);

    auto tensor175 = vector<shared_ptr<Tensor>>{I208, get_small_gamma(32, [this] { return Gamma32_(); }), t2};
    auto task175 = make_shared<Task175>(tensor175, pindex);
    task174->add_dep(task175);
    task175->add_dep(task37);
    residualq->add_task(task175);

    auto tensor176 = vector<shared_ptr<Tensor>>{I208, get_small_gamma(35, [this] { return Gamma35_(); }), t2};
    auto task176 = make_shared<Task176>(tensor176, pindex);
    task174->add_dep(task176);
    task176->add_dep(task37);
    residualq->add_task(task176);

    vector<IndexRange> I217_index = {virt_, active_};
    auto I217 = make_shared<Tensor>(I217_index);
    auto tensor177 = vector<shared_ptr<Tensor>>{I204, f1_, I217};
    auto task177 = make_shared<Task177>(tensor177, pindex);
    task170->add_dep(task177);
    task177->add_dep(task37);
    residualq->add_task(task177);

    auto tensor178 = vector<shared_ptr<Tensor>>{I217, get_small_gamma(60, [this] { return Gamma60_(); }), t2};
    auto task178 = make_shared<Task178>(tensor178, pindex);
    task177->add_dep(task178);
    task178->add_dep(task37);
    residualq->add_task(task178);

    vector<IndexRange> I220_index = {virt_, active_};
    auto I220 = make_shared<Tensor>(I220_index);
    auto tensor179 = vector<shared_ptr<Tensor>>{I204, f1_, I220};
    auto task179 = make_shared<Task179>(tensor179, pindex);
    task170->add_dep(task179);
    task179->add_dep(task37);
    residualq->add_task(task179);

    auto tensor180 = vector<shared_ptr<Tensor>>{I220, get_small_gamma(60, [this] { return Gamma60_(); }), t2};
    auto task180 = make_shared<Task180>(tensor180, pindex);
    task179->add_dep(task180);
    task180->add_dep(task37);
    residualq->add_task(task180);

    vector<IndexRange> I223_index = {closed_, active_};
    auto I223 = make_shared<Tensor>(I223_index);
    auto tensor181 = vector<shared_ptr<Tensor>>{I204, t2, I223};
    auto task181 = make_shared<Task181>(tensor181, pindex);
    task170->add_dep(task181);
    task181->add_dep(task37);
    residualq->add_task(task181);

    auto tensor182 = vector<shared_ptr<Tensor>>{I223, get_small_gamma(38, [this] { return Gamma38_(); }), f1_};
    auto task182 = make_shared<Task182>(tensor182, pindex);
    task181->add_dep(task182);
    task182->add_dep(task37);
    residualq->add_task(task182);

    vector<IndexRange> I226_index = {closed_, active_};
    auto I226 = make_shared<Tensor>(I226_index);
    auto tensor183 = vector<shared_ptr<Tensor>>{I204, t2, I226};
    auto task183 = make_shared<Task183>(tensor183, pindex);
    task170->add_dep(task183);
    task183->add_dep(task37);
    residualq->add_task(task183);

    auto tensor184 = vector<shared_ptr<Tensor>>{I226, get_small_gamma(38, [this] { return Gamma38_(); }), f1_};
    auto task184 = make_shared<Task184>(tensor184, pindex);
    task183->add_dep(task184);
    task184->add_dep(task37);
    residualq->add_task(task184);

    vector<IndexRange> I229_index = {active_, virt_, closed_, virt_};
    auto I229 = use_dag_cse ? I173 : make_shared<Tensor>(I229_index);
    auto tensor185 = vector<shared_ptr<Tensor>>{I204, get_small_gamma(79, [this] { return Gamma79_(); }), I229};
    auto task185 = make_shared<Task185>(tensor185, pindex);
    task170->add_dep(task185);
    task185->add_dep(task37);
    residualq->add_task(task185);

    if (use_dag_cse) {
      task185->add_dep(task151);
    } else {
      auto tensor186 = vector<shared_ptr<Tensor>>{I229, t2};
      auto task186 = make_shared<Task186>(tensor186, pindex);
      task185->add_dep(task186);
      task186->add_dep(task37);
      residualq->add_task(task186);
    }

    vector<IndexRange> I233_index = {virt_, closed_, virt_, active_};
    auto I233 = make_shared<Tensor>(I233_index);
    shared_ptr<Task> task187;
    if (use_dag_fock) {
      task187 = make_shared<dagopt::DiagonalFockScaleTask<2,0,1,2,0,1,3,2,1>>(I204, I233, diag_fock, pindex, 1.0);
    } else {
      auto tensor187 = vector<shared_ptr<Tensor>>{I204, f1_, I233};
      task187 = make_shared<Task187>(tensor187, pindex);
    }
    task170->add_dep(task187);
    task187->add_dep(task37);
    residualq->add_task(task187);

    vector<IndexRange> I234_index = {active_, virt_, closed_, virt_};
    auto I234 = make_shared<Tensor>(I234_index);
    auto tensor188 = vector<shared_ptr<Tensor>>{I233, get_small_gamma(38, [this] { return Gamma38_(); }), I234};
    auto task188 = make_shared<Task188>(tensor188, pindex);
    task187->add_dep(task188);
    task188->add_dep(task37);
    residualq->add_task(task188);

    auto tensor189 = vector<shared_ptr<Tensor>>{I234, t2};
    auto task189 = make_shared<Task189>(tensor189, pindex);
    task188->add_dep(task189);
    task189->add_dep(task37);
    residualq->add_task(task189);

    vector<IndexRange> I239_index = {virt_, closed_, virt_, active_};
    shared_ptr<Tensor> I239 = use_dag_opt ? nullptr : make_shared<Tensor>(I239_index);
    shared_ptr<Task> task190;
    if (use_dag_opt) {
      task190 = make_shared<dagopt::DiagonalFockScaleTask<2,0,1,2,0,1,3,2,3>>(I204, I233, diag_fock, pindex, -1.0);
      task190->add_dep(task188);
    } else {
      auto tensor190 = vector<shared_ptr<Tensor>>{I204, f1_, I239};
      task190 = make_shared<Task190>(tensor190, pindex);
    }
    task170->add_dep(task190);
    task190->add_dep(task37);
    residualq->add_task(task190);

    vector<IndexRange> I240_index = {active_, virt_, closed_, virt_};
    shared_ptr<Tensor> I240 = use_dag_opt ? nullptr : make_shared<Tensor>(I240_index);
    shared_ptr<Task> task191;
    if (!use_dag_opt) {
      auto tensor191 = vector<shared_ptr<Tensor>>{I239, get_small_gamma(38, [this] { return Gamma38_(); }), I240};
      task191 = make_shared<Task191>(tensor191, pindex);
      task190->add_dep(task191);
      task191->add_dep(task37);
      residualq->add_task(task191);
    }

    shared_ptr<Task> task192;
    if (!use_dag_opt) {
      auto tensor192 = vector<shared_ptr<Tensor>>{I240, t2};
      task192 = make_shared<Task192>(tensor192, pindex);
      task191->add_dep(task192);
      task192->add_dep(task37);
      residualq->add_task(task192);
    }

    vector<IndexRange> I245_index = {virt_, closed_, virt_, active_};
    shared_ptr<Tensor> I245 = use_dag_opt ? nullptr : make_shared<Tensor>(I245_index);
    shared_ptr<Task> task193;
    if (use_dag_opt) {
      task193 = make_shared<dagopt::DiagonalFockScaleTask<2,0,1,2,0,1,3,2,0>>(I204, I233, diag_fock, pindex, -1.0);
      task193->add_dep(task188);
    } else {
      auto tensor193 = vector<shared_ptr<Tensor>>{I204, f1_, I245};
      task193 = make_shared<Task193>(tensor193, pindex);
    }
    task170->add_dep(task193);
    task193->add_dep(task37);
    residualq->add_task(task193);

    vector<IndexRange> I246_index = {active_, virt_, closed_, virt_};
    shared_ptr<Tensor> I246 = use_dag_opt ? nullptr : make_shared<Tensor>(I246_index);
    shared_ptr<Task> task194;
    if (!use_dag_opt) {
      auto tensor194 = vector<shared_ptr<Tensor>>{I245, get_small_gamma(38, [this] { return Gamma38_(); }), I246};
      task194 = make_shared<Task194>(tensor194, pindex);
      task193->add_dep(task194);
      task194->add_dep(task37);
      residualq->add_task(task194);
    }

    shared_ptr<Task> task195;
    if (!use_dag_opt) {
      auto tensor195 = vector<shared_ptr<Tensor>>{I246, t2};
      task195 = make_shared<Task195>(tensor195, pindex);
      task194->add_dep(task195);
      task195->add_dep(task37);
      residualq->add_task(task195);
    }

    auto tensor196 = vector<shared_ptr<Tensor>>{I204, f1_, I251};
    auto task196 = make_shared<Task196>(tensor196, pindex);
    task170->add_dep(task196);
    task196->add_dep(task197);
    task196->add_dep(task37);
    residualq->add_task(task196);

    vector<IndexRange> I283_index = {active_, virt_, closed_, virt_};
    auto I283 = make_shared<Tensor>(I283_index);
    auto tensor198 = vector<shared_ptr<Tensor>>{I204, get_small_gamma(38, [this] { return Gamma38_(); }), I283};
    auto task198 = make_shared<Task198>(tensor198, pindex);
    task170->add_dep(task198);
    task198->add_dep(task37);
    residualq->add_task(task198);

    auto tensor199 = vector<shared_ptr<Tensor>>{I283, t2};
    auto task199 = make_shared<Task199>(tensor199, pindex, this->e0_);
    task198->add_dep(task199);
    task199->add_dep(task37);
    residualq->add_task(task199);

  }

  if (use_fused_kernels) {
    vector<IndexRange> I254_index = {virt_, active_, active_, active_};
    auto I254 = share_residual_products ? I169 : make_shared<Tensor>(I254_index);
    shared_ptr<Task> task202_dep;
    if (share_residual_products) {
      task202_dep = task148;
      static const bool announced = [] {
        std::clog << "CASPT2 residual CSE: FusedArbsSectorTask uses task148, omitted task202" << std::endl;
        return true;
      }();
      (void)announced;
    } else {
      task202_dep = make_residual_gamma_task<Task202>(cache, I254, [this] { return Gamma59_(); }, t2, pindex,
          {148, 2, pack_residual_gamma<0,2,3,1,4,5>, pack_residual_rhs<0,2,3,1>, 1.0});
      task202_dep->add_dep(task37);
      residualq->add_task(task202_dep);
    }
    auto g60 = get_small_gamma(60, [this] { return Gamma60_(); });
    auto g208 = get_shifted_gamma(10208, [this] { return Gamma90_(); }, [this] { return Gamma60_(); }, this->e0_);
    auto task200_fused = make_shared<dagopt::FusedArbsSectorTask>(
        r, f1_, t2, I254, I251, g60, g208, diag_fock, pindex);
    task200_fused->add_dep(task202_dep);
    task200_fused->add_dep(task197);
    task200_fused->add_dep(task37);
    residualq->add_task(task200_fused);
  } else {
    vector<IndexRange> I253_index = {virt_, active_, active_, virt_};
    auto I253 = make_shared<Tensor>(I253_index);
    auto tensor200 = vector<shared_ptr<Tensor>>{r, I253};
    auto task200 = make_shared<Task200>(tensor200, pindex);
    task200->add_dep(task37);
    residualq->add_task(task200);

    vector<IndexRange> I254_index = {virt_, active_, active_, active_};
    auto I254 = share_residual_products ? I169 : make_shared<Tensor>(I254_index);
    auto tensor201 = vector<shared_ptr<Tensor>>{I253, f1_, I254};
    auto task201 = make_shared<Task201>(tensor201, pindex);
    task200->add_dep(task201);
    task201->add_dep(task37);
    residualq->add_task(task201);

    if (share_residual_products) {
      task201->add_dep(task148);
      static const bool announced = [] {
        std::clog << "CASPT2 residual CSE: task201 uses task148, omitted task202" << std::endl;
        return true;
      }();
      (void)announced;
    } else {
      auto task202 = make_residual_gamma_task<Task202>(cache, I254, [this] { return Gamma59_(); }, t2, pindex,
          {148, 2, pack_residual_gamma<0,2,3,1,4,5>, pack_residual_rhs<0,2,3,1>, 1.0});
      task201->add_dep(task202);
      task202->add_dep(task37);
      residualq->add_task(task202);
    }

    vector<IndexRange> I257_index = {active_, virt_, virt_, active_};
    auto I257 = make_shared<Tensor>(I257_index);
    auto tensor203 = vector<shared_ptr<Tensor>>{I253, get_small_gamma(60, [this] { return Gamma60_(); }), I257};
    auto task203 = make_shared<Task203>(tensor203, pindex);
    task200->add_dep(task203);
    task203->add_dep(task37);
    residualq->add_task(task203);

    auto tensor204 = vector<shared_ptr<Tensor>>{I257, f1_, t2};
    auto task204 = make_shared<Task204>(tensor204, pindex);
    task203->add_dep(task204);
    task204->add_dep(task37);
    residualq->add_task(task204);

    vector<IndexRange> I262_index = {virt_, virt_, active_, active_};
    shared_ptr<Tensor> I262 = use_dag_opt ? nullptr : make_shared<Tensor>(I262_index);
    shared_ptr<Task> task205;
    if (use_dag_opt) {
      task205 = make_shared<dagopt::DiagonalFockScaleTask<2,1,1,2,0,2,3,1,3>>(I253, I251, diag_fock, pindex, -1.0);
      task205->add_dep(task197);
    } else {
      auto tensor205 = vector<shared_ptr<Tensor>>{I253, f1_, I262};
      task205 = make_shared<Task205>(tensor205, pindex);
    }
    task200->add_dep(task205);
    task205->add_dep(task37);
    residualq->add_task(task205);

    shared_ptr<Task> task206;
    if (!use_dag_opt) {
      auto tensor206 = vector<shared_ptr<Tensor>>{I262, get_small_gamma(60, [this] { return Gamma60_(); }), t2};
      task206 = make_shared<Task206>(tensor206, pindex);
      task205->add_dep(task206);
      task206->add_dep(task37);
      residualq->add_task(task206);
    }

    vector<IndexRange> I259_index = {virt_, virt_, active_, active_};
    auto I259 = make_shared<Tensor>(I259_index);
    auto tensor207 = vector<shared_ptr<Tensor>>{r, I259};
    auto task207 = make_shared<Task207>(tensor207, pindex);
    task207->add_dep(task37);
    residualq->add_task(task207);

    shared_ptr<Tensor> gamma_for_task208;
    if (factor_residual_gamma())
      gamma_for_task208 = get_shifted_gamma(10208, [this] { return Gamma90_(); }, [this] { return Gamma60_(); }, this->e0_);
    else
      gamma_for_task208 = get_small_gamma(90, [this] { return Gamma90_(); });
    auto tensor208 = vector<shared_ptr<Tensor>>{I259, gamma_for_task208, t2};
    auto task208 = make_shared<Task208>(tensor208, pindex);
    task207->add_dep(task208);
    task208->add_dep(task37);
    residualq->add_task(task208);

    if (!factor_residual_gamma()) {
      auto tensor209 = vector<shared_ptr<Tensor>>{I259, get_small_gamma(60, [this] { return Gamma60_(); }), t2};
      auto task209 = make_shared<Task209>(tensor209, pindex, this->e0_);
      task207->add_dep(task209);
      task209->add_dep(task37);
      residualq->add_task(task209);
    }

  }

  return residualq;
}


#endif
