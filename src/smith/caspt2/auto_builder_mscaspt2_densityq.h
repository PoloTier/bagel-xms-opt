// Automatically generated DAG queue builder for MSCASPT2_densityq.cc
#ifndef BAGEL_SMITH_DENSITYQ_BUILDER_H
#define BAGEL_SMITH_DENSITYQ_BUILDER_H

#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>
#include <src/smith/caspt2/auto_fused_mscaspt2_densityq.h>

#define AUTO_GAMMA_RESOLVE_DensityQ(GID, CALL_MACRO) \
  [&](int auto_gid_) -> std::shared_ptr<bagel::SMITH::Tensor_<double>> { \
    switch (auto_gid_) { \
      case 0: return CALL_MACRO(0); \
      case 1: return CALL_MACRO(1); \
      case 2: return CALL_MACRO(2); \
      case 3: return CALL_MACRO(3); \
      case 4: return CALL_MACRO(4); \
      case 5: return CALL_MACRO(5); \
      case 6: return CALL_MACRO(6); \
      case 7: return CALL_MACRO(7); \
      case 9: return CALL_MACRO(9); \
      case 12: return CALL_MACRO(12); \
      case 14: return CALL_MACRO(14); \
      case 16: return CALL_MACRO(16); \
      case 22: return CALL_MACRO(22); \
      case 28: return CALL_MACRO(28); \
      case 29: return CALL_MACRO(29); \
      case 31: return CALL_MACRO(31); \
      case 32: return CALL_MACRO(32); \
      case 34: return CALL_MACRO(34); \
      case 35: return CALL_MACRO(35); \
      case 37: return CALL_MACRO(37); \
      case 51: return CALL_MACRO(51); \
      case 56: return CALL_MACRO(56); \
      case 57: return CALL_MACRO(57); \
      case 58: return CALL_MACRO(58); \
      case 60: return CALL_MACRO(60); \
      case 62: return CALL_MACRO(62); \
      case 65: return CALL_MACRO(65); \
      case 92: return CALL_MACRO(92); \
      default: return nullptr; \
    } \
  }(GID)

namespace bagel {
namespace SMITH {
namespace MSCASPT2 {

template <class GetGammaFn>
inline std::shared_ptr<Queue> build_auto_DensityQ(
    const bool reset,
    const bool diagonal,
    const double e0,
    const std::shared_ptr<const std::vector<double>>& eig,
    const std::array<std::shared_ptr<const IndexRange>, 3>& pindex,
    const std::map<std::string, std::shared_ptr<Tensor>>& ext_tensors,
    GetGammaFn&& get_gamma,
    const std::shared_ptr<const Tensor>& rdm1 = nullptr,
    const std::shared_ptr<const Tensor>& rdm2 = nullptr,
    const std::shared_ptr<const Tensor>& rdm3 = nullptr,
    const std::shared_ptr<RDM<3>>& weight = nullptr) {
  auto q = std::make_shared<Queue>();
  std::map<std::string, std::shared_ptr<Tensor>> ts = ext_tensors;
  auto get_t = [&](const std::string& nm) -> std::shared_ptr<Tensor> {
    auto it = ts.find(nm);
    return it != ts.end() ? it->second : nullptr;
  };
  ts["Gamma0"] = get_gamma(0);
  ts["Gamma1"] = get_gamma(1);
  ts["Gamma2"] = get_gamma(2);
  ts["Gamma3"] = get_gamma(3);
  ts["Gamma4"] = get_gamma(4);
  ts["Gamma6"] = get_gamma(6);
  ts["Gamma7"] = get_gamma(7);
  ts["Gamma9"] = get_gamma(9);
  ts["Gamma12"] = get_gamma(12);
  ts["Gamma14"] = get_gamma(14);
  ts["Gamma16"] = get_gamma(16);
  ts["Gamma22"] = get_gamma(22);
  ts["Gamma28"] = get_gamma(28);
  ts["Gamma29"] = get_gamma(29);
  ts["Gamma31"] = get_gamma(31);
  ts["Gamma32"] = get_gamma(32);
  ts["Gamma34"] = get_gamma(34);
  ts["Gamma35"] = get_gamma(35);
  ts["Gamma37"] = get_gamma(37);
  ts["Gamma51"] = get_gamma(51);
  ts["Gamma56"] = get_gamma(56);
  ts["Gamma57"] = get_gamma(57);
  ts["Gamma60"] = get_gamma(60);
  ts["Gamma62"] = get_gamma(62);
  ts["Gamma65"] = get_gamma(65);
  ts["Gamma92"] = get_gamma(92);
  ts["I1"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1], *pindex[1], *pindex[1]});
  ts["I10"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[0], *pindex[1], *pindex[1]});
  ts["I103"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1], *pindex[1], *pindex[1]});
  ts["I106"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[2], *pindex[1], *pindex[1]});
  ts["I112"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[1], *pindex[1], *pindex[1]});
  ts["I115"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[2]});
  ts["I127"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[1], *pindex[1], *pindex[1]});
  ts["I13"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[1], *pindex[1], *pindex[1]});
  ts["I130"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0], *pindex[1], *pindex[1]});
  ts["I15"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1]});
  ts["I154"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[1], *pindex[1], *pindex[1]});
  ts["I157"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0]});
  ts["I163"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0], *pindex[1], *pindex[1]});
  ts["I169"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[1], *pindex[1], *pindex[1]});
  ts["I172"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[1], *pindex[1], *pindex[1]});
  ts["I181"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[1]});
  ts["I187"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[1], *pindex[1], *pindex[1]});
  ts["I19"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[1], *pindex[1], *pindex[1]});
  ts["I190"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[2]});
  ts["I193"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[2]});
  ts["I196"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0]});
  ts["I208"] = std::make_shared<Tensor>(std::vector<IndexRange>{});
  ts["I209"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[2], *pindex[0], *pindex[2]});
  ts["I22"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[1]});
  ts["I222"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[0]});
  ts["I228"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0], *pindex[1], *pindex[1]});
  ts["I231"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0], *pindex[1], *pindex[1]});
  ts["I240"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[1]});
  ts["I246"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[1]});
  ts["I252"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1]});
  ts["I258"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0], *pindex[2], *pindex[1]});
  ts["I276"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[2], *pindex[1], *pindex[1]});
  ts["I279"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[1], *pindex[1], *pindex[1]});
  ts["I28"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[1], *pindex[1], *pindex[1]});
  ts["I282"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[2], *pindex[1], *pindex[1]});
  ts["I285"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1], *pindex[1], *pindex[1]});
  ts["I34"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[0], *pindex[1], *pindex[1]});
  ts["I37"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[1]});
  ts["I4"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[0], *pindex[1], *pindex[1]});
  ts["I43"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1]});
  ts["I49"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[2], *pindex[0], *pindex[1]});
  ts["I67"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0], *pindex[1], *pindex[1]});
  ts["I7"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[1], *pindex[1], *pindex[1]});
  ts["I70"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0], *pindex[1], *pindex[1]});
  ts["I79"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[1]});
  ts["I85"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[1], *pindex[1], *pindex[1]});
  ts["I88"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[2], *pindex[1], *pindex[1]});
  ts["I91"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[2], *pindex[1], *pindex[1]});
  ts["I94"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1], *pindex[1], *pindex[1]});
  ts["I97"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[2], *pindex[1], *pindex[1]});
  auto reset_vec = std::vector<std::shared_ptr<Tensor>>{get_t("den2")};
  auto task_reset = std::make_shared<Task28>(reset_vec, reset);
  q->add_task(task_reset);

  std::map<std::string, std::vector<std::shared_ptr<Task>>> prod_tasks;
  auto wire_deps = [&](const std::shared_ptr<Task>& consumer, const std::vector<std::string>& read_names) {
    std::set<const Task*> seen;
    seen.insert(task_reset.get());
    consumer->add_dep(task_reset);
    for (const auto& nm : read_names) {
      auto pit = prod_tasks.find(nm);
      if (pit == prod_tasks.end()) continue;
      for (const auto& pt : pit->second) {
        if (pt && seen.insert(pt.get()).second) consumer->add_dep(pt);
      }
    }
  };

  auto ak_1 = std::make_shared<auto_rt::DensityQ_K1>(
    get_t("I103"),
    get_t("l2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I103"].push_back(ak_1);
  auto ak_2 = std::make_shared<auto_rt::DensityQ_K2>(
    get_t("I106"),
    get_t("Gamma35"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I106"].push_back(ak_2);
  auto ak_3 = std::make_shared<auto_rt::DensityQ_K3>(
    get_t("I10"),
    get_t("Gamma3"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I10"].push_back(ak_3);
  auto ak_4 = std::make_shared<auto_rt::DensityQ_K4>(
    get_t("I112"),
    get_t("Gamma37"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I112"].push_back(ak_4);
  auto ak_5 = std::make_shared<auto_rt::DensityQ_K5>(
    get_t("I115"),
    get_t("Gamma65"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I115"].push_back(ak_5);
  auto ak_6 = std::make_shared<auto_rt::DensityQ_K6>(
    get_t("I127"),
    get_t("Gamma6"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I127"].push_back(ak_6);
  auto ak_7 = std::make_shared<auto_rt::DensityQ_K7>(
    get_t("I130"),
    get_t("Gamma7"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I130"].push_back(ak_7);
  auto ak_8 = std::make_shared<auto_rt::DensityQ_K8>(
    get_t("I13"),
    get_t("Gamma4"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I13"].push_back(ak_8);
  auto ak_9 = std::make_shared<auto_rt::DensityQ_K9>(
    get_t("I154"),
    get_t("Gamma51"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I154"].push_back(ak_9);
  auto ak_10 = std::make_shared<auto_rt::DensityQ_K10>(
    get_t("I157"),
    get_t("Gamma65"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I157"].push_back(ak_10);
  auto ak_11 = std::make_shared<auto_rt::DensityQ_K11>(
    get_t("I163"),
    get_t("Gamma35"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I163"].push_back(ak_11);
  auto ak_12 = std::make_shared<auto_rt::DensityQ_K12>(
    get_t("I169"),
    get_t("Gamma56"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I169"].push_back(ak_12);
  auto ak_13 = std::make_shared<auto_rt::DensityQ_K13>(
    get_t("I172"),
    get_t("Gamma57"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I172"].push_back(ak_13);
  auto ak_14 = std::make_shared<auto_rt::DensityQ_K14>(
    get_t("I181"),
    get_t("Gamma60"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I181"].push_back(ak_14);
  auto ak_15 = std::make_shared<auto_rt::DensityQ_K15>(
    get_t("I187"),
    get_t("Gamma62"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I187"].push_back(ak_15);
  auto ak_16 = std::make_shared<auto_rt::DensityQ_K16>(
    get_t("I190"),
    get_t("l2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I190"].push_back(ak_16);
  auto ak_17 = std::make_shared<auto_rt::DensityQ_K17>(
    get_t("I193"),
    get_t("l2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I193"].push_back(ak_17);
  auto ak_18 = std::make_shared<auto_rt::DensityQ_K18>(
    get_t("I196"),
    get_t("Gamma65"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I196"].push_back(ak_18);
  auto ak_19 = std::make_shared<auto_rt::DensityQ_K19>(
    get_t("I19"),
    get_t("Gamma6"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I19"].push_back(ak_19);
  auto ak_20 = std::make_shared<auto_rt::DensityQ_K20>(
    get_t("I1"),
    get_t("l2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I1"].push_back(ak_20);
  auto ak_21 = std::make_shared<auto_rt::DensityQ_K21>(
    get_t("I209"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I209"].push_back(ak_21);
  auto ak_22 = std::make_shared<auto_rt::DensityQ_K22>(
    get_t("I222"),
    get_t("l2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I222"].push_back(ak_22);
  auto ak_23 = std::make_shared<auto_rt::DensityQ_K23>(
    get_t("I228"),
    get_t("Gamma35"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I228"].push_back(ak_23);
  auto ak_24 = std::make_shared<auto_rt::DensityQ_K24>(
    get_t("I22"),
    get_t("Gamma7"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I22"].push_back(ak_24);
  auto ak_25 = std::make_shared<auto_rt::DensityQ_K25>(
    get_t("I231"),
    get_t("Gamma32"),
    get_t("Gamma35"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I231"].push_back(ak_25);
  auto ak_26 = std::make_shared<auto_rt::DensityQ_K26>(
    get_t("I240"),
    get_t("Gamma60"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I240"].push_back(ak_26);
  auto ak_27 = std::make_shared<auto_rt::DensityQ_K27>(
    get_t("I246"),
    get_t("l2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I246"].push_back(ak_27);
  auto ak_28 = std::make_shared<auto_rt::DensityQ_K28>(
    get_t("I252"),
    get_t("l2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I252"].push_back(ak_28);
  auto ak_29 = std::make_shared<auto_rt::DensityQ_K29>(
    get_t("I258"),
    get_t("Gamma65"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I258"].push_back(ak_29);
  auto ak_30 = std::make_shared<auto_rt::DensityQ_K30>(
    get_t("I276"),
    get_t("Gamma60"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I276"].push_back(ak_30);
  auto ak_31 = std::make_shared<auto_rt::DensityQ_K31>(
    get_t("I279"),
    get_t("Gamma62"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I279"].push_back(ak_31);
  auto ak_32 = std::make_shared<auto_rt::DensityQ_K32>(
    get_t("I282"),
    get_t("Gamma60"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I282"].push_back(ak_32);
  auto ak_33 = std::make_shared<auto_rt::DensityQ_K33>(
    get_t("I285"),
    get_t("l2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I285"].push_back(ak_33);
  auto ak_34 = std::make_shared<auto_rt::DensityQ_K34>(
    get_t("I28"),
    get_t("Gamma9"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I28"].push_back(ak_34);
  auto ak_35 = std::make_shared<auto_rt::DensityQ_K35>(
    get_t("I34"),
    get_t("Gamma3"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I34"].push_back(ak_35);
  auto ak_36 = std::make_shared<auto_rt::DensityQ_K36>(
    get_t("I37"),
    get_t("Gamma12"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I37"].push_back(ak_36);
  auto ak_37 = std::make_shared<auto_rt::DensityQ_K37>(
    get_t("I43"),
    get_t("l2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I43"].push_back(ak_37);
  auto ak_38 = std::make_shared<auto_rt::DensityQ_K38>(
    get_t("I49"),
    get_t("Gamma16"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I49"].push_back(ak_38);
  auto ak_39 = std::make_shared<auto_rt::DensityQ_K39>(
    get_t("I4"),
    get_t("Gamma1"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I4"].push_back(ak_39);
  auto ak_40 = std::make_shared<auto_rt::DensityQ_K40>(
    get_t("I67"),
    get_t("Gamma12"),
    get_t("Gamma22"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I67"].push_back(ak_40);
  auto ak_41 = std::make_shared<auto_rt::DensityQ_K41>(
    get_t("I70"),
    get_t("Gamma12"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I70"].push_back(ak_41);
  auto ak_42 = std::make_shared<auto_rt::DensityQ_K42>(
    get_t("I79"),
    get_t("l2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I79"].push_back(ak_42);
  auto ak_43 = std::make_shared<auto_rt::DensityQ_K43>(
    get_t("I7"),
    get_t("Gamma2"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I7"].push_back(ak_43);
  auto ak_44 = std::make_shared<auto_rt::DensityQ_K44>(
    get_t("I85"),
    get_t("Gamma28"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I85"].push_back(ak_44);
  auto ak_45 = std::make_shared<auto_rt::DensityQ_K45>(
    get_t("I88"),
    get_t("Gamma29"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I88"].push_back(ak_45);
  auto ak_46 = std::make_shared<auto_rt::DensityQ_K46>(
    get_t("I91"),
    get_t("Gamma7"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I91"].push_back(ak_46);
  auto ak_47 = std::make_shared<auto_rt::DensityQ_K47>(
    get_t("I94"),
    get_t("l2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I94"].push_back(ak_47);
  auto ak_48 = std::make_shared<auto_rt::DensityQ_K48>(
    get_t("I97"),
    get_t("Gamma32"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I97"].push_back(ak_48);
  auto ak_49 = std::make_shared<auto_rt::DensityQ_K49>(
    get_t("den2"),
    get_t("I106"),
    get_t("I163"),
    get_t("I187"),
    get_t("I258"),
    get_t("I282"),
    get_t("I49"),
    get_t("I97"),
    get_t("l2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["den2"].push_back(ak_49);
  auto ak_50 = std::make_shared<auto_rt::DensityQ_K50>(
    get_t("den2"),
    get_t("I196"),
    get_t("I240"),
    get_t("I37"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["den2"].push_back(ak_50);
  auto ak_51 = std::make_shared<auto_rt::DensityQ_K51>(
    get_t("den2"),
    get_t("Gamma16"),
    get_t("I127"),
    get_t("I190"),
    get_t("I193"),
    get_t("I228"),
    get_t("I231"),
    get_t("I279"),
    get_t("I34"),
    get_t("I85"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["den2"].push_back(ak_51);
  auto ak_52 = std::make_shared<auto_rt::DensityQ_K52>(
    get_t("den2"),
    get_t("I115"),
    get_t("I157"),
    get_t("I181"),
    get_t("I22"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["den2"].push_back(ak_52);
  auto ak_53 = std::make_shared<auto_rt::DensityQ_K53>(
    get_t("den2"),
    get_t("I106"),
    get_t("I163"),
    get_t("I19"),
    get_t("I258"),
    get_t("I4"),
    get_t("I49"),
    get_t("I97"),
    get_t("l2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["den2"].push_back(ak_53);
  auto ak_54 = std::make_shared<auto_rt::DensityQ_K54>(
    get_t("den2"),
    get_t("Gamma65"),
    get_t("I13"),
    get_t("I130"),
    get_t("I169"),
    get_t("I172"),
    get_t("I246"),
    get_t("I282"),
    get_t("I88"),
    get_t("I91"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["den2"].push_back(ak_54);
  auto ak_55 = std::make_shared<auto_rt::DensityQ_K55>(
    get_t("den2"),
    get_t("Gamma16"),
    get_t("I10"),
    get_t("I106"),
    get_t("I163"),
    get_t("I187"),
    get_t("I19"),
    get_t("I28"),
    get_t("I79"),
    get_t("I97"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["den2"].push_back(ak_55);
  auto ak_56 = std::make_shared<auto_rt::DensityQ_K56>(
    get_t("den2"),
    get_t("Gamma65"),
    get_t("I112"),
    get_t("I154"),
    get_t("I222"),
    get_t("I276"),
    get_t("I67"),
    get_t("I7"),
    get_t("I70"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["den2"].push_back(ak_56);
  auto ak_57 = std::make_shared<auto_rt::DensityQ_K57>(
    get_t("den2"),
    get_t("Gamma0"),
    get_t("Gamma14"),
    get_t("Gamma31"),
    get_t("Gamma34"),
    get_t("Gamma60"),
    get_t("Gamma65"),
    get_t("Gamma92"),
    get_t("I1"),
    get_t("I103"),
    get_t("I15"),
    get_t("I208"),
    get_t("I252"),
    get_t("I285"),
    get_t("I43"),
    get_t("I94"),
    pindex, e0, eig, diagonal);
  prod_tasks["den2"].push_back(ak_57);

  // Preserved direct4 weight / else branch for I15, I16, I175
  if (weight) {
    const std::vector<IndexRange> d4_idx(6, *pindex[1]);
    auto I16_d = std::make_shared<Tensor>(d4_idx);
    auto I175_d = std::make_shared<Tensor>(d4_idx);
    auto t72_w = std::make_shared<Task72>(std::vector<std::shared_ptr<Tensor>>{I16_d, get_t("t2"), get_t("l2")}, pindex);
    auto t74_w = std::make_shared<Task74>(std::vector<std::shared_ptr<Tensor>>{I175_d, get_t("t2"), get_t("l2")}, pindex);
    auto wick = std::make_shared<density_four::ContractDensity>(get_t("I15"), I16_d, I175_d, rdm1, rdm2, rdm3, weight);
    wick->add_dep(t72_w); wick->add_dep(t74_w);
    t72_w->add_dep(task_reset); t74_w->add_dep(task_reset); wick->add_dep(task_reset);
    q->add_task(t72_w); q->add_task(t74_w); q->add_task(wick);
    prod_tasks["I15"].push_back(wick);
  } else {
    const std::vector<IndexRange> d4_idx(6, *pindex[1]);
    auto I16_d = std::make_shared<Tensor>(d4_idx);
    auto I175_d = std::make_shared<Tensor>(d4_idx);
    auto t71 = std::make_shared<Task71>(std::vector<std::shared_ptr<Tensor>>{get_t("I15"), get_gamma(5), I16_d}, pindex);
    auto t72 = std::make_shared<Task72>(std::vector<std::shared_ptr<Tensor>>{I16_d, get_t("t2"), get_t("l2")}, pindex);
    auto t73 = std::make_shared<Task73>(std::vector<std::shared_ptr<Tensor>>{get_t("I15"), get_gamma(58), I175_d}, pindex);
    auto t74 = std::make_shared<Task74>(std::vector<std::shared_ptr<Tensor>>{I175_d, get_t("t2"), get_t("l2")}, pindex);
    t71->add_dep(t72); t73->add_dep(t74);
    t71->add_dep(task_reset); t72->add_dep(task_reset); t73->add_dep(task_reset); t74->add_dep(task_reset);
    q->add_task(t71); q->add_task(t72); q->add_task(t73); q->add_task(t74);
    prod_tasks["I15"].push_back(t71); prod_tasks["I15"].push_back(t73);
  }
  auto sk_203 = std::make_shared<Task203>(std::vector<std::shared_ptr<Tensor>>{get_t("I208"), get_t("t2"), get_t("I209")}, pindex);
  prod_tasks["I208"].push_back(sk_203);

  // Wire exact dataflow dependencies and enqueue all tasks
  wire_deps(ak_1, {"l2", "t2"});
  q->add_task(ak_1);
  wire_deps(ak_2, {"Gamma35", "t2"});
  q->add_task(ak_2);
  wire_deps(ak_3, {"Gamma3", "t2"});
  q->add_task(ak_3);
  wire_deps(ak_4, {"Gamma37", "l2"});
  q->add_task(ak_4);
  wire_deps(ak_5, {"Gamma65", "t2"});
  q->add_task(ak_5);
  wire_deps(ak_6, {"Gamma6", "l2"});
  q->add_task(ak_6);
  wire_deps(ak_7, {"Gamma7", "t2"});
  q->add_task(ak_7);
  wire_deps(ak_8, {"Gamma4", "t2"});
  q->add_task(ak_8);
  wire_deps(ak_9, {"Gamma51", "l2"});
  q->add_task(ak_9);
  wire_deps(ak_10, {"Gamma65", "t2"});
  q->add_task(ak_10);
  wire_deps(ak_11, {"Gamma35", "t2"});
  q->add_task(ak_11);
  wire_deps(ak_12, {"Gamma56", "t2"});
  q->add_task(ak_12);
  wire_deps(ak_13, {"Gamma57", "t2"});
  q->add_task(ak_13);
  wire_deps(ak_14, {"Gamma60", "t2"});
  q->add_task(ak_14);
  wire_deps(ak_15, {"Gamma62", "t2"});
  q->add_task(ak_15);
  wire_deps(ak_16, {"l2", "t2"});
  q->add_task(ak_16);
  wire_deps(ak_17, {"l2", "t2"});
  q->add_task(ak_17);
  wire_deps(ak_18, {"Gamma65", "l2"});
  q->add_task(ak_18);
  wire_deps(ak_19, {"Gamma6", "t2"});
  q->add_task(ak_19);
  wire_deps(ak_20, {"l2", "t2"});
  q->add_task(ak_20);
  wire_deps(ak_21, {"l2"});
  q->add_task(ak_21);
  wire_deps(ak_22, {"l2", "t2"});
  q->add_task(ak_22);
  wire_deps(ak_23, {"Gamma35", "l2"});
  q->add_task(ak_23);
  wire_deps(ak_24, {"Gamma7", "t2"});
  q->add_task(ak_24);
  wire_deps(ak_25, {"Gamma32", "Gamma35", "l2"});
  q->add_task(ak_25);
  wire_deps(ak_26, {"Gamma60", "l2"});
  q->add_task(ak_26);
  wire_deps(ak_27, {"l2", "t2"});
  q->add_task(ak_27);
  wire_deps(ak_28, {"l2", "t2"});
  q->add_task(ak_28);
  wire_deps(ak_29, {"Gamma65", "t2"});
  q->add_task(ak_29);
  wire_deps(ak_30, {"Gamma60", "l2"});
  q->add_task(ak_30);
  wire_deps(ak_31, {"Gamma62", "l2"});
  q->add_task(ak_31);
  wire_deps(ak_32, {"Gamma60", "t2"});
  q->add_task(ak_32);
  wire_deps(ak_33, {"l2", "t2"});
  q->add_task(ak_33);
  wire_deps(ak_34, {"Gamma9", "t2"});
  q->add_task(ak_34);
  wire_deps(ak_35, {"Gamma3", "l2"});
  q->add_task(ak_35);
  wire_deps(ak_36, {"Gamma12", "l2"});
  q->add_task(ak_36);
  wire_deps(ak_37, {"l2", "t2"});
  q->add_task(ak_37);
  wire_deps(ak_38, {"Gamma16", "t2"});
  q->add_task(ak_38);
  wire_deps(ak_39, {"Gamma1", "t2"});
  q->add_task(ak_39);
  wire_deps(ak_40, {"Gamma12", "Gamma22", "l2"});
  q->add_task(ak_40);
  wire_deps(ak_41, {"Gamma12", "l2"});
  q->add_task(ak_41);
  wire_deps(ak_42, {"l2", "t2"});
  q->add_task(ak_42);
  wire_deps(ak_43, {"Gamma2", "l2"});
  q->add_task(ak_43);
  wire_deps(ak_44, {"Gamma28", "l2"});
  q->add_task(ak_44);
  wire_deps(ak_45, {"Gamma29", "t2"});
  q->add_task(ak_45);
  wire_deps(ak_46, {"Gamma7", "t2"});
  q->add_task(ak_46);
  wire_deps(ak_47, {"l2", "t2"});
  q->add_task(ak_47);
  wire_deps(ak_48, {"Gamma32", "t2"});
  q->add_task(ak_48);
  wire_deps(ak_49, {"I106", "I163", "I187", "I258", "I282", "I49", "I97", "l2", "t2"});
  q->add_task(ak_49);
  wire_deps(ak_50, {"I196", "I240", "I37", "t2"});
  q->add_task(ak_50);
  wire_deps(ak_51, {"Gamma16", "I127", "I190", "I193", "I228", "I231", "I279", "I34", "I85", "t2"});
  q->add_task(ak_51);
  wire_deps(ak_52, {"I115", "I157", "I181", "I22", "l2"});
  q->add_task(ak_52);
  wire_deps(ak_53, {"I106", "I163", "I19", "I258", "I4", "I49", "I97", "l2", "t2"});
  q->add_task(ak_53);
  wire_deps(ak_54, {"Gamma65", "I13", "I130", "I169", "I172", "I246", "I282", "I88", "I91", "l2"});
  q->add_task(ak_54);
  wire_deps(ak_55, {"Gamma16", "I10", "I106", "I163", "I187", "I19", "I28", "I79", "I97", "l2"});
  q->add_task(ak_55);
  wire_deps(ak_56, {"Gamma65", "I112", "I154", "I222", "I276", "I67", "I7", "I70", "t2"});
  q->add_task(ak_56);
  wire_deps(ak_57, {"Gamma0", "Gamma14", "Gamma31", "Gamma34", "Gamma60", "Gamma65", "Gamma92", "I1", "I103", "I15", "I208", "I252", "I285", "I43", "I94"});
  q->add_task(ak_57);
  wire_deps(sk_203, {"t2", "I209"});
  q->add_task(sk_203);
  return q;
}

}  // namespace MSCASPT2
}  // namespace SMITH
}  // namespace bagel

#endif  // BAGEL_SMITH_DENSITYQ_BUILDER_H
