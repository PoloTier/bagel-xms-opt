// Automatically generated DAG queue builder for CASA_residualq.cc
#ifndef BAGEL_SMITH_CASARES_BUILDER_H
#define BAGEL_SMITH_CASARES_BUILDER_H

#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>
#include <src/smith/caspt2/auto_fused_casa_residualq.h>

#define AUTO_GAMMA_RESOLVE_CasaRes(GID, CALL_MACRO) \
  [&](int auto_gid_) -> std::shared_ptr<bagel::SMITH::Tensor_<double>> { \
    switch (auto_gid_) { \
      case 0: return CALL_MACRO(0); \
      case 1: return CALL_MACRO(1); \
      case 2: return CALL_MACRO(2); \
      case 3: return CALL_MACRO(3); \
      case 4: return CALL_MACRO(4); \
      case 5: return CALL_MACRO(5); \
      case 7: return CALL_MACRO(7); \
      case 9: return CALL_MACRO(9); \
      case 13: return CALL_MACRO(13); \
      case 15: return CALL_MACRO(15); \
      case 24: return CALL_MACRO(24); \
      case 25: return CALL_MACRO(25); \
      case 26: return CALL_MACRO(26); \
      case 28: return CALL_MACRO(28); \
      case 29: return CALL_MACRO(29); \
      case 33: return CALL_MACRO(33); \
      case 40: return CALL_MACRO(40); \
      case 48: return CALL_MACRO(48); \
      case 49: return CALL_MACRO(49); \
      case 50: return CALL_MACRO(50); \
      case 52: return CALL_MACRO(52); \
      case 92: return CALL_MACRO(92); \
      case 93: return CALL_MACRO(93); \
      case 94: return CALL_MACRO(94); \
      case 95: return CALL_MACRO(95); \
      case 96: return CALL_MACRO(96); \
      case 98: return CALL_MACRO(98); \
      case 100: return CALL_MACRO(100); \
      case 101: return CALL_MACRO(101); \
      case 102: return CALL_MACRO(102); \
      case 104: return CALL_MACRO(104); \
      case 106: return CALL_MACRO(106); \
      case 108: return CALL_MACRO(108); \
      case 110: return CALL_MACRO(110); \
      case 111: return CALL_MACRO(111); \
      case 112: return CALL_MACRO(112); \
      case 113: return CALL_MACRO(113); \
      case 116: return CALL_MACRO(116); \
      case 117: return CALL_MACRO(117); \
      default: return nullptr; \
    } \
  }(GID)

namespace bagel {
namespace SMITH {
namespace CASA {

template <class GetGammaFn>
inline std::shared_ptr<Queue> build_auto_CasaRes(
    const bool reset,
    const bool diagonal,
    const double e0,
    const std::shared_ptr<const std::vector<double>>& eig,
    const std::array<std::shared_ptr<const IndexRange>, 3>& pindex,
    const std::map<std::string, std::shared_ptr<Tensor>>& ext_tensors,
    GetGammaFn&& get_gamma) {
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
  ts["Gamma5"] = get_gamma(5);
  ts["Gamma7"] = get_gamma(7);
  ts["Gamma9"] = get_gamma(9);
  ts["Gamma13"] = get_gamma(13);
  ts["Gamma15"] = get_gamma(15);
  ts["Gamma24"] = get_gamma(24);
  ts["Gamma25"] = get_gamma(25);
  ts["Gamma26"] = get_gamma(26);
  ts["Gamma28"] = get_gamma(28);
  ts["Gamma29"] = get_gamma(29);
  ts["Gamma33"] = get_gamma(33);
  ts["Gamma40"] = get_gamma(40);
  ts["Gamma48"] = get_gamma(48);
  ts["Gamma49"] = get_gamma(49);
  ts["Gamma50"] = get_gamma(50);
  ts["Gamma52"] = get_gamma(52);
  ts["Gamma92"] = get_gamma(92);
  ts["Gamma93"] = get_gamma(93);
  ts["Gamma94"] = get_gamma(94);
  ts["Gamma95"] = get_gamma(95);
  ts["Gamma96"] = get_gamma(96);
  ts["Gamma98"] = get_gamma(98);
  ts["Gamma100"] = get_gamma(100);
  ts["Gamma101"] = get_gamma(101);
  ts["Gamma102"] = get_gamma(102);
  ts["Gamma104"] = get_gamma(104);
  ts["Gamma106"] = get_gamma(106);
  ts["Gamma108"] = get_gamma(108);
  ts["Gamma110"] = get_gamma(110);
  ts["Gamma111"] = get_gamma(111);
  ts["Gamma112"] = get_gamma(112);
  ts["Gamma113"] = get_gamma(113);
  ts["Gamma116"] = get_gamma(116);
  ts["Gamma117"] = get_gamma(117);
  ts["I1"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[0], *pindex[1], *pindex[1]});
  ts["I10"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[1], *pindex[1], *pindex[1]});
  ts["I100"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[1], *pindex[1], *pindex[1]});
  ts["I103"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0], *pindex[1], *pindex[1]});
  ts["I109"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0], *pindex[1], *pindex[1]});
  ts["I115"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0], *pindex[1], *pindex[1]});
  ts["I121"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[1], *pindex[1], *pindex[1]});
  ts["I13"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[1], *pindex[1], *pindex[1]});
  ts["I130"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[0], *pindex[2], *pindex[1]});
  ts["I145"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[2], *pindex[1], *pindex[1]});
  ts["I148"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[1], *pindex[1], *pindex[1]});
  ts["I151"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[2]});
  ts["I157"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[2], *pindex[1], *pindex[1]});
  ts["I16"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[1]});
  ts["I160"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[1], *pindex[1], *pindex[1]});
  ts["I167"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[1]});
  ts["I173"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0]});
  ts["I185"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[1]});
  ts["I195"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0], *pindex[2], *pindex[1]});
  ts["I201"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[1]});
  ts["I207"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[2], *pindex[1], *pindex[1]});
  ts["I210"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[1]});
  ts["I219"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0], *pindex[1], *pindex[1]});
  ts["I22"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[0], *pindex[1], *pindex[1]});
  ts["I228"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0], *pindex[2], *pindex[1]});
  ts["I240"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[2], *pindex[2], *pindex[1]});
  ts["I25"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[1], *pindex[1], *pindex[1]});
  ts["I28"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[2], *pindex[0], *pindex[1]});
  ts["I34"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[2], *pindex[0], *pindex[1]});
  ts["I4"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[1], *pindex[1], *pindex[1]});
  ts["I40"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0], *pindex[1], *pindex[1]});
  ts["I43"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0], *pindex[1], *pindex[1]});
  ts["I52"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[1]});
  ts["I58"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[1]});
  ts["I64"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[0], *pindex[1], *pindex[1]});
  ts["I7"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[0], *pindex[1], *pindex[1]});
  ts["I73"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0], *pindex[1], *pindex[1]});
  ts["I79"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0], *pindex[1], *pindex[1]});
  ts["I82"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[2], *pindex[1], *pindex[1]});
  ts["I85"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[1], *pindex[1], *pindex[1]});
  ts["I88"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[2]});
  ts["I94"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[0], *pindex[2], *pindex[1]});
  ts["I97"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[2], *pindex[0], *pindex[1]});
  auto reset_vec = std::vector<std::shared_ptr<Tensor>>{get_t("r")};
  auto task_reset = std::make_shared<Task40>(reset_vec, reset);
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

  auto ak_1 = std::make_shared<auto_rt::CasaRes_K1>(
    get_t("I100"),
    get_t("Gamma33"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I100"].push_back(ak_1);
  auto ak_2 = std::make_shared<auto_rt::CasaRes_K2>(
    get_t("I103"),
    get_t("Gamma24"),
    get_t("Gamma25"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I103"].push_back(ak_2);
  auto ak_3 = std::make_shared<auto_rt::CasaRes_K3>(
    get_t("I109"),
    get_t("Gamma25"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I109"].push_back(ak_3);
  auto ak_4 = std::make_shared<auto_rt::CasaRes_K4>(
    get_t("I10"),
    get_t("Gamma3"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I10"].push_back(ak_4);
  auto ak_5 = std::make_shared<auto_rt::CasaRes_K5>(
    get_t("I115"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I115"].push_back(ak_5);
  auto ak_6 = std::make_shared<auto_rt::CasaRes_K6>(
    get_t("I121"),
    get_t("Gamma40"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I121"].push_back(ak_6);
  auto ak_7 = std::make_shared<auto_rt::CasaRes_K7>(
    get_t("I130"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I130"].push_back(ak_7);
  auto ak_8 = std::make_shared<auto_rt::CasaRes_K8>(
    get_t("I13"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I13"].push_back(ak_8);
  auto ak_9 = std::make_shared<auto_rt::CasaRes_K9>(
    get_t("I145"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I145"].push_back(ak_9);
  auto ak_10 = std::make_shared<auto_rt::CasaRes_K10>(
    get_t("I148"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I148"].push_back(ak_10);
  auto ak_11 = std::make_shared<auto_rt::CasaRes_K11>(
    get_t("I151"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I151"].push_back(ak_11);
  auto ak_12 = std::make_shared<auto_rt::CasaRes_K12>(
    get_t("I157"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I157"].push_back(ak_12);
  auto ak_13 = std::make_shared<auto_rt::CasaRes_K13>(
    get_t("I160"),
    get_t("Gamma52"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I160"].push_back(ak_13);
  auto ak_14 = std::make_shared<auto_rt::CasaRes_K14>(
    get_t("I167"),
    get_t("Gamma29"),
    get_t("f1_"),
    pindex, e0, eig, diagonal);
  prod_tasks["I167"].push_back(ak_14);
  auto ak_15 = std::make_shared<auto_rt::CasaRes_K15>(
    get_t("I16"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I16"].push_back(ak_15);
  auto ak_16 = std::make_shared<auto_rt::CasaRes_K16>(
    get_t("I173"),
    get_t("Gamma29"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I173"].push_back(ak_16);
  auto ak_17 = std::make_shared<auto_rt::CasaRes_K17>(
    get_t("I185"),
    get_t("Gamma9"),
    get_t("f1_"),
    pindex, e0, eig, diagonal);
  prod_tasks["I185"].push_back(ak_17);
  auto ak_18 = std::make_shared<auto_rt::CasaRes_K18>(
    get_t("I195"),
    get_t("Gamma29"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I195"].push_back(ak_18);
  auto ak_19 = std::make_shared<auto_rt::CasaRes_K19>(
    get_t("I1"),
    get_t("Gamma0"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I1"].push_back(ak_19);
  auto ak_20 = std::make_shared<auto_rt::CasaRes_K20>(
    get_t("I201"),
    get_t("Gamma29"),
    get_t("f1_"),
    pindex, e0, eig, diagonal);
  prod_tasks["I201"].push_back(ak_20);
  auto ak_21 = std::make_shared<auto_rt::CasaRes_K21>(
    get_t("I207"),
    get_t("Gamma50"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I207"].push_back(ak_21);
  auto ak_22 = std::make_shared<auto_rt::CasaRes_K22>(
    get_t("I210"),
    get_t("Gamma50"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I210"].push_back(ak_22);
  auto ak_23 = std::make_shared<auto_rt::CasaRes_K23>(
    get_t("I219"),
    get_t("Gamma24"),
    get_t("Gamma25"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I219"].push_back(ak_23);
  auto ak_24 = std::make_shared<auto_rt::CasaRes_K24>(
    get_t("I228"),
    get_t("Gamma29"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I228"].push_back(ak_24);
  auto ak_25 = std::make_shared<auto_rt::CasaRes_K25>(
    get_t("I22"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I22"].push_back(ak_25);
  auto ak_26 = std::make_shared<auto_rt::CasaRes_K26>(
    get_t("I240"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I240"].push_back(ak_26);
  auto ak_27 = std::make_shared<auto_rt::CasaRes_K27>(
    get_t("I25"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I25"].push_back(ak_27);
  auto ak_28 = std::make_shared<auto_rt::CasaRes_K28>(
    get_t("I28"),
    get_t("Gamma9"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I28"].push_back(ak_28);
  auto ak_29 = std::make_shared<auto_rt::CasaRes_K29>(
    get_t("I34"),
    get_t("Gamma9"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I34"].push_back(ak_29);
  auto ak_30 = std::make_shared<auto_rt::CasaRes_K30>(
    get_t("I40"),
    get_t("Gamma13"),
    get_t("Gamma15"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I40"].push_back(ak_30);
  auto ak_31 = std::make_shared<auto_rt::CasaRes_K31>(
    get_t("I43"),
    get_t("Gamma15"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I43"].push_back(ak_31);
  auto ak_32 = std::make_shared<auto_rt::CasaRes_K32>(
    get_t("I4"),
    get_t("Gamma1"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I4"].push_back(ak_32);
  auto ak_33 = std::make_shared<auto_rt::CasaRes_K33>(
    get_t("I52"),
    get_t("Gamma15"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I52"].push_back(ak_33);
  auto ak_34 = std::make_shared<auto_rt::CasaRes_K34>(
    get_t("I58"),
    get_t("Gamma9"),
    get_t("f1_"),
    pindex, e0, eig, diagonal);
  prod_tasks["I58"].push_back(ak_34);
  auto ak_35 = std::make_shared<auto_rt::CasaRes_K35>(
    get_t("I64"),
    get_t("Gamma2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I64"].push_back(ak_35);
  auto ak_36 = std::make_shared<auto_rt::CasaRes_K36>(
    get_t("I73"),
    get_t("Gamma24"),
    get_t("Gamma25"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I73"].push_back(ak_36);
  auto ak_37 = std::make_shared<auto_rt::CasaRes_K37>(
    get_t("I79"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I79"].push_back(ak_37);
  auto ak_38 = std::make_shared<auto_rt::CasaRes_K38>(
    get_t("I7"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I7"].push_back(ak_38);
  auto ak_39 = std::make_shared<auto_rt::CasaRes_K39>(
    get_t("I82"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I82"].push_back(ak_39);
  auto ak_40 = std::make_shared<auto_rt::CasaRes_K40>(
    get_t("I85"),
    get_t("Gamma28"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I85"].push_back(ak_40);
  auto ak_41 = std::make_shared<auto_rt::CasaRes_K41>(
    get_t("I88"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I88"].push_back(ak_41);
  auto ak_42 = std::make_shared<auto_rt::CasaRes_K42>(
    get_t("I94"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I94"].push_back(ak_42);
  auto ak_43 = std::make_shared<auto_rt::CasaRes_K43>(
    get_t("I97"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I97"].push_back(ak_43);
  auto ak_44 = std::make_shared<auto_rt::CasaRes_K44>(
    get_t("r"),
    get_t("Gamma102"),
    get_t("Gamma104"),
    get_t("I167"),
    get_t("I173"),
    get_t("I185"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["r"].push_back(ak_44);
  auto ak_45 = std::make_shared<auto_rt::CasaRes_K45>(
    get_t("r"),
    get_t("Gamma106"),
    get_t("Gamma108"),
    get_t("Gamma29"),
    get_t("I109"),
    get_t("I195"),
    get_t("I201"),
    get_t("I207"),
    get_t("I210"),
    get_t("I219"),
    get_t("I228"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["r"].push_back(ak_45);
  auto ak_46 = std::make_shared<auto_rt::CasaRes_K46>(
    get_t("r"),
    get_t("Gamma9"),
    get_t("Gamma96"),
    get_t("Gamma98"),
    get_t("I28"),
    get_t("I34"),
    get_t("I40"),
    get_t("I43"),
    get_t("I52"),
    get_t("I58"),
    get_t("I64"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["r"].push_back(ak_46);
  auto ak_47 = std::make_shared<auto_rt::CasaRes_K47>(
    get_t("r"),
    get_t("Gamma0"),
    get_t("Gamma2"),
    get_t("Gamma92"),
    get_t("Gamma93"),
    get_t("I1"),
    get_t("I4"),
    get_t("I7"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["r"].push_back(ak_47);
  auto ak_48 = std::make_shared<auto_rt::CasaRes_K48>(
    get_t("r"),
    get_t("Gamma112"),
    get_t("Gamma113"),
    get_t("Gamma116"),
    get_t("Gamma117"),
    get_t("Gamma24"),
    get_t("Gamma25"),
    get_t("Gamma26"),
    get_t("Gamma29"),
    get_t("Gamma5"),
    get_t("I100"),
    get_t("I103"),
    get_t("I73"),
    get_t("I79"),
    get_t("I82"),
    get_t("I85"),
    get_t("I88"),
    get_t("I94"),
    get_t("I97"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["r"].push_back(ak_48);
  auto ak_49 = std::make_shared<auto_rt::CasaRes_K49>(
    get_t("r"),
    get_t("Gamma3"),
    get_t("Gamma4"),
    get_t("Gamma5"),
    get_t("Gamma7"),
    get_t("Gamma94"),
    get_t("Gamma95"),
    get_t("I10"),
    get_t("I13"),
    get_t("I16"),
    get_t("I22"),
    get_t("I25"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["r"].push_back(ak_49);
  auto ak_50 = std::make_shared<auto_rt::CasaRes_K50>(
    get_t("r"),
    get_t("Gamma110"),
    get_t("Gamma111"),
    get_t("Gamma50"),
    get_t("I160"),
    get_t("I207"),
    get_t("I240"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["r"].push_back(ak_50);
  auto ak_51 = std::make_shared<auto_rt::CasaRes_K51>(
    get_t("r"),
    get_t("Gamma113"),
    get_t("Gamma117"),
    get_t("Gamma25"),
    get_t("Gamma29"),
    get_t("Gamma5"),
    get_t("I10"),
    get_t("I109"),
    get_t("I115"),
    get_t("I121"),
    get_t("I130"),
    get_t("I88"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["r"].push_back(ak_51);
  auto ak_52 = std::make_shared<auto_rt::CasaRes_K52>(
    get_t("r"),
    get_t("Gamma100"),
    get_t("Gamma101"),
    get_t("Gamma48"),
    get_t("Gamma49"),
    get_t("Gamma50"),
    get_t("Gamma52"),
    get_t("I145"),
    get_t("I148"),
    get_t("I151"),
    get_t("I157"),
    get_t("I160"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["r"].push_back(ak_52);

  // Wire exact dataflow dependencies and enqueue all tasks
  wire_deps(ak_1, {"Gamma33", "t2"});
  q->add_task(ak_1);
  wire_deps(ak_2, {"Gamma24", "Gamma25", "t2"});
  q->add_task(ak_2);
  wire_deps(ak_3, {"Gamma25", "t2"});
  q->add_task(ak_3);
  wire_deps(ak_4, {"Gamma3", "t2"});
  q->add_task(ak_4);
  wire_deps(ak_5, {"f1_", "t2"});
  q->add_task(ak_5);
  wire_deps(ak_6, {"Gamma40", "t2"});
  q->add_task(ak_6);
  wire_deps(ak_7, {"f1_", "t2"});
  q->add_task(ak_7);
  wire_deps(ak_8, {"f1_", "t2"});
  q->add_task(ak_8);
  wire_deps(ak_9, {"f1_", "t2"});
  q->add_task(ak_9);
  wire_deps(ak_10, {"f1_", "t2"});
  q->add_task(ak_10);
  wire_deps(ak_11, {"f1_", "t2"});
  q->add_task(ak_11);
  wire_deps(ak_12, {"f1_", "t2"});
  q->add_task(ak_12);
  wire_deps(ak_13, {"Gamma52", "t2"});
  q->add_task(ak_13);
  wire_deps(ak_14, {"Gamma29", "f1_"});
  q->add_task(ak_14);
  wire_deps(ak_15, {"f1_", "t2"});
  q->add_task(ak_15);
  wire_deps(ak_16, {"Gamma29", "t2"});
  q->add_task(ak_16);
  wire_deps(ak_17, {"Gamma9", "f1_"});
  q->add_task(ak_17);
  wire_deps(ak_18, {"Gamma29", "t2"});
  q->add_task(ak_18);
  wire_deps(ak_19, {"Gamma0", "t2"});
  q->add_task(ak_19);
  wire_deps(ak_20, {"Gamma29", "f1_"});
  q->add_task(ak_20);
  wire_deps(ak_21, {"Gamma50", "t2"});
  q->add_task(ak_21);
  wire_deps(ak_22, {"Gamma50", "t2"});
  q->add_task(ak_22);
  wire_deps(ak_23, {"Gamma24", "Gamma25", "t2"});
  q->add_task(ak_23);
  wire_deps(ak_24, {"Gamma29", "t2"});
  q->add_task(ak_24);
  wire_deps(ak_25, {"f1_", "t2"});
  q->add_task(ak_25);
  wire_deps(ak_26, {"f1_", "t2"});
  q->add_task(ak_26);
  wire_deps(ak_27, {"f1_", "t2"});
  q->add_task(ak_27);
  wire_deps(ak_28, {"Gamma9", "t2"});
  q->add_task(ak_28);
  wire_deps(ak_29, {"Gamma9", "t2"});
  q->add_task(ak_29);
  wire_deps(ak_30, {"Gamma13", "Gamma15", "t2"});
  q->add_task(ak_30);
  wire_deps(ak_31, {"Gamma15", "t2"});
  q->add_task(ak_31);
  wire_deps(ak_32, {"Gamma1", "t2"});
  q->add_task(ak_32);
  wire_deps(ak_33, {"Gamma15", "t2"});
  q->add_task(ak_33);
  wire_deps(ak_34, {"Gamma9", "f1_"});
  q->add_task(ak_34);
  wire_deps(ak_35, {"Gamma2", "t2"});
  q->add_task(ak_35);
  wire_deps(ak_36, {"Gamma24", "Gamma25", "t2"});
  q->add_task(ak_36);
  wire_deps(ak_37, {"f1_", "t2"});
  q->add_task(ak_37);
  wire_deps(ak_38, {"f1_", "t2"});
  q->add_task(ak_38);
  wire_deps(ak_39, {"f1_", "t2"});
  q->add_task(ak_39);
  wire_deps(ak_40, {"Gamma28", "t2"});
  q->add_task(ak_40);
  wire_deps(ak_41, {"f1_", "t2"});
  q->add_task(ak_41);
  wire_deps(ak_42, {"f1_", "t2"});
  q->add_task(ak_42);
  wire_deps(ak_43, {"f1_", "t2"});
  q->add_task(ak_43);
  wire_deps(ak_44, {"Gamma102", "Gamma104", "I167", "I173", "I185", "f1_", "t2"});
  q->add_task(ak_44);
  wire_deps(ak_45, {"Gamma106", "Gamma108", "Gamma29", "I109", "I195", "I201", "I207", "I210", "I219", "I228", "f1_", "t2"});
  q->add_task(ak_45);
  wire_deps(ak_46, {"Gamma9", "Gamma96", "Gamma98", "I28", "I34", "I40", "I43", "I52", "I58", "I64", "f1_", "t2"});
  q->add_task(ak_46);
  wire_deps(ak_47, {"Gamma0", "Gamma2", "Gamma92", "Gamma93", "I1", "I4", "I7", "f1_", "t2"});
  q->add_task(ak_47);
  wire_deps(ak_48, {"Gamma112", "Gamma113", "Gamma116", "Gamma117", "Gamma24", "Gamma25", "Gamma26", "Gamma29", "Gamma5", "I100", "I103", "I73", "I79", "I82", "I85", "I88", "I94", "I97", "f1_", "t2"});
  q->add_task(ak_48);
  wire_deps(ak_49, {"Gamma3", "Gamma4", "Gamma5", "Gamma7", "Gamma94", "Gamma95", "I10", "I13", "I16", "I22", "I25", "t2"});
  q->add_task(ak_49);
  wire_deps(ak_50, {"Gamma110", "Gamma111", "Gamma50", "I160", "I207", "I240", "f1_", "t2"});
  q->add_task(ak_50);
  wire_deps(ak_51, {"Gamma113", "Gamma117", "Gamma25", "Gamma29", "Gamma5", "I10", "I109", "I115", "I121", "I130", "I88", "f1_", "t2"});
  q->add_task(ak_51);
  wire_deps(ak_52, {"Gamma100", "Gamma101", "Gamma48", "Gamma49", "Gamma50", "Gamma52", "I145", "I148", "I151", "I157", "I160", "t2"});
  q->add_task(ak_52);
  return q;
}

}  // namespace CASA
}  // namespace SMITH
}  // namespace bagel

#endif  // BAGEL_SMITH_CASARES_BUILDER_H
