// Automatically generated DAG queue builder for CASPT2_residualq.cc
#ifndef BAGEL_SMITH_CASPT2RES_BUILDER_H
#define BAGEL_SMITH_CASPT2RES_BUILDER_H

#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>
#include <src/smith/caspt2/auto_fused_caspt2_residualq.h>

#define AUTO_GAMMA_RESOLVE_Caspt2Res(GID, CALL_MACRO) \
  [&](int auto_gid_) -> std::shared_ptr<bagel::SMITH::Tensor_<double>> { \
    switch (auto_gid_) { \
      case 0: return CALL_MACRO(0); \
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
      case 38: return CALL_MACRO(38); \
      case 51: return CALL_MACRO(51); \
      case 56: return CALL_MACRO(56); \
      case 57: return CALL_MACRO(57); \
      case 58: return CALL_MACRO(58); \
      case 59: return CALL_MACRO(59); \
      case 60: return CALL_MACRO(60); \
      case 79: return CALL_MACRO(79); \
      case 90: return CALL_MACRO(90); \
      case 92: return CALL_MACRO(92); \
      default: return nullptr; \
    } \
  }(GID)

namespace bagel {
namespace SMITH {
namespace CASPT2 {

template <class GetGammaFn, class GetGammaRawFn, class CachePtr>
inline std::shared_ptr<Queue> build_auto_Caspt2Res(
    const bool reset,
    const bool diagonal,
    const double e0,
    const std::shared_ptr<const std::vector<double>>& eig,
    const std::array<std::shared_ptr<const IndexRange>, 3>& pindex,
    const std::map<std::string, std::shared_ptr<Tensor>>& ext_tensors,
    GetGammaFn&& get_gamma,
    GetGammaRawFn get_gamma_raw,
    CachePtr* cache) {
  auto q = std::make_shared<Queue>();
  std::map<std::string, std::shared_ptr<Tensor>> ts = ext_tensors;
  auto get_t = [&](const std::string& nm) -> std::shared_ptr<Tensor> {
    auto it = ts.find(nm);
    return it != ts.end() ? it->second : nullptr;
  };
  ts["Gamma0"] = get_gamma(0);
  ts["Gamma3"] = get_gamma(3);
  ts["Gamma7"] = get_gamma(7);
  ts["Gamma12"] = get_gamma(12);
  ts["Gamma14"] = get_gamma(14);
  ts["Gamma16"] = get_gamma(16);
  ts["Gamma22"] = get_gamma(22);
  ts["Gamma29"] = get_gamma(29);
  ts["Gamma31"] = get_gamma(31);
  ts["Gamma32"] = get_gamma(32);
  ts["Gamma34"] = get_gamma(34);
  ts["Gamma35"] = get_gamma(35);
  ts["Gamma38"] = get_gamma(38);
  ts["Gamma60"] = get_gamma(60);
  ts["Gamma79"] = get_gamma(79);
  ts["Gamma90"] = get_gamma(90);
  ts["Gamma92"] = get_gamma(92);
  ts["I106"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[1], *pindex[1], *pindex[1]});
  ts["I109"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[2]});
  ts["I11"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[1], *pindex[1], *pindex[1]});
  ts["I115"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[0], *pindex[2], *pindex[1]});
  ts["I118"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[2], *pindex[0], *pindex[1]});
  ts["I12"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[1], *pindex[1], *pindex[1]});
  ts["I121"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[1], *pindex[1], *pindex[1]});
  ts["I124"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0], *pindex[1], *pindex[1]});
  ts["I132"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0], *pindex[1], *pindex[1]});
  ts["I146"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[1], *pindex[1], *pindex[1]});
  ts["I155"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[0], *pindex[2], *pindex[1]});
  ts["I160"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[1], *pindex[1], *pindex[1]});
  ts["I161"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[2], *pindex[1], *pindex[1]});
  ts["I164"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[1], *pindex[1], *pindex[1]});
  ts["I169"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[1], *pindex[1], *pindex[1]});
  ts["I17"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[1], *pindex[1], *pindex[1]});
  ts["I172"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[2]});
  ts["I178"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[2], *pindex[1], *pindex[1]});
  ts["I181"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[1]});
  ts["I187"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0]});
  ts["I199"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[1]});
  ts["I20"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[1]});
  ts["I208"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0], *pindex[1], *pindex[1]});
  ts["I217"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[1]});
  ts["I223"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[1]});
  ts["I233"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0], *pindex[2], *pindex[1]});
  ts["I239"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0], *pindex[2], *pindex[1]});
  ts["I251"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[2], *pindex[1], *pindex[1]});
  ts["I254"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[1], *pindex[1], *pindex[1]});
  ts["I257"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[2], *pindex[2], *pindex[1]});
  ts["I26"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[0], *pindex[1], *pindex[1]});
  ts["I29"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[1], *pindex[1], *pindex[1]});
  ts["I3"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[0], *pindex[1], *pindex[1]});
  ts["I32"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[0], *pindex[1], *pindex[1]});
  ts["I35"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[1]});
  ts["I45"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[2], *pindex[0], *pindex[1]});
  ts["I51"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[2], *pindex[0], *pindex[1]});
  ts["I6"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[1], *pindex[1], *pindex[1]});
  ts["I63"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0], *pindex[1], *pindex[1]});
  ts["I66"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0], *pindex[1], *pindex[1]});
  ts["I75"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[1]});
  ts["I81"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[1], *pindex[1], *pindex[1]});
  ts["I84"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0], *pindex[1], *pindex[1]});
  ts["I87"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[2], *pindex[1], *pindex[1]});
  ts["I9"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[0], *pindex[1], *pindex[1]});
  ts["I92"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0], *pindex[1], *pindex[1]});
  ts["I95"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0], *pindex[1], *pindex[1]});
  auto reset_vec = std::vector<std::shared_ptr<Tensor>>{get_t("r")};
  auto task_reset = std::make_shared<Task37>(reset_vec, reset);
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

  auto ak_1 = std::make_shared<auto_rt::Caspt2Res_K1>(
    get_t("I109"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I109"].push_back(ak_1);
  auto ak_2 = std::make_shared<auto_rt::Caspt2Res_K2>(
    get_t("I115"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I115"].push_back(ak_2);
  auto ak_3 = std::make_shared<auto_rt::Caspt2Res_K3>(
    get_t("I118"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I118"].push_back(ak_3);
  auto ak_4 = std::make_shared<auto_rt::Caspt2Res_K4>(
    get_t("I11"),
    get_t("Gamma7"),
    get_t("I17"),
    get_t("I20"),
    pindex, e0, eig, diagonal);
  prod_tasks["I11"].push_back(ak_4);
  auto ak_5 = std::make_shared<auto_rt::Caspt2Res_K5>(
    get_t("I124"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I124"].push_back(ak_5);
  auto ak_6 = std::make_shared<auto_rt::Caspt2Res_K6>(
    get_t("I12"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I12"].push_back(ak_6);
  auto ak_7 = std::make_shared<auto_rt::Caspt2Res_K7>(
    get_t("I132"),
    get_t("Gamma35"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I132"].push_back(ak_7);
  auto ak_8 = std::make_shared<auto_rt::Caspt2Res_K8>(
    get_t("I155"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I155"].push_back(ak_8);
  auto ak_9 = std::make_shared<auto_rt::Caspt2Res_K9>(
    get_t("I160"),
    get_t("Gamma60"),
    get_t("I169"),
    get_t("I172"),
    pindex, e0, eig, diagonal);
  prod_tasks["I160"].push_back(ak_9);
  auto ak_10 = std::make_shared<auto_rt::Caspt2Res_K10>(
    get_t("I161"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I161"].push_back(ak_10);
  auto ak_11 = std::make_shared<auto_rt::Caspt2Res_K11>(
    get_t("I164"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I164"].push_back(ak_11);
  auto ak_12 = std::make_shared<auto_rt::Caspt2Res_K12>(
    get_t("I172"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I172"].push_back(ak_12);
  auto ak_13 = std::make_shared<auto_rt::Caspt2Res_K13>(
    get_t("I178"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I178"].push_back(ak_13);
  auto ak_14 = std::make_shared<auto_rt::Caspt2Res_K14>(
    get_t("I181"),
    get_t("Gamma16"),
    get_t("f1_"),
    pindex, e0, eig, diagonal);
  prod_tasks["I181"].push_back(ak_14);
  auto ak_15 = std::make_shared<auto_rt::Caspt2Res_K15>(
    get_t("I187"),
    get_t("Gamma38"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I187"].push_back(ak_15);
  auto ak_16 = std::make_shared<auto_rt::Caspt2Res_K16>(
    get_t("I199"),
    get_t("Gamma38"),
    get_t("f1_"),
    pindex, e0, eig, diagonal);
  prod_tasks["I199"].push_back(ak_16);
  auto ak_17 = std::make_shared<auto_rt::Caspt2Res_K17>(
    get_t("I208"),
    get_t("Gamma32"),
    get_t("Gamma35"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I208"].push_back(ak_17);
  auto ak_18 = std::make_shared<auto_rt::Caspt2Res_K18>(
    get_t("I20"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I20"].push_back(ak_18);
  auto ak_19 = std::make_shared<auto_rt::Caspt2Res_K19>(
    get_t("I217"),
    get_t("Gamma60"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I217"].push_back(ak_19);
  auto ak_20 = std::make_shared<auto_rt::Caspt2Res_K20>(
    get_t("I223"),
    get_t("Gamma38"),
    get_t("f1_"),
    pindex, e0, eig, diagonal);
  prod_tasks["I223"].push_back(ak_20);
  auto ak_21 = std::make_shared<auto_rt::Caspt2Res_K21>(
    get_t("I233"),
    get_t("Gamma38"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I233"].push_back(ak_21);
  auto ak_22 = std::make_shared<auto_rt::Caspt2Res_K22>(
    get_t("I239"),
    get_t("Gamma38"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I239"].push_back(ak_22);
  auto ak_23 = std::make_shared<auto_rt::Caspt2Res_K23>(
    get_t("I251"),
    get_t("Gamma60"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I251"].push_back(ak_23);
  auto ak_24 = std::make_shared<auto_rt::Caspt2Res_K24>(
    get_t("I257"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I257"].push_back(ak_24);
  auto ak_25 = std::make_shared<auto_rt::Caspt2Res_K25>(
    get_t("I26"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I26"].push_back(ak_25);
  auto ak_26 = std::make_shared<auto_rt::Caspt2Res_K26>(
    get_t("I29"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I29"].push_back(ak_26);
  auto ak_27 = std::make_shared<auto_rt::Caspt2Res_K27>(
    get_t("I32"),
    get_t("Gamma3"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I32"].push_back(ak_27);
  auto ak_28 = std::make_shared<auto_rt::Caspt2Res_K28>(
    get_t("I35"),
    get_t("Gamma12"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I35"].push_back(ak_28);
  auto ak_29 = std::make_shared<auto_rt::Caspt2Res_K29>(
    get_t("I3"),
    get_t("Gamma92"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I3"].push_back(ak_29);
  auto ak_30 = std::make_shared<auto_rt::Caspt2Res_K30>(
    get_t("I45"),
    get_t("Gamma16"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I45"].push_back(ak_30);
  auto ak_31 = std::make_shared<auto_rt::Caspt2Res_K31>(
    get_t("I51"),
    get_t("Gamma16"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I51"].push_back(ak_31);
  auto ak_32 = std::make_shared<auto_rt::Caspt2Res_K32>(
    get_t("I63"),
    get_t("Gamma12"),
    get_t("Gamma22"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I63"].push_back(ak_32);
  auto ak_33 = std::make_shared<auto_rt::Caspt2Res_K33>(
    get_t("I66"),
    get_t("Gamma12"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I66"].push_back(ak_33);
  auto ak_34 = std::make_shared<auto_rt::Caspt2Res_K34>(
    get_t("I75"),
    get_t("Gamma16"),
    get_t("f1_"),
    pindex, e0, eig, diagonal);
  prod_tasks["I75"].push_back(ak_34);
  auto ak_35 = std::make_shared<auto_rt::Caspt2Res_K35>(
    get_t("I84"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I84"].push_back(ak_35);
  auto ak_36 = std::make_shared<auto_rt::Caspt2Res_K36>(
    get_t("I87"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I87"].push_back(ak_36);
  auto ak_37 = std::make_shared<auto_rt::Caspt2Res_K37>(
    get_t("I92"),
    get_t("Gamma32"),
    get_t("Gamma35"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I92"].push_back(ak_37);
  auto ak_38 = std::make_shared<auto_rt::Caspt2Res_K38>(
    get_t("I95"),
    get_t("Gamma32"),
    get_t("Gamma35"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I95"].push_back(ak_38);
  auto ak_39 = std::make_shared<auto_rt::Caspt2Res_K39>(
    get_t("I9"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I9"].push_back(ak_39);
  auto ak_40 = std::make_shared<auto_rt::Caspt2Res_K40>(
    get_t("r"),
    get_t("I181"),
    get_t("I187"),
    get_t("I199"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["r"].push_back(ak_40);
  auto ak_41 = std::make_shared<auto_rt::Caspt2Res_K41>(
    get_t("r"),
    get_t("Gamma38"),
    get_t("Gamma79"),
    get_t("I132"),
    get_t("I208"),
    get_t("I217"),
    get_t("I223"),
    get_t("I233"),
    get_t("I239"),
    get_t("I251"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["r"].push_back(ak_41);
  auto ak_42 = std::make_shared<auto_rt::Caspt2Res_K42>(
    get_t("r"),
    get_t("Gamma14"),
    get_t("Gamma16"),
    get_t("I32"),
    get_t("I35"),
    get_t("I45"),
    get_t("I51"),
    get_t("I63"),
    get_t("I66"),
    get_t("I75"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["r"].push_back(ak_42);
  auto ak_43 = std::make_shared<auto_rt::Caspt2Res_K43>(
    get_t("r"),
    get_t("Gamma0"),
    get_t("Gamma3"),
    get_t("Gamma92"),
    get_t("I3"),
    get_t("I6"),
    get_t("I9"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["r"].push_back(ak_43);
  auto ak_44 = std::make_shared<auto_rt::Caspt2Res_K44>(
    get_t("r"),
    get_t("Gamma29"),
    get_t("Gamma31"),
    get_t("Gamma32"),
    get_t("Gamma34"),
    get_t("Gamma35"),
    get_t("Gamma38"),
    get_t("Gamma7"),
    get_t("I106"),
    get_t("I109"),
    get_t("I115"),
    get_t("I118"),
    get_t("I81"),
    get_t("I84"),
    get_t("I87"),
    get_t("I92"),
    get_t("I95"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["r"].push_back(ak_44);
  auto ak_45 = std::make_shared<auto_rt::Caspt2Res_K45>(
    get_t("r"),
    get_t("I11"),
    pindex, e0, eig, diagonal);
  prod_tasks["r"].push_back(ak_45);
  auto ak_46 = std::make_shared<auto_rt::Caspt2Res_K46>(
    get_t("r"),
    get_t("Gamma60"),
    get_t("Gamma90"),
    get_t("I251"),
    get_t("I254"),
    get_t("I257"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["r"].push_back(ak_46);
  auto ak_47 = std::make_shared<auto_rt::Caspt2Res_K47>(
    get_t("r"),
    get_t("Gamma34"),
    get_t("Gamma35"),
    get_t("Gamma38"),
    get_t("Gamma7"),
    get_t("I109"),
    get_t("I121"),
    get_t("I124"),
    get_t("I132"),
    get_t("I146"),
    get_t("I155"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["r"].push_back(ak_47);
  auto ak_48 = std::make_shared<auto_rt::Caspt2Res_K48>(
    get_t("r"),
    get_t("I160"),
    pindex, e0, eig, diagonal);
  prod_tasks["r"].push_back(ak_48);
  auto sk_45 = make_residual_gamma_task<Task45>(cache, get_t("I6"), [get_gamma_raw]() { return get_gamma_raw(2); }, get_t("t2"), pindex, {45, 0, pack_residual_gamma<0,1,3,2,4,5>, pack_residual_rhs<0,1,3,2>, 1.0});
  prod_tasks["I6"].push_back(sk_45);
  auto sk_49 = make_residual_gamma_task<Task49>(cache, get_t("I11"), [get_gamma_raw]() { return get_gamma_raw(4); }, get_t("I12"), pindex, {49, 0, pack_residual_gamma<1,2,3,0,4,5>, pack_residual_rhs<1,3,2,0>, 1.0});
  prod_tasks["I11"].push_back(sk_49);
  auto sk_51 = make_residual_gamma_task<Task51>(cache, get_t("I11"), [get_gamma_raw]() { return get_gamma_raw(5); }, get_t("t2"), pindex, {51, 0, pack_residual_gamma<0,1,3,2,4,5>, pack_residual_rhs<0,1,3,2>, 1.0});
  prod_tasks["I11"].push_back(sk_51);
  auto sk_53 = make_residual_gamma_task<Task53>(cache, get_t("I17"), [get_gamma_raw]() { return get_gamma_raw(6); }, get_t("t2"), pindex, {53, 0, pack_residual_gamma<0,1,3,2,4,5>, pack_residual_rhs<0,1,3,2>, -1.0});
  prod_tasks["I17"].push_back(sk_53);
  auto sk_57 = make_residual_gamma_task<Task57>(cache, get_t("I11"), [get_gamma_raw]() { return get_gamma_raw(9); }, get_t("I26"), pindex, {57, 0, pack_residual_gamma<0,1,3,2,4,5>, pack_residual_rhs<0,3,2,1>, 1.0});
  prod_tasks["I11"].push_back(sk_57);
  auto sk_59 = make_residual_gamma_task<Task59>(cache, get_t("I11"), [get_gamma_raw]() { return get_gamma_raw(6); }, get_t("I29"), pindex, {53, 0, pack_residual_gamma<0,1,3,2,4,5>, pack_residual_rhs<1,2,3,0>, 1.0});
  prod_tasks["I11"].push_back(sk_59);
  auto sk_94 = make_residual_gamma_task<Task94>(cache, get_t("I81"), [get_gamma_raw]() { return get_gamma_raw(28); }, get_t("t2"), pindex, {94, 0, pack_residual_gamma<0,1,3,2,4,5>, pack_residual_rhs<0,1,3,2>, -1.0});
  prod_tasks["I81"].push_back(sk_94);
  auto sk_108 = make_residual_gamma_task<Task108>(cache, get_t("I106"), [get_gamma_raw]() { return get_gamma_raw(37); }, get_t("t2"), pindex, {108, 2, pack_residual_gamma<0,2,3,1,4,5>, pack_residual_rhs<0,2,3,1>, 1.0});
  prod_tasks["I106"].push_back(sk_108);
  auto sk_120 = make_residual_gamma_task<Task120>(cache, get_t("I121"), [get_gamma_raw]() { return get_gamma_raw(6); }, get_t("t2"), pindex, {53, 0, pack_residual_gamma<0,1,3,2,4,5>, pack_residual_rhs<0,1,3,2>, 1.0});
  prod_tasks["I121"].push_back(sk_120);
  auto sk_133 = make_residual_gamma_task<Task133>(cache, get_t("I146"), [get_gamma_raw]() { return get_gamma_raw(51); }, get_t("t2"), pindex, {133, 2, pack_residual_gamma<0,2,3,1,4,5>, pack_residual_rhs<0,2,3,1>, -1.0});
  prod_tasks["I146"].push_back(sk_133);
  auto sk_142 = make_residual_gamma_task<Task142>(cache, get_t("I160"), [get_gamma_raw]() { return get_gamma_raw(56); }, get_t("I161"), pindex, {142, 2, pack_residual_gamma<0,2,3,1,4,5>, pack_residual_rhs<0,3,2,1>, 1.0});
  prod_tasks["I160"].push_back(sk_142);
  auto sk_144 = make_residual_gamma_task<Task144>(cache, get_t("I160"), [get_gamma_raw]() { return get_gamma_raw(57); }, get_t("I164"), pindex, {144, 2, pack_residual_gamma<0,1,2,3,4,5>, pack_residual_rhs<1,2,3,0>, 1.0});
  prod_tasks["I160"].push_back(sk_144);
  auto sk_146 = make_residual_gamma_task<Task146>(cache, get_t("I160"), [get_gamma_raw]() { return get_gamma_raw(58); }, get_t("t2"), pindex, {146, 2, pack_residual_gamma<0,2,3,1,4,5>, pack_residual_rhs<0,2,3,1>, 1.0});
  prod_tasks["I160"].push_back(sk_146);
  auto sk_148 = make_residual_gamma_task<Task148>(cache, get_t("I169"), [get_gamma_raw]() { return get_gamma_raw(59); }, get_t("t2"), pindex, {148, 2, pack_residual_gamma<0,2,3,1,4,5>, pack_residual_rhs<0,2,3,1>, 1.0});
  prod_tasks["I169"].push_back(sk_148);
  auto sk_152 = make_residual_gamma_task<Task152>(cache, get_t("I160"), [get_gamma_raw]() { return get_gamma_raw(59); }, get_t("I178"), pindex, {148, 2, pack_residual_gamma<0,2,3,1,4,5>, pack_residual_rhs<0,2,3,1>, 1.0});
  prod_tasks["I160"].push_back(sk_152);
  auto sk_202 = make_residual_gamma_task<Task202>(cache, get_t("I254"), [get_gamma_raw]() { return get_gamma_raw(59); }, get_t("t2"), pindex, {148, 2, pack_residual_gamma<0,2,3,1,4,5>, pack_residual_rhs<0,2,3,1>, 1.0});
  prod_tasks["I254"].push_back(sk_202);

  // Wire exact dataflow dependencies and enqueue all tasks
  wire_deps(ak_1, {"f1_", "t2"});
  q->add_task(ak_1);
  wire_deps(ak_2, {"f1_", "t2"});
  q->add_task(ak_2);
  wire_deps(ak_3, {"f1_", "t2"});
  q->add_task(ak_3);
  wire_deps(ak_4, {"Gamma7", "I17", "I20"});
  q->add_task(ak_4);
  wire_deps(ak_5, {"f1_", "t2"});
  q->add_task(ak_5);
  wire_deps(ak_6, {"f1_", "t2"});
  q->add_task(ak_6);
  wire_deps(ak_7, {"Gamma35", "t2"});
  q->add_task(ak_7);
  wire_deps(ak_8, {"f1_", "t2"});
  q->add_task(ak_8);
  wire_deps(ak_9, {"Gamma60", "I169", "I172"});
  q->add_task(ak_9);
  wire_deps(ak_10, {"f1_", "t2"});
  q->add_task(ak_10);
  wire_deps(ak_11, {"f1_", "t2"});
  q->add_task(ak_11);
  wire_deps(ak_12, {"f1_", "t2"});
  q->add_task(ak_12);
  wire_deps(ak_13, {"f1_", "t2"});
  q->add_task(ak_13);
  wire_deps(ak_14, {"Gamma16", "f1_"});
  q->add_task(ak_14);
  wire_deps(ak_15, {"Gamma38", "t2"});
  q->add_task(ak_15);
  wire_deps(ak_16, {"Gamma38", "f1_"});
  q->add_task(ak_16);
  wire_deps(ak_17, {"Gamma32", "Gamma35", "t2"});
  q->add_task(ak_17);
  wire_deps(ak_18, {"f1_", "t2"});
  q->add_task(ak_18);
  wire_deps(ak_19, {"Gamma60", "t2"});
  q->add_task(ak_19);
  wire_deps(ak_20, {"Gamma38", "f1_"});
  q->add_task(ak_20);
  wire_deps(ak_21, {"Gamma38", "t2"});
  q->add_task(ak_21);
  wire_deps(ak_22, {"Gamma38", "t2"});
  q->add_task(ak_22);
  wire_deps(ak_23, {"Gamma60", "t2"});
  q->add_task(ak_23);
  wire_deps(ak_24, {"f1_", "t2"});
  q->add_task(ak_24);
  wire_deps(ak_25, {"f1_", "t2"});
  q->add_task(ak_25);
  wire_deps(ak_26, {"f1_", "t2"});
  q->add_task(ak_26);
  wire_deps(ak_27, {"Gamma3", "t2"});
  q->add_task(ak_27);
  wire_deps(ak_28, {"Gamma12", "t2"});
  q->add_task(ak_28);
  wire_deps(ak_29, {"Gamma92", "t2"});
  q->add_task(ak_29);
  wire_deps(ak_30, {"Gamma16", "t2"});
  q->add_task(ak_30);
  wire_deps(ak_31, {"Gamma16", "t2"});
  q->add_task(ak_31);
  wire_deps(ak_32, {"Gamma12", "Gamma22", "t2"});
  q->add_task(ak_32);
  wire_deps(ak_33, {"Gamma12", "t2"});
  q->add_task(ak_33);
  wire_deps(ak_34, {"Gamma16", "f1_"});
  q->add_task(ak_34);
  wire_deps(ak_35, {"f1_", "t2"});
  q->add_task(ak_35);
  wire_deps(ak_36, {"f1_", "t2"});
  q->add_task(ak_36);
  wire_deps(ak_37, {"Gamma32", "Gamma35", "t2"});
  q->add_task(ak_37);
  wire_deps(ak_38, {"Gamma32", "Gamma35", "t2"});
  q->add_task(ak_38);
  wire_deps(ak_39, {"f1_", "t2"});
  q->add_task(ak_39);
  wire_deps(ak_40, {"I181", "I187", "I199", "f1_", "t2"});
  q->add_task(ak_40);
  wire_deps(ak_41, {"Gamma38", "Gamma79", "I132", "I208", "I217", "I223", "I233", "I239", "I251", "f1_", "t2"});
  q->add_task(ak_41);
  wire_deps(ak_42, {"Gamma14", "Gamma16", "I32", "I35", "I45", "I51", "I63", "I66", "I75", "f1_", "t2"});
  q->add_task(ak_42);
  wire_deps(ak_43, {"Gamma0", "Gamma3", "Gamma92", "I3", "I6", "I9", "f1_", "t2"});
  q->add_task(ak_43);
  wire_deps(ak_44, {"Gamma29", "Gamma31", "Gamma32", "Gamma34", "Gamma35", "Gamma38", "Gamma7", "I106", "I109", "I115", "I118", "I81", "I84", "I87", "I92", "I95", "f1_", "t2"});
  q->add_task(ak_44);
  wire_deps(ak_45, {"I11"});
  q->add_task(ak_45);
  wire_deps(ak_46, {"Gamma60", "Gamma90", "I251", "I254", "I257", "f1_", "t2"});
  q->add_task(ak_46);
  wire_deps(ak_47, {"Gamma34", "Gamma35", "Gamma38", "Gamma7", "I109", "I121", "I124", "I132", "I146", "I155", "f1_", "t2"});
  q->add_task(ak_47);
  wire_deps(ak_48, {"I160"});
  q->add_task(ak_48);
  wire_deps(sk_45, {"Gamma2", "t2"});
  q->add_task(sk_45);
  wire_deps(sk_49, {"Gamma4", "I12"});
  q->add_task(sk_49);
  wire_deps(sk_51, {"Gamma5", "t2"});
  q->add_task(sk_51);
  wire_deps(sk_53, {"Gamma6", "t2"});
  q->add_task(sk_53);
  wire_deps(sk_57, {"Gamma9", "I26"});
  q->add_task(sk_57);
  wire_deps(sk_59, {"Gamma6", "I29"});
  q->add_task(sk_59);
  wire_deps(sk_94, {"Gamma28", "t2"});
  q->add_task(sk_94);
  wire_deps(sk_108, {"Gamma37", "t2"});
  q->add_task(sk_108);
  wire_deps(sk_120, {"Gamma6", "t2"});
  q->add_task(sk_120);
  wire_deps(sk_133, {"Gamma51", "t2"});
  q->add_task(sk_133);
  wire_deps(sk_142, {"Gamma56", "I161"});
  q->add_task(sk_142);
  wire_deps(sk_144, {"Gamma57", "I164"});
  q->add_task(sk_144);
  wire_deps(sk_146, {"Gamma58", "t2"});
  q->add_task(sk_146);
  wire_deps(sk_148, {"Gamma59", "t2"});
  q->add_task(sk_148);
  wire_deps(sk_152, {"Gamma59", "I178"});
  q->add_task(sk_152);
  wire_deps(sk_202, {"Gamma59", "t2"});
  q->add_task(sk_202);
  return q;
}

}  // namespace CASPT2
}  // namespace SMITH
}  // namespace bagel

#endif  // BAGEL_SMITH_CASPT2RES_BUILDER_H
