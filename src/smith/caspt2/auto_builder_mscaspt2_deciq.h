// Automatically generated DAG queue builder for MSCASPT2_deciq.cc
#ifndef BAGEL_SMITH_DECIQ_BUILDER_H
#define BAGEL_SMITH_DECIQ_BUILDER_H

#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>
#include <src/smith/caspt2/auto_fused_mscaspt2_deciq.h>

#define AUTO_GAMMA_RESOLVE_DeciQ(GID, CALL_MACRO) \
  [&](int auto_gid_) -> std::shared_ptr<bagel::SMITH::Tensor_<double>> { \
    switch (auto_gid_) { \
      default: return nullptr; \
    } \
  }(GID)

namespace bagel {
namespace SMITH {
namespace MSCASPT2 {

template <class GetGammaFn>
inline std::shared_ptr<Queue> build_auto_DeciQ(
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
  ts["I325"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1], *pindex[1], *pindex[1]});
  ts["I328"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1], *pindex[1], *pindex[1]});
  ts["I332"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1], *pindex[1], *pindex[1], *pindex[1], *pindex[1]});
  ts["I333"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1], *pindex[0], *pindex[1]});
  ts["I336"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1], *pindex[1], *pindex[1]});
  ts["I337"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[0], *pindex[1], *pindex[1]});
  ts["I340"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1], *pindex[1], *pindex[1], *pindex[1], *pindex[1]});
  ts["I341"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[1], *pindex[1], *pindex[1]});
  ts["I344"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1], *pindex[1], *pindex[1], *pindex[1], *pindex[1]});
  ts["I347"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1], *pindex[1], *pindex[1], *pindex[1], *pindex[1]});
  ts["I348"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1], *pindex[1], *pindex[0]});
  ts["I351"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1], *pindex[1], *pindex[1]});
  ts["I352"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[1]});
  ts["I359"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1], *pindex[1], *pindex[1], *pindex[1], *pindex[1]});
  ts["I360"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[0], *pindex[1], *pindex[1]});
  ts["I368"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[0], *pindex[0], *pindex[1]});
  ts["I371"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1], *pindex[1], *pindex[1]});
  ts["I372"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[0]});
  ts["I376"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[0]});
  ts["I379"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1]});
  ts["I385"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1]});
  ts["I386"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0], *pindex[1], *pindex[0]});
  ts["I409"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1], *pindex[1], *pindex[1]});
  ts["I414"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[2], *pindex[0], *pindex[1]});
  ts["I418"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[0], *pindex[2], *pindex[1]});
  ts["I426"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[2]});
  ts["I433"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1], *pindex[1], *pindex[1], *pindex[1], *pindex[1]});
  ts["I434"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[0], *pindex[1], *pindex[1]});
  ts["I437"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1], *pindex[1], *pindex[1]});
  ts["I438"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0], *pindex[1], *pindex[1]});
  ts["I442"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[2], *pindex[1], *pindex[1]});
  ts["I445"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1], *pindex[1], *pindex[1]});
  ts["I448"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1], *pindex[1], *pindex[1]});
  ts["I449"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[2], *pindex[1], *pindex[0]});
  ts["I456"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1], *pindex[1], *pindex[1]});
  ts["I459"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1], *pindex[1], *pindex[1]});
  ts["I460"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[1], *pindex[1], *pindex[0]});
  ts["I467"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1], *pindex[1], *pindex[1], *pindex[1], *pindex[1]});
  ts["I468"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[2], *pindex[1], *pindex[1]});
  ts["I471"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1]});
  ts["I472"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[2]});
  ts["I488"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1], *pindex[0], *pindex[1]});
  ts["I492"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0], *pindex[1], *pindex[1]});
  ts["I503"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[2], *pindex[1], *pindex[0]});
  ts["I521"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1], *pindex[1], *pindex[1], *pindex[1], *pindex[1]});
  ts["I522"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1], *pindex[2], *pindex[1]});
  ts["I541"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1], *pindex[1], *pindex[1], *pindex[1], *pindex[1]});
  ts["I542"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[2], *pindex[1], *pindex[1]});
  ts["I545"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1], *pindex[1], *pindex[1], *pindex[1], *pindex[1]});
  ts["I546"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[1], *pindex[1], *pindex[1]});
  ts["I549"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1], *pindex[1], *pindex[1], *pindex[1], *pindex[1]});
  ts["I552"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1], *pindex[1], *pindex[1], *pindex[1], *pindex[1]});
  ts["I553"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1], *pindex[1], *pindex[2]});
  ts["I556"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1], *pindex[1], *pindex[1]});
  ts["I557"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[2]});
  ts["I569"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[1]});
  ts["I573"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[1]});
  ts["I577"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0]});
  ts["I581"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0]});
  ts["I592"] = std::make_shared<Tensor>(std::vector<IndexRange>{});
  if (diagonal) {
    ts["I598"] = std::make_shared<Tensor>(std::vector<IndexRange>{});
  }
  if (diagonal) {
    ts["I599"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[0]});
  }
  if (diagonal) {
    ts["I602"] = std::make_shared<Tensor>(std::vector<IndexRange>{});
  }
  if (diagonal) {
    ts["I603"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[0]});
  }
  if (diagonal) {
    ts["I606"] = std::make_shared<Tensor>(std::vector<IndexRange>{});
  }
  if (diagonal) {
    ts["I607"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[2]});
  }
  if (diagonal) {
    ts["I610"] = std::make_shared<Tensor>(std::vector<IndexRange>{});
  }
  if (diagonal) {
    ts["I611"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[2]});
  }
  ts["I615"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[1]});
  ts["I623"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[0], *pindex[1], *pindex[1]});
  ts["I627"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[0], *pindex[2], *pindex[1], *pindex[1]});
  ts["I639"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[1]});
  ts["I643"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[1]});
  ts["I647"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[0]});
  ts["I654"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1]});
  ts["I661"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[2], *pindex[2], *pindex[0]});
  ts["I685"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[2], *pindex[2], *pindex[1], *pindex[1]});
  ts["I689"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[2], *pindex[1], *pindex[1]});
  ts["I693"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[2], *pindex[2], *pindex[1]});
  ts["I696"] = std::make_shared<Tensor>(std::vector<IndexRange>{*pindex[1], *pindex[1], *pindex[1], *pindex[1]});
  auto reset_vec = std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("den1ci"), get_t("den2ci"), get_t("den3ci"), get_t("den4ci")};
  auto task_reset = std::make_shared<Task282>(reset_vec, reset);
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

  auto ak_1 = std::make_shared<auto_rt::DeciQ_K1>(
    get_t("I325"),
    get_t("l2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I325"].push_back(ak_1);
  auto ak_2 = std::make_shared<auto_rt::DeciQ_K2>(
    get_t("I328"),
    get_t("l2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I328"].push_back(ak_2);
  auto ak_3 = std::make_shared<auto_rt::DeciQ_K3>(
    get_t("I332"),
    get_t("I333"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I332"].push_back(ak_3);
  auto ak_4 = std::make_shared<auto_rt::DeciQ_K4>(
    get_t("I333"),
    get_t("f1_"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I333"].push_back(ak_4);
  auto ak_5 = std::make_shared<auto_rt::DeciQ_K5>(
    get_t("I336"),
    get_t("I337"),
    get_t("I368"),
    get_t("l2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I336"].push_back(ak_5);
  auto ak_6 = std::make_shared<auto_rt::DeciQ_K6>(
    get_t("I337"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I337"].push_back(ak_6);
  auto ak_7 = std::make_shared<auto_rt::DeciQ_K7>(
    get_t("I340"),
    get_t("I341"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I340"].push_back(ak_7);
  auto ak_8 = std::make_shared<auto_rt::DeciQ_K8>(
    get_t("I341"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I341"].push_back(ak_8);
  auto ak_9 = std::make_shared<auto_rt::DeciQ_K9>(
    get_t("I344"),
    get_t("l2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I344"].push_back(ak_9);
  auto ak_10 = std::make_shared<auto_rt::DeciQ_K10>(
    get_t("I347"),
    get_t("I348"),
    get_t("I488"),
    get_t("l2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I347"].push_back(ak_10);
  auto ak_11 = std::make_shared<auto_rt::DeciQ_K11>(
    get_t("I348"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I348"].push_back(ak_11);
  auto ak_12 = std::make_shared<auto_rt::DeciQ_K12>(
    get_t("I351"),
    get_t("I352"),
    get_t("I442"),
    get_t("I492"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I351"].push_back(ak_12);
  auto ak_13 = std::make_shared<auto_rt::DeciQ_K13>(
    get_t("I352"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I352"].push_back(ak_13);
  auto ak_14 = std::make_shared<auto_rt::DeciQ_K14>(
    get_t("I359"),
    get_t("I360"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I359"].push_back(ak_14);
  auto ak_15 = std::make_shared<auto_rt::DeciQ_K15>(
    get_t("I360"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I360"].push_back(ak_15);
  auto ak_16 = std::make_shared<auto_rt::DeciQ_K16>(
    get_t("I368"),
    get_t("f1_"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I368"].push_back(ak_16);
  auto ak_17 = std::make_shared<auto_rt::DeciQ_K17>(
    get_t("I371"),
    get_t("I372"),
    get_t("I376"),
    get_t("I414"),
    get_t("I418"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I371"].push_back(ak_17);
  auto ak_18 = std::make_shared<auto_rt::DeciQ_K18>(
    get_t("I372"),
    get_t("f1_"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I372"].push_back(ak_18);
  auto ak_19 = std::make_shared<auto_rt::DeciQ_K19>(
    get_t("I376"),
    get_t("f1_"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I376"].push_back(ak_19);
  auto ak_20 = std::make_shared<auto_rt::DeciQ_K20>(
    get_t("I379"),
    get_t("l2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I379"].push_back(ak_20);
  auto ak_21 = std::make_shared<auto_rt::DeciQ_K21>(
    get_t("I385"),
    get_t("I386"),
    get_t("I426"),
    get_t("I569"),
    get_t("I573"),
    get_t("f1_"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I385"].push_back(ak_21);
  auto ak_22 = std::make_shared<auto_rt::DeciQ_K22>(
    get_t("I386"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I386"].push_back(ak_22);
  auto ak_23 = std::make_shared<auto_rt::DeciQ_K23>(
    get_t("I409"),
    get_t("I418"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I409"].push_back(ak_23);
  auto ak_24 = std::make_shared<auto_rt::DeciQ_K24>(
    get_t("I414"),
    get_t("f1_"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I414"].push_back(ak_24);
  auto ak_25 = std::make_shared<auto_rt::DeciQ_K25>(
    get_t("I418"),
    get_t("f1_"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I418"].push_back(ak_25);
  auto ak_26 = std::make_shared<auto_rt::DeciQ_K26>(
    get_t("I426"),
    get_t("l2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I426"].push_back(ak_26);
  auto ak_27 = std::make_shared<auto_rt::DeciQ_K27>(
    get_t("I433"),
    get_t("I434"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I433"].push_back(ak_27);
  auto ak_28 = std::make_shared<auto_rt::DeciQ_K28>(
    get_t("I434"),
    get_t("f1_"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I434"].push_back(ak_28);
  auto ak_29 = std::make_shared<auto_rt::DeciQ_K29>(
    get_t("I437"),
    get_t("I438"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I437"].push_back(ak_29);
  auto ak_30 = std::make_shared<auto_rt::DeciQ_K30>(
    get_t("I438"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I438"].push_back(ak_30);
  auto ak_31 = std::make_shared<auto_rt::DeciQ_K31>(
    get_t("I442"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I442"].push_back(ak_31);
  auto ak_32 = std::make_shared<auto_rt::DeciQ_K32>(
    get_t("I445"),
    get_t("l2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I445"].push_back(ak_32);
  auto ak_33 = std::make_shared<auto_rt::DeciQ_K33>(
    get_t("I448"),
    get_t("I449"),
    get_t("I627"),
    get_t("l2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I448"].push_back(ak_33);
  auto ak_34 = std::make_shared<auto_rt::DeciQ_K34>(
    get_t("I449"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I449"].push_back(ak_34);
  auto ak_35 = std::make_shared<auto_rt::DeciQ_K35>(
    get_t("I456"),
    get_t("l2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I456"].push_back(ak_35);
  auto ak_36 = std::make_shared<auto_rt::DeciQ_K36>(
    get_t("I459"),
    get_t("I460"),
    get_t("I503"),
    get_t("I623"),
    get_t("I627"),
    get_t("l2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I459"].push_back(ak_36);
  auto ak_37 = std::make_shared<auto_rt::DeciQ_K37>(
    get_t("I460"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I460"].push_back(ak_37);
  auto ak_38 = std::make_shared<auto_rt::DeciQ_K38>(
    get_t("I467"),
    get_t("I468"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I467"].push_back(ak_38);
  auto ak_39 = std::make_shared<auto_rt::DeciQ_K39>(
    get_t("I468"),
    get_t("f1_"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I468"].push_back(ak_39);
  auto ak_40 = std::make_shared<auto_rt::DeciQ_K40>(
    get_t("I471"),
    get_t("I472"),
    get_t("I577"),
    get_t("I581"),
    get_t("I615"),
    get_t("I647"),
    get_t("I661"),
    get_t("f1_"),
    get_t("l2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I471"].push_back(ak_40);
  auto ak_41 = std::make_shared<auto_rt::DeciQ_K41>(
    get_t("I472"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I472"].push_back(ak_41);
  auto ak_42 = std::make_shared<auto_rt::DeciQ_K42>(
    get_t("I488"),
    get_t("f1_"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I488"].push_back(ak_42);
  auto ak_43 = std::make_shared<auto_rt::DeciQ_K43>(
    get_t("I492"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I492"].push_back(ak_43);
  auto ak_44 = std::make_shared<auto_rt::DeciQ_K44>(
    get_t("I503"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I503"].push_back(ak_44);
  auto ak_45 = std::make_shared<auto_rt::DeciQ_K45>(
    get_t("I521"),
    get_t("I522"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I521"].push_back(ak_45);
  auto ak_46 = std::make_shared<auto_rt::DeciQ_K46>(
    get_t("I522"),
    get_t("f1_"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I522"].push_back(ak_46);
  auto ak_47 = std::make_shared<auto_rt::DeciQ_K47>(
    get_t("I541"),
    get_t("I542"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I541"].push_back(ak_47);
  auto ak_48 = std::make_shared<auto_rt::DeciQ_K48>(
    get_t("I542"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I542"].push_back(ak_48);
  auto ak_49 = std::make_shared<auto_rt::DeciQ_K49>(
    get_t("I545"),
    get_t("I546"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I545"].push_back(ak_49);
  auto ak_50 = std::make_shared<auto_rt::DeciQ_K50>(
    get_t("I546"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I546"].push_back(ak_50);
  auto ak_51 = std::make_shared<auto_rt::DeciQ_K51>(
    get_t("I549"),
    get_t("l2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I549"].push_back(ak_51);
  auto ak_52 = std::make_shared<auto_rt::DeciQ_K52>(
    get_t("I552"),
    get_t("I553"),
    get_t("I689"),
    get_t("l2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I552"].push_back(ak_52);
  auto ak_53 = std::make_shared<auto_rt::DeciQ_K53>(
    get_t("I553"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I553"].push_back(ak_53);
  auto ak_54 = std::make_shared<auto_rt::DeciQ_K54>(
    get_t("I556"),
    get_t("I557"),
    get_t("I639"),
    get_t("I643"),
    get_t("I685"),
    get_t("I693"),
    get_t("l2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I556"].push_back(ak_54);
  auto ak_55 = std::make_shared<auto_rt::DeciQ_K55>(
    get_t("I557"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I557"].push_back(ak_55);
  auto ak_56 = std::make_shared<auto_rt::DeciQ_K56>(
    get_t("I569"),
    get_t("l2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I569"].push_back(ak_56);
  auto ak_57 = std::make_shared<auto_rt::DeciQ_K57>(
    get_t("I573"),
    get_t("l2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I573"].push_back(ak_57);
  auto ak_58 = std::make_shared<auto_rt::DeciQ_K58>(
    get_t("I577"),
    get_t("f1_"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I577"].push_back(ak_58);
  auto ak_59 = std::make_shared<auto_rt::DeciQ_K59>(
    get_t("I581"),
    get_t("f1_"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I581"].push_back(ak_59);
  std::shared_ptr<Task> ak_60;
  if (diagonal) {
ak_60 = std::make_shared<auto_rt::DeciQ_K60>(
      get_t("I599"),
      get_t("l2"),
      get_t("t2"),
      pindex, e0, eig, diagonal);
    prod_tasks["I599"].push_back(ak_60);
  }
  std::shared_ptr<Task> ak_61;
  if (diagonal) {
ak_61 = std::make_shared<auto_rt::DeciQ_K61>(
      get_t("I603"),
      get_t("l2"),
      get_t("t2"),
      pindex, e0, eig, diagonal);
    prod_tasks["I603"].push_back(ak_61);
  }
  std::shared_ptr<Task> ak_62;
  if (diagonal) {
ak_62 = std::make_shared<auto_rt::DeciQ_K62>(
      get_t("I607"),
      get_t("l2"),
      get_t("t2"),
      pindex, e0, eig, diagonal);
    prod_tasks["I607"].push_back(ak_62);
  }
  std::shared_ptr<Task> ak_63;
  if (diagonal) {
ak_63 = std::make_shared<auto_rt::DeciQ_K63>(
      get_t("I611"),
      get_t("l2"),
      get_t("t2"),
      pindex, e0, eig, diagonal);
    prod_tasks["I611"].push_back(ak_63);
  }
  auto ak_64 = std::make_shared<auto_rt::DeciQ_K64>(
    get_t("I615"),
    get_t("l2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I615"].push_back(ak_64);
  auto ak_65 = std::make_shared<auto_rt::DeciQ_K65>(
    get_t("I623"),
    get_t("f1_"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I623"].push_back(ak_65);
  auto ak_66 = std::make_shared<auto_rt::DeciQ_K66>(
    get_t("I627"),
    get_t("f1_"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I627"].push_back(ak_66);
  auto ak_67 = std::make_shared<auto_rt::DeciQ_K67>(
    get_t("I639"),
    get_t("f1_"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I639"].push_back(ak_67);
  auto ak_68 = std::make_shared<auto_rt::DeciQ_K68>(
    get_t("I643"),
    get_t("f1_"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I643"].push_back(ak_68);
  auto ak_69 = std::make_shared<auto_rt::DeciQ_K69>(
    get_t("I647"),
    get_t("l2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I647"].push_back(ak_69);
  auto ak_70 = std::make_shared<auto_rt::DeciQ_K70>(
    get_t("I654"),
    get_t("l2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I654"].push_back(ak_70);
  auto ak_71 = std::make_shared<auto_rt::DeciQ_K71>(
    get_t("I661"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I661"].push_back(ak_71);
  auto ak_72 = std::make_shared<auto_rt::DeciQ_K72>(
    get_t("I685"),
    get_t("f1_"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I685"].push_back(ak_72);
  auto ak_73 = std::make_shared<auto_rt::DeciQ_K73>(
    get_t("I689"),
    get_t("f1_"),
    get_t("l2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I689"].push_back(ak_73);
  auto ak_74 = std::make_shared<auto_rt::DeciQ_K74>(
    get_t("I693"),
    get_t("f1_"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I693"].push_back(ak_74);
  auto ak_75 = std::make_shared<auto_rt::DeciQ_K75>(
    get_t("I696"),
    get_t("l2"),
    get_t("t2"),
    pindex, e0, eig, diagonal);
  prod_tasks["I696"].push_back(ak_75);
  auto sk_284 = std::make_shared<Task284>(std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("den1ci"), get_t("den2ci"), get_t("den3ci"), get_t("den4ci"), get_t("I325"), get_t("f1_")}, pindex);
  prod_tasks["den0ci"].push_back(sk_284);
  auto sk_286 = std::make_shared<Task286>(std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("den1ci"), get_t("den2ci"), get_t("den3ci"), get_t("den4ci"), get_t("I328")}, pindex);
  prod_tasks["den0ci"].push_back(sk_286);
  auto sk_289 = std::make_shared<Task289>(std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("den1ci"), get_t("den2ci"), get_t("den3ci"), get_t("den4ci"), get_t("I332")}, pindex);
  prod_tasks["den0ci"].push_back(sk_289);
  auto sk_292 = std::make_shared<Task292>(std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("den1ci"), get_t("den2ci"), get_t("den3ci"), get_t("den4ci"), get_t("I336")}, pindex);
  prod_tasks["den0ci"].push_back(sk_292);
  auto sk_297 = std::make_shared<Task297>(std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("den1ci"), get_t("den2ci"), get_t("den3ci"), get_t("den4ci"), get_t("I340")}, pindex);
  prod_tasks["den0ci"].push_back(sk_297);
  auto sk_300 = std::make_shared<Task300>(std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("den1ci"), get_t("den2ci"), get_t("den3ci"), get_t("den4ci"), get_t("I344"), get_t("f1_")}, pindex);
  prod_tasks["den0ci"].push_back(sk_300);
  auto sk_302 = std::make_shared<Task302>(std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("den1ci"), get_t("den2ci"), get_t("den3ci"), get_t("den4ci"), get_t("I347")}, pindex);
  prod_tasks["den0ci"].push_back(sk_302);
  auto sk_308 = std::make_shared<Task308>(std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("den1ci"), get_t("den2ci"), get_t("den3ci"), get_t("den4ci"), get_t("I351")}, pindex);
  prod_tasks["den0ci"].push_back(sk_308);
  auto sk_317 = std::make_shared<Task317>(std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("den1ci"), get_t("den2ci"), get_t("den3ci"), get_t("den4ci"), get_t("I359")}, pindex);
  prod_tasks["den0ci"].push_back(sk_317);
  auto sk_320 = std::make_shared<Task320>(std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("den1ci"), get_t("den2ci"), get_t("den3ci"), get_t("den4ci"), get_t("I371")}, pindex);
  prod_tasks["den0ci"].push_back(sk_320);
  auto sk_331 = std::make_shared<Task331>(std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("den1ci"), get_t("den2ci"), get_t("den3ci"), get_t("den4ci"), get_t("I379"), get_t("f1_")}, pindex);
  prod_tasks["den0ci"].push_back(sk_331);
  auto sk_334 = std::make_shared<Task334>(std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("den1ci"), get_t("den2ci"), get_t("den3ci"), get_t("den4ci"), get_t("I385")}, pindex);
  prod_tasks["den0ci"].push_back(sk_334);
  auto sk_349 = std::make_shared<Task349>(std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("den1ci"), get_t("den2ci"), get_t("den3ci"), get_t("den4ci"), get_t("I409")}, pindex);
  prod_tasks["den0ci"].push_back(sk_349);
  auto sk_352 = std::make_shared<Task352>(std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("den1ci"), get_t("den2ci"), get_t("den3ci"), get_t("den4ci"), get_t("I433")}, pindex);
  prod_tasks["den0ci"].push_back(sk_352);
  auto sk_355 = std::make_shared<Task355>(std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("den1ci"), get_t("den2ci"), get_t("den3ci"), get_t("den4ci"), get_t("I437")}, pindex);
  prod_tasks["den0ci"].push_back(sk_355);
  auto sk_358 = std::make_shared<Task358>(std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("den1ci"), get_t("den2ci"), get_t("den3ci"), get_t("den4ci"), get_t("I445"), get_t("f1_")}, pindex);
  prod_tasks["den0ci"].push_back(sk_358);
  auto sk_360 = std::make_shared<Task360>(std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("den1ci"), get_t("den2ci"), get_t("den3ci"), get_t("den4ci"), get_t("I448")}, pindex);
  prod_tasks["den0ci"].push_back(sk_360);
  auto sk_367 = std::make_shared<Task367>(std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("den1ci"), get_t("den2ci"), get_t("den3ci"), get_t("den4ci"), get_t("I456"), get_t("f1_")}, pindex);
  prod_tasks["den0ci"].push_back(sk_367);
  auto sk_371 = std::make_shared<Task371>(std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("den1ci"), get_t("den2ci"), get_t("den3ci"), get_t("den4ci"), get_t("I459")}, pindex);
  prod_tasks["den0ci"].push_back(sk_371);
  auto sk_389 = std::make_shared<Task389>(std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("den1ci"), get_t("den2ci"), get_t("den3ci"), get_t("den4ci"), get_t("I467")}, pindex);
  prod_tasks["den0ci"].push_back(sk_389);
  auto sk_392 = std::make_shared<Task392>(std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("den1ci"), get_t("den2ci"), get_t("den3ci"), get_t("den4ci"), get_t("I471")}, pindex);
  prod_tasks["den0ci"].push_back(sk_392);
  auto sk_420 = std::make_shared<Task420>(std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("den1ci"), get_t("den2ci"), get_t("den3ci"), get_t("den4ci"), get_t("I521")}, pindex);
  prod_tasks["den0ci"].push_back(sk_420);
  auto sk_423 = std::make_shared<Task423>(std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("den1ci"), get_t("den2ci"), get_t("den3ci"), get_t("den4ci"), get_t("I541")}, pindex);
  prod_tasks["den0ci"].push_back(sk_423);
  auto sk_426 = std::make_shared<Task426>(std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("den1ci"), get_t("den2ci"), get_t("den3ci"), get_t("den4ci"), get_t("I545")}, pindex);
  prod_tasks["den0ci"].push_back(sk_426);
  auto sk_429 = std::make_shared<Task429>(std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("den1ci"), get_t("den2ci"), get_t("den3ci"), get_t("den4ci"), get_t("I549"), get_t("f1_")}, pindex);
  prod_tasks["den0ci"].push_back(sk_429);
  auto sk_431 = std::make_shared<Task431>(std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("den1ci"), get_t("den2ci"), get_t("den3ci"), get_t("den4ci"), get_t("I552")}, pindex);
  prod_tasks["den0ci"].push_back(sk_431);
  auto sk_437 = std::make_shared<Task437>(std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("den1ci"), get_t("den2ci"), get_t("den3ci"), get_t("den4ci"), get_t("I556")}, pindex);
  prod_tasks["den0ci"].push_back(sk_437);
  auto sk_450 = std::make_shared<Task450>(std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("den1ci"), get_t("den2ci"), get_t("den3ci"), get_t("den4ci"), get_t("I592"), get_t("f1_")}, pindex);
  prod_tasks["den0ci"].push_back(sk_450);
  auto sk_451 = std::make_shared<Task451>(std::vector<std::shared_ptr<Tensor>>{get_t("I592"), get_t("t2"), get_t("l2")}, pindex);
  prod_tasks["I592"].push_back(sk_451);
  auto sk_452 = std::make_shared<Task452>(std::vector<std::shared_ptr<Tensor>>{get_t("I592"), get_t("t2"), get_t("l2")}, pindex);
  prod_tasks["I592"].push_back(sk_452);
  std::shared_ptr<Task> sk_453;
  if (diagonal) {
  sk_453 = std::make_shared<Task453>(std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("I598")}, pindex);
    prod_tasks["den0ci"].push_back(sk_453);
  }
  std::shared_ptr<Task> sk_454;
  if (diagonal) {
  sk_454 = std::make_shared<Task454>(std::vector<std::shared_ptr<Tensor>>{get_t("I598"), get_t("f1_"), get_t("I599")}, pindex);
    prod_tasks["I598"].push_back(sk_454);
  }
  std::shared_ptr<Task> sk_456;
  if (diagonal) {
  sk_456 = std::make_shared<Task456>(std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("I602")}, pindex);
    prod_tasks["den0ci"].push_back(sk_456);
  }
  std::shared_ptr<Task> sk_457;
  if (diagonal) {
  sk_457 = std::make_shared<Task457>(std::vector<std::shared_ptr<Tensor>>{get_t("I602"), get_t("f1_"), get_t("I603")}, pindex);
    prod_tasks["I602"].push_back(sk_457);
  }
  std::shared_ptr<Task> sk_459;
  if (diagonal) {
  sk_459 = std::make_shared<Task459>(std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("I606")}, pindex);
    prod_tasks["den0ci"].push_back(sk_459);
  }
  std::shared_ptr<Task> sk_460;
  if (diagonal) {
  sk_460 = std::make_shared<Task460>(std::vector<std::shared_ptr<Tensor>>{get_t("I606"), get_t("f1_"), get_t("I607")}, pindex);
    prod_tasks["I606"].push_back(sk_460);
  }
  std::shared_ptr<Task> sk_462;
  if (diagonal) {
  sk_462 = std::make_shared<Task462>(std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("I610")}, pindex);
    prod_tasks["den0ci"].push_back(sk_462);
  }
  std::shared_ptr<Task> sk_463;
  if (diagonal) {
  sk_463 = std::make_shared<Task463>(std::vector<std::shared_ptr<Tensor>>{get_t("I610"), get_t("f1_"), get_t("I611")}, pindex);
    prod_tasks["I610"].push_back(sk_463);
  }
  auto sk_465 = std::make_shared<Task465>(std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("den1ci"), get_t("den2ci"), get_t("den3ci"), get_t("den4ci"), get_t("I654"), get_t("f1_")}, pindex);
  prod_tasks["den0ci"].push_back(sk_465);
  auto sk_468 = std::make_shared<Task468>(std::vector<std::shared_ptr<Tensor>>{get_t("den0ci"), get_t("den1ci"), get_t("den2ci"), get_t("den3ci"), get_t("den4ci"), get_t("I696"), get_t("f1_")}, pindex);
  prod_tasks["den0ci"].push_back(sk_468);

  // Wire exact dataflow dependencies and enqueue all tasks
  wire_deps(ak_1, {"l2", "t2"});
  q->add_task(ak_1);
  wire_deps(ak_2, {"l2", "t2"});
  q->add_task(ak_2);
  wire_deps(ak_3, {"I333", "t2"});
  q->add_task(ak_3);
  wire_deps(ak_4, {"f1_", "l2"});
  q->add_task(ak_4);
  wire_deps(ak_5, {"I337", "I368", "l2", "t2"});
  q->add_task(ak_5);
  wire_deps(ak_6, {"f1_", "t2"});
  q->add_task(ak_6);
  wire_deps(ak_7, {"I341", "l2"});
  q->add_task(ak_7);
  wire_deps(ak_8, {"f1_", "t2"});
  q->add_task(ak_8);
  wire_deps(ak_9, {"l2", "t2"});
  q->add_task(ak_9);
  wire_deps(ak_10, {"I348", "I488", "l2", "t2"});
  q->add_task(ak_10);
  wire_deps(ak_11, {"f1_", "t2"});
  q->add_task(ak_11);
  wire_deps(ak_12, {"I352", "I442", "I492", "l2"});
  q->add_task(ak_12);
  wire_deps(ak_13, {"f1_", "t2"});
  q->add_task(ak_13);
  wire_deps(ak_14, {"I360", "l2"});
  q->add_task(ak_14);
  wire_deps(ak_15, {"f1_", "t2"});
  q->add_task(ak_15);
  wire_deps(ak_16, {"f1_", "l2"});
  q->add_task(ak_16);
  wire_deps(ak_17, {"I372", "I376", "I414", "I418", "t2"});
  q->add_task(ak_17);
  wire_deps(ak_18, {"f1_", "l2"});
  q->add_task(ak_18);
  wire_deps(ak_19, {"f1_", "l2"});
  q->add_task(ak_19);
  wire_deps(ak_20, {"l2", "t2"});
  q->add_task(ak_20);
  wire_deps(ak_21, {"I386", "I426", "I569", "I573", "f1_", "l2"});
  q->add_task(ak_21);
  wire_deps(ak_22, {"t2"});
  q->add_task(ak_22);
  wire_deps(ak_23, {"I418", "t2"});
  q->add_task(ak_23);
  wire_deps(ak_24, {"f1_", "l2"});
  q->add_task(ak_24);
  wire_deps(ak_25, {"f1_", "l2"});
  q->add_task(ak_25);
  wire_deps(ak_26, {"l2", "t2"});
  q->add_task(ak_26);
  wire_deps(ak_27, {"I434", "t2"});
  q->add_task(ak_27);
  wire_deps(ak_28, {"f1_", "l2"});
  q->add_task(ak_28);
  wire_deps(ak_29, {"I438", "l2"});
  q->add_task(ak_29);
  wire_deps(ak_30, {"f1_", "t2"});
  q->add_task(ak_30);
  wire_deps(ak_31, {"f1_", "t2"});
  q->add_task(ak_31);
  wire_deps(ak_32, {"l2", "t2"});
  q->add_task(ak_32);
  wire_deps(ak_33, {"I449", "I627", "l2", "t2"});
  q->add_task(ak_33);
  wire_deps(ak_34, {"f1_", "t2"});
  q->add_task(ak_34);
  wire_deps(ak_35, {"l2", "t2"});
  q->add_task(ak_35);
  wire_deps(ak_36, {"I460", "I503", "I623", "I627", "l2", "t2"});
  q->add_task(ak_36);
  wire_deps(ak_37, {"f1_", "t2"});
  q->add_task(ak_37);
  wire_deps(ak_38, {"I468", "t2"});
  q->add_task(ak_38);
  wire_deps(ak_39, {"f1_", "l2"});
  q->add_task(ak_39);
  wire_deps(ak_40, {"I472", "I577", "I581", "I615", "I647", "I661", "f1_", "l2", "t2"});
  q->add_task(ak_40);
  wire_deps(ak_41, {"f1_", "t2"});
  q->add_task(ak_41);
  wire_deps(ak_42, {"f1_", "l2"});
  q->add_task(ak_42);
  wire_deps(ak_43, {"f1_", "t2"});
  q->add_task(ak_43);
  wire_deps(ak_44, {"f1_", "t2"});
  q->add_task(ak_44);
  wire_deps(ak_45, {"I522", "t2"});
  q->add_task(ak_45);
  wire_deps(ak_46, {"f1_", "l2"});
  q->add_task(ak_46);
  wire_deps(ak_47, {"I542", "l2"});
  q->add_task(ak_47);
  wire_deps(ak_48, {"f1_", "t2"});
  q->add_task(ak_48);
  wire_deps(ak_49, {"I546", "l2"});
  q->add_task(ak_49);
  wire_deps(ak_50, {"f1_", "t2"});
  q->add_task(ak_50);
  wire_deps(ak_51, {"l2", "t2"});
  q->add_task(ak_51);
  wire_deps(ak_52, {"I553", "I689", "l2", "t2"});
  q->add_task(ak_52);
  wire_deps(ak_53, {"f1_", "t2"});
  q->add_task(ak_53);
  wire_deps(ak_54, {"I557", "I639", "I643", "I685", "I693", "l2", "t2"});
  q->add_task(ak_54);
  wire_deps(ak_55, {"f1_", "t2"});
  q->add_task(ak_55);
  wire_deps(ak_56, {"l2", "t2"});
  q->add_task(ak_56);
  wire_deps(ak_57, {"l2", "t2"});
  q->add_task(ak_57);
  wire_deps(ak_58, {"f1_", "l2"});
  q->add_task(ak_58);
  wire_deps(ak_59, {"f1_", "l2"});
  q->add_task(ak_59);
  if (ak_60) { wire_deps(ak_60, {"l2", "t2"}); q->add_task(ak_60); }
  if (ak_61) { wire_deps(ak_61, {"l2", "t2"}); q->add_task(ak_61); }
  if (ak_62) { wire_deps(ak_62, {"l2", "t2"}); q->add_task(ak_62); }
  if (ak_63) { wire_deps(ak_63, {"l2", "t2"}); q->add_task(ak_63); }
  wire_deps(ak_64, {"l2", "t2"});
  q->add_task(ak_64);
  wire_deps(ak_65, {"f1_", "l2"});
  q->add_task(ak_65);
  wire_deps(ak_66, {"f1_", "l2"});
  q->add_task(ak_66);
  wire_deps(ak_67, {"f1_", "l2"});
  q->add_task(ak_67);
  wire_deps(ak_68, {"f1_", "l2"});
  q->add_task(ak_68);
  wire_deps(ak_69, {"l2", "t2"});
  q->add_task(ak_69);
  wire_deps(ak_70, {"l2", "t2"});
  q->add_task(ak_70);
  wire_deps(ak_71, {"t2"});
  q->add_task(ak_71);
  wire_deps(ak_72, {"f1_", "l2"});
  q->add_task(ak_72);
  wire_deps(ak_73, {"f1_", "l2"});
  q->add_task(ak_73);
  wire_deps(ak_74, {"f1_", "t2"});
  q->add_task(ak_74);
  wire_deps(ak_75, {"l2", "t2"});
  q->add_task(ak_75);
  wire_deps(sk_284, {"den1ci", "den2ci", "den3ci", "den4ci", "I325", "f1_"});
  q->add_task(sk_284);
  wire_deps(sk_286, {"den1ci", "den2ci", "den3ci", "den4ci", "I328"});
  q->add_task(sk_286);
  wire_deps(sk_289, {"den1ci", "den2ci", "den3ci", "den4ci", "I332"});
  q->add_task(sk_289);
  wire_deps(sk_292, {"den1ci", "den2ci", "den3ci", "den4ci", "I336"});
  q->add_task(sk_292);
  wire_deps(sk_297, {"den1ci", "den2ci", "den3ci", "den4ci", "I340"});
  q->add_task(sk_297);
  wire_deps(sk_300, {"den1ci", "den2ci", "den3ci", "den4ci", "I344", "f1_"});
  q->add_task(sk_300);
  wire_deps(sk_302, {"den1ci", "den2ci", "den3ci", "den4ci", "I347"});
  q->add_task(sk_302);
  wire_deps(sk_308, {"den1ci", "den2ci", "den3ci", "den4ci", "I351"});
  q->add_task(sk_308);
  wire_deps(sk_317, {"den1ci", "den2ci", "den3ci", "den4ci", "I359"});
  q->add_task(sk_317);
  wire_deps(sk_320, {"den1ci", "den2ci", "den3ci", "den4ci", "I371"});
  q->add_task(sk_320);
  wire_deps(sk_331, {"den1ci", "den2ci", "den3ci", "den4ci", "I379", "f1_"});
  q->add_task(sk_331);
  wire_deps(sk_334, {"den1ci", "den2ci", "den3ci", "den4ci", "I385"});
  q->add_task(sk_334);
  wire_deps(sk_349, {"den1ci", "den2ci", "den3ci", "den4ci", "I409"});
  q->add_task(sk_349);
  wire_deps(sk_352, {"den1ci", "den2ci", "den3ci", "den4ci", "I433"});
  q->add_task(sk_352);
  wire_deps(sk_355, {"den1ci", "den2ci", "den3ci", "den4ci", "I437"});
  q->add_task(sk_355);
  wire_deps(sk_358, {"den1ci", "den2ci", "den3ci", "den4ci", "I445", "f1_"});
  q->add_task(sk_358);
  wire_deps(sk_360, {"den1ci", "den2ci", "den3ci", "den4ci", "I448"});
  q->add_task(sk_360);
  wire_deps(sk_367, {"den1ci", "den2ci", "den3ci", "den4ci", "I456", "f1_"});
  q->add_task(sk_367);
  wire_deps(sk_371, {"den1ci", "den2ci", "den3ci", "den4ci", "I459"});
  q->add_task(sk_371);
  wire_deps(sk_389, {"den1ci", "den2ci", "den3ci", "den4ci", "I467"});
  q->add_task(sk_389);
  wire_deps(sk_392, {"den1ci", "den2ci", "den3ci", "den4ci", "I471"});
  q->add_task(sk_392);
  wire_deps(sk_420, {"den1ci", "den2ci", "den3ci", "den4ci", "I521"});
  q->add_task(sk_420);
  wire_deps(sk_423, {"den1ci", "den2ci", "den3ci", "den4ci", "I541"});
  q->add_task(sk_423);
  wire_deps(sk_426, {"den1ci", "den2ci", "den3ci", "den4ci", "I545"});
  q->add_task(sk_426);
  wire_deps(sk_429, {"den1ci", "den2ci", "den3ci", "den4ci", "I549", "f1_"});
  q->add_task(sk_429);
  wire_deps(sk_431, {"den1ci", "den2ci", "den3ci", "den4ci", "I552"});
  q->add_task(sk_431);
  wire_deps(sk_437, {"den1ci", "den2ci", "den3ci", "den4ci", "I556"});
  q->add_task(sk_437);
  wire_deps(sk_450, {"den1ci", "den2ci", "den3ci", "den4ci", "I592", "f1_"});
  q->add_task(sk_450);
  wire_deps(sk_451, {"t2", "l2"});
  q->add_task(sk_451);
  wire_deps(sk_452, {"t2", "l2"});
  q->add_task(sk_452);
  if (sk_453) { wire_deps(sk_453, {"I598"}); q->add_task(sk_453); }
  if (sk_454) { wire_deps(sk_454, {"f1_", "I599"}); q->add_task(sk_454); }
  if (sk_456) { wire_deps(sk_456, {"I602"}); q->add_task(sk_456); }
  if (sk_457) { wire_deps(sk_457, {"f1_", "I603"}); q->add_task(sk_457); }
  if (sk_459) { wire_deps(sk_459, {"I606"}); q->add_task(sk_459); }
  if (sk_460) { wire_deps(sk_460, {"f1_", "I607"}); q->add_task(sk_460); }
  if (sk_462) { wire_deps(sk_462, {"I610"}); q->add_task(sk_462); }
  if (sk_463) { wire_deps(sk_463, {"f1_", "I611"}); q->add_task(sk_463); }
  wire_deps(sk_465, {"den1ci", "den2ci", "den3ci", "den4ci", "I654", "f1_"});
  q->add_task(sk_465);
  wire_deps(sk_468, {"den1ci", "den2ci", "den3ci", "den4ci", "I696", "f1_"});
  q->add_task(sk_468);
  return q;
}

}  // namespace MSCASPT2
}  // namespace SMITH
}  // namespace bagel

#endif  // BAGEL_SMITH_DECIQ_BUILDER_H
