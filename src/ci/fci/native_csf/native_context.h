// Per-gradient target data shared by the SMITH source and Z-response driver.
#pragma once
#include <src/util/input/input.h>
#include <src/ci/fci/csf_rdm4.h>
#include <src/ci/fci/dvec.h>
#include <src/wfn/rdm.h>

namespace bagel { namespace native_csf {

inline bool requested(std::shared_ptr<const PTree> input) {
  const auto basis=input->get<std::string>("ci_basis","default");
  if (basis!="default" && basis!="csf")
    throw std::invalid_argument("ci_basis must be default or csf");
  if (basis=="csf" && input->get<std::string>("csf_table","").empty())
    throw std::invalid_argument("ci_basis=csf requires a csf_table path");
  return basis=="csf";
}

struct Context {
  bool audit=false;
  std::string table_path;
  std::shared_ptr<const csf_rdm4::Table> table;
  std::shared_ptr<Matrix> source;
  std::shared_ptr<const RDM<1>> zrdm1;
  std::shared_ptr<const RDM<2>> zrdm2;

  std::shared_ptr<Matrix> reference(const Dvec& d) const {
    if (!table || d.det()->size()!=table->ndet())
      throw std::logic_error("CSF table and reference dimensions disagree");
    auto c=std::make_shared<Matrix>(table->ncsf(),d.ij(),true);
    for (int s=0;s<d.ij();++s)
      table->compress(d.data(s)->data(),c->element_ptr(0,s));
    return c;
  }
};

// The SMITH gradient API traverses several temporary algorithm objects.
// Scope data to one synchronous call, including exception and nested exits.
inline Context*& current() { static thread_local Context* active=nullptr; return active; }
class TargetScope {
  Context* previous_;
public:
  explicit TargetScope(Context* ctx) : previous_(current()) { current()=ctx; }
  ~TargetScope() { current()=previous_; }
  TargetScope(const TargetScope&)=delete;
  TargetScope& operator=(const TargetScope&)=delete;
};

} }
