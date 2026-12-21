// Standalone M4 checks. No BAGEL binary, BLAS or job-specific CI tables needed.
#define DSHIFT_CONTRACT_STANDALONE
#include <src/smith/caspt2/dshift_contract.h>
#include <src/ci/fci/csf_row_panels.h>
#include <src/util/parallel/xms_memory_plan.h>
#include <cmath>
#include <iostream>
#include <numeric>

using namespace bagel::csf_rows;
using std::vector;

namespace {
void require(bool ok, const char* msg) {
  if (!ok) throw std::runtime_error(msg);
}
void near(double got, double ref, const char* msg) {
  if (!std::isfinite(got) || std::abs(got-ref) > 2.e-12*(1.+std::abs(ref)))
    throw std::runtime_error(std::string(msg)+" got="+std::to_string(got)+" ref="+std::to_string(ref));
}

void boundaries() {
  using bagel::SMITH::dshift_contract::feed_rdm_cache_fits;
  require(feed_rdm_cache_fits(12,8,true,false),"SA8 direct4 should cache ranks 1-3");
  require(!feed_rdm_cache_fits(12,8,true,true),"explicit rank four should exceed cap");
  require(!feed_rdm_cache_fits(12,8,false,false),"all pairs");
  require(!feed_rdm_cache_fits(std::numeric_limits<size_t>::max(),8,true,false),"rank overflow");
  require(cdf_words(8,226512,144)==8ull*226512*289,"CDF count");
  bool overflow = false;
  try { cdf_words(8,std::numeric_limits<size_t>::max(),144); }
  catch (const std::overflow_error&) { overflow = true; }
  require(overflow,"CDF overflow");
  const size_t fixed = 23, per = 37;
  for (size_t k : {1u,2u,7u}) {
    bool refused = false;
    const size_t edge = fixed+k*per;
    try { require(slab_rows("test",7,edge-1,fixed,per)==k-1,"below boundary"); }
    catch (const std::length_error&) { refused=true; }
    require(refused==(k==1),"zero width did not refuse");
    require(slab_rows("test",7,edge,fixed,per)==k,"exact boundary");
    require(slab_rows("test",7,edge+1,fixed,per)==k,"above boundary");
  }
}

// Dimension-only checks of the large gates, without constructing a table.
void plan_boundaries() {
  using namespace bagel::xms_memory;
  constexpr Count allowance = 64ull<<30;
  auto stage = [](const Plan& plan, const std::string& name) -> const Stage& {
    for (const Stage& it : plan.stages) if (it.name == name) return it;
    throw std::runtime_error("missing stage "+name);
  };
  Dimensions dim;
  dim.n=dim.m=101;
  dim.q=293;
  dim.closed=23;
  dim.frozen=6;
  dim.a=dim.e=14;
  dim.states=8;
  dim.targets=36;
  dim.threads=16;
  dim.native_csf=true;
  const Plan large=plan(dim,allowance);
  const auto& rdm=stage(large,"rdm");
  const auto& ci=stage(large,"ci");
  require(large.sizes.at("cdf")>allowance && rdm.feasible && !rdm.objects.count("cdf"),"SA8 CDF");
  require(ci.feasible && ci.tile<ci.extent && ci.objects.at("ci_capture")==0,"SA8 CI panel");
  require(large.sizes.at("ci_factored")>(1ull<<30) &&
          ci.objects.at("ci_weights")==large.sizes.at("ci_factored"),"SA8 factored size gate");
  dim.a=dim.e=6;
  dim.states=3;
  dim.closed=18;
  dim.targets=2;
  for (const std::string name : {"ci","rdm"}) {
    const auto required=logical_sizes(dim).at(name+"_row_min_doubles");
    for (int delta : {-1,0,1}) {
      dim.cimaxchunk=required+delta;
      const auto small=plan(dim,allowance);
      const auto& selected=stage(small,name);
      require(selected.feasible==(delta>=0),"row plan minimum");
      if (delta>=0) require(selected.tile==1,"one-row plan at minimum");
    }
  }
  dim.cimaxchunk=16384;
  dim.explicit_rdm4=1;
  require(!stage(plan(dim,allowance),"rdm").feasible,"explicit requires resident");
  dim.explicit_rdm4=0;
  dim.check_rdm4f=true;
  require(!stage(plan(dim,allowance),"rdm").feasible,"check requires resident");
}

void packed_adjoint() {
  const size_t n=4, p=n*n;
  PackedTriples g(n);
  size_t i=0;
  for (size_t z=0; z<p; ++z)
    for (size_t y=0; y<=z; ++y)
      for (size_t x=0; x<=y; ++x,++i) {
        require(g.rank(x,y,z)==i,"rank");
        require(g.unrank(i)==std::array<size_t,3>{{x,y,z}},"unrank");
        g.column(z)[x+y*(y+1)/2]=std::sin(i+0.19);
      }
  require(i==g.size(),"last rank");
  bool rejected=false;
  try { g.unrank(i); } catch (const std::out_of_range&) { rejected=true; }
  require(rejected,"past end");
  for (bool rev : {false,true}) {
    vector<double> dense(p*p*p), weights(dense.size());
    g.expand(dense.data(),rev);
    for (size_t j=0; j<weights.size(); ++j) weights[j]=std::cos(0.07+j*0.171);
    PackedTriples grad(n), multiplicity(n);
    grad.fold(weights.data(),rev);
    const double lhs=std::inner_product(weights.begin(),weights.end(),dense.begin(),0.0);
    std::fill(weights.begin(),weights.end(),1.);
    multiplicity.fold(weights.data(),rev);
    double rhs=0.;
    for (size_t j=0; j<g.size(); ++j) {
      const auto xyz=g.unrank(j);
      const auto x=xyz[0],y=xyz[1],z=xyz[2];
      rhs+=g.get(x,y,z)*grad.get(x,y,z);
      near(multiplicity.get(x,y,z),x==z ? 1. : (x==y || y==z ? 3. : 6.),"multiplicity");
    }
    near(rhs,lhs,"arbitrary weight adjoint");
  }
}

// Four electrons in three spatial orbitals. Build the reference by applying
// individual creation/annihilation operators to bit strings, with no RDM
// contractions or symmetry assumptions. Spin order is alpha then beta.
constexpr size_t n=3,p=n*n,d=9;
const std::array<int,d> basis{{27,30,29,43,46,45,51,54,53}};
int op(int& bits, int bit, bool create) {
  const int mask=1<<bit;
  if (((bits&mask)!=0)==create) return 0;
  bits^=mask;
  return (__builtin_popcount(static_cast<unsigned>(bits&(mask-1)))&1) ? -1 : 1;
}
double element(int bra,int ket,const size_t* labels,int rank) {
  double total=0.;
  for (int spins=0; spins<(1<<rank); ++spins) {
    int bits=ket, sign=1;
    for (int i=0; i<rank && sign; ++i)
      sign*=op(bits,labels[i]/n+n*((spins>>i)&1),false);
    for (int i=rank-1; i>=0 && sign; --i)
      sign*=op(bits,labels[i]%n+n*((spins>>i)&1),true);
    if (bits==bra) total+=sign;
  }
  return total;
}
struct CSR {
  vector<size_t> offsets{0}, columns;
  vector<double> values;
  CSR() {
    for (size_t x=0; x<p; ++x)
      for (size_t row=0; row<d; ++row) {
        for (size_t col=0; col<d; ++col) {
          const double v=element(basis[row],basis[col],&x,1);
          if (v) { columns.push_back(col); values.push_back(v); }
        }
        offsets.push_back(values.size());
      }
  }
  double dot(size_t q,const double* c) const {
    double v=0.;
    for (size_t e=offsets[q]; e<offsets[q+1]; ++e) v+=values[e]*c[columns[e]];
    return v;
  }
};
void gemm(size_t m,size_t ncol,size_t k,const double* a,const double* b,double beta,double* c) {
  for (size_t j=0; j<ncol; ++j)
    for (size_t i=0; i<m; ++i)
      c[i+j*m]=std::inner_product(a+i*k,a+(i+1)*k,b+j*k,0.0)+beta*c[i+j*m];
}

void fermion_reference(bool diagonal) {
  const CSR csr;
  const double fock[p]={.13,-.28,.71,-.28,-.57,.61,.71,.61,.21};
  double bra[d],ket[d];
  for (size_t r=0; r<d; ++r) {
    bra[r]=.26*std::sin(r+.1);
    ket[r]=diagonal ? bra[r] : .31*std::cos(1.5*r+.4);
  }
  const Actions<CSR> B{csr,d,n,bra,fock}, K{csr,d,n,ket,fock};
  auto gamma=[&](std::initializer_list<size_t> labels) {
    double acc=0.;
    for (size_t r=0; r<d; ++r)
      for (size_t t=0; t<d; ++t)
        acc+=bra[r]*ket[t]*element(basis[r],basis[t],labels.begin(),labels.size());
    return acc;
  };
  vector<double> r3(p*p*p),r4f(r3.size());
  for (size_t x=0; x<p; ++x)
    for (size_t y=0; y<p; ++y)
      for (size_t z=0; z<p; ++z) {
        const size_t idx=x+p*(y+p*z);
        r3[idx]=gamma({x,y,z});
        for (size_t u=0; u<p; ++u) r4f[idx]+=fock[u]*gamma({x,y,z,u});
      }
  for (size_t tile : {1u,4u,9u}) {
    PackedTriples g3(n),g4f(n);
    vector<double> one(p), two(p*p), expanded(p*p*p);
    transition(B,K,tile,one.data(),two.data(),g3,&g4f,gemm);
    for (size_t x=0; x<p; ++x) {
      near(one[x],gamma({x}),"gamma1");
      for (size_t y=0; y<p; ++y)
        near(two[x+p*y],gamma({x,y}),"gamma2");
    }
    for (auto* g : {&g3,&g4f}) {
      const auto& ref=(g==&g3) ? r3 : r4f;
      for (bool rev : {false,true}) {
        g->expand(expanded.data(),rev);
        for (size_t x=0; x<p; ++x)
          for (size_t y=0; y<p; ++y)
            for (size_t z=0; z<p; ++z) {
              const size_t idx=x+p*(y+p*z);
              const size_t tr=adj(x,n)+p*(adj(y,n)+p*adj(z,n));
              near(expanded[idx],ref[rev ? idx : tr],g==&g3 ? "gamma3" : "gamma4F");
            }
      }
    }
    PackedTriples only3(n);
    transition(B,K,tile,one.data(),two.data(),only3,nullptr,gemm);
    only3.expand(expanded.data(),true);
    for (size_t i=0; i<r3.size(); ++i) near(expanded[i],r3[i],"gamma3 without gamma4F");
  }
}
}
int main() {
  boundaries();
  plan_boundaries();
  packed_adjoint();
  fermion_reference(false);
  fermion_reference(true);
  std::cout << "RDM_ROWS_OK explicit fermion ranks 1-4, reverse, adjoint, tile tails and admission\n";
}
