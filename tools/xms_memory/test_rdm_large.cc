// Sample the production double-excitation kernel at the full singlet row
// counts. Generate four sparse edges per (generator,row) on demand so even
// the final edge above INT_MAX requires no resident excitation table.
#include <src/ci/fci/csf_row_panels.h>
#include <cmath>
#include <cstdint>
#include <iostream>

namespace {
using std::size_t;
using std::vector;

struct Pattern {
  size_t d;

  // One diagonal edge and three distant edges in deliberately unsorted
  // order. The destination and value depend on the actual generator.
  size_t column(size_t pair, size_t row, size_t j) const {
    if (!j) return row;
    return (row + (4-j)*d/4 + 11*pair + 7*j) % d;
  }
  double value(size_t pair, size_t row, size_t j) const {
    const int mag = 1 + (3*row + 11*pair + 5*j) % 13;
    return (j%2 ? -mag : mag) / 16.0;
  }
};

// Random-access views with the same indexing as csf_rdm4::CSR.
struct Offsets {
  uint64_t operator[](size_t r) const { return uint64_t(r)*4; }
};
struct Columns : Pattern {
  explicit Columns(size_t rows) : Pattern{rows} {}
  uint32_t operator[](uint64_t e) const {
    return static_cast<uint32_t>(column(e/4/d,e/4%d,e%4));
  }
};
struct Values : Pattern {
  explicit Values(size_t rows) : Pattern{rows} {}
  double operator[](uint64_t e) const { return value(e/4/d,e/4%d,e%4); }
};
struct Sparse {
  Offsets offsets;
  Columns columns;
  Values values;
  explicit Sparse(size_t d) : columns(d), values(d) {}
  double dot(size_t r, const double* in) const {
    double v=0;
    for (auto e=offsets[r]; e<offsets[r+1]; ++e) v+=values[e]*in[columns[e]];
    return v;
  }
};

struct FockEntry { size_t i,j; double value; };

void gemm_tn(size_t m,size_t cols,size_t rows,const double* a,const double* b,double beta,double* out) {
  for (size_t j=0; j<cols; ++j)
    for (size_t i=0; i<m; ++i) {
      double v=0;
      for (size_t r=0; r<rows; ++r) v+=a[i*rows+r]*b[j*rows+r];
      out[j*m+i]=v+beta*out[j*m+i];
    }
}

void batch_parity() {
  using namespace bagel::csf_rows;
  constexpr size_t chunk=317520001, rows=226512, pairs=144;
  const size_t width=slab_rows("test",rows,(192ull<<20)/8,3*rows,10440+2*pairs);
  const size_t two=3*rows+width*(10440+3*pairs)+rows;
  if (width!=2282 || ket_width(8,rows,pairs,width,chunk,false)!=8 ||
      ket_width(8,rows,pairs,width,chunk,true)!=4 ||
      ket_width(2,rows,pairs,width,chunk,false)!=2 ||
      ket_width(8,rows,pairs,1,chunk,false)!=1 ||
      ket_width(8,rows,pairs,width,two-1,false)!=1 ||
      ket_width(8,rows,pairs,width,two,false)!=2)
    throw std::runtime_error("CSF batch admission mismatch");
  constexpr size_t n=5, p=25, d=353, tile=173, nk=3;
  const Sparse op(d);
  vector<double> c(d), k(nk*d), fock(p);
  for (size_t r=0; r<d; ++r) c[r]=(double(r%11)-5)/64.;
  for (size_t r=0; r<k.size(); ++r) k[r]=(double(r%13)-6)/64.;
  for (size_t j=0; j<p; ++j) fock[j]=(double(j%7)-3)/16.;
  const Actions<Sparse> bra{op,d,n,c.data(),fock.data(),4};
  for (bool all_f : {false,true}) {
    if (ket_width(nk,d,p,tile,chunk,all_f)!=nk) throw std::runtime_error("expected three kets");
    vector<Transition<Sparse>> group;
    vector<PackedTriples> g3, g4;
    g3.reserve(nk);
    g4.reserve(nk);
    vector<double> out(nk*(p+p*p));
    for (size_t j=0; j<nk; ++j) {
      const Actions<Sparse> ket{op,d,n,k.data()+j*d,fock.data(),4};
      double* dst=out.data()+j*(p+p*p);
      g3.emplace_back(n);
      if (!j || all_f) g4.emplace_back(n);
      group.push_back({ket,dst,dst+p,&g3.back(),(!j || all_f) ? &g4.back() : nullptr});
    }
    transitions(bra,group.data(),nk,tile,gemm_tn);
    for (const auto& pair : group) {
      vector<double> ref(p+p*p), dense(p*p*p), result(dense.size());
      PackedTriples three(n), four(n);
      transition(bra,pair.ket,tile,ref.data(),ref.data()+p,three,pair.g4f ? &four : nullptr,gemm_tn);
      if (!std::equal(ref.begin(),ref.end(),pair.one)) throw std::runtime_error("grouped one/two");
      for (bool rev : {false,true}) {
        three.expand(dense.data(),rev);
        pair.g3->expand(result.data(),rev);
        if (dense!=result) throw std::runtime_error("grouped three");
        if (pair.g4f) {
          four.expand(dense.data(),rev);
          pair.g4f->expand(result.data(),rev);
          if (dense!=result) throw std::runtime_error("grouped four");
        }
      }
    }
  }
  std::cout<<"RDM_BATCH_OK kets="<<nk<<" tile="<<tile<<" SA8_tile="<<width<<'\n';
}

// Run all OpenMP work queues and both GEMM widths. A single serial slab
// and a two-slab call use different row strides and local singles coverage.
void panel_parity() {
  using namespace bagel::csf_rows;
  constexpr size_t n=4, p=16, d=2083, tile=2057;
  const Sparse op(d);
  vector<double> c(d), k(d), fock(p), weighted(d);
  for (size_t r=0; r<d; ++r) {
    c[r]=(double(r%11)-5)/64.;
    k[r]=(double(r%13)-6)/64.;
  }
  for (size_t j=0; j<p; ++j) fock[j]=(double(j%7)-3)/16.;
  Actions<Sparse> bra{op,d,n,c.data(),fock.data(),4}, ket{op,d,n,k.data(),fock.data(),4};
  ket.weight(weighted.data());
  for (size_t r=0; r<d; ++r) {
    double ref=0;
    for (size_t j=0; j<p; ++j) ref+=fock[j]*op.dot(j*d+r,k.data());
    if (weighted[r]!=ref) throw std::runtime_error("Fock-weighted ket mismatch");
  }
  size_t full=0, tail=0;
  auto gemm=[&](size_t m,size_t cols,size_t rows,const double* a,const double* b,double beta,double* out) {
    if (m==78 && cols==12) ++full;
    if (m==136 && cols==4) ++tail;
    gemm_tn(m,cols,rows,a,b,beta,out);
  };
  auto evaluate=[&](int workers,size_t width) {
    bra.workers=ket.workers=workers;
    PackedTriples g3(n),g4f(n);
    vector<double> result(p+p*p+2*p*p*p);
    transition(bra,ket,width,result.data(),result.data()+p,g3,&g4f,gemm);
    g3.expand(result.data()+p+p*p);
    g4f.expand(result.data()+p+p*p+p*p*p);
    return result;
  };
  const auto serial=evaluate(1,d), parallel=evaluate(4,tile);
  if (serial!=parallel || full!=6 || tail!=6)
    throw std::runtime_error("CSF transition disagrees across thread counts or partial panels");
  std::cout<<"RDM_PANEL_OK rows="<<d<<" tile="<<tile<<" full="<<full<<" tail="<<tail<<'\n';
}

void sample(size_t n, size_t d) {
  const size_t p=n*n, half=p*(p+1)/2, tile=7;
  const size_t tail=d%tile, middle=(d/2/tile)*tile;
  if (!tail || !(middle%32) || !((d-tail)%32)) throw std::logic_error("expected partial and unaligned slabs");
  const Sparse op(d);
  const Pattern pattern{d};
  const uint64_t last=op.offsets[p*d]-1;
  if (n==14 && last<=std::numeric_limits<int>::max()) throw std::logic_error("missing wide offset");

  // Independent reference in orbital indices. No flattened CSR addressing,
  // triangular column formula or production actions in the oracle.
  auto apply = [&](size_t i,size_t j,size_t r,const vector<double>& x) {
    double v=0;
    for (size_t k=0; k<4; ++k)
      v+=pattern.value(i+n*j,r,k)*x.at(pattern.column(i+n*j,r,k));
    return v;
  };
  const FockEntry terms[]={{0,n-1,.25},{n-1,0,-.125},{2,1,.5},{n-1,n-1,.375}};
  vector<double> fock(p),c(d),weighted(d);
  for (auto t : terms) fock[t.i+n*t.j]=t.value;
  for (size_t r=0; r<d; ++r) c[r]=(double(r)-double(d/2))/4194304.0;
  for (size_t r=0; r<d; ++r)
    for (auto t : terms) weighted[r]+=t.value*apply(t.i,t.j,r,c);

  const bagel::csf_rows::Actions<Sparse> actions{op,d,n,c.data(),fock.data(),4};
  size_t checked=0, nonlocal=0;
  double max_error=0;
  for (bool use_f : {false,true}) {
    auto first = [&](size_t i,size_t j,size_t r) {
      if (!use_f) return apply(i,j,r,c);
      double v=apply(i,j,r,weighted);
      for (auto t : terms) if (t.i==j) v-=t.value*apply(i,t.j,r,c);
      return v;
    };
    for (size_t begin : {size_t(0),middle,d-tail}) {
      const size_t count=std::min(tile,d-begin);
      constexpr double sentinel=3.125e39;
      vector<double> panel(half*tile+2,sentinel);
      actions.doubles(begin,count,panel.data()+1,use_f ? weighted.data() : nullptr);
      if (panel.front()!=sentinel ||
          !std::all_of(panel.begin()+1+half*count,panel.end(),[&](double x){return x==sentinel;}))
        throw std::runtime_error("write outside current CSF tile");
      for (size_t r=begin; r<begin+count; ++r) {
        size_t col=0;
        for (size_t l=0; l<n; ++l)
          for (size_t k=0; k<n; ++k)
            for (size_t j=0; j<=l; ++j)
              for (size_t i=0; i<(j<l ? n : k+1); ++i,++col) {
                double ref=0;
                for (size_t edge=0; edge<4; ++edge) {
                  const size_t src=pattern.column(k+n*l,r,edge);
                  if (src<begin || src>=begin+count) ++nonlocal;
                  ref+=pattern.value(k+n*l,r,edge)*first(i,j,src);
                }
                if (i==l) ref-=first(k,j,r);
                const double got=panel.at(1+col*count+r-begin);
                const double err=std::abs(got-ref);
                if (!(err<=1.e-13*(1+std::abs(ref))))
                  throw std::runtime_error("CSF slab mismatch at row "+std::to_string(r)+
                                           " column "+std::to_string(col));
                max_error=std::max(max_error,err);
                ++checked;
              }
        if (col!=half) throw std::logic_error("missing canonical columns");
      }
    }
  }
  if (nonlocal!=3*checked || checked!=2*half*(2*tile+tail))
    throw std::logic_error("incomplete nonlocal edge coverage");
  std::cout<<"RDM_LARGE_OK n="<<n<<" d="<<d<<" p="<<p<<" tile="<<tile<<" middle="<<middle
           <<" tail="<<tail<<" last_edge="<<last<<" checked="<<checked
           <<" nonlocal="<<nonlocal<<" max_error="<<max_error<<'\n';
}
}
int main() {
  batch_parity();
  panel_parity();
  sample(12,226512);
  sample(14,2760615);
}
