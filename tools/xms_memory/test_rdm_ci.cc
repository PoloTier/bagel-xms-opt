// Compare the production canonical row kernel with its full-column scalar
// reference. Use the serial headers with an empty bagel_config.h (-I/tmpdir).
#include <src/ci/fci/native_csf/csf_ci_rows.h>
#include <iostream>

namespace {
using std::size_t;
using std::vector;
constexpr size_t n = 3, p = n*n, d = 13;
struct Table {
  bagel::csf_rdm4::CSR ops;
  Table() {
    ops.offsets.push_back(0);
    for (size_t j = 0; j < p; ++j)
      for (size_t r = 0; r < d; ++r) {
        // Deliberately nonlocal and unsorted. A generator transpose cannot
        // replace the final CSR gather on this table.
        for (size_t t = 0; t < (j + 2*r) % 4; ++t) {
          ops.columns.push_back((r*7 + j + (2-t)*5 + 1) % d);
          ops.values.push_back(.21 * std::sin(3*r + j + .7*t));
        }
        ops.offsets.push_back(ops.values.size());
      }
  }
  size_t ncsf() const { return d; }
  size_t norb() const { return n; }
  const bagel::csf_rdm4::CSR& excitations() const { return ops; }
  void first(const double* c, double* out) const {
    for (size_t i = 0; i < p*d; ++i) out[i] = ops.dot(i,c);
  }
  void double_slab_transposed_hi_outer(const double* first, const double* transposed,
                                        size_t begin, size_t count, double* panel) const {
    bagel::csf_double_plan::fill_from_transposed_hi_outer(ops,first,transposed,n,d,begin,count,panel);
  }
};
struct Fock {
  double f[p];
  Fock() {
    for (size_t q = 0; q < p; ++q) f[q] = std::sin(.13+.7*q);
  }
  size_t ndim() const { return n; }
  const double* data() const { return f; }
  double element(size_t i, size_t j) const { return f[i + n*j]; }
};
void gemm(int m,int nc,int k,const double* a,const double* b,double beta,double* c,int ldc) {
  for (int j = 0; j < nc; ++j)
    for (int i = 0; i < m; ++i) {
      double v = 0.;
      for (int t = 0; t < k; ++t) v += a[i+m*t]*b[t+k*j];
      c[i+ldc*j] = v + beta*c[i+ldc*j];
    }
}
void compare(const vector<double>& out,const vector<double>& ref) {
  for (size_t i = 0; i < ref.size(); ++i)
    if (!(std::abs(out[i]-ref[i]) <= 2.e-12*(1.+std::abs(ref[i]))))
      throw std::runtime_error("CSF row/scalar disagreement at index "+std::to_string(i));
}
void check(size_t states, bool with_three, int diag) {
  Table table;
  Fock fock;
  csf_ci::CanonicalWeights w(n,states,with_three,diag,4);
  size_t k = 0;
  auto fill = [&](vector<double>& values) {
    for (auto& v : values) v = std::sin(.45*(++k));
  };
  vector<double> c(d), weights(p*p*p);
  fill(c);
  fill(weights);
  fill(w.one);
  fill(w.zero);
  fill(w.two_col0);
  fill(w.three_col0);
  for (auto& block : w.two_blocks) fill(block);
  for (auto& block : w.three_blocks) fill(block);
  const auto plan = csf_ci::direct4::build_canonical_rdm4_plan(weights.data(),n,w.bw);
  for (bool fuse : {false,true}) {
    vector<double> ref(d*states,.031), d4ref(p,0.);
    csf_ci::FusedDirect4State payload;
    payload.plan = &plan;
    payload.out_p = d4ref.data();
    csf_ci::contract_canonical_scalar_ref(table,c.data(),fock,w,d,-.35,ref.data(),gemm,
                                          nullptr,nullptr,fuse ? &payload : nullptr);
    for (size_t tile : {1u,5u,13u}) {
      vector<double> out(d*states,.031), d4(p,0.);
      payload.out_p = d4.data();
      csf_ci::contract_canonical_rows(table,c.data(),fock,w,tile,-.35,out.data(),gemm,
                                      fuse ? &payload : nullptr);
      compare(out,ref);
      compare(d4,d4ref);
    }
  }
}
}
int main() {
  check(1,true,0);
  check(3,true,1);
  check(3,true,-1);
  check(3,false,-1);
  std::cout << "CI_ROWS_OK scalar/row sources, nonlocal CSR, direct4, diagonal and full channels\n";
}
