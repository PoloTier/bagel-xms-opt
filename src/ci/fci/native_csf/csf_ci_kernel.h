// CPU lowering of the folded CI derivative to ordered singlet CSF generators.
#pragma once
#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>
#include <src/ci/fci/csf_double_plan.h>
#include <src/util/parallel/thread_budget.h>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace csf_ci {
using std::size_t;

template<class Table, class Fock, class Weights, class Gemm>
void contract(const Table& table, const std::vector<double>& c, const Fock& fock,
              const Weights& w, size_t slab, double factor, double* result, Gemm gemm,
              const int diagonal_state = -1, const bool has_three = true) {
  const size_t rows = table.ncsf(), n = table.norb(), p = n*n, pairs = p*(p+1)/2;
  const size_t states = w.zero.size(), panel_w = p + 1, rhs = panel_w * states;
  const bool narrow_three = (diagonal_state >= 0 && static_cast<size_t>(diagonal_state) < states);
  const size_t diag_col = narrow_three ? static_cast<size_t>(diagonal_state) * panel_w : 0;
  const size_t limit = std::numeric_limits<int>::max();
  if (!slab || !rows || !states || c.size()!=rows || rows>limit || pairs>limit || rhs>limit ||
      w.two.ndim()!=pairs || w.two.mdim()!=rhs ||
      (has_three && (w.three.ndim()!=pairs || w.three.mdim()!=rhs)) ||
      w.one.ndim()!=p || w.one.mdim()!=states || fock.ndim()!=n)
    throw std::invalid_argument("incompatible CSF CI panels or LP64 BLAS extent");
  slab = std::min(slab,rows);
  std::vector<double> first, first_T(rows*p), second_fock, second_fock_T;
  table.first(c,first);
  ::bagel::csf_double_plan::transpose_first(first.data(), rows, p, first_T.data());
  if (has_three) {
    // X_kl = E_kl (sum_ij f_ij E_ij c) - sum_j f_lj E_kj c.
    std::vector<double> fweighted(rows);
    gemm(rows,1,p,first.data(),fock.data(),0.0,fweighted.data(),rows);
    table.first(fweighted,second_fock);
#ifdef _OPENMP
    const int nth_fock = ::bagel::thread_budget::worker_threads();
    #pragma omp parallel for schedule(static) num_threads(nth_fock) proc_bind(close) if (nth_fock > 1 && rows*p >= 16384)
#endif
    for (size_t kl=0; kl<p; ++kl) {
      const auto k=kl%n, l=kl/n;
      double* col=second_fock.data()+kl*rows;
      for (size_t j=0; j<n; ++j) {
        const double f=fock.element(l,j);
        const double* lower=first.data()+(k+n*j)*rows;
        for (size_t r=0; r<rows; ++r) col[r]-=f*lower[r];
      }
    }
    second_fock_T.resize(rows*p);
    ::bagel::csf_double_plan::transpose_first(second_fock.data(), rows, p, second_fock_T.data());
  }

  // Store P in global CSF order, so the final sparse generator can gather from
  // any source row. Recycle one slab for both normal-ordered projections.
  std::vector<double> product(rows*rhs);
  {
    std::vector<double> panel(slab*pairs);
    for (size_t begin=0; begin<rows; begin+=slab) {
      const size_t count=std::min(slab,rows-begin);
      table.double_slab_transposed(first.data(),first_T.data(),begin,count,panel.data());
      gemm(count,rhs,pairs,panel.data(),w.two.data(),0.0,product.data()+begin,rows);
      if (has_three) {
        table.double_slab_transposed(second_fock.data(),second_fock_T.data(),begin,count,panel.data());
        if (narrow_three)
          gemm(count,panel_w,pairs,panel.data(),w.three.data()+pairs*diag_col,1.0,product.data()+begin+rows*diag_col,rows);
        else
          gemm(count,rhs,pairs,panel.data(),w.three.data(),1.0,product.data()+begin,rows);
      }
    }
  }
  for (size_t s=0; s<states; ++s)
    gemm(rows,1,p,first.data(),w.one.element_ptr(0,s),1.0,product.data()+s*(p+1)*rows,rows);

  const auto& ops=table.excitations();
  const auto* const off=ops.offsets.data();
  const auto* const col=ops.columns.data();
  const double* const val=ops.values.data();
  constexpr size_t chunk=64;
  constexpr size_t SB=8;
  const size_t tiles=(rows-1)/chunk+1;
  const size_t s_blocks=(states+SB-1)/SB;
  const size_t stride_s=(p+1)*rows;
  // BAGEL's phia/phib scatter reads link.target and writes link.source.
  // Its CSF representative with the same ordered ij labels is E_ij.
  // Multi-RHS batched gather: streams the CSR excitation graph ONCE per <=8-state
  // panel instead of `states` times while preserving exact per-(s,r) FP64 sum order.
#ifdef _OPENMP
  const int nth_gather = ::bagel::thread_budget::worker_threads();
  #pragma omp parallel for schedule(dynamic, 2) num_threads(nth_gather) proc_bind(close) if (nth_gather > 1 && rows*p >= 16384)
#endif
  for (size_t task=0; task<s_blocks*tiles; ++task) {
    const size_t s0=(task/tiles)*SB;
    const size_t ns=std::min<size_t>(SB, states-s0);
    const size_t begin=chunk*(task%tiles), end=std::min<size_t>(rows, begin+chunk);
    const size_t len=end-begin;
    double sum[SB][chunk];
    for (size_t ls=0; ls<ns; ++ls) {
      const size_t s=s0+ls;
      const double* const target=product.data()+s*stride_s;
      const double w0=w.zero[s];
      for (size_t i=0; i<len; ++i)
        sum[ls][i]=target[begin+i]+w0*c[begin+i];
    }
    for (size_t ij=0; ij<p; ++ij) {
      const size_t row_base=ij*rows;
      const double* const p0=product.data()+s0*stride_s+(1+ij)*rows;
      for (size_t i=0; i<len; ++i) {
        const size_t erow=row_base+begin+i;
        const auto k0=off[erow], k1=off[erow+1];
        if (ns==1) {
          double acc=0.0;
          for (auto k=k0; k<k1; ++k) acc+=val[k]*p0[col[k]];
          sum[0][i]+=acc;
        } else {
          double acc[SB];
          for (size_t ls=0; ls<ns; ++ls) acc[ls]=0.0;
          for (auto k=k0; k<k1; ++k) {
            const double v=val[k];
            const size_t ck=static_cast<size_t>(col[k]);
            for (size_t ls=0; ls<ns; ++ls)
              acc[ls]+=v*p0[ls*stride_s+ck];
          }
          for (size_t ls=0; ls<ns; ++ls) sum[ls][i]+=acc[ls];
        }
      }
    }
    for (size_t ls=0; ls<ns; ++ls) {
      const size_t s=s0+ls;
      double* const dst=result+s*rows+begin;
      for (size_t i=0; i<len; ++i) dst[i]+=factor*sum[ls][i];
    }
  }
}
} // namespace csf_ci
