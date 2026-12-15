// Spin-free Hc on real singlet CSFs with the same packed integrals as Knowles-Handy.
#pragma once
#include <src/ci/fci/csf_rdm4.h>
#include <src/ci/fci/mofile.h>
#include <src/util/f77.h>
#include <chrono>

namespace bagel { namespace csf_sigma {

struct ApplyTiming {
  size_t calls = 0;
  double gemm_seconds = 0, reduce_seconds = 0;
};

class Operator {
  std::shared_ptr<const csf_rdm4::Table> table_;
  csf_rdm4::CSR symmetric_;
  size_t rows_, pairs_;

public:
  explicit Operator(std::shared_ptr<const csf_rdm4::Table> table)
    : table_(table) {
    if (!table_) throw std::invalid_argument("missing CSF excitation table");
    const size_t n = table_->norb();
    rows_ = table_->ncsf();
    pairs_ = n*(n+1)/2;
    const size_t limit = std::numeric_limits<int>::max();
    if (rows_>limit || pairs_>limit || rows_>std::numeric_limits<size_t>::max()/pairs_)
      throw std::length_error("CSF sigma exceeds the supported BLAS or memory extent");

    // S_A=E_pq+E_qp for p<q; a diagonal pair contains E_pp exactly once.
    // Stack the two directed rows. Distinct directions change the spatial
    // occupations in opposite ways and therefore have disjoint source CSFs.
    const auto& ordered=table_->excitations();
    symmetric_.offsets.reserve(pairs_*rows_+1);
    symmetric_.columns.reserve(ordered.columns.size());
    symmetric_.values.reserve(ordered.values.size());
    symmetric_.offsets.push_back(0);
    auto append = [&](size_t row) {
      const auto a=ordered.offsets[row], b=ordered.offsets[row+1];
      symmetric_.columns.insert(symmetric_.columns.end(),ordered.columns.begin()+a,ordered.columns.begin()+b);
      symmetric_.values.insert(symmetric_.values.end(),ordered.values.begin()+a,ordered.values.begin()+b);
    };
    for (size_t q=0;q<n;++q)
      for (size_t p=0;p<=q;++p)
        for (size_t r=0;r<rows_;++r) {
          append((p+n*q)*rows_+r);
          if (p!=q) append((q+n*p)*rows_+r);
          symmetric_.offsets.push_back(symmetric_.values.size());
        }
  }

  double project(const double* det, std::vector<double>& c) const { return table_->project(det,c); }
  void expand(const std::vector<double>& c, double* det) const {
    if (c.size()!=rows_) throw std::invalid_argument("incorrect CSF expansion size");
    table_->expand(c.data(),det);
  }

  // B is a column-major rows x pairs matrix. The reference-state B may
  // be retained across changes in Htilde. A changing trial may reuse B
  // formed by projecting its ordered excitation columns for the density.
  void prepare(const std::vector<double>& c, std::vector<double>& b) const {
    if (c.size()!=rows_) throw std::invalid_argument("incorrect CSF input size");
    b.resize(rows_*pairs_);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (!omp_in_parallel() && rows_*pairs_>=16384)
#endif
    for (size_t r=0;r<b.size();++r) b[r]=symmetric_.dot(r,c.data());
  }

  // MOFile has already subtracted the normal-order contraction from h.
  // B[:,A]=S_A c, W=0.5 B V, Hc=B h + sum_A S_A W[:,A].
  void apply(const std::vector<double>& b, const MOFile& jop,
             std::vector<double>& work, std::vector<double>& sigma, size_t tile=128,
             ApplyTiming* timing=nullptr) const {
    if (tile == 0 || tile > size_t(std::numeric_limits<int>::max()))
      throw std::invalid_argument("invalid CSF sigma row tile");
    if (b.size()!=rows_*pairs_ || jop.hz() || jop.sizeij()!=static_cast<int>(pairs_))
      throw std::invalid_argument("incompatible CSF sigma pairs or integral layout");
    work.resize(b.size());
    sigma.resize(rows_);
    const int nr=static_cast<int>(rows_), np=static_cast<int>(pairs_);
    using Clock = std::chrono::steady_clock;
    const auto start=timing ? Clock::now() : Clock::time_point{};
    dgemm_("N","N",nr,np,np,0.5,b.data(),nr,jop.mo2e_ptr(),np,0.0,work.data(),nr);
    const auto after_gemm=timing ? Clock::now() : Clock::time_point{};
    const double* h=jop.mo1e_ptr();
    // Each tile owns a contiguous segment of sigma throughout the reduction.
    // Tiling preserves contiguous pair columns in B, W and CSR row pointers.
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (!omp_in_parallel() && rows_*pairs_>=16384)
#endif
    for (size_t first=0;first<rows_;first+=tile) {
      const size_t last=std::min(first+tile,rows_);
      std::fill(sigma.begin()+first,sigma.begin()+last,0.0);
      for (size_t a=0;a<pairs_;++a) {
        const size_t base=a*rows_;
        const double* w=work.data()+base;
        const double* v=b.data()+base;
        const double coeff=h[a];
        for (size_t r=first;r<last;++r)
          sigma[r]+=coeff*v[r]+symmetric_.dot(base+r,w);
      }
    }
    if (timing) {
      ++timing->calls;
      timing->gemm_seconds+=std::chrono::duration<double>(after_gemm-start).count();
      timing->reduce_seconds+=std::chrono::duration<double>(Clock::now()-after_gemm).count();
    }
  }
};
} }
