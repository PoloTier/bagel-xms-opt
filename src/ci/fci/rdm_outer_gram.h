// Compute disjoint upper-triangular output tiles. Each owner contracts all k rows.
#ifndef BAGEL_CI_FCI_RDM_OUTER_GRAM_H
#define BAGEL_CI_FCI_RDM_OUTER_GRAM_H
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <omp.h>
#include <mkl_cblas.h>
#include <mkl_service.h>

namespace bagel {
namespace ci_gram {
inline void upper_gram_outer(const int n, const int k, const double beta, const double* a,
                             const int lda, double* c, const int ldc, const int width,
                             const int threads, int* team_size = nullptr) {
  if (n==0) {
    if (team_size) *team_size = 0;
    return;
  }
  const std::int64_t tiles = (n-1)/width + 1;
  const std::int64_t jobs = tiles*(tiles+1)/2;
  const int workers = static_cast<int>(std::min<std::int64_t>(threads,jobs));
  #pragma omp parallel num_threads(workers)
  {
    if (team_size && omp_get_thread_num()==0) *team_size = omp_get_num_threads();
    const int old = mkl_set_num_threads_local(1);
    #pragma omp for schedule(dynamic,1)
    for (std::int64_t job=0; job<jobs; ++job) {
      // The j-th tile column starts at j(j+1)/2; fix rounding at exact boundaries.
      auto cj = static_cast<std::int64_t>((std::sqrt(8.0*job+1.0)-1.0)*0.5);
      if (cj*(cj+1)/2 > job) --cj;
      else if ((cj+1)*(cj+2)/2 <= job) ++cj;
      const auto ri = job-cj*(cj+1)/2;
      const int i = static_cast<int>(ri*width), j = static_cast<int>(cj*width);
      const int height=std::min(width,n-i), cols=std::min(width,n-j);
      const double* aj=a+static_cast<size_t>(j)*lda;
      double* out=c+i+static_cast<size_t>(j)*ldc;
      if (ri==cj) {
        cblas_dsyrk(CblasColMajor,CblasUpper,CblasTrans,cols,k,1.,aj,lda,beta,out,ldc);
      } else {
        cblas_dgemm(CblasColMajor,CblasTrans,CblasNoTrans,height,cols,k,1.,
                    a+static_cast<size_t>(i)*lda,lda,aj,lda,beta,out,ldc);
      }
    }
    mkl_set_num_threads_local(old);
  }
}
}
}
#endif
