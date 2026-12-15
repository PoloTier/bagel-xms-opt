// Pair-symmetric CI derivatives of the spin-free excitation operators.
#ifndef BAGEL_CI_FCI_CI_DERIV_PAIRS_H
#define BAGEL_CI_FCI_CI_DERIV_PAIRS_H

#include <src/ci/fci/dvec.h>
#include <src/util/math/matrix.h>

namespace bagel {
namespace ci_deriv {

inline size_t pair_row(size_t p, size_t npair) {
  return p * (2 * npair - p + 1) / 2;
}

inline size_t column(size_t p, size_t q, size_t npair) {
  if (p > q) std::swap(p, q);
  return pair_row(p, npair) + q - p;
}

// Apply a determinant-by-orbital-pair matrix to one coefficient vector.
void project_columns(size_t rows, size_t cols, const double* matrix, size_t leading,
                     const double* coeff, bool accumulate, double* out);

// d1 must be the first derivative of a single CI ket, in uncompressed orbital-pair order.
std::shared_ptr<Matrix> fock_projection(const Dvec& d1, const Matrix& fock);

std::pair<std::shared_ptr<Matrix>, std::shared_ptr<Matrix>>
packed_derivatives(const Dvec& d1, size_t offset, size_t count, const Matrix& d2f, const Matrix& fock);

std::pair<std::shared_ptr<Matrix>, std::shared_ptr<Matrix>>
packed_derivatives(const Dvec& d1, size_t offset, size_t count, const Matrix& d2f, const Matrix& fock, bool fold_fock);

}
}
#endif
