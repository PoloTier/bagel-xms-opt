//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: fci_rdmderiv.cc
// Copyright (C) 2011 Quantum Simulation Technologies, Inc.
//
// Author: Toru Shiozaki <shiozaki@qsimulate.com>
// Maintainer: QSimulate
//
// This file is part of the BAGEL package.
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <http://www.gnu.org/licenses/>.
//


#include <src/ci/fci/fci.h>
#include <src/ci/fci/ci_deriv_pairs.h>
#include <limits>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <src/wfn/rdm.h>
#include <src/util/math/algo.h>
#include <src/util/parallel/rmawindow.h>
#include <src/util/taskqueue.h>

using namespace std;
using namespace bagel;


shared_ptr<Dvec> FCI::rdm1deriv(const int target) const {

  auto detex = make_shared<Determinants>(norb_, nelea_, neleb_, false, /*mute=*/true);
  cc_->set_det(detex);
  shared_ptr<Civec> cbra = cc_->data(target);

  // 1RDM ci derivative
  // <I|E_ij|0>

  auto dbra = make_shared<Dvec>(cbra->det(), norb_ * norb_);
  dbra->zero();
  sigma_2a1(cbra, dbra);
  sigma_2a2(cbra, dbra);

  return dbra;
}


shared_ptr<Dvec> FCI::rdm2deriv(const int target) const {
  auto detex = make_shared<Determinants>(norb_, nelea_, neleb_, false, /*mute=*/true);
  cc_->set_det(detex);
  shared_ptr<Civec> cbra = cc_->data(target);

  // make  <I|E_ij|0>
  auto dbra = make_shared<Dvec>(cbra->det(), norb_ * norb_);
  dbra->zero();
  sigma_2a1(cbra, dbra);
  sigma_2a2(cbra, dbra);

  // second make <J|E_kl|I><I|E_ij|0> - delta_li <J|E_kj|0>
  auto ebra = make_shared<Dvec>(cbra->det(), norb_ * norb_ * norb_ * norb_);
  auto tmp = make_shared<Dvec>(cbra->det(), norb_ * norb_);
  int ijkl = 0;
  int ij = 0;
  for (auto iter = dbra->dvec().begin(); iter != dbra->dvec().end(); ++iter, ++ij) {
    const int j = ij / norb_;
    const int i = ij - j*norb_;
    tmp->zero();
    sigma_2a1(*iter, tmp);
    sigma_2a2(*iter, tmp);
    int kl = 0;
    for (auto t = tmp->dvec().begin(); t != tmp->dvec().end(); ++t, ++ijkl, ++kl) {
      *ebra->data(ijkl) = **t;
      const int l = kl / norb_;
      const int k = kl - l * norb_;
      if (l == i) *ebra->data(ijkl) -= *dbra->data(k + norb_ * j);
    }
  }
  return ebra;
}


namespace bagel {
  class RDM2derivTask {
    protected:
      const int ij_;
      const int kl_;
      shared_ptr<Matrix> emat_;
      shared_ptr<const Matrix> dmat_;
      shared_ptr<const Dvec> cc_;
      const int norb_;
      const int size_;
      const int offset_;
    public:
      RDM2derivTask(const int ij, const int kl, shared_ptr<Matrix> e, shared_ptr<const Matrix> d, shared_ptr<const Dvec> cc, const int norb, const int size, const int offset)
        : ij_(ij), kl_(kl), emat_(e), dmat_(d), cc_(cc), norb_(norb), size_(size), offset_(offset) { }

      void compute() {
        const int lena = cc_->det()->lena();
        const int lenb = cc_->det()->lenb();
        const int norb2 = norb_ * norb_;
        const int j = ij_ / norb_;
        const int i = ij_ - j * norb_;
        const int l = kl_ / norb_;
        const int k = kl_ - l * norb_;
        const int klij = kl_ + ij_ * norb2;

        for (auto& iter : cc_->det()->phia(k, l)) {
          const size_t iaJ = iter.source;
          const size_t iaI = iter.target;
          const double sign = static_cast<double>(iter.sign);
          for (size_t ib = 0; ib != lenb; ++ib) {
            const size_t iJ = ib + iaJ * lenb;
            const size_t iI = ib + iaI * lenb;
            if ((iJ - offset_) < size_ && iJ >= offset_)
              emat_->element(iJ-offset_, klij) += sign * dmat_->element(iI, ij_);
          }
        }

        for (size_t ia = 0; ia != lena; ++ia) {
          for (auto& iter : cc_->det()->phib(k, l)) {
            const size_t ibJ = iter.source;
            const size_t ibI = iter.target;
            const double sign = static_cast<double>(iter.sign);
            const size_t iJ = ibJ + ia * lenb;
            const size_t iI = ibI + ia * lenb;
            if ((iJ - offset_) < size_ && iJ >= offset_)
              emat_->element(iJ-offset_, klij) += sign * dmat_->element(iI, ij_);
          }
        }

        if (i == l) {
          const int kj = k + j * norb_;
          blas::ax_plus_y_n(-1.0, dmat_->element_ptr(offset_, kj), size_, emat_->element_ptr(0, klij));
        }
      }
  };
}


shared_ptr<Matrix> FCI::rdm2deriv_offset(const int target, const size_t offset, const size_t size, shared_ptr<const Matrix> dmat, const bool parallel) const {
  const size_t norb2 = norb_ * norb_;
  auto emat = make_shared<Matrix>(size, norb2*norb2, /*local=*/!parallel);

  TaskQueue<RDM2derivTask> task(norb2*(norb2+1)/2);
  for (int ij = 0; ij != norb2; ++ij) {
    for (int kl = ij; kl != norb2; ++kl) {
      if (((kl-ij) % mpi__->size() == mpi__->rank()) || !parallel)
        task.emplace_back(ij, kl, emat, dmat, cc_, norb_, size, offset);
    }
  }
  task.compute();

  if (parallel)
    emat->allreduce();

  for (size_t ij = 0; ij != norb2; ++ij)
    for (size_t kl = 0; kl != ij; ++kl) {
      const size_t klij = kl + ij * norb2;
      const size_t ijkl = ij + kl * norb2;
      for (size_t iJ = 0; iJ != size; ++iJ)
        emat->element(iJ, klij) = emat->element(iJ, ijkl);
    }

  return emat;
}


namespace bagel {
  class RDM3derivTask {
    protected:
      const int ij_;
      const int kl_;
      shared_ptr<Matrix> fock_fbra_;
      shared_ptr<const Matrix> fock_ebra_mat_;
      shared_ptr<const Matrix> ebra_;
      shared_ptr<const Matrix> fock_;
      shared_ptr<const Dvec> cc_;
      const int norb_;
      const int size_;
      const int offset_;
    public:
      RDM3derivTask(const int ij, const int kl, shared_ptr<Matrix> f, shared_ptr<const Matrix> fe, shared_ptr<const Matrix> e, shared_ptr<const Matrix> fock, shared_ptr<const Dvec> cc, const int norb, const int size, const int offset)
        : ij_(ij), kl_(kl), fock_fbra_(f), fock_ebra_mat_(fe), ebra_(e), fock_(fock), cc_(cc), norb_(norb), size_(size), offset_(offset) { }

      void compute() {
        const size_t norb2 = norb_ * norb_;
        const size_t norb3 = norb2 * norb_;
        const int lena = cc_->det()->lena();
        const int lenb = cc_->det()->lenb();
        const int j = ij_ / norb_;
        const int i = ij_ - j * norb_;
        const int l = kl_ / norb_;
        const int k = kl_ - l * norb_;
        const int klij = kl_ + ij_ * norb2;

        for (auto& iter : cc_->det()->phia(k, l)) {
          const size_t iaJ = iter.source;
          const size_t iaI = iter.target;
          const double sign = static_cast<double>(iter.sign);

          for (size_t ib = 0; ib != lenb; ++ib) {
            const size_t iI = ib + iaI * lenb;
            const size_t iJ = ib + iaJ * lenb;
            if ((iJ - offset_) < size_ && iJ >= offset_)
              fock_fbra_->element(iJ-offset_, klij) += sign * fock_ebra_mat_->element(iI, ij_);
          }
        }

        for (size_t ia = 0; ia != lena; ++ia) {
          for (auto& iter : cc_->det()->phib(k, l)) {
            const size_t ibJ = iter.source;
            const size_t ibI = iter.target;
            const double sign = static_cast<double>(iter.sign);
            const size_t iI = ibI + ia * lenb;
            const size_t iJ = ibJ + ia * lenb;
            if ((iJ - offset_) < size_ && iJ >= offset_)
              fock_fbra_->element(iJ-offset_, klij) += sign * fock_ebra_mat_->element(iI, ij_);
          }
        }

        if (i == l) {
          const int kj = k + j * norb_;
          blas::ax_plus_y_n(-1.0, fock_ebra_mat_->element_ptr(offset_, kj), size_, fock_fbra_->element_ptr(0, klij));
        }

        for (int n = 0; n != norb_; ++n) {
          const size_t ijkn = j * norb3 + i * norb2 + n * norb_ + k;
          for (size_t iJ = 0; iJ != size_; ++iJ)
            fock_fbra_->element(iJ, klij) -= ebra_->element(iJ, ijkn) * fock_->element(l, n);
        }
      }
  };
}


shared_ptr<Matrix> FCI::rdm2fderiv(const int target, shared_ptr<const Matrix> fock, shared_ptr<const Matrix> dmat) const {
  auto detex = make_shared<Determinants>(norb_, nelea_, neleb_, false, /*mute=*/true);
  cc_->set_det(detex);
  shared_ptr<Civec> cbra = cc_->data(target);

  const size_t norb2 = norb_ * norb_;
  const size_t norb4 = norb2 * norb2;

  // Fock-weighted 2RDM derivative construction is multipassed and parallelized:
  //  (1) When ndet > 10000, (ndet < 10000 -> so fast, almost no gain)
  //  and (2) When we have processes more than one
  //  OR  (3) When the number of words in <I|E_ij,kl|0> is larger than (10,10) case (635,040,000)
  const size_t ndet = cbra->det()->size();
  const size_t ijmax = 635040001;
  const size_t ijnum = ndet * norb4;
  const size_t npass = ((mpi__->size() * 2 > ((ijnum - 1)/ijmax + 1)) && (mpi__->size() != 1) && ndet > 10000) ? mpi__->size() * 2 : (ijnum - 1) / ijmax + 1;
  const size_t nsize = (ndet - 1) / npass + 1;

  // form [J|k+l|0] = <J|m+k+ln|0> f_mn (multipassing with <J| )
  auto fock_emat = make_shared<Matrix>(ndet, norb2);
  for (size_t ipass = 0; ipass != npass; ++ipass) {
    if (ipass % mpi__->size() != mpi__->rank()) continue;

    const size_t ioffset = ipass * nsize;
    const size_t isize = (ipass != (npass - 1)) ? nsize : ndet - ioffset;
    shared_ptr<Matrix> ebra;
    ebra = rdm2deriv_offset(target, ioffset, isize, dmat, /*parallel=*/false);
    for (size_t kl = 0; kl != norb2; ++kl) {
      for (size_t mn = 0; mn != norb2; ++mn) {
        const size_t n = mn / norb_;
        const size_t m = mn - n * norb_;
        const size_t klmn = kl * norb2 + mn;
        for (size_t iI = 0; iI != isize; ++iI)
          fock_emat->element(iI + ioffset, kl) += fock->element(m, n) * ebra->element(iI, klmn);
      }
    }
  }
  fock_emat->allreduce();

  return fock_emat;
}


tuple<shared_ptr<Matrix>,shared_ptr<Matrix>>
  FCI::rdm3deriv(const int target, shared_ptr<const Matrix> fock, const size_t offset, const size_t size, shared_ptr<const Matrix> dmat, shared_ptr<const Matrix> fock_emat) const {
#ifndef HAVE_MPI_H
  throw logic_error("FCI::rdm3deriv should not be called without MPI");
#endif
  auto detex = make_shared<Determinants>(norb_, nelea_, neleb_, false, /*mute=*/true);
  cc_->set_det(detex);
  shared_ptr<Civec> cbra = cc_->data(target);

  const size_t norb2 = norb_ * norb_;
  const size_t norb4 = norb2 * norb2;

  // then form [L|k+i+jl|0] <- <L|i+j|K>[K|k+l|0] + ...
  auto fock_fbra = make_shared<Matrix>(size, norb4, /*local=*/false);
  // Set ebra within the pass. This is 2RDM derivative
  auto ebra = rdm2deriv_offset(target, offset, size, dmat);

  // RDM3deriv contruction is task-base threaded
  TaskQueue<RDM3derivTask> task(norb2 * (norb2 + 1) / 2);
  for (int ij = 0; ij != norb2; ++ij) {
    for (int kl = ij; kl != norb2; ++kl) {
      if ((kl-ij) % mpi__->size() == mpi__->rank())
        task.emplace_back(ij, kl, fock_fbra, fock_emat, ebra, fock, cc_, norb_, size, offset);
    }
  }
  task.compute();
  fock_fbra->allreduce();

  for (size_t ij = 0; ij != norb2; ++ij)
    for (size_t kl = 0; kl != ij; ++kl) {
      const size_t klij = kl + ij * norb2;
      const size_t ijkl = ij + kl * norb2;
      for (size_t iJ = 0; iJ != size; ++iJ)
        fock_fbra->element(iJ, klij) = fock_fbra->element(iJ, ijkl);
    }

  return make_tuple(ebra, fock_fbra);
}

namespace {

// Add E_kl * input to the requested contiguous determinant slice. Alpha links
// give contiguous beta strings. Only the two boundary rows need partial beta bounds.
void add_excitation(const Determinants& det, const int k, const int l, size_t offset, size_t count,
                    const double* input, double* out) {
  const size_t lenb = det.lenb(), end = offset + count;
  for (const auto& link : det.phia(k,l)) {
    const size_t dest = size_t(link.source) * lenb;
    const size_t src = size_t(link.target) * lenb;
    const size_t first = max(dest, offset), last = min(dest + lenb, end);
    for (size_t d = first; d < last; ++d)
      out[d-offset] += link.sign * input[src + (d-dest)];
  }
  const auto& links = det.phib(k,l);
  for (size_t ia = offset/lenb; ia < (end+lenb-1)/lenb; ++ia) {
    const size_t base = ia*lenb;
    if (base >= offset && base+lenb <= end) {
      double* dest = out + (base-offset);
      for (const auto& link : links) dest[link.source] += link.sign * input[base+link.target];
    } else {
      for (const auto& link : links) {
        const size_t d = base + link.source;
        if (d >= offset && d < end) out[d-offset] += link.sign * input[base+link.target];
      }
    }
  }
}

} // namespace

void bagel::ci_deriv::project_columns(size_t rows, size_t cols, const double* matrix, size_t leading,
                                      const double* coeff, bool accumulate, double* out) {
  if (!rows) return;
  const size_t blas_limit = std::numeric_limits<int>::max();
  if (cols && rows <= blas_limit && cols <= blas_limit && leading <= blas_limit) {
    dgemv_("N", rows, cols, 1.0, matrix, leading, coeff, 1, accumulate ? 1.0 : 0.0, out, 1);
  } else {
    // LP64 BLAS cannot represent this leading dimension, even for a short slice.
    if (!accumulate) std::fill_n(out, rows, 0.0);
    for (size_t j = 0; j < cols; ++j) {
      const double* col = matrix + j*leading;
      for (size_t i = 0; i < rows; ++i) out[i] += col[i]*coeff[j];
    }
  }
}

std::shared_ptr<Matrix> bagel::ci_deriv::fock_projection(const Dvec& d1, const Matrix& fock) {
  const auto& det = *d1.det();
  const int n = det.norb(), npair = n*n;
  const size_t ndet = det.size();
  // D2_(kl,ij) = E_kl D1_ij - delta_(i,l) D1_kj. Pair exchange lets us
  // apply E_kl directly to sum_ij F_ij D1_ij, with only one vector of scratch.
  auto weighted = make_shared<VectorB>(ndet);
  project_columns(ndet, npair, d1.data(), ndet, fock.data(), false, weighted->data());
  auto result = make_shared<Matrix>(ndet, npair);
  const int ranks = mpi__->size(), rank = mpi__->rank();
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) if (!omp_in_parallel() && ndet*npair >= 16384)
#endif
  for (int p = rank; p < npair; p += ranks) {
    const int k = p % n, l = p / n;
    double* dest = result->element_ptr(0, p);
    add_excitation(det, k, l, 0, ndet, weighted->data(), dest);
    for (int j = 0; j < n; ++j) {
      const double w = fock.element(l,j);
      const double* src = d1.data() + size_t(k+j*n)*ndet;
      for (size_t d = 0; d < ndet; ++d) dest[d] -= w*src[d];
    }
  }
  if (ranks > 1) result->allreduce();
  return result;
}

pair<shared_ptr<Matrix>, shared_ptr<Matrix>>
bagel::ci_deriv::packed_derivatives(const Dvec& d1, size_t offset, size_t count, const Matrix& d2f, const Matrix& fock) {
  return packed_derivatives(d1, offset, count, d2f, fock, false);
}

pair<shared_ptr<Matrix>, shared_ptr<Matrix>>
bagel::ci_deriv::packed_derivatives(const Dvec& d1, size_t offset, size_t count, const Matrix& d2f, const Matrix& fock, bool fold_fock) {
  const auto& det = *d1.det();
  const size_t ndet = det.size();
  const int n = det.norb(), p = n*n, ntri = p*(p+1)/2;
  auto d2 = make_shared<Matrix>(count, ntri);
  auto d3f = make_shared<Matrix>(count, ntri);
  const int rank = mpi__->rank(), ranks = mpi__->size();

  // The next Fock correction needs D2 columns owned by other ranks, hence
  // the reduction between the two stages when a determinant pass is shared.
  for (int stage = 0; stage < 2; ++stage) {
    const double* input = stage ? d2f.data() : d1.data();
    Matrix& output = stage ? *d3f : *d2;
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic,1) if (!omp_in_parallel() && count*ntri >= 16384)
#endif
    for (int ij = 0; ij < p; ++ij) {
      const int i = ij%n, j = ij/n;
      const double* src = input + ij*ndet;
      for (int kl = ij+rank; kl < p; kl += ranks) {
        const int k = kl%n, l = kl/n;
        double* dest = output.element_ptr(0, pair_row(ij,p) + (kl-ij));
        add_excitation(det, k, l, offset, count, src, dest);
        if (i == l) {
          const double* correction = input + (k+j*n)*ndet + offset;
          for (size_t d = 0; d < count; ++d) dest[d] -= correction[d];
        }
        if (stage && !fold_fock) {
          for (int m = 0; m < n; ++m) {
            const double w = fock.element(l,m);
            const double* correction = d2->element_ptr(0, column(ij, k+m*n, p));
            for (size_t d = 0; d < count; ++d) dest[d] -= w*correction[d];
          }
        }
      }
    }
    if (ranks > 1) output.allreduce();
  }
  return {d2, d3f};
}
