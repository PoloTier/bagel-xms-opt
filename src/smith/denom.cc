//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: denom.cc
// Copyright (C) 2012 Quantum Simulation Technologies, Inc.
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

#include <bagel_config.h>
#ifdef COMPILE_SMITH

#include <src/smith/denom.h>
#include <src/smith/smith_opt_config.h>
#include <src/util/f77.h>
#include <src/util/parallel/mpi_interface.h>
#include <src/util/parallel/thread_budget.h>
#include <src/util/prim_op.h>
#include <algorithm>
#include <cmath>
#include <vector>

extern "C" void dsyevd_(const char*, const char*, const int*, double*, const int*,
                        double*, double*, const int*, int*, const int*, int*);

using namespace std;
using namespace bagel;
using namespace SMITH;
using namespace btas;

namespace {

bool dsyevd_inplace(double* a, const int ni, double* w) {
  int lwork = -1;
  int liwork = -1;
  int info = 0;
  double wq = 0.0;
  int iwq = 0;
  dsyevd_("V", "L", &ni, a, &ni, w, &wq, &lwork, &iwq, &liwork, &info);
  if (info != 0) return false;
  lwork = std::max(1, static_cast<int>(wq) + 1);
  liwork = std::max(1, iwq);
  std::vector<double> work(static_cast<size_t>(lwork));
  std::vector<int> iwork(static_cast<size_t>(liwork));
  dsyevd_("V", "L", &ni, a, &ni, w, work.data(), &lwork, iwork.data(), &liwork, &info);
  return (info == 0);
}

// Exact canonical orthogonalization + reduced-rank divide-and-conquer (dsyevd_) for real Denom_SSSR:
//   S = U_+ D_+ U_+^T (d_k > thresh), X = U_+ D_+^{-1/2} (n x r),
//   M_r = X^T W X = Q diag(eig_m) Q^T (r x r), Y = X Q (n x r),
//   shalf_out = [Y_neg^T ; 0_{(n-r) x n} ; Y_pos^T], denom_out = [eig_neg ; 0 ; eig_pos].
// Mathematically identical to S^{-1/2} W S^{-1/2} = V diag(denom) V^T, shalf = V^T S^{-1/2},
// while eliminating null-space noise and replacing two (n x n) dsyev_ calls with one (n x n) dsyevd_
// + one reduced (r x r) dsyevd_!
void solve_denom_job_exact(shared_ptr<Matrix>& shalf_ptr, const shared_ptr<Matrix>& work_ptr,
                           VectorB& denom_out, const size_t n, const double thresh) {
  if (n == 0) return;
  auto fallback = [&]() {
    Matrix s(n, n, true);
    Matrix w(n, n, true);
    std::copy_n(shalf_ptr->data(), n * n, s.data());
    std::copy_n(work_ptr->data(), n * n, w.data());
    s.inverse_half(thresh);
    Matrix tmp(s % w * s);
    tmp.diagonalize(denom_out);
    shalf_ptr = make_shared<Matrix>(tmp % s);
  };
  if (n < 32) {
    fallback();
    return;
  }

  const int ni = static_cast<int>(n);
  std::vector<double> s_buf(n * n);
  std::copy_n(shalf_ptr->data(), n * n, s_buf.data());
  std::vector<double> eig_s(n);
  if (!dsyevd_inplace(s_buf.data(), ni, eig_s.data())) {
    fallback();
    return;
  }

  std::vector<size_t> active;
  active.reserve(n);
  for (size_t k = 0; k < n; ++k) {
    if (eig_s[k] > thresh) active.push_back(k);
  }
  const size_t r = active.size();
  auto out_shalf = make_shared<Matrix>(n, n, true);
  out_shalf->zero();
  denom_out.zero();
  if (r == 0) {
    shalf_ptr = out_shalf;
    return;
  }

  // X = U_+ D_+^{-1/2}  (n x r)
  std::vector<double> X(n * r);
  for (size_t j = 0; j < r; ++j) {
    const size_t k = active[j];
    const double scale = 1.0 / std::sqrt(eig_s[k]);
    const double* src = s_buf.data() + k * n;
    double* dst = X.data() + j * n;
    for (size_t mu = 0; mu < n; ++mu) dst[mu] = scale * src[mu];
  }

  // WX = W * X (n x r), M_r = X^T * WX (r x r)
  const int ri = static_cast<int>(r);
  std::vector<double> WX(n * r);
  dgemm_("N", "N", ni, ri, ni, 1.0, work_ptr->data(), ni, X.data(), ni, 0.0, WX.data(), ni);
  std::vector<double> M_r(r * r);
  dgemm_("T", "N", ri, ri, ni, 1.0, X.data(), ni, WX.data(), ni, 0.0, M_r.data(), ri);
  for (size_t j = 0; j < r; ++j) {
    for (size_t i = 0; i < j; ++i) {
      const double sym = 0.5 * (M_r[i + r * j] + M_r[j + r * i]);
      M_r[i + r * j] = M_r[j + r * i] = sym;
    }
  }

  std::vector<double> eig_m(r);
  if (!dsyevd_inplace(M_r.data(), ri, eig_m.data())) {
    fallback();
    return;
  }

  // Y = X * Q  (n x r)
  std::vector<double> Y(n * r);
  dgemm_("N", "N", ni, ri, ri, 1.0, X.data(), ni, M_r.data(), ri, 0.0, Y.data(), ni);

  // Place active eigenpairs + (n - r) exact zero eigenvalues in ascending order
  size_t n_neg = 0;
  while (n_neg < r && eig_m[n_neg] < 0.0) ++n_neg;
  const size_t n_zero = n - r;
  for (size_t j = 0; j < n_neg; ++j) denom_out(j) = eig_m[j];
  for (size_t j = n_neg; j < r; ++j) denom_out(j + n_zero) = eig_m[j];

  double* out_data = out_shalf->data();
  for (size_t mu = 0; mu < n; ++mu) {
    double* col = out_data + mu * n;
    for (size_t j = 0; j < n_neg; ++j) col[j] = Y[mu + n * j];
    for (size_t j = n_neg; j < r; ++j) col[j + n_zero] = Y[mu + n * j];
  }
  shalf_ptr = out_shalf;
}

void solve_denom_job_exact(shared_ptr<ZMatrix>& shalf_ptr, const shared_ptr<ZMatrix>& work_ptr,
                           VectorB& denom_out, const size_t n, const double thresh) {
  if (n == 0) return;
  ZMatrix s(n, n, true);
  ZMatrix w(n, n, true);
  std::copy_n(shalf_ptr->data(), n * n, s.data());
  std::copy_n(work_ptr->data(), n * n, w.data());
  s.inverse_half(thresh);
  ZMatrix tmp(s % w * s);
  tmp.diagonalize(denom_out);
  shalf_ptr = make_shared<ZMatrix>(tmp % s);
}

}  // namespace

template<typename DataType>
Denom<DataType>::Denom(shared_ptr<const MatType> fock, const int nstates, const double th) : fock_(fock), thresh_(th), nstates_(nstates) {
  const size_t ndim = fock->mdim() * nstates;
  const size_t ndim2 = fock->mdim() * ndim;
  const size_t ndim3 = fock->mdim() * ndim2;
  const int fac2 = is_same<DataType,double>::value ? 2 : 1;

  dim_["x"] = ndim/nstates;
  dim_["h"] = ndim/nstates;
  dim_["xx"] = ndim2/nstates;
  dim_["hh"] = ndim2/nstates;
  dim_["xh"] = ndim2*fac2/nstates;
  dim_["xxh"] = ndim3/nstates;
  dim_["xhh"] = ndim3/nstates;
}

template<typename DataType>
Denom_SSSR<DataType>::Denom_SSSR(shared_ptr<const MatType> fock, const int nstates, const double th) : Denom<DataType>(fock, nstates, th) {
  denom_["x"] = vector<VectorB>();
  denom_["h"] = vector<VectorB>();
  denom_["xx"] = vector<VectorB>();
  denom_["hh"] = vector<VectorB>();
  denom_["xh"] = vector<VectorB>();
  denom_["xxh"] = vector<VectorB>();
  denom_["xhh"] = vector<VectorB>();

  shalf_["x"] = vector<shared_ptr<MatType>>();
  shalf_["h"] = vector<shared_ptr<MatType>>();
  shalf_["xx"] = vector<shared_ptr<MatType>>();
  shalf_["hh"] = vector<shared_ptr<MatType>>();
  shalf_["xh"] = vector<shared_ptr<MatType>>();
  shalf_["xxh"] = vector<shared_ptr<MatType>>();
  shalf_["xhh"] = vector<shared_ptr<MatType>>();

  work_["x"] = vector<shared_ptr<MatType>>();
  work_["h"] = vector<shared_ptr<MatType>>();
  work_["xx"] = vector<shared_ptr<MatType>>();
  work_["hh"] = vector<shared_ptr<MatType>>();
  work_["xh"] = vector<shared_ptr<MatType>>();
  work_["xxh"] = vector<shared_ptr<MatType>>();
  work_["xhh"] = vector<shared_ptr<MatType>>();

  for (int i = 0; i != nstates; ++i) {
    denom_["x"].emplace_back(dim_.at("x"));
    denom_["h"].emplace_back(dim_.at("h"));
    denom_["xx"].emplace_back(dim_.at("xx"));
    denom_["hh"].emplace_back(dim_.at("hh"));
    denom_["xh"].emplace_back(dim_.at("xh"));
    denom_["xxh"].emplace_back(dim_.at("xxh"));
    denom_["xhh"].emplace_back(dim_.at("xhh"));

    shalf_["x"].push_back(make_shared<MatType>(dim_.at("x"), dim_.at("x")));
    shalf_["h"].push_back(make_shared<MatType>(dim_.at("h"), dim_.at("h")));
    shalf_["xx"].push_back(make_shared<MatType>(dim_.at("xx"), dim_.at("xx")));
    shalf_["hh"].push_back(make_shared<MatType>(dim_.at("hh"), dim_.at("hh")));
    shalf_["xh"].push_back(make_shared<MatType>(dim_.at("xh"), dim_.at("xh")));
    shalf_["xxh"].push_back(make_shared<MatType>(dim_.at("xxh"), dim_.at("xxh")));
    shalf_["xhh"].push_back(make_shared<MatType>(dim_.at("xhh"), dim_.at("xhh")));

    work_["x"].push_back(make_shared<MatType>(dim_.at("x"), dim_.at("x")));
    work_["h"].push_back(make_shared<MatType>(dim_.at("h"), dim_.at("h")));
    work_["xx"].push_back(make_shared<MatType>(dim_.at("xx"), dim_.at("xx")));
    work_["hh"].push_back(make_shared<MatType>(dim_.at("hh"), dim_.at("hh")));
    work_["xh"].push_back(make_shared<MatType>(dim_.at("xh"), dim_.at("xh")));
    work_["xxh"].push_back(make_shared<MatType>(dim_.at("xxh"), dim_.at("xxh")));
    work_["xhh"].push_back(make_shared<MatType>(dim_.at("xhh"), dim_.at("xhh")));
  }
}


template<typename DataType>
Denom_MSMR<DataType>::Denom_MSMR(shared_ptr<const MatType> fock, const int nstates, const double th) : Denom<DataType>(fock, nstates, th) {
  const size_t ndim = fock->mdim() * nstates;
  const size_t ndim2 = fock->mdim() * ndim;
  const size_t ndim3 = fock->mdim() * ndim2;
  const int fac2 = is_same<DataType,double>::value ? 2 : 1;

  denom_["x"] = VectorB(ndim);
  denom_["h"] = VectorB(ndim);
  denom_["xx"] = VectorB(ndim2);
  denom_["hh"] = VectorB(ndim2);
  denom_["xh"] = VectorB(ndim2*fac2);
  denom_["xxh"] = VectorB(ndim3);
  denom_["xhh"] = VectorB(ndim3);

  shalf_["x"] = make_shared<MatType>(ndim, ndim);
  shalf_["h"] = make_shared<MatType>(ndim, ndim);
  shalf_["xx"] = make_shared<MatType>(ndim2, ndim2);
  shalf_["hh"] = make_shared<MatType>(ndim2, ndim2);
  shalf_["xh"] = make_shared<MatType>(ndim2*fac2, ndim2*fac2);
  shalf_["xxh"] = make_shared<MatType>(ndim3, ndim3);
  shalf_["xhh"] = make_shared<MatType>(ndim3, ndim3);

  work_["x"] = make_shared<MatType>(ndim, ndim);
  work_["h"] = make_shared<MatType>(ndim, ndim);
  work_["xx"] = make_shared<MatType>(ndim2, ndim2);
  work_["hh"] = make_shared<MatType>(ndim2, ndim2);
  work_["xh"] = make_shared<MatType>(ndim2*fac2, ndim2*fac2);
  work_["xxh"] = make_shared<MatType>(ndim3, ndim3);
  work_["xhh"] = make_shared<MatType>(ndim3, ndim3);
}


template<typename DataType>
void Denom<DataType>::append(const int jst, const int ist, shared_ptr<const RDM<1,DataType>> rdm1, shared_ptr<const RDM<2,DataType>> rdm2,
                                                           shared_ptr<const RDM<3,DataType>> rdm3, shared_ptr<const RDM<3,DataType>> rdm4f) {
  const size_t nact = rdm1->norb();
  { // x
    const size_t dim = dim_.at("x");
    this->set_sblock("x", jst, ist, *rdm1);

    MatType work2(dim, dim);
    auto rdm2v = group(group(*rdm2, 2,4),0,2);
    auto workv = group(work2, 0,2);
    contract(1.0, rdm2v, {0,1}, group(*fock_,0,2), {1}, 0.0, workv, {0});
    this->set_wblock("x", jst, ist, work2);

  } { // h
    const size_t dim  = dim_.at("h");
    auto shalf = make_shared<MatType>(dim, dim);
    const double fac2 = is_same<DataType,double>::value ? 2.0 : 1.0;
    if (jst == ist) {
      copy_n(rdm1->data(), rdm1->size(), shalf->data());
      if (is_same<DataType,complex<double>>::value)
        shalf = shalf->get_conjg();
      shalf->scale(-1.0);
      shalf->add_diag(fac2); //.. making hole 1RDM
    } else {
      blas::transpose(rdm1->data(), dim, dim, shalf->data());
      shalf->scale(-1.0);
    }
    this->set_sblock("h", jst, ist, *shalf);

    shared_ptr<RDM<2,DataType>> ovl = rdm2->clone();
    sort_indices<1,0,2,0,1,-1,1>(rdm2->data(), ovl->data(), nact, nact, nact*nact);

    for (int i = 0; i != nact; ++i)
      for (int j = 0; j != nact; ++j)
        for (int k = 0; k != nact; ++k) {
          // see Celani eq. A7
          ovl->element(k, i, j, i) +=        shalf->element(k,j);
          ovl->element(i, k, i, j) += -1.0  * rdm1->element(k,j);
          ovl->element(i, i, k, j) +=  fac2 * rdm1->element(k,j);
        }
    MatType work2(dim, dim);
    auto ovlv = group(group(*ovl,2,4),0,2);
    auto workv = group(work2, 0,2);
    contract(1.0, ovlv, {0,1}, group(*fock_,0,2), {1}, 0.0, workv, {0});
    this->set_wblock("h", jst, ist, work2);

  } { // "xx"
    const size_t dim  = dim_.at("xx");
    auto shalf = make_shared<MatType>(dim, dim);
    sort_indices<0,2,1,3,0,1,1,1>(rdm2->data(), shalf->data(), nact, nact, nact, nact);
    this->set_sblock("xx", jst, ist, *shalf);

    auto work2 = make_shared<MatType>(dim, dim);
    auto workv = group(*work2, 0,2);
    auto rdm3v = group(group(*rdm3,4,6),0,4);
    contract(1.0, rdm3v, {0,1},  group(*fock_,0,2), {1}, 0.0, workv, {0});
    auto work = make_shared<MatType>(dim, dim);
    sort_indices<0,2,1,3,0,1,1,1>(work2->data(), work->data(), nact, nact, nact, nact);
    this->set_wblock("xx", jst, ist, *work);

  } { // "hh"
    const size_t dim  = dim_.at("hh");
    shared_ptr<RDM<2,DataType>> shalf = rdm2->clone();
    sort_indices<1,3,0,2,0,1,1,1>(rdm2->data(), shalf->data(), nact, nact, nact, nact);
    const double fac = jst == ist ? 1.0 : 0.0;
    const double fac2 = is_same<DataType,double>::value ? 2.0 : 1.0;
    const double fac4 = is_same<DataType,double>::value ? 4.0 : 1.0;
    for (int i2 = 0; i2 != nact; ++i2)
      for (int i1 = 0; i1 != nact; ++i1) {
        shalf->element(i2, i1, i2, i1) +=  fac4 * fac;
        shalf->element(i2, i1, i1, i2) += -fac2 * fac;
        for (int i0 = 0; i0 != nact; ++i0) {
          shalf->element(i0, i1, i1, i2) +=         rdm1->element(i2, i0);
          shalf->element(i0, i1, i2, i1) += -fac2 * rdm1->element(i2, i0);
          shalf->element(i1, i0, i1, i2) += -fac2 * rdm1->element(i2, i0);
          shalf->element(i1, i0, i2, i1) +=         rdm1->element(i2, i0);
        }
      }
    auto sview = group(group(*shalf, 2,4),0,2);
    this->set_sblock("hh", jst, ist, sview);

    shared_ptr<RDM<3,DataType>> r3 = rdm3->clone();
    sort_indices<1,3,0,2,4,0,1,1,1>(rdm3->data(), r3->data(), nact, nact, nact, nact, nact*nact);
    for (int i2 = 0; i2 != nact; ++i2)
      for (int i3 = 0; i3 != nact; ++i3)
        for (int i4 = 0; i4 != nact; ++i4) {
          r3->element(i4, i2, i4, i3, i2, i3) +=  fac4 * fac;
          r3->element(i4, i2, i3, i4, i2, i3) += -fac2 * fac;
          r3->element(i4, i2, i2, i3, i4, i3) += -fac2 * fac;
          r3->element(i4, i2, i3, i2, i4, i3) +=  fac4 * fac;
          for (int i1 = 0; i1 != nact; ++i1) {
            r3->element(i1, i4, i4, i3, i2, i3) +=         rdm1->element(i2, i1);
            r3->element(i1, i4, i3, i4, i2, i3) += -fac2 * rdm1->element(i2, i1);
            r3->element(i1, i4, i3, i2, i4, i3) +=         rdm1->element(i2, i1);
            r3->element(i1, i4, i2, i3, i4, i3) += -fac2 * rdm1->element(i2, i1);
            r3->element(i1, i4, i1, i3, i2, i3) += -fac2 * rdm1->element(i2, i4);
            r3->element(i1, i2, i1, i4, i2, i3) += -fac2 * rdm1->element(i4, i3);
            r3->element(i4, i1, i3, i4, i2, i3) +=         rdm1->element(i2, i1);
            r3->element(i4, i1, i2, i4, i1, i3) +=         rdm1->element(i2, i3);
            r3->element(i2, i1, i3, i4, i2, i3) += -fac2 * rdm1->element(i4, i1);
            r3->element(i2, i1, i4, i3, i2, i3) +=         rdm1->element(i4, i1);
            r3->element(i2, i1, i1, i4, i2, i3) +=         rdm1->element(i4, i3);
            r3->element(i2, i1, i4, i1, i2, i3) += -fac2 * rdm1->element(i4, i3);
            r3->element(i4, i1, i4, i1, i2, i3) +=  fac4 * rdm1->element(i2, i3);
            r3->element(i4, i1, i1, i4, i2, i3) += -fac2 * rdm1->element(i2, i3);
            for (int i0 = 0; i0 != nact; ++i0) {
              r3->element(i0, i1, i3, i4, i2, i3) +=         rdm2->element(i2, i0, i4, i1);
              r3->element(i0, i1, i4, i3, i2, i3) +=         rdm2->element(i4, i0, i2, i1);
              r3->element(i0, i1, i1, i4, i2, i3) +=         rdm2->element(i4, i0, i2, i3);
              r3->element(i0, i1, i4, i1, i2, i3) += -fac2 * rdm2->element(i4, i0, i2, i3);
              r3->element(i0, i1, i2, i4, i1, i3) +=         rdm2->element(i2, i0, i4, i3);
              r3->element(i1, i0, i1, i4, i2, i3) += -fac2 * rdm2->element(i4, i0, i2, i3);
              r3->element(i1, i0, i4, i1, i2, i3) +=         rdm2->element(i4, i0, i2, i3);
              r3->element(i1, i0, i2, i4, i1, i3) +=         rdm2->element(i4, i0, i2, i3);
            }
          }
        }

    auto work2 = make_shared<MatType>(dim, dim);
    auto r3v = group(group(*r3, 4,6),0,4);
    auto workv = group(*work2, 0,2);
    contract(1.0, r3v, {0,1}, group(*fock_,0,2), {1}, 0.0, workv, {0});
    this->set_wblock("hh", jst, ist, *work2);

  } { // xh
    const size_t dim = dim_.at("xh");
    const size_t nsq = nact*nact;
    RDM<2,DataType> ovl1 = *rdm2;
    RDM<2,DataType> ovl4 = *rdm2;
    ovl1.scale(-1.0);

    const double fac2 = is_same<DataType,double>::value ? 2.0 : 1.0;
    for (int i = 0; i != nact; ++i)
      for (int j = 0; j != nact; ++j)
        for (int k = 0; k != nact; ++k) {
          ovl1.element(i, i, k, j) += fac2 * rdm1->element(k, j);
          ovl4.element(k, i, i, j) +=        rdm1->element(k, j);
        }

    MatType work(nsq, nsq);
    sort_indices<2,1,3,0,0,1,1,1>(ovl1.data(), work.data(), nact, nact, nact, nact);

    if (is_same<DataType,double>::value) {
      auto shalf = make_shared<MatType>(dim, dim);
      shalf->add_block(1.0, nsq, nsq, nsq, nsq, work);

      sort_indices<0,1,3,2,0,1,1,1>(ovl4.data(), work.data(), nact, nact, nact, nact);
      shalf->add_block(fac2, 0, 0, nsq, nsq, work);

      shalf->add_block(-1.0, nsq, 0, nsq, nsq, work);
      shalf->add_block(-1.0, 0, nsq, nsq, nsq, work);

      this->set_sblock("xh", jst, ist, *shalf);
    } else {
      this->set_sblock("xh", jst, ist, work);
    }

    shared_ptr<RDM<3,DataType>> d0 = rdm3->copy();
    shared_ptr<RDM<3,DataType>> d3 = is_same<DataType,double>::value ? rdm3->copy() : nullptr;
    d0->scale(-1.0);
    for (int i5 = 0; i5 != nact; ++i5)
      for (int i4 = 0; i4 != nact; ++i4)
        for (int i3 = 0; i3 != nact; ++i3) {
          if (is_same<DataType,double>::value) {
            blas::ax_plus_y_n(1.0, rdm2->element_ptr(0,0, i4, i5), nact*nact, d3->element_ptr(0,0, i3, i5, i4, i3));
            blas::ax_plus_y_n(1.0, rdm1->element_ptr(0, i5), nact, d3->element_ptr(0, i4, i3, i5, i4, i3));
          }
          for (int i2 = 0; i2 != nact; ++i2) {
            if (is_same<DataType,double>::value) {
              blas::ax_plus_y_n(1.0, rdm2->element_ptr(0, i5, i2, i3), nact, d3->element_ptr(0, i4, i4, i5, i2, i3));
              blas::ax_plus_y_n(1.0, rdm2->element_ptr(0, i3, i4, i5), nact, d3->element_ptr(0, i2, i4, i5, i2, i3));
            }
            d0->element(i3, i2, i4, i5, i2, i3) +=  fac2 * rdm1->element(i4, i5);
            blas::ax_plus_y_n(-1.0, rdm2->element_ptr(0, i3, i2, i5), nact, d0->element_ptr(0, i4, i2, i5, i4, i3));
            for (int i1 = 0; i1 != nact; ++i1) {
              d0->element(i3, i1, i4, i5, i2, i3) += -1.0  * rdm2->element(i2, i1, i4, i5);
              d0->element(i1, i1, i4, i5, i2, i3) +=  fac2 * rdm2->element(i2, i3, i4, i5);
            }
          }
        }

    MatType work2(nsq, nsq);

    auto d0v = group(group(*d0, 4,6),0,4);
    auto work2v = group(work2, 0,2);
    contract(1.0, d0v, {0,1}, group(*fock_,0,2), {1}, 0.0, work2v, {0});
    sort_indices<2,1,3,0,0,1,1,1>(work2.data(), work.data(), nact, nact, nact, nact);

    if (is_same<DataType,double>::value) {
      auto num = make_shared<MatType>(dim, dim);
      num->add_block(1.0, nsq, nsq, nsq, nsq, work);

      auto d3v = group(group(*d3, 4,6),0,4);
      contract(1.0, d3v, {0,1}, group(*fock_,0,2), {1}, 0.0, work2v, {0});
      sort_indices<0,1,3,2,0,1,1,1>(work2.data(), work.data(), nact, nact, nact, nact);
      num->add_block(fac2, 0, 0, nsq, nsq, work);

      num->add_block(-1.0, nsq, 0, nsq, nsq, work);
      num->add_block(-1.0, 0, nsq, nsq, nsq, work);

      this->set_wblock("xh", jst, ist, *num);
    } else {
      this->set_wblock("xh", jst, ist, work);
    }

  } { // xxh
    const size_t dim = dim_.at("xxh");
    shared_ptr<RDM<3,DataType>> ovl = rdm3->copy();
    for (int i5 = 0; i5 != nact; ++i5)
      for (int i0 = 0; i0 != nact; ++i0)
        for (int i4 = 0; i4 != nact; ++i4)
          for (int i3 = 0; i3 != nact; ++i3)
            blas::ax_plus_y_n(1.0, rdm2->element_ptr(0, i4, i0, i5), nact, ovl->element_ptr(0, i3, i3, i4, i0, i5));
    auto shalf = make_shared<MatType>(dim, dim);
    sort_indices<4,0,1,5,3,2,0,1,1,1>(ovl->data(), shalf->data(), nact, nact, nact, nact, nact, nact);
    this->set_sblock("xxh", jst, ist, *shalf);

    // TODO a littile of duplication. Maybe should merge with xhh below
    shared_ptr<RDM<3,DataType>> fr4 = rdm4f->copy();
    for (int i4 = 0; i4 != nact; ++i4)
      for (int i3 = 0; i3 != nact; ++i3) {
        const DataType f = fock_->element(i3, i4);
        for (int i7 = 0; i7 != nact; ++i7)
          for (int i0 = 0; i0 != nact; ++i0)
            for (int i6 = 0; i6 != nact; ++i6)
              blas::ax_plus_y_n(f, rdm2->element_ptr(0, i6, i0, i7), nact, fr4->element_ptr(0, i3, i4, i6, i0, i7));
      }
    // terms with frdm3(....) = rdm3(....ij) * f(i,j)
    {
      shared_ptr<RDM<2,DataType>> frdm3 = rdm2->clone();
      auto rdm3v = group(group(*rdm3,4,6),0,4);
      auto frdm3v = group(*frdm3,0,4);
      btas::contract(1.0, rdm3v, {0,1}, group(*fock_,0,2), {1}, 0.0, frdm3v, {0});
      for (int i7 = 0; i7 != nact; ++i7)
        for (int i0 = 0; i0 != nact; ++i0)
          for (int i6 = 0; i6 != nact; ++i6)
            for (int i5 = 0; i5 != nact; ++i5)
              blas::ax_plus_y_n(1.0, frdm3->element_ptr(0, i6, i0, i7), nact, fr4->element_ptr(0, i5, i5, i6, i0, i7));
    }
    // terms with grdm3(.....i) = rdm3(.....j) * f(i,j)
    {
      shared_ptr<RDM<3,DataType>> grdm3 = rdm3->clone();
      auto grdm3v = group(*grdm3,0,5);
      btas::contract(1.0, group(*rdm3,0,5), {0,1}, *fock_, {2,1}, 0.0, grdm3v, {0,2});
      sort_indices<1,0,1,1,1,1>(grdm3->data(), fr4->data(), nact*nact*nact*nact, nact*nact);
    }
    // terms with hrdm3(j.....) = rdm3(i.....) * f(i,j)
    {
      shared_ptr<RDM<3,DataType>> hrdm3 = rdm3->clone();
      auto hrdm3v = group(*hrdm3,1,6);
      btas::contract(1.0, group(*rdm3,1,6), {0,1}, *fock_, {0,2}, 0.0, hrdm3v, {2,1});
      sort_indices<1,0,2,1,1,1,1>(hrdm3->data(), fr4->data(), nact*nact, nact*nact, nact*nact);
    }
    auto fss = make_shared<MatType>(dim, dim);
    sort_indices<4,0,1,5,3,2,0,1,1,1>(fr4->data(), fss->data(), nact, nact, nact, nact, nact, nact);
    this->set_wblock("xxh", jst, ist, *fss);

  } { // xhh
    const size_t dim = dim_.at("xhh");
    shared_ptr<RDM<3,DataType>> ovl = rdm3->copy();
    ovl->scale(-1.0);
    const double fac2 = is_same<DataType,double>::value ? 2.0 : 1.0;
    for (int i5 = 0; i5 != nact; ++i5)
      for (int i4 = 0; i4 != nact; ++i4) {
        blas::ax_plus_y_n(-1.0, rdm2->element_ptr(0,0,0, i5), nact*nact*nact, ovl->element_ptr(0,0,0, i4, i4, i5));
        for (int i2 = 0; i2 != nact; ++i2) {
          blas::ax_plus_y_n(fac2, rdm2->element_ptr(0,0, i4, i5), nact*nact, ovl->element_ptr(0,0, i2, i2, i4, i5));
          blas::ax_plus_y_n(fac2, rdm1->element_ptr(0, i5), nact, ovl->element_ptr(0, i4, i2, i2, i4, i5));
          blas::ax_plus_y_n(-1.0, rdm1->element_ptr(0, i5), nact, ovl->element_ptr(0, i2, i2, i4, i4, i5));
          for (int i3 = 0; i3 != nact; ++i3) {
            blas::ax_plus_y_n(-1.0, rdm2->element_ptr(0, i5, i3, i2), nact, ovl->element_ptr(0, i4, i3, i2, i4, i5));
            blas::ax_plus_y_n(-1.0, rdm2->element_ptr(0, i2, i4, i5), nact, ovl->element_ptr(0, i3, i3, i2, i4, i5));
          }
        }
      }
    auto shalf = make_shared<MatType>(dim, dim);
    sort_indices<0,2,4,3,1,0,1,1,1>(ovl->data(), shalf->data(), nact*nact, nact, nact, nact, nact);
    this->set_sblock("xhh", jst, ist, *shalf);

    shared_ptr<RDM<3,DataType>> fr4 = rdm4f->copy();
    fr4->scale(-1.0);

    // terms with 1 or 2RDM intermediates
    {
      shared_ptr<RDM<2,DataType>> frdm3 = rdm2->clone();
      auto rdm3v = group(group(*rdm3,4,6),0,4);
      auto frdm3v = group(*frdm3,0,4);
      btas::contract(1.0, rdm3v, {0,1}, group(*fock_,0,2), {1}, 0.0, frdm3v, {0});

      shared_ptr<RDM<1,DataType>> frdm2 = rdm1->clone();
      auto rdm2v = group(group(*rdm2,2,4),0,2);
      auto frdm2v = group(*frdm2,0,2);
      btas::contract(1.0, rdm2v, {0,1}, group(*fock_,0,2), {1}, 0.0, frdm2v, {0});

      shared_ptr<RDM<2,DataType>> grdm2 = rdm2->clone();
      shared_ptr<RDM<2,DataType>> grdm2t = rdm2->clone();
      auto grdm2v = group(*grdm2,0,3);
      btas::contract(1.0, group(*rdm2,0,3), {0,1}, *fock_, {2,1}, 0.0, grdm2v, {0,2});
      sort_indices<1,0,0,1,1,1>(grdm2->data(), grdm2t->data(), nact*nact, nact*nact);

      shared_ptr<RDM<2,DataType>> hrdm2 = rdm2->clone();
      shared_ptr<RDM<2,DataType>> hrdm2t = rdm2->clone();
      auto hrdm2v = group(*hrdm2,1,4);
      btas::contract(1.0, group(*rdm2,1,4), {0,1}, *fock_, {0,2}, 0.0, hrdm2v, {2,1});
      sort_indices<1,0,0,1,1,1>(hrdm2->data(), hrdm2t->data(), nact*nact, nact*nact);

      for (int i7 = 0; i7 != nact; ++i7) {
        for (int i6 = 0; i6 != nact; ++i6) {
          blas::ax_plus_y_n(-1.0, grdm2t->element_ptr(0,0,0, i7), nact*nact*nact, fr4->element_ptr(0,0,0, i6, i6, i7));
          blas::ax_plus_y_n(-1.0, hrdm2t->element_ptr(0,0,0, i7), nact*nact*nact, fr4->element_ptr(0,0,0, i6, i6, i7));
          for (int i2 = 0; i2 != nact; ++i2) {
            blas::ax_plus_y_n(-1.0, frdm3->element_ptr(0,0, i6, i7), nact*nact, fr4->element_ptr(0,0, i6, i2, i2, i7));
            blas::ax_plus_y_n(fac2, frdm3->element_ptr(0,0, i6, i7), nact*nact, fr4->element_ptr(0,0, i2, i2, i6, i7));
            blas::ax_plus_y_n(fac2, frdm2->element_ptr(0, i7), nact, fr4->element_ptr(0, i6, i2, i2, i6, i7));
            blas::ax_plus_y_n(-1.0, frdm2->element_ptr(0, i7), nact, fr4->element_ptr(0, i2, i2, i6, i6, i7));
            blas::ax_plus_y_n(fac2, grdm2t->element_ptr(0,0, i6, i7), nact*nact, fr4->element_ptr(0,0, i2, i2, i6, i7));
            blas::ax_plus_y_n(fac2, hrdm2t->element_ptr(0,0, i6, i7), nact*nact, fr4->element_ptr(0,0, i2, i2, i6, i7));
            for (int i5 = 0; i5 != nact; ++i5) {
              blas::ax_plus_y_n(-1.0, frdm3->element_ptr(0, i7, i5, i2), nact, fr4->element_ptr(0, i6, i5, i2, i6, i7));
              blas::ax_plus_y_n(-1.0, frdm3->element_ptr(0, i2, i6, i7), nact, fr4->element_ptr(0, i5, i5, i2, i6, i7));
              blas::ax_plus_y_n(-1.0,  grdm2->element_ptr(0, i7, i2, i5), nact, fr4->element_ptr(0, i6, i2, i5, i6, i7));
              blas::ax_plus_y_n(-1.0, grdm2t->element_ptr(0, i5, i6, i7), nact, fr4->element_ptr(0, i2, i2, i5, i6, i7));
              blas::ax_plus_y_n(-1.0, hrdm2t->element_ptr(0, i7, i5, i2), nact, fr4->element_ptr(0, i6, i5, i2, i6, i7));
              blas::ax_plus_y_n(-1.0, hrdm2t->element_ptr(0, i2, i5, i7), nact, fr4->element_ptr(0, i6, i6, i2, i5, i7));
            }
          }
        }
      }
    }
    // terms with grdm3(.....i) = rdm3(.....j) * f(i,j)
    {
      shared_ptr<RDM<3,DataType>> grdm3 = rdm3->clone();
      auto grdm3v = group(*grdm3,0,5);
      btas::contract(1.0, group(*rdm3,0,5), {0,1}, *fock_, {2,1}, 0.0, grdm3v, {0,2});
      sort_indices<1,0,1,1,-1,1>(grdm3->data(), fr4->data(), nact*nact*nact*nact, nact*nact);
      sort_indices<0,2,1,1,1,-1,1>(grdm3->data(), fr4->data(), nact*nact, nact*nact, nact*nact);
    }
    // terms with hrdm3(j.....) = rdm3(i.....) * f(i,j)
    {
      shared_ptr<RDM<3,DataType>> hrdm3 = rdm3->clone();
      auto hrdm3v = group(*hrdm3,1,6);
      btas::contract(1.0, group(*rdm3,1,6), {0,1}, *fock_, {0,2}, 0.0, hrdm3v, {2,1});
      sort_indices<1,0,1,1,-1,1>(hrdm3->data(), fr4->data(), nact*nact, nact*nact*nact*nact);
      sort_indices<1,0,2,1,1,-1,1>(hrdm3->data(), fr4->data(), nact*nact, nact*nact, nact*nact);
    }

    for (int i4 = 0; i4 != nact; ++i4)
      for (int i3 = 0; i3 != nact; ++i3) {
        const DataType f = fock_->element(i3, i4);
        const DataType f2 = f * fac2;
        for (int i7 = 0; i7 != nact; ++i7) {
          blas::ax_plus_y_n(-f, rdm2->element_ptr(0,0,0, i7), nact*nact*nact, fr4->element_ptr(0,0,0, i3, i4, i7));
          for (int i6 = 0; i6 != nact; ++i6) {
            blas::ax_plus_y_n(f2, rdm2->element_ptr(0,0, i6, i7), nact*nact, fr4->element_ptr(0,0, i4, i3, i6, i7));
            blas::ax_plus_y_n(f2, rdm1->element_ptr(0, i7), nact, fr4->element_ptr(0, i6, i4, i3, i6, i7));
            blas::ax_plus_y_n(-f, rdm1->element_ptr(0, i7), nact, fr4->element_ptr(0, i6, i6, i3, i4, i7));
            blas::ax_plus_y_n(-f, rdm1->element_ptr(0, i7), nact, fr4->element_ptr(0, i3, i4, i6, i6, i7));
            blas::ax_plus_y_n(f2, rdm1->element_ptr(0, i7), nact, fr4->element_ptr(0, i3, i6, i6, i4, i7));
            for (int i2 = 0; i2 != nact; ++i2) {
              blas::ax_plus_y_n(-f, rdm2->element_ptr(0, i7, i6, i2), nact, fr4->element_ptr(0, i3, i6, i2, i4, i7));
              blas::ax_plus_y_n(-f, rdm2->element_ptr(0, i2, i6, i7), nact, fr4->element_ptr(0, i3, i4, i2, i6, i7));
            }
          }
        }
      }
    auto fss = make_shared<MatType>(dim, dim);
    sort_indices<0,2,4,3,1,0,1,1,1>(fr4->data(), fss->data(), nact*nact, nact, nact, nact, nact);
    this->set_wblock("xhh", jst, ist, *fss);
  }
}


template<typename DataType>
void Denom_MSMR<DataType>::compute() {
  {
    shalf_["x"]->inverse_half(thresh_);
    MatType tmp(*shalf_["x"] % *work_["x"] * *shalf_["x"]);
    tmp.diagonalize(denom_["x"]);
    shalf_["x"] = make_shared<MatType>(tmp % *shalf_["x"]);
  }
  {
    shalf_["h"]->inverse_half(thresh_);
    MatType tmp(*shalf_["h"] % *work_["h"] * *shalf_["h"]);
    tmp.diagonalize(denom_["h"]);
    shalf_["h"] = make_shared<MatType>(tmp % *shalf_["h"]);
  }
  {
    shalf_["xx"]->inverse_half(thresh_);
    MatType tmp(*shalf_["xx"] % *work_["xx"] * *shalf_["xx"]);
    tmp.diagonalize(denom_["xx"]);
    shalf_["xx"] = make_shared<MatType>(tmp % *shalf_["xx"]);
  }
  {
    shalf_["hh"]->inverse_half(thresh_);
    MatType tmp(*shalf_["hh"] % *work_["hh"] * *shalf_["hh"]);
    tmp.diagonalize(denom_["hh"]);
    shalf_["hh"] = make_shared<MatType>(tmp % *shalf_["hh"]);
  }
  {
    shalf_["xh"]->inverse_half(thresh_);
    MatType tmp(*shalf_["xh"] % *work_["xh"] * *shalf_["xh"]);
    tmp.diagonalize(denom_["xh"]);
    shalf_["xh"] = make_shared<MatType>(tmp % *shalf_["xh"]);
  }
  {
    shalf_["xxh"]->inverse_half(thresh_);
    MatType tmp(*shalf_["xxh"] % *work_["xxh"] * *shalf_["xxh"]);
    tmp.diagonalize(denom_["xxh"]);
    shalf_["xxh"] = make_shared<MatType>(tmp % *shalf_["xxh"]);
  }
  {
    shalf_["xhh"]->inverse_half(thresh_);
    MatType tmp(*shalf_["xhh"] % *work_["xhh"] * *shalf_["xhh"]);
    tmp.diagonalize(denom_["xhh"]);
    shalf_["xhh"] = make_shared<MatType>(tmp % *shalf_["xhh"]);
  }
  work_ = decltype(work_)();
}



template<typename DataType>
void Denom_SSSR<DataType>::compute() {
  const auto& opt_cfg = ::bagel::smith_opt::active_config();
  const bool use_par = ::bagel::smith_opt::can_parallel_local_states(opt_cfg, static_cast<int>(nstates_) * 7);
  if (use_par) {
    struct DenomJob {
      shared_ptr<MatType>* shalf;
      shared_ptr<MatType>* work;
      VectorB* denom;
      size_t dim;
    };
    auto solve_job = [this](DenomJob& job) {
      solve_denom_job_exact(*job.shalf, *job.work, *job.denom, job.dim, thresh_);
    };

    // Split heavy nact^3 sectors ("xxh", "xhh") from light sectors ("xh", "xx", "hh", "x", "h")
    // so heavy eigenproblems launch FIRST (LPT) with optimal 1-wave nested MKL threading
    // (e.g. 16x2 on 32c for SA8, 10x3 for SA5, 4x8 for SA2) instead of leaving cores idle on tail.
    const char* heavy_keys[2] = {"xxh", "xhh"};
    const char* light_keys[5] = {"xh", "xx", "hh", "x", "h"};
    vector<DenomJob> heavy_jobs, light_jobs;
    heavy_jobs.reserve(static_cast<size_t>(nstates_) * 2);
    light_jobs.reserve(static_cast<size_t>(nstates_) * 5);
    size_t heavy_max_dim = 0, light_max_dim = 0;
    for (int k = 0; k < 2; ++k) {
      auto& sv = shalf_.at(heavy_keys[k]);
      auto& wv = work_.at(heavy_keys[k]);
      auto& dv = denom_.at(heavy_keys[k]);
      const size_t dim = dim_.at(heavy_keys[k]);
      if (dim > heavy_max_dim) heavy_max_dim = dim;
      for (size_t ist = 0; ist < nstates_; ++ist)
        heavy_jobs.push_back(DenomJob{&sv[ist], &wv[ist], &dv[ist], dim});
    }
    for (int k = 0; k < 5; ++k) {
      auto& sv = shalf_.at(light_keys[k]);
      auto& wv = work_.at(light_keys[k]);
      auto& dv = denom_.at(light_keys[k]);
      const size_t dim = dim_.at(light_keys[k]);
      if (dim > light_max_dim) light_max_dim = dim;
      for (size_t ist = 0; ist < nstates_; ++ist)
        light_jobs.push_back(DenomJob{&sv[ist], &wv[ist], &dv[ist], dim});
    }

    const int total_p = ::bagel::thread_budget::total_threads();
    auto run_group = [&](vector<DenomJob>& jobs, const size_t max_dim) {
      if (jobs.empty()) return;
      const size_t worker_bytes = 5ull * max_dim * max_dim * sizeof(DataType) + 4ull * 1024ull * 1024ull;
      const size_t budget_bytes = ::bagel::smith_opt::state_memory_budget_bytes(
          opt_cfg, ::bagel::smith_opt::StateMemoryPhase::Denom, worker_bytes);
      const auto sched = ::bagel::thread_budget::choose_state_schedule(
          static_cast<int>(jobs.size()), total_p, worker_bytes, budget_bytes,
          opt_cfg.state_teams, opt_cfg.state_inner_threads);
      if (sched.outer_teams > 1) {
        ::bagel::thread_budget::ScopedNestedBudget nested(sched.outer_teams, sched.inner_threads);
        ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
        #pragma omp parallel num_threads(sched.outer_teams) proc_bind(spread)
#endif
        {
          ::bagel::thread_budget::ScopedWorkerBudget wb(sched.inner_threads);
#ifdef _OPENMP
          #pragma omp for schedule(dynamic, 1)
#endif
          for (int idx = 0; idx < static_cast<int>(jobs.size()); ++idx) {
            if (exc.has_exception()) continue;
            exc.run([&]() { solve_job(jobs[idx]); });
          }
        }
        exc.rethrow_if_any();
      } else {
        for (size_t idx = 0; idx < jobs.size(); ++idx)
          solve_job(jobs[idx]);
      }
    };

    run_group(heavy_jobs, heavy_max_dim);
    run_group(light_jobs, light_max_dim);
    work_ = decltype(work_)();
    return;
  }
  for (int ist = 0; ist != nstates_; ++ist) {
    shalf_["x"][ist]->inverse_half(thresh_);
    MatType tmp(*shalf_["x"][ist] % *work_["x"][ist] * *shalf_["x"][ist]);
    tmp.diagonalize(denom_["x"][ist]);
    shalf_["x"][ist] = make_shared<MatType>(tmp % *shalf_["x"][ist]);
  }
  for (int ist = 0; ist != nstates_; ++ist) {
    shalf_["h"][ist]->inverse_half(thresh_);
    MatType tmp(*shalf_["h"][ist] % *work_["h"][ist] * *shalf_["h"][ist]);
    tmp.diagonalize(denom_["h"][ist]);
    shalf_["h"][ist] = make_shared<MatType>(tmp % *shalf_["h"][ist]);
  }
  for (int ist = 0; ist != nstates_; ++ist) {
    shalf_["xx"][ist]->inverse_half(thresh_);
    MatType tmp(*shalf_["xx"][ist] % *work_["xx"][ist] * *shalf_["xx"][ist]);
    tmp.diagonalize(denom_["xx"][ist]);
    shalf_["xx"][ist] = make_shared<MatType>(tmp % *shalf_["xx"][ist]);
  }
  for (int ist = 0; ist != nstates_; ++ist) {
    shalf_["hh"][ist]->inverse_half(thresh_);
    MatType tmp(*shalf_["hh"][ist] % *work_["hh"][ist] * *shalf_["hh"][ist]);
    tmp.diagonalize(denom_["hh"][ist]);
    shalf_["hh"][ist] = make_shared<MatType>(tmp % *shalf_["hh"][ist]);
  }
  for (int ist = 0; ist != nstates_; ++ist) {
    shalf_["xh"][ist]->inverse_half(thresh_);
    MatType tmp(*shalf_["xh"][ist] % *work_["xh"][ist] * *shalf_["xh"][ist]);
    tmp.diagonalize(denom_["xh"][ist]);
    shalf_["xh"][ist] = make_shared<MatType>(tmp % *shalf_["xh"][ist]);
  }
  for (int ist = 0; ist != nstates_; ++ist) {
    shalf_["xxh"][ist]->inverse_half(thresh_);
    MatType tmp(*shalf_["xxh"][ist] % *work_["xxh"][ist] * *shalf_["xxh"][ist]);
    tmp.diagonalize(denom_["xxh"][ist]);
    shalf_["xxh"][ist] = make_shared<MatType>(tmp % *shalf_["xxh"][ist]);
  }
  for (int ist = 0; ist != nstates_; ++ist) {
    shalf_["xhh"][ist]->inverse_half(thresh_);
    MatType tmp(*shalf_["xhh"][ist] % *work_["xhh"][ist] * *shalf_["xhh"][ist]);
    tmp.diagonalize(denom_["xhh"][ist]);
    shalf_["xhh"][ist] = make_shared<MatType>(tmp % *shalf_["xhh"][ist]);
  }
  work_ = decltype(work_)();
}


/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// explict instantiation at the end of the file
template class bagel::SMITH::Denom<double>;
template class bagel::SMITH::Denom<complex<double>>;
template class bagel::SMITH::Denom_MSMR<double>;
template class bagel::SMITH::Denom_MSMR<complex<double>>;
template class bagel::SMITH::Denom_SSSR<double>;
template class bagel::SMITH::Denom_SSSR<complex<double>>;
/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#endif
