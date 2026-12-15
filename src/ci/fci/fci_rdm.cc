//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: fci_rdm.cc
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


#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <src/ci/fci/fci.h>
#include <src/ci/fci/ci_deriv_pairs.h>
#include <src/ci/fci/rdm4_vjp.h>
#include <src/ci/fci/native_csf/native_context.h>
#include <src/util/prim_op.h>
#include <src/util/math/algo.h>
#include <src/wfn/rdm.h>
#if defined(_OPENMP) && defined(HAVE_MKL_H)
#include <chrono>
#include <iomanip>
#include <sstream>
#include <src/ci/fci/rdm_outer_gram.h>
#include <src/util/parallel/resources.h>
#endif

// BLAS rank-k update for a real, symmetric, determinant-space Gram matrix.
extern "C" void dsyrk_(const char*, const char*, const int*, const int*, const double*,
                       const double*, const int*, const double*, double*, const int*);

using namespace std;
using namespace bagel;

namespace {

shared_ptr<const csf_rdm4::Table> native_rdm_table(const shared_ptr<const PTree>& input, const Determinants& d) {
  string path;
  if (const auto* ctx=native_csf::current()) path=ctx->table_path;
  else if (input && native_csf::requested(input)) path=input->get<string>("csf_table");
  if (path.empty()) return nullptr;
  if (mpi__->size()!=1) throw invalid_argument("native CSF RDM requires a single MPI rank");
  return csf_rdm4::load(path.c_str(),d.norb(),d.nelea(),d.neleb(),d.size());
}

// The public BAGEL CIWfn archive stores determinant coordinates. Import a
// column at that boundary; every excitation below acts directly on CSFs.
vector<double> reference_singles(const csf_rdm4::Table& table,const Civec& state,vector<double>& c) {
  c.resize(table.ncsf());
  table.compress(state.data(),c.data());
  vector<double> ordered;
  table.first(c,ordered);
  return ordered;
}

tuple<shared_ptr<RDM<1>>,shared_ptr<RDM<2>>> reference_rdm12(const csf_rdm4::Table& table,
      const Civec& bra,const Civec& ket) {
  const int n=table.norb(), p=n*n, rows=table.ncsf();
  vector<double> cbra,cket,ket_singles;
  const auto bra_singles=reference_singles(table,bra,cbra);
  if (&bra!=&ket) ket_singles=reference_singles(table,ket,cket);
  const auto& singles=&bra==&ket ? bra_singles : ket_singles;
  auto one=make_shared<RDM<1>>(n);
  auto two=make_shared<RDM<2>>(n);
  Matrix gram(p,p,true);
  dgemv_("T",rows,p,1.0,singles.data(),rows,cbra.data(),1,0.0,one->data(),1);
  dgemm_("T","N",p,p,rows,1.0,bra_singles.data(),rows,singles.data(),rows,0.0,gram.data(),p);
  for(int l=0;l<n;++l) for(int k=0;k<n;++k)
    for(int j=0;j<n;++j) for(int i=0;i<n;++i)
      two->element(i,j,k,l)=gram.element(j+i*n,k+l*n)-(j==k ? one->element(i,l) : 0.0);
  return make_tuple(one,two);
}

size_t csf_rdm_slab(size_t rows,size_t columns,size_t requested=0) {
  const size_t budget=192ull*1024*1024/sizeof(double);
  const size_t cap=max<size_t>(1,budget/columns);
  return min(rows,requested ? min(cap,requested) : cap);
}

// B_{ab}(C) is the pair-symmetric, normal-ordered double excitation.  Build
// it once per bra and row slab.  Every ket contributes [D(K), F(K)] where
// F_kl = E_kl sum_ij(f_ij D_ij) - sum_j f_lj D_kj.
void csf_rdm34f_grams(const csf_rdm4::Table& table,const Dvec& ci,int bra,
                      const vector<int>& kets,const Matrix& fock,size_t requested,
                      size_t* slabs,Matrix& grams) {
  const int n=table.norb(),p=n*n, rows=table.ncsf(),half=grams.ndim(), columns=grams.mdim();
  vector<double> c, weighted(rows), fsingles, singles;
  const auto dbra=reference_singles(table,*ci.data(bra),c);
  Matrix rhs(rows,columns,true);
  for(size_t s=0;s<kets.size();++s){
    if (kets[s]!=bra) singles=reference_singles(table,*ci.data(kets[s]),c);
    const auto& d=kets[s]==bra ? dbra : singles;
    double* first=rhs.element_ptr(0,2*s*p);
    copy_n(d.data(),d.size(),first);
    dgemv_("N",rows,p,1.0,d.data(),rows,fock.data(),1,0.0,weighted.data(),1);
    table.first(weighted,fsingles);
    for(int l=0;l<n;++l)for(int k=0;k<n;++k){
      double* dest=first+size_t(rows)*(p+k+l*n);
      copy_n(fsingles.data()+size_t(rows)*(k+l*n),rows,dest);
      for(int j=0;j<n;++j)
        blas::ax_plus_y_n(-fock.element(l,j),d.data()+size_t(rows)*(k+j*n),rows,dest);
    }
  }
  const size_t tile=csf_rdm_slab(rows,half,requested);
  for(size_t offset=0;offset<size_t(rows);offset+=tile){
    const int count=min(tile,size_t(rows)-offset);
    Matrix e(count,half,true);
    table.double_slab(dbra,offset,count,e.data());
    dgemm_("T","N",half,columns,count,1.0,e.data(),count,rhs.data()+offset,rows,
           offset ? 1.0 : 0.0,grams.data(),half);
    if (slabs) ++*slabs;
  }
}
}

FCI_bare::FCI_bare(shared_ptr<const CIWfn> ci) {
  print_thresh_ = 1.0e-8;
  nelea_ = ci->det()->nelea();
  neleb_ = ci->det()->neleb();
  ncore_ = ci->ncore();
  norb_  = ci->nact();
  nstate_ = ci->nstates();
  energy_ = ci->energies();
  cc_ = ci->civectors() ? ci->civectors()->copy() : nullptr;
  det_ = ci->det();
  rdm1_ = make_shared<VecRDM<1>>();
  rdm2_ = make_shared<VecRDM<2>>();
}


void FCI::compute_rdm12() {
  // Needs initialization here because we use daxpy.
  // For nstate_ == 1, rdm1_av_ = rdm1_->at(0).
  if (rdm1_av_ == nullptr && nstate_ > 1) {
    rdm1_av_ = make_shared<RDM<1>>(norb_);
    rdm2_av_ = make_shared<RDM<2>>(norb_);
  } else if (nstate_ > 1) {
    rdm1_av_->zero();
    rdm2_av_->zero();
  }
  // we need expanded lists
  if (!native_rdm_table(idata_,*det_)) {
    auto detex=make_shared<Determinants>(norb_,nelea_,neleb_,false,true);
    cc_->set_det(detex);
  }
  for (int i = 0; i != nstate_; ++i)
    compute_rdm12(i, i);

  // calculate state averaged RDMs
  if (nstate_ != 1) {
    for (int ist = 0; ist != nstate_; ++ist) {
      rdm1_av_->ax_plus_y(weight_[ist], rdm1_->at(ist));
      rdm2_av_->ax_plus_y(weight_[ist], rdm2_->at(ist));
    }
  } else {
    rdm1_av_ = rdm1_->at(0,0);
    rdm2_av_ = rdm2_->at(0,0);
  }

  cc_->set_det(det_);
}


void FCI::compute_rdm12(const int ist, const int jst) {
  if (auto table=native_rdm_table(idata_,*det_)) {
    const auto densities=reference_rdm12(*table,*cc_->data(ist),*cc_->data(jst));
    rdm1_->emplace(ist,jst,get<0>(densities));
    rdm2_->emplace(ist,jst,get<1>(densities));
    return;
  }
  if (det_->compress()) {
    auto detex = make_shared<Determinants>(norb_, nelea_, neleb_, false, /*mute=*/true);
    cc_->set_det(detex);
  }

  shared_ptr<Civec> ccbra = cc_->data(ist);
  shared_ptr<Civec> ccket = cc_->data(jst);

  shared_ptr<RDM<1>> rdm1;
  shared_ptr<RDM<2>> rdm2;
  tie(rdm1, rdm2) = compute_rdm12_from_civec(ccbra, ccket);

  // setting to private members.
  rdm1_->emplace(ist, jst, rdm1);
  rdm2_->emplace(ist, jst, rdm2);

  cc_->set_det(det_);
}


tuple<shared_ptr<RDM<1>>, shared_ptr<RDM<2>>>
  FCI::compute_rdm12_from_civec(shared_ptr<const Civec> cbra, shared_ptr<const Civec> cket) const {

  // since we consider here number conserving operators...
  auto dbra = make_shared<Dvec>(cbra->det(), norb_*norb_);
  sigma_2a1(cbra, dbra);
  sigma_2a2(cbra, dbra);

  shared_ptr<Dvec> dket;
  // if bra and ket vectors are different, we need to form Sigma for ket as well.
  if (cbra != cket) {
    dket = make_shared<Dvec>(cket->det(), norb_*norb_);
    sigma_2a1(cket, dket);
    sigma_2a2(cket, dket);
  } else {
    dket = dbra;
  }

  return compute_rdm12_last_step(dbra, dket, cbra);
}


tuple<shared_ptr<RDM<1>>, shared_ptr<RDM<2>>>
FCI::compute_rdm12_last_step(shared_ptr<const Dvec> dbra, shared_ptr<const Dvec> dket, shared_ptr<const Civec> cibra) const {

  const int nri = cibra->asize()*cibra->lenb();

  // 1RDM c^dagger <I|\hat{E}|0>
  // 2RDM \sum_I <0|\hat{E}|I> <I|\hat{E}|0>
  auto rdm1 = make_shared<RDM<1>>(norb_);
  auto rdm2 = make_shared<RDM<2>>(norb_);
  {
    auto cibra_data = make_shared<VectorB>(nri);
    copy_n(cibra->data(), nri, cibra_data->data());

    auto dketv = btas::group(*dket,0,2);
    auto rdm1t = btas::group(*rdm1,0,2);
    btas::contract(1.0, dketv, {0,1}, *cibra_data, {0}, 0.0, rdm1t, {1});

    auto dbrav = btas::group(*dbra,0,2);
    auto rdm2t = group(group(*rdm2, 2,4), 0,2);
    btas::contract(1.0, dbrav, {1,0}, dketv, {1,2}, 0.0, rdm2t, {0,2});
  }

  // sorting... a bit stupid but cheap anyway
  // This is since we transpose operator pairs in dgemm - cheaper to do so after dgemm (usually Nconfig >> norb_**2).
  unique_ptr<double[]> buf(new double[norb_*norb_]);
  for (int i = 0; i != norb_; ++i) {
    for (int k = 0; k != norb_; ++k) {
      copy_n(&rdm2->element(0,0,k,i), norb_*norb_, buf.get());
      blas::transpose(buf.get(), norb_, norb_, rdm2->element_ptr(0,0,k,i));
    }
  }

  // put in diagonal into 2RDM
  // Gamma{i+ k+ l j} = Gamma{i+ j k+ l} - delta_jk Gamma{i+ l}
  for (int i = 0; i != norb_; ++i)
    for (int k = 0; k != norb_; ++k)
      for (int j = 0; j != norb_; ++j)
        rdm2->element(j,k,k,i) -= rdm1->element(j,i);

  return tie(rdm1, rdm2);
}


tuple<shared_ptr<RDM<1>>, shared_ptr<RDM<2>>>
FCI::compute_rdm12_av_from_dvec(shared_ptr<const Dvec> dbra, shared_ptr<const Dvec> dket, shared_ptr<const Determinants> o) const {

  if (o != nullptr) {
    dbra->set_det(o);
    dket->set_det(o);
  }

  auto rdm1 = make_shared<RDM<1>>(norb_);
  auto rdm2 = make_shared<RDM<2>>(norb_);

  assert(dbra->ij() == dket->ij() && dbra->det() == dket->det());

  for (int i = 0; i != dbra->ij(); ++i) {
    shared_ptr<RDM<1>> r1;
    shared_ptr<RDM<2>> r2;
    tie(r1, r2) = compute_rdm12_from_civec(dbra->data(i), dket->data(i));
    rdm1->ax_plus_y(weight_[i], r1);
    rdm2->ax_plus_y(weight_[i], r2);
  }

  if (o != nullptr) {
    dbra->set_det(det_);
    dket->set_det(det_);
  }

  return tie(rdm1, rdm2);
}

namespace {

// Columns contain (ij,kl) with ij <= kl, in the order of the original triangular loops.
size_t pair_row(const size_t ij, const size_t npair) {
  return ij * (2 * npair - ij + 1) / 2;
}

// Apply E_kl to a full CI-space input and add its contiguous determinant slice to out.
// Alpha links stream beta rows. Only the two boundary beta rows need bounds checks.
void add_orbital_excitation(const Determinants& det, const int k, const int l, const size_t offset,
                            const size_t count, const double* input, double* out) {
  const size_t lenb = det.lenb(), end = offset + count;
  for (const auto& link : det.phia(k,l)) {
    const size_t dest = size_t(link.source) * lenb;
    const size_t src = size_t(link.target) * lenb;
    const size_t first = max(dest, offset), last = min(dest + lenb, end);
    for (size_t d = first; d < last; ++d)
      out[d-offset] += link.sign * input[src + (d-dest)];
  }
  const auto& links = det.phib(k,l);
  for (size_t ia = offset/lenb; ia <= (end-1)/lenb; ++ia) {
    const size_t base = ia*lenb;
    if (base >= offset && base+lenb <= end) {
      double* dest = out + (base-offset);
      for (const auto& link : links)
        dest[link.source] += link.sign * input[base+link.target];
    } else {
      for (const auto& link : links) {
        const size_t d = base + link.source;
        if (d >= offset && d < end) out[d-offset] += link.sign * input[base+link.target];
      }
    }
  }
}

template<bool ClearColumns>
void make_evec_half(const Dvec& d, double* e, const size_t count, const size_t offset) {
  const auto det = d.det();
  const int norb = det->norb();
  const int npair = norb * norb;
  // Each ij owns all the output columns (ij,kl). No inter-thread reductions.
#ifdef _OPENMP
  #pragma omp parallel for schedule(dynamic,1) if (!omp_in_parallel() && count * npair >= 16384)
#endif
  for (int ij = 0; ij < npair; ++ij) {
    const double* input = d.data(ij)->data();
    size_t col = pair_row(ij, npair);
    for (int kl = ij; kl < npair; ++kl, ++col) {
      const int k = kl % norb;
      const int l = kl / norb;
      double* output = e + count*col;
      if (ClearColumns) fill_n(output,count,0.0);
      add_orbital_excitation(*det, k, l, offset, count, input, output);
      if (ij % norb == l) {
        const double* correction = d.data(k + (ij / norb) * norb)->data() + offset;
        for (size_t j = 0; j < count; ++j)
          output[j] -= correction[j];
      }
    }
  }
}

void make_evec_half(const Dvec& d, Matrix& e, const size_t offset) {
  make_evec_half<false>(d,e.data(),e.ndim(),offset);
}

// F[D,p] = sum_q E_half[D,{p,q}] f[q]. Accumulate a tile of determinants into a
// single output column directly from the packed pair matrix.
void contract_packed_fock(const Matrix& e, const Matrix& fock, Matrix& result) {
  const size_t npair = result.mdim();
  const size_t count = result.ndim();
  constexpr size_t tile = 512;
#ifdef _OPENMP
  #pragma omp parallel for collapse(2) schedule(static) if (!omp_in_parallel() && count * npair >= 16384)
#endif
  for (size_t p = 0; p < npair; ++p) {
    for (size_t first = 0; first < count; first += tile) {
      const size_t len = min(tile, count - first);
      double* out = result.element_ptr(first, p);
      fill_n(out, len, 0.0);
      for (size_t q = 0; q < npair; ++q) {
        const size_t lo = min(p,q);
        const size_t col = pair_row(lo, npair) + max(p,q) - lo;
        const double* in = e.element_ptr(first, col);
        const double weight = fock.data()[q];
#ifdef _OPENMP
        #pragma omp simd
#endif
        for (size_t d = 0; d < len; ++d)
          out[d] += weight * in[d];
      }
    }
  }
}

// The excitation columns of a Dvec are contiguous and spaced by the full determinant count.
// Multiply a determinant slice without copying it into an isize-by-npair matrix.
void add_third_gram(const Dvec& bra, const Matrix& ket, const size_t offset, const double beta, Matrix& gram) {
  const size_t ndet = bra.lena() * bra.lenb();
  const int npair = gram.ndim(), nhalf = ket.mdim(), count = ket.ndim();
  if (ndet <= static_cast<size_t>(numeric_limits<int>::max())) {
    dgemm_("T", "N", npair, nhalf, count, 1.0, bra.data() + offset, ndet, ket.data(), count,
           beta, gram.data(), npair);
  } else {
    // LP64 BLAS cannot encode this leading dimension, but each determinant slice still fits.
    for (int p = 0; p < npair; ++p)
      dgemm_("T", "N", 1, nhalf, count, 1.0, bra.data(p)->data() + offset, count, ket.data(), count,
             beta, gram.data() + p, npair);
  }
}

vector<size_t> packed_pairs(const vector<size_t>& order) {
  const size_t npair = order.size();
  vector<size_t> result(npair * npair);
  for (size_t b = 0; b < npair; ++b)
    for (size_t a = 0; a < npair; ++a) {
      const size_t lo = min(order[a], order[b]);
      result[a + npair*b] = pair_row(lo, npair) + max(order[a], order[b]) - lo;
    }
  return result;
}

// Embed the pair interchange and the two bra operator transposes in the lookup maps.
// Every output column owns its writes. The Gram has already been summed over passes and ranks.
template<bool Transposed>
void expand_gram(const double* gram, const size_t leading, const vector<size_t>& rows,
                 const vector<size_t>& cols, double* out) {
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) if (!omp_in_parallel() && rows.size() * cols.size() >= 32768)
#endif
  for (size_t j = 0; j < cols.size(); ++j) {
    const double* in = gram + (Transposed ? cols[j] : cols[j]*leading);
    double* col = out + j * rows.size();
    for (size_t i = 0; i < rows.size(); ++i)
      col[i] = in[Transposed ? rows[i]*leading : rows[i]];
  }
}

void expand_gram(const Matrix& gram, const vector<size_t>& rows, const vector<size_t>& cols, double* out) {
  expand_gram<false>(gram.data(), gram.ndim(), rows, cols, out);
}

// Eq. 49 of Werner (JCP 89, 5803). Reverse the orbital pairs in the raw
// three-body Gram and its two normal-order corrections together when it came from the opposite state pair.
void normal_order_rdm3(const RDM<2>& rdm2, RDM<3>& rdm3, const bool reversed) {
  const int n = rdm3.norb();
#ifdef _OPENMP
  #pragma omp parallel for collapse(2) schedule(static) if (!omp_in_parallel() && n >= 6)
#endif
  for (int i0 = 0; i0 < n; ++i0)
    for (int i1 = 0; i1 < n; ++i1)
      for (int i2 = 0; i2 < n; ++i2)
        for (int i3 = 0; i3 < n; ++i3) {
          if (reversed) {
            for (int v = 0; v < n; ++v) {
              rdm3.element(i3,v,i2,i3,i0,i1) -= rdm2.element(i2,v,i0,i1);
              rdm3.element(i1,v,i2,i3,i0,i1) -= rdm2.element(i0,v,i2,i3);
            }
          } else {
            blas::ax_plus_y_n(-1.0, rdm2.element_ptr(0,i2,i1,i0), n, rdm3.element_ptr(0,i3,i3,i2,i1,i0));
            blas::ax_plus_y_n(-1.0, rdm2.element_ptr(0,i0,i3,i2), n, rdm3.element_ptr(0,i1,i3,i2,i1,i0));
          }
        }
}

// Normal ordering and Fock corrections are identical for scalar and batched Grams.
void normal_order_rdm34f(const RDM<2>& rdm2, const Matrix& fock, RDM<3>& rdm3, RDM<3>& rdm4f,
                         const bool reversed) {
  const int n = rdm3.norb();
  normal_order_rdm3(rdm2, rdm3, reversed);

  // [0|E_ip,jl|0]
  auto frdm3 = make_shared<RDM<2>>(n);
  auto rdm3view = group(group(rdm3, 4,6), 0,4);
  auto frdm3view = group(*frdm3, 0,4);
  contract(1.0, rdm3view, {0,1}, group(fock, 0,2), {1}, 0.0, frdm3view, {0});

  // <0|E_ip,jn|0>f_nl (in this order)
  auto prdm2 = make_shared<RDM<2>>(n);
  auto prdm2v = group(*prdm2, 0,3);
  contract(1.0, group(rdm2, 0,3), {0,1}, fock, {1,2}, 0.0, prdm2v, {0,2});

  // <0|E_ik,jl,on|0>f_np (in this order)
  auto prdm3 = make_shared<RDM<3>>(n);
  auto prdm3v = group(*prdm3, 0,5);
  contract(1.0, group(rdm3, 0,5), {0,1}, fock, {1,2}, 0.0, prdm3v, {0,2});

  sort_indices<2,0,1,1,1,-1,1>(prdm3->data(), rdm4f.data(), n*n, n*n, n*n);
  sort_indices<0,2,1,1,1,-1,1>(prdm3->data(), rdm4f.data(), n*n, n*n, n*n);

  auto prdm2t = prdm2->clone();
  sort_indices<1,0,0,1,1,1>(prdm2->data(), prdm2t->data(), n*n, n*n);
  for (int p = 0; p != n; ++p)
    for (int l = 0; l != n; ++l) {
      blas::ax_plus_y_n(-1.0, prdm2t->element_ptr(0,0,0,p), n*n*n, rdm4f.element_ptr(0,0,0,l,l,p));
      blas::ax_plus_y_n(-1.0, frdm3->element_ptr(0,0,0,p),  n*n*n, rdm4f.element_ptr(0,0,0,l,l,p));
      for (int k = 0; k != n; ++k)
        for (int j = 0; j != n; ++j) {
          blas::ax_plus_y_n(-1.0, prdm2->element_ptr(0,p,j,l), n, rdm4f.element_ptr(0,k,j,l,k,p));
          blas::ax_plus_y_n(-1.0, frdm3->element_ptr(0,p,j,l), n, rdm4f.element_ptr(0,k,j,l,k,p));
        }
    }
}

int gram_panel_size(const char* name) {
  const char* value = std::getenv(name);
  if (!value) return 0;
  char* end;
  errno = 0;
  const long width = std::strtol(value, &end, 10);
  if (*value < '0' || *value > '9' || *end != '\0' || errno == ERANGE || width > numeric_limits<int>::max())
    throw invalid_argument(string(name) + " must be 0 or a positive decimal integer within the BLAS integer range");
  return static_cast<int>(width);
}

// Each determinant pass contributes E^T E to the same upper triangle. The default
// is one DSYRK. In panel mode, GEMM handles the rectangles above each diagonal tile.
void add_diagonal_gram(const Matrix& e, Matrix& gram, const double beta, const int panel, const int outer_panel) {
  const int h = gram.ndim(), k = e.ndim();
#if defined(_OPENMP) && defined(HAVE_MKL_H)
  if (outer_panel > 0 && outer_panel < h && resources__->max_num_threads() > 1 && !omp_in_parallel()) {
    const char* setting = std::getenv("BAGEL_RDM_GRAM_OUTER_TRACE");
    const bool trace = setting && std::strcmp(setting, "1") == 0;
    std::chrono::steady_clock::time_point start;
    if (trace) start = std::chrono::steady_clock::now();
    int team = 0;
    ci_gram::upper_gram_outer(h, k, beta, e.data(), k, gram.data(), h, outer_panel,
                             resources__->max_num_threads(), trace ? &team : nullptr);
    if (trace) {
      const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
      ostringstream line;
      line << "BAGEL_RDM_GRAM_OUTER n=" << h << " k=" << k << " width=" << outer_panel
           << " threads=" << team << " wall_s=" << std::fixed << std::setprecision(9) << seconds
           << " rank=" << mpi__->rank();
      cout << line.str() << endl;
    }
    return;
  }
#endif
  const int width = panel == 0 ? h : panel;
  const double one = 1.0;
  for (int j = 0; j < h;) {
    const int nj = min(width, h-j);
    const double* right = e.element_ptr(0, j);
    double* column = gram.element_ptr(0, j);
    dsyrk_("U", "T", &nj, &k, &one, right, &k, &beta, column + j, &h);
    for (int i = 0; i < j;) {
      const int ni = min(width, j-i);
      dgemm_("T", "N", ni, nj, k, one, e.element_ptr(0, i), k, right, k, beta, column + i, h);
      i += ni;
    }
    j += nj;
  }
}

void reduce_symmetric_gram(Matrix& gram) {
  double* data = gram.data();
  const size_t n = gram.ndim();
  if (mpi__->size() > 1) {
    // Compress the upper triangle in place. Restore its columns backwards after the sum.
    for (size_t j = 0; j < n; ++j)
      memmove(data + j*(j+1)/2, data + j*n, (j+1)*sizeof(double));
    mpi__->allreduce(data, n*(n+1)/2);
    for (size_t j = n; j-- > 0;)
      memmove(data + j*n, data + j*(j+1)/2, (j+1)*sizeof(double));
  }
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) if (!omp_in_parallel() && n*n >= 32768)
#endif
  for (size_t j = 0; j < n; ++j)
    for (size_t i = j+1; i < n; ++i)
      data[i + j*n] = data[j + i*n];
}


} // namespace

// computes 3 and 4RDM
tuple<shared_ptr<RDM<3>>, shared_ptr<RDM<4>>> FCI::rdm34(const int ist, const int jst) const {
  const size_t norb2=size_t(norb_)*norb_, halfsize=norb2*(norb2+1)/2;
  Matrix gram3(norb2,halfsize,true),gram4(halfsize,halfsize,true);
  size_t npass=1;
  Timer timer;
  if (auto table=native_rdm_table(idata_,*det_)) {
    const int rows=table->ncsf(), p=norb2, h=halfsize;
    const bool diagonal=ist==jst;
    vector<double> c,other;
    auto bra=reference_singles(*table,*cc_->data(ist),c);
    if (!diagonal) other=reference_singles(*table,*cc_->data(jst),c);
    const auto& ket=diagonal ? bra : other;
    const size_t tile=csf_rdm_slab(rows,(diagonal ? 1UL : 2UL)*halfsize);
    for (size_t offset=0;offset<size_t(rows);offset+=tile) {
      const int k=min(tile,size_t(rows)-offset);
      const double beta=offset ? 1.0 : 0.0;
      Matrix ek(k,h,true);
      table->double_slab(ket,offset,k,ek.data());
      dgemm_("T","N",p,h,k,1.0,bra.data()+offset,rows,ek.data(),k,beta,gram3.data(),p);
      if (diagonal) add_diagonal_gram(ek,gram4,beta,0,0);
      else {
        Matrix eb(k,h,true);
        table->double_slab(bra,offset,k,eb.data());
        dgemm_("T","N",h,h,k,1.0,eb.data(),k,ek.data(),k,beta,gram4.data(),h);
      }
    }
    if (diagonal) reduce_symmetric_gram(gram4);
  } else {
  const int panel = gram_panel_size("BAGEL_RDM_GRAM_PANEL");
  const int outer_panel = gram_panel_size("BAGEL_RDM_GRAM_OUTER_PANEL");
  auto detex = make_shared<Determinants>(norb_, nelea_, neleb_, false, /*mute=*/true);
  cc_->set_det(detex);

  shared_ptr<Civec> cbra = cc_->data(ist);
  shared_ptr<Civec> cket = cc_->data(jst);

  // first make <I|E_ij|0>
  auto dbra = make_shared<Dvec>(cbra->det(), norb_*norb_);
  sigma_2a1(cbra, dbra);
  sigma_2a2(cbra, dbra);

  shared_ptr<Dvec> dket = dbra;
  if (cbra != cket) {
    dket = dbra->clone();
    sigma_2a1(cket, dket);
    sigma_2a2(cket, dket);
  }

  // RDM3, RDM4 construction is multipassed and parallelized:
  //  (1) When ndet > 10000, (ndet < 10000 -> too small, almost no gain)
  //  and (2) When we have processes more than one
  //  OR  (3) When the number of words in <I|E_ij,kl|0> is larger than (10,10) case (635,040,000)
  const size_t ndet = cbra->det()->size();
  const size_t ijmax = 635040001 * 2;
  const size_t ijnum = ndet * norb2 * norb2;
  npass = ((mpi__->size() * 2 > ((ijnum-1)/ijmax + 1)) && (mpi__->size() != 1) && ndet > 10000) ? mpi__->size() * 2 : (ijnum-1) / ijmax + 1;
  const size_t nsize = (ndet-1) / npass + 1;
  if (npass > 1) {
    cout << "    * Third and fourth order RDM (" << setw(2) << ist + 1 << "," << setw(2) << jst + 1 << ") evaluation" << endl;
    cout << "      will be done with " << npass << " passes" << endl;
  }

  const bool diagonal = cbra == cket;
  if (diagonal && panel && mpi__->rank() == 0)
    cout << "    * diagonal 4-RDM Gram panel width " << panel << endl;
  double beta = 0.0;
  for (size_t ipass = mpi__->rank(); ipass < npass; ipass += mpi__->size()) {
    const size_t offset = ipass * nsize;
    if (offset >= ndet) break;
    const size_t count = min(nsize, ndet - offset);
    Matrix eket(count, halfsize, /*local=*/true);
    make_evec_half(*dket, eket, offset);
    add_third_gram(*dbra, eket, offset, beta, gram3);
    const int h = halfsize, k = count;
    if (diagonal) {
      add_diagonal_gram(eket, gram4, beta, panel, outer_panel);
    } else {
      Matrix ebra(count, halfsize, /*local=*/true);
      make_evec_half(*dbra, ebra, offset);
      dgemm_("T", "N", h, h, k, 1.0, ebra.data(), k, eket.data(), k, beta, gram4.data(), h);
    }
    beta = 1.0;
  }
  mpi__->allreduce(gram3.data(), gram3.size());
  if (diagonal)
    reduce_symmetric_gram(gram4);
  else
    mpi__->allreduce(gram4.data(), gram4.size());

  }
  vector<size_t> natural(norb2), adjoint(norb2);
  iota(natural.begin(), natural.end(), 0);
  for (size_t i = 0; i < norb2; ++i)
    adjoint[i] = (i % norb_) * norb_ + i / norb_;
  const auto paired = packed_pairs(natural);
  auto rdm3 = make_shared<RDM<3>>(norb_);
  auto rdm4 = make_shared<RDM<4>>(norb_);
  expand_gram(gram3, adjoint, paired, rdm3->data());
  expand_gram(gram4, packed_pairs(adjoint), paired, rdm4->data());

  if (npass > 1) {
    timer.tick_print("RDM evaluation (multipassing)");
  }

  normal_order_rdm3(*rdm2_->at(ist, jst), *rdm3, false);

  {
    for (int l = 0; l != norb_; ++l)
      for (int k = 0; k != norb_; ++k)
        for (int j = 0; j != norb_; ++j)
          for (int b = 0; b != norb_; ++b) {
            blas::ax_plus_y_n(-1.0, rdm3->element_ptr(0,0,0,k,b,l), norb_*norb_*norb_, rdm4->element_ptr(0,0,0,j,j,k,b,l));
            blas::ax_plus_y_n(-1.0, rdm3->element_ptr(0,0,0,l,b,k), norb_*norb_*norb_, rdm4->element_ptr(0,0,0,j,b,k,j,l));
            for (int i = 0; i != norb_; ++i) {
              blas::ax_plus_y_n(-1.0, rdm2_->at(ist, jst)->element_ptr(0,k,b,l), norb_, rdm4->element_ptr(0,i,b,j,i,k,j,l));
              blas::ax_plus_y_n(-1.0, rdm2_->at(ist, jst)->element_ptr(0,l,b,k), norb_, rdm4->element_ptr(0,i,b,j,j,k,i,l));
              for (int d = 0; d != norb_; ++d) {
                blas::ax_plus_y_n(-1.0, rdm3->element_ptr(0,k,b,j,d,l), norb_, rdm4->element_ptr(0,i,b,j,i,k,d,l));
                blas::ax_plus_y_n(-1.0, rdm3->element_ptr(0,l,b,j,d,k), norb_, rdm4->element_ptr(0,i,b,j,d,k,i,l));
              }
            }
          }
  }

  cc_->set_det(det_);

  return make_tuple(rdm3, rdm4);
}

// computes 3 and Fock-weighted 4RDM
tuple<shared_ptr<RDM<3>>, shared_ptr<RDM<3>>> FCI::rdm34f(const int ist, const int jst, shared_ptr<const Matrix> fock) const {
  if (native_rdm_table(idata_,*det_))
    return rdm34f_bra_batch(ist,{jst},fock,0,nullptr).front();
  auto detex = make_shared<Determinants>(norb_, nelea_, neleb_, false, /*mute=*/true);
  cc_->set_det(detex);

  shared_ptr<Civec> cbra = cc_->data(ist);
  shared_ptr<Civec> cket = cc_->data(jst);

  // first make <I|E_ij|0>
  auto dbra = make_shared<Dvec>(cbra->det(), norb_*norb_);
  sigma_2a1(cbra, dbra);
  sigma_2a2(cbra, dbra);

  shared_ptr<Dvec> dket = dbra;
  if (cbra != cket) {
    dket = dbra->clone();
    sigma_2a1(cket, dket);
    sigma_2a2(cket, dket);
  }

  // RDM3, RDM4 construction is multipassed and parallelized:
  //  (1) When ndet > 10000, (ndet < 10000 -> too small, almost no gain)
  //  and (2) When we have processes more than one
  //  OR  (3) When the number of words in <I|E_ij,kl|0> is larger than (10,10) case (635,040,000)
  const size_t ndet = cbra->det()->size();
  const size_t norb2 = norb_ * norb_;
  const size_t ijmax = 635040001 * 2;
  const size_t ijnum = ndet * norb2 * norb2;
  const size_t npass = ((mpi__->size() * 2 > ((ijnum-1)/ijmax + 1)) && (mpi__->size() != 1) && ndet > 10000) ? mpi__->size() * 2 : (ijnum-1) / ijmax + 1;
  const size_t nsize = (ndet-1) / npass + 1;
  Timer timer;
  if (npass > 1) {
    cout << "    * Third and Fock-weighted fourth order RDM (" << setw(2) << ist + 1 << "," << setw(2) << jst + 1 << ") evaluation" << endl;
    cout << "      will be done with " << npass << " passes" << endl;
  }

  const size_t halfsize = norb2 * (norb2 + 1) / 2;
  Matrix gram3(norb2, halfsize, /*local=*/true);
  Matrix gram4f(halfsize, norb2, /*local=*/true);
  // Move the Fock contraction ahead of the second excitation. Its input is the
  // genuine first-excitation CI ket, so orbital-pair exchange holds for arbitrary real F.
  // Keep the per-pass projection if a full leading dimension cannot be encoded by LP64 BLAS.
  const auto projected = ndet <= static_cast<size_t>(numeric_limits<int>::max())
                       ? ci_deriv::fock_projection(*dket, *fock) : nullptr;
  double beta = 0.0;
  for (size_t ipass = mpi__->rank(); ipass < npass; ipass += mpi__->size()) {
    const size_t offset = ipass * nsize;
    if (offset >= ndet) break;
    const size_t count = min(nsize, ndet - offset);
    unique_ptr<Matrix> local_fock;
    if (!projected) {
      local_fock.reset(new Matrix(count, norb2, /*local=*/true));
      if (cbra != cket) {
        Matrix eket(count, halfsize, /*local=*/true);
        make_evec_half(*dket, eket, offset);
        contract_packed_fock(eket, *fock, *local_fock);
      }
    }

    Matrix ebra(count, halfsize, /*local=*/true);
    make_evec_half(*dbra, ebra, offset);
    if (!projected && cbra == cket)
      contract_packed_fock(ebra, *fock, *local_fock);
    // Both products use E_bra. The first gives the reverse-state three-body Gram.
    add_third_gram(*dket, ebra, offset, beta, gram3);
    const int p = norb2, h = halfsize, k = count;
    const double* fdata = projected ? projected->data() + offset : local_fock->data();
    const int ldf = projected ? projected->ndim() : k;
    dgemm_("T", "N", h, p, k, 1.0, ebra.data(), k, fdata, ldf, beta, gram4f.data(), h);
    beta = 1.0;
  }
  mpi__->allreduce(gram3.data(), gram3.size());
  mpi__->allreduce(gram4f.data(), gram4f.size());
  vector<size_t> natural(norb2), adjoint(norb2);
  iota(natural.begin(), natural.end(), 0);
  for (size_t i = 0; i < norb2; ++i)
    adjoint[i] = (i % norb_) * norb_ + i / norb_;
  auto rdm3 = make_shared<RDM<3>>(norb_);
  auto rdm4f = make_shared<RDM<3>>(norb_);
  // gamma3(b,k)[ab,cd,ef] = gamma3(k,b)[ba,dc,fe] for real CI states.
  // Transpose transition Grams while unpacking, retaining the native orientation for diagonal states.
  const bool reversed = cbra != cket;
  const auto paired_adjoint = packed_pairs(adjoint);
  if (reversed)
    expand_gram(gram3, natural, paired_adjoint, rdm3->data());
  else
    expand_gram(gram3, adjoint, packed_pairs(natural), rdm3->data());
  expand_gram(gram4f, paired_adjoint, natural, rdm4f->data());

  if (npass > 1) {
    timer.tick_print("RDM evaluation (multipassing)");
  }

  normal_order_rdm34f(*rdm2_->at(ist, jst), *fock, *rdm3, *rdm4f, reversed);

  cc_->set_det(det_);

  return make_tuple(rdm3, rdm4f);
}

namespace {

// Each ket needs only the full determinant vector W = sum_ij f_ij D_ij. All the
// D_ij and their second excitations used as GEMM right-hand sides are produced in slabs.
void make_weighted_kets(const Dvec& dbra, const double* cibra, const vector<const double*>& ciket,
                        const Matrix& fock, Matrix& weighted) {
  const auto& det = *dbra.det();
  const int n = det.norb(), p = n*n;
  const size_t ndet = det.size();
  const size_t tile = 2048;
  const size_t tiles = (ndet-1)/tile + 1;
  const size_t ranks = mpi__->size(), rank = mpi__->rank();
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) if (!omp_in_parallel() && ndet*p >= 16384)
#endif
  for (size_t job = rank; job < tiles*ciket.size(); job += ranks) {
    const size_t state = job/tiles, offset = (job%tiles)*tile;
    const size_t count = min(tile, ndet-offset);
    double* out = weighted.element_ptr(offset, state);
    if (ciket[state] == cibra) {
      ci_deriv::project_columns(count, p, dbra.data()+offset, ndet, fock.data(), false, out);
    } else {
      vector<double> column(count);
      for (int ij = 0; ij < p; ++ij) {
        fill(column.begin(), column.end(), 0.0);
        add_orbital_excitation(det, ij%n, ij/n, offset, count, ciket[state], column.data());
        const double weight = fock.data()[ij];
        for (size_t d = 0; d < count; ++d)
          out[d] += weight * column[d];
      }
    }
  }
  if (ranks > 1) mpi__->allreduce(weighted.data(), weighted.size());
}

// Form [D(ket), F(ket)] consecutively for all kets in this slab. F_kl = E_kl W
// - sum_j f_lj D_kj uses the spin-free pair-exchange identity of real CI excitations.
void make_batch_rhs(const Dvec& dbra, const double* cibra, const vector<const double*>& ciket,
                    const Matrix& weighted, const Matrix& fock, const size_t offset, Matrix& rhs) {
  const auto& det = *dbra.det();
  const int n = det.norb(), p = n*n;
  const size_t count = rhs.ndim(), columns = p*ciket.size();
#ifdef _OPENMP
  #pragma omp parallel if (!omp_in_parallel() && count*columns >= 16384)
#endif
  {
#ifdef _OPENMP
    #pragma omp for schedule(static)
#endif
    for (size_t col = 0; col < columns; ++col) {
      const size_t state = col/p;
      const int ij = col%p;
      double* out = rhs.element_ptr(0, 2*state*p+ij);
      if (ciket[state] == cibra)
        copy_n(dbra.data(ij)->data()+offset, count, out);
      else
        add_orbital_excitation(det, ij%n, ij/n, offset, count, ciket[state], out);
    }
#ifdef _OPENMP
    #pragma omp for schedule(static)
#endif
    for (size_t col = 0; col < columns; ++col) {
      const size_t state = col/p;
      const int kl = col%p, k = kl%n, l = kl/n;
      const size_t first = 2*state*p;
      double* out = rhs.element_ptr(0, first+p+kl);
      add_orbital_excitation(det, k, l, offset, count, weighted.element_ptr(0,state), out);
      for (int j = 0; j < n; ++j) {
        const double weight = fock.element(l,j);
        const double* dket = rhs.element_ptr(0, first+k+j*n);
        for (size_t d = 0; d < count; ++d) out[d] -= weight * dket[d];
      }
    }
  }
}

} // namespace

vector<tuple<shared_ptr<RDM<3>>, shared_ptr<RDM<3>>>>
FCI::rdm34f_bra_batch(const int bra, const vector<int>& kets, shared_ptr<const Matrix> fock,
                      const size_t determinant_rows, size_t* local_ebra_slabs) const {
  if (local_ebra_slabs) *local_ebra_slabs = 0;
  vector<tuple<shared_ptr<RDM<3>>, shared_ptr<RDM<3>>>> result;
  if (kets.empty()) return result;
  if (bra < 0 || bra >= nstate_) throw out_of_range("rdm34f_bra_batch: invalid bra state");
  if (!fock || fock->ndim() != size_t(norb_) || fock->mdim() != size_t(norb_))
    throw invalid_argument("rdm34f_bra_batch: expected an active-space Fock matrix");

  const size_t ndet = det_->size(), p = size_t(norb_)*norb_;
  if (!ndet || !p) throw invalid_argument("rdm34f_bra_batch: empty active determinant space");
  const size_t half = p*(p+1)/2, blas_limit = numeric_limits<int>::max();
  if (half > blas_limit || kets.size() > blas_limit/(2*p))
    throw length_error("rdm34f_bra_batch: orbital or state column count exceeds the BLAS integer range");
  const size_t columns = 2*p*kets.size();
  vector<shared_ptr<const RDM<2>>> rdm2;
  vector<const double*> ciket;
  for (const int ket : kets) {
    if (ket < 0 || ket >= nstate_) throw out_of_range("rdm34f_bra_batch: invalid ket state");
    rdm2.push_back(rdm2_->at(bra, ket));
    ciket.push_back(cc_->data(ket)->data());
  }

  Matrix grams(half, columns, /*local=*/true);
  if (auto table=native_rdm_table(idata_,*det_)) {
    csf_rdm34f_grams(*table,*cc_,bra,kets,*fock,determinant_rows,local_ebra_slabs,grams);
    std::printf("NATIVE_CSF_RDM34F bra=%d kets=%zu rows=%zu\n",bra,kets.size(),table->ncsf());
  } else {
    const auto expanded = det_->compress()
                        ? make_shared<Determinants>(norb_, nelea_, neleb_, false, /*mute=*/true) : det_;
    Dvec dbra(expanded, p);
    const double* cibra = cc_->data(bra)->data();
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (!omp_in_parallel() && ndet*p >= 16384)
#endif
    for (size_t ij = 0; ij < p; ++ij)
      add_orbital_excitation(*expanded, ij%norb_, ij/norb_, 0, ndet, cibra, dbra.data(ij)->data());
    Matrix weighted(ndet, kets.size(), /*local=*/true);
    make_weighted_kets(dbra, cibra, ciket, *fock, weighted);

    // All full-determinant offsets stay in size_t. BLAS only sees packed local slabs.
    const size_t ranks = mpi__->size();
    const size_t words = 192ull*1024*1024/sizeof(double);
    const size_t auto_rows = min((ndet-1)/ranks + 1, max<size_t>(1, words/(half+columns)));
    const size_t rows = min(min(determinant_rows ? determinant_rows : auto_rows, ndet), blas_limit);
    const size_t slabs = (ndet-1)/rows + 1;
    double beta = 0.0;
    for (size_t slab = mpi__->rank(); slab < slabs; slab += ranks) {
      const size_t offset = slab*rows, count = min(rows, ndet-offset);
      Matrix ebra(count, half, /*local=*/true);
      make_evec_half(dbra, ebra, offset);
      if (local_ebra_slabs) ++*local_ebra_slabs;
      Matrix rhs(count, columns, /*local=*/true);
      make_batch_rhs(dbra, cibra, ciket, weighted, *fock, offset, rhs);
      dgemm_("T", "N", half, columns, count, 1.0, ebra.data(), count, rhs.data(), count,
             beta, grams.data(), half);
      beta = 1.0;
    }
    if (ranks > 1) mpi__->allreduce(grams.data(), grams.size());
  }

  vector<size_t> natural(p), adjoint(p);
  iota(natural.begin(), natural.end(), 0);
  for (size_t i = 0; i < p; ++i) adjoint[i] = (i%norb_)*norb_ + i/norb_;
  const auto paired = packed_pairs(natural), paired_adjoint = packed_pairs(adjoint);
  result.reserve(kets.size());
  for (size_t state = 0; state < kets.size(); ++state) {
    auto r3 = make_shared<RDM<3>>(norb_), r4f = make_shared<RDM<3>>(norb_);
    const bool reversed = bra != kets[state];
    const double* gram3 = grams.element_ptr(0, 2*state*p);
    expand_gram<true>(gram3, half, reversed ? natural : adjoint, reversed ? paired_adjoint : paired, r3->data());
    expand_gram<false>(gram3+half*p, half, paired_adjoint, natural, r4f->data());
    normal_order_rdm34f(*rdm2[state], *fock, *r3, *r4f, reversed);
    result.emplace_back(r3, r4f);
  }
  return result;
}

#include <src/ci/fci/rdm4_vjp.inc>
