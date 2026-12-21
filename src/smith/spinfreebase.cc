//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: spinfreebase.cc
// Copyright (C) 2014 Quantum Simulation Technologies, Inc.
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

#include <algorithm>
#include <numeric>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <limits>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <src/ci/fci/fci.h>
#include <src/ci/fci/csf_rdm4.h>
#include <src/ci/fci/csf_row_panels.h>
#include <src/ci/fci/native_csf/native_context.h>
#include <src/util/parallel/xms_memory_budget.h>
#include <src/smith/extrap.h>
#include <src/smith/moint.h>
#include <src/smith/spinfreebase.h>
#include <src/smith/smith_opt_config.h>
#include <src/smith/caspt2/direct_rdm4.h>
#include <src/smith/rdm_bra_plan.h>
#include <src/smith/smith_util.h>
#include <src/util/parallel/thread_budget.h>
#include <src/util/parallel/xms_memory_trace.h>
#include <src/mat1e/cap.h>

using namespace std;
using namespace bagel;
using namespace bagel::SMITH;

template<typename DataType>
SpinFreeMethod<DataType>::SpinFreeMethod(shared_ptr<const SMITH_Info<DataType>> inf) : info_(inf), info_orig_(info_) {
  static_assert(is_same<DataType,double>::value or is_same<DataType,complex<double>>::value,
                "illegal DataType for SpinFreeMethod");

  Timer timer;
  const int max = info_->maxtile();
  if (info_->ncore() > info_->nclosed())
    throw runtime_error("frozen core has been specified but there are not enough closed orbitals");

  const int ncore2 = info_->ncore()*(is_same<DataType,double>::value ? 1 : 2);

  closed_ = IndexRange(info_->nclosed()-info_->ncore(), max, 0, info_->ncore());
  if (is_same<DataType,complex<double>>::value)
    closed_.merge(IndexRange(info_->nclosed()-info_->ncore(), max, closed_.nblock(), ncore2+closed_.size(), info_->ncore()));

  active_ = IndexRange(info_->nact(), min(10,max), closed_.nblock(), ncore2+closed_.size());
  if (is_same<DataType,complex<double>>::value)
    active_.merge(IndexRange(info_->nact(), min(10,max), closed_.nblock()+active_.nblock(), ncore2+closed_.size()+active_.size(),
                                                                                            ncore2+closed_.size()));

  virt_ = IndexRange(info_->nvirt(), max, closed_.nblock()+active_.nblock(), ncore2+closed_.size()+active_.size());
  if (is_same<DataType,complex<double>>::value)
    virt_.merge(IndexRange(info_->nvirt(), max, closed_.nblock()+active_.nblock()+virt_.nblock(), ncore2+closed_.size()+active_.size()+virt_.size(),
                                                                                                  ncore2+closed_.size()+active_.size()));

  all_    = closed_; all_.merge(active_); all_.merge(virt_);

  rclosed_ = make_shared<const IndexRange>(closed_);
  ractive_ = make_shared<const IndexRange>(active_);
  rvirt_   = make_shared<const IndexRange>(virt_);

  // f1 tensor.
  {
    MOFock<DataType> fock(info_, {all_, all_});
    f1_ = fock.tensor();
    h1_ = fock.h1();
    core_energy_ = fock.core_energy();
    // canonical orbitals within closed and virtual subspaces
    coeff_ = fock.coeff();
  }

  // v2 tensor.
  {
    IndexRange occ(closed_);  occ.merge(active_);
    IndexRange virt(active_); virt.merge(virt_);

    // in the case of MRCI, we need to include all sectors
    if (to_upper(info_->method()) == "MRCI") {
      occ = all_;
      virt = all_;
    }
    K2ext<DataType> v2k(info_, coeff_, {occ, virt, occ, virt});
    v2_ = v2k.tensor();
  }
  timer.tick_print("MO integral evaluation");

  auto fockact = make_shared<MatType>(active_.size(), active_.size());
  const int nclosed2 = info_->nclosed() * (is_same<DataType,double>::value ? 1 : 2);
  for (auto& i1 : active_)
    for (auto& i0 : active_)
      fockact->copy_block(i0.offset()-nclosed2, i1.offset()-nclosed2, i0.size(), i1.size(), f1_->get_block(i0, i1).get());
  fockact_ = fockact->get_conjg();

  // set Eref
  const int nstates = info_->nact() ? info_->ciwfn()->nstates() : 1;
  eref_ = make_shared<MatType>(nstates, nstates);
  if (info_->nact())
    for (int i = 0; i != nstates; ++i)
      eref_->element(i, i) = info_->ciwfn()->energy(i);
  else
    eref_->element(0, 0) = info_->ref()->energy(0);

  if (nstates > 1 && info_->do_xms()) {
    rotate_xms();
    eref_->print("Reference energies in XMS basis");
  }

  // Reference properties if requested
  reference_prop();

  // rdms.
  if (info_->ciwfn()) {
    feed_rdm_denom();
    timer.tick_print("RDM + denominator evaluation");
  }

  // set e0all_
  compute_e0();

  mpi__->barrier();
}


template<>
void SpinFreeMethod<double>::rotate_xms() {
  assert(fockact_);
  const int nstates = info_->ciwfn()->nstates();
  Matrix fmn(nstates, nstates);

  shared_ptr<Matrix> fmn_fast;
  if (mpi__->size() == 1 && info_->ciwfn() && info_->external_rdm().empty()) {
    FCI_bare fci_bare(info_->ciwfn());
    fmn_fast = fci_bare.compute_xms_fock_matrix_csf(fockact_);
  }
  if (fmn_fast) {
    fmn = *fmn_fast;
  } else {
    for (int ist = 0; ist != nstates; ++ist) {
      for (int jst = 0; jst <= ist; ++jst) {
        // first compute 1RDM
        shared_ptr<const RDM<1>> rdm1;
        tie(rdm1, ignore) = info_->rdm12(jst, ist);
        // then assign the dot product: fmn=fij rdm1
        fmn(ist, jst) = blas::dot_product(fockact_->data(), fockact_->size(), rdm1->data());
        fmn(jst, ist) = fmn(ist, jst);
      }
    }
  }

  fmn.print("State-averaged Fock matrix over basis states");

  // diagonalize fmn
  VectorB eig(nstates);
  fmn.diagonalize(eig);

  fmn.print("Extended multi-state CASPT2 (XMS-CASPT2) rotation matrix");

  // construct Reference
  shared_ptr<const CIWfn> new_ciwfn = rotate_ciwfn(info_->ciwfn(), fmn);
  // print rotated CI vectors
  new_ciwfn->civectors()->print();
  auto new_ref = make_shared<Reference>(info_->geom(), make_shared<Coeff>(*info_->coeff()), info_->nclosed(), info_->nact(),
                                        info_->nvirt() + info_->nfrozenvirt(),
                                        info_->ref()->energy(), info_->ref()->rdm1(), info_->ref()->rdm2(),
                                        info_->ref()->rdm1_av(), info_->ref()->rdm2_av(), new_ciwfn);

  // construct SMITH_info
  info_ = make_shared<SMITH_Info<double>>(new_ref, info_);

  // update eref_
  eref_ = make_shared<Matrix>(fmn % (*eref_) *fmn);
  xmsmat_ = make_shared<Matrix>(move(fmn));
}


template<>
void SpinFreeMethod<complex<double>>::rotate_xms() {
  assert(fockact_);
  const int nstates = info_->ciwfn()->nstates();
  ZMatrix fmn(nstates, nstates);

  for (int ist = 0; ist != nstates; ++ist) {
    for (int jst = 0; jst <= ist; ++jst) {
      // first compute 1RDM
      shared_ptr<const Kramers<2,ZRDM<1>>> krdm1;
      tie(krdm1, ignore) = info_->rdm12(jst, ist);
      shared_ptr<ZRDM<1>> rdm1 = expand_kramers(krdm1, krdm1->begin()->second->norb());
      assert(fockact_->size() == rdm1->size());
      // then assign the dot product: fmn=fij rdm1
      fmn(jst, ist) = blas::dot_product_noconj(fockact_->data(), fockact_->size(), rdm1->data());
      fmn(ist, jst) = std::conj(fmn(jst, ist));
#ifndef NDEBUG
      tie(krdm1, ignore) = info_->rdm12(ist, jst);
      rdm1 = expand_kramers(krdm1, krdm1->begin()->second->norb());
      assert(std::abs(fmn(ist, jst) - blas::dot_product_noconj(fockact_->data(), fockact_->size(), rdm1->data())) < 1.0e-6);
#endif
    }
  }

  fmn.print("State-averaged Fock matrix over basis states");
  // diagonalize fmn
  VectorB eig(nstates);
  fmn.diagonalize(eig);

  fmn.print("Extended multi-state CASPT2 (XMS-CASPT2) rotation matrix");

  // construct Reference
  shared_ptr<const RelCIWfn> new_ciwfn = rotate_ciwfn(info_->ciwfn(), fmn);
  auto relref = dynamic_pointer_cast<const RelReference>(info_->ref());
  auto relcoeff = dynamic_pointer_cast<const ZCoeff_Block>(info_->coeff());
  assert(relref && relcoeff);
  auto new_ref = make_shared<RelReference>(info_->geom(), relcoeff->striped_format(), relref->energy(),
                                           relref->nneg(), info_->nclosed(), info_->nact(), info_->nvirt() + info_->nfrozenvirt(),
                                           info_->gaunt(), info_->breit(), /*kramers*/true,
                                           relref->rdm1_av(), relref->rdm2_av(), new_ciwfn);

  // construct SMITH_info
  info_ = make_shared<SMITH_Info<complex<double>>>(new_ref, info_);

  // update eref_
  eref_ = make_shared<ZMatrix>(fmn % (*eref_) *fmn);
  xmsmat_ = make_shared<ZMatrix>(move(fmn));
}


template<>
void SpinFreeMethod<double>::reference_prop() const {
  if (!info_->ciwfn()) return;
  const int nstates = info_->ciwfn()->nstates();
  const array<double,3> cap = info_->geom()->cap();

  const bool dothis = !::isnan(cap[0]);
  if (dothis) {
    auto acoeff = info_->coeff()->slice(info_->nclosed(), info_->nocc());
    auto ccoeff = info_->coeff()->slice(0, info_->nclosed());

    map<pair<int,int>, shared_ptr<const RDM<1>>> rdmmap;
    for (int i = 0; i != nstates; ++i)
      for (int j = 0; j <= i; ++j) {
        auto rdm = info_->rdm12(j, i);
        rdmmap.emplace(make_pair(j,i), get<0>(rdm));
      }

    auto compute_local = [&,this](const Matrix& mat1e, const string title) {
      Matrix propmat(nstates, nstates);
      if (info_->nclosed()) {
        auto cvec = (ccoeff % mat1e * ccoeff).diag();
        const double csum = accumulate(cvec.begin(), cvec.end(), 0.0);
        for (int i = 0; i != nstates; ++i)
          propmat(i, i) += csum * 2.0;
      }
      auto amat = acoeff % mat1e * acoeff;
      for (int i = 0; i != nstates; ++i)
        for (int j = 0; j <= i; ++j)
          propmat(j, i) = propmat(i, j) = blas::dot_product(rdmmap.at(make_pair(j,i))->data(), info_->nact()*info_->nact(), amat.data());
      propmat.print(title);
    };

    // here comes a list of properties to be printed
    CAP cap(info_->geom());
    cap.compute();
    compute_local(cap, "CAP");
  }
}


template<>
void SpinFreeMethod<complex<double>>::reference_prop() const {
  // not implemented yet
}


namespace {

int rdm_bra_width(int nstates, size_t ndet, int nact) {
  const double p = static_cast<double>(nact) * nact;
  const double q = p * (p + 1) / 2;
  // Per rank: shared D_bra, per-ket CI/F vectors, two Grams and returned RDMs.
  // The FCI kernel schedules up to 192 MiB more for the transient E/RHS panel.
  const double mib = 1024.0 * 1024.0;
  const double available = (512.0 - 192.0) * mib - sizeof(double) * ndet * p;
  const double per_ket = sizeof(double) * (ndet + 2*q*p + 2*p*p*p + p + p*p);
  const double blas_width = numeric_limits<int>::max() / (2 * p);
  int width = static_cast<int>(max(1.0, min<double>(nstates, min(blas_width, available / per_ket))));
  const int limit = smith_opt::active_config().rdm_bra_max_kets;
  if (limit > 0) {
    width = min(width, limit);
  }
  return width;
}

// Keep the reservation alive across aliases held by downstream direct4 and
// CI consumers. The cache itself is released before the ledger entry.
struct CdfOwner {
  shared_ptr<const csf_rdm4::StateRdmCache> cache;
  ~CdfOwner() {
    cache.reset();
    xms_memory::release(this);
  }
};

// Query the actual table before allocating either cache vector. The streamed
// output distinguishes an optional cache miss from an inactive native path.
shared_ptr<const csf_rdm4::StateRdmCache> admitted_csf_cache(
    const SMITH_Info<double>& info, const FCI& fci, shared_ptr<const Matrix> fock,
    shared_ptr<const csf_rdm4::Table>& streamed) {
  const auto* ctx = native_csf::current();
  if (!ctx) return fci.build_csf_rdm_cache(fock);
  const auto det = info.ciwfn()->det();
  auto table = csf_rdm4::load(ctx->table_path.c_str(), det->norb(), det->nelea(), det->neleb(), det->size());
  if (info.cimaxchunk() <= 0) throw xms_memory::Refused("cimaxchunk must be positive");
  const size_t p = csf_rows::product(table->norb(),table->norb());
  const size_t words = csf_rows::cdf_words(info.ciwfn()->nstates(), table->ncsf(), p);
  if (words <= static_cast<size_t>(info.cimaxchunk()) && words <= (512ull << 20) / sizeof(double)) {
    auto* pool = xms_memory::ledger();
    if (!pool) return fci.build_csf_rdm_cache(fock);
    const size_t bytes = words * sizeof(double);
    auto owner = make_shared<CdfOwner>();
    try {
      pool->acquire(owner.get(),bytes,xms_memory::fresh_capacity(bytes));
    } catch (const xms_memory::Refused&) {
      streamed = table;
      return nullptr;
    }
    owner->cache = fci.build_csf_rdm_cache(fock);
    pool->materialized(owner.get());
    return shared_ptr<const csf_rdm4::StateRdmCache>(owner,owner->cache.get());
  }
  streamed = table;
  return nullptr;
}

// Fast single-rank parallel rank-6 Tensor_<double> fill directly into local RMA storage,
// replacing serial tile-by-tile allocation and stride division in fill_block<6>.
shared_ptr<Tensor_<double>> fill_rank6_local(
    const shared_ptr<const RDM<3>>& input, const size_t nact, const int nclo,
    const IndexRange& active_range, const double scale = 1.0) {
  if (mpi__->size() != 1 || nact == 0 || active_range.nblock() == 0) {
    if (scale == 1.0)
      return fill_block<6, double>(input, vector<int>(6, nclo), vector<IndexRange>(6, active_range));
    auto scaled = input->clone();
    scaled->scale(scale);
    return fill_block<6, double>(scaled, vector<int>(6, nclo), vector<IndexRange>(6, active_range));
  }
  auto target = make_shared<Tensor_<double>>(vector<IndexRange>(6, active_range));
  target->allocate();
  const double* const src = input->data();
  const auto& blocks = active_range.range();
  const size_t nb = blocks.size();
  const size_t n6 = nact * nact * nact * nact * nact * nact;
  const int nth = thread_budget::worker_threads();

  if (nb == 1 && blocks.front().size() == nact && target->storage_window().localsize() == n6) {
    RMAWindow<double>::visit_local(
        {&target->storage_window()}, {&target->storage_window()},
        [&](size_t, const vector<const double*>&, const vector<double*>& outp) {
          double* const base = outp[0];
#ifdef _OPENMP
          #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && !omp_in_parallel() && n6 >= 16384)
#endif
          for (size_t i = 0; i < n6; ++i)
            base[i] = (scale == 1.0) ? src[i] : (scale * src[i]);
        });
    return target;
  }

  struct Tile6 {
    size_t blk_off;
    size_t o0, o1, o2, o3, o4, o5;
    size_t s0, s1, s2, s3, s4, s5;
  };
  const size_t ntiles = nb * nb * nb * nb * nb * nb;
  vector<Tile6> tiles;
  tiles.reserve(ntiles);
  for (const auto& i5 : blocks)
    for (const auto& i4 : blocks)
      for (const auto& i3 : blocks)
        for (const auto& i2 : blocks)
          for (const auto& i1 : blocks)
            for (const auto& i0 : blocks) {
              const size_t key = generate_hash_key(i0, i1, i2, i3, i4, i5);
              const size_t blk_off = std::get<1>(target->storage_window().locate(key));
              tiles.push_back(Tile6{
                  blk_off,
                  static_cast<size_t>(i0.offset() - nclo),
                  static_cast<size_t>(i1.offset() - nclo),
                  static_cast<size_t>(i2.offset() - nclo),
                  static_cast<size_t>(i3.offset() - nclo),
                  static_cast<size_t>(i4.offset() - nclo),
                  static_cast<size_t>(i5.offset() - nclo),
                  i0.size(), i1.size(), i2.size(), i3.size(), i4.size(), i5.size()});
            }

  RMAWindow<double>::visit_local(
      {&target->storage_window()}, {&target->storage_window()},
      [&](size_t, const vector<const double*>&, const vector<double*>& outp) {
        double* const base = outp[0];
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && !omp_in_parallel() && ntiles > 1)
#endif
        for (size_t t = 0; t < ntiles; ++t) {
          const auto& tl = tiles[t];
          double* dst = base + tl.blk_off;
          for (size_t io5 = 0; io5 < tl.s5; ++io5) {
            const size_t c5 = (tl.o5 + io5) * nact;
            for (size_t io4 = 0; io4 < tl.s4; ++io4) {
              const size_t c4 = (c5 + tl.o4 + io4) * nact;
              for (size_t io3 = 0; io3 < tl.s3; ++io3) {
                const size_t c3 = (c4 + tl.o3 + io3) * nact;
                for (size_t io2 = 0; io2 < tl.s2; ++io2) {
                  const size_t c2 = (c3 + tl.o2 + io2) * nact;
                  for (size_t io1 = 0; io1 < tl.s1; ++io1) {
                    const double* const sptr = src + (c2 + tl.o1 + io1) * nact + tl.o0;
                    if (scale == 1.0) {
                      std::copy_n(sptr, tl.s0, dst);
                    } else {
                      for (size_t io0 = 0; io0 < tl.s0; ++io0)
                        dst[io0] = scale * sptr[io0];
                    }
                    dst += tl.s0;
                  }
                }
              }
            }
          }
        }
      });
  return target;
}

}


template<>
void SpinFreeMethod<double>::feed_rdm_denom() {
  const int nclo = info_->nclosed();
  const int nstates = info_->ciwfn()->nstates();
  rdm0all_ = make_shared<Vec<Tensor_<double>>>();
  rdm1all_ = make_shared<Vec<Tensor_<double>>>();
  rdm2all_ = make_shared<Vec<Tensor_<double>>>();
  rdm3all_ = make_shared<Vec<Tensor_<double>>>();
  rdm4fall_ = make_shared<Vec<Tensor_<double>>>();
  const bool direct4 = caspt2_direct_rdm4(*info_);
  const bool build_full_diagonal = info_->rdm4_eval() && !direct4;
  if (info_->rdm4_eval()) {
    rdm4all_ = make_shared<Vec<Tensor_<double>>>();
    if (direct4)
      cout << "    * SS-SR direct fourth-order density: weighted RDMs for all reference pairs" << endl << endl;
    else
      cout << "    * Calculating and saving rdm4" << endl << endl;
  } else {
    cout << "    * Calculating and saving rdm4f" << endl << endl;
  }

  assert(fockact_);
  shared_ptr<Denom<double>> denom;
  if (info_->sssr())
    denom = make_shared<Denom_SSSR<double>>(fockact_, nstates, info_->thresh_overlap());
  else
    denom = make_shared<Denom_MSMR<double>>(fockact_, nstates, info_->thresh_overlap());

  // Exploit bra-ket symmetry of the transition RDMs to halve the (expensive) FCI RDM
  // evaluation: for real wavefunctions  Gamma_n(ket,bra) is the pairwise index swap of
  // Gamma_n(bra,ket), i.e. sort_indices<1,0,3,2,...>.  The Fock-weighted rdm4f transposes
  // the same way because its Fock contraction is on the last index pair against a symmetric
  // Fock matrix.  So we only call the FCI for the lower triangle (jst<=ist) and derive the
  // (ist,jst) partner by transposition.
  const int nact = info_->nact();
  const double rdm4factor = 1.0 / static_cast<double>(active_.nblock() * active_.nblock());

  auto store_rdms = [&](const int bra, const int ket, shared_ptr<const RDM<1>> rdm1, shared_ptr<const RDM<2>> rdm2,
                        shared_ptr<const RDM<3>> rdm3, shared_ptr<RDM<3>> rdm4f, shared_ptr<const RDM<4>> rdm4) {
    // append denominator
    if (!info_->sssr() || bra == ket)
      denom->append(bra, ket, rdm1, rdm2, rdm3, rdm4f);

    unique_ptr<double[]> data0(new double[1]);
    data0[0] = bra == ket ? 1.0 : 0.0;
    auto rdm0t = make_shared<Tensor_<double>>(vector<IndexRange>());
    rdm0t->allocate();
    if (rdm0t->is_local())
      rdm0t->put_block(data0);
    auto rdm1t = fill_block<2,double>(rdm1, vector<int>(2,nclo), vector<IndexRange>(2,active_));
    auto rdm2t = fill_block<4,double>(rdm2, vector<int>(4,nclo), vector<IndexRange>(4,active_));
    auto rdm3t = fill_rank6_local(rdm3, static_cast<size_t>(nact), nclo, active_, 1.0);
    shared_ptr<Tensor_<double>> rdm4ft;
    if (rdm4f)
      rdm4ft = fill_rank6_local(rdm4f, static_cast<size_t>(nact), nclo, active_, rdm4factor);

    rdm0all_->emplace(bra, ket, rdm0t);
    rdm1all_->emplace(bra, ket, rdm1t);
    rdm2all_->emplace(bra, ket, rdm2t);
    rdm3all_->emplace(bra, ket, rdm3t);
    rdm4fall_->emplace(bra, ket, rdm4ft);
    if (info_->rdm4_eval()) {
      // smith_accel: a null entry marks a pair whose full rdm4 is never read (see offdiag_rdm4 below);
      // set_rdm() then sets rdm4_ to null, so an unexpected consumer fails loudly.
      shared_ptr<Tensor_<double>> rdm4t;
      if (rdm4)
        rdm4t = fill_block<8,double>(rdm4, vector<int>(8,nclo), vector<IndexRange>(8,active_));
      rdm4all_->emplace(bra, ket, rdm4t);
    }
  };

  // smith_accel: with SS-SR the full rank-8 rdm4 is consumed only for bra == ket (the four rdm4 Gammas
  // live in densityq, which runs with jst == ist == istate; make_d2_imag feeds is == js), while
  // off-diagonal pairs still need rdm1-3 and the Fock-contracted rdm4f (source terms, MS Heff,
  // density1q/density2q).  rdm34f() provides those without forming rdm4 -- the CASPT2 energy path.
  // BAGEL_SSSR_OFFDIAG_RDM4 = f (default) | full (legacy: rdm4 for every pair) | check (both; compare
  // rdm3/rdm4f of the two routes and keep the legacy values).
  const string& offdiag_mode = smith_opt::active_config().sssr_offdiag_rdm4;
  const bool skip_offdiag_rdm4 = build_full_diagonal && info_->sssr() && offdiag_mode != "full";
  if (skip_offdiag_rdm4)
    cout << "    * SS-SR: full rdm4 only for diagonal state pairs (off-diagonal pairs via rdm34f"
         << (offdiag_mode == "check" ? ", checked against rdm34" : "") << ")" << endl << endl;

  auto store_pair = [&](int bra, int ket, const RealTransitionRDM& rdm) {
    // store_rdms scales four_f in place, so build its Hermitian partner first.
    if (bra != ket) {
      auto one = rdm.one->clone();
      sort_indices<1,0,0,1,1,1>(rdm.one->data(), one->data(), nact, nact);
      auto two = rdm.two->clone();
      sort_indices<1,0,3,2,0,1,1,1>(rdm.two->data(), two->data(), nact, nact, nact, nact);
      auto three = rdm.three->clone();
      sort_indices<1,0,3,2,5,4,0,1,1,1>(rdm.three->data(), three->data(), nact, nact, nact, nact, nact, nact);
      shared_ptr<RDM<3>> four_f;
      if (rdm.four_f) {
        four_f = rdm.four_f->clone();
        sort_indices<1,0,3,2,5,4,0,1,1,1>(rdm.four_f->data(), four_f->data(), nact, nact, nact, nact, nact, nact);
      }
      shared_ptr<const RDM<4>> four;
      if (rdm.four) {
        auto partner = rdm.four->clone();
        sort_indices<1,0,3,2,5,4,7,6,0,1,1,1>(rdm.four->data(), partner->data(), nact, nact, nact, nact, nact, nact, nact, nact);
        four = partner;
      }
      store_rdms(ket, bra, one, two, three, four_f, four);
    }
    store_rdms(bra, ket, rdm.one, rdm.two, rdm.three, rdm.four_f, rdm.four);
  };

  size_t scalar_weighted_calls = 0;
  auto scalar_pair = [&](int bra, int ket) {
    RealTransitionRDM rdm;
    tie(rdm.one, rdm.two) = info_->rdm12(bra, ket);
    if (build_full_diagonal && !(skip_offdiag_rdm4 && bra != ket)) {
      tie(rdm.three, rdm.four) = info_->rdm34(bra, ket);
      rdm.four_f = info_->rdm4f_contract(rdm.three, rdm.four, fockact_);
    } else {
      ++scalar_weighted_calls;
      tie(rdm.three, rdm.four_f) = info_->rdm34f(bra, ket, fockact_);
      if (skip_offdiag_rdm4 && offdiag_mode == "check") {
        shared_ptr<const RDM<3>> rdm3_full;
        shared_ptr<const RDM<4>> rdm4_full;
        tie(rdm3_full, rdm4_full) = info_->rdm34(bra, ket);
        shared_ptr<RDM<3>> rdm4f_full = info_->rdm4f_contract(rdm3_full, rdm4_full, fockact_);
        double d3 = 0.0, d4f = 0.0, r3 = 0.0, r4f = 0.0;
        for (size_t i = 0; i != rdm.three->size(); ++i) {
          d3 = max(d3, fabs(rdm.three->data()[i] - rdm3_full->data()[i]));
          r3 = max(r3, fabs(rdm3_full->data()[i]));
          d4f = max(d4f, fabs(rdm.four_f->data()[i] - rdm4f_full->data()[i]));
          r4f = max(r4f, fabs(rdm4f_full->data()[i]));
        }
        cout << "    * rdm34f vs rdm34 (" << bra << "," << ket << "): max|d rdm3| " << scientific << setprecision(3) << d3
             << " (" << r3 << ")  max|d rdm4f| " << d4f << " (" << r4f << ")" << defaultfloat << endl;
        rdm.three = rdm3_full;      // check mode keeps the legacy values
        rdm.four_f = rdm4f_full;
      }
    }
    store_pair(bra, ket, rdm);
  };

  const bool batch_enabled = smith_opt::active_config().rdm_bra_batch;
  const double orbital_pairs = static_cast<double>(nact) * nact;
  const bool panel_fits_blas = nact > 0 && orbital_pairs * (orbital_pairs + 1) / 2 <= numeric_limits<int>::max();
  const bool eligible = nstates > 1 && panel_fits_blas && info_->sssr() && info_->do_ms() && info_->method() == "caspt2"
                     && info_->external_rdm().empty() && offdiag_mode == "f";
  const bool batch = batch_enabled && eligible;
  size_t bra_groups = 0, batches = 0, local_slabs = 0, global_slabs = 0;
  int width = 0;
  if (batch) {
    width = rdm_bra_width(nstates, info_->ciwfn()->det()->size(), nact);
    const auto& opt_cfg = smith_opt::active_config();
    FCI_bare fci_bare(info_->ciwfn());
    shared_ptr<const csf_rdm4::Table> streamed;
    auto csf_cache = admitted_csf_cache(*info_,fci_bare,fockact_,streamed);
    if (streamed) {
      if (build_full_diagonal || opt_cfg.sssr_offdiag_rdm4f == "check")
        throw xms_memory::Refused("CSF RDM cache exceeds budget for explicit rank-four or full-Gram check");
      const size_t d = streamed->ncsf(), n = streamed->norb(), p = n*n;
      if (d > static_cast<size_t>(numeric_limits<int>::max()))
        throw xms_memory::Refused("RDM: CSF vector length exceeds LP64");
      const size_t per_row = p*(p+1)/2 + 2*p;
      const size_t fixed = csf_rows::product(3,d); // C_bra, C_ket, weighted ket
      const size_t packed = csf_rows::PackedTriples::words(p);
      // Pair outputs and packed Gram columns have distinct lifetimes from
      // cimaxchunk (the row workspace in doubles). Bound their joint peak too.
      const size_t other = 2*packed + 2*p*p*p + 4*p*p + 2*p;
      size_t cap = min<size_t>(info_->cimaxchunk(), (192ull << 20)/sizeof(double));
      if (auto* pool = xms_memory::ledger()) {
        auto avail = xms_memory::fresh_capacity((cap+other)*sizeof(double));
        avail.intersect(pool->available());
        cap = min<size_t>(cap, xms_memory::remaining(avail.bytes/sizeof(double),other));
      }
      const size_t tile = csf_rows::slab_rows<xms_memory::Refused>("RDM",d,cap,fixed,per_row);
      xms_memory::Workspace work((other + fixed + tile*per_row)*sizeof(double));
      const bool all_f = opt_cfg.sssr_offdiag_rdm4f != "diag_only";
      const int limit = opt_cfg.rdm_bra_max_kets > 0 ? min(nstates,opt_cfg.rdm_bra_max_kets) : nstates;
      width = static_cast<int>(csf_rows::ket_width(limit,d,p,tile,info_->cimaxchunk(),all_f));
      std::printf("NATIVE_CSF_RDM_ROWS rows=%zu tile=%zu packed=%zu cdf_words=%zu ket_width=%d\n",
                  d,tile,packed,csf_rows::cdf_words(nstates,d,p),width);
      if (xms_memory::enabled())
        xms_memory::event("rdm","row_workspace","allocated",{fixed+tile*per_row});
      const auto ci = info_->ciwfn()->civectors();
      auto gram = [](int m, int ncol, int k, const double* a, const double* b, double beta, double* c) {
        dgemm_("T","N",m,ncol,k,1.0,a,k,b,k,beta,c,m);
      };
      using CSFAction = csf_rows::Actions<csf_rdm4::CSR>;
      using CSFTransition = csf_rows::Transition<csf_rdm4::CSR>;
      const int workers = thread_budget::worker_threads();

      // Optional Tier-1 single-bra transposed singles buffer (~249 MiB on CAS(12,12)),
      // admitted only within 512 MiB ceiling and live ledger headroom (reused across all bras).
      unique_ptr<xms_memory::Workspace> first_T_work;
      bool use_bra_first_T = false;
      {
        const size_t ft_words = csf_rows::product(d, p);
        constexpr size_t ft_cap_words = (512ull << 20) / sizeof(double);
        const size_t ijmax = static_cast<size_t>(info_->cimaxchunk());
        if (ft_words > 0 && ft_words <= ft_cap_words &&
            (ijmax == 0 || ijmax >= ft_words || ijmax >= 16000000ull)) {
          try {
            first_T_work.reset(new xms_memory::Workspace(ft_words * sizeof(double)));
            use_bra_first_T = true;
          } catch (const xms_memory::Refused&) {
            first_T_work.reset();
          }
        }
      }
      vector<double> dbra_T(use_bra_first_T ? d * p : 0);

      // Near-regular tournament orientation of K_N (max 5 kets/bra on SA8, diagonal first):
      // covers every unordered pair {u, v} (0 <= u <= v < nstates) exactly once while balancing
      // ket batch width across bras and reusing dbra_T across chunks of the same bra.
      vector<vector<int>> bra_kets(static_cast<size_t>(nstates));
      for (int u = 0; u < nstates; ++u) {
        bra_kets[static_cast<size_t>(u)].push_back(u);
        for (int v = u + 1; v < nstates; ++v) {
          const int dist = v - u;
          const int owner = (2 * dist <= nstates) ? u : v;
          const int partner = (owner == u) ? v : u;
          bra_kets[static_cast<size_t>(owner)].push_back(partner);
        }
      }

      vector<double> cb(d);
      for (int bra = 0; bra < nstates; ++bra) {
        const auto& kets = bra_kets[static_cast<size_t>(bra)];
        if (kets.empty()) continue;
        streamed->compress(ci->data(bra)->data(), cb.data());
        const CSFAction left{streamed->excitations(),d,n,cb.data(),fockact_->data(),workers};
        if (use_bra_first_T)
          left.build_first_T(dbra_T.data());
        ++bra_groups;
        for (size_t k0 = 0; k0 < kets.size(); k0 += static_cast<size_t>(width)) {
          const int nk = static_cast<int>(min<size_t>(static_cast<size_t>(width), kets.size() - k0));
          vector<shared_ptr<RDM<1>>> ones(nk);
          vector<shared_ptr<RDM<2>>> twos(nk);
          vector<csf_rows::PackedTriples> threes;
          vector<unique_ptr<csf_rows::PackedTriples>> fours(nk);
          threes.reserve(nk);
          {
            vector<double> ck(d * nk);
            vector<CSFTransition> group;
            group.reserve(nk);
            for (int j = 0; j < nk; ++j) {
              const int ket = kets[k0 + static_cast<size_t>(j)];
              const double* c_ket_ptr = cb.data();
              if (ket != bra) {
                double* const column = ck.data() + static_cast<size_t>(j) * d;
                streamed->compress(ci->data(ket)->data(), column);
                c_ket_ptr = column;
              }
              const CSFAction right{streamed->excitations(),d,n,c_ket_ptr,fockact_->data(),workers};
              ones[j] = make_shared<RDM<1>>(nact);
              twos[j] = make_shared<RDM<2>>(nact);
              threes.emplace_back(n);
              if (all_f || bra == ket) fours[j].reset(new csf_rows::PackedTriples(n));
              group.push_back(CSFTransition{right,ones[j]->data(),twos[j]->data(),&threes.back(),fours[j].get()});
            }
            csf_rows::transitions(left,group.data(),nk,tile,gram,use_bra_first_T ? dbra_T.data() : nullptr);
          }
          ++batches;
          const size_t half = p * (p + 1) / 2;
          const size_t batch_tile = (nk > 1)
              ? min<size_t>(tile, max<size_t>(64, (48ull << 20) / (sizeof(double) * max<size_t>(1, half))))
              : tile;
          local_slabs += (d - 1) / batch_tile + 1;
          // The ket columns and excitation panels are dead. Reuse a single RDM<3>
          // scratch pair across all orientations to avoid repeated 23 MiB zero-allocations.
          shared_ptr<RDM<3>> three_buf = make_shared<RDM<3>>(nact);
          shared_ptr<RDM<3>> four_f_buf;
          if (all_f) four_f_buf = make_shared<RDM<3>>(nact);
          for (int j = 0; j < nk; ++j) {
            const int ket = kets[k0 + static_cast<size_t>(j)];
            auto& one = ones[j];
            auto& two = twos[j];
            auto store = [&](int b, int k, bool transpose) {
              threes[j].expand(three_buf->data(), transpose);
              shared_ptr<RDM<3>> four_f;
              if (fours[j]) {
                if (!four_f_buf) four_f_buf = make_shared<RDM<3>>(nact);
                fours[j]->expand(four_f_buf->data(), transpose);
                four_f = four_f_buf;
              }
              store_rdms(b, k, one, two, three_buf, four_f, nullptr);
            };
            store(bra,ket,true);
            if (bra != ket) {
              auto one_t = one->clone();
              auto two_t = two->clone();
              sort_indices<1,0,0,1,1,1>(one->data(),one_t->data(),nact,nact);
              sort_indices<1,0,3,2,0,1,1,1>(two->data(),two_t->data(),nact,nact,nact,nact);
              one = std::move(one_t);
              two = std::move(two_t);
              store(ket,bra,false);
            }
          }
        }
      }
      if (xms_memory::enabled())
        xms_memory::event("rdm","row_workspace","last_read",{fixed+tile*per_row});
    } else if (csf_cache) {
      if (xms_memory::enabled()) {
        xms_memory::event("rdm", "C", "allocated", {csf_cache->c_all.size()});
        xms_memory::event("rdm", "DF", "allocated", {csf_cache->df_all.size()});
      }
      const string& offdiag_rdm4f_mode = opt_cfg.sssr_offdiag_rdm4f;
      const bool diag_only_rdm4f = info_->sssr() && info_->method() == "caspt2" && offdiag_rdm4f_mode == "diag_only";
      const bool check_rdm4f = info_->sssr() && info_->method() == "caspt2" && offdiag_rdm4f_mode == "check";
      if (diag_only_rdm4f) {
        cout << "    * SS-SR: diagonal-only rdm4f + exact canonical 3-pair RDM34F" << endl << endl;
      } else if (check_rdm4f) {
        cout << "    * SS-SR: checking canonical 3-pair RDM34F against full Gram (keeping diag-only offdiag null)" << endl << endl;
      }

      struct BraBatchJob {
        int bra;
        vector<int> kets;
        size_t orig_idx;
      };
      vector<int> full_diag_states;
      vector<BraBatchJob> jobs;

      // Near-regular tournament orientation of K_N (5:4 on SA8, exact 3:3 on SA5):
      // every unordered pair {u, v} (0 <= u <= v < nstates) appears exactly once,
      // eliminating the 8:1 triangular straggler and unlocking 1-wave 8x2 / 8x3 / 8x4 teams.
      vector<vector<int>> bra_kets(static_cast<size_t>(nstates));
      for (int u = 0; u < nstates; ++u) {
        if (build_full_diagonal) {
          full_diag_states.push_back(u);
        } else {
          bra_kets[static_cast<size_t>(u)].push_back(u);
        }
        for (int v = u + 1; v < nstates; ++v) {
          const int d = v - u;
          const int owner = (2 * d <= nstates) ? u : v;
          const int partner = (owner == u) ? v : u;
          bra_kets[static_cast<size_t>(owner)].push_back(partner);
        }
      }
      for (int b = 0; b < nstates; ++b) {
        const auto& ks = bra_kets[static_cast<size_t>(b)];
        if (ks.empty()) continue;
        ++bra_groups;
        for (size_t k0 = 0; k0 < ks.size(); k0 += static_cast<size_t>(width)) {
          const size_t k1 = min<size_t>(ks.size(), k0 + static_cast<size_t>(width));
          vector<int> chunk(ks.begin() + k0, ks.begin() + k1);
          jobs.push_back(BraBatchJob{b, std::move(chunk), jobs.size()});
          ++batches;
        }
      }

      // Handle any full diagonal states (when direct4 == false) via legacy path first.
      for (int state : full_diag_states)
        store_pair(state, state, full_diagonal_rdm(*info_, state, fockact_));

      // Sort jobs by descending ket count (LPT scheduling) so widest bras start first.
      vector<size_t> order(jobs.size());
      iota(order.begin(), order.end(), size_t{0});
      stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return jobs[a].kets.size() > jobs[b].kets.size();
      });

      const size_t n_jobs = jobs.size();
      vector<vector<RealTransitionRDM>> job_results(n_jobs);
      vector<size_t> job_slabs(n_jobs, 0);
      vector<double> job_max_d3(n_jobs, 0.0);
      vector<double> job_max_d4f(n_jobs, 0.0);

      // With near-regular tournament jobs (max_kets * n_jobs <= 1.5 * total_kets), allow all
      // n_jobs teams in 1 wave so SA8 runs 8x2/8x3/8x4 and SA5 runs 5x3/5x4/5x6 cleanly.
      size_t total_kets = 0, max_kets = 1;
      for (const auto& jb : jobs) {
        total_kets += jb.kets.size();
        max_kets = max(max_kets, jb.kets.size());
      }
      const int balanced_cap = (max_kets * n_jobs * 2 <= total_kets * 3)
          ? max(1, static_cast<int>(n_jobs))
          : max(1, static_cast<int>(total_kets / max_kets));
      const size_t p_act = csf_cache->p;
      const size_t half_act = p_act * (p_act + 1) / 2;
      const size_t nact6 = static_cast<size_t>(nact) * nact * nact * nact * nact * nact;
      const size_t slab_par_bytes = 64ull * 1024ull * 1024ull;
      const size_t worker_bytes =
          slab_par_bytes +
          half_act * (p_act * (max_kets + 1)) * sizeof(double) +
          csf_cache->rows * p_act * sizeof(double) +
          4ull * 1024ull * 1024ull;
      const size_t results_bytes = (total_kets + (diag_only_rdm4f ? static_cast<size_t>(nstates) : total_kets)) * nact6 * sizeof(double);
      const size_t extra_reserved = csf_cache->bytes() + results_bytes;
      const bool allow_local_par = smith_opt::can_parallel_local_states(opt_cfg, static_cast<int>(n_jobs));

      thread_budget::StateSchedule sched;
      if (allow_local_par) {
        const int total_p = thread_budget::total_threads();
        const size_t budget_bytes = smith_opt::state_memory_budget_bytes(
            opt_cfg, smith_opt::StateMemoryPhase::Denom, worker_bytes, extra_reserved);
        const int eff_jobs = (opt_cfg.state_teams > 0)
            ? static_cast<int>(n_jobs)
            : min(static_cast<int>(n_jobs), balanced_cap);
        sched = thread_budget::choose_state_schedule(
            eff_jobs, total_p, worker_bytes, budget_bytes,
            opt_cfg.state_teams, opt_cfg.state_inner_threads);
      }

      const size_t slab_budget = (sched.outer_teams > 1) ? slab_par_bytes : (192ull * 1024ull * 1024ull);
      auto run_one_job = [&](const size_t job_idx) {
        const auto& jb = jobs[job_idx];
        const size_t nk = jb.kets.size();
        vector<RealTransitionRDM> out(nk);
        vector<shared_ptr<const RDM<2>>> rdm2_vec(nk);
        vector<uint8_t> need_4f(nk, 1);
        for (size_t i = 0; i < nk; ++i) {
          tie(out[i].one, out[i].two) = fci_bare.rdm12_from_csf_cache(*csf_cache, jb.bra, jb.kets[i]);
          rdm2_vec[i] = out[i].two;
          if (diag_only_rdm4f && jb.bra != jb.kets[i])
            need_4f[i] = 0;
        }
        size_t slabs_here = 0;
        auto higher = fci_bare.rdm34f_bra_batch_canonical(
            jb.bra, jb.kets, need_4f, rdm2_vec, fockact_, *csf_cache, slab_budget, 0, &slabs_here);
        if (check_rdm4f) {
          auto ref_higher = fci_bare.rdm34f_bra_batch_cached(
              jb.bra, jb.kets, rdm2_vec, fockact_, *csf_cache, slab_budget, 0, nullptr);
          double d3 = 0.0, d4f = 0.0;
          for (size_t i = 0; i < nk; ++i) {
            const auto& r3_can = get<0>(higher.at(i));
            const auto& r4_can = get<1>(higher.at(i));
            const auto& r3_ref = get<0>(ref_higher.at(i));
            const auto& r4_ref = get<1>(ref_higher.at(i));
            for (size_t e = 0; e < r3_can->size(); ++e) {
              d3 = max(d3, fabs(r3_can->data()[e] - r3_ref->data()[e]));
              if (r4_can) d4f = max(d4f, fabs(r4_can->data()[e] - r4_ref->data()[e]));
            }
          }
          job_max_d3[job_idx] = d3;
          job_max_d4f[job_idx] = d4f;
          if (!std::isfinite(d3) || !std::isfinite(d4f) || d3 > 1.0e-11 || d4f > 1.0e-11) {
            throw runtime_error("RDM34F_CANONICAL_CHECK failed: discrepancy exceeds 1e-11");
          }
        }
        for (size_t i = 0; i < nk; ++i) {
          tie(out[i].three, out[i].four_f) = higher.at(i);
          if (check_rdm4f && jb.bra != jb.kets[i])
            out[i].four_f.reset();
        }
        job_results[job_idx] = std::move(out);
        job_slabs[job_idx] = slabs_here;
      };

      if (sched.outer_teams > 1) {
        thread_budget::ScopedNestedBudget nested(sched.outer_teams, sched.inner_threads);
        thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
        #pragma omp parallel num_threads(sched.outer_teams) proc_bind(spread)
#endif
        {
          thread_budget::ScopedWorkerBudget wb(sched.inner_threads);
#ifdef _OPENMP
          #pragma omp for schedule(dynamic, 1)
#endif
          for (size_t oidx = 0; oidx < n_jobs; ++oidx) {
            if (exc.has_exception()) continue;
            exc.run([&]() { run_one_job(order[oidx]); });
          }
        }
        exc.rethrow_if_any();
      } else {
        for (size_t oidx = 0; oidx < n_jobs; ++oidx)
          run_one_job(order[oidx]);
      }

      if (check_rdm4f) {
        double d3_all = 0.0, d4f_all = 0.0;
        for (size_t j = 0; j < n_jobs; ++j) {
          d3_all = max(d3_all, job_max_d3[j]);
          d4f_all = max(d4f_all, job_max_d4f[j]);
        }
        std::printf("RDM34F_CANONICAL_CHECK max_d3=%.3e max_d4f=%.3e\n", d3_all, d4f_all);
      }

      for (size_t j = 0; j < n_jobs; ++j) {
        local_slabs += job_slabs[j];
        std::printf("NATIVE_CSF_RDM34F bra=%d kets=%zu rows=%zu\n",
                    jobs[j].bra, jobs[j].kets.size(), csf_cache->rows);
      }
      // Retain bounded StateRdmCache for downstream direct4 / CI_contr reuse on gradient runs;
      // release immediately on energy-only runs or huge (>512 MiB) active spaces.
      if (info_->rdm4_eval() && csf_cache->bytes() <= 512ULL * 1024ULL * 1024ULL) {
        csf_rdm_cache_ = csf_cache;
      }
      if (xms_memory::enabled())
        xms_memory::event("rdm", "CDF", csf_rdm_cache_ ? "retained" : "last_read",
                          {csf_cache->bytes() / sizeof(double)});
      csf_cache.reset();

      // Flatten computed upper-triangle pairs for parallel adjoint + denom->append + fill_block.
      struct PairEntry {
        int bra;
        int ket;
        RealTransitionRDM rdm;
      };
      vector<PairEntry> upper_pairs;
      upper_pairs.reserve(total_kets);
      for (size_t j = 0; j < n_jobs; ++j) {
        const int bra = jobs[j].bra;
        const auto& kets = jobs[j].kets;
        auto& res = job_results[j];
        for (size_t i = 0; i < kets.size(); ++i)
          upper_pairs.push_back(PairEntry{bra, kets[i], std::move(res[i])});
      }
      job_results.clear();

      const bool par_store = smith_opt::can_parallel_smith_states(
          opt_cfg, /*shared_windows_are_local=*/true, static_cast<int>(upper_pairs.size()));
      const int store_total_p = thread_budget::total_threads();
      const size_t store_worker_bytes = 4ull * nact6 * sizeof(double) + 2ull * 1024ull * 1024ull;
      thread_budget::StateSchedule store_sched;
      if (par_store) {
        const size_t budget_bytes = smith_opt::state_memory_budget_bytes(
            opt_cfg, smith_opt::StateMemoryPhase::Denom, store_worker_bytes);
        store_sched = thread_budget::choose_state_schedule(
            static_cast<int>(upper_pairs.size()), store_total_p, store_worker_bytes, budget_bytes,
            opt_cfg.state_teams, opt_cfg.state_inner_threads);
      }

      if (par_store && store_sched.outer_teams > 1) {
        // 1. Expand upper-triangle pairs into full (bra, ket) + Hermitian (ket, bra) list.
        struct StoredTensorSlot {
          int bra = 0;
          int ket = 0;
          shared_ptr<Tensor_<double>> r0, r1, r2, r3, r4f, r4;
        };
        vector<size_t> diag_indices;
        for (size_t idx = 0; idx < upper_pairs.size(); ++idx) {
          if (upper_pairs[idx].bra == upper_pairs[idx].ket)
            diag_indices.push_back(idx);
        }

        // Parallel Denom_SSSR::append on diagonal states (writes disjoint shalf_[tag][ist] & work_[tag][ist]).
        if (info_->sssr() && !diag_indices.empty()) {
          const int append_teams = min(store_sched.outer_teams, static_cast<int>(diag_indices.size()));
          thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
          #pragma omp parallel num_threads(append_teams)
#endif
          {
            thread_budget::ScopedWorkerBudget wb(1);
#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (size_t d = 0; d < diag_indices.size(); ++d) {
              if (exc.has_exception()) continue;
              exc.run([&]() {
                const auto& pe = upper_pairs[diag_indices[d]];
                denom->append(pe.bra, pe.ket, pe.rdm.one, pe.rdm.two, pe.rdm.three, pe.rdm.four_f);
              });
            }
          }
          exc.rethrow_if_any();
        } else if (!info_->sssr()) {
          for (const auto& pe : upper_pairs) {
            denom->append(pe.bra, pe.ket, pe.rdm.one, pe.rdm.two, pe.rdm.three, pe.rdm.four_f);
          }
        }

        // Parallel Hermitian adjoint + scale + local-RMA fill_block into indexed slots.
        // Slot layout: each upper_pairs[idx] owns slot 2*idx (primary) and (if bra!=ket) slot 2*idx+1 (adjoint).
        vector<StoredTensorSlot> slots(upper_pairs.size() * 2);
        vector<uint8_t> slot_valid(upper_pairs.size() * 2, 0);
        auto fill_one_slot = [&](StoredTensorSlot& slot, const int bra, const int ket,
                                 shared_ptr<const RDM<1>> rdm1, shared_ptr<const RDM<2>> rdm2,
                                 shared_ptr<const RDM<3>> rdm3, shared_ptr<RDM<3>> rdm4f,
                                 shared_ptr<const RDM<4>> rdm4) {
          if (rdm4f)
            rdm4f->scale(rdm4factor);
          unique_ptr<double[]> data0(new double[1]);
          data0[0] = bra == ket ? 1.0 : 0.0;
          auto rdm0t = make_shared<Tensor_<double>>(vector<IndexRange>());
          rdm0t->allocate();
          if (rdm0t->is_local())
            rdm0t->put_block(data0);
          slot.bra = bra;
          slot.ket = ket;
          slot.r0 = rdm0t;
          slot.r1 = fill_block<2,double>(rdm1, vector<int>(2,nclo), vector<IndexRange>(2,active_));
          slot.r2 = fill_block<4,double>(rdm2, vector<int>(4,nclo), vector<IndexRange>(4,active_));
          slot.r3 = fill_block<6,double>(rdm3, vector<int>(6,nclo), vector<IndexRange>(6,active_));
          if (rdm4f)
            slot.r4f = fill_block<6,double>(rdm4f, vector<int>(6,nclo), vector<IndexRange>(6,active_));
          if (info_->rdm4_eval() && rdm4)
            slot.r4 = fill_block<8,double>(rdm4, vector<int>(8,nclo), vector<IndexRange>(8,active_));
        };

        const int fill_teams = min(store_sched.outer_teams, max(1, static_cast<int>(upper_pairs.size())));
        thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
        #pragma omp parallel num_threads(fill_teams)
#endif
        {
          thread_budget::ScopedWorkerBudget wb(1);
#ifdef _OPENMP
          #pragma omp for schedule(dynamic, 1)
#endif
          for (size_t idx = 0; idx < upper_pairs.size(); ++idx) {
            if (exc.has_exception()) continue;
            exc.run([&]() {
              auto& pe = upper_pairs[idx];
              const int bra = pe.bra;
              const int ket = pe.ket;
              auto& rdm = pe.rdm;
              if (bra != ket) {
                auto one = rdm.one->clone();
                sort_indices<1,0,0,1,1,1>(rdm.one->data(), one->data(), nact, nact);
                auto two = rdm.two->clone();
                sort_indices<1,0,3,2,0,1,1,1>(rdm.two->data(), two->data(), nact, nact, nact, nact);
                auto three = rdm.three->clone();
                sort_indices<1,0,3,2,5,4,0,1,1,1>(rdm.three->data(), three->data(), nact, nact, nact, nact, nact, nact);
                shared_ptr<RDM<3>> four_f;
                if (rdm.four_f) {
                  four_f = rdm.four_f->clone();
                  sort_indices<1,0,3,2,5,4,0,1,1,1>(rdm.four_f->data(), four_f->data(), nact, nact, nact, nact, nact, nact);
                }
                shared_ptr<const RDM<4>> four;
                if (rdm.four) {
                  auto partner = rdm.four->clone();
                  sort_indices<1,0,3,2,5,4,7,6,0,1,1,1>(rdm.four->data(), partner->data(), nact, nact, nact, nact, nact, nact, nact, nact);
                  four = partner;
                }
                fill_one_slot(slots[2 * idx + 1], ket, bra, one, two, three, four_f, four);
                slot_valid[2 * idx + 1] = 1;
              }
              fill_one_slot(slots[2 * idx], bra, ket, rdm.one, rdm.two, rdm.three, rdm.four_f, rdm.four);
              slot_valid[2 * idx] = 1;
              // Release host RDM buffers early.
              rdm = RealTransitionRDM{};
            });
          }
        }
        exc.rethrow_if_any();

        // Deterministic post-join emplace into shared maps.
        for (size_t s = 0; s < slots.size(); ++s) {
          if (!slot_valid[s]) continue;
          auto& sl = slots[s];
          rdm0all_->emplace(sl.bra, sl.ket, sl.r0);
          rdm1all_->emplace(sl.bra, sl.ket, sl.r1);
          rdm2all_->emplace(sl.bra, sl.ket, sl.r2);
          rdm3all_->emplace(sl.bra, sl.ket, sl.r3);
          rdm4fall_->emplace(sl.bra, sl.ket, sl.r4f);
          if (info_->rdm4_eval())
            rdm4all_->emplace(sl.bra, sl.ket, sl.r4);
        }
      } else {
        for (auto& pe : upper_pairs) {
          store_pair(pe.bra, pe.ket, pe.rdm);
          pe.rdm = RealTransitionRDM{};
        }
      }
    } else {
      int previous_bra = -1;
      auto full = [&](int state) {
        store_pair(state, state, full_diagonal_rdm(*info_, state, fockact_));
      };
      auto weighted = [&](int bra, const vector<int>& kets) {
        size_t slabs = 0;
        auto rdms = weighted_rdm_bra_batch(*info_, bra, kets, fockact_, slabs);
        for (size_t i = 0; i != kets.size(); ++i)
          store_pair(bra, kets[i], rdms[i]);
        local_slabs += slabs;
        ++batches;
        if (bra != previous_bra)
          ++bra_groups;
        previous_bra = bra;
      };
      for_each_rdm_bra_batch(nstates, build_full_diagonal, width, full, weighted);
    }
    vector<size_t> rank_slabs(mpi__->size());
    mpi__->allgather(&local_slabs, 1, rank_slabs.data(), 1);
    global_slabs = accumulate(rank_slabs.begin(), rank_slabs.end(), size_t(0));
  } else {
    for (int ket = 0; ket != nstates; ++ket)
      for (int bra = 0; bra <= ket; ++bra)
        scalar_pair(bra, ket);
  }
  const size_t full_diagonals = build_full_diagonal ? nstates : 0;
  if (xms_memory::enabled()) {
    // Count only materialized windows. Off-diagonal rdm4 and rdm4f
    // entries can be null depending on the SS-SR/direct4 settings.
    auto trace_pairs = [](const char* object, const shared_ptr<Vec<Tensor_<double>>>& pairs) {
      if (!pairs) return;
      size_t elements = 0;
      for (const auto& entry : *pairs)
        if (entry.second && entry.second->allocated())
          elements += entry.second->storage_window().localsize();
      if (elements)
        xms_memory::event("rdm", object, "retained", {elements});
    };
    trace_pairs("rdm3", rdm3all_);
    trace_pairs("rdm4f", rdm4fall_);
    trace_pairs("rdm4", rdm4all_);
  }
  const size_t pairs = static_cast<size_t>(nstates) * (static_cast<size_t>(nstates) + 1) / 2;
  cout << "    * RDM bra batch: mode=" << (batch ? "shared" : "pair")
       << " eligible_pairs=" << (eligible ? pairs - full_diagonals : 0)
       << " bra_groups=" << bra_groups << " batch_calls=" << batches << " max_kets=" << width
       << " full_diagonals=" << full_diagonals << " scalar_weighted_calls=" << scalar_weighted_calls;
  if (batch)
    cout << " local_ebra_slabs=" << local_slabs << " global_ebra_slabs=" << global_slabs;
  cout << endl;

  denom->compute();
  denom_ = denom;
}


template<>
void SpinFreeMethod<complex<double>>::feed_rdm_denom() {
  const int nclo = info_->nclosed();
  const int nstates = info_->ciwfn()->nstates();
  rdm0all_ = make_shared<Vec<Tensor_<complex<double>>>>();
  rdm1all_ = make_shared<Vec<Tensor_<complex<double>>>>();
  rdm2all_ = make_shared<Vec<Tensor_<complex<double>>>>();
  rdm3all_ = make_shared<Vec<Tensor_<complex<double>>>>();
  rdm4fall_ = make_shared<Vec<Tensor_<complex<double>>>>();
  if (info_->rdm4_eval()) {
    rdm4all_ = make_shared<Vec<Tensor_<complex<double>>>>();
    cout << "    * Calculating and saving rdm4" << endl << endl;
  } else {
    cout << "    * Calculating and saving rdm4f" << endl << endl;
  }

  assert(fockact_);
  shared_ptr<Denom<complex<double>>> denom;
  if (info_->sssr())
    denom = make_shared<Denom_SSSR<complex<double>>>(fockact_, nstates, info_->thresh_overlap());
  else
    denom = make_shared<Denom_MSMR<complex<double>>>(fockact_, nstates, info_->thresh_overlap());

  // TODO this can be reduced to half by bra-ket symmetry
  for (int ist = 0; ist != nstates; ++ist) {
    for (int jst = 0; jst != nstates; ++jst) {

      shared_ptr<const Kramers<2,ZRDM<1>>> rdm1;
      shared_ptr<const Kramers<4,ZRDM<2>>> rdm2;
      shared_ptr<const Kramers<6,ZRDM<3>>> rdm3;
      shared_ptr<Kramers<6,ZRDM<3>>> rdm4f;
      shared_ptr<const Kramers<8,ZRDM<4>>> rdm4;
      tie(rdm1, rdm2) = info_->rdm12(jst, ist);
      if (info_->rdm4_eval()) {
        tie(rdm3, rdm4) = info_->rdm34(jst, ist);
        rdm4f = info_->rdm4f_contract(rdm3, rdm4, fockact_);
      } else {
        tie(rdm3, rdm4f) = info_->rdm34f(jst, ist, fockact_);
      }
      shared_ptr<const Kramers<6,ZRDM<3>>> rdm4fe = rdm4f->copy();

      auto rdm1ex  = expand_kramers(rdm1, info_->nact());
      auto rdm2ex  = expand_kramers(rdm2, info_->nact());
      auto rdm3ex  = expand_kramers(rdm3, info_->nact());
      auto rdm4fex = expand_kramers(rdm4fe, info_->nact());
      if (!info_->sssr() || jst == ist) {
        denom->append(jst, ist, rdm1ex, rdm2ex, rdm3ex, rdm4fex);
      }

      auto rdm0t = make_shared<Tensor_<complex<double>>>(vector<IndexRange>());
      unique_ptr<complex<double>[]> data0(new complex<double>[1]);
      data0[0] = jst == ist ? 1.0 : 0.0;
      rdm0t->allocate();
      if (rdm0t->is_local())
        rdm0t->put_block(data0);

      const int n = info_->nact();
//#define ALL_KRAMERS
#ifndef ALL_KRAMERS
      auto rdm1x = rdm1ex->clone();
      auto rdm2x = rdm2ex->clone();
      auto rdm3x = rdm3ex->clone();
      auto rdm4fx = rdm4fex->clone();
      const double rdm4factor = 1.0 / static_cast<double>(active_.nblock() * active_.nblock());
      rdm4fex->scale(rdm4factor);
      sort_indices<1,0,0,1,1,1>        (rdm1ex->data(), rdm1x->data(), 2*n, 2*n);
      sort_indices<1,0,3,2,0,1,1,1>    (rdm2ex->data(), rdm2x->data(), 2*n, 2*n, 2*n, 2*n);
      sort_indices<1,0,3,2,5,4,0,1,1,1>(rdm3ex->data(), rdm3x->data(), 2*n, 2*n, 2*n, 2*n, 2*n, 2*n);
      sort_indices<1,0,3,2,5,4,0,1,1,1>(rdm4fex->data(), rdm4fx->data(), 2*n, 2*n, 2*n, 2*n, 2*n, 2*n);
      auto rdm1t = fill_block<2,complex<double>>(rdm1x, vector<int>(2,nclo*2), vector<IndexRange>(2,active_));
      auto rdm2t = fill_block<4,complex<double>>(rdm2x, vector<int>(4,nclo*2), vector<IndexRange>(4,active_));
      auto rdm3t = fill_block<6,complex<double>>(rdm3x, vector<int>(6,nclo*2), vector<IndexRange>(6,active_));
      auto rdm4ft = fill_block<6,complex<double>>(rdm4fx, vector<int>(6,nclo*2), vector<IndexRange>(6,active_));
#else
      shared_ptr<Kramers<2,ZRDM<1>>> rdm1x = rdm1->copy();
      shared_ptr<Kramers<4,ZRDM<2>>> rdm2x = rdm2->copy();
      shared_ptr<Kramers<6,ZRDM<3>>> rdm3x = rdm3->copy();
      shared_ptr<Kramers<6,ZRDM<3>>> rdm4fx = rdm4f->copy();
      auto j1 = rdm1x->begin();
      auto j2 = rdm2x->begin();
      auto j3 = rdm3x->begin();
      auto j4 = rdm4fx->begin();
      const double rdm4factor = 1.0 / static_cast<double>(active_.nblock() * active_.nblock());
      for (auto& i : *rdm1) sort_indices<1,0,0,1,1,1>        (i.second->data(), (*j1++).second->data(), n, n);
      for (auto& i : *rdm2) sort_indices<1,0,3,2,0,1,1,1>    (i.second->data(), (*j2++).second->data(), n, n, n, n);
      for (auto& i : *rdm3) sort_indices<1,0,3,2,5,4,0,1,1,1>(i.second->data(), (*j3++).second->data(), n, n, n, n, n, n);
      for (auto& i : *rdm4f) {
        ((*j4++).second)->scale(rdm4factor);
        sort_indices<1,0,3,2,5,4,0,1,1,1>(i.second->data(), (*j4).second->data(), n, n, n, n, n, n);
      }
      auto rdm1t = fill_block<2,complex<double>,ZRDM<1>>(rdm1x, vector<int>(2,nclo*2), vector<IndexRange>(2,active_));
      auto rdm2t = fill_block<4,complex<double>,ZRDM<2>>(rdm2x, vector<int>(4,nclo*2), vector<IndexRange>(4,active_));
      auto rdm3t = fill_block<6,complex<double>,ZRDM<3>>(rdm3x, vector<int>(6,nclo*2), vector<IndexRange>(6,active_));
      auto rdm4ft = fill_block<6,complex<double>,ZRDM<3>>(rdm4fx, vector<int>(6,nclo*2), vector<IndexRange>(6,active_));
#endif
      rdm0all_->emplace(ist, jst, rdm0t);
      rdm1all_->emplace(ist, jst, rdm1t);
      rdm2all_->emplace(ist, jst, rdm2t);
      rdm3all_->emplace(ist, jst, rdm3t);
      rdm4fall_->emplace(ist, jst, rdm4ft);
      if (info_->rdm4_eval()) {
//#define RDM4_KRAMERS
#ifdef RDM4_KRAMERS
        auto rdm4x = make_shared<Kramers<8,ZRDM<4>>>();
        rdm4x->set_perm(rdm4->perm());
        for (auto& i : *rdm4) {
          shared_ptr<ZRDM<4>> data = i.second->clone();
          sort_indices<1,0,3,2,5,4,7,6,0,1,1,1>(i.second->data(), data->data(), n, n, n, n, n, n, n, n);
          rdm4x->emplace(i.first.perm({1,0,3,2,5,4,7,6}), data);
        }
        auto rdm4t = fill_block<8,complex<double>,ZRDM<4>>(rdm4x, vector<int>(8,nclo*2), vector<IndexRange>(8,active_));
#else
        auto rdm4ex  = expand_kramers(rdm4, info_->nact());
        auto rdm4x = rdm4ex->clone();
        sort_indices<1,0,3,2,5,4,7,6,0,1,1,1>(rdm4ex->data(), rdm4x->data(), 2*n, 2*n, 2*n, 2*n, 2*n, 2*n, 2*n, 2*n);
        auto rdm4t = fill_block<8,complex<double>>(rdm4x, vector<int>(8,nclo*2), vector<IndexRange>(8,active_));
#endif
        rdm4all_->emplace(ist, jst, rdm4t);
      }
    }
  }
  denom->compute();
  denom_ = denom;
}


template<>
shared_ptr<Matrix> SpinFreeMethod<double>::feed_rdm_2fderiv(shared_ptr<const SMITH_Info<double>> info, shared_ptr<const Matrix> fockact, const int istate) {
  const int nact = info->nact();
  const int ndet = info->ref()->civectors()->data(istate)->size();
  auto rdm1d_full = make_shared<Matrix>(ndet, nact * nact);
  {
    shared_ptr<Dvec> rdm1a = info->ref()->rdm1deriv(istate);
    for (int i = 0; i != nact * nact; ++i)
      copy_n(rdm1a->data(i)->data(), ndet, rdm1d_full->element_ptr(0, i));
  }
  shared_ptr<Matrix> rdm2fd = info->ref()->rdm2fderiv(istate, fockact, rdm1d_full);

  return rdm2fd;
}


template<>
tuple<shared_ptr<VectorB>, shared_ptr<Matrix>,shared_ptr<Matrix>, shared_ptr<Matrix>>
  SpinFreeMethod<double>::feed_rdm_deriv(shared_ptr<const SMITH_Info<double>> info,
      shared_ptr<const Matrix> fockact, const int istate, const size_t offset, const size_t size, shared_ptr<const Matrix> rdm2fd_in) {

  const int nact = info->nact();
  auto rdm0d = make_shared<VectorB>(size);
  copy_n(info->ref()->civectors()->data(istate)->data() + offset, size, rdm0d->data());

  const int ndet = info->ref()->civectors()->data(istate)->size();
  auto rdm1d_full = make_shared<Matrix>(ndet, nact * nact);
  auto rdm1d = make_shared<Matrix>(size, nact * nact);
  {
    shared_ptr<Dvec> rdm1a = info->ref()->rdm1deriv(istate);
    auto fill2 = [&offset, &size](shared_ptr<const Dvec> in, shared_ptr<Matrix> out) {
      assert(out->mdim() == in->ij());
      for (int i = 0; i != in->ij(); ++i)
        copy_n(in->data(i)->data() + offset, size, out->element_ptr(0, i));
    };
    fill2(rdm1a, rdm1d);

    for (int i = 0; i != nact * nact; ++i)
      copy_n(rdm1a->data(i)->data(), ndet, rdm1d_full->element_ptr(0, i));
  }

  shared_ptr<Matrix> rdm2d;
  shared_ptr<Matrix> rdm3fd;

  // Recycle [J|k+l|0] = <J|m+k+ln|0> f_mn.
  tie(rdm2d, rdm3fd) = info->ref()->rdm3deriv(istate, fockact, offset, size, rdm1d_full, rdm2fd_in);

  return tie(rdm0d, rdm1d, rdm2d, rdm3fd);
}


template<>
std::shared_ptr<CIWfn> SpinFreeMethod<double>::rotate_ciwfn(std::shared_ptr<const CIWfn> input, const Matrix& rotation) const {
  // construct CIWfn
  const int nstates = input->nstates();
  assert(rotation.ndim() == rotation.mdim() && rotation.ndim() == nstates);
  shared_ptr<const Dvec> dvec = input->civectors();
  shared_ptr<Dvec> new_dvec = dvec->clone();
  vector<shared_ptr<Civector<double>>> civecs = dvec->dvec();
  vector<shared_ptr<Civector<double>>> new_civecs = new_dvec->dvec();

  for (int jst =0; jst != nstates; ++jst) {
    for (int ist =0; ist != nstates; ++ist)
      new_civecs[jst]->ax_plus_y(rotation(ist,jst), civecs[ist]);
  }

  vector<double> energies(nstates);
  for (int i = 0; i != nstates; ++i)
    energies[i] = input->energy(i);
  return make_shared<CIWfn>(input->geom(), input->ncore(), input->nact(), nstates, energies, new_dvec, input->det());
}


template<>
std::shared_ptr<RelCIWfn> SpinFreeMethod<std::complex<double>>::rotate_ciwfn(std::shared_ptr<const RelCIWfn> input, const ZMatrix& rotation) const {
  // construct CIWfn
  // TODO:  Verify this chunk of code carefully
  const int nstates = input->nstates();
  assert(rotation.ndim() == rotation.mdim() && rotation.ndim() == nstates);
  shared_ptr<const RelZDvec> dvec = input->civectors();
  shared_ptr<RelZDvec> new_dvec = dvec->clone();

  map<pair<int, int>, shared_ptr<Dvector<complex<double>>>> dvecs = dvec->dvecs();
  map<pair<int, int>, shared_ptr<Dvector<complex<double>>>> new_dvecs = new_dvec->dvecs();

  for (auto& i: dvecs) {
    vector<shared_ptr<Civector<complex<double>>>> civecs = dvecs.at(i.first)->dvec();
    vector<shared_ptr<Civector<complex<double>>>> new_civecs = new_dvecs.at(i.first)->dvec();
    for (int jst =0; jst != nstates; ++jst)
      for (int ist =0; ist != nstates; ++ist)
        new_civecs[jst]->ax_plus_y(rotation(ist,jst), civecs[ist]);
  }

  vector<double> energies(nstates);
  for (int i = 0; i != nstates; ++i)
    energies[i] = input->energy(i);
  return make_shared<RelCIWfn>(input->geom(), input->ncore(), input->nact(), nstates, energies, new_dvec, input->det());
}


template<>
shared_ptr<ZMatrix> SpinFreeMethod<complex<double>>::feed_rdm_2fderiv(shared_ptr<const SMITH_Info<complex<double>>> info, shared_ptr<const ZMatrix> fockact, const int istate) {
  throw logic_error("SpinFreeMethod::feed_rdm_2fderiv is not implemented for relativistic cases.");
  shared_ptr<ZMatrix> dum;
  return dum;
}


template<>
tuple<shared_ptr<ZVectorB>, shared_ptr<ZMatrix>, shared_ptr<ZMatrix>, shared_ptr<ZMatrix>>
  SpinFreeMethod<complex<double>>::feed_rdm_deriv(shared_ptr<const SMITH_Info<complex<double>>> info,
          shared_ptr<const ZMatrix> fockact, const int istate, const size_t offset, const size_t size, shared_ptr<const ZMatrix> rdm2fd_in) {
  throw logic_error("SpinFreeMethod::feed_rdm_deriv is not implemented for relativistic cases.");
  shared_ptr<ZVectorB> du;
  shared_ptr<ZMatrix> dum;
  return tie(du, dum, dum, dum);
}


template<typename DataType>
void SpinFreeMethod<DataType>::set_rdm(const int ist, const int jst) {
  if (info_->nact()) {
    // ist is bra, jst is ket.
    // CAREFUL! the following is due to SMITH's convention (i.e., index are reversed)
    rdm0_ = rdm0all_->at(jst, ist);
    rdm1_ = rdm1all_->at(jst, ist);
    rdm2_ = rdm2all_->at(jst, ist);
    rdm3_ = rdm3all_->at(jst, ist);
    rdm4f_ = rdm4fall_->at(jst, ist);
    if (info_->rdm4_eval())
      rdm4_ = rdm4all_->at(jst, ist);

    // ensure that get_block calls are done after RDMs are set in every node
    mpi__->barrier();
  }
}

template<typename DataType>
void SpinFreeMethod<DataType>::set_rdm_ranks(const int ist, const int jst,
                                             const bool need_rdm3, const bool need_rdm4f,
                                             const bool need_rdm4) {
  if (info_->nact()) {
    rdm0_ = rdm0all_->at(jst, ist);
    rdm1_ = rdm1all_->at(jst, ist);
    rdm2_ = rdm2all_->at(jst, ist);
    rdm3_ = need_rdm3 ? rdm3all_->at(jst, ist) : nullptr;
    if (need_rdm3 && !rdm3_)
      throw logic_error("SpinFreeMethod::set_rdm_ranks: rdm3 requested for unavailable state pair");
    rdm4f_ = need_rdm4f ? rdm4fall_->at(jst, ist) : nullptr;
    if (need_rdm4f && !rdm4f_)
      throw logic_error("SpinFreeMethod::set_rdm_ranks: rdm4f requested for unavailable (off-diagonal SS-SR) state pair");
    if (info_->rdm4_eval()) {
      rdm4_ = need_rdm4 ? rdm4all_->at(jst, ist) : nullptr;
      if (need_rdm4 && !rdm4_)
        throw logic_error("SpinFreeMethod::set_rdm_ranks: rdm4 requested for unavailable state pair");
    }
    mpi__->barrier();
  }
}


template<typename DataType>
void SpinFreeMethod<DataType>::print_iteration() {
  cout << "      ---- iteration ----" << endl << endl;
}


template<typename DataType>
void SpinFreeMethod<DataType>::print_iteration(const int i, const double en, const double err, const double tim, const int ist) {
  cout << "     " << setw(4) << i;
  if (ist >= 0)
    cout << setw(4) << ist;
  cout << setw(15) << fixed << setprecision(8) << en << setw(15) << fixed << setprecision(8) << err
                                                     << setw(10) << fixed << setprecision(2) << tim << endl;
}


template<typename DataType>
void SpinFreeMethod<DataType>::print_iteration(const bool noconv) const {
  if (info()->orthogonal_basis()) {
    cout << endl << "      ------------------------------------------------------------------------------------------------------------------" << endl << endl;
  } else {
    cout << endl << "      -------------------" << endl;
  }
  if (noconv) {
    cout << "      *** Convergence not reached ***" << endl;
    if (info()->convergence_throw()) {
      throw runtime_error("SMITH convergence not reached.");
    }
  }
  cout << endl;
}


template<typename DataType>
tuple<vector<double>, vector<double>> SpinFreeMethod<DataType>::qrot_energies(const vector<shared_ptr<Amplitude<DataType>>>& ci, const double core_nuc) const {
  using std::norm;

  const int nstates = ci.size();
  assert(nstates == info_->ciwfn()->nstates());

  auto proj = make_shared<MatType>(nstates, nstates);
  for (int n = 0; n != nstates; ++n) {
    assert(ci[n]);
    for (int m = 0; m != nstates; ++m)
      proj->element(m, n) = ci[n]->tensor()->fac(m);
  }

  auto overlap = make_shared<MatType>(*proj % *proj);
  auto overlap_sqrt = overlap->copy();
  overlap_sqrt->sqrt();
  auto overlap_inv_half = overlap->copy();
  overlap_inv_half->inverse_half(info_->thresh_overlap());
  auto rot = make_shared<MatType>(*proj * *overlap_inv_half);

  vector<double> reference_energies(nstates);
  for (int i = 0; i != nstates; ++i)
    reference_energies[i] = info_->ciwfn()->energy(i);

  vector<double> energy_d2(nstates);
  vector<double> energy_d4(nstates);
  for (int n = 0; n != nstates; ++n) {
    const double crot = max(0.0, detail::real((*overlap_sqrt)(n, n)));
    const double crot2 = crot * crot;
    const double emrci = energy_[n] + core_nuc;
    if (crot2 <= info_->thresh_overlap()) {
      cout << "    * Qrot skipped for state " << setw(3) << n
           << " because the rotated reference weight is below thresh_overlap" << endl;
      energy_d2[n] = emrci;
      energy_d4[n] = emrci;
      continue;
    }

    double rotated_reference_energy = 0.0;
    for (int m = 0; m != nstates; ++m)
      rotated_reference_energy += norm((*rot)(m, n)) * reference_energies[m];

    energy_d2[n] = emrci + (emrci - reference_energies[n]) * (1.0 - crot2) / crot2;
    energy_d4[n] = emrci + (emrci - rotated_reference_energy) * (1.0 - crot2) / crot2;
  }

  return make_tuple(energy_d2, energy_d4);
}


template<typename DataType>
void SpinFreeMethod<DataType>::compute_e0() {
  assert(!!f1_);
  const size_t nstates = info_->nact() ? info_->ciwfn()->nstates() : 1;
  e0all_.resize(nstates);
  if (info_->nact()) {
    for (int ist = 0; ist != nstates; ++ist) {
      DataType sum = 0.0;
      set_rdm(ist, ist);
      assert(!!rdm1_);
      for (auto& i1 : active_) {
        for (auto& i0 : active_) {
          if (f1_->is_local(i0, i1)) {
            const size_t size = i0.size() * i1.size();
            unique_ptr<DataType[]> fdata = f1_->get_block(i0, i1);
            unique_ptr<DataType[]> rdata = rdm1_->get_block(i0, i1);
            sum += blas::dot_product_noconj(fdata.get(), size, rdata.get());
          }
        }
      }
      mpi__->allreduce(&sum, 1);
      e0all_[ist] = detail::real(sum);
    }
  } else {
    e0all_[0] = 0.0;
  }
  // printout
  cout << endl;
  for (int ist = 0; ist != nstates; ++ist)
    cout << "    * Zeroth order energy : state " << setw(2) << ist << setw(20) << setprecision(10) << e0all_[ist] << endl;
  cout << endl;
}


// local function to compress the following
template<typename DataType>
void SpinFreeMethod<DataType>::loop_over(function<void(const Index&, const Index&, const Index&, const Index&)> func) const {
  for (auto& i3 : virt_)
    for (auto& i2 : closed_)
      for (auto& i1 : virt_)
        for (auto& i0 : closed_)
          func(i0, i1, i2, i3);
  for (auto& i2 : active_)
    for (auto& i0 : active_)
      for (auto& i3 : virt_)
        for (auto& i1 : virt_)
          func(i0, i1, i2, i3);
  for (auto& i0 : active_)
    for (auto& i3 : virt_)
      for (auto& i2 : closed_)
        for (auto& i1 : virt_)
          func(i0, i1, i2, i3);
  for (auto& i3 : active_)
    for (auto& i2 : closed_)
      for (auto& i1 : virt_)
        for (auto& i0 : closed_)
          func(i0, i1, i2, i3);
  for (auto& i3 : active_)
    for (auto& i1 : active_)
      for (auto& i2 : closed_)
        for (auto& i0 : closed_)
          func(i0, i1, i2, i3);
  for (auto& i3 : active_)
    for (auto& i2 : active_)
      for (auto& i1 : virt_)
        for (auto& i0 : closed_) {
          func(i0, i1, i2, i3);
          func(i2, i1, i0, i3);
        }
  for (auto& i3 : active_)
    for (auto& i2 : active_)
      for (auto& i0 : active_)
        for (auto& i1 : virt_)
          func(i0, i1, i2, i3);
  for (auto& i3 : active_)
    for (auto& i1 : active_)
      for (auto& i0 : active_)
        for (auto& i2 : closed_)
          func(i0, i1, i2, i3);
}


template<typename DataType>
shared_ptr<Tensor_<DataType>> SpinFreeMethod<DataType>::init_amplitude() const {
  unordered_set<size_t> sparse;
  auto put = [&sparse](const Index& i0, const Index& i1, const Index& i2, const Index& i3) {
    sparse.insert(generate_hash_key(i0, i1, i2, i3));
  };
  loop_over(put);
  return make_shared<Tensor_<DataType>>(v2_->indexrange(), /*kramers*/false, sparse, /*alloc*/true);
}


template<typename DataType>
shared_ptr<Tensor_<DataType>> SpinFreeMethod<DataType>::init_residual() const {
  unordered_set<size_t> sparse;
  auto put = [&sparse](const Index& i0, const Index& i1, const Index& i2, const Index& i3) {
    sparse.insert(generate_hash_key(i2, i3, i0, i1));
  };
  loop_over(put);
  return make_shared<Tensor_<DataType>>(v2_->indexrange(), /*kramers*/false, sparse, /*alloc*/true);
}


template<typename DataType>
DataType SpinFreeMethod<DataType>::dot_product_transpose(shared_ptr<const MultiTensor_<DataType>> r, shared_ptr<const MultiTensor_<DataType>> t2) const {
  assert(r->nref() == t2->nref());
  DataType out = 0.0;
  for (int i = 0; i != r->nref(); ++i) {
    out += detail::conj(r->fac(i)) * t2->fac(i);
    if (r->at(i) && t2->at(i))
      out += dot_product_transpose(r->at(i), t2->at(i));
  }
  return out;
}


template<typename DataType>
DataType SpinFreeMethod<DataType>::dot_product_transpose(shared_ptr<const Tensor_<DataType>> r, shared_ptr<const Tensor_<DataType>> t2) const {
  DataType out = 0.0;
  auto prod = [this, &r, &t2, &out](const Index& i0, const Index& i1, const Index& i2, const Index& i3) {
    const size_t size = r->get_size(i2, i3, i0, i1);
    if (r->is_local(i2, i3, i0, i1) && size != 0) {
      unique_ptr<DataType[]> tmp0 = t2->get_block(i0, i1, i2, i3);
      unique_ptr<DataType[]> tmp1(new DataType[size]);
      sort_indices<2,3,0,1,0,1,1,1>(tmp0.get(), tmp1.get(), i0.size(), i1.size(), i2.size(), i3.size());

      out += blas::dot_product(r->get_block(i2, i3, i0, i1).get(), size, tmp1.get());
    }
  };
  loop_over(prod);
  mpi__->allreduce(&out, 1);
  return out;
}


template<typename DataType>
void SpinFreeMethod<DataType>::remove_offdiagonal_block(std::shared_ptr<Matrix> den2, const int nc, const int na, const int nv) {
  assert(den2->ndim() == den2->mdim() && den2->ndim() == nc+na+nv);
  const int no = nc+na;
  for (int i = 0; i != nc; ++i)
    for (int j = 0; j != nv; ++j)
      (*den2)(i, j+no) = (*den2)(j+no, i) = 0.0;
  for (int i = 0; i != nc; ++i)
    for (int j = 0; j != na; ++j)
      (*den2)(i, j+nc) = (*den2)(j+nc, i) = 0.0;
  for (int i = 0; i != nv; ++i)
    for (int j = 0; j != na; ++j)
      (*den2)(i+no, j+nc) = (*den2)(j+nc, i+no) = 0.0;
}


#define SPINFREEMETHOD_DETAIL
#include <src/smith/spinfreebase_update.cpp>
#undef SPINFREEMETHOD_DETAIL

namespace {

template<int Rank>
shared_ptr<RDM<Rank>> combine_two_rdms_impl(const RDM<Rank>& a, const double wa,
                                            const RDM<Rank>& b, const double wb) {
  auto out = make_shared<RDM<Rank>>(a.norb());
  const size_t sz = out->size();
  double* dst = out->data();
  if (wa == 0.0 && wb == 0.0) {
    fill_n(dst, sz, 0.0);
    return out;
  }
  const double* pa = a.data();
  const double* pb = b.data();
  const int wt = ::bagel::thread_budget::worker_threads();
  bool in_par = false;
#ifdef _OPENMP
  in_par = (omp_in_parallel() != 0);
  #pragma omp parallel for schedule(static) num_threads(wt) if (wt > 1 && !in_par && sz >= 16384)
#endif
  for (size_t i = 0; i < sz; ++i)
    dst[i] = wa * pa[i] + wb * pb[i];
  return out;
}

shared_ptr<Tensor_<double>> combine_two_tensors_impl(const Tensor_<double>& a, const double wa,
                                                     const Tensor_<double>& b, const double wb) {
  auto out = a.clone();
  if (wa == 0.0 && wb == 0.0) return out;
  if (out->storage_window().is_local_storage() &&
      a.storage_window().is_local_storage() &&
      b.storage_window().is_local_storage()) {
    const int wt = ::bagel::thread_budget::worker_threads();
    bool in_par = false;
#ifdef _OPENMP
    in_par = (omp_in_parallel() != 0);
#endif
    RMAWindow<double>::visit_local(
        {&a.storage_window(), &b.storage_window()}, {&out->storage_window()},
        [wa, wb, wt, in_par](size_t n, const vector<const double*>& in, const vector<double*>& outp) {
          const double* const pa = in[0];
          const double* const pb = in[1];
          double* const dst = outp[0];
#ifdef _OPENMP
          #pragma omp parallel for schedule(static) num_threads(wt) if (wt > 1 && !in_par && n >= 16384)
#endif
          for (size_t i = 0; i < n; ++i)
            dst[i] = wa * pa[i] + wb * pb[i];
        });
    return out;
  }
  if (wa != 0.0) out->ax_plus_y(wa, a);
  if (wb != 0.0) out->ax_plus_y(wb, b);
  return out;
}

double max_abs_tensor_diff(const Tensor_<double>& a, const Tensor_<double>& b) {
  if (a.storage_window().is_local_storage() && b.storage_window().is_local_storage()) {
    double maxd = 0.0;
    RMAWindow<double>::visit_local(
        {&a.storage_window(), &b.storage_window()}, {},
        [&maxd](size_t n, const vector<const double*>& in, const vector<double*>&) {
          const double* const pa = in[0];
          const double* const pb = in[1];
          for (size_t i = 0; i < n; ++i) {
            const double d = std::abs(pa[i] - pb[i]);
            if (d > maxd) maxd = d;
          }
        });
    return maxd;
  }
  auto diff = a.copy();
  diff->ax_plus_y(-1.0, b);
  return diff->norm();
}

} // namespace

shared_ptr<RDM<1>> TargetKetTransitionView::assemble_rdm1(const int K, const int targetJ, const int targetI, const bool antisymmetric) const {
  if (K < 0 || K >= nstates) throw out_of_range("TargetKetTransitionView::assemble_rdm1: invalid K");
  const int uJ = target_slot(targetJ);
  const int uI = target_slot(targetI);
  if (uJ < 0 || uI < 0) throw out_of_range("TargetKetTransitionView::assemble_rdm1: target not in view");
  const auto w = antisymmetric ? antisymmetric_weights(K, targetJ, targetI) : symmetric_weights(K, targetJ, targetI);
  if (uJ == uI) return combine_two_rdms_impl(*raw_rk[K][uJ].one, w.first + w.second, *raw_rk[K][uJ].one, 0.0);
  return combine_two_rdms_impl(*raw_rk[K][uJ].one, w.first, *raw_rk[K][uI].one, w.second);
}

shared_ptr<RDM<2>> TargetKetTransitionView::assemble_rdm2(const int K, const int targetJ, const int targetI, const bool antisymmetric) const {
  if (K < 0 || K >= nstates) throw out_of_range("TargetKetTransitionView::assemble_rdm2: invalid K");
  const int uJ = target_slot(targetJ);
  const int uI = target_slot(targetI);
  if (uJ < 0 || uI < 0) throw out_of_range("TargetKetTransitionView::assemble_rdm2: target not in view");
  const auto w = antisymmetric ? antisymmetric_weights(K, targetJ, targetI) : symmetric_weights(K, targetJ, targetI);
  if (uJ == uI) return combine_two_rdms_impl(*raw_rk[K][uJ].two, w.first + w.second, *raw_rk[K][uJ].two, 0.0);
  return combine_two_rdms_impl(*raw_rk[K][uJ].two, w.first, *raw_rk[K][uI].two, w.second);
}

shared_ptr<RDM<3>> TargetKetTransitionView::assemble_rdm3(const int K, const int targetJ, const int targetI, const bool antisymmetric) const {
  if (K < 0 || K >= nstates) throw out_of_range("TargetKetTransitionView::assemble_rdm3: invalid K");
  const int uJ = target_slot(targetJ);
  const int uI = target_slot(targetI);
  if (uJ < 0 || uI < 0) throw out_of_range("TargetKetTransitionView::assemble_rdm3: target not in view");
  const auto w = antisymmetric ? antisymmetric_weights(K, targetJ, targetI) : symmetric_weights(K, targetJ, targetI);
  if (uJ == uI) return combine_two_rdms_impl(*raw_rk[K][uJ].three, w.first + w.second, *raw_rk[K][uJ].three, 0.0);
  return combine_two_rdms_impl(*raw_rk[K][uJ].three, w.first, *raw_rk[K][uI].three, w.second);
}

shared_ptr<Tensor_<double>> TargetKetTransitionView::assemble_tensor1(const int K, const int targetJ, const int targetI, const bool antisymmetric) const {
  if (K < 0 || K >= nstates || tensor1.empty()) throw out_of_range("TargetKetTransitionView::assemble_tensor1: invalid K or unbuilt tensors");
  const int uJ = target_slot(targetJ);
  const int uI = target_slot(targetI);
  if (uJ < 0 || uI < 0) throw out_of_range("TargetKetTransitionView::assemble_tensor1: target not in view");
  const auto w = antisymmetric ? antisymmetric_weights(K, targetJ, targetI) : symmetric_weights(K, targetJ, targetI);
  if (uJ == uI) return combine_two_tensors_impl(*tensor1[K][uJ], w.first + w.second, *tensor1[K][uJ], 0.0);
  return combine_two_tensors_impl(*tensor1[K][uJ], w.first, *tensor1[K][uI], w.second);
}

shared_ptr<Tensor_<double>> TargetKetTransitionView::assemble_tensor2(const int K, const int targetJ, const int targetI, const bool antisymmetric) const {
  if (K < 0 || K >= nstates || tensor2.empty()) throw out_of_range("TargetKetTransitionView::assemble_tensor2: invalid K or unbuilt tensors");
  const int uJ = target_slot(targetJ);
  const int uI = target_slot(targetI);
  if (uJ < 0 || uI < 0) throw out_of_range("TargetKetTransitionView::assemble_tensor2: target not in view");
  const auto w = antisymmetric ? antisymmetric_weights(K, targetJ, targetI) : symmetric_weights(K, targetJ, targetI);
  if (uJ == uI) return combine_two_tensors_impl(*tensor2[K][uJ], w.first + w.second, *tensor2[K][uJ], 0.0);
  return combine_two_tensors_impl(*tensor2[K][uJ], w.first, *tensor2[K][uI], w.second);
}

shared_ptr<Tensor_<double>> TargetKetTransitionView::assemble_tensor3(const int K, const int targetJ, const int targetI, const bool antisymmetric) const {
  if (K < 0 || K >= nstates || tensor3.empty()) throw out_of_range("TargetKetTransitionView::assemble_tensor3: invalid K or unbuilt tensors");
  const int uJ = target_slot(targetJ);
  const int uI = target_slot(targetI);
  if (uJ < 0 || uI < 0) throw out_of_range("TargetKetTransitionView::assemble_tensor3: target not in view");
  const auto w = antisymmetric ? antisymmetric_weights(K, targetJ, targetI) : symmetric_weights(K, targetJ, targetI);
  if (uJ == uI) return combine_two_tensors_impl(*tensor3[K][uJ], w.first + w.second, *tensor3[K][uJ], 0.0);
  return combine_two_tensors_impl(*tensor3[K][uJ], w.first, *tensor3[K][uI], w.second);
}

shared_ptr<RDM<1>> TargetKetTransitionView::hermitian_transpose_rdm1(const RDM<1>& src) {
  const int n = src.norb();
  auto out = src.clone();
  sort_indices<1,0,0,1,1,1>(src.data(), out->data(), n, n);
  return out;
}

shared_ptr<RDM<2>> TargetKetTransitionView::hermitian_transpose_rdm2(const RDM<2>& src) {
  const int n = src.norb();
  auto out = src.clone();
  sort_indices<1,0,3,2,0,1,1,1>(src.data(), out->data(), n, n, n, n);
  return out;
}

shared_ptr<RDM<3>> TargetKetTransitionView::hermitian_transpose_rdm3(const RDM<3>& src) {
  const int n = src.norb();
  auto out = src.clone();
  sort_indices<1,0,3,2,5,4,0,1,1,1>(src.data(), out->data(), n, n, n, n, n, n);
  return out;
}

template<>
shared_ptr<TargetKetTransitionView>
SpinFreeMethod<double>::build_target_ket_rdms(const vector<int>& target_states,
                                              const Matrix& heff_eigvecs,
                                              const bool build_smith_tensors,
                                              const bool verify_against_pairwise) const {
  if (!info_ || !info_->ciwfn() || info_->nact() <= 0 || target_states.empty())
    return nullptr;
  const int nstates = info_->ciwfn()->nstates();
  const int nact = info_->nact();
  const int nclo = info_->nclosed();
  if (heff_eigvecs.ndim() != static_cast<size_t>(nstates) ||
      heff_eigvecs.mdim() != static_cast<size_t>(nstates))
    throw invalid_argument("SpinFreeMethod::build_target_ket_rdms: heff_eigvecs size mismatch");

  vector<int> unique_targets = target_states;
  sort(unique_targets.begin(), unique_targets.end());
  unique_targets.erase(unique(unique_targets.begin(), unique_targets.end()), unique_targets.end());
  for (int t : unique_targets) {
    if (t < 0 || t >= nstates)
      throw out_of_range("SpinFreeMethod::build_target_ket_rdms: invalid target state index");
  }

  FCI_bare fci_bare(info_->ciwfn());
  shared_ptr<const csf_rdm4::StateRdmCache> cache = csf_rdm_cache_;
  if (!cache) {
    if (!fockact_) return nullptr;
    shared_ptr<const csf_rdm4::Table> streamed;
    cache = admitted_csf_cache(*info_,fci_bare,fockact_,streamed);
  }
  if (!cache) return nullptr;

  auto view = make_shared<TargetKetTransitionView>();
  view->nstates = nstates;
  view->nact = nact;
  view->unique_targets = unique_targets;
  view->heff_eigvecs = make_shared<Matrix>(heff_eigvecs);

  auto computed = fci_bare.compute_target_ket_rdm123_csf(
      *cache, unique_targets, heff_eigvecs, 0, 0, &view->local_ebra_slabs);
  const size_t nu = unique_targets.size();
  view->raw_rk.resize(static_cast<size_t>(nstates));
  for (int K = 0; K < nstates; ++K) {
    view->raw_rk[static_cast<size_t>(K)].resize(nu);
    for (size_t u = 0; u < nu; ++u) {
      TargetKetRdm123 item;
      tie(item.one, item.two, item.three) = computed[static_cast<size_t>(K)][u];
      view->raw_rk[static_cast<size_t>(K)][u] = std::move(item);
    }
  }

  if (build_smith_tensors) {
    view->tensor1.resize(static_cast<size_t>(nstates), vector<shared_ptr<Tensor_<double>>>(nu));
    view->tensor2.resize(static_cast<size_t>(nstates), vector<shared_ptr<Tensor_<double>>>(nu));
    view->tensor3.resize(static_cast<size_t>(nstates), vector<shared_ptr<Tensor_<double>>>(nu));
    const size_t total_pairs = static_cast<size_t>(nstates) * nu;
    const auto& opt_cfg = smith_opt::active_config();
    const bool par_fill = smith_opt::can_parallel_smith_states(
        opt_cfg, /*shared_windows_are_local=*/(mpi__->size() == 1), static_cast<int>(total_pairs));
    const int wt = thread_budget::total_threads();
    const int fill_teams = (par_fill && wt > 1 && total_pairs > 1)
        ? min(wt, static_cast<int>(total_pairs)) : 1;
    if (fill_teams > 1) {
      thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
      #pragma omp parallel num_threads(fill_teams)
#endif
      {
        thread_budget::ScopedWorkerBudget wb(1);
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (size_t idx = 0; idx < total_pairs; ++idx) {
          if (exc.has_exception()) continue;
          exc.run([&]() {
            const size_t K = idx / nu;
            const size_t u = idx % nu;
            const auto& rk = view->raw_rk[K][u];
            view->tensor1[K][u] = fill_block<2,double>(rk.one, vector<int>(2, nclo), vector<IndexRange>(2, active_));
            view->tensor2[K][u] = fill_block<4,double>(rk.two, vector<int>(4, nclo), vector<IndexRange>(4, active_));
            view->tensor3[K][u] = fill_block<6,double>(rk.three, vector<int>(6, nclo), vector<IndexRange>(6, active_));
          });
        }
      }
      exc.rethrow_if_any();
    } else {
      for (int K = 0; K < nstates; ++K) {
        for (size_t u = 0; u < nu; ++u) {
          const auto& rk = view->raw_rk[static_cast<size_t>(K)][u];
          view->tensor1[static_cast<size_t>(K)][u] = fill_block<2,double>(rk.one, vector<int>(2, nclo), vector<IndexRange>(2, active_));
          view->tensor2[static_cast<size_t>(K)][u] = fill_block<4,double>(rk.two, vector<int>(4, nclo), vector<IndexRange>(4, active_));
          view->tensor3[static_cast<size_t>(K)][u] = fill_block<6,double>(rk.three, vector<int>(6, nclo), vector<IndexRange>(6, active_));
        }
      }
    }

    if (verify_against_pairwise && rdm1all_ && rdm2all_ && rdm3all_) {
      double max_d1 = 0.0, max_d2 = 0.0, max_d3 = 0.0;
      for (int K = 0; K < nstates; ++K) {
        for (size_t u = 0; u < nu; ++u) {
          const int P = unique_targets[u];
          auto ref1 = view->tensor1[static_cast<size_t>(K)][u]->clone();
          auto ref2 = view->tensor2[static_cast<size_t>(K)][u]->clone();
          auto ref3 = view->tensor3[static_cast<size_t>(K)][u]->clone();
          for (int L = 0; L < nstates; ++L) {
            if (L == K) continue;
            const double w = heff_eigvecs.element(L, P);
            if (w == 0.0) continue;
            ref1->ax_plus_y(w, *rdm1all_->at(K, L));
            ref2->ax_plus_y(w, *rdm2all_->at(K, L));
            ref3->ax_plus_y(w, *rdm3all_->at(K, L));
          }
          max_d1 = max(max_d1, max_abs_tensor_diff(*view->tensor1[static_cast<size_t>(K)][u], *ref1));
          max_d2 = max(max_d2, max_abs_tensor_diff(*view->tensor2[static_cast<size_t>(K)][u], *ref2));
          max_d3 = max(max_d3, max_abs_tensor_diff(*view->tensor3[static_cast<size_t>(K)][u], *ref3));
        }
      }
      std::printf("A2_TARGET_KET_CHECK targets=%zu max_d1=%.3e max_d2=%.3e max_d3=%.3e\n",
                  nu, max_d1, max_d2, max_d3);
      if (!std::isfinite(max_d1) || !std::isfinite(max_d2) || !std::isfinite(max_d3) ||
          max_d1 > 1.0e-11 || max_d2 > 1.0e-11 || max_d3 > 1.0e-11) {
        throw runtime_error("A2_TARGET_KET_CHECK failed: discrepancy against pairwise RDMs exceeds 1e-11");
      }
    }
  }
  return view;
}

template<>
shared_ptr<TargetKetTransitionView>
SpinFreeMethod<complex<double>>::build_target_ket_rdms(const vector<int>&,
                                                       const Matrix&,
                                                       const bool,
                                                       const bool) const {
  return nullptr;
}

/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// explict instantiation at the end of the file
template class bagel::SMITH::SpinFreeMethod<double>;
template class bagel::SMITH::SpinFreeMethod<complex<double>>;
/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#endif
