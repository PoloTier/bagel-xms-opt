//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: MSCASPT2_contract.cc
// Copyright (C) 2017 Quantum Simulation Technologies, Inc.
//
// Author: Jae Woo Park <jwpk1201@northwestern.edu>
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

#include <src/smith/caspt2/MSCASPT2.h>
#include <src/smith/smith_opt_config.h>
#include <src/ci/fci/ci_deriv_pairs.h>
#include <src/ci/fci/csf_rdm4.h>
#include <src/ci/fci/native_csf/native_context.h>
#include <src/ci/fci/native_csf/csf_ci_kernel.h>
#include <src/util/parallel/thread_budget.h>
#include <exception>
#include <limits>
#include <mutex>
#ifdef _OPENMP
#include <omp.h>
#endif

using namespace std;
using namespace bagel;
using namespace bagel::SMITH;


namespace {

struct PackedCIDensities {
  Matrix two, three, one;
  std::vector<double> zero;

  PackedCIDensities(size_t p, size_t states)
    : two(p*(p+1)/2, (p+1)*states, true), three(p*(p+1)/2, (p+1)*states, true),
      one(p, states, true), zero(states) {}
};

#include <src/smith/caspt2/ci_fock_fold.inc>

// The first column per target projects directly onto the CI derivative.
// The next a^2 columns are the matrix contracted with E_ij links.
void pack_ci_density(PackedCIDensities& w, int state, const Matrix& fock,
                     double den0, const RDM<1>& den1, const RDM<2>& den2,
                     const RDM<3>& den3, const RDM<3>& den4) {
  const size_t n = den1.norb(), p = n*n, cols = p*p, n5 = cols*n;
  auto den3f = den3.copy();
  dgemm_("N", "T", n5, n, n, -1.0, den4.data(), n5, fock.data(), n, 1.0, den3f->data(), n5);
  auto scalar2 = den2.copy(), scalar3 = den2.clone();
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j)
      for (size_t l = 0; l < n; ++l)
        for (size_t m = 0; m < n; ++m)
          for (size_t r = 0; r < n; ++r) {
            scalar2->element(i,l,m,r) -= den3f->element(i,j,j,l,m,r) + den3f->element(m,j,i,l,j,r);
            scalar3->element(i,l,m,r) -= den4.element(j,r,i,l,m,j) + den4.element(i,l,j,r,m,j);
          }

  w.zero[state] = den0;
  copy_n(den1.data(), p, w.one.element_ptr(0,state));
  // Generated from the two dense projection GEMMs in contract_rdm_deriv().
  #include <src/smith/caspt2/ci_deriv_projection.inc>
}

// Apply the transpose excitation links. A determinant slice can contribute
// outside itself, so parallel ownership is by target state, not by slice.
void scatter_ci_derivative(const Determinants& det, size_t offset, size_t count, const double* dt,
                           double factor, double* target) {
  const int n = det.norb(), p = n*n;
  const size_t lenb = det.lenb(), end = offset+count;
  for (int ij = 0; ij < p; ++ij) {
    const double* input = dt + ij*count;
    const int i = ij%n, j = ij/n;
    for (const auto& link : det.phia(i,j)) {
      const size_t src = size_t(link.target)*lenb, dest = size_t(link.source)*lenb;
      const size_t first = max(src,offset), last = min(src+lenb,end);
      const double weight = factor*link.sign;
      for (size_t d = first; d < last; ++d)
        target[dest+(d-src)] += weight*input[d-offset];
    }
    const auto& links = det.phib(i,j);
    for (size_t ia = offset/lenb; ia < (end+lenb-1)/lenb; ++ia) {
      const size_t base = ia*lenb;
      if (base >= offset && base+lenb <= end) {
        const double* src = input + (base-offset);
        for (const auto& link : links)
          target[base+link.source] += factor*link.sign*src[link.target];
      } else {
        for (const auto& link : links) {
          const size_t d = base + link.target;
          if (d >= offset && d < end)
            target[base+link.source] += factor*link.sign*input[d-offset];
        }
      }
    }
  }
}

bool weights_three_is_diagonal_only(const PackedCIDensities& w, const int diag_state, const size_t norb2) {
  const size_t states = w.zero.size();
  if (diag_state < 0 || static_cast<size_t>(diag_state) >= states) return false;
  const size_t panel_w = norb2 + 1;
  const size_t pairs = w.three.ndim();
  for (size_t st = 0; st < states; ++st) {
    if (static_cast<int>(st) == diag_state) continue;
    const double* p = w.three.element_ptr(0, st * panel_w);
    const size_t n = pairs * panel_w;
    for (size_t i = 0; i < n; ++i)
      if (p[i] != 0.0) return false;
  }
  return true;
}

void contract_ci_chunk(size_t offset, size_t count, double factor, const Civec& ket,
                       const Dvec& d1, const Matrix& d2f, const Matrix& fock,
                       const PackedCIDensities& weights, Dvec& ci_deriv, bool fold_fock,
                       const int diagonal_state = -1) {
  const auto& det = *d1.det();
  auto packed = ci_deriv::packed_derivatives(d1, offset, count, d2f, fock, fold_fock);
  const int p = d1.ij(), states = weights.zero.size();
  const int pairs = weights.two.ndim();
  const size_t rhs = weights.two.mdim();
  const size_t panel_w = static_cast<size_t>(p) + 1;
  Matrix product(count, rhs, true);
  if (diagonal_state >= 0 && diagonal_state < states) {
    for (size_t first = 0; first < rhs; ) {
      const int width = std::min<size_t>(rhs - first, std::numeric_limits<int>::max());
      dgemm_("N", "N", count, width, pairs, 1.0, packed.first->data(), count,
             weights.two.element_ptr(0, first), pairs, 0.0, product.element_ptr(0, first), count);
      first += width;
    }
    const size_t diag_col = static_cast<size_t>(diagonal_state) * panel_w;
    dgemm_("N", "N", count, panel_w, pairs, 1.0, packed.second->data(), count,
           weights.three.element_ptr(0, diag_col), pairs, 1.0, product.element_ptr(0, diag_col), count);
  } else {
    #include <src/smith/caspt2/ci_deriv_gemms.inc>
  }
  // The first column in each target panel also receives its one-body projection.
  for (int m = 0; m < states; ++m)
    ci_deriv::project_columns(count, p, d1.data()+offset, det.size(), weights.one.element_ptr(0,m), true,
                              product.element_ptr(0,size_t(m)*(p+1)));
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) if (!omp_in_parallel() && count*p >= 16384)
#endif
  for (int m = 0; m < states; ++m) {
    const double* scalar = product.element_ptr(0,size_t(m)*(p+1));
    double* result = ci_deriv.data(m)->data();
    for (size_t d = 0; d < count; ++d)
      result[offset+d] += factor*(scalar[d] + weights.zero[m]*ket.data()[offset+d]);
    scatter_ci_derivative(det, offset, count, scalar+count, factor, result);
  }
}

} // namespace

void MSCASPT2::MSCASPT2::do_rdm_deriv(double factor) {
  Timer timer(1);
  const int nstates = info_->ciwfn()->nstates();
  std::shared_ptr<Vec<double>> den0cirdm;
  std::shared_ptr<VecRDM<1>> den1cirdm;
  std::shared_ptr<VecRDM<2>> den2cirdm;
  std::shared_ptr<VecRDM<3>> den3cirdm;
  std::shared_ptr<VecRDM<3>> den4cirdm;
  tie(den0cirdm, den1cirdm, den2cirdm, den3cirdm, den4cirdm) = feed_denci();

  auto* native = native_csf::current();
  if (!native) ci_deriv_ = make_shared<Dvec>(info_->ref()->ciwfn()->det(), nstates);
  const size_t nact  = info_->nact();
  const size_t norb2 = nact * nact;
  const size_t ndet = info_->ref()->ciwfn()->det()->size();
  const size_t ijmax = info_->cimaxchunk();
  const size_t ijnum = ndet * norb2 * norb2;
  const size_t requested_passes = ndet < 1000 ? 1 : ((mpi__->size() > ((ijnum-1) / ijmax + 1)) && (mpi__->size() != 1)) ? mpi__->size() : (ijnum - 1) / ijmax + 1;
  // Each compact GEMM has a determinant row count and leading dimension
  // representable by the configured LP64 BLAS, even with a large cimaxchunk.
  const size_t max_blas_rows = std::numeric_limits<int>::max();
  const size_t npass = std::max(requested_passes, (ndet-1)/max_blas_rows+1);
  const size_t nsize = (ndet - 1) / npass + 1;

  const auto& opt_cfg = ::bagel::smith_opt::active_config();
  const std::string& mode = opt_cfg.ci_derivative;
  const bool fold_fock = opt_cfg.ci_fock_fold && mode == "packed";
  // The same packed densities serve both backends and all row slabs of a bra.
  auto make_weights = [&](int nst, bool fold) {
    std::unique_ptr<PackedCIDensities> weights(new PackedCIDensities(norb2,nstates));
    for (int mst=0; mst<nstates; ++mst)
      pack_ci_density(*weights,mst,*fockact_,*den0cirdm->at(nst,mst),*den1cirdm->at(nst,mst),
                      *den2cirdm->at(nst,mst),*den3cirdm->at(nst,mst),*den4cirdm->at(nst,mst));
    if (fold) fold_fock_correction(*weights,*fockact_);
    return weights;
  };
  std::shared_ptr<Dvec> csf_check;
  const std::string csf_mode = native ? "1" : opt_cfg.ci_csf;
  if (csf_mode!="0") {
    const char* path = !opt_cfg.ci_csf_table.empty() ? opt_cfg.ci_csf_table.c_str()
        : (!opt_cfg.rdm4_csf_table.empty() ? opt_cfg.rdm4_csf_table.c_str() : nullptr);
    if (native) path=native->table_path.c_str();
    const auto det=info_->ref()->ciwfn()->det();
    const auto ci=info_->ref()->civectors();
    std::string reason;
    std::shared_ptr<const csf_rdm4::Table> table;
    if (mpi__->size()!=1) reason="requires single MPI rank";
    else if (mode!="packed") reason="requires packed weights";
    else if (det->nelea()!=det->neleb()) reason="reference is outside singlet sector";
    else if (!path || !*path) reason="no CSF table";
    else {
      try {
        table=csf_rdm4::load(path,nact,det->nelea(),det->neleb(),ndet);
      } catch (const std::invalid_argument& e) {
        reason=e.what();
      }
    }
    std::vector<std::vector<double>> projected(nstates);
    double max_residual=0.0;
    size_t slab=0;
    if (table) {
      const size_t rows=table->ncsf();
      const size_t pairs=norb2*(norb2+1)/2, rhs=size_t(nstates)*(norb2+1);
      const size_t fixed=rhs+2*norb2+2*nstates+1;
      // The CI work budget covers the slab and CI-row panels. The operator
      // table and packed density weights have their own lifetimes.
      if (rows>max_blas_rows || pairs>max_blas_rows || rhs>max_blas_rows)
        reason="LP64 extent";
      else if (rows>ijmax/fixed || pairs>ijmax-rows*fixed)
        reason="CI row workspace limit";
      else slab=std::min({rows,nsize,(ijmax-rows*fixed)/pairs});
      for (int s=0; s<nstates && reason.empty(); ++s) {
        const double residual=table->project(ci->data(s)->data(),projected[s]);
        if (!(residual<=1.0e-8)) {
          reason="reference singlet projection";
          std::fprintf(stdout,"CI CSF projection rejected: state=%d residual=%.12e\n",s,residual);
        }
        max_residual=std::max(max_residual,residual);
      }
    }
    if (!reason.empty()) {
      if (native || csf_mode=="check") throw std::runtime_error("cannot check CSF CI derivative: "+reason);
      std::cout << "    * CI CSF determinant fallback: " << reason << std::endl;
    } else {
      const size_t rows=table->ncsf();
      std::fprintf(stdout,"CI CSF gradient: det=%zu csf=%zu states=%d slab=%zu projection_max=%.12e check=%d\n",
                   ndet,rows,nstates,slab,max_residual,csf_mode=="check");
      std::vector<double> sum(rows*nstates,0.0);
      auto gemm=[](int m,int n,int k,const double* a,const double* b,double beta,double* c,int ldc) {
        dgemm_("N","N",m,n,k,1.0,a,m,b,k,beta,c,ldc);
      };
      const bool can_csf_par = (opt_cfg.state_parallel != "off") && mpi__
                               && mpi__->world_size() == 1 && nstates > 1;
      const size_t pairs = norb2 * (norb2 + 1) / 2;
      const size_t rhs = static_cast<size_t>(nstates) * (norb2 + 1);
      const size_t slab_par = std::min<size_t>(slab, 4096);
      const size_t csf_wbytes = (rows * (rhs + 2 * norb2 + static_cast<size_t>(nstates))
                                 + slab_par * pairs + 2 * pairs * rhs) * sizeof(double);
      const size_t state_budget_bytes = opt_cfg.state_memory_mb * 1024ull * 1024ull;
      const auto csf_sched = can_csf_par
          ? ::bagel::thread_budget::choose_state_schedule(
                nstates, ::bagel::thread_budget::total_threads(),
                csf_wbytes, state_budget_bytes,
                opt_cfg.state_teams, opt_cfg.state_inner_threads)
          : ::bagel::thread_budget::StateSchedule{1, ::bagel::thread_budget::total_threads()};
      if (csf_sched.outer_teams > 1) {
        std::vector<std::vector<double>> loc_sums(nstates);
        std::exception_ptr first_exc;
        std::mutex exc_mu;
        ::bagel::thread_budget::ScopedNestedBudget nested(csf_sched.outer_teams, csf_sched.inner_threads);
#ifdef _OPENMP
        #pragma omp parallel num_threads(csf_sched.outer_teams) proc_bind(spread)
#endif
        {
          ::bagel::thread_budget::ScopedWorkerBudget wb(csf_sched.inner_threads);
#ifdef _OPENMP
          #pragma omp for schedule(dynamic, 1)
#endif
          for (int s = 0; s < nstates; ++s) {
            try {
              auto weights = make_weights(s, true);
              const int diag_state = (opt_cfg.ci_three_diagonal && info_->sssr()
                                      && weights_three_is_diagonal_only(*weights, s, norb2)) ? s : -1;
              loc_sums[s].assign(rows * nstates, 0.0);
              csf_ci::contract(*table, projected[s], *fockact_, *weights, slab_par, factor, loc_sums[s].data(), gemm, diag_state);
            } catch (...) {
              std::lock_guard<std::mutex> lock(exc_mu);
              if (!first_exc) first_exc = std::current_exception();
            }
          }
        }
        if (first_exc) std::rethrow_exception(first_exc);
        for (int s = 0; s < nstates; ++s) {
          const double* src = loc_sums[s].data();
          for (size_t idx = 0; idx < rows * nstates; ++idx) sum[idx] += src[idx];
        }
      } else {
        for (int s=0; s<nstates; ++s) {
          auto weights=make_weights(s,true);
          const int diag_state = (opt_cfg.ci_three_diagonal && info_->sssr()
                                  && weights_three_is_diagonal_only(*weights, s, norb2)) ? s : -1;
          csf_ci::contract(*table,projected[s],*fockact_,*weights,slab,factor,sum.data(),gemm,diag_state);
        }
      }
      if (native) {
        native->source=make_shared<Matrix>(rows,nstates,true);
        copy(sum.begin(),sum.end(),native->source->data());
        native->table=table;
        printf("CSF_PT2_SOURCE rows=%zu roots=%d\n",rows,nstates);
        return;
      }
      auto target=csf_mode=="check" ? std::make_shared<Dvec>(det,nstates) : ci_deriv_;
      for (int s=0; s<nstates; ++s) table->expand(sum.data()+rows*s,target->data(s)->data());
      if (csf_mode!="check") return;
      csf_check=std::move(target);
    }
  }
  cout << "    * CI Fock correction: " << (fold_fock ? "folded weights" : "determinant columns") << endl;
  for (int nst = 0; nst != nstates; ++nst) {
    if (npass > 1)
      cout << "       - CI derivative contraction (state " << setw(2) << nst + 1 << ") will be done with " << npass << " passes" << endl;

    std::shared_ptr<Dvec> d1;
    std::unique_ptr<PackedCIDensities> weights;
    int diag_state = -1;
    if (mode == "packed") {
      // Dvec stores the complete CI columns consecutively, including across passes.
      d1 = info_->ref()->rdm1deriv(nst);
      rdm2fderiv_ = ci_deriv::fock_projection(*d1, *fockact_);
      weights=make_weights(nst,fold_fock);
      if (opt_cfg.ci_three_diagonal && info_->sssr()
          && weights_three_is_diagonal_only(*weights, nst, norb2))
        diag_state = nst;
    } else {
      rdm2fderiv_ = SpinFreeMethod<double>::feed_rdm_2fderiv(info_, fockact_, nst);
    }

    if (npass > 1)
      timer.tick_print("Fock-weighted 2RDM derivative");

    // embarrasingly parallel mode. npass > 1 -> distribute among the nodes.
    // otherwise just do using all the nodes.
    const int nproc = npass > 1 ? 1 : mpi__->size();
    const int ncomm = mpi__->size() / nproc;
    const int icomm = mpi__->rank() / nproc;
    mpi__->split(ncomm);

    for (size_t ipass = 0; ipass != npass; ++ipass) {
      if (ipass % ncomm == icomm && ncomm != icomm) {
        const size_t ioffset = ipass * nsize;
        if (ioffset >= ndet) continue;
        const size_t isize = std::min(nsize, ndet-ioffset);
        if (weights) {
          contract_ci_chunk(ioffset, isize, factor, *info_->ref()->civectors()->data(nst),
                            *d1, *rdm2fderiv_, *fockact_, *weights, *ci_deriv_, fold_fock, diag_state);
        } else {
          tie(rdm0deriv_, rdm1deriv_, rdm2deriv_, rdm3fderiv_)
            = SpinFreeMethod<double>::feed_rdm_deriv(info_, fockact_, nst, ioffset, isize, rdm2fderiv_);
          for (int mst = 0; mst != nstates; ++mst) {
            den0cirdmt = den0cirdm->at(nst, mst);
            den1cirdmt = den1cirdm->at(nst, mst);
            den2cirdmt = den2cirdm->at(nst, mst);
            den3cirdmt = den3cirdm->at(nst, mst);
            den4cirdmt = den4cirdm->at(nst, mst);

            shared_ptr<VectorB> bdata = contract_rdm_deriv(info_->ciwfn(), ioffset, isize, fockact_);
            blas::ax_plus_y_n(factor, bdata->data(), ndet, ci_deriv_->data(mst)->data());
          }
        }

        if (npass > 1) {
          stringstream ss; ss << "Multipassing (" << setw(2) << ipass + 1 << " / " << npass << ")";
          timer.tick_print(ss.str());
        }
      }
    }
    mpi__->merge();
  }

  if (npass > 1)
    for (int mst = 0; mst != nstates; ++mst)
      mpi__->allreduce(ci_deriv_->data(mst)->data(), ndet);
  if (csf_check) {
    double max_abs=0, max_scaled=0;
    for (int s=0; s<nstates; ++s) {
      double dn=0, norm=0;
      for (size_t r=0; r<ndet; ++r) {
        const double d=ci_deriv_->data(s)->data()[r], c=csf_check->data(s)->data()[r];
        if (!std::isfinite(d) || !std::isfinite(c)) throw std::runtime_error("nonfinite CI derivative");
        const double error=c-d;
        dn+=error*error;
        norm+=d*d;
        max_abs=std::max(max_abs,std::abs(error));
      }
      max_scaled=std::max(max_scaled,std::sqrt(dn)/std::max(1.0,std::sqrt(norm)));
    }
    std::fprintf(stdout,"CI CSF gradient check: max_abs=%.12e max_scaled_norm=%.12e\n",max_abs,max_scaled);
    if (!(max_scaled<=2.0e-8)) throw std::runtime_error("CSF CI derivative differs from determinant reference");
  }

}


tuple<shared_ptr<Vec<double>>,shared_ptr<VecRDM<1>>,shared_ptr<VecRDM<2>>,shared_ptr<VecRDM<3>>,shared_ptr<VecRDM<3>>> MSCASPT2::MSCASPT2::feed_denci() {
  const int nstates = info_->ciwfn()->nstates();
  const size_t nact  = info_->nact();

  auto den0cirdm = make_shared<Vec<double>>();
  auto den1cirdm = make_shared<VecRDM<1>>();
  auto den2cirdm = make_shared<VecRDM<2>>();
  auto den3cirdm = make_shared<VecRDM<3>>();
  auto den4cirdm = make_shared<VecRDM<3>>();

  for (int nst = 0; nst != nstates; ++nst) {
    for (int mst = 0; mst != nstates; ++mst) {
        den0cit = den0ciall->at(nst, mst);
        den1cit = den1ciall->at(nst, mst);
        den2cit = den2ciall->at(nst, mst);
        den3cit = den3ciall->at(nst, mst);
        den4cit = den4ciall->at(nst, mst);
        mpi__->barrier();

        // collect den0ci
        {
          unique_ptr<double[]> d0data = den0cit->get_block();
          auto d0 = make_shared<double>(d0data[0]);
          den0cirdm->emplace(nst, mst, d0);
        }

        // collect den1ci
        {
          vector<IndexRange> o = den1cit->indexrange();
          const int off0 = o[0].front().offset();
          const int off1 = o[1].front().offset();
          auto d1 = make_shared<RDM<1>>(nact);
          for (auto& i1 : o[1].range())
            for (auto& i0 : o[0].range()) {
              auto input = den1cit->get_block(i0, i1);
              for (size_t io1 = 0; io1 != i1.size(); ++io1)
                copy_n(&input[0 + i0.size() * io1], i0.size(), d1->element_ptr(i0.offset() - off0, io1 + i1.offset() - off1));
            }
          den1cirdm->emplace(nst, mst, d1);
        }

        // collect den2ci
        {
          vector<IndexRange>o = den2cit->indexrange();
          const int off0 = o[0].front().offset();
          const int off1 = o[1].front().offset();
          const int off2 = o[2].front().offset();
          const int off3 = o[3].front().offset();
          auto d2 = make_shared<RDM<2>>(nact);
          for (auto& i3 : o[3].range())
            for (auto& i2 : o[2].range())
              for (auto& i1 : o[1].range())
                for (auto& i0 : o[0].range()) {
                  auto input = den2cit->get_block(i0, i1, i2, i3);
                  for (size_t io3 = 0; io3 != i3.size(); ++io3)
                    for (size_t io2 = 0; io2 != i2.size(); ++io2)
                      for (size_t io1 = 0; io1 != i1.size(); ++io1)
                        copy_n(&input[0 + i0.size() * (io1 + i1.size() * (io2 + i2.size() * io3))], i0.size(),
                               d2->element_ptr(i0.offset() - off0, io1 + i1.offset() - off1, io2 + i2.offset() - off2, io3 + i3.offset() - off3));
                }
          den2cirdm->emplace(nst, mst, d2);
        }

        // collect den3ci
        {
          vector<IndexRange>o = den3cit->indexrange();
          const int off0 = o[0].front().offset();
          const int off1 = o[1].front().offset();
          const int off2 = o[2].front().offset();
          const int off3 = o[3].front().offset();
          const int off4 = o[4].front().offset();
          const int off5 = o[5].front().offset();
          auto d3 = make_shared<RDM<3>>(nact);
          for (auto& i5 : o[5].range())
            for (auto& i4 : o[4].range())
              for (auto& i3 : o[3].range())
                for (auto& i2 : o[2].range())
                  for (auto& i1 : o[1].range())
                    for (auto& i0 : o[0].range()) {
                      auto input = den3cit->get_block(i0, i1, i2, i3, i4, i5);
                      for (size_t io5 = 0; io5 != i5.size(); ++io5)
                        for (size_t io4 = 0; io4 != i4.size(); ++io4)
                          for (size_t io3 = 0; io3 != i3.size(); ++io3)
                            for (size_t io2 = 0; io2 != i2.size(); ++io2)
                              for (size_t io1 = 0; io1 != i1.size(); ++io1)
                                copy_n(&input[0 + i0.size() * (io1 + i1.size() * (io2 + i2.size() * (io3 + i3.size() * (io4 + i4.size() * io5))))],
                                       i0.size(), d3->element_ptr(i0.offset() - off0, io1 + i1.offset() - off1, io2 + i2.offset() - off2,
                                       io3 + i3.offset() - off3, io4 + i4.offset() - off4, io5 + i5.offset() - off5));
                    }
          den3cirdm->emplace(nst, mst, d3);
        }

        // collect den4ci
        {
          vector<IndexRange>o = den4cit->indexrange();
          const int off0 = o[0].front().offset();
          const int off1 = o[1].front().offset();
          const int off2 = o[2].front().offset();
          const int off3 = o[3].front().offset();
          const int off4 = o[4].front().offset();
          const int off5 = o[5].front().offset();
          auto d4 = make_shared<RDM<3>>(nact);
          for (auto& i5 : o[5].range())
            for (auto& i4 : o[4].range())
              for (auto& i3 : o[3].range())
                for (auto& i2 : o[2].range())
                  for (auto& i1 : o[1].range())
                    for (auto& i0 : o[0].range()) {
                      auto input = den4cit->get_block(i0, i1, i2, i3, i4, i5);
                      for (size_t io5 = 0; io5 != i5.size(); ++io5)
                        for (size_t io4 = 0; io4 != i4.size(); ++io4)
                          for (size_t io3 = 0; io3 != i3.size(); ++io3)
                            for (size_t io2 = 0; io2 != i2.size(); ++io2)
                              for (size_t io1 = 0; io1 != i1.size(); ++io1)
                                copy_n(&input[0 + i0.size() * (io1 + i1.size() * (io2 + i2.size() * (io3 + i3.size() * (io4 + i4.size() * io5))))],
                                       i0.size(), d4->element_ptr(i0.offset() - off0, io1 + i1.offset() - off1, io2 + i2.offset() - off2,
                                       io3 + i3.offset() - off3, io4 + i4.offset() - off4, io5 + i5.offset() - off5));
                    }
          den4cirdm->emplace(nst, mst, d4);
        }
        // All determinant batches contract the same density for this reference pair.
        if (info_->shift_imag() && info_->shift() != 0.0 && (!info_->sssr() || nst == mst)) {
          *den1cirdm->at(nst, mst) += *etensor1_->at(nst, mst);
          *den2cirdm->at(nst, mst) += *etensor2_->at(nst, mst);
          *den3cirdm->at(nst, mst) += *etensor3_->at(nst, mst);
          *den4cirdm->at(nst, mst) += *etensor4_->at(nst, mst);
        }
    }
  }

  return tie(den0cirdm, den1cirdm, den2cirdm, den3cirdm, den4cirdm);
}


shared_ptr<VectorB> MSCASPT2::MSCASPT2::contract_rdm_deriv(shared_ptr<const CIWfn> ciwfn, int offset, int size, shared_ptr<const Matrix> fock) {
  const size_t ndet = ci_deriv_->data(0)->size();
  const size_t nact  = info_->nact();
  auto out = make_shared<VectorB>(ndet);

  // rdm0deriv contraction
  {
    blas::ax_plus_y_n(*den0cirdmt, rdm0deriv_->data(), size, out->data()+offset);
  }

  // rdm1deriv contraction
  {
    const size_t nact2 = nact * nact;
    dgemv_("N", size, nact2, 1.0, rdm1deriv_->data(), size, den1cirdmt->data(), 1, 1.0, out->data()+offset, 1);
  }

  // rdm2deriv contraction
  {
    const size_t nact2 = nact * nact;
    const size_t nact4 = nact2 * nact2;
    dgemv_("N", size, nact4, 1.0, rdm2deriv_->data(), size, den2cirdmt->data(), 1, 1.0, out->data()+offset, 1);
  }

  // rdm3, 4 deriv contraction
  {
    const size_t nact2 = nact * nact;
    const size_t nact4 = nact2 * nact2;
    const size_t nact5 = nact4 * nact;
    shared_ptr<RDM<3>> den3cif = den4cirdmt->clone();
    dgemm_("N", "T", nact5, nact, nact, -1.0, den4cirdmt->data(), nact5, fock->data(), nact, 1.0, den3cif->data(), nact5);

    const size_t nact6 = nact4 * nact2;
    blas::ax_plus_y_n(1.0, den3cirdmt->data(), nact6, den3cif->data());

    {
      shared_ptr<RDM<2>> den3cis = den2cirdmt->clone();
      for (int i = 0; i != nact; ++i)
        for (int j = 0; j != nact; ++j)
          for (int l = 0; l != nact; ++l)
            for (int m = 0; m != nact; ++m)
              for (int n = 0; n != nact; ++n) {
                den3cis->element(i,l,m,n) += den3cif->element(i,j,j,l,m,n);
                den3cis->element(i,l,m,n) += den3cif->element(m,j,i,l,j,n);
              }
      dgemv_("N", size, nact4, -1.0, rdm2deriv_->data(), size, den3cis->data(), 1, 1.0, out->data()+offset, 1);
    }

    {
      shared_ptr<RDM<2>> den3cis = den2cirdmt->clone();
      for (int i = 0; i != nact; ++i)
        for (int j = 0; j != nact; ++j)
          for (int l = 0; l != nact; ++l)
            for (int m = 0; m != nact; ++m)
              for (int n = 0; n != nact; ++n) {
                den3cis->element(i,l,m,n) += den4cirdmt->element(j,n,i,l,m,j);
                den3cis->element(i,l,m,n) += den4cirdmt->element(i,l,j,n,m,j);
              }
      dgemv_("N", size, nact4, -1.0, rdm3fderiv_->data(), size, den3cis->data(), 1, 1.0, out->data()+offset, 1);
    }

    {
      shared_ptr<Matrix> dtensor = rdm1deriv_->clone();
      // TODO these operations should be made half (nact4 -> nunique)
      dgemm_("N", "T", size, nact2, nact4, 1.0, rdm2deriv_->data(), size, den3cif->data(), nact2, 1.0, dtensor->data(), size);
      dgemm_("N", "N", size, nact2, nact4, 1.0, rdm3fderiv_->data(), size, den4cirdmt->data(), nact4, 1.0, dtensor->data(), size);

      {
        const size_t lena = ciwfn->det()->lena();
        const size_t lenb = ciwfn->det()->lenb();

        for (size_t ij = 0; ij != nact2; ++ij) {
          const size_t j = ij / nact;
          const size_t i = ij - j * nact;

          for (auto& iter : ciwfn->det()->phia(i, j)) {
            const size_t iaJ = iter.source;
            const size_t iaK = iter.target;
            const double sign = static_cast<double>(iter.sign);
            for (size_t ib = 0; ib != lenb; ++ib) {
              const size_t iK = ib + iaK * lenb;
              const size_t iJ = ib + iaJ * lenb;
              if ((iK - offset) < size && iK >= offset)
                (*out)[iJ] += sign * dtensor->element(iK - offset, ij);
            }
          }

          for (size_t ia = 0; ia != lena; ++ia) {
            for (auto& iter : ciwfn->det()->phib(i, j)) {
              const size_t ibJ = iter.source;
              const size_t ibK = iter.target;
              const double sign = static_cast<double>(iter.sign);
              const size_t iK = ibK + ia * lenb;
              const size_t iJ = ibJ + ia * lenb;
              if ((iK - offset) < size && iK >= offset)
                (*out)[iJ] += sign * dtensor->element(iK - offset, ij);
            }
          }
        }
      }
    }
  }

  return out;
}

#endif
