//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: moint.cc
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

#include <src/smith/moint.h>
#include <src/smith/smith_util.h>
#include <src/mat1e/rel/relhcore.h>
#include <src/df/reldffull.h>
#include <src/scf/dhf/dfock.h>
#include <src/ci/zfci/reljop.h>
#include <src/util/math/quatmatrix.h>
#include <src/util/exception.h>
#include <src/util/f77.h>
#include <src/util/parallel/xms_memory_trace.h>
#include <src/util/parallel/xms_memory_budget.h>
#include <src/util/parallel/xms_memory_plan.h>
#include <src/util/parallel/thread_budget.h>
#include <src/df/ao_panels.h>
#include <src/smith/direct_config.h>
#include <src/smith/direct_integrals.h>
#include <src/smith/caspt2/aibj_stream.h>
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <tuple>
#include <unordered_set>

using namespace std;
using namespace bagel;
using namespace bagel::SMITH;


template<typename DataType>
K2ext<DataType>::K2ext(shared_ptr<const SMITH_Info<DataType>> r, shared_ptr<const MatType> c, const vector<IndexRange>& b)
  : info_(r), coeff_(c), blocks_(b) {

  // so far MOInt can be called for 2-external K integral and all-internals.
  if (blocks_[0] != blocks_[2] || blocks_[1] != blocks_[3])
    throw logic_error("MOInt called with wrong blocks");
  init();
}


template<>
void K2ext<complex<double>>::init() {
  // bits to store
  const bool braket = blocks_[0] == blocks_[1] && blocks_[2] == blocks_[3];
  const list<vector<int>> cblocks_int = braket ?
    list<vector<int>>{{0,0,0,0}, {0,0,0,1}, {0,0,1,1}, {0,1,0,1}, {0,1,1,0}, {0,1,1,1}, {1,1,1,1}} :
    list<vector<int>>{{0,0,0,0}, {0,0,0,1}, {0,0,1,0}, {0,0,1,1}, {0,1,0,1}, {0,1,1,0}, {0,1,1,1}, {1,0,1,1}, {1,0,1,0}, {1,1,1,1}};
  // convert this to list<vector<bool>>
  list<vector<bool>> cblocks;
  for (auto& i : cblocks_int) {
    vector<bool> tmp;
    for (auto& j : i)
      tmp.push_back(static_cast<bool>(j));
    cblocks.push_back(tmp);
  }
  // tabluate all the blocks that are to be stored
  unordered_set<size_t> sparse;
  for (auto& i0 : blocks_[0])
    for (auto& i1 : blocks_[1])
      for (auto& i2 : blocks_[2])
        for (auto& i3 : blocks_[3])
          if (find(cblocks.begin(), cblocks.end(), vector<bool>{i0.kramers(), i1.kramers(), i2.kramers(), i3.kramers()}) != cblocks.end())
            sparse.insert(generate_hash_key(i0, i1, i2, i3));
  // allocate
  data_ = make_shared<Tensor_<complex<double>>>(blocks_, /*kramers*/true, sparse, /*alloc*/true);
  data_->set_stored_sectors(cblocks);

  // Aux index blocking
  const IndexRange aux(info_->geom()->df()->adist_now());
  const size_t astart = info_->geom()->df()->block(0)->astart();

  auto compute = [&, this](const bool gaunt, const bool breit) {
    // create an intermediate array
    using MapType = map<int, shared_ptr<Tensor_<complex<double>>>>;
    MapType ext, ext2;
    auto alpha = gaunt ? list<int>{Comp::X, Comp::Y, Comp::Z} : list<int>{Comp::L};

    for (auto& i : alpha) {
      ext.emplace(i, make_shared<Tensor_<complex<double>>>(vector<IndexRange>{aux, blocks_[0], blocks_[1]}, false, unordered_set<size_t>{}, true));
      if (breit)
        ext2.emplace(i, make_shared<Tensor_<complex<double>>>(vector<IndexRange>{aux, blocks_[0], blocks_[1]}, false, unordered_set<size_t>{}, true));
    }

    for (auto& i0 : blocks_[0]) {
      shared_ptr<const ZMatrix> i0coeff = coeff_->slice_copy(i0.offset(), i0.offset()+i0.size());
      list<shared_ptr<RelDFHalf>> half, half2;
      tie(half, half2) = RelJop::compute_half(info_->geom(), i0coeff, gaunt, breit);

      for (auto& i1 : blocks_[1]) {
        shared_ptr<const ZMatrix> i1coeff = coeff_->slice_copy(i1.offset(), i1.offset()+i1.size());
        shared_ptr<const ListRelDFFull> full, full2;
        full = RelJop::compute_full(i1coeff, half, true);
        if (breit)
          full2 = RelJop::compute_full(i1coeff, half2, false);

        for (auto& a : aux)
          if (a.offset() == astart) {
            const size_t bufsize = a.size()*i0.size()*i1.size();
            unique_ptr<complex<double>[]> buf(new complex<double>[bufsize]);
            auto comp = [&](shared_ptr<const ListRelDFFull> cfull, MapType& cext) {
              for (auto& data : cfull->data()) {
                auto block = data->get_block(a.offset(), a.size(), 0, i0.size(), 0, i1.size());
                assert(block->size() == bufsize);
                copy_n(block->data(), bufsize, buf.get());
                cext.at(data->alpha_comp())->put_block(buf, a, i0, i1);
              }
            };
            comp(full, ext);
            if (breit)
              comp(full2, ext2);
          }
      }
    }
    if (!breit) ext2 = ext;
    // wait for other nodes
    for (auto& i : ext)
      i.second->fence();
    for (auto& i : ext2)
      i.second->fence();

    // form four-index integrals
    const double gscale = gaunt ? (breit ? -0.25 /*we explicitly symmetrize*/ : -1.0) : 1.0;
    for (auto& i0 : blocks_[0]) {
      for (auto& i1 : blocks_[1]) {
        for (auto& i2 : blocks_[2]) {
          for (auto& i3 : blocks_[3]) {
            if (sparse.count(generate_hash_key(i0, i1, i2, i3)) == 0 || !data_->is_local(i0, i1, i2, i3))
              continue;
            const size_t bufsize = data_->get_size(i0, i1, i2, i3);
            unique_ptr<complex<double>[]> buf(new complex<double>[bufsize]);
            fill_n(buf.get(), bufsize, 0.0);

            for (auto& a : aux) {
              for (auto& i : alpha) {
                auto comp = [&] (const MapType& cext, const MapType& cext2) {
                  unique_ptr<complex<double>[]> data01 = cext.at(i)->get_block(a, i0, i1);
                  unique_ptr<complex<double>[]> data23 = cext2.at(i)->get_block(a, i2, i3);
                  btas::gemm_impl<true>::call(CblasColMajor, CblasTrans, CblasNoTrans, i0.size()*i1.size(), i2.size()*i3.size(), a.size(),
                                              gscale, data01.get(), a.size(), data23.get(), a.size(), 1.0, buf.get(), i0.size()*i1.size());
                };
                comp(ext, ext2);
                if (breit)
                  comp(ext2, ext);
              }
            }
            blas::conj_n(buf.get(), bufsize);
            data_->add_block(buf, i0, i1, i2, i3);
          }
        }
      }
    }
    data_->fence();
  };

  // coulomb operator
  compute(false, false);
  if (info_->gaunt())
    compute(true, info_->breit());

  map<vector<int>, pair<double,bool>> perm{{{0,1,2,3}, {1.0, false}}, {{2,3,0,1}, {1.0, false}}};
  if (braket) {
    perm.emplace(vector<int>{1,0,3,2}, make_pair(1.0, true));
    perm.emplace(vector<int>{3,2,1,0}, make_pair(1.0, true));
  }
  data_->set_perm(perm);
}


template<>
void K2ext<double>::init() {
  if (xms_memory::direct_integrals()) {
    data_ = make_shared<DirectIntegralTensor>(blocks_, info_->geom()->df(), coeff_);
    return;
  }

  shared_ptr<const DFDist> df = info_->geom()->df();
  // It is the easiest to do integral transformation for each blocks.
  assert(blocks_.size() == 4);
  // AO dimension
  assert(df->nbasis0() == df->nbasis1());

  const auto* panels = dynamic_cast<const xms_memory::PanelDF*>(df.get());
  const vector<Index> b0(blocks_[0].begin(), blocks_[0].end());
  const vector<Index> b1(blocks_[1].begin(), blocks_[1].end());
  const int nthreads = thread_budget::worker_threads();

  // Wave 2 Zero-aibj RI-streaming: omit (closed, virt, closed, virt) from v2_
  // and retain only compact whitened B_cv(Q, c, v) + 15-sector local-RMA v2_other.
  const auto& opt_cfg = smith_opt::active_config();
  const size_t nclosed_corr = (info_->nclosed() > info_->ncore())
      ? static_cast<size_t>(info_->nclosed() - info_->ncore()) : 0;
  const size_t nact_val = static_cast<size_t>(info_->nact());
  const size_t nvirt_val = static_cast<size_t>(info_->nvirt());
  const bool schur_elig = smith_opt::k2ext_aibj_schur_eligible(
      opt_cfg, info_->method(), info_->sssr(), info_->orthogonal_basis(),
      info_->maxiter(), nclosed_corr, nact_val, nvirt_val,
      info_->shift_imag(), info_->shift());
  const bool df_local_ok =
      (panels != nullptr) ||
      (df->block().size() == 1 && df->block(0)->asize() == df->naux() && df->block(0)->astart() == 0);
  const bool want_zero_aibj =
      smith_opt::should_stream_aibj(nclosed_corr, nvirt_val, /*is_real=*/true,
                                    info_->sssr(), schur_elig, /*direct_df=*/false) &&
      df_local_ok && df->naux() > 0 && df->nbasis0() > 0 &&
      coeff_->ndim() == df->nbasis0();

  if (want_zero_aibj) {
    using namespace xms_memory::sizing;
    const size_t q = df->naux();
    const size_t n = df->nbasis0();
    const size_t n0 = b0.size();
    const size_t n1 = b1.size();
    const size_t nclosed_mo = static_cast<size_t>(info_->nclosed());
    const size_t nocc_mo = static_cast<size_t>(info_->nocc());
    const size_t npos = numeric_limits<size_t>::max();

    vector<Index> closed_blks, virt_blks;
    vector<size_t> b0_to_cb(n0, npos);
    vector<size_t> b1_to_vb(n1, npos);
    for (size_t i0 = 0; i0 < n0; ++i0) {
      if (b0[i0].offset() < nclosed_mo) {
        b0_to_cb[i0] = closed_blks.size();
        closed_blks.push_back(b0[i0]);
      }
    }
    for (size_t i1 = 0; i1 < n1; ++i1) {
      if (b1[i1].offset() >= nocc_mo) {
        b1_to_vb[i1] = virt_blks.size();
        virt_blks.push_back(b1[i1]);
      }
    }

    if (!closed_blks.empty() && !virt_blks.empty()) {
      // Build sparse key set containing all 15 non-aibj sectors (omitting ONLY (c, v, c, v)).
      unordered_set<size_t> sparse_non_aibj;
      for (size_t i0 = 0; i0 < n0; ++i0) {
        for (size_t i1 = 0; i1 < n1; ++i1) {
          const bool cv01 = (b0_to_cb[i0] != npos && b1_to_vb[i1] != npos);
          for (size_t i2 = 0; i2 < n0; ++i2) {
            for (size_t i3 = 0; i3 < n1; ++i3) {
              const bool cv23 = (b0_to_cb[i2] != npos && b1_to_vb[i3] != npos);
              if (cv01 && cv23) continue;
              sparse_non_aibj.insert(generate_hash_key(b0[i0], b1[i1], b0[i2], b1[i3]));
            }
          }
        }
      }

      auto bcv = make_shared<CASPT2::AibjBcvStore>(q, closed_blks, virt_blks, /*track_workspace=*/true);
      auto sv2 = make_shared<CASPT2::AibjStreamV2Tensor>(blocks_, sparse_non_aibj, bcv);
      data_ = sv2;
      if (xms_memory::enabled())
        xms_memory::event("mo", "v2", "allocated", {data_->storage_window().localsize()});

      // Allocate compact buffer for ONLY the non-(c, v) 3-index blocks (B_ca, B_aa, B_av),
      // avoiding any duplicate full ext(Q, o, a+v) allocation alongside B_cv.
      size_t other_b_elems = 0;
      vector<size_t> other_b_off(n0 * n1, npos);
      for (size_t i0 = 0; i0 < n0; ++i0) {
        for (size_t i1 = 0; i1 < n1; ++i1) {
          if (b0_to_cb[i0] != npos && b1_to_vb[i1] != npos) continue;
          other_b_off[i0 * n1 + i1] = other_b_elems;
          other_b_elems = sum({other_b_elems, product({q, b0[i0].size(), b1[i1].size()})});
        }
      }
      unique_ptr<xms_memory::Workspace> other_b_charge;
      if (xms_memory::enabled() && other_b_elems > 0)
        other_b_charge.reset(new xms_memory::Workspace(fp64({other_b_elems})));
      unique_ptr<double[]> other_b_buf(other_b_elems > 0 ? new double[other_b_elems] : nullptr);
      if (other_b_charge) other_b_charge->materialized();

      vector<double*> other_b_ptrs(n0 * n1, nullptr);
      vector<size_t> pair_cb(n0 * n1, npos);
      vector<size_t> pair_vb(n0 * n1, npos);
      for (size_t i0 = 0; i0 < n0; ++i0) {
        for (size_t i1 = 0; i1 < n1; ++i1) {
          if (b0_to_cb[i0] != npos && b1_to_vb[i1] != npos) {
            pair_cb[i0 * n1 + i1] = b0_to_cb[i0];
            pair_vb[i0 * n1 + i1] = b1_to_vb[i1];
          } else {
            other_b_ptrs[i0 * n1 + i1] = other_b_buf.get() + other_b_off[i0 * n1 + i1];
          }
        }
      }

      // Single chunked batched half-transform + J^{-1/2} + second-transform directly into B_cv & other_b_buf.
      size_t half_cap = 512 * mib;
      if (auto* pool = xms_memory::ledger()) {
        const uint64_t avail = pool->available();
        half_cap = min<size_t>(2048 * mib, avail / 4);
      }

      size_t t_lo = 0;
      while (t_lo < n0) {
        size_t t_hi = t_lo;
        size_t chunk_ni = 0;
        while (t_hi < n0) {
          const size_t next_ni = chunk_ni + b0[t_hi].size();
          if (t_hi > t_lo && (q > lp64 / next_ni || fp64({q, next_ni, n}) > half_cap))
            break;
          chunk_ni = next_ni;
          ++t_hi;
        }

        bool contiguous = true;
        for (size_t t = t_lo + 1; t < t_hi; ++t) {
          if (b0[t].offset() != b0[t - 1].offset() + b0[t - 1].size()) {
            contiguous = false;
            break;
          }
        }
        vector<double> c_pack;
        const double* c_ptr = nullptr;
        size_t ldc = n;
        if (contiguous) {
          c_ptr = coeff_->element_ptr(0, b0[t_lo].offset());
          ldc = coeff_->ndim();
        } else {
          c_pack.resize(n * chunk_ni);
          size_t col = 0;
          for (size_t t = t_lo; t < t_hi; ++t) {
            const size_t ni = b0[t].size();
            copy_n(coeff_->element_ptr(0, b0[t].offset()), n * ni, c_pack.data() + n * col);
            col += ni;
          }
          c_ptr = c_pack.data();
          ldc = n;
        }

        const size_t half_elems = product({q, chunk_ni, n});
        unique_ptr<xms_memory::Workspace> half_charge;
        if (xms_memory::enabled())
          half_charge.reset(new xms_memory::Workspace(fp64({half_elems})));
        unique_ptr<double[]> half_buf(new double[half_elems]);
        if (half_charge) half_charge->materialized();

        if (panels) {
          panels->half_batch(c_ptr, ldc, chunk_ni, half_buf.get(), /*apply_j=*/true);
        } else {
          const double* ao = df->block(0)->data();
          const double* jhalf = df->data2()->data();
          const size_t k_tile = max<size_t>(
              1, min<size_t>(chunk_ni, (256 * 1024) / max<size_t>(1, q * sizeof(double))));
          const int t_ao = (nthreads > 1 && n >= 2) ? min<int>(nthreads, static_cast<int>(n)) : 1;
#ifdef _OPENMP
          #pragma omp parallel num_threads(t_ao) if (t_ao > 1)
#endif
          {
            thread_budget::ScopedMklLocalThreads mkl_one(t_ao > 1 ? 1 : nthreads);
            vector<double> tmp(q * k_tile);
#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (size_t s = 0; s < n; ++s) {
              double* h_s = half_buf.get() + q * chunk_ni * s;
              dgemm_("N", "N", q, chunk_ni, n, 1.0, ao + q * n * s, q, c_ptr, ldc, 0.0, h_s, q);
              for (size_t k0 = 0; k0 < chunk_ni; k0 += k_tile) {
                const size_t kb = min(k_tile, chunk_ni - k0);
                double* slice = h_s + q * k0;
                dgemm_("N", "N", q, kb, q, 1.0, jhalf, q, slice, q, 0.0, tmp.data(), q);
                copy_n(tmp.data(), q * kb, slice);
              }
            }
          }
        }

        struct FillBJob {
          size_t i_local_off;
          size_t ni;
          size_t j_off;
          size_t nj;
          double* dst;
          size_t ldc_dst;
        };
        const size_t qnc_bcv = q * bcv->nclosed();
        vector<FillBJob> jobs;
        jobs.reserve((t_hi - t_lo) * n1);
        size_t i_local_off = 0;
        for (size_t t = t_lo; t < t_hi; ++t) {
          for (size_t i1 = 0; i1 < n1; ++i1) {
            const size_t pid = t * n1 + i1;
            if (pair_cb[pid] != npos) {
              // Packed per-vb layout Q x (nc * n_vb): write rows [c_off, c_off + ni) with ldc = q * nc.
              double* dst = bcv->vblock_ptr_mut(pair_vb[pid]) + q * bcv->closed_local_offsets()[pair_cb[pid]];
              jobs.push_back({i_local_off, b0[t].size(), b1[i1].offset(), b1[i1].size(), dst, qnc_bcv});
            } else {
              jobs.push_back({i_local_off, b0[t].size(), b1[i1].offset(), b1[i1].size(), other_b_ptrs[pid], q * b0[t].size()});
            }
          }
          i_local_off += b0[t].size();
        }

        const int t_ext = (nthreads > 1 && jobs.size() >= 2)
                              ? min<int>(nthreads, static_cast<int>(jobs.size()))
                              : 1;
        const size_t lda_half = q * chunk_ni;
        const size_t ldc_coeff = coeff_->ndim();
#ifdef _OPENMP
        #pragma omp parallel num_threads(t_ext) if (t_ext > 1)
#endif
        {
          thread_budget::ScopedMklLocalThreads mkl_one(t_ext > 1 ? 1 : nthreads);
#ifdef _OPENMP
          #pragma omp for schedule(dynamic, 1)
#endif
          for (size_t idx = 0; idx < jobs.size(); ++idx) {
            const auto& jb = jobs[idx];
            dgemm_("N", "N", q * jb.ni, jb.nj, n, 1.0,
                   half_buf.get() + q * jb.i_local_off, lda_half,
                   coeff_->element_ptr(0, jb.j_off), ldc_coeff,
                   0.0, jb.dst, jb.ldc_dst);
          }
        }
        t_lo = t_hi;
      }

      // Form ONLY the 15 non-aibj sectors of v2_ in parallel (skips all (c, v, c, v) DGEMMs!).
      struct NonAibjTask {
        size_t pair01;
        size_t pair23;
        size_t m;
        size_t k_cols;
        size_t off01;
        size_t off23;
        bool symmetric_pair;
      };
      vector<NonAibjTask> tasks;
      for (size_t i0 = 0; i0 < n0; ++i0) {
        for (size_t i1 = 0; i1 < n1; ++i1) {
          const size_t hashkey01 = generate_hash_key(b0[i0], b1[i1]);
          const size_t m = b0[i0].size() * b1[i1].size();
          for (size_t i2 = 0; i2 < n0; ++i2) {
            for (size_t i3 = 0; i3 < n1; ++i3) {
              const size_t hashkey23 = generate_hash_key(b0[i2], b1[i3]);
              if (hashkey23 > hashkey01) continue;
              if (!data_->exists(b0[i0], b1[i1], b0[i2], b1[i3])) continue;
              if (!data_->is_local(b0[i0], b1[i1], b0[i2], b1[i3])) continue;
              size_t rank01 = 0, off01 = 0, sz01 = 0;
              tie(rank01, off01, sz01) = data_->storage_window().locate(
                  generate_hash_key(b0[i0], b1[i1], b0[i2], b1[i3]));
              const size_t k_cols = b0[i2].size() * b1[i3].size();
              assert(rank01 == 0 && sz01 == m * k_cols);
              size_t off23 = off01;
              const bool sym = (hashkey23 != hashkey01);
              if (sym) {
                size_t rank23 = 0, sz23 = 0;
                tie(rank23, off23, sz23) = data_->storage_window().locate(
                    generate_hash_key(b0[i2], b1[i3], b0[i0], b1[i1]));
                assert(rank23 == 0 && sz23 == m * k_cols);
              }
              tasks.push_back({i0 * n1 + i1, i2 * n1 + i3, m, k_cols, off01, off23, sym});
            }
          }
        }
      }
      sort(tasks.begin(), tasks.end(), [](const NonAibjTask& a, const NonAibjTask& b) {
        return (a.m * a.k_cols) > (b.m * b.k_cols);
      });

      RMAWindow<double>::visit_local({&data_->storage_window()}, {&data_->storage_window()},
          [&](size_t, const vector<const double*>&, const vector<double*>& outs) {
        double* v2_base = outs[0];
        const int t_v2 = (nthreads > 1 && tasks.size() >= 2)
                             ? min<int>(nthreads, static_cast<int>(tasks.size()))
                             : 1;
#ifdef _OPENMP
        #pragma omp parallel num_threads(t_v2) if (t_v2 > 1)
#endif
        {
          thread_budget::ScopedMklLocalThreads mkl_one(t_v2 > 1 ? 1 : nthreads);
          const bool single_cb = (bcv->nclosed_blocks() == 1);
          vector<double> pack01, pack23;
#ifdef _OPENMP
          #pragma omp for schedule(dynamic, 1)
#endif
          for (size_t ti = 0; ti < tasks.size(); ++ti) {
            const auto& t = tasks[ti];
            const double* p01 = nullptr;
            if (pair_cb[t.pair01] != npos) {
              if (single_cb) {
                p01 = bcv->vblock_ptr(pair_vb[t.pair01]);
              } else {
                if (pack01.size() < q * t.m) pack01.resize(q * t.m);
                bcv->pack_tile(pair_cb[t.pair01], pair_vb[t.pair01], pack01.data());
                p01 = pack01.data();
              }
            } else {
              p01 = other_b_ptrs[t.pair01];
            }
            const double* p23 = nullptr;
            if (pair_cb[t.pair23] != npos) {
              if (single_cb) {
                p23 = bcv->vblock_ptr(pair_vb[t.pair23]);
              } else {
                if (pack23.size() < q * t.k_cols) pack23.resize(q * t.k_cols);
                bcv->pack_tile(pair_cb[t.pair23], pair_vb[t.pair23], pack23.data());
                p23 = pack23.data();
              }
            } else {
              p23 = other_b_ptrs[t.pair23];
            }
            double* dst01 = v2_base + t.off01;
            dgemm_("T", "N", t.m, t.k_cols, q, 1.0, p01, q, p23, q, 0.0, dst01, t.m);
            if (t.symmetric_pair) {
              blas::transpose(dst01, static_cast<int>(t.m), static_cast<int>(t.k_cols), v2_base + t.off23);
            }
          }
        }
      });
      data_->fence();

      const double aibj_mib = static_cast<double>(nclosed_corr) * nclosed_corr *
                              nvirt_val * nvirt_val * 8.0 / (1024.0 * 1024.0);
      const double bcv_mib = static_cast<double>(bcv->bytes()) / (1024.0 * 1024.0);
      const double v2o_mib = static_cast<double>(data_->storage_window().localsize()) * 8.0 / (1024.0 * 1024.0);
      ostringstream oss;
      oss << "    * SMITH Zero-aibj RI streaming active: omitted v2_aibj ("
          << fixed << setprecision(1) << aibj_mib << " MiB), B_cv="
          << bcv_mib << " MiB, v2_other=" << v2o_mib << " MiB";
      cout << oss.str() << endl;
      return;
    }
  }

  data_ = make_shared<Tensor_<double>>(blocks_);
  data_->allocate();
  if (xms_memory::enabled())
    xms_memory::event("mo", "v2", "allocated", {data_->storage_window().localsize()});

  // Aux index blocking
  const IndexRange aux(panels ? panels->aux_dist() : df->adist_now());

  // create an intermediate array
  Tensor_<double> ext(vector<IndexRange>{aux, blocks_[0], blocks_[1]});
  ext.allocate();
  if (xms_memory::enabled())
    xms_memory::event("mo", "B", "allocated", {ext.storage_window().localsize()});

  const vector<Index> aux_vec(aux.begin(), aux.end());

  const bool fast_single_rank_ext =
      (mpi__->size() == 1) && ext.storage_window().is_local_storage() && aux_vec.size() == 1 &&
      (panels != nullptr ||
       (df->block().size() == 1 && df->block(0)->asize() == df->naux() && df->block(0)->astart() == 0));

  if (fast_single_rank_ext) {
    using namespace xms_memory::sizing;
    const size_t q = df->naux();
    const size_t n = df->nbasis0();
    const Index& a0 = aux_vec[0];

    RMAWindow<double>::visit_local({&ext.storage_window()}, {&ext.storage_window()},
        [&](size_t, const vector<const double*>&, const vector<double*>& outs) {
      double* ext_base = outs[0];

      // Chunk blocks_[0] into large batches so PanelDF reads the triangular AO file
      // once (instead of once per i0 tile) and resident DF runs parallel over s.
      size_t half_cap = 512 * mib;
      if (auto* pool = xms_memory::ledger()) {
        const uint64_t avail = pool->available();
        half_cap = min<size_t>(half_cap, avail / 2);
      }

      size_t t_lo = 0;
      while (t_lo < b0.size()) {
        size_t t_hi = t_lo;
        size_t chunk_ni = 0;
        while (t_hi < b0.size()) {
          const size_t next_ni = chunk_ni + b0[t_hi].size();
          if (t_hi > t_lo && (q > lp64 / next_ni || fp64({q, next_ni, n}) > half_cap))
            break;
          chunk_ni = next_ni;
          ++t_hi;
        }

        bool contiguous = true;
        for (size_t t = t_lo + 1; t < t_hi; ++t) {
          if (b0[t].offset() != b0[t - 1].offset() + b0[t - 1].size()) {
            contiguous = false;
            break;
          }
        }
        vector<double> c_pack;
        const double* c_ptr = nullptr;
        size_t ldc = n;
        if (contiguous) {
          c_ptr = coeff_->element_ptr(0, b0[t_lo].offset());
          ldc = coeff_->ndim();
        } else {
          c_pack.resize(n * chunk_ni);
          size_t col = 0;
          for (size_t t = t_lo; t < t_hi; ++t) {
            const size_t ni = b0[t].size();
            copy_n(coeff_->element_ptr(0, b0[t].offset()), n * ni, c_pack.data() + n * col);
            col += ni;
          }
          c_ptr = c_pack.data();
          ldc = n;
        }

        const size_t half_elems = product({q, chunk_ni, n});
        unique_ptr<xms_memory::Workspace> half_charge;
        if (xms_memory::enabled())
          half_charge.reset(new xms_memory::Workspace(fp64({half_elems})));
        unique_ptr<double[]> half_buf(new double[half_elems]);
        if (half_charge) half_charge->materialized();

        if (panels) {
          panels->half_batch(c_ptr, ldc, chunk_ni, half_buf.get(), /*apply_j=*/true);
        } else {
          const double* ao = df->block(0)->data();
          const double* jhalf = df->data2()->data();
          const size_t k_tile = max<size_t>(
              1, min<size_t>(chunk_ni, (256 * 1024) / max<size_t>(1, q * sizeof(double))));
          const int t_ao = (nthreads > 1 && n >= 2) ? min<int>(nthreads, static_cast<int>(n)) : 1;
#ifdef _OPENMP
          #pragma omp parallel num_threads(t_ao) if (t_ao > 1)
#endif
          {
            thread_budget::ScopedMklLocalThreads mkl_one(t_ao > 1 ? 1 : nthreads);
            vector<double> tmp(q * k_tile);
#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (size_t s = 0; s < n; ++s) {
              double* h_s = half_buf.get() + q * chunk_ni * s;
              dgemm_("N", "N", q, chunk_ni, n, 1.0, ao + q * n * s, q, c_ptr, ldc, 0.0, h_s, q);
              for (size_t k0 = 0; k0 < chunk_ni; k0 += k_tile) {
                const size_t kb = min(k_tile, chunk_ni - k0);
                double* slice = h_s + q * k0;
                dgemm_("N", "N", q, kb, q, 1.0, jhalf, q, slice, q, 0.0, tmp.data(), q);
                copy_n(tmp.data(), q * kb, slice);
              }
            }
          }
        }

        struct ExtJob {
          size_t i_local_off;
          size_t ni;
          size_t j_off;
          size_t nj;
          size_t ext_off;
        };
        vector<ExtJob> jobs;
        jobs.reserve((t_hi - t_lo) * b1.size());
        size_t i_local_off = 0;
        for (size_t t = t_lo; t < t_hi; ++t) {
          const auto& i0 = b0[t];
          for (const auto& i1 : b1) {
            size_t rank = 0, off = 0, sz = 0;
            tie(rank, off, sz) = ext.storage_window().locate(generate_hash_key(a0, i0, i1));
            assert(rank == 0 && sz == q * i0.size() * i1.size());
            jobs.push_back({i_local_off, i0.size(), i1.offset(), i1.size(), off});
          }
          i_local_off += i0.size();
        }

        const int t_ext = (nthreads > 1 && jobs.size() >= 2)
                              ? min<int>(nthreads, static_cast<int>(jobs.size()))
                              : 1;
        const size_t lda_half = q * chunk_ni;
        const size_t ldc_coeff = coeff_->ndim();
#ifdef _OPENMP
        #pragma omp parallel num_threads(t_ext) if (t_ext > 1)
#endif
        {
          thread_budget::ScopedMklLocalThreads mkl_one(t_ext > 1 ? 1 : nthreads);
#ifdef _OPENMP
          #pragma omp for schedule(dynamic, 1)
#endif
          for (size_t idx = 0; idx < jobs.size(); ++idx) {
            const auto& jb = jobs[idx];
            dgemm_("N", "N", q * jb.ni, jb.nj, n, 1.0,
                   half_buf.get() + q * jb.i_local_off, lda_half,
                   coeff_->element_ptr(0, jb.j_off), ldc_coeff,
                   0.0, ext_base + jb.ext_off, q * jb.ni);
          }
        }
        t_lo = t_hi;
      }
    });
  } else {
    // occ loop (general MPI / multi-block fallback)
    for (auto& i0 : blocks_[0]) {
      shared_ptr<DFHalfDist> df_half = df->compute_half_transform(coeff_->slice(i0.offset(), i0.offset()+i0.size()))->apply_J();
      // virtual loop
      for (auto& i1 : blocks_[1]) {
        shared_ptr<DFFullDist> df_full = df_half->compute_second_transform(coeff_->slice(i1.offset(), i1.offset()+i1.size()));
        const size_t bufsize = df_full->block(0)->size();
        unique_ptr<double[]> buf(new double[bufsize]);
        copy_n(df_full->block(0)->data(), bufsize, buf.get());

        for (auto& a : aux)
          if (a.offset() == (panels ? 0 : df->block(0)->astart()))
            ext.put_block(buf, a, i0, i1);
      }
    }
  }
  // wait for other nodes
  ext.fence();

  // form four-index integrals
  if (mpi__->size() == 1 && data_->storage_window().is_local_storage() && ext.storage_window().is_local_storage()) {
    const size_t n0 = b0.size();
    const size_t n1 = b1.size();
    const size_t npair = n0 * n1;
    const size_t naux_blk = aux_vec.size();

    vector<size_t> aux_sizes(naux_blk);
    vector<size_t> ext_offsets(naux_blk * npair);
    for (size_t ai = 0; ai < naux_blk; ++ai) {
      aux_sizes[ai] = aux_vec[ai].size();
      for (size_t i0 = 0; i0 < n0; ++i0) {
        for (size_t i1 = 0; i1 < n1; ++i1) {
          size_t rank = 0, off = 0, sz = 0;
          tie(rank, off, sz) = ext.storage_window().locate(generate_hash_key(aux_vec[ai], b0[i0], b1[i1]));
          assert(rank == 0 && sz == aux_sizes[ai] * b0[i0].size() * b1[i1].size());
          ext_offsets[ai * npair + i0 * n1 + i1] = off;
        }
      }
    }

    struct ContractionTask {
      size_t pair01;
      size_t pair23;
      size_t m;
      size_t k_cols;
      size_t off01;
      size_t off23;
      bool symmetric_pair;
    };
    vector<ContractionTask> tasks;
    tasks.reserve(npair * (npair + 1) / 2);
    for (size_t i0 = 0; i0 < n0; ++i0) {
      for (size_t i1 = 0; i1 < n1; ++i1) {
        const size_t hashkey01 = generate_hash_key(b0[i0], b1[i1]);
        const size_t m = b0[i0].size() * b1[i1].size();
        for (size_t i2 = 0; i2 < n0; ++i2) {
          for (size_t i3 = 0; i3 < n1; ++i3) {
            const size_t hashkey23 = generate_hash_key(b0[i2], b1[i3]);
            if (hashkey23 > hashkey01) continue;
            if (!data_->is_local(b0[i0], b1[i1], b0[i2], b1[i3])) continue;
            size_t rank01 = 0, off01 = 0, sz01 = 0;
            tie(rank01, off01, sz01) = data_->storage_window().locate(generate_hash_key(b0[i0], b1[i1], b0[i2], b1[i3]));
            const size_t k_cols = b0[i2].size() * b1[i3].size();
            assert(rank01 == 0 && sz01 == m * k_cols);
            size_t off23 = off01;
            const bool sym = (hashkey23 != hashkey01);
            if (sym) {
              size_t rank23 = 0, sz23 = 0;
              tie(rank23, off23, sz23) = data_->storage_window().locate(generate_hash_key(b0[i2], b1[i3], b0[i0], b1[i1]));
              assert(rank23 == 0 && sz23 == m * k_cols);
            }
            tasks.push_back({i0 * n1 + i1, i2 * n1 + i3, m, k_cols, off01, off23, sym});
          }
        }
      }
    }
    sort(tasks.begin(), tasks.end(), [](const ContractionTask& a, const ContractionTask& b) {
      return (a.m * a.k_cols) > (b.m * b.k_cols);
    });

    const double* ext_base = ext.storage_window().local_data();
    RMAWindow<double>::visit_local({&data_->storage_window()}, {&data_->storage_window()},
        [&](size_t, const vector<const double*>&, const vector<double*>& outs) {
      double* v2_base = outs[0];
      const int t_v2 = (nthreads > 1 && tasks.size() >= 2)
                           ? min<int>(nthreads, static_cast<int>(tasks.size()))
                           : 1;
#ifdef _OPENMP
      #pragma omp parallel num_threads(t_v2) if (t_v2 > 1)
#endif
      {
        thread_budget::ScopedMklLocalThreads mkl_one(t_v2 > 1 ? 1 : nthreads);
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (size_t ti = 0; ti < tasks.size(); ++ti) {
          const auto& t = tasks[ti];
          double* dst01 = v2_base + t.off01;
          for (size_t ai = 0; ai < naux_blk; ++ai) {
            const size_t asize = aux_sizes[ai];
            const double* p01 = ext_base + ext_offsets[ai * npair + t.pair01];
            const double* p23 = ext_base + ext_offsets[ai * npair + t.pair23];
            dgemm_("T", "N", t.m, t.k_cols, asize, 1.0, p01, asize, p23, asize, (ai == 0) ? 0.0 : 1.0, dst01, t.m);
          }
          if (t.symmetric_pair) {
            blas::transpose(dst01, static_cast<int>(t.m), static_cast<int>(t.k_cols), v2_base + t.off23);
          }
        }
      }
    });
  } else {
    for (auto& i0 : blocks_[0]) {
      for (auto& i1 : blocks_[1]) {
        for (auto& i2 : blocks_[2]) {
          for (auto& i3 : blocks_[3]) {
            const size_t hashkey01 = generate_hash_key(i0, i1);
            const size_t hashkey23 = generate_hash_key(i2, i3);
            if (hashkey23 > hashkey01) continue;
            if (!data_->is_local(i0, i1, i2, i3)) continue;

            const size_t bufsize = data_->get_size(i0, i1, i2, i3);
            unique_ptr<double[]> buf0(new double[bufsize]);
            fill_n(buf0.get(), bufsize, 0.0);

            for (auto& a : aux) {
              unique_ptr<double[]> data01 = ext.get_block(a, i0, i1);
              unique_ptr<double[]> data23 = ext.get_block(a, i2, i3);
              // contract and accumulate
              btas::gemm_impl<true>::call(CblasColMajor, CblasTrans, CblasNoTrans, i0.size()*i1.size(), i2.size()*i3.size(), a.size(),
                                          1.0, data01.get(), a.size(), data23.get(), a.size(), 1.0, buf0.get(), i0.size()*i1.size());
            }

            // put in place
            data_->put_block(buf0, i0, i1, i2, i3);

            if (hashkey23 != hashkey01) {
              unique_ptr<double[]> buf1(new double[bufsize]);
              blas::transpose(buf0.get(), i0.size()*i1.size(), i2.size()*i3.size(), buf1.get());
              data_->put_block(buf1, i2, i3, i0, i1);
            }
          }
        }
      }
    }
  }
  data_->fence();
  if (xms_memory::enabled())
    xms_memory::event("mo", "B", "last_read", {ext.storage_window().localsize()});
}


template<typename DataType>
MOFock<DataType>::MOFock(shared_ptr<const SMITH_Info<DataType>> r, const vector<IndexRange>& b) : info_(r), coeff_(info_->coeff()), blocks_(b) {
  assert(b.size() == 2 && b[0] == b[1]);

  init();
}


template<>
void MOFock<complex<double>>::init() {
  const int ncore   = info_->ncore();
  const int nclosed = info_->nclosed() - ncore;
  assert(nclosed >= 0);
  const int nocc    = info_->nocc();
  const int nact    = info_->nact();

  auto relref = dynamic_pointer_cast<const RelReference>(info_->ref());

  // first hcore
  auto hcore = make_shared<RelHcore>(info_->geom());
  shared_ptr<ZMatrix> cfock;
  core_energy_ = 0.0;
  if (ncore+nclosed) {
    cfock = make_shared<DFock>(info_->geom(), hcore, coeff_->slice_copy(0, 2*(ncore+nclosed)),
                               info_->gaunt(), info_->breit(), /*store_half*/false, info_->breit());
    shared_ptr<const ZMatrix> den = coeff_->form_density_rhf(2*(ncore+nclosed), 0);
    core_energy_ = detail::real((*den * (*hcore+*cfock)).trace()) * 0.5;
  } else {
    cfock = hcore->copy();
  }

  // active fock
  shared_ptr<const ZMatrix> fock1;
  if (nact) {
    shared_ptr<ZMatrix> tmp = relref->rdm1_av()->get_conjg();
    tmp->sqrt();
    shared_ptr<ZMatrix> weighted_coeff = coeff_->slice_copy(2*(ncore+nclosed), 2*nocc);
    *weighted_coeff *= *tmp;
    fock1 = make_shared<DFock>(info_->geom(), cfock, weighted_coeff, info_->gaunt(), info_->breit(), false, info_->breit());
  } else {
    fock1 = cfock;
  }

  // We substitute diagonal part of the two-body integrals.
  // Note that E_ij,kl = E_ij E_kl - delta_jk E_il
  // and SMITH uses E_ij E_kl type excitations throughout. j and k must be active
  if (nact) {
    cfock = make_shared<DFock>(info_->geom(), cfock, coeff_->slice_copy(2*(ncore+nclosed), 2*nocc),
                               info_->gaunt(), info_->breit(), /*store_half*/false, /*robust*/info_->breit(),
                               /*scale_exch*/0.5, /*scale_coulomb*/0.0);
  }

  // if closed/virtual orbitals are present, we diagonalize the fock operator within this subspace
  const ZMatrix forig = *coeff_ % *fock1 * *coeff_;
  VectorB eig(forig.ndim());
  auto newcoeff = coeff_->copy();
  if (nclosed > 1) {
    auto fcl = make_shared<QuatMatrix>(*forig.get_submatrix(0, 0, (ncore+nclosed)*2, (ncore+nclosed)*2));
    assert(fcl->is_t_symmetric(1.0e-6));
    fcl->diagonalize(eig);
    newcoeff->copy_block(0, 0, newcoeff->ndim(), (ncore+nclosed)*2, newcoeff->slice(0, (ncore+nclosed)*2) * *fcl);
    if (ncore)
      cout << endl << "  Core orbital energies: " << endl;
    for (int i = 0; i != ncore+nclosed; ++i) {
      if (i == ncore)
        cout << endl << "  Closed orbital energies: " << endl;
      cout << "    " << i+1 << "  " << setw(12) << setprecision(4) << fixed << eig[i] << endl;
    }
    cout << endl;
  }

  const int nvirt = info_->nvirt();
  const int nvirtall = nvirt+info_->nfrozenvirt();
  if (nvirtall > 1) {
    auto fvirt = make_shared<QuatMatrix>(*forig.get_submatrix(nocc*2, nocc*2, nvirtall*2, nvirtall*2));
    assert(fvirt->is_t_symmetric(1.0e-6));
    fvirt->diagonalize(eig);

    const ZMatrix crot = coeff_->slice(nocc*2, (nocc+nvirtall)*2) * *fvirt;
    newcoeff->copy_block(0, nocc*2,       newcoeff->ndim(), nvirt, crot.slice(0, nvirt));
    newcoeff->copy_block(0, nocc*2+nvirt, newcoeff->ndim(), nvirt, crot.slice(nvirtall, nvirtall+nvirt));
    if (info_->nfrozenvirt() > 0) {
      cout << "       - Truncating virtual orbitals: " << setw(20) << setprecision(10) << eig[nvirt] << endl;
      newcoeff = newcoeff->slice_copy(0, (nocc+nvirt)*2);
    }
    cout << endl << "  Virtual orbital energies: " << endl;
    for (int i = 0; i != nvirtall; ++i) {
      if (i == nvirt)
        cout << endl << "  Deleted orbital energies: " << endl;
      cout << "    " << nvirtall - i << "  " << setw(12) << setprecision(4) << fixed << eig[i] << endl;
    }
    cout << endl;
  }

  // **** CAUTION **** updating the coefficient
  coeff_ = newcoeff;

  auto f  = make_shared<ZMatrix>(*coeff_ % *fock1 * *coeff_);
  auto h1 = make_shared<ZMatrix>(*coeff_ % *cfock * *coeff_);

  if (!f->is_hermitian()) throw logic_error("Fock is not Hermitian");
  if (!h1->is_hermitian()) throw logic_error("Hcore is not Hermitian");

  if (info_->block_diag_fock()) {
    cout << "  * Removing off-diagonal blocks of the relativistic Fock matrix" << endl;
    if (to_lower(info_->method()) == "casa")
      cout << "    CAS/A with these blocks neglected is equivalent to partially contracted NEVPT2." << endl;
    auto fsave = f->copy();
    f->zero();
    const int nc = 2;
    assert(f->ndim() == f->mdim() && f->ndim() == nc * info_->nocc() + nc * info_->nvirt());
    f->copy_block(0, 0, nc*info_->nclosed(), nc*info_->nclosed(), fsave->get_submatrix(0, 0, nc*info_->nclosed(), nc*info_->nclosed()));
    f->copy_block(nc*info_->nclosed(), nc*info_->nclosed(), nc*info_->nact(), nc*info_->nact(),
                  fsave->get_submatrix(nc*info_->nclosed(), nc*info_->nclosed(), nc*info_->nact(), nc*info_->nact()));
    f->copy_block(nc*info_->nocc(), nc*info_->nocc(), nc*info_->nvirt(), nc*info_->nvirt(),
                  fsave->get_submatrix(nc*info_->nocc(), nc*info_->nocc(), nc*info_->nvirt(), nc*info_->nvirt()));
  }

  data_ = fill_block<2,complex<double>>(f->get_conjg(), {0,0}, blocks_);
  h1_   = fill_block<2,complex<double>>(h1->get_conjg(), {0,0}, blocks_);

  // print out the Fock matrix and terminate when preparing for external RDM runs
  if (info_->external_rdm() == "noref") {
    stringstream ss; ss << scientific << setprecision(15);
    for (int i = 0; i != nact*2; ++i) {
      for (int j = 0; j != nact*2; ++j)
        ss << f->element(j+(nclosed+ncore)*2, i+(nclosed+ncore)*2) << " ";
      ss << endl;
    }
    ofstream fs("FOCKMAT");
    fs << ss.str();
    throw Termination("Fock matrix has been dumped in FOCKMAT");
  }
}

template<>
void MOFock<double>::init() {
  // for simplicity, I assume that the Fock matrix is formed at once (may not be needed).
  const int ncore   = info_->ncore();
  const int nclosed = info_->nclosed() - ncore;
  assert(nclosed >= 0);
  const int nocc    = info_->nocc();
  const int nact    = info_->nact();
  const int nbasis  = coeff_->ndim();

  // cfock
  shared_ptr<Matrix> cfock = info_->hcore()->copy();
  core_energy_ = 0.0;
  if (ncore+nclosed) {
    cfock = make_shared<Fock<1>>(info_->geom(), info_->hcore(), nullptr, coeff_->slice(0, ncore+nclosed), false, true);
    shared_ptr<const Matrix> den = coeff_->form_density_rhf(ncore+nclosed);
    core_energy_ = (*den * (*info_->hcore()+*cfock)).trace() * 0.5;
  }

  shared_ptr<const Matrix> fock1;
  if (nact) {
    Matrix tmp(nact, nact);
    copy_n(info_->rdm1_av()->data(), tmp.size(), tmp.data());
    tmp.sqrt();
    tmp.scale(1.0/sqrt(2.0));
    shared_ptr<Matrix> weighted_coeff = coeff_->slice_copy(ncore+nclosed, nocc);
    *weighted_coeff *= tmp;
    fock1 = make_shared<Fock<1>>(info_->geom(), cfock, nullptr, weighted_coeff, false, true);
  } else {
    fock1 = cfock;
  }

  // We substitute diagonal part of the two-body integrals.
  // Note that E_ij,kl = E_ij E_kl - delta_jk E_il
  // and SMITH uses E_ij E_kl type excitations throughout. j and k must be active
  if (nact) {
    shared_ptr<const DFHalfDist> half = info_->geom()->df()->compute_half_transform(coeff_->slice(ncore+nclosed, nocc))->apply_J();
    *cfock -= *half->form_2index(half, 0.5);
  }

  // if closed/virtual orbitals are present, we diagonalize the fock operator within this subspace
  const Matrix forig = *coeff_ % *fock1 * *coeff_;
  VectorB eig(nbasis);
  auto newcoeff = coeff_->copy();
  if (nclosed > 1) {
    shared_ptr<Matrix> fcl = forig.get_submatrix(0, 0, ncore+nclosed, ncore+nclosed);
    fcl->diagonalize(eig);
    newcoeff->copy_block(0, 0, nbasis, ncore+nclosed, newcoeff->slice(0, ncore+nclosed) * *fcl);
  }
  const int nvirt   = info_->nvirt();
  const int nvirtall = nvirt+info_->nfrozenvirt();
  if (nvirtall > 1) {
    shared_ptr<Matrix> fvirt = forig.get_submatrix(nocc, nocc, nvirtall, nvirtall);
    fvirt->diagonalize(eig);
    newcoeff->copy_block(0, nocc, nbasis, nvirtall, newcoeff->slice(nocc, nocc+nvirtall) * *fvirt);
    if (info_->nfrozenvirt() > 0) {
      cout << "       - Truncating virtual orbitals: " << setw(20) << setprecision(10) << eig[nvirt] << endl;
      newcoeff = newcoeff->slice_copy(0, nocc+nvirt);
    }
  }

  // **** CAUTION **** updating the coefficient
  coeff_ = newcoeff;
  auto f  = make_shared<Matrix>(*coeff_ % *fock1 * *coeff_);
  auto h1 = make_shared<Matrix>(*coeff_ % *cfock * *coeff_);

  if (info_->block_diag_fock()) {
    cout << "  * Removing off-diagonal blocks of the (nonrel) Fock matrix" << endl;
    if (to_lower(info_->method()) == "casa")
      cout << "    CAS/A with these blocks neglected is equivalent to partially contracted NEVPT2." << endl;
    auto fsave = f->copy();
    f->zero();
    const int nc = 1;
    assert(f->ndim() == f->mdim() && f->ndim() == nc * info_->nocc() + nc * info_->nvirt());
    f->copy_block(0, 0, nc*info_->nclosed(), nc*info_->nclosed(), fsave->get_submatrix(0, 0, nc*info_->nclosed(), nc*info_->nclosed()));
    f->copy_block(nc*info_->nclosed(), nc*info_->nclosed(), nc*info_->nact(), nc*info_->nact(), fsave->get_submatrix(nc*info_->nclosed(), nc*info_->nclosed(), nc*info_->nact(), nc*info_->nact()));
    f->copy_block(nc*info_->nocc(), nc*info_->nocc(), nc*info_->nvirt(), nc*info_->nvirt(), fsave->get_submatrix(nc*info_->nocc(), nc*info_->nocc(), nc*info_->nvirt(), nc*info_->nvirt()));
  }

  data_ = fill_block<2,double>(f, {0,0}, blocks_);
  h1_   = fill_block<2,double>(h1, {0,0}, blocks_);

  // print out the Fock matrix and terminate when preparing for external RDM runs
  if (info_->external_rdm() == "noref") {
    stringstream ss; ss << scientific << setprecision(15);
    for (int i = 0; i != nact; ++i) {
      for (int j = 0; j != nact; ++j)
        ss << f->element(j+nclosed+ncore, i+nclosed+ncore) << " ";
      ss << endl;
    }
    ofstream fs("FOCKMAT");
    fs << ss.str();
    throw Termination("Fock matrix has been dumped in FOCKMAT");
  }
}

/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
// explict instantiation at the end of the file
template class bagel::SMITH::K2ext<double>;
template class bagel::SMITH::K2ext<complex<double>>;
template class bagel::SMITH::MOFock<double>;
template class bagel::SMITH::MOFock<complex<double>>;
/////////////////////////////////////////////////////////////////////////////////////////////////////////////////////

#endif
