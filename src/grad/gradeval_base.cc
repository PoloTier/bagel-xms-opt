//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: gradeval_base.cc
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
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <climits>
#include <iostream>
#include <numeric>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef HAVE_MKL_H
#include "mkl_service.h"
#endif
#include <src/grad/gradeval_density.h>
#include <src/grad/dkhgrad.h>
#include <src/util/f77.h>
#include <src/integral/rys/gradbatch.h>
#include <src/integral/rys/gnaibatch.h>
#include <src/integral/os/goverlapbatch.h>
#include <src/integral/os/gkineticbatch.h>
#ifdef LIBINT_INTERFACE
#include <src/integral/libint/glibint.h>
#endif
#include <src/util/taskqueue.h>
#include <src/util/parallel/resources.h>
#include <src/util/parallel/mpi_interface.h>
#include <src/util/parallel/thread_budget.h>
#include <src/util/parallel/xms_memory_budget.h>
#include <src/util/parallel/xms_memory_plan.h>

using namespace std;
using namespace bagel;

namespace {

struct GradMKLGuard {
  bool active = false;
  int prev = 0;
  explicit GradMKLGuard(const bool enable) : active(enable) {
#ifdef HAVE_MKL_H
    if (active) prev = mkl_set_num_threads_local(1);
#endif
  }
  ~GradMKLGuard() {
#ifdef HAVE_MKL_H
    if (active) mkl_set_num_threads_local(prev);
#endif
  }
  GradMKLGuard(const GradMKLGuard&) = delete;
  GradMKLGuard& operator=(const GradMKLGuard&) = delete;
};

using xms_memory::sizing::product;
using xms_memory::sizing::sum;
using xms_memory::sizing::fp64;
using xms_memory::Refused;

size_t triangular(size_t n) {
  return product({n, sum({n, 1})}) / 2;
}

// One shell pair at a time, over a contiguous auxiliary tile [q0, q0+nq).
// Preserve the original ordering of the two AO indices (iq fastest, then r in s1, then s in s0).
struct DensityView {
  const double *qri, *coeff, *cd0, *d1ao;
  size_t nocc;

  void form(size_t q, size_t n, size_t q0, int nq, size_t r0, int nr,
            size_t s0, int ns, double* dst, double* reverse,
            const double* c_r = nullptr, const double* c_s = nullptr) const {
    const int ld_q = int(q);
    const int k_occ = int(nocc);
    const size_t nq_u = size_t(nq);
    const double* cr_ptr = c_r ? c_r : (coeff + r0);
    const int ld_cr = c_r ? nr : int(n);
    for (int s = 0; s < ns; ++s)
      dgemm_("N", "T", nq, nr, k_occ, 1.0, qri + q0 + q*nocc*(s0+s), ld_q,
             cr_ptr, ld_cr, 0.0, dst + nq_u*nr*s, nq);
    if (r0 == s0 && nr == ns) {
      // Same-shell symmetry: reverse(iq, s, r) == dst(iq, s, r), halving DGEMMs.
      for (int s = 0; s < ns; ++s) {
        const double dss = 2.0 * d1ao[(s0+s) + n*(s0+s)];
        double* diag = dst + nq_u*(size_t(s) + size_t(nr)*s);
        for (int i = 0; i < nq; ++i)
          diag[i] = 2.0 * diag[i] + cd0[q0+i] * dss;
        for (int r = 0; r < s; ++r) {
          const double dsum = d1ao[(s0+r) + n*(s0+s)] + d1ao[(s0+s) + n*(s0+r)];
          double* a = dst + nq_u*(size_t(r) + size_t(nr)*s);
          double* b = dst + nq_u*(size_t(s) + size_t(nr)*r);
          for (int i = 0; i < nq; ++i) {
            const double val = a[i] + b[i] + cd0[q0+i] * dsum;
            a[i] = val;
            b[i] = val;
          }
        }
      }
      return;
    }
    const double* cs_ptr = c_s ? c_s : (coeff + s0);
    const int ld_cs = c_s ? ns : int(n);
    for (int r = 0; r < nr; ++r)
      dgemm_("N", "T", nq, ns, k_occ, 1.0, qri + q0 + q*nocc*(r0+r), ld_q,
             cs_ptr, ld_cs, 0.0, reverse + nq_u*ns*r, nq);
    for (int s = 0; s < ns; ++s) {
      for (int r = 0; r < nr; ++r) {
        const double dsum = d1ao[(r0+r) + n*(s0+s)] + d1ao[(s0+s) + n*(r0+r)];
        double* a = dst + nq_u*(size_t(r) + size_t(nr)*s);
        const double* b = reverse + nq_u*(size_t(s) + size_t(ns)*r);
        for (int i = 0; i < nq; ++i)
          a[i] = (a[i] + b[i]) + cd0[q0+i] * dsum;
      }
    }
  }
};

void derivative_layout(const Geometry& geom, GradPlan& p, size_t& nao, size_t& naux) {
  p.workers = max(1, min<int>(thread_budget::worker_threads(), resources__->max_num_threads()));
#ifdef _OPENMP
  if (omp_in_parallel()) p.workers = 1;
#else
  p.workers = 1;
#endif
  nao = naux = 0;
  for (const auto& atom : geom.atoms())
    for (const auto& shell : atom->shells()) {
      p.ao_width = max(p.ao_width, size_t(shell->nbasis()));
      ++nao;
    }
  for (const auto& atom : geom.aux_atoms()) {
    if (atom->dummy()) continue;
    for (const auto& shell : atom->shells()) {
      p.aux_width = max(p.aux_width, size_t(shell->nbasis()));
      ++naux;
    }
  }
}

}  // namespace

GradPlan bagel::plan_gradient_group(const Geometry& geom, const GradOptions& opt, size_t nocc,
                                    size_t requests, uint64_t ci_capture, bool eligible) {
  GradPlan p;
  p.options = opt;
  p.requests = requests;
  const size_t n = geom.nbasis(), q = geom.naux();
  if (n > INT_MAX || q > INT_MAX || nocc > n)
    throw Refused("GradInt dimensions exceed LP64 BLAS limits");
  if (!eligible && opt.effective_density_storage == "streamed")
    throw Refused("streamed GradInt requires a single rank and standard analytical AO derivatives");
  size_t nao, naux;
  derivative_layout(geom,p,nao,naux);
  const uint64_t triples = product({triangular(nao), naux});
  if (opt.audit_triples && triples > (1u << 24))
    throw Refused("grad_opt.audit_triples supports up to 16777216 triples");
  const uint64_t block = product({p.ao_width,p.ao_width,p.aux_width});
  if (!block || block > INT_MAX) throw Refused("GradInt invalid derivative shell dimensions");
  const uint64_t nn = fp64({n,n}), qq = fp64({q,q}), half = fp64({q,n,nocc});
  // Each pending target has dfback, which is released when qri takes over.
  // Actual simultaneous live set during effective-density & GradInt after
  // half_ is released, full_/fullks_ are freed before dfback/halfjj_, and
  // sepd is applied in <= 64 MiB AO-nu slabs:
  //   2 * half (halfj + halfjj) + sepd_slab (<= 64 MiB) + qij/qijd (3*q*o^2)
  //   + metric qq + AO work matrices + shell/pair metadata + optional audit.
  const uint64_t sepd_slab = min<uint64_t>(half, 64ull << 20);
  const uint64_t common = sum({product({2,half}), sepd_slab, fp64({3,q,nocc,nocc}), qq,
                               fp64({5,n,n}), product({32,sum({nao,naux})}),
                               product({16,sum({triangular(nao),triangular(naux)})}),
                               opt.audit_triples ? triples : 0});
  const auto snapshot = thread_budget::query_memory_snapshot();
  uint64_t budget = opt.memory_mib << 20;
  if (auto* pool = xms_memory::ledger()) budget = min(budget, pool->available());
  auto fresh = xms_memory::fresh_capacity(8ull << 20);
  if (fresh.known) budget = min(budget, fresh.bytes);
  else if (snapshot.available_bytes) budget = min<uint64_t>(budget, snapshot.available_bytes);
  // Keep the release's batching heuristic as a preference. A single target
  // can exceed the heuristic only if it still fits the actual allowance.
  const uint64_t preferred = min<uint64_t>(8ull << 30,
      snapshot.available_bytes ? snapshot.available_bytes/4 : UINT64_MAX);
  const size_t max_group = min(requests, opt.response_group);
  for (size_t group = max_group; group; --group) {
    for (bool streamed : {false, true}) {
      if (streamed ? (!eligible || opt.effective_density_storage == "resident")
                   : opt.effective_density_storage == "streamed") continue;
      const uint64_t store = streamed ? sum({half,nn,fp64({q})}) : fp64({q,n,n});
      const uint64_t response = sum({store,qq,product({3,nn})});
      const uint64_t retained = product({group,sum({ci_capture,store})});
      if (retained > preferred && (group > 1 ||
          (!streamed && eligible && opt.effective_density_storage == "auto"))) continue;
      // Resident effective density transiently holds one qri(half) while building qrs.
      const uint64_t resident_qri_tmp = streamed ? 0 : half;
      const uint64_t fixed = sum({common, resident_qri_tmp, product({group,sum({ci_capture,response})})});
      if (fixed >= budget) continue;
      for (int nth = p.workers; nth > 0; --nth) {
        const uint64_t priv = fp64({size_t(nth),sum({product({3,group,size_t(geom.natom())}),
                                                     product({12,block})})});
        if (priv >= budget - fixed) continue;
        const uint64_t per_tile = fp64({size_t(nth),streamed ? 2u : 1u,block});
        const uint64_t cap = min(opt.df_tile_memory_mib << 20, budget - fixed - priv);
        const size_t tile = min({group,opt.target_tile,size_t(cap / per_tile)});
        if (!tile) continue;
        size_t aux_tile_plan = p.aux_width;
        uint64_t density_peak = product({per_tile,tile});
        if (streamed) {
          const size_t q_mult = (tile < group) ? (tile + 10) : (tile + 1);
          const uint64_t per_q = fp64({size_t(nth),q_mult,p.ao_width,p.ao_width});
          const uint64_t worker_per_q = fp64({q_mult,p.ao_width,p.ao_width});
          const size_t l2_q = max<size_t>(p.aux_width, size_t((512ULL * 1024ULL) / max<uint64_t>(1, worker_per_q)));
          const size_t desired_q = (opt.aux_tile == SIZE_MAX)
              ? min({q, size_t(512), l2_q})
              : max<size_t>(p.aux_width, opt.aux_tile);
          const size_t n_ao_pairs = triangular(nao);
          const size_t min_aux_tiles = max<size_t>(1, (4 * size_t(nth) + n_ao_pairs - 1) / max<size_t>(1, n_ao_pairs));
          const size_t bal_q = max<size_t>(p.aux_width, q / min_aux_tiles);
          const size_t mem_q = size_t(cap / max<uint64_t>(1, per_q));
          if (mem_q > p.aux_width) {
            aux_tile_plan = max<size_t>(p.aux_width, min({desired_q, bal_q, mem_q}));
            density_peak = product({per_q, aux_tile_plan});
          } else {
            aux_tile_plan = p.aux_width;
            density_peak = fp64({size_t(nth), tile + 1, p.ao_width, p.ao_width, p.aux_width});
          }
        }
        p.streamed = streamed;
        p.group = group;
        p.response_bytes = response;
        p.workers = nth;
        p.tile = tile;
        p.aux_tile = aux_tile_plan;
        p.peak_bytes = sum({fixed,priv,density_peak});
        return p;
      }
    }
  }
  throw Refused("GradInt " + opt.effective_density_storage +
                " cannot fit one response and one complete shell panel within " +
                to_string(budget) + " bytes and grad_opt.df_tile_memory_mib");
}

vector<shared_ptr<GradFile>> GradEval_base::contract_gradient_batch(const vector<GradContractTarget>& targets) {
  if (targets.empty()) return {};
  // Generic callers supply already-materialized densities. Preserve their
  // existing admission policy and one shell buffer per worker.
  GradPlan plan;
  plan.group = plan.requests = targets.size();
  size_t nao, naux;
  derivative_layout(*geom_,plan,nao,naux);
  return contract_gradient_group(*this, geom_, targets, {}, plan, 0);
}

vector<shared_ptr<GradFile>> bagel::contract_gradient_group(
    GradEval_base& evaluator, const shared_ptr<const Geometry>& geom_,
    const vector<GradContractTarget>& targets, const vector<GradDensity>& densities,
    const GradPlan& plan, size_t first_target) {
  const auto start = chrono::steady_clock::now();
  const auto& opt = plan.options;
  const bool streamed = plan.streamed;
  vector<shared_ptr<GradFile>> outs;
  if (targets.empty()) return outs;

  const size_t ntarget = targets.size();
  const int natom = geom_->natom();
  const size_t nbas = geom_->nbasis();
  const size_t naux = geom_->naux();

  bool fast_ok = (mpi__->size() == 1) && !geom_->hcoreinfo()->dkh() && !geom_->has_finite_nucleus()
                 && natom > 0 && nbas > 0 && naux > 0;
  vector<DensityView> factors;
  if (streamed && densities.size() != ntarget)
    throw Refused("GradInt response count mismatch");
  for (size_t k = 0; fast_ok && k < ntarget; ++k) {
    const auto& t = targets[k];
    const ParallelDF* density = streamed ? static_cast<const ParallelDF*>(densities[k].qri.get()) : t.o.get();
    if (!t.d || !t.w || !density || !t.o2 || density->block().size() != 1) {
      fast_ok = false;
      break;
    }
    const auto& blk = density->block(0);
    if (blk->asize() != naux || blk->astart() != 0 ||
        (!streamed && blk->b1size() != nbas) || blk->b1start() != 0 ||
        blk->b2size() != nbas || blk->b2start() != 0 ||
        t.d->ndim() != nbas || t.d->mdim() != nbas ||
        t.w->ndim() != nbas || t.w->mdim() != nbas ||
        t.o2->ndim() != naux || t.o2->mdim() != naux) {
      fast_ok = false;
      break;
    }
    if (t.v && (t.v->ndim() != nbas || t.v->mdim() != nbas)) {
      fast_ok = false;
      break;
    }
    if (streamed) {
      const auto& d = densities[k];
      const size_t nocc = blk->b1size();
      if (!nocc || nocc > nbas || !d.coeff || d.coeff->ndim() != nbas || d.coeff->mdim() < nocc ||
          !d.cd0 || d.cd0->size() != naux || !d.d1ao || d.d1ao->ndim() != nbas || d.d1ao->mdim() != nbas)
        throw Refused("GradInt invalid response factor dimensions");
      factors.push_back({blk->data(),d.coeff->data(),d.cd0->data(),d.d1ao->data(),nocc});
    }
  }

  if (!fast_ok) {
    if (streamed) throw Refused("streamed GradInt requires a single complete qri block per target");
    outs.reserve(ntarget);
    for (size_t k = 0; k < ntarget; ++k) {
      const auto& t = targets[k];
      auto g = evaluator.contract_gradient(t.d, t.w, t.o, t.o2, t.v);
      outs.push_back(make_shared<GradFile>(*g));
    }
    return outs;
  }

  // Flat shell tables avoid per-task shared_ptr/vector heap allocations during enumeration.
  struct ShellRef {
    shared_ptr<const Shell> sh;
    int atom;
    int offset;
    bool spherical;
  };
  vector<ShellRef> ao_shells;
  {
    int ia = 0;
    auto oa = geom_->offsets().begin();
    for (auto a = geom_->atoms().begin(); a != geom_->atoms().end(); ++a, ++oa, ++ia) {
      auto o = oa->begin();
      for (auto b = (*a)->shells().begin(); b != (*a)->shells().end(); ++b, ++o)
        ao_shells.push_back({*b, ia, *o, (*b)->spherical()});
    }
  }
  vector<ShellRef> aux_shells;
  {
    int ia = 0;
    auto oa = geom_->aux_offsets().begin();
    for (auto a = geom_->aux_atoms().begin(); a != geom_->aux_atoms().end(); ++a, ++oa, ++ia) {
      if ((*a)->dummy() || (*a)->shells().empty()) continue;
      const bool sph = (*a)->shells().front()->spherical();
      auto o = oa->begin();
      for (auto b = (*a)->shells().begin(); b != (*a)->shells().end(); ++b, ++o)
        aux_shells.push_back({*b, ia, *o, sph});
    }
  }

  const size_t n_ao = ao_shells.size();
  const size_t n_aux = aux_shells.size();
  const size_t n_triples = product({triangular(n_ao),n_aux});
  const size_t tile = min(plan.tile,ntarget);
  const int nth = plan.workers;
  const size_t g_stride = product({ntarget,size_t(natom),3});
  struct AuxTile { size_t a0, a1; int q0, q_span; };
  vector<AuxTile> aux_tiles;
  const bool allow_super_tile = streamed && (plan.aux_tile > plan.aux_width);
  const size_t q_tile_cap = allow_super_tile ? plan.aux_tile : plan.aux_width;
  size_t max_q_span = plan.aux_width;
  if (allow_super_tile) {
    max_q_span = 0;
    for (size_t a0 = 0; a0 < n_aux; ) {
      const int q0 = aux_shells[a0].offset;
      int span = aux_shells[a0].sh->nbasis();
      size_t a1 = a0 + 1;
      while (a1 < n_aux) {
        const int n2 = aux_shells[a1].sh->nbasis();
        if (aux_shells[a1].offset != q0 + span || size_t(span + n2) > q_tile_cap) break;
        span += n2;
        ++a1;
      }
      aux_tiles.push_back({a0, a1, q0, span});
      max_q_span = max(max_q_span, size_t(span));
      a0 = a1;
    }
  }
  const bool use_super_tile = allow_super_tile && !aux_tiles.empty() && (aux_tiles.size() < n_aux);
  const bool cache_grad_slab = use_super_tile && (tile < ntarget);
  const size_t active_q_span = use_super_tile ? max_q_span : plan.aux_width;
  const size_t max_block = product({active_q_span,plan.ao_width,plan.ao_width});
  const size_t worker_stride = streamed ? product({max_block,tile + 1}) : product({max_block,tile});
  const size_t grad_slab_stride = cache_grad_slab ? product({size_t(9), max_block}) : 0;
  const size_t audit_words = opt.audit_triples ? xms_memory::sizing::ceil_div(n_triples,64) : 0;
  struct PairIdx { size_t i0, i1; };
  const auto density_bytes = fp64({size_t(nth),worker_stride});
  const auto grad_slab_bytes = fp64({size_t(nth),grad_slab_stride});
  const auto scratch_bytes = sum({density_bytes,grad_slab_bytes,fp64({size_t(nth),g_stride}),
          product({sizeof(PairIdx),sum({triangular(n_ao),triangular(n_aux)})}),
          product({sizeof(atomic<uint64_t>),audit_words})});
  xms_memory::Workspace scratch(scratch_bytes);
  vector<PairIdx> ao_pairs;
  ao_pairs.reserve(triangular(n_ao));
  for (size_t i0 = 0; i0 < n_ao; ++i0)
    for (size_t i1 = i0; i1 < n_ao; ++i1)
      ao_pairs.push_back({i0, i1});

  // Charge the angular recurrence and primitive/contraction counts before
  // dynamic dispatch. Only dispatch order changes, never shell orientation.
  const bool weighted = opt.shell_schedule == "weighted";
  const int chunk = opt.shell_chunk;
  if (weighted) {
    vector<double> cost;
    for (const auto& s : ao_shells) {
      const double l = s.sh->angular_number();
      cost.push_back(double(s.sh->num_primitive()) * s.sh->num_contracted() * (l+2)*(l+3));
    }
    sort(ao_pairs.begin(),ao_pairs.end(),[&](PairIdx a, PairIdx b) {
      return cost[a.i0]*cost[a.i1] > cost[b.i0]*cost[b.i1];
    });
  }
  vector<PairIdx> pairs2;
  pairs2.reserve(triangular(n_aux));
  for (size_t i0 = 0; i0 < n_aux; ++i0)
    for (size_t i1 = i0; i1 < n_aux; ++i1)
      pairs2.push_back({i0, i1});

  const size_t n_pairs1 = product({n_ao,n_ao});

  vector<const double*> q_ptrs(ntarget, nullptr);
  bool any_v = false;
  bool any_vnuc = false;
  for (size_t k = 0; k < ntarget; ++k) {
    if (!streamed) q_ptrs[k] = targets[k].o->block(0)->data();
    if (targets[k].v) any_v = true;
    else any_vnuc = true;
  }

  vector<double> grad_threads(static_cast<size_t>(nth) * g_stride, 0.0);
  vector<double> work(static_cast<size_t>(nth) * worker_stride);
  vector<double> grad_slabs(static_cast<size_t>(nth) * grad_slab_stride);
  vector<size_t> evaluations(nth);
  vector<atomic<uint64_t>> seen(audit_words);
  for (auto& word : seen) word.store(0, memory_order_relaxed);
  scratch.materialized();
  xms_memory::event("GradInt", "density_panel", "allocated", {size_t(nth),worker_stride});
  int actual_workers = 1;

  bool same_coeff = streamed && !factors.empty();
  for (size_t k = 1; same_coeff && k < ntarget; ++k) {
    if (factors[k].coeff != factors[0].coeff || factors[k].nocc != factors[0].nocc)
      same_coeff = false;
  }
  const size_t coeff_pack_len = (use_super_tile && same_coeff) ? product({plan.ao_width, factors[0].nocc}) : 0;

  ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
  #pragma omp parallel num_threads(nth)
#endif
  {
    GradMKLGuard mkl_guard(true);
#ifdef _OPENMP
    const int tid = omp_get_thread_num();
    if (!tid) actual_workers = omp_get_num_threads();
#else
    const int tid = 0;
#endif
    double* grad_loc = grad_threads.data() + static_cast<size_t>(tid) * g_stride;
    size_t evaluated = 0;
    // Thread-local dummy shells eliminate cross-core atomic refcount bouncing on shell_[0]/shell_[1].
    shared_ptr<const Shell> dummy_sph = make_shared<const Shell>(true);
    shared_ptr<const Shell> dummy_cart = make_shared<const Shell>(false);
    double* db_buf = work.data() + size_t(tid)*worker_stride;
    double* grad_slab = cache_grad_slab ? (grad_slabs.data() + size_t(tid)*grad_slab_stride) : nullptr;
    vector<double> c_r_buf(coeff_pack_len), c_s_buf(coeff_pack_len);
    struct CachedShellGrad { array<int, 3> atoms; int n_active; int n2; size_t dq; size_t slab_off; };
    vector<CachedShellGrad> cached_shells;

    // 1. 3-index 2-electron DF derivative integrals (exact GradTask3 math, evaluated ONCE across all K targets)
    if (use_super_tile) {
      const size_t n_aux_tiles = aux_tiles.size();
      const size_t n_tasks = ao_pairs.size() * n_aux_tiles;
      const int super_chunk = max(1, min(chunk, static_cast<int>(max<size_t>(1, n_tasks / (size_t(nth) * 8)))));
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, super_chunk) nowait
#endif
      for (size_t tidx = 0; tidx < n_tasks; ++tidx) {
        if (exc.has_exception()) continue;
        exc.run([&]() {
          const PairIdx& tr = ao_pairs[tidx / n_aux_tiles];
          const AuxTile& at = aux_tiles[tidx % n_aux_tiles];
          const ShellRef& s0 = ao_shells[tr.i0];
          const ShellRef& s1 = ao_shells[tr.i1];
          const int n0 = s0.sh->nbasis();
          const int n1 = s1.sh->nbasis();
          const size_t q_span = size_t(at.q_span);
          const size_t n10 = size_t(n1) * size_t(n0);
          const size_t tile_block = q_span * n10;

          const double* cr_ptr = nullptr;
          const double* cs_ptr = nullptr;
          if (same_coeff) {
            const double* cp = factors[0].coeff;
            const size_t nocc0 = factors[0].nocc;
            for (size_t io = 0; io < nocc0; ++io)
              copy_n(cp + s1.offset + nbas * io, n1, c_r_buf.data() + size_t(n1) * io);
            cr_ptr = c_r_buf.data();
            if (tr.i0 != tr.i1) {
              for (size_t io = 0; io < nocc0; ++io)
                copy_n(cp + s0.offset + nbas * io, n0, c_s_buf.data() + size_t(n0) * io);
              cs_ptr = c_s_buf.data();
            }
          }

          const double scale = 0.5 * (s1.sh == s0.sh ? 1.0 : 2.0);
          const size_t pair_id = tr.i0 * n_ao - triangular(tr.i0) + tr.i1;

          if (!cache_grad_slab) {
            double* rev_buf = db_buf + ntarget * tile_block;
            for (size_t k = 0; k < ntarget; ++k) {
              double* dst = db_buf + k * tile_block;
              factors[k].form(naux, nbas, size_t(at.q0), at.q_span,
                              size_t(s1.offset), n1, size_t(s0.offset), n0,
                              dst, rev_buf, cr_ptr, cs_ptr);
            }

            for (size_t a = at.a0; a < at.a1; ++a) {
              const ShellRef& s2 = aux_shells[a];
              const shared_ptr<const Shell>& b3 = s2.spherical ? dummy_sph : dummy_cart;
              const array<shared_ptr<const Shell>, 4> shell = {{b3, s2.sh, s1.sh, s0.sh}};

#ifdef LIBINT_INTERFACE
              GLibint gradbatch(shell);
#else
              GradBatch gradbatch(shell, 0.0);
#endif
              gradbatch.compute();
              ++evaluated;
              if (audit_words) {
                const size_t id = pair_id * n_aux + a;
                const uint64_t bit = uint64_t(1) << (id % 64);
                if (id >= n_triples || (seen[id / 64].fetch_or(bit, memory_order_relaxed) & bit))
                  throw Refused("GradInt repeated or invalid shell triple");
              }

              const int n2 = s2.sh->nbasis();
              const size_t sblock = size_t(n2) * n10;
              const size_t dq = size_t(s2.offset - at.q0);
              array<int, 4> jatom = {{-1, s2.atom, s1.atom, s0.atom}};
              if (gradbatch.swap0123()) { swap(jatom[0], jatom[2]); swap(jatom[1], jatom[3]); }
              if (gradbatch.swap01()) swap(jatom[0], jatom[1]);
              if (gradbatch.swap23()) swap(jatom[2], jatom[3]);

              const bool direct_slice = (q_span == size_t(n2));
              for (size_t k = 0; k < ntarget; ++k) {
                const double* d_tile = db_buf + k * tile_block;
                const double* density = d_tile;
                if (!direct_slice) {
                  for (size_t rs = 0; rs < n10; ++rs)
                    copy_n(d_tile + dq + q_span * rs, n2, rev_buf + size_t(n2) * rs);
                  density = rev_buf;
                }
                for (int iatom = 0; iatom < 4; ++iatom) {
                  if (jatom[iatom] < 0) continue;
                  double* gdst = grad_loc + (k * size_t(natom) + size_t(jatom[iatom])) * 3;
                  for (int icart = 0; icart < 3; ++icart) {
                    const double* ppt = gradbatch.data(icart + iatom * 3);
                    gdst[icart] += scale * blas::dot_product(ppt, sblock, density);
                  }
                }
              }
            }
          } else {
            // tile < ntarget: evaluate each GradBatch ONCE across the AuxTile into L2-resident grad_slab,
            // then stream target tiles [first, end) with vectorized q_span DGEMMs.
            cached_shells.clear();
            size_t slab_pos = 0;
            for (size_t a = at.a0; a < at.a1; ++a) {
              const ShellRef& s2 = aux_shells[a];
              const shared_ptr<const Shell>& b3 = s2.spherical ? dummy_sph : dummy_cart;
              const array<shared_ptr<const Shell>, 4> shell = {{b3, s2.sh, s1.sh, s0.sh}};

#ifdef LIBINT_INTERFACE
              GLibint gradbatch(shell);
#else
              GradBatch gradbatch(shell, 0.0);
#endif
              gradbatch.compute();
              ++evaluated;
              if (audit_words) {
                const size_t id = pair_id * n_aux + a;
                const uint64_t bit = uint64_t(1) << (id % 64);
                if (id >= n_triples || (seen[id / 64].fetch_or(bit, memory_order_relaxed) & bit))
                  throw Refused("GradInt repeated or invalid shell triple");
              }

              CachedShellGrad cs;
              cs.atoms = {{-1, -1, -1}};
              cs.n_active = 0;
              cs.n2 = s2.sh->nbasis();
              cs.dq = size_t(s2.offset - at.q0);
              cs.slab_off = slab_pos;
              const size_t sblock = size_t(cs.n2) * n10;
              array<int, 4> jatom = {{-1, s2.atom, s1.atom, s0.atom}};
              if (gradbatch.swap0123()) { swap(jatom[0], jatom[2]); swap(jatom[1], jatom[3]); }
              if (gradbatch.swap01()) swap(jatom[0], jatom[1]);
              if (gradbatch.swap23()) swap(jatom[2], jatom[3]);

              for (int iatom = 0; iatom < 4; ++iatom) {
                if (jatom[iatom] < 0) continue;
                cs.atoms[cs.n_active++] = jatom[iatom];
                for (int icart = 0; icart < 3; ++icart) {
                  copy_n(gradbatch.data(icart + iatom * 3), sblock, grad_slab + slab_pos);
                  slab_pos += sblock;
                }
              }
              cached_shells.push_back(cs);
            }

            double* rev_buf = db_buf + tile * tile_block;
            for (size_t first = 0; first < ntarget; first += tile) {
              const size_t end = min(ntarget, first + tile);
              for (size_t k = first; k < end; ++k) {
                double* dst = db_buf + (k - first) * tile_block;
                factors[k].form(naux, nbas, size_t(at.q0), at.q_span,
                                size_t(s1.offset), n1, size_t(s0.offset), n0,
                                dst, rev_buf, cr_ptr, cs_ptr);
              }
              for (const auto& cs : cached_shells) {
                const size_t sblock = size_t(cs.n2) * n10;
                const bool direct_slice = (q_span == size_t(cs.n2));
                for (size_t k = first; k < end; ++k) {
                  const double* d_tile = db_buf + (k - first) * tile_block;
                  const double* density = d_tile;
                  if (!direct_slice) {
                    for (size_t rs = 0; rs < n10; ++rs)
                      copy_n(d_tile + cs.dq + q_span * rs, cs.n2, rev_buf + size_t(cs.n2) * rs);
                    density = rev_buf;
                  }
                  for (int ia = 0; ia < cs.n_active; ++ia) {
                    double* gdst = grad_loc + (k * size_t(natom) + size_t(cs.atoms[ia])) * 3;
                    const double* pbase = grad_slab + cs.slab_off + size_t(ia * 3) * sblock;
                    for (int icart = 0; icart < 3; ++icart)
                      gdst[icart] += scale * blas::dot_product(pbase + size_t(icart) * sblock, sblock, density);
                  }
                }
              }
            }
          }
        });
      }
    } else {
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, chunk) nowait
#endif
      for (size_t idx = 0; idx < n_triples; ++idx) {
        if (exc.has_exception()) continue;
        exc.run([&]() {
          const PairIdx& tr = ao_pairs[idx / n_aux];
          const ShellRef& s0 = ao_shells[tr.i0];
          const ShellRef& s1 = ao_shells[tr.i1];
          const ShellRef& s2 = aux_shells[idx % n_aux];
          const shared_ptr<const Shell>& b3 = s2.spherical ? dummy_sph : dummy_cart;
          const array<shared_ptr<const Shell>, 4> shell = {{b3, s2.sh, s1.sh, s0.sh}};

#ifdef LIBINT_INTERFACE
          GLibint gradbatch(shell);
#else
          GradBatch gradbatch(shell, 0.0);
#endif
          gradbatch.compute();
          ++evaluated;
          if (audit_words) {
            // Recompute canonical tuple IDs from the actual shell indices.
            const size_t pair_id = tr.i0*n_ao - triangular(tr.i0) + tr.i1;
            const size_t id = pair_id*n_aux + size_t(&s2 - aux_shells.data());
            const uint64_t bit = uint64_t(1) << (id % 64);
            if (id >= n_triples || (seen[id / 64].fetch_or(bit, memory_order_relaxed) & bit))
              throw Refused("GradInt repeated or invalid shell triple");
          }

          const int n2 = s2.sh->nbasis();
          const int n1 = s1.sh->nbasis();
          const int n0 = s0.sh->nbasis();
          const size_t sblock = static_cast<size_t>(n2) * static_cast<size_t>(n1) * static_cast<size_t>(n0);

          array<int, 4> jatom = {{-1, s2.atom, s1.atom, s0.atom}};
          if (gradbatch.swap0123()) { swap(jatom[0], jatom[2]); swap(jatom[1], jatom[3]); }
          if (gradbatch.swap01()) swap(jatom[0], jatom[1]);
          if (gradbatch.swap23()) swap(jatom[2], jatom[3]);

          const double scale = 0.5 * (s1.sh == s0.sh ? 1.0 : 2.0);
          for (size_t first = 0; first < ntarget; first += tile) {
            const size_t end = min(ntarget,first + tile);
            for (size_t k = first; k < end; ++k) {
              double* dst = db_buf + (k-first)*sblock;
              if (streamed) {
                factors[k].form(naux,nbas,s2.offset,n2,s1.offset,n1,s0.offset,n0,
                                dst,db_buf + tile*sblock);
              } else {
                const double* qptr = q_ptrs[k] + s2.offset;
                for (int j0 = 0; j0 < n0; ++j0) {
                  const size_t col0 = size_t(s0.offset) + j0;
                  for (int j1 = 0; j1 < n1; ++j1) {
                    const size_t col1 = size_t(s1.offset) + j1;
                    const double* p1 = qptr + naux * (col1 + nbas * col0);
                    const double* p2 = qptr + naux * (col0 + nbas * col1);
                    for (int a = 0; a < n2; ++a) *dst++ = p1[a] + p2[a];
                  }
                }
              }
            }
            for (size_t k = first; k < end; ++k) {
              const double* density = db_buf + (k-first)*sblock;
              for (int iatom = 0; iatom < 4; ++iatom) {
                if (jatom[iatom] < 0) continue;
                double* gdst = grad_loc + (k * size_t(natom) + size_t(jatom[iatom])) * 3;
                for (int icart = 0; icart < 3; ++icart) {
                  const double* ppt = gradbatch.data(icart + iatom * 3);
                  gdst[icart] += scale * blas::dot_product(ppt,sblock,density);
                }
              }
            }
          }
        });
      }
    }

    evaluations[tid] = evaluated;
    // 2. 2-index 2-electron metric derivative integrals (exact GradTask2 math, evaluated ONCE across all K targets)
    const size_t n_pairs2 = pairs2.size();
#ifdef _OPENMP
    #pragma omp for schedule(dynamic, 16) nowait
#endif
    for (size_t idx = 0; idx < n_pairs2; ++idx) {
      if (exc.has_exception()) continue;
      exc.run([&]() {
        const PairIdx& pr = pairs2[idx];
        const ShellRef& s0 = aux_shells[pr.i0];
        const ShellRef& s1 = aux_shells[pr.i1];
        const shared_ptr<const Shell>& b3 = s0.spherical ? dummy_sph : dummy_cart;
        const array<shared_ptr<const Shell>, 4> shell = {{s1.sh, b3, s0.sh, b3}};

#ifdef LIBINT_INTERFACE
        GLibint gradbatch(shell);
#else
        GradBatch gradbatch(shell, 0.0);
#endif
        gradbatch.compute();

        int jatom[4] = {s1.atom, -1, s0.atom, -1};
        if (gradbatch.swap0123()) { swap(jatom[0], jatom[2]); swap(jatom[1], jatom[3]); }
        if (gradbatch.swap01()) swap(jatom[0], jatom[1]);
        if (gradbatch.swap23()) swap(jatom[2], jatom[3]);

        const int n0 = s0.sh->nbasis();
        const int n1 = s1.sh->nbasis();
        const double scale = 0.25 * (s1.sh == s0.sh ? 1.0 : 2.0);
        for (size_t k = 0; k < ntarget; ++k) {
          const Matrix& den2 = *targets[k].o2;
          for (int iatom = 0; iatom < 4; ++iatom) {
            if (jatom[iatom] < 0) continue;
            double* gdst = grad_loc + (k * static_cast<size_t>(natom) + static_cast<size_t>(jatom[iatom])) * 3;
            for (int icart = 0; icart < 3; ++icart) {
              const double* ppt = gradbatch.data(icart + iatom * 3);
              double sum = 0.0;
              for (int j0 = s0.offset; j0 < s0.offset + n0; ++j0) {
                for (int j1 = s1.offset; j1 < s1.offset + n1; ++j1, ++ppt) {
                  sum += (*ppt) * (den2.element(j1, j0) + den2.element(j0, j1));
                }
              }
              gdst[icart] -= scale * sum;
            }
          }
        }
      });
    }

    // 3. 1-electron derivative integrals (exact GradTask1 + GradTask1s math, evaluated ONCE across all K targets)
#ifdef _OPENMP
    #pragma omp for schedule(dynamic, 16)
#endif
    for (size_t idx = 0; idx < n_pairs1; ++idx) {
      if (exc.has_exception()) continue;
      exc.run([&]() {
        const ShellRef& s0 = ao_shells[idx / n_ao];
        const ShellRef& s1 = ao_shells[idx % n_ao];
        const int n1 = s1.sh->nbasis();
        const int n0 = s0.sh->nbasis();
        const array<shared_ptr<const Shell>, 2> shell = {{s1.sh, s0.sh}};

        vector<shared_ptr<const Matrix>> cd(ntarget), cw(ntarget), cv(ntarget);
        for (size_t k = 0; k < ntarget; ++k) {
          cd[k] = targets[k].d->get_submatrix(s1.offset, s0.offset, n1, n0);
          cw[k] = targets[k].w->get_submatrix(s1.offset, s0.offset, n1, n0);
          if (targets[k].v)
            cv[k] = targets[k].v->get_submatrix(s1.offset, s0.offset, n1, n0);
        }

        auto acc_grad = [&](const size_t k, const shared_ptr<const GradFile>& gf, const double sgn) {
          double* gbase = grad_loc + k * static_cast<size_t>(natom) * 3;
          for (int ia = 0; ia < natom; ++ia) {
            gbase[ia * 3 + 0] += sgn * gf->element(0, ia);
            gbase[ia * 3 + 1] += sgn * gf->element(1, ia);
            gbase[ia * 3 + 2] += sgn * gf->element(2, ia);
          }
        };

        // Scope each integral batch strictly so LIFO StackMem releases cleanly before the next batch.
        {
          GNAIBatch nai(shell, geom_, tie(s1.atom, s0.atom));
          nai.compute();
          for (size_t k = 0; k < ntarget; ++k)
            acc_grad(k, nai.compute_gradient(cd[k], -1, -1, natom), 1.0);
        }
        {
          GKineticBatch kin(shell);
          kin.compute();
          for (size_t k = 0; k < ntarget; ++k)
            acc_grad(k, kin.compute_gradient(cd[k], s0.atom, s1.atom, natom), 1.0);
        }
        {
          GOverlapBatch ovl(shell);
          ovl.compute();
          for (size_t k = 0; k < ntarget; ++k)
            acc_grad(k, ovl.compute_gradient(cw[k], s0.atom, s1.atom, natom), -1.0);
        }
        if (any_v) {
          GDerivOverBatch dovl(shell);
          dovl.compute();
          for (size_t k = 0; k < ntarget; ++k) {
            if (!cv[k]) continue;
            acc_grad(k, dovl.compute_gradient(cv[k], s0.atom, s1.atom, natom), 1.0);
          }
        }
      });
    }
  }
  exc.rethrow_if_any();
  const size_t evaluated = accumulate(evaluations.begin(), evaluations.end(), size_t(0));
  if (evaluated != n_triples) throw Refused("GradInt missing shell triples");
  if (xms_memory::enabled())
    xms_memory::derivatives(ntarget, actual_workers, n_triples, evaluated);

  shared_ptr<const Matrix> vnuc = any_vnuc ? geom_->compute_grad_vnuc() : nullptr;
  outs.reserve(ntarget);
  for (size_t k = 0; k < ntarget; ++k) {
    auto g = make_shared<GradFile>(natom);
    for (int t = 0; t < nth; ++t) {
      const double* gsrc = grad_threads.data() + static_cast<size_t>(t) * g_stride + k * static_cast<size_t>(natom) * 3;
      for (int ia = 0; ia < natom; ++ia) {
        g->element(0, ia) += gsrc[ia * 3 + 0];
        g->element(1, ia) += gsrc[ia * 3 + 1];
        g->element(2, ia) += gsrc[ia * 3 + 2];
      }
    }
    if (!targets[k].v && vnuc)
      *g += *vnuc;
    g->allreduce();
    outs.push_back(std::move(g));
  }
  if (opt.configured || xms_memory::enabled()) {
    const auto elapsed = chrono::duration<double>(chrono::steady_clock::now() - start).count();
    uint64_t area = 0;
    for (const auto& pair : ao_pairs)
      area = sum({area,product({size_t(ao_shells[pair.i0].sh->nbasis()),size_t(ao_shells[pair.i1].sh->nbasis())})});
    const uint64_t regenerated = streamed ? fp64({2,ntarget,naux,area}) : 0;
    const char* schedule = !streamed ? "resident" :
        (ntarget < plan.requests ? "response_group_outer" : "integral_outer");
    cerr << "XMS_GRADINT {\"kind\":\"pass\",\"schedule\":\"" << schedule
         << "\",\"storage\":\"" << (streamed ? "streamed" : "resident")
         << "\",\"shell_schedule\":\"" << (weighted ? "weighted" : "dynamic")
         << "\",\"shell_chunk\":" << chunk << ",\"first_target\":" << first_target
         << ",\"targets\":" << ntarget << ",\"target_tile\":" << tile
         << ",\"workers\":" << actual_workers << ",\"aux_width\":" << plan.aux_width
         << ",\"aux_shell_exceeds_cap\":" << int(plan.aux_width > opt.aux_tile)
         << ",\"ao_width\":" << plan.ao_width << ",\"triples\":" << n_triples
         << ",\"evaluated\":" << evaluated << ",\"skipped\":0,\"tuple_audit\":" << int(opt.audit_triples)
         << ",\"response_bytes\":" << product({ntarget,plan.response_bytes})
         << ",\"density_bytes\":" << density_bytes << ",\"scratch_bytes\":" << scratch_bytes
         << ",\"planned_peak_bytes\":" << plan.peak_bytes << ",\"regenerated_bytes\":" << regenerated
         << ",\"external_read_bytes\":0,\"external_write_bytes\":0,\"wall_seconds\":" << elapsed << "}" << endl;
  }
  return outs;
}

shared_ptr<GradFile> GradEval_base::contract_gradient(const shared_ptr<const Matrix> d, const shared_ptr<const Matrix> w,
                                                      const shared_ptr<const DFDist> o, const shared_ptr<const Matrix> o2,
                                                      const shared_ptr<const Matrix> v, const bool numerical,
                                                      const shared_ptr<const Geometry> g2, const shared_ptr<const DFDist> g2o, const shared_ptr<const Matrix> g2o2) {
  if (!numerical && mpi__->size() == 1 && !geom_->hcoreinfo()->dkh() && !geom_->has_finite_nucleus()
      && !g2 && !g2o && !g2o2 && d && w && o && o2 && o->block().size() == 1) {
    const auto& blk = o->block(0);
    if (blk->asize() == geom_->naux() && blk->astart() == 0 &&
        blk->b1size() == geom_->nbasis() && blk->b1start() == 0 &&
        blk->b2size() == geom_->nbasis() && blk->b2start() == 0 &&
        d->ndim() == geom_->nbasis() && d->mdim() == geom_->nbasis() &&
        w->ndim() == geom_->nbasis() && w->mdim() == geom_->nbasis() &&
        o2->ndim() == geom_->naux() && o2->mdim() == geom_->naux() &&
        (!v || (v->ndim() == geom_->nbasis() && v->mdim() == geom_->nbasis()))) {
      vector<GradContractTarget> single = {{d, w, o, o2, v}};
      grad_ = contract_gradient_batch(single)[0];
      return grad_;
    }
  }

  grad_->zero();

  if (!numerical) {
    vector<shared_ptr<GradTask>> task  = contract_grad2e(o);

    vector<shared_ptr<GradTask>> task2;
    if (geom_->hcoreinfo()->dkh()) {
      auto dkh = make_shared<DKHgrad>(geom_);
      task2 = contract_graddkh1e(dkh->compute(d, w));
    } else {
      task2 = contract_grad1e<GradTask1>(d, w);
    }

    vector<shared_ptr<GradTask>> task3 = contract_grad2e_2index(o2);
    task.insert(task.end(), task2.begin(), task2.end());
    task.insert(task.end(), task3.begin(), task3.end());
    if (v) {
      vector<shared_ptr<GradTask>> task4 = contract_grad1e<GradTask1s>(v, v);
      task.insert(task.end(), task4.begin(), task4.end());
    }

    if (g2 && g2o) {
      vector<shared_ptr<GradTask>> task0 = contract_grad2e(g2o, g2);
      task.insert(task.end(), task0.begin(), task0.end());
    }
    if (g2 && g2o2) {
      vector<shared_ptr<GradTask>> task0 = contract_grad2e_2index(g2o2, g2);
      task.insert(task.end(), task0.begin(), task0.end());
    }

    TaskQueue<shared_ptr<GradTask>> tq(move(task));
    tq.compute();
  } else {
    vector<shared_ptr<GradTask>> task = contract_grad1e<GradTask1s>(v, v);

    TaskQueue<shared_ptr<GradTask>> tq(move(task));
    tq.compute();
  }

  if (!v)
    *grad_ += *geom_->compute_grad_vnuc();

  grad_->allreduce();

  return grad_;
}


template<typename TaskType>
vector<shared_ptr<GradTask>> GradEval_base::contract_grad1e(const shared_ptr<const Matrix> d, const shared_ptr<const Matrix> w) {
  return contract_grad1e<TaskType>(d, d, w);
}


template<typename TaskType>
vector<shared_ptr<GradTask>> GradEval_base::contract_grad1e(const shared_ptr<const Matrix> nmat, const shared_ptr<const Matrix> kmat, const shared_ptr<const Matrix> omat) {
  vector<shared_ptr<GradTask>> out;
  const size_t nshell  = std::accumulate(geom_->atoms().begin(), geom_->atoms().end(), 0,
                                          [](const int& i, const shared_ptr<const Atom>& o) { return i+o->shells().size(); });
  out.reserve(nshell*nshell);

  // TODO perhaps we could reduce operation by a factor of 2
  int cnt = 0;
  int iatom0 = 0;
  auto oa0 = geom_->offsets().begin();
  for (auto a0 = geom_->atoms().begin(); a0 != geom_->atoms().end(); ++a0, ++oa0, ++iatom0) {
    int iatom1 = 0;
    auto oa1 = geom_->offsets().begin();
    for (auto a1 = geom_->atoms().begin(); a1 != geom_->atoms().end(); ++a1, ++oa1, ++iatom1) {

      auto o0 = oa0->begin();
      for (auto b0 = (*a0)->shells().begin(); b0 != (*a0)->shells().end(); ++b0, ++o0) {
        auto o1 = oa1->begin();
        for (auto b1 = (*a1)->shells().begin(); b1 != (*a1)->shells().end(); ++b1, ++o1) {

          // static distribution since this is cheap
          if (cnt++ % mpi__->size() != mpi__->rank()) continue;

          array<shared_ptr<const Shell>,2> input = {{*b1, *b0}};
          vector<int> atom = {iatom0, iatom1};
          vector<int> offset_ = {*o0, *o1};

          out.push_back(make_shared<TaskType>(input, atom, offset_, nmat, kmat, omat, this));
        }
      }
    }
  }

  // if finite nucleus are used, we need to insert additional tasks that are omitted from the 1e part
  if (geom_->has_finite_nucleus()) {
    vector<shared_ptr<GradTask>> task0 = contract_grad1e_fnai(nmat);
    out.insert(out.end(), task0.begin(), task0.end());
  }

  return out;
}


vector<shared_ptr<GradTask>> GradEval_base::contract_graddkh1e(array<shared_ptr<const Matrix>, 4> den) {
  auto geom = make_shared<Molecule>(*geom_);
  geom = geom->uncontract();
  vector<shared_ptr<GradTask>> out;
  const size_t nshell  = std::accumulate(geom->atoms().begin(), geom->atoms().end(), 0,
                                          [](const int& i, const shared_ptr<const Atom>& o) { return i+o->shells().size(); });
  out.reserve(nshell*nshell);

  // TODO perhaps we could reduce operation by a factor of 2
  int cnt = 0;
  int iatom0 = 0;
  auto oa0 = geom->offsets().begin();
  for (auto a0 = geom->atoms().begin(); a0 != geom->atoms().end(); ++a0, ++oa0, ++iatom0) {
    int iatom1 = 0;
    auto oa1 = geom->offsets().begin();
    for (auto a1 = geom->atoms().begin(); a1 != geom->atoms().end(); ++a1, ++oa1, ++iatom1) {

      auto o0 = oa0->begin();
      for (auto b0 = (*a0)->shells().begin(); b0 != (*a0)->shells().end(); ++b0, ++o0) {
        auto o1 = oa1->begin();
        for (auto b1 = (*a1)->shells().begin(); b1 != (*a1)->shells().end(); ++b1, ++o1) {

          // static distribution since this is cheap
          if (cnt++ % mpi__->size() != mpi__->rank()) continue;

          array<shared_ptr<const Shell>,2> input = {{*b1, *b0}};
          vector<int> atom = {iatom0, iatom1};
          vector<int> offset_ = {*o0, *o1};

          out.push_back(make_shared<GradTask1d>(input, atom, offset_, den, this));
        }
      }
    }
  }

  return out;
}


// TODO make a generic code to merge with grad1e (variadic templete? vector?)
vector<shared_ptr<GradTask>> GradEval_base::contract_gradsmall1e(array<shared_ptr<const Matrix>,6> rmat) {
  vector<shared_ptr<GradTask>> out;
  const size_t nshell  = std::accumulate(geom_->atoms().begin(), geom_->atoms().end(), 0,
                                          [](const int& i, const shared_ptr<const Atom>& o) { return i+o->shells().size(); });
  out.reserve(nshell*nshell);

  // TODO perhaps we could reduce operation by a factor of 2
  int cnt = 0;
  int iatom0 = 0;
  auto oa0 = geom_->offsets().begin();
  for (auto a0 = geom_->atoms().begin(); a0 != geom_->atoms().end(); ++a0, ++oa0, ++iatom0) {
    int iatom1 = 0;
    auto oa1 = geom_->offsets().begin();
    for (auto a1 = geom_->atoms().begin(); a1 != geom_->atoms().end(); ++a1, ++oa1, ++iatom1) {

      auto o0 = oa0->begin();
      for (auto b0 = (*a0)->shells().begin(); b0 != (*a0)->shells().end(); ++b0, ++o0) {
        auto o1 = oa1->begin();
        for (auto b1 = (*a1)->shells().begin(); b1 != (*a1)->shells().end(); ++b1, ++o1) {

          // static distribution since this is cheap
          if (cnt++ % mpi__->size() != mpi__->rank()) continue;

          array<shared_ptr<const Shell>,2> input = {{*b1, *b0}};
          vector<int> atom = {iatom0, iatom1};
          vector<int> offset_ = {*o0, *o1};

          out.push_back(make_shared<GradTask1r>(input, atom, offset_, rmat, this));
        }
      }
    }
  }
  return out;
}


vector<shared_ptr<GradTask>> GradEval_base::contract_grad2e(const array<shared_ptr<const DFDist>,6> o, const shared_ptr<const Geometry> geom) {
  shared_ptr<const Geometry> cgeom = geom ? geom : geom_;
  vector<shared_ptr<GradTask>> out;
  const size_t nshell  = std::accumulate(cgeom->atoms().begin(), cgeom->atoms().end(), 0,
                                          [](const int& i, const shared_ptr<const Atom>& o) { return i+o->shells().size(); });
  const size_t nshell2  = std::accumulate(cgeom->aux_atoms().begin(), cgeom->aux_atoms().end(), 0,
                                          [](const int& i, const shared_ptr<const Atom>& o) { return i+o->shells().size(); });

  out.reserve(nshell*nshell*nshell2);

  int iatom0 = 0;
  auto oa0 = cgeom->offsets().begin();
  for (auto a0 = cgeom->atoms().begin(); a0 != cgeom->atoms().end(); ++a0, ++oa0, ++iatom0) {
    int iatom1 = 0;
    auto oa1 = cgeom->offsets().begin();
    for (auto a1 = cgeom->atoms().begin(); a1 != cgeom->atoms().end(); ++a1, ++oa1, ++iatom1) {
      int iatom2 = 0;
      auto oa2 = cgeom->aux_offsets().begin();
      for (auto a2 = cgeom->aux_atoms().begin(); a2 != cgeom->aux_atoms().end(); ++a2, ++oa2, ++iatom2) {
        if ((*a2)->dummy()) continue;
        // dummy shell
        auto b3 = make_shared<const Shell>((*a2)->shells().front()->spherical());

        auto o0 = oa0->begin();
        for (auto b0 = (*a0)->shells().begin(); b0 != (*a0)->shells().end(); ++b0, ++o0) {
          auto o1 = oa1->begin();
          for (auto b1 = (*a1)->shells().begin(); b1 != (*a1)->shells().end(); ++b1, ++o1) {
            auto o2 = oa2->begin();
            for (auto b2 = (*a2)->shells().begin(); b2 != (*a2)->shells().end(); ++b2, ++o2) {
              tuple<size_t, size_t> info = o[0]->adist_now()->locate(*o2);
              if (get<0>(info) != mpi__->rank()) continue;

              array<shared_ptr<const Shell>,4> input = {{b3, *b2, *b1, *b0}};
              vector<int> atoms = {iatom0, iatom1, iatom2};
              vector<int> offs = {*o0, *o1, *o2};

              out.push_back(make_shared<GradTask3r>(input, atoms, offs, o, this));
            }
          }
        }

      }
    }
  }
  return out;
}


vector<shared_ptr<GradTask>> GradEval_base::contract_grad1e_fnai(const array<shared_ptr<const Matrix>,6> o, const shared_ptr<const Geometry> geom) {
  shared_ptr<const Geometry> cgeom = geom ? geom : geom_;
  vector<shared_ptr<GradTask>> out;
  const size_t nshell = std::accumulate(cgeom->atoms().begin(), cgeom->atoms().end(), 0, [](const int& i, const shared_ptr<const Atom>& o) { return i+o->shells().size(); });
  const size_t nfatom = std::accumulate(cgeom->atoms().begin(), cgeom->atoms().end(), 0, [](const int& i, const shared_ptr<const Atom>& o) { return i+(o->finite_nucleus() ? 1 : 0); });
  out.reserve(nshell*nshell*nfatom);

  // loop over atoms
  int iatomf = -1;
  int cnt = 0;
  for (auto& af : cgeom->atoms()) {
    ++iatomf;
    if (!af->finite_nucleus()) continue;
    // construct nuclear shell
    const double fac = - af->atom_charge()*pow(af->atom_exponent()/pi__, 1.5);
    auto b2 = make_shared<Shell>(af->spherical(), af->position(), 0, vector<double>{af->atom_exponent()}, vector<vector<double>>{{fac}}, vector<pair<int,int>>{make_pair(0,1)});

    // dummy shell
    auto b3 = make_shared<Shell>(af->spherical());

    int iatom0 = 0;
    auto oa0 = cgeom->offsets().begin();
    for (auto a0 = cgeom->atoms().begin(); a0 != cgeom->atoms().end(); ++a0, ++oa0, ++iatom0) {
      int iatom1 = 0;
      auto oa1 = cgeom->offsets().begin();
      for (auto a1 = cgeom->atoms().begin(); a1 != cgeom->atoms().end(); ++a1, ++oa1, ++iatom1) {
        auto o0 = oa0->begin();
        for (auto b0 = (*a0)->shells().begin(); b0 != (*a0)->shells().end(); ++b0, ++o0) {
          auto o1 = oa1->begin();
          for (auto b1 = (*a1)->shells().begin(); b1 != (*a1)->shells().end(); ++b1, ++o1) {

            // static distribution since this is cheap
            if (cnt++ % mpi__->size() != mpi__->rank()) continue;

            array<shared_ptr<const Shell>,4> input = {{b3, b2, *b1, *b0}};
            vector<int> atoms = {iatom0, iatom1, iatomf};
            vector<int> offs = {*o0, *o1, 0};

            out.push_back(make_shared<GradTask1rf>(input, atoms, offs, o, this));
          }

        }
      }
    }
  }
  return out;
}


vector<shared_ptr<GradTask>> GradEval_base::contract_grad2e(const shared_ptr<const DFDist> o, const shared_ptr<const Geometry> geom) {
  shared_ptr<const Geometry> cgeom = geom ? geom : geom_;
  vector<shared_ptr<GradTask>> out;
  const size_t nshell  = std::accumulate(cgeom->atoms().begin(), cgeom->atoms().end(), 0,
                                          [](const int& i, const shared_ptr<const Atom>& o) { return i+o->shells().size(); });
  const size_t nshell2  = std::accumulate(cgeom->aux_atoms().begin(), cgeom->aux_atoms().end(), 0,
                                          [](const int& i, const shared_ptr<const Atom>& o) { return i+o->shells().size(); });

  out.reserve(nshell*(nshell+1)*nshell2/2);

  // loop over atoms (using symmetry b0 <-> b1)
  int iatom0 = 0;
  auto oa0 = cgeom->offsets().begin();
  for (auto a0 = cgeom->atoms().begin(); a0 != cgeom->atoms().end(); ++a0, ++oa0, ++iatom0) {
    int iatom1 = iatom0;
    auto oa1 = oa0;
    for (auto a1 = a0; a1 != cgeom->atoms().end(); ++a1, ++oa1, ++iatom1) {
      int iatom2 = 0;
      auto oa2 = cgeom->aux_offsets().begin();
      for (auto a2 = cgeom->aux_atoms().begin(); a2 != cgeom->aux_atoms().end(); ++a2, ++oa2, ++iatom2) {
        if ((*a2)->dummy()) continue;
        // dummy shell
        auto b3 = make_shared<const Shell>((*a2)->shells().front()->spherical());

        auto o0 = oa0->begin();
        for (auto b0 = (*a0)->shells().begin(); b0 != (*a0)->shells().end(); ++b0, ++o0) {
          auto o1 = a0!=a1 ? oa1->begin() : o0;
          for (auto b1 = (a0!=a1 ? (*a1)->shells().begin() : b0); b1 != (*a1)->shells().end(); ++b1, ++o1) {
            auto o2 = oa2->begin();
            for (auto b2 = (*a2)->shells().begin(); b2 != (*a2)->shells().end(); ++b2, ++o2) {
              tuple<size_t, size_t> info = o->adist_now()->locate(*o2);
              if (get<0>(info) != mpi__->rank()) continue;

              array<shared_ptr<const Shell>,4> input = {{b3, *b2, *b1, *b0}};
              vector<int> atoms = {iatom0, iatom1, iatom2};
              vector<int> offs = {*o0, *o1, *o2};

              out.push_back(make_shared<GradTask3>(input, atoms, offs, o, this));
            }
          }
        }

      }
    }
  }
  return out;
}


vector<shared_ptr<GradTask>> GradEval_base::contract_grad2e_2index(const shared_ptr<const Matrix> den, const shared_ptr<const Geometry> geom) {
  shared_ptr<const Geometry> cgeom = geom ? geom : geom_;
  vector<shared_ptr<GradTask>> out;
  const size_t nshell2  = std::accumulate(cgeom->aux_atoms().begin(), cgeom->aux_atoms().end(), 0,
                                          [](const int& i, const shared_ptr<const Atom>& o) { return i+o->shells().size(); });
  out.reserve(nshell2*(nshell2+1)/2);

  // using symmetry (b0 <-> b1)
  int cnt = 0;
  int iatom0 = 0;
  auto oa0 = cgeom->aux_offsets().begin();
  for (auto a0 = cgeom->aux_atoms().begin(); a0 != cgeom->aux_atoms().end(); ++a0, ++oa0, ++iatom0) {
    int iatom1 = iatom0;
    auto oa1 = oa0;
    for (auto a1 = a0; a1 != cgeom->aux_atoms().end(); ++a1, ++oa1, ++iatom1) {
      if ((*a0)->dummy() || (*a1)->dummy()) continue;

      // dummy shell
      auto b3 = make_shared<const Shell>((*a0)->shells().front()->spherical());

      auto o0 = oa0->begin();
      for (auto b0 = (*a0)->shells().begin(); b0 != (*a0)->shells().end(); ++b0, ++o0) {
        auto o1 = a0!=a1 ? oa1->begin() : o0;
        for (auto b1 = (a0!=a1 ? (*a1)->shells().begin() : b0); b1 != (*a1)->shells().end(); ++b1, ++o1) {

          // static distribution since this is cheap
          if (cnt++ % mpi__->size() != mpi__->rank()) continue;

          array<shared_ptr<const Shell>,4> input = {{*b1, b3, *b0, b3}};
          vector<int> atoms = {iatom0, iatom1};
          vector<int> offs = {*o0, *o1};

          out.push_back(make_shared<GradTask2>(input, atoms, offs, den, this));
        }
      }
    }
  }
  return out;
}


vector<shared_ptr<GradTask>> GradEval_base::contract_grad1e_fnai(const shared_ptr<const Matrix> nmat) {
  vector<shared_ptr<GradTask>> out;
  const size_t nshell = std::accumulate(geom_->atoms().begin(), geom_->atoms().end(), 0, [](const int& i, const shared_ptr<const Atom>& o) { return i+o->shells().size(); });
  const size_t nfatom = std::accumulate(geom_->atoms().begin(), geom_->atoms().end(), 0, [](const int& i, const shared_ptr<const Atom>& o) { return i+(o->finite_nucleus() ? 1 : 0); });
  out.reserve(nshell*nshell*nfatom);

  int cnt = 0;

  // loop over finite nucleus
  int iatomf = -1;
  for (auto& af : geom_->atoms()) {
    ++iatomf;
    // skip if this atom is not finite nucleus
    if (!af->finite_nucleus()) continue;

    // construct nuclear shell
    const double fac = - af->atom_charge()*pow(af->atom_exponent()/pi__, 1.5);
    auto nshell = make_shared<Shell>(af->spherical(), af->position(), 0, vector<double>{af->atom_exponent()}, vector<vector<double>>{{fac}}, vector<pair<int,int>>{make_pair(0,1)});

    // construct dummy shell
    auto dummy = make_shared<const Shell>(af->spherical());

    int iatom0 = 0;
    auto oa0 = geom_->offsets().begin();
    for (auto a0 = geom_->atoms().begin(); a0 != geom_->atoms().end(); ++a0, ++oa0, ++iatom0) {
      int iatom1 = 0;
      auto oa1 = geom_->offsets().begin();
      for (auto a1 = geom_->atoms().begin(); a1 != geom_->atoms().end(); ++a1, ++oa1, ++iatom1) {

        auto o0 = oa0->begin();
        for (auto b0 = (*a0)->shells().begin(); b0 != (*a0)->shells().end(); ++b0, ++o0) {
          auto o1 = oa1->begin();
          for (auto b1 = (*a1)->shells().begin(); b1 != (*a1)->shells().end(); ++b1, ++o1) {

            // static distribution since this is cheap
            if (cnt++ % mpi__->size() != mpi__->rank()) continue;

            array<shared_ptr<const Shell>,4> input = {{dummy, nshell, *b1, *b0}};
            vector<int> atom = {iatom0, iatom1, iatomf};
            vector<int> offset_ = {*o0, *o1, 0};

            out.push_back(make_shared<GradTask1f>(input, atom, offset_, nmat, this));
          }
        }
      }
    }
  }
  return out;
}

// explicit instantiation of the template functions
template
std::vector<std::shared_ptr<GradTask>> GradEval_base::contract_grad1e<GradTask1>(const std::shared_ptr<const Matrix> d, const std::shared_ptr<const Matrix> w);
template
std::vector<std::shared_ptr<GradTask>> GradEval_base::contract_grad1e<GradTask1s>(const std::shared_ptr<const Matrix> d, const std::shared_ptr<const Matrix> w);
template
std::vector<std::shared_ptr<GradTask>> GradEval_base::contract_grad1e<GradTask1>(const std::shared_ptr<const Matrix> n, const std::shared_ptr<const Matrix> k,
                                                                                 const std::shared_ptr<const Matrix> o);
template
std::vector<std::shared_ptr<GradTask>> GradEval_base::contract_grad1e<GradTask1s>(const std::shared_ptr<const Matrix> n, const std::shared_ptr<const Matrix> k,
                                                                                  const std::shared_ptr<const Matrix> o);
