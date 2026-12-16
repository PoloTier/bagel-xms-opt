// Runtime kernels for SeQuant/DAG-optimized SMITH3 CASPT2 & MSCASPT2 queues.
#ifndef BAGEL_SMITH_CASPT2_SMITH_DAG_OPT_H
#define BAGEL_SMITH_CASPT2_SMITH_DAG_OPT_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef HAVE_MKL_H
#include "mkl_service.h"
#endif
#include <src/smith/caspt2/task_exec.h>
#include <src/smith/task.h>
#include <src/smith/tensor.h>
#include <src/util/parallel/resources.h>
#include <src/util/parallel/thread_budget.h>
#include <src/smith/smith_opt_config.h>

namespace bagel {
namespace SMITH {
namespace dagopt {

using Tensor = Tensor_<double>;

inline bool residual_dag_opt_enabled() {
  return smith_opt::active_config().residual_dag_opt;
}

inline bool deciq_dag_opt_enabled() {
  return smith_opt::active_config().deciq_dag_opt;
}

inline bool densityq_dag_opt_enabled() {
  return smith_opt::active_config().densityq_dag_opt;
}

// Cached verification that f1_ is strictly diagonal in closed-closed and virt-virt.
struct DiagFockCacheEntry {
  bool is_diagonal = false;
  double max_offdiag = 0.0;
  double max_offdiag_closed = 0.0;
  double max_offdiag_virt = 0.0;
  double offdiag_frobenius = 0.0;
  double max_diag = 0.0;
  double tol = 0.0;
  std::vector<double> eig;
};

inline std::shared_ptr<const DiagFockCacheEntry> inspect_diag_fock(
    const std::shared_ptr<const Tensor>& f1,
    const IndexRange& closed,
    const IndexRange& virt) {
  if (!f1 || mpi__->size() != 1) return nullptr;

  auto entry = std::make_shared<DiagFockCacheEntry>();
  size_t max_off = 0;
  for (const auto& i : closed)
    max_off = std::max(max_off, static_cast<size_t>(i.offset() + i.size()));
  for (const auto& i : virt)
    max_off = std::max(max_off, static_cast<size_t>(i.offset() + i.size()));
  entry->eig.assign(max_off, 0.0);

  const double* f1_base = f1->storage_window().local_data();
  double max_off_closed = 0.0;
  double max_off_virt = 0.0;
  double frob_sq = 0.0;
  double max_diag = 0.0;
  bool all_finite = true;
  auto check_space = [&](const IndexRange& rng, double& max_off_sp) {
    for (const auto& i1 : rng) {
      for (const auto& i0 : rng) {
        size_t rank, off, bsz;
        std::tie(rank, off, bsz) = f1->storage_window().locate(generate_hash_key(i0, i1));
        const double* blk = f1_base + off;
        const int n0 = i0.size(), n1 = i1.size();
        const bool same = (i0.offset() == i1.offset());
        for (int j1 = 0; j1 < n1; ++j1) {
          for (int j0 = 0; j0 < n0; ++j0) {
            const double val = blk[j0 + n0 * j1];
            if (!std::isfinite(val)) {
              all_finite = false;
              continue;
            }
            if (same && j0 == j1) {
              entry->eig[i0.offset() + j0] = val;
              const double av = std::abs(val);
              if (av > max_diag) max_diag = av;
            } else {
              const double av = std::abs(val);
              if (av > max_off_sp) max_off_sp = av;
              frob_sq += val * val;
            }
          }
        }
      }
    }
  };
  check_space(closed, max_off_closed);
  check_space(virt, max_off_virt);
  const double max_offdiag = std::max(max_off_closed, max_off_virt);
  // Canonical closed/virt Fock diagonalization in large diffuse basis sets (e.g. aug-cc-pVDZ
  // with cond(S) ~ 1e5-1e6) leaves O(1e-10 * max_diag) numerical off-diagonal rounding noise.
  // Scale default tolerance relative to max(1.0, max_diag) and verify Frobenius norm so
  // genuinely non-canonical Fock blocks still strictly fall back.
  const double base_scale = std::max(1.0, max_diag);
  const double frob_norm = std::sqrt(frob_sq);
  const double n_orb_scale = std::sqrt(static_cast<double>(std::max<int>(1, closed.size() + virt.size())));
  double tol = 1.0e-10 * base_scale;
  double frob_tol = 1.0e-8 * base_scale * n_orb_scale;
  if (smith_opt::active_config().diag_fock_tol > 0.0) {
    tol = smith_opt::active_config().diag_fock_tol;
    frob_tol = std::max(tol, tol * n_orb_scale * 100.0);
  }
  entry->max_offdiag_closed = max_off_closed;
  entry->max_offdiag_virt = max_off_virt;
  entry->max_offdiag = max_offdiag;
  entry->offdiag_frobenius = frob_norm;
  entry->max_diag = max_diag;
  entry->tol = tol;
  entry->is_diagonal = all_finite && (max_offdiag <= tol) && (frob_norm <= frob_tol);
  if (!entry->is_diagonal) {
    static std::once_flag warned;
    std::call_once(warned, [&]() {
      std::cerr << "DIAG_FOCK fallback: closed/virt f1_ non-diagonal (finite=" << all_finite
                << ", max_offdiag=" << max_offdiag
                << " [closed=" << max_off_closed << ", virt=" << max_off_virt << "]"
                << ", frob=" << entry->offdiag_frobenius
                << ", max_diag=" << max_diag << ", tol=" << tol << ")\n";
    });
  } else {
    if (smith_opt::active_config().diag_fock_debug) {
      static std::once_flag logged;
      std::call_once(logged, [&]() {
        std::cerr << "DIAG_FOCK pass: max_offdiag=" << max_offdiag
                  << " [closed=" << max_off_closed << ", virt=" << max_off_virt << "]"
                  << ", frob=" << entry->offdiag_frobenius
                  << ", max_diag=" << max_diag << ", tol=" << tol << "\n";
      });
    }
  }
  return entry;
}

// Replaces dense Out(o0,o1,o2,o3) += scale * sum_q f1(q, o_{DiagPos}) * In(in_idx)
// when f1 is diagonal in closed-closed / virt-virt.
// Template args P0..P3: perm_in_to_out, i.e. output axis k reads input axis P_k.
// R0..R3: IndexRange slot (0=closed, 1=active, 2=virt) of output axis 0..3.
template<int R0, int R1, int R2, int R3, int P0, int P1, int P2, int P3, int DiagPos>
class DiagonalFockScaleTask final : public Task {
  std::shared_ptr<Tensor> out_;
  std::shared_ptr<const Tensor> in_;
  std::shared_ptr<const DiagFockCacheEntry> fock_;
  std::array<std::shared_ptr<const IndexRange>, 3> ranges_;
  double scale_;

  void compute_() override {
    if (!out_->allocated()) out_->allocate();
    in_->init();

    struct Tile4 { Index o0, o1, o2, o3; };
    std::vector<Tile4> tiles;
    const auto& rg0 = *ranges_[R0];
    const auto& rg1 = *ranges_[R1];
    const auto& rg2 = *ranges_[R2];
    const auto& rg3 = *ranges_[R3];
    tiles.reserve(rg0.nblock() * rg1.nblock() * rg2.nblock() * rg3.nblock());
    for (const auto& o3 : rg3)
      for (const auto& o2 : rg2)
        for (const auto& o1 : rg1)
          for (const auto& o0 : rg0)
            if (out_->is_local(o0, o1, o2, o3))
              tiles.push_back(Tile4{o0, o1, o2, o3});

    const int nth = ::bagel::thread_budget::worker_threads();
    const double* eig = fock_->eig.data();
    const double sc = scale_;
    ::bagel::thread_budget::ParallelExceptionSlot exc;

#ifdef _OPENMP
    #pragma omp parallel num_threads(nth) proc_bind(close) if(tiles.size() >= 2 && nth > 1)
#endif
    {
      std::vector<double> ibuf, obuf;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t idx = 0; idx < tiles.size(); ++idx) {
        if (exc.has_exception()) continue;
        exc.run([&]() {
        const std::array<Index, 4> ob{{tiles[idx].o0, tiles[idx].o1, tiles[idx].o2, tiles[idx].o3}};
        std::array<Index, 4> ib;
        ib[P0] = ob[0];
        ib[P1] = ob[1];
        ib[P2] = ob[2];
        ib[P3] = ob[3];

        const size_t n0 = ob[0].size(), n1 = ob[1].size(), n2 = ob[2].size(), n3 = ob[3].size();
        const size_t sz = n0 * n1 * n2 * n3;
        if (ibuf.size() < sz) { ibuf.resize(sz); obuf.resize(sz); }

        const size_t ikey = generate_hash_key(ib[0], ib[1], ib[2], ib[3]);
        in_->storage_window().rma_get(ibuf.data(), ikey);

        // Input strides in column-major layout (ib[0] fastest)
        std::array<size_t, 4> istride;
        istride[0] = 1;
        istride[1] = ib[0].size();
        istride[2] = istride[1] * ib[1].size();
        istride[3] = istride[2] * ib[2].size();
        const size_t s0 = istride[P0];
        const size_t s1 = istride[P1];
        const size_t s2 = istride[P2];
        const size_t s3 = istride[P3];

        const int doff = ob[DiagPos].offset();
        size_t oall = 0;
        for (size_t j3 = 0; j3 < n3; ++j3) {
          const size_t b3 = j3 * s3;
          const double f3 = (DiagPos == 3) ? sc * eig[doff + j3] : sc;
          for (size_t j2 = 0; j2 < n2; ++j2) {
            const size_t b2 = b3 + j2 * s2;
            const double f2 = (DiagPos == 2) ? f3 * eig[doff + j2] : f3;
            for (size_t j1 = 0; j1 < n1; ++j1) {
              const size_t b1 = b2 + j1 * s1;
              const double f1v = (DiagPos == 1) ? f2 * eig[doff + j1] : f2;
              if (DiagPos == 0) {
                for (size_t j0 = 0; j0 < n0; ++j0, ++oall)
                  obuf[oall] = (f1v * eig[doff + j0]) * ibuf[b1 + j0 * s0];
              } else {
                for (size_t j0 = 0; j0 < n0; ++j0, ++oall)
                  obuf[oall] = f1v * ibuf[b1 + j0 * s0];
              }
            }
          }
        }

        const size_t okey = generate_hash_key(ob[0], ob[1], ob[2], ob[3]);
        size_t rank, off, bsz;
        std::tie(rank, off, bsz) = out_->storage_window().locate(okey);
        out_->storage_window().rma_add(obuf.data(), rank, off, bsz);
        });
      }
    }
    exc.rethrow_if_any();
  }

public:
  DiagonalFockScaleTask(std::shared_ptr<Tensor> out,
                        std::shared_ptr<const Tensor> in,
                        std::shared_ptr<const DiagFockCacheEntry> fock,
                        const std::array<std::shared_ptr<const IndexRange>, 3>& ranges,
                        double scale)
    : out_(std::move(out)), in_(std::move(in)), fock_(std::move(fock)),
      ranges_(ranges), scale_(scale) {}
};

// Replaces MSCASPT2_deciq Tasks 453-464 (32.16 GFLOP -> 0.28 GFLOP) when f1 is diagonal:
//   den0ci += sum_{c1,a2,c3,a4} (eig[c3] + eig[a4]) * (256*t2(c1,a2,c3,a4) + 64*t2(c1,a4,c3,a2)) * l2(c1,a2,c3,a4)
class DiagonalFockAibjTraceTask final : public Task {
  std::shared_ptr<Tensor> den0ci_;
  std::shared_ptr<const Tensor> t2_;
  std::shared_ptr<const Tensor> l2_;
  std::shared_ptr<const DiagFockCacheEntry> fock_;
  std::array<std::shared_ptr<const IndexRange>, 3> ranges_;

  void compute_() override {
    if (!den0ci_->allocated()) den0ci_->allocate();
    t2_->init();
    l2_->init();

    struct Tile4 { Index c1, a2, c3, a4; };
    std::vector<Tile4> tiles;
    const auto& rc = *ranges_[0];
    const auto& ra = *ranges_[2];
    tiles.reserve(rc.nblock() * ra.nblock() * rc.nblock() * ra.nblock());
    for (const auto& a4 : ra)
      for (const auto& c3 : rc)
        for (const auto& a2 : ra)
          for (const auto& c1 : rc)
            tiles.push_back(Tile4{c1, a2, c3, a4});

    const int nth = ::bagel::thread_budget::worker_threads();
    const double* eig = fock_->eig.data();
    double total = 0.0;
    ::bagel::thread_budget::ParallelExceptionSlot exc;

#ifdef _OPENMP
    #pragma omp parallel num_threads(nth) proc_bind(close) reduction(+:total) if(tiles.size() >= 2 && nth > 1)
#endif
    {
      std::vector<double> tdir, texch, ldir;
      double thread_total = 0.0;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t idx = 0; idx < tiles.size(); ++idx) {
        if (exc.has_exception()) continue;
        exc.run([&]() {
        const Index& c1 = tiles[idx].c1;
        const Index& a2 = tiles[idx].a2;
        const Index& c3 = tiles[idx].c3;
        const Index& a4 = tiles[idx].a4;
        const size_t n1 = c1.size(), n2 = a2.size(), n3 = c3.size(), n4 = a4.size();
        const size_t sz = n1 * n2 * n3 * n4;
        if (tdir.size() < sz) { tdir.resize(sz); texch.resize(sz); ldir.resize(sz); }

        t2_->storage_window().rma_get(tdir.data(), generate_hash_key(c1, a2, c3, a4));
        t2_->storage_window().rma_get(texch.data(), generate_hash_key(c1, a4, c3, a2));
        l2_->storage_window().rma_get(ldir.data(), generate_hash_key(c1, a2, c3, a4));

        // texch has layout (c1, a4, c3, a2): element (j1, j4, j3, j2) at j1 + n1*(j4 + n4*(j3 + n3*j2))
        double loc = 0.0;
        const int o3 = c3.offset(), o4 = a4.offset();
        size_t iall = 0;
        for (size_t j4 = 0; j4 < n4; ++j4) {
          const double e4 = eig[o4 + j4];
          for (size_t j3 = 0; j3 < n3; ++j3) {
            const double w = eig[o3 + j3] + e4;
            const size_t ebase = n1 * (j4 + n4 * j3);
            const size_t estep = n1 * n4 * n3;
            for (size_t j2 = 0; j2 < n2; ++j2) {
              const size_t eo = ebase + j2 * estep;
              double s = 0.0;
              for (size_t j1 = 0; j1 < n1; ++j1, ++iall)
                s += (256.0 * tdir[iall] + 64.0 * texch[eo + j1]) * ldir[iall];
              loc += w * s;
            }
          }
        }
        thread_total += loc;
        });
      }
      total += thread_total;
    }
    exc.rethrow_if_any();

    std::unique_ptr<double[]> odata(new double[1]);
    odata[0] = total;
    den0ci_->add_block(odata);
  }

public:
  DiagonalFockAibjTraceTask(std::shared_ptr<Tensor> den0ci,
                            std::shared_ptr<const Tensor> t2,
                            std::shared_ptr<const Tensor> l2,
                            std::shared_ptr<const DiagFockCacheEntry> fock,
                            const std::array<std::shared_ptr<const IndexRange>, 3>& ranges)
    : den0ci_(std::move(den0ci)), t2_(std::move(t2)), l2_(std::move(l2)),
      fock_(std::move(fock)), ranges_(ranges) {}
};

// Fast scaled copy for small CSE intermediates (e.g. I149 = -2 * I109, 47 KB).
class ScaledTensorCopyTask final : public Task {
  std::shared_ptr<Tensor> out_;
  std::shared_ptr<const Tensor> in_;
  double scale_;

  void compute_() override {
    if (!out_->allocated()) out_->allocate();
    in_->init();
    out_->ax_plus_y(scale_, *in_);
  }

public:
  ScaledTensorCopyTask(std::shared_ptr<Tensor> out, std::shared_ptr<const Tensor> in, double scale)
    : out_(std::move(out)), in_(std::move(in)), scale_(scale) {}
};

// Replaces MSCASPT2_densityq Tasks 238-247 (19.41 GFLOP + 4x95.6 MB -> 9.70 GFLOP + 1x95.6 MB):
// Given X(a3, c2, a1, x1) = sum_{x0} Gamma65(x1, x0) * t2(x0, a1, c2, a3) [which is I258 with scale +1],
// computes directly into den2(virt, virt):
//   Task239+241: den2(a1, a4) += sum_{a3,c2,x1} (2*l2(x1,a4,c2,a3) - l2(x1,a3,c2,a4)) * X(a3,c2,a1,x1)
//   Task244+246: den2(a3, a4) += sum_{a1,c2,x1} (2*l2(x1,a1,c2,a4) - l2(x1,a4,c2,a1)) * X(a3,c2,a1,x1)
class FusedDensityVVTask final : public Task {
  std::shared_ptr<Tensor> den2_;
  std::shared_ptr<const Tensor> l2_;
  std::shared_ptr<const Tensor> x_; // I258: (virt a3, closed c2, virt a1, active x1)
  std::array<std::shared_ptr<const IndexRange>, 3> ranges_;

  void compute_() override {
    if (!den2_->allocated()) den2_->allocate();
    l2_->init();
    x_->init();

    const auto& rc = *ranges_[0];
    const auto& rx = *ranges_[1];
    const auto& ra = *ranges_[2];
    struct Tile2 { Index a_out, a4; };
    std::vector<Tile2> tiles;
    tiles.reserve(ra.nblock() * ra.nblock());
    for (const auto& a4 : ra)
      for (const auto& a_out : ra)
        if (den2_->is_local(a_out, a4))
          tiles.push_back(Tile2{a_out, a4});

    const double* l2_base = l2_->storage_window().local_data();
    const double* x_base = x_->storage_window().local_data();
    double* den2_base = const_cast<double*>(den2_->storage_window().local_data());
    const int nth = ::bagel::thread_budget::worker_threads();
    ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth) proc_bind(close) if(tiles.size() >= 2 && nth > 1)
#endif
    {
      ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(1);
      std::vector<double> lbuf0_s, lcov1, lcov2, xsort, obuf;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t idx = 0; idx < tiles.size(); ++idx) {
        if (exc.has_exception()) continue;
        exc.run([&]() {
        const Index& a_out = tiles[idx].a_out;
        const Index& a4 = tiles[idx].a4;
        const size_t nout = a_out.size(), n4 = a4.size();
        obuf.assign(nout * n4, 0.0);

        for (const auto& a_k : ra) {
          const size_t nak = a_k.size();
          for (const auto& c2 : rc) {
            const size_t nc2 = c2.size();
            for (const auto& x1 : rx) {
              const size_t nx1 = x1.size();
              const size_t kdim = nak * nc2 * nx1;
              const size_t lsz = kdim * n4;
              const size_t xsz = kdim * nout;
              if (lbuf0_s.size() < lsz) {
                lbuf0_s.resize(lsz);
                lcov1.resize(lsz);
                lcov2.resize(lsz);
              }
              if (xsort.size() < xsz) xsort.resize(xsz);

              size_t r0, o0, s0, r1, o1, s1;
              std::tie(r0, o0, s0) = l2_->storage_window().locate(generate_hash_key(x1, a4, c2, a_k));
              std::tie(r1, o1, s1) = l2_->storage_window().locate(generate_hash_key(x1, a_k, c2, a4));
              const double* lbuf0 = l2_base + o0;
              const double* lbuf1 = l2_base + o1;
              sort_indices<0,3,2,1,0,1,1,1>(lbuf0, lbuf0_s.data(), nx1, n4, nc2, nak);
              for (size_t i = 0; i < lsz; ++i) {
                const double a = lbuf0_s[i];
                const double b = lbuf1[i];
                lcov1[i] = 2.0 * a - b;
                lcov2[i] = 2.0 * b - a;
              }

              std::tie(r0, o0, s0) = x_->storage_window().locate(generate_hash_key(a_k, c2, a_out, x1));
              sort_indices<3,0,1,2,0,1,1,1>(x_base + o0, xsort.data(), nak, nc2, nout, nx1);
              dgemm_("T", "N", static_cast<int>(nout), static_cast<int>(n4), static_cast<int>(kdim),
                     1.0, xsort.data(), static_cast<int>(kdim), lcov1.data(), static_cast<int>(kdim),
                     1.0, obuf.data(), static_cast<int>(nout));

              std::tie(r1, o1, s1) = x_->storage_window().locate(generate_hash_key(a_out, c2, a_k, x1));
              sort_indices<3,2,1,0,0,1,1,1>(x_base + o1, xsort.data(), nout, nc2, nak, nx1);
              dgemm_("T", "N", static_cast<int>(nout), static_cast<int>(n4), static_cast<int>(kdim),
                     1.0, xsort.data(), static_cast<int>(kdim), lcov2.data(), static_cast<int>(kdim),
                     1.0, obuf.data(), static_cast<int>(nout));
            }
          }
        }
        size_t rank, off, bsz;
        std::tie(rank, off, bsz) = den2_->storage_window().locate(generate_hash_key(a_out, a4));
        double* dst = den2_base + off;
        for (size_t i = 0; i < bsz; ++i) dst[i] += obuf[i];
        });
      }
    }
    exc.rethrow_if_any();
  }

public:
  FusedDensityVVTask(std::shared_ptr<Tensor> den2,
                     std::shared_ptr<const Tensor> l2,
                     std::shared_ptr<const Tensor> x,
                     const std::array<std::shared_ptr<const IndexRange>, 3>& ranges)
    : den2_(std::move(den2)), l2_(std::move(l2)), x_(std::move(x)), ranges_(ranges) {}
};

// Replaces MSCASPT2_densityq Tasks 234+236 (I258/I261 -> den2(c, c)):
// Wait: let's keep a generic ScaledMatrixAccumTask for tiny outputs like I208/I217/I79!
class ScaledAccumTask final : public Task {
  std::shared_ptr<Tensor> out_;
  std::shared_ptr<const Tensor> in_;
  double scale_;

  void compute_() override {
    if (!out_->allocated()) out_->allocate();
    in_->init();
    out_->ax_plus_y(scale_, *in_);
  }

public:
  ScaledAccumTask(std::shared_ptr<Tensor> out, std::shared_ptr<const Tensor> in, double scale)
    : out_(std::move(out)), in_(std::move(in)), scale_(scale) {}
};

}  // namespace dagopt
}  // namespace SMITH
}  // namespace bagel

#endif
