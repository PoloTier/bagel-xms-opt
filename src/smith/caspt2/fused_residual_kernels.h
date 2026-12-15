// Auto-generated from verified FusedDAG IR (emit_fused_residual.py).
// Zero-heap-allocation ThreadWorkspace OpenMP fused kernels for CASPT2_residualq.
#ifndef BAGEL_SMITH_CASPT2_FUSED_RESIDUAL_KERNELS_H
#define BAGEL_SMITH_CASPT2_FUSED_RESIDUAL_KERNELS_H

#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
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
#include <src/smith/caspt2/smith_dag_opt.h>
#include <src/smith/task.h>
#include <src/smith/tensor.h>
#include <src/util/parallel/resources.h>

namespace bagel {
namespace SMITH {
namespace dagopt {

inline bool residual_fused_kernels_enabled() {
  static const bool enabled = env_flag("BAGEL_RESIDUAL_FUSED_KERNELS");
  return enabled;
}

// Reusable per-thread scratch workspace: zero new[]/delete[] inside tile loops!
struct ThreadWorkspace {
  std::vector<double> b0, b1, b2, b3, b4, b5, obuf;
  static double* ensure(std::vector<double>& v, size_t n) {
    if (v.size() < n) v.resize(n);
    return v.data();
  }
};

// Zero-copy single-rank direct window views (mpi__->size() == 1 guaranteed by use_fused_kernels).
// MUST be constructed BEFORE #pragma omp parallel because local_data() invokes MPI_Win_flush_all/barrier.
struct LocalTensorView {
  const Tensor* t = nullptr;
  const double* base = nullptr;
  explicit LocalTensorView(const Tensor& tensor)
      : t(&tensor), base(tensor.storage_window().local_data()) {}
  inline const double* ptr(size_t hash_key) const {
    size_t rank, off, bsz;
    std::tie(rank, off, bsz) = t->storage_window().locate(hash_key);
    return base + off;
  }
};

struct LocalTensorMutView {
  Tensor* t = nullptr;
  double* base = nullptr;
  explicit LocalTensorMutView(Tensor& tensor)
      : t(&tensor), base(const_cast<double*>(tensor.storage_window().local_data())) {}
  inline void add_block(const double* src, size_t hash_key) const {
    size_t rank, off, bsz;
    std::tie(rank, off, bsz) = t->storage_window().locate(hash_key);
    double* dst = base + off;
#ifdef _OPENMP
    #pragma omp simd
#endif
    for (size_t i = 0; i < bsz; ++i) dst[i] += src[i];
  }
};

struct DenseMat2 {
  std::vector<double> data;
  size_t d0 = 0, d1 = 0;
  size_t off0 = 0, off1 = 0;
  inline double operator()(size_t i0, size_t i1) const { return data[i0 + d0 * i1]; }
  inline double at_orb(size_t orb0, size_t orb1) const { return data[(orb0 - off0) + d0 * (orb1 - off1)]; }
};

inline DenseMat2 unpack_mat2(const Tensor& t, const IndexRange& r0, const IndexRange& r1) {
  DenseMat2 m;
  m.d0 = static_cast<size_t>(r0.size());
  m.d1 = static_cast<size_t>(r1.size());
  m.off0 = r0.front().offset();
  m.off1 = r1.front().offset();
  m.data.assign(m.d0 * m.d1, 0.0);
  std::vector<double> buf;
  for (const auto& i1 : r1) {
    const size_t n1 = i1.size();
    const size_t base1 = i1.offset() - m.off1;
    for (const auto& i0 : r0) {
      const size_t n0 = i0.size();
      const size_t base0 = i0.offset() - m.off0;
      if (buf.size() < n0 * n1) buf.resize(n0 * n1);
      t.storage_window().rma_get(buf.data(), generate_hash_key(i0, i1));
      for (size_t j1 = 0; j1 < n1; ++j1)
        std::copy_n(buf.data() + j1 * n0, n0, m.data.data() + base0 + m.d0 * (base1 + j1));
    }
  }
  return m;
}

inline void extract_submat2(const DenseMat2& m, const Index& i0, const Index& i1, double* dst) {
  const size_t n0 = i0.size(), n1 = i1.size();
  const size_t b0 = i0.offset() - m.off0, b1 = i1.offset() - m.off1;
  for (size_t j1 = 0; j1 < n1; ++j1)
    std::copy_n(m.data.data() + b0 + m.d0 * (b1 + j1), n0, dst + j1 * n0);
}

// ============================================================================
// 1. FusedI109Task: replaces Task110 + Task111 (eliminates 277 MB I110)
//    I109(c2, a1) += sum_{a4, c3} f1(a4, c3) * (2*t2(c2, a4, c3, a1) - 4*t2(c2, a1, c3, a4))
// ============================================================================
class FusedI109Task final : public Task {
  std::shared_ptr<Tensor> out_;
  std::shared_ptr<const Tensor> f1_, t2_;
  std::array<std::shared_ptr<const IndexRange>, 3> ranges_;

  void compute_() override {
    if (!out_->allocated()) out_->allocate();
    f1_->init();
    t2_->init();

    const auto& rc = *ranges_[0];
    const auto& ra = *ranges_[2];
    const DenseMat2 f_ac = unpack_mat2(*f1_, ra, rc);

    struct Tile2 { Index c2, a1; };
    std::vector<Tile2> tiles;
    tiles.reserve(rc.nblock() * ra.nblock());
    for (const auto& a1 : ra)
      for (const auto& c2 : rc)
        if (out_->is_local(c2, a1))
          tiles.push_back(Tile2{c2, a1});

    const LocalTensorView v_t2_(*t2_);
    const LocalTensorMutView v_out__mut(*out_);
    const int nth = static_cast<int>(resources__->max_num_threads());
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth) if(tiles.size() >= 2 && nth > 1 && !omp_in_parallel())
#endif
    {
      ThreadWorkspace ws;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t idx = 0; idx < tiles.size(); ++idx) {
        const Index& c2 = tiles[idx].c2;
        const Index& a1 = tiles[idx].a1;
        const size_t n2 = c2.size(), n1 = a1.size();
        double* obuf = ws.ensure(ws.obuf, n2 * n1);
        std::fill_n(obuf, n2 * n1, 0.0);

        for (const auto& a4 : ra) {
          const size_t n4 = a4.size(), b4 = a4.offset() - f_ac.off0;
          for (const auto& c3 : rc) {
            const size_t n3 = c3.size(), b3 = c3.offset() - f_ac.off1;
            const double* tdir = v_t2_.ptr( generate_hash_key(c2, a4, c3, a1));
            const double* tex = v_t2_.ptr( generate_hash_key(c2, a1, c3, a4));

            for (size_t j1 = 0; j1 < n1; ++j1) {
              double* op = obuf + j1 * n2;
              for (size_t j3 = 0; j3 < n3; ++j3) {
                const double* fp = f_ac.data.data() + b4 + f_ac.d0 * (b3 + j3);
                for (size_t j4 = 0; j4 < n4; ++j4) {
                  const double f2 = 2.0 * fp[j4];
                  const double fm4 = -4.0 * fp[j4];
                  const double* dp = tdir + n2 * (j4 + n4 * (j3 + n3 * j1));
                  const double* ep = tex + n2 * (j1 + n1 * (j3 + n3 * j4));
#ifdef _OPENMP
                  #pragma omp simd
#endif
                  for (size_t j2 = 0; j2 < n2; ++j2)
                    op[j2] += f2 * dp[j2] + fm4 * ep[j2];
                }
              }
            }
          }
        }
        v_out__mut.add_block( obuf, generate_hash_key(c2, a1));
      }
    }
  }

public:
  FusedI109Task(std::shared_ptr<Tensor> out, std::shared_ptr<const Tensor> f1,
                std::shared_ptr<const Tensor> t2, const std::array<std::shared_ptr<const IndexRange>, 3>& ranges)
    : out_(std::move(out)), f1_(std::move(f1)), t2_(std::move(t2)), ranges_(ranges) {}
};

// ============================================================================
// 2. FusedI172Task: replaces Task150 + Task151 (eliminates 95.6 MB I173)
//    I172(x3, a1) += sum_{a3, c2} f1(a3, c2) * (-t2(x3, a3, c2, a1) + 2*t2(x3, a1, c2, a3))
// ============================================================================
class FusedI172Task final : public Task {
  std::shared_ptr<Tensor> out_;
  std::shared_ptr<const Tensor> f1_, t2_;
  std::array<std::shared_ptr<const IndexRange>, 3> ranges_;

  void compute_() override {
    if (!out_->allocated()) out_->allocate();
    f1_->init();
    t2_->init();

    const auto& rc = *ranges_[0];
    const auto& rx = *ranges_[1];
    const auto& ra = *ranges_[2];
    const DenseMat2 f_ac = unpack_mat2(*f1_, ra, rc);

    struct Tile2 { Index x3, a1; };
    std::vector<Tile2> tiles;
    tiles.reserve(rx.nblock() * ra.nblock());
    for (const auto& a1 : ra)
      for (const auto& x3 : rx)
        if (out_->is_local(x3, a1))
          tiles.push_back(Tile2{x3, a1});

    const LocalTensorView v_t2_(*t2_);
    const LocalTensorMutView v_out__mut(*out_);
    const int nth = static_cast<int>(resources__->max_num_threads());
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth) if(tiles.size() >= 2 && nth > 1 && !omp_in_parallel())
#endif
    {
      ThreadWorkspace ws;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t idx = 0; idx < tiles.size(); ++idx) {
        const Index& x3 = tiles[idx].x3;
        const Index& a1 = tiles[idx].a1;
        const size_t nx3 = x3.size(), n1 = a1.size();
        double* obuf = ws.ensure(ws.obuf, nx3 * n1);
        std::fill_n(obuf, nx3 * n1, 0.0);

        for (const auto& a3 : ra) {
          const size_t n3 = a3.size(), b3 = a3.offset() - f_ac.off0;
          for (const auto& c2 : rc) {
            const size_t n2 = c2.size(), b2 = c2.offset() - f_ac.off1;
            const double* tdir = v_t2_.ptr( generate_hash_key(x3, a3, c2, a1));
            const double* tex = v_t2_.ptr( generate_hash_key(x3, a1, c2, a3));

            for (size_t j1 = 0; j1 < n1; ++j1) {
              double* op = obuf + j1 * nx3;
              for (size_t j2 = 0; j2 < n2; ++j2) {
                const double* fp = f_ac.data.data() + b3 + f_ac.d0 * (b2 + j2);
                for (size_t j3 = 0; j3 < n3; ++j3) {
                  const double fm1 = -fp[j3];
                  const double f2 = 2.0 * fp[j3];
                  const double* dp = tdir + nx3 * (j3 + n3 * (j2 + n2 * j1));
                  const double* ep = tex + nx3 * (j1 + n1 * (j2 + n2 * j3));
#ifdef _OPENMP
                  #pragma omp simd
#endif
                  for (size_t jx = 0; jx < nx3; ++jx)
                    op[jx] += fm1 * dp[jx] + f2 * ep[jx];
                }
              }
            }
          }
        }
        v_out__mut.add_block( obuf, generate_hash_key(x3, a1));
      }
    }
  }

public:
  FusedI172Task(std::shared_ptr<Tensor> out, std::shared_ptr<const Tensor> f1,
                std::shared_ptr<const Tensor> t2, const std::array<std::shared_ptr<const IndexRange>, 3>& ranges)
    : out_(std::move(out)), f1_(std::move(f1)), t2_(std::move(t2)), ranges_(ranges) {}
};

// ============================================================================
// 3. FusedI155Task: replaces Task139 + Task140 (eliminates 95.6 MB I156)
//    I155(x3, c1, a2, x2) += sum_{a3} f1(a3, x2) * (2*t2(x3, a3, c1, a2) - t2(x3, a2, c1, a3))
// ============================================================================
class FusedI155Task final : public Task {
  std::shared_ptr<Tensor> out_;
  std::shared_ptr<const Tensor> f1_, t2_;
  std::array<std::shared_ptr<const IndexRange>, 3> ranges_;

  void compute_() override {
    if (!out_->allocated()) out_->allocate();
    f1_->init();
    t2_->init();

    const auto& rc = *ranges_[0];
    const auto& rx = *ranges_[1];
    const auto& ra = *ranges_[2];
    const DenseMat2 f_ax = unpack_mat2(*f1_, ra, rx);

    struct Tile4 { Index x3, c1, a2, x2; };
    std::vector<Tile4> tiles;
    tiles.reserve(rx.nblock() * rc.nblock() * ra.nblock() * rx.nblock());
    for (const auto& x2 : rx)
      for (const auto& a2 : ra)
        for (const auto& c1 : rc)
          for (const auto& x3 : rx)
            if (out_->is_local(x3, c1, a2, x2))
              tiles.push_back(Tile4{x3, c1, a2, x2});

    const LocalTensorView v_t2_(*t2_);
    const LocalTensorMutView v_out__mut(*out_);
    const int nth = static_cast<int>(resources__->max_num_threads());
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth) if(tiles.size() >= 2 && nth > 1 && !omp_in_parallel())
#endif
    {
#ifdef HAVE_MKL_H
      const int old_mkl = mkl_set_num_threads_local(1);
#endif
      ThreadWorkspace ws;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t idx = 0; idx < tiles.size(); ++idx) {
        const Index& x3 = tiles[idx].x3;
        const Index& c1 = tiles[idx].c1;
        const Index& a2 = tiles[idx].a2;
        const Index& x2 = tiles[idx].x2;
        const size_t nx3 = x3.size(), nc1 = c1.size(), na2 = a2.size(), nx2 = x2.size();
        const size_t mdim = nx3 * nc1 * na2;
        double* obuf = ws.ensure(ws.obuf, mdim * nx2);
        std::fill_n(obuf, mdim * nx2, 0.0);

        for (const auto& a3 : ra) {
          const size_t na3 = a3.size();
          const size_t sz = mdim * na3;
          const double* tdir = v_t2_.ptr( generate_hash_key(x3, a3, c1, a2));
          const double* tex = v_t2_.ptr( generate_hash_key(x3, a2, c1, a3));
          double* tlin = ws.ensure(ws.b2, sz);
          double* fblk = ws.ensure(ws.b3, na3 * nx2);
          extract_submat2(f_ax, a3, x2, fblk);

          // Pack tlin(x3, c1, a2, a3) = 2*tdir(x3, a3, c1, a2) - tex(x3, a2, c1, a3)
          for (size_t j3 = 0; j3 < na3; ++j3) {
            for (size_t j2 = 0; j2 < na2; ++j2) {
              for (size_t j1 = 0; j1 < nc1; ++j1) {
                double* dst = tlin + nx3 * (j1 + nc1 * (j2 + na2 * j3));
                const double* dp = tdir + nx3 * (j3 + na3 * (j1 + nc1 * j2));
                const double* ep = tex + nx3 * (j2 + na2 * (j1 + nc1 * j3));
#ifdef _OPENMP
                #pragma omp simd
#endif
                for (size_t jx = 0; jx < nx3; ++jx)
                  dst[jx] = 2.0 * dp[jx] - ep[jx];
              }
            }
          }
          dgemm_("N", "N", static_cast<int>(mdim), static_cast<int>(nx2), static_cast<int>(na3),
                 1.0, tlin, static_cast<int>(mdim), fblk, static_cast<int>(na3),
                 1.0, obuf, static_cast<int>(mdim));
        }
        v_out__mut.add_block( obuf, generate_hash_key(x3, c1, a2, x2));
      }
#ifdef HAVE_MKL_H
      mkl_set_num_threads_local(old_mkl);
#endif
    }
  }

public:
  FusedI155Task(std::shared_ptr<Tensor> out, std::shared_ptr<const Tensor> f1,
                std::shared_ptr<const Tensor> t2, const std::array<std::shared_ptr<const IndexRange>, 3>& ranges)
    : out_(std::move(out)), f1_(std::move(f1)), t2_(std::move(t2)), ranges_(ranges) {}
};

// ============================================================================
// 4. FusedI31T2ContractTask: replaces Task86 + Task88 + Task89 (eliminates I78)
//    I31(c1, c3, x0, a2) += sum_{a4} (t2(c1, a4, c3, a2) - 2*t2(c1, a2, c3, a4)) * I75(a4, x0)
// ============================================================================
class FusedI31T2ContractTask final : public Task {
  std::shared_ptr<Tensor> out_;
  std::shared_ptr<const Tensor> t2_, i75_;
  std::array<std::shared_ptr<const IndexRange>, 3> ranges_;

  void compute_() override {
    if (!out_->allocated()) out_->allocate();
    t2_->init();
    i75_->init();

    const auto& rc = *ranges_[0];
    const auto& rx = *ranges_[1];
    const auto& ra = *ranges_[2];
    const DenseMat2 m75 = unpack_mat2(*i75_, ra, rx);

    struct Tile4 { Index c1, c3, x0, a2; };
    std::vector<Tile4> tiles;
    tiles.reserve(rc.nblock() * rc.nblock() * rx.nblock() * ra.nblock());
    for (const auto& a2 : ra)
      for (const auto& x0 : rx)
        for (const auto& c3 : rc)
          for (const auto& c1 : rc)
            if (out_->is_local(c1, c3, x0, a2))
              tiles.push_back(Tile4{c1, c3, x0, a2});

    const LocalTensorView v_t2_(*t2_);
    const LocalTensorMutView v_out__mut(*out_);
    const int nth = static_cast<int>(resources__->max_num_threads());
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth) if(tiles.size() >= 2 && nth > 1 && !omp_in_parallel())
#endif
    {
#ifdef HAVE_MKL_H
      const int old_mkl = mkl_set_num_threads_local(1);
#endif
      ThreadWorkspace ws;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t idx = 0; idx < tiles.size(); ++idx) {
        const Index& c1 = tiles[idx].c1;
        const Index& c3 = tiles[idx].c3;
        const Index& x0 = tiles[idx].x0;
        const Index& a2 = tiles[idx].a2;
        const size_t n1 = c1.size(), n3 = c3.size(), nx0 = x0.size(), n2 = a2.size();
        const size_t mdim = n1 * n3 * n2;
        double* tmp = ws.ensure(ws.b4, mdim * nx0);
        std::fill_n(tmp, mdim * nx0, 0.0);

        for (const auto& a4 : ra) {
          const size_t n4 = a4.size();
          const size_t sz = mdim * n4;
          const double* tdir = v_t2_.ptr( generate_hash_key(c1, a4, c3, a2));
          const double* tex = v_t2_.ptr( generate_hash_key(c1, a2, c3, a4));
          double* tlin = ws.ensure(ws.b2, sz);
          double* mblk = ws.ensure(ws.b3, n4 * nx0);
          extract_submat2(m75, a4, x0, mblk);

          // Pack tlin(c1, c3, a2, a4) = tdir(c1, a4, c3, a2) - 2*tex(c1, a2, c3, a4)
          for (size_t j4 = 0; j4 < n4; ++j4) {
            for (size_t j2 = 0; j2 < n2; ++j2) {
              for (size_t j3 = 0; j3 < n3; ++j3) {
                double* dst = tlin + n1 * (j3 + n3 * (j2 + n2 * j4));
                const double* dp = tdir + n1 * (j4 + n4 * (j3 + n3 * j2));
                const double* ep = tex + n1 * (j2 + n2 * (j3 + n3 * j4));
#ifdef _OPENMP
                #pragma omp simd
#endif
                for (size_t j1 = 0; j1 < n1; ++j1)
                  dst[j1] = dp[j1] - 2.0 * ep[j1];
              }
            }
          }
          dgemm_("N", "N", static_cast<int>(mdim), static_cast<int>(nx0), static_cast<int>(n4),
                 1.0, tlin, static_cast<int>(mdim), mblk, static_cast<int>(n4),
                 1.0, tmp, static_cast<int>(mdim));
        }

        // Permute tmp(c1, c3, a2, x0) -> obuf(c1, c3, x0, a2)
        double* obuf = ws.ensure(ws.obuf, mdim * nx0);
        const size_t n13 = n1 * n3;
        for (size_t j2 = 0; j2 < n2; ++j2)
          for (size_t jx = 0; jx < nx0; ++jx)
            std::copy_n(tmp + n13 * (j2 + n2 * jx), n13, obuf + n13 * (jx + nx0 * j2));

        v_out__mut.add_block( obuf, generate_hash_key(c1, c3, x0, a2));
      }
#ifdef HAVE_MKL_H
      mkl_set_num_threads_local(old_mkl);
#endif
    }
  }

public:
  FusedI31T2ContractTask(std::shared_ptr<Tensor> out, std::shared_ptr<const Tensor> t2,
                         std::shared_ptr<const Tensor> i75,
                         const std::array<std::shared_ptr<const IndexRange>, 3>& ranges)
    : out_(std::move(out)), t2_(std::move(t2)), i75_(std::move(i75)), ranges_(ranges) {}
};

// ============================================================================
// 5. FusedAibjSectorTask: replaces Task155,156,158,159,160,163,164,165,166,168,169
//    and eliminates 277.25 MB I180 + I184, I190, I191, I202!
//    Writes directly into r(c3, a4, c1, a2).
// ============================================================================
class FusedAibjSectorTask final : public Task {
  std::shared_ptr<Tensor> r_;
  std::shared_ptr<const Tensor> f1_, t2_, i181_, i187_, i199_;
  std::array<std::shared_ptr<const IndexRange>, 3> ranges_;

  void compute_() override {
    if (!r_->allocated()) r_->allocate();
    f1_->init();
    t2_->init();
    i181_->init();
    i187_->init();
    i199_->init();

    const auto& rc = *ranges_[0];
    const auto& rx = *ranges_[1];
    const auto& ra = *ranges_[2];

    const DenseMat2 f_ca = unpack_mat2(*f1_, rc, ra);
    const DenseMat2 m187 = unpack_mat2(*i187_, ra, rc);
    const DenseMat2 m181 = unpack_mat2(*i181_, ra, rx);
    const DenseMat2 m199 = unpack_mat2(*i199_, rc, rx);

    struct Tile4 { Index c3, a4, c1, a2; };
    std::vector<Tile4> tiles;
    tiles.reserve(rc.nblock() * ra.nblock() * rc.nblock() * ra.nblock());
    for (const auto& a2 : ra)
      for (const auto& c1 : rc)
        for (const auto& a4 : ra)
          for (const auto& c3 : rc)
            if (r_->is_local(c3, a4, c1, a2))
              tiles.push_back(Tile4{c3, a4, c1, a2});

    const LocalTensorView v_t2_(*t2_);
    const LocalTensorMutView v_r__mut(*r_);
    const int nth = static_cast<int>(resources__->max_num_threads());
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth) if(tiles.size() >= 2 && nth > 1 && !omp_in_parallel())
#endif
    {
#ifdef HAVE_MKL_H
      const int old_mkl = mkl_set_num_threads_local(1);
#endif
      ThreadWorkspace ws;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t idx = 0; idx < tiles.size(); ++idx) {
        const Index& c3 = tiles[idx].c3;
        const Index& a4 = tiles[idx].a4;
        const Index& c1 = tiles[idx].c1;
        const Index& a2 = tiles[idx].a2;
        const size_t n3 = c3.size(), n4 = a4.size(), n1 = c1.size(), n2 = a2.size();
        const size_t osz = n3 * n4 * n1 * n2;
        double* obuf = ws.ensure(ws.obuf, osz);

        // Part A: fused symmetrized outer products (Task160 + Task163 + Task155)
        const size_t bc3 = c3.offset() - f_ca.off0;
        const size_t bc1 = c1.offset() - f_ca.off0;
        const size_t ba4 = a4.offset() - f_ca.off1;
        const size_t ba2 = a2.offset() - f_ca.off1;
        for (size_t j2 = 0; j2 < n2; ++j2) {
          const double* f_c3_a2 = f_ca.data.data() + bc3 + f_ca.d0 * (ba2 + j2);
          for (size_t j1 = 0; j1 < n1; ++j1) {
            const double f_c1_a2 = f_ca(bc1 + j1, ba2 + j2);
            const double m_a2_c1 = -2.0 * m187(ba2 + j2, bc1 + j1);
            const double* m_a4_c1 = m187.data.data() + ba4 + m187.d0 * (bc1 + j1);
            for (size_t j4 = 0; j4 < n4; ++j4) {
              const double f_c1_a4 = f_ca(bc1 + j1, ba4 + j4);
              const double* f_c3_a4 = f_ca.data.data() + bc3 + f_ca.d0 * (ba4 + j4);
              const double ma4c1 = m_a4_c1[j4];
              const double m2f12 = -2.0 * f_c1_a2;
              double* dst = obuf + n3 * (j4 + n4 * (j1 + n1 * j2));
#ifdef _OPENMP
              #pragma omp simd
#endif
              for (size_t j3 = 0; j3 < n3; ++j3) {
                dst[j3] = f_c3_a2[j3] * ma4c1
                        + f_c1_a4 * m187(ba2 + j2, bc3 + j3)
                        + f_c3_a4[j3] * m_a2_c1
                        + m2f12 * m187(ba4 + j4, bc3 + j3);
              }
            }
          }
        }

        // Part B & C: contractions over active index x1
        for (const auto& x1 : rx) {
          const size_t nx = x1.size();

          // B1: sum_{x1} (t2(c1, a4, c3, x1) - 2*t2(c3, a4, c1, x1)) * I181(a2, x1) -> directly into obuf(c3*a4*c1, a2)
          {
            const size_t mdim = n3 * n4 * n1;
            const double* t0 = v_t2_.ptr( generate_hash_key(c1, a4, c3, x1));
            const double* t1 = v_t2_.ptr( generate_hash_key(c3, a4, c1, x1));
            double* tlin = ws.ensure(ws.b2, mdim * nx);
            double* mblk = ws.ensure(ws.b3, n2 * nx);
            extract_submat2(m181, a2, x1, mblk);
            for (size_t jx = 0; jx < nx; ++jx) {
              for (size_t j1 = 0; j1 < n1; ++j1) {
                for (size_t j4 = 0; j4 < n4; ++j4) {
                  double* dst = tlin + n3 * (j4 + n4 * (j1 + n1 * jx));
                  const double* ep = t1 + n3 * (j4 + n4 * (j1 + n1 * jx));
                  const size_t t0_base = j1 + n1 * (j4 + n4 * n3 * jx);
                  const size_t t0_step = n1 * n4;
                  for (size_t j3 = 0; j3 < n3; ++j3)
                    dst[j3] = t0[t0_base + j3 * t0_step] - 2.0 * ep[j3];
                }
              }
            }
            dgemm_("N", "T", static_cast<int>(mdim), static_cast<int>(n2), static_cast<int>(nx),
                   1.0, tlin, static_cast<int>(mdim), mblk, static_cast<int>(n2),
                   1.0, obuf, static_cast<int>(mdim));
          }

          // B2: sum_{x1} (t2(c3, a2, c1, x1) - 2*t2(c1, a2, c3, x1)) * I181(a4, x1) -> (c3*c1*a2, a4) -> obuf
          {
            const size_t mdim = n3 * n1 * n2;
            const double* t0 = v_t2_.ptr( generate_hash_key(c3, a2, c1, x1));
            const double* t1 = v_t2_.ptr( generate_hash_key(c1, a2, c3, x1));
            double* tlin = ws.ensure(ws.b2, mdim * nx);
            double* mblk = ws.ensure(ws.b3, n4 * nx);
            double* tmp = ws.ensure(ws.b4, osz);
            extract_submat2(m181, a4, x1, mblk);
            for (size_t jx = 0; jx < nx; ++jx) {
              for (size_t j2 = 0; j2 < n2; ++j2) {
                for (size_t j1 = 0; j1 < n1; ++j1) {
                  double* dst = tlin + n3 * (j1 + n1 * (j2 + n2 * jx));
                  const double* dp = t0 + n3 * (j2 + n2 * (j1 + n1 * jx));
                  const size_t t1_base = j1 + n1 * (j2 + n2 * n3 * jx);
                  const size_t t1_step = n1 * n2;
                  for (size_t j3 = 0; j3 < n3; ++j3)
                    dst[j3] = dp[j3] - 2.0 * t1[t1_base + j3 * t1_step];
                }
              }
            }
            dgemm_("N", "T", static_cast<int>(mdim), static_cast<int>(n4), static_cast<int>(nx),
                   1.0, tlin, static_cast<int>(mdim), mblk, static_cast<int>(n4),
                   0.0, tmp, static_cast<int>(mdim));
            for (size_t j2 = 0; j2 < n2; ++j2) {
              for (size_t j1 = 0; j1 < n1; ++j1) {
                for (size_t j4 = 0; j4 < n4; ++j4) {
                  double* dst = obuf + n3 * (j4 + n4 * (j1 + n1 * j2));
                  const double* src = tmp + n3 * (j1 + n1 * (j2 + n2 * j4));
#ifdef _OPENMP
                  #pragma omp simd
#endif
                  for (size_t j3 = 0; j3 < n3; ++j3) dst[j3] += src[j3];
                }
              }
            }
          }

          // C1: sum_{x1} I199(c3, x1) * (t2(x1, a4, c1, a2) - 0.5*t2(x1, a2, c1, a4)) -> directly into obuf(c3, a4*c1*a2)
          {
            const size_t ndim = n4 * n1 * n2;
            const double* t0 = v_t2_.ptr( generate_hash_key(x1, a4, c1, a2));
            const double* t1 = v_t2_.ptr( generate_hash_key(x1, a2, c1, a4));
            double* tlin = ws.ensure(ws.b2, nx * ndim);
            double* mblk = ws.ensure(ws.b3, n3 * nx);
            extract_submat2(m199, c3, x1, mblk);
            for (size_t j2 = 0; j2 < n2; ++j2) {
              for (size_t j1 = 0; j1 < n1; ++j1) {
                for (size_t j4 = 0; j4 < n4; ++j4) {
                  double* dst = tlin + nx * (j4 + n4 * (j1 + n1 * j2));
                  const double* dp = t0 + nx * (j4 + n4 * (j1 + n1 * j2));
                  const double* ep = t1 + nx * (j2 + n2 * (j1 + n1 * j4));
#ifdef _OPENMP
                  #pragma omp simd
#endif
                  for (size_t jx = 0; jx < nx; ++jx)
                    dst[jx] = dp[jx] - 0.5 * ep[jx];
                }
              }
            }
            dgemm_("N", "N", static_cast<int>(n3), static_cast<int>(ndim), static_cast<int>(nx),
                   1.0, mblk, static_cast<int>(n3), tlin, static_cast<int>(nx),
                   1.0, obuf, static_cast<int>(n3));
          }

          // C2: sum_{x1} I199(c1, x1) * (t2(x1, a2, c3, a4) - 0.5*t2(x1, a4, c3, a2)) -> (c1, c3*a4*a2) -> obuf
          {
            const size_t ndim = n3 * n4 * n2;
            const double* t0 = v_t2_.ptr( generate_hash_key(x1, a2, c3, a4));
            const double* t1 = v_t2_.ptr( generate_hash_key(x1, a4, c3, a2));
            double* tlin = ws.ensure(ws.b2, nx * ndim);
            double* mblk = ws.ensure(ws.b3, n1 * nx);
            double* tmp = ws.ensure(ws.b4, osz);
            extract_submat2(m199, c1, x1, mblk);
            for (size_t j2 = 0; j2 < n2; ++j2) {
              for (size_t j4 = 0; j4 < n4; ++j4) {
                for (size_t j3 = 0; j3 < n3; ++j3) {
                  double* dst = tlin + nx * (j3 + n3 * (j4 + n4 * j2));
                  const double* dp = t0 + nx * (j2 + n2 * (j3 + n3 * j4));
                  const double* ep = t1 + nx * (j4 + n4 * (j3 + n3 * j2));
#ifdef _OPENMP
                  #pragma omp simd
#endif
                  for (size_t jx = 0; jx < nx; ++jx)
                    dst[jx] = dp[jx] - 0.5 * ep[jx];
                }
              }
            }
            dgemm_("N", "N", static_cast<int>(n1), static_cast<int>(ndim), static_cast<int>(nx),
                   1.0, mblk, static_cast<int>(n1), tlin, static_cast<int>(nx),
                   0.0, tmp, static_cast<int>(n1));
            for (size_t j2 = 0; j2 < n2; ++j2) {
              for (size_t j1 = 0; j1 < n1; ++j1) {
                for (size_t j4 = 0; j4 < n4; ++j4) {
                  double* dst = obuf + n3 * (j4 + n4 * (j1 + n1 * j2));
                  const size_t base = j1 + n1 * n3 * (j4 + n4 * j2);
                  for (size_t j3 = 0; j3 < n3; ++j3)
                    dst[j3] += tmp[base + j3 * n1];
                }
              }
            }
          }
        }

        v_r__mut.add_block( obuf, generate_hash_key(c3, a4, c1, a2));
      }
#ifdef HAVE_MKL_H
      mkl_set_num_threads_local(old_mkl);
#endif
    }
  }

public:
  FusedAibjSectorTask(std::shared_ptr<Tensor> r,
                      std::shared_ptr<const Tensor> f1,
                      std::shared_ptr<const Tensor> t2,
                      std::shared_ptr<const Tensor> i181,
                      std::shared_ptr<const Tensor> i187,
                      std::shared_ptr<const Tensor> i199,
                      const std::array<std::shared_ptr<const IndexRange>, 3>& ranges)
    : r_(std::move(r)), f1_(std::move(f1)), t2_(std::move(t2)),
      i181_(std::move(i181)), i187_(std::move(i187)), i199_(std::move(i199)), ranges_(ranges) {}
};

// ============================================================================
// 6. FusedCaxaSectorTask: replaces ALL of I204 + Task170..199 (23 tasks, 11 tensors = 478 MB!)
//    Writes directly into r(c2, a3, x0, a1).
// ============================================================================
class FusedCaxaSectorTask final : public Task {
  std::shared_ptr<Tensor> r_;
  std::shared_ptr<const Tensor> f1_, t2_, i205_, i208_, i217_, i223_, i251_, g38_, g79_;
  std::shared_ptr<const DiagFockCacheEntry> fock_;
  std::array<std::shared_ptr<const IndexRange>, 3> ranges_;
  double e0_;

  void compute_() override {
    if (!r_->allocated()) r_->allocate();
    f1_->init();
    t2_->init();
    i205_->init();
    i208_->init();
    i217_->init();
    i223_->init();
    i251_->init();
    g38_->init();
    g79_->init();

    const auto& rc = *ranges_[0];
    const auto& rx = *ranges_[1];
    const auto& ra = *ranges_[2];

    const DenseMat2 f_ca = unpack_mat2(*f1_, rc, ra);
    const DenseMat2 f_xa = unpack_mat2(*f1_, rx, ra);
    const DenseMat2 f_cx = unpack_mat2(*f1_, rc, rx);
    const DenseMat2 m217 = unpack_mat2(*i217_, ra, rx);
    const DenseMat2 m223 = unpack_mat2(*i223_, rc, rx);
    const DenseMat2 m38 = unpack_mat2(*g38_, rx, rx);
    const DenseMat2 m79 = unpack_mat2(*g79_, rx, rx);
    const double* eig = fock_->eig.data();
    const double e0 = e0_;

    struct Tile4 { Index c2, a3, x0, a1; };
    std::vector<Tile4> tiles;
    tiles.reserve(rc.nblock() * ra.nblock() * rx.nblock() * ra.nblock());
    for (const auto& a1 : ra)
      for (const auto& x0 : rx)
        for (const auto& a3 : ra)
          for (const auto& c2 : rc)
            if (r_->is_local(c2, a3, x0, a1))
              tiles.push_back(Tile4{c2, a3, x0, a1});

    const LocalTensorView v_i205_(*i205_);
    const LocalTensorView v_i208_(*i208_);
    const LocalTensorView v_i251_(*i251_);
    const LocalTensorView v_t2_(*t2_);
    const LocalTensorMutView v_r__mut(*r_);
    const int nth = static_cast<int>(resources__->max_num_threads());
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth) if(tiles.size() >= 2 && nth > 1 && !omp_in_parallel())
#endif
    {
#ifdef HAVE_MKL_H
      const int old_mkl = mkl_set_num_threads_local(1);
#endif
      ThreadWorkspace ws;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t idx = 0; idx < tiles.size(); ++idx) {
        const Index& c2 = tiles[idx].c2;
        const Index& a3 = tiles[idx].a3;
        const Index& x0 = tiles[idx].x0;
        const Index& a1 = tiles[idx].a1;
        const size_t n2 = c2.size(), n3 = a3.size(), nx0 = x0.size(), n1 = a1.size();
        const size_t osz = n2 * n3 * nx0 * n1;
        double* obuf = ws.ensure(ws.obuf, osz);

        // Part A: outer products (Task177 + Task179)
        const size_t bc2 = c2.offset() - f_ca.off0;
        const size_t ba3 = a3.offset() - f_ca.off1;
        const size_t ba1 = a1.offset() - f_ca.off1;
        const size_t bx0 = x0.offset() - m217.off1;
        for (size_t j1 = 0; j1 < n1; ++j1) {
          const double* f_c2_a1 = f_ca.data.data() + bc2 + f_ca.d0 * (ba1 + j1);
          for (size_t jx = 0; jx < nx0; ++jx) {
            const double m_a1_x0 = -2.0 * m217(ba1 + j1, bx0 + jx);
            const double* m_a3_x0 = m217.data.data() + ba3 + m217.d0 * (bx0 + jx);
            for (size_t j3 = 0; j3 < n3; ++j3) {
              const double* f_c2_a3 = f_ca.data.data() + bc2 + f_ca.d0 * (ba3 + j3);
              const double ma3x0 = m_a3_x0[j3];
              double* dst = obuf + n2 * (j3 + n3 * (jx + nx0 * j1));
#ifdef _OPENMP
              #pragma omp simd
#endif
              for (size_t j2 = 0; j2 < n2; ++j2)
                dst[j2] = f_c2_a1[j2] * ma3x0 + f_c2_a3[j2] * m_a1_x0;
            }
          }
        }

        // Part B & C: contractions over active index x1
        for (const auto& x1 : rx) {
          const size_t nx1 = x1.size();

          // B1 (Task171): sum_{x1} I205(a3, c2, x1, x0) * f1(x1, a1) -> directly into obuf(c2*a3*x0, a1)
          {
            const size_t mdim = n2 * n3 * nx0;
            const double* raw = v_i205_.ptr( generate_hash_key(a3, c2, x1, x0));
            double* pk = ws.ensure(ws.b1, mdim * nx1);
            double* fblk = ws.ensure(ws.b2, nx1 * n1);
            extract_submat2(f_xa, x1, a1, fblk);
            for (size_t jx1 = 0; jx1 < nx1; ++jx1) {
              for (size_t jx0 = 0; jx0 < nx0; ++jx0) {
                for (size_t j3 = 0; j3 < n3; ++j3) {
                  double* dst = pk + n2 * (j3 + n3 * (jx0 + nx0 * jx1));
                  const size_t base = j3 + n3 * n2 * (jx1 + nx1 * jx0);
                  for (size_t j2 = 0; j2 < n2; ++j2)
                    dst[j2] = raw[base + j2 * n3];
                }
              }
            }
            dgemm_("N", "N", static_cast<int>(mdim), static_cast<int>(n1), static_cast<int>(nx1),
                   1.0, pk, static_cast<int>(mdim), fblk, static_cast<int>(nx1),
                   1.0, obuf, static_cast<int>(mdim));
          }

          // B2 (Task174): sum_{x1} I208(a1, c2, x0, x1) * f1(x1, a3) -> (c2*x0*a1, a3) -> obuf
          {
            const size_t mdim = n2 * nx0 * n1;
            const double* raw = v_i208_.ptr( generate_hash_key(a1, c2, x0, x1));
            double* pk = ws.ensure(ws.b1, mdim * nx1);
            double* fblk = ws.ensure(ws.b2, nx1 * n3);
            double* tmp = ws.ensure(ws.b3, osz);
            extract_submat2(f_xa, x1, a3, fblk);
            for (size_t jx1 = 0; jx1 < nx1; ++jx1) {
              for (size_t j1 = 0; j1 < n1; ++j1) {
                for (size_t jx0 = 0; jx0 < nx0; ++jx0) {
                  double* dst = pk + n2 * (jx0 + nx0 * (j1 + n1 * jx1));
                  const size_t base = j1 + n1 * n2 * (jx0 + nx0 * jx1);
                  for (size_t j2 = 0; j2 < n2; ++j2)
                    dst[j2] = raw[base + j2 * n1];
                }
              }
            }
            dgemm_("N", "N", static_cast<int>(mdim), static_cast<int>(n3), static_cast<int>(nx1),
                   1.0, pk, static_cast<int>(mdim), fblk, static_cast<int>(nx1),
                   0.0, tmp, static_cast<int>(mdim));
            for (size_t j1 = 0; j1 < n1; ++j1) {
              for (size_t jx0 = 0; jx0 < nx0; ++jx0) {
                for (size_t j3 = 0; j3 < n3; ++j3) {
                  double* dst = obuf + n2 * (j3 + n3 * (jx0 + nx0 * j1));
                  const double* src = tmp + n2 * (jx0 + nx0 * (j1 + n1 * j3));
#ifdef _OPENMP
                  #pragma omp simd
#endif
                  for (size_t j2 = 0; j2 < n2; ++j2) dst[j2] += src[j2];
                }
              }
            }
          }

          // B3 (Task196): sum_{x1} f1(c2, x1) * I251(a1, a3, x0, x1) -> directly into obuf(c2, a3*x0*a1)
          {
            const size_t ndim = n3 * nx0 * n1;
            const double* raw = v_i251_.ptr( generate_hash_key(a1, a3, x0, x1));
            double* pk = ws.ensure(ws.b1, nx1 * ndim);
            double* fblk = ws.ensure(ws.b2, n2 * nx1);
            extract_submat2(f_cx, c2, x1, fblk);
            for (size_t j1 = 0; j1 < n1; ++j1) {
              for (size_t jx0 = 0; jx0 < nx0; ++jx0) {
                for (size_t j3 = 0; j3 < n3; ++j3) {
                  double* dst = pk + nx1 * (j3 + n3 * (jx0 + nx0 * j1));
                  const size_t base = j1 + n1 * (j3 + n3 * jx0);
                  const size_t step = n1 * n3 * nx0;
                  for (size_t jx1 = 0; jx1 < nx1; ++jx1)
                    dst[jx1] = raw[base + jx1 * step];
                }
              }
            }
            dgemm_("N", "N", static_cast<int>(n2), static_cast<int>(ndim), static_cast<int>(nx1),
                   1.0, fblk, static_cast<int>(n2), pk, static_cast<int>(nx1),
                   1.0, obuf, static_cast<int>(n2));
          }

          // Part C (Fused Task185 + 187 + 188 + 189 + 190 + 193 + 198 + 199):
          //   sum_{x1} ((eig[c2] - eig[a1] - eig[a3] + e0)*Gamma38(x1, x0) - Gamma79(x1, x0))
          //          * (t2(x1, a3, c2, a1) - 2*t2(x1, a1, c2, a3))
          {
            const size_t ndim = n3 * n2 * n1;
            const double* tdir = v_t2_.ptr( generate_hash_key(x1, a3, c2, a1));
            const double* tex = v_t2_.ptr( generate_hash_key(x1, a1, c2, a3));
            double* tlin = ws.ensure(ws.b2, nx1 * ndim);
            double* gblk = ws.ensure(ws.b3, nx1 * nx0);
            double* g38_out = ws.ensure(ws.b4, nx0 * ndim);
            for (size_t j1 = 0; j1 < n1; ++j1) {
              for (size_t j2 = 0; j2 < n2; ++j2) {
                for (size_t j3 = 0; j3 < n3; ++j3) {
                  double* dst = tlin + nx1 * (j3 + n3 * (j2 + n2 * j1));
                  const double* dp = tdir + nx1 * (j3 + n3 * (j2 + n2 * j1));
                  const double* ep = tex + nx1 * (j1 + n1 * (j2 + n2 * j3));
#ifdef _OPENMP
                  #pragma omp simd
#endif
                  for (size_t jx1 = 0; jx1 < nx1; ++jx1)
                    dst[jx1] = dp[jx1] - 2.0 * ep[jx1];
                }
              }
            }
            // g38_out(x0, a3, c2, a1) = Gamma38(x1, x0)^T * tlin(x1, a3*c2*a1)
            extract_submat2(m38, x1, x0, gblk);
            dgemm_("T", "N", static_cast<int>(nx0), static_cast<int>(ndim), static_cast<int>(nx1),
                   1.0, gblk, static_cast<int>(nx1), tlin, static_cast<int>(nx1),
                   0.0, g38_out, static_cast<int>(nx0));
            // Reuse tdir as g79_out(x0, a3, c2, a1) = Gamma79(x1, x0)^T * tlin(x1, a3*c2*a1)
            double* g79_out = ws.ensure(ws.b0, nx0 * ndim);
            extract_submat2(m79, x1, x0, gblk);
            dgemm_("T", "N", static_cast<int>(nx0), static_cast<int>(ndim), static_cast<int>(nx1),
                   1.0, gblk, static_cast<int>(nx1), tlin, static_cast<int>(nx1),
                   0.0, g79_out, static_cast<int>(nx0));

            const size_t oc2 = c2.offset(), oa3 = a3.offset(), oa1 = a1.offset();
            for (size_t j1 = 0; j1 < n1; ++j1) {
              const double ea1 = eig[oa1 + j1];
              for (size_t j2 = 0; j2 < n2; ++j2) {
                const double ec2_ea1_e0 = eig[oc2 + j2] - ea1 + e0;
                for (size_t j3 = 0; j3 < n3; ++j3) {
                  const double w = ec2_ea1_e0 - eig[oa3 + j3];
                  const size_t gbase = nx0 * (j3 + n3 * (j2 + n2 * j1));
                  const size_t obase = j2 + n2 * (j3 + n3 * nx0 * j1);
                  const size_t ostep = n2 * n3;
                  for (size_t jx0 = 0; jx0 < nx0; ++jx0)
                    obuf[obase + jx0 * ostep] += w * g38_out[gbase + jx0] - g79_out[gbase + jx0];
                }
              }
            }
          }
        }

        // Part D (Fused Task181 + Task183):
        //   sum_{c4} (t2(c2, a3, c4, a1) - 0.5*t2(c2, a1, c4, a3)) * I223(c4, x0)
        for (const auto& c4 : rc) {
          const size_t n4 = c4.size();
          const size_t mdim = n2 * n3 * n1;
          const double* tdir = v_t2_.ptr( generate_hash_key(c2, a3, c4, a1));
          const double* tex = v_t2_.ptr( generate_hash_key(c2, a1, c4, a3));
          double* tlin = ws.ensure(ws.b2, mdim * n4);
          double* mblk = ws.ensure(ws.b3, n4 * nx0);
          double* tmp = ws.ensure(ws.b4, osz);
          extract_submat2(m223, c4, x0, mblk);
          for (size_t j4 = 0; j4 < n4; ++j4) {
            for (size_t j1 = 0; j1 < n1; ++j1) {
              for (size_t j3 = 0; j3 < n3; ++j3) {
                double* dst = tlin + n2 * (j3 + n3 * (j1 + n1 * j4));
                const double* dp = tdir + n2 * (j3 + n3 * (j4 + n4 * j1));
                const double* ep = tex + n2 * (j1 + n1 * (j4 + n4 * j3));
#ifdef _OPENMP
                #pragma omp simd
#endif
                for (size_t j2 = 0; j2 < n2; ++j2)
                  dst[j2] = dp[j2] - 0.5 * ep[j2];
              }
            }
          }
          dgemm_("N", "N", static_cast<int>(mdim), static_cast<int>(nx0), static_cast<int>(n4),
                 1.0, tlin, static_cast<int>(mdim), mblk, static_cast<int>(n4),
                 0.0, tmp, static_cast<int>(mdim));
          const size_t n23 = n2 * n3;
          for (size_t j1 = 0; j1 < n1; ++j1) {
            for (size_t jx0 = 0; jx0 < nx0; ++jx0) {
              double* dst = obuf + n23 * (jx0 + nx0 * j1);
              const double* src = tmp + n23 * (j1 + n1 * jx0);
#ifdef _OPENMP
              #pragma omp simd
#endif
              for (size_t k = 0; k < n23; ++k) dst[k] += src[k];
            }
          }
        }

        v_r__mut.add_block( obuf, generate_hash_key(c2, a3, x0, a1));
      }
#ifdef HAVE_MKL_H
      mkl_set_num_threads_local(old_mkl);
#endif
    }
  }

public:
  FusedCaxaSectorTask(std::shared_ptr<Tensor> r,
                      std::shared_ptr<const Tensor> f1,
                      std::shared_ptr<const Tensor> t2,
                      std::shared_ptr<const Tensor> i205,
                      std::shared_ptr<const Tensor> i208,
                      std::shared_ptr<const Tensor> i217,
                      std::shared_ptr<const Tensor> i223,
                      std::shared_ptr<const Tensor> i251,
                      std::shared_ptr<const Tensor> g38,
                      std::shared_ptr<const Tensor> g79,
                      std::shared_ptr<const DiagFockCacheEntry> fock,
                      const std::array<std::shared_ptr<const IndexRange>, 3>& ranges,
                      double e0)
    : r_(std::move(r)), f1_(std::move(f1)), t2_(std::move(t2)),
      i205_(std::move(i205)), i208_(std::move(i208)), i217_(std::move(i217)),
      i223_(std::move(i223)), i251_(std::move(i251)), g38_(std::move(g38)), g79_(std::move(g79)),
      fock_(std::move(fock)), ranges_(ranges), e0_(e0) {}
};

// ============================================================================
// 7. FusedI20Task: replaces Task55 + Task56 (eliminates 13.7 MB I21)
//    I20(c1, x3) += sum_{a3, c2} f1(a3, c2) * (2*t2(c2, a3, c1, x3) - t2(c1, a3, c2, x3))
// ============================================================================
class FusedI20Task final : public Task {
  std::shared_ptr<Tensor> out_;
  std::shared_ptr<const Tensor> f1_, t2_;
  std::array<std::shared_ptr<const IndexRange>, 3> ranges_;

  void compute_() override {
    if (!out_->allocated()) out_->allocate();
    f1_->init();
    t2_->init();
    const auto& rc = *ranges_[0];
    const auto& rx = *ranges_[1];
    const auto& ra = *ranges_[2];
    const DenseMat2 f_ac = unpack_mat2(*f1_, ra, rc);

    struct Tile2 { Index c1, x3; };
    std::vector<Tile2> tiles;
    for (const auto& x3 : rx)
      for (const auto& c1 : rc)
        if (out_->is_local(c1, x3))
          tiles.push_back(Tile2{c1, x3});

    const LocalTensorView v_t2_(*t2_);
    const LocalTensorMutView v_out__mut(*out_);
    const int nth = static_cast<int>(resources__->max_num_threads());
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth) if(tiles.size() >= 2 && nth > 1 && !omp_in_parallel())
#endif
    {
      ThreadWorkspace ws;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t idx = 0; idx < tiles.size(); ++idx) {
        const Index& c1 = tiles[idx].c1;
        const Index& x3 = tiles[idx].x3;
        const size_t n1 = c1.size(), nx3 = x3.size();
        double* obuf = ws.ensure(ws.obuf, n1 * nx3);
        std::fill_n(obuf, n1 * nx3, 0.0);

        for (const auto& a3 : ra) {
          const size_t n3 = a3.size(), b3 = a3.offset() - f_ac.off0;
          for (const auto& c2 : rc) {
            const size_t n2 = c2.size(), b2 = c2.offset() - f_ac.off1;
            const double* tdir = v_t2_.ptr( generate_hash_key(c2, a3, c1, x3));
            const double* tex = v_t2_.ptr( generate_hash_key(c1, a3, c2, x3));
            for (size_t jx = 0; jx < nx3; ++jx) {
              double* op = obuf + jx * n1;
              for (size_t j2 = 0; j2 < n2; ++j2) {
                const double* fp = f_ac.data.data() + b3 + f_ac.d0 * (b2 + j2);
                for (size_t j3 = 0; j3 < n3; ++j3) {
                  const double f2 = 2.0 * fp[j3];
                  const double fm1 = -fp[j3];
                  const double* ep = tex + n1 * (j3 + n3 * (j2 + n2 * jx));
                  const size_t dbase = j2 + n2 * (j3 + n3 * n1 * jx);
                  const size_t dstep = n2 * n3;
                  for (size_t j1 = 0; j1 < n1; ++j1)
                    op[j1] += f2 * tdir[dbase + j1 * dstep] + fm1 * ep[j1];
                }
              }
            }
          }
        }
        v_out__mut.add_block( obuf, generate_hash_key(c1, x3));
      }
    }
  }

public:
  FusedI20Task(std::shared_ptr<Tensor> out, std::shared_ptr<const Tensor> f1,
               std::shared_ptr<const Tensor> t2, const std::array<std::shared_ptr<const IndexRange>, 3>& ranges)
    : out_(std::move(out)), f1_(std::move(f1)), t2_(std::move(t2)), ranges_(ranges) {}
};

// ============================================================================
// 8. FusedI31DiagGammaTask: replaces Task69..79 + Task90,91 (13 tasks, -54.6 MB/iter)
//    I31(c1, c3, x0, a2) += sum_{x1} (G14(x0,x1) + (-eig[c1]-eig[c3]+eig[a2]-e0)*G16(x0,x1))
//                                  * (-t2(c3,a2,c1,x1) + 2*t2(c1,a2,c3,x1))
// ============================================================================
class FusedI31DiagGammaTask final : public Task {
  std::shared_ptr<Tensor> out_;
  std::shared_ptr<const Tensor> t2_, g14_, g16_;
  std::shared_ptr<const DiagFockCacheEntry> fock_;
  std::array<std::shared_ptr<const IndexRange>, 3> ranges_;
  double e0_;

  void compute_() override {
    if (!out_->allocated()) out_->allocate();
    t2_->init();
    g14_->init();
    g16_->init();

    const auto& rc = *ranges_[0];
    const auto& rx = *ranges_[1];
    const auto& ra = *ranges_[2];
    const DenseMat2 m14 = unpack_mat2(*g14_, rx, rx);
    const DenseMat2 m16 = unpack_mat2(*g16_, rx, rx);
    const double* eig = fock_->eig.data();
    const double e0 = e0_;

    struct Tile4 { Index c1, c3, x0, a2; };
    std::vector<Tile4> tiles;
    tiles.reserve(rc.nblock() * rc.nblock() * rx.nblock() * ra.nblock());
    for (const auto& a2 : ra)
      for (const auto& x0 : rx)
        for (const auto& c3 : rc)
          for (const auto& c1 : rc)
            if (out_->is_local(c1, c3, x0, a2))
              tiles.push_back(Tile4{c1, c3, x0, a2});

    const LocalTensorView v_t2_(*t2_);
    const LocalTensorMutView v_out__mut(*out_);
    const int nth = static_cast<int>(resources__->max_num_threads());
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth) if(tiles.size() >= 2 && nth > 1 && !omp_in_parallel())
#endif
    {
#ifdef HAVE_MKL_H
      const int old_mkl = mkl_set_num_threads_local(1);
#endif
      ThreadWorkspace ws;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t idx = 0; idx < tiles.size(); ++idx) {
        const Index& c1 = tiles[idx].c1;
        const Index& c3 = tiles[idx].c3;
        const Index& x0 = tiles[idx].x0;
        const Index& a2 = tiles[idx].a2;
        const size_t n1 = c1.size(), n3 = c3.size(), nx0 = x0.size(), n2 = a2.size();
        const size_t mdim = n1 * n3 * n2;
        double* obuf = ws.ensure(ws.obuf, mdim * nx0);
        std::fill_n(obuf, mdim * nx0, 0.0);

        for (const auto& x1 : rx) {
          const size_t nx1 = x1.size();
          const double* tdir = v_t2_.ptr( generate_hash_key(c3, a2, c1, x1));
          const double* tex = v_t2_.ptr( generate_hash_key(c1, a2, c3, x1));
          double* tlin = ws.ensure(ws.b0, mdim * nx1);
          double* gblk = ws.ensure(ws.b1, nx0 * nx1);
          double* g14_out = ws.ensure(ws.b2, mdim * nx0);
          double* g16_out = ws.ensure(ws.b3, mdim * nx0);

          for (size_t jx1 = 0; jx1 < nx1; ++jx1) {
            for (size_t j2 = 0; j2 < n2; ++j2) {
              for (size_t j3 = 0; j3 < n3; ++j3) {
                double* dst = tlin + n1 * (j3 + n3 * (j2 + n2 * jx1));
                const double* ep = tex + n1 * (j2 + n2 * (j3 + n3 * jx1));
                const size_t dbase = j3 + n3 * (j2 + n2 * n1 * jx1);
                const size_t dstep = n3 * n2;
                for (size_t j1 = 0; j1 < n1; ++j1)
                  dst[j1] = -tdir[dbase + j1 * dstep] + 2.0 * ep[j1];
              }
            }
          }
          extract_submat2(m14, x0, x1, gblk);
          dgemm_("N", "T", static_cast<int>(mdim), static_cast<int>(nx0), static_cast<int>(nx1),
                 1.0, tlin, static_cast<int>(mdim), gblk, static_cast<int>(nx0),
                 0.0, g14_out, static_cast<int>(mdim));
          extract_submat2(m16, x0, x1, gblk);
          dgemm_("N", "T", static_cast<int>(mdim), static_cast<int>(nx0), static_cast<int>(nx1),
                 1.0, tlin, static_cast<int>(mdim), gblk, static_cast<int>(nx0),
                 0.0, g16_out, static_cast<int>(mdim));

          const size_t oc1 = c1.offset(), oc3 = c3.offset(), oa2 = a2.offset();
          for (size_t j2 = 0; j2 < n2; ++j2) {
            const double ea2_me0 = eig[oa2 + j2] - e0;
            for (size_t jx0 = 0; jx0 < nx0; ++jx0) {
              for (size_t j3 = 0; j3 < n3; ++j3) {
                const double w3 = ea2_me0 - eig[oc3 + j3];
                double* dst = obuf + n1 * (j3 + n3 * (jx0 + nx0 * j2));
                const double* p14 = g14_out + n1 * (j3 + n3 * (j2 + n2 * jx0));
                const double* p16 = g16_out + n1 * (j3 + n3 * (j2 + n2 * jx0));
#ifdef _OPENMP
                #pragma omp simd
#endif
                for (size_t j1 = 0; j1 < n1; ++j1)
                  dst[j1] += p14[j1] + (w3 - eig[oc1 + j1]) * p16[j1];
              }
            }
          }
        }
        v_out__mut.add_block( obuf, generate_hash_key(c1, c3, x0, a2));
      }
#ifdef HAVE_MKL_H
      mkl_set_num_threads_local(old_mkl);
#endif
    }
  }

public:
  FusedI31DiagGammaTask(std::shared_ptr<Tensor> out,
                        std::shared_ptr<const Tensor> t2,
                        std::shared_ptr<const Tensor> g14,
                        std::shared_ptr<const Tensor> g16,
                        std::shared_ptr<const DiagFockCacheEntry> fock,
                        const std::array<std::shared_ptr<const IndexRange>, 3>& ranges,
                        double e0)
    : out_(std::move(out)), t2_(std::move(t2)), g14_(std::move(g14)), g16_(std::move(g16)),
      fock_(std::move(fock)), ranges_(ranges), e0_(e0) {}
};

// ============================================================================
// 9. FusedI124Task: replaces Task122 + Task123 (eliminates 13.7 MB I125/I41)
//    I124(a2, c1, x3, x2) += sum_{c3} f1(x2, c3) * (-t2(c3, a2, c1, x3) + 2*t2(c1, a2, c3, x3))
// ============================================================================
class FusedI124Task final : public Task {
  std::shared_ptr<Tensor> out_;
  std::shared_ptr<const Tensor> f1_, t2_;
  std::array<std::shared_ptr<const IndexRange>, 3> ranges_;

  void compute_() override {
    if (!out_->allocated()) out_->allocate();
    f1_->init();
    t2_->init();

    const auto& rc = *ranges_[0];
    const auto& rx = *ranges_[1];
    const auto& ra = *ranges_[2];
    const DenseMat2 f_xc = unpack_mat2(*f1_, rx, rc);

    struct Tile4 { Index a2, c1, x3, x2; };
    std::vector<Tile4> tiles;
    tiles.reserve(ra.nblock() * rc.nblock() * rx.nblock() * rx.nblock());
    for (const auto& x2 : rx)
      for (const auto& x3 : rx)
        for (const auto& c1 : rc)
          for (const auto& a2 : ra)
            if (out_->is_local(a2, c1, x3, x2))
              tiles.push_back(Tile4{a2, c1, x3, x2});

    const LocalTensorView v_t2_(*t2_);
    const LocalTensorMutView v_out__mut(*out_);
    const int nth = static_cast<int>(resources__->max_num_threads());
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth) if(tiles.size() >= 2 && nth > 1 && !omp_in_parallel())
#endif
    {
#ifdef HAVE_MKL_H
      const int old_mkl = mkl_set_num_threads_local(1);
#endif
      ThreadWorkspace ws;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t idx = 0; idx < tiles.size(); ++idx) {
        const Index& a2 = tiles[idx].a2;
        const Index& c1 = tiles[idx].c1;
        const Index& x3 = tiles[idx].x3;
        const Index& x2 = tiles[idx].x2;
        const size_t n2 = a2.size(), n1 = c1.size(), nx3 = x3.size(), nx2 = x2.size();
        const size_t mdim = n2 * n1 * nx3;
        double* obuf = ws.ensure(ws.obuf, mdim * nx2);
        std::fill_n(obuf, mdim * nx2, 0.0);

        for (const auto& c3 : rc) {
          const size_t n3 = c3.size();
          const double* tdir = v_t2_.ptr( generate_hash_key(c3, a2, c1, x3));
          const double* tex = v_t2_.ptr( generate_hash_key(c1, a2, c3, x3));
          double* tlin = ws.ensure(ws.b0, mdim * n3);
          double* fblk = ws.ensure(ws.b1, nx2 * n3);
          extract_submat2(f_xc, x2, c3, fblk);

          for (size_t j3 = 0; j3 < n3; ++j3) {
            for (size_t jx3 = 0; jx3 < nx3; ++jx3) {
              for (size_t j1 = 0; j1 < n1; ++j1) {
                double* dst = tlin + n2 * (j1 + n1 * (jx3 + nx3 * j3));
                const size_t dbase = j3 + n3 * n2 * (j1 + n1 * jx3);
                const size_t ebase = j1 + n1 * n2 * (j3 + n3 * jx3);
                for (size_t j2 = 0; j2 < n2; ++j2)
                  dst[j2] = -tdir[dbase + j2 * n3] + 2.0 * tex[ebase + j2 * n1];
              }
            }
          }
          dgemm_("N", "T", static_cast<int>(mdim), static_cast<int>(nx2), static_cast<int>(n3),
                 1.0, tlin, static_cast<int>(mdim), fblk, static_cast<int>(nx2),
                 1.0, obuf, static_cast<int>(mdim));
        }
        v_out__mut.add_block( obuf, generate_hash_key(a2, c1, x3, x2));
      }
#ifdef HAVE_MKL_H
      mkl_set_num_threads_local(old_mkl);
#endif
    }
  }

public:
  FusedI124Task(std::shared_ptr<Tensor> out, std::shared_ptr<const Tensor> f1,
                std::shared_ptr<const Tensor> t2, const std::array<std::shared_ptr<const IndexRange>, 3>& ranges)
    : out_(std::move(out)), f1_(std::move(f1)), t2_(std::move(t2)), ranges_(ranges) {}
};

// ============================================================================
// 10. FusedI251Task: zero-copy OpenMP DGEMM for Task197
//     I251(a1, a3, x0, x1) += -2 * sum_{x3, x2} Gamma60(x3, x0, x2, x1) * t2(x3, a1, x2, a3)
// ============================================================================
class FusedI251Task final : public Task {
  std::shared_ptr<Tensor> out_;
  std::shared_ptr<const Tensor> g60_, t2_;
  std::array<std::shared_ptr<const IndexRange>, 3> ranges_;

  void compute_() override {
    if (!out_->allocated()) out_->allocate();
    g60_->init();
    t2_->init();

    const auto& rx = *ranges_[1];
    const auto& ra = *ranges_[2];
    const size_t nact = static_cast<size_t>(rx.size());
    const size_t xoff = rx.front().offset();
    // Unpack G60(x3, x0, x2, x1) -> Gmat((x3, x2), (x0, x1)) once (80 KB for nact=10)
    const size_t na2 = nact * nact;
    std::vector<double> gmat(na2 * na2, 0.0);
    const LocalTensorView v_g60_ser(*g60_);
    for (const auto& x1 : rx) {
      const size_t nx1 = x1.size(), b1 = x1.offset() - xoff;
      for (const auto& x2 : rx) {
        const size_t nx2 = x2.size(), b2 = x2.offset() - xoff;
        for (const auto& x0 : rx) {
          const size_t nx0 = x0.size(), b0 = x0.offset() - xoff;
          for (const auto& x3 : rx) {
            const size_t nx3 = x3.size(), b3 = x3.offset() - xoff;
            const double* raw = v_g60_ser.ptr(generate_hash_key(x3, x0, x2, x1));
            for (size_t j1 = 0; j1 < nx1; ++j1)
              for (size_t j2 = 0; j2 < nx2; ++j2)
                for (size_t j0 = 0; j0 < nx0; ++j0)
                  for (size_t j3 = 0; j3 < nx3; ++j3) {
                    const size_t row = (b3 + j3) + nact * (b2 + j2);
                    const size_t col = (b0 + j0) + nact * (b1 + j1);
                    gmat[row + na2 * col] = raw[j3 + nx3 * (j0 + nx0 * (j2 + nx2 * j1))];
                  }
          }
        }
      }
    }

    struct Tile2 { Index a1, a3; };
    std::vector<Tile2> tiles;
    tiles.reserve(ra.nblock() * ra.nblock());
    for (const auto& a3 : ra)
      for (const auto& a1 : ra)
        tiles.push_back(Tile2{a1, a3});

    const LocalTensorView v_t2_(*t2_);
    const LocalTensorMutView v_out__mut(*out_);
    const int nth = static_cast<int>(resources__->max_num_threads());
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth) if(tiles.size() >= 2 && nth > 1 && !omp_in_parallel())
#endif
    {
#ifdef HAVE_MKL_H
      const int old_mkl = mkl_set_num_threads_local(1);
#endif
      ThreadWorkspace ws;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t idx = 0; idx < tiles.size(); ++idx) {
        const Index& a1 = tiles[idx].a1;
        const Index& a3 = tiles[idx].a3;
        const size_t n1 = a1.size(), n3 = a3.size();
        const size_t mdim = n1 * n3;
        double* tpk = ws.ensure(ws.b0, mdim * na2);
        double* res = ws.ensure(ws.obuf, mdim * na2);

        for (const auto& x2 : rx) {
          const size_t nx2 = x2.size(), b2 = x2.offset() - xoff;
          for (const auto& x3 : rx) {
            const size_t nx3 = x3.size(), b3 = x3.offset() - xoff;
            const double* traw = v_t2_.ptr( generate_hash_key(x3, a1, x2, a3));
            for (size_t j3 = 0; j3 < n3; ++j3) {
              for (size_t jx2 = 0; jx2 < nx2; ++jx2) {
                for (size_t j1 = 0; j1 < n1; ++j1) {
                  const double* sp = traw + nx3 * (j1 + n1 * (jx2 + nx2 * j3));
                  const size_t col_base = b3 + nact * (b2 + jx2);
                  const size_t row = j1 + n1 * j3;
                  for (size_t jx3 = 0; jx3 < nx3; ++jx3)
                    tpk[row + mdim * (col_base + jx3)] = sp[jx3];
                }
              }
            }
          }
        }
        dgemm_("N", "N", static_cast<int>(mdim), static_cast<int>(na2), static_cast<int>(na2),
               -2.0, tpk, static_cast<int>(mdim), gmat.data(), static_cast<int>(na2),
               0.0, res, static_cast<int>(mdim));

        if (rx.nblock() == 1) {
          const Index& x0 = rx.front();
          v_out__mut.add_block( res, generate_hash_key(a1, a3, x0, x0));
        } else {
          for (const auto& x1 : rx) {
            const size_t nx1 = x1.size(), b1 = x1.offset() - xoff;
            for (const auto& x0 : rx) {
              const size_t nx0 = x0.size(), b0 = x0.offset() - xoff;
              double* ob = ws.ensure(ws.b1, mdim * nx0 * nx1);
              for (size_t j1 = 0; j1 < nx1; ++j1)
                for (size_t j0 = 0; j0 < nx0; ++j0)
                  std::copy_n(res + mdim * ((b0 + j0) + nact * (b1 + j1)), mdim,
                              ob + mdim * (j0 + nx0 * j1));
              v_out__mut.add_block( ob, generate_hash_key(a1, a3, x0, x1));
            }
          }
        }
      }
#ifdef HAVE_MKL_H
      mkl_set_num_threads_local(old_mkl);
#endif
    }
  }

public:
  FusedI251Task(std::shared_ptr<Tensor> out, std::shared_ptr<const Tensor> g60,
                std::shared_ptr<const Tensor> t2, const std::array<std::shared_ptr<const IndexRange>, 3>& ranges)
    : out_(std::move(out)), g60_(std::move(g60)), t2_(std::move(t2)), ranges_(ranges) {}
};

// ============================================================================
// 11. FusedArbsSectorTask: replaces Task200,201,203,204,205,206,207,208,209 (9 tasks, -99 MB/iter)
//     Fuses associative M(x3,c3,x0,x1) = -sum_{x2} G60(x3,x0,x2,x1)*f1(x2,c3),
//     I254*f1, -eig[a2]*I251, Task200 symmetrization, and 2*(G90-e0*G60)*t2
//     directly into r(x1, a2, x0, a1) using canonical (a1<=a2) zero-copy OpenMP!
// ============================================================================
class FusedArbsSectorTask final : public Task {
  std::shared_ptr<Tensor> r_;
  std::shared_ptr<const Tensor> f1_, t2_, i254_, i251_, g60_, g208_;
  std::shared_ptr<const DiagFockCacheEntry> fock_;
  std::array<std::shared_ptr<const IndexRange>, 3> ranges_;

  static void unpack_g4(const Tensor& g, const IndexRange& rx, std::vector<double>& out) {
    const size_t nact = static_cast<size_t>(rx.size());
    const size_t xoff = rx.front().offset();
    const size_t na2 = nact * nact;
    out.assign(na2 * na2, 0.0);
    const LocalTensorView gv(g);
    for (const auto& x1 : rx) {
      const size_t nx1 = x1.size(), b1 = x1.offset() - xoff;
      for (const auto& x2 : rx) {
        const size_t nx2 = x2.size(), b2 = x2.offset() - xoff;
        for (const auto& x0 : rx) {
          const size_t nx0 = x0.size(), b0 = x0.offset() - xoff;
          for (const auto& x3 : rx) {
            const size_t nx3 = x3.size(), b3 = x3.offset() - xoff;
            const double* raw = gv.ptr(generate_hash_key(x3, x0, x2, x1));
            for (size_t j1 = 0; j1 < nx1; ++j1)
              for (size_t j2 = 0; j2 < nx2; ++j2)
                for (size_t j0 = 0; j0 < nx0; ++j0)
                  for (size_t j3 = 0; j3 < nx3; ++j3) {
                    const size_t row = (b3 + j3) + nact * (b2 + j2);
                    const size_t col = (b0 + j0) + nact * (b1 + j1);
                    out[row + na2 * col] = raw[j3 + nx3 * (j0 + nx0 * (j2 + nx2 * j1))];
                  }
          }
        }
      }
    }
  }

  void compute_() override {
    if (!r_->allocated()) r_->allocate();
    f1_->init();
    t2_->init();
    i254_->init();
    i251_->init();
    g60_->init();
    g208_->init();

    const auto& rc = *ranges_[0];
    const auto& rx = *ranges_[1];
    const auto& ra = *ranges_[2];
    const size_t nclosed = static_cast<size_t>(rc.size());
    const size_t nact = static_cast<size_t>(rx.size());
    const size_t na2 = nact * nact;
    const size_t coff = rc.front().offset();
    const size_t xoff = rx.front().offset();
    const DenseMat2 f_xa = unpack_mat2(*f1_, rx, ra);
    const DenseMat2 f_xc = unpack_mat2(*f1_, rx, rc);
    const double* eig = fock_->eig.data();

    // Unpack G60((x3,x2), (x0,x1)) and G208((x3,x2), (x0,x1)) = Gamma90 - e0*Gamma60 (80 KB each)
    std::vector<double> g60_mat, g208_mat;
    unpack_g4(*g60_, rx, g60_mat);
    unpack_g4(*g208_, rx, g208_mat);

    // Precompute associative contraction M((x3, c3), (x0, x1)) = -sum_{x2} G60(x3, x0, x2, x1) * f_xc(x2, c3)
    const size_t kxc = nact * nclosed;
    std::vector<double> M_xcxx(kxc * na2, 0.0);
    for (size_t col = 0; col < na2; ++col) {
      // g60_slice(x3, x2) = g60_mat[:, col] (nact x nact), multiply by f_xc(x2, c3) (nact x nclosed)
      dgemm_("N", "N", static_cast<int>(nact), static_cast<int>(nclosed), static_cast<int>(nact),
             -1.0, g60_mat.data() + col * na2, static_cast<int>(nact),
             f_xc.data.data(), static_cast<int>(nact),
             0.0, M_xcxx.data() + col * kxc, static_cast<int>(nact));
    }

    // Build canonical unordered pairs (ia1 <= ia2) of virtual tiles!
    // Each pair uniquely owns BOTH r(x1, a2, x0, a1) and (if ia1 < ia2) r(x0, a1, x1, a2) across all active blocks!
    const auto& vblocks = ra.range();
    const size_t nbv = vblocks.size();
    struct PairV { size_t i1, i2; };
    std::vector<PairV> pairs;
    pairs.reserve(nbv * (nbv + 1) / 2);
    for (size_t i2 = 0; i2 < nbv; ++i2)
      for (size_t i1 = 0; i1 <= i2; ++i1)
        pairs.push_back(PairV{i1, i2});

    const LocalTensorView v_i251_(*i251_);
    const LocalTensorView v_i254_(*i254_);
    const LocalTensorView v_t2_(*t2_);
    const LocalTensorMutView v_r_mut(*r_);
    // Helper: compute I253_full(a1, a2, x0, x1) for fixed virtual tile pair (a1, a2) across ALL active indices (x0, x1)
    auto eval_i253_pair = [&](const Index& a1, const Index& a2, double* dst, ThreadWorkspace& ws) {
      const size_t n1 = a1.size(), n2 = a2.size(), m12 = n1 * n2;
      const size_t oa2 = a2.offset();

      // Term 3 (Task205): -eig[a2] * I251(a1, a2, x0, x1)
      if (rx.nblock() == 1) {
        const Index& x0 = rx.front();
        const double* p251 = v_i251_.ptr( generate_hash_key(a1, a2, x0, x0));
        for (size_t col = 0; col < na2; ++col) {
          for (size_t j2 = 0; j2 < n2; ++j2) {
            const double w = -eig[oa2 + j2];
            const double* sp = p251 + n1 * (j2 + n2 * col);
            double* dp = dst + n1 * (j2 + n2 * col);
#ifdef _OPENMP
            #pragma omp simd
#endif
            for (size_t j1 = 0; j1 < n1; ++j1) dp[j1] = w * sp[j1];
          }
        }
      } else {
        for (const auto& x1 : rx) {
          const size_t nx1 = x1.size(), b1 = x1.offset() - xoff;
          for (const auto& x0 : rx) {
            const size_t nx0 = x0.size(), b0 = x0.offset() - xoff;
            const double* p251 = v_i251_.ptr( generate_hash_key(a1, a2, x0, x1));
            for (size_t jx1 = 0; jx1 < nx1; ++jx1)
              for (size_t jx0 = 0; jx0 < nx0; ++jx0) {
                const size_t col = (b0 + jx0) + nact * (b1 + jx1);
                for (size_t j2 = 0; j2 < n2; ++j2) {
                  const double w = -eig[oa2 + j2];
                  const double* sp = p251 + n1 * (j2 + n2 * (jx0 + nx0 * jx1));
                  double* dp = dst + n1 * (j2 + n2 * col);
                  for (size_t j1 = 0; j1 < n1; ++j1) dp[j1] = w * sp[j1];
                }
              }
          }
        }
      }

      // Term 1 (Task201): + sum_{x2} I254(a1, x0, x2, x1) * f1(x2, a2)
      {
        double* pk = ws.ensure(ws.b1, n1 * na2 * nact);
        double* fblk = ws.ensure(ws.b2, nact * n2);
        double* tmp = ws.ensure(ws.b3, n1 * na2 * n2);
        for (size_t j2 = 0; j2 < n2; ++j2)
          std::copy_n(f_xa.data.data() + f_xa.d0 * (a2.offset() - f_xa.off1 + j2), nact, fblk + j2 * nact);
        for (const auto& x1 : rx) {
          const size_t nx1 = x1.size(), b1 = x1.offset() - xoff;
          for (const auto& x2 : rx) {
            const size_t nx2 = x2.size(), b2 = x2.offset() - xoff;
            for (const auto& x0 : rx) {
              const size_t nx0 = x0.size(), b0 = x0.offset() - xoff;
              const double* raw = v_i254_.ptr( generate_hash_key(a1, x0, x2, x1));
              for (size_t jx1 = 0; jx1 < nx1; ++jx1)
                for (size_t jx2 = 0; jx2 < nx2; ++jx2)
                  for (size_t jx0 = 0; jx0 < nx0; ++jx0) {
                    const size_t row_base = n1 * ((b0 + jx0) + nact * (b1 + jx1));
                    const double* sp = raw + n1 * (jx0 + nx0 * (jx2 + nx2 * jx1));
                    std::copy_n(sp, n1, pk + row_base + (n1 * na2) * (b2 + jx2));
                  }
            }
          }
        }
        dgemm_("N", "N", static_cast<int>(n1 * na2), static_cast<int>(n2), static_cast<int>(nact),
               1.0, pk, static_cast<int>(n1 * na2), fblk, static_cast<int>(nact),
               0.0, tmp, static_cast<int>(n1 * na2));
        for (size_t j2 = 0; j2 < n2; ++j2) {
          for (size_t col = 0; col < na2; ++col) {
            const double* sp = tmp + n1 * (col + na2 * j2);
            double* dp = dst + n1 * (j2 + n2 * col);
#ifdef _OPENMP
            #pragma omp simd
#endif
            for (size_t j1 = 0; j1 < n1; ++j1) dp[j1] += sp[j1];
          }
        }
      }

      // Term 2 (Task203+204 associative): + sum_{x3, c3} t2(x3, a1, c3, a2) * M((x3,c3), (x0,x1))
      {
        double* tpk = ws.ensure(ws.b1, m12 * kxc);
        for (const auto& c3 : rc) {
          const size_t nc3 = c3.size(), bc3 = c3.offset() - coff;
          for (const auto& x3 : rx) {
            const size_t nx3 = x3.size(), bx3 = x3.offset() - xoff;
            const double* traw = v_t2_.ptr( generate_hash_key(x3, a1, c3, a2));
            for (size_t j2 = 0; j2 < n2; ++j2) {
              for (size_t jc3 = 0; jc3 < nc3; ++jc3) {
                for (size_t j1 = 0; j1 < n1; ++j1) {
                  const double* sp = traw + nx3 * (j1 + n1 * (jc3 + nc3 * j2));
                  const size_t row = j1 + n1 * j2;
                  const size_t kbase = bx3 + nact * (bc3 + jc3);
                  for (size_t jx3 = 0; jx3 < nx3; ++jx3)
                    tpk[row + m12 * (kbase + jx3)] = sp[jx3];
                }
              }
            }
          }
        }
        dgemm_("N", "N", static_cast<int>(m12), static_cast<int>(na2), static_cast<int>(kxc),
               1.0, tpk, static_cast<int>(m12), M_xcxx.data(), static_cast<int>(kxc),
               1.0, dst, static_cast<int>(m12));
      }
    };

    // Helper: add 2 * sum_{x3, x2} G208((x3,x2), (x0,x1)) * t2(x3, a1, x2, a2) into dst(a1, a2, x0, x1)
    auto add_g208_pair = [&](const Index& a1, const Index& a2, double* dst, ThreadWorkspace& ws) {
      const size_t n1 = a1.size(), n2 = a2.size(), m12 = n1 * n2;
      double* tpk = ws.ensure(ws.b1, m12 * na2);
      for (const auto& x2 : rx) {
        const size_t nx2 = x2.size(), b2 = x2.offset() - xoff;
        for (const auto& x3 : rx) {
          const size_t nx3 = x3.size(), b3 = x3.offset() - xoff;
          const double* traw = v_t2_.ptr( generate_hash_key(x3, a1, x2, a2));
          for (size_t j2 = 0; j2 < n2; ++j2) {
            for (size_t jx2 = 0; jx2 < nx2; ++jx2) {
              for (size_t j1 = 0; j1 < n1; ++j1) {
                const double* sp = traw + nx3 * (j1 + n1 * (jx2 + nx2 * j2));
                const size_t row = j1 + n1 * j2;
                const size_t kbase = b3 + nact * (b2 + jx2);
                for (size_t jx3 = 0; jx3 < nx3; ++jx3)
                  tpk[row + m12 * (kbase + jx3)] = sp[jx3];
              }
            }
          }
        }
      }
      dgemm_("N", "N", static_cast<int>(m12), static_cast<int>(na2), static_cast<int>(na2),
             2.0, tpk, static_cast<int>(m12), g208_mat.data(), static_cast<int>(na2),
             1.0, dst, static_cast<int>(m12));
    };

    // Helper: write accumulated buf_a1a2_x0x1(a1, a2, x0, x1) into r(x1, a2, x0, a1)
    auto scatter_to_r = [&](const Index& a1, const Index& a2, const double* src_a1a2_x0x1, ThreadWorkspace& ws) {
      const size_t n1 = a1.size(), n2 = a2.size();
      for (const auto& x1 : rx) {
        const size_t nx1 = x1.size(), b1 = x1.offset() - xoff;
        for (const auto& x0 : rx) {
          const size_t nx0 = x0.size(), b0 = x0.offset() - xoff;
          double* ob = ws.ensure(ws.obuf, nx1 * n2 * nx0 * n1);
          for (size_t j1 = 0; j1 < n1; ++j1) {
            for (size_t jx0 = 0; jx0 < nx0; ++jx0) {
              for (size_t j2 = 0; j2 < n2; ++j2) {
                double* dp = ob + nx1 * (j2 + n2 * (jx0 + nx0 * j1));
                const size_t base = j1 + n1 * (j2 + n2 * (b0 + jx0 + nact * b1));
                const size_t step = n1 * n2 * nact;
                for (size_t jx1 = 0; jx1 < nx1; ++jx1)
                  dp[jx1] = src_a1a2_x0x1[base + jx1 * step];
              }
            }
          }
          v_r_mut.add_block( ob, generate_hash_key(x1, a2, x0, a1));
        }
      }
    };

    const int nth = static_cast<int>(resources__->max_num_threads());
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth) if(pairs.size() >= 2 && nth > 1 && !omp_in_parallel())
#endif
    {
#ifdef HAVE_MKL_H
      const int old_mkl = mkl_set_num_threads_local(1);
#endif
      ThreadWorkspace ws;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t idx = 0; idx < pairs.size(); ++idx) {
        const Index& a1 = vblocks[pairs[idx].i1];
        const Index& a2 = vblocks[pairs[idx].i2];
        const size_t n1 = a1.size(), n2 = a2.size(), sz = n1 * n2 * na2;

        if (pairs[idx].i1 == pairs[idx].i2) {
          double* p_ab = ws.ensure(ws.b0, sz);
          double* out_ab = ws.ensure(ws.b4, sz);
          eval_i253_pair(a1, a2, p_ab, ws);
          // Symmetrize: out(j1, j2, x0, x1) = p_ab(j1, j2, x0, x1) + p_ab(j2, j1, x1, x0)
          for (size_t jx1 = 0; jx1 < nact; ++jx1)
            for (size_t jx0 = 0; jx0 < nact; ++jx0)
              for (size_t j2 = 0; j2 < n2; ++j2)
                for (size_t j1 = 0; j1 < n1; ++j1) {
                  const size_t idx_dir = j1 + n1 * (j2 + n2 * (jx0 + nact * jx1));
                  const size_t idx_sym = j2 + n1 * (j1 + n2 * (jx1 + nact * jx0));
                  out_ab[idx_dir] = p_ab[idx_dir] + p_ab[idx_sym];
                }
          add_g208_pair(a1, a2, out_ab, ws);
          scatter_to_r(a1, a2, out_ab, ws);
        } else {
          double* p_ab = ws.ensure(ws.b0, sz);
          double* p_ba = ws.ensure(ws.b4, sz);
          double* out_buf = ws.ensure(ws.b5, sz);
          eval_i253_pair(a1, a2, p_ab, ws);
          eval_i253_pair(a2, a1, p_ba, ws);

          // For r(x1, a2, x0, a1): p_ab(j1, j2, x0, x1) + p_ba(j2, j1, x1, x0) + g208(a1, a2)
          for (size_t jx1 = 0; jx1 < nact; ++jx1)
            for (size_t jx0 = 0; jx0 < nact; ++jx0)
              for (size_t j2 = 0; j2 < n2; ++j2)
                for (size_t j1 = 0; j1 < n1; ++j1) {
                  const size_t idx_ab = j1 + n1 * (j2 + n2 * (jx0 + nact * jx1));
                  const size_t idx_ba = j2 + n2 * (j1 + n1 * (jx1 + nact * jx0));
                  out_buf[idx_ab] = p_ab[idx_ab] + p_ba[idx_ba];
                }
          add_g208_pair(a1, a2, out_buf, ws);
          scatter_to_r(a1, a2, out_buf, ws);

          // For r(x0, a1, x1, a2): p_ba(j2, j1, x0, x1) + p_ab(j1, j2, x1, x0) + g208(a2, a1)
          for (size_t jx1 = 0; jx1 < nact; ++jx1)
            for (size_t jx0 = 0; jx0 < nact; ++jx0)
              for (size_t j1 = 0; j1 < n1; ++j1)
                for (size_t j2 = 0; j2 < n2; ++j2) {
                  const size_t idx_ba = j2 + n2 * (j1 + n1 * (jx0 + nact * jx1));
                  const size_t idx_ab = j1 + n1 * (j2 + n2 * (jx1 + nact * jx0));
                  out_buf[idx_ba] = p_ba[idx_ba] + p_ab[idx_ab];
                }
          add_g208_pair(a2, a1, out_buf, ws);
          scatter_to_r(a2, a1, out_buf, ws);
        }
      }
#ifdef HAVE_MKL_H
      mkl_set_num_threads_local(old_mkl);
#endif
    }
  }

public:
  FusedArbsSectorTask(std::shared_ptr<Tensor> r,
                      std::shared_ptr<const Tensor> f1,
                      std::shared_ptr<const Tensor> t2,
                      std::shared_ptr<const Tensor> i254,
                      std::shared_ptr<const Tensor> i251,
                      std::shared_ptr<const Tensor> g60,
                      std::shared_ptr<const Tensor> g208,
                      std::shared_ptr<const DiagFockCacheEntry> fock,
                      const std::array<std::shared_ptr<const IndexRange>, 3>& ranges)
    : r_(std::move(r)), f1_(std::move(f1)), t2_(std::move(t2)),
      i254_(std::move(i254)), i251_(std::move(i251)), g60_(std::move(g60)), g208_(std::move(g208)),
      fock_(std::move(fock)), ranges_(ranges) {}
};

}  // namespace dagopt
}  // namespace SMITH
}  // namespace bagel

#endif
