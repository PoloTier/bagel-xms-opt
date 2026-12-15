// Auto-generated from verified FusedDAG IR (emit_fused_density_deci.py).
// Zero-copy LocalTensorView OpenMP fused kernels for MSCASPT2_densityq and MSCASPT2_deciq.
#ifndef BAGEL_SMITH_CASPT2_FUSED_DENSITY_DECI_KERNELS_H
#define BAGEL_SMITH_CASPT2_FUSED_DENSITY_DECI_KERNELS_H

#include <src/smith/caspt2/fused_residual_kernels.h>

namespace bagel {
namespace SMITH {
namespace dagopt {

inline bool density_deci_fused_enabled() {
  static const bool enabled = []() {
    if (const char* env = std::getenv("BAGEL_DENSITY_DECI_FUSED"))
      return std::string(env) == "1";
    return residual_fused_kernels_enabled();
  }();
  return enabled;
}

// ============================================================================
// D1. FusedDensityI217Task: replaces Task209 + Task210 (eliminates 277 MB I218)
//     I217(a5, a4) += sum_{c1, c3, a2} t2(c1, a2, c3, a4) * (-8*l2(c1, a5, c3, a2) + 16*l2(c1, a2, c3, a5))
//     Outer-parallel over (c1, c3, a2) so t2 & l2 are read ONCE instead of 9x!
// ============================================================================
class FusedDensityI217Task final : public Task {
  std::shared_ptr<Tensor> out_;
  std::shared_ptr<const Tensor> t2_, l2_;
  std::array<std::shared_ptr<const IndexRange>, 3> ranges_;

  void compute_() override {
    if (!out_->allocated()) out_->allocate();
    t2_->init();
    l2_->init();
    const auto& rc = *ranges_[0];
    const auto& ra = *ranges_[2];
    const size_t nv = static_cast<size_t>(ra.size());
    const size_t aoff = ra.front().offset();

    struct Tile3 { Index c1, c3, a2; };
    std::vector<Tile3> tiles;
    tiles.reserve(rc.nblock() * rc.nblock() * ra.nblock());
    for (const auto& a2 : ra)
      for (const auto& c3 : rc)
        for (const auto& c1 : rc)
          tiles.push_back(Tile3{c1, c3, a2});

    const LocalTensorView vt(*t2_);
    const LocalTensorView vl(*l2_);
    std::vector<double> acc_all(nv * nv, 0.0);
    const int nth = static_cast<int>(resources__->max_num_threads());
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth) if(tiles.size() >= 2 && nth > 1 && !omp_in_parallel())
#endif
    {
#ifdef HAVE_MKL_H
      const int old_mkl = mkl_set_num_threads_local(1);
#endif
      std::vector<double> loc_acc(nv * nv, 0.0);
      std::vector<double> tmat, lmat;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t idx = 0; idx < tiles.size(); ++idx) {
        const Index& c1 = tiles[idx].c1;
        const Index& c3 = tiles[idx].c3;
        const Index& a2 = tiles[idx].a2;
        const size_t n1 = c1.size(), n3 = c3.size(), n2 = a2.size();
        const size_t mdim = n1 * n2 * n3;
        if (tmat.size() < mdim * nv) { tmat.resize(mdim * nv); lmat.resize(mdim * nv); }

        // Pack T(c1*a2*c3, a4) and L_lin(c1*a2*c3, a5) = -8*l2(c1,a5,c3,a2) + 16*l2(c1,a2,c3,a5)
        for (const auto& a4 : ra) {
          const size_t n4 = a4.size(), b4 = a4.offset() - aoff;
          const double* tp = vt.ptr(generate_hash_key(c1, a2, c3, a4));
          const double* ldir = vl.ptr(generate_hash_key(c1, a4, c3, a2));
          const double* lex = vl.ptr(generate_hash_key(c1, a2, c3, a4));
          // tp and lex already have layout (c1, a2, c3, a4) = (mdim, n4)!
          std::copy_n(tp, mdim * n4, tmat.data() + b4 * mdim);
          for (size_t j4 = 0; j4 < n4; ++j4) {
            double* dst = lmat.data() + (b4 + j4) * mdim;
            const double* ep = lex + j4 * mdim;
            for (size_t j3 = 0; j3 < n3; ++j3) {
              for (size_t j2 = 0; j2 < n2; ++j2) {
                double* dcol = dst + n1 * (j2 + n2 * j3);
                const double* ecol = ep + n1 * (j2 + n2 * j3);
                const double* dptr = ldir + n1 * (j4 + n4 * (j3 + n3 * j2));
#ifdef _OPENMP
                #pragma omp simd
#endif
                for (size_t j1 = 0; j1 < n1; ++j1)
                  dcol[j1] = -8.0 * dptr[j1] + 16.0 * ecol[j1];
              }
            }
          }
        }
        // loc_acc(a5, a4) += L_lin(mdim, nv)^T * T(mdim, nv)
        dgemm_("T", "N", static_cast<int>(nv), static_cast<int>(nv), static_cast<int>(mdim),
               1.0, lmat.data(), static_cast<int>(mdim),
               tmat.data(), static_cast<int>(mdim),
               1.0, loc_acc.data(), static_cast<int>(nv));
      }
#ifdef _OPENMP
      #pragma omp critical
#endif
      {
        for (size_t i = 0; i < nv * nv; ++i) acc_all[i] += loc_acc[i];
      }
#ifdef HAVE_MKL_H
      mkl_set_num_threads_local(old_mkl);
#endif
    }

    const LocalTensorMutView vout(*out_);
    std::vector<double> blk;
    for (const auto& a4 : ra) {
      const size_t n4 = a4.size(), b4 = a4.offset() - aoff;
      for (const auto& a5 : ra) {
        const size_t n5 = a5.size(), b5 = a5.offset() - aoff;
        blk.resize(n5 * n4);
        for (size_t j4 = 0; j4 < n4; ++j4)
          std::copy_n(acc_all.data() + b5 + nv * (b4 + j4), n5, blk.data() + j4 * n5);
        vout.add_block(blk.data(), generate_hash_key(a5, a4));
      }
    }
  }

public:
  FusedDensityI217Task(std::shared_ptr<Tensor> out, std::shared_ptr<const Tensor> t2,
                       std::shared_ptr<const Tensor> l2, const std::array<std::shared_ptr<const IndexRange>, 3>& ranges)
    : out_(std::move(out)), t2_(std::move(t2)), l2_(std::move(l2)), ranges_(ranges) {}
};

// ============================================================================
// D2. FusedDensityI213Task: replaces Task206 + Task207 (eliminates 277 MB I214)
//     I213(c5, c3) += sum_{c1, a2, a4} t2(c1, a2, c3, a4) * (8*l2(c1, a4, c5, a2) - 16*l2(c1, a2, c5, a4))
// ============================================================================
class FusedDensityI213Task final : public Task {
  std::shared_ptr<Tensor> out_;
  std::shared_ptr<const Tensor> t2_, l2_;
  std::array<std::shared_ptr<const IndexRange>, 3> ranges_;

  void compute_() override {
    if (!out_->allocated()) out_->allocate();
    t2_->init();
    l2_->init();
    const auto& rc = *ranges_[0];
    const auto& ra = *ranges_[2];
    const size_t nc = static_cast<size_t>(rc.size());
    const size_t coff = rc.front().offset();

    struct Tile3 { Index c1, a2, a4; };
    std::vector<Tile3> tiles;
    tiles.reserve(rc.nblock() * ra.nblock() * ra.nblock());
    for (const auto& a4 : ra)
      for (const auto& a2 : ra)
        for (const auto& c1 : rc)
          tiles.push_back(Tile3{c1, a2, a4});

    const LocalTensorView vt(*t2_);
    const LocalTensorView vl(*l2_);
    std::vector<double> acc_all(nc * nc, 0.0);
    const int nth = static_cast<int>(resources__->max_num_threads());
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth) if(tiles.size() >= 2 && nth > 1 && !omp_in_parallel())
#endif
    {
#ifdef HAVE_MKL_H
      const int old_mkl = mkl_set_num_threads_local(1);
#endif
      std::vector<double> loc_acc(nc * nc, 0.0);
      std::vector<double> tmat, lmat;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t idx = 0; idx < tiles.size(); ++idx) {
        const Index& c1 = tiles[idx].c1;
        const Index& a2 = tiles[idx].a2;
        const Index& a4 = tiles[idx].a4;
        const size_t n1 = c1.size(), n2 = a2.size(), n4 = a4.size();
        const size_t mdim = n1 * n2 * n4;
        if (tmat.size() < mdim * nc) { tmat.resize(mdim * nc); lmat.resize(mdim * nc); }

        for (const auto& c3 : rc) {
          const size_t n3 = c3.size(), b3 = c3.offset() - coff;
          const double* tp = vt.ptr(generate_hash_key(c1, a2, c3, a4));
          const double* ldir = vl.ptr(generate_hash_key(c1, a4, c3, a2));
          const double* lex = vl.ptr(generate_hash_key(c1, a2, c3, a4));
          for (size_t j3 = 0; j3 < n3; ++j3) {
            double* tdst = tmat.data() + (b3 + j3) * mdim;
            double* ldst = lmat.data() + (b3 + j3) * mdim;
            for (size_t j4 = 0; j4 < n4; ++j4) {
              for (size_t j2 = 0; j2 < n2; ++j2) {
                double* td = tdst + n1 * (j2 + n2 * j4);
                double* ld = ldst + n1 * (j2 + n2 * j4);
                const double* tsrc = tp + n1 * (j2 + n2 * (j3 + n3 * j4));
                const double* l1 = ldir + n1 * (j4 + n4 * (j3 + n3 * j2));
                const double* l2p = lex + n1 * (j2 + n2 * (j3 + n3 * j4));
#ifdef _OPENMP
                #pragma omp simd
#endif
                for (size_t j1 = 0; j1 < n1; ++j1) {
                  td[j1] = tsrc[j1];
                  ld[j1] = 8.0 * l1[j1] - 16.0 * l2p[j1];
                }
              }
            }
          }
        }
        dgemm_("T", "N", static_cast<int>(nc), static_cast<int>(nc), static_cast<int>(mdim),
               1.0, lmat.data(), static_cast<int>(mdim),
               tmat.data(), static_cast<int>(mdim),
               1.0, loc_acc.data(), static_cast<int>(nc));
      }
#ifdef _OPENMP
      #pragma omp critical
#endif
      {
        for (size_t i = 0; i < nc * nc; ++i) acc_all[i] += loc_acc[i];
      }
#ifdef HAVE_MKL_H
      mkl_set_num_threads_local(old_mkl);
#endif
    }

    const LocalTensorMutView vout(*out_);
    std::vector<double> blk;
    for (const auto& c3 : rc) {
      const size_t n3 = c3.size(), b3 = c3.offset() - coff;
      for (const auto& c5 : rc) {
        const size_t n5 = c5.size(), b5 = c5.offset() - coff;
        blk.resize(n5 * n3);
        for (size_t j3 = 0; j3 < n3; ++j3)
          std::copy_n(acc_all.data() + b5 + nc * (b3 + j3), n5, blk.data() + j3 * n5);
        vout.add_block(blk.data(), generate_hash_key(c5, c3));
      }
    }
  }

public:
  FusedDensityI213Task(std::shared_ptr<Tensor> out, std::shared_ptr<const Tensor> t2,
                       std::shared_ptr<const Tensor> l2, const std::array<std::shared_ptr<const IndexRange>, 3>& ranges)
    : out_(std::move(out)), t2_(std::move(t2)), l2_(std::move(l2)), ranges_(ranges) {}
};

// ============================================================================
// D3. FusedDensityI208Task: replaces Task203 + Task204 (scalar dot product, eliminates I209)
//     I208() += sum_{c1, a2, c3, a4} t2(c1, a2, c3, a4) * (-4*l2(c1, a4, c3, a2) + 8*l2(c1, a2, c3, a4))
// ============================================================================
class FusedDensityI208Task final : public Task {
  std::shared_ptr<Tensor> out_;
  std::shared_ptr<const Tensor> t2_, l2_;
  std::array<std::shared_ptr<const IndexRange>, 3> ranges_;

  void compute_() override {
    if (!out_->allocated()) out_->allocate();
    t2_->init();
    l2_->init();
    const auto& rc = *ranges_[0];
    const auto& ra = *ranges_[2];
    struct Tile4 { Index c1, a2, c3, a4; };
    std::vector<Tile4> tiles;
    for (const auto& a4 : ra)
      for (const auto& c3 : rc)
        for (const auto& a2 : ra)
          for (const auto& c1 : rc)
            tiles.push_back(Tile4{c1, a2, c3, a4});

    const LocalTensorView vt(*t2_);
    const LocalTensorView vl(*l2_);
    double total = 0.0;
    const int nth = static_cast<int>(resources__->max_num_threads());
#ifdef _OPENMP
    #pragma omp parallel for num_threads(nth) schedule(dynamic, 1) reduction(+:total) if(tiles.size() >= 4 && nth > 1 && !omp_in_parallel())
#endif
    for (size_t idx = 0; idx < tiles.size(); ++idx) {
      const Index& c1 = tiles[idx].c1;
      const Index& a2 = tiles[idx].a2;
      const Index& c3 = tiles[idx].c3;
      const Index& a4 = tiles[idx].a4;
      const size_t n1 = c1.size(), n2 = a2.size(), n3 = c3.size(), n4 = a4.size();
      const double* tp = vt.ptr(generate_hash_key(c1, a2, c3, a4));
      const double* ldir = vl.ptr(generate_hash_key(c1, a4, c3, a2));
      const double* lex = vl.ptr(generate_hash_key(c1, a2, c3, a4));
      double s = 0.0;
      for (size_t j4 = 0; j4 < n4; ++j4) {
        for (size_t j3 = 0; j3 < n3; ++j3) {
          for (size_t j2 = 0; j2 < n2; ++j2) {
            const double* tcol = tp + n1 * (j2 + n2 * (j3 + n3 * j4));
            const double* ecol = lex + n1 * (j2 + n2 * (j3 + n3 * j4));
            const double* dcol = ldir + n1 * (j4 + n4 * (j3 + n3 * j2));
            for (size_t j1 = 0; j1 < n1; ++j1)
              s += tcol[j1] * (-4.0 * dcol[j1] + 8.0 * ecol[j1]);
          }
        }
      }
      total += s;
    }
    const LocalTensorMutView vout(*out_);
    vout.add_block(&total, generate_hash_key());
  }

public:
  FusedDensityI208Task(std::shared_ptr<Tensor> out, std::shared_ptr<const Tensor> t2,
                       std::shared_ptr<const Tensor> l2, const std::array<std::shared_ptr<const IndexRange>, 3>& ranges)
    : out_(std::move(out)), t2_(std::move(t2)), l2_(std::move(l2)), ranges_(ranges) {}
};

// ============================================================================
// D4. FusedAibjCacx2IdxTask: generic zero-copy kernel for BOTH:
//   - FusedDensityI79 (out(a4, x0) = sum_{c1,c3,a2} t2(c1,a2,c3,x0) * (-2*l2(c1,a4,c3,a2) + 4*l2(c1,a2,c3,a4)))
//   - FusedDeciI426   (out(x0, a4) = sum_{c1,c3,a2} l2(c1,a2,c3,x0) * (-2*t2(c1,a4,c3,a2) + 4*t2(c1,a2,c3,a4)))
// ============================================================================
template<bool OutIsXA>
class FusedAibjCacx2IdxTask final : public Task {
  std::shared_ptr<Tensor> out_;
  std::shared_ptr<const Tensor> cacx_, caca_;
  std::array<std::shared_ptr<const IndexRange>, 3> ranges_;
  double c_dir_, c_ex_;

  void compute_() override {
    if (!out_->allocated()) out_->allocate();
    cacx_->init();
    caca_->init();
    const auto& rc = *ranges_[0];
    const auto& rx = *ranges_[1];
    const auto& ra = *ranges_[2];
    const size_t nx = static_cast<size_t>(rx.size());
    const size_t nv = static_cast<size_t>(ra.size());
    const size_t xoff = rx.front().offset();
    const size_t aoff = ra.front().offset();

    struct Tile3 { Index c1, c3, a2; };
    std::vector<Tile3> tiles;
    for (const auto& a2 : ra)
      for (const auto& c3 : rc)
        for (const auto& c1 : rc)
          tiles.push_back(Tile3{c1, c3, a2});

    const LocalTensorView v1(*cacx_);
    const LocalTensorView v2(*caca_);
    std::vector<double> acc_all(nx * nv, 0.0); // stored (a4, x0) if !OutIsXA else (x0, a4)
    const int nth = static_cast<int>(resources__->max_num_threads());
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth) if(tiles.size() >= 2 && nth > 1 && !omp_in_parallel())
#endif
    {
#ifdef HAVE_MKL_H
      const int old_mkl = mkl_set_num_threads_local(1);
#endif
      std::vector<double> loc_acc(nx * nv, 0.0);
      std::vector<double> m_x, m_a;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t idx = 0; idx < tiles.size(); ++idx) {
        const Index& c1 = tiles[idx].c1;
        const Index& c3 = tiles[idx].c3;
        const Index& a2 = tiles[idx].a2;
        const size_t n1 = c1.size(), n3 = c3.size(), n2 = a2.size();
        const size_t mdim = n1 * n2 * n3;
        if (m_x.size() < mdim * nx) m_x.resize(mdim * nx);
        if (m_a.size() < mdim * nv) m_a.resize(mdim * nv);

        for (const auto& x0 : rx) {
          const size_t nx0 = x0.size(), bx0 = x0.offset() - xoff;
          const double* p = v1.ptr(generate_hash_key(c1, a2, c3, x0));
          std::copy_n(p, mdim * nx0, m_x.data() + bx0 * mdim);
        }
        for (const auto& a4 : ra) {
          const size_t n4 = a4.size(), b4 = a4.offset() - aoff;
          const double* pdir = v2.ptr(generate_hash_key(c1, a4, c3, a2));
          const double* pex = v2.ptr(generate_hash_key(c1, a2, c3, a4));
          for (size_t j4 = 0; j4 < n4; ++j4) {
            double* dst = m_a.data() + (b4 + j4) * mdim;
            const double* ep = pex + j4 * mdim;
            for (size_t j3 = 0; j3 < n3; ++j3) {
              for (size_t j2 = 0; j2 < n2; ++j2) {
                double* dcol = dst + n1 * (j2 + n2 * j3);
                const double* ecol = ep + n1 * (j2 + n2 * j3);
                const double* dptr = pdir + n1 * (j4 + n4 * (j3 + n3 * j2));
#ifdef _OPENMP
                #pragma omp simd
#endif
                for (size_t j1 = 0; j1 < n1; ++j1)
                  dcol[j1] = c_dir_ * dptr[j1] + c_ex_ * ecol[j1];
              }
            }
          }
        }
        if (OutIsXA) {
          // (x0, a4) = m_x^T * m_a
          dgemm_("T", "N", static_cast<int>(nx), static_cast<int>(nv), static_cast<int>(mdim),
                 1.0, m_x.data(), static_cast<int>(mdim), m_a.data(), static_cast<int>(mdim),
                 1.0, loc_acc.data(), static_cast<int>(nx));
        } else {
          // (a4, x0) = m_a^T * m_x
          dgemm_("T", "N", static_cast<int>(nv), static_cast<int>(nx), static_cast<int>(mdim),
                 1.0, m_a.data(), static_cast<int>(mdim), m_x.data(), static_cast<int>(mdim),
                 1.0, loc_acc.data(), static_cast<int>(nv));
        }
      }
#ifdef _OPENMP
      #pragma omp critical
#endif
      {
        for (size_t i = 0; i < nx * nv; ++i) acc_all[i] += loc_acc[i];
      }
#ifdef HAVE_MKL_H
      mkl_set_num_threads_local(old_mkl);
#endif
    }

    const LocalTensorMutView vout(*out_);
    std::vector<double> blk;
    if (OutIsXA) {
      for (const auto& a4 : ra) {
        const size_t n4 = a4.size(), b4 = a4.offset() - aoff;
        for (const auto& x0 : rx) {
          const size_t nx0 = x0.size(), bx0 = x0.offset() - xoff;
          blk.resize(nx0 * n4);
          for (size_t j4 = 0; j4 < n4; ++j4)
            std::copy_n(acc_all.data() + bx0 + nx * (b4 + j4), nx0, blk.data() + j4 * nx0);
          vout.add_block(blk.data(), generate_hash_key(x0, a4));
        }
      }
    } else {
      for (const auto& x0 : rx) {
        const size_t nx0 = x0.size(), bx0 = x0.offset() - xoff;
        for (const auto& a4 : ra) {
          const size_t n4 = a4.size(), b4 = a4.offset() - aoff;
          blk.resize(n4 * nx0);
          for (size_t jx = 0; jx < nx0; ++jx)
            std::copy_n(acc_all.data() + b4 + nv * (bx0 + jx), n4, blk.data() + jx * n4);
          vout.add_block(blk.data(), generate_hash_key(a4, x0));
        }
      }
    }
  }

public:
  FusedAibjCacx2IdxTask(std::shared_ptr<Tensor> out, std::shared_ptr<const Tensor> cacx,
                        std::shared_ptr<const Tensor> caca, const std::array<std::shared_ptr<const IndexRange>, 3>& ranges,
                        double c_dir, double c_ex)
    : out_(std::move(out)), cacx_(std::move(cacx)), caca_(std::move(caca)),
      ranges_(ranges), c_dir_(c_dir), c_ex_(c_ex) {}
};

// ============================================================================
// D5. FusedAibjArbi2IdxTask: generic zero-copy kernel for THREE top hotspots!
//   - FusedDensityI246 (Mode=0, out(c4, x0) = sum_{a1,c2,a3} t2(x0,a1,c2,a3)*(-4*l2(c2,a3,c4,a1)+2*l2(c2,a1,c4,a3)))
//   - FusedDeciI647    (Mode=1, out(x0, c4) = sum_{a1,c2,a3} l2(x0,a1,c2,a3)*(-4*t2(c2,a3,c4,a1)+2*t2(c2,a1,c4,a3)))
//   - FusedDeciI615    (Mode=2, out(c3, x1) = sum_{c1,a2,a4} l2(c1,a2,c3,a4)*(-4*t2(x1,a4,c1,a2)+2*t2(x1,a2,c1,a4)))
//     Notice Mode=2 is mathematically IDENTICAL to Mode=0 under relabeling (a1=a2, c2=c1, a3=a4, c4=c3, x0=x1)
//     because swapping (a1, a3) in xaca == swapping (a1, a3) in caca!!
// ============================================================================
template<bool OutIsXC>
class FusedAibjArbi2IdxTask final : public Task {
  std::shared_ptr<Tensor> out_;
  std::shared_ptr<const Tensor> xaca_, caca_;
  std::array<std::shared_ptr<const IndexRange>, 3> ranges_;
  double c_dir_, c_ex_;

  void compute_() override {
    if (!out_->allocated()) out_->allocate();
    xaca_->init();
    caca_->init();
    const auto& rc = *ranges_[0];
    const auto& rx = *ranges_[1];
    const auto& ra = *ranges_[2];
    const size_t nc = static_cast<size_t>(rc.size());
    const size_t nx = static_cast<size_t>(rx.size());
    const size_t coff = rc.front().offset();
    const size_t xoff = rx.front().offset();

    struct Tile3 { Index c2, a1, a3; };
    std::vector<Tile3> tiles;
    tiles.reserve(rc.nblock() * ra.nblock() * ra.nblock());
    for (const auto& a3 : ra)
      for (const auto& a1 : ra)
        for (const auto& c2 : rc)
          tiles.push_back(Tile3{c2, a1, a3});

    const LocalTensorView vx(*xaca_);
    const LocalTensorView vc(*caca_);
    std::vector<double> acc_all(nc * nx, 0.0);
    const int nth = static_cast<int>(resources__->max_num_threads());
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth) if(tiles.size() >= 2 && nth > 1 && !omp_in_parallel())
#endif
    {
#ifdef HAVE_MKL_H
      const int old_mkl = mkl_set_num_threads_local(1);
#endif
      std::vector<double> loc_acc(nc * nx, 0.0);
      std::vector<double> m_x, m_c;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t idx = 0; idx < tiles.size(); ++idx) {
        const Index& c2 = tiles[idx].c2;
        const Index& a1 = tiles[idx].a1;
        const Index& a3 = tiles[idx].a3;
        const size_t n2 = c2.size(), n1 = a1.size(), n3 = a3.size();
        const size_t mdim = n2 * n1 * n3;
        if (m_x.size() < mdim * nx) m_x.resize(mdim * nx);
        if (m_c.size() < mdim * nc) m_c.resize(mdim * nc);

        // Pack m_x((c2, a1, a3), x0) from xaca(x0, a1, c2, a3)
        for (const auto& x0 : rx) {
          const size_t nx0 = x0.size(), bx0 = x0.offset() - xoff;
          const double* xp = vx.ptr(generate_hash_key(x0, a1, c2, a3));
          for (size_t j3 = 0; j3 < n3; ++j3) {
            for (size_t j2 = 0; j2 < n2; ++j2) {
              for (size_t j1 = 0; j1 < n1; ++j1) {
                const double* sp = xp + nx0 * (j1 + n1 * (j2 + n2 * j3));
                const size_t row = j2 + n2 * (j1 + n1 * j3);
                for (size_t jx = 0; jx < nx0; ++jx)
                  m_x[row + mdim * (bx0 + jx)] = sp[jx];
              }
            }
          }
        }
        // Pack m_c((c2, a1, a3), c4) = c_dir * caca(c2, a3, c4, a1) + c_ex * caca(c2, a1, c4, a3)
        for (const auto& c4 : rc) {
          const size_t n4 = c4.size(), b4 = c4.offset() - coff;
          const double* pdir = vc.ptr(generate_hash_key(c2, a3, c4, a1));
          const double* pex = vc.ptr(generate_hash_key(c2, a1, c4, a3));
          for (size_t j4 = 0; j4 < n4; ++j4) {
            double* dst = m_c.data() + (b4 + j4) * mdim;
            for (size_t j3 = 0; j3 < n3; ++j3) {
              for (size_t j1 = 0; j1 < n1; ++j1) {
                double* dcol = dst + n2 * (j1 + n1 * j3);
                const double* dp = pdir + n2 * (j3 + n3 * (j4 + n4 * j1));
                const double* ep = pex + n2 * (j1 + n1 * (j4 + n4 * j3));
#ifdef _OPENMP
                #pragma omp simd
#endif
                for (size_t j2 = 0; j2 < n2; ++j2)
                  dcol[j2] = c_dir_ * dp[j2] + c_ex_ * ep[j2];
              }
            }
          }
        }
        if (OutIsXC) {
          dgemm_("T", "N", static_cast<int>(nx), static_cast<int>(nc), static_cast<int>(mdim),
                 1.0, m_x.data(), static_cast<int>(mdim), m_c.data(), static_cast<int>(mdim),
                 1.0, loc_acc.data(), static_cast<int>(nx));
        } else {
          dgemm_("T", "N", static_cast<int>(nc), static_cast<int>(nx), static_cast<int>(mdim),
                 1.0, m_c.data(), static_cast<int>(mdim), m_x.data(), static_cast<int>(mdim),
                 1.0, loc_acc.data(), static_cast<int>(nc));
        }
      }
#ifdef _OPENMP
      #pragma omp critical
#endif
      {
        for (size_t i = 0; i < nc * nx; ++i) acc_all[i] += loc_acc[i];
      }
#ifdef HAVE_MKL_H
      mkl_set_num_threads_local(old_mkl);
#endif
    }

    const LocalTensorMutView vout(*out_);
    std::vector<double> blk;
    if (OutIsXC) {
      for (const auto& c4 : rc) {
        const size_t n4 = c4.size(), b4 = c4.offset() - coff;
        for (const auto& x0 : rx) {
          const size_t nx0 = x0.size(), bx0 = x0.offset() - xoff;
          blk.resize(nx0 * n4);
          for (size_t j4 = 0; j4 < n4; ++j4)
            std::copy_n(acc_all.data() + bx0 + nx * (b4 + j4), nx0, blk.data() + j4 * nx0);
          vout.add_block(blk.data(), generate_hash_key(x0, c4));
        }
      }
    } else {
      for (const auto& x0 : rx) {
        const size_t nx0 = x0.size(), bx0 = x0.offset() - xoff;
        for (const auto& c4 : rc) {
          const size_t n4 = c4.size(), b4 = c4.offset() - coff;
          blk.resize(n4 * nx0);
          for (size_t jx = 0; jx < nx0; ++jx)
            std::copy_n(acc_all.data() + b4 + nc * (bx0 + jx), n4, blk.data() + jx * n4);
          vout.add_block(blk.data(), generate_hash_key(c4, x0));
        }
      }
    }
  }

public:
  FusedAibjArbi2IdxTask(std::shared_ptr<Tensor> out, std::shared_ptr<const Tensor> xaca,
                        std::shared_ptr<const Tensor> caca, const std::array<std::shared_ptr<const IndexRange>, 3>& ranges,
                        double c_dir, double c_ex)
    : out_(std::move(out)), xaca_(std::move(xaca)), caca_(std::move(caca)),
      ranges_(ranges), c_dir_(c_dir), c_ex_(c_ex) {}
};

// ============================================================================
// C1. FusedDeciI503Task: replaces Task381 + Task382 (eliminates 95.6 MB I535)
//     I503(x3, a2, x2, c1) += sum_{a3} f1(a3, x2) * (2*t2(x3, a3, c1, a2) - t2(x3, a2, c1, a3))
// ============================================================================
class FusedDeciI503Task final : public Task {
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

    struct Tile4 { Index x3, a2, x2, c1; };
    std::vector<Tile4> tiles;
    for (const auto& c1 : rc)
      for (const auto& x2 : rx)
        for (const auto& a2 : ra)
          for (const auto& x3 : rx)
            if (out_->is_local(x3, a2, x2, c1))
              tiles.push_back(Tile4{x3, a2, x2, c1});

    const LocalTensorView vt(*t2_);
    const LocalTensorMutView vout(*out_);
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
        const Index& a2 = tiles[idx].a2;
        const Index& x2 = tiles[idx].x2;
        const Index& c1 = tiles[idx].c1;
        const size_t nx3 = x3.size(), na2 = a2.size(), nx2 = x2.size(), nc1 = c1.size();
        const size_t mdim = nx3 * na2 * nc1;
        double* tmp = ws.ensure(ws.b4, mdim * nx2);
        std::fill_n(tmp, mdim * nx2, 0.0);

        for (const auto& a3 : ra) {
          const size_t na3 = a3.size();
          const double* tdir = vt.ptr(generate_hash_key(x3, a3, c1, a2));
          const double* tex = vt.ptr(generate_hash_key(x3, a2, c1, a3));
          double* tlin = ws.ensure(ws.b0, mdim * na3);
          double* fblk = ws.ensure(ws.b1, na3 * nx2);
          extract_submat2(f_ax, a3, x2, fblk);
          for (size_t j3 = 0; j3 < na3; ++j3) {
            for (size_t j1 = 0; j1 < nc1; ++j1) {
              for (size_t j2 = 0; j2 < na2; ++j2) {
                double* dst = tlin + nx3 * (j2 + na2 * (j1 + nc1 * j3));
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
                 1.0, tmp, static_cast<int>(mdim));
        }
        // Permute tmp(x3, a2, c1, x2) -> obuf(x3, a2, x2, c1)
        double* obuf = ws.ensure(ws.obuf, mdim * nx2);
        const size_t n32 = nx3 * na2;
        for (size_t j1 = 0; j1 < nc1; ++j1)
          for (size_t jx2 = 0; jx2 < nx2; ++jx2)
            std::copy_n(tmp + n32 * (j1 + nc1 * jx2), n32, obuf + n32 * (jx2 + nx2 * j1));
        vout.add_block(obuf, generate_hash_key(x3, a2, x2, c1));
      }
#ifdef HAVE_MKL_H
      mkl_set_num_threads_local(old_mkl);
#endif
    }
  }

public:
  FusedDeciI503Task(std::shared_ptr<Tensor> out, std::shared_ptr<const Tensor> f1,
                    std::shared_ptr<const Tensor> t2, const std::array<std::shared_ptr<const IndexRange>, 3>& ranges)
    : out_(std::move(out)), f1_(std::move(f1)), t2_(std::move(t2)), ranges_(ranges) {}
};

// ============================================================================
// C2. FusedDeciI661Task: replaces Task414..419 (6 tasks, eliminates 95.6 MB I662/I670/I678)
//     I661(x1, a3, a1, c2) += (eig[c2] - eig[a1] - eig[a3]) * (t2(x1, a3, c2, a1) - 2*t2(x1, a1, c2, a3))
// ============================================================================
class FusedDeciI661Task final : public Task {
  std::shared_ptr<Tensor> out_;
  std::shared_ptr<const Tensor> t2_;
  std::shared_ptr<const DiagFockCacheEntry> fock_;
  std::array<std::shared_ptr<const IndexRange>, 3> ranges_;

  void compute_() override {
    if (!out_->allocated()) out_->allocate();
    t2_->init();
    const auto& rc = *ranges_[0];
    const auto& rx = *ranges_[1];
    const auto& ra = *ranges_[2];
    const double* eig = fock_->eig.data();

    struct Tile4 { Index x1, a3, a1, c2; };
    std::vector<Tile4> tiles;
    for (const auto& c2 : rc)
      for (const auto& a1 : ra)
        for (const auto& a3 : ra)
          for (const auto& x1 : rx)
            if (out_->is_local(x1, a3, a1, c2))
              tiles.push_back(Tile4{x1, a3, a1, c2});

    const LocalTensorView vt(*t2_);
    const LocalTensorMutView vout(*out_);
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
        const Index& x1 = tiles[idx].x1;
        const Index& a3 = tiles[idx].a3;
        const Index& a1 = tiles[idx].a1;
        const Index& c2 = tiles[idx].c2;
        const size_t nx1 = x1.size(), n3 = a3.size(), n1 = a1.size(), n2 = c2.size();
        const size_t oc2 = c2.offset(), oa1 = a1.offset(), oa3 = a3.offset();
        const double* tdir = vt.ptr(generate_hash_key(x1, a3, c2, a1));
        const double* tex = vt.ptr(generate_hash_key(x1, a1, c2, a3));
        double* obuf = ws.ensure(ws.obuf, nx1 * n3 * n1 * n2);
        for (size_t j2 = 0; j2 < n2; ++j2) {
          const double ec2 = eig[oc2 + j2];
          for (size_t j1 = 0; j1 < n1; ++j1) {
            const double ec2_ea1 = ec2 - eig[oa1 + j1];
            for (size_t j3 = 0; j3 < n3; ++j3) {
              const double w = ec2_ea1 - eig[oa3 + j3];
              double* dst = obuf + nx1 * (j3 + n3 * (j1 + n1 * j2));
              const double* dp = tdir + nx1 * (j3 + n3 * (j2 + n2 * j1));
              const double* ep = tex + nx1 * (j1 + n1 * (j2 + n2 * j3));
#ifdef _OPENMP
              #pragma omp simd
#endif
              for (size_t jx = 0; jx < nx1; ++jx)
                dst[jx] = w * (dp[jx] - 2.0 * ep[jx]);
            }
          }
        }
        vout.add_block(obuf, generate_hash_key(x1, a3, a1, c2));
      }
    }
  }

public:
  FusedDeciI661Task(std::shared_ptr<Tensor> out, std::shared_ptr<const Tensor> t2,
                    std::shared_ptr<const DiagFockCacheEntry> fock,
                    const std::array<std::shared_ptr<const IndexRange>, 3>& ranges)
    : out_(std::move(out)), t2_(std::move(t2)), fock_(std::move(fock)), ranges_(ranges) {}
};

// ============================================================================
// C3. FusedDeciI654Task: replaces Task466 + Task467
//     I654(x0, x3) += sum_{a1, c2, a3} l2(x0, a1, c2, a3) * (-t2(x3, a3, c2, a1) + 2*t2(x3, a1, c2, a3))
// ============================================================================
class FusedDeciI654Task final : public Task {
  std::shared_ptr<Tensor> out_;
  std::shared_ptr<const Tensor> t2_, l2_;
  std::array<std::shared_ptr<const IndexRange>, 3> ranges_;

  void compute_() override {
    if (!out_->allocated()) out_->allocate();
    t2_->init();
    l2_->init();
    const auto& rc = *ranges_[0];
    const auto& rx = *ranges_[1];
    const auto& ra = *ranges_[2];
    const size_t nx = static_cast<size_t>(rx.size());
    const size_t xoff = rx.front().offset();

    struct Tile3 { Index c2, a1, a3; };
    std::vector<Tile3> tiles;
    for (const auto& a3 : ra)
      for (const auto& a1 : ra)
        for (const auto& c2 : rc)
          tiles.push_back(Tile3{c2, a1, a3});

    const LocalTensorView vt(*t2_);
    const LocalTensorView vl(*l2_);
    std::vector<double> acc_all(nx * nx, 0.0);
    const int nth = static_cast<int>(resources__->max_num_threads());
#ifdef _OPENMP
    #pragma omp parallel num_threads(nth) if(tiles.size() >= 2 && nth > 1 && !omp_in_parallel())
#endif
    {
#ifdef HAVE_MKL_H
      const int old_mkl = mkl_set_num_threads_local(1);
#endif
      std::vector<double> loc_acc(nx * nx, 0.0);
      std::vector<double> ml, mt;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t idx = 0; idx < tiles.size(); ++idx) {
        const Index& c2 = tiles[idx].c2;
        const Index& a1 = tiles[idx].a1;
        const Index& a3 = tiles[idx].a3;
        const size_t n2 = c2.size(), n1 = a1.size(), n3 = a3.size();
        const size_t mdim = n1 * n2 * n3;
        if (ml.size() < nx * mdim) { ml.resize(nx * mdim); mt.resize(nx * mdim); }

        for (const auto& x0 : rx) {
          const size_t nx0 = x0.size(), bx0 = x0.offset() - xoff;
          const double* lp = vl.ptr(generate_hash_key(x0, a1, c2, a3));
          const double* tdir = vt.ptr(generate_hash_key(x0, a3, c2, a1));
          const double* tex = vt.ptr(generate_hash_key(x0, a1, c2, a3));
          for (size_t j3 = 0; j3 < n3; ++j3) {
            for (size_t j2 = 0; j2 < n2; ++j2) {
              for (size_t j1 = 0; j1 < n1; ++j1) {
                const size_t col = j1 + n1 * (j2 + n2 * j3);
                const double* lsrc = lp + nx0 * col;
                const double* td = tdir + nx0 * (j3 + n3 * (j2 + n2 * j1));
                const double* te = tex + nx0 * col;
                double* ldst = ml.data() + bx0 + nx * col;
                double* tdst = mt.data() + bx0 + nx * col;
#ifdef _OPENMP
                #pragma omp simd
#endif
                for (size_t jx = 0; jx < nx0; ++jx) {
                  ldst[jx] = lsrc[jx];
                  tdst[jx] = -td[jx] + 2.0 * te[jx];
                }
              }
            }
          }
        }
        // loc_acc(x0, x3) += ml(x0, mdim) * mt(x3, mdim)^T
        dgemm_("N", "T", static_cast<int>(nx), static_cast<int>(nx), static_cast<int>(mdim),
               1.0, ml.data(), static_cast<int>(nx), mt.data(), static_cast<int>(nx),
               1.0, loc_acc.data(), static_cast<int>(nx));
      }
#ifdef _OPENMP
      #pragma omp critical
#endif
      {
        for (size_t i = 0; i < nx * nx; ++i) acc_all[i] += loc_acc[i];
      }
#ifdef HAVE_MKL_H
      mkl_set_num_threads_local(old_mkl);
#endif
    }

    const LocalTensorMutView vout(*out_);
    std::vector<double> blk;
    for (const auto& x3 : rx) {
      const size_t nx3 = x3.size(), bx3 = x3.offset() - xoff;
      for (const auto& x0 : rx) {
        const size_t nx0 = x0.size(), bx0 = x0.offset() - xoff;
        blk.resize(nx0 * nx3);
        for (size_t j3 = 0; j3 < nx3; ++j3)
          std::copy_n(acc_all.data() + bx0 + nx * (bx3 + j3), nx0, blk.data() + j3 * nx0);
        vout.add_block(blk.data(), generate_hash_key(x0, x3));
      }
    }
  }

public:
  FusedDeciI654Task(std::shared_ptr<Tensor> out, std::shared_ptr<const Tensor> t2,
                    std::shared_ptr<const Tensor> l2, const std::array<std::shared_ptr<const IndexRange>, 3>& ranges)
    : out_(std::move(out)), t2_(std::move(t2)), l2_(std::move(l2)), ranges_(ranges) {}
};

}  // namespace dagopt
}  // namespace SMITH
}  // namespace bagel

#endif
