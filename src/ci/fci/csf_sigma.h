// Spin-free Hc on real singlet CSFs with the same packed integrals as Knowles-Handy.
#pragma once
#include <bagel_config.h>
#include <src/ci/fci/csf_rdm4.h>
#include <src/ci/fci/mofile.h>
#include <src/util/f77.h>
#ifdef HAVE_MKL_H
#include "mkl_service.h"
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
#include <algorithm>
#include <chrono>
#include <mutex>
#include <vector>

namespace bagel { namespace csf_sigma {

struct ApplyTiming {
  size_t calls = 0;
  double gemm_seconds = 0, reduce_seconds = 0;
};

struct BatchScratch {
  std::vector<double> b;
  std::vector<double> w;
};

namespace detail {
struct ScopedMklLocalOne {
  bool active;
  int prev;
  explicit ScopedMklLocalOne(bool en) : active(en), prev(0) {
#ifdef HAVE_MKL_H
    if (active) prev = mkl_set_num_threads_local(1);
#endif
  }
  ~ScopedMklLocalOne() {
#ifdef HAVE_MKL_H
    if (active) mkl_set_num_threads_local(prev);
#endif
  }
};
}  // namespace detail

class Operator {
  std::shared_ptr<const csf_rdm4::Table> table_;
  csf_rdm4::CSR symmetric_;
  size_t rows_, pairs_;

public:
  explicit Operator(std::shared_ptr<const csf_rdm4::Table> table)
    : table_(table) {
    if (!table_) throw std::invalid_argument("missing CSF excitation table");
    const size_t n = table_->norb();
    rows_ = table_->ncsf();
    pairs_ = n*(n+1)/2;
    const size_t limit = std::numeric_limits<int>::max();
    if (rows_>limit || pairs_>limit || rows_>std::numeric_limits<size_t>::max()/pairs_)
      throw std::length_error("CSF sigma exceeds the supported BLAS or memory extent");

    // S_A=E_pq+E_qp for p<q; a diagonal pair contains E_pp exactly once.
    // Stack the two directed rows. Distinct directions change the spatial
    // occupations in opposite ways and therefore have disjoint source CSFs.
    const auto& ordered=table_->excitations();
    symmetric_.offsets.reserve(pairs_*rows_+1);
    symmetric_.columns.reserve(ordered.columns.size());
    symmetric_.values.reserve(ordered.values.size());
    symmetric_.offsets.push_back(0);
    auto append = [&](size_t row) {
      const auto a=ordered.offsets[row], b=ordered.offsets[row+1];
      symmetric_.columns.insert(symmetric_.columns.end(),ordered.columns.begin()+a,ordered.columns.begin()+b);
      symmetric_.values.insert(symmetric_.values.end(),ordered.values.begin()+a,ordered.values.begin()+b);
    };
    for (size_t q=0;q<n;++q)
      for (size_t p=0;p<=q;++p)
        for (size_t r=0;r<rows_;++r) {
          append((p+n*q)*rows_+r);
          if (p!=q) append((q+n*p)*rows_+r);
          symmetric_.offsets.push_back(symmetric_.values.size());
        }
  }

  double project(const double* det, std::vector<double>& c) const { return table_->project(det,c); }
  void expand(const std::vector<double>& c, double* det) const {
    if (c.size()!=rows_) throw std::invalid_argument("incorrect CSF expansion size");
    table_->expand(c.data(),det);
  }

  // B is a column-major rows x pairs matrix. The reference-state B may
  // be retained across changes in Htilde. A changing trial may reuse B
  // formed by projecting its ordered excitation columns for the density.
  void prepare(const std::vector<double>& c, std::vector<double>& b) const {
    if (c.size()!=rows_) throw std::invalid_argument("incorrect CSF input size");
    b.resize(rows_*pairs_);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (!omp_in_parallel() && rows_*pairs_>=16384)
#endif
    for (size_t r=0;r<b.size();++r) b[r]=symmetric_.dot(r,c.data());
  }

  // MOFile has already subtracted the normal-order contraction from h.
  // B[:,A]=S_A c, W=0.5 B V, Hc=B h + sum_A S_A W[:,A].
  void apply(const std::vector<double>& b, const MOFile& jop,
             std::vector<double>& work, std::vector<double>& sigma, size_t tile=128,
             ApplyTiming* timing=nullptr) const {
    if (tile == 0 || tile > size_t(std::numeric_limits<int>::max()))
      throw std::invalid_argument("invalid CSF sigma row tile");
    if (b.size()!=rows_*pairs_ || jop.hz() || jop.sizeij()!=static_cast<int>(pairs_))
      throw std::invalid_argument("incompatible CSF sigma pairs or integral layout");
    work.resize(b.size());
    sigma.resize(rows_);
    const int nr=static_cast<int>(rows_), np=static_cast<int>(pairs_);
    using Clock = std::chrono::steady_clock;
    const auto start=timing ? Clock::now() : Clock::time_point{};
    dgemm_("N","N",nr,np,np,0.5,b.data(),nr,jop.mo2e_ptr(),np,0.0,work.data(),nr);
    const auto after_gemm=timing ? Clock::now() : Clock::time_point{};
    const double* h=jop.mo1e_ptr();
    // Each tile owns a contiguous segment of sigma throughout the reduction.
    // Tiling preserves contiguous pair columns in B, W and CSR row pointers.
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) if (!omp_in_parallel() && rows_*pairs_>=16384)
#endif
    for (size_t first=0;first<rows_;first+=tile) {
      const size_t last=std::min(first+tile,rows_);
      std::fill(sigma.begin()+first,sigma.begin()+last,0.0);
      for (size_t a=0;a<pairs_;++a) {
        const size_t base=a*rows_;
        const double* w=work.data()+base;
        const double* v=b.data()+base;
        const double coeff=h[a];
        for (size_t r=first;r<last;++r)
          sigma[r]+=coeff*v[r]+symmetric_.dot(base+r,w);
      }
    }
    if (timing) {
      ++timing->calls;
      timing->gemm_seconds+=std::chrono::duration<double>(after_gemm-start).count();
      timing->reduce_seconds+=std::chrono::duration<double>(Clock::now()-after_gemm).count();
    }
  }

  // Flat-OpenMP batched multi-root H*c for Davidson and final residual audits.
  // Preserves exact ascending pair summation order per output CSF row tile.
  void apply_batch(const MOFile& jop,
                   const std::vector<const double*>& trials,
                   const std::vector<double*>& sigmas,
                   BatchScratch& scratch,
                   size_t tile = 128) const {
    if (trials.size() != sigmas.size())
      throw std::invalid_argument("CSF sigma apply_batch trial/sigma count mismatch");
    if (trials.empty()) return;
    if (tile == 0 || tile > size_t(std::numeric_limits<int>::max()))
      throw std::invalid_argument("invalid CSF sigma row tile");
    if (jop.hz() || jop.sizeij() != static_cast<int>(pairs_))
      throw std::invalid_argument("incompatible CSF sigma pairs or integral layout");

    const size_t rp = rows_ * pairs_;
    const size_t bytes_per_root = std::max<size_t>(1, 16 * rp);
    const size_t max_batch = std::max<size_t>(1, (256ULL * 1024 * 1024) / bytes_per_root);
    const int nr = static_cast<int>(rows_);
    const int np = static_cast<int>(pairs_);
    const double* v_ptr = jop.mo2e_ptr();
    const double* h_ptr = jop.mo1e_ptr();
    const size_t gemm_panel = 256;
    const size_t n_gemm_panels = (rows_ + gemm_panel - 1) / gemm_panel;
    const size_t n_reduce_tiles = (rows_ + tile - 1) / tile;

    for (size_t b0 = 0; b0 < trials.size(); b0 += max_batch) {
      const size_t nb = std::min(max_batch, trials.size() - b0);
      const size_t total_rp = nb * rp;
      scratch.b.resize(total_rp);
      scratch.w.resize(total_rp);

      const bool do_omp = (total_rp >= 16384);
#ifdef _OPENMP
      #pragma omp parallel if (do_omp && !omp_in_parallel())
#endif
      {
        // Phase 1: B_root[r] = S_A c_root
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (size_t idx = 0; idx < total_rp; ++idx) {
          const size_t loc = idx / rp;
          const size_t r = idx % rp;
          scratch.b[idx] = symmetric_.dot(r, trials[b0 + loc]);
        }

        // Phase 2: W_root = 0.5 * B_root * V, tiled across (root, row_panel) with local 1-thread MKL
        {
#ifdef _OPENMP
          detail::ScopedMklLocalOne mkl_guard(omp_in_parallel());
          #pragma omp for schedule(static)
#endif
          for (size_t pidx = 0; pidx < nb * n_gemm_panels; ++pidx) {
            const size_t loc = pidx / n_gemm_panels;
            const size_t panel = pidx % n_gemm_panels;
            const size_t row0 = panel * gemm_panel;
            const int count = static_cast<int>(std::min(gemm_panel, rows_ - row0));
            const double* b_ptr = scratch.b.data() + loc * rp + row0;
            double* w_ptr = scratch.w.data() + loc * rp + row0;
            dgemm_("N", "N", count, np, np, 0.5, b_ptr, nr, v_ptr, np, 0.0, w_ptr, nr);
          }
        }

        // Phase 3: sigma_root[r] = sum_A (h[A]*B[r,A] + (S_A W[:,A])[r]) in exact ascending pair order
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (size_t tidx = 0; tidx < nb * n_reduce_tiles; ++tidx) {
          const size_t loc = tidx / n_reduce_tiles;
          const size_t t = tidx % n_reduce_tiles;
          const size_t first = t * tile;
          const size_t last = std::min(first + tile, rows_);
          double* out = sigmas[b0 + loc];
          std::fill(out + first, out + last, 0.0);
          const double* b_root = scratch.b.data() + loc * rp;
          const double* w_root = scratch.w.data() + loc * rp;
          for (size_t a = 0; a < pairs_; ++a) {
            const size_t base = a * rows_;
            const double* w_col = w_root + base;
            const double* b_col = b_root + base;
            const double coeff = h_ptr[a];
            for (size_t r = first; r < last; ++r)
              out[r] += coeff * b_col[r] + symmetric_.dot(base + r, w_col);
          }
        }
      }
    }
  }
};

// Thread-safe cache of immutable symmetric CSR Operator keyed by excitation table lifetime.
inline std::shared_ptr<const Operator> cached_operator(std::shared_ptr<const csf_rdm4::Table> table) {
  if (!table) throw std::invalid_argument("missing CSF excitation table");
  struct Entry {
    std::weak_ptr<const csf_rdm4::Table> key;
    std::shared_ptr<const Operator> op;
  };
  static std::mutex mu;
  static std::vector<Entry> cache;
  {
    std::lock_guard<std::mutex> lock(mu);
    for (auto it = cache.begin(); it != cache.end(); ) {
      auto locked = it->key.lock();
      if (!locked) {
        it = cache.erase(it);
      } else if (locked.get() == table.get()) {
        return it->op;
      } else {
        ++it;
      }
    }
  }
  auto created = std::make_shared<Operator>(table);
  {
    std::lock_guard<std::mutex> lock(mu);
    for (const auto& e : cache) {
      auto locked = e.key.lock();
      if (locked && locked.get() == table.get()) return e.op;
    }
    if (cache.size() >= 8) cache.erase(cache.begin());
    cache.push_back(Entry{table, created});
  }
  return created;
}
} }
