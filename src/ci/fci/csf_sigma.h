// Spin-free Hc on real singlet CSFs with the same packed integrals as Knowles-Handy.
#pragma once
#include <bagel_config.h>
#include <src/ci/fci/csf_rdm4.h>
#include <src/ci/fci/mofile.h>
#include <src/util/f77.h>
#include <src/util/parallel/thread_budget.h>
#ifdef HAVE_MKL_H
#include "mkl_service.h"
#endif
#ifdef _OPENMP
#include <omp.h>
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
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

  size_t rows() const { return rows_; }
  size_t pairs() const { return pairs_; }

  // B is a column-major rows x pairs matrix. The reference-state B may
  // be retained across changes in Htilde. A changing trial may reuse B
  // formed by projecting its ordered excitation columns for the density.
  void prepare(const double* c, std::vector<double>& b) const {
    b.resize(rows_*pairs_);
    const int wt = ::bagel::thread_budget::worker_threads();
#ifdef _OPENMP
    #pragma omp parallel for schedule(static, 256) num_threads(wt) if (wt > 1 && rows_*pairs_>=16384)
#endif
    for (size_t r=0;r<b.size();++r) b[r]=symmetric_.dot(r,c);
  }

  void prepare(const std::vector<double>& c, std::vector<double>& b) const {
    if (c.size()!=rows_) throw std::invalid_argument("incorrect CSF input size");
    prepare(c.data(), b);
  }

  // Raw integral pointers version: B[:,A]=S_A c, W=0.5 B V, Hc=B h + sum_A S_A W[:,A].
  void apply_raw(const std::vector<double>& b, const double* h, const double* v_ptr,
                 std::vector<double>& work, double* sigma, size_t tile=128,
                 ApplyTiming* timing=nullptr) const {
    if (tile == 0 || tile > size_t(std::numeric_limits<int>::max()))
      throw std::invalid_argument("invalid CSF sigma row tile");
    if (b.size()!=rows_*pairs_)
      throw std::invalid_argument("incompatible CSF sigma pairs size");
    work.resize(b.size());
    const int nr=static_cast<int>(rows_), np=static_cast<int>(pairs_);
    using Clock = std::chrono::steady_clock;
    const auto start=timing ? Clock::now() : Clock::time_point{};
    dgemm_("N","N",nr,np,np,0.5,b.data(),nr,v_ptr,np,0.0,work.data(),nr);
    const auto after_gemm=timing ? Clock::now() : Clock::time_point{};
    const int wt = ::bagel::thread_budget::worker_threads();
    // Each tile owns a contiguous segment of sigma throughout the reduction.
    // Tiling preserves contiguous pair columns in B, W and CSR row pointers.
    const size_t n_tiles = (rows_ + tile - 1) / tile;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(wt) if (wt > 1 && rows_*pairs_>=16384)
#endif
    for (size_t tidx=0; tidx<n_tiles; ++tidx) {
      const size_t first = tidx * tile;
      const size_t last = std::min(first + tile, rows_);
      std::fill(sigma+first, sigma+last, 0.0);
      for (size_t a=0; a<pairs_; ++a) {
        const size_t base=a*rows_;
        const double* w=work.data()+base;
        const double* bv=b.data()+base;
        const double coeff=h[a];
        for (size_t r=first; r<last; ++r)
          sigma[r]+=coeff*bv[r]+symmetric_.dot(base+r,w);
      }
    }
    if (timing) {
      ++timing->calls;
      timing->gemm_seconds+=std::chrono::duration<double>(after_gemm-start).count();
      timing->reduce_seconds+=std::chrono::duration<double>(Clock::now()-after_gemm).count();
    }
  }

  // Add sum_A S_A * work[:, A] into existing sigma (no zeroing, no dgemm/B*h).
  void add_reduce_raw(const std::vector<double>& work, double* sigma,
                      size_t tile = 128, double* reduce_seconds = nullptr) const {
    if (tile == 0 || tile > size_t(std::numeric_limits<int>::max()))
      throw std::invalid_argument("invalid CSF sigma row tile");
    if (work.size() != rows_ * pairs_)
      throw std::invalid_argument("incompatible CSF sigma work size");
    using Clock = std::chrono::steady_clock;
    const auto start = reduce_seconds ? Clock::now() : Clock::time_point{};
    const int wt = ::bagel::thread_budget::worker_threads();
    const size_t n_tiles = (rows_ + tile - 1) / tile;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(wt) if (wt > 1 && rows_ * pairs_ >= 16384)
#endif
    for (size_t tidx = 0; tidx < n_tiles; ++tidx) {
      const size_t first = tidx * tile;
      const size_t last = std::min<size_t>(first + tile, rows_);
      for (size_t a = 0; a < pairs_; ++a) {
        const size_t base = a * rows_;
        const double* w = work.data() + base;
        for (size_t r = first; r < last; ++r)
          sigma[r] += symmetric_.dot(base + r, w);
      }
    }
    if (reduce_seconds)
      *reduce_seconds += std::chrono::duration<double>(Clock::now() - start).count();
  }

  // MOFile has already subtracted the normal-order contraction from h.
  // B[:,A]=S_A c, W=0.5 B V, Hc=B h + sum_A S_A W[:,A].
  void apply(const std::vector<double>& b, const MOFile& jop,
             std::vector<double>& work, std::vector<double>& sigma, size_t tile=128,
             ApplyTiming* timing=nullptr) const {
    if (jop.hz() || jop.sizeij()!=static_cast<int>(pairs_))
      throw std::invalid_argument("incompatible CSF sigma pairs or integral layout");
    sigma.resize(rows_);
    apply_raw(b, jop.mo1e_ptr(), jop.mo2e_ptr(), work, sigma.data(), tile, timing);
  }

  // L3-resident team-parallel multi-root H*c for Davidson, residual audits, and coupled CI CG.
  // Keeps total private (b + w) working set <= 28 MiB so the shared symmetric CSR table stays
  // L3-resident (zero L3 thrash!), requires inner >= 8 on large active spaces (zero nested
  // overhead at <=16c, 2x12/2x16 at 24/32c), and reuses caller-provided team_scratch (zero mmap!).
  void apply_team_batch_raw(const double* h_ptr, const double* v_ptr,
                            const std::vector<const double*>& trials,
                            const std::vector<double*>& sigmas,
                            size_t tile = 64,
                            std::vector<BatchScratch>* team_scratch = nullptr) const {
    if (trials.size() != sigmas.size())
      throw std::invalid_argument("CSF sigma apply_team_batch trial/sigma count mismatch");
    if (trials.empty()) return;
    const size_t n_roots = trials.size();
    const size_t rp = rows_ * pairs_;
    const int total_p = ::bagel::thread_budget::total_threads();
    bool in_par = false;
#ifdef _OPENMP
    in_par = (omp_in_parallel() != 0);
#endif
    auto run_serial_roots = [&]() {
      BatchScratch local_sc;
      if (team_scratch && team_scratch->empty()) team_scratch->resize(1);
      BatchScratch& sc = team_scratch ? (*team_scratch)[0] : local_sc;
      for (size_t idx = 0; idx < n_roots; ++idx) {
        prepare(trials[idx], sc.b);
        apply_raw(sc.b, h_ptr, v_ptr, sc.w, sigmas[idx], tile);
      }
    };
    if (n_roots == 1 || total_p <= 1 || in_par || rp < 4096) {
      run_serial_roots();
      return;
    }

    // Strict L3-resident team cap (<= 28 MiB private b+w, leaving >=20 MiB L3 for CSR table).
    // For large active spaces (bytes_per_root >= 4 MiB), only split into multiple teams when
    // each team keeps >= 8 threads (avoids 16c nested overhead while unlocking 2x12/2x16 at 24/32c).
    const size_t bytes_per_root = std::max<size_t>(1, 16 * rp);
    const size_t l3_budget = 28ULL * 1024 * 1024;
    const int l3_cap = std::max(1, static_cast<int>(l3_budget / bytes_per_root));
    const int min_inner = (bytes_per_root >= 4ULL * 1024 * 1024) ? 8 : 1;
    const int inner_cap = std::max(1, total_p / min_inner);
    const int max_teams = std::min({static_cast<int>(n_roots), total_p, l3_cap, inner_cap});
    int best_teams = 1;
    double best_score = -1.0;
    for (int t = 1; t <= max_teams; ++t) {
      const int inner = std::max(1, total_p / t);
      const int waves = (static_cast<int>(n_roots) + t - 1) / t;
      const double score = std::pow(static_cast<double>(inner), 0.65) / static_cast<double>(waves);
      if (score > best_score) {
        best_score = score;
        best_teams = t;
      }
    }
    const int inner_threads = std::max(1, total_p / best_teams);
    if (best_teams <= 1) {
      run_serial_roots();
      return;
    }

    if (team_scratch && static_cast<int>(team_scratch->size()) < best_teams) {
      team_scratch->resize(static_cast<size_t>(best_teams));
    }

    ::bagel::thread_budget::ScopedNestedBudget nested(best_teams, inner_threads);
    ::bagel::thread_budget::ParallelExceptionSlot exc;
#ifdef _OPENMP
    #pragma omp parallel num_threads(best_teams) proc_bind(spread)
#endif
    {
      ::bagel::thread_budget::ScopedWorkerBudget wb(inner_threads);
      int tid = 0;
#ifdef _OPENMP
      tid = omp_get_thread_num();
#endif
      BatchScratch local_sc;
      BatchScratch& sc = (team_scratch && tid < static_cast<int>(team_scratch->size()))
          ? (*team_scratch)[static_cast<size_t>(tid)] : local_sc;
#ifdef _OPENMP
      #pragma omp for schedule(dynamic, 1)
#endif
      for (size_t idx = 0; idx < n_roots; ++idx) {
        if (exc.has_exception()) continue;
        exc.run([&]() {
          prepare(trials[idx], sc.b);
          apply_raw(sc.b, h_ptr, v_ptr, sc.w, sigmas[idx], tile);
        });
      }
    }
    exc.rethrow_if_any();
  }

  void apply_team_batch(const MOFile& jop,
                        const std::vector<const double*>& trials,
                        const std::vector<double*>& sigmas,
                        size_t tile = 64,
                        std::vector<BatchScratch>* team_scratch = nullptr) const {
    if (jop.hz() || jop.sizeij() != static_cast<int>(pairs_))
      throw std::invalid_argument("incompatible CSF sigma pairs or integral layout");
    apply_team_batch_raw(jop.mo1e_ptr(), jop.mo2e_ptr(), trials, sigmas, tile, team_scratch);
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
