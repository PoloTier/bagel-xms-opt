// Bounded, per-reference storage and kernels for generated CASPT2 residual tasks.
// Extended with 4-index, 2-index, and shifted Gamma caching (< 1.5 MiB per state).
#ifndef BAGEL_SMITH_CASPT2_RESIDUAL_GAMMA_H
#define BAGEL_SMITH_CASPT2_RESIDUAL_GAMMA_H

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <tuple>
#include <vector>
#include <src/smith/caspt2/task_exec.h>
#include <src/smith/task.h>
#include <src/smith/tensor.h>
#if defined(_OPENMP) && defined(HAVE_MKL_H)
#include <omp.h>
#endif

namespace bagel {
namespace SMITH {
namespace CASPT2 {

using GammaFactory = std::function<std::shared_ptr<Tensor>()>;
using GammaPacker = std::unique_ptr<double[]>(*)(const Tensor&, const Index&);
using RhsPacker = std::unique_ptr<double[]>(*)(const Tensor&, const Index&, const Index&);

struct ResidualGammaPlan {
  int gamma, external_range;
  GammaPacker pack_gamma;
  RhsPacker pack_rhs;
  double coefficient;
};

template<int A, int B, int C, int D, int E, int F>
std::unique_ptr<double[]> pack_residual_gamma(const Tensor& gamma, const Index& x) {
  auto raw = gamma.get_block(x, x, x, x, x, x);
  if (A == 0 && B == 1 && C == 2 && D == 3 && E == 4 && F == 5)
    return raw;
  std::unique_ptr<double[]> packed(new double[gamma.get_size(x, x, x, x, x, x)]);
  const int a = x.size();
  sort_indices<A,B,C,D,E,F,0,1,1,1>(raw, packed, a, a, a, a, a, a);
  return packed;
}

template<int A, int B, int C, int Ext>
std::unique_ptr<double[]> pack_residual_rhs(const Tensor& rhs, const Index& x, const Index& e) {
  std::array<Index,4> b{{x, x, x, x}};
  b[Ext] = e;
  auto raw = rhs.get_block(b[0], b[1], b[2], b[3]);
  if (A == 0 && B == 1 && C == 2 && Ext == 3)
    return raw;
  std::unique_ptr<double[]> packed(new double[rhs.get_size(b[0], b[1], b[2], b[3])]);
  sort_indices<A,B,C,Ext,0,1,1,1>(raw, packed, b[0].size(), b[1].size(), b[2].size(), b[3].size());
  return packed;
}

class ResidualGammaCache {
  std::map<int, std::unique_ptr<double[]>> entries_;
  std::map<std::tuple<int, int, uint64_t>, std::unique_ptr<double[]>> v2_gamma6_entries_;
  std::map<std::tuple<int, int, int>, std::shared_ptr<Tensor>> small_gammas_;
  bool eligible_ = false;
  int cur_jst_ = -1;
  int cur_ist_ = -1;
  size_t remaining_, used_ = 0;
  size_t builds_ = 0, hits_ = 0;
  size_t small_builds_ = 0, small_hits_ = 0;

  static size_t limit() {
    static const size_t bytes = []() -> size_t {
      const char* env = std::getenv("BAGEL_RESIDUAL_GAMMA_MB");
      size_t mib = 128;
      if (env) {
        const std::string s(env);
        size_t end = 0;
        if (s.empty() || s.find_first_not_of("0123456789") != std::string::npos)
          throw std::invalid_argument("BAGEL_RESIDUAL_GAMMA_MB requires a nonnegative integer");
        const auto value = std::stoull(s, &end);
        if (end != s.size() || value > std::numeric_limits<size_t>::max() / (1024 * 1024))
          throw std::invalid_argument("BAGEL_RESIDUAL_GAMMA_MB is too large");
        mib = value;
      }
      return mib * 1024 * 1024;
    }();
    return bytes;
  }

public:
  explicit ResidualGammaCache(bool eligible) : eligible_(eligible), remaining_(eligible ? limit() : 0) {}

  bool is_eligible() const { return eligible_; }

  void set_state_pair(int jst, int ist) {
    cur_jst_ = jst;
    cur_ist_ = ist;
  }

  ~ResidualGammaCache() {
    if ((used_ || small_builds_) && std::getenv("BAGEL_RESIDUAL_GAMMA_REPORT"))
      std::clog << "    * residual Gamma cache: " << builds_ << " builds, " << hits_
                << " hits, " << used_ << " packed bytes; small_gammas: "
                << small_builds_ << " builds, " << small_hits_ << " hits" << std::endl;
  }

  bool reserve(int key, size_t active) {
    if (entries_.count(key)) return true;
    size_t bytes = sizeof(double);
    for (int i = 0; i != 6; ++i) {
      if (!active || bytes > remaining_ / active) return false;
      bytes *= active;
    }
    const size_t k = active * active * active;
    if (k > static_cast<size_t>(std::numeric_limits<int>::max())) return false;
    entries_.emplace(key, nullptr);
    remaining_ -= bytes;
    used_ += bytes;
    return true;
  }

  const double* matrix(const ResidualGammaPlan& plan, const GammaFactory& make_gamma, const Index& x) {
    auto& entry = entries_.at(plan.gamma);
    if (!entry) {
      auto gamma = make_gamma();
      gamma->init();
      entry = plan.pack_gamma(*gamma, x);
      ++builds_;
    } else {
      ++hits_;
    }
    return entry.get();
  }

  template <class PackFn>
  const double* packed_gamma6(uint64_t key, size_t nact, const GammaFactory& make_gamma, PackFn&& pack_fn) {
    if (!eligible_ || nact == 0) return nullptr;
    const auto full_key = std::make_tuple(cur_jst_, cur_ist_, key);
    auto it = v2_gamma6_entries_.find(full_key);
    if (it != v2_gamma6_entries_.end()) {
      ++hits_;
      return it->second.get();
    }
    size_t elems = 1;
    for (int i = 0; i != 6; ++i) {
      if (elems > std::numeric_limits<size_t>::max() / nact) return nullptr;
      elems *= nact;
    }
    if (elems > remaining_ / sizeof(double)) return nullptr;
    const size_t bytes = elems * sizeof(double);
    auto gamma = make_gamma();
    gamma->init();
    std::unique_ptr<double[]> buf(new double[elems]);
    pack_fn(*gamma, buf.get());
    remaining_ -= bytes;
    used_ += bytes;
    ++builds_;
    const double* ptr = buf.get();
    v2_gamma6_entries_.emplace(full_key, std::move(buf));
    return ptr;
  }

  std::shared_ptr<Tensor> find_small_gamma(int key) {
    if (!eligible_) return nullptr;
    const auto full_key = std::make_tuple(cur_jst_, cur_ist_, key);
    auto it = small_gammas_.find(full_key);
    if (it == small_gammas_.end()) return nullptr;
    ++small_hits_;
    return it->second;
  }

  // Cache 2-index and 4-index Gammas (<= 80 KiB each for nact=10) across iterations of a state.
  // When !eligible_ (e.g. non-SS-SR MS-MR), skip caching completely so state-pair Gammas are never aliased.
  std::shared_ptr<Tensor> small_gamma(int key, const GammaFactory& make_gamma) {
    if (!eligible_) {
      auto g = make_gamma();
      g->init();
      return std::make_shared<Tensor>(*g);
    }
    const auto full_key = std::make_tuple(cur_jst_, cur_ist_, key);
    auto it = small_gammas_.find(full_key);
    if (it != small_gammas_.end()) {
      ++small_hits_;
      return it->second;
    }
    auto g = make_gamma();
    g->init();
    // Slice FutureTensor -> plain Tensor (shares storage, no-op init()) so consumer tasks
    // do not re-execute FutureTensor::init() (which has no initialized_ guard).
    auto materialized = std::make_shared<Tensor>(*g);
    small_gammas_.emplace(full_key, materialized);
    ++small_builds_;
    return materialized;
  }

  // Cache shifted 4-index Gamma combination (H - e0 * S) across iterations of a state.
  std::shared_ptr<Tensor> shifted_gamma(int key, const GammaFactory& make_h,
                                        const GammaFactory& make_s, double e0) {
    if (!eligible_) {
      auto h = make_h();
      auto s = make_s();
      h->init();
      s->init();
      h->ax_plus_y(-e0, *s);
      return std::make_shared<Tensor>(*h);
    }
    const auto full_key = std::make_tuple(cur_jst_, cur_ist_, key);
    auto it = small_gammas_.find(full_key);
    if (it != small_gammas_.end()) {
      ++small_hits_;
      return it->second;
    }
    auto h = make_h();
    auto s = make_s();
    h->init();
    s->init();
    h->ax_plus_y(-e0, *s);
    auto materialized = std::make_shared<Tensor>(*h);
    small_gammas_.emplace(full_key, materialized);
    ++small_builds_;
    return materialized;
  }
};

inline void contract_residual_gamma(int k, int external, double coefficient, const double* rhs,
                                    const double* gamma, double* result) {
#if defined(_OPENMP) && defined(HAVE_MKL_H)
  constexpr int panel = 64;
  const int panels = (k - 1) / panel + 1;
  const int threads = std::min<int>(resources__->max_num_threads(), panels);
  if (threads > 1 && static_cast<size_t>(k) * k * external >= (1ul << 20) &&
      use_openmp_task_executor() && !omp_in_parallel()) {
    #pragma omp parallel num_threads(threads)
    {
      const int old = mkl_set_num_threads_local(1);
      #pragma omp for schedule(static)
      for (int i = 0; i < panels; ++i) {
        const size_t start = static_cast<size_t>(i) * panel;
        const int width = std::min<size_t>(panel, k - start);
        dgemm_("T", "N", external, width, k, coefficient, rhs, k, gamma + start * k, k,
               0.0, result + start * external, external);
      }
      mkl_set_num_threads_local(old);
    }
    return;
  }
#endif
  dgemm_("T", "N", external, k, k, coefficient, rhs, k, gamma, k, 0.0, result, external);
}

inline bool residual_gamma_coalesce_enabled(size_t gamma_bytes) {
  if (const char* env = std::getenv("BAGEL_RESIDUAL_GAMMA_COALESCE")) {
    return std::string(env) == "1";
  }
  // L3-aware Roofline gate: only coalesce free-index tiles when the contracted 6-index Gamma
  // exceeds L3 cache (16 MiB, e.g. nact >= 12 where 12^6 * 8 = 23.9 MB > L3).
  constexpr size_t l3_bytes = 16ul * 1024ul * 1024ul;
  return gamma_bytes > l3_bytes;
}

class PackedResidualGammaTask : public Task {
  ResidualGammaCache& cache_;
  ResidualGammaPlan plan_;
  std::shared_ptr<Tensor> out_;
  GammaFactory make_gamma_;
  std::shared_ptr<const Tensor> rhs_;
  Index active_;
  std::shared_ptr<const IndexRange> external_;

  void compute_() override {
    if (!out_->allocated()) out_->allocate();
    rhs_->init();
    const double* gamma = cache_.matrix(plan_, make_gamma_, active_);
    const int a = active_.size();
    const int k = a * a * a;
    const size_t gamma_bytes = static_cast<size_t>(k) * static_cast<size_t>(k) * sizeof(double);
    if (residual_gamma_coalesce_enabled(gamma_bytes) && external_->nblock() > 1 && mpi__->size() == 1) {
      // FreeIndexCoalesce pass: pack all external tiles into one contiguous (k x total_ext)
      // matrix so the 8 MB 6-index Gamma is streamed ONCE instead of external_->nblock() times!
      const auto& blocks = external_->range();
      const size_t nb = blocks.size();
      std::vector<size_t> col_offs(nb);
      size_t total_ext = 0;
      for (size_t i = 0; i < nb; ++i) {
        col_offs[i] = total_ext;
        total_ext += blocks[i].size();
      }
      std::vector<double> rhs_all(static_cast<size_t>(k) * total_ext);
      std::vector<double> res_all(static_cast<size_t>(k) * total_ext);
#ifdef _OPENMP
      const int nth = std::min<int>(resources__->max_num_threads(), static_cast<int>(nb));
      #pragma omp parallel for num_threads(nth) schedule(static) if(nth > 1 && !omp_in_parallel())
#endif
      for (size_t i = 0; i < nb; ++i) {
        auto packed = plan_.pack_rhs(*rhs_, active_, blocks[i]);
        std::copy_n(packed.get(), static_cast<size_t>(k) * blocks[i].size(),
                    rhs_all.data() + col_offs[i] * static_cast<size_t>(k));
      }
      contract_residual_gamma(k, static_cast<int>(total_ext), plan_.coefficient,
                              rhs_all.data(), gamma, res_all.data());
      double* out_base = const_cast<double*>(out_->storage_window().local_data());
#ifdef _OPENMP
      #pragma omp parallel for num_threads(nth) schedule(static) if(nth > 1 && !omp_in_parallel())
#endif
      for (size_t i = 0; i < nb; ++i) {
        const Index& e = blocks[i];
        const size_t ne = e.size();
        const size_t coff = col_offs[i];
        size_t rank, off, bsz;
        std::tie(rank, off, bsz) = out_->storage_window().locate(generate_hash_key(e, active_, active_, active_));
        double* dst = out_base + off;
        for (int j = 0; j < k; ++j) {
          const double* src = res_all.data() + coff + static_cast<size_t>(j) * total_ext;
          double* dcol = dst + static_cast<size_t>(j) * ne;
          for (size_t ie = 0; ie < ne; ++ie) dcol[ie] += src[ie];
        }
      }
      return;
    }
    for (const auto& e : *external_) {
      auto rhs = plan_.pack_rhs(*rhs_, active_, e);
      std::unique_ptr<double[]> result(new double[e.size() * k]);
      contract_residual_gamma(k, e.size(), plan_.coefficient, rhs.get(), gamma, result.get());
      out_->add_block(result, e, active_, active_, active_);
    }
  }

public:
  PackedResidualGammaTask(ResidualGammaCache& cache, ResidualGammaPlan plan,
                          std::shared_ptr<Tensor> out, GammaFactory make_gamma, std::shared_ptr<const Tensor> rhs,
                          const std::array<std::shared_ptr<const IndexRange>,3>& ranges)
    : cache_(cache), plan_(plan), out_(std::move(out)), make_gamma_(std::move(make_gamma)), rhs_(std::move(rhs)),
      active_(ranges[1]->front()), external_(ranges[plan.external_range]) {}
};

template<class Original>
std::shared_ptr<Task> make_residual_gamma_task(ResidualGammaCache* cache, const std::shared_ptr<Tensor>& out,
    GammaFactory make_gamma, const std::shared_ptr<Tensor>& rhs,
    const std::array<std::shared_ptr<const IndexRange>,3>& ranges, ResidualGammaPlan plan) {
  if (cache && ranges[1]->nblock() == 1 && ranges[1]->size() >= 4 &&
      ranges[plan.external_range]->nblock() && mpi__->size() == 1 &&
      cache->reserve(plan.gamma, ranges[1]->size()))
    return std::make_shared<PackedResidualGammaTask>(*cache, plan, out, std::move(make_gamma), rhs, ranges);
  return std::make_shared<Original>(std::vector<std::shared_ptr<Tensor>>{out, make_gamma(), rhs}, ranges);
}

}
}
}
#endif
