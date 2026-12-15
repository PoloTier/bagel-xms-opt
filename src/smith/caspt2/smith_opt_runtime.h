// Shared zero-copy OpenMP/RMA runtime helpers for auto-generated SMITH3 kernels.
// Constructed cleanly inside namespace bagel::SMITH::auto_rt to avoid collisions
// with legacy dagopt:: or casaopt:: symbols.
#ifndef BAGEL_SMITH_CASPT2_SMITH_OPT_RUNTIME_H
#define BAGEL_SMITH_CASPT2_SMITH_OPT_RUNTIME_H

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef HAVE_MKL_H
#include "mkl_service.h"
#endif
#include <src/smith/indexrange.h>
#include <src/smith/storage.h>
#include <src/smith/task.h>
#include <src/smith/tensor.h>
#include <src/util/parallel/mpi_interface.h>
#include <src/util/parallel/resources.h>

namespace bagel {
namespace SMITH {
namespace auto_rt {

using Tensor = Tensor_<double>;

inline int auto_codegen_mode() {
  static const int mode = [] {
    const char* env = std::getenv("BAGEL_AUTO_CODEGEN");
    const std::string val = env ? env : "0";
    if (val == "0") return 0;
    if (val == "1") return 1;
    if (val == "2") return 2;
    throw std::invalid_argument("BAGEL_AUTO_CODEGEN must be 0, 1, or 2");
  }();
  return mode;
}

inline bool auto_codegen_enabled() {
  return auto_codegen_mode() == 1;
}

inline bool auto_codegen_v2_enabled() {
  return auto_codegen_mode() == 2;
}

inline bool v2_pair_k40_enabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("BAGEL_V2_PAIR_K40");
    const std::string val = env ? env : "0";
    if (val == "0") return false;
    if (val == "1") return true;
    throw std::invalid_argument("BAGEL_V2_PAIR_K40 must be 0 or 1");
  }();
  return enabled;
}

inline bool v2_profile_enabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("BAGEL_V2_PROFILE");
    const std::string val = env ? env : "0";
    if (val == "0") return false;
    if (val == "1") return true;
    throw std::invalid_argument("BAGEL_V2_PROFILE must be 0 or 1");
  }();
  return enabled;
}

// Phase 2 master toggles (default 0) and fine-grained feature overrides.
inline bool bool_env_or(const char* name, bool fallback) {
  const char* env = std::getenv(name);
  if (!env) return fallback;
  const std::string val(env);
  if (val == "0") return false;
  if (val == "1") return true;
  throw std::invalid_argument(std::string(name) + " must be 0 or 1");
}

inline bool v2_phase2_enabled() {
  static const bool enabled = bool_env_or("BAGEL_V2_PHASE2", false);
  return enabled;
}

inline bool pt2_phase2_enabled() {
  static const bool enabled = bool_env_or("BAGEL_PT2_PHASE2", false);
  return enabled;
}

inline bool v2_single_zero_enabled() {
  static const bool enabled = bool_env_or("BAGEL_V2_SINGLE_ZERO", v2_phase2_enabled());
  return enabled;
}

inline bool v2_pair_direct_enabled() {
  static const bool enabled = bool_env_or("BAGEL_V2_PAIR_DIRECT", v2_phase2_enabled());
  return enabled;
}

inline int v2_stream_mode() {
  // 0 = off, 1 = ordered, 2 = paired (ordered + swap_orbit), 3 = all (+ private_reduction + row_owner)
  static const int mode = [] {
    const char* env = std::getenv("BAGEL_V2_STREAM");
    const std::string val = env ? env : (v2_phase2_enabled() ? "all" : "off");
    if (val == "off" || val == "0") return 0;
    if (val == "ordered" || val == "1") return 1;
    if (val == "paired" || val == "2") return 2;
    if (val == "all" || val == "3") return 3;
    throw std::invalid_argument("BAGEL_V2_STREAM must be off|ordered|paired|all");
  }();
  return mode;
}

inline bool v2_stream_label_allowed(const char* label) {
  static const std::vector<std::string> allow = [] {
    std::vector<std::string> out;
    const char* env = std::getenv("BAGEL_V2_STREAM_ALLOW");
    if (!env || !*env) return out;
    std::string s(env);
    size_t pos = 0;
    while (pos < s.size()) {
      size_t comma = s.find(',', pos);
      std::string tok = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
      if (!tok.empty()) out.push_back(tok);
      if (comma == std::string::npos) break;
      pos = comma + 1;
    }
    return out;
  }();
  if (allow.empty()) return true;
  if (!label) return false;
  for (const auto& a : allow) {
    if (a == label) return true;
  }
  return false;
}

inline bool v2_temp_overwrite_enabled() {
  static const bool enabled = bool_env_or("BAGEL_V2_TEMP_OVERWRITE", v2_phase2_enabled());
  return enabled;
}

inline bool v2_small_work_enabled() {
  static const bool enabled = bool_env_or("BAGEL_V2_SMALL_WORK", v2_phase2_enabled());
  return enabled;
}

inline bool ortho_alloc_v2_enabled() {
  static const bool enabled = bool_env_or("BAGEL_ORTHO_ALLOC_V2", pt2_phase2_enabled());
  return enabled;
}

inline bool pt2_buffer_reuse_enabled() {
  static const bool enabled = bool_env_or("BAGEL_PT2_BUFFER_REUSE", pt2_phase2_enabled());
  return enabled;
}

inline int pt2_denom_mode() {
  // 0 = off, 1 = check (shadow verify), 2 = view (on-the-fly compute), 3 = lazy (view + deferred denom alloc)
  static const int mode = [] {
    const char* env = std::getenv("BAGEL_PT2_DENOM");
    const std::string val = env ? env : (pt2_phase2_enabled() ? "lazy" : "off");
    if (val == "off" || val == "0") return 0;
    if (val == "check" || val == "1") return 1;
    if (val == "view" || val == "2") return 2;
    if (val == "lazy" || val == "3") return 3;
    throw std::invalid_argument("BAGEL_PT2_DENOM must be off|check|view|lazy");
  }();
  return mode;
}

inline bool pt2_fuse_red_enabled() {
  static const bool enabled = bool_env_or("BAGEL_PT2_FUSE_RED", pt2_phase2_enabled());
  return enabled;
}

inline bool pt2_fuse_orth_enabled() {
  static const bool enabled = bool_env_or("BAGEL_PT2_FUSE_ORTH", pt2_phase2_enabled());
  return enabled;
}

inline bool pt2_fuse_other_enabled() {
  static const bool enabled = bool_env_or("BAGEL_PT2_FUSE_OTHER", pt2_phase2_enabled());
  return enabled;
}

inline bool pt2_fuse_update_enabled() {
  static const bool enabled = bool_env_or("BAGEL_PT2_FUSE_UPDATE", pt2_phase2_enabled());
  return enabled;
}

class V2ProfileRegistry {
  struct Stat {
    size_t calls = 0;
    double total_ms = 0.0;
    double pred_ms = 0.0;
  };
  std::mutex mu_;
  std::unordered_map<std::string, Stat> stats_;

 public:
  static V2ProfileRegistry& instance() {
    static V2ProfileRegistry reg;
    return reg;
  }

  void record(const char* queue, const char* label, double measured_ms, double predicted_ms) {
    if (!queue) queue = "";
    if (!label) label = "";
    std::string key(queue);
    key.push_back('\t');
    key.append(label);
    std::lock_guard<std::mutex> lock(mu_);
    Stat& st = stats_[key];
    ++st.calls;
    st.total_ms += measured_ms;
    if (st.calls == 1) st.pred_ms = predicted_ms;
  }

  ~V2ProfileRegistry() {
    if (!v2_profile_enabled()) return;
    std::lock_guard<std::mutex> lock(mu_);
    if (stats_.empty()) return;
    struct Row {
      std::string queue;
      std::string label;
      size_t calls;
      double total_ms;
      double avg_ms;
      double pred_ms;
      double ratio;
    };
    std::vector<Row> rows;
    rows.reserve(stats_.size());
    double grand_total = 0.0;
    for (const auto& kv : stats_) {
      const size_t tab = kv.first.find('\t');
      const std::string q = (tab == std::string::npos) ? "" : kv.first.substr(0, tab);
      const std::string lbl = (tab == std::string::npos) ? kv.first : kv.first.substr(tab + 1);
      const Stat& s = kv.second;
      const double avg = s.calls ? (s.total_ms / static_cast<double>(s.calls)) : 0.0;
      const double denom = (s.pred_ms > 1e-6) ? s.pred_ms : 1e-6;
      rows.push_back(Row{q, lbl, s.calls, s.total_ms, avg, s.pred_ms, avg / denom});
      grand_total += s.total_ms;
    }
    std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) {
      return a.total_ms > b.total_ms;
    });
    const size_t top = std::min<size_t>(30, rows.size());
    std::cout << "\n=== V2_PROFILE top-" << top << " steps (grand_total_ms="
              << std::fixed << std::setprecision(2) << grand_total << ") ===\n";
    std::cout << std::left << std::setw(20) << "queue"
              << std::setw(36) << "step_label"
              << std::right << std::setw(7) << "calls"
              << std::setw(12) << "total_ms"
              << std::setw(10) << "avg_ms"
              << std::setw(10) << "pred_ms"
              << std::setw(9) << "ratio" << "\n";
    for (size_t i = 0; i < top; ++i) {
      const Row& r = rows[i];
      std::cout << std::left << std::setw(20) << r.queue
                << std::setw(36) << r.label
                << std::right << std::setw(7) << r.calls
                << std::setw(12) << std::fixed << std::setprecision(2) << r.total_ms
                << std::setw(10) << std::fixed << std::setprecision(3) << r.avg_ms
                << std::setw(10) << std::fixed << std::setprecision(3) << r.pred_ms
                << std::setw(9) << std::fixed << std::setprecision(2) << r.ratio << "\n";
    }
    std::cout << std::flush;
  }
};

inline void record_v2_profile(const char* queue, const char* label, double measured_ms, double predicted_ms) {
  V2ProfileRegistry::instance().record(queue, label, measured_ms, predicted_ms);
}

// Per-thread reusable scratch buffers (zero heap allocation inside tile loops).
struct AutoWorkspace {
  std::vector<double> b0;
  std::vector<double> b1;
  std::vector<double> b2;
  std::vector<double> obuf;
  std::vector<double> k_obuf;
  std::vector<double> stream_slab;
  std::vector<double> stream_slab2;

  static double* ensure(std::vector<double>& v, size_t n) {
    if (v.size() < n) v.resize(n);
    return v.data();
  }
};

inline AutoWorkspace& thread_workspace() {
  static thread_local AutoWorkspace ws;
  return ws;
}

// Zero-copy read-only window descriptor.
// MUST be constructed before entering #pragma omp parallel (local_data() calls MPI flush).
struct AutoTensorView {
  const Tensor* t = nullptr;
  const double* base = nullptr;

  AutoTensorView() = default;
  explicit AutoTensorView(const Tensor* tp)
      : t(tp), base(tp ? tp->storage_window().local_data() : nullptr) {}

  inline const double* ptr(size_t hash_key) const {
    size_t rank, off, bsz;
    std::tie(rank, off, bsz) = t->storage_window().locate(hash_key);
    return base + off;
  }
};

// Zero-copy mutable destination window descriptor.
struct AutoTensorMutView {
  Tensor* t = nullptr;
  double* base = nullptr;

  AutoTensorMutView() = default;
  explicit AutoTensorMutView(Tensor* tp)
      : t(tp), base(tp ? const_cast<double*>(tp->storage_window().local_data()) : nullptr) {}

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

// O(1) zero-copy FutureTensor materialization: calling init() once and slicing into a
// plain Tensor prevents double-accumulation if multiple tasks/calls trigger init().
inline std::shared_ptr<Tensor> materialize_future(std::shared_ptr<Tensor> ft) {
  if (!ft) return nullptr;
  ft->init();
  return std::make_shared<Tensor>(*ft);
}

template <class Fn>
inline void run_parallel_tiles(size_t count, Fn&& fn) {
  const int nth = static_cast<int>(resources__->max_num_threads());
#ifdef _OPENMP
  if (nth > 1 && count >= 2 && !omp_in_parallel()) {
    #pragma omp parallel num_threads(nth)
    {
#ifdef HAVE_MKL_H
      const int old_mkl = mkl_set_num_threads_local(1);
#endif
      #pragma omp for schedule(dynamic, 1)
      for (size_t idx = 0; idx < count; ++idx)
        fn(idx);
#ifdef HAVE_MKL_H
      mkl_set_num_threads_local(old_mkl);
#endif
    }
    return;
  }
#endif
  for (size_t idx = 0; idx < count; ++idx)
    fn(idx);
}

template <bool Overwrite>
inline void accum_0d(const double* src, double* dst, double scale, const double*) {
  const double v = scale * src[0];
  if (Overwrite) dst[0] = v;
  else dst[0] += v;
}

template <int P0, int EigAxis, bool Overwrite>
inline void accum_1d(const double* src, double* dst, double scale,
                     size_t d0, const double* eig) {
  (void)P0;
  if (EigAxis == 0) {
    for (size_t o0 = 0; o0 < d0; ++o0) {
      const double v = scale * eig[o0] * src[o0];
      if (Overwrite) dst[o0] = v;
      else dst[o0] += v;
    }
  } else {
    if (Overwrite) {
      for (size_t o0 = 0; o0 < d0; ++o0) dst[o0] = scale * src[o0];
    } else {
      for (size_t o0 = 0; o0 < d0; ++o0) dst[o0] += scale * src[o0];
    }
  }
}

template <int P0, int P1, int EigAxis, bool Overwrite>
inline void accum_2d(const double* src, double* dst, double scale,
                     size_t d0, size_t d1, const double* eig) {
  if (P0 == 0 && P1 == 1 && EigAxis < 0) {
    const size_t n = d0 * d1;
    if (Overwrite) {
      for (size_t i = 0; i < n; ++i) dst[i] = scale * src[i];
    } else {
      for (size_t i = 0; i < n; ++i) dst[i] += scale * src[i];
    }
    return;
  }
  const size_t sd[2] = {d0, d1};
  const size_t ss[2] = {1, d0};
  const size_t od0 = sd[P0], od1 = sd[P1];
  const size_t s0 = ss[P0], s1 = ss[P1];
  for (size_t o1 = 0; o1 < od1; ++o1) {
    double* dp = dst + o1 * od0;
    const double* sp_base = src + o1 * s1;
    const double sc = (EigAxis == 1) ? (scale * eig[o1]) : scale;
    if (EigAxis == 0) {
      for (size_t o0 = 0; o0 < od0; ++o0) {
        const double v = sc * eig[o0] * sp_base[o0 * s0];
        if (Overwrite) dp[o0] = v;
        else dp[o0] += v;
      }
    } else if (s0 == 1) {
      if (Overwrite) {
#ifdef _OPENMP
        #pragma omp simd
#endif
        for (size_t o0 = 0; o0 < od0; ++o0) dp[o0] = sc * sp_base[o0];
      } else {
#ifdef _OPENMP
        #pragma omp simd
#endif
        for (size_t o0 = 0; o0 < od0; ++o0) dp[o0] += sc * sp_base[o0];
      }
    } else {
      if (Overwrite) {
        for (size_t o0 = 0; o0 < od0; ++o0) dp[o0] = sc * sp_base[o0 * s0];
      } else {
        for (size_t o0 = 0; o0 < od0; ++o0) dp[o0] += sc * sp_base[o0 * s0];
      }
    }
  }
}

template <int P0, int P1, int P2, int EigAxis, bool Overwrite>
inline void accum_3d(const double* src, double* dst, double scale,
                     size_t d0, size_t d1, size_t d2, const double* eig) {
  if (P0 == 0 && P1 == 1 && P2 == 2 && EigAxis < 0) {
    const size_t n = d0 * d1 * d2;
    if (Overwrite) {
      for (size_t i = 0; i < n; ++i) dst[i] = scale * src[i];
    } else {
      for (size_t i = 0; i < n; ++i) dst[i] += scale * src[i];
    }
    return;
  }
  const size_t sd[3] = {d0, d1, d2};
  const size_t ss[3] = {1, d0, d0 * d1};
  const size_t od0 = sd[P0], od1 = sd[P1], od2 = sd[P2];
  const size_t s0 = ss[P0], s1 = ss[P1], s2 = ss[P2];
  for (size_t o2 = 0; o2 < od2; ++o2) {
    const size_t b2 = o2 * s2;
    const double sc2 = (EigAxis == 2) ? (scale * eig[o2]) : scale;
    for (size_t o1 = 0; o1 < od1; ++o1) {
      double* dp = dst + (o1 + od1 * o2) * od0;
      const double* sp_base = src + b2 + o1 * s1;
      const double sc = (EigAxis == 1) ? (sc2 * eig[o1]) : sc2;
      if (EigAxis == 0) {
        for (size_t o0 = 0; o0 < od0; ++o0) {
          const double v = sc * eig[o0] * sp_base[o0 * s0];
          if (Overwrite) dp[o0] = v;
          else dp[o0] += v;
        }
      } else if (s0 == 1) {
        if (Overwrite) {
#ifdef _OPENMP
          #pragma omp simd
#endif
          for (size_t o0 = 0; o0 < od0; ++o0) dp[o0] = sc * sp_base[o0];
        } else {
#ifdef _OPENMP
          #pragma omp simd
#endif
          for (size_t o0 = 0; o0 < od0; ++o0) dp[o0] += sc * sp_base[o0];
        }
      } else {
        if (Overwrite) {
          for (size_t o0 = 0; o0 < od0; ++o0) dp[o0] = sc * sp_base[o0 * s0];
        } else {
          for (size_t o0 = 0; o0 < od0; ++o0) dp[o0] += sc * sp_base[o0 * s0];
        }
      }
    }
  }
}

template <int P0, int P1, int P2, int P3, int EigAxis, bool Overwrite>
inline void accum_4d(const double* src, double* dst, double scale,
                     size_t d0, size_t d1, size_t d2, size_t d3, const double* eig) {
  if (P0 == 0 && P1 == 1 && P2 == 2 && P3 == 3 && EigAxis < 0) {
    const size_t n = d0 * d1 * d2 * d3;
    if (Overwrite) {
#ifdef _OPENMP
      #pragma omp simd
#endif
      for (size_t i = 0; i < n; ++i) dst[i] = scale * src[i];
    } else {
#ifdef _OPENMP
      #pragma omp simd
#endif
      for (size_t i = 0; i < n; ++i) dst[i] += scale * src[i];
    }
    return;
  }
  const size_t sd[4] = {d0, d1, d2, d3};
  const size_t ss[4] = {1, d0, d0 * d1, d0 * d1 * d2};
  const size_t od0 = sd[P0], od1 = sd[P1], od2 = sd[P2], od3 = sd[P3];
  const size_t s0 = ss[P0], s1 = ss[P1], s2 = ss[P2], s3 = ss[P3];
  for (size_t o3 = 0; o3 < od3; ++o3) {
    const size_t b3 = o3 * s3;
    const double sc3 = (EigAxis == 3) ? (scale * eig[o3]) : scale;
    for (size_t o2 = 0; o2 < od2; ++o2) {
      const size_t b2 = b3 + o2 * s2;
      const double sc2 = (EigAxis == 2) ? (sc3 * eig[o2]) : sc3;
      for (size_t o1 = 0; o1 < od1; ++o1) {
        double* dp = dst + (o1 + od1 * (o2 + od2 * o3)) * od0;
        const double* sp_base = src + b2 + o1 * s1;
        const double sc = (EigAxis == 1) ? (sc2 * eig[o1]) : sc2;
        if (EigAxis == 0) {
          for (size_t o0 = 0; o0 < od0; ++o0) {
            const double v = sc * eig[o0] * sp_base[o0 * s0];
            if (Overwrite) dp[o0] = v;
            else dp[o0] += v;
          }
        } else if (s0 == 1) {
          if (Overwrite) {
#ifdef _OPENMP
            #pragma omp simd
#endif
            for (size_t o0 = 0; o0 < od0; ++o0) dp[o0] = sc * sp_base[o0];
          } else {
#ifdef _OPENMP
            #pragma omp simd
#endif
            for (size_t o0 = 0; o0 < od0; ++o0) dp[o0] += sc * sp_base[o0];
          }
        } else {
          if (Overwrite) {
            for (size_t o0 = 0; o0 < od0; ++o0) dp[o0] = sc * sp_base[o0 * s0];
          } else {
            for (size_t o0 = 0; o0 < od0; ++o0) dp[o0] += sc * sp_base[o0 * s0];
          }
        }
      }
    }
  }
}

template <int P0, int P1, int P2, int P3, int P4, int EigAxis, bool Overwrite>
inline void accum_5d(const double* src, double* dst, double scale,
                     size_t d0, size_t d1, size_t d2, size_t d3, size_t d4, const double* eig) {
  const size_t sd[5] = {d0, d1, d2, d3, d4};
  const size_t ss[5] = {1, d0, d0 * d1, d0 * d1 * d2, d0 * d1 * d2 * d3};
  const size_t od0 = sd[P0], od1 = sd[P1], od2 = sd[P2], od3 = sd[P3], od4 = sd[P4];
  const size_t s0 = ss[P0], s1 = ss[P1], s2 = ss[P2], s3 = ss[P3], s4 = ss[P4];
  size_t dp_off = 0;
  for (size_t o4 = 0; o4 < od4; ++o4) {
    const size_t b4 = o4 * s4;
    const double sc4 = (EigAxis == 4) ? (scale * eig[o4]) : scale;
    for (size_t o3 = 0; o3 < od3; ++o3) {
      const size_t b3 = b4 + o3 * s3;
      const double sc3 = (EigAxis == 3) ? (sc4 * eig[o3]) : sc4;
      for (size_t o2 = 0; o2 < od2; ++o2) {
        const size_t b2 = b3 + o2 * s2;
        const double sc2 = (EigAxis == 2) ? (sc3 * eig[o2]) : sc3;
        for (size_t o1 = 0; o1 < od1; ++o1) {
          double* dp = dst + dp_off;
          const double* sp_base = src + b2 + o1 * s1;
          const double sc = (EigAxis == 1) ? (sc2 * eig[o1]) : sc2;
          if (EigAxis == 0) {
            for (size_t o0 = 0; o0 < od0; ++o0) {
              const double v = sc * eig[o0] * sp_base[o0 * s0];
              if (Overwrite) dp[o0] = v;
              else dp[o0] += v;
            }
          } else {
            for (size_t o0 = 0; o0 < od0; ++o0) {
              const double v = sc * sp_base[o0 * s0];
              if (Overwrite) dp[o0] = v;
              else dp[o0] += v;
            }
          }
          dp_off += od0;
        }
      }
    }
  }
}

template <int P0, int P1, int P2, int P3, int P4, int P5, int EigAxis, bool Overwrite>
inline void accum_6d(const double* src, double* dst, double scale,
                     size_t d0, size_t d1, size_t d2, size_t d3, size_t d4, size_t d5,
                     const double* eig) {
  const size_t sd[6] = {d0, d1, d2, d3, d4, d5};
  const size_t ss[6] = {1, d0, d0 * d1, d0 * d1 * d2, d0 * d1 * d2 * d3, d0 * d1 * d2 * d3 * d4};
  const size_t od0 = sd[P0], od1 = sd[P1], od2 = sd[P2], od3 = sd[P3], od4 = sd[P4], od5 = sd[P5];
  const size_t s0 = ss[P0], s1 = ss[P1], s2 = ss[P2], s3 = ss[P3], s4 = ss[P4], s5 = ss[P5];
  size_t dp_off = 0;
  for (size_t o5 = 0; o5 < od5; ++o5) {
    const size_t b5 = o5 * s5;
    const double sc5 = (EigAxis == 5) ? (scale * eig[o5]) : scale;
    for (size_t o4 = 0; o4 < od4; ++o4) {
      const size_t b4 = b5 + o4 * s4;
      const double sc4 = (EigAxis == 4) ? (sc5 * eig[o4]) : sc5;
      for (size_t o3 = 0; o3 < od3; ++o3) {
        const size_t b3 = b4 + o3 * s3;
        const double sc3 = (EigAxis == 3) ? (sc4 * eig[o3]) : sc4;
        for (size_t o2 = 0; o2 < od2; ++o2) {
          const size_t b2 = b3 + o2 * s2;
          const double sc2 = (EigAxis == 2) ? (sc3 * eig[o2]) : sc3;
          for (size_t o1 = 0; o1 < od1; ++o1) {
            double* dp = dst + dp_off;
            const double* sp_base = src + b2 + o1 * s1;
            const double sc = (EigAxis == 1) ? (sc2 * eig[o1]) : sc2;
            if (EigAxis == 0) {
              for (size_t o0 = 0; o0 < od0; ++o0) {
                const double v = sc * eig[o0] * sp_base[o0 * s0];
                if (Overwrite) dp[o0] = v;
                else dp[o0] += v;
              }
            } else {
              for (size_t o0 = 0; o0 < od0; ++o0) {
                const double v = sc * sp_base[o0 * s0];
                if (Overwrite) dp[o0] = v;
                else dp[o0] += v;
              }
            }
            dp_off += od0;
          }
        }
      }
    }
  }
}

}  // namespace auto_rt
}  // namespace SMITH
}  // namespace bagel

#endif  // BAGEL_SMITH_CASPT2_SMITH_OPT_RUNTIME_H
