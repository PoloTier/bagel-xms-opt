// Pure C++11 table-driven runtime engine for v2 SeQuant/SMITH3 DAG schedules.
// Zero per-tile heap allocations (new[]) in compute loops and zero thread_local
// workspace declarations in generated headers.
//
// Supports two build modes:
//   1. #ifdef SMITH_V2_MOCK_TENSOR : standalone C++11 MockTensor verification
//   2. #else                        : full BAGEL SMITH3 integration
#ifndef BAGEL_SMITH_CASPT2_SMITH_V2_RUNTIME_H
#define BAGEL_SMITH_CASPT2_SMITH_V2_RUNTIME_H

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef SMITH_V2_MOCK_TENSOR

#include <cassert>
#include <mutex>

namespace bagel {
namespace SMITH {

class Index {
  size_t offset_ = 0;
  size_t size_ = 0;
  size_t key_ = 0;
 public:
  Index() = default;
  Index(size_t off, size_t sz, size_t k) : offset_(off), size_(sz), key_(k) {}
  size_t offset() const { return offset_; }
  size_t size() const { return size_; }
  size_t key() const { return key_; }
  bool operator==(const Index& o) const {
    return offset_ == o.offset_ && size_ == o.size_ && key_ == o.key_;
  }
};

class IndexRange {
  std::vector<Index> range_;
  int size_ = 0;
 public:
  IndexRange() = default;
  explicit IndexRange(const std::vector<int>& blk_sizes, size_t orb_offset = 0, size_t key_offset = 0) {
    size_t off = orb_offset;
    size_t k = key_offset;
    for (int bs : blk_sizes) {
      range_.push_back(Index(off, static_cast<size_t>(bs), k++));
      off += static_cast<size_t>(bs);
      size_ += bs;
    }
  }
  void merge(const IndexRange& o) {
    range_.insert(range_.end(), o.range_.begin(), o.range_.end());
    size_ += o.size_;
  }
  const std::vector<Index>& range() const { return range_; }
  std::vector<Index>::const_iterator begin() const { return range_.begin(); }
  std::vector<Index>::const_iterator end() const { return range_.end(); }
  const Index& front() const { return range_.front(); }
  int nblock() const { return static_cast<int>(range_.size()); }
  int size() const { return size_; }
};

inline size_t generate_hash_key() { return 0; }
template <class T, typename... Args>
inline size_t generate_hash_key(const T& head, const Args&... tail) {
  return (generate_hash_key(tail...) << 8) + head.key();
}

template <typename DataType>
class Tensor_ {
 public:
  struct MockWindow {
    std::vector<DataType>* buf;
    std::unordered_map<size_t, std::pair<size_t, size_t>>* table;
    const DataType* local_data() const { return buf->data(); }
    std::tuple<size_t, size_t, size_t> locate(size_t key) const {
      auto it = table->find(key);
      if (it == table->end()) {
        throw std::runtime_error("MockTensor::locate missing block hash");
      }
      return std::make_tuple(size_t(0), it->second.first, it->second.second);
    }
  };

 private:
  std::vector<IndexRange> range_;
  int rank_ = 0;
  bool allocated_ = false;
  std::vector<DataType> data_;
  std::unordered_map<size_t, std::pair<size_t, size_t>> blocks_;

 public:
  explicit Tensor_(std::vector<IndexRange> in)
      : range_(std::move(in)), rank_(static_cast<int>(range_.size())) {}
  int rank() const { return rank_; }
  bool allocated() const { return allocated_; }
  std::vector<IndexRange> indexrange() const { return range_; }

  void allocate() {
    if (allocated_) return;
    blocks_.clear();
    if (rank_ == 0) {
      data_.assign(1, DataType(0));
      blocks_[0] = std::make_pair(size_t(0), size_t(1));
      allocated_ = true;
      return;
    }
    size_t total = 0;
    std::function<void(int, size_t, size_t)> walk = [&](int d, size_t hash_acc, size_t prod) {
      if (d == rank_) {
        blocks_[hash_acc] = std::make_pair(total, prod);
        total += prod;
        return;
      }
      for (const auto& idx : range_[d]) {
        const size_t nh = hash_acc + (idx.key() << (8 * d));
        walk(d + 1, nh, prod * idx.size());
      }
    };
    walk(0, 0, 1);
    data_.assign(total, DataType(0));
    allocated_ = true;
  }

  void zero() {
    if (!allocated_) allocate();
    std::fill(data_.begin(), data_.end(), DataType(0));
  }

  void init() const {}
  bool is_local(const Index&) const { return true; }
  MockWindow storage_window() { return MockWindow{&data_, &blocks_}; }
  MockWindow storage_window() const {
    return MockWindow{const_cast<std::vector<DataType>*>(&data_),
                      const_cast<std::unordered_map<size_t, std::pair<size_t, size_t>>*>(&blocks_)};
  }

  std::unique_ptr<DataType[]> get_block() const {
    std::unique_ptr<DataType[]> out(new DataType[1]);
    out[0] = data_.empty() ? DataType(0) : data_[0];
    return out;
  }

  void add_block(std::unique_ptr<DataType[]>& src) {
    if (!allocated_) allocate();
    data_[0] += src[0];
  }

  template <typename... Args>
  std::unique_ptr<DataType[]> get_block(const Args&... p) const {
    const size_t key = generate_hash_key(p...);
    auto it = blocks_.at(key);
    std::unique_ptr<DataType[]> out(new DataType[it.second]);
    std::copy_n(data_.data() + it.first, it.second, out.get());
    return out;
  }

  template <typename... Args>
  size_t get_size(const Args&... p) const {
    return blocks_.at(generate_hash_key(p...)).second;
  }

  std::vector<DataType>& raw_storage() { return data_; }
  const std::vector<DataType>& raw_storage() const { return data_; }
};

class Task : public std::enable_shared_from_this<Task> {
 protected:
  bool done_ = false;
  virtual void compute_() = 0;
 public:
  virtual ~Task() {}
  void compute() {
    compute_();
    done_ = true;
  }
  bool done() const { return done_; }
};

class Queue {
  std::vector<std::shared_ptr<Task>> tasks_;
  size_t cursor_ = 0;
 public:
  void add_task(std::shared_ptr<Task> t) { tasks_.push_back(std::move(t)); }
  std::shared_ptr<Task> next_compute() {
    while (cursor_ < tasks_.size()) {
      auto t = tasks_[cursor_++];
      if (t) {
        t->compute();
        return t;
      }
    }
    return nullptr;
  }
};

namespace auto_rt {

using Tensor = Tensor_<double>;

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

inline bool v2_profile_enabled() { return false; }
inline void record_v2_profile(const char*, const char*, double, double) {}

inline bool v2_phase2_enabled() { return false; }
inline bool v2_single_zero_enabled() { return false; }
inline bool v2_pair_direct_enabled() { return false; }
inline int v2_stream_mode() { return 0; }
inline bool v2_stream_label_allowed(const char*) { return true; }
inline bool v2_small_work_enabled() { return false; }

template <typename Fn>
inline void run_parallel_tiles(size_t ntiles, Fn&& fn) {
#ifdef _OPENMP
  const int nth = omp_get_max_threads();
  #pragma omp parallel for schedule(dynamic) if (ntiles > 1 && nth > 1 && !omp_in_parallel())
  for (size_t ti = 0; ti < ntiles; ++ti) {
    fn(ti);
  }
#else
  for (size_t ti = 0; ti < ntiles; ++ti) fn(ti);
#endif
}

}  // namespace auto_rt

namespace detail_mock {
inline void dgemm_mock(const char* transA, const char* transB,
                       int M, int N, int K,
                       double alpha, const double* A, int ldA,
                       const double* B, int ldB,
                       double beta, double* C, int ldC) {
  const bool tA = (transA[0] == 'T' || transA[0] == 't');
  const bool tB = (transB[0] == 'T' || transB[0] == 't');
  for (int j = 0; j < N; ++j) {
    if (beta == 0.0) {
      for (int i = 0; i < M; ++i) C[i + j * ldC] = 0.0;
    } else if (beta != 1.0) {
      for (int i = 0; i < M; ++i) C[i + j * ldC] *= beta;
    }
    for (int p = 0; p < K; ++p) {
      const double bval = alpha * (tB ? B[j + p * ldB] : B[p + j * ldB]);
      if (bval == 0.0) continue;
      if (!tA) {
        const double* acol = A + p * ldA;
        double* ccol = C + j * ldC;
        for (int i = 0; i < M; ++i) ccol[i] += bval * acol[i];
      } else {
        double* ccol = C + j * ldC;
        for (int i = 0; i < M; ++i) ccol[i] += bval * A[p + i * ldA];
      }
    }
  }
}
}  // namespace detail_mock

}  // namespace SMITH
}  // namespace bagel

#define dgemm_ bagel::SMITH::detail_mock::dgemm_mock

#else  // !SMITH_V2_MOCK_TENSOR

#include <src/smith/caspt2/smith_opt_runtime.h>
#include <src/smith/caspt2/residual_gamma.h>
#include <src/util/parallel/thread_budget.h>
#include <src/util/f77.h>

#endif  // SMITH_V2_MOCK_TENSOR

namespace bagel {
namespace SMITH {
namespace v2_rt {

using Tensor = Tensor_<double>;

// POD descriptors matching auto_v2_<queue>.h emitted by v2_emitter.hpp
struct AtomDesc {
  int kind;   // 0 = E0, 1 = Eig, 2 = ScalarRef
  int space;  // 0 = Closed, 1 = Active, 2 = Virt
  int id;     // For Eig: axis coord; for ScalarRef: tensor slot
};

struct MonomialDesc {
  double coeff;
  int n_atoms;
  AtomDesc atoms[4];
};

struct WeightExpr {
  int n_terms;
  MonomialDesc terms[6];
};

struct LinearTermSpec {
  int tensor_slot;
  int rank;
  int perm[8];
  int guard;  // 0=Always, 1=DiagonalOnly, 2=WeightOnly, 3=NoWeightOnly
  WeightExpr weight;
};

struct OperandViewDesc {
  bool is_linear_comb;
  int direct_slot;
  int rank;
  int spaces[8];
  int n_terms;
  LinearTermSpec terms[8];
};

struct KDiagEigDesc {
  int k_idx;
  int space;
};

struct GemmSpec {
  int target_slot;
  int guard;
  OperandViewDesc opA;
  OperandViewDesc opB;
  int nA;
  int opA_axes[8];
  int nB;
  int opB_axes[8];
  int out_rank;
  int out_spaces[8];
  int k_rank;
  int k_spaces[8];
  int n_keigs;
  KDiagEigDesc k_eigs[4];
  bool transA;
  bool transB;
  int nM;
  int m_axes[8];
  int nN;
  int n_axes[8];
  int nK;
  int k_order[8];
  bool c_direct;
  int c_unpack_perm[8];
  WeightExpr outer_weight;
  bool is_gamma6;
  int gamma6_tid;
  double predicted_ms;
};

struct LinearSpec {
  int target_slot;
  int out_rank;
  int out_spaces[8];
  int n_terms;
  LinearTermSpec terms[24];
  double predicted_ms;
};

struct DdotSpec {
  int target_slot;
  int guard;
  bool is_unary_trace;
  OperandViewDesc opA;
  OperandViewDesc opB;
  int opA_perm_to_k[8];
  int opB_perm_to_k[8];
  int k_rank;
  int k_spaces[8];
  int n_keigs;
  KDiagEigDesc k_eigs[4];
  WeightExpr outer_weight;
  double predicted_ms;
};

struct PairedSpec {
  int target_slot;
  int out_rank;
  int out_spaces[8];
  int pair_perm[8];
  int hg_start;
  int hg_count;
  int fg_start;
  int fg_count;
  int hl_idx;
  int fl_idx;
  double predicted_ms;
};

struct OpaqueSpec {
  int orig_tid;
  int guard;
  int out_slot;
  int n_inputs;
  int input_slots[6];
  const char* instance_id;
};

struct TempSpec {
  int slot;
  int rank;
  int spaces[8];
};

struct StreamProdSpec {
  int kind;    // 0=Gemm, 1=Linear
  int op_idx;
};

struct StreamSinkSpec {
  int kind;    // 0=Gemm, 1=Linear
  int op_idx;
  int target_slot;
  int out_rank;
  int out_spaces[8];
  bool temp_is_opA;
  bool use_private;
  int private_group;
};

struct StreamChainSpec {
  int temp_slot;
  int temp_rank;
  int temp_spaces[8];
  int ownership;  // 0=Ordered, 1=SwapOrbit, 2=PrivateReduction, 3=RowOwner
  int n_outer;
  int outer_axes[4];
  int n_inner;
  int inner_axes[4];
  int prod_start;
  int prod_count;
  int sink_start;
  int sink_count;
  int n_priv_groups;
  int priv_slots[4];
  int priv_ranks[4];
  int priv_spaces[4][8];
  int fb_start;
  int fb_count;
  double predicted_ms;
};

struct StepRef {
  int kind;  // 0=AllocTemp, 1=FreeTemp, 2=Gemm, 3=LinearLoop, 4=ScalarDdot, 5=PairedSector, 6=OpaqueExec, 7=StreamingChain
  int sub_idx;
  const char* label;
  double predicted_ms;
};

struct PlanTable {
  const char* queue_name;
  bool diag_fock;
  const char* const* tensor_names;
  int num_slots;
  int num_outputs;
  int first_ext;
  int num_ext;
  int first_temp;
  int num_temps;
  const TempSpec* temps;
  const GemmSpec* gemms;
  const LinearSpec* linears;
  const DdotSpec* ddots;
  const PairedSpec* paireds;
  const OpaqueSpec* opaques;
  const StepRef* steps;
  int num_steps;
  const StreamProdSpec* stream_prods = nullptr;
  const StreamSinkSpec* stream_sinks = nullptr;
  const StreamChainSpec* streams = nullptr;
  const StepRef* fallback_steps = nullptr;
};

using OpaqueCallback = std::function<std::shared_ptr<Task>(
    const OpaqueSpec&,
    const std::shared_ptr<Tensor>&,
    const std::vector<std::shared_ptr<Tensor>>&)>;

inline bool guard_active(int guard, bool diagonal, bool has_weight) {
  const int bit = (diagonal ? 2 : 0) + (has_weight ? 1 : 0);
  return (guard & (1 << bit)) != 0;
}

inline bool operand_view_has_active_term(const OperandViewDesc& ov, bool diagonal, bool has_weight) {
  if (!ov.is_linear_comb) return true;
  for (int i = 0; i < ov.n_terms; ++i) {
    if (guard_active(ov.terms[i].guard, diagonal, has_weight)) return true;
  }
  return false;
}

inline bool weight_has_eig(const WeightExpr& w) {
  for (int ti = 0; ti < w.n_terms; ++ti) {
    const MonomialDesc& m = w.terms[ti];
    for (int ai = 0; ai < m.n_atoms; ++ai) {
      if (m.atoms[ai].kind == 1) return true;
    }
  }
  return false;
}

inline double eval_weight_scalar(const WeightExpr& w, double e0, const double* scalar_vals) {
  double acc = 0.0;
  for (int ti = 0; ti < w.n_terms; ++ti) {
    const MonomialDesc& m = w.terms[ti];
    double prod = m.coeff;
    for (int ai = 0; ai < m.n_atoms; ++ai) {
      const AtomDesc& a = m.atoms[ai];
      if (a.kind == 0) {
        prod *= e0;
      } else if (a.kind == 2) {
        prod *= scalar_vals[a.id];
      }
    }
    acc += prod;
  }
  return acc;
}

inline double eval_weight_elem(
    const WeightExpr& w,
    double e0,
    const double* scalar_vals,
    const double* eig_data,
    const size_t* axis_orb_offsets,
    const size_t* coords) {
  double acc = 0.0;
  for (int ti = 0; ti < w.n_terms; ++ti) {
    const MonomialDesc& m = w.terms[ti];
    double prod = m.coeff;
    for (int ai = 0; ai < m.n_atoms; ++ai) {
      const AtomDesc& a = m.atoms[ai];
      if (a.kind == 0) {
        prod *= e0;
      } else if (a.kind == 1) {
        prod *= eig_data[axis_orb_offsets[a.id] + coords[a.id]];
      } else if (a.kind == 2) {
        prod *= scalar_vals[a.id];
      }
    }
    acc += prod;
  }
  return acc;
}

inline size_t hash_key_n(const Index* idx, int rank) {
  switch (rank) {
    case 0: return 0;
    case 1: return generate_hash_key(idx[0]);
    case 2: return generate_hash_key(idx[0], idx[1]);
    case 3: return generate_hash_key(idx[0], idx[1], idx[2]);
    case 4: return generate_hash_key(idx[0], idx[1], idx[2], idx[3]);
    case 5: return generate_hash_key(idx[0], idx[1], idx[2], idx[3], idx[4]);
    case 6: return generate_hash_key(idx[0], idx[1], idx[2], idx[3], idx[4], idx[5]);
    case 7: return generate_hash_key(idx[0], idx[1], idx[2], idx[3], idx[4], idx[5], idx[6]);
    case 8: return generate_hash_key(idx[0], idx[1], idx[2], idx[3], idx[4], idx[5], idx[6], idx[7]);
    default: throw std::runtime_error("hash_key_n: unsupported rank");
  }
}

inline bool block_exists_n(const Tensor* t, int rank, const Index* idx) {
#ifdef SMITH_V2_MOCK_TENSOR
  (void)t; (void)rank; (void)idx;
  return true;
#else
  if (!t || rank == 0) return true;
  switch (rank) {
    case 1: return t->exists(idx[0]);
    case 2: return t->exists(idx[0], idx[1]);
    case 3: return t->exists(idx[0], idx[1], idx[2]);
    case 4: return t->exists(idx[0], idx[1], idx[2], idx[3]);
    case 5: return t->exists(idx[0], idx[1], idx[2], idx[3], idx[4]);
    case 6: return t->exists(idx[0], idx[1], idx[2], idx[3], idx[4], idx[5]);
    case 7: return t->exists(idx[0], idx[1], idx[2], idx[3], idx[4], idx[5], idx[6]);
    case 8: return t->exists(idx[0], idx[1], idx[2], idx[3], idx[4], idx[5], idx[6], idx[7]);
    default: return true;
  }
#endif
}

inline const double* locate_block_const(
    const Tensor* t, const double* base, int rank, const Index* idx) {
  if (rank == 0) return base;
  if (!t || !base) {
    throw std::runtime_error("locate_block_const: null tensor or base pointer");
  }
  if (!block_exists_n(t, rank, idx)) return nullptr;
  size_t rnk = 0, off = 0, bsz = 0;
  std::tie(rnk, off, bsz) = t->storage_window().locate(hash_key_n(idx, rank));
  (void)rnk;
  (void)bsz;
  return base + off;
}

inline double* locate_block_mut(
    Tensor* t, double* base, int rank, const Index* idx) {
  if (rank == 0) return base;
  if (!t || !base) {
    throw std::runtime_error("locate_block_mut: null tensor or base pointer");
  }
  size_t rnk = 0, off = 0, bsz = 0;
  std::tie(rnk, off, bsz) = t->storage_window().locate(hash_key_n(idx, rank));
  (void)rnk;
  (void)bsz;
  return base + off;
}

inline int parse_gamma_id(const char* name) {
  if (!name || std::strncmp(name, "Gamma", 5) != 0) return -1;
  const char* p = name + 5;
  if (!*p) return -1;
  for (const char* q = p; *q; ++q) {
    if (*q < '0' || *q > '9') return -1;
  }
  return std::atoi(p);
}

struct ExecState {
  const PlanTable& table;
  bool reset;
  bool diagonal;
  bool has_weight;
  double e0;
  std::shared_ptr<const std::vector<double>> eig;
  std::array<std::shared_ptr<const IndexRange>, 3> pindex;
  std::vector<std::shared_ptr<Tensor>> slots;
  std::vector<const double*> slot_bases;
  std::vector<double> scalar_vals;
  std::function<std::shared_ptr<Tensor>(int)> resolve_gamma;
  void* gamma_cache = nullptr;
  bool pair_k40 = false;
  OpaqueCallback opaque_cb;
  std::vector<bool> lazy_large_gamma;
  std::vector<bool> used_any;
  std::vector<double> k_red_accum;

#ifdef SMITH_V2_MOCK_TENSOR
  std::vector<auto_rt::AutoWorkspace> mock_ws;
  auto_rt::AutoWorkspace& thread_ws() {
#ifdef _OPENMP
    const int tid = omp_get_thread_num();
    return mock_ws.at(static_cast<size_t>(tid));
#else
    return mock_ws[0];
#endif
  }
#else
  auto_rt::AutoWorkspace& thread_ws() {
    return ::bagel::SMITH::auto_rt::thread_workspace();
  }
#endif

  explicit ExecState(const PlanTable& t)
      : table(t),
        reset(false),
        diagonal(true),
        has_weight(false),
        e0(0.0),
        slots(static_cast<size_t>(t.num_slots)),
        slot_bases(static_cast<size_t>(t.num_slots), nullptr),
        scalar_vals(static_cast<size_t>(t.num_slots), 0.0),
        lazy_large_gamma(static_cast<size_t>(t.num_slots), false),
        used_any(static_cast<size_t>(t.num_slots), false) {}

  void refresh_slot_base(int s) {
    if (s < 0 || s >= table.num_slots) return;
    if (!slots[s]) {
      slot_bases[s] = nullptr;
      return;
    }
    slots[s]->init();
#ifdef SMITH_V2_MOCK_TENSOR
    const bool is_ready = slots[s]->allocated();
#else
    const bool is_ready = slots[s]->storage_window().initialized();
#endif
    if (!is_ready) {
      slot_bases[s] = nullptr;
      return;
    }
    if (slots[s]->rank() == 0) {
      auto blk = slots[s]->get_block();
      scalar_vals[s] = blk ? blk[0] : 0.0;
      slot_bases[s] = &scalar_vals[s];
    } else {
      slot_bases[s] = slots[s]->storage_window().local_data();
    }
  }

  void add_rank0_delta(int s, double delta) {
    scalar_vals[s] += delta;
    if (slots[s]) {
      if (!slots[s]->allocated()) slots[s]->allocate();
      std::unique_ptr<double[]> buf(new double[1]);
      buf[0] = delta;
      slots[s]->add_block(buf);
    }
  }
};

// Enumerate all tiles for rank R <= 6 given spaces[0..R-1].
template <int MaxR>
inline void enumerate_tiles(
    const std::array<std::shared_ptr<const IndexRange>, 3>& pindex,
    int rank,
    const int* spaces,
    std::vector<std::array<Index, MaxR>>& tiles) {
  tiles.clear();
  if (rank == 0) {
    tiles.push_back(std::array<Index, MaxR>{});
    return;
  }
  std::array<Index, MaxR> cur{};
  std::function<void(int)> dfs = [&](int d) {
    if (d == rank) {
      tiles.push_back(cur);
      return;
    }
    const IndexRange& rng = *pindex[static_cast<size_t>(spaces[d])];
    for (const auto& idx : rng) {
      cur[d] = idx;
      dfs(d + 1);
    }
  };
  dfs(0);
}

// Compute column-major strides from extents[0..r-1].
inline size_t compute_strides(int rank, const size_t* ext, size_t* stride) {
  size_t s = 1;
  for (int i = 0; i < rank; ++i) {
    stride[i] = s;
    s *= ext[i];
  }
  return s;
}

// In-L2/L1 slab descriptor for zero-allocation StreamingChain consumer reads.
struct SlabOverride {
  int temp_slot = -1;
  int rank = 0;
  int n_nonstream = 0;
  int nonstream_axes[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  int ns_nblk[8] = {1, 1, 1, 1, 1, 1, 1, 1};
  const IndexRange* ns_rng[8] = {nullptr};
  const size_t* tile_offsets = nullptr;
  const double* data = nullptr;

  const double* locate(const Index* idx) const {
    size_t tid = 0;
    for (int i = 0; i < n_nonstream; ++i) {
      const size_t k = idx[nonstream_axes[i]].key();
      const auto& blk_vec = ns_rng[i]->range();
      size_t ord = k - blk_vec[0].key();
      if (ord >= static_cast<size_t>(ns_nblk[i]) || blk_vec[ord].key() != k) {
        ord = 0;
        for (int b = 0; b < ns_nblk[i]; ++b) {
          if (blk_vec[b].key() == k) { ord = static_cast<size_t>(b); break; }
        }
      }
      tid = tid * static_cast<size_t>(ns_nblk[i]) + ord;
    }
    return data + tile_offsets[tid];
  }
};

// Pack operand view into matrix of layout [tgt_tags[0], ..., tgt_tags[n_tgt-1]]
// in column-major order (tgt_tags[0] fastest).
// Tag encoding in op_axes and tgt_tags:
//   >= 0 : output axis index (0..out_rank-1)
//   <  0 : contracted k-axis tag (-1 - original_k_id)
//   -99  : dummy length-1 axis when K == 0 or M == 0 or N == 0
inline const double* pack_operand_view(
    const ExecState& st,
    const OperandViewDesc& ov,
    int n_op,
    const int* op_axes,
    int n_tgt,
    const int* tgt_tags,
    const size_t* tgt_ext,
    const size_t* tgt_orb_off,
    const Index* out_idx,
    const Index* k_idx_by_tag,   // indexed by (-1 - tag) for tag < 0
    bool apply_keigs,
    int n_keigs,
    const KDiagEigDesc* k_eigs,
    const int* k_order,          // k_order[ke.k_idx] gives tag (-1 - tag)
    std::vector<double>& ws_buf,
    bool force_copy = false,
    double extra_scale = 1.0,
    const SlabOverride* slab = nullptr) {
  // Check zero-copy direct identity match
  const bool need_keig = apply_keigs && (n_keigs > 0);
  if (!force_copy && !ov.is_linear_comb && !need_keig && extra_scale == 1.0 && n_op == n_tgt) {
    bool same = true;
    for (int i = 0; i < n_op; ++i) {
      if (op_axes[i] != tgt_tags[i]) {
        same = false;
        break;
      }
    }
    if (same) {
      Index blk_idx[8];
      for (int i = 0; i < n_op; ++i) {
        const int tg = op_axes[i];
        blk_idx[i] = (tg >= 0) ? out_idx[tg] : k_idx_by_tag[-1 - tg];
      }
      const int slot = ov.direct_slot;
      if (slab && slot == slab->temp_slot) return slab->locate(blk_idx);
      return locate_block_const(st.slots[slot].get(), st.slot_bases[slot], n_op, blk_idx);
    }
  }

  size_t total = 1;
  for (int t = 0; t < n_tgt; ++t) total *= tgt_ext[t];
  double* dst = auto_rt::AutoWorkspace::ensure(ws_buf, total);

  // Build mapping from each operand axis p in [0..n_op-1] to tgt coordinate position t
  int ov_p_to_tgt[8];
  Index ov_idx[8];
  size_t ov_orb_off[8];
  for (int p = 0; p < n_op; ++p) {
    const int tg = op_axes[p];
    int found_t = -1;
    for (int t = 0; t < n_tgt; ++t) {
      if (tgt_tags[t] == tg) {
        found_t = t;
        break;
      }
    }
    if (found_t < 0) {
      throw std::runtime_error("pack_operand_view: failed to match operand axis tag");
    }
    ov_p_to_tgt[p] = found_t;
    ov_idx[p] = (tg >= 0) ? out_idx[tg] : k_idx_by_tag[-1 - tg];
    ov_orb_off[p] = ov_idx[p].offset();
  }

  // K diagonal eigenvalue targets mapped to tgt position t
  int keig_tgt_pos[4];
  size_t keig_orb_off[4];
  int n_active_keig = 0;
  if (need_keig) {
    if (!st.eig) throw std::runtime_error("pack_operand_view: k_eigs requires diagonal Fock eig");
    for (int e = 0; e < n_keigs; ++e) {
      const int k_tag_num = k_order[k_eigs[e].k_idx];
      const int neg_tag = -1 - k_tag_num;
      int found_t = -1;
      for (int t = 0; t < n_tgt; ++t) {
        if (tgt_tags[t] == neg_tag) {
          found_t = t;
          break;
        }
      }
      if (found_t < 0) {
        throw std::runtime_error("pack_operand_view: failed to match k_eig axis");
      }
      keig_tgt_pos[n_active_keig] = found_t;
      keig_orb_off[n_active_keig] = tgt_orb_off[found_t];
      ++n_active_keig;
    }
  }

  const double* eig_ptr = st.eig ? st.eig->data() : nullptr;

  if (!ov.is_linear_comb) {
    // Single source term, perm = identity, weight = 1
    Index src_idx[8];
    for (int p = 0; p < n_op; ++p) src_idx[p] = ov_idx[p];
    const int slot = ov.direct_slot;
    const double* src = (slab && slot == slab->temp_slot)
        ? slab->locate(src_idx)
        : locate_block_const(st.slots[slot].get(), st.slot_bases[slot], n_op, src_idx);
    if (!src) return nullptr;

    size_t src_ext[8], src_stride[8];
    for (int p = 0; p < n_op; ++p) src_ext[p] = src_idx[p].size();
    compute_strides(n_op, src_ext, src_stride);

    size_t step_by_t[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int p = 0; p < n_op; ++p) step_by_t[ov_p_to_tgt[p]] += src_stride[p];

    if (n_tgt == 0) {
      dst[0] = extra_scale * src[0];
      return dst;
    }

    size_t d[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    size_t s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int t = 0; t < n_tgt; ++t) {
      d[t] = tgt_ext[t];
      s[t] = step_by_t[t];
    }

    if (n_active_keig == 0 && n_tgt <= 4) {
      size_t out_off = 0;
      for (size_t i3 = 0; i3 < d[3]; ++i3) {
        const size_t base3 = i3 * s[3];
        for (size_t i2 = 0; i2 < d[2]; ++i2) {
          const size_t base2 = base3 + i2 * s[2];
          for (size_t i1 = 0; i1 < d[1]; ++i1) {
            const double* sp = src + base2 + i1 * s[1];
            double* dp = dst + out_off;
            if (extra_scale == 1.0 && s[0] == 1) {
              std::copy_n(sp, d[0], dp);
            } else if (s[0] == 1) {
              for (size_t i0 = 0; i0 < d[0]; ++i0) dp[i0] = extra_scale * sp[i0];
            } else {
              for (size_t i0 = 0; i0 < d[0]; ++i0) dp[i0] = extra_scale * sp[i0 * s[0]];
            }
            out_off += d[0];
          }
        }
      }
      return dst;
    }

    if (n_active_keig == 0 && n_tgt <= 8) {
      size_t out_off = 0;
      for (size_t i7 = 0; i7 < d[7]; ++i7) {
        const size_t base7 = i7 * s[7];
        for (size_t i6 = 0; i6 < d[6]; ++i6) {
          const size_t base6 = base7 + i6 * s[6];
          for (size_t i5 = 0; i5 < d[5]; ++i5) {
            const size_t base5 = base6 + i5 * s[5];
            for (size_t i4 = 0; i4 < d[4]; ++i4) {
              const size_t base4 = base5 + i4 * s[4];
              for (size_t i3 = 0; i3 < d[3]; ++i3) {
                const size_t base3 = base4 + i3 * s[3];
                for (size_t i2 = 0; i2 < d[2]; ++i2) {
                  const size_t base2 = base3 + i2 * s[2];
                  for (size_t i1 = 0; i1 < d[1]; ++i1) {
                    const size_t base1 = base2 + i1 * s[1];
                    if (extra_scale == 1.0 && s[0] == 1) {
                      std::copy_n(src + base1, d[0], dst + out_off);
                      out_off += d[0];
                    } else {
                      for (size_t i0 = 0; i0 < d[0]; ++i0) {
                        dst[out_off++] = extra_scale * src[base1 + i0 * s[0]];
                      }
                    }
                  }
                }
              }
            }
          }
        }
      }
      return dst;
    }

    // With k_eigs
    size_t out_off = 0;
    size_t tc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (tc[7] = 0; tc[7] < d[7]; ++tc[7]) {
      for (tc[6] = 0; tc[6] < d[6]; ++tc[6]) {
        for (tc[5] = 0; tc[5] < d[5]; ++tc[5]) {
          for (tc[4] = 0; tc[4] < d[4]; ++tc[4]) {
            for (tc[3] = 0; tc[3] < d[3]; ++tc[3]) {
              for (tc[2] = 0; tc[2] < d[2]; ++tc[2]) {
                for (tc[1] = 0; tc[1] < d[1]; ++tc[1]) {
                  const size_t base1 = tc[1] * s[1] + tc[2] * s[2] + tc[3] * s[3] + tc[4] * s[4] +
                                       tc[5] * s[5] + tc[6] * s[6] + tc[7] * s[7];
                  for (tc[0] = 0; tc[0] < d[0]; ++tc[0]) {
                    double kw = extra_scale;
                    for (int e = 0; e < n_active_keig; ++e) {
                      kw *= eig_ptr[keig_orb_off[e] + tc[keig_tgt_pos[e]]];
                    }
                    dst[out_off++] = kw * src[base1 + tc[0] * s[0]];
                  }
                }
              }
            }
          }
        }
      }
    }
    return dst;
  }

  // Fast fused 1- or 2-term scalar-weight LinearCombView path for rank <= 4 (zero fill pass)
  size_t d[8] = {1, 1, 1, 1, 1, 1, 1, 1};
  for (int t = 0; t < n_tgt; ++t) d[t] = tgt_ext[t];

  if (n_active_keig == 0 && n_tgt <= 4) {
    struct FastLCTerm {
      const double* src;
      double w;
      size_t s[4];
    };
    FastLCTerm fterms[2];
    int nf = 0;
    bool ok_fast = true;
    for (int lti = 0; lti < ov.n_terms; ++lti) {
      const LinearTermSpec& lt = ov.terms[lti];
      if (!guard_active(lt.guard, st.diagonal, st.has_weight)) continue;
      if (weight_has_eig(lt.weight)) { ok_fast = false; break; }
      const double ws_val = extra_scale * eval_weight_scalar(lt.weight, st.e0, st.scalar_vals.data());
      if (ws_val == 0.0) continue;
      if (nf >= 2) { ok_fast = false; break; }
      Index src_idx[8];
      for (int p = 0; p < n_op; ++p) src_idx[lt.perm[p]] = ov_idx[p];
      const int slot = lt.tensor_slot;
      const double* src = (slab && slot == slab->temp_slot)
          ? slab->locate(src_idx)
          : locate_block_const(st.slots[slot].get(), st.slot_bases[slot], n_op, src_idx);
      if (!src) continue;
      size_t src_ext[8], src_stride[8];
      for (int p = 0; p < n_op; ++p) src_ext[p] = src_idx[p].size();
      compute_strides(n_op, src_ext, src_stride);
      size_t step_by_t[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      for (int p = 0; p < n_op; ++p) step_by_t[ov_p_to_tgt[p]] += src_stride[lt.perm[p]];
      fterms[nf].src = src;
      fterms[nf].w = ws_val;
      for (int t = 0; t < 4; ++t) fterms[nf].s[t] = step_by_t[t];
      ++nf;
    }
    if (ok_fast && nf == 0) {
      return nullptr;
    }
    if (ok_fast && nf == 1) {
      const double* s0 = fterms[0].src;
      const double w0 = fterms[0].w;
      const size_t* st0 = fterms[0].s;
      size_t out_off = 0;
      for (size_t i3 = 0; i3 < d[3]; ++i3) {
        const size_t b3 = i3 * st0[3];
        for (size_t i2 = 0; i2 < d[2]; ++i2) {
          const size_t b2 = b3 + i2 * st0[2];
          for (size_t i1 = 0; i1 < d[1]; ++i1) {
            const double* sp = s0 + b2 + i1 * st0[1];
            double* dp = dst + out_off;
            if (st0[0] == 1) {
              for (size_t i0 = 0; i0 < d[0]; ++i0) dp[i0] = w0 * sp[i0];
            } else {
              for (size_t i0 = 0; i0 < d[0]; ++i0) dp[i0] = w0 * sp[i0 * st0[0]];
            }
            out_off += d[0];
          }
        }
      }
      return dst;
    }
    if (ok_fast && nf == 2) {
      const double* s0 = fterms[0].src;
      const double w0 = fterms[0].w;
      const size_t* st0 = fterms[0].s;
      const double* s1 = fterms[1].src;
      const double w1 = fterms[1].w;
      const size_t* st1 = fterms[1].s;
      const bool unit0 = (st0[0] == 1 && st1[0] == 1);
      size_t out_off = 0;
      for (size_t i3 = 0; i3 < d[3]; ++i3) {
        const size_t b0_3 = i3 * st0[3], b1_3 = i3 * st1[3];
        for (size_t i2 = 0; i2 < d[2]; ++i2) {
          const size_t b0_2 = b0_3 + i2 * st0[2], b1_2 = b1_3 + i2 * st1[2];
          for (size_t i1 = 0; i1 < d[1]; ++i1) {
            const double* sp0 = s0 + b0_2 + i1 * st0[1];
            const double* sp1 = s1 + b1_2 + i1 * st1[1];
            double* dp = dst + out_off;
            if (unit0) {
              for (size_t i0 = 0; i0 < d[0]; ++i0) dp[i0] = w0 * sp0[i0] + w1 * sp1[i0];
            } else {
              for (size_t i0 = 0; i0 < d[0]; ++i0) dp[i0] = w0 * sp0[i0 * st0[0]] + w1 * sp1[i0 * st1[0]];
            }
            out_off += d[0];
          }
        }
      }
      return dst;
    }
  }

  // General LinearCombView pack (zero fill, then accumulate each active term)
  std::fill_n(dst, total, 0.0);
  bool any_term = false;

  for (int lti = 0; lti < ov.n_terms; ++lti) {
    const LinearTermSpec& lt = ov.terms[lti];
    if (!guard_active(lt.guard, st.diagonal, st.has_weight)) continue;

    // ov[p] reads src[lt.perm[p]] => src axis lt.perm[p] gets ov[p]
    Index src_idx[8];
    for (int p = 0; p < n_op; ++p) src_idx[lt.perm[p]] = ov_idx[p];
    const int slot = lt.tensor_slot;
    const double* src = (slab && slot == slab->temp_slot)
        ? slab->locate(src_idx)
        : locate_block_const(st.slots[slot].get(), st.slot_bases[slot], n_op, src_idx);
    if (!src) continue;
    any_term = true;

    size_t src_ext[8], src_stride[8];
    for (int p = 0; p < n_op; ++p) src_ext[p] = src_idx[p].size();
    compute_strides(n_op, src_ext, src_stride);

    size_t step_by_t[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int p = 0; p < n_op; ++p) step_by_t[ov_p_to_tgt[p]] += src_stride[lt.perm[p]];

    size_t s[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int t = 0; t < n_tgt; ++t) s[t] = step_by_t[t];

    const bool has_w_eig = weight_has_eig(lt.weight);
    if (!has_w_eig && n_active_keig == 0) {
      const double w_scalar = extra_scale * eval_weight_scalar(lt.weight, st.e0, st.scalar_vals.data());
      if (w_scalar == 0.0) continue;
      size_t out_off = 0;
      for (size_t i7 = 0; i7 < d[7]; ++i7) {
        const size_t base7 = i7 * s[7];
        for (size_t i6 = 0; i6 < d[6]; ++i6) {
          const size_t base6 = base7 + i6 * s[6];
          for (size_t i5 = 0; i5 < d[5]; ++i5) {
            const size_t base5 = base6 + i5 * s[5];
            for (size_t i4 = 0; i4 < d[4]; ++i4) {
              const size_t base4 = base5 + i4 * s[4];
              for (size_t i3 = 0; i3 < d[3]; ++i3) {
                const size_t base3 = base4 + i3 * s[3];
                for (size_t i2 = 0; i2 < d[2]; ++i2) {
                  const size_t base2 = base3 + i2 * s[2];
                  for (size_t i1 = 0; i1 < d[1]; ++i1) {
                    const size_t base1 = base2 + i1 * s[1];
                    for (size_t i0 = 0; i0 < d[0]; ++i0) {
                      dst[out_off++] += w_scalar * src[base1 + i0 * s[0]];
                    }
                  }
                }
              }
            }
          }
        }
      }
    } else {
      if (has_w_eig && !eig_ptr) {
        throw std::runtime_error("pack_operand_view: term weight uses eig without diagonal eig vector");
      }
      size_t out_off = 0;
      size_t tc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      size_t ov_coords[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      for (tc[7] = 0; tc[7] < d[7]; ++tc[7]) {
        for (tc[6] = 0; tc[6] < d[6]; ++tc[6]) {
          for (tc[5] = 0; tc[5] < d[5]; ++tc[5]) {
            for (tc[4] = 0; tc[4] < d[4]; ++tc[4]) {
              for (tc[3] = 0; tc[3] < d[3]; ++tc[3]) {
                for (tc[2] = 0; tc[2] < d[2]; ++tc[2]) {
                  for (tc[1] = 0; tc[1] < d[1]; ++tc[1]) {
                    const size_t base1 = tc[1] * s[1] + tc[2] * s[2] + tc[3] * s[3] + tc[4] * s[4] +
                                         tc[5] * s[5] + tc[6] * s[6] + tc[7] * s[7];
                    for (tc[0] = 0; tc[0] < d[0]; ++tc[0]) {
                      for (int p = 0; p < n_op; ++p) ov_coords[p] = tc[ov_p_to_tgt[p]];
                      double wval = extra_scale * eval_weight_elem(
                          lt.weight, st.e0, st.scalar_vals.data(), eig_ptr, ov_orb_off, ov_coords);
                      for (int e = 0; e < n_active_keig; ++e) {
                        wval *= eig_ptr[keig_orb_off[e] + tc[keig_tgt_pos[e]]];
                      }
                      dst[out_off++] += wval * src[base1 + tc[0] * s[0]];
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  return any_term ? dst : nullptr;
}

// Helper to scatter [M, N] DGEMM buffer into dst_block through c_unpack_perm and outer_weight.
inline void scatter_epilogue(
    const ExecState& st,
    const GemmSpec& g,
    const Index* out_idx,
    const size_t* mn_ext,
    const double* obuf,
    double* dst_block) {
  const int R = g.out_rank;
  size_t mn_stride[8];
  compute_strides(R, mn_ext, mn_stride);

  size_t dst_ext[8] = {1, 1, 1, 1, 1, 1, 1, 1};
  size_t ob_step[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  size_t out_orb_off[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int i = 0; i < R; ++i) {
    dst_ext[i] = out_idx[i].size();
    out_orb_off[i] = out_idx[i].offset();
    ob_step[i] = mn_stride[g.c_unpack_perm[i]];
  }

  const bool has_eig = weight_has_eig(g.outer_weight);
  const double* eig_ptr = st.eig ? st.eig->data() : nullptr;

  if (!has_eig) {
    const double alpha = eval_weight_scalar(g.outer_weight, st.e0, st.scalar_vals.data());
    if (alpha == 0.0) return;
    if (R <= 4) {
      size_t dst_off = 0;
      const size_t s0 = ob_step[0];
      for (size_t i3 = 0; i3 < dst_ext[3]; ++i3) {
        const size_t b3 = i3 * ob_step[3];
        for (size_t i2 = 0; i2 < dst_ext[2]; ++i2) {
          const size_t b2 = b3 + i2 * ob_step[2];
          for (size_t i1 = 0; i1 < dst_ext[1]; ++i1) {
            const double* op = obuf + b2 + i1 * ob_step[1];
            double* dp = dst_block + dst_off;
            if (s0 == 1) {
              for (size_t i0 = 0; i0 < dst_ext[0]; ++i0) dp[i0] += alpha * op[i0];
            } else {
              for (size_t i0 = 0; i0 < dst_ext[0]; ++i0) dp[i0] += alpha * op[i0 * s0];
            }
            dst_off += dst_ext[0];
          }
        }
      }
      return;
    }
    size_t dst_off = 0;
    for (size_t i7 = 0; i7 < dst_ext[7]; ++i7) {
      const size_t b7 = i7 * ob_step[7];
      for (size_t i6 = 0; i6 < dst_ext[6]; ++i6) {
        const size_t b6 = b7 + i6 * ob_step[6];
        for (size_t i5 = 0; i5 < dst_ext[5]; ++i5) {
          const size_t b5 = b6 + i5 * ob_step[5];
          for (size_t i4 = 0; i4 < dst_ext[4]; ++i4) {
            const size_t b4 = b5 + i4 * ob_step[4];
            for (size_t i3 = 0; i3 < dst_ext[3]; ++i3) {
              const size_t b3 = b4 + i3 * ob_step[3];
              for (size_t i2 = 0; i2 < dst_ext[2]; ++i2) {
                const size_t b2 = b3 + i2 * ob_step[2];
                for (size_t i1 = 0; i1 < dst_ext[1]; ++i1) {
                  const size_t b1 = b2 + i1 * ob_step[1];
                  for (size_t i0 = 0; i0 < dst_ext[0]; ++i0) {
                    dst_block[dst_off++] += alpha * obuf[b1 + i0 * ob_step[0]];
                  }
                }
              }
            }
          }
        }
      }
    }
    return;
  }

  if (!eig_ptr) throw std::runtime_error("scatter_epilogue: outer_weight uses eig without eig_ptr");
  size_t dst_off = 0;
  size_t oc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (oc[7] = 0; oc[7] < dst_ext[7]; ++oc[7]) {
    for (oc[6] = 0; oc[6] < dst_ext[6]; ++oc[6]) {
      for (oc[5] = 0; oc[5] < dst_ext[5]; ++oc[5]) {
        for (oc[4] = 0; oc[4] < dst_ext[4]; ++oc[4]) {
          for (oc[3] = 0; oc[3] < dst_ext[3]; ++oc[3]) {
            for (oc[2] = 0; oc[2] < dst_ext[2]; ++oc[2]) {
              for (oc[1] = 0; oc[1] < dst_ext[1]; ++oc[1]) {
                const size_t b1 = oc[1] * ob_step[1] + oc[2] * ob_step[2] + oc[3] * ob_step[3] +
                                  oc[4] * ob_step[4] + oc[5] * ob_step[5] + oc[6] * ob_step[6] +
                                  oc[7] * ob_step[7];
                for (oc[0] = 0; oc[0] < dst_ext[0]; ++oc[0]) {
                  const double w = eval_weight_elem(
                      g.outer_weight, st.e0, st.scalar_vals.data(), eig_ptr, out_orb_off, oc);
                  dst_block[dst_off++] += w * obuf[b1 + oc[0] * ob_step[0]];
                }
              }
            }
          }
        }
      }
    }
  }
}

// Compute DGEMM target layout tags & extents for opA and opB given out_idx and k_idx_by_tag.
inline void build_gemm_pack_descriptors(
    const GemmSpec& g,
    const Index* out_idx,
    const Index* k_idx_by_tag,
    int& M, int& N, int& K,
    int& n_tgtA, int* tgtA_tags, size_t* tgtA_ext, size_t* tgtA_off,
    int& n_tgtB, int* tgtB_tags, size_t* tgtB_ext, size_t* tgtB_off,
    size_t* mn_ext) {
  int k_tags[8];
  size_t k_ext[8];
  size_t k_off[8];
  K = 1;
  for (int ki = 0; ki < g.k_rank; ++ki) {
    const int k_orig = g.k_order[ki];
    k_tags[ki] = -1 - k_orig;
    k_ext[ki] = k_idx_by_tag[k_orig].size();
    k_off[ki] = k_idx_by_tag[k_orig].offset();
    K *= static_cast<int>(k_ext[ki]);
  }

  M = 1;
  for (int mi = 0; mi < g.nM; ++mi) {
    const size_t ex = out_idx[g.m_axes[mi]].size();
    mn_ext[mi] = ex;
    M *= static_cast<int>(ex);
  }
  N = 1;
  for (int ni = 0; ni < g.nN; ++ni) {
    const size_t ex = out_idx[g.n_axes[ni]].size();
    mn_ext[g.nM + ni] = ex;
    N *= static_cast<int>(ex);
  }

  n_tgtA = 0;
  if (!g.transA) {
    for (int mi = 0; mi < g.nM; ++mi) {
      tgtA_tags[n_tgtA] = g.m_axes[mi];
      tgtA_ext[n_tgtA] = out_idx[g.m_axes[mi]].size();
      tgtA_off[n_tgtA] = out_idx[g.m_axes[mi]].offset();
      ++n_tgtA;
    }
    for (int ki = 0; ki < g.k_rank; ++ki) {
      tgtA_tags[n_tgtA] = k_tags[ki];
      tgtA_ext[n_tgtA] = k_ext[ki];
      tgtA_off[n_tgtA] = k_off[ki];
      ++n_tgtA;
    }
  } else {
    for (int ki = 0; ki < g.k_rank; ++ki) {
      tgtA_tags[n_tgtA] = k_tags[ki];
      tgtA_ext[n_tgtA] = k_ext[ki];
      tgtA_off[n_tgtA] = k_off[ki];
      ++n_tgtA;
    }
    for (int mi = 0; mi < g.nM; ++mi) {
      tgtA_tags[n_tgtA] = g.m_axes[mi];
      tgtA_ext[n_tgtA] = out_idx[g.m_axes[mi]].size();
      tgtA_off[n_tgtA] = out_idx[g.m_axes[mi]].offset();
      ++n_tgtA;
    }
  }

  n_tgtB = 0;
  if (!g.transB) {
    for (int ki = 0; ki < g.k_rank; ++ki) {
      tgtB_tags[n_tgtB] = k_tags[ki];
      tgtB_ext[n_tgtB] = k_ext[ki];
      tgtB_off[n_tgtB] = k_off[ki];
      ++n_tgtB;
    }
    for (int ni = 0; ni < g.nN; ++ni) {
      tgtB_tags[n_tgtB] = g.n_axes[ni];
      tgtB_ext[n_tgtB] = out_idx[g.n_axes[ni]].size();
      tgtB_off[n_tgtB] = out_idx[g.n_axes[ni]].offset();
      ++n_tgtB;
    }
  } else {
    for (int ni = 0; ni < g.nN; ++ni) {
      tgtB_tags[n_tgtB] = g.n_axes[ni];
      tgtB_ext[n_tgtB] = out_idx[g.n_axes[ni]].size();
      tgtB_off[n_tgtB] = out_idx[g.n_axes[ni]].offset();
      ++n_tgtB;
    }
    for (int ki = 0; ki < g.k_rank; ++ki) {
      tgtB_tags[n_tgtB] = k_tags[ki];
      tgtB_ext[n_tgtB] = k_ext[ki];
      tgtB_off[n_tgtB] = k_off[ki];
      ++n_tgtB;
    }
  }
}

// Execute a single (out_tile, all k_tiles) GEMM block, writing either to dst_block directly
// or through scatter_epilogue. Note: ws must belong to the calling thread.
inline void execute_gemm_out_tile(
    const ExecState& st,
    const GemmSpec& g,
    const Index* out_idx,
    const std::vector<std::array<Index, 8>>& k_tiles,
    double* dst_block,
    auto_rt::AutoWorkspace& ws,
    bool force_obuf = false,
    const double* cached_gamma6 = nullptr,
    const SlabOverride* slab = nullptr) {
  if (!operand_view_has_active_term(g.opA, st.diagonal, st.has_weight) ||
      !operand_view_has_active_term(g.opB, st.diagonal, st.has_weight)) {
    return;
  }
  const bool need_epilogue = force_obuf || (!g.c_direct) || weight_has_eig(g.outer_weight);
  const double scalar_alpha = weight_has_eig(g.outer_weight)
                                  ? 1.0
                                  : eval_weight_scalar(g.outer_weight, st.e0, st.scalar_vals.data());
  if (!weight_has_eig(g.outer_weight) && scalar_alpha == 0.0) return;

  size_t mn_ext[8] = {1, 1, 1, 1, 1, 1, 1, 1};
  size_t out_sz = 1;
  for (int i = 0; i < g.out_rank; ++i) out_sz *= out_idx[i].size();

  double* obuf = nullptr;
  if (need_epilogue) {
    obuf = auto_rt::AutoWorkspace::ensure(ws.obuf, out_sz);
    std::fill_n(obuf, out_sz, 0.0);
  }

  for (size_t kt = 0; kt < k_tiles.size(); ++kt) {
    Index k_idx_by_tag[8];
    for (int ki = 0; ki < g.k_rank; ++ki) {
      k_idx_by_tag[g.k_order[ki]] = k_tiles[kt][ki];
    }

    int M = 1, N = 1, K = 1;
    int n_tgtA = 0, n_tgtB = 0;
    int tgtA_tags[8], tgtB_tags[8];
    size_t tgtA_ext[8], tgtA_off[8], tgtB_ext[8], tgtB_off[8];
    build_gemm_pack_descriptors(
        g, out_idx, k_idx_by_tag, M, N, K,
        n_tgtA, tgtA_tags, tgtA_ext, tgtA_off,
        n_tgtB, tgtB_tags, tgtB_ext, tgtB_off,
        mn_ext);

    const double* ptrA = cached_gamma6;
    if (!ptrA) {
      ptrA = pack_operand_view(
          st, g.opA, g.nA, g.opA_axes,
          n_tgtA, tgtA_tags, tgtA_ext, tgtA_off,
          out_idx, k_idx_by_tag,
          true, g.n_keigs, g.k_eigs, g.k_order, ws.b0,
          false, 1.0, slab);
    }
    if (!ptrA) continue;
    const double* ptrB = pack_operand_view(
        st, g.opB, g.nB, g.opB_axes,
        n_tgtB, tgtB_tags, tgtB_ext, tgtB_off,
        out_idx, k_idx_by_tag,
        false, 0, nullptr, g.k_order, ws.b1,
        false, 1.0, slab);
    if (!ptrB) continue;

    const int ldA = std::max(1, g.transA ? K : M);
    const int ldB = std::max(1, g.transB ? N : K);
    const int ldC = std::max(1, M);
    double* ptrC = need_epilogue ? obuf : dst_block;
    const double alpha = need_epilogue ? 1.0 : scalar_alpha;
    const double beta = 1.0;

    dgemm_(g.transA ? "T" : "N", g.transB ? "T" : "N",
           M, N, K, alpha, ptrA, ldA, ptrB, ldB, beta, ptrC, ldC);
  }

  if (need_epilogue) {
    scatter_epilogue(st, g, out_idx, mn_ext, obuf, dst_block);
  }
}

namespace detail_schur {
inline bool& tls_skip_aibj_output() noexcept {
  static thread_local bool flag = false;
  return flag;
}
inline bool& tls_only_aibj_input() noexcept {
  static thread_local bool flag = false;
  return flag;
}
}  // namespace detail_schur

// Thread-local scope guard instructing the V2 executor to skip writing the
// (closed, virt, closed, virt) aibj sector of residual "r" during exact
// Schur-complement iterations where A_DR is already evaluated via the fused Schur kernel.
struct ScopedSkipAibjOutput {
  bool prev = false;
  explicit ScopedSkipAibjOutput(const bool enable = true) noexcept
      : prev(detail_schur::tls_skip_aibj_output()) {
    detail_schur::tls_skip_aibj_output() = enable;
  }
  ~ScopedSkipAibjOutput() noexcept {
    detail_schur::tls_skip_aibj_output() = prev;
  }
  ScopedSkipAibjOutput(const ScopedSkipAibjOutput&) = delete;
  ScopedSkipAibjOutput& operator=(const ScopedSkipAibjOutput&) = delete;
};

// Thread-local scope guard instructing the V2 executor that input tensor "t2"
// is non-zero ONLY in its (closed, virt, closed, virt) aibj sector (used for
// exact A_RD * x_D^(0) evaluation during Schur-complement initialization).
struct ScopedOnlyAibjInput {
  bool prev = false;
  explicit ScopedOnlyAibjInput(const bool enable = true) noexcept
      : prev(detail_schur::tls_only_aibj_input()) {
    detail_schur::tls_only_aibj_input() = enable;
  }
  ~ScopedOnlyAibjInput() noexcept {
    detail_schur::tls_only_aibj_input() = prev;
  }
  ScopedOnlyAibjInput(const ScopedOnlyAibjInput&) = delete;
  ScopedOnlyAibjInput& operator=(const ScopedOnlyAibjInput&) = delete;
};

inline bool should_skip_aibj_output_table(const PlanTable& table,
                                          const int target_slot,
                                          const int out_rank,
                                          const int* out_spaces) noexcept {
  if (!detail_schur::tls_skip_aibj_output()) return false;
  if (target_slot != 0 || out_rank != 4 || table.num_outputs <= 0) return false;
  const char* name = table.tensor_names[0];
  return name && name[0] == 'r' && name[1] == '\0' &&
         out_spaces[0] == 0 && out_spaces[1] == 2 &&
         out_spaces[2] == 0 && out_spaces[3] == 2;
}

inline bool should_skip_aibj_output(const ExecState& st,
                                    const int target_slot,
                                    const int out_rank,
                                    const int* out_spaces) noexcept {
  return should_skip_aibj_output_table(st.table, target_slot, out_rank, out_spaces);
}

inline bool build_schur_active_plan(const PlanTable& table,
                                    const bool diagonal,
                                    const bool has_weight,
                                    const bool pair_k40,
                                    std::vector<uint8_t>& step_live,
                                    std::vector<uint8_t>& ext_needed) {
  const bool skip_out = detail_schur::tls_skip_aibj_output();
  const bool only_in = detail_schur::tls_only_aibj_input();
  if (!skip_out && !only_in) return false;
  if (table.num_outputs <= 0 || !table.tensor_names[0]) return false;
  const char* out0 = table.tensor_names[0];
  if (!(out0[0] == 'r' && out0[1] == '\0')) return false;

  int t2_slot = -1;
  if (only_in) {
    for (int s = table.first_ext; s < table.first_ext + table.num_ext; ++s) {
      const char* nm = table.tensor_names[s];
      if (nm && nm[0] == 't' && nm[1] == '2' && nm[2] == '\0') {
        t2_slot = s;
        break;
      }
    }
    if (t2_slot < 0) return false;
  }

  const size_t nslots = static_cast<size_t>(table.num_slots);
  const size_t nsteps = static_cast<size_t>(table.num_steps);
  std::vector<uint8_t> slot_nonzero(nslots, 0);
  for (int s = table.first_ext; s < table.first_ext + table.num_ext; ++s)
    slot_nonzero[static_cast<size_t>(s)] = 1;
  if (only_in && t2_slot >= 0)
    slot_nonzero[static_cast<size_t>(t2_slot)] = 0;  // handled per-sector below

  auto is_aibj_spaces4 = [](const int* sp) noexcept -> bool {
    return sp[0] == 0 && sp[1] == 2 && sp[2] == 0 && sp[3] == 2;
  };
  auto linear_term_reads_aibj_t2 = [&](const LinearTermSpec& lt, const int* view_spaces) noexcept -> bool {
    if (lt.rank != 4) return false;
    int src_sp[4] = {-1, -1, -1, -1};
    for (int p = 0; p < 4; ++p) {
      const int dst_ax = lt.perm[p];
      if (dst_ax < 0 || dst_ax >= 4) return false;
      src_sp[dst_ax] = view_spaces[p];
    }
    return is_aibj_spaces4(src_sp);
  };
  auto ov_nonzero = [&](const OperandViewDesc& ov) -> bool {
    if (!ov.is_linear_comb) {
      if (ov.direct_slot < 0) return false;
      if (only_in && ov.direct_slot == t2_slot)
        return ov.rank == 4 && is_aibj_spaces4(ov.spaces);
      return slot_nonzero[static_cast<size_t>(ov.direct_slot)] != 0;
    }
    for (int i = 0; i < ov.n_terms; ++i) {
      const LinearTermSpec& lt = ov.terms[i];
      if (!guard_active(lt.guard, diagonal, has_weight)) continue;
      if (only_in && lt.tensor_slot == t2_slot) {
        if (linear_term_reads_aibj_t2(lt, ov.spaces)) return true;
      } else if (slot_nonzero[static_cast<size_t>(lt.tensor_slot)] != 0) {
        return true;
      }
    }
    return false;
  };
  auto gemm_nonzero = [&](const GemmSpec& g) -> bool {
    if (!guard_active(g.guard, diagonal, has_weight)) return false;
    if (should_skip_aibj_output_table(table, g.target_slot, g.out_rank, g.out_spaces)) return false;
    return ov_nonzero(g.opA) && ov_nonzero(g.opB);
  };
  auto linear_nonzero = [&](const LinearSpec& ls) -> bool {
    if (should_skip_aibj_output_table(table, ls.target_slot, ls.out_rank, ls.out_spaces)) return false;
    for (int i = 0; i < ls.n_terms; ++i) {
      const LinearTermSpec& lt = ls.terms[i];
      if (!guard_active(lt.guard, diagonal, has_weight)) continue;
      if (only_in && lt.tensor_slot == t2_slot) {
        if (linear_term_reads_aibj_t2(lt, ls.out_spaces)) return true;
      } else if (slot_nonzero[static_cast<size_t>(lt.tensor_slot)] != 0) {
        return true;
      }
    }
    return false;
  };

  // Pass 1 (Forward): zero propagation & AllocTemp/FreeTemp pairing.
  std::vector<uint8_t> step_nonzero(nsteps, 0);
  std::vector<int> cur_alloc_step(nslots, -1);
  std::vector<int> matching_free_step(nsteps, -1);
  for (int si = 0; si < table.num_steps; ++si) {
    const StepRef& sr = table.steps[si];
    if (sr.kind == 0) {
      const size_t sl = static_cast<size_t>(sr.sub_idx);
      slot_nonzero[sl] = 0;
      cur_alloc_step[sl] = si;
    } else if (sr.kind == 1) {
      const size_t sl = static_cast<size_t>(sr.sub_idx);
      slot_nonzero[sl] = 0;
      if (cur_alloc_step[sl] >= 0) {
        matching_free_step[static_cast<size_t>(cur_alloc_step[sl])] = si;
        cur_alloc_step[sl] = -1;
      }
    } else if (sr.kind == 2) {
      const GemmSpec& g = table.gemms[sr.sub_idx];
      if (gemm_nonzero(g)) {
        step_nonzero[static_cast<size_t>(si)] = 1;
        slot_nonzero[static_cast<size_t>(g.target_slot)] = 1;
      }
    } else if (sr.kind == 3) {
      const LinearSpec& ls = table.linears[sr.sub_idx];
      if (linear_nonzero(ls)) {
        step_nonzero[static_cast<size_t>(si)] = 1;
        slot_nonzero[static_cast<size_t>(ls.target_slot)] = 1;
      }
    } else if (sr.kind == 4) {
      const DdotSpec& d = table.ddots[sr.sub_idx];
      if (guard_active(d.guard, diagonal, has_weight) &&
          ov_nonzero(d.opA) && (d.is_unary_trace || ov_nonzero(d.opB))) {
        step_nonzero[static_cast<size_t>(si)] = 1;
        slot_nonzero[static_cast<size_t>(d.target_slot)] = 1;
      }
    } else if (sr.kind == 5) {
      const PairedSpec& ps = table.paireds[sr.sub_idx];
      if (!should_skip_aibj_output_table(table, ps.target_slot, ps.out_rank, ps.out_spaces)) {
        bool any = false;
        if (pair_k40) {
          for (int i = 0; i < ps.hg_count && !any; ++i)
            if (gemm_nonzero(table.gemms[ps.hg_start + i])) any = true;
          if (!any && ps.hl_idx >= 0 && linear_nonzero(table.linears[ps.hl_idx])) any = true;
        } else {
          for (int i = 0; i < ps.fg_count && !any; ++i)
            if (gemm_nonzero(table.gemms[ps.fg_start + i])) any = true;
          if (!any && ps.fl_idx >= 0 && linear_nonzero(table.linears[ps.fl_idx])) any = true;
        }
        if (any) {
          step_nonzero[static_cast<size_t>(si)] = 1;
          slot_nonzero[static_cast<size_t>(ps.target_slot)] = 1;
        }
      }
    } else if (sr.kind == 6) {
      const OpaqueSpec& op = table.opaques[sr.sub_idx];
      if (guard_active(op.guard, diagonal, has_weight)) {
        step_nonzero[static_cast<size_t>(si)] = 1;
        if (op.out_slot >= 0) slot_nonzero[static_cast<size_t>(op.out_slot)] = 1;
      }
    } else if (sr.kind == 7) {
      const StreamChainSpec& sc = table.streams[sr.sub_idx];
      const size_t tsl = static_cast<size_t>(sc.temp_slot);
      slot_nonzero[tsl] = 0;
      for (int pi = 0; pi < sc.prod_count; ++pi) {
        const StreamProdSpec& pr = table.stream_prods[sc.prod_start + pi];
        const bool nz = (pr.kind == 0)
            ? gemm_nonzero(table.gemms[pr.op_idx])
            : linear_nonzero(table.linears[pr.op_idx]);
        if (nz) slot_nonzero[tsl] = 1;
      }
      bool any_sink = false;
      for (int ski = 0; ski < sc.sink_count; ++ski) {
        const StreamSinkSpec& sk = table.stream_sinks[sc.sink_start + ski];
        const bool nz = (sk.kind == 0)
            ? gemm_nonzero(table.gemms[sk.op_idx])
            : linear_nonzero(table.linears[sk.op_idx]);
        if (nz) {
          any_sink = true;
          slot_nonzero[static_cast<size_t>(sk.target_slot)] = 1;
        }
      }
      slot_nonzero[tsl] = 0;
      if (any_sink) step_nonzero[static_cast<size_t>(si)] = 1;
    }
  }

  // Pass 2 (Backward): liveness propagation from output slots back to producers & external slots.
  step_live.assign(nsteps, 0);
  ext_needed.assign(nslots, 0);
  std::vector<uint8_t> slot_live(nslots, 0);
  for (int i = 0; i < table.num_outputs; ++i)
    slot_live[static_cast<size_t>(i)] = 1;

  auto mark_slot_read = [&](const int sl) {
    if (sl < 0) return;
    const size_t u = static_cast<size_t>(sl);
    if (sl >= table.first_temp) slot_live[u] = 1;
    else if (sl >= table.first_ext) ext_needed[u] = 1;
  };
  auto mark_weight_reads = [&](const WeightExpr& w) {
    for (int ti = 0; ti < w.n_terms; ++ti)
      for (int ai = 0; ai < w.terms[ti].n_atoms; ++ai)
        if (w.terms[ti].atoms[ai].kind == 2)
          mark_slot_read(w.terms[ti].atoms[ai].id);
  };
  auto mark_ov_reads = [&](const OperandViewDesc& ov) {
    if (!ov.is_linear_comb) {
      mark_slot_read(ov.direct_slot);
    } else {
      for (int i = 0; i < ov.n_terms; ++i) {
        const LinearTermSpec& lt = ov.terms[i];
        if (!guard_active(lt.guard, diagonal, has_weight)) continue;
        mark_slot_read(lt.tensor_slot);
        mark_weight_reads(lt.weight);
      }
    }
  };
  auto mark_gemm_reads = [&](const GemmSpec& g) {
    mark_ov_reads(g.opA);
    mark_ov_reads(g.opB);
    mark_weight_reads(g.outer_weight);
  };
  auto mark_linear_reads = [&](const LinearSpec& ls) {
    for (int i = 0; i < ls.n_terms; ++i) {
      if (!guard_active(ls.terms[i].guard, diagonal, has_weight)) continue;
      mark_slot_read(ls.terms[i].tensor_slot);
      mark_weight_reads(ls.terms[i].weight);
    }
  };

  for (int si = table.num_steps - 1; si >= 0; --si) {
    const StepRef& sr = table.steps[si];
    if (sr.kind == 1) {
      slot_live[static_cast<size_t>(sr.sub_idx)] = 0;
      continue;
    }
    if (sr.kind == 0) {
      const size_t sl = static_cast<size_t>(sr.sub_idx);
      if (slot_live[sl]) {
        step_live[static_cast<size_t>(si)] = 1;
        const int fsi = matching_free_step[static_cast<size_t>(si)];
        if (fsi >= 0) step_live[static_cast<size_t>(fsi)] = 1;
      }
      slot_live[sl] = 0;
      continue;
    }
    if (!step_nonzero[static_cast<size_t>(si)]) continue;
    if (sr.kind == 2) {
      const GemmSpec& g = table.gemms[sr.sub_idx];
      if (slot_live[static_cast<size_t>(g.target_slot)]) {
        step_live[static_cast<size_t>(si)] = 1;
        mark_gemm_reads(g);
      }
    } else if (sr.kind == 3) {
      const LinearSpec& ls = table.linears[sr.sub_idx];
      if (slot_live[static_cast<size_t>(ls.target_slot)]) {
        step_live[static_cast<size_t>(si)] = 1;
        mark_linear_reads(ls);
      }
    } else if (sr.kind == 4) {
      const DdotSpec& d = table.ddots[sr.sub_idx];
      if (slot_live[static_cast<size_t>(d.target_slot)]) {
        step_live[static_cast<size_t>(si)] = 1;
        mark_ov_reads(d.opA);
        if (!d.is_unary_trace) mark_ov_reads(d.opB);
        mark_weight_reads(d.outer_weight);
      }
    } else if (sr.kind == 5) {
      const PairedSpec& ps = table.paireds[sr.sub_idx];
      if (slot_live[static_cast<size_t>(ps.target_slot)]) {
        step_live[static_cast<size_t>(si)] = 1;
        if (pair_k40) {
          for (int i = 0; i < ps.hg_count; ++i) mark_gemm_reads(table.gemms[ps.hg_start + i]);
          if (ps.hl_idx >= 0) mark_linear_reads(table.linears[ps.hl_idx]);
        } else {
          for (int i = 0; i < ps.fg_count; ++i) mark_gemm_reads(table.gemms[ps.fg_start + i]);
          if (ps.fl_idx >= 0) mark_linear_reads(table.linears[ps.fl_idx]);
        }
      }
    } else if (sr.kind == 6) {
      const OpaqueSpec& op = table.opaques[sr.sub_idx];
      if (op.out_slot < 0 || slot_live[static_cast<size_t>(op.out_slot)]) {
        step_live[static_cast<size_t>(si)] = 1;
        for (int i = 0; i < op.n_inputs; ++i) mark_slot_read(op.input_slots[i]);
      }
    } else if (sr.kind == 7) {
      const StreamChainSpec& sc = table.streams[sr.sub_idx];
      bool any_live = false;
      for (int ski = 0; ski < sc.sink_count && !any_live; ++ski) {
        const StreamSinkSpec& sk = table.stream_sinks[sc.sink_start + ski];
        if (slot_live[static_cast<size_t>(sk.target_slot)]) any_live = true;
      }
      if (any_live) {
        step_live[static_cast<size_t>(si)] = 1;
        for (int pi = 0; pi < sc.prod_count; ++pi) {
          const StreamProdSpec& pr = table.stream_prods[sc.prod_start + pi];
          if (pr.kind == 0) mark_gemm_reads(table.gemms[pr.op_idx]);
          else mark_linear_reads(table.linears[pr.op_idx]);
        }
        for (int ski = 0; ski < sc.sink_count; ++ski) {
          const StreamSinkSpec& sk = table.stream_sinks[sc.sink_start + ski];
          if (sk.kind == 0) mark_gemm_reads(table.gemms[sk.op_idx]);
          else mark_linear_reads(table.linears[sk.op_idx]);
        }
        slot_live[static_cast<size_t>(sc.temp_slot)] = 0;
      }
    }
  }
  return true;
}

inline void run_gemm_step(ExecState& st, const GemmSpec& g) {
  if (!guard_active(g.guard, st.diagonal, st.has_weight)) return;
  if (should_skip_aibj_output(st, g.target_slot, g.out_rank, g.out_spaces)) return;
  if (!operand_view_has_active_term(g.opA, st.diagonal, st.has_weight) ||
      !operand_view_has_active_term(g.opB, st.diagonal, st.has_weight)) {
    return;
  }
  if (!weight_has_eig(g.outer_weight) &&
      eval_weight_scalar(g.outer_weight, st.e0, st.scalar_vals.data()) == 0.0) {
    return;
  }

  // Handle lazy large-Gamma (>=6) resolution + optional ResidualGammaCache / L3 coalescing
  std::shared_ptr<Tensor> lazy_A;
  std::shared_ptr<Tensor> lazy_B;
  const int lazy_slotA = (!g.opA.is_linear_comb) ? g.opA.direct_slot : -1;
  const int lazy_slotB = (!g.opB.is_linear_comb) ? g.opB.direct_slot : -1;
  const double* cached_gamma6 = nullptr;

  if (g.is_gamma6 && g.nA == 6 && !g.opA.is_linear_comb) {
    const int slotA = g.opA.direct_slot;
    const int gid = parse_gamma_id(st.table.tensor_names[slotA]);
    if (gid < 0) throw std::runtime_error("is_gamma6 operand is not a Gamma* tensor");

#ifndef SMITH_V2_MOCK_TENSOR
    auto* rcache = static_cast<CASPT2::ResidualGammaCache*>(st.gamma_cache);
    const IndexRange& act_rng = *st.pindex[1];
    if (rcache != nullptr && act_rng.nblock() == 1 && act_rng.size() >= 4 &&
        g.k_rank == 3 && g.out_rank == 4 && g.nM == 3 && g.nN == 1 && !g.opB.is_linear_comb &&
        g.n_keigs == 0) {
      const Index x = act_rng.front();
      const size_t nact = static_cast<size_t>(x.size());
      // Construct layout-unique canonical cache key from (gid, transA, opA axis role in m0..m2 / k0..k2)
      uint64_t lkey = static_cast<uint64_t>(gid);
      lkey = (lkey * 1315423911ULL) ^ (g.transA ? 1ULL : 2ULL);
      for (int i = 0; i < 6; ++i) {
        int canon = 99;
        if (g.opA_axes[i] >= 0) {
          for (int mi = 0; mi < 3; ++mi) if (g.m_axes[mi] == g.opA_axes[i]) { canon = mi; break; }
        } else {
          for (int ki = 0; ki < 3; ++ki) if (-1 - g.k_order[ki] == g.opA_axes[i]) { canon = 3 + ki; break; }
        }
        lkey = (lkey * 33ULL) ^ static_cast<uint64_t>(canon + 16);
      }

      cached_gamma6 = rcache->packed_gamma6(
          lkey, nact,
          [&]() -> std::shared_ptr<Tensor> { return st.resolve_gamma(gid); },
          [&](const Tensor& gamma, double* out_buf) {
            ExecState tmp_st = st;
            tmp_st.slots[slotA] = std::shared_ptr<Tensor>(
                const_cast<Tensor*>(&gamma), [](Tensor*) {});
            tmp_st.slot_bases[slotA] = gamma.storage_window().local_data();
            Index fake_out[8];
            for (int mi = 0; mi < 3; ++mi) fake_out[g.m_axes[mi]] = x;
            fake_out[g.n_axes[0]] = x;
            Index fake_k[8];
            for (int ki = 0; ki < 3; ++ki) fake_k[g.k_order[ki]] = x;
            int M = 0, N = 0, K = 0, n_tgtA = 0, n_tgtB = 0;
            int tgtA_tags[8], tgtB_tags[8];
            size_t tgtA_ext[8], tgtA_off[8], tgtB_ext[8], tgtB_off[8], mn_ext[8];
            build_gemm_pack_descriptors(
                g, fake_out, fake_k, M, N, K,
                n_tgtA, tgtA_tags, tgtA_ext, tgtA_off,
                n_tgtB, tgtB_tags, tgtB_ext, tgtB_off, mn_ext);
            std::vector<double> tmp_vec;
            const double* packed = pack_operand_view(
                tmp_st, g.opA, g.nA, g.opA_axes,
                n_tgtA, tgtA_tags, tgtA_ext, tgtA_off,
                fake_out, fake_k,
                false, 0, nullptr, g.k_order, tmp_vec, true, 1.0);
            if (packed) std::copy_n(packed, static_cast<size_t>(M) * static_cast<size_t>(K), out_buf);
            else std::fill_n(out_buf, static_cast<size_t>(M) * static_cast<size_t>(K), 0.0);
          });
    }
#endif
  }

  if (!cached_gamma6 && lazy_slotA >= 0 && st.lazy_large_gamma[lazy_slotA] && !st.slots[lazy_slotA]) {
    const int gid = parse_gamma_id(st.table.tensor_names[lazy_slotA]);
    if (gid < 0) throw std::runtime_error("lazy_large_gamma opA is not a Gamma* tensor");
    lazy_A = st.resolve_gamma(gid);
    if (!lazy_A) throw std::runtime_error("resolve_gamma returned null for lazy opA");
    st.slots[lazy_slotA] = lazy_A;
    st.refresh_slot_base(lazy_slotA);
  } else if (!cached_gamma6 && lazy_slotA >= 0 && !st.slot_bases[lazy_slotA] && st.slots[lazy_slotA]) {
    st.refresh_slot_base(lazy_slotA);
  }

  if (lazy_slotB >= 0 && st.lazy_large_gamma[lazy_slotB] && !st.slots[lazy_slotB]) {
    const int gid = parse_gamma_id(st.table.tensor_names[lazy_slotB]);
    if (gid < 0) throw std::runtime_error("lazy_large_gamma opB is not a Gamma* tensor");
    lazy_B = st.resolve_gamma(gid);
    if (!lazy_B) throw std::runtime_error("resolve_gamma returned null for lazy opB");
    st.slots[lazy_slotB] = lazy_B;
    st.refresh_slot_base(lazy_slotB);
  } else if (lazy_slotB >= 0 && !st.slot_bases[lazy_slotB] && st.slots[lazy_slotB]) {
    st.refresh_slot_base(lazy_slotB);
  }

  std::vector<std::array<Index, 8>> out_tiles;
  enumerate_tiles<8>(st.pindex, g.out_rank, g.out_spaces, out_tiles);

  std::vector<std::array<Index, 8>> k_tiles;
  enumerate_tiles<8>(st.pindex, g.k_rank, g.k_spaces, k_tiles);

  Tensor* dst_t = st.slots[g.target_slot].get();
  double* dst_base = const_cast<double*>(st.slot_bases[g.target_slot]);
  const double scalar_alpha = weight_has_eig(g.outer_weight)
                                  ? 1.0
                                  : eval_weight_scalar(g.outer_weight, st.e0, st.scalar_vals.data());

#ifndef SMITH_V2_MOCK_TENSOR
  // L3-aware free-index coalescing for cached 6-index Gamma steps when external range has multiple tiles
  if (cached_gamma6 && g.nN == 1 && g.k_rank == 3 && g.nM == 3 && out_tiles.size() > 1) {
    const int nact = st.pindex[1]->size();
    const size_t k_dim = static_cast<size_t>(nact) * nact * nact;
    const size_t gamma_bytes = k_dim * k_dim * sizeof(double);
    const int ext_ax = g.n_axes[0];
    const IndexRange& ext_rng = *st.pindex[static_cast<size_t>(g.out_spaces[ext_ax])];
    if (CASPT2::residual_gamma_coalesce_enabled(gamma_bytes) && ext_rng.nblock() > 1 && mpi__->size() == 1) {
      const Index x = st.pindex[1]->front();
      const auto& ext_blocks = ext_rng.range();
      const size_t nb = ext_blocks.size();
      std::vector<size_t> col_offs(nb);
      size_t total_ext = 0;
      for (size_t i = 0; i < nb; ++i) {
        col_offs[i] = total_ext;
        total_ext += ext_blocks[i].size();
      }
      const int K_int = static_cast<int>(k_dim);
      const int M_int = static_cast<int>(k_dim);
      const int N_tot = static_cast<int>(total_ext);
      std::vector<double> b_all(k_dim * total_ext);
      std::vector<double> c_all(M_int * total_ext);

      ::bagel::thread_budget::ParallelExceptionSlot pack_exc;
#ifdef _OPENMP
      const int nth = std::min<int>(::bagel::thread_budget::worker_threads(), static_cast<int>(nb));
      #pragma omp parallel num_threads(nth) proc_bind(close) if (nth > 1)
#endif
      {
        auto_rt::AutoWorkspace& ws = st.thread_ws();
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (size_t bi = 0; bi < nb; ++bi) {
          if (pack_exc.has_exception()) continue;
          pack_exc.run([&]() {
          Index fake_out[8];
          for (int mi = 0; mi < 3; ++mi) fake_out[g.m_axes[mi]] = x;
          fake_out[ext_ax] = ext_blocks[bi];
          Index fake_k[8];
          for (int ki = 0; ki < 3; ++ki) fake_k[g.k_order[ki]] = x;
          int m_b = 0, n_b = 0, k_b = 0, nA_b = 0, nB_b = 0;
          int tA[8], tB[8];
          size_t eA[8], oA[8], eB[8], oB[8], mn_b[8];
          build_gemm_pack_descriptors(g, fake_out, fake_k, m_b, n_b, k_b, nA_b, tA, eA, oA, nB_b, tB, eB, oB, mn_b);
          const double* ptrB = pack_operand_view(
              st, g.opB, g.nB, g.opB_axes,
              nB_b, tB, eB, oB, fake_out, fake_k,
              false, 0, nullptr, g.k_order, ws.b1);
          const size_t ne = ext_blocks[bi].size();
          if (!ptrB) {
            if (!g.transB) {
              std::fill_n(b_all.data() + col_offs[bi] * k_dim, k_dim * ne, 0.0);
            } else {
              for (size_t ik = 0; ik < k_dim; ++ik)
                std::fill_n(b_all.data() + col_offs[bi] + ik * total_ext, ne, 0.0);
            }
          } else if (!g.transB) {
            std::copy_n(ptrB, k_dim * ne, b_all.data() + col_offs[bi] * k_dim);
          } else {
            // ptrB is [ne, k_dim] -> store slices at [ie + total_ext * ik]
            for (size_t ik = 0; ik < k_dim; ++ik) {
              double* dst_row = b_all.data() + col_offs[bi] + ik * total_ext;
              for (size_t ie = 0; ie < ne; ++ie) dst_row[ie] = ptrB[ie + ne * ik];
            }
          }
          });
        }
      }
      pack_exc.rethrow_if_any();

      const int ldA = K_int;
      const int ldB = g.transB ? N_tot : K_int;
      dgemm_(g.transA ? "T" : "N", g.transB ? "T" : "N",
             M_int, N_tot, K_int, 1.0, cached_gamma6, ldA, b_all.data(), ldB, 0.0, c_all.data(), M_int);

      ::bagel::thread_budget::ParallelExceptionSlot scatter_exc;
#ifdef _OPENMP
      #pragma omp parallel num_threads(nth) proc_bind(close) if (nth > 1)
#endif
      {
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (size_t bi = 0; bi < nb; ++bi) {
          if (scatter_exc.has_exception()) continue;
          scatter_exc.run([&]() {
          Index out_idx[8];
          for (int mi = 0; mi < 3; ++mi) out_idx[g.m_axes[mi]] = x;
          out_idx[ext_ax] = ext_blocks[bi];
          double* dst_block = locate_block_mut(dst_t, dst_base, g.out_rank, out_idx);
          const size_t ne = ext_blocks[bi].size();
          const double* c_slice = c_all.data() + col_offs[bi] * M_int;
          if (g.c_direct && !weight_has_eig(g.outer_weight)) {
            const size_t n_el = static_cast<size_t>(M_int) * ne;
            for (size_t p = 0; p < n_el; ++p) dst_block[p] += scalar_alpha * c_slice[p];
          } else {
            size_t mn_e[8] = {static_cast<size_t>(x.size()), static_cast<size_t>(x.size()),
                              static_cast<size_t>(x.size()), ne, 1, 1, 1, 1};
            scatter_epilogue(st, g, out_idx, mn_e, c_slice, dst_block);
          }
          });
        }
      }
      scatter_exc.rethrow_if_any();
      return;
    }
  }
#endif

  size_t est_ops = 1;
  if (auto_rt::v2_small_work_enabled()) {
    for (int i = 0; i < g.out_rank; ++i) est_ops *= static_cast<size_t>(st.pindex[g.out_spaces[i]]->size());
    for (int i = 0; i < g.k_rank; ++i) est_ops *= static_cast<size_t>(st.pindex[g.k_spaces[i]]->size());
  }
  const bool run_serial_small = auto_rt::v2_small_work_enabled() && (est_ops < 65536ULL);

  const int wth =
#ifndef SMITH_V2_MOCK_TENSOR
      ::bagel::thread_budget::worker_threads();
#elif defined(_OPENMP)
      (!omp_in_parallel() ? omp_get_max_threads() : 1);
#else
      1;
#endif

  if (!run_serial_small &&
      (out_tiles.size() >= 4 ||
       (out_tiles.size() >= 2 && wth > 1 && (out_tiles.size() >= static_cast<size_t>(wth) || k_tiles.size() < 2)))) {
    auto_rt::run_parallel_tiles(out_tiles.size(), [&](size_t ti) {
      auto_rt::AutoWorkspace& ws = st.thread_ws();
      const Index* out_idx = out_tiles[ti].data();
      double* dst_block = locate_block_mut(dst_t, dst_base, g.out_rank, out_idx);
      execute_gemm_out_tile(st, g, out_idx, k_tiles, dst_block, ws, false, cached_gamma6);
    });
  } else if (!run_serial_small && k_tiles.size() >= 2 && wth > 1) {
    // Dual-level OpenMP fallback: out_tiles < 4 -> parallel reduction over k_tiles!
    for (size_t ti = 0; ti < out_tiles.size(); ++ti) {
      const Index* out_idx = out_tiles[ti].data();
      double* dst_block = locate_block_mut(dst_t, dst_base, g.out_rank, out_idx);
      size_t out_sz = 1;
      for (int i = 0; i < g.out_rank; ++i) out_sz *= out_idx[i].size();
      const bool need_epilogue = (!g.c_direct) || weight_has_eig(g.outer_weight);
      size_t mn_ext[8] = {1, 1, 1, 1, 1, 1, 1, 1};
      for (int mi = 0; mi < g.nM; ++mi) mn_ext[mi] = out_idx[g.m_axes[mi]].size();
      for (int ni = 0; ni < g.nN; ++ni) mn_ext[g.nM + ni] = out_idx[g.n_axes[ni]].size();

#ifdef _OPENMP
      const int nth = std::min<int>(wth, static_cast<int>(k_tiles.size()));
      if (nth > 1) {
        double* accum_ptr = auto_rt::AutoWorkspace::ensure(st.k_red_accum, static_cast<size_t>(nth) * out_sz);
        std::fill_n(accum_ptr, static_cast<size_t>(nth) * out_sz, 0.0);
#ifndef SMITH_V2_MOCK_TENSOR
        ::bagel::thread_budget::ParallelExceptionSlot k_exc;
#endif
        #pragma omp parallel num_threads(nth) proc_bind(close)
        {
#ifndef SMITH_V2_MOCK_TENSOR
          ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(1);
#elif defined(HAVE_MKL_H)
          const int prev_mkl = mkl_set_num_threads_local(1);
#endif
          const int tid = omp_get_thread_num();
          auto_rt::AutoWorkspace& ws = st.thread_ws();
          double* tbuf = accum_ptr + static_cast<size_t>(tid) * out_sz;
          #pragma omp for schedule(static)
          for (size_t kt = 0; kt < k_tiles.size(); ++kt) {
#ifndef SMITH_V2_MOCK_TENSOR
            if (k_exc.has_exception()) continue;
            k_exc.run([&]() {
#endif
            Index k_idx_by_tag[8];
            for (int ki = 0; ki < g.k_rank; ++ki) k_idx_by_tag[g.k_order[ki]] = k_tiles[kt][ki];
            int M = 1, N = 1, K = 1, n_tgtA = 0, n_tgtB = 0;
            int tgtA_tags[8], tgtB_tags[8];
            size_t tgtA_ext[8], tgtA_off[8], tgtB_ext[8], tgtB_off[8], mn_loc[8];
            build_gemm_pack_descriptors(
                g, out_idx, k_idx_by_tag, M, N, K,
                n_tgtA, tgtA_tags, tgtA_ext, tgtA_off,
                n_tgtB, tgtB_tags, tgtB_ext, tgtB_off, mn_loc);
            const double* ptrA = cached_gamma6;
            if (!ptrA) {
              ptrA = pack_operand_view(
                  st, g.opA, g.nA, g.opA_axes,
                  n_tgtA, tgtA_tags, tgtA_ext, tgtA_off,
                  out_idx, k_idx_by_tag,
                  true, g.n_keigs, g.k_eigs, g.k_order, ws.b0);
            }
            const double* ptrB = ptrA ? pack_operand_view(
                st, g.opB, g.nB, g.opB_axes,
                n_tgtB, tgtB_tags, tgtB_ext, tgtB_off,
                out_idx, k_idx_by_tag,
                false, 0, nullptr, g.k_order, ws.b1) : nullptr;
            if (ptrA && ptrB) {
              const int ldA = std::max(1, g.transA ? K : M);
              const int ldB = std::max(1, g.transB ? N : K);
              dgemm_(g.transA ? "T" : "N", g.transB ? "T" : "N",
                     M, N, K, 1.0, ptrA, ldA, ptrB, ldB, 1.0, tbuf, std::max(1, M));
            }
#ifndef SMITH_V2_MOCK_TENSOR
            });
#endif
          }
#if defined(SMITH_V2_MOCK_TENSOR) && defined(HAVE_MKL_H)
          mkl_set_num_threads_local(prev_mkl);
#endif
        }
#ifndef SMITH_V2_MOCK_TENSOR
        k_exc.rethrow_if_any();
#endif
        auto_rt::AutoWorkspace& ws0 = st.thread_ws();
        double* red = auto_rt::AutoWorkspace::ensure(ws0.obuf, out_sz);
        std::copy_n(accum_ptr, out_sz, red);
        for (int t = 1; t < nth; ++t) {
          const double* tb = accum_ptr + static_cast<size_t>(t) * out_sz;
          for (size_t p = 0; p < out_sz; ++p) red[p] += tb[p];
        }
        if (need_epilogue) {
          scatter_epilogue(st, g, out_idx, mn_ext, red, dst_block);
        } else {
          for (size_t p = 0; p < out_sz; ++p) dst_block[p] += scalar_alpha * red[p];
        }
        continue;
      }
#endif
      auto_rt::AutoWorkspace& ws = st.thread_ws();
      execute_gemm_out_tile(st, g, out_idx, k_tiles, dst_block, ws, false, cached_gamma6);
    }
  } else {
    auto_rt::AutoWorkspace& ws = st.thread_ws();
    for (size_t ti = 0; ti < out_tiles.size(); ++ti) {
      const Index* out_idx = out_tiles[ti].data();
      double* dst_block = locate_block_mut(dst_t, dst_base, g.out_rank, out_idx);
      execute_gemm_out_tile(st, g, out_idx, k_tiles, dst_block, ws, false, cached_gamma6);
    }
  }

  if (lazy_A) {
    st.slots[lazy_slotA].reset();
    st.slot_bases[lazy_slotA] = nullptr;
  }
  if (lazy_B) {
    st.slots[lazy_slotB].reset();
    st.slot_bases[lazy_slotB] = nullptr;
  }
}

inline void run_linear_tile_into_buf(
    const ExecState& st,
    const LinearSpec& ls,
    const Index* out_idx,
    double* dst_block,
    bool allow_rank0 = true,
    const SlabOverride* slab = nullptr) {
  const int R = ls.out_rank;
  if (R == 0) {
    if (!allow_rank0) return;
    double delta = 0.0;
    for (int lti = 0; lti < ls.n_terms; ++lti) {
      const LinearTermSpec& lt = ls.terms[lti];
      if (!guard_active(lt.guard, st.diagonal, st.has_weight)) continue;
      const double w = eval_weight_scalar(lt.weight, st.e0, st.scalar_vals.data());
      delta += w * st.scalar_vals[lt.tensor_slot];
    }
    const_cast<ExecState&>(st).add_rank0_delta(ls.target_slot, delta);
    return;
  }

  size_t dst_ext[8] = {1, 1, 1, 1, 1, 1, 1, 1};
  size_t out_orb_off[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int i = 0; i < R; ++i) {
    dst_ext[i] = out_idx[i].size();
    out_orb_off[i] = out_idx[i].offset();
  }
  const double* eig_ptr = st.eig ? st.eig->data() : nullptr;

  for (int lti = 0; lti < ls.n_terms; ++lti) {
    const LinearTermSpec& lt = ls.terms[lti];
    if (!guard_active(lt.guard, st.diagonal, st.has_weight)) continue;

    Index src_idx[8];
    for (int i = 0; i < R; ++i) src_idx[lt.perm[i]] = out_idx[i];
    const int sslot = lt.tensor_slot;
    const double* src = (slab && sslot == slab->temp_slot)
        ? slab->locate(src_idx)
        : locate_block_const(st.slots[sslot].get(), st.slot_bases[sslot], R, src_idx);
    if (!src) continue;

    size_t src_ext[8], src_stride[8];
    for (int i = 0; i < R; ++i) src_ext[i] = src_idx[i].size();
    compute_strides(R, src_ext, src_stride);

    size_t step[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int i = 0; i < R; ++i) step[i] = src_stride[lt.perm[i]];

    if (!weight_has_eig(lt.weight)) {
      const double w = eval_weight_scalar(lt.weight, st.e0, st.scalar_vals.data());
      if (w == 0.0) continue;
      size_t off = 0;
      for (size_t i7 = 0; i7 < dst_ext[7]; ++i7) {
        const size_t b7 = i7 * step[7];
        for (size_t i6 = 0; i6 < dst_ext[6]; ++i6) {
          const size_t b6 = b7 + i6 * step[6];
          for (size_t i5 = 0; i5 < dst_ext[5]; ++i5) {
            const size_t b5 = b6 + i5 * step[5];
            for (size_t i4 = 0; i4 < dst_ext[4]; ++i4) {
              const size_t b4 = b5 + i4 * step[4];
              for (size_t i3 = 0; i3 < dst_ext[3]; ++i3) {
                const size_t b3 = b4 + i3 * step[3];
                for (size_t i2 = 0; i2 < dst_ext[2]; ++i2) {
                  const size_t b2 = b3 + i2 * step[2];
                  for (size_t i1 = 0; i1 < dst_ext[1]; ++i1) {
                    const size_t b1 = b2 + i1 * step[1];
                    for (size_t i0 = 0; i0 < dst_ext[0]; ++i0) {
                      dst_block[off++] += w * src[b1 + i0 * step[0]];
                    }
                  }
                }
              }
            }
          }
        }
      }
    } else {
      if (!eig_ptr) throw std::runtime_error("run_linear_tile: weight uses eig without eig_ptr");
      size_t off = 0;
      size_t oc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
      for (oc[7] = 0; oc[7] < dst_ext[7]; ++oc[7]) {
        for (oc[6] = 0; oc[6] < dst_ext[6]; ++oc[6]) {
          for (oc[5] = 0; oc[5] < dst_ext[5]; ++oc[5]) {
            for (oc[4] = 0; oc[4] < dst_ext[4]; ++oc[4]) {
              for (oc[3] = 0; oc[3] < dst_ext[3]; ++oc[3]) {
                for (oc[2] = 0; oc[2] < dst_ext[2]; ++oc[2]) {
                  for (oc[1] = 0; oc[1] < dst_ext[1]; ++oc[1]) {
                    const size_t b1 = oc[1] * step[1] + oc[2] * step[2] +
                                      oc[3] * step[3] + oc[4] * step[4] +
                                      oc[5] * step[5] + oc[6] * step[6] +
                                      oc[7] * step[7];
                    for (oc[0] = 0; oc[0] < dst_ext[0]; ++oc[0]) {
                      const double w = eval_weight_elem(
                          lt.weight, st.e0, st.scalar_vals.data(), eig_ptr, out_orb_off, oc);
                      dst_block[off++] += w * src[b1 + oc[0] * step[0]];
                    }
                  }
                }
              }
            }
          }
        }
      }
    }
  }
}

inline void run_linear_step(ExecState& st, const LinearSpec& ls) {
  if (should_skip_aibj_output(st, ls.target_slot, ls.out_rank, ls.out_spaces)) return;
  bool any_active_term = false;
  for (int i = 0; i < ls.n_terms; ++i) {
    if (guard_active(ls.terms[i].guard, st.diagonal, st.has_weight)) {
      any_active_term = true;
      break;
    }
  }
  if (!any_active_term) return;
  if (ls.out_rank == 0) {
    run_linear_tile_into_buf(st, ls, nullptr, nullptr, true);
    return;
  }
  std::vector<std::array<Index, 8>> out_tiles;
  enumerate_tiles<8>(st.pindex, ls.out_rank, ls.out_spaces, out_tiles);
  Tensor* dst_t = st.slots[ls.target_slot].get();
  double* dst_base = const_cast<double*>(st.slot_bases[ls.target_slot]);
  size_t est_ops = 1;
  if (auto_rt::v2_small_work_enabled()) {
    for (int i = 0; i < ls.out_rank; ++i) est_ops *= static_cast<size_t>(st.pindex[ls.out_spaces[i]]->size());
    est_ops *= static_cast<size_t>(std::max(1, ls.n_terms));
  }
  const bool run_serial_small = auto_rt::v2_small_work_enabled() && (est_ops < 65536ULL);
  if (!run_serial_small && out_tiles.size() >= 4) {
    auto_rt::run_parallel_tiles(out_tiles.size(), [&](size_t ti) {
      const Index* out_idx = out_tiles[ti].data();
      double* dst_block = locate_block_mut(dst_t, dst_base, ls.out_rank, out_idx);
      run_linear_tile_into_buf(st, ls, out_idx, dst_block, false);
    });
  } else {
    for (size_t ti = 0; ti < out_tiles.size(); ++ti) {
      const Index* out_idx = out_tiles[ti].data();
      double* dst_block = locate_block_mut(dst_t, dst_base, ls.out_rank, out_idx);
      run_linear_tile_into_buf(st, ls, out_idx, dst_block, false);
    }
  }
}

inline void run_paired_sector_step(ExecState& st, const PairedSpec& ps) {
  if (should_skip_aibj_output(st, ps.target_slot, ps.out_rank, ps.out_spaces)) return;
  if (!st.pair_k40) {
    for (int i = 0; i < ps.fg_count; ++i) {
      run_gemm_step(st, st.table.gemms[ps.fg_start + i]);
    }
    if (ps.fl_idx >= 0) {
      run_linear_step(st, st.table.linears[ps.fl_idx]);
    }
    return;
  }

  // Exact pair-exchange symmetry path (rank-4, pair_perm = {2,3,0,1}):
  // Partition unordered tile pairs 0 <= id01 <= id23 < N01 across OpenMP threads.
  // Each pair evaluates H(b0,b1,b2,b3) and (when id01 < id23) H(b2,b3,b0,b1) into obuf,
  // writing solely to dst(b0,b1,b2,b3) and dst(b2,b3,b0,b1) -> ZERO write conflicts!
  const IndexRange& r0 = *st.pindex[static_cast<size_t>(ps.out_spaces[0])];
  const IndexRange& r1 = *st.pindex[static_cast<size_t>(ps.out_spaces[1])];
  const IndexRange& r2 = *st.pindex[static_cast<size_t>(ps.out_spaces[2])];
  const IndexRange& r3 = *st.pindex[static_cast<size_t>(ps.out_spaces[3])];
  if (r0.nblock() != r2.nblock() || r1.nblock() != r3.nblock()) {
    // Fallback if asymmetric blocking exists
    for (int i = 0; i < ps.fg_count; ++i) run_gemm_step(st, st.table.gemms[ps.fg_start + i]);
    if (ps.fl_idx >= 0) run_linear_step(st, st.table.linears[ps.fl_idx]);
    return;
  }

  const int n0 = r0.nblock();
  const int n1 = r1.nblock();
  const int n01 = n0 * n1;
  struct PairJob { int i0, i1, i2, i3; bool diag; };
  std::vector<PairJob> jobs;
  jobs.reserve(static_cast<size_t>(n01) * static_cast<size_t>(n01 + 1) / 2);
  for (int id01 = 0; id01 < n01; ++id01) {
    const int i0 = id01 / n1;
    const int i1 = id01 % n1;
    for (int id23 = id01; id23 < n01; ++id23) {
      const int i2 = id23 / n1;
      const int i3 = id23 % n1;
      jobs.push_back(PairJob{i0, i1, i2, i3, (id01 == id23)});
    }
  }

  // Precompute k_tiles for each half_gemm outside parallel region
  std::vector<std::vector<std::array<Index, 8>>> half_ktiles(static_cast<size_t>(ps.hg_count));
  for (int i = 0; i < ps.hg_count; ++i) {
    const GemmSpec& hg = st.table.gemms[ps.hg_start + i];
    enumerate_tiles<8>(st.pindex, hg.k_rank, hg.k_spaces, half_ktiles[static_cast<size_t>(i)]);
  }

  Tensor* dst_t = st.slots[ps.target_slot].get();
  double* dst_base = const_cast<double*>(st.slot_bases[ps.target_slot]);
  const std::vector<Index>& bvec0 = r0.range();
  const std::vector<Index>& bvec1 = r1.range();
  const std::vector<Index>& bvec2 = r2.range();
  const std::vector<Index>& bvec3 = r3.range();

  const bool pair_direct = auto_rt::v2_pair_direct_enabled();
  const bool force_ob = !pair_direct;
  auto eval_half_into_buf = [&](const Index* oidx, double* acc_buf, auto_rt::AutoWorkspace& ws) {
    const size_t P = oidx[0].size() * oidx[1].size();
    const size_t Q = oidx[2].size() * oidx[3].size();
    std::fill_n(acc_buf, P * Q, 0.0);
    for (int hi = 0; hi < ps.hg_count; ++hi) {
      const GemmSpec& hg = st.table.gemms[ps.hg_start + hi];
      if (!guard_active(hg.guard, st.diagonal, st.has_weight)) continue;
      execute_gemm_out_tile(st, hg, oidx, half_ktiles[static_cast<size_t>(hi)], acc_buf, ws, force_ob, nullptr);
    }
    if (ps.hl_idx >= 0) {
      run_linear_tile_into_buf(st, st.table.linears[ps.hl_idx], oidx, acc_buf, false);
    }
  };

  auto_rt::run_parallel_tiles(jobs.size(), [&](size_t ji) {
    auto_rt::AutoWorkspace& ws = st.thread_ws();
    const PairJob& job = jobs[ji];
    const Index oidx_T[8] = {
        bvec0[job.i0], bvec1[job.i1], bvec2[job.i2], bvec3[job.i3],
        Index(), Index(), Index(), Index()};
    const size_t P = oidx_T[0].size() * oidx_T[1].size();
    const size_t Q = oidx_T[2].size() * oidx_T[3].size();
    double* hbuf = auto_rt::AutoWorkspace::ensure(ws.b2, P * Q);
    eval_half_into_buf(oidx_T, hbuf, ws);
    double* dst_T = locate_block_mut(dst_t, dst_base, 4, oidx_T);

    if (job.diag) {
      // Same tile (P == Q): add H + H^pair directly
      if (pair_direct) {
        for (size_t q0 = 0; q0 < P; q0 += 32) {
          const size_t q1 = std::min(P, q0 + size_t(32));
          for (size_t p0 = 0; p0 < P; p0 += 32) {
            const size_t p1 = std::min(P, p0 + size_t(32));
            for (size_t q = q0; q < q1; ++q) {
              for (size_t p = p0; p < p1; ++p) {
                dst_T[p + P * q] += hbuf[p + P * q] + hbuf[q + P * p];
              }
            }
          }
        }
      } else {
        for (size_t q = 0; q < P; ++q) {
          for (size_t p = 0; p < P; ++p) {
            dst_T[p + P * q] += hbuf[p + P * q] + hbuf[q + P * p];
          }
        }
      }
    } else {
      const Index oidx_Tp[8] = {
          bvec2[job.i2], bvec3[job.i3], bvec0[job.i0], bvec1[job.i1],
          Index(), Index(), Index(), Index()};
      double* dst_Tp = locate_block_mut(dst_t, dst_base, 4, oidx_Tp);
      if (pair_direct) {
        const size_t PQ = P * Q;
        for (size_t idx = 0; idx < PQ; ++idx) dst_T[idx] += hbuf[idx];
        for (size_t q0 = 0; q0 < Q; q0 += 32) {
          const size_t q1 = std::min(Q, q0 + size_t(32));
          for (size_t p0 = 0; p0 < P; p0 += 32) {
            const size_t p1 = std::min(P, p0 + size_t(32));
            for (size_t q = q0; q < q1; ++q) {
              for (size_t p = p0; p < p1; ++p) {
                dst_Tp[q + Q * p] += hbuf[p + P * q];
              }
            }
          }
        }
        eval_half_into_buf(oidx_Tp, hbuf, ws);
        for (size_t idx = 0; idx < PQ; ++idx) dst_Tp[idx] += hbuf[idx];
        for (size_t p0 = 0; p0 < P; p0 += 32) {
          const size_t p1 = std::min(P, p0 + size_t(32));
          for (size_t q0 = 0; q0 < Q; q0 += 32) {
            const size_t q1 = std::min(Q, q0 + size_t(32));
            for (size_t p = p0; p < p1; ++p) {
              for (size_t q = q0; q < q1; ++q) {
                dst_T[p + P * q] += hbuf[q + Q * p];
              }
            }
          }
        }
      } else {
        for (size_t q = 0; q < Q; ++q) {
          for (size_t p = 0; p < P; ++p) {
            const double v = hbuf[p + P * q];
            dst_T[p + P * q] += v;
            dst_Tp[q + Q * p] += v;
          }
        }
        // Second pass on swapped tile T' -> hbuf is [Q, P], add to T' and mirror into T
        eval_half_into_buf(oidx_Tp, hbuf, ws);
        for (size_t p = 0; p < P; ++p) {
          for (size_t q = 0; q < Q; ++q) {
            const double v = hbuf[q + Q * p];
            dst_Tp[q + Q * p] += v;
            dst_T[p + P * q] += v;
          }
        }
      }
    }
  });
}

inline void run_ddot_step(ExecState& st, const DdotSpec& d) {
  if (!guard_active(d.guard, st.diagonal, st.has_weight)) return;
  if (!operand_view_has_active_term(d.opA, st.diagonal, st.has_weight) ||
      (!d.is_unary_trace && !operand_view_has_active_term(d.opB, st.diagonal, st.has_weight))) {
    return;
  }
  const double alpha = eval_weight_scalar(d.outer_weight, st.e0, st.scalar_vals.data());
  if (alpha == 0.0) return;

  const int K = d.k_rank;
  std::vector<std::array<Index, 8>> k_tiles;
  enumerate_tiles<8>(st.pindex, K, d.k_spaces, k_tiles);

  int k_tags[8];
  int k_id_list[8];
  for (int ki = 0; ki < K; ++ki) {
    k_tags[ki] = -1 - ki;
    k_id_list[ki] = ki;
  }

  // Remap k-axes layout for opA / opB according to opA_perm_to_k / opB_perm_to_k:
  // Binary: opX[opX_perm_to_k[ki]] matches k_axis ki => opX_axes[opX_perm_to_k[ki]] = -1 - ki
  int opA_axes[8], opB_axes[8];
  if (!d.is_unary_trace) {
    for (int ki = 0; ki < K; ++ki) opA_axes[d.opA_perm_to_k[ki]] = -1 - ki;
    for (int ki = 0; ki < K; ++ki) opB_axes[d.opB_perm_to_k[ki]] = -1 - ki;
  } else {
    for (int p = 0; p < d.opA.rank; ++p) opA_axes[p] = -1 - d.opA_perm_to_k[p];
  }

  double total = 0.0;
#ifndef SMITH_V2_MOCK_TENSOR
  ::bagel::thread_budget::ParallelExceptionSlot ddot_exc;
#endif
#ifdef _OPENMP
  const int nth = std::min<int>(
#ifndef SMITH_V2_MOCK_TENSOR
      ::bagel::thread_budget::worker_threads(),
#else
      (!omp_in_parallel() ? omp_get_max_threads() : 1),
#endif
      static_cast<int>(k_tiles.size()));
  #pragma omp parallel num_threads(nth) proc_bind(close) reduction(+:total) if (nth > 1 && k_tiles.size() > 1)
#endif
  {
    auto_rt::AutoWorkspace& ws = st.thread_ws();
    double thread_total = 0.0;
#ifdef _OPENMP
    #pragma omp for schedule(dynamic)
#endif
    for (size_t kt = 0; kt < k_tiles.size(); ++kt) {
#ifndef SMITH_V2_MOCK_TENSOR
      if (ddot_exc.has_exception()) continue;
      ddot_exc.run([&]() {
#endif
      Index k_idx[8];
      size_t k_ext[8], k_off[8];
      size_t n_el = 1;
      for (int ki = 0; ki < K; ++ki) {
        k_idx[ki] = k_tiles[kt][ki];
        k_ext[ki] = k_idx[ki].size();
        k_off[ki] = k_idx[ki].offset();
        n_el *= k_ext[ki];
      }
      if (!d.is_unary_trace) {
        const double* ptrA = pack_operand_view(
            st, d.opA, d.opA.rank, opA_axes,
            K, k_tags, k_ext, k_off,
            nullptr, k_idx,
            true, d.n_keigs, d.k_eigs, k_id_list, ws.b0);
        const double* ptrB = ptrA ? pack_operand_view(
            st, d.opB, d.opB.rank, opB_axes,
            K, k_tags, k_ext, k_off,
            nullptr, k_idx,
            false, 0, nullptr, k_id_list, ws.b1) : nullptr;
        if (ptrA && ptrB) {
          double loc = 0.0;
          for (size_t i = 0; i < n_el; ++i) loc += ptrA[i] * ptrB[i];
          thread_total += loc;
        }
      } else {
        // Unary trace: sum elements matching diagonal coordinates of k_idx
        const bool need_keig = (d.n_keigs > 0);
        const double* eig_ptr = st.eig ? st.eig->data() : nullptr;
        Index src_idx[8];
        for (int p = 0; p < d.opA.rank; ++p) src_idx[p] = k_idx[d.opA_perm_to_k[p]];
        size_t src_ext[8], src_stride[8];
        for (int p = 0; p < d.opA.rank; ++p) src_ext[p] = src_idx[p].size();
        compute_strides(d.opA.rank, src_ext, src_stride);

        size_t step_by_k[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int p = 0; p < d.opA.rank; ++p) step_by_k[d.opA_perm_to_k[p]] += src_stride[p];
        size_t d_k[8] = {1, 1, 1, 1, 1, 1, 1, 1};
        for (int ki = 0; ki < K; ++ki) d_k[ki] = k_ext[ki];

        if (!d.opA.is_linear_comb) {
          const double* src = locate_block_const(
              st.slots[d.opA.direct_slot].get(), st.slot_bases[d.opA.direct_slot], d.opA.rank, src_idx);
          if (src) {
          size_t kc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
          double loc = 0.0;
          for (kc[7] = 0; kc[7] < d_k[7]; ++kc[7]) {
            for (kc[6] = 0; kc[6] < d_k[6]; ++kc[6]) {
              for (kc[5] = 0; kc[5] < d_k[5]; ++kc[5]) {
                for (kc[4] = 0; kc[4] < d_k[4]; ++kc[4]) {
                  for (kc[3] = 0; kc[3] < d_k[3]; ++kc[3]) {
                    for (kc[2] = 0; kc[2] < d_k[2]; ++kc[2]) {
                      for (kc[1] = 0; kc[1] < d_k[1]; ++kc[1]) {
                        const size_t b1 = kc[1] * step_by_k[1] + kc[2] * step_by_k[2] +
                                          kc[3] * step_by_k[3] + kc[4] * step_by_k[4] +
                                          kc[5] * step_by_k[5] + kc[6] * step_by_k[6] +
                                          kc[7] * step_by_k[7];
                        for (kc[0] = 0; kc[0] < d_k[0]; ++kc[0]) {
                          double kw = 1.0;
                          if (need_keig) {
                            for (int e = 0; e < d.n_keigs; ++e) {
                              kw *= eig_ptr[k_off[d.k_eigs[e].k_idx] + kc[d.k_eigs[e].k_idx]];
                            }
                          }
                          loc += kw * src[b1 + kc[0] * step_by_k[0]];
                        }
                      }
                    }
                  }
                }
              }
            }
          }
          thread_total += loc;
          }
        } else {
          for (int lti = 0; lti < d.opA.n_terms; ++lti) {
            const LinearTermSpec& lt = d.opA.terms[lti];
            if (!guard_active(lt.guard, st.diagonal, st.has_weight)) continue;
            Index psrc_idx[8];
            for (int p = 0; p < d.opA.rank; ++p) psrc_idx[lt.perm[p]] = src_idx[p];
            size_t psrc_ext[8], psrc_stride[8], p_orb[8];
            for (int p = 0; p < d.opA.rank; ++p) {
              psrc_ext[p] = psrc_idx[p].size();
              p_orb[p] = src_idx[p].offset();
            }
            compute_strides(d.opA.rank, psrc_ext, psrc_stride);
            size_t pstep_by_k[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            for (int p = 0; p < d.opA.rank; ++p) pstep_by_k[d.opA_perm_to_k[p]] += psrc_stride[lt.perm[p]];
            const double* src = locate_block_const(
                st.slots[lt.tensor_slot].get(), st.slot_bases[lt.tensor_slot], d.opA.rank, psrc_idx);
            if (!src) continue;
            size_t kc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            size_t ovc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            double loc = 0.0;
            for (kc[7] = 0; kc[7] < d_k[7]; ++kc[7]) {
              for (kc[6] = 0; kc[6] < d_k[6]; ++kc[6]) {
                for (kc[5] = 0; kc[5] < d_k[5]; ++kc[5]) {
                  for (kc[4] = 0; kc[4] < d_k[4]; ++kc[4]) {
                    for (kc[3] = 0; kc[3] < d_k[3]; ++kc[3]) {
                      for (kc[2] = 0; kc[2] < d_k[2]; ++kc[2]) {
                        for (kc[1] = 0; kc[1] < d_k[1]; ++kc[1]) {
                          const size_t b1 = kc[1] * pstep_by_k[1] + kc[2] * pstep_by_k[2] +
                                            kc[3] * pstep_by_k[3] + kc[4] * pstep_by_k[4] +
                                            kc[5] * pstep_by_k[5] + kc[6] * pstep_by_k[6] +
                                            kc[7] * pstep_by_k[7];
                          for (kc[0] = 0; kc[0] < d_k[0]; ++kc[0]) {
                            for (int p = 0; p < d.opA.rank; ++p) ovc[p] = kc[d.opA_perm_to_k[p]];
                            double w = eval_weight_elem(
                                lt.weight, st.e0, st.scalar_vals.data(), eig_ptr, p_orb, ovc);
                            if (need_keig) {
                              for (int e = 0; e < d.n_keigs; ++e) {
                                w *= eig_ptr[k_off[d.k_eigs[e].k_idx] + kc[d.k_eigs[e].k_idx]];
                              }
                            }
                            loc += w * src[b1 + kc[0] * pstep_by_k[0]];
                          }
                        }
                      }
                    }
                  }
                }
              }
            }
            thread_total += loc;
          }
        }
      }
#ifndef SMITH_V2_MOCK_TENSOR
      });
#endif
    }
    total += thread_total;
  }
#ifndef SMITH_V2_MOCK_TENSOR
  ddot_exc.rethrow_if_any();
#endif

  st.add_rank0_delta(d.target_slot, alpha * total);
}

inline void execute_step_ref(ExecState& st, const StepRef& sr);

inline void run_streaming_chain_step(ExecState& st, const StreamChainSpec& sc, const char* step_label) {
  auto run_fallback = [&]() {
    for (int fi = 0; fi < sc.fb_count; ++fi) {
      execute_step_ref(st, st.table.fallback_steps[sc.fb_start + fi]);
    }
  };

  // Runtime tier enablement & label filter
  const int mode = auto_rt::v2_stream_mode();
  bool tier_ok = false;
  if (sc.ownership == 0) tier_ok = (mode >= 1);       // Ordered
  else if (sc.ownership == 1) tier_ok = (mode >= 2);  // SwapOrbit
  else tier_ok = (mode >= 3);                         // PrivateReduction / RowOwner
  if (!tier_ok || !auto_rt::v2_stream_label_allowed(step_label)) {
    run_fallback();
    return;
  }

  // Runtime safety check: SwapOrbit requires equal block counts on outer[0], outer[1]
  if (sc.ownership == 1) {
    if (sc.n_outer != 2 ||
        st.pindex[sc.temp_spaces[sc.outer_axes[0]]]->nblock() !=
            st.pindex[sc.temp_spaces[sc.outer_axes[1]]]->nblock()) {
      run_fallback();
      return;
    }
  }

  // Check runtime slab size <= 16 MiB and private buffers <= 16 MiB
  const int n_stream = sc.n_outer + sc.n_inner;
  int stream_axes[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  bool is_stream_ax[8] = {false, false, false, false, false, false, false, false};
  for (int i = 0; i < sc.n_outer; ++i) {
    stream_axes[i] = sc.outer_axes[i];
    is_stream_ax[sc.outer_axes[i]] = true;
  }
  for (int i = 0; i < sc.n_inner; ++i) {
    stream_axes[sc.n_outer + i] = sc.inner_axes[i];
    is_stream_ax[sc.inner_axes[i]] = true;
  }
  int n_nonstream = 0;
  int nonstream_axes[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  int ns_spaces[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  int ns_nblk[8] = {1, 1, 1, 1, 1, 1, 1, 1};
  const IndexRange* ns_rng[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
  for (int ax = 0; ax < sc.temp_rank; ++ax) {
    if (!is_stream_ax[ax]) {
      nonstream_axes[n_nonstream] = ax;
      ns_spaces[n_nonstream] = sc.temp_spaces[ax];
      ns_rng[n_nonstream] = st.pindex[ns_spaces[n_nonstream]].get();
      ns_nblk[n_nonstream] = ns_rng[n_nonstream]->nblock();
      ++n_nonstream;
    }
  }

  size_t max_slab_elems = 1;
  for (int i = 0; i < n_stream; ++i) {
    size_t mb = 0;
    for (const auto& idx : *st.pindex[sc.temp_spaces[stream_axes[i]]]) mb = std::max(mb, idx.size());
    max_slab_elems *= std::max<size_t>(1, mb);
  }
  for (int i = 0; i < n_nonstream; ++i) {
    max_slab_elems *= static_cast<size_t>(ns_rng[i]->size());
  }
  if (max_slab_elems * sizeof(double) > 16ULL * 1024ULL * 1024ULL) {
    run_fallback();
    return;
  }

  // Private buffer sizing & descriptors before parallel region
  struct PrivGroupMeta {
    int slot = -1;
    int rank = 0;
    int spaces[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    int nblk[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    const IndexRange* rng[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    std::vector<std::array<Index, 8>> tiles;
    std::vector<size_t> offsets;
    size_t total_elems = 0;
    size_t offset_of(const Index* idx) const {
      size_t tid = 0;
      for (int i = 0; i < rank; ++i) {
        const size_t k = idx[i].key();
        const auto& bv = rng[i]->range();
        size_t ord = k - bv[0].key();
        if (ord >= static_cast<size_t>(nblk[i]) || bv[ord].key() != k) {
          ord = 0;
          for (int b = 0; b < nblk[i]; ++b) {
            if (bv[b].key() == k) { ord = static_cast<size_t>(b); break; }
          }
        }
        tid = tid * static_cast<size_t>(nblk[i]) + ord;
      }
      return offsets[tid];
    }
  };

  std::vector<PrivGroupMeta> pmetas(static_cast<size_t>(sc.n_priv_groups));
  size_t total_priv_bytes_per_thread = 0;
  for (int pg = 0; pg < sc.n_priv_groups; ++pg) {
    PrivGroupMeta& pm = pmetas[static_cast<size_t>(pg)];
    pm.slot = sc.priv_slots[pg];
    pm.rank = sc.priv_ranks[pg];
    for (int d = 0; d < pm.rank; ++d) {
      pm.spaces[d] = sc.priv_spaces[pg][d];
      pm.rng[d] = st.pindex[pm.spaces[d]].get();
      pm.nblk[d] = pm.rng[d]->nblock();
    }
    enumerate_tiles<8>(st.pindex, pm.rank, pm.spaces, pm.tiles);
    pm.offsets.resize(pm.tiles.size());
    size_t cur = 0;
    for (size_t ti = 0; ti < pm.tiles.size(); ++ti) {
      pm.offsets[ti] = cur;
      size_t blk_el = 1;
      for (int d = 0; d < pm.rank; ++d) blk_el *= pm.tiles[ti][d].size();
      cur += blk_el;
    }
    pm.total_elems = cur;
    total_priv_bytes_per_thread += cur * sizeof(double);
  }
  if (total_priv_bytes_per_thread > 16ULL * 1024ULL * 1024ULL) {
    run_fallback();
    return;
  }

  // Pre-resolve lazy large Gammas and refresh slot bases BEFORE entering OpenMP!
  std::vector<int> resolved_lazy_slots;
  auto resolve_ov_lazy = [&](const OperandViewDesc& ov) {
    if (!ov.is_linear_comb && ov.direct_slot >= 0) {
      const int sl = ov.direct_slot;
      if (st.lazy_large_gamma[sl] && !st.slots[sl]) {
        const int gid = parse_gamma_id(st.table.tensor_names[sl]);
        st.slots[sl] = st.resolve_gamma(gid);
        st.refresh_slot_base(sl);
        resolved_lazy_slots.push_back(sl);
      } else if (!st.slot_bases[sl] && st.slots[sl]) {
        st.refresh_slot_base(sl);
      }
    } else if (ov.is_linear_comb) {
      for (int i = 0; i < ov.n_terms; ++i) {
        const int sl = ov.terms[i].tensor_slot;
        if (st.lazy_large_gamma[sl] && !st.slots[sl]) {
          const int gid = parse_gamma_id(st.table.tensor_names[sl]);
          st.slots[sl] = st.resolve_gamma(gid);
          st.refresh_slot_base(sl);
          resolved_lazy_slots.push_back(sl);
        } else if (!st.slot_bases[sl] && st.slots[sl]) {
          st.refresh_slot_base(sl);
        }
      }
    }
  };
  for (int pi = 0; pi < sc.prod_count; ++pi) {
    const StreamProdSpec& pr = st.table.stream_prods[sc.prod_start + pi];
    if (pr.kind == 0) {
      const GemmSpec& g = st.table.gemms[pr.op_idx];
      if (!guard_active(g.guard, st.diagonal, st.has_weight)) continue;
      resolve_ov_lazy(g.opA);
      resolve_ov_lazy(g.opB);
    } else {
      const LinearSpec& ls = st.table.linears[pr.op_idx];
      for (int i = 0; i < ls.n_terms; ++i) {
        const int sl = ls.terms[i].tensor_slot;
        if (!st.slot_bases[sl] && st.slots[sl]) st.refresh_slot_base(sl);
      }
    }
  }
  for (int si = 0; si < sc.sink_count; ++si) {
    const StreamSinkSpec& sk = st.table.stream_sinks[sc.sink_start + si];
    if (sk.target_slot >= 0 && !st.slot_bases[sk.target_slot] && st.slots[sk.target_slot]) {
      st.refresh_slot_base(sk.target_slot);
    }
    if (sk.kind == 0) {
      const GemmSpec& g = st.table.gemms[sk.op_idx];
      if (!guard_active(g.guard, st.diagonal, st.has_weight)) continue;
      resolve_ov_lazy(g.opA);
      resolve_ov_lazy(g.opB);
    }
  }

  // Precompute non-stream tiles and producer k_tiles
  std::vector<std::array<Index, 8>> nonstream_tiles;
  enumerate_tiles<8>(st.pindex, n_nonstream, ns_spaces, nonstream_tiles);

  std::vector<std::vector<std::array<Index, 8>>> prod_ktiles(static_cast<size_t>(sc.prod_count));
  for (int pi = 0; pi < sc.prod_count; ++pi) {
    const StreamProdSpec& pr = st.table.stream_prods[sc.prod_start + pi];
    if (pr.kind == 0) {
      const GemmSpec& pg = st.table.gemms[pr.op_idx];
      enumerate_tiles<8>(st.pindex, pg.k_rank, pg.k_spaces, prod_ktiles[static_cast<size_t>(pi)]);
    }
  }

  // Enumerate inner tuples & outer jobs
  std::vector<std::array<Index, 4>> inner_tuples;
  {
    std::array<Index, 4> cur{};
    std::function<void(int)> dfs_in = [&](int d) {
      if (d == sc.n_inner) { inner_tuples.push_back(cur); return; }
      for (const auto& idx : *st.pindex[sc.temp_spaces[sc.inner_axes[d]]]) {
        cur[d] = idx;
        dfs_in(d + 1);
      }
    };
    dfs_in(0);
  }

  struct OuterJob {
    bool is_swap = false;
    bool same_uv = false;
    std::array<Index, 4> tup1{};
    std::array<Index, 4> tup2{};
  };
  std::vector<OuterJob> jobs;
  if (sc.ownership == 1) {
    const auto& bv0 = st.pindex[sc.temp_spaces[sc.outer_axes[0]]]->range();
    const auto& bv1 = st.pindex[sc.temp_spaces[sc.outer_axes[1]]]->range();
    const size_t nb = bv0.size();
    jobs.reserve(nb * (nb + 1) / 2);
    for (size_t u = 0; u < nb; ++u) {
      for (size_t v = u; v < nb; ++v) {
        OuterJob jb;
        jb.is_swap = true;
        jb.same_uv = (u == v);
        jb.tup1[0] = bv0[u];
        jb.tup1[1] = bv1[v];
        if (u < v) {
          jb.tup2[0] = bv0[v];
          jb.tup2[1] = bv1[u];
        }
        jobs.push_back(jb);
      }
    }
  } else {
    std::array<Index, 4> cur{};
    std::function<void(int)> dfs_out = [&](int d) {
      if (d == sc.n_outer) {
        OuterJob jb;
        jb.tup1 = cur;
        jobs.push_back(jb);
        return;
      }
      for (const auto& idx : *st.pindex[sc.temp_spaces[sc.outer_axes[d]]]) {
        cur[d] = idx;
        dfs_out(d + 1);
      }
    };
    dfs_out(0);
  }

  int max_nth = 1;
#ifdef _OPENMP
  if (jobs.size() > 1) {
#ifndef SMITH_V2_MOCK_TENSOR
    max_nth = std::min<int>(::bagel::thread_budget::worker_threads(), static_cast<int>(jobs.size()));
#else
    if (!omp_in_parallel())
      max_nth = std::min<int>(omp_get_max_threads(), static_cast<int>(jobs.size()));
#endif
  }
#endif
  if (max_nth < 1) max_nth = 1;

  std::vector<std::vector<double>> priv_bufs(static_cast<size_t>(sc.n_priv_groups));
  for (int pg = 0; pg < sc.n_priv_groups; ++pg) {
    priv_bufs[static_cast<size_t>(pg)].assign(
        static_cast<size_t>(max_nth) * pmetas[static_cast<size_t>(pg)].total_elems, 0.0);
  }

  auto eval_slab = [&](const Index* fixed_stream_idx,
                       std::vector<double>& slab_vec,
                       std::vector<size_t>& tile_offsets,
                       auto_rt::AutoWorkspace& ws) -> SlabOverride {
    const size_t n_ns = nonstream_tiles.size();
    tile_offsets.resize(n_ns);
    size_t cursor = 0;
    size_t stream_el = 1;
    for (int s = 0; s < n_stream; ++s) stream_el *= fixed_stream_idx[s].size();
    for (size_t nt = 0; nt < n_ns; ++nt) {
      tile_offsets[nt] = cursor;
      size_t ns_el = 1;
      for (int d = 0; d < n_nonstream; ++d) ns_el *= nonstream_tiles[nt][d].size();
      cursor += stream_el * ns_el;
    }
    double* sptr = auto_rt::AutoWorkspace::ensure(slab_vec, cursor);
    std::fill_n(sptr, cursor, 0.0);

    for (size_t nt = 0; nt < n_ns; ++nt) {
      Index full_T[8];
      for (int s = 0; s < n_stream; ++s) full_T[stream_axes[s]] = fixed_stream_idx[s];
      for (int d = 0; d < n_nonstream; ++d) full_T[nonstream_axes[d]] = nonstream_tiles[nt][d];
      double* dst = sptr + tile_offsets[nt];
      for (int pi = 0; pi < sc.prod_count; ++pi) {
        const StreamProdSpec& pr = st.table.stream_prods[sc.prod_start + pi];
        if (pr.kind == 0) {
          const GemmSpec& pg = st.table.gemms[pr.op_idx];
          if (!guard_active(pg.guard, st.diagonal, st.has_weight)) continue;
          execute_gemm_out_tile(st, pg, full_T, prod_ktiles[static_cast<size_t>(pi)], dst, ws, false, nullptr, nullptr);
        } else {
          const LinearSpec& pls = st.table.linears[pr.op_idx];
          run_linear_tile_into_buf(st, pls, full_T, dst, false, nullptr);
        }
      }
    }

    SlabOverride ov;
    ov.temp_slot = sc.temp_slot;
    ov.rank = sc.temp_rank;
    ov.n_nonstream = n_nonstream;
    for (int d = 0; d < n_nonstream; ++d) {
      ov.nonstream_axes[d] = nonstream_axes[d];
      ov.ns_nblk[d] = ns_nblk[d];
      ov.ns_rng[d] = ns_rng[d];
    }
    ov.tile_offsets = tile_offsets.data();
    ov.data = sptr;
    return ov;
  };

  auto eval_sink = [&](int ski,
                       const Index* fixed_stream_idx,
                       const SlabOverride& ov,
                       int tid,
                       std::vector<std::array<Index, 8>>& tmp_ktiles,
                       auto_rt::AutoWorkspace& ws) {
    const StreamSinkSpec& sk = st.table.stream_sinks[sc.sink_start + ski];
    double* priv_base = sk.use_private
        ? (priv_bufs[static_cast<size_t>(sk.private_group)].data() +
           static_cast<size_t>(tid) * pmetas[static_cast<size_t>(sk.private_group)].total_elems)
        : nullptr;
    Tensor* tgt_t = sk.use_private ? nullptr : st.slots[sk.target_slot].get();
    double* tgt_base = sk.use_private ? nullptr : const_cast<double*>(st.slot_bases[sk.target_slot]);

    auto get_dst = [&](int rank, const Index* out_idx) -> double* {
      if (sk.use_private) {
        return priv_base + pmetas[static_cast<size_t>(sk.private_group)].offset_of(out_idx);
      }
      return locate_block_mut(tgt_t, tgt_base, rank, out_idx);
    };

    if (sk.kind == 0) {
      const GemmSpec& g = st.table.gemms[sk.op_idx];
      if (!guard_active(g.guard, st.diagonal, st.has_weight)) return;
      if (!operand_view_has_active_term(g.opA, st.diagonal, st.has_weight) ||
          !operand_view_has_active_term(g.opB, st.diagonal, st.has_weight)) return;
      if (!weight_has_eig(g.outer_weight) &&
          eval_weight_scalar(g.outer_weight, st.e0, st.scalar_vals.data()) == 0.0) return;

      const int* opT_axes = sk.temp_is_opA ? g.opA_axes : g.opB_axes;
      bool out_pinned[8] = {false, false, false, false, false, false, false, false};
      Index out_pin_val[8];
      bool k_pinned[8] = {false, false, false, false, false, false, false, false};
      Index k_pin_val[8];
      for (int s = 0; s < n_stream; ++s) {
        const int tag = opT_axes[stream_axes[s]];
        if (tag >= 0) {
          if (out_pinned[tag] && out_pin_val[tag].key() != fixed_stream_idx[s].key()) return;
          out_pinned[tag] = true;
          out_pin_val[tag] = fixed_stream_idx[s];
        } else if (tag < 0) {
          const int ko = -1 - tag;
          if (k_pinned[ko] && k_pin_val[ko].key() != fixed_stream_idx[s].key()) return;
          k_pinned[ko] = true;
          k_pin_val[ko] = fixed_stream_idx[s];
        }
      }

      tmp_ktiles.clear();
      if (g.k_rank == 0) {
        tmp_ktiles.push_back(std::array<Index, 8>{});
      } else {
        std::array<Index, 8> cur_k{};
        std::function<void(int)> dfs_k = [&](int ki) {
          if (ki == g.k_rank) { tmp_ktiles.push_back(cur_k); return; }
          const int k_orig = g.k_order[ki];
          if (k_pinned[k_orig]) {
            cur_k[ki] = k_pin_val[k_orig];
            dfs_k(ki + 1);
          } else {
            for (const auto& idx : *st.pindex[g.k_spaces[ki]]) {
              cur_k[ki] = idx;
              dfs_k(ki + 1);
            }
          }
        };
        dfs_k(0);
      }

      std::array<Index, 8> cur_o{};
      std::function<void(int)> dfs_o = [&](int d) {
        if (d == g.out_rank) {
          double* dst_block = get_dst(g.out_rank, cur_o.data());
          execute_gemm_out_tile(st, g, cur_o.data(), tmp_ktiles, dst_block, ws, false, nullptr, &ov);
          return;
        }
        if (out_pinned[d]) {
          cur_o[d] = out_pin_val[d];
          dfs_o(d + 1);
        } else {
          for (const auto& idx : *st.pindex[g.out_spaces[d]]) {
            cur_o[d] = idx;
            dfs_o(d + 1);
          }
        }
      };
      dfs_o(0);
    } else {
      const LinearSpec& ls = st.table.linears[sk.op_idx];
      const LinearTermSpec& lt = ls.terms[0];
      if (!guard_active(lt.guard, st.diagonal, st.has_weight)) return;
      if (!weight_has_eig(lt.weight) &&
          eval_weight_scalar(lt.weight, st.e0, st.scalar_vals.data()) == 0.0) return;

      bool out_pinned[8] = {false, false, false, false, false, false, false, false};
      Index out_pin_val[8];
      for (int ax = 0; ax < ls.out_rank; ++ax) {
        for (int s = 0; s < n_stream; ++s) {
          if (lt.perm[ax] == stream_axes[s]) {
            out_pinned[ax] = true;
            out_pin_val[ax] = fixed_stream_idx[s];
            break;
          }
        }
      }

      std::array<Index, 8> cur_o{};
      std::function<void(int)> dfs_o = [&](int d) {
        if (d == ls.out_rank) {
          double* dst_block = get_dst(ls.out_rank, cur_o.data());
          run_linear_tile_into_buf(st, ls, cur_o.data(), dst_block, false, &ov);
          return;
        }
        if (out_pinned[d]) {
          cur_o[d] = out_pin_val[d];
          dfs_o(d + 1);
        } else {
          for (const auto& idx : *st.pindex[ls.out_spaces[d]]) {
            cur_o[d] = idx;
            dfs_o(d + 1);
          }
        }
      };
      dfs_o(0);
    }
  };

#ifndef SMITH_V2_MOCK_TENSOR
  ::bagel::thread_budget::ParallelExceptionSlot stream_exc;
#endif
#ifdef _OPENMP
  #pragma omp parallel num_threads(max_nth) proc_bind(close) if (max_nth > 1)
#endif
  {
#ifndef SMITH_V2_MOCK_TENSOR
    ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(1);
#elif defined(HAVE_MKL_H)
    const int prev_mkl = mkl_set_num_threads_local(1);
#endif
#ifdef _OPENMP
    const int tid = (max_nth > 1) ? omp_get_thread_num() : 0;
#else
    const int tid = 0;
#endif
    auto_rt::AutoWorkspace& ws = st.thread_ws();
    std::vector<size_t> toff1, toff2;
    std::vector<std::array<Index, 8>> tmp_ktiles;

#ifdef _OPENMP
    #pragma omp for schedule(dynamic)
#endif
    for (size_t ji = 0; ji < jobs.size(); ++ji) {
#ifndef SMITH_V2_MOCK_TENSOR
      if (stream_exc.has_exception()) continue;
      stream_exc.run([&]() {
#endif
      const OuterJob& jb = jobs[ji];
      if (jb.is_swap) {
        Index fixed1[8];
        for (int i = 0; i < sc.n_outer; ++i) fixed1[i] = jb.tup1[i];
        SlabOverride ov1 = eval_slab(fixed1, ws.stream_slab, toff1, ws);
        if (jb.same_uv) {
          for (int ski = 0; ski < sc.sink_count; ++ski) {
            eval_sink(ski, fixed1, ov1, tid, tmp_ktiles, ws);
          }
        } else {
          Index fixed2[8];
          for (int i = 0; i < sc.n_outer; ++i) fixed2[i] = jb.tup2[i];
          SlabOverride ov2 = eval_slab(fixed2, ws.stream_slab2, toff2, ws);
          for (int ski = 0; ski < sc.sink_count; ++ski) {
            eval_sink(ski, fixed1, ov1, tid, tmp_ktiles, ws);
            eval_sink(ski, fixed2, ov2, tid, tmp_ktiles, ws);
          }
        }
      } else {
        for (size_t ii = 0; ii < inner_tuples.size(); ++ii) {
          Index fixed1[8];
          for (int i = 0; i < sc.n_outer; ++i) fixed1[i] = jb.tup1[i];
          for (int i = 0; i < sc.n_inner; ++i) fixed1[sc.n_outer + i] = inner_tuples[ii][i];
          SlabOverride ov1 = eval_slab(fixed1, ws.stream_slab, toff1, ws);
          for (int ski = 0; ski < sc.sink_count; ++ski) {
            eval_sink(ski, fixed1, ov1, tid, tmp_ktiles, ws);
          }
        }
      }
#ifndef SMITH_V2_MOCK_TENSOR
      });
#endif
    }
#if defined(SMITH_V2_MOCK_TENSOR) && defined(HAVE_MKL_H)
    mkl_set_num_threads_local(prev_mkl);
#endif
  }
#ifndef SMITH_V2_MOCK_TENSOR
  stream_exc.rethrow_if_any();
#endif

  // Deterministic thread-order merge of private reduction buffers into destination tensors
  for (int pg = 0; pg < sc.n_priv_groups; ++pg) {
    const PrivGroupMeta& pm = pmetas[static_cast<size_t>(pg)];
    Tensor* tgt_t = st.slots[pm.slot].get();
    double* tgt_base = const_cast<double*>(st.slot_bases[pm.slot]);
    const double* pdata = priv_bufs[static_cast<size_t>(pg)].data();
    for (int t = 0; t < max_nth; ++t) {
      const double* tbuf = pdata + static_cast<size_t>(t) * pm.total_elems;
      for (size_t bi = 0; bi < pm.tiles.size(); ++bi) {
        double* dst_block = locate_block_mut(tgt_t, tgt_base, pm.rank, pm.tiles[bi].data());
        const double* src_block = tbuf + pm.offsets[bi];
        size_t blk_el = 1;
        for (int d = 0; d < pm.rank; ++d) blk_el *= pm.tiles[bi][d].size();
        for (size_t e = 0; e < blk_el; ++e) dst_block[e] += src_block[e];
      }
    }
  }

  for (int sl : resolved_lazy_slots) {
    st.slots[sl].reset();
    st.slot_bases[sl] = nullptr;
  }
}

inline void execute_step_ref(ExecState& st, const StepRef& sr) {
  switch (sr.kind) {
    case 0: {  // AllocTemp
      const int slot = sr.sub_idx;
      const int tidx = slot - st.table.first_temp;
      const TempSpec& ts = st.table.temps[tidx];
      std::vector<IndexRange> rngs;
      rngs.reserve(static_cast<size_t>(ts.rank));
      for (int d = 0; d < ts.rank; ++d) {
        rngs.push_back(*st.pindex[static_cast<size_t>(ts.spaces[d])]);
      }
      st.slots[slot] = std::make_shared<Tensor>(rngs);
      st.slots[slot]->allocate();
      if (!auto_rt::v2_single_zero_enabled()) st.slots[slot]->zero();
      st.refresh_slot_base(slot);
      break;
    }
    case 1: {  // FreeTemp
      const int slot = sr.sub_idx;
      st.slots[slot].reset();
      st.slot_bases[slot] = nullptr;
      break;
    }
    case 2: {  // Gemm
      run_gemm_step(st, st.table.gemms[sr.sub_idx]);
      break;
    }
    case 3: {  // LinearLoop
      run_linear_step(st, st.table.linears[sr.sub_idx]);
      break;
    }
    case 4: {  // ScalarDdot
      run_ddot_step(st, st.table.ddots[sr.sub_idx]);
      break;
    }
    case 5: {  // PairedSector
      run_paired_sector_step(st, st.table.paireds[sr.sub_idx]);
      break;
    }
    case 6: {  // OpaqueExec
      const OpaqueSpec& op = st.table.opaques[sr.sub_idx];
      if (guard_active(op.guard, st.diagonal, st.has_weight)) {
        if (!st.opaque_cb) {
          throw std::runtime_error(std::string("Missing opaque callback for ") + op.instance_id);
        }
        std::shared_ptr<Tensor> out_t = (op.out_slot >= 0) ? st.slots[op.out_slot] : nullptr;
        std::vector<std::shared_ptr<Tensor>> in_ts;
        in_ts.reserve(static_cast<size_t>(op.n_inputs));
        for (int k = 0; k < op.n_inputs; ++k) {
          in_ts.push_back(st.slots[op.input_slots[k]]);
        }
        auto ot = st.opaque_cb(op, out_t, in_ts);
        if (!ot) {
          throw std::runtime_error(std::string("Opaque callback returned null for ") + op.instance_id);
        }
        ot->compute();
        if (op.out_slot >= 0) {
          st.refresh_slot_base(op.out_slot);
        }
        // SubTask_Merged can update outputs 0..num_outputs-1 (e.g. rank-0 den0ci)
        for (int i = 0; i < st.table.num_outputs; ++i) {
          if (st.slots[i] && st.slots[i]->rank() == 0) st.refresh_slot_base(i);
        }
      }
      break;
    }
    case 7: {  // StreamingChain
      run_streaming_chain_step(st, st.table.streams[sr.sub_idx], sr.label);
      break;
    }
    default:
      throw std::runtime_error("Unknown v2 StepRef kind");
  }
}

struct V2SlotMetaKey {
  const StepRef* steps_ptr = nullptr;
  const GemmSpec* gemms_ptr = nullptr;
  int num_steps = 0;
  int num_slots = 0;
  bool diagonal = false;
  bool has_weight = false;
  bool pair_k40 = false;
  bool operator==(const V2SlotMetaKey& o) const noexcept {
    return steps_ptr == o.steps_ptr && gemms_ptr == o.gemms_ptr &&
           num_steps == o.num_steps && num_slots == o.num_slots &&
           diagonal == o.diagonal && has_weight == o.has_weight && pair_k40 == o.pair_k40;
  }
};

struct V2SlotMeta {
  std::vector<bool> used_any;
  std::vector<bool> lazy_large_gamma;
};

class V2SlotMetaCache {
  std::mutex mu_;
  std::list<std::pair<V2SlotMetaKey, std::shared_ptr<const V2SlotMeta>>> lru_;
 public:
  static V2SlotMetaCache& instance() {
    static V2SlotMetaCache c;
    return c;
  }
  std::shared_ptr<const V2SlotMeta> get_or_build(
      const PlanTable& table, bool diagonal, bool has_weight, bool pair_k40) {
    V2SlotMetaKey key;
    key.steps_ptr = table.steps;
    key.gemms_ptr = table.gemms;
    key.num_steps = table.num_steps;
    key.num_slots = table.num_slots;
    key.diagonal = diagonal;
    key.has_weight = has_weight;
    key.pair_k40 = pair_k40;
    {
      std::lock_guard<std::mutex> lock(mu_);
      for (auto it = lru_.begin(); it != lru_.end(); ++it) {
        if (it->first == key) {
          auto res = it->second;
          if (it != lru_.begin()) lru_.splice(lru_.begin(), lru_, it);
          return res;
        }
      }
    }

    auto meta = std::make_shared<V2SlotMeta>();
    meta->used_any.assign(static_cast<size_t>(table.num_slots), false);
    std::vector<bool> used_small(static_cast<size_t>(table.num_slots), false);
    std::vector<bool> used_large(static_cast<size_t>(table.num_slots), false);

    auto mark_weight = [&](const WeightExpr& w) {
      for (int ti = 0; ti < w.n_terms; ++ti) {
        for (int ai = 0; ai < w.terms[ti].n_atoms; ++ai) {
          if (w.terms[ti].atoms[ai].kind == 2) {
            const int sid = w.terms[ti].atoms[ai].id;
            meta->used_any[sid] = true;
            used_small[sid] = true;
          }
        }
      }
    };
    auto mark_ov = [&](const OperandViewDesc& ov) {
      if (!ov.is_linear_comb) {
        if (ov.direct_slot >= 0) {
          meta->used_any[ov.direct_slot] = true;
          if (ov.rank >= 6) used_large[ov.direct_slot] = true;
          else used_small[ov.direct_slot] = true;
        }
      } else {
        for (int i = 0; i < ov.n_terms; ++i) {
          const LinearTermSpec& lt = ov.terms[i];
          if (!guard_active(lt.guard, diagonal, has_weight)) continue;
          meta->used_any[lt.tensor_slot] = true;
          if (ov.rank >= 6) used_large[lt.tensor_slot] = true;
          else used_small[lt.tensor_slot] = true;
          mark_weight(lt.weight);
        }
      }
    };
    auto mark_gemm = [&](const GemmSpec& g) {
      if (!guard_active(g.guard, diagonal, has_weight)) return;
      if (!operand_view_has_active_term(g.opA, diagonal, has_weight) ||
          !operand_view_has_active_term(g.opB, diagonal, has_weight)) {
        return;
      }
      mark_ov(g.opA);
      mark_ov(g.opB);
      mark_weight(g.outer_weight);
    };
    auto mark_linear = [&](const LinearSpec& ls) {
      for (int i = 0; i < ls.n_terms; ++i) {
        if (!guard_active(ls.terms[i].guard, diagonal, has_weight)) continue;
        meta->used_any[ls.terms[i].tensor_slot] = true;
        used_small[ls.terms[i].tensor_slot] = true;
        mark_weight(ls.terms[i].weight);
      }
    };

    for (int si = 0; si < table.num_steps; ++si) {
      const StepRef& sr = table.steps[si];
      if (sr.kind == 2) {
        mark_gemm(table.gemms[sr.sub_idx]);
      } else if (sr.kind == 3) {
        mark_linear(table.linears[sr.sub_idx]);
      } else if (sr.kind == 4) {
        const DdotSpec& d = table.ddots[sr.sub_idx];
        if (!guard_active(d.guard, diagonal, has_weight)) continue;
        if (!operand_view_has_active_term(d.opA, diagonal, has_weight) ||
            (!d.is_unary_trace && !operand_view_has_active_term(d.opB, diagonal, has_weight))) {
          continue;
        }
        mark_ov(d.opA);
        if (!d.is_unary_trace) mark_ov(d.opB);
        mark_weight(d.outer_weight);
      } else if (sr.kind == 5) {
        const PairedSpec& ps = table.paireds[sr.sub_idx];
        if (pair_k40) {
          for (int i = 0; i < ps.hg_count; ++i) mark_gemm(table.gemms[ps.hg_start + i]);
          if (ps.hl_idx >= 0) mark_linear(table.linears[ps.hl_idx]);
        } else {
          for (int i = 0; i < ps.fg_count; ++i) mark_gemm(table.gemms[ps.fg_start + i]);
          if (ps.fl_idx >= 0) mark_linear(table.linears[ps.fl_idx]);
        }
      } else if (sr.kind == 6) {
        const OpaqueSpec& op = table.opaques[sr.sub_idx];
        if (!guard_active(op.guard, diagonal, has_weight)) continue;
        for (int i = 0; i < op.n_inputs; ++i) {
          meta->used_any[op.input_slots[i]] = true;
          used_small[op.input_slots[i]] = true;
        }
      } else if (sr.kind == 7) {
        const StreamChainSpec& sc = table.streams[sr.sub_idx];
        for (int pi = 0; pi < sc.prod_count; ++pi) {
          const StreamProdSpec& pr = table.stream_prods[sc.prod_start + pi];
          if (pr.kind == 0) mark_gemm(table.gemms[pr.op_idx]);
          else mark_linear(table.linears[pr.op_idx]);
        }
        for (int ski = 0; ski < sc.sink_count; ++ski) {
          const StreamSinkSpec& sk = table.stream_sinks[sc.sink_start + ski];
          if (sk.kind == 0) mark_gemm(table.gemms[sk.op_idx]);
          else mark_linear(table.linears[sk.op_idx]);
        }
      }
    }

    meta->lazy_large_gamma.assign(static_cast<size_t>(table.num_slots), false);
    for (int i = table.first_ext; i < table.first_ext + table.num_ext; ++i) {
      meta->lazy_large_gamma[i] = used_large[i] && !used_small[i] && (parse_gamma_id(table.tensor_names[i]) >= 0);
    }

    std::lock_guard<std::mutex> lock(mu_);
    for (auto it = lru_.begin(); it != lru_.end(); ++it) {
      if (it->first == key) return it->second;
    }
    lru_.emplace_front(key, meta);
    while (lru_.size() > 64) lru_.pop_back();
    return meta;
  }
};

struct CachedGemmTiles {
  bool built = false;
  bool eligible = false;
  bool run_serial_small = false;
  std::vector<std::array<Index, 8>> out_tiles;
  std::vector<std::array<Index, 8>> k_tiles;
};

struct CachedLinearTiles {
  bool built = false;
  bool any_active_term = false;
  bool run_serial_small = false;
  std::vector<std::array<Index, 8>> out_tiles;
};

struct CachedDdotTiles {
  bool built = false;
  bool eligible = false;
  int opA_axes[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  int opB_axes[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  std::vector<std::array<Index, 8>> k_tiles;
};

struct CachedPairJob {
  int i0, i1, i2, i3;
  bool diag;
};

struct CachedPairedTiles {
  bool built = false;
  bool skip_out = false;
  bool use_paired_fast = false;
  std::vector<CachedPairJob> jobs;
  std::vector<std::vector<std::array<Index, 8>>> half_ktiles;
};

struct CachedPrivGroupMeta {
  int slot = -1;
  int rank = 0;
  int spaces[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  int nblk[8] = {1, 1, 1, 1, 1, 1, 1, 1};
  std::vector<std::vector<size_t>> blk_keys;
  std::vector<std::array<Index, 8>> tiles;
  std::vector<size_t> offsets;
  size_t total_elems = 0;
  size_t offset_of(const Index* idx) const {
    size_t tid = 0;
    for (int i = 0; i < rank; ++i) {
      const size_t k = idx[i].key();
      const auto& kv = blk_keys[static_cast<size_t>(i)];
      size_t ord = k - kv[0];
      if (ord >= static_cast<size_t>(nblk[i]) || kv[ord] != k) {
        ord = 0;
        for (int b = 0; b < nblk[i]; ++b) {
          if (kv[static_cast<size_t>(b)] == k) { ord = static_cast<size_t>(b); break; }
        }
      }
      tid = tid * static_cast<size_t>(nblk[i]) + ord;
    }
    return offsets[tid];
  }
};

struct CachedStreamOuterJob {
  bool is_swap = false;
  bool same_uv = false;
  std::array<Index, 4> tup1{};
  std::array<Index, 4> tup2{};
};

struct CachedStreamTiles {
  bool built = false;
  bool use_stream = false;
  int n_stream = 0;
  int stream_axes[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  int n_nonstream = 0;
  int nonstream_axes[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  int ns_spaces[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  int ns_nblk[8] = {1, 1, 1, 1, 1, 1, 1, 1};
  std::vector<std::array<Index, 8>> nonstream_tiles;
  std::vector<std::vector<std::array<Index, 8>>> prod_ktiles;
  std::vector<std::array<Index, 4>> inner_tuples;
  std::vector<CachedStreamOuterJob> jobs;
  std::vector<CachedPrivGroupMeta> pmetas;
};

struct V2TopologyPlan {
  bool use_schur_filter = false;
  std::vector<uint8_t> schur_step_live;
  std::vector<uint8_t> schur_ext_needed;
  bool has_active_opaque = false;
  std::vector<CachedGemmTiles> gemms;
  std::vector<CachedLinearTiles> linears;
  std::vector<CachedDdotTiles> ddots;
  std::vector<CachedPairedTiles> paireds;
  std::vector<CachedStreamTiles> streams;
};

struct V2TopologyPlanKey {
  const StepRef* steps_ptr = nullptr;
  const GemmSpec* gemms_ptr = nullptr;
  int num_steps = 0;
  int num_slots = 0;
  bool diag_fock = false;
  bool diagonal = false;
  bool has_weight = false;
  bool pair_k40 = false;
  bool skip_aibj_out = false;
  bool only_aibj_in = false;
  int stream_mode = 0;
  bool small_work = false;
  std::vector<size_t> pindex_sig;

  bool operator==(const V2TopologyPlanKey& o) const noexcept {
    return steps_ptr == o.steps_ptr && gemms_ptr == o.gemms_ptr &&
           num_steps == o.num_steps && num_slots == o.num_slots &&
           diag_fock == o.diag_fock && diagonal == o.diagonal &&
           has_weight == o.has_weight && pair_k40 == o.pair_k40 &&
           skip_aibj_out == o.skip_aibj_out && only_aibj_in == o.only_aibj_in &&
           stream_mode == o.stream_mode && small_work == o.small_work &&
           pindex_sig == o.pindex_sig;
  }
};

class V2TopologyPlanCache {
  std::mutex mu_;
  std::list<std::pair<V2TopologyPlanKey, std::shared_ptr<const V2TopologyPlan>>> lru_;

  static std::vector<size_t> make_pindex_sig(const std::array<std::shared_ptr<const IndexRange>, 3>& pindex) {
    std::vector<size_t> sig;
    sig.reserve(64);
    for (int sp = 0; sp < 3; ++sp) {
      const IndexRange& ir = *pindex[static_cast<size_t>(sp)];
      sig.push_back(static_cast<size_t>(ir.nblock()));
      sig.push_back(static_cast<size_t>(ir.size()));
      for (const auto& blk : ir.range()) {
        sig.push_back(blk.offset());
        sig.push_back(blk.size());
        sig.push_back(blk.key());
      }
    }
    return sig;
  }

  static void build_gemm_entry(const PlanTable& table,
                               const std::array<std::shared_ptr<const IndexRange>, 3>& pindex,
                               const bool diagonal, const bool has_weight, const bool small_work,
                               const int gidx, V2TopologyPlan& plan) {
    if (gidx < 0 || static_cast<size_t>(gidx) >= plan.gemms.size()) return;
    CachedGemmTiles& cg = plan.gemms[static_cast<size_t>(gidx)];
    if (cg.built) return;
    cg.built = true;
    const GemmSpec& g = table.gemms[gidx];
    if (!guard_active(g.guard, diagonal, has_weight)) return;
    if (should_skip_aibj_output_table(table, g.target_slot, g.out_rank, g.out_spaces)) return;
    if (!operand_view_has_active_term(g.opA, diagonal, has_weight) ||
        !operand_view_has_active_term(g.opB, diagonal, has_weight)) {
      return;
    }
    cg.eligible = true;
    enumerate_tiles<8>(pindex, g.out_rank, g.out_spaces, cg.out_tiles);
    enumerate_tiles<8>(pindex, g.k_rank, g.k_spaces, cg.k_tiles);
    size_t est_ops = 1;
    if (small_work) {
      for (int i = 0; i < g.out_rank; ++i) est_ops *= static_cast<size_t>(pindex[g.out_spaces[i]]->size());
      for (int i = 0; i < g.k_rank; ++i) est_ops *= static_cast<size_t>(pindex[g.k_spaces[i]]->size());
    }
    cg.run_serial_small = small_work && (est_ops < 65536ULL);
  }

  static void build_linear_entry(const PlanTable& table,
                                 const std::array<std::shared_ptr<const IndexRange>, 3>& pindex,
                                 const bool diagonal, const bool has_weight, const bool small_work,
                                 const int lidx, V2TopologyPlan& plan) {
    if (lidx < 0 || static_cast<size_t>(lidx) >= plan.linears.size()) return;
    CachedLinearTiles& cl = plan.linears[static_cast<size_t>(lidx)];
    if (cl.built) return;
    cl.built = true;
    const LinearSpec& ls = table.linears[lidx];
    if (should_skip_aibj_output_table(table, ls.target_slot, ls.out_rank, ls.out_spaces)) return;
    bool any = false;
    for (int i = 0; i < ls.n_terms; ++i) {
      if (guard_active(ls.terms[i].guard, diagonal, has_weight)) { any = true; break; }
    }
    cl.any_active_term = any;
    if (!any || ls.out_rank == 0) return;
    enumerate_tiles<8>(pindex, ls.out_rank, ls.out_spaces, cl.out_tiles);
    size_t est_ops = 1;
    if (small_work) {
      for (int i = 0; i < ls.out_rank; ++i) est_ops *= static_cast<size_t>(pindex[ls.out_spaces[i]]->size());
      est_ops *= static_cast<size_t>(std::max<int>(1, ls.n_terms));
    }
    cl.run_serial_small = small_work && (est_ops < 65536ULL);
  }

  static void build_ddot_entry(const PlanTable& table,
                               const std::array<std::shared_ptr<const IndexRange>, 3>& pindex,
                               const bool diagonal, const bool has_weight,
                               const int didx, V2TopologyPlan& plan) {
    if (didx < 0 || static_cast<size_t>(didx) >= plan.ddots.size()) return;
    CachedDdotTiles& cd = plan.ddots[static_cast<size_t>(didx)];
    if (cd.built) return;
    cd.built = true;
    const DdotSpec& d = table.ddots[didx];
    if (!guard_active(d.guard, diagonal, has_weight)) return;
    if (!operand_view_has_active_term(d.opA, diagonal, has_weight) ||
        (!d.is_unary_trace && !operand_view_has_active_term(d.opB, diagonal, has_weight))) {
      return;
    }
    cd.eligible = true;
    const int K = d.k_rank;
    enumerate_tiles<8>(pindex, K, d.k_spaces, cd.k_tiles);
    if (!d.is_unary_trace) {
      for (int ki = 0; ki < K; ++ki) cd.opA_axes[d.opA_perm_to_k[ki]] = -1 - ki;
      for (int ki = 0; ki < K; ++ki) cd.opB_axes[d.opB_perm_to_k[ki]] = -1 - ki;
    } else {
      for (int p = 0; p < d.opA.rank; ++p) cd.opA_axes[p] = -1 - d.opA_perm_to_k[p];
    }
  }

  static void build_paired_entry(const PlanTable& table,
                                 const std::array<std::shared_ptr<const IndexRange>, 3>& pindex,
                                 const bool diagonal, const bool has_weight,
                                 const bool pair_k40, const bool small_work,
                                 const int pidx, V2TopologyPlan& plan) {
    if (pidx < 0 || static_cast<size_t>(pidx) >= plan.paireds.size()) return;
    CachedPairedTiles& cp = plan.paireds[static_cast<size_t>(pidx)];
    if (cp.built) return;
    cp.built = true;
    const PairedSpec& ps = table.paireds[pidx];
    if (should_skip_aibj_output_table(table, ps.target_slot, ps.out_rank, ps.out_spaces)) {
      cp.skip_out = true;
      return;
    }
    const IndexRange& r0 = *pindex[static_cast<size_t>(ps.out_spaces[0])];
    const IndexRange& r1 = *pindex[static_cast<size_t>(ps.out_spaces[1])];
    const IndexRange& r2 = *pindex[static_cast<size_t>(ps.out_spaces[2])];
    const IndexRange& r3 = *pindex[static_cast<size_t>(ps.out_spaces[3])];
    if (!pair_k40 || r0.nblock() != r2.nblock() || r1.nblock() != r3.nblock()) {
      cp.use_paired_fast = false;
      for (int i = 0; i < ps.fg_count; ++i)
        build_gemm_entry(table, pindex, diagonal, has_weight, small_work, ps.fg_start + i, plan);
      if (ps.fl_idx >= 0)
        build_linear_entry(table, pindex, diagonal, has_weight, small_work, ps.fl_idx, plan);
      return;
    }
    cp.use_paired_fast = true;
    const int n0 = r0.nblock();
    const int n1 = r1.nblock();
    const int n01 = n0 * n1;
    cp.jobs.reserve(static_cast<size_t>(n01) * static_cast<size_t>(n01 + 1) / 2);
    for (int id01 = 0; id01 < n01; ++id01) {
      const int i0 = id01 / n1;
      const int i1 = id01 % n1;
      for (int id23 = id01; id23 < n01; ++id23) {
        const int i2 = id23 / n1;
        const int i3 = id23 % n1;
        cp.jobs.push_back(CachedPairJob{i0, i1, i2, i3, (id01 == id23)});
      }
    }
    cp.half_ktiles.resize(static_cast<size_t>(ps.hg_count));
    for (int i = 0; i < ps.hg_count; ++i) {
      const GemmSpec& hg = table.gemms[ps.hg_start + i];
      enumerate_tiles<8>(pindex, hg.k_rank, hg.k_spaces, cp.half_ktiles[static_cast<size_t>(i)]);
    }
  }

  static void build_stream_entry(const PlanTable& table,
                                 const std::array<std::shared_ptr<const IndexRange>, 3>& pindex,
                                 const bool diagonal, const bool has_weight,
                                 const bool pair_k40, const int stream_mode, const bool small_work,
                                 const int sidx, const char* step_label, V2TopologyPlan& plan) {
    if (sidx < 0 || static_cast<size_t>(sidx) >= plan.streams.size()) return;
    CachedStreamTiles& cs = plan.streams[static_cast<size_t>(sidx)];
    if (cs.built) return;
    cs.built = true;
    const StreamChainSpec& sc = table.streams[sidx];
    auto prep_fallback = [&]() {
      cs.use_stream = false;
      for (int fi = 0; fi < sc.fb_count; ++fi) {
        const StepRef& fsr = table.fallback_steps[sc.fb_start + fi];
        if (fsr.kind == 2) build_gemm_entry(table, pindex, diagonal, has_weight, small_work, fsr.sub_idx, plan);
        else if (fsr.kind == 3) build_linear_entry(table, pindex, diagonal, has_weight, small_work, fsr.sub_idx, plan);
        else if (fsr.kind == 4) build_ddot_entry(table, pindex, diagonal, has_weight, fsr.sub_idx, plan);
        else if (fsr.kind == 5) build_paired_entry(table, pindex, diagonal, has_weight, pair_k40, small_work, fsr.sub_idx, plan);
      }
    };

    bool tier_ok = false;
    if (sc.ownership == 0) tier_ok = (stream_mode >= 1);
    else if (sc.ownership == 1) tier_ok = (stream_mode >= 2);
    else tier_ok = (stream_mode >= 3);
    if (!tier_ok || !auto_rt::v2_stream_label_allowed(step_label)) {
      prep_fallback();
      return;
    }
    if (sc.ownership == 1) {
      if (sc.n_outer != 2 ||
          pindex[sc.temp_spaces[sc.outer_axes[0]]]->nblock() !=
              pindex[sc.temp_spaces[sc.outer_axes[1]]]->nblock()) {
        prep_fallback();
        return;
      }
    }
    cs.n_stream = sc.n_outer + sc.n_inner;
    bool is_stream_ax[8] = {false, false, false, false, false, false, false, false};
    for (int i = 0; i < sc.n_outer; ++i) {
      cs.stream_axes[i] = sc.outer_axes[i];
      is_stream_ax[sc.outer_axes[i]] = true;
    }
    for (int i = 0; i < sc.n_inner; ++i) {
      cs.stream_axes[sc.n_outer + i] = sc.inner_axes[i];
      is_stream_ax[sc.inner_axes[i]] = true;
    }
    cs.n_nonstream = 0;
    for (int ax = 0; ax < sc.temp_rank; ++ax) {
      if (!is_stream_ax[ax]) {
        cs.nonstream_axes[cs.n_nonstream] = ax;
        cs.ns_spaces[cs.n_nonstream] = sc.temp_spaces[ax];
        cs.ns_nblk[cs.n_nonstream] = pindex[cs.ns_spaces[cs.n_nonstream]]->nblock();
        ++cs.n_nonstream;
      }
    }
    size_t max_slab_elems = 1;
    for (int i = 0; i < cs.n_stream; ++i) {
      size_t mb = 0;
      for (const auto& idx : *pindex[sc.temp_spaces[cs.stream_axes[i]]]) mb = std::max<size_t>(mb, idx.size());
      max_slab_elems *= std::max<size_t>(1, mb);
    }
    for (int i = 0; i < cs.n_nonstream; ++i) {
      max_slab_elems *= static_cast<size_t>(pindex[cs.ns_spaces[i]]->size());
    }
    if (max_slab_elems * sizeof(double) > 16ULL * 1024ULL * 1024ULL) {
      prep_fallback();
      return;
    }

    cs.pmetas.resize(static_cast<size_t>(sc.n_priv_groups));
    size_t total_priv_bytes_per_thread = 0;
    for (int pg = 0; pg < sc.n_priv_groups; ++pg) {
      CachedPrivGroupMeta& pm = cs.pmetas[static_cast<size_t>(pg)];
      pm.slot = sc.priv_slots[pg];
      pm.rank = sc.priv_ranks[pg];
      pm.blk_keys.resize(static_cast<size_t>(pm.rank));
      for (int d = 0; d < pm.rank; ++d) {
        pm.spaces[d] = sc.priv_spaces[pg][d];
        const IndexRange& rng = *pindex[pm.spaces[d]];
        pm.nblk[d] = rng.nblock();
        pm.blk_keys[static_cast<size_t>(d)].reserve(static_cast<size_t>(pm.nblk[d]));
        for (const auto& blk : rng.range()) pm.blk_keys[static_cast<size_t>(d)].push_back(blk.key());
      }
      enumerate_tiles<8>(pindex, pm.rank, pm.spaces, pm.tiles);
      pm.offsets.resize(pm.tiles.size());
      size_t cur = 0;
      for (size_t ti = 0; ti < pm.tiles.size(); ++ti) {
        pm.offsets[ti] = cur;
        size_t blk_el = 1;
        for (int d = 0; d < pm.rank; ++d) blk_el *= pm.tiles[ti][d].size();
        cur += blk_el;
      }
      pm.total_elems = cur;
      total_priv_bytes_per_thread += cur * sizeof(double);
    }
    if (total_priv_bytes_per_thread > 16ULL * 1024ULL * 1024ULL) {
      cs.pmetas.clear();
      prep_fallback();
      return;
    }

    cs.use_stream = true;
    enumerate_tiles<8>(pindex, cs.n_nonstream, cs.ns_spaces, cs.nonstream_tiles);
    cs.prod_ktiles.resize(static_cast<size_t>(sc.prod_count));
    for (int pi = 0; pi < sc.prod_count; ++pi) {
      const StreamProdSpec& pr = table.stream_prods[sc.prod_start + pi];
      if (pr.kind == 0) {
        const GemmSpec& pg = table.gemms[pr.op_idx];
        enumerate_tiles<8>(pindex, pg.k_rank, pg.k_spaces, cs.prod_ktiles[static_cast<size_t>(pi)]);
      }
    }
    {
      std::array<Index, 4> cur{};
      std::function<void(int)> dfs_in = [&](int d) {
        if (d == sc.n_inner) { cs.inner_tuples.push_back(cur); return; }
        for (const auto& idx : *pindex[sc.temp_spaces[sc.inner_axes[d]]]) {
          cur[d] = idx;
          dfs_in(d + 1);
        }
      };
      dfs_in(0);
    }
    if (sc.ownership == 1) {
      const auto& bv0 = pindex[sc.temp_spaces[sc.outer_axes[0]]]->range();
      const auto& bv1 = pindex[sc.temp_spaces[sc.outer_axes[1]]]->range();
      const size_t nb = bv0.size();
      cs.jobs.reserve(nb * (nb + 1) / 2);
      for (size_t u = 0; u < nb; ++u) {
        for (size_t v = u; v < nb; ++v) {
          CachedStreamOuterJob jb;
          jb.is_swap = true;
          jb.same_uv = (u == v);
          jb.tup1[0] = bv0[u];
          jb.tup1[1] = bv1[v];
          if (u < v) {
            jb.tup2[0] = bv0[v];
            jb.tup2[1] = bv1[u];
          }
          cs.jobs.push_back(jb);
        }
      }
    } else {
      std::array<Index, 4> cur{};
      std::function<void(int)> dfs_out = [&](int d) {
        if (d == sc.n_outer) {
          CachedStreamOuterJob jb;
          jb.tup1 = cur;
          cs.jobs.push_back(jb);
          return;
        }
        for (const auto& idx : *pindex[sc.temp_spaces[sc.outer_axes[d]]]) {
          cur[d] = idx;
          dfs_out(d + 1);
        }
      };
      dfs_out(0);
    }
  }

 public:
  static V2TopologyPlanCache& instance() {
    static V2TopologyPlanCache c;
    return c;
  }

  std::shared_ptr<const V2TopologyPlan> get_or_build(
      const PlanTable& table,
      const std::array<std::shared_ptr<const IndexRange>, 3>& pindex,
      const bool diagonal,
      const bool has_weight,
      const bool pair_k40) {
    const int stream_mode = auto_rt::v2_stream_mode();
    const bool small_work = auto_rt::v2_small_work_enabled();
    V2TopologyPlanKey key;
    key.steps_ptr = table.steps;
    key.gemms_ptr = table.gemms;
    key.num_steps = table.num_steps;
    key.num_slots = table.num_slots;
    key.diag_fock = table.diag_fock;
    key.diagonal = diagonal;
    key.has_weight = has_weight;
    key.pair_k40 = pair_k40;
    key.skip_aibj_out = detail_schur::tls_skip_aibj_output();
    key.only_aibj_in = detail_schur::tls_only_aibj_input();
    key.stream_mode = stream_mode;
    key.small_work = small_work;
    key.pindex_sig = make_pindex_sig(pindex);

    {
      std::lock_guard<std::mutex> lock(mu_);
      for (auto it = lru_.begin(); it != lru_.end(); ++it) {
        if (it->first == key) {
          auto res = it->second;
          if (it != lru_.begin()) lru_.splice(lru_.begin(), lru_, it);
          return res;
        }
      }
    }

    auto plan = std::make_shared<V2TopologyPlan>();
    plan->use_schur_filter = build_schur_active_plan(
        table, diagonal, has_weight, pair_k40, plan->schur_step_live, plan->schur_ext_needed);

    // Determine max sub-indices across all reachable steps (main, paired fallbacks, stream fallbacks).
    int max_g = -1, max_l = -1, max_d = -1, max_p = -1, max_s = -1;
    auto scan_step = [&](const StepRef& sr) {
      if (sr.kind == 2) max_g = std::max<int>(max_g, sr.sub_idx);
      else if (sr.kind == 3) max_l = std::max<int>(max_l, sr.sub_idx);
      else if (sr.kind == 4) max_d = std::max<int>(max_d, sr.sub_idx);
      else if (sr.kind == 5) {
        max_p = std::max<int>(max_p, sr.sub_idx);
        const PairedSpec& ps = table.paireds[sr.sub_idx];
        if (ps.fg_count > 0) max_g = std::max<int>(max_g, ps.fg_start + ps.fg_count - 1);
        if (ps.fl_idx >= 0) max_l = std::max<int>(max_l, ps.fl_idx);
      } else if (sr.kind == 6) {
        if (guard_active(table.opaques[sr.sub_idx].guard, diagonal, has_weight))
          plan->has_active_opaque = true;
      } else if (sr.kind == 7) {
        max_s = std::max<int>(max_s, sr.sub_idx);
        const StreamChainSpec& sc = table.streams[sr.sub_idx];
        for (int fi = 0; fi < sc.fb_count; ++fi) {
          const StepRef& fsr = table.fallback_steps[sc.fb_start + fi];
          if (fsr.kind == 2) max_g = std::max<int>(max_g, fsr.sub_idx);
          else if (fsr.kind == 3) max_l = std::max<int>(max_l, fsr.sub_idx);
          else if (fsr.kind == 4) max_d = std::max<int>(max_d, fsr.sub_idx);
          else if (fsr.kind == 5) {
            max_p = std::max<int>(max_p, fsr.sub_idx);
            const PairedSpec& ps = table.paireds[fsr.sub_idx];
            if (ps.fg_count > 0) max_g = std::max<int>(max_g, ps.fg_start + ps.fg_count - 1);
            if (ps.fl_idx >= 0) max_l = std::max<int>(max_l, ps.fl_idx);
          } else if (fsr.kind == 6) {
            if (guard_active(table.opaques[fsr.sub_idx].guard, diagonal, has_weight))
              plan->has_active_opaque = true;
          }
        }
      }
    };
    for (int si = 0; si < table.num_steps; ++si) {
      if (plan->use_schur_filter && !plan->schur_step_live[static_cast<size_t>(si)]) continue;
      scan_step(table.steps[si]);
    }

    plan->gemms.resize(static_cast<size_t>(max_g + 1));
    plan->linears.resize(static_cast<size_t>(max_l + 1));
    plan->ddots.resize(static_cast<size_t>(max_d + 1));
    plan->paireds.resize(static_cast<size_t>(max_p + 1));
    plan->streams.resize(static_cast<size_t>(max_s + 1));

    for (int si = 0; si < table.num_steps; ++si) {
      if (plan->use_schur_filter && !plan->schur_step_live[static_cast<size_t>(si)]) continue;
      const StepRef& sr = table.steps[si];
      if (sr.kind == 2) build_gemm_entry(table, pindex, diagonal, has_weight, small_work, sr.sub_idx, *plan);
      else if (sr.kind == 3) build_linear_entry(table, pindex, diagonal, has_weight, small_work, sr.sub_idx, *plan);
      else if (sr.kind == 4) build_ddot_entry(table, pindex, diagonal, has_weight, sr.sub_idx, *plan);
      else if (sr.kind == 5) build_paired_entry(table, pindex, diagonal, has_weight, pair_k40, small_work, sr.sub_idx, *plan);
      else if (sr.kind == 7) build_stream_entry(table, pindex, diagonal, has_weight, pair_k40, stream_mode, small_work, sr.sub_idx, sr.label, *plan);
    }

    std::lock_guard<std::mutex> lock(mu_);
    for (auto it = lru_.begin(); it != lru_.end(); ++it) {
      if (it->first == key) return it->second;
    }
    lru_.emplace_front(std::move(key), plan);
    while (lru_.size() > 64) lru_.pop_back();
    return plan;
  }
};

#if defined(_OPENMP) && !defined(SMITH_V2_MOCK_TENSOR)
// Shared per-step control block for single persistent inner OpenMP execution across all V2 steps.
// Written exclusively inside `#pragma omp single` (implicit barrier) and read by all team threads.
struct PersistentTeamShared {
  int gemm_mode = 0;  // 0=skip/already-done, 1=coalesced_g6, 2=par_out, 3=par_k
  const double* cached_g6 = nullptr;
  int lazy_slotA = -1;
  int lazy_slotB = -1;
  bool free_lazyA = false;
  bool free_lazyB = false;
  Tensor* dst_t = nullptr;
  double* dst_base = nullptr;
  double scalar_alpha = 1.0;

  // Coalesced gamma6 shared buffers (reused across Gamma6 steps in the same queue)
  std::vector<size_t> g6_col_offs;
  std::vector<double> g6_b_all;
  std::vector<double> g6_c_all;
  size_t g6_k_dim = 0;
  size_t g6_total_ext = 0;
  size_t g6_nb = 0;
  int g6_ext_ax = 0;

  // k_tiles parallel reduction shared
  double* k_accum_ptr = nullptr;

  // Ddot shared partials
  std::vector<double> ddot_partials;
  double ddot_alpha = 0.0;
  bool ddot_active = false;

  // StreamingChain shared
  bool stream_active = false;
  std::vector<int> stream_lazy_slots;
  std::vector<std::vector<double>> stream_priv_bufs;
};

inline void run_gemm_step_in_team(
    ExecState& st,
    const V2TopologyPlan& plan,
    const int gidx,
    PersistentTeamShared& sh,
    ::bagel::thread_budget::ParallelExceptionSlot& pexc,
    const int tid,
    const int nteam,
    auto_rt::AutoWorkspace& ws) {
  const GemmSpec& g = st.table.gemms[gidx];
  const CachedGemmTiles& cg = plan.gemms[static_cast<size_t>(gidx)];
  if (!cg.eligible) return;

  #pragma omp single
  {
    sh.gemm_mode = 0;
    sh.cached_g6 = nullptr;
    sh.lazy_slotA = -1;
    sh.lazy_slotB = -1;
    sh.free_lazyA = false;
    sh.free_lazyB = false;
    if (!pexc.has_exception()) {
      pexc.run([&]() {
        const bool has_eig_w = weight_has_eig(g.outer_weight);
        const double scalar_alpha = has_eig_w
            ? 1.0
            : eval_weight_scalar(g.outer_weight, st.e0, st.scalar_vals.data());
        if (!has_eig_w && scalar_alpha == 0.0) return;
        sh.scalar_alpha = scalar_alpha;

        const int lazy_slotA = (!g.opA.is_linear_comb) ? g.opA.direct_slot : -1;
        const int lazy_slotB = (!g.opB.is_linear_comb) ? g.opB.direct_slot : -1;
        sh.lazy_slotA = lazy_slotA;
        sh.lazy_slotB = lazy_slotB;

        const double* cached_gamma6 = nullptr;
        if (g.is_gamma6 && g.nA == 6 && !g.opA.is_linear_comb) {
          const int slotA = g.opA.direct_slot;
          const int gid = parse_gamma_id(st.table.tensor_names[slotA]);
          if (gid < 0) throw std::runtime_error("is_gamma6 operand is not a Gamma* tensor");
          auto* rcache = static_cast<CASPT2::ResidualGammaCache*>(st.gamma_cache);
          const IndexRange& act_rng = *st.pindex[1];
          if (rcache != nullptr && act_rng.nblock() == 1 && act_rng.size() >= 4 &&
              g.k_rank == 3 && g.out_rank == 4 && g.nM == 3 && g.nN == 1 && !g.opB.is_linear_comb &&
              g.n_keigs == 0) {
            const Index x = act_rng.front();
            const size_t nact = static_cast<size_t>(x.size());
            uint64_t lkey = static_cast<uint64_t>(gid);
            lkey = (lkey * 1315423911ULL) ^ (g.transA ? 1ULL : 2ULL);
            for (int i = 0; i < 6; ++i) {
              int canon = 99;
              if (g.opA_axes[i] >= 0) {
                for (int mi = 0; mi < 3; ++mi) if (g.m_axes[mi] == g.opA_axes[i]) { canon = mi; break; }
              } else {
                for (int ki = 0; ki < 3; ++ki) if (-1 - g.k_order[ki] == g.opA_axes[i]) { canon = 3 + ki; break; }
              }
              lkey = (lkey * 33ULL) ^ static_cast<uint64_t>(canon + 16);
            }
            cached_gamma6 = rcache->packed_gamma6(
                lkey, nact,
                [&]() -> std::shared_ptr<Tensor> { return st.resolve_gamma(gid); },
                [&](const Tensor& gamma, double* out_buf) {
                  ExecState tmp_st = st;
                  tmp_st.slots[slotA] = std::shared_ptr<Tensor>(
                      const_cast<Tensor*>(&gamma), [](Tensor*) {});
                  tmp_st.slot_bases[slotA] = gamma.storage_window().local_data();
                  Index fake_out[8];
                  for (int mi = 0; mi < 3; ++mi) fake_out[g.m_axes[mi]] = x;
                  fake_out[g.n_axes[0]] = x;
                  Index fake_k[8];
                  for (int ki = 0; ki < 3; ++ki) fake_k[g.k_order[ki]] = x;
                  int M = 0, N = 0, K = 0, n_tgtA = 0, n_tgtB = 0;
                  int tgtA_tags[8], tgtB_tags[8];
                  size_t tgtA_ext[8], tgtA_off[8], tgtB_ext[8], tgtB_off[8], mn_ext[8];
                  build_gemm_pack_descriptors(
                      g, fake_out, fake_k, M, N, K,
                      n_tgtA, tgtA_tags, tgtA_ext, tgtA_off,
                      n_tgtB, tgtB_tags, tgtB_ext, tgtB_off, mn_ext);
                  std::vector<double> tmp_vec;
                  const double* packed = pack_operand_view(
                      tmp_st, g.opA, g.nA, g.opA_axes,
                      n_tgtA, tgtA_tags, tgtA_ext, tgtA_off,
                      fake_out, fake_k,
                      false, 0, nullptr, g.k_order, tmp_vec, true, 1.0);
                  if (packed) std::copy_n(packed, static_cast<size_t>(M) * static_cast<size_t>(K), out_buf);
                  else std::fill_n(out_buf, static_cast<size_t>(M) * static_cast<size_t>(K), 0.0);
                });
          }
        }
        sh.cached_g6 = cached_gamma6;

        if (!cached_gamma6 && lazy_slotA >= 0 && st.lazy_large_gamma[lazy_slotA] && !st.slots[lazy_slotA]) {
          const int gid = parse_gamma_id(st.table.tensor_names[lazy_slotA]);
          if (gid < 0) throw std::runtime_error("lazy_large_gamma opA is not a Gamma* tensor");
          auto lazy_A = st.resolve_gamma(gid);
          if (!lazy_A) throw std::runtime_error("resolve_gamma returned null for lazy opA");
          st.slots[lazy_slotA] = std::move(lazy_A);
          st.refresh_slot_base(lazy_slotA);
          sh.free_lazyA = true;
        } else if (!cached_gamma6 && lazy_slotA >= 0 && !st.slot_bases[lazy_slotA] && st.slots[lazy_slotA]) {
          st.refresh_slot_base(lazy_slotA);
        }

        if (lazy_slotB >= 0 && st.lazy_large_gamma[lazy_slotB] && !st.slots[lazy_slotB]) {
          const int gid = parse_gamma_id(st.table.tensor_names[lazy_slotB]);
          if (gid < 0) throw std::runtime_error("lazy_large_gamma opB is not a Gamma* tensor");
          auto lazy_B = st.resolve_gamma(gid);
          if (!lazy_B) throw std::runtime_error("resolve_gamma returned null for lazy opB");
          st.slots[lazy_slotB] = std::move(lazy_B);
          st.refresh_slot_base(lazy_slotB);
          sh.free_lazyB = true;
        } else if (lazy_slotB >= 0 && !st.slot_bases[lazy_slotB] && st.slots[lazy_slotB]) {
          st.refresh_slot_base(lazy_slotB);
        }

        sh.dst_t = st.slots[g.target_slot].get();
        sh.dst_base = const_cast<double*>(st.slot_bases[g.target_slot]);

        // Mode 1: L3-aware free-index coalescing for cached 6-index Gamma steps
        if (cached_gamma6 && g.nN == 1 && g.k_rank == 3 && g.nM == 3 && cg.out_tiles.size() > 1) {
          const int nact = st.pindex[1]->size();
          const size_t k_dim = static_cast<size_t>(nact) * nact * nact;
          const size_t gamma_bytes = k_dim * k_dim * sizeof(double);
          const int ext_ax = g.n_axes[0];
          const IndexRange& ext_rng = *st.pindex[static_cast<size_t>(g.out_spaces[ext_ax])];
          if (CASPT2::residual_gamma_coalesce_enabled(gamma_bytes) && ext_rng.nblock() > 1 && mpi__->size() == 1) {
            const auto& ext_blocks = ext_rng.range();
            const size_t nb = ext_blocks.size();
            sh.g6_col_offs.resize(nb);
            size_t total_ext = 0;
            for (size_t i = 0; i < nb; ++i) {
              sh.g6_col_offs[i] = total_ext;
              total_ext += ext_blocks[i].size();
            }
            sh.g6_k_dim = k_dim;
            sh.g6_total_ext = total_ext;
            sh.g6_nb = nb;
            sh.g6_ext_ax = ext_ax;
            if (sh.g6_b_all.size() < k_dim * total_ext) sh.g6_b_all.resize(k_dim * total_ext);
            if (sh.g6_c_all.size() < k_dim * total_ext) sh.g6_c_all.resize(k_dim * total_ext);
            sh.gemm_mode = 1;
            return;
          }
        }

        if (!cg.run_serial_small &&
            (cg.out_tiles.size() >= 4 ||
             (cg.out_tiles.size() >= 2 &&
              (cg.out_tiles.size() >= static_cast<size_t>(nteam) || cg.k_tiles.size() < 2)))) {
          sh.gemm_mode = 2;
        } else if (!cg.run_serial_small && cg.k_tiles.size() >= 2) {
          size_t max_out_sz = 1;
          for (size_t ti = 0; ti < cg.out_tiles.size(); ++ti) {
            size_t osz = 1;
            for (int i = 0; i < g.out_rank; ++i) osz *= cg.out_tiles[ti][i].size();
            max_out_sz = std::max<size_t>(max_out_sz, osz);
          }
          sh.k_accum_ptr = auto_rt::AutoWorkspace::ensure(
              st.k_red_accum, static_cast<size_t>(nteam) * max_out_sz);
          sh.gemm_mode = 3;
        } else {
          for (size_t ti = 0; ti < cg.out_tiles.size(); ++ti) {
            const Index* out_idx = cg.out_tiles[ti].data();
            double* dst_block = locate_block_mut(sh.dst_t, sh.dst_base, g.out_rank, out_idx);
            execute_gemm_out_tile(st, g, out_idx, cg.k_tiles, dst_block, ws, false, cached_gamma6);
          }
          if (sh.free_lazyA) { st.slots[lazy_slotA].reset(); st.slot_bases[lazy_slotA] = nullptr; sh.free_lazyA = false; }
          if (sh.free_lazyB) { st.slots[lazy_slotB].reset(); st.slot_bases[lazy_slotB] = nullptr; sh.free_lazyB = false; }
          sh.gemm_mode = 0;
        }
      });
    }
  }  // implicit barrier

  if (sh.gemm_mode == 1) {
    const Index x = st.pindex[1]->front();
    const int ext_ax = sh.g6_ext_ax;
    const auto& ext_blocks = st.pindex[static_cast<size_t>(g.out_spaces[ext_ax])]->range();
    const size_t nb = sh.g6_nb;
    const size_t k_dim = sh.g6_k_dim;
    const size_t total_ext = sh.g6_total_ext;

    #pragma omp for schedule(static)
    for (size_t bi = 0; bi < nb; ++bi) {
      if (pexc.has_exception()) continue;
      pexc.run([&]() {
        Index fake_out[8];
        for (int mi = 0; mi < 3; ++mi) fake_out[g.m_axes[mi]] = x;
        fake_out[ext_ax] = ext_blocks[bi];
        Index fake_k[8];
        for (int ki = 0; ki < 3; ++ki) fake_k[g.k_order[ki]] = x;
        int m_b = 0, n_b = 0, k_b = 0, nA_b = 0, nB_b = 0;
        int tA[8], tB[8];
        size_t eA[8], oA[8], eB[8], oB[8], mn_b[8];
        build_gemm_pack_descriptors(g, fake_out, fake_k, m_b, n_b, k_b, nA_b, tA, eA, oA, nB_b, tB, eB, oB, mn_b);
        const double* ptrB = pack_operand_view(
            st, g.opB, g.nB, g.opB_axes,
            nB_b, tB, eB, oB, fake_out, fake_k,
            false, 0, nullptr, g.k_order, ws.b1);
        const size_t ne = ext_blocks[bi].size();
        if (!ptrB) {
          if (!g.transB) {
            std::fill_n(sh.g6_b_all.data() + sh.g6_col_offs[bi] * k_dim, k_dim * ne, 0.0);
          } else {
            for (size_t ik = 0; ik < k_dim; ++ik)
              std::fill_n(sh.g6_b_all.data() + sh.g6_col_offs[bi] + ik * total_ext, ne, 0.0);
          }
        } else if (!g.transB) {
          std::copy_n(ptrB, k_dim * ne, sh.g6_b_all.data() + sh.g6_col_offs[bi] * k_dim);
        } else {
          for (size_t ik = 0; ik < k_dim; ++ik) {
            double* dst_row = sh.g6_b_all.data() + sh.g6_col_offs[bi] + ik * total_ext;
            for (size_t ie = 0; ie < ne; ++ie) dst_row[ie] = ptrB[ie + ne * ik];
          }
        }
      });
    }

    if (!pexc.has_exception()) {
      const int K_int = static_cast<int>(k_dim);
      const int M_int = static_cast<int>(k_dim);
      const int N_tot = static_cast<int>(total_ext);
      const int ldB = g.transB ? N_tot : K_int;
      if (total_ext >= static_cast<size_t>(nteam)) {
        const size_t c0 = (total_ext * static_cast<size_t>(tid)) / static_cast<size_t>(nteam);
        const size_t c1 = (total_ext * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nteam);
        if (c1 > c0) {
          const double* b_slice = g.transB ? (sh.g6_b_all.data() + c0) : (sh.g6_b_all.data() + c0 * k_dim);
          double* c_slice = sh.g6_c_all.data() + c0 * k_dim;
          dgemm_(g.transA ? "T" : "N", g.transB ? "T" : "N",
                 M_int, static_cast<int>(c1 - c0), K_int, 1.0,
                 sh.cached_g6, K_int, b_slice, ldB, 0.0, c_slice, M_int);
        }
      } else {
        const size_t r0 = (k_dim * static_cast<size_t>(tid)) / static_cast<size_t>(nteam);
        const size_t r1 = (k_dim * static_cast<size_t>(tid + 1)) / static_cast<size_t>(nteam);
        if (r1 > r0) {
          const double* a_slice = g.transA ? (sh.cached_g6 + r0 * k_dim) : (sh.cached_g6 + r0);
          double* c_slice = sh.g6_c_all.data() + r0;
          dgemm_(g.transA ? "T" : "N", g.transB ? "T" : "N",
                 static_cast<int>(r1 - r0), N_tot, K_int, 1.0,
                 a_slice, K_int, sh.g6_b_all.data(), ldB, 0.0, c_slice, M_int);
        }
      }
    }
    #pragma omp barrier

    #pragma omp for schedule(static)
    for (size_t bi = 0; bi < nb; ++bi) {
      if (pexc.has_exception()) continue;
      pexc.run([&]() {
        Index out_idx[8];
        for (int mi = 0; mi < 3; ++mi) out_idx[g.m_axes[mi]] = x;
        out_idx[ext_ax] = ext_blocks[bi];
        double* dst_block = locate_block_mut(sh.dst_t, sh.dst_base, g.out_rank, out_idx);
        const size_t ne = ext_blocks[bi].size();
        const double* c_slice = sh.g6_c_all.data() + sh.g6_col_offs[bi] * k_dim;
        if (g.c_direct && !weight_has_eig(g.outer_weight)) {
          const size_t n_el = k_dim * ne;
          for (size_t p = 0; p < n_el; ++p) dst_block[p] += sh.scalar_alpha * c_slice[p];
        } else {
          size_t mn_e[8] = {static_cast<size_t>(x.size()), static_cast<size_t>(x.size()),
                            static_cast<size_t>(x.size()), ne, 1, 1, 1, 1};
          scatter_epilogue(st, g, out_idx, mn_e, c_slice, dst_block);
        }
      });
    }
  } else if (sh.gemm_mode == 2) {
    #pragma omp for schedule(dynamic, 1)
    for (size_t ti = 0; ti < cg.out_tiles.size(); ++ti) {
      if (pexc.has_exception()) continue;
      pexc.run([&]() {
        const Index* out_idx = cg.out_tiles[ti].data();
        double* dst_block = locate_block_mut(sh.dst_t, sh.dst_base, g.out_rank, out_idx);
        execute_gemm_out_tile(st, g, out_idx, cg.k_tiles, dst_block, ws, false, sh.cached_g6);
      });
    }
  } else if (sh.gemm_mode == 3) {
    const bool need_epilogue = (!g.c_direct) || weight_has_eig(g.outer_weight);
    for (size_t ti = 0; ti < cg.out_tiles.size(); ++ti) {
      const Index* out_idx = cg.out_tiles[ti].data();
      size_t out_sz = 1;
      for (int i = 0; i < g.out_rank; ++i) out_sz *= out_idx[i].size();
      double* tbuf = sh.k_accum_ptr + static_cast<size_t>(tid) * out_sz;
      std::fill_n(tbuf, out_sz, 0.0);

      #pragma omp for schedule(static)
      for (size_t kt = 0; kt < cg.k_tiles.size(); ++kt) {
        if (pexc.has_exception()) continue;
        pexc.run([&]() {
          Index k_idx_by_tag[8];
          for (int ki = 0; ki < g.k_rank; ++ki) k_idx_by_tag[g.k_order[ki]] = cg.k_tiles[kt][ki];
          int M = 1, N = 1, K = 1, n_tgtA = 0, n_tgtB = 0;
          int tgtA_tags[8], tgtB_tags[8];
          size_t tgtA_ext[8], tgtA_off[8], tgtB_ext[8], tgtB_off[8], mn_loc[8];
          build_gemm_pack_descriptors(
              g, out_idx, k_idx_by_tag, M, N, K,
              n_tgtA, tgtA_tags, tgtA_ext, tgtA_off,
              n_tgtB, tgtB_tags, tgtB_ext, tgtB_off, mn_loc);
          const double* ptrA = sh.cached_g6;
          if (!ptrA) {
            ptrA = pack_operand_view(
                st, g.opA, g.nA, g.opA_axes,
                n_tgtA, tgtA_tags, tgtA_ext, tgtA_off,
                out_idx, k_idx_by_tag,
                true, g.n_keigs, g.k_eigs, g.k_order, ws.b0);
          }
          const double* ptrB = ptrA ? pack_operand_view(
              st, g.opB, g.nB, g.opB_axes,
              n_tgtB, tgtB_tags, tgtB_ext, tgtB_off,
              out_idx, k_idx_by_tag,
              false, 0, nullptr, g.k_order, ws.b1) : nullptr;
          if (ptrA && ptrB) {
            const int ldA = std::max<int>(1, g.transA ? K : M);
            const int ldB = std::max<int>(1, g.transB ? N : K);
            dgemm_(g.transA ? "T" : "N", g.transB ? "T" : "N",
                   M, N, K, 1.0, ptrA, ldA, ptrB, ldB, 1.0, tbuf, std::max<int>(1, M));
          }
        });
      }

      #pragma omp single
      {
        if (!pexc.has_exception()) {
          pexc.run([&]() {
            double* dst_block = locate_block_mut(sh.dst_t, sh.dst_base, g.out_rank, out_idx);
            double* red = auto_rt::AutoWorkspace::ensure(ws.obuf, out_sz);
            std::copy_n(sh.k_accum_ptr, out_sz, red);
            for (int t = 1; t < nteam; ++t) {
              const double* tb = sh.k_accum_ptr + static_cast<size_t>(t) * out_sz;
              for (size_t p = 0; p < out_sz; ++p) red[p] += tb[p];
            }
            if (need_epilogue) {
              size_t mn_ext[8] = {1, 1, 1, 1, 1, 1, 1, 1};
              for (int mi = 0; mi < g.nM; ++mi) mn_ext[mi] = out_idx[g.m_axes[mi]].size();
              for (int ni = 0; ni < g.nN; ++ni) mn_ext[g.nM + ni] = out_idx[g.n_axes[ni]].size();
              scatter_epilogue(st, g, out_idx, mn_ext, red, dst_block);
            } else {
              for (size_t p = 0; p < out_sz; ++p) dst_block[p] += sh.scalar_alpha * red[p];
            }
          });
        }
      }
    }
  }

  // Unconditional trailing single+barrier: guarantees every thread has finished reading
  // sh.gemm_mode / sh.free_lazy* before any thread can enter the next step's #pragma omp single
  // and mutate PersistentTeamShared (prevents cross-step sh.gemm_mode race / deadlock!).
  #pragma omp single
  {
    if (sh.free_lazyA) { st.slots[sh.lazy_slotA].reset(); st.slot_bases[sh.lazy_slotA] = nullptr; sh.free_lazyA = false; }
    if (sh.free_lazyB) { st.slots[sh.lazy_slotB].reset(); st.slot_bases[sh.lazy_slotB] = nullptr; sh.free_lazyB = false; }
  }
}

inline void run_linear_step_in_team(
    ExecState& st,
    const V2TopologyPlan& plan,
    const int lidx,
    ::bagel::thread_budget::ParallelExceptionSlot& pexc) {
  const LinearSpec& ls = st.table.linears[lidx];
  const CachedLinearTiles& cl = plan.linears[static_cast<size_t>(lidx)];
  if (!cl.any_active_term) return;
  if (ls.out_rank == 0 || cl.run_serial_small || cl.out_tiles.size() < 4) {
    #pragma omp single
    {
      if (!pexc.has_exception()) {
        pexc.run([&]() {
          if (ls.out_rank == 0) {
            run_linear_tile_into_buf(st, ls, nullptr, nullptr, true);
          } else {
            Tensor* dst_t = st.slots[ls.target_slot].get();
            double* dst_base = const_cast<double*>(st.slot_bases[ls.target_slot]);
            for (size_t ti = 0; ti < cl.out_tiles.size(); ++ti) {
              const Index* out_idx = cl.out_tiles[ti].data();
              double* dst_block = locate_block_mut(dst_t, dst_base, ls.out_rank, out_idx);
              run_linear_tile_into_buf(st, ls, out_idx, dst_block, false);
            }
          }
        });
      }
    }
    return;
  }
  Tensor* dst_t = st.slots[ls.target_slot].get();
  double* dst_base = const_cast<double*>(st.slot_bases[ls.target_slot]);
  #pragma omp for schedule(dynamic, 1)
  for (size_t ti = 0; ti < cl.out_tiles.size(); ++ti) {
    if (pexc.has_exception()) continue;
    pexc.run([&]() {
      const Index* out_idx = cl.out_tiles[ti].data();
      double* dst_block = locate_block_mut(dst_t, dst_base, ls.out_rank, out_idx);
      run_linear_tile_into_buf(st, ls, out_idx, dst_block, false);
    });
  }
}

inline void run_ddot_step_in_team(
    ExecState& st,
    const V2TopologyPlan& plan,
    const int didx,
    PersistentTeamShared& sh,
    ::bagel::thread_budget::ParallelExceptionSlot& pexc,
    const int tid,
    const int nteam,
    auto_rt::AutoWorkspace& ws) {
  const DdotSpec& d = st.table.ddots[didx];
  const CachedDdotTiles& cd = plan.ddots[static_cast<size_t>(didx)];
  if (!cd.eligible) return;

  #pragma omp single
  {
    sh.ddot_active = false;
    sh.ddot_alpha = 0.0;
    if (!pexc.has_exception()) {
      pexc.run([&]() {
        sh.ddot_alpha = eval_weight_scalar(d.outer_weight, st.e0, st.scalar_vals.data());
        sh.ddot_active = (sh.ddot_alpha != 0.0);
      });
    }
  }
  if (sh.ddot_active) {
    const int K = d.k_rank;
    int k_tags[8], k_id_list[8];
    for (int ki = 0; ki < K; ++ki) { k_tags[ki] = -1 - ki; k_id_list[ki] = ki; }
    double thread_total = 0.0;

    #pragma omp for schedule(dynamic) nowait
    for (size_t kt = 0; kt < cd.k_tiles.size(); ++kt) {
      if (pexc.has_exception()) continue;
      pexc.run([&]() {
        Index k_idx[8];
        size_t k_ext[8], k_off[8];
        size_t n_el = 1;
        for (int ki = 0; ki < K; ++ki) {
          k_idx[ki] = cd.k_tiles[kt][ki];
          k_ext[ki] = k_idx[ki].size();
          k_off[ki] = k_idx[ki].offset();
          n_el *= k_ext[ki];
        }
        if (!d.is_unary_trace) {
          const double* ptrA = pack_operand_view(
              st, d.opA, d.opA.rank, cd.opA_axes,
              K, k_tags, k_ext, k_off,
              nullptr, k_idx,
              true, d.n_keigs, d.k_eigs, k_id_list, ws.b0);
          const double* ptrB = ptrA ? pack_operand_view(
              st, d.opB, d.opB.rank, cd.opB_axes,
              K, k_tags, k_ext, k_off,
              nullptr, k_idx,
              false, 0, nullptr, k_id_list, ws.b1) : nullptr;
          if (ptrA && ptrB) {
            double loc = 0.0;
            for (size_t i = 0; i < n_el; ++i) loc += ptrA[i] * ptrB[i];
            thread_total += loc;
          }
        } else {
          const bool need_keig = (d.n_keigs > 0);
          const double* eig_ptr = st.eig ? st.eig->data() : nullptr;
          Index src_idx[8];
          for (int p = 0; p < d.opA.rank; ++p) src_idx[p] = k_idx[d.opA_perm_to_k[p]];
          size_t src_ext[8], src_stride[8];
          for (int p = 0; p < d.opA.rank; ++p) src_ext[p] = src_idx[p].size();
          compute_strides(d.opA.rank, src_ext, src_stride);

          size_t step_by_k[8] = {0, 0, 0, 0, 0, 0, 0, 0};
          for (int p = 0; p < d.opA.rank; ++p) step_by_k[d.opA_perm_to_k[p]] += src_stride[p];
          size_t d_k[8] = {1, 1, 1, 1, 1, 1, 1, 1};
          for (int ki = 0; ki < K; ++ki) d_k[ki] = k_ext[ki];

          if (!d.opA.is_linear_comb) {
            const double* src = locate_block_const(
                st.slots[d.opA.direct_slot].get(), st.slot_bases[d.opA.direct_slot], d.opA.rank, src_idx);
            if (src) {
            size_t kc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            double loc = 0.0;
            for (kc[7] = 0; kc[7] < d_k[7]; ++kc[7])
              for (kc[6] = 0; kc[6] < d_k[6]; ++kc[6])
                for (kc[5] = 0; kc[5] < d_k[5]; ++kc[5])
                  for (kc[4] = 0; kc[4] < d_k[4]; ++kc[4])
                    for (kc[3] = 0; kc[3] < d_k[3]; ++kc[3])
                      for (kc[2] = 0; kc[2] < d_k[2]; ++kc[2])
                        for (kc[1] = 0; kc[1] < d_k[1]; ++kc[1]) {
                          const size_t b1 = kc[1] * step_by_k[1] + kc[2] * step_by_k[2] +
                                            kc[3] * step_by_k[3] + kc[4] * step_by_k[4] +
                                            kc[5] * step_by_k[5] + kc[6] * step_by_k[6] +
                                            kc[7] * step_by_k[7];
                          for (kc[0] = 0; kc[0] < d_k[0]; ++kc[0]) {
                            double kw = 1.0;
                            if (need_keig) {
                              for (int e = 0; e < d.n_keigs; ++e)
                                kw *= eig_ptr[k_off[d.k_eigs[e].k_idx] + kc[d.k_eigs[e].k_idx]];
                            }
                            loc += kw * src[b1 + kc[0] * step_by_k[0]];
                          }
                        }
            thread_total += loc;
            }
          } else {
            for (int lti = 0; lti < d.opA.n_terms; ++lti) {
              const LinearTermSpec& lt = d.opA.terms[lti];
              if (!guard_active(lt.guard, st.diagonal, st.has_weight)) continue;
              Index psrc_idx[8];
              for (int p = 0; p < d.opA.rank; ++p) psrc_idx[lt.perm[p]] = src_idx[p];
              size_t psrc_ext[8], psrc_stride[8], p_orb[8];
              for (int p = 0; p < d.opA.rank; ++p) {
                psrc_ext[p] = psrc_idx[p].size();
                p_orb[p] = src_idx[p].offset();
              }
              compute_strides(d.opA.rank, psrc_ext, psrc_stride);
              size_t pstep_by_k[8] = {0, 0, 0, 0, 0, 0, 0, 0};
              for (int p = 0; p < d.opA.rank; ++p) pstep_by_k[d.opA_perm_to_k[p]] += psrc_stride[lt.perm[p]];
              const double* src = locate_block_const(
                  st.slots[lt.tensor_slot].get(), st.slot_bases[lt.tensor_slot], d.opA.rank, psrc_idx);
              if (!src) continue;
              size_t kc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
              size_t ovc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
              double loc = 0.0;
              for (kc[7] = 0; kc[7] < d_k[7]; ++kc[7])
                for (kc[6] = 0; kc[6] < d_k[6]; ++kc[6])
                  for (kc[5] = 0; kc[5] < d_k[5]; ++kc[5])
                    for (kc[4] = 0; kc[4] < d_k[4]; ++kc[4])
                      for (kc[3] = 0; kc[3] < d_k[3]; ++kc[3])
                        for (kc[2] = 0; kc[2] < d_k[2]; ++kc[2])
                          for (kc[1] = 0; kc[1] < d_k[1]; ++kc[1]) {
                            const size_t b1 = kc[1] * pstep_by_k[1] + kc[2] * pstep_by_k[2] +
                                              kc[3] * pstep_by_k[3] + kc[4] * pstep_by_k[4] +
                                              kc[5] * pstep_by_k[5] + kc[6] * pstep_by_k[6] +
                                              kc[7] * pstep_by_k[7];
                            for (kc[0] = 0; kc[0] < d_k[0]; ++kc[0]) {
                              for (int p = 0; p < d.opA.rank; ++p) ovc[p] = kc[d.opA_perm_to_k[p]];
                              double w = eval_weight_elem(
                                  lt.weight, st.e0, st.scalar_vals.data(), eig_ptr, p_orb, ovc);
                              if (need_keig) {
                                for (int e = 0; e < d.n_keigs; ++e)
                                  w *= eig_ptr[k_off[d.k_eigs[e].k_idx] + kc[d.k_eigs[e].k_idx]];
                              }
                              loc += w * src[b1 + kc[0] * pstep_by_k[0]];
                            }
                          }
              thread_total += loc;
            }
          }
        }
      });
    }
    sh.ddot_partials[static_cast<size_t>(tid)] = thread_total;
    #pragma omp barrier
  }
  // Unconditional trailing single+barrier prevents next step from mutating sh.ddot_active prematurely.
  #pragma omp single
  {
    if (sh.ddot_active && !pexc.has_exception()) {
      pexc.run([&]() {
        double total = 0.0;
        for (int t = 0; t < nteam; ++t) total += sh.ddot_partials[static_cast<size_t>(t)];
        st.add_rank0_delta(d.target_slot, sh.ddot_alpha * total);
      });
    }
  }
}

inline void run_paired_step_in_team(
    ExecState& st,
    const V2TopologyPlan& plan,
    const int pidx,
    PersistentTeamShared& sh,
    ::bagel::thread_budget::ParallelExceptionSlot& pexc,
    const int tid,
    const int nteam,
    auto_rt::AutoWorkspace& ws) {
  const PairedSpec& ps = st.table.paireds[pidx];
  const CachedPairedTiles& cp = plan.paireds[static_cast<size_t>(pidx)];
  if (cp.skip_out) return;
  if (!cp.use_paired_fast) {
    for (int i = 0; i < ps.fg_count; ++i)
      run_gemm_step_in_team(st, plan, ps.fg_start + i, sh, pexc, tid, nteam, ws);
    if (ps.fl_idx >= 0)
      run_linear_step_in_team(st, plan, ps.fl_idx, pexc);
    return;
  }

  Tensor* dst_t = st.slots[ps.target_slot].get();
  double* dst_base = const_cast<double*>(st.slot_bases[ps.target_slot]);
  const auto& bvec0 = st.pindex[static_cast<size_t>(ps.out_spaces[0])]->range();
  const auto& bvec1 = st.pindex[static_cast<size_t>(ps.out_spaces[1])]->range();
  const auto& bvec2 = st.pindex[static_cast<size_t>(ps.out_spaces[2])]->range();
  const auto& bvec3 = st.pindex[static_cast<size_t>(ps.out_spaces[3])]->range();
  const bool pair_direct = auto_rt::v2_pair_direct_enabled();
  const bool force_ob = !pair_direct;

  auto eval_half_into_buf = [&](const Index* oidx, double* acc_buf) {
    const size_t P = oidx[0].size() * oidx[1].size();
    const size_t Q = oidx[2].size() * oidx[3].size();
    std::fill_n(acc_buf, P * Q, 0.0);
    for (int hi = 0; hi < ps.hg_count; ++hi) {
      const GemmSpec& hg = st.table.gemms[ps.hg_start + hi];
      if (!guard_active(hg.guard, st.diagonal, st.has_weight)) continue;
      execute_gemm_out_tile(st, hg, oidx, cp.half_ktiles[static_cast<size_t>(hi)], acc_buf, ws, force_ob, nullptr);
    }
    if (ps.hl_idx >= 0) {
      run_linear_tile_into_buf(st, st.table.linears[ps.hl_idx], oidx, acc_buf, false);
    }
  };

  #pragma omp for schedule(dynamic, 1)
  for (size_t ji = 0; ji < cp.jobs.size(); ++ji) {
    if (pexc.has_exception()) continue;
    pexc.run([&]() {
      const CachedPairJob& job = cp.jobs[ji];
      const Index oidx_T[8] = {
          bvec0[job.i0], bvec1[job.i1], bvec2[job.i2], bvec3[job.i3],
          Index(), Index(), Index(), Index()};
      const size_t P = oidx_T[0].size() * oidx_T[1].size();
      const size_t Q = oidx_T[2].size() * oidx_T[3].size();
      double* hbuf = auto_rt::AutoWorkspace::ensure(ws.b2, P * Q);
      eval_half_into_buf(oidx_T, hbuf);
      double* dst_T = locate_block_mut(dst_t, dst_base, 4, oidx_T);

      if (job.diag) {
        if (pair_direct) {
          for (size_t q0 = 0; q0 < P; q0 += 32) {
            const size_t q1 = std::min<size_t>(P, q0 + 32);
            for (size_t p0 = 0; p0 < P; p0 += 32) {
              const size_t p1 = std::min<size_t>(P, p0 + 32);
              for (size_t q = q0; q < q1; ++q)
                for (size_t p = p0; p < p1; ++p)
                  dst_T[p + P * q] += hbuf[p + P * q] + hbuf[q + P * p];
            }
          }
        } else {
          for (size_t q = 0; q < P; ++q)
            for (size_t p = 0; p < P; ++p)
              dst_T[p + P * q] += hbuf[p + P * q] + hbuf[q + P * p];
        }
      } else {
        const Index oidx_Tp[8] = {
            bvec2[job.i2], bvec3[job.i3], bvec0[job.i0], bvec1[job.i1],
            Index(), Index(), Index(), Index()};
        double* dst_Tp = locate_block_mut(dst_t, dst_base, 4, oidx_Tp);
        if (pair_direct) {
          const size_t PQ = P * Q;
          for (size_t idx = 0; idx < PQ; ++idx) dst_T[idx] += hbuf[idx];
          for (size_t q0 = 0; q0 < Q; q0 += 32) {
            const size_t q1 = std::min<size_t>(Q, q0 + 32);
            for (size_t p0 = 0; p0 < P; p0 += 32) {
              const size_t p1 = std::min<size_t>(P, p0 + 32);
              for (size_t q = q0; q < q1; ++q)
                for (size_t p = p0; p < p1; ++p)
                  dst_Tp[q + Q * p] += hbuf[p + P * q];
            }
          }
          eval_half_into_buf(oidx_Tp, hbuf);
          for (size_t idx = 0; idx < PQ; ++idx) dst_Tp[idx] += hbuf[idx];
          for (size_t p0 = 0; p0 < P; p0 += 32) {
            const size_t p1 = std::min<size_t>(P, p0 + 32);
            for (size_t q0 = 0; q0 < Q; q0 += 32) {
              const size_t q1 = std::min<size_t>(Q, q0 + 32);
              for (size_t p = p0; p < p1; ++p)
                for (size_t q = q0; q < q1; ++q)
                  dst_T[p + P * q] += hbuf[q + Q * p];
            }
          }
        } else {
          for (size_t q = 0; q < Q; ++q)
            for (size_t p = 0; p < P; ++p) {
              const double v = hbuf[p + P * q];
              dst_T[p + P * q] += v;
              dst_Tp[q + Q * p] += v;
            }
          eval_half_into_buf(oidx_Tp, hbuf);
          for (size_t p = 0; p < P; ++p)
            for (size_t q = 0; q < Q; ++q) {
              const double v = hbuf[q + Q * p];
              dst_Tp[q + Q * p] += v;
              dst_T[p + P * q] += v;
            }
        }
      }
    });
  }
}

inline void execute_step_in_team(
    ExecState& st,
    const V2TopologyPlan& plan,
    const StepRef& sr,
    PersistentTeamShared& sh,
    ::bagel::thread_budget::ParallelExceptionSlot& pexc,
    const int tid,
    const int nteam,
    auto_rt::AutoWorkspace& ws,
    std::vector<size_t>& toff1,
    std::vector<size_t>& toff2,
    std::vector<std::array<Index, 8>>& tmp_ktiles);

inline void run_stream_step_in_team(
    ExecState& st,
    const V2TopologyPlan& plan,
    const int sidx,
    PersistentTeamShared& sh,
    ::bagel::thread_budget::ParallelExceptionSlot& pexc,
    const int tid,
    const int nteam,
    auto_rt::AutoWorkspace& ws,
    std::vector<size_t>& toff1,
    std::vector<size_t>& toff2,
    std::vector<std::array<Index, 8>>& tmp_ktiles) {
  const StreamChainSpec& sc = st.table.streams[sidx];
  const CachedStreamTiles& cs = plan.streams[static_cast<size_t>(sidx)];
  if (!cs.use_stream) {
    for (int fi = 0; fi < sc.fb_count; ++fi) {
      execute_step_in_team(
          st, plan, st.table.fallback_steps[sc.fb_start + fi],
          sh, pexc, tid, nteam, ws, toff1, toff2, tmp_ktiles);
    }
    return;
  }

  #pragma omp single
  {
    sh.stream_active = false;
    sh.stream_lazy_slots.clear();
    if (!pexc.has_exception()) {
      pexc.run([&]() {
        auto resolve_ov_lazy = [&](const OperandViewDesc& ov) {
          if (!ov.is_linear_comb && ov.direct_slot >= 0) {
            const int sl = ov.direct_slot;
            if (st.lazy_large_gamma[sl] && !st.slots[sl]) {
              const int gid = parse_gamma_id(st.table.tensor_names[sl]);
              st.slots[sl] = st.resolve_gamma(gid);
              st.refresh_slot_base(sl);
              sh.stream_lazy_slots.push_back(sl);
            } else if (!st.slot_bases[sl] && st.slots[sl]) {
              st.refresh_slot_base(sl);
            }
          } else if (ov.is_linear_comb) {
            for (int i = 0; i < ov.n_terms; ++i) {
              const int sl = ov.terms[i].tensor_slot;
              if (st.lazy_large_gamma[sl] && !st.slots[sl]) {
                const int gid = parse_gamma_id(st.table.tensor_names[sl]);
                st.slots[sl] = st.resolve_gamma(gid);
                st.refresh_slot_base(sl);
                sh.stream_lazy_slots.push_back(sl);
              } else if (!st.slot_bases[sl] && st.slots[sl]) {
                st.refresh_slot_base(sl);
              }
            }
          }
        };
        for (int pi = 0; pi < sc.prod_count; ++pi) {
          const StreamProdSpec& pr = st.table.stream_prods[sc.prod_start + pi];
          if (pr.kind == 0) {
            const GemmSpec& g = st.table.gemms[pr.op_idx];
            if (!guard_active(g.guard, st.diagonal, st.has_weight)) continue;
            resolve_ov_lazy(g.opA);
            resolve_ov_lazy(g.opB);
          } else {
            const LinearSpec& ls = st.table.linears[pr.op_idx];
            for (int i = 0; i < ls.n_terms; ++i) {
              const int sl = ls.terms[i].tensor_slot;
              if (!st.slot_bases[sl] && st.slots[sl]) st.refresh_slot_base(sl);
            }
          }
        }
        for (int si = 0; si < sc.sink_count; ++si) {
          const StreamSinkSpec& sk = st.table.stream_sinks[sc.sink_start + si];
          if (sk.target_slot >= 0 && !st.slot_bases[sk.target_slot] && st.slots[sk.target_slot])
            st.refresh_slot_base(sk.target_slot);
          if (sk.kind == 0) {
            const GemmSpec& g = st.table.gemms[sk.op_idx];
            if (!guard_active(g.guard, st.diagonal, st.has_weight)) continue;
            resolve_ov_lazy(g.opA);
            resolve_ov_lazy(g.opB);
          }
        }
        sh.stream_priv_bufs.resize(static_cast<size_t>(sc.n_priv_groups));
        for (int pg = 0; pg < sc.n_priv_groups; ++pg) {
          const size_t need = static_cast<size_t>(nteam) * cs.pmetas[static_cast<size_t>(pg)].total_elems;
          sh.stream_priv_bufs[static_cast<size_t>(pg)].assign(need, 0.0);
        }
        sh.stream_active = true;
      });
    }
  }
  if (sh.stream_active) {
    const IndexRange* ns_rng[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    for (int d = 0; d < cs.n_nonstream; ++d) ns_rng[d] = st.pindex[cs.ns_spaces[d]].get();

    auto eval_slab = [&](const Index* fixed_stream_idx,
                         std::vector<double>& slab_vec,
                         std::vector<size_t>& tile_offsets) -> SlabOverride {
      const size_t n_ns = cs.nonstream_tiles.size();
      tile_offsets.resize(n_ns);
      size_t cursor = 0;
      size_t stream_el = 1;
      for (int s = 0; s < cs.n_stream; ++s) stream_el *= fixed_stream_idx[s].size();
      for (size_t nt = 0; nt < n_ns; ++nt) {
        tile_offsets[nt] = cursor;
        size_t ns_el = 1;
        for (int d = 0; d < cs.n_nonstream; ++d) ns_el *= cs.nonstream_tiles[nt][d].size();
        cursor += stream_el * ns_el;
      }
      double* sptr = auto_rt::AutoWorkspace::ensure(slab_vec, cursor);
      std::fill_n(sptr, cursor, 0.0);
      for (size_t nt = 0; nt < n_ns; ++nt) {
        Index full_T[8];
        for (int s = 0; s < cs.n_stream; ++s) full_T[cs.stream_axes[s]] = fixed_stream_idx[s];
        for (int d = 0; d < cs.n_nonstream; ++d) full_T[cs.nonstream_axes[d]] = cs.nonstream_tiles[nt][d];
        double* dst = sptr + tile_offsets[nt];
        for (int pi = 0; pi < sc.prod_count; ++pi) {
          const StreamProdSpec& pr = st.table.stream_prods[sc.prod_start + pi];
          if (pr.kind == 0) {
            const GemmSpec& pg = st.table.gemms[pr.op_idx];
            if (!guard_active(pg.guard, st.diagonal, st.has_weight)) continue;
            execute_gemm_out_tile(st, pg, full_T, cs.prod_ktiles[static_cast<size_t>(pi)], dst, ws, false, nullptr, nullptr);
          } else {
            const LinearSpec& pls = st.table.linears[pr.op_idx];
            run_linear_tile_into_buf(st, pls, full_T, dst, false, nullptr);
          }
        }
      }
      SlabOverride ov;
      ov.temp_slot = sc.temp_slot;
      ov.rank = sc.temp_rank;
      ov.n_nonstream = cs.n_nonstream;
      for (int d = 0; d < cs.n_nonstream; ++d) {
        ov.nonstream_axes[d] = cs.nonstream_axes[d];
        ov.ns_nblk[d] = cs.ns_nblk[d];
        ov.ns_rng[d] = ns_rng[d];
      }
      ov.tile_offsets = tile_offsets.data();
      ov.data = sptr;
      return ov;
    };

    auto eval_sink = [&](int ski, const Index* fixed_stream_idx, const SlabOverride& ov) {
      const StreamSinkSpec& sk = st.table.stream_sinks[sc.sink_start + ski];
      double* priv_base = sk.use_private
          ? (sh.stream_priv_bufs[static_cast<size_t>(sk.private_group)].data() +
             static_cast<size_t>(tid) * cs.pmetas[static_cast<size_t>(sk.private_group)].total_elems)
          : nullptr;
      Tensor* tgt_t = sk.use_private ? nullptr : st.slots[sk.target_slot].get();
      double* tgt_base = sk.use_private ? nullptr : const_cast<double*>(st.slot_bases[sk.target_slot]);
      auto get_dst = [&](int rank, const Index* out_idx) -> double* {
        if (sk.use_private) return priv_base + cs.pmetas[static_cast<size_t>(sk.private_group)].offset_of(out_idx);
        return locate_block_mut(tgt_t, tgt_base, rank, out_idx);
      };
      if (sk.kind == 0) {
        const GemmSpec& g = st.table.gemms[sk.op_idx];
        if (!guard_active(g.guard, st.diagonal, st.has_weight)) return;
        if (!operand_view_has_active_term(g.opA, st.diagonal, st.has_weight) ||
            !operand_view_has_active_term(g.opB, st.diagonal, st.has_weight)) return;
        if (!weight_has_eig(g.outer_weight) &&
            eval_weight_scalar(g.outer_weight, st.e0, st.scalar_vals.data()) == 0.0) return;

        const int* opT_axes = sk.temp_is_opA ? g.opA_axes : g.opB_axes;
        bool out_pinned[8] = {false, false, false, false, false, false, false, false};
        Index out_pin_val[8];
        bool k_pinned[8] = {false, false, false, false, false, false, false, false};
        Index k_pin_val[8];
        for (int s = 0; s < cs.n_stream; ++s) {
          const int tag = opT_axes[cs.stream_axes[s]];
          if (tag >= 0) {
            if (out_pinned[tag] && out_pin_val[tag].key() != fixed_stream_idx[s].key()) return;
            out_pinned[tag] = true;
            out_pin_val[tag] = fixed_stream_idx[s];
          } else if (tag < 0) {
            const int ko = -1 - tag;
            if (k_pinned[ko] && k_pin_val[ko].key() != fixed_stream_idx[s].key()) return;
            k_pinned[ko] = true;
            k_pin_val[ko] = fixed_stream_idx[s];
          }
        }
        tmp_ktiles.clear();
        if (g.k_rank == 0) {
          tmp_ktiles.push_back(std::array<Index, 8>{});
        } else {
          std::array<Index, 8> cur_k{};
          std::function<void(int)> dfs_k = [&](int ki) {
            if (ki == g.k_rank) { tmp_ktiles.push_back(cur_k); return; }
            const int k_orig = g.k_order[ki];
            if (k_pinned[k_orig]) {
              cur_k[ki] = k_pin_val[k_orig];
              dfs_k(ki + 1);
            } else {
              for (const auto& idx : *st.pindex[g.k_spaces[ki]]) {
                cur_k[ki] = idx;
                dfs_k(ki + 1);
              }
            }
          };
          dfs_k(0);
        }
        std::array<Index, 8> cur_o{};
        std::function<void(int)> dfs_o = [&](int d) {
          if (d == g.out_rank) {
            double* dst_block = get_dst(g.out_rank, cur_o.data());
            execute_gemm_out_tile(st, g, cur_o.data(), tmp_ktiles, dst_block, ws, false, nullptr, &ov);
            return;
          }
          if (out_pinned[d]) {
            cur_o[d] = out_pin_val[d];
            dfs_o(d + 1);
          } else {
            for (const auto& idx : *st.pindex[g.out_spaces[d]]) {
              cur_o[d] = idx;
              dfs_o(d + 1);
            }
          }
        };
        dfs_o(0);
      } else {
        const LinearSpec& ls = st.table.linears[sk.op_idx];
        const LinearTermSpec& lt = ls.terms[0];
        if (!guard_active(lt.guard, st.diagonal, st.has_weight)) return;
        if (!weight_has_eig(lt.weight) &&
            eval_weight_scalar(lt.weight, st.e0, st.scalar_vals.data()) == 0.0) return;

        bool out_pinned[8] = {false, false, false, false, false, false, false, false};
        Index out_pin_val[8];
        for (int ax = 0; ax < ls.out_rank; ++ax) {
          for (int s = 0; s < cs.n_stream; ++s) {
            if (lt.perm[ax] == cs.stream_axes[s]) {
              out_pinned[ax] = true;
              out_pin_val[ax] = fixed_stream_idx[s];
              break;
            }
          }
        }
        std::array<Index, 8> cur_o{};
        std::function<void(int)> dfs_o = [&](int d) {
          if (d == ls.out_rank) {
            double* dst_block = get_dst(ls.out_rank, cur_o.data());
            run_linear_tile_into_buf(st, ls, cur_o.data(), dst_block, false, &ov);
            return;
          }
          if (out_pinned[d]) {
            cur_o[d] = out_pin_val[d];
            dfs_o(d + 1);
          } else {
            for (const auto& idx : *st.pindex[ls.out_spaces[d]]) {
              cur_o[d] = idx;
              dfs_o(d + 1);
            }
          }
        };
        dfs_o(0);
      }
    };

    #pragma omp for schedule(dynamic, 1)
    for (size_t ji = 0; ji < cs.jobs.size(); ++ji) {
      if (pexc.has_exception()) continue;
      pexc.run([&]() {
        const CachedStreamOuterJob& jb = cs.jobs[ji];
        if (jb.is_swap) {
          Index fixed1[8];
          for (int i = 0; i < sc.n_outer; ++i) fixed1[i] = jb.tup1[i];
          SlabOverride ov1 = eval_slab(fixed1, ws.stream_slab, toff1);
          if (jb.same_uv) {
            for (int ski = 0; ski < sc.sink_count; ++ski) eval_sink(ski, fixed1, ov1);
          } else {
            Index fixed2[8];
            for (int i = 0; i < sc.n_outer; ++i) fixed2[i] = jb.tup2[i];
            SlabOverride ov2 = eval_slab(fixed2, ws.stream_slab2, toff2);
            for (int ski = 0; ski < sc.sink_count; ++ski) {
              eval_sink(ski, fixed1, ov1);
              eval_sink(ski, fixed2, ov2);
            }
          }
        } else {
          for (size_t ii = 0; ii < cs.inner_tuples.size(); ++ii) {
            Index fixed1[8];
            for (int i = 0; i < sc.n_outer; ++i) fixed1[i] = jb.tup1[i];
            for (int i = 0; i < sc.n_inner; ++i) fixed1[sc.n_outer + i] = cs.inner_tuples[ii][i];
            SlabOverride ov1 = eval_slab(fixed1, ws.stream_slab, toff1);
            for (int ski = 0; ski < sc.sink_count; ++ski) eval_sink(ski, fixed1, ov1);
          }
        }
      });
    }
  }

  // Unconditional trailing single+barrier prevents next step from mutating sh.stream_active prematurely.
  #pragma omp single
  {
    if (sh.stream_active && !pexc.has_exception()) {
      pexc.run([&]() {
        for (int pg = 0; pg < sc.n_priv_groups; ++pg) {
          const CachedPrivGroupMeta& pm = cs.pmetas[static_cast<size_t>(pg)];
          Tensor* tgt_t = st.slots[pm.slot].get();
          double* tgt_base = const_cast<double*>(st.slot_bases[pm.slot]);
          const double* pdata = sh.stream_priv_bufs[static_cast<size_t>(pg)].data();
          for (int t = 0; t < nteam; ++t) {
            const double* tbuf = pdata + static_cast<size_t>(t) * pm.total_elems;
            for (size_t bi = 0; bi < pm.tiles.size(); ++bi) {
              double* dst_block = locate_block_mut(tgt_t, tgt_base, pm.rank, pm.tiles[bi].data());
              const double* src_block = tbuf + pm.offsets[bi];
              size_t blk_el = 1;
              for (int d = 0; d < pm.rank; ++d) blk_el *= pm.tiles[bi][d].size();
              for (size_t e = 0; e < blk_el; ++e) dst_block[e] += src_block[e];
            }
          }
        }
      });
    }
    for (int sl : sh.stream_lazy_slots) {
      st.slots[sl].reset();
      st.slot_bases[sl] = nullptr;
    }
    sh.stream_lazy_slots.clear();
  }
}

inline void execute_step_in_team(
    ExecState& st,
    const V2TopologyPlan& plan,
    const StepRef& sr,
    PersistentTeamShared& sh,
    ::bagel::thread_budget::ParallelExceptionSlot& pexc,
    const int tid,
    const int nteam,
    auto_rt::AutoWorkspace& ws,
    std::vector<size_t>& toff1,
    std::vector<size_t>& toff2,
    std::vector<std::array<Index, 8>>& tmp_ktiles) {
  switch (sr.kind) {
    case 0: {
      #pragma omp single
      {
        if (!pexc.has_exception()) {
          pexc.run([&]() {
            const int slot = sr.sub_idx;
            const int tidx = slot - st.table.first_temp;
            const TempSpec& ts = st.table.temps[tidx];
            std::vector<IndexRange> rngs;
            rngs.reserve(static_cast<size_t>(ts.rank));
            for (int d = 0; d < ts.rank; ++d) rngs.push_back(*st.pindex[static_cast<size_t>(ts.spaces[d])]);
            st.slots[slot] = std::make_shared<Tensor>(rngs);
            st.slots[slot]->allocate();
            if (!auto_rt::v2_single_zero_enabled()) st.slots[slot]->zero();
            st.refresh_slot_base(slot);
          });
        }
      }
      break;
    }
    case 1: {
      #pragma omp single
      {
        st.slots[sr.sub_idx].reset();
        st.slot_bases[sr.sub_idx] = nullptr;
      }
      break;
    }
    case 2:
      run_gemm_step_in_team(st, plan, sr.sub_idx, sh, pexc, tid, nteam, ws);
      break;
    case 3:
      run_linear_step_in_team(st, plan, sr.sub_idx, pexc);
      break;
    case 4:
      run_ddot_step_in_team(st, plan, sr.sub_idx, sh, pexc, tid, nteam, ws);
      break;
    case 5:
      run_paired_step_in_team(st, plan, sr.sub_idx, sh, pexc, tid, nteam, ws);
      break;
    case 6: {  // OpaqueExec (inactive guarded opaques are no-ops; active opaques also handled safely)
      const OpaqueSpec& op = st.table.opaques[sr.sub_idx];
      if (guard_active(op.guard, st.diagonal, st.has_weight)) {
        #pragma omp single
        {
          if (!pexc.has_exception()) {
            pexc.run([&]() {
              if (!st.opaque_cb)
                throw std::runtime_error(std::string("Missing opaque callback for ") + op.instance_id);
              std::shared_ptr<Tensor> out_t = (op.out_slot >= 0) ? st.slots[op.out_slot] : nullptr;
              std::vector<std::shared_ptr<Tensor>> in_ts;
              in_ts.reserve(static_cast<size_t>(op.n_inputs));
              for (int k = 0; k < op.n_inputs; ++k) in_ts.push_back(st.slots[op.input_slots[k]]);
              auto ot = st.opaque_cb(op, out_t, in_ts);
              if (ot) ot->compute();
            });
          }
        }
      }
      break;
    }
    case 7:
      run_stream_step_in_team(st, plan, sr.sub_idx, sh, pexc, tid, nteam, ws, toff1, toff2, tmp_ktiles);
      break;
    default:
      #pragma omp single
      {
        pexc.run([&]() { throw std::runtime_error("Unknown v2 StepRef kind in persistent team"); });
      }
      break;
  }
}

inline void execute_plan_persistent_omp(ExecState& st, const V2TopologyPlan& plan, const int wth) {
  const int nth = std::max<int>(1, wth);
  ::bagel::thread_budget::ParallelExceptionSlot pexc;
  PersistentTeamShared sh;
  sh.ddot_partials.assign(static_cast<size_t>(nth), 0.0);

  #pragma omp parallel num_threads(nth) proc_bind(close) if(nth > 1)
  {
    ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(1);
    const int tid = (nth > 1) ? omp_get_thread_num() : 0;
    const int nteam = (nth > 1) ? omp_get_num_threads() : 1;
    auto_rt::AutoWorkspace& ws = st.thread_ws();
    std::vector<size_t> toff1, toff2;
    std::vector<std::array<Index, 8>> tmp_ktiles;

    for (int si = 0; si < st.table.num_steps; ++si) {
      if (plan.use_schur_filter && !plan.schur_step_live[static_cast<size_t>(si)]) continue;
      execute_step_in_team(
          st, plan, st.table.steps[si], sh, pexc, tid, nteam, ws, toff1, toff2, tmp_ktiles);
    }
  }
  pexc.rethrow_if_any();
}
#endif

class V2QueueTask final : public Task {
  PlanTable table_;
  bool reset_;
  bool diagonal_;
  double e0_;
  std::shared_ptr<const std::vector<double>> eig_;
  std::array<std::shared_ptr<const IndexRange>, 3> pindex_;
  std::vector<std::shared_ptr<Tensor>> init_slots_;
  std::function<std::shared_ptr<Tensor>(int)> resolve_gamma_;
  void* gamma_cache_;
  bool pair_k40_;
  bool has_weight_;
  OpaqueCallback opaque_cb_;
  std::shared_ptr<const V2SlotMeta> slot_meta_;

  void compute_() override {
    ExecState st(table_);
    st.reset = reset_;
    st.diagonal = diagonal_;
    st.has_weight = has_weight_;
    st.e0 = e0_;
    st.eig = eig_;
    st.pindex = pindex_;
    st.slots = init_slots_;
    st.resolve_gamma = resolve_gamma_;
    st.gamma_cache = gamma_cache_;
    st.pair_k40 = pair_k40_;
    st.opaque_cb = opaque_cb_;
    st.lazy_large_gamma = slot_meta_->lazy_large_gamma;
    st.used_any = slot_meta_->used_any;

#ifdef SMITH_V2_MOCK_TENSOR
#ifdef _OPENMP
    st.mock_ws.resize(static_cast<size_t>(omp_get_max_threads()));
#else
    st.mock_ws.resize(1);
#endif
    if (auto_rt::mock_bool_env_or("SMITH_MOCK_DIRTY_SCRATCH", false)) {
      for (auto& w : st.mock_ws) {
        w.b0.assign(4096, 1.2345e6);
        w.b1.assign(4096, -2.3456e6);
        w.b2.assign(4096, 3.4567e6);
        w.obuf.assign(4096, -4.5678e6);
        w.k_obuf.assign(4096, 5.6789e6);
        w.stream_slab.assign(8192, -6.7891e6);
        w.stream_slab2.assign(8192, 7.8912e6);
      }
    }
#endif

    // Initialize & allocate outputs; zero when reset == true
    for (int i = 0; i < table_.num_outputs; ++i) {
      if (!st.slots[i]) {
        throw std::runtime_error(std::string("Missing output tensor slot: ") + table_.tensor_names[i]);
      }
      if (!st.slots[i]->allocated()) st.slots[i]->allocate();
      if (reset_) st.slots[i]->zero();
      st.refresh_slot_base(i);
    }

    const bool do_prof = auto_rt::v2_profile_enabled();
#ifdef SMITH_V2_MOCK_TENSOR
    const bool do_trace = false;
    const bool use_plan_cache = false;
    const bool use_persistent_omp = false;
    const int wth = 1;
#else
    const auto& v2_cfg = ::bagel::smith_opt::active_config();
    const bool do_trace = v2_cfg.v2_trace;
    const bool use_plan_cache = v2_cfg.v2_plan_cache && v2_cfg.v2_stream_allow.empty();
    const int wth = ::bagel::thread_budget::worker_threads();
    const bool use_persistent_omp =
        use_plan_cache && (v2_cfg.v2_persistent_omp || wth <= 1) && !do_prof && !do_trace;
#endif

    std::shared_ptr<const V2TopologyPlan> cached_plan;
    std::vector<uint8_t> local_step_live;
    std::vector<uint8_t> local_ext_needed;
    bool use_schur_filter = false;
    const std::vector<uint8_t>* step_live_ptr = nullptr;
    const std::vector<uint8_t>* ext_needed_ptr = nullptr;
    if (use_plan_cache) {
      cached_plan = V2TopologyPlanCache::instance().get_or_build(
          table_, st.pindex, st.diagonal, st.has_weight, st.pair_k40);
      use_schur_filter = cached_plan->use_schur_filter;
      step_live_ptr = &cached_plan->schur_step_live;
      ext_needed_ptr = &cached_plan->schur_ext_needed;
    } else {
      use_schur_filter = build_schur_active_plan(
          table_, st.diagonal, st.has_weight, st.pair_k40, local_step_live, local_ext_needed);
      step_live_ptr = &local_step_live;
      ext_needed_ptr = &local_ext_needed;
    }

    // Eagerly resolve active non-lazy external slots & refresh bases
    for (int i = table_.first_ext; i < table_.first_ext + table_.num_ext; ++i) {
      if (!st.used_any[i]) continue;
      if (use_schur_filter && !(*ext_needed_ptr)[static_cast<size_t>(i)]) continue;
      if (!st.slots[i] && !st.lazy_large_gamma[i]) {
        const int gid = parse_gamma_id(table_.tensor_names[i]);
        if (gid >= 0 && st.resolve_gamma) {
          st.slots[i] = st.resolve_gamma(gid);
        }
      }
      if (!st.lazy_large_gamma[i]) {
        if (!st.slots[i]) {
          throw std::runtime_error(std::string("Missing external tensor slot: ") + table_.tensor_names[i]);
        }
        st.refresh_slot_base(i);
      }
    }

#if defined(_OPENMP) && !defined(SMITH_V2_MOCK_TENSOR)
    if (use_persistent_omp && cached_plan && !cached_plan->has_active_opaque) {
      execute_plan_persistent_omp(st, *cached_plan, wth);
      return;
    }
#endif

    if (do_trace) {
      std::cerr << "[V2_TRACE] enter " << table_.queue_name
                << " steps=" << table_.num_steps
                << " diag=" << st.diagonal << " reset=" << st.reset
                << " eig=" << (st.eig ? static_cast<int>(st.eig->size()) : -1) << std::endl;
    }

    for (int si = 0; si < table_.num_steps; ++si) {
      if (use_schur_filter && !(*step_live_ptr)[static_cast<size_t>(si)]) continue;
      const StepRef& sr = table_.steps[si];
      if (do_trace) {
        std::cerr << "[V2_TRACE] step " << si << " kind=" << sr.kind << " sub=" << sr.sub_idx
                  << " label=" << (sr.label ? sr.label : "") << std::endl;
      }
      std::chrono::steady_clock::time_point t0;
      if (do_prof) t0 = std::chrono::steady_clock::now();

      execute_step_ref(st, sr);

      if (do_prof) {
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        auto_rt::record_v2_profile(table_.queue_name, sr.label, ms, sr.predicted_ms);
      }
    }
  }

 public:
  V2QueueTask(PlanTable table,
              bool reset,
              bool diagonal,
              double e0,
              std::shared_ptr<const std::vector<double>> eig,
              std::array<std::shared_ptr<const IndexRange>, 3> pindex,
              std::vector<std::shared_ptr<Tensor>> init_slots,
              std::function<std::shared_ptr<Tensor>(int)> resolve_gamma,
              void* gamma_cache,
              bool pair_k40,
              bool has_weight,
              OpaqueCallback opaque_cb,
              std::shared_ptr<const V2SlotMeta> slot_meta)
      : table_(table),
        reset_(reset),
        diagonal_(diagonal),
        e0_(e0),
        eig_(std::move(eig)),
        pindex_(std::move(pindex)),
        init_slots_(std::move(init_slots)),
        resolve_gamma_(std::move(resolve_gamma)),
        gamma_cache_(gamma_cache),
        pair_k40_(pair_k40),
        has_weight_(has_weight),
        opaque_cb_(std::move(opaque_cb)),
        slot_meta_(std::move(slot_meta)) {}
};

template <class TensorMapT, class GammaFnT>
inline std::shared_ptr<Queue> build_v2_queue(
    const PlanTable& table,
    const bool reset,
    const bool diagonal,
    const double e0,
    const std::shared_ptr<const std::vector<double>>& eig,
    const std::array<std::shared_ptr<const IndexRange>, 3>& pindex,
    const TensorMapT& tensors,
    GammaFnT&& resolve_gamma,
    void* gamma_cache,
    bool pair_k40,
    bool has_weight = false,
    const OpaqueCallback& opaque_cb = OpaqueCallback()) {
  std::vector<std::shared_ptr<Tensor>> slots(static_cast<size_t>(table.num_slots));
  auto slot_meta = V2SlotMetaCache::instance().get_or_build(table, diagonal, has_weight, pair_k40);

  for (int i = 0; i < table.first_temp; ++i) {
    auto it = tensors.find(table.tensor_names[i]);
    if (it != tensors.end()) slots[i] = it->second;
  }

  auto q = std::make_shared<Queue>();
  std::function<std::shared_ptr<Tensor>(int)> res_fn = std::forward<GammaFnT>(resolve_gamma);
  auto task = std::make_shared<V2QueueTask>(
      table, reset, diagonal, e0, eig, pindex,
      std::move(slots), std::move(res_fn), gamma_cache,
      pair_k40, has_weight, opaque_cb,
      std::move(slot_meta));
  q->add_task(task);
  return q;
}

}  // namespace v2_rt
}  // namespace SMITH
}  // namespace bagel

#endif  // BAGEL_SMITH_CASPT2_SMITH_V2_RUNTIME_H
