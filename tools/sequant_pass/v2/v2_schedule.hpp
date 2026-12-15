#pragma once
// Physical schedule IR for the v2 DAG compiler.

#include "v2_ir.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace smith_v2 {

enum class TargetKind : uint8_t { OutputSector = 0, TempTensor = 1, ScalarTemp = 2 };

struct LinearSourceTerm {
  std::string tensor_name;          // Input tensor name ("t2", "l2", "v2", etc.) or temp
  std::vector<uint8_t> perm;        // Target[i] reads source[perm[i]]
  Weight weight;                    // Scalar / e0 / eig / ScalarRef multiplier
  Guard guard = Guard::Always;
};

// Describes an operand tensor (either single tensor slice or unmaterialized LinearCombView)
struct OperandViewSpec {
  bool is_linear_comb = false;      // True => evaluate LinearCombView on-the-fly during pack/direct read
  std::string direct_tensor;        // Used when !is_linear_comb
  std::vector<Space> spaces;
  std::vector<LinearSourceTerm> terms;  // Non-empty when is_linear_comb
};

struct GemmSchedule {
  Guard guard = Guard::Always;
  OperandViewSpec opA;
  OperandViewSpec opB;
  std::vector<int8_t> opA_axes;     // Axis tags matching opA.spaces (>=0 out_axis, <0 -1-k_idx)
  std::vector<int8_t> opB_axes;     // Axis tags matching opB.spaces
  std::vector<Space> out_spaces;    // Target output spaces [0..R-1]
  std::vector<Space> k_spaces;      // Contracted K spaces in loop order [0..K-1]
  std::vector<KDiagEig> k_eigs;     // Diagonal eig weights along K axes

  // Optimized BLAS layout choice:
  bool transA = false;              // false => "N" (M x K), true => "T" (K x M)
  bool transB = false;              // false => "N" (K x N), true => "T" (N x K)
  std::vector<uint8_t> m_axes;      // Output axis indices forming rows (size M)
  std::vector<uint8_t> n_axes;      // Output axis indices forming cols (size N)
  std::vector<uint8_t> k_order;     // Permutation of 0..K-1 defining K order in A/B pack
  bool a_is_identity = false;       // Can read directly via locate() without pack if !opA.is_linear_comb
  bool b_is_identity = false;       // Can read directly via locate() without pack if !opB.is_linear_comb
  bool c_direct = false;            // true iff m_axes + n_axes == [0, 1, ..., R-1] and weight allows direct write
  std::vector<uint8_t> c_unpack_perm; // c_out[i] reads dgemm_c[c_unpack_perm[i]] when !c_direct

  Weight outer_weight;              // Multiplies entire contraction result (constant, e0, free eig, scalar)
  Gamma6Info gamma6;                // Preserved Gamma6 metadata if is_gamma6
  double predicted_ms = 0.0;
};

struct PairedSectorSchedule {
  std::vector<Space> out_spaces;
  std::vector<uint8_t> pair_perm;   // {2, 3, 0, 1}
  std::vector<GemmSchedule> half_gemms;
  std::vector<LinearSourceTerm> half_linear;  // If any half linear terms exist
  std::vector<GemmSchedule> full_gemms;       // Fallback when BAGEL_V2_PAIR_K40=0
  std::vector<LinearSourceTerm> full_linear;
  double predicted_ms = 0.0;
};

struct LinearLoopSchedule {
  std::vector<Space> out_spaces;
  std::vector<LinearSourceTerm> terms;
  double predicted_ms = 0.0;
};

struct ScalarDdotSchedule {
  Guard guard = Guard::Always;
  bool is_unary_trace = false;      // Reserved if fallback unary diagonal trace occurs
  OperandViewSpec opA;
  OperandViewSpec opB;
  std::vector<uint8_t> opA_perm_to_k; // k_axis[k] = opA_axis[opA_perm_to_k[k]]
  std::vector<uint8_t> opB_perm_to_k; // k_axis[k] = opB_axis[opB_perm_to_k[k]]
  std::vector<Space> k_spaces;
  std::vector<KDiagEig> k_eigs;     // Populated when Fock trace folded into ScalarWeightedDdot
  Weight outer_weight;
  double predicted_ms = 0.0;
};

struct OpaqueExecStep {
  std::string op_kind;              // "contract_density" | "subtask_merged"
  std::string instance_id;
  int orig_tid = -1;
  Guard guard = Guard::Always;
  std::vector<std::string> inputs;
  std::vector<std::string> bound_outputs;
  std::vector<std::string> written_outputs;
  std::vector<int> written_slots;
  std::string out_target;           // For contract_density producing an intermediate
};

enum class StreamOwnership : uint8_t {
  Ordered = 0,
  SwapOrbit = 1,
  PrivateReduction = 2,
  RowOwner = 3
};

enum class SinkKind : uint8_t {
  Gemm = 0,
  Linear = 1
};

struct StreamProducer {
  SinkKind kind = SinkKind::Gemm;
  GemmSchedule gemm;
  LinearLoopSchedule linear;
};

struct StreamSink {
  SinkKind kind = SinkKind::Gemm;
  std::string target_name;
  TargetKind target_kind = TargetKind::OutputSector;
  std::vector<Space> target_spaces;
  bool temp_is_opA = true;      // Used when kind == Gemm
  bool use_private = false;     // True => thread-private reduction buffer for this sink's target sector
  int private_group = -1;       // Deduplicates multiple sinks writing same (target_name, target_spaces)
  GemmSchedule gemm;            // Used when kind == Gemm
  LinearSourceTerm linear_term; // Used when kind == Linear
};

struct ScheduledStep {
  enum class Kind : uint8_t {
    AllocTemp = 0,
    FreeTemp = 1,
    Gemm = 2,
    LinearLoop = 3,
    ScalarDdot = 4,
    PairedSector = 5,
    OpaqueExec = 6,
    StreamingChain = 7
  };

  uint32_t step_id = 0;
  Kind kind = Kind::Gemm;
  std::string label;
  std::string target_name;
  TargetKind target_kind = TargetKind::OutputSector;
  std::vector<Space> target_spaces;
  bool is_hoisted_sector = false;   // Multiple GEMMs fused under single output-tile loop (optional grouping)

  GemmSchedule gemm;
  LinearLoopSchedule linear;
  ScalarDdotSchedule ddot;
  PairedSectorSchedule paired;
  OpaqueExecStep opaque;
  std::vector<StreamProducer> stream_producers;
  std::vector<StreamSink> stream_sinks;
  std::vector<ScheduledStep> stream_fallback_steps;
  std::string stream_temp_name;
  std::vector<Space> stream_temp_spaces;
  size_t stream_temp_bytes = 0;
  StreamOwnership stream_ownership = StreamOwnership::Ordered;
  std::vector<uint8_t> stream_outer_axes;
  std::vector<uint8_t> stream_inner_axes;
  double stream_unfused_ms = 0.0;
  size_t temp_bytes = 0;
  double predicted_ms = 0.0;
};

struct TempBufferDecl {
  std::string name;
  std::vector<Space> spaces;
  size_t est_bytes = 0;
};

struct QueuePlan {
  std::string queue_name;
  std::string class_prefix;
  bool diag_fock_mode = true;
  int reset_tid = -1;
  std::vector<std::string> outputs;
  std::vector<TempBufferDecl> temps;
  std::vector<ScheduledStep> steps;
  size_t peak_live_bytes = 0;
  size_t total_allocated_bytes = 0;
  double total_predicted_ms = 0.0;
  bool any_pair_exchange_proved = false;
  std::vector<std::string> pair_proved_sectors;
};

}  // namespace smith_v2
