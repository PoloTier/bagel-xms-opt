# Source this file before running BAGEL:
#   source scripts/bagel_xms_opt_env.sh
# Optionally override BAGEL_XMS_OPT_PREFIX before sourcing.

_XMS_OPT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export BAGEL_XMS_OPT_PREFIX="${BAGEL_XMS_OPT_PREFIX:-$_XMS_OPT_ROOT/install}"
export PATH="$BAGEL_XMS_OPT_PREFIX/bin:${PATH:-}"
export LD_LIBRARY_PATH="$BAGEL_XMS_OPT_PREFIX/lib:${LD_LIBRARY_PATH:-}"

if [[ -f "$BAGEL_XMS_OPT_PREFIX/lib/librma_scratch_pool.so" ]]; then
  case ":${LD_PRELOAD:-}:" in
    *":$BAGEL_XMS_OPT_PREFIX/lib/librma_scratch_pool.so:"*) ;;
    "::") export LD_PRELOAD="$BAGEL_XMS_OPT_PREFIX/lib/librma_scratch_pool.so" ;;
    *)    export LD_PRELOAD="$BAGEL_XMS_OPT_PREFIX/lib/librma_scratch_pool.so:${LD_PRELOAD}" ;;
  esac
fi

# Threading / affinity
export OMP_DYNAMIC=FALSE
export MKL_DYNAMIC=FALSE
export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"
export OMP_PLACES="${OMP_PLACES:-cores}"
export OMP_MAX_ACTIVE_LEVELS=1
export OMP_STACKSIZE="${OMP_STACKSIZE:-1G}"

# Phase 2 V2 auto-codegen kernels + lazy denominators + solver fusion
export BAGEL_AUTO_CODEGEN=2
export BAGEL_V2_PHASE2=1
export BAGEL_PT2_PHASE2=1
export BAGEL_V2_PAIR_K40=1
export BAGEL_PT2_DENOM=lazy
export BAGEL_SOLVER_MEM_OPT=1
export BAGEL_SHARE_SOLVER_DENOM=1

# Phase 1 runtime, Z-CASSCF caching, and RMA scratch pooling
export BAGEL_RMA_SCRATCH_DIR="${BAGEL_RMA_SCRATCH_DIR:-${TMPDIR:-/dev/shm}}"
export BAGEL_RMA_SCRATCH_MIN_BYTES="${BAGEL_RMA_SCRATCH_MIN_BYTES:-8388608}"
export BAGEL_RMA_SCRATCH_POOL=1
export BAGEL_RMA_SCRATCH_POOL_MAX_MB="${BAGEL_RMA_SCRATCH_POOL_MAX_MB:-2048}"
export BAGEL_CASPT2_DIRECT_RDM4=1
export BAGEL_RDM4_MEMORY_POLICY=auto
export BAGEL_RDM_BRA_BATCH=1
export BAGEL_RDM_GRAM_PANEL=0
export BAGEL_CASPT2_SUBSPACE_BATCH=1
export BAGEL_CASPT2_RESIDUAL_CSE=1
export BAGEL_CASPT2_FACTOR_RESIDUAL=1
export BAGEL_CASPT2_LAMBDA_SOURCE=1
export BAGEL_CASPT2_PROJECTED_RESIDUAL=1
export BAGEL_MSCASPT2_BATCH_QUEUES=1
export BAGEL_PARALLEL_ORTHO_DIAG=1
export BAGEL_QUEUE_LIVENESS=1
export BAGEL_FUSED_LINEAR_RM=1
export BAGEL_ORTHO_FAST_KERNELS=1
export BAGEL_DSHIFT_FAST=1
export BAGEL_ZCASSCF_FAST_ORB=1
export BAGEL_Z_TRIAL_REUSE=auto
export BAGEL_Z_KH_CACHE=1
export BAGEL_Z_RESPONSE_CACHE=1
