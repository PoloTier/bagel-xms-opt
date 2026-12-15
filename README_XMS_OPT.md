# BAGEL — Accelerated Exact XMS-CASPT2 / DF-CASSCF / Native CSF Branch (`feat/general-opt`)

This repository contains a standalone, self-contained BAGEL 1.2.0 fork consolidating exact multi-reference XMS-CASPT2 energy, analytic nuclear gradient, and full nonadiabatic coupling matrix element (NACME) optimizations for multi-core CPU workstations and HPC nodes.

All optimizations are **strictly controlled via JSON input (`"casscf_opt"` and `"smith_opt"`)** — zero non-OMP environment variables and zero `LD_PRELOAD` wrappers are required or used (`OMP_*` / `MKL_*` are only for standard OpenMP/MKL threading). All optimizations preserve the exact upstream SS-SR XMS-CASPT2 and SA-CASSCF equations without integral or amplitude truncations (`OPT_FIXED` baseline).

---

## Key Components Included

1. **SMITH3 / XMS-CASPT2 Solver & Kernel Acceleration (`src/smith/`)**
   - **Auto-generated V2 Fused Kernels (`generated_v2/`, `smith_v2_runtime.h`)**: Cost-model-guided DAG rewrites (diagonal Fock collapse, exact algebraic CSE, linear-combination view inlining, sector fusion, OpenMP inner/outer scheduling) for `CASPT2_residualq`, `MSCASPT2_densityq`, `MSCASPT2_deciq`, and `CASA_residualq`.
   - **Lazy Orthogonal Denominator (`denominator_view.h`, `orthogonal.cc`)**: Avoids full materialized `denom` RMA window allocations (`pt2_denom: "lazy"`).
   - **Fused Linear-RM Davidson Updates (`CASPT2.cc`, `smith_opt_runtime.h`)**: Buffer reuse, fused norm/scale-to-redundant, fused residual-to-orthogonal (`B05`/`B06`/`B08`), projected residual reuse across lambda solves, and SS-SR mixed lambda source batching.
   - **Direct 4-RDM & Imaginary Shift Gradient (`MSCASPT2_contract.cc`, `MSCASPT2_shift.cc`, `rdm4_vjp.inc`)**: Weighted 4-RDM contraction eliminating full (8-index) 4-RDM builds where possible, plus `dshift_fast` DGEMM contraction.
   - **Built-in Single-Rank Local RMA/MPI & Scratch Pool (`src/util/parallel/rmawindow.cc`, `mpi_interface.cc`, `rma_scratch_pool.h`)**: Zero-MPI local heap/scratch storage (`local_rma: true`) bypassing `MPI_Win_create`/fence/barrier/allreduce overhead on single-rank multi-core runs, backed by unlinked `O_TMPFILE` mappings (`smith_opt.rma_scratch`) with exact-size pooling.
   - **Two-Level Memory-Bounded State Parallelism (`src/util/parallel/thread_budget.h`, `CASPT2.cc`, `MSCASPT2.cc`, `MSCASPT2_shift.cc`, `MSCASPT2_contract.cc`, `denom.cc`)**: Automatic `outer_teams × inner_threads` scheduling (`state_parallel: "auto"`, `state_memory_mb: 8192`) with per-thread `mkl_set_num_threads_local` across `Denom_SSSR`, SS-SR `CASPT2` energy/lambda/`Heff`, `MSCASPT2` `dshift` (`arst`/`rist`), `deci` (`mst`), `direct4` (`rdm4_vjp`), and NativeCSF CI contraction—eliminating single-state small-tile OpenMP thrashing and scaling cleanly from 8 → 16 → 32 cores without OOM on large bases.
   - **Exact Algebraic Pruning & Zero-Allocation Orthogonal `T1_Norm` (`CASPT2.cc`, `orthogonal.cc`, `MSCASPT2.cc`, `MSCASPT2_shift.cc`, `csf_ci_kernel.h`)**: Replaces per-target `make_normq` with exact orthogonal metric dot products (`orthogonal_norm: "auto"`), prunes unused 2-RDM / `Pmat` / `e1..e3` work when `ciderivative=false` (`nocider_prune: true`), narrows diagonal-only `weights.three` GEMMs (`ci_three_diagonal: true`), and auto-propagates `ci_basis: "csf"` tables into `rdm4_vjp`.

2. **DF-CASSCF & Z-CASSCF Optimization (`src/casopt/`, `src/multi/casscf/`, `src/grad/cpcasscf.cc`)**
   - **`packed_whitened` DF store + `df_projected` Hessian + `active_cache` + `df_cached` Z-CASSCF** are all promoted to default ON whenever `"casscf_opt": {"enabled": true}` (`optimizer_model: "orbital_ah"`, `z_response_cache: true`, `z_kh_cache: true`, deterministic `ca` denominator reduction, and cached `csf_sigma::Operator`).
   - Explicit final Z-CASSCF true-residual verification (`Z_TRUE_RESIDUAL`) and deterministic analytic XMS-CASPT2 wiring (`caspt2grad.cc`).

3. **Native Singlet CSF CI Backend (`src/ci/fci/native_csf/`, `tools/csf_table/`)**
   - Precomputed sparse `BGCSF01` transformation and spin-adapted `E_pq` operator tables reducing full-CAS singlet CI dimension (e.g. `CAS(10,10)`: `63,504 det -> 19,404 CSF`; `CAS(12,10)`: `44,100 det -> 13,860 CSF`) across CASSCF reference, RDM, direct 4-RDM VJP, CI-derivative, and Z-CASSCF.

4. **Standalone C++20 V2 DAG Optimizer (`tools/sequant_pass/`)**
   - Cost-model-guided tensor contraction planner and C++20 code emitter for SMITH3 queues.

---

## Build Instructions

Requires C++11/OpenMP MPI compiler, Boost (with `boost_mpi` & `boost_serialization`), and Intel MKL (or compatible BLAS/LAPACK):

```bash
chmod +x scripts/build_local.sh
BOOST_DIR=/opt/boost_mpi MPI_IMPL=intel JOBS=4 ./scripts/build_local.sh
```

Outputs are installed to `./install/`:
- `./install/bin/BAGEL`
- `./install/lib/libbagel.so.0`

---

## Running Accelerated Calculations (Pure JSON, Zero Non-OMP Env Vars)

Set only standard OpenMP/MKL threading variables and run `BAGEL input.json`:

```bash
export PATH="$PWD/install/bin:$PATH"
export LD_LIBRARY_PATH="$PWD/install/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
export OMP_DYNAMIC=FALSE
export MKL_DYNAMIC=FALSE
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OMP_STACKSIZE=1G
export OMP_MAX_ACTIVE_LEVELS=2
BAGEL input.json
```

### Generating Native CSF Tables (`BGCSF01`)

For singlet active spaces (`nspin = 0`):

```bash
python3 tools/csf_table/generate_bgcsf.py --norb 10 --nelec 12 --out cas12-10.bgcsf
```

Enable full Phase 2 XMS-CASPT2 / DF-CASSCF / RMA Scratch optimizations directly inside JSON (`"casscf_opt"` + `"smith_opt"`). When `"smith_opt": {"enabled": true}`, all Phase 1/2 SMITH3 optimizations and the built-in `/dev/shm` RMA scratch pool (`min_bytes = 8388608`, `pool = true`, `pool_max_mb = 2048`) default to ON and can be individually overridden:

```json
{
  "title": "caspt2",
  "charge": 0,
  "nspin": 0,
  "nstate": 8,
  "nact": 10,
  "nclosed": 12,
  "ci_basis": "csf",
  "csf_table": "/path/to/cas12-10.bgcsf",
  "casscf_opt": {
    "enabled": true
  },
  "smith_opt": {
    "enabled": true,
    "profile": false,
    "state_parallel": "auto",
    "state_memory_mb": 8192,
    "rma_scratch": {
      "enabled": true,
      "dir": "/dev/shm",
      "min_bytes": 8388608,
      "pool": true,
      "pool_max_mb": 2048
    }
  },
  "smith": {
    "method": "caspt2",
    "ms": true,
    "xms": true,
    "sssr": true,
    "shift": 0.2,
    "shift_imag": true,
    "frozen": true
  }
}
```

### Cross-Geometry Orbital Transfer

Along trajectories or reaction paths, always use BAGEL atomic-following orbital transfer (`load_ref` with `"continue_geom": false`, which applies the atomic-centered Löwdin mapping $C_{\text{new}} = S_{\text{new}}^{-1/2} S_{\text{old}}^{1/2} C_{\text{old}}$):

```json
{ "title": "load_ref", "file": "previous_step", "continue_geom": false }
```
