# BAGEL — Accelerated Exact XMS-CASPT2 / DF-CASSCF / Native CSF Branch (`feat/xms-caspt2-opt`)

This repository contains a standalone, self-contained BAGEL 1.2.0 fork consolidating exact multi-reference XMS-CASPT2 energy, analytic nuclear gradient, and full nonadiabatic coupling matrix element (NACME) optimizations for multi-core CPU workstations and HPC nodes.

All optimizations preserve the exact upstream SS-SR XMS-CASPT2 and SA-CASSCF equations without integral or amplitude truncations (`OPT_FIXED` baseline).

---

## Key Components Included

1. **SMITH3 / XMS-CASPT2 Solver & Kernel Acceleration (`src/smith/`)**
   - **Auto-generated V2 Fused Kernels (`generated_v2/`, `smith_v2_runtime.h`)**: Cost-model-guided DAG rewrites (diagonal Fock collapse, exact algebraic CSE, linear-combination view inlining, sector fusion, OpenMP inner/outer scheduling) for `CASPT2_residualq`, `MSCASPT2_densityq`, `MSCASPT2_deciq`, and `CASA_residualq`.
   - **Lazy Orthogonal Denominator (`denominator_view.h`, `orthogonal.cc`)**: Avoids full materialized `denom` RMA window allocations (`BAGEL_PT2_PHASE2=1` / `BAGEL_PT2_DENOM=lazy`).
   - **Fused Linear-RM Davidson Updates (`CASPT2.cc`, `smith_opt_runtime.h`)**: Buffer reuse, fused norm/scale-to-redundant, fused residual-to-orthogonal (`B05`/`B06`/`B08`), projected residual reuse across lambda solves, and SS-SR mixed lambda source batching.
   - **Direct 4-RDM & Imaginary Shift Gradient (`MSCASPT2_contract.cc`, `MSCASPT2_shift.cc`, `rdm4_vjp.inc`)**: Weighted 4-RDM contraction eliminating full `(8-index)` 4-RDM builds where possible, plus `fast_dshift` DGEMM contraction.
   - **Single-Rank RMA Scratch Pool (`tools/rma_scratch_pool/`)**: `LD_PRELOAD` `PMPI` wrapper using private unlinked `O_TMPFILE` mappings with exact-size pooling (`BAGEL_RMA_SCRATCH_POOL=1`) to eliminate repeated `mmap`/`munmap`/page-fault overhead.

2. **DF-CASSCF & Z-CASSCF Optimization (`src/casopt/`, `src/multi/casscf/`, `src/grad/cpcasscf.cc`)**
   - **`packed_whitened` DF store** (`df_store.h`, `fock.cc`): Keeps packed whitened 3-index DF tensors resident for `O(N^2 N_aux)` projected exchange contractions.
   - **`exact_batched` orbital-CI preconditioner & `so_sci_lbfgs` solver** (`denominator.h`, `trust_region.h`, `cassecond.cc`).
   - **`df_cached` Z-CASSCF (`cpcasscf.cc`)** with explicit final true-residual verification (`Z_TRUE_RESIDUAL`) and deterministic analytic XMS-CASPT2 wiring (`caspt2grad.cc`).

3. **Native Singlet CSF CI Backend (`src/ci/fci/native_csf/`, `tools/csf_table/`)**
   - Precomputed sparse `BGCSF01` transformation and spin-adapted `E_pq` operator tables reducing full-CAS singlet CI dimension (e.g. `CAS(10,10)`: `63,504 det -> 19,404 CSF`; `CAS(12,10)`: `44,100 det -> 13,860 CSF`) across CASSCF reference, RDM, direct 4-RDM VJP, CI-derivative, and Z-CASSCF.

4. **Standalone C++20 V2 DAG Optimizer (`tools/sequant_pass/`)**
   - Cost-model-guided tensor contraction planner and C++20 code emitter for SMITH3 queues.

---

## Build Instructions

Requires C++11/OpenMP MPI compiler, Boost (with `boost_mpi` & `boost_serialization`), and Intel MKL (or compatible BLAS/LAPACK):

```bash
chmod +x scripts/build_local.sh scripts/bagel_xms_opt_env.sh
BOOST_DIR=/opt/boost_mpi MPI_IMPL=intel JOBS=4 ./scripts/build_local.sh
```

Outputs are installed to `./install/`:
- `./install/bin/BAGEL`
- `./install/lib/libbagel.so.0`
- `./install/lib/librma_scratch_pool.so`

---

## Running Accelerated Calculations

Source the environment helper and run with `OMP_NUM_THREADS` / `MKL_NUM_THREADS` set to the physical core count (single-socket binding recommended up to socket core count):

```bash
source scripts/bagel_xms_opt_env.sh
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
BAGEL input.json
```

### Generating Native CSF Tables (`BGCSF01`)

For singlet active spaces (`nspin = 0`):

```bash
python3 tools/csf_table/generate_bgcsf.py --norb 10 --nelec 12 --out cas12-10.bgcsf
```

Enable Native CSF in your `caspt2` method block alongside `casscf_opt`:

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
    "enabled": true,
    "df_store": "packed_whitened",
    "denominator": "exact_batched",
    "optimizer_model": "so_sci_lbfgs"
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
