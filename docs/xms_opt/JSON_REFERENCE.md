# Complete JSON Parameter Reference Manual (`v1.0.0`)

All optimizations in this BAGEL XMS-CASPT2 / DF-CASSCF / Native CSF / NAMD acceleration fork are **strictly controlled through JSON input**. Zero non-OMP `BAGEL_*` environment variables and zero `LD_PRELOAD` wrappers are read or required.

All defaults below reflect the certified `v1.0.0` (`feat/wave6-universal-opt @ 8f56344`) baseline when each block's `"enabled"` flag is `true`.

---

## Cold XMS memory preflight and panel storage (after v1.0.0)

Add `xms_memory` at the document root alongside the `bagel` array. Omitting
the entire object disables the cold preflight and its trace. An
empty object enables automatic sizing and tracing. This option covers one
real molecular DF job with singlet SS-SR XMS-CASPT2. Use a molecule, optional
HF, then either a single analytic `force`, `nacme` or `forces` request with one
method, or CASSCF followed by SMITH for energy only. Restart, NAMD and other
multi-method inputs are outside this cold-start model.

| Key | Default | Meaning |
|---|---|---|
| `memory_mib` | Omitted | Optional node ceiling. Zero requests zero capacity. Each positive `memory_residency_mb` under method `smith_opt` or `smith.smith_opt` further limits this ceiling. Legacy zero keeps its auto meaning. |
| `reserve_mib` | Larger of 64 MiB and the sampled cold-process high-water RSS | Node reserve before division among local MPI ranks. Explicit zero removes the reserve. |
| `dry_run` | `false` | Emit both the resident estimate and projected panel model, then stop before three-index integrals. A valid dry run returns success even if the model refuses the budget. Inspect `plan.feasible`. |
| `ao_storage` | `resident` | Select dense AO DF, regenerated strips (`computed`), or temporary disk panels (`file`). Panel modes use triangular shell-aligned `PanelDF` (natural Linux OS page cache management, zero `POSIX_FADV_DONTNEED` eviction), require one rank, and support both native CASSCF and `casopt` / batched `Yrs` / Z-CASSCF paths. |
| `q_cache` | `off` | `memory` or `file` keeps [whitened AO triangles](dev/streaming/Q_CACHE.md) for RHF and CASSCF. Requires `ao_storage=computed` or `file` and no `ao_probe`. Check `q_cache_plan.fits_allowance` as well as `plan.feasible` in a dry run. |
| `ao_tile` | 16 for panels | Positive upper bound on right-hand AO columns. The panel path reserves space for the complete auxiliary dimension and both raw and transformed strips. |
| `ao_probe` | `false` | With `computed` or `resident`, evaluate the first strip at metric powers 0, −½ and −1, print norms, then stop. The resident reference builds the entire AO DF. Incompatible with `dry_run`. |
| `scratch_dir`, `scratch_mib` | Omitted | Required together whenever AO or Q storage uses a file. Use an existing writable disk directory and a positive combined MiB ceiling. Each triangular file needs `8 q n(n+1)/2` bytes and is unlinked on creation. |
| `direct_df` | `false` | Materialize requested MO integral blocks from ordered, whitened pair factors. Uses the generated block consumers on one rank. |
| `factor_cache_mib` | 256 when direct | Maximum retained factors in MiB. Zero selects recomputation. Valid only with `direct_df=true`. Live input and output work is separate. |

Memory amounts accept unsigned decimal integers in MiB (2²⁰ bytes) up to
17,592,186,044,415. Unknown or repeated keys inside this object are errors.
`casscf_opt.memory_mib` keeps its existing packed DF scope. The new setting
does not raise an existing sublimit.

The driver takes the minimum known remaining capacity across the user
ceiling less local ranks' RSS, the cgroup hierarchy and host available
memory. In cgroup accounting (`sample_cgroup`), total clean reclaimable
file-backed page cache (`active_file + inactive_file` on cgroup v2 or
`total_active_file + total_inactive_file` on cgroup v1, minus dirty and
writeback pages, excluding `shmem`/tmpfs, clamped so effective usage is
`>= max(cg_anon, VmRSS)`) is subtracted from `cgroup_current` when computing
`job_remaining` — matching Linux `MemAvailable` semantics with read-only
accounting and zero manual kernel page-cache eviction (raw `cgroup_current`
remains reported in JSON telemetry). It subtracts the reserve, divides among
ranks on that node and takes the smallest rank allowance across nodes. Missing
measurements appear as JSON null. Zero remaining capacity is binding. Scratch
space is sampled separately and never added to RAM. tmpfs pages consume memory.

The initial plan assumes full MO rank and the full singlet CI space.
SMITH refreshes it with retained MO dimensions and the actual CI or CSF
row count. Further snapshots cover target classification and FGMRES restarts.
The planner compares simultaneous sets per phase. An infeasible execution
plan stops the calculation with status 2. A probe only requires its AO
phase to fit. A projected fit alone cannot authorize a run.

### Gradient method controls

Use the following options under `bagel[1].method[0]` in example 01. All
new execution controls are read from JSON. Method options work without a
top-level memory object. An active job ceiling also constrains their work.

| Method key | Default | Meaning |
|---|---|---|
| `smith_opt.aibj_stream` | `auto` | `"auto" \| "on" \| "off"`. Zero-`aibj` RI-streamed Schur + Pass-3 density/Y mode eliminating `v2_aibj`, `D2_aibj`, full orthogonal `aibj` vectors, and `aibj` denominator storage. `"auto"` automatically activates for real single-rank SS-SR XMS-CASPT2 with imaginary shift (`orth_residual`, `aibj_schur`, `fused_linear_rm`, `subspace_batch`) when `8 * c² * v² > 512 MiB`. |
| `smith_opt.gradient_factorization` | `auto` | `"auto"` automatically enables canonical source factorization when unique targets `K_uniq >= N + 2` within available headroom (with triangle-inequality certified verification skipping for exact target reconstruction); `"direct"` keeps per-target source construction; `"canonical"` forces N fixed-operator source directions per state for eligible batches. Requires the orthogonal single-rank solver, local resident windows and a nonzero imaginary shift. Incompatible with `lambda_batch=off`. |
| `smith_opt.lambda_rhs_tile` | Up to 4 | Positive bound on lambda solver RHS width. Width one under the direct policy uses the sequential solver. |
| `smith_opt.canonical_target_tile` | Up to 4 | Positive upper bound on reconstructed targets per canonical chunk. The selected solver width can further narrow it. |
| `smith_opt.fock_factor_reuse` | `true` | Boolean. Reuse one active half transform for all Fock corrections, hoisted across targets in batched gradient evaluation. |
| `smith.cimaxchunk` | 317520001 doubles | Also bounds the [native CSF row workspaces](dev/streaming/STREAM_CSF.md). |
| `casscf_opt.z_memory_mib`, `z_block_max_columns`, `z_target_tile` | Automatic | [Z solver limits, restarts and true residuals](dev/streaming/STREAM_Z.md). Includes automatic wide-block `z_target_tile` capping, automatic `FGMRES` fallback on `LinearRM` stagnation, `K=1` bounded Block-FGMRES under memory caps, and propagation of `xms_memory` available headroom into `z_memory::choose()` when `z_memory_mib` is omitted (matching `xms_memory_plan.h`'s `columns=96`). |
| `grad_opt` | Automatic (`effective_density_storage="auto"`) | [Effective densities, response groups, target and shell tiles, and tuple auditing](dev/streaming/STREAM_GRAD.md). In `"auto"` mode, automatically switches to `"streamed"` when resident `qrs > 512 MiB`. |

For the two new lambda widths the accepted input range is 1 to 2147483647.
An inner `smith.smith_opt` block takes precedence for these gradient
options. Existing `enabled` flags apply within their respective sections.
Legacy SMITH and CASSCF parsers continue to ignore unrecognized keys.
The new `grad_opt` and `xms_memory` objects reject unknown keys.

Each stderr line prefixed by `XMS_MEMORY ` contains one JSON record. All
sizes are bytes unless labeled otherwise. `plan.sizes` includes alternatives
and subarrays. Sum only the selected `objects` within one stage.
`reserved` measures the single-rank ledger for AO DF and metric, packed DF
and its setup panel, RMA windows and the traced FGMRES bases. Large requests
(at least 8 MiB) refresh headroom for new workspace and RMA storage, deducting
pending commitments once. Other heap buffers, library work and allocator
caches can affect RSS. This is partial coverage, so use the scheduler's job
limit as well. Multi-rank mode shares the cold allowance and reports
measurements without per-rank allocation interception.

`rss_hwm`, `cgroup_peak`, live and mapped RMA bytes and the sampled peak
stage are separate observations. The cgroup may contain earlier processes
and cached pages. The derivative counter covers the batched GradInt path
when `derivative_counter_active` is true. See the [lifetime inventory](dev/streaming/MEMORY_LIFETIMES.md),
[input examples](../../examples/xms_opt/README.md) and [validation guide](../../tools/xms_memory/README.md).

## 1. Recommended Production Presets

### 1.1 Determinant Basis (`CAS(6,6)` and Smaller, or Open-Shell)

```json
{
  "title": "caspt2",
  "nstate": 3,
  "nact": 6,
  "nclosed": 18,
  "nspin": 0,
  "charge": 0,
  "thresh": 1e-8,
  "zthresh": 1e-8,
  "casscf_opt": { "enabled": true },
  "smith_opt": { "enabled": true },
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

### 1.2 Native Singlet CSF Basis (Recommended for `CAS(8,8)` and Larger, `nspin = 0`)

Generate the `.bgcsf` table once per `(norb, nelec)` pair:

```bash
python3 tools/csf_table/generate_bgcsf.py --norb 10 --nelec 12 --out cas12-10.bgcsf
```

Then enable `"ci_basis": "csf"` and `"csf_table"` in the `"caspt2"` (or `"casscf"`) block; `smith_opt.rdm4_csf_table` automatically inherits `csf_table`:

```json
{
  "title": "caspt2",
  "nstate": 8,
  "nact": 10,
  "nclosed": 12,
  "nspin": 0,
  "charge": 0,
  "ci_basis": "csf",
  "csf_table": "cas12-10.bgcsf",
  "thresh": 1e-8,
  "zthresh": 1e-8,
  "casscf_opt": { "enabled": true },
  "smith_opt": { "enabled": true },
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

### 1.3 Absorption Spectrum / Transition Dipoles (`ciderivative: false`)

Use `"title": "forces"` with `"nacmtype": "interstate"` and `"ciderivative": false` for each target pair `(0, k)`. With `"smith_opt": {"enabled": true}`, `"nocider_prune": true` automatically skips unused 2-RDM, `Pmat`, and `e1..e3` intermediates while leaving transition dipole moments and oscillator strengths bit-for-bit identical.

### 1.4 Full Audit / Check Mode (Self-Verification Against Legacy Reference Paths)

For regression testing on small/medium molecules, enable runtime cross-checks directly in JSON:

```json
"casscf_opt": {
  "enabled": true,
  "z_batch": "check",
  "z_verify_residual": true
},
"smith_opt": {
  "enabled": true,
  "orth_residual": "check",
  "aibj_schur": "check",
  "lambda_batch": "check",
  "fast_density_deci": "check",
  "heff_deci3_check": true,
  "dshift_mode": "check",
  "orthogonal_norm": "check",
  "sssr_offdiag_rdm4f": "check"
}
```

---

## 2. Method-Level Extensions (`casscf` / `caspt2` / `forces`)

Parsed in `src/ci/fci/native_csf/native_context.h`, `src/smith/caspt2grad.cc`, and `src/multi/casscf/cassecond.cc`:

| Key | Type | Default | Allowed Values / Bounds | Description |
| :--- | :--- | :--- | :--- | :--- |
| `ci_basis` | `string` | `"default"` | `"default"`, `"csf"` | Selects determinant (`"default"`) or Native Singlet CSF (`"csf"`) CI backend across CASSCF, RDMs, direct 4-RDM VJP, CI derivatives, and Z-CASSCF. `"csf"` requires real singlet (`nspin = 0`), `nstate >= 2`, `ms = true`, `xms = true`, `hyperfine = false`, and 1 MPI rank. |
| `csf_table` | `string` | `""` | Path to `.bgcsf` file | Required when `ci_basis == "csf"`. Generated by `tools/csf_table/generate_bgcsf.py`. |
| `csf_audit` | `bool` | `false` | `true` / `false` | Enables extra Native CSF gradient source / RDM consistency auditing in `CASPT2Grad`. |
| `zthresh` | `double` | inherits `thresh` | finite, `> 0` | Independent convergence threshold for the Z-CASSCF (`CPCASSCF`) linear response equation. For tight NAMD closure, `zthresh = 1e-10` is recommended. |
| `print_ci_all_iters` | `bool` | inherits `casscf_opt.print_ci_all_iters` (`false`) | `true` / `false` | When `false`, suppresses verbose CI vector dumps into `casscf.log` on intermediate CASSCF macro-iterations (prints converged step only). |
| `optimizer` | `string` | `"trah"` | `"trah"`, `"kreplin"`, `"bfgs"` | Second-order CASSCF driver selector in `cassecond.cc` (`"bfgs"` / `"kreplin"` enable trust-region limited-memory BFGS orbital-CI optimization). |
| `bfgs_memory` | `int` | `8` | integer `>= 1` | History size for the `optimizer: "bfgs"` / `"kreplin"` SR-BFGS inverse Hessian. |
| `bfgs_trust_radius` | `double` | `0.4` | `> 0` | Initial trust-region radius for `optimizer: "bfgs"` / `"kreplin"`. |
| `bfgs_fallback_thresh` | `double` | `1.0e-4` | `> 0` | Gradient norm threshold below which `"bfgs"` falls back to exact TRAH steps if needed. |
| `smith.nfrozenvirt` | `int` | `0` | `0` for analytic gradients/NACME | Analytic XMS-CASPT2 gradients and NACME explicitly require `nfrozenvirt == 0` for `CPCASSCF` (non-zero values throw `std::invalid_argument`). |

---

## 3. Complete `"casscf_opt"` Reference (`src/casopt/config.h`)

Place `casscf_opt` (`"casscf_opt": { ... }`) inside a `"casscf"` or `"caspt2"` method block. When `casscf_opt` is omitted (or `"enabled": false`), all `casopt` optimizations remain off (stock BAGEL behavior). When `casscf_opt` is present, `"enabled"` defaults to `true`.

### 3.1 Master, DF Storage, Denominator & Micro-Hessian

| Key | Type | Default (`enabled: true`) | Allowed Values / Bounds | Description |
| :--- | :--- | :--- | :--- | :--- |
| `enabled` | `bool` | `true` (when block present) | `true` / `false` | Master switch for DF-CASSCF and Z-CASSCF optimizations. |
| `profile` | `bool` | `false` | `true` / `false` | Prints fine-grained CASSCF micro/macro timing breakdowns. |
| `df_store` | `string` | `"packed_whitened"` | `"native"`, `"packed_whitened"` | Packed whitened 3-index DF tensor store for cache-friendly GEMM contractions in CASSCF. |
| `df_aux_tile` | `int` | `32` | `>= 1` | Auxiliary basis tiling block size for `packed_whitened` DF operations. |
| `df_pair_tile` | `int` | `2048` | `>= 64` | Orbital-pair tiling block size for `packed_whitened` DF operations. |
| `memory_mib` | `int` | auto (`4096`–`16384` MiB from cgroup/RAM headroom; fallback `8192`) | `>= 512` | Explicit memory cap (MiB) for `PackedWhitenedDF`. When omitted, automatically sized from cgroup/host available RAM. |
| `active_cache` | `bool` | `true` | `true` / `false` | Caches active-space DF intermediates across micro-iterations within a macro-iteration. |
| `denominator` | `string` | `"exact_batched"` | `"native"`, `"exact_batched"`, `"fock_diagonal"` | Preconditioner / orbital Hessian diagonal denominator formulation. |
| `hessian` | `string` | `"df_projected"` | `"native"`, `"df_projected"`, `"thc"` | Micro-Hessian exchange contraction backend (`"df_projected"` is exact). |
| `k_panel_mode` | `string` | `"auto"` | `"auto"`, `"half"`, `"direct"` | [Projected exchange term 2](dev/streaming/CASSCF_DIRECT_DF.md) on cold PanelDF. Auto prefers a Q cache, then direct contraction for computed panels with a half transform above 2 GiB. |

### 3.2 Macro-Optimizer & Coupled CI Schur Complement

| Key | Type | Default (`enabled: true`) | Allowed Values / Bounds | Description |
| :--- | :--- | :--- | :--- | :--- |
| `optimizer_model` | `string` | `"auto"` | `"auto"`, `"orbital_ah"`, `"so_sci_lbfgs"`, `"relaxed_ah"` | Macro-iteration optimizer strategy. `"auto"` combines basin-locked `orbital_ah` with exact matrix-free `CsfRelaxedCISchur` when beneficial. Passing `"riemannian_lbfgs"` explicitly throws `std::invalid_argument` (unimplemented). |
| `adaptive_micro` | `bool` | `true` | `true` / `false` | Adaptive inexact Newton forcing sequence for micro-iterations. |
| `micro_eta_min` | `double` | `0.02` | `(0, 1)` | Minimum forcing tolerance $\eta_{\min}$ for adaptive micro-iterations. |
| `micro_eta_max` | `double` | `0.15` | `(0, 1)` | Maximum forcing tolerance $\eta_{\max}$ for early adaptive micro-iterations. |
| `micro_early_budget` | `int` | `8` | `>= 1` | Maximum micro-iteration budget on early macro-iterations. |
| `trust_radius` | `double` | `0.4` | `> 0` | Initial orbital rotation trust-region radius. |
| `trust_radius_max` | `double` | `0.8` | `> 0` | Maximum orbital rotation trust-region radius. |
| `trust_accept` | `double` | `0.10` | `> 0` | Minimum actual-to-predicted reduction ratio to accept a trust-region step. |
| `lbfgs_memory` | `int` | `10` | `>= 2` | History depth for `optimizer_model: "so_sci_lbfgs"`. |
| `ci_dense_limit` | `int` | `1500` | `>= 16` | Maximum CI dimension for dense coupled CI Schur treatment. |
| `ci_csf_limit` | `int` | `25000` | `>= 16` | Maximum Native CSF dimension for matrix-free `CsfRelaxedCISchur`. |
| `ci_gap_floor` | `double` | `1.0e-6` | `> 0` | Minimum CI eigenvalue gap floor guarding coupled CI Schur inversion. |
| `ci_schur_grad_thresh` | `double` | `5.0e-3` | `>= 0` | Orbital gradient threshold below which coupled CI Schur may engage once basin-locked. |
| `ci_krylov_rtol` | `double` | `1.0e-3` | `(0, 1)` | Relative Krylov tolerance for inner CI-Schur linear solves. |
| `ci_krylov_maxiter` | `int` | `16` | `>= 4` | Maximum Krylov iterations per inner CI-Schur solve. |
| `ci_krylov_recycle` | `int` | `48` | `>= 0` | Maximum recycled Krylov vectors across inner CI-Schur solves (`0` disables recycling). |
| `exact_final` | `bool` | `true` | `true` / `false` | Enforces exact final FCI convergence (`last_fci_max_rms()`) and final exact step check before terminating CASSCF. |
| `adaptive_fci_thresh` | `bool` | `false` | `true` / `false` | Opt-in relaxed early-macro FCI Davidson threshold (capped at `1e-6`). Defaults to `false` to avoid perturbing early multi-state natural orbital gradients. |

### 3.3 Experimental ISDF / THC Options

| Key | Type | Default (`enabled: true`) | Allowed Values / Bounds | Description |
| :--- | :--- | :--- | :--- | :--- |
| `thc_rank` | `int` | `5` | `>= 1` | THC interpolation rank multiplier (used only when `hessian: "thc"` or `z_preconditioner: "thc"`). |
| `thc_fit_rcond` | `double` | `1.0e-10` | `> 0` | Reciprocal condition cutoff for THC least-squares fitting. |
| `thc_grid_nr` | `int` | `50` | `>= 10` | Radial quadrature grid points per atom for THC fitting. |
| `thc_grid_ntheta` | `int` | `10` | `>= 4` | Polar angle grid points for THC fitting. |
| `thc_grid_nphi` | `int` | `20` | `>= 8` | Azimuthal angle grid points for THC fitting. |
| `thc_check_symmetry` | `bool` | `true` | `true` / `false` | Verifies numerical symmetry of THC exchange operator. |
| `thc_symmetry_tol` | `double` | `1.0e-11` | `> 0` | Tolerance for THC symmetry check. |

### 3.4 Z-CASSCF (`CPCASSCF`) & Multi-RHS Block-FGMRES

| Key | Type | Default (`enabled: true`) | Allowed Values / Bounds | Description |
| :--- | :--- | :--- | :--- | :--- |
| `z_operator` | `string` | `"df_cached"` | `"native"`, `"df_cached"` | Cached DF-projected Z-CASSCF sigma operator (`"df_cached"` avoids redundant AO/MO half-transformations). |
| `z_panel_mode` | `string` | `"auto"` | `"auto"`, `"half"`, `"direct"` | [Z orbital term 1](dev/streaming/CASSCF_DIRECT_DF.md) on cold PanelDF. Auto tries direct contraction with computed panels or a file-backed half transform above 2 GiB. |
| `z_solver` | `string` | `"linear_rm"` | `"linear_rm"`, `"fgmres"` | Single-RHS Z-CASSCF linear solver backend. |
| `z_batch` | `string` | `"auto"` | `"auto"`, `"on"`, `"off"`, `"check"` | Multi-RHS Exact Block-FGMRES `CPCASSCF::solve_batch` + multi-lane (`L = 1..8`) SIMD Native CSF Z-action across multiple gradient/NACME targets. `"check"` compares batched vs sequential solutions. |
| `z_preconditioner` | `string` | `"diagonal"` | `"diagonal"`, `"thc"` | Preconditioner for Z-CASSCF linear solves. |
| `z_restart` | `int` | `16` | `>= 2` | Krylov restart dimension for FGMRES / GCRO Z-CASSCF solves. |
| `z_inner_maxiter` | `int` | `20` | `>= 1` | Maximum inner iterations for preconditioned Z-CASSCF solves. |
| `z_inner_rtol` | `double` | `0.1` | `> 0` | Relative tolerance for inner Z-CASSCF preconditioning. |
| `z_cycle_drop` | `double` | `1.0e-3` | `(0, 1]` | Residual drop threshold governing outer cycle / deflation updates. |
| `z_verify_residual` | `bool` | `true` | `true` / `false` | Computes explicit final unpreconditioned true residual (`Z_TRUE_RESIDUAL`) after convergence. |
| `z_profile` | `bool` | inherits `profile` (`false`) | `true` / `false` | Prints fine-grained Z-CASSCF operator and solver timing breakdowns. |
| `z_csf_table` | `string` | `""` | Path to `.bgcsf` file | Optional override for Native CSF table in Z-CASSCF (normally inherited automatically from `csf_table`). |
| `z_trial_reuse` | `string` | `"auto"` | `"auto"`, `"on"`, `"off"` | Enables GCRO Harmonic-Ritz Z-subspace recycling across multiple targets (`E+F+N`). |
| `z_csf_row_tile` | `int` | `128` | `>= 1` | Row tile size for L3-hot Native CSF `NativeZAction` CSR reductions. |
| `z_workspace_mib` | `int` | `-1` (unlimited) | `> 0` (MiB), or `<= 0` for unlimited | Optional memory cap (MiB) on `ZSubspaceCache` trial vectors. |
| `z_csf_row_profile` | `bool` | `false` | `true` / `false` | Prints per-tile profiling statistics for Native CSF `NativeZAction`. |
| `z_csf_check` | `bool` | `false` | `true` / `false` | Audits Native CSF Z-action against determinant reference. |
| `z_det_audit` | `bool` | `false` | `true` / `false` | Enables determinant Z-CASSCF operator audit diagnostics. |
| `z_refine` | `bool` | `false` | `true` / `false` | Enables optional iterative refinement pass after Z-CASSCF solve. |
| `z_csf_krylov` | `bool` | `false` | `true` / `false` | Enables experimental CSF-only Krylov acceleration mode in Z-CASSCF. |
| `z_response_cache` | `bool` | `true` | `true` / `false` | Caches target-independent DF response intermediates across Z-CASSCF iterations and targets. |
| `z_kh_cache` | `bool` | `true` | `true` / `false` | Caches orbital-CI coupling (`K_H`) intermediates across Z-CASSCF solves. |
| `z_allow_unconverged` | `bool` | `false` | `true` / `false` | If `false` (default), throws when Z-CASSCF fails to reach `zthresh` within `maxziter`. |

### 3.5 Native CSF Sigma & Logging Controls

| Key | Type | Default (`enabled: true`) | Allowed Values / Bounds | Description |
| :--- | :--- | :--- | :--- | :--- |
| `csf_sigma_batch` | `bool` | `false` | `true` / `false` | Opt-in flat multi-root batched CSF sigma. Kept `false` by default to preserve per-root L3 cache residency with `csf_sigma_team: true`. |
| `csf_sigma_team` | `bool` | `true` | `true` / `false` | L3-resident team-parallel multi-root Native CSF sigma (`min(nstate, 8)`-lane SIMD SpMM). |
| `print_ci_all_iters` | `bool` | `false` | `true` / `false` | Suppresses intermediate CASSCF CI vector dumps to `casscf.log` when `false` (prints converged step only). |

---

## 4. Complete `"smith_opt"` Reference (`src/smith/smith_opt_config.h`)

Place `smith_opt` (`"smith_opt": { ... }`) either directly in the `"caspt2"` method block or nested inside the `smith` block (`"smith": { "smith_opt": { ... } }`). When omitted or `"enabled": false`, stock SMITH3 execution is used. When present, `"enabled"` defaults to `true`.

### 4.1 Master & Auto-Generated V2 Fused Kernels

| Key | Type | Default (`enabled: true`) | Allowed Values / Bounds | Description |
| :--- | :--- | :--- | :--- | :--- |
| `enabled` | `bool` | `true` (when block present) | `true` / `false` | Master switch for all SMITH3 / XMS-CASPT2 optimizations. |
| `auto_codegen` | `int` | `2` | `0`, `1`, `2` | Selects stock queues (`0`), V1 auto-fused queues (`1`), or V2 cost-model-generated fused kernels (`2`). |
| `v2_phase2` | `bool` | `true` | `true` / `false` | Enables Phase 2 V2 runtime optimizations (controls default of `v2_single_zero`, `v2_pair_direct`, `v2_stream`, `v2_temp_overwrite`, `v2_small_work`). |
| `v2_pair_k40` | `bool` | `true` | `true` / `false` | Enables specialized paired K40 contraction path in V2 kernels. |
| `v2_single_zero` | `bool` | inherits `v2_phase2` (`true`) | `true` / `false` | Eliminates redundant zeroing of output tiles on first write. |
| `v2_pair_direct` | `bool` | inherits `v2_phase2` (`true`) | `true` / `false` | Direct paired contraction execution without intermediate staging buffers. |
| `v2_stream` | `string` | `"all"` (if `v2_phase2`), else `"off"` | `"off"`/`"0"`, `"ordered"`/`"1"`, `"paired"`/`"2"`, `"all"`/`"3"` | V2 tile streaming execution mode. |
| `v2_stream_allow` | `string` | `""` | comma-separated kernel names | Optional allow-list restricting `v2_stream` to specific V2 kernel names. |
| `v2_temp_overwrite` | `bool` | inherits `v2_phase2` (`true`) | `true` / `false` | Reuses temporary tile scratch buffers across fused V2 steps. |
| `v2_small_work` | `bool` | inherits `v2_phase2` (`true`) | `true` / `false` | Fast path for small-tile V2 steps avoiding thread launch overhead. |
| `v2_plan_cache` | `bool` | `true` | `true` / `false` | Caches V2 tile enumerations and active Schur plans across iterations and states. |
| `v2_persistent_omp` | `bool` | `true` | `true` / `false` | Executes consecutive V2 steps within a single persistent OpenMP parallel region to minimize fork/join overhead. |
| `v2_profile` | `bool` | `false` | `true` / `false` | Prints per-kernel V2 runtime profiling counters. |
| `v2_trace` | `bool` | `false` | `true` / `false` | Prints verbose V2 dispatch trace logs (debugging only). |

### 4.2 PT2 Solver, Pure-Orthogonal Residual (`A1`), `aibj_schur` & Multi-RHS `lambda_batch`

| Key | Type | Default (`enabled: true`) | Allowed Values / Bounds | Description |
| :--- | :--- | :--- | :--- | :--- |
| `pt2_phase2` | `bool` | `true` | `true` / `false` | Master default for Phase 2 PT2 solver optimizations (`ortho_alloc_v2`, `pt2_buffer_reuse`, `pt2_denom`, `pt2_fuse_*`). |
| `ortho_alloc_v2` | `bool` | inherits `pt2_phase2` (`true`) | `true` / `false` | Compact orthogonal tensor allocator avoiding redundant metadata overhead. |
| `pt2_buffer_reuse` | `bool` | inherits `pt2_phase2` (`true`) | `true` / `false` | Reuses intermediate redundant/orthogonal buffers across Davidson iterations. |
| `pt2_denom` | `string` | `"lazy"` (if `pt2_phase2`), else `"off"` | `"off"`/`"0"`, `"check"`/`"1"`, `"view"`/`"2"`, `"lazy"`/`"3"` | On-the-fly lazy orthogonal denominator (`"lazy"` eliminates materialized `denom` RMA window allocations). |
| `pt2_fuse_red` | `bool` | inherits `pt2_phase2` (`true`) | `true` / `false` | Fused norm/scale-to-redundant basis transformation. |
| `pt2_fuse_orth` | `bool` | inherits `pt2_phase2` (`true`) | `true` / `false` | Fused residual-to-orthogonal transformation (`B05`/`B06`/`B08`). |
| `pt2_fuse_other` | `bool` | inherits `pt2_phase2` (`true`) | `true` / `false` | Fused auxiliary vector operations inside PT2 solver loops. |
| `pt2_fuse_update` | `bool` | inherits `pt2_phase2` (`true`) | `true` / `false` | Fused Linear-RM Davidson vector update and preconditioning. |
| `solver_mem_opt` | `bool` | `true` | `true` / `false` | Reduces peak Krylov workspace memory in `CASPT2` energy and lambda solvers. |
| `share_solver_denom` | `bool` | `true` | `true` / `false` | Shares denominator structures across energy and lambda solves. |
| `fused_linear_rm` | `bool` | `true` | `true` / `false` | Fused Linear-RM solver inner products and updates. |
| `subspace_batch` | `bool` | `true` | `true` / `false` | Batches subspace Gram / overlap products in `CASPT2`. |
| `lambda_source` | `bool` | `true` | `true` / `false` | State-parallel mixed lambda source construction for SS-SR XMS-CASPT2. |
| `projected_residual` | `bool` | `true` | `true` / `false` | Reuses projected residuals across lambda solves. |
| `residual_cse` | `bool` | `true` | `true` / `false` | Common subexpression elimination in residual evaluation. |
| `factor_residual` | `bool` | `true` | `true` / `false` | Factored intermediate contractions in residual evaluation. |
| `batch_queues` | `bool` | `true` | `true` / `false` | Batches compatible SMITH task queues. |
| `parallel_ortho_diag` | `bool` | `true` | `true` / `false` | Parallelizes diagonal orthogonalization operations. |
| `ortho_fast_kernels` | `bool` | `true` | `true` / `false` | Fast BLAS-3 orthogonal basis projection kernels. |
| `queue_liveness` | `bool` | `true` | `true` / `false` | Releases dead intermediate tensors eagerly based on queue liveness analysis. |
| `queue_profile` | `bool` | `false` | `true` / `false` | Prints per-queue timing breakdown. |
| `orth_residual` | `string` | `"auto"` | `"off"`, `"auto"`, `"on"`, `"check"` | **A1 exact pure-orthogonal inter-sector PT2 residual + Schur complement**, eliminating redundant-basis round-trips inside PT2 iterations. |
| `orth_residual_verify` | `bool` | `true` | `true` / `false` | Enables final exact FP64 V2 verification check when orthogonal metric conditioning exceeds `orth_residual_verify_cond`. |
| `orth_residual_verify_cond` | `double` | `1.0e12` | finite, `>= 0.0` | Condition-number threshold triggering the final V2 residual check (`0.0` = always verify; `1.0e12` eliminates redundant verification passes on well-conditioned metrics). |
| `aibj_schur` | `string` | `"auto"` | `"off"`, `"auto"`, `"on"`, `"check"` | Exact algebraic Schur elimination of the closed-virtual `aibj` sector during PT2 iterations (reconstructed exactly upon convergence). |
| `aibj_stream` | `string` | `"auto"` | `"off"`, `"auto"`, `"on"` | Zero-`aibj` RI-streamed Schur + Pass-3 density/Y mode omitting `v2_aibj`, `D2_aibj`, full orthogonal `aibj` vectors, and `aibj` denominator storage. `"auto"` enables when `8 * c² * v² > 512 MiB` on real single-rank imaginary-shifted SS-SR XMS-CASPT2. |
| `aibj_schur_min_pct` | `double` | `15.0` | `[0.0, 100.0]` | Auto-mode gate: minimum `aibj` percentage of the orthogonal amplitude vector to engage `aibj_schur`. |
| `aibj_schur_min_elems` | `int64` | `262144` | `>= 0` | Auto-mode gate: minimum `aibj` element count (`2 MiB` at `262144` doubles) to engage `aibj_schur`. |
| `lambda_recycle` | `bool` | `true` | `true` / `false` | W-orthonormal Krylov subspace recycling across multiple lambda RHSs sharing the same state operator $A_l$. |
| `lambda_recycle_max_vecs` | `int` | `6` | `>= 0` | Maximum recycled orthonormal $(U_l, A_l U_l)$ pairs retained per state. |
| `lambda_recycle_mb` | `int64` | `0` (auto) | `>= 0` | Explicit memory cap (MiB) for the lambda Krylov recycle cache (`0` = automatic). |
| `lambda_batch` | `string` | `"auto"` | `"off"`, `"auto"`, `"on"`, `"check"` | Multi-RHS Exact Block-LinearRM `CASPT2::precompute_lambda_batch` solving multiple gradient/NACME targets simultaneously per state (with orthonormal basis $C^T C = I$, symmetric `dsyev` Gram solve, and dimensionless auto-guard `cond(S) * thresh > 100`). |
| `orthogonal_norm` | `string` | `"auto"` | `"off"`, `"check"`, `"auto"` | Replaces per-target `make_normq` with exact zero-allocation orthogonal metric inner products for `T1` norm. |

### 4.3 Imaginary Shift (`dshift`), Direct 4-RDM, Fast Density/CI-Derivative & `Heff` Fusion

| Key | Type | Default (`enabled: true`) | Allowed Values / Bounds | Description |
| :--- | :--- | :--- | :--- | :--- |
| `dshift_fast` | `bool` | `true` | `true` / `false` | Enables fast unified 8-sector DGEMM / low-rank imaginary-shift gradient contraction. |
| `dshift_mode` | `string` | `"gen"` | `"gen"`, `"legacy"`, `"check"` | Imaginary shift implementation (`"gen"` = optimized unified 8-sector contraction; `"check"` compares against `"legacy"`). |
| `dshift_full_feed` | `bool` | `false` | `true` / `false` | Diagnostic toggle forcing full intermediate feed into `dshift`. |
| `dshift_disable_airs_projection` | `bool` | `false` | `true` / `false` | Diagnostic toggle disabling `airs` low-rank projection in `dshift`. |
| `dshift_disable_trace` | `bool` | `false` | `true` / `false` | Diagnostic toggle disabling merged trace contractions in `dshift`. |
| `dshift_rdm_cache_mb` | `double` | `1024.0` | finite, `>= 0.0` | Memory budget (MiB) for cached RDM intermediates in `dshift`. |
| `direct_rdm4` | `bool` | `true` | `true` / `false` | Weighted direct 4-RDM contraction eliminating full 8-index 4-RDM storage where possible. |
| `sssr_offdiag_rdm4` | `string` | `"f"` | `"f"`, `"full"`, `"check"` | Off-diagonal SS-SR 4-RDM contraction strategy (`"f"` contracts Fock-weighted 4-RDM directly). |
| `sssr_offdiag_rdm4f` | `string` | `"diag_only"` | `"diag_only"`, `"full"`, `"check"` | Canonical 3-pair diagonal-only `RDM4F` evaluation (`"diag_only"` avoids unnecessary off-diagonal builds). |
| `fast_density_deci` | `string` / `bool` | `"true"` | `"true"`/`"1"`/`"on"`, `"false"`/`"0"`/`"off"`, `"check"` | Single-pass fused `den1 + vden1`, direct BLAS-3 tile-parallel `direct4` Phase-2 (`PT2_Den`), and zero-temp BLAS-3 `deci2q`/`deci3q` (`"check"` audits against legacy queues to `<= 1e-13`). |
| `heff_deci3_fusion` | `bool` | `true` | `true` / `false` | Evaluates off-diagonal $H_{\text{eff}}(i \neq j)$ via `deci3(T_j)` and populates `DeciTCache` for downstream gradient/NACME reuse. |
| `heff_deci3_check` | `bool` | `false` | `true` / `false` | Audits fused $H_{\text{eff}}(i \neq j)$ against reference `sourceq`. |
| `rdm_bra_batch` | `bool` | `true` | `true` / `false` | Enables bra-batched multi-state RDM evaluation. |
| `rdm_bra_max_kets` | `int` | `0` (auto) | `>= 0` | Maximum ket batch width in bra-batched RDM construction (`0` = automatic). |
| `rdm_gram_panel` | `int` | `0` (auto) | `>= 0` | Inner panel width for Gram matrix RDM builds (`0` = automatic). |
| `rdm_gram_outer_panel` | `int` | `0` (auto) | `>= 0` | Outer panel width for Gram matrix RDM builds (`0` = automatic). |
| `rdm_gram_outer_trace` | `bool` | `false` | `true` / `false` | Prints diagnostic outer-panel trace during RDM Gram construction. |
| `rdm4_memory_policy` | `string` | `"auto"` | `""`, `"auto"`, or explicit plan name | Automatic memory-aware dispatch policy for direct 4-RDM slabs. |
| `rdm4_reuse_slab` | `int` | `-1` (auto) | `-1`, `0`, `1` | Controls reuse of 4-RDM working slabs (`-1` = auto, `0` = off, `1` = force on). |
| `rdm4_slab_rows` | `int` | `0` (auto) | `>= 0` | Explicit row slab size for direct 4-RDM contraction (`0` = automatic). |
| `rdm4_dispatch_log` | `string` | `""` | file path or `""` | Optional output file path logging direct 4-RDM dispatch decisions. |
| `rdm4_csf_table` | `string` | auto-inherited from `csf_table` when `ci_basis == "csf"` | path to `.bgcsf` | Native CSF table path for direct 4-RDM VJP propagation. |
| `ci_derivative` | `string` | `"packed"` | `"packed"`, `"legacy"` | Packed Hermitian-adjoint factored SS-SR CI-derivative contraction. |
| `ci_fock_fold` | `bool` | `false` | `true` / `false` | Optional Fock folding inside CI-derivative contraction. |
| `ci_csf` | `string` | `"0"` | `"0"`, `"1"`, `"check"` | Standalone CSF CI-derivative override (`"1"` / `"check"` when testing CSF CI derivatives independently of top-level `ci_basis: "csf"`). |
| `ci_csf_table` | `string` | `""` | path to `.bgcsf` | Table path for standalone `ci_csf` override. |
| `ci_three_diagonal` | `bool` | `true` | `true` / `false` | Narrows `weights.three` GEMM contractions to non-zero diagonal state blocks. |
| `nocider_prune` | `bool` | `true` | `true` / `false` | Automatically prunes unused 2-RDM, `Pmat`, and `e1..e3` work when `ciderivative: false` (e.g. `SPEC` transition dipole jobs). |

### 4.4 Single-Rank Local RMA, Two-Level State Parallelism & Memory Residency

| Key | Type | Default (`enabled: true`) | Allowed Values / Bounds | Description |
| :--- | :--- | :--- | :--- | :--- |
| `local_rma` | `bool` | `true` | `true` / `false` | Bypasses `MPI_Win_create`/fence/barrier overhead via zero-MPI local heap/scratch storage when `world_size == 1` (automatically inactive on multi-rank MPI). |
| `state_parallel` | `string` | `"auto"` | `"off"`, `"check"`, `"auto"` | Two-level memory-bounded `outer_teams × inner_threads` parallelism across `Denom_SSSR`, `CASPT2` energy/lambda/`Heff`, `PT2_Density`, `deci`, `direct4`, `dshift`, and CI contractions (requires single MPI rank + `local_rma: true`). |
| `state_teams` | `int` | `0` (auto) | `>= 0` | Explicit outer team count (`0` = automatic from threads, active states, and memory headroom). |
| `state_inner_threads` | `int` | `0` (auto) | `>= 0` | Explicit inner OpenMP/MKL threads per team (`0` = automatic). |
| `state_memory_mb` | `int64` | `8192` (auto-overridden when unset & `state_memory_auto: true`) | `>= 0` | Extra-worker scratch memory budget (MiB) for state parallelism (`0` restricts to 1 team). |
| `state_memory_auto` | `bool` | `true` | `true` / `false` | Automatically sizes per-phase extra-worker memory budgets from kernel cgroup/host RAM headroom when `state_memory_mb` is not explicitly set. |
| `pt2_state_memory_mb` | `int64` | unset (auto) | `>= 0` | Optional per-phase extra-worker budget override (MiB) for `PT2Solver`. |
| `deci_state_memory_mb` | `int64` | unset (auto) | `>= 0` | Optional per-phase extra-worker budget override (MiB) for `Deci`. |
| `density_state_memory_mb` | `int64` | unset (auto) | `>= 0` | Optional per-phase extra-worker budget override (MiB) for `PT2Density`. |
| `dshift_state_memory_mb` | `int64` | unset (auto) | `>= 0` | Optional per-phase extra-worker budget override (MiB) for `DShift`. |
| `state_check` | `bool` | `true` iff `state_parallel == "check"` | `true` / `false` | Compares state-parallel outputs against sequential execution. |
| `memory_residency` | `string` | `"auto"` | `"off"`, `"auto"`, `"strict"` | Universal cgroup/host RAM residency planner coordinating anonymous THP pooling, `/dev/shm` spills, and team concurrency (`"strict"` clamps even explicit `*_state_memory_mb` to safe RAM headroom). |
| `memory_residency_mb` | `int64` | `0` (auto ~82% of job limit) | `>= 0` | Optional explicit RAM residency ceiling (MiB). |

### 4.5 Nested `"smith_opt.rma_scratch"` Object

Built-in zero-`LD_PRELOAD` scratch allocator backing large local RMA tensors (`live_bytes == 0` guaranteed at step boundaries). Enabled by default whenever `smith_opt.enabled == true`.

| Key | Type | Default (`enabled: true`) | Allowed Values / Bounds | Description |
| :--- | :--- | :--- | :--- | :--- |
| `rma_scratch.enabled` | `bool` | `true` | `true` / `false` | Enables built-in pooled RMA scratch backing for tensors `>= min_bytes`. |
| `rma_scratch.dir` | `string` | `"/dev/shm"` | writable directory path | Fallback spill directory for unlinked `O_TMPFILE` mappings when RAM headroom requires spilling. |
| `rma_scratch.min_bytes` | `int64` | `8388608` (`8 MiB`) | `> 0` | Minimum tensor size (bytes) routed through `rma_scratch`. |
| `rma_scratch.pool` | `bool` | `true` | `true` / `false` | Enables exact-size scratch slab pooling to eliminate repeated `mmap`/`munmap` page-fault churn. |
| `rma_scratch.pool_max_mb` | `int64` | `2048` (auto-scaled when unset) | `>= 0` | Maximum retained pool size (MiB); automatically reclaims on memory pressure / `ENOSPC`. |
| `rma_scratch.stats_detail` | `bool` | `false` | `true` / `false` | Prints detailed pool hit/eviction/spill telemetry at exit. |
| `rma_scratch.anon_thp` | `string` | `"auto"` | `"off"`, `"auto"`, `"on"` | Uses anonymous 2 MB Transparent Huge Page (`MADV_HUGEPAGE`) slabs before falling back to file-backed spills in `dir`. |
| `rma_scratch.anon_max_mb` | `int64` | `256` | `>= 0` | Threshold (MiB) below which anonymous THP slabs are preferred (and larger slabs when RAM headroom permits). |

### 4.6 Profiling, Legacy DAG / Gamma / CASA & Executor Controls

| Key | Type | Default (`enabled: true`) | Allowed Values / Bounds | Description |
| :--- | :--- | :--- | :--- | :--- |
| `profile` | `bool` | `false` | `true` / `false` | Prints fine-grained SMITH3 stage timings (also sets default for `caspt2_iter_profile` and `casa_iter_profile`). |
| `caspt2_iter_profile` | `bool` | inherits `profile` (`false`) | `true` / `false` | Prints per-iteration `CASPT2` energy/lambda timing breakdown. |
| `casa_iter_profile` | `bool` | inherits `profile` (`false`) | `true` / `false` | Prints per-iteration `CASA` timing breakdown. |
| `smith_iter_energy` | `string` | `"last"` | `"last"`, `"every"` | Controls whether intermediate PT2 iteration energies are computed on `"every"` iteration or `"last"` (converged) only. |
| `residual_dag_opt` | `bool` | `false` | `true` / `false` | Legacy V1 DAG optimizer for `CASPT2_residualq` (superseded by `auto_codegen: 2`). |
| `deciq_dag_opt` | `bool` | `false` | `true` / `false` | Legacy V1 DAG optimizer for `MSCASPT2_deciq`. |
| `densityq_dag_opt` | `bool` | `false` | `true` / `false` | Legacy V1 DAG optimizer for `MSCASPT2_densityq`. |
| `rdag_fock` | `bool` | `true` | `true` / `false` | Legacy V1 diagonal Fock collapse pass. |
| `rdag_cse` | `bool` | `true` | `true` / `false` | Legacy V1 algebraic CSE pass. |
| `rdag_gamma` | `bool` | `true` | `true` / `false` | Legacy V1 Gamma contraction pass. |
| `residual_fused_kernels` | `bool` | `false` | `true` / `false` | Legacy hand-fused residual kernels (superseded by `auto_codegen: 2`). |
| `density_deci_fused` | `bool` | unset (`false`) | `true` / `false` | Legacy hand-fused density/deci kernels (superseded by `fast_density_deci: true`). |
| `diag_fock_tol` | `double` | `0.0` (auto) | finite, `>= 0.0` | Tolerance for verifying diagonal Fock structure in V2/DAG passes (scaled by `max_diag` when `0.0`). |
| `diag_fock_debug` | `bool` | `false` | `true` / `false` | Prints diagonal Fock verification diagnostics. |
| `residual_gamma_mb` | `int` | `128` | `>= 0` | Gamma cache memory limit (MiB) for legacy Gamma pass. |
| `residual_gamma_coalesce` | `bool` | unset (auto) | `true` / `false` | Overrides Gamma coalescing in legacy DAG pass. |
| `residual_gamma_report` | `bool` | `false` | `true` / `false` | Prints legacy Gamma pass report. |
| `casa_fused` | `bool` | `false` | `true` / `false` | Enables fused `CASA` residual kernels. |
| `casa_linear_rm` | `bool` | `false` | `true` / `false` | Enables fused Linear-RM updates in `CASA`. |
| `casa_gamma_cache` | `bool` | `false` | `true` / `false` | Enables Gamma caching in `CASA`. |
| `smith_executor` | `string` | `"omp"` | `"omp"`, `"std"` | SMITH task-queue executor backend (`"omp"` uses OpenMP thread pool; `"std"` uses `std::thread`). |

---

## 5. Consecutive-Step NAMD & Atomic-Following Orbital Transfer (`src/util/namd/`, `src/run_bagel.cc`)

All cross-geometry orbital propagation strictly enforces **Atomic-Following Orbital Transfer (`load_ref` with `continue_geom: false`, 原子随动轨道传递)**:
$$Q_t = S(\mathbf{R}_t)^{1/2} C_t, \qquad C_{t+1}^{(0)} = S(\mathbf{R}_{t+1})^{-1/2} Q_{t+1}^{(0)}$$
Every predictor supplies **strictly an initial guess** — every trajectory step converges to exact production thresholds (`thresh`, `thresh_fci`, `smith.thresh`, `zthresh`) with FP64 residual acceptance gates (`||r_warm|| < residual_accept_ratio * ||rhs||`) for zero drift and zero hysteresis.

### 5.1 `"namd"` Configuration Object (`src/util/namd/atomic_following_transport.h`)

Can be nested inside `"title": "namd_session"`, `"title": "namd_config"`, `"title": "load_ref"`, or `"title": "save_ref"`.

| Key | Type | Default | Allowed Values / Bounds | Description |
| :--- | :--- | :--- | :--- | :--- |
| `enabled` | `bool` | `true` (when block present) | `true` / `false` | Master switch for multi-step atom-following warm-start predictors. |
| `transport` | `string` | `"atom_following"` | `"atom_following"` (alias `"atomic_following"`) | Enforces **Atomic-Following Orbital Transfer (`load_ref` with `continue_geom: false`, 原子随动轨道传递)**. Any other value throws `std::invalid_argument`. |
| `allow_cross_overlap` | `bool` | `false` | `false` ONLY | Setting `true` immediately throws `std::invalid_argument` (hard guard prohibiting fixed-geometry `MixedBasis<OverlapBatch>` / `intor_cross`). |
| `orbital_predictor` | `string` | `"cayley"` | `"cayley"` (alias `"aligned_tangent"`), `"polar_linear"`, `"one_step"` | Multi-step block-Procrustes Cayley Grassmann MO extrapolation (`"cayley"`), polar-orthogonalized linear extrapolation (`"polar_linear"`), or 1-step atomic-following Löwdin (`"one_step"`). |
| `extrapolation_scheme` | `string` | `"aspc"` | `"aspc"`, `"lagrange"` | Extrapolation weight scheme: Kolafa ASPC (`"aspc"`, recommended for time-reversible stability) or polynomial Lagrange (`"lagrange"`). |
| `history_length` | `int` | `3` | `[1, 4]` | Number of prior trajectory frames retained for orbital/CI extrapolation. |
| `sigma_min_thresh` | `double` | `0.90` | `(0, 1)` | Minimum block-Procrustes singular value across closed/active/virtual subspaces; automatically falls back to safe 1-step atomic-following Löwdin if violated (e.g. near conical intersections or large hops). |
| `xms_perm_thresh` | `double` | `0.95` | `(0.5, 1)` | Minimum signed-permutation overlap confirming SS-SR XMS state continuity before transporting amplitudes. |
| `cayley_max_norm` | `double` | `1.0` | `> 0` | Maximum Frobenius norm $\|K_{\text{pred}}\|_F$ permitted for Cayley generator before falling back to 1-step transfer. |
| `overlap_thresh` | `double` | `1.0e-8` | `> 0` | Eigenvalue retention threshold for same-geometry $S(\mathbf{R})^{-1/2}$. |
| `orth_reorth_thresh` | `double` | `1.0e-11` | `> 0` | Threshold triggering same-geometry Löwdin re-orthonormalization of predicted MOs. |
| `ci_predictor` | `string` | `"givens_extrap"` | `"off"`, `"givens_one_step"`, `"givens_extrap"` | Active-orbital Givens rotation CI vector transport (`"givens_extrap"` includes multi-step Procrustes state extrapolation). |
| `amplitude_predictor` | `string` | `"physical_two_step"` | `"off"`, `"physical_one_step"`, `"physical_two_step"` | Zero-allocation BLAS-3 physical PT2 $T$/$\Lambda$ amplitude transport (automatically skips `aibj` when `aibj_schur` is active). |
| `z_predictor` | `string` | `"transport_two_step"` | `"off"`, `"transport_one_step"`, `"transport_two_step"` | Orbital + CI Z-CASSCF initial-guess transport across consecutive trajectory steps. |
| `bfgs_warmstart` | `bool` | `true` | `true` / `false` | Transports CASSCF BFGS curvature pairs when `optimizer_model: "so_sci_lbfgs"` is used. |
| `residual_gate` | `string` | `"strict_fp64"` | `"strict_fp64"` | Enforces strict FP64 initial-residual verification before accepting any transported guess. |
| `residual_accept_ratio` | `double` | `0.85` | `(0, 1]` | Requires $\|r_{\text{warm}}\| < \text{ratio} \cdot \|\text{rhs}\|$ before committing a transported PT2/Z guess; otherwise falls back to cold guess seamlessly. |
| `flop_guard_ratio` | `double` | `1.5` | `>= 0.0` | Maximum rotation-to-iteration FLOP ratio (`F_rot / F_iter_est`) for selecting which amplitude sectors to transport. |
| `min_pt2_iter_gf` | `double` | `0.15` | `>= 0.0` | Roofline latency floor (GFLOP per PT2 iteration) below which amplitude transport is skipped to avoid overhead on tiny molecules. |
| `denom_reg_min` | `double` | `1.0e-3` | `> 0` | Near-intruder denominator regularization (applied strictly to initial guesses, never to exact equations). |
| `max_amplitude_history_mb` | `int64` | `2048` | `>= 0` | Memory cap (MiB) on persistent worker-owned physical amplitude history. |
| `enforce_live_bytes_zero` | `bool` | `true` | `true` / `false` | Asserts `rma_scratch::live_bytes() == 0` at every trajectory step boundary (guarantees zero memory leakage over long trajectories). |
| `history_file` | `string` | `""` | file path or `""` | Optional binary sidecar file persisting multi-step NAMD history across separate process invocations (`load_ref` / `save_ref`). |
| `verbose` | `bool` | `true` | `true` / `false` | Prints per-step `NAMD_STEP` telemetry (`predictor`, `sigma_min_*`, `mo_orth_err`, `cross_ovlp_calls`, `live_bytes`). |

### 5.2 Top-Level NAMD Blocks (`namd_session`, `namd_config`, `load_ref`, `save_ref`, `namd_self_test`)

1. **`"title": "namd_session"`** (Persistent in-memory multi-geometry session keeping MPI, MKL, CSF tables, V2 plans, and scratch pools hot across steps):
   - `molecule_template` (object, **required**): Standard BAGEL `"molecule"` block (its `"geometry"` is replaced per step).
   - `method_template` (object) or `methods_template` (array of method objects): Executed at every step (at least one **required**).
   - `steps` (array of step objects): Explicit frames `{ "step": int, "dt_fs": double, "geometry": [...], "method": <optional per-step override, e.g. after surface hop> }`.
   - `xyz_file` (string): Alternative to `steps` — reads a standard multi-frame `.xyz` trajectory (Angstrom), with optional `start_step` (default `0`), `stride` (default `1`), `max_steps` (default `0` = all frames).
   - `dt_fs` (double, default `0.5`): Default nuclear time step in femtoseconds.
   - `export_prefix` (string, default `""`): Copies `ENERGY.out`, `FORCE_<i>.out`, `NACME_<i>_<j>.out` to `<export_prefix>_step<k>_*` after each step.
   - `cold_start_each_step` (bool, default `false`): Diagnostic baseline mode resetting history at every step.
   - `cold_start_use_seed_ref` (bool, default `true`): When `cold_start_each_step: true`, optionally re-seeds each step from a prior `load_ref` via atomic-following Löwdin.
   - `namd` (object, optional): Any keys from Section 5.1.
2. **`"title": "namd_config"`**: Configures process-scoped NAMD context for multi-block JSON inputs using consecutive `"molecule"` blocks (`dt_fs` optional on `"molecule"`, default `0.5`).
3. **`"title": "load_ref"`** & **`"title": "save_ref"`** (Single-invocation external MD driver workflow, e.g. SHARC / Newton-X / PySurf):
   - `file` (string, default `"reference"`): Archive basename.
   - `continue_geom` (bool, set `false` for cross-geometry step): Triggers strict **Atomic-Following Orbital Transfer (`load_ref` with `continue_geom: false`, 原子随动轨道传递)**.
   - `load_namd_history` / `save_namd_history` (bool, default `false`) or nested `"namd"` object: Loads/saves sidecar `<file>.namd_history` (or `namd.history_file`) for multi-step Cayley/ASPC extrapolation across separate BAGEL invocations.
   - `dt_fs` (double, default `0.5`): Step size passed to predictor on `load_ref`.
4. **`"title": "namd_self_test"`**: Runs built-in unit self-test verifying `cross_ovlp_calls == 0`, 3rd-order Cayley MO extrapolation accuracy, 4-index amplitude rotation invariance, and `sigma_min` guard (optional `"basis"`, default `"sto-3g"`).

---

## 6. Threading & Environment Variable Policy

Only standard OpenMP / MKL runtime variables are used:

```bash
export OMP_NUM_THREADS=16
export MKL_NUM_THREADS=16
export OMP_DYNAMIC=FALSE
export MKL_DYNAMIC=FALSE
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OMP_STACKSIZE=1G
export OMP_MAX_ACTIVE_LEVELS=2
```

- **Zero `BAGEL_*` environment variables** are read anywhere in `src/`.
- **Zero `LD_PRELOAD` libraries** are required; the scratch pool and anonymous THP allocator are compiled directly into `libbagel.so.0`.
- **Single OpenMP runtime**: On GCC + Intel MKL toolchains, link with `-Wl,--as-needed` (handled automatically by `scripts/build_local.sh`) so only `libiomp5.so` is loaded and `libgomp.so.1` is absent.
- **NUMA binding guidance**: When running on multi-socket nodes with core counts fitting inside one socket (e.g. `4–32 cores` on a 32-core socket), pin to a single socket (`numactl --physcpubind=<socket_cpus> --membind=<socket>`) to eliminate inter-socket bandwidth contention. When spanning two sockets, balance threads evenly across sockets with `numactl --interleave=all`.
