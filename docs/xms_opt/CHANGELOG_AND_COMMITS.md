# Release Notes (`v1.0.0`) & Wave 1–6 Commit History

> **Post-`v1.0.0` Changes**: All features, fixes, and research studies added after `tag: v1.0.0` (`3929227da`, 2026-12-18) are documented separately in **[CHANGELOG_POST_V1.md](CHANGELOG_POST_V1.md)**. See also the full documentation catalog ([README.md](README.md)) and chronological evolution timeline ([TIMELINE.md](TIMELINE.md)).

---

## GitHub Release Summary: `v1.0.0`

**`v1.0.0`** packages six waves of exact, universal CPU acceleration for **BAGEL 1.2.0** SS-SR XMS-CASPT2 (`E`, `F`, full `NACME`, `SPEC` transition dipoles) and consecutive-step atom-following `NAMD`.

### Highlights
- **Exact mathematical equivalence** to upstream BAGEL 1.2.0 (`main @ 72f14df`): zero integral/amplitude truncations, `|dE_pt2| <= 1e-9 Eh`, `|dF| <= 5e-8 Eh/a0`, `|dN| <= 1.4e-7`, `|dTDM| == 0.0`, and explicit final `Z_TRUE_RESIDUAL <= zthresh`.
- **Pure JSON configuration**: zero non-OMP `BAGEL_*` environment variables, zero `LD_PRELOAD` wrappers.
- **Strict Atomic-Following Orbital Transfer (`load_ref` with `continue_geom: false`, 原子随动轨道传递)**: zero cross-geometry AO overlaps (`allow_cross_overlap: false`, `cross_ovlp_calls == 0`).
- **Universal multi-system speedups**:
  - `Oxazole | SA8-CAS(12,10)-XMSCASPT2 / aug-cc-pvdz (DF:aug-cc-pvdz-jkfit)` (`32 cores` 1S): **`12.14 s` (`E+F`)**, **`15.85 s` (`E+F+N`)**, **`18.46 s` (`SPEC4`)** — `14.1×` faster than Wave 1 (`feat/xms-caspt2-opt`) and resolves upstream `main` OOM on 64 GiB nodes (`8.5–8.9 GiB` peak RSS).
  - `trans-Stilbene | SA5-CAS(10,10)-XMSCASPT2 / cc-pvdz (DF:cc-pvdz-jkfit)` (`32 cores` 1S): **`37.72 s` (`E+F`)**, **`49.64 s` (`E+F+N`)**.
  - `trans-Stilbene | SA2-CAS(6,6)-XMSCASPT2 / cc-pvtz (DF:cc-pvtz-jkfit)` (`32 cores` 1S): **`73.38 s` (`E+F`)**, **`93.28 s` (`E+F+N`)** (`3.74×` vs `feat/general-opt`).
  - `TPE | SA2-CAS(8,8)-XMSCASPT2 / aug-cc-pvdz (DF:aug-cc-pvdz-jkfit)` (`778` AOs, `32 cores` 1S): **`887.86 s` (`E+F`)**, with `PT2_Den` accelerated **`6.08×`** (`67.10 -> 11.03 s`).
  - Consecutive-step `namd_session` (`cayley_full`, `zthresh = 1e-10`): strictly fastest mode across Fulvene (`1.89 s/step`), Oxazole SA8 (`14.59 s/step`), and trans-Stilbene SA5 (`43.78 s/step`) with zero-hysteresis closure.

---

## Branch & Annotated Tag Lineage

The commit history from upstream BAGEL 1.2.0 (`main`) to `v1.0.0` is strictly linear, preserving all 65 atomic engineering commits without squashing:

```text
72f14df  main                      (Upstream BAGEL 1.2.0 baseline)
  │
  ├─► e6559d4  feat/xms-caspt2-opt      [tag: v0.1.0-wave1]  (7 commits: V2 codegen, lazy denom, Native CSF, DF-CASSCF, pure JSON)
  ├─► 46e2d14  feat/general-opt         [tag: v0.2.0-wave2]  (+5 commits: local RMA, 2-level state parallelism, algebraic pruning)
  ├─► 1d2ae57  feat/wave3-opt           [tag: v0.4.0-wave4]  (+25 commits: PackedWhitenedDF, CsfRelaxedCISchur, aibj_schur, GCRO Z, silent CI log)
  ├─► 1164a32  feat/wave5-universal     [tag: v0.5.0-wave5]  (+17 commits: A1 orth_residual, fast BLAS-3 density/deci, batched GradInt, namd_session)
  ├─► 8f56344  feat/wave6-universal-opt [tag: v0.6.0-wave6]  (+11 commits: Block-LinearRM lambda_batch, Block-FGMRES Z, direct4 P2, NAMD tuning)
  └─► HEAD     release/v1.0.0           [tag: v1.0.0]        (+docs, JSON manual, benchmarks, changelog, validated examples; 0 C++ diffs vs 8f56344)
```

---

## Complete Wave 1–6 Commit Index (65 Core Commits, `main..8f56344`)

### Wave 1 — Foundation: V2 Auto-Codegen, Lazy Denom, Native CSF, DF-CASSCF & Pure JSON (`72f14df..e6559d4`, `v0.1.0-wave1`)
| Commit | Summary |
| :--- | :--- |
| `2b85437` | `fci & native_csf: add direct 4-RDM, bra-batching, RMA parallelization, and singlet CSF backend` |
| `d28dc60` | `smith: add Phase 1/2 V2 codegen kernels, ORTHO_DENOM_LAZY, and fused PT2/dshift solvers` |
| `1af100a` | `casscf_opt: add packed_whitened DF, SO-SCI L-BFGS, exact_batched denom, and df_cached Z-CASSCF` |
| `c8bc158` | `tools & docs: add rma_scratch_pool, CSF table generator, V2 DAG pass, build scripts, and README` |
| `5bc7ca3` | `config: migrate all optimization and RMA scratch controls to JSON input (zero non-OMP env vars)` |
| `bfc23a9` | `portability: use canonical '<' in OpenMP loop in density_four_kernels.inc (GCC 8 / OpenMP 4.5)` |
| `e6559d4` | `build: pass -Wl,--as-needed to prevent dual libgomp+libiomp5 OpenMP runtime conflict on GCC/RHEL` |

### Wave 2 — General Multi-Module Parallelism & Algebraic Pruning (`e6559d4..46e2d14`, `v0.2.0-wave2`)
| Commit | Summary |
| :--- | :--- |
| `dd1e566` | `fix(casopt) & perf(casscf): fix ca denominator race, promote full orbital_ah+df_projected defaults, add cached batched multi-root NativeCSF sigma` |
| `8425f77` | `perf(smith): diagonal weights.three, nocider pruning, CSF rdm4 propagation, exact orthogonal T1 norm` |
| `093e708` | `feat(parallel): local single-world-rank RMA/MPI backend and 2-level OpenMP/MKL thread budget` |
| `8f247f3` | `perf(caspt2): parallelize Denom_SSSR, dshift, deci, direct4, CSF CI contraction, and SS-SR PT2/Heff` |
| `46e2d14` | `chore(defaults): keep csf_sigma_batch opt-in for L3 locality, install all basis JSONs, update README` |

### Waves 3–4 — Coupled CI Schur, Exact `aibj` Schur, Factored Contractions, GCRO Z-CASSCF & Hardening (`46e2d14..1d2ae57`, `v0.4.0-wave4`)
| Commit | Summary |
| :--- | :--- |
| `d462eb7` | `Wave 3.0 hardening: P0/P1 concurrency, dynamic memory budgets, orthogonal/V2/RMA safety` |
| `dc6e991` | `Wave 3 CASSCF/RDM Checkpoint 1: active-orbital CI guess transport, RDM34F ket cache, Denom LPT` |
| `cdd0aa5` | `Wave 3 SMITH/dshift: exact low-rank dshift factorization, state-parallel PT2_Density, DeciTCache, P1-5` |
| `87c8205` | `Wave 3 Z-CASSCF/grad: direct occupied-column Z build, Krylov recycling, cached/direct-tiled Yrs` |
| `598b704` | `Wave 3 CASSCF/RDM Checkpoint 2: L3-resident team-parallel CSF sigma, matrix-free CsfRelaxedCISchur, basin-safe auto/adaptive_micro` |
| `bb5fe9e` | `Fix MSCASPT2.cc anonymous-namespace Tensor/MultiTensor using aliases` |
| `7430451` | `Wave 3 PT2 Phase 2: state-parallel mixed lambda source, W-orthonormal Krylov recycling, exact aibj Schur elimination` |
| `366aa35` | `fix(casopt,smith): guard nact==0 reference_prop and basin-lock auto coupled Schur` |
| `b0603fb` | `fix(smith): residual-shifted lambda Krylov recycling, Schur grad stopping margin, and nact==0 solve guard` |
| `c9b2520` | `fix(smith): condition-aware e1..e3 bound in dshift check mode` |
| `e0c9ec3` | `fix(smith): unit-norm RHS scaling for residual-shifted lambda Krylov recycling` |
| `d31016a` | `Wave 4 CASSCF/RDM: fix CsfRelaxedCISchur RMS gate, cached DiagonalPlan, team-parallel dsyrk rdm12, giant-GEMM micro-Hessian, canonical dsyevd Denom_SSSR` |
| `cfef07a` | `Wave 4 PT2/RMA: zero-copy recycle capture, Schur dead-step elimination, zero-temp V2 sourceq, compact no-aibj tensors, auto RMA pool` |
| `9c2da27` | `smith(wave4): exact Hermitian-adjoint factored SS-SR deci/CSF contraction and lock-free direct aibj Den1` |
| `8352393` | `grad(wave4): KH reuse, L2/L3 fused Z-CASSCF kernels, GCRO Harmonic-Ritz deflation, and direct Yrs BLAS-3` |
| `3e82372` | `fix(smith): skip inactive LinearSpec in run_linear_step before touching compact no-aibj tensors` |
| `eeddbff` | `grad_zopt: decouple CPCASSCF civector_ from reused fci_->cc_ and restore compressed det_` |
| `622a1bd` | `grad_zopt: qualify this->civector.reset() in CPCASSCFSharedContext::reset_ref` |
| `de8abde` | `casscf_rdm: fix CsfRelaxedCISchur endgame/cost gate and eliminate csf_sigma L3 thrash & mmap churn` |
| `a2d1ce0` | `grad_zopt: flat BLAS-2/3 GCRO ZSubspaceCache, L3-hot NativeZAction & orb_tmp01, and rel_drop<0.95 Det gate` |
| `8f50fb6` | `casscf_rdm: suppress intermediate CASSCF CI vector dumps into casscf.log (print converged step only)` |
| `9bb3ebc` | `hardener: scale canonical DIAG_FOCK tol by max_diag and reclaim pooled RMA scratch on ENOSPC` |
| `97d4625` | `casscf_rdm: auto-size PackedWhitenedDF budget from cgroup/RAM headroom (4-16 GiB) when memory_mib unset` |
| `1d2ae57` | `casscf_rdm: fix GCC 8 LP64 size_t template deduction in PackedWhitenedDF auto budget` |

### Wave 5 — Pure-Orthogonal `A1` Residual, Direct BLAS-3 Density/Deci, Batched `GradInt` & Atom-Following `namd_session` (`1d2ae57..1164a32`, `v0.5.0-wave5`)
| Commit | Summary |
| :--- | :--- |
| `4a00a09` | `casscf_rdm(wave5a): A2 canonical 3-pair diag-only RDM4F + K_N tournament, giant-DGEMM Term-2 K, A3 post-semicanon Givens audit, Denom rank metadata, and NAMD hooks` |
| `2103214` | `grad_zopt(wave5a): fused NativeZAction CSR reduction, flat QR FGMRES, multi-target GradInt batching, and NAMD Z-CASSCF hooks` |
| `114e6b1` | `hardener(wave5a): universal memory residency, anon+THP RMA pool, V2 plan cache + persistent OMP, Denom retained meta, Heff<->deci3 hook, and NAMD PT2 hooks` |
| `7b3df58` | `namd_opt(wave5a): strict atom-following Cayley MO/CI/PT2/Z/BFGS warm-start, persistent namd_session, and namd_self_test` |
| `8e6234b` | `dshift_smith(wave5a): zero-temp BLAS-3 density1/2/deci2/3 + Heff<->DeciTCache fusion, unified 8-sector dshift, pre-transposed direct4, and SB=8 CI_contr` |
| `f718e3f` | `casscf_rdm(wave5b): L3-resident min(nstate,8)-lane SIMD fused csf_sigma SpMM, uint32 CSR offsets, parallel Table load, and A2 target-ket 1/2/3-RDM` |
| `6a2488d` | `grad_zopt(wave5a): fix vnuc Matrix pointer type in contract_gradient_batch` |
| `0aaa5c7` | `dshift_smith(wave5c): StateRdmCache reuse, A2 canonical 3-pair hi-outer CI_contr & direct4, and fused direct4+CI_contr` |
| `ce1332a` | `namd_opt(wave5a): bind step_geom as shared_ptr<const Geometry> for run_method_block` |
| `30c22be` | `hardener(wave5b): A1 exact pure-orthogonal inter-sector PT2 residual + Schur complement` |
| `59439b3` | `namd_opt(wave5a): relax inter-step swap_smin bound in namd_self_test and assert sigma_min_guard` |
| `abc4030` | `hardener(wave5a): add unconditional trailing single barrier in persistent OMP steps to fix cross-step sh race` |
| `9e83570` | `hardener(wave5a): handle inactive guarded OpaqueExec (case 6) in persistent OMP step dispatch` |
| `357c99b` | `dshift_smith(wave5a): key DeciTCache on ciwfn instead of SMITH_Info so Target 1 hits cache` |
| `89cdb60` | `namd_opt(wave5a): normalize basis path basename and verify per-atom shells for cross-host archive portability` |
| `30b0967` | `namd_opt(wave5a): pass non-empty inputs to RMAWindow::visit_local and guard allocated() in divide_ortho_by_denom_guarded` |
| `bcea548` | `hardener(wave5a): use per-thread RAII mkl_set_num_threads_local(1) in TaskQueue::compute to prevent global MKL thread clobber` |
| `1164a32` | `namd_opt(wave5a): cache per-step SameGeomMetric so Overlap/dsyev runs once serially before PT2` |

### Wave 6 — Multi-RHS Block-LinearRM & Block-FGMRES, Direct4 Phase-2 BLAS-3 & Tightened NAMD (`1164a32..8f56344`, `v0.6.0-wave6`)
| Commit | Summary |
| :--- | :--- |
| `5e84b5f` | `casscf_rdm(wave6): scale-invariant basin_locked, contraction-rate CSF Schur cost model, adaptive early-macro FCI thresh, z_batch config` |
| `fb7cbee` | `namd_opt(wave6): residual_accept_ratio 0.85, roofline latency floor, auto aibj_schur skip, zero-alloc local pack/unpack, 2-step-first gates & O_xms/Z alignment caches` |
| `391e64f` | `hardener(wave6): orth_residual_verify_cond, spectator zero-weight skip, multi-RHS A1 Block-LinearRM precompute_lambda_batch, fast_density_deci check config` |
| `1c0c29c` | `grad_zopt(wave6): multi-lane L=1..8 NativeZAction, batched DF orbital/gzcore/Yrs+Y5 fusion, Block-FGMRES CPCASSCF::solve_batch, 3-phase GradEval::compute_batch` |
| `d423d18` | `dshift_smith(wave6): fused single-pass den1+vden1, exact direct4 Phase-2 BLAS-3 kernel, zero-weight spectator skip, fast_density_deci check` |
| `0adfd31` | `grad_zopt(wave6): tighten z_batch=check internal solve tol to min(thresh, 1e-12) for conditioned H_Z` |
| `b74ca0f` | `hardener(wave6): upgrade lambda_batch solve_state_batch to exact Block-LinearRM with orthonormal C, unmodified Sigma, dsyev Gram solve & high-cond true-residual check` |
| `53569f1` | `casscf_rdm(wave6): default adaptive_fci_thresh=false (opt-in with tight 1e-6 cap) after SA8 Oxazole regression` |
| `99f6aae` | `grad_zopt(wave6): tighten native CSF z_batch=check internal tol to min(thresh, 1e-13) and match 1e-14 deflation cutoff` |
| `cde3e6c` | `hardener(wave6): align lambda_batch conv_thresh with sequential solve and guard auto mode on cond(S)*thresh > 100` |
| `8f56344` | `casscf_rdm(wave6): exact quadratic n_schur_est [1..3], deceleration-aware rho_eff, and 2*thresh endgame gate to eliminate linear-creep CSF Schur skips` |

---

## Scope & Known Boundaries

- **Native Singlet CSF (`ci_basis: "csf"`)**: Supports real singlet (`nspin = 0`), multistate (`nstate >= 2`, `ms = true`, `xms = true`), non-hyperfine calculations on 1 MPI rank (`BGCSF01` format). Open-shell or small active spaces (`CAS(6,6)` and below) should use standard `"ci_basis": "default"` (determinant path, which also receives full V2 codegen, `A1` `orth_residual`, `aibj_schur`, `lambda_batch`, `fast_density_deci`, `Block-FGMRES`, and `GradInt` batching).
- **Analytic XMS-CASPT2 Gradients & NACME**: Require `smith.nfrozenvirt = 0` for `CPCASSCF` (enforced with an explicit `std::invalid_argument`).
- **Multi-Rank MPI**: `local_rma` and single-rank two-level `state_parallel` automatically deactivate cleanly when `world_size > 1`; multi-target `GradEval::compute_batch` falls back cleanly to sequential target execution when `mpi__->size() > 1`, DKH, or finite-nucleus integrals are enabled.
- **Unimplemented Option Guard**: `casscf_opt.optimizer_model = "riemannian_lbfgs"` is explicitly rejected at JSON parse time.
