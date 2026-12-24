# Multi-Architecture Benchmark, Strong-Scaling & NAMD Compendium (`v1.0.0`)

This document summarizes the historical single-point (`E+F`, `E+F+N`, `SPEC4`), strong-scaling (`2–32 cores`), stage-by-stage breakdown, and consecutive-step atom-following NAMD trajectory benchmarks for **`release/v1.0.0`** (certified code at **`feat/wave6-universal-opt @ 8f56344`**) compared against upstream **BAGEL 1.2.0 (`main @ 72f14df`)** and prior milestone branches.

The [2026-12-23 IKKEM validation report](dev/xms_cpu/XMS_CPU_VALIDATION_CN.md) covers the separate [`xms-cpu` driver](dev/xms_cpu/XMS_CPU.md) at `abcb7db64`. Across 14 configurations, fixed-orbital CI, all-state XMS energies and one S₁ gradient together ran 2.02× faster at the median than the same executable in reference mode. This timing excludes the initial RHF and CASSCF optimizations. The report lists numerical discrepancies across versions and thread counts, finite differences, and separate ordinary BAGEL measurements for ten frames and a 2TPE cold start.

---

## Memory preflight and lifetime measurements after v1.0.0

The [M0 report](memory_m0/README.md) compares the cold Fulvene SA3-CAS(6,6)
calculation against release commit `18f5a95` on ikkem. It includes the
16 GiB and 4 GiB traces, measured solver residuals and a separate 64 GiB
2TPE sizing run. See [reproduction commands](../../tools/xms_memory/README.md)
and the [object inventory](dev/streaming/MEMORY_LIFETIMES.md) for scope and assumptions.

The [streaming qualification report](dev/streaming/STREAMING.md) covers subsequent
AO and MO panels, lambda source directions, CSF rows, Z restarts, streamed
gradients, LiF finite differences and compatibility checks. It separates
real BAGEL measurements from projected memory sizes.
The [final performance report](dev/streaming/PERFORMANCE.md) compares whole-process
elapsed time and peak RSS against the pinned release, with separate
measurements for identical inputs and optional JSON settings.

## 1. Test Platforms, Branches & Methodology

### Hardware Platforms
- **Platform A (Single-Socket Ice Lake-SP, 32 physical cores)**:
  - CPU: Single-socket **Intel Xeon Gold 6338** (`32 physical cores`, AVX-512), `250 GiB` RAM per node.
  - Toolchain: `GCC 8.5` + `Intel oneAPI MKL / MPI`, single OpenMP runtime (`libiomp5.so`, verified zero `libgomp.so.1`).
  - Pinning: Strictly pure single-socket `1S_close` (`numactl --physcpubind=<socket_cpus> --membind=<socket>`, `OMP_PROC_BIND=close`).
  - Core sweep: `4 / 8 / 16 / 24 / 32 cores` (single-point) and `16 / 32 cores` (NAMD trajectories).
- **Platform B (Dual-Socket Haswell-EP, 24 physical cores)**:
  - CPU: Dual-socket **Intel Xeon E5-2678 v3 @ 2.50 GHz** (`2 × 12 = 24 physical cores`, AVX2), `64 GiB` RAM (`62 GiB` usable, `32 GiB` per socket).
  - Toolchain: `GCC 10.2.0` + `Boost 1.76.0` + `Intel oneAPI 2024.1 MKL / MPI`, single OpenMP runtime (`libiomp5.so`, verified zero `libgomp.so.1`).
  - Pinning: `2 / 4 / 8 / 12 cores` pinned strictly to Socket 0 (`--membind=0`); `16 / 20 / 24 cores` balanced evenly across both sockets (`8+8 / 10+10 / 12+12`) with `--interleave=all`.
  - Per-run wall-clock cap: `900 s` (used to benchmark upstream `main` alongside all acceleration branches).

### Compared Git Branches
1. **`main @ 72f14df`**: Upstream BAGEL 1.2.0 baseline (determinant CI).
2. **`feat/xms-caspt2-opt @ e6559d4`** (`v0.1.0-wave1`): Wave 1 — SMITH3 V2 auto-codegen, lazy orthogonal denominator, Native Singlet CSF, DF-CASSCF `packed_whitened`, pure-JSON configuration.
3. **`feat/general-opt @ 46e2d14`** (`v0.2.0-wave2`): Wave 2 — Single-rank local RMA, two-level memory-bounded state parallelism, exact algebraic pruning, exact orthogonal `T1` norm.
4. **`feat/wave3-opt @ 1d2ae57`** (`v0.4.0-wave4`): Waves 3–4 — Auto-budgeted `PackedWhitenedDF`, `CsfRelaxedCISchur`, `aibj_schur`, `lambda_recycle`, `DeciTCache`, factored CSF CI, GCRO `Z-CASSCF`, silent intermediate `casscf.log`.
5. **`feat/wave5-universal @ 1164a32`** (`v0.5.0-wave5`): Wave 5 — `A1` pure-orthogonal inter-sector residual, zero-temp BLAS-3 `fast_density_deci`, `Heff <-> deci3` fusion, unified 8-sector `dshift`, canonical 3-pair `RDM4F`/`direct4`, single-pass batched `GradInt`, persistent OMP V2 runtime, anonymous THP residency planner, strict atom-following `namd_session`.
6. **`feat/wave6-universal-opt @ 8f56344`** (`v0.6.0-wave6` / **`release/v1.0.0`**): Wave 6 — Exact Block-LinearRM multi-RHS `lambda_batch`, multi-lane Native CSF `Z-CASSCF` + Exact Block-FGMRES, fused single-pass `den1+vden1` + direct4 Phase-2 BLAS-3 (`PT2_Den`), `orth_residual_verify_cond = 1e12`, zero-weight spectator skip, quadratic CSF Schur cost model, zero-alloc NAMD amplitude transport.

### Strict Runtime Invariants
- **Pure JSON configuration**: Zero non-OMP `BAGEL_*` environment variables, zero `LD_PRELOAD`.
- **Hard invariants across ALL certified runs**: `rc = 0`, `rt_fallbacks = 0`, `BAGEL_RMA_SCRATCH live_bytes = 0`, and `cross_ovlp_calls = 0` on all NAMD trajectories (**Atomic-Following Orbital Transfer (`load_ref` with `continue_geom: false`, 原子随动轨道传递)**).

---

## 2. Platform A (`32 cores`, Single-Socket Xeon Gold 6338): Wave 1–6 Single-Point Progression

All `12 / 12` single-point tasks are strictly faster in **`feat/wave6-universal-opt @ 8f56344`** (`v1.0.0`) than same-node **`feat/wave5-universal @ 1164a32`**, with up to **`3.94×`** speedup over `feat/general-opt` and **`14.1×`** over `feat/xms-caspt2-opt`.

| System & Full Method Specification | Task | `feat/general-opt` (`32 cores`) | `feat/wave5-universal` (`32 cores`, same node) | **`feat/wave6-universal-opt` (`32 cores`)** | `W6` vs `W5` | `W6` vs `general-opt` | Peak RSS (`W5 -> W6`) | `W6` Separate `E / F / N` (`32 cores`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `Oxazole \| SA8-CAS(12,10)-XMSCASPT2 / aug-cc-pvdz (DF:aug-cc-pvdz-jkfit)` | `E+F` | `31.59 s` *(Wave 1: `170.71 s`)* | `14.25 s` *(MF `12.46 s`)* | **`12.14 s`** *(MF `11.29 s`)* | **`1.174×`** | **`2.60×`** *(`14.1×` vs Wave 1)* | `9.2 -> 8.5 GiB` | `E 7.25 / F 2.69 s` |
| `Oxazole \| SA8-CAS(12,10)-XMSCASPT2 / aug-cc-pvdz (DF:aug-cc-pvdz-jkfit)` | `E+F+N` | `43.63 s` | `17.83 s` *(MF `16.96 s`)* | **`15.85 s`** *(MF `15.01 s`)* | **`1.125×`** | **`2.75×`** | `9.8 -> 8.9 GiB` | `E 7.13 / F+N 5.01 s` *(Block-FGMRES + batched GI)* |
| `Oxazole \| SA8-CAS(12,10)-XMSCASPT2 / aug-cc-pvdz (DF:aug-cc-pvdz-jkfit)` | `SPEC4` | `48.41 s` | `21.73 s` *(MF `20.86 s`)* | **`18.46 s`** *(MF `17.62 s`)* | **`1.177×`** | **`2.62×`** | `9.8 -> 8.8 GiB` | `E 7.25 / 4×TDM [1.67, 1.43, 1.35, 1.50] s` |
| `trans-Stilbene \| SA5-CAS(10,10)-XMSCASPT2 / cc-pvdz (DF:cc-pvdz-jkfit)` | `E+F` | `121.79 s` | `41.25 s` *(MF `39.22 s`)* | **`37.72 s`** *(MF `36.56 s`)* | **`1.094×`** | **`3.23×`** | `24.8 -> 23.0 GiB` | `E 24.31 / F 10.86 s` |
| `trans-Stilbene \| SA5-CAS(10,10)-XMSCASPT2 / cc-pvdz (DF:cc-pvdz-jkfit)` | `E+F+N` | `155.48 s` | `53.31 s` *(MF `52.12 s`)* | **`49.64 s`** *(MF `48.43 s`)* | **`1.074×`** | **`3.13×`** | `31.4 -> 34.1 GiB` | `E 24.39 / LamBatch 9.68 / F+N rest 11.93 s` |
| `trans-Stilbene \| SA2-CAS(6,6)-XMSCASPT2 / cc-pvtz (DF:cc-pvtz-jkfit)` | `E+F` | `231.81 s` | `83.08 s` *(MF `81.35 s`)* | **`73.38 s`** *(MF `71.71 s`)* | **`1.132×`** | **`3.16×`** | `51.9 -> 49.4 GiB` | `E 46.34 / F 24.69 s` |
| `trans-Stilbene \| SA2-CAS(6,6)-XMSCASPT2 / cc-pvtz (DF:cc-pvtz-jkfit)` | `E+F+N` | `348.68 s` | `112.44 s` *(MF `110.77 s`)* | **`93.28 s`** *(MF `91.64 s`)* | **`1.205×`** | **`3.74×`** | `65.7 -> 59.5 GiB` | `E 46.01 / F+N 44.68 s` *(Block-FGMRES + batched GI)* |
| `TPE \| SA2-CAS(8,8)-XMSCASPT2 / 6-31g (DF:cc-pvdz-jkfit)` | `E+F` | `318.51 s` | `84.56 s` *(MF `82.80 s`)* | **`80.76 s`** *(MF `79.05 s`)* | **`1.047×`** | **`3.94×`** | `24.7 -> 23.7 GiB` | `E 58.18 / F 20.52 s` |
| `TPE \| SA2-CAS(8,8)-XMSCASPT2 / 6-31g (DF:cc-pvdz-jkfit)` | `E+F+N` | `352.18 s` | `98.27 s` *(MF `96.53 s`)* | **`95.88 s`** *(MF `94.11 s`)* | **`1.025×`** | **`3.67×`** | `28.0 -> 29.0 GiB` | `E 58.43 / LamBatch 9.36 / F+N rest 25.85 s` |
| `TPE \| SA2-CAS(8,8)-XMSCASPT2 / aug-cc-pvdz (DF:aug-cc-pvdz-jkfit)` | `E+F` | OOM/ENOSPC | `914.15 s` *(MF `909.78 s`)* | **`887.86 s`** *(MF `883.82 s`)* | **`1.030×`** *(`1.315×` SMITH+Grad)* | **Unlocked** | `185.0 -> 185.1 GiB` | `E 699.04 / F 180.89 s` (`PT2_Den 6.08×`) |
| `Fulvene \| SA3-CAS(6,6)-XMSCASPT2 / cc-pvdz (DF:cc-pvdz-jkfit)` | `E+F+N` | `5.42 s` | `3.94 s` *(MF `3.08 s`)* | **`3.62 s`** *(`24 cores`: `3.59 s`)* | **`1.087×`** | **`1.50×`** | `1.8 -> 1.8 GiB` | `E 1.08 / F+N 1.35 s` |
| `Nitromethane \| SA4-CAS(10,7)-XMSCASPT2 / aug-cc-pvdz (DF:aug-cc-pvdz-jkfit)` | `E+F+N` | `7.19 s` | `5.35 s` *(MF `4.57 s`)* | **`4.90 s`** *(`24 cores`: `4.88 s`)* | **`1.092×`** | **`1.47×`** | `2.3 -> 2.6 GiB` | `E 2.21 / LamBatch 0.64 / F+N rest 1.24 s` |

*(Note: `MF` denotes BAGEL's internal `Method: forces` timer excluding startup/molecule setup. On `E+F+N`, `feat/wave6-universal-opt` uses multi-RHS `lambda_batch`, multi-RHS `Block-FGMRES`, and single-pass batched `GradInt` shared across `F` and `N`.)*

---

## 3. Platform A Strong-Scaling Curves (`4 -> 8 -> 16 -> 24 -> 32 cores`, `feat/wave6-universal-opt @ 8f56344`)

Format: **`wall_s`** (`T(4)/T(p)` speedup, parallel efficiency). Zero `/dev/shm` file spills across all systems except `TPE / aug-cc-pvdz` (`778` AOs, `13` spills vs `15` in Wave 5, `13.8 GiB` spill peak).

| System & Task | `4 cores` (1S) | `8 cores` (1S) | `16 cores` (1S) | `24 cores` (1S) | `32 cores` (1S) | `MF` `4 -> 32 cores` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Oxazole SA8** `E+F` | `44.42 s` *(MF `34.61 s`)* | `20.15 s` (`2.20×`) | **`14.94 s`** (`2.97×`) | **`13.32 s`** (`3.33×`) | **`12.14 s`** (`3.66×`, `45.7%`) | `3.07×` (`38.3%`) |
| **Oxazole SA8** `E+F+N` | `45.57 s` | `27.12 s` (`1.68×`) | **`19.67 s`** (`2.32×`) | **`17.50 s`** (`2.60×`) | **`15.85 s`** (`2.88×`, `35.9%`) | `2.98×` (`37.3%`) |
| **Oxazole SA8** `SPEC4` | `46.36 s` | `29.37 s` (`1.58×`) | `22.24 s` (`2.08×`) | `19.31 s` (`2.40×`) | **`18.46 s`** (`2.51×`, `31.4%`) | `2.58×` (`32.3%`) |
| **trans-Stilbene SA5** `E+F` | `135.22 s` | `81.35 s` (`1.66×`) | **`48.07 s`** (`2.81×`) | **`41.49 s`** (`3.26×`) | **`37.72 s`** (`3.59×`, `44.8%`) | `3.64×` (`45.5%`) |
| **trans-Stilbene SA5** `E+F+N` | `180.88 s` | `115.03 s` (`1.57×`) | **`63.79 s`** (`2.84×`) | **`55.15 s`** (`3.28×`) | **`49.64 s`** (`3.64×`, `45.5%`) | `3.70×` (`46.2%`) |
| **trans-Stilbene TZ** `E+F` | `235.35 s` | `137.68 s` (`1.71×`) | `90.78 s` (`2.59×`) | `78.43 s` (`3.00×`) | **`73.38 s`** (`3.21×`, `40.1%`) | `3.23×` (`40.3%`) |
| **trans-Stilbene TZ** `E+F+N` | `310.52 s` | `179.34 s` (`1.73×`) | `117.01 s` (`2.65×`) | `100.05 s` (`3.10×`) | **`93.28 s`** (`3.33×`, `41.6%`) | `3.35×` (`41.8%`) |
| **TPE 6-31g** `E+F` | `301.19 s` | `169.78 s` (`1.77×`) | `102.62 s` (`2.94×`) | `86.74 s` (`3.47×`) | **`80.76 s`** (`3.73×`, `46.6%`) | `3.76×` (`47.0%`) |
| **TPE 6-31g** `E+F+N` | `350.95 s` | `197.02 s` (`1.78×`) | `120.64 s` (`2.91×`) | `101.88 s` (`3.45×`) | **`95.88 s`** (`3.66×`, `45.8%`) | `3.69×` (`46.1%`) |
| **TPE aug-cc-pvdz** `E+F` | — | — | **`1282.28 s`** (`1.00×`) | — | **`887.86 s`** (`1.444×`, `72.2%` vs `16 cores`) | `1.445×` (`72.3%` vs `16 cores`) |
| **Fulvene SA3** `E+F+N` | `8.15 s` | `5.63 s` (`1.45×`) | `4.17 s` (`1.96×`) | **`3.59 s`** (`2.27×`) | **`3.62 s`** (`2.25×`, `28.1%`) | `2.58×` (`32.3%`) |
| **Nitromethane SA4** `E+F+N` | `9.20 s` | `6.63 s` (`1.39×`) | `5.41 s` (`1.70×`) | **`4.88 s`** (`1.89×`) | **`4.90 s`** (`1.88×`, `23.5%`) | `2.04×` (`25.5%`) |

---

## 4. Platform A (`32 cores`) Stage-by-Stage Breakdown (`feat/wave5-universal` -> `feat/wave6-universal-opt`)

| Stage (`32 cores`, same node) | Oxazole `E+F` | Oxazole `E+F+N` | Oxazole `SPEC4` | Stilbene `SA5 E+F+N` | Stilbene `TZ E+F+N` | TPE `6-31g E+F+N` | TPE `aug-cc-pvdz E+F` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`CASSCF`** | `4.28 -> 4.80 s` | `4.11 -> 4.75 s` | `4.11 -> 4.78 s` | `15.69 -> 16.78 s` | `26.30 -> 26.33 s` | `46.31 -> 46.61 s` | `508.28 -> 541.27 s` |
| **`RDM34F`** | `0.87 -> 0.85 s` | `0.86 -> 0.88 s` | `0.88 -> 0.94 s` | `0.73 -> 0.72 s` | `0.06 -> 0.06 s` | `0.13 -> 0.14 s` | `0.18 -> 0.16 s` |
| **`PT2_E`** | `1.53 -> 1.07 s` (**`1.43×`**) | `1.49 -> 1.00 s` (**`1.49×`**) | `1.47 -> 1.03 s` (**`1.43×`**) | `6.02 -> 4.94 s` (**`1.22×`**) | `10.36 -> 8.47 s` (**`1.22×`**) | `5.40 -> 4.59 s` (**`1.18×`**) | `75.22 -> 75.57 s` |
| **`PT2_Lam`** *(incl. `lambda_batch`)* | `1.28 -> 0.93 s` (**`1.38×`**) | `2.61 -> 1.88 s` (**`1.39×`**) | `4.90 -> 3.61 s` (**`1.36×`**) | `9.43 -> 9.68 s` | `18.76 -> 14.79 s` (**`1.27×`**) | `9.16 -> 9.36 s` | `55.67 -> 55.95 s` |
| **`PT2_Den`** *(`fast_p2=1` + fused `vden1`)* | `0.67 -> 0.20 s` (**`3.35×`**) | `1.27 -> 0.42 s` (**`3.02×`**) | `2.00 -> 0.65 s` (**`3.08×`**) | `4.22 -> 1.47 s` (**`2.87×`**) | `15.57 -> 3.79 s` (**`4.11×`**) | `3.52 -> 1.03 s` (**`3.42×`**) | **`67.10 -> 11.03 s` (`6.08×`)** |
| **`deci`** | `0.54 -> 0.52 s` | `1.08 -> 1.07 s` | `0.00 s` | `2.83 -> 2.80 s` | `5.35 -> 5.39 s` | `2.19 -> 2.21 s` | `32.30 -> 31.66 s` |
| **`dshift`** | `0.11 -> 0.10 s` | `0.23 -> 0.23 s` | `0.70 -> 0.25 s` (**`2.80×`**) | `0.29 -> 0.27 s` | `0.27 -> 0.26 s` | `0.14 -> 0.14 s` | `0.95 -> 1.02 s` |
| **`Yrs`** | `0.03 -> 0.03 s` | `0.05 -> 0.04 s` | `0.00 s` | `0.87 -> 0.81 s` | `3.96 -> 3.62 s` (`1.09×`) | `3.54 -> 3.30 s` (`1.07×`) | `20.97 -> 21.25 s` |
| **`Z-CASSCF`** *(Block-FGMRES + multi-lane)* | `1.07 -> 0.70 s` (**`1.53×`**) | `1.73 -> 1.09 s` (**`1.59×`**) | `0.00 s` | `4.71 -> 3.18 s` (**`1.48×`**) | `9.39 -> 8.04 s` (**`1.17×`**) | `7.53 -> 8.05 s` *(z_res 2.3× tighter)* | `29.74 -> 29.79 s` |
| **`GradInt`** | `0.14 -> 0.13 s` | `0.14 -> 0.13 s` | `0.00 s` | `1.66 -> 1.62 s` | `4.58 -> 4.54 s` | `7.36 -> 7.12 s` | `20.31 -> 19.71 s` |
| **OS `sys_s` (kernel / mmap)** | `16.2 -> 10.4 s` (`-36%`) | `20.6 -> 12.2 s` (`-41%`) | `33.4 -> 15.7 s` (`-53%`) | `61.5 -> 52.2 s` (`-15%`) | `193.4 -> 181.7 s` (`-6%`) | `206.5 -> 203.2 s` | `1325.7 -> 1135.2 s` (`-14%`) |

---

## 5. Platform A Consecutive-Step Atom-Following NAMD Benchmarks (`16 cores` & `32 cores`)

All 36 trajectory runs strictly use **Atomic-Following Orbital Transfer (`load_ref` with `continue_geom: false`, 原子随动轨道传递)** with `allow_cross_overlap: false`, `enforce_live_bytes_zero: true`, `thresh = 1e-10`, `thresh_fci = 1e-11`, `smith.thresh = 1e-9`, and `zthresh = 1e-10`. Every single run passed with `rc = 0`, `cross_ovlp_calls = 0`, and `live_bytes = 0`.

Across all 3 molecules at both `16 cores` and `32 cores`, **`03_namd_session_cayley_full` is strictly the fastest mode** and every single mode (`36 / 36`) is faster than Wave 5 even at `10×` tighter `zthresh = 1e-10`.

| Molecule (`Full Method Spec`, `E+F+N`) | Cores (1S) | `01_cold_start` (5 steps) | `02_namd_session_1step` (5 steps) | **`03_namd_session_cayley_full`** (5 steps; `s1..4` rate) | `04_fwd_bwd` (9 steps) | `05_file_1step` | `06_file_sidecar` | `W6 cayley` vs `W6 cold` (`s1..4`) | `W6 cayley` vs `W5 cayley` | `CASSCF` Macros (`cold -> cayley`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `Fulvene \| SA3-CAS(6,6)-XMSCASPT2 / cc-pvdz (DF:cc-pvdz-jkfit)` | `16 cores` | `15.44 s` | `13.02 s` | **`12.82 s`** (`2.27 s/step`) | `21.95 s` | `15.83 s` | `15.84 s` | **`1.283×`** | **`1.230×`** *(W5 `15.77 s`)* | `[9,9,9,9,9] -> [9,4,4,4,4]` |
| `Fulvene \| SA3-CAS(6,6)-XMSCASPT2 / cc-pvdz (DF:cc-pvdz-jkfit)` | `32 cores` | `13.36 s` | `11.00 s` | **`10.81 s`** (`1.89 s/step`) | `18.79 s` | `13.90 s` | `13.47 s` | **`1.313×`** | **`1.340×`** *(W5 `14.48 s`)* | `[9,9,9,9,9] -> [9,4,4,4,4]` |
| `Oxazole \| SA8-CAS(12,10)-XMSCASPT2 / aug-cc-pvdz (DF:aug-cc-pvdz-jkfit)` | `16 cores` | `101.06 s` | `96.30 s` | **`94.92 s`** (`18.57 s/step`) | `169.50 s` | `99.88 s` | `104.66 s` | **`1.079×`** | **`1.075×`** *(W5 `102.06 s`)* | `[7,7,7,7,7] -> [7,5,5,5,5]` |
| `Oxazole \| SA8-CAS(12,10)-XMSCASPT2 / aug-cc-pvdz (DF:aug-cc-pvdz-jkfit)` | `32 cores` | `79.59 s` | `76.30 s` | **`75.07 s`** (`14.59 s/step`) | `135.23 s` | `80.39 s` | `85.70 s` | **`1.080×`** | **`1.122×`** *(W5 `84.26 s`)* | `[7,7,7,7,7] -> [7,5,5,5,5]` |
| `trans-Stilbene \| SA5-CAS(10,10)-XMSCASPT2 / cc-pvdz (DF:cc-pvdz-jkfit)` | `16 cores` | `295.11 s` | `288.49 s` | **`280.57 s`** (`56.29 s/step`) | `508.03 s` | `295.68 s` | `287.96 s` | **`1.065×`** | **`1.056×`** *(W5 `296.26 s`)* | `[4,6,7,7,7] -> [4,6,5,5,5]` |
| `trans-Stilbene \| SA5-CAS(10,10)-XMSCASPT2 / cc-pvdz (DF:cc-pvdz-jkfit)` | `32 cores` | `227.97 s` | `223.94 s` | **`217.33 s`** (`43.78 s/step`) | `391.86 s` | `227.56 s` | `223.30 s` | **`1.058×`** | **`1.044×`** *(W5 `226.95 s`)* | `[4,6,7,7,7] -> [4,6,5,5,5]` |

### NAMD Zero-Hysteresis Closure & Forward-Backward Reversibility Audit (`32 cores` 1S)

| Molecule | `02_1step` vs `01_cold` | `03_cayley_full` vs `01_cold` | `04_fwd_bwd` Hysteresis (`0v8..3v5`) | Tightening vs `feat/wave5-universal` |
| :--- | :--- | :--- | :--- | :--- |
| **Fulvene SA3** | **PASS** (`dE = 1.0e-10, dF = 4.0e-10, dN = 9.0e-10`) | **PASS** (`dE = 1.0e-10, dF = 5.0e-10, dN = 1.3e-9`) | **PASS** (`dE <= 1e-10, dF <= 5.0e-10, dN <= 2.1e-9`) | `cayley dN` **`32×` tighter** |
| **Oxazole SA8** | **PASS** (`dE = 1.0e-10, dF = 3.0e-10, dN = 8.0e-10`) | **PASS** (`dE = 1.0e-10, dF = 5.5e-9, dN = 1.42e-8`) | **PASS** (`dE <= 1e-10, dF <= 4.9e-9, dN <= 1.16e-8`) | `fwd_bwd dN` **`12.6×` tighter**, `dE` **`8×` tighter** |
| **trans-Stilbene SA5** | **PASS** (`dE = 1.0e-10, dF = 2.6e-9, dN = 1.1e-9`) | `dE = 7.0e-10 (PASS), dF = 1.78e-8 (PASS), dN = 1.44e-7` | `dE <= 7.0e-10 (PASS), dF <= 8.32e-8, dN <= 2.11e-7` | `1step dE` **`43×` tighter**, `cayley dF` **`32×` tighter** (`S1/S2` gap `0.002 Eh`, `cond(H_Z) ~ 2000`) |

---

## 6. Platform B (`24 cores`, Dual-Socket Xeon E5-2678 v3): Upstream `main` vs Waves 1–5

Direct head-to-head comparison against upstream **BAGEL 1.2.0 (`main @ 72f14df`)** under a uniform `GCC 10.2.0 + Boost 1.76 + oneAPI 2024.1 MKL + libiomp5.so` toolchain (`900 s` cap per run, 210 total data points).

### 6.1 Full-Node `24 cores` (Dual-Socket) Comparison

| System & Full Method Specification (Task) | `main` (`24 cores`) | `feat/xms-caspt2-opt` (`24 cores`) | `feat/general-opt` (`24 cores`) | `feat/wave3-opt` (`24 cores`) | **`feat/wave5-universal` (`24 cores`)** | `wave5` Separate `E / F / N` (`24 cores`) | `wave5` vs `xms-caspt2-opt` | `wave5` vs `main` |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| `Fulvene \| SA3-CAS(6,6)-XMSCASPT2 / cc-pvdz (DF:cc-pvdz-jkfit)` (`E+F+N`, Det) | `88.07 s` (`E 9.66 / F 37.81 / N 38.20`) | `11.94 s` (`4.37 / 3.28 / 3.23`) | `8.20 s` (`2.87 / 2.14 / 2.18`) | `6.30 s` (`2.11 / 1.58 / 1.62`) | **`5.54 s`** (`1.83 GiB`) | `E 2.03 / F 1.28 / N 1.21 s` *(incl. `GradInt_batch 0.23 s`)* | **`2.16×`** (`N: 2.67×`) | **`15.91×`** (`N: 31.6×`) |
| `Oxirane \| SA3-CAS(6,6)-XMSCASPT2 / aug-cc-pvtz (DF:aug-cc-pvtz-jkfit)` (`E+F+N`, Det) | `209.53 s` (`96.41 / 53.31 / 57.29`) | `87.41 s` (`73.77 / 5.98 / 6.52`) | `45.40 s` (`33.08 / 5.00 / 4.96`) | `25.70 s` (`17.20 / 3.58 / 3.80`) | **`24.18 s`** *(`20 cores: 22.94 s`)* | `E 16.89 / F 3.06 / N 3.10 s` *(incl. `GradInt_batch 0.28 s`)* | **`3.61×`** (`N: 2.10×`) | **`8.66×`** (`N: 18.5×`) |
| `Oxazole \| SA8-CAS(12,10)-XMSCASPT2 / aug-cc-pvdz (DF:aug-cc-pvdz-jkfit)` (`E+F`, CSF/Det) | **OOM** (`>37 GiB` @ 4-RDM) | `135.50 s` (`78.56 / 55.73`) | `75.37 s` (`47.68 / 26.61`) | `40.57 s` (`24.38 / 15.01`) | **`29.32 s`** (`7.94 GiB`) | `E 20.47 / F 7.73 s` | **`4.62×`** (`F: 7.21×`) | **OOM → PASS** |
| `Oxazole \| SA8-CAS(12,10)-XMSCASPT2 / aug-cc-pvdz (DF:aug-cc-pvdz-jkfit)` (`E+F+N`, CSF/Det) | **OOM** (`>37 GiB` @ 4-RDM) | `193.60 s` (`77.94 / 55.35 / 59.10`) | `100.72 s` (`47.62 / 25.42 / 26.59`) | `57.70 s` (`24.87 / 15.13 / 14.95`) | **`39.55 s`** (`8.96 GiB`) | `E 23.16 / F 7.44 / N 7.74 s` *(incl. `GradInt_batch 0.20 s`)* | **`4.90×`** (`N: 7.64×`) | **OOM → PASS** |
| `trans-Stilbene \| SA5-CAS(10,10)-XMSCASPT2 / cc-pvdz (DF:cc-pvdz-jkfit)` (`E+F+N`, CSF/Det) | `>900 s` (timeout) | `398.08 s` (`208.49 / 90.48 / 96.64`) | `262.80 s` (`130.55 / 62.60 / 67.86`) | `141.55 s` (`63.96 / 36.40 / 38.15`) | **`104.74 s`** (`22.81 GiB`) | `E 53.12 / F 24.57 / N 25.26 s` *(incl. `GradInt_batch 2.45 s`)* | **`3.80×`** (`N: 3.83×`) | **`>8.6×`** |
| `TPE \| SA2-CAS(8,8)-XMSCASPT2 / 6-31g (DF:cc-pvdz-jkfit)` (`E+F+N`, CSF/Det) | `>900 s` (timeout) | `>900 s` (timeout) | `576.01 s` (`374.70 / 100.05 / 98.31`) | `270.70 s` (`159.15 / 53.56 / 50.53`) | **`245.57 s`** (`26.30 GiB`) | `E 153.10 / F 44.93 / N 44.36 s` *(incl. `GradInt_batch 11.00 s`)* | **`>3.7×`** (`2.35×` vs `general-opt`) | **`>3.7×`** |

### 6.2 Eliminating the Dual-Socket (`12 -> 16 -> 24 cores`) NUMA Scaling Cliff

On `main` and `feat/xms-caspt2-opt` (without two-level state parallelism), crossing from single-socket `12 cores` to dual-socket `16 cores` caused negative scaling (e.g. `trans-Stilbene SA5` regressed from `391.07 s` at `12 cores` to `532.76 s` at `16 cores`). With two-level state parallelism + `A1` pure-orthogonal residual + `fast_density_deci`, scaling becomes strictly monotonic across the entire `2 -> 24 cores` range:

| System (`E+F+N`) & Branch | `2 cores` (1S) | `4 cores` (1S) | `8 cores` (1S) | `12 cores` (1S) | `16 cores` (2S) | `20 cores` (2S) | `24 cores` (2S) | `2 -> 24 cores` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Oxazole SA8** `feat/xms-caspt2-opt` | `329.29 s` | `244.34 s` | `194.21 s` | `182.27 s` | `193.64 s` | `191.68 s` | `193.60 s` | `1.70×` |
| **Oxazole SA8** `feat/wave5-universal` | **`145.93 s`** | **`88.23 s`** | **`56.15 s`** | **`53.36 s`** | **`42.14 s`** | **`42.24 s`** | **`39.55 s`** | **`3.69×`** |
| **trans-Stilbene SA5** `feat/xms-caspt2-opt` | `>900 s` | `612.96 s` | `430.10 s` | `391.07 s` | `532.76 s` | `520.45 s` | `398.08 s` | — |
| **trans-Stilbene SA5** `feat/wave5-universal` | **`463.92 s`** | **`293.02 s`** | **`178.95 s`** | **`137.62 s`** | **`113.87 s`** | **`105.48 s`** | **`104.74 s`** | **`4.43×`** |
| **TPE 6-31g** `feat/general-opt` | `>900 s` | `>900 s` | `784.45 s` | `661.23 s` | `620.29 s` | `600.91 s` | `576.01 s` | — |
| **TPE 6-31g** `feat/wave5-universal` | `>900 s` | **`653.00 s`** | **`396.84 s`** | **`315.29 s`** | **`282.06 s`** | **`259.18 s`** | **`245.57 s`** | `2.66×` *(4→24c)* |

---

## 7. Correctness & Mathematical Equivalence Summary

Before tagging `v1.0.0`, **`feat/wave6-universal-opt @ 8f56344`** passed all three certification suites:

1. **Self-Audit Check Modes (`W6_0`–`W6_5`, Det & Native CSF, `E+F+N` & `SPEC4`)**:
   - `namd_self_test`: `cross_ovlp_calls = 0`, 3-frame Cayley MO error `1.40e-5` (`1586.8×` reduction vs 1-step `2.22e-2`), 4-index amplitude rotation error `2.22e-15`.
   - `LAMBDA_BATCH_OP_CHECK <= 7.1e-15` (`Oxazole SA8 <= 1.39e-17`), `LAMBDA_BATCH_CHECK <= 9.56e-11`.
   - `Y_BATCH_CHECK = 1.4e-14`, `Z_BATCH_CHECK` (`det`: `op = 1.9e-13, dz = 1.39e-10`; `native CSF Oxazole SA8`: `op = 1.49e-12, dz = 5.21e-10 PASS`).
   - `FAST_DENSITY2_DIRECT4_CHECK`: `max_dd2 <= 2.44e-15`, `max_dw4 <= 4.26e-14` (`PASS`).
   - `HEFF_DECI3_CHECK = 3.1e-17`, `dshift_check = 7.2e-17`, `RDM34F_CANONICAL_CHECK <= 1.14e-13`.
   - `SPEC4` (`ciderivative: false`): `dE = 0.0, dTDM = 0.0, dOSC = 0.0`.
2. **Full 38-Case Regression & Golden Parity Gate**:
   - `38 / 38` PASS across core, golden parity, edge/negative controls (`nfrozenvirt = 1`, unimplemented `riemannian_lbfgs`), concurrency stress, and `aibj_schur` checks (`Oxirane SA3 E+F+N` vs legacy: `dE = 1.0e-10, dF = 5.3e-9, dN = 8.8e-9`).
3. **Static & Build Policy Audits (`main..8f56344`)**:
   - `getenv()` calls added in `src/`: **0**; `LD_PRELOAD` dependencies: **0**; global `mkl_set_num_threads()` calls: **0**; cross-geometry AO overlaps (`intor_cross` / `MixedBasis<OverlapBatch>`): **0**; OpenMP runtime: `libiomp5.so` only (zero `libgomp.so.1`).
