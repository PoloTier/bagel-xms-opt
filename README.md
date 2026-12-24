# BAGEL — Accelerated Exact XMS-CASPT2 / DF-CASSCF / Native CSF & Atom-Following NAMD (`v1.0.0`)

A standalone, self-contained **BAGEL 1.2.0** acceleration fork targeting multi-core CPU workstations and HPC compute nodes for **exact** SS-SR XMS-CASPT2 **energies (`E`)**, **analytic nuclear gradients (`F`)**, **analytic full nonadiabatic coupling matrix elements (`NACME`, `N`)**, **multi-root transition dipole moments (`SPEC`)**, and **consecutive-step nonadiabatic molecular dynamics (`NAMD`)**.

---

For fixed-orbital CPU energies and single-target gradients, see the
[separate xms-cpu driver](docs/xms_opt/dev/xms_cpu/XMS_CPU.md) and the
[matched timings and gradient checks](docs/xms_opt/research/XMS_CPU_ACCELERATION_CN.md).
The historical median speedup of 1.99× excludes the initial RHF and CASSCF optimization.

## Core Design Guarantees

1. **Exact Mathematical Equivalence to the BAGEL `main` Baseline**
   - Zero integral, amplitude, or active-space truncations. Every optimization reproduces the BAGEL 1.2.0 (`main`) SS-SR XMS-CASPT2 equations within tight numerical tolerances (`|dE_pt2| <= 1e-9 Eh`, `|dF| <= 5e-8 Eh/a0`, `|dN| <= 1.4e-7`, `|dTDM| == 0.0`, and explicit final `Z_TRUE_RESIDUAL <= zthresh`).
2. **Pure JSON Configuration (Zero Non-OMP Environment Variables, Zero `LD_PRELOAD`)**
   - Every optimization knob is controlled strictly via JSON blocks (`"casscf_opt"`, `"smith_opt"`, `"namd"`, `"namd_session"`). Standard `OMP_*` / `MKL_*` threading variables are the only environment settings required.
3. **Strict Atomic-Following Orbital Transfer (`load_ref` with `continue_geom: false`, 原子随动轨道传递)**
   - Across reaction paths and NAMD trajectories, atomic orbital centers move strictly with their nuclei via the atomic-following Löwdin symmetric orthogonal mapping $C_{\text{new}} = S_{\text{new}}^{-1/2} S_{\text{old}}^{1/2} C_{\text{old}}$ and multi-step block-Procrustes Cayley Grassmann extrapolation.
   - Fixed-geometry cross-geometry AO overlaps (`MixedBasis<OverlapBatch>` / `intor_cross`) are **hard-forbidden** (`allow_cross_overlap: false`, runtime invariant `cross_ovlp_calls == 0`).
4. **Universal Multi-System & Multi-Architecture Generalization**
   - The benchmarks span 2–8 states, active spaces from `CAS(6,6)` to `CAS(12,12)`, and basis sets up to aug-cc-pVTZ. The largest orbital basis listed below has 778 AOs. The benchmarks cover Ice Lake (32 cores) and Haswell (24 cores).

---

## Headline Performance Summary

**BAGEL `master`** refers to [QSimulate `ad8c7c89`](https://github.com/qsimulate-open/bagel/tree/ad8c7c89ef206dc3d39176b3c2abfcf021d643c4). This repository’s [`main` baseline](https://github.com/PoloTier/bagel-xms-opt/tree/72f14df704100371d8e6ee536e94100e5c032a6d) already includes changes to SMITH and Z-CASSCF. A dash (—) means no matching measurement is available.

### Single-Socket Intel Xeon Gold 6338 (`32 cores`, AVX-512, 250 GiB RAM)

| System | SA-CASSCF / basis | `nclosed` | Task | Driver | BAGEL `master` (s) | Baseline (s) | Optimized (s) | Speedup vs baseline |
| :--- | :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| Oxazole | SA8-CAS(12,10) / aug-cc-pVDZ | 12 | E+F | BAGEL | — | 31.59 | **12.14** | 2.60× |
| Oxazole | SA8-CAS(12,10) / aug-cc-pVDZ | 12 | E+F+N | BAGEL | — | 43.63 | **15.85** | 2.75× |
| Oxazole | SA8-CAS(12,10) / aug-cc-pVDZ | 12 | SPEC4 | BAGEL | — | 48.41 | **18.46** | 2.62× |
| trans-Stilbene | SA5-CAS(10,10) / cc-pVDZ | 43 | E+F | BAGEL | — | 121.79 | **37.72** | 3.23× |
| trans-Stilbene | SA5-CAS(10,10) / cc-pVDZ | 43 | E+F+N | BAGEL | — | 155.48 | **49.64** | 3.13× |
| trans-Stilbene | SA5-CAS(10,10) / cc-pVDZ | 43 | E | `xms-cpu`† | — | 8.57 | **5.30** | 1.62× |
| trans-Stilbene | SA5-CAS(10,10) / cc-pVDZ | 43 | CI+E+F | `xms-cpu`† | — | 41.40 | **19.92** | 2.08× |
| Tetraphenylethylene (TPE) | SA3-CAS(10,10) / aug-cc-pVDZ | 83 | E | `xms-cpu` | — | 129.86 | **57.81** | 2.25× |
| Tetraphenylethylene (TPE) | SA3-CAS(10,10) / aug-cc-pVDZ | 83 | CI+E+F | `xms-cpu` | — | 501.21 | **220.38** | 2.27× |
| Naphthalene | SA3-CAS(10,10) / aug-cc-pVTZ | 29 | E | `xms-cpu` | — | 16.34 | **10.51** | 1.55× |
| Naphthalene | SA3-CAS(10,10) / aug-cc-pVTZ | 29 | CI+E+F | `xms-cpu` | — | 69.93 | **37.76** | 1.85× |
| 11-cis RPSB6 (+1) | SA3-CAS(12,12) / cc-pVDZ | 76 | E | `xms-cpu` | — | 47.09 | **27.15** | 1.73× |
| 11-cis RPSB6 (+1) | SA3-CAS(12,12) / cc-pVDZ | 76 | CI+E+F | `xms-cpu` | — | 203.33 | **108.13** | 1.88× |
| Fulvene | SA3-CAS(6,6) / cc-pVDZ | 18 | CI+E | R → C | 12.59 | 1.04 | **0.91** | 1.14× |
| Fulvene | SA3-CAS(6,6) / cc-pVDZ | 18 | CI+E+F | R → C | 51.48 | 2.20 | **1.61** | 1.37× |
| Nitromethane | SA5-CAS(10,7) / aug-cc-pVDZ | 11 | CI+E | R → C | 22.80 | 1.63 | **1.41** | 1.16× |
| Nitromethane | SA5-CAS(10,7) / aug-cc-pVDZ | 11 | CI+E+F | R → C | 141.08 | 2.79 | **2.47** | 1.13× |

[BAGEL](docs/xms_opt/BENCHMARKS.md) compares `feat/general-opt` with Wave 6. [`xms-cpu`](docs/xms_opt/dev/xms_cpu/XMS_CPU_VALIDATION_CN.md) compares `--reference` with the optimized driver on fixed orbitals (two-run means, excluding RHF and CASSCF optimization). CI+E+F includes all state energies and the S₁ gradient.

[R → C](docs/xms_opt/research/history/VERSIONS_CN.md) compares release `53c6015` with the research driver. These [fixed-orbital timings](docs/xms_opt/research/history/version_pairs.csv) include process startup and CI. The original `master` runs used separate nodes.

† The two `xms-cpu` trans-stilbene timings used 32 cores across both sockets.

### Dual-Socket Intel Xeon E5-2678 v3 (`24 cores`, AVX2, 64 GiB RAM)

| System & Method Specification (`E+F+N`) | BAGEL `master` (s) | `main` (`24 cores`) | `feat/xms-caspt2-opt` (`24 cores`) | `feat/wave5-universal` (`24 cores`) | Speedup vs `main` |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `Fulvene \| SA3-CAS(6,6)-XMSCASPT2 / cc-pvdz (DF:cc-pvdz-jkfit)` | — | `88.07 s` (`E 9.66 / F 37.81 / N 38.20`) | `11.94 s` | **`5.54 s`** (`E 2.03 / F 1.28 / N 1.21 s`) | **`15.91×`** (`N: 31.6×`) |
| `Oxirane \| SA3-CAS(6,6)-XMSCASPT2 / aug-cc-pvtz (DF:aug-cc-pvtz-jkfit)` | — | `209.53 s` (`E 96.41 / F 53.31 / N 57.29`) | `87.41 s` | **`24.18 s`** (`E 16.89 / F 3.06 / N 3.10 s`) | **`8.66×`** (`N: 18.5×`) |
| `Oxazole \| SA8-CAS(12,10)-XMSCASPT2 / aug-cc-pvdz (DF:aug-cc-pvdz-jkfit)` | — | **OOM** (`>37 GiB` @ 4-RDM) | `193.60 s` | **`39.55 s`** (`E 23.16 / F 7.44 / N 7.74 s`, `8.96 GiB`) | **OOM → PASS** (`4.90×` vs Wave 1) |
| `trans-Stilbene \| SA5-CAS(10,10)-XMSCASPT2 / cc-pvdz (DF:cc-pvdz-jkfit)` | — | `>900 s` (timeout) | `398.08 s` | **`104.74 s`** (`E 53.12 / F 24.57 / N 25.26 s`) | **`>8.6×`** (`3.80×` vs Wave 1) |

---

## Key Architectural Highlights (Waves 1–6)

- **SMITH3 / SS-SR XMS-CASPT2 (`src/smith/`)**:
  - Auto-generated V2 fused tensor kernels (`generated_v2/`, `smith_v2_runtime.h`, `tools/sequant_pass/`) with V2 plan caching and persistent single-region OpenMP dispatch.
  - Pure-orthogonal `A1` inter-sector PT2 residual (`orth_residual: "auto"`), condition-gated verification (`orth_residual_verify_cond: 1e12`), exact `aibj` Schur elimination (`aibj_schur: "auto"`), W-orthonormal lambda Krylov recycling (`lambda_recycle`), and exact multi-RHS Block-LinearRM `lambda_batch: "auto"`.
  - Single-pass fused `den1 + vden1` and direct BLAS-3 tile-parallel `direct4` Phase-2 density kernels (`fast_density_deci: true`, accelerating `PT2_Den` by **`2.87×–6.50×`** universally).
  - `Heff <-> deci3` fusion (`heff_deci3_fusion`), unified 8-sector state-parallel `dshift`, canonical 3-pair `RDM4F` / `direct4` + `CI_contr` fusion, zero-weight spectator state skipping, exact orthogonal `T1` norm (`orthogonal_norm: "auto"`), and automatic `ciderivative=false` pruning (`nocider_prune: true`).
- **DF-CASSCF & Multi-Target Analytic Gradients / NACME (`src/casopt/`, `src/multi/casscf/`, `src/grad/`)**:
  - `packed_whitened` DF store (auto-budgeted from cgroup/RAM headroom), `df_projected` Hessian, `active_cache`, and coupled `CsfRelaxedCISchur` macro-optimizer (`optimizer_model: "auto"`).
  - Multi-lane (`L = 1..8`) SIMD Native CSF `Z-CASSCF`, batched DF orbital / `Yrs` construction, exact multi-RHS Block-FGMRES `CPCASSCF::solve_batch` (`z_batch: "auto"`), and single-pass multi-target `GradInt` batching (`GradEval::compute_batch`).
  - Intermediate CASSCF CI vector dumps to `casscf.log` suppressed by default (`print_ci_all_iters: false`, converged step only).
- **Native Singlet CSF CI Backend (`src/ci/fci/native_csf/`, `tools/csf_table/`)**:
  - Precomputed sparse `BGCSF01` spin-adapted excitation tables (`CAS(10,10): 63,504 det -> 19,404 CSF`; `CAS(12,10): 44,100 det -> 13,860 CSF`) propagating end-to-end through SA-CASSCF, RDMs, direct 4-RDM VJP, CI derivatives, and Z-CASSCF.
- **Single-Rank Local RMA, Two-Level State Parallelism & Memory Residency (`src/util/parallel/`)**:
  - Zero-MPI local heap/scratch storage (`local_rma: true`), automatic `outer_teams × inner_threads` two-level scheduling (`state_parallel: "auto"`) with per-thread `mkl_set_num_threads_local`, and an anonymous 2 MB THP + `O_TMPFILE` scratch pool with cgroup-aware memory residency planning (`memory_residency: "auto"`, `rma_scratch.anon_thp: "auto"`).
- **Persistent Atom-Following NAMD Acceleration (`src/util/namd/`)**:
  - Persistent in-memory `namd_session` and sidecar file `load_ref` / `save_ref` workflows combining **Atomic-Following Orbital Transfer (`load_ref` with `continue_geom: false`, 原子随动轨道传递)**, block-Procrustes Cayley Grassmann extrapolation (`aspc` / `lagrange`), Givens active-orbital CI transport, roofline-gated physical PT2 amplitude transport, Z-CASSCF transport, and strict FP64 residual acceptance gates (`residual_accept_ratio: 0.85`).

---

## Build Instructions

### Prerequisites
- C++11 compiler with OpenMP 4.5+ (tested on GCC 8.5, GCC 10.2, and GCC 13.3)
- MPI library (Intel MPI or OpenMPI)
- Boost (with `boost_mpi` and `boost_serialization`, e.g. Boost 1.76–1.88)
- Intel MKL (recommended) or compatible BLAS/LAPACK
- Python 3 + NumPy + SciPy (only needed when generating `.bgcsf` tables for `ci_basis: "csf"`)

### Building with `scripts/build_local.sh`

```bash
chmod +x scripts/build_local.sh
BOOST_DIR=/opt/boost_mpi MPI_IMPL=intel JOBS=4 ./scripts/build_local.sh
```

> **OpenMP Runtime Note**: `scripts/build_local.sh` passes `-Wl,--as-needed` so GCC + Intel MKL toolchains link exclusively against `libiomp5.so` without loading a second `libgomp.so.1` runtime. Verify with `ldd install/bin/BAGEL | grep -E 'iomp|gomp'`.

Build outputs are installed to `./install/`:
- `./install/bin/BAGEL`
- `./install/lib/libbagel.so.0`
- `./install/share/*.json` (all bundled basis and DF-basis definitions)

---

## Quickstart

### 1. Runtime Threading (Pure JSON — Zero Non-OMP Env Vars)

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

BAGEL examples/xms_opt/01_single_point_efn_det.json
```

### 2. Optional: Generate a Native Singlet CSF Table (`BGCSF01`)

For singlet active spaces (`nspin = 0`, recommended for `CAS(8,8)` and larger):

```bash
python3 tools/csf_table/generate_bgcsf.py --norb 10 --nelec 12 --out cas12-10.bgcsf
```

### 3. Minimal Production JSON Block (`E+F+N`)

Setting `"casscf_opt": {"enabled": true}` and `"smith_opt": {"enabled": true}` activates the complete certified Wave 6 optimization stack with safe automatic memory and parallelism budgets:

```json
{
  "title": "forces",
  "export": true,
  "grads": [
    { "title": "force", "target": 1, "ciderivative": true, "maxziter": 400 },
    { "title": "nacme", "target": 0, "target2": 1, "nacmtype": "full", "ciderivative": true, "maxziter": 400 }
  ],
  "method": [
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
  ]
}
```

### 4. Cross-Geometry Orbital Transfer

Always use **Atomic-Following Orbital Transfer (`load_ref` with `continue_geom: false`, 原子随动轨道传递)** or a persistent `"title": "namd_session"` block:

```json
{ "title": "load_ref", "file": "previous_step", "continue_geom": false }
```

---

## Documentation & Examples

### User Documentation
- **Feature Summary & Documentation Map**: [docs/xms_opt/README.md](docs/xms_opt/README.md)
- **Quick Start Guide (Build, Runtime, CSF, Streaming & Orbital Transfer)**: [docs/xms_opt/QUICKSTART.md](docs/xms_opt/QUICKSTART.md)
- **Complete JSON Parameter Reference Manual**: [docs/xms_opt/JSON_REFERENCE.md](docs/xms_opt/JSON_REFERENCE.md)
- **Multi-Architecture Benchmark & Scaling Compendium (`v1.0.0`)**: [docs/xms_opt/BENCHMARKS.md](docs/xms_opt/BENCHMARKS.md)
- **Evolution & Research Timeline (`v1.0.0` → Post-`v1.0.0`)**: [docs/xms_opt/TIMELINE.md](docs/xms_opt/TIMELINE.md)
- **Release Notes (`v1.0.0`, Waves 1–6)**: [docs/xms_opt/CHANGELOG_AND_COMMITS.md](docs/xms_opt/CHANGELOG_AND_COMMITS.md)
- **Post-`v1.0.0` Changelog**: [docs/xms_opt/CHANGELOG_POST_V1.md](docs/xms_opt/CHANGELOG_POST_V1.md)
- **Validated Example JSON Templates**: [examples/xms_opt/README.md](examples/xms_opt/README.md)
- **Concise Quick Reference**: [README_XMS_OPT.md](README_XMS_OPT.md)

### Developer Docs & Research Archive
- **Developer Documentation Hub**: [docs/xms_opt/dev/README.md](docs/xms_opt/dev/README.md) ([Streaming & PanelDF](docs/xms_opt/dev/streaming/README.md) · [`xms-cpu` & Stability](docs/xms_opt/dev/xms_cpu/README.md))
- **Documentation Standard & Promotion Policy**: [docs/xms_opt/dev/DOC_STANDARD.md](docs/xms_opt/dev/DOC_STANDARD.md)
- **Research & Historical Notes (`hh` Spectral/Projector Branch & 12-22 Article)**: [docs/xms_opt/research/README.md](docs/xms_opt/research/README.md)

---

## Upstream Attribution, Citation & License

This work is a fork of **BAGEL** (Brilliantly Advanced General Electronic-structure Library, upstream 1.2.0 maintained by QSimulate, [http://www.nubakery.org](http://www.nubakery.org)) and is distributed under the **GNU General Public License v3.0 or later (`GPLv3+`)** — see [COPYING](COPYING) and upstream [README](README).

If you use this fork in published research, please cite both **bagel-xms-opt** and **upstream BAGEL**.

**This repository**

> Haocheng Lu. *bagel-xms-opt* [Computer software]. GitHub. [PoloTier/bagel-xms-opt](https://github.com/PoloTier/bagel-xms-opt).

Contact Haocheng Lu at [2201110435@pku.edu.cn](mailto:2201110435@pku.edu.cn) · [Citation metadata](CITATION.cff)

**Upstream BAGEL**

> "BAGEL, Brilliantly Advanced General Electronic-structure Library. http://www.nubakery.org under the GNU General Public License."
>
> T. Shiozaki, *BAGEL: Brilliantly Advanced General Electronic-structure Library*, **WIREs Comput. Mol. Sci.** 8, e1331 (2018). DOI: [10.1002/wcms.1331](https://doi.org/10.1002/wcms.1331).
