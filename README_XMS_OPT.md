# BAGEL — Accelerated Exact XMS-CASPT2 / DF-CASSCF / Native CSF (`release/v1.0.0`)

> For the full project overview, headline benchmarks, and quickstart, see [README.md](README.md).

This repository (`release/v1.0.0`, built on certified Wave 6 branch `feat/wave6-universal-opt @ 8f56344`) provides a standalone, self-contained **BAGEL 1.2.0** acceleration suite for exact SS-SR XMS-CASPT2 energy (`E`), analytic nuclear gradient (`F`), analytic full nonadiabatic coupling (`NACME`, `N`), multi-root transition dipoles (`SPEC`), and consecutive-step nonadiabatic molecular dynamics (`NAMD`).

All optimizations are **strictly JSON-controlled** (`"casscf_opt"`, `"smith_opt"`, `"namd"`, `"namd_session"`) with **zero non-OMP environment variables** and **zero `LD_PRELOAD` wrappers**, while preserving exact mathematical equivalence to upstream BAGEL `main`.

---

## Documentation Index

> Full categorized catalog and code-status matrix: **[docs/xms_opt/README.md](docs/xms_opt/README.md)**

### Core Manual, Timeline & Changelogs

| Document | Contents |
| :--- | :--- |
| [README.md](README.md) | Top-level overview, headline speedups, build & runtime quickstart, citation & GPLv3+ license |
| [docs/xms_opt/README.md](docs/xms_opt/README.md) | Full documentation catalog, directory map, reading guide, and code-placement status |
| [docs/xms_opt/QUICKSTART.md](docs/xms_opt/QUICKSTART.md) | Concise quick start: build, pure-JSON runtime, Native CSF, streaming, orbital transfer & `xms-cpu` |
| [docs/xms_opt/TIMELINE.md](docs/xms_opt/TIMELINE.md) | Chronological evolution & research timeline (`main` → `v1.0.0` Waves 1–6 → Post-`v1.0.0`) |
| [docs/xms_opt/JSON_REFERENCE.md](docs/xms_opt/JSON_REFERENCE.md) | Complete source-verified manual for `xms_memory`, `casscf_opt`, `smith_opt`, `grad_opt`, `rma_scratch`, `namd`, and `namd_session` |
| [docs/xms_opt/BENCHMARKS.md](docs/xms_opt/BENCHMARKS.md) | Verified `v1.0.0` multi-architecture benchmarks (`2–32 cores`), stage breakdowns, strong scaling, and atom-following NAMD audits |
| [docs/xms_opt/CHANGELOG_AND_COMMITS.md](docs/xms_opt/CHANGELOG_AND_COMMITS.md) | `v1.0.0` release notes, Git tag/branch lineage (`v0.1.0-wave1` → `v1.0.0`), and Wave 1–6 commit index |
| [docs/xms_opt/CHANGELOG_POST_V1.md](docs/xms_opt/CHANGELOG_POST_V1.md) | Separate Post-`v1.0.0` changelog covering streaming/PanelDF/Q-cache, `xms-cpu`, AO/Z/CI stability fixes, and experimental `hh` studies |
| [examples/xms_opt/README.md](examples/xms_opt/README.md) | Validated pure-JSON templates for `E+F+N` (Det & Native CSF), `SPEC`, `namd_session`, streamed E+F+N, and `CAS(12,12)` |

### Developer Docs & Research Archive

| Hub | Contents |
| :--- | :--- |
| [docs/xms_opt/dev/README.md](docs/xms_opt/dev/README.md) | Developer specs for [Streaming / PanelDF / Q-Cache](docs/xms_opt/dev/streaming/README.md) and [`xms-cpu` / Stability / CI Fixes](docs/xms_opt/dev/xms_cpu/README.md) |
| [docs/xms_opt/dev/DOC_STANDARD.md](docs/xms_opt/dev/DOC_STANDARD.md) | Three-tier User/Dev/Research documentation rules, mandatory Feature Card template, and Dev → User Promotion Gates |
| [docs/xms_opt/research/README.md](docs/xms_opt/research/README.md) | Experimental `feat/hh-spectral-response` studies (`research/hh/`) and historical 2026-12-22 CPU article & comparison archives |

---

## Quick Build & Run

```bash
# Build (out-of-tree into ./build, installed to ./install)
chmod +x scripts/build_local.sh
BOOST_DIR=/opt/boost_mpi MPI_IMPL=intel JOBS=4 ./scripts/build_local.sh

# Optional: generate a singlet Native CSF excitation table (BGCSF01)
python3 tools/csf_table/generate_bgcsf.py --norb 10 --nelec 12 --out cas12-10.bgcsf

# Run with standard OpenMP/MKL threading variables only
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

### Cross-Geometry Orbital Transfer Policy

Always propagate orbitals across geometries using **Atomic-Following Orbital Transfer (`load_ref` with `continue_geom: false`, 原子随动轨道传递)**, which applies the atomic-centered Löwdin symmetric mapping $C_{\text{new}} = S_{\text{new}}^{-1/2} S_{\text{old}}^{1/2} C_{\text{old}}$. Fixed-geometry cross-AO overlaps (`intor_cross` / `MixedBasis<OverlapBatch>`) are strictly forbidden (`allow_cross_overlap: false`, `cross_ovlp_calls == 0`).

```json
{ "title": "load_ref", "file": "previous_step", "continue_geom": false }
```
