# BAGEL — Accelerated Exact XMS-CASPT2 / DF-CASSCF / Native CSF (`release/v1.0.0`)

> For the full project overview, headline benchmarks, and quickstart, see [README.md](README.md).

This repository (`release/v1.0.0`, built on certified Wave 6 branch `feat/wave6-universal-opt @ 8f56344`) provides a standalone, self-contained **BAGEL 1.2.0** acceleration suite for exact SS-SR XMS-CASPT2 energy (`E`), analytic nuclear gradient (`F`), analytic full nonadiabatic coupling (`NACME`, `N`), multi-root transition dipoles (`SPEC`), and consecutive-step nonadiabatic molecular dynamics (`NAMD`).

All optimizations are **strictly JSON-controlled** (`"casscf_opt"`, `"smith_opt"`, `"namd"`, `"namd_session"`) with **zero non-OMP environment variables** and **zero `LD_PRELOAD` wrappers**, while preserving exact mathematical equivalence to upstream BAGEL `main`.

---

## Release Documentation Index

| Document | Contents |
| :--- | :--- |
| [README.md](README.md) | Top-level overview, headline speedups, build & runtime quickstart, citation & GPLv3+ license |
| [Fixed CPU XMS driver](docs/xms_opt/XMS_CPU.md) | Build and verify the separate single-target, full-virtual driver with OpenMP settings only |
| [CPU acceleration and accuracy](docs/xms_opt/XMS_CPU_ACCELERATION_CN.md) | Derivation, 14 historical matched configurations and the TPE gradient reproducibility limit |
| [docs/xms_opt/JSON_REFERENCE.md](docs/xms_opt/JSON_REFERENCE.md) | Complete source-verified manual for every `"casscf_opt"`, `"smith_opt"`, `"rma_scratch"`, `"namd"`, `"namd_session"`, and method-level JSON option |
| [docs/xms_opt/BENCHMARKS.md](docs/xms_opt/BENCHMARKS.md) | Verified multi-architecture benchmarks (`2–32 cores`), stage breakdowns, strong scaling, and atom-following NAMD trajectory audits |
| [docs/xms_opt/CHANGELOG_AND_COMMITS.md](docs/xms_opt/CHANGELOG_AND_COMMITS.md) | Release notes (`v1.0.0`), Git tag/branch lineage (`v0.1.0-wave1` → `v1.0.0`), complete Wave 1–6 commit index, and scope boundaries |
| [examples/xms_opt/README.md](examples/xms_opt/README.md) | Validated pure-JSON templates for `E+F+N` (Det & Native CSF), `SPEC`, persistent `namd_session`, and `namd_self_test` |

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
