# Quick Start — Accelerated Exact XMS-CASPT2 / DF-CASSCF / Native CSF

> For the full documentation catalog and code-status matrix, see [docs/xms_opt/README.md](README.md).
> For the project home page and headline benchmarks, see [README.md](../../README.md).

This guide covers building and running **BAGEL 1.2.0 (`release/v1.0.0` + post-`v1.0.0` updates)** with pure-JSON configuration (**zero non-OMP environment variables**, **zero `LD_PRELOAD` wrappers**) while preserving exact mathematical equivalence to upstream BAGEL `main`.

---

## 1. Build BAGEL

Build out-of-tree into `./build` and install into `./install`:

```bash
chmod +x scripts/build_local.sh
BOOST_DIR=/opt/boost_mpi MPI_IMPL=intel JOBS=4 ./scripts/build_local.sh
```

> **OpenMP Runtime Check**: `scripts/build_local.sh` links with `-Wl,--as-needed` so GCC + Intel MKL toolchains load only `libiomp5.so` without a duplicate `libgomp.so.1`. Verify with `ldd install/bin/BAGEL | grep -E 'iomp|gomp'`.

Build outputs:
- `./install/bin/BAGEL`
- `./install/lib/libbagel.so.0`
- `./install/share/*.json` (bundled basis and DF-basis definitions)

---

## 2. Run Your First Calculation (`E + F + full NACME`)

Set only standard OpenMP/MKL threading variables:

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

---

## 3. Optional: Native Singlet CSF (`BGCSF01`) for Large Active Spaces

For singlet active spaces (`nspin = 0`, recommended for `CAS(8,8)` and larger), generate the sparse spin-adapted excitation table once:

```bash
python3 tools/csf_table/generate_bgcsf.py --norb 10 --nelec 12 --out cas12-10.bgcsf
BAGEL examples/xms_opt/02_large_cas_efn_native_csf.json
```

Minimal production JSON block activating the full optimization stack (`casscf_opt` + `smith_opt`):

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

---

## 4. Memory-Bounded & Streamed Runs (Post-`v1.0.0`)

For large basis sets or tight RAM budgets (e.g., `32–128 GiB` nodes), add a top-level `"xms_memory"` block beside `"bagel"` and run from a writable working directory:

```bash
mkdir run-06 && cd run-06
BAGEL /path/to/examples/xms_opt/06_streamed_efn_det.json
```

- Preflight & dry-run sizing: `"xms_memory": {"memory_mib": 65536, "dry_run": true}`
- Zero-`aibj` RI streaming activates automatically via `"smith_opt": {"aibj_stream": "auto"}` when $8 c^2 v^2 > 512\text{ MiB}$.
- See [streaming/README.md](dev/streaming/README.md) and [JSON_REFERENCE.md](JSON_REFERENCE.md) for `xms_memory`, `grad_opt`, `q_cache`, `k_panel_mode`, `z_panel_mode`, and `z_memory_mib`.

---

## 5. Cross-Geometry Orbital Transfer Policy (NAMD / Reaction Paths)

Always propagate orbitals across geometries using **Atomic-Following Orbital Transfer (`load_ref` with `continue_geom: false`, 原子随动轨道传递)** or a persistent `"title": "namd_session"` block, which applies the atomic-centered Löwdin symmetric orthogonal mapping $C_{\text{new}} = S_{\text{new}}^{-1/2} S_{\text{old}}^{1/2} C_{\text{old}}$. Fixed-geometry cross-AO overlaps (`intor_cross` / `MixedBasis<OverlapBatch>`) are strictly forbidden (`allow_cross_overlap: false`, `cross_ovlp_calls == 0`).

```json
{ "title": "load_ref", "file": "previous_step", "continue_geom": false }
```

See [examples/xms_opt/04_namd_session_atom_following.json](../../examples/xms_opt/04_namd_session_atom_following.json) and [examples/xms_opt/05_namd_self_test.json](../../examples/xms_opt/05_namd_self_test.json).

---

## 6. Optional: Separate Fixed-Orbital `xms-cpu` Driver (Post-`v1.0.0`)

For fixed converged CASSCF orbitals, single-target full-virtual SS-SR XMS-CASPT2 energies and S₁ gradients can be run with the separate `xms-cpu` driver (`tools/xms_cpu/`). See [xms_cpu/XMS_CPU.md](dev/xms_cpu/XMS_CPU.md) for build commands, replay verification, and scope limits.

---

## Next Steps

| Task | Documentation |
| :--- | :--- |
| Browse all docs & code-placement status | [Documentation Index](README.md) |
| Configure every JSON option & default | [JSON Parameter Reference](JSON_REFERENCE.md) |
| Review `v1.0.0` → Post-`v1.0.0` evolution | [Timeline](TIMELINE.md) · [Post-`v1.0.0` Changelog](CHANGELOG_POST_V1.md) · [`v1.0.0` Changelog](CHANGELOG_AND_COMMITS.md) |
| Inspect verified benchmarks & scaling | [`v1.0.0` Benchmarks](BENCHMARKS.md) · [Streaming Performance](dev/streaming/PERFORMANCE.md) |
| Adapt validated input templates | [XMS-CASPT2 Examples](../../examples/xms_opt/README.md) |
