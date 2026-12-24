# Validated Pure-JSON Example Templates (`v1.0.0`)

All examples below use **pure JSON configuration** (`"casscf_opt"`, `"smith_opt"`, `"namd"`, `"namd_session"`), requiring **zero non-OMP `BAGEL_*` environment variables** and **zero `LD_PRELOAD` wrappers**.

## Runtime Setup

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
```

For [example 07](07_cas12_row_efn.json), generate the larger singlet table
in the run directory. The case uses the native RDM and CI row kernels
for SA8-CAS(12,12). The explicit Z workspace admits a longer restart.
The input sets `zthresh=1e-11` for derivative comparisons across restart
lengths. See the [qualification report](../../docs/xms_opt/dev/streaming/STREAMING.md)
for memory measurements and the limits of the reference comparison.

```bash
python3 tools/csf_table/generate_bgcsf.py --norb 12 --nelec 12 --out cas12-12.bgcsf
BAGEL examples/xms_opt/07_cas12_row_efn.json
```

For Native Singlet CSF examples (`02` and `03`), generate `cas12-10.bgcsf` once before running:

```bash
python3 tools/csf_table/generate_bgcsf.py --norb 10 --nelec 12 --out cas12-10.bgcsf
```

## Optional memory checks for example 01

The development build accepts one additional top-level field beside `"bagel"`. These
fragments show alternative values for that field in the Fulvene example.

| Intended run | Field to add |
|---|---|
| Automatic resident preflight and trace | `"xms_memory": {}` |
| Size the molecule and stop before the AO build | `"xms_memory": {"memory_mib": 4096, "dry_run": true}` |
| Run the resident path if its estimates fit | `"xms_memory": {"memory_mib": 16384}` |
| Exercise a refusal before allocating AO DF | `"xms_memory": {"memory_mib": 0}` |
| Stop after a cold AO sample | `"xms_memory": {"ao_storage":"computed","ao_tile":1,"ao_probe":true}` |
| Form MO integrals in requested blocks | `"xms_memory": {"memory_mib":4096,"direct_df":true,"factor_cache_mib":16}` |

For a dry run, inspect `plan.feasible` in the `XMS_MEMORY` records on stderr.
The projected panel model includes future kernels. The implementation uses
the execution plan for the selected storage modes.

For a small disk-backed run, use [example 06](06_streamed_efn_det.json)
or add this object at the root beside `bagel` in example 01.
The example uses a fresh working directory on a disk filesystem.

```json
{
  "xms_memory": {
    "memory_mib": 4096,
    "ao_storage": "file",
    "ao_tile": 13,
    "scratch_dir": ".",
    "scratch_mib": 100,
    "direct_df": true,
    "factor_cache_mib": 16
  }
}
```

Merge the following settings into the existing CASPT2 method. Keep the
original `smith` object, geometry and targets. Use the same CASSCF and
Z thresholds for the reference comparison.

```json
{
  "thresh": 1e-10,
  "thresh_micro": 1e-7,
  "zthresh": 1e-11,
  "smith_opt": {"enabled": true, "lambda_rhs_tile": 1, "fock_factor_reuse": true, "aibj_stream": "auto"},
  "casscf_opt": {
    "enabled": true, "z_verify_residual": true,
    "z_memory_mib": 128, "z_target_tile": 1, "z_block_max_columns": 16
  },
  "grad_opt": {
    "effective_density_storage": "streamed", "target_tile": 1, "aux_tile": 1,
    "df_tile_memory_mib": 1, "audit_triples": true
  }
}
```

[test_stream.py](../../tools/xms_memory/test_stream.py) creates these inputs
and checks the release outputs, shell visits, storage and cleanup.
For a separate lambda factorization experiment, keep resident integrals and
use `"smith_opt": {"enabled":true, "lambda_batch":"on", "gradient_factorization":"canonical", "lambda_rhs_tile":3, "canonical_target_tile":2}`.
See the [JSON reference](../../docs/xms_opt/JSON_REFERENCE.md) and
[qualification results](../../docs/xms_opt/dev/streaming/STREAMING.md).

## Included Examples

| File | System & Method Specification | Demonstrates |
| :--- | :--- | :--- |
| [01_single_point_efn_det.json](01_single_point_efn_det.json) | `Fulvene \| SA3-CAS(6,6)-XMSCASPT2 / cc-pvdz (DF:cc-pvdz-jkfit)` | Determinant-basis `E + F(S1) + full NACME(S0,S1)` with automatic `A1` `orth_residual`, `aibj_schur`, `lambda_batch`, `Block-FGMRES`, and single-pass batched `GradInt`. |
| [02_large_cas_efn_native_csf.json](02_large_cas_efn_native_csf.json) | `Oxazole \| SA8-CAS(12,10)-XMSCASPT2 / aug-cc-pvdz (DF:aug-cc-pvdz-jkfit)` | Large-CAS singlet Native CSF (`ci_basis: "csf"`) `E + F(S1) + full NACME(S0,S1)` with two-level state parallelism and multi-lane SIMD `Z-CASSCF`. |
| [03_absorption_spectrum_spec.json](03_absorption_spectrum_spec.json) | `Oxazole \| SA8-CAS(12,10)-XMSCASPT2 / aug-cc-pvdz (DF:aug-cc-pvdz-jkfit)` | Multi-root absorption spectrum (`S0 -> S1..S4` transition dipoles / oscillator strengths with `ciderivative: false`, triggering automatic `nocider_prune: true`). |
| [04_namd_session_atom_following.json](04_namd_session_atom_following.json) | `Fulvene \| SA3-CAS(6,6)-XMSCASPT2 / cc-pvdz (DF:cc-pvdz-jkfit)` | Persistent in-memory 2-frame `namd_session` using strict **Atomic-Following Orbital Transfer (`load_ref` with `continue_geom: false`, 原子随动轨道传递)**, Cayley/ASPC MO extrapolation, Givens CI transport, roofline-gated physical PT2 amplitude transport, Z-CASSCF transport, and `zthresh = 1e-10`. |
| [05_namd_self_test.json](05_namd_self_test.json) | Minimal built-in self-test (`sto-3g`) | Verifies `cross_ovlp_calls == 0`, 3rd-order Cayley MO extrapolation, 4-index amplitude rotation invariance, and `sigma_min` fallback guards. |

For every parameter's defaults and bounds, see [docs/xms_opt/JSON_REFERENCE.md](../../docs/xms_opt/JSON_REFERENCE.md).
