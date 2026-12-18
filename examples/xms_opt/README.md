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

For Native Singlet CSF examples (`02` and `03`), generate `cas12-10.bgcsf` once before running:

```bash
python3 tools/csf_table/generate_bgcsf.py --norb 10 --nelec 12 --out cas12-10.bgcsf
```

## Included Examples

| File | System & Method Specification | Demonstrates |
| :--- | :--- | :--- |
| [01_single_point_efn_det.json](01_single_point_efn_det.json) | `Fulvene \| SA3-CAS(6,6)-XMSCASPT2 / cc-pvdz (DF:cc-pvdz-jkfit)` | Determinant-basis `E + F(S1) + full NACME(S0,S1)` with automatic `A1` `orth_residual`, `aibj_schur`, `lambda_batch`, `Block-FGMRES`, and single-pass batched `GradInt`. |
| [02_large_cas_efn_native_csf.json](02_large_cas_efn_native_csf.json) | `Oxazole \| SA8-CAS(12,10)-XMSCASPT2 / aug-cc-pvdz (DF:aug-cc-pvdz-jkfit)` | Large-CAS singlet Native CSF (`ci_basis: "csf"`) `E + F(S1) + full NACME(S0,S1)` with two-level state parallelism and multi-lane SIMD `Z-CASSCF`. |
| [03_absorption_spectrum_spec.json](03_absorption_spectrum_spec.json) | `Oxazole \| SA8-CAS(12,10)-XMSCASPT2 / aug-cc-pvdz (DF:aug-cc-pvdz-jkfit)` | Multi-root absorption spectrum (`S0 -> S1..S4` transition dipoles / oscillator strengths with `ciderivative: false`, triggering automatic `nocider_prune: true`). |
| [04_namd_session_atom_following.json](04_namd_session_atom_following.json) | `Fulvene \| SA3-CAS(6,6)-XMSCASPT2 / cc-pvdz (DF:cc-pvdz-jkfit)` | Persistent in-memory 2-frame `namd_session` using strict **Atomic-Following Orbital Transfer (`load_ref` with `continue_geom: false`, 原子随动轨道传递)**, Cayley/ASPC MO extrapolation, Givens CI transport, roofline-gated physical PT2 amplitude transport, Z-CASSCF transport, and `zthresh = 1e-10`. |
| [05_namd_self_test.json](05_namd_self_test.json) | Minimal built-in self-test (`sto-3g`) | Verifies `cross_ovlp_calls == 0`, 3rd-order Cayley MO extrapolation, 4-index amplitude rotation invariance, and `sigma_min` fallback guards. |

For every parameter's defaults and bounds, see [docs/xms_opt/JSON_REFERENCE.md](../../docs/xms_opt/JSON_REFERENCE.md).
