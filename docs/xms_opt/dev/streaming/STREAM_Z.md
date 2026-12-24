# Bounding the Z-CASSCF solve

Place the following fragment on the CASPT2 method inside the gradient input.
The limits apply to one rank. Both the single-target and batch gradient
drivers install them for the duration of the call.

```json
{
  "casscf_opt": {
    "enabled": true,
    "z_batch": "on",
    "z_memory_mib": 128,
    "z_block_max_columns": 24,
    "z_target_tile": 2
  }
}
```

All three new limits are optional positive decimal integers. Zero, a minus
sign, fractional input and integer overflow cause a preflight refusal.
`casscf_opt.enabled=false` disables these method overrides. The job-wide
`xms_memory` limit still applies when configured.

| Key | Effect |
| --- | --- |
| `z_memory_mib` | Cap the estimated simultaneous Z solver workspace in MiB. Intersect this with the available job budget. When omitted, the default V and Z basis limits are 384 MiB for block FGMRES and 256 MiB for native single-target FGMRES. An explicit value replaces these basis defaults. |
| `z_block_max_columns` | Limit the number of retained preconditioned directions per cycle. The default block cap is 96 columns. A larger explicit cap can raise this to 512 when the workspace permits. Concurrent RHSs remain capped at 96 and native single-target solves at 64 columns. |
| `z_target_tile` | Limit simultaneous right-hand sides within a compatible operator and projection group. Each target keeps its own threshold, iteration limit and original result position. |

The existing `z_workspace_mib` controls a projection cache. Use
`z_memory_mib` for the solver budget. The existing `z_batch` policy can
select a sequential solve, for example for a singleton or a large
determinant expansion in automatic mode. The sequential determinant path
preflights its LinearRM history and fallback together. Its history length
follows the iteration settings independently of `z_block_max_columns`.

For a slowly converging large active space, increasing the column cap
alone may have no effect. For example, two active RHSs and a vector of
1,812,580 doubles fit 12 columns in the default 384 MiB basis allowance.
At 512 columns the two bases alone need 14,892,157,280 bytes. Request a
suitable `z_memory_mib` for all simultaneous solver buffers and inspect the
selected `columns` in each `Z_MEMORY` record. The solver reserves the final
Hessian action of each cycle for an exact audit within `maxziter`.

## Planning and restarts

The [planner](../../../../src/grad/z_memory_plan.h) takes the actual response
length `z = m² + ci`. Here `m` counts retained MO columns and `ci` is the
determinant vector length or the loaded CSF row count times the reference
state count. The response length must fit a signed LP64 BLAS integer.
The planner considers successively narrower groups and shorter bases.
For block width `b`, the retained column count `j` is a positive multiple
of `b`. It prefers a group with room for two full steps when one is
available, and allows a single step if necessary.

| Solve | V columns `ld` | V and Z bytes | QR and small dense work bytes |
| --- | --- | --- | --- |
| Block FGMRES | `j + b + 1` | `8 z (2 j + b + 1)` | `8 ld (16 ld + 128)` |
| Native single FGMRES | `j + 1` | `8 z (2 j + 1)` | `8 ld (ld + 8)` |

The [production action estimate](../../../../src/grad/cpcasscf.cc) in `z_problem`
covers response outputs, reference pairs, DF and AO scratch, thread-private
reductions and CI excitation work. The fixed charge adds `8 z (16 b + 4)`
bytes for sources, guesses, defects, operator images, trial buffers and
residual checks. These estimates describe managed solver work. Caller-owned
gradients and half transforms, other application objects, library scratch
and allocator overhead can also contribute to process RSS.

At each restart the solver releases the previous basis and small dense work,
queries the available budget again and replans with the remaining targets.
It retains the original fixed charge for live sources and retired results.
If even one complete step for one RHS cannot fit, the diagnostic gives the
minimum bytes and the allowance. A job budget also enables workspace
reservations through the shared ledger.

With a Z limit or job budget active, the solver avoids growing a cross-target
recycling space and requires the final true residual to pass each target's
threshold. Check the sum of `orbital_rms` and `scaled_ci_rms` in
`Z_TRUE_RESIDUAL`. The `Z_MEMORY` records report the choice before allocation
and the V and Z capacities during `block_restart` or `native_restart`.
For those cycles, `live_bytes = fixed_bytes + qr_bytes + basis_bytes`.

## Verification on ikkem

Run builds and tests only through `hpcr -H ikkem` on a Slurm compute node.
Adjust the remote checkout, executable and CSF table paths, and activate
the runtime environment in the batch job. The [cold comparison
instructions](../../../../tools/xms_memory/README.md) describe the CAS(6,6)
table. Omit `--csf-table` for determinant-only checks.

```bash
hpcr -H ikkem run 'cd ~/bagel-xms-opt && sbatch --parsable <<\BATCH
#!/bin/bash
#SBATCH --partition=cpu
#SBATCH --qos=cpu-short
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=20
set -euo pipefail
out="$PWD/build/z-$SLURM_JOB_ID"
candidate="$PWD/build/src/BAGEL"
table="$PWD/build/cas66.bgcsf"
mkdir -p "$out"
g++ -std=c++14 -O2 -I. tools/xms_memory/test_z_plan.cc -o "$out/test_z_plan"
"$out/test_z_plan"
python3 tools/xms_memory/test_z.py "$candidate" "$out/fulvene" --csf-table "$table"
BATCH
'
```

The standalone test covers one-byte boundaries, reduced restart widths,
LP64 and overflow. The Fulvene driver compares energy, force and NACME
outputs against an uncapped run of the same binary. It checks actual
restart capacities and residuals, ledger release, and rejection of invalid
or infeasible limits before publication. Both runs use the same method
`zthresh=1e-11` and `casscf_opt.z_verify_residual=true`. The tighter
tolerance reduces variation from different Krylov stopping points in
the force and gap-scaled NACME. The driver retains the published error
limits for both observables. Its report is
`$out/fulvene/summary.json`.
