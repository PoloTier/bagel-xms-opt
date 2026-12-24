# Reusing whitened AO integrals in RHF and CASSCF

The optional `xms_memory.q_cache` stores the upper triangle of each
whitened AO matrix during one cold, single-rank, real DF reference.
The default is `off`. Use the following top-level settings to keep the Q
matrices in memory and avoid both raw and whitened AO scratch files.

```json
{
  "xms_memory": {
    "memory_mib": 65536,
    "ao_storage": "computed",
    "ao_tile": 16,
    "q_cache": "memory"
  }
}
```

| Raw AO storage | Q cache | Scratch for AO integrals | Lifetime |
|---|---|---|---|
| `computed` | `memory` | None | One Q array during the reference. Regenerate raw panels for consumers that still require them. |
| `file` | `memory` | One raw file | Keep the raw file for later stages and the Q array for the reference. |
| `computed` | `file` | One Q file | Read Q tiles during the reference. Regenerate raw panels as needed. |
| `file` | `file` | Two files | The raw file survives the reference. Only the Q file closes at that boundary. |

Set `scratch_dir` and `scratch_mib` inside `xms_memory` for rows with files.
Each tensor has `8*q*n*(n+1)/2` bytes for `q` auxiliary functions and `n`
AOs. The 928 AO, 4560 auxiliary 2TPE fixture needs 15,724,922,880 bytes
per tensor. The 1556 AO, 5752 auxiliary fixture needs 55,741,297,536
bytes per tensor. Allow 16000 and 54000 MiB per file respectively.
When both stores use files, set `scratch_mib` to cover their sum.
Tmpfs is rejected. File creation reserves disk space and unlinks the
directory entry. Linux controls file page residency. Clean file pages
can still contribute to cgroup memory. No code requests page eviction.

## What can share a pass

For each panel the builder multiplies the full auxiliary dimension by
the same inverse square root of the metric as the raw implementation.
During a managed reference with a local positive-threshold Coulomb metric,
the builder applies the eigenvectors, inverse square roots of retained
eigenvalues and the reverse rotation in separate steps. It uses the same
cutoff as the dense inverse square root. The reference holds an extra
`8*q*(q+1)` bytes of spectral factors. Q construction also uses one
`8*q*max_panel_pairs` byte projected panel in memory or file mode.
The raw reference route uses a temporary block of at most 256 columns.
The factors are released at the reference boundary. See the
[AO and Z checks](../xms_cpu/XMS_CPU_STABILITY_CN.md) for the measured sensitivity.
The resulting symmetric matrix for one auxiliary row is L(Q).
For RHF, let B(Q) = L(Q) C. One pass over Q accumulates both
`2 * <C,B(Q)> * L(Q)` for J and `B(Q) B(Q)^T` for K with the requested
scales and sign. A separate density D uses `<D,L(Q)>` for J and keeps
both off-diagonal contributions even if D is asymmetric. K still uses
the coefficients of the exchange density. The initial RHF solve inside
CASSCF passes on its reference without retaining gradient halves.
A caller that requests a half receives the original unscaled
`[Q, occupied, AO]` column-major layout.

During a core Fock build that saves halves, a single multiplication
`L(Q) [C | A]` supplies both the closed and active orbitals. Only the
closed columns contribute to this Fock. The active half supplies the
second transform for the CI integrals and the macro Hessian directly.
Natural orbital rotations also update the stored active coefficients.
If a later consumer requests raw one-external-index integrals, the
first request computes them from these coefficients and raw panels.
This avoids inverting the metric. No screening threshold changes.

For automatic projected exchange with a Q cache and `0 < nactive <= nclosed`
within BLAS size limits, each macro iteration packs the occupied weights
`[[2 CC, CA], [AC, 0]]` once per Q for term 2. Each micro iteration
forms the closed and active rows of `[LC | LA]^T [Tc | Ta_g]` for
each Q. The two block traces provide J. Swapping and scaling off-diagonal
entries in place supplies exchange term 1 in the same back transforms.
With profiling enabled, `JK1` times this combined step, `J` is zero and
`K` covers term 2. Compare `hc + J + K + JK1` across implementations.
Other shapes use separate J and K. Explicit `casscf_opt.k_panel_mode=half`
and `direct` select the [panel routes](CASSCF_DIRECT_DF.md) and keep J
and term 1 separate. Active J, active pair matrices and batched denominator
sources can also use L(Q).

The memory array is column-major with packed AO pairs contiguous
within Q. The file order is auxiliary tile, AO panel, Q within tile,
then packed pair. A read brings in a complete auxiliary tile. Each
worker normally expands one upper triangle for symmetric BLAS. With MKL
and at least 512 AOs the in-memory builder folds the two diagonal triangles
into one rectangle and stores the off-diagonal block beside it. Workers can
then consume the packed data directly. The trace records `folded`.

The maximum tile width is 64. File reads target 128 MiB with at least
one Q per tile. The in-memory path has no read buffer, so it keeps
at least one Q per worker up to the width and auxiliary count limits.
The file builder groups consecutive tiles for BLAS with a 64 MiB target
and a minimum of one tile. It never allocates the entire Q array on
the file path. The source kernel limits packed output to 128 MiB
or one column, whichever is larger. Each additional group needs another
full read of the Q file.

## Memory accounting and lifetime

The trace emits `q_cache_plan` before the AO integrals. Its
`estimate_bytes` covers the metric, the memory tensor if applicable and
the largest estimate for construction, the atomic guess, core Fock,
rotation and the fused projected micro-Hessian. The core estimate includes
both saved halves. For automatic cached exchange the plan reports
`joint_pair_bytes` for the packed weights and a reusable pair buffer.
Each has a separate runtime reservation of `8*q*(nclosed+nactive)^2` bytes.
The initial CC product uses the same pair buffer. The trace reports
`fits_allowance` even in a dry run. Other reference data, BLAS internals,
allocator overhead and file page residency can raise the observed peak.
The managed allocation checks still apply while the job runs.

The reference drops the old core and active halves before replacing the CI integrals.
The final core matrix can survive in FCI without keeping that half alive.
A shared owner keeps the reservation for any outstanding borrower.
At the reference boundary the `q_cache` record reports Fock calls,
saved core halves, active halves, projection calls, source columns and logical Q file reads.
The raw `ao_panels` counters are separate. MO, PT2, Z and gradient
stages do not access this Q cache. The SMITH `direct_df` setting and
[Z batching](STREAM_Z.md) are independent.

## Verification

Run the [Q cache comparison](../../../../tools/xms_memory/q_cache/check.py)
with a release executable, the new executable and an empty work path.
The test checks storage combinations, scratch refusals, cache lifetime,
true Z residuals and signed energy, force and NACME differences on Fulvene.
See the [2TPE guide](CASSCF_DIRECT_DF.md#reproduction) for commands and
large-system inputs.
