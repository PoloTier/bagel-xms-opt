# Direct contractions for PanelDF

The single-rank molecular PanelDF path can stream whole auxiliary shells for
two operations. These controls belong on the CASPT2 method in a cold XMS
calculation. Omit `k_panel_mode` and `z_panel_mode` for automatic selection.
Both require an active `xms_memory` block and a panel AO source.

```json
{
  "casscf_opt": {
    "enabled": true,
    "hessian": "df_projected",
    "k_panel_mode": "auto",
    "z_operator": "df_cached",
    "z_panel_mode": "auto",
    "z_batch": "on",
    "z_target_tile": 2,
    "z_verify_residual": true
  }
}
```

| Control | Operation | Automatic selection |
|---|---|---|
| `k_panel_mode` | Term 2 of projected exchange in the exact CASSCF micro-Hessian | Use [cached Q matrices](Q_CACHE.md) when enabled. Otherwise use direct contraction for computed AO panels if one half transform exceeds 2 GiB. Keep the original algorithm for file storage and smaller problems. |
| `z_panel_mode` | Term 1 of the orbital Z action, sequential or batched | Try direct contraction for computed panels of any size. With file storage, try it when one half transform exceeds 2 GiB. |

Both controls accept `half` to keep the half-transform algorithm and
`direct` to request the new contraction even on a file-backed problem.
A direct call generates its own AO tiles. Other consumers of the file
continue to operate normally. No explicit file page eviction is used.
Resident DFDist, native solvers and the THC exchange backend keep their
existing algorithms. Changing the two controls does not enable batching by
itself. See [Z target grouping and budgets](STREAM_Z.md).

## Contraction and workspace

Let `n`, `q`, `m` and `b` denote the AO count, auxiliary count, occupied
count and simultaneous RHS count. For each auxiliary function P, define
the symmetric AO matrix A(P). Both operations accumulate

```text
Y(v) += scale * sum_P (A(P) X(v)) W(P)
```

The integral generator and the packed triangular path share the shell-pair
list, Schwarz bounds, integral engine and diagonal convention. A worker
handles each auxiliary matrix with a single matrix multiply for all b
inputs. It updates thread-private targets and adds their sum to the
caller’s existing output. The ordering of sums differs from the original
algorithm. Check energies, forces, NACMEs and true residuals with tolerances.

* For Z, scale is 2. The metric acts on the occupied pair D. In the
  column-major layout W = D transpose times the inverse square root of
  the Coulomb metric. The operator can form W once per call or in tiles.
* For exchange, scale is -0.25. The macro cache already contains the
  metric factors for the closed and active targets. Repack one tile of
  these factors and fill the active-active block with zeros. The other
  projected exchange term still uses the original LC and LA caches.

The new buffers fit within the smaller of 2 GiB and one half transform
(`8*q*n*m` bytes). The bound includes the shell-pair list, an AO tile,
the occupied weights and two arrays of `threads*b*n*m` doubles. The target
tile width is 80 auxiliary functions, adjusted for complete shells and
the remaining budget. The original integral engine, BLAS workspaces and
caller-owned data are separate. A failed size check returns before
modifying either target. The existing half-transform fallback remains
available even when `direct` was requested.

A separate OpenMP/MKL optimization applies to all users of
`PanelDF::half_batch(..., true)`, including MO transforms. With at least
2048 auxiliary functions and eight workers it uses a shared matrix product
over contiguous columns, capped at 256 columns and budgeted at 256 KiB
per worker. These cutoffs are empirical. The benchmarks cover 558 and
4560 auxiliary functions on a 32-core allocation. Small metrics retain
per-worker products.

The `ao_panels` trace reports successful direct contractions as
`k_direct_calls`, `z_direct_calls` and `z_direct_rhs`. A larger RHS count
than call count confirms that at least one Z action shared the AO pass.
The `q_cache` record reports `projections` separately. A cached exchange
can therefore have zero `k_direct_calls`.


## Checking a build

For the release comparison, use separate empty output paths on disk and
the same worker placement for both executables. Run from the source tree.

```sh
python3 tools/xms_memory/q_cache/check.py "$release" "$candidate" qtest
python3 tools/xms_memory/z_panel/measure.py "$release" "$candidate" ztest
```

For a fixed reference compare signed forces, NACMEs and energies. Require
both true Z residuals to pass. Q caching is optional. The direct Z action
also provides the uncached control for testing reuse of raw AO panels
and occupied weights over the iterations of a single Z equation.
