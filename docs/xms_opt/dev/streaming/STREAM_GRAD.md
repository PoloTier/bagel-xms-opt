# Streaming CASPT2 gradient densities

Use `grad_opt` inside the `caspt2` method object of a `force`, `nacme` or `forces` job. In [example 01](../../../../examples/xms_opt/01_single_point_efn_det.json), the path is `bagel[1].method[0].grad_opt`. The options are independent of `smith_opt` and `casscf_opt`. No new environment variables are required.

## Choosing a schedule

Omit the block to let the gradient driver choose storage and group sizes. Use this fragment for a small, auditable streamed run.

```json
{
  "grad_opt": {
    "effective_density_storage": "streamed",
    "target_tile": 1,
    "aux_tile": 4,
    "df_tile_memory_mib": 1,
    "shell_schedule": "weighted",
    "shell_chunk": 7,
    "audit_triples": true
  }
}
```

For two compatible targets, this requests one target at a time **inside** the derivative integral loop. When the response factors for both targets fit, each shell triple is evaluated once. Add `"response_group": 1` to force two separate passes. To compare against full density materialization use `"grad_opt": {"effective_density_storage": "resident"}`. Adding `"memory_mib": 1` to that object intentionally makes the Fulvene gradient plan infeasible.

| Key | Default | Meaning |
|---|---|---|
| `effective_density_storage` | `auto` | `resident` materializes complete `qrs` tensors. `streamed` retains corrected `qri` factors and reconstructs both orientations for a shell triple. `auto` tries the largest eligible response group first, preferring resident storage when it fits the budget and batching heuristic. |
| `memory_mib` | Available allowance | Upper bound on the gradient driver's local estimate for its response group, effective density construction and derivative contraction. It intersects available memory and any active job allowance. |
| `df_tile_memory_mib` | Remaining local allowance | Upper bound on density panel storage summed over all derivative workers. The planner narrows the target tile and then reduces workers as needed. |
| `response_group` | Eligible requests | Maximum simultaneous responses across the CASPT2 gradient batch. Each group prepares its own Y, Z and effective densities, then performs one pass. |
| `target_tile` | Group size | Maximum targets per derivative density panel. Each live integral batch is consumed by all target tiles before it is released. |
| `aux_tile` | Whole shell | Upper bound in auxiliary functions. Every panel uses a single complete shell. If that shell exceeds the cap, it is indivisible and the actual maximum width and overrun flag are recorded. Storage checks use the complete shell. |
| `shell_schedule` | `auto` | `auto` uses the release's `dynamic` dispatch. `weighted` first sorts triangular AO pairs by estimated work using primitive counts, contraction counts and angular momentum. No new screening is applied. |
| `shell_chunk` | `16` | Maximum number of three-center tuples per dynamically dispatched chunk. |
| `audit_triples` | `false` | Enable a bit map of canonical shell tuple IDs. Duplicate IDs or missing evaluations fail the run. Limited to 16,777,216 triples. |

Numeric controls are positive integers up to 2,147,483,647. A MiB is 1,048,576 bytes. Unknown keys, duplicate keys and invalid options are errors. A forced storage choice is never replaced by the other storage mode. Streamed evaluation requires one MPI rank, a standard analytic molecular derivative layout and a complete local response block. DKH, finite nuclei and hyperfine requests use the single-target resident path in auto mode. Jobs without CI derivatives produce their transition properties without a derivative pass.

## Memory and numerical ordering

Let `q` count auxiliary functions, `n` count AOs, `o` count occupied orbitals including the active space, and `g` be the number of targets retained by one response group. The resident three-center density costs `8 g q n²` bytes. The streamed group holds `8 g q o n` bytes of corrected responses plus separable factors. It also holds full `qq[q,q]` matrices and the one-electron AO matrices. The three shared half transforms alone use `24 q o n` bytes. The [lifetime inventory](MEMORY_LIFETIMES.md) lists additional intermediates.

Each worker uses at most `16 b t r²` bytes of streamed density scratch for a target tile of width `b`, maximum auxiliary shell size `t` and maximum AO shell size `r`. The resident path needs one summed panel per target. Worker gradients, derivative integral storage and shell lists are separate. The local estimate includes temporary density and metric arrays, pending response storage, shell metadata and private derivative work. It cannot bound all library workspaces or other stages such as PT2, CI and Z. The cold job preflight uses its own stage model. An explicit job allowance may reject a run before gradient planning starts.

[Effective density preparation](../../../../src/smith/caspt2grad.cc) forms the initial metric density from the uncorrected response and `halfjj`. It applies the original `cd0`, `cd1` and `sepd` updates, including the off-diagonal metric entries. The [contraction](../../../../src/grad/gradeval_base.cc) reconstructs each orientation from the corrected response as

```text
D(Q,R,S) = sum_i qri(Q,i,S) C(R,i) + cd0(Q) d1ao(R,S)
```

The density entering the derivative is `D(Q,R,S) + D(Q,S,R)`. The same-shell scale, center permutations, one-electron and nuclear terms, and final NACME gap division follow the release. The two-index metric contraction still traverses all required shell pairs.

## Auditing a run

With `grad_opt` or `xms_memory` active, read the `XMS_GRADINT` JSON lines on stderr. Each `pass` identifies its schedule, starting request index, actual target count, tile width, shell widths, worker count, evaluated triples, panel bytes, planned peak and contraction time. `response_bytes` is the storage estimate for the retained responses in the pass. `regenerated_bytes` counts both reconstructed AO orientations over the triangular shell domain. The current response store uses memory, so its external I/O counters are zero. A `summary` gives the completed pass count per gradient driver call.

For `S` AO shells and `A` auxiliary shells, verify `evaluated = S (S+1) A / 2` for every unscreened pass, even when the tile is narrower than the group. At `S=236`, `A=328` this is 9,172,848 tuples. Production enumeration stores only AO and metric pairs. Turn on the tuple audit for small references to detect a duplicate paired with an omission.

Run the comparisons on a compute node with the release and candidate binaries built for the same platform. Use separate new output directories.

```bash
python3 tools/xms_memory/test_gradient.py "$RELEASE" "$CANDIDATE" "$WORK/grad"
python3 tools/xms_memory/test_compat.py "$RELEASE" "$CANDIDATE" "$WORK/compat" --csf-table "$CSF_TABLE"
python3 tools/xms_memory/test_oxazole.py "$RELEASE" "$CANDIDATE" "$WORK/oxazole" --csf-table "$CSF_TABLE"
```

The first command compares resident and streamed E/F/N, target tiling, grouped replay, weighted scheduling, repeated and reversed requests, independent single targets and expected refusals. It sets `zthresh=1e-11` and `casscf_opt.z_verify_residual=true` on both binaries. Reducing the response group can replace a block solve with scalar Z solves. In a Fulvene comparison at the example's `1e-8` threshold both solves converged, yet the largest full NACME difference reached `1.581e-7`, above the `1.4e-7` regression limit. The driver retains the caller's chosen Z threshold. The smaller `target_tile` alone leaves the Z solve intact.

The second command compares the LiF XMS regression inputs, both NAMD examples and the native CSF spectrum. Supply a CAS(12,10) BGCSF01 table for example 03 or explicitly record its omission with `--skip-spec`. Both binaries use the repository's absolute path to the JKFIT file for SPEC, since the pinned release omitted that basis from installation. Add `--finite` to compare all six LiF gradient components with central energy differences from the release at 0.001 and 0.0005 bohr for real, imaginary and zero shifts. Per-run JSON inputs and logs remain in each directory alongside the aggregate `summary.json`.

Use `--finite-only` in place of `--csf-table` for an isolated finite-difference run. The analytical and numerical inputs use the same `smith.thresh=1e-8` and CAS threshold of `1e-10`. The analytical run requests `zthresh=1e-10`. The finite-difference comparison uses the upstream LiF tolerance of `1e-5` in [test_force.cc](../../../../src/testimpl/test_force.cc).

The third command uses [example 02](../../../../examples/xms_opt/02_large_cas_efn_native_csf.json) to compare all eight oxazole energies, the S1 gradient and the full S0/S1 NACME. It keeps the shipped `1e-8` CASSCF and Z thresholds. Both candidate runs enable Fock factor reuse and residual checks. The streamed run sets `target_tile=1`. Check the two native Z residual records and the one-pass tuple audit in `summary.json`. The timeout is 600 seconds per process.

## Fulvene traversal check

IKKEM job `4804390` used 16 workers on `cu282` and the matched `1e-11` Z threshold above. The AO and auxiliary shell counts were 30 and 42. Each pass verified all 19,530 tuple IDs. The values below describe a single verification run. The density column counts all worker buffers in bytes, separate from the response store.

| Mode | Response groups | Inner target tile | Evaluations | Density bytes | Maximum exported NACME difference |
|---|---|---:|---:|---:|---:|
| Resident | 2 | 2 | 19,530 | 230,400 | 1e-10 |
| Streamed, dynamic | 2 | 1 | 19,530 | 230,400 | 0 |
| Streamed, weighted | 2 | 2 | 19,530 | 460,800 | 1e-10 |
| Streamed, dynamic | 1 + 1 | 1 | 39,060 | 230,400 | 3e-10 |
| Streamed, weighted, reversed and repeated requests | 5 | 2 | 19,530 | 460,800 | 5e-10 |
| Streamed, dynamic, reversed and repeated requests | 3 + 2 | 2 | 39,060 | 460,800 | 3e-10 |

All reported energy differences were zero at export precision. The two-target resident and streamed response estimates were 121,633,920 and 30,249,504 bytes respectively. The maximum auxiliary width was 25 functions despite an intentionally smaller one-function cap. Single force, full NACME and unweighted requests agreed at export precision. The impossible resident budget, zero width and unknown-key cases exited with status 2.

## Independent LiF gradient check

IKKEM job `4804423` on `cu268` compared the streamed analytical ground-state gradient with gradients from the pinned release's finite-difference energy driver. All three true Z residuals were below `3e-11`. The table gives the largest absolute difference across six signed Cartesian components in Hartree per bohr.

| Shift | 0.001 bohr | 0.0005 bohr |
|---|---:|---:|
| Real, 0.2 | 7.10e-9 | 2.36e-8 |
| Imaginary, 0.2 | 1.90e-9 | 2.98e-8 |
| Zero | 6.80e-9 | 2.38e-8 |

An exploratory real-shift run with `smith.thresh=1e-10` stalled in the redundant-basis λ iteration before derivative contraction. The table uses the matched `1e-8` SMITH threshold specified above.
