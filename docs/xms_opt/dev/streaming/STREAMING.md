# Streaming XMS qualification on ikkem

Wave 1–3 extended the M0–M7 streaming infrastructure with **Zero-`aibj` RI-streamed Schur + Pass-3 density/Y** (`smith_opt.aibj_stream="auto"`), triangular shell-aligned `PanelDF` (with natural OS page cache, zero `POSIX_FADV_DONTNEED`), `casopt` / batched `Yrs` / `ZOrbitalCache` panel support, bounded `K=1` Block-FGMRES, RHF+DIIS `half_` release, and bounded inter-chunk Phase-B DF cache release. On IKKEM (`libbagel.so` SHA-256 `cb9b5ed62eefbf531573ef8de706cc7fe00bfa6ecb167cf6d0a37f3f7c483eea`):

* **1TPE cc-pVDZ (`K=2` E+F+N)**: **`117.39 s / 23.51 GiB`** (32c/128G, `4806447`, `1.12×` faster and `2.80×` less RAM than Release `131.79 s / 65.92 GiB`) and **`115.35 s / 22.82 GiB`** inside a hard **`--mem=32G`** Slurm cgroup (`4806448`).
* **2TPE cc-pVDZ (`K=2` E+F+N) in REAL `--mem=64G`**: **completed 100% end-to-end (`exit 0`)** in **`01:36:22` (`5761 s`)** at **`MaxRSS = 48.48 GiB`** (`40.48 GiB` sampled peak, `4808398`; vanilla Release needs `1.84 TB` minimum).
* **2TPE aug-cc-pVDZ (`1556` AO / `5752` aux / `1379` virt, `K=1` E+F) in `--mem=128G`**: omitted `219.5 GiB` `v2_aibj` + `468.6 GB` ortho denom and completed Reference, MO, PT2 energy, Lambda, Zero-`aibj` Pass 3, `dshift`, and `Yrs` at **`MaxRSS = 103.89 GiB`** (`4808476`); the final `FGMRES(96)` re-run **`4810768`** is queued on IKKEM.

See [PERFORMANCE.md](PERFORMANCE.md) for the complete Release vs Wave 0 vs Final Wave 3 comparison. The sections below retain the M1–M7 qualification history alongside the updated large-basis envelope.

## Running the examples

All feature switches are in JSON. See the [JSON reference](../../JSON_REFERENCE.md)
for scope, units, defaults and limits and [example fragments](../../../../examples/xms_opt/README.md)
for automatic, resident and refused configurations. The
[combined input](../../../../examples/xms_opt/06_streamed_efn_det.json) needs a
writable working directory on disk. Run it inside a Slurm allocation with
the same installed basis files as example 01.

```bash
mkdir run-06
cd run-06
BAGEL /path/to/examples/xms_opt/06_streamed_efn_det.json >stdout.txt 2>stderr.txt
```

Check exit status and the final summary before reading `ENERGY.out`,
`FORCE_1.out` and `NACME_0_1.out`. An admission refusal returns 2. The
CLI now returns 1 on uncaught standard exceptions including failed solver
audits. A successful dry run reports feasibility separately. Never infer
solver convergence from a dry run or a first-column probe.

The [reproduction guide](../../../../tools/xms_memory/README.md) gives commands
for the individual comparisons. See the [M0 report](../../memory_m0/README.md),
[lifetime inventory](MEMORY_LIFETIMES.md) and [job index](../../memory_stream/jobs.json).
All reported compilations and tests ran via `hpcr -H ikkem` and Slurm.
The release reference is `18f5a95bd4e54397a93af38a7c97ed195331f0cb`.
The candidate is the working tree on that base. GCC 12.1, Intel MPI and MKL
LP64 were used with `-O3 -g0 -DNDEBUG -fopenmp` and no ScaLAPACK. Routine
runs used one rank and 16 threads with close core binding. Tests ran in
independent directories. Intermediate revisions were measured as features
landed. [Source provenance](../../memory_stream/source.json) records the final
incremental build, the changed translation units and their compile logs.
The delta digest hashes each changed or added file under `src/` in sorted
order as path, NUL, contents. The two installed library hashes and the
CAS(12,12) table and TPE geometry hashes are also included.

## M1 and M2. AO panels and direct MO blocks

[PanelDF](../../../../src/df/ao_panels.cc) starts at geometry construction.
Each strip spans the entire auxiliary index. A raw strip can be consumed
directly or multiplied once or twice by the inverse square root of the
metric. Computed mode regenerates integrals. File mode preallocates one
unlinked raw file on disk and checks short transfers. A panel run uses the
native CASSCF path because the packed optimizer expects a contiguous
resident source. The implementation still requires a full auxiliary metric
and full-width half transforms. Nonresident and direct paths require one
rank and a real molecular layout.

* [AO samples](../../memory_stream/ao.json) cover first-strip norms at widths
  1 and 13 for all three metric powers and a scratch-limit refusal. A file
  run wrote 58,014,144 bytes and requested 70,545,199,104 bytes of reads.
  These counts measure interface traffic. Filesystem caching affects
  physical device I/O. The original tolerances gave a largest energy
  difference of about 5.1e-9 Eh between the CASSCF paths. Comparisons
  involving the different optimizers therefore use matched `thresh=1e-10`,
  `thresh_micro=1e-7` and `zthresh=1e-11`. The production defaults are unchanged.
* [DirectIntegralTensor](../../../../src/smith/direct_integrals.h) reconstructs
  requested four-index blocks as products of ordered whitened factors.
  The cache belongs to the current DF source and coefficient generation.
  Generated tasks read through the block API. Optimized consumers requiring
  a contiguous integral window are disabled in this mode. [Cache runs](../../memory_stream/direct.json)
  reproduced the exported release E/F/N values. The 16 MiB and 1 MiB cache
  runs each requested 5,118 blocks with 152,883,936 elements. Factor builds
  increased from 10 to 7,562 and hits fell from 9,776 to 2,224. Wall time
  rose from 10.07 to 47.06 seconds.
* [Operator comparisons](../../memory_stream/operators.json) include Schur on
  and off, direct versus canonical sources and a reduced virtual space.
  The [orthogonal residual calculation](../../../../src/smith/caspt2/orthogonal_scratch.h)
  includes all six off-diagonal worker buffers and shrinks the inner batch
  when required. [Inventory generation](../../../../tools/xms_memory/inventory.py)
  counted 1,731 generated and dispatch entries, 856 v2 alternatives, 180
  fused entries and 179 shift entries. Alias-dependent last readers and
  some specialized contractions still require manual review.

[Combined Fulvene](../../memory_stream/combined.json) used the settings of
[example 06](../../memory_stream/example.json). The release took 3.83 s with
1,734,560 KiB maximum RSS. The streamed process took 27.40 s with
1,051,944 KiB maximum RSS. Maximum exported differences were zero in energy,
2e-10 Eh/bohr in force and 3e-10 in full NACME. There was no dense AO,
global v2 or qrs event. The combined file path performed 425 half
transforms and requested 78,203,066,112 bytes of reads. Managed
reservations, pending bytes and live RMA
bytes were zero at completion. The ledger covers selected allocations.
Process RSS, cgroup peak, file pages and the ledger measure different
quantities. The memory saving here costs substantial recomputation and I/O.
A [repeat on another node](../../memory_stream/final_combined.json) took
4.53 s for the release and 34.78 s for the combined path. Peak RSS was
1,767,380 and 1,047,876 KiB respectively, with the same component errors.

## M3. Source reuse and target counts

The [lambda driver](../../../../src/smith/caspt2/CASPT2.cc) can solve N source
directions for each fixed state operator and reconstruct requested linear
combinations in chunks. The diagonal coefficient is
`2 H[L,J] H[L,I]`. Off-diagonal sources include both target orders with
the original symmetry factor. Each target is checked against its actual
right-hand side. A failed residual triggers correction. The state,
denominators, shift, Schur mask and T must agree across a source family.
This mode retains the reduced directions between chunks. It still recovers
a full aibj for individual target consumers. The separate
`fock_factor_reuse` option shares one active half transform within a target.

[Small source comparisons](../../memory_stream/lambda.json) include repeated
and reversed requests. [SA5](../../memory_stream/sa5_k.json) covers K=2,4.
[SA8](../../memory_stream/sa8_k.json) covers K=1,2,5,8,17 and the
[full SA8 request](../../memory_stream/sa8.json) has 36 targets. The single
target took its ordinary path. At K=36 there were four source chunks of
width two, eight directions per state and 18 reconstruction chunks of
width two. The maximum reported solution storage was 826,122,240 bytes.
Lambda batches took 5.808 s in total. Maximum true lambda and Z residuals
were 6.04e-12 and 9.90e-12 respectively. The largest absolute NACME
difference was 1.073e-7. A single release batch of 36 missed the tightened
Z tolerance. The matched reference therefore used nine jobs of four
targets each. These runs compare numerical results only.

[The warm issue 3 reproduction](../../memory_stream/wave.json) uses nitromethane
SA5-CAS(14,11) cc-pVTZ, a private copy of the original archive per process
and six threads. The K=2 input keeps the first two requests of K=4. Both
builds used one wave of five single-thread state teams per B=2 chunk. In
the first run the K=4 lambda times were 8.575 s (release) and 8.558 s
(candidate). K=2 took 5.990 and 8.279 s. This warm test uses the original
`load_ref` and `save_ref` and leaves the cold memory model off.

[Three repeats](../../memory_stream/waverep.json) gave median lambda times
of 10.030 and 10.081 s at K=4, then 5.191 and 5.270 s at K=2, in the
same release/candidate order. Corresponding total wall medians were
61.75/63.69 s and 41.68/40.61 s. The initial K=2 difference did not
persist. All repetitions retained one wave per chunk.

The issue 2 warm oxazole 1F3N fixtures ran at [six](../../memory_stream/cap6.json)
and [eight](../../memory_stream/cap8.json) threads. Each build deferred four
direct4/CI contractions into one batched operation with a cache hit.
The two B=2 lambda chunks retained the release topology of 6×1
and 8×1 respectively. Each comparison used fresh copies of the archive.

## M4. Native CSF

The [native row design](STREAM_CSF.md) describes storage, nonlocal sparse
edges, direct fourth-order projections and size checks. [CSF regressions](../../memory_stream/csf.json)
cover explicit versus direct fourth order, full-state cache and CI
boundaries and determinant versus native E/F/N. The row producer keeps
canonical triples while contracting a ket group. Existing SMITH consumers
still retain expanded ordered Γ₃ and eligible Γ₄F windows. Pair weights,
sparse tables and projected CI vectors are additional allocations.

The [large active-space input](../../memory_stream/cas12-input.json) uses
hydrogen peroxide, 6-31G with SVP-JKFIT and three closed orbitals.
The 715,822,152-byte native singlet table contains 226,512 CSFs.
The default CI chunk of 317,520,001 doubles is below the old full-row
minimum of 331,850,520. Here a 2,282-row RDM panel uses 25,160,832 doubles
and a 2,142-row CI workspace uses 33,104,304 doubles. The all-state C/D/F
cache would require 523,695,744 doubles.

The [first trial](../../memory_stream/sa12-4804485.json) timed out during RDM
construction after 25 minutes. The [parallel single-ket trial](../../memory_stream/sa12p-4804530.json)
recorded 3,600 double-excitation slabs over 36 calls. The
[shared-bra trial](../../memory_stream/sa12q-4804587.json) recorded 800
over eight calls at the same tile size. These runs used 16 and 32
threads respectively. Counts isolate reuse better than their wall times.
Both still applied the resident kernel's secondary 256-row cap during
CI contraction. The current row kernel uses its reserved shared slab
directly.

The [resident release run](../../memory_stream/sa12rel-4804651.json) raised
`smith.cimaxchunk` to 400,000,000 doubles for the legacy CI contraction.
The [eight printed PT2 energies](../../memory_stream/cas12_energy.json) agreed
with the row calculation. After 356 Z iterations and 45 audits the release
reported a first-target residual of 2.77e-6 against 1e-8 and failed. The
single-ket pilot reached its time limit in Z. The 32-thread shared-bra
run exhausted its Hessian action budget at about 1.03e-5. No derivatives
from these incomplete jobs are used as references. See the
[reproduction commands](../../../../tools/xms_memory/README.md#sa8-cas1212-molecular-comparison)
for the energy and panel comparisons.

[Example 07](../../../../examples/xms_opt/07_cas12_row_efn.json) sets
`casscf_opt.z_memory_mib=32768` and `z_block_max_columns=96`. These settings
allow 96 Z columns and 99 V columns for the two RHSs, or 2,827,624,800
bytes in total for the bases. At the original `zthresh=1e-8` this
[16-thread cold calculation](../../memory_stream/sa12z-4804714.json) completed
in 834.44 s with 11,619,528,704 bytes peak process RSS. The two true
residuals after 58 steps and two audits were 8.44e-9 and 4.52e-9.
The [output checks](../../memory_stream/cas12_check.json) cover all eight
energies, 12 force components, 12 full NACME components, one pass over
336 triples and zero live RMA bytes.

Two wider layouts used a 40 GiB solver cap and the same 1e-8 stopping
threshold. The [448-column run](../../memory_stream/sa12v-4804783.json) used
eight kets and 2,142 CI rows. The [512-column run](../../memory_stream/sa12w-4804754.json)
used four kets and 1,877 CI rows with `smith.cimaxchunk=30000000`.
Both stopped at 51 iterations without restarting and
[all exported components agreed](../../memory_stream/wide_csf.json). By
contrast, the [96 versus 512 comparison](../../memory_stream/csf_tolerance.json)
at 1e-8 failed the force and NACME criteria with differences of 8.8e-8
and 2.968e-7. Meeting the true residual threshold alone did not
guarantee stable derivatives across restart lengths.

For the final comparison both layouts used 32 threads and
`zthresh=1e-11`, keeping all electronic parameters identical. Example 07
matches [input A](../../memory_stream/cas12-tight-a-input.json) with a portable
table path. [Input B](../../memory_stream/cas12-tight-b-input.json) changes
the RDM group width, CI chunk and Z caps.

| Layout | Kets | CI rows | Z columns | Steps / audits per target | Max true residual | In-process time (s) | Peak RSS (bytes) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [A](../../memory_stream/ta-4804906.json) | 8 | 2,142 | 96 | 92 / 2 | 8.12e-12 | 578.29 | 11,086,729,216 |
| [B](../../memory_stream/tb-4804907.json) | 4 | 1,877 | 512 | 69 / 1 | 6.01e-12 | 564.75 | 22,989,774,848 |

GNU time measured [602.87 and 588.13 seconds](../../memory_stream/cost_cas12.json)
for the complete processes. The times in the table cover the interval
reported by the memory tracer.

The [matched comparison](../../memory_stream/large_csf.json) found zero
exported energy difference, at most 1.01e-10 Eh/bohr in force and
2.01e-10 in full NACME. Both emitted all components in one 336-triple
pass with no live RMA storage at completion. The independent release
comparison covers the eight printed PT2 roots. Derivative agreement
here is between two layouts of the candidate.

At CAS(14,14) the synthetic row test used 2,760,615 rows, visited the
leading, middle and tail panels and compared 695,016 values with an
independent oracle. It covered 2,085,048 nonlocal edge visits and a final
edge index of 2,164,322,159. Maximum error was zero. This is a kernel test.
A physical CAS(14,14) table and a complete calculation remain unverified.

[Oxazole](../../memory_stream/oxazole.json) used the SA8-CAS(12,10)
aug-cc-pVDZ example and matched release exports. Streamed and release
processes took 22.95 and 23.00 seconds and peaked at 8,076,092 and
8,089,888 KiB respectively. Both used the same absolute path for the
shipped JKFIT data, which was missing from the release installation.
The streamed derivative traversed 6,699 shell triples once.

## M5 and M6. Response and derivatives

[Z tests](../../memory_stream/z.json) solve both CI representations with RHS
widths one and two, 16 and 24 retained columns respectively and a 128 MiB
solver cap. The recorded V and Z capacities match the predicted columns
at restart. The largest measured true residual was below 9.73e-12.
A 1 MiB limit rejects the block and sequential cases before the first
restart. An iteration cap of one reached the true residual check, returned
exit status 1 and published neither derivative. See [Z workspace rules](STREAM_Z.md) for projection history
and restart behavior.

[Gradient tests](../../memory_stream/gradient.json) exercise integral-outer
tiling, forced response replay and shell order. [Traversal and memory](STREAM_GRAD.md)
describe each group’s retained qri, complete qq and shared half transforms.
At K=36 with target width two the SA8 run audited all 19,530 unique triples
in one pass. Response groups require a pass per group. The selected
streamed path avoids a full qrs but still needs a full qri per live target.
Single-rank, standard derivative layouts are required. General external
response storage and fully tiled qri remain open.

The default Z stopping threshold of 1e-8 did not always reproduce the
release NACME within 1.4e-7 after splitting a group. One replay gave
1.581e-7 and a determinant split reached 4.711e-7, with a force difference
of 9.16e-8. The split-path checks above use 1e-11 in both builds. Users
should verify sensitivity to solver tolerances for their own target lists.

## M7. Accuracy and timing

See the [final build comparisons](PERFORMANCE.md) for paired timings,
peak RSS, detailed storage costs and the 24-target lambda experiment.
The earlier measurements below include intermediate builds.

Acceptance limits for matched electronic calculations were 1e-9 Eh in
energy, 5e-8 Eh/bohr in force and 1.4e-7 for a full NACME. The
[LiF, SPEC and NAMD report](../../memory_stream/compat.json) includes
phase-aware vector differences and the LiF gap and numerator. SPEC's
printed transition moments and oscillator strengths matched exactly.
The atom-following session ran two geometries with zero cross-overlap
calls and zero live RMA bytes at each step. Self-test 05 also passed.
These tests do not cover every rejected dynamics step or restart history.

[Determinant](../../memory_stream/finite.json) and [native CSF](../../memory_stream/native_fd.json)
LiF checks compared six analytical components to central differences
with 0.001 and 0.0005 bohr steps. They include no shift, a real shift of
0.2 and an imaginary shift of 0.2. SMITH used 1e-8 on both sides. The
largest differences from the numerical release gradients were below
3e-8 Eh/bohr. Both tests check translation sums. The native table is
singlet CAS(6,4).

| Cold Fulvene runs | Release median and range (s) | Candidate median and range (s) |
| --- | ---: | ---: |
| [Three fixed-order runs](../../memory_stream/efn.json), defaults | 3.475 (3.372–3.690) | 3.784 (3.485–3.795) |
| Same, 16 GiB | 3.475 (3.372–3.690) | 3.689 (3.629–3.994) |
| Same, 4 GiB | 3.475 (3.372–3.690) | 3.631 (3.482–3.981) |
| [Eight alternating pairs](../../memory_stream/alt.json), defaults | 3.701 (3.567–25.721) | 3.616 (3.500–3.695) |

The fixed-order median difference of +8.9% triggered a follow-up on
another node, reversing execution order every other pair. The difference
was −2.3% there. The first release launch took 25.721 s and is included.
Node sharing and run order are confounders. These measurements do not
establish a consistent speedup or a universal 5% gate.

### Large-basis envelope

[Cold probes and sizing](../../memory_stream/tpe.json) use
[one TPE](../../../../tools/xms_memory/tpe1.xyz) or two copies translated
by −3 and +3 Å along y. Each basis uses its matching JKFIT set. Inputs
request singlet SA2-CAS(2,2), 87 or 175 closed orbitals, frozen core and
an imaginary shift of 0.2, one S1 force and the full S0/S1 NACME.
This is an engineering fixture. The active orbital choice has no physical
validation. The small monomer computed first-column norms agree with the
resident AO reference through both metric applications.

A separate [cold HF and CASSCF calculation](../../memory_stream/tperef-input.json)
on 1TPE cc-pVDZ converged in both builds. The last two printed FCI roots
were −996.29151916 and −996.09690864 Eh. The [timing record](../../memory_stream/tperef.json)
includes the preceding iteration as well. This reference-only run used
the resident optimizer. It stopped after CASSCF by construction.

### 1TPE cc-pVDZ (Wave 0 vs Final Wave 3)

In the initial Wave 0 (Codex M1–M7) measurements, the [candidate input](../../memory_stream/tpelive-input.json) still materialized full `v2_aibj`, `T_aibj`, `lambda_aibj`, and `D2_aibj`: the [candidate record](../../memory_stream/tpelive.json) peaked at `73.61 GB` at `dshift`, and the [three-pair series](../../memory_stream/tpereps.json) ran in `133.19 s / 68.56 GiB` vs Release `133.99 s / 65.24 GiB`.

In **Final Wave 3** (`smith_opt.aibj_stream="auto"`, `libbagel.so` `cb9b5ed6...`), Zero-`aibj` RI-streamed Schur + Pass-3 density/Y plus eager Phase-B lifetime cleanup cut peak RSS by **`2.80×`** while beating Release wall time:

* **Matched 32c/128G (`4806447`, 3× median)**: **`117.39 s / 23.51 GiB`** vs Release **`131.79 s / 65.92 GiB`** (`-14.4 s` faster; Pass 1+2 `10.08 s`, Pass 3 `21.31 s` vs Wave 2 `65.19 s` = `3.06×`; max errors `E=0.0`, `F=1.3e-9`, `N=1.5e-8`).
* **Hard `--mem=32G` Slurm cgroup (`4806448`)**: **`115.35 s / 22.82 GiB`** (`end_rma = 0`, `E=0.0`, `F=1.1e-9`, `N=2.1e-8`) — Release OOMs at `65.9 GiB`.

### 2TPE large-basis envelope (Wave 0 vs Final Wave 3)

| System | Wave 0 conservative resident model (bytes) | **Final Wave 3 (Zero-`aibj` + `PanelDF`)** |
| --- | ---: | --- |
| 1TPE cc-pVDZ | 117,874,092,176 | **`22.82–23.51 GiB`** actual MaxRSS (`4806447` / `4806448`, `115–117 s`) |
| 1TPE aug-cc-pVDZ | 395,375,020,496 | Zero-`aibj` + `PanelDF` eligible |
| 2TPE cc-pVDZ (`K=2` E+F+N) | 1,844,461,929,296 | **`48.48 GiB`** actual MaxRSS inside **hard `--mem=64G`** (`4808398`, `01:36:22`, `exit 0`) |
| 2TPE aug-cc-pVDZ (`K=1` E+F) | 6,200,438,467,024 | Planned `52.66 GiB`; actual **`103.89 GiB`** through Ref/MO/PT2/Lam/Pass3/Yrs in `--mem=128G` (`4808476`; `FGMRES(96)` re-run `4810768` queued) |

* **2TPE cc-pVDZ (`K=2` E+F+N, `4808398`, 32c, `--mem=64G`)**: Completed 100% end-to-end (`W3_2TPE_DZ_OK`, `exit 0`) in `01:36:22` (`5760.64 s`) with `MaxRSS = 48.48 GiB` (`40.48 GiB` sampled peak at `Z`, `end_rma = 0`, `15.5 GiB` headroom under the 64 GiB cgroup cap). Inter-chunk Phase-B DF cache release (`halfj_`, `halfjj_`, `full`, `fullo`, `qij`, `qijd2`, `z_ctx`) kept both Target 0 (`S1 Force`, `headroom=24,033 MiB`, Z 23 iters `6.2e-11/6.3e-10`) and Target 1 (`NACME`, `headroom=24,187 MiB`, Z 20 iters `5.5e-11/1.2e-9`) cleanly inside 64 GiB, producing verified `ENERGY.out`, `FORCE_1.out`, and `NACME_0_1.out`.
* **2TPE aug-cc-pVDZ (`n=1,556`, `q=5,752`, `v=1,379`, `K=1` E+F, `--mem=128G`)**: Zero-`aibj` omits `219.5 GiB` `v2_aibj` and `468.6 GB` orthogonal `aibj` denominators while `PanelDF` streams the `55.74 GB` triangular AO file using natural Linux page cache (zero `POSIX_FADV_DONTNEED`). Run `4808476` completed Reference (`5265.8 s`, `40.7 GiB`), MO (`255.8 s`), RDM (`1.32 s`), PT2 energy (`1625.9 s`, `S0=-1999.7469010635`, `S1=-1999.5611499375`, `96.1 GiB`), Lambda (`116.0 s`, `sub=3`, `103.89 GiB` peak), Pass 3 (`5628.6 s`), `dshift` (`0.38 s`), SMITH post (`180.4 s`), and `Yrs` (`460.6 s`, live RSS `47.9 GiB`) before hitting the 6 h Slurm wall limit inside pre-fix `FGMRES(9)` restart 6. With the `xms_memory` allowance now propagated into `z_memory::choose()` (`FGMRES(96)` in `cb9b5ed6...`), the final completion run **`4810768`** (`cpu-normal`, 32c, `--mem=128G`, `-t 08:00:00`) is underway on IKKEM.

Historical Wave 0 cold probe and refusal details: the [one-column input](../../memory_stream/cold-probe-input.json) ran in 8.98 s at 714,092 KiB maximum RSS (raw/once/twice norms `47.0166385254`, `2.1279884695`, `1.9894604001`), and the Wave 0 [full request](../../memory_stream/combined-refusal-input.json) refused admission before Zero-`aibj` was implemented.

The dimension sweep runs under a 128 MiB process limit at 16, 32, 64,
128 and 256 GiB modeled allowances. It includes larger ensembles, larger
basis sets and SA8-CAS(16,16). Across 460 sweep points and 78 additional
valid inputs the planner admitted 84 and refused 454. All 11 invalid
inputs were rejected. The two-rank test exercises dry-run budget sharing.
Multi-rank streamed numerical execution remains outside this validation.

The [accounting records](../../memory_stream/accounting.psv) are pipe-delimited
Slurm data. MaxRSS is sampled and can miss short processes. Use GNU time
for individual process peaks and the per-stage traces for attribution.
The [example hashes](../../memory_stream/examples.json) identify the two
portable inputs checked against the remote runs. The source audit
compares code and test files byte for byte. Functional configuration
resides in the JSON inputs.
