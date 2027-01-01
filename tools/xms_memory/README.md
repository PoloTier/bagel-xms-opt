# XMS-CASPT2 memory checks

The [M0 planner](../../src/util/parallel/xms_memory_plan.h) estimates simultaneous
live storage from dimensions alone. The release comparison runs BAGEL on a
small molecule and records actual buffer lifetimes. A projected tile schedule
does not establish that the large calculation can run under the chosen limit.

**Run all compilation and validation on Slurm compute nodes via
`hpcr -H ikkem`.** Keep the local machine and the cluster login node free of
builds and tests. The commands below submit jobs to the `cpu` partition with
`cpu-short` QoS. Adjust the remote checkout and executable paths and activate
the appropriate compiler or runtime environment inside each batch script.
Save the job ID printed by `sbatch` and check `slurm-<job-id>.out` in the
remote checkout for completion.

## Standalone planner

The command accepts unsigned decimal arguments in this order.

```text
plan n m q closed frozen a e states targets threads native_csf allowance_bytes [resident_only [ci_size [ao_shells aux_shells]]]
```

| Argument | Source and meaning |
| --- | --- |
| `n m q` | AO functions, retained MO columns after any rank reduction, auxiliary functions. Use `m=n` for a full-rank estimate. |
| `closed frozen` | All doubly occupied orbitals and their frozen subset. Correlated closed count is `closed-frozen`. |
| `a e` | Active orbitals and active electrons. The singlet model requires positive even `e`, `e <= 2a` and `closed+a < m <= n`. |
| `states targets threads` | Reference roots, length of the force/NACME request list, CPU threads per rank. Count repeated and reversed requests individually. Zero targets selects energy only. |
| `native_csf` | Use `1` for native singlet CSFs and `0` for determinants. |
| `allowance_bytes` | Available bytes for this rank after reserves and outstanding commitments. Zero means no capacity. The standalone program uses exactly this value. |
| `resident_only` | Use `1` for release storage. The default `0` models projected panels, assuming eligible Schur elimination, direct4 and replay. Neither mode runs a numerical kernel. |
| `ci_size` | Actual CI rows per state from a loaded table or reference. Zero or omission uses the full-space count for the selected representation. |
| `ao_shells aux_shells` | Supply both shell counts after grouping and splitting to include AO work queues and derivative index tables. Omission or two zeros leaves those estimates out. |

Each valid call writes one JSON record and exits with status 0, including
when a stage refuses the budget. Check `feasible` first. For a refusal, read
the stage's `reason` and `minimum_bytes`. The peak covers feasible stages only.
The `objects` in a selected stage sum to its `live_bytes`. The `sizes` map
also contains overlapping views and alternative representations. Invalid
arguments and arithmetic overflow produce a diagnostic and status 2.

## Capacity sweep and reservation checks

This job needs a C++14 compiler and Python 3.6+ on Linux. Keep assertions
enabled. It builds both standalone programs, models the same 64 GiB case
under both policies, and saves the sweep as JSON Lines.

```bash
hpcr -H ikkem run 'cd ~/bagel-xms-opt && sbatch --parsable <<\BATCH
#!/bin/bash
#SBATCH --partition=cpu
#SBATCH --qos=cpu-short
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=10
set -euo pipefail
out="$PWD/build/m0-$SLURM_JOB_ID"
mkdir -p "$out"
g++ -std=c++14 -O2 -I. tools/xms_memory/plan.cc -o "$out/plan"
g++ -std=c++14 -O2 -I. -pthread tools/xms_memory/test_budget.cc -o "$out/test_budget"
"$out/test_budget"
"$out/plan" 1556 1556 5752 175 52 2 2 2 2 16 1 68719476736 1 0 236 328 > "$out/resident.json"
"$out/plan" 1556 1556 5752 175 52 2 2 2 2 16 1 68719476736 0 0 236 328 > "$out/projected.json"
python3 tools/xms_memory/test_sweep.py "$out/plan" --jsonl "$out/plans.jsonl"
BATCH
'
```

[test_sweep.py](test_sweep.py) limits each planner process to 128 MiB of
address space. The 16 threads and 64 GiB in the example are model inputs.
The sweep reads [basis files](../../src/basis), counts spherical functions
per contraction and groups shells by atom and angular momentum. Each neutral
C26H20 unit adds 176 electrons and 26 frozen orbitals. Two units with
aug-cc-pVDZ and its JKFIT basis give 1,556 AO and 5,752 auxiliary functions
in 236 and 328 shells respectively. A single dense AO DF array needs
103.76 GiB, so the 64 GiB resident case must refuse.

The sweep covers 400 SA2 cases across one to four units, four basis pairs,
five active spaces and 16, 32, 64, 128 and 256 GiB. Another 60 cases cover
SA8 through CAS(16,16) on two AO sizes. Additional checks exercise rank
reduction, short tiles, the λ wave guard, LP64 limits, and one byte on either
side of each stage minimum. Omit `--jsonl` for just the console summary.

[test_budget.cc](test_budget.cc) checks available capacity across local ranks,
unknown and exhausted counters, reservation release after worker and
allocation failures, failed writes to `/dev/full`, and reuse after a restart.

## Cold energy, force and NACME comparison

Use two separate BAGEL installations built on compute nodes with matching
flags and libraries. The reference is [release commit 18f5a95](https://github.com/PoloTier/bagel-xms-opt/commit/18f5a95bd4e54397a93af38a7c97ed195331f0cb).
Each executable must resolve its own BAGEL library and basis files when
started from a fresh working directory. The harness uses GNU `/usr/bin/time`.
The optional CSF table generator needs Python 3.10+, NumPy and SciPy.

```bash
hpcr -H ikkem run 'cd ~/bagel-xms-opt && sbatch --parsable <<\BATCH
#!/bin/bash
#SBATCH --partition=cpu
#SBATCH --qos=cpu-short
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=30
set -euo pipefail
release="$HOME/bagel-release/install/bin/BAGEL"
candidate="$PWD/install/bin/BAGEL"
out="$PWD/build/m0-$SLURM_JOB_ID"
mkdir -p "$out"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE OMP_PROC_BIND=close OMP_PLACES=cores
python3 tools/csf_table/generate_bgcsf.py --norb 6 --nelec 6 --out "$out/cas66.bgcsf"
python3 tools/xms_memory/test_efn.py "$release" "$candidate" "$out/efn" --repeats 3 --csf-table "$out/cas66.bgcsf"
BATCH
'
```

[test_efn.py](test_efn.py) creates the work directory itself. Give it a new
path for every invocation. Each repetition compares the [Fulvene SA3-CAS(6,6)
example](../../examples/xms_opt/01_single_point_efn_det.json) against the
release with default settings and with candidate budgets of 16,384 and
4,096 MiB. Supplying `--csf-table` adds one native CSF pair. For determinant
tests alone, omit the generator command and the `--csf-table` option.

The harness also checks the energy driver, early refusals, request order,
and a release/candidate pair with explicit fourth-order densities
(`smith_opt.direct_rdm4=false`). The large dry run
uses two copies of [tpe1.xyz](tpe1.xyz) in ångströms, translated by −3 and
+3 Å along y. This step stops before the dense AO allocation.

Read `efn/summary.json` for elapsed times, maximum RSS in KiB, input hashes,
Z residuals and componentwise maximum errors. Limits are 1e−9 Eh for energies,
5e−8 Eh/bohr for the force and 1.4e−7 for the full NACME. Traced runs include
reservation peaks, cgroup peaks and three-center derivative counts. Each run
keeps its inputs and logs. See [memory lifetimes](../../docs/xms_opt/dev/streaming/MEMORY_LIFETIMES.md)
for how to read the per-run `trace.jsonl`.

## Matched time and peak RSS

Use [benchmark.py](benchmark.py) in the compute-node job above. Run each
line in a separate allocation with a fresh output directory. The first
four tests use 16 threads and 64 GiB. Oxazole needs the singlet
`cas12-10.bgcsf` table from the issue 2 fixture or the generator below.
Keep the storage test on disk with at least 100 MiB free for AO scratch.
The TPE command needs a separate **32-thread, 128 GiB** allocation.

```bash
bench="$PWD/tools/xms_memory/benchmark.py"
python3 "$bench" "$release" "$candidate" "$out/fulvene" fulvene --repeats 8
python3 "$bench" "$release" "$candidate" "$out/storage" storage --repeats 6
python3 "$bench" "$release" "$candidate" "$out/lambda" lambda
python3 tools/csf_table/generate_bgcsf.py --norb 10 --nelec 12 --out "$out/cas12-10.bgcsf"
python3 "$bench" "$release" "$candidate" "$out/oxazole" oxazole --csf-table "$out/cas12-10.bgcsf"

# Separate 32-thread, 128 GiB Slurm job
python3 "$bench" "$release" "$candidate" "$out/tpe" tpe --no-warmup
```

Each mode starts a new process with a fresh reference calculation.
The optional first round warms the executable and filesystem caches.
It is stored as round −1 and excluded from the printed min, median and
max. Execution order rotates in the timed rounds. `release` and `same`
have byte-identical inputs. Other modes change documented JSON options
in a copy of the input. The storage group uses the tighter tolerances of
example 06 for every mode. The lambda group sets `lambda_batch="on"`
and `z_batch="off"` in both builds and checks all 24 ordered requests.
Each group writes its own `summary.json` with launch order, library
hashes, input hashes, whole-process seconds, peak RSS in KiB, solver
diagnostics and maximum signed-component differences. See the
[measured comparisons](../../docs/xms_opt/dev/streaming/PERFORMANCE.md) for the tests
using archived wavefunctions and the additional 1TPE configurations.

## PT2 diagram inventory and orthogonal residual scratch

The inventory reads the checked-out queue constructors, generated task
bodies, fused headers, v2 plan tables and imaginary-shift contractions.
It uses the [existing task parser](../sequant_pass/v2/export_dag_json.py).
Run it with Python 3.8+ and assertions enabled. This Slurm job also checks
the independent multi-RHS scratch model.

```bash
hpcr -H ikkem run 'cd ~/bagel-xms-opt && sbatch --parsable <<\BATCH
#!/bin/bash
#SBATCH --partition=cpu
#SBATCH --qos=cpu-short
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=10
set -euo pipefail
out="$PWD/build/pt2-$SLURM_JOB_ID"
mkdir -p "$out"
python3 tools/xms_memory/inventory.py --output "$out/diagrams.json"
g++ -std=c++14 -O2 -I. tools/xms_memory/test_ortho_scratch.cc -o "$out/test_ortho_scratch"
"$out/test_ortho_scratch"
BATCH
'
```

Read `legend` in the JSON first. Each entry in `queues` has a `diagrams`
table. Where available, `fused` and `v2` describe alternative kernels.
Follow the generated task IDs to compare their operands, signed factors
and axis permutations. The v2 tables keep stream and resident alternatives
at the same schedule step. Counts include both routes. For a generated
queue the sequence of constructors does not determine execution order.
The inventory leaves ambiguous last readers unresolved. Check aliases,
branch guards and consumers before releasing storage. Entries marked
`review` require manual inspection, including the specialized operators
listed by source location.

For a multi-RHS orthogonal residual, the six off-diagonal Group 1 buffers
require `48 c² n1 n3 bb` bytes per worker for correlated closed count `c`,
virtual block sizes `n1` and `n3`, and inner width `bb`. A worker may
retain reverse buffers while processing a larger diagonal tile.
[The model](../../src/smith/caspt2/orthogonal_scratch.h) keeps separate
capacity maxima, adds all reused tiles and auxiliaries, and charges the
shared workspace once. With the job ledger active the operator reduces
`bb` or refuses before scaling inputs. The outer RHS width and the
cross-tile reduction arrays stay unchanged. The standalone test checks
the width transitions, tails, diagonal-only storage and LP64 bounds.

See [Z-CASSCF workspace limits](../../docs/xms_opt/dev/streaming/STREAM_Z.md) for the
separate response solver and its restart tests.

## Streaming and exactness checks

The [qualification report](../../docs/xms_opt/dev/streaming/STREAMING.md) lists runs and
limitations. Submit these commands inside a Slurm job through `hpcr -H ikkem`
using the same runtime setup as the cold comparison above. Use absolute
paths and a fresh directory for each invocation. Run the six-thread wave
check separately with its own warm reference archive. All functional
settings are in the input JSON written by each test.

```bash
tools="$PWD/tools/xms_memory"
python3 "$tools/test_panels.py" "$release" "$candidate" "$out/panels"
python3 "$tools/test_stream.py" "$release" "$candidate" "$out/combined"
python3 "$tools/test_tpe.py" "$candidate" "$out/tpe"
python3 "$tools/test_operators.py" "$release" "$candidate" "$out/operators"
python3 "$tools/test_lambda.py" "$release" "$candidate" "$out/lambda"
python3 "$tools/test_lambda.py" "$release" "$candidate" "$out/sa8" --states 8 --targets 36 --reference-group 4
python3 "$tools/test_csf.py" "$release" "$candidate" "$out/csf" --csf-table "$table66"
python3 "$tools/test_z.py" "$candidate" "$out/z" --csf-table "$table66"
python3 "$tools/test_gradient.py" "$release" "$candidate" "$out/gradient"
python3 "$tools/test_compat.py" "$release" "$candidate" "$out/compat" --csf-table "$table1210" --finite
python3 "$tools/test_xms_response.py" "$candidate" "$out/xms-response"
python3 tools/csf_table/generate_bgcsf.py --norb 4 --nelec 6 --out "$out/cas6-4.bgcsf"
python3 "$tools/test_native_fd.py" "$release" "$candidate" "$out/native-fd" --csf-table "$out/cas6-4.bgcsf"
python3 "$tools/test_oxazole.py" "$release" "$candidate" "$out/oxazole" --csf-table "$table1210"
python3 "$tools/test_waves.py" "$release" "$candidate" "$out/waves" "$input" "$archive"
```

The [H4 response test](test_xms_response.py) checks both state gradients
against energy differences and the full NAC against wavefunction differences.
It uses a 0.2 Eh imaginary shift, a 0.0003 bohr displacement and one phase
for the entire NAC vector. This geometry exercises the semicanonical CI
source and the two orderings of the active Fock matrix in the SS-SR
`airj` derivative. Its finite-difference tolerances are specific to this
stencil. Cross-version comparisons of analytic derivatives require both
binaries to include the same corrections.

The TPE test uses a 64 GiB job and builds the full AO tensor only for
the cc-pVDZ monomer. The last test takes the six-thread nitromethane input
and original archive from issue 3 or the SA8 oxazole 1F3N input and
archive from issue 2 at six or eight threads. It copies the archive
separately for every process. The other tests
start from the shipped geometries. Use the [CSF instructions](../../docs/xms_opt/dev/streaming/STREAM_CSF.md)
for the small reference kernels and the large row-index samples.

### SA8-CAS(12,12) molecular comparison

Generate the singlet table once on a compute node. Start each calculation
in an empty directory. Use [example 07](../../examples/xms_opt/07_cas12_row_efn.json)
for the candidate and the [resident input](../../docs/xms_opt/memory_stream/cas12-release-input.json)
for the release, setting `csf_table` to the same absolute path in both.
The resident input uses `smith.cimaxchunk=400000000` doubles to admit
the full-row kernel. The original [short-restart trial](../../docs/xms_opt/memory_stream/cas12-input.json)
also reached the Hessian action limit. Use example 07 for a complete run.
The candidate uses its default 317520001. The example uses a tighter
Z tolerance for derivative comparisons. Use 64 GiB and a separate job
for each build. The wide and original runs used 16 threads and the
tightened comparisons used 32.
Save stdout and stderr as `stdout.txt` and `stderr.txt` in the respective
directories. The last command checks the finished jobs and their exports.

```bash
python3 tools/csf_table/generate_bgcsf.py --norb 12 --nelec 12 --out "$out/cas12-12.bgcsf"
# In each directory, with its matching binary
BAGEL input.json >stdout.txt 2>stderr.txt
# From the checkout after both jobs, using the release's converged PT2 roots
python3 tools/xms_memory/test_large_csf.py "$release_dir" "$candidate_dir" "$out/comparison" --energy-only
```

If the release finishes PT2 but fails in Z, pass `--energy-only` to
check only the eight printed roots. Pass `--panel-reference "$second_dir"`
for a second complete streamed layout when a full release reference is
unavailable. This option checks printed roots against the release and
E/F/N against the other layout. Both streamed jobs must pass the true Z
residual and export checks. The script permits storage and workspace
differences. The Z threshold can differ for a PT2-only reference.
The two derivative calculations must use identical thresholds.

For the final 32-thread pair, use [input A](../../docs/xms_opt/memory_stream/cas12-tight-a-input.json)
and [input B](../../docs/xms_opt/memory_stream/cas12-tight-b-input.json),
substituting the same table path in both files and the release input.

```bash
python3 tools/xms_memory/test_large_csf.py "$release_dir" "$run_b" "$out/tight" --panel-reference "$run_a"
```
