# XMS-CASPT2 Memory & Speed Performance on IKKEM (Wave 3 Final)

Wave 1–3 engineering on top of the M0–M7 streaming infrastructure achieves **both lower memory AND lower wall time on large systems** while keeping small-system wall time flat or slightly faster than the pinned `release/v1.0.0` (`18f5a95`) baseline.

All final Wave 3 runs use `installed-inc/bin/BAGEL` with `libbagel.so` SHA-256 `cb9b5ed62eefbf531573ef8de706cc7fe00bfa6ecb167cf6d0a37f3f7c483eea` (zero `POSIX_FADV_DONTNEED` / manual page-cache eviction; read-only clean-file-cache cgroup accounting matching Linux `MemAvailable`; atom-following MO propagation `load_ref` with `continue_geom: false` untouched).

* **1TPE cc-pVDZ (`46` atoms, SA2-CAS(2,2), `K=2` E+F+N)**: **`117.39 s / 23.51 GiB`** (32c/128G, 3× median, job `4806447`) vs Release **`131.79 s / 65.92 GiB`** — **`1.12×` faster AND `2.80×` less RAM** (Zero-`aibj` Pass 3 `21.31 s` vs Wave 2 `65.19 s` = `3.06×`). Inside a **hard `--mem=32G` Slurm cgroup** (`4806448`), 1TPE completes in **`115.35 s / 22.82 GiB`** (`end_rma=0`), where Release OOMs at `65.9 GiB`.
* **2TPE cc-pVDZ (`92` atoms, `K=2` E+F+N) in REAL `--mem=64G`** (`4808398`): **100% end-to-end completion (`exit 0`)** in **`01:36:22` (`5760.64 s`)** at **`MaxRSS = 48.48 GiB`** (`40.48 GiB` sampled peak at `Z`, `end_rma = 0`, `15.5 GiB` headroom inside the hard 64 GiB cgroup; Release requires `1.84 TB` minimum). Both Target 0 (`S1 Force`, `headroom=24,033 MiB`) and Target 1 (`NACME`, `headroom=24,187 MiB`) verified.
* **2TPE aug-cc-pVDZ (`1556` AO, `5752` aux, `1379` virt, `K=1` E+F) in `--mem=128G`**: Vanilla Release fails admission at `215.1 GB` min / `6.20 TB` full. Run `4808476` completed Reference (`5265.8 s`, `40.7 GiB`), Zero-`aibj` MO (`255.8 s`, omitting `219.5 GiB` `v2_aibj` + `468.6 GB` ortho denom), PT2 energy (`1625.9 s`, `96.1 GiB`), Lambda (`116.0 s`, `sub=3`, `103.89 GiB` peak), Zero-`aibj` Pass 3 (`5628.6 s`), `dshift` (`0.38 s`), and `Yrs` (`460.6 s`, dropping to `47.9 GiB` live) cleanly inside 128 GiB before timing out at `06:00:22` inside pre-fix `FGMRES(9)` restart 6 (triggered by the `384 MiB` default Z basis cap). That cap is fixed in `cb9b5ed6...` (`xms_memory` headroom propagates to `z_memory::choose()` -> `FGMRES(96)`), and the final `FGMRES(96)` re-run **`4810768`** (`cpu-normal`, 32c, `--mem=128G`, `-t 08:00:00`) is underway on IKKEM.
* **SA8-CAS(12,12) on H₂O₂ (32c/64G)**: Layout A (`4806453`) completes in **`335.19 s / 8.21 GiB`** (RDM `24.2 s`, CI **`32.2 s`**) vs Codex Wave 0 `602.87 s / 10.33 GiB` (CI `250.6 s`) — **`1.80×` faster overall and `7.8×` faster CI** (faster than resident Release CI `42.9 s`, bit-exact `0.0/0.0/0.0`). Layout B (`4805510`, Wave 1) dropped from `588.13 s / 21.41 GiB` to **`357.16 s / 19.61 GiB`** (`-39.3%`, `0.0/0.0/0.0`).
* **Small & Medium Systems + Storage Modes**: Fulvene Default (`4806451`, 16c, 3×) is **`3.44 s / 1.52 GiB`** vs Release `3.72 s / 1.68 GiB` (`0.0/0.0/0.0`). Fulvene Direct DF (`4.52 s`), File AO (`5.86 s`), and Combined Example 06 (`7.12 s / 1.28 GiB`) are **`2.27× / 2.95× / 3.49×` faster** than Codex Wave 0 (`10.27 / 17.31 / 24.83 s`). SA8 24-target Lambda+Z (`4806452`) passes **9/9 rounds (`216/216` Z solves)** in **`40.55 s` (`auto`, `lam 3.74 s`) / `3.94 GiB`** (vs Release Z crashes). Oxazole (`17.20 s / 7.58 GiB`, `4805428`) and warm Oxazole / Nitromethane (`38.48 / 60.57 / 39.28 s`, `4805431`) remain flat (`0.0% / -0.1% / 0.0%`) vs Release.

## Verified Wave 3 Benchmark Summary (IKKEM Slurm)

| Benchmark (IKKEM Slurm Job) | Release (`18f5a95`) | Wave 0 (Codex M1–M7) | **Final Wave 3 (`cb9b5ed6...`)** | Parity / Notes |
| --- | --- | --- | --- | --- |
| **1TPE cc-pVDZ 32c/128G (3×)** (`4806447`) | 131.79 s / 65.92 GiB | 133.19 s / 68.56 GiB | **117.39 s / 23.51 GiB** (`1.12×` faster, `2.80×` less RAM) | `E=0.0, F=1.3e-9, N=1.5e-8`; Pass 3 `21.31 s` (W2 `65.19 s`, `3.06×`) |
| **1TPE cc-pVDZ REAL `--mem=32G`** (`4806448`) | OOM (`65.9 GiB`) | OOM (`68.6 GiB`) | **115.35 s / 22.82 GiB** (`end_rma=0`) | `E=0.0, F=1.1e-9, N=2.1e-8` inside hard 32G cgroup |
| **2TPE cc-pVDZ K=2 REAL `--mem=64G`** (`4808398`) | Impossible (`1.84 TB` min) | Refused at PT2 | **01:36:22 (5761 s) / 48.48 GiB** (`40.48 GiB` sampled) | **100% E+F+N `exit 0`** (`S1 Force` + `NACME`, `15.5 GiB` headroom) |
| **2TPE aug-cc-pVDZ K=1 `--mem=128G`** (`4808476`; `4810768` queued) | Impossible (`215 GB`–`6.2 TB`) | Refused at PT2 | Ref/MO/PT2/Lam/Pass3/Yrs at **103.89 GiB** (`4808476`) | `4808476` timed out at 6h in pre-fix `FGMRES(9)`; `FGMRES(96)` re-run `4810768` queued |
| **Fulvene Default (16c, 3×)** (`4806451`) | 3.72 s / 1.68 GiB | 3.16–4.52 s / 1.64–1.66 GiB | **3.44 s / 1.52 GiB** | Bit-exact `0.0 / 0.0 / 0.0` |
| **Fulvene Direct DF / File AO / Ex06** (`4806451`) | 4.09 s (resident) | 10.27 / 17.31 / 24.83 s | **4.52 / 5.86 / 7.12 s** (`1.51 / 1.50 / 1.28 GiB`) | **`2.27× / 2.95× / 3.49×` faster** vs W0 |
| **SA8 24-target Lambda+Z (16c, 3×)** (`4806452`) | Z crash (`zthresh=1e-11`) | 37.17 s (2/3 rounds) / 5.19 GiB | **40.55 s (`auto`) / 3.94 GiB** (lam `3.74 s`) | **9/9 PASS (`216/216` Z)**, `max_z=9.94e-12`, `E=0, F=5e-10, N=1.5e-8` |
| **SA8-CAS(12,12) Layout A (32c/64G)** (`4806453`) | 42.9 s CI (Z fail) | 602.87 s / 10.33 GiB (CI `250.6 s`) | **335.19 s / 8.21 GiB** (RDM `24.2 s`, CI **`32.2 s`**) | **`1.80×` total / `7.8×` CI** vs W0, bit-exact `0.0 / 0.0 / 0.0` |
| **SA8-CAS(12,12) Layout B (32c/64G)** (`4805510`, W1) | — | 588.13 s / 21.41 GiB | **357.16 s / 19.61 GiB** (RDM `32.0 s`, CI **`37.2 s`**) | **`-39.3%` total**, `-1.80 GiB`, bit-exact `0.0 / 0.0 / 0.0` |
| **Oxazole SA8-CAS(12,10) (16c, 3×)** (`4805428`, W1) | 16.77 s / 7.70 GiB | 16.72 s / 7.72 GiB | **17.20 s / 7.58 GiB** (`grad`: `17.06 s / 7.59 GiB`) | `E=0.0, F=1e-10, N=1e-10` |
| **Warm Ox K=4 / NM K=4 / NM K=2** (`4805431`, W1) | 38.48 / 60.64 / 39.28 s | 37.78 / 67.07 / 45.20 s (+4.7% K=2) | **38.48 / 60.57 / 39.28 s** | **0.0% / -0.1% / 0.0%** (flat), `WAVE_GUARD_OK` |

Final binary verification on `cb9b5ed6...` (`4810374` + `4810386`): `test_z_plan.cc`, `test_z.py --csf-table cas6-6.bgcsf` (10/10 PASS), `test_efn.py --repeats 1` (16/16 PASS); plus all Wave 3 standalone C++ unit tests (`8/8`, `4806391`), regression suites (`7/7`, `4806392`), `rhfgrad` (`0.0/0.0`, `4806771`), multi-chunk `test_gradient` + `test_tpe` (`4808397`), `k1z` (`1e-10`, `4807065`), and `test_panels` (`4807718`) 100% GREEN.

---

## Historical Wave 0 (Codex M1–M7 baseline) measurements

The tables and notes below preserve the pre-Wave-1 Codex M1–M7 baseline records under `memory_stream/` for historical comparison.

### Matched calculations (Wave 0)

Entries are **median (min–max)** across complete, timed processes. Peak
RSS is the median of individual process peaks. Each row compares the same
JSON on the same node. Percentages use unrounded medians. The warm
archive fixtures start from fresh, identical copies of `laststep.archive`.

| Input, node | Pairs | Release s | Final s | Δ time | Release GiB | Final GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Fulvene SA3, cu035](../../memory_stream/cost_fulvene.json) | 8 | 3.220 (3.10–3.31) | 3.155 (3.09–3.24) | −2.0% | 1.643 (1.614–1.697) | 1.663 (1.627–1.703) |
| [Fulvene SA3, cu064](../../memory_stream/cost_rep.json) | 8 | 4.470 (4.23–4.62) | 4.520 (4.08–4.94) | +1.1% | 1.681 (1.650–1.689) | 1.641 (1.605–1.689) |
| [Oxazole SA8, cu016](../../memory_stream/cost_oxazole.json) | 3 | 16.87 (16.68–17.09) | 16.72 (16.71–16.80) | −0.9% | 7.716 (7.648–7.725) | 7.724 (7.691–7.725) |
| [1TPE cc-pVDZ, cu070](../../memory_stream/cost_tpe.json) | 3 | 131.65 (131.29–131.67) | 130.96 (130.77–131.40) | −0.5% | 65.789 (65.060–66.251) | 65.926 (65.899–66.310) |
| [Warm oxazole, K=4, cu011](../../memory_stream/cost_warmox.json) | 3 | 38.03 (37.98–39.09) | 37.78 (36.92–38.98) | −0.7% | 8.083 (8.075–8.100) | 8.090 (8.044–8.099) |
| [Warm nitromethane, K=4, cu020](../../memory_stream/cost_warmnm.json) | 3 | 66.74 (64.68–66.80) | 67.07 (66.83–67.89) | +0.5% | 8.269 (8.243–8.279) | 8.288 (8.228–8.289) |
| [Warm nitromethane, K=2, cu020](../../memory_stream/cost_warmnm.json) | 3 | 43.18 (42.16–44.28) | 45.20 (44.36–45.43) | +4.7% | 7.082 (7.018–7.082) | 7.006 (6.990–7.076) |

## Fulvene storage costs

[Six timed rounds on cu033](../../memory_stream/cost_storage.json) used
`thresh=1e-10`, `thresh_micro=1e-7`, `zthresh=1e-11` and true residual
verification throughout. File-backed AO uses a different CASSCF path.
The tighter tolerances keep the signed force and coupling comparisons
within the same acceptance limits. Compare these rows with each other.

| Mode | Seconds (range) | Time / release | Peak GiB (range) | Δ peak |
| --- | ---: | ---: | ---: | ---: |
| Release | 4.090 (3.88–4.24) | 1.00× | 1.654 (1.628–1.672) | — |
| Final, same input | 4.120 (4.02–4.24) | 1.01× | 1.645 (1.619–1.678) | −0.5% |
| Stream gradient only | 4.145 (3.99–4.21) | 1.01× | 1.612 (1.601–1.625) | −2.5% |
| Direct DF, 16 MiB factor cache | 10.265 (10.17–10.38) | 2.51× | 1.182 (1.170–1.198) | −28.5% |
| File AO, width 13 | 17.305 (17.13–17.54) | 4.23× | 1.495 (1.454–1.542) | −9.6% |
| [Example 06 combined](../../../../examples/xms_opt/06_streamed_efn_det.json) | 24.825 (24.66–25.07) | 6.07× | 0.999 (0.983–1.010) | −39.6% |

The final resident reference calculation took about 1.2 s. File AO raised
that stage to 9.95 s and the Z solve from 0.33 to 4.12 s. Direct DF
raised the PT2 energy stage from about 0.2 to 1.71 s. The combined run
requested 5,118 integral blocks and 425 AO half transforms. It used
58,014,144 bytes of scratch and issued 78,203,066,112 bytes of logical
panel reads. The kernel can serve repeated reads from cache. The JSON
keeps process I/O counters separate. The combined run's integral gradient
stage took 0.28 s and evaluated 19,530 distinct triples in one pass.

On oxazole, enabling only streamed gradients gave 16.78 s (16.68–16.94)
and 7.770 GiB (7.657–7.781). Both measurements overlap the resident ranges.

## 24 distinct force and coupling targets

[The SA8 Fulvene experiment](../../memory_stream/cost_lambda.json) used one
cold calculation per variant with `smith.thresh=1e-9`,
`smith_opt.lambda_batch="on"` and `casscf_opt.z_batch="off"`. The latter
keeps the lambda request intact while solving Z separately for each target.
The canonical variant adds only `smith_opt.gradient_factorization="canonical"`
and `smith_opt.canonical_target_tile=2`. All 24 cache hits occurred in
request order. Lambda times include every solved block, including the eight
canonical source directions. The team layout was 8×2 throughout.

At `zthresh=1e-11` on cu013, **only two timed rounds completed in all
three modes**. The release failed true-residual verification at request 19
in the third round, then at request 8 on a repeat and request 19 on cu064.
The failed runs returned status zero. The harness caught the exception in
stdout. The JSON retains those failures and the separate warm-up.

| Successful rounds only | Lambda s | Operator calls | RHS columns | Wall s (range) | Peak GiB (range) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Release | 8.194 | 803 | 1,460 | 40.340 (40.26–40.42) | 4.972 (4.948–4.995) |
| Final, same input | 8.254 | 803 | 1,460 | 40.400 (40.14–40.66) | 5.099 (5.077–5.122) |
| Final, canonical | 4.603 | 410 | 805 | 37.165 (37.15–37.18) | 5.192 (5.160–5.224) |

The canonical runs spent 44% less time solving lambda and 7.9% less time
overall than the release in these two complete rounds. Peak RSS rose 4.4%.
The Z phase alone took about 21 s. This small sample is sensitive to the
Z convergence failures.

A [separate sensitivity test](../../memory_stream/cost_lambda10.json) changed
only `zthresh` to 1e−10 in all three inputs. Each node rotated the
starting mode, with no warm-up. On cu064, release, final direct and
canonical completed in 49.51, 47.38 and 43.92 s with 5.087, 5.241 and
5.436 GiB peaks. On cu013 the final direct solve and on cu052 the
canonical solve stopped at request 19. Their true residuals were about
1.28e−9. Each failure stopped that node's series. The single complete
round is insufficient to establish a repeatable speedup. Keep true
residual verification enabled when evaluating this target list.

## 1TPE memory peak

The matched pair above uses [the same cc-pVDZ input](../../memory_stream/tpematch-input.json),
a Davidson subspace of eight and two derivatives. These engineering
fixtures have no independent validation of the physical active-space choice.

The [earlier three-pair series](../../memory_stream/tpereps.json) compared the
release with [a different final configuration](../../memory_stream/tpelive-input.json)
using a 128 GiB budget, explicit Z limits and streamed gradients. Median time
went from 133.99 to 133.19 s and median peak RSS from 65.24 to 68.56 GiB
(+5.1%). The first pair used separate nodes. The other two pairs alternated
on cu085. All three runs sampled their largest RSS at `dshift`, before the
gradient contraction. A sample identifies when memory was resident. It
cannot attribute all those bytes to allocations in that stage.

[An additional cu188 experiment](../../memory_stream/cost_width.json) added
only `smith_opt.lambda_rhs_tile=1` to the streamed input. The sequential
solver took 132.33 s (132.21–133.21) with a 71.86 GiB process peak
(71.19–71.89). One control on the same node took 130.44 s with 68.45 GiB.
The observed maximum exceeded every sampled RSS value in the sequential
runs. Reducing this width did not help on 1TPE.

The [64 GiB 2TPE aug-cc-pVDZ case](STREAMING.md#2tpe-and-remaining-memory-limits)
still stops at PT2 admission. The largest unreduced amplitude sector alone
requires about 214 GiB. There is no elapsed time or measured process peak
for a complete calculation.

## SA8-CAS(12,12) on H₂O₂

[Whole-process records and phase timings](../../memory_stream/cost_cas12.json)
show why a release speedup cannot be quoted here. At 16 threads the
release stopped during Z after 748.72 s. The 11.91 GiB peak covers a
partial calculation. At the same `zthresh=1e-8` an intermediate row build
finished in 837.40 s with 10.82 GiB peak RSS. In the completed stages, RDM
plus denominators went from 83.19 to 66.29 s, while the timed direct4
and CI contractions rose from 42.91 to 437.70 s. The release deferred
and batched those contractions. The row implementation processed two
targets separately. These were single runs on different nodes.

The final 32-thread runs used `zthresh=1e-11`. [Layout A](../../memory_stream/cas12-tight-a-input.json)
took 602.87 s at 10.33 GiB and [layout B](../../memory_stream/cas12-tight-b-input.json)
took 588.13 s at 21.41 GiB. Different CI and RDM tiles and 96 versus 512
Z columns changed both memory and work. Each layout ran once on a
different node. [The derivative check](../../memory_stream/large_csf.json)
compares the two final layouts. The release validates the eight printed
PT2 energies only.

## Measurement and reproduction

All jobs ran through `hpcr -H ikkem` and Slurm. [Build provenance](../../memory_stream/source.json)
pins the release `18f5a95` and the final working tree by changed-source
digest and installed library hashes. Both builds used GCC 12.1,
`-O3 -g0 -DNDEBUG -fopenmp`, Intel MPI, MKL LP64 and no ScaLAPACK. Each
process used one rank with close core binding. Cold small cases used 16
threads and 64 GiB. TPE used 32 threads and 128 GiB. Warm oxazole used
eight threads and warm nitromethane six, each with 24 GiB.

[Reproduction commands](../../../../tools/xms_memory/README.md#matched-time-and-peak-rss)
use a new working directory per process. Warm archive comparisons use
[test_waves.py](../../../../tools/xms_memory/test_waves.py) with the issue 2
and 3 fixtures. The second of three repetitions reversed executable order.
The records map those samples back to the actual builds. For the cold small
cases round −1 preloads the binaries and filesystem caches and is excluded.
Every timed cold run computes a fresh reference. TPE and archived runs
include the first process. Same-node runs can share a machine with other jobs.

Cold times come from GNU time and archive times from a monotonic clock
around the timed process. GNU time maximum RSS in KiB divided by 1,048,576
gives GiB for all cases. The job memory limit, the allocation ledger and
cgroup high-water marks have different scopes. An individual process peak
can exceed the largest sample taken at a stage boundary.

Every complete timed pair passed signed comparisons of all exported energies,
forces and full couplings. Limits were 1e−9 Eh, 5e−8 Eh/bohr and 1.4e−7,
respectively. The default Fulvene test preserves the shipped Z stopping
criterion. The tighter storage and lambda runs check explicit true residuals
and native oxazole checks the native residual. Failed solves are excluded
from elapsed time comparisons even if the program returns zero.
