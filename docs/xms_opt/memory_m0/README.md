# Cold XMS memory preflight on ikkem

This is the first measurement change requested in [issue #4](https://github.com/PoloTier/bagel-xms-opt/issues/4). It covers sizing, budget checks and resident execution on a small molecule. The 64 GiB 2TPE end-to-end calculation and the large active-space kernels remain open.

## Reproduction

The [validation guide](../../../tools/xms_memory/README.md) gives the Slurm commands. All builds and tests ran on ikkem compute nodes through `hpcr` on 2026-12-20. The baseline was a clean build of [18f5a95](https://github.com/PoloTier/bagel-xms-opt/commit/18f5a95bd4e54397a93af38a7c97ed195331f0cb). The candidate used the same build configuration and untouched objects. It recompiled the changed sources and the installation-specific basis loader, then linked and installed separately.

* Slurm job 4803995 built the release. Job 4804235 built the candidate. The compiler was GCC 12.1.0 with `-O3 -g0 -DNDEBUG -fopenmp`, Intel MPI, MKL LP64 and Intel OpenMP. Both builds disabled ScaLAPACK.
* Job 4804213 ran the standalone tests with assertions enabled. Each sizing process had a 128 MiB address-space limit. Of the 460 sweep points, 66 fit the projected model and 394 returned a diagnostic refusal. Another 78 valid inputs exercised boundaries, including the resident path. Across all 538 valid inputs, 85 fit and 453 returned a diagnostic refusal. All 11 invalid inputs returned status 2. No scientific arrays are constructed by the sizing program.
* Job 4804236 ran each molecular case in a fresh directory on cu053 (Intel Xeon Gold 6338, CPUs 40–55) with one rank and 16 OpenMP and MKL threads. Both dynamic thread controls were off, with `OMP_PROC_BIND=close` and `OMP_PLACES=cores`. The Slurm request was 64 GiB. The effective allowance also includes the measured cgroup constraint.
* Job 4804237 checked the shared allowance in a dry run with two MPI ranks on one node, two threads each, a 4 GiB user ceiling and a 128 MiB reserve. [Checks and hashes](checks.json) include both budget records. This check covers rank coordination before AO allocation.

Job 4804240 verified the compile commands for all 14 changed C++ sources, both installed aug-cc-pVXZ-JKFIT files and the source files used by the standalone checks. The SHA-256 of the candidate source changes was `4197d660d09d167ee410376a4409d286780ca2296952ea91e30c2ba7fd7eda06`. To reproduce that digest, visit the changed and added files under `src/` in lexicographic path order. Feed the repository-relative path, one NUL byte and the file contents for each file into one SHA-256 computation. The CAS(6,6) CSF table hash was `0438adac6c2bc2335da8f80f4708d26ade1bf5b6e5d4b28904a9199a84c8fa80`. The input hashes for native runs include the local table path.

## Fulvene

The [shipped input](../../../examples/xms_opt/01_single_point_efn_det.json) uses SA3-CAS(6,6), cc-pVDZ and cc-pVDZ-JKFIT with a 0.2 imaginary shift. Each repetition ran the release, the candidate without the new key, then the candidate with 16 and 4 GiB ceilings. Each comparison uses the corresponding release run. The extra explicit fourth-order density and native singlet CSF checks each have a separate matched release run.

The [per-run summary](summary.json) includes input hashes, timings, process maximum RSS from GNU time, solver iterations, residuals and maximum component errors. [Numerical outputs](outputs.json) preserve the three energy values, all 36 force components and all 36 full NACME components for the first repetition and the two extra candidate paths. The acceptance limits were 1e−9 Eh, 5e−8 Eh/bohr and 1.4e−7 respectively. Each target also had to pass a recomputed Z residual of at most 1e−8.

| Configuration | Runs | Median wall time (s) | Range (s) | Highest RSS (MiB) | Max ΔE | Max ΔF | Max ΔN |
|---|---:|---:|---:|---:|---:|---:|---:|
| Release | 3 | 3.393 | 3.271–3.486 | 1706.22 | — | — | — |
| Candidate, option omitted | 3 | 3.381 | 3.287–3.531 | 1726.93 | 0 | 0 | 0 |
| Candidate, 16 GiB | 3 | 3.479 | 3.379–3.483 | 1686.31 | 0 | 0 | 1.01e−10 or less |
| Candidate, 4 GiB | 3 | 3.453 | 3.287–3.630 | 1705.95 | 0 | 0 | 0 |
| Explicit fourth-order densities, 4 GiB | 1 | 3.480 | — | 1970.42 | 0 | 0 | 0 |
| Native CSF, 4 GiB | 1 | 3.223 | — | 1713.71 | 0 | 0 | 0 |

Zeros indicate agreement at the precision exported by BAGEL. The largest absolute NACME difference was 1.000000083e−10. The maximum audited Z residual was 8.003e−9 or less. For the first determinant repetition both builds ended T at iteration indices 6, 6 and 7. Both used the existing sequential λ fallback after the batch gate. The two λ solves finished at indices 3, 5, 5 and 2, 6, 4. The determinant Z solves took 32 iterations per target and the native solves took 26. The three-run timing medians were within 3% of the release on this node.

## Interpreting the traces

Read the [16 GiB](high-0.jsonl) and [4 GiB](low-0.jsonl) logs with the [lifetime inventory](../dev/streaming/MEMORY_LIFETIMES.md). Each line is a single JSON record stripped of its stderr prefix. The model estimates named simultaneous objects. The reservation ledger captures managed allocations. Process RSS also includes untracked heap, library work, mapped storage and allocator caches. The cgroup peak can include previous processes in this job. These counters overlap and should never be added.

| First repetition, bytes unless specified | 16 GiB | 4 GiB |
|---|---:|---:|
| Effective allowance | 17,000,038,400 | 4,110,966,784 |
| Estimated peak at λ | 2,229,005,472 | 2,229,005,472 |
| Managed reservation peak | 841,373,640 | 841,373,640 |
| Highest sampled RSS | 1,768,226,816 | 1,762,185,216 |
| Phase at highest sampled RSS | Effective density | GradInt |
| Cgroup high water | 2,321,567,744 | 2,321,567,744 |
| Highest sampled RMA mappings | 328,955,904 | 328,955,904 |
| Managed bytes and live RMA at exit | 0 | 0 |

The peak phase in the model differed from the RSS observation. The solver estimate includes unreduced vectors, while the run used Schur elimination and the sequential λ fallback. Both budgets admitted the same resident representations. The trace shows a 58,014,144-byte raw AO block overlapping the 29,261,520-byte packed copy. Packing storage was released before the 23,887,872-byte `v2` and 7,713,792-byte `B` allocations. Each of the two final `qrs` blocks occupied 58,014,144 bytes. The batched derivative kernel executed 19,530 three-center shell evaluations in one group, equal to 30 × 31 / 2 × 42. At exit the pool still held 205,908,480 bytes of idle mappings. No file-backed RMA mappings appeared in the samples.

## 2TPE

The [preflight trace](tpe2.jsonl) uses two copies of [the monomer](../../../tools/xms_memory/tpe1.xyz), translated by −3 and +3 Å along y. The test substitutes this geometry, aug-cc-pVDZ and aug-cc-pVDZ-JKFIT in the Fulvene input, with `nclosed=175`, `nact=2`, `nstate=2`, `memory_mib=65536` and `dry_run=true`. It retains the frozen core, S1 force, full S0/S1 NACME and imaginary shift settings.

This is a sizing fixture without an optimized structure or validated orbital selection. The cold basis gives 1,556 AO and 5,752 auxiliary functions, with 52 frozen orbitals. A single dense AO DF block would require 111,410,994,176 bytes (103.76 GiB). The full MO integral tensor would require 238,395,125,000 bytes (222.02 GiB). The dry run stopped before constructing either tensor. No energy, force or NACME calculation was attempted for 2TPE.

With the AO task queue, the resident AO stage alone required an estimated 113,164,749,824 bytes. The cgroup had 61,291,266,048 bytes remaining. Subtracting the measured 93,114,368-byte reserve left 61,198,151,680 bytes. The planner refused this stage. GNU time measured a maximum process RSS of 91,880 KiB for the dry run.
