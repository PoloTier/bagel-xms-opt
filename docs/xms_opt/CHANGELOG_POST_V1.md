# Post-`v1.0.0` Changelog

> Frozen `v1.0.0` (Waves 1–6) release notes remain in [CHANGELOG_AND_COMMITS.md](CHANGELOG_AND_COMMITS.md).
> For the one-page Gain / Mechanism / Issue matrix, see [README.md](README.md). For chronology, see [TIMELINE.md](TIMELINE.md).

---

## [Unreleased · Working Tree on `release/v1.0.0`] — 2026-12-23

*Base: `abcb7db64`. Touches `src/df/ao_panels.{cc,h}`, `src/scf/hf/fock.cc`, `src/ci/fci/mofile.cc`, `src/grad/cpcasscf.cc`, `src/xms_memory_trace.cc`, and `tools/xms_cpu/`.*

- **AO Stepwise Spectral Whitening** (`BAGEL` + `xms-cpu`):
  - **What**: Applies $B=U^T X \to d_k B_{ki} \to U B$ instead of multiplying dense $W=U\,\mathrm{diag}(s^{-1/2})U^T$ in managed references, releasing spectral factors at the reference boundary.
  - **Gain**: Same-node Q-toggle parity improved to `14/14` energies (`<=7.39e-12 Eh`) and `7/14 → 13/14` gradients (TPE `aug-DZ` `1.66e-5 → 2.95e-8 Eh/bohr`, `561×`).
  - **Issue**: TPE `aug-DZ` Q-toggle (`2.95e-8`) and 16-vs-32 thread (`2.29e-8`) max diffs still slightly exceed `1e-8 Eh/bohr`.
- **Z-CASSCF Gauge & Projection Fixes** (`BAGEL` + `xms-cpu`):
  - **What**: Zero-gauge for intra-frozen-core off-diagonal imaginary-shift responses; repeated full-root CI projection $P=I-CC^T$ in Z-CASSCF with full-operator residual verification; stationary $X_{vo}$ reconstruction in single-target `xms-cpu`.
  - **Gain**: Fixes trans-stilbene `CAS(6,6)` Z stagnation (`66 iters`, true residual `8.32e-13`) and removes near-degenerate core-rotation amplification.
- **Semicanonical CI Response Completion** (`tools/xms_cpu/cpcasscf.cc.patch`, `test_ci_response.py`):
  - **What**: Adds the missing one-sided $G[Z_{\rm sc}]_{AA}$ term via $(G[Z]+G[Z]^T-G[D])_{AA}$ using FCI KH active integrals ($O(a^4)$), two-pass RHS orthogonalization, and `XR_VERIFY_RANK` diagnostics.
  - **Gain**: Nitromethane N2-z FD error drops `1.19e-5 → ~9e-9 Eh/bohr`.
  - **Issue**: Currently patched only in standalone `xms-cpu` (not yet ported to main `BAGEL` / NACME); Nitromethane N2-y still jumps (`3.28e-4`) at `hh` rank crossings.
- **Experimental Research Track (Archived Only — `release/v1.0.0` code unchanged)**:
  - Code in separate worktree `feat/hh-spectral-response`; reports/CSVs in `docs/xms_opt/research/hh/` & `docs/xms_opt/dev/xms_cpu/ci_response/`. Covers `hh` rank-jump attribution, Plan A smooth gradient (S₃ sensitive to smoothing width), exact hard-cutoff `hh` projector derivative (`7.66e-5 → 8.21e-7` same-rank), and adjacent-frame continuation (start-branch dependent).

---

## [2026-12-23] Fixed-Orbital `xms-cpu` Driver (`b4a225221`, `abcb7db64`)

- **What**: Standalone single-target, full-virtual singlet CSF driver (`tools/xms_cpu/`, `examples/xms_cpu/`) with built-in `--reference` and `--verify` modes.
- **Gain**: Median **`1.67×` pure XMS energy** and **`2.02×` fixed-CI + energy + S₁ gradient** across 14 configs (`32c` IKKEM, `abcb7db64`). Stage breakdown: **Z `3.53×`** (intra-Z AO/weight cache), **PT2 `2.00×` / Λ `2.00×`** (7-sector Schur preconditioner), **Pass 3 `1.65×`** (upper-triangle RI Gram cache), **GradInt `3.17×`**.
- **Issues / Limits**: Excludes cold RHF/CASSCF (`~1.50×` est. with cold ref); single-target diagonal gradient only (no NACME / multi-target); numerical reproducibility caveats documented in [XMS_CPU_VALIDATION_CN.md](dev/xms_cpu/XMS_CPU_VALIDATION_CN.md).

---

## [2026-12-23] Reference `q_cache` & Direct PanelDF K/Z (`24beaf160`)

- **What**: `xms_memory.q_cache` (`off` / `memory` / `file`) caching whitened AO triangles $L(Q)$ during RHF/CASSCF (`JK1` fused micro-Hessian), plus shell-streamed direct contractions `casscf_opt.k_panel_mode` and `z_panel_mode` (`auto` / `half` / `direct`).
- **Gain**: Avoids repeated raw AO half-transforms in RHF/CASSCF and shares auxiliary shells across multi-RHS Z & projected K within `<=2 GiB` scratch.
- **Issues / Limits**: `q_cache` defaults to `off` and needs `8 q n(n+1)/2` B (`~15 GiB` 2TPE DZ / `~52 GiB` aug-DZ); dense $W$ whitening caused TPE Q-toggle drift until stepwise whitening (working tree).

---

## [2026-12-21] Zero-`aibj` Streaming, PanelDF & Memory-Bounded Gradients (`c9b30883c`, `53c6015bf`)

- **What**: Top-level `xms_memory` preflight & `MemAvailable`-semantics cgroup accounting, Zero-`aibj` RI streaming (`smith_opt.aibj_stream="auto"`), triangular shell-aligned `PanelDF` (zero `POSIX_FADV_DONTNEED`), Native CSF row panels (`cimaxchunk`, `rdm_bra_max_kets`), streamed `grad_opt`, bounded `z_memory_mib` / `z_block_max_columns` / `z_target_tile`, and `examples/xms_opt/06`–`07`.
- **Gain**: `1TPE DZ` `117.4 s / 23.5 GiB` (`1.12×` faster & `2.80×` less RAM vs `18f5a95`; passes hard `32G`); `2TPE DZ` (92 atoms E+F+N) passes hard `64G` (`5761 s / 48.5 GiB` vs `1.84 TB`); `SA8-CAS(12,12)` `335 s / 8.2 GiB` (`7.8×` faster CI vs Wave 0).
- **Issues / Limits**: Single-rank real molecular jobs only; file AO + `direct_df` adds recomputation on small molecules; `2TPE aug-DZ` (`1556` AO, `128G`) timed out at 6 h in pre-fix `FGMRES(9)` (`FGMRES(96)` re-run `4810768` open); complete molecular `CAS(14,14)` open.

---

## [2026-12-20] Post-`v1.0.0` Wave 6 Follow-ups (`bca0926a2..18f5a95bd`)

- `bca0926a2`: Initialize empty NAMD `Matrix` fields and honor explicit `load/save_namd_history=false`.
- `f1225f371`: Route large-det `z_batch=auto` sequentially and unify Z-CASSCF convergence checks.
- `ba8f42353`: Adaptive inexact `CsfRelaxedCISchur`, stagnation rollback, and cooldown scheduling.
- `d02032496`: Wave-preserving chunked `lambda_batch` and canonical-orthogonalized Block-LinearRM.
- `18f5a95bd`: Multi-target batched fused `direct4+CI_contr` and tail-wave elimination.

---

## Commit Index (`3929227da..abcb7db64`, 10 Commits)

| Commit | Date | Area | Summary |
| :--- | :--- | :--- | :--- |
| `bca0926a2` | 2026-12-20 | NAMD | `fix(namd): initialize empty Matrix fields and honor explicit load/save_namd_history=false` |
| `f1225f371` | 2026-12-20 | Grad/Z | `fix(grad): route large det z_batch=auto sequentially and unify Z-CASSCF convergence checks` |
| `ba8f42353` | 2026-12-20 | CASSCF | `perf(casscf): adaptive inexact CsfRelaxedCISchur, stagnation rollback, and cooldown auto scheduling` |
| `d02032496` | 2026-12-20 | CASPT2 | `perf(caspt2): wave-preserving chunked lambda_batch and canonical-orthogonalized Block-LinearRM` |
| `18f5a95bd` | 2026-12-20 | Grad/CI | `perf(caspt2grad): multi-target batched Fused direct4+CI_contr and tail-wave elimination` |
| `c9b30883c` | 2026-12-21 | Streaming | `perf(xms-opt): zero-aibj RI-streamed XMS-CASPT2, PanelDF streaming, and memory-bounded gradients` |
| `53c6015bf` | 2026-12-21 | Docs | `docs(xms-opt): update JSON reference, memory lifetimes, and verified Wave 3 IKKEM benchmarks` |
| `24beaf160` | 2026-12-23 | DF/Q-Cache | `perf(df): reuse whitened AO panels and batch direct K and Z actions` |
| `b4a225221` | 2026-12-23 | `xms-cpu` | `perf(xms): reuse RI and Z products in a fixed full-space CPU driver` |
| `abcb7db64` | 2026-12-23 | Docs | `docs(xms): explain CPU speedups and their reproducibility limits` |
