# Development & Research Timeline (`main` → `v1.0.0` → Post-`v1.0.0`)

> Feature Summary: [README.md](README.md) · Quick Start: [QUICKSTART.md](QUICKSTART.md) · Changelogs: [`v1.0.0`](CHANGELOG_AND_COMMITS.md) | [Post-`v1.0.0`](CHANGELOG_POST_V1.md)

```mermaid
flowchart LR
    V0["main<br/>BAGEL 1.2.0"] --> V1["2026-12-18<br/>v1.0.0 (Waves 1–6)"]
    V1 --> P1["12-20<br/>Wave 6 Fixes"]
    P1 --> P2["12-21<br/>Zero-aibj & PanelDF"]
    P2 --> P3["12-23 01:15<br/>Q-Cache & Direct DF"]
    P3 --> P4["12-23 01:39<br/>xms-cpu Driver"]
    P4 --> P5["12-23 AM<br/>AO/Z/CI Fixes<br/>(Working Tree)"]
    P5 --> P6["12-23 PM<br/>hh Rank & Projector<br/>(Experimental Branch)"]
```

| Date | Milestone / Commit | What Was Added | Headline Gain | Remaining Problem / Next Trigger |
| :--- | :--- | :--- | :--- | :--- |
| **≤ 2026-12-18** | **`v1.0.0`** (`3929227da`, Waves 1–6) | V2 codegen, `A1` `orth_residual`, `aibj_schur`, `lambda_batch`, `fast_density_deci`, Native CSF, `CsfRelaxedCISchur`, Block-FGMRES Z, batched `GradInt`, atom-following `namd_session` | `8.7×–15.9×` vs `main` (`24c`); `2.6×–3.7×` vs Wave 2 (`32c`) | Large bases (`>1000` AO, e.g., `2TPE`) exceed node RAM (`1.84 TB` resident) → triggered Streaming |
| **2026-12-20** | **Wave 6 Follow-ups** (`bca0926a2..18f5a95bd`) | NAMD/Z bug fixes, adaptive inexact CSF Schur, chunked `lambda_batch`, multi-target batched `direct4+CI_contr` | Eliminates multi-target tail waves & large-det Z batch failures | Resident memory bottleneck unchanged |
| **2026-12-20 – 12-21** | **Streaming M0–M7 + Waves 1–3** (`c9b30883c`, `53c6015bf`) | `xms_memory` preflight, Zero-`aibj` RI streaming, shell-aligned `PanelDF`, CSF row panels, streamed `grad_opt`, bounded `z_memory_mib` | `1TPE DZ` `1.12×` faster & `2.80×` less RAM (`32G` pass); `2TPE DZ` fits `64G`; `CAS(12,12)` CI `7.8×` vs W0 | `PanelDF` still repeats half-transforms in RHF/CASSCF/Z; `2TPE aug-DZ` `FGMRES(96)` re-run open |
| **2026-12-23 01:15** | **Q-Cache & Direct PanelDF** (`24beaf160`) | `xms_memory.q_cache` (`memory`/`file`) + direct shell-streamed `k_panel_mode`/`z_panel_mode` | Reuses whitened AO triangles across RHF/CASSCF & batches multi-RHS Z/K in `<=2 GiB` | Dense $W$ whitening later found to amplify TPE Q-toggle gradient drift (`1.66e-5`) |
| **2026-12-23 01:35–01:39** | **Fixed-Orbital `xms-cpu`** (`b4a225221`, `abcb7db64`) | Separate single-target driver: RI upper-triangle Gram cache, 7-sector Schur preconditioner, batched Pass 3/Y4/GradInt, intra-Z AO & weight cache | `1.67×` pure XMS energy, `2.02×` fixed-CI + E + S₁ grad across 14 configs (`Z` `3.53×`) | IKKEM validation (`12-23`) exposed TPE Q-toggle drift (`1.66e-5`), Stilbene `CAS(6,6)` Z stall, thread drift (`2.02e-5`), and FD errors |
| **2026-12-23 Morning** | **AO/Z Stability & Semicanonical CI Fix** *(Working Tree)* | Stepwise spectral AO whitening, frozen-core zero-gauge, repeated full-root Z projection, stationary $X_{vo}$, missing $G[Z_{\rm sc}]_{AA}$ via KH integrals | Q-toggle parity `7/14 → 13/14` (TPE `561×` drop to `2.95e-8`); Stilbene Z fixed; Nitromethane N2-z FD `1.19e-5 → ~9e-9` | Uncommitted; TPE Q/thread residual (`~2.3–3.0e-8`); CI fix only in `xms-cpu`; Nitromethane N2-y still jumps (`3.28e-4`) |
| **2026-12-23 Afternoon** | **`hh` Rank-Jump, Smooth & Projector Research** *(`feat/hh-spectral-response`)* | Root-2 `hh` #43 rank-jump attribution → Plan A smooth gradient → exact hard-cutoff `hh` projector derivative (`fine`) → adjacent-frame continuation | Plan A removes jumps (`1.43e-7` S₁ FD); projector cuts same-rank FD `7.66e-5 → 8.21e-7`; continuation removes S₁ steps | Experimental only (`release/v1.0.0` untouched): `hh` single-target only; Plan A perturbs S₃ strongly; continuation depends on starting branch |
