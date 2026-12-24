# Streaming & Memory-Bounded XMS-CASPT2 (`dev/streaming/`)

> Developer Docs: [../README.md](../README.md) · Doc Standard: [../DOC_STANDARD.md](../DOC_STANDARD.md) · User Docs: [../../README.md](../../README.md) · JSON Reference: [../../JSON_REFERENCE.md](../../JSON_REFERENCE.md)

| Document | Gain / Purpose | Key Controls | Known Limit / Caveat |
| :--- | :--- | :--- | :--- |
| [PERFORMANCE.md](PERFORMANCE.md) | IKKEM Wave 3 summary: `1TPE DZ` `1.12×` faster & `2.80×` less RAM (`32G` pass); `2TPE DZ` passes `64G`; `CAS(12,12)` CI `7.8×` vs Wave 0 | `aibj_stream="auto"`, `xms_memory` | `2TPE aug-DZ` (`128G`) timed out at 6 h in pre-fix `FGMRES(9)` (`FGMRES(96)` re-run `4810768` open) |
| [STREAMING.md](STREAMING.md) | Full M1–M7 & Wave 1–3 qualification report | `xms_memory.*` | File AO + `direct_df` trades speed (`Fulvene` `3.44 → 7.12 s`) for RAM on small systems |
| [MEMORY_LIFETIMES.md](MEMORY_LIFETIMES.md) | Per-stage object lifetimes, Zero-`aibj` releases & `MemAvailable` cgroup accounting | `xms_memory.dry_run`, `memory_mib` | Cold-start single-rank real DF only; does not bound third-party BLAS/allocator scratch |
| [STREAM_CSF.md](STREAM_CSF.md) | Native singlet CSF row-panel RDM & CI kernels (`CAS(12,12)` fits `8.2 GiB`) | `smith.cimaxchunk`, `rdm_bra_max_kets` | Sparse table & projected CI stay resident; full molecular `CAS(14,14)` remains open |
| [STREAM_GRAD.md](STREAM_GRAD.md) | Streamed gradient density drops `8 g q n²` `qrs` to `8 g q o n` `qri` | `grad_opt.*` | Reducing `response_group` can switch block Z to scalar Z (use tight `zthresh` for parity) |
| [STREAM_Z.md](STREAM_Z.md) | Bounds Z-CASSCF V/Z basis & replans on restart | `z_memory_mib`, `z_block_max_columns`, `z_target_tile` | Tight caps shorten Krylov basis and increase restart count |
| [CASSCF_DIRECT_DF.md](CASSCF_DIRECT_DF.md) | Streams projected K & multi-RHS orbital Z directly over auxiliary shells (`<=2 GiB` scratch) | `k_panel_mode`, `z_panel_mode` | Single-rank PanelDF only; falls back to half-transform if scratch check fails |
| [Q_CACHE.md](Q_CACHE.md) | Caches whitened AO triangles $L(Q)$ in RHF/CASSCF (`JK1` fused micro-Hessian) | `xms_memory.q_cache` | Defaults to `off`; needs `8 q n(n+1)/2` B (`~15–52 GiB` on 2TPE); requires stepwise whitening (working tree) for TPE gradient stability |

Companion raw archives: [memory_m0/README.md](../../memory_m0/README.md) · `docs/xms_opt/memory_stream/` (kept in place for `tools/xms_memory/benchmark.py`) · [tools/xms_memory/README.md](../../../../tools/xms_memory/README.md).
