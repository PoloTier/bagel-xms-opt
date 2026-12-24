# Developer Documentation (`docs/xms_opt/dev/`)

> User Docs: [../README.md](../README.md) · **Doc Standard & Promotion Gates**: [DOC_STANDARD.md](DOC_STANDARD.md) · Research Archive: [../research/README.md](../research/README.md)

This directory holds **engineering specifications, memory models, driver build guides, and verification reports** for features merged into `release/v1.0.0` or active in the working tree. For how to write a new feature doc and when to promote it to User Docs, follow [DOC_STANDARD.md](DOC_STANDARD.md).

---

## Developer Doc Index

| Track | Entry Point | Code Status | Headline Gain | Primary Known Issue / Limit |
| :--- | :--- | :--- | :--- | :--- |
| **Documentation Standard** | [DOC_STANDARD.md](DOC_STANDARD.md) | Policy | Enforces 3-tier split, Feature Cards & 5 Promotion Gates | Keep updated whenever acceptance tolerances or JSON namespaces change |
| **Streaming & Memory-Bounded XMS** | [streaming/README.md](streaming/README.md) | Merged (`BAGEL`: `c9b30883c`, `24beaf160`) | `1TPE DZ` `1.12×` faster & `2.80×` less RAM (`32G` pass); `2TPE DZ` passes `64G`; `CAS(12,12)` CI `7.8×` vs Wave 0 | Single-rank real DF only; `2TPE aug-DZ` `FGMRES(96)` re-run `4810768` open; molecular `CAS(14,14)` open; `q_cache` defaults to `off` |
| **Fixed-Orbital `xms-cpu` & Stability Fixes** | [xms_cpu/README.md](xms_cpu/README.md) | Merged (`b4a225221`) + Working Tree fixes | `1.67×` pure XMS energy / `2.02×` fixed-CI + E + S₁ grad (`32c`); working-tree fixes raise Q-toggle parity `7/14 → 13/14` & cut Nitromethane N2-z FD `1.19e-5 → ~9e-9` | Separate single-target singlet CSF binary; working-tree fixes uncommitted; TPE Q/thread residual `~2.3–3.0e-8`; CI fix only in `xms-cpu`; N2-y still jumps at `hh` rank crossings |

Companion raw streaming archives kept at original paths for tooling compatibility: [../memory_m0/README.md](../memory_m0/README.md) · `docs/xms_opt/memory_stream/` (`tools/xms_memory/benchmark.py`) · [../../../tools/xms_memory/README.md](../../../tools/xms_memory/README.md).
