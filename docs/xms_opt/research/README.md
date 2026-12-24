# Research & Historical Notes (`docs/xms_opt/research/`)

> User Docs: [../README.md](../README.md) · Developer Docs: [../dev/README.md](../dev/README.md) · Promotion Rules: [../dev/DOC_STANDARD.md](../dev/DOC_STANDARD.md)

This directory archives **experimental branch studies** (not merged into `release/v1.0.0`) and **historical point-in-time reports**. Nothing in this folder should be treated as active `BAGEL` user documentation until it passes the Promotion Gates in [../dev/DOC_STANDARD.md](../dev/DOC_STANDARD.md).

---

## 1. `hh` Internal-Contraction Studies (`research/hh/`, branch `feat/hh-spectral-response`)

> **Not merged into `release/v1.0.0`** — experimental code lives in the separate `feat/hh-spectral-response` worktree (`tools/hh_response`, `tools/hh_projector`, `tools/hh_continuation`). Main `release/v1.0.0` paths keep the original overlap cutoff unchanged.

| Step | Document | Gain / Finding | Limitation / Why Not Promoted |
| :---: | :--- | :--- | :--- |
| 1 | [hh/XMS_CPU_RANK_CN.md](hh/XMS_CPU_RANK_CN.md) | Traced 99.47% of Nitromethane N2-y ±600 μbohr jump to root-2 `hh` #43 crossing `1e-9` (reproduced in upstream BAGEL); isolated same-rank subspace rotation | Diagnostic study only |
| 2 | [hh/XMS_CPU_SMOOTH_CN.md](hh/XMS_CPU_SMOOTH_CN.md) | Plan A $C^2$ spectral floor eliminates all 14 energy jumps; proved full matrix spectral derivative is needed | Modifies PES slopes; prototype only |
| 3 | [hh/XMS_CPU_HH_GRAD_CN.md](hh/XMS_CPU_HH_GRAD_CN.md) | Plan A analytic nuclear gradient: S₁ ±10 μbohr max FD error `1.43e-7 Eh/bohr` (`1.008×` cost) | S₃ local gradient is highly sensitive to smoothing width $b$ (even flips sign); `hh` single-target only |
| 4 | [hh/XMS_CPU_PROJECTOR_CN.md](hh/XMS_CPU_PROJECTOR_CN.md) | Keeps original energy & hard cutoff; adds kept/discarded rotation $\Omega_{dk}$ + quad-precision whitening (`fine`), cutting same-rank FD error `7.66e-5 → 8.21e-7` | Cannot remove discontinuities across rank jumps; `hh` single-target only (no NACME / other 6 sectors) |
| 5 | [hh/XMS_CPU_CONTINUATION_CN.md](hh/XMS_CPU_CONTINUATION_CN.md) | Adjacent-frame `hh` continuation removes both S₁ steps (`<4e-12` round-trip); showed global `1e-10` cutoff worsens origin jumps | Branch depends on starting frame; not integrated with dynamics or NACME |

---

## 2. Historical 2026-12-22 CPU Article & Early Comparisons

| Document | Contents | Note |
| :--- | :--- | :--- |
| [XMS_CPU_ACCELERATION_CN.md](XMS_CPU_ACCELERATION_CN.md) | 2026-12-22 technical article: derivation, 14-config paired timings (`1.72×` E / `1.99×` F), TPE gradient reproducibility limit | Uses earlier research binary; superseded for `release/v1.0.0` by [../dev/xms_cpu/XMS_CPU_VALIDATION_CN.md](../dev/xms_cpu/XMS_CPU_VALIDATION_CN.md) |
| [xms_cpu_article/README.md](xms_cpu_article/README.md) | Offline audit script (`audit.py`), plot generator (`figures.py`), and 3 SVGs (paired with `xms_recycle/`) | Self-contained reproducibility kit |
| [XMS_CPU_HISTORY_CN.md](XMS_CPU_HISTORY_CN.md) | Index of earlier 2026-12-22 stability, version, and FD studies ([history/STABILITY_CN.md](history/STABILITY_CN.md), [VERSIONS_CN.md](history/VERSIONS_CN.md), [DERIVATIVES_CN.md](history/DERIVATIVES_CN.md)) | Historical research binaries only |
