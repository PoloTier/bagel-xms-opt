# Fixed-Orbital `xms-cpu` Driver & Stability Engineering (`dev/xms_cpu/`)

> Developer Docs: [../README.md](../README.md) · Doc Standard: [../DOC_STANDARD.md](../DOC_STANDARD.md) · Research Archive (`hh` & 12-22 history): [../../research/README.md](../../research/README.md)

## 1. Driver & Validation (`b4a225221`, `abcb7db64`)

| Document | Gain / Purpose | Where It Comes From | Known Limit / Issue |
| :--- | :--- | :--- | :--- |
| [XMS_CPU.md](XMS_CPU.md) | Standalone single-target full-virtual driver build & replay checks | RI upper-triangle Gram cache, 7-sector Schur preconditioner, batched Pass 3/Y4/GradInt, intra-Z AO/weight cache | Separate binary; singlet CSF single-target only (no NACME, multi-target, or orbital opt) |
| [XMS_CPU_VALIDATION_CN.md](XMS_CPU_VALIDATION_CN.md) | 2026-12-23 IKKEM retest at `abcb7db64` (`1.67×` E / `2.02×` F across 14 configs) | Z `3.53×`, PT2 `2.00×`, Λ `2.00×`, Pass 3 `1.65×`, GradInt `3.17×` (618 runs, 14 failures logged) | Exposed TPE Q-toggle drift (`1.66e-5`), Stilbene `CAS(6,6)` Z stall, thread drift (`2.02e-5`), and FD discrepancies |

## 2. Numerical Stability & Semicanonical CI Fixes (Working Tree, Uncommitted)

| Document | Improvement | Mechanism | Remaining Issue |
| :--- | :--- | :--- | :--- |
| [XMS_CPU_STABILITY_CN.md](XMS_CPU_STABILITY_CN.md) | Q-toggle gradient parity **`7/14 → 13/14`** (TPE `561×`: `1.66e-5 → 2.95e-8`); Stilbene Z fixed (`66 iters`) | Stepwise spectral AO whitening (`ao_panels`/`fock`/`mofile`), frozen-core zero-gauge, repeated full-root CI projection, stationary $X_{vo}$ | Uncommitted; TPE `aug-DZ` Q-toggle (`2.95e-8`) & 16-vs-32 thread (`2.29e-8`) still `>1e-8` |
| [XMS_CPU_CI_RESPONSE_CN.md](XMS_CPU_CI_RESPONSE_CN.md) | Nitromethane N2-z FD error **`1.19e-5 → ~9e-9 Eh/bohr`** | Added missing one-sided $G[Z_{\rm sc}]_{AA}$ via KH active integrals ($O(a^4)$) + two-pass orthogonalization + `XR_VERIFY_RANK` | Uncommitted; patched only in `xms-cpu` (not main `BAGEL`/NACME); N2-y still jumps (`3.28e-4`) at `hh` rank crossings |
| [XMS_CPU_PROFILE_CN.md](XMS_CPU_PROFILE_CN.md) | 14 fixed-orbital configurations, 56 timed runs and 4 CPU profiles | TPE energy and S₁ gradient in 223.00 s. Energy solver and Λ account for 42.5% | [Counters](profiling/hardware.csv) and [DGEMM shapes](profiling/residual_shapes.csv) cover four systems. DRAM traffic was not measured. |

Data archives: `xms_cpu_validation/` · `stability/` · `ci_response/`. For the experimental `hh` research track (`feat/hh-spectral-response`) and 2026-12-22 historical studies, see [../../research/README.md](../../research/README.md).
