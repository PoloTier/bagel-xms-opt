# Documentation Standard & Promotion Policy

> User Docs Entry: [../README.md](../README.md) · Developer Docs Entry: [README.md](README.md) · Research Archive: [../research/README.md](../research/README.md)

This repository separates **User Documentation**, **Developer Documentation**, and **Research / Historical Notes** so end-users see only stable, verified workflows while developers and method researchers have a structured, scannable record of every optimization's **gain**, **mechanism**, and **known limitations**.

---

## 1. Three-Tier Documentation Architecture

| Tier | Location | Audience | Lifecycle | What Belongs Here | What Is Forbidden |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tier 1: User Docs** | `docs/xms_opt/*.md` (top level) | Domain scientists running `BAGEL` | **Living, minimal, strictly synced to released behavior** | `README.md` (Feature Matrix), `QUICKSTART.md`, `JSON_REFERENCE.md`, `BENCHMARKS.md`, `TIMELINE.md`, `CHANGELOG_AND_COMMITS.md`, `CHANGELOG_POST_V1.md` | Unmerged experimental flags, exploratory sweeps, raw CSV tables, long derivations, or unverified branch behavior |
| **Tier 2: Developer Docs** | `docs/xms_opt/dev/` | Maintainers, contributors, power users | **Living technical specs tied to merged code or active working-tree PRs** | Architecture specs, memory lifetime models, driver build/replay guides, validation & stability audits (`dev/streaming/`, `dev/xms_cpu/`), and this standard (`dev/DOC_STANDARD.md`) | Advertising uncommitted/unmerged flags as default user behavior |
| **Tier 3: Research & Historical Notes** | `docs/xms_opt/research/` | Method developers & reviewers | **Point-in-time / immutable** | Experimental branch studies (e.g., `feat/hh-spectral-response` in `research/hh/`), technical articles (`xms_cpu_article/`), early comparison reports (`research/history/`), and diagnostic CSVs | Modifying User Docs (`QUICKSTART.md`, `JSON_REFERENCE.md`) before passing the Promotion Gates |

### Language & Naming Rules
- **User Docs & Developer Indexes (`docs/xms_opt/*.md`, `dev/README.md`, `dev/DOC_STANDARD.md`, `research/README.md`)**: Write in concise **English**.
- **Deep-Dive Developer / Research Reports**: English preferred; Chinese (`*_CN.md`) is acceptable for internal research/audit reports when indexed in English from `dev/README.md` or `research/README.md`.
- **Orbital Transfer Terminology**: Always write **Atomic-Following Orbital Transfer (`load_ref` with `continue_geom: false`)** — never ambiguous shorthand like `native`. Fixed-geometry cross-AO overlaps (`intor_cross` / `MixedBasis<OverlapBatch>`) are strictly forbidden (`cross_ovlp_calls == 0`).
- **Changelog Separation**: Keep `CHANGELOG_AND_COMMITS.md` frozen for `v1.0.0` (Waves 1–6). Record all subsequent changes in `CHANGELOG_POST_V1.md` following *Keep a Changelog* categories (`Added`, `Changed`, `Fixed`, `Performance`), with uncommitted work under `[Unreleased]`.

---

## 2. How to Document Every New Feature in Developer Docs

Whenever you add a new optimization, solver, storage mode, or stability fix, create or update a doc under `docs/xms_opt/dev/<topic>/` (or `docs/xms_opt/research/<topic>/` if it lives on an experimental branch) and **start the document with the mandatory Feature Card below**.

A reader must be able to answer **three questions in under 30 seconds**:
1. **How much faster / smaller is it?**
2. **Where does the speedup / memory saving come from?**
3. **What are its problems, accuracy limits, or unsupported cases?**

### Mandatory Developer Feature Card Template

```markdown
# <Feature or Optimization Name>

## Feature Card

- **Status**: `Experimental Branch (<branch>)` | `Working Tree (Uncommitted)` | `Merged (xms-cpu)` | `Merged (BAGEL)`
- **Code Scope**: `<files / commit hash / binary>`
- **Gain (Speedup / RAM)**: `<exact paired numbers, e.g., 1.12x faster & 2.80x less RAM on 1TPE cc-pVDZ (32c), vs baseline <commit>>`
- **Where the Gain Comes From**: `<concrete stage breakdown + algorithmic mechanism, e.g., Z-CASSCF 3.53x via intra-Z AO panel reuse>`
- **Known Issues & Limits**:
  - **Accuracy / Parity**: `<max |dE|, |dF|, |dN|, Z_TRUE_RESIDUAL, and FD error vs reference>`
  - **Scope Limits**: `<e.g., single-rank only, singlet CSF only, no NACME, nfrozenvirt=0>`
  - **Open Issues**: `<explicit list of failing cases, edge regressions, or unverified regimes>`
- **JSON Interface & Default**: `<JSON block/keys, default value, zero non-OMP env vars, fallback behavior>`

## 1. Mechanism & Implementation
<Concise algorithmic description, memory footprint formula, and touched source files.>

## 2. Verification & Reproduction
<Exact build/test commands, hardware/thread pinning, baseline commit/SHA-256, and pass/fail thresholds.>

## 3. Measured Results & Failure Log
<Paired table (baseline vs candidate) — always include failed or out-of-tolerance cases alongside passing ones.>
```

### Required Rules for Developer Docs
- **Always report paired measurements**: Same node, same thread pinning, same tolerances, exact baseline commit or library SHA-256. Never mix cold-start and fixed-orbital timings in the same headline ratio.
- **Never hide failures or caveats**: Record timeouts, Z non-convergence, out-of-tolerance components, and scope exclusions explicitly in `Known Issues & Limits`.
- **Keep raw data organized**: Put large CSV/JSON dumps inside a sibling data folder, not inline in Markdown.

---

## 3. Promotion Gates: Moving a Feature from Dev / Research to User Docs

A feature moves along a strict one-way promotion pipeline:

```text
research/ (Prototype / Unmerged Branch)
   │  Gate R -> D: Reproducible mechanism, clear code diff, documented failure modes
   ▼
dev/ (Engineering Spec / Active PR or Separate Driver)
   │  Gates 1–5 (ALL required)
   ▼
docs/xms_opt/*.md (User Docs: JSON_REFERENCE, README, CHANGELOG_POST_V1, BENCHMARKS, QUICKSTART)
```

A feature **may be promoted into User Docs ONLY when ALL 5 gates pass**:

### Gate 1 — Merged, Self-Contained & Default-Safe
- Code is **committed** on the target release branch (`release/*` or `main`) — not only in an uncommitted working tree or experimental worktree.
- Controlled strictly via **pure JSON** (zero non-OMP `BAGEL_*` environment variables, zero `LD_PRELOAD`).
- Either enabled automatically with safe fallback guards (`"auto"`), or clearly opt-in (`default: false / "off"`) with explicit refusal/diagnostic on unsupported inputs (MPI `world_size > 1`, open-shell, DKH, etc.).

### Gate 2 — Numerical Equivalence & Physical Invariants Verified
- Reproduces reference SS-SR XMS-CASPT2 equations within project acceptance bars (or documents an intentional, user-selectable tolerance/model difference):
  - `|dE_pt2| <= 1e-9 Eh` (`<= 1e-8 Eh` for cross-algorithm `xms-cpu` paired protocols)
  - `|dF| <= 5e-8 Eh/a0` (`<= 1e-8 Eh/bohr` for fixed-orbital replay)
  - `|dN| <= 1.4e-7`, `|dTDM| == 0.0`, and explicit final `Z_TRUE_RESIDUAL <= zthresh`
- Any change to gradient, response, or whitening logic is checked against **independent central finite differences** (not only self-consistency against `--reference`).
- Any cross-geometry workflow obeys **Atomic-Following Orbital Transfer (`load_ref` with `continue_geom: false`)** with `cross_ovlp_calls == 0`.
- Zero unexplained regressions across cache toggles, thread counts, or small/medium reference molecules.

### Gate 3 — Verified Performance or Memory Benefit
- Paired same-node benchmarks demonstrate a real speedup or memory-envelope unlock without regressing default small/medium runs.
- Exact hardware, core count, baseline commit, and peak RSS are recorded in the dev report.

### Gate 4 — Automated Regression Test & Example JSON
- Automated unit or integration test passes under `tools/` (e.g., `tools/xms_memory/` or `tools/xms_cpu/`).
- If new user-facing JSON keys or workflows are introduced, a minimal validated example exists in `examples/xms_opt/` (or `examples/xms_cpu/`).

### Gate 5 — Atomic User-Doc Update Checklist
Update the User Docs in the **same commit/PR** as promotion:

| User Document | Required Update on Promotion |
| :--- | :--- |
| [../JSON_REFERENCE.md](../JSON_REFERENCE.md) | Add every new JSON key, type, default, valid range, and fallback/refusal rule (source-verified). |
| [../README.md](../README.md) | Add or update **one row** in the Feature Matrix (`Status`, `Gain`, `Where It Comes From`, `Known Issues & Limits`, `Docs`). |
| [../CHANGELOG_POST_V1.md](../CHANGELOG_POST_V1.md) | Move the item out of `[Unreleased]` into a dated release entry with commit hash and concise `What / Gain / Issue` bullets. |
| [../TIMELINE.md](../TIMELINE.md) | Add a 1-row milestone entry if it represents a new capability phase. |
| [../BENCHMARKS.md](../BENCHMARKS.md) | Update headline benchmark tables only if it supersedes prior `v1.0.0` or Wave 3 headline numbers. |
| [../QUICKSTART.md](../QUICKSTART.md) | Update **only** if typical first-time user build or run commands changed. |

---

## 4. Pre-Commit Documentation Audit

Before committing documentation changes, run this zero-dependency link check from the repository root and require `Broken links remaining: 0`:

```bash
python3 - <<'PY'
import re
from pathlib import Path

root = Path(".")
targets = [
    root / "README.md",
    root / "README_XMS_OPT.md",
    root / "examples/xms_opt/README.md",
    root / "tools/xms_memory/README.md",
] + sorted((root / "docs/xms_opt").rglob("*.md"))

link_re = re.compile(r'!?\[[^\]]*\]\(([^)]+)\)')
broken = []
for md in targets:
    for m in link_re.finditer(md.read_text(encoding="utf-8")):
        href = m.group(1).strip()
        if href.startswith(("http://", "https://", "mailto:", "#")):
            continue
        p = href.split("#", 1)[0]
        if p and not (md.parent / p).resolve().exists():
            broken.append((str(md), href))
print(f"Checked {len(targets)} files. Broken links remaining: {len(broken)}")
for item in broken:
    print(" ", item)
assert not broken
PY
```
