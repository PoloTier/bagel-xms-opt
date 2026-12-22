"""Compare a reference BAGEL with a build supporting PanelDF direct contractions."""
import argparse
import json
import os
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from test_efn import EXAMPLE, LIMITS, run, values
from test_z import residuals


def check_routes(label, records, mode, k, z, batch):
    if mode == "resident":
        assert not records, (label, records)
        return
    assert len(records) == 1 and records[0]["source"] == mode, (label, records)
    stats = records[0]
    calls, rhs = stats["z_direct_calls"], stats["z_direct_rhs"]
    # Fulvene's half fits in one pass. Only computed Z defaults to direct.
    use_z = z == "direct" or (z == "auto" and mode == "computed")
    assert (stats["k_direct_calls"] > 0) == (k == "direct"), (label, stats)
    if not use_z:
        assert calls == rhs == 0, (label, stats)
    elif batch == "on":
        # Some audit iterations may be singletons. Require a shared pass.
        assert 0 < calls < rhs <= 2 * calls, (label, stats)
    else:
        assert calls == rhs > 0, (label, stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("release", "candidate", "work"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--rounds", type=int, default=1, help="alternating reference/auto pairs")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    # Keep the two-RHS workspace below Fulvene's one-half limit even on
    # very wide hosts. Respect smaller allocations and explicit team sizes.
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    threads = min(32, available or 1, int(os.environ.get("OMP_NUM_THREADS", "32").split(",")[0]))
    os.environ["OMP_NUM_THREADS"] = str(threads)
    work = args.work.resolve()
    work.mkdir(parents=True)
    cases = [("ref", "computed", "auto", "auto", "on"),
             ("auto", "computed", "auto", "auto", "on")]
    plan = [pair for i in range(args.rounds) for pair in (cases if i % 2 == 0 else reversed(cases))]
    plan += [("half", "computed", "half", "half", "on"),
             ("k_only", "computed", "direct", "half", "on"),
             ("both", "computed", "direct", "direct", "on"),
             ("seq", "computed", "direct", "direct", "off"),
             ("file", "file", "auto", "auto", "on"),
             ("file_direct", "file", "direct", "direct", "on"),
             ("resident", "resident", "auto", "auto", "on")]
    results = []
    for i, (name, mode, k, z, batch) in enumerate(plan):
        label = "%02d_%s" % (i, name)
        data = json.loads(EXAMPLE.read_text())
        method = data["bagel"][1]["method"][0]
        method.update(thresh=1e-10, thresh_micro=1e-7, zthresh=1e-11)
        opts = method["casscf_opt"]
        opts.update(profile=True, z_profile=False, z_batch=batch, z_target_tile=2, z_verify_residual=True)
        if name != "ref":
            opts.update(k_panel_mode=k, z_panel_mode=z)
        cfg = data["xms_memory"] = dict(memory_mib=65536, ao_storage=mode)
        if mode != "resident":
            cfg["ao_tile"] = 16
        if mode == "file":
            cfg.update(scratch_dir=".", scratch_mib=100)
        binary = args.release if name == "ref" else args.candidate
        case, out, err, trace, row = run(binary.resolve(), work, label, data)
        assert "Second-order optimization converged" in out and "failed to converge" not in out.lower()
        assert trace[-1]["complete"] and trace[-1]["reserved"] == trace[-1]["pending"] == 0
        row.update(name=name, threads=threads, z=sum(map(float, re.findall(r"- Z-CASSCF solution +([\d.]+)", out))))
        row["residuals"] = residuals(out, "Z_TRUE_RESIDUAL")
        assert row["z"] > 0
        row["ao"] = [ev for ev in trace if ev["kind"] == "ao_panels"]
        if name != "ref":
            check_routes(label, row["ao"], mode, k, z, batch)
        for fn, tol in LIMITS.items():
            x, y = values(work / "00_ref" / fn), values(case / fn)
            assert len(x) == len(y)
            row[fn] = max(abs(a-b) for a, b in zip(x, y))
            assert row[fn] <= tol, (label, fn, row[fn])
        print(label, row["z"], row["residuals"], row.get("ao"), flush=True)
        results.append(row)
        (work / "summary.json").write_text(json.dumps(results, indent=2))
    for key in ("k_panel_mode", "z_panel_mode"):
        opts[key] = "invalid"
        result = run(args.candidate.resolve(), work, key, data, expected=2)
        assert ("casscf_opt." + key + " must be") in result[2]
        opts[key] = "auto"
    print("SOLVE_OK")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable assertions")
    main()
