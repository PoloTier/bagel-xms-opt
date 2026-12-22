"""Full Fulvene EFN comparisons including Q cache lifetime and storage limits."""
import argparse
from pathlib import Path
import json
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from test_efn import EXAMPLE, LIMITS, run, values
from test_z import residuals


def request(raw, mode, scratch, tile=16, k_mode="auto"):
    data = json.loads(EXAMPLE.read_text())
    method = data["bagel"][1]["method"][0]
    method.update(thresh=1e-10, thresh_micro=1e-7, zthresh=1e-11)
    method["casscf_opt"].update(profile=True, z_profile=False, z_batch="on", z_target_tile=2,
                                z_verify_residual=True, k_panel_mode=k_mode)
    cfg = data["xms_memory"] = dict(memory_mib=65536, ao_storage=raw)
    if mode is not None:
        cfg["q_cache"] = mode
    if raw != "resident":
        cfg["ao_tile"] = tile
    files = int(raw == "file") + int(mode == "file")
    if files:
        cfg.update(scratch_dir=str(scratch), scratch_mib=28*files)
    return data


def measure(binary, work, scratch, label, raw, mode, tile=16, k_mode="auto"):
    case, out, err, trace, row = run(binary, work, label, request(raw, mode, scratch, tile, k_mode))
    assert not list(scratch.iterdir())
    assert "Second-order optimization converged" in out and "failed to converge" not in out.lower()
    assert trace[-1]["complete"] and trace[-1]["reserved"] == trace[-1]["pending"] == 0
    assert trace[-1]["rma_live"] == 0
    mo = next(t for t in trace if t["stage"] == "mo_reference")
    assert mo["pending"] == 0
    row.update(name=label, raw=raw, cache=mode, k_mode=k_mode, tile=tile, mo_reserved=mo["reserved"])
    row["residuals"] = residuals(out, "Z_TRUE_RESIDUAL")
    row["reference"] = float(re.search(r"- Reference calculation +([\d.]+)", out)[1])
    row["z"] = sum(map(float, re.findall(r"- Z-CASSCF solution +([\d.]+)", out)))
    prof = next(line for line in out.splitlines() if "CASOPT_PROF" in line)
    for key in ("macros", "micros", "fci_xform", "fock_q", "denom", "micro", "hc", "K", "J", "JK1", "total"):
        match = re.search(r"\b"+key+r"=([\d.]+)", prof)
        if not match and key == "JK1" and label == "00_ref":
            row[key] = 0.0  # Frozen pre-fusion binary.
        else:
            assert match, (label, key, prof)
            row[key] = float(match[1])
    row["micro_jk"] = row["hc"] + row["K"] + row["J"] + row["JK1"]
    for name, tol in LIMITS.items():
        baseline = values(work / "00_ref" / name)
        current = values(case / name)
        assert len(baseline) == len(current)
        row[name] = max(abs(a-b) for a, b in zip(current, baseline))
        assert row[name] <= tol, (label, name, row[name])
    records = [t for t in trace if t["kind"] == "q_cache"]
    if mode in ("memory", "file"):
        assert len(records) == 1
        stats = records[0]
        assert stats["storage"] == mode and stats["focks"] >= stats["saved_halves"] > 0
        assert not stats["folded"]  # Fulvene uses one triangular DSYMM.
        assert stats["sources"] > 0
        assert stats["saved_halves"] == stats["active_halves"] == row["macros"] + 1
        assert stats["projections"] == (row["micros"] if k_mode == "auto" else 0)
        assert (stats["read_bytes"] > 0) == (mode == "file")
        plan = next(t for t in trace if t["kind"] == "q_cache_plan")
        assert plan["fits_allowance"] and plan["core_half_bytes"] == 8*558*114*18
        assert plan["active_half_bytes"] == 8*558*114*6
        assert plan["width"] == stats["width"]
        assert plan["joint_pair_bytes"] == (2*8*558*24**2 if k_mode == "auto" else 0)
        assert plan["estimate_bytes"] >= plan["core_half_bytes"] + plan["active_half_bytes"] + plan["joint_pair_bytes"]
        assert plan["tensor_bytes"] == 8*558*114*115//2
        assert plan["scratch_bytes"] == plan["tensor_bytes"] * ((mode == "file") + (raw == "file"))
        assert trace.index(stats) < next(i for i,t in enumerate(trace) if t["stage"] == "mo_reference")
        row["cache_stats"] = stats
    else:
        assert not records
    if raw != "resident":
        ao = next(t for t in trace if t["kind"] == "ao_panels")
        assert ao["source"] == raw and (ao["write_bytes"] > 0) == (raw == "file")
        row["ao"] = ao
    print(label, row["reference"], row["micro_jk"], row.get("cache_stats"), flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("release", "candidate", "work"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--rounds", type=int, default=1, help="rotations of the computed AO cases")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    work = args.work.resolve()
    scratch = work / "scratch"
    scratch.mkdir(parents=True)
    candidate = args.candidate.resolve()
    for label, raw, mode, opts, message in [
        ("no_ram", "computed", "memory", {"memory_mib": 0}, "reference Q cache and workspace"),
        ("invalid", "computed", "bad", {}, "q_cache must be"),
        ("dense", "resident", "memory", {}, "q_cache requires"),
        ("probe", "computed", "memory", {"ao_probe": True}, "q_cache requires"),
        ("no_dir", "computed", "file", {"scratch_dir": ""}, "scratch_dir"),
        ("short", "computed", "file", {"scratch_mib": 27}, "combined AO and Q scratch"),
        ("double", "file", "file", {"scratch_mib": 55}, "combined AO and Q scratch"),
    ]:
        d = request(raw, mode, scratch)
        d["xms_memory"].update(opts)
        result = run(candidate, work, label, d, expected=2)
        assert message in result[2] and not list(scratch.iterdir()), label
    d = request("computed", "memory", scratch)
    d["xms_memory"].update(dry_run=True, memory_mib=0)
    dry = run(candidate, work, "dry_too_small", d)[3]
    assert not next(t for t in dry if t["kind"] == "q_cache_plan")["fits_allowance"]
    assert not any(t["kind"] == "q_cache" for t in dry)
    results = [measure(args.release.resolve(), work, scratch, "00_ref", "computed", None)]
    modes = ["off", "memory", "file"]
    tests = [("computed", m, 16, "auto") for r in range(args.rounds) for m in modes[r%3:]+modes[:r%3]]
    tests.extend([("file", m, 13, "auto") for m in modes])
    tests.extend([("computed", "memory", 1, "half"), ("computed", "file", 13, "direct"),
                  ("resident", "off", 16, "auto")])
    reservations = {}
    for idx, (raw, mode, tile, k) in enumerate(tests, 1):
        label = "%02d_%s_%s_%s" % (idx, raw, mode, k)
        results.append(measure(candidate, work, scratch, label, raw, mode, tile, k))
        key = raw, tile
        if mode == "off":
            reservations[key] = results[-1]["mo_reserved"]
        elif key in reservations:
            assert results[-1]["mo_reserved"] == reservations[key], label
        (work / "summary.json").write_text(json.dumps(results, indent=2))
    print("Q_CACHE_OK")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable assertions")
    main()
