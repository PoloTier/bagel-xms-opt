"""Exercise the production CASPT2 gradient schedules against a release binary."""

import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import re

from test_efn import EXAMPLE, LIMITS, run, values

ZTHRESH = 1.e-11


def printed_gradients(stdout):
    # A repeated target overwrites the preceding export. Read each printed
    # result independently, including both copies, to verify request order.
    blocks = stdout.split("* Nuclear energy gradient")[1:]
    rows = [re.findall(r"^\s+[xyz]\s+(-?\d+\.\d+)\s*$", b, re.M)[:36] for b in blocks]
    assert all(len(r) == 36 for r in rows)
    return [list(map(float, r)) for r in rows]


def compare(actual, expected, limit):
    assert len(actual) == len(expected) and all(map(math.isfinite, actual + expected))
    error = max(abs(x - y) for x, y in zip(actual, expected))
    assert error <= limit, (error, limit)
    return error


def verify(result, ref, requests, groups, tile, storage, policy):
    path, out, err, trace, stats = result
    assert "failed to converge" not in out.lower() and "did not converge" not in out.lower()
    residuals = re.findall(r"Z_TRUE_RESIDUAL threshold=(\S+) orbital_rms=(\S+) scaled_ci_rms=(\S+)", out)
    assert len(residuals) == len(requests), (path, residuals)
    assert all(0 <= float(o) + float(ci) <= float(t) <= ZTHRESH for t, o, ci in residuals)
    baseline = re.findall(r"Z_TRUE_RESIDUAL threshold=(\S+) orbital_rms=(\S+) scaled_ci_rms=(\S+)", ref[1])
    assert len(baseline) == len(requests), ref[0]
    assert all(0 <= float(o) + float(ci) <= float(t) <= ZTHRESH for t, o, ci in baseline)
    stats.update(zthresh=ZTHRESH, z_verify_residual=True, reference=ref[4],
                 reference_z_true=[float(o) + float(ci) for t, o, ci in baseline])
    stats["z_true"] = [float(o) + float(ci) for t, o, ci in residuals]
    assert trace[-1]["complete"] and trace[-1]["pending"] == trace[-1]["reserved"] == 0
    assert [(e["i"], e["j"]) for e in trace if e["kind"] == "target"] == requests
    records = [json.loads(s.split(" ", 1)[1]) for s in err.splitlines() if s.startswith("XMS_GRADINT ")]
    passes = [p for p in records if p["kind"] == "pass"]
    assert [p["targets"] for p in passes] == groups, (path, records)
    assert records[-1]["kind"] == "summary" and records[-1]["passes"] == len(groups)
    dims = next(e["plan"]["dims"] for e in trace if e["kind"] == "plan")
    total = dims["ao_shells"] * (dims["ao_shells"] + 1) // 2 * dims["aux_shells"]
    assert trace[-1]["evaluations"] == total * len(groups)
    for i, p in enumerate(passes):
        assert p["triples"] == p["evaluated"] == total and p["skipped"] == 0 and p["tuple_audit"]
        assert p["first_target"] == sum(groups[:i]) and p["target_tile"] == min(groups[i], tile)
        assert p["storage"] == storage and p["shell_schedule"] == policy
        assert (p["regenerated_bytes"] > 0) == (storage == "streamed")
        assert p["density_bytes"] <= 1024**2 and p["aux_shell_exceeds_cap"]
        assert p["schedule"] == ("resident" if storage == "resident" else
                                 "integral_outer" if len(groups) == 1 else "response_group_outer")
    events = [(e["stage"], e["object"], e["action"]) for e in trace if e["kind"] == "object"]
    assert events.count(("effective", "qq", "allocated")) == len(requests)
    tensor = "qrs" if storage == "resident" else "qri"
    if storage == "streamed":
        assert not any(obj == "qrs" for _, obj, _ in events)
        assert events.count(("effective", "qri", "handoff")) == len(requests)
    assert events.count(("GradInt", tensor, "last_read")) == len(requests)
    stats["passes"] = passes
    actual, expected = printed_gradients(out), printed_gradients(ref[1])
    assert len(actual) == len(expected) == len(requests), path
    errors = {"ENERGY.out": compare(values(path / "ENERGY.out"), values(ref[0] / "ENERGY.out"), LIMITS["ENERGY.out"])}
    for k, (a, b) in enumerate(requests):
        name = f"FORCE_{a}.out" if a == b else f"NACME_{a}_{b}.out"
        limit = LIMITS["FORCE_1.out" if a == b else "NACME_0_1.out"]
        errors[name] = compare(values(path / name), values(ref[0] / name), limit)
        errors[f"request_{k}"] = compare(actual[k], expected[k], limit)
    stats["max_abs_error"] = errors
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--quick", action="store_true", help="only run the two-target comparison")
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True)
    base, binary = args.release.resolve(), args.candidate.resolve()
    data = json.loads(EXAMPLE.read_text())
    # Splitting response groups can change a block Z solve to separate
    # scalar solves. Use the same tighter true-residual criterion on both
    # binaries to isolate the change of density representation and schedule.
    method = data["bagel"][1]["method"][0]
    method["zthresh"] = ZTHRESH
    method["casscf_opt"]["z_verify_residual"] = True
    force, nac = data["bagel"][1]["grads"]
    stats = {}

    def test(label, jobs, variants, single=False):
        inp = deepcopy(data)
        block = inp["bagel"][1]
        if single:
            block.pop("grads")
            block.update(jobs[0])
        else:
            block["grads"] = jobs
        requests = [(j["target"], j.get("target2", j["target"])) for j in jobs]
        ref = run(base, work, label + "-release", inp)
        inp["xms_memory"] = {"memory_mib": 16384}
        for name, storage, tile, groups, policy in variants:
            variant = label + "-" + name
            opt = dict(effective_density_storage=storage, df_tile_memory_mib=1, target_tile=tile,
                       aux_tile=1, shell_schedule=policy, shell_chunk=7, audit_triples=True)
            if len(groups) > 1:
                opt["response_group"] = max(groups)
            if storage == "auto":
                opt["memory_mib"] = 128
            block["method"][0]["grad_opt"] = opt
            result = run(binary, work, variant, inp)
            stats[variant] = verify(result, ref, requests, groups, tile,
                                    "streamed" if storage == "auto" else storage, policy)
            (work / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")

    variants = [("resident", "resident", 2, [2], "dynamic"),
                ("tile1", "streamed", 1, [2], "dynamic"),
                ("weighted", "streamed", 2, [2], "weighted"),
                ("replay", "streamed", 1, [1, 1], "dynamic"),
                ("auto", "auto", 1, [2], "dynamic")]
    test("pair", [force, nac], variants)
    if not args.quick:
        test("reordered", [nac, force, dict(nac, target=1, target2=0), force, nac],
             [("tile2", "streamed", 2, [5], "weighted"),
              ("group3", "streamed", 2, [3, 2], "dynamic")])
        single = [("tile1", "streamed", 1, [1], "dynamic")]
        test("force", [force], single, single=True)
        test("nacme", [nac], single, single=True)
        test("unweighted", [dict(nac, nacmtype="noweight")], single)
    for label, options in (("unsafe", dict(effective_density_storage="resident", memory_mib=1)),
                           ("zero", dict(target_tile=0)), ("unknown", dict(bad_option=1))):
        bad = deepcopy(data)
        bad["xms_memory"] = {"memory_mib": 16384}
        bad["bagel"][1]["method"][0]["grad_opt"] = options
        path, _, err, trace, _ = run(binary, work, label, bad, expected=2)
        assert "XMS memory preflight" in err and "XMS_GRADINT " not in err
        assert not any(e.get("object") in ("qrs", "qri") for e in trace)
        assert not any((path / name).exists() for name in LIMITS)
    print("CASPT2 gradient streaming, traversal, and release parity checks passed")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable assertions")
    main()
