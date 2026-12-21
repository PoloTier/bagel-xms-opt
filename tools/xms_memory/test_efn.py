"""Run cold, isolated reference/candidate E/F/N pairs and check M0 traces."""
import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples/xms_opt/01_single_point_efn_det.json"
LIMITS = {"ENERGY.out": 1e-9, "FORCE_1.out": 5e-8, "NACME_0_1.out": 1.4e-7}


def run(binary, work, label, data, expected=0):
    path = work / label
    path.mkdir()
    inp = path / "input.json"
    if data is None:
        inp.write_bytes(EXAMPLE.read_bytes())
    else:
        inp.write_text(json.dumps(data, indent=2) + "\n")
    start = time.monotonic()
    with (path / "stdout.txt").open("w") as out, (path / "stderr.txt").open("w") as err:
        result = subprocess.run(["/usr/bin/time", "-f", "RSS_KiB %M", str(binary), inp.name],
                                cwd=str(path), stdout=out, stderr=err, timeout=300)
    elapsed = time.monotonic() - start
    stdout = (path / "stdout.txt").read_text()
    stderr = (path / "stderr.txt").read_text()
    print(label, "return", result.returncode, "seconds", round(elapsed, 3), flush=True)
    assert result.returncode == expected, (path, result.returncode, expected)
    assert ("EXCEPTION RAISED" in stdout) == (expected == 1), path
    trace = [json.loads(line[len("XMS_MEMORY "):]) for line in stderr.splitlines()
             if line.startswith("XMS_MEMORY ")]
    if trace:
        (path / "trace.jsonl").write_text("".join(json.dumps(e, separators=(",", ":")) + "\n" for e in trace))
    stats = dict(seconds=elapsed, maxrss_kib=int(re.search(r"RSS_KiB (\d+)", stderr)[1]),
                 input_sha256=hashlib.sha256(inp.read_bytes()).hexdigest())
    return path, stdout, stderr, trace, stats


def values(file):
    rows = file.read_text().strip().splitlines()
    if file.name == "ENERGY.out":
        fields = [float(x) for x in rows]
        assert len(fields) == 3
    else:
        assert len(rows) == 13 and rows[0].split() == ["0", "1", "2"]
        fields = []
        for idx, line in enumerate(rows[1:]):
            cols = line.split()
            assert len(cols) == 4 and int(cols[0]) == idx
            fields.extend(map(float, cols[1:]))
    assert all(map(math.isfinite, fields))
    return fields


def verify_efn(result, reference, traced, native=False):
    path, out, err, trace, stats = result
    assert "METHOD: FORCES" in out and "Second-order optimization converged" in out, path
    assert "CASPT2 energy evaluation" in out and "failed to converge" not in out.lower()
    assert "did not converge" not in out.lower()
    assert "CASPT2 lambda equation" in out or "lambda_batch" in out
    stats["lambda_fallback"] = "lambda_batch fell back to sequential" in out
    # These examples keep convergence_throw=true. The last printed row for
    # each state also reports its final iteration and rounded residual.
    solves = []
    for section in out.split("CASPT2 state-parallel:")[1:]:
        marker = re.search(r"- CASPT2 (energy evaluation|lambda equation)", section)
        if not marker:
            continue
        rows = [line.split() for line in section[:marker.start()].splitlines()]
        final = [row for row in rows if len(row) == 12 and row[0].isdigit()]
        if final:
            assert len(final) == 3 and all(float(row[-2]) == 0 for row in final), final
            solves.append([int(row[0]) for row in final])
    if stats["lambda_fallback"] and "CASPT2 state-parallel:" in out:
        assert len(solves) == 3, solves
    if solves:
        stats["final_iteration_indices"] = solves
    prefix = "Z_NATIVE_RESIDUAL" if native else "Z_TRUE_RESIDUAL"
    z = re.findall(prefix + r" threshold=(\S+) orbital_rms=(\S+) scaled_ci_rms=(\S+)", out)
    if native:
        assert len(re.findall(r"Z_NATIVE_RESIDUAL .* converged=1", out)) == 2
    stats["z_true"] = [float(o) + float(ci) for _, o, ci in z]
    stats["z_iterations"] = list(map(int, re.findall(
        ("Z_NATIVE_RESIDUAL" if native else "Z_STOP") + r" .*?iterations=(\d+)", out)))
    assert len(z) == 2 and all(0 <= r <= float(row[0]) <= 1e-8 for r, row in zip(stats["z_true"], z))
    stats["max_abs_error"] = {}
    for name, limit in LIMITS.items():
        observed, expected = values(path / name), values(reference / name)
        delta = max(abs(x - y) for x, y in zip(observed, expected))
        stats["max_abs_error"][name] = delta
        assert delta <= limit, (path, name, delta)
    assert bool(trace) == traced
    if not traced:
        return stats
    assert trace[0]["kind"] == "budget" and trace[0]["requests"] == [[1, 1], [0, 1]]
    assert trace[-1]["kind"] == "summary" and trace[-1]["complete"]
    assert trace[-1]["rma_live"] == trace[-1]["pending"] == trace[-1]["reserved"] == 0
    # The small kernel counters are separate from the process snapshots.
    assert all(e["reservation_peak"] <= trace[0]["per_rank_allowance"] for e in trace
               if e["kind"] not in ("fock_factor", "lambda_batch"))
    plans = {e["stage"]: e["plan"] for e in trace if e["kind"] == "plan"}
    reference_stage = "csf_table" if native else "mo_reference"
    assert {"before_ao", reference_stage, "targets", "z_restart"} <= set(plans), plans.keys()
    assert all(p["feasible"] and not p["model_tiles"] for p in plans.values())
    dims = plans[reference_stage]["dims"]
    assert dims["ci_size"] == (175 if native else 400)
    assert [dims[k] for k in ("n", "q", "frozen", "e", "targets")] == [114, 558, 6, 6, 2]
    assert [(e["index"], e["i"], e["j"]) for e in trace if e["kind"] == "target"] == [(0, 1, 1), (1, 0, 1)]
    events = [(e["stage"], e["object"], e["action"]) for e in trace if e["kind"] == "object"]
    order = [("ao", "ao_df", "allocated"), ("casscf", "ao_packed", "allocated"),
             ("casscf", "ao_packed", "released"), ("mo", "v2", "allocated"), ("mo", "B", "allocated"),
             ("mo", "B", "last_read"), ("pt2", "T", "solved"), ("density", "D2", "handoff"),
             ("Y", "D2", "drop_batch_aliases"), ("Z", "response", "solved"),
             ("effective", "qrs", "allocated"), ("GradInt", "qrs", "last_read"), ("ao", "ao_df", "released")]
    positions = [events.index(x) for x in order]
    assert positions == sorted(positions), events
    assert events.count(("GradInt", "qrs", "last_read")) == 2
    sizes = plans[reference_stage]["sizes"]
    for e in trace:
        if e.get("object") in ("ao_df", "ao_packed", "qri", "qrs", "qq", "B", "v2") and e["action"] != "released":
            assert e["bytes"] == sizes[e["object"]], e
    calls = [e for e in trace if e["kind"] == "derivatives"]
    expected = dims["ao_shells"] * (dims["ao_shells"] + 1) // 2 * dims["aux_shells"]
    assert sum(x["targets"] for x in calls) == 2
    assert all(x["evaluated"] == x["triples"] == expected for x in calls)
    assert trace[-1]["evaluations"] == len(calls) * expected
    stats.update(peak_stage=plans["targets"]["peak_stage"], planned_bytes=plans["targets"]["peak_bytes"],
                 peak_reserved=trace[-1]["reservation_peak"], evaluations=trace[-1]["evaluations"],
                 cgroup_peak=trace[-1]["cgroup_peak"], allowance=trace[0]["per_rank_allowance"])
    return stats


def tpe_preflight(binary, work, data):
    inp = deepcopy(data)
    mol, forces = inp["bagel"]
    atoms = Path(__file__).with_name("tpe1.xyz").read_text().splitlines()[2:]
    geometry = []
    for shift in (-3, 3):
        for line in atoms:
            atom, x, y, z = line.split()
            geometry.append(dict(atom=atom, xyz=[float(x), round(float(y) + shift, 8), float(z)]))
    assert len(geometry) == 92 and mol["angstrom"]
    mol.update(geometry=geometry, basis="aug-cc-pvdz", df_basis="aug-cc-pvdz-jkfit")
    forces["method"][0].update(nact=2, nstate=2, nclosed=175)
    inp["xms_memory"] = dict(memory_mib=65536, dry_run=True)
    path, out, _, trace, stats = run(binary, work, "tpe2", inp)
    assert trace[-1]["complete"] and trace[-1]["dry_run"]
    assert not any(e["kind"] == "object" for e in trace) and "3-index ints" not in out
    assert not any((path / name).exists() for name in LIMITS)
    p = trace[1]["plan"]
    assert not p["feasible"] and p["reason"].startswith("ao:")
    assert [p["dims"][k] for k in ("n", "m", "q", "closed", "frozen", "a", "e", "states", "targets")] == [
        1556, 1556, 5752, 175, 52, 2, 2, 2, 2]
    assert p["sizes"]["ao_df"] == 111410994176 and p["sizes"]["v2"] == 238395125000
    stats.update(allowance=p["allowance"], reason=p["reason"])
    return stats


def energy_input(data):
    mol, jobs = deepcopy(data)["bagel"]
    method = jobs["method"][0]
    smith = method.pop("smith")
    smith.update(title="smith", smith_opt=method.pop("smith_opt"))
    method.update(title="casscf")
    return dict(bagel=[mol, dict(title="hf"), method, smith])


def preflight(binary, work, data):
    dry = deepcopy(data)
    dry["xms_memory"] = {"memory_mib": 16384, "dry_run": True}
    jobs = dry["bagel"][1]["grads"]
    jobs.extend([dict(jobs[1], target=1, target2=0), jobs[0]])
    path, out, _, trace, _ = run(binary, work, "dry", dry)
    assert trace[0]["requests"] == [[1, 1], [0, 1], [1, 0], [1, 1]]
    assert trace[-1]["dry_run"] and trace[-1]["complete"]
    assert [e["plan"]["model_tiles"] for e in trace if e["kind"] == "plan"] == [False, True]
    assert not any(e["kind"] == "object" for e in trace) and "3-index ints" not in out
    assert not any((path / name).exists() for name in LIMITS)
    explicit = deepcopy(dry)
    method = explicit["bagel"][1]["method"][0]
    method["smith"].update(davidson_subspace=14, smith_opt=dict(direct_rdm4=False))
    method["casscf_opt"]["df_pair_tile"] = 512
    _, _, _, records, _ = run(binary, work, "explicit", explicit)
    p = records[1]["plan"]
    assert p["dims"]["explicit_rdm4"] == 1 and p["dims"]["davidson_subspace"] == 14
    assert p["dims"]["df_pair_tile"] == 512
    assert next(s for s in p["stages"] if s["name"] == "rdm")["objects"]["rdm4"] == 3 * 8 * 6**8
    for label, config in (("zero", {"memory_mib": 0}), ("tiny", {"memory_mib": 1}),
                          ("negative", {"memory_mib": -1}), ("invalid", {"memory_mb": 100}),
                          ("nested", {"memory_mib": 16384}),
                          ("precedence", {"memory_mib": 16384})):
        inp = deepcopy(data)
        inp["xms_memory"] = config
        if label == "precedence":
            inp["bagel"][1]["method"][0]["smith_opt"]["memory_residency_mb"] = 1
        if label == "nested":
            inp["bagel"][1]["method"][0]["smith"]["smith_opt"] = dict(memory_residency_mb=1)
        path, out, err, trace, _ = run(binary, work, label, inp, expected=2)
        assert "XMS memory preflight" in err and "3-index ints" not in out
        assert not any(e["kind"] == "object" for e in trace)
        assert not any((path / name).exists() for name in LIMITS)
        if label in ("zero", "tiny", "precedence", "nested"):
            assert not trace[1]["plan"]["feasible"] and trace[0]["per_rank_allowance"] == 0
            assert "ao:" in err and "minimum_bytes=" in err and "allowance=0" in err


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--csf-table", type=Path, help="optional CAS(6,6) BGCSF01 table")
    args = parser.parse_args()
    assert args.repeats > 0
    base, candidate = args.release.resolve(), args.candidate.resolve()
    work = args.work.resolve()
    work.mkdir(parents=True)
    data = json.loads(EXAMPLE.read_text())
    preflight(candidate, work, data)
    stats = {"tpe2-dry": tpe_preflight(candidate, work, data)}
    energy = energy_input(data)
    energy["xms_memory"] = {}
    _, out, _, trace, stats["energy"] = run(candidate, work, "energy", energy)
    assert "CASPT2 energy evaluation" in out and trace[-1]["complete"]
    assert trace[0]["requests"] == [] and trace[0]["user_limit"] is None
    assert [s["name"] for s in trace[1]["plan"]["stages"]] == ["ao", "mo", "rdm", "pt2"]
    for i in range(args.repeats):
        ref = run(base, work, "release-{}".format(i), None)
        stats[ref[0].name] = verify_efn(ref, ref[0], False)
        for label, budget in (("default", None), ("high", 16384), ("low", 4096)):
            inp = dict(data, xms_memory={"memory_mib": budget}) if budget else None
            result = run(candidate, work, "{}-{}".format(label, i), inp)
            stats[result[0].name] = verify_efn(result, ref[0], budget is not None)
    explicit = deepcopy(data)
    explicit["bagel"][1]["method"][0]["smith_opt"]["direct_rdm4"] = False
    ref = run(base, work, "rdm4-release", explicit)
    stats["rdm4-release"] = verify_efn(ref, ref[0], False)
    explicit["xms_memory"] = dict(memory_mib=4096)
    result = run(candidate, work, "rdm4", explicit)
    stats["rdm4"] = verify_efn(result, ref[0], True)
    assert any(e.get("object") == "rdm4" and e["bytes"] == 3 * 8 * 6**8 for e in result[3])
    if args.csf_table:
        data["bagel"][1]["method"][0].update(ci_basis="csf", csf_table=str(args.csf_table.resolve()))
        ref = run(base, work, "native-release", data)
        stats["native-release"] = verify_efn(ref, ref[0], False, True)
        data["xms_memory"] = {"memory_mib": 4096}
        result = run(candidate, work, "native", data)
        stats["native"] = verify_efn(result, ref[0], True, True)
    (work / "summary.json").write_text(json.dumps(stats, indent=2, sort_keys=True) + "\n")
    print("XMS preflight, lifetime and release parity checks passed")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable assertions")
    main()
