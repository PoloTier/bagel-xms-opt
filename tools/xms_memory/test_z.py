"""Cold Fulvene Z-CASSCF restart, tiling and refusal checks on one rank."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import re

from test_efn import EXAMPLE, LIMITS, run, values


def residuals(output, prefix):
    z = re.findall(prefix + r" threshold=(\S+) orbital_rms=(\S+) scaled_ci_rms=(\S+)", output)
    assert len(z) == 2, z
    errors = [float(o) + float(c) for _, o, c in z]
    assert all(0 <= e <= float(t) <= 1e-11 for e, (t, _, _) in zip(errors, z)), z
    return errors


def records(out):
    for line in out.splitlines():
        if line.startswith("Z_MEMORY "):
            fields = dict(field.split("=") for field in line.split()[1:])
            yield fields.pop("stage"), {k: int(v) for k, v in fields.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--csf-table", type=Path)
    args = parser.parse_args()
    binary = args.candidate.resolve()
    work = args.work.resolve()
    work.mkdir(parents=True)
    data = json.loads(EXAMPLE.read_text())
    # Different Krylov histories stop in different residual directions. Solve
    # both to the same tighter tolerance so response noise is below the
    # published force and NACME error budgets, including the inverse gap.
    method = data["bagel"][1]["method"][0]
    method["zthresh"] = 1e-11
    method["casscf_opt"].update(z_verify_residual=True, z_batch="on")
    summary = {}
    for native in ([False, True] if args.csf_table else [False]):
        prefix = "native" if native else "det"
        base = deepcopy(data)
        if native:
            base["bagel"][1]["method"][0].update(ci_basis="csf", csf_table=str(args.csf_table.resolve()))
        ref_label = prefix + "-reference"
        reference, ref_out, _, _, ref_stats = run(binary, work, ref_label, base)
        ref_stats["residuals"] = residuals(ref_out, "Z_NATIVE_RESIDUAL" if native else "Z_TRUE_RESIDUAL")
        summary[ref_label] = ref_stats
        for width, columns in ((1, 16), (2, 24)):
            label = prefix + "-width-" + str(width)
            inp = deepcopy(base)
            opt = inp["bagel"][1]["method"][0]["casscf_opt"]
            opt.update(z_target_tile=width, z_block_max_columns=columns, z_memory_mib=128)
            if width == 2:
                inp["xms_memory"] = dict(memory_mib=4096)
            path, out, _, trace, stats = run(binary, work, label, inp)
            groups = [r for stage, r in records(out) if stage == "block"]
            cycles = [r for stage, r in records(out) if stage == "block_restart"]
            assert [s["rhs"] for s in groups] == [width] * (2 // width), groups
            assert len(cycles) > len(groups), (label, cycles)
            for r in cycles:
                assert 1 <= r["rhs"] <= width and r["rhs"] <= r["columns"] <= columns
                assert r["columns"] % r["rhs"] == 0
                assert r["v_columns"] == r["columns"] + r["rhs"] + 1
                assert r["capacity_bytes"] == r["basis_bytes"] == 8*r["length"]*(r["columns"]+r["v_columns"])
                assert r["live_bytes"] == r["fixed_bytes"] + r["qr_bytes"] + r["basis_bytes"]
                assert r["live_bytes"] <= r["allowance"] <= 128 * 2**20
            stats["residuals"] = residuals(out, "Z_TRUE_RESIDUAL")
            stats["iterations"] = list(map(int, re.findall(
                ("Z_NATIVE_RESIDUAL" if native else "Z_STOP") + r" .*?iterations=(\d+)", out)))
            assert len(stats["iterations"]) == 2
            stats["cycles"] = cycles
            stats["errors"] = {}
            for name, limit in LIMITS.items():
                a, b = values(path / name), values(reference / name)
                error = max(abs(x-y) for x, y in zip(a, b))
                assert error <= limit, (label, name, error)
                stats["errors"][name] = error
            if width == 2:
                assert trace[-1]["complete"] and trace[-1]["reserved"] == trace[-1]["pending"] == 0
                bases = [e["bytes"] for e in trace if e.get("action") == "resized" and e.get("object") in ("V", "Z")]
                assert len(bases) == 2 * len(cycles)
                assert [sum(bases[i:i+2]) for i in range(0, len(bases), 2)] == [r["basis_bytes"] for r in cycles]
            summary[label] = stats

    # An exhausted iteration limit is a numerical failure, independent of
    # admission. It must fail the job without publishing either derivative.
    limited = deepcopy(data)
    for request in limited["bagel"][1]["grads"]:
        request["maxziter"] = 1
    limited["bagel"][1]["method"][0]["casscf_opt"].update(z_memory_mib=128)
    path, out, err, _, stats = run(binary, work, "iteration-limit", limited, expected=1)
    assert "Z-CASSCF" in out and "EXCEPTION RAISED" in out and "XMS memory preflight" not in err
    assert not any((path / name).exists() for name in ("FORCE_1.out", "NACME_0_1.out"))
    summary["iteration-limit"] = dict(stats, exit_status=1)

    for label, caps in (("tiny", dict(z_memory_mib=1)), ("invalid", dict(z_target_tile=0)),
                        ("sequential", dict(z_batch="off", z_memory_mib=1))):
        inp = deepcopy(data)
        inp["bagel"][1]["method"][0]["casscf_opt"].update(caps)
        path, out, err, trace, _ = run(binary, work, label, inp, expected=2)
        assert "XMS memory preflight" in err and "Z_MEMORY stage=block_restart" not in out
        if label == "invalid":
            assert "z_target_tile" in err
        else:
            assert "Z-CASSCF" in err and "minimum_bytes=" in err and "allowance=1048576" in err
        assert not any((path / name).exists() for name in ("FORCE_1.out", "NACME_0_1.out"))
    (work / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print("Z-CASSCF restart, target tiling, E/F/N and refusal checks passed")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable assertions")
    main()
