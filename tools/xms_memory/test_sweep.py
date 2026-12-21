"""Dimension-only regressions for the XMS memory planner (Python 3.6+, Linux).

Run with the stand-alone plan executable as the first argument. Each planner
process gets at most 128 MiB of address space, even for multi-TiB cases.
"""

import argparse
from collections import Counter, namedtuple
import json
from math import factorial
from pathlib import Path
import resource
import subprocess


MIB = 1 << 20
GIB = 1 << 30
LP64_MAX = (1 << 31) - 1
BASIS = Path(__file__).resolve().parents[2] / "src" / "basis"
Dims = namedtuple("Dims", "n m q closed frozen a e states targets threads native_csf")


def restrict_child():
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    limit = 128 * MIB
    if soft != resource.RLIM_INFINITY:
        limit = min(limit, soft)
    resource.setrlimit(resource.RLIMIT_AS, (limit, hard))


def count_tpe(basis):
    data = json.loads((BASIS / (basis + ".json")).read_text())
    functions = shells = 0
    for symbol, atoms in (("C", 26), ("H", 20)):
        # Atom::construct_shells groups by angular momentum before split_shells(40).
        widths = Counter()
        for entry in data[symbol]:
            ell = "spdfghi".index(entry["angular"])
            widths[ell] += (2 * ell + 1) * len(entry["cont"])
        assert max(widths.values()) < 40, (basis, symbol, widths)
        functions += atoms * sum(widths.values())
        shells += atoms * len(widths)
    return functions, shells


def choose(n, k):
    if not 0 <= k <= n:
        return 0
    return factorial(n) // (factorial(k) * factorial(n - k))


def sizes(d, ci_size=0, shells=(0, 0)):
    """Independent integer oracle for logical sizes, including counterfactuals."""
    n, m, q, a, i, ns = d.n, d.m, d.q, d.a, d.e // 2, d.states
    c, o = d.closed - d.frozen, d.closed + a
    v = m - o
    h = (c + a) * (v + a)
    det = choose(a, i) ** 2
    csf = det - choose(a, i - 1) * choose(a, i + 1)
    rows = ci_size or (csf if d.native_csf else det)
    z = m * m + ns * rows
    p = a * a
    chunk = rows * (ns * (p + 1) + 2 * p + 2 * ns + 1) + p * (p + 1) // 2
    s, t = shells
    triples = s * (s + 1) // 2 * t
    table = 24 * triples + 16 * (t * (t + 1) // 2 + s * s)
    return dict(c=c, o=o, v=v, h=h, csf_rows=csf, det_rows=det, rows=rows,
                shell_table=table, ao_packed=8 * q * n * (n + 1) // 2,
                shell_pairs=16 * (s * (s + 1) // 2 + t * (t + 1) // 2),
                z_length=z, ci_min_doubles=chunk, ci_min=8 * chunk, z_min_basis=32 * z,
                ao_df=8 * q * n * n, qrs=8 * q * n * n, qri=8 * q * n * o, qq=8 * q * q,
                aibj=8 * (c * v)**2, v2=8 * h**2, v2_other=8 * (h**2 - (c * v)**2),
                B=8 * q * h, rdm_expanded=8 * (ns**2 + ns) * a**6,
                rdm_packed=8 * (ns * (ns + 1) // 2 + ns) * choose(p + 2, 3),
                cdf=8 * ns * rows * (1 + 2 * p), rdm4_diag=8 * ns * a**8,
                dshift123=8 * ns * (p + p**2 + p**3))


def check_plan(d, budget, resident, plan, ci_size, shells):
    assert plan["allowance"] == budget and plan["model_tiles"] == (not resident)
    assert plan["dims"]["ci_size"] == ci_size
    assert (plan["dims"]["ao_shells"], plan["dims"]["aux_shells"]) == shells
    for key, value in d._asdict().items():
        assert plan["dims"][key] == value, (key, value, plan["dims"])
    expected = sizes(d, ci_size, shells)
    for key, value in expected.items():
        assert plan["sizes"][key] == value, (key, value, plan["sizes"][key])

    names = {"ao", "mo", "rdm", "pt2"}
    if d.targets:
        names.update(("lambda", "density_y", "ci", "z", "gradint"))
    stages = {s["name"]: s for s in plan["stages"]}
    assert set(stages) == names and len(plan["stages"]) == len(names)
    assert plan["feasible"] == all(s["feasible"] for s in stages.values())
    peak = max(s["live_bytes"] for s in stages.values())
    assert peak == plan["peak_bytes"] <= budget
    if peak:
        assert stages[plan["peak_stage"]]["live_bytes"] == peak
    for s in stages.values():
        assert s["reason"] and s["minimum_bytes"] > 0 and s["candidates"] > 0, s
        if not s["feasible"]:
            assert s["mode"] == "refused" and s["live_bytes"] == 0, s
            assert s["minimum_bytes"] > budget or "LP64" in s["reason"], s
            continue
        assert s["mode"] == "resident" or (not resident and s["mode"] == "projected"), s
        assert s["minimum_bytes"] <= s["live_bytes"] <= budget, s
        objects = s["objects"]
        assert sum(objects.values()) == s["live_bytes"], s
        assert s["teams"] > 0 and s["inner"] > 0 and s["teams"] * s["inner"] <= d.threads, s
        assert 1 <= s["rhs"] <= max(1, d.targets), s
        assert 1 <= s["tile"] <= s["extent"], s
        assert s["tail"] == (s["extent"] - 1) % s["tile"] + 1, s
        if s["name"] in ("lambda", "ci", "density_y", "z", "gradint"):
            assert s["passes"] == (d.targets + s["rhs"] - 1) // s["rhs"], s
        if s["name"] == "mo" and resident:
            for key in ("ao_df", "v2", "B"):
                assert objects[key] == expected[key], s
        elif s["name"] == "rdm" and d.native_csf:
            assert objects["cdf"] == 8 * d.states * s["tile"] * (1 + 2 * d.a**2), s
        elif s["name"] == "lambda":
            assert s["waves"] == (d.states + s["teams"] - 1) // s["teams"], s
            assert s["rhs"] <= 4, s
        elif s["name"] == "z":
            assert s["columns"] >= s["rhs"], s
            assert objects["V_Z"] == 8 * expected["z_length"] * (2 * s["columns"] + s["rhs"] + 1), s
        elif s["name"] == "gradint" and resident:
            assert objects["shell_pairs"] == expected["shell_pairs"], s
            assert "shell_table" not in objects, s
            assert objects["qrs"] == s["rhs"] * expected["qrs"], s
    return stages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--jsonl", type=argparse.FileType("w"), help="save all valid plans")
    args = parser.parse_args()
    executable = str(args.executable.resolve())
    counts = Counter()

    def run(d, budget, resident=False, invalid=False, ci_size=0, shells=(0, 0)):
        command = [executable] + list(map(str, (*d, budget, int(resident))))
        if ci_size or any(shells):
            command.append(str(ci_size))
        if any(shells):
            command.extend(map(str, shells))
        result = subprocess.run(command, preexec_fn=restrict_child, timeout=30,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if invalid:
            assert result.returncode == 2 and result.stderr, (command, result)
            counts["invalid"] += 1
            return
        assert result.returncode == 0, (command, result.stderr)
        plan = json.loads(result.stdout)
        try:
            stages = check_plan(d, budget, resident, plan, ci_size, shells)
        except (AssertionError, KeyError) as exc:
            raise AssertionError(" ".join(command)) from exc
        counts["feasible" if plan["feasible"] else "refused"] += 1
        if args.jsonl:
            print(json.dumps(plan, separators=(",", ":")), file=args.jsonl)
        return stages

    def sweep(d, shells=(0, 0)):
        successes = set()
        for gib in (16, 32, 64, 128, 256):
            stages = run(d, gib * GIB, shells=shells)
            current = {k for k, s in stages.items() if s["feasible"]}
            assert successes <= current, (d, gib, successes - current)
            successes = current
            counts["sweep"] += 1

    # Full C26H20 size sweep. Compute the counts directly from the shipped contractions.
    for basis in ("cc-pvdz", "aug-cc-pvdz", "cc-pvtz", "aug-cc-pvtz"):
        ao, s = count_tpe(basis)
        aux, t = count_tpe(basis + "-jkfit")
        if basis == "aug-cc-pvdz":
            assert (2 * ao, 2 * aux, 2 * s, 2 * t) == (1556, 5752, 236, 328)
        for copies in range(1, 5):
            n = copies * ao
            for a in (2, 6, 10, 12, 14):
                sweep(Dims(n, n, copies * aux, 88 * copies - a // 2, 26 * copies,
                           a, a, 2, 2, 16, 1), (copies * s, copies * t))
    for e, a in ((8, 8), (10, 10), (12, 10), (12, 12), (14, 14), (16, 16)):
        sweep(Dims(101, 101, 293, 30 - e // 2, 6, a, e, 8, 36, 16, 1))
        sweep(Dims(1556, 1556, 5752, 176 - e // 2, 52, a, e, 8, 36, 16, 1), (236, 328))

    # The release cannot allocate even one dense AO block under this limit.
    large = Dims(1556, 1556, 5752, 175, 52, 2, 2, 2, 2, 16, 1)
    blocked = run(large, 64 * GIB, resident=True, shells=(236, 328))
    assert not blocked["ao"]["feasible"] and blocked["ao"]["minimum_bytes"] >= sizes(large)["ao_df"]
    dense = run(large, 1 << 44, resident=True, shells=(236, 328))
    assert "packed_whitened_df" not in dense["ao"]["objects"]
    assert dense["ao"]["objects"]["ao_task_capacity"] == 96 * 236**2 * 328
    assert dense["gradint"]["feasible"]
    z = run(large._replace(a=14, e=14, closed=169, states=8, targets=36), 384 * MIB)["z"]
    assert not z["feasible"]

    # Replan after MO rank reduction, exercise primes and the last partial tile.
    prime = Dims(541, 491, 1193, 23, 7, 6, 6, 3, 5, 7, 0)
    uneven = run(prime, GIB)
    assert any(s["feasible"] and s["tail"] < s["tile"] for s in uneven.values())
    assert uneven == run(prime, GIB)
    run(prime._replace(m=prime.n), GIB)
    run(prime._replace(targets=0), GIB)
    single = run(Dims(3, 3, 3, 0, 0, 2, 2, 2, 1, 1, 1), GIB)
    assert all(s["feasible"] for s in single.values())

    # Each stage must accept its own exact minimum and refuse a one-byte shortfall.
    small = Dims(47, 43, 89, 9, 3, 6, 6, 3, 5, 7, 0)
    for resident in (True, False):
        refused = run(small, 0, resident)
        assert all(not s["feasible"] for s in refused.values())
        for name, s in refused.items():
            for delta in (-1, 0, 1):
                stage = run(small, s["minimum_bytes"] + delta, resident)[name]
                assert stage["feasible"] == (delta >= 0), (name, s, delta, stage)

    # Issue #3. The multi-RHS plan must preserve single-target state waves.
    nitro = Dims(162, 162, 406, 9, 4, 11, 14, 5, 1, 6, 1)
    base = run(nitro, 24 * GIB)["lambda"]
    assert base["feasible"] and base["waves"] == 1
    for k in (2, 4):
        batch = run(nitro._replace(targets=k), 24 * GIB)["lambda"]
        assert batch["feasible"] and batch["waves"] == 1 and batch["inner"] >= base["inner"]
        assert batch["wave_rejections"] > 0
    for k in (1, 2, 5, 8, 17, 36, 37):
        run(small._replace(states=8, targets=k), GIB)

    # Replan using a loaded table's row count. Move z_length across INT_MAX
    # by one row without constructing any vector or table.
    edge = Dims(46340, 46340, 257, 4, 1, 12, 12, 1, 1, 2, 1)
    rows = LP64_MAX - edge.m**2
    assert 0 < rows < sizes(edge)["csf_rows"]
    for count in (rows - 1, rows):
        assert run(edge, 1 << 50, resident=True, ci_size=count)["z"]["feasible"]
    refused = run(edge, 1 << 50, resident=True, ci_size=rows + 1)["z"]
    assert not refused["feasible"] and "LP64" in refused["reason"]
    tiled = run(edge, 1 << 50, ci_size=rows + 1)["z"]
    assert tiled["feasible"] and tiled["tile"] <= LP64_MAX

    for change in (dict(n=-1), dict(m=48), dict(frozen=10), dict(e=5),
                   dict(e=14), dict(q=1 << 31), dict(threads=0), dict(native_csf=2)):
        run(small._replace(**change), GIB, invalid=True)
    for budget in (-1, 1 << 64, "32GiB"):
        run(small, budget, invalid=True)
    print("XMS memory planner checks passed", dict(counts))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable assertions")
    main()
