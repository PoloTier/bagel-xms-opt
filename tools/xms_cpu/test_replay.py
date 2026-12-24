#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare all roots, AO cache routes and signed S1 gradients on a fixed reference."""
import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples/xms_cpu"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def events(text, key):
    return [dict(item.split("=", 1) for item in line.split()[1:] if "=" in item)
            for line in text.splitlines() if line.startswith(key + " ")]


def nonnegative(record, key):
    value = float(record[key])
    require(math.isfinite(value) and value >= 0., f"invalid {key} in {record}")
    return value


def contraction_ranks(trace, nstate, nact):
    """Read the reported retained dimensions for all SS-SR overlap sectors."""
    sizes = {"x": nact, "h": nact, "xx": nact**2, "hh": nact**2,
             "xh": 2*nact**2, "xxh": nact**3, "xhh": nact**3}
    ranks = {}
    for item in events(trace, "XR_VERIFY_RANK"):
        state, sector = int(item["state"]), item["sector"]
        dim, rank = int(item["dim"]), int(item["rank"])
        require(0 <= state < nstate and sizes.get(sector) == dim and
                (state, sector) not in ranks and 0 <= rank <= dim, f"invalid rank record {item}")
        minimum = nonnegative(item, "min_retained")
        require((rank > 0) == (minimum > 0.), f"invalid minimum retained eigenvalue {item}")
        ranks[state, sector] = rank
    require(len(ranks) == len(sizes)*nstate, "missing SS-SR overlap ranks")
    return ranks


def check_z(log, trace, threshold, maxiter):
    """Check one cold, profiled XMS target, including every restart and original-action audit."""
    native, = events(log, "Z_NATIVE_RESIDUAL")
    final, = events(log, "Z_TRUE_RESIDUAL")
    source, = events(log, "Z_NATIVE_SOURCE")
    require(source["target"] == "0", "unexpected Z source target")
    first_ref = nonnegative(source, "first_reference_rms")
    projections = events(log, "Z_NATIVE_PROJECTION")
    cycles = events(log, "Z_NATIVE_CYCLE")
    audits = events(trace, "XR_Z_AUDIT")
    require(math.isfinite(threshold) and threshold > 0., "invalid input Z threshold")
    require(native["converged"] == "1" and final["native"] == "1" and final["target"] == "0",
            "missing native Z convergence")
    require(0 < len(cycles) == len(audits) == int(native["audits"])
            and len(projections) == len(cycles) + 1, "incomplete Z projection or audit history")
    steps = 0
    for i, p in enumerate(projections):
        require(p["target"] == "0" and int(p["cycle"]) == i and float(p["threshold"]) == threshold,
                f"incorrect Z projection target, cycle or threshold at {i}")
        ref = nonnegative(p, "reference_rms")
        tangent = nonnegative(p, "tangent_ci")
        original = nonnegative(p, "original")
        joint = nonnegative(p, "joint")
        budget = threshold - ref if ref < threshold else threshold
        require(nonnegative(p, "inner_budget") == budget, f"incorrect inner Z budget at {i}")
        require(joint >= original and joint >= tangent and (joint < threshold) == (i == len(cycles)),
                f"incorrect Z stopping decision at {i}")
        if i == 0:
            # At this point the residual is the frozen source. The reference
            # component should be at roundoff relative to the CI tangent.
            initial_ref = ref
            require(initial_ref <= 1.e-12 * tangent, "CI source is not orthogonal to the roots")
            continue

        cycle, audit = cycles[i-1], audits[i-1]
        count = int(cycle["inner_steps"])
        steps += count
        require(count > 0 and int(cycle["cycle"]) == int(audit["cycle"]) == i
                and cycle["target"] == "0" and int(audit["step"]) == steps
                and float(cycle["start_rms"]) == float(projections[i-1]["joint"]),
                f"inconsistent Z restart at {i}")
        orbital = nonnegative(cycle, "true_orbital")
        ci = nonnegative(cycle, "true_ci")
        require(original == orbital + ci and joint == max(original, orbital + tangent),
                f"inconsistent original or projected Z residual at {i}")
        # XR_Z_AUDIT has only 15 significant digits. Decide acceptance with the
        # full-precision values above, never with the inner Krylov estimate.
        require(audit["accepted"] == str(int(joint < threshold))
                and all(math.isclose(nonnegative(audit, key), value, rel_tol=1.e-14)
                        for key, value in (("true_orb", orbital), ("true_ci", ci), ("threshold", threshold))),
                f"uncached Z audit mismatch at {i}")

    require(steps == int(native["iterations"]) and steps + len(audits) <= maxiter,
            "invalid Z action count")
    for record in (native, final):
        require(float(record["threshold"]) == threshold and float(record["orbital_rms"]) == orbital
                and float(record["scaled_ci_rms"]) == ci and orbital + ci < threshold,
                "unconverged or inconsistent original Z residual")
    return {"z": original, "z_joint": joint, "z_projected": orbital + tangent,
            "z_source_first": first_ref, "z_source_final": initial_ref,
            "z_reference_rms": ref, "z_iterations": steps, "z_audits": len(audits)}


def execute(exe, path, job, flags, inp):
    with (path / "stdout").open("w") as out, (path / "stderr").open("w") as err:
        subprocess.run([str(exe), *flags, job, str(EXAMPLES / inp)], cwd=path,
                       stdout=out, stderr=err, check=True)
    log = (path / "stdout").read_text()
    require("XR_CROSS_DONE " + job in log, str(path))
    return log, (path / "stderr").read_text()


def check(exe, work, molecule="fulvene", strict=True):
    work.mkdir(parents=True)
    name = molecule + ("-strict" if strict else "") + ".json"
    config = json.loads((EXAMPLES / name).read_text())
    blocks = config["bagel"]
    method, = blocks[-1]["method"]
    nstate, table = method["nstate"], method["csf_table"]
    natom = len(blocks[0]["geometry"])
    seed = work / "seed"
    seed.mkdir()
    subprocess.run([sys.executable, str(ROOT / "tools/csf_table/generate_bgcsf.py"),
                    "--nelec", str(blocks[2]["nelec"]), "--norb", str(blocks[2]["nact"]),
                    "--out", str(seed / table)], check=True)
    execute(exe, seed, "seed", [], molecule + ".json")
    config["xms_memory"].pop("q_cache")
    uncached = work.resolve() / "uncached.json"
    uncached.write_text(json.dumps(config, indent=2))
    result = {}
    for job in ("energy", "force"):
        for mode, flags in (("reference", ["--reference"]), ("fixed", []), ("verify", ["--verify"]),
                            ("uncached", [])):
            path = work / (job + "-" + mode)
            path.mkdir()
            for f in (table, "reference.out", "orbitals.bin"):
                shutil.copyfile(seed / f, path / f)
            log, trace = execute(exe, path, job, flags, uncached if mode == "uncached" else name)
            metric, = events(trace, "XMS_REFERENCE_METRIC")
            require(0 < int(metric["rank"]) <= int(metric["q"])
                    and nonnegative(metric, "max_drop") <= float(metric["threshold"])
                    < nonnegative(metric, "min_keep"), "invalid auxiliary metric cut")
            caches = [json.loads(line.split(" ", 1)[1]) for line in trace.splitlines()
                      if line.startswith('XMS_MEMORY {"kind":"q_cache",')]
            if mode == "uncached":
                require(not caches, "unexpected Q cache")
            else:
                require(len(caches) == 1 and caches[0]["focks"] > 0, "reference Q cache not exercised")
            ci, = events(log, "NATIVE_CSF_FCI_DONE")
            require(float(ci["true_max_rms"]) <= float(ci["threshold"]), "unconverged CI")
            energies = [float(v) for v in (path / "PT2_ENERGY.out").read_text().split()]
            require(len(energies) == nstate and all(map(math.isfinite, energies)), "energy shape")
            grad = []
            row = result[path.name] = {"aux_rank": int(metric["rank"])}
            cas = [float(v) for v in (path / "CASSCF.out").read_text().split()]
            require(len(cas) == nstate and all(map(math.isfinite, cas)), "CI roots")
            if job == "force":
                row.update(check_z(log, trace, method["zthresh"], blocks[-1]["grads"][0]["maxziter"]))
                stationary, = events(trace, "XR_Z_STATIONARY")
                row["stationary_max"] = nonnegative(stationary, "max_change")
                reference, = events(log, "XR_REFERENCE")
                # Each component of the orbital defect is bounded by its Frobenius norm.
                require(2 * row["stationary_max"] <= int(reference["ao"]) * row["z"],
                        "stationary correction exceeds the audited defect")
                lines = (path / "FORCE_1.out").read_text().splitlines()[1:]
                for atom, line in enumerate(lines):
                    idx, x, y, z = line.split()
                    require(int(idx) == atom, "unexpected atom order")
                    grad.extend(map(float, (x, y, z)))
                require(len(grad) == 3 * natom and all(map(math.isfinite, grad)), "gradient shape")
                if mode != "reference":
                    raw = events(trace, "XR_Z_RAW")
                    first, = (r for r in raw if "first_max_abs" in r)
                    hits, = (r for r in raw if "hits" in r)
                    require(hits["audit"] == "original" and int(hits["hits"]) == row["z_iterations"]
                            and nonnegative(first, "first_max_abs") <= 1.e-10 * max(1., nonnegative(first, "scale")),
                            "failed Z cache comparison or unexpected cached action count")
                    require(any(g["pass"] == "3" and int(g["transpose"]) > 0
                                for g in events(trace, "XR_GRAM")), "no reverse RI reads")
            if mode == "reference":
                base_e, base_g = energies, grad
                continue
            if mode == "fixed":
                fixed_cas, fixed_e, fixed_g, fixed_metric = cas, energies, grad, metric
            if mode == "uncached":
                require(metric == fixed_metric, "auxiliary spectrum changed with Q storage")
                row["cache_dCI"] = max(abs(x-y) for x, y in zip(cas, fixed_cas))
                row["cache_dE"] = max(abs(x-y) for x, y in zip(energies, fixed_e))
                row["cache_dG"] = max((abs(x-y) for x, y in zip(grad, fixed_g)), default=0.)
                require(max(row["cache_dCI"], row["cache_dE"]) < 1.e-9
                        and row["cache_dG"] < 1.e-8, str(row))
            row["max_dE"] = max(abs(x-y) for x, y in zip(energies, base_e))
            row["max_dG"] = max((abs(x-y) for x, y in zip(grad, base_g)), default=0.)
            require(row["max_dE"] < 1.e-9 and row["max_dG"] < 1.e-8, str(row))
            if mode == "verify":
                ranks = contraction_ranks(trace, nstate, method["nact"])
                if job == "energy":
                    energy_ranks = ranks
                else:
                    require(ranks == energy_ranks, "energy and force used different SS-SR ranks")
                audits = events(trace, "XR_VERIFY_S")
                require(len(audits) == nstate * (2 if grad else 1), "incomplete operator checks")
                for audit in audits:
                    require(audit["original"] == "1" and float(audit["error"]) <= float(audit["threshold"]),
                            "full action residual " + str(audit))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("exe", type=Path)
    cli.add_argument("work", type=Path)
    cli.add_argument("--case", choices=["fulvene", "nitro"], default="fulvene")
    args = cli.parse_args()
    data = check(args.exe.resolve(), args.work.resolve(), args.case)
    print(json.dumps(data, indent=2))
