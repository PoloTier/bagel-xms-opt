#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Compare three roots and all signed S1 gradient components on one fixed reference."""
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
    blocks = json.loads((EXAMPLES / name).read_text())["bagel"]
    method, = blocks[-1]["method"]
    nstate, table = method["nstate"], method["csf_table"]
    natom = len(blocks[0]["geometry"])
    seed = work / "seed"
    seed.mkdir()
    subprocess.run([sys.executable, str(ROOT / "tools/csf_table/generate_bgcsf.py"),
                    "--nelec", str(blocks[2]["nelec"]), "--norb", str(blocks[2]["nact"]),
                    "--out", str(seed / table)], check=True)
    execute(exe, seed, "seed", [], molecule + ".json")
    result = {}
    for job in ("energy", "force"):
        for mode, flags in (("reference", ["--reference"]), ("fixed", []), ("verify", ["--verify"])):
            path = work / (job + "-" + mode)
            path.mkdir()
            for f in (table, "reference.out", "orbitals.bin"):
                shutil.copyfile(seed / f, path / f)
            log, trace = execute(exe, path, job, flags, name)
            ci, = events(log, "NATIVE_CSF_FCI_DONE")
            require(float(ci["true_max_rms"]) <= float(ci["threshold"]), "unconverged CI")
            energies = [float(v) for v in (path / "PT2_ENERGY.out").read_text().split()]
            require(len(energies) == nstate and all(map(math.isfinite, energies)), "energy shape")
            grad = []
            row = result[path.name] = {}
            if job == "force":
                z, = events(log, "Z_TRUE_RESIDUAL")
                row["z"] = float(z["orbital_rms"]) + float(z["scaled_ci_rms"])
                require(row["z"] <= float(z["threshold"]), "unconverged Z")
                lines = (path / "FORCE_1.out").read_text().splitlines()[1:]
                for atom, line in enumerate(lines):
                    idx, x, y, z = line.split()
                    require(int(idx) == atom, "unexpected atom order")
                    grad.extend(map(float, (x, y, z)))
                require(len(grad) == 3 * natom and all(map(math.isfinite, grad)), "gradient shape")
                if mode != "reference":
                    require("audit=original" in trace and "XR_Z_RAW first_max_abs=" in trace,
                            "missing uncached Z control")
                    require(any(g["pass"] == "3" and int(g["transpose"]) > 0
                                for g in events(trace, "XR_GRAM")), "no reverse RI reads")
            if mode == "reference":
                base_e, base_g = energies, grad
                continue
            row["max_dE"] = max(abs(x-y) for x, y in zip(energies, base_e))
            row["max_dG"] = max((abs(x-y) for x, y in zip(grad, base_g)), default=0.)
            require(row["max_dE"] < 1.e-9 and row["max_dG"] < 1.e-8, str(row))
            if mode == "verify":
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
