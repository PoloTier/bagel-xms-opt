#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Check the XMS CI source against derivatives of independently optimized S1 energies."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

from test_replay import EXAMPLES, ROOT, contraction_ranks, events, execute, nonnegative, require

ANGSTROM_PER_BOHR = 0.52917721067


def check(exe, work):
    """Probe components with stable internal ranks in the nitro-strict fixture."""
    work.mkdir(parents=True)
    config = json.loads((EXAMPLES / "nitro-strict.json").read_text())
    molecule, _, guess, task = config["bagel"]
    method, = task["method"]
    target = task["grads"][0]["target"]
    require(molecule["angstrom"] and target == 1, "expected S1 and Angstrom coordinates")
    table = method["csf_table"]
    subprocess.run([sys.executable, str(ROOT / "tools/csf_table/generate_bgcsf.py"),
                    "--nelec", str(guess["nelec"]), "--norb", str(guess["nact"]),
                    "--out", str(work / table)], check=True)

    center_ranks = {}

    def evaluate(name, data, job, seed=None):
        path = work / name
        path.mkdir()
        inp = path / "input.json"
        inp.write_text(json.dumps(data, indent=2))
        shutil.copyfile(work / table, path / table)
        if seed is None:
            log, _ = execute(exe, path, "seed", [], inp)
            require("Second-order optimization converged" in log, f"unconverged orbitals at {name}")
        else:
            for file in ("orbitals.bin", "reference.out"):
                shutil.copyfile(seed / file, path / file)
        log, trace = execute(exe, path, job, ["--verify"], inp)
        ranks = contraction_ranks(trace, method["nstate"], method["nact"])
        if name == "center":
            center_ranks.update(ranks)
        changed = {k: (center_ranks[k], v) for k, v in ranks.items() if center_ranks[k] != v}
        require(not changed, f"SS-SR rank change at {name} relative to center {changed}")
        energies = [float(x) for x in (path / "PT2_ENERGY.out").read_text().split()]
        require(len(energies) == method["nstate"] and all(map(math.isfinite, energies)), "bad energies")
        if job == "energy":
            return energies[target]
        z, = events(log, "Z_TRUE_RESIDUAL")
        require(z["native"] == "1" and nonnegative(z, "orbital_rms") +
                nonnegative(z, "scaled_ci_rms") < method["zthresh"], f"failed Z residual at {name}")
        rows = (path / "FORCE_1.out").read_text().splitlines()[1:]
        gradient = []
        for i, row in enumerate(rows):
            idx, x, y, z = row.split()
            require(int(idx) == i, "unexpected atom order")
            gradient.extend(map(float, (x, y, z)))
        require(len(gradient) == 3 * len(molecule["geometry"]) and
                all(map(math.isfinite, gradient)), "bad gradient")
        return gradient

    gradient = evaluate("center", config, "force")
    sequential = deepcopy(config)
    sequential["bagel"][3]["method"][0]["casscf_opt"]["z_batch"] = "off"
    other = evaluate("sequential", sequential, "force", work / "center")
    diff = max(abs(x - y) for x, y in zip(gradient, other))
    require(diff < 1.e-8, f"sequential and block Z disagree by {diff} Eh/bohr")
    result = {"max_sequential_difference": diff, "components": []}
    # No rank pinning. Each sign starts from the input geometry and a new RHF/CASSCF.
    for atom, steps in ((1, (0.0006, 0.0003)), (5, (0.0003,))):
        label = molecule["geometry"][atom]["atom"] + str(atom + 1) + "-z"
        g = gradient[3 * atom + 2]
        for h in steps:
            energies = []
            for sign in (-1, 1):
                displaced = deepcopy(config)
                displaced["bagel"][0]["geometry"][atom]["xyz"][2] += sign * h * ANGSTROM_PER_BOHR
                energies.append(evaluate(f"{label}_{sign*h:+.6f}", displaced, "energy"))
            fd = (energies[1] - energies[0]) / (2 * h)
            row = dict(component=label, h_bohr=h, g=g, fd=fd, g_minus_fd=g-fd)
            require(abs(g-fd) < 5.e-7, f"failed independent XMS energy derivative {row}")
            result["components"].append(row)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("exe", type=Path)
    cli.add_argument("work", type=Path)
    args = cli.parse_args()
    print(json.dumps(check(args.exe.resolve(), args.work.resolve()), indent=2))
