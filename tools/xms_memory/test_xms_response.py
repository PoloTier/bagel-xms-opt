#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Check both SS-SR imaginary-shift gradients and the full NAC by differences.

Run with a SMITH-enabled BAGEL executable and a new working directory.
The nonplanar H4 has a correlated closed orbital (airj) and five virtual
orbitals (semicanonical response). Dropping either term fails the NAC test.
"""
import argparse
from pathlib import Path
import re

from test_compat import diff, exported
from test_efn import run


XYZ = ((0., 0., 0.), (1.55, .05, .10), (.33, 2.65, .15), (2.40, 3.20, -.12))
STEP = 3.e-4  # bohr


def molecule(index=0, delta=0.):
    coords = [list(xyz) for xyz in XYZ]
    coords[index // 3][index % 3] += delta
    return dict(title="molecule", basis="6-31g", df_basis="svp-jkfit", angstrom=False,
                geometry=[dict(atom="H", xyz=xyz) for xyz in coords])


def check(exe, work):
    work.mkdir(parents=True)
    cas = dict(title="casscf", nstate=2, nact=2, nclosed=1, nspin=0, thresh=1.e-10,
               thresh_micro=1.e-10, thresh_fci=1.e-12, maxiter=300)
    smith = dict(method="caspt2", ms=True, xms=True, sssr=True, frozen=False, shift=.2,
                 shift_imag=True, orthogonal_basis=True, thresh=1.e-11, maxiter=500)
    method = dict(cas, title="caspt2", smith=smith, zthresh=1.e-11)
    nac = dict(title="nacme", target=0, target2=1, nacmtype="full", maxziter=300)
    grads = [dict(title="force", target=i, maxziter=300) for i in range(2)] + [nac]

    def evaluate(name, *jobs):
        path, out, _, _, _ = run(exe, work, name, dict(bagel=jobs))
        text = out
        if (path / "finite.log").exists():
            text += (path / "finite.log").read_text()
        if re.search("did not converge|failed to converge|convergence not reached", text, re.I):
            raise RuntimeError(f"Unconverged reference or response in {path}")
        return path, out

    forces = dict(title="forces", grads=grads, method=[method], export=True)
    center, _ = evaluate("analytic", molecule(), forces)
    # Displace the wavefunctions to test the full coupling, including the
    # change of the reference basis. Only one sign is free for this vector.
    _, out = evaluate("overlap", molecule(), dict(nac, method=[method], numerical=True, dx=STEP))
    block = out.split("NACME calculated with finite difference", 1)[1]
    numerical = [float(x) for x in re.findall(r"^\s*[xyz]\s+(\S+)", block, re.M)]
    coupling = exported(center / "NACME_0_1.out", atoms=len(XYZ))
    result = diff(coupling, numerical, 3.e-7, allow_phase=True)
    print("Full NAC max error (1/bohr)", result["max_abs"])

    gradients = [[], []]
    for index in range(3 * len(XYZ)):
        energies = []
        for sign in (1, -1):
            _, out = evaluate(f"energy-{index}-{sign:+d}", molecule(index, sign * STEP),
                              cas, dict(smith, title="smith"))
            roots = re.findall(r"\* MS-CASPT2 energy\s*:\s*state\s+(\d+)\s+(\S+)", out)
            if [i for i, _ in roots] != ["0", "1"]:
                raise ValueError(f"Expected two MS-CASPT2 energies, got {roots}")
            energies.append([float(x) for _, x in roots])
        for i in range(2):
            gradients[i].append((energies[0][i] - energies[1][i]) / (2 * STEP))
    for i in range(2):
        gradient = exported(center / f"FORCE_{i}.out", atoms=len(XYZ))
        result = diff(gradient, gradients[i], 1.e-6)
        print(f"S{i} gradient max error (Eh/bohr)", result["max_abs"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bagel", type=Path)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    check(args.bagel.resolve(), args.work.resolve())
