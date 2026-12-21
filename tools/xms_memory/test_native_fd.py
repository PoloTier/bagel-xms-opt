"""Verify native singlet SA4-CAS(6,4) LiF gradients using two central differences.

On a compute node, generate the small active-space table once with
python3 tools/csf_table/generate_bgcsf.py --norb 4 --nelec 6 --out cas6-4.bgcsf
Then run
python3 tools/xms_memory/test_native_fd.py RELEASE CANDIDATE NEW_WORK --csf-table cas6-4.bgcsf
"""

import argparse
import json
from pathlib import Path
import re
import struct

from test_compat import LIMITS, ROOT, diff, exported, run, sha256, telemetry


ANALYTIC = ROOT / "test/lif_svp_xmscaspt2_grad.json"
NUMERICAL = ROOT / "test/lif_svp_xmscaspt2_finite.json"
SHIFTS = (("real", 0.2, False), ("imag", 0.2, True), ("unshifted", 0., False))
STEPS = (0.001, 0.0005)


def table_info(table):
    # Neutral LiF has 12 electrons. Three closed orbitals leave six electrons
    # in four spatial orbitals, 16 determinants and ten singlet CSFs.
    header = struct.Struct("<8s6Q")
    with table.open("rb") as f:
        raw = f.read(header.size)
    if len(raw) != header.size or header.unpack(raw)[:6] != (b"BGCSF01\n", 4, 3, 3, 16, 10):
        raise ValueError("LiF requires the singlet BGCSF01 table generated with --norb 4 --nelec 6")
    return dict(path=str(table), sha256=sha256(table), norb=4, nelec=6, ndet=16, ncsf=10)


def inputs(table, shift, imaginary):
    grad = json.loads(ANALYTIC.read_text())
    finite = json.loads(NUMERICAL.read_text())
    assert grad["bagel"][0] == finite["bagel"][0]
    force, displaced = grad["bagel"][1], finite["bagel"][1]
    assert force["target"] == displaced["target"] == 0
    force["export"] = True
    method = force["method"][0]
    casscf, smith = displaced["method"]
    native = dict(ci_basis="csf", csf_table=str(table))
    # Match test_compat.finite_difference, including the same explicit SMITH
    # threshold in the analytical and numerical drivers.
    for block in (method, casscf):
        assert [block[k] for k in ("nstate", "nclosed", "nact")] == [4, 3, 4]
        block.update(native, thresh=1.e-10, maxiter=300,
                     casscf_opt=dict(enabled=True, z_verify_residual=True))
    method["zthresh"] = 1.e-10
    # CASPT2Grad forwards its native settings to the nested SMITH instance.
    # The numerical force driver creates a separate SMITH for each geometry.
    smith.update(native)
    for block in (method["smith"], smith):
        block.update(shift=shift, shift_imag=imaginary, thresh=1.e-8, maxiter=1000)
    return grad, finite


def check_convergence(out, path):
    assert not any(word in out.lower() for word in
                   ("failed to converge", "did not converge", "convergence not reached", "exception raised")), path
    audits = telemetry(out, "NATIVE_CSF_FCI_DONE")
    for row in audits:
        assert row["roots"] == "4" and 0 <= float(row["true_max_rms"]) <= float(row["threshold"]), row
    return len(audits)


def analytical(binary, work, name, data, stream):
    if stream:
        data["bagel"][1]["method"][0]["grad_opt"] = dict(
            effective_density_storage="streamed", target_tile=1, audit_triples=True)
    path, out, err, _, stats = run(binary, work, name, data)
    stats["fci_audits"] = check_convergence(out, path)
    z = telemetry(out, "Z_NATIVE_RESIDUAL")
    assert len(z) == 1 and z[0]["converged"] == "1", (path, z)
    norm = float(z[0]["orbital_rms"]) + float(z[0]["scaled_ci_rms"])
    assert 0 <= norm <= float(z[0]["threshold"]) <= 1.e-10, (path, z)
    if stream:
        rows = [json.loads(s.split(" ", 1)[1]) for s in err.splitlines() if s.startswith("XMS_GRADINT ")]
        passes = [p for p in rows if p["kind"] == "pass"]
        assert len(passes) == 1 and passes[0]["storage"] == "streamed", (path, rows)
        assert passes[0]["tuple_audit"] and passes[0]["evaluated"] == passes[0]["triples"] > 0, passes
        stats["gradint"] = passes[0]
    vector = exported(path / "FORCE_0.out", atoms=2)
    translation = [a+b for a, b in zip(vector[:3], vector[3:])]
    assert max(map(abs, translation)) < 1.e-7, translation
    return dict(gradient=vector, translation=translation, energy=exported(path / "ENERGY.out", roots=4),
                z_native=z[0], z_true_norm=norm, stats=stats)


def numerical(binary, work, name, data, step):
    data["bagel"][1]["dx"] = step
    path, out, _, _, stats = run(binary, work, name, data)
    assert out.count("Finite difference evaluation (") == 6, path
    log = (path / "finite.log").read_text()
    stats["fci_audits"] = check_convergence(out + "\n" + log, path)
    assert stats["fci_audits"] > 0, ("no native CSF FCI audit", path)
    after = out.split("Calculated with finite difference", 1)[1]
    vector = list(map(float, re.findall(r"^\s+[xyz]\s+(-?\d+\.\d+)\s*$", after, re.M)))
    assert len(vector) == 6, (path, vector)
    return dict(gradient=vector, step_bohr=step, stats=stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("release", "candidate", "work"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--csf-table", type=Path, required=True, help="BGCSF01 singlet CAS(6,4) table")
    args = parser.parse_args()
    table = args.csf_table.resolve()
    bins = {"release": args.release.resolve(), "candidate": args.candidate.resolve()}
    report = dict(csf_table=table_info(table), binaries={k: sha256(v) for k, v in bins.items()},
                  analytic_sha256=sha256(ANALYTIC), finite_sha256=sha256(NUMERICAL),
                  finite_tolerance=1.e-5, cases={}, complete=False)
    work = args.work.resolve()
    work.mkdir(parents=True)

    def save():
        (work / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    save()
    for label, shift, imaginary in SHIFTS:
        case = report["cases"][label] = {}
        for mode, binary in bins.items():
            grad, finite = inputs(table, shift, imaginary)
            prefix = f"{mode}-{label}"
            result = case[mode] = analytical(binary, work, prefix + "-analytic", grad, mode == "candidate")
            result["finite"] = {}
            save()
            for dx in STEPS:
                fd = numerical(binary, work, prefix + f"-finite-{dx}", finite, dx)
                result["finite"][str(dx)] = fd
                save()
                fd["check"] = diff(result["gradient"], fd["gradient"], report["finite_tolerance"])
                save()
        old, new = case["release"], case["candidate"]
        case["energy_parity"] = diff(new["energy"], old["energy"], LIMITS["ENERGY.out"])
        case["gradient_parity"] = diff(new["gradient"], old["gradient"], LIMITS["FORCE_1.out"])
        case["release_finite_vs_streamed"] = {
            key: diff(new["gradient"], fd["gradient"], report["finite_tolerance"])
            for key, fd in old["finite"].items()}
        print(label, "max gradient difference", case["gradient_parity"]["max_abs"],
              "release finite vs streamed", [v["max_abs"] for v in case["release_finite_vs_streamed"].values()],
              flush=True)
        save()
    report["complete"] = True
    save()
    print("Native CSF LiF release parity and finite differences passed")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable assertions")
    main()
