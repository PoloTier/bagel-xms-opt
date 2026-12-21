"""Compare LiF, two-frame NAMD, NAMD self-test and native CSF SPEC on one node."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import time

from test_efn import ROOT, LIMITS, run


EXAMPLES = ROOT / "examples/xms_opt"
# Li and F z-components in src/testimpl/test_smith.cc and test_force.cc.
# The latter's legacy NACME comparison takes componentwise absolute values.
LIF = {"grad": (0.0336409542, -0.0336409542), "grad_imag": (0.0340340025, -0.0340340025),
       "nacme": (0.1722559726, 0.0786702782)}


def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def diff(actual, expected, limit, allow_phase=False):
    assert len(actual) == len(expected) > 0 and all(map(math.isfinite, actual + expected))
    # One global phase for an entire NACME vector. Preserve relative signs.
    sign = -1 if allow_phase and sum(a*b for a, b in zip(actual, expected)) < 0 else 1
    errors = [sign*a - b for a, b in zip(actual, expected)]
    maximum = max(map(abs, errors))
    assert maximum <= limit, (actual, expected, maximum, limit)
    return dict(phase=sign, max_abs=maximum, delta=errors, tolerance=limit)


def exported(file, atoms=0, roots=0):
    rows = file.read_text().strip().splitlines()
    if atoms:
        assert len(rows) == atoms + 1 and rows[0].split() == ["0", "1", "2"], file
        vals = []
        for i, line in enumerate(rows[1:]):
            cols = line.split()
            assert len(cols) == 4 and int(cols[0]) == i
            vals.extend(map(float, cols[1:]))
    else:
        vals = list(map(float, rows))
        assert len(vals) == roots, file
    assert all(map(math.isfinite, vals))
    return vals


def telemetry(out, label):
    return [dict(re.findall(r"(\w+)=([^\s]+)", row)) for row in out.splitlines()
            if row.startswith(label + " ")]


def residuals(out, count):
    rows = telemetry(out, "Z_TRUE_RESIDUAL")
    assert len(rows) == count, rows
    for row in rows:
        norm = float(row["orbital_rms"]) + float(row["scaled_ci_rms"])
        assert 0 <= norm <= float(row["threshold"]), row
    return rows


def read_case(label, path, stdout, stderr):
    result = {}
    if label in LIF:
        nacme = label == "nacme"
        result["energy"] = exported(path / "ENERGY.out", roots=4)
        filename = "NACME_3_0.out" if nacme else "FORCE_0.out"
        vec = exported(path / filename, atoms=2)
        result["vector"] = vec
        li, f = LIF[label]
        result["legacy"] = diff(list(map(abs, vec)) if nacme else vec,
                                [0., 0., li, 0., 0., f], 1.e-5)
        if nacme:
            gap = result["energy"][0] - result["energy"][3]
            result.update(gap=gap, numerator=[gap*v for v in vec])
        else:
            result["translation"] = [a + b for a, b in zip(vec[:3], vec[3:])]
            assert max(map(abs, result["translation"])) <= 1.e-5
        # The original LiF files do not enable casscf_opt. Keep that
        # comparison intact and request true residuals in the audited pair.
        result["z_stop"] = telemetry(stdout, "Z_STOP")
        result["z_true"] = residuals(stdout, 1) if telemetry(stdout, "Z_TRUE_RESIDUAL") else []
        result["gradint"] = [json.loads(s.split(" ", 1)[1]) for s in stderr.splitlines()
                             if s.startswith("XMS_GRADINT ")]
    elif label == "05":
        rows = telemetry(stdout, "NAMD_SELF_TEST_PASS")
        assert len(rows) == 1 and rows[0]["cross_ovlp_calls"] == "0", rows
        result["self_test"] = rows[0]
        assert float(rows[0]["err_cayley3"]) < float(rows[0]["err_1step"])
    elif label == "04":
        steps, end = telemetry(stdout, "NAMD_STEP"), telemetry(stdout, "NAMD_SESSION_DONE")
        assert [row["step"] for row in steps] == ["0", "1"] and len(end) == 1 and end[0]["steps"] == "2"
        assert all(row["cross_ovlp_calls"] == row["live_bytes"] == "0" for row in steps + end)
        result.update(steps=steps, session=end[0], z_true=residuals(stdout, 4), frames=[])
        for row in steps:
            prefix = "fulvene_cayley_step" + row["step"] + "_"
            result["frames"].append({name: exported(path / (prefix + name),
                                      atoms=0 if name == "ENERGY.out" else 12, roots=3)
                                      for name in LIMITS})
    elif label == "03":
        result["energy"] = exported(path / "ENERGY.out", roots=8)
        dipoles = re.findall(r"Transition dipole moment between 0 - ([1-4])\s*\(([^)]+)\)\s*a\.u\.", stdout)
        osc = re.findall(r"Oscillator strength for transition between 0 - ([1-4])\s*([-+0-9.eE]+)\s*a\.u\.", stdout)
        assert [t for t, _ in dipoles] == [t for t, _ in osc] == list("1234"), (dipoles, osc)
        result["tdm"] = [float(x) for _, xyz in dipoles for x in xyz.split(",")]
        result["oscillator_strength"] = [float(x) for _, x in osc]
        assert len(result["tdm"]) == 12 and all(map(math.isfinite, result["tdm"] + result["oscillator_strength"]))
        assert "* Nuclear energy gradient" not in stdout and "XMS_GRADINT " not in stderr
    return result


def compare(label, ref, obs):
    checks = {}
    if label in LIF or label == "03":
        checks["energy"] = diff(obs["energy"], ref["energy"], LIMITS["ENERGY.out"])
    if label in LIF:
        nacme = label == "nacme"
        limit = LIMITS["NACME_0_1.out" if nacme else "FORCE_1.out"]
        checks["vector"] = diff(obs["vector"], ref["vector"], limit, allow_phase=nacme)
    elif label == "05":
        for key in ("err_1step", "err_cayley3", "rot4_max_err", "swap_sigma_min"):
            x, y = float(obs["self_test"][key]), float(ref["self_test"][key])
            assert math.isfinite(x) and math.isfinite(y)
            checks[key] = x - y
    elif label == "04":
        for i in range(2):
            assert obs["steps"][i]["predictor"] == ref["steps"][i]["predictor"]
            checks[str(i)] = {name: diff(obs["frames"][i][name], ref["frames"][i][name],
                                         limit, allow_phase=name.startswith("NACME"))
                              for name, limit in LIMITS.items()}
    elif label == "03":
        # SPEC's unchanged public contract has six printed digits for both.
        for key in ("tdm", "oscillator_strength"):
            checks[key] = diff(obs[key], ref[key], 0.)
    return checks


def finite_difference(bins, work):
    """Compare candidate gradients with numerical release energies in all six Cartesian directions."""
    results = {}
    for label, shift, imaginary in (("real", 0.2, False), ("imag", 0.2, True), ("unshifted", 0., False)):
        data = json.loads((ROOT / "test/lif_svp_xmscaspt2_grad.json").read_text())
        forces = data["bagel"][1]
        forces["export"] = True
        method = forces["method"][0]
        options = dict(thresh=1.e-10, maxiter=300, casscf_opt=dict(enabled=True, z_verify_residual=True))
        # Keep the in-tree LiF SMITH threshold for both binaries. The
        # redundant-basis lambda iteration stalls at an imposed 1e-10.
        smith = dict(shift=shift, shift_imag=imaginary, thresh=1.e-8, maxiter=1000)
        method.update(options, zthresh=1.e-10,
                      grad_opt=dict(effective_density_storage="streamed", audit_triples=True))
        method["smith"].update(smith)
        path, out, err, _, stats = run(bins["candidate"], work, f"analytic-{label}", data)
        analytic = exported(path / "FORCE_0.out", atoms=2)
        assert '"storage":"streamed"' in err and "did not converge" not in out.lower(), path
        translation = [a + b for a, b in zip(analytic[:3], analytic[3:])]
        assert max(map(abs, translation)) < 1.e-7, translation
        results[label] = dict(analytic=analytic, translation=translation, z_true=residuals(out, 1),
                              energy=exported(path / "ENERGY.out", roots=4), stats=stats)
        numerical = json.loads((ROOT / "test/lif_svp_xmscaspt2_finite.json").read_text())
        block = numerical["bagel"][1]
        block["method"][0].update(options)
        block["method"][1].update(smith)
        for dx in (0.001, 0.0005):
            block["dx"] = dx
            path, out, _, _, stats = run(bins["release"], work, f"finite-{label}-{dx}", numerical)
            assert out.count("Finite difference evaluation (") == 6, path
            finite_log = (path / "finite.log").read_text()
            assert "did not converge" not in finite_log.lower() and "failed to converge" not in finite_log.lower()
            after = out.split("Calculated with finite difference", 1)[1]
            vector = list(map(float, re.findall(r"^\s+[xyz]\s+(-?\d+\.\d+)\s*$", after, re.M)))
            # The in-tree finite-difference regression uses a separate 1e-5 tolerance.
            results[label][str(dx)] = dict(numerical=vector, check=diff(analytic, vector, 1.e-5), stats=stats)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--timeout", type=int, default=1200, help="per process, seconds")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--finite", action="store_true", help="also compare LiF to two release finite-difference steps")
    spec = parser.add_mutually_exclusive_group(required=True)
    spec.add_argument("--csf-table", type=Path, help="BGCSF01 CAS(12,10) table for example 03")
    spec.add_argument("--skip-spec", action="store_true", help="record SPEC as omitted")
    spec.add_argument("--finite-only", action="store_true", help="run only the six LiF finite-difference comparisons")
    args = parser.parse_args()
    assert args.repeats >= 1
    work = args.work.resolve()
    work.mkdir(parents=True)
    bins = {"release": args.release.resolve(), "candidate": args.candidate.resolve()}
    env = dict(os.environ)
    summary = dict(host=platform.node(), platform=platform.platform(), runs=[],
                   environment={k: v for k, v in env.items() if k.startswith(("OMP_", "MKL_"))
                                or k == "SLURM_JOB_ID"},
                   binaries={k: dict(path=str(v), sha256=sha256(v)) for k, v in bins.items()})
    cases = {label: ROOT / "test" / f"lif_svp_xmscaspt2_{label}.json" for label in LIF}
    cases.update({"05": EXAMPLES / "05_namd_self_test.json",
                  "04": EXAMPLES / "04_namd_session_atom_following.json"})
    if args.finite_only:
        cases.clear()
        summary["spec"] = "omitted by --finite-only"
    elif args.skip_spec:
        summary["spec"] = "omitted by --skip-spec"
    else:
        cases["03"] = EXAMPLES / "03_absorption_spectrum_spec.json"
        # The release omitted this file from make install. Both binaries
        # read the same shipped parameters by absolute path.
        jkfit = ROOT / "src/basis/aug-cc-pvdz-jkfit.json"
        summary["spec"] = dict(csf_table=str(args.csf_table.resolve()), sha256=sha256(args.csf_table),
                               df_basis=str(jkfit), df_basis_sha256=sha256(jkfit))

    def save():
        (work / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")

    for label, source in cases.items():
        for repeat in range(args.repeats):
            modes = ["release", "candidate"]
            if label in LIF:
                modes.extend(["release-audited", "streamed"])
            for mode in modes:
                data = json.loads(source.read_text())
                binary = bins["release" if mode.startswith("release") else "candidate"]
                if label in LIF or label == "03":
                    # Export energies in both builds without changing the electronic method.
                    data["bagel"][1]["export"] = True
                if label == "03":
                    data["bagel"][0]["df_basis"] = str(jkfit)
                    data["bagel"][1]["method"][0]["csf_table"] = str(args.csf_table.resolve())
                if mode in ("release-audited", "streamed"):
                    data["bagel"][1]["method"][0]["casscf_opt"] = dict(enabled=True, z_verify_residual=True)
                if mode == "streamed":
                    data["bagel"][1]["method"][0]["grad_opt"] = dict(
                        effective_density_storage="streamed", target_tile=1, audit_triples=True)
                path = work / f"{label}-{mode}-{repeat}"
                path.mkdir()
                inp = path / "input.json"
                inp.write_text(json.dumps(data, indent=2) + "\n")
                record = dict(case=label, repeat=repeat, mode=mode, directory=path.name,
                              source_sha256=sha256(source), input_sha256=sha256(inp), passed=False)
                summary["runs"].append(record)
                save()
                start = time.monotonic()
                with (path / "stdout.txt").open("w") as out, (path / "stderr.txt").open("w") as err:
                    result = subprocess.run(["/usr/bin/time", "-f", "RSS_KiB %M", str(binary), inp.name],
                                            cwd=str(path), stdout=out, stderr=err, env=env, timeout=args.timeout)
                stdout, stderr = [(path / name).read_text() for name in ("stdout.txt", "stderr.txt")]
                record.update(seconds=time.monotonic()-start, returncode=result.returncode,
                              maxrss_kib=int(re.search(r"RSS_KiB (\d+)", stderr)[1]))
                save()
                print(path.name, "seconds", round(record["seconds"], 3), "RSS_KiB", record["maxrss_kib"], flush=True)
                assert result.returncode == 0 and "EXCEPTION RAISED" not in stdout, path
                assert "failed to converge" not in stdout.lower() and "did not converge" not in stdout.lower(), path
                observed = read_case(label, path, stdout, stderr)
                record["observed"] = observed
                save()
                if mode in ("release-audited", "streamed"):
                    assert len(observed["z_true"]) == 1, path
                if mode.startswith("release"):
                    reference = observed
                else:
                    record["checks"] = compare(label, reference, observed)
                    if mode == "streamed":
                        calls = [row for row in observed["gradint"] if row["kind"] == "pass"]
                        assert len(calls) == 1 and calls[0]["storage"] == "streamed" and calls[0]["tuple_audit"]
                        assert calls[0]["evaluated"] == calls[0]["triples"] > 0
                record["passed"] = True
                save()
    if args.finite or args.finite_only:
        summary["finite_difference"] = finite_difference(bins, work)
        save()
        print("LiF six-component finite-difference checks passed")
    if cases:
        print("Compatibility comparisons passed for", ", ".join(cases))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable assertions")
    main()
