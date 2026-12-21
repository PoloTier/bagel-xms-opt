"""Cold release, resident and streamed comparisons for native CSF example 02."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import re
import subprocess
import time

from test_compat import EXAMPLES, ROOT, LIMITS, diff, exported, sha256, telemetry


def run_case(binary, work, mode, data):
    path = work / mode
    path.mkdir()
    inp = path / "input.json"
    inp.write_text(json.dumps(data, indent=2) + "\n")
    start = time.monotonic()
    with (path / "stdout.txt").open("w") as out, (path / "stderr.txt").open("w") as err:
        result = subprocess.run(["/usr/bin/time", "-f", "RSS_KiB %M", str(binary), inp.name],
                                cwd=str(path), stdout=out, stderr=err, timeout=600)
    elapsed = time.monotonic() - start
    stdout = (path / "stdout.txt").read_text()
    stderr = (path / "stderr.txt").read_text()
    rss = int(re.search(r"RSS_KiB (\d+)", stderr)[1])
    print(mode, "seconds", round(elapsed, 3), "RSS_KiB", rss, flush=True)
    assert result.returncode == 0 and "EXCEPTION RAISED" not in stdout, path
    assert "CASPT2 energy evaluation" in stdout
    assert not any(s in stdout.lower() for s in ("failed to converge", "did not converge", "convergence not reached"))
    native = telemetry(stdout, "Z_NATIVE_RESIDUAL")
    true = telemetry(stdout, "Z_TRUE_RESIDUAL")
    assert len(native) == 2 and all(r["converged"] == "1" for r in native), native
    assert not true or len(true) == 2, true
    for row in native + true:
        norm = float(row["orbital_rms"]) + float(row["scaled_ci_rms"])
        assert 0 <= norm <= float(row["threshold"]) <= 1.e-8, row
    arrays = {name: exported(path / name, atoms=0 if name == "ENERGY.out" else 8, roots=8)
              for name in LIMITS}
    stats = dict(seconds=elapsed, maxrss_kib=rss, input_sha256=sha256(inp), z_native=native, z_true=true,
                 lambda_fallback="lambda_batch fell back to sequential" in stdout, values=arrays)
    if mode != "release":
        rows = [json.loads(s.split(" ", 1)[1]) for s in stderr.splitlines() if s.startswith("XMS_GRADINT ")]
        calls = [r for r in rows if r["kind"] == "pass"]
        assert len(calls) == 1 and calls[0]["targets"] == 2 and rows[-1]["passes"] == 1, rows
        call = calls[0]
        assert call["storage"] == mode and call["evaluated"] == call["triples"] > 0, call
        assert call["tuple_audit"] and (mode != "streamed" or call["target_tile"] == 1)
        assert (call["regenerated_bytes"] > 0) == (mode == "streamed")
        stats["gradint"] = call
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("release", "candidate", "work"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--csf-table", type=Path, required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True)
    source = EXAMPLES / "02_large_cas_efn_native_csf.json"
    data = json.loads(source.read_text())
    jkfit = ROOT / "src/basis/aug-cc-pvdz-jkfit.json"
    data["bagel"][0]["df_basis"] = str(jkfit)
    method = data["bagel"][1]["method"][0]
    method["csf_table"] = str(args.csf_table.resolve())
    assert method["thresh"] == method["zthresh"] == 1.e-8
    stats = dict(source_sha256=sha256(source), csf_table_sha256=sha256(args.csf_table),
                 jkfit_sha256=sha256(jkfit), release_sha256=sha256(args.release),
                 candidate_sha256=sha256(args.candidate))
    for mode in ("release", "resident", "streamed"):
        config = deepcopy(data)
        binary = args.release if mode == "release" else args.candidate
        if mode != "release":
            m = config["bagel"][1]["method"][0]
            m["smith_opt"]["fock_factor_reuse"] = True
            m["casscf_opt"]["z_verify_residual"] = True
            m["grad_opt"] = dict(effective_density_storage=mode, audit_triples=True)
            if mode == "streamed":
                m["grad_opt"]["target_tile"] = 1
        observed = run_case(binary.resolve(), work, mode, config)
        stats[mode] = observed
        (work / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
        if mode == "release":
            continue
        reference = stats["release"]["values"]
        observed["errors"] = {name: diff(observed["values"][name], reference[name], limit,
                                        allow_phase=name.startswith("NACME")) for name, limit in LIMITS.items()}
        if mode == "streamed":
            assert observed["gradint"]["evaluated"] == stats["resident"]["gradint"]["evaluated"]
        (work / "summary.json").write_text(json.dumps(stats, indent=2) + "\n")
        print(mode, {k: v["max_abs"] for k, v in observed["errors"].items()}, flush=True)
    print("Oxazole SA8 native CAS(12,10) release parity and single-pass checks passed")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable assertions")
    main()
