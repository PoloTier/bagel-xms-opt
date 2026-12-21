"""Check SA8-CAS(12,12) cold exports and independently printed PT2 roots."""
import argparse
import json
import re
from pathlib import Path

from test_compat import diff, exported, residuals, sha256, telemetry
from test_efn import LIMITS


def scientific_input(path):
    inp = json.loads((path/"input.json").read_text())
    method = inp["bagel"][1]["method"][0]
    inp.pop("xms_memory",None)
    method.pop("grad_opt",None)
    method["smith"].pop("cimaxchunk",None)
    method["smith_opt"].pop("rdm_bra_max_kets",None)
    for option in ("z_memory_mib","z_block_max_columns","z_target_tile"):
        method["casscf_opt"].pop(option,None)
    return inp


def roots(path):
    # The release may finish PT2 and fail later during response. Only use
    # this record for the eight printed roots, never for derivative parity.
    out = (path/"stdout.txt").read_text()
    assert "Second-order optimization converged" in out and "CASPT2 energy evaluation" in out
    values = re.findall(r"MS-CASPT2 energy\s*:\s*state\s+(\d+)\s+(-?\d+\.\d+)",out)
    assert [int(j) for j,v in values] == list(range(8)), values
    return [float(v) for j,v in values]


def inspect(path, streamed):
    raw = path/"input.json"
    inp = json.loads(raw.read_text())
    molecule, forces = inp["bagel"]
    method = forces["method"][0]
    assert (method["nstate"],method["nact"],method["nclosed"]) == (8,12,3)
    assert method["ci_basis"] == "csf" and len(molecule["geometry"]) == 4
    out = (path/"stdout.txt").read_text()
    err = (path/"stderr.txt").read_text()
    assert "EXCEPTION RAISED" not in out and "Second-order optimization converged" in out
    assert "CASPT2 energy evaluation" in out and "METHOD: FORCES" in out
    assert "failed to converge" not in out.lower() and "did not converge" not in out.lower()
    z = telemetry(out, "Z_NATIVE_RESIDUAL")
    assert len(z) == 2 and all(r["converged"] == "1" for r in z)
    for r in z:
        assert 0 <= float(r["orbital_rms"])+float(r["scaled_ci_rms"]) <= method["zthresh"]
    result = dict(input_sha256=sha256(raw), z=z, outputs={}, directory=path.name)
    for name in LIMITS:
        result["outputs"][name] = exported(path/name, roots=8, atoms=0 if name=="ENERGY.out" else 4)
    if streamed:
        result["true"] = residuals(out,2)
        assert "NATIVE_CSF_RDM_ROWS rows=226512" in out
        batched = "CI CSF batched gradient:" in out
        plan_rows = re.findall(r"CI_CSF_ROWS rows=226512 tile=(\d+)",out)
        if batched:
            assert out.count("CI_CSF_ROWS rows=226512") in (1, 2)
            assert "rdm_cache=miss" in out and "row_panels=1" in out
            actual = re.findall(r"CI CSF batched gradient: .*? slab=(\d+)",out)
            assert len(actual) == len(plan_rows) and all(0 < int(a) <= int(p) for a,p in zip(actual,plan_rows)), (actual,plan_rows)
        else:
            assert out.count("CI_CSF_ROWS rows=226512") == 2
            assert out.count("rdm_cache=miss fused_d4=1") >= 2
            actual = re.findall(r"CI CSF gradient: .*? slab=(\d+)",out)
            assert actual == plan_rows, (actual,plan_rows)
        events = [json.loads(s[11:]) for s in err.splitlines() if s.startswith("XMS_MEMORY ")]
        assert not any(e.get("object") in ("CDF","DF","C") and e["stage"]=="rdm" for e in events)
        summary = events[-1]
        assert summary["complete"] and summary["reserved"] == summary["pending"] == summary["rma_live"] == 0
        passes = [json.loads(s.split(" ",1)[1]) for s in err.splitlines() if s.startswith("XMS_GRADINT ")]
        passes = [p for p in passes if p["kind"]=="pass"]
        assert len(passes)==1 and passes[0]["targets"]==2 and passes[0]["storage"]=="streamed"
        assert passes[0]["evaluated"]==passes[0]["triples"]>0
        result.update(summary=summary,gradient=passes[0],slabs=actual)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("release_dir","candidate_dir","work"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--panel-reference",type=Path,
                        help="Compare derivatives to a second complete layout and energies to the release")
    parser.add_argument("--energy-only",action="store_true",help="Check printed PT2 roots only")
    args = parser.parse_args()
    new = scientific_input(args.candidate_dir)
    # Z is downstream of PT2. A release that only supplies energies may
    # use a different Z threshold. All derivatives below must still use
    # identical thresholds in both jobs.
    old = scientific_input(args.release_dir)
    energy_input = scientific_input(args.candidate_dir)
    for data in (old,energy_input):
        data["bagel"][1]["method"][0].pop("zthresh",None)
    assert old == energy_input
    energy = diff(roots(args.candidate_dir),roots(args.release_dir),LIMITS["ENERGY.out"])
    summary = dict(energy_only=args.energy_only,release_root_check=energy,
                   release_dir=args.release_dir.name,candidate_dir=args.candidate_dir.name)
    if not args.energy_only:
        ref = args.panel_reference or args.release_dir
        assert scientific_input(ref) == new and ref.resolve() != args.candidate_dir.resolve()
        reference = inspect(ref,args.panel_reference is not None)
        candidate = inspect(args.candidate_dir,True)
        checks = {k:diff(candidate["outputs"][k],reference["outputs"][k],tol,k.startswith("NACME"))
                  for k,tol in LIMITS.items()}
        summary.update(reference=reference,candidate=candidate,checks=checks,
                       reference_type="panel" if args.panel_reference else "release")
    args.work.mkdir(parents=True)
    (args.work/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    if args.energy_only:
        print("LARGE_CSF_ENERGY_OK", energy["max_abs"])
    else:
        print("LARGE_CSF_OK", {k:d["max_abs"] for k,d in checks.items()})


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable assertions")
    main()
