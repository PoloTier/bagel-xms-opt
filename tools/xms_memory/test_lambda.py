"""Check mixed lambda sources, per-target residuals and immutable Fock factors."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
import re

from test_efn import EXAMPLE, LIMITS, run
from test_gradient import printed_gradients, compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("release", "candidate", "work"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--states", type=int, default=3, choices=(3, 5, 8))
    parser.add_argument("--targets", type=int, default=5)
    parser.add_argument("--reference-group", type=int,
                        help="split release solves when its wide Z block cannot converge")
    args = parser.parse_args()
    n = args.states
    work = args.work.resolve()
    work.mkdir(parents=True)
    data = json.loads(EXAMPLE.read_text())
    job = data["bagel"][1]
    method = job["method"][0]
    method.update(nstate=n,zthresh=1e-11)
    method["smith"].update(thresh=1e-9)
    method["casscf_opt"].update(z_verify_residual=True)
    method["smith_opt"].update(lambda_batch="on")
    force, nac = job["grads"]
    pairs = [(1,1),(0,1),(0,0),(1,2)]
    if args.targets == 5:
        pairs = [(1,1),(0,1),(2,2),(1,0),(1,1)]
    else:
        pairs.extend((j,i) for i in range(n) for j in range(i+1) if (j,i) not in pairs)
    pairs = pairs[:args.targets]
    assert len(pairs)==args.targets
    job["grads"] = [dict(force,target=i) if i==j else dict(nac,target=i,target2=j) for i,j in pairs]
    group = args.reference_group or args.targets
    assert 0 < group <= args.targets
    summary = {"release":[]}
    ref = []
    def energies(p):
        return list(map(float,(p/"ENERGY.out").read_text().split()))
    for first in range(0,len(pairs),group):
        part = deepcopy(data)
        part["bagel"][1]["grads"] = job["grads"][first:first+group]
        base = run(args.release.resolve(),work,"release-{}".format(first),part)
        if first == 0:
            energy_ref = energies(base[0])
        compare(energies(base[0]),energy_ref,LIMITS["ENERGY.out"])
        ref.extend(printed_gradients(base[1]))
        summary["release"].append(base[4])
    modes = [("direct",1,1), ("canonical",2,1), ("canonical",3,2)]
    if len(pairs)==1:
        modes = modes[:1]
    elif n > 3:
        modes = modes[-1:]
    for mode,width,tile in modes:
        candidate = deepcopy(data)
        if args.reference_group:
            candidate["bagel"][1]["method"][0]["casscf_opt"].update(z_target_tile=group)
            candidate["bagel"][1]["method"][0]["grad_opt"] = dict(
                effective_density_storage="streamed",target_tile=2,audit_triples=True)
        candidate["xms_memory"] = dict(memory_mib=16384)
        candidate["bagel"][1]["method"][0]["smith_opt"].update(
            lambda_rhs_tile=width,canonical_target_tile=tile,
            gradient_factorization=mode, fock_factor_reuse=True)
        label = "{}-{}-{}".format(mode,width,tile)
        path,out,err,trace,stats = run(args.candidate.resolve(),work,label,candidate)
        assert trace[-1]["complete"] and trace[-1]["reserved"]==0
        assert not any(s in out.lower() for s in ("failed to converge","convergence not reached"))
        z = re.findall(r"Z_TRUE_RESIDUAL threshold=(\S+) orbital_rms=(\S+) scaled_ci_rms=(\S+)",out)
        assert len(z)==len(pairs) and all(float(o)+float(c)<=float(t)<=1e-11 for t,o,c in z)
        stats["z_true"] = [float(o)+float(c) for t,o,c in z]
        stats["gradint"] = [json.loads(row.split(" ",1)[1]) for row in err.splitlines()
                            if row.startswith("XMS_GRADINT ")]
        events = [e for e in trace if e["kind"]=="lambda_batch"]
        if mode=="canonical":
            assert any(e.get("object")=="H_dxd_that" for e in trace)
            assert sum(e["width"] for e in events if e["source"])==n,events
            assert sum(e["width"] for e in events if not e["source"])>=len(set(tuple(sorted(p)) for p in pairs)),events
            assert all(e["width"]<=(width if e["source"] else tile) and
                       math.isfinite(e["max_true_residual"]) and e["max_true_residual"]<=1e-9 for e in events)
            assert all(e["live_solution_bytes"] >= e["bytes"] for e in events)
        else:
            assert not events and "lambda_batch solved" not in out
        factors = [e for e in trace if e["kind"]=="fock_factor"]
        assert len(factors)==3*len(pairs)
        assert all(e["calls"]==1+k%3 and e["builds"]==1 for k,e in enumerate(factors))
        stats.update(lambda_batches=events,factor_builds=len(pairs),factor_bytes=factors[0]["bytes"])
        stats["energy_error"] = compare(energies(path),energy_ref,LIMITS["ENERGY.out"])
        got = printed_gradients(out)
        assert len(got)==len(ref)==len(pairs)
        stats["errors"] = [compare(a,b,LIMITS["FORCE_1.out" if i==j else "NACME_0_1.out"])
                           for a,b,(i,j) in zip(got,ref,pairs)]
        summary[label]=stats
        (work/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
        print(label,"max error",max(stats["errors"]))
    print("LAMBDA_OK")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable assertions")
    main()
