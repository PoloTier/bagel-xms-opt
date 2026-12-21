"""Compare the projected operator, adjoint, Schur and mixed lambda paths."""
import argparse
import json
from pathlib import Path
import re

from test_efn import EXAMPLE, LIMITS, run, values, energy_input
from test_gradient import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("release","candidate","work"):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True)
    summary = {}
    for schur in ("on","off"):
        data = json.loads(EXAMPLE.read_text())
        method = data["bagel"][1]["method"][0]
        method.update(zthresh=1e-11)
        opt = method["smith_opt"]
        opt.update(aibj_schur=schur,orth_residual="check",lambda_batch="check")
        base = run(args.release.resolve(),work,"base-"+schur,data)
        data["xms_memory"] = dict(memory_mib=16384)
        opt.update(gradient_factorization="canonical",lambda_rhs_tile=2,canonical_target_tile=2)
        path,out,err,trace,stats = run(args.candidate.resolve(),work,"canonical-"+schur,data)
        checks = [row for row in out.splitlines() if "ORTH_RESIDUAL_CHECK state=" in row]
        assert checks and all("schur="+str(int(schur=="on")) in row for row in checks)
        checks += [row for row in out.splitlines() if "LAMBDA_BATCH_OP_CHECK state=" in row]
        targets = [row for row in out.splitlines() if "LAMBDA_BATCH_CHECK target=" in row]
        assert len(targets)==2 and all("PASS" in row for row in targets),targets
        assert trace[-1]["complete"] and trace[-1]["reserved"]==0
        stats.update(checks=checks+targets, errors={key:compare(values(path/key),values(base[0]/key),limit)
                                                 for key,limit in LIMITS.items()})
        summary[schur]=stats
        (work/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")

    # Frozen virtuals reduce the SMITH orbital space. The AO dimension
    # remains unchanged in the same cold geometry.
    data = energy_input(json.loads(EXAMPLE.read_text()))
    data["bagel"][-1].update(nfrozenvirt=3)
    ref = run(args.release.resolve(),work,"reduced-release",data)
    data["xms_memory"] = dict(memory_mib=4096,direct_df=True,factor_cache_mib=16)
    result = run(args.candidate.resolve(),work,"reduced",data)
    plan = next(e["plan"] for e in result[3] if e["stage"]=="mo_reference")
    assert plan["dims"]["m"]==111 and plan["dims"]["n"]==114
    def roots(out):
        return [float(x) for x in re.findall(r"MS-CASPT2 energy\s*:\s*state\s+\d+\s+(-\d+\.\d+)",out)]
    a,b = roots(ref[1]),roots(result[1])
    assert len(a)==3 and len(b)==3,(a,b)
    summary["reduced"] = dict(m=111,n=114,max_error=compare(a,b,1e-9))
    (work/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("OPERATOR_CHECKS_OK")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable assertions")
    main()
