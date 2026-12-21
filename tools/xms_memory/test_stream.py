"""Combined cold checks. Never allocate the 2TPE resident reference."""
from copy import deepcopy
import argparse
import json
from pathlib import Path

from test_efn import EXAMPLE, run, tpe_preflight
from test_panels import compare


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("release","candidate","work"):
        p.add_argument(arg,type=Path)
    args = p.parse_args()
    base,binary,work = args.release.resolve(),args.candidate.resolve(),args.work.resolve()
    work.mkdir(parents=True)
    summary = {}
    data = json.loads(EXAMPLE.read_text())
    summary["resident-sizing"] = tpe_preflight(binary,work,data)
    large = json.loads((work/"tpe2/input.json").read_text())
    large["xms_memory"] = dict(memory_mib=65536,ao_storage="computed",ao_tile=1,
                               direct_df=True,factor_cache_mib=1024)
    large["bagel"][1]["method"][0]["grad_opt"] = dict(
        effective_density_storage="streamed",target_tile=1,response_group=1)
    _,out,err,trace,stats = run(binary,work,"combined-refusal",large,expected=2)
    plan = trace[1]["plan"]
    phases = {s["name"]:s for s in plan["stages"]}
    assert phases["ao"]["feasible"] and phases["mo"]["feasible"]
    assert not phases["pt2"]["feasible"] and "pt2:" in err
    assert "3-index ints" not in out and not any(e["kind"]=="object" for e in trace)
    stats.update(reason=plan["reason"],minima={k:v["minimum_bytes"] for k,v in phases.items()})
    summary["combined-refusal"] = stats
    large["xms_memory"]["ao_probe"] = True
    _,_,_,trace,stats = run(binary,work,"cold-probe",large)
    assert trace[-1]["complete"] and trace[-1]["ao_probe"]
    assert not any(e.get("object")=="ao_df" for e in trace)
    source = next(e for e in trace if e["kind"]=="ao_panels")
    assert source["dense_ao_blocks"]==0 and source["generated"]==3
    stats.update(source=source,norms=[e["norm"] for e in trace if e["kind"]=="ao_probe"])
    assert len(stats["norms"])==3
    summary["cold-probe"] = stats
    (work/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")

    method = data["bagel"][1]["method"][0]
    method.update(thresh=1e-10,thresh_micro=1e-7,zthresh=1e-11)
    method["casscf_opt"].update(z_verify_residual=True)
    ref = run(base,work,"release",data)
    summary["release"] = ref[4]
    scratch = work/"scratch"
    scratch.mkdir()
    data["xms_memory"] = dict(memory_mib=4096,ao_storage="file",ao_tile=13,
                              scratch_dir=str(scratch),scratch_mib=100,
                              direct_df=True,factor_cache_mib=16)
    method["smith_opt"].update(lambda_rhs_tile=1,fock_factor_reuse=True)
    method["casscf_opt"].update(z_memory_mib=128,z_target_tile=1,z_block_max_columns=16)
    method["grad_opt"] = dict(effective_density_storage="streamed",target_tile=1,
                              df_tile_memory_mib=1,aux_tile=1,audit_triples=True)
    result = run(binary,work,"combined",data)
    compare(result,ref[0],summary)
    assert not list(scratch.iterdir())
    assert not any(e.get("object") in ("v2","ao_df","qrs") for e in result[3])
    assert any(e["kind"]=="direct_df" and e["requests"]>0 for e in result[3])
    passes = [json.loads(line.split(" ",1)[1]) for line in result[2].splitlines()
              if line.startswith("XMS_GRADINT ")]
    passes = [r for r in passes if r["kind"]=="pass"]
    assert len(passes)==1 and passes[0]["tuple_audit"] and passes[0]["targets"]==2
    assert passes[0]["evaluated"]==passes[0]["triples"]>0
    summary["combined"]["gradint"] = passes[0]
    for label,flag,value in (("bad-width","lambda_rhs_tile",0),
                             ("bad-reuse","fock_factor_reuse","yes"),
                             ("conflict","gradient_factorization","canonical")):
        bad = deepcopy(data)
        bad["bagel"][1]["method"][0]["smith_opt"][flag]=value
        _,out,err,_,_ = run(binary,work,label,bad,expected=2)
        assert "XMS memory preflight" in err and "3-index ints" not in out
    (work/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("COMBINED_STREAM_OK")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable assertions")
    main()
