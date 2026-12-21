"""Cold AO strips, blockwise MO integral reads, scratch cleanup and E/F/N parity."""
import argparse
from copy import deepcopy
import json
import math
from pathlib import Path
from test_efn import EXAMPLE, LIMITS, run, values, verify_efn


def compare(case, reference, seen):
    folder, out, err, trace, stats = case
    assert trace[-1]["complete"] and trace[-1]["reserved"] == trace[-1]["rma_live"] == 0
    assert "Second-order optimization converged" in out and "CASPT2 energy evaluation" in out
    assert "failed to converge" not in out.lower()
    stats["error"] = {}
    for name, limit in LIMITS.items():
        a, b = values(folder / name), values(reference / name)
        err = max(abs(x-y) for x,y in zip(a,b))
        stats["error"][name] = err
        assert err <= limit, (name, err)
    stats["source"] = [e for e in trace if e["kind"] in ("ao_panels", "direct_df", "fock_factor")]
    print(folder.name, stats["error"], stats["source"])
    seen[folder.name] = stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("release","candidate","work"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--case", choices=["ao","direct","all"], default="all")
    args = parser.parse_args()
    base, binary, work = args.release.resolve(), args.candidate.resolve(), args.work.resolve()
    work.mkdir(parents=True)
    seen = {}
    original = json.loads(EXAMPLE.read_text())
    if args.case in ("direct","all"):
        ref = run(base,work,"reference",None)
        seen["reference"] = verify_efn(ref,ref[0],False)
        for mb in (16, 1):
            data = deepcopy(original)
            data["xms_memory"] = dict(memory_mib=4096,direct_df=True,factor_cache_mib=mb)
            result = run(binary,work,"direct-{}".format(mb),data)
            compare(result,ref[0],seen)
            direct = next(e for e in result[3] if e["kind"]=="direct_df")
            assert direct["requests"] and direct["v2_window"] == 0 and direct["cached"] <= mb*2**20
            assert not any(e.get("object") in ("v2","B") for e in result[3])
    if args.case in ("ao","all"):
        data = deepcopy(original)
        # The panel source takes the native CASSCF route. Match the
        # tolerances of both optimizers before comparing PT2 observables.
        data["bagel"][1]["method"][0].update(thresh=1e-10,thresh_micro=1e-7,zthresh=1e-11)
        ref = run(base,work,"ao-reference",data)
        seen["ao-reference"] = verify_efn(ref,ref[0],False)
        for width in (1,13):
            for mode in ("resident","computed"):
                label = "{}-{}".format(mode,width)
                data["xms_memory"] = dict(memory_mib=4096,ao_storage=mode,ao_probe=True,ao_tile=width)
                result = run(binary,work,label,data)
                samples = [e for e in result[3] if e["kind"]=="ao_probe"]
                assert [e["metric_power"] for e in samples] == [0,1,2]
                assert all(e["width"]==width for e in samples)
                seen[label] = [e["norm"] for e in samples]
                if mode=="computed":
                    assert not any(e.get("object")=="ao_df" for e in result[3])
                    assert all(math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-12)
                               for a,b in zip(seen[label],seen["resident-{}".format(width)]))
        scratch = work/"scratch"
        scratch.mkdir()
        data["xms_memory"] = dict(memory_mib=4096,ao_storage="file",ao_tile=13,
                                  scratch_mib=1,scratch_dir=str(scratch))
        failed = run(binary,work,"short",data,expected=2)
        assert "AO scratch needs" in failed[2] and not list(scratch.iterdir())
        data["xms_memory"]["scratch_mib"] = 100
        result = run(binary,work,"file",data)
        compare(result,ref[0],seen)
        stats = next(e for e in result[3] if e["kind"]=="ao_panels")
        assert stats["generated"] >= 1 and stats["dense_ao_blocks"] == 0
        assert stats["write_bytes"] == 8*558*(114*115//2) and stats["read_bytes"] > 0
        assert not list(scratch.iterdir())
    (work/"summary.json").write_text(json.dumps(seen,indent=2,sort_keys=True)+"\n")
    print("PANEL_CHECKS_OK")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable assertions")
    main()
