"""Replay the warm #2 and #3 fixtures with independent reference archives."""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import time
from test_compat import sha256, diff, exported


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("release","candidate","work","input","archive"):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True)
    summary = dict(seed_sha256=sha256(args.archive),input_sha256=sha256(args.input))
    states = json.loads(args.input.read_text())["bagel"][2]["method"][0]["nstate"]
    assert states in (5,8)
    capture = states == 8
    for count in ((4,) if capture else (4,2)):
        data = json.loads(args.input.read_text())
        molecule,load,job,save = data["bagel"]
        assert load["title"]=="load_ref" and save["title"]=="save_ref"
        assert load["file"]==save["file"]=="laststep"
        assert job["method"][0]["nstate"]==states
        assert job["method"][0]["smith_opt"]["lambda_batch"]=="auto"
        job["grads"]=job["grads"][:count]
        for name,exe in (("release",args.release),("candidate",args.candidate)):
            folder = work/(name+str(count))
            folder.mkdir()
            shutil.copyfile(args.archive,folder/"laststep.archive")
            (folder/"input.json").write_text(json.dumps(data,indent=2)+"\n")
            start = time.monotonic()
            with (folder/"stdout.txt").open("w") as out,(folder/"stderr.txt").open("w") as err:
                subprocess.run(["/usr/bin/time","-f","RSS_KiB %M",str(exe.resolve()),"input.json"],
                               cwd=folder,stdout=out,stderr=err,timeout=500,check=True)
            elapsed = time.monotonic()-start
            log = (folder/"stdout.txt").read_text()
            err = (folder/"stderr.txt").read_text()
            assert "EXCEPTION RAISED" not in log and "convergence not reached" not in log.lower()
            rows = re.findall(r"lambda_batch solved K=(\d+).*?teams=(\d+)x(\d+).*? in ([\d.]+) s",log)
            print(folder.name,rows,elapsed,flush=True)
            assert sum(int(r[0]) for r in rows)==count
            waves = [(states+int(t)-1)//int(t) for _,t,i,_ in rows]
            if capture:
                assert [r[0] for r in rows] == ["2","2"]
                groups = [line for line in log.splitlines() if line.startswith("CI CSF batched gradient:")]
                assert len(groups)==1 and "targets=4" in groups[0] and "rdm_cache=hit" in groups[0]
                assert log.count("CI derivative contraction (deferred)")==4
                assert log.count("CI derivative contraction (batched)")==1
            else:
                assert all(w==1 for w in waves) and all(int(t)*int(i)<=6 for _,t,i,_ in rows)
            result = dict(seconds=elapsed,maxrss_kib=int(re.search(r"RSS_KiB (\d+)",err)[1]),
                          lambda_seconds=sum(float(r[3]) for r in rows),lambda_chunks=rows,waves=max(waves))
            if capture:
                result["ci_batch"]=groups[0]
                if name=="candidate":
                    assert [r[:3] for r in rows]==[r[:3] for r in summary["release4"]["lambda_chunks"]]
            summary[folder.name] = result
            values = {"ENERGY.out":exported(folder/"ENERGY.out",roots=states)}
            for request in job["grads"]:
                target = request["target"]
                key = ("FORCE_{}.out".format(target) if request["title"]=="force" else
                       "NACME_{}_{}.out".format(target,request["target2"]))
                values[key] = exported(folder/key,atoms=len(molecule["geometry"]))
            if name=="release":
                ref = values
            else:
                result["errors"] = {k:diff(v,ref[k],{"E":1e-9,"F":5e-8,"N":1.4e-7}[k[0]])
                                    for k,v in values.items()}
            (work/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("WAVE_GUARD_OK")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable assertions")
    main()
