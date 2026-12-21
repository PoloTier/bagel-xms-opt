"""Compare complete, cold E/F/N calculations in a single Slurm allocation."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import platform
import re
from statistics import median
import subprocess

from test_compat import EXAMPLES, ROOT, LIMITS, diff, exported, sha256, telemetry
from test_efn import EXAMPLE


def inputs(case, table):
    data = json.loads(EXAMPLE.read_text())
    if case == "oxazole":
        data = json.loads((EXAMPLES / "02_large_cas_efn_native_csf.json").read_text())
        data["bagel"][0]["df_basis"] = str(ROOT / "src/basis/aug-cc-pvdz-jkfit.json")
        data["bagel"][1]["method"][0]["csf_table"] = str(table.resolve())
    elif case == "tpe":
        data = json.loads((ROOT / "docs/xms_opt/memory_stream/tpematch-input.json").read_text())
    job = data["bagel"][1]
    method = job["method"][0]
    # Add controls to both builds before deriving any of the opt-in variants.
    if case == "lambda":
        method.update(nstate=8, zthresh=1e-11)
        method["smith"]["thresh"] = 1e-9
        method["smith_opt"]["lambda_batch"] = "on"
        method["casscf_opt"].update(z_batch="off", z_verify_residual=True)
        force, nac = job["grads"]
        pairs = [(1, 1), (0, 1), (0, 0), (1, 2)]
        pairs.extend((j, i) for i in range(8) for j in range(i + 1) if (j, i) not in pairs)
        job["grads"] = [dict(force, target=i) if i == j else dict(nac, target=i, target2=j)
                        for i, j in pairs[:24]]
    elif case == "storage":
        method.update(thresh=1e-10, thresh_micro=1e-7, zthresh=1e-11)
        method["casscf_opt"]["z_verify_residual"] = True

    modes = {"release": data, "same": data}
    if case == "lambda":
        modes["canonical"] = deepcopy(data)
        modes["canonical"]["bagel"][1]["method"][0]["smith_opt"].update(
            gradient_factorization="canonical", canonical_target_tile=2)
    if case in ("oxazole", "storage"):
        modes["gradient"] = deepcopy(data)
        modes["gradient"]["bagel"][1]["method"][0]["grad_opt"] = dict(
            effective_density_storage="streamed", target_tile=1, audit_triples=True)
    if case == "storage":
        modes["direct"] = dict(data, xms_memory=dict(memory_mib=4096, direct_df=True,
                                                     factor_cache_mib=16))
        modes["file"] = dict(data, xms_memory=dict(memory_mib=4096, ao_storage="file",
                                                   ao_tile=13, scratch_dir=".", scratch_mib=100))
        modes["combined"] = json.loads((EXAMPLES / "06_streamed_efn_det.json").read_text())
    return modes


def measure(binary, path, data, check_batch):
    path.mkdir()
    inp = path / "input.json"
    inp.write_text(json.dumps(data, indent=2) + "\n")
    with (path / "stdout.txt").open("w") as out, (path / "stderr.txt").open("w") as err:
        subprocess.run(["/usr/bin/time", "-f", "COST %e %M", str(binary), inp.name],
                       cwd=str(path), stdout=out, stderr=err, check=True)
    return read_result(path, data, check_batch)


def read_result(path, data, check_batch):
    inp = path / "input.json"
    assert json.loads(inp.read_text()) == data
    out = (path / "stdout.txt").read_text()
    err = (path / "stderr.txt").read_text()
    cost = re.search(r"^COST ([\d.]+) (\d+)$", err, re.M)
    if cost:
        wall, rss = cost.groups()
    else:
        # The large-basis jobs retained GNU time -v reports.
        assert re.search(r"Exit status: 0\s*$", err)
        stamp = re.search(r"Elapsed .*?: ([\d.:]+)\s*$", err, re.M)[1].split(":")
        wall = sum(float(x)*60**i for i, x in enumerate(reversed(stamp)))
        rss = re.search(r"Maximum resident set size \(kbytes\): (\d+)", err)[1]
    print(path.name, wall, "s", rss, "KiB", flush=True)
    assert "Second-order optimization converged" in out and "CASPT2 energy evaluation" in out, path
    assert "METHOD: FORCES" in out, path
    assert not any(x in out.lower() for x in ("exception raised", "failed to converge",
                                               "did not converge", "convergence not reached")), path
    mol, job = data["bagel"]
    method = job["method"][0]
    stats = dict(seconds=float(wall), maxrss_kib=int(rss), input_sha256=sha256(inp),
                 lambda_fallback="lambda_batch fell back" in out)
    # Preserve the shipped default's stopping criterion. Never label it a true residual.
    audit = method["casscf_opt"].get("z_verify_residual") or "Z_TRUE_RESIDUAL " in out
    z_label = "Z_TRUE_RESIDUAL" if audit else "Z_STOP"
    if method.get("ci_basis") == "csf":
        z_label = "Z_NATIVE_RESIDUAL"
    z = telemetry(out, z_label)
    assert len(z) == len(job["grads"]), path
    norms = [float(r["orbital_rms"]) + float(r["scaled_ci_rms"]) for r in z]
    assert all(0 <= norm <= float(r["threshold"]) <= method["zthresh"] and
               r.get("converged", "1") == "1" for norm, r in zip(norms, z)), z
    stats.update(max_z=max(norms), z_count=len(z), z_label=z_label)
    stats["z_iterations"] = list(map(int, re.findall(
        r"Z_(?:STOP|NATIVE_RESIDUAL) .*?iterations=(\d+)", out)))
    stages = {}
    for label, seconds in re.findall(r"^\s+- (.+?)\s{2,}([\d.]+)\s*$", out, re.M):
        if label.startswith(("Reference calculation", "RDM + denominator", "CASPT2 energy",
                             "Fused direct4", "Z-CASSCF solution", "Gradient integral",
                             "dshift", "Effective densities")):
            stages[label] = round(stages.get(label, 0) + float(seconds), 3)
    stats["stages_s"] = stages
    blocks = re.findall(r"lambda_batch solved K=(\d+).*?op_calls=(\d+), rhs_cols=(\d+)"
                        r".*?\) in ([\d.]+) s", out)
    if blocks:
        widths, calls, cols, times = zip(*blocks)
        stats.update(lambda_s=round(sum(map(float, times)), 3), lambda_blocks=len(blocks),
                     lambda_k=sum(map(int, widths)), op_calls=sum(map(int, calls)),
                     rhs_cols=sum(map(int, cols)))
    if check_batch:
        mode = method["smith_opt"].get("gradient_factorization", "auto")
        nstate = method["nstate"]
        expected_k = ({len(job["grads"]) + nstate} if mode == "canonical"
                      else {len(job["grads"])} if mode == "direct"
                      else {len(job["grads"]), len(job["grads"]) + nstate})
        assert not stats["lambda_fallback"] and stats["lambda_k"] in expected_k, (mode, stats["lambda_k"], expected_k)
        hits = re.findall(r"lambda_batch cache hit for target=\((\d+),(\d+)\)", out)
        assert [(int(i), int(j)) for i, j in hits] == [
            (g["target"], g.get("target2", g["target"])) for g in job["grads"]]
        stats["lambda_hits"] = len(hits)
        stats["teams"] = sorted(set(re.findall(r"lambda_batch solved .*?teams=(\d+x\d+)", out)))
    if "xms_memory" in data:
        trace = [json.loads(line[11:]) for line in err.splitlines() if line.startswith("XMS_MEMORY ")]
        end = trace[-1]
        assert end["complete"] and end["reserved"] == end["pending"] == end["rma_live"] == 0
        stats["peak_sample_stage"] = end["sampled_peak_stage"]
        stats["peak_sample_bytes"] = end["sampled_peak_rss"]
        stats["process_io_bytes"] = {k: end[k] for k in ("read_bytes", "write_bytes")}
        stats["counters"] = [e for e in trace if e["kind"] in ("ao_panels", "direct_df")]
        memory = data["xms_memory"]
        if memory.get("direct_df"):
            direct = next(e for e in trace if e["kind"] == "direct_df")
            assert direct["requests"] > 0 and direct["v2_window"] == 0
            assert direct["cached"] <= memory["factor_cache_mib"] * 2**20
            assert not any(e.get("object") in ("v2", "B") for e in trace)
        if memory.get("ao_storage") == "file":
            source = next(e for e in trace if e["kind"] == "ao_panels")
            dims = next(e["plan"]["dims"] for e in trace if e["kind"] == "plan")
            assert source["source"] == "file" and source["dense_ao_blocks"] == 0
            assert source["read_bytes"] > 0 and source["write_bytes"] == 8*(dims["n"]*(dims["n"]+1)//2)*dims["q"]
            assert not any(e.get("object") == "ao_df" for e in trace)
    if "grad_opt" in method:
        passes = [json.loads(s.split(" ", 1)[1]) for s in err.splitlines() if s.startswith("XMS_GRADINT ")]
        calls = [r for r in passes if r["kind"] == "pass"]
        assert len(calls) == 1 and calls[0]["storage"] == "streamed"
        assert calls[0]["targets"] == len(job["grads"]) and calls[0]["skipped"] == 0
        assert calls[0]["target_tile"] == method["grad_opt"]["target_tile"]
        assert calls[0]["tuple_audit"] and calls[0]["evaluated"] == calls[0]["triples"] > 0
        stats["triples"] = calls[0]["evaluated"]
    values = {"ENERGY.out": exported(path / "ENERGY.out", roots=method["nstate"])}
    for g in job["grads"]:
        name = ("FORCE_{target}.out" if g["title"] == "force"
                else "NACME_{target}_{target2}.out").format(**g)
        assert name not in values
        values[name] = exported(path / name, atoms=len(mol["geometry"]))
    return stats, values


def compare(values, reference):
    errors = {}
    assert values.keys() == reference.keys()
    for file, result in values.items():
        key = file.split("_")[0].split(".")[0]
        tol = next(v for k, v in LIMITS.items() if k.startswith(key))
        # These fixtures share root ordering and phase. Require signed agreement
        # across all targets, including triangles of off-diagonal couplings.
        error = diff(result, reference[file], tol)["max_abs"]
        errors[key] = max(error, errors.get(key, 0))
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("release", "candidate", "work"):
        parser.add_argument(key, type=Path)
    parser.add_argument("case", choices=("fulvene", "oxazole", "storage", "lambda", "tpe"))
    parser.add_argument("--csf-table", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--no-warmup", action="store_true")
    args = parser.parse_args()
    if args.case == "oxazole" and not args.csf_table:
        parser.error("oxazole requires --csf-table")
    if args.repeats < 3:
        parser.error("at least three repetitions required")
    work = args.work.resolve()
    work.mkdir(parents=True)
    modes = inputs(args.case, args.csf_table)
    bins = {"release": args.release.resolve(), "candidate": args.candidate.resolve()}
    report = dict(case=args.case, host=platform.node(), job=os.getenv("SLURM_JOB_ID"),
                  cpus=sorted(os.sched_getaffinity(0)), threads=os.getenv("OMP_NUM_THREADS"),
                  memory_mib=os.getenv("SLURM_MEM_PER_NODE"), rounds=[],
                  libraries={k: sha256(v.parents[1] / "lib/libbagel.so") for k, v in bins.items()})
    assert len(set(report["libraries"].values())) == 2, "expected two distinct builds"
    if args.case == "oxazole":
        report.update(table_sha256=sha256(args.csf_table),
                      df_sha256=sha256(Path(modes["release"]["bagel"][0]["df_basis"])))
    labels = list(modes)
    for i in range(0 if args.no_warmup else -1, args.repeats):
        # Rotate who goes first. Reverse pairs, and alternate rotation for larger sets.
        start = (max(0, i) + int(args.case == "tpe")) % len(labels)
        order = labels[start:] + labels[:start]
        if len(labels) > 3 and i >= 0 and i % 2:
            order[1:] = reversed(order[1:])
        rows, outputs = {}, {}
        for name in order:
            binary = bins["release" if name == "release" else "candidate"]
            path = work / ("warmup" if i < 0 else str(i)) / name
            path.parent.mkdir(exist_ok=True)
            rows[name], outputs[name] = measure(binary, path, modes[name], args.case == "lambda")
        assert rows["release"]["input_sha256"] == rows["same"]["input_sha256"]
        for name in labels[1:]:
            rows[name]["max_abs"] = compare(outputs[name], outputs["release"])
        report["rounds"].append(dict(index=i, order=order, results=rows))
        (work / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    for name in labels:
        rows = [r["results"][name] for r in report["rounds"] if r["index"] >= 0]
        for key in ("seconds", "maxrss_kib", "lambda_s"):
            if all(key in row for row in rows):
                vals = [r[key] for r in rows]
                print(name, key, min(vals), median(vals), max(vals))
    print("BENCHMARK_OK")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run without -O to enable assertions")
    main()
