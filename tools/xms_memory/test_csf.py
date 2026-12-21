"""Exercise native CSF RDM/CI row boundaries on isolated Fulvene E/F/N runs."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import re

from test_efn import EXAMPLE, LIMITS, run, verify_efn

# CAS(6,6), three roots. cimaxchunk counts doubles, not bytes.
N, P, D = 3, 36, 175
PAIRS = P * (P + 1) // 2
TRIPLES = P * (P + 1) * (P + 2) // 6
CDF = N * D * (1 + 2 * P)
RDM_FIXED, RDM_ROW = 3 * D, PAIRS + 2 * P
CI_FIXED, CI_ROW = (4 * N + 3) * D + P * P, PAIRS + N * (P + 1) + P
LEGACY_CI_MIN = D * (N * (P + 1) + 2 * P + 2 * N + 1) + PAIRS
SHIFT123_BYTES = 8 * N * (P + P**2 + P**3)


def inputs(data, chunk, cache_mb=2, explicit=False):
    inp = deepcopy(data)
    inp["xms_memory"] = dict(memory_mib=4096)
    method = inp["bagel"][1]["method"][0]
    method["smith"]["cimaxchunk"] = chunk
    method["smith_opt"].update(dshift_rdm_cache_mb=cache_mb, direct_rdm4=not explicit)
    return inp


def check_paths(result, chunk, cache_mb, explicit):
    path, out, _, trace, stats = result
    plan = next(e["plan"] for e in trace if e["kind"] == "plan" and e["stage"] == "csf_table")
    assert plan["dims"]["cimaxchunk"] == chunk
    assert plan["sizes"]["ci_min_doubles"] == LEGACY_CI_MIN
    assert plan["sizes"]["ci_row_min_doubles"] == CI_FIXED + CI_ROW
    assert plan["sizes"]["rdm_row_min_doubles"] == RDM_FIXED + RDM_ROW
    stages = {s["name"]: s for s in plan["stages"]}
    objs = [e for e in trace if e["kind"] == "object"]
    rdm = [e for e in objs if e["stage"] == "rdm"]
    rdm_log = re.findall(r"NATIVE_CSF_RDM_ROWS rows=(\d+) tile=(\d+) packed=(\d+) cdf_words=(\d+)", out)
    if chunk < CDF:
        tile = min(D, (chunk - RDM_FIXED) // RDM_ROW)
        assert rdm_log and all(tuple(map(int, row)) == (D, tile, TRIPLES, CDF) for row in rdm_log), path
        assert not any(e["object"] in {"C", "DF", "CDF"} for e in rdm), path
        assert any(e["object"] == "row_workspace" and e["bytes"] == 8 * (RDM_FIXED + tile * RDM_ROW)
                   for e in rdm), path
        assert stages["rdm"]["tile"] == tile
        rdm_objects = stages["rdm"]["objects"]
        assert "cdf" not in rdm_objects and "retained_cdf" not in stages["pt2"]["objects"]
        assert rdm_objects["rdm_row_workspace"] == 8 * (RDM_FIXED + tile * RDM_ROW)
        stats["rdm_tile"] = tile
    else:
        assert not rdm_log and any(e["object"] == "CDF" and e["bytes"] == CDF * 8 for e in rdm), path
        assert stages["rdm"]["objects"]["cdf"] == stages["pt2"]["objects"]["retained_cdf"] == CDF * 8
    ci_log = re.findall(r"CI_CSF_ROWS rows=(\d+) tile=(\d+) workspace=(\d+) cimaxchunk=(\d+)", out)
    if chunk < LEGACY_CI_MIN:
        tile = min(D, (chunk - CI_FIXED) // CI_ROW)
        assert len(ci_log) == 2, path
        assert re.findall(r"CI CSF gradient: .*? slab=(\d+)",out) == [str(tile)]*2, path
        assert all(tuple(map(int, line)) == (D, tile, CI_FIXED + tile * CI_ROW, chunk)
                   for line in ci_log), ci_log
        assert out.count("CSF_PT2_SOURCE rows=175 roots=3") == 2, path
        assert "factored=1 canonical=1 rdm_cache=miss fused_d4=1" in out, path
        assert "Fused direct4 + CI derivative contraction (deferred)" not in out, path
        assert stages["ci"]["tile"] == tile
        assert stages["ci"]["objects"]["ci_row_workspace"] == 8 * (CI_FIXED + tile * CI_ROW)
        assert stages["ci"]["objects"]["ci_capture"] == 0
        stats["ci_tile"] = tile
    else:
        assert not ci_log, path
    feed = [e for e in objs if e["stage"] == "dshift" and e["object"] in ("feed123", "feed1234")]
    expected = SHIFT123_BYTES + (8 * N * P**4 if explicit else 0)
    admitted = cache_mb * 1024**2 >= expected
    assert feed and all(e["object"] == ("feed1234" if explicit else "feed123") and
                        e["action"] == ("admitted" if admitted else "bypass") and
                        e["bytes"] == (expected if admitted else 0) for e in feed), feed
    stats.update(cimaxchunk=chunk, dshift_admitted=admitted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--csf-table", type=Path, required=True)
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True)
    candidate = args.candidate.resolve()
    data = json.loads(EXAMPLE.read_text())
    assert args.csf_table.is_file(), args.csf_table
    data["bagel"][1]["method"][0].update(ci_basis="csf", csf_table=str(args.csf_table.resolve()))
    ref = run(args.release.resolve(), work, "native-release", data)
    summary = {"native-release": verify_efn(ref, ref[0], False, True)}
    # Two MiB is enough for diagonal ranks 1..3 but would reject explicit rank 4.
    for label, chunk, cache_mb, explicit in (
            ("cdf-at", CDF, 2, False), ("cdf-below", CDF - 1, 2, False),
            ("tails", 16384, 2, False), ("ci-at", CI_FIXED + CI_ROW, 0, False),
            ("explicit", CDF + 1, 2, True)):
        result = run(candidate, work, label, inputs(data, chunk, cache_mb, explicit))
        summary[label] = verify_efn(result, ref[0], True, True)
        check_paths(result, chunk, cache_mb, explicit)
    assert D % summary["tails"]["ci_tile"] and D % summary["tails"]["rdm_tile"]
    assert summary["ci-at"]["ci_tile"] == 1
    for stage, minimum in (("RDM", RDM_FIXED + RDM_ROW), ("CI", CI_FIXED + CI_ROW)):
        label = stage.lower() + "-below"
        path, out, err, trace, stats = run(candidate, work, label, inputs(data, minimum - 1), expected=2)
        msg = "{} CSF minimum row workspace requires {} doubles, available {}".format(
            stage, minimum, minimum - 1)
        assert "XMS memory preflight: " in err and msg in err, path
        assert "3-index ints" not in out
        assert not any(e["kind"] == "object" for e in trace)
        assert not trace[1]["plan"]["feasible"] and msg in trace[1]["plan"]["reason"]
        assert "CI_CSF_ROWS" not in out and "CSF_PT2_SOURCE" not in out, path
        assert not any((path / name).exists() for name in LIMITS if name != "ENERGY.out"), path
        stats.update(refusal=msg)
        summary[label] = stats
    for bad in (0, -1, 1 << 31):
        label = "invalid-" + str(bad)
        _, out, err, _, _ = run(candidate, work, label, inputs(data, bad), expected=2)
        assert "smith.cimaxchunk" in err and "3-index ints" not in out
    (work / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print("CSF_ROWS_OK cache boundaries, explicit/direct4, native E/F/N parity and row refusals")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable assertions")
    main()
