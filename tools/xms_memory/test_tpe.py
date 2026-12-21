"""Cold first-column AO measurements and 64 GiB XMS admission on TPE fixtures."""
from copy import deepcopy
import argparse
import json
import math
from pathlib import Path
from test_efn import EXAMPLE, run


def fixture(monomers, basis):
    data = json.loads(EXAMPLE.read_text())
    molecule, forces = data["bagel"]
    atoms = Path(__file__).with_name("tpe1.xyz").read_text().splitlines()[2:]
    geometry = []
    for shift in ([0] if monomers == 1 else [-3, 3]):
        for line in atoms:
            atom, x, y, z = line.split()
            geometry.append(dict(atom=atom, xyz=[float(x), round(float(y) + shift, 8), float(z)]))
    assert len(geometry) == 46 * monomers and molecule["angstrom"]
    molecule.update(geometry=geometry, basis=basis, df_basis=basis+"-jkfit")
    method = forces["method"][0]
    method.update(nact=2, nstate=2, nclosed=88*monomers-1)
    assert method["smith"]["frozen"] and method["smith"]["shift_imag"] and method["smith"]["shift"] == 0.2
    method["grad_opt"] = dict(effective_density_storage="streamed", target_tile=1, response_group=1)
    data["xms_memory"] = dict(memory_mib=65536, ao_storage="computed", ao_tile=1,
                              direct_df=True, factor_cache_mib=1024)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    binary, work = args.candidate.resolve(), args.work.resolve()
    work.mkdir(parents=True)
    summary = {}
    for count in (1, 2):
        for basis in ("cc-pvdz", "aug-cc-pvdz"):
            label = str(count)+"tpe-"+basis
            data = fixture(count, basis)
            dry = deepcopy(data)
            dry["xms_memory"]["dry_run"] = True
            _, out, _, records, sizes = run(binary, work, label+"-plan", dry)
            assert records[-1]["complete"] and records[-1]["dry_run"] and "3-index ints" not in out
            plan = records[1]["plan"]
            assert not plan["model_tiles"] and plan["dims"]["frozen"] == 26*count
            sizes.update(dims=plan["dims"], allowance=plan["allowance"], reason=plan["reason"],
                         minima={s["name"]:s["minimum_bytes"] for s in plan["stages"]})
            entry = summary[label] = dict(plan=sizes)
            # Only the smallest fixture also builds the complete AO tensor.
            modes = ["computed", "resident"] if count == 1 and basis == "cc-pvdz" else ["computed"]
            for mode in modes:
                sample = deepcopy(data)
                sample["xms_memory"].update(ao_storage=mode, ao_probe=True)
                _, _, _, records, stats = run(binary, work, label+"-"+mode, sample)
                assert records[-1]["complete"] and records[-1]["ao_probe"]
                probes = [r for r in records if r["kind"] == "ao_probe"]
                assert [r["metric_power"] for r in probes] == [0,1,2]
                stats["norms"] = [r["norm"] for r in probes]
                assert all(r["width"] == 1 and 0 < r["norm"] < math.inf for r in probes)
                if mode == "computed":
                    assert not any(r.get("object") == "ao_df" for r in records)
                    stats["source"] = next(r for r in records if r["kind"] == "ao_panels")
                    assert stats["source"]["dense_ao_blocks"] == 0
                else:
                    assert any(r.get("object") == "ao_df" for r in records)
                    assert all(math.isclose(a,b,rel_tol=1.e-10,abs_tol=1.e-12)
                               for a,b in zip(stats["norms"],entry["computed"]["norms"]))
                entry[mode] = stats
            print(label, plan["reason"], entry["computed"]["norms"])
            (work/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("TPE_PROBES_OK")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable assertions")
    main()
