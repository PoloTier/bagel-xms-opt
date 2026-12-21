#!/usr/bin/env python3
"""Inventory current PT2 dispatch sites and generated queue descriptors as JSON.

Reads code only. Run on a compute node with Python >= 3.8 and assertions enabled.
The archive exporter knows the generated kernels, but its queue parser expects
unmodified SMITH3 input. Scan the current optimized dispatch separately so that
repeated task numbers and alternative operands remain distinct.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
PT2 = ROOT / "src/smith/caspt2"
sys.path.insert(0, str(ROOT / "tools/sequant_pass/v2"))
import export_dag_json as dag


def split_args(text):
    """Split top-level arguments including lambda factories and index arrays."""
    args = []
    depth = start = 0
    for i, ch in enumerate(text):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif ch == "," and not depth:
            args.append(text[start:i].strip())
            start = i + 1
    assert not depth, text
    if text[start:].strip():
        args.append(text[start:].strip())
    return args


def tensor(s):
    gamma = re.findall(r"(Gamma\d+)_\(\)", s)
    return gamma[0] if len(gamma) == 1 else dag.strip_tensor_name(s)


def loc(path, line):
    return f"{path.relative_to(ROOT)}:{line}"


def consumers(rows, outputs):
    """Generated queue order is constructor order, NOT execution order."""
    readers = defaultdict(list)
    for row in rows:
        for name in set(row["inputs"]):
            readers[name].append(row["id"])
    for row in rows:
        row["consumers"] = {name: readers[name] for name in row["outputs"]}
        row["owner"] = {name: "caller" if name in outputs else "queue"
                        for name in row["outputs"]}
        row["last_reader"] = {}
        for name in row["outputs"]:
            ids = readers[name]
            if name in outputs:
                last = "outside queue"
            elif "step" in row:
                last = max((int(r.split("/")[0]) for r in ids), default=None)
            else:
                last = ids[0] if len(ids) == 1 else None
            row["last_reader"][name] = last


def block_access(body, inputs, outputs):
    """Preserve local delta conditions and linearized scatter equations."""
    reads = [{"tensor": inputs[int(slot)], "axes": split_args(axes)}
             for slot, axes in re.findall(r"in\((\d+)\)->get_block\(([^)]*)\)", body)]
    writes = [{"tensor": outputs[int(slot or 0)], "axes": split_args(axes)}
              for slot, axes in re.findall(r"out\((\d*)\)->add_block\(\s*\w+\s*,?\s*([^)]*)\)", body)]
    expressions = [re.sub(r"\s+", " ", e).strip() for e in
                   re.findall(r"o\d*data\[[^;]+?\]\s*[+-]=[^;]+;", body)]
    return dict(reads=reads, writes=writes, equations=expressions,
                conditions=re.findall(r"if\s*\((.*)\)\s*\{", body),
                sorts=re.findall(r"sort_indices<([^>]+)>", body))


def integral_panels(sem):
    """Use the actual get_block(i,j,k,l) order, before BLAS packing."""
    reads = []
    con = sem.get("contraction")
    if con:
        for key in ("in0", "in1"):
            if con[key] == "v2":
                reads.append((con[key + "_indices"], con["contracted_indices"]))
    reads.extend((t["in_indices"], []) for t in sem["terms"] if t["in_tensor"] == "v2")
    for axes, summed in reads:
        assert len(axes) == 4
        pairs = [axes[:2], axes[2:]]
        yield dict(ordered_pairs=pairs, sector="".join(x[0] for x in axes),
                   bx_candidate=any(set(pair) == set(summed) for pair in pairs),
                   form="sum_Q B(Q,i,j) B(Q,k,l)")


def generated(path, impl):
    bodies, headers, _ = impl
    lines = path.read_text().splitlines()
    gamma = path.stem.endswith("_gamma")
    bindings, rows, public, aliases = {}, [], set(), defaultdict(list)
    guards, branches = {}, {}
    for i, raw in enumerate(lines):
        line = raw.split("//")[0].rstrip()
        if not line:
            continue
        indent = len(line) - len(line.lstrip())
        line = line.strip()
        if line.startswith("}"):
            guards.pop(indent, None)
            previous = branches.pop(indent, [])
            if previous and line.startswith("} else"):
                guards[indent] = " && ".join(f"!({cond})" for cond in previous)
                if line.startswith("} else if"):
                    condition = line.split("(", 1)[1].rsplit(")", 1)[0]
                    guards[indent] += " && (" + condition + ")"
                    branches[indent] = previous + [condition]
        m = re.fullmatch(r"if\s*\((.*)\)\s*\{", line)
        if m:
            guards[indent] = m[1]
            branches[indent] = [m[1]]
        m = re.fullmatch(r"auto\s+(tensor\w+)\s*=\s*vector<shared_ptr<Tensor>>\{(.*)\};", line)
        if m:
            bindings[m[1]] = [tensor(t) for t in split_args(m[2])]
        m = re.match(r"(?:auto )?(g\d+|gamma_for_task\d+) = (get_(?:small|shifted)_gamma)\(", line)
        if m:
            aliases[m[1]].append(dict(source=loc(path, i+1), factory=m[2],
                                      inputs=re.findall(r"(Gamma\d+)_\(\)", line)))
        m = re.match(r"(?:auto\s+)?(task\d+\w*|wick)\s*=\s*make_(shared|residual_gamma_task)"
                     r"<(.+?)>\((.*)", line)
        if not m:
            continue
        var, factory, cls, args = m.groups()
        start = i
        while not args.endswith(");"):
            i += 1
            args += " " + lines[i].strip()
        fields = split_args(args[:-2])
        row = dict(id=f"{var}@{start+1}", source=loc(path, start+1),
                   guards=[guards[d] for d in sorted(guards) if d < indent],
                   kernel=cls, fallback=path.stem + " generated tasks")
        if cls.startswith("dagopt::"):
            # Preserve the exact constructor arguments for fused sectors.
            params = [tensor(s) for s in fields[1:] if s != "pindex"]
            row.update(kind="dagopt", parameters=fields, outputs=[fields[0]],
                       inputs=[x for x in params if re.match(r"[a-zA-Z]", x)],
                       review="Check fused kernel body, remapped axes and reduction ownership")
            if "DiagonalFockScaleTask" in cls:
                spec = [int(x) for x in cls.split("<")[1].rstrip(">").split(",")]
                row.update(free=spec[:4], permutation=spec[4:8], diag_position=spec[8],
                           signed_factor=fields[-1])
            elif "Scaled" in cls:
                row.update(signed_factor=fields[-1])
        elif cls == "density_four::ContractDensity":
            row.update(kind="wick", inputs=list(map(tensor, fields[1:])), outputs=fields[:1],
                       side_effects={"weight": "caller accumulation"},
                       review="Check weighted RDM contraction in density_four_task.h")
        else:
            tid = int(re.fullmatch(r"Task(\d+)", cls)[1])
            if factory == "residual_gamma_task":
                ts = [tensor(x) for x in fields[1:4]]
                row["gamma_pack"] = fields[5:]
            elif fields[0].startswith("vector<"):
                ts = [tensor(t) for t in split_args(fields[0].split("{", 1)[1][:-1])]
            else:
                ts = bindings[fields[0]]
            reset = "reset" in fields
            if reset:
                public.update(ts)
            if gamma:
                public.add(ts[0])
            row["task"] = tid
            if gamma:
                sem = dict(kind="gamma", inputs=ts[1:], written_outputs=ts[:1],
                           bound_outputs=ts[:1])
            else:
                sem = dag.lift_task_semantics(
                    tid, dict(tensors=ts, special=None), bodies, headers, tid if reset else -1)
            row.update(kind=sem["kind"], inputs=sem["inputs"], outputs=sem["written_outputs"])
            if sem["kind"] in ("gamma", "subtask_merged"):
                acc = block_access(bodies[tid], sem["inputs"], sem["bound_outputs"])
                row["access"] = acc
                row["review"] = "Check Kronecker deltas and repeated output axes before splitting"
            elif not reset:
                con = sem.get("contraction")
                row.update(free=sem["out_indices"], summed=con["contracted_indices"] if con else [],
                           contraction=con, terms=sem["terms"], output_factor=sem.get("fac_out"))
                if "v2" in row["inputs"]:
                    row["integrals"] = list(integral_panels(sem))
        if row["kind"] not in ("gamma", "subtask_merged", "dagopt", "wick", "reset"):
            row["tile_candidates"] = dict(output=row["free"], reduction=row["summed"])
        rows.append(row)
    assert rows and public, path.name
    # Dispatch callbacks returning a Task to v2 are already in its OpaqueSpec.
    calls = sum(bool(re.search(r"\b(?:task\d+\w*|wick)\s*=\s*make_(?:shared|residual_gamma_task)<", s))
                for s in lines)
    assert len(rows) == calls, (path, len(rows), calls)
    consumers(rows, public)
    return dict(outputs=sorted(public), gamma_aliases=aliases, diagrams=rows)


def fused(path, queue):
    """The first optimizer writes one replacement list per emitted kernel."""
    text = path.read_text()
    found = list(re.finditer(r"^// Target: (\w+)\[(.*?)\] \| ops=(\d+) \| replaces tasks "
                             r"\{(.*?)\}.*\nclass (\w+) final", text, re.M))
    assert len(found) == text.count("// Target: ") > 0, path
    rows = []
    for i, match in enumerate(found):
        out, axes, count, replace, cls = match.groups()
        body = text[match.end():found[i+1].start() if i+1 < len(found) else len(text)]
        ref = [int(t) for t in split_args(replace)]
        names = re.findall(r"in_\d+_;\s*//\s*(\w+)", body)
        src = [r["id"] for r in queue["diagrams"] if r.get("task") in ref]
        free = split_args(axes)
        summed = sorted(set(re.findall(r"for \(const auto& idx_(\w+)", body)) - set(free))
        # Keep the pack and GEMM constants separately. Multiplying them across
        # different additive terms would erase exchange signs.
        packs = re.findall(r"auto_rt::accum_\dd<([^>]+)>\(\s*(\w+),\s*(\w+),\s*([^,]+),", body)
        factors = re.findall(r'dgemm_\([^\n]+\n\s*([^,]+),', body)
        rows.append(dict(id=cls, source=loc(path, text.count("\n", 0, match.start())+1),
                         kind="auto_fused", inputs=list(map(tensor, names)), outputs=[out],
                         free=free, summed=summed, operations=int(count), replaces=ref,
                         packs=packs, gemm_factors=factors, fallback=src,
                         review="Resolve guard alternatives in generated task references"))
    consumers(rows, queue["outputs"])
    # These headers replace only some tasks. Other readers remain in the builder.
    for row in rows:
        out = row["outputs"][0]
        row["generated_readers"] = [r["id"] for r in queue["diagrams"] if out in r["inputs"]]
        row["last_reader"][out] = "check mixed builder schedule"
    return rows


def v2_tables(path):
    """Read C++ aggregate literals as data, preserving decimal coefficients."""
    text = path.read_text()
    spaces = list(re.finditer(r"^namespace (\w+_(?:diag|general)) \{", text, re.M))
    assert spaces, path
    for i, match in enumerate(spaces):
        body = text[match.end():spaces[i+1].start() if i+1 < len(spaces) else len(text)]
        tables = {}
        for key, data in re.findall(r"^static const [^\n]+ k(\w+)\[\] = (\{.*?^\});", body, re.M | re.S):
            data = data.replace("::bagel::SMITH::v2_rt::WeightExpr", "")
            data = re.sub(r",\s*}", "}", data)
            tables[key] = json.loads(data.replace("{", "[").replace("}", "]"), parse_float=str)
        sizes = {name: int(n) for name, n in re.findall(r"constexpr int k(\w+) = (\d+);", body)}
        assert len(tables["TensorNames"]) == sizes["NumSlots"]
        assert len(tables["Steps"]) == sizes["NumSteps"]
        yield match[1], tables, sizes


def v2_op(tables, kind, idx, queue):
    """Map smith_v2_runtime.h POD fields to logical inputs and axis order."""
    slots = tables["TensorNames"]
    reads = []

    def read(slot):
        assert 0 <= slot < len(slots), slot
        reads.append(slots[slot])
        return slots[slot]

    def weight(expr):
        result = []
        for factor, count, atoms in expr[1][:expr[0]]:
            terms = []
            for atom, space, axis in atoms[:count]:
                terms.append("E0" if atom == 0 else read(axis) if atom == 2
                             else dict(eigenvalue_axis=axis, space=space))
            result.append(dict(signed_factor=factor, multiply=terms))
        return result

    def linear(terms):
        return [dict(input=read(slot), permutation=perm[:rank], guard=mask,
                     weight=weight(w)) for slot, rank, perm, mask, w in terms]

    def operand(view):
        combo, slot, rank, spaces, count, terms = view
        return dict(spaces=spaces[:rank], terms=linear(terms[:count]) if combo else [],
                    direct=None if combo else read(slot))

    key = {2: "Gemms", 3: "Linears", 4: "Ddots", 6: "Opaques"}[kind]
    data = tables[key][idx]
    row = dict(kind=key, index=idx, inputs=reads)
    if kind == 2:
        (out, guard, a, b, na, ax, nb, bx, rank, spaces, nk, ks, ne, eig,
         ta, tb, nm, m, nn, n, nko, ko, direct, unpack, w, gamma, tid, _) = data
        row.update(guard=guard, A=operand(a), B=operand(b), A_axes=ax[:na], B_axes=bx[:nb],
                   free=spaces[:rank], summed=ks[:nk], k_eigenvalues=eig[:ne],
                   transpose=[ta,tb], M=m[:nm], N=n[:nn], K=ko[:nko],
                   direct=direct, permutation=unpack[:rank], weight=weight(w),
                   gamma6_task=tid if gamma else None)
    elif kind == 3:
        out, rank, spaces, count, terms, _ = data
        row.update(free=spaces[:rank], summed=[], terms=linear(terms[:count]))
    elif kind == 4:
        out, guard, unary, a, b, pa, pb, nk, ks, ne, eig, w, _ = data
        row.update(guard=guard, unary_trace=unary, free=[], summed=ks[:nk],
                   A=operand(a), B=None if unary else operand(b), weight=weight(w),
                   perm_to_k=[pa[:a[2]], [] if unary else pb[:b[2]]], k_eigenvalues=eig[:ne])
    else:
        tid, guard, out, count, args, label = data
        ref = [r for r in queue["diagrams"] if r.get("task") == tid or
               (label == "wick" and r["kind"] == "wick")]
        row.update(guard=guard, original=label, references=[r["id"] for r in ref],
                   review="Check callbacks and all actual writes in the generated queue")
        for slot in args[:count]:
            read(slot)
        if label == "wick":
            reads.extend(["rdm1", "rdm2", "rdm3", "weight"])
            row["side_effects"] = {"weight": "caller accumulation"}
        if out < 0:
            row["outputs"] = sorted({name for r in ref for name in r["outputs"]})
            assert row["outputs"], (tid, label)
            return row
    assert 0 <= out < len(slots)
    row["outputs"] = [slots[out]]
    return row


def v2_schedule(tables, sizes, queue):
    """Expand both sides of paired sectors and stream fallbacks at one step."""
    slots = tables["TensorNames"]
    rows, releases = [], {}
    for step, (kind, idx, label, _) in enumerate(tables["Steps"]):
        def emit(op, number, route, **more):
            row = v2_op(tables, op, number, queue)
            row.update(id=f"{step}/{route}/{row['kind']}/{number}", step=step,
                       route=route, label=label, **more)
            rows.append(row)

        if kind == 0:
            continue
        if kind == 1:
            releases[slots[idx]] = step
        elif kind == 5:
            _, rank, _, perm, hg, nh, fg, nf, hl, fl, _ = tables["Paireds"][idx]
            for start, count, linear, route in ((hg, nh, hl, "pair"), (fg, nf, fl, "full")):
                for offset in range(count):
                    emit(2, start+offset, route, pair_permutation=perm[:rank])
                if linear >= 0:
                    emit(3, linear, route, pair_permutation=perm[:rank])
        elif kind == 7:
            (temp, rank, spaces, owner, no, outer, ni, inner, ip, np, ic, nc,
             ng, private, _, _, fb, nf, _) = tables["Streams"][idx]
            plan = dict(temporary=slots[temp], spaces=spaces[:rank],
                        ownership=["ordered", "swap_orbit", "private_reduction", "row_owner"][owner],
                        outer=outer[:no], inner=inner[:ni],
                        private_outputs=[slots[s] for s in private[:ng]])
            for op, number in tables["StreamProds"][ip:ip+np]:
                emit(op+2, number, "producer", stream=plan)
            for op, number, _, _, _, temp_a, use_private, group in tables["StreamSinks"][ic:ic+nc]:
                emit(op+2, number, "sink", stream=plan, temporary_is_A=temp_a,
                     private_group=group if use_private else None)
            for op, number, _, _ in tables["FallbackSteps"][fb:fb+nf]:
                if op >= 2:
                    emit(op, number, "resident_fallback")
        else:
            emit(kind, idx, "ordinary")
    public = slots[:sizes["NumOutputs"]]
    assert set(public) == set(queue["outputs"])
    consumers(rows, public)
    for row in rows:
        for name in row["inputs"]:
            if name in releases:
                assert row["step"] < releases[name], (row["id"], name)
    return dict(outputs=public, steps=sizes["NumSteps"], release_steps=releases, diagrams=rows)


def shifts():
    path = PT2 / "MSCASPT2_shift.cc"
    rows = []
    for i, line in enumerate(path.read_text().splitlines(), 1):
        match = re.fullmatch(r"\s*dshift_contract::(contract1?)\((.*)\);\s*", line)
        if not match:
            continue
        factor, *operands = split_args(match[2])
        assert len(operands) == (2 if match[1] == "contract1" else 3)
        tensors, indices = [], []
        for arg in operands:
            typ, args = re.fullmatch(r"dshift_contract::(matrix|dense)\((.*)\)", arg).groups()
            parts = split_args(args)
            axes = [parts[1]] if typ == "dense" else [parts[2], parts[4]]
            tensors.append(parts[0])
            indices.append([int(v) for labels in axes for v in split_args(labels[1:-1])])
        free = indices[-1]
        summed = sorted({v for axes in indices[:-1] for v in axes} - set(free))
        rows.append(dict(id=f"dshift@{i}", source=loc(path, i), kind=match[1],
                         signed_factor=factor, inputs=tensors[:-1], input_axes=indices[:-1],
                         outputs=tensors[-1:], free=free, summed=summed, views=operands,
                         review="Check repeated labels, state branches and aliasing of accumulation pointers"))
    assert rows
    return rows


def direct_four():
    """Decode ordered density-four Wick traces, weights and low-rank terms."""
    path = PT2 / "density_four_kernels.inc"
    rows = []
    free = []
    for i, line in enumerate(path.read_text().splitlines(), 1):
        m = re.search(r"(i\d+) = cell ([%/]) n", line)
        if m:
            if m[2] == "%":
                free = [m[1]]
            else:
                free.append(m[1])
        m = re.search(r"sum \+= \(([^)]+)\)\*contribution", line)
        if m:
            rows[-1]["signed_factor"] = m[1]
        m = re.search(r"(weight|trace\d+|contribution)(?:\[([^\]]+)\])? \+= (.*);", line)
        if not m:
            continue
        target, order, expr = m.groups()
        if target == "contribution":
            target = "output"
        else:
            free = re.findall(r"i\d+", order)
        for j, term in enumerate(expr.split(" + (")):
            args = re.findall(r"(w16|w175|trace\d+|d\d+)\[([^\]]+)\]", term)
            factors = re.match(r"\(?(-?[\d.]+)\)\*", term)
            axes = [re.findall(r"i\d+", indices) for _, indices in args]
            rows.append(dict(id=f"wick@{i}/{j}", source=loc(path, i),
                             inputs=[name for name, _ in args], input_axes=axes,
                             outputs=[target], free=free, signed_factor=factors[1] if factors else "1",
                             summed=sorted({x for operand in axes for x in operand} - set(free))))
    consumers(rows, ["output", "weight"])
    return rows


def specialized():
    """Find hand-written operator boundaries, separate from queue internals."""
    patterns = [
        ("CASPT2.cc", r"pt2energy_\[istate\]\s*=", "energy", "shifted and unshifted Hylleraas"),
        ("CASPT2.cc", r"\(\*heff_\)\(.+?\)\s*=", "Heff", "all ordered state pairs"),
        ("CASPT2.cc", r"bool CASPT2::CASPT2::solve_lambda_batch_chunk\(", "lambda",
         "compare shared sources against direct target solves"),
        ("orthogonal_residual.h", r"void (?:eval_schur_\w+|recover_aibj|apply)\(", "residual",
         "check full equation, both exchange orientations, Schur on and off"),
        ("MSCASPT2.cc", r"void accumulate_den1_aibj_direct\(", "density", "compare generated Den1"),
        ("fast_density_deci.h", r"inline (?:void|bool) (?:scatter_G\d+|eval_\w+_fast|compute_heff_offdiag_via_deci3)\(",
         "density_deci", "compare generated density, deci and Heff at fixed states"),
        ("MSCASPT2_contract.cc", r"(?:csf_ci::(?:direct4::\w+|contract_canonical\w*)|void contract_ci_chunk)\(",
         "direct4_ci", "explicit RDM4, normal-order subtraction and CI derivatives"),
        ("MSCASPT2_shift.cc", r"void (?:fast_dshift_\w+|contract_\w+|scatter_\w+)\(",
         "shift", "compare dshift_contract reference and nonzero imaginary shift"),
        ("../../grad/cpcasscf.cc", r"CPCASSCF::(?:solve_batch|form_z_sigma(?:_batch)?)\(",
         "response", "test_z.py and true residual per target"),
    ]
    rows = []
    for name, pattern, family, check in patterns:
        path = (PT2 / name).resolve()
        for i, line in enumerate(path.read_text().splitlines(), 1):
            if re.search(pattern, line) and not line.lstrip().startswith("//"):
                rows.append(dict(family=family, source=loc(path, i), code=line.strip(),
                                 verify=check, review="Manual operator and lifetime audit required"))
    return rows


def inventory():
    queues = {}
    for prefix in ("CASPT2", "MSCASPT2", "SPCASPT2"):
        impl = dag.parse_task_impls(PT2, prefix)
        for path in sorted(PT2.glob(prefix + "_*q.cc")) + [PT2 / (prefix + "_gamma.cc")]:
            queues[path.stem.lower()] = generated(path, impl)
    for path in sorted(PT2.glob("auto_fused_*pt2_*.h")):
        queue = queues[path.stem[len("auto_fused_"):]]
        queue["fused"] = fused(path, queue)
    for path in sorted((PT2 / "generated_v2").glob("auto_v2_*pt2_*.h")):
        if "builder" in path.stem:
            continue
        queue = queues[path.stem[len("auto_v2_"):]]
        queue["v2"] = {key: v2_schedule(tables, sizes, queue)
                       for key, tables, sizes in v2_tables(path)}
    counts = Counter()
    for name, queue in queues.items():
        queue["reference"] = name + " generated tasks"
        queue["verify"] = ("Compare individual output blocks on fixed random inputs, diagonal and "
                           "off-diagonal branches, then run the Fulvene E/F/N reference")
        counts["generated_and_dispatch"] += len(queue["diagrams"])
        counts["integral_reads"] += sum(len(r.get("integrals", [])) for r in queue["diagrams"])
        counts["fused"] += len(queue.get("fused", []))
        for table in queue.get("v2", {}).values():
            counts["v2_including_alternatives"] += len(table["diagrams"])
    shift, wick, kernels = shifts(), direct_four(), specialized()
    counts.update(shift=len(shift), wick=len(wick), specialized_sites=len(kernels))
    return dict(schema=1, counts=dict(counts), legend={
        "coverage": "PT2 constructors, emitted tables and selected handwritten call sites, irrespective of runtime activation",
        "identifiers": "Local to a queue or v2 namespace. Source locations are relative to this checkout.",
        "generated": "c closed, x active, a virtual. Scale is a signed rational. Retain e0 powers and output factors.",
        "v2": "Free and summed entries give spaces by axis (0 closed, 1 active, 2 virtual). "
              "GEMM operand axes use i for output i and -1-i for reduction i. Guard bit = 2*diagonal + has_weight.",
        "consumers": "Conservative union across alternatives. Last reader is a unique task, a v2 step upper bound, "
                     "or null for ambiguous or unused values. Check dispatch and aliasing before any release.",
        "tiling": "Use stream outer/inner axes with recorded ownership. Other free axes are candidates only. "
                  "Complete all summed reductions, pair permutations and diagonal multiplicities before publishing.",
        "integrals": "Generated v2 tensor reads use two ordered pair factors. bx_candidate means a "
                     "complete pair is reduced. Check denominator coupling before using B-transpose times BX. "
                     "Use a panel for exchange and preserve permutations.",
        "verification": "Checks are recommendations. Static inspection does not certify numerical equivalence or memory bounds."
    }, queues=queues, imaginary_shift=shift, density_four=wick, specialized_sites=kernels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write JSON here instead of stdout")
    args = parser.parse_args()
    result = inventory()
    if args.output:
        with args.output.open("w") as out:
            json.dump(result, out, indent=2)
            out.write("\n")
        print(json.dumps(result["counts"], sort_keys=True))
    else:
        json.dump(result, sys.stdout, indent=2)
        print()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to enable structural checks")
    main()
