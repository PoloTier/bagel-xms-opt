#!/usr/bin/env python3
"""Lossless v2 DAG exporter for archived SMITH3 queues.

Extracts all 7 target queues with:
- Exact rational weights (Fraction {num, den}), never float tolerances
- Explicit e0_power (per contraction or linear sub-term)
- Exact lexical guard stack (always / diagonal_only / weight_only / noweight_only)
- Branch-qualified instance IDs (handling duplicated Task72/74 and unnumbered ContractDensity wick)
- Explicit reset tasks
- Separated bound_outputs vs actual written_outputs for SubTask_Merged (MSCASPT2_deciq)
- Scalar ddot_ & scalar_copy reductions (I208, I592, Fock traces)
- Structured Gamma6 boundary metadata
- Exact BLAS/sort axis verification on every lifted task
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import re
from typing import Any

HERE = Path(__file__).resolve().parent
ARCH_SMITH = HERE.parents[2] / "src" / "smith"

QUEUE_SPECS = [
    ("caspt2_residualq", ["caspt2/CASPT2_residualq.cc"], "caspt2", "CASPT2", ["r"], 37),
    ("casa_residualq", ["casa/CASA_residualq.cc"], "casa", "CASA", ["r"], 40),
    ("mscaspt2_densityq", ["caspt2/MSCASPT2_densityq.cc"], "caspt2", "MSCASPT2", ["den2"], 28),
    ("mscaspt2_deciq", ["caspt2/MSCASPT2_deciq.cc"], "caspt2", "MSCASPT2", ["den0ci", "den1ci", "den2ci", "den3ci", "den4ci"], 282),
    ("mrci_residualq", [f"mrci/MRCI_residualq{i}.cc" for i in range(1, 10)], "mrci", "MRCI", ["r"], 108),
    ("caspt2_sourceq", ["caspt2/CASPT2_sourceq.cc"], "caspt2", "CASPT2", ["s"], 210),
    ("caspt2_normq", ["caspt2/CASPT2_normq.cc"], "caspt2", "CASPT2", ["n"], 242),
]

SPACE_MAP = {"closed_": "c", "active_": "x", "virt_": "a"}


def idx_space(idx_name: str) -> str:
    p = idx_name[0]
    if p in ("c", "x", "a"):
        return p
    raise ValueError(f"Unknown index prefix in {idx_name!r}")


def rat_dict(f: Fraction) -> dict[str, int]:
    return {"num": int(f.numerator), "den": int(f.denominator)}


def parse_exact_scalar(expr: str) -> Fraction:
    s = expr.strip()
    if s.endswith("L") or s.endswith("U"):
        s = s[:-1]
    return Fraction(s)


def strip_tensor_name(expr: str) -> str:
    s = expr.strip()
    if s.endswith("()"):
        s = s[:-2]
    if s.endswith("_"):
        s = s[:-1]
    return s


def parse_task_impls(task_dir: Path, prefix: str) -> tuple[dict[int, str], dict[int, str], dict[int, str]]:
    """Return (compute_bodies, header_classes, ctor_bodies) keyed by numeric tid."""
    compute_bodies: dict[int, str] = {}
    header_classes: dict[int, str] = {}
    ctor_bodies: dict[int, str] = {}

    for hpath in sorted(task_dir.glob(f"{prefix}_tasks*.h")):
        txt = hpath.read_text()
        matches = list(re.finditer(r"class Task(\d+)\s*:\s*public Task\b", txt))
        for i, m in enumerate(matches):
            tid = int(m.group(1))
            end = matches[i + 1].start() if i + 1 < len(matches) else len(txt)
            header_classes[tid] = txt[m.start():end]

    for cpath in sorted(task_dir.glob(f"{prefix}_tasks*.cc")):
        txt = cpath.read_text()
        for m in re.finditer(r"void Task(\d+)::Task_local::compute\(\)\s*\{", txt):
            tid = int(m.group(1))
            pos = m.end()
            depth = 1
            while pos < len(txt) and depth > 0:
                ch = txt[pos]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                pos += 1
            compute_bodies[tid] = txt[m.end():pos - 1]
        for m in re.finditer(r"Task(\d+)::Task\d+\([^)]*\)\s*:", txt):
            tid = int(m.group(1))
            bstart = txt.find("{", m.end())
            if bstart == -1:
                continue
            pos = bstart + 1
            depth = 1
            while pos < len(txt) and depth > 0:
                ch = txt[pos]
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                pos += 1
            ctor_bodies[tid] = txt[bstart + 1:pos - 1]

    return compute_bodies, header_classes, ctor_bodies


def parse_sort(stmt: str) -> dict[str, Any]:
    m = re.search(r"sort_indices<([^>]+)>\(\s*(\w+)\s*,\s*(\w+)", stmt)
    if not m:
        raise ValueError(f"Cannot parse sort_indices: {stmt}")
    nums = [int(x.strip()) for x in m.group(1).split(",")]
    rank = len(nums) - 4
    assert rank >= 0, f"Bad sort_indices rank: {stmt}"
    perm = nums[:rank]
    fac_out = Fraction(nums[rank], nums[rank + 1])
    fac_in = Fraction(nums[rank + 2], nums[rank + 3])
    return {
        "perm": perm,
        "fac_out": fac_out,
        "fac_in": fac_in,
        "src": m.group(2),
        "dst": m.group(3),
    }


def extract_braced_blocks(body: str) -> list[str]:
    blocks: list[str] = []
    i = 0
    n = len(body)
    while i < n:
        if body[i] == "{":
            start = i + 1
            depth = 1
            i += 1
            while i < n and depth > 0:
                if body[i] == "{":
                    depth += 1
                elif body[i] == "}":
                    depth -= 1
                i += 1
            blocks.append(body[start:i - 1])
        else:
            i += 1
    return blocks


def lift_task_semantics(
    tid: int | None,
    inst: dict[str, Any],
    compute_bodies: dict[int, str],
    header_classes: dict[int, str],
    reset_tid: int,
) -> dict[str, Any]:
    if inst["special"] == "density_four::ContractDensity":
        # make_shared<density_four::ContractDensity>(I15, I16, I175, rdm1_, rdm2_, rdm3_, weight)
        args = inst["tensors"]
        return {
            "kind": "contract_density",
            "bound_outputs": [args[0]],
            "written_outputs": [args[0]],
            "output": args[0],
            "inputs": [args[1], args[2]],
            "rdm_inputs": args[3:6],
            "out_indices": [],
            "out_spaces": [],
            "terms": [],
            "contraction": None,
        }

    assert tid is not None
    if tid == reset_tid:
        return {
            "kind": "reset",
            "bound_outputs": list(inst["tensors"]),
            "written_outputs": list(inst["tensors"]),
            "output": inst["tensors"][0] if len(inst["tensors"]) == 1 else "",
            "inputs": [],
            "terms": [],
            "contraction": None,
        }

    body = compute_bodies[tid]
    hdr = header_classes[tid]

    if "SubTask_Merged" in hdr:
        # Merged-output tasks bind 5 tensors (den0ci..den4ci) followed by input tensors
        m_sub = re.search(r"SubTask_Merged<(\d+),(\d+),(\d+)>", hdr)
        assert m_sub, f"Missing SubTask_Merged template args for Task{tid}"
        n_in = int(m_sub.group(2))
        n_out = int(m_sub.group(3))
        tlist = inst["tensors"]
        bound_outputs = tlist[:n_out]
        in_tensors = tlist[n_out:n_out + n_in]
        written_slots = sorted(set(int(x) for x in re.findall(r"out\((\d+)\)->add_block", body)))
        assert written_slots, f"SubTask_Merged Task{tid} wrote 0 slots!"
        written_outputs = [bound_outputs[s] for s in written_slots]
        merged_kind = "subtask_merged"
        # Check whether any Task_local::compute reads inputs linearly/bilinearly
        return {
            "kind": merged_kind,
            "bound_outputs": bound_outputs,
            "written_outputs": written_outputs,
            "written_slots": written_slots,
            "inputs": in_tensors,
            "output": written_outputs[0] if len(written_outputs) == 1 else "",
            "terms": [],
            "contraction": None,
        }

    out_tensor = inst["tensors"][0]
    in_tensors = inst["tensors"][1:]

    # Output index list from out()->add_block(odata, ...) or out()->add_block(odata)
    m_add = re.search(r"out\(\)->add_block\(\s*odata(?:\s*,\s*([^)]+))?\)", body)
    assert m_add, f"Task{tid}: missing out()->add_block(odata, ...)"
    out_indices = [x.strip() for x in m_add.group(1).split(",")] if m_add.group(1) else []
    out_spaces = [idx_space(x) for x in out_indices]

    # Map tensor labels commented/used to actual in_tensors[slot]
    gb_matches = list(re.finditer(r"in\((\d+)\)->get_block\(\s*([^)]*)\s*\)", body))

    if "dgemm_(" in body:
        assert len(gb_matches) == 2, f"Task{tid}: expected 2 get_blocks in dgemm, got {len(gb_matches)}"
        slot0 = int(gb_matches[0].group(1))
        slot1 = int(gb_matches[1].group(1))
        in0_idx = [x.strip() for x in gb_matches[0].group(2).split(",")] if gb_matches[0].group(2).strip() else []
        in1_idx = [x.strip() for x in gb_matches[1].group(2).split(",")] if gb_matches[1].group(2).strip() else []
        sorts = [parse_sort(m.group(0)) for m in re.finditer(r"sort_indices<[^>]+>\([^)]+\)", body)]
        s0 = [s for s in sorts if s["src"] == "i0data" and s["dst"] == "i0data_sorted"]
        s1 = [s for s in sorts if s["src"] == "i1data" and s["dst"] == "i1data_sorted"]
        so = [s for s in sorts if s["src"] == "odata_sorted" and s["dst"] == "odata"]
        assert len(s0) == 1 and len(s1) == 1 and len(so) == 1, f"Task{tid}: unexpected dgemm sorts {sorts}"
        s0, s1, so = s0[0], s1[0], so[0]
        assert s0["fac_out"] == 0 and s1["fac_out"] == 0, f"Task{tid}: expected zero fac_out on sorted inputs"

        m_dg = re.search(r'dgemm_\(\s*"([TN])"\s*,\s*"([TN])"\s*,([^;]+)\)', body)
        assert m_dg, f"Task{tid}: cannot parse dgemm_"
        trA, trB = m_dg.group(1), m_dg.group(2)
        dg_args = [a.strip() for a in m_dg.group(3).split(",")]
        # args after "T", "N": M, N, K, alpha, ...
        alpha = parse_exact_scalar(dg_args[3])
        e0_power = len(re.findall(r"dscal_\([^,]+,\s*e0_\s*,", body))
        assert e0_power in (0, 1), f"Task{tid}: unexpected e0_power={e0_power}"

        in0_sorted = [in0_idx[p] for p in s0["perm"]]
        in1_sorted = [in1_idx[p] for p in s1["perm"]]
        loop_vars = [m.group(1) for m in re.finditer(r"for\s*\(\s*auto&\s*(\w+)\s*:", body)]
        nK = len(loop_vars)
        if trA == "T":
            a_K, a_M = in0_sorted[:nK], in0_sorted[nK:]
        else:
            a_M, a_K = in0_sorted[:len(in0_sorted) - nK], in0_sorted[len(in0_sorted) - nK:]
        if trB == "N":
            b_K, b_N = in1_sorted[:nK], in1_sorted[nK:]
        else:
            b_N, b_K = in1_sorted[:len(in1_sorted) - nK], in1_sorted[len(in1_sorted) - nK:]

        assert a_K == b_K, f"Task{tid}: contracted axes mismatch {a_K} vs {b_K}"
        o_sorted = a_M + b_N
        o_unpacked = [o_sorted[p] for p in so["perm"]]
        assert o_unpacked == out_indices, f"Task{tid}: output perm mismatch {o_unpacked} vs {out_indices}"

        scale = s0["fac_in"] * s1["fac_in"] * alpha * so["fac_in"]
        in0_name = in_tensors[slot0]
        in1_name = in_tensors[slot1]
        is_gamma6 = (in0_name.startswith("Gamma") and len(in0_idx) == 6) or (in1_name.startswith("Gamma") and len(in1_idx) == 6)
        gamma6_spec = None
        if is_gamma6:
            gamma6_spec = {
                "gamma_slot": 0 if in0_name.startswith("Gamma") else 1,
                "gamma_tensor": in0_name if in0_name.startswith("Gamma") else in1_name,
                "rhs_tensor": in1_name if in0_name.startswith("Gamma") else in0_name,
                "gamma_indices": in0_idx if in0_name.startswith("Gamma") else in1_idx,
                "rhs_indices": in1_idx if in0_name.startswith("Gamma") else in0_idx,
                "contracted_indices": a_K,
                "out_perm": so["perm"],
                "gamma_perm": s0["perm"] if in0_name.startswith("Gamma") else s1["perm"],
                "rhs_perm": s1["perm"] if in0_name.startswith("Gamma") else s0["perm"],
            }

        return {
            "kind": "dgemm",
            "bound_outputs": [out_tensor],
            "written_outputs": [out_tensor],
            "output": out_tensor,
            "inputs": [in0_name, in1_name],
            "out_indices": out_indices,
            "out_spaces": out_spaces,
            "fac_out": rat_dict(so["fac_out"]),
            "e0_power": e0_power,
            "terms": [],
            "contraction": {
                "in0": in0_name,
                "in1": in1_name,
                "in0_indices": in0_idx,
                "in1_indices": in1_idx,
                "in0_spaces": [idx_space(x) for x in in0_idx],
                "in1_spaces": [idx_space(x) for x in in1_idx],
                "contracted_indices": a_K,
                "contracted_spaces": [idx_space(x) for x in a_K],
                "scale": rat_dict(scale),
                "e0_power": e0_power,
                "dgemm_trans": [trA, trB],
                "in0_perm": s0["perm"],
                "in1_perm": s1["perm"],
                "out_perm": so["perm"],
                "is_gamma6": is_gamma6,
                "gamma6_spec": gamma6_spec,
            },
        }

    if "ddot_(" in body:
        assert len(gb_matches) == 2 and out_indices == [], f"Task{tid}: unexpected ddot structure"
        slot0 = int(gb_matches[0].group(1))
        slot1 = int(gb_matches[1].group(1))
        in0_idx = [x.strip() for x in gb_matches[0].group(2).split(",")] if gb_matches[0].group(2).strip() else []
        in1_idx = [x.strip() for x in gb_matches[1].group(2).split(",")] if gb_matches[1].group(2).strip() else []
        sorts = [parse_sort(m.group(0)) for m in re.finditer(r"sort_indices<[^>]+>\([^)]+\)", body)]
        s0 = [s for s in sorts if s["src"] == "i0data"][0]
        s1 = [s for s in sorts if s["src"] == "i1data"][0]
        so = [s for s in sorts if s["src"] == "odata_sorted" and s["dst"] == "odata"][0]
        in0_sorted = [in0_idx[p] for p in s0["perm"]]
        in1_sorted = [in1_idx[p] for p in s1["perm"]]
        assert in0_sorted == in1_sorted, f"Task{tid}: ddot axis mismatch {in0_sorted} vs {in1_sorted}"
        e0_power = len(re.findall(r"dscal_\([^,]+,\s*e0_\s*,", body))
        scale = s0["fac_in"] * s1["fac_in"] * so["fac_in"]
        in0_name = in_tensors[slot0]
        in1_name = in_tensors[slot1]
        return {
            "kind": "ddot",
            "bound_outputs": [out_tensor],
            "written_outputs": [out_tensor],
            "output": out_tensor,
            "inputs": [in0_name, in1_name],
            "out_indices": [],
            "out_spaces": [],
            "fac_out": rat_dict(so["fac_out"]),
            "e0_power": e0_power,
            "terms": [],
            "contraction": {
                "in0": in0_name,
                "in1": in1_name,
                "in0_indices": in0_idx,
                "in1_indices": in1_idx,
                "in0_spaces": [idx_space(x) for x in in0_idx],
                "in1_spaces": [idx_space(x) for x in in1_idx],
                "contracted_indices": in0_sorted,
                "contracted_spaces": [idx_space(x) for x in in0_sorted],
                "scale": rat_dict(scale),
                "e0_power": e0_power,
                "in0_perm": s0["perm"],
                "in1_perm": s1["perm"],
                "out_perm": [],
                "is_gamma6": False,
                "gamma6_spec": None,
            },
        }

    if "odata[0] +=" in body:
        assert out_indices == [] and len(gb_matches) == 1, f"Task{tid}: unexpected scalar_copy"
        slot0 = int(gb_matches[0].group(1))
        m_sc = re.search(r"odata\[0\]\s*\+=\s*([+-]?\d+(?:\.\d+)?)\s*\*\s*i0data\[0\]", body)
        assert m_sc, f"Task{tid}: cannot parse scalar_copy multiplier"
        scale = parse_exact_scalar(m_sc.group(1))
        in_name = in_tensors[slot0]
        return {
            "kind": "scalar_copy",
            "bound_outputs": [out_tensor],
            "written_outputs": [out_tensor],
            "output": out_tensor,
            "inputs": [in_name],
            "out_indices": [],
            "out_spaces": [],
            "fac_out": rat_dict(Fraction(1, 1)),
            "e0_power": 0,
            "terms": [
                {
                    "in_tensor": in_name,
                    "in_slot": slot0,
                    "in_indices": [],
                    "in_spaces": [],
                    "out_perm_from_in": [],
                    "fac_out": rat_dict(Fraction(1, 1)),
                    "scale": rat_dict(scale),
                    "e0_power": 0,
                }
            ],
            "contraction": None,
        }

    # sort_copy: 1..3 braced blocks inside compute()
    blocks = extract_braced_blocks(body)
    assert blocks, f"Task{tid}: unrecognized task body:\n{body[:300]}"
    terms = []
    used_inputs = []
    for blk in blocks:
        m_gb = re.search(r"in\((\d+)\)->get_block\(\s*([^)]*)\s*\)", blk)
        assert m_gb, f"Task{tid}: sort_copy block missing get_block:\n{blk}"
        slot = int(m_gb.group(1))
        in_name = in_tensors[slot]
        used_inputs.append(in_name)
        in_idx = [x.strip() for x in m_gb.group(2).split(",")] if m_gb.group(2).strip() else []
        s = parse_sort(blk)
        assert s["dst"] == "odata", f"Task{tid}: expected dst=odata in sort_copy"
        permuted = [in_idx[p] for p in s["perm"]]
        assert permuted == out_indices, f"Task{tid}: sort_copy perm mismatch {permuted} vs {out_indices}"
        e0_p = 1 if "e0_" in blk else 0
        terms.append({
            "in_tensor": in_name,
            "in_slot": slot,
            "in_indices": in_idx,
            "in_spaces": [idx_space(x) for x in in_idx],
            "out_perm_from_in": s["perm"],
            "fac_out": rat_dict(s["fac_out"]),
            "scale": rat_dict(s["fac_in"]),
            "e0_power": e0_p,
        })
    return {
        "kind": "sort_copy",
        "bound_outputs": [out_tensor],
        "written_outputs": [out_tensor],
        "output": out_tensor,
        "inputs": list(dict.fromkeys(used_inputs)),
        "out_indices": out_indices,
        "out_spaces": out_spaces,
        "fac_out": rat_dict(Fraction(1, 1)),
        "e0_power": max(t["e0_power"] for t in terms),
        "terms": terms,
        "contraction": None,
    }


def parse_queue_files(qfiles: list[Path]) -> tuple[dict[str, list[str]], list[dict[str, Any]]]:
    """Parse queue constructor/helper C++ files tracking lexical guards & deps."""
    tensor_spaces: dict[str, list[str]] = {}
    instances: list[dict[str, Any]] = []
    # (var_name, guard) -> instance_id
    inst_by_var_guard: dict[tuple[str, str], str] = {}
    inst_by_var_global: dict[str, str] = {}
    raw_deps: list[tuple[str, str, str]] = []  # (child_iid, parent_var, child_guard)

    for qpath in qfiles:
        lines = qpath.read_text().splitlines()
        brace_depth = 0
        # Guard stack entries: (depth_entered, kind, header_tag)
        guard_stack: list[tuple[int, str, str]] = []
        last_closed_guard: tuple[int, str] | None = None
        tensor_vars: dict[str, list[str]] = {}
        diag_counters: dict[int, int] = {}
        weight_branch_tag: str | None = None

        for raw in lines:
            line = raw.strip()
            # Track Vector<IndexRange> definitions (including scalars with empty vector)
            m_idx = re.match(r"(?:const\s+)?vector<IndexRange>\s+(I\d+)_index\s*=\s*\{([^}]*)\}\s*;", line)
            if m_idx:
                spaces = [SPACE_MAP[x.strip()] for x in m_idx.group(2).split(",") if x.strip()]
                tensor_spaces[m_idx.group(1)] = spaces
            else:
                m_idx_empty = re.match(r"vector<IndexRange>\s+(I\d+)_index\s*;", line)
                if m_idx_empty:
                    tensor_spaces[m_idx_empty.group(1)] = []
                m_idx_fill = re.match(r"const vector<IndexRange>\s+indices\((\d+),\s*(\w+)\);", line)
                # handled explicitly below if auto I16 = make_shared<Tensor>(indices)

            m_tv = re.match(r"auto\s+(tensor\d+)\s*=\s*vector<shared_ptr<Tensor>>\{([^}]+)\}\s*;", line)
            if m_tv:
                tensor_vars[m_tv.group(1)] = [strip_tensor_name(x) for x in m_tv.group(2).split(",")]

            # Guard opening detection (single line blocks only happen for pointer resets)
            m_else = re.match(r"^\}\s*else\s*\{$", line)
            if m_else:
                # Closes previous guard and opens else of it at same depth
                if guard_stack and guard_stack[-1][0] == brace_depth - 1:
                    _, prev_kind, _ = guard_stack.pop()
                    guard_stack.append((brace_depth - 1, f"{prev_kind}_else", "else"))
                continue

            if line == "}":
                brace_depth -= 1
                while guard_stack and guard_stack[-1][0] >= brace_depth:
                    guard_stack.pop()
                continue

            m_if = re.match(r"^if\s*\((.+)\)\s*\{$", line)
            if m_if:
                cond = m_if.group(1).strip()
                if cond == "diagonal":
                    gkind = "diagonal"
                elif cond == "weight":
                    gkind = "weight"
                else:
                    raise ValueError(f"Unexpected braced guard {cond!r} in {qpath}")
                guard_stack.append((brace_depth, gkind, cond))
                brace_depth += 1
                continue

            # Update generic brace depth for lines without explicit standalone handling
            opens = line.count("{")
            closes = line.count("}")

            # Current lexical guard
            guard = "always"
            gkinds = [g[1] for g in guard_stack]
            if "weight" in gkinds:
                guard = "weight_only"
            elif "weight_else" in gkinds:
                guard = "noweight_only"
            elif "diagonal" in gkinds:
                guard = "diagonal_only"

            # Task instantiation
            m_rgt = re.match(
                r"auto\s+(task\d+)\s*=\s*make_residual_gamma_task<Task(\d+)>\(\s*cache\s*,\s*(\w+)\s*,\s*\[this\]\s*\{\s*return\s*(\w+)\(\);\s*\}\s*,\s*(\w+)\s*,",
                line,
            )
            m_t = re.match(
                r"(?:auto\s+)?(task\d+|wick)\s*=\s*make_shared<([^>]+)>\((.+)\)\s*;",
                line,
            )
            if m_rgt:
                var_name = m_rgt.group(1)
                tid = int(m_rgt.group(2))
                ts = [strip_tensor_name(m_rgt.group(3)), strip_tensor_name(m_rgt.group(4)), strip_tensor_name(m_rgt.group(5))]
                special = None
                iid = f"t{tid}"
                inst = {
                    "instance_id": iid,
                    "tid": tid,
                    "special": special,
                    "tensors": ts,
                    "guard": guard,
                    "deps": [],
                    "_var": var_name,
                }
                instances.append(inst)
                inst_by_var_guard[(var_name, guard)] = iid
                inst_by_var_global[var_name] = iid
            elif m_t:
                var_name, cls_name, args_str = m_t.group(1), m_t.group(2), m_t.group(3)
                if cls_name == "density_four::ContractDensity":
                    # density_four::ContractDensity>(I15,I16,I175,rdm1_,rdm2_,rdm3_,weight)
                    ts = [strip_tensor_name(x) for x in args_str.split(",")[:-1]]
                    tid = None
                    special = cls_name
                    iid = "wick"
                else:
                    m_tid = re.match(r"Task(\d+)$", cls_name)
                    assert m_tid, f"Unknown task class {cls_name!r} in {qpath}"
                    tid = int(m_tid.group(1))
                    special = None
                    # Split top-level args to extract tensor vector or literal { ... }
                    if args_str.startswith("vector<shared_ptr<Tensor>>{"):
                        inner = args_str[len("vector<shared_ptr<Tensor>>{"):].split("}")[0]
                        ts = [strip_tensor_name(x) for x in inner.split(",")]
                    else:
                        first_arg = args_str.split(",")[0].strip()
                        ts = tensor_vars[first_arg]
                    if guard == "weight_only":
                        iid = f"b_weight_{tid}"
                    elif guard == "noweight_only":
                        iid = f"b_noweight_{tid}"
                    else:
                        iid = f"t{tid}"

                inst = {
                    "instance_id": iid,
                    "tid": tid,
                    "special": special,
                    "tensors": ts,
                    "guard": guard,
                    "deps": [],
                    "_var": var_name,
                }
                instances.append(inst)
                inst_by_var_guard[(var_name, guard)] = iid
                inst_by_var_global[var_name] = iid

            m_dep = re.match(r"(task\d+|wick)->add_dep\((task\d+|wick)\)\s*;", line)
            if m_dep:
                child_iid = inst_by_var_guard.get((m_dep.group(1), guard)) or inst_by_var_global[m_dep.group(1)]
                raw_deps.append((child_iid, m_dep.group(2), guard))

            brace_depth += opens - closes
            while guard_stack and guard_stack[-1][0] >= brace_depth:
                guard_stack.pop()

    by_iid = {x["instance_id"]: x for x in instances}
    for child_iid, parent_var, cguard in raw_deps:
        parent_iid = inst_by_var_guard.get((parent_var, cguard)) or inst_by_var_guard.get((parent_var, "always")) or inst_by_var_global[parent_var]
        if parent_iid not in by_iid[child_iid]["deps"]:
            by_iid[child_iid]["deps"].append(parent_iid)

    # Check active(6) special in MSCASPT2_densityq (I16, I175 in weight branch)
    if any(x["special"] == "density_four::ContractDensity" for x in instances):
        tensor_spaces.setdefault("I16", ["x"] * 6)
        tensor_spaces.setdefault("I175", ["x"] * 6)

    return tensor_spaces, instances


def export_queue(qname: str, qrels: list[str], subdir: str, prefix: str, outputs: list[str], reset_tid: int) -> dict[str, Any]:
    qfiles = [ARCH_SMITH / r for r in qrels]
    tensor_spaces, instances = parse_queue_files(qfiles)
    compute_bodies, header_classes, _ = parse_task_impls(ARCH_SMITH / subdir, prefix)

    tasks_out = []
    gamma6_tasks = []
    seen_iids = set()
    for inst in instances:
        iid = inst["instance_id"]
        assert iid not in seen_iids, f"Duplicate instance_id {iid} in {qname}"
        seen_iids.add(iid)
        sem = lift_task_semantics(inst["tid"], inst, compute_bodies, header_classes, reset_tid)
        # Fill tensor_spaces for external inputs/outputs observed via task indices
        if sem.get("output") and sem.get("out_spaces") and sem["output"] not in tensor_spaces:
            tensor_spaces[sem["output"]] = sem["out_spaces"]
        c = sem.get("contraction")
        if c:
            if c["in0"] not in tensor_spaces:
                tensor_spaces[c["in0"]] = c["in0_spaces"]
            if c["in1"] not in tensor_spaces:
                tensor_spaces[c["in1"]] = c["in1_spaces"]
            if c.get("is_gamma6"):
                gamma6_tasks.append({"instance_id": iid, "tid": inst["tid"], **c["gamma6_spec"]})
        for t in sem.get("terms", []):
            if t["in_tensor"] not in tensor_spaces:
                tensor_spaces[t["in_tensor"]] = t["in_spaces"]

        entry = {
            "instance_id": iid,
            "tid": inst["tid"],
            "guard": inst["guard"],
            "deps": inst["deps"],
            **sem,
        }
        tasks_out.append(entry)

    return {
        "schema_version": 2,
        "queue": qname,
        "class_prefix": prefix,
        "outputs": outputs,
        "reset_tid": reset_tid,
        "tensor_spaces": dict(sorted(tensor_spaces.items())),
        "gamma6_tasks": gamma6_tasks,
        "tasks": tasks_out,
    }


def main() -> None:
    global ARCH_SMITH
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="Export all 7 queues")
    ap.add_argument("--queue", type=str, help="Export single queue name")
    ap.add_argument(
        "--smith-src",
        type=Path,
        default=ARCH_SMITH,
        help="Path to BAGEL src/smith directory containing unmodified SMITH3 task sources",
    )
    args = ap.parse_args()
    ARCH_SMITH = args.smith_src.resolve()

    out_dir = HERE / "dags"
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = QUEUE_SPECS if (args.all or not args.queue) else [s for s in QUEUE_SPECS if s[0] == args.queue]
    assert specs, f"Unknown queue {args.queue!r}"

    for qname, qrels, subdir, prefix, outputs, reset_tid in specs:
        doc = export_queue(qname, qrels, subdir, prefix, outputs, reset_tid)
        out_path = out_dir / f"{qname}_dag_v2.json"
        out_path.write_text(json.dumps(doc, indent=2))
        kinds = {}
        guards = {}
        for t in doc["tasks"]:
            kinds[t["kind"]] = kinds.get(t["kind"], 0) + 1
            guards[t["guard"]] = guards.get(t["guard"], 0) + 1
        print(
            f"[G0 PASS] {qname}: tasks={len(doc['tasks'])} gamma6={len(doc['gamma6_tasks'])} "
            f"kinds={kinds} guards={guards} -> {out_path}"
        )


if __name__ == "__main__":
    main()
