#!/usr/bin/env python3
"""Gate G2 dense tensor oracle for sequant_smith_opt_v2.

Verifies ALL 7 SMITH3 queues (<queue>_dag_v2.json vs <queue>_v2_plan.json) across:
  - Distinct nonsymmetric orbital dimensions (2, 3, 4) and (3, 2, 5)
  - diag_fock in {False, True} (with non-diagonal f1_xx and mixed blocks)
  - diagonal in {False, True}
  - reset in {False, True}
  - e0 in {0.0, 0.37, -1.25}
  - has_weight in {False, True}
  - pair_k40 in {False, True}
  - All primary outputs, rank-0 scalars, and OpaqueBoundary input tensors
  - 4 negative controls (perm swap, guard flip, k_eig drop, diag_fock on non-diag f1)
"""
from __future__ import annotations

import copy
import itertools
import json
import math
import random
import sys
import time
from collections import defaultdict, deque
from pathlib import Path


def topo_tasks(tasks: list[dict]) -> list[dict]:
    by_id = {t["instance_id"]: t for t in tasks}
    indeg = {t["instance_id"]: 0 for t in tasks}
    rev = {t["instance_id"]: [] for t in tasks}
    for t in tasks:
        tid = t["instance_id"]
        for dep in t.get("deps", []):
            if dep in by_id:
                indeg[tid] += 1
                rev[dep].append(tid)
    q = deque(t["instance_id"] for t in tasks if indeg[t["instance_id"]] == 0)
    out = []
    while q:
        u = q.popleft()
        out.append(by_id[u])
        for w in rev[u]:
            indeg[w] -= 1
            if indeg[w] == 0:
                q.append(w)
    assert len(out) == len(tasks), "Cycle in raw DAG deps"
    return out

HERE = Path(__file__).resolve().parent
DAGS_DIR = HERE / "dags"
PLANS_DIR = HERE / "plans"

ALL_QUEUES = [
    "caspt2_residualq",
    "casa_residualq",
    "mscaspt2_densityq",
    "mscaspt2_deciq",
    "mrci_residualq",
    "caspt2_sourceq",
    "caspt2_normq",
]


def parse_rat(obj) -> float:
    return float(obj["num"]) / float(obj["den"])


def guard_active(guard: str, diagonal: bool, has_weight: bool) -> bool:
    if guard == "always":
        return True
    if guard == "diagonal_only":
        return diagonal
    if guard == "weight_only":
        return has_weight
    if guard == "noweight_only":
        return not has_weight
    if guard == "diag_and_weight":
        return diagonal and has_weight
    if guard == "diag_and_noweight":
        return diagonal and (not has_weight)
    raise ValueError(f"Unknown guard: {guard}")


def ov_has_active_term(ov: dict, diagonal: bool, has_weight: bool) -> bool:
    if not ov["is_linear_comb"]:
        return True
    return any(guard_active(lt["guard"], diagonal, has_weight) for lt in ov["terms"])


class DenseTensor:
    __slots__ = ("spaces", "shape", "strides", "data")

    def __init__(self, spaces: tuple[str, ...], dims: dict[str, int], data: list[float] | None = None):
        self.spaces = tuple(spaces)
        self.shape = tuple(dims[s] for s in self.spaces)
        st = []
        acc = 1
        for d in reversed(self.shape):
            st.append(acc)
            acc *= d
        self.strides = tuple(reversed(st))
        if data is None:
            self.data = [0.0] * acc
        else:
            assert len(data) == acc
            self.data = list(data)

    @classmethod
    def random(cls, spaces: tuple[str, ...], dims: dict[str, int], rng: random.Random) -> "DenseTensor":
        sz = 1
        for s in spaces:
            sz *= dims[s]
        return cls(spaces, dims, [rng.gauss(0.0, 1.0) for _ in range(sz)])

    def copy(self) -> "DenseTensor":
        return DenseTensor(self.spaces, {s: d for s, d in zip(self.spaces, self.shape)}, self.data)

    def zero(self) -> None:
        self.data = [0.0] * len(self.data)

    def max_abs(self) -> float:
        return max((abs(x) for x in self.data), default=0.0)

    def max_abs_diff(self, other: "DenseTensor") -> float:
        assert self.shape == other.shape, f"shape mismatch {self.shape} vs {other.shape}"
        return max((abs(a - b) for a, b in zip(self.data, other.data)), default=0.0)


def build_mock_env(dag: dict, dims: dict[str, int], diag_fock: bool, rng: random.Random):
    eig_map = {
        "c": [rng.gauss(0.0, 1.0) for _ in range(dims["c"])],
        "x": [rng.gauss(0.0, 1.0) for _ in range(dims["x"])],
        "a": [rng.gauss(0.0, 1.0) for _ in range(dims["a"])],
    }

    ext_sectors: dict[tuple[str, tuple[str, ...]], DenseTensor] = {}

    def get_ext(name: str, spaces: tuple[str, ...]) -> DenseTensor:
        key = (name, tuple(spaces))
        if key in ext_sectors:
            return ext_sectors[key]
        if name == "f1" and len(spaces) == 2:
            t = DenseTensor(spaces, dims)
            n0, n1 = dims[spaces[0]], dims[spaces[1]]
            if diag_fock and spaces[0] == spaces[1] and spaces[0] in ("c", "a"):
                ev = eig_map[spaces[0]]
                for i in range(n0):
                    t.data[i * n1 + i] = ev[i]
            else:
                for i in range(len(t.data)):
                    t.data[i] = rng.gauss(0.0, 1.0)
            ext_sectors[key] = t
            return t
        t = DenseTensor.random(spaces, dims, rng)
        ext_sectors[key] = t
        return t

    # Seed f1 across all 9 pairs deterministically
    for s0 in ("c", "x", "a"):
        for s1 in ("c", "x", "a"):
            get_ext("f1", (s0, s1))

    # Pre-seed outputs & all external task inputs
    tspaces = dag["tensor_spaces"]
    written_tensors = set(dag["outputs"])
    for tk in dag["tasks"]:
        if tk.get("output"):
            written_tensors.add(tk["output"])
        for wo in tk.get("written_outputs", []):
            written_tensors.add(wo)

    output_sector_spaces: dict[str, set[tuple[str, ...]]] = defaultdict(set)
    for out_name in dag["outputs"]:
        if out_name in tspaces:
            output_sector_spaces[out_name].add(tuple(tspaces[out_name]))
    for tk in dag["tasks"]:
        out_nm = tk.get("output", "")
        if out_nm in output_sector_spaces or out_nm in dag["outputs"]:
            if tk["kind"] in ("sort_copy", "scalar_copy", "dgemm", "ddot", "contract_density"):
                sp = tuple(tk.get("out_spaces", []))
                output_sector_spaces[out_nm].add(sp)
            elif tk["kind"] == "reset" and out_nm in tspaces:
                output_sector_spaces[out_nm].add(tuple(tspaces[out_nm]))
        for wo in tk.get("written_outputs", []):
            if wo in dag["outputs"]:
                if wo in tspaces:
                    output_sector_spaces[wo].add(tuple(tspaces[wo]))
                else:
                    output_sector_spaces[wo].add(())

    init_outputs: dict[str, list[tuple[tuple[str, ...], DenseTensor]]] = defaultdict(list)
    for out_name in dag["outputs"]:
        sps = sorted(output_sector_spaces[out_name]) if output_sector_spaces[out_name] else [()]
        for sp in sps:
            init_outputs[out_name].append((sp, DenseTensor.random(sp, dims, rng)))

    # Collect all external reads referenced in tasks
    for tk in dag["tasks"]:
        k = tk["kind"]
        if k in ("sort_copy", "scalar_copy"):
            for tm in tk["terms"]:
                in_nm = tm["in_tensor"]
                if in_nm not in written_tensors:
                    get_ext(in_nm, tuple(tm["in_spaces"]))
        elif k in ("dgemm", "ddot"):
            c = tk["contraction"]
            if c["in0"] not in written_tensors:
                get_ext(c["in0"], tuple(c["in0_spaces"]))
            if c["in1"] not in written_tensors:
                get_ext(c["in1"], tuple(c["in1_spaces"]))
        elif k == "subtask_merged":
            for inp in tk["inputs"]:
                if inp not in written_tensors and inp in tspaces:
                    get_ext(inp, tuple(tspaces[inp]))

    return ext_sectors, init_outputs, eig_map


def src_spaces_for_perm(out_sp: tuple[str, ...], perm: list[int]) -> tuple[str, ...]:
    sp = [""] * len(out_sp)
    for i, p in enumerate(perm):
        sp[p] = out_sp[i]
    return tuple(sp)


def dense_add_linear(dst: DenseTensor, src: DenseTensor, perm: tuple[int, ...],
                     weight_fn, coords_to_eigs: bool = True) -> None:
    R = len(dst.shape)
    src_data = src.data
    dst_data = dst.data
    assert dst.shape == src.shape or tuple(src.shape[p] for p in perm) == dst.shape, f"shape mismatch dst={dst.spaces}/{dst.shape} vs src={src.spaces}/{src.shape} perm={perm}"
    if R == 0:
        dst_data[0] += weight_fn(()) * src_data[0]
        return
    mapped_strides = tuple(src.strides[p] for p in perm)
    k = 0
    for oc in itertools.product(*(range(d) for d in dst.shape)):
        pos = 0
        for c, st in zip(oc, mapped_strides):
            pos += c * st
        dst_data[k] += weight_fn(oc) * src_data[pos]
        k += 1


def dense_contract(a: DenseTensor, a_axes: list[int],
                   b: DenseTensor, b_axes: list[int],
                   out_spaces: tuple[str, ...], k_spaces: tuple[str, ...],
                   dims: dict[str, int],
                   k_eig_fn=None) -> DenseTensor:
    out = DenseTensor(out_spaces, dims)
    R = len(out_spaces)
    K = len(k_spaces)
    a_out_st = [0] * R
    a_k_st = [0] * K
    for ax, st in zip(a_axes, a.strides):
        if ax >= 0:
            a_out_st[ax] += st
        else:
            a_k_st[-1 - ax] += st
    b_out_st = [0] * R
    b_k_st = [0] * K
    for ax, st in zip(b_axes, b.strides):
        if ax >= 0:
            b_out_st[ax] += st
        else:
            b_k_st[-1 - ax] += st

    con_pairs = []
    if K > 0:
        for kc in itertools.product(*(range(dims[s]) for s in k_spaces)):
            ap = sum(c * s for c, s in zip(kc, a_k_st))
            bp = sum(c * s for c, s in zip(kc, b_k_st))
            kw = k_eig_fn(kc) if k_eig_fn is not None else 1.0
            con_pairs.append((ap, bp, kw))
    else:
        con_pairs.append((0, 0, 1.0))

    ad = a.data
    bd = b.data
    od = out.data
    if R > 0:
        pos = 0
        for oc in itertools.product(*(range(d) for d in out.shape)):
            ab = sum(c * s for c, s in zip(oc, a_out_st))
            bb = sum(c * s for c, s in zip(oc, b_out_st))
            acc = 0.0
            for ap, bp, kw in con_pairs:
                acc += kw * ad[ab + ap] * bd[bb + bp]
            od[pos] = acc
            pos += 1
    else:
        acc = 0.0
        for ap, bp, kw in con_pairs:
            acc += kw * ad[ap] * bd[bp]
        od[0] = acc
    return out


def eval_weight_expr(w_list: list[dict], e0: float, eig_map: dict[str, list[float]],
                     coords: tuple[int, ...], scalar_env: dict[str, float]) -> float:
    acc = 0.0
    for m in w_list:
        prod = float(m["num"]) / float(m["den"])
        for a in m["atoms"]:
            k = a["kind"]
            if k == "e0":
                prod *= e0
            elif k == "eig":
                prod *= eig_map[a["space"]][coords[a["id"]]]
            elif k == "scalar":
                prod *= scalar_env[a["tensor"]]
            else:
                raise ValueError(f"Unknown atom kind {k}")
        acc += prod
    return acc


def apply_mock_wick(in0: DenseTensor, in1: DenseTensor, dims: dict[str, int]) -> DenseTensor:
    out = DenseTensor(("x", "x"), dims)
    nx = dims["x"]
    # Deterministic bilinear function of ALL elements in in0 (I16) and in1 (I175)
    s0 = sum((i + 1.0) * 0.013 * v for i, v in enumerate(in0.data))
    s1 = sum((j + 1.0) * 0.017 * v for j, v in enumerate(in1.data))
    for i in range(nx):
        for j in range(nx):
            out.data[i * nx + j] = (0.3 + 0.1 * i - 0.07 * j) * s0 + (0.2 - 0.05 * i + 0.11 * j) * s1
    return out


def apply_mock_subtask_merged(orig_tid: int, inputs: list[DenseTensor],
                              written_outputs: list[str],
                              out_env: dict[str, DenseTensor]) -> None:
    seed_scale = 0.011 * ((orig_tid % 97) + 1)
    comb = 0.0
    for idx, inp in enumerate(inputs):
        w = seed_scale * (idx + 1.7)
        for p, v in enumerate(inp.data):
            comb += w * math.sin(0.1 * (p + 1) + idx) * v
    for oname in written_outputs:
        dt = out_env[oname]
        for p in range(len(dt.data)):
            dt.data[p] += comb * (0.5 + 0.03 * ((p + orig_tid) % 13))


def eval_raw_dag(dag: dict, ext_sectors: dict, init_outputs: dict, eig_map: dict,
                 dims: dict[str, int], diagonal: bool, reset: bool, e0: float,
                 has_weight: bool):
    # Separate env storing sectors by (name, spaces) and non-sector tensors by name
    env: dict[str, DenseTensor] = {}
    sector_env: dict[tuple[str, tuple[str, ...]], DenseTensor] = {}
    for k, v in ext_sectors.items():
        sector_env[k] = v.copy()
        if k[0] not in ("f1",):
            env[k[0]] = sector_env[k]

    tspaces = dag["tensor_spaces"]
    for out_nm in dag["outputs"]:
        for sp, dt in init_outputs[out_nm]:
            cp = DenseTensor(sp, dims) if reset else dt.copy()
            sector_env[(out_nm, sp)] = cp
            env[out_nm] = cp

    def lookup(name: str, spaces: tuple[str, ...]) -> DenseTensor:
        if (name, spaces) in sector_env:
            return sector_env[(name, spaces)]
        if name in env and env[name].spaces == spaces:
            return env[name]
        raise KeyError(f"Missing tensor {(name, spaces)}")

    def ensure_out(name: str, spaces: tuple[str, ...]) -> DenseTensor:
        if (name, spaces) in sector_env:
            return sector_env[(name, spaces)]
        if name in env and env[name].spaces == spaces:
            return env[name]
        t = DenseTensor(spaces, dims)
        sector_env[(name, spaces)] = t
        if name not in dag["outputs"]:
            env[name] = t
        return t

    written_intermediates = set()
    for tk in dag["tasks"]:
        if tk.get("output") and tk["output"] not in dag["outputs"]:
            written_intermediates.add(tk["output"])
        for wo in tk.get("written_outputs", []):
            if wo not in dag["outputs"]:
                written_intermediates.add(wo)
    for nm, sp_list in tspaces.items():
        if nm in written_intermediates and (nm, tuple(sp_list)) not in ext_sectors:
            sp = tuple(sp_list)
            t = DenseTensor(sp, dims)
            env[nm] = t
            sector_env[(nm, sp)] = t

    opaque_records = []

    for tk in topo_tasks(dag["tasks"]):
        if not guard_active(tk["guard"], diagonal, has_weight):
            continue
        k = tk["kind"]
        if k == "reset":
            continue
        if k in ("sort_copy", "scalar_copy"):
            out_sp = tuple(tk["out_spaces"])
            dst = ensure_out(tk["output"], out_sp)
            for tm in tk["terms"]:
                src = lookup(tm["in_tensor"], tuple(tm["in_spaces"]))
                sc = parse_rat(tm["scale"]) * (e0 ** int(tm["e0_power"]))
                perm = tuple(tm["out_perm_from_in"])
                dense_add_linear(dst, src, perm, lambda _oc, s=sc: s)
        elif k == "dgemm":
            out_sp = tuple(tk["out_spaces"])
            dst = ensure_out(tk["output"], out_sp)
            c = tk["contraction"]
            sp0 = tuple(c["in0_spaces"])
            sp1 = tuple(c["in1_spaces"])
            t0 = lookup(c["in0"], sp0)
            t1 = lookup(c["in1"], sp1)
            sc = parse_rat(c["scale"]) * (e0 ** int(c["e0_power"]))
            if not sp0 or not sp1:
                sval = t0.data[0] if not sp0 else t1.data[0]
                src = t1 if not sp0 else t0
                s_idx = c["in1_indices"] if not sp0 else c["in0_indices"]
                o_idx = tk["out_indices"]
                perm = tuple(s_idx.index(ix) for ix in o_idx)
                dense_add_linear(dst, src, perm, lambda _oc, v=sc * sval: v)
            else:
                # Build dense contraction directly via index names
                idx0 = c["in0_indices"]
                idx1 = c["in1_indices"]
                oidx = tk["out_indices"]
                amap = {ix: i for i, ix in enumerate(oidx)}
                k_sp = []
                def map_ax(ix, sp):
                    if ix in amap:
                        return amap[ix]
                    tag = -1 - len(k_sp)
                    k_sp.append(sp)
                    amap[ix] = tag
                    return tag
                a_ax = [map_ax(ix, s) for ix, s in zip(idx0, sp0)]
                b_ax = [map_ax(ix, s) for ix, s in zip(idx1, sp1)]
                prod = dense_contract(t0, a_ax, t1, b_ax, out_sp, tuple(k_sp), dims)
                dense_add_linear(dst, prod, tuple(range(len(out_sp))), lambda _oc, v=sc: v)
        elif k == "ddot":
            dst = ensure_out(tk["output"], ())
            c = tk["contraction"]
            sp0 = tuple(c["in0_spaces"])
            sp1 = tuple(c["in1_spaces"])
            t0 = lookup(c["in0"], sp0)
            t1 = lookup(c["in1"], sp1)
            sc = parse_rat(c["scale"]) * (e0 ** int(c["e0_power"]))
            idx0 = c["in0_indices"]
            idx1 = c["in1_indices"]
            kmap = {}
            k_sp = []
            def get_k(ix, sp):
                if ix in kmap:
                    return kmap[ix]
                tag = -1 - len(k_sp)
                k_sp.append(sp)
                kmap[ix] = tag
                return tag
            a_ax = [get_k(ix, s) for ix, s in zip(idx0, sp0)]
            b_ax = [get_k(ix, s) for ix, s in zip(idx1, sp1)]
            prod = dense_contract(t0, a_ax, t1, b_ax, (), tuple(k_sp), dims)
            dst.data[0] += sc * prod.data[0]
        elif k == "contract_density":
            inps = [lookup(nm, ("x", "x", "x", "x", "x", "x")) for nm in tk["inputs"]]
            opaque_records.append((tk["instance_id"], [x.copy() for x in inps]))
            res = apply_mock_wick(inps[0], inps[1], dims)
            dst = ensure_out(tk["output"], tuple(res.spaces))
            dense_add_linear(dst, res, (0, 1), lambda _oc: 1.0)
        elif k == "subtask_merged":
            inps = [lookup(nm, tuple(tspaces[nm]) if nm in tspaces else ("c", "x"))
                    if nm != "f1" else lookup("f1", ("x", "x"))
                    for nm in tk["inputs"]]
            opaque_records.append((tk["tid"], [x.copy() for x in inps]))
            apply_mock_subtask_merged(tk["tid"], inps, tk["written_outputs"], env)
        else:
            raise ValueError(f"Unknown raw task kind {k}")

    outputs = {}
    out_set = set(dag["outputs"])
    for (nm, sp), val in sector_env.items():
        if nm in out_set:
            outputs[(nm, sp)] = val
    return outputs, opaque_records


def eval_v2_plan(plan_mode: dict, dag: dict, ext_sectors: dict, init_outputs: dict,
                 eig_map: dict, dims: dict[str, int], diagonal: bool, reset: bool,
                 e0: float, has_weight: bool, pair_k40: bool, use_streaming: bool = True):
    slots: dict[str, DenseTensor] = {}
    sector_slots: dict[tuple[str, tuple[str, ...]], DenseTensor] = {}
    scalar_env: dict[str, float] = {}

    for (nm, sp), val in ext_sectors.items():
        cp = val.copy()
        sector_slots[(nm, sp)] = cp
        if nm != "f1":
            slots[nm] = cp
            if not sp:
                scalar_env[nm] = cp.data[0]

    temp_name_by_id: dict[int, str] = {}
    for td in plan_mode["temps"]:
        nm = td["name"]
        if nm.startswith("t_"):
            parts = nm.split("_", 2)
            if parts[1].isdigit():
                temp_name_by_id[int(parts[1])] = nm

    scalar_ext_order = []
    scalar_ext_set = {nm for (nm, sp) in ext_sectors if not sp}
    for tk in dag["tasks"]:
        c = tk.get("contraction") or {}
        for fld in ("in0", "in1"):
            nm = c.get(fld)
            if nm in scalar_ext_set and nm not in scalar_ext_order:
                scalar_ext_order.append(nm)
    scalar_atom_ids_ext = set()

    def scan_weight_scalar_ids(w_list):
        for m in w_list:
            for a in m["atoms"]:
                if a["kind"] == "scalar" and a["id"] not in temp_name_by_id:
                    scalar_atom_ids_ext.add(a["id"])

    def scan_step_scalars(st):
        if "gemm" in st:
            g = st["gemm"]
            scan_weight_scalar_ids(g["outer_weight"])
            for t in g["opA"]["terms"] + g["opB"]["terms"]:
                scan_weight_scalar_ids(t["weight"])
        elif "linear" in st:
            for t in st["linear"]["terms"]:
                scan_weight_scalar_ids(t["weight"])
        elif "ddot" in st:
            scan_weight_scalar_ids(st["ddot"]["outer_weight"])
            for t in st["ddot"]["opA"]["terms"] + st["ddot"]["opB"]["terms"]:
                scan_weight_scalar_ids(t["weight"])
        elif "paired" in st:
            ps = st["paired"]
            for g in ps["half_gemms"] + ps["full_gemms"]:
                scan_weight_scalar_ids(g["outer_weight"])
                for t in g["opA"]["terms"] + g["opB"]["terms"]:
                    scan_weight_scalar_ids(t["weight"])
            for t in ps["half_linear"] + ps["full_linear"]:
                scan_weight_scalar_ids(t["weight"])
        elif "streaming_chain" in st:
            sc = st["streaming_chain"]
            for pr in sc["producers"]:
                if pr["kind"] == "gemm":
                    g = pr["gemm"]
                    scan_weight_scalar_ids(g["outer_weight"])
                    for t in g["opA"]["terms"] + g["opB"]["terms"]:
                        scan_weight_scalar_ids(t["weight"])
                else:
                    for t in pr["linear"]["terms"]:
                        scan_weight_scalar_ids(t["weight"])
            for sk in sc["sinks"]:
                if sk["kind"] == "gemm":
                    g = sk["gemm"]
                    scan_weight_scalar_ids(g["outer_weight"])
                    for t in g["opA"]["terms"] + g["opB"]["terms"]:
                        scan_weight_scalar_ids(t["weight"])
                else:
                    scan_weight_scalar_ids(sk["linear_term"]["weight"])
            for fb in sc["fallback_steps"]:
                scan_step_scalars(fb)

    for st in plan_mode["steps"]:
        scan_step_scalars(st)

    ext_id_to_name = {aid: nm for aid, nm in zip(sorted(scalar_atom_ids_ext), scalar_ext_order)}

    def bind_weight_scalars(w_list: list[dict]) -> None:
        for m in w_list:
            for a in m["atoms"]:
                if a["kind"] == "scalar" and "tensor" not in a:
                    aid = a["id"]
                    if aid in temp_name_by_id:
                        a["tensor"] = temp_name_by_id[aid]
                    elif aid in ext_id_to_name:
                        a["tensor"] = ext_id_to_name[aid]
                    else:
                        raise KeyError(f"Unmapped scalar atom id {aid}")

    tspaces = dag["tensor_spaces"]
    for out_nm in dag["outputs"]:
        for sp, dt in init_outputs[out_nm]:
            cp = DenseTensor(sp, dims) if reset else dt.copy()
            sector_slots[(out_nm, sp)] = cp
            slots[out_nm] = cp
            if not sp:
                scalar_env[out_nm] = cp.data[0]

    def lookup(name: str, spaces: tuple[str, ...]) -> DenseTensor:
        if (name, spaces) in sector_slots:
            return sector_slots[(name, spaces)]
        if name in slots and slots[name].spaces == spaces:
            return slots[name]
        raise KeyError(f"v2 plan missing {(name, spaces)}")

    def build_ov(ov: dict, axes_tags: list[int], k_spaces: list[str],
                 out_spaces: list[str]) -> tuple[DenseTensor, list[int]]:
        ov_sp = tuple(ov["spaces"])
        if not ov["is_linear_comb"]:
            return lookup(ov["direct_tensor"], ov_sp), list(axes_tags)
        acc = DenseTensor(ov_sp, dims)
        for lt in ov["terms"]:
            if not guard_active(lt["guard"], diagonal, has_weight):
                continue
            src = lookup(lt["tensor"], src_spaces_for_perm(ov_sp, lt["perm"]))
            w_list = copy.deepcopy(lt["weight"])
            bind_weight_scalars(w_list)
            dense_add_linear(acc, src, tuple(lt["perm"]),
                             lambda oc, wl=w_list: eval_weight_expr(wl, e0, eig_map, oc, scalar_env))
        return acc, list(axes_tags)

    def run_gemm(g: dict, target_name: str):
        if not guard_active(g["guard"], diagonal, has_weight):
            return
        if not ov_has_active_term(g["opA"], diagonal, has_weight) or not ov_has_active_term(g["opB"], diagonal, has_weight):
            return
        out_sp = tuple(g["out_spaces"])
        k_sp = tuple(g["k_spaces"])
        # Reorder k_spaces back to tag coords via k_order: k_sp_by_tag[k_order[ki]] = k_sp[ki]
        K = len(k_sp)
        k_sp_by_tag = [""] * K
        for ki, ko in enumerate(g["k_order"]):
            k_sp_by_tag[ko] = k_sp[ki]

        tA, axA = build_ov(g["opA"], g["opA_axes"], k_sp_by_tag, list(out_sp))
        tB, axB = build_ov(g["opB"], g["opB_axes"], k_sp_by_tag, list(out_sp))

        k_eig_map = {}
        for ke in g["k_eigs"]:
            orig_k = g["k_order"][ke["k_idx"]]
            k_eig_map[orig_k] = eig_map[ke["space"]]

        def k_fn(kc):
            w = 1.0
            for ok, vec in k_eig_map.items():
                w *= vec[kc[ok]]
            return w

        prod = dense_contract(tA, axA, tB, axB, out_sp, tuple(k_sp_by_tag), dims, k_fn if k_eig_map else None)
        dst = lookup(target_name, out_sp)
        ow = copy.deepcopy(g["outer_weight"])
        bind_weight_scalars(ow)
        dense_add_linear(dst, prod, tuple(range(len(out_sp))),
                         lambda oc, wl=ow: eval_weight_expr(wl, e0, eig_map, oc, scalar_env))

    def run_linear(ls: dict, target_name: str):
        out_sp = tuple(ls["out_spaces"])
        dst = lookup(target_name, out_sp)
        for lt in ls["terms"]:
            if not guard_active(lt["guard"], diagonal, has_weight):
                continue
            src = lookup(lt["tensor"], src_spaces_for_perm(out_sp, lt["perm"]))
            wl = copy.deepcopy(lt["weight"])
            bind_weight_scalars(wl)
            dense_add_linear(dst, src, tuple(lt["perm"]),
                             lambda oc, w=wl: eval_weight_expr(w, e0, eig_map, oc, scalar_env))
        if not out_sp:
            scalar_env[target_name] = dst.data[0]

    opaque_records = []

    def exec_step(s: dict):
        k = s["kind"]
        if k == "alloc_temp":
            td = next(x for x in plan_mode["temps"] if x["name"] == s["target_name"])
            sp = tuple(td["spaces"])
            t = DenseTensor(sp, dims)
            slots[td["name"]] = t
            sector_slots[(td["name"], sp)] = t
            if not sp:
                scalar_env[td["name"]] = 0.0
        elif k == "free_temp":
            td = next((x for x in plan_mode["temps"] if x["name"] == s["target_name"]), None)
            if td is not None:
                sector_slots.pop((td["name"], tuple(td["spaces"])), None)
            slots.pop(s["target_name"], None)
        elif k == "gemm":
            run_gemm(s["gemm"], s["target_name"])
        elif k == "linear_loop":
            run_linear(s["linear"], s["target_name"])
        elif k == "scalar_ddot":
            dd = s["ddot"]
            if not guard_active(dd["guard"], diagonal, has_weight):
                return
            if not ov_has_active_term(dd["opA"], diagonal, has_weight):
                return
            if (not dd["is_unary_trace"]) and (not ov_has_active_term(dd["opB"], diagonal, has_weight)):
                return
            k_sp = tuple(dd["k_spaces"])
            K = len(k_sp)
            if not dd["is_unary_trace"]:
                axA = [0] * len(dd["opA"]["spaces"])
                axB = [0] * len(dd["opB"]["spaces"])
                for ki, p in enumerate(dd["opA_perm_to_k"]):
                    axA[p] = -1 - ki
                for ki, p in enumerate(dd["opB_perm_to_k"]):
                    axB[p] = -1 - ki
                tA, _ = build_ov(dd["opA"], axA, list(k_sp), [])
                tB, _ = build_ov(dd["opB"], axB, list(k_sp), [])
                k_eig_map = {ke["k_idx"]: eig_map[ke["space"]] for ke in dd["k_eigs"]}
                def k_fn(kc):
                    w = 1.0
                    for ok, vec in k_eig_map.items():
                        w *= vec[kc[ok]]
                    return w
                prod = dense_contract(tA, axA, tB, axB, (), k_sp, dims, k_fn if k_eig_map else None)
                val = prod.data[0]
            else:
                axA = [-1 - k for k in dd["opA_perm_to_k"]]
                tA, _ = build_ov(dd["opA"], axA, list(k_sp), [])
                ones = DenseTensor(k_sp, dims, [1.0] * (1 if not k_sp else math.prod(dims[x] for x in k_sp)))
                axB = [-1 - ki for ki in range(K)]
                k_eig_map = {ke["k_idx"]: eig_map[ke["space"]] for ke in dd["k_eigs"]}
                prod = dense_contract(tA, axA, ones, axB, (), k_sp, dims,
                                      (lambda kc: math.prod(vec[kc[ok]] for ok, vec in k_eig_map.items())) if k_eig_map else None)
                val = prod.data[0]
            dw = copy.deepcopy(dd["outer_weight"])
            bind_weight_scalars(dw)
            w = eval_weight_expr(dw, e0, eig_map, (), scalar_env)
            dst = lookup(s["target_name"], ())
            dst.data[0] += w * val
            scalar_env[s["target_name"]] = dst.data[0]
        elif k == "paired_sector":
            ps = s["paired"]
            if not pair_k40:
                for fg in ps["full_gemms"]:
                    run_gemm(fg, s["target_name"])
                if ps["full_linear"]:
                    run_linear({"out_spaces": ps["out_spaces"], "terms": ps["full_linear"]}, s["target_name"])
            else:
                out_sp = tuple(ps["out_spaces"])
                half = DenseTensor(out_sp, dims)
                half_nm = "__pair_half__"
                sector_slots[(half_nm, out_sp)] = half
                slots[half_nm] = half
                for hg in ps["half_gemms"]:
                    run_gemm(hg, half_nm)
                if ps["half_linear"]:
                    run_linear({"out_spaces": ps["out_spaces"], "terms": ps["half_linear"]}, half_nm)
                dst = lookup(s["target_name"], out_sp)
                dense_add_linear(dst, half, (0, 1, 2, 3), lambda _oc: 1.0)
                dense_add_linear(dst, half, tuple(ps["pair_perm"]), lambda _oc: 1.0)
                del sector_slots[(half_nm, out_sp)]
                del slots[half_nm]
        elif k == "opaque_exec":
            op = s["opaque"]
            if not guard_active(op["guard"], diagonal, has_weight):
                return
            if op["op_kind"] == "contract_density":
                inps = [lookup(nm, ("x", "x", "x", "x", "x", "x")) for nm in op["inputs"]]
                opaque_records.append((op["instance_id"], [x.copy() for x in inps]))
                res = apply_mock_wick(inps[0], inps[1], dims)
                dst = lookup(op["out_target"], tuple(res.spaces))
                dense_add_linear(dst, res, (0, 1), lambda _oc: 1.0)
            elif op["op_kind"] == "subtask_merged":
                inps = [
                    lookup("f1", ("x", "x")) if nm == "f1" else slots[nm]
                    for nm in op["inputs"]
                ]
                opaque_records.append((op["orig_tid"], [x.copy() for x in inps]))
                apply_mock_subtask_merged(op["orig_tid"], inps, op["written_outputs"], slots)
            else:
                raise ValueError(f"Unknown opaque op_kind {op['op_kind']}")
        elif k == "streaming_chain":
            sc = s["streaming_chain"]
            if not use_streaming:
                for fb in sc["fallback_steps"]:
                    exec_step(fb)
                return
            tnm = sc["temp_name"]
            tsp = tuple(sc["temp_spaces"])
            slab = DenseTensor(tsp, dims)
            slots[tnm] = slab
            sector_slots[(tnm, tsp)] = slab
            for pr in sc["producers"]:
                if pr["kind"] == "gemm":
                    run_gemm(pr["gemm"], tnm)
                else:
                    run_linear(pr["linear"], tnm)
            for sk in sc["sinks"]:
                if sk["kind"] == "gemm":
                    run_gemm(sk["gemm"], sk["target_name"])
                else:
                    run_linear({"out_spaces": sk["target_spaces"], "terms": [sk["linear_term"]]}, sk["target_name"])
            del sector_slots[(tnm, tsp)]
            del slots[tnm]
        else:
            raise ValueError(f"Unknown step kind {k}")

    for s in plan_mode["steps"]:
        exec_step(s)

    outputs = {}
    out_set = set(dag["outputs"])
    for (nm, sp), val in sector_slots.items():
        if nm in out_set:
            outputs[(nm, sp)] = val
    return outputs, opaque_records


def compare_results(ref_out, ref_opq, plan_out, plan_opq) -> float:
    max_err = 0.0
    assert set(ref_out.keys()) == set(plan_out.keys()), f"Output sector keys mismatch: {ref_out.keys()} vs {plan_out.keys()}"
    for k in ref_out:
        r = ref_out[k]
        p = plan_out[k]
        err = r.max_abs_diff(p)
        tol = 1e-12 + 1e-12 * r.max_abs()
        assert err <= tol, f"Output {k} err={err:.3e} > tol={tol:.3e}"
        max_err = max(max_err, err)

    assert len(ref_opq) == len(plan_opq), f"Opaque call count mismatch: {len(ref_opq)} vs {len(plan_opq)}"
    r_sorted = sorted(ref_opq, key=lambda x: str(x[0]))
    p_sorted = sorted(plan_opq, key=lambda x: str(x[0]))
    for (rk, rins), (pk, pins) in zip(r_sorted, p_sorted):
        assert rk == pk and len(rins) == len(pins), f"Opaque key mismatch {rk} vs {pk}"
        for r_t, p_t in zip(rins, pins):
            err = r_t.max_abs_diff(p_t)
            tol = 1e-12 + 1e-12 * r_t.max_abs()
            assert err <= tol, f"Opaque {rk} input err={err:.3e} > tol={tol:.3e}"
            max_err = max(max_err, err)
    return max_err


def run_negative_controls() -> None:
    dag = json.loads((DAGS_DIR / "caspt2_residualq_dag_v2.json").read_text())
    plan = json.loads((PLANS_DIR / "caspt2_residualq_v2_plan.json").read_text())
    dims = {"c": 2, "x": 3, "a": 4}
    rng = random.Random(20261213)
    ext_d, init_o, eig_d = build_mock_env(dag, dims, diag_fock=True, rng=rng)
    ref_out, ref_opq = eval_raw_dag(dag, ext_d, init_o, eig_d, dims, diagonal=True, reset=True, e0=-1.25, has_weight=False)

    # 1. Neg control: swap two perm entries with identical space types (same sector, wrong transpose)
    p_perm = copy.deepcopy(plan["diag_fock"])
    swapped = False
    for s in p_perm["steps"]:
        if "gemm" in s and s["gemm"]["opA"]["is_linear_comb"]:
            sp = s["gemm"]["opA"]["spaces"]
            lt = s["gemm"]["opA"]["terms"][0]
            for i in range(len(sp)):
                for j in range(i + 1, len(sp)):
                    if sp[i] == sp[j] and lt["perm"][i] != lt["perm"][j]:
                        lt["perm"][i], lt["perm"][j] = lt["perm"][j], lt["perm"][i]
                        swapped = True
                        break
                if swapped:
                    break
            if swapped:
                break
    assert swapped
    po, popq = eval_v2_plan(p_perm, dag, ext_d, init_o, eig_d, dims, True, True, -1.25, False, False)
    try:
        compare_results(ref_out, ref_opq, po, popq)
        raise RuntimeError("Neg control 1 (perm swap) was NOT caught!")
    except AssertionError:
        print("  [NEG 1 PASS] Swapped perm entry caught")

    # 2. Neg control: flip guard bit (on mscaspt2_densityq weight_only -> noweight_only)
    d_dag = json.loads((DAGS_DIR / "mscaspt2_densityq_dag_v2.json").read_text())
    d_plan = json.loads((PLANS_DIR / "mscaspt2_densityq_v2_plan.json").read_text())
    ext_w, init_w, eig_w = build_mock_env(d_dag, dims, diag_fock=True, rng=random.Random(77))
    ref_w, ref_wopq = eval_raw_dag(d_dag, ext_w, init_w, eig_w, dims, diagonal=True, reset=True, e0=0.37, has_weight=True)
    p_guard = copy.deepcopy(d_plan["diag_fock"])
    flipped = False
    for s in p_guard["steps"]:
        if "opaque" in s and s["opaque"]["guard"] == "weight_only":
            s["opaque"]["guard"] = "noweight_only"
            flipped = True
            break
    assert flipped
    po, popq = eval_v2_plan(p_guard, d_dag, ext_w, init_w, eig_w, dims, True, True, 0.37, True, False)
    try:
        compare_results(ref_w, ref_wopq, po, popq)
        raise RuntimeError("Neg control 2 (guard flip) was NOT caught!")
    except AssertionError:
        print("  [NEG 2 PASS] Flipped guard caught")

    # 3. Neg control: drop k_eig (on mscaspt2_deciq diag_fock)
    deci_dag = json.loads((DAGS_DIR / "mscaspt2_deciq_dag_v2.json").read_text())
    deci_plan = json.loads((PLANS_DIR / "mscaspt2_deciq_v2_plan.json").read_text())
    ext_deci, init_deci, eig_deci = build_mock_env(deci_dag, dims, diag_fock=True, rng=random.Random(88))
    ref_deci, ref_deci_opq = eval_raw_dag(deci_dag, ext_deci, init_deci, eig_deci, dims, True, True, 0.0, False)
    p_keig = copy.deepcopy(deci_plan["diag_fock"])
    dropped = False
    for s in p_keig["steps"]:
        if "gemm" in s and s["gemm"]["k_eigs"]:
            s["gemm"]["k_eigs"].pop()
            dropped = True
            break
    assert dropped
    po, popq = eval_v2_plan(p_keig, deci_dag, ext_deci, init_deci, eig_deci, dims, True, True, 0.0, False, False)
    try:
        compare_results(ref_deci, ref_deci_opq, po, popq)
        raise RuntimeError("Neg control 3 (k_eig drop) was NOT caught!")
    except AssertionError:
        print("  [NEG 3 PASS] Dropped k_eig caught")

    # 4. Neg control: run diag_fock plan on non-diagonal f1_cc / f1_aa
    ext_nd, init_nd, eig_nd = build_mock_env(dag, dims, diag_fock=False, rng=random.Random(99))
    ref_nd, ref_ndopq = eval_raw_dag(dag, ext_nd, init_nd, eig_nd, dims, diagonal=True, reset=True, e0=-1.25, has_weight=False)
    po, popq = eval_v2_plan(plan["diag_fock"], dag, ext_nd, init_nd, eig_nd, dims, True, True, -1.25, False, False)
    try:
        compare_results(ref_nd, ref_ndopq, po, popq)
        raise RuntimeError("Neg control 4 (diag plan on general f1) was NOT caught!")
    except AssertionError:
        print("  [NEG 4 PASS] diag_fock plan on non-diagonal f1 caught")


    # 5. Neg control: drop a StreamingChain sink (catches missing sink / wrong stream plan)
    if any(s["kind"] == "streaming_chain" for s in plan["diag_fock"]["steps"]):
        p_st = copy.deepcopy(plan["diag_fock"])
        for s in p_st["steps"]:
            if s["kind"] == "streaming_chain":
                s["streaming_chain"]["sinks"].pop()
                break
        po, popq = eval_v2_plan(p_st, dag, ext_d, init_o, eig_d, dims, True, True, -1.25, False, False, use_streaming=True)
        try:
            compare_results(ref_out, ref_opq, po, popq)
            raise RuntimeError("Neg control 5 (dropped streaming sink) was NOT caught!")
        except AssertionError:
            print("  [NEG 5 PASS] Dropped streaming sink caught")


def main() -> int:
    t_start = time.time()
    rng = random.Random(123456)
    shape_cases = [
        {"c": 2, "x": 3, "a": 4},
        {"c": 3, "x": 2, "a": 5},
    ]

    for qname in ALL_QUEUES:
        dag = json.loads((DAGS_DIR / f"{qname}_dag_v2.json").read_text())
        plan = json.loads((PLANS_DIR / f"{qname}_v2_plan.json").read_text())
        has_pair = any(s["kind"] == "paired_sector" for s in plan["diag_fock"]["steps"])
        has_stream = any(
            s["kind"] == "streaming_chain"
            for mk in ("diag_fock", "general")
            for s in plan[mk]["steps"]
        )
        pair_opts = [False, True] if has_pair else [False]
        stream_opts = [False, True] if has_stream else [True]
        weight_opts = [False, True] if "densityq" in qname else [False]

        q_max_err = 0.0
        n_cases = 0
        # Sweep all combinations carefully (keep mrci fast on full mode matrix + distinct shapes)
        dims_list = shape_cases
        e0_list = [0.0, 0.37, -1.25] if qname != "mrci_residualq" else [0.0, -1.25]

        for dims in dims_list:
            for diag_fock in (False, True):
                mode_key = "diag_fock" if diag_fock else "general"
                ext_sectors, init_outputs, eig_map = build_mock_env(dag, dims, diag_fock, rng)
                for diagonal in (False, True):
                    for reset in (False, True):
                        for e0 in e0_list:
                            for hw in weight_opts:
                                ref_out, ref_opq = eval_raw_dag(
                                    dag, ext_sectors, init_outputs, eig_map, dims,
                                    diagonal=diagonal, reset=reset, e0=e0, has_weight=hw)
                                for pk40 in pair_opts:
                                    for use_st in stream_opts:
                                        plan_out, plan_opq = eval_v2_plan(
                                            plan[mode_key], dag, ext_sectors, init_outputs, eig_map, dims,
                                            diagonal=diagonal, reset=reset, e0=e0, has_weight=hw, pair_k40=pk40,
                                            use_streaming=use_st)
                                        err = compare_results(ref_out, ref_opq, plan_out, plan_opq)
                                        q_max_err = max(q_max_err, err)
                                        n_cases += 1

        print(f"[G2 PASS] {qname:20s}: {n_cases:3d} cases, max_abs_err={q_max_err:.3e}")

    print("Running negative controls...")
    run_negative_controls()
    print(f"Gate G2 ALL PASSED in {time.time() - t_start:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

