"""Generate real singlet full-CAS excitation tables in BAGEL determinant order.

BGCSF01 uses little-endian numbers. Six uint64 fields follow the eight-byte
magic: norb, nalpha, nbeta, ndet, ncsf and nnz of the excitations. Two CSR
matrices follow, U^T and the vertical stack of E_pq in BAGEL order p+norb*q
(p creates, q annihilates). Each stores row pointers (uint64), column indices
(uint32) and real coefficients (float64).
"""
import argparse
from collections import defaultdict
from functools import lru_cache
from itertools import accumulate, combinations, product
from math import comb, sqrt
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import numpy as np
from scipy import sparse


HEADER = struct.Struct("<8s6Q")
MAGIC = b"BGCSF01\n"


@lru_cache(maxsize=None)
def spin_couplings(nsingle):
    """Genealogical spin coupling in the ordering of the CSF replay checks."""
    assignments = [spins for spins in product((-1, 1), repeat=nsingle) if sum(spins) == 0]
    paths = [spins for spins in assignments if min(accumulate(spins, initial=0)) >= 0]
    matrix = np.empty((len(assignments), len(paths)))
    for row, spins in enumerate(assignments):
        for col, path in enumerate(paths):
            j = m = 0  # twice the intermediate spin and its projection
            coeff = 1.0
            for spin, step in zip(spins, path):
                if step == 1:
                    coeff *= sqrt((j + spin * m + 2) / (2 * (j + 1)))
                else:
                    coeff *= -spin * sqrt((j - spin * m) / (2 * (j + 1)))
                if coeff == 0.0:
                    break
                j += step
                m += spin
            matrix[row, col] = coeff
    return matrix


def singlet_transform(strings, norb):
    """Sparse determinant-to-CSF projection; no dense full-CAS transform."""
    blocks = defaultdict(list)
    for a, alpha in enumerate(strings):
        for b, beta in enumerate(strings):
            singles = alpha ^ beta
            spins = tuple(1 if (alpha >> i) & 1 else -1 for i in range(norb) if (singles >> i) & 1)
            # Change from orbital-interleaved to alpha-then-beta creator order.
            inversions = sum((beta & ((1 << i) - 1)).bit_count() for i in range(norb) if (alpha >> i) & 1)
            blocks[singles, alpha & beta].append((spins, a * len(strings) + b, (-1) ** inversions))
    rows, cols, values = [], [], []
    offset = 0
    for (singles, _), members in sorted(blocks.items()):
        _, det_rows, phases = zip(*sorted(members))
        coupling = spin_couplings(singles.bit_count())
        det, csf = np.nonzero(coupling)
        rows.append(offset + csf)
        cols.append(np.asarray(det_rows)[det])
        values.append(np.asarray(phases)[det] * coupling[det, csf])
        offset += coupling.shape[1]
    return sparse.csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(offset, len(strings) ** 2))


def string_excitation(strings, rank, p, q):
    destination, source, signs = [], [], []
    for i, mask in enumerate(strings):
        if not (mask >> q) & 1:
            continue
        hole = mask ^ (1 << q)
        if (hole >> p) & 1:
            continue
        parity = ((mask & ((1 << q) - 1)).bit_count() + (hole & ((1 << p) - 1)).bit_count()) % 2
        destination.append(rank[hole | (1 << p)])
        source.append(i)
        signs.append(1.0 if parity == 0 else -1.0)
    return sparse.csr_matrix((signs, (destination, source)), shape=(len(strings), len(strings)))


def build_operators(norb, nalpha, nbeta):
    if norb < 1 or not 0 <= nalpha == nbeta <= norb:
        raise ValueError("real singlet, full CAS requires norb >= 1 and 0 <= nalpha == nbeta <= norb")
    if comb(norb, nalpha) ** 2 > 2**32:
        raise ValueError("determinant column index exceeds BGCSF01 uint32 range")
    # BAGEL's FCI strings use colex rank, with beta varying fastest.
    strings = sorted(sum(1 << i for i in occupied) for occupied in combinations(range(norb), nalpha))
    rank = {mask: i for i, mask in enumerate(strings)}
    projection = singlet_transform(strings, norb)
    expansion = projection.T.tocsr()
    identity = sparse.eye(len(strings), format="csr")
    tables = {}
    for q in range(norb):
        for p in range(q, norb):
            single = string_excitation(strings, rank, p, q)
            both = sparse.kron(single, identity, format="csr") + sparse.kron(identity, single, format="csr")
            operator = (projection @ both @ expansion).tocsr()
            # Algebraically zero Clebsch-Gordan sums acquire roundoff.
            operator.data[np.abs(operator.data) <= 64 * np.finfo(float).eps] = 0.0
            operator.eliminate_zeros()
            operator.sort_indices()
            tables[p, q] = operator
            if p != q:
                tables[q, p] = operator.T.tocsr()
    return projection, sparse.vstack([tables[p, q] for q in range(norb) for p in range(norb)], format="csr")


def write_tables(path, norb, nalpha, nbeta):
    projection, operators = build_operators(norb, nalpha, nbeta)
    ncsf, ndet = projection.shape
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Place staging on the output filesystem so replacement is atomic. The
    # published file receives the same umask as a regular generator output.
    with TemporaryDirectory(dir=path.parent) as staging:
        temp_path = Path(staging) / "tables"
        with temp_path.open("wb") as stream:
            stream.write(HEADER.pack(MAGIC, norb, nalpha, nbeta, ndet, ncsf, operators.nnz))
            for matrix in (projection, operators):
                np.asarray(matrix.indptr, dtype="<u8").tofile(stream)
                np.asarray(matrix.indices, dtype="<u4").tofile(stream)
                np.asarray(matrix.data, dtype="<f8").tofile(stream)
        temp_path.replace(path)
    return ndet, ncsf, operators.nnz


def run(args):
    try:
        ndet, ncsf, nnz = write_tables(args.out, args.norb, args.nalpha, args.nbeta)
    except ValueError as error:
        raise SystemExit(str(error)) from error
def main():
    parser = argparse.ArgumentParser(
        description="Generate real singlet full-CAS BGCSF01 excitation table for BAGEL."
    )
    parser.add_argument("--norb", type=int, required=True, help="Number of active orbitals")
    parser.add_argument("--nelec", type=int, default=None, help="Total active electrons (even, sets nalpha=nbeta=nelec//2)")
    parser.add_argument("--nalpha", type=int, default=None, help="Number of alpha electrons")
    parser.add_argument("--nbeta", type=int, default=None, help="Number of beta electrons")
    parser.add_argument("--out", "-o", type=Path, required=True, help="Output .bgcsf file path")
    args = parser.parse_args()
    if args.nelec is not None:
        if args.nelec % 2 != 0:
            raise SystemExit("Singlet BGCSF01 requires an even --nelec")
        nalpha = nbeta = args.nelec // 2
    else:
        if args.nalpha is None or args.nbeta is None:
            raise SystemExit("Specify either --nelec or both --nalpha and --nbeta")
        nalpha, nbeta = args.nalpha, args.nbeta
    args.nalpha = nalpha
    args.nbeta = nbeta
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
