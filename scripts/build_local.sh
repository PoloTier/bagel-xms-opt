#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$REPO_ROOT/build}"
PREFIX="${PREFIX:-$REPO_ROOT/install}"
BOOST_DIR="${BOOST_DIR:-/opt/boost_mpi}"
MPI_IMPL="${MPI_IMPL:-intel}"
ONEAPI_SETVARS="${ONEAPI_SETVARS:-/opt/intel/oneapi/setvars.sh}"
JOBS="${JOBS:-4}"

if [[ -f "$ONEAPI_SETVARS" ]]; then
  set +u
  # shellcheck disable=SC1090
  source "$ONEAPI_SETVARS" --force >/dev/null 2>&1 || true
  set -u
fi

MPICC_BIN="${MPICC:-}"
if [[ -z "$MPICC_BIN" ]]; then
  MPICC_BIN="$(command -v mpicc || command -v mpiicx)"
fi

echo "=== Building BAGEL XMS-CASPT2 / DF-CASSCF / Native CSF ==="
echo "  REPO_ROOT : $REPO_ROOT"
echo "  BUILD_DIR : $BUILD_DIR"
echo "  PREFIX    : $PREFIX"
echo "  BOOST_DIR : $BOOST_DIR"
echo "  MPI_IMPL  : $MPI_IMPL"
echo "  MPICC     : $MPICC_BIN"
echo "  JOBS      : $JOBS"

# Prevent autotools from attempting regeneration on fresh git checkouts.
touch "$REPO_ROOT/aclocal.m4" "$REPO_ROOT/bagel_config.h.in" "$REPO_ROOT/configure"
find "$REPO_ROOT" -name "Makefile.in" -exec touch {} +

mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR"

CONFIGURE_ARGS=(
  "--with-boost=$BOOST_DIR"
  "--with-mpi=$MPI_IMPL"
  "--enable-mkl"
  "--disable-scalapack"
  "--enable-openmp"
  "--prefix=$PREFIX"
)

"$REPO_ROOT/configure" "${CONFIGURE_ARGS[@]}" \
  CXXFLAGS="${CXXFLAGS:--O2 -g0 -DNDEBUG}" \
  CFLAGS="${CFLAGS:--O2 -g0 -DNDEBUG}"

make -j"$JOBS"
make install

echo "=== Building RMA scratch pool (librma_scratch_pool.so) ==="
make -C "$REPO_ROOT/tools/rma_scratch_pool" MPICC="$MPICC_BIN" clean all
mkdir -p "$PREFIX/lib"
cp -f "$REPO_ROOT/tools/rma_scratch_pool/librma_scratch_pool.so" "$PREFIX/lib/librma_scratch_pool.so"

echo "=== Build complete ==="
echo "  BAGEL     : $PREFIX/bin/BAGEL"
echo "  libbagel  : $PREFIX/lib/libbagel.so.0"
echo "  RMA pool  : $PREFIX/lib/librma_scratch_pool.so"
