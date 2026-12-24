# Native CSF row panels and RDM storage

The real, single-rank SS-SR XMS-CASPT2 path can evaluate transition densities and CI derivatives in row panels. This addresses part of [issue 4, M4](https://github.com/PoloTier/bagel-xms-opt/issues/4). The cache and row limits use the singlet table's actual row count. The public CI archive still carries determinant coordinates.

## Selecting a path

The existing `smith.cimaxchunk` option counts FP64 **elements**. Its default is 317520001. The value must be positive. Let `N` denote the number of reference states, `d` the table rows, `a` the active orbitals, `p = a²`, `h = p(p+1)/2` and `T = p(p+1)(p+2)/6`.

* [Transition densities](../../../../src/smith/spinfreebase.cc) use the existing bra-batch eligibility rules. Before either all-state cache vector is resized, the producer compares `N d (1+2p)` with `cimaxchunk`, 512 MiB converted to doubles and available managed headroom when enabled. A successful reservation stays live through the cache’s final shared owner. If admission fails, the producer shares each double excitation panel across as many kets of the current bra as fit, with a single-ket fallback. It skips the optional target-ket cache. Explicit diagonal Γ₄ and the full-Gram comparison require the resident producer and give a diagnostic if its cache cannot fit.
* [CI derivatives](../../../../src/smith/caspt2/MSCASPT2_contract.cc) retain the factored SS-SR handoff above the old 1 GiB cutoff. Cross-target caching still has a separate size limit. When the full-row requirement `d[N(p+1)+2p+2N+1]+h` exceeds `cimaxchunk`, or the native C/D/F size exceeds 512 MiB, the canonical CI kernel works by rows. It processes the current target without deferred batch capture, full-state D/F arrays or independent state-team sums. The existing fast path retains compact capture when eligible.
* [Imaginary-shift feeds](../../../../src/smith/caspt2/MSCASPT2_shift.cc) reserve `8N(p+p²+p³)` bytes for the direct fourth-order projection in SS-SR. Explicit rank four adds `8Np⁴` even when its read occurs later. Other state-pair layouts use `N²` in place of `N`. Insufficient `smith_opt.dshift_rdm_cache_mb` or a refused optional reservation selects uncached pair gathers.

For a panel of `t` rows the following bounds are in doubles. Write `s = max(N,2)` because the first factored contraction can carry both a diagonal source and a reusable contribution.

| Work | Fixed elements | Additional elements per row |
|---|---:|---:|
| RDM | `3d` | `h+2p` |
| CI | `(4s+3)d+p²` | `h+s(p+1)+p` |

The RDM workspace includes two projected reference vectors, the Fock-weighted ket, the double excitation panel and two singles panels. The CI estimate includes projected columns, results, intermediate CI vectors and direct4 dots. Output densities, canonical weights, normal-order scratch, sparse operator tables and previously built windows have separate lifetimes. The RDM row workspace and the variable CI slab each have a 192 MiB upper bound. Managed runs also budget the RDM pair outputs and CI weight workspaces. If the fixed vectors and one row do not fit, the process reports the stage, minimum and available doubles with exit status 2.

For large actions, the OpenMP workers split each double excitation by its outer generator and blocks of 64 output rows. The Fock-weighted ket uses blocks of 256 rows. Each worker writes disjoint elements in the original summation order. Small calls and calls inside an active OpenMP team run serially. The transition kernel computes F from the transposed ket singles, multiplies up to 12 right-hand sides per GEMM and copies each triangular prefix into its packed column.

### Sharing a bra panel

The row path first fixes the same tile size `t` used for a single ket. It limits the group to `smith_opt.rdm_bra_max_kets` when positive. Let `b` be the number of additional kets and `g` be 1 for diagonal-only Γ₄F or 2 for all pairs. Each additional ket has `U = p+p²+gT` output elements. The first ket always has room for Γ₄F. For `b > 0` the following three checks must all hold.

* The projected and Fock-weighted columns plus the shared transpose must fit alongside the base row workspace `R = 3d+t(h+2p)`. The sum `R+tp+bgd` is bounded by both `cimaxchunk` and 512 MiB in doubles.
* During multiplication the two dense Γ₃ and Γ₄F output buffers are absent. The rectangle, transpose and additional ket work must satisfy `h min(12,p) + tp + b(U+p²+gd) ≤ 2p³`.
* Before expanding an orientation, the kernel releases the ket columns, Grams and panels. It retains the bra column and all packed outputs. The additional output requirement must satisfy `bU ≤ R−d`.

The log reports the chosen `ket_width`. With the default chunk, an unrestricted SA8-CAS(12,12) row workspace and 226512 CSFs, the tile has 2282 rows. The group limit is eight kets for diagonal-only Γ₄F or four for all pairs. Sharing reduces the number of times the sparse double excitation is evaluated. Each state pair still accumulates its own Grams in increasing row order.

## Index conventions and consumers

The CI row kernel uses the admitted shared slab for each canonical
contraction. Its workers split the destination rows in blocks of 256
while traversing consecutive CSR offsets for each generator. This block
size does not change the slab width. A diagonal-only F channel uses the
state stride as the GEMM leading dimension when it fits LP64. Otherwise
the kernel contracts individual columns. Both paths keep the original
destination state and accumulation order across slabs.

[The row producer](../../../../src/ci/fci/csf_row_panels.h) owns output rows. Every CSR edge reads its actual source column, including edges spanning two slabs. For pair `ij = i+a*j`, singles are `D_ij = E_ij C`. Fock-weighted singles use `F_kl = E_kl Σ_ij f_ij D_ij − Σ_j f_lj D_kj`. A double panel applies the next sparse action and subtracts the one-body commutator. [The CI kernel](../../../../src/ci/fci/native_csf/csf_ci_rows.h) reduces partial products in increasing slab order with disjoint destination rows. The fused fourth-order adjoint consumes the same double panel as the CI source.

* Γ₁ and Γ₂ are dense. Γ₃ and Γ₄F use one packed column per largest directed pair. The rank of `x≤y≤z` is `x+y(y+1)/2+z(z+1)(z+2)/6`. Normal ordering acts once on each canonical triple. Applying the adjoint transposes all three orbital pairs before sorting. The transpose of expansion folds arbitrary weights over the 1, 3 or 6 distinct permutations.
* Each unordered pair is computed once. The packed Gram labels follow the bra excitation order. The forward SMITH density uses transposed labels, and the partner reads the other orientation. The real Fock matrix is symmetric. Diagonal-only Γ₄F omits off-diagonal weighted tensors. The denominator reads the unscaled diagonal density before block scaling.
* The current SMITH tensor interface still materializes dense ordered windows for downstream source, density, transition-property and derivative consumers. Only one orientation is expanded into producer scratch at a time. The projected `rdm_packed` size in the sizing tool describes a future permanently compressed layout. The resident estimate applies the row gates and retains the legacy CI minimum in `sizes.ci_min_doubles` for comparison. `sizes.rdm_row_min_doubles` and `sizes.ci_row_min_doubles` give the corresponding one-row requirements. Additional pressure can shorten the runtime slab.
* The sparse operator table, projected CI columns and lower-rank inputs stay resident. The row route trades recomputation for space and revisits CSR rows per CI slab. It does not tile every orbital-pair column or every CI weight. The explicit Γ₄ check, other methods and general determinant fallback keep their existing eligibility restrictions. A successful small panel run establishes no capacity guarantee for larger active spaces.

## Regression checks

Run from the source root in the allocated compute job, with a fresh work directory and an existing CAS(6,6) table.

```sh
idir=$(mktemp -d)
g++ -std=c++14 -O2 -I. tools/xms_memory/test_rdm.cc -o "$idir/test_rdm"
"$idir/test_rdm"
g++ -std=c++14 -O2 -fopenmp -I. tools/xms_memory/test_rdm_large.cc -o "$idir/test_rdm_large"
"$idir/test_rdm_large"
touch "$idir/bagel_config.h"
g++ -std=c++14 -O2 -I"$idir" -I. tools/xms_memory/test_rdm_ci.cc -o "$idir/test_ci"
"$idir/test_ci"
python3 tools/xms_memory/test_csf.py "$release" "$candidate" "$work" --csf-table "$csf_table"
```

The standalone test compares packed forward and reverse densities with explicit creation and annihilation operators in a four-electron space. It covers nonlocal edges, rank boundaries, asymmetric derivative weights, multiplicities and non-divisor row widths. The independent CI test uses serial headers with an empty feature configuration. It compares CI sources and fused direct4 projections to the full-column scalar reference on a nonsymmetric CSR table. The integration test reuses [the E/F/N harness](../../../../tools/xms_memory/test_efn.py) and checks native release parity, explicit and projected fourth order, cache admission, refusal below one row, and exact and partial slabs. It writes individual logs, traces and `summary.json` in the supplied work directory. For Fulvene SA3-CAS(6,6), the table has 175 rows and C/D/F takes 38325 doubles. A chunk of 16384 selects RDM and CI widths of 21 and 15 rows.

### Large row counts

The `RDM_PANEL_OK` check compares one serial slab against a four-worker run with a short final slab. It exercises 12-column and 4-column GEMMs, Fock weighting and reuse of local singles on a 2083-row synthetic table. The `RDM_BATCH_OK` check compares three grouped kets with independent single-ket calls in both Γ₄F modes and checks the width boundaries for SA8-CAS(12,12). Omit `-fopenmp` to exercise the serial fallback.

[`test_rdm_large.cc`](../../../../tools/xms_memory/test_rdm_large.cc) exercises `Actions::doubles` with 226512 rows and 144 directed pairs for CAS(12,12), then 2760615 rows and 196 pairs for CAS(14,14). It uses a synthetic operator with one local edge and three nonlocal edges per row. The largest edge index exceeds the signed 32-bit range. Only the two input vectors scale with the full row count. Each seven-row panel is checked at the beginning, in the middle and at the short tail.

The scalar reference enumerates the orbital indices directly and compares every canonical output column in both the ordinary and Fock-weighted actions. It also checks the panel boundaries for stray writes. The two `RDM_LARGE_OK` lines report the number of comparisons and the maximum error. These checks cover large indices and cross-panel reads using generated sparse edges. The [molecular SA8-CAS(12,12) runs](STREAMING.md#m4-native-csf) use an actual singlet table. A complete molecular CAS(14,14) calculation remains open.
