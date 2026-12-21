// Pure sizing for the flat Z-CASSCF solvers. All counts are per rank.
#ifndef BAGEL_GRAD_Z_MEMORY_PLAN_H
#define BAGEL_GRAD_Z_MEMORY_PLAN_H

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>

namespace bagel { namespace z_memory {

using Bytes = std::uint64_t;
constexpr Bytes mib = 1024 * 1024;
constexpr Bytes unlimited = std::numeric_limits<Bytes>::max();
constexpr Bytes lp64 = std::numeric_limits<int>::max();
constexpr Bytes default_columns = 96;
constexpr Bytes max_block_columns = 512;
constexpr Bytes max_block_rhs = 96;

struct Limits {
  Bytes memory = unlimited;
  Bytes columns = default_columns;
  Bytes targets = lp64;
  bool supplied = false;
  Bytes prior_outputs = 0;
};

inline Bytes sum(std::initializer_list<Bytes> terms) {
  Bytes n = 0;
  for (Bytes v : terms) {
    if (v > unlimited - n) throw std::overflow_error("Z-CASSCF size sum overflow");
    n += v;
  }
  return n;
}

inline Bytes product(std::initializer_list<Bytes> terms) {
  Bytes n = 1;
  for (Bytes v : terms) {
    if (v && n > unlimited / v) throw std::overflow_error("Z-CASSCF size product overflow");
    n *= v;
  }
  return n;
}

struct Problem {
  Bytes length = 0;
  Bytes rhs = 0;
  Bytes fixed = 0;       // shared action buffers and retained output slots
  Bytes per_rhs = 0;     // action-specific memory per concurrent target
  bool native_single = false;
};

struct Plan {
  Bytes rhs = 0, columns = 0, v_columns = 0;
  Bytes fixed = 0, qr = 0, basis = 0, total = 0;
  Bytes minimum = 0, allowance = 0, basis_limit = 0;
};

inline Bytes solver_work(const Problem& p, Bytes b) {
  // Packed sources, initial guesses and defects, solution and image, live
  // residuals, W copies, dX, trial/sigma and the single-RHS audit/polish.
  return sum({p.fixed, product({b,p.per_rhs}),
              product({8,p.length,sum({product({16,b}),4})})});
}

inline Plan candidate(Bytes n, Bytes b, Bytes j, Bytes fixed, bool native_single) {
  Plan s;
  s.rhs = b;
  s.columns = j;
  s.v_columns = j + 1 + (native_single ? 0 : b);
  s.basis = product({8,n,s.v_columns + j});
  s.fixed = fixed;
  const Bytes ld = s.v_columns;
  // Include the small least-squares copies, both Gram-Schmidt passes, and
  // the rank-deficient SVD branch with a bounded LAPACK work array.
  s.qr = native_single ? product({8,ld,ld+8}) : product({8,ld,16*ld + 128});
  s.total = sum({s.fixed,s.basis,s.qr});
  return s;
}

// A restart retains all sources and retired outputs. Supply their original
// fixed charge, even when the active block has shrunk. Each trial contains
// at least one *complete* block step. A zero width denotes refusal.
inline Plan choose(const Problem& p, const Limits& cap, Bytes available,
                   Bytes steps = max_block_columns, Bytes retained = 0) {
  if (!p.length || p.length > lp64 || !p.rhs || p.rhs > lp64 ||
      !cap.columns || !cap.targets || !steps)
    throw std::invalid_argument("invalid Z-CASSCF LP64 length, RHS or restart limit");
  const Bytes allowance = std::min(cap.memory, available);
  const Bytes basis_limit = cap.memory == unlimited ? (p.native_single ? 256 : 384)*mib : cap.memory;
  // A larger explicit restart length must not raise RHS concurrency.
  const Bytes max_cols = std::min<Bytes>(p.native_single ? 64 : max_block_columns,cap.columns);
  const Bytes max_rhs = std::min({p.rhs,cap.targets,max_cols,max_block_rhs});
  const Bytes one = retained ? retained : solver_work(p,1);
  Plan best;
  for (Bytes b = max_rhs; b; --b) {
    const Bytes fixed = retained ? retained : solver_work(p,b);
    for (Bytes j = b * std::min(steps,max_cols/b); j; j -= b) {
      Plan trial = candidate(p.length,b,j,fixed,p.native_single);
      if (trial.basis > basis_limit || trial.total > allowance) continue;
      // Prefer fewer target groups. An immediate restart after one block
      // can stall, so prefer two steps when any narrower block permits it.
      if (!best.rhs) best = trial;
      if (j >= 2*b || steps == 1 || retained) {
        best = trial;
        b = 1;
      }
      break;
    }
  }
  best.minimum = candidate(p.length,1,1,one,p.native_single).total;
  best.allowance = allowance;
  best.basis_limit = std::min(allowance,basis_limit);
  return best;
}

} }
#endif
