// No BAGEL or BLAS dependencies. Keep assertions enabled.
#include <src/grad/z_memory_plan.h>
#include <cassert>
#include <iostream>

using namespace bagel::z_memory;

int main() {
  const Problem sa8{1556*1556 + 8*2760615,36,0,0,false};
  const auto too_big = choose(sa8,Limits{},unlimited);
  assert(!too_big.rhs && too_big.basis_limit == 384*mib);
  assert(candidate(sa8.length,1,1,0,false).basis > 384*mib);

  const Problem p{65537,11,3*mib,700000,false};
  const auto smallest = candidate(p.length,1,1,solver_work(p,1),false);
  assert(!choose(p,Limits{},0).rhs);
  assert(!choose(p,Limits{},smallest.total-1).rhs);
  // The CAS(12,12) trial stalled after many short 12-column restarts.
  const Problem large{1812580,2,21431350528ull,0,false};
  Limits wide;
  assert(choose(large,wide,unlimited).columns == 12);
  wide.memory = 40960*mib;
  assert(choose(large,wide,unlimited).columns == 96);
  wide.columns = 512;
  const auto long_cycle = choose(large,wide,unlimited);
  assert(long_cycle.rhs == 2 && long_cycle.columns == 512 && long_cycle.v_columns == 515);
  assert(long_cycle.total <= wide.memory);
  assert(choose(large,wide,long_cycle.total-1).columns == 510);
  assert(choose(large,wide,unlimited,49).columns == 98);
  wide.columns = lp64;
  assert(choose(Problem{10,200,0,0,false},wide,unlimited).rhs == 96);
  assert(choose(Problem{10,1,0,0,true},wide,unlimited).columns == 64);
  for (Bytes extra : {0,1}) {
    const auto a = choose(p,Limits{},smallest.total+extra);
    assert(a.rhs == 1 && a.columns == 1 && a.v_columns == 3);
    assert(a.minimum == smallest.total && a.total == a.minimum);
  }
  Limits narrow;
  narrow.targets = 3;
  narrow.columns = 11;
  narrow.memory = 256*mib;
  const auto b = choose(p,narrow,unlimited);
  assert(b.rhs == 3 && b.columns == 9 && b.v_columns == 13);
  assert(b.basis == 8*p.length*(2*b.columns+b.rhs+1));
  assert(b.fixed+b.qr+b.basis == b.total && b.total <= narrow.memory);
  // A restart can grow the basis after convergence. All original RHS
  // storage remains live until the tile completes.
  Problem next = p;
  next.rhs = 1;
  const auto restart = choose(next,narrow,unlimited,96,b.fixed);
  assert(restart.columns == 11 && restart.fixed == b.fixed);
  assert(choose(next,narrow,unlimited,2,b.fixed).columns == 2);
  const auto reduced = choose(p,narrow,candidate(p.length,1,1,b.fixed,false).total,96,b.fixed);
  assert(reduced.rhs == 1 && reduced.columns == 1);
  narrow.memory = smallest.total-1;
  assert(!choose(p,narrow,unlimited).rhs);

  next.native_single = true;
  const auto native = choose(next,Limits{},unlimited);
  assert(native.columns == 64 && native.v_columns == 65);
  assert(native.basis == 8*next.length*(2*native.columns+1));
  next.length = lp64+1;
  try { choose(next,Limits{},unlimited); assert(false); }
  catch (const std::invalid_argument&) {}
  next.length = 19;
  next.fixed = unlimited;
  try { choose(next,Limits{},unlimited); assert(false); }
  catch (const std::overflow_error&) {}
  std::cout << "Z-CASSCF workspace and restart checks passed\n";
}
