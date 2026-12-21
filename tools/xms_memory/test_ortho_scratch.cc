// Pure dimension tests. No MPI, OpenMP, BAGEL libraries or scientific arrays.
#include <src/smith/caspt2/orthogonal_scratch.h>
#include <cassert>
#include <iostream>

using namespace bagel::SMITH::CASPT2::ortho_scratch;

int main() {
  Shape d{12,6,19,7,6,5,12,15,21,38,42,4,3,false};
  const std::vector<size_t> tiles{8,8,3};
  const auto full = plan(d,tiles,4);
  const Count elements = 12*12*8*8;
  assert(full.forward == elements*4 && full.reverse == elements*4);
  assert(full.aux[0] >= 5*12*12*8*4 && full.aux[1] >= 5*12*12*8*4);
  assert(full.bytes == 8*(full.shared + d.threads*full.worker));
  assert(full.worker > 6*elements*4);
  for (Count width = 1; width <= d.rhs; ++width) {
    const auto p = plan(d,tiles,width);
    assert(p.tile == full.tile && p.aux == full.aux && p.shared == full.shared);
    assert(full.bytes - p.bytes == 48 * d.threads * elements * (4-width));
    assert(choose(d,tiles,p.bytes).step == width);
    assert(choose(d,tiles,p.bytes+1).step == width);
    assert(choose(d,tiles,p.bytes-1).step == width-1);
  }
  assert(!choose(d,tiles,0).step);
  d.fuse_fcx = true;
  d.v = 11;
  const auto tail = plan(d,{8,3},3);
  assert(tail.forward == elements*3 && tail.reverse == 12*12*8*3*3);
  d.v = 8;
  assert(plan(d,{8},4).reverse == 0);
  d.c = 64;
  d.v = 16;
  const auto large = plan(d,{8,8},4);
  assert(large.forward == 64*64*8*8 && large.reverse == large.forward);
  assert(large.bytes == plan(d,{8,8},1).bytes);
  d.c = 50000;
  assert(!choose(d,{8,8},UINT64_MAX).step);
  d.c = UINT64_MAX;
  try {
    plan(d,{8,8},4);
    assert(false);
  } catch (const std::overflow_error&) {}
  std::cout << "Orthogonal residual worker, tile, tail and budget checks passed\n";
}
