#include <src/util/parallel/xms_memory_budget.h>
#include <cassert>
#include <fstream>
#include <iostream>
#include <thread>

using namespace bagel::xms_memory;

int main() {
  Budget b;
  assert(!b.per_rank().known);
  b.host_remaining.intersect(100);
  b.job_remaining.intersect(80);
  b.user_limit.intersect(120);
  assert(b.per_rank().known && !b.per_rank().bytes);   // cannot measure RSS
  b.resident.intersect(50);
  b.reserve = 5;
  b.outstanding = 9;
  b.local_ranks = 2;
  assert(b.per_rank().bytes == 28);
  b.job_remaining.intersect(54);
  assert(b.per_rank().bytes == 20);
  b.host_remaining.intersect(0);
  assert(b.per_rank().known && !b.per_rank().bytes);
  b.outstanding = std::numeric_limits<uint64_t>::max();
  assert(!b.per_rank().bytes);

  Reservations pool(100);
  int a, c;
  using Ticket = Reservations::Ticket;
  for (int repeat = 0; repeat < 2; ++repeat) {
    Ticket first(&pool, &a, 60);
    try {
      Ticket late(&pool, &c, 30, {true, 89});
      assert(false);
    } catch (const Refused&) {}
    first.commit(false);
    assert(pool.stats().pending == 60);
    pool.materialized(&a);
    // 60 already charged in the snapshot. The last 40 bytes must fit.
    Ticket second(&pool, &c, 40, {true, 40});
    second.commit();
    assert(pool.stats().pending == 0 && pool.stats().live == 100);
    pool.release(&a);
    pool.release(&c);
  }
  std::thread worker([&]() {
    try {
      Ticket tile(&pool, &a, 64);
      Ticket copy(&pool, &c, 37);
      assert(false);
    } catch (const std::runtime_error&) {}
    try {
      Ticket tile(&pool, &a, 90);
      throw std::bad_alloc();
    } catch (const std::bad_alloc&) {}
  });
  worker.join();
  assert(!pool.stats().live && !pool.stats().pending && pool.stats().peak == 100);
#ifdef __linux__
  try {
    Ticket scratch(&pool, &a, 32);
    std::ofstream out("/dev/full");
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << "incomplete result" << std::flush;
    scratch.commit();
    assert(false);
  } catch (const std::ios_base::failure&) {}
  assert(!pool.stats().live);
#endif
  Ticket restart(&pool, &a, 100);
  restart.commit();
  pool.release(&a);
  assert(!pool.stats().live);
  std::cout << "XMS memory budget and reservation checks passed\n";
}
