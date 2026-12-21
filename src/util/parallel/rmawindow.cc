//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: mrawindow.cc
// Copyright (C) 2016 Quantum Simulation Technologies, Inc.
//
// Author: Toru Shiozaki <shiozaki@qsimulate.com>
// Maintainer: QSimulate
//
// This file is part of the BAGEL package.
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
// GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with this program.  If not, see <http://www.gnu.org/licenses/>.
//

#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <stdexcept>
#include <mutex>
#include <array>
#include <thread>
#include <vector>
#include <src/util/math/algo.h>
#include <src/util/parallel/rmawindow.h>
#include <src/util/parallel/rma_scratch_pool.h>
#include <src/util/parallel/mpi_interface.h>
#include <src/util/parallel/resources.h>
#include <src/util/parallel/thread_budget.h>
#include <src/util/parallel/xms_memory_budget.h>
#include <src/util/parallel/xms_memory_trace.h>

using namespace std;
using namespace bagel;

namespace {

template<typename DataType>
void zero_local_window(DataType* data, const size_t size) {
  // Thread startup is not worthwhile for tiny tensors.  Medium and large SMITH
  // windows (>= 2 MiB/thread) are memory-bandwidth bound and first-touched in parallel.
  constexpr size_t min_bytes_per_thread = 2lu * 1024lu * 1024lu;
  constexpr size_t min_elements_per_thread = min_bytes_per_thread / sizeof(DataType);
  const size_t max_threads = static_cast<size_t>(std::max(1, thread_budget::worker_threads()));
  const size_t nthreads = min(max_threads, (size + min_elements_per_thread - 1) / min_elements_per_thread);
  if (nthreads <= 1) {
    fill_n(data, size, static_cast<DataType>(0.0));
    return;
  }

  const size_t chunk = (size + nthreads - 1) / nthreads;
  auto zero_chunk = [data, size, chunk](const size_t thread) {
    const size_t begin = min(size, thread * chunk);
    const size_t end = min(size, begin + chunk);
    fill(data + begin, data + end, static_cast<DataType>(0.0));
  };

#ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(static_cast<int>(nthreads)) proc_bind(close)
  for (size_t i = 0; i < nthreads; ++i)
    zero_chunk(i);
#else
  vector<thread> workers;
  workers.reserve(nthreads - 1);
  for (size_t i = 1; i != nthreads; ++i)
    workers.emplace_back(zero_chunk, i);
  zero_chunk(0);
  for (auto& worker : workers)
    worker.join();
#endif
}

template<typename DataType>
void copy_local_window(const DataType* src, DataType* dst, const size_t size) {
  constexpr size_t min_bytes_per_thread = 2lu * 1024lu * 1024lu;
  constexpr size_t min_elements_per_thread = min_bytes_per_thread / sizeof(DataType);
  const size_t max_threads = static_cast<size_t>(std::max(1, thread_budget::worker_threads()));
  const size_t nthreads = min(max_threads, (size + min_elements_per_thread - 1) / min_elements_per_thread);
  if (nthreads <= 1) {
    copy_n(src, size, dst);
    return;
  }

  const size_t chunk = (size + nthreads - 1) / nthreads;
  auto copy_chunk = [src, dst, size, chunk](const size_t thread) {
    const size_t begin = min(size, thread * chunk);
    const size_t end = min(size, begin + chunk);
    if (begin < end)
      copy_n(src + begin, end - begin, dst + begin);
  };

#ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(static_cast<int>(nthreads)) proc_bind(close)
  for (size_t i = 0; i < nthreads; ++i)
    copy_chunk(i);
#else
  vector<thread> workers;
  workers.reserve(nthreads - 1);
  for (size_t i = 1; i != nthreads; ++i)
    workers.emplace_back(copy_chunk, i);
  copy_chunk(0);
  for (auto& worker : workers)
    worker.join();
#endif
}

}


template<typename DataType>
void RMATask<DataType>::wait() {
  if (completed_) return;
#ifdef HAVE_MPI_H
  MPI_Wait(&tag, MPI_STATUS_IGNORE);
#endif
  completed_ = true;
}


template<typename DataType>
bool RMATask<DataType>::test() {
  if (completed_) return true;
  int flag = 0;
#ifdef HAVE_MPI_H
  MPI_Test(&tag, &flag, MPI_STATUS_IGNORE);
#endif
  if (flag) completed_ = true;
  return flag;
}


template<typename DataType>
RMAWindow<DataType>::RMAWindow() : win_base_(nullptr), storage_kind_(StorageKind::Uninitialized), initialized_(false) {
#ifndef HAVE_MPI_H
  throw logic_error("RMAWindow should be used with MPI");
#endif
}


template<typename DataType>
void RMAWindow<DataType>::initialize() {
  initialize(true);
}


template<typename DataType>
void RMAWindow<DataType>::initialize(const bool zero_data) {
#ifdef HAVE_MPI_H
  assert(!initialized_);
  if (localsize() > numeric_limits<size_t>::max() / sizeof(DataType))
    throw overflow_error("RMA window size exceeds size_t");
  const size_t nbytes = localsize() * sizeof(DataType);
  // Include deferred first touches and heap fallbacks in the same allowance.
  auto* pool = xms_memory::ledger();
  xms_memory::Reservations::Ticket reservation(pool, this, nbytes,
      pool ? xms_memory::fresh_capacity(nbytes) : xms_memory::Capacity{});
  const bool use_local_backend = smith_opt::local_rma_active();
  if (use_local_backend) {
    void* scratch_base = nullptr;
    if (nbytes == 0) {
      win_base_ = nullptr;
      storage_kind_ = StorageKind::LocalHeap;
    } else if (rma_scratch::try_allocate(nbytes, scratch_base, /*allow_anon=*/true)) {
      win_base_ = static_cast<DataType*>(scratch_base);
      storage_kind_ = StorageKind::LocalScratch;
    } else {
      void* ptr = nullptr;
      if (posix_memalign(&ptr, 64, nbytes) != 0 || !ptr)
        throw std::bad_alloc();
      win_base_ = static_cast<DataType*>(ptr);
      storage_kind_ = StorageKind::LocalHeap;
    }
    initialized_ = true;
    if (zero_data && localsize() > 0)
      zero_local_window(win_base_, localsize());
    reservation.commit(zero_data);
    return;
  }
  // allocate a window (using native JSON-configured RMA scratch pool when eligible on rank=1)
  struct ScopedScratchGuard {
    void* ptr = nullptr;
    ~ScopedScratchGuard() noexcept {
      if (ptr) rma_scratch::release(ptr);
    }
    void release() noexcept { ptr = nullptr; }
  } scratch_guard;
  void* scratch_base = nullptr;
  if (mpi__->size() == 1 && rma_scratch::try_allocate(nbytes, scratch_base)) {
    scratch_guard.ptr = scratch_base;
    win_base_ = static_cast<DataType*>(scratch_base);
    MPI_Win_create(win_base_, nbytes, sizeof(DataType), MPI_INFO_NULL, mpi__->mpi_comm(), &win_);
  } else {
    MPI_Win_allocate(nbytes, sizeof(DataType), MPI_INFO_NULL, mpi__->mpi_comm(), &win_base_, &win_);
  }
  MPI_Win_lock_all(MPI_MODE_NOCHECK, win_);
  storage_kind_ = StorageKind::MPIWindow;
  scratch_guard.release();

  initialized_ = true;
  if (zero_data)
    zero();
  reservation.commit(zero_data);
#endif
}


template<typename DataType>
RMAWindow<DataType>::~RMAWindow() {
#ifdef HAVE_MPI_H
  if (!initialized_) return;
  struct Release {
    const void* window;
    ~Release() { xms_memory::release(window); }
  } release{this};
  initialized_ = false;
  if (storage_kind_ == StorageKind::LocalScratch) {
    rma_scratch::release(win_base_);
    win_base_ = nullptr;
    storage_kind_ = StorageKind::Uninitialized;
    return;
  }
  if (storage_kind_ == StorageKind::LocalHeap) {
    std::free(win_base_);
    win_base_ = nullptr;
    storage_kind_ = StorageKind::Uninitialized;
    return;
  }
  MPI_Win_unlock_all(win_);
  MPI_Win_free(&win_);
  rma_scratch::release(win_base_);
  win_base_ = nullptr;
  storage_kind_ = StorageKind::Uninitialized;
#endif
}


template<typename DataType>
void RMAWindow<DataType>::zero() {
  assert(initialized_);
  const size_t loc = localsize();
  if (is_local_storage()) {
    if (loc)
      zero_local_window(win_base_, loc);
    return;
  }
  fence();
  if (loc)
    zero_local_window(win_base_, loc);
  fence_local();
  mpi__->barrier();
}


template<typename DataType>
void RMAWindow<DataType>::scale(const DataType& a) {
  assert(initialized_);
  const size_t loc = localsize();
  if (is_local_storage()) {
    if (loc)
      blas::scale_n(a, win_base_, loc);
    return;
  }
  fence();
  if (loc)
    blas::scale_n(a, win_base_, loc);
  fence_local();
  mpi__->barrier();
}


template<typename DataType>
RMAWindow<DataType>& RMAWindow<DataType>::operator=(const RMAWindow<DataType>& o) {
  assert(o.initialized_);
  // Every local element is overwritten below, so avoid touching the newly
  // allocated window once just to initialize it to zero first.
  const bool allocate = !initialized_ && o.initialized_;
  if (allocate)
    initialize(false);
  const size_t loc = localsize();
  assert(loc == o.localsize());
  const bool local = is_local_storage() && o.is_local_storage();
  if (!local) {
    fence();
    o.fence();
  }
  if (loc)
    copy_local_window(o.win_base_, win_base_, loc);
  if (!local) {
    fence_local();
    o.fence_local();
    mpi__->barrier();
  }
  if (allocate) {
    if (auto* pool = xms_memory::ledger()) pool->materialized(this);
  }
  return *this;
}


template<typename DataType>
void RMAWindow<DataType>::fence() const {
#ifdef HAVE_MPI_H
  assert(initialized_);
  if (is_local_storage()) return;
  MPI_Win_flush_all(win_);
  mpi__->barrier();
#endif
}


template<typename DataType>
void RMAWindow<DataType>::fence_local() const {
#ifdef HAVE_MPI_H
  assert(initialized_);
  if (is_local_storage()) return;
  MPI_Win_sync(win_);
#endif
}


template<typename DataType>
void RMAWindow<DataType>::ax_plus_y(const DataType& a, const RMAWindow<DataType>& o) {
  assert(initialized_);
  const size_t loc = localsize();
  if (is_local_storage() && o.is_local_storage()) {
    if (loc)
      blas::ax_plus_y_n(a, o.win_base_, loc, win_base_);
    return;
  }
  fence();
  o.fence();
  if (loc)
    blas::ax_plus_y_n(a, o.win_base_, loc, win_base_);
  fence_local();
  o.fence_local();
  mpi__->barrier();
}


template<typename DataType>
DataType RMAWindow<DataType>::dot_product(const RMAWindow<DataType>& o) const {
  assert(initialized_);
  const size_t loc = localsize();
  if (is_local_storage() && o.is_local_storage()) {
    return loc ? blas::dot_product(win_base_, loc, o.win_base_) : static_cast<DataType>(0.0);
  }
  fence();
  o.fence();
  DataType out = loc ? blas::dot_product(win_base_, loc, o.win_base_) : 0.0;
  fence_local();
  o.fence_local();
  mpi__->allreduce(&out, 1);
  return out;
}


template<typename DataType>
void RMAWindow<DataType>::visit_local(const vector<const RMAWindow*>& inputs, const vector<RMAWindow*>& outputs,
                                     const LocalOperation& operation) {
  assert(!inputs.empty());
  const size_t size = inputs.front()->localsize();
  vector<const DataType*> read;
  vector<DataType*> write;
  read.reserve(inputs.size());
  write.reserve(outputs.size());
  bool all_local = true;
  for (const auto* w : inputs) {
    assert(w->initialized_ && w->localsize() == size);
    read.push_back(w->win_base_);
    if (!w->is_local_storage()) all_local = false;
  }
  for (auto* w : outputs) {
    assert(w->initialized_ && w->localsize() == size);
    write.push_back(w->win_base_);
    if (!w->is_local_storage()) all_local = false;
  }
  if (all_local) {
    operation(size, read, write);
    return;
  }
#ifdef HAVE_MPI_H
  for (const auto* w : inputs)
    if (!w->is_local_storage()) MPI_Win_flush_all(w->win_);
  for (auto* w : outputs)
    if (!w->is_local_storage()) MPI_Win_flush_all(w->win_);
#endif
  // All origins finish pending RMA before any target accesses its private copy.
  mpi__->barrier();
  for (const auto* w : inputs) w->fence_local();
  for (const auto* w : outputs) w->fence_local();
  operation(size, read, write);
  for (const auto* w : outputs) w->fence_local();
  mpi__->barrier();
}


template<typename DataType>
unique_ptr<DataType[]> RMAWindow<DataType>::rma_get(const size_t key) const {
  assert(initialized_);
  size_t rank, off, size;
  tie(rank, off, size) = locate(key);
  return rma_get(rank, off, size);
}


template<typename DataType>
unique_ptr<DataType[]> RMAWindow<DataType>::rma_get(const size_t rank, const size_t off, const size_t size) const {
  assert(initialized_);
  unique_ptr<DataType[]> out(new DataType[size]);
  rma_get(out.get(), rank, off, size);
  return out;
}


template<typename DataType>
void RMAWindow<DataType>::rma_get(DataType* data, const size_t key) const {
  assert(initialized_);
  size_t rank, off, size;
  tie(rank, off, size) = locate(key);
  rma_get(data, rank, off, size);
}


template<typename DataType>
void RMAWindow<DataType>::rma_get(DataType* data, const size_t rank, const size_t off, const size_t size) const {
  assert(initialized_);
  // single-process fast path: all data is local, so bypass the MPI RMA round-trip to self
  if (is_local_storage() || mpi__->size() == 1) {
    if (size) copy_n(win_base_ + off, size, data);
    return;
  }
#ifdef HAVE_MPI_H
  auto type = is_same<double,DataType>::value ? MPI_DOUBLE : MPI_CXX_DOUBLE_COMPLEX;
  MPI_Request req;
  MPI_Rget(data, size, type, rank, off, size, type, win_, &req);
  MPI_Wait(&req, MPI_STATUS_IGNORE);
#endif
}


template<typename DataType>
void RMAWindow<DataType>::rma_put(const DataType* dat, const size_t key) {
  assert(initialized_);
  size_t rank, off, size;
  tie(rank, off, size) = locate(key);
  rma_put(dat, rank, off, size);
}


template<typename DataType>
void RMAWindow<DataType>::rma_put(const DataType* dat, const size_t rank, const size_t off, const size_t size) {
  assert(initialized_);
  // single-process fast path: all data is local, so bypass the MPI RMA round-trip to self
  if (is_local_storage() || mpi__->size() == 1) {
    if (size) copy_n(dat, size, win_base_ + off);
    return;
  }
#ifdef HAVE_MPI_H
  auto type = is_same<double,DataType>::value ? MPI_DOUBLE : MPI_CXX_DOUBLE_COMPLEX;
  MPI_Request req;
  MPI_Rput(dat, size, type, rank, off, size, type, win_, &req);
  MPI_Wait(&req, MPI_STATUS_IGNORE);
#endif
}


template<typename DataType>
void RMAWindow<DataType>::rma_add(const unique_ptr<DataType[]>& dat, const size_t key) {
  assert(initialized_);
  size_t rank, off, size;
  tie(rank, off, size) = locate(key);
  rma_add(dat, rank, off, size);
}


template<typename DataType>
void RMAWindow<DataType>::rma_add(const DataType* dat, const size_t rank, const size_t off, const size_t size) {
  assert(initialized_);
  // single-process fast path: all data is local, so bypass the MPI RMA round-trip to self
  if (is_local_storage() || mpi__->size() == 1) {
    if (!size) return;
    // Striped per-block lock: concurrent subtasks may accumulate into the same canonical
    // block; serialize same-block adds (keyed by window base + starting offset) while
    // different blocks and different worker windows proceed in parallel.
    // API invariant: concurrent rma_add calls must target either disjoint ranges or identical
    // canonical block starting offsets; reads, puts, and visit_local require phase separation
    // from concurrent rma_add operations.
    static std::array<std::mutex, 1024> stripes;
    const uint64_t h = (static_cast<uint64_t>(reinterpret_cast<uintptr_t>(win_base_)) ^ static_cast<uint64_t>(off)) * 11400714819323198485ull;
    std::lock_guard<std::mutex> guard(stripes[h >> 54]);
    blas::ax_plus_y_n(static_cast<DataType>(1.0), dat, size, win_base_ + off);
    return;
  }
#ifdef HAVE_MPI_H
  auto type = is_same<double,DataType>::value ? MPI_DOUBLE : MPI_CXX_DOUBLE_COMPLEX;
  MPI_Request req;
  MPI_Raccumulate(dat, size, type, rank, off, size, type, MPI_SUM, win_, &req);
  MPI_Wait(&req, MPI_STATUS_IGNORE);
#endif
}


template<typename DataType>
shared_ptr<RMATask<DataType>> RMAWindow<DataType>::rma_rget(DataType* buf, const size_t key) const {
  size_t rank, off, size;
  tie(rank, off, size) = locate(key);
  return rma_rget(buf, rank, off, size);
}


template<typename DataType>
shared_ptr<RMATask<DataType>> RMAWindow<DataType>::rma_rget(DataType* buf, const size_t rank, const size_t off, const size_t size) const {
  if (is_local_storage()) {
    rma_get(buf, rank, off, size);
    return make_shared<RMATask<DataType>>();
  }
  shared_ptr<RMATask<DataType>> out;
#ifdef HAVE_MPI_H
  auto type = is_same<double,DataType>::value ? MPI_DOUBLE : MPI_CXX_DOUBLE_COMPLEX;
  MPI_Request req;
  MPI_Rget(buf, size, type, rank, off, size, type, win_, &req);
  out = make_shared<RMATask<DataType>>(move(req));
#endif
  return out;
}


template<typename DataType>
shared_ptr<RMATask<DataType>> RMAWindow<DataType>::rma_radd(unique_ptr<DataType[]>&& buf, const size_t key) {
  size_t rank, off, size;
  tie(rank, off, size) = locate(key);
  return rma_radd(move(buf), rank, off, size);
}


template<typename DataType>
shared_ptr<RMATask<DataType>> RMAWindow<DataType>::rma_radd(unique_ptr<DataType[]>&& buf, const size_t rank, const size_t off, const size_t size) {
  if (is_local_storage()) {
    rma_add(buf.get(), rank, off, size);
    return make_shared<RMATask<DataType>>(move(buf));
  }
  shared_ptr<RMATask<DataType>> out;
#ifdef HAVE_MPI_H
  auto type = is_same<double,DataType>::value ? MPI_DOUBLE : MPI_CXX_DOUBLE_COMPLEX;
  MPI_Request req;
  MPI_Raccumulate(buf.get(), size, type, rank, off, size, type, MPI_SUM, win_, &req);
  out = make_shared<RMATask<DataType>>(move(req), move(buf));
#endif
  return out;
}


template<typename DataType>
shared_ptr<RMATask<DataType>> RMAWindow<DataType>::rma_rput(const DataType* buf, const size_t rank, const size_t off, const size_t size) {
  if (is_local_storage()) {
    rma_put(buf, rank, off, size);
    return make_shared<RMATask<DataType>>();
  }
  shared_ptr<RMATask<DataType>> out;
#ifdef HAVE_MPI_H
  auto type = is_same<double,DataType>::value ? MPI_DOUBLE : MPI_CXX_DOUBLE_COMPLEX;
  MPI_Request req;
  MPI_Rput(buf, size, type, rank, off, size, type, win_, &req);
  out = make_shared<RMATask<DataType>>(move(req));
#endif
  return out;
}


template<typename DataType>
shared_ptr<RMATask<DataType>> RMAWindow<DataType>::rma_radd(const DataType* buf, const size_t rank, const size_t off, const size_t size) {
  if (is_local_storage()) {
    rma_add(buf, rank, off, size);
    return make_shared<RMATask<DataType>>();
  }
  shared_ptr<RMATask<DataType>> out;
#ifdef HAVE_MPI_H
  auto type = is_same<double,DataType>::value ? MPI_DOUBLE : MPI_CXX_DOUBLE_COMPLEX;
  MPI_Request req;
  MPI_Raccumulate(buf, size, type, rank, off, size, type, MPI_SUM, win_, &req);
  out = make_shared<RMATask<DataType>>(move(req));
#endif
  return out;
}


template<typename DataType>
void RMAWindow<DataType>::set_element(const size_t rank, const size_t disp, const DataType a) {
  assert(initialized_);
  if (is_local_storage()) {
    win_base_[disp] = a;
    return;
  }
#ifdef HAVE_MPI_H
  auto type = is_same<double,DataType>::value ? MPI_DOUBLE : MPI_CXX_DOUBLE_COMPLEX;
  MPI_Request req;
  MPI_Rput(&a, 1, type, rank, disp, 1, type, win_, &req);
  MPI_Wait(&req, MPI_STATUS_IGNORE);
#endif
}


template<typename DataType>
void RMAWindow<DataType>::accumulate_buffer(const DataType a, const unique_ptr<DataType[]>& buf) {
  const size_t loc = localsize();
  if (is_local_storage()) {
    if (loc) blas::ax_plus_y_n(a, buf.get(), loc, win_base_);
    return;
  }
  fence();
  blas::ax_plus_y_n(a, buf.get(), loc, win_base_);
  fence_local();
  mpi__->barrier();
}


template class bagel::RMATask<double>;
template class bagel::RMATask<complex<double>>;
template class bagel::RMAWindow<double>;
template class bagel::RMAWindow<complex<double>>;
