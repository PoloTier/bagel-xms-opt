// SPDX-License-Identifier: GPL-3.0-or-later
// Per-calculation closed/virtual RI products, keyed by the owner of Bcv.
// Cache only FP64 integral panels, never T, Lambda or a response density.
#pragma once
#include "cpu_mode.h"
#include <src/smith/caspt2/aibj_stream.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace bagel { namespace xr_gram {
using Store=SMITH::CASPT2::AibjBcvStore;
using Engine=SMITH::CASPT2::AibjStreamEngine;
using Clock=std::chrono::steady_clock;
struct Scope;
inline Scope*& current() {
  static thread_local Scope* slot=nullptr;
  return slot;
}

// One stage between memory::Session construction and destruction. Start
// empty at every geometry. A weak owner prevents reuse after deallocation
// even if the allocator returns the same address in a later calculation.
struct Scope {
  std::weak_ptr<const Store> owner;
  std::unique_ptr<xms_memory::Workspace> charge;
  std::unique_ptr<double[]> data;
  std::vector<size_t> offsets;
  size_t limit=0, blocks=0, elements=0, count=0;
  bool requested=false, ready=false;

  Scope() {
    if (current()) throw std::logic_error("nested XR RI session");
    if (xms_cpu::accelerated()) {
      // Bound the resident upper triangle. Allocation also checks the job ledger.
      limit = size_t(6144) << 20;
      requested = true;
    }
    current()=this;
  }
  Scope(const Scope&)=delete;
  Scope& operator=(const Scope&)=delete;
  ~Scope() { current()=nullptr; }
  void release() {
    data.reset();
    charge.reset();
    owner.reset();
    blocks=count=elements=0;
    ready=false;
    std::vector<size_t>().swap(offsets);
  }
  void assign(const std::shared_ptr<const Store>& store) {
    release();
    if (!requested || !limit || !store || !store->valid()) return;
    try {
      allocate(store);
    } catch (const xms_memory::Refused&) { release(); }
      catch (const std::bad_alloc&) { release(); }
  }
private:
  void allocate(const std::shared_ptr<const Store>& store) {
    const size_t n=store->nvirt_blocks();
    if (!n || n>8192 || !store->nclosed() || store->virt_sizes().size()!=n) return;
    // Both the GEMM and reverse transpose have an LP64 interface.
    for (const size_t width : store->virt_sizes())
      if (!width || width>size_t(std::numeric_limits<int>::max())/store->nclosed()) return;
    const size_t overhead=(n*(n+1)/2+1)*sizeof(size_t)+4096;
    if (limit<=overhead) return;
    const size_t cap=(limit-overhead)/sizeof(double);
    // The upper triangle includes complete diagonal tiles. A prefix also
    // supports a small explicit cap. Uncached pairs retain the streamed path.
    std::vector<size_t> positions;
    positions.reserve(n*(n+1)/2+1);
    positions.push_back(0);
    for (size_t a=0;a<n;++a) {
      const size_t rows=store->nclosed()*store->virt_sizes()[a];
      for (size_t b=a;b<n;++b) {
        const size_t cols=store->nclosed()*store->virt_sizes()[b];
        if (!cols || !rows || (cap-positions.back())/cols<rows) break;
        positions.push_back(positions.back()+rows*cols);
      }
      if (positions.size()!=1+(a+1)*n-a*(a+1)/2) break;
    }
    if (positions.size()<=1) return;
    const size_t bytes=overhead+positions.back()*sizeof(double);
    const auto fresh=xms_memory::fresh_capacity(bytes);
    if ((fresh.known && bytes>fresh.bytes) ||
        (xms_memory::ledger() && xms_memory::ledger()->available()<bytes)) return;
    charge.reset(new xms_memory::Workspace(bytes));
    data.reset(new double[positions.back()]);
    offsets.swap(positions);
    elements=offsets.back();
    count=offsets.size()-1;
    blocks=n;
    owner=store;
  }
public:
  double* upper(size_t a,size_t b) const {
    if (!data || a>b || b>=blocks) return nullptr;
    const size_t index=a*blocks-a*(a+1)/2+b;
    return index<count ? data.get()+offsets[index] : nullptr;
  }
};

inline void bind(const std::shared_ptr<const Store>& bcv) {
  if (current()) current()->assign(bcv);
}

struct Pass {
  const Store& store;
  Scope* bank;
  int stage;
  bool profile;
  Clock::time_point begin;
  std::atomic<size_t> fills{0},reads{0},transposes{0},misses{0};
  std::atomic<uint64_t> direct_ns{0},reverse_ns{0};
  Pass(const Store& s,int p): store(s),bank(current()),stage(p),
      profile(bank && bank->requested),begin(Clock::now()) {
    if (p<1 || p>3) throw std::logic_error("invalid XR RI pass number");
    if (bank && (!store.valid() || bank->owner.lock().get()!=&store ||
                 (p!=1 && !bank->ready))) bank=nullptr;
    if (bank && p==1) bank->ready=false;
  }

  // P1 has exactly one task per upper pair. P2 and P3 treat it as immutable.
  // No lookup inside the contraction loops over states or active indices.
  template<class Compute>
  const double* get(size_t a,size_t b,Compute compute,std::vector<double>* scratch=nullptr) {
    double* dst=bank ? bank->upper(std::min(a,b),std::max(a,b)) : nullptr;
    if (dst && stage!=1 && a<=b) {
      ++reads;
      return dst;
    }
    if (!profile) return compute();
    const auto t=Clock::now();
    if (dst && stage!=1) {
      if (!scratch) throw std::logic_error("XR RI reverse pair missing buffer");
      const size_t m=store.nclosed()*store.virt_sizes()[b];
      const size_t n=store.nclosed()*store.virt_sizes()[a];
      scratch->resize(m*n);
      blas::transpose(dst,static_cast<int>(m),static_cast<int>(n),scratch->data());
      reverse_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count();
      ++transposes;
      return scratch->data();
    }
    const double* value;
    if (dst) {
      if (a>b) throw std::logic_error("XR RI upper pair order");
      Engine::eval_vpair_full(store,a,b,dst);
      value=dst;
      ++fills;
    } else {
      value=compute();
      ++misses;
    }
    direct_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-t).count();
    return value;
  }
  ~Pass() {
    if (!profile) return;
    if (stage==1 && bank && bank->charge && fills.load()==bank->count) {
      bank->charge->materialized();
      bank->ready=true;
    }
    const auto s=std::chrono::duration<double>(Clock::now()-begin).count();
    std::fprintf(stderr,"XR_GRAM pass=%d bytes=%zu panels=%zu filled=%zu read=%zu "
                 "transpose=%zu misses=%zu gemm_core_s=%.8g transpose_core_s=%.8g wall_s=%.9g\n",
                 stage,bank ? bank->elements*sizeof(double) : 0,bank ? bank->count : 0,
                 fills.load(),reads.load(),transposes.load(),misses.load(),
                 direct_ns.load()*1.e-9,reverse_ns.load()*1.e-9,s);
    if (stage==3 && bank) bank->release();
  }
};
}} // namespace bagel::xr_gram
