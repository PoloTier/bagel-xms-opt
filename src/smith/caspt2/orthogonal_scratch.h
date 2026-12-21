// Scratch model for OrthogonalResidualContext::eval_residual_multi_rhs_chunk.
// Counts FP64 payloads. All retained thread-local vector capacities coexist.
#ifndef BAGEL_SMITH_CASPT2_ORTHOGONAL_SCRATCH_H
#define BAGEL_SMITH_CASPT2_ORTHOGONAL_SCRATCH_H

#include <src/util/parallel/xms_memory_plan.h>
#include <array>

namespace bagel { namespace SMITH { namespace CASPT2 { namespace ortho_scratch {

using xms_memory::Count;
using xms_memory::sizing::product;
using xms_memory::sizing::sum;

struct Shape {
  Count c, a, v, max_closed;
  Count rx, rh, rxx, rhh, rxh, rxxh, rxhh;
  Count rhs, threads;
  bool fuse_fcx;
};

struct Plan {
  Count step = 0;
  Count shared = 0, worker = 0, bytes = 0;
  Count forward = 0, reverse = 0;  // elements per H, dxd or that buffer
  std::array<Count,8> tile{};
  std::array<Count,5> aux{};
};

// The original 2 MiB gate is a cache policy on ONE H tile. The capacity
// limit below applies to the whole live set across all simultaneous workers.
inline Count step(Count elements, Count rhs, Count limit) {
  return elements > 2 * xms_memory::sizing::mib / 8 / rhs ? 1 : limit;
}

inline Plan plan(const Shape& d, const std::vector<size_t>& blocks,
                 Count limit) {
  using xms_memory::sizing::lp64;
  if (!d.threads || !d.rhs || !limit || limit > d.rhs)
    throw std::invalid_argument("invalid orthogonal residual RHS or worker count");
  const Count c = d.c, a = d.a, b = d.rhs, cb = d.max_closed;
  const Count a3 = product({a,a,a});
  Plan s;
  s.step = limit;
  Count vb = 0, pair = 0, off = 0;
  for (size_t i = 0; i < blocks.size(); ++i) {
    const Count u = blocks[i];
    vb = std::max(vb,u);
    for (size_t j = i; j < blocks.size(); ++j) {
      const Count w = blocks[j], uw = product({u,w});
      const Count n = product({c,c,uw}), bb = step(n,b,limit);
      if (product({c,c,std::max(u,w)}) > lp64 || product({c,uw,bb}) > lp64)
        s.step = 0;
      pair = std::max(pair,uw);
      s.forward = std::max(s.forward,product({n,bb}));
      if (i != j) {
        off = std::max(off,uw);
        s.reverse = std::max(s.reverse,product({n,bb}));
      }
    }
  }
  // MultiRhsWorkspace, summed over the original disjoint axis blocks.
  const Count vcols = sum({product({2,d.rxxh}),product({2,a3}),product({2,a}),
      product({2,d.rx}),product({3,d.rxx,a}),product({2,d.rxh,c}),product({2,c}),
      product({4,d.rx,a,c}),product({4,d.rh,a,c}),product({2,d.rh,c,c})});
  const Count ccols = sum({product({2,d.rxhh}),product({2,a3}),product({2,a}),
      product({2,d.rh}),product({4,d.rhh,c}),product({2,d.rh,a,c})});
  s.shared = sum({product({vcols,d.v,b}),product({ccols,c,b})});

  // Eight reusable tiles span stages 1 through 3. A worker can visit a
  // diagonal tile after an off-diagonal one without freeing the reverse side.
  const Count bs = product({d.rxx,pair,b}), bi = product({d.rx,c,pair,b});
  const Count bs_sw = product({d.rxx,off,b}), bi_sw = product({d.rx,c,off,b});
  const Count two_a3 = product({2,a3});
  s.tile = {{
      std::max({bs,product({d.rxh,cb,vb}),product({d.rhh,cb,cb}),product({a3,vb,b}),
                product({d.rxh,a}),product({d.rxh,d.v}),product({d.rhh,a}),two_a3,
                product({d.rh,vb}),product({d.rh,c})}),
      std::max({bs_sw,two_a3,product({d.rxh,a}),product({d.rh,c,a,b}),
                product({d.rh,c}),product({d.rh,cb,b})}),
      std::max({bi,two_a3,product({d.rxh,d.v}),product({d.rh,a,c,cb,b})}),
      std::max(bi_sw,product({d.rxh,a})),bs,bs_sw,bi,bi_sw
  }};

  // Group 1 cross-tile accumulators retain B columns even when bb shrinks.
  // The same storage also serves stages 1, 2.3, 2.4 and 2.5.
  const Count aj = product({d.rh,c,vb,c,b}), sca = d.rxh ? product({c,vb,b}) : 0;
  const Count t = product({d.rhh,a,c});
  const Count g2 = d.fuse_fcx ? bi : product({d.rx,a,pair,b});
  const Count g2_sw = d.fuse_fcx ? bi_sw : product({d.rx,a,off,b});
  const Count cross = std::max({product({d.rx,c}),product({d.rx,vb,b}),
                                product({d.rx,vb,c,a,b})});
  s.aux = {{
      std::max({aj,t,g2,cross,product({d.rxx,vb}),product({d.rxx,vb,a,b})}),
      std::max({off ? aj : 0,t,g2,cross}),
      std::max({a3,sca,g2_sw}),
      std::max({a3,off ? sca : 0,bs}),
      product({d.rhh,c})
  }};
  s.worker = product({3,sum({s.forward,s.reverse})});
  for (const auto n : s.tile) s.worker = sum({s.worker,n});
  for (const auto n : s.aux) s.worker = sum({s.worker,n});
  s.bytes = xms_memory::sizing::fp64({sum({s.shared,product({s.worker,d.threads})})});
  return s;
}

inline Plan choose(const Shape& d, const std::vector<size_t>& blocks, Count available) {
  Plan trial;
  for (Count width = d.rhs; width; --width) {
    trial = plan(d,blocks,width);
    if (trial.step && trial.bytes <= available) return trial;
  }
  trial.step = 0;
  return trial;
}

} } } }
#endif
