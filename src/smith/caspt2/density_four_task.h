#ifndef SRC_SMITH_CASPT2_DENSITY_FOUR_TASK_H
#define SRC_SMITH_CASPT2_DENSITY_FOUR_TASK_H

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>
#include <src/smith/task.h>
#include <src/smith/tensor.h>
#include <src/wfn/rdm.h>

namespace bagel {
namespace SMITH {
namespace density_four {

#include "density_four_kernels.inc"

template<std::size_t N, std::size_t... I> struct Indices : Indices<N-1, N-1, I...> {};
template<std::size_t... I> struct Indices<0, I...> {
  template<std::size_t N> static std::unique_ptr<double[]> read(
      const Tensor_<double>& tensor, const std::array<const Index*,N>& block) {
    return tensor.get_block(*block[I]...);
  }
};

// Collect in orbital order on every rank. Each get_block may fetch from its
// SMITH owner. A single active block already has the required dense layout.
template<std::size_t N>
std::unique_ptr<double[]> collect(const Tensor_<double>& tensor, const std::size_t n) {
  const auto ranges = tensor.indexrange();
  if (ranges.size() != N || !n)
    throw std::invalid_argument("direct density tensor rank or active dimension");
  std::array<std::size_t,N> selection{};
  std::array<const Index*,N> block{};
  bool single = true;
  std::size_t length = 1;
  for (std::size_t d = 0; d != N; ++d) {
    if (static_cast<std::size_t>(ranges[d].size()) != n || length > std::numeric_limits<std::size_t>::max()/n)
      throw std::invalid_argument("direct density tensor extents");
    length *= n;
    single = single && ranges[d].nblock() == 1;
  }
  std::unique_ptr<double[]> data(single ? nullptr : new double[length]);
  for (;;) {
    std::array<std::size_t,N> start{};
    std::size_t outer = 1;
    for (std::size_t d = 0; d != N; ++d) {
      block[d] = &ranges[d].range()[selection[d]];
      start[d] = block[d]->offset()-ranges[d].front().offset();
      if (d) outer *= block[d]->size();
    }
    auto chunk = Indices<N>::read(tensor,block);
    if (single) return chunk;
    const std::size_t width = block[0]->size();
    for (std::size_t row = 0; row != outer; ++row) {
      std::size_t offset = start[0], rem = row, stride = n;
      for (std::size_t d = 1; d != N; ++d) {
        offset += (start[d]+rem%block[d]->size())*stride;
        rem /= block[d]->size();
        stride *= n;
      }
      std::copy_n(chunk.get()+row*width,width,data.get()+offset);
    }
    std::size_t d = 0;
    for (; d != N; ++d) {
      if (++selection[d] != ranges[d].range().size()) break;
      selection[d] = 0;
    }
    if (d == N) return data;
  }
}

class ContractDensity final : public Task {
  using Tensor = Tensor_<double>;
  const std::shared_ptr<Tensor> output_;
  const std::shared_ptr<const Tensor> i16_, i175_, one_, two_, three_;
  const std::shared_ptr<RDM<3>> weight_;

  void compute_() override {
    if (!output_->allocated()) output_->allocate();
    const std::size_t n = weight_->norb();
    auto w16 = collect<6>(*i16_,n);
    auto w175 = collect<6>(*i175_,n);
    auto d1 = collect<2>(*one_,n);
    auto d2 = collect<4>(*two_,n);
    auto d3 = collect<6>(*three_,n);
    add_weight(n,w16.get(),w175.get(),weight_->data());
    std::vector<double> low(n*n,0.0);
    low_density(n,w16.get(),w175.get(),d1.get(),d2.get(),d3.get(),low.data(),mpi__->rank(),mpi__->size());
    if (mpi__->size() > 1) mpi__->allreduce(low.data(),low.size());
    const auto ranges = output_->indexrange();
    for (const auto& y : ranges[1])
      for (const auto& x : ranges[0]) {
        if (!output_->is_local(x,y)) continue;
        std::unique_ptr<double[]> tile(new double[x.size()*y.size()]);
        const auto ox = x.offset()-ranges[0].front().offset();
        const auto oy = y.offset()-ranges[1].front().offset();
        for (std::size_t j = 0; j != y.size(); ++j)
          std::copy_n(low.data()+ox+n*(oy+j),x.size(),tile.get()+x.size()*j);
        output_->add_block(tile,x,y);
      }
  }

public:
  ContractDensity(std::shared_ptr<Tensor> output, std::shared_ptr<const Tensor> i16,
                  std::shared_ptr<const Tensor> i175, std::shared_ptr<const Tensor> one,
                  std::shared_ptr<const Tensor> two, std::shared_ptr<const Tensor> three,
                  std::shared_ptr<RDM<3>> weight)
    : output_(output), i16_(i16), i175_(i175), one_(one), two_(two), three_(three), weight_(weight) {}
};

} // namespace density_four
} // namespace SMITH
} // namespace bagel
#endif
