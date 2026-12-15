#pragma once
// Auto-generated C++11 dual diag/general queue builder for mscaspt2_densityq.

#include <src/smith/caspt2/generated_v2/auto_v2_mscaspt2_densityq.h>

namespace bagel { namespace SMITH { namespace v2_gen {

template <class QueuePtrT, class TensorMapT, class GammaFnT>
inline QueuePtrT build_auto_v2_mscaspt2_densityq_diag(
    const bool reset, const bool diagonal, const double e0,
    const std::shared_ptr<const std::vector<double>>& eig,
    const std::array<std::shared_ptr<const IndexRange>, 3>& pindex,
    const TensorMapT& tensors, GammaFnT&& resolve_gamma,
    void* gamma_cache, bool pair_k40, bool has_weight = false,
    const ::bagel::SMITH::v2_rt::OpaqueCallback& opaque_cb = ::bagel::SMITH::v2_rt::OpaqueCallback()) {
  return ::bagel::SMITH::v2_rt::build_v2_queue(
      mscaspt2_densityq_diag::table(), reset, diagonal, e0, eig, pindex, tensors,
      std::forward<GammaFnT>(resolve_gamma), gamma_cache, pair_k40, has_weight, opaque_cb);
}

template <class QueuePtrT, class TensorMapT, class GammaFnT>
inline QueuePtrT build_auto_v2_mscaspt2_densityq_general(
    const bool reset, const bool diagonal, const double e0,
    const std::array<std::shared_ptr<const IndexRange>, 3>& pindex,
    const TensorMapT& tensors, GammaFnT&& resolve_gamma,
    void* gamma_cache, bool pair_k40, bool has_weight = false,
    const ::bagel::SMITH::v2_rt::OpaqueCallback& opaque_cb = ::bagel::SMITH::v2_rt::OpaqueCallback()) {
  return ::bagel::SMITH::v2_rt::build_v2_queue(
      mscaspt2_densityq_general::table(), reset, diagonal, e0, std::shared_ptr<const std::vector<double>>(), pindex, tensors,
      std::forward<GammaFnT>(resolve_gamma), gamma_cache, pair_k40, has_weight, opaque_cb);
}

}}}  // namespace bagel::SMITH::v2_gen
