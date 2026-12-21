#ifndef BAGEL_GRAD_GRADEVAL_DENSITY_H
#define BAGEL_GRAD_GRADEVAL_DENSITY_H

#include <src/grad/gradeval_base.h>
#include <src/grad/gradeval_options.h>
#include <src/util/math/vectorb.h>

namespace bagel {

// Read-only response factors. The qri stored here already includes the
// separable correction. Its earlier, uncorrected value was used to build qq.
struct GradDensity {
  std::shared_ptr<const DFHalfDist> qri;
  std::shared_ptr<const Matrix> coeff;
  std::shared_ptr<const VectorB> cd0;
  std::shared_ptr<const Matrix> d1ao;
};

struct GradPlan {
  GradOptions options;
  bool streamed = false;
  size_t group = 1, requests = 1;
  uint64_t response_bytes = 0, peak_bytes = 0;
  int workers = 1;
  size_t tile = 1, ao_width = 0, aux_width = 0, aux_tile = 0;
};

GradPlan plan_gradient_group(const Geometry&, const GradOptions&, size_t nocc,
                             size_t requests, uint64_t ci_capture, bool eligible);

std::vector<std::shared_ptr<GradFile>> contract_gradient_group(
    GradEval_base&, const std::shared_ptr<const Geometry>&,
    const std::vector<GradContractTarget>&, const std::vector<GradDensity>&,
    const GradPlan&, size_t first_target);

}  // namespace bagel
#endif
