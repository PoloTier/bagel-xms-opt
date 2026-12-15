// Diagonal spin-free four-body RDM action in the native real orbital-pair convention.
#ifndef BAGEL_CI_FCI_RDM4_VJP_H
#define BAGEL_CI_FCI_RDM4_VJP_H

#include <src/ci/fci/dvec.h>
#include <src/wfn/rdm.h>

namespace bagel {

// Sum the first three orbital pairs against weight, returning both orientations of the last pair.
// The CI state and its normal-ordered lower RDMs, and weight, must be identical on all MPI ranks.
std::shared_ptr<RDM<1>> rdm4_vjp(const std::shared_ptr<const Dvec>& ci, int state,
                                 const RDM<3>& weight, const RDM<2>& rdm2, const RDM<3>& rdm3);

// Inspect the effective schedule used by the last successful action on this caller's thread.
const char* last_rdm4_memory_schedule(std::size_t& rows);

}
#endif
