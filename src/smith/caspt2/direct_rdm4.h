#ifndef BAGEL_SMITH_CASPT2_DIRECT_RDM4_H
#define BAGEL_SMITH_CASPT2_DIRECT_RDM4_H

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <src/smith/smith_info.h>

namespace bagel {
namespace SMITH {

// Both the early construction and the late consumption must choose the same
// representation. The bare variational single-state density has a different DAG.
inline bool caspt2_direct_rdm4(const SMITH_Info<double>& info) {
  const char* flag = std::getenv("BAGEL_CASPT2_DIRECT_RDM4");
  if (!flag || std::string(flag) == "0")
    return false;
  if (std::string(flag) != "1")
    throw std::invalid_argument("BAGEL_CASPT2_DIRECT_RDM4 must be 0 or 1");
  if (info.method() != "caspt2" || !info.rdm4_eval() || !info.sssr() || info.nact() == 0 ||
      !info.external_rdm().empty() || !info.ciwfn()->civectors())
    return false;
  if (!(info.do_ms() && info.ciwfn()->nstates() > 1) && info.shift() == 0.0)
    return false;
  const char* offdiag = std::getenv("BAGEL_SSSR_OFFDIAG_RDM4");
  if (offdiag && std::string(offdiag) != "f")
    return false;
  if (info.shift_imag() && info.shift() != 0.0) {
    const char* mode = std::getenv("BAGEL_DSHIFT_MODE");
    const char* full = std::getenv("BAGEL_DSHIFT_FULL_FEED");
    if ((mode && std::string(mode) != "gen") || (full && std::string(full) == "1"))
      return false;
  }
  return true;
}

} // namespace SMITH
} // namespace bagel
#endif
