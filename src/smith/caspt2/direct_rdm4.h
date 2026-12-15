#ifndef BAGEL_SMITH_CASPT2_DIRECT_RDM4_H
#define BAGEL_SMITH_CASPT2_DIRECT_RDM4_H

#include <cstdlib>
#include <stdexcept>
#include <string>
#include <src/smith/smith_info.h>
#include <src/smith/smith_opt_config.h>

namespace bagel {
namespace SMITH {

// Both the early construction and the late consumption must choose the same
// representation. The bare variational single-state density has a different DAG.
inline bool caspt2_direct_rdm4(const SMITH_Info<double>& info) {
  const auto& cfg = smith_opt::active_config();
  if (!cfg.enabled || !cfg.direct_rdm4)
    return false;
  if (info.method() != "caspt2" || !info.rdm4_eval() || !info.sssr() || info.nact() == 0 ||
      !info.external_rdm().empty() || !info.ciwfn()->civectors())
    return false;
  if (!(info.do_ms() && info.ciwfn()->nstates() > 1) && info.shift() == 0.0)
    return false;
  if (cfg.sssr_offdiag_rdm4 != "f")
    return false;
  if (info.shift_imag() && info.shift() != 0.0) {
    if (cfg.dshift_mode != "gen" || cfg.dshift_full_feed)
      return false;
  }
  return true;
}

} // namespace SMITH
} // namespace bagel
#endif
