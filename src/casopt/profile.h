#ifndef CASSCF_OPT_CASOPT_PROFILE_H
#define CASSCF_OPT_CASOPT_PROFILE_H

#include <chrono>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace bagel {
namespace casopt {

inline double now_sec() {
  using Clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

struct CasMacroProfile {
  int n_macro = 0;
  int n_micro = 0;
  double fci_transform = 0.0;
  double fci_solve_rdm = 0.0;
  double fock_core_act_qvec = 0.0;
  double metric_prep = 0.0;
  double denom_total = 0.0;
  double denom_sources = 0.0;
  double denom_vc = 0.0;
  double denom_active = 0.0;
  double micro_total = 0.0;
  double micro_half_closed = 0.0;
  double micro_half_active = 0.0;
  double micro_coulomb = 0.0;
  double micro_exchange = 0.0;
  double micro_jk1 = 0.0;
  double micro_q_resp = 0.0;
  double micro_fock_1e = 0.0;
  double micro_aughess = 0.0;
  double orbital_update = 0.0;
  double setup_total = 0.0;
  double macro_total = 0.0;
  double semicanon_total = 0.0;
  size_t fci_dav_sigmas = 0;
  size_t fci_audit_sigmas = 0;
  size_t schur_build_sigmas = 0;
  size_t schur_cg_sigmas = 0;
  size_t semicanon_sigmas = 0;
  int semicanon_direct_hit = 0;

  void print(std::ostream& os) const {
    std::ostringstream ss;
    ss << std::fixed << std::setprecision(3)
       << "    [CASOPT_PROF] macros=" << n_macro << " micros=" << n_micro
       << " setup=" << setup_total << "s"
       << " | fci_xform=" << fci_transform << "s fci_rdm=" << fci_solve_rdm << "s"
       << " fock_q=" << fock_core_act_qvec << "s metric=" << metric_prep << "s"
       << " denom=" << denom_total << "s(src=" << denom_sources
       << ",vc=" << denom_vc << ",act=" << denom_active << ")"
       << " micro=" << micro_total << "s(hc=" << micro_half_closed
       << ",ha=" << micro_half_active << ",J=" << micro_coulomb
       << ",K=" << micro_exchange << ",JK1=" << micro_jk1 << ",Q=" << micro_q_resp
       << ",1e=" << micro_fock_1e << ",ah=" << micro_aughess << ")"
       << " upd=" << orbital_update << "s"
       << " total=" << macro_total << "s"
       << " semi=" << semicanon_total << "s"
       << " | sigmas(dav=" << fci_dav_sigmas
       << ",audit=" << fci_audit_sigmas
       << ",schur_bld=" << schur_build_sigmas
       << ",schur_cg=" << schur_cg_sigmas
       << ",semi=" << semicanon_sigmas
       << ",semi_hit=" << semicanon_direct_hit << ")";
    os << ss.str() << std::endl;
  }
};

}  // namespace casopt
}  // namespace bagel

#endif  // CASSCF_OPT_CASOPT_PROFILE_H
