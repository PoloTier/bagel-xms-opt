#ifndef CASSCF_OPT_CASOPT_CONTEXT_H
#define CASSCF_OPT_CASOPT_CONTEXT_H

#include <src/casopt/config.h>

namespace bagel {
namespace casopt {

struct PackedWhitenedDF;

namespace detail {
inline const CasOptConfig*& tls_config_ptr() {
  static thread_local const CasOptConfig* ptr = nullptr;
  return ptr;
}
inline const CasOptConfig& default_config() {
  static const CasOptConfig def;
  return def;
}
inline const PackedWhitenedDF*& tls_packed_df_ptr() {
  static thread_local const PackedWhitenedDF* ptr = nullptr;
  return ptr;
}
}  // namespace detail

inline const CasOptConfig& active_config() {
  const CasOptConfig* p = detail::tls_config_ptr();
  return p ? *p : detail::default_config();
}

inline const PackedWhitenedDF* active_packed_df() {
  return detail::tls_packed_df_ptr();
}

struct ScopedConfigGuard {
  CasOptConfig storage;
  const CasOptConfig* prev;
  explicit ScopedConfigGuard(const CasOptConfig& cfg)
      : storage(cfg), prev(detail::tls_config_ptr()) {
    detail::tls_config_ptr() = &storage;
  }
  explicit ScopedConfigGuard(const std::shared_ptr<const PTree>& method_idata)
      : storage(parse_config(method_idata)), prev(detail::tls_config_ptr()) {
    detail::tls_config_ptr() = &storage;
  }
  ~ScopedConfigGuard() { detail::tls_config_ptr() = prev; }
  ScopedConfigGuard(const ScopedConfigGuard&) = delete;
  ScopedConfigGuard& operator=(const ScopedConfigGuard&) = delete;
};

struct ScopedPackedDFGuard {
  const PackedWhitenedDF* prev;
  explicit ScopedPackedDFGuard(const PackedWhitenedDF* ptr)
      : prev(detail::tls_packed_df_ptr()) {
    detail::tls_packed_df_ptr() = ptr;
  }
  ~ScopedPackedDFGuard() { detail::tls_packed_df_ptr() = prev; }
  ScopedPackedDFGuard(const ScopedPackedDFGuard&) = delete;
  ScopedPackedDFGuard& operator=(const ScopedPackedDFGuard&) = delete;
};

}  // namespace casopt
}  // namespace bagel

#endif  // CASSCF_OPT_CASOPT_CONTEXT_H
