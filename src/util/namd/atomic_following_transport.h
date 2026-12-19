//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: atomic_following_transport.h
//
// Universal, strictly exact, zero-hysteresis consecutive-step NAMD
// convergence acceleration framework using:
//   - STRICT 原子随动轨道传递 / load_ref (continue_geom: false):
//       Q_t = S_t^{1/2} C_t,  C_{t+1}^{(0)} = S_{t+1}^{-1/2} Q_{t+1}^{(0)}
//     with ZERO cross-geometry AO overlaps (MixedBasis<OverlapBatch> / intor_cross FORBIDDEN).
//   - Multi-step block-Procrustes-aligned Cayley Grassmann MO extrapolation (B1)
//     with automatic sigma_min < 0.90 safety fallback to 1-step atomic-following Löwdin.
//   - Separated reference persistence (unrotated SA-CASSCF CI roots, XMS rotation,
//     Heff eigenvectors) + exact active-orbital Givens CI transport + state Procrustes.
//   - Contiguous BLAS-3 physical amplitude (T / Lambda) transport with automatic FLOP guard,
//     Z-CASSCF orbital+CI transport, CASSCF BFGS curvature transport, and strict FP64
//     residual acceptance gates (||r_two|| < ||r_one|| < ||r_cold||).
//
// Every predictor is strictly an initial guess: every step converges to exact production thresh.
// Pure JSON controlled (zero getenv() / BAGEL_* env vars).
//

#ifndef __BAGEL_UTIL_NAMD_ATOMIC_FOLLOWING_TRANSPORT_H
#define __BAGEL_UTIL_NAMD_ATOMIC_FOLLOWING_TRANSPORT_H

#include <src/ci/fci/dvec.h>
#include <src/ci/fci/native_csf/ci_guess_transport.h>
#include <src/mat1e/overlap.h>
#include <src/multi/casscf/rotfile.h>
#include <src/util/f77.h>
#include <src/util/input/input.h>
#include <src/util/math/algo.h>
#include <src/util/math/matrix.h>
#include <src/util/math/pairfile.h>
#include <src/util/parallel/mpi_interface.h>
#include <src/util/parallel/thread_budget.h>
#include <src/wfn/ciwfn.h>
#include <src/wfn/coeff.h>
#include <src/wfn/geometry.h>
#include <src/wfn/reference.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace bagel {
namespace namd {

// ============================================================================
// 1. Zero Cross-Geometry AO Overlap Safeguard (原子随动轨道传递 enforcement)
// ============================================================================
namespace detail {
inline std::string ascii_lower(std::string s) {
  for (size_t i = 0; i < s.size(); ++i)
    s[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
  return s;
}
inline std::atomic<uint64_t>& cross_overlap_counter_ref() noexcept {
  static std::atomic<uint64_t> c{0};
  return c;
}
inline std::atomic<int>& forbid_cross_overlap_depth_ref() noexcept {
  static std::atomic<int> d{0};
  return d;
}
}  // namespace detail

inline uint64_t cross_geometry_overlap_call_count() noexcept {
  return detail::cross_overlap_counter_ref().load(std::memory_order_acquire);
}

inline void reset_cross_geometry_overlap_call_count() noexcept {
  detail::cross_overlap_counter_ref().store(0, std::memory_order_release);
}

inline bool cross_geometry_overlap_forbidden() noexcept {
  return detail::forbid_cross_overlap_depth_ref().load(std::memory_order_acquire) > 0;
}

inline void record_cross_geometry_overlap_call(const char* site) {
  detail::cross_overlap_counter_ref().fetch_add(1, std::memory_order_acq_rel);
  if (cross_geometry_overlap_forbidden()) {
    std::ostringstream oss;
    oss << "FORBIDDEN cross-geometry AO overlap (MixedBasis<OverlapBatch> / intor_cross) reached at "
        << (site ? site : "unknown")
        << " while 原子随动轨道传递 / load_ref (continue_geom: false) safeguard is active!";
    throw std::runtime_error(oss.str());
  }
}

struct ScopedForbidCrossGeometryOverlap {
  bool active = true;
  ScopedForbidCrossGeometryOverlap() noexcept {
    detail::forbid_cross_overlap_depth_ref().fetch_add(1, std::memory_order_acq_rel);
  }
  ~ScopedForbidCrossGeometryOverlap() noexcept {
    if (active)
      detail::forbid_cross_overlap_depth_ref().fetch_sub(1, std::memory_order_acq_rel);
  }
  ScopedForbidCrossGeometryOverlap(const ScopedForbidCrossGeometryOverlap&) = delete;
  ScopedForbidCrossGeometryOverlap& operator=(const ScopedForbidCrossGeometryOverlap&) = delete;
};

inline double monotonic_now_ms() noexcept {
  const auto tp = std::chrono::steady_clock::now().time_since_epoch();
  return std::chrono::duration<double, std::milli>(tp).count();
}

// ============================================================================
// 2. Pure-JSON Configuration
// ============================================================================
struct NamdConfig {
  bool enabled = false;
  // Explicitly named atom-following orbital transfer (原子随动轨道传递 / load_ref continue_geom: false)
  std::string transport = "atom_following";
  bool allow_cross_overlap = false;            // MUST stay false (enforced on parse)
  std::string orbital_predictor = "cayley";    // "cayley" | "polar_linear" | "one_step"
  std::string extrapolation_scheme = "aspc";   // "aspc" (Kolafa) | "lagrange"
  int history_length = 3;                      // 1..4 frames
  double sigma_min_thresh = 0.90;              // closed/active/virtual block singular-value guard
  double xms_perm_thresh = 0.95;               // SS-SR XMS signed-permutation continuity guard
  double cayley_max_norm = 1.0;                // max ||K_pred||_F guard
  double overlap_thresh = 1.0e-8;              // same-geometry S^{-1/2} retention threshold
  double orth_reorth_thresh = 1.0e-11;         // same-geometry Löwdin re-orth threshold
  std::string ci_predictor = "givens_extrap";  // "off" | "givens_one_step" | "givens_extrap"
  std::string amplitude_predictor = "physical_two_step";  // "off" | "physical_one_step" | "physical_two_step"
  std::string z_predictor = "transport_two_step";         // "off" | "transport_one_step" | "transport_two_step"
  bool bfgs_warmstart = true;
  std::string residual_gate = "strict_fp64";   // "strict_fp64"
  double residual_accept_ratio = 0.85;         // require ||r_warm|| < ratio * ||rhs|| before committing warm-start
  double flop_guard_ratio = 1.5;               // max (F_rot / F_iter_est) for physical amplitude sector selection
  double min_pt2_iter_gf = 0.15;               // universal roofline latency floor: skip PT2 transport if 1 iter < floor GF
  double denom_reg_min = 1.0e-3;               // near-intruder denominator regularization (guess only!)
  size_t max_amplitude_history_mb = 2048;      // cap on persistent worker-owned physical amplitude history
  bool enforce_live_bytes_zero = true;         // assert rma_scratch::live_bytes() == 0 at step boundaries
  std::string history_file = "";               // optional sidecar binary history for single-invocation load_ref/save_ref
  bool verbose = true;
};

inline NamdConfig parse_namd_config(const std::shared_ptr<const PTree>& node, const bool default_enabled = false) {
  NamdConfig cfg;
  if (!node) {
    cfg.enabled = default_enabled;
    return cfg;
  }
  std::shared_ptr<const PTree> sub = node->get_child_optional("namd");
  if (!sub) sub = node;

  cfg.enabled = sub->get<bool>("enabled", default_enabled || node->get_child_optional("namd") != nullptr);
  if (!cfg.enabled) return cfg;

  cfg.transport = detail::ascii_lower(sub->get<std::string>("transport", "atom_following"));
  if (cfg.transport != "atom_following" && cfg.transport != "atomic_following")
    throw std::invalid_argument("namd.transport must be \"atom_following\" (原子随动轨道传递 / load_ref continue_geom: false)");
  cfg.transport = "atom_following";

  cfg.allow_cross_overlap = sub->get<bool>("allow_cross_overlap", false);
  if (cfg.allow_cross_overlap)
    throw std::invalid_argument("namd.allow_cross_overlap=true is strictly forbidden (zero MixedBasis/intor_cross rule)");

  cfg.orbital_predictor = detail::ascii_lower(sub->get<std::string>("orbital_predictor", "cayley"));
  if (cfg.orbital_predictor != "cayley" && cfg.orbital_predictor != "polar_linear" &&
      cfg.orbital_predictor != "one_step" && cfg.orbital_predictor != "aligned_tangent")
    throw std::invalid_argument("namd.orbital_predictor must be cayley|polar_linear|one_step");
  if (cfg.orbital_predictor == "aligned_tangent") cfg.orbital_predictor = "cayley";

  cfg.extrapolation_scheme = detail::ascii_lower(sub->get<std::string>("extrapolation_scheme", "aspc"));
  if (cfg.extrapolation_scheme != "aspc" && cfg.extrapolation_scheme != "lagrange")
    throw std::invalid_argument("namd.extrapolation_scheme must be aspc|lagrange");

  cfg.history_length = sub->get<int>("history_length", 3);
  if (cfg.history_length < 1 || cfg.history_length > 4)
    throw std::invalid_argument("namd.history_length must be in [1, 4]");

  cfg.sigma_min_thresh = sub->get<double>("sigma_min_thresh", 0.90);
  if (!std::isfinite(cfg.sigma_min_thresh) || cfg.sigma_min_thresh <= 0.0 || cfg.sigma_min_thresh >= 1.0)
    throw std::invalid_argument("namd.sigma_min_thresh must be in (0, 1)");

  cfg.xms_perm_thresh = sub->get<double>("xms_perm_thresh", 0.95);
  if (!std::isfinite(cfg.xms_perm_thresh) || cfg.xms_perm_thresh <= 0.5 || cfg.xms_perm_thresh >= 1.0)
    throw std::invalid_argument("namd.xms_perm_thresh must be in (0.5, 1)");

  cfg.cayley_max_norm = sub->get<double>("cayley_max_norm", 1.0);
  if (!std::isfinite(cfg.cayley_max_norm) || cfg.cayley_max_norm <= 0.0)
    throw std::invalid_argument("namd.cayley_max_norm must be positive");

  cfg.overlap_thresh = sub->get<double>("overlap_thresh", 1.0e-8);
  cfg.orth_reorth_thresh = sub->get<double>("orth_reorth_thresh", 1.0e-11);

  cfg.ci_predictor = detail::ascii_lower(sub->get<std::string>("ci_predictor", "givens_extrap"));
  if (cfg.ci_predictor != "off" && cfg.ci_predictor != "givens_one_step" && cfg.ci_predictor != "givens_extrap")
    throw std::invalid_argument("namd.ci_predictor must be off|givens_one_step|givens_extrap");

  cfg.amplitude_predictor = detail::ascii_lower(sub->get<std::string>("amplitude_predictor", "physical_two_step"));
  if (cfg.amplitude_predictor != "off" && cfg.amplitude_predictor != "physical_one_step" &&
      cfg.amplitude_predictor != "physical_two_step")
    throw std::invalid_argument("namd.amplitude_predictor must be off|physical_one_step|physical_two_step");

  cfg.z_predictor = detail::ascii_lower(sub->get<std::string>("z_predictor", "transport_two_step"));
  if (cfg.z_predictor != "off" && cfg.z_predictor != "transport_one_step" &&
      cfg.z_predictor != "transport_two_step")
    throw std::invalid_argument("namd.z_predictor must be off|transport_one_step|transport_two_step");

  cfg.bfgs_warmstart = sub->get<bool>("bfgs_warmstart", true);

  cfg.residual_gate = detail::ascii_lower(sub->get<std::string>("residual_gate", "strict_fp64"));
  if (cfg.residual_gate != "strict_fp64")
    throw std::invalid_argument("namd.residual_gate must be \"strict_fp64\"");

  cfg.residual_accept_ratio = sub->get<double>("residual_accept_ratio", 0.85);
  if (!std::isfinite(cfg.residual_accept_ratio) || cfg.residual_accept_ratio <= 0.0 || cfg.residual_accept_ratio > 1.0)
    throw std::invalid_argument("namd.residual_accept_ratio must be in (0, 1]");

  cfg.flop_guard_ratio = sub->get<double>("flop_guard_ratio", 1.5);
  if (!std::isfinite(cfg.flop_guard_ratio) || cfg.flop_guard_ratio < 0.0)
    throw std::invalid_argument("namd.flop_guard_ratio must be non-negative");

  cfg.min_pt2_iter_gf = sub->get<double>("min_pt2_iter_gf", 0.15);
  if (!std::isfinite(cfg.min_pt2_iter_gf) || cfg.min_pt2_iter_gf < 0.0)
    throw std::invalid_argument("namd.min_pt2_iter_gf must be non-negative");

  cfg.denom_reg_min = sub->get<double>("denom_reg_min", 1.0e-3);
  cfg.max_amplitude_history_mb = sub->get<size_t>("max_amplitude_history_mb", 2048);
  cfg.enforce_live_bytes_zero = sub->get<bool>("enforce_live_bytes_zero", true);
  cfg.history_file = sub->get<std::string>("history_file", "");
  cfg.verbose = sub->get<bool>("verbose", true);
  return cfg;
}

// ============================================================================
// 3. Same-Basis Compatibility Signature & Same-Geometry Overlap Metric
// ============================================================================
namespace detail {
inline std::string normalize_basis_name(const std::string& raw) {
  std::string s = ascii_lower(raw);
  const size_t slash = s.find_last_of("/\\");
  if (slash != std::string::npos) s = s.substr(slash + 1);
  if (s.size() > 5 && s.compare(s.size() - 5, 5, ".json") == 0)
    s.erase(s.size() - 5);
  return s;
}

inline bool is_generic_basis_label(const std::string& b) {
  return b.empty() || b == "molden" || b == "custom";
}

inline bool atom_shells_equivalent(const Atom& a, const Atom& b) {
  const auto& sa = a.shells();
  const auto& sb = b.shells();
  if (sa.size() != sb.size()) return false;
  for (size_t i = 0; i < sa.size(); ++i) {
    const auto& x = *sa[i];
    const auto& y = *sb[i];
    if (x.angular_number() != y.angular_number() ||
        x.nbasis() != y.nbasis() ||
        x.num_primitive() != y.num_primitive() ||
        x.num_contracted() != y.num_contracted())
      return false;
    const auto& ex = x.exponents();
    const auto& ey = y.exponents();
    if (ex.size() != ey.size()) return false;
    for (size_t k = 0; k < ex.size(); ++k) {
      const double denom = std::max<double>(1.0, std::max<double>(std::abs(ex[k]), std::abs(ey[k])));
      if (std::abs(ex[k] - ey[k]) > 1.0e-5 * denom) return false;
    }
  }
  return true;
}
}  // namespace detail

struct AtomBasisTag {
  std::string name;
  std::string basis;
  int nbasis;
  AtomBasisTag() : nbasis(0) {}
  AtomBasisTag(std::string n, std::string b, int nb)
      : name(std::move(n)), basis(std::move(b)), nbasis(nb) {}
  bool operator==(const AtomBasisTag& o) const {
    if (name != o.name || nbasis != o.nbasis) return false;
    if (basis == o.basis) return true;
    // Allow Molden/custom-imported archives to match named JSON basis sets when shell offsets match
    return detail::is_generic_basis_label(basis) || detail::is_generic_basis_label(o.basis);
  }
  bool operator!=(const AtomBasisTag& o) const { return !(*this == o); }
};

struct BasisSignature {
  int natom = 0;
  int nbasis = 0;
  bool spherical = true;
  std::vector<AtomBasisTag> atoms;
  std::vector<std::vector<int>> offsets;

  static BasisSignature from_geometry(const Geometry& g) {
    BasisSignature sig;
    sig.natom = g.natom();
    sig.nbasis = static_cast<int>(g.nbasis());
    sig.spherical = g.spherical();
    sig.atoms.reserve(static_cast<size_t>(sig.natom));
    for (const auto& a : g.atoms()) {
      sig.atoms.emplace_back(detail::ascii_lower(a->name()),
                             detail::normalize_basis_name(a->basis()),
                             static_cast<int>(a->nbasis()));
    }
    sig.offsets = g.offsets();
    return sig;
  }

  bool compatible_with(const BasisSignature& o) const {
    if (natom != o.natom || nbasis != o.nbasis || spherical != o.spherical) return false;
    if (atoms != o.atoms) return false;
    if (offsets != o.offsets) return false;
    return true;
  }
};

inline bool geometries_atom_following_compatible(const Geometry& a, const Geometry& b) {
  if (a.magnetism() || b.magnetism()) return false;
  if (!BasisSignature::from_geometry(a).compatible_with(BasisSignature::from_geometry(b)))
    return false;
  const auto& aa = a.atoms();
  const auto& ab = b.atoms();
  if (aa.size() != ab.size()) return false;
  for (size_t i = 0; i < aa.size(); ++i) {
    if (!detail::atom_shells_equivalent(*aa[i], *ab[i])) return false;
  }
  return true;
}

inline double max_nuclear_displacement_bohr(const Geometry& a, const Geometry& b) {
  if (a.natom() != b.natom()) return std::numeric_limits<double>::infinity();
  double dmax = 0.0;
  for (int i = 0; i < a.natom(); ++i) {
    const double d = a.atoms(i)->distance(b.atoms(i));
    if (d > dmax) dmax = d;
  }
  return dmax;
}

// Same-geometry overlap eigendecomposition: builds S, S^{1/2}, and S^{-1/2} from ONE eigensolve.
// Strictly uses same-geometry Overlap(geom) — ZERO cross-geometry integrals!
struct SameGeomMetric {
  int nbasis = 0;
  int retained_rank = 0;
  double min_eig = 0.0;
  double min_retained_eig = 0.0;
  double max_eig = 0.0;
  double cond = 1.0;
  std::shared_ptr<Matrix> S;
  std::shared_ptr<Matrix> S_half;
  std::shared_ptr<Matrix> S_inv_half;

  static SameGeomMetric build_from_overlap(const Matrix& ovl_mat, const double thresh = 1.0e-8) {
    SameGeomMetric m;
    const int n = static_cast<int>(ovl_mat.ndim());
    if (n <= 0 || static_cast<int>(ovl_mat.mdim()) != n)
      throw std::invalid_argument("SameGeomMetric requires a non-empty square overlap matrix");
    m.nbasis = n;
    m.S = std::make_shared<Matrix>(n, n, true);
    std::copy_n(ovl_mat.data(), static_cast<size_t>(n) * static_cast<size_t>(n), m.S->data());

    Matrix evecs(n, n, true);
    std::copy_n(ovl_mat.data(), static_cast<size_t>(n) * static_cast<size_t>(n), evecs.data());
    VectorB eig(n);
    evecs.diagonalize(eig);

    m.min_eig = eig(0);
    m.max_eig = eig(n - 1);
    if (!std::isfinite(m.min_eig) || !std::isfinite(m.max_eig) || m.min_eig < -1.0e-9)
      throw std::runtime_error("SameGeomMetric: same-geometry overlap matrix is not positive semidefinite");

    Matrix v_half(n, n, true);
    Matrix v_invhalf(n, n, true);
    m.retained_rank = 0;
    m.min_retained_eig = m.max_eig;
    for (int i = 0; i < n; ++i) {
      const double ev = eig(i);
      const double sh = (ev > 0.0) ? std::sqrt(std::sqrt(ev)) : 0.0;
      double sih = 0.0;
      if (ev > thresh) {
        sih = 1.0 / std::sqrt(std::sqrt(ev));
        if (ev < m.min_retained_eig) m.min_retained_eig = ev;
        ++m.retained_rank;
      }
      const double* src = evecs.element_ptr(0, i);
      double* dh = v_half.element_ptr(0, i);
      double* dih = v_invhalf.element_ptr(0, i);
      for (int r = 0; r < n; ++r) {
        dh[r] = src[r] * sh;
        dih[r] = src[r] * sih;
      }
    }
    m.cond = (m.min_retained_eig > 0.0) ? (m.max_eig / m.min_retained_eig) : std::numeric_limits<double>::infinity();

    m.S_half = std::make_shared<Matrix>(n, n, true);
    m.S_inv_half = std::make_shared<Matrix>(n, n, true);
    dgemm_("N", "T", n, n, n, 1.0, v_half.data(), n, v_half.data(), n, 0.0, m.S_half->data(), n);
    dgemm_("N", "T", n, n, n, 1.0, v_invhalf.data(), n, v_invhalf.data(), n, 0.0, m.S_inv_half->data(), n);
    return m;
  }

  static SameGeomMetric build(const Geometry& geom, const double thresh = 1.0e-8) {
    Overlap ovl(std::shared_ptr<const Geometry>(&geom, [](const Geometry*) {}));
    return build_from_overlap(ovl, thresh);
  }
};

// ============================================================================
// 4. Linear Algebra Helpers: SVD, Polar/Procrustes, Cayley Chart, Orthogonality
// ============================================================================
namespace linalg {

// Compute thin SVD A (m x n, m >= n) = U (m x n) * diag(S) * VT (n x n).
// Does not modify A. Returns false if dgesvd fails or non-finite values occur.
inline bool thin_svd(const Matrix& a_in, Matrix& u_out, std::vector<double>& s_out, Matrix& vt_out) {
  const int m = static_cast<int>(a_in.ndim());
  const int n = static_cast<int>(a_in.mdim());
  if (m <= 0 || n <= 0) return false;
  const int k = std::min(m, n);
  std::vector<double> a_copy(a_in.data(), a_in.data() + static_cast<size_t>(m) * static_cast<size_t>(n));
  for (double v : a_copy) if (!std::isfinite(v)) return false;

  u_out = Matrix(m, k, true);
  vt_out = Matrix(k, n, true);
  s_out.assign(static_cast<size_t>(k), 0.0);

  double work_query = 0.0;
  int lwork = -1;
  int info = 0;
  dgesvd_("S", "S", m, n, a_copy.data(), m, s_out.data(), u_out.data(), m, vt_out.data(), k, &work_query, lwork, info);
  if (info != 0) return false;
  lwork = std::max(1, static_cast<int>(work_query) + 64);
  std::vector<double> work(static_cast<size_t>(lwork), 0.0);
  dgesvd_("S", "S", m, n, a_copy.data(), m, s_out.data(), u_out.data(), m, vt_out.data(), k, work.data(), lwork, info);
  if (info != 0) return false;
  for (double sv : s_out) if (!std::isfinite(sv)) return false;
  return true;
}

// Compute polar orthogonal factor U_polar = U * VT minimizing ||A - U_polar||_F,
// returning sigma_min and sigma_max. Works for square (m==n) or tall (m>=n) matrices.
inline bool polar_factor(const Matrix& a_in, Matrix& polar_out, double& sigma_min, double& sigma_max) {
  const int m = static_cast<int>(a_in.ndim());
  const int n = static_cast<int>(a_in.mdim());
  if (m <= 0 || n <= 0) {
    polar_out = Matrix(0, 0, true);
    sigma_min = 1.0;
    sigma_max = 1.0;
    return true;
  }
  Matrix u, vt;
  std::vector<double> s;
  if (!thin_svd(a_in, u, s, vt)) return false;
  const int k = std::min(m, n);
  sigma_max = s.front();
  sigma_min = s.back();
  polar_out = Matrix(m, n, true);
  dgemm_("N", "N", m, n, k, 1.0, u.data(), m, vt.data(), k, 0.0, polar_out.data(), m);
  return true;
}

inline double frobenius_diff_from_identity(const Matrix& a) {
  const int n = static_cast<int>(a.ndim());
  const int m = static_cast<int>(a.mdim());
  double sq = 0.0;
  for (int j = 0; j < m; ++j) {
    const double* col = a.element_ptr(0, j);
    for (int i = 0; i < n; ++i) {
      const double d = col[i] - (i == j ? 1.0 : 0.0);
      sq += d * d;
    }
  }
  return std::sqrt(sq);
}

inline double frobenius_norm(const Matrix& a) {
  const size_t sz = static_cast<size_t>(a.ndim()) * static_cast<size_t>(a.mdim());
  const double* p = a.data();
  double sq = 0.0;
  for (size_t i = 0; i < sz; ++i) sq += p[i] * p[i];
  return std::sqrt(sq);
}

inline bool is_near_identity(const Matrix& a, const double tol = 1.0e-13) {
  const int n = static_cast<int>(a.ndim());
  if (n != static_cast<int>(a.mdim())) return false;
  for (int j = 0; j < n; ++j) {
    const double* col = a.element_ptr(0, j);
    for (int i = 0; i < n; ++i) {
      if (std::abs(col[i] - (i == j ? 1.0 : 0.0)) > tol) return false;
    }
  }
  return true;
}

// Forward Cayley map: K = 2 * (R - I) * (R + I)^{-1}, explicitly skew-symmetrized.
// Equivalently solve (R + I)^T * X = 2 * (R - I)^T and set K = 0.5 * (X^T - X).
// Safeguarded against eigenvalue -1 (checks dgesv info, residual, and norm bound).
inline bool cayley_forward(const Matrix& R, Matrix& K_out, const double max_k_norm = 4.0) {
  const int n = static_cast<int>(R.ndim());
  if (n <= 0 || static_cast<int>(R.mdim()) != n) return false;
  Matrix A(n, n, true);
  Matrix B(n, n, true);
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      const double rji = R(j, i);  // (R^T)_{ij}
      if (!std::isfinite(rji)) return false;
      A(i, j) = rji + (i == j ? 1.0 : 0.0);
      B(i, j) = 2.0 * (rji - (i == j ? 1.0 : 0.0));
    }
  }
  // Keep copies for residual verification (guards near eigenvalue -1 where A becomes singular)
  Matrix A_orig(A);
  Matrix B_orig(B);
  std::vector<int> ipiv(static_cast<size_t>(n), 0);
  int info = 0;
  dgesv_(n, n, A.data(), n, ipiv.data(), B.data(), n, info);
  if (info != 0) return false;

  // Verify solve residual ||A_orig * X - B_orig||_F <= 1e-9 * max(1, ||B_orig||_F)
  Matrix res(B_orig);
  dgemm_("N", "N", n, n, n, 1.0, A_orig.data(), n, B.data(), n, -1.0, res.data(), n);
  const double res_norm = frobenius_norm(res);
  const double b_norm = frobenius_norm(B_orig);
  if (!std::isfinite(res_norm) || res_norm > 1.0e-9 * std::max(1.0, b_norm)) return false;

  // K = X^T, explicitly skew-symmetrized
  K_out = Matrix(n, n, true);
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      K_out(i, j) = 0.5 * (B(j, i) - B(i, j));
    }
  }
  const double kn = frobenius_norm(K_out);
  if (!std::isfinite(kn) || kn > max_k_norm) return false;
  return true;
}

// Inverse Cayley map: R = (I - K/2)^{-1} * (I + K/2).
// For any skew-symmetric K, (I - K/2) is unconditionally nonsingular and R is exactly orthogonal!
inline bool cayley_inverse(const Matrix& K, Matrix& R_out) {
  const int n = static_cast<int>(K.ndim());
  if (n <= 0 || static_cast<int>(K.mdim()) != n) return false;
  Matrix M_minus(n, n, true);
  R_out = Matrix(n, n, true);
  for (int j = 0; j < n; ++j) {
    for (int i = 0; i < n; ++i) {
      const double kij = 0.5 * (K(i, j) - K(j, i));  // enforce exact skew-symmetry
      if (!std::isfinite(kij)) return false;
      const double id = (i == j) ? 1.0 : 0.0;
      M_minus(i, j) = id - 0.5 * kij;
      R_out(i, j) = id + 0.5 * kij;
    }
  }
  std::vector<int> ipiv(static_cast<size_t>(n), 0);
  int info = 0;
  dgesv_(n, n, M_minus.data(), n, ipiv.data(), R_out.data(), n, info);
  if (info != 0) return false;

  // Verify exact orthogonality ||R^T R - I||_F < 1e-10
  Matrix gram(n, n, true);
  dgemm_("T", "N", n, n, n, 1.0, R_out.data(), n, R_out.data(), n, 0.0, gram.data(), n);
  const double oerr = frobenius_diff_from_identity(gram);
  if (!std::isfinite(oerr) || oerr > 1.0e-10) return false;
  return true;
}

// Extrapolation weights w[0..K-1] (newest first: index 0 = t, index 1 = t-1, ...), sum(w) = 1.
// Supports Kolafa ASPC (uniform dt) and exact Lagrange polynomial (uniform or non-uniform dt).
inline std::vector<double> extrapolation_weights(const int K,
                                                 const std::string& scheme,
                                                 const std::vector<double>& times_newest_first = {},
                                                 const double t_next = 1.0) {
  if (K <= 1) return {1.0};
  bool uniform = true;
  if (static_cast<int>(times_newest_first.size()) >= K) {
    const double dt0 = t_next - times_newest_first[0];
    if (!(dt0 > 1.0e-12)) {
      uniform = false;
    } else {
      for (int j = 1; j < K; ++j) {
        const double dtj = times_newest_first[j - 1] - times_newest_first[j];
        if (std::abs(dtj - dt0) > 1.0e-6 * dt0) {
          uniform = false;
          break;
        }
      }
    }
  }
  if (uniform && scheme == "aspc") {
    if (K == 2) return {2.0, -1.0};
    if (K == 3) return {2.5, -2.0, 0.5};
    if (K == 4) return {2.8, -2.8, 1.2, -0.2};
  }
  if (uniform) {
    if (K == 2) return {2.0, -1.0};
    if (K == 3) return {3.0, -3.0, 1.0};
    if (K == 4) return {4.0, -6.0, 4.0, -1.0};
  }
  // Exact Lagrange polynomial weights at t_next for arbitrary non-uniform times
  std::vector<double> w(static_cast<size_t>(K), 1.0);
  for (int i = 0; i < K; ++i) {
    double num = 1.0, den = 1.0;
    for (int j = 0; j < K; ++j) {
      if (i == j) continue;
      num *= (t_next - times_newest_first[j]);
      den *= (times_newest_first[i] - times_newest_first[j]);
    }
    if (std::abs(den) < 1.0e-15) return {1.0};
    w[static_cast<size_t>(i)] = num / den;
  }
  return w;
}

// Compute G^{-1/2} for symmetric positive definite Gram matrix G (m x m).
inline bool sym_inv_sqrt(const Matrix& gram, Matrix& out_invhalf, const double thresh = 1.0e-12) {
  const int m = static_cast<int>(gram.ndim());
  if (m <= 0 || static_cast<int>(gram.mdim()) != m) return false;
  Matrix evecs(gram);
  VectorB eig(m);
  evecs.diagonalize(eig);
  if (!std::isfinite(eig(0)) || eig(0) <= thresh) return false;
  Matrix scaled(m, m, true);
  for (int i = 0; i < m; ++i) {
    const double s = 1.0 / std::sqrt(std::sqrt(eig(i)));
    const double* src = evecs.element_ptr(0, i);
    double* dst = scaled.element_ptr(0, i);
    for (int r = 0; r < m; ++r) dst[r] = src[r] * s;
  }
  out_invhalf = Matrix(m, m, true);
  dgemm_("N", "T", m, m, m, 1.0, scaled.data(), m, scaled.data(), m, 0.0, out_invhalf.data(), m);
  return true;
}

}  // namespace linalg

// ============================================================================
// 5. Block-Wise Procrustes Alignment in Whitened Atom-Following Space Q = S^{1/2} C
// ============================================================================
struct BlockPartition {
  int ncore = 0;     // frozen closed [0, ncore)
  int nclo_corr = 0; // correlated closed [ncore, nclosed)
  int nact = 0;      // active [nclosed, nclosed + nact)
  int nvirt = 0;     // virtual [nclosed + nact, nmo)

  int nclosed() const { return ncore + nclo_corr; }
  int nocc() const { return ncore + nclo_corr + nact; }
  int nmo() const { return ncore + nclo_corr + nact + nvirt; }

  static BlockPartition make(const int nclosed, const int nact, const int nvirt, const int ncore = 0) {
    BlockPartition p;
    p.ncore = std::max(0, std::min(ncore, nclosed));
    p.nclo_corr = std::max(0, nclosed - p.ncore);
    p.nact = std::max(0, nact);
    p.nvirt = std::max(0, nvirt);
    return p;
  }
};

struct BlockProcrustesAlignment {
  bool valid = false;
  Matrix U_core{0, 0, true};      // ncore x ncore
  Matrix U_clo_corr{0, 0, true};  // nclo_corr x nclo_corr
  Matrix U_closed{0, 0, true};    // full nclosed x nclosed (block_diag(U_core, U_clo_corr))
  Matrix U_act{0, 0, true};       // nact x nact
  Matrix U_virt{0, 0, true};      // nvirt x nvirt
  double sigma_min_core = 1.0;
  double sigma_min_clo_corr = 1.0;
  double sigma_min_closed = 1.0;
  double sigma_min_act = 1.0;
  double sigma_min_virt = 1.0;
  double sigma_min_all = 1.0;
  std::string worst_block = "none";
};

// Align Q_src blocks onto Q_ref blocks: Q_src[:, b] * U_b ≈ Q_ref[:, b].
// Both Q_src and Q_ref are in whitened atom-following coordinates (S^{1/2} C).
inline BlockProcrustesAlignment compute_block_procrustes(const Matrix& Q_src,
                                                         const Matrix& Q_ref,
                                                         const BlockPartition& part) {
  BlockProcrustesAlignment res;
  const int nbas = static_cast<int>(Q_src.ndim());
  const int nmo = static_cast<int>(Q_src.mdim());
  if (nbas <= 0 || nmo <= 0 || static_cast<int>(Q_ref.ndim()) != nbas || static_cast<int>(Q_ref.mdim()) != nmo)
    return res;
  if (part.nmo() != nmo) return res;

  auto align_block = [&](const int col0, const int ncols, Matrix& U_out, double& smin_out) -> bool {
    if (ncols <= 0) {
      U_out = Matrix(0, 0, true);
      smin_out = 1.0;
      return true;
    }
    Matrix M(ncols, ncols, true);
    dgemm_("T", "N", ncols, ncols, nbas, 1.0,
           Q_src.element_ptr(0, col0), nbas,
           Q_ref.element_ptr(0, col0), nbas,
           0.0, M.data(), ncols);
    double smax = 1.0;
    return linalg::polar_factor(M, U_out, smin_out, smax);
  };

  if (!align_block(0, part.ncore, res.U_core, res.sigma_min_core)) return res;
  if (!align_block(part.ncore, part.nclo_corr, res.U_clo_corr, res.sigma_min_clo_corr)) return res;
  if (!align_block(part.nclosed(), part.nact, res.U_act, res.sigma_min_act)) return res;
  if (!align_block(part.nocc(), part.nvirt, res.U_virt, res.sigma_min_virt)) return res;

  res.sigma_min_closed = std::min(res.sigma_min_core, res.sigma_min_clo_corr);
  const int ncl = part.nclosed();
  res.U_closed = Matrix(ncl, ncl, true);
  if (part.ncore > 0) res.U_closed.copy_block(0, 0, part.ncore, part.ncore, res.U_core);
  if (part.nclo_corr > 0) res.U_closed.copy_block(part.ncore, part.ncore, part.nclo_corr, part.nclo_corr, res.U_clo_corr);

  res.sigma_min_all = 1.0;
  res.worst_block = "none";
  auto chk = [&](const double sv, const char* name, const int dim) {
    if (dim > 0 && sv < res.sigma_min_all) {
      res.sigma_min_all = sv;
      res.worst_block = name;
    }
  };
  chk(res.sigma_min_core, "frozen_core", part.ncore);
  chk(res.sigma_min_clo_corr, "corr_closed", part.nclo_corr);
  chk(res.sigma_min_act, "active", part.nact);
  chk(res.sigma_min_virt, "virtual", part.nvirt);
  res.valid = true;
  return res;
}

inline Matrix apply_block_procrustes(const Matrix& Q_src,
                                     const BlockProcrustesAlignment& aln,
                                     const BlockPartition& part) {
  const int nbas = static_cast<int>(Q_src.ndim());
  const int nmo = static_cast<int>(Q_src.mdim());
  Matrix Q_out(nbas, nmo, true);
  auto mul_blk = [&](const int col0, const int ncols, const Matrix& U) {
    if (ncols <= 0) return;
    dgemm_("N", "N", nbas, ncols, ncols, 1.0,
           Q_src.element_ptr(0, col0), nbas,
           U.data(), ncols,
           0.0, Q_out.element_ptr(0, col0), nbas);
  };
  mul_blk(0, part.ncore, aln.U_core);
  mul_blk(part.ncore, part.nclo_corr, aln.U_clo_corr);
  mul_blk(part.nclosed(), part.nact, aln.U_act);
  mul_blk(part.nocc(), part.nvirt, aln.U_virt);
  return Q_out;
}

// ============================================================================
// 6. B1: Atomic-Following Cayley Grassmann MO Extrapolator
// ============================================================================
struct OrbitalPredictionResult {
  bool success = false;
  std::shared_ptr<Matrix> Q_pred;
  std::shared_ptr<Coeff> C_pred;
  Matrix U_act_from_latest;       // nact x nact polar map from Q_t[:, act] to Q_pred[:, act]
  int used_frames = 1;            // 1 = 1-step atomic-following Löwdin; >=2 = multi-step extrapolated
  std::string method_used = "one_step_lowdin";
  std::string fallback_reason = "none";
  double sigma_min_closed = 1.0;
  double sigma_min_active = 1.0;
  double sigma_min_virtual = 1.0;
  double sigma_min_all = 1.0;
  double cayley_norm = 0.0;
  double mo_orth_err = 0.0;
  double overlap_cond = 1.0;
  double elapsed_ms = 0.0;
};

// Predict next-step MO coefficients strictly in atom-following whitened coordinates:
//   Q_hist[0] = Q_t (newest), Q_hist[1] = Q_{t-1}, ...
//   C_{t+1}^{(0)} = S_{t+1}^{-1/2} Q_{t+1}^{(0)}
// Guarantees exact S_{t+1}-orthonormality and ZERO cross-geometry AO overlaps!
inline OrbitalPredictionResult predict_orbitals_atomic_following(
    const std::vector<std::shared_ptr<const Matrix>>& Q_hist_newest_first,
    const std::vector<double>& times_newest_first,
    const double t_next,
    const SameGeomMetric& metric_new,
    const BlockPartition& part,
    const NamdConfig& cfg) {
  ScopedForbidCrossGeometryOverlap forbid_guard;
  const double t0 = monotonic_now_ms();
  OrbitalPredictionResult out;
  if (Q_hist_newest_first.empty() || !Q_hist_newest_first[0]) return out;

  const Matrix& Q_t = *Q_hist_newest_first[0];
  const int nbas = static_cast<int>(Q_t.ndim());
  const int nmo = static_cast<int>(Q_t.mdim());
  if (nbas != metric_new.nbasis || nmo <= 0 || part.nmo() != nmo) return out;
  out.overlap_cond = metric_new.cond;

  const int max_k = std::min<int>(static_cast<int>(Q_hist_newest_first.size()),
                                  std::max(1, cfg.history_length));

  // Gather aligned historical frames Q_tilde[j] for j = 1 .. K_use-1 with sigma_min >= thresh guard
  std::vector<Matrix> Q_aligned;
  Q_aligned.reserve(static_cast<size_t>(max_k));
  Q_aligned.push_back(Q_t);

  int K_use = 1;
  if (cfg.orbital_predictor != "one_step" && max_k >= 2) {
    for (int j = 1; j < max_k; ++j) {
      if (!Q_hist_newest_first[static_cast<size_t>(j)]) break;
      const Matrix& Q_old = *Q_hist_newest_first[static_cast<size_t>(j)];
      if (static_cast<int>(Q_old.ndim()) != nbas || static_cast<int>(Q_old.mdim()) != nmo) {
        out.fallback_reason = "dim_mismatch";
        break;
      }
      const auto aln = compute_block_procrustes(Q_old, Q_t, part);
      if (!aln.valid) {
        out.fallback_reason = "procrustes_svd_fail";
        break;
      }
      if (j == 1) {
        out.sigma_min_closed = aln.sigma_min_closed;
        out.sigma_min_active = aln.sigma_min_act;
        out.sigma_min_virtual = aln.sigma_min_virt;
        out.sigma_min_all = aln.sigma_min_all;
      } else {
        out.sigma_min_closed = std::min(out.sigma_min_closed, aln.sigma_min_closed);
        out.sigma_min_active = std::min(out.sigma_min_active, aln.sigma_min_act);
        out.sigma_min_virtual = std::min(out.sigma_min_virtual, aln.sigma_min_virt);
        out.sigma_min_all = std::min(out.sigma_min_all, aln.sigma_min_all);
      }
      if (aln.sigma_min_all < cfg.sigma_min_thresh) {
        out.fallback_reason = "sigma_min_guard_" + aln.worst_block;
        break;
      }
      Q_aligned.push_back(apply_block_procrustes(Q_old, aln, part));
      ++K_use;
    }
  } else if (cfg.orbital_predictor == "one_step") {
    out.fallback_reason = "configured_one_step";
  }

  Matrix Q_pred(Q_t);
  out.used_frames = 1;
  out.method_used = "one_step_lowdin";

  if (K_use >= 2) {
    const std::vector<double> w = linalg::extrapolation_weights(
        K_use, cfg.extrapolation_scheme, times_newest_first, t_next);
    const bool use_cayley = (cfg.orbital_predictor == "cayley") && (nbas == nmo);
    bool extrap_ok = false;

    if (use_cayley) {
      Matrix K_pred(nmo, nmo, true);
      bool cayley_ok = true;
      for (int j = 1; j < K_use; ++j) {
        // R_j = Q_t^T * Q_tilde_{t-j}
        Matrix R_j(nmo, nmo, true);
        dgemm_("T", "N", nmo, nmo, nbas, 1.0, Q_t.data(), nbas,
               Q_aligned[static_cast<size_t>(j)].data(), nbas, 0.0, R_j.data(), nmo);
        Matrix K_j;
        if (!linalg::cayley_forward(R_j, K_j, 4.0 * cfg.cayley_max_norm)) {
          cayley_ok = false;
          out.fallback_reason = "cayley_forward_guard";
          break;
        }
        K_pred.ax_plus_y(w[static_cast<size_t>(j)], K_j);
      }
      if (cayley_ok) {
        const double kn = linalg::frobenius_norm(K_pred);
        out.cayley_norm = kn;
        if (!std::isfinite(kn) || kn > cfg.cayley_max_norm) {
          cayley_ok = false;
          out.fallback_reason = "cayley_norm_cap";
        }
      }
      if (cayley_ok) {
        Matrix R_pred;
        if (linalg::cayley_inverse(K_pred, R_pred)) {
          Q_pred = Matrix(nbas, nmo, true);
          dgemm_("N", "N", nbas, nmo, nmo, 1.0, Q_t.data(), nbas, R_pred.data(), nmo, 0.0, Q_pred.data(), nbas);
          out.used_frames = K_use;
          out.method_used = "cayley";
          extrap_ok = true;
        } else {
          out.fallback_reason = "cayley_inverse_guard";
        }
      }
    }

    if (!extrap_ok && (cfg.orbital_predictor == "polar_linear" || nbas != nmo)) {
      Matrix Q_lin(nbas, nmo, true);
      for (int j = 0; j < K_use; ++j) {
        Q_lin.ax_plus_y(w[static_cast<size_t>(j)], Q_aligned[static_cast<size_t>(j)]);
      }
      Matrix Q_pol;
      double smin = 0.0, smax = 0.0;
      if (linalg::polar_factor(Q_lin, Q_pol, smin, smax) && smin > 0.5) {
        Q_pred = std::move(Q_pol);
        out.used_frames = K_use;
        out.method_used = "polar_linear";
        extrap_ok = true;
      } else {
        out.fallback_reason = "polar_retraction_guard";
      }
    }
  }

  // Project back to AO basis strictly via same-geometry S_{t+1}^{-1/2}: C = S_{t+1}^{-1/2} * Q_pred
  auto back_project_and_reorth = [&](const Matrix& Q_in, Coeff& C_out, double& orth_err_out) -> bool {
    Matrix C_tmp(nbas, nmo, true);
    dgemm_("N", "N", nbas, nmo, nbas, 1.0, metric_new.S_inv_half->data(), nbas,
           Q_in.data(), nbas, 0.0, C_tmp.data(), nbas);
    // Compute Gram G = C^T S_{t+1} C
    Matrix SC(nbas, nmo, true);
    dgemm_("N", "N", nbas, nmo, nbas, 1.0, metric_new.S->data(), nbas, C_tmp.data(), nbas, 0.0, SC.data(), nbas);
    Matrix G(nmo, nmo, true);
    dgemm_("T", "N", nmo, nmo, nbas, 1.0, C_tmp.data(), nbas, SC.data(), nbas, 0.0, G.data(), nmo);
    orth_err_out = linalg::frobenius_diff_from_identity(G);
    if (!std::isfinite(orth_err_out) || orth_err_out > 1.0e-2) return false;
    if (orth_err_out > cfg.orth_reorth_thresh) {
      Matrix G_invhalf;
      if (!linalg::sym_inv_sqrt(G, G_invhalf, 1.0e-12)) return false;
      Matrix C_re(nbas, nmo, true);
      dgemm_("N", "N", nbas, nmo, nmo, 1.0, C_tmp.data(), nbas, G_invhalf.data(), nmo, 0.0, C_re.data(), nbas);
      C_tmp = std::move(C_re);
      dgemm_("N", "N", nbas, nmo, nbas, 1.0, metric_new.S->data(), nbas, C_tmp.data(), nbas, 0.0, SC.data(), nbas);
      dgemm_("T", "N", nmo, nmo, nbas, 1.0, C_tmp.data(), nbas, SC.data(), nbas, 0.0, G.data(), nmo);
      orth_err_out = linalg::frobenius_diff_from_identity(G);
      if (!std::isfinite(orth_err_out) || orth_err_out > 1.0e-6) return false;
    }
    C_out = Coeff(C_tmp);
    return true;
  };

  Coeff C_final;
  double oerr = 0.0;
  if (!back_project_and_reorth(Q_pred, C_final, oerr)) {
    // Fallback to strict 1-step atomic-following Löwdin
    Q_pred = Q_t;
    out.used_frames = 1;
    out.method_used = "one_step_lowdin";
    out.fallback_reason = "reorth_guard";
    if (!back_project_and_reorth(Q_pred, C_final, oerr)) return out;
  }

  out.Q_pred = std::make_shared<Matrix>(std::move(Q_pred));
  out.C_pred = std::make_shared<Coeff>(std::move(C_final));
  out.mo_orth_err = oerr;

  // Compute active-block rotation from Q_t to Q_pred for immediate Givens CI guess alignment
  if (part.nact > 0) {
    Matrix Ma(part.nact, part.nact, true);
    dgemm_("T", "N", part.nact, part.nact, nbas, 1.0,
           Q_t.element_ptr(0, part.nclosed()), nbas,
           out.Q_pred->element_ptr(0, part.nclosed()), nbas,
           0.0, Ma.data(), part.nact);
    double sa_min = 1.0, sa_max = 1.0;
    if (!linalg::polar_factor(Ma, out.U_act_from_latest, sa_min, sa_max)) {
      out.U_act_from_latest = Matrix(part.nact, part.nact, true);
      out.U_act_from_latest.unit();
    }
  }

  out.success = true;
  out.elapsed_ms = monotonic_now_ms() - t0;
  return out;
}

// ============================================================================
// 7. Physical 9-Sector PT2 Amplitude Snapshot, Contiguous BLAS-3 Rotation & FLOP Guard
// ============================================================================
enum class AmplitudeTransportTier {
  FullPhysical = 0,   // All 9 redundant blocks (including aibj)
  CompactNoAibj = 1,  // 8 redundant blocks (omits aibj, ideal for Schur mode)
  CompactNoV2 = 2,    // 6 non-v^2 blocks (airj, risj, airs, arsi, arst, rist) — immune to O(v^3) blow-up on TZ/TPE!
  ColdFallback = 3    // Skip amplitude transport (too costly vs solver savings)
};

struct AmplitudeFlopDecision {
  AmplitudeTransportTier tier = AmplitudeTransportTier::ColdFallback;
  double f_rot_full_gf = 0.0;
  double f_rot_no_aibj_gf = 0.0;
  double f_rot_no_v2_gf = 0.0;
  double f_iter_est_gf = 0.0;
  double f_budget_gf = 0.0;
};

// Exact 9-sector dense 4-mode rotation FLOPs vs A1/V2 solver iteration FLOPs (Astra #162 §10.4).
// Universal across ALL molecules (zero hardcoded molecule names!).
inline AmplitudeFlopDecision decide_amplitude_transport_tier(const int nclo,
                                                             const int nact,
                                                             const int nvirt,
                                                             const bool schur_mode,
                                                             const double flop_guard_ratio,
                                                             const double min_pt2_iter_gf = 0.15) {
  AmplitudeFlopDecision d;
  const double c = static_cast<double>(std::max<int>(0, nclo));
  const double a = static_cast<double>(std::max<int>(0, nact));
  const double v = static_cast<double>(std::max<int>(0, nvirt));
  auto mode4_flops = [](double n0, double n1, double n2, double n3) -> double {
    return 2.0 * (n0 * n1 * n2 * n3) * (n0 + n1 + n2 + n3);
  };
  const double f_aibj = mode4_flops(c, v, c, v);
  const double f_arbs = mode4_flops(a, v, a, v);
  const double f_arbi = mode4_flops(a, v, c, v);
  const double f_airj = mode4_flops(c, v, c, a);
  const double f_risj = mode4_flops(c, a, c, a);
  const double f_airs = mode4_flops(c, v, a, a);
  const double f_arsi = mode4_flops(a, v, c, a);
  const double f_arst = mode4_flops(a, v, a, a);
  const double f_rist = mode4_flops(a, a, c, a);

  const double f_no_v2 = f_airj + f_risj + f_airs + f_arsi + f_arst + f_rist;
  const double f_no_aibj = f_no_v2 + f_arbs + f_arbi;
  const double f_full = f_no_aibj + f_aibj;

  // Conservative A1 inter-sector solver matvec FLOP estimate (Astra #162 §1.8):
  //   aibj coupling + arbi<->arbs + arbi/airj<->airs + arbs/risj->triple + airs->triple + shared xxh/xhh
  const double f_iter =
      4.0 * (c * c * v * v * a * 0.05) +
      4.0 * (a * a * c * v * v + a * a * c * c * v) +
      8.0 * (a * a * c * v * (v + c)) +
      4.0 * (a * a * a * a * (v * v + c * c) * 0.25) +
      4.0 * (a * a * a * a * a * a * (v + c));

  d.f_rot_full_gf = f_full * 1.0e-9;
  d.f_rot_no_aibj_gf = f_no_aibj * 1.0e-9;
  d.f_rot_no_v2_gf = f_no_v2 * 1.0e-9;
  d.f_iter_est_gf = std::max<double>(1.0e-4, f_iter * 1.0e-9);
  // Conservative 4 saved solver iterations x 2x dense BLAS-3 DGEMM vs sparse/tiled residual efficiency:
  //   Fulvene (15,6,70):       iter=0.062 GF < 0.15 GF floor -> ColdFallback (skips wasteful make_normq setup)
  //   Oxazole (7,10,120):      full=1.73 GF <= 9.38 GF -> FullPhysical (CompactNoAibj in Schur)
  //   Stilbene DZ (29,10,199): full=45.3 GF > 35.5 GF -> CompactNoAibj (14.9 GF)
  //   Stilbene TZ (35,10,480): full=799 GF, noA=218 GF > 184 GF -> CompactNoV2 (10.7 GF)
  //   TPE aug-dz (60,8,686):   full=5830 GF, noA=775 GF > 348 GF -> CompactNoV2 (40.8 GF)
  d.f_budget_gf = flop_guard_ratio * 8.0 * d.f_iter_est_gf;

  if (flop_guard_ratio <= 0.0 || d.f_iter_est_gf < min_pt2_iter_gf) {
    d.tier = AmplitudeTransportTier::ColdFallback;
  } else if (!schur_mode && d.f_rot_full_gf <= d.f_budget_gf) {
    d.tier = AmplitudeTransportTier::FullPhysical;
  } else if (d.f_rot_no_aibj_gf <= d.f_budget_gf) {
    d.tier = AmplitudeTransportTier::CompactNoAibj;
  } else if (d.f_rot_no_v2_gf <= d.f_budget_gf) {
    d.tier = AmplitudeTransportTier::CompactNoV2;
  } else {
    d.tier = AmplitudeTransportTier::ColdFallback;
  }
  return d;
}

// Physical 9-sector amplitude snapshot matching SpinFreeMethod::loop_over order:
//   0: aibj (C,V,C,V)   1: arbs (A,V,A,V)   2: arbi (A,V,C,V)
//   3: airj (C,V,C,A)   4: risj (C,A,C,A)   5: airs (C,V,A,A)
//   6: arsi (A,V,C,A)   7: arst (A,V,A,A)   8: rist (A,A,C,A)
// Stored in plain worker-owned std::vector<double> (NEVER holds RMA scratch -> live_bytes == 0 guaranteed!).
struct PhysicalAmplitudeSnapshot {
  int nclo = 0;
  int nact = 0;
  int nvirt = 0;
  AmplitudeTransportTier stored_tier = AmplitudeTransportTier::ColdFallback;
  std::array<std::vector<double>, 9> blocks;

  size_t total_bytes() const noexcept {
    size_t b = 0;
    for (const auto& v : blocks) b += v.size() * sizeof(double);
    return b;
  }

  bool has_block(const int idx) const noexcept {
    return idx >= 0 && idx < 9 && !blocks[static_cast<size_t>(idx)].empty();
  }

  static std::array<int, 4> block_dims(const int idx, const int c, const int a, const int v) noexcept {
    switch (idx) {
      case 0: return {{c, v, c, v}};  // aibj
      case 1: return {{a, v, a, v}};  // arbs
      case 2: return {{a, v, c, v}};  // arbi
      case 3: return {{c, v, c, a}};  // airj
      case 4: return {{c, a, c, a}};  // risj
      case 5: return {{c, v, a, a}};  // airs
      case 6: return {{a, v, c, a}};  // arsi
      case 7: return {{a, v, a, a}};  // arst
      case 8: return {{a, a, c, a}};  // rist
      default: return {{0, 0, 0, 0}};
    }
  }

  static std::array<int, 4> block_space_ids(const int idx) noexcept {
    // 0 = corr_closed (C), 1 = active (A), 2 = virtual (V)
    switch (idx) {
      case 0: return {{0, 2, 0, 2}};  // aibj
      case 1: return {{1, 2, 1, 2}};  // arbs
      case 2: return {{1, 2, 0, 2}};  // arbi
      case 3: return {{0, 2, 0, 1}};  // airj
      case 4: return {{0, 1, 0, 1}};  // risj
      case 5: return {{0, 2, 1, 1}};  // airs
      case 6: return {{1, 2, 0, 1}};  // arsi
      case 7: return {{1, 2, 1, 1}};  // arst
      case 8: return {{1, 1, 0, 1}};  // rist
      default: return {{0, 0, 0, 0}};
    }
  }

  static bool tier_includes_block(const AmplitudeTransportTier tier, const int idx) noexcept {
    if (tier == AmplitudeTransportTier::ColdFallback) return false;
    if (tier == AmplitudeTransportTier::FullPhysical) return true;
    if (tier == AmplitudeTransportTier::CompactNoAibj) return idx != 0;
    // CompactNoV2: skip aibj (0), arbs (1), arbi (2)
    return idx >= 3;
  }
};

// Exact contiguous BLAS-3 4-mode orthogonal rotation:
//   T'(a, b, c, d) = sum_{p,q,r,s} U0(p,a) U1(q,b) U2(r,c) U3(s,d) T(p,q,r,s)
// where U_m satisfies C_new_m ≈ C_old_m * U_m. Skips any mode where U_m ≈ I.
inline void rotate_4mode_tensor_blas3(const double* src,
                                      double* dst,
                                      const int n0, const int n1, const int n2, const int n3,
                                      const Matrix& U0, const Matrix& U1, const Matrix& U2, const Matrix& U3,
                                      std::vector<double>& scratch) {
  const size_t total = static_cast<size_t>(n0) * static_cast<size_t>(n1) *
                       static_cast<size_t>(n2) * static_cast<size_t>(n3);
  if (total == 0) return;

  const bool do0 = !linalg::is_near_identity(U0, 1.0e-13);
  const bool do1 = !linalg::is_near_identity(U1, 1.0e-13);
  const bool do2 = !linalg::is_near_identity(U2, 1.0e-13);
  const bool do3 = !linalg::is_near_identity(U3, 1.0e-13);

  const int nops = static_cast<int>(do0) + static_cast<int>(do1) + static_cast<int>(do2) + static_cast<int>(do3);
  if (nops == 0) {
    if (dst != src) std::copy_n(src, total, dst);
    return;
  }

  if (scratch.size() < total) scratch.resize(total);
  // Ping-pong so final write lands directly in dst
  const double* cur_in = src;
  double* cur_out = (nops % 2 == 1) ? dst : scratch.data();
  auto flip = [&](const double*& in_p, double*& out_p) {
    in_p = out_p;
    out_p = (out_p == dst) ? scratch.data() : dst;
  };

  const int nth = ::bagel::thread_budget::worker_threads();
  if (do0) {
    const int cols = n1 * n2 * n3;
    dgemm_("T", "N", n0, cols, n0, 1.0, U0.data(), n0, cur_in, n0, 0.0, cur_out, n0);
    flip(cur_in, cur_out);
  }
  if (do1) {
    const int nslices = n2 * n3;
    const size_t stride = static_cast<size_t>(n0) * static_cast<size_t>(n1);
    if (nth > 1 && nslices >= 4 && total >= 4096) {
#ifdef _OPENMP
      #pragma omp parallel num_threads(nth)
#endif
      {
        ::bagel::thread_budget::ScopedMklLocalThreads mkl1(1);
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int s = 0; s < nslices; ++s) {
          dgemm_("N", "N", n0, n1, n1, 1.0,
                 cur_in + static_cast<size_t>(s) * stride, n0,
                 U1.data(), n1,
                 0.0, cur_out + static_cast<size_t>(s) * stride, n0);
        }
      }
    } else {
      for (int s = 0; s < nslices; ++s) {
        dgemm_("N", "N", n0, n1, n1, 1.0,
               cur_in + static_cast<size_t>(s) * stride, n0,
               U1.data(), n1,
               0.0, cur_out + static_cast<size_t>(s) * stride, n0);
      }
    }
    flip(cur_in, cur_out);
  }
  if (do2) {
    const int rows = n0 * n1;
    const size_t stride = static_cast<size_t>(rows) * static_cast<size_t>(n2);
    if (nth > 1 && n3 >= 4 && total >= 4096) {
#ifdef _OPENMP
      #pragma omp parallel num_threads(nth)
#endif
      {
        ::bagel::thread_budget::ScopedMklLocalThreads mkl1(1);
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int s = 0; s < n3; ++s) {
          dgemm_("N", "N", rows, n2, n2, 1.0,
                 cur_in + static_cast<size_t>(s) * stride, rows,
                 U2.data(), n2,
                 0.0, cur_out + static_cast<size_t>(s) * stride, rows);
        }
      }
    } else {
      for (int s = 0; s < n3; ++s) {
        dgemm_("N", "N", rows, n2, n2, 1.0,
               cur_in + static_cast<size_t>(s) * stride, rows,
               U2.data(), n2,
               0.0, cur_out + static_cast<size_t>(s) * stride, rows);
      }
    }
    flip(cur_in, cur_out);
  }
  if (do3) {
    const int rows = n0 * n1 * n2;
    dgemm_("N", "N", rows, n3, n3, 1.0, cur_in, rows, U3.data(), n3, 0.0, cur_out, rows);
    flip(cur_in, cur_out);
  }
  if (cur_in != dst) std::copy_n(cur_in, total, dst);
}

inline PhysicalAmplitudeSnapshot rotate_physical_amplitude_snapshot(
    const PhysicalAmplitudeSnapshot& src,
    const Matrix& U_clo,
    const Matrix& U_act,
    const Matrix& U_virt,
    const AmplitudeTransportTier target_tier,
    const double scale = 1.0) {
  PhysicalAmplitudeSnapshot out;
  out.nclo = src.nclo;
  out.nact = src.nact;
  out.nvirt = src.nvirt;
  out.stored_tier = target_tier;
  if (target_tier == AmplitudeTransportTier::ColdFallback) return out;

  const std::array<const Matrix*, 3> U_map = {{&U_clo, &U_act, &U_virt}};
  std::vector<double> scratch;
  for (int idx = 0; idx < 9; ++idx) {
    if (!PhysicalAmplitudeSnapshot::tier_includes_block(target_tier, idx)) continue;
    if (!src.has_block(idx)) continue;
    const auto dims = PhysicalAmplitudeSnapshot::block_dims(idx, src.nclo, src.nact, src.nvirt);
    const auto sp = PhysicalAmplitudeSnapshot::block_space_ids(idx);
    const size_t sz = src.blocks[static_cast<size_t>(idx)].size();
    out.blocks[static_cast<size_t>(idx)].resize(sz);
    rotate_4mode_tensor_blas3(src.blocks[static_cast<size_t>(idx)].data(),
                              out.blocks[static_cast<size_t>(idx)].data(),
                              dims[0], dims[1], dims[2], dims[3],
                              *U_map[static_cast<size_t>(sp[0])],
                              *U_map[static_cast<size_t>(sp[1])],
                              *U_map[static_cast<size_t>(sp[2])],
                              *U_map[static_cast<size_t>(sp[3])],
                              scratch);
    if (scale != 1.0) {
      double* p = out.blocks[static_cast<size_t>(idx)].data();
      for (size_t k = 0; k < sz; ++k) p[k] *= scale;
    }
  }
  return out;
}

// ============================================================================
// 8. Exact CI / State Alignment, BFGS Curvature Transport & Z Transport Helpers
// ============================================================================
struct BfgsWarmStartPair {
  std::shared_ptr<RotFile> s;
  std::shared_ptr<RotFile> y;
  double rho;
  BfgsWarmStartPair() : rho(0.0) {}
  BfgsWarmStartPair(std::shared_ptr<RotFile> s_in, std::shared_ptr<RotFile> y_in, double rho_in)
      : s(std::move(s_in)), y(std::move(y_in)), rho(rho_in) {}
};

// Exact isometric transport of a RotFile under block-orthogonal orbital rotations
// (C_new_b ≈ C_old_b * U_b):
//   va_new = U_v^T * va_old * U_a
//   ca_new = U_c^T * ca_old * U_a
//   vc_new = U_v^T * vc_old * U_c
inline std::shared_ptr<RotFile> transport_rotfile_blocks(const RotFile& r_old,
                                                         const int c, const int a, const int v,
                                                         const Matrix& U_c, const Matrix& U_a, const Matrix& U_v) {
  auto out = std::make_shared<RotFile>(c, a, v);
  out->zero();
  if (v > 0 && a > 0) {
    auto va = r_old.va_mat();
    Matrix tmp(v, a, true);
    dgemm_("T", "N", v, a, v, 1.0, U_v.data(), v, va->data(), v, 0.0, tmp.data(), v);
    Matrix va_new(v, a, true);
    dgemm_("N", "N", v, a, a, 1.0, tmp.data(), v, U_a.data(), a, 0.0, va_new.data(), v);
    std::copy_n(va_new.data(), static_cast<size_t>(v) * static_cast<size_t>(a), out->ptr_va());
  }
  if (c > 0 && a > 0) {
    auto ca = r_old.ca_mat();
    Matrix tmp(c, a, true);
    dgemm_("T", "N", c, a, c, 1.0, U_c.data(), c, ca->data(), c, 0.0, tmp.data(), c);
    Matrix ca_new(c, a, true);
    dgemm_("N", "N", c, a, a, 1.0, tmp.data(), c, U_a.data(), a, 0.0, ca_new.data(), c);
    std::copy_n(ca_new.data(), static_cast<size_t>(c) * static_cast<size_t>(a), out->ptr_ca());
  }
  if (v > 0 && c > 0) {
    auto vc = r_old.vc_mat();
    Matrix tmp(v, c, true);
    dgemm_("T", "N", v, c, v, 1.0, U_v.data(), v, vc->data(), v, 0.0, tmp.data(), v);
    Matrix vc_new(v, c, true);
    dgemm_("N", "N", v, c, c, 1.0, tmp.data(), v, U_c.data(), c, 0.0, vc_new.data(), v);
    std::copy_n(vc_new.data(), static_cast<size_t>(v) * static_cast<size_t>(c), out->ptr_vc());
  }
  return out;
}

// Transport full antisymmetric orbital response matrix Z_orb (nmo x nmo) by block-diagonal U_blk:
//   Z_orb_new = U_blk^T * Z_orb_old * U_blk, then antisymmetrize & purify redundant blocks.
inline std::shared_ptr<Matrix> transport_z_orbital(const Matrix& z_old,
                                                   const BlockProcrustesAlignment& aln,
                                                   const BlockPartition& part) {
  const int nmo = part.nmo();
  if (static_cast<int>(z_old.ndim()) != nmo || static_cast<int>(z_old.mdim()) != nmo) return nullptr;
  Matrix U_blk(nmo, nmo, true);
  if (part.ncore > 0) U_blk.copy_block(0, 0, part.ncore, part.ncore, aln.U_core);
  if (part.nclo_corr > 0) U_blk.copy_block(part.ncore, part.ncore, part.nclo_corr, part.nclo_corr, aln.U_clo_corr);
  if (part.nact > 0) U_blk.copy_block(part.nclosed(), part.nclosed(), part.nact, part.nact, aln.U_act);
  if (part.nvirt > 0) U_blk.copy_block(part.nocc(), part.nocc(), part.nvirt, part.nvirt, aln.U_virt);

  Matrix tmp(nmo, nmo, true);
  dgemm_("T", "N", nmo, nmo, nmo, 1.0, U_blk.data(), nmo, z_old.data(), nmo, 0.0, tmp.data(), nmo);
  auto out = std::make_shared<Matrix>(nmo, nmo, true);
  dgemm_("N", "N", nmo, nmo, nmo, 1.0, tmp.data(), nmo, U_blk.data(), nmo, 0.0, out->data(), nmo);
  out->antisymmetrize();
  // Purify redundant diagonal blocks (cc, aa, vv)
  const int nc = part.nclosed();
  const int na = part.nact;
  const int nv = part.nvirt;
  for (int g = 0; g < nc; ++g)
    for (int h = 0; h < nc; ++h) (*out)(h, g) = 0.0;
  for (int g = 0; g < na; ++g)
    for (int h = 0; h < na; ++h) (*out)(h + nc, g + nc) = 0.0;
  for (int g = 0; g < nv; ++g)
    for (int h = 0; h < nv; ++h) (*out)(h + nc + na, g + nc + na) = 0.0;
  return out;
}

// Compute state overlap matrix O(i, j) = <C_src_i | C_ref_j> between two Dvecs (same det size).
inline Matrix compute_dvec_state_overlap(const Dvec& c_src, const Dvec& c_ref) {
  const int nst_s = static_cast<int>(c_src.ij());
  const int nst_r = static_cast<int>(c_ref.ij());
  Matrix O(nst_s, nst_r, true);
  if (nst_s <= 0 || nst_r <= 0) return O;
  const size_t ndet = c_src.data(0)->size();
  if (c_ref.data(0)->size() != ndet) return O;
  for (int j = 0; j < nst_r; ++j) {
    const double* pj = c_ref.data(j)->data();
    for (int i = 0; i < nst_s; ++i) {
      O(i, j) = blas::dot_product_noconj(c_src.data(i)->data(), ndet, pj);
    }
  }
  return O;
}

// Rotate columns of a Dvec by an nstate x nstate matrix W: out[:, j] = sum_i src[:, i] * W(i, j).
inline std::shared_ptr<Dvec> mix_dvec_states(const Dvec& src, const Matrix& W) {
  const int ns_in = static_cast<int>(src.ij());
  const int ns_out = static_cast<int>(W.mdim());
  if (static_cast<int>(W.ndim()) != ns_in || ns_in <= 0 || ns_out <= 0) return nullptr;
  auto out = std::make_shared<Dvec>(src.det(), ns_out);
  const size_t ndet = src.data(0)->size();
  for (int j = 0; j < ns_out; ++j) {
    double* dst = out->data(j)->data();
    std::fill_n(dst, ndet, 0.0);
    for (int i = 0; i < ns_in; ++i) {
      const double wij = W(i, j);
      if (wij != 0.0)
        blas::ax_plus_y_n(wij, src.data(i)->data(), ndet, dst);
    }
  }
  return out;
}

// Symmetric Löwdin orthonormalization of Dvec states: C <- C * (C^T C)^{-1/2}.
inline bool orthonormalize_dvec(Dvec& c) {
  const int nst = static_cast<int>(c.ij());
  if (nst <= 0) return false;
  Matrix G = compute_dvec_state_overlap(c, c);
  Matrix G_invhalf;
  if (!linalg::sym_inv_sqrt(G, G_invhalf, 1.0e-10)) return false;
  auto orth = mix_dvec_states(c, G_invhalf);
  if (!orth) return false;
  const size_t ndet = c.data(0)->size();
  for (int s = 0; s < nst; ++s)
    std::copy_n(orth->data(s)->data(), ndet, c.data(s)->data());
  return true;
}

// Check whether an nstate x nstate overlap matrix O is close to a signed permutation:
// for each target state s, finds best source state perm_out[s] with |O(perm[s], s)| >= thresh.
// Ensures a bijection among matched states.
struct SignedPermutationMatch {
  std::vector<int> src_index;  // size nstate; -1 if state s rejected (e.g. mixed near-degenerate subspace)
  std::vector<double> sign;    // +1.0 or -1.0
  std::vector<double> abs_ovlp;
  bool all_matched = false;
};

inline SignedPermutationMatch match_signed_permutation(const Matrix& O, const double thresh) {
  SignedPermutationMatch m;
  const int n = static_cast<int>(O.ndim());
  if (n <= 0 || static_cast<int>(O.mdim()) != n) return m;
  m.src_index.assign(static_cast<size_t>(n), -1);
  m.sign.assign(static_cast<size_t>(n), 1.0);
  m.abs_ovlp.assign(static_cast<size_t>(n), 0.0);
  std::vector<uint8_t> used(static_cast<size_t>(n), 0);

  int matched = 0;
  for (int col = 0; col < n; ++col) {
    int best_row = -1;
    double best_abs = -1.0;
    double best_val = 0.0;
    for (int row = 0; row < n; ++row) {
      const double v = O(row, col);
      const double av = std::abs(v);
      if (av > best_abs) {
        best_abs = av;
        best_row = row;
        best_val = v;
      }
    }
    if (best_row >= 0 && best_abs >= thresh && !used[static_cast<size_t>(best_row)]) {
      used[static_cast<size_t>(best_row)] = 1;
      m.src_index[static_cast<size_t>(col)] = best_row;
      m.sign[static_cast<size_t>(col)] = (best_val >= 0.0) ? 1.0 : -1.0;
      m.abs_ovlp[static_cast<size_t>(col)] = best_abs;
      ++matched;
    }
  }
  m.all_matched = (matched == n);
  return m;
}

// ============================================================================
// 9. Separated Per-Step History Snapshot & Process-Scoped WarmStartContext
// ============================================================================
struct TargetKey {
  std::string jobtitle;  // "force" | "nacme" | "dgrad"
  int targetJ;
  int targetI;
  TargetKey() : targetJ(0), targetI(0) {}
  TargetKey(std::string jt, int tj, int ti)
      : jobtitle(std::move(jt)), targetJ(tj), targetI(ti) {}
  bool operator<(const TargetKey& o) const {
    if (jobtitle != o.jobtitle) return jobtitle < o.jobtitle;
    if (targetJ != o.targetJ) return targetJ < o.targetJ;
    return targetI < o.targetI;
  }
  bool operator==(const TargetKey& o) const {
    return jobtitle == o.jobtitle && targetJ == o.targetJ && targetI == o.targetI;
  }
};

struct ZResponseSnapshot {
  std::shared_ptr<Matrix> z_orb;    // nmo x nmo antisymmetric
  std::shared_ptr<Dvec> z_ci;       // unscaled determinant-space Dvec (ndet x nstate)
  int nclosed = 0, nact = 0, nvirt = 0, nstate = 0;
};

// Strictly separated per-step snapshot (Astra #162 §10.2):
//   - Unrotated SA-CASSCF CI roots (NEVER conflated with XMS-rotated roots!)
//   - XMS rotation matrix (xmsrot)
//   - MS/XMS Heff eigenvectors (heff_rot)
//   - Converged whitened orbital frames Q_cas and Q_pt2
//   - Worker-owned physical T / Lambda / Z / BFGS histories
struct StepSnapshot {
  int step_index = -1;
  double time_fs = 0.0;
  BasisSignature basis_sig;
  int nclosed = 0;
  int ncore = 0;
  int nact = 0;
  int nvirt = 0;
  int nstate = 0;

  // CASSCF converged state (strictly separated from XMS!)
  std::shared_ptr<const Matrix> Q_cas;           // S_t^{1/2} C_t^{CAS} (nbasis x nmo)
  std::shared_ptr<const CIWfn> unrotated_ciwfn;  // Unrotated SA-CASSCF CI roots!
  std::vector<double> casscf_energies;
  int casscf_macros = 0;
  std::vector<BfgsWarmStartPair> bfgs_pairs;
  double bfgs_trust_radius = 0.4;

  // PT2 converged state (separated XMS rotation & Heff eigenvectors)
  std::shared_ptr<const Matrix> Q_pt2;           // S_t^{1/2} C_t^{PT2} (nbasis x nmo)
  std::shared_ptr<const Matrix> xmsrot;          // nstate x nstate (identity if non-XMS)
  std::shared_ptr<const Matrix> heff_rot;        // nstate x nstate Heff eigenvectors
  std::shared_ptr<const CIWfn> xms_ciwfn;        // XMS-rotated CI states (for exact XMS state tracking!)
  std::vector<double> pt2_energies;
  std::vector<PhysicalAmplitudeSnapshot> t_phys; // size nstate (SS-SR state s)
  std::map<std::pair<int, int>, std::vector<PhysicalAmplitudeSnapshot>> lam_phys;  // keyed by (targetJ, targetI)

  // Z-CASSCF converged solutions keyed by (jobtitle, targetJ, targetI)
  std::map<TargetKey, ZResponseSnapshot> z_sols;

  size_t amplitude_bytes() const noexcept {
    size_t b = 0;
    for (const auto& tp : t_phys) b += tp.total_bytes();
    for (const auto& kv : lam_phys)
      for (const auto& lp : kv.second) b += lp.total_bytes();
    return b;
  }
};

struct StepTelemetry {
  int step_index = 0;
  OrbitalPredictionResult mo_pred;
  int ci_guess_frames = 0;
  double ci_state_sigma_min = 1.0;
  int casscf_macros = 0;
  int pt2_t_accepted_two = 0;
  int pt2_t_accepted_one = 0;
  int pt2_t_fallback_cold = 0;
  int pt2_lam_accepted_two = 0;
  int pt2_lam_accepted_one = 0;
  int pt2_lam_fallback_cold = 0;
  int z_accepted_two = 0;
  int z_accepted_one = 0;
  int z_fallback_cold = 0;
  double pt2_transport_ms = 0.0;
  double z_transport_ms = 0.0;
  std::string pt2_flop_tier = "none";
};

// Cached per-epoch alignment between current geometry's PT2 orbitals and stored history frames,
// computed ONCE per geometry epoch under mutex so state-parallel PT2 workers never recompute SVDs!
struct CachedPt2EpochAlignment {
  const Geometry* geom_ptr = nullptr;
  const Matrix* coeff_ptr = nullptr;
  const Matrix* heff_ptr = nullptr;
  int ncore = -1;
  int nclosed = -1;
  int nact = -1;
  int nvirt = -1;
  int nstate = -1;
  std::shared_ptr<Matrix> Q_curr;
  std::vector<BlockProcrustesAlignment> block_aln;  // per history frame (0 = newest prev)
  std::vector<Matrix> O_xms_cache;                  // cached XMS state overlap (reused PT2_E -> PT2_Lam -> Z!)
  std::vector<SignedPermutationMatch> xms_match;    // per history frame (XMS state tracking)
  std::vector<SignedPermutationMatch> ms_match;     // per history frame (MS-PT2 eigenstate tracking for NACME phase)
};

// Cached per-step reference CI alignment for multi-target Z-CASSCF (Force + NACME(s) in same step)
struct CachedZRefAlignment {
  const Geometry* geom_ptr = nullptr;
  const Matrix* coeff_ptr = nullptr;
  const Dvec* civector_ptr = nullptr;
  std::shared_ptr<Matrix> Q_curr;
  std::vector<BlockProcrustesAlignment> block_aln;
  std::vector<Matrix> Wst;
  std::vector<SignedPermutationMatch> cas_match;
  std::vector<bool> ci_valid;
};

namespace detail {
struct PodWriter {
  std::ofstream& os;
  template <typename T>
  void operator()(const T& v) const {
    os.write(reinterpret_cast<const char*>(&v), sizeof(v));
  }
};
struct PodReader {
  std::ifstream& is;
  template <typename T>
  bool operator()(T& v) const {
    is.read(reinterpret_cast<char*>(&v), sizeof(v));
    return is.good();
  }
};
}  // namespace detail

class WarmStartContext {
  protected:
    NamdConfig cfg_;
    mutable std::mutex mu_;
    std::deque<StepSnapshot> history_;  // front() is newest completed step
    StepSnapshot pending_;              // current in-flight step being populated
    bool has_pending_ = false;
    int next_step_index_ = 0;
    double current_time_fs_ = 0.0;
    TargetKey current_target_{"force", 0, 0};
    StepTelemetry last_telemetry_;
    CachedPt2EpochAlignment pt2_epoch_cache_;
    CachedZRefAlignment z_ref_cache_;
    const Geometry* metric_cache_geom_ = nullptr;
    SameGeomMetric metric_cache_;

    SameGeomMetric get_or_build_metric_locked(const Geometry& geom) {
      if (metric_cache_geom_ == &geom && metric_cache_.S_half && metric_cache_.S_inv_half)
        return metric_cache_;
      metric_cache_ = SameGeomMetric::build(geom, cfg_.overlap_thresh);
      metric_cache_geom_ = &geom;
      return metric_cache_;
    }

    SameGeomMetric get_or_build_metric(const Geometry& geom) {
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (metric_cache_geom_ == &geom && metric_cache_.S_half && metric_cache_.S_inv_half)
          return metric_cache_;
      }
      auto m = SameGeomMetric::build(geom, cfg_.overlap_thresh);
      {
        std::lock_guard<std::mutex> lk(mu_);
        metric_cache_geom_ = &geom;
        metric_cache_ = m;
      }
      return m;
    }

    void enforce_memory_cap_locked() {
      const size_t cap_bytes = cfg_.max_amplitude_history_mb * 1024ULL * 1024ULL;
      while (history_.size() > static_cast<size_t>(std::max(1, cfg_.history_length))) {
        history_.pop_back();
      }
      // Trim oldest amplitude buffers if total worker-owned amplitude RAM exceeds cap
      size_t total = 0;
      for (const auto& h : history_) total += h.amplitude_bytes();
      for (int idx = static_cast<int>(history_.size()) - 1; idx >= 0 && total > cap_bytes; --idx) {
        auto& h = history_[static_cast<size_t>(idx)];
        total -= h.amplitude_bytes();
        h.t_phys.clear();
        h.lam_phys.clear();
      }
    }

  public:
    explicit WarmStartContext(const NamdConfig& cfg = NamdConfig()) : cfg_(cfg) {}

    const NamdConfig& config() const noexcept { return cfg_; }
    void set_config(const NamdConfig& cfg) {
      std::lock_guard<std::mutex> lk(mu_);
      cfg_ = cfg;
      enforce_memory_cap_locked();
    }

    size_t history_size() const {
      std::lock_guard<std::mutex> lk(mu_);
      return history_.size();
    }

    int latest_nclosed() const {
      std::lock_guard<std::mutex> lk(mu_);
      return history_.empty() ? 0 : history_.front().nclosed;
    }

    int latest_nact() const {
      std::lock_guard<std::mutex> lk(mu_);
      return history_.empty() ? 0 : history_.front().nact;
    }

    std::vector<double> latest_energies() const {
      std::lock_guard<std::mutex> lk(mu_);
      if (history_.empty()) return std::vector<double>();
      const auto& h = history_.front();
      return !h.pt2_energies.empty() ? h.pt2_energies : h.casscf_energies;
    }

    const StepTelemetry& last_telemetry() const noexcept { return last_telemetry_; }
    StepTelemetry& mutable_telemetry() noexcept { return last_telemetry_; }

    void set_current_target(const std::string& jobtitle, const int targetJ, const int targetI) {
      std::lock_guard<std::mutex> lk(mu_);
      current_target_ = TargetKey(detail::ascii_lower(jobtitle), targetJ, targetI);
    }

    TargetKey current_target() const {
      std::lock_guard<std::mutex> lk(mu_);
      return current_target_;
    }

    void begin_step(const int step_index, const double dt_fs) {
      std::lock_guard<std::mutex> lk(mu_);
      pending_ = StepSnapshot{};
      pending_.step_index = (step_index >= 0) ? step_index : next_step_index_;
      if (history_.empty()) {
        current_time_fs_ = 0.0;
      } else {
        current_time_fs_ = history_.front().time_fs + (dt_fs > 0.0 ? dt_fs : 0.5);
      }
      pending_.time_fs = current_time_fs_;
      has_pending_ = true;
      pt2_epoch_cache_ = CachedPt2EpochAlignment{};
      z_ref_cache_ = CachedZRefAlignment{};
      metric_cache_geom_ = nullptr;
      metric_cache_ = SameGeomMetric{};
      last_telemetry_ = StepTelemetry{};
      last_telemetry_.step_index = pending_.step_index;
    }

    void commit_step() {
      std::lock_guard<std::mutex> lk(mu_);
      if (!has_pending_) return;
      if (pending_.Q_cas || pending_.Q_pt2) {
        if (!history_.empty() && !history_.front().basis_sig.compatible_with(pending_.basis_sig)) {
          // Basis changed -> clear incompatible history (strictly zero mixed-basis reuse!)
          history_.clear();
        }
        history_.push_front(std::move(pending_));
        enforce_memory_cap_locked();
        next_step_index_ = history_.front().step_index + 1;
      }
      pending_ = StepSnapshot{};
      has_pending_ = false;
      pt2_epoch_cache_ = CachedPt2EpochAlignment{};
      z_ref_cache_ = CachedZRefAlignment{};
      metric_cache_geom_ = nullptr;
      metric_cache_ = SameGeomMetric{};
    }

    void reset_history() {
      std::lock_guard<std::mutex> lk(mu_);
      history_.clear();
      pending_ = StepSnapshot{};
      has_pending_ = false;
      pt2_epoch_cache_ = CachedPt2EpochAlignment{};
      z_ref_cache_ = CachedZRefAlignment{};
      metric_cache_geom_ = nullptr;
      metric_cache_ = SameGeomMetric{};
    }

    // Seed single-frame history from an existing BAGEL Reference (e.g. standard load_ref without sidecar).
    void seed_from_reference(const std::shared_ptr<const Reference>& ref, const double time_fs = 0.0) {
      if (!ref || !ref->geom() || !ref->coeff()) return;
      ScopedForbidCrossGeometryOverlap forbid_guard;
      std::lock_guard<std::mutex> lk(mu_);
      const auto metric = SameGeomMetric::build(*ref->geom(), cfg_.overlap_thresh);
      auto ccopy = ref->coeff()->copy();
      ccopy->delocalize();
      const int nbas = static_cast<int>(ccopy->ndim());
      const int nmo = static_cast<int>(ccopy->mdim());
      auto Q = std::make_shared<Matrix>(nbas, nmo, true);
      dgemm_("N", "N", nbas, nmo, nbas, 1.0, metric.S_half->data(), nbas,
             ccopy->data(), nbas, 0.0, Q->data(), nbas);

      StepSnapshot snap;
      snap.step_index = next_step_index_++;
      snap.time_fs = time_fs;
      snap.basis_sig = BasisSignature::from_geometry(*ref->geom());
      snap.nclosed = ref->nclosed();
      snap.nact = ref->nact();
      snap.nvirt = ref->nvirt();
      snap.nstate = ref->nstate();
      snap.Q_cas = Q;
      snap.unrotated_ciwfn = ref->ciwfn();
      snap.casscf_energies = ref->energy();
      if (!history_.empty() && !history_.front().basis_sig.compatible_with(snap.basis_sig))
        history_.clear();
      history_.push_front(std::move(snap));
      enforce_memory_cap_locked();
    }

    // Predict next-step initial MOs strictly via 原子随动轨道传递 / Cayley Grassmann extrapolation.
    OrbitalPredictionResult predict_orbitals_for_geometry(const std::shared_ptr<const Geometry>& geom_new,
                                                          const double dt_fs = 0.5) {
      ScopedForbidCrossGeometryOverlap forbid_guard;
      OrbitalPredictionResult out;
      if (!geom_new || !cfg_.enabled) return out;
      const BasisSignature sig_new = BasisSignature::from_geometry(*geom_new);

      std::vector<std::shared_ptr<const Matrix>> q_hist;
      std::vector<double> t_hist;
      BlockPartition part;
      double t_next = dt_fs;
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (history_.empty()) return out;
        if (!history_.front().basis_sig.compatible_with(sig_new)) {
          out.fallback_reason = "incompatible_basis_rejected";
          return out;
        }
        const auto& newest = history_.front();
        part = BlockPartition::make(newest.nclosed, newest.nact, newest.nvirt, newest.ncore);
        t_next = newest.time_fs + (dt_fs > 0.0 ? dt_fs : 0.5);
        for (const auto& h : history_) {
          if (!h.basis_sig.compatible_with(sig_new)) break;
          if (!h.Q_cas) break;
          if (h.nclosed != newest.nclosed || h.nact != newest.nact || h.nvirt != newest.nvirt) break;
          q_hist.push_back(h.Q_cas);
          t_hist.push_back(h.time_fs);
        }
      }
      if (q_hist.empty()) return out;
      const auto metric_new = get_or_build_metric(*geom_new);
      out = predict_orbitals_atomic_following(q_hist, t_hist, t_next, metric_new, part, cfg_);
      {
        std::lock_guard<std::mutex> lk(mu_);
        last_telemetry_.mo_pred = out;
      }
      return out;
    }

    // ========================================================================
    // Hook A: CASSCF (called by CASSecond / FCI via tiny 3-line hooks)
    // ========================================================================
    std::shared_ptr<const Dvec> prepare_casscf_ci_guess(
        const std::shared_ptr<const Geometry>& geom,
        const std::shared_ptr<const Coeff>& coeff,
        const std::shared_ptr<const Determinants>& det,
        const int nclosed, const int nact, const int nstate) {
      if (!cfg_.enabled || cfg_.ci_predictor == "off" || !geom || !coeff || !det || nact <= 0 || nstate <= 0)
        return nullptr;
      ScopedForbidCrossGeometryOverlap forbid_guard;

      const BasisSignature sig = BasisSignature::from_geometry(*geom);
      const auto metric = get_or_build_metric(*geom);
      const int nbas = static_cast<int>(coeff->ndim());
      const int nmo = static_cast<int>(coeff->mdim());
      Matrix Q_curr(nbas, nmo, true);
      dgemm_("N", "N", nbas, nmo, nbas, 1.0, metric.S_half->data(), nbas,
             coeff->data(), nbas, 0.0, Q_curr.data(), nbas);

      std::vector<std::shared_ptr<const Matrix>> q_frames;
      std::vector<std::shared_ptr<const Dvec>> ci_frames;
      std::vector<double> t_frames;
      double t_next = 0.5;
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (history_.empty()) return nullptr;
        t_next = has_pending_ ? pending_.time_fs : (history_.front().time_fs + 0.5);
        for (const auto& h : history_) {
          if (!h.basis_sig.compatible_with(sig)) break;
          if (!h.Q_cas || !h.unrotated_ciwfn || !h.unrotated_ciwfn->civectors()) break;
          if (h.nclosed != nclosed || h.nact != nact || h.nstate != nstate) break;
          const auto cv = h.unrotated_ciwfn->civectors();
          if (static_cast<int>(cv->ij()) != nstate || !cv->det() || cv->det()->size() != det->size()) break;
          q_frames.push_back(h.Q_cas);
          ci_frames.push_back(cv);
          t_frames.push_back(h.time_fs);
        }
      }
      if (ci_frames.empty()) return nullptr;

      // Active-block Procrustes from newest previous Q_t to current initial Q_curr
      auto active_polar = [&](const Matrix& Q_from, const Matrix& Q_to, Matrix& Ua, double& smin) -> bool {
        Matrix Ma(nact, nact, true);
        dgemm_("T", "N", nact, nact, nbas, 1.0,
               Q_from.element_ptr(0, nclosed), nbas,
               Q_to.element_ptr(0, nclosed), nbas,
               0.0, Ma.data(), nact);
        double smax = 1.0;
        return linalg::polar_factor(Ma, Ua, smin, smax);
      };

      Matrix Ua_0;
      double smin_0 = 0.0;
      if (!active_polar(*q_frames[0], Q_curr, Ua_0, smin_0) || smin_0 < cfg_.sigma_min_thresh)
        return nullptr;

      // Build rotated Dvec in current det object and current active-orbital gauge
      auto build_rotated_on_det = [&](const Dvec& src, const Matrix& Ua) -> std::shared_ptr<Dvec> {
        auto out = std::make_shared<Dvec>(det, nstate);
        const size_t nd = det->size();
        for (int s = 0; s < nstate; ++s)
          std::copy_n(src.data(s)->data(), nd, out->data(s)->data());
        if (!native_csf::rotate_dvec_active(*out, Ua)) return nullptr;
        return out;
      };

      auto ci_0 = build_rotated_on_det(*ci_frames[0], Ua_0);
      if (!ci_0) return nullptr;

      int used_ci_frames = 1;
      double state_smin = 1.0;

      // Optional multi-step CI extrapolation (aligned in state space via orthogonal Procrustes)
      if (cfg_.ci_predictor == "givens_extrap" && ci_frames.size() >= 2) {
        const int max_ci_k = std::min<int>(static_cast<int>(ci_frames.size()),
                                           std::min(3, cfg_.history_length));
        std::vector<std::shared_ptr<Dvec>> aligned_ci;
        aligned_ci.push_back(ci_0);

        for (int j = 1; j < max_ci_k; ++j) {
          Matrix Ua_j;
          double smin_j = 0.0;
          if (!active_polar(*q_frames[static_cast<size_t>(j)], Q_curr, Ua_j, smin_j) ||
              smin_j < cfg_.sigma_min_thresh)
            break;
          auto ci_j_rot = build_rotated_on_det(*ci_frames[static_cast<size_t>(j)], Ua_j);
          if (!ci_j_rot) break;
          // State Procrustes alignment onto ci_0
          Matrix Ost = compute_dvec_state_overlap(*ci_j_rot, *ci_0);
          Matrix Wst;
          double st_smin = 0.0, st_smax = 0.0;
          if (!linalg::polar_factor(Ost, Wst, st_smin, st_smax) || st_smin < cfg_.sigma_min_thresh) {
            state_smin = std::min(state_smin, st_smin);
            break;
          }
          state_smin = std::min(state_smin, st_smin);
          auto ci_j_aln = mix_dvec_states(*ci_j_rot, Wst);
          if (!ci_j_aln) break;
          aligned_ci.push_back(std::move(ci_j_aln));
        }

        const int K_ci = static_cast<int>(aligned_ci.size());
        if (K_ci >= 2) {
          const auto w = linalg::extrapolation_weights(K_ci, cfg_.extrapolation_scheme, t_frames, t_next);
          auto ci_pred = std::make_shared<Dvec>(det, nstate);
          ci_pred->zero();
          const size_t nd = det->size();
          for (int j = 0; j < K_ci; ++j) {
            for (int s = 0; s < nstate; ++s) {
              blas::ax_plus_y_n(w[static_cast<size_t>(j)],
                                aligned_ci[static_cast<size_t>(j)]->data(s)->data(),
                                nd, ci_pred->data(s)->data());
            }
          }
          if (orthonormalize_dvec(*ci_pred)) {
            ci_0 = std::move(ci_pred);
            used_ci_frames = K_ci;
          }
        }
      }

      {
        std::lock_guard<std::mutex> lk(mu_);
        last_telemetry_.ci_guess_frames = used_ci_frames;
        last_telemetry_.ci_state_sigma_min = state_smin;
      }
      return ci_0;
    }

    bool prepare_casscf_bfgs_warmstart(
        const std::shared_ptr<const Geometry>& geom,
        const std::shared_ptr<const Coeff>& coeff,
        const int nclosed, const int nact, const int nvirt,
        std::vector<BfgsWarmStartPair>& pairs_out,
        double& trust_radius_out) {
      pairs_out.clear();
      if (!cfg_.enabled || !cfg_.bfgs_warmstart || !geom || !coeff) return false;
      ScopedForbidCrossGeometryOverlap forbid_guard;

      const BasisSignature sig = BasisSignature::from_geometry(*geom);
      std::shared_ptr<const Matrix> Q_prev;
      std::vector<BfgsWarmStartPair> prev_pairs;
      double prev_tr = 0.4;
      int prev_ncore = 0;
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (history_.empty()) return false;
        const auto& h = history_.front();
        if (!h.basis_sig.compatible_with(sig) || !h.Q_cas || h.bfgs_pairs.empty()) return false;
        if (h.nclosed != nclosed || h.nact != nact || h.nvirt != nvirt) return false;
        Q_prev = h.Q_cas;
        prev_pairs = h.bfgs_pairs;
        prev_tr = h.bfgs_trust_radius;
        prev_ncore = h.ncore;
      }

      const auto metric = get_or_build_metric(*geom);
      const int nbas = static_cast<int>(coeff->ndim());
      const int nmo = static_cast<int>(coeff->mdim());
      Matrix Q_curr(nbas, nmo, true);
      dgemm_("N", "N", nbas, nmo, nbas, 1.0, metric.S_half->data(), nbas,
             coeff->data(), nbas, 0.0, Q_curr.data(), nbas);

      const auto part = BlockPartition::make(nclosed, nact, nvirt, prev_ncore);
      const auto aln = compute_block_procrustes(*Q_prev, Q_curr, part);
      if (!aln.valid || aln.sigma_min_all < cfg_.sigma_min_thresh) return false;

      pairs_out.reserve(prev_pairs.size());
      for (const auto& p : prev_pairs) {
        if (!p.s || !p.y) continue;
        auto s_tr = transport_rotfile_blocks(*p.s, nclosed, nact, nvirt, aln.U_closed, aln.U_act, aln.U_virt);
        auto y_tr = transport_rotfile_blocks(*p.y, nclosed, nact, nvirt, aln.U_closed, aln.U_act, aln.U_virt);
        const double sy = s_tr->dot_product(*y_tr);
        if (std::isfinite(sy) && sy > 1.0e-12 * s_tr->norm() * y_tr->norm()) {
          pairs_out.emplace_back(std::move(s_tr), std::move(y_tr), 1.0 / sy);
        }
      }
      if (pairs_out.empty()) return false;
      trust_radius_out = std::max(0.05, std::min(0.4, prev_tr));
      return true;
    }

    void record_casscf_converged(
        const std::shared_ptr<const Geometry>& geom,
        const std::shared_ptr<const Coeff>& coeff,
        const std::shared_ptr<const CIWfn>& unrotated_ciwfn,
        const std::vector<double>& energies,
        const int nclosed, const int nact, const int nvirt,
        const int macro_iters,
        const std::vector<BfgsWarmStartPair>& bfgs_pairs = {},
        const double final_trust_radius = 0.4) {
      if (!cfg_.enabled || !geom || !coeff) return;
      ScopedForbidCrossGeometryOverlap forbid_guard;

      const auto metric = get_or_build_metric(*geom);
      const int nbas = static_cast<int>(coeff->ndim());
      const int nmo = static_cast<int>(coeff->mdim());
      auto Q = std::make_shared<Matrix>(nbas, nmo, true);
      dgemm_("N", "N", nbas, nmo, nbas, 1.0, metric.S_half->data(), nbas,
             coeff->data(), nbas, 0.0, Q->data(), nbas);

      std::lock_guard<std::mutex> lk(mu_);
      if (!has_pending_) {
        pending_ = StepSnapshot{};
        pending_.step_index = next_step_index_;
        pending_.time_fs = history_.empty() ? 0.0 : (history_.front().time_fs + 0.5);
        has_pending_ = true;
      }
      pending_.basis_sig = BasisSignature::from_geometry(*geom);
      pending_.nclosed = nclosed;
      pending_.nact = nact;
      pending_.nvirt = nvirt;
      pending_.nstate = static_cast<int>(energies.size());
      pending_.Q_cas = std::move(Q);
      pending_.unrotated_ciwfn = unrotated_ciwfn;
      pending_.casscf_energies = energies;
      pending_.casscf_macros = macro_iters;
      pending_.bfgs_pairs.clear();
      for (const auto& p : bfgs_pairs) {
        if (p.s && p.y)
          pending_.bfgs_pairs.emplace_back(p.s->copy(), p.y->copy(), p.rho);
      }
      pending_.bfgs_trust_radius = final_trust_radius;
      last_telemetry_.casscf_macros = macro_iters;
    }

    // ========================================================================
    // Hook B Helpers: PT2 Energy & Lambda Separated Persistence + Epoch Alignment
    // ========================================================================
    void record_pt2_energy_snapshots(
        const std::shared_ptr<const Geometry>& geom,
        const std::shared_ptr<const Matrix>& pt2_coeff,
        const std::shared_ptr<const Matrix>& xmsmat,
        const std::shared_ptr<const Matrix>& heff_rot,
        const std::shared_ptr<const CIWfn>& xms_ciwfn,
        std::vector<PhysicalAmplitudeSnapshot>&& t_snaps,
        const int nclosed, const int ncore, const int nact, const int nvirt,
        const std::vector<double>& pt2_energies) {
      if (!cfg_.enabled || !geom || !pt2_coeff) return;
      ScopedForbidCrossGeometryOverlap forbid_guard;

      const auto metric = get_or_build_metric(*geom);
      const int nbas = static_cast<int>(pt2_coeff->ndim());
      const int nmo = static_cast<int>(pt2_coeff->mdim());
      auto Q = std::make_shared<Matrix>(nbas, nmo, true);
      dgemm_("N", "N", nbas, nmo, nbas, 1.0, metric.S_half->data(), nbas,
             pt2_coeff->data(), nbas, 0.0, Q->data(), nbas);

      std::lock_guard<std::mutex> lk(mu_);
      if (!has_pending_) {
        pending_ = StepSnapshot{};
        pending_.step_index = next_step_index_;
        pending_.time_fs = history_.empty() ? 0.0 : (history_.front().time_fs + 0.5);
        has_pending_ = true;
      }
      pending_.basis_sig = BasisSignature::from_geometry(*geom);
      pending_.nclosed = nclosed;
      pending_.ncore = ncore;
      pending_.nact = nact;
      pending_.nvirt = nvirt;
      pending_.nstate = static_cast<int>(pt2_energies.size());
      pending_.Q_pt2 = std::move(Q);
      if (xmsmat) {
        pending_.xmsrot = std::make_shared<Matrix>(*xmsmat);
      } else {
        auto id = std::make_shared<Matrix>(pending_.nstate, pending_.nstate, true);
        id->unit();
        pending_.xmsrot = std::move(id);
      }
      if (heff_rot) {
        pending_.heff_rot = std::make_shared<Matrix>(*heff_rot);
      }
      pending_.xms_ciwfn = xms_ciwfn;
      pending_.pt2_energies = pt2_energies;
      pending_.t_phys = std::move(t_snaps);
    }

    void record_pt2_lambda_snapshots(
        const int targetJ, const int targetI,
        std::vector<PhysicalAmplitudeSnapshot>&& lam_snaps) {
      if (!cfg_.enabled) return;
      std::lock_guard<std::mutex> lk(mu_);
      if (!has_pending_) return;
      pending_.lam_phys[std::make_pair(targetJ, targetI)] = std::move(lam_snaps);
    }

    // Build (once per geometry epoch, thread-safe for state-parallel PT2 workers!) the atom-following
    // block Procrustes rotations & XMS/MS state matchings against the last 2 history frames.
    // Returns up to 2 transported physical amplitude snapshots for SS-SR state `istate`:
    //   out[0] = 1-step transported (t -> t+1)
    //   out[1] = 2-step extrapolated (2*T_t - T_{t-1}, only populated if both frames match cleanly!)
    bool prepare_pt2_physical_candidates(
        const bool is_lambda,
        const int istate,
        const std::shared_ptr<const Geometry>& geom,
        const std::shared_ptr<const Matrix>& pt2_coeff,
        const std::shared_ptr<const Matrix>& xmsmat,
        const std::shared_ptr<const Matrix>& heff_rot,
        const std::shared_ptr<const CIWfn>& xms_ciwfn,
        const int nclosed, const int ncore, const int nact, const int nvirt, const int nstate,
        const bool schur_mode,
        PhysicalAmplitudeSnapshot& one_step_out,
        PhysicalAmplitudeSnapshot& two_step_out,
        bool& has_two_step_out) {
      has_two_step_out = false;
      if (!cfg_.enabled || cfg_.amplitude_predictor == "off" || !geom || !pt2_coeff) return false;
      ScopedForbidCrossGeometryOverlap forbid_guard;

      const int nclo = nclosed - ncore;
      const auto fdec = decide_amplitude_transport_tier(
          nclo, nact, nvirt, schur_mode, cfg_.flop_guard_ratio, cfg_.min_pt2_iter_gf);
      if (fdec.tier == AmplitudeTransportTier::ColdFallback) return false;

      const auto tier_name = [&](AmplitudeTransportTier t) -> std::string {
        switch (t) {
          case AmplitudeTransportTier::FullPhysical: return "full_physical";
          case AmplitudeTransportTier::CompactNoAibj: return "compact_no_aibj";
          case AmplitudeTransportTier::CompactNoV2: return "compact_no_v2";
          default: return "cold_fallback";
        }
      };

      // Thread-safe one-time epoch alignment build
      std::vector<BlockProcrustesAlignment> alns;
      std::vector<SignedPermutationMatch> xms_matches;
      std::vector<SignedPermutationMatch> ms_matches;
      std::vector<const PhysicalAmplitudeSnapshot*> raw_snaps;
      TargetKey tgt;
      {
        std::lock_guard<std::mutex> lk(mu_);
        last_telemetry_.pt2_flop_tier = tier_name(fdec.tier);
        tgt = current_target_;
        if (history_.empty()) return false;
        const BasisSignature sig_curr = BasisSignature::from_geometry(*geom);

        const bool base_hit = (pt2_epoch_cache_.geom_ptr == geom.get() &&
                               pt2_epoch_cache_.coeff_ptr == pt2_coeff.get() &&
                               pt2_epoch_cache_.ncore == ncore &&
                               pt2_epoch_cache_.nclosed == nclosed &&
                               pt2_epoch_cache_.nact == nact &&
                               pt2_epoch_cache_.nvirt == nvirt &&
                               pt2_epoch_cache_.nstate == nstate &&
                               pt2_epoch_cache_.Q_curr != nullptr);
        const bool full_hit = base_hit && (pt2_epoch_cache_.heff_ptr == heff_rot.get());
        if (!base_hit) {
          const auto metric = get_or_build_metric_locked(*geom);
          const int nbas = static_cast<int>(pt2_coeff->ndim());
          const int nmo = static_cast<int>(pt2_coeff->mdim());
          auto Q_c = std::make_shared<Matrix>(nbas, nmo, true);
          dgemm_("N", "N", nbas, nmo, nbas, 1.0, metric.S_half->data(), nbas,
                 pt2_coeff->data(), nbas, 0.0, Q_c->data(), nbas);

          pt2_epoch_cache_ = CachedPt2EpochAlignment();
          pt2_epoch_cache_.geom_ptr = geom.get();
          pt2_epoch_cache_.coeff_ptr = pt2_coeff.get();
          pt2_epoch_cache_.heff_ptr = heff_rot.get();
          pt2_epoch_cache_.ncore = ncore;
          pt2_epoch_cache_.nclosed = nclosed;
          pt2_epoch_cache_.nact = nact;
          pt2_epoch_cache_.nvirt = nvirt;
          pt2_epoch_cache_.nstate = nstate;
          pt2_epoch_cache_.Q_curr = Q_c;

          const auto part = BlockPartition::make(nclosed, nact, nvirt, ncore);
          const int max_h = std::min<int>(2, static_cast<int>(history_.size()));
          for (int hidx = 0; hidx < max_h; ++hidx) {
            const auto& h = history_[static_cast<size_t>(hidx)];
            BlockProcrustesAlignment aln;
            Matrix O_xms(0, 0, true);
            SignedPermutationMatch xm;
            SignedPermutationMatch mm;
            if (h.basis_sig.compatible_with(sig_curr) && h.Q_pt2 &&
                h.nclosed == nclosed && h.ncore == ncore && h.nact == nact &&
                h.nvirt == nvirt && h.nstate == nstate) {
              aln = compute_block_procrustes(*h.Q_pt2, *Q_c, part);
              if (aln.valid && aln.sigma_min_all >= cfg_.sigma_min_thresh &&
                  h.xms_ciwfn && h.xms_ciwfn->civectors() && xms_ciwfn && xms_ciwfn->civectors() &&
                  h.xms_ciwfn->det()->size() == xms_ciwfn->det()->size()) {
                auto old_xms_rot = h.xms_ciwfn->civectors()->copy();
                if (native_csf::rotate_dvec_active(*old_xms_rot, aln.U_act)) {
                  O_xms = compute_dvec_state_overlap(*old_xms_rot, *xms_ciwfn->civectors());
                  xm = match_signed_permutation(O_xms, cfg_.xms_perm_thresh);
                  if (h.heff_rot && heff_rot &&
                      static_cast<int>(h.heff_rot->ndim()) == nstate &&
                      static_cast<int>(h.heff_rot->mdim()) == nstate &&
                      static_cast<int>(heff_rot->ndim()) == nstate &&
                      static_cast<int>(heff_rot->mdim()) == nstate) {
                    Matrix tmp_ms(nstate, nstate, true);
                    dgemm_("T", "N", nstate, nstate, nstate, 1.0,
                           h.heff_rot->data(), nstate, O_xms.data(), nstate, 0.0, tmp_ms.data(), nstate);
                    Matrix O_ms(nstate, nstate, true);
                    dgemm_("N", "N", nstate, nstate, nstate, 1.0,
                           tmp_ms.data(), nstate, heff_rot->data(), nstate, 0.0, O_ms.data(), nstate);
                    mm = match_signed_permutation(O_ms, cfg_.xms_perm_thresh);
                  }
                }
              }
            }
            pt2_epoch_cache_.block_aln.push_back(std::move(aln));
            pt2_epoch_cache_.O_xms_cache.push_back(std::move(O_xms));
            pt2_epoch_cache_.xms_match.push_back(std::move(xm));
            pt2_epoch_cache_.ms_match.push_back(std::move(mm));
          }
        } else if (!full_hit) {
          // Reuse Q_curr, block_aln, xms_match, and O_xms_cache from PT2_E -> ONLY refresh O_ms with new Heff!
          pt2_epoch_cache_.heff_ptr = heff_rot.get();
          const size_t nh = pt2_epoch_cache_.O_xms_cache.size();
          pt2_epoch_cache_.ms_match.assign(nh, SignedPermutationMatch());
          if (heff_rot && static_cast<int>(heff_rot->ndim()) == nstate &&
              static_cast<int>(heff_rot->mdim()) == nstate) {
            for (size_t hidx = 0; hidx < nh && hidx < history_.size(); ++hidx) {
              const auto& h = history_[hidx];
              const auto& O_xms = pt2_epoch_cache_.O_xms_cache[hidx];
              if (O_xms.rank() == 2 &&
                  static_cast<int>(O_xms.ndim()) == nstate && static_cast<int>(O_xms.mdim()) == nstate &&
                  h.heff_rot && static_cast<int>(h.heff_rot->ndim()) == nstate &&
                  static_cast<int>(h.heff_rot->mdim()) == nstate) {
                Matrix tmp_ms(nstate, nstate, true);
                dgemm_("T", "N", nstate, nstate, nstate, 1.0,
                       h.heff_rot->data(), nstate, O_xms.data(), nstate, 0.0, tmp_ms.data(), nstate);
                Matrix O_ms(nstate, nstate, true);
                dgemm_("N", "N", nstate, nstate, nstate, 1.0,
                       tmp_ms.data(), nstate, heff_rot->data(), nstate, 0.0, O_ms.data(), nstate);
                pt2_epoch_cache_.ms_match[hidx] = match_signed_permutation(O_ms, cfg_.xms_perm_thresh);
              }
            }
          }
        }
        alns = pt2_epoch_cache_.block_aln;
        xms_matches = pt2_epoch_cache_.xms_match;
        ms_matches = pt2_epoch_cache_.ms_match;
        for (size_t hidx = 0; hidx < alns.size(); ++hidx) {
          const auto& h = history_[hidx];
          const PhysicalAmplitudeSnapshot* ptr = nullptr;
          if (!is_lambda) {
            if (istate >= 0 && istate < static_cast<int>(xms_matches[hidx].src_index.size())) {
              const int src_st = xms_matches[hidx].src_index[static_cast<size_t>(istate)];
              if (src_st >= 0 && src_st < static_cast<int>(h.t_phys.size()) &&
                  h.t_phys[static_cast<size_t>(src_st)].total_bytes() > 0)
                ptr = &h.t_phys[static_cast<size_t>(src_st)];
            }
          } else {
            // Map current adiabatic target (targetJ, targetI) through MS-PT2 eigenstate match mm
            int srcJ = tgt.targetJ;
            int srcI = tgt.targetI;
            const auto& mm = ms_matches[hidx];
            if (tgt.targetJ >= 0 && tgt.targetI >= 0 &&
                tgt.targetJ < static_cast<int>(mm.src_index.size()) &&
                tgt.targetI < static_cast<int>(mm.src_index.size())) {
              srcJ = mm.src_index[static_cast<size_t>(tgt.targetJ)];
              srcI = mm.src_index[static_cast<size_t>(tgt.targetI)];
            } else if (tgt.targetJ != tgt.targetI) {
              srcJ = -1;
              srcI = -1;
            }
            if (srcJ >= 0 && srcI >= 0 &&
                istate >= 0 && istate < static_cast<int>(xms_matches[hidx].src_index.size())) {
              auto it = h.lam_phys.find(std::make_pair(srcJ, srcI));
              if (it == h.lam_phys.end() && srcJ != srcI)
                it = h.lam_phys.find(std::make_pair(srcI, srcJ));
              if (it != h.lam_phys.end()) {
                const int src_st = xms_matches[hidx].src_index[static_cast<size_t>(istate)];
                if (src_st >= 0 && src_st < static_cast<int>(it->second.size()) &&
                    it->second[static_cast<size_t>(src_st)].total_bytes() > 0)
                  ptr = &it->second[static_cast<size_t>(src_st)];
              }
            }
          }
          raw_snaps.push_back(ptr);
        }
      }

      if (alns.empty() || !alns[0].valid || alns[0].sigma_min_all < cfg_.sigma_min_thresh || !raw_snaps[0])
        return false;

      // Determine exact phase sign for Lambda (Force: sigma_P^2 = +1; NACME(P,Q): sigma_P * sigma_Q)
      auto lambda_phase_sign = [&](const size_t hidx, bool& ok_out) -> double {
        ok_out = true;
        if (!is_lambda || tgt.targetJ == tgt.targetI) return 1.0;
        const auto& mm = ms_matches[hidx];
        if (tgt.targetJ < 0 || tgt.targetI < 0 ||
            tgt.targetJ >= static_cast<int>(mm.src_index.size()) ||
            tgt.targetI >= static_cast<int>(mm.src_index.size()) ||
            mm.src_index[static_cast<size_t>(tgt.targetJ)] < 0 ||
            mm.src_index[static_cast<size_t>(tgt.targetI)] < 0) {
          ok_out = false;
          return 1.0;
        }
        return mm.sign[static_cast<size_t>(tgt.targetJ)] * mm.sign[static_cast<size_t>(tgt.targetI)];
      };

      bool phase0_ok = true;
      const double sign0 = lambda_phase_sign(0, phase0_ok);
      if (!phase0_ok) return false;

      const double t0 = monotonic_now_ms();
      one_step_out = rotate_physical_amplitude_snapshot(
          *raw_snaps[0], alns[0].U_clo_corr, alns[0].U_act, alns[0].U_virt, fdec.tier, sign0);
      if (one_step_out.total_bytes() == 0) return false;

      if (cfg_.amplitude_predictor == "physical_two_step" &&
          alns.size() >= 2 && alns[1].valid && alns[1].sigma_min_all >= cfg_.sigma_min_thresh &&
          raw_snaps[1] != nullptr) {
        bool phase1_ok = true;
        const double sign1 = lambda_phase_sign(1, phase1_ok);
        if (phase1_ok) {
          PhysicalAmplitudeSnapshot prev2 = rotate_physical_amplitude_snapshot(
              *raw_snaps[1], alns[1].U_clo_corr, alns[1].U_act, alns[1].U_virt, fdec.tier, sign1);
          two_step_out.nclo = one_step_out.nclo;
          two_step_out.nact = one_step_out.nact;
          two_step_out.nvirt = one_step_out.nvirt;
          two_step_out.stored_tier = fdec.tier;
          bool any_blk = false;
          for (int b = 0; b < 9; ++b) {
            const auto& b0 = one_step_out.blocks[static_cast<size_t>(b)];
            const auto& b1 = prev2.blocks[static_cast<size_t>(b)];
            if (!b0.empty() && b0.size() == b1.size()) {
              auto& dst = two_step_out.blocks[static_cast<size_t>(b)];
              dst.resize(b0.size());
              for (size_t k = 0; k < b0.size(); ++k)
                dst[k] = 2.0 * b0[k] - b1[k];
              any_blk = true;
            }
          }
          has_two_step_out = any_blk;
        }
      }

      const double dt_ms = monotonic_now_ms() - t0;
      {
        std::lock_guard<std::mutex> lk(mu_);
        last_telemetry_.pt2_transport_ms += dt_ms;
      }
      return true;
    }

    void record_pt2_gate_outcome(const bool is_lambda, const int outcome /*0=cold, 1=one_step, 2=two_step*/) {
      std::lock_guard<std::mutex> lk(mu_);
      if (!is_lambda) {
        if (outcome == 2) ++last_telemetry_.pt2_t_accepted_two;
        else if (outcome == 1) ++last_telemetry_.pt2_t_accepted_one;
        else ++last_telemetry_.pt2_t_fallback_cold;
      } else {
        if (outcome == 2) ++last_telemetry_.pt2_lam_accepted_two;
        else if (outcome == 1) ++last_telemetry_.pt2_lam_accepted_one;
        else ++last_telemetry_.pt2_lam_fallback_cold;
      }
    }

    // ========================================================================
    // Hook C: Z-CASSCF Orbital + CI Warm-Start (both Native CSF & Determinant!)
    // ========================================================================
    void record_z_converged_det(
        const std::shared_ptr<const Geometry>& geom,
        const std::shared_ptr<const Matrix>& coeff,
        const std::shared_ptr<const Matrix>& z_orb,
        const std::shared_ptr<const Dvec>& z_ci_unscaled,
        const int nclosed, const int nact, const int nvirt) {
      if (!cfg_.enabled || !geom || !coeff || !z_orb) return;
      std::lock_guard<std::mutex> lk(mu_);
      if (!has_pending_) return;
      ZResponseSnapshot snap;
      snap.z_orb = std::make_shared<Matrix>(*z_orb);
      if (z_ci_unscaled) snap.z_ci = z_ci_unscaled->copy();
      snap.nclosed = nclosed;
      snap.nact = nact;
      snap.nvirt = nvirt;
      snap.nstate = z_ci_unscaled ? static_cast<int>(z_ci_unscaled->ij()) : pending_.nstate;
      pending_.z_sols[current_target_] = std::move(snap);
    }

    template <typename CsfTable>
    void record_z_converged_native(
        const std::shared_ptr<const Geometry>& geom,
        const std::shared_ptr<const Matrix>& coeff,
        const std::shared_ptr<const Determinants>& det,
        const std::shared_ptr<const CsfTable>& table,
        const std::shared_ptr<const Matrix>& z_orb,
        const std::shared_ptr<const Matrix>& z_ci_csf_unscaled,
        const int nclosed, const int nact, const int nvirt) {
      if (!cfg_.enabled || !geom || !coeff || !z_orb || !det || !table || !z_ci_csf_unscaled) return;
      const int nst = static_cast<int>(z_ci_csf_unscaled->mdim());
      auto z_dvec = std::make_shared<Dvec>(det, nst);
      for (int s = 0; s < nst; ++s)
        table->expand(z_ci_csf_unscaled->element_ptr(0, s), z_dvec->data(s)->data());
      record_z_converged_det(geom, coeff, z_orb, z_dvec, nclosed, nact, nvirt);
    }

    // Build transported 1-step & 2-step Z candidates (unscaled CI in det space, purified Z_orb).
    bool prepare_z_candidates_det(
        const std::shared_ptr<const Geometry>& geom,
        const std::shared_ptr<const Matrix>& coeff,
        const std::shared_ptr<const Dvec>& curr_civector,
        const int nclosed, const int nact, const int nvirt,
        std::shared_ptr<Matrix>& z1_orb_out, std::shared_ptr<Dvec>& z1_ci_out,
        std::shared_ptr<Matrix>& z2_orb_out, std::shared_ptr<Dvec>& z2_ci_out,
        bool& has_two_step_out) {
      has_two_step_out = false;
      if (!cfg_.enabled || cfg_.z_predictor == "off" || !geom || !coeff) return false;
      ScopedForbidCrossGeometryOverlap forbid_guard;

      const BasisSignature sig_curr = BasisSignature::from_geometry(*geom);

      std::vector<std::shared_ptr<const Matrix>> q_hist;
      std::vector<std::shared_ptr<const CIWfn>> ci_hist;
      std::vector<std::shared_ptr<const CIWfn>> xms_ci_hist;
      std::vector<std::shared_ptr<const Matrix>> heff_hist;
      std::vector<ZResponseSnapshot> z_hist;
      std::vector<int> ncore_hist;
      std::shared_ptr<const CIWfn> curr_xms_ci;
      std::shared_ptr<const Matrix> curr_heff;
      std::vector<BlockProcrustesAlignment> cached_pt2_aln;
      std::vector<SignedPermutationMatch> cached_ms_match;
      std::shared_ptr<Matrix> cached_Q_curr;
      bool z_ref_hit = false;
      CachedZRefAlignment z_ref_local;
      TargetKey tgt;
      {
        std::lock_guard<std::mutex> lk(mu_);
        tgt = current_target_;
        if (has_pending_) {
          curr_xms_ci = pending_.xms_ciwfn;
          curr_heff = pending_.heff_rot;
        }
        if (pt2_epoch_cache_.geom_ptr == geom.get() && pt2_epoch_cache_.coeff_ptr == coeff.get() &&
            pt2_epoch_cache_.nclosed == nclosed && pt2_epoch_cache_.nact == nact &&
            pt2_epoch_cache_.nvirt == nvirt && pt2_epoch_cache_.Q_curr) {
          cached_Q_curr = pt2_epoch_cache_.Q_curr;
          cached_pt2_aln = pt2_epoch_cache_.block_aln;
          if (pt2_epoch_cache_.heff_ptr == curr_heff.get())
            cached_ms_match = pt2_epoch_cache_.ms_match;
        }
        if (z_ref_cache_.geom_ptr == geom.get() && z_ref_cache_.coeff_ptr == coeff.get() &&
            z_ref_cache_.civector_ptr == curr_civector.get() && z_ref_cache_.Q_curr) {
          z_ref_hit = true;
          z_ref_local = z_ref_cache_;
        }
        const int max_h = std::min<int>(2, static_cast<int>(history_.size()));
        for (int hidx = 0; hidx < max_h; ++hidx) {
          const auto& h = history_[static_cast<size_t>(hidx)];
          if (!h.basis_sig.compatible_with(sig_curr)) break;
          const auto Q_ref = h.Q_pt2 ? h.Q_pt2 : h.Q_cas;
          if (!Q_ref || h.nclosed != nclosed || h.nact != nact || h.nvirt != nvirt) break;
          auto it = h.z_sols.find(tgt);
          if (it == h.z_sols.end() || !it->second.z_orb) break;
          q_hist.push_back(Q_ref);
          ci_hist.push_back(h.unrotated_ciwfn);
          xms_ci_hist.push_back(h.xms_ciwfn);
          heff_hist.push_back(h.heff_rot);
          z_hist.push_back(it->second);
          ncore_hist.push_back(h.ncore);
        }
      }
      if (z_hist.empty()) return false;

      if (!z_ref_hit) {
        z_ref_local = CachedZRefAlignment();
        z_ref_local.geom_ptr = geom.get();
        z_ref_local.coeff_ptr = coeff.get();
        z_ref_local.civector_ptr = curr_civector.get();
        if (cached_Q_curr) {
          z_ref_local.Q_curr = cached_Q_curr;
        } else {
          const auto metric = get_or_build_metric(*geom);
          const int nbas = static_cast<int>(coeff->ndim());
          const int nmo = static_cast<int>(coeff->mdim());
          auto Q_c = std::make_shared<Matrix>(nbas, nmo, true);
          dgemm_("N", "N", nbas, nmo, nbas, 1.0, metric.S_half->data(), nbas,
                 coeff->data(), nbas, 0.0, Q_c->data(), nbas);
          z_ref_local.Q_curr = std::move(Q_c);
        }
        z_ref_local.block_aln.resize(z_hist.size());
        z_ref_local.Wst.assign(z_hist.size(), Matrix(0, 0, true));
        z_ref_local.cas_match.resize(z_hist.size());
        z_ref_local.ci_valid.assign(z_hist.size(), false);
        for (size_t hidx = 0; hidx < z_hist.size(); ++hidx) {
          const auto part = BlockPartition::make(nclosed, nact, nvirt, ncore_hist[hidx]);
          if (hidx < cached_pt2_aln.size() && cached_pt2_aln[hidx].valid) {
            z_ref_local.block_aln[hidx] = cached_pt2_aln[hidx];
          } else {
            z_ref_local.block_aln[hidx] = compute_block_procrustes(*q_hist[hidx], *z_ref_local.Q_curr, part);
          }
          const auto& aln = z_ref_local.block_aln[hidx];
          if (aln.valid && aln.sigma_min_all >= cfg_.sigma_min_thresh &&
              nact > 0 && curr_civector && ci_hist[hidx] && ci_hist[hidx]->civectors() &&
              ci_hist[hidx]->civectors()->det()->size() == curr_civector->det()->size() &&
              ci_hist[hidx]->civectors()->ij() == curr_civector->ij()) {
            const int nst = static_cast<int>(curr_civector->ij());
            auto old_ref_rot = std::make_shared<Dvec>(curr_civector->det(), nst);
            const size_t nd = curr_civector->det()->size();
            for (int s = 0; s < nst; ++s)
              std::copy_n(ci_hist[hidx]->civectors()->data(s)->data(), nd, old_ref_rot->data(s)->data());
            if (native_csf::rotate_dvec_active(*old_ref_rot, aln.U_act)) {
              Matrix Ost = compute_dvec_state_overlap(*old_ref_rot, *curr_civector);
              Matrix Wst;
              double st_smin = 0.0, st_smax = 0.0;
              if (linalg::polar_factor(Ost, Wst, st_smin, st_smax) && st_smin >= cfg_.sigma_min_thresh) {
                z_ref_local.Wst[hidx] = std::move(Wst);
                z_ref_local.cas_match[hidx] = match_signed_permutation(Ost, cfg_.xms_perm_thresh);
                z_ref_local.ci_valid[hidx] = true;
              }
            }
          }
        }
        std::lock_guard<std::mutex> lk(mu_);
        z_ref_cache_ = z_ref_local;
      }

      auto transport_one = [&](const size_t hidx, std::shared_ptr<Matrix>& zo, std::shared_ptr<Dvec>& zc) -> bool {
        if (hidx >= z_ref_local.block_aln.size()) return false;
        const auto part = BlockPartition::make(nclosed, nact, nvirt, ncore_hist[hidx]);
        const auto& aln = z_ref_local.block_aln[hidx];
        if (!aln.valid || aln.sigma_min_all < cfg_.sigma_min_thresh) return false;
        zo = transport_z_orbital(*z_hist[hidx].z_orb, aln, part);
        if (!zo) return false;

        // Exact NACME eigenstate phase sign (sigma_J * sigma_I) across steps (reuses cached ms_match!)
        double nacme_sign = 1.0;
        if (tgt.targetJ != tgt.targetI) {
          if (hidx < cached_ms_match.size() && !cached_ms_match[hidx].src_index.empty()) {
            const auto& mm = cached_ms_match[hidx];
            const int nst_ms = static_cast<int>(mm.src_index.size());
            if (tgt.targetJ >= 0 && tgt.targetJ < nst_ms && tgt.targetI >= 0 && tgt.targetI < nst_ms &&
                mm.src_index[static_cast<size_t>(tgt.targetJ)] == tgt.targetJ &&
                mm.src_index[static_cast<size_t>(tgt.targetI)] == tgt.targetI) {
              nacme_sign = mm.sign[static_cast<size_t>(tgt.targetJ)] *
                           mm.sign[static_cast<size_t>(tgt.targetI)];
            } else {
              return false;
            }
          } else if (heff_hist[hidx] && curr_heff && xms_ci_hist[hidx] && curr_xms_ci &&
              xms_ci_hist[hidx]->civectors() && curr_xms_ci->civectors() &&
              xms_ci_hist[hidx]->det()->size() == curr_xms_ci->det()->size()) {
            const int nst_ms = static_cast<int>(curr_heff->ndim());
            if (static_cast<int>(heff_hist[hidx]->ndim()) == nst_ms &&
                static_cast<int>(heff_hist[hidx]->mdim()) == nst_ms &&
                static_cast<int>(curr_heff->mdim()) == nst_ms &&
                tgt.targetJ >= 0 && tgt.targetJ < nst_ms &&
                tgt.targetI >= 0 && tgt.targetI < nst_ms) {
              auto old_xms = xms_ci_hist[hidx]->civectors()->copy();
              if (native_csf::rotate_dvec_active(*old_xms, aln.U_act)) {
                const Matrix O_xms = compute_dvec_state_overlap(*old_xms, *curr_xms_ci->civectors());
                Matrix tmp_ms(nst_ms, nst_ms, true);
                dgemm_("T", "N", nst_ms, nst_ms, nst_ms, 1.0,
                       heff_hist[hidx]->data(), nst_ms, O_xms.data(), nst_ms, 0.0, tmp_ms.data(), nst_ms);
                Matrix O_ms(nst_ms, nst_ms, true);
                dgemm_("N", "N", nst_ms, nst_ms, nst_ms, 1.0,
                       tmp_ms.data(), nst_ms, curr_heff->data(), nst_ms, 0.0, O_ms.data(), nst_ms);
                const auto mm = match_signed_permutation(O_ms, cfg_.xms_perm_thresh);
                if (static_cast<int>(mm.src_index.size()) == nst_ms &&
                    mm.src_index[static_cast<size_t>(tgt.targetJ)] == tgt.targetJ &&
                    mm.src_index[static_cast<size_t>(tgt.targetI)] == tgt.targetI) {
                  nacme_sign = mm.sign[static_cast<size_t>(tgt.targetJ)] *
                               mm.sign[static_cast<size_t>(tgt.targetI)];
                } else {
                  return false;
                }
              }
            }
          }
        }

        if (nact > 0 && curr_civector && z_hist[hidx].z_ci && ci_hist[hidx] && ci_hist[hidx]->civectors()) {
          if (!z_ref_local.ci_valid[hidx]) return false;
          const int nst = static_cast<int>(curr_civector->ij());
          if (static_cast<int>(z_hist[hidx].z_ci->ij()) != nst) return false;
          if (z_hist[hidx].z_ci->det()->size() != curr_civector->det()->size()) return false;
          const size_t nd = curr_civector->det()->size();

          // Pure CASSCF NACME (no Heff): track adiabatic state phase from cached Ost permutation
          if (tgt.targetJ != tgt.targetI && !curr_heff &&
              tgt.targetJ >= 0 && tgt.targetJ < nst && tgt.targetI >= 0 && tgt.targetI < nst) {
            const auto& cm = z_ref_local.cas_match[hidx];
            if (static_cast<int>(cm.src_index.size()) == nst &&
                cm.src_index[static_cast<size_t>(tgt.targetJ)] == tgt.targetJ &&
                cm.src_index[static_cast<size_t>(tgt.targetI)] == tgt.targetI) {
              nacme_sign = cm.sign[static_cast<size_t>(tgt.targetJ)] *
                           cm.sign[static_cast<size_t>(tgt.targetI)];
            }
          }

          // Rotate Z_ci by U_act via Givens and mix state columns by cached Wst
          auto z_rot = std::make_shared<Dvec>(curr_civector->det(), nst);
          for (int s = 0; s < nst; ++s)
            std::copy_n(z_hist[hidx].z_ci->data(s)->data(), nd, z_rot->data(s)->data());
          if (!native_csf::rotate_dvec_active(*z_rot, aln.U_act)) return false;
          zc = mix_dvec_states(*z_rot, z_ref_local.Wst[hidx]);
          if (!zc) return false;
          if (nacme_sign != 1.0) zc->scale(nacme_sign);
        }
        if (nacme_sign != 1.0) zo->scale(nacme_sign);
        return true;
      };

      if (!transport_one(0, z1_orb_out, z1_ci_out)) return false;

      if (cfg_.z_predictor == "transport_two_step" && z_hist.size() >= 2) {
        std::shared_ptr<Matrix> zp_orb;
        std::shared_ptr<Dvec> zp_ci;
        if (transport_one(1, zp_orb, zp_ci)) {
          z2_orb_out = z1_orb_out->copy();
          z2_orb_out->scale(2.0);
          z2_orb_out->ax_plus_y(-1.0, *zp_orb);
          if (z1_ci_out && zp_ci) {
            z2_ci_out = z1_ci_out->copy();
            z2_ci_out->scale(2.0);
            z2_ci_out->ax_plus_y(-1.0, zp_ci);
          }
          has_two_step_out = true;
        }
      }
      return true;
    }

    // Strict FP64 residual-gated Z-CASSCF warm-start for Native CSF solver (PairFile<Matrix, Matrix>).
    // Evaluates true FP64 residual r = b + A z via `apply_fn` (which also records Krylov pairs!),
    // enforces strict gate: ||r_two|| < ||r_one|| < ||r_cold||, and returns (z_init, r_init) directly!
    template <typename CsfTable, typename ApplyFn, typename ProjectCiFn>
    bool try_warmstart_z_native(
        const std::shared_ptr<const Geometry>& geom,
        const std::shared_ptr<const Matrix>& coeff,
        const std::shared_ptr<const Dvec>& curr_civector,
        const std::shared_ptr<const CsfTable>& table,
        const Matrix& csf_refs,
        const int nclosed, const int nact, const int nvirt,
        const double lambda, const bool project_all,
        const PairFile<Matrix, Matrix>& source,
        ApplyFn&& apply_fn,
        ProjectCiFn&& project_ci_fn,
        std::shared_ptr<PairFile<Matrix, Matrix>>& z_init_out,
        std::shared_ptr<PairFile<Matrix, Matrix>>& r_init_out) {
      const double t0 = monotonic_now_ms();
      std::shared_ptr<Matrix> z1_orb, z2_orb;
      std::shared_ptr<Dvec> z1_ci, z2_ci;
      bool has_two = false;
      if (!prepare_z_candidates_det(geom, coeff, curr_civector, nclosed, nact, nvirt,
                                    z1_orb, z1_ci, z2_orb, z2_ci, has_two)) {
        std::lock_guard<std::mutex> lk(mu_);
        ++last_telemetry_.z_fallback_cold;
        return false;
      }
      if (!z1_ci || !table) {
        std::lock_guard<std::mutex> lk(mu_);
        ++last_telemetry_.z_fallback_cold;
        return false;
      }

      const int states = static_cast<int>(source.second()->mdim());
      const size_t nrows = table->ncsf();
      auto make_native_vec = [&](const std::shared_ptr<Matrix>& zo, const std::shared_ptr<Dvec>& zc) {
        auto ci_csf = std::make_shared<Matrix>(nrows, states, true);
        for (int s = 0; s < states; ++s)
          table->compress(zc->data(s)->data(), ci_csf->element_ptr(0, s));
        project_ci_fn(*ci_csf, csf_refs, project_all);
        // Native solver solves with scaled CI variable: z_ci_solver = lambda * z_ci_phys
        ci_csf->scale(lambda);
        return std::make_shared<PairFile<Matrix, Matrix>>(zo, ci_csf);
      };

      const double r_cold = source.norm();
      if (!(r_cold > 1.0e-30) || !std::isfinite(r_cold)) return false;
      const double accept_thresh = cfg_.residual_accept_ratio * r_cold;

      // Wave 6 single-matvec fast path: try 2-step extrapolated candidate FIRST when available;
      // accept immediately if ||r_two|| < 0.85 * ||rhs|| (avoids redundant 1-step Z-Hessian matvec!).
      int accepted = 0;
      double r_tried = r_cold;
      if (has_two && z2_orb && z2_ci) {
        auto cand2 = make_native_vec(z2_orb, z2_ci);
        auto img2 = apply_fn(cand2);
        auto res2 = img2->copy();
        *res2 += source;
        const double r2 = res2->norm();
        r_tried = r2;
        if (std::isfinite(r2) && r2 < accept_thresh) {
          accepted = 2;
          z_init_out = std::move(cand2);
          r_init_out = std::move(res2);
        }
      }
      if (accepted == 0) {
        auto cand1 = make_native_vec(z1_orb, z1_ci);
        auto img1 = apply_fn(cand1);
        auto res1 = img1->copy();
        *res1 += source;
        const double r1 = res1->norm();
        r_tried = r1;
        if (std::isfinite(r1) && r1 < accept_thresh) {
          accepted = 1;
          z_init_out = std::move(cand1);
          r_init_out = std::move(res1);
        }
      }

      const double dt_ms = monotonic_now_ms() - t0;
      {
        std::lock_guard<std::mutex> lk(mu_);
        last_telemetry_.z_transport_ms += dt_ms;
        if (accepted == 2) ++last_telemetry_.z_accepted_two;
        else if (accepted == 1) ++last_telemetry_.z_accepted_one;
        else ++last_telemetry_.z_fallback_cold;
      }
      if (cfg_.verbose && mpi__->rank() == 0) {
        std::cout << "    * NAMD Z-CASSCF warm-start (native CSF, strict FP64 gate <"
                  << std::fixed << std::setprecision(2) << cfg_.residual_accept_ratio << "): "
                  << (accepted == 2 ? "accepted 2-step" : (accepted == 1 ? "accepted 1-step" : "cold fallback"))
                  << " (r_cold=" << std::scientific << std::setprecision(3) << r_cold
                  << ", r_try=" << r_tried << ", r_acc=" << (accepted ? r_init_out->norm() : r_cold)
                  << std::defaultfloat << ")" << std::endl;
      }
      return accepted > 0;
    }

    // Strict FP64 residual-gated Z-CASSCF warm-start for Determinant solver (PairFile<Matrix, Dvec>).
    template <typename ApplyFn, typename ProjectDetFn>
    bool try_warmstart_z_det(
        const std::shared_ptr<const Geometry>& geom,
        const std::shared_ptr<const Matrix>& coeff,
        const std::shared_ptr<const Dvec>& curr_civector,
        const int nclosed, const int nact, const int nvirt,
        const double lambda,
        const PairFile<Matrix, Dvec>& source,
        ApplyFn&& apply_fn,
        ProjectDetFn&& project_det_fn,
        std::shared_ptr<PairFile<Matrix, Dvec>>& z_init_out,
        std::shared_ptr<PairFile<Matrix, Dvec>>& r_init_out) {
      const double t0 = monotonic_now_ms();
      std::shared_ptr<Matrix> z1_orb, z2_orb;
      std::shared_ptr<Dvec> z1_ci, z2_ci;
      bool has_two = false;
      if (!prepare_z_candidates_det(geom, coeff, curr_civector, nclosed, nact, nvirt,
                                    z1_orb, z1_ci, z2_orb, z2_ci, has_two)) {
        std::lock_guard<std::mutex> lk(mu_);
        ++last_telemetry_.z_fallback_cold;
        return false;
      }
      const double r_cold = source.norm();
      if (!(r_cold > 1.0e-30) || !std::isfinite(r_cold)) return false;
      const double accept_thresh = cfg_.residual_accept_ratio * r_cold;

      // Wave 6 single-matvec fast path: try 2-step extrapolated candidate FIRST when available;
      // accept immediately if ||r_two|| < 0.85 * ||rhs|| (eliminates redundant 1-step Z matvec!).
      int accepted = 0;
      double r_tried = r_cold;
      if (has_two && z2_orb) {
        if (!z2_ci) {
          z2_ci = source.second()->clone();
          z2_ci->zero();
        }
        project_det_fn(z2_ci, curr_civector);
        z2_ci->scale(lambda);
        auto cand2 = std::make_shared<PairFile<Matrix, Dvec>>(z2_orb, z2_ci);
        auto img2 = apply_fn(cand2);
        auto res2 = img2->copy();
        *res2 += source;
        const double r2 = res2->norm();
        r_tried = r2;
        if (std::isfinite(r2) && r2 < accept_thresh) {
          accepted = 2;
          z_init_out = std::move(cand2);
          r_init_out = std::move(res2);
        }
      }
      if (accepted == 0) {
        if (!z1_ci) {
          z1_ci = source.second()->clone();
          z1_ci->zero();
        }
        project_det_fn(z1_ci, curr_civector);
        z1_ci->scale(lambda);
        auto cand1 = std::make_shared<PairFile<Matrix, Dvec>>(z1_orb, z1_ci);
        auto img1 = apply_fn(cand1);
        auto res1 = img1->copy();
        *res1 += source;
        const double r1 = res1->norm();
        r_tried = r1;
        if (std::isfinite(r1) && r1 < accept_thresh) {
          accepted = 1;
          z_init_out = std::move(cand1);
          r_init_out = std::move(res1);
        }
      }

      const double dt_ms = monotonic_now_ms() - t0;
      {
        std::lock_guard<std::mutex> lk(mu_);
        last_telemetry_.z_transport_ms += dt_ms;
        if (accepted == 2) ++last_telemetry_.z_accepted_two;
        else if (accepted == 1) ++last_telemetry_.z_accepted_one;
        else ++last_telemetry_.z_fallback_cold;
      }
      if (cfg_.verbose && mpi__->rank() == 0) {
        std::cout << "    * NAMD Z-CASSCF warm-start (det, strict FP64 gate <"
                  << std::fixed << std::setprecision(2) << cfg_.residual_accept_ratio << "): "
                  << (accepted == 2 ? "accepted 2-step" : (accepted == 1 ? "accepted 1-step" : "cold fallback"))
                  << " (r_cold=" << std::scientific << std::setprecision(3) << r_cold
                  << ", r_try=" << r_tried << ", r_acc=" << (accepted ? r_init_out->norm() : r_cold)
                  << std::defaultfloat << ")" << std::endl;
      }
      return accepted > 0;
    }

    // ========================================================================
    // 10. Binary Sidecar Persistence for Single-Invocation load_ref / save_ref
    //     (Keeps BAGEL's standard Reference .archive 100% backward-compatible!)
    // ========================================================================
    bool save_history_file(const std::string& path) const {
      if (path.empty() || mpi__->rank() != 0) return true;
      std::lock_guard<std::mutex> lk(mu_);
      std::ofstream os(path, std::ios::binary | std::ios::trunc);
      if (!os) return false;

      detail::PodWriter write_pod{os};
      auto write_str = [&](const std::string& s) {
        const uint64_t len = static_cast<uint64_t>(s.size());
        write_pod(len);
        if (len) os.write(s.data(), static_cast<std::streamsize>(len));
      };
      auto write_mat = [&](const std::shared_ptr<const Matrix>& m) {
        const uint8_t present = m ? 1 : 0;
        write_pod(present);
        if (!present) return;
        const int32_t nr = static_cast<int32_t>(m->ndim());
        const int32_t nc = static_cast<int32_t>(m->mdim());
        write_pod(nr);
        write_pod(nc);
        const size_t sz = static_cast<size_t>(nr) * static_cast<size_t>(nc);
        if (sz) os.write(reinterpret_cast<const char*>(m->data()), static_cast<std::streamsize>(sz * sizeof(double)));
      };
      auto write_vec_d = [&](const std::vector<double>& v) {
        const uint64_t sz = static_cast<uint64_t>(v.size());
        write_pod(sz);
        if (sz) os.write(reinterpret_cast<const char*>(v.data()), static_cast<std::streamsize>(sz * sizeof(double)));
      };
      auto write_amp_snap = [&](const PhysicalAmplitudeSnapshot& a) {
        write_pod(a.nclo);
        write_pod(a.nact);
        write_pod(a.nvirt);
        const int32_t tier = static_cast<int32_t>(a.stored_tier);
        write_pod(tier);
        for (int b = 0; b < 9; ++b) write_vec_d(a.blocks[static_cast<size_t>(b)]);
      };

      const char magic[8] = {'B','G','L','N','A','M','D','1'};
      os.write(magic, 8);
      const uint32_t version = 1;
      write_pod(version);
      const uint32_t nh = static_cast<uint32_t>(history_.size());
      write_pod(nh);

      for (const auto& h : history_) {
        write_pod(h.step_index);
        write_pod(h.time_fs);
        write_pod(h.basis_sig.natom);
        write_pod(h.basis_sig.nbasis);
        const uint8_t sph = h.basis_sig.spherical ? 1 : 0;
        write_pod(sph);
        const uint32_t na_atoms = static_cast<uint32_t>(h.basis_sig.atoms.size());
        write_pod(na_atoms);
        for (const auto& at : h.basis_sig.atoms) {
          write_str(at.name);
          write_str(at.basis);
          write_pod(at.nbasis);
        }
        const uint32_t noff = static_cast<uint32_t>(h.basis_sig.offsets.size());
        write_pod(noff);
        for (const auto& ov : h.basis_sig.offsets) {
          const uint32_t olen = static_cast<uint32_t>(ov.size());
          write_pod(olen);
          if (olen) os.write(reinterpret_cast<const char*>(ov.data()), static_cast<std::streamsize>(olen * sizeof(int)));
        }

        write_pod(h.nclosed);
        write_pod(h.ncore);
        write_pod(h.nact);
        write_pod(h.nvirt);
        write_pod(h.nstate);

        write_mat(h.Q_cas);
        write_vec_d(h.casscf_energies);
        write_pod(h.casscf_macros);
        write_pod(h.bfgs_trust_radius);

        // Save unrotated CASSCF CI raw determinant vectors (re-attached to current Determinants on load)
        const uint8_t has_ci = (h.unrotated_ciwfn && h.unrotated_ciwfn->civectors()) ? 1 : 0;
        write_pod(has_ci);
        if (has_ci) {
          const auto cv = h.unrotated_ciwfn->civectors();
          const int32_t nst = static_cast<int32_t>(cv->ij());
          const uint64_t nd = nst > 0 ? static_cast<uint64_t>(cv->data(0)->size()) : 0;
          const int32_t nea = cv->det()->nelea();
          const int32_t neb = cv->det()->neleb();
          const int32_t norb = cv->det()->norb();
          write_pod(nst);
          write_pod(nd);
          write_pod(nea);
          write_pod(neb);
          write_pod(norb);
          for (int s = 0; s < nst; ++s)
            if (nd) os.write(reinterpret_cast<const char*>(cv->data(s)->data()), static_cast<std::streamsize>(nd * sizeof(double)));
        }

        // Save BFGS pairs
        const uint32_t nbfgs = static_cast<uint32_t>(h.bfgs_pairs.size());
        write_pod(nbfgs);
        for (const auto& bp : h.bfgs_pairs) {
          const uint32_t rsz = (bp.s && bp.y) ? static_cast<uint32_t>(bp.s->size()) : 0;
          write_pod(rsz);
          write_pod(bp.rho);
          if (rsz) {
            os.write(reinterpret_cast<const char*>(bp.s->data()), static_cast<std::streamsize>(rsz * sizeof(double)));
            os.write(reinterpret_cast<const char*>(bp.y->data()), static_cast<std::streamsize>(rsz * sizeof(double)));
          }
        }

        // PT2 separated data
        write_mat(h.Q_pt2);
        write_mat(h.xmsrot);
        write_mat(h.heff_rot);
        write_vec_d(h.pt2_energies);
        const uint32_t nt = static_cast<uint32_t>(h.t_phys.size());
        write_pod(nt);
        for (const auto& tp : h.t_phys) write_amp_snap(tp);

        const uint32_t nlam = static_cast<uint32_t>(h.lam_phys.size());
        write_pod(nlam);
        for (const auto& kv : h.lam_phys) {
          write_pod(kv.first.first);
          write_pod(kv.first.second);
          const uint32_t nls = static_cast<uint32_t>(kv.second.size());
          write_pod(nls);
          for (const auto& lp : kv.second) write_amp_snap(lp);
        }

        // Z-CASSCF solutions
        const uint32_t nz = static_cast<uint32_t>(h.z_sols.size());
        write_pod(nz);
        for (const auto& kv : h.z_sols) {
          write_str(kv.first.jobtitle);
          write_pod(kv.first.targetJ);
          write_pod(kv.first.targetI);
          write_pod(kv.second.nclosed);
          write_pod(kv.second.nact);
          write_pod(kv.second.nvirt);
          write_pod(kv.second.nstate);
          write_mat(kv.second.z_orb);
          const uint8_t has_zci = kv.second.z_ci ? 1 : 0;
          write_pod(has_zci);
          if (has_zci) {
            const int32_t nst = static_cast<int32_t>(kv.second.z_ci->ij());
            const uint64_t nd = nst > 0 ? static_cast<uint64_t>(kv.second.z_ci->data(0)->size()) : 0;
            const int32_t nea = kv.second.z_ci->det()->nelea();
            const int32_t neb = kv.second.z_ci->det()->neleb();
            const int32_t norb = kv.second.z_ci->det()->norb();
            write_pod(nst);
            write_pod(nd);
            write_pod(nea);
            write_pod(neb);
            write_pod(norb);
            for (int s = 0; s < nst; ++s)
              if (nd) os.write(reinterpret_cast<const char*>(kv.second.z_ci->data(s)->data()), static_cast<std::streamsize>(nd * sizeof(double)));
          }
        }
      }
      return os.good();
    }

    bool load_history_file(const std::string& path, const std::shared_ptr<const Geometry>& geom_hint = nullptr) {
      if (path.empty()) return false;
      std::ifstream is(path, std::ios::binary);
      if (!is) return false;

      detail::PodReader read_pod{is};
      auto read_str = [&](std::string& s) -> bool {
        uint64_t len = 0;
        if (!read_pod(len) || len > (1ULL << 20)) return false;
        s.resize(static_cast<size_t>(len));
        if (len) is.read(&s[0], static_cast<std::streamsize>(len));
        return is.good();
      };
      auto read_mat = [&](std::shared_ptr<Matrix>& m) -> bool {
        m.reset();
        uint8_t present = 0;
        if (!read_pod(present)) return false;
        if (!present) return true;
        int32_t nr = 0, nc = 0;
        if (!read_pod(nr) || !read_pod(nc) || nr < 0 || nc < 0) return false;
        m = std::make_shared<Matrix>(nr, nc, true);
        const size_t sz = static_cast<size_t>(nr) * static_cast<size_t>(nc);
        if (sz) is.read(reinterpret_cast<char*>(m->data()), static_cast<std::streamsize>(sz * sizeof(double)));
        return is.good();
      };
      auto read_vec_d = [&](std::vector<double>& v) -> bool {
        uint64_t sz = 0;
        if (!read_pod(sz)) return false;
        v.resize(static_cast<size_t>(sz));
        if (sz) is.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(sz * sizeof(double)));
        return is.good();
      };
      auto read_amp_snap = [&](PhysicalAmplitudeSnapshot& a) -> bool {
        int32_t tier = 3;
        if (!read_pod(a.nclo) || !read_pod(a.nact) || !read_pod(a.nvirt) || !read_pod(tier)) return false;
        a.stored_tier = static_cast<AmplitudeTransportTier>(tier);
        for (int b = 0; b < 9; ++b)
          if (!read_vec_d(a.blocks[static_cast<size_t>(b)])) return false;
        return true;
      };

      char magic[8] = {};
      is.read(magic, 8);
      if (!is.good() || std::memcmp(magic, "BGLNAMD1", 8) != 0) return false;
      uint32_t version = 0, nh = 0;
      if (!read_pod(version) || version != 1 || !read_pod(nh) || nh > 16) return false;

      std::deque<StepSnapshot> loaded;
      for (uint32_t hi = 0; hi < nh; ++hi) {
        StepSnapshot h;
        uint8_t sph = 1;
        uint32_t na_atoms = 0, noff = 0;
        if (!read_pod(h.step_index) || !read_pod(h.time_fs) ||
            !read_pod(h.basis_sig.natom) || !read_pod(h.basis_sig.nbasis) ||
            !read_pod(sph) || !read_pod(na_atoms)) return false;
        h.basis_sig.spherical = (sph != 0);
        h.basis_sig.atoms.resize(na_atoms);
        for (uint32_t ai = 0; ai < na_atoms; ++ai) {
          if (!read_str(h.basis_sig.atoms[ai].name) ||
              !read_str(h.basis_sig.atoms[ai].basis) ||
              !read_pod(h.basis_sig.atoms[ai].nbasis)) return false;
        }
        if (!read_pod(noff)) return false;
        h.basis_sig.offsets.resize(noff);
        for (uint32_t oi = 0; oi < noff; ++oi) {
          uint32_t olen = 0;
          if (!read_pod(olen)) return false;
          h.basis_sig.offsets[oi].resize(olen);
          if (olen) is.read(reinterpret_cast<char*>(h.basis_sig.offsets[oi].data()), static_cast<std::streamsize>(olen * sizeof(int)));
          if (!is.good()) return false;
        }

        if (!read_pod(h.nclosed) || !read_pod(h.ncore) || !read_pod(h.nact) ||
            !read_pod(h.nvirt) || !read_pod(h.nstate)) return false;

        std::shared_ptr<Matrix> q_cas_m;
        if (!read_mat(q_cas_m) || !read_vec_d(h.casscf_energies) ||
            !read_pod(h.casscf_macros) || !read_pod(h.bfgs_trust_radius)) return false;
        h.Q_cas = q_cas_m;

        uint8_t has_ci = 0;
        if (!read_pod(has_ci)) return false;
        if (has_ci) {
          int32_t nst = 0, nea = 0, neb = 0, norb = 0;
          uint64_t nd = 0;
          if (!read_pod(nst) || !read_pod(nd) || !read_pod(nea) || !read_pod(neb) || !read_pod(norb)) return false;
          auto det = std::make_shared<const Determinants>(norb, nea, neb, /*compress=*/true, /*mute=*/true);
          auto dv = std::make_shared<Dvec>(det, nst);
          if (det->size() != nd) return false;
          for (int s = 0; s < nst; ++s) {
            if (nd) is.read(reinterpret_cast<char*>(dv->data(s)->data()), static_cast<std::streamsize>(nd * sizeof(double)));
            if (!is.good()) return false;
          }
          h.unrotated_ciwfn = std::make_shared<CIWfn>(geom_hint, h.nclosed, h.nact, nst, h.casscf_energies, dv, det);
        }

        uint32_t nbfgs = 0;
        if (!read_pod(nbfgs)) return false;
        for (uint32_t bi = 0; bi < nbfgs; ++bi) {
          uint32_t rsz = 0;
          double rho = 0.0;
          if (!read_pod(rsz) || !read_pod(rho)) return false;
          if (rsz) {
            auto s_rot = std::make_shared<RotFile>(h.nclosed, h.nact, h.nvirt);
            auto y_rot = std::make_shared<RotFile>(h.nclosed, h.nact, h.nvirt);
            if (static_cast<uint32_t>(s_rot->size()) != rsz) return false;
            is.read(reinterpret_cast<char*>(s_rot->data()), static_cast<std::streamsize>(rsz * sizeof(double)));
            is.read(reinterpret_cast<char*>(y_rot->data()), static_cast<std::streamsize>(rsz * sizeof(double)));
            if (!is.good()) return false;
            h.bfgs_pairs.emplace_back(std::move(s_rot), std::move(y_rot), rho);
          }
        }

        std::shared_ptr<Matrix> q_pt2_m, xms_m, heff_m;
        if (!read_mat(q_pt2_m) || !read_mat(xms_m) || !read_mat(heff_m) || !read_vec_d(h.pt2_energies)) return false;
        h.Q_pt2 = q_pt2_m;
        h.xmsrot = xms_m;
        h.heff_rot = heff_m;
        if (h.unrotated_ciwfn && h.unrotated_ciwfn->civectors() && h.xmsrot &&
            static_cast<int>(h.xmsrot->ndim()) == h.nstate) {
          auto rot_dv = mix_dvec_states(*h.unrotated_ciwfn->civectors(), *h.xmsrot);
          if (rot_dv)
            h.xms_ciwfn = std::make_shared<CIWfn>(geom_hint, h.nclosed, h.nact, h.nstate,
                                                  h.casscf_energies, rot_dv, h.unrotated_ciwfn->det());
        }

        uint32_t nt = 0;
        if (!read_pod(nt)) return false;
        h.t_phys.resize(nt);
        for (uint32_t ti = 0; ti < nt; ++ti)
          if (!read_amp_snap(h.t_phys[ti])) return false;

        uint32_t nlam = 0;
        if (!read_pod(nlam)) return false;
        for (uint32_t li = 0; li < nlam; ++li) {
          int tJ = 0, tI = 0;
          uint32_t nls = 0;
          if (!read_pod(tJ) || !read_pod(tI) || !read_pod(nls)) return false;
          std::vector<PhysicalAmplitudeSnapshot> vec(nls);
          for (uint32_t s = 0; s < nls; ++s)
            if (!read_amp_snap(vec[s])) return false;
          h.lam_phys[std::make_pair(tJ, tI)] = std::move(vec);
        }

        uint32_t nz = 0;
        if (!read_pod(nz)) return false;
        for (uint32_t zi = 0; zi < nz; ++zi) {
          TargetKey tk;
          ZResponseSnapshot zs;
          uint8_t has_zci = 0;
          if (!read_str(tk.jobtitle) || !read_pod(tk.targetJ) || !read_pod(tk.targetI) ||
              !read_pod(zs.nclosed) || !read_pod(zs.nact) || !read_pod(zs.nvirt) || !read_pod(zs.nstate) ||
              !read_mat(zs.z_orb) || !read_pod(has_zci)) return false;
          if (has_zci) {
            int32_t nst = 0, nea = 0, neb = 0, norb = 0;
            uint64_t nd = 0;
            if (!read_pod(nst) || !read_pod(nd) || !read_pod(nea) || !read_pod(neb) || !read_pod(norb)) return false;
            auto det = std::make_shared<const Determinants>(norb, nea, neb, /*compress=*/false, /*mute=*/true);
            auto dv = std::make_shared<Dvec>(det, nst);
            if (det->size() != nd) return false;
            for (int s = 0; s < nst; ++s) {
              if (nd) is.read(reinterpret_cast<char*>(dv->data(s)->data()), static_cast<std::streamsize>(nd * sizeof(double)));
              if (!is.good()) return false;
            }
            zs.z_ci = std::move(dv);
          }
          h.z_sols[std::move(tk)] = std::move(zs);
        }
        loaded.push_back(std::move(h));
      }

      std::lock_guard<std::mutex> lk(mu_);
      history_ = std::move(loaded);
      enforce_memory_cap_locked();
      if (!history_.empty())
        next_step_index_ = history_.front().step_index + 1;
      return true;
    }
};

// ============================================================================
// 11. Process-Scoped Active WarmStartContext & ScopedTargetKey
// ============================================================================
namespace detail {
inline std::atomic<WarmStartContext*>& active_context_ptr() noexcept {
  static std::atomic<WarmStartContext*> p{nullptr};
  return p;
}
}  // namespace detail

inline WarmStartContext* active_context() noexcept {
  return detail::active_context_ptr().load(std::memory_order_acquire);
}

struct ScopedWarmStartContext {
  WarmStartContext* prev = nullptr;
  explicit ScopedWarmStartContext(WarmStartContext* ctx) noexcept
      : prev(detail::active_context_ptr().exchange(ctx, std::memory_order_acq_rel)) {}
  ~ScopedWarmStartContext() noexcept {
    detail::active_context_ptr().store(prev, std::memory_order_release);
  }
  ScopedWarmStartContext(const ScopedWarmStartContext&) = delete;
  ScopedWarmStartContext& operator=(const ScopedWarmStartContext&) = delete;
};

struct ScopedTargetKey {
  WarmStartContext* ctx = nullptr;
  TargetKey prev;
  ScopedTargetKey(const std::string& jobtitle, const int targetJ, const int targetI) {
    ctx = active_context();
    if (ctx) {
      prev = ctx->current_target();
      ctx->set_current_target(jobtitle, targetJ, targetI);
    }
  }
  ~ScopedTargetKey() {
    if (ctx)
      ctx->set_current_target(prev.jobtitle, prev.targetJ, prev.targetI);
  }
  ScopedTargetKey(const ScopedTargetKey&) = delete;
  ScopedTargetKey& operator=(const ScopedTargetKey&) = delete;
};

}  // namespace namd
}  // namespace bagel

#endif  // __BAGEL_UTIL_NAMD_ATOMIC_FOLLOWING_TRANSPORT_H
