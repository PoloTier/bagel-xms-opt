// Single-rank, real molecular three-center integrals. No raw DFBlock owner.
#ifndef BAGEL_DF_AO_PANELS_H
#define BAGEL_DF_AO_PANELS_H

#include <src/df/df.h>
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace bagel {
class Geometry;
namespace xms_memory {

struct PanelOptions {
  size_t width = 0;
  std::string directory;
  uint64_t file_limit = 0;
  bool probe = false;
};

const PanelOptions* panel_options(const Geometry& geometry);
bool direct_integrals();
enum class PanelMode { automatic, direct, half };
PanelMode z_panel_mode() noexcept;
PanelMode k_panel_mode() noexcept;
size_t factor_cache_bytes();

enum class Metric { raw, inverse_half, inverse };

// Each view belongs to the synchronous visit callback. The auxiliary index
// runs fastest, followed by the left AO, then the right AO. All P are local.
struct AOView {
  const double* data;
  size_t q, n, first, count;
  Metric metric;
};

class PanelDF final : public DFDist {
  using ShellPtr = std::shared_ptr<const Shell>;
  struct Entry { ShellPtr shell; size_t offset; };
  struct Panel {
    size_t shell_lo, shell_hi;
    size_t col_lo, col_hi;
    size_t pair_offset, pair_count;
  };
  struct QCache;
  template<class Consume>
  void visit_q_products(QCache& cache, const double* coeff, size_t k, double* half,
                        int workers, Consume consume, size_t active = 0, double* active_half = nullptr) const;
  struct ScratchPool;
  struct ScratchLease;

  std::vector<Entry> orbital_, aux_;
  std::vector<Panel> panels_;
  ShellPtr dummy_sph_, dummy_cart_;
  std::shared_ptr<const StaticDist> dist_;
  PanelOptions options_;
  double schwarz_thresh_ = 1.0e-14;
  size_t max_panel_pairs_ = 0;
  size_t max_panel_cols_ = 0;
  size_t total_tri_pairs_ = 0;

  std::vector<double> q_aux_;
  double max_q_aux_ = 0.0;
  mutable std::once_flag schwarz_once_;
  mutable std::vector<double> q_orb_;
  mutable std::atomic<bool> schwarz_ready_{false};

  struct File {
    int fd = -1;
    ~File();
  } file_;
  mutable std::unique_ptr<ScratchPool> scratch_;
  mutable std::atomic<uint64_t> generated_{0}, reads_{0}, writes_{0}, transforms_{0}, whitened_{0};

  void ensure_schwarz() const;
  struct ShellPairTask { size_t ir, is; double q_orb; };
  std::vector<ShellPairTask> active_pairs(size_t lo, size_t hi) const;
  template<class Fn> void visit_triples(const std::vector<ShellPairTask>& pairs,
                                        size_t aux_lo, size_t aux_hi, Fn store) const;
  template<class Prepare, class Add>
  bool try_direct(size_t nvec, size_t occupied, const double* x, double scale,
                  bool z_response, Prepare prepare, Add add) const;
  void generate_panel(size_t panel_idx, double* dest) const;
  void generate_rect(size_t first, size_t count, double* dest) const;
  void visit_triangular(const std::function<void(size_t, const Panel&, const double*)>& fn) const;

 public:
  PanelDF(const Geometry& g, double threshold, const PanelOptions& options);
  ~PanelDF() override;

  size_t num_panels() const noexcept { return panels_.size(); }
  size_t triangular_pairs() const noexcept { return total_tri_pairs_; }
  std::shared_ptr<const StaticDist> aux_dist() const noexcept { return dist_; }

  void visit(Metric metric, const std::function<void(const AOView&)>& fn, bool first_only = false) const;
  // Direct-call counts exclude declined attempts. A batched Z call handles
  // multiple RHSs in a single traversal of the auxiliary shells.
  void print_stats() const;
  void probe() const;

  // Optional reference-stage cache of prewhitened symmetric AO matrices.
  static size_t q_tile_width(size_t q, size_t pairs, bool file);
  void prepare_q_cache(const std::string& directory) const;
  void release_q_cache() const noexcept;
  bool has_q_cache() const noexcept;
  void contract_q_sources(const double* weights, size_t nvec, double* out) const;
  // J uses the supplied full density or 2 C C^T if j_density is null.
  // K always uses the first k columns of C. Optional trailing active
  // columns share the transform but never contribute to the core Fock.
  // Both returned halves are unscaled, each with its own occupied stride.
  bool try_add_cached_fock(const double* coeff, size_t k, double scale_ex, double scale_coulomb,
                           double* fock, double* half, const double* j_density = nullptr,
                           size_t active = 0, double* active_half = nullptr) const;
  bool try_add_cached_projected_k(size_t closed, size_t active, const double* x, const double* cc,
                                  const double* ac, const double* ca, double* yc, double* ya,
                                  const double* packed = nullptr) const;

  // Batched triangular BLAS-3 operators (single upper-triangular pass over panels).
  void coulomb_batch(const double* cd, size_t nvec, double* out) const;
  void density_batch(const double* den, size_t nvec, double* out) const;
  // In-place W times q-by-cols during the reference. False leaves data untouched.
  bool whiten_reference(double* data, size_t cols) const;
  void half_batch(const double* coeff, size_t ldc, size_t ncols, double* out, bool apply_j = false) const;
  // Add Z Term 1 to contiguous [vector,occupied,AO] targets. False leaves
  // every output untouched, allowing the half-transform path to take over.
  bool try_add_z_response(size_t nvec, size_t occupied, const double* x, const double* fulld,
                          double* out, PanelMode mode) const;

  // Projected exchange Term 2. rhs_c and rhs_a have column-major shapes
  // (q * (closed + active), closed) and (q * closed, active).
  bool try_add_projected_k(size_t closed, size_t active, const double* x,
                           const double* rhs_c, const double* rhs_a, double* yc, double* ya,
                           PanelMode mode) const;

  // Batched form_2index over `nvec` external 3-index tensors `others[v]` (q * n * m):
  // - same_left == true:  others[v] is (q, n, m), outs[v] is (n, m) col-major
  // - same_left == false: others[v] is (q, m, n), outs[v] is (n, m) col-major
  // Single triangular pass over all panels.
  void contract_batch(const double* const* others, size_t nvec, size_t m,
                      double scale, bool same_left, double* const* outs,
                      bool zero_out = true) const;

  std::shared_ptr<DFHalfDist> half(const MatView& coeff) const;
  std::shared_ptr<Matrix> contract(const ParallelDF& other, double scale, bool transpose) const;
  void coulomb(const double* cd, double* out) const;
  void density(const Matrix& den, double* out) const;
};

} // namespace xms_memory
} // namespace bagel
#endif
