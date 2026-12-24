#include <src/df/ao_panels.h>
#include <src/util/f77.h>
#include <src/util/parallel/xms_memory_budget.h>
#include <src/util/parallel/xms_memory_plan.h>
#include <src/util/parallel/thread_budget.h>
#include <src/wfn/geometry.h>
#include <src/integral/rys/eribatch.h>
#include <src/integral/libint/libint.h>
#ifdef HAVE_MKL_H
#include <mkl_cblas.h>
#endif
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <unistd.h>

using namespace std;
using namespace bagel;
using namespace bagel::xms_memory;
using namespace bagel::xms_memory::sizing;

namespace {

constexpr size_t kPersistentPanelLimitBytes = 64 * mib;
// Match the Term-1 allowance in CPCASSCF's z_problem.
constexpr size_t kResponseCapBytes = 2048 * mib;
constexpr size_t kBatchWorkspaceCapBytes = 16 * mib;

// Keep positioning independent of other readers. A short read, including EOF,
// cannot silently turn an incomplete panel into a valid zero-filled column.
void transfer(int fd, double* data, size_t bytes, size_t offset, bool writing) {
  char* p = reinterpret_cast<char*>(data);
  while (bytes) {
    const auto part = min<size_t>(bytes, 32 * mib);
    const ssize_t n = writing ? pwrite(fd, p, part, offset) : pread(fd, p, part, offset);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) throw Refused(string("AO scratch transfer failed: ") + (n < 0 ? strerror(errno) : "short file"));
    bytes -= static_cast<size_t>(n);
    offset += static_cast<size_t>(n);
    p += n;
  }
}

double shell_pair_schwarz(const shared_ptr<const Shell>& b0, const shared_ptr<const Shell>& b1) {
  const array<shared_ptr<const Shell>, 4> input{{b1, b0, b1, b0}};
#ifdef LIBINT_INTERFACE
  Libint eribatch(input);
#else
  ERIBatch eribatch(input, 0.0);
#endif
  eribatch.compute();
  const double* eridata = eribatch.data();
  const int datasize = eribatch.data_size();
  double cmax = 0.0;
  for (int xi = 0; xi != datasize; ++xi) {
    const double val = sqrt(abs(eridata[xi]));
    if (val > cmax) cmax = val;
  }
  return cmax;
}

void parallel_zero(double* dst, size_t count) {
  if (count == 0) return;
  const int nthreads = thread_budget::worker_threads();
  if (nthreads <= 1 || count < 65536) {
    fill_n(dst, count, 0.0);
    return;
  }
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(nthreads)
#endif
  for (size_t i = 0; i < count; ++i) {
    dst[i] = 0.0;
  }
}

// Pair order for a symmetric AO matrix split into two halves A and B.
// Put AA (upper) and BB (lower, shifted down one row) in the same
// rectangle, then AB. This is a permutation of n*(n+1)/2 entries even
// for odd n. Each block is directly usable by column-major BLAS.
struct FoldedPairs {
  size_t a, b, ld, ab;
  explicit FoldedPairs(size_t n)
      : a((n+1)/2), b(n/2), ld(b+1), ab(a*ld) {}

  // Map an upper triangle entry, i <= j.
  size_t index(size_t i, size_t j) const {
    if (j < a) return i + ld*j;
    if (i < a) return ab + i + a*(j-a);
    return 1 + (j-a) + ld*(i-a);
  }

#ifdef HAVE_MKL_H
  void pack(const double* upper, double* folded) const {
    for (size_t j = 0; j < a; ++j)
      copy_n(upper + j*(j+1)/2, j+1, folded + ld*j);
    for (size_t j = a; j < a+b; ++j)
      copy_n(upper + j*(j+1)/2, a, folded + ab + a*(j-a));
    for (size_t lo = 0; lo < b; lo += 16) {
      const size_t hi = min(b, lo+16);
      for (size_t i = 0; i < hi; ++i)
        for (size_t j = max(i,lo); j < hi; ++j)
          folded[1+j+ld*i] = upper[(a+j)*(a+j+1)/2+a+i];
    }
  }

  void multiply(const double* l, const double* t, size_t k, double* u) const {
    const size_t n = a+b;
    cblas_dsymm(CblasColMajor, CblasLeft, CblasUpper, a, k, 1.0, l, ld, t, n, 0.0, u, n);
    cblas_dsymm(CblasColMajor, CblasLeft, CblasLower, b, k, 1.0, l+1, ld, t+a, n, 0.0, u+a, n);
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans, a, k, b, 1.0, l+ab, a, t+a, n, 1.0, u, n);
    cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans, b, k, a, 1.0, l+ab, a, t, n, 1.0, u+a, n);
  }
#endif
};

} // namespace

namespace {
// Apply W = U diag(s^(-1/2)) U^T without first rounding the large, mutually
// cancelling entries of W. Rotate back to the original auxiliary coordinates:
// saved halves can then be contracted with the ordinary DF/SMITH intermediates.
struct ReferenceMetric {
  Workspace charge;
  const size_t q;
  unique_ptr<double[]> u;
  vector<double> inv;

  ReferenceMetric(Matrix& metric, double threshold)
      : charge(fp64({metric.ndim(), metric.ndim()+1})), q(metric.ndim()),
        u(new double[q*q]), inv(q) {
    VectorB roots(q);
    metric.diagonalize(roots);
    copy_n(metric.data(), q*q, u.get());
    charge.materialized();
    size_t rank = 0;
    for (size_t i = 0; i < q; ++i) {
      if (!isfinite(roots(i))) throw Refused("nonfinite Coulomb metric eigenvalue");
      const bool keep = roots(i) > threshold;
      if (keep) {
        inv[i] = 1.0 / sqrt(roots(i));
        ++rank;
      }
      // Preserve Matrix::inverse_half for consumers that still need dense W.
      const double scale = keep ? 1.0 / sqrt(sqrt(roots(i))) : 0.0;
      dscal_(q, scale, metric.element_ptr(0, i), 1);
    }
    if (!rank) throw Refused("empty Coulomb metric subspace");
    metric = metric ^ metric;
    fprintf(stderr, "XMS_REFERENCE_METRIC q=%zu rank=%zu threshold=%.16e min_keep=%.16e max_drop=%.16e\n",
            q, rank, threshold, roots(q-rank), rank == q ? 0.0 : roots(q-rank-1));
  }

  // Raw half transforms and the Coulomb source are both q-by-cols.
  void whiten(double* data, size_t cols) const {
    const size_t width = min<size_t>(cols, 256);
    Workspace hold(fp64({q,width}));
    unique_ptr<double[]> tmp(new double[q*width]);
    for (size_t j = 0; j < cols; j += width) {
      const size_t n = min(cols-j, width);
      double* block = data + q*j;
      dgemm_("T","N",q,n,q,1.0,u.get(),q,block,q,0.0,tmp.get(),q);
      if (!j) hold.materialized();
      for (size_t col = 0; col < n; ++col)
        for (size_t i = 0; i < q; ++i) tmp[col*q+i] *= inv[i];
      dgemm_("N","N",q,n,q,1.0,u.get(),q,tmp.get(),q,0.0,block,q);
    }
  }
};

} // namespace

// A reference-stage cache of L_Q = (V^(-1/2) A)_Q. The file layout is
// [auxiliary tile][AO panel][Q in tile][packed pair in panel]. A whole
// read tile is contiguous and setup never needs a full transposed tensor.
struct PanelDF::QCache {
  unique_ptr<Workspace> charge;
  unique_ptr<double[]> memory;
  File disk;
  bool folded = false;
  size_t width = 0;
  atomic<uint64_t> focks{0}, saved{0}, active_halves{0}, projections{0}, sources{0}, reads{0};
};

struct PanelDF::ScratchPool {
  shared_ptr<QCache> q_cache;
  shared_ptr<const ReferenceMetric> reference_metric;
  atomic<uint64_t> z_direct_calls{0}, z_direct_rhs{0}, k_direct_calls{0};
  mutex mu;
  // Member order: charge outlives buf so reservation releases after buffer frees.
  unique_ptr<Workspace> charge;
  unique_ptr<double[]> buf;
  size_t cap = 0;
  bool in_use = false;

  ~ScratchPool() {
    buf.reset();
    charge.reset();
  }
};

struct PanelDF::ScratchLease {
  ScratchPool* pool = nullptr;
  unique_ptr<Workspace> owned_charge;
  unique_ptr<double[]> owned_buf;
  double* data = nullptr;

  ScratchLease(ScratchPool* p, size_t elems) {
    if (elems == 0) return;
    const size_t bytes = fp64({elems});
    if (p && bytes <= kPersistentPanelLimitBytes) {
      lock_guard<mutex> lock(p->mu);
      if (!p->in_use) {
        if (p->cap < elems) {
          // Release old buffer before allocating new one so ledger never double-charges.
          p->buf.reset();
          p->charge.reset();
          p->cap = 0;
          unique_ptr<Workspace> next_charge(new Workspace(bytes));
          unique_ptr<double[]> next_buf(new double[elems]);
          next_charge->materialized();
          p->charge = move(next_charge);
          p->buf = move(next_buf);
          p->cap = elems;
        }
        p->in_use = true;
        pool = p;
        data = p->buf.get();
        return;
      }
    }
    owned_charge.reset(new Workspace(bytes));
    owned_buf.reset(new double[elems]);
    owned_charge->materialized();
    data = owned_buf.get();
  }

  ScratchLease(const ScratchLease&) = delete;
  ScratchLease& operator=(const ScratchLease&) = delete;

  ~ScratchLease() {
    owned_buf.reset();
    owned_charge.reset();
    if (pool) {
      lock_guard<mutex> lock(pool->mu);
      pool->in_use = false;
    }
  }
};

PanelDF::File::~File() { if (fd >= 0) close(fd); }

PanelDF::~PanelDF() {
  scratch_.reset();
}

PanelDF::PanelDF(const Geometry& g, double threshold, const PanelOptions& options)
    : DFDist(g.nbasis(), g.naux(), nullptr, nullptr, nullptr, true),
      dummy_sph_(make_shared<const Shell>(true)),
      dummy_cart_(make_shared<const Shell>(false)),
      dist_(make_shared<StaticDist>(naux_, 1)),
      options_(options),
      schwarz_thresh_(g.schwarz_thresh() > 0.0 ? min(1.0e-14, g.schwarz_thresh() * 1.0e-2) : 0.0),
      scratch_(new ScratchPool()) {
  if (mpi__->size() != 1 || !options.width || !naux_ || !nindex1_ || nindex1_ > lp64 / naux_ ||
      options.width > lp64 / nindex1_)
    throw Refused("AO panel requires one rank and LP64-compatible strides");

  size_t n = 0, q = 0;
  vector<ShellPtr> shells;
  for (const auto& atom : g.atoms()) {
    for (const auto& sh : atom->shells()) {
      orbital_.push_back({sh, n});
      n += sh->nbasis();
    }
  }
  for (const auto& atom : g.aux_atoms()) {
    for (const auto& sh : atom->shells()) {
      shells.push_back(sh);
      aux_.push_back({sh, q});
      q += sh->nbasis();
    }
  }
  if (n != nindex1_ || q != naux_)
    throw Refused("AO panel shell dimensions do not match geometry");

  // Partition orbital shells into contiguous, shell-aligned upper-triangular panels.
  const size_t S = orbital_.size();
  size_t sh = 0;
  size_t pair_off = 0;
  while (sh < S) {
    const size_t sh_lo = sh;
    const size_t col_lo = orbital_[sh].offset;
    size_t col_hi = col_lo + orbital_[sh].shell->nbasis();
    ++sh;
    while (sh < S && (col_hi - col_lo) + orbital_[sh].shell->nbasis() <= options_.width) {
      col_hi += orbital_[sh].shell->nbasis();
      ++sh;
    }
    const size_t count = col_hi - col_lo;
    const size_t pairs = count * (col_lo + col_hi + 1) / 2;
    panels_.push_back({sh_lo, sh, col_lo, col_hi, pair_off, pairs});
    pair_off += pairs;
    max_panel_pairs_ = max(max_panel_pairs_, pairs);
    max_panel_cols_ = max(max_panel_cols_, count);
  }
  total_tri_pairs_ = pair_off;
  if (total_tri_pairs_ != n * (n + 1) / 2 || max_panel_pairs_ > lp64 / q)
    throw Refused("AO triangular panel dimensions exceed LP64 extent");

  // Check file limit BEFORE computing 2-index / 3-index integrals so insufficient
  // scratch refuses immediately with no leftover scratch files.
  const size_t total_file_bytes = fp64({q, total_tri_pairs_});
  if (!options.directory.empty()) {
    if (total_file_bytes > options.file_limit ||
        total_file_bytes > static_cast<uint64_t>(numeric_limits<off_t>::max()))
      throw Refused("AO scratch needs " + to_string(total_file_bytes) +
                    " bytes, limit=" + to_string(options.file_limit));
    if (thread_budget::is_tmpfs_path(options.directory))
      throw Refused("AO file storage requires a disk directory, tmpfs consumes the job memory budget");
  }

  // Compute exact 2-center Coulomb metric J first so we can extract Q_aux(ia) =
  // max_{P in ia} sqrt(|(P|P)|) before inverting J -> J^{-1/2}.
  compute_2index(shells, threshold, false);
  q_aux_.resize(aux_.size(), 0.0);
  max_q_aux_ = 0.0;
  for (size_t ia = 0; ia < aux_.size(); ++ia) {
    const size_t off = aux_[ia].offset;
    const size_t nb = aux_[ia].shell->nbasis();
    double amax = 0.0;
    for (size_t p = 0; p < nb; ++p) {
      const double diag = abs(data2_->element(off + p, off + p));
      const double s = sqrt(diag);
      if (s > amax) amax = s;
    }
    q_aux_[ia] = amax;
    if (amax > max_q_aux_) max_q_aux_ = amax;
  }
  if (ledger() && !options.probe && data2_->localized() && threshold > 0.0)
    scratch_->reference_metric = make_shared<ReferenceMetric>(*data2_, threshold);
  else
    data2_->inverse_half(threshold);
  data2_->localize();

  if (!options.directory.empty()) {
    string path = options.directory + "/bagel-ao-XXXXXX";
    file_.fd = mkstemp(&path[0]);
    if (file_.fd < 0) throw Refused(string("cannot create AO scratch: ") + strerror(errno));
    if (unlink(path.c_str())) throw Refused("cannot unlink temporary AO file");
    const int err = posix_fallocate(file_.fd, 0, static_cast<off_t>(total_file_bytes));
    if (err) throw Refused(string("cannot reserve AO scratch: ") + strerror(err));

    ensure_schwarz();
    ScratchLease lease(scratch_.get(), q * max_panel_pairs_);
    for (size_t pi = 0; pi < panels_.size(); ++pi) {
      const Panel& p = panels_[pi];
      generate_panel(pi, lease.data);
      const size_t bytes = fp64({q, p.pair_count});
      transfer(file_.fd, lease.data, bytes, fp64({q, p.pair_offset}), true);
      writes_ += bytes;
    }
    if (fdatasync(file_.fd)) throw Refused("AO scratch synchronization failed");
  }
}

void PanelDF::ensure_schwarz() const {
  if (schwarz_thresh_ <= 0.0) return;
  call_once(schwarz_once_, [&] {
    const size_t S = orbital_.size();
    const size_t npairs = S * (S + 1) / 2;
    q_orb_.assign(npairs, 0.0);
    vector<pair<size_t, size_t>> work;
    work.reserve(npairs);
    for (size_t is = 0; is < S; ++is)
      for (size_t ir = 0; ir <= is; ++ir)
        work.emplace_back(ir, is);

    thread_budget::ParallelExceptionSlot errors;
    const int nthreads = thread_budget::worker_threads();
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 16) num_threads(nthreads)
#endif
    for (size_t idx = 0; idx < work.size(); ++idx) {
      if (errors.has_exception()) continue;
      errors.run([&] {
        const size_t ir = work[idx].first;
        const size_t is = work[idx].second;
        q_orb_[is * (is + 1) / 2 + ir] = shell_pair_schwarz(orbital_[ir].shell, orbital_[is].shell);
      });
    }
    errors.rethrow_if_any();
    schwarz_ready_.store(true, memory_order_release);
  });
}

vector<PanelDF::ShellPairTask> PanelDF::active_pairs(size_t lo, size_t hi) const {
  ensure_schwarz();
  const bool screen = schwarz_thresh_ > 0.0;
  vector<ShellPairTask> pairs;
  pairs.reserve((hi - lo) * (hi + lo + 1) / 2);
  for (size_t is = lo; is < hi; ++is) {
    const size_t row_base = is * (is + 1) / 2;
    for (size_t ir = 0; ir <= is; ++ir) {
      const double qo = screen ? q_orb_[row_base + ir] : 1.0;
      if (screen && max_q_aux_ * qo < schwarz_thresh_) continue;
      pairs.push_back({ir, is, qo});
    }
  }

  return pairs;
}

template<class Fn>
void PanelDF::visit_triples(const vector<ShellPairTask>& pairs, size_t aux_lo, size_t aux_hi,
                            Fn store) const {
  const bool screen = schwarz_thresh_ > 0.0;
  const size_t A = aux_hi - aux_lo;
  const size_t jobs = product({pairs.size(), A});
  thread_budget::ParallelExceptionSlot errors;
  const int nthreads = thread_budget::worker_threads();
#ifdef _OPENMP
  #pragma omp parallel for schedule(dynamic, 8) num_threads(nthreads)
#endif
  for (size_t task = 0; task < jobs; ++task) {
    if (errors.has_exception()) continue;
    errors.run([&] {
      const auto& sp = pairs[task / A];
      const size_t ia = aux_lo + task % A;
      if (screen && q_aux_[ia] * sp.q_orb < schwarz_thresh_) return;

      const auto& aux = aux_[ia];
      const auto& left = orbital_[sp.ir];
      const auto& right = orbital_[sp.is];
      const ShellPtr& dummy = aux.shell->spherical() ? dummy_sph_ : dummy_cart_;
      const array<ShellPtr, 4> input{{dummy, aux.shell, left.shell, right.shell}};
#ifdef LIBINT_INTERFACE
      Libint batch(input, 2.0);
#else
      ERIBatch batch(input, 2.0);
#endif
      batch.compute();
      store(aux, left, right, sp.ir == sp.is, batch.data(0));
    });
  }
  errors.rethrow_if_any();
}

void PanelDF::generate_panel(size_t panel_idx, double* dest) const {
  const Panel& panel = panels_[panel_idx];
  const size_t q = naux_;
  parallel_zero(dest, q * panel.pair_count);
  const auto pairs = active_pairs(panel.shell_lo, panel.shell_hi);
  visit_triples(pairs, 0, aux_.size(), [&](const Entry& aux, const Entry& left, const Entry& right,
                                           bool diagonal, const double* raw) {
    const size_t p = aux.shell->nbasis(), nr = left.shell->nbasis(), ns = right.shell->nbasis();
    for (size_t y = 0; y < ns; ++y) {
      const size_t s = right.offset + y;
      const size_t col = s * (s + 1) / 2 - panel.pair_offset;
      for (size_t x = 0; x < (diagonal ? y + 1 : nr); ++x)
        copy_n(raw + p * (x + nr * y), p, dest + aux.offset + q * (col + left.offset + x));
    }
  });
  ++generated_;
}

// Stream symmetric AO matrices by whole auxiliary shells. Both projected
// exchange and Z Term 1 have the form sum_P (A_P X_v) W_P. The callers
// supply the occupied weights and scatter the result into existing targets.
template<class Prepare, class Add>
bool PanelDF::try_direct(size_t nvec, size_t m, const double* x, double scale,
                         bool z_response, Prepare prepare, Add add) const {
  const size_t n = nindex1_, q = naux_;
  if (!m || !nvec || m > lp64 / m || m > lp64 / nvec) return false;
  const size_t half = fp64({q, n, m});

  // Stay within one half transform and the Z Term-1 cap. Include the task list
  // and both thread-local arrays. Decline before writing any output if a
  // complete auxiliary shell cannot fit alongside the RHS group.
  const size_t budget = min(kResponseCapBytes, half);
  const int threads = thread_budget::worker_threads();
  const size_t nt = threads, nm = n*m, mm = m*m, nn = n*n, stride = nm*nvec;
  const size_t shells = orbital_.size();
  const size_t tasks = product({sizeof(ShellPairTask), shells, shells + 1}) / 2;
  const size_t fixed = sum({tasks, fp64({2, nt, stride})});
  if (fixed >= budget) return false;
  size_t max_shell = 0;
  for (const auto& a : aux_) max_shell = max<size_t>(max_shell, a.shell->nbasis());
  const size_t capacity = (budget - fixed) / sizeof(double);
  const size_t width = min({q, max<size_t>(80, max_shell), capacity / (nn + mm)});
  if (width < max_shell || !width) return false;
  const bool full_weights = z_response && mm <= (capacity - width*nn) / q;
  // The Z solver already reserves Term 1. Projected exchange runs outside
  // that reservation and must charge its own temporary storage.
  unique_ptr<Workspace> charge;
  if (!z_response)
    charge.reset(new Workspace(sum({fixed, fp64({width, nn}), fp64({width, mm})})));
  const auto pairs = active_pairs(0, shells);
  vector<double> weights(mm * (full_weights ? q : width));
  unique_ptr<double[]> ao(new double[width*nn]);
  vector<double> h(nt * stride), partial(nt * stride);
  if (charge) charge->materialized();
  if (full_weights) prepare(0, q, weights.data(), threads);
  for (size_t lo = 0; lo < aux_.size();) {
    const size_t first = aux_[lo].offset;
    size_t hi = lo + 1;
    while (hi < aux_.size() && aux_[hi].offset + aux_[hi].shell->nbasis() - first <= width) ++hi;
    const size_t count = (hi == aux_.size() ? q : aux_[hi].offset) - first;
    if (!full_weights) prepare(first, count, weights.data(), threads);
    const double* w = weights.data() + (full_weights ? first*mm : 0);
    parallel_zero(ao.get(), count*nn);
    visit_triples(pairs, lo, hi, [&](const Entry& aux, const Entry& left, const Entry& right,
                                     bool diagonal, const double* raw) {
      const size_t p = aux.shell->nbasis(), nr = left.shell->nbasis(), ns = right.shell->nbasis();
      for (size_t a = 0; a < p; ++a) {
        double* tile = ao.get() + nn*(aux.offset - first + a);
        for (size_t j = 0; j < ns; ++j) {
          const size_t s = right.offset + j;
          for (size_t i = 0; i < (diagonal ? j + 1 : nr); ++i) {
            const size_t r = left.offset + i;
            tile[r + n*s] = tile[s + n*r] = raw[a + p*(i + nr*j)];
          }
        }
      }
    });
    ++generated_;
#ifdef _OPENMP
    #pragma omp parallel num_threads(threads)
#endif
    {
      thread_budget::ScopedMklLocalThreads one(1);
      size_t tid = 0;
#ifdef _OPENMP
      tid = omp_get_thread_num();
#endif
      double* local = h.data() + tid*stride;
      double* y = partial.data() + tid*stride;
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (size_t a = 0; a < count; ++a) {
        dgemm_("N", "N", n, m*nvec, n, 1.0, ao.get() + a*nn, n, x, n, 0.0, local, n);
        for (size_t v = 0; v < nvec; ++v)
          dgemm_("N", "N", n, m, m, scale, local + v*nm, n, w + a*mm, m, 1.0, y + v*nm, n);
      }
    }
    lo = hi;
  }
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(threads)
#endif
  for (size_t i = 0; i < stride; ++i) {
    double value = 0.0;
    for (size_t t = 0; t < nt; ++t) value += partial[i + t*stride];
    add(i, value);
  }
  return true;
}

// In 2 (J^(-1/2) A X)^T D, move the metric onto the smaller occupied pair
// D. A_P is symmetric. All RHS share A_P and W_P = (D^T J^(-1/2))_{:,P}
// while the tile is hot. There is no q*n*occupied half transform.
bool PanelDF::try_add_z_response(size_t nvec, size_t occupied, const double* x,
                                 const double* fulld, double* out, PanelMode mode) const {
  if (!occupied || !nvec || mode == PanelMode::half) return false;
  const size_t n = nindex1_, q = naux_, m = occupied;
  const size_t half = fp64({q, n, m});
  // Prefer an existing file when one half transform fits in one pass.
  if (mode == PanelMode::automatic && file_.fd >= 0 && half <= kResponseCapBytes) return false;
  auto prepare = [&](size_t first, size_t count, double* w, int) {
    dgemm_("T", "N", m*m, count, q, 1.0, fulld, q, data2_->data() + first*q, q, 0.0, w, m*m);
  };
  if (!try_direct(nvec, m, x, 2.0, true, prepare, [&](size_t i, double v) { out[i] += v; }))
    return false;
  ++scratch_->z_direct_calls;
  scratch_->z_direct_rhs += nvec;
  return true;
}

bool PanelDF::try_add_projected_k(size_t c, size_t a, const double* x,
                                  const double* rhs_c, const double* rhs_a, double* yc, double* ya,
                                  PanelMode mode) const {
  if (!c || mode == PanelMode::half) return false;
  const size_t m = sum({c, a}), q = naux_, nc = nindex1_*c;
  // For small problems the cached half is competitive. A changed reduction
  // order can also increase the number of subsequent Z iterations.
  if (mode == PanelMode::automatic &&
      (file_.fd >= 0 || fp64({q, nindex1_, m}) <= kResponseCapBytes)) return false;
  // MacroDFCache has already applied the metric. Repack just this tile,
  // padding the missing active-active block with exact zeros.
  auto prepare = [&](size_t first, size_t count, double* w, int threads) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(threads)
#endif
    for (size_t p = 0; p < count; ++p) {
      double* dst = w + m*m*p;
      for (size_t i = 0; i < m*c; ++i) dst[i] = rhs_c[q*i + first + p];
      for (size_t j = 0; j < a; ++j) {
        double* col = dst + (c+j)*m;
        for (size_t i = 0; i < c; ++i) col[i] = rhs_a[q*(i + c*j) + first + p];
        fill_n(col + c, a, 0.0);
      }
    }
  };
  const bool used = try_direct(1, m, x, -0.25, false, prepare, [&](size_t i, double v) {
    if (i < nc) yc[i] += v;
    else ya[i-nc] += v;
  });
  if (used) ++scratch_->k_direct_calls;
  return used;
}

void PanelDF::generate_rect(size_t first, size_t count, double* dest) const {
  const size_t last = first + count;
  const size_t q = naux_, n = nindex1_;
  const size_t S = orbital_.size(), A = aux_.size();
  const bool screen = (schwarz_thresh_ > 0.0);

  size_t lo = 0, hi = S;
  while (lo + 1 < S && orbital_[lo + 1].offset <= first) ++lo;
  while (hi > lo && orbital_[hi - 1].offset >= last) --hi;

  parallel_zero(dest, q * n * count);

  // Compute local Schwarz bounds only for [lo, hi) x [0, S) if full q_orb_ is not built yet
  // (keeps cold ao_probe on huge 2TPE O(S) instead of O(S^2)).
  const bool have_full_q = schwarz_ready_.load(memory_order_acquire);
  const size_t ncol_sh = hi - lo;
  vector<double> local_q;
  if (screen && !have_full_q) {
    local_q.assign(ncol_sh * S, 0.0);
    thread_budget::ParallelExceptionSlot q_err;
    const int nthreads = thread_budget::worker_threads();
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 16) num_threads(nthreads)
#endif
    for (size_t idx = 0; idx < ncol_sh * S; ++idx) {
      if (q_err.has_exception()) continue;
      q_err.run([&] {
        const size_t is = lo + idx / S;
        const size_t ir = idx % S;
        const size_t a = min(ir, is), b = max(ir, is);
        local_q[idx] = shell_pair_schwarz(orbital_[a].shell, orbital_[b].shell);
      });
    }
    q_err.rethrow_if_any();
  }

  struct RectPair { size_t ir, is; double q_orb; };
  vector<RectPair> pairs;
  pairs.reserve(ncol_sh * S);
  for (size_t is = lo; is < hi; ++is) {
    for (size_t ir = 0; ir < S; ++ir) {
      double qo = 1.0;
      if (screen) {
        if (have_full_q) {
          const size_t a = min(ir, is), b = max(ir, is);
          qo = q_orb_[b * (b + 1) / 2 + a];
        } else {
          qo = local_q[(is - lo) * S + ir];
        }
        if (max_q_aux_ * qo < schwarz_thresh_) continue;
      }
      pairs.push_back({ir, is, qo});
    }
  }

  const size_t jobs = pairs.size() * A;
  thread_budget::ParallelExceptionSlot errors;
  const int nthreads = thread_budget::worker_threads();
#ifdef _OPENMP
  #pragma omp parallel for schedule(dynamic, 8) num_threads(nthreads)
#endif
  for (size_t task = 0; task < jobs; ++task) {
    if (errors.has_exception()) continue;
    errors.run([&] {
      const auto& sp = pairs[task / A];
      const size_t ia = task % A;
      if (screen && q_aux_[ia] * sp.q_orb < schwarz_thresh_) return;

      const auto& aux = aux_[ia];
      const auto& left = orbital_[min(sp.ir, sp.is)];
      const auto& right = orbital_[max(sp.ir, sp.is)];
      const auto& col = orbital_[sp.is];
      const auto& row = orbital_[sp.ir];
      const size_t p = aux.shell->nbasis(), nr = left.shell->nbasis();
      const ShellPtr& dummy = aux.shell->spherical() ? dummy_sph_ : dummy_cart_;
      const array<ShellPtr, 4> input{{dummy, aux.shell, left.shell, right.shell}};
#ifdef LIBINT_INTERFACE
      Libint batch(input, 2.0);
#else
      ERIBatch batch(input, 2.0);
#endif
      batch.compute();
      const double* base = batch.data(0);
      const size_t s_lo = max(first, col.offset);
      const size_t s_hi = min(last, col.offset + col.shell->nbasis());
      const size_t r_lo = row.offset;
      const size_t r_hi = row.offset + row.shell->nbasis();
      for (size_t s = s_lo; s < s_hi; ++s) {
        for (size_t r = r_lo; r < r_hi; ++r) {
          const size_t x = min(r, s) - left.offset;
          const size_t y = max(r, s) - right.offset;
          copy_n(base + p * (x + nr * y), p, dest + aux.offset + q * (r + n * (s - first)));
        }
      }
    });
  }
  errors.rethrow_if_any();
  ++generated_;
}

void PanelDF::visit_triangular(const function<void(size_t, const Panel&, const double*)>& fn) const {
  const size_t q = naux_;
  if (panels_.empty()) return;
  ScratchLease lease(scratch_.get(), q * max_panel_pairs_);
  for (size_t pi = 0; pi < panels_.size(); ++pi) {
    const Panel& p = panels_[pi];
    if (file_.fd >= 0) {
      const size_t bytes = fp64({q, p.pair_count});
      transfer(file_.fd, lease.data, bytes, fp64({q, p.pair_offset}), false);
      reads_ += bytes;
    } else {
      generate_panel(pi, lease.data);
    }
    fn(pi, p, lease.data);
  }
}

bool PanelDF::has_q_cache() const noexcept {
  return bool(atomic_load(&scratch_->q_cache));
}

size_t PanelDF::q_tile_width(size_t q, size_t tri, bool file) {
  const size_t workers = thread_budget::worker_threads();
  // The 128 MiB cap bounds the file read buffer. In-memory Q matrices
  // are accessed in place, so keep at least one Q per worker up to 64.
  const size_t max_width = min<size_t>(64, max<size_t>(file ? 1 : workers, (128*mib) / fp64({tri})));
  return min(q, max_width >= workers ? (max_width/workers)*workers : max_width);
}

void PanelDF::prepare_q_cache(const string& directory) const {
  if (has_q_cache()) throw Refused("duplicate reference Q cache");
  const size_t q = naux_, tri = total_tri_pairs_, bytes = fp64({q, tri});
  if (tri > lp64) throw Refused("Q cache packed dimension exceeds LP64");
  auto cache = make_shared<QCache>();
  const bool disk = !directory.empty();
  cache->width = q_tile_width(q, tri, disk);
  if (disk) {
    if (bytes > static_cast<size_t>(numeric_limits<off_t>::max()) ||
        thread_budget::is_tmpfs_path(directory))
      throw Refused("reference Q cache requires a disk directory and addressable file size");
    string name = directory + "/bagel-q-XXXXXX";
    cache->disk.fd = mkstemp(&name[0]);
    if (cache->disk.fd < 0) throw Refused(string("cannot create Q scratch: ") + strerror(errno));
    if (unlink(name.c_str())) throw Refused("cannot unlink Q scratch file");
    const int err = posix_fallocate(cache->disk.fd, 0, static_cast<off_t>(bytes));
    if (err) throw Refused(string("cannot reserve Q scratch: ") + strerror(err));
  } else {
    cache->charge.reset(new Workspace(bytes));
    cache->memory.reset(new double[q*tri]);
  }

  // Keep the full metric inner dimension. Only output Q rows are tiled.
  // Group several file tiles into one BLAS call for better metric reuse.
  const size_t width = cache->width;
  const size_t tiles = max<size_t>(1, (64*mib) / fp64({max_panel_pairs_, width}));
  const size_t slab = min(q, tiles*width);
  unique_ptr<Workspace> white_charge;
  unique_ptr<double[]> white;
  if (disk) {
    white_charge.reset(new Workspace(fp64({max_panel_pairs_, slab})));
    white.reset(new double[max_panel_pairs_*slab]);
  }
  // Keep one projected panel, never a second copy of the AO triangle.
  const auto metric = atomic_load(&scratch_->reference_metric);
  unique_ptr<Workspace> projected_charge;
  unique_ptr<double[]> projected;
  if (metric) {
    projected_charge.reset(new Workspace(fp64({q, max_panel_pairs_})));
    projected.reset(new double[q*max_panel_pairs_]);
  }
  visit_triangular([&](size_t, const Panel& panel, const double* raw) {
    const size_t pairs = panel.pair_count;
    const double* right = data2_->data();
    const double* left = raw;
    const char* op = "T";
    size_t ld = q;
    if (metric) {
      // (A^T U) diag(s^(-1/2)) is shared by all output Q tiles.
      right = metric->u.get();
      dgemm_("T", "N", pairs, q, q, 1.0, raw, q, right, q, 0.0, projected.get(), pairs);
      for (size_t i = 0; i < q; ++i)
        dscal_(pairs, metric->inv[i], projected.get()+i*pairs, 1);
      left = projected.get();
      op = "N";
      ld = pairs;
    }
    if (!disk) {
      dgemm_(op, "T", pairs, q, q, 1.0, left, ld, right, q, 0.0,
             cache->memory.get() + panel.pair_offset, tri);
      return;
    }
    for (size_t first = 0; first < q; first += slab) {
      const size_t rows = min(slab, q-first);
      dgemm_(op, "T", pairs, rows, q, 1.0, left, ld, right+first, q,
             0.0, white.get(), pairs);
      for (size_t a = 0; a < rows; a += width) {
        const size_t count = min(width, rows-a);
        const size_t off = (first+a)*tri + count*panel.pair_offset;
        transfer(cache->disk.fd, white.get() + a*pairs, fp64({count, pairs}), fp64({off}), true);
      }
    }
  });
  // The projected panel need not overlap the worker-local folded copies.
  projected.reset();
  projected_charge.reset();
  if (white_charge) white_charge->materialized();
  if (disk && fdatasync(cache->disk.fd)) throw Refused("Q scratch synchronization failed");
  if (cache->charge) cache->charge->materialized();
#ifdef HAVE_MKL_H
  // Amortize this one-time permutation over RHF and micro iterations.
  // Smaller AO matrices benefit more from a single DSYMM call.
  if (!disk && nindex1_ >= 512) {
    const FoldedPairs order(nindex1_);
    const int workers = min<size_t>(thread_budget::worker_threads(), width);
    Workspace charge(fp64({size_t(workers), tri}));
    unique_ptr<double[]> permuted(new double[size_t(workers)*tri]);
#ifdef _OPENMP
    #pragma omp parallel num_threads(workers)
#endif
    {
      size_t thread = 0;
#ifdef _OPENMP
      thread = omp_get_thread_num();
#endif
      double* tmp = permuted.get() + thread*tri;
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (size_t Q = 0; Q < q; ++Q) {
        double* l = cache->memory.get() + Q*tri;
        order.pack(l, tmp);
        copy_n(tmp, tri, l);
      }
    }
    charge.materialized();
    cache->folded = true;
  }
#endif
  atomic_store(&scratch_->q_cache, cache);
  event("reference", disk ? "q_cache_file" : "q_cache_memory", "allocated", {q, tri});
}

void PanelDF::release_q_cache() const noexcept {
  atomic_store(&scratch_->reference_metric, shared_ptr<const ReferenceMetric>{});
  auto cache = atomic_exchange(&scratch_->q_cache, shared_ptr<QCache>{});
  if (!cache) return;
  fprintf(stderr, "XMS_MEMORY {\"kind\":\"q_cache\",\"stage\":\"reference\",\"storage\":\"%s\","
          "\"folded\":%s,\"width\":%zu,\"focks\":%llu,\"saved_halves\":%llu,\"active_halves\":%llu,\"projections\":%llu,\"sources\":%llu,\"read_bytes\":%llu}\n",
          cache->memory ? "memory" : "file", cache->folded ? "true" : "false", cache->width,
          (unsigned long long)cache->focks.load(), (unsigned long long)cache->saved.load(),
          (unsigned long long)cache->active_halves.load(), (unsigned long long)cache->projections.load(), (unsigned long long)cache->sources.load(),
          (unsigned long long)cache->reads.load());
}

// Contract sources already expressed in the whitened auxiliary basis.
// Each result is a full symmetric AO matrix. Form a bounded group of
// packed results, then scatter once after summing over all Q tiles.
void PanelDF::contract_q_sources(const double* weights, size_t nvec, double* out) const {
  if (!nvec) return;
  auto cache = atomic_load(&scratch_->q_cache);
  if (!cache) throw Refused("no Q cache for whitened sources");
  const size_t n = nindex1_, q = naux_, tri = total_tri_pairs_;
  const FoldedPairs order(n);
  const size_t cap = max<size_t>(1, (128*mib) / fp64({tri}));
  const size_t group = min({nvec, cap, size_t(lp64)});
  const int workers = thread_budget::worker_threads();
  const size_t input = cache->memory ? 0 : cache->width*tri;
  Workspace charge(fp64({sum({input, product({group, tri})})}));
  unique_ptr<double[]> buffer(input ? new double[input] : nullptr);
  unique_ptr<double[]> packed(new double[group*tri]);
  for (size_t v = 0; v < nvec; v += group) {
    const size_t cols = min(group, nvec-v);
    const double* w = weights + v*q;
    if (cache->memory) {
      dgemm_("N", "N", tri, cols, q, 1.0, cache->memory.get(), tri, w, q, 0.0, packed.get(), tri);
    } else {
      for (size_t first = 0; first < q; first += cache->width) {
        const size_t count = min(cache->width, q-first);
        const size_t bytes = fp64({count, tri});
        transfer(cache->disk.fd, buffer.get(), bytes, fp64({first, tri}), false);
        cache->reads += bytes;
#ifdef _OPENMP
        #pragma omp parallel num_threads(workers)
#endif
        {
          thread_budget::ScopedMklLocalThreads one(1);
#ifdef _OPENMP
          #pragma omp for schedule(dynamic)
#endif
          for (size_t pi = 0; pi < panels_.size(); ++pi) {
            const Panel& p = panels_[pi];
            dgemm_("N", "N", p.pair_count, cols, count, 1.0,
                   buffer.get()+p.pair_offset*count, p.pair_count, w+first, q,
                   first ? 1.0 : 0.0, packed.get()+p.pair_offset, tri);
          }
        }
      }
    }
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(workers)
#endif
    for (size_t idx = 0; idx < n*cols; ++idx) {
      const size_t j = idx/n, s = idx%n;
      const double* src = packed.get() + j*tri;
      double* result = out + (v+j)*n*n;
      for (size_t r = 0; r <= s; ++r) {
        const size_t p = cache->folded ? order.index(r,s) : r+s*(s+1)/2;
        result[r+n*s] = result[s+n*r] = src[p];
      }
    }
  }
  cache->sources += nvec;
}

// Stream one symmetric L_Q per worker and form B_Q = L_Q C once. A saved
// half must have the original unscaled layout (Q, occupied, AO). Transpose
// only a short tile to avoid scatter writes across a multi-GiB result.
template<class Consume>
void PanelDF::visit_q_products(QCache& cache, const double* coeff, size_t k, double* half,
                               int workers, Consume consume, size_t active, double* active_half) const {
  const size_t n = nindex1_, q = naux_, tri = total_tri_pairs_, width = cache.width;
  const size_t cols = k + active;
  const size_t nk = n*cols, nn = n*n, nt = workers;
  const bool disk = !cache.memory;
  const size_t input = disk ? width*tri : 0;
  const size_t output = (half ? width : nt)*nk;
  const size_t expanded = cache.folded ? 0 : product({nt, nn});
  Workspace charge(fp64({sum({input, output, expanded})}));
  unique_ptr<double[]> buffer(input ? new double[input] : nullptr);
  unique_ptr<double[]> l(expanded ? new double[expanded] : nullptr), products(new double[output]);
#ifdef HAVE_MKL_H
  const FoldedPairs order(n);
#endif
  // Without file I/O or a transpose into a saved half there is no
  // inter-tile dependency. One OpenMP region can visit every Q row.
  const size_t step = !disk && !half ? q : width;
  for (size_t first = 0; first < q; first += step) {
    const size_t count = min(step, q-first);
    if (disk) {
      const size_t bytes = fp64({count, tri});
      transfer(cache.disk.fd, buffer.get(), bytes, fp64({first, tri}), false);
      cache.reads += bytes;
    }
#ifdef _OPENMP
    #pragma omp parallel num_threads(workers)
#endif
    {
      thread_budget::ScopedMklLocalThreads one(1);
      size_t tid = 0;
#ifdef _OPENMP
      tid = omp_get_thread_num();
#endif
      double* matrix = l ? l.get() + tid*nn : nullptr;
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (size_t a = 0; a < count; ++a) {
        const size_t index = first+a;
        double* b = products.get() + (half ? a : tid)*nk;
#ifdef HAVE_MKL_H
        if (cache.folded) {
          const double* folded = cache.memory.get() + index*tri;
          order.multiply(folded, coeff, cols, b);
          consume(tid, index, folded, b);
          continue;
        }
#endif
        for (const auto& panel : panels_) {
          const double* src = disk
              ? buffer.get() + panel.pair_offset*count + a*panel.pair_count
              : cache.memory.get() + index*tri + panel.pair_offset;
          for (size_t s = panel.col_lo; s < panel.col_hi; ++s) {
            copy_n(src, s+1, matrix + s*n);
            src += s+1;
          }
        }
#ifdef HAVE_MKL_H
        cblas_dsymm(CblasColMajor, CblasLeft, CblasUpper, n, cols, 1.0, matrix, n, coeff, n, 0.0, b, n);
#else
        for (size_t s = 0; s < n; ++s)
          for (size_t r = 0; r < s; ++r) matrix[s+n*r] = matrix[r+n*s];
        dgemm_("N", "N", n, cols, n, 1.0, matrix, n, coeff, n, 0.0, b, n);
#endif
        consume(tid, index, matrix, b);
      }
      if (half) {
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (size_t mu = 0; mu < n; ++mu) {
          for (size_t i = 0; i < k; ++i) {
            double* dst = half + first + q*(i + k*mu);
            for (size_t a = 0; a < count; ++a)
              dst[a] = products[a*nk + mu + n*i];
          }
          for (size_t i = 0; i < active; ++i) {
            double* dst = active_half + first + q*(i + active*mu);
            for (size_t a = 0; a < count; ++a)
              dst[a] = products[a*nk + mu + n*(k+i)];
          }
        }
      }
    }
  }
}

bool PanelDF::try_add_cached_fock(const double* coeff, size_t k, double scale_ex,
                                   double scale_coulomb, double* fock, double* half,
                                   const double* j_density, size_t active, double* active_half) const {
  auto cache = atomic_load(&scratch_->q_cache);
  const size_t n = nindex1_, nn = n*n;
  const size_t max_cols = min(lp64/n, lp64/naux_);
  if (!cache || !k || k > max_cols || active > max_cols-k ||
      (active && (!half || !active_half)) || (!active && active_half)) return false;
  const int workers = min<size_t>(thread_budget::worker_threads(), cache->width);
  const size_t nt = workers;
  const size_t pairs = j_density && scale_coulomb != 0.0 ? total_tri_pairs_ : 0;
  // K accumulates in the upper triangle. For folded Q matrices keep J
  // in pair order so its contraction and update are contiguous.
  const FoldedPairs order(n);
  const size_t jstride = cache->folded && scale_coulomb != 0.0 ? total_tri_pairs_ : 0;
  Workspace charge(fp64({sum({product({nt, nn}), pairs, product({nt, jstride})})}));
  vector<double> partial(nt*nn), packed(pairs), coulomb(nt*jstride);
  if (pairs && jstride) {
    for (size_t s = 0; s < n; ++s) {
      for (size_t r = 0; r < s; ++r) packed[order.index(r,s)] = j_density[r+s*n] + j_density[s+r*n];
      packed[order.index(s,s)] = j_density[s+s*n];
    }
  } else if (pairs) {
    // Match density_batch even when D is asymmetric. The diagonal occurs once.
    for (size_t s = 0; s < n; ++s) {
      double* d = packed.data() + s*(s+1)/2;
      for (size_t r = 0; r < s; ++r) d[r] = j_density[r+s*n] + j_density[s+r*n];
      d[s] = j_density[s+s*n];
    }
  }
  charge.materialized();
  visit_q_products(*cache, coeff, k, half, workers,
                   [&](size_t t, size_t, const double* l, const double* b) {
    double* y = partial.data() + t*nn;
#ifdef HAVE_MKL_H
    cblas_dsyrk(CblasColMajor, CblasUpper, CblasNoTrans, n, k, -scale_ex, b, n, 1.0, y, n);
#else
    dgemm_("N", "T", n, n, k, -scale_ex, b, n, b, n, 1.0, y, n);
#endif
    if (scale_coulomb != 0.0) {
      double rho = 0.0;
      if (pairs && jstride) {
        rho = ddot_(pairs, packed.data(), 1, l, 1);
      } else if (pairs) {
        for (size_t s = 0; s < n; ++s)
          rho += ddot_(s+1, packed.data()+s*(s+1)/2, 1, l+s*n, 1);
      } else {
        rho = 2.0 * ddot_(n*k, coeff, 1, b, 1);
      }
      rho *= scale_coulomb;
      if (jstride)
        daxpy_(jstride, rho, l, 1, coulomb.data()+t*jstride, 1);
      else
        for (size_t s = 0; s < n; ++s)
          daxpy_(s+1, rho, l + s*n, 1, y + s*n, 1);
    }
  }, active, active_half);
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(workers)
#endif
  for (size_t s = 0; s < n; ++s) {
    for (size_t r = 0; r <= s; ++r) {
      double sum = 0.0;
      for (size_t t = 0; t < nt; ++t) sum += partial[t*nn + s*n+r];
      if (jstride) {
        const size_t p = order.index(r,s);
        for (size_t t = 0; t < nt; ++t) sum += coulomb[t*jstride+p];
      }
      fock[s*n+r] += sum;
      if (s != r) fock[r*n+s] += sum;
    }
  }
  ++cache->focks;
  if (half) ++cache->saved;
  if (active_half) ++cache->active_halves;
  return true;
}

// L_Q already contains the metric. Use the unweighted pair blocks here,
// never the ML blocks prepared for the raw AO contraction.
bool PanelDF::try_add_cached_projected_k(size_t c, size_t a, const double* x, const double* cc,
                                        const double* ac, const double* ca, double* yc, double* ya,
                                        const double* packed) const {
  auto cache = atomic_load(&scratch_->q_cache);
  const size_t n = nindex1_, q = naux_, k = sum({c, a});
  if (!cache || !c || k > lp64/n || k > lp64/q || k > lp64/k) return false;
  const int workers = min<size_t>(thread_budget::worker_threads(), cache->width);
  const size_t nt = workers, nk = n*k, kk = k*k;
  const size_t scratch = packed ? 0 : kk;
  Workspace charge(fp64({nt, sum({nk, scratch})}));
  vector<double> partial(nt*nk), weights(nt*scratch);
  charge.materialized();
  visit_q_products(*cache, x, k, nullptr, workers,
                   [&](size_t t, size_t Q, const double*, const double* b) {
    if (!packed) {
      double* w = weights.data() + t*kk;
      for (size_t j = 0; j < c; ++j) {
        for (size_t i = 0; i < c; ++i) w[i + k*j] = 2.0 * cc[Q + q*(i + c*j)];
        for (size_t i = 0; i < a; ++i) w[c+i + k*j] = ac[Q + q*(i + a*j)];
      }
      for (size_t j = 0; j < a; ++j)
        for (size_t i = 0; i < c; ++i) w[i + k*(c+j)] = ca[Q + q*(i + c*j)];
    }
    const double* w = packed ? packed + Q*kk : weights.data() + t*kk;
    dgemm_("N", "N", n, k, k, -0.25, b, n, w, k, 1.0, partial.data()+t*nk, n);
  });
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) num_threads(workers)
#endif
  for (size_t i = 0; i < nk; ++i) {
    double value = 0.0;
    for (size_t t = 0; t < nt; ++t) value += partial[t*nk + i];
    if (i < n*c) yc[i] += value;
    else ya[i-n*c] += value;
  }
  ++cache->projections;
  return true;
}

void PanelDF::visit(Metric metric, const function<void(const AOView&)>& fn, bool first_only) const {
  const size_t q = naux_, n = nindex1_, span = q * n * options_.width;
  const bool apply = metric != Metric::raw;
  Workspace work(fp64({span, apply ? 2u : 1u}));
  unique_ptr<double[]> buf(new double[span]);
  unique_ptr<double[]> other(apply ? new double[span] : nullptr);
  work.materialized();

  for (size_t start = 0; start < n; start += options_.width) {
    const size_t count = min(options_.width, n - start);
    if (file_.fd >= 0) {
      // Reconstruct the rectangular column slice [start, start + count) from
      // the upper-triangular file panels using (P | r, s) = (P | s, r).
      const size_t last = start + count;
      ScratchLease tri(scratch_.get(), q * max_panel_pairs_);
      for (size_t pi = 0; pi < panels_.size(); ++pi) {
        const Panel& p = panels_[pi];
        if (p.col_hi <= start) continue;
        const size_t bytes = fp64({q, p.pair_count});
        transfer(file_.fd, tri.data, bytes, fp64({q, p.pair_offset}), false);
        reads_ += bytes;
        // 1) Upper-triangular entries (r <= s) with s in [start, last).
        const size_t s1_lo = max(start, p.col_lo);
        const size_t s1_hi = min(last, p.col_hi);
        for (size_t s = s1_lo; s < s1_hi; ++s) {
          const size_t col_off = s * (s + 1) / 2 - p.pair_offset;
          copy_n(tri.data + q * col_off, q * (s + 1), buf.get() + q * n * (s - start));
        }
        // 2) Strict lower-triangular entries (r > s) reconstructed from (P | s_req, r_tri).
        const size_t s2_lo = max(start + 1, p.col_lo);
        for (size_t s = s2_lo; s < p.col_hi; ++s) {
          const size_t col_off = s * (s + 1) / 2 - p.pair_offset;
          const size_t r_hi = min(last, s);
          for (size_t r = start; r < r_hi; ++r) {
            copy_n(tri.data + q * (col_off + r), q, buf.get() + q * (s + n * (r - start)));
          }
        }
      }
    } else {
      generate_rect(start, count, buf.get());
    }
    if (apply) {
      // Reduce over every auxiliary function. Restricting J to the diagonal
      // of the current panel would change all nonlocal metric couplings.
      dgemm_("N", "N", q, n * count, q, 1.0, data2_->data(), q, buf.get(), q, 0.0, other.get(), q);
      ++whitened_;
      if (metric == Metric::inverse) {
        dgemm_("N", "N", q, n * count, q, 1.0, data2_->data(), q, other.get(), q, 0.0, buf.get(), q);
        ++whitened_;
      }
    }
    fn({metric == Metric::inverse_half ? other.get() : buf.get(), q, n, start, count, metric});
    if (first_only) break;
  }
}

void PanelDF::coulomb_batch(const double* cd, size_t nvec, double* out) const {
  if (nvec == 0) return;
  const size_t q = naux_, n = nindex1_;
  if (q > lp64 || max_panel_pairs_ > lp64 || nvec > lp64)
    throw Refused("AO panel coulomb_batch exceeds LP64");
  const size_t max_chunk = max<size_t>(1, kBatchWorkspaceCapBytes / max<size_t>(1, fp64({max_panel_pairs_})));
  const size_t chunk_vecs = min(nvec, max_chunk);
  unique_ptr<double[]> tmp(new double[max_panel_pairs_ * chunk_vecs]);
  const int nthreads = thread_budget::worker_threads();

  visit_triangular([&](size_t, const Panel& p, const double* data) {
    const size_t pairs = p.pair_count;
    const size_t ncols = p.col_hi - p.col_lo;
    for (size_t v0 = 0; v0 < nvec; v0 += chunk_vecs) {
      const size_t nv = min(chunk_vecs, nvec - v0);
      if (nv == 1) {
        dgemv_("T", q, pairs, 1.0, data, q, cd + v0 * q, 1, 0.0, tmp.get(), 1);
      } else {
        dgemm_("T", "N", pairs, nv, q, 1.0, data, q, cd + v0 * q, q, 0.0, tmp.get(), pairs);
      }
      const size_t jobs = nv * ncols;
#ifdef _OPENMP
      #pragma omp parallel for schedule(static) num_threads(nthreads) if (nthreads > 1 && jobs >= 32)
#endif
      for (size_t job = 0; job < jobs; ++job) {
        const size_t dv = job / ncols;
        const size_t s = p.col_lo + (job % ncols);
        const size_t col_off = s * (s + 1) / 2 - p.pair_offset;
        const double* src = tmp.get() + dv * pairs + col_off;
        double* out_v = out + (v0 + dv) * n * n;
        copy_n(src, s + 1, out_v + s * n);
        for (size_t r = 0; r < s; ++r) {
          out_v[s + r * n] = src[r];
        }
      }
    }
  });
}

void PanelDF::density_batch(const double* den, size_t nvec, double* out) const {
  if (nvec == 0) return;
  const size_t q = naux_, n = nindex1_;
  if (q > lp64 || max_panel_pairs_ > lp64 || nvec > lp64)
    throw Refused("AO panel density_batch exceeds LP64");
  if (panels_.empty()) {
    fill_n(out, q * nvec, 0.0);
    return;
  }
  const size_t max_chunk = max<size_t>(1, kBatchWorkspaceCapBytes / max<size_t>(1, fp64({max_panel_pairs_})));
  const size_t chunk_vecs = min(nvec, max_chunk);
  unique_ptr<double[]> packed(new double[max_panel_pairs_ * chunk_vecs]);
  const int nthreads = thread_budget::worker_threads();

  visit_triangular([&](size_t pi, const Panel& p, const double* data) {
    const size_t pairs = p.pair_count;
    const size_t ncols = p.col_hi - p.col_lo;
    const double beta = (pi == 0) ? 0.0 : 1.0;
    for (size_t v0 = 0; v0 < nvec; v0 += chunk_vecs) {
      const size_t nv = min(chunk_vecs, nvec - v0);
      const size_t jobs = nv * ncols;
#ifdef _OPENMP
      #pragma omp parallel for schedule(static) num_threads(nthreads) if (nthreads > 1 && jobs >= 32)
#endif
      for (size_t job = 0; job < jobs; ++job) {
        const size_t dv = job / ncols;
        const size_t s = p.col_lo + (job % ncols);
        const size_t col_off = s * (s + 1) / 2 - p.pair_offset;
        const double* den_v = den + (v0 + dv) * n * n;
        const double* col_s = den_v + s * n;
        double* dst = packed.get() + dv * pairs + col_off;
        for (size_t r = 0; r < s; ++r) {
          dst[r] = col_s[r] + den_v[s + r * n];
        }
        dst[s] = col_s[s];
      }
      if (nv == 1) {
        dgemv_("N", q, pairs, 1.0, data, q, packed.get(), 1, beta, out + v0 * q, 1);
      } else {
        dgemm_("N", "N", q, nv, pairs, 1.0, data, q, packed.get(), pairs, beta, out + v0 * q, q);
      }
    }
  });
}

bool PanelDF::whiten_reference(double* data, size_t cols) const {
  const auto metric = atomic_load(&scratch_->reference_metric);
  if (!metric) return false;
  if (cols) metric->whiten(data, cols);
  return true;
}

void PanelDF::half_batch(const double* coeff, size_t ldc, size_t ncols, double* out, bool apply_j) const {
  if (ncols == 0) return;
  const size_t q = naux_, n = nindex1_;
  if (ldc < n || ncols > lp64 / q || q > lp64 || n > lp64 || ldc > lp64)
    throw Refused("invalid AO half_batch dimensions");
  const int nthreads = thread_budget::worker_threads();

  visit_triangular([&](size_t, const Panel& p, const double* data) {
    const size_t count = p.col_hi - p.col_lo;
    // Term 1 (r <= s): initializes out(:, :, s) for s in [col_lo, col_hi).
    // Earlier panels only write Term 2 into r < prev_col_hi - 1 < col_lo,
    // so beta = 0.0 here is always exact before Term 2 of this panel runs.
    if (nthreads > 1 && count >= 2) {
      const int t1 = min<int>(nthreads, static_cast<int>(count));
#ifdef _OPENMP
      #pragma omp parallel num_threads(t1)
#endif
      {
        thread_budget::ScopedMklLocalThreads mkl_one(1);
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 1)
#endif
        for (size_t s = p.col_lo; s < p.col_hi; ++s) {
          const size_t col_off = s * (s + 1) / 2 - p.pair_offset;
          const double* col_s = data + q * col_off;
          dgemm_("N", "N", q, ncols, s + 1, 1.0, col_s, q, coeff, ldc, 0.0, out + q * ncols * s, q);
        }
      }
    } else {
      for (size_t s = p.col_lo; s < p.col_hi; ++s) {
        const size_t col_off = s * (s + 1) / 2 - p.pair_offset;
        const double* col_s = data + q * col_off;
        dgemm_("N", "N", q, ncols, s + 1, 1.0, col_s, q, coeff, ldc, 0.0, out + q * ncols * s, q);
      }
    }

    // Term 2 (r < s): accumulates into out(:, :, r) for r in [0, col_hi - 1).
    // Every r < col_hi - 1 was already initialized by Term 1 above or an earlier panel.
    if (p.col_hi > 1) {
      const size_t r_end = p.col_hi - 1;
      const int t2 = (nthreads > 1 && r_end >= 2) ? min<int>(nthreads, static_cast<int>(r_end)) : 1;
#ifdef _OPENMP
      #pragma omp parallel num_threads(t2) if (t2 > 1)
#endif
      {
        thread_budget::ScopedMklLocalThreads mkl_one(t2 > 1 ? 1 : nthreads);
        vector<double> gather_a;
        if (count > 1) gather_a.resize(q * count);
#ifdef _OPENMP
        #pragma omp for schedule(dynamic, 4)
#endif
        for (size_t r = 0; r < r_end; ++r) {
          const size_t s_start = max(r + 1, p.col_lo);
          const size_t ns = p.col_hi - s_start;
          const double* a_ptr = nullptr;
          if (ns == 1) {
            const size_t col_off = s_start * (s_start + 1) / 2 - p.pair_offset;
            a_ptr = data + q * (col_off + r);
          } else {
            for (size_t j = 0; j < ns; ++j) {
              const size_t s = s_start + j;
              const size_t col_off = s * (s + 1) / 2 - p.pair_offset;
              copy_n(data + q * (col_off + r), q, gather_a.data() + q * j);
            }
            a_ptr = gather_a.data();
          }
          dgemm_("N", "N", q, ncols, ns, 1.0, a_ptr, q, coeff + s_start, ldc, 1.0, out + q * ncols * r, q);
        }
      }
    }
  });
  ++transforms_;

  if (apply_j) {
    if (whiten_reference(out, n*ncols)) {
      ++whitened_;
      return;
    }
    const double* jhalf = data2_->data();
    const int tj = (nthreads > 1 && n >= 2) ? min<int>(nthreads, static_cast<int>(n)) : 1;
#if defined(HAVE_MKL_H) && defined(_OPENMP)
    // For a large metric, share one wide DGEMM across the worker threads.
    // Each of the n AO columns contributes ncols consecutive q-vectors.
    // Reuse the aggregate per-worker scratch budget, capped at 256 columns.
    if (q >= 2048 && tj >= 8) {
      const size_t columns = n * ncols;
      const size_t cap = (size_t(256) * 1024 * tj) / (sizeof(double) * q);
      const size_t block = min(columns, max<size_t>(1, min<size_t>(256, cap)));
      vector<double> tmp(q * block);
      thread_budget::ScopedMklLocalThreads mkl_local(tj);
      for (size_t j = 0; j < columns; j += block) {
        const size_t count = min(block, columns - j);
        double* slice = out + j * q;
        dgemm_("N", "N", q, count, q, 1.0, jhalf, q, slice, q, 0.0, tmp.data(), q);
        copy_n(tmp.data(), count * q, slice);
      }
      ++whitened_;
      return;
    }
#endif
    // Small metrics benefit from independent thread-local slabs.
    const size_t k_tile = max<size_t>(1, min<size_t>(ncols, (256 * 1024) / max<size_t>(1, q * sizeof(double))));
#ifdef _OPENMP
    #pragma omp parallel num_threads(tj) if (tj > 1)
#endif
    {
      thread_budget::ScopedMklLocalThreads mkl_one(tj > 1 ? 1 : nthreads);
      vector<double> tmp(q * k_tile);
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (size_t s = 0; s < n; ++s) {
        double* dst_s = out + q * ncols * s;
        for (size_t k0 = 0; k0 < ncols; k0 += k_tile) {
          const size_t kb = min(k_tile, ncols - k0);
          double* slice = dst_s + q * k0;
          dgemm_("N", "N", q, kb, q, 1.0, jhalf, q, slice, q, 0.0, tmp.data(), q);
          copy_n(tmp.data(), q * kb, slice);
        }
      }
    }
    ++whitened_;
  }
}

shared_ptr<DFHalfDist> PanelDF::half(const MatView& input) const {
  Matrix coeff(input);
  const size_t k = coeff.mdim(), n = nindex1_, q = naux_;
  if (coeff.ndim() != n || k > lp64 / q) throw Refused("invalid AO half transform dimensions");
  auto out = make_shared<DFHalfDist>(shared_from_this(), k);
  auto blk = make_shared<DFBlock>(dist_, dist_, q, k, n, 0, 0, 0);
  half_batch(coeff.data(), n, k, blk->data(), false);
  out->add_block(blk);
  return out;
}

void PanelDF::coulomb(const double* cd, double* out) const {
  coulomb_batch(cd, 1, out);
}

void PanelDF::density(const Matrix& den, double* out) const {
  if (den.size() != nindex1_ * nindex2_) throw Refused("invalid AO density dimensions");
  density_batch(den.data(), 1, out);
}

void PanelDF::contract_batch(const double* const* others, size_t nvec, size_t m,
                             double scale, bool same_left, double* const* outs,
                             bool zero_out) const {
  if (nvec == 0) return;
  const size_t q = naux_, n = nindex1_;
  if (m > lp64 || n > lp64 || q > lp64)
    throw Refused("AO panel contract_batch exceeds LP64");
  if (zero_out) {
    for (size_t v = 0; v < nvec; ++v)
      fill_n(outs[v], n * m, 0.0);
  }
  if (m == 0) return;

  const int nthreads = thread_budget::worker_threads();

  visit_triangular([&](size_t, const Panel& p, const double* data) {
    const size_t count = p.col_hi - p.col_lo;
    if (same_left) {
      // others[v] is (q, n, m). outs[v](u, j) += scale * sum_{P, r} (P|r, u) * others[v](P, r, j).
      const int t1 = (nthreads > 1 && count >= 2) ? min<int>(nthreads, static_cast<int>(count)) : 1;
      for (size_t v = 0; v < nvec; ++v) {
        const double* src = others[v];
        double* out_v = outs[v];
#ifdef _OPENMP
        #pragma omp parallel num_threads(t1) if (t1 > 1)
#endif
        {
          thread_budget::ScopedMklLocalThreads mkl_one(t1 > 1 ? 1 : nthreads);
#ifdef _OPENMP
          #pragma omp for schedule(dynamic, 1)
#endif
          for (size_t s = p.col_lo; s < p.col_hi; ++s) {
            const size_t col_off = s * (s + 1) / 2 - p.pair_offset;
            const double* col_s = data + q * col_off;
            dgemv_("T", q * (s + 1), m, scale, src, q * n, col_s, 1, 1.0, out_v + s, n);
          }
        }
      }
      if (p.col_hi > 1) {
        const size_t r_end = p.col_hi - 1;
        const int t2 = (nthreads > 1 && r_end >= 2) ? min<int>(nthreads, static_cast<int>(r_end)) : 1;
#ifdef _OPENMP
        #pragma omp parallel num_threads(t2) if (t2 > 1)
#endif
        {
          thread_budget::ScopedMklLocalThreads mkl_one(t2 > 1 ? 1 : nthreads);
          vector<double> gather_a;
          if (count > 1) gather_a.resize(q * count);
#ifdef _OPENMP
          #pragma omp for schedule(dynamic, 4)
#endif
          for (size_t r = 0; r < r_end; ++r) {
            const size_t s_start = max(r + 1, p.col_lo);
            const size_t ns = p.col_hi - s_start;
            const double* a_ptr = nullptr;
            if (ns == 1) {
              const size_t col_off = s_start * (s_start + 1) / 2 - p.pair_offset;
              a_ptr = data + q * (col_off + r);
            } else {
              for (size_t j = 0; j < ns; ++j) {
                const size_t s = s_start + j;
                const size_t col_off = s * (s + 1) / 2 - p.pair_offset;
                copy_n(data + q * (col_off + r), q, gather_a.data() + q * j);
              }
              a_ptr = gather_a.data();
            }
            for (size_t v = 0; v < nvec; ++v) {
              dgemv_("T", q * ns, m, scale, others[v] + q * s_start, q * n,
                     a_ptr, 1, 1.0, outs[v] + r, n);
            }
          }
        }
      }
    } else {
      // others[v] is (q, m, n). outs[v](u, j) += scale * sum_{P, s} (P|u, s) * others[v](P, j, s).
      for (size_t s = p.col_lo; s < p.col_hi; ++s) {
        const size_t col_off = s * (s + 1) / 2 - p.pair_offset;
        const double* col_s = data + q * col_off;
        for (size_t v = 0; v < nvec; ++v) {
          dgemm_("T", "N", s + 1, m, q, scale, col_s, q,
                 others[v] + q * m * s, q, 1.0, outs[v], n);
        }
      }
      if (p.col_hi > 1) {
        const size_t r_end = p.col_hi - 1;
        const int t2 = (nthreads > 1 && r_end >= 2) ? min<int>(nthreads, static_cast<int>(r_end)) : 1;
        vector<vector<double>> locals(static_cast<size_t>(t2));
#ifdef _OPENMP
        #pragma omp parallel num_threads(t2) if (t2 > 1)
#endif
        {
          thread_budget::ScopedMklLocalThreads mkl_one(t2 > 1 ? 1 : nthreads);
#ifdef _OPENMP
          const int tid = (t2 > 1) ? omp_get_thread_num() : 0;
#else
          const int tid = 0;
#endif
          auto& acc = locals[static_cast<size_t>(tid)];
          acc.assign(nvec * count * m, 0.0);
          vector<double> gather_a;
          if (count > 1) gather_a.resize(q * count);
#ifdef _OPENMP
          #pragma omp for schedule(dynamic, 4)
#endif
          for (size_t r = 0; r < r_end; ++r) {
            const size_t s_start = max(r + 1, p.col_lo);
            const size_t ns = p.col_hi - s_start;
            const double* a_ptr = nullptr;
            if (ns == 1) {
              const size_t col_off = s_start * (s_start + 1) / 2 - p.pair_offset;
              a_ptr = data + q * (col_off + r);
            } else {
              for (size_t j = 0; j < ns; ++j) {
                const size_t s = s_start + j;
                const size_t col_off = s * (s + 1) / 2 - p.pair_offset;
                copy_n(data + q * (col_off + r), q, gather_a.data() + q * j);
              }
              a_ptr = gather_a.data();
            }
            for (size_t v = 0; v < nvec; ++v) {
              dgemm_("T", "N", ns, m, q, scale, a_ptr, q,
                     others[v] + q * m * r, q, 1.0,
                     acc.data() + v * count * m + (s_start - p.col_lo), count);
            }
          }
        }
        for (int tid = 0; tid < t2; ++tid) {
          const auto& acc = locals[static_cast<size_t>(tid)];
          if (acc.empty()) continue;
          for (size_t v = 0; v < nvec; ++v) {
            const double* acc_v = acc.data() + v * count * m;
            double* out_v = outs[v];
            for (size_t j = 0; j < m; ++j) {
              double* dst = out_v + p.col_lo + j * n;
              const double* a_col = acc_v + j * count;
              for (size_t idx = 0; idx < count; ++idx) {
                dst[idx] += a_col[idx];
              }
            }
          }
        }
      }
    }
  });
}

shared_ptr<Matrix> PanelDF::contract(const ParallelDF& other, double scale, bool transpose) const {
  if (other.block().size() != 1 || other.naux() != naux_)
    throw Refused("unsupported AO panel contraction");
  const size_t n = nindex1_;
  const bool same_left = (other.nindex1() == n);
  const size_t m = same_left ? other.nindex2() : other.nindex1();
  if (!same_left && other.nindex2() != n)
    throw Refused("incompatible AO panel contraction");
  const double* src = other.block(0)->data();
  auto out = make_shared<Matrix>(n, m);
  double* out_ptr = out->data();
  contract_batch(&src, 1, m, scale, same_left, &out_ptr, /*zero_out=*/true);
  return transpose ? out->transpose() : out;
}

void PanelDF::probe() const {
  for (auto metric : {Metric::raw, Metric::inverse_half, Metric::inverse}) {
    visit(metric, [&](const AOView& v) {
      const size_t size = v.q * v.n * v.count;
      double sum2 = 0;
      for (size_t start = 0; start < size; start += lp64)
        sum2 += ddot_(min(lp64, size - start), v.data + start, 1, v.data + start, 1);
      const double norm = sqrt(sum2);
      if (!isfinite(norm) || !norm) throw Refused("invalid AO sample norm");
      fprintf(stderr, "XMS_MEMORY {\"kind\":\"ao_probe\",\"metric_power\":%d,\"width\":%zu,\"norm\":%.17g}\n",
              int(metric), v.count, norm);
    }, true);
  }
}

void PanelDF::print_stats() const {
  fprintf(stderr, "XMS_MEMORY {\"kind\":\"ao_panels\",\"source\":\"%s\",\"width\":%zu,"
          "\"generated\":%llu,\"read_bytes\":%llu,\"write_bytes\":%llu,\"half_transforms\":%llu,"
          "\"metric_gemms\":%llu,\"z_direct_calls\":%llu,\"z_direct_rhs\":%llu,"
          "\"k_direct_calls\":%llu,\"dense_ao_blocks\":%zu}\n",
          file_.fd < 0 ? "computed" : "file", options_.width,
          (unsigned long long)generated_.load(), (unsigned long long)reads_.load(), (unsigned long long)writes_.load(),
          (unsigned long long)transforms_.load(), (unsigned long long)whitened_.load(),
          (unsigned long long)scratch_->z_direct_calls.load(), (unsigned long long)scratch_->z_direct_rhs.load(),
          (unsigned long long)scratch_->k_direct_calls.load(), block_.size());
}
