#include <src/df/ao_panels.h>
#include <src/util/f77.h>
#include <src/util/parallel/xms_memory_budget.h>
#include <src/util/parallel/xms_memory_plan.h>
#include <src/util/parallel/thread_budget.h>
#include <src/wfn/geometry.h>
#include <src/integral/rys/eribatch.h>
#include <src/integral/libint/libint.h>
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

} // namespace

struct PanelDF::ScratchPool {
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

void PanelDF::generate_panel(size_t panel_idx, double* dest) const {
  ensure_schwarz();
  const Panel& panel = panels_[panel_idx];
  const size_t q = naux_;
  const size_t A = aux_.size();
  const bool screen = (schwarz_thresh_ > 0.0);

  // Zero panel buffer so screened-out (ia, ir, is) triples stay exact zero.
  parallel_zero(dest, q * panel.pair_count);

  // Build active upper-triangular orbital shell pairs (ir <= is) for this panel.
  struct ShellPairTask { size_t ir, is; double q_orb; };
  vector<ShellPairTask> pairs;
  pairs.reserve((panel.shell_hi - panel.shell_lo) * panel.shell_hi);
  for (size_t is = panel.shell_lo; is < panel.shell_hi; ++is) {
    const size_t row_base = is * (is + 1) / 2;
    for (size_t ir = 0; ir <= is; ++ir) {
      const double qo = screen ? q_orb_[row_base + ir] : 1.0;
      if (screen && max_q_aux_ * qo < schwarz_thresh_) continue;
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
      const auto& left = orbital_[sp.ir];
      const auto& right = orbital_[sp.is];
      const size_t p = aux.shell->nbasis();
      const size_t nr = left.shell->nbasis();
      const size_t ns = right.shell->nbasis();
      const ShellPtr& dummy = aux.shell->spherical() ? dummy_sph_ : dummy_cart_;
      const array<ShellPtr, 4> input{{dummy, aux.shell, left.shell, right.shell}};
#ifdef LIBINT_INTERFACE
      Libint batch(input, 2.0);
#else
      ERIBatch batch(input, 2.0);
#endif
      batch.compute();
      const double* base = batch.data(0);

      if (sp.ir < sp.is) {
        // Every (r in left, s in right) satisfies r < s strictly.
        for (size_t y = 0; y < ns; ++y) {
          const size_t s = right.offset + y;
          const size_t col_base = s * (s + 1) / 2 - panel.pair_offset;
          const double* src_y = base + p * nr * y;
          for (size_t x = 0; x < nr; ++x) {
            const size_t r = left.offset + x;
            copy_n(src_y + p * x, p, dest + aux.offset + q * (col_base + r));
          }
        }
      } else {
        // Diagonal shell (sp.ir == sp.is): only store upper triangle x <= y (r <= s).
        for (size_t y = 0; y < ns; ++y) {
          const size_t s = right.offset + y;
          const size_t col_base = s * (s + 1) / 2 - panel.pair_offset;
          const double* src_y = base + p * nr * y;
          for (size_t x = 0; x <= y; ++x) {
            const size_t r = left.offset + x;
            copy_n(src_y + p * x, p, dest + aux.offset + q * (col_base + r));
          }
        }
      }
    });
  }
  errors.rethrow_if_any();
  ++generated_;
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
    // Apply J^{-1/2} in-place using tiny L2-resident thread-local slabs (no full copy).
    const size_t k_tile = max<size_t>(1, min<size_t>(ncols, (256 * 1024) / max<size_t>(1, q * sizeof(double))));
    const double* jhalf = data2_->data();
    const int tj = (nthreads > 1 && n >= 2) ? min<int>(nthreads, static_cast<int>(n)) : 1;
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
          "\"metric_gemms\":%llu,\"dense_ao_blocks\":%zu}\n",
          file_.fd < 0 ? "computed" : "file", options_.width,
          (unsigned long long)generated_.load(), (unsigned long long)reads_.load(), (unsigned long long)writes_.load(),
          (unsigned long long)transforms_.load(), (unsigned long long)whitened_.load(), block_.size());
}
