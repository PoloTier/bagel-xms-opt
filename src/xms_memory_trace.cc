// Opt-in cold XMS job preflight. Keep kernel diagnostics out of the numerical
// output stream (which may be redirected to an exported gradient by Muffle).
#include <src/util/parallel/xms_memory_trace.h>
#include <src/util/parallel/xms_memory_budget.h>
#include <src/util/parallel/xms_memory_plan.h>
#include <src/util/parallel/rma_scratch_pool.h>
#include <src/smith/smith_opt_config.h>
#include <src/smith/gradient_options.h>
#include <src/casopt/config.h>
#include <src/wfn/geometry.h>
#include <src/df/df.h>
#include <src/df/ao_panels.h>
#include <src/grad/gradeval_options.h>
#include <src/grad/z_memory.h>
#include <atomic>
#include <fstream>
#include <set>

namespace bagel {
namespace xms_memory {
namespace {

using Tree = std::shared_ptr<const PTree>;
using namespace sizing;

struct Sample {
  Budget budget;
  Capacity hwm, anon, file, cg_usage, cg_peak, cg_dirty, read_bytes, write_bytes;
};

// Pair each ancestor's limit with that ancestor's usage, including siblings,
// mapped pages and tmpfs. A zero reading is a real limit, never a fallback.
void sample_cgroup(Sample& s) {
  using namespace thread_budget::detail;
  std::ifstream groups("/proc/self/cgroup");
  std::string line;
  while (std::getline(groups, line)) {
    const auto first = line.find(':');
    if (first == std::string::npos) continue;
    const auto last = line.find(':', first + 1);
    if (last == std::string::npos) continue;
    const auto controllers = line.substr(first + 1, last - first - 1);
    const bool v2 = controllers.empty();
    if (!v2 && ("," + controllers + ",").find(",memory,") == std::string::npos) continue;
    auto rel = line.substr(last + 1);
    const std::string root = v2 ? "/sys/fs/cgroup" : "/sys/fs/cgroup/memory";
    while (!rel.empty() && rel.front() == '/') {
      const auto dir = root + (rel == "/" ? "" : rel) + "/";
      size_t limit = 0, used = 0, peak = 0, dirty = 0, wb = 0, cg_anon = 0;
      if (read_u64_file(dir + (v2 ? "memory.max" : "memory.limit_in_bytes"), limit) &&
          (v2 || limit < (1ull << 60))) {
        const bool measured = read_u64_file(dir + (v2 ? "memory.current" : "memory.usage_in_bytes"), used);
        const std::string stat_path = dir + "memory.stat";
        const bool has_dirty = read_key_bytes_file(stat_path, v2 ? "file_dirty" : "total_dirty", dirty);
        read_key_bytes_file(stat_path, v2 ? "file_writeback" : "total_writeback", wb);
        size_t active_file = 0, inactive_file = 0, file_cache = 0;
        const bool has_act = read_key_bytes_file(stat_path, v2 ? "active_file" : "total_active_file", active_file);
        const bool has_inact = read_key_bytes_file(stat_path, v2 ? "inactive_file" : "total_inactive_file", inactive_file);
        bool has_file = has_act || has_inact;
        if (has_file) {
          file_cache = (has_act ? active_file : 0) + (has_inact ? inactive_file : 0);
        } else if (v2 && read_key_bytes_file(stat_path, "file", file_cache)) {
          size_t shmem = 0;
          if (read_key_bytes_file(stat_path, "shmem", shmem))
            file_cache = (file_cache > shmem) ? (file_cache - shmem) : 0;
          has_file = true;
        }
        const bool has_anon = read_key_bytes_file(stat_path, v2 ? "anon" : "total_rss", cg_anon);
        size_t eff_used = used;
        if (measured && has_file) {
          // Match Linux MemAvailable semantics: clean file-backed page cache is
          // reclaimable by the kernel on demand (read-only accounting, zero eviction).
          const size_t pinned_file = dirty + wb;
          const size_t clean_file = (file_cache > pinned_file) ? (file_cache - pinned_file) : 0;
          eff_used = (used > clean_file) ? (used - clean_file) : 0;
          if (has_anon) eff_used = std::max(eff_used, cg_anon);
          if (s.budget.resident.known) eff_used = std::max(eff_used, s.budget.resident.bytes);
        }
        const uint64_t avail = measured ? remaining(limit, eff_used) : 0;
        if (!s.budget.job_remaining.known || avail < s.budget.job_remaining.bytes) {
          s.budget.job_remaining.intersect(avail);
          s.cg_usage = {measured, used};
          s.cg_peak = {read_u64_file(dir + (v2 ? "memory.peak" : "memory.max_usage_in_bytes"), peak), peak};
          s.cg_dirty = {has_dirty, dirty};
        }
      }
      if (rel == "/") break;
      rel.resize(std::max<size_t>(1, rel.rfind('/')));
    }
  }
}

Sample sample(Capacity limit, Count reserve) {
  Sample s;
  s.budget.user_limit = limit;
  s.budget.reserve = reserve;
#ifdef __linux__
  auto field = [](const char* file, const char* key) {
    size_t n = 0;
    const bool ok = thread_budget::detail::read_kb_field(file, key, n);
    return Capacity{ok, n};
  };
  s.budget.resident = field("/proc/self/status", "VmRSS:");
  s.hwm = field("/proc/self/status", "VmHWM:");
  s.anon = field("/proc/self/status", "RssAnon:");
  s.file = field("/proc/self/status", "RssFile:");
  s.budget.host_remaining = field("/proc/meminfo", "MemAvailable:");
  if (!s.budget.host_remaining.known)
    s.budget.host_remaining = field("/proc/meminfo", "MemFree:");
  size_t bytes = 0;
  if (thread_budget::detail::read_key_bytes_file("/proc/self/io", "read_bytes:", bytes))
    s.read_bytes.intersect(bytes);
  if (thread_budget::detail::read_key_bytes_file("/proc/self/io", "write_bytes:", bytes))
    s.write_bytes.intersect(bytes);
  sample_cgroup(s);
#endif
  return s;
}

std::string decimal(Capacity c) { return c.known ? std::to_string(c.bytes) : "null"; }

struct Trace {
  Tree method;
  Dimensions dims;
  PanelOptions panels;
  std::string q_cache = "off", q_directory;
  std::weak_ptr<const PanelDF> reference_panels;
  void finish_reference() noexcept {
    if (auto df = reference_panels.lock()) df->release_q_cache();
    reference_panels.reset();
  }
  PanelMode z_mode = PanelMode::automatic;
  PanelMode k_mode = PanelMode::automatic;
  const Geometry* owner = nullptr;
  std::string storage = "resident";
  std::vector<std::pair<int,int>> requests;
  std::string scratch = "/dev/shm";
  Capacity user, reserve;
  Count allowance = 0, ranks = 1, peak_rss = 0, largest = 0, evaluations = 0, groups = 0;
  std::string peak_stage, largest_object;
  bool dry = false, finished = false;
  std::string aibj_stream_mode = "auto";
  bool aibj_schur_ok = false;
  std::unique_ptr<Reservations> pool;
  std::weak_ptr<const void> ao;
  std::mutex mutex;
  bool preflighted = false;
  const double start = thread_budget::monotonic_now_sec();

  void record(const char* kind, const char* stage, const std::string& data) {
    std::lock_guard<std::mutex> guard(mutex);
    const auto s = sample(user, reserve.bytes);
    if (s.budget.resident.bytes > peak_rss) {
      peak_rss = s.budget.resident.bytes;
      peak_stage = stage;
    }
    const auto stats = pool ? pool->stats() : Reservations::Stats{};
    std::ostringstream os;
    os.imbue(std::locale::classic());
    os << "{\"kind\":\"" << kind << "\",\"stage\":\"" << stage << "\",\"rank\":" << mpi__->rank()
       << ",\"seconds\":" << thread_budget::monotonic_now_sec() - start
       << ",\"rss\":" << decimal(s.budget.resident) << ",\"rss_hwm\":" << decimal(s.hwm)
       << ",\"anon\":" << decimal(s.anon) << ",\"file\":" << decimal(s.file)
       << ",\"cgroup_current\":" << decimal(s.cg_usage) << ",\"cgroup_peak\":" << decimal(s.cg_peak)
       << ",\"cgroup_dirty\":" << decimal(s.cg_dirty)
       << ",\"read_bytes\":" << decimal(s.read_bytes) << ",\"write_bytes\":" << decimal(s.write_bytes)
       << ",\"reserved\":" << stats.live << ",\"pending\":" << stats.pending << ",\"reservation_peak\":" << stats.peak
       << ",\"rma_live\":" << rma_scratch::live_bytes() << ",\"rma_mapped\":" << rma_scratch::mapped_bytes()
       << ",\"rma_file_mapped\":" << rma_scratch::file_mapped_bytes() << ',' << data << '}';
    std::fprintf(stderr, "XMS_MEMORY %s\n", os.str().c_str());
  }

  Plan report(const char* stage, const Dimensions& d, bool projected = false) {
    auto p = plan(d, allowance, projected);
    record("plan", stage, "\"plan\":" + to_json(p));
    if (!p.feasible && !dry && (!panels.probe || !p.stages.front().feasible))
      throw Refused(p.reason + " (no executable schedule for the requested storage)");
    return p;
  }
};

std::atomic<Trace*> current{nullptr};

Count mib_option(const Tree& config, const std::string& key) {
  const auto text = config->get<std::string>(key);
  if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos)
    throw Refused(key + " must be an unsigned integer in MiB");
  return product({std::stoull(text), mib});
}

void configure(Trace& t, Tree config, Tree blocks) {
  std::set<std::string> seen;
  if (!config->data().empty()) throw Refused("xms_memory must be an object");
  for (const auto& item : *config) {
    const auto key = item->key();
    if (!seen.insert(key).second) throw Refused("duplicate xms_memory." + key);
    if (key == "memory_mib") t.user.intersect(mib_option(config, key));
    else if (key == "reserve_mib") t.reserve.intersect(mib_option(config, key));
    else if (key == "dry_run") t.dry = config->get<bool>(key);
    else if (key == "ao_storage") t.storage = config->get<std::string>(key);
    else if (key == "q_cache") t.q_cache = config->get<std::string>(key);
    else if (key == "ao_probe") t.panels.probe = config->get<bool>(key);
    else if (key == "ao_tile") {
      const int width = config->get<int>(key);
      if (width < 1) throw Refused("ao_tile must be positive");
      t.panels.width = width;
    } else if (key == "scratch_dir") t.panels.directory = config->get<std::string>(key);
    else if (key == "scratch_mib") t.panels.file_limit = mib_option(config,key);
    else if (key == "direct_df") t.dims.direct = config->get<bool>(key);
    else if (key == "factor_cache_mib") t.dims.factor_cache = mib_option(config,key);
    else throw Refused("unknown xms_memory." + key);
  }
  if (t.storage != "computed" && t.storage != "file" && t.storage != "resident")
    throw Refused("ao_storage must be resident, computed or file");
  if (t.q_cache != "off" && t.q_cache != "memory" && t.q_cache != "file")
    throw Refused("q_cache must be off, memory or file");
  if (t.q_cache != "off" && (t.storage == "resident" || t.panels.probe))
    throw Refused("q_cache requires computed or file AO storage without ao_probe");
  const bool uses_disk = t.storage == "file" || t.q_cache == "file";
  if (uses_disk && (t.panels.directory.empty() || !t.panels.file_limit))
    throw Refused("file storage needs scratch_dir and positive scratch_mib");
  if (!uses_disk && (!t.panels.directory.empty() || t.panels.file_limit))
    throw Refused("scratch_dir and scratch_mib require ao_storage=file or q_cache=file");
  if (t.q_cache == "file") t.q_directory = t.panels.directory;
  // PanelDF uses a non-empty directory to request the raw AO file.
  if (t.storage != "file") t.panels.directory.clear();
  if (t.storage == "resident" && t.panels.width && !t.panels.probe)
    throw Refused("ao_tile requires a panel AO source or a sample comparison");
  if (t.panels.probe && (t.dry || t.storage == "file"))
    throw Refused("ao_probe requires resident or computed AO storage and dry_run=false");
  if ((t.storage != "resident" || t.panels.probe || t.dims.direct) && mpi__->size()!=1)
    throw Refused("AO panels and direct_df require one MPI rank");
  if (t.dims.direct && !seen.count("factor_cache_mib")) t.dims.factor_cache = 256*mib;
  if (!t.dims.direct && seen.count("factor_cache_mib"))
    throw Refused("factor_cache_mib requires direct_df");

  // A full plan is possible before constructing Geometry only if the request
  // can be identified unambiguously. Never guess dimensions for restarts.
  Tree request, casscf;
  bool molecule = false;
  for (const auto& block : *blocks) {
    const auto name = to_lower(block->get<std::string>("title", ""));
    if (!molecule && name == "molecule") molecule = true;
    else if (molecule && !request && !casscf && name == "hf") continue;
    else if (molecule && !request && !casscf && name == "casscf") casscf = block;
    else if (molecule && !request && (casscf ? name == "smith" :
             (name == "forces" || name == "force" || name == "nacme")))
      request = block;
    else throw Refused("expected molecule, optional HF and one cold CASPT2 energy or force block");
  }
  if (!request) throw Refused("missing cold CASPT2 method");
  const auto title = to_lower(request->get<std::string>("title"));
  if (casscf) {
    // Normalize the energy driver for sizing only. Keep both input blocks
    // untouched for the actual calculation.
    auto method = std::make_shared<PTree>(*casscf);
    method->put("title", "caspt2");
    method->add_child("smith", std::make_shared<PTree>(*request));
    t.method = method;
  } else {
    auto methods = request->get_child("method");
    if (methods->size() != 1 || request->get<bool>("numerical", false))
      throw Refused("expected a single analytic CASPT2 method");
    t.method = *methods->begin();
    auto append = [&](Tree job) {
      const int i = job->get<int>("target", 0);
      const auto kind = to_lower(job->get<std::string>("title", "force"));
      if (kind != "force" && kind != "nacme") throw Refused("unsupported gradient request");
      t.requests.emplace_back(i, kind == "force" ? i : job->get<int>("target2", 1));
    };
    if (title == "forces") {
      auto jobs = request->get_child("grads");
      for (const auto& job : *jobs) append(job);
    } else append(request);
    if (t.requests.empty()) throw Refused("missing force/NACME targets");
  }
  const auto& m = t.method;
  if (to_lower(m->get<std::string>("title")) != "caspt2" || m->get<int>("nspin", 0) ||
      to_lower(m->get<std::string>("smith.method", "")) != "caspt2" ||
      !m->get<std::string>("smith.external_rdm", "").empty() ||
      !m->get<bool>("smith.ms", true) || !m->get<bool>("smith.xms", true) || !m->get<bool>("smith.sssr", true))
    throw Refused("expected singlet SS-SR XMS-CASPT2");
  for (const auto* key : {"smith_opt.memory_residency_mb", "smith.smith_opt.memory_residency_mb"}) {
    if (m->get_child_optional(key)) {
      const Count bytes = mib_option(m, key);
      if (bytes) t.user.intersect(bytes);
    }
  }
  const auto cfg = smith_opt::parse_config(m->get_child_optional("smith.smith_opt") ? m->get_child("smith") : m);
  t.scratch = cfg.rma_scratch_dir;
  {
    const auto opt_parent = m->get_child_optional("smith.smith_opt") ? m->get_child("smith") : m;
    if (auto opt_node = opt_parent->get_child_optional("smith_opt"))
      t.aibj_stream_mode = to_lower(opt_node->get<std::string>("aibj_stream", "auto"));
    else
      t.aibj_stream_mode = "auto";
    if (t.aibj_stream_mode != "auto" && t.aibj_stream_mode != "on" && t.aibj_stream_mode != "off")
      throw Refused("smith_opt.aibj_stream must be auto, on or off");
    t.aibj_schur_ok = cfg.enabled && (mpi__->size() == 1) && (cfg.aibj_schur != "off") &&
                      (cfg.orth_residual != "off") && cfg.fused_linear_rm && cfg.subspace_batch &&
                      m->get<bool>("smith.shift_imag", false) && (m->get<double>("smith.shift", 0.0) != 0.0);
  }
  auto& d = t.dims;
  const int states = m->get<int>("nstate", 1);
  const int subspace = m->get<int>("smith.davidson_subspace", 10);
  if (states <= 0 || subspace <= 0) throw Refused("expected positive state count and Davidson depth");
  d.states = states;
  d.targets = t.requests.size();
  const smith_opt::GradientOptions lambda(m);
  d.lambda_rhs = lambda.lambda_rhs_tile;
  if (lambda.canonical) {
    if (d.direct || cfg.orth_residual == "off" || mpi__->size()!=1)
      throw Refused("canonical lambda requires local resident integral windows and the orthogonal solver");
    d.canonical_tile = lambda.canonical_target_tile;
  }
  const GradOptions grad(m->get_child_optional("grad_opt"));
  d.stream_grad = grad.effective_density_storage == "streamed";
  if (grad.response_group != SIZE_MAX) d.response_group = grad.response_group;
  const z_memory::ScopedLimits limits(m->get_child_optional("casscf_opt"));
  auto panel_mode = [&](const std::string& key) {
    const auto mode = to_lower(m->get<std::string>(key, "auto"));
    if (mode == "direct") return PanelMode::direct;
    if (mode == "half") return PanelMode::half;
    if (mode == "auto") return PanelMode::automatic;
    throw Refused(key + " must be auto, direct or half");
  };
  t.z_mode = panel_mode("casscf_opt.z_panel_mode");
  t.k_mode = panel_mode("casscf_opt.k_panel_mode");
  d.z_columns = z_memory::current_limits().columns;
  d.z_targets = z_memory::current_limits().targets;
  d.davidson_subspace = subspace;
  if (m->get_child_optional("smith.cimaxchunk")) {
    const auto value = m->get<std::string>("smith.cimaxchunk");
    if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
      throw Refused("smith.cimaxchunk must be a positive integer in doubles");
    d.cimaxchunk = std::stoull(value);
    if (!d.cimaxchunk || d.cimaxchunk > sizing::lp64)
      throw Refused("smith.cimaxchunk must be in [1,2147483647] doubles");
  }
  d.factored_ci = cfg.batch_queues && mpi__->size() == 1;
  d.rdm_batch = cfg.rdm_bra_batch && cfg.sssr_offdiag_rdm4 == "f" && states > 1;
  d.check_rdm4f = cfg.sssr_offdiag_rdm4f == "check";
  const auto cas = casopt::parse_config(m);
  d.df_pair_tile = std::max(256, cas.df_pair_tile);
  if (!cas.enabled || cas.df_store != "packed_whitened" || mpi__->size() > 1)
    d.packed_limit = 0;
  else if (cas.memory_mib_set)
    d.packed_limit = product({Count(cas.memory_mib), mib}) / 2;
  const auto ci = m->get<std::string>("ci_basis", "default");
  if (ci != "default" && ci != "csf") throw Refused("ci_basis must be default or csf");
  d.native_csf = ci == "csf";
  if (d.native_csf && (mpi__->size() != 1 || (d.targets && states < 2) ||
      m->get<std::string>("csf_table", "").empty()))
    throw Refused("native CSF requires one rank, a csf_table path and multiple states for gradients");
  if (d.targets && m->get<int>("smith.nfrozenvirt", 0))
    throw Refused("analytic gradients require nfrozenvirt=0");
  // Match caspt2_direct_rdm4 for the cold real SS-SR case.
  const bool shifted = m->get<double>("smith.shift", 0) != 0;
  const bool direct = cfg.enabled && cfg.direct_rdm4 && cfg.sssr_offdiag_rdm4 == "f" &&
      (states > 1 || shifted) && (!shifted || !m->get<bool>("smith.shift_imag", false) ||
      (cfg.dshift_mode == "gen" && !cfg.dshift_full_feed));
  if (d.targets && !direct) d.explicit_rdm4 = cfg.sssr_offdiag_rdm4 == "f" ? 1 : d.states;
  d.full_rdm4f = !cfg.rdm_bra_batch || cfg.sssr_offdiag_rdm4f != "diag_only" ||
                 cfg.sssr_offdiag_rdm4 != "f" || states == 1;
}

// At cold start all ranks participate. Use the minimum across nodes too so
// that either every rank proceeds or every rank rejects the same job.
Count shared_allowance(Budget b, Count& ranks) {
#ifdef HAVE_MPI_H
  if (mpi__->size() > 1) {
    MPI_Comm node;
    MPI_Comm_split_type(mpi__->mpi_comm(), MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
    int size = 1;
    MPI_Comm_size(node, &size);
    ranks = b.local_ranks = size;
    unsigned long long rss = b.resident.bytes;
    MPI_Allreduce(MPI_IN_PLACE, &rss, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, node);
    b.resident.bytes = rss;
    MPI_Comm_free(&node);
    const Capacity cap = b.per_rank();
    int known = cap.known;
    MPI_Allreduce(MPI_IN_PLACE, &known, 1, MPI_INT, MPI_MIN, mpi__->mpi_comm());
    if (!known) throw Refused("unable to determine the available memory on every rank");
    unsigned long long bytes = cap.bytes;
    MPI_Allreduce(MPI_IN_PLACE, &bytes, 1, MPI_UNSIGNED_LONG_LONG, MPI_MIN, mpi__->mpi_comm());
    return bytes;
  }
#endif
  const Capacity cap = b.per_rank();
  if (!cap.known) throw Refused("unable to determine available memory");
  return cap.bytes;
}

} // namespace

Session::Session(Tree config, Tree blocks) {
  if (!config) return;
  std::unique_ptr<Trace> t(new Trace);
  try {
    configure(*t, config, blocks);
  } catch (const std::exception& e) {
    throw Refused(e.what());
  }
  Trace* previous = nullptr;
  if (!current.compare_exchange_strong(previous, t.get()))
    throw Refused("an XMS job is already being traced");
  t.release();
  active_ = true;
}

Session::~Session() {
  if (!active_) return;
  std::unique_ptr<Trace> t(current.exchange(nullptr));
  t->finish_reference();
  if (!t->finished) {
    try { t->record("summary", "aborted", "\"complete\":false"); } catch (...) {}
  }
}

void Session::finish() {
  if (!active_) return;
  auto& t = *current.load();
  if (!t.preflighted) throw Refused("no real DF preflight was performed");
  t.finish_reference();
  if (t.pool && t.ao.expired()) {
    t.pool->release(&t);
    event("ao", t.dims.ao_width ? "metric" : "ao_df", "released");
  }
  std::ostringstream data;
  data << "\"complete\":true,\"dry_run\":" << std::boolalpha << t.dry
       << ",\"ao_probe\":" << t.panels.probe
       << ",\"sampled_peak_rss\":" << t.peak_rss << ",\"sampled_peak_stage\":\"" << t.peak_stage
       << "\",\"largest_object\":\"" << t.largest_object << "\",\"largest_bytes\":" << t.largest
       << ",\"derivative_counter_active\":" << (t.groups > 0)
       << ",\"derivative_groups\":" << t.groups << ",\"evaluations\":" << t.evaluations;
  t.record("summary", "end", data.str());
  t.finished = true;
}

bool enabled() noexcept { return current.load() != nullptr; }

const PanelOptions* panel_options(const Geometry& g) {
  const auto* t = current.load();
  return t && t->owner == &g && t->dims.ao_width ? &t->panels : nullptr;
}

bool direct_integrals() {
  const auto* t = current.load();
  return t && t->dims.direct;
}

PanelMode z_panel_mode() noexcept {
  const auto* t = current.load();
  return t ? t->z_mode : PanelMode::automatic;
}

PanelMode k_panel_mode() noexcept {
  const auto* t = current.load();
  return t ? t->k_mode : PanelMode::automatic;
}

size_t factor_cache_bytes() {
  const auto* t = current.load();
  return t ? t->dims.factor_cache : 0;
}

void before_ao(const Geometry& g) {
  auto& t = *current.load();
  if (t.preflighted) throw Refused("multiple geometry constructions in one cold job");
  t.preflighted = true;
  t.owner = &g;
  const auto& m = t.method;
  auto& d = t.dims;
  d.n = g.nbasis();
  d.q = g.naux();
  for (const auto& atom : g.atoms()) d.ao_shells += atom->shells().size();
  for (const auto& atom : g.aux_atoms()) if (!atom->dummy()) d.aux_shells += atom->shells().size();
  const int core = g.num_count_ncore_only() / 2;
  const int closed = m->get<int>("nclosed", -1), a = m->get<int>("nact", 0);
  const int nv = m->get<int>("smith.nfrozenvirt", 0);
  const int frozen = m->get<int>("smith.ncore", m->get<bool>("smith.frozen", true) ? core : 0);
  const int states = d.states;
  if (closed < -1 || a < 1 || frozen < 0 || nv < 0 || Count(nv) >= d.n)
    throw Refused("invalid orbital or state counts");
  d.closed = closed < 0 ? core : closed;
  d.a = a;
  d.m = d.n - nv;
  d.frozen = frozen;
  {
    const Count c_corr = (d.closed > d.frozen) ? (d.closed - d.frozen) : 0;
    const Count o_tot = d.closed + d.a;
    const Count v_corr = (d.m > o_tot) ? (d.m - o_tot) : 0;
    const Count aibj_bytes = fp64({c_corr, v_corr, c_corr, v_corr});
    if (!d.direct && t.aibj_schur_ok && aibj_bytes > 0) {
      d.aibj_stream = (t.aibj_stream_mode == "on") ||
                      (t.aibj_stream_mode == "auto" && aibj_bytes > 512 * mib);
    } else {
      d.aibj_stream = false;
    }
  }
  const long long e = static_cast<long long>(g.nele()) - m->get<int>("charge", 0) - 2LL * static_cast<long long>(d.closed);
  if (e <= 0) throw Refused("expected positive active electron count");
  d.e = e;
  d.threads = thread_budget::total_threads();
  const auto s = sample(t.user, 0);
  if (!t.reserve.known) t.reserve.intersect(std::max<Count>(64*mib, s.hwm.bytes));
  auto budget = s.budget;
  budget.reserve = t.reserve.bytes;
  t.allowance = shared_allowance(budget, t.ranks);
  if (t.storage != "resident") {
    const Count row = fp64({d.n,d.q});
    if (!row || d.n < 2) throw Refused("invalid dimensions for AO panels");
    const Count cap = t.panels.width ? t.panels.width : 16;
    const Count safe = remaining(t.allowance,fp64({5,d.q,d.q})) / row / 2;
    t.panels.width = d.ao_width = std::min({cap,d.n-1,safe ? safe : 1});
    d.packed_limit = 0;
  }
  if (t.q_cache != "off") {
    const Count pairs = triangular(d.n);
    const Count bytes = fp64({pairs, d.q});
    const Count files = (t.storage == "file") + (t.q_cache == "file");
    const Count disk = product({files, bytes});
    const Count live = t.q_cache == "memory" ? bytes : 0;
    if (pairs > lp64) throw Refused("Q cache packed dimension exceeds LP64");
    if (disk > t.panels.file_limit)
      throw Refused("combined AO and Q scratch needs " + std::to_string(disk) + " bytes");
    // This store is absent in SMITH. Keep its checks separate from the
    // persistent AO objects shared by the MO and PT2 plans.
    const bool file = t.q_cache == "file";
    const Count width = PanelDF::q_tile_width(d.q, pairs, file);
    const Count nt = std::min<Count>(thread_budget::worker_threads(), width);
    Count cols = d.ao_width;
    for (const auto& atom : g.atoms())
      for (const auto& sh : atom->shells()) cols = std::max<Count>(cols, sh->nbasis());
    const Count panel_pairs = std::min(pairs, product({cols, d.n}));
    const Count slab = file ? std::min(fp64({panel_pairs, d.q}),
        std::max<Count>(64*mib, fp64({panel_pairs, width}))) : 0;
    const Count build = sum({fp64({2, panel_pairs, d.q}), slab});
    // Size the core Fock including its saved half and worker scratch.
    // Further reference objects are checked against live headroom at allocation.
    const Count half = fp64({d.q, d.closed, d.n});
    const Count active_half = d.closed ? fp64({d.q, d.a, d.n}) : 0;
    const Count fock = sum({half, active_half, fp64({2, nt, d.n, d.n}), fp64({width, d.n, sum({d.closed, d.a})}),
                            file ? fp64({width, pairs}) : 0});
    // The atomic guess may retain up to n density eigenvectors. In this
    // branch the K products are private to workers and J uses packed D.
    const Count guess = sum({fp64({3, nt, d.n, d.n}), fp64({pairs}),
                             file ? fp64({width, pairs}) : 0});
    const Count rotate = sum({half, active_half, active_half});
    const auto cas = casopt::parse_config(m);
    const Count occ = sum({d.closed, d.a});
    const bool joint = cas.enabled && cas.hessian == "df_projected" &&
        t.k_mode == PanelMode::automatic && m->get<std::string>("algorithm", "") != "noopt" &&
        d.a <= d.closed && occ <= lp64/d.q && occ <= lp64/d.n;
    // Packed K2 weights and the reusable J/K1 scratch coexist with the
    // stored halves and LA. Include per-worker K2 products as well.
    const Count joint_bytes = joint ? fp64({2, d.q, occ, occ}) : 0;
    const Count micro = joint ? sum({rotate, joint_bytes, fp64({2, nt, d.n, occ}),
        fp64({nt, d.n, d.n}), file ? fp64({width, pairs}) : 0}) : 0;
    const Count estimate = sum({live, fp64({d.q,d.q}), fp64({d.q, sum({d.q,1})}),
                                std::max({build, fock, guess, rotate, micro})});
    t.record("q_cache_plan", "reference", "\"storage\":\"" + t.q_cache +
             "\",\"tensor_bytes\":" + std::to_string(bytes) +
             ",\"width\":" + std::to_string(width) +
             ",\"joint_pair_bytes\":" + std::to_string(joint_bytes) +
             ",\"scratch_bytes\":" + std::to_string(disk) +
             ",\"core_half_bytes\":" + std::to_string(half) +
             ",\"active_half_bytes\":" + std::to_string(active_half) +
             ",\"estimate_bytes\":" + std::to_string(estimate) +
             ",\"fits_allowance\":" + (estimate <= t.allowance ? "true" : "false"));
    if (estimate > t.allowance && !t.dry)
      throw Refused("reference Q cache and workspace exceed available memory");
  }
  const auto scratch = thread_budget::query_memory_snapshot(t.scratch);
  std::ostringstream data;
  data << "\"user_limit\":" << decimal(t.user) << ",\"node_reserve\":" << t.reserve.bytes
       << ",\"local_ranks\":" << t.ranks << ",\"per_rank_allowance\":" << t.allowance
       << ",\"host_remaining\":" << decimal(budget.host_remaining)
       << ",\"job_remaining\":" << decimal(budget.job_remaining)
       << ",\"scratch_available\":" << (scratch.scratch_total_bytes ? std::to_string(scratch.scratch_avail_bytes) : "null")
       << ",\"tmpfs\":" << std::boolalpha << thread_budget::is_tmpfs_path(t.scratch)
       << ",\"requests\":[";
  for (size_t k = 0; k < t.requests.size(); ++k) {
    const auto& ij = t.requests[k];
    if (ij.first < 0 || ij.second < 0 || ij.first >= states || ij.second >= states)
      throw Refused("gradient target out of range");
    if (k) data << ',';
    data << '[' << ij.first << ',' << ij.second << ']';
  }
  data << ']';
  t.record("budget", "before_ao", data.str());
  try {
    const auto p = t.report("before_ao", d);
    if (t.dry) {
      t.report("projected", d, true);
      throw DryRunComplete{};
    }
    // Do not introduce asymmetric mid-collective failures on MPI ranks.
    // The first managed per-object path covers single-rank resident jobs.
    if (mpi__->size() == 1) {
      t.pool.reset(new Reservations(t.allowance));
      t.pool->acquire(&t, sum({d.ao_width ? 0 : p.sizes.at("ao_df"), p.sizes.at("qq")}));
    }
  } catch (const std::exception& ex) {
    throw Refused(ex.what());
  }
}

void after_ao(const Geometry& g) {
  auto& t = *current.load();
  t.ao = g.df();
  if (t.pool) t.pool->materialized(&t);
  for (const auto& block : g.df()->block())
    event("ao", "ao_df", "allocated", {block->asize(), block->b1size(), block->b2size()});
  event("ao", "metric", "allocated", {g.naux(), g.naux()});
  if (t.panels.probe) {
    const auto* panels = dynamic_cast<const PanelDF*>(g.df().get());
    if (panels) {
      panels->probe();
      panels->print_stats();
    } else {
      // The dense reference is an explicit small-job request. It passes
      // the normal AO construction preflight and is never a fallback.
      const auto df = g.df();
      const Count n = g.nbasis(), q = g.naux();
      const Count width = std::min<Count>(n,t.panels.width ? t.panels.width : 16);
      const Count pairs = product({n,width}), elements = product({q,pairs});
      if (pairs > lp64 || q > lp64 || df->block().size()!=1)
        throw Refused("resident AO sample exceeds one local LP64 panel");
      Workspace charge(fp64({elements,2}));
      std::vector<double> first(elements), second(elements);
      charge.materialized();
      const double* values = df->block(0)->data();
      for (int power=0; power<=2; ++power) {
        if (power) {
          double* out = power==1 ? first.data() : second.data();
          dgemm_("N","N",q,pairs,q,1.0,df->data2()->data(),q,values,q,0.0,out,q);
          values = out;
        }
        double norm2 = 0;
        for (Count pos=0; pos<elements; pos+=lp64)
          norm2 += ddot_(std::min(lp64,elements-pos),values+pos,1,values+pos,1);
        std::fprintf(stderr,"XMS_MEMORY {\"kind\":\"ao_probe\",\"metric_power\":%d,\"width\":%zu,\"norm\":%.17g}\n",
                     power,size_t(width),std::sqrt(norm2));
      }
    }
    throw DryRunComplete{};
  }
  // Even without a Q cache, release the factored reference metric before PT2.
  const auto df = std::dynamic_pointer_cast<const PanelDF>(g.df());
  t.reference_panels = df;
  if (t.q_cache != "off") {
    if (!df) throw Refused("reference Q cache requires PanelDF");
    df->prepare_q_cache(t.q_directory);
  }
}

void event(const char* stage, const char* object, const char* action,
           std::initializer_list<uint64_t> extents, uint64_t copies) {
  auto* t = current.load();
  if (!t) return;
  const Count bytes = extents.size() ? product({copies, fp64(extents)}) : 0;
  if (bytes) {
    std::lock_guard<std::mutex> guard(t->mutex);
    if (bytes > t->largest) {
      t->largest = bytes;
      t->largest_object = object;
    }
  }
  std::ostringstream data;
  data << "\"object\":\"" << object << "\",\"action\":\"" << action
       << "\",\"bytes\":" << bytes << ",\"copies\":" << copies << ",\"extents\":[";
  for (auto it = extents.begin(); it != extents.end(); ++it) {
    if (it != extents.begin()) data << ',';
    data << *it;
  }
  data << ']';
  t->record("object", stage, data.str());
}

void target(long long index, long long i, long long j) {
  if (auto* t = current.load())
    t->record("target", "targets", "\"index\":" + std::to_string(index)
              + ",\"i\":" + std::to_string(i) + ",\"j\":" + std::to_string(j));
}

void replan(const char* stage, long long nmo, long long closed, long long frozen,
            long long nact, long long states, long long targets, long long ci_size, bool native_csf) {
  auto* t = current.load();
  if (!t) return;
  // Covers reference drivers without a CASSecond optimization loop.
  if (std::string(stage) == "mo_reference" || std::string(stage) == "csf_table")
    t->finish_reference();
  auto d = t->dims;
  if (nmo >= 0) d.m = nmo;
  if (closed >= 0) d.closed = closed;
  if (frozen >= 0) d.frozen = frozen;
  if (nact >= 0) d.a = nact;
  if (states >= 0) d.states = states;
  if (targets >= 0) d.targets = targets;
  if (ci_size > 0) {
    d.native_csf = native_csf;
    d.ci_size = ci_size;
  }
  // Recompute whole-job simultaneous sets against the same cold allowance.
  // Reapplying live RSS to that allowance would charge the AO tensor twice.
  try {
    t->report(stage, d);
  } catch (const std::exception& ex) {
    throw Refused(ex.what());
  }
  if (std::string(stage) != "z_restart") t->dims = d;
}

void derivatives(uint64_t targets, uint64_t threads, uint64_t triples, uint64_t evaluated) {
  auto* t = current.load();
  if (!t) return;
  ++t->groups;
  t->evaluations = sum({t->evaluations, evaluated});
  t->record("derivatives", "GradInt", "\"targets\":" + std::to_string(targets)
            + ",\"threads\":" + std::to_string(threads) + ",\"triples\":" + std::to_string(triples)
            + ",\"evaluated\":" + std::to_string(evaluated));
}

Reservations* ledger() noexcept {
  auto* t = current.load();
  return t ? t->pool.get() : nullptr;
}

Capacity fresh_capacity(uint64_t request) {
  auto* t = current.load();
  // Tiny windows are still charged to the fixed ledger. Avoid a /proc walk
  // for every small tensor constructed by generated queues.
  if (!t || request < 8*mib) return {};
  auto available = sample(t->user, t->reserve.bytes).budget.per_rank();
  if (available.known && available.bytes < request && rma_scratch::mapped_bytes() > rma_scratch::live_bytes()) {
    rma_scratch::trim_idle();
    available = sample(t->user, t->reserve.bytes).budget.per_rank();
  }
  return available;
}

void release(const void* owner) noexcept {
  if (auto* pool = ledger()) pool->release(owner);
}

} // namespace xms_memory
} // namespace bagel
