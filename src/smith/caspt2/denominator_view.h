// Shared L1-resident compact denominator evaluator for SS-SR XMS-CASPT2.
// Can be compiled both inside BAGEL and standalone (define DENOM_VIEW_STANDALONE).
#ifndef BAGEL_SMITH_CASPT2_DENOMINATOR_VIEW_H
#define BAGEL_SMITH_CASPT2_DENOMINATOR_VIEW_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#ifndef DENOM_VIEW_STANDALONE
#include <src/smith/denom.h>
#include <src/smith/indexrange.h>
#include <src/smith/tensor.h>
#endif

namespace bagel {
namespace SMITH {
namespace CASPT2 {

struct SimpleIndexBlock {
  size_t offset;
  size_t size;
  size_t key;
};

using SimpleIndexRange = std::vector<SimpleIndexBlock>;

struct DenomBlockDesc {
  size_t key = 0;
  size_t phys_off = 0;
  size_t bsz = 0;
  uint32_t n[4] = {1, 1, 1, 1};
  uint32_t off[4] = {0, 0, 0, 0};
  bool empty_dummy = false;
};

struct DenomSectorDesc {
  int rank = 0;
  size_t total_size = 0;
  bool empty_dummy = false;
  std::vector<DenomBlockDesc> blocks;
};

struct SectorRetainedMeta {
  size_t full_dim = 0;
  size_t retained_rank = 0;
  size_t null_begin = 0;
  size_t null_count = 0;
  double min_retained_ovlp = 1.0;
  double max_retained_ovlp = 1.0;

  bool is_retained(const size_t idx) const noexcept {
    return (idx < full_dim) && !(null_count > 0 && idx >= null_begin && idx < null_begin + null_count);
  }
  double ovlp_cond() const noexcept {
    if (retained_rank == 0) return 1.0;
    return (min_retained_ovlp > 0.0)
        ? (max_retained_ovlp / min_retained_ovlp)
        : std::numeric_limits<double>::infinity();
  }
};

class DenominatorView {
 public:
  enum SectorId : int {
    SEC_ARBS = 0,
    SEC_ARBI = 1,
    SEC_AIRJ = 2,
    SEC_RISJ = 3,
    SEC_AIRS = 4,
    SEC_ARST = 5,
    SEC_RIST = 6,
    SEC_AIBJ = 7,
    SEC_TOTAL = 8
  };

 private:
  std::vector<double> eig_;
  std::vector<double> e0all_;
  bool sssr_ = true;
  int nstates_ = 0;
  // phi_[istate][iext] for iext = 0..6
  std::vector<std::array<std::vector<double>, 7>> phi_;
  // retained_[istate][iext] for iext = 0..6 (retained active eigenspace & overlap conditioning)
  std::vector<std::array<SectorRetainedMeta, 7>> retained_;
  // sectors_[istate][iext] for iext = 0..7
  std::vector<std::array<DenomSectorDesc, 8>> sectors_;

  static size_t hash_key_vec(const size_t* keys, int rank) {
    size_t out = 0;
    for (int d = rank - 1; d >= 0; --d) {
      out <<= 8;
      out += keys[d];
    }
    return out;
  }

  static void append_cartesian_blocks(int rank, const SimpleIndexRange* ranges, DenomSectorDesc& sec) {
    sec.rank = rank;
    sec.total_size = 0;
    sec.empty_dummy = false;
    sec.blocks.clear();

    if (rank <= 0) {
      sec.empty_dummy = true;
      sec.total_size = 1;
      DenomBlockDesc b;
      b.key = 0;
      b.phys_off = 0;
      b.bsz = 1;
      b.empty_dummy = true;
      sec.blocks.push_back(b);
      return;
    }
    for (int d = 0; d < rank; ++d) {
      if (ranges[d].empty()) {
        sec.empty_dummy = true;
        sec.total_size = 1;
        DenomBlockDesc b;
        b.key = 0;
        b.phys_off = 0;
        b.bsz = 1;
        b.empty_dummy = true;
        sec.blocks.push_back(b);
        return;
      }
    }

    size_t total_blks = 1;
    for (int d = 0; d < rank; ++d)
      total_blks *= ranges[d].size();
    sec.blocks.reserve(total_blks);

    // Loop in reverse axis order (matching StorageIncore / LoopGenerator) then sort by key.
    std::array<size_t, 4> cur{};
    const size_t n0r = ranges[0].size();
    const size_t n1r = (rank > 1) ? ranges[1].size() : 1;
    const size_t n2r = (rank > 2) ? ranges[2].size() : 1;
    const size_t n3r = (rank > 3) ? ranges[3].size() : 1;
    for (size_t i3 = 0; i3 < n3r; ++i3) {
      for (size_t i2 = 0; i2 < n2r; ++i2) {
        for (size_t i1 = 0; i1 < n1r; ++i1) {
          for (size_t i0 = 0; i0 < n0r; ++i0) {
            cur = {i0, i1, i2, i3};
            DenomBlockDesc b;
            size_t bsz = 1;
            size_t keys[4] = {0, 0, 0, 0};
            for (int d = 0; d < rank; ++d) {
              const SimpleIndexBlock& ib = ranges[d][cur[static_cast<size_t>(d)]];
              b.n[d] = static_cast<uint32_t>(ib.size);
              b.off[d] = static_cast<uint32_t>(ib.offset);
              keys[d] = ib.key;
              bsz *= ib.size;
            }
            if (bsz == 0) continue;
            b.bsz = bsz;
            b.key = hash_key_vec(keys, rank);
            sec.blocks.push_back(b);
          }
        }
      }
    }

    if (sec.blocks.empty()) {
      sec.empty_dummy = true;
      sec.total_size = 1;
      DenomBlockDesc b;
      b.key = 0;
      b.phys_off = 0;
      b.bsz = 1;
      b.empty_dummy = true;
      sec.blocks.push_back(b);
      return;
    }

    std::sort(sec.blocks.begin(), sec.blocks.end(), [](const DenomBlockDesc& a, const DenomBlockDesc& b) {
      return a.key < b.key;
    });

    size_t running = 0;
    for (auto& b : sec.blocks) {
      b.phys_off = running;
      running += b.bsz;
    }
    sec.total_size = running;
  }

 public:
  void init_from_simple(
      int nstates,
      bool sssr,
      std::vector<double> eig,
      std::vector<double> e0all,
      const SimpleIndexRange& closed,
      const SimpleIndexRange& virt,
      const std::vector<SimpleIndexRange>& interm,
      std::vector<std::array<std::vector<double>, 7>> phi) {
    nstates_ = nstates;
    sssr_ = sssr;
    eig_ = std::move(eig);
    e0all_ = std::move(e0all);
    phi_ = std::move(phi);
    retained_.resize(static_cast<size_t>(nstates_));
    for (int istate = 0; istate < nstates_; ++istate) {
      for (int iext = 0; iext < 7; ++iext) {
        const size_t nd = phi_[static_cast<size_t>(istate)][static_cast<size_t>(iext)].size();
        SectorRetainedMeta m;
        m.full_dim = nd;
        m.retained_rank = nd;
        m.null_begin = nd;
        m.null_count = 0;
        m.min_retained_ovlp = 1.0;
        m.max_retained_ovlp = 1.0;
        retained_[static_cast<size_t>(istate)][static_cast<size_t>(iext)] = m;
      }
    }
    sectors_.resize(static_cast<size_t>(nstates_));

    for (int istate = 0; istate < nstates_; ++istate) {
      for (int iext = 0; iext < SEC_TOTAL; ++iext) {
        const int dataindex = sssr_ ? (iext + istate * SEC_TOTAL) : iext;
        SimpleIndexRange r[4];
        int rank = 0;
        switch (iext) {
          case SEC_ARBS: r[0] = interm.at(dataindex); r[1] = virt; r[2] = virt; rank = 3; break;
          case SEC_ARBI: r[0] = interm.at(dataindex); r[1] = virt; r[2] = closed; r[3] = virt; rank = 4; break;
          case SEC_AIRJ: r[0] = interm.at(dataindex); r[1] = closed; r[2] = virt; r[3] = closed; rank = 4; break;
          case SEC_RISJ: r[0] = interm.at(dataindex); r[1] = closed; r[2] = closed; rank = 3; break;
          case SEC_AIRS: r[0] = interm.at(dataindex); r[1] = closed; r[2] = virt; rank = 3; break;
          case SEC_ARST: r[0] = interm.at(dataindex); r[1] = virt; rank = 2; break;
          case SEC_RIST: r[0] = interm.at(dataindex); r[1] = closed; rank = 2; break;
          case SEC_AIBJ: r[0] = closed; r[1] = virt; r[2] = closed; r[3] = virt; rank = 4; break;
        }
        append_cartesian_blocks(rank, r, sectors_[static_cast<size_t>(istate)][static_cast<size_t>(iext)]);
      }
    }
  }

  const double* eig_ptr() const { return eig_.data(); }
  double e0(int istate) const { return e0all_.at(static_cast<size_t>(istate)); }
  int nstates() const { return nstates_; }
  const double* phi_ptr(int istate, int iext) const {
    return phi_.at(static_cast<size_t>(istate)).at(static_cast<size_t>(iext)).data();
  }
  const DenomSectorDesc& sector(int istate, int iext) const {
    return sectors_.at(static_cast<size_t>(istate)).at(static_cast<size_t>(iext));
  }
  const SectorRetainedMeta& retained_meta(int istate, int iext) const {
    return retained_.at(static_cast<size_t>(istate)).at(static_cast<size_t>(iext));
  }
  bool state_has_nullspace(int istate) const {
    for (int iext = 0; iext < 7; ++iext) {
      if (retained_.at(static_cast<size_t>(istate))[static_cast<size_t>(iext)].null_count > 0)
        return true;
    }
    return false;
  }
  double max_state_ovlp_cond(int istate) const {
    double cmax = 1.0;
    for (int iext = 0; iext < 7; ++iext) {
      const double c = retained_.at(static_cast<size_t>(istate))[static_cast<size_t>(iext)].ovlp_cond();
      if (c > cmax) cmax = c;
    }
    return cmax;
  }

  size_t total_elements(int istate) const {
    size_t sum = 0;
    for (int iext = 0; iext < SEC_TOTAL; ++iext)
      sum += sectors_[static_cast<size_t>(istate)][static_cast<size_t>(iext)].total_size;
    return sum;
  }

  static inline double outer_energy(int iext, double e0, const double* eig,
                                    size_t o1, size_t o2, size_t o3) {
    switch (iext) {
      case SEC_ARBS: return eig[o2] + eig[o1] - e0;
      case SEC_ARBI: return eig[o3] - eig[o2] + eig[o1] - e0;
      case SEC_AIRJ: return -eig[o3] + eig[o2] - eig[o1] - e0;
      case SEC_RISJ: return -eig[o2] - eig[o1] - e0;
      case SEC_AIRS: return eig[o2] - eig[o1] - e0;
      case SEC_ARST: return eig[o1] - e0;
      case SEC_RIST: return -eig[o1] - e0;
      case SEC_AIBJ: return eig[o3] - eig[o2] + eig[o1];
      default: return 0.0;
    }
  }

  void fill_panel(int istate, int iext, size_t begin, size_t len, double* out) const {
    if (len == 0) return;
    const DenomSectorDesc& sec = sector(istate, iext);
    if (sec.empty_dummy) {
      for (size_t k = 0; k < len; ++k) out[k] = 0.0;
      return;
    }
    const double e0val = e0all_[static_cast<size_t>(istate)];
    const double* eig = eig_.data();
    const double* phi = (iext != SEC_AIBJ) ? phi_[static_cast<size_t>(istate)][static_cast<size_t>(iext)].data() : nullptr;

    // Locate first block with phys_off + bsz > begin
    const auto& blks = sec.blocks;
    auto it = std::upper_bound(blks.begin(), blks.end(), begin,
                               [](size_t pos, const DenomBlockDesc& b) { return pos < b.phys_off; });
    if (it != blks.begin()) --it;

    size_t pos = begin;
    size_t written = 0;
    while (written < len && it != blks.end()) {
      if (pos >= it->phys_off + it->bsz) {
        ++it;
        continue;
      }
      if (it->empty_dummy) {
        const size_t rel = pos - it->phys_off;
        const size_t chunk = std::min(len - written, it->bsz - rel);
        for (size_t k = 0; k < chunk; ++k) out[written + k] = 0.0;
        pos += chunk;
        written += chunk;
        ++it;
        continue;
      }

      const size_t rel = pos - it->phys_off;
      const size_t chunk = std::min(len - written, it->bsz - rel);
      const size_t n0 = it->n[0], n1 = it->n[1], n2 = it->n[2], n3 = it->n[3];
      const size_t off0 = it->off[0], off1 = it->off[1], off2 = it->off[2], off3 = it->off[3];

      const size_t q1 = rel / n0;
      size_t j0 = rel - q1 * n0;
      const size_t q2 = q1 / n1;
      size_t j1 = q1 - q2 * n1;
      size_t j3 = q2 / n2;
      size_t j2 = q2 - j3 * n2;

      size_t done_in_blk = 0;
      while (done_in_blk < chunk) {
        const size_t take = std::min(chunk - done_in_blk, n0 - j0);
        const double eo = outer_energy(iext, e0val, eig, off1 + j1, off2 + j2, off3 + j3);
        double* dst = out + written + done_in_blk;
        if (iext == SEC_AIBJ) {
          const double* ep = eig + off0 + j0;
#ifdef _OPENMP
          #pragma omp simd
#endif
          for (size_t k = 0; k < take; ++k)
            dst[k] = eo - ep[k];
        } else {
          const double* pp = phi + off0 + j0;
#ifdef _OPENMP
          #pragma omp simd
#endif
          for (size_t k = 0; k < take; ++k)
            dst[k] = eo + pp[k];
        }
        done_in_blk += take;
        j0 += take;
        if (j0 == n0) {
          j0 = 0;
          ++j1;
          if (j1 == n1) {
            j1 = 0;
            ++j2;
            if (j2 == n2) {
              j2 = 0;
              if (j3 + 1 < n3) ++j3;
            }
          }
        }
      }
      pos += chunk;
      written += chunk;
      if (pos >= it->phys_off + it->bsz) ++it;
    }
    if (written != len)
      throw std::logic_error("DenominatorView::fill_panel exceeded sector bounds");
  }

#ifndef DENOM_VIEW_STANDALONE
  static SimpleIndexRange convert_range(const IndexRange& ir) {
    SimpleIndexRange out;
    out.reserve(ir.range().size());
    for (const auto& idx : ir) {
      out.push_back(SimpleIndexBlock{idx.offset(), idx.size(), idx.key()});
    }
    return out;
  }

  void build_from_bagel(
      int nstates,
      bool sssr,
      const std::vector<double>& eig,
      const std::vector<double>& e0all,
      const IndexRange& closed,
      const IndexRange& virt,
      const std::vector<IndexRange>& interm,
      const Denom<double>& d) {
    static const char* tags[7] = {"xx", "x", "h", "hh", "xh", "xxh", "xhh"};
    const SimpleIndexRange s_closed = convert_range(closed);
    const SimpleIndexRange s_virt = convert_range(virt);
    std::vector<SimpleIndexRange> s_interm;
    s_interm.reserve(interm.size());
    for (const auto& ir : interm) s_interm.push_back(convert_range(ir));

    std::vector<std::array<std::vector<double>, 7>> phi(static_cast<size_t>(nstates));
    for (int istate = 0; istate < nstates; ++istate) {
      for (int iext = 0; iext < 7; ++iext) {
        const size_t ndim = d.shalf(tags[iext], istate).ndim();
        phi[static_cast<size_t>(istate)][static_cast<size_t>(iext)].resize(ndim);
        for (size_t j = 0; j < ndim; ++j) {
          phi[static_cast<size_t>(istate)][static_cast<size_t>(iext)][j] = d.denom(tags[iext], istate, j);
        }
      }
    }
    init_from_simple(nstates, sssr, eig, e0all, s_closed, s_virt, s_interm, std::move(phi));
    for (int istate = 0; istate < nstates; ++istate) {
      for (int iext = 0; iext < 7; ++iext) {
        const size_t ndim = d.shalf(tags[iext], istate).ndim();
        SectorRetainedMeta m;
        m.full_dim = ndim;
        m.retained_rank = d.retained_rank(tags[iext], istate);
        m.null_begin = d.null_begin(tags[iext], istate);
        m.null_count = d.null_count(tags[iext], istate);
        m.min_retained_ovlp = d.min_retained_ovlp(tags[iext], istate);
        m.max_retained_ovlp = d.max_retained_ovlp(tags[iext], istate);
        retained_[static_cast<size_t>(istate)][static_cast<size_t>(iext)] = m;
      }
    }
  }

  // Zero out discarded overlap-nullspace coordinates [null_begin, null_begin + null_count) along axis 0.
  void zero_nullspace_sector(int istate, int iext, Tensor_<double>& ten) const {
    if (iext < 0 || iext >= 7) return;
    const SectorRetainedMeta& meta = retained_meta(istate, iext);
    if (meta.null_count == 0) return;
    const DenomSectorDesc& sec = sector(istate, iext);
    if (sec.empty_dummy) return;
    const size_t nbeg = meta.null_begin;
    const size_t nend = meta.null_begin + meta.null_count;
    auto& win = ten.storage_window();
    RMAWindow<double>::visit_local({&win}, {&win},
        [&](size_t, const std::vector<const double*>&, const std::vector<double*>& outp) {
          double* base = outp[0];
          for (const auto& blk : sec.blocks) {
            if (blk.empty_dummy) continue;
            const size_t o0 = blk.off[0];
            const size_t n0 = blk.n[0];
            const size_t lo = std::max<size_t>(o0, nbeg);
            const size_t hi = std::min<size_t>(o0 + n0, nend);
            if (lo >= hi) continue;
            const size_t outer = blk.bsz / n0;
            const size_t rel_lo = lo - o0;
            const size_t len = hi - lo;
            double* bptr = base + blk.phys_off;
            for (size_t col = 0; col < outer; ++col) {
              std::fill_n(bptr + col * n0 + rel_lo, len, 0.0);
            }
          }
        });
  }

  double verify_against_tensor(int istate, int iext, const Tensor_<double>& dten, double tol = 1e-14) const {
    const DenomSectorDesc& sec = sector(istate, iext);
    const size_t lsize = dten.storage_window().localsize();
    if (sec.total_size != lsize) {
      std::ostringstream os;
      os << "DenominatorView size mismatch state=" << istate << " iext=" << iext
         << " view=" << sec.total_size << " tensor=" << lsize;
      throw std::runtime_error(os.str());
    }
    if (!sec.empty_dummy) {
      for (const auto& blk : sec.blocks) {
        size_t rank = 0, off = 0, bsz = 0;
        std::tie(rank, off, bsz) = dten.storage_window().locate(blk.key);
        (void)rank;
        if (off != blk.phys_off || bsz != blk.bsz) {
          std::ostringstream os;
          os << "DenominatorView block offset mismatch state=" << istate << " iext=" << iext
             << " key=" << blk.key << " view=(" << blk.phys_off << "," << blk.bsz << ")"
             << " tensor=(" << off << "," << bsz << ")";
          throw std::runtime_error(os.str());
        }
      }
    }
    const double* raw = dten.storage_window().local_data();
    constexpr size_t panel = 4096;
    std::vector<double> buf(panel);
    double max_diff = 0.0;
    for (size_t beg = 0; beg < lsize; beg += panel) {
      const size_t len = std::min(panel, lsize - beg);
      fill_panel(istate, iext, beg, len, buf.data());
      for (size_t k = 0; k < len; ++k) {
        if (!std::isfinite(buf[k]) || !std::isfinite(raw[beg + k])) {
          std::ostringstream os;
          os << "DenominatorView non-finite value state=" << istate << " iext=" << iext
             << " idx=" << (beg + k) << " view=" << buf[k] << " tensor=" << raw[beg + k];
          throw std::runtime_error(os.str());
        }
        const double dval = std::abs(buf[k] - raw[beg + k]);
        if (dval > max_diff) max_diff = dval;
      }
    }
    if (max_diff > tol) {
      std::ostringstream os;
      os << "DenominatorView numerical mismatch state=" << istate << " iext=" << iext
         << " max_diff=" << std::scientific << max_diff << " tol=" << tol;
      throw std::runtime_error(os.str());
    }
    return max_diff;
  }
#endif
};

#ifndef DENOM_VIEW_STANDALONE
class DenominatorViewCache {
  struct Entry {
    std::weak_ptr<const Denom<double>> weak_d;
    const Denom<double>* raw_d = nullptr;
    bool sssr = true;
    int nstates = 0;
    std::vector<double> eig;
    std::vector<double> e0all;
    std::vector<size_t> range_sig;
    std::shared_ptr<const DenominatorView> view;
  };
  std::mutex mu_;
  std::list<Entry> lru_;

  static std::vector<size_t> make_sig(
      const IndexRange& closed, const IndexRange& virt, const std::vector<IndexRange>& interm) {
    std::vector<size_t> sig;
    auto push_ir = [&](const IndexRange& ir) {
      sig.push_back(static_cast<size_t>(ir.nblock()));
      sig.push_back(static_cast<size_t>(ir.keyoffset()));
      sig.push_back(static_cast<size_t>(ir.size()));
      for (const auto& blk : ir.range()) {
        sig.push_back(blk.offset());
        sig.push_back(blk.size());
      }
    };
    push_ir(closed);
    push_ir(virt);
    for (const auto& ir : interm) push_ir(ir);
    return sig;
  }

 public:
  static DenominatorViewCache& instance() {
    static DenominatorViewCache cache;
    return cache;
  }

  std::shared_ptr<const DenominatorView> get_or_build(
      const std::shared_ptr<const Denom<double>>& d,
      int nstates,
      bool sssr,
      const std::vector<double>& eig,
      const std::vector<double>& e0all,
      const IndexRange& closed,
      const IndexRange& virt,
      const std::vector<IndexRange>& interm) {
    if (!d) throw std::logic_error("DenominatorViewCache: null Denom");
    const auto sig = make_sig(closed, virt, interm);
    {
      std::lock_guard<std::mutex> lock(mu_);
      for (auto it = lru_.begin(); it != lru_.end(); ) {
        auto locked = it->weak_d.lock();
        if (!locked) {
          it = lru_.erase(it);
          continue;
        }
        if (locked.get() == d.get() && it->sssr == sssr && it->nstates == nstates &&
            it->eig == eig && it->e0all == e0all && it->range_sig == sig) {
          auto res = it->view;
          if (it != lru_.begin())
            lru_.splice(lru_.begin(), lru_, it);
          return res;
        }
        ++it;
      }
    }

    auto v = std::make_shared<DenominatorView>();
    v->build_from_bagel(nstates, sssr, eig, e0all, closed, virt, interm, *d);

    std::lock_guard<std::mutex> lock(mu_);
    for (auto it = lru_.begin(); it != lru_.end(); ++it) {
      auto locked = it->weak_d.lock();
      if (locked && locked.get() == d.get() && it->sssr == sssr && it->nstates == nstates &&
          it->eig == eig && it->e0all == e0all && it->range_sig == sig) {
        return it->view;
      }
    }
    Entry e;
    e.weak_d = d;
    e.raw_d = d.get();
    e.sssr = sssr;
    e.nstates = nstates;
    e.eig = eig;
    e.e0all = e0all;
    e.range_sig = sig;
    e.view = v;
    lru_.push_front(std::move(e));
    while (lru_.size() > 8) lru_.pop_back();
    return v;
  }
};
#endif

}  // namespace CASPT2
}  // namespace SMITH
}  // namespace bagel

#endif
