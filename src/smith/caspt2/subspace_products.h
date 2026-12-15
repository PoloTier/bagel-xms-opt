// Real CASPT2 residual-minimization vector operations.
// Extended with BAGEL_FUSED_LINEAR_RM=1: in-place C_opt/S_opt combine,
// fused residual+norm panel pass, and recycled buffer reuse for dropped subspace slots.
#ifndef BAGEL_SMITH_CASPT2_SUBSPACE_PRODUCTS_H
#define BAGEL_SMITH_CASPT2_SUBSPACE_PRODUCTS_H

#include <src/smith/multitensor.h>
#include <src/smith/orthogonal.h>
#include <src/smith/caspt2/denominator_view.h>
#include <src/util/math/linearRM.h>
#include <src/util/parallel/resources.h>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace bagel {
namespace SMITH {
namespace CASPT2 {

inline bool fused_linear_rm_enabled() {
  static const bool enabled = [] {
    const char* env = std::getenv("BAGEL_FUSED_LINEAR_RM");
    const std::string mode = env ? env : "0";
    if (mode != "0" && mode != "1")
      throw std::invalid_argument("BAGEL_FUSED_LINEAR_RM must be 0 or 1");
    if (mode == "1")
      std::cout << "FUSED_LINEAR_RM active (in_place_combine, fused_res_norm, recycled_buffers)" << std::endl;
    return mode == "1";
  }();
  return enabled;
}

inline void parallel_zero_multitensor(MultiTensor& mt) {
  const int nth = static_cast<int>(resources__->max_num_threads());
  for (size_t s = 0; s < mt.nref(); ++s) {
    mt.fac(s) = 0.0;
    if (!mt.at(s)) continue;
    auto& win = mt.at(s)->storage_window();
    RMAWindow<double>::visit_local({&win}, {&win},
        [nth](size_t n, const std::vector<const double*>&, const std::vector<double*>& out) {
          double* p = out[0];
#ifdef _OPENMP
          #pragma omp parallel for schedule(static) num_threads(nth) if(n >= 16384 && nth > 1 && !omp_in_parallel())
#endif
          for (size_t j = 0; j < n; ++j)
            p[j] = 0.0;
        });
  }
}

inline double parallel_norm_and_scale_multitensor(MultiTensor& mt) {
  const int nth = static_cast<int>(resources__->max_num_threads());
  constexpr size_t panel_rows = 4096;
  double sum2 = 0.0;
  for (size_t s = 0; s < mt.nref(); ++s) {
    const double f = mt.fac(s);
    sum2 += f * f;
    if (!mt.at(s)) continue;
    RMAWindow<double>::visit_local({&mt.at(s)->storage_window()}, {},
        [&](size_t n, const std::vector<const double*>& in, const std::vector<double*>&) {
          if (!n) return;
          const double* p = in[0];
          const size_t panels = 1 + (n - 1) / panel_rows;
          std::vector<double> partial(panels, 0.0);
#ifdef _OPENMP
          #pragma omp parallel for schedule(static) num_threads(nth) if(panels >= 8 && nth > 1 && !omp_in_parallel())
#endif
          for (size_t k = 0; k < panels; ++k) {
            const size_t begin = k * panel_rows;
            const size_t len = std::min<size_t>(panel_rows, n - begin);
            double loc = 0.0;
#ifdef _OPENMP
            #pragma omp simd reduction(+:loc)
#endif
            for (size_t j = 0; j < len; ++j) {
              const double v = p[begin + j];
              loc += v * v;
            }
            partial[k] = loc;
          }
          for (size_t k = 0; k < panels; ++k) sum2 += partial[k];
        });
  }
  const double nrm = std::sqrt(sum2);
  const double inv = 1.0 / nrm;
  for (size_t s = 0; s < mt.nref(); ++s) {
    mt.fac(s) *= inv;
    if (!mt.at(s)) continue;
    auto& win = mt.at(s)->storage_window();
    RMAWindow<double>::visit_local({&win}, {&win},
        [nth, inv](size_t n, const std::vector<const double*>&, const std::vector<double*>& out) {
          double* p = out[0];
#ifdef _OPENMP
          #pragma omp parallel for schedule(static) num_threads(nth) if(n >= 16384 && nth > 1 && !omp_in_parallel())
#endif
          for (size_t j = 0; j < n; ++j)
            p[j] *= inv;
        });
  }
  return nrm;
}

inline double parallel_norm_multitensor(const MultiTensor& mt) {
  const int nth = static_cast<int>(resources__->max_num_threads());
  constexpr size_t panel_rows = 4096;
  double sum2 = 0.0;
  for (size_t s = 0; s < mt.nref(); ++s) {
    const double f = mt.fac(s);
    sum2 += f * f;
    if (!mt.at(s)) continue;
    RMAWindow<double>::visit_local({&mt.at(s)->storage_window()}, {},
        [&](size_t n, const std::vector<const double*>& in, const std::vector<double*>&) {
          if (!n) return;
          const double* p = in[0];
          const size_t panels = 1 + (n - 1) / panel_rows;
          std::vector<double> partial(panels, 0.0);
#ifdef _OPENMP
          #pragma omp parallel for schedule(static) num_threads(nth) if(panels >= 8 && nth > 1 && !omp_in_parallel())
#endif
          for (size_t k = 0; k < panels; ++k) {
            const size_t begin = k * panel_rows;
            const size_t len = std::min<size_t>(panel_rows, n - begin);
            double loc = 0.0;
#ifdef _OPENMP
            #pragma omp simd reduction(+:loc)
#endif
            for (size_t j = 0; j < len; ++j) {
              const double v = p[begin + j];
              loc += v * v;
            }
            partial[k] = loc;
          }
          for (size_t k = 0; k < panels; ++k) sum2 += partial[k];
        });
  }
  return std::sqrt(sum2);
}

class SolverWorkspace {
  std::array<std::vector<std::shared_ptr<Tensor_<double>>>, 8> pool_;
  size_t per_sector_cap_;

 public:
  explicit SolverWorkspace(int max_subspace = 10)
    : per_sector_cap_(static_cast<size_t>(std::max(8, 2 * max_subspace + 4))) {}

  void release_multitensor(std::shared_ptr<const MultiTensor_<double>> mt) {
    if (!mt || mt.use_count() != 1) return;
    auto mut = std::const_pointer_cast<MultiTensor_<double>>(std::move(mt));
    const size_t nsec = std::min<size_t>(mut->nref(), pool_.size());
    for (size_t s = 0; s < nsec; ++s) {
      auto t = std::move(mut->at(s));
      if (t && t.use_count() == 1 && pool_[s].size() < per_sector_cap_) {
        pool_[s].push_back(std::move(t));
      }
    }
  }

  std::shared_ptr<MultiTensor_<double>> acquire_matching(const MultiTensor_<double>& tmpl, bool zero_it) {
    auto out = std::make_shared<MultiTensor_<double>>(tmpl.nref());
    const int nth = static_cast<int>(resources__->max_num_threads());
    for (size_t s = 0; s < tmpl.nref(); ++s) {
      const auto& ref = tmpl.at(s);
      if (!ref) continue;
      std::shared_ptr<Tensor_<double>> picked;
      if (s < pool_.size()) {
        auto& vec = pool_[s];
        for (size_t idx = vec.size(); idx > 0; --idx) {
          auto& cand = vec[idx - 1];
          if (cand && cand.use_count() == 1 && cand->same_storage_layout(*ref)) {
            picked = std::move(cand);
            cand = std::move(vec.back());
            vec.pop_back();
            break;
          }
        }
      }
      if (picked) {
        if (zero_it) {
          auto& win = picked->storage_window();
          RMAWindow<double>::visit_local({&win}, {&win},
              [nth](size_t n, const std::vector<const double*>&, const std::vector<double*>& w) {
                double* p = w[0];
#ifdef _OPENMP
                #pragma omp parallel for schedule(static) num_threads(nth) if(n >= 16384 && nth > 1 && !omp_in_parallel())
#endif
                for (size_t j = 0; j < n; ++j)
                  p[j] = 0.0;
              });
        }
        out->at(s) = std::move(picked);
      } else {
        out->at(s) = ref->clone();
      }
    }
    return out;
  }

  std::shared_ptr<MultiTensor_<double>> acquire_for_state(Orthogonal_Basis& ob, int istate, bool zero_it) {
    auto out = std::make_shared<MultiTensor_<double>>(Excitations::total);
    const int nth = static_cast<int>(resources__->max_num_threads());
    for (int iext = 0; iext < static_cast<int>(Excitations::total); ++iext) {
      const std::vector<IndexRange> expected_ranges = ob.sector_ranges(iext, istate);
      size_t expected_size = 1;
      for (const auto& r : expected_ranges)
        expected_size *= static_cast<size_t>(r.size());
      std::shared_ptr<Tensor_<double>> picked;
      auto& vec = pool_[iext];
      for (size_t idx = vec.size(); idx > 0; --idx) {
        auto& cand = vec[idx - 1];
        if (cand && cand.use_count() == 1 && cand->allocated() &&
            cand->storage_window().localsize() == expected_size &&
            cand->indexrange() == expected_ranges) {
          picked = std::move(cand);
          cand = std::move(vec.back());
          vec.pop_back();
          break;
        }
      }
      if (picked) {
        if (zero_it) {
          auto& win = picked->storage_window();
          RMAWindow<double>::visit_local({&win}, {&win},
              [nth](size_t n, const std::vector<const double*>&, const std::vector<double*>& w) {
                double* p = w[0];
#ifdef _OPENMP
                #pragma omp parallel for schedule(static) num_threads(nth) if(n >= 16384 && nth > 1 && !omp_in_parallel())
#endif
                for (size_t j = 0; j < n; ++j)
                  p[j] = 0.0;
              });
        }
        out->at(iext) = std::move(picked);
      } else {
        out->at(iext) = ob.alloc_sector_tensor(iext, istate);
      }
    }
    return out;
  }
};

class BatchedSubspaceProducts {
  using Window = RMAWindow<double>;
  using Vectors = std::list<std::shared_ptr<const MultiTensor>>;
  using VectorList = std::vector<const MultiTensor*>;
  enum : size_t { panel_rows = 4096 };

  static int panel_threads(size_t panels) {
#ifdef _OPENMP
    if (!omp_in_parallel() && panels >= 8 && resources__)
      return std::min<size_t>(panels, resources__->max_num_threads());
#endif
    return 1;
  }

  static VectorList interleave(const Vectors& c, const Vectors& s) {
    VectorList out;
    out.reserve(2*c.size());
    auto sigma = s.begin();
    for (const auto& v : c) {
      out.push_back(v.get());
      out.push_back((*sigma++).get());
    }
    return out;
  }

  static std::vector<const Window*> windows(const VectorList& vectors, size_t sector) {
    std::vector<const Window*> result;
    result.reserve(vectors.size());
    for (const auto& v : vectors) {
      assert(v->at(sector));
      result.push_back(&v->at(sector)->storage_window());
    }
    return result;
  }

  static double dot(size_t n, const double* a, const double* b) {
    double val = 0.0;
#ifdef _OPENMP
    #pragma omp simd reduction(+:val)
#endif
    for (size_t j = 0; j < n; ++j)
      val += a[j] * b[j];
    return val;
  }

#include <src/smith/caspt2/subspace_kernels.inc>

  static void combine_linear_basis(size_t n, const std::vector<const double*>& v,
                                   const double* weights, size_t begin, double* c, double* s) {
    const size_t nvec = v.size() / 2;
    const double w0 = weights[0];
#ifdef _OPENMP
    #pragma omp simd
#endif
    for (size_t i = 0; i < n; ++i) {
      c[i] = w0 * v[0][begin + i];
      s[i] = w0 * v[1][begin + i];
    }
    for (size_t j = 1; j < nvec; ++j) {
      const double w = weights[j];
      const double* vc = v[2 * j] + begin;
      const double* vs = v[2 * j + 1] + begin;
#ifdef _OPENMP
      #pragma omp simd
#endif
      for (size_t i = 0; i < n; ++i) {
        c[i] += w * vc[i];
        s[i] += w * vs[i];
      }
    }
  }

  static double combine_residual_panel(size_t n, const std::vector<const double*>& v,
                                       const double* g, const double* weights,
                                       size_t begin, double* c, double* s, double* r) {
    combine_linear_basis(n, v, weights, begin, c, s);
    double norm2 = 0.0;
    const double* gp = g + begin;
#ifdef _OPENMP
    #pragma omp simd reduction(+:norm2)
#endif
    for (size_t i = 0; i < n; ++i) {
      const double rv = gp[i] + s[i];
      r[i] = rv;
      norm2 += rv * rv;
    }
    return norm2;
  }

  static std::pair<double, double> combine_ortho_update_panel(
      size_t n, const std::vector<const double*>& v,
      const double* g, const double* d_panel, const double* weights,
      size_t begin, double shift2,
      double* c, double* s, double* r_opt, double* a_opt) {
    combine_linear_basis(n, v, weights, begin, c, s);
    double res2 = 0.0, amp2 = 0.0;
    const double* gp = g + begin;
    if (r_opt && a_opt) {
#ifdef _OPENMP
      #pragma omp simd reduction(+:res2,amp2)
#endif
      for (size_t i = 0; i < n; ++i) {
        const double rv = gp[i] + s[i];
        const double dv = d_panel[i];
        const double av = rv * (-(1.0 / (dv * dv + shift2)));
        r_opt[i] = rv;
        a_opt[i] = av;
        res2 += rv * rv;
        amp2 += av * av;
      }
    } else if (a_opt) {
#ifdef _OPENMP
      #pragma omp simd reduction(+:res2,amp2)
#endif
      for (size_t i = 0; i < n; ++i) {
        const double rv = gp[i] + s[i];
        const double dv = d_panel[i];
        const double av = rv * (-(1.0 / (dv * dv + shift2)));
        a_opt[i] = av;
        res2 += rv * rv;
        amp2 += av * av;
      }
    } else if (r_opt) {
#ifdef _OPENMP
      #pragma omp simd reduction(+:res2)
#endif
      for (size_t i = 0; i < n; ++i) {
        const double rv = gp[i] + s[i];
        r_opt[i] = rv;
        res2 += rv * rv;
      }
    } else {
#ifdef _OPENMP
      #pragma omp simd reduction(+:res2)
#endif
      for (size_t i = 0; i < n; ++i) {
        const double rv = gp[i] + s[i];
        res2 += rv * rv;
      }
    }
    return {res2, amp2};
  }

public:
  static bool compatible(const MultiTensor& a, const MultiTensor& b, size_t columns) {
    if (a.nref() != b.nref()) return false;
    for (size_t i = 0; i < a.nref(); ++i) {
      auto x = a.at(i), y = b.at(i);
      if (bool(x) != bool(y)) return false;
      if (!x) continue;
      if (!x->same_storage_layout(*y)) return false;
      const size_t n = x->storage_window().localsize();
      const size_t panels = n ? 1 + (n-1)/panel_rows : 0;
      if (panels > std::vector<double>().max_size()/columns) return false;
    }
    return true;
  }

  // Generalized check for non-orthogonal methods (e.g. MS-CAS/A) where c (init_amplitude)
  // and s/grad (init_residual) have transposed block keys but identical local element counts:
  // c only interacts with c, and s only interacts with s/grad.
  static bool compatible_size(const MultiTensor& a, const MultiTensor& b, size_t columns) {
    if (a.nref() != b.nref()) return false;
    for (size_t i = 0; i < a.nref(); ++i) {
      auto x = a.at(i), y = b.at(i);
      if (bool(x) != bool(y)) return false;
      if (!x) continue;
      const size_t nx = x->storage_window().localsize();
      const size_t ny = y->storage_window().localsize();
      if (nx != ny) return false;
      const size_t panels = nx ? 1 + (nx-1)/panel_rows : 0;
      if (panels > std::vector<double>().max_size()/columns) return false;
    }
    return true;
  }

  void project(const Vectors& c, const Vectors& s, const MultiTensor& grad, int last,
               Matrix& mat, Matrix& overlap, Matrix& prod) const {
    const VectorList basis = interleave(c,s);
    const size_t rhs = basis.size(), columns = rhs+1;
    std::vector<double> values(columns,0.0), factors(columns,0.0);
    for (size_t sector = 0; sector < grad.nref(); ++sector) {
      for (size_t j = 0; j < rhs; j += 2) {
        factors[j] += c.back()->fac(sector)*basis[j]->fac(sector);
        factors[j+1] += s.back()->fac(sector)*basis[j+1]->fac(sector);
      }
      factors[rhs] += s.back()->fac(sector)*grad.fac(sector);
      if (!grad.at(sector)) continue;
      auto input = windows(basis, sector);
      input.push_back(&grad.at(sector)->storage_window());
      Window::visit_local(input, {}, [&](size_t rows, const std::vector<const double*>& view, const std::vector<double*>&) {
        if (!rows) return;
        const size_t panels = 1+(rows-1)/panel_rows;
        std::vector<double> partial(panels*columns);
        const int workers = panel_threads(panels);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(workers) if(workers>1)
#endif
        for (size_t k = 0; k < panels; ++k) {
          const size_t begin = k*panel_rows;
          gram_panel(std::min<size_t>(panel_rows, rows-begin), view, begin, partial.data()+k*columns);
        }
        for (size_t k = 0; k < panels; ++k)
          for (size_t j = 0; j < columns; ++j)
            values[j] += partial[k*columns+j];
      });
    }
    if (mpi__->size() > 1) mpi__->allreduce(values.data(), columns);
    for (int j = 0; j <= last; ++j) {
      overlap(j,last) = overlap(last,j) = values[2*j]+factors[2*j];
      mat(j,last) = mat(last,j) = values[2*j+1]+factors[2*j+1];
    }
    prod(last,0) = -(values[rhs]+factors[rhs]);
  }

  void combine(Vectors& c, Vectors& s, const Matrix& w) const {
    const VectorList basis = interleave(c,s);
    auto new_c = c.front()->clone();
    auto new_s = s.front()->clone();
    for (size_t sector = 0; sector < new_c->nref(); ++sector) {
      for (size_t j = 0; j < c.size(); ++j) {
        new_c->fac(sector) += w(j,0)*basis[2*j]->fac(sector);
        new_s->fac(sector) += w(j,0)*basis[2*j+1]->fac(sector);
      }
      if (!new_c->at(sector)) continue;
      const auto input = windows(basis, sector);
      Window::visit_local(input, {&new_c->at(sector)->storage_window(), &new_s->at(sector)->storage_window()},
          [&](size_t rows, const std::vector<const double*>& view, const std::vector<double*>& write) {
        if (!rows) return;
        const size_t panels = 1+(rows-1)/panel_rows;
        const int workers = panel_threads(panels);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(workers) if(workers>1)
#endif
        for (size_t k = 0; k < panels; ++k) {
          const size_t begin = k*panel_rows;
          combine_panel(std::min<size_t>(panel_rows, rows-begin), view, w.data(), begin, write[0]+begin, write[1]+begin);
        }
      });
    }
    c.front() = new_c;
    s.front() = new_s;
  }

  // Fused combine + out_res = grad + new_s + ||out_res||, reusing c.front()/s.front() in-place
  // when exclusively owned and reusing recycled_out when available!
  std::pair<std::shared_ptr<MultiTensor>, double>
  combine_and_residual(Vectors& c, Vectors& s, const MultiTensor& grad, const Matrix& w,
                       std::shared_ptr<MultiTensor> recycled_out) const {
    const VectorList basis = interleave(c, s);
    std::shared_ptr<MultiTensor> new_c =
        (c.front().use_count() == 1) ? std::const_pointer_cast<MultiTensor>(c.front()) : c.front()->clone();
    std::shared_ptr<MultiTensor> new_s =
        (s.front().use_count() == 1) ? std::const_pointer_cast<MultiTensor>(s.front()) : s.front()->clone();
    std::shared_ptr<MultiTensor> out_r = recycled_out ? std::move(recycled_out) : grad.clone();

    double norm2 = 0.0;
    for (size_t sector = 0; sector < new_c->nref(); ++sector) {
      double fc = 0.0, fs = 0.0;
      for (size_t j = 0; j < c.size(); ++j) {
        fc += w(j, 0) * basis[2 * j]->fac(sector);
        fs += w(j, 0) * basis[2 * j + 1]->fac(sector);
      }
      new_c->fac(sector) = fc;
      new_s->fac(sector) = fs;
      const double fr = grad.fac(sector) + fs;
      out_r->fac(sector) = fr;
      norm2 += fr * fr;

      if (!new_c->at(sector)) continue;
      auto input = windows(basis, sector);
      input.push_back(&grad.at(sector)->storage_window());
      Window::visit_local(input,
          {&new_c->at(sector)->storage_window(), &new_s->at(sector)->storage_window(), &out_r->at(sector)->storage_window()},
          [&](size_t rows, const std::vector<const double*>& view, const std::vector<double*>& write) {
        if (!rows) return;
        const size_t panels = 1 + (rows - 1) / panel_rows;
        std::vector<double> partial(panels, 0.0);
        const int workers = panel_threads(panels);
        std::vector<const double*> basis_views(view.begin(), view.end() - 1);
        const double* gview = view.back();
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
#endif
        for (size_t k = 0; k < panels; ++k) {
          const size_t begin = k * panel_rows;
          partial[k] = combine_residual_panel(
              std::min<size_t>(panel_rows, rows - begin), basis_views, gview, w.data(),
              begin, write[0] + begin, write[1] + begin, write[2] + begin);
        }
        for (size_t k = 0; k < panels; ++k)
          norm2 += partial[k];
      });
    }
    if (mpi__->size() > 1) mpi__->allreduce(&norm2, 1);
    c.front() = new_c;
    s.front() = new_s;
    return {std::move(out_r), std::sqrt(norm2)};
  }

  struct OrthoCombineResult {
    std::shared_ptr<MultiTensor> residual;
    std::shared_ptr<MultiTensor> next_amp;
    double res_norm = 0.0;
    double next_amp_norm = 0.0;
  };

  OrthoCombineResult combine_ortho_step(
      Vectors& c, Vectors& s, const MultiTensor& grad, const Matrix& w,
      const DenominatorView* dview, const MultiTensor* dmt,
      int istate, double shift2,
      std::shared_ptr<MultiTensor> out_r,
      std::shared_ptr<MultiTensor> out_next) const {
    const VectorList basis = interleave(c, s);
    std::shared_ptr<MultiTensor> new_c =
        (c.front().use_count() == 1) ? std::const_pointer_cast<MultiTensor>(c.front()) : c.front()->clone();
    std::shared_ptr<MultiTensor> new_s =
        (s.front().use_count() == 1) ? std::const_pointer_cast<MultiTensor>(s.front()) : s.front()->clone();

    double res_norm2 = 0.0, next_norm2 = 0.0;
    const size_t nb = basis.size();
    for (size_t sector = 0; sector < new_c->nref(); ++sector) {
      double fc = 0.0, fs = 0.0;
      for (size_t j = 0; j < c.size(); ++j) {
        fc += w(j, 0) * basis[2 * j]->fac(sector);
        fs += w(j, 0) * basis[2 * j + 1]->fac(sector);
      }
      new_c->fac(sector) = fc;
      new_s->fac(sector) = fs;
      const double fr = grad.fac(sector) + fs;
      if (out_r) out_r->fac(sector) = fr;
      res_norm2 += fr * fr;
      if (out_next) out_next->fac(sector) = 0.0;

      if (!new_c->at(sector)) continue;
      auto input = windows(basis, sector);
      input.push_back(&grad.at(sector)->storage_window());
      const bool need_dmt = (out_next && !dview);
      if (need_dmt)
        input.push_back(&dmt->at(sector)->storage_window());

      std::vector<Window*> outputs = {
          &new_c->at(sector)->storage_window(),
          &new_s->at(sector)->storage_window()
      };
      const int r_out_idx = out_r ? static_cast<int>(outputs.size()) : -1;
      if (out_r) outputs.push_back(&out_r->at(sector)->storage_window());
      const int a_out_idx = out_next ? static_cast<int>(outputs.size()) : -1;
      if (out_next) outputs.push_back(&out_next->at(sector)->storage_window());

      Window::visit_local(input, outputs,
          [&](size_t rows, const std::vector<const double*>& view, const std::vector<double*>& write) {
        if (!rows) return;
        const size_t panels = 1 + (rows - 1) / panel_rows;
        std::vector<double> partial_r(panels, 0.0);
        std::vector<double> partial_a(out_next ? panels : 0, 0.0);
        const int workers = panel_threads(panels);
        std::vector<const double*> basis_views(view.begin(), view.begin() + static_cast<std::ptrdiff_t>(nb));
        const double* gview = view[nb];
        const double* dmt_ptr = need_dmt ? view[nb + 1] : nullptr;
        double* c_out = write[0];
        double* s_out = write[1];
        double* r_base = (r_out_idx >= 0) ? write[r_out_idx] : nullptr;
        double* a_base = (a_out_idx >= 0) ? write[a_out_idx] : nullptr;
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
#endif
        for (size_t k = 0; k < panels; ++k) {
          const size_t begin = k * panel_rows;
          const size_t len = std::min<size_t>(panel_rows, rows - begin);
          double local_d[panel_rows];
          const double* dp = nullptr;
          if (out_next) {
            if (dview) {
              dview->fill_panel(istate, static_cast<int>(sector), begin, len, local_d);
              dp = local_d;
            } else {
              dp = dmt_ptr + begin;
            }
          }
          auto pr = combine_ortho_update_panel(
              len, basis_views, gview, dp, w.data(), begin, shift2,
              c_out + begin, s_out + begin,
              r_base ? (r_base + begin) : nullptr,
              a_base ? (a_base + begin) : nullptr);
          partial_r[k] = pr.first;
          if (out_next) partial_a[k] = pr.second;
        }
        for (size_t k = 0; k < panels; ++k) {
          res_norm2 += partial_r[k];
          if (out_next) next_norm2 += partial_a[k];
        }
      });
    }
    if (mpi__->size() > 1) {
      mpi__->allreduce(&res_norm2, 1);
      if (out_next) mpi__->allreduce(&next_norm2, 1);
    }
    c.front() = new_c;
    s.front() = new_s;
    OrthoCombineResult res;
    res.residual = std::move(out_r);
    res.next_amp = std::move(out_next);
    res.res_norm = std::sqrt(res_norm2);
    res.next_amp_norm = res.next_amp ? std::sqrt(next_norm2) : 0.0;
    return res;
  }

  std::shared_ptr<MultiTensor> materialize_residual(
      const MultiTensor& grad, const MultiTensor& s0, std::shared_ptr<MultiTensor> buf) const {
    std::shared_ptr<MultiTensor> out =
        (buf && buf.use_count() == 1 && compatible(grad, *buf, 1)) ? std::move(buf) : grad.clone();
    for (size_t sector = 0; sector < out->nref(); ++sector) {
      out->fac(sector) = grad.fac(sector) + s0.fac(sector);
      if (!out->at(sector)) continue;
      Window::visit_local({&grad.at(sector)->storage_window(), &s0.at(sector)->storage_window()},
                          {&out->at(sector)->storage_window()},
          [&](size_t rows, const std::vector<const double*>& view, const std::vector<double*>& write) {
        if (!rows) return;
        const size_t panels = 1 + (rows - 1) / panel_rows;
        const int workers = panel_threads(panels);
        const double* g = view[0];
        const double* s = view[1];
        double* o = write[0];
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1)
#endif
        for (size_t k = 0; k < panels; ++k) {
          const size_t begin = k * panel_rows;
          const size_t len = std::min<size_t>(panel_rows, rows - begin);
#ifdef _OPENMP
          #pragma omp simd
#endif
          for (size_t i = 0; i < len; ++i)
            o[begin + i] = g[begin + i] + s[begin + i];
        }
      });
    }
    return out;
  }
};

class CASPT2LinearRM : public LinearRM<MultiTensor> {
  bool batch_;
  bool fused_;
  double last_res_norm_ = -1.0;
  std::shared_ptr<MultiTensor> recycled_c_;
  std::shared_ptr<MultiTensor> recycled_s_;

public:
  struct StepTiming {
    double project_s = 0.0;
    double small_s = 0.0;
    double combine_s = 0.0;
    double alloc_s = 0.0;
  };
private:
  StepTiming last_timing_;
public:

  CASPT2LinearRM(int max, std::shared_ptr<const MultiTensor> grad)
    : LinearRM<MultiTensor>(max, grad), fused_(fused_linear_rm_enabled() && mpi__->size() == 1) {
    const char* env = std::getenv("BAGEL_CASPT2_SUBSPACE_BATCH");
    const std::string mode = env ? env : "0";
    if (mode != "0" && mode != "1") throw std::runtime_error("BAGEL_CASPT2_SUBSPACE_BATCH must be 0 or 1");
    batch_ = mode == "1";
  }

  bool is_fused_batch() const { return batch_ && fused_; }
  bool has_last_residual_norm() const { return last_res_norm_ >= 0.0; }
  double last_residual_norm() const { return last_res_norm_; }
  const StepTiming& last_step_timing() const { return last_timing_; }

  // Recycle dropped c_ vector for next amplitude buffer (avoids 862 MB alloc + civec copy on !conv iters)
  std::shared_ptr<MultiTensor> take_recycled_or_clone(const MultiTensor& tmpl, bool zero_it = true) {
    if (recycled_c_ && recycled_c_.use_count() == 1) {
      auto out = std::move(recycled_c_);
      if (zero_it)
        parallel_zero_multitensor(*out);
      return out;
    }
    return tmpl.clone();
  }

  // Same as above, cloning c_.front() so non-orthogonal methods (e.g. CASA where c != grad layout)
  // always preserve the amplitude (c_) storage layout.
  std::shared_ptr<MultiTensor> take_recycled_or_clone_c(bool zero_it = true) {
    if (recycled_c_ && recycled_c_.use_count() == 1) {
      auto out = std::move(recycled_c_);
      if (zero_it)
        parallel_zero_multitensor(*out);
      return out;
    }
    return c_.front()->clone();
  }

  std::shared_ptr<MultiTensor> take_recycled_or_empty() {
    if (recycled_c_ && recycled_c_.use_count() == 1)
      return std::move(recycled_c_);
    if (recycled_s_ && recycled_s_.use_count() == 1)
      return std::move(recycled_s_);
    return nullptr;
  }

  bool will_recycle_on_next_step() const { return size_ == max_; }

  template<class Sink>
  void release_all_to(Sink&& sink) {
    if (!c_.empty()) {
      auto it = ++c_.begin();
      while (it != c_.end()) {
        sink(std::move(*it));
        it = c_.erase(it);
      }
    }
    while (!sigma_.empty()) {
      sink(std::move(sigma_.back()));
      sigma_.pop_back();
    }
    if (recycled_c_)
      sink(std::move(recycled_c_));
    if (recycled_s_)
      sink(std::move(recycled_s_));
  }

  // Transfer ownership of c_.front() at the final iteration (zero 862 MB copy!)
  std::shared_ptr<MultiTensor> take_civec() {
    if (!c_.empty() && c_.front().use_count() == 1) {
      auto out = std::const_pointer_cast<MultiTensor>(std::move(c_.front()));
      c_.clear();
      sigma_.clear();
      recycled_c_.reset();
      recycled_s_.reset();
      return out;
    }
    return this->civec();
  }

  template<class Sink>
  std::shared_ptr<MultiTensor> take_civec_and_release(Sink&& sink) {
    std::shared_ptr<MultiTensor> out;
    if (!c_.empty() && c_.front().use_count() == 1) {
      out = std::const_pointer_cast<MultiTensor>(std::move(c_.front()));
      c_.pop_front();
      while (!c_.empty()) {
        sink(std::move(c_.back()));
        c_.pop_back();
      }
      while (!sigma_.empty()) {
        sink(std::move(sigma_.back()));
        sigma_.pop_back();
      }
      if (recycled_c_)
        sink(std::move(recycled_c_));
      if (recycled_s_)
        sink(std::move(recycled_s_));
      return out;
    }
    out = this->civec();
    release_all_to(std::forward<Sink>(sink));
    return out;
  }

  struct OrthoStepResult {
    std::shared_ptr<MultiTensor> residual;
    std::shared_ptr<MultiTensor> next_amp;
    double res_norm = 0.0;
    double next_amp_norm = 0.0;
    bool used_fused = false;
  };

  OrthoStepResult solve_orthogonal_step(
      std::shared_ptr<const MultiTensor> c,
      std::shared_ptr<const MultiTensor> s,
      const DenominatorView* dview,
      const MultiTensor* dmt,
      int istate,
      double shift2,
      bool materialize_residual,
      bool compute_next_amp,
      std::shared_ptr<MultiTensor> next_amp_buf = nullptr,
      std::shared_ptr<MultiTensor> residual_buf = nullptr) {
    OrthoStepResult res;
    last_res_norm_ = -1.0;
    if (!batch_ || !fused_) {
      res.residual = LinearRM<MultiTensor>::compute_residual(std::move(c), std::move(s));
      res.res_norm = res.residual->norm();
      res.used_fused = false;
      return res;
    }
    const size_t next = std::min<size_t>(static_cast<size_t>(size_) + 1, max_);
    const bool safe_columns = next <= (std::vector<double>().max_size() - 1) / 2;
    const size_t columns = safe_columns ? 2 * next + 2 : 1;
    int invalid = !safe_columns
                  || !BatchedSubspaceProducts::compatible(*grad_, *s, columns)
                  || !BatchedSubspaceProducts::compatible_size(*grad_, *c, columns)
                  || (dmt && !BatchedSubspaceProducts::compatible(*grad_, *dmt, 1))
                  || (!c_.empty() && !BatchedSubspaceProducts::compatible(*c_.front(), *c, columns));
    if (mpi__->size() > 1) mpi__->allreduce(&invalid, 1);
    if (invalid) {
      batch_ = false;
      res.residual = LinearRM<MultiTensor>::compute_residual(std::move(c), std::move(s));
      res.res_norm = res.residual->norm();
      res.used_fused = false;
      return res;
    }

    using MatType = Matrix;
    using Clock = std::chrono::steady_clock;
    auto now_s = []() { return std::chrono::duration<double>(Clock::now().time_since_epoch()).count(); };
    last_timing_ = StepTiming{};
    const double ts0 = now_s();
    BatchedSubspaceProducts ops;
    if (size_ == max_) {
      auto cit = ++c_.begin();
      auto sit = ++sigma_.begin();
      if (cit->use_count() == 1)
        recycled_c_ = std::const_pointer_cast<MultiTensor>(*cit);
      if (sit->use_count() == 1)
        recycled_s_ = std::const_pointer_cast<MultiTensor>(*sit);
      c_.erase(cit);
      sigma_.erase(sit);

      MatType trans(size_, size_ - 1);
      trans(0, 0) = 1.0;
      for (int i = 1; i != size_ - 1; ++i)
        trans(i + 1, i) = 1.0;

      mat_->copy_block(0, 0, size_ - 1, size_ - 1, trans % *mat_->get_submatrix(0, 0, size_, size_) * trans);
      overlap_->copy_block(0, 0, size_ - 1, size_ - 1, trans % *overlap_->get_submatrix(0, 0, size_, size_) * trans);
      prod_->copy_block(0, 0, size_ - 1, 1, trans % *prod_->get_submatrix(0, 0, size_, 1));
      --size_;
    }

    std::shared_ptr<MultiTensor> out_next;
    if (compute_next_amp) {
      if (next_amp_buf && next_amp_buf.use_count() == 1 && BatchedSubspaceProducts::compatible(*grad_, *next_amp_buf, 1))
        out_next = std::move(next_amp_buf);
      else if (recycled_c_ && recycled_c_.use_count() == 1)
        out_next = std::move(recycled_c_);
      else if (recycled_s_ && recycled_s_.use_count() == 1)
        out_next = std::move(recycled_s_);
      else
        out_next = grad_->clone();
    }
    std::shared_ptr<MultiTensor> out_r;
    if (materialize_residual) {
      if (residual_buf && residual_buf.use_count() == 1 && BatchedSubspaceProducts::compatible(*grad_, *residual_buf, 1))
        out_r = std::move(residual_buf);
      else if (recycled_s_ && recycled_s_.use_count() == 1)
        out_r = std::move(recycled_s_);
      else if (recycled_c_ && recycled_c_.use_count() == 1)
        out_r = std::move(recycled_c_);
      else
        out_r = grad_->clone();
    }

    c_.push_back(std::move(c));
    sigma_.push_back(std::move(s));
    ++size_;
    const double ts1 = now_s();
    ops.project(c_, sigma_, *grad_, size_ - 1, *mat_, *overlap_, *prod_);
    const double ts2 = now_s();

    std::shared_ptr<MatType> mat = mat_->get_submatrix(0, 0, size_, size_);
    std::shared_ptr<MatType> ov = overlap_->get_submatrix(0, 0, size_, size_);
    std::shared_ptr<MatType> prod = prod_->get_submatrix(0, 0, size_, 1);

    std::shared_ptr<const MatType> ovlp_scr = ov->tildex();
    mat = std::make_shared<MatType>(*ovlp_scr % *mat * *ovlp_scr);
    prod = std::make_shared<MatType>(*ovlp_scr % *prod);

    vec_ = prod->solve(mat, prod->ndim());
    vec_ = std::make_shared<MatType>(*ovlp_scr * *vec_);
    const double ts3 = now_s();

    auto comb = ops.combine_ortho_step(
        c_, sigma_, *grad_, *vec_, dview, dmt, istate, shift2, std::move(out_r), std::move(out_next));
    const double ts4 = now_s();
    {
      MatType trans(size_, size_);
      trans.unit();
      std::copy_n(vec_->element_ptr(0, 0), size_, trans.element_ptr(0, 0));
      mat_->copy_block(0, 0, size_, size_, trans % *mat_->get_submatrix(0, 0, size_, size_) * trans);
      overlap_->copy_block(0, 0, size_, size_, trans % *overlap_->get_submatrix(0, 0, size_, size_) * trans);
      prod_->copy_block(0, 0, size_, 1, trans % *prod_->get_submatrix(0, 0, size_, 1));
    }
    const double ts5 = now_s();
    last_timing_.alloc_s = (ts1 - ts0);
    last_timing_.project_s = (ts2 - ts1);
    last_timing_.small_s = (ts3 - ts2) + (ts5 - ts4);
    last_timing_.combine_s = (ts4 - ts3);
    last_res_norm_ = comb.res_norm;

    res.residual = std::move(comb.residual);
    res.next_amp = std::move(comb.next_amp);
    res.res_norm = comb.res_norm;
    res.next_amp_norm = comb.next_amp_norm;
    res.used_fused = true;
    return res;
  }

  std::shared_ptr<MultiTensor> materialize_current_residual(std::shared_ptr<MultiTensor> buf = nullptr) const {
    BatchedSubspaceProducts ops;
    return ops.materialize_residual(*grad_, *sigma_.front(), std::move(buf));
  }

  std::shared_ptr<MultiTensor> compute_residual(std::shared_ptr<const MultiTensor> c, std::shared_ptr<const MultiTensor> s) {
    last_res_norm_ = -1.0;
    if (!batch_) return LinearRM<MultiTensor>::compute_residual(c,s);
    const size_t next = std::min<size_t>(static_cast<size_t>(size_)+1, max_);
    const bool safe_columns = next <= (std::vector<double>().max_size()-1)/2;
    const size_t columns = safe_columns ? 2*next+1 : 1;
    int invalid = !safe_columns
                  || !BatchedSubspaceProducts::compatible(*grad_, *s, columns)
                  || !BatchedSubspaceProducts::compatible_size(*grad_, *c, columns)
                  || (!c_.empty() && !BatchedSubspaceProducts::compatible(*c_.front(), *c, columns));
    if (mpi__->size() > 1) mpi__->allreduce(&invalid,1);
    if (invalid) {
      batch_ = false;
      return LinearRM<MultiTensor>::compute_residual(c,s);
    }

    if (!fused_) {
      using T = MultiTensor;
      using MatType = Matrix;
      BatchedSubspaceProducts ops;
#include <src/smith/caspt2/subspace_solver.inc>
    }

    // Fused path: recycle dropped subspace vectors, in-place C_opt/S_opt combine, fused grad+s+norm!
    using MatType = Matrix;
    using Clock = std::chrono::steady_clock;
    auto now_s = []() { return std::chrono::duration<double>(Clock::now().time_since_epoch()).count(); };
    last_timing_ = StepTiming{};
    const double ts0 = now_s();
    BatchedSubspaceProducts ops;
    std::shared_ptr<MultiTensor> recycled_out;
    if (size_ == max_) {
      auto cit = ++c_.begin();
      auto sit = ++sigma_.begin();
      if (cit->use_count() == 1)
        recycled_c_ = std::const_pointer_cast<MultiTensor>(*cit);
      if (sit->use_count() == 1)
        recycled_out = std::const_pointer_cast<MultiTensor>(*sit);
      c_.erase(cit);
      sigma_.erase(sit);

      MatType trans(size_, size_ - 1);
      trans(0, 0) = 1.0;
      for (int i = 1; i != size_ - 1; ++i)
        trans(i + 1, i) = 1.0;

      mat_->copy_block(0, 0, size_ - 1, size_ - 1, trans % *mat_->get_submatrix(0, 0, size_, size_) * trans);
      overlap_->copy_block(0, 0, size_ - 1, size_ - 1, trans % *overlap_->get_submatrix(0, 0, size_, size_) * trans);
      prod_->copy_block(0, 0, size_ - 1, 1, trans % *prod_->get_submatrix(0, 0, size_, 1));
      --size_;
    }

    c_.push_back(std::move(c));
    sigma_.push_back(std::move(s));
    ++size_;
    const double ts1 = now_s();
    ops.project(c_, sigma_, *grad_, size_ - 1, *mat_, *overlap_, *prod_);
    const double ts2 = now_s();

    std::shared_ptr<MatType> mat = mat_->get_submatrix(0, 0, size_, size_);
    std::shared_ptr<MatType> ov = overlap_->get_submatrix(0, 0, size_, size_);
    std::shared_ptr<MatType> prod = prod_->get_submatrix(0, 0, size_, 1);

    std::shared_ptr<const MatType> ovlp_scr = ov->tildex();
    mat = std::make_shared<MatType>(*ovlp_scr % *mat * *ovlp_scr);
    prod = std::make_shared<MatType>(*ovlp_scr % *prod);

    vec_ = prod->solve(mat, prod->ndim());
    vec_ = std::make_shared<MatType>(*ovlp_scr * *vec_);
    const double ts3 = now_s();

    auto res_pair = ops.combine_and_residual(c_, sigma_, *grad_, *vec_, std::move(recycled_out));
    const double ts4 = now_s();
    {
      MatType trans(size_, size_);
      trans.unit();
      std::copy_n(vec_->element_ptr(0, 0), size_, trans.element_ptr(0, 0));
      mat_->copy_block(0, 0, size_, size_, trans % *mat_->get_submatrix(0, 0, size_, size_) * trans);
      overlap_->copy_block(0, 0, size_, size_, trans % *overlap_->get_submatrix(0, 0, size_, size_) * trans);
      prod_->copy_block(0, 0, size_, 1, trans % *prod_->get_submatrix(0, 0, size_, 1));
    }
    const double ts5 = now_s();
    last_timing_.alloc_s = (ts1 - ts0);
    last_timing_.project_s = (ts2 - ts1);
    last_timing_.small_s = (ts3 - ts2) + (ts5 - ts4);
    last_timing_.combine_s = (ts4 - ts3);
    last_res_norm_ = res_pair.second;
    return res_pair.first;
  }
};

}
}
}
#endif
