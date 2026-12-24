//
// BAGEL - Brilliantly Advanced General Electronic Structure Library
// Filename: fock.cc (casscf_opt override: optional PackedWhitenedDF Fock<1> fast path)
// Copyright (C) 2014 Quantum Simulation Technologies, Inc.
//

#include <src/scf/hf/fock.h>
#include <src/casopt/context.h>
#include <src/casopt/df_store.h>
#include <src/df/ao_panels.h>
#include <src/util/f77.h>
#include <src/util/parallel/xms_memory_budget.h>
#include <src/util/parallel/xms_memory_plan.h>
#include <vector>

using namespace std;
using namespace bagel;

namespace {
// Build whitened DFHalfDist directly via PanelDF::half_batch(..., apply_j=true)
// when df is a PanelDF (eliminating the duplicate unwhitened halfbj buffer:
// -11.74 GiB in RHF/CASSCF and -20.0 GiB in SCF startup on 2TPE aug-cc-pVDZ),
// and release halfbj immediately on resident DFDist.
shared_ptr<DFHalfDist> build_whitened_half_fock(const shared_ptr<const DFDist>& df, const MatView& ocoeff) {
  if (const auto* panels = dynamic_cast<const xms_memory::PanelDF*>(df.get())) {
    Matrix oc(ocoeff);
    const size_t q = panels->naux();
    const size_t n = panels->nbasis0();
    const size_t k = oc.mdim();
    auto out = make_shared<DFHalfDist>(df, static_cast<int>(k));
    auto blk = make_shared<DFBlock>(panels->aux_dist(), panels->aux_dist(), q, k, n, 0, 0, 0);
    panels->half_batch(oc.data(), n, k, blk->data(), /*apply_j=*/true);
    out->add_block(blk);
    return out;
  }
  shared_ptr<DFHalfDist> halfbj = df->compute_half_transform(ocoeff);
  shared_ptr<DFHalfDist> half = halfbj->apply_J();
  halfbj.reset();
  return half;
}
} // namespace


// Non-DF Fock matrix, standard basis
template <>
void Fock<0>::fock_two_electron_part(shared_ptr<const Matrix> den) {
  const vector<shared_ptr<const Atom>> atoms = geom_->atoms();
  vector<shared_ptr<const Shell>> basis;
  vector<int> offset;
  int cnt = 0;
  for (auto aiter = atoms.begin(); aiter != atoms.end(); ++aiter, ++cnt) {
    const vector<shared_ptr<const Shell>> tmp = (*aiter)->shells();
    basis.insert(basis.end(), tmp.begin(), tmp.end());
    const vector<int> tmpoff = geom_->offset(cnt);
    offset.insert(offset.end(), tmpoff.begin(), tmpoff.end());
  }

  const int shift = sizeof(int) * 4;
  const int size = basis.size();

  const double* density_data = density_->data();

  vector<double> max_density_change(size * size);
  for (int i = 0; i != size; ++i) {
    const int ioffset = offset[i];
    const int isize = basis[i]->nbasis();
    for (int j = i; j != size; ++j) {
      const int joffset = offset[j];
      const int jsize = basis[j]->nbasis();

      double cmax = 0.0;
      for (int ii = ioffset; ii != ioffset + isize; ++ii) {
        const int iin = ii * ndim();
        for (int jj = joffset; jj != joffset + jsize; ++jj) {
          cmax = max(cmax, fabs(density_data[iin + jj]));
        }
      }
      const int ij = i * size + j;
      const int ji = j * size + i;
      max_density_change[ij] = cmax;
      max_density_change[ji] = cmax;
    }
  }

  for (int i0 = 0; i0 != size; ++i0) {
    const shared_ptr<const Shell> b0 = basis[i0];
    const int b0offset = offset[i0];
    const int b0size = b0->nbasis();
    for (int i1 = i0; i1 != size; ++i1) {
      const unsigned int i01 = i0 * size + i1;
      const shared_ptr<const Shell> b1 = basis[i1];
      const int b1offset = offset[i1];
      const int b1size = b1->nbasis();
      const double density_change_01 = max_density_change[i01] * 4.0;

      for (int i2 = i0; i2 != size; ++i2) {
        const shared_ptr<const Shell> b2 = basis[i2];
        const int b2offset = offset[i2];
        const int b2size = b2->nbasis();
        const double density_change_02 = max_density_change[i0 * size + i2];
        const double density_change_12 = max_density_change[i1 * size + i2];

        for (int i3 = i2; i3 != size; ++i3) {
          const unsigned int i23 = i2 * size + i3;
          if (i23 < i01) continue;
          const double density_change_23 = max_density_change[i2 * size + i3] * 4.0;
          const double density_change_03 = max_density_change[i0 * size + i2];
          const double density_change_13 = max_density_change[i0 * size + i2];
          const bool eqli01i23 = (i01 == i23);
          const shared_ptr<const Shell> b3 = basis[i3];
          const int b3offset = offset[i3];
          const int b3size = b3->nbasis();

          const double mulfactor = max(max(max(density_change_01, density_change_02),
                                           max(density_change_12, density_change_23)),
                                           max(density_change_03, density_change_13));
          const double integral_bound = mulfactor * schwarz_[i01] * schwarz_[i23];
          const bool skip_schwarz = integral_bound < schwarz_thresh_;
          if (skip_schwarz) continue;

          array<shared_ptr<const Shell>, 4> input = {{b3, b2, b1, b0}};
#ifdef LIBINT_INTERFACE
          Libint eribatch(input);
#else
          ERIBatch eribatch(input, mulfactor);
#endif
          eribatch.compute();
          const double* eridata = eribatch.data();
          for (int j0 = b0offset; j0 != b0offset + b0size; ++j0) {
            const int j0n = j0 * ndim();
            for (int j1 = b1offset; j1 != b1offset + b1size; ++j1) {
              const unsigned int nj01 = (j0 << shift) + j1;
              const bool skipj0j1 = (j0 > j1);
              if (skipj0j1) {
                eridata += b2size * b3size;
                continue;
              }
              const bool eqlj0j1 = (j0 == j1);
              const double scal01 = (eqlj0j1 ? 0.5 : 1.0);
              const int j1n = j1 * ndim();
              for (int j2 = b2offset; j2 != b2offset + b2size; ++j2) {
                const int maxj1j2 = max(j1, j2);
                const int minj1j2 = min(j1, j2);
                const int maxj0j2 = max(j0, j2);
                const int minj0j2 = min(j0, j2);
                const int j2n = j2 * ndim();
                for (int j3 = b3offset; j3 != b3offset + b3size; ++j3, ++eridata) {
                  const bool skipj2j3 = (j2 > j3);
                  const unsigned int nj23 = (j2 << shift) + j3;
                  const bool skipj01j23 = (nj01 > nj23) && eqli01i23;
                  if (skipj2j3 || skipj01j23) continue;
                  const int maxj1j3 = max(j1, j3);
                  const int minj1j3 = min(j1, j3);
                  double intval = *eridata * scal01 * (j2 == j3 ? 0.5 : 1.0) * (nj01 == nj23 ? 0.25 : 0.5);
                  const double intval4 = 4.0 * intval;
                  element(j1, j0) += density_data[j2n + j3] * intval4;
                  element(j3, j2) += density_data[j0n + j1] * intval4;
                  element(j3, j0) -= density_data[j1n + j2] * intval;
                  element(maxj1j2, minj1j2) -= density_data[j0n + j3] * intval;
                  element(maxj0j2, minj0j2) -= density_data[j1n + j3] * intval;
                  element(maxj1j3, minj1j3) -= density_data[j0n + j2] * intval;
                }
              }
            }
          }
        }
      }
    }
  }
  for (int i = 0; i != ndim(); ++i) element(i, i) *= 2.0;
  fill_upper();
}


template<int DF>
void Fock<DF>::fock_two_electron_part(shared_ptr<const Matrix> den_ex) {
  static_assert(DF == 1, "Wrong Fock matrix implementation is being compiled.");
  shared_ptr<const DFDist> df = geom_->df();
  assert(ndim() == df->nbasis0());
  Timer pdebug(3);

  shared_ptr<Matrix> coeff = den_ex->copy();
  *coeff *= -1.0;
  int nocc = 0;
  {
    VectorB vec(ndim());
    coeff->diagonalize(vec);
    for (int i = 0; i != ndim(); ++i) {
      if (vec[i] < -1.0e-8) {
        ++nocc;
        const double fac = std::sqrt(-vec(i));
        for_each(coeff->element_ptr(0, i), coeff->element_ptr(0, i + 1), [&fac](double& v) { v *= fac; });
      } else {
        break;
      }
    }
  }
  if (nocc == 0) return;

  // The exchange density may differ from the Coulomb density. Only use
  // its retained eigenvectors for K, keeping the original J contraction.
  const auto* panels = dynamic_cast<const xms_memory::PanelDF*>(df.get());
  if (panels && density_ && panels->try_add_cached_fock(coeff->data(), nocc, 0.5, 1.0,
                                                        this->data(), nullptr, density_->data()))
    return;
  shared_ptr<DFHalfDist> half = build_whitened_half_fock(df, coeff->slice(0, nocc));
  *this += *half->form_2index(half, -0.5);
  half.reset();
  *this += *df->compute_Jop(density_);
}


namespace {
// The block owns its reservation, including when a consumer retains a
// reference beyond the lifetime of the Fock or the active-space integrals.
struct SavedHalf {
  shared_ptr<xms_memory::Workspace> charge;
  shared_ptr<DFBlock> block;

  SavedHalf(const xms_memory::PanelDF& panels, size_t cols) {
    if (!cols) return;
    const size_t q = panels.naux(), n = panels.nbasis0();
    charge = make_shared<xms_memory::Workspace>(xms_memory::sizing::fp64({q, cols, n}));
    block = shared_ptr<DFBlock>(new DFBlock(panels.aux_dist(), panels.aux_dist(), q, cols, n, 0, 0, 0),
                                [owner=charge](DFBlock* b) { delete b; });
  }
  double* data() const { return block ? block->data() : nullptr; }
  shared_ptr<DFHalfDist> finish(const shared_ptr<const DFDist>& df) const {
    charge->materialized();
    auto h = make_shared<DFHalfDist>(df, static_cast<int>(block->b1size()));
    h->add_block(block);
    return h;
  }
};
}

template<int DF>
bool Fock<DF>::cached_fock(const MatView coeff, size_t closed, double scale_ex, double scale_coulomb,
                           shared_ptr<DFHalfDist>* active) {
  const auto df = geom_->df();
  const auto* panels = dynamic_cast<const xms_memory::PanelDF*>(df.get());
  if (!panels || !panels->has_q_cache()) return false;
  const size_t q = panels->naux(), n = panels->nbasis0(), cols = coeff.extent(1);
  if (coeff.extent(0) != n || !closed || closed > cols || cols > xms_memory::sizing::lp64/q ||
      cols > xms_memory::sizing::lp64/n || (cols > closed) != bool(active)) return false;
  const Matrix oc(coeff);
  SavedHalf core(*panels, store_half_ ? closed : 0), extra(*panels, cols-closed);
  if (!panels->try_add_cached_fock(oc.data(), closed, scale_ex, scale_coulomb, this->data(),
                                    core.data(), nullptr, cols-closed, extra.data())) return false;
  if (store_half_) half_ = core.finish(df);
  if (active) *active = extra.finish(df);
  return true;
}


template<int DF>
void Fock<DF>::fock_two_electron_part_with_coeff(const MatView ocoeff, const bool rhf, const double scale_exchange, const double scale_coulomb) {
  if (DF == 0) throw logic_error("Fock<DF>::fock_two_electron_part_with_coeff() is only for DF cases");

  Timer pdebug(3);
  shared_ptr<const DFDist> df = geom_->df();

  if (rhf && scale_exchange != 0.0 &&
      cached_fock(ocoeff, ocoeff.extent(1), scale_exchange, scale_coulomb, nullptr))
    return;

  // Fast exact path using geometry-lifetime PackedWhitenedDF (eliminates 237.7 GF apply_J per macro!)
  if (scale_exchange != 0.0 && rhf && mpi__->size() == 1 && df && df->block().size() == 1) {
    const casopt::PackedWhitenedDF* pdf = casopt::active_packed_df();
    if (pdf && pdf->ready && pdf->owner_df == df.get()) {
      const Matrix oc(ocoeff);
      const int n = oc.ndim();
      const int nocc = oc.mdim();
      const int q = pdf->q;
      if (n == pdf->n && nocc > 0) {
        const auto& cfg = casopt::active_config();
        auto src_blk = df->block(0);
        auto half = make_shared<DFHalfDist>(df, nocc);
        auto blk = make_shared<DFBlock>(src_blk->adist_now(), src_blk->adist_now(),
                                        q, nocc, n,
                                        static_cast<int>(src_blk->astart()), 0, 0,
                                        src_blk->averaged());
        pdf->half_transform(oc.data(), n, nocc, cfg.df_aux_tile, blk->data());
        half->add_block(blk);

        // Exchange: -scale_exchange * L_C^T * L_C
        const int qocc = q * nocc;
        dgemm_("T", "N", n, n, qocc, -1.0 * scale_exchange, blk->data(), qocc, blk->data(), qocc, 1.0, this->data(), n);

        // Coulomb (RHF): 2 * scale_coulomb * sum_Q L_tri(Q, mu, nu) * [sum_{i,alpha} L_C(Q, i, alpha) * oc(alpha, i)]
        if (scale_coulomb != 0.0) {
          vector<double> oc_T(static_cast<size_t>(nocc) * static_cast<size_t>(n));
          const double fac = 2.0 * scale_coulomb;
          for (int mu = 0; mu < n; ++mu)
            for (int i = 0; i < nocc; ++i)
              oc_T[i + static_cast<size_t>(nocc) * mu] = fac * oc(mu, i);
          vector<double> rho(static_cast<size_t>(q), 0.0);
          dgemv_("N", q, nocc * n, 1.0, blk->data(), q, oc_T.data(), 1, 0.0, rho.data(), 1);
          vector<double> J_ao(static_cast<size_t>(n) * static_cast<size_t>(n));
          pdf->contract_sources_white(rho.data(), 1, cfg.df_pair_tile, J_ao.data());
          daxpy_(n * n, 1.0, J_ao.data(), 1, this->data(), 1);
        }
        if (store_half_)
          half_ = half;
        return;
      }
    }
  }

  if (scale_exchange != 0.0) {
    shared_ptr<DFHalfDist> half = build_whitened_half_fock(df, ocoeff);
    pdebug.tick_print("First index transform + metric");

    *this += *half->form_2index(half, -1.0 * scale_exchange);
    pdebug.tick_print("Exchange build");

    if (rhf) {
      Matrix oc(ocoeff);
      auto coeff = make_shared<const Matrix>(*oc.transpose() * (2.0 * scale_coulomb));
      if (const auto* panels = dynamic_cast<const xms_memory::PanelDF*>(df.get())) {
        // The half is already whitened. Apply the remaining W in exactly
        // the same auxiliary basis before contracting with raw AO panels.
        auto rho = half->compute_cd(coeff, df->data2(), 0);
        if (!panels->whiten_reference(rho->data(), 1)) *rho = *df->data2() * *rho;
        *this += *df->compute_Jop_from_cd(rho);
      } else {
        *this += *df->compute_Jop(half, coeff, true);
      }
    } else {
      if (!store_half_) half.reset();
      shared_ptr<Matrix> jop = df->compute_Jop(density_);
      if (scale_coulomb != 1.0)
        jop->scale(scale_coulomb);
      *this += *jop;
    }
    if (store_half_)
      half_ = half;
  } else {
    shared_ptr<Matrix> jop = df->compute_Jop(density_);
    if (scale_coulomb != 1.0)
      jop->scale(scale_coulomb);
    *this += *jop;
  }
  pdebug.tick_print("Coulomb build");
}


template class bagel::Fock<0>;
template class bagel::Fock<1>;

BOOST_CLASS_EXPORT_IMPLEMENT(bagel::Fock<0>)
BOOST_CLASS_EXPORT_IMPLEMENT(bagel::Fock<1>)
