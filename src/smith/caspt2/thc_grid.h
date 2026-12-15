// Exact BAGEL AO grid evaluator + Becke-Gauss-Legendre molecular quadrature grid
// + O(N) Atom-Wise Pivoted-Cholesky ISDF interpolation point selector (nested ordering).
// Lives strictly inside cr_ssf_proto/bagel_cr/ (zero edits to upstream BAGEL or Project 1).
#ifndef CR_SSF_THC_GRID_H
#define CR_SSF_THC_GRID_H

#include <src/wfn/geometry.h>
#include <src/molecule/atom.h>
#include <src/molecule/shell.h>
#include <src/integral/carsphlist.h>
#include <src/mat1e/overlap.h>
#include <src/util/constants.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <vector>

namespace bagel {
namespace cr_thc {

// Mura-Knowles (1996, JCP 104, 9848) radial scale parameter alpha_A (in Bohr)
inline double mura_knowles_alpha(int Z) {
  if (Z <= 2) return 5.0;   // H, He
  if (Z <= 10) return 7.0;  // Li..Ne
  return 7.0;
}

// Compute n-point Gauss-Legendre nodes & weights on [-1, 1] to full IEEE-754 precision.
inline void gauss_legendre(int n, std::vector<double>& x, std::vector<double>& w) {
  x.assign(n, 0.0);
  w.assign(n, 0.0);
  const int m = (n + 1) / 2;
  for (int i = 0; i < m; ++i) {
    double z = std::cos(pi__ * (i + 0.75) / (n + 0.5));
    double pp = 0.0;
    for (int iter = 0; iter < 50; ++iter) {
      double p1 = 1.0, p2 = 0.0;
      for (int j = 1; j <= n; ++j) {
        double p3 = p2;
        p2 = p1;
        p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
      }
      pp = n * (z * p1 - p2) / (z * z - 1.0);
      double dz = p1 / pp;
      z -= dz;
      if (std::abs(dz) < 1e-15) break;
    }
    x[i] = -z;
    x[n - 1 - i] = z;
    double wi = 2.0 / ((1.0 - z * z) * pp * pp);
    w[i] = wi;
    w[n - 1 - i] = wi;
  }
}

// Becke (1988) smooth step function s(mu) with k=3 iterations
inline double becke_step(double mu) {
  double f = mu;
  for (int k = 0; k < 3; ++k) f = 1.5 * f - 0.5 * f * f * f;
  return 0.5 * (1.0 - f);
}

// Evaluate ALL BAGEL AOs (using exact Shell contractions & CarSphList) at a batch of 3D points.
// Output: omega(nbasis, npts) stored column-major: omega[mu + nbasis * g].
inline void eval_bagel_ao_batch(const std::shared_ptr<const Geometry>& geom,
                                const std::vector<std::array<double, 3>>& pts,
                                std::vector<double>& omega,
                                std::vector<double>* spatial = nullptr) {
  static const CarSphList carsphlist;
  const int nbasis = geom->nbasis();
  const size_t npts = pts.size();
  omega.assign(static_cast<size_t>(nbasis) * npts, 0.0);

  // Three consecutive derivative planes in the same AO/point ordering.
  if (spatial) spatial->assign(3*nbasis*npts, 0.0);

  // Flatten shell list with exact basis offsets from geom->offsets()
  struct ShellRec {
    std::shared_ptr<const Shell> sh;
    int offset;
  };
  std::vector<ShellRec> shells;
  const auto& atoms = geom->atoms();
  const auto& offsets = geom->offsets();
  for (size_t ia = 0; ia < atoms.size(); ++ia) {
    if (atoms[ia]->dummy()) continue;
    const auto& ash = atoms[ia]->shells();
    for (size_t is = 0; is < ash.size(); ++is) {
      if (!ash[is]->dummy()) shells.push_back({ash[is], offsets[ia][is]});
    }
  }

#pragma omp parallel for schedule(static)
  for (size_t g = 0; g < npts; ++g) {
    const double gx = pts[g][0], gy = pts[g][1], gz = pts[g][2];
    double* col = omega.data() + g * static_cast<size_t>(nbasis);
    std::vector<double> rad, drad, cart, sph;
    for (const auto& rec : shells) {
      const Shell& sh = *rec.sh;
      const double dx = gx - sh.position(0);
      const double dy = gy - sh.position(1);
      const double dz = gz - sh.position(2);
      const double r2 = dx * dx + dy * dy + dz * dz;

      const int l = sh.angular_number();
      const auto& exps = sh.exponents();
      const auto& contrs = sh.contractions();
      const auto& cranges = sh.contraction_ranges();
      const int ncont = static_cast<int>(contrs.size());
      const int ncart = (l + 1) * (l + 2) / 2;
      const int nsph = 2 * l + 1;

      rad.assign(ncont, 0.0);
      if (spatial) drad.assign(ncont, 0.0);
      bool nonzero = false;
      for (int c = 0; c < ncont; ++c) {
        double sum = 0.0;
        const int lo = cranges[c].first;
        const int hi = cranges[c].second;
        for (int p = lo; p < hi; ++p) {
          const double arg = exps[p] * r2;
          if (arg < 45.0) {
            const double term = contrs[c][p] * std::exp(-arg);
            sum += term;
            if (spatial) drad[c] -= 2.0*exps[p]*term;
          }
        }
        rad[c] = sum;
        if (std::abs(sum) > 1e-18) nonzero = true;
      }
      if (!nonzero) continue;

      // Powers of dx, dy, dz
      std::vector<double> px(l+1), py(l+1), pz(l+1);
      px[0] = py[0] = pz[0] = 1.0;
      for (int k = 1; k <= l; ++k) {
        px[k] = px[k - 1] * dx;
        py[k] = py[k - 1] * dy;
        pz[k] = pz[k - 1] * dz;
      }

      const double delta[3] = {dx,dy,dz};
      cart.resize(ncont*ncart);
      for (int axis=-1; axis < (spatial ? 3 : 0); ++axis) {
        for (int c=0; c<ncont; ++c) {
          int m=0;
          for (int iz=0; iz<=l; ++iz)
            for (int iy=0; iy<=l-iz; ++iy) {
              const int ix=l-iy-iz;
              const double mon=px[ix]*py[iy]*pz[iz];
              double val=rad[c]*mon;
              if (axis >= 0) {
                val=drad[c]*delta[axis]*mon;
                if (axis==0 && ix) val+=rad[c]*ix*px[ix-1]*py[iy]*pz[iz];
                if (axis==1 && iy) val+=rad[c]*iy*px[ix]*py[iy-1]*pz[iz];
                if (axis==2 && iz) val+=rad[c]*iz*px[ix]*py[iy]*pz[iz-1];
              } else {
                // Keep the pivot-selection arithmetic identical to the original evaluator.
                val=rad[c]*px[ix]*py[iy]*pz[iz];
              }
              cart[c*ncart+m++]=val;
            }
        }
        double* dest = (axis < 0 ? col : spatial->data()+(axis*npts+g)*nbasis)+rec.offset;
        if (sh.spherical()) {
          sph.assign(ncont*nsph,0.0);
          carsphlist.carsphfunc_call(static_cast<unsigned int>(l)*ANG_HRR_END,ncont,cart.data(),sph.data());
          std::copy(sph.begin(),sph.end(),dest);
        } else {
          std::copy(cart.begin(),cart.end(),dest);
        }
      }
    }
  }
}

struct ISDFGridResult {
  int nbasis = 0;
  int natoms = 0;
  int nip_max = 0;
  double overlap_max_err = 0.0;
  double overlap_fro_err = 0.0;
  std::vector<int> atom_n_basis;          // [natoms]
  std::vector<int> atom_ip_offset;        // [natoms + 1]
  std::vector<std::array<double, 3>> pts; // [nip_max]
  std::vector<double> weights;            // [nip_max]
  std::vector<double> omega;              // (nbasis, nip_max) col-major: omega[mu + nbasis * K]
};

// Build atom-centered Becke-Gauss-Legendre molecular quadrature grid, verify exact BAGEL AO overlap,
// and run O(N) atom-wise Pivoted-Cholesky ISDF selection returning nested top (c_max * nbasis_A) points per atom!
inline ISDFGridResult build_atomwise_isdf_grid(const std::shared_ptr<const Geometry>& geom,
                                               int c_max_per_ao = 12,
                                               int nr = 50,
                                               int ntheta = 10,
                                               int nphi = 20,
                                               bool verify_overlap = true) {
  ISDFGridResult res;
  res.nbasis = geom->nbasis();
  const auto& atoms_all = geom->atoms();
  std::vector<std::shared_ptr<const Atom>> atoms;
  for (const auto& a : atoms_all)
    if (!a->dummy()) atoms.push_back(a);
  const int nat = static_cast<int>(atoms.size());
  res.natoms = nat;
  res.atom_n_basis.resize(nat, 0);

  // Pairwise internuclear distances
  std::vector<double> rab(nat * nat, 0.0);
  for (int A = 0; A < nat; ++A) {
    res.atom_n_basis[A] = atoms[A]->nbasis();
    for (int B = 0; B < nat; ++B) {
      double dx = atoms[A]->position(0) - atoms[B]->position(0);
      double dy = atoms[A]->position(1) - atoms[B]->position(1);
      double dz = atoms[A]->position(2) - atoms[B]->position(2);
      rab[A * nat + B] = std::sqrt(dx * dx + dy * dy + dz * dz);
    }
  }

  // Gauss-Legendre radial & polar rules
  std::vector<double> xr, wr, xt, wt;
  gauss_legendre(nr, xr, wr);
  gauss_legendre(ntheta, xt, wt);
  const double dphi = 2.0 * pi__ / nphi;

  // Angular unit vectors and weights on S^2
  struct AngPt { double ux, uy, uz, w; };
  std::vector<AngPt> ang_pts;
  ang_pts.reserve(ntheta * nphi);
  for (int it = 0; it < ntheta; ++it) {
    const double ct = xt[it];
    const double st = std::sqrt(std::max(0.0, 1.0 - ct * ct));
    for (int ip = 0; ip < nphi; ++ip) {
      const double phi = (ip + 0.5) * dphi;
      ang_pts.push_back({st * std::cos(phi), st * std::sin(phi), ct, wt[it] * dphi});
    }
  }

  // Optional overlap verification accumulator
  std::vector<double> S_num;
  if (verify_overlap) S_num.assign(static_cast<size_t>(res.nbasis) * res.nbasis, 0.0);

  res.atom_ip_offset.push_back(0);
  const int nb = res.nbasis;

  for (int A = 0; A < nat; ++A) {
    const double alpha_mk = mura_knowles_alpha(atoms[A]->atom_number());
    const auto posA = atoms[A]->position();

    // Generate raw atom-A Mura-Knowles + Gauss-Legendre-Becke grid points
    std::vector<std::array<double, 3>> raw_pts;
    std::vector<double> raw_w;
    raw_pts.reserve(nr * ang_pts.size());
    raw_w.reserve(nr * ang_pts.size());

    for (int ir = 0; ir < nr; ++ir) {
      // Mura-Knowles radial mapping: x = (1+u)/2 in (0,1), r = -alpha * ln(1 - x^3), dr/dx = 3*alpha*x^2/(1-x^3)
      const double x = 0.5 * (1.0 + xr[ir]);
      const double omx3 = 1.0 - x * x * x;
      if (omx3 < 1e-14) continue;
      const double r = -alpha_mk * std::log(omx3);
      if (r > 28.0) continue;
      const double dr_dx = 3.0 * alpha_mk * x * x / omx3;
      const double r2_w = r * r * dr_dx * (0.5 * wr[ir]);

      for (const auto& ap : ang_pts) {
        const double px = posA[0] + r * ap.ux;
        const double py = posA[1] + r * ap.uy;
        const double pz = posA[2] + r * ap.uz;

        // Becke nuclear partition weight w_A(r)
        double pA = 1.0;
        double psum = 0.0;
        std::vector<double> dist(nat);
        for (int B = 0; B < nat; ++B) {
          double dx = px - atoms[B]->position(0);
          double dy = py - atoms[B]->position(1);
          double dz = pz - atoms[B]->position(2);
          dist[B] = std::sqrt(dx * dx + dy * dy + dz * dz);
        }
        for (int B = 0; B < nat; ++B) {
          double pB = 1.0;
          for (int C = 0; C < nat; ++C) {
            if (C == B) continue;
            double mu = (dist[B] - dist[C]) / rab[B * nat + C];
            pB *= becke_step(mu);
            if (pB < 1e-16) { pB = 0.0; break; }
          }
          if (B == A) pA = pB;
          psum += pB;
        }
        const double w_becke = (psum > 1e-30) ? (pA / psum) : 0.0;
        const double w_tot = w_becke * r2_w * ap.w;
        if (w_tot > 1e-24) {
          raw_pts.push_back({px, py, pz});
          raw_w.push_back(w_tot);
        }
      }
    }

    // Evaluate all BAGEL AOs on atom A's grid points
    std::vector<double> omA;
    eval_bagel_ao_batch(geom, raw_pts, omA);
    const size_t ng = raw_pts.size();

    if (verify_overlap) {
      // Accumulate S_num += Omega * diag(w) * Omega^T
#pragma omp parallel for schedule(static)
      for (int nu = 0; nu < nb; ++nu) {
        for (int mu = 0; mu <= nu; ++mu) {
          double acc = 0.0;
          for (size_t g = 0; g < ng; ++g) {
            acc += raw_w[g] * omA[mu + g * nb] * omA[nu + g * nb];
          }
          S_num[mu + nu * nb] += acc;
        }
      }
    }

    // Filter to significant points where sum_mu omega_mu(r)^2 * w > 1e-14
    std::vector<size_t> sig_idx;
    sig_idx.reserve(ng);
    std::vector<double> diag_gram;
    diag_gram.reserve(ng);
    for (size_t g = 0; g < ng; ++g) {
      const double* col = omA.data() + g * nb;
      double s2 = 0.0;
      for (int mu = 0; mu < nb; ++mu) s2 += col[mu] * col[mu];
      const double dval = raw_w[g] * s2 * s2; // G_{gg} = w_g * (sum_mu omega_mu(r_g)^2)^2
      if (dval > 1e-16) {
        sig_idx.push_back(g);
        diag_gram.push_back(dval);
      }
    }

    // On-the-fly Atom-Wise Pivoted Cholesky ISDF on G_{gg'} = sqrt(w_g w_{g'}) * (omega_g^T omega_{g'})^2!
    // Mathematically identical to local QRCP on weighted AO pair density sqrt(w_g) omega_mu(r_g) omega_nu(r_g),
    // strictly O(N) across the molecule, deterministic, and produces a NESTED prefix pivot ordering!
    const size_t ns = sig_idx.size();
    const int n_pick = std::min(static_cast<int>(ns), std::max(1, c_max_per_ao * res.atom_n_basis[A]));
    std::vector<double> L(static_cast<size_t>(n_pick) * ns, 0.0); // row-major: L[k * ns + i]
    std::vector<double> diag = diag_gram;
    std::vector<char> used(ns, 0);
    std::vector<int> pivots;
    pivots.reserve(n_pick);

    for (int k = 0; k < n_pick; ++k) {
      // First maximum in the fixed candidate order breaks exact ties.
      // Near ties can exchange symmetry partners under displacement.
      // Use cr_fit_io="pivots" for an atom-relative smooth branch.
      int best = -1;
      double best_d = -1.0;
      for (size_t i = 0; i < ns; ++i) {
        if (!used[i] && diag[i] > best_d) {
          best_d = diag[i];
          best = static_cast<int>(i);
        }
      }
      if (best < 0 || best_d <= 1e-18) break;
      used[best] = 1;
      pivots.push_back(best);
      const double inv_sqrt = 1.0 / std::sqrt(best_d);
      const size_t gp = sig_idx[best];
      const double wp_sqrt = std::sqrt(raw_w[gp]);
      const double* col_p = omA.data() + gp * nb;

      double* Lk = L.data() + static_cast<size_t>(k) * ns;
#pragma omp parallel for schedule(static)
      for (size_t i = 0; i < ns; ++i) {
        if (used[i]) {
          Lk[i] = 0.0;
          continue;
        }
        const size_t gi = sig_idx[i];
        const double* col_i = omA.data() + gi * nb;
        double dot = 0.0;
        for (int mu = 0; mu < nb; ++mu) dot += col_p[mu] * col_i[mu];
        double g_val = wp_sqrt * std::sqrt(raw_w[gi]) * (dot * dot);
        for (int j = 0; j < k; ++j) {
          g_val -= L[static_cast<size_t>(j) * ns + best] * L[static_cast<size_t>(j) * ns + i];
        }
        const double l_val = g_val * inv_sqrt;
        Lk[i] = l_val;
        diag[i] = std::max(0.0, diag[i] - l_val * l_val);
      }
      Lk[best] = std::sqrt(best_d);
      diag[best] = 0.0;
    }

    // Store atom A's nested pivots
    for (int piv : pivots) {
      const size_t g = sig_idx[piv];
      res.pts.push_back(raw_pts[g]);
      res.weights.push_back(raw_w[g]);
      const double* col = omA.data() + g * nb;
      res.omega.insert(res.omega.end(), col, col + nb);
    }
    res.atom_ip_offset.push_back(static_cast<int>(res.pts.size()));
  }
  res.nip_max = static_cast<int>(res.pts.size());

  if (verify_overlap) {
    for (int nu = 0; nu < nb; ++nu)
      for (int mu = 0; mu < nu; ++mu)
        S_num[nu + mu * nb] = S_num[mu + nu * nb];
    Overlap ov(geom);
    double max_err = 0.0, fro2 = 0.0;
    for (int nu = 0; nu < nb; ++nu) {
      for (int mu = 0; mu < nb; ++mu) {
        double diff = S_num[mu + nu * nb] - ov.element(mu, nu);
        max_err = std::max(max_err, std::abs(diff));
        fro2 += diff * diff;
      }
    }
    res.overlap_max_err = max_err;
    res.overlap_fro_err = std::sqrt(fro2);
  }
  return res;
}

}  // namespace cr_thc
}  // namespace bagel

#endif  // CR_SSF_THC_GRID_H
