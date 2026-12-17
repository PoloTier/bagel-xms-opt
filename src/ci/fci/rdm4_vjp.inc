#include <src/ci/fci/rdm4_memory_dispatch.h>
#include <src/ci/fci/csf_double_plan.h>
#include <src/ci/fci/csf_rdm4.h>
#include <src/ci/fci/native_csf/csf_ci_kernel.h>
#include <src/util/parallel/thread_budget.h>

namespace {

void clear_rdm4_rows(double* e, const int rows, const size_t columns) {
#ifdef _OPENMP
  const int nth = ::bagel::thread_budget::worker_threads();
  #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && size_t(rows)*columns >= 16384)
#endif
  for (int row=0; row<rows; ++row)
    for (size_t column=0; column<columns; ++column)
      e[row+column*rows] = 0.0;
}

// Transpose expand_gram's bra pair reversals and the aliasing of two equal normal-ordered excitations.
void pack_rdm4_vjp_weight(const RDM<3>& weight, Matrix& packed) {
  const int n = weight.norb(), p = n*n;
  vector<size_t> reversed(p);
  for (int q = 0; q < p; ++q) reversed[q] = q/n + n*(q%n);
#ifdef _OPENMP
  const int nth = ::bagel::thread_budget::worker_threads();
  #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && p >= 32)
#endif
  for (int c = 0; c < p; ++c) {
    const double* w = weight.data() + size_t(c)*p*p;
    double* out = packed.element_ptr(0,c);
    size_t col = 0;
    for (int i = 0; i < p; ++i) {
      const size_t a = reversed[i];
      out[col++] = w[a+p*a];
      for (int j = i+1; j < p; ++j) {
        const size_t b = reversed[j];
        out[col++] = w[a+p*b] + w[b+p*a];
      }
    }
  }
}

// G_q += sum_{I,c} T_{I,c} E_{I,{c,q}}. The two off-diagonal dot products share each read of E.
// Store scalar partials at unique (c,q) addresses so their summation order is independent of thread count.
void add_rdm4_vjp_slab(const double* e, const double* projected, const int rows, Matrix& dots, RDM<1>& out) {
  const int p = dots.ndim();
  const size_t stride = rows;
#ifdef _OPENMP
  const int nth = ::bagel::thread_budget::worker_threads();
  const bool do_par = (nth > 1 && size_t(rows)*p >= 16384);
  #pragma omp parallel num_threads(nth) proc_bind(close) if (do_par)
  {
    ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(do_par ? 1 : 0);
    #pragma omp for schedule(dynamic,1)
#endif
  for (int i = 0; i < p; ++i) {
    const double* ti = projected + stride*i;
    size_t col = pair_row(i,p);
    dots(i,i) = blas::dot_product(e + stride*col++, rows, ti);
    for (int j = i+1; j < p; ++j,++col) {
      const double* ej = e + stride*col;
      const double* tj = projected + stride*j;
      double to_i = 0.0, to_j = 0.0;
#ifdef _OPENMP
      #pragma omp simd reduction(+:to_i,to_j)
#endif
      for (int d = 0; d < rows; ++d) {
        to_i += ej[d]*tj[d];
        to_j += ej[d]*ti[d];
      }
      dots(j,i) = to_i;
      dots(i,j) = to_j;
    }
  }
#ifdef _OPENMP
  }
#endif
  for (int q = 0; q < p; ++q) {
    const double* column = dots.element_ptr(0,q);
    out.data()[q] += accumulate(column, column+p, 0.0);
  }
}

// Contract identical contiguous layouts over all axes except one. Gather the free axis into
// columns so one GEMM handles all signed output entries. The two packing buffers share 64 MiB.
void subtract_rdm4_axis_product(const double* lhs, const double* rhs, const int n,
                                const size_t inner, const size_t groups, RDM<1>& out) {
  const size_t budget = 64ull*1024*1024/(2*sizeof(double));
  const size_t limit = numeric_limits<int>::max();
  const size_t panel = max<size_t>(1,min(budget/(inner*n),limit/inner));
  for (size_t start = 0; start < groups; start += panel) {
    const size_t len = min(panel,groups-start);
    const int rows = inner*len;
    Matrix left(rows,n,true), right(rows,n,true);
#ifdef _OPENMP
    const int nth = ::bagel::thread_budget::worker_threads();
    #pragma omp parallel for schedule(static) num_threads(nth) proc_bind(close) if (nth > 1 && size_t(rows)*n >= 32768)
#endif
    for (int col = 0; col < n; ++col) {
      double* lcol = left.element_ptr(0,col);
      double* rcol = right.element_ptr(0,col);
      for (size_t g = 0; g < len; ++g) {
        const size_t source = inner*((start+g)*n+col);
        copy_n(lhs+source,inner,lcol+inner*g);
        copy_n(rhs+source,inner,rcol+inner*g);
      }
    }
    dgemm_("T","N",n,n,rows,-1.0,left.data(),rows,right.data(),rows,1.0,out.data(),n);
  }
}

// Six negative adjoints of the normal-order updates in FCI::rdm34(). Common Kronecker traces are
// formed once. middle[a,i,b,k] = sum_j W[a,i,b,j,j,k], crossed[a,k,b,j] = sum_i W[a,i,b,j,i,k].
void subtract_rdm4_normal_order(const RDM<3>& w, const RDM<2>& r2, const RDM<3>& r3, RDM<1>& out) {
  const int n = w.norb(), p = n*n, n3 = p*n;
  const size_t n4 = size_t(p)*p;
  RDM<2> middle(n), crossed(n);
#ifdef _OPENMP
  const int nth_tr = ::bagel::thread_budget::worker_threads();
  const bool do_par_tr = (nth_tr > 1 && n >= 6);
  #pragma omp parallel num_threads(nth_tr) proc_bind(close) if (do_par_tr)
  {
    ::bagel::thread_budget::ScopedMklLocalThreads mkl_one(do_par_tr ? 1 : 0);
    #pragma omp for schedule(static)
#endif
  for (int k = 0; k < n; ++k) {
    for (int j = 0; j < n; ++j) {
      blas::ax_plus_y_n(1.0, w.element_ptr(0,0,0,j,j,k), n3, middle.element_ptr(0,0,0,k));
      for (int b = 0; b < n; ++b)
        for (int i = 0; i < n; ++i)
          blas::ax_plus_y_n(1.0, w.element_ptr(0,i,b,j,i,k), n, crossed.element_ptr(0,k,b,j));
    }
  }
#ifdef _OPENMP
  }
#endif

  // Terms 2 and 6 leave free the fourth and second indices of the two six-index operands.
  subtract_rdm4_axis_product(w.data(),r3.data(),n,n3,p,out);
  subtract_rdm4_axis_product(w.data(),r3.data(),n,n,n4,out);
  // Term 3 is the free last index of crossed and r2. Term 4 is the free second index of middle and r2.
  dgemm_("T","N",n,n,n3,-1.0,crossed.data(),n3,r2.data(),n3,1.0,out.data(),n);
  subtract_rdm4_axis_product(middle.data(),r2.data(),n,n,p,out);

  // Terms 1 and 5 share the final free pair of r3.
  middle += crossed;
#ifdef _OPENMP
  const int nth_dot = ::bagel::thread_budget::worker_threads();
  #pragma omp parallel for schedule(static) num_threads(nth_dot) proc_bind(close) if (nth_dot > 1 && n >= 6)
#endif
  for (int q = 0; q < p; ++q) {
    const double* x = middle.data();
    const double* y = r3.data()+n4*q;
    double dot = 0.0;
#ifdef _OPENMP
    #pragma omp simd reduction(+:dot)
#endif
    for (size_t i = 0; i < n4; ++i) dot += x[i]*y[i];
    out.data()[q] -= dot;
  }
}

} // namespace

shared_ptr<RDM<1>> bagel::rdm4_vjp(const shared_ptr<const Dvec>& ci, int state,
                                   const RDM<3>& weight, const RDM<2>& rdm2, const RDM<3>& rdm3) {
  if (!ci || state < 0 || size_t(state) >= ci->ij())
    throw invalid_argument("rdm4_vjp requires CI coefficients for the requested state");
  const auto det = ci->det();
  const int n = det->norb();
  if (n <= 0 || det->size() == 0 || n != weight.norb() || n != rdm2.norb() || n != rdm3.norb())
    throw invalid_argument("rdm4_vjp requires matching nonempty active spaces");
  const size_t p = size_t(n)*n, blas_limit = numeric_limits<int>::max();
  if (p > blas_limit || p*(p+1)/2 > blas_limit)
    throw length_error("rdm4_vjp orbital pair dimension exceeds LP64 BLAS");
  const size_t h = p*(p+1)/2, ndet = det->size();
  const int requested_rows = bagel::smith_opt::active_config().rdm4_slab_rows;
  auto out = make_shared<RDM<1>>(n);
  const char* selected_name;
  size_t selected_rows;
  {
    const size_t ranks = mpi__->size(), rank = mpi__->rank();
    const double* state_ci = ci->data(state)->data();
    const auto* native=native_csf::current();
    const std::string& cfg_path = bagel::smith_opt::active_config().rdm4_csf_table;
    const char* path = native ? native->table_path.c_str()
        : (cfg_path.empty() ? nullptr : cfg_path.c_str());
    int selected = path && *path ? 1 : 0;
    if (ranks>1) mpi__->allreduce(&selected,1);
    if (selected && size_t(selected)!=ranks)
      throw invalid_argument("BAGEL_RDM4_CSF_TABLE must be set consistently on all ranks");

    shared_ptr<const csf_rdm4::Table> csf;
    shared_ptr<const csf_rdm4::StateRdmCache> rdm_cache;
    vector<double> csf_first, csf_first_T;
    const double* csf_first_ptr = nullptr;
    unique_ptr<Dvec> first;
    if (selected) {
      string error;
      try {
        csf = csf_rdm4::load(path,n,det->nelea(),det->neleb(),ndet);
      } catch (const exception& e) {
        error = e.what();
      }
      int failed = !error.empty();
      if (ranks>1) mpi__->allreduce(&failed,1);
      if (failed) throw runtime_error(error.empty() ? "failed to load the CSF table on another MPI rank" : error);
      if (ranks == 1)
        rdm_cache = csf_ci::StateRdmCacheRegistry::instance().lookup(ci, nullptr);
      const bool use_rdm_cache = (ranks == 1) && rdm_cache && rdm_cache->table == csf &&
          rdm_cache->rows == csf->ncsf() && rdm_cache->n == static_cast<size_t>(n) &&
          rdm_cache->p == p && state >= 0 && state < rdm_cache->nstates;
      vector<double> state_csf;
      double residual=0.0;
      int fallback = 0;
      if (native && use_rdm_cache) {
        csf_first_ptr = rdm_cache->d_ptr(state);
      } else {
        if (native) {
          state_csf.resize(csf->ncsf());
          csf->compress(state_ci,state_csf.data());
        } else residual=csf->project(state_ci,state_csf);
        fallback = !(residual <= 1.e-8);
        if (ranks>1) mpi__->allreduce(&fallback,1);
        if (fallback) {
          if (rank==0) std::fprintf(stdout,"RDM4 determinant fallback: state=%d projection_residual=%.9g\n",state,residual);
          csf.reset();
        } else if (use_rdm_cache) {
          csf_first_ptr = rdm_cache->d_ptr(state);
        } else {
          csf->first(state_csf,csf_first);
          csf_first_ptr = csf_first.data();
        }
      }
      if (csf) {
        csf_first_T.resize(csf->ncsf()*p);
        ::bagel::csf_double_plan::transpose_first(csf_first_ptr,csf->ncsf(),p,csf_first_T.data());
        if (rank==0 && native)
          std::printf("NATIVE_CSF_RDM4_VJP state=%d rows=%zu\n",state,csf->ncsf());
        else if (rank==0) std::fprintf(stdout,"RDM4 CSF backend: state=%d rows=%zu projection_residual=%.9g\n",state,csf->ncsf(),residual);
      }
    }
    if (!csf) {
      // Non-compressed alpha/beta link tables permit determinant-row excitation with no communication.
      const auto expanded = det->compress() ? make_shared<Determinants>(n,det->nelea(),det->neleb(),false,true) : det;
      first.reset(new Dvec(expanded,p));
#ifdef _OPENMP
      const int nth_exc = ::bagel::thread_budget::worker_threads();
      #pragma omp parallel for schedule(static) num_threads(nth_exc) proc_bind(close) if (nth_exc > 1 && ndet*p >= 16384)
#endif
      for (size_t ij = 0; ij < p; ++ij)
        add_orbital_excitation(*expanded, ij%n, ij/n, 0, ndet, state_ci, first->data(ij)->data());
    }
    const size_t active_rows = csf ? csf->ncsf() : ndet;

    if (csf) {
      // Wave 5C exact A2 canonical 3-pair hi-outer direct4 path (~2.63x fewer DGEMM FLOPs + L3-hot slabs).
      auto can_plan = csf_ci::direct4::build_canonical_rdm4_plan(weight.data(), static_cast<size_t>(n));
      const size_t words = 192ull*1024*1024/sizeof(double);
      const size_t max_rows = min({(active_rows-1)/ranks+1, max<size_t>(1,words/(h+p)), blas_limit});
      const size_t l3_cap = (::bagel::thread_budget::worker_threads() < ::bagel::thread_budget::total_threads()) ? 1024 : 2048;
      const size_t rows = requested_rows ? min(max_rows,size_t(requested_rows)) : min(max_rows, l3_cap);
      const size_t slabs = (active_rows-1)/rows+1;
      selected_name = "csf_csr";
      selected_rows = rows;
      if (rank < slabs) {
        const size_t local_rows = min(rows,active_rows-rank*rows);
        unique_ptr<double[]> workspace(new double[local_rows*(h+p)]);
        vector<double> proj_blk(local_rows*can_plan.bw);
        vector<double> dots_buf(p*p);
        for (size_t slab = rank; slab < slabs; slab += ranks) {
          const size_t offset = slab*rows;
          const int count = static_cast<int>(min(rows,active_rows-offset));
          double* e = workspace.get();
          double* projected = e + size_t(count)*h;
          csf->double_slab_transposed_hi_outer(csf_first_ptr,csf_first_T.data(),offset,static_cast<size_t>(count),e);
          csf_ci::direct4::project_and_add_hi_outer(can_plan,e,count,projected,proj_blk.data(),dots_buf.data(),out->data());
        }
      }
      if (mpi__->rank() == 0)
        csf_ci::direct4::subtract_rdm4_normal_order(can_plan.w_tilde.data(),rdm2.data(),rdm3.data(),n,out->data());
    } else {
      Matrix packed(h,p,true), dots(p,p,true);
      pack_rdm4_vjp_weight(weight,packed);
      const size_t words = 192ull*1024*1024/sizeof(double);
      const size_t max_rows = min({(active_rows-1)/ranks+1, max<size_t>(1,words/(h+p)), blas_limit});
      // Each MPI rank owns whole output slabs. A smaller cap changes only this partition.
      const size_t rows = requested_rows ? min(max_rows,size_t(requested_rows)) : max_rows;
      const size_t slabs = (active_rows-1)/rows+1;
      const auto& plan = choose_rdm4_memory(ndet,h,p,rows,ranks,rank,state);
      selected_name = plan.name;
      selected_rows = rows;
      unique_ptr<double[]> workspace;
      if (plan.reuse && rank < slabs) {
        const size_t local_rows = min(rows,active_rows-rank*rows);
        workspace.reset(new double[local_rows*(h+p)]);
      }
      auto project_and_add = [&](double* e, double* projected, int count) {
        dgemm_("N","N",count,p,h,1.0,e,count,packed.data(),h,0.0,projected,count);
        add_rdm4_vjp_slab(e,projected,count,dots,*out);
      };
      for (size_t slab = rank; slab < slabs; slab += ranks) {
        const size_t offset = slab*rows;
        const int count = min(rows,active_rows-offset);
        if (plan.reuse) {
          // Both views pack the tail with leading dimension count. DGEMM overwrites the projection.
          double* e = workspace.get();
          double* projected = e + size_t(count)*h;
          if (plan.clear == rdm4_schedule::Clear::StridedRows) {
            clear_rdm4_rows(e,count,h);
            make_evec_half<false>(*first,e,count,offset);
          } else {
            make_evec_half<true>(*first,e,count,offset);
          }
          project_and_add(e,projected,count);
        } else {
          Matrix e(count,h,true), projected(count,p,true);
          make_evec_half(*first,e,offset);
          project_and_add(e.data(),projected.data(),count);
        }
      }
      // Lower normal-order terms use replicated RDMs and contribute once to the global sum.
      if (mpi__->rank() == 0) subtract_rdm4_normal_order(weight,rdm2,rdm3,*out);
    }
  }
  if (mpi__->size() > 1) mpi__->allreduce(out->data(),out->size());
  completed_rdm4_policy = selected_name;
  completed_rdm4_rows = selected_rows;
  return out;
}
