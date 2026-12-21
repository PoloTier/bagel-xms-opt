// Real singlet spin-free excitation tables for the fourth-density adjoint.
#pragma once
#include <src/ci/fci/csf_double_plan.h>
#include <src/util/parallel/thread_budget.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace bagel { namespace csf_rdm4 {

class Reader {
  std::ifstream input_;
  uint64_t remaining_;
public:
  explicit Reader(const std::string& path) : input_(path, std::ios::binary | std::ios::ate) {
    if (!input_) throw std::runtime_error("cannot open CSF table: " + path);
    const auto bytes = input_.tellg();
    if (bytes < 0) throw std::runtime_error("cannot size CSF table: " + path);
    remaining_ = static_cast<uint64_t>(bytes);
    input_.seekg(0);
    const uint16_t endian = 1;
    if (*reinterpret_cast<const uint8_t*>(&endian) != 1 || !std::numeric_limits<double>::is_iec559 || sizeof(double) != 8)
      throw std::runtime_error("CSF table requires a little-endian IEEE binary64 host");
  }

  template<typename T> void check(uint64_t count) const {
    if (count > remaining_/sizeof(T) || count > uint64_t(std::numeric_limits<std::streamsize>::max())/sizeof(T)
        || count > std::vector<T>().max_size()) throw std::runtime_error("invalid array size in CSF table");
  }
  template<typename T> void read(T* output, uint64_t count) {
    check<T>(count);
    const auto bytes = count * sizeof(T);
    if (bytes && !input_.read(reinterpret_cast<char*>(output),bytes)) throw std::runtime_error("truncated CSF table");
    remaining_ -= bytes;
  }
  template<typename T> void array(std::vector<T>& output, uint64_t count) {
    check<T>(count);
    output.resize(count);
    read(output.data(),count);
  }
  bool done() const { return remaining_ == 0; }
};

struct CSR {
  std::vector<uint64_t> offsets;
  std::vector<uint32_t> columns;
  std::vector<double> values;

  void load(Reader& file, size_t rows, size_t cols, uint64_t expected, bool check_count) {
    if (rows == std::numeric_limits<size_t>::max()) throw std::runtime_error("CSF table row count overflow");
    file.array(offsets,rows+1);
    if (offsets.front() != 0 || !std::is_sorted(offsets.begin(),offsets.end())
        || (check_count && offsets.back() != expected)) throw std::runtime_error("invalid row pointers in CSF table");
    file.array(columns,offsets.back());
    file.array(values,offsets.back());
    const size_t nnz = values.size();
    int bad = 0;
    const int wt = ::bagel::thread_budget::worker_threads();
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) reduction(|:bad) num_threads(wt) if (wt > 1 && !omp_in_parallel() && nnz >= 16384)
#endif
    for (size_t k=0; k<nnz; ++k) {
      if (columns[k] >= cols || !std::isfinite(values[k])) bad = 1;
    }
    if (bad) throw std::runtime_error("invalid CSF matrix element");
  }

  // Transpose once so each destination CI row can be written independently.
  CSR transpose(size_t ncols) const {
    CSR result;
    result.offsets.assign(ncols+1,0);
    for (const auto column : columns) ++result.offsets[column+1];
    for (size_t i=0; i<ncols; ++i) result.offsets[i+1] += result.offsets[i];
    auto cursor = result.offsets;
    result.columns.resize(values.size());
    result.values.resize(values.size());
    for (size_t row=0; row+1<offsets.size(); ++row)
      for (auto k=offsets[row]; k<offsets[row+1]; ++k) {
        const auto dst = cursor[columns[k]]++;
        result.columns[dst] = static_cast<uint32_t>(row);
        result.values[dst] = values[k];
      }
    return result;
  }

  double dot(size_t row, const double* v) const {
    double out = 0.0;
    for (auto k=offsets[row]; k<offsets[row+1]; ++k) out += values[k]*v[columns[k]];
    return out;
  }
};

class Table {
  uint64_t header_[6]; // norb, nalpha, nbeta, ndet, ncsf, number of E entries
  CSR transform_, expansion_, excitations_;

public:
  struct DiagonalPlan {
    bool fast_exact = false;
    size_t n = 0;
    size_t rows = 0;
    size_t off_pairs = 0;
    std::vector<double> diag_occ;     // rows * n
    std::vector<double> off_v_coeff;  // rows * off_pairs
  };

private:
  mutable std::once_flag diag_plan_once_;
  mutable DiagonalPlan diag_plan_;
  mutable std::once_flag adjoint_sym_once_;
  mutable bool adjoint_sym_ = false;

  // Verify once that E_{p,q}^T == E_{q,p} bit-exactly (sign +1) with strictly sorted
  // column indices per row, so row-panel CI contractions can use O(nnz) transpose-push
  // scatter without storing a second transposed table.
  void check_adjoint_symmetric_() const {
    const size_t n = norb();
    const size_t rows = ncsf();
    const size_t p = n * n;
    if (!n || !rows) {
      adjoint_sym_ = true;
      return;
    }
    for (size_t b = 0; b < n; ++b) {
      for (size_t a = b + 1; a < n; ++a) {
        const size_t j1 = a + n * b;
        const size_t j2 = b + n * a;
        const auto nnz1 = excitations_.offsets[(j1 + 1) * rows] - excitations_.offsets[j1 * rows];
        const auto nnz2 = excitations_.offsets[(j2 + 1) * rows] - excitations_.offsets[j2 * rows];
        if (nnz1 != nnz2) {
          adjoint_sym_ = false;
          return;
        }
      }
    }
    int ok = 1;
    const int wt = ::bagel::thread_budget::worker_threads();
    const size_t total_rows = p * rows;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) reduction(&:ok) num_threads(wt) if (wt > 1 && !omp_in_parallel() && total_rows >= 4096)
#endif
    for (size_t q = 0; q < total_rows; ++q) {
      if (!ok) continue;
      const size_t j = q / rows;
      const size_t r = q % rows;
      const size_t a = j % n, b = j / n;
      const size_t j_adj = b + n * a;
      const auto k0 = excitations_.offsets[q];
      const auto k1 = excitations_.offsets[q + 1];
      if (k0 == k1) continue;
      uint32_t prev_col = 0;
      for (auto k = k0; k < k1; ++k) {
        const uint32_t col = excitations_.columns[k];
        if (k > k0 && col <= prev_col) {
          ok = 0;
          break;
        }
        prev_col = col;
        if (a < b) continue;
        if (a == b && col == r) continue;
        const size_t q_adj = j_adj * rows + static_cast<size_t>(col);
        const auto m0 = excitations_.offsets[q_adj];
        const auto m1 = excitations_.offsets[q_adj + 1];
        const uint32_t* const c_beg = excitations_.columns.data() + m0;
        const uint32_t* const c_end = excitations_.columns.data() + m1;
        const uint32_t* const it = std::lower_bound(c_beg, c_end, static_cast<uint32_t>(r));
        if (it == c_end || *it != static_cast<uint32_t>(r) ||
            excitations_.values[m0 + static_cast<size_t>(it - c_beg)] != excitations_.values[k]) {
          ok = 0;
          break;
        }
      }
    }
    adjoint_sym_ = (ok != 0);
  }

  void build_diagonal_plan_() const {
    const size_t n = norb();
    const size_t rows = ncsf();
    const size_t off_pairs = n * (n - 1) / 2;
    diag_plan_.n = n;
    diag_plan_.rows = rows;
    diag_plan_.off_pairs = off_pairs;
    diag_plan_.diag_occ.assign(rows * n, 0.0);
    diag_plan_.off_v_coeff.assign(rows * off_pairs, 0.0);

    int exact_ok = 1;
    const int wt = ::bagel::thread_budget::worker_threads();
#ifdef _OPENMP
    #pragma omp parallel num_threads(wt) reduction(&:exact_ok) if (wt > 1 && rows >= 1024)
#endif
    {
      std::vector<uint32_t> off_cols;
#ifdef _OPENMP
      #pragma omp for schedule(static)
#endif
      for (size_t row = 0; row < rows; ++row) {
        if (!exact_ok) continue;
        off_cols.clear();
        double* occ_row = diag_plan_.diag_occ.data() + row * n;
        double* off_row = diag_plan_.off_v_coeff.data() + row * off_pairs;
        bool row_ok = true;
        // Diagonal p == q: must hit col == row only.
        for (size_t p = 0; p < n && row_ok; ++p) {
          const size_t op_row = (p + n * p) * rows + row;
          const auto k0 = excitations_.offsets[op_row];
          const auto k1 = excitations_.offsets[op_row + 1];
          double sum_diag = 0.0;
          for (auto k = k0; k < k1; ++k) {
            if (excitations_.columns[k] != row) {
              row_ok = false;
              break;
            }
            sum_diag += excitations_.values[k];
          }
          occ_row[p] = sum_diag;
        }
        // Off-diagonal p < q: sum 0.5 * (E_pq^2 + E_qp^2) and verify unique col != row.
        size_t oidx = 0;
        for (size_t q = 1; q < n && row_ok; ++q) {
          for (size_t p = 0; p < q && row_ok; ++p, ++oidx) {
            double sq = 0.0;
            const size_t op1 = (p + n * q) * rows + row;
            for (auto k = excitations_.offsets[op1]; k < excitations_.offsets[op1 + 1]; ++k) {
              const uint32_t col = excitations_.columns[k];
              if (col == row) { row_ok = false; break; }
              const double v = excitations_.values[k];
              sq += 0.5 * v * v;
              off_cols.push_back(col);
            }
            const size_t op2 = (q + n * p) * rows + row;
            for (auto k = excitations_.offsets[op2]; k < excitations_.offsets[op2 + 1] && row_ok; ++k) {
              const uint32_t col = excitations_.columns[k];
              if (col == row) { row_ok = false; break; }
              const double v = excitations_.values[k];
              sq += 0.5 * v * v;
              off_cols.push_back(col);
            }
            off_row[oidx] = sq;
          }
        }
        if (row_ok && off_cols.size() > 1) {
          std::sort(off_cols.begin(), off_cols.end());
          for (size_t i = 1; i < off_cols.size(); ++i) {
            if (off_cols[i] == off_cols[i - 1]) {
              row_ok = false;
              break;
            }
          }
        }
        if (!row_ok) exact_ok = 0;
      }
    }
    diag_plan_.fast_exact = (exact_ok != 0);
    if (!diag_plan_.fast_exact) {
      std::vector<double>().swap(diag_plan_.diag_occ);
      std::vector<double>().swap(diag_plan_.off_v_coeff);
    }
  }

public:
  Table(const std::string& path, size_t norb, size_t na, size_t nb, size_t ndet) {
    Reader file(path);
    char magic[8];
    file.read(magic,8);
    if (std::memcmp(magic,"BGCSF01\n",8)) throw std::runtime_error("unsupported CSF table format: " + path);
    file.read(header_,6);
    validate(norb,na,nb,ndet);
    const size_t p = norb*norb;
    if (ncsf() > (std::numeric_limits<size_t>::max()-1)/p) throw std::runtime_error("CSF excitation dimension overflow");
    transform_.load(file,ncsf(),ndet,0,false);
    excitations_.load(file,p*ncsf(),ncsf(),header_[5],true);
    if (!file.done()) throw std::runtime_error("trailing data in CSF table: " + path);
    expansion_ = transform_.transpose(ndet);
  }
  void validate(size_t norb, size_t na, size_t nb, size_t ndet) const {
    if (!norb || na!=nb || header_[0]!=norb || header_[1]!=na || header_[2]!=nb || header_[3]!=ndet
        || !header_[4] || header_[4]>ndet || ndet>uint64_t(UINT32_MAX)+1)
      throw std::invalid_argument("CSF table dimensions disagree with the requested singlet active space");
  }
  size_t norb() const { return header_[0]; }
  size_t ndet() const { return header_[3]; }
  size_t ncsf() const { return header_[4]; }
  const CSR& excitations() const { return excitations_; }
  const DiagonalPlan& diagonal_plan() const {
    std::call_once(diag_plan_once_, [this]() { build_diagonal_plan_(); });
    return diag_plan_;
  }
  bool is_adjoint_symmetric() const {
    std::call_once(adjoint_sym_once_, [this]() { check_adjoint_symmetric_(); });
    return adjoint_sym_;
  }

  void compress(const double* det, double* csf) const {
    const size_t rows=ncsf();
    const int wt = ::bagel::thread_budget::worker_threads();
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(wt) if (wt > 1 && rows>=4096)
#endif
    for (size_t r=0;r<rows;++r) csf[r]=transform_.dot(r,det);
  }

  void expand(const double* csf, double* det) const {
    const size_t rows=ndet();
    const int wt = ::bagel::thread_budget::worker_threads();
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(wt) if (wt > 1 && rows>=4096)
#endif
    for (size_t r=0;r<rows;++r) det[r]=expansion_.dot(r,csf);
  }

  // Test the actual round trip rather than subtracting squared vector norms.
  double project(const double* determinant, std::vector<double>& projected) const {
    projected.resize(ncsf());
    std::vector<double> roundtrip(ndet());
    compress(determinant,projected.data());
    expand(projected.data(),roundtrip.data());
    double residual = 0.0, norm = 0.0;
    for (size_t i=0; i<roundtrip.size(); ++i) {
      const double d = roundtrip[i]-determinant[i];
      residual += d*d;
      norm += determinant[i]*determinant[i];
    }
    return norm == 0.0 && residual == 0.0 ? 0.0 : std::sqrt(residual/norm);
  }

  void first(const double* c, double* out) const {
    const size_t count = excitations_.offsets.size()-1;
    const int wt = ::bagel::thread_budget::worker_threads();
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(wt) if (wt > 1 && count >= 16384)
#endif
    for (size_t row=0; row<count; ++row) out[row] = excitations_.dot(row,c);
  }

  void first(const std::vector<double>& c, std::vector<double>& out) const {
    const size_t count = excitations_.offsets.size()-1;
    out.resize(count);
    first(c.data(), out.data());
  }

  void double_slab(const std::vector<double>& first, size_t offset, size_t count, double* out) const {
    csf_double_plan::fill(excitations_,first.data(),header_[0],ncsf(),offset,count,out);
  }

  void double_slab_transposed(const double* first, const double* first_T, size_t offset, size_t count, double* out) const {
    csf_double_plan::fill_from_transposed(excitations_,first,first_T,header_[0],ncsf(),offset,count,out);
  }

  void double_slab_transposed_hi_outer(const double* first, const double* first_T, size_t offset, size_t count, double* out) const {
    csf_double_plan::fill_from_transposed_hi_outer(excitations_,first,first_T,header_[0],ncsf(),offset,count,out);
  }
};

// Scoped precomputed ket intermediates C(s), D(s)=E_ij C(s), F(s)=E_kl(f*D(s)) - sum_j f_lj D_kj(s)
// stored contiguously as [D(0), F(0), D(1), F(1), ...] so contiguous ket slices need zero RHS copy.
struct StateRdmCache {
  std::shared_ptr<const Table> table;
  size_t rows = 0;
  size_t n = 0;
  size_t p = 0;
  int nstates = 0;
  std::vector<double> c_all;   // rows * nstates
  std::vector<double> df_all;  // rows * 2 * p * nstates

  const double* c_ptr(int s) const { return c_all.data() + static_cast<size_t>(s) * rows; }
  const double* d_ptr(int s) const { return df_all.data() + static_cast<size_t>(2 * s) * rows * p; }
  const double* f_ptr(int s) const { return df_all.data() + static_cast<size_t>(2 * s + 1) * rows * p; }
  const double* df_ptr(int s) const { return df_all.data() + static_cast<size_t>(2 * s) * rows * p; }
  double* c_ptr(int s) { return c_all.data() + static_cast<size_t>(s) * rows; }
  double* d_ptr(int s) { return df_all.data() + static_cast<size_t>(2 * s) * rows * p; }
  double* f_ptr(int s) { return df_all.data() + static_cast<size_t>(2 * s + 1) * rows * p; }
  size_t bytes() const { return (c_all.size() + df_all.size()) * sizeof(double); }
};

// A new path replaces the process-local cache; active calls keep their own reference.
inline std::shared_ptr<const Table> load(const char* path, size_t norb, size_t na, size_t nb, size_t ndet) {
  static std::mutex mutex;
  static std::shared_ptr<const Table> cached;
  static std::string cached_path;
  std::lock_guard<std::mutex> lock(mutex);
  if (!cached || cached_path != path) {
    auto table = std::make_shared<const Table>(path,norb,na,nb,ndet);
    cached_path = path;
    cached = std::move(table);
  }
  cached->validate(norb,na,nb,ndet);
  return cached;
}
} }
