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
    for (size_t k=0; k<values.size(); ++k)
      if (columns[k] >= cols || !std::isfinite(values[k])) throw std::runtime_error("invalid CSF matrix element");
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
