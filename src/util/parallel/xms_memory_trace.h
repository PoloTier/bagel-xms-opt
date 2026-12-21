#ifndef BAGEL_UTIL_PARALLEL_XMS_MEMORY_TRACE_H
#define BAGEL_UTIL_PARALLEL_XMS_MEMORY_TRACE_H

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <stdexcept>

namespace bagel {
class PTree;
class Geometry;
namespace xms_memory {

struct DryRunComplete {};
struct Refused : std::runtime_error { using std::runtime_error::runtime_error; };

// The driver installs one process-wide trace for the lifetime of a cold job.
// Worker threads share the same allocation ledger.
class Session {
 public:
  Session(std::shared_ptr<const PTree> config, std::shared_ptr<const PTree> blocks);
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;
  void finish();
 private:
  bool active_ = false;
};

bool enabled() noexcept;
void before_ao(const Geometry&);
void after_ao(const Geometry&);
void event(const char* stage, const char* object, const char* action,
           std::initializer_list<uint64_t> extents = {}, uint64_t copies = 1);
void target(long long index, long long i, long long j);
void replan(const char* stage, long long nmo, long long closed, long long frozen,
            long long nact, long long states, long long targets,
            long long ci_size = 0, bool native_csf = false);
void derivatives(uint64_t targets, uint64_t threads, uint64_t triples, uint64_t evaluated);

class Reservations;
struct Capacity;
Reservations* ledger() noexcept;
Capacity fresh_capacity(uint64_t request);
void release(const void* owner) noexcept;

}  // namespace xms_memory
}  // namespace bagel
#endif
