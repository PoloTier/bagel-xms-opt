// Runtime application of the SMITH-generated table to the direct fourth-density action.
#pragma once
#include <src/ci/fci/rdm4_memory_plan.h>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <set>
#if defined(__linux__)
#include <sched.h>
#endif
#if defined(__i386__) || defined(__x86_64__)
#include <cpuid.h>
#endif
#ifdef HAVE_MKL_H
#include <mkl_service.h>
#endif

namespace {
thread_local const char* completed_rdm4_policy = nullptr;
thread_local size_t completed_rdm4_rows = 0;

bool rdm4_cpu_matches() {
  using namespace bagel::rdm4_schedule;
  if (!cpu_vendor[0]) return true;
#if defined(__i386__) || defined(__x86_64__)
  unsigned eax, ebx, ecx, edx;
  if (!__get_cpuid(0,&eax,&ebx,&ecx,&edx)) return false;
  char vendor[13] = {};
  std::memcpy(vendor,&ebx,4); std::memcpy(vendor+4,&edx,4); std::memcpy(vendor+8,&ecx,4);
  if (std::strcmp(vendor,cpu_vendor) || !__get_cpuid(1,&eax,&ebx,&ecx,&edx)) return false;
  const unsigned base_family = (eax>>8)&15, base_model = (eax>>4)&15;
  const unsigned family = base_family + (base_family==15 ? (eax>>20)&255 : 0);
  const unsigned model = base_model + ((base_family==6 || base_family==15) ? ((eax>>16)&15)*16 : 0);
  return family == cpu_family && model == cpu_model;
#else
  return false;
#endif
}

// The fitted CPU measurements use one allowed logical CPU on each physical core.
bool rdm4_physical_team(size_t threads) {
#if defined(__linux__)
  cpu_set_t affinity;
  if (sched_getaffinity(0,sizeof(affinity),&affinity) || size_t(CPU_COUNT(&affinity)) != threads)
    return false;
  std::set<std::pair<int,int>> cores;
  for (int cpu=0; cpu<CPU_SETSIZE; ++cpu) if (CPU_ISSET(cpu,&affinity)) {
    const std::string base = "/sys/devices/system/cpu/cpu"+std::to_string(cpu)+"/topology/";
    int package, core;
    std::ifstream pkg_file(base+"physical_package_id"), core_file(base+"core_id");
    if (!(pkg_file>>package) || !(core_file>>core) || !cores.emplace(package,core).second) return false;
  }
  return true;
#else
  return false;
#endif
}

const bagel::rdm4_schedule::Plan& choose_rdm4_memory(size_t ndet, size_t h, size_t p, size_t rows,
                                                     size_t ranks, size_t rank, int state) {
  using namespace bagel::rdm4_schedule;
  const char* old = std::getenv("BAGEL_RDM4_REUSE_SLAB");
  const char* requested = std::getenv("BAGEL_RDM4_MEMORY_POLICY");
  const char* log = std::getenv("BAGEL_RDM4_DISPATCH_LOG");
  const Plan* selected = &plans[0];
  const char* source = "default";
  size_t threads=1, blas=0;
  if (!old && !requested && !log) return *selected;
#ifdef _OPENMP
  threads = omp_get_max_threads();
#endif
#ifdef HAVE_MKL_H
  blas = mkl_domain_get_max_threads(MKL_DOMAIN_BLAS);
#endif
  if (old) {
    const int reuse = gram_panel_size("BAGEL_RDM4_REUSE_SLAB");
    if (reuse > 1) throw std::invalid_argument("BAGEL_RDM4_REUSE_SLAB must be 0 or 1");
    selected = &plans[reuse];
    source = "legacy";
  } else if (requested && !std::strcmp(requested,"auto")) {
    source = "fallback";
#if defined(_OPENMP) && defined(HAVE_MKL_H)
    const Domain domain = {{ndet,h,p,rows,ranks,threads,blas}};
    for (const auto& rule : rules) {
      if (domain == rule.domain && !omp_in_parallel() && !omp_get_dynamic() && !mkl_get_dynamic()
          && resources__->max_num_threads()==threads && rdm4_cpu_matches() && rdm4_physical_team(threads)) {
        selected = &plans[rule.plan];
        source = "generated";
        break;
      }
    }
#endif
  } else if (requested) {
    const Plan* first = plans;
    const Plan* end = first + sizeof(plans)/sizeof(*plans);
    selected = std::find_if(first,end,[&](const Plan& plan) { return !std::strcmp(requested,plan.name); });
    if (selected==end) throw std::invalid_argument("unknown BAGEL_RDM4_MEMORY_POLICY");
    source = "manual";
  }
  if (log && rank==0) {
    std::FILE* file = std::fopen(log,"a");
    if (!file) throw std::runtime_error("cannot open BAGEL_RDM4_DISPATCH_LOG");
    const int n = std::fprintf(file,
        "{\"state\":%d,\"source\":\"%s\",\"policy\":\"%s\",\"rows\":%zu,\"ndet\":%zu,\"h\":%zu,"
        "\"p\":%zu,\"ranks\":%zu,\"omp_threads\":%zu,\"blas_threads\":%zu,\"model_sha256\":\"%s\","
        "\"manifest_sha256\":\"%s\"}\n",state,source,selected->name,rows,ndet,h,p,ranks,threads,blas,
        model_sha,manifest_sha);
    const int closed = std::fclose(file);
    if (n<0 || closed) throw std::runtime_error("cannot write BAGEL_RDM4_DISPATCH_LOG");
  }
  return *selected;
}
}

const char* bagel::last_rdm4_memory_schedule(std::size_t& rows) {
  rows = completed_rdm4_rows;
  return completed_rdm4_policy;
}
