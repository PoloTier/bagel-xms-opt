// Standalone, tensor-free XMS capacity probe. Build from the repository root.
#include <src/util/parallel/xms_memory_plan.h>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
uint64_t number(const char* s) {
  uint64_t n = 0;
  if (!*s) throw std::invalid_argument("empty integer");
  for (; *s; ++s) {
    if (*s < '0' || *s > '9' || n > (std::numeric_limits<uint64_t>::max() - (*s-'0')) / 10)
      throw std::invalid_argument("expected unsigned decimal integer in uint64 range");
    n = n * 10 + (*s-'0');
  }
  return n;
}

bool flag(const char* s) {
  const auto value = number(s);
  if (value > 1) throw std::invalid_argument("expected 0 or 1");
  return value != 0;
}
}

int main(int argc, char** argv) {
  using namespace bagel::xms_memory;
  try {
    if (argc < 13 || argc > 17 || argc == 16)
      throw std::invalid_argument("usage: plan n m q closed frozen a e states targets threads native_csf "
                                  "allowance_bytes [resident_only [ci_size [ao_shells aux_shells]]]");
    Dimensions d{};
    d.n = number(argv[1]);
    d.m = number(argv[2]);
    d.q = number(argv[3]);
    d.closed = number(argv[4]);
    d.frozen = number(argv[5]);
    d.a = number(argv[6]);
    d.e = number(argv[7]);
    d.states = number(argv[8]);
    d.targets = number(argv[9]);
    d.threads = number(argv[10]);
    d.native_csf = flag(argv[11]);
    if (argc >= 15) d.ci_size = number(argv[14]);
    if (argc == 17) { d.ao_shells = number(argv[15]); d.aux_shells = number(argv[16]); }
    const bool resident_only = argc >= 14 && flag(argv[13]);
    std::cout << to_json(plan(d, number(argv[12]), !resident_only)) << '\n';
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 2;
  }
}
