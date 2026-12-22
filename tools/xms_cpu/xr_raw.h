// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
namespace xr_raw {
struct Cache {
  double* ao = nullptr;
  double* weights = nullptr;
  bool ready = false;
};
extern thread_local Cache* active;
struct Scope {
  Cache* saved;
  explicit Scope(Cache* p) : saved(active) { active = p; }
  ~Scope() { active = saved; }
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;
};
}
