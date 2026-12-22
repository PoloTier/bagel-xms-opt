// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once
namespace bagel { namespace xms_cpu {
// The driver selects one immutable mode before starting the calculation.
enum class Mode { reference, optimized, verify };
extern const Mode& mode;
inline bool accelerated() noexcept { return mode != Mode::reference; }
inline bool audit() noexcept { return mode == Mode::verify; }
} }
