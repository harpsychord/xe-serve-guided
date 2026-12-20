// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// tests/test_glm5_spec_cpu.cpp again, built with AddressSanitizer and UndefinedBehaviorSanitizer
// (tests/cpu_suites.py sets the flags). The driver indexes verify rows and draft chains by position and the echo
// memory indexes fixed-size tables by hash, so both run under the sanitizers on every change.
#include "test_glm5_spec_cpu.cpp"
