// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

// tests/test_solospec_cpu.cpp again, built with AddressSanitizer and UndefinedBehaviorSanitizer
// (tests/cpu_suites.py sets the flags). The echo memory indexes fixed-size tables by hash and the draft trees index
// 16-entry arrays by row, so both run under the sanitizers on every change.
#include "test_solospec_cpu.cpp"
