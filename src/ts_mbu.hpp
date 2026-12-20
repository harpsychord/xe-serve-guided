// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
#include <cstddef>
#include <cstdio>
#include <span>
#include <string>

namespace xe2 {

inline std::string ts_projection_name(int layer, const char* name) {
    return layer < 0 ? std::string(name) : "L" + std::to_string(layer) + "." + name;
}

// Logical weight payload per projection, not hardware memory transactions.
struct TsMbuRange {
    size_t begin, end;
    std::string projection;
    size_t bytes;

    void print(FILE* stream, std::span<const double> launch_us, double ceiling) const {
        double us = 0;
        for (size_t i = begin; i < end; ++i) {
            if (i >= launch_us.size() || !(launch_us[i] > 0)) {
                std::fprintf(stream, "[TS-MBU] %s incomplete timestamps\n", projection.c_str());
                return;
            }
            us += launch_us[i];
        }
        if (!us) return;
        const double gbps = bytes / (1000.0 * us);
        const double pct = 100.0 * gbps / ceiling;
        std::fprintf(stream, "[TS-MBU] %s launches=%zu weight_B=%zu us=%.3f GB/s=%.2f MBU=%.2f%% ref=%.2f%s\n",
                     projection.c_str(), end - begin, bytes, us, gbps, pct, ceiling, pct < 85 ? " <85%" : "");
    }
};

} // namespace xe2
