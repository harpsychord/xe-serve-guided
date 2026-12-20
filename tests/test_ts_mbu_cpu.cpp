// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#include "../src/qwen4_exl3.hpp"
#include "../src/ts_mbu.hpp"

#include <array>
#include <cassert>
#include <cstdio>
#include <string>

using namespace xe2;

static std::string report(const TsMbuRange& row, double ceiling) {
    const std::array us{21.0, 0.25, 1.75, 0.0};
    FILE* f = std::tmpfile();
    assert(f);
    row.print(f, us, ceiling);
    std::rewind(f);
    char line[256]{};
    if (!std::fgets(line, sizeof(line), f)) line[0] = '\0';
    std::fclose(f);
    return line;
}

int main() {
    assert(ts_projection_name(0, "router") == "L0.router");
    assert(ts_projection_name(-1, "lm_head") == "lm_head");
    Q4Exl3Part gate{7, 2048, 512}, up{8, 2048, 512};
    struct Wrapped { Q4Exl3Part base; };
    const std::array fused{gate, up};
    const std::array wrapped{Wrapped{gate}, Wrapped{up}};
    assert(exl3_parts_bytes(fused) == 463872 + 529408);
    assert(exl3_parts_bytes(wrapped) == exl3_parts_bytes(fused));
    struct Packed {
        int K, N, bits;
        bool u_pack, d_row, bias_corr;
        std::vector<Q4Exl3Part> exl3_parts;
    };
    assert(packed_linear_bytes(Packed{128, 16, 4, true, true, true, {}}) == 1216);
    assert(packed_linear_bytes(Packed{128, 16, 8, false, true, false, {}}) == 2112);
    assert(packed_linear_bytes(Packed{2048, 1024, 0, false, false, false, {gate, up}}) == 993280);
    static_assert(exl3_weight_bytes(2048, 512, 7) == 463872);
    static_assert(16 * exl3_weight_bytes(2048, 512, 8) == 8470528);
    const TsMbuRange r{1, 3, "L2.shared.down", 850000};
    const auto line = report(r, 500);
    assert(line.find("L2.shared.down launches=2 weight_B=850000 us=2.000 GB/s=425.00 MBU=85.00%") != std::string::npos);
    assert(line.find("<85%") == std::string::npos);
    assert(report(r, 608).find("<85%") != std::string::npos);
    assert(report(r, 224).find("189.73%") != std::string::npos);
    assert(report({2, 4, "zero", 100}, 608).find("incomplete") != std::string::npos);
    assert(report({4, 5, "missing", 100}, 608).find("incomplete") != std::string::npos);
    std::puts("TS-MBU: PASS");
}
