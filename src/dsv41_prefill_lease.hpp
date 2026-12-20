// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Lease ledger between the DeepSeek-V4.1 expert prefetcher and the copy-engine uploads of a prefill (CPU-only).
//
// A prefetched expert is uploaded straight from the prefetcher's pinned staging arena, so its lease must outlive the
// upload: returning it earlier hands the block to the next read while the copy engine still reads from it. The cold
// path uploads chunk by chunk on two staging lanes, each with its own upload event. The ledger holds every lease
// under the lane whose event covers its upload, and gives the leases of a lane back only when the caller says that
// event has been waited for. The copy engine runs in order, so one wait covers every earlier upload of that lane.

#include "dsv41_async_expert_prefetch.hpp"

#include <array>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

class Dsv41PrefillLeases {
public:
    static constexpr int kLanes = 2;

    // Upload source of a claimed expert, held under `lane`. Blocks only while the expert's read is in flight.
    const uint8_t* acquire(Dsv41AsyncExpertPrefetcher& pf, int layer, int expert_id, int lane) {
        Dsv41PinnedLease lease = pf.acquire_pinned_lease(layer, expert_id);
        if (!lease)
            throw std::logic_error("Dsv41PrefillLeases: expert " + std::to_string(expert_id) + " of layer " +
                                   std::to_string(layer) + " was not claimed");
        held_.at((size_t)lane).push_back(lease);
        return lease.ptr;
    }

    bool pending(int lane) const { return !held_.at((size_t)lane).empty(); }
    size_t held() const {
        size_t n = 0;
        for (const auto& h : held_) n += h.size();
        return n;
    }

    // Call only after the upload event of `lane` has been waited for. `pf` may be null when the lane holds nothing.
    void retire(Dsv41AsyncExpertPrefetcher* pf, int lane) {
        auto& h = held_.at((size_t)lane);
        if (h.empty()) return;
        if (pf == nullptr) throw std::logic_error("Dsv41PrefillLeases: leases held without a prefetcher");
        for (const Dsv41PinnedLease& lease : h) pf->release_lease(lease);
        h.clear();
    }

    // The prefetcher was cancelled or destroyed: it has already taken every block back.
    void forget() {
        for (auto& h : held_) h.clear();
    }

private:
    std::array<std::vector<Dsv41PinnedLease>, kLanes> held_;
};

}  // namespace xe2
