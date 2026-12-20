// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 xe-serve contributors

#pragma once
// Lossless multi-branch draft-tree verification, host side.
//
// Drafters can disagree about the next tokens: the SoloSpec echo memory and its carry (solospec.hpp), a suffix
// match, an MTP or DFlash chain. A chain verify has to pick one of them. A tree verify packs them into one target
// pass of at most 16 rows:
//
//   fuse_spec_branches()  merges candidate chains into a trie, keeps the nodes most likely to be accepted and lays
//                         them out in a shape a GDN target walks without state snapshots (validate_gdn_draft_tree
//                         in xedraft_contract.hpp): chains that restart at the pending token, each ending in a fan
//                         of leaf alternatives. Row i sits at position pos0 + depth[i] and may attend row j of the
//                         pass only when bit j of mask[i] is set (its ancestors and itself).
//   spec_tree_verify()    walks the target's rows from the root to the accepted path and its bonus token.
//   gdn_tree_path()       (xedraft_contract.hpp) names the accepted rows a commit replays, root first.
//
// Exactness. At each node on the walk the next token is selected from that node's row exactly as serial decoding
// selects it at that position, and the walk descends only when a child holds the selected token.
//   Point-mass children (deterministic drafts): one serial call per emitted token. Greedy output is the serial
//   greedy output, and a sampled run emits the serial stream of the same seed. A node is left with probability
//   1 - p(children), the lowest any rule reaches with a fixed candidate set.
//   One sampled child (drawn from a known law q, e.g. a sampled MTP draft): a Leviathan/Chen step tests it first
//   (accept with min(1, p / q)). On rejection the token comes from the residual max(0, p - q), and a child that
//   holds it is still taken. Each stage keeps the target law p, so the emitted token follows p.
//   Two sampled children at one node would need one rejection stage per draw; that is refused, not approximated.
// Which candidates a tree holds may depend on history only (committed tokens, earlier passes, the drafters' own
// draws). It must not depend on the rows of the pass that verifies it.
//
// Status. Host contract with a CPU oracle (tests/test_solospec_cpu.cpp). No engine runs a tree pass: a GDN target
// needs verify kernels that honor mask and restart rows, and docs/DRAFTING-ARCHITECTURE.md records that adaptive
// chains beat 16-row GDN trees at every acceptance rate measured so far.
#include "drafter.hpp"
#include "thinking_budget.hpp"
#include "xedraft_contract.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace xe2 {

// One candidate chain after the pending token.
struct SpecBranch {
    int n = 0;                                      // tokens in the chain, 0 .. 15
    std::array<int, kMaxDraftNodes - 1> tok{};
    std::array<float, kMaxDraftNodes - 1> p{};      // estimated acceptance of tok[i] given tok[0 .. i) was accepted
    std::array<uint8_t, kMaxDraftNodes - 1> tag{};  // caller's label of tok[i] (source or statistics class)
};

struct SpecTree {
    DraftTree tree;                             // satisfies validate_gdn_draft_tree; score[i] = estimated reach of row i
    std::array<uint8_t, kMaxDraftNodes> tag{};  // SpecBranch::tag of the first branch that proposed row i
};

// Fuses branches (highest priority first) into a tree of at most max_rows rows including the root.
// Expected accepted tokens of a tree are the sum of its nodes' reach (the product of p along the path), so the
// fuse keeps the nodes with the largest reach. Below the root a node either continues as one chain or ends in a
// fan of leaves, whichever keeps more reach: a GDN walk cannot fork and continue below the fork.
inline SpecTree fuse_spec_branches(const SpecBranch* branches, int n_branches, int max_rows) {
    if (max_rows < 1 || max_rows > kMaxDraftNodes) throw std::invalid_argument("draft tree: rows must be in [1, 16] (fail-closed)");
    if (n_branches < 0 || (n_branches > 0 && branches == nullptr)) throw std::invalid_argument("draft tree: invalid branch list (fail-closed)");

    struct Node {
        int tok = -1;
        int parent = -1;
        int depth = 0;
        float p = 1.0f;
        double reach = 1.0;
        double gain = 0.0;  // reach of the node plus the reach its kept subtree adds
        uint8_t tag = 0;
        std::vector<int> kids;
    };
    std::vector<Node> nodes(1);
    for (int b = 0; b < n_branches; ++b) {
        const SpecBranch& br = branches[b];
        if (br.n < 0 || br.n > kMaxDraftNodes - 1) throw std::invalid_argument("draft tree: branch length outside [0, 15] (fail-closed)");
        int cur = 0;
        for (int i = 0; i < br.n; ++i) {
            if (br.tok[(size_t)i] < 0) throw std::invalid_argument("draft tree: negative draft token (fail-closed)");
            const float p = br.p[(size_t)i];
            if (!(p >= 0.0f && p <= 1.0f)) throw std::invalid_argument("draft tree: acceptance estimate outside [0, 1] (fail-closed)");
            int next = -1;
            for (const int k : nodes[(size_t)cur].kids) {
                if (nodes[(size_t)k].tok == br.tok[(size_t)i]) { next = k; break; }
            }
            if (next < 0) {
                next = (int)nodes.size();
                Node node;
                node.tok = br.tok[(size_t)i];
                node.parent = cur;
                node.depth = nodes[(size_t)cur].depth + 1;
                node.p = p;
                node.tag = br.tag[(size_t)i];
                nodes.push_back(std::move(node));
                nodes[(size_t)cur].kids.push_back(next);
            } else {
                nodes[(size_t)next].p = std::max(nodes[(size_t)next].p, p);
            }
            cur = next;
        }
    }
    // A child is always created after its parent, so index order is a top-down order and its reverse a bottom-up one.
    for (size_t i = 1; i < nodes.size(); ++i) nodes[i].reach = nodes[(size_t)nodes[i].parent].reach * (double)nodes[i].p;
    for (size_t i = nodes.size(); i-- > 0;) {
        Node& v = nodes[i];
        v.gain = v.reach;
        if (v.kids.empty()) continue;
        if (i == 0) {
            for (const int k : v.kids) v.gain += nodes[(size_t)k].gain;  // every child of the root restarts a chain
            continue;
        }
        int chain = v.kids[0];
        double fan = 0.0;
        for (const int k : v.kids) {
            if (nodes[(size_t)k].gain > nodes[(size_t)chain].gain) chain = k;
            fan += nodes[(size_t)k].reach;
        }
        if (v.kids.size() > 1 && fan > nodes[(size_t)chain].gain) {
            for (const int k : v.kids) nodes[(size_t)k].kids.clear();
            v.gain += fan;
        } else {
            v.kids.assign(1, chain);
            v.gain += nodes[(size_t)chain].gain;
        }
    }

    // Row budget: nodes by reach, a parent before its children (reach never grows along a path).
    std::vector<int> order;
    std::vector<int> stack{0};
    while (!stack.empty()) {
        const int v = stack.back();
        stack.pop_back();
        if (v != 0) order.push_back(v);
        for (const int k : nodes[(size_t)v].kids) stack.push_back(k);
    }
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        const Node& x = nodes[(size_t)a];
        const Node& y = nodes[(size_t)b];
        if (x.reach != y.reach) return x.reach > y.reach;
        if (x.depth != y.depth) return x.depth < y.depth;
        return a < b;
    });
    std::vector<char> keep(nodes.size(), 0);
    keep[0] = 1;
    for (size_t i = 0; i < order.size() && (int)i < max_rows - 1; ++i) keep[(size_t)order[i]] = 1;

    SpecTree out;
    DraftTree& t = out.tree;
    t.parent[0] = -1;
    t.depth[0] = 0;
    t.mask[0] = 1u;
    t.score[0] = 1.0f;
    // Depth-first rows, children by reach: a chain's rows are consecutive, a fan's leaves follow their parent, and
    // a chain that restarts at the root is laid out whole before the next one starts.
    struct Frame { int node; int parent_row; };
    std::vector<Frame> todo{{0, -1}};
    while (!todo.empty()) {
        const Frame f = todo.back();
        todo.pop_back();
        int row = 0;
        if (f.node != 0) {
            row = ++t.num_draft;
            const Node& v = nodes[(size_t)f.node];
            t.tokens[(size_t)row] = v.tok;
            t.parent[(size_t)row] = f.parent_row;
            t.depth[(size_t)row] = v.depth;
            t.score[(size_t)row] = (float)v.reach;
            t.mask[(size_t)row] = (uint16_t)(t.mask[(size_t)f.parent_row] | (1u << row));
            out.tag[(size_t)row] = v.tag;
        }
        std::vector<int> kids;
        for (const int k : nodes[(size_t)f.node].kids) {
            if (keep[(size_t)k]) kids.push_back(k);
        }
        std::stable_sort(kids.begin(), kids.end(), [&](int a, int b) { return nodes[(size_t)a].reach > nodes[(size_t)b].reach; });
        for (size_t i = kids.size(); i-- > 0;) todo.push_back({kids[i], row});  // pushed in reverse, placed in order
    }
    validate_gdn_draft_tree(t);
    return out;
}

// The law a sampled draft token was drawn from: sparse ids and probabilities that sum to 1. n == 0: a point mass.
struct SpecNodeLaw {
    const int* ids = nullptr;
    const float* probs = nullptr;
    int n = 0;
};

struct SpecTreeVerdict {
    VerifyFeedback fb;    // accepted_nodes[0 .. num_accepted]: the accepted rows, root first (num_accepted drafts)
    int bonus = 0;        // the token emitted after the accepted drafts
    bool forced = false;  // bonus is the thinking budget's close token, not a target selection
};

// pick(row) -> token: the call serial decoding makes on that row (argmax, or one sampler draw).
// pick_dist(row, draft, law, replacement) -> bool: one Leviathan/Chen step for a draft drawn from law
// (Sampler::verify_draft_token_dist on that row); false leaves the residual sample in replacement.
// laws: per row, or nullptr when every draft is a point mass. EOS and a forced reasoning close end the walk.
template <class Pick, class PickDist>
inline SpecTreeVerdict spec_tree_verify(const DraftTree& t, const SpecNodeLaw* laws, Pick&& pick, PickDist&& pick_dist,
                                        const std::set<int>& eos, ThinkingBudget* budget = nullptr) {
    validate_gdn_draft_tree(t);
    SpecTreeVerdict v;
    v.fb.num_draft = t.num_draft;
    v.fb.accepted_nodes[0] = 0;
    for (int node = 0;;) {
        int sampled = -1;
        for (int c = node + 1; laws != nullptr && c <= t.num_draft; ++c) {
            if (t.parent[(size_t)c] != node || laws[c].n <= 0) continue;
            if (sampled >= 0) throw std::invalid_argument("draft tree: node " + std::to_string(node) + " has two sampled children (fail-closed)");
            sampled = c;
        }
        const auto select = [&]() -> int {
            if (sampled < 0) return pick(node);
            int replacement = 0;
            const int draft = t.tokens[(size_t)sampled];
            return pick_dist(node, draft, laws[sampled], replacement) ? draft : replacement;
        };
        bool forced = false;
        const int token = budget ? budget->step(select, forced) : select();
        int next = -1;
        for (int c = node + 1; !forced && !eos.contains(token) && c <= t.num_draft; ++c) {
            if (t.parent[(size_t)c] == node && t.tokens[(size_t)c] == token) { next = c; break; }
        }
        if (next < 0) {
            v.bonus = token;
            v.forced = forced;
            return v;
        }
        node = next;
        v.fb.accepted_nodes[(size_t)++v.fb.num_accepted] = node;
    }
}

} // namespace xe2
