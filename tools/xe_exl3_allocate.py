#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Minimize additive calibration loss under a Qwen4-35B-A3B routed weight budget.

CSV columns: layer,projection,bits2,loss. Each integer loss covers all 256 experts
of one projection. Use the same units and calibration samples for every candidate.
The result is not a measurement of joint KL or a VRAM fit prediction.
"""

import argparse
import csv
import json
from pathlib import Path

PROJECTIONS = ("gate", "up", "down")
RATES = (4, 5, 6, 7, 8, 10, 12)  # twice the bits per weight
EXPERTS, ACTIVE = 256, 8
STEP = 2048 * 512 // 16  # bytes per half-bit increment, per expert
SCALES = 2 * (2048 + 512)


def allocate(stream, budget_bytes):
    reader = csv.reader(stream, strict=True)
    if next(reader, []) != ["layer", "projection", "bits2", "loss"]:
        raise ValueError("expected layer,projection,bits2,loss")
    groups = {(layer, proj): {} for layer in range(40) for proj in PROJECTIONS}
    for layer, proj, bits2, loss in reader:
        key = (int(layer), proj)
        b, score = int(bits2), int(loss)
        if key not in groups or b not in RATES or b in groups[key] or score < 0:
            raise ValueError(f"invalid or duplicate candidate on line {reader.line_num}")
        groups[key][b] = score

    # Equal shapes make total bits2 an exact integer cost. Keep the best path per cost.
    cap = (budget_bytes // EXPERTS - len(groups) * SCALES) // STEP
    paths = {0: (0, ())}
    for key, options in groups.items():
        if not options:
            raise ValueError(f"missing candidates for {key}")
        states = {}
        for used, (loss, rates) in paths.items():
            for b, score in options.items():
                cost = used + b
                if cost <= cap:
                    candidate = (loss + score, rates + (b,))
                    if cost not in states or candidate < states[cost]:
                        states[cost] = candidate
        if not states:
            raise ValueError("routed weight budget is infeasible")
        paths = states
    loss, cost, rates = min((loss, cost, rates) for cost, (loss, rates) in paths.items())
    payload = cost * STEP + len(groups) * SCALES
    return {
        "additive_loss": loss,
        "routed_weight_bytes": EXPERTS * payload,
        "routed_bytes_per_token": ACTIVE * payload,
        "bits2": {f"{layer}.{proj}": b for (layer, proj), b in zip(groups, rates)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--budget-bytes", required=True, type=int, help="routed weights only, including suh/svh")
    args = parser.parse_args()
    try:
        with args.csv.open(newline="", encoding="utf-8") as f:
            print(json.dumps(allocate(f, args.budget_bytes), indent=2))
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
