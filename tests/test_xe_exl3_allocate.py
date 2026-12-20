#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from xe_exl3_allocate import allocate


class AllocationTest(unittest.TestCase):
    base = "layer,projection,bits2,loss\n" + "".join(
        f"{layer},{proj},8,10\n" for layer in range(40) for proj in ("gate", "up", "down"))
    budget = 16263413760  # 40 layers of 256 experts at 4 bpw, including both half vectors

    def test_budget(self):
        result = allocate(io.StringIO(self.base), self.budget)
        self.assertEqual(result["routed_weight_bytes"], self.budget)
        self.assertEqual(result["routed_bytes_per_token"], 508231680)
        with self.assertRaises(ValueError):
            allocate(io.StringIO(self.base), self.budget - 1)

    def test_not_greedy(self):
        # The first upgrade saves more loss per byte, but blocks the better whole choice.
        data = self.base + "0,gate,10,4\n39,down,12,0\n"
        result = allocate(io.StringIO(data), self.budget + 64 * 1024**2)
        self.assertEqual(result["bits2"]["0.gate"], 8)
        self.assertEqual(result["bits2"]["39.down"], 12)
        self.assertEqual(result["additive_loss"], 1190)

    def test_reject(self):
        for row in ("0,gate,8,1", "0,gate,9,1", "0,gate,6,-1", "40,gate,6,1", "0,head,6,1"):
            with self.assertRaises(ValueError):
                allocate(io.StringIO(self.base + row), self.budget)
        with self.assertRaises(ValueError):
            allocate(io.StringIO(self.base.replace("0,gate,8,10\n", "", 1)), self.budget)


if __name__ == "__main__":
    unittest.main()
