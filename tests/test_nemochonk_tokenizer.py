#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors
"""Verify native Tekken v15 tokenizer + Mistral v15 chat/tool template token-for-token.

CPU-only mode (default in CI): runs against a self-contained Tekken v15 fixture using pure Python
tiktoken-equivalent BPE + regex oracle.
Live checkpoint mode: pass --tekken-dir <dir with tekken.json> to verify against the full 262K vocab.
"""
import argparse
import base64
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

TEXTS = [
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    "  leading spaces and trailing   ",
    "line one\nline two\r\n\r\nline four\n\n\n",
    "Numbers: 1 12 123 1234 12345 123456 1234567 3.14159 -42 2026-12-17",
    "def f(x):\n    return x**2 + 1  # comment\n\tif x: pass\n",
    "C++: std::vector<int> v{1,2,3}; v.push_back(4);",
    "url: https://example.com/a/b?c=d&e=f#frag",
    "Ünïcödé àccents, naïve café, Straße, ΑΒΓ αβγ, Привет мир",
    "\"quotes\" 'single' `backticks` (parens) [brackets] {braces} <angle>",
    "!!!??? ... --- *** ### @@@ $$$ %%% ^^^ &&& ||| ~~~",
    "Mixed123Numbers4567And89012Letters",
    "don't won't it's I'm you're they've we'll he'd",
    "1234567890" * 5,
    "",
]


def bpe_merge_bytes(raw: bytes, ranks: dict[bytes, int], num_special: int) -> list[int]:
    if not raw:
        return []
    if raw in ranks:
        return [ranks[raw] + num_special]
    if len(raw) == 1:
        return [ranks[raw] + num_special]
    parts = list(range(len(raw) + 1))
    while len(parts) > 2:
        best_rank = None
        best_i = -1
        for i in range(len(parts) - 2):
            sub = raw[parts[i] : parts[i + 2]]
            r = ranks.get(sub)
            if r is not None and (best_rank is None or r < best_rank):
                best_rank = r
                best_i = i
        if best_rank is None:
            break
        del parts[best_i + 1]
    return [ranks[raw[parts[i] : parts[i + 1]]] + num_special for i in range(len(parts) - 1)]


def build_synthetic_tekken(out_dir: Path) -> Path:
    vocab = []
    for b in range(256):
        vocab.append({"rank": b, "token_bytes": base64.b64encode(bytes([b])).decode(), "token_str": None})
    merges = [
        b"he", b"ll", b"lo", b"hello", b" wor", b" world", b"12", b"234", b"345", b"456", b"567",
        b"the", b"The", b" in", b" is", b"ing", b"er", b"es", b"ed", b"  ", b"\n\n", b"def", b"return",
    ]
    for i, m in enumerate(merges):
        vocab.append({"rank": 256 + i, "token_bytes": base64.b64encode(m).decode(), "token_str": None})
    data = {
        "config": {
            "pattern": (
                r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
                r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
                r"|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}"
                r"| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
            ),
            "num_vocab_tokens": 1000 + len(vocab),
            "default_vocab_size": 1000 + len(vocab),
            "default_num_special_tokens": 1000,
            "version": "v15",
        },
        "model_settings_builder": {
            "reasoning_effort": {"type": "enum", "accepts_none": True, "default": "high", "values": ["low", "high", "max"]}
        },
        "special_tokens": [
            {"rank": 0, "token_str": "<unk>", "is_control": True},
            {"rank": 1, "token_str": "<s>", "is_control": True},
            {"rank": 2, "token_str": "</s>", "is_control": True},
            {"rank": 3, "token_str": "[INST]", "is_control": True},
            {"rank": 4, "token_str": "[/INST]", "is_control": True},
            {"rank": 5, "token_str": "[AVAILABLE_TOOLS]", "is_control": True},
            {"rank": 6, "token_str": "[/AVAILABLE_TOOLS]", "is_control": True},
            {"rank": 7, "token_str": "[TOOL_RESULTS]", "is_control": True},
            {"rank": 8, "token_str": "[/TOOL_RESULTS]", "is_control": True},
            {"rank": 9, "token_str": "[TOOL_CALLS]", "is_control": True},
            {"rank": 17, "token_str": "[SYSTEM_PROMPT]", "is_control": True},
            {"rank": 18, "token_str": "[/SYSTEM_PROMPT]", "is_control": True},
            {"rank": 32, "token_str": "[ARGS]", "is_control": True},
            {"rank": 33, "token_str": "[CALL_ID]", "is_control": True},
            {"rank": 34, "token_str": "[THINK]", "is_control": False},
            {"rank": 35, "token_str": "[/THINK]", "is_control": False},
            {"rank": 36, "token_str": "[MODEL_SETTINGS]", "is_control": True},
            {"rank": 37, "token_str": "[/MODEL_SETTINGS]", "is_control": True},
        ],
        "vocab": vocab,
    }
    p = out_dir / "tekken.json"
    p.write_text(json.dumps(data))
    return p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tekken-dir", default="")
    ap.add_argument("--dump", default="")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        dump_bin = Path(args.dump) if args.dump else td_path / "nemochonk_tok_dump"
        if not args.dump:
            cxx = os.environ.get("CXX", "g++")
            subprocess.run(
                [cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror", "-Isrc",
                 "tests/test_nemochonk_tokenizer_cpu.cpp", "src/tokenizer.cpp", "-o", str(dump_bin)],
                cwd=ROOT, check=True,
            )
            # First run built-in C++ assertions
            subprocess.run([str(dump_bin)], check=True)

        if args.tekken_dir:
            tek_dir = Path(args.tekken_dir)
            tek_json = tek_dir / "tekken.json"
        else:
            tek_dir = td_path / "fixture"
            tek_dir.mkdir()
            tek_json = build_synthetic_tekken(tek_dir)

        try:
            import regex as re_mod
        except ImportError:
            print("test_nemochonk_tokenizer.py: C++ fixture checks passed (skipping Python regex oracle; `regex` not installed)")
            return 0

        tj = json.loads(tek_json.read_text())
        pat = re_mod.compile(tj["config"]["pattern"])
        n_sp = int(tj["config"]["default_num_special_tokens"])
        inner = int(tj["config"]["default_vocab_size"]) - n_sp
        ranks = {}
        for entry in tj["vocab"]:
            if entry["rank"] < inner:
                ranks[base64.b64decode(entry["token_bytes"])] = int(entry["rank"])
        sp_map = {s["token_str"]: int(s["rank"]) for s in tj["special_tokens"]}

        def py_enc(s: str) -> list[int]:
            out = []
            for m in pat.finditer(s):
                out.extend(bpe_merge_bytes(m.group(0).encode("utf-8"), ranks, n_sp))
            return out

        recs = list(TEXTS)
        wants = [py_enc(t) for t in TEXTS]
        # Add chat records verifying exact v15 special token placement
        for ec, eff_str in [("H", "high"), ("L", "low"), ("X", "max")]:
            recs.append(f"\x1d{ec}system=Be concise.\x1fuser=Count 123456.")
            wants.append(
                [sp_map["<s>"], sp_map["[SYSTEM_PROMPT]"], *py_enc("Be concise."), sp_map["[/SYSTEM_PROMPT]"],
                 sp_map["[MODEL_SETTINGS]"], *py_enc(f'{{"reasoning_effort": "{eff_str}"}}'), sp_map["[/MODEL_SETTINGS]"],
                 sp_map["[INST]"], *py_enc("Count 123456."), sp_map["[/INST]"]]
            )

        rec_file = td_path / "recs.bin"
        rec_file.write_bytes("\x1e".join(recs).encode("utf-8"))
        got = subprocess.run([str(dump_bin), "--dump", str(tek_dir), str(rec_file)],
                             check=True, capture_output=True, text=True).stdout.splitlines()
        bad = 0
        for i, (r, w) in enumerate(zip(recs, wants)):
            g = [int(x) for x in got[i].split(",")] if i < len(got) and got[i] else []
            if g != w:
                bad += 1
                print(f"MISMATCH record {i}: {r[:60]!r}\n  py:     {w[:32]}\n  native: {g[:32]}")
        print(f"test_nemochonk_tokenizer.py: {len(recs) - bad}/{len(recs)} records exact match (vocab={len(ranks) + n_sp})")
        return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
