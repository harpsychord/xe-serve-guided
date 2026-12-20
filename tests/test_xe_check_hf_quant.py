#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 xe-serve contributors

"""Offline fixture tests for tools/xe_check_hf_quant.py (no network, no model weights)."""
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
import xe_check_hf_quant as xq  # noqa: E402

failures = 0


def check(name, ok, detail=""):
    global failures
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{(' ' + detail) if detail and not ok else ''}")
    failures += 0 if ok else 1


def write_json(path, obj):
    path.write_text(json.dumps(obj))


def write_safetensors_header(path, tensors, metadata=None):
    header = {}
    if metadata:
        header["__metadata__"] = metadata
    off = 0
    dtype_size = {"BF16": 2, "F16": 2, "I16": 2, "I64": 8, "I32": 4}
    for name, (dtype, shape) in tensors.items():
        n = 1
        for d in shape:
            n *= d
        nb = n * dtype_size[dtype]
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + nb]}
        off += nb
    h = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + bytes(off))


def make_ds_fixture(root):
    root.mkdir()
    write_json(root / "config.json", {
        "model_type": "deepseek_v41",
        "architectures": ["DeepseekV41ForCausalLM"],
        "hidden_size": 5120,
        "num_hidden_layers": 40,
    })
    write_json(root / "quantization_config.json", {
        "quant_method": "exl3",
        "version": "1.7.1",
        "bits": 2.53,
        "head_bits": 6,
        "codebook": "mul1",
        "mtp_bits": 3,
        "calibration": {"rows": 283, "cols": 4096},
        "tensor_storage": {
            "embed": {"stored_tensors": {"embed.weight": {"n_bytes": 200}}},
            "layers.0.attn.wq_a": {
                "stored_tensors": {"layers.0.attn.wq_a.trellis": {"n_bytes": 800}},
                "bits_per_weight": 5,
            },
            "layers.0.ffn.experts.0.w1": {
                "stored_tensors": {"layers.0.ffn.experts.0.w1.trellis": {"n_bytes": 300}},
                "bits_per_weight": 2.5,
            },
            "mtp.0.attn.wq_a": {
                "stored_tensors": {"mtp.0.attn.wq_a.trellis": {"n_bytes": 100}},
                "bits_per_weight": 3,
            },
        },
    })
    write_json(root / "model.safetensors.index.json", {
        "metadata": {"total_size": 1400},
        "weight_map": {
            "embed.weight": "model-00001-of-00001.safetensors",
            "layers.0.attn.wq_a.trellis": "model-00001-of-00001.safetensors",
            "layers.0.attn.wq_a.suh": "model-00001-of-00001.safetensors",
            "layers.0.attn.wq_a.svh": "model-00001-of-00001.safetensors",
            "layers.0.attn.wq_a.mul1": "model-00001-of-00001.safetensors",
            "layers.0.ffn.experts.0.w1.trellis": "model-00001-of-00001.safetensors",
            "layers.0.ffn.experts.0.w1.mul1": "model-00001-of-00001.safetensors",
            "mtp.0.attn.wq_a.trellis": "model-00001-of-00001.safetensors",
            "mtp.0.confidence_head.proj.weight": "model-00001-of-00001.safetensors",
        },
    })


def make_qwen_fixture(root):
    root.mkdir()
    write_json(root / "config.json", {
        "model_type": "qwen4_moe",
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "num_hidden_layers": 40,
    })
    write_json(root / "quantization_config.json", {
        "quant_method": "exl3",
        "bits": 2.13,
        "head_bits": 6,
        "codebook": "mul1",
        "mtp_bits": 4,
        "tensor_storage": {
            "model.language_model.embed_tokens": {"stored_tensors": {"model.language_model.embed_tokens.weight": {"n_bytes": 300}}},
            "model.language_model.layers.0.attn.wq": {
                "stored_tensors": {"model.language_model.layers.0.attn.wq.trellis": {"n_bytes": 1000}},
                "bits_per_weight": 5,
            },
            "model.language_model.layers.0.mlp.experts.0.w1": {
                "stored_tensors": {"model.language_model.layers.0.mlp.experts.0.w1.trellis": {"n_bytes": 500}},
                "bits_per_weight": 2.0,
            },
            "vision.blocks.0.attn.wq": {"stored_tensors": {"vision.blocks.0.attn.wq.weight": {"n_bytes": 200}}},
        },
    })
    write_json(root / "model.safetensors.index.json", {
        "metadata": {"total_size": 2000},
        "weight_map": {
            "model.language_model.embed_tokens.weight": "model-00001-of-00001.safetensors",
            "model.language_model.layers.0.attn.wq.trellis": "model-00001-of-00001.safetensors",
            "model.language_model.layers.0.attn.wq.mul1": "model-00001-of-00001.safetensors",
            "vision.blocks.0.attn.wq.weight": "model-00001-of-00001.safetensors",
        },
    })
    write_safetensors_header(root / "ngram_embedding.safetensors", {
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.trellis": ("I16", (2, 3)),
    }, {
        "format": "exl3_ngram_trellis",
        "version": "1",
        "K": "4",
        "codebook": "mul1",
        "row_dim": "128",
        "rows": "160003584",
    })


def main():
    check("GiB conversion is exact", abs(xq.gib(2 * xq.GIB) - 2.0) < 1e-12)
    stream_q = {
        "quant_method": "exl3", "bits": 2.13, "head_bits": 6, "codebook": "mul1", "mtp_bits": 4,
        "calibration": {"rows": 294, "cols": 4096},
        "tensor_storage": {
            "model.language_model.layers.0.mlp.experts.0.w1": {
                "bits_per_weight": 2.0,
                "stored_tensors": {"w1.trellis": {"n_bytes": 123}},
            }
        },
    }
    sq = xq.analyze_quant_config_stream(json.dumps(stream_q, indent=4).splitlines(True))
    check("streaming quantization parser keeps constant-shape scalar/module facts",
          sq["bits"] == 2.13 and sq["codebook"] == "mul1" and sq["expert_bitrates"].get("2") == 1
          and sq["tensor_bytes_by_category"]["decoder_runtime"] == 123)

    check("safetensors header parser reads metadata", xq.parse_safetensors_header_prefix(
        (lambda b: b)(struct.pack("<Q", len(json.dumps({"__metadata__": {"format": "exl3_ngram_trellis"}}).encode())) + json.dumps({"__metadata__": {"format": "exl3_ngram_trellis"}}).encode()),
        "tiny",
    )["metadata"]["format"] == "exl3_ngram_trellis")

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        ds = tmp / "dsv41-1214-fixture"
        make_ds_fixture(ds)
        rep = xq.inspect_target(str(ds), hardware_args=(32, 2, 64, 400))
        check("DeepSeek family and generation detected", rep["family"]["key"] == "deepseek_v41" and rep["family"]["generation"] == "1214")
        check("DeepSeek mul1 and DSpark are detected",
              rep["quant"]["codebook"] == "mul1" and rep["weight_stats"]["has_mtp"] and rep["weight_stats"]["has_dspark_confidence"])
        check("DeepSeek expert bitrate histogram parsed", rep["quant"]["expert_bitrates"].get("2.5") == 1)
        check("DeepSeek static compatibility passes", rep["compatibility"]["compatible"])
        check("DeepSeek external Engram required and command exact",
              rep["external_engram_required"] and "deepseek-ai/DeepSeek-V4.1-Flash-1214" in rep["engram_download_command"]
              and "inference/*" in rep["engram_download_command"])
        check("DeepSeek hardware verdict uses reference fit", rep["hardware"]["verdict"] == "reference-fit", str(rep["hardware"]))
        check("DeepSeek host cache formula is RAM minus 24 GiB", "--moe-host-gb 40" in rep["hardware"]["launch_suggestion"])
        check("DeepSeek disk requirement includes Engram", rep["hardware"]["disk_required_gib"] > xq.DEEPSEEK_ENGRAM_GIB)

        qw = tmp / "qwen4-fixture"
        make_qwen_fixture(qw)
        qrep = xq.inspect_target(str(qw), hardware_args=(12, 1, 32, 20))
        check("Qwen family detected", qrep["family"]["key"] == "qwen4_moe")
        check("Qwen ngram trellis sidecar parsed",
              qrep["ngram_status"]["present"] and qrep["ngram_status"]["format"] == "exl3_ngram_trellis"
              and qrep["ngram_status"]["codebook"] == "mul1")
        check("Qwen categories exclude vision and host embedding from decoder bytes",
              qrep["quant"]["tensor_bytes_by_category"]["decoder_runtime"] == 1500
              and qrep["quant"]["tensor_bytes_by_category"]["vision_aligner"] == 200
              and qrep["quant"]["tensor_bytes_by_category"]["embedding_host"] == 300)
        check("Qwen hardware report emits a fit estimate", qrep["hardware"]["verdict"] in {"resident-fit-estimate", "host-offload-fit-estimate", "not-fit-estimate"})

        bad = tmp / "bad-mcg"
        bad.mkdir()
        write_json(bad / "config.json", {"model_type": "qwen4_moe"})
        write_json(bad / "quantization_config.json", {"quant_method": "exl3", "codebook": "mcg", "tensor_storage": {}})
        write_json(bad / "model.safetensors.index.json", {"metadata": {"total_size": 1}, "weight_map": {}})
        brep = xq.inspect_target(str(bad))
        check("mcg codebook fails closed", not brep["compatibility"]["compatible"] and any("mul1" in e for e in brep["compatibility"]["errors"]))

        cli = subprocess.run(
            [sys.executable, str(REPO / "tools" / "xe_check_hf_quant.py"), str(ds), "--vram-gb", "32", "--gpus", "2", "--ram-gb", "64", "--json"],
            capture_output=True, text=True,
        )
        payload = json.loads(cli.stdout) if cli.returncode == 0 else {}
        check("CLI --json works offline on a local fixture",
              cli.returncode == 0 and payload.get("family", {}).get("generation") == "1214"
              and payload.get("compatibility", {}).get("compatible") is True,
              cli.stderr)

    print("FAILED" if failures else "ALL PASS")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
