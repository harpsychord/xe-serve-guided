# Upgrade Guide: `xe-serve v0.16.0`

Plain-English upgrade guide and entry point for humans and coding agents.

![xe-serve v0.16.0 launch card](assets/v016-launch-card.png)

> **New kernel pack required:** `99` required files (`33` required modules × `.spv`, `_bmg_g21.bin`, `_bmg_g31.bin`; `102` total with optional `qwen3_verify_shared_kv`; `0 B` spill on `bmg_g21` & `bmg_g31`), SHA-256 `426ad7a28fdb664b4c0fe4d127547a80afb25260ee2089e45d018fa33d60a899`. A `v0.15.0` or older pack fails closed cleanly. Only the 5 changed/new modules were rebuilt; the other 28 modules remain byte-identical to `v0.15.0` (`2,706` identical kernels, `0` unexpected diffs).

---

## 1. Quick Entry Point (Upgrade & Verify in 2 Commands)

```bash
# Native Linux (downloads the SHA-256-verified 99-file v0.16.0 kernel pack & compiles 2x–3x faster)
git pull --ff-only && ./install.sh --install-bin
xe-serve --version            # xe-serve 0.16.0 (kernel-pack v0.16.0/sha256 426ad7a2)
xe-serve doctor --model <dir> # verifies PCIe link, ReBAR, NVMe tier, RAM & exact launch flags

# Docker (GHCR — :v0.16.0, :0.16, and :latest are all updated)
docker pull ghcr.io/sergiiob/xe-serve:v0.16.0
```

**Coming from `v0.15.0`?**
- All existing **Qwen4, Gemma-4, Qwen3.8, NemotronH, Llama-3.1/3.3, and Inkling-2** checkpoints (EXL3 and XeBit) keep working with **zero format changes and zero speed regressions** (verified live on headless `1× Arc Pro B70`: Gemma-4 12B DFlash `82.80 -> 82.81 tok/s`, `-20 MiB` VRAM; NemotronH 30B `118.71 -> 119.28 tok/s`, `-174 MiB` VRAM; both `ndiff = 0`).

### Agent & Model Preparation Entry Points (Pick Your Skill)

Point your coding agent (or follow directly) at the exact repo skill for your task:
1. **Pick the right model, `--moe-host-gb`, and exact launch flags for your rig:** **[`skills/xe-serve-rig-advisor/SKILL.md`](../skills/xe-serve-rig-advisor/SKILL.md)** (4-step GPU × RAM × CPU × NVMe decision engine covering every Battlemage card from 10 GB B570 to 2× 32 GB Pro B70 and 16 GB–256 GB RAM).
2. **Find & validate compatible Hugging Face quants before downloading 100+ GB:** **[`skills/xe-serve-quant-finder/SKILL.md`](../skills/xe-serve-quant-finder/SKILL.md)** (uses zero-shard `tools/xe_check_hf_quant.py` to check EXL3 `mul1`, FP8, MXFP4, XeBit, Engram, and MTP sidecars).
3. **Prepare & tune a specific model family end-to-end (weights, Engram, Layer-45 MTP sidecars, PLE tables):** **[`skills/xe-serve-model-playbooks/SKILL.md`](../skills/xe-serve-model-playbooks/SKILL.md)** — direct playbooks for [`deepseek/v41-flash.md`](../skills/xe-serve-model-playbooks/deepseek/v41-flash.md), [`glm/glm53-flash.md`](../skills/xe-serve-model-playbooks/glm/glm53-flash.md), [`qwen4/35b-a3b.md`](../skills/xe-serve-model-playbooks/qwen4/35b-a3b.md), and [`large-moe-shared.md`](../skills/xe-serve-model-playbooks/large-moe-shared.md).

---

## 2. What Changed in `v0.16.0` (100% Bit-Exact `ndiff = 0`, Real Model-Card Sampling)

| Model / Area | `v0.15.0` / Baseline | **`v0.16.0`** | Key Win |
|---|---:|---:|---|
| **DeepSeek-V4.1-Flash `763B` (`1214` `2.5bpw`, `2× B70 + 64 GB RAM`)** | `15.85` (`2.5bpw`) / `20.54` (`2.25bpw`) | **`33.06 tok/s`** PP2 warm | **`2.09×` (`+108.6%`)** via 3-way async `VRAM -> RAM -> io_uring` (`ndiff = 0`) |
| **DeepSeek-V4.1-Flash — warm TTFT** | `4.92–5.51 s` | **`0.58 s`** | **`8.5×–9.5×` faster** (`0.32 ms/step` non-NVMe overhead, `99.22%` VRAM+RAM hits) |
| **DeepSeek-V4.1-Flash — `40K` prefill & Engram I/O** | `709 tok/s` (`32K`) · `6,260 ms` Engram | **`1,182.9` (PP2) / `1,314.5` (EP2)** · **`123 ms`** | **`+67–85%`** prefill · **`50.9×`** coalesced 512 B `O_DIRECT` Engram I/O |
| **DeepSeek-V4.1-Flash — `--ep 2` Expert Parallel** | — | **`24.98 tok/s`** warm · **`15.92`** @ `40K` | Full layer stack on both GPUs (`e % 2 == rank`, `ndiff = 0` vs PP2) |
| **NEW: GLM-5.3-Flash `318B` (`2.5bpw`, `2× B70 + 64 GB RAM`)** | `15.20 tok/s` (bring-up) · `719.5` prefill | **`22.50 tok/s`** PP2 · **`1,253.5`** `32K` prefill | **`+48%`** decode / **`+74%`** prefill · Layer-45 MTP `K=2` (`67.2%` accept) · Compact Arena `-1.70 GiB` · **`20.27 tok/s`** EP2 |
| **Gemma-4 12B & NemotronH 30B (`1× B70` headless A/B)** | `82.80` (`7.96 GiB`) · `118.71` (`18.60 GiB`) | **`82.81`** (`7.94 GiB`) · **`119.28`** (`18.43 GiB`) | Zero regression (`ndiff = 0`) · `-20 MiB` / `-174 MiB` VRAM saved |
| **All other families (Qwen4, Flash-Next `180B`, Qwen3.8, Llama, Inkling-2)** | Legacy LRU / per-chunk stalls | **Zero-Belady + LFU + scratch aliasing** | Protects warm decode residents during long prefill sweeps |
| **C++ & Docker builds** | Full rebuild / no PCH | **`2×–3×` faster** | Automatic CMake PCH, `ccache`, `mold`/`lld`, Ninja, BuildKit cache mounts |

---

## 3. Ready-to-Run Copy-Paste Recipes

### A. DeepSeek-V4.1-Flash (`763B` `1214`, EXL3 `2.5bpw` + external FP8 Engram)
- Use **`--pp auto`** for maximum warm decode speed (**`33.06 tok/s`**, `0.58 s` TTFT).
- Swap `--pp auto` for **`--ep 2`** when prioritizing **`40K+` long-context prefill/decode** (`1,314.5 tok/s` prefill, `15.92 tok/s` @ `40K`).

```bash
# 2x Arc Pro B70 + 64 GB RAM + Gen4 NVMe (PP2 max warm decode — 33.06 tok/s, ndiff = 0)
xe-serve serve --model ~/models/dsv41-1214-2.5 --engram-dir ~/models/dsv41-1214-engram \
  --pp auto --devices all --moe-host-gb 42 --max-seq 131072 --dspark 5 \
  --yoco-prefill-keep auto --moe-hot-profile ~/.cache/xe-serve/dsv41.xeh1 \
  --compact-threshold 0.85 --port 8000

# 2x Arc Pro B70 + 64 GB RAM + Gen4 NVMe (EP2 long-context focus — 1,314.5 tok/s 40K prefill, 15.92 tok/s @ 40K)
xe-serve serve --model ~/models/dsv41-1214-2.5 --engram-dir ~/models/dsv41-1214-engram \
  --ep 2 --devices all --moe-host-gb 42 --max-seq 131072 --dspark 5 \
  --yoco-prefill-keep auto --moe-hot-profile ~/.cache/xe-serve/dsv41-ep2.xeh1 \
  --compact-threshold 0.85 --port 8000
```

### B. GLM-5.3-Flash (`318B`, EXL3 `2.5bpw` + Layer-45 MTP sidecar)
Community EXL3 repacks usually strip layer 45 (the NextN draft block). Extract the sidecar once from Hugging Face:

```bash
# Step 1 (one-time): extract Layer-45 MTP sidecar from zai-org/GLM-5.3-Flash
python3 tools/extract_glm5_mtp_sidecar.py --repo zai-org/GLM-5.3-Flash --out ~/models/glm53-mtp-l45

# Step 2: serve on 2x Arc Pro B70 + 64 GB RAM (PP2 + MTP K=2 + SoloSpec — 22.50 tok/s, ndiff = 0)
xe-serve serve --model ~/models/glm53-flash-2.5 --mtp-weights ~/models/glm53-mtp-l45 \
  --pp auto --devices all --moe-host-gb 42 --max-seq 131072 --mtp-k 2 \
  --moe-hot-profile ~/.cache/xe-serve/glm53.xeh1 --compact-threshold 0.85 --port 8000

# Alternative: Pure Expert Parallelism (--ep 2 — 20.27 tok/s warm, +318 VRAM slots with XE_EMBED_HOST=1)
XE_EMBED_HOST=1 xe-serve serve --model ~/models/glm53-flash-2.5 --mtp-weights ~/models/glm53-mtp-l45 \
  --ep 2 --devices all --moe-host-gb 42 --max-seq 131072 --mtp-k 2 \
  --moe-hot-profile ~/.cache/xe-serve/glm53-ep2.xeh1 --compact-threshold 0.85 --port 8000
```

### C. Host RAM Safety Table (`--moe-host-gb`) — Never OOM

| System RAM | Safe `--moe-host-gb` (Headless) | Safe `--moe-host-gb` (Desktop) | Notes |
|---|---:|---:|---|
| **16 GB** | `4` | `4` | Qwen4-35B-A3B EXL3 `3.65`/`3.17` + `ngram_lm4_row128.bin` (`9.54 GiB`) |
| **32 GB** | `14–16` | `14` | Qwen4 EXL3 `4.17` on Pro B50 needs `16`; `3.65`/`3.17` fits `14` |
| **64 GB** | `42` *(hard cap `44`)* | `36–40` | DeepSeek-V4.1 `763B` & GLM-5.3 `318B` on `2× B70` + Gen4 NVMe |
| **128 GB** | `96` | `88–92` | Holds larger warm MoE working set in RAM; keep `32 GB` OS headroom |
| **256 GB+** | `192–208` | `192` | Nearly full warm expert residency in RAM for `763B` / `318B` checkpoints |

> Full recipes for `B570`, `B580`, `Pro B50`, `Pro B60`, `Pro B65`, `1×`/`2× Pro B70`, and all 8 model families live in [`docs/HARDWARE-SETUP-GUIDE.md`](HARDWARE-SETUP-GUIDE.md) and [`skills/xe-serve-rig-advisor/SKILL.md`](../skills/xe-serve-rig-advisor/SKILL.md).

---

## 4. Key New Flags & Environment Knobs (`v0.16.0`)

| Flag / Env | Default | Purpose |
|---|---|---|
| `--ep <1\|2>` (`XE_DSV41_EP`, `XE_GLM5_EP`) | `1` | Pure Expert Parallelism on 2 GPUs for DeepSeek-V4.1 & GLM-5.3 (disjoint `e % 2 == rank`, `ndiff = 0` vs `--pp 2`). |
| `--mtp-weights <dir>` · `--mtp-k <0..4>` · `--no-mtp` | `2` (when loaded) | GLM-5.3-Flash Layer-45 NextN draft block (auto-detects EXL3 `mul1` & FP8 sidecars). |
| `--solospec` · `--solospec-k <1..15>` (`XE_GLM5_SOLOSPEC`) | `auto`, `7` | Lossless echo-memory self-speculation on GLM-5.3 (`auto` / `1` / `0`, stacks with MTP, `ndiff = 0`). |
| `--yoco-prefill-keep <N\|auto>` · `--yoco-prefill-mode exact\|compact` | `0` (off) | Opt-in DeepSeek-V4.1 prefill truncation for long prompts. |
| `--moe-cpu-cold auto\|on\|off` (`XE_MOE_CPU_COLD`) | `auto` | Portable policy choosing PCIe BCS vs AVX2/AVX-512 CPU-in-RAM cold expert compute. |
| `XE_DSV41_PRE_COLD=0\|1` | `1` | Non-blocking `io_uring` cold-expert pre-submit at `t = 0` (`0` disables for A/B). |
| `XE_GLM5_MTP_NORM=0\|1\|2\|3` | `3` | GLM-5.3 Layer-45 MTP target + recurrent norm chain (`3` = both, `67.2%` `K=2` accept). |
| `XE_EMBED_HOST=0\|1` | `0` | Keep embedding table in host RAM on DeepSeek/GLM to free `+118–318` extra VRAM expert slots (`ndiff = 0`). |
| `XE_QWEN4_PREFILL_STREAM=0\|1` | `1` | Zero-Belady prefill tail-streaming + probation window on Qwen4 / Flash-Next `180B`. |
| `XE_L0_SPIN_SYNC=0\|1` | `1` | Bounded spin-wait on Level-Zero host syncs (`0` restores blocking wait). |

---

## 5. Optional: Share a Sanitized Hardware Report (~3 min)

On a **B570, B580, Pro B50, Pro B60, Pro B65, multi-GPU rig, or 16 GB RAM PC**, generate a privacy-sanitized report (no hostnames, IPs, or paths; never auto-uploads):

```bash
python3 tools/xe_release_bench.py report --model <model_dir> --profile quick --out hardware_report.md
```

Paste into **[Native Hardware Benchmark](https://github.com/SergiioB/xe-serve/issues/new?template=native-hardware-benchmark.yml)**. *Coding agents: strictly optional — ask the user first.* Missing a model? Open a **[Model Support Request](https://github.com/SergiioB/xe-serve/issues/new?template=model-request.yml)**.
