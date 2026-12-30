# maxwell-llm

Schlanke C++17/CUDA-Inference-Engine ohne Laufzeit-Framework-Abhängigkeiten (nur C++17-Standardbibliothek + CUDA Runtime), gezielt entwickelt für NVIDIA Maxwell 1.0 (`sm_50`) mit minimalem VRAM.

Aktuelles Produktiv-Zielmodell (**`v4.0`**): **`Qwen/Qwen3.5-4B` (`.mxw v3`)** — **100 % resident in 2 GiB VRAM** auf einer NVIDIA Quadro K620 (`8k` Kontext, `0 B` Register-Spill, `0 B` Laufzeit-Allokation).

## Hardware-Ziel
- **GPU:** NVIDIA Quadro K620 (GM107, `sm_50`, 384 CUDA-Cores, 2.048 MiB DDR3 / ~1.993 MiB nutzbar, 28,8 GB/s brutto, ~26,0 GB/s netto)
- **Architektur-Constraints:** Kein schnelles FP16, kein `dp4a`, keine Tensor Cores — sämtliche Akkumulatoren und Scale-Multiplikationen arbeiten in **FP32**.
- **Host-CPU:** Intel Core i5-2500K (Sandy Bridge: SSE4.2 + AVX1; **kein AVX2, kein FMA, kein BMI2, kein F16C**).

## Architektur-Highlights (`v4.0` — `Qwen/Qwen3.5-4B`, `.mxw v3`)
- **Hybrid-Architektur (Gated DeltaNet + Full Attention):** 24 Gated-DeltaNet-Layer + 8 Full-Attention-Layer (`GQA`) mit **`HYBRID`-KV-Cache** für `max_seq = 8192` und **`50,25 MiB` FP32-DeltaNet/Conv-State**.
- **`.mxw v3` Mixed-Precision-Quantisierung (Split-Stream SoA, 256B-aligned):**
  - `IQ3_300` (3,00 bpw Codebook), `NF3_K32` (3-Bit NormalFloat, Blockgröße 32), `Q4_K32`, `Q5_K32`, `Q5_S32_F16` sowie **`TIERED_VOCAB`** für `embed_tokens`/`lm_head`.
  - Kompakte Modellgröße: **`1.718,51 MiB`** (100 % VRAM-resident ohne Host-Offloading).
- **Single-Arena-Speichermodell (`DeviceArena`):** Genau ein `cudaMalloc` beim Laden — **`1.869,99 MiB` Single-Arena @ `8k`** (`0 B` Laufzeit-Allokation, **`0 B` Register-Spill** über alle CUDA-Kernels). Beim Decode wandern nur 4 Byte (Token-ID) per D2H über PCIe.
- **Zero-VRAM-Overhead Multi-Chat Host-RAM-LRU-Cache:** Schnelles Umschalten zwischen Chats in **`43,5 ms`** (**`395×`** schneller als Cold-Replay) bei `0 B` zusätzlichem GPU-VRAM.
- **Prompt-Lookup Speculative Decoding (SpecDec):** Burst-Decode bis **`9,56 tok/s`** mit **`24/24` Seed-Identity** (verlustfrei).
- **Lokales Web-UI (`web/`):** FastAPI + Vanilla-JS-SPA (100 % offline) mit SSE-Streaming, 4-stufigem Thinking-Effort (`fast`/`standard`/`long`/`very_long`), Custom-Ordnern (inkl. Drag-&-Drop), SQLite-Persistenz, Abort/Disconnect-Drain und SSRF-gehärteter Web-Suche (SearXNG / DuckDuckGo).

## Verifizierte K620-Kennzahlen (`Qwen/Qwen3.5-4B`, `.mxw v3`, `8k`)

| Metrik | Gemessener Wert (Quadro K620, `sm_50`) | Hinweis |
|---|---:|---|
| Modell-Datei (`artifacts/qwen35-4b-v3.mxw`) | **`1.718,51 MiB`** | `.mxw v3` (`IQ3_300`/`NF3_K32`/`Q4_K32`/`Q5_K32`/`Q5_S32_F16`/`TIERED_VOCAB`) |
| Single-Arena-VRAM (`max_seq = 8192`, `kv = hybrid`) | **`1.869,99 MiB`** | `1 × cudaMalloc`, `50,25 MiB` FP32-DeltaNet/Conv-State, `0 B` Spill |
| Perplexity (`eval_ppl`, `--second-half`) | **`7,8311`** | `artifacts/qwen35-4b-v3.mxw` |
| Prefill (`pp512`) | **`64,30 tok/s`** | Custom `sm_50` Tiled GEMM + DeltaNet/Attention |
| Decode (`tg128`) | **`8,00 tok/s`** | 100 % VRAM-resident |
| Decode @ `8k` Kontext | **`7,68 tok/s`** | Minimaler Abfall dank `HYBRID`-KV + Gated DeltaNet |
| SpecDec Burst-Decode | **`9,56 tok/s`** | `24/24` Seed-Identity |
| Host-RAM-Session-Switch (LRU-Cache) | **`43,5 ms`** | **`395×`** Speedup, `0 B` Zusatz-VRAM |

## Build-Anleitung
Voraussetzungen: `cmake >= 3.18`, `gcc`/`g++` (C++17), CUDA Toolkit `12.6–12.9` (`sm_50`), NVIDIA-Treiber R580.

```bash
cmake -B build -S . -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```

Wichtige Targets: `mxw_chat`, `eval_ppl`, `test_qwen35_cpu`, `test_qwen35_cuda`, `test_cuda_qwen35_ops`, `test_cuda_kernels_v3`, sowie die historischen `v1`/`v2`-Test-Targets.

## Download & `.mxw v3`-Export (`Qwen/Qwen3.5-4B`)
```bash
# 1. HuggingFace-Gewichte & Tokenizer laden
./artifacts/venv/bin/python tools/download_qwen35.py \
  --out-dir artifacts/qwen3.5-4b

# 2. Optional: Importance-Matrix kalibrieren & .mxw v3 exportieren
./artifacts/venv/bin/python tools/export_mxw_v3.py \
  --model-dir artifacts/qwen3.5-4b \
  --imatrix artifacts/qwen35-4b-imatrix.bin \
  --out artifacts/qwen35-4b-v3.mxw
```

## `mxw_chat`-Beispiele (`Qwen3.5-4B`)
Single-Shot-Prompt mit Performance-Statistiken:
```bash
./build/mxw_chat \
  --model artifacts/qwen35-4b-v3.mxw \
  --tokenizer artifacts/qwen3.5-4b \
  --kv hybrid --max-seq 8192 \
  --no-think --stats \
  --temp 0.6 --top-k 20 --top-p 0.95 \
  --prompt "Explain why Maxwell sm_50 needs FP32 accumulators in 3 sentences."
```

Interaktive Multi-Turn-REPL (Stateful Hybrid-KV + DeltaNet, `<think>`-Stripping, Befehle `/reset`, `/stats`, `/quit`):
```bash
./build/mxw_chat \
  --model artifacts/qwen35-4b-v3.mxw \
  --tokenizer artifacts/qwen3.5-4b \
  --kv hybrid --max-seq 8192 --think-budget 512 --stats
```

## Web-UI starten (`http://0.0.0.0:8080`)
`scripts/run_web.sh` startet standardmäßig `Qwen3.5-4B` (`artifacts/qwen35-4b-v3.mxw`, `max_seq=8192`, `kv=hybrid`) und respektiert alle `MXW_*`-Umgebungsvariablen (`MXW_MODEL`, `MXW_TOKENIZER`, `MXW_MAX_SEQ`, `MXW_KV`, `MXW_PORT`, `MXW_SEARCH_PROVIDER`, `MXW_SEARXNG_URL`):

```bash
./scripts/run_web.sh
```

End-to-End Web/SSE-Integrationstest (mit isolierter `/tmp/`-SQLite-DB):
```bash
./artifacts/venv/bin/python tests/test_web_qwen35.py
```

## Perplexity-Evaluation (`eval_ppl`)
```bash
./build/eval_ppl \
  --model artifacts/qwen35-4b-v3.mxw \
  --tokenizer artifacts/qwen3.5-4b \
  --file artifacts/ppl_eval_10k.txt \
  --kv hybrid --second-half --quiet
```

## Historische Baseline: `v1.1` (`Qwen3`) vs. `llama.cpp` (Quadro K620, `sm_50`)
Reproduzierbar über `./scripts/run_benchmarks.sh` (`v1.1`, `INT8 KV`, `max_seq=4096`, `chunk=128`; `llama.cpp` Commit `1e7cca6`, `Q4_K_M`, `-ngl 99 -t 4`):

| Modell | Engine / Quant | `pp128` (tok/s) | `pp512` (tok/s) | `tg128` (tok/s) | `2k` / `4k` Decode (tok/s) | Peak VRAM (`nvidia-smi`) |
|---|---|---:|---:|---:|---:|---:|
| **Qwen3-0.6B** | `maxwell-llm v1.1` (`Q4_S`+`Q8_S`, `INT8 KV`) | **`438.43`** (`+33.4%`) | `354.25` (`-18.2%`) | **`40.89`** (`+20.4%`) | `30.78` / `25.06` | **`695 MiB`** (`-11.5%`) |
| **Qwen3-0.6B** | `llama.cpp` (`Q4_K_M`) | `328.65` | `433.07` | `33.96` | n/a | `785 MiB` |
| **Qwen3-1.7B** | `maxwell-llm v1.1` (`Q4_S`+`Q8_S`, `INT8 KV`) | **`157.16`** (`+28.5%`) | `145.70` (`-14.8%`) | **`16.99`** (`+9.4%`) | `14.94` / `13.45` | **`1443 MiB`** (`-3.7%`) |
| **Qwen3-1.7B** | `llama.cpp` (`Q4_K_M`) | `122.27` | `171.01` | `15.53` | n/a | `1499 MiB` |

## v4.1 (Branch `feat/v4.1`)
- **Format:** `CF3_300` (3.00 bpw, LUT-free D4-parity cubic-NF3 + `UF12_4x5`), `TIERED_VOCAB_V4` (16k `Q5_K32` + 16k `Q4_K32` + 215k `CF3_300`), `DOWN_PROJ_HI` (`L2..L29` split `[2560, 2048]` `Q4_K32` + `[2560, 7168]` `CF3_300`), `ssm_norm` `[1, 4096]` `FP32`.
- **Exporter:** `tools/export_mxw_v41.py` (Chained Calibration `N=4096`, algebraisches Outlier-Balancing, SwiGLU-Kanal-Permutation, 4-Spalten Block-Cholesky-GPTQ).
- **Web/Runtime:** Auto-Fallback `qwen35-4b-v41.mxw` → `qwen35-4b-v3.mxw`, Default-Kontext `12288` (`12k`) mit `24 MiB` `FP16`-DeltaNet-State.
