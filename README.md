# maxwell-llm

Schlanke C++17/CUDA-Inference-Engine für Qwen3-Modelle ohne Laufzeit-Framework-Abhängigkeiten (nur C++17-Standardbibliothek + CUDA Runtime), gezielt entwickelt für NVIDIA Maxwell 1.0 (`sm_50`).

## Hardware-Ziel
- **GPU:** NVIDIA Quadro K620 (GM107, `sm_50`, 384 CUDA-Cores, 2.048 MB DDR3 / ~1.993 MiB nutzbar, 28,8 GB/s brutto, ~26,0 GB/s netto)
- **Architektur-Constraints:** Kein schnelles FP16, kein `dp4a`, keine Tensor Cores — sämtliche Akkumulatoren und Block-Scales arbeiten in **FP32**.
- **Host-CPU:** Intel Core i5-2500K (Sandy Bridge: SSE4.2 + AVX; **kein AVX2, kein FMA, kein BMI2**).

## Architektur-Highlights
- **`.mxw`-Format (Split-Stream SoA):** 256-Byte-alignte Gewichts-Tensoren ohne Runtime-Repacking. Layer-Linears in `Q4_S` (symmetrische 4-Bit-Gewichte, Blockgröße 32, FP32-Scales), tied `embed_tokens`/`lm_head` in `Q8_S`.
- **Single-Arena-Speichermodell (`DeviceArena`):** Genau ein `cudaMalloc` beim Laden (Zero-Allocation-Hot-Path während Prefill und Decode). Beim Decode wandern nur 4 Byte (Token-ID) per D2H über PCIe.
- **Custom `Q4_S` / `Q8_S` GEMV & `Q4_S` GEMM (kein cuBLAS):**
  - Decode (`gemv_q4_f32` / `gemv_q8_f32`): bis `25,70 GB/s` (98,9 % der gemessenen Netto-DDR3-Bandbreite).
  - Chunked Prefill (`gemm_q4_f32`): Tiled `128×64×32` mit Software-Prefetch + `64×32`-Small-N-Pfad, `0 B` Register-Spill, bis `498,04 GFLOP/s` auf GM107.
- **INT8-KV Split-K Flash-Decoding:** Symmetrischer per-head-per-token INT8-KV-Cache (`231,0 MiB` für 4k Kontext) mit Online-Softmax + Combine-Kernel für GQA 2:1.

## Build-Anleitung
Voraussetzungen: `cmake >= 3.18`, `gcc`/`g++` (C++17), CUDA Toolkit `12.6–12.9` (`sm_50`), NVIDIA-Treiber R580.

```bash
cmake -B build -S .
cmake --build build -j$(nproc)
```

Gebaute Targets: `test_cpu_ref`, `test_cuda_kernels`, `test_cuda_engine`, `mxw_chat`.

## Modell-Export (`.mxw`)
Exportiert HuggingFace-`safetensors` (Standard: `Q4_S` für Linears, `Q8_S` für `embed_tokens`/`lm_head`):

```bash
python3 tools/export_mxw.py \
  --model-dir artifacts/qwen3-1.7b \
  --output artifacts/qwen3-1.7b.mxw
```

## `mxw_chat`-Beispiele
Single-Shot-Prompt mit Performance-Statistiken:
```bash
./build/mxw_chat \
  --model artifacts/qwen3-1.7b.mxw \
  --tokenizer artifacts/qwen3-1.7b \
  --no-think --stats \
  --prompt "Explain why Maxwell sm_50 needs FP32 accumulators in 3 sentences."
```

Interaktive Multi-Turn-REPL (KV-Cache-Reuse per Delta-Prefill, Befehle `/reset`, `/stats`, `/quit`):
```bash
./build/mxw_chat \
  --model artifacts/qwen3-1.7b.mxw \
  --tokenizer artifacts/qwen3-1.7b \
  --kv int8 --max-seq 4096 --stats
```

## Benchmarks vs. `llama.cpp` (Quadro K620, `sm_50`)
Reproduzierbar über `./scripts/run_benchmarks.sh` (`INT8 KV`, `max_seq=4096`, `chunk=128`; `llama.cpp` Commit `1e7cca6`, `Q4_K_M`, `-ngl 99 -t 4`):

| Modell | Engine / Quant | `pp128` (tok/s) | `pp512` (tok/s) | `tg128` (tok/s) | `2k` / `4k` Decode (tok/s) | Peak VRAM (`nvidia-smi`) |
|---|---|---:|---:|---:|---:|---:|
| **Qwen3-0.6B** | `maxwell-llm` (`Q4_S`+`Q8_S`, `INT8 KV`) | **`439.17`** (`+33.6%`) | `354.87` (`-18.1%`) | **`41.07`** (`+20.9%`) | `30.90` / `25.15` | **`695 MiB`** (`-11.5%`) |
| **Qwen3-0.6B** | `llama.cpp` (`Q4_K_M`) | `328.65` | `433.07` | `33.96` | n/a | `785 MiB` |
| **Qwen3-1.7B** | `maxwell-llm` (`Q4_S`+`Q8_S`, `INT8 KV`) | **`156.98`** (`+28.4%`) | `145.47` (`-14.9%`) | **`16.97`** (`+9.3%`) | `14.94` / `13.46` | **`1443 MiB`** (`-3.7%`) |
| **Qwen3-1.7B** | `llama.cpp` (`Q4_K_M`) | `122.27` | `171.01` | `15.53` | n/a | `1499 MiB` |
