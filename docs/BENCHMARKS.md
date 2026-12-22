# BENCHMARKS – maxwell-llm

Hardware-Referenz: NVIDIA Quadro K620 (GM107, `sm_50`, 2.048 MB DDR3 / 1.993 MiB nutzbar, 28,8 GB/s brutto) + Intel Core i5-2500K (Sandy Bridge: SSE4.2 + AVX, kein AVX2/FMA/BMI2).

## 1. Idle-VRAM & Headless-Status
| Datum | Treiber | CUDA | Idle VRAM (MiB) | Laufende GPU-Prozesse | Status |
|---|---|---|---|---|---|
| 2026-12-22 | `580.196.07` (headless, proprietär) | `12.8.93` | `2` / `2048` | Keine (`No running processes found`) | Bestanden (< 20 MiB) |

## 2. Reale Netto-DDR3-Bandbreite (`tests/bench_bandwidth.cu`)
Kompiliert mit: `nvcc -O3 -arch=sm_50` (D2D `float4` Copy-Kernel, 50 Iterationen nach 5 Warmup-Läufen, gemessen mit `cudaEventRecord`).

| Transfergröße (MB) | Richtung | Gemessene Zeit (ms) | Gemessene Bandbreite (GB/s) | Effizienz vs. 28,8 GB/s brutto |
|---|---|---|---|---|
| 64 | D2D | `5.148` | `26.07` | `90.5%` |
| 128 | D2D | `10.304` | `26.05` | `90.5%` |
| 256 | D2D | `20.658` | `25.99` | `90.2%` |

## 3. `llama.cpp` Baseline (`artifacts/llama.cpp`, Commit `1e7cca6`)
Build-Flags: `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=50 -DLLAMA_CURL=OFF -DGGML_AVX2=OFF -DGGML_FMA=OFF -DGGML_F16C=OFF -DGGML_AVX512=OFF -DGGML_BMI2=OFF -DGGML_NATIVE=OFF` (CPU-Variante: `-msse4.2;-mavx`).
Laufparameter: `llama-bench -p 128,512 -n 128 -ngl 99 -t 4`, Peak-VRAM via `nvidia-smi` (100 ms Polling).

| Modell | Quantisierung | Größe / Params | `pp128` (tok/s) | `pp512` (tok/s) | `tg128` (tok/s) | Peak VRAM (MiB) |
|---|---|---|---|---|---|---|
| Qwen3-0.6B | Q4_K_M | 372.65 MiB / 596.05 M | `328.65 ± 0.25` | `433.07 ± 0.13` | `33.96 ± 0.00` | `785` |
| Qwen3-1.7B | Q4_K_M | 1.03 GiB / 1.72 B | `122.27 ± 0.25` | `171.01 ± 0.11` | `15.53 ± 0.00` | `1499` |
