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

## 4. CUDA-Kernel B1: `gemv_q4_f32` / `gemv_q8_f32` (`tests/test_cuda_kernels.cu`)
`nvcc -O3 -arch=sm_50`, `rows_per_warp=2`, `__launch_bounds__(256,4)` (64 Regs; Q8 spillt 40 B lokal), `cudaEventRecord`, Gewichtskopien rotiert (> 96 MB, L2 umgangen). Bytes = qs + Scales + x + y. Toleranz `max|Δ|/max(1,max|ref|) < 1e-4`; Gate >= 19,5 GB/s (75 % von 26,0).

| Shape | Typ | max rel. Fehler | GB/s | % von 26,0 |
|---|---|---:|---:|---:|
| 0.6B k/v_proj 1024×1024 | Q4 | 9,9e-8 | 18,77 | 72,2 (nicht gegatet, Launch-dominiert) |
| 0.6B q_proj 2048×1024 | Q4 | 1,1e-7 | 19,91 | 76,6 |
| 0.6B o_proj 1024×2048 | Q4 | 9,3e-8 | 21,22 | 81,6 |
| 0.6B gate/up 3072×1024 | Q4 | 1,1e-7 | 20,58 | 79,2 |
| 0.6B down 1024×3072 | Q4 | 1,0e-7 | 23,36 | 89,8 |
| 1.7B q/o 2048×2048 | Q4 | 9,7e-8 | 22,28 | 85,7 |
| 1.7B gate/up 6144×2048 | Q4 | 8,5e-8 | 23,13 | 89,0 |
| 1.7B down 2048×6144 | Q4 | 1,1e-7 | 22,80 | 87,7 |
| 0.6B lm_head 151936×1024 | Q8 | 1,1e-7 | 25,70 | 98,9 |
| 1.7B lm_head 151936×2048 | Q8 | 1,2e-7 | 25,48 | 98,0 |
| 2048×1024 | Q8 | 1,3e-7 | 22,86 | 87,9 |

Occupancy: K≤3072 → 4 Blöcke/SMM (32 Warps); K=6144 (27.648 B Shmem) → 2 Blöcke/SMM.

## 5. CUDA-Engine B2 (`Qwen3-0.6B`, `FP32 KV`, `tests/test_cuda_engine.cpp`)
`artifacts/qwen3-0.6b.mxw` (`Q4_S` Layer-Linears, `Q8_S` tied `embed_tokens`/`lm_head`), `max_seq_len=4096`, `nvcc -O3 -arch=sm_50`, Prompt `"The capital of France is"` (5 Tokens) + 32 Greedy-Schritte.

| Metrik | Wert | Referenz / Hinweis |
|---|---:|---|
| Logit `max_abs_err` vs. CPU | `8.2016e-05` | `max_rel_err = 5.084e-06`, `mean_rel = 1.966e-06` |
| Teacher-forced Top-1 Match | `37/37` | 5 Prompt + 32 Greedy-Schritte |
| Freilauf (CUDA `prefill` + Greedy vs. CPU) | `32/32` | `compute_logits=false` für Zwischen-Tokens |
| Sampling (64 Ziehungen, `T=0.8`, `top_k=40`, `top_p=0.9`) | `0` außerhalb Top-40 | 26 distinct; `fixed-seed=42`: 30 distinct |
| F6 `lm_head` Q8 allein (`151936×1024`, 175,0 MB) | `7.341 ms` (`23.84 GB/s`) | B1 `gemv_q8_f32`: `6.825 ms` (`25.65 GB/s`), `max|Δ|=0` |
| F6 `final_rms_norm` + `lm_head` + `argmax_final` | `7.359 ms` (`23.78 GB/s`) | 1-Block-`final_rms_norm` in 4-KiB-Scratch |
| Decode-Speed (128 Tokens, Greedy, 4B D2H/Token) | **`41.30 tok/s`** (`24.21 ms/Token`) | `llama.cpp` `tg128`: `33.96 tok/s` |
| Peak-VRAM (`cudaMemGetInfo` Delta) | `1326.4 MiB` | Arena: `429.7` Gew. + `896.0` FP32-KV + `0.70` Akt. MiB |
| Peak-VRAM (`nvidia-smi`) | `1355 MiB` | vor Laden: `29 MiB` |

## 6. CUDA-Engine Phase 5A (`INT8 KV`, Split-K GQA 2:1, `max_seq_len=4096`, `tests/test_cuda_engine.cpp`)
`nvcc -O3 -arch=sm_50`, symmetrischer per-head-per-token INT8-KV-Cache (`231.0 MiB` @ 4k), GQA-2:1 Split-K Flash-Decoding mit Online-Softmax + Combine-Kernel (`regs=40`, `static_smem=4160 B`, `local(spill)=0 B`). Isolierter Split-K-Unit-Test (`len = 1, 37, 256, 257, 300, 1024, 4096`): alle `OK` (`rel <= 2.235e-08` @ `300`, `<= 9.313e-09` @ `4096`).

### 6.1 `Qwen3-0.6B` (`artifacts/qwen3-0.6b.mxw`, `429.69 MiB`)
| Metrik | Wert | Referenz / Hinweis |
|---|---:|---|
| Logit `max_abs_err` vs. CPU (`INT8 KV`) | `5.2738e-01` | `max_rel_err = 2.468e-02`, `mean_rel = 1.249e-02` |
| Teacher-forced Top-1 Match (`INT8 KV`) | `37/37` | 5 Prompt + 32 Greedy-Schritte |
| Freilauf (CUDA `prefill` + Greedy vs. CPU) | `32/32` | Text 100 % identisch |
| Regression `FP32 KV` (5 Prompt-Tokens) | `5/5` Top-1 | `max_rel = 5.114e-06` |
| Sampling (64 Ziehungen, `T=0.8`, `top_k=40`, `top_p=0.9`) | `0` außerhalb Top-40 | 24 distinct; `fixed-seed=42`: 30 distinct |
| Decode-Speed kurz (`tg128`, `pos 5..132`) | **`40.94 tok/s`** (`24.43 ms/Token`) | `llama.cpp` `tg128`: `33.96 tok/s` |
| Decode-Speed 2k (`64 tok @ pos 2049..2112`) | `30.86 tok/s` (`32.41 ms/Token`) | |
| Decode-Speed 4k (`64 tok @ pos 4001..4064`) | `25.11 tok/s` (`39.82 ms/Token`) | `pos=4095 finite=OK` |
| Peak-VRAM (`cudaMemGetInfo` Delta) | `661.5 MiB` | Arena: `429.7` Gew. + `231.0` KV + `0.82` Akt. MiB |
| Peak-VRAM (`nvidia-smi`) | `691 MiB` | vor Laden: `29 MiB` (`llama.cpp`: `785 MiB`) |

### 6.2 `Qwen3-1.7B` (`artifacts/qwen3-1.7b.mxw`, `1174.34 MiB`, `310` Tensoren)
| Metrik | Wert | Referenz / Hard Gate |
|---|---:|---|
| Decode-Speed kurz (`tg128`, `pos 5..132`) | **`17.00 tok/s`** (`58.82 ms/Token`) | `llama.cpp` `tg128`: `15.53 tok/s` (`+9.5 %`) |
| Decode-Speed 2k (`64 tok @ pos 2049..2112`) | `14.97 tok/s` (`66.82 ms/Token`) | |
| Decode-Speed 4k (`64 tok @ pos 4001..4064`) | `13.48 tok/s` (`74.20 ms/Token`) | `pos=4095 finite=OK` |
| Sampling (64 Ziehungen, `T=0.8`, `top_k=40`, `top_p=0.9`) | `0` außerhalb Top-40 | 25 distinct; `fixed-seed=42`: 29 distinct |
| Peak-VRAM (`cudaMemGetInfo` Delta) | `1408.2 MiB` | nach Load: `1406.2 MiB` (Arena: `1174.3` Gew. + `231.0` KV + `0.84` Akt. MiB) |
| Peak-VRAM (`nvidia-smi`) | **`1435 MiB`** | vor Laden: `27 MiB`; Hard Gate `<= 1760 MiB` (`llama.cpp`: `1499 MiB`) |

## 7. CUDA-Engine Phase 5C (Chunked Prefill: Custom `gemm_q4_f32` & Batched Causal GQA-2:1 Attention)
`nvcc -O3 -arch=sm_50`, kein cuBLAS, genau ein `cudaMalloc` (`DeviceArena`), kein FP16-Math, kein `dp4a`. Alle GEMM-Kernel: `local(spill)=0 B`.
- `gemm_q4_128x64` (`N > 32`): `regs=89` (`_rs`: `80`), `static_smem=25600 B`, `2 blk/SMM (16 warps)`, Software-Prefetch + `uint2` Q4_S-Loads.
- `gemm_q4_64x32` (`N <= 32`): `regs=48` (`_rs`: `47`), `static_smem=13312 B`, `4 blk/SMM (16 warps)`.

### 7.1 Isolierter `gemm_q4_f32`-Unit-Test (`tests/test_cuda_kernels.cu`)
| Shape | M | N | K | resid | `max_rel` (`< 1e-4`) | GFLOP/s | Status |
|---|---:|---:|---:|:---:|---:|---:|:---:|
| `odd N=1 K=1024` | 1024 | 1 | 1024 | no | `8.362e-07` | `9.48` | OK |
| `odd N=7 K=1024` | 2048 | 7 | 1024 | no | `1.180e-06` | `75.13` | OK |
| `odd M=777 N=29 K=128` | 777 | 29 | 128 | no | `4.616e-07` | `158.63` | OK |
| `odd M=777 N=29 rs` | 777 | 29 | 128 | yes | `2.489e-07` | `141.75` | OK |
| `odd N=29 K=2048` | 2048 | 29 | 2048 | no | `1.349e-06` | `264.69` | OK |
| `odd M=777 N=67 K=128` | 777 | 67 | 128 | no | `3.256e-07` | `163.32` | OK |
| `odd M=777 N=67 rs` | 777 | 67 | 128 | yes | `1.744e-07` | `148.55` | OK |
| `0.6B q_proj N=64` | 2048 | 64 | 1024 | no | `1.263e-06` | `439.27` | OK |
| `0.6B q_proj N=128` | 2048 | 128 | 1024 | no | `1.021e-06` | `460.37` | OK |
| `0.6B gate/up N=128` | 3072 | 128 | 1024 | no | `1.097e-06` | `493.70` | OK |
| `1.7B q/o N=64` | 2048 | 64 | 2048 | no | `1.564e-06` | `440.87` | OK |
| `1.7B q/o N=128` | 2048 | 128 | 2048 | no | `1.433e-06` | `468.42` | OK |
| `1.7B o+resid N=128` | 2048 | 128 | 2048 | yes | `1.737e-06` | `465.33` | OK |
| `1.7B gate/up N=128` | 6144 | 128 | 2048 | no | `1.476e-06` | **`498.04`** | OK |
| `1.7B down N=128` | 2048 | 128 | 6144 | no | `2.511e-06` | `477.09` | OK |
| `1.7B down+rs N=128` | 2048 | 128 | 6144 | yes | `2.925e-06` | `458.30` | OK |

### 7.2 End-to-End Prefill-Äquivalenz & Benchmarks (`INT8 KV`, `max_seq=4096`, `chunk=128`)
- **Äquivalenz (`prefill()` vs. token-weises `forward_token()` + 16 Greedy-Folgetokens):**
  - `Qwen3-0.6B` `INT8 KV`: `count=5` (`rel=1.032e-02`, `16/16`), `count=37` (`rel=8.712e-03`, `16/16`), `count=150` (`rel=7.141e-03`, `16/16`), `multi(13+135@13)` (`rel=1.189e-02`, `16/16`) — alle `MATCH [OK]`.
  - `Qwen3-0.6B` `FP32 KV`: `count=5` (`rel=4.301e-06`, `16/16`), `count=37` (`rel=1.789e-06`, `16/16`), `count=150` (`rel=1.573e-06`, `16/16`), `multi(13+135@13)` (`rel=1.057e-06`, `16/16`) — alle `MATCH [OK]`.
  - `Qwen3-1.7B` `INT8 KV`: `count=5` (`rel=4.198e-03`, `16/16`), `count=37` (`rel=6.285e-03`, `16/16`), `count=150` (`rel=5.133e-03`, `16/16`), `multi(13+135@13)` (`rel=5.500e-03`, `16/16`) — alle `MATCH [OK]`.

| Modell | `pp128` (avg / best) | `pp512` (avg / best) | `tg128` | `2k` / `4k` Decode | Peak VRAM (`nvidia-smi` / `cudaMemGetInfo`) | `llama.cpp` Baseline |
|---|---:|---:|---:|---:|---:|---|
| **Qwen3-0.6B** | **`439.57`** / `439.79 tok/s` | `354.80` / `354.99 tok/s` | **`40.96 tok/s`** | `30.87` / `25.12 tok/s` (`4095 OK`) | **`695 MiB`** / `665.6 MiB` (Akt. `4.89 MiB`) | `328.65` / `433.07` / `33.96 tok/s`, `785 MiB` |
| **Qwen3-1.7B** | **`156.88`** / `157.04 tok/s` | `145.69` / `145.80 tok/s` | **`16.94 tok/s`** | `14.93` / `13.44 tok/s` (`4095 OK`) | **`1443 MiB`** / `1416.2 MiB` (Akt. `8.91 MiB`) | `122.27` / `171.01` / `15.53 tok/s`, `1499 MiB` |

## 8. Reproduzierter End-Benchmark (Phase 6, `scripts/run_benchmarks.sh`)
Reproduzierter End-to-End-Lauf nach Clean-Build (`./scripts/run_benchmarks.sh`, `test_cuda_engine --no-cpu --skip-f6`, `INT8 KV`, `max_seq=4096`, `chunk=128`, Idle-VRAM `2 MiB`):

| Modell | Engine / Quant | `pp128` (tok/s) | `pp512` (tok/s) | `tg128` (tok/s) | `2k` / `4k` Decode (tok/s) | Peak VRAM (`nvidia-smi` / Delta) |
|---|---|---:|---:|---:|---:|---:|
| **Qwen3-0.6B** | `maxwell-llm` (`Q4_S`+`Q8_S`, `INT8 KV`) | **`439.17`** (`+33.6%`) | `354.87` (`-18.1%`) | **`41.07`** (`+20.9%`) | `30.90` / `25.15` | **`695 MiB`** (`-11.5%`) / `667.6 MiB` |
| **Qwen3-0.6B** | `llama.cpp` (`Q4_K_M`, `-ngl 99 -t 4`) | `328.65` | `433.07` | `33.96` | n/a | `785 MiB` |
| **Qwen3-1.7B** | `maxwell-llm` (`Q4_S`+`Q8_S`, `INT8 KV`) | **`156.98`** (`+28.4%`) | `145.47` (`-14.9%`) | **`16.97`** (`+9.3%`) | `14.94` / `13.46` | **`1443 MiB`** (`-3.7%`) / `1416.2 MiB` |
| **Qwen3-1.7B** | `llama.cpp` (`Q4_K_M`, `-ngl 99 -t 4`) | `122.27` | `171.01` | `15.53` | n/a | `1499 MiB` |

## 9. Release `v1.1` Verifikation, Perplexity & Fast GPU-Sampler
Clean-Release-Build (`-DCMAKE_BUILD_TYPE=Release`, `-arch=sm_50`, ohne `-mavx2`/`-mfma`/`-mbmi2`, `0` Compiler-Warnings; nur der bekannte `nvcc`-Hinweis zur künftigen Entfernung von `<sm_75`). Verifiziert auf Quadro K620 (`580.196.07`, CUDA `12.8.93`, Idle-VRAM `2 MiB`):
- `test_cpu_ref`: `PASS` (`Tokenizer MATCH`, `FP32` `5/5`, `Q4_S` `4/5` pos 4 `' Paris'`)
- `test_cuda_kernels`: `PASS (0 failures)` — inkl. isoliertem INT8-Attention-Test (`len = 29, 36, 37, 134, 149, 150, 878, 899, 900`, alle `OK`, `rel_err <= 1.118e-07`), `apply_penalties` + `argmax_logits` (`max_abs=0.000e+00`) und Fast Bitonic Top-K/Top-P GPU-Sampler (**`0.089 ms/call`** bei `V=151936`, `top_k=20`, `top_p=0.95` — Overhead-Drop von `+1,41 ms/tok` vor Block 3)
- `test_cuda_engine 0.6B --gen 64`: `RESULT: PASS` (`top1_match=69/69`, `free-run INT8 KV: 64/64`, `rewind penalty: OK`)
- `test_cuda_engine 1.7B --no-cpu --skip-f6 --gen 64`: `RESULT: PASS` (`prefill equiv` `16/16` auf allen Längen, `pos=4095 finite=OK`, Peak `1443 MiB`)

### 9.1 Reproduzierter `v1.1`-Benchmark (`scripts/run_benchmarks.sh`)
| Modell | Engine / Quant | `pp128` (tok/s) | `pp512` (tok/s) | `tg128` (tok/s) | `2k` / `4k` Decode (tok/s) | Peak VRAM (`nvidia-smi` / Delta) |
|---|---|---:|---:|---:|---:|---:|
| **Qwen3-0.6B** | `maxwell-llm v1.1` (`Q4_S`+`Q8_S`, `INT8 KV`) | **`438.43`** (`+33.4%`) | `354.25` (`-18.2%`) | **`40.89`** (`+20.4%`) | `30.78` / `25.06` | **`695 MiB`** (`-11.5%`) / `667.6 MiB` |
| **Qwen3-0.6B** | `llama.cpp` (`Q4_K_M`, `-ngl 99 -t 4`) | `328.65` | `433.07` | `33.96` | n/a | `785 MiB` |
| **Qwen3-1.7B** | `maxwell-llm v1.1` (`Q4_S`+`Q8_S`, `INT8 KV`) | **`157.16`** (`+28.5%`) | `145.70` (`-14.8%`) | **`16.99`** (`+9.4%`) | `14.94` / `13.45` | **`1443 MiB`** (`-3.7%`) / `1416.2 MiB` |
| **Qwen3-1.7B** | `llama.cpp` (`Q4_K_M`, `-ngl 99 -t 4`) | `122.27` | `171.01` | `15.53` | n/a | `1499 MiB` |

### 9.2 Perplexity (`eval_ppl --second-half`, `kv=int8`, `ctx=512`, `stride=512`)
Finaler `v1.1`-Lauf auf `artifacts/ppl_eval_10k.txt` (`10159` Tokens, `scored=4864`, `chunks=19`):

| Modell | Artefakt | `NLL` | `PPL ± SE` | Durchsatz | Arena-VRAM |
|---|---|---:|---:|---:|---:|
| **Qwen3-0.6B** (`v1.1 ext/-8.0`) | `artifacts/qwen3-0.6b.mxw` | `3.131404` | **`22.9061 ± 1.1083`** | `33.32 tok/s` (`145.99 s`) | `463.44 MiB` |
| **Qwen3-1.7B** (`v1.1 ext/-8.0`) | `artifacts/qwen3-1.7b.mxw` | `3.020140` | **`20.4942 ± 1.1073`** | `14.61 tok/s` (`332.98 s`) | `1212.10 MiB` |

Vergleich `v1.0` (`sym/-7`) vs. `v1.1` (`ext/-8.0`) & `llama.cpp`-Referenz auf `artifacts/ppl_eval_1536.txt` (`1445` Tokens, `scored=512`, `chunks=2`, `ctx=512`):

| Modell | Engine / Quant | `NLL` | `PPL ± SE` | Hinweis |
|---|---|---:|---:|---|
| **Qwen3-0.6B** | `maxwell-llm v1.0` (`sym/-7`, `qwen3-0.6b-embq8.mxw`) | `2.756958` | `15.7518 ± 2.5153` | Export vor `ext/-8.0` |
| **Qwen3-0.6B** | `maxwell-llm v1.1` (`ext/-8.0`, `qwen3-0.6b.mxw`) | `2.719431` | **`15.1717 ± 2.4070`** | `-0.5801 PPL` (`-3.7%`) vs. `v1.0` |
| **Qwen3-0.6B** | `llama.cpp` (`Q4_K_M`, `-c 512 -ngl 99 -t 4`) | n/a | `13.9380 ± 2.29845` | `llama-perplexity`-Referenz |
| **Qwen3-1.7B** | `maxwell-llm v1.1` (`ext/-8.0`, `qwen3-1.7b.mxw`) | `2.628157` | **`13.8482 ± 2.3642`** | `llama-perplexity` brach auf 2 GiB K620 ab (`-b 2048` & `-b 512`) |

### 9.3 Chat-Sampling-Speed (`Qwen3-1.7B`, `mxw_chat --no-think --max-tokens 128 --stats`)
Prompt: `"Explain the Linux virtual memory subsystem in detail."` (`prefill: 22 tok`, `ctx: 149/4096`, `arena: 1414.24 MiB`):

| Sampling-Konfiguration | Decode (`127 steps`) | ms / step | Prefill (`22 tok`) |
|---|---:|---:|---:|
| `--temp 0` (Greedy / F6 Fast-Path) | `16.90 tok/s` (`7515.42 ms`) | `59.18` | `66.19 tok/s` (`332.39 ms`) |
| `--temp 0.6 --top-k 20 --top-p 0.95` | `16.91 tok/s` (`7508.98 ms`) | `59.13` | `66.24 tok/s` (`332.10 ms`) |
| `--temp 0.7 --top-k 20 --top-p 0.8 --presence-penalty 1.5` | `16.88 tok/s` (`7521.61 ms`) | `59.23` | `66.11 tok/s` (`332.76 ms`) |

*Sampler-Overhead:* Durch den Bitonic-Top-K/Top-P-Kernel in Shared Memory sank die `sample_logits`-Latenz von **`+1,41 ms/tok`** (vor Block 3) auf **`0.089 ms/call`**. End-to-End in `mxw_chat` sind Greedy, Top-K/Top-P und Presence-Penalty innerhalb des Messrauschens gleich schnell (`16.88 – 16.91 tok/s`).

## 10. `v4.0` — `Qwen/Qwen3.5-4B` (`.mxw v3`, `max_seq = 8192`, `kv = hybrid`)
100 % VRAM-residente Ausführung auf NVIDIA Quadro K620 (`sm_50`, 2.048 MiB DDR3, `0 B` Register-Spill über alle CUDA-Kernels, `0 B` Laufzeit-Allokation).
- **Format & Quantisierung (`.mxw v3`):** `IQ3_300`, `NF3_K32`, `Q4_K32`, `Q5_K32`, `Q5_S32_F16`, `TIERED_VOCAB`.
- **State & Kontext:** `HYBRID`-KV-Cache (`8k`) + `50,25 MiB` FP32-DeltaNet/Conv-State für 24 Gated-DeltaNet-Layer + 8 Full-Attention-Layer.

| Metrik | Gemessener Wert (`Quadro K620`, `sm_50`) | Hinweis |
|---|---:|---|
| Artefaktgröße (`artifacts/qwen35-4b-v3.mxw`) | **`1.718,51 MiB`** | 100 % resident in 2 GiB VRAM |
| Single-Arena-VRAM (`max_seq = 8192`, `kv = hybrid`) | **`1.869,99 MiB`** | `1 × cudaMalloc`, Gate `<= 1.878 MiB`, `0 B` Spill |
| Perplexity (`eval_ppl`, `--second-half`) | **`7,8311`** | `.mxw v3` Mixed-Precision |
| Prefill (`pp512`) | **`64,30 tok/s`** | Custom `sm_50` GEMM + DeltaNet/Attention |
| Decode (`tg128`) | **`8,00 tok/s`** | Greedy / Standard-Decode |
| Decode @ `8k` Kontext | **`7,68 tok/s`** | Konstanter DeltaNet-State + kompakter Hybrid-KV |
| SpecDec Burst-Decode (Prompt-Lookup) | **`9,56 tok/s`** | `24/24` Seed-Identity |
| Host-RAM-Session-Switch (Prefix-LRU-Cache) | **`43,5 ms`** | **`395×`** schneller als Cold-Replay (`0 B` Zusatz-VRAM) |
