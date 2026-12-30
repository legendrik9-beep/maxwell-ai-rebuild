# STATUS – maxwell-llm

## Aktuelle Phase
- **`v4.0 — Qwen/Qwen3.5-4B (.mxw v3)` auf Branch `feat/qwen35-4b` (Web-Cutover & Integrationstest abgeschlossen)**
  - `.mxw v3` (`IQ3_300`, `NF3_K32`, `Q4_K32`, `Q5_K32`, `Q5_S32_F16`, `TIERED_VOCAB`), `HYBRID`-KV-Cache (`max_seq = 8192`) + `50,25 MiB` FP32-DeltaNet/Conv-State.
  - Verifizierte K620-Werte: Datei `1.718,51 MiB`, Single-Arena @ `8k` `1.869,99 MiB` (`0 B` Spill, `0 B` Laufzeit-Allokation), `eval_ppl = 7,8311`, `pp512 = 64,30 tok/s`, `tg128 = 8,00 tok/s`, `decode @ 8k = 7,68 tok/s`, SpecDec Burst `9,56 tok/s` (`24/24` Seed-Identity), Host-RAM-Session-Switch `43,5 ms` (`395×`).
  - Web-Backend (`web/worker.py`, `web/server.py`, `web/tools.py`, `web/search.py`) & Frontend (`web/static/`) auf `Qwen3.5-4B` (`8k`, `hybrid`, Thinking-Budgets `256/512/1024/2048`, `cached_tok`-Telemetrie, englische Tool-/Synthese-Direktiven) umgestellt; End-to-End-Suite `tests/test_web_qwen35.py` verifiziert.
- **Historische Baselines erhalten:** `v1.1` (`Qwen3-0.6B`/`1.7B`, `.mxw v1`) & `v3.5` (`LFM3-1.7B`, `.mxw v2`).
- **Hartes Kernel-Gate (Phase 4):** `>= 19,5 GB/s` (75 % der gemessenen 26,0 GB/s Netto-DDR3-Bandbreite)
- **Letzte Aktualisierung:** 2026-12-29

## System-Status (Verifiziert)
- **OS / Kernel:** Ubuntu 24.04.5 LTS (`noble`), Kernel `6.8.0-163-generic`
- **CPU:** Intel(R) Core(TM) i5-2500K CPU @ 3.30GHz (SSE4.1, SSE4.2, AVX; **kein AVX2, kein FMA, kein BMI2**)
- **RAM:** 15 GiB total + 4.0 GiB Swap
- **GPU (`lspci` / `nvidia-smi`):** `01:00.0` NVIDIA Quadro K620 (`GM107GL`, `sm_50`, 1.993 MiB nutzbares VRAM)
- **NVIDIA-Treiber:** `580.196.07` (`nvidia-headless-580`, proprietär), **Idle-VRAM: `2 MiB / 2048 MiB`** (headless)
- **CUDA Toolkit:** `12.8.93` (`/usr/local/cuda-12.8`, Symlink `/usr/local/cuda`, `/etc/profile.d/cuda.sh`)
- **Build-Toolchain:** `gcc` 13.3.0, `cmake` 3.28.3
- **Python-Venv (`artifacts/venv`):** `numpy 2.5.5`, `safetensors 0.8.0`, `torch 2.16.0+cpu` (läuft stabil ohne AVX2/FMA/BMI2)

## Gate-1-Ergebnisse (Kurzfassung)
- **Netto-DDR3-Bandbreite (`tests/bench_bandwidth.cu`):** `25.99 – 26.07 GB/s` (~90,2–90,5 % von 28,8 GB/s brutto)
- **`llama.cpp` Baseline (`Qwen3-0.6B-Q4_K_M`):** `pp128 = 328.65 tok/s`, `pp512 = 433.07 tok/s`, `tg128 = 33.96 tok/s`, Peak VRAM `785 MiB`
- **`llama.cpp` Baseline (`Qwen3-1.7B-Q4_K_M`):** `pp128 = 122.27 tok/s`, `pp512 = 171.01 tok/s`, `tg128 = 15.53 tok/s`, Peak VRAM `1499 MiB`

## Phase-2/3-Ergebnisse (Agent-DataRef, `Qwen3-0.6B`, Prompt `"The capital of France is"`)
- **Standard-Exportformat für `Agent-CUDA` (ab Phase 3):**
  - Alle Layer-Linears: `MXW_DTYPE_Q4_S` (`gemv_q4_f32`)
  - `embed_tokens` / `lm_head` (tied): `MXW_DTYPE_Q8_S` (`gemv_q8_f32`)
  - Größen: `429,69 MiB` bei `Qwen3-0.6B`; `~1.174 MiB` Gewichte / `~1.406 MiB` Total-Arena inkl. 4k INT8-KV bei `Qwen3-1.7B`.
  - `include/mxw_format.h` bleibt unverändert eingefroren.
- **`.mxw`-Export (`tools/export_mxw.py`):**
  - `artifacts/qwen3-0.6b.mxw` (Default: `q4_s` + `embed=q8_s`): `450,563,840 B` (`429.69 MiB`, 310 Tensoren, 256B-aligned)
  - `artifacts/qwen3-0.6b-fp32.mxw` (`FP32`): `2,384,219,904 B` (`2,273.77 MiB`, 310 Tensoren)
- **CPU-Referenz (`tests/test_cpu_ref` vs. `artifacts/golden_qwen3-0.6b.bin`):**
  - **Tokenizer:** `MATCH` (`[785, 6722, 315, 9625, 374]`)
  - **`FP32` + `FP32 KV`:** `global_max_abs_err = 0.000177`, `top1_match = 5/5` (pos 4 = `' Paris'`)
  - **`FP32` + `INT8 KV`:** `global_max_abs_err = 1.751351`, `top1_match = 5/5` (pos 4 = `' Paris'`)
  - **`Q4_S (embed=Q8_S)` + `FP32 KV`:** `global_max_abs_err = 13.706863`, `top1_match = 4/5` (pos 4 = `' Paris' [MATCH]`)
  - **`Q4_S (embed=Q8_S)` + `INT8 KV`:** `global_max_abs_err = 13.704526`, `top1_match = 4/5` (pos 4 = `' Paris' [MATCH]`, Greedy: `"The capital of France is Paris. What is the capital of France in the year 2023"`)
- **Hinweis für Phase 5:** Optionaler Qualitätshebel für langen Kontext: INT8-KV-Blockgröße 32 statt 128 (+21 MiB VRAM bei 4k, rein Runtime-seitig).

## Meilensteine
- [x] Verzeichnisstruktur & `.gitignore` angelegt
- [x] System-Audit durchgeführt & `scripts/setup_env.sh` erstellt
- [x] Hardware: Quadro K620 in `lspci` sichtbar
- [x] Gate 1: R580 (`580.196.07`) + CUDA `12.8` installiert, Headless-VRAM `2 MiB` (< 20 MB) verifiziert
- [x] Gate 1: `tests/bench_bandwidth.cu` gemessen (`~26.0 GB/s`)
- [x] Gate 1: `llama.cpp` Baseline (`Qwen3-0.6B`, `Qwen3-1.7B` Q4_K_M) gemessen
- [x] Phase 2 (Stufe A): `docs/SPEC_MXW.md`, `include/mxw_format.h` (eingefroren), `include/engine.h` freigegeben & committed (`70df5f3`)
- [x] Phase 2/3 (Stufe B): `tools/export_mxw.py`, `tools/dump_golden.py`, C++-Tokenizer, `.mxw`-Loader, C++17-CPU-Referenz & `tests/test_cpu_ref.cpp`
- [x] `docs/BENCHMARKS.md` und `docs/STATUS.md` aktualisiert
- [x] Phase 4 (Stufe A): CUDA-Architekturplan vom Supervisor freigegeben
- [x] Phase 4 (Stufe B1): `src/cuda/kernels.{cuh,cu}`, `tests/test_cuda_kernels.cu`, CUDA-Targets in `CMakeLists.txt` (`-arch=sm_50`). Gate bestanden: Q4 72–90 % (alle Modell-Shapes ≥ 19,5 GB/s außer 0.6B k/v_proj 18,77 GB/s, via QKV-Fusion in B2), Q8 88–99 %, rel. Fehler ≤ 1,4e-7
- [x] Phase 4 (Stufe B2): `src/cuda/arena.cuh`, `src/cuda/engine_cuda.cu`, Fusionen F1–F6 (inkl. ausgelagertem 1-Block-`final_rms_norm`), GQA-Attention (FP32-KV), GPU-Sampling, `tests/test_cuda_engine.cpp`. Verifiziert auf `Qwen3-0.6B` (`FP32 KV`): `37/37` Top-1, `32/32` Freilauf identisch, `max_abs_err = 8.2016e-05`, `F6` `7.359 ms` (`23.78 GB/s`), Decode `41.30 tok/s` (`24.21 ms/Token`), Peak-VRAM `1326.4 MiB` (`cudaMemGetInfo`) / `1355 MiB` (`nvidia-smi`)
- [x] Phase 5A: `KvCacheDtype::INT8` (symmetrisch per-head-per-token + FP32-Scale, `231.0 MiB` @ 4k), GQA-2:1 Split-K Flash-Decoding mit Online-Softmax + Combine-Kernel (Zero Register Spill), `Qwen3-1.7B` exportiert (`1174.34 MiB`) und auf K620 verifiziert: `0.6B` `37/37` Top-1, `32/32` Freilauf, `691 MiB` (`nvidia-smi`), `40.94 tok/s` (`tg128`) / `25.11 tok/s` (4k); `1.7B` `1435 MiB` Peak (`nvidia-smi`, Gate `<= 1760 MiB`), `17.00 tok/s` (`tg128`, `+9.5 %` vs. `llama.cpp` `15.53 tok/s`) / `13.48 tok/s` (4k), `pos=4095 finite=OK`
- [x] Phase 5B: `src/cli/main.cpp` + CMake-Target `mxw_chat` (Qwen3-ChatML mit Special-Token-IDs aus `MxwHeader`, `--no-think`, Multi-Turn-KV-Reuse per Delta-Prefill, UTF-8-Streaming-Puffer, `--stats`, REPL-Befehle `/reset`, `/stats`, `/quit`/`/exit`). Verifiziert auf K620 mit `Qwen3-1.7B` (`--kv int8`, Arena `1406.16 MiB`): Thinking `29.07 tok/s` Prefill / `16.74 tok/s` Decode, Non-Thinking `28.18 tok/s` Prefill / `16.88 tok/s` Decode, 2-Turn-REPL inkl. Emoji (`🌸`) + `/reset` (`ctx: 93 -> 160 -> 0/4096`)
- [x] Phase 5C: Custom Tiled `gemm_q4_f32` (`sm_50`, kein cuBLAS, `BM=128/BN=64/BK=32` mit Software-Prefetch + `64×32` Small-N-Pfad, `0 B` Spill, bis `498.04 GFLOP/s`), Batched Prefill-Helper + 2-Token-GQA-2:1 Online-Softmax Causal Attention, Arena-Aliasing (`+4.06 MiB` 0.6B / `+8.06 MiB` 1.7B). Verifiziert auf K620 (`3× RESULT: PASS`, inkl. Rand-Kacheln & Multi-Turn `13+135@13` auf 0.6B & 1.7B): `0.6B` `pp128=439.57` / `pp512=354.80` / `tg128=40.96 tok/s`, Peak `695 MiB`; `1.7B` `pp128=156.88` / `pp512=145.69` / `tg128=16.94 tok/s`, Peak `1443 MiB` (`nvidia-smi`, Hard Gate `<= 1760 MiB`)
- [x] Phase 6: Clean-Build-Check (alle Targets `test_cpu_ref`, `test_cuda_kernels`, `test_cuda_engine`, `mxw_chat` ohne Compiler-Warnings, ohne `-mavx2`/`-mfma`/`-mbmi2`), reproduzierbares Benchmark-Skript `scripts/run_benchmarks.sh` ausgeführt (`0.6B`: `pp128=439.17`, `pp512=354.87`, `tg128=41.07`, `2k=30.90`, `4k=25.15 tok/s`, `695 MiB`; `1.7B`: `pp128=156.98`, `pp512=145.47`, `tg128=16.97`, `2k=14.94`, `4k=13.46 tok/s`, `1443 MiB`), `README.md` und `docs/BENCHMARKS.md` finalisiert
- [x] Release `v1.1` (4 Commits auf Branch `v1.1`):
  - `d2613f3` (Block 1): `mxw_loader`-Hardening, `Q4_S` `ext/-8.0`-Scaling in `tools/export_mxw.py` (`docs/SPEC_MXW.md`), `eval_ppl`-Harness (`CMakeLists.txt`, `tests/eval_ppl.cpp`)
  - `66570a6` (Block 1b): exakter Qwen2/3-UTF-8-Pre-Tokenizer (`src/common/tokenizer.cpp`) & `--dump-nll` in `eval_ppl`
  - `e81b250` (Block 2): Prefill Break-Even (`C < 8`), `kInvalidToken`-Sampler-Sentinel, `<|endoftext|>`-Stop, `<think>`-Stripping im Multi-Turn-REPL (`src/cli/main.cpp`), isolierter INT8-Attention-Test (`tests/test_cuda_kernels.cu`, `rel_err <= 1.118e-07`)
  - `2ebb17f` (Block 3): Presence-/Repetition-Penalty (`apply_penalties` + `argmax_logits`, positionssynchronisierte Token-History inkl. Rewind-Parity-Test), Fast Bitonic Top-K/Top-P GPU-Sampler (`0.089 ms/call` vs. `+1,41 ms/tok` zuvor), CLI-Flags `--presence-penalty` & `--rep-penalty`
  - **Finale Verifikation (`v1.1`, K620):** Clean-Release-Build (`0` Compiler-Warnings, ohne `-mavx2`/`-mfma`/`-mbmi2`), `test_cpu_ref` / `test_cuda_kernels` / `test_cuda_engine` (0.6B & 1.7B `--gen 64`) alle `PASS`; `run_benchmarks.sh`: `0.6B` `pp128=438.43`, `pp512=354.25`, `tg128=40.89`, `2k=30.78`, `4k=25.06 tok/s`, `695 MiB`; `1.7B` `pp128=157.16`, `pp512=145.70`, `tg128=16.99`, `2k=14.94`, `4k=13.45 tok/s`, `1443 MiB`; `eval_ppl` `ppl_eval_10k.txt` (`--second-half`, `kv=int8`): `0.6B` **`22.9061 ± 1.1083`**, `1.7B` **`20.4942 ± 1.1073`** (`ppl_eval_1536.txt`: `0.6B v1.0 = 15.7518` → `v1.1 = 15.1717`, `llama.cpp Q4_K_M = 13.9380`); `mxw_chat` 1.7B Sampling: `16.90` (`temp=0`) / `16.91` (`T=0.6,k=20,p=0.95`) / `16.88 tok/s` (`T=0.7,k=20,p=0.8,presence=1.5`)
- [x] **`v4.0 — Qwen/Qwen3.5-4B (.mxw v3)` (Branch `feat/qwen35-4b`):**
  - `.mxw v3` Mixed-Precision (`IQ3_300`, `NF3_K32`, `Q4_K32`, `Q5_K32`, `Q5_S32_F16`, `TIERED_VOCAB`), Gated DeltaNet + Full Attention, `HYBRID`-KV (`8k`) + `50,25 MiB` FP32-DeltaNet/Conv-State (`1.718,51 MiB` Datei, `1.869,99 MiB` Single-Arena @ `8k`, `0 B` Spill, `0 B` Laufzeit-Allokation)
  - Verifiziert auf Quadro K620: `eval_ppl = 7,8311`, `pp512 = 64,30 tok/s`, `tg128 = 8,00 tok/s`, `decode @ 8k = 7,68 tok/s`, SpecDec Burst `9,56 tok/s` (`24/24` Seed-Identity), Host-RAM-Session-Switch `43,5 ms` (`395×`)
  - CLI (`mxw_chat --stdio-json` + Host-RAM Prefix-LRU-Cache) und Web-Stack (`web/`, `scripts/run_web.sh`, `tests/test_web_qwen35.py`) auf `Qwen3.5-4B` (`8k`, `hybrid`) umgestellt; `maxwell-web.service`-Cutover vorbereitet

## v4.1 Lauf 4 (`feat/v4.1`)
- `src/cuda/kernels_qwen35.cu`: Verwaiste Helfer `load_k_slot_d256_hybrid` / `load_v_slot_d256_hybrid` entfernt (0 Warnings).
- `tools/export_mxw_v41.py`: Chained Calibration + algebraisches Balancing + SwiGLU-Permutation + 4-Spalten Block-Cholesky-GPTQ implementiert (`<= 1.720,00 MiB`).
- `web/worker.py`, `web/static/index.html`, `web/static/app.js`: Auto-Auswahl `qwen35-4b-v41.mxw` (Fallback `v3.mxw`) & Default `MXW_MAX_SEQ=12288` (`12k`).
