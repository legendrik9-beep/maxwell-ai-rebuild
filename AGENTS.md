# AGENTS.md – Projekt-Index & harte Regeln (maxwell-llm, v4.0)

## 1. Projektziel
Eigene, schlanke C++/CUDA-Inference-Engine ohne PyTorch/Framework-Ballast zur Laufzeit, optimiert für NVIDIA Maxwell 1.0 (`sm_50`) mit minimalem VRAM:
- **`.mxw v1` (`Qwen/Qwen3-0.6B` / `Qwen3-1.7B`):** Bring-up- & `v1.1`-Baseline (Q4_S + Q8_S, INT8-KV-Cache, 4k Kontext in `< 1.450 MiB` VRAM).
- **`.mxw v2` (`LFM3-1.7B`):** `v3.5`-Hybrid-Baseline (ShortConv + SWA + Full Attention, `Q4_S_F16` / `Q8_SP_F16`).
- **`.mxw v3` (`Qwen/Qwen3.5-4B` Text-Only):** Aktuelles Produktiv-Zielmodell — **100 % resident in 2 GiB VRAM** (kein Host-Offloading während der Inferenz), Gated DeltaNet + Full Attention, 8k **`HYBRID`-KV-Cache** + **`50,25 MiB` FP32-DeltaNet/Conv-State**, Single-Arena **`<= 1.878 MiB`**.

## 2. Ziel-Hardware & Software-Constraints (NICHT VERLETZEN)
- **GPU:** NVIDIA Quadro K620 (GM107, Maxwell 1.0, `sm_50`), 384 Cores, 2.048 MiB DDR3, 28,8 GB/s brutto (~26,0 GB/s netto). **Single-Arena-Limit:** `~1.890–1.910 MiB` (`1 × cudaMalloc` in `DeviceArena::init`).
- **Kein schnelles FP16, kein `dp4a`, keine Tensor Cores:** Sämtliche Kernel-Akkumulatoren und Scale-Multiplikationen laufen in **FP32** (im VRAM gespeicherte `FP16`- / `_K32`-Scales werden beim Laden im Register nach FP32 gewandelt).
- **0 B Register-Spill-Gebot:** `cuobjdump --dump-resource-usage` muss für alle CUDA-Kernels **`STACK:0, LOCAL:0`** zeigen.
- **Kein Nsight Compute (`ncu`) auf `sm_50`:** Profiling ausschließlich über `cudaEventRecord` und ggf. `nvprof`.
- **Host-CPU:** Intel Core i5-2500K (Sandy Bridge: SSE4.2 + AVX1, **KEIN AVX2, KEIN FMA, KEIN BMI2, KEIN F16C**). Niemals `-mavx2`, `-mfma`, `-mbmi2` oder `-mf16c` in CMake setzen.
- **Host-RAM:** 16 GiB DDR3 (4×4 GiB @ 1333 MHz).
- **OS & Treiber:** Ubuntu Server 24.04 LTS (GA-Kernel 6.8, Legacy/CSM, Secure Boot aus), proprietärer NVIDIA-Treiber **R580** (NIEMALS `nvidia-open`), **CUDA Toolkit 12.6–12.9** (NIEMALS CUDA 13.x).
- **Betriebsregeln vor Tests & Persistenz:** Vor jedem Voll-VRAM-CUDA-Test sicherstellen, dass `maxwell-web.service` gestoppt ist (`sudo systemctl stop maxwell-web.service`). **`web/data/chat.db*` und Modell-Artefakte in `artifacts/` niemals löschen oder verändern.**

## 3. Verzeichnisstruktur & Zuständigkeiten (NICHT das ganze Repo scannen!)
Lies zu Beginn jeder Sitzung NUR `AGENTS.md`, `docs/STATUS.md` und die für deine Rolle markierten Dateien:
- **Agent-Infra:** `scripts/`, `tests/bench_bandwidth.cu`, `docs/BENCHMARKS.md`, `docs/STATUS.md`, `web/`
- **Agent-DataRef:** `tools/`, `docs/SPEC_MXW.md`, `docs/SPEC_MXW_V2.md`, `docs/SPEC_MXW_V3.md`, `include/mxw_format.h`, `include/engine.h`, `include/mxw_loader.h`, `include/tokenizer.h`, `include/prompt_lookup.h`, `src/common/`, `src/cpu/`, `tests/test_cpu_ref.cpp`, `tests/test_lfm3_cpu.cpp`, `tests/test_qwen35_cpu.cpp`
- **Agent-CUDA:** `src/cuda/arena.cuh`, `src/cuda/kernels.{cuh,cu}`, `src/cuda/kernels_v3.{cuh,cu}`, `src/cuda/kernels_qwen35.{cuh,cu}`, `src/cuda/engine_cuda.cu`, `src/cuda/engine_qwen35.cu`, `tests/test_cuda_kernels.cu`, `tests/test_cuda_kernels_v3.cu`, `tests/test_cuda_qwen35_ops.cu`, `tests/test_cuda_engine.cpp`, `tests/test_lfm3_cuda.cpp`, `tests/test_qwen35_cuda.cpp`, `CMakeLists.txt` (CUDA-Targets)
- **CLI & Web:** `src/cli/main.cpp` (`mxw_chat`), `tests/test_qwen35_cli_stdio.py`, `web/` (`server.py`, `worker.py`, `db.py`, `tools.py`, `search.py`, `static/`)
- **Agent-Supervisor:** STRENG READ-ONLY auf dem gesamten Repo.
- **Vertragsdateien (`include/mxw_format.h`, `include/engine.h`, `docs/SPEC_MXW*.md`):** Nur nach expliziter Freigabe durch den Supervisor ändern.

## 4. Architektur-Grundsätze
- Zero-Allocation-Hot-Path: Kein `malloc`/`new`/`cudaMalloc` während der Token-Generierung (`1 × cudaMalloc` in `DeviceArena::init`).
- Zero-PCIe-Bulk-Traffic beim Decode: Während der Generierung wandert nur die 4-Byte-Token-ID zwischen GPU und CPU (Host-RAM-Snapshots inaktiver Sessions an Turn-/`reset`-Grenzen sind erlaubt, dürfen aber `0 B` zusätzliches GPU-VRAM belegen).
- Keine externen ML-Dependencies im C++-Build (nur C++17 Standardbibliothek + CUDA Runtime).

## 5. Supervisor-Protokoll (PFLICHT)
Vor jeder größeren Implementierung oder Schnittstellenänderung und nach jedem abgeschlossenen Meilenstein gibst du einen kurzen `SUPERVISOR-REPORT` aus und wartest auf Freigabe:
- **Status / Phase:** Wo stehen wir?
- **Ergebnis / Messwerte:** Echte Terminal-Ausgaben (keine Schätzungen).
- **Geänderte/geplante Dateien:** Exakte Pfade.
- **Vorschlag / Nächster Schritt:** Konkreter technischer Plan (inkl. Alternativen/Risiken, falls vorhanden).
- **Entscheidung benötigt:** Klare Ja/Nein- oder Auswahlfragen für den Supervisor.
