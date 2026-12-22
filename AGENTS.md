# AGENTS.md – Projekt-Index & harte Regeln (maxwell-llm)

## 1. Projektziel
Eigene, schlanke C++/CUDA-Inference-Engine (< 1.500 LOC Kernlogik) ohne PyTorch/Framework-Ballast zur Laufzeit, optimiert für NVIDIA Maxwell 1.0 (`sm_50`) mit minimalem VRAM.
- Bring-up-Modell: `Qwen/Qwen3-0.6B` (~400 MB in Q4)
- Produktiv-Zielmodell: `Qwen/Qwen3-1.7B` (~1,1 GB in Q4 + INT8-KV-Cache, 4k Kontext in < 1.850 MB VRAM)

## 2. Ziel-Hardware & Software-Constraints (NICHT VERLETZEN)
- **GPU:** NVIDIA Quadro K620 (GM107, Maxwell 1.0, `sm_50`), 384 Cores, 2.048 MB DDR3 (~1.850 MB frei headless), 28,8 GB/s brutto.
- **Kein schnelles FP16, kein `dp4a`, keine Tensor Cores:** Alle Kernel-Akkumulatoren und Block-Scales müssen **FP32** sein.
- **Kein Nsight Compute (`ncu`) auf `sm_50`:** Profiling ausschließlich über `cudaEventRecord` und ggf. `nvprof`.
- **Host-CPU:** Intel Core i5-2500K (Sandy Bridge: SSE4.2 + AVX, **KEIN AVX2, KEIN FMA, KEIN BMI2**). Niemals `-mavx2`, `-mfma` oder `-mbmi2` in CMake setzen.
- **Host-RAM:** 16 GB DDR3 (4×4 GB @ 1333 MHz).
- **OS & Treiber:** Ubuntu Server 24.04 LTS (GA-Kernel 6.8, Legacy/CSM, Secure Boot aus), proprietärer NVIDIA-Treiber **R580** (NIEMALS `nvidia-open`), **CUDA Toolkit 12.6–12.9** (NIEMALS CUDA 13.x).

## 3. Verzeichnisstruktur & Zuständigkeiten (NICHT das ganze Repo scannen!)
Lies zu Beginn jeder Sitzung NUR `AGENTS.md`, `docs/STATUS.md` und die für deine Rolle markierten Dateien:
- **Agent-Infra:** `scripts/`, `tests/bench_bandwidth.cu`, `docs/BENCHMARKS.md`, `docs/STATUS.md`
- **Agent-DataRef:** `tools/`, `docs/SPEC_MXW.md`, `include/mxw_format.h`, `include/engine.h`, `include/tokenizer.h`, `src/common/`, `src/cpu/`, `tests/test_cpu_ref.cpp`
- **Agent-CUDA:** `src/cuda/`, `tests/test_cuda_kernels.cu`, `CMakeLists.txt` (CUDA-Targets)
- **Agent-Supervisor:** STRENG READ-ONLY auf dem gesamten Repo.
- **Vertragsdateien (`include/mxw_format.h`, `include/engine.h`, `docs/SPEC_MXW.md`):** Nur nach expliziter Freigabe durch den Supervisor ändern.

## 4. Architektur-Grundsätze
- Zero-Allocation-Hot-Path: Kein `malloc`/`new`/`cudaMalloc` während der Token-Generierung (statische Arena).
- Zero-PCIe-Traffic beim Decode: Während der Generierung wandert nur die 4-Byte-Token-ID zwischen GPU und CPU.
- Keine externen ML-Dependencies im C++-Build (nur C++17 Standardbibliothek + CUDA Runtime).

## 5. Supervisor-Protokoll (PFLICHT)
Vor jeder größeren Implementierung oder Schnittstellenänderung und nach jedem abgeschlossenen Meilenstein gibst du einen kurzen `SUPERVISOR-REPORT` aus und wartest auf Freigabe:
- **Status / Phase:** Wo stehen wir?
- **Ergebnis / Messwerte:** Echte Terminal-Ausgaben (keine Schätzungen).
- **Geänderte/geplante Dateien:** Exakte Pfade.
- **Vorschlag / Nächster Schritt:** Konkreter technischer Plan (inkl. Alternativen/Risiken, falls vorhanden).
- **Entscheidung benötigt:** Klare Ja/Nein- oder Auswahlfragen für den Supervisor.
