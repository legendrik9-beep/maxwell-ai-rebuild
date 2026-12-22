# STATUS – maxwell-llm

## Aktuelle Phase
- **Phase 1 abgeschlossen – bereit für Phase 2 (Agent-DataRef)**
- **Hartes Kernel-Gate (Phase 4):** `>= 19,5 GB/s` (75 % der gemessenen 26,0 GB/s Netto-DDR3-Bandbreite)
- **Letzte Aktualisierung:** 2026-12-22

## System-Status (Verifiziert)
- **OS / Kernel:** Ubuntu 24.04.5 LTS (`noble`), Kernel `6.8.0-163-generic`
- **CPU:** Intel(R) Core(TM) i5-2500K CPU @ 3.30GHz (SSE4.1, SSE4.2, AVX; **kein AVX2, kein FMA, kein BMI2**)
- **RAM:** 15 GiB total + 4.0 GiB Swap
- **GPU (`lspci` / `nvidia-smi`):** `01:00.0` NVIDIA Quadro K620 (`GM107GL`, `sm_50`, 1.993 MiB nutzbares VRAM)
- **NVIDIA-Treiber:** `580.196.07` (`nvidia-headless-580`, proprietär), **Idle-VRAM: `2 MiB / 2048 MiB`** (headless)
- **CUDA Toolkit:** `12.8.93` (`/usr/local/cuda-12.8`, Symlink `/usr/local/cuda`, `/etc/profile.d/cuda.sh`)
- **Build-Toolchain:** `gcc` 13.3.0, `cmake` 3.28.3

## Gate-1-Ergebnisse (Kurzfassung)
- **Netto-DDR3-Bandbreite (`tests/bench_bandwidth.cu`):** `25.99 – 26.07 GB/s` (~90,2–90,5 % von 28,8 GB/s brutto)
- **`llama.cpp` Baseline (`Qwen3-0.6B-Q4_K_M`):** `pp128 = 328.65 tok/s`, `pp512 = 433.07 tok/s`, `tg128 = 33.96 tok/s`, Peak VRAM `785 MiB`
- **`llama.cpp` Baseline (`Qwen3-1.7B-Q4_K_M`):** `pp128 = 122.27 tok/s`, `pp512 = 171.01 tok/s`, `tg128 = 15.53 tok/s`, Peak VRAM `1499 MiB`

## Meilensteine
- [x] Verzeichnisstruktur & `.gitignore` angelegt
- [x] System-Audit durchgeführt & `scripts/setup_env.sh` erstellt
- [x] Hardware: Quadro K620 in `lspci` sichtbar
- [x] Gate 1: R580 (`580.196.07`) + CUDA `12.8` installiert, Headless-VRAM `2 MiB` (< 20 MB) verifiziert
- [x] Gate 1: `tests/bench_bandwidth.cu` gemessen (`~26.0 GB/s`)
- [x] Gate 1: `llama.cpp` Baseline (`Qwen3-0.6B`, `Qwen3-1.7B` Q4_K_M) gemessen
- [x] `docs/BENCHMARKS.md` und `docs/STATUS.md` aktualisiert
