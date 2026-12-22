#!/usr/bin/env bash
# Reproduzierbarer End-to-End-Benchmark für maxwell-llm auf NVIDIA Quadro K620 (sm_50)
# Vergleicht Qwen3-0.6B und Qwen3-1.7B (INT8-KV, 4k Kontext) gegen die llama.cpp-Baseline.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

BIN="${REPO_ROOT}/build/test_cuda_engine"
if [[ ! -x "$BIN" ]]; then
    echo "FEHLER: $BIN nicht gefunden. Bitte zuerst bauen:" >&2
    echo "  cmake -B build -S . && cmake --build build -j\$(nproc)" >&2
    exit 1
fi

for f in "artifacts/qwen3-0.6b.mxw" "artifacts/qwen3-1.7b.mxw"; do
    if [[ ! -f "$f" ]]; then
        echo "FEHLER: Modell-Datei $f fehlt." >&2
        exit 1
    fi
done

echo "=== maxwell-llm Reproduzierbarer End-Benchmark ==="
echo "Datum: $(date -u '+%Y-%m-%d %H:%M:%S UTC')"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader | \
        awk -F', ' '{printf "GPU: %s | Treiber: %s | VRAM: %s (Idle: %s)\n", $1, $2, $3, $4}'
fi
echo ""

run_model_bench() {
    local label="$1"
    local mxw="$2"
    local tok_dir="$3"
    local log_file
    log_file="$(mktemp)"
    trap 'rm -f "$log_file"' RETURN

    echo ">>> Messlauf: $label ($mxw) ..."
    "$BIN" --no-cpu --skip-f6 "$mxw" "$tok_dir" > "$log_file" 2>&1 || {
        echo "FEHLER bei $label:" >&2
        cat "$log_file" >&2
        exit 1
    }

    if ! grep -q "RESULT: PASS" "$log_file"; then
        echo "FEHLER: $label hat RESULT: PASS nicht erreicht!" >&2
        cat "$log_file" >&2
        exit 1
    fi

    # Parse Metriken aus test_cuda_engine-Ausgabe
    local pp128 pp512 tg128 d2k d4k vram_smi vram_delta
    pp128="$(awk '/pp128:/ {for(i=1;i<=NF;i++) if($i ~ /^\([0-9.]+$/){gsub(/^\(/,"",$i); print $i; exit}}' "$log_file")"
    pp512="$(awk '/pp512:/ {for(i=1;i<=NF;i++) if($i ~ /^\([0-9.]+$/){gsub(/^\(/,"",$i); print $i; exit}}' "$log_file")"
    tg128="$(awk '/\[speed short\]/ {for(i=1;i<=NF;i++) if($i=="->"){print $(i+1); exit}}' "$log_file")"
    d2k="$(awk '/\[speed 2k\]/ {for(i=1;i<=NF;i++) if($i=="->"){print $(i+1); exit}}' "$log_file")"
    d4k="$(awk '/\[speed 4k\]/ {for(i=1;i<=NF;i++) if($i=="->"){print $(i+1); exit}}' "$log_file")"
    vram_smi="$(awk '/\[VRAM\] peak/ {for(i=1;i<=NF;i++) if($i ~ /^nvidia-smi=/){gsub(/^nvidia-smi=/,"",$i); print $i; exit}}' "$log_file")"
    vram_delta="$(awk '/\[VRAM\] peak/ {for(i=1;i<=NF;i++) if($i ~ /^delta=/){gsub(/^delta=/,"",$i); print $i; exit}}' "$log_file")"

    echo "    OK: pp128=${pp128} | pp512=${pp512} | tg128=${tg128} | 2k=${d2k} | 4k=${d4k} tok/s | VRAM=${vram_smi} MiB (delta ${vram_delta} MiB)"
    eval "${4}_PP128='$pp128'"
    eval "${4}_PP512='$pp512'"
    eval "${4}_TG128='$tg128'"
    eval "${4}_D2K='$d2k'"
    eval "${4}_D4K='$d4k'"
    eval "${4}_VRAM='$vram_smi'"
}

run_model_bench "Qwen3-0.6B" "artifacts/qwen3-0.6b.mxw" "artifacts/qwen3-0.6b" "M06"
run_model_bench "Qwen3-1.7B" "artifacts/qwen3-1.7b.mxw" "artifacts/qwen3-1.7b" "M17"

# llama.cpp Baseline (aus docs/BENCHMARKS.md, Commit 1e7cca6, Q4_K_M, -ngl 99 -t 4)
L06_PP128="328.65"
L06_PP512="433.07"
L06_TG128="33.96"
L06_VRAM="785"

L17_PP128="122.27"
L17_PP512="171.01"
L17_TG128="15.53"
L17_VRAM="1499"

pct_diff() {
    awk -v a="$1" -v b="$2" 'BEGIN { printf "%+.1f%%", ((a - b) / b) * 100.0 }'
}

echo ""
echo "===================================================================================================="
printf "%-12s | %-18s | %-18s | %-18s | %-14s | %-14s\n" \
    "Modell" "pp128 (tok/s)" "pp512 (tok/s)" "tg128 (tok/s)" "2k / 4k Decode" "Peak VRAM"
echo "----------------------------------------------------------------------------------------------------"
printf "%-12s | %7s (%7s) | %7s (%7s) | %7s (%7s) | %6s / %5s | %4s MiB (%s)\n" \
    "Qwen3-0.6B" \
    "$M06_PP128" "$(pct_diff "$M06_PP128" "$L06_PP128")" \
    "$M06_PP512" "$(pct_diff "$M06_PP512" "$L06_PP512")" \
    "$M06_TG128" "$(pct_diff "$M06_TG128" "$L06_TG128")" \
    "$M06_D2K" "$M06_D4K" \
    "$M06_VRAM" "$(pct_diff "$M06_VRAM" "$L06_VRAM")"
printf "%-12s | %7s            | %7s            | %7s            | %-14s | %4s MiB\n" \
    " (llama.cpp)" "$L06_PP128" "$L06_PP512" "$L06_TG128" "n/a" "$L06_VRAM"
echo "----------------------------------------------------------------------------------------------------"
printf "%-12s | %7s (%7s) | %7s (%7s) | %7s (%7s) | %6s / %5s | %4s MiB (%s)\n" \
    "Qwen3-1.7B" \
    "$M17_PP128" "$(pct_diff "$M17_PP128" "$L17_PP128")" \
    "$M17_PP512" "$(pct_diff "$M17_PP512" "$L17_PP512")" \
    "$M17_TG128" "$(pct_diff "$M17_TG128" "$L17_TG128")" \
    "$M17_D2K" "$M17_D4K" \
    "$M17_VRAM" "$(pct_diff "$M17_VRAM" "$L17_VRAM")"
printf "%-12s | %7s            | %7s            | %7s            | %-14s | %4s MiB\n" \
    " (llama.cpp)" "$L17_PP128" "$L17_PP512" "$L17_TG128" "n/a" "$L17_VRAM"
echo "===================================================================================================="
