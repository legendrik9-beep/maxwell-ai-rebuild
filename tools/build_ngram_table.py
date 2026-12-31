#!/usr/bin/env python3
"""Offline builder for the 4.00 MiB GPU-resident 4-way MXNG N-gram table.

Produces a 4,194,368-byte binary file (64 B header + 131,072 x 4 x 8 B slots)
using the exact same 64-bit mix64 hash as k_specdec_draft_gpu in CUDA.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

from qwen35_common import Qwen35TokenizerPy  # noqa: E402

MXNG_MAGIC = 0x474E584D  # "MXNG"
MXNG_VERSION = 1
VOCAB_SIZE = 248320
ACTIVE_VOCAB = 248070
NUM_BUCKETS = 131072  # 2^17
WAYS = 4
MIN_ORDER = 3
MAX_ORDER = 5
MASK64 = 0xFFFFFFFFFFFFFFFF

# Rich Qwen3.5-4B structure, reasoning, Markdown, German/English prose, tool-call, and code bank.
QWEN35_STRUCTURE_BANK: List[str] = [
    """<think>
Thinking Process:

1.  **Analyze the Request:**
    *   The user is asking for a clear, structured explanation.
    *   Identify the core question, constraints, and expected output format.
    *   Check if there are any edge cases or ambiguities to address.

2.  **Formulate the Strategy:**
    *   Break the problem down into logical steps.
    *   Provide concrete examples where helpful.
    *   Verify each step before writing the final response.

3.  **Draft the Response:**
    *   Start with a direct answer.
    *   Follow with a concise breakdown using bullet points or numbered steps.
    *   Double-check accuracy and clarity.
</think>

Here is a clear breakdown of the solution:

### Overview
To solve this step by step, we need to consider the following key points:

1. **First**, identify the input parameters and constraints.
2. **Second**, apply the core formula or algorithm.
3. **Finally**, verify the result against the edge cases.
""",
    """<think>
Thinking Process:

1.  **Understand the Problem:**
    *   Let's carefully read the problem statement and extract all given values.
    *   We need to find the exact value of $x$ such that the equation holds.

2.  **Mathematical Derivation:**
    *   Start with the original equation: $a x + b = c$.
    *   Subtract $b$ from both sides: $a x = c - b$.
    *   Divide both sides by $a$ (assuming $a \\neq 0$): $x = \\frac{c - b}{a}$.
    *   Wait, let me double-check that calculation.
    *   Let's substitute the result back into the original equation to verify.
    *   Yes, both sides match! That confirms the solution is correct.

3.  **Final Check:**
    *   The derivation is complete and verified.
    *   Present the final answer clearly.
</think>

To find the solution, let's work through the equation step by step:

1. Start with the given expression.
2. Simplify both sides by combining like terms.
3. Solve for the unknown variable.

**Final Answer:** The verified result is consistent with all given conditions.
""",
    """<think>
Thinking Process:

1.  **Analyse der Anfrage:**
    *   Der Benutzer stellt eine Frage auf Deutsch und erwartet eine präzise, gut strukturierte Antwort.
    *   Wichtig ist eine klare Gliederung mit kurzen, verständlichen Absätzen.

2.  **Inhaltliche Struktur:**
    *   Zuerst eine kurze Zusammenfassung der Kernaussage.
    *   Danach die wichtigsten Punkte als Aufzählung erklären.
    *   Abschließend ein konkretes Beispiel oder ein kurzes Fazit geben.

3.  **Überprüfung:**
    *   Sind alle Fakten korrekt und vollständig?
    *   Ist die Formulierung natürlich, klar und ohne unnötige Wiederholungen?
</think>

Hier ist eine übersichtliche Erklärung dazu:

### Zusammenfassung
Im Wesentlichen hängt das Ergebnis von mehreren Faktoren ab, die wir Schritt für Schritt betrachten können:

- **Punkt 1:** Zunächst betrachten wir die Grundlagen und die wichtigsten Voraussetzungen.
- **Punkt 2:** Darauf aufbauend ergibt sich der zentrale Zusammenhang.
- **Punkt 3:** In der Praxis bedeutet das, dass man die Randbedingungen stets im Blick behalten sollte.

### Fazit
Zusammenfassend lässt sich sagen, dass dieser Ansatz sowohl effizient als auch zuverlässig ist. Wenn du möchtest, können wir gerne ein konkretes Beispiel durchgehen.
""",
    """<think>
Thinking Process:

1.  **Analyze the Coding Task:**
    *   The user wants a clean, efficient implementation.
    *   Check time complexity, space complexity, and edge cases (empty input, single element, negative numbers, overflow).
    *   Wait, let's make sure the implementation handles boundary conditions properly.

2.  **Design the Algorithm:**
    *   Use an iterative approach to avoid recursion depth issues.
    *   Keep the code readable, idiomatic, and well-commented.
</think>

Here is a clean implementation:

```python
def solve(items: list[int]) -> int:
    if not items:
        return 0
    total = 0
    for value in items:
        total += value
    return total
```

### Complexity Analysis
- **Time Complexity:** `O(n)`, since we iterate through the list once.
- **Space Complexity:** `O(1)`, using only constant extra memory.
""",
    """```cpp
#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    std::vector<int> values = {1, 2, 3, 4, 5};
    int sum = 0;
    for (int v : values) {
        sum += v;
    }
    std::cout << "Sum: " << sum << std::endl;
    return 0;
}
```
""",
    """<tool_call>
{"name": "web_search", "arguments": {"query": "latest release notes and documentation"}}
</tool_call>
<tool_call>
{"name": "read_file", "arguments": {"path": "src/main.cpp"}}
</tool_call>
""",
    """| Feature | Description | Status |
| :--- | :--- | :--- |
| Performance | Fast execution with low memory overhead | Active |
| Compatibility | Works across standard platforms | Verified |
| Reliability | Deterministic and well-tested | Ready |
""",
    """In other words, on the other hand, as a result, for example, in addition to, however, therefore, furthermore, moreover, consequently, in conclusion, to summarize, it is important to note that, keep in mind that, let's take a closer look at, step by step, in practice, by default, at the same time, in this case, as shown above, as mentioned earlier.
Darüber hinaus, andererseits, infolgedessen, zum Beispiel, außerdem, jedoch, daher, folglich, zusammenfassend, es ist wichtig zu beachten, dass, Schritt für Schritt, in der Praxis, standardmäßig, gleichzeitig, in diesem Fall, wie oben gezeigt, wie bereits erwähnt.
""",
]

MINE_PROMPTS: List[str] = [
    "Explain how TCP three-way handshake works step by step.",
    "Solve the quadratic equation 2x^2 - 5x - 3 = 0 and verify both roots.",
    "Erkläre den Unterschied zwischen Stack und Heap in C++ auf Deutsch.",
    "Write a Python function to merge two sorted lists without using built-in sort.",
    "What are the main causes of memory fragmentation and how can it be mitigated?",
    "Erkläre kurz, wie ein B-Baum in einer Datenbank funktioniert.",
    "Compare REST and GraphQL in a concise Markdown table with pros and cons.",
    "Write a C++17 function that computes the Fibonacci sequence iteratively.",
    "Why does floating-point arithmetic sometimes produce 0.1 + 0.2 != 0.3?",
    "Gib mir 5 praktische Tipps für sauberen, wartbaren Python-Code.",
    "Explain the difference between a process and a thread in Linux.",
    "Derive the derivative of f(x) = x^3 * ln(x) step by step.",
    "Write a JSON schema for a user profile with id, name, email, and roles.",
    "Was sind die Vorteile von Quantisierung bei großen Sprachmodellen?",
]


def mix64(order: int, ctx: Tuple[int, ...]) -> Tuple[int, int]:
    h = (0x9E3779B97F4A7C15 ^ ((order * 0xBF58476D1CE4E5B9) & MASK64)) & MASK64
    for tok in ctx:
        h ^= (tok + 0x9E3779B97F4A7C15 + ((h << 6) & MASK64) + (h >> 2)) & MASK64
        h = (h * 0x94D049BB133111EB) & MASK64
        h ^= (h >> 31)
    bucket = h & (NUM_BUCKETS - 1)
    key_fp = ((h >> 32) & 0xFFFFFFFF) | 1
    return bucket, key_fp


def mine_gpu_traces(traces_path: Path, model_path: Path, tokenizer_path: Path) -> None:
    mxw_chat = REPO_ROOT / "build" / "mxw_chat"
    if not mxw_chat.exists():
        raise FileNotFoundError(f"mxw_chat not found at {mxw_chat}")
    tok_dir = tokenizer_path.parent if tokenizer_path.is_file() else tokenizer_path
    traces_path.parent.mkdir(parents=True, exist_ok=True)

    prompts_with_think: List[Tuple[str, bool]] = [
        (p, i < 5) for i, p in enumerate(MINE_PROMPTS[:10])
    ]
    cmd = [
        str(mxw_chat),
        "--model", str(model_path),
        "--tokenizer", str(tok_dir),
        "--max-seq", "2048",
        "--temp", "0",
        "--no-specdec",
        "--stdio-json",
    ]
    env = os.environ.copy()
    env["MXW_NGRAM_PATH"] = "0"

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdin is not None and proc.stdout is not None

    def read_until(target_types: Tuple[str, ...]) -> Tuple[dict, str, int]:
        chunks: List[str] = []
        decode_tok = 0
        while True:
            line = proc.stdout.readline()
            if not line:
                stderr_out = proc.stderr.read() if proc.stderr else ""
                raise RuntimeError(f"mxw_chat --stdio-json exited unexpectedly. stderr:\n{stderr_out}")
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            ev_type = ev.get("type", "")
            if ev_type == "token":
                chunks.append(ev.get("text", ""))
            elif ev_type == "error":
                raise RuntimeError(f"mxw_chat --stdio-json error: {ev.get('message', line)}")
            elif ev_type in target_types:
                if ev_type == "done":
                    decode_tok = int(ev.get("decode_tok", 0))
                return ev, "".join(chunks).strip(), decode_tok

    total_mined_tokens = 0
    try:
        read_until(("ready",))
        with traces_path.open("w", encoding="utf-8") as fout:
            for idx, (prompt, use_think) in enumerate(prompts_with_think, 1):
                mode_str = "think" if use_think else "no-think"
                print(f"[mine-gpu] ({idx}/{len(prompts_with_think)}, {mode_str}) {prompt[:55]}...", flush=True)
                req = {
                    "cmd": "user",
                    "content": prompt,
                    "think": use_think,
                    "max_tokens": 140,
                    "temp": 0,
                }
                proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
                proc.stdin.flush()

                _, text, decode_tok = read_until(("done",))
                total_mined_tokens += decode_tok
                print(f"  -> generated {decode_tok} tokens, {len(text)} chars", flush=True)
                if text:
                    fout.write(json.dumps({"prompt": prompt, "think": use_think, "response": text}, ensure_ascii=False) + "\n")

                if idx < len(prompts_with_think):
                    proc.stdin.write(json.dumps({"cmd": "reset"}) + "\n")
                    proc.stdin.flush()
                    read_until(("reset_ok",))
    finally:
        try:
            proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
            proc.stdin.flush()
            proc.stdin.close()
        except Exception:
            pass
        proc.wait(timeout=10)

    print(f"[mine-gpu] total_mined_tokens={total_mined_tokens}", flush=True)
    assert total_mined_tokens >= 800, (
        f"mine-gpu produced only {total_mined_tokens} tokens (< 800); aborting instead of writing empty traces"
    )


def collect_corpus(tok: Qwen35TokenizerPy, traces_path: Path) -> List[Tuple[List[int], float]]:
    weighted_seqs: List[Tuple[List[int], float]] = []

    # 1. Optional self-traces (weight 15.0)
    if traces_path.exists():
        n_traces = 0
        with traces_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    txt = obj.get("response", "") or obj.get("text", "")
                except Exception:
                    txt = line
                if txt:
                    ids = tok.encode(txt)
                    if len(ids) >= 3:
                        weighted_seqs.append((ids, 15.0))
                        n_traces += 1
        print(f"  [source 1] self-traces: {n_traces} sequences (w=15.0)")

    # 2. Built-in Qwen3.5-4B structure bank (weight 8.0)
    n_bank_toks = 0
    for txt in QWEN35_STRUCTURE_BANK:
        ids = tok.encode(txt)
        if len(ids) >= 3:
            weighted_seqs.append((ids, 8.0))
            n_bank_toks += len(ids)
    print(f"  [source 2] structure bank: {len(QWEN35_STRUCTURE_BANK)} blocks, {n_bank_toks} tokens (w=8.0)")

    # 3. Repo / calibration texts (weight 1.5)
    repo_files: List[Path] = []
    for pat in ["artifacts/ppl_eval*.txt", "README.md", "docs/*.md"]:
        repo_files.extend(sorted(REPO_ROOT.glob(pat)))
    n_repo_toks = 0
    for p in repo_files:
        if not p.is_file():
            continue
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if len(txt) > 120_000:
            txt = txt[:120_000]
        ids = tok.encode(txt)
        if len(ids) >= 3:
            weighted_seqs.append((ids, 1.5))
            n_repo_toks += len(ids)
    print(f"  [source 3] repo texts: {len(repo_files)} files, {n_repo_toks} tokens (w=1.5)")

    return weighted_seqs


def build_table(weighted_seqs: List[Tuple[List[int], float]], out_path: Path) -> None:
    t0 = time.time()
    # Count n-grams per order (2..5)
    # counts[order][ctx_tuple] -> dict[next_tok, weighted_count]
    counts: Dict[int, Dict[Tuple[int, ...], Dict[int, float]]] = {
        o: defaultdict(lambda: defaultdict(float)) for o in range(MIN_ORDER, MAX_ORDER + 1)
    }

    for seq, weight in weighted_seqs:
        n = len(seq)
        for o in range(MIN_ORDER, MAX_ORDER + 1):
            c_map = counts[o]
            for i in range(o, n):
                nxt = seq[i]
                if nxt < 0 or nxt >= ACTIVE_VOCAB:
                    continue
                ctx = tuple(seq[i - o : i])
                c_map[ctx][nxt] += weight

    # Filter & backoff deduplication from order=2 ascending to order=5
    accepted_by_order: Dict[int, Dict[Tuple[int, ...], Tuple[int, int, float]]] = {
        o: {} for o in range(MIN_ORDER, MAX_ORDER + 1)
    }
    # buckets[bucket_idx] -> list of (utility, key_fp, val_packed)
    buckets: List[List[Tuple[float, int, int]]] = [[] for _ in range(NUM_BUCKETS)]
    total_candidates = 0
    dedup_skipped = 0

    for o in range(MIN_ORDER, MAX_ORDER + 1):
        prev_map = accepted_by_order[o - 1] if o > MIN_ORDER else None
        cur_map = accepted_by_order[o]
        for ctx, nxt_dict in counts[o].items():
            total_w = sum(nxt_dict.values())
            top_tok, top_w = max(nxt_dict.items(), key=lambda kv: kv[1])
            if top_w < 3.0 or top_tok < 0 or top_tok >= ACTIVE_VOCAB:
                continue
            p_eff = top_w / (total_w + 2.0)
            if p_eff < 0.62:
                continue
            conf_q8 = min(255, max(0, int(round(255.0 * p_eff))))
            if prev_map is not None:
                parent = prev_map.get(ctx[1:])
                if parent is not None:
                    p_tok, p_conf, _ = parent
                    if p_tok == top_tok and conf_q8 <= p_conf + 15:
                        dedup_skipped += 1
                        continue
            utility = top_w * p_eff
            cur_map[ctx] = (top_tok, conf_q8, utility)
            b_idx, key_fp = mix64(o, ctx)
            val_packed = (top_tok & 0x3FFFF) | ((conf_q8 & 0xFF) << 18) | ((o & 0x7) << 26)
            buckets[b_idx].append((utility, key_fp, val_packed))
            total_candidates += 1

    # Pack into 4-way buckets (keep top 4 by utility on overflow)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(
        "<16I",
        MXNG_MAGIC,
        MXNG_VERSION,
        VOCAB_SIZE,
        ACTIVE_VOCAB,
        NUM_BUCKETS,
        WAYS,
        MIN_ORDER,
        MAX_ORDER,
        0, 0, 0, 0, 0, 0, 0, 0,
    )
    assert len(header) == 64

    table_buf = bytearray(NUM_BUCKETS * WAYS * 8)
    filled_slots = 0
    overflow_buckets = 0
    for b_idx, entries in enumerate(buckets):
        if not entries:
            continue
        if len(entries) > WAYS:
            entries.sort(key=lambda x: x[0], reverse=True)
            entries = entries[:WAYS]
            overflow_buckets += 1
        base_off = b_idx * WAYS * 8
        for w_idx, (_, key_fp, val_packed) in enumerate(entries):
            struct.pack_into("<II", table_buf, base_off + w_idx * 8, key_fp, val_packed)
            filled_slots += 1

    with out_path.open("wb") as f:
        f.write(header)
        f.write(table_buf)

    dt = time.time() - t0
    fill_pct = 100.0 * filled_slots / (NUM_BUCKETS * WAYS)
    print(
        f"[MXNG] wrote {out_path} ({64 + len(table_buf):,} B) in {dt:.2f}s | "
        f"slots={filled_slots:,}/{NUM_BUCKETS * WAYS:,} ({fill_pct:.1f}%) | "
        f"candidates={total_candidates:,} | dedup_skipped={dedup_skipped:,} | "
        f"overflow_buckets={overflow_buckets:,}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Build 4.00 MiB MXNG N-gram table for Qwen3.5-4B")
    ap.add_argument("--tokenizer", type=Path, default=REPO_ROOT / "artifacts" / "qwen3.5-4b" / "tokenizer.json")
    ap.add_argument("--traces", type=Path, default=REPO_ROOT / "artifacts" / "qwen35_self_traces.jsonl")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "artifacts" / "qwen35-4b-ngram.mxng")
    ap.add_argument("--mine-gpu", action="store_true", help="Mine real Qwen3.5-4B traces via ./build/mxw_chat")
    default_v41 = REPO_ROOT / "artifacts" / "qwen35-4b-v41.mxw"
    default_v3 = REPO_ROOT / "artifacts" / "qwen3.5-4b-v3.mxw"
    default_model = default_v41 if default_v41.exists() else default_v3
    ap.add_argument("--model", type=Path, default=default_model)
    args = ap.parse_args()

    if args.mine_gpu:
        mine_gpu_traces(args.traces, args.model, args.tokenizer)

    t0 = time.time()
    print(f"[MXNG] loading tokenizer from {args.tokenizer}...")
    tok = Qwen35TokenizerPy(args.tokenizer)
    weighted_seqs = collect_corpus(tok, args.traces)
    build_table(weighted_seqs, args.out)
    print(f"[MXNG] total elapsed: {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
