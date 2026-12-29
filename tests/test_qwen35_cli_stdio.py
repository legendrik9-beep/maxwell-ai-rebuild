#!/usr/bin/env python3
"""End-to-end integration test & benchmark for Qwen3.5-4B (.mxw v3) in mxw_chat.

Covers:
  1. CLI single-shot (--no-think & --think-budget 256)
  2. --stdio-json worker protocol (ready, think/content/tool channels, multi-turn <think> strip, tool call)
  3. SIGUSR1 abort mid-<think> + recovery on next user turn
  4. Multi-chat 4-slot Host-RAM Prefix-LRU-Cache speed (t_cold vs t_warm < 150 ms) & 100% greedy bit-exactness
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from web.tools import build_system_prompt, parse_tool_calls  # noqa: E402

MXW_CHAT = REPO_ROOT / "build" / "mxw_chat"
MODEL_PATH = REPO_ROOT / "artifacts" / "qwen35-4b-v3.mxw"
TOK_DIR = REPO_ROOT / "artifacts" / "qwen3.5-4b"
MAX_SEQ = 8192
MAX_ARENA_MIB = 1878.0


def assert_cond(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def parse_arena_mib(stderr_text: str) -> float:
    m = re.search(r"arena=([0-9]+(?:\.[0-9]+)?)\s*MiB", stderr_text)
    assert_cond(m is not None, f"Could not parse arena MiB from stderr:\n{stderr_text}")
    return float(m.group(1))


class StdioWorker:
    def __init__(self, extra_args: list[str] | None = None) -> None:
        cmd = [
            str(MXW_CHAT),
            "--stdio-json",
            "--model",
            str(MODEL_PATH),
            "--tokenizer",
            str(TOK_DIR),
            "--max-seq",
            str(MAX_SEQ),
        ]
        if extra_args:
            cmd.extend(extra_args)
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self.ready = self.read_event()
        assert_cond(self.ready.get("type") == "ready", f"Expected ready event, got: {self.ready}")

    def send(self, obj: dict) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(obj, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()

    def read_event(self) -> dict:
        assert self.proc.stdout is not None
        line = self.proc.stdout.readline()
        if not line:
            stderr_out = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"Worker EOF! rc={self.proc.poll()}, stderr:\n{stderr_out}")
        return json.loads(line)

    def reset(self, system: str | None = None, history: list[dict] | None = None) -> tuple[dict, float]:
        payload: dict = {"cmd": "reset"}
        if system is not None:
            payload["system"] = system
        if history is not None:
            payload["history"] = history
        t0 = time.perf_counter()
        self.send(payload)
        ev = self.read_event()
        elapsed = time.perf_counter() - t0
        assert_cond(ev.get("type") == "reset_ok", f"Expected reset_ok, got: {ev}")
        return ev, elapsed

    def run_turn(
        self,
        cmd: str,
        content: str,
        *,
        think: bool = False,
        think_budget: int = 256,
        max_tokens: int = 256,
        temp: float = 0.0,
        abort_after_think_events: int | None = None,
    ) -> dict:
        payload = {
            "cmd": cmd,
            "content": content,
            "think": think,
            "think_budget": think_budget,
            "max_tokens": max_tokens,
            "temp": temp,
        }
        self.send(payload)
        think_parts: list[str] = []
        content_parts: list[str] = []
        tool_parts: list[str] = []
        think_event_count = 0
        abort_sent = False

        while True:
            ev = self.read_event()
            etype = ev.get("type")
            if etype == "token":
                ch = ev.get("channel")
                txt = ev.get("text", "")
                if ch == "think":
                    think_parts.append(txt)
                    think_event_count += 1
                    if abort_after_think_events is not None and not abort_sent and think_event_count >= abort_after_think_events:
                        os.kill(self.proc.pid, signal.SIGUSR1)
                        abort_sent = True
                elif ch == "content":
                    content_parts.append(txt)
                elif ch == "tool":
                    tool_parts.append(txt)
                else:
                    raise AssertionError(f"Unknown token channel: {ev}")
            elif etype == "done":
                return {
                    "think": "".join(think_parts),
                    "content": "".join(content_parts),
                    "tool": "".join(tool_parts),
                    "think_events": think_event_count,
                    "done": ev,
                }
            elif etype == "error":
                raise AssertionError(f"Worker returned error: {ev}")
            else:
                raise AssertionError(f"Unexpected event: {ev}")

    def close(self) -> None:
        try:
            self.send({"cmd": "quit"})
        except Exception:
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()


def test_section_1_cli_singleshot() -> None:
    print("=== Section 1: CLI Single-Shot (--no-think & --think-budget) ===")

    # Test A: --no-think --temp 0
    res_a = subprocess.run(
        [
            str(MXW_CHAT),
            "--model", str(MODEL_PATH),
            "--tokenizer", str(TOK_DIR),
            "--max-seq", str(MAX_SEQ),
            "--no-think",
            "--temp", "0",
            "--max-tokens", "64",
            "--prompt", "What is the capital of France? Answer in one short sentence.",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert_cond(res_a.returncode == 0, f"Test A failed rc={res_a.returncode}\nstderr:\n{res_a.stderr}")
    assert_cond("arch=Qwen3.5" in res_a.stderr, f"Missing arch=Qwen3.5 in stderr:\n{res_a.stderr}")
    assert_cond("kv=hybrid" in res_a.stderr, f"Expected auto kv=hybrid in stderr:\n{res_a.stderr}")
    arena_a = parse_arena_mib(res_a.stderr)
    assert_cond(arena_a <= MAX_ARENA_MIB, f"Arena {arena_a:.2f} MiB > {MAX_ARENA_MIB} MiB")
    out_a = res_a.stdout.strip()
    assert_cond("<think>" not in out_a and "</think>" not in out_a, f"Think tag leaked in --no-think: {out_a!r}")
    assert_cond("Paris" in out_a, f"Expected 'Paris' in answer, got: {out_a!r}")
    print(f"  [PASS] Test A (--no-think): arena={arena_a:.2f} MiB | out={out_a!r}")

    # Test B: --think-budget 256 --temp 0
    res_b = subprocess.run(
        [
            str(MXW_CHAT),
            "--model", str(MODEL_PATH),
            "--tokenizer", str(TOK_DIR),
            "--max-seq", str(MAX_SEQ),
            "--think-budget", "256",
            "--temp", "0",
            "--max-tokens", "512",
            "--prompt", "Compute 47 * 53 step by step.",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert_cond(res_b.returncode == 0, f"Test B failed rc={res_b.returncode}\nstderr:\n{res_b.stderr}")
    arena_b = parse_arena_mib(res_b.stderr)
    assert_cond(arena_b <= MAX_ARENA_MIB, f"Arena {arena_b:.2f} MiB > {MAX_ARENA_MIB} MiB")
    out_b = res_b.stdout
    assert_cond("</think>" in out_b, f"Expected </think> in Test B output:\n{out_b}")
    after_think = out_b.split("</think>", 1)[1]
    assert_cond("2491" in after_think, f"Expected '2491' after </think>, got:\n{after_think}")
    print(f"  [PASS] Test B (--think-budget 256): arena={arena_b:.2f} MiB | </think> closed | '2491' verified")


def test_section_2_and_3_stdio_worker() -> None:
    print("=== Section 2: --stdio-json Worker Protocol, Think-Strip & Tool Call ===")
    worker = StdioWorker()
    try:
        r = worker.ready
        assert_cond(r.get("arch") == "Qwen3.5", f"Expected arch=Qwen3.5, got {r}")
        assert_cond(r.get("max_seq") == MAX_SEQ, f"Expected max_seq={MAX_SEQ}, got {r}")
        assert_cond(float(r.get("arena_mib", 9999.0)) <= MAX_ARENA_MIB, f"Arena too large: {r}")
        print(f"  [PASS] ready: arch={r['arch']} max_seq={r['max_seq']} arena_mib={r['arena_mib']:.2f}")

        # Turn 1: think=true, think_budget=256, temp=0
        t1 = worker.run_turn(
            "user",
            "My secret code is 7391. Please compute 12 + 30 and confirm you remembered my secret code.",
            think=True,
            think_budget=256,
            max_tokens=128,
            temp=0.0,
        )
        assert_cond(len(t1["think"].strip()) > 0, f"Expected non-empty think channel, got: {t1}")
        assert_cond(len(t1["content"].strip()) > 0, f"Expected non-empty content channel, got: {t1}")
        assert_cond("<think>" not in t1["content"] and "</think>" not in t1["content"],
                    f"Think tags leaked into content: {t1['content']!r}")
        assert_cond("42" in t1["content"], f"Expected '42' in Turn 1 content: {t1['content']!r}")
        ctx1 = int(t1["done"]["ctx"])
        think_tok1 = int(t1["done"]["think_tok"])
        print(f"  [PASS] Turn 1 (think): think_tok={think_tok1}, ctx={ctx1}, content={t1['content'].strip()[:80]!r}")

        # Turn 2: think=false, temp=0 -> verifies lossless <think> strip & context recall
        t2 = worker.run_turn(
            "user",
            "What was my secret code? Answer with just the number.",
            think=False,
            max_tokens=32,
            temp=0.0,
        )
        assert_cond("7391" in t2["content"], f"Expected '7391' in Turn 2 content, got: {t2['content']!r}")
        ctx2 = int(t2["done"]["ctx"])
        if think_tok1 > 30:
            assert_cond(ctx2 < ctx1, f"Expected <think> strip to reduce ctx ({ctx2} vs ctx1={ctx1}, think_tok1={think_tok1})")
        print(f"  [PASS] Turn 2 (think-strip): ctx {ctx1} -> {ctx2} (stripped {think_tok1} think tok), content={t2['content'].strip()!r}")

        # Tool-call turn using web/tools.py system prompt + Qwen3.5 XML tool-call format instructions
        tool_sys = build_system_prompt(web_search=True) + (
            "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
            "<tool_call>\n<function=web_search>\n<parameter=query>\nsearch query here\n</parameter>\n"
            "</function>\n</tool_call>"
        )
        worker.reset(system=tool_sys, history=[])
        tc = worker.run_turn(
            "user",
            "What is the latest stable Python 3 release right now? Use web_search to check.",
            think=True,
            think_budget=256,
            max_tokens=160,
            temp=0.0,
        )
        assert_cond(tc["done"]["finish_reason"] == "tool_call",
                    f"Expected finish_reason=tool_call, got: {tc['done']} | content={tc['content']!r}")
        parsed = parse_tool_calls(tc["done"]["tool_call_raw"])
        assert_cond(len(parsed) >= 1 and parsed[0]["name"] == "web_search",
                    f"Invalid parsed tool calls: {parsed} from raw={tc['done']['tool_call_raw']!r}")
        print(f"  [PASS] Tool call: name={parsed[0]['name']} args={parsed[0]['arguments']}")

        tr = worker.run_turn(
            "tool_response",
            "Search results: Python 3.14.2 (released December 5, 2025) is the latest stable Python 3 release.",
            think=False,
            max_tokens=96,
            temp=0.0,
        )
        assert_cond(tr["done"]["finish_reason"] == "stop", f"Expected stop after tool_response, got: {tr['done']}")
        assert_cond("3.14.2" in tr["content"], f"Expected '3.14.2' in synthesis, got: {tr['content']!r}")
        print(f"  [PASS] Tool response synthesis: {tr['content'].strip()[:100]!r}")

        # Section 3: SIGUSR1 abort mid-<think>
        print("=== Section 3: SIGUSR1 Abort mid-<think> ===")
        worker.reset(system="You are a helpful math assistant.", history=[])
        ab = worker.run_turn(
            "user",
            "Compute the prime factorization of every integer from 100 to 130 step by step.",
            think=True,
            think_budget=1024,
            max_tokens=512,
            temp=0.0,
            abort_after_think_events=10,
        )
        assert_cond(ab["done"]["finish_reason"] == "aborted",
                    f"Expected finish_reason=aborted, got: {ab['done']}")
        print(f"  [PASS] SIGUSR1 abort: think_events={ab['think_events']}, finish_reason={ab['done']['finish_reason']}, ctx={ab['done']['ctx']}")

        # Verify worker is alive and answers next turn cleanly
        rec = worker.run_turn(
            "user",
            "Never mind that. What is 6 * 7? Answer with just the number.",
            think=False,
            max_tokens=32,
            temp=0.0,
        )
        assert_cond(rec["done"]["finish_reason"] == "stop", f"Expected stop after recovery, got: {rec['done']}")
        assert_cond("42" in rec["content"], f"Expected '42' after recovery, got: {rec['content']!r}")
        print(f"  [PASS] Recovery turn: content={rec['content'].strip()!r}, ctx={rec['done']['ctx']}")
    finally:
        worker.close()


def test_section_4_lru_cache() -> None:
    print("=== Section 4: Multi-Chat Prefix-LRU-Cache Speed & Bit-Exactness ===")
    # Build a ~512-token Chat A context
    system_a = (
        "You are an expert systems engineer specializing in Maxwell GPU architectures, "
        "quantized neural network inference, and deterministic low-latency C++/CUDA engines."
    )
    paragraph = (
        "On NVIDIA Quadro K620 (GM107, sm_50), memory bandwidth is 28.8 GB/s gross and ~26.0 GB/s net. "
        "The Gated DeltaNet recurrent state occupies 50.25 MiB in FP32 across 24 layers, while 8 full-attention "
        "layers use an 80 MiB HYBRID KV cache at 8192 context length with INT8 rotary keys and INT4 value blocks. "
    )
    history_a = [
        {"role": "user", "content": "Please memorize these architecture notes:\n" + (paragraph * 6)},
        {"role": "assistant", "content": "Understood. I have noted the Quadro K620 bandwidth, DeltaNet state size, and HYBRID KV layout."},
        {"role": "user", "content": "Also note project codename: MAXWELL-ORION-9472.\n" + (paragraph * 3)},
        {"role": "assistant", "content": "Noted: project codename MAXWELL-ORION-9472 is recorded alongside the K620 specifications."},
    ]
    system_b = "You are a concise chef."
    history_b = [
        {"role": "user", "content": "List three ingredients for a classic tomato pasta sauce."},
        {"role": "assistant", "content": "Tomatoes, olive oil, and garlic."},
    ]
    probe_prompt = "State the project codename and the exact FP32 DeltaNet state size in MiB in one sentence."

    worker = StdioWorker()
    try:
        # 1) Cold reset of Chat A
        ev_cold, t_cold = worker.reset(system=system_a, history=history_a)
        replay_len = int(ev_cold["ctx"])
        assert_cond(replay_len >= 400, f"Expected >= 400 tokens in Chat A history, got {replay_len}")
        assert_cond(int(ev_cold.get("cached_tok", -1)) == 0, f"Expected cached_tok=0 on cold reset, got {ev_cold}")
        assert_cond(int(ev_cold["prefill_tok"]) == replay_len, f"Expected full prefill on cold reset, got {ev_cold}")
        print(f"  Cold Chat A reset: ctx={replay_len}, prefill_tok={ev_cold['prefill_tok']}, t_cold={t_cold*1000:.1f} ms")

        # 2) Switch to Chat B (triggers export of Chat A into LRU slot) + run a turn in Chat B
        ev_b, _ = worker.reset(system=system_b, history=history_b)
        tb = worker.run_turn("user", "Add one herb.", think=False, max_tokens=24, temp=0.0)
        assert_cond(len(tb["content"].strip()) > 0, f"Chat B turn failed: {tb}")

        # 3) Warm switch back to Chat A (should hit LRU cache with 0 prefill tokens!)
        ev_warm, t_warm = worker.reset(system=system_a, history=history_a)
        assert_cond(int(ev_warm["ctx"]) == replay_len, f"Warm ctx mismatch: {ev_warm}")
        assert_cond(int(ev_warm.get("cached_tok", 0)) == replay_len,
                    f"Expected cached_tok=={replay_len}, got {ev_warm}")
        assert_cond(int(ev_warm["prefill_tok"]) == 0,
                    f"Expected prefill_tok==0 on exact cache hit, got {ev_warm}")
        speedup = t_cold / max(t_warm, 1e-6)
        assert_cond(t_warm < 0.150, f"Warm switch too slow: {t_warm*1000:.2f} ms >= 150 ms")
        print(f"  [PASS] Warm Chat A reset: cached_tok={ev_warm['cached_tok']}, prefill_tok={ev_warm['prefill_tok']}, "
              f"t_warm={t_warm*1000:.2f} ms ({speedup:.1f}x speedup)")

        # 4) Greedy turn on Warm-Restored Chat A
        warm_turn = worker.run_turn("user", probe_prompt, think=False, max_tokens=48, temp=0.0)
        warm_text = warm_turn["content"]
        assert_cond("MAXWELL-ORION-9472" in warm_text, f"Expected codename in warm_text: {warm_text!r}")
    finally:
        worker.close()

    # 5) Fresh worker (no cache) -> Cold Reset Chat A + identical greedy turn -> 100% bit-exactness check
    fresh = StdioWorker()
    try:
        ev_ref, _ = fresh.reset(system=system_a, history=history_a)
        assert_cond(int(ev_ref.get("cached_tok", -1)) == 0, f"Fresh worker had cache hit? {ev_ref}")
        cold_turn = fresh.run_turn("user", probe_prompt, think=False, max_tokens=48, temp=0.0)
        cold_text = cold_turn["content"]
        assert_cond(warm_text == cold_text,
                    f"Bit-exactness mismatch!\n  warm={warm_text!r}\n  cold={cold_text!r}")
        print(f"  [PASS] Bit-exact greedy match (warm == cold): {warm_text.strip()!r}")
    finally:
        fresh.close()


def test_section_5_mid_prefill_abort() -> None:
    print("\n=== Section 5: Mid-Prefill SIGUSR1 Abort ===")
    worker = StdioWorker()
    try:
        worker.reset(system="You are helpful.")
        # Build a ~600-token prompt so chunked prefill (128-tok chunks) takes > 2s and can be aborted mid-prefill.
        long_prompt = ("Summarize the following technical notes carefully: " +
                       "Quadro K620 GM107 sm_50 2048 MiB DDR3 bandwidth 26 GB/s Gated DeltaNet HYBRID KV cache. " * 40)
        t0 = time.monotonic()
        worker.send({
            "cmd": "user",
            "content": long_prompt,
            "think": False,
            "max_tokens": 64,
            "temp": 0.0,
        })
        time.sleep(0.35)
        worker.proc.send_signal(signal.SIGUSR1)
        done_ev = None
        while True:
            ev = worker.read_event()
            if ev.get("type") == "done":
                done_ev = ev
                break
            if ev.get("type") == "error":
                raise AssertionError(f"Unexpected error on mid-prefill abort: {ev}")
        elapsed = time.monotonic() - t0
        assert_cond(done_ev is not None, "Missing done event after mid-prefill SIGUSR1")
        assert_cond(done_ev.get("finish_reason") == "aborted",
                    f"Expected finish_reason='aborted', got {done_ev}")
        assert_cond(int(done_ev.get("ctx", -1)) == 0,
                    f"Expected ctx=0 after mid-prefill abort reset, got {done_ev}")
        assert_cond(elapsed < 6.0, f"Mid-prefill abort took too long: {elapsed:.2f}s")
        print(f"  [PASS] Mid-prefill SIGUSR1 aborted cleanly in {elapsed:.2f}s (ctx={done_ev['ctx']})")

        # Verify worker stays completely healthy for a subsequent turn
        follow = worker.run_turn("user", "Say OK.", think=False, max_tokens=16, temp=0.0)
        assert_cond(len(follow["content"].strip()) > 0, f"Follow-up turn failed after mid-prefill abort: {follow}")
        print(f"  [PASS] Post-abort follow-up turn succeeded: {follow['content'].strip()!r}")
    finally:
        worker.close()


def main() -> int:
    for p in (MXW_CHAT, MODEL_PATH, TOK_DIR):
        assert_cond(p.exists(), f"Required path missing: {p}")

    test_section_1_cli_singleshot()
    test_section_2_and_3_stdio_worker()
    test_section_4_lru_cache()
    test_section_5_mid_prefill_abort()
    print("\nALL QWEN3.5 CLI & STDIO-JSON TESTS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
