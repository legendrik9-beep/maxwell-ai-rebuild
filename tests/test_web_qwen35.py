#!/usr/bin/env python3
"""Full-stack HTTP/SSE integration test for maxwell-llm Web UI on Qwen3.5-4B (.mxw v3).

Verifies on the real Quadro K620 (sm_50):
  1. GET / + static assets (/app.js, /markdown.js, /styles.css) + GET /api/status
     (ready=True, arch="Qwen3.5", max_seq=8192, arena_mib<=1878.0)
  2. Folders & Chats CRUD + SQLite persistence in an isolated /tmp/ DB
  3. Live SSE Thinking + Content turn (19 * 23 = 437, clean channel separation, DB persistence)
  4. Multi-chat SQLite -> Host-RAM Prefix-LRU-Cache hit proof (reset_cached_tok > 0, 437 + 3 = 440)
  5. SSRF guard (127.0.0.1 & 192.168.188.39 blocked) + live Web-Search SSE tool loop
  6. Production DB safety: web/data/chat.db* SHA256/mtime unchanged before & after
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from web.search import SSRFBlockedError, validate_public_url  # noqa: E402

MAX_ARENA_MIB = 1878.0
PROD_DB_FILES = [
    REPO_ROOT / "web" / "data" / "chat.db",
    REPO_ROOT / "web" / "data" / "chat.db-wal",
    REPO_ROOT / "web" / "data" / "chat.db-shm",
]


def assert_cond(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def snapshot_prod_db() -> dict[str, dict[str, Any]]:
    snap: dict[str, dict[str, Any]] = {}
    for p in PROD_DB_FILES:
        if p.exists():
            st = p.stat()
            h = hashlib.sha256()
            with p.open("rb") as f:
                while True:
                    chunk = f.read(65536)
                    if not chunk:
                        break
                    h.update(chunk)
            snap[str(p)] = {
                "exists": True,
                "size": st.st_size,
                "mtime_ns": st.st_mtime_ns,
                "sha256": h.hexdigest(),
            }
        else:
            snap[str(p)] = {"exists": False}
    return snap


def pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def is_searxng_up(url: str = "http://127.0.0.1:8888") -> bool:
    try:
        r = httpx.get(f"{url}/search", params={"q": "test", "format": "json"}, timeout=2.5)
        return r.status_code == 200
    except Exception:
        return False


async def post_sse(
    client: httpx.AsyncClient,
    url: str,
    payload: dict[str, Any],
) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    async with client.stream("POST", url, json=payload, timeout=180.0) as resp:
        assert_cond(
            resp.status_code == 200,
            f"Expected 200 from {url}, got {resp.status_code}: {await resp.aread()}",
        )
        ev_name = "message"
        data_lines: list[str] = []
        async for raw_line in resp.aiter_lines():
            line = raw_line.rstrip("\r")
            if line == "":
                if data_lines:
                    data = json.loads("\n".join(data_lines))
                    events.append((ev_name, data))
                    ev_name = "message"
                    data_lines = []
                continue
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].strip())
        if data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


async def test_ssrf_guard() -> None:
    print("[5a] Testing SSRF guard...")
    for bad_url in ("http://127.0.0.1:8080/api/status", "http://192.168.188.39/"):
        blocked = False
        try:
            await validate_public_url(bad_url)
        except SSRFBlockedError as exc:
            blocked = True
            print(f"  OK blocked {bad_url} -> {exc}")
        assert_cond(blocked, f"SSRF guard failed to block {bad_url}")


async def run_suite() -> None:
    prod_before = snapshot_prod_db()
    tmp_db = Path(f"/tmp/mxw_test_web_{os.getpid()}.db")
    port = pick_free_port()
    base_url = f"http://127.0.0.1:{port}"

    env = os.environ.copy()
    env["MXW_DB_PATH"] = str(tmp_db)
    env["PYTHONUNBUFFERED"] = "1"
    searxng_up = is_searxng_up("http://127.0.0.1:8888")
    if searxng_up:
        env["MXW_SEARCH_PROVIDER"] = "searxng"
        env["MXW_SEARXNG_URL"] = "http://127.0.0.1:8888"
        print("[env] Local SearXNG detected at http://127.0.0.1:8888")
    else:
        env.pop("MXW_SEARCH_PROVIDER", None)
        env.pop("MXW_SEARXNG_URL", None)
        print("[env] Local SearXNG not running; using default ddgs fallback")

    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "web.server:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    print(f"[start] Launching uvicorn on {base_url} (db={tmp_db})...")
    proc = subprocess.Popen(
        cmd,
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    try:
        async with httpx.AsyncClient(base_url=base_url, timeout=30.0) as client:
            # Wait for worker ready
            deadline = time.monotonic() + 90.0
            status: dict[str, Any] | None = None
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    out = proc.stdout.read() if proc.stdout else ""
                    raise RuntimeError(f"uvicorn exited early (rc={proc.returncode}):\n{out}")
                try:
                    r = await client.get("/api/status")
                    if r.status_code == 200:
                        cand = r.json()
                        if cand.get("ready"):
                            status = cand
                            break
                except Exception:
                    pass
                await asyncio.sleep(0.5)

            assert_cond(status is not None, "Timed out waiting for /api/status ready=True")

            # 1. GET / + static assets + /api/status
            print(f"[1] Checking static assets & /api/status -> {status}")
            assert_cond(status["ready"] is True, f"Expected ready=True: {status}")
            assert_cond(status["arch"] == "Qwen3.5", f"Expected arch='Qwen3.5', got {status['arch']!r}")
            assert_cond(status["max_seq"] == 8192, f"Expected max_seq=8192, got {status['max_seq']}")
            assert_cond(
                1000.0 < float(status["arena_mib"]) <= MAX_ARENA_MIB,
                f"Unexpected arena_mib={status['arena_mib']} (limit <= {MAX_ARENA_MIB})",
            )

            r_idx = await client.get("/")
            assert_cond(r_idx.status_code == 200, f"GET / failed: {r_idx.status_code}")
            assert_cond("Qwen3.5-4B" in r_idx.text, "index.html missing Qwen3.5-4B")
            assert_cond("0 / 8192" in r_idx.text, "index.html missing 0 / 8192")
            assert_cond("LFM3" not in r_idx.text, "index.html still contains LFM3")
            for asset in ("/app.js", "/markdown.js", "/styles.css"):
                r_a = await client.get(asset)
                assert_cond(r_a.status_code == 200 and len(r_a.text) > 100, f"Asset {asset} failed")
            print("  [1] PASS")

            # 2. Folders & Chats CRUD
            print("[2] Testing Folders & Chats CRUD...")
            r_f = await client.post("/api/folders", json={"name": "Qwen3.5 Tests"})
            assert_cond(r_f.status_code == 201, f"Create folder failed: {r_f.text}")
            folder_id = r_f.json()["id"]

            r_fr = await client.patch(f"/api/folders/{folder_id}", json={"name": "Qwen3.5 Verified"})
            assert_cond(r_fr.status_code == 200 and r_fr.json()["name"] == "Qwen3.5 Verified", "Rename folder failed")

            r_ca = await client.post("/api/chats", json={"title": "New Chat", "folder_id": folder_id})
            assert_cond(r_ca.status_code == 201, f"Create Chat A failed: {r_ca.text}")
            chat_a = r_ca.json()["id"]
            assert_cond(r_ca.json()["folder_id"] == folder_id, "Chat A folder_id mismatch")

            # Move to root and back to folder
            r_mv1 = await client.patch(f"/api/chats/{chat_a}", json={"folder_id": None})
            assert_cond(r_mv1.status_code == 200 and r_mv1.json()["folder_id"] is None, "Move to root failed")
            r_mv2 = await client.patch(f"/api/chats/{chat_a}", json={"folder_id": folder_id})
            assert_cond(r_mv2.status_code == 200 and r_mv2.json()["folder_id"] == folder_id, "Move back failed")

            r_chats = await client.get("/api/chats")
            assert_cond(any(c["id"] == chat_a for c in r_chats.json()["chats"]), "Chat A not listed")
            print("  [2] PASS")

            # 3. Live SSE Thinking + Content Turn (Chat A)
            print("[3] Testing Live SSE Thinking + Content on Chat A (19 * 23)...")
            ev_a1 = await post_sse(
                client,
                f"/api/chats/{chat_a}/messages",
                {
                    "content": "Compute 19 * 23 and reply concisely.",
                    "think": True,
                    "think_effort": "fast",
                    "web_search": False,
                    "temp": 0.0,
                    "max_tokens": 256,
                },
            )
            think_a1 = "".join(d.get("text", "") for e, d in ev_a1 if e == "think")
            content_a1 = "".join(d.get("text", "") for e, d in ev_a1 if e == "content")
            done_a1 = [d for e, d in ev_a1 if e == "done"]
            assert_cond(len(done_a1) == 1, f"Expected 1 done event, got {len(done_a1)}")
            assert_cond(len(think_a1.strip()) > 0, "Expected non-empty think stream")
            assert_cond("437" in content_a1, f"Expected '437' in content, got: {content_a1!r}")
            assert_cond(
                "<think>" not in content_a1 and "</think>" not in content_a1,
                f"Leaked <think> tags in content: {content_a1!r}",
            )

            chat_a_db = (await client.get(f"/api/chats/{chat_a}")).json()
            assert_cond(len(chat_a_db["messages"]) == 2, f"Expected 2 persisted messages, got {len(chat_a_db['messages'])}")
            asst_a1 = chat_a_db["messages"][1]
            assert_cond(len(asst_a1["thinking"].strip()) > 0, "Thinking not persisted in SQLite")
            assert_cond("437" in asst_a1["content"], "Content '437' not persisted in SQLite")
            print(
                f"  [3] PASS (think={len(think_a1)} chars, content={content_a1.strip()!r}, "
                f"decode={done_a1[0]['stats']['decode_tps']:.2f} tok/s)"
            )

            # 4. Multi-Chat SQLite -> Host-RAM-LRU-Cache-Hit Proof
            print("[4] Testing Multi-Chat switch & Host-RAM Prefix-LRU-Cache hit...")
            chat_b = (await client.post("/api/chats", json={"title": "Chat B"})).json()["id"]
            ev_b1 = await post_sse(
                client,
                f"/api/chats/{chat_b}/messages",
                {
                    "content": "Reply with the single word: OK.",
                    "think": False,
                    "web_search": False,
                    "temp": 0.0,
                    "max_tokens": 32,
                },
            )
            gen_b1 = [d for e, d in ev_b1 if e == "status" and d.get("phase") == "generating"]
            assert_cond(len(gen_b1) == 1 and gen_b1[0]["did_reset"] is True, f"Expected did_reset=True on Chat B: {gen_b1}")
            assert_cond(any(e == "done" for e, _ in ev_b1), "Missing done on Chat B")

            # Switch back to Chat A -> must hit Host-RAM LRU Cache!
            t_sw = time.perf_counter()
            ev_a2 = await post_sse(
                client,
                f"/api/chats/{chat_a}/messages",
                {
                    "content": "Add 3 to that number.",
                    "think": False,
                    "web_search": False,
                    "temp": 0.0,
                    "max_tokens": 64,
                },
            )
            sw_elapsed = time.perf_counter() - t_sw
            gen_a2 = [d for e, d in ev_a2 if e == "status" and d.get("phase") == "generating"]
            content_a2 = "".join(d.get("text", "") for e, d in ev_a2 if e == "content")
            done_a2 = [d for e, d in ev_a2 if e == "done"]
            assert_cond(len(gen_a2) == 1, f"Missing generating status on Chat A2: {gen_a2}")
            assert_cond(gen_a2[0]["did_reset"] is True, f"Expected did_reset=True on Chat A2: {gen_a2[0]}")
            cached_tok = int(gen_a2[0].get("reset_cached_tok", 0))
            assert_cond(
                cached_tok > 0,
                f"Expected Host-RAM LRU cache hit (reset_cached_tok > 0), got: {gen_a2[0]}",
            )
            assert_cond(len(done_a2) == 1, "Missing done on Chat A2")
            assert_cond(
                int(done_a2[0]["stats"].get("cached_tok", 0)) == cached_tok,
                f"stats.cached_tok mismatch: {done_a2[0]['stats']}",
            )
            assert_cond("440" in content_a2, f"Expected '440' in Chat A2 content, got: {content_a2!r}")
            print(
                f"  [4] PASS (reset_cached_tok={cached_tok}, reset_prefill_tok={gen_a2[0].get('reset_prefill_tok')}, "
                f"content={content_a2.strip()!r}, turn={sw_elapsed:.2f}s)"
            )

            # 5. SSRF Guard + Web-Search Tool Loop
            await test_ssrf_guard()
            print("[5b] Testing live Web-Search Tool-Loop on Chat B...")
            ev_web = await post_sse(
                client,
                f"/api/chats/{chat_b}/messages",
                {
                    "content": "What is the latest stable Python 3 release right now? Use web_search to check and answer in one concise sentence.",
                    "think": True,
                    "think_effort": "fast",
                    "web_search": True,
                    "temp": 0.0,
                    "max_tokens": 256,
                },
            )
            tool_calls = [d for e, d in ev_web if e == "tool_call"]
            tool_results = [d for e, d in ev_web if e == "tool_result"]
            content_web = "".join(d.get("text", "") for e, d in ev_web if e == "content")
            done_web = [d for e, d in ev_web if e == "done"]
            assert_cond(len(done_web) == 1, f"Missing done event in web search test: {ev_web}")
            assert_cond(len(tool_calls) >= 1, f"Expected >= 1 tool_call event, got: {tool_calls}")
            assert_cond(
                tool_calls[0].get("name") == "web_search",
                f"Expected web_search tool call, got: {tool_calls[0]}",
            )
            assert_cond(len(tool_results) >= 1, f"Expected >= 1 tool_result event, got: {tool_results}")
            assert_cond(len(content_web.strip()) > 0, "Expected non-empty content after web_search")
            sources_web = done_web[0].get("sources", [])
            if searxng_up:
                assert_cond(len(sources_web) >= 1, f"Expected >= 1 source from SearXNG, got: {tool_results}")
            print(
                f"  [5b] PASS (tool_calls={len(tool_calls)}, sources={len(sources_web)}, "
                f"provider={tool_results[0].get('provider')}, content={content_web.strip()[:140]!r})"
            )

    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

        # Clean up temporary SQLite files
        for suffix in ("", "-wal", "-shm"):
            p = Path(str(tmp_db) + suffix)
            if p.exists():
                p.unlink()

    # 6. Unit regressions for v4.1 hardening (LeadingThinkCloseFilter, RFC-6598 SSRF, markdown.js, tools.py)
    print("[6a] Testing v4.1 unit regressions (think filter, RFC-6598, tools.py, markdown.js)...")
    from web.search import _is_forbidden_ip
    from web.server import LeadingThinkCloseFilter
    from web.tools import parse_tool_calls

    # LeadingThinkCloseFilter: strips leading split </think>\n\n, preserves literal <think>code</think> after first char
    flt = LeadingThinkCloseFilter()
    out_chunks = [
        flt.feed("</th"),
        flt.feed("ink>\n\nHello "),
        flt.feed("<think>code</think>"),
        flt.feed(" end"),
        flt.flush(),
    ]
    joined = "".join(out_chunks)
    assert_cond(
        joined == "Hello <think>code</think> end",
        f"LeadingThinkCloseFilter mismatch: {joined!r}",
    )

    # RFC-6598 CGNAT / Tailscale 100.64.0.1 must be blocked
    assert_cond(_is_forbidden_ip("100.64.0.1"), "RFC-6598 100.64.0.1 must be blocked")
    assert_cond(not _is_forbidden_ip("93.184.216.34"), "Public IP 93.184.216.34 must be allowed")

    # tools.py: quoted names + multiple functions + truncated trailing </tool_call>
    raw_tc = (
        '<tool_call>\n<function="web_search">\n<parameter="query">test1</parameter>\n</function>\n'
        '<function=fetch_page>\n<parameter=url>https://example.com</parameter>\n</function>\n</tool_call>\n'
        '<tool_call>\n<function=web_search>\n<parameter=query>rescued</parameter>\n</function>'
    )
    parsed_tc = parse_tool_calls(raw_tc)
    assert_cond(len(parsed_tc) == 3, f"Expected 3 parsed tool calls, got {parsed_tc}")
    assert_cond(parsed_tc[0]["name"] == "web_search" and parsed_tc[0]["arguments"]["query"] == "test1", str(parsed_tc))
    assert_cond(parsed_tc[2]["arguments"]["query"] == "rescued", str(parsed_tc))

    # markdown.js URL protection check (via node if installed, otherwise static check)
    import shutil
    md_js = REPO_ROOT / "web" / "static" / "markdown.js"
    node_bin = shutil.which("node")
    if node_bin:
        js_probe = (
            f'const fs=require("fs"); const vm=require("vm"); const ctx={{window:{{}}}}; '
            f'vm.runInNewContext(fs.readFileSync({json.dumps(str(md_js))},"utf8"), ctx); '
            f'const r1=ctx.window.MxwMarkdown.render("See https://docs.python.org/3/library/__main__.html"); '
            f'const r2=ctx.window.MxwMarkdown.render("[Py](https://en.wikipedia.org/wiki/Python_(programming_language))"); '
            f'if(!r1.includes(\'href="https://docs.python.org/3/library/__main__.html"\') || r1.includes("<strong>")) process.exit(2); '
            f'if(!r2.includes(\'href="https://en.wikipedia.org/wiki/Python_(programming_language)"\')) process.exit(3);'
        )
        res_node = subprocess.run([node_bin, "-e", js_probe], check=False)
        assert_cond(res_node.returncode == 0, f"markdown.js node check failed with rc={res_node.returncode}")
    else:
        md_src = md_js.read_text(encoding="utf-8")
        assert_cond("\\u0000LK" in md_src and "trimBalancedUrl" in md_src, "markdown.js missing LK placeholder/paren balancer")
    print("  [6a] PASS: v4.1 unit regressions passed.")

    # 7. Verify production DB was never touched
    prod_after = snapshot_prod_db()
    assert_cond(
        prod_before == prod_after,
        f"CRITICAL: Production DB changed!\nbefore={prod_before}\nafter={prod_after}",
    )
    print("[7] PASS: web/data/chat.db* SHA256/mtime 100% unchanged and /tmp DB cleaned up.")
    print("ALL TESTS PASSED!")


if __name__ == "__main__":
    asyncio.run(run_suite())
