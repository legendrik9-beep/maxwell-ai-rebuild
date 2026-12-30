"""Persistent mxw_chat --stdio-json subprocess manager with stateful KV/Conv tracking."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import signal
from pathlib import Path
from typing import Any, AsyncIterator

from .tools import build_system_prompt

logger = logging.getLogger("mxw.worker")

REPO_ROOT = Path(__file__).resolve().parent.parent


class WorkerError(RuntimeError):
    """Raised on mxw_chat worker communication or startup failures."""


class MxwWorker:
    """Manages a single persistent mxw_chat --stdio-json child process for the K620."""

    def __init__(
        self,
        *,
        binary: str | None = None,
        model_path: str | None = None,
        tokenizer_dir: str | None = None,
        max_seq: int | None = None,
        kv_dtype: str | None = None,
        use_cpu: bool | None = None,
    ) -> None:
        self.binary = binary or os.environ.get("MXW_BIN", str(REPO_ROOT / "build" / "mxw_chat"))
        if model_path:
            self.model_path = model_path
        elif "MXW_MODEL" in os.environ:
            self.model_path = os.environ["MXW_MODEL"]
        else:
            v41 = REPO_ROOT / "artifacts" / "qwen35-4b-v41.mxw"
            v3 = REPO_ROOT / "artifacts" / "qwen35-4b-v3.mxw"
            self.model_path = str(v41 if v41.exists() else v3)
        self.tokenizer_dir = tokenizer_dir or os.environ.get(
            "MXW_TOKENIZER", str(REPO_ROOT / "artifacts" / "qwen3.5-4b")
        )
        self.configured_max_seq = int(max_seq or os.environ.get("MXW_MAX_SEQ", "12288"))
        self.kv_dtype = kv_dtype or os.environ.get("MXW_KV", "hybrid")
        self.use_cpu = (
            use_cpu
            if use_cpu is not None
            else os.environ.get("MXW_CPU", "").strip().lower() in ("1", "true", "yes")
        )

        self._proc: asyncio.subprocess.Process | None = None
        self._stderr_task: asyncio.Task[None] | None = None
        self._lock = asyncio.Lock()

        # Metadata from initial {"type": "ready", ...}
        self.ready: bool = False
        self.arch: str = ""
        self.max_seq: int = self.configured_max_seq
        self.arena_mib: float = 0.0
        self.weights_mib: float = 0.0
        self.kv_mib: float = 0.0

        # Active stateful KV/Conv cache tracking
        self.active_chat_id: str | None = None
        self.active_web_search: bool | None = None
        self.ctx_pos: int = 0
        self.reset_count: int = 0
        self._turn_in_flight: bool = False
        self._reset_in_flight: bool = False

    @property
    def busy(self) -> bool:
        return self._lock.locked()

    def try_acquire_nowait(self) -> bool:
        """Atomically acquire the worker lock without waiting (returns False if busy)."""
        if self._lock.locked():
            return False
        # Schedule immediate lock acquisition; since lock is unlocked in single-threaded asyncio,
        # we use an explicit helper in async code. See acquire_or_busy().
        return True

    async def acquire_or_busy(self) -> bool:
        """Acquire the exclusive generation lock if free; immediately return False if busy."""
        if self._lock.locked():
            return False
        await self._lock.acquire()
        return True

    def release(self) -> None:
        if self._lock.locked():
            self._lock.release()

    def invalidate_chat(self, chat_id: str) -> None:
        """Mark active chat state invalid (e.g. after deleting a chat)."""
        if self.active_chat_id == chat_id:
            self.active_chat_id = None
            self.active_web_search = None

    def status_dict(self, search_provider: str) -> dict[str, Any]:
        return {
            "ready": self.ready and self._is_alive(),
            "busy": self.busy,
            "arch": self.arch,
            "max_seq": self.max_seq,
            "ctx": self.ctx_pos,
            "arena_mib": self.arena_mib,
            "weights_mib": self.weights_mib,
            "kv_mib": self.kv_mib,
            "search_provider": search_provider,
            "active_chat_id": self.active_chat_id,
            "active_web_search": self.active_web_search,
        }

    def _is_alive(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    async def _drain_stderr(self, proc: asyncio.subprocess.Process) -> None:
        assert proc.stderr is not None
        try:
            while True:
                line = await proc.stderr.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").rstrip()
                if text:
                    logger.info("[mxw_chat] %s", text)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("stderr drain ended: %s", exc)

    async def start(self) -> None:
        """Spawn mxw_chat --stdio-json and wait for the initial ready event."""
        if self._is_alive() and self.ready:
            return
        await self._cleanup_proc()

        cmd = [
            self.binary,
            "--stdio-json",
            "--model",
            self.model_path,
            "--tokenizer",
            self.tokenizer_dir,
            "--max-seq",
            str(self.configured_max_seq),
            "--kv",
            self.kv_dtype,
        ]
        if self.use_cpu:
            cmd.append("--cpu")

        logger.info("Starting mxw_chat worker: %s", " ".join(cmd))
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=4 * 1024 * 1024,
        )
        self._proc = proc
        self._stderr_task = asyncio.create_task(self._drain_stderr(proc))

        try:
            ready_ev = await asyncio.wait_for(self._read_event(), timeout=60.0)
        except Exception as exc:
            await self._cleanup_proc()
            raise WorkerError(f"mxw_chat failed to become ready: {exc}") from exc

        if ready_ev.get("type") != "ready":
            await self._cleanup_proc()
            raise WorkerError(f"Expected ready event from mxw_chat, got: {ready_ev}")

        self.ready = True
        self.arch = str(ready_ev.get("arch", ""))
        self.max_seq = int(ready_ev.get("max_seq", self.configured_max_seq))
        self.arena_mib = float(ready_ev.get("arena_mib", 0.0))
        self.weights_mib = float(ready_ev.get("weights_mib", 0.0))
        self.kv_mib = float(ready_ev.get("kv_mib", 0.0))
        self.active_chat_id = None
        self.active_web_search = None
        self.ctx_pos = 0
        logger.info(
            "mxw_chat ready: arch=%s max_seq=%d arena=%.2f MiB (w=%.2f, kv=%.2f)",
            self.arch,
            self.max_seq,
            self.arena_mib,
            self.weights_mib,
            self.kv_mib,
        )

    async def _cleanup_proc(self) -> None:
        self.ready = False
        self.active_chat_id = None
        self.active_web_search = None
        self.ctx_pos = 0
        self._turn_in_flight = False
        self._reset_in_flight = False

        proc = self._proc
        self._proc = None

        if proc is not None and proc.returncode is None:
            try:
                if proc.stdin is not None and not proc.stdin.is_closing():
                    proc.stdin.write(b'{"cmd":"quit"}\n')
                    await proc.stdin.drain()
                await asyncio.wait_for(proc.wait(), timeout=3.0)
            except Exception:
                try:
                    proc.terminate()
                    await asyncio.wait_for(proc.wait(), timeout=3.0)
                except Exception:
                    try:
                        proc.kill()
                        await proc.wait()
                    except Exception:
                        pass

        if self._stderr_task is not None:
            self._stderr_task.cancel()
            try:
                await self._stderr_task
            except (asyncio.CancelledError, Exception):
                pass
            self._stderr_task = None

    async def stop(self) -> None:
        """Gracefully shut down the child process."""
        await self._cleanup_proc()

    async def ensure_alive(self) -> None:
        """Auto-recover if mxw_chat crashed or exited unexpectedly."""
        if not self._is_alive() or not self.ready:
            logger.warning("mxw_chat worker is not alive; restarting...")
            await self.start()

    def abort(self) -> bool:
        """Send SIGUSR1 to the running mxw_chat child process only when a C++ command is in flight."""
        if self._proc is None or self._proc.returncode is not None:
            return False
        if not self._turn_in_flight and not self._reset_in_flight:
            return False
        try:
            self._proc.send_signal(signal.SIGUSR1)
            return True
        except ProcessLookupError:
            return False

    async def abort_and_drain(self, timeout: float = 12.0) -> bool:
        """Abort an in-flight turn/reset and drain stdout until its terminal event.

        If draining times out, hits EOF, or encounters a protocol error, restart the
        worker process cleanly so the next request never reads orphaned NDJSON events.
        Returns True if drained cleanly in-place, False if the worker was restarted
        (or no in-flight operation needed draining).
        """
        if not self._turn_in_flight and not self._reset_in_flight:
            return True

        was_turn = self._turn_in_flight
        was_reset = self._reset_in_flight

        if not self._is_alive():
            self._turn_in_flight = False
            self._reset_in_flight = False
            await self._restart_after_desync("worker exited during disconnect")
            return False

        if was_turn or was_reset:
            self.abort()

        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(0.1, float(timeout))
        try:
            while True:
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise asyncio.TimeoutError("Timed out draining mxw_chat stdout pipe")
                ev = await asyncio.wait_for(self._read_event(), timeout=remaining)
                ev_type = ev.get("type")
                if was_turn and ev_type == "done":
                    self.ctx_pos = int(ev.get("ctx", self.ctx_pos))
                    if self.ctx_pos == 0:
                        self.active_chat_id = None
                        self.active_web_search = None
                    self._turn_in_flight = False
                    return True
                if was_reset and ev_type == "reset_ok":
                    self.ctx_pos = int(ev.get("ctx", self.ctx_pos))
                    self.active_chat_id = None
                    self.active_web_search = None
                    self._reset_in_flight = False
                    return True
                if ev_type == "error":
                    self._turn_in_flight = False
                    self._reset_in_flight = False
                    if was_reset:
                        self.active_chat_id = None
                        self.active_web_search = None
                    return True
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            logger.warning("mxw_chat pipe drain failed (%s); restarting worker", reason)
            self._turn_in_flight = False
            self._reset_in_flight = False
            await self._restart_after_desync(reason)
            return False

    async def _restart_after_desync(self, reason: str) -> None:
        logger.warning("Restarting mxw_chat worker to recover clean pipe state: %s", reason)
        await self._cleanup_proc()
        try:
            await self.start()
        except Exception as restart_exc:
            logger.error("Worker restart after desync failed: %s", restart_exc)

    async def _send_cmd(self, payload: dict[str, Any]) -> None:
        if not self._is_alive() or self._proc is None or self._proc.stdin is None:
            raise WorkerError("mxw_chat worker is not running")
        line = (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")
        self._proc.stdin.write(line)
        await self._proc.stdin.drain()

    async def _read_event(self) -> dict[str, Any]:
        if self._proc is None or self._proc.stdout is None:
            raise WorkerError("mxw_chat stdout is not available")
        raw = await self._proc.stdout.readline()
        if not raw:
            rc = self._proc.returncode
            raise WorkerError(f"mxw_chat closed stdout unexpectedly (returncode={rc})")
        text = raw.decode("utf-8", errors="replace").strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise WorkerError(f"Invalid JSON from mxw_chat: {text[:200]}") from exc

    def _trim_history_for_context(self, history: list[dict[str, str]], char_budget: int) -> list[dict[str, str]]:
        """Keep the most recent messages fitting within a conservative character budget."""
        if not history:
            return []
        kept: list[dict[str, str]] = []
        used = 0
        for msg in reversed(history):
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role not in ("user", "assistant"):
                continue
            cost = len(content) + 32
            if kept and used + cost > char_budget:
                break
            kept.append({"role": role, "content": content})
            used += cost
        kept.reverse()
        # Avoid starting replay with a dangling assistant turn if possible.
        while kept and kept[0]["role"] != "user":
            kept.pop(0)
        return kept

    async def ensure_chat_state(
        self,
        chat_id: str,
        web_search: bool,
        history: list[dict[str, str]],
    ) -> dict[str, Any]:
        """Keep KV/Conv state if same chat & web_search & ctx < 88% max_seq; else reset+replay."""
        await self.ensure_alive()

        near_limit = self.ctx_pos >= int(0.88 * self.max_seq)
        same_session = (
            self.active_chat_id == chat_id
            and self.active_web_search == web_search
            and not near_limit
        )
        if same_session:
            return {
                "did_reset": False,
                "ctx": self.ctx_pos,
                "cached_tok": 0,
                "prefill_tok": 0,
                "prefill_tps": 0.0,
            }

        system_prompt = build_system_prompt(web_search=web_search)
        # Conservative initial char budget (~65% of max_seq at ~3.5 chars/token).
        char_budget = max(4000, int(self.max_seq * 0.65 * 3.5))
        trimmed = self._trim_history_for_context(history, char_budget)

        for attempt in range(4):
            try:
                self._reset_in_flight = True
                await self._send_cmd(
                    {
                        "cmd": "reset",
                        "system": system_prompt,
                        "history": trimmed,
                    }
                )
                ev = await self._read_event()
                self._reset_in_flight = False
            except WorkerError:
                self._reset_in_flight = False
                # Auto-recover on unexpected crash during reset.
                await self.start()
                if attempt == 3:
                    raise
                continue

            if ev.get("type") == "reset_ok":
                self.active_chat_id = chat_id
                self.active_web_search = web_search
                self.ctx_pos = int(ev.get("ctx", 0))
                self.reset_count += 1
                cached_tok = int(ev.get("cached_tok", 0))
                prefill_tok = int(ev.get("prefill_tok", 0))
                prefill_tps = float(ev.get("prefill_tps", 0.0))
                logger.info(
                    "mxw_chat reset: chat=%s ctx=%d cached_tok=%d prefill_tok=%d prefill_tps=%.1f",
                    chat_id,
                    self.ctx_pos,
                    cached_tok,
                    prefill_tok,
                    prefill_tps,
                )
                return {
                    "did_reset": True,
                    "ctx": self.ctx_pos,
                    "cached_tok": cached_tok,
                    "prefill_tok": prefill_tok,
                    "prefill_tps": prefill_tps,
                }

            err_msg = str(ev.get("message", "reset failed"))
            if "exceeds max_seq" in err_msg and trimmed:
                # Drop oldest half of history and retry cleanly.
                drop = max(2, len(trimmed) // 2)
                trimmed = trimmed[drop:]
                while trimmed and trimmed[0]["role"] != "user":
                    trimmed.pop(0)
                continue
            raise WorkerError(f"mxw_chat reset error: {err_msg}")

        raise WorkerError("Failed to reset mxw_chat state after retries")

    async def stream_turn(
        self,
        cmd: str,
        content: str,
        *,
        think: bool = True,
        max_tokens: int = 1024,
        think_budget: int = 0,
        temp: float = 0.2,
        top_k: int = 20,
        top_p: float = 0.95,
        presence_penalty: float = 0.0,
        repetition_penalty: float = 1.0,
        seed: int | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Send a 'user' or 'tool_response' command and stream NDJSON events until done/error."""
        await self.ensure_alive()

        payload: dict[str, Any] = {
            "cmd": cmd,
            "content": content,
            "think": bool(think),
            "max_tokens": int(max_tokens),
            "temp": float(temp),
            "top_k": int(top_k),
            "top_p": float(top_p),
            "presence_penalty": float(presence_penalty),
            "repetition_penalty": float(repetition_penalty),
        }
        if think_budget > 0:
            payload["think_budget"] = int(think_budget)
        if seed is not None:
            payload["seed"] = int(seed)

        try:
            self._turn_in_flight = True
            await self._send_cmd(payload)
            while True:
                ev = await self._read_event()
                ev_type = ev.get("type")
                if ev_type == "done":
                    self._turn_in_flight = False
                    self.ctx_pos = int(ev.get("ctx", self.ctx_pos))
                    if self.ctx_pos == 0:
                        self.active_chat_id = None
                        self.active_web_search = None
                    yield ev
                    return
                if ev_type == "error":
                    self._turn_in_flight = False
                    yield ev
                    return
                yield ev
        except WorkerError:
            self._turn_in_flight = False
            # Child process died mid-turn: trigger clean recovery for subsequent requests.
            await self._cleanup_proc()
            try:
                await self.start()
            except Exception as restart_exc:
                logger.error("Worker auto-restart failed: %s", restart_exc)
            raise
