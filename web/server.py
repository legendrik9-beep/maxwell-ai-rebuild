"""FastAPI backend with SSE streaming, multi-step web search tool loop, and SQLite persistence."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import db
from .search import SSRFBlockedError, fetch_page, get_search_provider, web_search
from .tools import parse_tool_calls
from .worker import MxwWorker, WorkerError

logging.basicConfig(
    level=os.environ.get("MXW_LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("mxw.server")

def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
        return val if val >= 0 else default
    except ValueError:
        return default


MAX_TOOL_ROUNDS = _env_int("MXW_MAX_TOOL_ROUNDS", 3)
MAX_TOOL_CALLS_PER_ROUND = _env_int("MXW_MAX_TOOL_CALLS_PER_ROUND", 3)
MAX_FETCH_PAGES = _env_int("MXW_MAX_FETCH_PAGES", 2)
MIN_TOOL_ROUND_REMAINING_CTX = 384
THINK_EFFORT_BUDGETS: dict[str, int] = {
    "fast": 256,
    "standard": 512,
    "long": 1024,
    "very_long": 2048,
}
DEFAULT_THINK_EFFORT = "standard"
MIN_ANSWER_RESERVE = _env_int("MXW_MIN_ANSWER_RESERVE", 256)
FINAL_ANSWER_DIRECTIVE = (
    "Answer the user's request directly, concisely, and accurately in the same language "
    "as the user's message based on the sources above. Do not narrate your search process "
    "or mention tools, searches, or page fetches. Clearly correct any false premises."
)
EMPTY_FALLBACK_CONTENT = (
    "I could not generate a complete answer from the available information. "
    "Please rephrase your question more specifically or try again."
)
STATIC_DIR = Path(__file__).resolve().parent / "static"


def clamp_think_budget(
    requested_budget: int,
    *,
    ctx_pos: int,
    max_seq: int,
    max_tokens: int,
    min_answer_reserve: int = MIN_ANSWER_RESERVE,
) -> int:
    """Clamp think_budget safely against remaining context, preserving answer reserve."""
    if requested_budget <= 0:
        return 0
    remaining_ctx = max(0, int(max_seq) - int(ctx_pos) - 1)
    reserve = min(int(max_tokens), int(min_answer_reserve)) + 8
    max_safe = max(0, remaining_ctx - reserve)
    return min(int(requested_budget), max_safe)


def resolve_round_think(
    think: bool,
    think_effort: str,
    *,
    forced_synthesis: bool,
    ctx_pos: int,
    max_seq: int,
    max_tokens: int,
) -> tuple[bool, int]:
    """Return (round_think_enabled, clamped_think_budget) for the current turn."""
    if not think or forced_synthesis:
        return False, 0
    base_budget = THINK_EFFORT_BUDGETS.get(think_effort, THINK_EFFORT_BUDGETS[DEFAULT_THINK_EFFORT])
    clamped = clamp_think_budget(
        base_budget,
        ctx_pos=ctx_pos,
        max_seq=max_seq,
        max_tokens=max_tokens,
    )
    if clamped <= 0:
        return False, 0
    return True, clamped


def format_tool_context(blocks: list[str], *, final: bool) -> str:
    """Wrap search/page outputs as a neutral context block without mentioning tool limits."""
    clean_blocks = [b.strip() for b in blocks if b and b.strip()]
    if final:
        if clean_blocks:
            context = "\n\n---\n\n".join(clean_blocks)
            return f"Source context:\n{context}\n\n{FINAL_ANSWER_DIRECTIVE}"
        return f"Source context complete.\n\n{FINAL_ANSWER_DIRECTIVE}"
    context = "\n\n---\n\n".join(clean_blocks)
    return (
        f"Source context:\n{context}\n\n"
        f"If the sources are already sufficient: {FINAL_ANSWER_DIRECTIVE}"
    )


def _db_path() -> str:
    return os.environ.get("MXW_DB_PATH", db.DEFAULT_DB_PATH)


worker = MxwWorker()
_active_abort_event: asyncio.Event | None = None
PIPE_DRAIN_TIMEOUT_S = 12.0


class LeadingThinkCloseFilter:
    """Strips only a stray leading '</think>' (and optional '\\n\\n') at the very start of
    the content channel, even if split across chunks. Once the first real content char
    has been emitted, all subsequent text (including literal '<think>'/'</think>') passes
    through untouched 1:1.
    """

    _TAG = "</think>"

    def __init__(self) -> None:
        self._done = False
        self._buf = ""

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        if self._done:
            return chunk
        self._buf += chunk
        # Check if buffer still starts with (a prefix of) optional leading whitespace + "</think>"
        stripped = self._buf.lstrip(" \t\r\n")
        if not stripped:
            # Only whitespace so far; keep waiting only if short, else emit
            if len(self._buf) <= 8:
                return ""
            self._done = True
            out = self._buf
            self._buf = ""
            return out
        if stripped.startswith(self._TAG):
            rest = stripped[len(self._TAG):]
            # Strip up to two leading newlines after stray </think>
            if rest.startswith("\r\n\r\n"):
                rest = rest[4:]
            elif rest.startswith("\n\n"):
                rest = rest[2:]
            elif rest.startswith("\r\n"):
                rest = rest[2:]
            elif rest.startswith("\n"):
                rest = rest[1:]
            self._buf = ""
            self._done = True
            return rest
        if self._TAG.startswith(stripped):
            # Partial prefix of "</think>" (e.g. "</" or "</thi"); hold for next chunk
            return ""
        # First real content token! Pass everything through from now on.
        self._done = True
        out = self._buf
        self._buf = ""
        return out

    def flush(self) -> str:
        if self._done or not self._buf:
            return ""
        self._done = True
        out = self._buf
        self._buf = ""
        return out


async def _await_uninterruptible(coro: Any) -> None:
    """Await a cleanup coroutine without allowing CancelledError to leave pipes half-drained."""
    task = asyncio.ensure_future(coro)
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            continue
    if not task.cancelled():
        exc = task.exception()
        if exc is not None:
            logger.warning("Cleanup task failed: %s", exc)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    db.init_db(_db_path())
    await worker.start()
    try:
        yield
    finally:
        await worker.stop()


app = FastAPI(title="maxwell-llm Web Backend", version="2.1.0", lifespan=lifespan)


class CreateFolderRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=db.MAX_FOLDER_NAME_LEN)


class RenameFolderRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=db.MAX_FOLDER_NAME_LEN)


class CreateChatRequest(BaseModel):
    title: str = "New Chat"
    folder_id: str | None = None


class UpdateChatRequest(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=200)
    folder_id: str | None = None


class SendMessageRequest(BaseModel):
    content: str = Field(..., min_length=1)
    think: bool = True
    think_effort: Literal["fast", "standard", "long", "very_long"] = DEFAULT_THINK_EFFORT
    web_search: bool = True
    temp: float = Field(0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(1024, ge=1, le=4096)
    top_k: int = Field(40, ge=0, le=500)
    top_p: float = Field(0.95, gt=0.0, le=1.0)
    presence_penalty: float = Field(0.0, ge=-2.0, le=2.0)
    repetition_penalty: float = Field(1.0, gt=0.0, le=2.0)
    seed: int | None = None


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def _execute_tool(name: str, arguments: dict[str, Any], *, query_hint: str = "") -> dict[str, Any]:
    if name == "web_search":
        query = str(arguments.get("query", "")).strip()
        raw_max = arguments.get("max_results", 3)
        try:
            max_results = int(raw_max)
        except (TypeError, ValueError):
            max_results = 3
        res = await web_search(query=query, max_results=max_results)
        return {
            "name": name,
            "arguments": {"query": query, "max_results": max_results},
            "ok": True,
            "provider": res["provider"],
            "sources": res["sources"],
            "text": res["text"],
        }

    if name == "fetch_page":
        url = str(arguments.get("url", "")).strip()
        try:
            res = await fetch_page(url, query=query_hint)
            return {
                "name": name,
                "arguments": {"url": url},
                "ok": not bool(res.get("blocked", False)),
                "provider": "httpx",
                "sources": [res["source"]] if not res.get("blocked", False) else [],
                "text": res["text"],
            }
        except SSRFBlockedError as exc:
            return {
                "name": name,
                "arguments": {"url": url},
                "ok": False,
                "provider": "httpx",
                "sources": [],
                "text": f"Blocked URL ({exc}). Only public HTTP/HTTPS URLs are allowed.",
            }
        except Exception as exc:
            return {
                "name": name,
                "arguments": {"url": url},
                "ok": False,
                "provider": "httpx",
                "sources": [],
                "text": f"Failed to fetch page '{url}': {exc}",
            }

    return {
        "name": name,
        "arguments": arguments,
        "ok": False,
        "provider": "none",
        "sources": [],
        "text": f"Unknown tool '{name}'. Available tools: web_search, fetch_page.",
    }


@app.get("/api/status")
async def api_status() -> dict[str, Any]:
    return worker.status_dict(search_provider=get_search_provider())


@app.get("/api/folders")
async def api_list_folders() -> dict[str, Any]:
    return {"folders": db.list_folders(_db_path())}


@app.post("/api/folders", status_code=201)
async def api_create_folder(body: CreateFolderRequest) -> dict[str, Any]:
    try:
        return db.create_folder(body.name, db_path=_db_path())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.patch("/api/folders/{folder_id}")
async def api_rename_folder(folder_id: str, body: RenameFolderRequest) -> dict[str, Any]:
    try:
        updated = db.rename_folder(folder_id, body.name, db_path=_db_path())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if updated is None:
        raise HTTPException(status_code=404, detail="Folder not found")
    return updated


@app.delete("/api/folders/{folder_id}")
async def api_delete_folder(folder_id: str) -> dict[str, Any]:
    deleted = db.delete_folder(folder_id, db_path=_db_path())
    if not deleted:
        raise HTTPException(status_code=404, detail="Folder not found")
    return {"deleted": True, "id": folder_id}


@app.get("/api/chats")
async def api_list_chats() -> dict[str, Any]:
    return {"chats": db.list_chats(_db_path())}


@app.post("/api/chats", status_code=201)
async def api_create_chat(body: CreateChatRequest | None = None) -> dict[str, Any]:
    title = body.title if body is not None else "New Chat"
    folder_id = body.folder_id if body is not None else None
    try:
        return db.create_chat(title=title, folder_id=folder_id, db_path=_db_path())
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Folder not found") from exc


@app.get("/api/chats/{chat_id}")
async def api_get_chat(chat_id: str) -> dict[str, Any]:
    chat = db.get_chat(chat_id, db_path=_db_path())
    if chat is None:
        raise HTTPException(status_code=404, detail="Chat not found")
    return chat


@app.patch("/api/chats/{chat_id}")
async def api_update_chat(chat_id: str, body: UpdateChatRequest) -> dict[str, Any]:
    fields = body.model_fields_set
    if "title" not in fields and "folder_id" not in fields:
        raise HTTPException(status_code=400, detail="Provide at least one of 'title' or 'folder_id'")
    kwargs: dict[str, Any] = {}
    if "title" in fields:
        kwargs["title"] = body.title
    if "folder_id" in fields:
        kwargs["folder_id"] = body.folder_id
    try:
        updated = db.update_chat(chat_id, db_path=_db_path(), **kwargs)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Folder not found") from exc
    if updated is None:
        raise HTTPException(status_code=404, detail="Chat not found")
    return updated


@app.delete("/api/chats/{chat_id}")
async def api_delete_chat(chat_id: str) -> dict[str, Any]:
    if worker.busy and worker.active_chat_id == chat_id:
        raise HTTPException(
            status_code=409,
            detail="Cannot delete chat while it is actively generating on the GPU",
        )
    deleted = db.delete_chat(chat_id, db_path=_db_path())
    if not deleted:
        raise HTTPException(status_code=404, detail="Chat not found")
    worker.invalidate_chat(chat_id)
    return {"deleted": True, "id": chat_id}


@app.post("/api/abort")
async def api_abort() -> dict[str, Any]:
    event_set = False
    if _active_abort_event is not None:
        _active_abort_event.set()
        event_set = True
    sig_sent = worker.abort()
    return {"aborted": bool(sig_sent or event_set), "busy": worker.busy}


@app.post("/api/chats/{chat_id}/messages")
async def api_send_message(chat_id: str, req: SendMessageRequest) -> StreamingResponse:
    db_file = _db_path()
    chat = db.get_chat(chat_id, db_path=db_file)
    if chat is None:
        raise HTTPException(status_code=404, detail="Chat not found")

    user_content = req.content.strip()
    if not user_content:
        raise HTTPException(status_code=400, detail="Message content must not be empty")

    acquired = await worker.acquire_or_busy()
    if not acquired:
        raise HTTPException(
            status_code=409,
            detail="Worker is currently busy generating a response on the GPU",
        )

    history = db.get_history_for_model(chat_id, db_path=db_file)
    abort_event = asyncio.Event()
    global _active_abort_event
    _active_abort_event = abort_event

    async def event_stream() -> AsyncIterator[str]:
        global _active_abort_event
        thinking_parts: list[str] = []
        content_parts: list[str] = []
        tool_events: list[dict[str, Any]] = []
        sources: list[dict[str, str]] = []
        seen_urls: set[str] = set()
        rounds_stats: list[dict[str, Any]] = []

        finish_reason = "stop"
        did_reset = False
        reset_cached_tok = 0
        last_ctx = worker.ctx_pos
        last_max_seq = worker.max_seq
        stream_disconnected = False

        try:
            yield _sse(
                "status",
                {
                    "phase": "preparing",
                    "ctx": last_ctx,
                    "max_seq": last_max_seq,
                },
            )

            reset_info = await worker.ensure_chat_state(
                chat_id=chat_id,
                web_search=req.web_search,
                history=history,
            )
            did_reset = bool(reset_info["did_reset"])
            reset_cached_tok = int(reset_info.get("cached_tok", 0))
            last_ctx = int(reset_info["ctx"])
            last_max_seq = worker.max_seq

            yield _sse(
                "status",
                {
                    "phase": "generating",
                    "did_reset": did_reset,
                    "ctx": last_ctx,
                    "max_seq": last_max_seq,
                    "reset_cached_tok": reset_cached_tok,
                    "reset_prefill_tok": reset_info.get("prefill_tok", 0),
                    "reset_prefill_tps": reset_info.get("prefill_tps", 0.0),
                },
            )

            next_cmd = "user"
            next_payload = user_content
            tool_round = 0
            successful_fetches = 0
            forced_synthesis = False
            last_search_query = ""

            while True:
                if abort_event.is_set():
                    finish_reason = "aborted"
                    break

                round_think, round_think_budget = resolve_round_think(
                    req.think,
                    req.think_effort,
                    forced_synthesis=forced_synthesis,
                    ctx_pos=last_ctx,
                    max_seq=last_max_seq,
                    max_tokens=req.max_tokens,
                )
                avail_for_gen = last_max_seq - last_ctx - round_think_budget - 32
                if avail_for_gen < 16:
                    finish_reason = "length"
                    break
                round_max_tokens = min(req.max_tokens, avail_for_gen)
                round_done: dict[str, Any] | None = None
                round_has_think = False
                content_filter = LeadingThinkCloseFilter()
                async for ev in worker.stream_turn(
                    next_cmd,
                    next_payload,
                    think=round_think,
                    max_tokens=round_max_tokens,
                    think_budget=round_think_budget,
                    temp=req.temp,
                    top_k=req.top_k,
                    top_p=req.top_p,
                    presence_penalty=req.presence_penalty,
                    repetition_penalty=req.repetition_penalty,
                    seed=req.seed,
                ):
                    ev_type = ev.get("type")
                    if ev_type == "token":
                        ch = ev.get("channel", "content")
                        txt = ev.get("text", "")
                        if not txt:
                            continue
                        if ch == "think":
                            if not round_think:
                                continue
                            if not round_has_think:
                                round_has_think = True
                                if thinking_parts:
                                    tail = "".join(thinking_parts[-2:])
                                    if not tail.endswith("\n\n") and not txt.startswith("\n\n"):
                                        sep = "\n" if (tail.endswith("\n") or txt.startswith("\n")) else "\n\n"
                                        thinking_parts.append(sep)
                                        yield _sse("think", {"text": sep})
                            thinking_parts.append(txt)
                            yield _sse("think", {"text": txt})
                        elif ch == "content":
                            filtered = content_filter.feed(txt)
                            if not filtered:
                                continue
                            content_parts.append(filtered)
                            yield _sse("content", {"text": filtered})
                        # "tool" channel tokens are collected in done.tool_call_raw and emitted cleanly
                    elif ev_type == "done":
                        tail_txt = content_filter.flush()
                        if tail_txt:
                            content_parts.append(tail_txt)
                            yield _sse("content", {"text": tail_txt})
                        round_done = ev
                        break
                    elif ev_type == "error":
                        yield _sse("error", {"message": str(ev.get("message", "worker error"))})
                        return

                if round_done is None:
                    yield _sse("error", {"message": "Worker terminated without done event"})
                    return

                finish_reason = str(round_done.get("finish_reason", "stop"))
                last_ctx = int(round_done.get("ctx", last_ctx))
                last_max_seq = int(round_done.get("max_seq", last_max_seq))
                rounds_stats.append(
                    {
                        "round": tool_round,
                        "cmd": next_cmd,
                        "finish_reason": finish_reason,
                        "prefill_tok": int(round_done.get("prefill_tok", 0)),
                        "prefill_tps": float(round_done.get("prefill_tps", 0.0)),
                        "decode_tok": int(round_done.get("decode_tok", 0)),
                        "decode_tps": float(round_done.get("decode_tps", 0.0)),
                        "think_tok": int(round_done.get("think_tok", 0)),
                        "think_forced": bool(round_done.get("think_forced", False)),
                        "think_budget": round_think_budget,
                        "ctx": last_ctx,
                    }
                )

                if abort_event.is_set():
                    finish_reason = "aborted"
                    if round_done.get("finish_reason") == "tool_call":
                        worker.invalidate_chat(chat_id)
                    break

                if finish_reason == "tool_call" and req.web_search:
                    remaining_ctx_now = last_max_seq - last_ctx
                    if remaining_ctx_now < 96:
                        finish_reason = "length"
                        break
                    if remaining_ctx_now < MIN_TOOL_ROUND_REMAINING_CTX and not forced_synthesis:
                        forced_synthesis = True
                        yield _sse(
                            "status",
                            {
                                "phase": "tool_response",
                                "round": tool_round,
                                "synthesis": True,
                                "ctx": last_ctx,
                                "max_seq": last_max_seq,
                            },
                        )
                        next_cmd = "tool_response"
                        next_payload = format_tool_context([], final=True)
                        continue

                    if not forced_synthesis and tool_round < MAX_TOOL_ROUNDS:
                        raw_calls = str(round_done.get("tool_call_raw", ""))
                        parsed_calls = parse_tool_calls(raw_calls)[:MAX_TOOL_CALLS_PER_ROUND]
                        if not parsed_calls:
                            break

                        tool_round += 1
                        response_blocks: list[str] = []
                        hit_fetch_limit = False
                        aborted_during_tool = False

                        for call in parsed_calls:
                            if abort_event.is_set():
                                aborted_during_tool = True
                                break

                            call_name = call["name"]
                            call_args = call["arguments"]

                            if call_name == "fetch_page" and successful_fetches >= MAX_FETCH_PAGES:
                                hit_fetch_limit = True
                                continue

                            yield _sse(
                                "tool_call",
                                {
                                    "round": tool_round,
                                    "name": call_name,
                                    "arguments": call_args,
                                },
                            )

                            tool_task = asyncio.create_task(
                                _execute_tool(
                                    call_name,
                                    call_args,
                                    query_hint=last_search_query or user_content,
                                )
                            )
                            abort_task = asyncio.create_task(abort_event.wait())
                            try:
                                await asyncio.wait(
                                    {tool_task, abort_task},
                                    return_when=asyncio.FIRST_COMPLETED,
                                )
                            except BaseException:
                                tool_task.cancel()
                                abort_task.cancel()
                                await asyncio.gather(tool_task, abort_task, return_exceptions=True)
                                raise

                            if abort_event.is_set():
                                tool_task.cancel()
                                await asyncio.gather(tool_task, abort_task, return_exceptions=True)
                                aborted_during_tool = True
                                break

                            abort_task.cancel()
                            await asyncio.gather(abort_task, return_exceptions=True)
                            result = tool_task.result()

                            if call_name == "web_search" and result["ok"]:
                                q = str(result["arguments"].get("query", "")).strip()
                                if q:
                                    last_search_query = q
                            if call_name == "fetch_page" and result["ok"]:
                                successful_fetches += 1
                            for src in result["sources"]:
                                u = src.get("url", "")
                                if u and u not in seen_urls:
                                    seen_urls.add(u)
                                    sources.append(src)

                            tool_event = {
                                "round": tool_round,
                                "name": call_name,
                                "arguments": result["arguments"],
                                "ok": result["ok"],
                                "provider": result["provider"],
                                "sources": result["sources"],
                                "preview": result["text"][:300],
                            }
                            tool_events.append(tool_event)

                            yield _sse(
                                "tool_result",
                                {
                                    "round": tool_round,
                                    "name": call_name,
                                    "ok": result["ok"],
                                    "provider": result["provider"],
                                    "sources": result["sources"],
                                    "chars": len(result["text"]),
                                },
                            )
                            response_blocks.append(result["text"])

                        if aborted_during_tool or abort_event.is_set():
                            finish_reason = "aborted"
                            worker.invalidate_chat(chat_id)
                            break

                        is_final_research = (tool_round >= MAX_TOOL_ROUNDS) or hit_fetch_limit
                        if hit_fetch_limit and not response_blocks:
                            forced_synthesis = True

                        yield _sse(
                            "status",
                            {
                                "phase": "tool_response",
                                "round": tool_round,
                                "synthesis": is_final_research,
                                "ctx": last_ctx,
                                "max_seq": last_max_seq,
                            },
                        )
                        next_cmd = "tool_response"
                        next_payload = format_tool_context(response_blocks, final=is_final_research)
                        continue

                    if not forced_synthesis:
                        if abort_event.is_set():
                            finish_reason = "aborted"
                            worker.invalidate_chat(chat_id)
                            break
                        forced_synthesis = True
                        yield _sse(
                            "status",
                            {
                                "phase": "tool_response",
                                "round": tool_round,
                                "synthesis": True,
                                "ctx": last_ctx,
                                "max_seq": last_max_seq,
                            },
                        )
                        next_cmd = "tool_response"
                        next_payload = format_tool_context([], final=True)
                        continue

                    # Model still emitted a tool_call during the forced synthesis round.
                    finish_reason = "tool_limit"
                    break

                break

            final_thinking = "".join(thinking_parts).strip()
            final_content = "".join(content_parts).strip()
            if finish_reason == "aborted" and not final_content:
                final_content = "[Aborted]"
            elif not final_content:
                final_content = EMPTY_FALLBACK_CONTENT
                yield _sse("content", {"text": final_content})

            total_prefill_tok = sum(r["prefill_tok"] for r in rounds_stats)
            total_decode_tok = sum(r["decode_tok"] for r in rounds_stats)
            last_round = rounds_stats[-1] if rounds_stats else {}
            stats = {
                "finish_reason": finish_reason,
                "did_reset": did_reset,
                "cached_tok": reset_cached_tok,
                "ctx": last_ctx,
                "max_seq": last_max_seq,
                "prefill_tok": total_prefill_tok,
                "prefill_tps": last_round.get("prefill_tps", 0.0),
                "decode_tok": total_decode_tok,
                "decode_tps": last_round.get("decode_tps", 0.0),
                "tool_rounds": tool_round,
                "rounds": rounds_stats,
            }

            saved = db.save_exchange(
                chat_id=chat_id,
                user_content=user_content,
                assistant_content=final_content,
                thinking=final_thinking,
                tool_events=tool_events,
                sources=sources,
                stats=stats,
                db_path=db_file,
            )

            yield _sse(
                "done",
                {
                    "finish_reason": finish_reason,
                    "chat_id": chat_id,
                    "title": saved["title"],
                    "user_message_id": saved["user_message_id"],
                    "assistant_message_id": saved["assistant_message_id"],
                    "did_reset": did_reset,
                    "ctx": last_ctx,
                    "max_seq": last_max_seq,
                    "stats": stats,
                    "sources": sources,
                    "tool_events": tool_events,
                },
            )
        except (asyncio.CancelledError, GeneratorExit):
            stream_disconnected = True
            logger.info("SSE client disconnected during stream (chat=%s); draining worker", chat_id)
            raise
        except WorkerError as exc:
            logger.error("Worker error during stream: %s", exc)
            yield _sse("error", {"message": str(exc)})
        except Exception as exc:
            logger.exception("Unexpected error during SSE stream")
            yield _sse("error", {"message": str(exc)})
        finally:
            if _active_abort_event is abort_event:
                _active_abort_event = None
            try:
                await _await_uninterruptible(worker.abort_and_drain(timeout=PIPE_DRAIN_TIMEOUT_S))
                if stream_disconnected:
                    worker.invalidate_chat(chat_id)
            finally:
                worker.release()

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
