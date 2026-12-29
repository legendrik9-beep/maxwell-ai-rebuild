"""XML tool-calling protocol helpers for Qwen3.5 (and compatible ChatML models)."""

from __future__ import annotations

import json
import re
from datetime import date
from typing import Any

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "web_search",
        "description": "Search the web for current information, facts, dates, or technical details.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Concise search query.",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Number of results to return (1-5, default 3).",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "fetch_page",
        "description": "Fetch and extract readable text from a public HTTP/HTTPS web page URL.",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Public http:// or https:// URL to fetch.",
                },
            },
            "required": ["url"],
        },
    },
]


def render_tools_block(schemas: list[dict[str, Any]] | None = None) -> str:
    """Render single-line JSON tool definitions inside <tools>...</tools> per chat_template.jinja."""
    items = TOOL_SCHEMAS if schemas is None else schemas
    lines = [json.dumps(fn, ensure_ascii=False) for fn in items]
    return "<tools>\n" + "\n".join(lines) + "\n</tools>"


def build_system_prompt(web_search: bool = False, today: date | None = None) -> str:
    """Build the system prompt with current date and optional XML <tools> block."""
    current_date = (today or date.today()).isoformat()
    base = (
        f"You are a helpful, accurate, and concise assistant.\n"
        f"Current date: {current_date} (treat this date as authoritative; "
        f"do not fall back to older years from training data or web texts)."
    )
    if not web_search:
        return base

    guidance = (
        "\nYou have access to web search tools. Use `web_search` for current events, "
        "weather, release dates, or facts needing verification (match the query language "
        "to the topic or location when helpful). "
        "Search neutrally and openly: never copy unverified claims, years, or version numbers "
        "from the user's question as facts into the search query; instead search for the topic "
        "plus status, year, or current version. "
        "If the search snippets already answer the question sufficiently, do NOT call `fetch_page`. "
        "Never make more than 1-2 `fetch_page` calls per user request, and do not retry blocked or JS-only pages. "
        "Answer concisely based on the tool results."
    )
    format_hint = (
        "\n\nIf you choose to call a function, ONLY reply in the following format with NO suffix:\n\n"
        "<tool_call>\n"
        "<function=example_function_name>\n"
        "<parameter=example_parameter_1>\n"
        "value_1\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    return f"{base}{guidance}\n\n{render_tools_block()}{format_hint}"


_TOOL_CALL_BLOCK_RE = re.compile(
    r"<tool_call>\s*(.*?)\s*</tool_call>",
    re.DOTALL | re.IGNORECASE,
)

_TRAILING_UNCLOSED_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*(.*?</function>)\s*$",
    re.DOTALL | re.IGNORECASE,
)

_FUNCTION_RE = re.compile(
    r"<function\s*=\s*([^\s>]+)\s*>(.*?)</function>",
    re.DOTALL | re.IGNORECASE,
)

_FUNCTION_FALLBACK_RE = re.compile(
    r"<function\s*=\s*([^\s>]+)\s*>(.*?)(?:</function>|$)",
    re.DOTALL | re.IGNORECASE,
)

_PARAM_RE = re.compile(
    r"<parameter\s*=\s*([^\s>]+)\s*>(.*?)</parameter>",
    re.DOTALL | re.IGNORECASE,
)


def _strip_single_boundary_newlines(value: str) -> str:
    if value.startswith("\r\n"):
        value = value[2:]
    elif value.startswith("\n"):
        value = value[1:]
    if value.endswith("\r\n"):
        value = value[:-2]
    elif value.endswith("\n"):
        value = value[:-1]
    return value


def _extract_functions(block_inner: str, raw_block: str, *, require_closed: bool = False) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    matches = list(_FUNCTION_RE.finditer(block_inner))
    if not matches and not require_closed:
        m = _FUNCTION_FALLBACK_RE.search(block_inner)
        if m:
            matches = [m]
    for func_match in matches:
        func_name = func_match.group(1).strip().strip("\"'")
        if not func_name:
            continue
        func_body = func_match.group(2)
        args: dict[str, Any] = {}
        for param_match in _PARAM_RE.finditer(func_body):
            key = param_match.group(1).strip().strip("\"'")
            if not key:
                continue
            val = _strip_single_boundary_newlines(param_match.group(2))
            args[key] = val
        calls.append(
            {
                "name": func_name,
                "arguments": args,
                "raw": raw_block,
            }
        )
    return calls


def parse_tool_calls(raw: str) -> list[dict[str, Any]]:
    """Parse one or more <tool_call><function=...><parameter=...> blocks.

    Supports multiple <function=...> entries inside a single <tool_call>, strips
    optional quotes around function/parameter names, and rescues a trailing
    truncated <tool_call> without </tool_call> if </function> was closed.
    """
    if not raw:
        return []

    calls: list[dict[str, Any]] = []
    last_end = 0
    for block_match in _TOOL_CALL_BLOCK_RE.finditer(raw):
        calls.extend(_extract_functions(block_match.group(1), block_match.group(0), require_closed=False))
        last_end = block_match.end()

    # Rescue a trailing truncated <tool_call> (cut off by max_tokens) if </function> is closed.
    tail = raw[last_end:]
    if "<tool_call>" in tail.lower():
        m_tail = _TRAILING_UNCLOSED_TOOL_CALL_RE.search(tail)
        if m_tail:
            calls.extend(_extract_functions(m_tail.group(1), m_tail.group(0), require_closed=True))

    return calls
