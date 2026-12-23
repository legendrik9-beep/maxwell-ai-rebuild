"""Local web search and page extraction tools tuned for Quadro K620 prefill budgets."""

from __future__ import annotations

import asyncio
import ipaddress
import os
import re
import socket
import sys
from typing import Any
from urllib.parse import parse_qs, unquote, urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

MAX_SEARCH_CHARS = 1600
MAX_FETCH_CHARS = 2200
MAX_FETCH_BYTES = 512 * 1024
HTTP_TIMEOUT_S = 8.0
MAX_REDIRECTS = 3

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) "
    "Gecko/20100101 Firefox/128.0"
)
ACCEPT_LANGUAGE = "de-DE,de;q=0.9,en;q=0.8"

UNUSABLE_PAGE_MSG = (
    "Could not extract useful content (likely JavaScript-rendered or blocked). "
    "Try a different source or search for a more specific query."
)

_STRONG_BLOCK_PATTERNS = (
    "enable javascript",
    "please enable javascript",
    "javascript is required",
    "javascript is disabled",
    "turn on javascript",
    "bitte aktivieren sie javascript",
    "access denied",
    "403 forbidden",
    "too many requests",
    "verify you are human",
    "checking your browser",
    "just a moment",
    "attention required",
    "pardon our interruption",
)

_COOKIE_WALL_PATTERNS = (
    "accept cookies",
    "accept all cookies",
    "alle cookies akzeptieren",
    "alle akzeptieren",
    "cookie settings",
    "cookie-einstellungen",
    "manage cookies",
    "privacy preferences",
    "datenschutzeinstellungen",
    "zustimmen und weiter",
    "akzeptieren und weiter",
    "wir verwenden cookies",
    "we use cookies",
)


class SSRFBlockedError(ValueError):
    """Raised when a URL fails SSRF validation."""


def get_search_provider() -> str:
    """Return configured search provider: 'searxng' or 'ddgs'."""
    env_provider = os.environ.get("MXW_SEARCH_PROVIDER", "").strip().lower()
    searxng_url = os.environ.get("MXW_SEARXNG_URL", "").strip()
    if env_provider == "searxng" and searxng_url:
        return "searxng"
    if not env_provider and searxng_url:
        return "searxng"
    return "ddgs"


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 1)].rstrip() + "…"


def _strip_short_axis_runs(lines: list[str], max_len: int = 5, min_run: int = 4) -> list[str]:
    """Drop contiguous runs of >= min_run ultra-short lines (e.g. chart axes like -10°, -5°, 0°, 5°)."""
    out: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        if len(lines[i]) <= max_len:
            j = i + 1
            while j < n and len(lines[j]) <= max_len:
                j += 1
            if (j - i) >= min_run:
                i = j
                continue
            out.extend(lines[i:j])
            i = j
        else:
            out.append(lines[i])
            i += 1
    return out


def _clean_whitespace(text: str) -> str:
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    non_empty = [ln for ln in lines if ln]
    cleaned = _strip_short_axis_runs(non_empty)
    return "\n".join(cleaned)


def _is_forbidden_ip(ip_str: str) -> bool:
    ip = ipaddress.ip_address(ip_str)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return bool(
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def _validate_url_sync(url: str) -> str:
    parsed = urlparse((url or "").strip())
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise SSRFBlockedError(f"Disallowed URL scheme: {scheme or '(empty)'}")

    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        raise SSRFBlockedError("Missing hostname in URL")

    if hostname in ("localhost", "localhost.localdomain") or hostname.endswith((".localhost", ".local")):
        raise SSRFBlockedError(f"Disallowed local hostname: {hostname}")

    # Direct IP literal check first.
    try:
        ipaddress.ip_address(hostname)
    except ValueError:
        pass
    else:
        if _is_forbidden_ip(hostname):
            raise SSRFBlockedError(f"Disallowed private/loopback IP: {hostname}")
        return parsed.geturl()

    # Resolve DNS and verify all returned addresses are public.
    try:
        infos = socket.getaddrinfo(hostname, parsed.port or (443 if scheme == "https" else 80), type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError(f"DNS resolution failed for {hostname}: {exc}") from exc

    if not infos:
        raise ValueError(f"No DNS records found for {hostname}")

    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        ip_str = sockaddr[0]
        if _is_forbidden_ip(ip_str):
            raise SSRFBlockedError(f"Host {hostname} resolved to disallowed IP: {ip_str}")

    return parsed.geturl()


async def validate_public_url(url: str) -> str:
    """Validate that a URL is public HTTP(S) and does not point to private/loopback networks."""
    return await asyncio.to_thread(_validate_url_sync, url)


def _format_search_results(query: str, sources: list[dict[str, str]]) -> str:
    if not sources:
        return f"No web results found for: {query}"

    parts = [f"Search results for: {query}"]
    for idx, src in enumerate(sources, start=1):
        title = re.sub(r"\s+", " ", (src.get("title") or "").strip())
        url = (src.get("url") or "").strip()
        snippet = re.sub(r"\s+", " ", (src.get("snippet") or "").strip())
        block = f"[{idx}] {title}\nURL: {url}"
        if snippet:
            block += f"\n{snippet}"
        parts.append(block)
    return _truncate("\n\n".join(parts), MAX_SEARCH_CHARS)


async def _search_searxng(query: str, max_results: int) -> list[dict[str, str]]:
    base_url = os.environ.get("MXW_SEARXNG_URL", "").strip().rstrip("/")
    if not base_url:
        raise RuntimeError("MXW_SEARXNG_URL is not configured")

    async with httpx.AsyncClient(
        timeout=HTTP_TIMEOUT_S,
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        follow_redirects=True,
    ) as client:
        resp = await client.get(f"{base_url}/search", params={"q": query, "format": "json"})
        resp.raise_for_status()
        data = resp.json()

    out: list[dict[str, str]] = []
    for item in data.get("results", []):
        url = (item.get("url") or "").strip()
        title = (item.get("title") or url).strip()
        snippet = (item.get("content") or item.get("snippet") or "").strip()
        if not url:
            continue
        out.append({"title": title, "url": url, "snippet": snippet})
        if len(out) >= max_results:
            break
    return out


def _search_ddgs_sync(query: str, max_results: int) -> list[dict[str, str]]:
    from ddgs import DDGS

    out: list[dict[str, str]] = []
    with DDGS() as ddgs:
        results = ddgs.text(query, max_results=max_results)
        for item in results or []:
            url = (item.get("href") or item.get("url") or "").strip()
            if not url.startswith(("http://", "https://")):
                continue
            title = (item.get("title") or url).strip()
            snippet = (item.get("body") or item.get("snippet") or "").strip()
            out.append({"title": title, "url": url, "snippet": snippet})
            if len(out) >= max_results:
                break
    return out


def _unwrap_ddg_redirect(href: str) -> str:
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)
    if "duckduckgo.com" in (parsed.netloc or "") and parsed.path.startswith("/l/"):
        qs = parse_qs(parsed.query)
        if "uddg" in qs and qs["uddg"]:
            return unquote(qs["uddg"][0])
    return href


async def _search_ddg_html(query: str, max_results: int) -> list[dict[str, str]]:
    async with httpx.AsyncClient(
        timeout=HTTP_TIMEOUT_S,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": ACCEPT_LANGUAGE,
        },
        follow_redirects=True,
    ) as client:
        resp = await client.post("https://html.duckduckgo.com/html/", data={"q": query})
        resp.raise_for_status()
        html = resp.text

    soup = BeautifulSoup(html, "html.parser")
    out: list[dict[str, str]] = []
    for res in soup.select(".result"):
        a = res.select_one("a.result__a")
        if not a:
            continue
        url = _unwrap_ddg_redirect(a.get("href", "").strip())
        if not url or not url.startswith(("http://", "https://")):
            continue
        title = a.get_text(" ", strip=True) or url
        snip_el = res.select_one(".result__snippet")
        snippet = snip_el.get_text(" ", strip=True) if snip_el else ""
        out.append({"title": title, "url": url, "snippet": snippet})
        if len(out) >= max_results:
            break
    return out


async def _search_ddg_lite(query: str, max_results: int) -> list[dict[str, str]]:
    async with httpx.AsyncClient(
        timeout=HTTP_TIMEOUT_S,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": ACCEPT_LANGUAGE,
        },
        follow_redirects=True,
    ) as client:
        resp = await client.post("https://lite.duckduckgo.com/lite/", data={"q": query})
        resp.raise_for_status()
        html = resp.text

    soup = BeautifulSoup(html, "html.parser")
    out: list[dict[str, str]] = []
    links = soup.select("a.result-link")
    snippets = soup.select("td.result-snippet")
    for idx, a in enumerate(links):
        url = _unwrap_ddg_redirect(a.get("href", "").strip())
        if not url or not url.startswith(("http://", "https://")):
            continue
        title = a.get_text(" ", strip=True) or url
        snippet = snippets[idx].get_text(" ", strip=True) if idx < len(snippets) else ""
        out.append({"title": title, "url": url, "snippet": snippet})
        if len(out) >= max_results:
            break
    return out


async def web_search(query: str, max_results: int = 3) -> dict[str, Any]:
    """Run web search and return structured sources plus a K620-friendly text block (<= 1600 chars)."""
    clean_query = (query or "").strip()
    if not clean_query:
        return {
            "query": "",
            "provider": get_search_provider(),
            "sources": [],
            "text": "Error: empty search query.",
        }

    try:
        limit = max(1, min(int(max_results), 5))
    except (TypeError, ValueError):
        limit = 3

    provider = get_search_provider()
    sources: list[dict[str, str]] = []
    used_provider = provider
    errors: list[str] = []

    if provider == "searxng":
        try:
            sources = await _search_searxng(clean_query, limit)
        except Exception as exc:
            err_str = f"{type(exc).__name__}: {exc}"
            errors.append(f"searxng: {err_str}")
            print(f"[web_search] searxng error for {clean_query!r}: {err_str}", file=sys.stderr, flush=True)
    else:
        try:
            sources = await asyncio.to_thread(_search_ddgs_sync, clean_query, limit)
            if not sources:
                print(
                    f"[web_search] ddgs returned 0 results for {clean_query!r}; falling back to ddg-html",
                    file=sys.stderr,
                    flush=True,
                )
        except Exception as exc:
            err_str = f"{type(exc).__name__}: {exc}"
            errors.append(f"ddgs: {err_str}")
            print(
                f"[web_search] ddgs error for {clean_query!r}: {err_str}; falling back to ddg-html",
                file=sys.stderr,
                flush=True,
            )

        if not sources:
            try:
                sources = await _search_ddg_html(clean_query, limit)
                if sources:
                    used_provider = "ddg-html"
                else:
                    print(
                        f"[web_search] ddg-html returned 0 results for {clean_query!r}; falling back to ddg-lite",
                        file=sys.stderr,
                        flush=True,
                    )
            except Exception as exc:
                err_str = f"{type(exc).__name__}: {exc}"
                errors.append(f"ddg-html: {err_str}")
                print(
                    f"[web_search] ddg-html error for {clean_query!r}: {err_str}; falling back to ddg-lite",
                    file=sys.stderr,
                    flush=True,
                )

        if not sources:
            try:
                sources = await _search_ddg_lite(clean_query, limit)
                if sources:
                    used_provider = "ddg-lite"
            except Exception as exc:
                err_str = f"{type(exc).__name__}: {exc}"
                errors.append(f"ddg-lite: {err_str}")
                print(
                    f"[web_search] ddg-lite error for {clean_query!r}: {err_str}",
                    file=sys.stderr,
                    flush=True,
                )

    text = _format_search_results(clean_query, sources)
    if not sources and errors:
        text = _truncate(f"Search failed for '{clean_query}': {'; '.join(errors)}", MAX_SEARCH_CHARS)

    return {
        "query": clean_query,
        "provider": used_provider,
        "sources": sources,
        "text": text,
    }


def _extract_readable_text(html: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    title = ""
    if soup.title and soup.title.string:
        title = re.sub(r"\s+", " ", soup.title.string).strip()

    for tag in soup(
        [
            "script",
            "style",
            "nav",
            "footer",
            "header",
            "noscript",
            "svg",
            "iframe",
            "aside",
            "select",
            "option",
            "optgroup",
            "datalist",
            "form",
            "button",
            "input",
            "label",
            "menu",
            "dialog",
        ]
    ):
        tag.decompose()

    root = soup.find("main") or soup.find("article") or soup.body or soup
    raw_text = root.get_text("\n", strip=True)
    cleaned = _clean_whitespace(raw_text)
    if len(cleaned) < 200 and root is not soup.body and soup.body is not None:
        cleaned = _clean_whitespace(soup.body.get_text("\n", strip=True))
    return title, cleaned


def _is_unusable_extracted_text(extracted: str) -> bool:
    """Detect very short, JS-only, blocked, or cookie-wall pages."""
    text = (extracted or "").strip()
    if len(text) < 150:
        return True

    lower = text.lower()
    head = lower[:800]
    if any(pat in head for pat in _STRONG_BLOCK_PATTERNS):
        return True
    if len(text) < 1800 and any(pat in lower for pat in _STRONG_BLOCK_PATTERNS):
        return True

    cookie_hits = sum(1 for pat in _COOKIE_WALL_PATTERNS if pat in lower)
    if cookie_hits >= 1 and len(text) < 900:
        return True
    if cookie_hits >= 2 and len(text) < 2200:
        return True

    return False


def _blocked_page_result(url: str, title: str = "") -> dict[str, Any]:
    return {
        "url": url,
        "title": title or url,
        "blocked": True,
        "text": UNUSABLE_PAGE_MSG,
        "source": {
            "title": title or url,
            "url": url,
            "snippet": UNUSABLE_PAGE_MSG,
        },
    }


async def fetch_page(url: str) -> dict[str, Any]:
    """Fetch a public web page safely (SSRF-checked, <= 512 KiB download, <= 2200 chars text)."""
    current_url = await validate_public_url(url)
    final_url = current_url
    content_bytes = bytearray()
    content_type = ""

    async with httpx.AsyncClient(
        timeout=HTTP_TIMEOUT_S,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5",
            "Accept-Language": ACCEPT_LANGUAGE,
        },
        follow_redirects=False,
    ) as client:
        for _ in range(MAX_REDIRECTS + 1):
            async with client.stream("GET", current_url) as resp:
                if resp.status_code in (301, 302, 303, 307, 308):
                    loc = resp.headers.get("location")
                    if not loc:
                        resp.raise_for_status()
                    next_url = urljoin(current_url, loc)
                    current_url = await validate_public_url(next_url)
                    final_url = current_url
                    continue

                if resp.status_code in (403, 429):
                    return _blocked_page_result(final_url)

                resp.raise_for_status()
                content_type = (resp.headers.get("content-type") or "").lower()
                async for chunk in resp.aiter_bytes(chunk_size=16384):
                    remaining = MAX_FETCH_BYTES - len(content_bytes)
                    if remaining <= 0:
                        break
                    content_bytes.extend(chunk[:remaining])
                break
        else:
            raise ValueError("Too many redirects")

    raw_str = content_bytes.decode("utf-8", errors="replace")
    if "text/plain" in content_type or "application/json" in content_type:
        title = final_url
        extracted = _clean_whitespace(raw_str)
    else:
        title, extracted = _extract_readable_text(raw_str)
        if _is_unusable_extracted_text(extracted):
            return _blocked_page_result(final_url, title=title)

    header = f"Page: {title}\nURL: {final_url}\n\n" if title else f"URL: {final_url}\n\n"
    capped_body = _truncate(extracted, max(200, MAX_FETCH_CHARS - len(header)))
    full_text = _truncate(header + capped_body, MAX_FETCH_CHARS)

    return {
        "url": final_url,
        "title": title or final_url,
        "blocked": False,
        "text": full_text,
        "source": {
            "title": title or final_url,
            "url": final_url,
            "snippet": _truncate(extracted.replace("\n", " "), 220),
        },
    }
