"""Local web search and page extraction tools tuned for Quadro K620 prefill budgets."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import ipaddress
import os
import re
import socket
import sys
from typing import Any
from urllib.parse import parse_qs, unquote, urljoin, urlparse, urlunparse

import httpx
from bs4 import BeautifulSoup, NavigableString

def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        val = int(raw)
        return val if val >= 0 else default
    except ValueError:
        return default


MAX_SEARCH_CHARS = _env_int("MXW_MAX_SEARCH_CHARS", 1100)
MAX_FETCH_CHARS = _env_int("MXW_MAX_FETCH_CHARS", 1300)
MAX_FETCH_BYTES = 512 * 1024
HTTP_TIMEOUT_S = 8.0
FETCH_TOTAL_TIMEOUT_S = 12.0
MAX_REDIRECTS = 5

_QUERY_STOPWORDS = frozenset(
    {
        # German
        "der", "die", "das", "den", "dem", "des", "ein", "eine", "einer", "einem", "einen", "eines",
        "und", "oder", "aber", "doch", "weil", "dass", "wenn", "als", "wie", "was", "wer", "wo",
        "wann", "warum", "wieso", "welche", "welcher", "welches", "ist", "sind", "war", "waren",
        "wird", "werden", "wurde", "wurden", "kann", "können", "muss", "müssen", "soll", "sollen",
        "hat", "haben", "hatte", "hatten", "nicht", "kein", "keine", "auch", "noch", "nur", "schon",
        "sehr", "mehr", "zum", "zur", "von", "vom", "bei", "beim", "mit", "für", "auf", "aus",
        "über", "unter", "nach", "vor", "bis", "durch", "gegen", "ohne", "um", "an", "am", "im",
        "in", "zu", "so", "da", "es", "er", "sie", "wir", "ihr", "ich", "du", "sich", "man",
        # English
        "the", "and", "or", "but", "is", "are", "was", "were", "be", "been", "being", "in", "on",
        "at", "of", "for", "with", "to", "from", "by", "as", "an", "it", "this", "that", "these",
        "those", "what", "who", "where", "when", "why", "how", "which", "not", "no", "can", "could",
        "do", "does", "did", "will", "would", "should", "may", "might", "has", "have", "had",
        "about", "into", "than", "then", "them", "they", "their", "there", "here", "our", "your",
    }
)

USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) "
    "Gecko/20100101 Firefox/128.0"
)
ACCEPT_LANGUAGE = "en-US,en;q=0.9,de;q=0.7"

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


def _extract_query_terms(query: str) -> list[str]:
    tokens = re.findall(r"[a-zäöüß0-9]{2,}", (query or "").lower())
    seen: set[str] = set()
    terms: list[str] = []
    for tok in tokens:
        if tok in _QUERY_STOPWORDS or tok in seen:
            continue
        seen.add(tok)
        terms.append(tok)
    return terms


def _select_relevant_excerpt(text: str, query: str, limit: int) -> str:
    """Select the most query-relevant lines/paragraphs up to `limit` chars in original order."""
    if len(text) <= limit:
        return text
    terms = _extract_query_terms(query)
    if not terms:
        return _truncate(text, limit)

    raw_blocks = re.split(r"\n{2,}", text) if "\n\n" in text else text.splitlines()
    blocks = [b.strip() for b in raw_blocks if b.strip()]
    if not blocks:
        return _truncate(text, limit)

    word_res = [(t, re.compile(rf"\b{re.escape(t)}\b")) for t in terms]
    scored: list[tuple[float, int, int]] = []  # (score, overlap_count, idx)
    max_overlap = 0

    for idx, block in enumerate(blocks):
        low = block.lower()
        score = 0.0
        overlap = 0
        for term, word_re in word_res:
            if word_re.search(low):
                score += 3.0
                overlap += 1
            elif len(term) >= 4 and term in low:
                score += 1.5
                overlap += 1
        if overlap > max_overlap:
            max_overlap = overlap
        if idx == 0:
            score += 0.5
        if 10 <= len(block) <= 100:
            score += 0.25
        scored.append((score, overlap, idx))

    if max_overlap == 0:
        return _truncate(text, limit)

    scored.sort(key=lambda item: (item[0], item[2] == 0, -item[2]), reverse=True)

    selected: list[int] = []
    sep_reserve = 5  # len("\n...\n")
    used = 0
    for score, overlap, idx in scored:
        if overlap == 0 and selected and idx != 0:
            continue
        block_len = len(blocks[idx])
        extra = block_len + (sep_reserve if selected else 0)
        if used + extra <= limit:
            selected.append(idx)
            used += extra
        elif not selected:
            # Single top-matching block exceeds limit: center window around first match.
            low = blocks[idx].lower()
            match_pos = -1
            for term, _ in word_res:
                p = low.find(term)
                if p != -1 and (match_pos == -1 or p < match_pos):
                    match_pos = p
            if match_pos > limit // 3:
                start = max(0, match_pos - limit // 3)
                end = min(len(blocks[idx]), start + limit - 1)
                snippet = blocks[idx][start:end].strip()
                prefix = "… " if start > 0 else ""
                suffix = " …" if end < len(blocks[idx]) else ""
                return _truncate(prefix + snippet + suffix, limit)
            return _truncate(blocks[idx], limit)

    selected.sort()
    parts: list[str] = []
    prev_idx: int | None = None
    for idx in selected:
        if prev_idx is not None:
            parts.append("\n" if idx == prev_idx + 1 else "\n...\n")
        parts.append(blocks[idx])
        prev_idx = idx
    return _truncate("".join(parts), limit)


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
        (not ip.is_global)
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


@dataclass(frozen=True)
class ResolvedPublicURL:
    """Validated public URL pinned to a single resolved public IP address."""

    url: str
    scheme: str
    hostname: str
    port: int
    ip: str
    pinned_url: str
    host_header: str
    sni_hostname: str | None


def _build_resolved_url(
    parsed: Any,
    *,
    scheme: str,
    hostname: str,
    hostname_ascii: str,
    port: int,
    pinned_ip: str,
) -> ResolvedPublicURL:
    default_port = 443 if scheme == "https" else 80
    ip_host = f"[{pinned_ip}]" if ":" in pinned_ip else pinned_ip
    pinned_netloc = f"{ip_host}:{port}" if port != default_port else ip_host
    pinned_url = urlunparse(
        (
            scheme,
            pinned_netloc,
            parsed.path or "/",
            parsed.params,
            parsed.query,
            "",
        )
    )
    host_display = f"[{hostname_ascii}]" if ":" in hostname_ascii else hostname_ascii
    host_header = f"{host_display}:{port}" if port != default_port else host_display
    sni_hostname = hostname_ascii if scheme == "https" else None
    return ResolvedPublicURL(
        url=parsed.geturl(),
        scheme=scheme,
        hostname=hostname,
        port=port,
        ip=pinned_ip,
        pinned_url=pinned_url,
        host_header=host_header,
        sni_hostname=sni_hostname,
    )


def _resolve_public_url_sync(url: str) -> ResolvedPublicURL:
    parsed = urlparse((url or "").strip())
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise SSRFBlockedError(f"Disallowed URL scheme: {scheme or '(empty)'}")

    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        raise SSRFBlockedError("Missing hostname in URL")

    if hostname in ("localhost", "localhost.localdomain") or hostname.endswith((".localhost", ".local")):
        raise SSRFBlockedError(f"Disallowed local hostname: {hostname}")

    default_port = 443 if scheme == "https" else 80
    port = parsed.port or default_port

    # Direct IP literal check first.
    try:
        ip_obj = ipaddress.ip_address(hostname)
    except ValueError:
        ip_obj = None

    if ip_obj is not None:
        if _is_forbidden_ip(hostname):
            raise SSRFBlockedError(f"Disallowed private/loopback IP: {hostname}")
        return _build_resolved_url(
            parsed,
            scheme=scheme,
            hostname=hostname,
            hostname_ascii=hostname,
            port=port,
            pinned_ip=str(ip_obj),
        )

    try:
        hostname_ascii = hostname.encode("idna").decode("ascii")
    except UnicodeError as exc:
        raise SSRFBlockedError(f"Invalid hostname: {hostname}") from exc

    # Resolve DNS once and verify ALL returned addresses are public.
    try:
        infos = socket.getaddrinfo(hostname_ascii, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise ValueError(f"DNS resolution failed for {hostname}: {exc}") from exc

    if not infos:
        raise ValueError(f"No DNS records found for {hostname}")

    v4_ips: list[str] = []
    v6_ips: list[str] = []
    seen: set[str] = set()
    for info in infos:
        sockaddr = info[4]
        if not sockaddr:
            continue
        ip_str = sockaddr[0]
        if _is_forbidden_ip(ip_str):
            raise SSRFBlockedError(f"Host {hostname} resolved to disallowed IP: {ip_str}")
        if ip_str in seen:
            continue
        seen.add(ip_str)
        if ":" in ip_str:
            v6_ips.append(ip_str)
        else:
            v4_ips.append(ip_str)

    ordered_ips = v4_ips + v6_ips
    if not ordered_ips:
        raise ValueError(f"No usable DNS records found for {hostname}")

    return _build_resolved_url(
        parsed,
        scheme=scheme,
        hostname=hostname,
        hostname_ascii=hostname_ascii,
        port=port,
        pinned_ip=ordered_ips[0],
    )


def _validate_url_sync(url: str) -> str:
    return _resolve_public_url_sync(url).url


async def resolve_public_url(url: str) -> ResolvedPublicURL:
    """Resolve and validate a public HTTP(S) URL once, pinning it to a verified public IP."""
    return await asyncio.to_thread(_resolve_public_url_sync, url)


async def validate_public_url(url: str) -> str:
    """Validate that a URL is public HTTP(S) and does not point to private/loopback networks."""
    resolved = await resolve_public_url(url)
    return resolved.url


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


def _flatten_tables(soup: BeautifulSoup) -> None:
    """Convert HTML <table> elements into compact row-wise text before get_text() and axis stripping."""
    tables = soup.find_all("table")
    for table in reversed(tables):
        if table.parent is None:
            continue
        rows: list[str] = []
        for tr in table.find_all("tr"):
            cells: list[str] = []
            for cell in tr.find_all(["th", "td"]):
                txt = re.sub(r"\s+", " ", cell.get_text(" ", strip=True)).strip()
                if txt:
                    cells.append(txt)
            if cells:
                rows.append(" | ".join(cells))
        if rows:
            table.replace_with(NavigableString("\n" + "\n".join(rows) + "\n"))
        else:
            table.decompose()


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

    _flatten_tables(soup)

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


def _is_allowed_content_type(content_type: str) -> bool:
    ct = (content_type or "").split(";", 1)[0].strip().lower()
    if not ct:
        return True
    if ct.startswith("text/"):
        return True
    return ct in ("application/xhtml+xml", "application/xml", "application/json")


async def fetch_page(url: str, query: str = "") -> dict[str, Any]:
    """Fetch a public web page safely (IP-pinned SSRF check, <= 512 KiB download, <= MAX_FETCH_CHARS text)."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + FETCH_TOTAL_TIMEOUT_S

    resolved = await asyncio.wait_for(resolve_public_url(url), timeout=FETCH_TOTAL_TIMEOUT_S)
    current_url = resolved.url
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
        limits=httpx.Limits(max_keepalive_connections=0),
    ) as client:
        for _ in range(MAX_REDIRECTS + 1):
            remaining_s = deadline - loop.time()
            if remaining_s <= 0:
                raise asyncio.TimeoutError("fetch_page exceeded total timeout across redirects")
            req_timeout = min(HTTP_TIMEOUT_S, remaining_s)
            req_headers = {"Host": resolved.host_header}
            req_extensions = (
                {"sni_hostname": resolved.sni_hostname}
                if resolved.sni_hostname is not None
                else {}
            )
            async with client.stream(
                "GET",
                resolved.pinned_url,
                headers=req_headers,
                extensions=req_extensions,
                timeout=req_timeout,
            ) as resp:
                if resp.status_code in (301, 302, 303, 307, 308):
                    loc = resp.headers.get("location")
                    if not loc:
                        resp.raise_for_status()
                    next_url = urljoin(current_url, loc)
                    rem_dns = deadline - loop.time()
                    if rem_dns <= 0:
                        raise asyncio.TimeoutError("fetch_page exceeded total timeout")
                    resolved = await asyncio.wait_for(resolve_public_url(next_url), timeout=rem_dns)
                    current_url = resolved.url
                    final_url = current_url
                    continue

                if resp.status_code in (403, 429):
                    return _blocked_page_result(final_url)

                resp.raise_for_status()
                content_type = (resp.headers.get("content-type") or "").lower()
                if not _is_allowed_content_type(content_type):
                    return _blocked_page_result(final_url)

                async for chunk in resp.aiter_bytes(chunk_size=16384):
                    if loop.time() > deadline:
                        raise asyncio.TimeoutError("fetch_page body download exceeded total timeout")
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
        extracted = await asyncio.to_thread(_clean_whitespace, raw_str)
    else:
        title, extracted = await asyncio.to_thread(_extract_readable_text, raw_str)
        if _is_unusable_extracted_text(extracted):
            return _blocked_page_result(final_url, title=title)

    header = f"Page: {title}\nURL: {final_url}\n\n" if title else f"URL: {final_url}\n\n"
    body_budget = max(200, MAX_FETCH_CHARS - len(header))
    capped_body = await asyncio.to_thread(_select_relevant_excerpt, extracted, query, body_budget)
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
