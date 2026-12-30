#!/usr/bin/env python3
"""Shared streaming SafeTensors reader, Qwen3.5 BPE tokenizer, and FP32 math primitives.

Strictly layer-streaming (mmap + single-tensor reads) so Peak-RAM stays < 2.5 GiB
on 16 GiB DDR3 hosts when working with Qwen3.5-4B (4.2B params).
"""

from __future__ import annotations

import json
import math
import mmap
import struct
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


class SafeTensorsReader:
    """Zero-copy mmap reader for sharded or single-file HuggingFace safetensors."""

    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)
        self._files: Dict[str, object] = {}
        self._mmaps: Dict[str, mmap.mmap] = {}
        self._headers: Dict[str, Dict[str, dict]] = {}
        self._data_offsets: Dict[str, int] = {}
        self._tensor_to_shard: Dict[str, str] = {}

        idx_path = self.model_dir / "model.safetensors.index.json"
        if idx_path.exists():
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            shards = sorted(set(idx["weight_map"].values()))
        else:
            shards = ["model.safetensors"]

        for s in shards:
            sp = self.model_dir / s
            if not sp.exists():
                continue
            f = open(sp, "rb")
            mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
            hdr_len = struct.unpack("<Q", mm[:8])[0]
            hdr = json.loads(mm[8 : 8 + hdr_len].decode("utf-8"))
            self._files[s] = f
            self._mmaps[s] = mm
            self._data_offsets[s] = 8 + hdr_len
            self._headers[s] = {k: v for k, v in hdr.items() if k != "__metadata__"}
            for k in self._headers[s]:
                self._tensor_to_shard[k] = s

    def close(self) -> None:
        for mm in self._mmaps.values():
            mm.close()
        for f in self._files.values():
            f.close()
        self._mmaps.clear()
        self._files.clear()

    def __enter__(self) -> "SafeTensorsReader":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def has(self, name: str) -> bool:
        return name in self._tensor_to_shard

    def meta(self, name: str) -> dict:
        s = self._tensor_to_shard[name]
        return self._headers[s][name]

    def get_fp32(self, name: str) -> np.ndarray:
        """Load a single tensor as contiguous float32."""
        s = self._tensor_to_shard[name]
        m = self._headers[s][name]
        dtype = m["dtype"]
        shape = tuple(m["shape"])
        start, end = m["data_offsets"]
        base = self._data_offsets[s]
        buf = memoryview(self._mmaps[s])[base + start : base + end]
        if dtype == "F32":
            return np.frombuffer(buf, dtype="<f4").reshape(shape).copy()
        elif dtype == "BF16":
            u16 = np.frombuffer(buf, dtype="<u2").reshape(shape)
            u32 = u16.astype(np.uint32) << 16
            return u32.view(np.float32)
        elif dtype == "F16":
            return np.frombuffer(buf, dtype="<f2").reshape(shape).astype(np.float32)
        else:
            raise ValueError(f"Unsupported safetensors dtype {dtype} for {name}")

    def get_rows_fp32(self, name: str, row_indices: np.ndarray) -> np.ndarray:
        """Read specific rows of a 2D tensor without materializing the full tensor in FP32."""
        s = self._tensor_to_shard[name]
        m = self._headers[s][name]
        dtype = m["dtype"]
        rows, cols = m["shape"]
        start, end = m["data_offsets"]
        base = self._data_offsets[s]
        buf = memoryview(self._mmaps[s])[base + start : base + end]
        idx = np.asarray(row_indices, dtype=np.int64)
        if dtype == "BF16":
            arr = np.frombuffer(buf, dtype="<u2").reshape(rows, cols)
            sub = arr[idx]
            return (sub.astype(np.uint32) << 16).view(np.float32)
        elif dtype == "F32":
            arr = np.frombuffer(buf, dtype="<f4").reshape(rows, cols)
            return arr[idx].copy()
        elif dtype == "F16":
            arr = np.frombuffer(buf, dtype="<f2").reshape(rows, cols)
            return arr[idx].astype(np.float32)
        else:
            raise ValueError(f"Unsupported dtype {dtype}")

    def iter_row_chunks_fp32(self, name: str, chunk_rows: int = 8192):
        """Yield (start_row, end_row, fp32_chunk) for a large 2D tensor (e.g. embed_tokens)."""
        s = self._tensor_to_shard[name]
        m = self._headers[s][name]
        dtype = m["dtype"]
        rows, cols = m["shape"]
        start, end = m["data_offsets"]
        base = self._data_offsets[s]
        buf = memoryview(self._mmaps[s])[base + start : base + end]
        if dtype == "BF16":
            arr = np.frombuffer(buf, dtype="<u2").reshape(rows, cols)
            for r0 in range(0, rows, chunk_rows):
                r1 = min(r0 + chunk_rows, rows)
                yield r0, r1, (arr[r0:r1].astype(np.uint32) << 16).view(np.float32)
        elif dtype == "F32":
            arr = np.frombuffer(buf, dtype="<f4").reshape(rows, cols)
            for r0 in range(0, rows, chunk_rows):
                r1 = min(r0 + chunk_rows, rows)
                yield r0, r1, arr[r0:r1].copy()
        elif dtype == "F16":
            arr = np.frombuffer(buf, dtype="<f2").reshape(rows, cols)
            for r0 in range(0, rows, chunk_rows):
                r1 = min(r0 + chunk_rows, rows)
                yield r0, r1, arr[r0:r1].astype(np.float32)
        else:
            raise ValueError(f"Unsupported dtype {dtype}")


def bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def pretokenize_qwen35(text: str) -> List[str]:
    """Matches Qwen3.5 tokenizer.json Split regex (single-digit \\p{N}, [\\p{L}\\p{M}]+)."""
    try:
        import regex as re_mod

        pat = re_mod.compile(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        )
        return pat.findall(text)
    except ImportError:
        def is_l(ch: str) -> bool:
            return unicodedata.category(ch).startswith("L")

        def is_lm(ch: str) -> bool:
            c = unicodedata.category(ch)
            return c.startswith("L") or c.startswith("M")

        def is_n(ch: str) -> bool:
            return unicodedata.category(ch).startswith("N")

        def is_s(ch: str) -> bool:
            return ch.isspace()

        out: List[str] = []
        n = len(text)
        i = 0
        while i < n:
            if text[i] == "'" and i + 1 < n:
                low = text[i:].lower()
                matched = None
                for c in ("'re", "'ve", "'ll", "'s", "'t", "'m", "'d"):
                    if low.startswith(c):
                        matched = text[i : i + len(c)]
                        break
                if matched:
                    out.append(matched)
                    i += len(matched)
                    continue
            ch0 = text[i]
            if is_lm(ch0):
                j = i + 1
                while j < n and is_lm(text[j]):
                    j += 1
                out.append(text[i:j])
                i = j
                continue
            if ch0 not in ("\r", "\n") and not is_l(ch0) and not is_n(ch0) and i + 1 < n and is_lm(text[i + 1]):
                j = i + 2
                while j < n and is_lm(text[j]):
                    j += 1
                out.append(text[i:j])
                i = j
                continue
            if is_n(ch0):
                out.append(ch0)
                i += 1
                continue
            pos = i + 1 if ch0 == " " else i
            if pos < n and not is_s(text[pos]) and not is_lm(text[pos]) and not is_n(text[pos]):
                pos += 1
                while pos < n and not is_s(text[pos]) and not is_lm(text[pos]) and not is_n(text[pos]):
                    pos += 1
                while pos < n and text[pos] in ("\r", "\n"):
                    pos += 1
                out.append(text[i:pos])
                i = pos
                continue
            if is_s(ch0):
                j = i
                last_nl_end = 0
                last_ws_start = i
                while j < n and is_s(text[j]):
                    last_ws_start = j
                    if text[j] in ("\r", "\n"):
                        last_nl_end = j + 1
                    j += 1
                if last_nl_end > 0:
                    out.append(text[i:last_nl_end])
                    i = last_nl_end
                elif j == n:
                    out.append(text[i:j])
                    i = j
                elif last_ws_start > i:
                    out.append(text[i:last_ws_start])
                    i = last_ws_start
                else:
                    out.append(text[i:j])
                    i = j
                continue
            out.append(ch0)
            i += 1
        return out


class Qwen35TokenizerPy:
    """Reference Python BPE tokenizer loaded directly from tokenizer.json."""

    def __init__(self, tokenizer_json_path: Path):
        data = json.loads(Path(tokenizer_json_path).read_text(encoding="utf-8"))
        self.vocab: Dict[str, int] = data["model"]["vocab"]
        self.id_to_tok: Dict[int, str] = {v: k for k, v in self.vocab.items()}
        self.merge_rank: Dict[Tuple[str, str], int] = {}
        for rank, m in enumerate(data["model"]["merges"]):
            if isinstance(m, str):
                a, b = m.split(" ", 1)
            else:
                a, b = m[0], m[1]
            self.merge_rank[(a, b)] = rank

        self.added = sorted(
            data.get("added_tokens", []), key=lambda x: len(x["content"]), reverse=True
        )
        self.added_map = {a["content"]: int(a["id"]) for a in self.added}
        for a in self.added:
            self.id_to_tok[int(a["id"])] = a["content"]
        self.b2u = bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}
        self._bpe_cache: Dict[str, List[int]] = {}

    def _bpe_chunk(self, chunk: str) -> List[int]:
        cached = self._bpe_cache.get(chunk)
        if cached is not None:
            return cached
        word = [self.b2u[b] for b in chunk.encode("utf-8")]
        while len(word) > 1:
            best_pair = None
            best_rank = 1 << 30
            for k in range(len(word) - 1):
                r = self.merge_rank.get((word[k], word[k + 1]))
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = (word[k], word[k + 1])
            if best_pair is None:
                break
            a, b = best_pair
            new_word = []
            k = 0
            while k < len(word):
                if k + 1 < len(word) and word[k] == a and word[k + 1] == b:
                    new_word.append(a + b)
                    k += 2
                else:
                    new_word.append(word[k])
                    k += 1
            word = new_word
        res = [self.vocab[p] for p in word]
        self._bpe_cache[chunk] = res
        return res

    def encode(self, text: str) -> List[int]:
        ids: List[int] = []
        pos = 0
        buf_start = 0
        while pos < len(text):
            matched = None
            for a_tok in self.added:
                s = a_tok["content"]
                if text.startswith(s, pos):
                    matched = s
                    break
            if matched is not None:
                if pos > buf_start:
                    seg = unicodedata.normalize("NFC", text[buf_start:pos])
                    for chunk in pretokenize_qwen35(seg):
                        ids.extend(self._bpe_chunk(chunk))
                ids.append(self.added_map[matched])
                pos += len(matched)
                buf_start = pos
            else:
                pos += 1
        if buf_start < len(text):
            seg = unicodedata.normalize("NFC", text[buf_start:])
            for chunk in pretokenize_qwen35(seg):
                ids.extend(self._bpe_chunk(chunk))
        return ids

    def _token_bytes(self, tid: int) -> bytes:
        s = self.id_to_tok.get(tid, "")
        if s in self.added_map:
            return s.encode("utf-8")
        return bytes(self.u2b[ch] for ch in s if ch in self.u2b)

    def decode_token(self, tid: int) -> str:
        return self._token_bytes(tid).decode("utf-8", errors="replace")

    def decode(self, ids: List[int]) -> str:
        buf = bytearray()
        for tid in ids:
            buf.extend(self._token_bytes(tid))
        return buf.decode("utf-8", errors="replace")


# ---- Exact FP32 Qwen3.5 math primitives (matching modeling_qwen3_5_ref.py) ----

def rms_norm_zero_centered(x: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Qwen3_5RMSNorm: x * rsqrt(mean(x^2) + eps) * (1.0 + weight)."""
    x32 = x.astype(np.float32, copy=False)
    var = np.mean(x32 * x32, axis=-1, keepdims=True)
    return (x32 * (1.0 / np.sqrt(var + eps))) * (1.0 + weight.astype(np.float32, copy=False))


def silu(x: np.ndarray) -> np.ndarray:
    x32 = x.astype(np.float32, copy=False)
    # Numerically stable sigmoid
    sig = np.where(x32 >= 0, 1.0 / (1.0 + np.exp(-np.clip(x32, -80.0, 80.0))), np.exp(np.clip(x32, -80.0, 80.0)) / (1.0 + np.exp(np.clip(x32, -80.0, 80.0))))
    return x32 * sig


def sigmoid(x: np.ndarray) -> np.ndarray:
    x32 = np.clip(x.astype(np.float32, copy=False), -80.0, 80.0)
    return np.where(x32 >= 0, 1.0 / (1.0 + np.exp(-x32)), np.exp(x32) / (1.0 + np.exp(x32)))


def softplus(x: np.ndarray) -> np.ndarray:
    x32 = x.astype(np.float32, copy=False)
    return np.where(x32 > 20.0, x32, np.log1p(np.exp(np.clip(x32, -80.0, 20.0))))


def rms_norm_gated(x: np.ndarray, gate: np.ndarray, weight: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Qwen3_5RMSNormGated: weight * rms_norm(x) * silu(gate) (NO + 1.0)."""
    x32 = x.astype(np.float32, copy=False)
    var = np.mean(x32 * x32, axis=-1, keepdims=True)
    y = x32 * (1.0 / np.sqrt(var + eps))
    y = y * weight.astype(np.float32, copy=False)
    return y * silu(gate)


def l2_norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    x32 = x.astype(np.float32, copy=False)
    return x32 * (1.0 / np.sqrt(np.sum(x32 * x32, axis=-1, keepdims=True) + eps))


def compute_partial_rope_cos_sin(
    positions: np.ndarray,
    head_dim: int = 256,
    partial_rotary_factor: float = 0.25,
    rope_theta: float = 10000000.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Returns cos, sin of shape [T, rot_dim // 2] for split-half partial RoPE."""
    rot_dim = int(head_dim * partial_rotary_factor)
    half = rot_dim // 2
    inv_freq = 1.0 / (rope_theta ** (np.arange(0, rot_dim, 2, dtype=np.float64) / float(rot_dim)))
    angles = positions.astype(np.float64)[:, None] * inv_freq[None, :]
    return np.cos(angles).astype(np.float32), np.sin(angles).astype(np.float32)


def apply_split_half_partial_rope(
    x: np.ndarray, cos_half: np.ndarray, sin_half: np.ndarray
) -> np.ndarray:
    """x: [T, n_heads, head_dim], cos_half/sin_half: [T, half] where rot_dim = 2 * half."""
    half = cos_half.shape[-1]
    rot_dim = 2 * half
    out = x.copy()
    x1 = x[..., :half]
    x2 = x[..., half:rot_dim]
    c = cos_half[:, None, :]
    s = sin_half[:, None, :]
    out[..., :half] = x1 * c - x2 * s
    out[..., half:rot_dim] = x2 * c + x1 * s
    return out
