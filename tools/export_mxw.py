#!/usr/bin/env python3
"""Export HuggingFace Qwen3 safetensors checkpoints to Maxwell-LLM (.mxw) v1 format.

Matches include/mxw_format.h byte-for-byte:
- 256-byte MxwHeader (little-endian, magic "MXW1" = 0x3157584D)
- 64-byte MxwTensorDesc table, padded to 256-byte boundary
- Every tensor payload and Q4_S sub-stream (qs, scales) padded to 256 bytes
- Q4_S: block size 32, symmetric unsigned nibble q in [0..15], zero_point = 8,
  signed FP32 scale = ext / -8.0 (analog ggml Q4_0; optional 1D MSE scale search),
  packed little-endian into uint32_t[4] per block.

Uses only stdlib + numpy (and optionally safetensors); reads BF16/FP16/FP32 directly
from safetensors files without requiring PyTorch or AVX2.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

# Constants matching include/mxw_format.h
MXW_MAGIC = 0x3157584D
MXW_FORMAT_VERSION = 1
MXW_FORMAT_VERSION_V2 = 2
MXW_ALIGNMENT = 256
MXW_Q4_BLOCK_SIZE = 32
MXW_Q4_WORDS_PER_BLOCK = 4
MXW_ARCH_QWEN3 = 1
MXW_ARCH_LFM3 = 2
MXW_MAX_LAYERS = 64

MXW_FLAG_TIE_WORD_EMBEDDINGS = 1 << 0
MXW_FLAG_QK_NORM = 1 << 1
MXW_FLAG_ATTENTION_BIAS = 1 << 2
MXW_FLAG_SANDWICH_NORM = 1 << 3
MXW_FLAG_ATTN_GATE = 1 << 4
MXW_FLAG_CONV_BIAS = 1 << 5
MXW_FLAG_ZERO_TAIL_ROPE = 1 << 6

MXW_LAYER_FULL_ATTENTION = 0
MXW_LAYER_SLIDING_ATTENTION = 1
MXW_LAYER_CONV = 2

MXW_DTYPE_FP32 = 0
MXW_DTYPE_Q4_S = 1
MXW_DTYPE_Q8_S = 2
MXW_DTYPE_Q4_S_F16 = 3
MXW_DTYPE_Q8_S_F16 = 4

MXW_TENSOR_EMBED_TOKENS = 0
MXW_TENSOR_LM_HEAD = 1
MXW_TENSOR_FINAL_NORM = 2
MXW_TENSOR_INPUT_NORM = 10
MXW_TENSOR_POST_ATTN_NORM = 11
MXW_TENSOR_Q_NORM = 12
MXW_TENSOR_K_NORM = 13
MXW_TENSOR_Q_PROJ = 20
MXW_TENSOR_K_PROJ = 21
MXW_TENSOR_V_PROJ = 22
MXW_TENSOR_O_PROJ = 23
MXW_TENSOR_GATE_PROJ = 24
MXW_TENSOR_UP_PROJ = 25
MXW_TENSOR_DOWN_PROJ = 26
MXW_TENSOR_POST_OPERATOR_NORM = 30
MXW_TENSOR_POST_FFN_NORM = 31
MXW_TENSOR_ATTN_GATE_PROJ = 32
MXW_TENSOR_CONV_IN_PROJ = 33
MXW_TENSOR_CONV_WEIGHT = 34
MXW_TENSOR_CONV_OUT_PROJ = 35
MXW_TENSOR_CONV_BIAS = 36

# MxwHeader layout: 24 x u32/f32 (96B) + 3 x u64 (24B) + 136B v2/reserved = 256B
HEADER_STRUCT = struct.Struct("<12I2f10I3Q136s")
assert HEADER_STRUCT.size == 256

# v2 extension block (136 bytes at offset 120..255)
V2_EXT_STRUCT = struct.Struct("<2I4fI64s44s")
assert V2_EXT_STRUCT.size == 136

# MxwTensorDesc layout: 1 x u32 + 1 x i32 + 4 x u32 (24B) + 5 x u64 (40B) = 64B
DESC_STRUCT = struct.Struct("<Ii4I5Q")
assert DESC_STRUCT.size == 64


def align256(n: int) -> int:
    return (n + MXW_ALIGNMENT - 1) & ~(MXW_ALIGNMENT - 1)


def resolve_special_token_ids(model_dir: Path, cfg: dict, is_lfm3: bool) -> Dict[str, int]:
    """Resolve special token IDs dynamically from tokenizer.json / tokenizer_config.json / config.json.

    Falls back to legacy hardcoded IDs with an explicit warning only if tokenizer files
    do not provide a given token.
    """
    defaults = (
        {
            "bos": 124894,
            "eos": 124900,
            "eot": 124895,
            "pad": 124893,
            "im_start": 124899,
            "im_end": 124900,
            "think_start": 124901,
            "think_end": 124902,
        }
        if is_lfm3
        else {
            "bos": 151643,
            "eos": 151645,
            "eot": 151643,
            "pad": 151643,
            "im_start": 151644,
            "im_end": 151645,
            "think_start": 151667,
            "think_end": 151668,
        }
    )

    token_to_id: Dict[str, int] = {}
    tok_cfg: dict = {}

    tok_json_path = model_dir / "tokenizer.json"
    if tok_json_path.exists():
        tok_data = json.loads(tok_json_path.read_text(encoding="utf-8"))
        vocab = tok_data.get("model", {}).get("vocab")
        if isinstance(vocab, dict):
            for content, tid in vocab.items():
                if isinstance(content, str) and isinstance(tid, int):
                    token_to_id[content] = tid
        for entry in tok_data.get("added_tokens", []):
            if isinstance(entry, dict) and isinstance(entry.get("content"), str) and isinstance(entry.get("id"), int):
                token_to_id[entry["content"]] = int(entry["id"])

    tok_cfg_path = model_dir / "tokenizer_config.json"
    if tok_cfg_path.exists():
        tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        decoder = tok_cfg.get("added_tokens_decoder")
        if isinstance(decoder, dict):
            for tid_str, entry in decoder.items():
                if isinstance(entry, dict) and isinstance(entry.get("content"), str):
                    try:
                        token_to_id.setdefault(entry["content"], int(tid_str))
                    except ValueError:
                        pass

    def _cfg_int(key: str) -> int | None:
        val = cfg.get(key)
        if isinstance(val, list) and val:
            val = val[0]
        return int(val) if isinstance(val, int) else None

    def _tok_str(key: str) -> str | None:
        val = tok_cfg.get(key)
        if isinstance(val, dict):
            val = val.get("content")
        return val if isinstance(val, str) and val else None

    fallbacks: List[str] = []

    def _pick(name: str, cfg_val: int | None, candidates: List[str | None]) -> int:
        if cfg_val is not None:
            return cfg_val
        for tok in candidates:
            if tok and tok in token_to_id:
                return token_to_id[tok]
        fallbacks.append(f"{name}={defaults[name]}")
        return defaults[name]

    bos_id = _pick("bos", _cfg_int("bos_token_id"), [_tok_str("bos_token"), "<|startoftext|>", "<|endoftext|>"])
    eos_id = _pick("eos", _cfg_int("eos_token_id"), [_tok_str("eos_token"), "<|im_end|>", "<|endoftext|>"])
    eot_id = _pick("eot", None, ["<|endoftext|>", _tok_str("eos_token")])
    pad_id = _pick("pad", _cfg_int("pad_token_id"), [_tok_str("pad_token"), "<|pad|>", "<|endoftext|>"])
    im_start_id = _pick("im_start", None, ["<|im_start|>"])
    im_end_id = _pick("im_end", None, ["<|im_end|>"])
    think_start_id = _pick("think_start", None, ["<think>"])
    think_end_id = _pick("think_end", None, ["</think>"])

    if fallbacks:
        print(
            f"[WARN] Special token fallback(s) used for {model_dir} (missing in tokenizer files): "
            + ", ".join(fallbacks),
            file=sys.stderr,
        )

    return {
        "bos": bos_id,
        "eos": eos_id,
        "eot": eot_id,
        "pad": pad_id,
        "im_start": im_start_id,
        "im_end": im_end_id,
        "think_start": think_start_id,
        "think_end": think_end_id,
    }


def bf16_to_fp32(raw_u16: np.ndarray) -> np.ndarray:
    u32 = raw_u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


class SafeTensorsReader:
    """Minimal zero-dependency safetensors reader supporting F32, F16, and BF16."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self._files: Dict[Path, Tuple[int, Dict[str, dict]]] = {}
        self._tensor_map: Dict[str, Path] = {}

        index_path = model_dir / "model.safetensors.index.json"
        if index_path.exists():
            index = json.loads(index_path.read_text(encoding="utf-8"))
            weight_map = index["weight_map"]
            for name, filename in weight_map.items():
                p = model_dir / filename
                self._tensor_map[name] = p
                if p not in self._files:
                    self._index_file(p)
        else:
            p = model_dir / "model.safetensors"
            if not p.exists():
                raise FileNotFoundError(f"No model.safetensors found in {model_dir}")
            self._index_file(p)
            _, header = self._files[p]
            for name in header:
                self._tensor_map[name] = p

    def _index_file(self, path: Path) -> None:
        with open(path, "rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(header_len).decode("utf-8"))
        header.pop("__metadata__", None)
        self._files[path] = (8 + header_len, header)

    def has_tensor(self, name: str) -> bool:
        return name in self._tensor_map

    def load_fp32(self, name: str) -> np.ndarray:
        path = self._tensor_map[name]
        data_base, header = self._files[path]
        meta = header[name]
        dtype = meta["dtype"]
        shape = tuple(meta["shape"])
        start, end = meta["data_offsets"]
        nbytes = end - start

        with open(path, "rb") as f:
            f.seek(data_base + start)
            raw = f.read(nbytes)

        if dtype == "F32":
            arr = np.frombuffer(raw, dtype="<f4").copy()
        elif dtype == "F16":
            arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
        elif dtype == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2")
            arr = bf16_to_fp32(u16).copy()
        else:
            raise ValueError(f"Unsupported safetensors dtype {dtype!r} for {name}")

        return arr.reshape(shape)


def quantize_q4_s(w: np.ndarray, scale_search: bool = False, fp16_scales: bool = False) -> Tuple[bytes, bytes, int]:
    """Quantize 2D float32 array [rows, cols] into Q4_S split-stream bytes.

    Uses signed extreme-value scaling (analog ggml Q4_0):
      ext = max-magnitude element per 32-weight block
      scale = ext / -8.0  (may be negative, zero iff block is all zero)
      q = clip(rint(w / scale), -8, 7) + 8  in [0, 15]

    When scale_search is True, performs a fast vectorized 1D MSE search over
    scale multipliers in [0.85, 1.05] (17 steps) per block.

    Returns (qs_bytes_padded, scales_bytes_padded, num_blocks).
    """
    assert w.ndim == 2, f"Expected 2D weight, got shape {w.shape}"
    rows, cols = w.shape
    assert cols % MXW_Q4_BLOCK_SIZE == 0, (
        f"cols ({cols}) must be a multiple of {MXW_Q4_BLOCK_SIZE}"
    )
    num_blocks = rows * (cols // MXW_Q4_BLOCK_SIZE)
    blocks = np.ascontiguousarray(w, dtype=np.float32).reshape(num_blocks, MXW_Q4_BLOCK_SIZE)

    # Signed extreme-value scaling (analog ggml Q4_0)
    idx = np.argmax(np.abs(blocks), axis=1)
    ext = blocks[np.arange(num_blocks), idx]
    base_scales = (ext / np.float32(-8.0)).astype(np.float32)

    nz = base_scales != 0.0
    inv_scales = np.zeros_like(base_scales)
    inv_scales[nz] = np.float32(1.0) / base_scales[nz]

    best_scales = base_scales.copy()
    best_q_signed = np.clip(np.rint(blocks * inv_scales[:, None]), -8.0, 7.0).astype(np.float32)

    if scale_search and num_blocks > 0:
        multipliers = np.linspace(0.85, 1.05, 17, dtype=np.float32)
        chunk_blocks = 65536
        for start in range(0, num_blocks, chunk_blocks):
            end = min(start + chunk_blocks, num_blocks)
            blk = blocks[start:end]
            bs = base_scales[start:end]
            nz_c = nz[start:end]
            if not np.any(nz_c):
                continue

            diff0 = blk - best_q_signed[start:end] * bs[:, None]
            best_err = np.sum(diff0 * diff0, axis=1)
            cur_s = best_scales[start:end]
            cur_q = best_q_signed[start:end]

            for m in multipliers:
                if abs(float(m) - 1.0) < 1e-6:
                    continue
                cand_s = (bs * m).astype(np.float32)
                cand_inv = np.zeros_like(cand_s)
                cand_nz = cand_s != 0.0
                cand_inv[cand_nz] = np.float32(1.0) / cand_s[cand_nz]
                cand_q = np.clip(np.rint(blk * cand_inv[:, None]), -8.0, 7.0).astype(np.float32)
                diff = blk - cand_q * cand_s[:, None]
                err = np.sum(diff * diff, axis=1)
                better = nz_c & (err < best_err)
                if np.any(better):
                    best_err[better] = err[better]
                    cur_s[better] = cand_s[better]
                    cur_q[better] = cand_q[better]

    scales = best_scales
    q = (best_q_signed + np.float32(8.0)).astype(np.uint32)

    # Pack 32 nibbles per block into 4 little-endian uint32 words
    qs = np.zeros((num_blocks, MXW_Q4_WORDS_PER_BLOCK), dtype="<u4")
    for wi in range(MXW_Q4_WORDS_PER_BLOCK):
        base = wi * 8
        word = np.zeros(num_blocks, dtype=np.uint32)
        for ni in range(8):
            word |= q[:, base + ni] << np.uint32(ni * 4)
        qs[:, wi] = word

    qs_raw = qs.tobytes()
    sc_raw = scales.astype("<f2").tobytes() if fp16_scales else scales.astype("<f4").tobytes()
    qs_pad = align256(len(qs_raw)) - len(qs_raw)
    sc_pad = align256(len(sc_raw)) - len(sc_raw)
    return qs_raw + (b"\x00" * qs_pad), sc_raw + (b"\x00" * sc_pad), num_blocks


def quantize_q8_s(w: np.ndarray, fp16_scales: bool = False) -> Tuple[bytes, bytes, int]:
    """Quantize 2D float32 array [rows, cols] into Q8_S split-stream bytes."""
    assert w.ndim == 2
    rows, cols = w.shape
    assert cols % MXW_Q4_BLOCK_SIZE == 0, (
        f"cols ({cols}) must be a multiple of {MXW_Q4_BLOCK_SIZE}"
    )
    num_blocks = rows * (cols // MXW_Q4_BLOCK_SIZE)
    blocks = np.ascontiguousarray(w, dtype=np.float32).reshape(num_blocks, MXW_Q4_BLOCK_SIZE)

    amax = np.max(np.abs(blocks), axis=1)
    scales = (amax / 127.0).astype(np.float32)
    inv_scales = np.zeros_like(scales)
    nz = scales > 0.0
    inv_scales[nz] = 1.0 / scales[nz]

    q = np.clip(np.rint(blocks * inv_scales[:, None]), -127.0, 127.0).astype(np.int8)
    qs_raw = q.tobytes()
    sc_raw = scales.astype("<f2").tobytes() if fp16_scales else scales.astype("<f4").tobytes()
    qs_pad = align256(len(qs_raw)) - len(qs_raw)
    sc_pad = align256(len(sc_raw)) - len(sc_raw)
    return qs_raw + (b"\x00" * qs_pad), sc_raw + (b"\x00" * sc_pad), num_blocks


def export_model(
    model_dir: Path,
    output_path: Path,
    quant_dtype_name: str,
    embed_dtype_name: str | None = None,
    scale_search: bool = False,
) -> None:
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    reader = SafeTensorsReader(model_dir)

    dtype_map = {
        "fp32": MXW_DTYPE_FP32,
        "q4_s": MXW_DTYPE_Q4_S,
        "q8_s": MXW_DTYPE_Q8_S,
        "q4_s_f16": MXW_DTYPE_Q4_S_F16,
        "q8_s_f16": MXW_DTYPE_Q8_S_F16,
    }
    default_quant_dtype = dtype_map[quant_dtype_name]
    if embed_dtype_name is None:
        if quant_dtype_name == "q4_s":
            embed_dtype_name = "q8_s"
        elif quant_dtype_name == "q4_s_f16":
            embed_dtype_name = "q8_s_f16"
        else:
            embed_dtype_name = quant_dtype_name
    embed_dtype = dtype_map[embed_dtype_name]

    model_type = str(cfg.get("model_type", "qwen3")).lower()
    is_lfm3 = model_type == "lfm3"

    vocab_size = int(cfg["vocab_size"])
    hidden_size = int(cfg["hidden_size"])
    intermediate_size = int(cfg["intermediate_size"])
    num_layers = int(cfg["num_hidden_layers"])
    num_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg.get("head_dim", hidden_size // num_heads))
    max_pos = int(cfg["max_position_embeddings"])
    tied = bool(cfg.get("tie_word_embeddings", False))

    tensor_plan: List[Tuple[str, int, int, int]] = [
        ("model.embed_tokens.weight", MXW_TENSOR_EMBED_TOKENS, -1, embed_dtype),
    ]
    if not tied:
        tensor_plan.append(("lm_head.weight", MXW_TENSOR_LM_HEAD, -1, embed_dtype))

    if is_lfm3:
        assert num_layers <= MXW_MAX_LAYERS, f"num_layers ({num_layers}) > {MXW_MAX_LAYERS}"
        format_version = MXW_FORMAT_VERSION_V2
        arch_id = MXW_ARCH_LFM3
        rms_norm_eps = float(cfg.get("norm_eps", cfg.get("rms_norm_eps", 1e-5)))
        rope_params = cfg["rope_parameters"]
        full_rp = rope_params["full_attention"]
        swa_rp = rope_params["sliding_attention"]
        rope_theta_global = float(full_rp["rope_theta"])
        rope_theta_local = float(swa_rp["rope_theta"])
        rope_theta = rope_theta_global
        partial_global = float(full_rp.get("partial_rotary_factor", 1.0))
        partial_local = float(swa_rp.get("partial_rotary_factor", 1.0))
        sliding_window = int(cfg.get("sliding_window", 256))
        conv_kernel = int(cfg.get("conv_L_cache", 7))
        use_sandwich = bool(cfg.get("use_sandwich_norm", True))
        conv_bias = bool(cfg.get("conv_bias", False))
        layer_types_str = cfg["layer_types"]
        assert len(layer_types_str) == num_layers

        lt_map = {
            "full_attention": MXW_LAYER_FULL_ATTENTION,
            "sliding_attention": MXW_LAYER_SLIDING_ATTENTION,
            "conv": MXW_LAYER_CONV,
        }
        lt_bytes = bytearray(MXW_MAX_LAYERS)
        first_attn_idx = None
        for l, lt_name in enumerate(layer_types_str):
            lt_code = lt_map[lt_name]
            lt_bytes[l] = lt_code
            if first_attn_idx is None and lt_code != MXW_LAYER_CONV:
                first_attn_idx = l

        has_qk_norm = (
            first_attn_idx is not None
            and reader.has_tensor(f"model.layers.{first_attn_idx}.self_attn.q_norm.weight")
        )
        has_attn_gate = (
            first_attn_idx is not None
            and reader.has_tensor(f"model.layers.{first_attn_idx}.self_attn.gate_proj.weight")
        )

        flags = MXW_FLAG_ZERO_TAIL_ROPE
        if tied:
            flags |= MXW_FLAG_TIE_WORD_EMBEDDINGS
        if has_qk_norm:
            flags |= MXW_FLAG_QK_NORM
        if use_sandwich:
            flags |= MXW_FLAG_SANDWICH_NORM
        if has_attn_gate:
            flags |= MXW_FLAG_ATTN_GATE
        if conv_bias:
            flags |= MXW_FLAG_CONV_BIAS

        special = resolve_special_token_ids(model_dir, cfg, is_lfm3=True)
        bos_id = special["bos"]
        eos_id = special["eos"]
        pad_id = special["pad"]
        im_start_id = special["im_start"]
        im_end_id = special["im_end"]
        think_start_id = special["think_start"]
        think_end_id = special["think_end"]

        v2_ext_bytes = V2_EXT_STRUCT.pack(
            sliding_window,
            conv_kernel,
            rope_theta_local,
            rope_theta_global,
            partial_global,
            partial_local,
            0,
            bytes(lt_bytes),
            b"\x00" * 44,
        )

        for l, lt_name in enumerate(layer_types_str):
            p = f"model.layers.{l}"
            tensor_plan.append((f"{p}.operator_norm.weight", MXW_TENSOR_INPUT_NORM, l, MXW_DTYPE_FP32))
            tensor_plan.append((f"{p}.ffn_norm.weight", MXW_TENSOR_POST_ATTN_NORM, l, MXW_DTYPE_FP32))
            if use_sandwich:
                tensor_plan.append((f"{p}.post_operator_norm.weight", MXW_TENSOR_POST_OPERATOR_NORM, l, MXW_DTYPE_FP32))
                tensor_plan.append((f"{p}.post_ffn_norm.weight", MXW_TENSOR_POST_FFN_NORM, l, MXW_DTYPE_FP32))
            if lt_name == "conv":
                tensor_plan.extend([
                    (f"{p}.conv.in_proj.weight", MXW_TENSOR_CONV_IN_PROJ, l, default_quant_dtype),
                    (f"{p}.conv.conv.weight", MXW_TENSOR_CONV_WEIGHT, l, MXW_DTYPE_FP32),
                    (f"{p}.conv.out_proj.weight", MXW_TENSOR_CONV_OUT_PROJ, l, default_quant_dtype),
                ])
                if conv_bias:
                    tensor_plan.append((f"{p}.conv.conv.bias", MXW_TENSOR_CONV_BIAS, l, MXW_DTYPE_FP32))
            else:
                if has_qk_norm:
                    tensor_plan.extend([
                        (f"{p}.self_attn.q_norm.weight", MXW_TENSOR_Q_NORM, l, MXW_DTYPE_FP32),
                        (f"{p}.self_attn.k_norm.weight", MXW_TENSOR_K_NORM, l, MXW_DTYPE_FP32),
                    ])
                tensor_plan.extend([
                    (f"{p}.self_attn.q_proj.weight", MXW_TENSOR_Q_PROJ, l, default_quant_dtype),
                    (f"{p}.self_attn.k_proj.weight", MXW_TENSOR_K_PROJ, l, default_quant_dtype),
                    (f"{p}.self_attn.v_proj.weight", MXW_TENSOR_V_PROJ, l, default_quant_dtype),
                    (f"{p}.self_attn.o_proj.weight", MXW_TENSOR_O_PROJ, l, default_quant_dtype),
                ])
                if has_attn_gate:
                    tensor_plan.append((f"{p}.self_attn.gate_proj.weight", MXW_TENSOR_ATTN_GATE_PROJ, l, MXW_DTYPE_FP32))
            tensor_plan.extend([
                (f"{p}.feed_forward.w1.weight", MXW_TENSOR_GATE_PROJ, l, default_quant_dtype),
                (f"{p}.feed_forward.w3.weight", MXW_TENSOR_UP_PROJ, l, default_quant_dtype),
                (f"{p}.feed_forward.w2.weight", MXW_TENSOR_DOWN_PROJ, l, default_quant_dtype),
            ])
        tensor_plan.append(("model.embedding_norm.weight", MXW_TENSOR_FINAL_NORM, -1, MXW_DTYPE_FP32))
    else:
        format_version = MXW_FORMAT_VERSION
        arch_id = MXW_ARCH_QWEN3
        rope_theta = float(cfg["rope_theta"])
        rms_norm_eps = float(cfg["rms_norm_eps"])
        attn_bias = bool(cfg.get("attention_bias", False))
        has_qk_norm = reader.has_tensor("model.layers.0.self_attn.q_norm.weight")

        flags = 0
        if tied:
            flags |= MXW_FLAG_TIE_WORD_EMBEDDINGS
        if has_qk_norm:
            flags |= MXW_FLAG_QK_NORM
        if attn_bias:
            flags |= MXW_FLAG_ATTENTION_BIAS

        special = resolve_special_token_ids(model_dir, cfg, is_lfm3=False)
        bos_id = special["bos"]
        eos_id = special["eos"]
        pad_id = special["pad"]
        im_start_id = special["im_start"]
        im_end_id = special["im_end"]
        think_start_id = special["think_start"]
        think_end_id = special["think_end"]
        v2_ext_bytes = b"\x00" * 136

        for l in range(num_layers):
            p = f"model.layers.{l}"
            tensor_plan.extend([
                (f"{p}.input_layernorm.weight", MXW_TENSOR_INPUT_NORM, l, MXW_DTYPE_FP32),
                (f"{p}.post_attention_layernorm.weight", MXW_TENSOR_POST_ATTN_NORM, l, MXW_DTYPE_FP32),
                (f"{p}.self_attn.q_norm.weight", MXW_TENSOR_Q_NORM, l, MXW_DTYPE_FP32),
                (f"{p}.self_attn.k_norm.weight", MXW_TENSOR_K_NORM, l, MXW_DTYPE_FP32),
                (f"{p}.self_attn.q_proj.weight", MXW_TENSOR_Q_PROJ, l, default_quant_dtype),
                (f"{p}.self_attn.k_proj.weight", MXW_TENSOR_K_PROJ, l, default_quant_dtype),
                (f"{p}.self_attn.v_proj.weight", MXW_TENSOR_V_PROJ, l, default_quant_dtype),
                (f"{p}.self_attn.o_proj.weight", MXW_TENSOR_O_PROJ, l, default_quant_dtype),
                (f"{p}.mlp.gate_proj.weight", MXW_TENSOR_GATE_PROJ, l, default_quant_dtype),
                (f"{p}.mlp.up_proj.weight", MXW_TENSOR_UP_PROJ, l, default_quant_dtype),
                (f"{p}.mlp.down_proj.weight", MXW_TENSOR_DOWN_PROJ, l, default_quant_dtype),
            ])
        tensor_plan.append(("model.norm.weight", MXW_TENSOR_FINAL_NORM, -1, MXW_DTYPE_FP32))

    num_tensors = len(tensor_plan)
    tensor_table_offset = HEADER_STRUCT.size
    tensor_table_bytes = num_tensors * DESC_STRUCT.size
    data_start = align256(tensor_table_offset + tensor_table_bytes)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")

    descs: List[bytes] = []
    cur_offset = data_start

    with open(tmp_path, "wb") as out:
        # Reserve header + descriptor table + padding
        out.write(b"\x00" * data_start)

        for name, role, layer_idx, dtype in tensor_plan:
            w = reader.load_fp32(name)
            if role == MXW_TENSOR_CONV_WEIGHT and w.ndim == 3 and w.shape[1] == 1:
                w = w.reshape(w.shape[0], w.shape[2])
            if w.ndim == 1:
                ndim = 1
                rows = 1
                cols = int(w.shape[0])
            elif w.ndim == 2:
                ndim = 2
                rows = int(w.shape[0])
                cols = int(w.shape[1])
            else:
                raise ValueError(f"Unexpected rank {w.ndim} for {name}")

            assert cur_offset % MXW_ALIGNMENT == 0
            tensor_offset = cur_offset

            if dtype == MXW_DTYPE_FP32:
                raw = np.ascontiguousarray(w, dtype="<f4").tobytes()
                pad = align256(len(raw)) - len(raw)
                out.write(raw)
                if pad:
                    out.write(b"\x00" * pad)
                data_bytes = len(raw) + pad
                scales_offset = 0
                num_blocks = 0
            elif dtype in (MXW_DTYPE_Q4_S, MXW_DTYPE_Q4_S_F16):
                assert cols % MXW_Q4_BLOCK_SIZE == 0, f"{name}: cols={cols} not divisible by 32"
                qs_buf, sc_buf, num_blocks = quantize_q4_s(
                    w, scale_search=scale_search, fp16_scales=(dtype == MXW_DTYPE_Q4_S_F16)
                )
                out.write(qs_buf)
                out.write(sc_buf)
                scales_offset = len(qs_buf)
                data_bytes = len(qs_buf) + len(sc_buf)
            elif dtype in (MXW_DTYPE_Q8_S, MXW_DTYPE_Q8_S_F16):
                assert cols % MXW_Q4_BLOCK_SIZE == 0, f"{name}: cols={cols} not divisible by 32"
                qs_buf, sc_buf, num_blocks = quantize_q8_s(w, fp16_scales=(dtype == MXW_DTYPE_Q8_S_F16))
                out.write(qs_buf)
                out.write(sc_buf)
                scales_offset = len(qs_buf)
                data_bytes = len(qs_buf) + len(sc_buf)
            else:
                raise ValueError(f"Unsupported output dtype {dtype}")

            assert data_bytes % MXW_ALIGNMENT == 0
            assert scales_offset % MXW_ALIGNMENT == 0

            descs.append(DESC_STRUCT.pack(
                role,
                layer_idx,
                dtype,
                ndim,
                rows,
                cols,
                tensor_offset,
                data_bytes,
                scales_offset,
                num_blocks,
                0,
            ))
            cur_offset += data_bytes

        total_file_size = cur_offset
        header_bytes = HEADER_STRUCT.pack(
            MXW_MAGIC,
            format_version,
            arch_id,
            flags,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            max_pos,
            rope_theta,
            rms_norm_eps,
            bos_id,
            eos_id,
            pad_id,
            im_start_id,
            im_end_id,
            think_start_id,
            think_end_id,
            default_quant_dtype,
            num_tensors,
            HEADER_STRUCT.size,
            tensor_table_offset,
            data_start,
            total_file_size,
            v2_ext_bytes,
        )

        out.seek(0)
        out.write(header_bytes)
        for d in descs:
            out.write(d)

    os.replace(tmp_path, output_path)
    print(
        f"Exported {model_dir} -> {output_path} | dtype={quant_dtype_name} | "
        f"embed_dtype={embed_dtype_name or quant_dtype_name} | "
        f"scale_search={scale_search} | "
        f"tensors={num_tensors} | size={total_file_size:,} B ({total_file_size / (1024*1024):.2f} MiB)"
    )


GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q4_0 = 2
GGML_TYPE_Q6_K = 14


class GGUFReader:
    """Minimal zero-dependency GGUF v3 reader (stdlib + numpy)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.kv: Dict[str, object] = {}
        self.tensors: Dict[str, Tuple[List[int], int, int]] = {}  # name -> (ne, ggml_type, offset)
        self.data_offset: int = 0
        self._parse_header()

    @staticmethod
    def _read_str(f) -> str:
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", errors="replace")

    @classmethod
    def _read_val(cls, f, vt: int):
        if vt == 0:
            return struct.unpack("<B", f.read(1))[0]
        if vt == 1:
            return struct.unpack("<b", f.read(1))[0]
        if vt == 2:
            return struct.unpack("<H", f.read(2))[0]
        if vt == 3:
            return struct.unpack("<h", f.read(2))[0]
        if vt == 4:
            return struct.unpack("<I", f.read(4))[0]
        if vt == 5:
            return struct.unpack("<i", f.read(4))[0]
        if vt == 6:
            return struct.unpack("<f", f.read(4))[0]
        if vt == 7:
            return bool(struct.unpack("<B", f.read(1))[0])
        if vt == 8:
            return cls._read_str(f)
        if vt == 9:
            et, cnt = struct.unpack("<IQ", f.read(12))
            return [cls._read_val(f, et) for _ in range(cnt)]
        if vt == 10:
            return struct.unpack("<Q", f.read(8))[0]
        if vt == 11:
            return struct.unpack("<q", f.read(8))[0]
        if vt == 12:
            return struct.unpack("<d", f.read(8))[0]
        raise ValueError(f"Unsupported GGUF metadata value type: {vt}")

    def _parse_header(self) -> None:
        with open(self.path, "rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                raise ValueError(f"Invalid GGUF magic {magic!r} in {self.path}")
            version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
            if version not in (2, 3):
                raise ValueError(f"Unsupported GGUF version {version}")
            for _ in range(n_kv):
                k = self._read_str(f)
                vt = struct.unpack("<I", f.read(4))[0]
                v = self._read_val(f, vt)
                if not k.startswith(("tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.ggml.token_type")):
                    self.kv[k] = v
            for _ in range(n_tensors):
                name = self._read_str(f)
                nd = struct.unpack("<I", f.read(4))[0]
                ne = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
                tt = struct.unpack("<I", f.read(4))[0]
                off = struct.unpack("<Q", f.read(8))[0]
                self.tensors[name] = (ne, tt, off)
            alignment = int(self.kv.get("general.alignment", 32))
            pos = f.tell()
            self.data_offset = (pos + alignment - 1) & ~(alignment - 1)

    def has_tensor(self, name: str) -> bool:
        return name in self.tensors

    def tensor_info(self, name: str) -> Tuple[List[int], int, int]:
        return self.tensors[name]

    def read_raw(self, name: str, nbytes: int) -> bytes:
        _, _, off = self.tensors[name]
        with open(self.path, "rb") as f:
            f.seek(self.data_offset + off)
            raw = f.read(nbytes)
        if len(raw) != nbytes:
            raise EOFError(f"Short read for GGUF tensor {name}: got {len(raw)}, expected {nbytes}")
        return raw


def unpack_q4_0_blocks(raw: bytes, num_blocks: int) -> Tuple[np.ndarray, np.ndarray]:
    """Unpack ggml Q4_0 raw bytes (18B/block: fp16 d + uint8 qs[16]) into (q[num_blocks, 32] uint8, scales[num_blocks] fp32)."""
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(num_blocks, 18)
    scales = arr[:, :2].copy().view("<f2").reshape(num_blocks).astype(np.float32)
    qs = arr[:, 2:]  # [num_blocks, 16]
    q = np.empty((num_blocks, 32), dtype=np.uint8)
    q[:, :16] = qs & np.uint8(0x0F)
    q[:, 16:] = qs >> np.uint8(4)
    return q, scales


def repack_q4_0_to_q4_s(raw: bytes, rows: int, cols: int, fp16_scales: bool = False) -> Tuple[bytes, bytes, int]:
    """Lossless repack of ggml Q4_0 -> MXW Q4_S / Q4_S_F16 split-stream (zero re-quantization)."""
    assert cols % MXW_Q4_BLOCK_SIZE == 0
    num_blocks = rows * (cols // MXW_Q4_BLOCK_SIZE)
    q_u8, scales = unpack_q4_0_blocks(raw, num_blocks)
    q = q_u8.astype(np.uint32)

    qs = np.zeros((num_blocks, MXW_Q4_WORDS_PER_BLOCK), dtype="<u4")
    for wi in range(MXW_Q4_WORDS_PER_BLOCK):
        base = wi * 8
        word = np.zeros(num_blocks, dtype=np.uint32)
        for ni in range(8):
            word |= q[:, base + ni] << np.uint32(ni * 4)
        qs[:, wi] = word

    qs_raw = qs.tobytes()
    sc_raw = scales.astype("<f2").tobytes() if fp16_scales else scales.astype("<f4").tobytes()
    qs_pad = align256(len(qs_raw)) - len(qs_raw)
    sc_pad = align256(len(sc_raw)) - len(sc_raw)
    return qs_raw + (b"\x00" * qs_pad), sc_raw + (b"\x00" * sc_pad), num_blocks


def dequantize_q4_0(raw: bytes, rows: int, cols: int) -> np.ndarray:
    """Exact ggml Q4_0 -> FP32 dequantization."""
    assert cols % MXW_Q4_BLOCK_SIZE == 0
    num_blocks = rows * (cols // MXW_Q4_BLOCK_SIZE)
    q_u8, scales = unpack_q4_0_blocks(raw, num_blocks)
    out = (q_u8.astype(np.float32) - np.float32(8.0)) * scales[:, None]
    return out.reshape(rows, cols)


def dequantize_q6_k(raw: bytes, rows: int, cols: int) -> np.ndarray:
    """Exact ggml Q6_K (256-elem superblocks, 210B/block) -> FP32 dequantization."""
    assert cols % 256 == 0, f"Q6_K cols ({cols}) must be divisible by 256"
    blocks_per_row = cols // 256
    total_blocks = rows * blocks_per_row
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(total_blocks, 210)

    out = np.empty((total_blocks, 256), dtype=np.float32)
    chunk = 16384
    for s in range(0, total_blocks, chunk):
        e = min(s + chunk, total_blocks)
        blk = arr[s:e]
        ql = blk[:, 0:128]
        qh = blk[:, 128:192]
        sc = blk[:, 192:208].view(np.int8).astype(np.float32)
        d = blk[:, 208:210].copy().view("<f2").reshape(-1, 1).astype(np.float32)

        for half in range(2):
            ql_h = ql[:, half * 64 : (half + 1) * 64]
            qh_h = qh[:, half * 32 : (half + 1) * 32]
            sc_h = sc[:, half * 8 : (half + 1) * 8]

            q1 = ((ql_h[:, 0:32] & 0x0F) | (((qh_h >> 0) & 3) << 4)).astype(np.int16) - 32
            q2 = ((ql_h[:, 32:64] & 0x0F) | (((qh_h >> 2) & 3) << 4)).astype(np.int16) - 32
            q3 = ((ql_h[:, 0:32] >> 4) | (((qh_h >> 4) & 3) << 4)).astype(np.int16) - 32
            q4 = ((ql_h[:, 32:64] >> 4) | (((qh_h >> 6) & 3) << 4)).astype(np.int16) - 32

            base = half * 128
            out[s:e, base + 0 : base + 16] = d * sc_h[:, 0:1] * q1[:, 0:16]
            out[s:e, base + 16 : base + 32] = d * sc_h[:, 1:2] * q1[:, 16:32]
            out[s:e, base + 32 : base + 48] = d * sc_h[:, 2:3] * q2[:, 0:16]
            out[s:e, base + 48 : base + 64] = d * sc_h[:, 3:4] * q2[:, 16:32]
            out[s:e, base + 64 : base + 80] = d * sc_h[:, 4:5] * q3[:, 0:16]
            out[s:e, base + 80 : base + 96] = d * sc_h[:, 5:6] * q3[:, 16:32]
            out[s:e, base + 96 : base + 112] = d * sc_h[:, 6:7] * q4[:, 0:16]
            out[s:e, base + 112 : base + 128] = d * sc_h[:, 7:8] * q4[:, 16:32]

    return out.reshape(rows, cols)


def export_lfm3_from_gguf(
    gguf_path: Path,
    config_path: Path,
    output_path: Path,
    embed_dtype_name: str | None = None,
    fp16_scales: bool = False,
) -> None:
    """Lossless import of LFM3 QAD-Q4_0 GGUF into .mxw v2 format."""
    if config_path.is_dir():
        model_dir = config_path
        config_file = config_path / "config.json"
    else:
        config_file = config_path
        model_dir = config_path.parent

    cfg = json.loads(config_file.read_text(encoding="utf-8"))
    assert str(cfg.get("model_type", "")).lower() == "lfm3", (
        f"--from-gguf currently supports model_type=='lfm3', got {cfg.get('model_type')!r}"
    )

    gguf = GGUFReader(gguf_path)

    dtype_map = {
        "fp32": MXW_DTYPE_FP32,
        "q4_s": MXW_DTYPE_Q4_S,
        "q8_s": MXW_DTYPE_Q8_S,
        "q4_s_f16": MXW_DTYPE_Q4_S_F16,
        "q8_s_f16": MXW_DTYPE_Q8_S_F16,
    }
    q4_out_dtype = MXW_DTYPE_Q4_S_F16 if fp16_scales else MXW_DTYPE_Q4_S
    if embed_dtype_name is None:
        embed_dtype_name = "q8_s_f16" if fp16_scales else "q8_s"
    embed_dtype = dtype_map[embed_dtype_name]

    vocab_size = int(cfg["vocab_size"])
    hidden_size = int(cfg["hidden_size"])
    intermediate_size = int(cfg["intermediate_size"])
    num_layers = int(cfg["num_hidden_layers"])
    num_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg.get("head_dim", hidden_size // num_heads))
    max_pos = int(cfg["max_position_embeddings"])
    tied = bool(cfg.get("tie_word_embeddings", True))
    rms_norm_eps = float(cfg.get("norm_eps", cfg.get("rms_norm_eps", 1e-5)))

    rope_params = cfg["rope_parameters"]
    full_rp = rope_params["full_attention"]
    swa_rp = rope_params["sliding_attention"]
    rope_theta_global = float(full_rp["rope_theta"])
    rope_theta_local = float(swa_rp["rope_theta"])
    partial_global = float(full_rp.get("partial_rotary_factor", 1.0))
    partial_local = float(swa_rp.get("partial_rotary_factor", 1.0))
    sliding_window = int(cfg.get("sliding_window", 256))
    conv_kernel = int(cfg.get("conv_L_cache", 7))
    use_sandwich = bool(cfg.get("use_sandwich_norm", True))
    conv_bias = bool(cfg.get("conv_bias", False))
    layer_types_str = cfg["layer_types"]
    assert len(layer_types_str) == num_layers

    # Sanity check rope_freqs.weight if present in GGUF
    if gguf.has_tensor("rope_freqs.weight"):
        ne_rf, tt_rf, _ = gguf.tensor_info("rope_freqs.weight")
        assert tt_rf == GGML_TYPE_F32 and ne_rf == [head_dim // 2]
        rf_vals = np.frombuffer(gguf.read_raw("rope_freqs.weight", (head_dim // 2) * 4), dtype="<f4")
        rope_angles = int(partial_global * head_dim) // 2
        # In llama.cpp, rope_freqs.weight stores multiplicative freq factors (1.0 for active, >=1e9/inf or 0 for disabled)
        print(
            f"[GGUF check] rope_freqs.weight shape={ne_rf}: "
            f"first4={rf_vals[:4].tolist()} idx31={float(rf_vals[31]):.6g} "
            f"idx32={float(rf_vals[32]):.6g} last={float(rf_vals[-1]):.6g} "
            f"(expected active angles={rope_angles}; not exported as tensor)"
        )

    lt_map = {
        "full_attention": MXW_LAYER_FULL_ATTENTION,
        "sliding_attention": MXW_LAYER_SLIDING_ATTENTION,
        "conv": MXW_LAYER_CONV,
    }
    lt_bytes = bytearray(MXW_MAX_LAYERS)
    first_attn_idx = None
    for l, lt_name in enumerate(layer_types_str):
        lt_code = lt_map[lt_name]
        lt_bytes[l] = lt_code
        if first_attn_idx is None and lt_code != MXW_LAYER_CONV:
            first_attn_idx = l

    has_qk_norm = (
        first_attn_idx is not None and gguf.has_tensor(f"blk.{first_attn_idx}.attn_q_norm.weight")
    )
    has_attn_gate = (
        first_attn_idx is not None and gguf.has_tensor(f"blk.{first_attn_idx}.attn_gate.weight")
    )

    flags = MXW_FLAG_ZERO_TAIL_ROPE
    if tied:
        flags |= MXW_FLAG_TIE_WORD_EMBEDDINGS
    if has_qk_norm:
        flags |= MXW_FLAG_QK_NORM
    if use_sandwich:
        flags |= MXW_FLAG_SANDWICH_NORM
    if has_attn_gate:
        flags |= MXW_FLAG_ATTN_GATE
    if conv_bias:
        flags |= MXW_FLAG_CONV_BIAS

    special = resolve_special_token_ids(model_dir, cfg, is_lfm3=True)
    bos_id = special["bos"]
    eos_id = special["eos"]
    pad_id = special["pad"]
    im_start_id = special["im_start"]
    im_end_id = special["im_end"]
    think_start_id = special["think_start"]
    think_end_id = special["think_end"]

    v2_ext_bytes = V2_EXT_STRUCT.pack(
        sliding_window,
        conv_kernel,
        rope_theta_local,
        rope_theta_global,
        partial_global,
        partial_local,
        0,
        bytes(lt_bytes),
        b"\x00" * 44,
    )

    # Plan: (gguf_name, role, layer_idx, out_dtype, exp_rows, exp_cols, exp_ndim)
    q_dim = num_heads * head_dim
    kv_dim = num_kv_heads * head_dim
    tensor_plan: List[Tuple[str, int, int, int, int, int, int]] = [
        ("token_embd.weight", MXW_TENSOR_EMBED_TOKENS, -1, embed_dtype, vocab_size, hidden_size, 2),
    ]
    for l, lt_name in enumerate(layer_types_str):
        p = f"blk.{l}"
        tensor_plan.append((f"{p}.attn_norm.weight", MXW_TENSOR_INPUT_NORM, l, MXW_DTYPE_FP32, 1, hidden_size, 1))
        tensor_plan.append((f"{p}.ffn_norm.weight", MXW_TENSOR_POST_ATTN_NORM, l, MXW_DTYPE_FP32, 1, hidden_size, 1))
        if use_sandwich:
            tensor_plan.append((f"{p}.post_attention_norm.weight", MXW_TENSOR_POST_OPERATOR_NORM, l, MXW_DTYPE_FP32, 1, hidden_size, 1))
            tensor_plan.append((f"{p}.post_ffw_norm.weight", MXW_TENSOR_POST_FFN_NORM, l, MXW_DTYPE_FP32, 1, hidden_size, 1))
        if lt_name == "conv":
            tensor_plan.extend([
                (f"{p}.shortconv.in_proj.weight", MXW_TENSOR_CONV_IN_PROJ, l, q4_out_dtype, 3 * hidden_size, hidden_size, 2),
                (f"{p}.shortconv.conv.weight", MXW_TENSOR_CONV_WEIGHT, l, MXW_DTYPE_FP32, hidden_size, conv_kernel, 2),
                (f"{p}.shortconv.out_proj.weight", MXW_TENSOR_CONV_OUT_PROJ, l, q4_out_dtype, hidden_size, hidden_size, 2),
            ])
        else:
            if has_qk_norm:
                tensor_plan.extend([
                    (f"{p}.attn_q_norm.weight", MXW_TENSOR_Q_NORM, l, MXW_DTYPE_FP32, 1, head_dim, 1),
                    (f"{p}.attn_k_norm.weight", MXW_TENSOR_K_NORM, l, MXW_DTYPE_FP32, 1, head_dim, 1),
                ])
            tensor_plan.extend([
                (f"{p}.attn_q.weight", MXW_TENSOR_Q_PROJ, l, q4_out_dtype, q_dim, hidden_size, 2),
                (f"{p}.attn_k.weight", MXW_TENSOR_K_PROJ, l, q4_out_dtype, kv_dim, hidden_size, 2),
                (f"{p}.attn_v.weight", MXW_TENSOR_V_PROJ, l, q4_out_dtype, kv_dim, hidden_size, 2),
                (f"{p}.attn_output.weight", MXW_TENSOR_O_PROJ, l, q4_out_dtype, hidden_size, q_dim, 2),
            ])
            if has_attn_gate:
                tensor_plan.append((f"{p}.attn_gate.weight", MXW_TENSOR_ATTN_GATE_PROJ, l, MXW_DTYPE_FP32, num_heads, hidden_size, 2))
        tensor_plan.extend([
            (f"{p}.ffn_gate.weight", MXW_TENSOR_GATE_PROJ, l, q4_out_dtype, intermediate_size, hidden_size, 2),
            (f"{p}.ffn_up.weight", MXW_TENSOR_UP_PROJ, l, q4_out_dtype, intermediate_size, hidden_size, 2),
            (f"{p}.ffn_down.weight", MXW_TENSOR_DOWN_PROJ, l, q4_out_dtype, hidden_size, intermediate_size, 2),
        ])
    tensor_plan.append(("output_norm.weight", MXW_TENSOR_FINAL_NORM, -1, MXW_DTYPE_FP32, 1, hidden_size, 1))

    # Optional safetensors reference for sanity checks (Q6_K embedding cosine + conv weight correlation)
    ref_reader = SafeTensorsReader(model_dir) if (model_dir / "model.safetensors").exists() else None

    num_tensors = len(tensor_plan)
    tensor_table_offset = HEADER_STRUCT.size
    tensor_table_bytes = num_tensors * DESC_STRUCT.size
    data_start = align256(tensor_table_offset + tensor_table_bytes)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")

    descs: List[bytes] = []
    cur_offset = data_start
    repacked_q4_count = 0
    dequant_gate_count = 0
    copied_f32_count = 0

    with open(tmp_path, "wb") as out:
        out.write(b"\x00" * data_start)

        for gname, role, layer_idx, out_dtype, exp_rows, exp_cols, exp_ndim in tensor_plan:
            ne, ggml_type, _ = gguf.tensor_info(gname)
            # GGUF ne is [cols] for 1D or [cols, rows] for 2D (innermost dimension first)
            if exp_ndim == 1:
                assert len(ne) == 1 and ne[0] == exp_cols, f"{gname}: ne={ne}, expected [{exp_cols}]"
            else:
                assert len(ne) == 2 and ne[0] == exp_cols and ne[1] == exp_rows, (
                    f"{gname}: ne={ne}, expected [{exp_cols}, {exp_rows}]"
                )

            assert cur_offset % MXW_ALIGNMENT == 0
            tensor_offset = cur_offset

            if ggml_type == GGML_TYPE_Q4_0 and out_dtype in (MXW_DTYPE_Q4_S, MXW_DTYPE_Q4_S_F16):
                # Lossless Q4_0 -> Q4_S / Q4_S_F16 repack (no re-quantization!)
                num_blocks = exp_rows * (exp_cols // MXW_Q4_BLOCK_SIZE)
                raw = gguf.read_raw(gname, num_blocks * 18)
                qs_buf, sc_buf, num_blocks = repack_q4_0_to_q4_s(
                    raw, exp_rows, exp_cols, fp16_scales=(out_dtype == MXW_DTYPE_Q4_S_F16)
                )
                out.write(qs_buf)
                out.write(sc_buf)
                scales_offset = len(qs_buf)
                data_bytes = len(qs_buf) + len(sc_buf)
                repacked_q4_count += 1
            elif ggml_type == GGML_TYPE_Q4_0 and out_dtype == MXW_DTYPE_FP32:
                # Exact Q4_0 -> FP32 (used for attn_gate)
                num_blocks = exp_rows * (exp_cols // MXW_Q4_BLOCK_SIZE)
                raw = gguf.read_raw(gname, num_blocks * 18)
                w = dequantize_q4_0(raw, exp_rows, exp_cols)
                raw_f32 = np.ascontiguousarray(w, dtype="<f4").tobytes()
                pad = align256(len(raw_f32)) - len(raw_f32)
                out.write(raw_f32)
                if pad:
                    out.write(b"\x00" * pad)
                data_bytes = len(raw_f32) + pad
                scales_offset = 0
                num_blocks = 0
                dequant_gate_count += 1
            elif ggml_type == GGML_TYPE_Q6_K:
                # Exact Q6_K -> FP32 -> Q8_S (or FP32/Q4_S)
                num_super = exp_rows * (exp_cols // 256)
                raw = gguf.read_raw(gname, num_super * 210)
                w = dequantize_q6_k(raw, exp_rows, exp_cols)
                if ref_reader is not None and role == MXW_TENSOR_EMBED_TOKENS:
                    w_ref = ref_reader.load_fp32("model.embed_tokens.weight")
                    # Compute global cosine similarity in float64 over chunks
                    dot_acc = 0.0
                    n1_acc = 0.0
                    n2_acc = 0.0
                    for rs in range(0, exp_rows, 8192):
                        re = min(rs + 8192, exp_rows)
                        a = w[rs:re].astype(np.float64)
                        b = w_ref[rs:re].astype(np.float64)
                        dot_acc += float(np.sum(a * b))
                        n1_acc += float(np.sum(a * a))
                        n2_acc += float(np.sum(b * b))
                    cos_sim = dot_acc / (np.sqrt(n1_acc) * np.sqrt(n2_acc))
                    print(f"[GGUF sanity] Q6_K token_embd vs safetensors BF16 cosine_sim = {cos_sim:.6f}")
                    assert cos_sim > 0.995, f"Q6_K dequantization cosine_sim too low: {cos_sim:.6f}"
                    del w_ref
                if out_dtype in (MXW_DTYPE_Q8_S, MXW_DTYPE_Q8_S_F16):
                    qs_buf, sc_buf, num_blocks = quantize_q8_s(w, fp16_scales=(out_dtype == MXW_DTYPE_Q8_S_F16))
                    out.write(qs_buf)
                    out.write(sc_buf)
                    scales_offset = len(qs_buf)
                    data_bytes = len(qs_buf) + len(sc_buf)
                elif out_dtype in (MXW_DTYPE_Q4_S, MXW_DTYPE_Q4_S_F16):
                    qs_buf, sc_buf, num_blocks = quantize_q4_s(w, fp16_scales=(out_dtype == MXW_DTYPE_Q4_S_F16))
                    out.write(qs_buf)
                    out.write(sc_buf)
                    scales_offset = len(qs_buf)
                    data_bytes = len(qs_buf) + len(sc_buf)
                else:
                    raw_f32 = np.ascontiguousarray(w, dtype="<f4").tobytes()
                    pad = align256(len(raw_f32)) - len(raw_f32)
                    out.write(raw_f32)
                    if pad:
                        out.write(b"\x00" * pad)
                    data_bytes = len(raw_f32) + pad
                    scales_offset = 0
                    num_blocks = 0
                del w
            elif ggml_type == GGML_TYPE_F32 and out_dtype == MXW_DTYPE_FP32:
                n_elems = exp_rows * exp_cols
                raw_f32 = gguf.read_raw(gname, n_elems * 4)
                if ref_reader is not None and role == MXW_TENSOR_CONV_WEIGHT and layer_idx == 0:
                    w_g = np.frombuffer(raw_f32, dtype="<f4").reshape(exp_rows, exp_cols)
                    w_s = ref_reader.load_fp32("model.layers.0.conv.conv.weight").reshape(exp_rows, exp_cols)
                    max_abs = float(np.max(np.abs(w_g - w_s)))
                    corr = float(np.corrcoef(w_g.ravel(), w_s.ravel())[0, 1])
                    print(
                        f"[GGUF sanity] blk.0.shortconv.conv.weight vs safetensors: "
                        f"corr={corr:.6f}, max_abs={max_abs:.6f}"
                    )
                    assert corr > 0.99, f"ShortConv weight correlation too low (possible transpose bug): {corr:.6f}"
                pad = align256(len(raw_f32)) - len(raw_f32)
                out.write(raw_f32)
                if pad:
                    out.write(b"\x00" * pad)
                data_bytes = len(raw_f32) + pad
                scales_offset = 0
                num_blocks = 0
                copied_f32_count += 1
            else:
                raise ValueError(
                    f"Unsupported GGUF->MXW conversion for {gname}: ggml_type={ggml_type}, out_dtype={out_dtype}"
                )

            assert data_bytes % MXW_ALIGNMENT == 0
            assert scales_offset % MXW_ALIGNMENT == 0

            descs.append(DESC_STRUCT.pack(
                role,
                layer_idx,
                out_dtype,
                exp_ndim,
                exp_rows,
                exp_cols,
                tensor_offset,
                data_bytes,
                scales_offset,
                num_blocks,
                0,
            ))
            cur_offset += data_bytes

        total_file_size = cur_offset
        header_bytes = HEADER_STRUCT.pack(
            MXW_MAGIC,
            MXW_FORMAT_VERSION_V2,
            MXW_ARCH_LFM3,
            flags,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            max_pos,
            rope_theta_global,
            rms_norm_eps,
            bos_id,
            eos_id,
            pad_id,
            im_start_id,
            im_end_id,
            think_start_id,
            think_end_id,
            q4_out_dtype,
            num_tensors,
            HEADER_STRUCT.size,
            tensor_table_offset,
            data_start,
            total_file_size,
            v2_ext_bytes,
        )

        out.seek(0)
        out.write(header_bytes)
        for d in descs:
            out.write(d)

    os.replace(tmp_path, output_path)
    print(
        f"Imported GGUF {gguf_path} -> {output_path} | "
        f"repacked_q4={repacked_q4_count} dequant_gate={dequant_gate_count} copied_f32={copied_f32_count} "
        f"embed={embed_dtype_name} | tensors={num_tensors} | "
        f"size={total_file_size:,} B ({total_file_size / (1024*1024):.2f} MiB)"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Export Qwen3/LFM3 safetensors or LFM3 QAD GGUF to .mxw format")
    parser.add_argument("--model-dir", type=Path, default=None, help="Directory with config.json and model.safetensors")
    parser.add_argument("--from-gguf", type=Path, default=None, help="Import directly from LFM3 QAD-Q4_0 GGUF file (lossless Q4_0->Q4_S repack)")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.json (or model dir containing config.json) for --from-gguf")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output .mxw file path")
    parser.add_argument("--dtype", choices=["q4_s", "fp32", "q8_s", "q4_s_f16", "q8_s_f16"], default="q4_s", help="Quantization dtype for linears/embeddings (safetensors export)")
    parser.add_argument("--embed-dtype", choices=["q4_s", "fp32", "q8_s", "q4_s_f16", "q8_s_f16"], default=None, help="Override dtype for embed_tokens / lm_head (default: q8_s/q8_s_f16 for q4 exports)")
    parser.add_argument("--fp16-scales", action="store_true", help="Store Q4_S/Q8_S block scales as IEEE-754 FP16 (Q4_S_F16 / Q8_S_F16)")
    parser.add_argument("--scale-search", action="store_true", help="Enable opt-in 1D MSE scale search for Q4_S (default: off, use raw signed ext/-8.0)")
    args = parser.parse_args()

    if args.from_gguf is not None:
        cfg_path = args.config or args.model_dir
        if cfg_path is None:
            parser.error("--from-gguf requires --config <dir/config.json> (or --model-dir)")
        export_lfm3_from_gguf(args.from_gguf, cfg_path, args.output, args.embed_dtype, fp16_scales=args.fp16_scales)
    else:
        if args.model_dir is None:
            parser.error("--model-dir is required unless --from-gguf is specified")
        dtype = args.dtype
        embed_dtype = args.embed_dtype
        if args.fp16_scales:
            if dtype == "q4_s":
                dtype = "q4_s_f16"
            elif dtype == "q8_s":
                dtype = "q8_s_f16"
            if embed_dtype == "q4_s":
                embed_dtype = "q4_s_f16"
            elif embed_dtype == "q8_s":
                embed_dtype = "q8_s_f16"
        export_model(args.model_dir, args.output, dtype, embed_dtype, scale_search=args.scale_search)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
