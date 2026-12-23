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


def quantize_q4_s(w: np.ndarray, scale_search: bool = False) -> Tuple[bytes, bytes, int]:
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
    sc_raw = scales.astype("<f4").tobytes()
    qs_pad = align256(len(qs_raw)) - len(qs_raw)
    sc_pad = align256(len(sc_raw)) - len(sc_raw)
    return qs_raw + (b"\x00" * qs_pad), sc_raw + (b"\x00" * sc_pad), num_blocks


def quantize_q8_s(w: np.ndarray) -> Tuple[bytes, bytes, int]:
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
    sc_raw = scales.astype("<f4").tobytes()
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
    }
    default_quant_dtype = dtype_map[quant_dtype_name]
    if embed_dtype_name is None:
        embed_dtype_name = "q8_s" if quant_dtype_name == "q4_s" else quant_dtype_name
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

        bos_id = int(cfg.get("bos_token_id", 124894))
        eos_id = int(cfg.get("eos_token_id", 124900))
        pad_id = int(cfg.get("pad_token_id", 124893))
        im_start_id = 124899
        im_end_id = 124900
        think_start_id = 124901
        think_end_id = 124902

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

        bos_id = int(cfg.get("bos_token_id", 151643))
        eos_id = int(cfg.get("eos_token_id", 151645))
        pad_id = 151643
        im_start_id = 151644
        im_end_id = 151645
        think_start_id = 151667
        think_end_id = 151668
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
            elif dtype == MXW_DTYPE_Q4_S:
                assert cols % MXW_Q4_BLOCK_SIZE == 0, f"{name}: cols={cols} not divisible by 32"
                qs_buf, sc_buf, num_blocks = quantize_q4_s(w, scale_search=scale_search)
                out.write(qs_buf)
                out.write(sc_buf)
                scales_offset = len(qs_buf)
                data_bytes = len(qs_buf) + len(sc_buf)
            elif dtype == MXW_DTYPE_Q8_S:
                assert cols % MXW_Q4_BLOCK_SIZE == 0, f"{name}: cols={cols} not divisible by 32"
                qs_buf, sc_buf, num_blocks = quantize_q8_s(w)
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


def main() -> int:
    parser = argparse.ArgumentParser(description="Export Qwen3 safetensors to .mxw v1 format")
    parser.add_argument("--model-dir", type=Path, required=True, help="Directory with config.json and model.safetensors")
    parser.add_argument("--output", type=Path, required=True, help="Output .mxw file path")
    parser.add_argument("--dtype", choices=["q4_s", "fp32", "q8_s"], default="q4_s", help="Quantization dtype for linears/embeddings")
    parser.add_argument("--embed-dtype", choices=["q4_s", "fp32", "q8_s"], default=None, help="Override dtype for embed_tokens / lm_head (default: q8_s for q4_s exports, else matches --dtype)")
    parser.add_argument("--scale-search", action="store_true", help="Enable opt-in 1D MSE scale search for Q4_S (default: off, use raw signed ext/-8.0)")
    args = parser.parse_args()

    export_model(args.model_dir, args.output, args.dtype, args.embed_dtype, scale_search=args.scale_search)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
