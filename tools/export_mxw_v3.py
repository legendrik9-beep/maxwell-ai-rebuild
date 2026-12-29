#!/usr/bin/env python3
"""Export Qwen/Qwen3.5-4B to .mxw v3 mixed-precision binary (<= 1,721.00 MiB).

Strictly layer-streaming (Peak-RAM < 2.0 GiB), using imatrix-weighted quantization:
  - embed_tokens (tied): MXW_DTYPE_TIERED_VOCAB (32,768 Q5_K32 + 215,552 NF3_K32 norm-preserving)
  - 8x Full-Attention:
      k_proj, v_proj         -> Q5_S32_F16 (5.50 bpw)
      q_proj, o_proj         -> Q4_K32     (4.25 bpw)  [q_proj deinterleaved from [16,2,256,2560]]
      attn_gate_proj         -> IQ3_300    (3.00 bpw)  [deinterleaved from q_proj]
  - 24x Gated DeltaNet:
      in_proj_ba [64, 2560]  -> FP16       (16.0 bpw)  [merged [in_proj_b; in_proj_a]]
      in_proj_qkv, out_proj  -> Q4_K32     (4.25 bpw)
      in_proj_z              -> IQ3_300    (3.00 bpw)
  - 32x SwiGLU-FFN:
      gate_proj, up_proj     -> IQ3_300    (3.00 bpw)
      down_proj (L2..L29)    -> IQ3_300    (3.00 bpw)
      down_proj (L0,1,30,31) -> Q4_K32     (4.25 bpw)
  - All norms, conv1d, A_log, dt_bias -> FP32
"""

from __future__ import annotations

import argparse
import json
import struct
import time
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from qwen35_common import SafeTensorsReader, bytes_to_unicode

MXW_MAGIC = 0x3157584D
MXW_FORMAT_VERSION_V3 = 3
MXW_ARCH_QWEN3_5 = 3
MXW_ALIGNMENT = 256

MXW_FLAG_TIE_WORD_EMBEDDINGS = 1 << 0
MXW_FLAG_QK_NORM = 1 << 1
MXW_FLAG_ZERO_CENTERED_RMSNORM = 1 << 7
MXW_FLAG_ELEMWISE_ATTN_GATE = 1 << 8
MXW_FLAG_SPLIT_HALF_PARTIAL_ROPE = 1 << 9

MXW_LAYER_FULL_ATTENTION = 0
MXW_LAYER_GATED_DELTANET = 3

MXW_DTYPE_FP32 = 0
MXW_DTYPE_FP16 = 6
MXW_DTYPE_IQ3_300 = 7
MXW_DTYPE_NF3_K32 = 8
MXW_DTYPE_Q4_K32 = 9
MXW_DTYPE_Q5_K32 = 10
MXW_DTYPE_Q5_S32_F16 = 11
MXW_DTYPE_TIERED_VOCAB = 12

MXW_TENSOR_EMBED_TOKENS = 0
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
MXW_TENSOR_ATTN_GATE_PROJ = 32
MXW_TENSOR_SSM_IN_QKV = 40
MXW_TENSOR_SSM_IN_Z = 41
MXW_TENSOR_SSM_IN_BA = 42
MXW_TENSOR_SSM_CONV1D = 43
MXW_TENSOR_SSM_A_LOG = 45
MXW_TENSOR_SSM_DT_BIAS = 46
MXW_TENSOR_SSM_NORM = 47
MXW_TENSOR_SSM_OUT_PROJ = 48

NF3_LUT = np.array([-1.0, -0.6244, -0.3588, -0.1158, 0.1158, 0.3588, 0.6244, 1.0], dtype=np.float32)
NF3_MIDS = (NF3_LUT[:-1] + NF3_LUT[1:]) * 0.5


def align256(n: int) -> int:
    return (n + 255) & ~255


def pad256(b: bytes) -> bytes:
    rem = len(b) & 255
    return b if rem == 0 else b + b"\x00" * (256 - rem)


def pack_k32_scales(scales_4: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pack [num_sb, 4] non-negative FP32 sub-block scales into uint32 kscale[num_sb].

    Returns (kscale_u32 [num_sb], effective_scales_f32 [num_sb, 4]).
    """
    s = np.maximum(scales_4.astype(np.float32, copy=False), 0.0)
    d_max = np.max(s, axis=1)
    d_f16 = np.clip(d_max, 0.0, 65504.0).astype(np.float16)
    d_bits = d_f16.view(np.uint16).astype(np.uint32)
    d_val = d_f16.astype(np.float32)

    nonzero = d_val > 0.0
    m = np.zeros_like(s, dtype=np.uint32)
    if np.any(nonzero):
        ratio = np.zeros_like(s)
        ratio[nonzero] = s[nonzero] / d_val[nonzero, None]
        m[nonzero] = np.clip(np.rint(ratio[nonzero] * 16.0) - 1.0, 0.0, 15.0).astype(np.uint32)

    kscale = (
        d_bits
        | (m[:, 0] << 16)
        | (m[:, 1] << 20)
        | (m[:, 2] << 24)
        | (m[:, 3] << 28)
    )
    s_eff = np.where(nonzero[:, None], d_val[:, None] * ((m.astype(np.float32) + 1.0) / 16.0), 0.0)
    return kscale.astype("<u4"), s_eff.astype(np.float32)


def pack_nibbles_q4s(q_u8: np.ndarray) -> np.ndarray:
    """Pack [..., 32] uint8 values (0..15) into [..., 4] uint32 in Q4_S layout."""
    q = q_u8.reshape(-1, 4, 8).astype(np.uint32)
    words = (
        q[:, :, 0]
        | (q[:, :, 1] << 4)
        | (q[:, :, 2] << 8)
        | (q[:, :, 3] << 12)
        | (q[:, :, 4] << 16)
        | (q[:, :, 5] << 20)
        | (q[:, :, 6] << 24)
        | (q[:, :, 7] << 28)
    )
    return words.astype("<u4")


def pack_hi1_bits(bits_u8: np.ndarray) -> np.ndarray:
    """Pack [..., 32] uint8 bits (0 or 1) into [...] uint32 (bit i = bits[..., i])."""
    b = bits_u8.reshape(-1, 32).astype(np.uint32)
    shifts = np.arange(32, dtype=np.uint32)[None, :]
    return np.bitwise_or.reduce(b << shifts, axis=1).astype("<u4")


def pack_lo2_bits(vals_u8: np.ndarray) -> np.ndarray:
    """Pack [..., 32] uint8 values (0..3) into [..., 2] uint32."""
    v = vals_u8.reshape(-1, 2, 16).astype(np.uint32)
    shifts = (np.arange(16, dtype=np.uint32) * 2)[None, None, :]
    return np.bitwise_or.reduce(v << shifts, axis=2).astype("<u4")


def _find_optimal_int_scales(
    w_blk: np.ndarray, imat_blk: np.ndarray, qmin: int, qmax: int, n_steps: int = 9
) -> np.ndarray:
    """Find imatrix-weighted optimal scale per 32-weight block for symmetric integer quantization."""
    # w_blk: [N, 32], imat_blk: [N, 32] or broadcastable [1 or cols//32, 32]
    amax = np.max(np.abs(w_blk), axis=-1)  # [N]
    denom = float(max(abs(qmin), abs(qmax))) - 0.5
    s0 = np.maximum(amax / denom, 0.0)
    best_s = s0.copy()
    best_err = np.full(s0.shape, np.inf, dtype=np.float32)

    alphas = np.linspace(0.76, 1.04, n_steps, dtype=np.float32)
    for a in alphas:
        sc = s0 * a
        inv = np.where(sc > 0.0, 1.0 / np.maximum(sc, 1e-30), 0.0)
        q = np.clip(np.rint(w_blk * inv[:, None]), qmin, qmax)
        diff = w_blk - q * sc[:, None]
        err = np.sum(imat_blk * (diff * diff), axis=-1)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_s = np.where(better, sc, best_s)
    return best_s


def quantize_q4_k32(W: np.ndarray, imat: np.ndarray) -> Tuple[bytes, int, int, int]:
    """Quantize [rows, cols] to MXW_DTYPE_Q4_K32. Returns (payload, num_sb, scales_off, aux_off)."""
    rows, cols = W.shape
    assert cols % 128 == 0
    sb_per_row = cols // 128
    num_sb = rows * sb_per_row
    im_row = np.broadcast_to(imat.reshape(1, sb_per_row, 4, 32), (rows, sb_per_row, 4, 32))

    # Process in row chunks to keep peak RAM tiny
    p0_chunks = []
    p1_chunks = []
    chunk_rows = 1024
    for r0 in range(0, rows, chunk_rows):
        r1 = min(r0 + chunk_rows, rows)
        wc = W[r0:r1].reshape(-1, 32)
        ic = im_row[r0:r1].reshape(-1, 32)
        s_opt = _find_optimal_int_scales(wc, ic, -8, 7, n_steps=9).reshape(-1, 4)
        ksc, s_eff = pack_k32_scales(s_opt)
        s_eff_flat = s_eff.reshape(-1, 1)
        inv = np.where(s_eff_flat > 0.0, 1.0 / np.maximum(s_eff_flat, 1e-30), 0.0)
        q = np.clip(np.rint(wc * inv), -8, 7).astype(np.int32) + 8
        p0_chunks.append(pack_nibbles_q4s(q.astype(np.uint8)).tobytes())
        p1_chunks.append(ksc.tobytes())

    p0 = pad256(b"".join(p0_chunks))
    p1 = pad256(b"".join(p1_chunks))
    return p0 + p1, num_sb, len(p0), 0


def quantize_q5_k32_planes(W: np.ndarray, imat: np.ndarray) -> Tuple[bytes, bytes, bytes]:
    """Quantize [rows, cols] to Q5_K32 planes (lo4, kscale, hi1) each 256B-aligned."""
    rows, cols = W.shape
    assert cols % 128 == 0
    sb_per_row = cols // 128
    im_row = np.broadcast_to(imat.reshape(1, sb_per_row, 4, 32), (rows, sb_per_row, 4, 32))

    lo4_chunks, ksc_chunks, hi1_chunks = [], [], []
    chunk_rows = 1024
    for r0 in range(0, rows, chunk_rows):
        r1 = min(r0 + chunk_rows, rows)
        wc = W[r0:r1].reshape(-1, 32)
        ic = im_row[r0:r1].reshape(-1, 32)
        s_opt = _find_optimal_int_scales(wc, ic, -16, 15, n_steps=7).reshape(-1, 4)
        ksc, s_eff = pack_k32_scales(s_opt)
        s_eff_flat = s_eff.reshape(-1, 1)
        inv = np.where(s_eff_flat > 0.0, 1.0 / np.maximum(s_eff_flat, 1e-30), 0.0)
        q = (np.clip(np.rint(wc * inv), -16, 15).astype(np.int32) + 16).astype(np.uint8)
        lo4_chunks.append(pack_nibbles_q4s(q & 0xF).tobytes())
        ksc_chunks.append(ksc.tobytes())
        hi1_chunks.append(pack_hi1_bits((q >> 4) & 1).tobytes())

    return pad256(b"".join(lo4_chunks)), pad256(b"".join(ksc_chunks)), pad256(b"".join(hi1_chunks))


def quantize_q5_s32_f16(W: np.ndarray, imat: np.ndarray) -> Tuple[bytes, int, int, int]:
    """Quantize [rows, cols] to MXW_DTYPE_Q5_S32_F16 (5.50 bpw)."""
    rows, cols = W.shape
    assert cols % 128 == 0
    nb_per_row = cols // 32
    nb_total = rows * nb_per_row
    im_row = np.broadcast_to(imat.reshape(1, nb_per_row, 32), (rows, nb_per_row, 32))

    lo4_chunks, sc_chunks, hi1_chunks = [], [], []
    chunk_rows = 1024
    for r0 in range(0, rows, chunk_rows):
        r1 = min(r0 + chunk_rows, rows)
        wc = W[r0:r1].reshape(-1, 32)
        ic = im_row[r0:r1].reshape(-1, 32)
        s_opt = _find_optimal_int_scales(wc, ic, -16, 15, n_steps=7)
        s_f16 = np.clip(s_opt, 0.0, 65504.0).astype(np.float16)
        s_eff = s_f16.astype(np.float32)[:, None]
        inv = np.where(s_eff > 0.0, 1.0 / np.maximum(s_eff, 1e-30), 0.0)
        q = (np.clip(np.rint(wc * inv), -16, 15).astype(np.int32) + 16).astype(np.uint8)
        lo4_chunks.append(pack_nibbles_q4s(q & 0xF).tobytes())
        sc_chunks.append(s_f16.view("<u2").tobytes())
        hi1_chunks.append(pack_hi1_bits((q >> 4) & 1).tobytes())

    p0 = pad256(b"".join(lo4_chunks))
    p1 = pad256(b"".join(sc_chunks))
    p2 = pad256(b"".join(hi1_chunks))
    return p0 + p1 + p2, nb_total, len(p0), len(p0) + len(p1)


def quantize_nf3_k32_planes(
    W: np.ndarray, imat: np.ndarray, preserve_norm: bool = True
) -> Tuple[bytes, bytes, bytes]:
    """Quantize [rows, cols] to NF3_K32 planes (lo2, kscale, hi1), each 256B-aligned."""
    rows, cols = W.shape
    assert cols % 128 == 0
    sb_per_row = cols // 128
    im_row = np.broadcast_to(imat.reshape(1, sb_per_row, 4, 32), (rows, sb_per_row, 4, 32))

    lo2_chunks, ksc_chunks, hi1_chunks = [], [], []
    chunk_rows = 2048
    for r0 in range(0, rows, chunk_rows):
        r1 = min(r0 + chunk_rows, rows)
        wc = W[r0:r1].reshape(-1, 32)
        ic = im_row[r0:r1].reshape(-1, 32)
        amax = np.max(np.abs(wc), axis=-1)
        s_init = amax.copy()
        inv0 = np.where(s_init > 0.0, 1.0 / np.maximum(s_init, 1e-30), 0.0)
        codes0 = np.searchsorted(NF3_MIDS, wc * inv0[:, None]).astype(np.uint8)
        q0 = NF3_LUT[codes0]

        if preserve_norm:
            # Scale per 32-block so ||w_dequant||_2 == ||w_orig||_2
            norm_w = np.sqrt(np.sum(wc * wc, axis=-1))
            norm_q = np.sqrt(np.sum(q0 * q0, axis=-1))
            s_opt = np.where(norm_q > 1e-12, norm_w / np.maximum(norm_q, 1e-12), 0.0)
        else:
            num = np.sum(ic * wc * q0, axis=-1)
            den = np.sum(ic * q0 * q0, axis=-1)
            s_opt = np.where(den > 1e-12, np.maximum(num / np.maximum(den, 1e-12), 0.0), 0.0)

        ksc, s_eff = pack_k32_scales(s_opt.reshape(-1, 4))
        s_eff_flat = s_eff.reshape(-1, 1)
        inv = np.where(s_eff_flat > 0.0, 1.0 / np.maximum(s_eff_flat, 1e-30), 0.0)
        codes = np.searchsorted(NF3_MIDS, wc * inv).astype(np.uint8)

        lo2_chunks.append(pack_lo2_bits(codes & 3).tobytes())
        ksc_chunks.append(ksc.tobytes())
        hi1_chunks.append(pack_hi1_bits((codes >> 2) & 1).tobytes())

    return pad256(b"".join(lo2_chunks)), pad256(b"".join(ksc_chunks)), pad256(b"".join(hi1_chunks))


def train_iq3_lut(W: np.ndarray, imat: np.ndarray, seed: int = 42) -> np.ndarray:
    """Train a 128x4 int8 non-negative magnitude codebook (0..127) via fast weighted K-means."""
    rows, cols = W.shape
    rng = np.random.default_rng(seed)
    # Sample up to 2048 rows (or all rows if smaller) -> 32-blocks -> normalized 4D magnitude vectors
    max_sample_rows = min(rows, 512)
    row_idx = rng.choice(rows, size=max_sample_rows, replace=False) if rows > max_sample_rows else np.arange(rows)
    ws = W[row_idx].reshape(-1, 32)
    amax = np.max(np.abs(ws), axis=-1, keepdims=True)
    valid = amax[:, 0] > 1e-12
    ws_norm = np.abs(ws[valid]) / np.maximum(amax[valid], 1e-12)
    vecs = ws_norm.reshape(-1, 4)  # [M, 4] in [0, 1]

    # Cap training set at 32768 4D vectors for speed (~0.15s per tensor)
    if vecs.shape[0] > 32768:
        sub = rng.choice(vecs.shape[0], size=32768, replace=False)
        vecs = vecs[sub]

    # Also build corresponding imatrix 4D weights (average across 4 dims)
    im4 = imat.reshape(-1, 4)
    im4_mean = np.mean(im4, axis=-1)
    # Initialize 128 centroids with k-means++ style / uniform quantile + random sample
    # Always include [0,0,0,0] as centroid 0 for sparse/small groups
    n_c = 128
    idx_init = rng.choice(vecs.shape[0], size=n_c, replace=False)
    C = vecs[idx_init].copy()
    C[0] = 0.0

    # 8 iterations of Lloyd's K-means (vectorized BLAS)
    for _ in range(8):
        # dist^2 = ||v||^2 - 2 v.C^T + ||C||^2
        c_norm2 = np.sum(C * C, axis=1)  # [128]
        scores = -2.0 * (vecs @ C.T) + c_norm2[None, :]
        assign = np.argmin(scores, axis=1)
        counts = np.bincount(assign, minlength=n_c).astype(np.float32)
        new_C = np.zeros_like(C)
        for d in range(4):
            new_C[:, d] = np.bincount(assign, weights=vecs[:, d], minlength=n_c)
        non_empty = counts > 0
        C[non_empty] = new_C[non_empty] / counts[non_empty, None]
        C[0] = 0.0

    lut_i8 = np.clip(np.rint(C * 127.0), 0, 127).astype(np.int8)
    return lut_i8


def quantize_iq3_300(W: np.ndarray, imat: np.ndarray, seed: int = 42) -> Tuple[bytes, int, int, int]:
    """Quantize [rows, cols] to MXW_DTYPE_IQ3_300 (3.00 bpw = 48 B / 128 weights)."""
    rows, cols = W.shape
    assert cols % 128 == 0
    sb_per_row = cols // 128
    num_sb = rows * sb_per_row

    lut_i8 = train_iq3_lut(W, imat, seed=seed)
    lut_f = lut_i8.astype(np.float32) * (1.0 / 127.0)  # [128, 4]
    lut_f2 = lut_f * lut_f  # [128, 4]

    im_row = np.broadcast_to(imat.reshape(1, sb_per_row, 4, 8, 4), (rows, sb_per_row, 4, 8, 4))

    p0_chunks = []
    p1_chunks = []
    s123_chunks = []
    shifts32 = np.arange(32, dtype=np.uint32)[None, :]

    chunk_rows = 512
    for r0 in range(0, rows, chunk_rows):
        r1 = min(r0 + chunk_rows, rows)
        n_sb_c = (r1 - r0) * sb_per_row
        wc = W[r0:r1].reshape(n_sb_c, 4, 8, 4)
        ic = im_row[r0:r1].reshape(n_sb_c, 4, 8, 4)

        signs = (wc < 0.0).astype(np.uint8)  # [n_sb_c, 4, 8, 4]
        mag = np.abs(wc)

        # Pass 1: initial sub-block scale = max(|w|)
        s0 = np.max(mag, axis=(2, 3))  # [n_sb_c, 4]
        inv0 = np.where(s0 > 1e-12, 1.0 / np.maximum(s0, 1e-12), 0.0)
        u0 = (mag * inv0[:, :, None, None]).reshape(-1, 4)  # [M, 4]
        iv = ic.reshape(-1, 4)  # [M, 4]

        # imatrix-weighted nearest centroid: min (-2 (iv*u)@C^T + iv@(C^2)^T)
        dist = -2.0 * ((iv * u0) @ lut_f.T) + (iv @ lut_f2.T)
        idx0 = np.argmin(dist, axis=1)  # [M]
        c_best = lut_f[idx0].reshape(n_sb_c, 4, 8, 4)

        # Closed-form optimal sub-block scale minimizing sum imat * (mag - s*c)^2
        num = np.sum(ic * mag * c_best, axis=(2, 3))
        den = np.sum(ic * c_best * c_best, axis=(2, 3))
        s_opt = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 0.0)

        # Pack K32 scales and get exact decoded s_eff
        ksc, s_eff = pack_k32_scales(s_opt)

        # Pass 2: final nearest centroid using exact s_eff
        inv1 = np.where(s_eff > 1e-12, 1.0 / np.maximum(s_eff, 1e-12), 0.0)
        u1 = (mag * inv1[:, :, None, None]).reshape(-1, 4)
        dist1 = -2.0 * ((iv * u1) @ lut_f.T) + (iv @ lut_f2.T)
        idx1 = np.argmin(dist1, axis=1).reshape(n_sb_c, 32).astype(np.uint8)

        signs_32 = signs.reshape(n_sb_c, 32, 4)
        idx_sign0 = (idx1 & 0x7F) | (signs_32[:, :, 0] << 7)
        p0_chunks.append(idx_sign0.tobytes())
        p1_chunks.append(ksc.tobytes())

        # Pack signs for weights 1, 2, 3 across the 32 4-groups into uint32[n_sb_c, 3]
        s123 = np.empty((n_sb_c, 3), dtype="<u4")
        for k in range(3):
            sk = signs_32[:, :, k + 1].astype(np.uint32)
            s123[:, k] = np.bitwise_or.reduce(sk << shifts32, axis=1)
        s123_chunks.append(s123.tobytes())

    p0 = pad256(b"".join(p0_chunks))
    p1 = pad256(b"".join(p1_chunks))
    lut_bytes = lut_i8.tobytes()
    assert len(lut_bytes) == 512
    p2 = lut_bytes + pad256(b"".join(s123_chunks))
    return p0 + p1 + p2, num_sb, len(p0), len(p0) + len(p1)


def select_tier_h_vocab(
    tokenizer_json_path: Path, cal_token_ids: np.ndarray, vocab_size: int, tier_h_rows: int = 32768
) -> Tuple[np.ndarray, np.ndarray]:
    """Select exact 32,768 Tier-H token IDs for English/Code/Math + Special tokens.

    Returns (row_map [V] uint32, inv_map [V] uint32).
    """
    data = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
    vocab: Dict[str, int] = data["model"]["vocab"]
    added = data.get("added_tokens", [])
    b2u = bytes_to_unicode()
    u2b = {v: k for k, v in b2u.items()}

    selected = set()

    # 1. All added / special / thinking / tool tokens
    for a in added:
        tid = int(a["id"])
        if 0 <= tid < vocab_size:
            selected.add(tid)

    # Decode each vocab token to raw bytes / string
    id_to_bytes: Dict[int, bytes] = {}
    for tok_str, tid in vocab.items():
        if 0 <= tid < vocab_size:
            bs = bytes(u2b[ch] for ch in tok_str if ch in u2b)
            id_to_bytes[tid] = bs
            # 2. All single-byte / ASCII char & digit tokens
            if len(bs) == 1:
                selected.add(tid)

    # 3. All tokens seen in the English/Code/Math/JSON calibration corpus
    for tid in cal_token_ids.tolist():
        if 0 <= tid < vocab_size:
            selected.add(int(tid))

    def is_english_latin_code(bs: bytes) -> bool:
        try:
            s = bs.decode("utf-8")
        except UnicodeDecodeError:
            return False
        if not s:
            return False
        for ch in s:
            o = ord(ch)
            if o < 128:
                continue
            # Allow Latin-1 supplement & common typographic punctuation (em-dash, curly quotes, degree, math)
            if 0x00A0 <= o <= 0x024F or 0x2000 <= o <= 0x206F or 0x2200 <= o <= 0x22FF:
                continue
            return False
        return True

    # 4. Lowest-ID (highest-frequency BPE merge rank) pure ASCII/Latin/Code tokens
    for tid in range(vocab_size):
        if len(selected) >= tier_h_rows:
            break
        if tid in selected:
            continue
        bs = id_to_bytes.get(tid)
        if bs is not None and is_english_latin_code(bs):
            selected.add(tid)

    # Fallback if still short
    for tid in range(vocab_size):
        if len(selected) >= tier_h_rows:
            break
        selected.add(tid)

    tier_h_ids = np.array(sorted(selected), dtype=np.uint32)
    assert len(tier_h_ids) == tier_h_rows, f"Expected {tier_h_rows} Tier-H IDs, got {len(tier_h_ids)}"

    in_h = np.zeros(vocab_size, dtype=bool)
    in_h[tier_h_ids] = True
    tier_l_ids = np.nonzero(~in_h)[0].astype(np.uint32)
    assert len(tier_l_ids) == vocab_size - tier_h_rows

    inv_map = np.concatenate([tier_h_ids, tier_l_ids]).astype("<u4")
    row_map = np.empty(vocab_size, dtype="<u4")
    row_map[tier_h_ids] = np.arange(tier_h_rows, dtype=np.uint32)
    row_map[tier_l_ids] = (1 << 31) | np.arange(len(tier_l_ids), dtype=np.uint32)
    return row_map, inv_map


def export_tiered_vocab(
    reader: SafeTensorsReader,
    tokenizer_json_path: Path,
    cal_token_ids: np.ndarray,
    imat_final: np.ndarray,
    vocab_size: int,
    hidden_size: int,
    tier_h_rows: int = 32768,
) -> Tuple[bytes, int, int, int]:
    """Build MXW_DTYPE_TIERED_VOCAB payload (8 aligned sub-planes)."""
    row_map, inv_map = select_tier_h_vocab(tokenizer_json_path, cal_token_ids, vocab_size, tier_h_rows)
    tier_h_ids = inv_map[:tier_h_rows]
    tier_l_ids = inv_map[tier_h_rows:]

    # Quantize Tier-H (32,768 rows) in Q5_K32 (chunked to keep RAM low)
    w_h = reader.get_rows_fp32("model.language_model.embed_tokens.weight", tier_h_ids)
    h_lo4, h_ksc, h_hi1 = quantize_q5_k32_planes(w_h, imat_final)
    del w_h

    # Quantize Tier-L (215,552 rows) in NF3_K32 norm-preserving in chunks of 16,384 rows
    l_lo2_parts, l_ksc_parts, l_hi1_parts = [], [], []
    sb_per_row = hidden_size // 128
    im_row = np.broadcast_to(imat_final.reshape(1, sb_per_row, 4, 32), (16384, sb_per_row, 4, 32))
    for i0 in range(0, len(tier_l_ids), 16384):
        i1 = min(i0 + 16384, len(tier_l_ids))
        sub_ids = tier_l_ids[i0:i1]
        wc = reader.get_rows_fp32("model.language_model.embed_tokens.weight", sub_ids).reshape(-1, 32)
        amax = np.max(np.abs(wc), axis=-1)
        inv0 = np.where(amax > 0.0, 1.0 / np.maximum(amax, 1e-30), 0.0)
        codes0 = np.searchsorted(NF3_MIDS, wc * inv0[:, None]).astype(np.uint8)
        q0 = NF3_LUT[codes0]
        norm_w = np.sqrt(np.sum(wc * wc, axis=-1))
        norm_q = np.sqrt(np.sum(q0 * q0, axis=-1))
        s_opt = np.where(norm_q > 1e-12, norm_w / np.maximum(norm_q, 1e-12), 0.0)
        ksc, s_eff = pack_k32_scales(s_opt.reshape(-1, 4))
        s_eff_flat = s_eff.reshape(-1, 1)
        inv = np.where(s_eff_flat > 0.0, 1.0 / np.maximum(s_eff_flat, 1e-30), 0.0)
        codes = np.searchsorted(NF3_MIDS, wc * inv).astype(np.uint8)
        l_lo2_parts.append(pack_lo2_bits(codes & 3).tobytes())
        l_ksc_parts.append(ksc.tobytes())
        l_hi1_parts.append(pack_hi1_bits((codes >> 2) & 1).tobytes())
        del wc

    p_rm = pad256(row_map.tobytes())
    p_im = pad256(inv_map.tobytes())
    p_l_lo2 = pad256(b"".join(l_lo2_parts))
    p_l_ksc = pad256(b"".join(l_ksc_parts))
    p_l_hi1 = pad256(b"".join(l_hi1_parts))

    tier_h_off = len(p_rm) + len(p_im)
    tier_l_off = tier_h_off + len(h_lo4) + len(h_ksc) + len(h_hi1)
    payload = p_rm + p_im + h_lo4 + h_ksc + h_hi1 + p_l_lo2 + p_l_ksc + p_l_hi1
    return payload, tier_h_rows, tier_h_off, tier_l_off


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=Path("artifacts/qwen3.5-4b"))
    ap.add_argument("--imatrix", type=Path, default=Path("artifacts/imatrix_qwen35-4b.npz"))
    ap.add_argument("--out", type=Path, default=Path("artifacts/qwen35-4b-v3.mxw"))
    ap.add_argument("--tier-h-rows", type=int, default=32768)
    args = ap.parse_args()

    t0 = time.monotonic()
    cfg = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg["text_config"]
    imat_data = np.load(args.imatrix)

    V = int(tcfg["vocab_size"])
    H = int(tcfg["hidden_size"])
    I = int(tcfg["intermediate_size"])
    L = int(tcfg["num_hidden_layers"])
    nH = int(tcfg["num_attention_heads"])
    nKV = int(tcfg["num_key_value_heads"])
    D = int(tcfg["head_dim"])
    max_pos = int(tcfg["max_position_embeddings"])
    eps = float(tcfg["rms_norm_eps"])
    rope_theta = float(tcfg["rope_parameters"]["rope_theta"])
    prf = float(tcfg["rope_parameters"]["partial_rotary_factor"])
    lin_nk = int(tcfg["linear_num_key_heads"])
    lin_nv = int(tcfg["linear_num_value_heads"])
    lin_dk = int(tcfg["linear_key_head_dim"])
    lin_dv = int(tcfg["linear_value_head_dim"])
    lin_k = int(tcfg["linear_conv_kernel_dim"])
    layer_types_str: List[str] = tcfg["layer_types"]
    layer_types_u8 = [
        MXW_LAYER_GATED_DELTANET if lt == "linear_attention" else MXW_LAYER_FULL_ATTENTION
        for lt in layer_types_str
    ]

    # Count total tensors to pre-compute data_offset cleanly
    # Global: embed_tokens + final_norm = 2
    # Linear layer: input_norm, post_attn_norm, gate, up, down (5) + in_qkv, in_z, in_ba, conv1d, a_log, dt_bias, norm, out_proj (8) = 13
    # Full-attn layer: input_norm, post_attn_norm, gate, up, down (5) + q, k, v, o, q_norm, k_norm, attn_gate (7) = 12
    num_tensors = 2 + sum(13 if lt == MXW_LAYER_GATED_DELTANET else 12 for lt in layer_types_u8)
    tensor_table_offset = 256
    data_offset = align256(tensor_table_offset + num_tensors * 64)

    descs: List[Tuple[int, int, int, int, int, int, int, int, int, int, int]] = []
    dtype_bytes: Dict[int, int] = {}
    role_bytes: Dict[str, int] = {}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with SafeTensorsReader(args.model_dir) as reader, open(args.out, "wb") as fout:
        # Reserve header + tensor table
        fout.write(b"\x00" * data_offset)
        cur_off = data_offset

        def write_tensor(
            role: int,
            layer_idx: int,
            dtype: int,
            ndim: int,
            rows: int,
            cols: int,
            payload: bytes,
            scales_off: int,
            num_blocks: int,
            aux_off: int,
            group_label: str,
        ) -> None:
            nonlocal cur_off
            assert (cur_off % 256) == 0
            assert (len(payload) % 256) == 0
            fout.write(payload)
            descs.append(
                (role, layer_idx, dtype, ndim, rows, cols, cur_off, len(payload), scales_off, num_blocks, aux_off)
            )
            cur_off += len(payload)
            dtype_bytes[dtype] = dtype_bytes.get(dtype, 0) + len(payload)
            role_bytes[group_label] = role_bytes.get(group_label, 0) + len(payload)

        def write_fp32(role: int, layer_idx: int, arr: np.ndarray, ndim: int, rows: int, cols: int, label: str) -> None:
            payload = pad256(np.ascontiguousarray(arr, dtype="<f4").tobytes())
            write_tensor(role, layer_idx, MXW_DTYPE_FP32, ndim, rows, cols, payload, 0, 0, 0, label)

        def write_fp16(role: int, layer_idx: int, arr: np.ndarray, rows: int, cols: int, label: str) -> None:
            payload = pad256(np.ascontiguousarray(arr, dtype="<f2").tobytes())
            write_tensor(role, layer_idx, MXW_DTYPE_FP16, 2, rows, cols, payload, 0, 0, 0, label)

        # 1. Global tensors
        print("[export] Quantizing tied embed_tokens (TIERED_VOCAB: 32768 Q5_K32 + 215552 NF3_K32)...", flush=True)
        t_emb = time.monotonic()
        emb_payload, nb_h, th_off, tl_off = export_tiered_vocab(
            reader,
            args.model_dir / "tokenizer.json",
            imat_data["cal_token_ids"],
            imat_data["final_norm"],
            V,
            H,
            args.tier_h_rows,
        )
        write_tensor(
            MXW_TENSOR_EMBED_TOKENS, -1, MXW_DTYPE_TIERED_VOCAB, 2, V, H, emb_payload, th_off, nb_h, tl_off, "embed_tiered"
        )
        del emb_payload
        print(f"  embed_tokens done in {time.monotonic() - t_emb:.1f}s ({role_bytes['embed_tiered'] / (1024**2):.2f} MiB)", flush=True)

        fn_w = reader.get_fp32("model.language_model.norm.weight")
        write_fp32(MXW_TENSOR_FINAL_NORM, -1, fn_w, 1, 1, H, "norms_fp32")

        # 2. Layer-by-layer streaming export
        for l in range(L):
            tl = time.monotonic()
            p = f"model.language_model.layers.{l}"
            lt = layer_types_u8[l]
            im_in = imat_data[f"L{l}.input_norm"]
            im_post = imat_data[f"L{l}.post_attn_norm"]
            im_down = imat_data[f"L{l}.ffn_down_in"]

            write_fp32(MXW_TENSOR_INPUT_NORM, l, reader.get_fp32(f"{p}.input_layernorm.weight"), 1, 1, H, "norms_fp32")
            write_fp32(MXW_TENSOR_POST_ATTN_NORM, l, reader.get_fp32(f"{p}.post_attention_layernorm.weight"), 1, 1, H, "norms_fp32")

            if lt == MXW_LAYER_GATED_DELTANET:
                im_out = imat_data[f"L{l}.ssm_out_in"]
                # in_proj_qkv -> Q4_K32
                w = reader.get_fp32(f"{p}.linear_attn.in_proj_qkv.weight")
                pl, nb, so, ao = quantize_q4_k32(w, im_in)
                write_tensor(MXW_TENSOR_SSM_IN_QKV, l, MXW_DTYPE_Q4_K32, 2, w.shape[0], w.shape[1], pl, so, nb, ao, "ssm_q4_k32")
                del w, pl

                # in_proj_z -> IQ3_300
                w = reader.get_fp32(f"{p}.linear_attn.in_proj_z.weight")
                pl, nb, so, ao = quantize_iq3_300(w, im_in, seed=1000 + l * 10 + 1)
                write_tensor(MXW_TENSOR_SSM_IN_Z, l, MXW_DTYPE_IQ3_300, 2, w.shape[0], w.shape[1], pl, so, nb, ao, "ssm_z_iq3")
                del w, pl

                # merged in_proj_ba [64, 2560] -> FP16
                wb = reader.get_fp32(f"{p}.linear_attn.in_proj_b.weight")
                wa = reader.get_fp32(f"{p}.linear_attn.in_proj_a.weight")
                wba = np.concatenate([wb, wa], axis=0)
                write_fp16(MXW_TENSOR_SSM_IN_BA, l, wba, wba.shape[0], wba.shape[1], "ssm_ba_fp16")
                del wb, wa, wba

                # conv1d [8192, 4], A_log [1, 32], dt_bias [1, 32], norm [1, 128] -> FP32
                wc = reader.get_fp32(f"{p}.linear_attn.conv1d.weight").reshape(-1, lin_k)
                write_fp32(MXW_TENSOR_SSM_CONV1D, l, wc, 2, wc.shape[0], wc.shape[1], "ssm_fp32")
                write_fp32(MXW_TENSOR_SSM_A_LOG, l, reader.get_fp32(f"{p}.linear_attn.A_log"), 1, 1, lin_nv, "ssm_fp32")
                write_fp32(MXW_TENSOR_SSM_DT_BIAS, l, reader.get_fp32(f"{p}.linear_attn.dt_bias"), 1, 1, lin_nv, "ssm_fp32")
                write_fp32(MXW_TENSOR_SSM_NORM, l, reader.get_fp32(f"{p}.linear_attn.norm.weight"), 1, 1, lin_dv, "ssm_fp32")
                del wc

                # out_proj -> Q4_K32
                w = reader.get_fp32(f"{p}.linear_attn.out_proj.weight")
                pl, nb, so, ao = quantize_q4_k32(w, im_out)
                write_tensor(MXW_TENSOR_SSM_OUT_PROJ, l, MXW_DTYPE_Q4_K32, 2, w.shape[0], w.shape[1], pl, so, nb, ao, "ssm_q4_k32")
                del w, pl
            else:
                im_o = imat_data[f"L{l}.attn_o_in"]
                # Deinterleave q_proj [8192, 2560] -> [16, 2, 256, 2560] -> q [4096, 2560] & gate [4096, 2560]
                wqg = reader.get_fp32(f"{p}.self_attn.q_proj.weight").reshape(nH, 2, D, H)
                wq = np.ascontiguousarray(wqg[:, 0, :, :].reshape(nH * D, H))
                wg = np.ascontiguousarray(wqg[:, 1, :, :].reshape(nH * D, H))
                del wqg

                pl, nb, so, ao = quantize_q4_k32(wq, im_in)
                write_tensor(MXW_TENSOR_Q_PROJ, l, MXW_DTYPE_Q4_K32, 2, wq.shape[0], wq.shape[1], pl, so, nb, ao, "attn_qo_q4")
                del wq, pl

                pl, nb, so, ao = quantize_iq3_300(wg, im_in, seed=2000 + l * 10 + 1)
                write_tensor(MXW_TENSOR_ATTN_GATE_PROJ, l, MXW_DTYPE_IQ3_300, 2, wg.shape[0], wg.shape[1], pl, so, nb, ao, "attn_gate_iq3")
                del wg, pl

                # k_proj, v_proj -> Q5_S32_F16
                wk = reader.get_fp32(f"{p}.self_attn.k_proj.weight")
                pl, nb, so, ao = quantize_q5_s32_f16(wk, im_in)
                write_tensor(MXW_TENSOR_K_PROJ, l, MXW_DTYPE_Q5_S32_F16, 2, wk.shape[0], wk.shape[1], pl, so, nb, ao, "attn_kv_q5")
                del wk, pl

                wv = reader.get_fp32(f"{p}.self_attn.v_proj.weight")
                pl, nb, so, ao = quantize_q5_s32_f16(wv, im_in)
                write_tensor(MXW_TENSOR_V_PROJ, l, MXW_DTYPE_Q5_S32_F16, 2, wv.shape[0], wv.shape[1], pl, so, nb, ao, "attn_kv_q5")
                del wv, pl

                # o_proj -> Q4_K32
                wo = reader.get_fp32(f"{p}.self_attn.o_proj.weight")
                pl, nb, so, ao = quantize_q4_k32(wo, im_o)
                write_tensor(MXW_TENSOR_O_PROJ, l, MXW_DTYPE_Q4_K32, 2, wo.shape[0], wo.shape[1], pl, so, nb, ao, "attn_qo_q4")
                del wo, pl

                write_fp32(MXW_TENSOR_Q_NORM, l, reader.get_fp32(f"{p}.self_attn.q_norm.weight"), 1, 1, D, "norms_fp32")
                write_fp32(MXW_TENSOR_K_NORM, l, reader.get_fp32(f"{p}.self_attn.k_norm.weight"), 1, 1, D, "norms_fp32")

            # SwiGLU FFN: gate/up -> IQ3_300; down -> Q4_K32 on L0,L1,L30,L31, else IQ3_300
            wg = reader.get_fp32(f"{p}.mlp.gate_proj.weight")
            pl, nb, so, ao = quantize_iq3_300(wg, im_post, seed=3000 + l * 10 + 1)
            write_tensor(MXW_TENSOR_GATE_PROJ, l, MXW_DTYPE_IQ3_300, 2, wg.shape[0], wg.shape[1], pl, so, nb, ao, "ffn_iq3")
            del wg, pl

            wu = reader.get_fp32(f"{p}.mlp.up_proj.weight")
            pl, nb, so, ao = quantize_iq3_300(wu, im_post, seed=3000 + l * 10 + 2)
            write_tensor(MXW_TENSOR_UP_PROJ, l, MXW_DTYPE_IQ3_300, 2, wu.shape[0], wu.shape[1], pl, so, nb, ao, "ffn_iq3")
            del wu, pl

            wd = reader.get_fp32(f"{p}.mlp.down_proj.weight")
            if l in (0, 1, L - 2, L - 1):
                pl, nb, so, ao = quantize_q4_k32(wd, im_down)
                write_tensor(MXW_TENSOR_DOWN_PROJ, l, MXW_DTYPE_Q4_K32, 2, wd.shape[0], wd.shape[1], pl, so, nb, ao, "ffn_down_q4")
            else:
                pl, nb, so, ao = quantize_iq3_300(wd, im_down, seed=3000 + l * 10 + 3)
                write_tensor(MXW_TENSOR_DOWN_PROJ, l, MXW_DTYPE_IQ3_300, 2, wd.shape[0], wd.shape[1], pl, so, nb, ao, "ffn_iq3")
            del wd, pl

            print(
                f"  [export] layer {l:2d}/{L - 1} ({layer_types_str[l]:16s}) done in {time.monotonic() - tl:.1f}s "
                f"(cum={cur_off / (1024**2):.2f} MiB)",
                flush=True,
            )

        assert len(descs) == num_tensors, f"Descriptor count mismatch: {len(descs)} != {num_tensors}"
        total_file_size = cur_off

        # Write 256-byte MxwHeader + tensor table at offset 0
        flags = (
            MXW_FLAG_TIE_WORD_EMBEDDINGS
            | MXW_FLAG_QK_NORM
            | MXW_FLAG_ZERO_CENTERED_RMSNORM
            | MXW_FLAG_ELEMWISE_ATTN_GATE
            | MXW_FLAG_SPLIT_HALF_PARTIAL_ROPE
        )
        layer_types_padded = bytes(layer_types_u8) + b"\x00" * (64 - len(layer_types_u8))
        header = struct.pack(
            "<12I2f10I3Q2I4fI64s6I20s",
            MXW_MAGIC,
            MXW_FORMAT_VERSION_V3,
            MXW_ARCH_QWEN3_5,
            flags,
            V,
            H,
            I,
            L,
            nH,
            nKV,
            D,
            max_pos,
            rope_theta,
            eps,
            0,       # bos_token_id (none)
            248046,  # eos_token_id (<|im_end|>)
            248044,  # pad_token_id (<|endoftext|>)
            248045,  # im_start_token_id
            248046,  # im_end_token_id
            248068,  # think_start_token_id
            248069,  # think_end_token_id
            MXW_DTYPE_IQ3_300,
            num_tensors,
            256,
            tensor_table_offset,
            data_offset,
            total_file_size,
            0,           # sliding_window
            0,           # conv_kernel (ShortConv)
            0.0,         # rope_theta_local
            rope_theta,  # rope_theta_global
            prf,         # partial_rotary_factor_global
            0.0,         # partial_rotary_factor_local
            0,           # reserved_flags
            layer_types_padded,
            lin_nk,
            lin_nv,
            lin_dk,
            lin_dv,
            lin_k,
            args.tier_h_rows,
            b"\x00" * 20,
        )
        assert len(header) == 256, f"Header size {len(header)} != 256"

        fout.seek(0)
        fout.write(header)
        for d in descs:
            fout.write(struct.pack("<Ii4I5Q", *d))

    mib = total_file_size / (1024**2)
    print("\n================ .MXW V3 EXPORT SUMMARY ================")
    print(f"Output file: {args.out}")
    print(f"Total size : {total_file_size:,} bytes ({mib:.2f} MiB)  [budget <= 1721.00 MiB]")
    print(f"Tensors    : {num_tensors}")
    print("Breakdown by group:")
    for k, v in sorted(role_bytes.items()):
        print(f"  {k:16s}: {v:13,d} B ({v / (1024**2):7.2f} MiB)")
    print(f"Elapsed    : {time.monotonic() - t0:.1f}s")
    print("========================================================\n")
    if mib > 1721.0:
        raise SystemExit(f"ERROR: Exported file exceeds 1721.00 MiB budget ({mib:.2f} MiB)!")


if __name__ == "__main__":
    main()
