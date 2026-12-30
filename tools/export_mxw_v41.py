#!/usr/bin/env python3
"""Export Qwen/Qwen3.5-4B to .mxw v4.1 mixed-precision binary (<= 1,720.00 MiB).

Features (v4.1 Lauf 4):
  - Chained Activation Calibration (default N=4096: 1x2048 long-context + 8x256 diverse segments)
  - Algebraic Equivalence Balancing (SwiGLU gamma_j & Gated DeltaNet ssm_norm [1, 4096])
  - SwiGLU Channel Permutation (strongest outlier channels moved to [0..K_hi-1])
  - 4-column Block-Cholesky-GPTQ (B=128, pure NumPy/OpenBLAS, 0 SciPy dependency)
  - Mixed precision:
      embed_tokens (tied)    -> TIERED_VOCAB_V4 (16384 Q5_K32 + 16384 Q4_K32 + 215552 CF3_300)
      gate_proj / up_proj    -> IQ3_300 (3.00 bpw, H_diag-weighted K-means + GPTQ)
      down_proj (L2..L29)    -> DOWN_PROJ_HI [H, K_hi] Q4_K32 + DOWN_PROJ [H, I-K_hi] CF3_300
      down_proj (L0,1,30,31) -> Q4_K32
      DeltaNet: in_proj_ba FP16, in_proj_qkv/out_proj Q4_K32, in_proj_z CF3_300, ssm_norm [1,4096] FP32
      Full-Attn: k/v Q5_S32_F16, q/o Q4_K32, attn_gate CF3_300, norms FP32
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from calibrate_imatrix_qwen35 import build_calibration_segments
from qwen35_common import (
    Qwen35TokenizerPy,
    SafeTensorsReader,
    apply_split_half_partial_rope,
    bytes_to_unicode,
    compute_partial_rope_cos_sin,
    l2_norm,
    rms_norm_gated,
    rms_norm_zero_centered,
    sigmoid,
    silu,
    softplus,
)

# ============================================================================
# Format constants (must match include/mxw_format.h)
# ============================================================================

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
MXW_DTYPE_Q4_K32 = 9
MXW_DTYPE_Q5_K32 = 10
MXW_DTYPE_Q5_S32_F16 = 11
MXW_DTYPE_CF3_300 = 13
MXW_DTYPE_CF3_K32 = 14
MXW_DTYPE_TIERED_VOCAB_V4 = 15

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
MXW_TENSOR_DOWN_PROJ_HI = 49

# Cubic NormalFloat-3 LUT: f(u) = u * (u^2 + 47.3) / 208.425, u = q - 3.5
CF3_ALPHA = 47.3
CF3_NORM = 208.425
CF3_LUT = np.array(
    [((q - 3.5) * ((q - 3.5) ** 2 + CF3_ALPHA)) / CF3_NORM for q in range(8)],
    dtype=np.float32,
)
CF3_MIDS = (CF3_LUT[:-1] + CF3_LUT[1:]) * 0.5


def align256(n: int) -> int:
    return (n + 255) & ~255


def pad256(b: bytes) -> bytes:
    rem = len(b) & 255
    return b if rem == 0 else b + b"\x00" * (256 - rem)


# ============================================================================
# Packing helpers (exact match with include/mxw_format.h)
# ============================================================================

def pack_k32_scales(scales_4: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pack [num_sb, 4] non-negative FP32 sub-block scales into K32 uint32."""
    s = np.maximum(scales_4.astype(np.float32, copy=False), 0.0)
    d_max = np.max(s, axis=1)
    d_f16 = np.clip(d_max, 0.0, 65504.0).astype(np.float16)
    d_bits = d_f16.view(np.uint16).astype(np.uint32)
    d_val = d_f16.astype(np.float32)

    nonzero = d_val > 0.0
    m = np.zeros_like(s, dtype=np.uint32)
    if np.any(nonzero):
        ratio = s[nonzero] / d_val[nonzero, None]
        m[nonzero] = np.clip(np.rint(ratio * 16.0) - 1.0, 0.0, 15.0).astype(np.uint32)

    kscale = (
        d_bits
        | (m[:, 0] << 16)
        | (m[:, 1] << 20)
        | (m[:, 2] << 24)
        | (m[:, 3] << 28)
    )
    s_eff = np.where(nonzero[:, None], d_val[:, None] * ((m.astype(np.float32) + 1.0) / 16.0), 0.0)
    return kscale.astype("<u4"), s_eff.astype(np.float32)


def pack_uf12_4x5_scales(scales_4: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pack [num_sb, 4] non-negative FP32 sub-block scales into UF12_4x5 uint32."""
    s = np.maximum(scales_4.astype(np.float32, copy=False), 0.0)
    d_max = np.max(s, axis=1)
    d_f16 = np.clip(d_max, 0.0, 65504.0).astype(np.float16)
    d_bits = d_f16.view(np.uint16).astype(np.uint32)
    # Positive FP16 upper 12 bits (bits 14..3 -> uf12 bits 11..0)
    uf12 = (d_bits >> 3) & 0x0FFF
    fp16_trunc = (uf12 << 3).astype(np.uint16)
    d_val = fp16_trunc.view(np.float16).astype(np.float32)

    # Guard against rounding down below d_max: bump uf12 by 1 if safe
    bump = (d_val < d_max) & (uf12 < 0x0F7F)
    if np.any(bump):
        uf12 = np.where(bump, uf12 + 1, uf12)
        fp16_trunc = (uf12 << 3).astype(np.uint16)
        d_val = fp16_trunc.view(np.float16).astype(np.float32)

    nonzero = (uf12 > 0) & (d_val > 0.0)
    m = np.zeros_like(s, dtype=np.uint32)
    if np.any(nonzero):
        ratio = s[nonzero] / d_val[nonzero, None]
        m[nonzero] = np.clip(np.rint(ratio * 31.0), 0.0, 31.0).astype(np.uint32)

    uf_kscale = (
        uf12
        | (m[:, 0] << 12)
        | (m[:, 1] << 17)
        | (m[:, 2] << 22)
        | (m[:, 3] << 27)
    )
    s_eff = np.where(nonzero[:, None], d_val[:, None] * (m.astype(np.float32) * (1.0 / 31.0)), 0.0)
    return uf_kscale.astype("<u4"), s_eff.astype(np.float32)


def pack_nibbles_q4s(q_u8: np.ndarray) -> np.ndarray:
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
    b = bits_u8.reshape(-1, 32).astype(np.uint32)
    shifts = np.arange(32, dtype=np.uint32)[None, :]
    return np.bitwise_or.reduce(b << shifts, axis=1).astype("<u4")


def pack_cf3_300_32(q_32: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack [..., 32] uint8 codes (even D4 parity per 4-group) into W0, W1, W2_24 uint32."""
    q = q_32.reshape(-1, 32).astype(np.uint32)
    n = q.shape[0]
    w0 = np.zeros(n, dtype=np.uint32)
    w1 = np.zeros(n, dtype=np.uint32)
    w2 = np.zeros(n, dtype=np.uint32)
    for g in range(8):
        sh = 2 + 3 * g
        w0 |= (q[:, 4 * g + 0] & 7) << sh
        w1 |= (q[:, 4 * g + 1] & 7) << sh
        w2 |= (q[:, 4 * g + 2] & 7) << (3 * g)
    w0 |= (q[:, 3] >> 1) & 3
    w0 |= ((q[:, 7] >> 1) & 3) << 26
    w0 |= ((q[:, 11] >> 1) & 3) << 28
    w0 |= ((q[:, 15] >> 1) & 3) << 30
    w1 |= (q[:, 19] >> 1) & 3
    w1 |= ((q[:, 23] >> 1) & 3) << 26
    w1 |= ((q[:, 27] >> 1) & 3) << 28
    w1 |= ((q[:, 31] >> 1) & 3) << 30
    return w0.astype("<u4"), w1.astype("<u4"), (w2 & 0x00FFFFFF).astype("<u4")


def pack_cf3_300_p2(w2_24_4: np.ndarray) -> np.ndarray:
    """Pack [num_sb, 4] W2_24 uint32 words into [num_sb, 3] uint32."""
    w = w2_24_4.reshape(-1, 4).astype(np.uint32)
    p2 = np.empty((w.shape[0], 3), dtype="<u4")
    p2[:, 0] = (w[:, 0] & 0x00FFFFFF) | ((w[:, 3] & 0x000000FF) << 24)
    p2[:, 1] = (w[:, 1] & 0x00FFFFFF) | (((w[:, 3] >> 8) & 0x000000FF) << 24)
    p2[:, 2] = (w[:, 2] & 0x00FFFFFF) | (((w[:, 3] >> 16) & 0x000000FF) << 24)
    return p2


def quantize_cf3_d4_group4(
    w_g: np.ndarray, s_sub: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize [M, 4] weights with per-row scale s_sub [M, 1] onto CF3 D4 even-parity lattice.

    Returns (codes [M, 4] uint8, Wq [M, 4] float32).
    """
    inv = np.where(s_sub > 1e-12, 1.0 / np.maximum(s_sub, 1e-12), 0.0)
    u = w_g * inv
    q = np.searchsorted(CF3_MIDS, u).astype(np.uint8)  # [M, 4] in 0..7
    parity = (q[:, 0] ^ q[:, 1] ^ q[:, 2] ^ q[:, 3]) & 1
    odd_idx = np.nonzero(parity)[0]
    if odd_idx.size > 0:
        u_o = u[odd_idx]
        q_o = q[odd_idx]
        q_alt = q_o ^ 1
        err_cur = (u_o - CF3_LUT[q_o]) ** 2
        err_alt = (u_o - CF3_LUT[q_alt]) ** 2
        delta = err_alt - err_cur  # [K, 4]
        best_j = np.argmin(delta, axis=1)
        q[odd_idx, best_j] = q_alt[np.arange(odd_idx.size), best_j]
    wq = CF3_LUT[q] * s_sub
    return q, wq


# ============================================================================
# Optimal scale search (unclipped alpha in [0.78, 1.15] + coordinate descent)
# ============================================================================

def find_optimal_int_scales_unclipped(
    w_blk: np.ndarray, imat_blk: np.ndarray, qmin: int, qmax: int, n_steps: int = 9
) -> np.ndarray:
    amax = np.max(np.abs(w_blk), axis=-1)
    denom = float(max(abs(qmin), abs(qmax)))  # unclipped denom = qmax
    s0 = np.maximum(amax / denom, 0.0)
    best_s = s0.copy()
    best_err = np.full(s0.shape, np.inf, dtype=np.float32)

    for a in np.linspace(0.78, 1.15, n_steps, dtype=np.float32):
        sc = s0 * a
        inv = np.where(sc > 0.0, 1.0 / np.maximum(sc, 1e-30), 0.0)
        q = np.clip(np.rint(w_blk * inv[:, None]), qmin, qmax)
        diff = w_blk - q * sc[:, None]
        err = np.sum(imat_blk * (diff * diff), axis=-1)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_s = np.where(better, sc, best_s)
    return best_s


def find_optimal_cf3_scales_unclipped(
    w_blk: np.ndarray, imat_blk: np.ndarray, n_steps: int = 9
) -> np.ndarray:
    amax = np.max(np.abs(w_blk), axis=-1)
    s0 = np.maximum(amax, 0.0)
    best_s = s0.copy()
    best_err = np.full(s0.shape, np.inf, dtype=np.float32)

    for a in np.linspace(0.78, 1.15, n_steps, dtype=np.float32):
        sc = s0 * a
        inv = np.where(sc > 1e-12, 1.0 / np.maximum(sc, 1e-12), 0.0)
        q = np.searchsorted(CF3_MIDS, w_blk * inv[:, None]).astype(np.uint8)
        diff = w_blk - CF3_LUT[q] * sc[:, None]
        err = np.sum(imat_blk * (diff * diff), axis=-1)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_s = np.where(better, sc, best_s)
    return best_s


# ============================================================================
# Cholesky Hessian factorization (1-Cholesky upper-triangular U: U.T @ U = H^-1)
# ============================================================================

def compute_hessian_chol_inv(X: np.ndarray, damp_frac: float = 0.015) -> Tuple[np.ndarray, np.ndarray]:
    """Return (U [K, K] float32 upper-triangular with U.T @ U == inv(H), H_diag [K] float32)."""
    N, K = X.shape
    Xd = X.astype(np.float64, copy=False)
    H = (Xd.T @ Xd) / max(1, N)
    diag = np.diag(H).copy()
    mean_d = float(np.mean(diag)) if diag.size > 0 else 1.0
    lam = damp_frac * max(mean_d, 1e-12)
    H[np.arange(K), np.arange(K)] += lam
    h_diag = np.maximum(np.diag(H), 1e-12).astype(np.float32)

    try:
        L_rev = np.linalg.cholesky(H[::-1, ::-1])
        R = L_rev[::-1, ::-1]  # upper triangular: R @ R.T == H
        U = np.linalg.solve(R, np.eye(K, dtype=np.float64)).astype(np.float32)
        return U, h_diag
    except np.linalg.LinAlgError:
        # Diagonal fallback if Hessian is ill-conditioned
        inv_sqrt = (1.0 / np.sqrt(h_diag.astype(np.float64))).astype(np.float32)
        return np.diag(inv_sqrt), h_diag


# ============================================================================
# H_diag-weighted IQ3_300 codebook training
# ============================================================================

def train_iq3_lut_weighted(
    W: np.ndarray, h_diag: np.ndarray, seed: int = 42
) -> np.ndarray:
    rows, cols = W.shape
    rng = np.random.default_rng(seed)
    max_rows = min(rows, 512)
    row_idx = rng.choice(rows, size=max_rows, replace=False) if rows > max_rows else np.arange(rows)
    ws = W[row_idx].reshape(-1, 32)
    hd = np.broadcast_to(h_diag.reshape(1, -1, 32), (max_rows, cols // 32, 32)).reshape(-1, 32)
    amax = np.max(np.abs(ws), axis=-1, keepdims=True)
    valid = amax[:, 0] > 1e-12
    ws_norm = np.abs(ws[valid]) / np.maximum(amax[valid], 1e-12)
    weights = (amax[valid] ** 2) * hd[valid]
    vecs = ws_norm.reshape(-1, 4)
    w4 = weights.reshape(-1, 4)

    if vecs.shape[0] > 32768:
        sub = rng.choice(vecs.shape[0], size=32768, replace=False)
        vecs = vecs[sub]
        w4 = w4[sub]

    n_c = 128
    idx_init = rng.choice(vecs.shape[0], size=min(n_c, vecs.shape[0]), replace=False)
    C = np.zeros((n_c, 4), dtype=np.float32)
    C[: idx_init.size] = vecs[idx_init]
    C[0] = 0.0
    C2 = C * C

    for _ in range(8):
        scores = -2.0 * ((vecs * w4) @ C.T) + (w4 @ C2.T)
        assign = np.argmin(scores, axis=1)
        new_C = np.zeros_like(C)
        den = np.zeros_like(C)
        for d in range(4):
            new_C[:, d] = np.bincount(assign, weights=w4[:, d] * vecs[:, d], minlength=n_c)
            den[:, d] = np.bincount(assign, weights=w4[:, d], minlength=n_c)
        ok = den > 1e-12
        C[ok] = new_C[ok] / den[ok]
        C[0] = 0.0
        C2 = C * C

    return np.clip(np.rint(C * 127.0), 0, 127).astype(np.int8)


# ============================================================================
# 4-column Block-Cholesky-GPTQ quantizers
# ============================================================================

def quantize_q4_k32_gptq(
    W: np.ndarray, U: np.ndarray, h_diag: np.ndarray
) -> Tuple[bytes, int, int, int, np.ndarray]:
    """Quantize [M, K] to Q4_K32 with 4-col Block-Cholesky-GPTQ. Returns (payload, num_sb, scales_off, aux_off, Wq)."""
    M, K = W.shape
    assert K % 128 == 0
    sb_per_row = K // 128
    num_sb = M * sb_per_row
    W_work = W.astype(np.float32, copy=True)
    Wq = np.empty_like(W_work)

    p0_sb = np.empty((M, sb_per_row, 16), dtype="<u4")
    p1_sb = np.empty((M, sb_per_row), dtype="<u4")

    for sb_idx, c0 in enumerate(range(0, K, 128)):
        W_sb = W_work[:, c0 : c0 + 128]
        h_sb = h_diag[c0 : c0 + 128].reshape(1, 4, 32)
        s_opt = find_optimal_int_scales_unclipped(W_sb.reshape(-1, 32), np.broadcast_to(h_sb, (M, 4, 32)).reshape(-1, 32), -8, 7, n_steps=9).reshape(M, 4)
        ksc, s_eff = pack_k32_scales(s_opt)
        p1_sb[:, sb_idx] = ksc

        q_sb = np.empty((M, 128), dtype=np.uint8)
        Err_sb = np.empty((M, 128), dtype=np.float32)

        for g in range(32):
            c = c0 + 4 * g
            sub_b = g >> 3
            s_g = s_eff[:, sub_b : sub_b + 1]
            inv_g = np.where(s_g > 0.0, 1.0 / np.maximum(s_g, 1e-30), 0.0)
            W_g = W_work[:, c : c + 4]
            q_g = np.clip(np.rint(W_g * inv_g), -8, 7).astype(np.int32)
            Wq_g = q_g.astype(np.float32) * s_g
            q_sb[:, 4 * g : 4 * g + 4] = (q_g + 8).astype(np.uint8)
            Wq[:, c : c + 4] = Wq_g

            E_g = W_g - Wq_g
            U_gg = U[c : c + 4, c : c + 4]
            Err_g = E_g @ np.linalg.inv(U_gg)
            Err_sb[:, 4 * g : 4 * g + 4] = Err_g
            if c + 4 < c0 + 128:
                W_work[:, c + 4 : c0 + 128] -= Err_g @ U[c : c + 4, c + 4 : c0 + 128]

        if c0 + 128 < K:
            W_work[:, c0 + 128 :] -= Err_sb @ U[c0 : c0 + 128, c0 + 128 :]

        p0_sb[:, sb_idx, :] = pack_nibbles_q4s(q_sb).reshape(M, 16)

    p0 = pad256(p0_sb.tobytes())
    p1 = pad256(p1_sb.tobytes())
    return p0 + p1, num_sb, len(p0), 0, Wq


def quantize_q5_s32_f16_gptq(
    W: np.ndarray, U: np.ndarray, h_diag: np.ndarray
) -> Tuple[bytes, int, int, int, np.ndarray]:
    """Quantize [M, K] to Q5_S32_F16 with 4-col Block-Cholesky-GPTQ."""
    M, K = W.shape
    assert K % 128 == 0
    nb_per_row = K // 32
    nb_total = M * nb_per_row
    W_work = W.astype(np.float32, copy=True)
    Wq = np.empty_like(W_work)

    lo4_sb = np.empty((M, nb_per_row, 4), dtype="<u4")
    sc_sb = np.empty((M, nb_per_row), dtype="<u2")
    hi1_sb = np.empty((M, nb_per_row), dtype="<u4")

    for sb_idx, c0 in enumerate(range(0, K, 128)):
        W_sb = W_work[:, c0 : c0 + 128]
        h_sb = h_diag[c0 : c0 + 128].reshape(1, 4, 32)
        s_opt = find_optimal_int_scales_unclipped(W_sb.reshape(-1, 32), np.broadcast_to(h_sb, (M, 4, 32)).reshape(-1, 32), -16, 15, n_steps=7).reshape(M, 4)
        s_f16 = np.clip(s_opt, 0.0, 65504.0).astype(np.float16)
        s_eff = s_f16.astype(np.float32)
        sc_sb[:, sb_idx * 4 : sb_idx * 4 + 4] = s_f16.view("<u2")

        q_sb = np.empty((M, 128), dtype=np.uint8)
        Err_sb = np.empty((M, 128), dtype=np.float32)

        for g in range(32):
            c = c0 + 4 * g
            sub_b = g >> 3
            s_g = s_eff[:, sub_b : sub_b + 1]
            inv_g = np.where(s_g > 0.0, 1.0 / np.maximum(s_g, 1e-30), 0.0)
            W_g = W_work[:, c : c + 4]
            q_g = np.clip(np.rint(W_g * inv_g), -16, 15).astype(np.int32)
            Wq_g = q_g.astype(np.float32) * s_g
            q_sb[:, 4 * g : 4 * g + 4] = (q_g + 16).astype(np.uint8)
            Wq[:, c : c + 4] = Wq_g

            E_g = W_g - Wq_g
            Err_g = E_g @ np.linalg.inv(U[c : c + 4, c : c + 4])
            Err_sb[:, 4 * g : 4 * g + 4] = Err_g
            if c + 4 < c0 + 128:
                W_work[:, c + 4 : c0 + 128] -= Err_g @ U[c : c + 4, c + 4 : c0 + 128]

        if c0 + 128 < K:
            W_work[:, c0 + 128 :] -= Err_sb @ U[c0 : c0 + 128, c0 + 128 :]

        lo4_sb[:, sb_idx * 4 : sb_idx * 4 + 4, :] = pack_nibbles_q4s(q_sb & 0xF).reshape(M, 4, 4)
        hi1_sb[:, sb_idx * 4 : sb_idx * 4 + 4] = pack_hi1_bits((q_sb >> 4) & 1).reshape(M, 4)

    p0 = pad256(lo4_sb.tobytes())
    p1 = pad256(sc_sb.tobytes())
    p2 = pad256(hi1_sb.tobytes())
    return p0 + p1 + p2, nb_total, len(p0), len(p0) + len(p1), Wq


def _pack_cf3_300_from_codes(q_all: np.ndarray, uf_ksc: np.ndarray) -> Tuple[bytes, int, int, int]:
    """Pack [M, K] uint8 CF3 D4 codes and [M, K//128] uint32 uf_ksc into CF3_300 payload."""
    M, K = q_all.shape
    sb_per_row = K // 128
    num_sb = M * sb_per_row
    w0, w1, w2_24 = pack_cf3_300_32(q_all.reshape(-1, 32))
    lo = np.stack([w0, w1], axis=1).astype("<u4")  # [num_sb*4, 2]
    p2 = pack_cf3_300_p2(w2_24.reshape(num_sb, 4))
    p0_b = pad256(lo.tobytes())
    p1_b = pad256(uf_ksc.astype("<u4").tobytes())
    p2_b = pad256(p2.tobytes())
    return p0_b + p1_b + p2_b, num_sb, len(p0_b), len(p0_b) + len(p1_b)


def quantize_cf3_300_gptq(
    W: np.ndarray, U: np.ndarray, h_diag: np.ndarray
) -> Tuple[bytes, int, int, int, np.ndarray, np.ndarray, np.ndarray]:
    """Quantize [M, K] to CF3_300 with 4-col Block-Cholesky-GPTQ.

    Returns (payload, num_sb, scales_off, aux_off, Wq, q_all, uf_ksc).
    """
    M, K = W.shape
    assert K % 128 == 0
    sb_per_row = K // 128
    W_work = W.astype(np.float32, copy=True)
    Wq = np.empty_like(W_work)
    q_all = np.empty((M, K), dtype=np.uint8)
    uf_ksc = np.empty((M, sb_per_row), dtype="<u4")

    for sb_idx, c0 in enumerate(range(0, K, 128)):
        W_sb = W_work[:, c0 : c0 + 128]
        h_sb = h_diag[c0 : c0 + 128].reshape(1, 4, 32)
        s_opt = find_optimal_cf3_scales_unclipped(
            W_sb.reshape(-1, 32),
            np.broadcast_to(h_sb, (M, 4, 32)).reshape(-1, 32),
            n_steps=9,
        ).reshape(M, 4)
        ksc, s_eff = pack_uf12_4x5_scales(s_opt)
        uf_ksc[:, sb_idx] = ksc

        Err_sb = np.empty((M, 128), dtype=np.float32)
        for g in range(32):
            c = c0 + 4 * g
            sub_b = g >> 3
            s_g = s_eff[:, sub_b : sub_b + 1]
            W_g = W_work[:, c : c + 4]
            q_g, Wq_g = quantize_cf3_d4_group4(W_g, s_g)
            q_all[:, c : c + 4] = q_g
            Wq[:, c : c + 4] = Wq_g

            E_g = W_g - Wq_g
            Err_g = E_g @ np.linalg.inv(U[c : c + 4, c : c + 4])
            Err_sb[:, 4 * g : 4 * g + 4] = Err_g
            if c + 4 < c0 + 128:
                W_work[:, c + 4 : c0 + 128] -= Err_g @ U[c : c + 4, c + 4 : c0 + 128]

        if c0 + 128 < K:
            W_work[:, c0 + 128 :] -= Err_sb @ U[c0 : c0 + 128, c0 + 128 :]

    pl, num_sb, so, ao = _pack_cf3_300_from_codes(q_all, uf_ksc)
    return pl, num_sb, so, ao, Wq, q_all, uf_ksc


def quantize_down_split_gptq(
    W: np.ndarray, U: np.ndarray, h_diag: np.ndarray, k_hi: int
) -> Tuple[Tuple[bytes, int, int, int], Tuple[bytes, int, int, int], np.ndarray]:
    """Single unified [M, K] Block-GPTQ sweep for split down_proj:
      [0 .. k_hi-1]  -> Q4_K32 (DOWN_PROJ_HI)
      [k_hi .. K-1]  -> CF3_300 (DOWN_PROJ)
    """
    M, K = W.shape
    assert k_hi % 128 == 0 and (K - k_hi) % 128 == 0
    W_work = W.astype(np.float32, copy=True)
    Wq = np.empty_like(W_work)

    # HI part: Q4_K32
    sb_hi = k_hi // 128
    hi_p0 = np.empty((M, sb_hi, 16), dtype="<u4")
    hi_p1 = np.empty((M, sb_hi), dtype="<u4")

    # LO part: CF3_300
    sb_lo = (K - k_hi) // 128
    lo_q = np.empty((M, K - k_hi), dtype=np.uint8)
    lo_ksc = np.empty((M, sb_lo), dtype="<u4")

    for sb_idx, c0 in enumerate(range(0, K, 128)):
        is_hi = c0 < k_hi
        W_sb = W_work[:, c0 : c0 + 128]
        h_sb = np.broadcast_to(h_diag[c0 : c0 + 128].reshape(1, 4, 32), (M, 4, 32)).reshape(-1, 32)
        Err_sb = np.empty((M, 128), dtype=np.float32)

        if is_hi:
            s_opt = find_optimal_int_scales_unclipped(W_sb.reshape(-1, 32), h_sb, -8, 7, n_steps=9).reshape(M, 4)
            ksc, s_eff = pack_k32_scales(s_opt)
            hi_p1[:, sb_idx] = ksc
            q_sb = np.empty((M, 128), dtype=np.uint8)
            for g in range(32):
                c = c0 + 4 * g
                s_g = s_eff[:, (g >> 3) : (g >> 3) + 1]
                inv_g = np.where(s_g > 0.0, 1.0 / np.maximum(s_g, 1e-30), 0.0)
                W_g = W_work[:, c : c + 4]
                q_g = np.clip(np.rint(W_g * inv_g), -8, 7).astype(np.int32)
                Wq_g = q_g.astype(np.float32) * s_g
                q_sb[:, 4 * g : 4 * g + 4] = (q_g + 8).astype(np.uint8)
                Wq[:, c : c + 4] = Wq_g
                Err_g = (W_g - Wq_g) @ np.linalg.inv(U[c : c + 4, c : c + 4])
                Err_sb[:, 4 * g : 4 * g + 4] = Err_g
                if c + 4 < c0 + 128:
                    W_work[:, c + 4 : c0 + 128] -= Err_g @ U[c : c + 4, c + 4 : c0 + 128]
            hi_p0[:, sb_idx, :] = pack_nibbles_q4s(q_sb).reshape(M, 16)
        else:
            lo_idx = sb_idx - sb_hi
            s_opt = find_optimal_cf3_scales_unclipped(W_sb.reshape(-1, 32), h_sb, n_steps=9).reshape(M, 4)
            ksc, s_eff = pack_uf12_4x5_scales(s_opt)
            lo_ksc[:, lo_idx] = ksc
            for g in range(32):
                c = c0 + 4 * g
                s_g = s_eff[:, (g >> 3) : (g >> 3) + 1]
                W_g = W_work[:, c : c + 4]
                q_g, Wq_g = quantize_cf3_d4_group4(W_g, s_g)
                lo_q[:, (c - k_hi) : (c - k_hi) + 4] = q_g
                Wq[:, c : c + 4] = Wq_g
                Err_g = (W_g - Wq_g) @ np.linalg.inv(U[c : c + 4, c : c + 4])
                Err_sb[:, 4 * g : 4 * g + 4] = Err_g
                if c + 4 < c0 + 128:
                    W_work[:, c + 4 : c0 + 128] -= Err_g @ U[c : c + 4, c + 4 : c0 + 128]

        if c0 + 128 < K:
            W_work[:, c0 + 128 :] -= Err_sb @ U[c0 : c0 + 128, c0 + 128 :]

    hi_p0_b = pad256(hi_p0.tobytes())
    hi_p1_b = pad256(hi_p1.tobytes())
    hi_tuple = (hi_p0_b + hi_p1_b, M * sb_hi, len(hi_p0_b), 0)
    lo_tuple = _pack_cf3_300_from_codes(lo_q, lo_ksc)
    return hi_tuple, lo_tuple, Wq


def quantize_iq3_300_gptq(
    W: np.ndarray, U: np.ndarray, h_diag: np.ndarray, seed: int = 42
) -> Tuple[bytes, int, int, int, np.ndarray]:
    """Quantize [M, K] to IQ3_300 with H_diag-weighted LUT + BLAS matmul 4D-NN + 4-col Block-GPTQ."""
    M, K = W.shape
    assert K % 128 == 0
    sb_per_row = K // 128
    num_sb = M * sb_per_row

    lut_i8 = train_iq3_lut_weighted(W, h_diag, seed=seed)
    lut_f = lut_i8.astype(np.float32) * (1.0 / 127.0)  # [128, 4]
    lut_f2 = lut_f * lut_f  # [128, 4]

    W_work = W.astype(np.float32, copy=True)
    Wq = np.empty_like(W_work)

    p0_sb = np.empty((M, sb_per_row, 32), dtype=np.uint8)
    p1_sb = np.empty((M, sb_per_row), dtype="<u4")
    s123_sb = np.empty((M, sb_per_row, 3), dtype="<u4")
    shifts32 = np.arange(32, dtype=np.uint32)[None, :]

    for sb_idx, c0 in enumerate(range(0, K, 128)):
        W_sb = W_work[:, c0 : c0 + 128]
        mag_sb = np.abs(W_sb).reshape(M, 4, 8, 4)
        s_init = np.max(mag_sb, axis=(2, 3))  # [M, 4]
        ksc, s_eff = pack_k32_scales(s_init)
        p1_sb[:, sb_idx] = ksc

        idx_sb = np.empty((M, 32), dtype=np.uint8)
        signs_sb = np.empty((M, 32, 4), dtype=np.uint8)
        Err_sb = np.empty((M, 128), dtype=np.float32)

        for g in range(32):
            c = c0 + 4 * g
            sub_b = g >> 3
            s_g = s_eff[:, sub_b : sub_b + 1]
            inv_g = np.where(s_g > 1e-12, 1.0 / np.maximum(s_g, 1e-12), 0.0)
            W_g = W_work[:, c : c + 4]
            sg = (W_g < 0.0).astype(np.uint8)
            u_g = np.abs(W_g) * inv_g  # [M, 4]
            omega = h_diag[c : c + 4]  # [4]

            # BLAS matmul [M, 4] @ [4, 128] instead of slow 3D broadcast [M, 128, 4]
            scores = -2.0 * ((u_g * omega[None, :]) @ lut_f.T) + (omega[None, :] @ lut_f2.T)
            idx_g = np.argmin(scores, axis=1).astype(np.uint8)
            c_vec = lut_f[idx_g] * s_g
            Wq_g = np.where(sg != 0, -c_vec, c_vec)

            idx_sb[:, g] = idx_g
            signs_sb[:, g, :] = sg
            Wq[:, c : c + 4] = Wq_g

            Err_g = (W_g - Wq_g) @ np.linalg.inv(U[c : c + 4, c : c + 4])
            Err_sb[:, 4 * g : 4 * g + 4] = Err_g
            if c + 4 < c0 + 128:
                W_work[:, c + 4 : c0 + 128] -= Err_g @ U[c : c + 4, c + 4 : c0 + 128]

        if c0 + 128 < K:
            W_work[:, c0 + 128 :] -= Err_sb @ U[c0 : c0 + 128, c0 + 128 :]

        p0_sb[:, sb_idx, :] = (idx_sb & 0x7F) | (signs_sb[:, :, 0] << 7)
        for k in range(3):
            sk = signs_sb[:, :, k + 1].astype(np.uint32)
            s123_sb[:, sb_idx, k] = np.bitwise_or.reduce(sk << shifts32, axis=1)

    p0 = pad256(p0_sb.tobytes())
    p1 = pad256(p1_sb.tobytes())
    lut_bytes = lut_i8.tobytes()
    assert len(lut_bytes) == 512
    p2 = lut_bytes + pad256(s123_sb.tobytes())
    return p0 + p1 + p2, num_sb, len(p0), len(p0) + len(p1), Wq


# ============================================================================
# TIERED_VOCAB_V4 (Q5_K32 + Q4_K32 + CF3_300, diagonal imatrix weighting)
# ============================================================================

def select_tiered_vocab_v4(
    tokenizer_json_path: Optional[Path],
    cal_token_ids: np.ndarray,
    cal_token_counts: np.ndarray,
    row_norms: np.ndarray,
    vocab_size: int,
    active_vocab_size: int,
    tier_h_rows: int,
    tier_m_rows: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rank active tokens by Special/ASCII + corpus_freq_bonus * ||w_v||_im_final.

    Returns (row_map [V] uint32, inv_map [V] uint32).
    """
    freq = np.zeros(vocab_size, dtype=np.float32)
    valid = (cal_token_ids >= 0) & (cal_token_ids < active_vocab_size)
    freq[cal_token_ids[valid]] = cal_token_counts[valid].astype(np.float32)

    priority = np.zeros(vocab_size, dtype=np.float64)
    if tokenizer_json_path is not None and tokenizer_json_path.exists():
        data = json.loads(tokenizer_json_path.read_text(encoding="utf-8"))
        vocab: Dict[str, int] = data["model"]["vocab"]
        added = data.get("added_tokens", [])
        b2u = bytes_to_unicode()
        u2b = {v: k for k, v in b2u.items()}
        for a in added:
            tid = int(a["id"])
            if 0 <= tid < active_vocab_size:
                priority[tid] = 1e9
        for tok_str, tid in vocab.items():
            if 0 <= tid < active_vocab_size:
                bs = bytes(u2b[ch] for ch in tok_str if ch in u2b)
                if len(bs) == 1:
                    priority[tid] = max(priority[tid], 1e8)

    # Corpus frequency bonus * ||w_v||_{im_final}
    scores = priority + (1.0 + np.log1p(freq)) * row_norms.astype(np.float64)
    # Inactive padding rows strictly last
    scores[active_vocab_size:] = -1.0

    inv_map = np.argsort(-scores, kind="stable").astype("<u4")
    row_map = np.empty(vocab_size, dtype="<u4")
    h_ids = inv_map[:tier_h_rows]
    m_ids = inv_map[tier_h_rows : tier_h_rows + tier_m_rows]
    l_ids = inv_map[tier_h_rows + tier_m_rows :]
    row_map[h_ids] = np.arange(tier_h_rows, dtype=np.uint32)
    row_map[m_ids] = (1 << 30) | np.arange(tier_m_rows, dtype=np.uint32)
    row_map[l_ids] = (2 << 30) | np.arange(len(l_ids), dtype=np.uint32)
    return row_map, inv_map


def _quantize_q5_k32_diag(W: np.ndarray, im_w: np.ndarray) -> Tuple[bytes, bytes, bytes]:
    rows, cols = W.shape
    sb_per_row = cols // 128
    im_row = np.broadcast_to(im_w.reshape(1, sb_per_row, 4, 32), (rows, sb_per_row, 4, 32))
    wc = W.reshape(-1, 32)
    ic = im_row.reshape(-1, 32)
    s_opt = find_optimal_int_scales_unclipped(wc, ic, -16, 15, n_steps=7).reshape(-1, 4)
    ksc, s_eff = pack_k32_scales(s_opt)
    inv = np.where(s_eff.reshape(-1, 1) > 0.0, 1.0 / np.maximum(s_eff.reshape(-1, 1), 1e-30), 0.0)
    q = (np.clip(np.rint(wc * inv), -16, 15).astype(np.int32) + 16).astype(np.uint8)
    return (
        pad256(pack_nibbles_q4s(q & 0xF).tobytes()),
        pad256(ksc.tobytes()),
        pad256(pack_hi1_bits((q >> 4) & 1).tobytes()),
    )


def _quantize_q4_k32_diag(W: np.ndarray, im_w: np.ndarray) -> Tuple[bytes, bytes]:
    rows, cols = W.shape
    sb_per_row = cols // 128
    im_row = np.broadcast_to(im_w.reshape(1, sb_per_row, 4, 32), (rows, sb_per_row, 4, 32))
    wc = W.reshape(-1, 32)
    ic = im_row.reshape(-1, 32)
    s_opt = find_optimal_int_scales_unclipped(wc, ic, -8, 7, n_steps=9).reshape(-1, 4)
    ksc, s_eff = pack_k32_scales(s_opt)
    inv = np.where(s_eff.reshape(-1, 1) > 0.0, 1.0 / np.maximum(s_eff.reshape(-1, 1), 1e-30), 0.0)
    q = (np.clip(np.rint(wc * inv), -8, 7).astype(np.int32) + 8).astype(np.uint8)
    return pad256(pack_nibbles_q4s(q).tobytes()), pad256(ksc.tobytes())


def _quantize_cf3_300_diag(W: np.ndarray, im_w: np.ndarray, chunk_rows: int = 4096) -> Tuple[bytes, bytes, bytes]:
    if W.shape[0] > chunk_rows:
        b0, b1, b2 = bytearray(), bytearray(), bytearray()
        for r0 in range(0, W.shape[0], chunk_rows):
            p0, p1, p2 = _quantize_cf3_300_diag_chunk(W[r0:r0+chunk_rows], im_w)
            b0.extend(p0); b1.extend(p1); b2.extend(p2)
        return pad256(bytes(b0)), pad256(bytes(b1)), pad256(bytes(b2))
    p0, p1, p2 = _quantize_cf3_300_diag_chunk(W, im_w)
    return pad256(p0), pad256(p1), pad256(p2)

def _quantize_cf3_300_diag_chunk(W: np.ndarray, im_w: np.ndarray) -> Tuple[bytes, bytes, bytes]:
    rows, cols = W.shape
    sb_per_row = cols // 128
    num_sb = rows * sb_per_row
    im_row = np.broadcast_to(im_w.reshape(1, sb_per_row, 4, 32), (rows, sb_per_row, 4, 32))
    wc = W.reshape(-1, 32)
    ic = im_row.reshape(-1, 32)
    s_opt = find_optimal_cf3_scales_unclipped(wc, ic, n_steps=9).reshape(-1, 4)
    uf_ksc, s_eff = pack_uf12_4x5_scales(s_opt)
    q_all = np.empty((rows, cols), dtype=np.uint8)
    s_flat = s_eff.reshape(rows, sb_per_row, 4)
    for g4 in range(cols // 4):
        sb = g4 >> 5
        b = (g4 >> 3) & 3
        s_g = s_flat[:, sb, b : b + 1]
        qg, _ = quantize_cf3_d4_group4(W[:, g4 * 4 : g4 * 4 + 4], s_g)
        q_all[:, g4 * 4 : g4 * 4 + 4] = qg
    w0, w1, w2_24 = pack_cf3_300_32(q_all.reshape(-1, 32))
    lo = np.stack([w0, w1], axis=1).astype("<u4")
    p2 = pack_cf3_300_p2(w2_24.reshape(num_sb, 4))
    return lo.tobytes(), uf_ksc.tobytes(), p2.tobytes()


def export_tiered_vocab_v4(
    W_emb: np.ndarray,
    tokenizer_json_path: Optional[Path],
    cal_token_ids: np.ndarray,
    cal_token_counts: np.ndarray,
    im_final: np.ndarray,
    active_vocab_size: int,
    tier_h_rows: int,
    tier_m_rows: int,
) -> Tuple[bytes, int, int, int]:
    V, H = W_emb.shape
    W = np.asarray(W_emb, dtype=np.float32)
    if active_vocab_size < V:
        W[active_vocab_size:] = 0.0

    im_mean = float(np.mean(im_final)) if im_final.size > 0 else 1.0
    im_w = (1.0 + im_final / max(im_mean, 1e-12)).astype(np.float32)
    row_norms = np.sqrt(np.sum((W * W) * im_w[None, :], axis=1))

    row_map, inv_map = select_tiered_vocab_v4(
        tokenizer_json_path, cal_token_ids, cal_token_counts, row_norms, V, active_vocab_size, tier_h_rows, tier_m_rows
    )
    h_ids = inv_map[:tier_h_rows]
    m_ids = inv_map[tier_h_rows : tier_h_rows + tier_m_rows]
    l_ids = inv_map[tier_h_rows + tier_m_rows :]

    h_lo4, h_ksc, h_hi1 = _quantize_q5_k32_diag(W[h_ids], im_w)
    m_qs, m_ksc = _quantize_q4_k32_diag(W[m_ids], im_w)
    l_lo, l_ksc, l_p2 = _quantize_cf3_300_diag(W[l_ids], im_w)

    p_rm = pad256(row_map.tobytes())
    p_im = pad256(inv_map.tobytes())
    tier_h_off = len(p_rm) + len(p_im)
    tier_l_off = tier_h_off + len(h_lo4) + len(h_ksc) + len(h_hi1) + len(m_qs) + len(m_ksc)
    payload = p_rm + p_im + h_lo4 + h_ksc + h_hi1 + m_qs + m_ksc + l_lo + l_ksc + l_p2
    return payload, tier_h_rows, tier_h_off, tier_l_off


# ============================================================================
# Dry-run exact byte-budget check for Qwen3.5-4B
# ============================================================================

def _sz_q4_k32(r: int, c: int) -> int:
    sb = r * (c // 128)
    return align256(sb * 64) + align256(sb * 4)


def _sz_q5_s32_f16(r: int, c: int) -> int:
    nb = r * (c // 32)
    return align256(nb * 16) + align256(nb * 2) + align256(nb * 4)


def _sz_iq3_300(r: int, c: int) -> int:
    sb = r * (c // 128)
    return align256(sb * 32) + align256(sb * 4) + 512 + align256(sb * 12)


def _sz_cf3_300(r: int, c: int) -> int:
    sb = r * (c // 128)
    return align256(sb * 32) + align256(sb * 4) + align256(sb * 12)


def _sz_tiered_vocab_v4(v: int, h: int, th: int, tm: int) -> int:
    tl = v - th - tm
    sbp = h // 128
    sbh, sbm, sbl = th * sbp, tm * sbp, tl * sbp
    return (
        align256(v * 4) * 2
        + align256(sbh * 64) + align256(sbh * 4) + align256(sbh * 16)
        + align256(sbm * 64) + align256(sbm * 4)
        + align256(sbl * 32) + align256(sbl * 4) + align256(sbl * 12)
    )


def dry_run_budget(model_dir: Path, tier_h_rows: int = 16384, tier_m_rows: int = 16384, k_hi: int = 2048) -> None:
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg["text_config"]
    V = int(tcfg["vocab_size"])
    H = int(tcfg["hidden_size"])
    I = int(tcfg["intermediate_size"])
    L = int(tcfg["num_hidden_layers"])
    nH = int(tcfg["num_attention_heads"])
    nKV = int(tcfg["num_key_value_heads"])
    D = int(tcfg["head_dim"])
    lin_nk = int(tcfg["linear_num_key_heads"])
    lin_nv = int(tcfg["linear_num_value_heads"])
    lin_dk = int(tcfg["linear_key_head_dim"])
    lin_dv = int(tcfg["linear_value_head_dim"])
    lin_k = int(tcfg["linear_conv_kernel_dim"])
    key_dim = lin_nk * lin_dk
    val_dim = lin_nv * lin_dv
    conv_dim = 2 * key_dim + val_dim
    layer_types = tcfg["layer_types"]
    n_lin = sum(1 for lt in layer_types if lt == "linear_attention")
    n_full = L - n_lin

    num_tensors = 2 + n_lin * 13 + n_full * 12 + max(0, L - 4)  # +1 DOWN_PROJ_HI on L2..L-3
    data_offset = align256(256 + num_tensors * 64)

    groups: Dict[str, int] = {}
    groups["embed_v4"] = _sz_tiered_vocab_v4(V, H, tier_h_rows, tier_m_rows)
    groups["norms_fp32"] = align256(H * 4) * (1 + 2 * L) + n_full * 2 * align256(D * 4)
    groups["ssm_q4_k32"] = n_lin * (_sz_q4_k32(conv_dim, H) + _sz_q4_k32(H, val_dim))
    groups["ssm_z_cf3"] = n_lin * _sz_cf3_300(val_dim, H)
    groups["ssm_ba_fp16"] = n_lin * align256(2 * lin_nv * H * 2)
    groups["ssm_fp32"] = n_lin * (align256(conv_dim * lin_k * 4) + 2 * align256(lin_nv * 4) + align256(val_dim * 4))
    groups["attn_qo_q4"] = n_full * (_sz_q4_k32(nH * D, H) + _sz_q4_k32(H, nH * D))
    groups["attn_gate_cf3"] = n_full * _sz_cf3_300(nH * D, H)
    groups["attn_kv_q5"] = n_full * 2 * _sz_q5_s32_f16(nKV * D, H)
    groups["ffn_gateup_iq3"] = L * 2 * _sz_iq3_300(I, H)
    groups["ffn_down_bnd_q4"] = 4 * _sz_q4_k32(H, I)
    groups["ffn_down_hi_q4"] = max(0, L - 4) * _sz_q4_k32(H, k_hi)
    groups["ffn_down_lo_cf3"] = max(0, L - 4) * _sz_cf3_300(H, I - k_hi)

    total = data_offset + sum(groups.values())
    mib = total / (1024**2)
    print("================ .MXW V4.1 DRY-RUN BUDGET ================")
    print(f"Model      : {model_dir} (L={L}: {n_lin} lin, {n_full} full)")
    print(f"Tensors    : {num_tensors} (data_offset={data_offset} B)")
    for k, v in sorted(groups.items()):
        print(f"  {k:16s}: {v:13,d} B ({v / (1024**2):7.2f} MiB)")
    print(f"TOTAL SIZE : {total:,} B ({mib:.2f} MiB)  [budget <= 1720.00 MiB]")
    print("==========================================================")
    if mib > 1720.0:
        raise SystemExit(f"ERROR: v4.1 budget exceeded ({mib:.2f} MiB > 1720.00 MiB)!")


# ============================================================================
# Minimal .mxw FP32 reader for tiny synthetic 2-layer verification
# ============================================================================

class MxwFp32Reader:
    """Reads tensors from a synthetic FP32 .mxw fixture (e.g. synth_qwen35_fp32.mxw)."""

    def __init__(self, path: Path) -> None:
        self._buf = path.read_bytes()
        hdr = struct.unpack_from("<12I2f10I3Q2I4fI64s8I12s", self._buf, 0)
        self.V, self.H, self.I, self.L = hdr[4], hdr[5], hdr[6], hdr[7]
        self.nH, self.nKV, self.D, self.max_pos = hdr[8], hdr[9], hdr[10], hdr[11]
        self.rope_theta, self.eps = hdr[12], hdr[13]
        self.num_tensors = hdr[22]
        self.tbl_off = hdr[24]
        self.prf = hdr[31] if hdr[31] > 0.0 else 0.25
        self.layer_types = list(hdr[34][: self.L])
        self.lin_nk, self.lin_nv, self.lin_dk, self.lin_dv, self.lin_k = hdr[35:40]
        self.index: Dict[Tuple[int, int], Tuple[int, int, int, int, int]] = {}
        for i in range(self.num_tensors):
            d = struct.unpack_from("<Ii4I5Q", self._buf, self.tbl_off + i * 64)
            role, lidx, dtype, ndim, rows, cols, off, nbytes, _, _, _ = d
            self.index[(role, lidx)] = (dtype, ndim, rows, cols, off)

    def get(self, role: int, layer_idx: int = -1) -> np.ndarray:
        dtype, ndim, rows, cols, off = self.index[(role, layer_idx)]
        assert dtype == MXW_DTYPE_FP32, f"Expected FP32 fixture tensor, got dtype={dtype}"
        arr = np.frombuffer(self._buf, dtype="<f4", count=rows * cols, offset=off).copy()
        return arr.reshape(rows, cols) if ndim == 2 else arr.reshape(cols)


# ============================================================================
# Chained calibration + v4.1 export
# ============================================================================

def build_chained_corpus(
    tok: Optional[Qwen35TokenizerPy], target_tokens: int, vocab_size: int
) -> Tuple[List[int], List[int]]:
    """Build calibration tokens: 1x2048 contiguous long-context + 8x256 diverse segments."""
    if tok is None or target_tokens < 512:
        rng = np.random.default_rng(12345)
        ids = rng.integers(1, min(vocab_size, 1024), size=target_tokens).tolist()
        return ids, [target_tokens]

    segments = build_calibration_segments()
    seg_ids = [tok.encode(s) for s in segments]

    long_ids: List[int] = []
    ppl_path = Path("artifacts/ppl_eval.txt")
    if ppl_path.exists():
        long_ids = tok.encode(ppl_path.read_text(encoding="utf-8", errors="ignore"))
    if len(long_ids) < 2048:
        flat_rep = [t for s in seg_ids for t in s]
        while len(long_ids) < 2048:
            long_ids.extend(flat_rep)
    long_block = long_ids[: min(2048, target_tokens)]

    out_ids = list(long_block)
    seg_lens = [len(long_block)]
    rem = target_tokens - len(out_ids)
    si = 0
    while rem > 0:
        s = seg_ids[si % len(seg_ids)]
        si += 1
        take = min(256, rem, len(s))
        out_ids.extend(s[:take])
        seg_lens.append(take)
        rem -= take
    return out_ids, seg_lens


def run_export_v41(args: argparse.Namespace) -> None:
    t0 = time.monotonic()
    is_synth = args.synth_mxw is not None

    if is_synth:
        synth = MxwFp32Reader(args.synth_mxw)
        V, H, I, L = synth.V, synth.H, synth.I, synth.L
        nH, nKV, D, max_pos = synth.nH, synth.nKV, synth.D, synth.max_pos
        eps, rope_theta, prf = synth.eps, synth.rope_theta, synth.prf
        lin_nk, lin_nv, lin_dk, lin_dv, lin_k = synth.lin_nk, synth.lin_nv, synth.lin_dk, synth.lin_dv, synth.lin_k
        layer_types_u8 = synth.layer_types
        active_vocab = V
        tier_h_rows = min(args.tier_h_rows, max(1, V // 4))
        tier_m_rows = min(args.tier_m_rows, max(1, V // 4))
        k_hi = (I // 2) & ~127 if I < 4096 else 2048
        tok = None
        tok_json_path = None
        bnd_layers = {0, L - 1} if L <= 4 else {0, 1, L - 2, L - 1}
        hf_reader = None
    else:
        cfg = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
        tcfg = cfg["text_config"]
        V, H, I, L = int(tcfg["vocab_size"]), int(tcfg["hidden_size"]), int(tcfg["intermediate_size"]), int(tcfg["num_hidden_layers"])
        nH, nKV, D, max_pos = int(tcfg["num_attention_heads"]), int(tcfg["num_key_value_heads"]), int(tcfg["head_dim"]), int(tcfg["max_position_embeddings"])
        eps = float(tcfg["rms_norm_eps"])
        rope_theta = float(tcfg["rope_parameters"]["rope_theta"])
        prf = float(tcfg["rope_parameters"]["partial_rotary_factor"])
        lin_nk, lin_nv = int(tcfg["linear_num_key_heads"]), int(tcfg["linear_num_value_heads"])
        lin_dk, lin_dv = int(tcfg["linear_key_head_dim"]), int(tcfg["linear_value_head_dim"])
        lin_k = int(tcfg["linear_conv_kernel_dim"])
        layer_types_u8 = [MXW_LAYER_GATED_DELTANET if lt == "linear_attention" else MXW_LAYER_FULL_ATTENTION for lt in tcfg["layer_types"]]
        active_vocab = min(V, 248070)
        tier_h_rows = args.tier_h_rows
        tier_m_rows = args.tier_m_rows
        k_hi = 2048 if I >= 4096 else ((I // 2) & ~127)
        tok_json_path = args.model_dir / "tokenizer.json"
        tok = Qwen35TokenizerPy(tok_json_path)
        bnd_layers = {0, 1, L - 2, L - 1}
        synth = None
        hf_reader = SafeTensorsReader(args.model_dir)

    key_dim = lin_nk * lin_dk
    val_dim = lin_nv * lin_dv
    conv_dim = 2 * key_dim + val_dim

    flat_ids, seg_lens = build_chained_corpus(tok, args.calib_tokens, active_vocab)
    N = len(flat_ids)
    uniq_ids, uniq_counts = np.unique(np.array(flat_ids, dtype=np.uint32), return_counts=True)
    seg_offsets = [0]
    for sl in seg_lens:
        seg_offsets.append(seg_offsets[-1] + sl)
    seg_ropes = [compute_partial_rope_cos_sin(np.arange(sl), D, prf, rope_theta) for sl in seg_lens]

    split_layers = {l for l in range(L) if l not in bnd_layers}
    num_tensors = 2 + sum(13 if lt == MXW_LAYER_GATED_DELTANET else 12 for lt in layer_types_u8) + len(split_layers)
    tensor_table_offset = 256
    data_offset = align256(tensor_table_offset + num_tensors * 64)
    descs: List[Tuple[int, int, int, int, int, int, int, int, int, int, int]] = []
    role_bytes: Dict[str, int] = {}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "wb") as fout:
        fout.write(b"\x00" * data_offset)
        cur_off = data_offset

        def write_tensor(role: int, layer_idx: int, dtype: int, ndim: int, rows: int, cols: int,
                         payload: bytes, scales_off: int, num_blocks: int, aux_off: int, label: str) -> None:
            nonlocal cur_off
            assert (cur_off % 256) == 0 and (len(payload) % 256) == 0
            fout.write(payload)
            descs.append((role, layer_idx, dtype, ndim, rows, cols, cur_off, len(payload), scales_off, num_blocks, aux_off))
            cur_off += len(payload)
            role_bytes[label] = role_bytes.get(label, 0) + len(payload)

        def write_fp32(role: int, layer_idx: int, arr: np.ndarray, ndim: int, rows: int, cols: int, label: str) -> None:
            write_tensor(role, layer_idx, MXW_DTYPE_FP32, ndim, rows, cols, pad256(np.ascontiguousarray(arr, dtype="<f4").tobytes()), 0, 0, 0, label)

        def write_fp16(role: int, layer_idx: int, arr: np.ndarray, rows: int, cols: int, label: str) -> None:
            write_tensor(role, layer_idx, MXW_DTYPE_FP16, 2, rows, cols, pad256(np.ascontiguousarray(arr, dtype="<f2").tobytes()), 0, 0, 0, label)

        def get_w(role: int, l: int, hf_name: str) -> np.ndarray:
            if is_synth:
                return synth.get(role, l)  # type: ignore[union-attr]
            return hf_reader.get_fp32(hf_name)  # type: ignore[union-attr]

        # Initial embeddings for chained activation streaming
        W_emb = get_w(MXW_TENSOR_EMBED_TOKENS, -1, "model.language_model.embed_tokens.weight")
        x = W_emb[np.array(flat_ids)].copy()
        del W_emb

        # Defer tied embed_tokens write until we have final_norm imatrix (placeholder offset after loop)
        emb_placeholder_idx = -1
        fn_w = get_w(MXW_TENSOR_FINAL_NORM, -1, "model.language_model.norm.weight")
        write_fp32(MXW_TENSOR_FINAL_NORM, -1, fn_w, 1, 1, H, "norms_fp32")

        print(f"[v4.1] Chained calibration & GPTQ export: L={L}, N={N} tokens, k_hi={k_hi}", flush=True)

        for l in range(L):
            tl = time.monotonic()
            p = f"model.language_model.layers.{l}"
            lt = layer_types_u8[l]

            in_norm_w = get_w(MXW_TENSOR_INPUT_NORM, l, f"{p}.input_layernorm.weight")
            post_norm_w = get_w(MXW_TENSOR_POST_ATTN_NORM, l, f"{p}.post_attention_layernorm.weight")
            write_fp32(MXW_TENSOR_INPUT_NORM, l, in_norm_w, 1, 1, H, "norms_fp32")
            write_fp32(MXW_TENSOR_POST_ATTN_NORM, l, post_norm_w, 1, 1, H, "norms_fp32")

            h = rms_norm_zero_centered(x, in_norm_w, eps)
            U_in, hdiag_in = compute_hessian_chol_inv(h)

            if lt == MXW_LAYER_GATED_DELTANET:
                w_qkv = get_w(MXW_TENSOR_SSM_IN_QKV, l, f"{p}.linear_attn.in_proj_qkv.weight")
                pl, nb, so, ao, wq_qkv = quantize_q4_k32_gptq(w_qkv, U_in, hdiag_in)
                write_tensor(MXW_TENSOR_SSM_IN_QKV, l, MXW_DTYPE_Q4_K32, 2, w_qkv.shape[0], w_qkv.shape[1], pl, so, nb, ao, "ssm_q4_k32")
                mixed_qkv = h @ wq_qkv.T
                del w_qkv, wq_qkv, pl

                w_z = get_w(MXW_TENSOR_SSM_IN_Z, l, f"{p}.linear_attn.in_proj_z.weight")
                pl, nb, so, ao, wq_z, _, _ = quantize_cf3_300_gptq(w_z, U_in, hdiag_in)
                write_tensor(MXW_TENSOR_SSM_IN_Z, l, MXW_DTYPE_CF3_300, 2, w_z.shape[0], w_z.shape[1], pl, so, nb, ao, "ssm_z_cf3")
                z = (h @ wq_z.T).reshape(N, lin_nv, lin_dv)
                del w_z, wq_z, pl

                if is_synth:
                    wba = get_w(MXW_TENSOR_SSM_IN_BA, l, "")
                else:
                    wb = hf_reader.get_fp32(f"{p}.linear_attn.in_proj_b.weight")  # type: ignore[union-attr]
                    wa = hf_reader.get_fp32(f"{p}.linear_attn.in_proj_a.weight")  # type: ignore[union-attr]
                    wba = np.concatenate([wb, wa], axis=0)
                    del wb, wa
                write_fp16(MXW_TENSOR_SSM_IN_BA, l, wba, wba.shape[0], wba.shape[1], "ssm_ba_fp16")
                ba_out = h @ wba.astype(np.float16).astype(np.float32).T
                b_all = ba_out[:, :lin_nv]
                a_all = ba_out[:, lin_nv:]
                del wba, ba_out

                conv_w = get_w(MXW_TENSOR_SSM_CONV1D, l, f"{p}.linear_attn.conv1d.weight").reshape(conv_dim, lin_k)
                a_log = get_w(MXW_TENSOR_SSM_A_LOG, l, f"{p}.linear_attn.A_log")
                dt_bias = get_w(MXW_TENSOR_SSM_DT_BIAS, l, f"{p}.linear_attn.dt_bias")
                norm_w_128 = get_w(MXW_TENSOR_SSM_NORM, l, f"{p}.linear_attn.norm.weight")

                write_fp32(MXW_TENSOR_SSM_CONV1D, l, conv_w, 2, conv_dim, lin_k, "ssm_fp32")
                write_fp32(MXW_TENSOR_SSM_A_LOG, l, a_log, 1, 1, lin_nv, "ssm_fp32")
                write_fp32(MXW_TENSOR_SSM_DT_BIAS, l, dt_bias, 1, 1, lin_nv, "ssm_fp32")

                beta_all = sigmoid(b_all)
                g_all = -np.exp(a_log)[None, :] * softplus(a_all + dt_bias[None, :])
                core_all = np.empty((N, val_dim), dtype=np.float32)
                rep = lin_nv // lin_nk
                for si, sl in enumerate(seg_lens):
                    s0, s1 = seg_offsets[si], seg_offsets[si + 1]
                    seq_pad = np.zeros((conv_dim, sl + lin_k - 1), dtype=np.float32)
                    seq_pad[:, lin_k - 1 :] = mixed_qkv[s0:s1].T
                    conv_out = np.zeros((conv_dim, sl), dtype=np.float32)
                    for k in range(lin_k):
                        conv_out += conv_w[:, k : k + 1] * seq_pad[:, k : k + sl]
                    mq = silu(conv_out.T)
                    q = mq[:, :key_dim].reshape(sl, lin_nk, lin_dk)
                    k = mq[:, key_dim : 2 * key_dim].reshape(sl, lin_nk, lin_dk)
                    v = mq[:, 2 * key_dim : 2 * key_dim + val_dim].reshape(sl, lin_nv, lin_dv)
                    if rep > 1:
                        q = np.repeat(q, rep, axis=1)
                        k = np.repeat(k, rep, axis=1)
                    q = l2_norm(q, eps=1e-6) * (1.0 / math.sqrt(lin_dk))
                    k = l2_norm(k, eps=1e-6)
                    S = np.zeros((lin_nv, lin_dk, lin_dv), dtype=np.float32)
                    seg_core = np.empty((sl, lin_nv, lin_dv), dtype=np.float32)
                    for t in range(sl):
                        S *= np.exp(g_all[s0 + t])[:, None, None]
                        kt = k[t]
                        kv_mem = np.einsum("hkv,hk->hv", S, kt)
                        delta = (v[t] - kv_mem) * beta_all[s0 + t, :, None]
                        S += kt[:, :, None] * delta[:, None, :]
                        seg_core[t] = np.einsum("hkv,hk->hv", S, q[t])
                    core_all[s0:s1] = rms_norm_gated(seg_core, z[s0:s1], norm_w_128, eps=eps).reshape(sl, val_dim)

                # Algebraic equivalence balancing for ssm_norm [1, val_dim] & ssm_out_proj
                e_ssm = np.mean(core_all * core_all, axis=0, dtype=np.float64)
                med_ssm = max(float(np.median(e_ssm)), 1e-12)
                gamma_ssm = np.clip((e_ssm / med_ssm) ** 0.30, 0.25, 6.0).astype(np.float32)
                norm_w_full = np.tile(norm_w_128, lin_nv) / gamma_ssm
                write_fp32(MXW_TENSOR_SSM_NORM, l, norm_w_full, 1, 1, val_dim, "ssm_fp32")

                core_all /= gamma_ssm[None, :]
                w_out = get_w(MXW_TENSOR_SSM_OUT_PROJ, l, f"{p}.linear_attn.out_proj.weight") * gamma_ssm[None, :]
                U_ssm, hdiag_ssm = compute_hessian_chol_inv(core_all)
                pl, nb, so, ao, wq_out = quantize_q4_k32_gptq(w_out, U_ssm, hdiag_ssm)
                write_tensor(MXW_TENSOR_SSM_OUT_PROJ, l, MXW_DTYPE_Q4_K32, 2, w_out.shape[0], w_out.shape[1], pl, so, nb, ao, "ssm_q4_k32")
                op_out = core_all @ wq_out.T
                del w_out, wq_out, core_all, z, mixed_qkv, pl, U_ssm
            else:
                if is_synth:
                    wq = get_w(MXW_TENSOR_Q_PROJ, l, "")
                    wg = get_w(MXW_TENSOR_ATTN_GATE_PROJ, l, "")
                else:
                    wqg = hf_reader.get_fp32(f"{p}.self_attn.q_proj.weight").reshape(nH, 2, D, H)  # type: ignore[union-attr]
                    wq = np.ascontiguousarray(wqg[:, 0, :, :].reshape(nH * D, H))
                    wg = np.ascontiguousarray(wqg[:, 1, :, :].reshape(nH * D, H))
                    del wqg

                pl, nb, so, ao, wq_q = quantize_q4_k32_gptq(wq, U_in, hdiag_in)
                write_tensor(MXW_TENSOR_Q_PROJ, l, MXW_DTYPE_Q4_K32, 2, wq.shape[0], wq.shape[1], pl, so, nb, ao, "attn_qo_q4")
                q_all = (h @ wq_q.T).reshape(N, nH, D)
                del wq, wq_q, pl

                pl, nb, so, ao, wq_g, _, _ = quantize_cf3_300_gptq(wg, U_in, hdiag_in)
                write_tensor(MXW_TENSOR_ATTN_GATE_PROJ, l, MXW_DTYPE_CF3_300, 2, wg.shape[0], wg.shape[1], pl, so, nb, ao, "attn_gate_cf3")
                gate_all = h @ wq_g.T
                del wg, wq_g, pl

                wk = get_w(MXW_TENSOR_K_PROJ, l, f"{p}.self_attn.k_proj.weight")
                pl, nb, so, ao, wq_k = quantize_q5_s32_f16_gptq(wk, U_in, hdiag_in)
                write_tensor(MXW_TENSOR_K_PROJ, l, MXW_DTYPE_Q5_S32_F16, 2, wk.shape[0], wk.shape[1], pl, so, nb, ao, "attn_kv_q5")
                k_all = (h @ wq_k.T).reshape(N, nKV, D)
                del wk, wq_k, pl

                wv = get_w(MXW_TENSOR_V_PROJ, l, f"{p}.self_attn.v_proj.weight")
                pl, nb, so, ao, wq_v = quantize_q5_s32_f16_gptq(wv, U_in, hdiag_in)
                write_tensor(MXW_TENSOR_V_PROJ, l, MXW_DTYPE_Q5_S32_F16, 2, wv.shape[0], wv.shape[1], pl, so, nb, ao, "attn_kv_q5")
                v_all = (h @ wq_v.T).reshape(N, nKV, D)
                del wv, wq_v, pl

                q_norm_w = get_w(MXW_TENSOR_Q_NORM, l, f"{p}.self_attn.q_norm.weight")
                k_norm_w = get_w(MXW_TENSOR_K_NORM, l, f"{p}.self_attn.k_norm.weight")
                write_fp32(MXW_TENSOR_Q_NORM, l, q_norm_w, 1, 1, D, "norms_fp32")
                write_fp32(MXW_TENSOR_K_NORM, l, k_norm_w, 1, 1, D, "norms_fp32")
                q_all = rms_norm_zero_centered(q_all, q_norm_w, eps)
                k_all = rms_norm_zero_centered(k_all, k_norm_w, eps)

                rep = nH // nKV
                scale = 1.0 / math.sqrt(D)
                attn_flat = np.empty((N, nH * D), dtype=np.float32)
                for si, sl in enumerate(seg_lens):
                    s0, s1 = seg_offsets[si], seg_offsets[si + 1]
                    cos_h, sin_h = seg_ropes[si]
                    qs = apply_split_half_partial_rope(q_all[s0:s1], cos_h, sin_h)
                    ks = apply_split_half_partial_rope(k_all[s0:s1], cos_h, sin_h)
                    vs = v_all[s0:s1]
                    mask = np.triu(np.full((sl, sl), -1e30, dtype=np.float32), k=1)
                    seg_out = np.empty((sl, nH, D), dtype=np.float32)
                    for head in range(nH):
                        kvh = head // rep
                        scores = (qs[:, head, :] @ ks[:, kvh, :].T) * scale + mask
                        m = np.max(scores, axis=-1, keepdims=True)
                        e = np.exp(scores - m)
                        seg_out[:, head, :] = (e / np.sum(e, axis=-1, keepdims=True)) @ vs[:, kvh, :]
                    attn_flat[s0:s1] = seg_out.reshape(sl, nH * D) * sigmoid(gate_all[s0:s1])

                U_o, hdiag_o = compute_hessian_chol_inv(attn_flat)
                wo = get_w(MXW_TENSOR_O_PROJ, l, f"{p}.self_attn.o_proj.weight")
                pl, nb, so, ao, wq_o = quantize_q4_k32_gptq(wo, U_o, hdiag_o)
                write_tensor(MXW_TENSOR_O_PROJ, l, MXW_DTYPE_Q4_K32, 2, wo.shape[0], wo.shape[1], pl, so, nb, ao, "attn_qo_q4")
                op_out = attn_flat @ wq_o.T
                del wo, wq_o, attn_flat, q_all, k_all, v_all, gate_all, pl, U_o

            x = x + op_out
            del op_out, h, U_in

            # SwiGLU FFN with algebraic equivalence balancing & channel permutation
            h2 = rms_norm_zero_centered(x, post_norm_w, eps)
            w_gate = get_w(MXW_TENSOR_GATE_PROJ, l, f"{p}.mlp.gate_proj.weight")
            w_up = get_w(MXW_TENSOR_UP_PROJ, l, f"{p}.mlp.up_proj.weight")
            w_down = get_w(MXW_TENSOR_DOWN_PROJ, l, f"{p}.mlp.down_proj.weight")

            M_unq = silu(h2 @ w_gate.T) * (h2 @ w_up.T)
            e_j = np.mean(M_unq * M_unq, axis=0, dtype=np.float64)
            w_j = np.sum(w_down.astype(np.float64) ** 2, axis=0)
            med_e = max(float(np.median(e_j)), 1e-12)
            gamma_j = np.clip((e_j / med_e) ** 0.30, 0.25, 6.0).astype(np.float32)

            w_up = w_up / gamma_j[:, None]
            w_down = w_down * gamma_j[None, :]
            perm = np.argsort(-(e_j * w_j))
            w_gate = np.ascontiguousarray(w_gate[perm, :])
            w_up = np.ascontiguousarray(w_up[perm, :])
            w_down = np.ascontiguousarray(w_down[:, perm])
            del M_unq

            U_ffn, hdiag_ffn = compute_hessian_chol_inv(h2)
            pl_g, nb_g, so_g, ao_g, wq_gate = quantize_iq3_300_gptq(w_gate, U_ffn, hdiag_ffn, seed=3000 + l * 10 + 1)
            write_tensor(MXW_TENSOR_GATE_PROJ, l, MXW_DTYPE_IQ3_300, 2, I, H, pl_g, so_g, nb_g, ao_g, "ffn_gateup_iq3")
            del w_gate, pl_g

            pl_u, nb_u, so_u, ao_u, wq_up = quantize_iq3_300_gptq(w_up, U_ffn, hdiag_ffn, seed=3000 + l * 10 + 2)
            write_tensor(MXW_TENSOR_UP_PROJ, l, MXW_DTYPE_IQ3_300, 2, I, H, pl_u, so_u, nb_u, ao_u, "ffn_gateup_iq3")
            del w_up, pl_u, U_ffn

            M_hat = silu(h2 @ wq_gate.T) * (h2 @ wq_up.T)
            del wq_gate, wq_up, h2

            U_dn, hdiag_dn = compute_hessian_chol_inv(M_hat)
            if l in split_layers:
                hi_t, lo_t, wq_down = quantize_down_split_gptq(w_down, U_dn, hdiag_dn, k_hi)
                write_tensor(MXW_TENSOR_DOWN_PROJ_HI, l, MXW_DTYPE_Q4_K32, 2, H, k_hi, hi_t[0], hi_t[2], hi_t[1], hi_t[3], "ffn_down_hi_q4")
                write_tensor(MXW_TENSOR_DOWN_PROJ, l, MXW_DTYPE_CF3_300, 2, H, I - k_hi, lo_t[0], lo_t[2], lo_t[1], lo_t[3], "ffn_down_lo_cf3")
            else:
                pl_d, nb_d, so_d, ao_d, wq_down = quantize_q4_k32_gptq(w_down, U_dn, hdiag_dn)
                write_tensor(MXW_TENSOR_DOWN_PROJ, l, MXW_DTYPE_Q4_K32, 2, H, I, pl_d, so_d, nb_d, ao_d, "ffn_down_bnd_q4")

            x = x + (M_hat @ wq_down.T)
            del w_down, wq_down, M_hat, U_dn
            print(f"  [v4.1] layer {l:2d}/{L - 1} done in {time.monotonic() - tl:.2f}s (cum={cur_off / (1024**2):.2f} MiB)", flush=True)

        # Final norm activation for TIERED_VOCAB_V4 diagonal weighting
        xf = rms_norm_zero_centered(x, fn_w, eps)
        im_final = np.mean(xf * xf, axis=0, dtype=np.float64).astype(np.float32)
        del x, xf
        W_emb = get_w(MXW_TENSOR_EMBED_TOKENS, -1, "model.language_model.embed_tokens.weight")

        emb_payload, nb_h, th_off, tl_off = export_tiered_vocab_v4(
            W_emb, tok_json_path, uniq_ids, uniq_counts, im_final, active_vocab, tier_h_rows, tier_m_rows
        )
        write_tensor(MXW_TENSOR_EMBED_TOKENS, -1, MXW_DTYPE_TIERED_VOCAB_V4, 2, V, H, emb_payload, th_off, nb_h, tl_off, "embed_v4")
        del emb_payload, W_emb

        assert len(descs) == num_tensors, f"Descriptor count mismatch: {len(descs)} != {num_tensors}"
        total_file_size = cur_off
        flags = (
            MXW_FLAG_TIE_WORD_EMBEDDINGS
            | MXW_FLAG_QK_NORM
            | MXW_FLAG_ZERO_CENTERED_RMSNORM
            | MXW_FLAG_ELEMWISE_ATTN_GATE
            | MXW_FLAG_SPLIT_HALF_PARTIAL_ROPE
        )
        layer_types_padded = bytes(layer_types_u8) + b"\x00" * (64 - len(layer_types_u8))
        header = struct.pack(
            "<12I2f10I3Q2I4fI64s8I12s",
            MXW_MAGIC,
            MXW_FORMAT_VERSION_V3,
            MXW_ARCH_QWEN3_5,
            flags,
            V, H, I, L, nH, nKV, D, max_pos,
            rope_theta, eps,
            0, 248046, 248044, 248045, 248046, 248068, 248069,
            MXW_DTYPE_IQ3_300,
            num_tensors,
            256,
            tensor_table_offset,
            data_offset,
            total_file_size,
            0, 0, 0.0, rope_theta, prf, 0.0, 0,
            layer_types_padded,
            lin_nk, lin_nv, lin_dk, lin_dv, lin_k,
            tier_h_rows,
            active_vocab,
            tier_m_rows,
            b"\x00" * 12,
        )
        assert len(header) == 256
        fout.seek(0)
        fout.write(header)
        for d in descs:
            fout.write(struct.pack("<Ii4I5Q", *d))

    if hf_reader is not None:
        hf_reader.close()

    mib = total_file_size / (1024**2)
    print(f"[v4.1] Wrote {args.out}: {total_file_size:,} B ({mib:.2f} MiB) in {time.monotonic() - t0:.2f}s")
    if not is_synth and mib > 1720.0:
        raise SystemExit(f"ERROR: Exported file exceeds 1720.00 MiB budget ({mib:.2f} MiB)!")


def main() -> None:
    ap = argparse.ArgumentParser(description="Maxwell-LLM .mxw v4.1 exporter (chained GPTQ)")
    ap.add_argument("--model-dir", type=Path, default=Path("artifacts/qwen3.5-4b"))
    ap.add_argument("--synth-mxw", type=Path, default=None, help="Small FP32 .mxw fixture for fast verification")
    ap.add_argument("--out", type=Path, default=Path("artifacts/qwen35-4b-v41.mxw"))
    ap.add_argument("--calib-tokens", type=int, default=4096)
    ap.add_argument("--tier-h-rows", type=int, default=16384)
    ap.add_argument("--tier-m-rows", type=int, default=16384)
    ap.add_argument("--dry-run-budget", action="store_true")
    args = ap.parse_args()

    if args.dry_run_budget:
        dry_run_budget(args.model_dir, args.tier_h_rows, args.tier_m_rows)
        return
    run_export_v41(args)


if __name__ == "__main__":
    main()
