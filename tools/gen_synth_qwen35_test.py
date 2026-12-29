#!/usr/bin/env python3
"""Generate synthetic 2-layer FP32 .mxw v3 parity test fixture + 14-string tokenizer parity fixture.

Outputs (in artifacts/test_qwen35_fixtures/):
  - synth_qwen35_fp32.mxw   (L=2: Layer 0 = Gated DeltaNet, Layer 1 = Gated Full Attn D=256 rot=64)
  - synth_qwen35_ref.bin    (T=6 token IDs + exact Python FP32 logits at every step t=0..5)
  - tokenizer_parity.bin    (14 test strings + exact Python BPE token IDs from tokenizer.json)
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np

from export_mxw_v3 import (
    MXW_ARCH_QWEN3_5,
    MXW_DTYPE_FP32,
    MXW_FLAG_ELEMWISE_ATTN_GATE,
    MXW_FLAG_QK_NORM,
    MXW_FLAG_SPLIT_HALF_PARTIAL_ROPE,
    MXW_FLAG_TIE_WORD_EMBEDDINGS,
    MXW_FLAG_ZERO_CENTERED_RMSNORM,
    MXW_FORMAT_VERSION_V3,
    MXW_LAYER_FULL_ATTENTION,
    MXW_LAYER_GATED_DELTANET,
    MXW_MAGIC,
    MXW_TENSOR_ATTN_GATE_PROJ,
    MXW_TENSOR_DOWN_PROJ,
    MXW_TENSOR_EMBED_TOKENS,
    MXW_TENSOR_FINAL_NORM,
    MXW_TENSOR_GATE_PROJ,
    MXW_TENSOR_INPUT_NORM,
    MXW_TENSOR_K_NORM,
    MXW_TENSOR_K_PROJ,
    MXW_TENSOR_O_PROJ,
    MXW_TENSOR_POST_ATTN_NORM,
    MXW_TENSOR_Q_NORM,
    MXW_TENSOR_Q_PROJ,
    MXW_TENSOR_SSM_A_LOG,
    MXW_TENSOR_SSM_CONV1D,
    MXW_TENSOR_SSM_DT_BIAS,
    MXW_TENSOR_SSM_IN_BA,
    MXW_TENSOR_SSM_IN_QKV,
    MXW_TENSOR_SSM_IN_Z,
    MXW_TENSOR_SSM_NORM,
    MXW_TENSOR_SSM_OUT_PROJ,
    MXW_TENSOR_UP_PROJ,
    MXW_TENSOR_V_PROJ,
    align256,
    pad256,
)
from qwen35_common import (
    Qwen35TokenizerPy,
    apply_split_half_partial_rope,
    compute_partial_rope_cos_sin,
    l2_norm,
    rms_norm_gated,
    rms_norm_zero_centered,
    sigmoid,
    silu,
    softplus,
)


def gen_synth_model(out_dir: Path) -> None:
    rng = np.random.default_rng(12345)
    V = 64
    H = 128
    I = 256
    L = 2
    nH = 4
    nKV = 2
    D = 256
    q_dim = nH * D     # 1024
    kv_dim = nKV * D   # 512
    lin_nk = 2
    lin_nv = 4
    lin_dk = 32
    lin_dv = 32
    lin_k = 4
    key_dim = lin_nk * lin_dk   # 64
    val_dim = lin_nv * lin_dv   # 128
    conv_dim = 2 * key_dim + val_dim  # 256
    eps = 1e-6
    rope_theta = 10000000.0
    prf = 0.25  # rot_dim = 64

    def randw(*shape, scale=0.05):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    embed = randw(V, H, scale=0.2)
    final_norm = randw(H, scale=0.1)

    # Layer 0: Gated DeltaNet
    l0 = {
        "in_norm": randw(H, scale=0.1),
        "post_norm": randw(H, scale=0.1),
        "in_qkv": randw(conv_dim, H),
        "in_z": randw(val_dim, H),
        "in_ba": randw(2 * lin_nv, H, scale=0.1),
        "conv1d": randw(conv_dim, lin_k, scale=0.2),
        "a_log": rng.uniform(-2.0, 0.5, size=(lin_nv,)).astype(np.float32),
        "dt_bias": randw(lin_nv, scale=0.2),
        "ssm_norm": rng.uniform(0.5, 1.5, size=(lin_dv,)).astype(np.float32),
        "out_proj": randw(H, val_dim),
        "gate": randw(I, H),
        "up": randw(I, H),
        "down": randw(H, I),
    }

    # Layer 1: Gated Full Attention (D=256, rot_dim=64)
    l1 = {
        "in_norm": randw(H, scale=0.1),
        "post_norm": randw(H, scale=0.1),
        "q_proj": randw(q_dim, H),
        "attn_gate": randw(q_dim, H),
        "k_proj": randw(kv_dim, H),
        "v_proj": randw(kv_dim, H),
        "o_proj": randw(H, q_dim),
        "q_norm": randw(D, scale=0.1),
        "k_norm": randw(D, scale=0.1),
        "gate": randw(I, H),
        "up": randw(I, H),
        "down": randw(H, I),
    }

    # Write FP32 .mxw v3
    tensors = [
        (MXW_TENSOR_EMBED_TOKENS, -1, 2, V, H, embed),
        (MXW_TENSOR_FINAL_NORM, -1, 1, 1, H, final_norm),
        (MXW_TENSOR_INPUT_NORM, 0, 1, 1, H, l0["in_norm"]),
        (MXW_TENSOR_POST_ATTN_NORM, 0, 1, 1, H, l0["post_norm"]),
        (MXW_TENSOR_SSM_IN_QKV, 0, 2, conv_dim, H, l0["in_qkv"]),
        (MXW_TENSOR_SSM_IN_Z, 0, 2, val_dim, H, l0["in_z"]),
        (MXW_TENSOR_SSM_IN_BA, 0, 2, 2 * lin_nv, H, l0["in_ba"]),
        (MXW_TENSOR_SSM_CONV1D, 0, 2, conv_dim, lin_k, l0["conv1d"]),
        (MXW_TENSOR_SSM_A_LOG, 0, 1, 1, lin_nv, l0["a_log"]),
        (MXW_TENSOR_SSM_DT_BIAS, 0, 1, 1, lin_nv, l0["dt_bias"]),
        (MXW_TENSOR_SSM_NORM, 0, 1, 1, lin_dv, l0["ssm_norm"]),
        (MXW_TENSOR_SSM_OUT_PROJ, 0, 2, H, val_dim, l0["out_proj"]),
        (MXW_TENSOR_GATE_PROJ, 0, 2, I, H, l0["gate"]),
        (MXW_TENSOR_UP_PROJ, 0, 2, I, H, l0["up"]),
        (MXW_TENSOR_DOWN_PROJ, 0, 2, H, I, l0["down"]),
        (MXW_TENSOR_INPUT_NORM, 1, 1, 1, H, l1["in_norm"]),
        (MXW_TENSOR_POST_ATTN_NORM, 1, 1, 1, H, l1["post_norm"]),
        (MXW_TENSOR_Q_PROJ, 1, 2, q_dim, H, l1["q_proj"]),
        (MXW_TENSOR_ATTN_GATE_PROJ, 1, 2, q_dim, H, l1["attn_gate"]),
        (MXW_TENSOR_K_PROJ, 1, 2, kv_dim, H, l1["k_proj"]),
        (MXW_TENSOR_V_PROJ, 1, 2, kv_dim, H, l1["v_proj"]),
        (MXW_TENSOR_O_PROJ, 1, 2, H, q_dim, l1["o_proj"]),
        (MXW_TENSOR_Q_NORM, 1, 1, 1, D, l1["q_norm"]),
        (MXW_TENSOR_K_NORM, 1, 1, 1, D, l1["k_norm"]),
        (MXW_TENSOR_GATE_PROJ, 1, 2, I, H, l1["gate"]),
        (MXW_TENSOR_UP_PROJ, 1, 2, I, H, l1["up"]),
        (MXW_TENSOR_DOWN_PROJ, 1, 2, H, I, l1["down"]),
    ]

    num_tensors = len(tensors)
    data_offset = align256(256 + num_tensors * 64)
    cur_off = data_offset
    descs = []
    payloads = []
    for role, li, ndim, rows, cols, arr in tensors:
        pl = pad256(np.ascontiguousarray(arr, dtype="<f4").tobytes())
        descs.append((role, li, MXW_DTYPE_FP32, ndim, rows, cols, cur_off, len(pl), 0, 0, 0))
        payloads.append(pl)
        cur_off += len(pl)

    flags = (
        MXW_FLAG_TIE_WORD_EMBEDDINGS
        | MXW_FLAG_QK_NORM
        | MXW_FLAG_ZERO_CENTERED_RMSNORM
        | MXW_FLAG_ELEMWISE_ATTN_GATE
        | MXW_FLAG_SPLIT_HALF_PARTIAL_ROPE
    )
    lt_bytes = bytes([MXW_LAYER_GATED_DELTANET, MXW_LAYER_FULL_ATTENTION]) + b"\x00" * 62
    hdr = struct.pack(
        "<12I2f10I3Q2I4fI64s6I20s",
        MXW_MAGIC, MXW_FORMAT_VERSION_V3, MXW_ARCH_QWEN3_5, flags,
        V, H, I, L, nH, nKV, D, 64,
        rope_theta, eps,
        0, 1, 0, 2, 3, 4, 5,
        MXW_DTYPE_FP32, num_tensors, 256, 256, data_offset, cur_off,
        0, 0, 0.0, rope_theta, prf, 0.0, 0, lt_bytes,
        lin_nk, lin_nv, lin_dk, lin_dv, lin_k, 0, b"\x00" * 20,
    )
    with open(out_dir / "synth_qwen35_fp32.mxw", "wb") as f:
        f.write(hdr)
        for d in descs:
            f.write(struct.pack("<Ii4I5Q", *d))
        f.write(b"\x00" * (data_offset - 256 - num_tensors * 64))
        for pl in payloads:
            f.write(pl)

    # Compute exact FP32 reference logits over T=6 tokens
    toks = [5, 17, 42, 3, 29, 61]
    T = len(toks)
    x = embed[toks].copy()  # [T, H]

    # Layer 0 (Gated DeltaNet)
    h = rms_norm_zero_centered(x, l0["in_norm"], eps)
    mq = h @ l0["in_qkv"].T  # [T, conv_dim]
    z = (h @ l0["in_z"].T).reshape(T, lin_nv, lin_dv)
    ba = h @ l0["in_ba"].T
    b, a = ba[:, :lin_nv], ba[:, lin_nv:]
    seq_pad = np.zeros((conv_dim, T + lin_k - 1), dtype=np.float32)
    seq_pad[:, lin_k - 1 :] = mq.T
    conv_out = np.zeros((conv_dim, T), dtype=np.float32)
    for k in range(lin_k):
        conv_out += l0["conv1d"][:, k : k + 1] * seq_pad[:, k : k + T]
    mq = silu(conv_out.T)
    q = np.repeat(mq[:, :key_dim].reshape(T, lin_nk, lin_dk), lin_nv // lin_nk, axis=1)
    k = np.repeat(mq[:, key_dim : 2 * key_dim].reshape(T, lin_nk, lin_dk), lin_nv // lin_nk, axis=1)
    v = mq[:, 2 * key_dim :].reshape(T, lin_nv, lin_dv)
    q = l2_norm(q, eps=1e-6) * (1.0 / math.sqrt(lin_dk))
    k = l2_norm(k, eps=1e-6)
    beta = sigmoid(b)
    g = -np.exp(l0["a_log"])[None, :] * softplus(a + l0["dt_bias"][None, :])
    S = np.zeros((lin_nv, lin_dk, lin_dv), dtype=np.float32)
    core = np.zeros((T, lin_nv, lin_dv), dtype=np.float32)
    for t in range(T):
        S *= np.exp(g[t])[:, None, None]
        kv_mem = np.einsum("hkv,hk->hv", S, k[t])
        delta = (v[t] - kv_mem) * beta[t, :, None]
        S += k[t][:, :, None] * delta[:, None, :]
        core[t] = np.einsum("hkv,hk->hv", S, q[t])
    core = rms_norm_gated(core, z, l0["ssm_norm"], eps=eps).reshape(T, val_dim)
    x = x + core @ l0["out_proj"].T
    h2 = rms_norm_zero_centered(x, l0["post_norm"], eps)
    x = x + (silu(h2 @ l0["gate"].T) * (h2 @ l0["up"].T)) @ l0["down"].T

    # Layer 1 (Gated Full Attention)
    h = rms_norm_zero_centered(x, l1["in_norm"], eps)
    q = rms_norm_zero_centered((h @ l1["q_proj"].T).reshape(T, nH, D), l1["q_norm"], eps)
    gate = h @ l1["attn_gate"].T
    k = rms_norm_zero_centered((h @ l1["k_proj"].T).reshape(T, nKV, D), l1["k_norm"], eps)
    v = (h @ l1["v_proj"].T).reshape(T, nKV, D)
    cos_h, sin_h = compute_partial_rope_cos_sin(np.arange(T), D, prf, rope_theta)
    q = apply_split_half_partial_rope(q, cos_h, sin_h)
    k = apply_split_half_partial_rope(k, cos_h, sin_h)
    mask = np.triu(np.full((T, T), -1e30, dtype=np.float32), k=1)
    att = np.zeros((T, nH, D), dtype=np.float32)
    for hd in range(nH):
        kvh = hd // (nH // nKV)
        sc = (q[:, hd, :] @ k[:, kvh, :].T) / math.sqrt(D) + mask
        m = np.max(sc, axis=-1, keepdims=True)
        e = np.exp(sc - m)
        att[:, hd, :] = (e / np.sum(e, axis=-1, keepdims=True)) @ v[:, kvh, :]
    x = x + (att.reshape(T, q_dim) * sigmoid(gate)) @ l1["o_proj"].T
    h2 = rms_norm_zero_centered(x, l1["post_norm"], eps)
    x = x + (silu(h2 @ l1["gate"].T) * (h2 @ l1["up"].T)) @ l1["down"].T

    xf = rms_norm_zero_centered(x, final_norm, eps)
    logits = xf @ embed.T  # [T, V]

    with open(out_dir / "synth_qwen35_ref.bin", "wb") as f:
        f.write(struct.pack("<2I", T, V))
        f.write(np.array(toks, dtype="<u4").tobytes())
        f.write(np.ascontiguousarray(logits, dtype="<f4").tobytes())
    print(f"Generated synth_qwen35_fp32.mxw and synth_qwen35_ref.bin (T={T}, V={V})")


def gen_tokenizer_fixture(model_dir: Path, out_dir: Path) -> None:
    tok = Qwen35TokenizerPy(model_dir / "tokenizer.json")
    samples = [
        "Hello, world!",
        "What is 17 * 23? Answer briefly.",
        "I don't think we've seen it's full potential; they'll be amazed and I'm sure you'd agree.",
        "Float values: 3.14159265, -0.0042, 1e-6, 248320, 1721.00 MiB.",
        "def fib(n: int) -> int:\n    return n if n <= 1 else fib(n - 1) + fib(n - 2)\n",
        "for (uint32_t i = 0; i < 32u; ++i) { sum += x[i] * w[i]; }\n",
        "Line 1\n\nLine 2\r\n   Indented\tTabbed   Trailing  ",
        "<|im_start|>user\nSolve x^2 - 5x + 6 = 0.<|im_end|>\n<|im_start|>assistant\n<think>\nFactoring: (x-2)(x-3)=0.\n</think>\n\nThe roots are x = 2 and x = 3.<|im_end|>\n",
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nBerlin\n</parameter>\n</function>\n</tool_call>",
        "<|endoftext|><|im_start|>system\nYou are helpful.<|im_end|>\n",
        "JSON: {\"key\": [1, 2.5, true, false, null], \"nested\": {\"a\": \"b\"}}",
        "Punctuation...?! --- === !== >= <= -> => :: && ||",
        "UPPERCASE lowerCase CamelCase snake_case kebab-case v3.5-4B",
        "Café naïve résumé — 14.5 °C, ∑ x_i² ≈ 0.995",
    ]
    with open(out_dir / "tokenizer_parity.bin", "wb") as f:
        f.write(struct.pack("<I", len(samples)))
        for s in samples:
            sb = s.encode("utf-8")
            ids = tok.encode(s)
            f.write(struct.pack("<2I", len(sb), len(ids)))
            f.write(sb)
            f.write(np.array(ids, dtype="<u4").tobytes())
    print(f"Generated tokenizer_parity.bin ({len(samples)} test strings)")


def main() -> None:
    out_dir = Path("artifacts/test_qwen35_fixtures")
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_synth_model(out_dir)
    gen_tokenizer_fixture(Path("artifacts/qwen3.5-4b"), out_dir)


if __name__ == "__main__":
    main()
