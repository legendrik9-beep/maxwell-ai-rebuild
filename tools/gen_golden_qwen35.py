#!/usr/bin/env python3
"""Generate unquantized FP32 golden reference for Qwen/Qwen3.5-4B (layer-streaming NumPy).

Implements modeling_qwen3_5_ref.py 1:1 in FP32 without ever loading all 4.2B weights
into RAM simultaneously (Peak-RAM < 1.0 GiB):
- Qwen3_5RMSNorm: (1.0 + weight) * rms_norm(x, eps=1e-6)
- Qwen3_5GatedDeltaNet (24 layers: l % 4 != 3):
    in_proj_qkv [8192,2560], in_proj_z [4096,2560], in_proj_b/a [32,2560],
    causal depthwise conv1d (k=4, pad=3, no bias) + SiLU,
    beta = sigmoid(b), g = -exp(A_log) * softplus(a + dt_bias),
    GQA repeat_interleave(2) (H_k=16 -> H_v=32), L2 norm Q/K (eps=1e-6),
    Q *= 1/sqrt(128), recurrent gated delta rule,
    Qwen3_5RMSNormGated(weight, eps=1e-6, NO +1.0) * silu(z), out_proj
- Qwen3_5Attention (8 layers: l % 4 == 3):
    q_proj [8192,2560] -> view [T, 16, 512] -> chunk(2) into (q [16,256], gate [16,256]),
    q_norm/k_norm (Qwen3_5RMSNorm, D=256), split-half partial RoPE (rot_dim=64, theta=1e7),
    GQA 16:4 with scaling=1/16, attn_out * sigmoid(gate), o_proj
- Qwen3_5MLP: down_proj(silu(gate_proj(x)) * up_proj(x))
- Final norm + tied lm_head (chunked over vocab rows)

Outputs:
  artifacts/golden_qwen35-4b.bin  (GLD2 binary format)
  artifacts/golden_qwen35-4b.json (human-readable summary)
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from qwen35_common import (
    Qwen35TokenizerPy,
    SafeTensorsReader,
    apply_split_half_partial_rope,
    compute_partial_rope_cos_sin,
    l2_norm,
    rms_norm_gated,
    rms_norm_zero_centered,
    sigmoid,
    silu,
    softplus,
)

GOLDEN_MAGIC_V2 = 0x32444C47  # "GLD2"
TAP_LAYERS = [0, 1, 2, 3, 7, 31]


class Qwen35LayerState:
    """Persistent FP32 recurrent + KV cache state for prompt + greedy decode."""

    def __init__(self, tcfg: dict, max_seq: int):
        self.layer_types: List[str] = tcfg["layer_types"]
        self.num_layers = int(tcfg["num_hidden_layers"])
        self.lin_nk = int(tcfg["linear_num_key_heads"])
        self.lin_nv = int(tcfg["linear_num_value_heads"])
        self.lin_dk = int(tcfg["linear_key_head_dim"])
        self.lin_dv = int(tcfg["linear_value_head_dim"])
        self.lin_k = int(tcfg["linear_conv_kernel_dim"])
        self.conv_dim = 2 * self.lin_nk * self.lin_dk + self.lin_nv * self.lin_dv
        self.n_kv = int(tcfg["num_key_value_heads"])
        self.head_dim = int(tcfg["head_dim"])

        self.conv_states: Dict[int, np.ndarray] = {}
        self.ssm_states: Dict[int, np.ndarray] = {}
        self.k_cache: Dict[int, np.ndarray] = {}
        self.v_cache: Dict[int, np.ndarray] = {}
        for l, lt in enumerate(self.layer_types):
            if lt == "linear_attention":
                self.conv_states[l] = np.zeros((self.conv_dim, self.lin_k - 1), dtype=np.float32)
                self.ssm_states[l] = np.zeros((self.lin_nv, self.lin_dk, self.lin_dv), dtype=np.float32)
            else:
                self.k_cache[l] = np.zeros((max_seq, self.n_kv, self.head_dim), dtype=np.float32)
                self.v_cache[l] = np.zeros((max_seq, self.n_kv, self.head_dim), dtype=np.float32)


def forward_layer_fp32(
    reader: SafeTensorsReader,
    tcfg: dict,
    state: Qwen35LayerState,
    layer_idx: int,
    x: np.ndarray,
    start_pos: int,
    cos_half: np.ndarray,
    sin_half: np.ndarray,
) -> np.ndarray:
    """Run one Qwen3.5 decoder layer in FP32 on x: [T, H], updating state in-place."""
    T, H = x.shape
    eps = float(tcfg["rms_norm_eps"])
    p = f"model.language_model.layers.{layer_idx}"
    lt = tcfg["layer_types"][layer_idx]

    in_norm_w = reader.get_fp32(f"{p}.input_layernorm.weight")
    h = rms_norm_zero_centered(x, in_norm_w, eps)

    if lt == "linear_attention":
        w_qkv = reader.get_fp32(f"{p}.linear_attn.in_proj_qkv.weight")
        mixed_qkv = h @ w_qkv.T  # [T, 8192]
        del w_qkv

        w_z = reader.get_fp32(f"{p}.linear_attn.in_proj_z.weight")
        z = (h @ w_z.T).reshape(T, state.lin_nv, state.lin_dv)
        del w_z

        w_b = reader.get_fp32(f"{p}.linear_attn.in_proj_b.weight")
        w_a = reader.get_fp32(f"{p}.linear_attn.in_proj_a.weight")
        b = h @ w_b.T  # [T, 32]
        a = h @ w_a.T  # [T, 32]
        del w_b, w_a

        # Causal depthwise conv1d (kernel_size=4, no bias) + SiLU
        conv_w = reader.get_fp32(f"{p}.linear_attn.conv1d.weight").reshape(state.conv_dim, state.lin_k)
        cstate = state.conv_states[layer_idx]  # [8192, 3]
        # Concatenate [cstate, mixed_qkv.T] -> [8192, 3 + T]
        seq_in = np.concatenate([cstate, mixed_qkv.T], axis=1)
        conv_out = np.zeros((state.conv_dim, T), dtype=np.float32)
        for k in range(state.lin_k):
            conv_out += conv_w[:, k : k + 1] * seq_in[:, k : k + T]
        cstate[:] = seq_in[:, -(state.lin_k - 1) :]
        mixed_qkv = silu(conv_out.T)  # [T, 8192]
        del conv_w, seq_in, conv_out

        key_dim = state.lin_nk * state.lin_dk
        val_dim = state.lin_nv * state.lin_dv
        q = mixed_qkv[:, :key_dim].reshape(T, state.lin_nk, state.lin_dk)
        k = mixed_qkv[:, key_dim : 2 * key_dim].reshape(T, state.lin_nk, state.lin_dk)
        v = mixed_qkv[:, 2 * key_dim : 2 * key_dim + val_dim].reshape(T, state.lin_nv, state.lin_dv)

        # GQA repeat_interleave for Q/K (16 -> 32)
        rep = state.lin_nv // state.lin_nk
        if rep > 1:
            q = np.repeat(q, rep, axis=1)
            k = np.repeat(k, rep, axis=1)

        q = l2_norm(q, eps=1e-6) * (1.0 / math.sqrt(state.lin_dk))
        k = l2_norm(k, eps=1e-6)

        a_log = reader.get_fp32(f"{p}.linear_attn.A_log")
        dt_bias = reader.get_fp32(f"{p}.linear_attn.dt_bias")
        beta = sigmoid(b)  # [T, 32]
        g = -np.exp(a_log)[None, :] * softplus(a + dt_bias[None, :])  # [T, 32]

        S = state.ssm_states[layer_idx]  # [32, 128, 128]
        core_out = np.zeros((T, state.lin_nv, state.lin_dv), dtype=np.float32)
        for t in range(T):
            decay_t = np.exp(g[t])[:, None, None]  # [32, 1, 1]
            S *= decay_t
            k_t = k[t]  # [32, 128]
            v_t = v[t]  # [32, 128]
            q_t = q[t]  # [32, 128]
            # kv_mem[h, dv] = sum_{dk} S[h, dk, dv] * k_t[h, dk]
            kv_mem = np.einsum("hkv,hk->hv", S, k_t)
            delta = (v_t - kv_mem) * beta[t, :, None]
            S += k_t[:, :, None] * delta[:, None, :]
            core_out[t] = np.einsum("hkv,hk->hv", S, q_t)

        norm_w = reader.get_fp32(f"{p}.linear_attn.norm.weight")  # [128]
        core_out = rms_norm_gated(core_out, z, norm_w, eps=eps).reshape(T, val_dim)

        w_out = reader.get_fp32(f"{p}.linear_attn.out_proj.weight")
        op_out = core_out @ w_out.T
        del w_out, core_out, z, mixed_qkv
    else:
        nH = int(tcfg["num_attention_heads"])
        nKV = int(tcfg["num_key_value_heads"])
        D = int(tcfg["head_dim"])
        rep = nH // nKV

        w_q = reader.get_fp32(f"{p}.self_attn.q_proj.weight")
        qg = (h @ w_q.T).reshape(T, nH, 2, D)
        q = qg[:, :, 0, :]  # [T, nH, D]
        gate = qg[:, :, 1, :].reshape(T, nH * D)
        del w_q, qg

        w_k = reader.get_fp32(f"{p}.self_attn.k_proj.weight")
        w_v = reader.get_fp32(f"{p}.self_attn.v_proj.weight")
        k = (h @ w_k.T).reshape(T, nKV, D)
        v = (h @ w_v.T).reshape(T, nKV, D)
        del w_k, w_v

        q_norm_w = reader.get_fp32(f"{p}.self_attn.q_norm.weight")
        k_norm_w = reader.get_fp32(f"{p}.self_attn.k_norm.weight")
        q = rms_norm_zero_centered(q, q_norm_w, eps)
        k = rms_norm_zero_centered(k, k_norm_w, eps)

        q = apply_split_half_partial_rope(q, cos_half, sin_half)
        k = apply_split_half_partial_rope(k, cos_half, sin_half)

        state.k_cache[layer_idx][start_pos : start_pos + T] = k
        state.v_cache[layer_idx][start_pos : start_pos + T] = v

        total_len = start_pos + T
        k_all = state.k_cache[layer_idx][:total_len]  # [total_len, nKV, D]
        v_all = state.v_cache[layer_idx][:total_len]

        scale = 1.0 / math.sqrt(D)
        attn_out = np.zeros((T, nH, D), dtype=np.float32)
        for head in range(nH):
            kvh = head // rep
            # scores: [T, total_len]
            scores = (q[:, head, :] @ k_all[:, kvh, :].T) * scale
            # Causal mask: token at global pos (start_pos + t) attends to <= start_pos + t
            for t in range(T):
                gpos = start_pos + t
                if gpos + 1 < total_len:
                    scores[t, gpos + 1 :] = -1e30
            m = np.max(scores, axis=-1, keepdims=True)
            e = np.exp(scores - m)
            probs = e / np.sum(e, axis=-1, keepdims=True)
            attn_out[:, head, :] = probs @ v_all[:, kvh, :]

        attn_flat = attn_out.reshape(T, nH * D) * sigmoid(gate)
        w_o = reader.get_fp32(f"{p}.self_attn.o_proj.weight")
        op_out = attn_flat @ w_o.T
        del w_o, attn_out, attn_flat, gate

    x = x + op_out

    post_norm_w = reader.get_fp32(f"{p}.post_attention_layernorm.weight")
    h2 = rms_norm_zero_centered(x, post_norm_w, eps)
    w_gate = reader.get_fp32(f"{p}.mlp.gate_proj.weight")
    w_up = reader.get_fp32(f"{p}.mlp.up_proj.weight")
    ffn_mid = silu(h2 @ w_gate.T) * (h2 @ w_up.T)
    del w_gate, w_up
    w_down = reader.get_fp32(f"{p}.mlp.down_proj.weight")
    x = x + (ffn_mid @ w_down.T)
    del w_down, ffn_mid
    return x


def compute_logits_chunked(reader: SafeTensorsReader, h_last: np.ndarray, vocab_size: int) -> np.ndarray:
    """Compute tied lm_head logits [vocab_size] without loading full FP32 embedding table."""
    logits = np.empty(vocab_size, dtype=np.float32)
    for r0, r1, chunk in reader.iter_row_chunks_fp32("model.language_model.embed_tokens.weight", chunk_rows=16384):
        logits[r0:r1] = chunk @ h_last
    return logits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=Path("artifacts/qwen3.5-4b"))
    ap.add_argument("--out-bin", type=Path, default=Path("artifacts/golden_qwen35-4b.bin"))
    ap.add_argument("--out-json", type=Path, default=Path("artifacts/golden_qwen35-4b.json"))
    ap.add_argument("--num-greedy", type=int, default=8)
    ap.add_argument(
        "--prompt",
        type=str,
        default="<|im_start|>user\nWhat is 17 * 23? Answer briefly.<|im_end|>\n<|im_start|>assistant\n<think>\n",
    )
    args = ap.parse_args()

    t0 = time.monotonic()
    cfg = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg["text_config"]
    tok = Qwen35TokenizerPy(args.model_dir / "tokenizer.json")

    input_ids = tok.encode(args.prompt)
    T = len(input_ids)
    H = int(tcfg["hidden_size"])
    V = int(tcfg["vocab_size"])
    L = int(tcfg["num_hidden_layers"])
    D = int(tcfg["head_dim"])
    rope_theta = float(tcfg["rope_parameters"]["rope_theta"])
    prf = float(tcfg["rope_parameters"]["partial_rotary_factor"])
    eps = float(tcfg["rms_norm_eps"])

    print(f"Prompt ({T} tokens): {args.prompt!r}")
    print(f"Token IDs: {input_ids}", flush=True)

    state = Qwen35LayerState(tcfg, max_seq=T + args.num_greedy + 4)
    tap_ids = list(TAP_LAYERS) + [-1]
    taps: Dict[int, np.ndarray] = {}

    with SafeTensorsReader(args.model_dir) as reader:
        # 1. Prompt prefill
        x = reader.get_rows_fp32("model.language_model.embed_tokens.weight", np.array(input_ids))
        cos_p, sin_p = compute_partial_rope_cos_sin(np.arange(T), D, prf, rope_theta)
        for l in range(L):
            x = forward_layer_fp32(reader, tcfg, state, l, x, 0, cos_p, sin_p)
            if l in TAP_LAYERS:
                taps[l] = x.copy()
                print(f"  [prefill] layer {l:2d}: norm(last)={np.linalg.norm(x[-1]):.4f}", flush=True)

        final_norm_w = reader.get_fp32("model.language_model.norm.weight")
        x_final = rms_norm_zero_centered(x, final_norm_w, eps)
        taps[-1] = x_final.copy()
        print(f"  [prefill] final_norm: norm(last)={np.linalg.norm(x_final[-1]):.4f}", flush=True)

        last_logits = compute_logits_chunked(reader, x_final[-1], V)
        top_k = 32
        topk_idx = np.argpartition(last_logits, -top_k)[-top_k:]
        topk_idx = topk_idx[np.argsort(last_logits[topk_idx])[::-1]]
        topk_vals = last_logits[topk_idx]

        print("Top-5 prompt logits:")
        for r in range(5):
            tid = int(topk_idx[r])
            print(f"  #{r+1}: id={tid:6d} logit={float(topk_vals[r]):8.4f} tok={tok.decode_token(tid)!r}")

        # 2. 8 greedy decode steps
        greedy_ids: List[int] = [int(topk_idx[0])]
        cur_pos = T
        for step in range(1, args.num_greedy):
            tok_id = greedy_ids[-1]
            xt = reader.get_rows_fp32("model.language_model.embed_tokens.weight", np.array([tok_id]))
            cos_t, sin_t = compute_partial_rope_cos_sin(np.array([cur_pos]), D, prf, rope_theta)
            for l in range(L):
                xt = forward_layer_fp32(reader, tcfg, state, l, xt, cur_pos, cos_t, sin_t)
            xt_f = rms_norm_zero_centered(xt, final_norm_w, eps)
            lg = compute_logits_chunked(reader, xt_f[0], V)
            nxt = int(np.argmax(lg))
            greedy_ids.append(nxt)
            cur_pos += 1
            print(f"  [greedy {step}/{args.num_greedy - 1}] id={nxt} ({tok.decode_token(nxt)!r})", flush=True)

    print(f"Greedy decoded ({len(greedy_ids)} tok): {tok.decode(greedy_ids)!r}")

    # Write GLD2 binary
    args.out_bin.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_bin, "wb") as f:
        hdr = struct.pack(
            "<7I9I",
            GOLDEN_MAGIC_V2,
            T,
            H,
            V,
            len(tap_ids),
            len(greedy_ids),
            top_k,
            *([0] * 9),
        )
        assert len(hdr) == 64
        f.write(hdr)
        f.write(np.array(tap_ids, dtype="<i4").tobytes())
        f.write(np.array(input_ids, dtype="<u4").tobytes())
        for tid in tap_ids:
            f.write(np.ascontiguousarray(taps[tid], dtype="<f4").tobytes())
        f.write(np.ascontiguousarray(last_logits, dtype="<f4").tobytes())
        f.write(np.array(topk_idx, dtype="<u4").tobytes())
        f.write(np.ascontiguousarray(topk_vals, dtype="<f4").tobytes())
        f.write(np.array(greedy_ids, dtype="<u4").tobytes())

    summary = {
        "prompt": args.prompt,
        "input_ids": input_ids,
        "num_tokens": T,
        "hidden_size": H,
        "vocab_size": V,
        "tap_layer_ids": tap_ids,
        "top_k": top_k,
        "topk_ids": [int(i) for i in topk_idx],
        "topk_logits": [float(v) for v in topk_vals],
        "topk_tokens": [tok.decode_token(int(i)) for i in topk_idx[:10]],
        "greedy_ids": greedy_ids,
        "greedy_text": tok.decode(greedy_ids),
        "elapsed_sec": round(time.monotonic() - t0, 2),
    }
    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {args.out_bin} ({args.out_bin.stat().st_size / 1024:.1f} KiB) in {time.monotonic() - t0:.1f}s")


if __name__ == "__main__":
    main()
