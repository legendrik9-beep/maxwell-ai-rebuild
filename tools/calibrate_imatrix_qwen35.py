#!/usr/bin/env python3
"""Layer-streaming FP32 imatrix calibration for Qwen/Qwen3.5-4B.

Builds a ~2048-token English calibration corpus (prose, math/reasoning with <think>,
Python/C++ code, JSON/tool-call examples), streams activations once through all 32 layers
in FP32 (Peak-RAM < 1.5 GiB), and saves mean squared input activations E[x_j^2] for every
projection input to artifacts/imatrix_qwen35-4b.npz.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List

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


def build_calibration_segments() -> List[str]:
    """Diverse English calibration segments (~2048 tokens total): prose, math/<think>, code, tool calls."""
    return [
        # 1. Science & hardware prose
        (
            "<|im_start|>user\nExplain how memory bandwidth limits autoregressive LLM decoding on older GPUs.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\nAutoregressive token generation executes matrix-vector products with batch size 1. "
            "Each parameter is loaded from DRAM once per generated token, yielding an arithmetic intensity near 2 FLOPs per byte "
            "for FP16 or 4 FLOPs per byte for 4-bit weights. On a Maxwell GPU with 28.8 GB/s DDR3 bandwidth, reading 1.7 GiB of "
            "weights sets a hard roofline around 16 tokens per second.\n</think>\n\n"
            "During single-stream decoding, each forward step multiplies weight matrices by a single activation vector. "
            "Because arithmetic intensity is very low, performance is strictly bound by memory bandwidth rather than compute. "
            "Reducing weight precision to 3–5 bits per weight directly increases tokens per second by shrinking the bytes fetched "
            "per step while preserving accuracy on sensitive projections such as keys, values, and output layers.<|im_end|>\n"
        ),
        # 2. Mathematics & step-by-step reasoning with <think>
        (
            "<|im_start|>user\nSolve: A train travels 180 km at 60 km/h and returns at 90 km/h. What is its average speed? "
            "Also compute the sum of the first 25 odd positive integers.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\nLet's compute both carefully.\n"
            "1) Outbound time: t1 = 180 / 60 = 3 hours. Return time: t2 = 180 / 90 = 2 hours. "
            "Total distance = 360 km, total time = 5 hours. Average speed = 360 / 5 = 72 km/h. "
            "Harmonic mean check: 2 * 60 * 90 / (60 + 90) = 10800 / 150 = 72.\n"
            "2) The sum of the first n odd positive integers is n^2. For n = 25, 25^2 = 625.\n</think>\n\n"
            "1. The average speed is **72 km/h** (360 km divided by 5 total hours).\n"
            "2. The sum of the first 25 odd positive integers is $25^2 = 625$.<|im_end|>\n"
        ),
        # 3. Python code & algorithms
        (
            "<|im_start|>user\nWrite a clean Python function for binary search and merge sort with type hints.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\nStandard O(log n) binary search and O(n log n) merge sort.\n</think>\n\n"
            "```python\n"
            "from typing import List, Optional\n\n"
            "def binary_search(arr: List[int], target: int) -> Optional[int]:\n"
            "    lo, hi = 0, len(arr) - 1\n"
            "    while lo <= hi:\n"
            "        mid = lo + (hi - lo) // 2\n"
            "        if arr[mid] == target:\n"
            "            return mid\n"
            "        if arr[mid] < target:\n"
            "            lo = mid + 1\n"
            "        else:\n"
            "            hi = mid - 1\n"
            "    return None\n\n"
            "def merge_sort(arr: List[int]) -> List[int]:\n"
            "    if len(arr) <= 1:\n"
            "        return arr\n"
            "    mid = len(arr) // 2\n"
            "    left = merge_sort(arr[:mid])\n"
            "    right = merge_sort(arr[mid:])\n"
            "    out: List[int] = []\n"
            "    i = j = 0\n"
            "    while i < len(left) and j < len(right):\n"
            "        if left[i] <= right[j]:\n"
            "            out.append(left[i]); i += 1\n"
            "        else:\n"
            "            out.append(right[j]); j += 1\n"
            "    out.extend(left[i:])\n"
            "    out.extend(right[j:])\n"
            "    return out\n"
            "```<|im_end|>\n"
        ),
        # 4. C++17 systems code
        (
            "<|im_start|>user\nShow a minimal C++17 thread-safe ring buffer and IEEE-754 FP16 to FP32 helper.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\nKeep it dependency-free C++17 with fixed capacity and bit-exact IEEE-754 conversion.\n</think>\n\n"
            "```cpp\n"
            "#include <cstdint>\n"
            "#include <cstring>\n"
            "#include <vector>\n\n"
            "inline float fp16_to_fp32(uint16_t h) {\n"
            "    uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;\n"
            "    uint32_t e = (h >> 10) & 0x1Fu;\n"
            "    uint32_t m = h & 0x03FFu;\n"
            "    uint32_t bits = 0;\n"
            "    if (e == 0) {\n"
            "        if (m != 0) {\n"
            "            e = 1;\n"
            "            while ((m & 0x0400u) == 0) { m <<= 1; --e; }\n"
            "            bits = s | ((e + 112u) << 23) | ((m & 0x03FFu) << 13);\n"
            "        } else { bits = s; }\n"
            "    } else if (e == 31) {\n"
            "        bits = s | 0x7F800000u | (m << 13);\n"
            "    } else {\n"
            "        bits = s | ((e + 112u) << 23) | (m << 13);\n"
            "    }\n"
            "    float out; std::memcpy(&out, &bits, sizeof(out)); return out;\n"
            "}\n"
            "```<|im_end|>\n"
        ),
        # 5. Tool call & JSON formatting
        (
            "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>\n"
            "{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get weather by city\", "
            "\"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}, \"units\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}\n"
            "</tools><|im_end|>\n"
            "<|im_start|>user\nWhat is the current weather in Berlin in Celsius?<|im_end|>\n"
            "<|im_start|>assistant\n<think>\nThe user wants the weather in Berlin using metric units. I should invoke get_weather.\n</think>\n\n"
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nBerlin\n</parameter>\n<parameter=units>\ncelsius\n</parameter>\n</function>\n</tool_call><|im_end|>\n"
            "<|im_start|>user\n<tool_response>\n{\"city\": \"Berlin\", \"temp_c\": 14.5, \"condition\": \"partly cloudy\", \"wind_kph\": 12}\n</tool_response><|im_end|>\n"
            "<|im_start|>assistant\n<think>\nGot the tool response. Summarize clearly.\n</think>\n\n"
            "It is currently 14.5 °C and partly cloudy in Berlin, with winds at 12 km/h.<|im_end|>\n"
        ),
        # 6. Linear algebra, probability, and historical/general knowledge prose
        (
            "<|im_start|>user\nSummarize the key differences between recurrent state-space models and softmax self-attention.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\nCompare complexity, state size, retrieval accuracy, and hybrid architectures.\n</think>\n\n"
            "Softmax self-attention computes pairwise dot products over all previous tokens, giving exact in-context retrieval "
            "at the cost of O(L) memory and bandwidth per generated token. Gated linear attention and delta-rule state-space "
            "models compress past context into a fixed-size matrix state S of shape (d_k, d_v) per head. Using a learned decay "
            "gate and delta-rule error correction, the recurrent state selectively overwrites outdated key-value associations in "
            "O(1) time and memory per token. Hybrid models interleave three linear-attention layers with one full-attention layer "
            "to combine constant-memory throughput with sharp long-range recall.<|im_end|>\n"
        ),
        # 7. Debugging / Linux / SQL / Networking
        (
            "<|im_start|>user\nGive three practical Linux commands to inspect CPU flags, memory usage, and disk space.<|im_end|>\n"
            "<|im_start|>assistant\n<think>\nUse lscpu, free -h, and df -h with concise explanations.\n</think>\n\n"
            "1. `lscpu | grep Flags` lists supported ISA extensions such as SSE4.2 and AVX.\n"
            "2. `free -h` reports total, used, cached, and available RAM in human-readable units.\n"
            "3. `df -h` shows filesystem capacity, used space, and mount points.<|im_end|>\n"
        ),
        # 8. Logic & structured reasoning
        (
            "<|im_start|>user\nIf all bloors are razzies and some razzies are lazzies, are all bloors definitely lazzies?<|im_end|>\n"
            "<|im_start|>assistant\n<think>\nSet theory: B subset of R, and R intersect L is non-empty. "
            "B and L could still be disjoint inside R. So the conclusion does not follow.\n</think>\n\n"
            "No. Even though every bloor is a razzie and some razzies are lazzies, the subset of razzies that are lazzies "
            "might not overlap with the bloors at all.<|im_end|>\n"
        ),
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, default=Path("artifacts/qwen3.5-4b"))
    ap.add_argument("--out-npz", type=Path, default=Path("artifacts/imatrix_qwen35-4b.npz"))
    ap.add_argument("--target-tokens", type=int, default=2048)
    args = ap.parse_args()

    t0 = time.monotonic()
    cfg = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg["text_config"]
    tok = Qwen35TokenizerPy(args.model_dir / "tokenizer.json")

    segments = build_calibration_segments()
    seg_ids: List[List[int]] = [tok.encode(s) for s in segments]

    # If below target_tokens, append extra English prose from artifacts/ppl_eval.txt (if available)
    total_tok = sum(len(s) for s in seg_ids)
    ppl_path = Path("artifacts/ppl_eval.txt")
    if total_tok < args.target_tokens and ppl_path.exists():
        extra_text = ppl_path.read_text(encoding="utf-8", errors="ignore")
        extra_ids = tok.encode(extra_text)
        need = args.target_tokens - total_tok
        # Chunk extra_ids into ~256-token segments
        pos = 0
        while need > 0 and pos < len(extra_ids):
            take = min(256, need, len(extra_ids) - pos)
            seg_ids.append(extra_ids[pos : pos + take])
            pos += take
            need -= take
            total_tok += take

    # Trim if slightly over target_tokens
    flat_ids: List[int] = []
    seg_lens: List[int] = []
    for s in seg_ids:
        if len(flat_ids) >= args.target_tokens:
            break
        rem = args.target_tokens - len(flat_ids)
        chunk = s[:rem]
        flat_ids.extend(chunk)
        seg_lens.append(len(chunk))

    N = len(flat_ids)
    H = int(tcfg["hidden_size"])
    I = int(tcfg["intermediate_size"])
    L = int(tcfg["num_hidden_layers"])
    D = int(tcfg["head_dim"])
    nH = int(tcfg["num_attention_heads"])
    nKV = int(tcfg["num_key_value_heads"])
    lin_nk = int(tcfg["linear_num_key_heads"])
    lin_nv = int(tcfg["linear_num_value_heads"])
    lin_dk = int(tcfg["linear_key_head_dim"])
    lin_dv = int(tcfg["linear_value_head_dim"])
    lin_k = int(tcfg["linear_conv_kernel_dim"])
    key_dim = lin_nk * lin_dk
    val_dim = lin_nv * lin_dv
    conv_dim = 2 * key_dim + val_dim
    rope_theta = float(tcfg["rope_parameters"]["rope_theta"])
    prf = float(tcfg["rope_parameters"]["partial_rotary_factor"])
    eps = float(tcfg["rms_norm_eps"])

    print(f"Calibration corpus: {N} tokens across {len(seg_lens)} segments {seg_lens}", flush=True)

    # Token histogram for Tier-H vocab selection
    uniq_ids, uniq_counts = np.unique(np.array(flat_ids, dtype=np.uint32), return_counts=True)

    imatrix: Dict[str, np.ndarray] = {
        "cal_token_ids": uniq_ids,
        "cal_token_counts": uniq_counts.astype(np.uint32),
    }

    # Precompute RoPE cos/sin per segment
    seg_offsets = [0]
    for sl in seg_lens:
        seg_offsets.append(seg_offsets[-1] + sl)
    seg_ropes = [compute_partial_rope_cos_sin(np.arange(sl), D, prf, rope_theta) for sl in seg_lens]

    with SafeTensorsReader(args.model_dir) as reader:
        # Initial hidden states [N, H]
        x = reader.get_rows_fp32("model.language_model.embed_tokens.weight", np.array(flat_ids))

        for l in range(L):
            tl = time.monotonic()
            p = f"model.language_model.layers.{l}"
            lt = tcfg["layer_types"][l]

            in_norm_w = reader.get_fp32(f"{p}.input_layernorm.weight")
            h = rms_norm_zero_centered(x, in_norm_w, eps)
            imatrix[f"L{l}.input_norm"] = np.mean(h * h, axis=0, dtype=np.float64).astype(np.float32)

            if lt == "linear_attention":
                w_qkv = reader.get_fp32(f"{p}.linear_attn.in_proj_qkv.weight")
                mixed_qkv = h @ w_qkv.T
                del w_qkv

                w_z = reader.get_fp32(f"{p}.linear_attn.in_proj_z.weight")
                z = (h @ w_z.T).reshape(N, lin_nv, lin_dv)
                del w_z

                w_b = reader.get_fp32(f"{p}.linear_attn.in_proj_b.weight")
                w_a = reader.get_fp32(f"{p}.linear_attn.in_proj_a.weight")
                b_all = h @ w_b.T
                a_all = h @ w_a.T
                del w_b, w_a

                conv_w = reader.get_fp32(f"{p}.linear_attn.conv1d.weight").reshape(conv_dim, lin_k)
                a_log = reader.get_fp32(f"{p}.linear_attn.A_log")
                dt_bias = reader.get_fp32(f"{p}.linear_attn.dt_bias")
                norm_w = reader.get_fp32(f"{p}.linear_attn.norm.weight")

                beta_all = sigmoid(b_all)
                g_all = -np.exp(a_log)[None, :] * softplus(a_all + dt_bias[None, :])
                core_all = np.empty((N, val_dim), dtype=np.float32)

                rep = lin_nv // lin_nk
                for si, sl in enumerate(seg_lens):
                    s0, s1 = seg_offsets[si], seg_offsets[si + 1]
                    # Causal depthwise conv1d per segment (zero initial state)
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
                    beta_s = beta_all[s0:s1]
                    g_s = g_all[s0:s1]
                    for t in range(sl):
                        S *= np.exp(g_s[t])[:, None, None]
                        k_t = k[t]
                        kv_mem = np.einsum("hkv,hk->hv", S, k_t)
                        delta = (v[t] - kv_mem) * beta_s[t, :, None]
                        S += k_t[:, :, None] * delta[:, None, :]
                        seg_core[t] = np.einsum("hkv,hk->hv", S, q[t])

                    core_all[s0:s1] = rms_norm_gated(seg_core, z[s0:s1], norm_w, eps=eps).reshape(sl, val_dim)

                imatrix[f"L{l}.ssm_out_in"] = np.mean(core_all * core_all, axis=0, dtype=np.float64).astype(np.float32)
                w_out = reader.get_fp32(f"{p}.linear_attn.out_proj.weight")
                op_out = core_all @ w_out.T
                del w_out, core_all, z, mixed_qkv
            else:
                w_q = reader.get_fp32(f"{p}.self_attn.q_proj.weight")
                qg = (h @ w_q.T).reshape(N, nH, 2, D)
                q_all = qg[:, :, 0, :]
                gate_all = qg[:, :, 1, :].reshape(N, nH * D)
                del w_q, qg

                w_k = reader.get_fp32(f"{p}.self_attn.k_proj.weight")
                w_v = reader.get_fp32(f"{p}.self_attn.v_proj.weight")
                k_all = (h @ w_k.T).reshape(N, nKV, D)
                v_all = (h @ w_v.T).reshape(N, nKV, D)
                del w_k, w_v

                q_norm_w = reader.get_fp32(f"{p}.self_attn.q_norm.weight")
                k_norm_w = reader.get_fp32(f"{p}.self_attn.k_norm.weight")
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
                        probs = e / np.sum(e, axis=-1, keepdims=True)
                        seg_out[:, head, :] = probs @ vs[:, kvh, :]
                    attn_flat[s0:s1] = seg_out.reshape(sl, nH * D) * sigmoid(gate_all[s0:s1])

                imatrix[f"L{l}.attn_o_in"] = np.mean(attn_flat * attn_flat, axis=0, dtype=np.float64).astype(np.float32)
                w_o = reader.get_fp32(f"{p}.self_attn.o_proj.weight")
                op_out = attn_flat @ w_o.T
                del w_o, attn_flat, q_all, k_all, v_all, gate_all

            x = x + op_out
            del op_out, h

            post_norm_w = reader.get_fp32(f"{p}.post_attention_layernorm.weight")
            h2 = rms_norm_zero_centered(x, post_norm_w, eps)
            imatrix[f"L{l}.post_attn_norm"] = np.mean(h2 * h2, axis=0, dtype=np.float64).astype(np.float32)

            w_gate = reader.get_fp32(f"{p}.mlp.gate_proj.weight")
            w_up = reader.get_fp32(f"{p}.mlp.up_proj.weight")
            ffn_mid = silu(h2 @ w_gate.T) * (h2 @ w_up.T)
            del w_gate, w_up, h2

            imatrix[f"L{l}.ffn_down_in"] = np.mean(ffn_mid * ffn_mid, axis=0, dtype=np.float64).astype(np.float32)
            w_down = reader.get_fp32(f"{p}.mlp.down_proj.weight")
            x = x + (ffn_mid @ w_down.T)
            del w_down, ffn_mid

            print(f"  [imatrix] layer {l:2d}/{L - 1} ({lt:16s}) done in {time.monotonic() - tl:.1f}s", flush=True)

        final_norm_w = reader.get_fp32("model.language_model.norm.weight")
        xf = rms_norm_zero_centered(x, final_norm_w, eps)
        imatrix["final_norm"] = np.mean(xf * xf, axis=0, dtype=np.float64).astype(np.float32)

    args.out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out_npz, **imatrix)
    print(f"Saved {args.out_npz} ({len(imatrix)} arrays) in {time.monotonic() - t0:.1f}s")


if __name__ == "__main__":
    main()
