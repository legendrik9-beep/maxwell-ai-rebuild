#!/usr/bin/env python3
"""Generate FP32 golden reference for LiquidAI/LFM3-1.7B (pure PyTorch CPU).

Implements modeling_lfm3.py line-for-line in FP32 (no transformers runtime
dependency required, avoiding any Partial-RoPE version quirks):
- Lfm3RMSNorm with norm_eps = 1e-5
- Sandwich norms per layer: operator_norm, post_operator_norm, ffn_norm, post_ffn_norm
- Lfm3ShortConv: in_proj -> split (B, C, x) -> B*x -> causal depthwise conv1d (k=7, pad=6) -> C*h -> out_proj
- Lfm3Attention: q_norm/k_norm (per-head RMSNorm) -> Zero-Tail Partial RoPE (float32) -> GQA 16:4
  with scaling=1/sqrt(head_dim), optional sliding_window=256 -> sigmoid(gate_proj(hidden_states))
  applied per head before o_proj
- Lfm3MLP: w2(silu(w1(x)) * w3(x))
- Final norm: model.embedding_norm
- Tied embed_tokens / lm_head

Binary format (artifacts/golden_lfm3-1.7b.bin):
  Header (64 bytes, little-endian):
    uint32 magic            = 0x32444C47 ("GLD2")
    uint32 num_tokens       (T)
    uint32 hidden_size      (H = 2048)
    uint32 vocab_size       (V = 128000)
    uint32 num_tap_layers   (5: layer 0, 1, 2, 4, final_norm=-1)
    uint32 num_greedy       (8)
    uint32 top_k            (32)
    uint32 reserved[9]      (0)
  int32  tap_layer_ids[num_tap_layers] = [0, 1, 2, 4, -1]
  uint32 input_token_ids[T]
  float32 tap_hidden[num_tap_layers][T][H]
  float32 last_logits[V]
  uint32 topk_ids[top_k]
  float32 topk_logits[top_k]
  uint32 greedy_ids[num_greedy]
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

GOLDEN_MAGIC_V2 = 0x32444C47  # "GLD2"
TAP_LAYERS = [0, 1, 2, 4]


def load_weights_fp32(model_dir: Path) -> Dict[str, torch.Tensor]:
    weights: Dict[str, torch.Tensor] = {}
    with safe_open(str(model_dir / "model.safetensors"), framework="pt", device="cpu") as f:
        for k in f.keys():
            weights[k] = f.get_tensor(k).to(torch.float32)
    return weights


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


def pretokenize_lfm3(text: str) -> List[str]:
    """Python implementation matching LFM3 tokenizer.json Split regex:
    (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+
    """
    try:
        import regex as re_mod
        pat = re_mod.compile(
            r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        )
        return pat.findall(text)
    except ImportError:
        import unicodedata

        def is_l(ch: str) -> bool:
            return unicodedata.category(ch).startswith("L")

        def is_n(ch: str) -> bool:
            return unicodedata.category(ch).startswith("N")

        def is_s(ch: str) -> bool:
            return ch.isspace()

        out: List[str] = []
        n = len(text)
        i = 0
        while i < n:
            # 1) Contractions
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
            # 2) [^\r\n\p{L}\p{N}]?\p{L}+
            if is_l(ch0):
                j = i + 1
                while j < n and is_l(text[j]):
                    j += 1
                out.append(text[i:j])
                i = j
                continue
            if ch0 not in ("\r", "\n") and not is_n(ch0) and i + 1 < n and is_l(text[i + 1]):
                j = i + 2
                while j < n and is_l(text[j]):
                    j += 1
                out.append(text[i:j])
                i = j
                continue
            # 3) \p{N}{1,3}
            if is_n(ch0):
                j = i + 1
                while j < n and j - i < 3 and is_n(text[j]):
                    j += 1
                out.append(text[i:j])
                i = j
                continue
            # 4)  ?[^\s\p{L}\p{N}]+[\r\n]*
            pos = i + 1 if ch0 == " " else i
            if pos < n and not is_s(text[pos]) and not is_l(text[pos]) and not is_n(text[pos]):
                pos += 1
                while pos < n and not is_s(text[pos]) and not is_l(text[pos]) and not is_n(text[pos]):
                    pos += 1
                while pos < n and text[pos] in ("\r", "\n"):
                    pos += 1
                out.append(text[i:pos])
                i = pos
                continue
            # 5-7) whitespace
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


def encode_lfm3_text(tok_json: dict, text: str) -> List[int]:
    vocab: Dict[str, int] = tok_json["model"]["vocab"]
    merges = tok_json["model"]["merges"]
    merge_rank: Dict[Tuple[str, str], int] = {}
    for rank, m in enumerate(merges):
        if isinstance(m, str):
            a, b = m.split(" ", 1)
        else:
            a, b = m[0], m[1]
        merge_rank[(a, b)] = rank

    added = sorted(tok_json.get("added_tokens", []), key=lambda x: len(x["content"]), reverse=True)
    added_map = {a["content"]: int(a["id"]) for a in added}
    b2u = bytes_to_unicode()

    def bpe_encode_chunk(chunk: str) -> List[int]:
        word = [b2u[b] for b in chunk.encode("utf-8")]
        while len(word) > 1:
            best_pair = None
            best_rank = 1 << 30
            for k in range(len(word) - 1):
                r = merge_rank.get((word[k], word[k + 1]))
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
        return [vocab[p] for p in word]

    # Split by added tokens first (longest match)
    ids: List[int] = []
    pos = 0
    buf_start = 0
    while pos < len(text):
        matched = None
        for a_tok in added:
            s = a_tok["content"]
            if text.startswith(s, pos):
                matched = s
                break
        if matched is not None:
            if pos > buf_start:
                for chunk in pretokenize_lfm3(text[buf_start:pos]):
                    ids.extend(bpe_encode_chunk(chunk))
            ids.append(added_map[matched])
            pos += len(matched)
            buf_start = pos
        else:
            pos += 1
    if buf_start < len(text):
        for chunk in pretokenize_lfm3(text[buf_start:]):
            ids.extend(bpe_encode_chunk(chunk))
    return ids


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    var = x.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
    return (x.to(torch.float32) * torch.rsqrt(var + eps)) * weight.to(torch.float32)


def compute_zero_tail_inv_freq(head_dim: int, rope_theta: float, partial_rotary_factor: float) -> torch.Tensor:
    rope_angles = int(partial_rotary_factor * head_dim) // 2
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, 2 * rope_angles, 2, dtype=torch.float32) / head_dim))
    if rope_angles < head_dim // 2:
        inv_freq = torch.cat((inv_freq, torch.zeros(head_dim // 2 - rope_angles, dtype=torch.float32)))
    return inv_freq


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    # q, k: [T, nH, D]; cos, sin: [T, 1, D]
    q_out = (q * cos) + (rotate_half(q) * sin)
    k_out = (k * cos) + (rotate_half(k) * sin)
    return q_out, k_out


def forward_lfm3(
    weights: Dict[str, torch.Tensor],
    cfg: dict,
    input_ids: List[int],
    record_taps: bool = False,
) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
    eps = float(cfg["norm_eps"])
    num_layers = int(cfg["num_hidden_layers"])
    num_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    n_rep = num_heads // num_kv_heads
    scaling = head_dim ** -0.5
    sliding_window = int(cfg["sliding_window"])
    layer_types = cfg["layer_types"]
    conv_k = int(cfg["conv_L_cache"])
    use_sandwich = bool(cfg.get("use_sandwich_norm", True))

    rope_params = cfg["rope_parameters"]
    inv_freq_map = {
        lt: compute_zero_tail_inv_freq(
            head_dim,
            float(rp["rope_theta"]),
            float(rp.get("partial_rotary_factor", 1.0)),
        )
        for lt, rp in rope_params.items()
    }

    T = len(input_ids)
    pos = torch.arange(T, dtype=torch.float32)
    cos_sin_map = {}
    for lt, inv_f in inv_freq_map.items():
        freqs = pos[:, None] * inv_f[None, :]  # [T, D/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, D]
        cos_sin_map[lt] = (emb.cos()[:, None, :], emb.sin()[:, None, :])

    ids_t = torch.tensor(input_ids, dtype=torch.long)
    x = F.embedding(ids_t, weights["model.embed_tokens.weight"])  # [T, H]

    taps: Dict[int, torch.Tensor] = {}

    for l in range(num_layers):
        p = f"model.layers.{l}"
        lt = layer_types[l]
        residual = x
        xb = rms_norm(x, weights[f"{p}.operator_norm.weight"], eps)

        if lt == "conv":
            # Lfm3ShortConv: BCx = in_proj(xb).T -> chunk(3) -> B*x -> causal depthwise conv -> C*h -> out_proj
            bcx = F.linear(xb, weights[f"{p}.conv.in_proj.weight"]).transpose(0, 1)  # [3H, T]
            B_t, C_t, x_t = bcx.chunk(3, dim=0)  # each [H, T]
            h = (B_t * x_t).unsqueeze(0)  # [1, H, T]
            conv_w = weights[f"{p}.conv.conv.weight"]  # [H, 1, 7]
            h = F.conv1d(h, conv_w, bias=None, padding=conv_k - 1, groups=h.shape[1])[:, :, :T]
            y = (C_t * h.squeeze(0)).transpose(0, 1)  # [T, H]
            op_out = F.linear(y, weights[f"{p}.conv.out_proj.weight"])
        else:
            # Lfm3Attention
            q = F.linear(xb, weights[f"{p}.self_attn.q_proj.weight"]).view(T, num_heads, head_dim)
            k = F.linear(xb, weights[f"{p}.self_attn.k_proj.weight"]).view(T, num_kv_heads, head_dim)
            v = F.linear(xb, weights[f"{p}.self_attn.v_proj.weight"]).view(T, num_kv_heads, head_dim)

            q = rms_norm(q, weights[f"{p}.self_attn.q_norm.weight"], eps)
            k = rms_norm(k, weights[f"{p}.self_attn.k_norm.weight"], eps)

            cos, sin = cos_sin_map[lt]
            q, k = apply_rope(q, k, cos, sin)

            # [nH, T, D]
            q_t = q.transpose(0, 1)
            k_t = k.transpose(0, 1).repeat_interleave(n_rep, dim=0)
            v_t = v.transpose(0, 1).repeat_interleave(n_rep, dim=0)

            attn_w = torch.matmul(q_t, k_t.transpose(-2, -1)) * scaling  # [nH, T, T]
            mask = torch.triu(torch.full((T, T), float("-inf")), diagonal=1)
            if lt == "sliding_attention":
                # Keep positions t - s < sliding_window (i.e. mask out t - s >= sliding_window)
                mask = mask + torch.tril(torch.full((T, T), float("-inf")), diagonal=-sliding_window)
            attn_w = attn_w + mask.unsqueeze(0)
            attn_w = F.softmax(attn_w, dim=-1, dtype=torch.float32)
            attn_out = torch.matmul(attn_w, v_t).transpose(0, 1)  # [T, nH, D]

            # Sigmoid head gate computed from post-operator_norm hidden_states
            gate = torch.sigmoid(F.linear(xb, weights[f"{p}.self_attn.gate_proj.weight"])).unsqueeze(-1)  # [T, nH, 1]
            attn_out = (attn_out * gate).reshape(T, num_heads * head_dim)
            op_out = F.linear(attn_out, weights[f"{p}.self_attn.o_proj.weight"])

        if use_sandwich:
            op_out = rms_norm(op_out, weights[f"{p}.post_operator_norm.weight"], eps)
        x = residual + op_out

        ffn_in = rms_norm(x, weights[f"{p}.ffn_norm.weight"], eps)
        w1 = F.linear(ffn_in, weights[f"{p}.feed_forward.w1.weight"])
        w3 = F.linear(ffn_in, weights[f"{p}.feed_forward.w3.weight"])
        ffn_out = F.linear(F.silu(w1) * w3, weights[f"{p}.feed_forward.w2.weight"])
        if use_sandwich:
            ffn_out = rms_norm(ffn_out, weights[f"{p}.post_ffn_norm.weight"], eps)
        x = x + ffn_out

        if record_taps and l in TAP_LAYERS:
            taps[l] = x.clone()

    x = rms_norm(x, weights["model.embedding_norm.weight"], eps)
    if record_taps:
        taps[-1] = x.clone()

    logits = F.linear(x, weights["model.embed_tokens.weight"])  # tied lm_head
    return logits, taps


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=Path, default=Path("artifacts/lfm3-1.7b"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/golden_lfm3-1.7b.bin"))
    parser.add_argument("--json-out", type=Path, default=Path("artifacts/golden_lfm3-1.7b.json"))
    parser.add_argument("--num-greedy", type=int, default=16)
    args = parser.parse_args()

    cfg = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    tok_json = json.loads((args.model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    id_to_tok: Dict[int, str] = {int(v): k for k, v in tok_json["model"]["vocab"].items()}
    for a in tok_json.get("added_tokens", []):
        id_to_tok[int(a["id"])] = a["content"]

    # Verify Zero-Tail Partial RoPE frequencies explicitly
    head_dim = int(cfg["head_dim"])
    full_rp = cfg["rope_parameters"]["full_attention"]
    swa_rp = cfg["rope_parameters"]["sliding_attention"]
    full_inv = compute_zero_tail_inv_freq(head_dim, float(full_rp["rope_theta"]), float(full_rp.get("partial_rotary_factor", 1.0)))
    swa_inv = compute_zero_tail_inv_freq(head_dim, float(swa_rp["rope_theta"]), float(swa_rp.get("partial_rotary_factor", 1.0)))
    print(f"full_attention_inv_freq: len={len(full_inv)}, nonzero={(full_inv != 0).sum().item()}, "
          f"first={full_inv[0].item():.6f}, idx31={full_inv[31].item():.8f}, idx32={full_inv[32].item():.8f}, last={full_inv[-1].item():.8f}")
    print(f"sliding_attention_inv_freq: len={len(swa_inv)}, nonzero={(swa_inv != 0).sum().item()}, "
          f"first={swa_inv[0].item():.6f}, last={swa_inv[-1].item():.8f}")

    # Verified Prompt B (full ChatML with think tag, umlauts, numbers, punctuation)
    prompt = "<|startoftext|><|im_start|>user\nÜbung 2026: Wie groß ist 3+5?<|im_end|>\n<|im_start|>assistant\n<think>\n"
    input_ids = encode_lfm3_text(tok_json, prompt)
    print(f"Prompt ({len(input_ids)} tokens): {prompt!r}")
    print(f"Token IDs: {input_ids}")
    for tid in input_ids:
        print(f"  {tid:>6}  {id_to_tok.get(tid, '?')!r}")

    print("Loading weights in FP32...")
    weights = load_weights_fp32(args.model_dir)
    print(f"Loaded {len(weights)} tensors.")

    print("Running FP32 forward pass on prompt...")
    with torch.no_grad():
        logits, taps = forward_lfm3(weights, cfg, input_ids, record_taps=True)
        last_logits = logits[-1]  # [V]
        top_vals, top_ids = torch.topk(last_logits, 32)

        # Generate 8 greedy follow-up tokens
        gen_ids = list(input_ids)
        greedy_ids: List[int] = []
        for step in range(args.num_greedy):
            if step == 0:
                nxt = int(torch.argmax(last_logits).item())
            else:
                step_logits, _ = forward_lfm3(weights, cfg, gen_ids, record_taps=False)
                nxt = int(torch.argmax(step_logits[-1]).item())
            greedy_ids.append(nxt)
            gen_ids.append(nxt)

    print(f"Top-5 logits at last position:")
    for v, tid in zip(top_vals[:5].tolist(), top_ids[:5].tolist()):
        print(f"  id={tid:>6}  logit={v:>10.4f}  tok={id_to_tok.get(tid, '?')!r}")
    print(f"Greedy 8 follow-up IDs: {greedy_ids}")
    print("Greedy tokens:", [id_to_tok.get(tid, "?") for tid in greedy_ids])

    tap_ids = TAP_LAYERS + [-1]
    T = len(input_ids)
    H = int(cfg["hidden_size"])
    V = int(cfg["vocab_size"])
    top_k = 32

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "wb") as f:
        header = struct.pack(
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
        assert len(header) == 64
        f.write(header)
        f.write(struct.pack(f"<{len(tap_ids)}i", *tap_ids))
        f.write(struct.pack(f"<{T}I", *input_ids))
        for tid in tap_ids:
            arr = np.ascontiguousarray(taps[tid].numpy(), dtype="<f4")
            assert arr.shape == (T, H)
            f.write(arr.tobytes())
        f.write(np.ascontiguousarray(last_logits.numpy(), dtype="<f4").tobytes())
        f.write(struct.pack(f"<{top_k}I", *top_ids.tolist()))
        f.write(struct.pack(f"<{top_k}f", *top_vals.tolist()))
        f.write(struct.pack(f"<{len(greedy_ids)}I", *greedy_ids))

    tap_summary = {}
    for tid in tap_ids:
        t = taps[tid]
        label = f"layer_{tid}" if tid >= 0 else "final_norm"
        tap_summary[label] = {
            "shape": list(t.shape),
            "l2_last": float(t[-1].norm().item()),
            "min": float(t.min().item()),
            "max": float(t.max().item()),
            "first4_last": [round(float(x), 6) for x in t[-1, :4].tolist()],
        }

    meta = {
        "model": "LiquidAI/LFM3-1.7B",
        "dtype": "fp32",
        "prompt": prompt,
        "input_ids": input_ids,
        "input_tokens": [id_to_tok.get(tid, "?") for tid in input_ids],
        "tap_layers": tap_ids,
        "tap_summary": tap_summary,
        "full_attention_inv_freq_nonzero": int((full_inv != 0).sum().item()),
        "sliding_attention_inv_freq_nonzero": int((swa_inv != 0).sum().item()),
        "top32_ids": top_ids.tolist(),
        "top32_logits": [round(float(x), 6) for x in top_vals.tolist()],
        "greedy_8_ids": greedy_ids,
        "greedy_8_tokens": [id_to_tok.get(tid, "?") for tid in greedy_ids],
        "output_bin": str(args.output),
        "output_bytes": args.output.stat().st_size,
    }
    args.json_out.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {args.output} ({args.output.stat().st_size:,} B) and {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
