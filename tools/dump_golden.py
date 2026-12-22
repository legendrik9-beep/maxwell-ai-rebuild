#!/usr/bin/env python3
"""Generate golden reference logits and Layer-0 checksums for Qwen3-0.6B.

Uses pure PyTorch CPU forward pass matching HuggingFace Qwen3ForCausalLM math:
- RMSNorm in FP32 with eps from config.json
- Per-head QK-Norm (q_norm, k_norm)
- Half-split RoPE with inv_freq computed in float64
- GQA 16:8 with causal mask
- SwiGLU MLP (silu(gate) * up)
- Tied embed_tokens / lm_head

Writes:
- <out-prefix>.bin: binary golden logits for all prompt tokens (format below)
- <out-prefix>.json: human-readable metadata, top-10 per token, Layer-0 checksums

Binary format (<out-prefix>.bin):
  uint32 magic = 0x31444C47 ("GLD1" LE)
  uint32 num_tokens
  uint32 vocab_size
  uint32 token_ids[num_tokens]
  float32 logits[num_tokens][vocab_size]
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

GOLDEN_MAGIC = 0x31444C47  # "GLD1"


def load_weights_fp32(model_dir: Path) -> Dict[str, torch.Tensor]:
    weights: Dict[str, torch.Tensor] = {}
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        files = sorted(set(index["weight_map"].values()))
    else:
        files = ["model.safetensors"]

    for fname in files:
        with safe_open(str(model_dir / fname), framework="pt", device="cpu") as f:
            for k in f.keys():
                weights[k] = f.get_tensor(k).to(torch.float32)
    return weights


def encode_prompt_minimal(model_dir: Path, text: str) -> list[int]:
    """Encode prompt using tokenizer.json via vocab + merges (no transformers dependency)."""
    tok_json = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    vocab: Dict[str, int] = tok_json["model"]["vocab"]
    merges = tok_json["model"]["merges"]
    merge_rank: Dict[tuple[str, str], int] = {}
    for rank, m in enumerate(merges):
        if isinstance(m, str):
            a, b = m.split(" ", 1)
        else:
            a, b = m[0], m[1]
        merge_rank[(a, b)] = rank

    # GPT-2 bytes_to_unicode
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
    b2u = dict(zip(bs, [chr(c) for c in cs]))

    # Simple whitespace/word pre-tokenizer suitable for ASCII prompts like "The capital of France is"
    import re
    chunks = re.findall(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+", text)

    ids: list[int] = []
    for chunk in chunks:
        word = [b2u[b] for b in chunk.encode("utf-8")]
        while len(word) > 1:
            pairs = [(word[i], word[i + 1]) for i in range(len(word) - 1)]
            best = min(pairs, key=lambda p: merge_rank.get(p, float("inf")))
            if best not in merge_rank:
                break
            a, b = best
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    new_word.append(a + b)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word
        for piece in word:
            ids.append(vocab[piece])
    return ids


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    var = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(var + eps) * weight


def apply_rope_half_split(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [seq, num_heads, head_dim]; cos, sin: [seq, 1, head_dim/2]
    d2 = x.shape[-1] // 2
    x1 = x[..., :d2]
    x2 = x[..., d2:]
    out1 = x1 * cos - x2 * sin
    out2 = x2 * cos + x1 * sin
    return torch.cat([out1, out2], dim=-1)


@torch.no_grad()
def forward_qwen3(
    cfg: dict,
    weights: Dict[str, torch.Tensor],
    token_ids: list[int],
) -> tuple[torch.Tensor, dict]:
    L = int(cfg["num_hidden_layers"])
    nH = int(cfg["num_attention_heads"])
    nKV = int(cfg["num_key_value_heads"])
    D = int(cfg["head_dim"])
    eps = float(cfg["rms_norm_eps"])
    theta = float(cfg["rope_theta"])
    tied = bool(cfg.get("tie_word_embeddings", True))

    seq = len(token_ids)
    ids = torch.tensor(token_ids, dtype=torch.long)

    # inv_freq in float64 per SPEC_MXW.md
    idx = torch.arange(0, D, 2, dtype=torch.float64)
    inv_freq = 1.0 / (theta ** (idx / float(D)))
    pos = torch.arange(seq, dtype=torch.float64)
    freqs = torch.outer(pos, inv_freq)  # [seq, D/2]
    cos = torch.cos(freqs).to(torch.float32).unsqueeze(1)  # [seq, 1, D/2]
    sin = torch.sin(freqs).to(torch.float32).unsqueeze(1)

    emb = weights["model.embed_tokens.weight"]
    x = emb[ids]  # [seq, H]

    layer0_checks: dict = {
        "embed_pos0_sum": float(x[0].sum()),
        "embed_pos0_l2": float(x[0].norm()),
    }

    kv_rep = nH // nKV
    scale = 1.0 / math.sqrt(float(D))

    for l in range(L):
        p = f"model.layers.{l}"
        xb = rms_norm(x, weights[f"{p}.input_layernorm.weight"], eps)
        q = F.linear(xb, weights[f"{p}.self_attn.q_proj.weight"]).view(seq, nH, D)
        k = F.linear(xb, weights[f"{p}.self_attn.k_proj.weight"]).view(seq, nKV, D)
        v = F.linear(xb, weights[f"{p}.self_attn.v_proj.weight"]).view(seq, nKV, D)

        if l == 0:
            layer0_checks["input_norm_pos0_sum"] = float(xb[0].sum())
            layer0_checks["q_proj_pos0_sum"] = float(q[0].sum())
            layer0_checks["k_proj_pos0_sum"] = float(k[0].sum())
            layer0_checks["v_proj_pos0_sum"] = float(v[0].sum())

        q = rms_norm(q, weights[f"{p}.self_attn.q_norm.weight"], eps)
        k = rms_norm(k, weights[f"{p}.self_attn.k_norm.weight"], eps)
        if l == 0:
            layer0_checks["q_norm_pos0_sum"] = float(q[0].sum())
            layer0_checks["k_norm_pos0_sum"] = float(k[0].sum())

        q = apply_rope_half_split(q, cos, sin)
        k = apply_rope_half_split(k, cos, sin)
        if l == 0:
            layer0_checks["q_rope_pos0_sum"] = float(q[0].sum())
            layer0_checks["k_rope_pos0_sum"] = float(k[0].sum())

        # Expand KV heads for GQA
        k_exp = k.repeat_interleave(kv_rep, dim=1)  # [seq, nH, D]
        v_exp = v.repeat_interleave(kv_rep, dim=1)

        # Causal attention: [nH, seq, D]
        qh = q.transpose(0, 1)
        kh = k_exp.transpose(0, 1)
        vh = v_exp.transpose(0, 1)
        scores = torch.matmul(qh, kh.transpose(-2, -1)) * scale
        mask = torch.triu(torch.ones(seq, seq, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        attn = torch.matmul(probs, vh).transpose(0, 1).contiguous().view(seq, nH * D)

        o = F.linear(attn, weights[f"{p}.self_attn.o_proj.weight"])
        x = x + o
        if l == 0:
            layer0_checks["after_attn_pos0_sum"] = float(x[0].sum())
            layer0_checks["after_attn_pos0_l2"] = float(x[0].norm())

        xb2 = rms_norm(x, weights[f"{p}.post_attention_layernorm.weight"], eps)
        gate = F.linear(xb2, weights[f"{p}.mlp.gate_proj.weight"])
        up = F.linear(xb2, weights[f"{p}.mlp.up_proj.weight"])
        hidden = F.silu(gate) * up
        mlp_out = F.linear(hidden, weights[f"{p}.mlp.down_proj.weight"])
        x = x + mlp_out
        if l == 0:
            layer0_checks["layer0_out_pos0_sum"] = float(x[0].sum())
            layer0_checks["layer0_out_pos0_l2"] = float(x[0].norm())
            layer0_checks["layer0_out_all_sum"] = float(x.sum())
            layer0_checks["layer0_out_all_l2"] = float(x.norm())

    x = rms_norm(x, weights["model.norm.weight"], eps)
    lm_head = emb if tied else weights["lm_head.weight"]
    logits = F.linear(x, lm_head)  # [seq, vocab]
    return logits, layer0_checks


def main() -> int:
    parser = argparse.ArgumentParser(description="Dump Qwen3 golden logits using PyTorch CPU")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--prompt", type=str, default="The capital of France is")
    parser.add_argument("--out-prefix", type=Path, required=True)
    args = parser.parse_args()

    cfg = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    token_ids = encode_prompt_minimal(args.model_dir, args.prompt)
    print(f"Prompt: {args.prompt!r}")
    print(f"Token IDs ({len(token_ids)}): {token_ids}")

    # Load reverse vocab for readable top-10 display
    tok_json = json.loads((args.model_dir / "tokenizer.json").read_text(encoding="utf-8"))
    id_to_tok = {v: k for k, v in tok_json["model"]["vocab"].items()}

    print("Loading weights into FP32 (PyTorch CPU)...")
    weights = load_weights_fp32(args.model_dir)
    print("Running forward pass...")
    logits, layer0_checks = forward_qwen3(cfg, weights, token_ids)
    logits_np = logits.numpy().astype("<f4")
    num_tokens, vocab_size = logits_np.shape

    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    bin_path = Path(str(args.out_prefix) + ".bin")
    json_path = Path(str(args.out_prefix) + ".json")

    with open(bin_path, "wb") as f:
        f.write(struct.pack("<3I", GOLDEN_MAGIC, num_tokens, vocab_size))
        f.write(struct.pack(f"<{num_tokens}I", *token_ids))
        f.write(logits_np.tobytes())

    top10_per_pos = []
    for pos in range(num_tokens):
        row = logits[pos]
        vals, idxs = torch.topk(row, 10)
        entries = [
            {
                "id": int(i),
                "token": id_to_tok.get(int(i), f"<id:{int(i)}>"),
                "logit": float(v),
            }
            for v, i in zip(vals, idxs)
        ]
        top10_per_pos.append(entries)
        print(f"Pos {pos} (input={token_ids[pos]} {id_to_tok.get(token_ids[pos], '')!r}) -> Top-1: {entries[0]}")

    meta = {
        "prompt": args.prompt,
        "torch_version": torch.__version__,
        "num_tokens": num_tokens,
        "vocab_size": vocab_size,
        "token_ids": token_ids,
        "layer0_checksums": layer0_checks,
        "top10_per_pos": top10_per_pos,
    }
    json_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {bin_path} ({bin_path.stat().st_size:,} B) and {json_path}")
    print("Layer-0 checksums:", json.dumps(layer0_checks, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
