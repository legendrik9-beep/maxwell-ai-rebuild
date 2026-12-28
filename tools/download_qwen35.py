#!/usr/bin/env python3
"""Selective, resumable text-only downloader & architecture auditor for Qwen/Qwen3.5-4B.

Downloads:
- Metadata files from HuggingFace (Qwen/Qwen3.5-4B)
- Official modeling_qwen3_5.py reference from huggingface/transformers (main)
- Only safetensors shards containing text backbone tensors (skipping pure visual.*/mtp.* shards)

Then audits tensor names, shapes, dtypes, and total text-backbone parameter count
purely from safetensors headers (0 weight bytes loaded into RAM).
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Set, Tuple

import httpx

HF_REPO = "Qwen/Qwen3.5-4B"
HF_BASE = f"https://huggingface.co/{HF_REPO}/resolve/main"
TRANSFORMERS_REF_URL = (
    "https://raw.githubusercontent.com/huggingface/transformers/main/"
    "src/transformers/models/qwen3_5/modeling_qwen3_5.py"
)

METADATA_REQUIRED = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
]

METADATA_OPTIONAL = [
    "generation_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "model.safetensors.index.json",
]


def is_text_backbone_tensor(name: str) -> bool:
    """Return True if tensor belongs to the Qwen3.5 text language model backbone."""
    if name.startswith("model.visual.") or name.startswith("visual.") or name.startswith("mtp."):
        return False
    if name.startswith("model.language_model."):
        return True
    if name.startswith("model.embed_tokens.") or name.startswith("model.layers.") or name.startswith("model.norm."):
        return True
    if name.startswith("lm_head."):
        return True
    return False


def download_file(
    client: httpx.Client,
    url: str,
    dest: Path,
    required: bool = True,
    chunk_size: int = 4 * 1024 * 1024,
) -> bool:
    """Resumable streaming download using HTTP Range headers and a .part file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")

    # Quick HEAD/GET check to know expected size if dest already exists
    if dest.exists() and not part.exists():
        try:
            head = client.head(url, follow_redirects=True)
            if head.status_code == 200:
                expected = int(head.headers.get("content-length", "0"))
                if expected == 0 or dest.stat().st_size == expected:
                    print(f"[skip] {dest.name} ({dest.stat().st_size / (1024**2):.2f} MiB already complete)")
                    return True
                else:
                    print(f"[redownload] {dest.name} size mismatch ({dest.stat().st_size} != {expected})")
        except Exception:
            print(f"[skip] {dest.name} (exists locally)")
            return True

    existing = part.stat().st_size if part.exists() else 0
    headers: Dict[str, str] = {}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    for attempt in range(5):
        try:
            with client.stream("GET", url, headers=headers, follow_redirects=True) as resp:
                if resp.status_code == 404:
                    if required:
                        raise RuntimeError(f"HTTP 404 for required file: {url}")
                    print(f"[optional-missing] {dest.name} (HTTP 404)")
                    return False
                if resp.status_code == 416:
                    # Range not satisfiable -> likely already complete
                    if part.exists():
                        part.rename(dest)
                    return True
                resp.raise_for_status()

                mode = "ab" if (existing > 0 and resp.status_code == 206) else "wb"
                if mode == "wb":
                    existing = 0

                is_compressed = bool(resp.headers.get("content-encoding"))
                content_len = 0 if is_compressed else int(resp.headers.get("content-length", "0"))
                total = existing + content_len if content_len > 0 else 0
                downloaded = existing
                t0 = time.monotonic()
                last_print = t0

                with open(part, mode) as f:
                    for chunk in resp.iter_bytes(chunk_size=chunk_size):
                        if not chunk:
                            continue
                        f.write(chunk)
                        downloaded += len(chunk)
                        now = time.monotonic()
                        if total > 5 * 1024 * 1024 and (now - last_print) >= 5.0:
                            mb = downloaded / (1024**2)
                            tot_mb = total / (1024**2)
                            speed = (downloaded - existing) / max(now - t0, 1e-3) / (1024**2)
                            pct = 100.0 * downloaded / total
                            print(
                                f"  {dest.name}: {mb:.1f} / {tot_mb:.1f} MiB ({pct:.1f}%) @ {speed:.1f} MiB/s",
                                flush=True,
                            )
                            last_print = now

            if total > 0 and part.stat().st_size != total:
                raise RuntimeError(
                    f"Incomplete download for {dest.name}: got {part.stat().st_size}, expected {total}"
                )
            part.rename(dest)
            dt = max(time.monotonic() - t0, 1e-3)
            print(
                f"[ok] {dest.name} ({dest.stat().st_size / (1024**2):.2f} MiB in {dt:.1f}s)",
                flush=True,
            )
            return True
        except Exception as e:
            if attempt == 4:
                raise
            print(f"[retry {attempt + 1}/5] {dest.name}: {e}", flush=True)
            existing = part.stat().st_size if part.exists() else 0
            headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
            time.sleep(2 ** attempt)
    return False


def read_safetensors_header(path: Path) -> Dict[str, dict]:
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    return {k: v for k, v in hdr.items() if k != "__metadata__"}


def audit_model(out_dir: Path, downloaded_shards: List[str]) -> None:
    print("\n================ QWEN3.5-4B ARCHITECTURE AUDIT ================")
    cfg_path = out_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    tcfg = cfg.get("text_config", cfg)

    print("Top-level model_type:", cfg.get("model_type"))
    print("architectures:", cfg.get("architectures"))
    print("tie_word_embeddings (top):", cfg.get("tie_word_embeddings"))
    print("tie_word_embeddings (text_config):", tcfg.get("tie_word_embeddings"))
    keys_of_interest = [
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "max_position_embeddings",
        "rms_norm_eps",
        "rope_theta",
        "rope_parameters",
        "partial_rotary_factor",
        "layer_types",
        "full_attention_interval",
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "linear_conv_kernel_dim",
        "attention_bias",
        "hidden_act",
        "bos_token_id",
        "eos_token_id",
        "pad_token_id",
    ]
    for k in keys_of_interest:
        if k in tcfg:
            print(f"  text_config.{k} = {tcfg[k]}")

    idx_path = out_dir / "model.safetensors.index.json"
    if idx_path.exists():
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        wmap: Dict[str, str] = idx["weight_map"]
        all_shards = sorted(set(wmap.values()))
        shard_summary: Dict[str, Tuple[int, int]] = {}
        for s in all_shards:
            text_cnt = sum(1 for k, v in wmap.items() if v == s and is_text_backbone_tensor(k))
            other_cnt = sum(1 for k, v in wmap.items() if v == s and not is_text_backbone_tensor(k))
            shard_summary[s] = (text_cnt, other_cnt)
        print("\nSafetensors shard breakdown:")
        for s, (tc, oc) in shard_summary.items():
            status = "DOWNLOADED" if s in downloaded_shards else ("SKIPPED (non-text)" if tc == 0 else "PENDING")
            print(f"  {s}: text_tensors={tc}, non_text_tensors={oc} [{status}]")

    # Inspect actual tensor shapes from downloaded shards
    text_tensors: Dict[str, dict] = {}
    non_text_count = 0
    for s in downloaded_shards:
        sp = out_dir / s
        if not sp.exists():
            continue
        hdr = read_safetensors_header(sp)
        for k, meta in hdr.items():
            if is_text_backbone_tensor(k):
                text_tensors[k] = meta
            else:
                non_text_count += 1

    if text_tensors:
        total_params = 0
        for k, meta in text_tensors.items():
            prod = 1
            for d in meta["shape"]:
                prod *= d
            total_params += prod

        print(f"\nText backbone tensors found: {len(text_tensors)} (non-text in same shards: {non_text_count})")
        print(f"Total text backbone parameters: {total_params:,}")

        # Show global tensors + layer 0 (DeltaNet) + first full_attention layer
        layer_types = tcfg.get("layer_types", [])
        first_lin = next((i for i, lt in enumerate(layer_types) if lt != "full_attention"), 0)
        first_full = next((i for i, lt in enumerate(layer_types) if lt == "full_attention"), 3)

        print("\nGlobal text tensors:")
        for k in sorted(text_tensors):
            if ".layers." not in k:
                print(f"  {k}: shape={text_tensors[k]['shape']} dtype={text_tensors[k]['dtype']}")

        print(f"\nSample linear/DeltaNet layer {first_lin} tensors:")
        pat_lin = f".layers.{first_lin}."
        for k in sorted(text_tensors):
            if pat_lin in k:
                print(f"  {k}: shape={text_tensors[k]['shape']} dtype={text_tensors[k]['dtype']}")

        print(f"\nSample full-attention layer {first_full} tensors:")
        pat_full = f".layers.{first_full}."
        for k in sorted(text_tensors):
            if pat_full in k:
                print(f"  {k}: shape={text_tensors[k]['shape']} dtype={text_tensors[k]['dtype']}")
    print("===============================================================\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path("artifacts/qwen3.5-4b"),
        help="Destination directory for Qwen3.5-4B artifacts",
    )
    ap.add_argument("--metadata-only", action="store_true", help="Only download metadata and reference code")
    ap.add_argument("--audit-only", action="store_true", help="Only run audit on existing local files")
    args = ap.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    headers = {"User-Agent": "maxwell-llm/0.3"}
    hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    timeout = httpx.Timeout(connect=30.0, read=120.0, write=30.0, pool=30.0)
    downloaded_shards: List[str] = []

    if not args.audit_only:
        with httpx.Client(headers=headers, timeout=timeout, http2=False) as client:
            for fname in METADATA_REQUIRED:
                download_file(client, f"{HF_BASE}/{fname}", out_dir / fname, required=True)
            for fname in METADATA_OPTIONAL:
                download_file(client, f"{HF_BASE}/{fname}", out_dir / fname, required=False)

            download_file(
                client,
                TRANSFORMERS_REF_URL,
                out_dir / "modeling_qwen3_5_ref.py",
                required=True,
            )

            idx_path = out_dir / "model.safetensors.index.json"
            shards_to_get: List[str] = []
            if idx_path.exists():
                idx = json.loads(idx_path.read_text(encoding="utf-8"))
                wmap: Dict[str, str] = idx["weight_map"]
                needed: Set[str] = set()
                all_shards: Set[str] = set(wmap.values())
                for tname, sfile in wmap.items():
                    if is_text_backbone_tensor(tname):
                        needed.add(sfile)
                shards_to_get = sorted(needed)
                skipped = sorted(all_shards - needed)
                print(f"\nText-backbone shards needed ({len(shards_to_get)}): {shards_to_get}")
                print(f"Pure non-text shards skipped ({len(skipped)}): {skipped}\n", flush=True)
            else:
                shards_to_get = ["model.safetensors"]

            if not args.metadata_only:
                for sfile in shards_to_get:
                    download_file(client, f"{HF_BASE}/{sfile}", out_dir / sfile, required=True)
                    downloaded_shards.append(sfile)
    else:
        idx_path = out_dir / "model.safetensors.index.json"
        if idx_path.exists():
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            needed = sorted({s for k, s in idx["weight_map"].items() if is_text_backbone_tensor(k)})
            downloaded_shards = [s for s in needed if (out_dir / s).exists()]
        elif (out_dir / "model.safetensors").exists():
            downloaded_shards = ["model.safetensors"]

    audit_model(out_dir, downloaded_shards)


if __name__ == "__main__":
    main()
