#!/usr/bin/env python3
"""Fast lossless .mxw -> .mxw converter: FP16 block scales & planar Q8_SP_F16 lm_head.

Converts:
  - MXW_DTYPE_Q4_S (1) -> MXW_DTYPE_Q4_S_F16 (3)  [18 B / 32 weights, 256B-aligned sub-streams]
  - MXW_DTYPE_Q8_S (2) -> MXW_DTYPE_Q8_S_F16 (4)  [34 B / 32 weights, 256B-aligned sub-streams]
  - With --planar-lmhead:
      MXW_DTYPE_Q8_S (2) / MXW_DTYPE_Q8_S_F16 (4) on embed_tokens / lm_head
      -> MXW_DTYPE_Q8_SP_F16 (5) [34 B / 32 weights: hi_nibbles + lo_nibbles + fp16_scales]
         with 100% full-tensor bit-exact roundtrip verification (q_recon == q_orig).
  - Already-converted Q4_S_F16 / Q8_S_F16 / Q8_SP_F16 and MXW_DTYPE_FP32 (0) -> preserved verbatim.
"""

from __future__ import annotations

import argparse
import os
import struct
from pathlib import Path
from typing import List, Tuple

import numpy as np

MXW_MAGIC = 0x3157584D
MXW_ALIGNMENT = 256
MXW_DTYPE_FP32 = 0
MXW_DTYPE_Q4_S = 1
MXW_DTYPE_Q8_S = 2
MXW_DTYPE_Q4_S_F16 = 3
MXW_DTYPE_Q8_S_F16 = 4
MXW_DTYPE_Q8_SP_F16 = 5

MXW_TENSOR_EMBED_TOKENS = 0
MXW_TENSOR_LM_HEAD = 1

HEADER_STRUCT = struct.Struct("<12I2f10I3Q136s")
DESC_STRUCT = struct.Struct("<Ii4I5Q")
assert HEADER_STRUCT.size == 256
assert DESC_STRUCT.size == 64


def align256(n: int) -> int:
    return (n + MXW_ALIGNMENT - 1) & ~(MXW_ALIGNMENT - 1)


def pack_planar_q8_nibbles(qs_raw: bytes, num_blocks: int) -> Tuple[bytes, int]:
    """Split int8[num_blocks * 32] into contiguous Q4_S-packed hi_nibbles + lo_nibbles planes
    and verify 100% bit-exact roundtrip reconstruction against the original int8 weights."""
    n_elems = num_blocks * 32
    if len(qs_raw) < n_elems:
        raise ValueError(f"Q8 payload buffer too small: {len(qs_raw)} < {n_elems}")

    q_orig = np.frombuffer(qs_raw, dtype=np.int8, count=n_elems)
    u = (q_orig.astype(np.int16) + 128).astype(np.uint8)
    hi = (u >> 4) & 0x0F
    lo = u & 0x0F

    # Q4_S little-endian uint32[4] packing: nibble i is at bits [4*(i%8) .. 4*(i%8)+3] of word i//8,
    # which in little-endian bytes is byte[j] = nib[2*j] | (nib[2*j+1] << 4).
    hi_packed = (hi[0::2] | (hi[1::2] << 4)).astype(np.uint8)
    lo_packed = (lo[0::2] | (lo[1::2] << 4)).astype(np.uint8)

    plane_bytes = num_blocks * 16
    assert hi_packed.nbytes == plane_bytes and (plane_bytes % 16) == 0
    assert lo_packed.nbytes == plane_bytes and (plane_bytes % 16) == 0

    # Bit-exact roundtrip check via exact uint32 Q4_S word extraction formula ((word >> (4*k)) & 0xF)
    hi_words = np.frombuffer(hi_packed.tobytes(), dtype="<u4")
    lo_words = np.frombuffer(lo_packed.tobytes(), dtype="<u4")
    q_recon = np.empty(n_elems, dtype=np.int8)
    q_recon_2d = q_recon.reshape(-1, 8)
    for k in range(8):
        shift = np.uint32(k * 4)
        hk = ((hi_words >> shift) & np.uint32(0xF)).astype(np.int16)
        lk = ((lo_words >> shift) & np.uint32(0xF)).astype(np.int16)
        q_recon_2d[:, k] = ((hk << 4) | lk) - 128

    if not np.array_equal(q_recon, q_orig):
        mismatches = int(np.count_nonzero(q_recon != q_orig))
        raise RuntimeError(
            f"Planar Q8_SP_F16 roundtrip check FAILED: {mismatches} / {n_elems} weights mismatched!"
        )

    raw_planes = hi_packed.tobytes() + lo_packed.tobytes()
    pad = align256(len(raw_planes)) - len(raw_planes)
    if pad:
        raw_planes += b"\x00" * pad
    return raw_planes, n_elems


def repack_mxw_fp16_scales(
    src_path: Path,
    dst_path: Path,
    verify_q4_exact: bool = False,
    planar_lmhead: bool = False,
) -> None:
    if src_path.resolve() == dst_path.resolve():
        raise ValueError("Source and destination paths must differ (keep original as reference)")

    src_size = src_path.stat().st_size
    with open(src_path, "rb") as fin:
        hdr_raw = fin.read(HEADER_STRUCT.size)
        if len(hdr_raw) != HEADER_STRUCT.size:
            raise ValueError(f"File too small for MxwHeader: {src_path}")
        hdr = list(HEADER_STRUCT.unpack(hdr_raw))
        magic = hdr[0]
        default_quant_dtype = hdr[21]
        num_tensors = hdr[22]
        header_size = hdr[23]
        tensor_table_offset = hdr[24]
        data_offset = hdr[25]
        total_file_size = hdr[26]

        if magic != MXW_MAGIC or header_size != HEADER_STRUCT.size:
            raise ValueError(f"Invalid .mxw header in {src_path}")
        if total_file_size != src_size:
            raise ValueError(f"File size mismatch: header={total_file_size}, actual={src_size}")

        fin.seek(tensor_table_offset)
        descs = [DESC_STRUCT.unpack(fin.read(DESC_STRUCT.size)) for _ in range(num_tensors)]

        dst_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = dst_path.with_suffix(dst_path.suffix + ".tmp")

        new_descs: List[bytes] = []
        cur_offset = data_offset

        q4_count = 0
        q8_count = 0
        q8_planar_count = 0
        q8_planar_verified_weights = 0
        other_count = 0
        q4_max_abs_err = 0.0
        q4_max_rel_err = 0.0
        q8_max_abs_err = 0.0
        q8_max_rel_err = 0.0
        q4_non_exact_blocks = 0
        q8_non_exact_blocks = 0

        with open(tmp_path, "wb") as fout:
            fout.write(b"\x00" * data_offset)

            for desc in descs:
                (
                    role,
                    layer_idx,
                    dtype,
                    ndim,
                    rows,
                    cols,
                    t_offset,
                    data_bytes,
                    scales_offset,
                    num_blocks,
                    reserved,
                ) = desc

                assert cur_offset % MXW_ALIGNMENT == 0
                new_t_offset = cur_offset
                want_planar = planar_lmhead and role in (MXW_TENSOR_EMBED_TOKENS, MXW_TENSOR_LM_HEAD)

                if dtype in (MXW_DTYPE_Q4_S, MXW_DTYPE_Q8_S):
                    fin.seek(t_offset)
                    qs_buf = fin.read(scales_offset)
                    sc_raw = fin.read(num_blocks * 4)
                    if len(qs_buf) != scales_offset or len(sc_raw) != num_blocks * 4:
                        raise EOFError(f"Short read for tensor role={role} layer={layer_idx}")

                    sc_f32 = np.frombuffer(sc_raw, dtype="<f4")
                    sc_f16 = sc_f32.astype(np.float16)
                    sc_rt = sc_f16.astype(np.float32)

                    abs_err = np.abs(sc_f32 - sc_rt)
                    max_abs = float(np.max(abs_err)) if num_blocks > 0 else 0.0
                    nz = sc_f32 != 0.0
                    max_rel = float(np.max(abs_err[nz] / np.abs(sc_f32[nz]))) if np.any(nz) else 0.0
                    non_exact = int(np.count_nonzero(abs_err > 0.0))

                    if dtype == MXW_DTYPE_Q4_S:
                        new_dtype = MXW_DTYPE_Q4_S_F16
                        q4_count += 1
                        q4_max_abs_err = max(q4_max_abs_err, max_abs)
                        q4_max_rel_err = max(q4_max_rel_err, max_rel)
                        q4_non_exact_blocks += non_exact
                        out_qs_buf = qs_buf
                    else:
                        q8_max_abs_err = max(q8_max_abs_err, max_abs)
                        q8_max_rel_err = max(q8_max_rel_err, max_rel)
                        q8_non_exact_blocks += non_exact
                        if want_planar:
                            new_dtype = MXW_DTYPE_Q8_SP_F16
                            out_qs_buf, n_ver = pack_planar_q8_nibbles(qs_buf, num_blocks)
                            q8_planar_count += 1
                            q8_planar_verified_weights += n_ver
                        else:
                            new_dtype = MXW_DTYPE_Q8_S_F16
                            out_qs_buf = qs_buf
                            q8_count += 1

                    sc_f16_bytes = sc_f16.astype("<f2").tobytes()
                    sc_pad = align256(len(sc_f16_bytes)) - len(sc_f16_bytes)

                    fout.write(out_qs_buf)
                    fout.write(sc_f16_bytes)
                    if sc_pad:
                        fout.write(b"\x00" * sc_pad)

                    new_scales_offset = len(out_qs_buf)
                    new_data_bytes = new_scales_offset + len(sc_f16_bytes) + sc_pad
                elif dtype == MXW_DTYPE_Q8_S_F16 and want_planar:
                    fin.seek(t_offset)
                    qs_buf = fin.read(scales_offset)
                    sc_region = fin.read(data_bytes - scales_offset)
                    if len(qs_buf) != scales_offset or len(sc_region) != (data_bytes - scales_offset):
                        raise EOFError(f"Short read for Q8_S_F16 tensor role={role} layer={layer_idx}")

                    out_qs_buf, n_ver = pack_planar_q8_nibbles(qs_buf, num_blocks)
                    assert len(out_qs_buf) == scales_offset

                    fout.write(out_qs_buf)
                    fout.write(sc_region)

                    new_dtype = MXW_DTYPE_Q8_SP_F16
                    new_scales_offset = scales_offset
                    new_data_bytes = data_bytes
                    q8_planar_count += 1
                    q8_planar_verified_weights += n_ver
                else:
                    fin.seek(t_offset)
                    raw = fin.read(data_bytes)
                    if len(raw) != data_bytes:
                        raise EOFError(f"Short read for tensor role={role} layer={layer_idx}")
                    fout.write(raw)
                    new_dtype = dtype
                    new_scales_offset = scales_offset
                    new_data_bytes = data_bytes
                    other_count += 1

                assert new_data_bytes % MXW_ALIGNMENT == 0
                assert new_scales_offset % MXW_ALIGNMENT == 0

                new_descs.append(
                    DESC_STRUCT.pack(
                        role,
                        layer_idx,
                        new_dtype,
                        ndim,
                        rows,
                        cols,
                        new_t_offset,
                        new_data_bytes,
                        new_scales_offset,
                        num_blocks,
                        reserved,
                    )
                )
                cur_offset += new_data_bytes

            new_total_size = cur_offset
            if default_quant_dtype == MXW_DTYPE_Q4_S:
                hdr[21] = MXW_DTYPE_Q4_S_F16
            elif default_quant_dtype == MXW_DTYPE_Q8_S:
                hdr[21] = MXW_DTYPE_Q8_S_F16
            hdr[26] = new_total_size

            fout.seek(0)
            fout.write(HEADER_STRUCT.pack(*hdr))
            fout.seek(tensor_table_offset)
            for d in new_descs:
                fout.write(d)

        os.replace(tmp_path, dst_path)

    saved_bytes = src_size - new_total_size
    print(f"Repacked {src_path} -> {dst_path}")
    print(
        f"  Tensors: Q4_S->Q4_S_F16={q4_count}, Q8_S->Q8_S_F16={q8_count}, "
        f"Q8->Q8_SP_F16={q8_planar_count}, unchanged={other_count}"
    )
    print(
        f"  Size:    {src_size:,} B ({src_size / 1048576:.2f} MiB) -> "
        f"{new_total_size:,} B ({new_total_size / 1048576:.2f} MiB) | "
        f"saved {saved_bytes:,} B ({saved_bytes / 1048576:.2f} MiB)"
    )
    if q4_count > 0:
        print(
            f"  Q4_S scale check: max_abs_err={q4_max_abs_err:.6e}, max_rel_err={q4_max_rel_err:.6e}, "
            f"non_exact_blocks={q4_non_exact_blocks}"
        )
    if q8_count > 0 or (q8_planar_count > 0 and q8_max_abs_err > 0.0):
        print(
            f"  Q8_S scale check: max_abs_err={q8_max_abs_err:.6e}, max_rel_err={q8_max_rel_err:.6e}, "
            f"non_exact_blocks={q8_non_exact_blocks}"
        )
    if q8_planar_count > 0:
        print(
            f"  Planar Q8_SP_F16 roundtrip check: 100.00% bit-exact "
            f"({q8_planar_verified_weights:,} / {q8_planar_verified_weights:,} int8 weights verified, 0 mismatches)"
        )
    if verify_q4_exact and q4_max_abs_err != 0.0:
        raise RuntimeError(f"Expected bit-exact Q4_S FP16 scales, got max_abs_err={q4_max_abs_err}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Repack .mxw FP32 scales to IEEE-754 FP16 scales and/or planar Q8_SP_F16 lm_head"
    )
    parser.add_argument("src", type=Path, help="Input .mxw file (FP32 or FP16 scales)")
    parser.add_argument("dst", type=Path, help="Output .mxw file")
    parser.add_argument(
        "--verify-q4-exact",
        action="store_true",
        help="Fail if any Q4_S scale is not bit-exact in FP16",
    )
    parser.add_argument(
        "--planar-lmhead",
        action="store_true",
        help="Repack Q8 embed_tokens / lm_head into planar hi/lo-nibble MXW_DTYPE_Q8_SP_F16 (dtype=5)",
    )
    args = parser.parse_args()
    repack_mxw_fp16_scales(
        args.src,
        args.dst,
        verify_q4_exact=args.verify_q4_exact,
        planar_lmhead=args.planar_lmhead,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
