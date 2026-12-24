#!/usr/bin/env python3
"""Fast lossless .mxw -> .mxw converter: packs FP32 block scales into IEEE-754 FP16.

Converts:
  - MXW_DTYPE_Q4_S (1) -> MXW_DTYPE_Q4_S_F16 (3)  [18 B / 32 weights, 256B-aligned sub-streams]
  - MXW_DTYPE_Q8_S (2) -> MXW_DTYPE_Q8_S_F16 (4)  [34 B / 32 weights, 256B-aligned sub-streams]
  - MXW_DTYPE_FP32 (0) -> unchanged

All quantized weight payload bytes (qs) are copied verbatim. For Q4_S tensors
imported from GGUF Q4_0, scales were originally FP16 so the conversion is bit-exact
(max_abs_err == 0.0).
"""

from __future__ import annotations

import argparse
import os
import struct
from pathlib import Path
from typing import List

import numpy as np

MXW_MAGIC = 0x3157584D
MXW_ALIGNMENT = 256
MXW_DTYPE_FP32 = 0
MXW_DTYPE_Q4_S = 1
MXW_DTYPE_Q8_S = 2
MXW_DTYPE_Q4_S_F16 = 3
MXW_DTYPE_Q8_S_F16 = 4

HEADER_STRUCT = struct.Struct("<12I2f10I3Q136s")
DESC_STRUCT = struct.Struct("<Ii4I5Q")
assert HEADER_STRUCT.size == 256
assert DESC_STRUCT.size == 64


def align256(n: int) -> int:
    return (n + MXW_ALIGNMENT - 1) & ~(MXW_ALIGNMENT - 1)


def repack_mxw_fp16_scales(src_path: Path, dst_path: Path, verify_q4_exact: bool = False) -> None:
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
                    else:
                        new_dtype = MXW_DTYPE_Q8_S_F16
                        q8_count += 1
                        q8_max_abs_err = max(q8_max_abs_err, max_abs)
                        q8_max_rel_err = max(q8_max_rel_err, max_rel)
                        q8_non_exact_blocks += non_exact

                    sc_f16_bytes = sc_f16.astype("<f2").tobytes()
                    sc_pad = align256(len(sc_f16_bytes)) - len(sc_f16_bytes)

                    fout.write(qs_buf)
                    fout.write(sc_f16_bytes)
                    if sc_pad:
                        fout.write(b"\x00" * sc_pad)

                    new_scales_offset = scales_offset
                    new_data_bytes = scales_offset + len(sc_f16_bytes) + sc_pad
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
        f"  Tensors: Q4_S->Q4_S_F16={q4_count}, Q8_S->Q8_S_F16={q8_count}, unchanged={other_count}"
    )
    print(
        f"  Size:    {src_size:,} B ({src_size / 1048576:.2f} MiB) -> "
        f"{new_total_size:,} B ({new_total_size / 1048576:.2f} MiB) | "
        f"saved {saved_bytes:,} B ({saved_bytes / 1048576:.2f} MiB)"
    )
    print(
        f"  Q4_S scale check: max_abs_err={q4_max_abs_err:.6e}, max_rel_err={q4_max_rel_err:.6e}, "
        f"non_exact_blocks={q4_non_exact_blocks}"
    )
    print(
        f"  Q8_S scale check: max_abs_err={q8_max_abs_err:.6e}, max_rel_err={q8_max_rel_err:.6e}, "
        f"non_exact_blocks={q8_non_exact_blocks}"
    )
    if verify_q4_exact and q4_max_abs_err != 0.0:
        raise RuntimeError(f"Expected bit-exact Q4_S FP16 scales, got max_abs_err={q4_max_abs_err}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Repack .mxw FP32 scales to IEEE-754 FP16 scales")
    parser.add_argument("src", type=Path, help="Input .mxw file (FP32 scales)")
    parser.add_argument("dst", type=Path, help="Output .mxw file (FP16 scales)")
    parser.add_argument(
        "--verify-q4-exact",
        action="store_true",
        help="Fail if any Q4_S scale is not bit-exact in FP16",
    )
    args = parser.parse_args()
    repack_mxw_fp16_scales(args.src, args.dst, verify_q4_exact=args.verify_q4_exact)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
