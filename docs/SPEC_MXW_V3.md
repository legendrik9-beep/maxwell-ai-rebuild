# Maxwell-LLM `.mxw` Binary Format Specification v3 (Qwen3.5-4B / Gated DeltaNet + Mixed-Precision SoA)

`.mxw v3` extends `.mxw v1/v2` in a strictly backwards-compatible way (`sizeof(MxwHeader) == 256`, `sizeof(MxwTensorDesc) == 64`, 256-byte aligned payloads).

## 1. Header Extensions (`MxwHeader`, bytes `212..255`)
- `version = 3` (`MXW_FORMAT_VERSION_V3`)
- `arch_id = 3` (`MXW_ARCH_QWEN3_5`)
- New feature flags:
  - `MXW_FLAG_ZERO_CENTERED_RMSNORM (1 << 7)`: `RMSNorm` uses `(1.0 + weight)` scaling (`Qwen3_5RMSNorm`). Note: `Qwen3_5RMSNormGated` (`MXW_TENSOR_SSM_NORM`) does **not** add `+ 1.0`.
  - `MXW_FLAG_ELEMWISE_ATTN_GATE (1 << 8)`: `MXW_TENSOR_ATTN_GATE_PROJ` has shape `[nH * D, H]` (`[4096, 2560]`), applied elementwise as `attn_out *= sigmoid(gate)` before `o_proj`.
  - `MXW_FLAG_SPLIT_HALF_PARTIAL_ROPE (1 << 9)`: Partial RoPE on leading `rot_dim = 2 * rotary_pairs` dimensions with pairs `(j, j + rotary_pairs)` for `j = 0..rotary_pairs-1`; dimensions `[rot_dim .. D-1]` pass through unmodified.
- New layer type: `MXW_LAYER_GATED_DELTANET = 3`.
- New header fields (repurposing v2 padding `212..255`):
  - Offset `212`: `uint32_t linear_num_key_heads` (`16`)
  - Offset `216`: `uint32_t linear_num_value_heads` (`32`)
  - Offset `220`: `uint32_t linear_key_head_dim` (`128`)
  - Offset `224`: `uint32_t linear_value_head_dim` (`128`)
  - Offset `228`: `uint32_t linear_conv_kernel_dim` (`4`)
  - Offset `232`: `uint32_t vocab_tier_h_rows` (`32768`)
  - Offset `236..255`: `uint8_t reserved_v3[20]` (`0`)

## 2. Gated DeltaNet Tensor Roles
| Role ID | Name | Shape (Qwen3.5-4B) | Dtype (Recipe) |
|---:|---|---|---|
| 40 | `MXW_TENSOR_SSM_IN_QKV` | `[8192, 2560]` | `Q4_K32` |
| 41 | `MXW_TENSOR_SSM_IN_Z` | `[4096, 2560]` | `IQ3_300` |
| 42 | `MXW_TENSOR_SSM_IN_BA` | `[64, 2560]` (`[b(32); a(32)]`) | `FP16` |
| 43 | `MXW_TENSOR_SSM_CONV1D` | `[8192, 4]` | `FP32` |
| 44 | `MXW_TENSOR_SSM_CONV_BIAS` | `[1, 8192]` (optional) | `FP32` |
| 45 | `MXW_TENSOR_SSM_A_LOG` | `[1, 32]` | `FP32` |
| 46 | `MXW_TENSOR_SSM_DT_BIAS` | `[1, 32]` | `FP32` |
| 47 | `MXW_TENSOR_SSM_NORM` | `[1, 128]` | `FP32` |
| 48 | `MXW_TENSOR_SSM_OUT_PROJ` | `[2560, 4096]` | `Q4_K32` |

## 3. `_K32` Superblock Scale Word (`0.25 bpw`)
For 128-weight superblocks (four 32-weight sub-blocks `b = 0..3`):
- `uint32_t kscale`:
  - Bits `0..15`: positive IEEE-754 `binary16` superblock scale `d_super` (`0` -> all sub-block scales are `0.0f`).
  - Bits `16+4*b .. 19+4*b`: 4-bit unsigned multiplier `m_b ∈ [0..15]`.
  - Effective sub-block scale: `s_b = fp16_to_fp32(d_super) * ((m_b + 1) / 16.0f)`.

## 4. v3 SoA Dtypes (`cols % 128 == 0`, all sub-planes 256-byte aligned)
`MxwTensorDesc::reserved` stores `aux_offset` (256-byte-aligned relative offset of Plane 2, or `0` if unused).

- **`MXW_DTYPE_FP16 = 6` (`16.00 bpw`)**: Row-major IEEE-754 `uint16_t[rows * cols]`, `scales_offset = 0`, `aux_offset = 0`, `num_blocks = 0`.
- **`MXW_DTYPE_IQ3_300 = 7` (`3.00 bpw`, `48 B / 128`)**: `num_blocks = num_sb`.
  - Plane 0 (`0`): `uint8_t idx_sign0[num_sb][32]` — bits `0..6` = 7-bit LUT index, bit `7` = sign for weight 0 (`0 -> +, 1 -> -`).
  - Plane 1 (`scales_offset`): `uint32_t kscale[num_sb]`.
  - Plane 2 (`aux_offset`): `512 B` header `int8_t lut[128][4]` (non-negative magnitudes `0..127`, scaled by `1/127.0f`), followed by `uint32_t signs123[num_sb][3]` (`word k` holds 32 sign bits for weight `k+1` of each 4-group).
- **`MXW_DTYPE_NF3_K32 = 8` (`3.25 bpw`, `52 B / 128`)**: `num_blocks = num_sb`.
  - Symmetric 8-level LUT: `{-1.0, -0.6244, -0.3588, -0.1158, +0.1158, +0.3588, +0.6244, +1.0}`.
  - Plane 0 (`0`): `lo2` (`uint32_t[2]` per 32-block, bits `[2*(i%16)..2*(i%16)+1]`).
  - Plane 1 (`scales_offset`): `uint32_t kscale[num_sb]`.
  - Plane 2 (`aux_offset`): `hi1` (`uint32_t` per 32-block). `code = lo2 | (hi1 << 2) ∈ [0..7]`.
- **`MXW_DTYPE_Q4_K32 = 9` (`4.25 bpw`, `68 B / 128`)**: `num_blocks = num_sb`.
  - Plane 0 (`0`): `Q4_S` nibble packing (`uint32_t[4]` per 32-block), `(q - 8) * s_b`.
  - Plane 1 (`scales_offset`): `uint32_t kscale[num_sb]`. `aux_offset = 0`.
- **`MXW_DTYPE_Q5_K32 = 10` (`5.25 bpw`, `84 B / 128`)**: `num_blocks = num_sb`.
  - Plane 0 (`0`): `lo4` (`Q4_S` packing).
  - Plane 1 (`scales_offset`): `uint32_t kscale[num_sb]`.
  - Plane 2 (`aux_offset`): `hi1` (`uint32_t` per 32-block). `((lo4 | (hi1 << 4)) - 16) * s_b`.
- **`MXW_DTYPE_Q5_S32_F16 = 11` (`5.50 bpw`, `88 B / 128`)**: `num_blocks = elems / 32`.
  - Plane 0 (`0`): `lo4` (`Q4_S` packing).
  - Plane 1 (`scales_offset`): `uint16_t scales_f16[num_blocks]`.
  - Plane 2 (`aux_offset`): `hi1` (`uint32_t` per 32-block).
- **`MXW_DTYPE_TIERED_VOCAB = 12`**: `num_blocks = vocab_tier_h_rows`, `scales_offset = tier_h_lo4_off`, `aux_offset = tier_l_lo2_off`.
  - 8 contiguous 256-byte-aligned sub-planes: `row_map[V]`, `inv_map[V]`, `tier_h_lo4`, `tier_h_kscale`, `tier_h_hi1` (`Q5_K32`), `tier_l_lo2`, `tier_l_kscale`, `tier_l_hi1` (`NF3_K32`).
  - `row_map[v]`: bit 31 = `0` (Tier-H) or `1` (Tier-L), bits `0..30` = physical row index within that tier.
