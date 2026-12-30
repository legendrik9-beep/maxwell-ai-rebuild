#pragma once

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Maxwell-LLM (.mxw) Binary Format Specification v1 / v2 (Hybrid)
 * Little-endian, 256-byte-aligned tensors, mmap- and cudaMemcpy-friendly.
 * Optimized for NVIDIA Maxwell 1.0 (GM107 / sm_50): 32-bit coalesced loads,
 * FP32 scales and accumulators (no FP16 math, no dp4a).
 * ============================================================================ */

#define MXW_MAGIC               0x3157584Du /* "MXW1" little-endian */
#define MXW_FORMAT_VERSION      1u
#define MXW_FORMAT_VERSION_V2   2u
#define MXW_FORMAT_VERSION_V3   3u
#define MXW_ALIGNMENT           256u
#define MXW_Q4_BLOCK_SIZE       32u
#define MXW_Q4_WORDS_PER_BLOCK  4u          /* 32 * 4 bits = 128 bits = 4 x uint32_t */
#define MXW_SUPERBLOCK_SIZE     128u        /* 4 x 32-weight sub-blocks */
#define MXW_ARCH_QWEN3          1u
#define MXW_ARCH_LFM3           2u
#define MXW_ARCH_QWEN3_5        3u
#define MXW_MAX_LAYERS          64u

/* Header feature flags */
#define MXW_FLAG_TIE_WORD_EMBEDDINGS    (1u << 0)
#define MXW_FLAG_QK_NORM                (1u << 1)
#define MXW_FLAG_ATTENTION_BIAS         (1u << 2)
#define MXW_FLAG_SANDWICH_NORM          (1u << 3)
#define MXW_FLAG_ATTN_GATE              (1u << 4)
#define MXW_FLAG_CONV_BIAS              (1u << 5)
#define MXW_FLAG_ZERO_TAIL_ROPE         (1u << 6)
#define MXW_FLAG_ZERO_CENTERED_RMSNORM  (1u << 7)
#define MXW_FLAG_ELEMWISE_ATTN_GATE     (1u << 8)
#define MXW_FLAG_SPLIT_HALF_PARTIAL_ROPE (1u << 9)

/* Per-layer operator types (stored in MxwHeader::layer_types[i]) */
typedef enum MxwLayerType {
    MXW_LAYER_FULL_ATTENTION    = 0,
    MXW_LAYER_SLIDING_ATTENTION = 1,
    MXW_LAYER_CONV              = 2,
    MXW_LAYER_GATED_DELTANET    = 3
} MxwLayerType;

/* Tensor storage data types (stored as uint32_t) */
typedef enum MxwDtype {
    MXW_DTYPE_FP32         = 0,  /* IEEE-754 float32, row-major */
    MXW_DTYPE_Q4_S         = 1,  /* Symmetric 4-bit, block size 32, split-stream (SoA): uint32 qs[4] + FP32 scale */
    MXW_DTYPE_Q8_S         = 2,  /* Symmetric 8-bit, block size 32, split-stream (SoA): int8 qs[32] + FP32 scale */
    MXW_DTYPE_Q4_S_F16     = 3,  /* Symmetric 4-bit, block size 32, split-stream (SoA): uint32 qs[4] + IEEE-754 FP16 scale (18 B / 32) */
    MXW_DTYPE_Q8_S_F16     = 4,  /* Symmetric 8-bit, block size 32, split-stream (SoA): int8 qs[32] + IEEE-754 FP16 scale (34 B / 32) */
    MXW_DTYPE_Q8_SP_F16    = 5,  /* Planar 8-bit bit-plane split, block size 32: uint32 hi[4] + uint32 lo[4] + IEEE-754 FP16 scale (34 B / 32) */
    MXW_DTYPE_FP16         = 6,  /* IEEE-754 binary16, row-major (16.00 bpw) */
    MXW_DTYPE_IQ3_300      = 7,  /* 3.00 bpw (48 B / 128): 7-bit 4D magnitude LUT + 4 signs + K32 superblock scale */
    MXW_DTYPE_NF3_K32      = 8,  /* 3.25 bpw (52 B / 128): 8-level symmetric NF3 (lo2 + hi1) + K32 superblock scale */
    MXW_DTYPE_Q4_K32       = 9,  /* 4.25 bpw (68 B / 128): Q4_S nibble packing + K32 superblock scale */
    MXW_DTYPE_Q5_K32       = 10, /* 5.25 bpw (84 B / 128): Q4_S lo4 + hi1 bitplane + K32 superblock scale */
    MXW_DTYPE_Q5_S32_F16      = 11, /* 5.50 bpw (88 B / 128): Q4_S lo4 + hi1 bitplane + FP16 scale per 32 weights */
    MXW_DTYPE_TIERED_VOCAB    = 12, /* Tiered tied vocab: row_map + inv_map + Tier-H Q5_K32 + Tier-L NF3_K32 */
    MXW_DTYPE_CF3_300         = 13, /* 3.00 bpw (48 B / 128): LUT-free D4-parity cubic-NF3 + UF12_4x5 superblock scale */
    MXW_DTYPE_CF3_K32         = 14, /* 3.25 bpw (52 B / 128): LUT-free shift-minimal cubic-NF3 + UF12_4x5 superblock scale */
    MXW_DTYPE_TIERED_VOCAB_V4 = 15  /* 3-tier tied vocab: row_map + inv_map + Tier-H Q5_K32 + Tier-M Q4_K32 + Tier-L CF3_300 */
} MxwDtype;

/* Canonical tensor roles (stored as uint32_t) */
typedef enum MxwTensorRole {
    /* Global tensors (layer_idx = -1) */
    MXW_TENSOR_EMBED_TOKENS   = 0,
    MXW_TENSOR_LM_HEAD        = 1, /* Omitted when MXW_FLAG_TIE_WORD_EMBEDDINGS is set */
    MXW_TENSOR_FINAL_NORM     = 2,

    /* Per-layer norm tensors (layer_idx = 0 .. num_hidden_layers - 1) */
    MXW_TENSOR_INPUT_NORM     = 10,
    MXW_TENSOR_POST_ATTN_NORM = 11,
    MXW_TENSOR_Q_NORM         = 12,
    MXW_TENSOR_K_NORM         = 13,

    /* Per-layer projection tensors (layer_idx = 0 .. num_hidden_layers - 1) */
    MXW_TENSOR_Q_PROJ         = 20,
    MXW_TENSOR_K_PROJ         = 21,
    MXW_TENSOR_V_PROJ         = 22,
    MXW_TENSOR_O_PROJ         = 23,
    MXW_TENSOR_GATE_PROJ         = 24,
    MXW_TENSOR_UP_PROJ           = 25,
    MXW_TENSOR_DOWN_PROJ         = 26,

    /* v2 hybrid per-layer tensors (layer_idx = 0 .. num_hidden_layers - 1) */
    MXW_TENSOR_POST_OPERATOR_NORM = 30,
    MXW_TENSOR_POST_FFN_NORM      = 31,
    MXW_TENSOR_ATTN_GATE_PROJ     = 32,
    MXW_TENSOR_CONV_IN_PROJ       = 33,
    MXW_TENSOR_CONV_WEIGHT        = 34,
    MXW_TENSOR_CONV_OUT_PROJ      = 35,
    MXW_TENSOR_CONV_BIAS          = 36,

    /* v3 Gated DeltaNet per-layer tensors (layer_idx = 0 .. num_hidden_layers - 1) */
    MXW_TENSOR_SSM_IN_QKV         = 40,
    MXW_TENSOR_SSM_IN_Z           = 41,
    MXW_TENSOR_SSM_IN_BA          = 42,
    MXW_TENSOR_SSM_CONV1D         = 43,
    MXW_TENSOR_SSM_CONV_BIAS      = 44,
    MXW_TENSOR_SSM_A_LOG          = 45,
    MXW_TENSOR_SSM_DT_BIAS        = 46,
    MXW_TENSOR_SSM_NORM           = 47,
    MXW_TENSOR_SSM_OUT_PROJ       = 48,
    MXW_TENSOR_DOWN_PROJ_HI       = 49  /* v4.1 optional split-column high-precision down_proj prefix [H, K_hi] */
} MxwTensorRole;

/* Fixed-size 256-byte file header at offset 0 (little-endian). */
typedef struct MxwHeader {
    uint32_t magic;                   /* MXW_MAGIC */
    uint32_t version;                 /* MXW_FORMAT_VERSION */
    uint32_t arch_id;                 /* MXW_ARCH_QWEN3 */
    uint32_t flags;                   /* MXW_FLAG_* bitmask */

    uint32_t vocab_size;
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_hidden_layers;

    uint32_t num_attention_heads;
    uint32_t num_key_value_heads;
    uint32_t head_dim;
    uint32_t max_position_embeddings;

    float    rope_theta;
    float    rms_norm_eps;

    uint32_t bos_token_id;
    uint32_t eos_token_id;
    uint32_t pad_token_id;
    uint32_t im_start_token_id;
    uint32_t im_end_token_id;
    uint32_t think_start_token_id;
    uint32_t think_end_token_id;

    uint32_t default_quant_dtype;     /* MxwDtype used for linear/embedding tensors */
    uint32_t num_tensors;             /* Number of MxwTensorDesc entries */
    uint32_t header_size;             /* sizeof(MxwHeader) == 256 */

    uint64_t tensor_table_offset;     /* Byte offset of MxwTensorDesc[num_tensors] (typically 256) */
    uint64_t data_offset;             /* Byte offset of tensor payload arena (256-byte aligned) */
    uint64_t total_file_size;         /* Exact file size in bytes */

    /* v2 hybrid architecture extensions (bytes 120..255; zero-filled in v1) */
    uint32_t sliding_window;                  /* Offset 120: SWA window size (0 in v1, 256 for LFM3) */
    uint32_t conv_kernel;                     /* Offset 124: ShortConv kernel size (0 in v1, 7 for LFM3) */
    float    rope_theta_local;                /* Offset 128: SWA RoPE theta (0.0f in v1, 10000.0f for LFM3) */
    float    rope_theta_global;               /* Offset 132: Full-attn RoPE theta (0.0f -> rope_theta) */
    float    partial_rotary_factor_global;    /* Offset 136: Full-attn rotary factor (0.0f -> 1.0f, 0.5f for LFM3) */
    float    partial_rotary_factor_local;     /* Offset 140: SWA rotary factor (0.0f -> 1.0f) */
    uint32_t reserved_flags;                  /* Offset 144: Reserved (0) */
    uint8_t  layer_types[MXW_MAX_LAYERS];     /* Offset 148: MxwLayerType per layer (0 = FULL_ATTENTION) */
    /* v3 Qwen3.5 / Gated DeltaNet + Tiered Vocab extensions (bytes 212..255; zero-filled in v1/v2) */
    uint32_t linear_num_key_heads;            /* Offset 212: Gated DeltaNet num_k_heads (16 for Qwen3.5-4B) */
    uint32_t linear_num_value_heads;          /* Offset 216: Gated DeltaNet num_v_heads (32 for Qwen3.5-4B) */
    uint32_t linear_key_head_dim;             /* Offset 220: Gated DeltaNet head_k_dim (128 for Qwen3.5-4B) */
    uint32_t linear_value_head_dim;           /* Offset 224: Gated DeltaNet head_v_dim (128 for Qwen3.5-4B) */
    uint32_t linear_conv_kernel_dim;          /* Offset 228: Gated DeltaNet conv kernel size (4 for Qwen3.5-4B) */
    uint32_t vocab_tier_h_rows;               /* Offset 232: Tier-H row count for TIERED_VOCAB / TIERED_VOCAB_V4 */
    uint32_t active_vocab_size;               /* Offset 236: Valid non-padding vocab size (0 = auto/full vocab_size) */
    uint32_t vocab_tier_m_rows;               /* Offset 240: Tier-M row count for TIERED_VOCAB_V4 (0 in v3) */
    uint8_t  reserved_v3[12];                 /* Offset 244..255: Zero-filled padding to 256 bytes */
} MxwHeader;

/* Fixed-size 64-byte tensor descriptor (little-endian). */
typedef struct MxwTensorDesc {
    uint32_t role;                    /* MxwTensorRole */
    int32_t  layer_idx;               /* -1 for global tensors, 0..L-1 for layer tensors */
    uint32_t dtype;                   /* MxwDtype */
    uint32_t ndim;                    /* 1 for norms, 2 for matrices/embeddings */
    uint32_t rows;                    /* Outer dimension (out_features or vocab_size); 1 for 1D */
    uint32_t cols;                    /* Inner/contiguous dimension (in_features or hidden_size) */

    uint64_t data_offset;             /* Byte offset from file start (multiple of 256) */
    uint64_t data_bytes;              /* Total allocated bytes including padding (multiple of 256) */
    uint64_t scales_offset;           /* Offset of scales/plane-1 relative to data_offset (multiple of 256; 0 if unused) */
    uint64_t num_blocks;              /* Block count: elems/32 for Q4_S/Q8_S/Q5_S32_F16, elems/128 for *_K32/IQ3_300, tier_h for TIERED_VOCAB, 0 for FP32/FP16 */
    uint64_t reserved;                /* v3: aux_offset (256-byte-aligned relative offset of 3rd SoA plane; 0 if unused) */
} MxwTensorDesc;

#ifdef __cplusplus
static_assert(sizeof(MxwHeader) == 256, "MxwHeader must be exactly 256 bytes");
static_assert(sizeof(MxwTensorDesc) == 64, "MxwTensorDesc must be exactly 64 bytes");
static_assert(offsetof(MxwHeader, sliding_window) == 120, "sliding_window must be at offset 120");
static_assert(offsetof(MxwHeader, layer_types) == 148, "layer_types must be at offset 148");
static_assert(offsetof(MxwHeader, linear_num_key_heads) == 212, "linear_num_key_heads must be at offset 212");
static_assert(offsetof(MxwHeader, linear_num_value_heads) == 216, "linear_num_value_heads must be at offset 216");
static_assert(offsetof(MxwHeader, linear_key_head_dim) == 220, "linear_key_head_dim must be at offset 220");
static_assert(offsetof(MxwHeader, linear_value_head_dim) == 224, "linear_value_head_dim must be at offset 224");
static_assert(offsetof(MxwHeader, linear_conv_kernel_dim) == 228, "linear_conv_kernel_dim must be at offset 228");
static_assert(offsetof(MxwHeader, vocab_tier_h_rows) == 232, "vocab_tier_h_rows must be at offset 232");
static_assert(offsetof(MxwHeader, active_vocab_size) == 236, "active_vocab_size must be at offset 236");
static_assert(offsetof(MxwHeader, vocab_tier_m_rows) == 240, "vocab_tier_m_rows must be at offset 240");
#else
_Static_assert(sizeof(MxwHeader) == 256, "MxwHeader must be exactly 256 bytes");
_Static_assert(sizeof(MxwTensorDesc) == 64, "MxwTensorDesc must be exactly 64 bytes");
_Static_assert(offsetof(MxwHeader, sliding_window) == 120, "sliding_window must be at offset 120");
_Static_assert(offsetof(MxwHeader, layer_types) == 148, "layer_types must be at offset 148");
_Static_assert(offsetof(MxwHeader, linear_num_key_heads) == 212, "linear_num_key_heads must be at offset 212");
_Static_assert(offsetof(MxwHeader, vocab_tier_h_rows) == 232, "vocab_tier_h_rows must be at offset 232");
_Static_assert(offsetof(MxwHeader, active_vocab_size) == 236, "active_vocab_size must be at offset 236");
_Static_assert(offsetof(MxwHeader, vocab_tier_m_rows) == 240, "vocab_tier_m_rows must be at offset 240");
#endif

/* ============================================================================
 * Alignment & byte-size helpers
 * ============================================================================ */

static inline uint64_t mxw_align256(uint64_t n) {
    const uint64_t mask = (uint64_t)(MXW_ALIGNMENT - 1u);
    if (n > UINT64_MAX - mask) return UINT64_MAX;
    return (n + mask) & ~mask;
}

static inline uint64_t mxw_fp32_total_bytes(uint64_t num_elements) {
    return mxw_align256(num_elements * sizeof(float));
}

static inline uint64_t mxw_q4s_qs_bytes(uint64_t num_blocks) {
    return mxw_align256(num_blocks * (uint64_t)(MXW_Q4_WORDS_PER_BLOCK * sizeof(uint32_t)));
}

static inline uint64_t mxw_q4s_scales_bytes(uint64_t num_blocks) {
    return mxw_align256(num_blocks * sizeof(float));
}

static inline uint64_t mxw_q4s_total_bytes(uint64_t rows, uint64_t cols) {
    uint64_t num_blocks = rows * (cols / MXW_Q4_BLOCK_SIZE);
    return mxw_q4s_qs_bytes(num_blocks) + mxw_q4s_scales_bytes(num_blocks);
}

static inline uint64_t mxw_q8s_qs_bytes(uint64_t num_blocks) {
    return mxw_align256(num_blocks * (uint64_t)MXW_Q4_BLOCK_SIZE);
}

static inline uint64_t mxw_q8s_scales_bytes(uint64_t num_blocks) {
    return mxw_align256(num_blocks * sizeof(float));
}

static inline uint64_t mxw_q8s_total_bytes(uint64_t rows, uint64_t cols) {
    uint64_t num_blocks = rows * (cols / MXW_Q4_BLOCK_SIZE);
    return mxw_q8s_qs_bytes(num_blocks) + mxw_q8s_scales_bytes(num_blocks);
}

static inline uint64_t mxw_q4s_f16_scales_bytes(uint64_t num_blocks) {
    return mxw_align256(num_blocks * sizeof(uint16_t));
}

static inline uint64_t mxw_q4s_f16_total_bytes(uint64_t rows, uint64_t cols) {
    uint64_t num_blocks = rows * (cols / MXW_Q4_BLOCK_SIZE);
    return mxw_q4s_qs_bytes(num_blocks) + mxw_q4s_f16_scales_bytes(num_blocks);
}

static inline uint64_t mxw_q8s_f16_scales_bytes(uint64_t num_blocks) {
    return mxw_align256(num_blocks * sizeof(uint16_t));
}

static inline uint64_t mxw_q8s_f16_total_bytes(uint64_t rows, uint64_t cols) {
    uint64_t num_blocks = rows * (cols / MXW_Q4_BLOCK_SIZE);
    return mxw_q8s_qs_bytes(num_blocks) + mxw_q8s_f16_scales_bytes(num_blocks);
}

/* Planar Q8_SP_F16 helpers:
 *   - hi_nibbles: [num_blocks * 16 B] at offset 0 (16-byte aligned)
 *   - lo_nibbles: [num_blocks * 16 B] at offset num_blocks * 16 (16-byte aligned)
 *   - fp16_scales: [align256(num_blocks * 2 B)] at scales_offset = mxw_q8s_qs_bytes(num_blocks)
 * Exact total byte size == mxw_q8s_f16_total_bytes(rows, cols) (34 B / 32 weights, 0 B extra VRAM). */
static inline uint64_t mxw_q8sp_plane_bytes(uint64_t num_blocks) {
    return num_blocks * (uint64_t)(MXW_Q4_WORDS_PER_BLOCK * sizeof(uint32_t));
}

static inline uint64_t mxw_q8sp_f16_total_bytes(uint64_t rows, uint64_t cols) {
    return mxw_q8s_f16_total_bytes(rows, cols);
}

static inline int mxw_dtype_is_q4(uint32_t dtype) {
    return dtype == MXW_DTYPE_Q4_S || dtype == MXW_DTYPE_Q4_S_F16;
}

static inline int mxw_dtype_is_q8(uint32_t dtype) {
    return dtype == MXW_DTYPE_Q8_S || dtype == MXW_DTYPE_Q8_S_F16 || dtype == MXW_DTYPE_Q8_SP_F16;
}

static inline int mxw_dtype_has_f16_scales(uint32_t dtype) {
    return dtype == MXW_DTYPE_Q4_S_F16 || dtype == MXW_DTYPE_Q8_S_F16 ||
           dtype == MXW_DTYPE_Q8_SP_F16 || dtype == MXW_DTYPE_Q5_S32_F16;
}

/* Exact IEEE-754 binary16 -> binary32 conversion (for CPU reference & host tools). */
static inline float mxw_fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (uint32_t)(h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)(h & 0x03FFu);
    uint32_t bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

/* Dequantize a single weight index i in [0, 31] from a packed Q4_S block.
 * Packing: nibble i is stored at bits [4*(i%8) .. 4*(i%8)+3] of qs[i/8].
 * Value mapping: symmetric unsigned nibble q in [0..15] -> (float(q) - 8.0f) * scale. */
static inline float mxw_q4s_dequant_elem(const uint32_t qs[MXW_Q4_WORDS_PER_BLOCK],
                                         float scale,
                                         uint32_t i) {
    uint32_t q = (qs[i >> 3] >> ((i & 7u) << 2)) & 0xFu;
    return ((float)((int32_t)q - 8)) * scale;
}

/* Reconstruct exact signed int8 weight q in [-128, 127] at index i in [0, 31] from planar Q8_SP_F16 blocks.
 * Encoding: u = (uint8_t)(q + 128), hi = u >> 4, lo = u & 0xF (each Q4_S-packed); q = ((hi << 4) | lo) - 128. */
static inline int32_t mxw_q8sp_reconstruct_q(const uint32_t hi_qs[MXW_Q4_WORDS_PER_BLOCK],
                                             const uint32_t lo_qs[MXW_Q4_WORDS_PER_BLOCK],
                                             uint32_t i) {
    uint32_t shift = (i & 7u) << 2;
    uint32_t hi = (hi_qs[i >> 3] >> shift) & 0xFu;
    uint32_t lo = (lo_qs[i >> 3] >> shift) & 0xFu;
    return (int32_t)((hi << 4) | lo) - 128;
}

/* ============================================================================
 * v3 SoA dtype byte-size, layout, and decode helpers
 * ============================================================================ */

static const float kMxwNf3Lut[8] = {
    -1.0f, -0.6244f, -0.3588f, -0.1158f,
    +0.1158f, +0.3588f, +0.6244f, +1.0f
};

/* Decode sub-block b in [0..3] scale from a packed 32-bit K32 superblock scale word.
 * Low 16 bits: positive IEEE-754 FP16 d_super.
 * High 16 bits: 4 x 4-bit multipliers m_b in [0..15] at bits [16+4*b .. 19+4*b]. */
static inline float mxw_k32_subblock_scale(uint32_t kscale, uint32_t b) {
    if (b >= 4u) return 0.0f;
    uint16_t d_bits = (uint16_t)(kscale & 0xFFFFu);
    if ((d_bits & 0x7FFFu) == 0u) return 0.0f;        /* +0.0 / -0.0 */
    if ((d_bits & 0x8000u) != 0u) return 0.0f;        /* negative scale rejected */
    if ((d_bits & 0x7C00u) == 0x7C00u) return 0.0f;   /* Inf / NaN rejected */
    float d_super = mxw_fp16_to_fp32(d_bits);
    uint32_t m_b = (kscale >> (16u + (b << 2))) & 0xFu;
    return d_super * ((float)(m_b + 1u) * (1.0f / 16.0f));
}

static inline uint64_t mxw_fp16_total_bytes(uint64_t num_elements) {
    return mxw_align256(num_elements * sizeof(uint16_t));
}

static inline uint64_t mxw_k32_scales_bytes(uint64_t num_sb) {
    return mxw_align256(num_sb * sizeof(uint32_t));
}

/* IQ3_300 (3.00 bpw = 48 B / 128 weights):
 *   Plane 0 (offset 0):      align256(num_sb * 32)  -> uint8_t idx_sign0[num_sb][32]
 *   Plane 1 (scales_offset): align256(num_sb * 4)   -> uint32_t kscale[num_sb]
 *   Plane 2 (aux_offset):    512 + align256(num_sb * 12) -> int8_t lut[128][4] + uint32_t signs123[num_sb][3] */
static inline uint64_t mxw_iq3_300_p0_bytes(uint64_t num_sb) { return mxw_align256(num_sb * 32u); }
static inline uint64_t mxw_iq3_300_p2_bytes(uint64_t num_sb) { return 512u + mxw_align256(num_sb * 12u); }
static inline uint64_t mxw_iq3_300_total_bytes(uint64_t rows, uint64_t cols) {
    uint64_t num_sb = rows * (cols / MXW_SUPERBLOCK_SIZE);
    return mxw_iq3_300_p0_bytes(num_sb) + mxw_k32_scales_bytes(num_sb) + mxw_iq3_300_p2_bytes(num_sb);
}

/* NF3_K32 (3.25 bpw = 52 B / 128 weights):
 *   Plane 0 (offset 0):      align256(num_sb * 32) -> uint32_t lo2[num_sb * 8] (2 words per 32-block)
 *   Plane 1 (scales_offset): align256(num_sb * 4)  -> uint32_t kscale[num_sb]
 *   Plane 2 (aux_offset):    align256(num_sb * 16) -> uint32_t hi1[num_sb * 4] (1 word per 32-block) */
static inline uint64_t mxw_nf3_k32_p0_bytes(uint64_t num_sb) { return mxw_align256(num_sb * 32u); }
static inline uint64_t mxw_nf3_k32_p2_bytes(uint64_t num_sb) { return mxw_align256(num_sb * 16u); }
static inline uint64_t mxw_nf3_k32_total_bytes(uint64_t rows, uint64_t cols) {
    uint64_t num_sb = rows * (cols / MXW_SUPERBLOCK_SIZE);
    return mxw_nf3_k32_p0_bytes(num_sb) + mxw_k32_scales_bytes(num_sb) + mxw_nf3_k32_p2_bytes(num_sb);
}

/* Q4_K32 (4.25 bpw = 68 B / 128 weights):
 *   Plane 0 (offset 0):      align256(num_sb * 64) -> uint32_t qs[num_sb * 16] (Q4_S packing)
 *   Plane 1 (scales_offset): align256(num_sb * 4)  -> uint32_t kscale[num_sb] */
static inline uint64_t mxw_q4_k32_p0_bytes(uint64_t num_sb) { return mxw_align256(num_sb * 64u); }
static inline uint64_t mxw_q4_k32_total_bytes(uint64_t rows, uint64_t cols) {
    uint64_t num_sb = rows * (cols / MXW_SUPERBLOCK_SIZE);
    return mxw_q4_k32_p0_bytes(num_sb) + mxw_k32_scales_bytes(num_sb);
}

/* Q5_K32 (5.25 bpw = 84 B / 128 weights):
 *   Plane 0 (offset 0):      align256(num_sb * 64) -> uint32_t lo4[num_sb * 16]
 *   Plane 1 (scales_offset): align256(num_sb * 4)  -> uint32_t kscale[num_sb]
 *   Plane 2 (aux_offset):    align256(num_sb * 16) -> uint32_t hi1[num_sb * 4] */
static inline uint64_t mxw_q5_k32_p0_bytes(uint64_t num_sb) { return mxw_align256(num_sb * 64u); }
static inline uint64_t mxw_q5_k32_p2_bytes(uint64_t num_sb) { return mxw_align256(num_sb * 16u); }
static inline uint64_t mxw_q5_k32_total_bytes(uint64_t rows, uint64_t cols) {
    uint64_t num_sb = rows * (cols / MXW_SUPERBLOCK_SIZE);
    return mxw_q5_k32_p0_bytes(num_sb) + mxw_k32_scales_bytes(num_sb) + mxw_q5_k32_p2_bytes(num_sb);
}

/* Q5_S32_F16 (5.50 bpw = 88 B / 128 weights):
 *   Plane 0 (offset 0):      align256(num_blocks32 * 16) -> uint32_t lo4[num_blocks32 * 4]
 *   Plane 1 (scales_offset): align256(num_blocks32 * 2)  -> uint16_t scales_f16[num_blocks32]
 *   Plane 2 (aux_offset):    align256(num_blocks32 * 4)  -> uint32_t hi1[num_blocks32] */
static inline uint64_t mxw_q5_s32_f16_p0_bytes(uint64_t num_blocks32) { return mxw_align256(num_blocks32 * 16u); }
static inline uint64_t mxw_q5_s32_f16_p1_bytes(uint64_t num_blocks32) { return mxw_align256(num_blocks32 * 2u); }
static inline uint64_t mxw_q5_s32_f16_p2_bytes(uint64_t num_blocks32) { return mxw_align256(num_blocks32 * 4u); }
static inline uint64_t mxw_q5_s32_f16_total_bytes(uint64_t rows, uint64_t cols) {
    uint64_t nb = rows * (cols / MXW_Q4_BLOCK_SIZE);
    return mxw_q5_s32_f16_p0_bytes(nb) + mxw_q5_s32_f16_p1_bytes(nb) + mxw_q5_s32_f16_p2_bytes(nb);
}

/* Deterministic 8-plane byte offsets (relative to desc.data_offset) for MXW_DTYPE_TIERED_VOCAB. */
typedef struct MxwTieredVocabLayout {
    uint64_t row_map_off;
    uint64_t inv_map_off;
    uint64_t tier_h_lo4_off;
    uint64_t tier_h_kscale_off;
    uint64_t tier_h_hi1_off;
    uint64_t tier_l_lo2_off;
    uint64_t tier_l_kscale_off;
    uint64_t tier_l_hi1_off;
    uint64_t total_bytes;
} MxwTieredVocabLayout;

static inline MxwTieredVocabLayout mxw_tiered_vocab_layout(uint64_t rows, uint64_t cols, uint64_t tier_h_rows) {
    MxwTieredVocabLayout L;
    uint64_t tier_l_rows = rows - tier_h_rows;
    uint64_t sb_per_row  = cols / MXW_SUPERBLOCK_SIZE;
    uint64_t sb_h = tier_h_rows * sb_per_row;
    uint64_t sb_l = tier_l_rows * sb_per_row;
    uint64_t off  = 0u;
    L.row_map_off       = off; off += mxw_align256(rows * sizeof(uint32_t));
    L.inv_map_off       = off; off += mxw_align256(rows * sizeof(uint32_t));
    L.tier_h_lo4_off    = off; off += mxw_q5_k32_p0_bytes(sb_h);
    L.tier_h_kscale_off = off; off += mxw_k32_scales_bytes(sb_h);
    L.tier_h_hi1_off    = off; off += mxw_q5_k32_p2_bytes(sb_h);
    L.tier_l_lo2_off    = off; off += mxw_nf3_k32_p0_bytes(sb_l);
    L.tier_l_kscale_off = off; off += mxw_k32_scales_bytes(sb_l);
    L.tier_l_hi1_off    = off; off += mxw_nf3_k32_p2_bytes(sb_l);
    L.total_bytes       = off;
    return L;
}

/* ============================================================================
 * v4.1 UF12_4x5 Superblock Scale, CF3_300, CF3_K32, and TIERED_VOCAB_V4 helpers
 * ============================================================================ */

#define MXW_CF3_ALPHA    47.3f
#define MXW_CF3_NORM     208.425f
#define MXW_CF3_INV_NORM (1.0f / 208.425f)

/* Cubic NormalFloat-3 shaping (unnormalized): f(u) = u * (u*u + 47.3f), u = q - 3.5f. */
static inline float mxw_cf3_shape_u(float u) {
    return u * (u * u + MXW_CF3_ALPHA);
}

/* Decode sub-block b in [0..3] scale from a packed 32-bit UF12_4x5 superblock scale word.
 * Bits [11:0]:  uf12 (upper 12 bits of positive IEEE-754 FP16: fp16_bits = uf12 << 3).
 * Bits [31:12]: 4 x 5-bit unsigned multipliers m_b in [0..31]; m_b == 0 -> 0.0f. */
static inline float mxw_uf12_4x5_subblock_scale(uint32_t uf_kscale, uint32_t b) {
    if (b >= 4u) return 0.0f;
    uint16_t uf12 = (uint16_t)(uf_kscale & 0x0FFFu);
    if (uf12 == 0u) return 0.0f;
    uint16_t fp16_bits = (uint16_t)(uf12 << 3);
    if ((fp16_bits & 0x7C00u) == 0x7C00u) return 0.0f; /* Inf / NaN rejected */
    uint32_t m_b = (uf_kscale >> (12u + 5u * b)) & 0x1Fu;
    if (m_b == 0u) return 0.0f;
    float d_super = mxw_fp16_to_fp32(fp16_bits);
    return d_super * ((float)m_b * (1.0f / 31.0f));
}

/* CF3_300 (3.00 bpw = 48 B / 128 weights, D4 parity lattice, 0 B LUT):
 *   Plane 0 (offset 0):      align256(num_sb * 32) -> uint2 lo[num_sb * 4] (W0, W1 per 32-subblock)
 *   Plane 1 (scales_offset): align256(num_sb * 4)  -> uint32_t uf_kscale[num_sb] (UF12_4x5)
 *   Plane 2 (aux_offset):    align256(num_sb * 12) -> uint32_t p2[num_sb * 3] (4 x 24-bit W2_24) */
static inline uint64_t mxw_cf3_300_p0_bytes(uint64_t num_sb) { return mxw_align256(num_sb * 32u); }
static inline uint64_t mxw_cf3_300_p2_bytes(uint64_t num_sb) { return mxw_align256(num_sb * 12u); }
static inline uint64_t mxw_cf3_300_total_bytes(uint64_t rows, uint64_t cols) {
    uint64_t num_sb = rows * (cols / MXW_SUPERBLOCK_SIZE);
    return mxw_cf3_300_p0_bytes(num_sb) + mxw_k32_scales_bytes(num_sb) + mxw_cf3_300_p2_bytes(num_sb);
}

/* CF3_K32 (3.25 bpw = 52 B / 128 weights, LUT-free shift-minimal):
 *   Plane 0 (offset 0):      align256(num_sb * 32) -> uint2 lo[num_sb * 4] (W0, W1 per 32-subblock)
 *   Plane 1 (scales_offset): align256(num_sb * 4)  -> uint32_t uf_kscale[num_sb] (UF12_4x5)
 *   Plane 2 (aux_offset):    align256(num_sb * 16) -> uint32_t W2[num_sb * 4] */
static inline uint64_t mxw_cf3_k32_p0_bytes(uint64_t num_sb) { return mxw_align256(num_sb * 32u); }
static inline uint64_t mxw_cf3_k32_p2_bytes(uint64_t num_sb) { return mxw_align256(num_sb * 16u); }
static inline uint64_t mxw_cf3_k32_total_bytes(uint64_t rows, uint64_t cols) {
    uint64_t num_sb = rows * (cols / MXW_SUPERBLOCK_SIZE);
    return mxw_cf3_k32_p0_bytes(num_sb) + mxw_k32_scales_bytes(num_sb) + mxw_cf3_k32_p2_bytes(num_sb);
}

/* Pack 32 3-bit codes q[0..31] (in 0..7) into CF3_K32 (W0, W1, W2). */
static inline void mxw_cf3_k32_pack32(const uint8_t q[32], uint32_t* out_w0, uint32_t* out_w1, uint32_t* out_w2) {
    uint32_t w0 = (uint32_t)(q[30] & 3u);
    uint32_t w1 = (uint32_t)(q[31] & 3u);
    uint32_t w2 = (uint32_t)(((q[30] >> 2) & 1u) | (((q[31] >> 2) & 1u) << 1));
    for (uint32_t i = 0; i < 10u; ++i) {
        uint32_t sh = 2u + 3u * i;
        w0 |= (uint32_t)(q[i] & 7u) << sh;
        w1 |= (uint32_t)(q[10u + i] & 7u) << sh;
        w2 |= (uint32_t)(q[20u + i] & 7u) << sh;
    }
    *out_w0 = w0;
    *out_w1 = w1;
    *out_w2 = w2;
}

/* Unpack 32 3-bit codes q[0..31] from CF3_K32 (W0, W1, W2). */
static inline void mxw_cf3_k32_unpack32(uint32_t w0, uint32_t w1, uint32_t w2, uint8_t q[32]) {
    for (uint32_t i = 0; i < 10u; ++i) {
        uint32_t sh = 2u + 3u * i;
        q[i]       = (uint8_t)((w0 >> sh) & 7u);
        q[10u + i] = (uint8_t)((w1 >> sh) & 7u);
        q[20u + i] = (uint8_t)((w2 >> sh) & 7u);
    }
    q[30] = (uint8_t)((w0 & 3u) | ((w2 & 1u) << 2));
    q[31] = (uint8_t)((w1 & 3u) | ((w2 & 2u) << 1));
}

/* Pack 32 3-bit codes q[0..31] (satisfying even D4 parity per 4-group) into CF3_300 (W0, W1, W2_24). */
static inline void mxw_cf3_300_pack32(const uint8_t q[32], uint32_t* out_w0, uint32_t* out_w1, uint32_t* out_w2_24) {
    uint32_t w0 = 0u, w1 = 0u, w2 = 0u;
    for (uint32_t g = 0; g < 8u; ++g) {
        uint32_t sh = 2u + 3u * g;
        w0 |= (uint32_t)(q[4u * g + 0u] & 7u) << sh;
        w1 |= (uint32_t)(q[4u * g + 1u] & 7u) << sh;
        w2 |= (uint32_t)(q[4u * g + 2u] & 7u) << (3u * g);
    }
    w0 |= (uint32_t)((q[ 3] >> 1) & 3u);
    w0 |= (uint32_t)((q[ 7] >> 1) & 3u) << 26;
    w0 |= (uint32_t)((q[11] >> 1) & 3u) << 28;
    w0 |= (uint32_t)((q[15] >> 1) & 3u) << 30;
    w1 |= (uint32_t)((q[19] >> 1) & 3u);
    w1 |= (uint32_t)((q[23] >> 1) & 3u) << 26;
    w1 |= (uint32_t)((q[27] >> 1) & 3u) << 28;
    w1 |= (uint32_t)((q[31] >> 1) & 3u) << 30;
    *out_w0 = w0;
    *out_w1 = w1;
    *out_w2_24 = w2 & 0x00FFFFFFu;
}

/* Pack/unpack four 24-bit W2_24 words for a 128-weight CF3_300 superblock into p2[3]. */
static inline void mxw_cf3_300_pack_p2(const uint32_t w2_24[4], uint32_t p2[3]) {
    p2[0] = (w2_24[0] & 0x00FFFFFFu) | ((w2_24[3] & 0x000000FFu) << 24);
    p2[1] = (w2_24[1] & 0x00FFFFFFu) | (((w2_24[3] >> 8) & 0x000000FFu) << 24);
    p2[2] = (w2_24[2] & 0x00FFFFFFu) | (((w2_24[3] >> 16) & 0x000000FFu) << 24);
}

static inline uint32_t mxw_cf3_300_unpack_w2_24(const uint32_t p2[3], uint32_t sub) {
    if (sub < 3u) return p2[sub] & 0x00FFFFFFu;
    return (p2[0] >> 24) | ((p2[1] >> 16) & 0x0000FF00u) | ((p2[2] >> 8) & 0x00FF0000u);
}

/* Unpack 32 3-bit codes q[0..31] from CF3_300 (W0, W1, W2_24). */
static inline void mxw_cf3_300_unpack32(uint32_t w0, uint32_t w1, uint32_t w2_24, uint8_t q[32]) {
    uint32_t c = (w2_24 & 0x00FFFFFFu) << 2;
    uint32_t p = w0 ^ w1 ^ c;
    uint32_t d_hi[8] = {
        (w0 >>  0) & 3u, (w0 >> 26) & 3u, (w0 >> 28) & 3u, (w0 >> 30) & 3u,
        (w1 >>  0) & 3u, (w1 >> 26) & 3u, (w1 >> 28) & 3u, (w1 >> 30) & 3u
    };
    for (uint32_t g = 0; g < 8u; ++g) {
        uint32_t sh = 2u + 3u * g;
        q[4u * g + 0u] = (uint8_t)((w0 >> sh) & 7u);
        q[4u * g + 1u] = (uint8_t)((w1 >> sh) & 7u);
        q[4u * g + 2u] = (uint8_t)((c  >> sh) & 7u);
        q[4u * g + 3u] = (uint8_t)((d_hi[g] << 1) | ((p >> sh) & 1u));
    }
}

/* Deterministic 10-plane byte offsets (relative to desc.data_offset) for MXW_DTYPE_TIERED_VOCAB_V4.
 * row_map[r]: bits [31:30] = tier (0 = Tier-H Q5_K32, 1 = Tier-M Q4_K32, 2 = Tier-L CF3_300),
 *             bits [29:0]  = physical row index within that tier.
 * inv_map[p]: [0..tier_h-1] Tier-H, [tier_h..tier_h+tier_m-1] Tier-M, [tier_h+tier_m..rows-1] Tier-L. */
typedef struct MxwTieredVocabV4Layout {
    uint64_t row_map_off;
    uint64_t inv_map_off;
    uint64_t tier_h_lo4_off;
    uint64_t tier_h_kscale_off;
    uint64_t tier_h_hi1_off;
    uint64_t tier_m_qs_off;
    uint64_t tier_m_kscale_off;
    uint64_t tier_l_lo_off;
    uint64_t tier_l_uf_kscale_off;
    uint64_t tier_l_p2_off;
    uint64_t total_bytes;
} MxwTieredVocabV4Layout;

static inline MxwTieredVocabV4Layout mxw_tiered_vocab_v4_layout(uint64_t rows, uint64_t cols,
                                                                uint64_t tier_h_rows, uint64_t tier_m_rows) {
    MxwTieredVocabV4Layout L;
    uint64_t tier_l_rows = rows - tier_h_rows - tier_m_rows;
    uint64_t sb_per_row  = cols / MXW_SUPERBLOCK_SIZE;
    uint64_t sb_h = tier_h_rows * sb_per_row;
    uint64_t sb_m = tier_m_rows * sb_per_row;
    uint64_t sb_l = tier_l_rows * sb_per_row;
    uint64_t off  = 0u;
    L.row_map_off          = off; off += mxw_align256(rows * sizeof(uint32_t));
    L.inv_map_off          = off; off += mxw_align256(rows * sizeof(uint32_t));
    L.tier_h_lo4_off       = off; off += mxw_q5_k32_p0_bytes(sb_h);
    L.tier_h_kscale_off    = off; off += mxw_k32_scales_bytes(sb_h);
    L.tier_h_hi1_off       = off; off += mxw_q5_k32_p2_bytes(sb_h);
    L.tier_m_qs_off        = off; off += mxw_q4_k32_p0_bytes(sb_m);
    L.tier_m_kscale_off    = off; off += mxw_k32_scales_bytes(sb_m);
    L.tier_l_lo_off        = off; off += mxw_cf3_300_p0_bytes(sb_l);
    L.tier_l_uf_kscale_off = off; off += mxw_k32_scales_bytes(sb_l);
    L.tier_l_p2_off        = off; off += mxw_cf3_300_p2_bytes(sb_l);
    L.total_bytes          = off;
    return L;
}

#ifdef __cplusplus
} /* extern "C" */
#endif
