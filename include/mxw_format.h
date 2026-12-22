#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Maxwell-LLM (.mxw) Binary Format Specification v1
 * Little-endian, 256-byte-aligned tensors, mmap- and cudaMemcpy-friendly.
 * Optimized for NVIDIA Maxwell 1.0 (GM107 / sm_50): 32-bit coalesced loads,
 * FP32 scales and accumulators (no FP16 math, no dp4a).
 * ============================================================================ */

#define MXW_MAGIC               0x3157584Du /* "MXW1" little-endian */
#define MXW_FORMAT_VERSION      1u
#define MXW_ALIGNMENT           256u
#define MXW_Q4_BLOCK_SIZE       32u
#define MXW_Q4_WORDS_PER_BLOCK  4u          /* 32 * 4 bits = 128 bits = 4 x uint32_t */
#define MXW_ARCH_QWEN3          1u

/* Header feature flags */
#define MXW_FLAG_TIE_WORD_EMBEDDINGS (1u << 0)
#define MXW_FLAG_QK_NORM             (1u << 1)
#define MXW_FLAG_ATTENTION_BIAS      (1u << 2)

/* Tensor storage data types (stored as uint32_t) */
typedef enum MxwDtype {
    MXW_DTYPE_FP32 = 0, /* IEEE-754 float32, row-major */
    MXW_DTYPE_Q4_S = 1, /* Symmetric 4-bit, block size 32, split-stream (SoA): uint32 qs[4] + FP32 scale */
    MXW_DTYPE_Q8_S = 2  /* Reserved: symmetric 8-bit, block size 32, split-stream (SoA): int8 qs[32] + FP32 scale */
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
    MXW_TENSOR_GATE_PROJ      = 24,
    MXW_TENSOR_UP_PROJ        = 25,
    MXW_TENSOR_DOWN_PROJ      = 26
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

    uint8_t  reserved[136];           /* Zero-filled for future extensions */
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
    uint64_t scales_offset;           /* Offset of FP32 scales relative to data_offset (multiple of 256; 0 for FP32) */
    uint64_t num_blocks;              /* rows * (cols / 32) for Q4_S/Q8_S; 0 for FP32 */
    uint64_t reserved;                /* Zero-filled */
} MxwTensorDesc;

#ifdef __cplusplus
static_assert(sizeof(MxwHeader) == 256, "MxwHeader must be exactly 256 bytes");
static_assert(sizeof(MxwTensorDesc) == 64, "MxwTensorDesc must be exactly 64 bytes");
#else
_Static_assert(sizeof(MxwHeader) == 256, "MxwHeader must be exactly 256 bytes");
_Static_assert(sizeof(MxwTensorDesc) == 64, "MxwTensorDesc must be exactly 64 bytes");
#endif

/* ============================================================================
 * Alignment & byte-size helpers
 * ============================================================================ */

static inline uint64_t mxw_align256(uint64_t n) {
    return (n + (uint64_t)(MXW_ALIGNMENT - 1u)) & ~(uint64_t)(MXW_ALIGNMENT - 1u);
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

/* Dequantize a single weight index i in [0, 31] from a packed Q4_S block.
 * Packing: nibble i is stored at bits [4*(i%8) .. 4*(i%8)+3] of qs[i/8].
 * Value mapping: symmetric unsigned nibble q in [0..15] -> (float(q) - 8.0f) * scale. */
static inline float mxw_q4s_dequant_elem(const uint32_t qs[MXW_Q4_WORDS_PER_BLOCK],
                                         float scale,
                                         uint32_t i) {
    uint32_t q = (qs[i >> 3] >> ((i & 7u) << 2)) & 0xFu;
    return ((float)((int32_t)q - 8)) * scale;
}

#ifdef __cplusplus
} /* extern "C" */
#endif
