#include "mxw_loader.h"

#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_set>

namespace mxw {

namespace {
void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}
} /* namespace */

MxwFile::~MxwFile() {
    close();
}

MxwFile::MxwFile(MxwFile&& other) noexcept
    : mapped_(other.mapped_),
      file_size_(other.file_size_),
      fd_(other.fd_),
      header_(other.header_),
      tensors_(std::move(other.tensors_)) {
    other.mapped_    = nullptr;
    other.file_size_ = 0;
    other.fd_        = -1;
    other.header_    = nullptr;
}

MxwFile& MxwFile::operator=(MxwFile&& other) noexcept {
    if (this != &other) {
        close();
        mapped_          = other.mapped_;
        file_size_       = other.file_size_;
        fd_              = other.fd_;
        header_          = other.header_;
        tensors_         = std::move(other.tensors_);
        other.mapped_    = nullptr;
        other.file_size_ = 0;
        other.fd_        = -1;
        other.header_    = nullptr;
    }
    return *this;
}

void MxwFile::close() {
    if (mapped_) {
        munmap(const_cast<uint8_t*>(mapped_), static_cast<size_t>(file_size_));
        mapped_ = nullptr;
    }
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    file_size_ = 0;
    header_    = nullptr;
    tensors_.clear();
}

bool MxwFile::open(const std::string& path, std::string* err) {
    close();

    fd_ = ::open(path.c_str(), O_RDONLY);
    if (fd_ < 0) {
        set_err(err, "Failed to open .mxw file: " + path);
        return false;
    }

    struct stat st {};
    if (::fstat(fd_, &st) != 0) {
        set_err(err, "fstat failed for: " + path);
        close();
        return false;
    }
    if (st.st_size < static_cast<off_t>(sizeof(MxwHeader))) {
        set_err(err, "File smaller than MxwHeader: " + path);
        close();
        return false;
    }
    file_size_ = static_cast<uint64_t>(st.st_size);

    void* ptr = ::mmap(nullptr, static_cast<size_t>(file_size_), PROT_READ, MAP_PRIVATE, fd_, 0);
    if (ptr == MAP_FAILED) {
        set_err(err, "mmap failed for: " + path);
        close();
        return false;
    }
    mapped_ = static_cast<const uint8_t*>(ptr);
    header_ = reinterpret_cast<const MxwHeader*>(mapped_);

    if (header_->magic != MXW_MAGIC) {
        set_err(err, "Invalid .mxw magic");
        close();
        return false;
    }
    if (header_->version != MXW_FORMAT_VERSION &&
        header_->version != MXW_FORMAT_VERSION_V2 &&
        header_->version != MXW_FORMAT_VERSION_V3) {
        set_err(err, "Unsupported .mxw version");
        close();
        return false;
    }
    const bool is_qwen3   = (header_->arch_id == MXW_ARCH_QWEN3 || header_->arch_id == 0u);
    const bool is_lfm3    = (header_->arch_id == MXW_ARCH_LFM3);
    const bool is_qwen3_5 = (header_->arch_id == MXW_ARCH_QWEN3_5);
    if (!is_qwen3 && !is_lfm3 && !is_qwen3_5) {
        set_err(err, "Unsupported .mxw arch_id");
        close();
        return false;
    }
    if (is_lfm3 && header_->version != MXW_FORMAT_VERSION_V2) {
        set_err(err, "LFM3 model requires .mxw version 2");
        close();
        return false;
    }
    if (is_qwen3_5 && header_->version != MXW_FORMAT_VERSION_V3) {
        set_err(err, "Qwen3.5 model requires .mxw version 3");
        close();
        return false;
    }
    if (header_->header_size != sizeof(MxwHeader)) {
        set_err(err, "Invalid MxwHeader size");
        close();
        return false;
    }
    if (header_->total_file_size != file_size_) {
        set_err(err, "File size mismatch against header.total_file_size");
        close();
        return false;
    }
    if ((header_->data_offset % MXW_ALIGNMENT) != 0 ||
        header_->data_offset < sizeof(MxwHeader) ||
        header_->data_offset > file_size_) {
        set_err(err, "header.data_offset invalid or not 256-byte aligned");
        close();
        return false;
    }
    if (header_->tensor_table_offset < sizeof(MxwHeader) ||
        header_->tensor_table_offset > header_->data_offset) {
        set_err(err, "header.tensor_table_offset out of bounds");
        close();
        return false;
    }
    if (header_->vocab_size == 0 || header_->hidden_size == 0 ||
        header_->intermediate_size == 0 || header_->num_hidden_layers == 0 ||
        header_->num_hidden_layers > MXW_MAX_LAYERS ||
        header_->num_attention_heads == 0 || header_->num_key_value_heads == 0 ||
        header_->head_dim == 0 || (header_->head_dim % 2u) != 0 ||
        (header_->num_attention_heads % header_->num_key_value_heads) != 0 ||
        header_->max_position_embeddings == 0 ||
        !(header_->rms_norm_eps > 0.0f) || !std::isfinite(header_->rms_norm_eps)) {
        set_err(err, "Invalid model dimensions or hyper-parameters in MxwHeader");
        close();
        return false;
    }

    uint32_t num_conv_layers = 0;
    uint32_t num_swa_layers  = 0;
    uint32_t num_gdn_layers  = 0;
    for (uint32_t l = 0; l < header_->num_hidden_layers; ++l) {
        const uint8_t lt = (header_->version == MXW_FORMAT_VERSION)
                               ? static_cast<uint8_t>(MXW_LAYER_FULL_ATTENTION)
                               : header_->layer_types[l];
        if (lt != MXW_LAYER_FULL_ATTENTION &&
            lt != MXW_LAYER_SLIDING_ATTENTION &&
            lt != MXW_LAYER_CONV &&
            lt != MXW_LAYER_GATED_DELTANET) {
            set_err(err, "Invalid layer_types entry in MxwHeader");
            close();
            return false;
        }
        if (lt == MXW_LAYER_CONV) ++num_conv_layers;
        if (lt == MXW_LAYER_SLIDING_ATTENTION) ++num_swa_layers;
        if (lt == MXW_LAYER_GATED_DELTANET) ++num_gdn_layers;
    }
    if (num_conv_layers > 0 && header_->conv_kernel == 0) {
        set_err(err, "conv_kernel must be >= 1 when conv layers are present");
        close();
        return false;
    }
    if (num_swa_layers > 0 && header_->sliding_window == 0) {
        set_err(err, "sliding_window must be >= 1 when sliding_attention layers are present");
        close();
        return false;
    }
    if (num_gdn_layers > 0) {
        if (header_->linear_num_key_heads == 0 ||
            header_->linear_num_value_heads == 0 ||
            header_->linear_key_head_dim == 0 ||
            header_->linear_value_head_dim == 0 ||
            header_->linear_conv_kernel_dim == 0 ||
            (header_->linear_num_value_heads % header_->linear_num_key_heads) != 0) {
            set_err(err, "Invalid Gated DeltaNet linear_* dimensions in MxwHeader");
            close();
            return false;
        }
    }
    auto check_partial_factor = [&](float f) -> bool {
        if (f == 0.0f) return true;
        if (!std::isfinite(f) || f < 0.0f || f > 1.0f) return false;
        const int rot_dim = static_cast<int>(f * static_cast<float>(header_->head_dim));
        return rot_dim > 0 && (rot_dim % 2) == 0 && rot_dim <= static_cast<int>(header_->head_dim);
    };
    if (!check_partial_factor(header_->partial_rotary_factor_global) ||
        !check_partial_factor(header_->partial_rotary_factor_local)) {
        set_err(err, "Invalid partial_rotary_factor in MxwHeader");
        close();
        return false;
    }

    const uint64_t avail_table = header_->data_offset - header_->tensor_table_offset;
    if (static_cast<uint64_t>(header_->num_tensors) > avail_table / sizeof(MxwTensorDesc)) {
        set_err(err, "Corrupted tensor table size or num_tensors");
        close();
        return false;
    }
    const uint64_t table_bytes = static_cast<uint64_t>(header_->num_tensors) * sizeof(MxwTensorDesc);

    tensors_.resize(header_->num_tensors);
    if (table_bytes > 0) {
        std::memcpy(tensors_.data(), mapped_ + header_->tensor_table_offset, static_cast<size_t>(table_bytes));
    }

    std::unordered_set<uint64_t> seen_keys;
    seen_keys.reserve(tensors_.size());

    for (const auto& t : tensors_) {
        if ((t.data_offset % MXW_ALIGNMENT) != 0 || (t.data_bytes % MXW_ALIGNMENT) != 0) {
            set_err(err, "Tensor descriptor not 256-byte aligned");
            close();
            return false;
        }
        if (t.data_offset < header_->data_offset || t.data_offset > file_size_ ||
            t.data_bytes > file_size_ - t.data_offset) {
            set_err(err, "Tensor payload exceeds file bounds");
            close();
            return false;
        }
        if ((t.scales_offset % MXW_ALIGNMENT) != 0 || t.scales_offset > t.data_bytes) {
            set_err(err, "Tensor scales_offset invalid or misaligned");
            close();
            return false;
        }
        if ((t.reserved % MXW_ALIGNMENT) != 0 || t.reserved > t.data_bytes) {
            set_err(err, "Tensor aux_offset (reserved) invalid or misaligned");
            close();
            return false;
        }
        if (t.rows == 0 || t.cols == 0) {
            set_err(err, "Tensor has zero dimension");
            close();
            return false;
        }
        const bool is_global_role = (t.role == MXW_TENSOR_EMBED_TOKENS ||
                                     t.role == MXW_TENSOR_LM_HEAD ||
                                     t.role == MXW_TENSOR_FINAL_NORM);
        if (is_global_role) {
            if (t.layer_idx != -1) {
                set_err(err, "Global tensor must have layer_idx == -1");
                close();
                return false;
            }
        } else {
            if (t.layer_idx < 0 || static_cast<uint32_t>(t.layer_idx) >= header_->num_hidden_layers) {
                set_err(err, "Layer tensor has out-of-range layer_idx");
                close();
                return false;
            }
        }
        const uint64_t key = (static_cast<uint64_t>(t.role) << 32) |
                             static_cast<uint32_t>(t.layer_idx);
        if (!seen_keys.insert(key).second) {
            set_err(err, "Duplicate tensor (role, layer_idx) in .mxw file");
            close();
            return false;
        }
        const uint64_t elems = static_cast<uint64_t>(t.rows) * static_cast<uint64_t>(t.cols);
        if (elems > (UINT64_MAX / 4u)) {
            set_err(err, "Tensor element count overflow");
            close();
            return false;
        }
        if (t.dtype == MXW_DTYPE_FP32) {
            if (t.scales_offset != 0 || t.num_blocks != 0 || t.data_bytes < mxw_fp32_total_bytes(elems)) {
                set_err(err, "Invalid FP32 tensor descriptor metadata");
                close();
                return false;
            }
        } else if (t.dtype == MXW_DTYPE_Q4_S || t.dtype == MXW_DTYPE_Q4_S_F16) {
            if ((t.cols % MXW_Q4_BLOCK_SIZE) != 0) {
                set_err(err, "Q4_S tensor cols not divisible by 32");
                close();
                return false;
            }
            const uint64_t expected_blocks = elems / MXW_Q4_BLOCK_SIZE;
            const uint64_t expected_qs = mxw_q4s_qs_bytes(expected_blocks);
            const uint64_t expected_sc = (t.dtype == MXW_DTYPE_Q4_S_F16)
                                             ? mxw_q4s_f16_scales_bytes(expected_blocks)
                                             : mxw_q4s_scales_bytes(expected_blocks);
            if (t.num_blocks != expected_blocks ||
                t.scales_offset != expected_qs ||
                t.data_bytes != expected_qs + expected_sc) {
                set_err(err, "Invalid Q4_S tensor descriptor metadata");
                close();
                return false;
            }
        } else if (t.dtype == MXW_DTYPE_Q8_S || t.dtype == MXW_DTYPE_Q8_S_F16 || t.dtype == MXW_DTYPE_Q8_SP_F16) {
            if ((t.cols % MXW_Q4_BLOCK_SIZE) != 0) {
                set_err(err, "Q8_S tensor cols not divisible by 32");
                close();
                return false;
            }
            const uint64_t expected_blocks = elems / MXW_Q4_BLOCK_SIZE;
            const uint64_t expected_qs = mxw_q8s_qs_bytes(expected_blocks);
            const uint64_t expected_sc = mxw_dtype_has_f16_scales(t.dtype)
                                             ? mxw_q8s_f16_scales_bytes(expected_blocks)
                                             : mxw_q8s_scales_bytes(expected_blocks);
            if (t.num_blocks != expected_blocks ||
                t.scales_offset != expected_qs ||
                t.data_bytes != expected_qs + expected_sc) {
                set_err(err, "Invalid Q8_S tensor descriptor metadata");
                close();
                return false;
            }
        } else if (t.dtype == MXW_DTYPE_FP16) {
            if (t.scales_offset != 0 || t.reserved != 0 || t.num_blocks != 0 ||
                t.data_bytes != mxw_fp16_total_bytes(elems)) {
                set_err(err, "Invalid FP16 tensor descriptor metadata");
                close();
                return false;
            }
        } else if (t.dtype == MXW_DTYPE_IQ3_300) {
            if ((t.cols % MXW_SUPERBLOCK_SIZE) != 0) {
                set_err(err, "IQ3_300 tensor cols not divisible by 128");
                close();
                return false;
            }
            const uint64_t num_sb = elems / MXW_SUPERBLOCK_SIZE;
            const uint64_t p0 = mxw_iq3_300_p0_bytes(num_sb);
            const uint64_t p1 = mxw_k32_scales_bytes(num_sb);
            const uint64_t p2 = mxw_iq3_300_p2_bytes(num_sb);
            if (t.num_blocks != num_sb ||
                t.scales_offset != p0 ||
                t.reserved != p0 + p1 ||
                t.data_bytes != p0 + p1 + p2) {
                set_err(err, "Invalid IQ3_300 tensor descriptor metadata");
                close();
                return false;
            }
        } else if (t.dtype == MXW_DTYPE_NF3_K32) {
            if ((t.cols % MXW_SUPERBLOCK_SIZE) != 0) {
                set_err(err, "NF3_K32 tensor cols not divisible by 128");
                close();
                return false;
            }
            const uint64_t num_sb = elems / MXW_SUPERBLOCK_SIZE;
            const uint64_t p0 = mxw_nf3_k32_p0_bytes(num_sb);
            const uint64_t p1 = mxw_k32_scales_bytes(num_sb);
            const uint64_t p2 = mxw_nf3_k32_p2_bytes(num_sb);
            if (t.num_blocks != num_sb ||
                t.scales_offset != p0 ||
                t.reserved != p0 + p1 ||
                t.data_bytes != p0 + p1 + p2) {
                set_err(err, "Invalid NF3_K32 tensor descriptor metadata");
                close();
                return false;
            }
        } else if (t.dtype == MXW_DTYPE_Q4_K32) {
            if ((t.cols % MXW_SUPERBLOCK_SIZE) != 0) {
                set_err(err, "Q4_K32 tensor cols not divisible by 128");
                close();
                return false;
            }
            const uint64_t num_sb = elems / MXW_SUPERBLOCK_SIZE;
            const uint64_t p0 = mxw_q4_k32_p0_bytes(num_sb);
            const uint64_t p1 = mxw_k32_scales_bytes(num_sb);
            if (t.num_blocks != num_sb ||
                t.scales_offset != p0 ||
                t.reserved != 0 ||
                t.data_bytes != p0 + p1) {
                set_err(err, "Invalid Q4_K32 tensor descriptor metadata");
                close();
                return false;
            }
        } else if (t.dtype == MXW_DTYPE_Q5_K32) {
            if ((t.cols % MXW_SUPERBLOCK_SIZE) != 0) {
                set_err(err, "Q5_K32 tensor cols not divisible by 128");
                close();
                return false;
            }
            const uint64_t num_sb = elems / MXW_SUPERBLOCK_SIZE;
            const uint64_t p0 = mxw_q5_k32_p0_bytes(num_sb);
            const uint64_t p1 = mxw_k32_scales_bytes(num_sb);
            const uint64_t p2 = mxw_q5_k32_p2_bytes(num_sb);
            if (t.num_blocks != num_sb ||
                t.scales_offset != p0 ||
                t.reserved != p0 + p1 ||
                t.data_bytes != p0 + p1 + p2) {
                set_err(err, "Invalid Q5_K32 tensor descriptor metadata");
                close();
                return false;
            }
        } else if (t.dtype == MXW_DTYPE_Q5_S32_F16) {
            if ((t.cols % MXW_SUPERBLOCK_SIZE) != 0) {
                set_err(err, "Q5_S32_F16 tensor cols not divisible by 128");
                close();
                return false;
            }
            const uint64_t nb = elems / MXW_Q4_BLOCK_SIZE;
            const uint64_t p0 = mxw_q5_s32_f16_p0_bytes(nb);
            const uint64_t p1 = mxw_q5_s32_f16_p1_bytes(nb);
            const uint64_t p2 = mxw_q5_s32_f16_p2_bytes(nb);
            if (t.num_blocks != nb ||
                t.scales_offset != p0 ||
                t.reserved != p0 + p1 ||
                t.data_bytes != p0 + p1 + p2) {
                set_err(err, "Invalid Q5_S32_F16 tensor descriptor metadata");
                close();
                return false;
            }
        } else if (t.dtype == MXW_DTYPE_TIERED_VOCAB) {
            if (t.role != MXW_TENSOR_EMBED_TOKENS && t.role != MXW_TENSOR_LM_HEAD) {
                set_err(err, "TIERED_VOCAB dtype is only valid for EMBED_TOKENS or LM_HEAD");
                close();
                return false;
            }
            if ((t.cols % MXW_SUPERBLOCK_SIZE) != 0) {
                set_err(err, "TIERED_VOCAB tensor cols not divisible by 128");
                close();
                return false;
            }
            const uint64_t tier_h = header_->vocab_tier_h_rows;
            if (tier_h == 0 || tier_h > t.rows) {
                set_err(err, "Invalid header.vocab_tier_h_rows for TIERED_VOCAB");
                close();
                return false;
            }
            const MxwTieredVocabLayout L = mxw_tiered_vocab_layout(t.rows, t.cols, tier_h);
            if (t.num_blocks != tier_h ||
                t.scales_offset != L.tier_h_lo4_off ||
                t.reserved != L.tier_l_lo2_off ||
                t.data_bytes != L.total_bytes) {
                set_err(err, "Invalid TIERED_VOCAB tensor descriptor metadata");
                close();
                return false;
            }
            // O(V) bijection and bounds validation for row_map <-> inv_map
            const uint8_t* tbase = mapped_ + t.data_offset;
            const uint32_t* row_map = reinterpret_cast<const uint32_t*>(tbase + L.row_map_off);
            const uint32_t* inv_map = reinterpret_cast<const uint32_t*>(tbase + L.inv_map_off);
            const uint32_t tier_h32 = static_cast<uint32_t>(tier_h);
            const uint32_t tier_l32 = t.rows - tier_h32;
            for (uint32_t r = 0; r < t.rows; ++r) {
                const uint32_t rm = row_map[r];
                const bool is_l = (rm & 0x80000000u) != 0u;
                const uint32_t phys = rm & 0x7FFFFFFFu;
                if (!is_l) {
                    if (phys >= tier_h32 || inv_map[phys] != r) {
                        set_err(err, "TIERED_VOCAB row_map/inv_map Tier-H bounds or bijection violation");
                        close();
                        return false;
                    }
                } else {
                    if (phys >= tier_l32 || inv_map[tier_h32 + phys] != r) {
                        set_err(err, "TIERED_VOCAB row_map/inv_map Tier-L bounds or bijection violation");
                        close();
                        return false;
                    }
                }
            }
            for (uint32_t p = 0; p < t.rows; ++p) {
                const uint32_t r = inv_map[p];
                if (r >= t.rows) {
                    set_err(err, "TIERED_VOCAB inv_map entry out of bounds");
                    close();
                    return false;
                }
                const uint32_t expected_rm = (p < tier_h32) ? p : (0x80000000u | (p - tier_h32));
                if (row_map[r] != expected_rm) {
                    set_err(err, "TIERED_VOCAB inv_map/row_map inverse mismatch");
                    close();
                    return false;
                }
            }
        } else if (t.dtype == MXW_DTYPE_CF3_300) {
            if ((t.cols % MXW_SUPERBLOCK_SIZE) != 0) {
                set_err(err, "CF3_300 tensor cols not divisible by 128");
                close();
                return false;
            }
            const uint64_t num_sb = elems / MXW_SUPERBLOCK_SIZE;
            const uint64_t p0 = mxw_cf3_300_p0_bytes(num_sb);
            const uint64_t p1 = mxw_k32_scales_bytes(num_sb);
            const uint64_t p2 = mxw_cf3_300_p2_bytes(num_sb);
            if (t.num_blocks != num_sb ||
                t.scales_offset != p0 ||
                t.reserved != p0 + p1 ||
                t.data_bytes != p0 + p1 + p2) {
                set_err(err, "Invalid CF3_300 tensor descriptor metadata");
                close();
                return false;
            }
        } else if (t.dtype == MXW_DTYPE_CF3_K32) {
            if ((t.cols % MXW_SUPERBLOCK_SIZE) != 0) {
                set_err(err, "CF3_K32 tensor cols not divisible by 128");
                close();
                return false;
            }
            const uint64_t num_sb = elems / MXW_SUPERBLOCK_SIZE;
            const uint64_t p0 = mxw_cf3_k32_p0_bytes(num_sb);
            const uint64_t p1 = mxw_k32_scales_bytes(num_sb);
            const uint64_t p2 = mxw_cf3_k32_p2_bytes(num_sb);
            if (t.num_blocks != num_sb ||
                t.scales_offset != p0 ||
                t.reserved != p0 + p1 ||
                t.data_bytes != p0 + p1 + p2) {
                set_err(err, "Invalid CF3_K32 tensor descriptor metadata");
                close();
                return false;
            }
        } else if (t.dtype == MXW_DTYPE_TIERED_VOCAB_V4) {
            if (t.role != MXW_TENSOR_EMBED_TOKENS && t.role != MXW_TENSOR_LM_HEAD) {
                set_err(err, "TIERED_VOCAB_V4 dtype is only valid for EMBED_TOKENS or LM_HEAD");
                close();
                return false;
            }
            if ((t.cols % MXW_SUPERBLOCK_SIZE) != 0) {
                set_err(err, "TIERED_VOCAB_V4 tensor cols not divisible by 128");
                close();
                return false;
            }
            const uint64_t tier_h = header_->vocab_tier_h_rows;
            const uint64_t tier_m = header_->vocab_tier_m_rows;
            if (tier_h > t.rows || tier_m > t.rows - tier_h) {
                set_err(err, "Invalid header.vocab_tier_h_rows / vocab_tier_m_rows for TIERED_VOCAB_V4");
                close();
                return false;
            }
            const MxwTieredVocabV4Layout L = mxw_tiered_vocab_v4_layout(t.rows, t.cols, tier_h, tier_m);
            if (t.num_blocks != tier_h ||
                t.scales_offset != L.tier_h_lo4_off ||
                t.reserved != L.tier_l_lo_off ||
                t.data_bytes != L.total_bytes) {
                set_err(err, "Invalid TIERED_VOCAB_V4 tensor descriptor metadata");
                close();
                return false;
            }
            const uint8_t* tbase = mapped_ + t.data_offset;
            const uint32_t* row_map = reinterpret_cast<const uint32_t*>(tbase + L.row_map_off);
            const uint32_t* inv_map = reinterpret_cast<const uint32_t*>(tbase + L.inv_map_off);
            const uint32_t tier_h32 = static_cast<uint32_t>(tier_h);
            const uint32_t tier_m32 = static_cast<uint32_t>(tier_m);
            const uint32_t tier_l32 = t.rows - tier_h32 - tier_m32;
            for (uint32_t r = 0; r < t.rows; ++r) {
                const uint32_t rm = row_map[r];
                const uint32_t tier = rm >> 30;
                const uint32_t phys = rm & 0x3FFFFFFFu;
                if (tier == 0u) {
                    if (phys >= tier_h32 || inv_map[phys] != r) {
                        set_err(err, "TIERED_VOCAB_V4 row_map/inv_map Tier-H bounds or bijection violation");
                        close();
                        return false;
                    }
                } else if (tier == 1u) {
                    if (phys >= tier_m32 || inv_map[tier_h32 + phys] != r) {
                        set_err(err, "TIERED_VOCAB_V4 row_map/inv_map Tier-M bounds or bijection violation");
                        close();
                        return false;
                    }
                } else if (tier == 2u) {
                    if (phys >= tier_l32 || inv_map[tier_h32 + tier_m32 + phys] != r) {
                        set_err(err, "TIERED_VOCAB_V4 row_map/inv_map Tier-L bounds or bijection violation");
                        close();
                        return false;
                    }
                } else {
                    set_err(err, "TIERED_VOCAB_V4 invalid tier id in row_map");
                    close();
                    return false;
                }
            }
            for (uint32_t p = 0; p < t.rows; ++p) {
                const uint32_t r = inv_map[p];
                if (r >= t.rows) {
                    set_err(err, "TIERED_VOCAB_V4 inv_map entry out of bounds");
                    close();
                    return false;
                }
                uint32_t expected_rm = 0u;
                if (p < tier_h32) {
                    expected_rm = p;
                } else if (p < tier_h32 + tier_m32) {
                    expected_rm = (1u << 30) | (p - tier_h32);
                } else {
                    expected_rm = (2u << 30) | (p - tier_h32 - tier_m32);
                }
                if (row_map[r] != expected_rm) {
                    set_err(err, "TIERED_VOCAB_V4 inv_map/row_map inverse mismatch");
                    close();
                    return false;
                }
            }
        } else {
            set_err(err, "Unsupported tensor dtype in .mxw file");
            close();
            return false;
        }
    }

    // Validate expected tensors, shapes, and dtypes per architecture & layer type
    auto require_tensor = [&](MxwTensorRole role, int32_t layer_idx,
                              uint32_t exp_ndim, uint32_t exp_rows, uint32_t exp_cols,
                              bool fp32_only, const char* label) -> bool {
        const MxwTensorDesc* td = find_tensor(role, layer_idx);
        if (!td) {
            set_err(err, std::string("Missing required tensor: ") + label +
                             " (layer " + std::to_string(layer_idx) + ")");
            return false;
        }
        if (td->ndim != exp_ndim || td->rows != exp_rows || td->cols != exp_cols) {
            set_err(err, std::string("Shape mismatch for tensor: ") + label +
                             " (layer " + std::to_string(layer_idx) + ")");
            return false;
        }
        if (fp32_only && td->dtype != MXW_DTYPE_FP32) {
            set_err(err, std::string("Expected FP32 dtype for tensor: ") + label +
                             " (layer " + std::to_string(layer_idx) + ")");
            return false;
        }
        return true;
    };

    const uint32_t V = header_->vocab_size;
    const uint32_t H = header_->hidden_size;
    const uint32_t I = header_->intermediate_size;
    const uint32_t nH = header_->num_attention_heads;
    const uint32_t nKV = header_->num_key_value_heads;
    const uint32_t D = header_->head_dim;
    const uint32_t q_dim = nH * D;
    const uint32_t kv_dim = nKV * D;
    const uint32_t flags = header_->flags;

    if (!require_tensor(MXW_TENSOR_EMBED_TOKENS, -1, 2, V, H, false, "embed_tokens") ||
        !require_tensor(MXW_TENSOR_FINAL_NORM, -1, 1, 1, H, true, "final_norm")) {
        close();
        return false;
    }
    if ((flags & MXW_FLAG_TIE_WORD_EMBEDDINGS) == 0) {
        if (!require_tensor(MXW_TENSOR_LM_HEAD, -1, 2, V, H, false, "lm_head")) {
            close();
            return false;
        }
    }

    for (uint32_t l = 0; l < header_->num_hidden_layers; ++l) {
        const int32_t li = static_cast<int32_t>(l);
        const uint8_t lt = (header_->version == MXW_FORMAT_VERSION)
                               ? static_cast<uint8_t>(MXW_LAYER_FULL_ATTENTION)
                               : header_->layer_types[l];

        if (!require_tensor(MXW_TENSOR_INPUT_NORM, li, 1, 1, H, true, "input_norm") ||
            !require_tensor(MXW_TENSOR_POST_ATTN_NORM, li, 1, 1, H, true, "post_attn_norm") ||
            !require_tensor(MXW_TENSOR_GATE_PROJ, li, 2, I, H, false, "gate_proj") ||
            !require_tensor(MXW_TENSOR_UP_PROJ, li, 2, I, H, false, "up_proj")) {
            close();
            return false;
        }
        const MxwTensorDesc* down_hi = find_tensor(MXW_TENSOR_DOWN_PROJ_HI, li);
        if (down_hi) {
            if (down_hi->ndim != 2 || down_hi->rows != H ||
                down_hi->cols == 0 || down_hi->cols >= I ||
                (down_hi->cols % MXW_SUPERBLOCK_SIZE) != 0) {
                set_err(err, "Invalid shape for tensor: down_proj_hi (layer " + std::to_string(li) + ")");
                close();
                return false;
            }
            if (!require_tensor(MXW_TENSOR_DOWN_PROJ, li, 2, H, I - down_hi->cols, false, "down_proj")) {
                close();
                return false;
            }
        } else {
            if (!require_tensor(MXW_TENSOR_DOWN_PROJ, li, 2, H, I, false, "down_proj")) {
                close();
                return false;
            }
        }
        if ((flags & MXW_FLAG_SANDWICH_NORM) != 0) {
            if (!require_tensor(MXW_TENSOR_POST_OPERATOR_NORM, li, 1, 1, H, true, "post_operator_norm") ||
                !require_tensor(MXW_TENSOR_POST_FFN_NORM, li, 1, 1, H, true, "post_ffn_norm")) {
                close();
                return false;
            }
        }
        if (lt == MXW_LAYER_CONV) {
            if (!require_tensor(MXW_TENSOR_CONV_IN_PROJ, li, 2, 3u * H, H, false, "conv_in_proj") ||
                !require_tensor(MXW_TENSOR_CONV_WEIGHT, li, 2, H, header_->conv_kernel, true, "conv_weight") ||
                !require_tensor(MXW_TENSOR_CONV_OUT_PROJ, li, 2, H, H, false, "conv_out_proj")) {
                close();
                return false;
            }
            if ((flags & MXW_FLAG_CONV_BIAS) != 0) {
                if (!require_tensor(MXW_TENSOR_CONV_BIAS, li, 1, 1, H, true, "conv_bias")) {
                    close();
                    return false;
                }
            }
        } else if (lt == MXW_LAYER_GATED_DELTANET) {
            const uint32_t lin_nk = header_->linear_num_key_heads;
            const uint32_t lin_nv = header_->linear_num_value_heads;
            const uint32_t lin_dk = header_->linear_key_head_dim;
            const uint32_t lin_dv = header_->linear_value_head_dim;
            const uint32_t lin_k  = header_->linear_conv_kernel_dim;
            const uint32_t key_dim = lin_nk * lin_dk;
            const uint32_t val_dim = lin_nv * lin_dv;
            const uint32_t conv_dim = 2u * key_dim + val_dim;
            if (!require_tensor(MXW_TENSOR_SSM_IN_QKV, li, 2, conv_dim, H, false, "ssm_in_qkv") ||
                !require_tensor(MXW_TENSOR_SSM_IN_Z, li, 2, val_dim, H, false, "ssm_in_z") ||
                !require_tensor(MXW_TENSOR_SSM_IN_BA, li, 2, 2u * lin_nv, H, false, "ssm_in_ba") ||
                !require_tensor(MXW_TENSOR_SSM_CONV1D, li, 2, conv_dim, lin_k, true, "ssm_conv1d") ||
                !require_tensor(MXW_TENSOR_SSM_A_LOG, li, 1, 1, lin_nv, true, "ssm_a_log") ||
                !require_tensor(MXW_TENSOR_SSM_DT_BIAS, li, 1, 1, lin_nv, true, "ssm_dt_bias") ||
                !require_tensor(MXW_TENSOR_SSM_OUT_PROJ, li, 2, H, val_dim, false, "ssm_out_proj")) {
                close();
                return false;
            }
            const MxwTensorDesc* ssm_norm_td = find_tensor(MXW_TENSOR_SSM_NORM, li);
            if (!ssm_norm_td || ssm_norm_td->ndim != 1 || ssm_norm_td->rows != 1 ||
                ssm_norm_td->dtype != MXW_DTYPE_FP32 ||
                (ssm_norm_td->cols != lin_dv && ssm_norm_td->cols != val_dim)) {
                set_err(err, "Missing or invalid shape/dtype for tensor: ssm_norm (layer " + std::to_string(li) + ")");
                close();
                return false;
            }
            if ((flags & MXW_FLAG_CONV_BIAS) != 0) {
                if (!require_tensor(MXW_TENSOR_SSM_CONV_BIAS, li, 1, 1, conv_dim, true, "ssm_conv_bias")) {
                    close();
                    return false;
                }
            }
        } else {
            if (!require_tensor(MXW_TENSOR_Q_PROJ, li, 2, q_dim, H, false, "q_proj") ||
                !require_tensor(MXW_TENSOR_K_PROJ, li, 2, kv_dim, H, false, "k_proj") ||
                !require_tensor(MXW_TENSOR_V_PROJ, li, 2, kv_dim, H, false, "v_proj") ||
                !require_tensor(MXW_TENSOR_O_PROJ, li, 2, H, q_dim, false, "o_proj")) {
                close();
                return false;
            }
            if ((flags & MXW_FLAG_QK_NORM) != 0) {
                if (!require_tensor(MXW_TENSOR_Q_NORM, li, 1, 1, D, true, "q_norm") ||
                    !require_tensor(MXW_TENSOR_K_NORM, li, 1, 1, D, true, "k_norm")) {
                    close();
                    return false;
                }
            }
            if ((flags & MXW_FLAG_ELEMWISE_ATTN_GATE) != 0) {
                if (!require_tensor(MXW_TENSOR_ATTN_GATE_PROJ, li, 2, q_dim, H, false, "attn_gate_proj")) {
                    close();
                    return false;
                }
            } else if ((flags & MXW_FLAG_ATTN_GATE) != 0) {
                if (!require_tensor(MXW_TENSOR_ATTN_GATE_PROJ, li, 2, nH, H, false, "attn_gate_proj")) {
                    close();
                    return false;
                }
            }
        }
    }

    return true;
}

const MxwTensorDesc* MxwFile::find_tensor(MxwTensorRole role, int32_t layer_idx) const {
    for (const auto& t : tensors_) {
        if (t.role == static_cast<uint32_t>(role) && t.layer_idx == layer_idx) {
            return &t;
        }
    }
    return nullptr;
}

} /* namespace mxw */
