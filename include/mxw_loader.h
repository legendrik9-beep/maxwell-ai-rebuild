#pragma once

#include "mxw_format.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mxw {

/* Read-only mmap() loader for .mxw v1 files.
 * Validates magic, version, header size, 256-byte alignments, and tensor bounds. */
class MxwFile {
public:
    MxwFile() = default;
    ~MxwFile();

    MxwFile(const MxwFile&) = delete;
    MxwFile& operator=(const MxwFile&) = delete;

    MxwFile(MxwFile&& other) noexcept;
    MxwFile& operator=(MxwFile&& other) noexcept;

    bool open(const std::string& path, std::string* err = nullptr);
    void close();

    bool is_open() const { return mapped_ != nullptr; }
    const MxwHeader& header() const { return *header_; }
    const std::vector<MxwTensorDesc>& tensors() const { return tensors_; }
    uint64_t file_size() const { return file_size_; }

    /* Returns nullptr if not found. */
    const MxwTensorDesc* find_tensor(MxwTensorRole role, int32_t layer_idx = -1) const;

    /* Pointer to start of tensor payload (guaranteed 256-byte aligned relative to mmap base). */
    const void* tensor_data(const MxwTensorDesc& desc) const {
        return mapped_ + desc.data_offset;
    }

    /* Pointer to FP32 scales array for Q4_S / Q8_S tensors (nullptr for other dtypes). */
    const float* tensor_scales(const MxwTensorDesc& desc) const {
        if (desc.dtype != MXW_DTYPE_Q4_S && desc.dtype != MXW_DTYPE_Q8_S) return nullptr;
        return reinterpret_cast<const float*>(mapped_ + desc.data_offset + desc.scales_offset);
    }

    /* Pointer to FP16 (uint16_t) scales array for Q4_S_F16 / Q8_S_F16 / Q8_SP_F16 tensors (nullptr for FP32). */
    const uint16_t* tensor_scales_f16(const MxwTensorDesc& desc) const {
        if (!mxw_dtype_has_f16_scales(desc.dtype)) return nullptr;
        return reinterpret_cast<const uint16_t*>(mapped_ + desc.data_offset + desc.scales_offset);
    }

    /* Pointer to packed quantized weights (uint32_t* for Q4_S / Q8_SP_F16 hi-plane, int8_t* for Q8_S). */
    const uint8_t* tensor_qs(const MxwTensorDesc& desc) const {
        return mapped_ + desc.data_offset;
    }

    /* Planar Q8_SP_F16 high- and low-nibble bit-plane pointers (nullptr for other dtypes). */
    const uint32_t* tensor_qs_hi(const MxwTensorDesc& desc) const {
        if (desc.dtype != MXW_DTYPE_Q8_SP_F16) return nullptr;
        return reinterpret_cast<const uint32_t*>(mapped_ + desc.data_offset);
    }
    const uint32_t* tensor_qs_lo(const MxwTensorDesc& desc) const {
        if (desc.dtype != MXW_DTYPE_Q8_SP_F16) return nullptr;
        return reinterpret_cast<const uint32_t*>(mapped_ + desc.data_offset + mxw_q8sp_plane_bytes(desc.num_blocks));
    }

    /* v3 / v4.1 SoA plane helpers */
    const uint32_t* tensor_kscales(const MxwTensorDesc& desc) const {
        if (desc.dtype != MXW_DTYPE_IQ3_300 && desc.dtype != MXW_DTYPE_NF3_K32 &&
            desc.dtype != MXW_DTYPE_Q4_K32 && desc.dtype != MXW_DTYPE_Q5_K32 &&
            desc.dtype != MXW_DTYPE_CF3_300 && desc.dtype != MXW_DTYPE_CF3_K32) {
            return nullptr;
        }
        return reinterpret_cast<const uint32_t*>(mapped_ + desc.data_offset + desc.scales_offset);
    }
    const void* tensor_aux(const MxwTensorDesc& desc) const {
        if (desc.reserved == 0) return nullptr;
        return mapped_ + desc.data_offset + desc.reserved;
    }

private:
    const uint8_t* mapped_    = nullptr;
    uint64_t       file_size_ = 0;
    int            fd_        = -1;
    const MxwHeader* header_  = nullptr;
    std::vector<MxwTensorDesc> tensors_;
};

} /* namespace mxw */
