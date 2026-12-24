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

    /* Pointer to FP32 scales array for Q4_S / Q8_S tensors (nullptr for FP32). */
    const float* tensor_scales(const MxwTensorDesc& desc) const {
        if (desc.dtype == MXW_DTYPE_FP32) return nullptr;
        return reinterpret_cast<const float*>(mapped_ + desc.data_offset + desc.scales_offset);
    }

    /* Pointer to FP16 (uint16_t) scales array for Q4_S_F16 / Q8_S_F16 tensors (nullptr for FP32). */
    const uint16_t* tensor_scales_f16(const MxwTensorDesc& desc) const {
        if (desc.dtype == MXW_DTYPE_FP32) return nullptr;
        return reinterpret_cast<const uint16_t*>(mapped_ + desc.data_offset + desc.scales_offset);
    }

    /* Pointer to packed quantized weights (uint32_t* for Q4_S, int8_t* for Q8_S). */
    const uint8_t* tensor_qs(const MxwTensorDesc& desc) const {
        return mapped_ + desc.data_offset;
    }

private:
    const uint8_t* mapped_    = nullptr;
    uint64_t       file_size_ = 0;
    int            fd_        = -1;
    const MxwHeader* header_  = nullptr;
    std::vector<MxwTensorDesc> tensors_;
};

} /* namespace mxw */
