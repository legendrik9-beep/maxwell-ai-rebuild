#include "mxw_loader.h"

#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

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
    if (header_->version != MXW_FORMAT_VERSION) {
        set_err(err, "Unsupported .mxw version");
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
        if (t.rows == 0 || t.cols == 0) {
            set_err(err, "Tensor has zero dimension");
            close();
            return false;
        }
        const uint64_t elems = static_cast<uint64_t>(t.rows) * static_cast<uint64_t>(t.cols);
        if (t.dtype == MXW_DTYPE_FP32) {
            if (t.scales_offset != 0 || t.num_blocks != 0 || t.data_bytes < mxw_fp32_total_bytes(elems)) {
                set_err(err, "Invalid FP32 tensor descriptor metadata");
                close();
                return false;
            }
        } else if (t.dtype == MXW_DTYPE_Q4_S) {
            if ((t.cols % MXW_Q4_BLOCK_SIZE) != 0) {
                set_err(err, "Q4_S tensor cols not divisible by 32");
                close();
                return false;
            }
            const uint64_t expected_blocks = elems / MXW_Q4_BLOCK_SIZE;
            const uint64_t expected_qs = mxw_q4s_qs_bytes(expected_blocks);
            const uint64_t expected_sc = mxw_q4s_scales_bytes(expected_blocks);
            if (t.num_blocks != expected_blocks ||
                t.scales_offset != expected_qs ||
                t.data_bytes != expected_qs + expected_sc) {
                set_err(err, "Invalid Q4_S tensor descriptor metadata");
                close();
                return false;
            }
        } else if (t.dtype == MXW_DTYPE_Q8_S) {
            if ((t.cols % MXW_Q4_BLOCK_SIZE) != 0) {
                set_err(err, "Q8_S tensor cols not divisible by 32");
                close();
                return false;
            }
            const uint64_t expected_blocks = elems / MXW_Q4_BLOCK_SIZE;
            const uint64_t expected_qs = mxw_q8s_qs_bytes(expected_blocks);
            const uint64_t expected_sc = mxw_q8s_scales_bytes(expected_blocks);
            if (t.num_blocks != expected_blocks ||
                t.scales_offset != expected_qs ||
                t.data_bytes != expected_qs + expected_sc) {
                set_err(err, "Invalid Q8_S tensor descriptor metadata");
                close();
                return false;
            }
        } else {
            set_err(err, "Unsupported tensor dtype in .mxw file");
            close();
            return false;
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
