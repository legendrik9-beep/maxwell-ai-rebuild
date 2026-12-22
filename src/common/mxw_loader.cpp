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
    if ((header_->data_offset % MXW_ALIGNMENT) != 0) {
        set_err(err, "header.data_offset is not 256-byte aligned");
        close();
        return false;
    }

    const uint64_t table_bytes = static_cast<uint64_t>(header_->num_tensors) * sizeof(MxwTensorDesc);
    if (header_->tensor_table_offset + table_bytes > header_->data_offset ||
        header_->data_offset > file_size_) {
        set_err(err, "Corrupted tensor table or data offset");
        close();
        return false;
    }

    tensors_.resize(header_->num_tensors);
    std::memcpy(tensors_.data(), mapped_ + header_->tensor_table_offset, static_cast<size_t>(table_bytes));

    for (const auto& t : tensors_) {
        if ((t.data_offset % MXW_ALIGNMENT) != 0 || (t.data_bytes % MXW_ALIGNMENT) != 0) {
            set_err(err, "Tensor descriptor not 256-byte aligned");
            close();
            return false;
        }
        if ((t.scales_offset % MXW_ALIGNMENT) != 0 || t.scales_offset > t.data_bytes) {
            set_err(err, "Tensor scales_offset invalid or misaligned");
            close();
            return false;
        }
        if (t.data_offset + t.data_bytes > file_size_) {
            set_err(err, "Tensor payload exceeds file size");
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
