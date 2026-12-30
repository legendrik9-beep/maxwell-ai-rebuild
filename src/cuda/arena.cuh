#pragma once
// Maxwell-LLM CUDA arena: exactly ONE cudaMalloc (in DeviceArena::init, called from load()),
// 256-byte aligned bump allocation, never freed individually. Plus a 16 MiB pinned staging
// buffer for the weight upload (cudaMallocHost, released right after load()).
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace mxw_cuda {

class DeviceArena {
public:
    static constexpr size_t kAlign = 256;

    DeviceArena() = default;
    DeviceArena(const DeviceArena&) = delete;
    DeviceArena& operator=(const DeviceArena&) = delete;
    ~DeviceArena() { release(); }

    // The single cudaMalloc of the whole engine.
    cudaError_t init(size_t bytes) {
        release();
        if (bytes == 0 || bytes > SIZE_MAX - (kAlign - 1)) {
            return cudaErrorInvalidValue;
        }
        cap_ = align_up(bytes);
        cudaError_t e = cudaMalloc(&base_, cap_);
        if (e != cudaSuccess) { base_ = nullptr; cap_ = 0; }
        off_ = 0;
        return e;
    }
    void release() {
        if (base_) cudaFree(base_);
        base_ = nullptr; cap_ = off_ = 0;
    }

    // Bump allocation; returns nullptr on overflow or invalid align (caller reports an error).
    void* alloc(size_t bytes, size_t align = kAlign) {
        if (!base_ || align == 0 || (align & (align - 1)) != 0) return nullptr;
        if (align < kAlign) align = kAlign;
        if (off_ > SIZE_MAX - (align - 1)) return nullptr;
        const size_t start = (off_ + align - 1) & ~(align - 1);
        if (start > cap_ || bytes > cap_ - start) return nullptr;
        off_ = start + bytes;
        return static_cast<char*>(base_) + start;
    }
    template <typename T>
    T* alloc_n(size_t n) {
        if (sizeof(T) > 0 && n > SIZE_MAX / sizeof(T)) return nullptr;
        return static_cast<T*>(alloc(n * sizeof(T)));
    }

    size_t used() const { return off_; }
    size_t capacity() const { return cap_; }
    void*  base() const { return base_; }

    static size_t align_up(size_t n) {
        if (n > SIZE_MAX - (kAlign - 1)) return SIZE_MAX;
        return (n + kAlign - 1) & ~(kAlign - 1);
    }

private:
    void*  base_ = nullptr;
    size_t cap_  = 0;
    size_t off_  = 0;
};

// 16 MiB pinned host staging, split into two 8 MiB halves for double-buffered upload.
class PinnedStaging {
public:
    static constexpr size_t kBytes = 16u << 20;
    static constexpr size_t kHalf  = kBytes / 2;

    PinnedStaging() = default;
    PinnedStaging(const PinnedStaging&) = delete;
    PinnedStaging& operator=(const PinnedStaging&) = delete;
    ~PinnedStaging() { release(); }

    cudaError_t init() {
        if (ptr_) return cudaSuccess;
        cudaError_t e = cudaMallocHost(&ptr_, kBytes);
        if (e != cudaSuccess) ptr_ = nullptr;
        return e;
    }
    void release() { if (ptr_) { cudaFreeHost(ptr_); ptr_ = nullptr; } }
    char* half(int i) const { return ptr_ ? (static_cast<char*>(ptr_) + (i ? kHalf : 0)) : nullptr; }
    bool  valid() const { return ptr_ != nullptr; }

private:
    void* ptr_ = nullptr;
};

} // namespace mxw_cuda
