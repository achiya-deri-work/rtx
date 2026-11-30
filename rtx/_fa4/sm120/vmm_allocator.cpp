#include <cuda.h>

#include <cstddef>
#include <cstdio>
#include <limits>
#include <mutex>
#include <unordered_map>

namespace {

struct Mapping {
    size_t bytes;
    int device;
};

std::mutex mappings_mutex;
std::unordered_map<CUdeviceptr, Mapping> mappings;
enum class AllocationFailure : int { none, not_supported, out_of_memory, other };
thread_local AllocationFailure allocation_failure = AllocationFailure::none;

bool checked(CUresult result, const char* operation, int device, bool allocating = false) noexcept {
    if (result == CUDA_SUCCESS) {
        return true;
    }
    if (allocating) {
        if (result == CUDA_ERROR_NOT_SUPPORTED) {
            allocation_failure = AllocationFailure::not_supported;
            return false;
        }
        if (result == CUDA_ERROR_OUT_OF_MEMORY) {
            allocation_failure = AllocationFailure::out_of_memory;
            return false;
        }
        allocation_failure = AllocationFailure::other;
    }
    const char* name = nullptr;
    cuGetErrorName(result, &name);
    std::fprintf(stderr, "compressed VMM cuda:%d: %s: %s (%d)\n",
                 device, operation, name ? name : "CUDA error", static_cast<int>(result));
    return false;
}

struct PendingMapping {
    int device;
    size_t bytes;
    CUmemGenericAllocationHandle handle = 0;
    CUdeviceptr address = 0;
    bool has_handle = false;
    bool reserved = false;
    bool mapped = false;

    ~PendingMapping() {
        const bool unmapped =
            !mapped || checked(cuMemUnmap(address, bytes), "rollback cuMemUnmap", device);
        if (reserved && unmapped) {
            checked(cuMemAddressFree(address, bytes), "rollback cuMemAddressFree", device);
        }
        if (has_handle) {
            checked(cuMemRelease(handle), "rollback cuMemRelease", device);
        }
    }
};

}  // namespace

extern "C" int rtx_vmm_can_compress(int ordinal) noexcept {
    CUdevice device;
    int vmm = 0;
    int compression = 0;
    return cuDeviceGet(&device, ordinal) == CUDA_SUCCESS &&
        cuDeviceGetAttribute(&vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                             device) == CUDA_SUCCESS && vmm != 0 &&
        cuDeviceGetAttribute(&compression, CU_DEVICE_ATTRIBUTE_GENERIC_COMPRESSION_SUPPORTED,
                             device) == CUDA_SUCCESS && compression != 0;
}

extern "C" void rtx_vmm_clear_failure() noexcept {
    allocation_failure = AllocationFailure::none;
}

extern "C" int rtx_vmm_failure() noexcept {
    return static_cast<int>(allocation_failure);
}

extern "C" void* rtx_vmm_alloc(size_t size, int device, CUstream) noexcept {
    rtx_vmm_clear_failure();
    CUmemAllocationProp requested{};
    requested.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    requested.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    requested.location.id = device;
    requested.allocFlags.compressionType = CU_MEM_ALLOCATION_COMP_GENERIC;

    size_t granularity = 0;
    if (!checked(cuMemGetAllocationGranularity(
                     &granularity, &requested, CU_MEM_ALLOC_GRANULARITY_MINIMUM),
                 "cuMemGetAllocationGranularity", device, true) ||
        size == 0 || granularity == 0 ||
        size > std::numeric_limits<size_t>::max() - (granularity - 1)) {
        return nullptr;
    }
    const size_t bytes = ((size + granularity - 1) / granularity) * granularity;
    PendingMapping pending{device, bytes};

    if (!checked(cuMemCreate(&pending.handle, bytes, &requested, 0), "cuMemCreate", device, true)) {
        return nullptr;
    }
    pending.has_handle = true;
    CUmemAllocationProp actual{};
    if (!checked(cuMemGetAllocationPropertiesFromHandle(&actual, pending.handle),
                 "cuMemGetAllocationPropertiesFromHandle", device, true)) {
        return nullptr;
    }
    if (actual.allocFlags.compressionType != CU_MEM_ALLOCATION_COMP_GENERIC) {
        allocation_failure = AllocationFailure::not_supported;
        return nullptr;
    }

    if (!checked(cuMemAddressReserve(&pending.address, bytes, granularity, 0, 0),
                 "cuMemAddressReserve", device, true)) {
        return nullptr;
    }
    pending.reserved = true;
    if (!checked(cuMemMap(pending.address, bytes, 0, pending.handle, 0), "cuMemMap", device, true)) {
        return nullptr;
    }
    pending.mapped = true;
    CUmemAccessDesc access{};
    access.location = requested.location;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (!checked(cuMemSetAccess(pending.address, bytes, &access, 1), "cuMemSetAccess", device, true) ||
        !checked(cuMemRelease(pending.handle), "cuMemRelease", device, true)) {
        return nullptr;
    }
    pending.has_handle = false;

    try {
        std::lock_guard<std::mutex> lock(mappings_mutex);
        if (!mappings.emplace(pending.address, Mapping{bytes, device}).second) {
            std::fprintf(stderr, "compressed VMM cuda:%d: duplicate mapping address\n", device);
            return nullptr;
        }
    } catch (...) {
        allocation_failure = AllocationFailure::out_of_memory;
        return nullptr;
    }

    const auto result = pending.address;
    pending.reserved = false;
    pending.mapped = false;
    return reinterpret_cast<void*>(result);
}

// The C++ Torch allocator ABI supplies a device argument before the stream.
extern "C" void rtx_vmm_free(void* ptr, size_t, int device, CUstream) noexcept {
    if (!ptr) {
        return;
    }
    const auto address = reinterpret_cast<CUdeviceptr>(ptr);
    std::lock_guard<std::mutex> lock(mappings_mutex);
    const auto it = mappings.find(address);
    if (it == mappings.end() || it->second.device != device) {
        std::fprintf(stderr, "compressed VMM cuda:%d: unknown segment on release\n", device);
        return;
    }

    const size_t bytes = it->second.bytes;
    if (!checked(cuMemUnmap(address, bytes), "cuMemUnmap", device) ||
        !checked(cuMemAddressFree(address, bytes), "cuMemAddressFree", device)) {
        return;
    }
    mappings.erase(it);
}

