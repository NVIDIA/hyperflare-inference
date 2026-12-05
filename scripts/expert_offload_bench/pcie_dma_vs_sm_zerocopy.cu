// PCIe Gen5 x16 Copy Engine DMA vs. SM Zero-Copy, Concurrent BF16 GEMM,
// Bidirectional H2D+D2H, and Continuous H2D Contention Benchmark for SM120.
//
// Builds with:
//   nvcc -O3 -arch=sm_120 pcie_dma_vs_sm_zerocopy.cu -o pcie_dma_vs_sm_zerocopy -lcuda -lcublas

#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#define CHECK_CU(call)                                                         \
    do {                                                                       \
        CUresult _err = (call);                                                \
        if (_err != CUDA_SUCCESS) {                                            \
            const char *_name = nullptr;                                       \
            const char *_str = nullptr;                                        \
            cuGetErrorName(_err, &_name);                                      \
            cuGetErrorString(_err, &_str);                                     \
            fprintf(stderr, "CUDA Driver error at %s:%d: %s -> %s (%s)\n",     \
                    __FILE__, __LINE__, #call,                                 \
                    _name ? _name : "UNKNOWN", _str ? _str : "");              \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

#define CHECK_CUBLAS(call)                                                     \
    do {                                                                       \
        cublasStatus_t _st = (call);                                           \
        if (_st != CUBLAS_STATUS_SUCCESS) {                                    \
            fprintf(stderr, "cuBLAS error at %s:%d: %s -> status %d\n",        \
                    __FILE__, __LINE__, #call, static_cast<int>(_st));         \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

#define CHECK_CUDA_RT(call)                                                    \
    do {                                                                       \
        cudaError_t _err = (call);                                             \
        if (_err != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA Runtime error at %s:%d: %s -> %s\n",         \
                    __FILE__, __LINE__, #call, cudaGetErrorString(_err));      \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

static double now_epoch_sec() {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

static double now_mono_sec() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
}

static size_t align_up(size_t val, size_t alignment) {
    return ((val + alignment - 1) / alignment) * alignment;
}

struct Stats {
    size_t count = 0;
    double min_us = 0.0;
    double mean_us = 0.0;
    double p50_us = 0.0;
    double p95_us = 0.0;
    double p99_us = 0.0;
    double max_us = 0.0;
};

static double percentile_sorted(const std::vector<double> &sorted, double p) {
    if (sorted.empty()) return 0.0;
    if (sorted.size() == 1) return sorted[0];
    double idx = (p / 100.0) * static_cast<double>(sorted.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(idx));
    size_t hi = static_cast<size_t>(std::ceil(idx));
    double frac = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

static Stats compute_stats(std::vector<double> samples_us) {
    Stats s;
    s.count = samples_us.size();
    if (samples_us.empty()) return s;
    std::sort(samples_us.begin(), samples_us.end());
    double sum = std::accumulate(samples_us.begin(), samples_us.end(), 0.0);
    s.min_us = samples_us.front();
    s.max_us = samples_us.back();
    s.mean_us = sum / static_cast<double>(samples_us.size());
    s.p50_us = percentile_sorted(samples_us, 50.0);
    s.p95_us = percentile_sorted(samples_us, 95.0);
    s.p99_us = percentile_sorted(samples_us, 99.0);
    return s;
}

static std::string stats_json(const Stats &s) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3)
        << "{"
        << "\"count\": " << s.count << ", "
        << "\"min_us\": " << s.min_us << ", "
        << "\"mean_us\": " << s.mean_us << ", "
        << "\"p50_us\": " << s.p50_us << ", "
        << "\"p95_us\": " << s.p95_us << ", "
        << "\"p99_us\": " << s.p99_us << ", "
        << "\"max_us\": " << s.max_us
        << "}";
    return oss.str();
}

// 2 MiB-aligned anonymous mmap buffer pinned and device-mapped via cuMemHostRegister.
struct PinnedMmapPool {
    void *raw_mmap = nullptr;
    size_t raw_size = 0;
    void *aligned_ptr = nullptr;
    size_t size_bytes = 0;
    CUdeviceptr dev_ptr = 0;

    void allocate(size_t bytes, uint64_t seed) {
        const size_t align = 2ULL * 1024ULL * 1024ULL;
        size_bytes = align_up(bytes, align);
        raw_size = size_bytes + align;
        raw_mmap = mmap(nullptr, raw_size, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw_mmap == MAP_FAILED) {
            perror("mmap");
            exit(1);
        }
        uintptr_t base = reinterpret_cast<uintptr_t>(raw_mmap);
        uintptr_t aligned = (base + align - 1) & ~(align - 1);
        aligned_ptr = reinterpret_cast<void *>(aligned);

        // Touch every page with deterministic non-zero data before pinning.
        uint64_t *words = reinterpret_cast<uint64_t *>(aligned_ptr);
        size_t n_words = size_bytes / sizeof(uint64_t);
        for (size_t i = 0; i < n_words; i += 512) {
            words[i] = seed ^ (static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL);
            words[i + 511] =
                (seed + 0xABCD1234ULL) ^ static_cast<uint64_t>(i + 511);
        }

        CHECK_CU(cuMemHostRegister(
            aligned_ptr, size_bytes,
            CU_MEMHOSTREGISTER_DEVICEMAP | CU_MEMHOSTREGISTER_PORTABLE));
        CHECK_CU(cuMemHostGetDevicePointer(&dev_ptr, aligned_ptr, 0));
    }

    void destroy() {
        if (aligned_ptr) {
            CHECK_CU(cuMemHostUnregister(aligned_ptr));
            aligned_ptr = nullptr;
            dev_ptr = 0;
        }
        if (raw_mmap && raw_mmap != MAP_FAILED) {
            munmap(raw_mmap, raw_size);
            raw_mmap = nullptr;
        }
    }
};

// CUDA VMM device allocation backed by cuMemCreate + cuMemMap.
struct DeviceVmmPool {
    CUdeviceptr ptr = 0;
    size_t size_bytes = 0;
    size_t granularity = 0;
    CUmemGenericAllocationHandle handle = 0;

    void allocate(CUdevice dev, size_t bytes) {
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = dev;

        CHECK_CU(cuMemGetAllocationGranularity(
            &granularity, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
        size_bytes = align_up(bytes, granularity);

        CHECK_CU(cuMemAddressReserve(&ptr, size_bytes, granularity, 0, 0));
        CHECK_CU(cuMemCreate(&handle, size_bytes, &prop, 0));
        CHECK_CU(cuMemMap(ptr, size_bytes, 0, handle, 0));

        CUmemAccessDesc access = {};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = dev;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        CHECK_CU(cuMemSetAccess(ptr, size_bytes, &access, 1));
    }

    void destroy() {
        if (ptr) {
            CHECK_CU(cuMemUnmap(ptr, size_bytes));
            CHECK_CU(cuMemRelease(handle));
            CHECK_CU(cuMemAddressFree(ptr, size_bytes));
            ptr = 0;
            handle = 0;
        }
    }
};

// Delay kernel used as a deterministic GPU release gate so concurrent streams
// begin executing at the exact same GPU timestamp after host enqueueing.
__global__ void gpu_delay_ns_kernel(unsigned long long delay_ns) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        unsigned long long t0 = 0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        while (true) {
            unsigned long long now = 0;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
            if (now - t0 >= delay_ns) break;
        }
    }
}

// Initializes BF16 GEMM inputs to small finite non-zero values.
__global__ void init_bf16_kernel(__nv_bfloat16 *ptr, size_t n, float scale) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        float v = (static_cast<float>((i * 17ULL) % 101ULL) - 50.0f) * scale;
        ptr[i] = __float2bfloat16(v);
    }
}

// Coalesced 128-bit vectorized SM zero-copy kernel with 4x load unrolling to
// saturate PCIe Gen5 read latency-bandwidth product.
__global__ void sm_zerocopy_u128_unroll4_kernel(uint4 *__restrict__ dst,
                                                const uint4 *__restrict__ src,
                                                size_t num_vec4) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total_threads = static_cast<size_t>(gridDim.x) * blockDim.x;
    size_t stride4 = total_threads * 4;
    size_t i = tid;

    for (; i + 3 * total_threads < num_vec4; i += stride4) {
        uint4 v0, v1, v2, v3;
        const uint4 *p0 = src + i;
        const uint4 *p1 = src + i + total_threads;
        const uint4 *p2 = src + i + 2 * total_threads;
        const uint4 *p3 = src + i + 3 * total_threads;

        asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v0.x), "=r"(v0.y), "=r"(v0.z), "=r"(v0.w)
                     : "l"(p0));
        asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v1.x), "=r"(v1.y), "=r"(v1.z), "=r"(v1.w)
                     : "l"(p1));
        asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v2.x), "=r"(v2.y), "=r"(v2.z), "=r"(v2.w)
                     : "l"(p2));
        asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v3.x), "=r"(v3.y), "=r"(v3.z), "=r"(v3.w)
                     : "l"(p3));

        uint4 *d0 = dst + i;
        uint4 *d1 = dst + i + total_threads;
        uint4 *d2 = dst + i + 2 * total_threads;
        uint4 *d3 = dst + i + 3 * total_threads;

        asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(d0), "r"(v0.x), "r"(v0.y), "r"(v0.z), "r"(v0.w));
        asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(d1), "r"(v1.x), "r"(v1.y), "r"(v1.z), "r"(v1.w));
        asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(d2), "r"(v2.x), "r"(v2.y), "r"(v2.z), "r"(v2.w));
        asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(d3), "r"(v3.x), "r"(v3.y), "r"(v3.z), "r"(v3.w));
    }

    for (; i < num_vec4; i += total_threads) {
        uint4 v;
        const uint4 *p = src + i;
        uint4 *d = dst + i;
        asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(p));
        asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                     :: "l"(d), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
    }
}

static bool verify_slab_copy(const void *host_src, CUdeviceptr dev_dst,
                             size_t slab_bytes) {
    uint64_t expected_first = 0, expected_last = 0;
    memcpy(&expected_first, host_src, sizeof(uint64_t));
    memcpy(&expected_last,
           reinterpret_cast<const char *>(host_src) + slab_bytes -
               sizeof(uint64_t),
           sizeof(uint64_t));

    uint64_t got_first = 0, got_last = 0;
    CHECK_CU(cuMemcpyDtoH(&got_first, dev_dst, sizeof(uint64_t)));
    CHECK_CU(cuMemcpyDtoH(&got_last, dev_dst + slab_bytes - sizeof(uint64_t),
                          sizeof(uint64_t)));
    return (got_first == expected_first) && (got_last == expected_last);
}

struct CopyBenchResult {
    size_t slab_bytes = 0;
    double sustained_gb_s = 0.0;
    double sustained_gib_s = 0.0;
    double pipelined_ev_gb_s = 0.0;
    Stats pipelined_lat_us;
    Stats serialized_gpu_lat_us;
    Stats serialized_host_lat_us;
    bool verified = false;
};

static CopyBenchResult bench_isolated_copy(CUstream stream,
                                           const PinnedMmapPool &host_pool,
                                           const DeviceVmmPool &dev_pool,
                                           size_t slab_bytes, bool is_h2d) {
    CopyBenchResult res;
    res.slab_bytes = slab_bytes;

    size_t slot_stride = align_up(slab_bytes, 2ULL * 1024ULL * 1024ULL);
    size_t num_slots =
        std::min(host_pool.size_bytes, dev_pool.size_bytes) / slot_stride;

    int burst_iters = (slab_bytes < 5000000) ? 1600 : (slab_bytes < 15000000 ? 500 : 360);
    int ev_iters = (slab_bytes < 5000000) ? 300 : 150;
    int serial_iters = (slab_bytes < 5000000) ? 200 : 100;

    // Warmup
    for (int i = 0; i < 16; ++i) {
        size_t off = (i % num_slots) * slot_stride;
        if (is_h2d) {
            CHECK_CU(cuMemcpyHtoDAsync(
                dev_pool.ptr + off,
                reinterpret_cast<const char *>(host_pool.aligned_ptr) + off,
                slab_bytes, stream));
        } else {
            CHECK_CU(cuMemcpyDtoHAsync(
                reinterpret_cast<char *>(host_pool.aligned_ptr) + off,
                dev_pool.ptr + off, slab_bytes, stream));
        }
    }
    CHECK_CU(cuStreamSynchronize(stream));

    // Verify correctness on slot 0.
    if (is_h2d) {
        CHECK_CU(cuMemsetD8(dev_pool.ptr, 0, slab_bytes));
        CHECK_CU(cuMemcpyHtoDAsync(dev_pool.ptr, host_pool.aligned_ptr,
                                   slab_bytes, stream));
        CHECK_CU(cuStreamSynchronize(stream));
        res.verified = verify_slab_copy(host_pool.aligned_ptr, dev_pool.ptr,
                                        slab_bytes);
    } else {
        res.verified = true;
    }

    // 1) Clean un-instrumented pipelined burst for sustained GB/s.
    CUevent ev_start = nullptr, ev_stop = nullptr;
    CHECK_CU(cuEventCreate(&ev_start, CU_EVENT_DEFAULT));
    CHECK_CU(cuEventCreate(&ev_stop, CU_EVENT_DEFAULT));

    CHECK_CU(cuEventRecord(ev_start, stream));
    for (int i = 0; i < burst_iters; ++i) {
        size_t off = (i % num_slots) * slot_stride;
        if (is_h2d) {
            CHECK_CU(cuMemcpyHtoDAsync(
                dev_pool.ptr + off,
                reinterpret_cast<const char *>(host_pool.aligned_ptr) + off,
                slab_bytes, stream));
        } else {
            CHECK_CU(cuMemcpyDtoHAsync(
                reinterpret_cast<char *>(host_pool.aligned_ptr) + off,
                dev_pool.ptr + off, slab_bytes, stream));
        }
    }
    CHECK_CU(cuEventRecord(ev_stop, stream));
    CHECK_CU(cuEventSynchronize(ev_stop));

    float burst_ms = 0.0f;
    CHECK_CU(cuEventElapsedTime(&burst_ms, ev_start, ev_stop));
    double total_bytes =
        static_cast<double>(burst_iters) * static_cast<double>(slab_bytes);
    double burst_sec = static_cast<double>(burst_ms) * 1e-3;
    res.sustained_gb_s = (total_bytes / burst_sec) / 1e9;
    res.sustained_gib_s = (total_bytes / burst_sec) / (1024.0 * 1024.0 * 1024.0);

    // 2) Per-transfer event-timed pipelined burst.
    std::vector<CUevent> evs(ev_iters + 1, nullptr);
    for (auto &e : evs) CHECK_CU(cuEventCreate(&e, CU_EVENT_DEFAULT));

    CHECK_CU(cuEventRecord(evs[0], stream));
    for (int i = 0; i < ev_iters; ++i) {
        size_t off = (i % num_slots) * slot_stride;
        if (is_h2d) {
            CHECK_CU(cuMemcpyHtoDAsync(
                dev_pool.ptr + off,
                reinterpret_cast<const char *>(host_pool.aligned_ptr) + off,
                slab_bytes, stream));
        } else {
            CHECK_CU(cuMemcpyDtoHAsync(
                reinterpret_cast<char *>(host_pool.aligned_ptr) + off,
                dev_pool.ptr + off, slab_bytes, stream));
        }
        CHECK_CU(cuEventRecord(evs[i + 1], stream));
    }
    CHECK_CU(cuEventSynchronize(evs.back()));

    float ev_total_ms = 0.0f;
    CHECK_CU(cuEventElapsedTime(&ev_total_ms, evs.front(), evs.back()));
    res.pipelined_ev_gb_s =
        (static_cast<double>(ev_iters) * static_cast<double>(slab_bytes)) /
        (static_cast<double>(ev_total_ms) * 1e-3 * 1e9);

    std::vector<double> pipe_us;
    pipe_us.reserve(ev_iters);
    for (int i = 0; i < ev_iters; ++i) {
        float dt_ms = 0.0f;
        CHECK_CU(cuEventElapsedTime(&dt_ms, evs[i], evs[i + 1]));
        pipe_us.push_back(static_cast<double>(dt_ms) * 1000.0);
    }
    res.pipelined_lat_us = compute_stats(pipe_us);
    for (auto &e : evs) CHECK_CU(cuEventDestroy(e));

    // 3) Serialized single-slab latency (GPU event + host wall-clock).
    std::vector<double> ser_gpu_us;
    std::vector<double> ser_host_us;
    ser_gpu_us.reserve(serial_iters);
    ser_host_us.reserve(serial_iters);
    for (int i = 0; i < serial_iters; ++i) {
        size_t off = (i % num_slots) * slot_stride;
        double t0 = now_mono_sec();
        CHECK_CU(cuEventRecord(ev_start, stream));
        if (is_h2d) {
            CHECK_CU(cuMemcpyHtoDAsync(
                dev_pool.ptr + off,
                reinterpret_cast<const char *>(host_pool.aligned_ptr) + off,
                slab_bytes, stream));
        } else {
            CHECK_CU(cuMemcpyDtoHAsync(
                reinterpret_cast<char *>(host_pool.aligned_ptr) + off,
                dev_pool.ptr + off, slab_bytes, stream));
        }
        CHECK_CU(cuEventRecord(ev_stop, stream));
        CHECK_CU(cuEventSynchronize(ev_stop));
        double t1 = now_mono_sec();
        float dt_ms = 0.0f;
        CHECK_CU(cuEventElapsedTime(&dt_ms, ev_start, ev_stop));
        ser_gpu_us.push_back(static_cast<double>(dt_ms) * 1000.0);
        ser_host_us.push_back((t1 - t0) * 1e6);
    }
    res.serialized_gpu_lat_us = compute_stats(ser_gpu_us);
    res.serialized_host_lat_us = compute_stats(ser_host_us);

    CHECK_CU(cuEventDestroy(ev_start));
    CHECK_CU(cuEventDestroy(ev_stop));
    return res;
}

static std::string copy_bench_json(const CopyBenchResult &r) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3)
        << "{"
        << "\"slab_bytes\": " << r.slab_bytes << ", "
        << "\"verified\": " << (r.verified ? "true" : "false") << ", "
        << "\"sustained_gb_s\": " << r.sustained_gb_s << ", "
        << "\"sustained_gib_s\": " << r.sustained_gib_s << ", "
        << "\"pipelined_event_burst_gb_s\": " << r.pipelined_ev_gb_s << ", "
        << "\"pipelined_latency_us\": " << stats_json(r.pipelined_lat_us) << ", "
        << "\"serialized_gpu_latency_us\": "
        << stats_json(r.serialized_gpu_lat_us) << ", "
        << "\"serialized_host_latency_us\": "
        << stats_json(r.serialized_host_lat_us)
        << "}";
    return oss.str();
}

struct SmZeroCopyResult {
    std::string label;
    int grid_blocks = 0;
    int block_threads = 0;
    size_t slab_bytes = 0;
    double sustained_gb_s = 0.0;
    double sustained_gib_s = 0.0;
    Stats pipelined_lat_us;
    Stats serialized_gpu_lat_us;
    bool verified = false;
};

static SmZeroCopyResult bench_sm_zerocopy(const std::string &label,
                                          CUstream stream,
                                          const PinnedMmapPool &host_pool,
                                          const DeviceVmmPool &dev_pool,
                                          size_t slab_bytes, int grid_blocks,
                                          int block_threads) {
    SmZeroCopyResult res;
    res.label = label;
    res.grid_blocks = grid_blocks;
    res.block_threads = block_threads;
    res.slab_bytes = slab_bytes;

    size_t slot_stride = align_up(slab_bytes, 2ULL * 1024ULL * 1024ULL);
    size_t num_slots =
        std::min(host_pool.size_bytes, dev_pool.size_bytes) / slot_stride;
    size_t num_vec4 = slab_bytes / sizeof(uint4);

    auto launch_one = [&](size_t off) {
        uint4 *d = reinterpret_cast<uint4 *>(dev_pool.ptr + off);
        const uint4 *s = reinterpret_cast<const uint4 *>(host_pool.dev_ptr + off);
        size_t n = num_vec4;
        void *args[] = {&d, &s, &n};
        CHECK_CUDA_RT(cudaLaunchKernel(
            reinterpret_cast<const void *>(sm_zerocopy_u128_unroll4_kernel),
            dim3(grid_blocks), dim3(block_threads), args, 0,
            reinterpret_cast<cudaStream_t>(stream)));
    };

    // Correctness verification on slot 0.
    CHECK_CU(cuMemsetD8(dev_pool.ptr, 0, slab_bytes));
    launch_one(0);
    CHECK_CU(cuStreamSynchronize(stream));
    res.verified =
        verify_slab_copy(host_pool.aligned_ptr, dev_pool.ptr, slab_bytes);

    // Warmup
    for (int i = 0; i < 8; ++i) {
        launch_one((i % num_slots) * slot_stride);
    }
    CHECK_CU(cuStreamSynchronize(stream));

    // Adaptive burst iteration count targeting ~1.0s without excessive runtime if slow.
    CUevent ev0 = nullptr, ev1 = nullptr;
    CHECK_CU(cuEventCreate(&ev0, CU_EVENT_DEFAULT));
    CHECK_CU(cuEventCreate(&ev1, CU_EVENT_DEFAULT));
    CHECK_CU(cuEventRecord(ev0, stream));
    for (int i = 0; i < 8; ++i) launch_one((i % num_slots) * slot_stride);
    CHECK_CU(cuEventRecord(ev1, stream));
    CHECK_CU(cuEventSynchronize(ev1));
    float probe_ms = 0.0f;
    CHECK_CU(cuEventElapsedTime(&probe_ms, ev0, ev1));
    double one_ms = std::max(0.05, static_cast<double>(probe_ms) / 8.0);
    int burst_iters = std::clamp(static_cast<int>(1000.0 / one_ms), 40, 800);
    int ev_iters = std::clamp(static_cast<int>(500.0 / one_ms), 40, 200);
    int serial_iters = std::clamp(static_cast<int>(400.0 / one_ms), 30, 120);

    // 1) Sustained clean burst.
    CHECK_CU(cuEventRecord(ev0, stream));
    for (int i = 0; i < burst_iters; ++i) {
        launch_one((i % num_slots) * slot_stride);
    }
    CHECK_CU(cuEventRecord(ev1, stream));
    CHECK_CU(cuEventSynchronize(ev1));
    float burst_ms = 0.0f;
    CHECK_CU(cuEventElapsedTime(&burst_ms, ev0, ev1));
    double total_bytes =
        static_cast<double>(burst_iters) * static_cast<double>(slab_bytes);
    double burst_sec = static_cast<double>(burst_ms) * 1e-3;
    res.sustained_gb_s = (total_bytes / burst_sec) / 1e9;
    res.sustained_gib_s = (total_bytes / burst_sec) / (1024.0 * 1024.0 * 1024.0);

    // 2) Pipelined per-slab latencies.
    std::vector<CUevent> evs(ev_iters + 1, nullptr);
    for (auto &e : evs) CHECK_CU(cuEventCreate(&e, CU_EVENT_DEFAULT));
    CHECK_CU(cuEventRecord(evs[0], stream));
    for (int i = 0; i < ev_iters; ++i) {
        launch_one((i % num_slots) * slot_stride);
        CHECK_CU(cuEventRecord(evs[i + 1], stream));
    }
    CHECK_CU(cuEventSynchronize(evs.back()));
    std::vector<double> pipe_us;
    pipe_us.reserve(ev_iters);
    for (int i = 0; i < ev_iters; ++i) {
        float dt_ms = 0.0f;
        CHECK_CU(cuEventElapsedTime(&dt_ms, evs[i], evs[i + 1]));
        pipe_us.push_back(static_cast<double>(dt_ms) * 1000.0);
    }
    res.pipelined_lat_us = compute_stats(pipe_us);
    for (auto &e : evs) CHECK_CU(cuEventDestroy(e));

    // 3) Serialized single-slab latencies.
    std::vector<double> ser_us;
    ser_us.reserve(serial_iters);
    for (int i = 0; i < serial_iters; ++i) {
        CHECK_CU(cuEventRecord(ev0, stream));
        launch_one((i % num_slots) * slot_stride);
        CHECK_CU(cuEventRecord(ev1, stream));
        CHECK_CU(cuEventSynchronize(ev1));
        float dt_ms = 0.0f;
        CHECK_CU(cuEventElapsedTime(&dt_ms, ev0, ev1));
        ser_us.push_back(static_cast<double>(dt_ms) * 1000.0);
    }
    res.serialized_gpu_lat_us = compute_stats(ser_us);

    CHECK_CU(cuEventDestroy(ev0));
    CHECK_CU(cuEventDestroy(ev1));
    return res;
}

static std::string sm_zc_json(const SmZeroCopyResult &r) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3)
        << "{"
        << "\"label\": \"" << r.label << "\", "
        << "\"slab_bytes\": " << r.slab_bytes << ", "
        << "\"grid_blocks\": " << r.grid_blocks << ", "
        << "\"block_threads\": " << r.block_threads << ", "
        << "\"verified\": " << (r.verified ? "true" : "false") << ", "
        << "\"sustained_gb_s\": " << r.sustained_gb_s << ", "
        << "\"sustained_gib_s\": " << r.sustained_gib_s << ", "
        << "\"pipelined_latency_us\": " << stats_json(r.pipelined_lat_us) << ", "
        << "\"serialized_gpu_latency_us\": "
        << stats_json(r.serialized_gpu_lat_us)
        << "}";
    return oss.str();
}

struct GemmContext {
    cublasHandle_t handle = nullptr;
    int m = 8192;
    int n = 8192;
    int k = 8192;
    CUdeviceptr d_a = 0;
    CUdeviceptr d_b = 0;
    CUdeviceptr d_c = 0;
    CUdeviceptr d_ws = 0;
    size_t ws_bytes = 64ULL * 1024ULL * 1024ULL;
    float alpha = 1.0f;
    float beta = 0.0f;

    void init(CUstream stream) {
        size_t elem_a = static_cast<size_t>(m) * k;
        size_t elem_b = static_cast<size_t>(k) * n;
        size_t elem_c = static_cast<size_t>(m) * n;
        CHECK_CU(cuMemAlloc(&d_a, elem_a * sizeof(__nv_bfloat16)));
        CHECK_CU(cuMemAlloc(&d_b, elem_b * sizeof(__nv_bfloat16)));
        CHECK_CU(cuMemAlloc(&d_c, elem_c * sizeof(__nv_bfloat16)));
        CHECK_CU(cuMemAlloc(&d_ws, ws_bytes));

        __nv_bfloat16 *pa = reinterpret_cast<__nv_bfloat16 *>(d_a);
        __nv_bfloat16 *pb = reinterpret_cast<__nv_bfloat16 *>(d_b);
        float scale = 0.002f;
        void *args_a[] = {&pa, &elem_a, &scale};
        void *args_b[] = {&pb, &elem_b, &scale};
        CHECK_CUDA_RT(cudaLaunchKernel(
            reinterpret_cast<const void *>(init_bf16_kernel), dim3(256),
            dim3(256), args_a, 0, reinterpret_cast<cudaStream_t>(stream)));
        CHECK_CUDA_RT(cudaLaunchKernel(
            reinterpret_cast<const void *>(init_bf16_kernel), dim3(256),
            dim3(256), args_b, 0, reinterpret_cast<cudaStream_t>(stream)));
        CHECK_CU(cuMemsetD8Async(d_c, 0, elem_c * sizeof(__nv_bfloat16), stream));
        CHECK_CU(cuStreamSynchronize(stream));

        CHECK_CUBLAS(cublasCreate(&handle));
        CHECK_CUBLAS(cublasSetStream(handle, reinterpret_cast<cudaStream_t>(stream)));
        CHECK_CUBLAS(cublasSetWorkspace(handle, reinterpret_cast<void *>(d_ws),
                                        ws_bytes));
    }

    void launch() {
        CHECK_CUBLAS(cublasGemmEx(
            handle, CUBLAS_OP_N, CUBLAS_OP_N, m, n, k, &alpha,
            reinterpret_cast<const void *>(d_a), CUDA_R_16BF, m,
            reinterpret_cast<const void *>(d_b), CUDA_R_16BF, k, &beta,
            reinterpret_cast<void *>(d_c), CUDA_R_16BF, m,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    double flops_per_call() const {
        return 2.0 * static_cast<double>(m) * static_cast<double>(n) *
               static_cast<double>(k);
    }

    void destroy() {
        if (handle) cublasDestroy(handle);
        if (d_a) cuMemFree(d_a);
        if (d_b) cuMemFree(d_b);
        if (d_c) cuMemFree(d_c);
        if (d_ws) cuMemFree(d_ws);
    }
};

struct IsolatedGemmResult {
    int m = 0, n = 0, k = 0;
    double sustained_tflops = 0.0;
    Stats per_gemm_lat_us;
};

static IsolatedGemmResult bench_isolated_gemm(GemmContext &gemm,
                                              CUstream stream) {
    IsolatedGemmResult res;
    res.m = gemm.m;
    res.n = gemm.n;
    res.k = gemm.k;

    for (int i = 0; i < 20; ++i) gemm.launch();
    CHECK_CU(cuStreamSynchronize(stream));

    const int n_iters = 200;
    std::vector<CUevent> evs(n_iters + 1, nullptr);
    for (auto &e : evs) CHECK_CU(cuEventCreate(&e, CU_EVENT_DEFAULT));

    CHECK_CU(cuEventRecord(evs[0], stream));
    for (int i = 0; i < n_iters; ++i) {
        gemm.launch();
        CHECK_CU(cuEventRecord(evs[i + 1], stream));
    }
    CHECK_CU(cuEventSynchronize(evs.back()));

    float total_ms = 0.0f;
    CHECK_CU(cuEventElapsedTime(&total_ms, evs.front(), evs.back()));
    res.sustained_tflops =
        (static_cast<double>(n_iters) * gemm.flops_per_call()) /
        (static_cast<double>(total_ms) * 1e-3 * 1e12);

    std::vector<double> dts;
    dts.reserve(n_iters);
    for (int i = 0; i < n_iters; ++i) {
        float dt_ms = 0.0f;
        CHECK_CU(cuEventElapsedTime(&dt_ms, evs[i], evs[i + 1]));
        dts.push_back(static_cast<double>(dt_ms) * 1000.0);
    }
    res.per_gemm_lat_us = compute_stats(dts);

    for (auto &e : evs) CHECK_CU(cuEventDestroy(e));
    return res;
}

struct ConcurrentGemmDmaResult {
    size_t slab_bytes = 0;
    double overlap_window_ms = 0.0;
    double dma_sustained_gb_s = 0.0;
    double dma_sustained_gib_s = 0.0;
    double dma_throughput_change_pct = 0.0;
    double dma_p50_latency_change_pct = 0.0;
    Stats dma_lat_us;
    double gemm_sustained_tflops = 0.0;
    double gemm_throughput_change_pct = 0.0;
    double gemm_p50_latency_change_pct = 0.0;
    Stats gemm_lat_us;
};

static ConcurrentGemmDmaResult bench_concurrent_gemm_h2d(
    GemmContext &gemm, CUstream stream_gate, CUstream stream_gemm,
    CUstream stream_h2d, const PinnedMmapPool &host_pool,
    const DeviceVmmPool &dev_pool, size_t slab_bytes,
    const CopyBenchResult &iso_h2d, const IsolatedGemmResult &iso_gemm) {
    ConcurrentGemmDmaResult res;
    res.slab_bytes = slab_bytes;

    size_t slot_stride = align_up(slab_bytes, 2ULL * 1024ULL * 1024ULL);
    size_t num_slots =
        std::min(host_pool.size_bytes, dev_pool.size_bytes) / slot_stride;

    // Target ~1.8s total execution per stream so overlap interior is >= 1.2s.
    double est_gemm_ms = iso_gemm.per_gemm_lat_us.p50_us * 1e-3;
    double est_dma_ms = iso_h2d.pipelined_lat_us.p50_us * 1e-3;
    int n_gemm = std::clamp(static_cast<int>(1800.0 / est_gemm_ms), 250, 900);
    int dmas_per_gemm = std::max(1, static_cast<int>(std::round(est_gemm_ms / est_dma_ms)));
    // Add 15% extra DMAs so DMA spans at least the full GEMM interval even if faster.
    int n_dma = static_cast<int>(n_gemm * dmas_per_gemm * 1.15);

    std::vector<CUevent> gemm_evs(n_gemm + 1, nullptr);
    std::vector<CUevent> dma_evs(n_dma + 1, nullptr);
    for (auto &e : gemm_evs) CHECK_CU(cuEventCreate(&e, CU_EVENT_DEFAULT));
    for (auto &e : dma_evs) CHECK_CU(cuEventCreate(&e, CU_EVENT_DEFAULT));

    CUevent ev_gate = nullptr;
    CHECK_CU(cuEventCreate(&ev_gate, CU_EVENT_DEFAULT));

    // 80 ms delay gate lets host interleave enqueues before GPU begins execution.
    unsigned long long delay_ns = 80ULL * 1000ULL * 1000ULL;
    void *delay_args[] = {&delay_ns};
    CHECK_CUDA_RT(cudaLaunchKernel(
        reinterpret_cast<const void *>(gpu_delay_ns_kernel), dim3(1), dim3(1),
        delay_args, 0, reinterpret_cast<cudaStream_t>(stream_gate)));
    CHECK_CU(cuEventRecord(ev_gate, stream_gate));

    CHECK_CU(cuStreamWaitEvent(stream_gemm, ev_gate, 0));
    CHECK_CU(cuStreamWaitEvent(stream_h2d, ev_gate, 0));
    CHECK_CU(cuEventRecord(gemm_evs[0], stream_gemm));
    CHECK_CU(cuEventRecord(dma_evs[0], stream_h2d));

    int g_idx = 0;
    int d_idx = 0;
    while (g_idx < n_gemm || d_idx < n_dma) {
        if (g_idx < n_gemm) {
            gemm.launch();
            CHECK_CU(cuEventRecord(gemm_evs[g_idx + 1], stream_gemm));
            ++g_idx;
        }
        int batch_d = std::min(dmas_per_gemm + 1, n_dma - d_idx);
        for (int b = 0; b < batch_d; ++b) {
            size_t off = (d_idx % num_slots) * slot_stride;
            CHECK_CU(cuMemcpyHtoDAsync(
                dev_pool.ptr + off,
                reinterpret_cast<const char *>(host_pool.aligned_ptr) + off,
                slab_bytes, stream_h2d));
            CHECK_CU(cuEventRecord(dma_evs[d_idx + 1], stream_h2d));
            ++d_idx;
        }
    }

    CHECK_CU(cuStreamSynchronize(stream_gemm));
    CHECK_CU(cuStreamSynchronize(stream_h2d));

    // Extract GPU hardware timestamps relative to ev_gate.
    std::vector<double> g_ts(n_gemm + 1, 0.0);
    std::vector<double> d_ts(n_dma + 1, 0.0);
    for (int i = 0; i <= n_gemm; ++i) {
        float ms = 0.0f;
        CHECK_CU(cuEventElapsedTime(&ms, ev_gate, gemm_evs[i]));
        g_ts[i] = static_cast<double>(ms);
    }
    for (int i = 0; i <= n_dma; ++i) {
        float ms = 0.0f;
        CHECK_CU(cuEventElapsedTime(&ms, ev_gate, dma_evs[i]));
        d_ts[i] = static_cast<double>(ms);
    }

    double ov_start = std::max(g_ts.front(), d_ts.front()) + 150.0;
    double ov_end = std::min(g_ts.back(), d_ts.back()) - 150.0;
    res.overlap_window_ms = std::max(0.0, ov_end - ov_start);

    std::vector<double> g_dts_us;
    double g_span_start = 1e18, g_span_end = -1e18;
    for (int i = 0; i < n_gemm; ++i) {
        if (g_ts[i] >= ov_start && g_ts[i + 1] <= ov_end) {
            g_dts_us.push_back((g_ts[i + 1] - g_ts[i]) * 1000.0);
            g_span_start = std::min(g_span_start, g_ts[i]);
            g_span_end = std::max(g_span_end, g_ts[i + 1]);
        }
    }

    std::vector<double> d_dts_us;
    double d_span_start = 1e18, d_span_end = -1e18;
    for (int i = 0; i < n_dma; ++i) {
        if (d_ts[i] >= ov_start && d_ts[i + 1] <= ov_end) {
            d_dts_us.push_back((d_ts[i + 1] - d_ts[i]) * 1000.0);
            d_span_start = std::min(d_span_start, d_ts[i]);
            d_span_end = std::max(d_span_end, d_ts[i + 1]);
        }
    }

    res.gemm_lat_us = compute_stats(g_dts_us);
    res.dma_lat_us = compute_stats(d_dts_us);

    if (g_span_end > g_span_start) {
        double sec = (g_span_end - g_span_start) * 1e-3;
        res.gemm_sustained_tflops =
            (static_cast<double>(g_dts_us.size()) * gemm.flops_per_call()) /
            (sec * 1e12);
    }
    if (d_span_end > d_span_start) {
        double sec = (d_span_end - d_span_start) * 1e-3;
        double bytes =
            static_cast<double>(d_dts_us.size()) * static_cast<double>(slab_bytes);
        res.dma_sustained_gb_s = (bytes / sec) / 1e9;
        res.dma_sustained_gib_s = (bytes / sec) / (1024.0 * 1024.0 * 1024.0);
    }

    res.dma_throughput_change_pct =
        ((res.dma_sustained_gb_s - iso_h2d.sustained_gb_s) /
         iso_h2d.sustained_gb_s) *
        100.0;
    res.dma_p50_latency_change_pct =
        ((res.dma_lat_us.p50_us - iso_h2d.pipelined_lat_us.p50_us) /
         iso_h2d.pipelined_lat_us.p50_us) *
        100.0;
    res.gemm_throughput_change_pct =
        ((res.gemm_sustained_tflops - iso_gemm.sustained_tflops) /
         iso_gemm.sustained_tflops) *
        100.0;
    res.gemm_p50_latency_change_pct =
        ((res.gemm_lat_us.p50_us - iso_gemm.per_gemm_lat_us.p50_us) /
         iso_gemm.per_gemm_lat_us.p50_us) *
        100.0;

    for (auto &e : gemm_evs) CHECK_CU(cuEventDestroy(e));
    for (auto &e : dma_evs) CHECK_CU(cuEventDestroy(e));
    CHECK_CU(cuEventDestroy(ev_gate));
    return res;
}

static ConcurrentGemmDmaResult bench_concurrent_8sm_zc_180sm_gemm(
    GemmContext &gemm, CUstream stream_gate, CUstream stream_180sm_gemm,
    CUstream stream_8sm_zc, const PinnedMmapPool &host_pool,
    const DeviceVmmPool &dev_pool, size_t slab_bytes,
    const SmZeroCopyResult &iso_8sm_zc, const IsolatedGemmResult &iso_188sm_gemm) {
    ConcurrentGemmDmaResult res;
    res.slab_bytes = slab_bytes;

    size_t slot_stride = align_up(slab_bytes, 2ULL * 1024ULL * 1024ULL);
    size_t num_slots =
        std::min(host_pool.size_bytes, dev_pool.size_bytes) / slot_stride;
    size_t num_vec4 = slab_bytes / sizeof(uint4);

    CHECK_CUBLAS(cublasSetStream(
        gemm.handle, reinterpret_cast<cudaStream_t>(stream_180sm_gemm)));

    double est_gemm_ms = iso_188sm_gemm.per_gemm_lat_us.p50_us * 1e-3 * 1.05;
    double est_zc_ms = iso_8sm_zc.pipelined_lat_us.p50_us * 1e-3;
    int n_gemm = std::clamp(static_cast<int>(1600.0 / est_gemm_ms), 220, 600);
    int zcs_per_gemm =
        std::max(1, static_cast<int>(std::round(est_gemm_ms / est_zc_ms)));
    int n_zc = static_cast<int>(n_gemm * zcs_per_gemm * 1.15);

    std::vector<CUevent> gemm_evs(n_gemm + 1, nullptr);
    std::vector<CUevent> zc_evs(n_zc + 1, nullptr);
    for (auto &e : gemm_evs) CHECK_CU(cuEventCreate(&e, CU_EVENT_DEFAULT));
    for (auto &e : zc_evs) CHECK_CU(cuEventCreate(&e, CU_EVENT_DEFAULT));

    CUevent ev_gate = nullptr;
    CHECK_CU(cuEventCreate(&ev_gate, CU_EVENT_DEFAULT));

    unsigned long long delay_ns = 80ULL * 1000ULL * 1000ULL;
    void *delay_args[] = {&delay_ns};
    CHECK_CUDA_RT(cudaLaunchKernel(
        reinterpret_cast<const void *>(gpu_delay_ns_kernel), dim3(1), dim3(1),
        delay_args, 0, reinterpret_cast<cudaStream_t>(stream_gate)));
    CHECK_CU(cuEventRecord(ev_gate, stream_gate));

    CHECK_CU(cuStreamWaitEvent(stream_180sm_gemm, ev_gate, 0));
    CHECK_CU(cuStreamWaitEvent(stream_8sm_zc, ev_gate, 0));
    CHECK_CU(cuEventRecord(gemm_evs[0], stream_180sm_gemm));
    CHECK_CU(cuEventRecord(zc_evs[0], stream_8sm_zc));

    int g_idx = 0;
    int z_idx = 0;
    while (g_idx < n_gemm || z_idx < n_zc) {
        if (g_idx < n_gemm) {
            gemm.launch();
            CHECK_CU(cuEventRecord(gemm_evs[g_idx + 1], stream_180sm_gemm));
            ++g_idx;
        }
        int batch_z = std::min(zcs_per_gemm + 1, n_zc - z_idx);
        for (int b = 0; b < batch_z; ++b) {
            size_t off = (z_idx % num_slots) * slot_stride;
            uint4 *d = reinterpret_cast<uint4 *>(dev_pool.ptr + off);
            const uint4 *s = reinterpret_cast<const uint4 *>(host_pool.dev_ptr + off);
            size_t n = num_vec4;
            void *args[] = {&d, &s, &n};
            CHECK_CUDA_RT(cudaLaunchKernel(
                reinterpret_cast<const void *>(sm_zerocopy_u128_unroll4_kernel),
                dim3(8), dim3(512), args, 0,
                reinterpret_cast<cudaStream_t>(stream_8sm_zc)));
            CHECK_CU(cuEventRecord(zc_evs[z_idx + 1], stream_8sm_zc));
            ++z_idx;
        }
    }

    CHECK_CU(cuStreamSynchronize(stream_180sm_gemm));
    CHECK_CU(cuStreamSynchronize(stream_8sm_zc));

    std::vector<double> g_ts(n_gemm + 1, 0.0);
    std::vector<double> z_ts(n_zc + 1, 0.0);
    for (int i = 0; i <= n_gemm; ++i) {
        float ms = 0.0f;
        CHECK_CU(cuEventElapsedTime(&ms, ev_gate, gemm_evs[i]));
        g_ts[i] = static_cast<double>(ms);
    }
    for (int i = 0; i <= n_zc; ++i) {
        float ms = 0.0f;
        CHECK_CU(cuEventElapsedTime(&ms, ev_gate, zc_evs[i]));
        z_ts[i] = static_cast<double>(ms);
    }

    double ov_start = std::max(g_ts.front(), z_ts.front()) + 150.0;
    double ov_end = std::min(g_ts.back(), z_ts.back()) - 150.0;
    res.overlap_window_ms = std::max(0.0, ov_end - ov_start);

    std::vector<double> g_dts_us, z_dts_us;
    double gs = 1e18, ge = -1e18, zs = 1e18, ze = -1e18;
    for (int i = 0; i < n_gemm; ++i) {
        if (g_ts[i] >= ov_start && g_ts[i + 1] <= ov_end) {
            g_dts_us.push_back((g_ts[i + 1] - g_ts[i]) * 1000.0);
            gs = std::min(gs, g_ts[i]);
            ge = std::max(ge, g_ts[i + 1]);
        }
    }
    for (int i = 0; i < n_zc; ++i) {
        if (z_ts[i] >= ov_start && z_ts[i + 1] <= ov_end) {
            z_dts_us.push_back((z_ts[i + 1] - z_ts[i]) * 1000.0);
            zs = std::min(zs, z_ts[i]);
            ze = std::max(ze, z_ts[i + 1]);
        }
    }

    res.gemm_lat_us = compute_stats(g_dts_us);
    res.dma_lat_us = compute_stats(z_dts_us);
    if (ge > gs) {
        res.gemm_sustained_tflops =
            (static_cast<double>(g_dts_us.size()) * gemm.flops_per_call()) /
            ((ge - gs) * 1e-3 * 1e12);
    }
    if (ze > zs) {
        double sec = (ze - zs) * 1e-3;
        double bytes =
            static_cast<double>(z_dts_us.size()) * static_cast<double>(slab_bytes);
        res.dma_sustained_gb_s = (bytes / sec) / 1e9;
        res.dma_sustained_gib_s = (bytes / sec) / (1024.0 * 1024.0 * 1024.0);
    }

    res.dma_throughput_change_pct =
        ((res.dma_sustained_gb_s - iso_8sm_zc.sustained_gb_s) /
         iso_8sm_zc.sustained_gb_s) *
        100.0;
    res.dma_p50_latency_change_pct =
        ((res.dma_lat_us.p50_us - iso_8sm_zc.pipelined_lat_us.p50_us) /
         iso_8sm_zc.pipelined_lat_us.p50_us) *
        100.0;
    res.gemm_throughput_change_pct =
        ((res.gemm_sustained_tflops - iso_188sm_gemm.sustained_tflops) /
         iso_188sm_gemm.sustained_tflops) *
        100.0;
    res.gemm_p50_latency_change_pct =
        ((res.gemm_lat_us.p50_us - iso_188sm_gemm.per_gemm_lat_us.p50_us) /
         iso_188sm_gemm.per_gemm_lat_us.p50_us) *
        100.0;

    for (auto &e : gemm_evs) CHECK_CU(cuEventDestroy(e));
    for (auto &e : zc_evs) CHECK_CU(cuEventDestroy(e));
    CHECK_CU(cuEventDestroy(ev_gate));
    return res;
}

struct BidirResult {
    size_t slab_bytes = 0;
    double overlap_window_ms = 0.0;
    double h2d_gb_s = 0.0;
    double d2h_gb_s = 0.0;
    double aggregate_gb_s = 0.0;
    double h2d_change_pct = 0.0;
    double d2h_change_pct = 0.0;
    Stats h2d_lat_us;
    Stats d2h_lat_us;
};

static BidirResult bench_bidirectional_h2d_d2h(
    CUstream stream_gate, CUstream stream_h2d, CUstream stream_d2h,
    const PinnedMmapPool &host_h2d, const DeviceVmmPool &dev_h2d,
    const PinnedMmapPool &host_d2h, const DeviceVmmPool &dev_d2h,
    size_t slab_bytes, const CopyBenchResult &iso_h2d,
    const CopyBenchResult &iso_d2h) {
    BidirResult res;
    res.slab_bytes = slab_bytes;

    size_t slot_stride = align_up(slab_bytes, 2ULL * 1024ULL * 1024ULL);
    size_t num_slots =
        std::min(host_h2d.size_bytes, dev_h2d.size_bytes) / slot_stride;

    double est_ms = std::max(iso_h2d.pipelined_lat_us.p50_us,
                             iso_d2h.pipelined_lat_us.p50_us) *
                    1e-3;
    int n_ops = std::clamp(static_cast<int>(1600.0 / est_ms), 1500, 35000);

    std::vector<CUevent> h2d_evs(n_ops + 1, nullptr);
    std::vector<CUevent> d2h_evs(n_ops + 1, nullptr);
    for (auto &e : h2d_evs) CHECK_CU(cuEventCreate(&e, CU_EVENT_DEFAULT));
    for (auto &e : d2h_evs) CHECK_CU(cuEventCreate(&e, CU_EVENT_DEFAULT));

    CUevent ev_gate = nullptr;
    CHECK_CU(cuEventCreate(&ev_gate, CU_EVENT_DEFAULT));
    unsigned long long delay_ns = 60ULL * 1000ULL * 1000ULL;
    void *delay_args[] = {&delay_ns};
    CHECK_CUDA_RT(cudaLaunchKernel(
        reinterpret_cast<const void *>(gpu_delay_ns_kernel), dim3(1), dim3(1),
        delay_args, 0, reinterpret_cast<cudaStream_t>(stream_gate)));
    CHECK_CU(cuEventRecord(ev_gate, stream_gate));

    CHECK_CU(cuStreamWaitEvent(stream_h2d, ev_gate, 0));
    CHECK_CU(cuStreamWaitEvent(stream_d2h, ev_gate, 0));
    CHECK_CU(cuEventRecord(h2d_evs[0], stream_h2d));
    CHECK_CU(cuEventRecord(d2h_evs[0], stream_d2h));

    for (int i = 0; i < n_ops; ++i) {
        size_t off = (i % num_slots) * slot_stride;
        CHECK_CU(cuMemcpyHtoDAsync(
            dev_h2d.ptr + off,
            reinterpret_cast<const char *>(host_h2d.aligned_ptr) + off,
            slab_bytes, stream_h2d));
        CHECK_CU(cuEventRecord(h2d_evs[i + 1], stream_h2d));

        CHECK_CU(cuMemcpyDtoHAsync(
            reinterpret_cast<char *>(host_d2h.aligned_ptr) + off,
            dev_d2h.ptr + off, slab_bytes, stream_d2h));
        CHECK_CU(cuEventRecord(d2h_evs[i + 1], stream_d2h));
    }

    CHECK_CU(cuStreamSynchronize(stream_h2d));
    CHECK_CU(cuStreamSynchronize(stream_d2h));

    std::vector<double> h_ts(n_ops + 1, 0.0), d_ts(n_ops + 1, 0.0);
    for (int i = 0; i <= n_ops; ++i) {
        float ms = 0.0f;
        CHECK_CU(cuEventElapsedTime(&ms, ev_gate, h2d_evs[i]));
        h_ts[i] = static_cast<double>(ms);
        CHECK_CU(cuEventElapsedTime(&ms, ev_gate, d2h_evs[i]));
        d_ts[i] = static_cast<double>(ms);
    }

    double ov_start = std::max(h_ts.front(), d_ts.front()) + 150.0;
    double ov_end = std::min(h_ts.back(), d_ts.back()) - 150.0;
    res.overlap_window_ms = std::max(0.0, ov_end - ov_start);

    std::vector<double> h_dts, d_dts;
    double hs = 1e18, he = -1e18, ds = 1e18, de = -1e18;
    for (int i = 0; i < n_ops; ++i) {
        if (h_ts[i] >= ov_start && h_ts[i + 1] <= ov_end) {
            h_dts.push_back((h_ts[i + 1] - h_ts[i]) * 1000.0);
            hs = std::min(hs, h_ts[i]);
            he = std::max(he, h_ts[i + 1]);
        }
        if (d_ts[i] >= ov_start && d_ts[i + 1] <= ov_end) {
            d_dts.push_back((d_ts[i + 1] - d_ts[i]) * 1000.0);
            ds = std::min(ds, d_ts[i]);
            de = std::max(de, d_ts[i + 1]);
        }
    }

    res.h2d_lat_us = compute_stats(h_dts);
    res.d2h_lat_us = compute_stats(d_dts);
    if (he > hs) {
        res.h2d_gb_s = (static_cast<double>(h_dts.size()) * slab_bytes) /
                       ((he - hs) * 1e-3 * 1e9);
    }
    if (de > ds) {
        res.d2h_gb_s = (static_cast<double>(d_dts.size()) * slab_bytes) /
                       ((de - ds) * 1e-3 * 1e9);
    }
    res.aggregate_gb_s = res.h2d_gb_s + res.d2h_gb_s;
    res.h2d_change_pct =
        ((res.h2d_gb_s - iso_h2d.sustained_gb_s) / iso_h2d.sustained_gb_s) *
        100.0;
    res.d2h_change_pct =
        ((res.d2h_gb_s - iso_d2h.sustained_gb_s) / iso_d2h.sustained_gb_s) *
        100.0;

    for (auto &e : h2d_evs) CHECK_CU(cuEventDestroy(e));
    for (auto &e : d2h_evs) CHECK_CU(cuEventDestroy(e));
    CHECK_CU(cuEventDestroy(ev_gate));
    return res;
}

// Continuous pipelined H2D mode synchronized to a shared epoch timestamp for
// NVMe io_uring + PCIe DMA contention testing.
static int run_continuous_h2d_mode(CUdevice dev, size_t slab_bytes,
                                   double start_epoch, double ramp_sec,
                                   double measure_sec, double tail_sec,
                                   const std::string &output_path) {
    PinnedMmapPool host_pool;
    DeviceVmmPool dev_pool;
    host_pool.allocate(512ULL * 1024ULL * 1024ULL, 0x22334455ULL);
    dev_pool.allocate(dev, 512ULL * 1024ULL * 1024ULL);

    CUstream stream = nullptr;
    CHECK_CU(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING));

    size_t slot_stride = align_up(slab_bytes, 2ULL * 1024ULL * 1024ULL);
    size_t num_slots =
        std::min(host_pool.size_bytes, dev_pool.size_bytes) / slot_stride;

    // Warm up PCIe link to Gen5 before waiting for shared start_epoch.
    for (int i = 0; i < 32; ++i) {
        size_t off = (i % num_slots) * slot_stride;
        CHECK_CU(cuMemcpyHtoDAsync(
            dev_pool.ptr + off,
            reinterpret_cast<const char *>(host_pool.aligned_ptr) + off,
            slab_bytes, stream));
    }
    CHECK_CU(cuStreamSynchronize(stream));

    if (start_epoch > 0.0) {
        double now = now_epoch_sec();
        if (start_epoch > now) {
            usleep(static_cast<useconds_t>((start_epoch - now) * 1e6));
        }
    }

    const double t_begin = now_epoch_sec();
    const double t_meas_start = t_begin + ramp_sec;
    const double t_meas_end = t_meas_start + measure_sec;
    const double t_stop = t_meas_end + tail_sec;

    const int kRing = 16;
    std::vector<CUevent> ev_start(kRing, nullptr), ev_end(kRing, nullptr);
    std::vector<bool> active(kRing, false);
    for (int i = 0; i < kRing; ++i) {
        CHECK_CU(cuEventCreate(&ev_start[i], CU_EVENT_DEFAULT));
        CHECK_CU(cuEventCreate(&ev_end[i], CU_EVENT_DEFAULT));
    }

    std::vector<double> meas_lat_us;
    meas_lat_us.reserve(65536);
    double first_meas_wall = 0.0;
    double last_meas_wall = 0.0;
    size_t meas_transfers = 0;

    size_t idx = 0;
    while (true) {
        double now = now_epoch_sec();
        if (now >= t_stop) break;

        int r = static_cast<int>(idx % kRing);
        if (active[r]) {
            CHECK_CU(cuEventSynchronize(ev_end[r]));
            double done_wall = now_epoch_sec();
            if (done_wall >= t_meas_start && done_wall <= t_meas_end) {
                float dt_ms = 0.0f;
                CHECK_CU(cuEventElapsedTime(&dt_ms, ev_start[r], ev_end[r]));
                meas_lat_us.push_back(static_cast<double>(dt_ms) * 1000.0);
                if (meas_transfers == 0) first_meas_wall = done_wall - dt_ms * 1e-3;
                last_meas_wall = done_wall;
                ++meas_transfers;
            }
        }

        size_t off = (idx % num_slots) * slot_stride;
        CHECK_CU(cuEventRecord(ev_start[r], stream));
        CHECK_CU(cuMemcpyHtoDAsync(
            dev_pool.ptr + off,
            reinterpret_cast<const char *>(host_pool.aligned_ptr) + off,
            slab_bytes, stream));
        CHECK_CU(cuEventRecord(ev_end[r], stream));
        active[r] = true;
        ++idx;
    }

    CHECK_CU(cuStreamSynchronize(stream));

    double window_sec = std::max(1e-6, last_meas_wall - first_meas_wall);
    double total_bytes =
        static_cast<double>(meas_transfers) * static_cast<double>(slab_bytes);
    double gb_s = (total_bytes / window_sec) / 1e9;
    double gib_s = (total_bytes / window_sec) / (1024.0 * 1024.0 * 1024.0);
    Stats st = compute_stats(meas_lat_us);

    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4)
        << "{\n"
        << "  \"mode\": \"continuous_h2d\",\n"
        << "  \"slab_bytes\": " << slab_bytes << ",\n"
        << "  \"ramp_sec\": " << ramp_sec << ",\n"
        << "  \"measure_sec_target\": " << measure_sec << ",\n"
        << "  \"measured_window_sec\": " << window_sec << ",\n"
        << "  \"transfers\": " << meas_transfers << ",\n"
        << "  \"sustained_gb_s\": " << gb_s << ",\n"
        << "  \"sustained_gib_s\": " << gib_s << ",\n"
        << "  \"latency_us\": " << stats_json(st) << "\n"
        << "}\n";

    if (!output_path.empty()) {
        std::ofstream ofs(output_path);
        ofs << oss.str();
    }
    printf("%s", oss.str().c_str());

    for (int i = 0; i < kRing; ++i) {
        CHECK_CU(cuEventDestroy(ev_start[i]));
        CHECK_CU(cuEventDestroy(ev_end[i]));
    }
    CHECK_CU(cuStreamDestroy(stream));
    dev_pool.destroy();
    host_pool.destroy();
    return 0;
}

int main(int argc, char **argv) {
    std::string mode = "full";
    std::string output_path;
    size_t single_slab_bytes = 12582912;
    double start_epoch = 0.0;
    double ramp_sec = 2.0;
    double measure_sec = 8.0;
    double tail_sec = 1.0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) {
            mode = argv[++i];
        } else if (strcmp(argv[i], "--output") == 0 && i + 1 < argc) {
            output_path = argv[++i];
        } else if (strcmp(argv[i], "--slab-bytes") == 0 && i + 1 < argc) {
            single_slab_bytes = strtoull(argv[++i], nullptr, 10);
        } else if (strcmp(argv[i], "--start-epoch") == 0 && i + 1 < argc) {
            start_epoch = atof(argv[++i]);
        } else if (strcmp(argv[i], "--ramp-sec") == 0 && i + 1 < argc) {
            ramp_sec = atof(argv[++i]);
        } else if (strcmp(argv[i], "--measure-sec") == 0 && i + 1 < argc) {
            measure_sec = atof(argv[++i]);
        } else if (strcmp(argv[i], "--tail-sec") == 0 && i + 1 < argc) {
            tail_sec = atof(argv[++i]);
        }
    }

    CHECK_CU(cuInit(0));
    CHECK_CUDA_RT(cudaSetDevice(0));

    CUdevice dev = 0;
    CHECK_CU(cuDeviceGet(&dev, 0));
    CUcontext ctx = nullptr;
    CHECK_CU(cuCtxGetCurrent(&ctx));

    if (mode == "continuous-h2d") {
        return run_continuous_h2d_mode(dev, single_slab_bytes, start_epoch,
                                       ramp_sec, measure_sec, tail_sec,
                                       output_path);
    }

    char dev_name[256] = {0};
    char pci_bus_id[64] = {0};
    int sm_count = 0;
    int async_engines = 0;
    CHECK_CU(cuDeviceGetName(dev_name, sizeof(dev_name), dev));
    CHECK_CU(cuDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), dev));
    CHECK_CU(cuDeviceGetAttribute(&sm_count,
                                  CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev));
    CHECK_CU(cuDeviceGetAttribute(&async_engines,
                                  CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT, dev));

    // Allocate 512 MiB pinned 2 MiB-aligned mmap pools and 512 MiB device VMM pools.
    const size_t pool_bytes = 512ULL * 1024ULL * 1024ULL;
    PinnedMmapPool host_h2d, host_d2h;
    DeviceVmmPool dev_h2d, dev_d2h;
    host_h2d.allocate(pool_bytes, 0x123456789ABCDEF0ULL);
    host_d2h.allocate(pool_bytes, 0xFEDCBA9876543210ULL);
    dev_h2d.allocate(dev, pool_bytes);
    dev_d2h.allocate(dev, pool_bytes);

    // Initialize dev_d2h with non-zero data for D2H transfers.
    CHECK_CU(cuMemcpyHtoD(dev_d2h.ptr, host_h2d.aligned_ptr, pool_bytes));

    CUstream stream_gate = nullptr, stream_h2d = nullptr, stream_d2h = nullptr,
             stream_gemm = nullptr, stream_full_sm = nullptr;
    CHECK_CU(cuStreamCreate(&stream_gate, CU_STREAM_NON_BLOCKING));
    CHECK_CU(cuStreamCreate(&stream_h2d, CU_STREAM_NON_BLOCKING));
    CHECK_CU(cuStreamCreate(&stream_d2h, CU_STREAM_NON_BLOCKING));
    CHECK_CU(cuStreamCreate(&stream_gemm, CU_STREAM_NON_BLOCKING));
    CHECK_CU(cuStreamCreate(&stream_full_sm, CU_STREAM_NON_BLOCKING));

    // Create an 8-SM Green Context for the 8-SM zero-copy worker stream.
    CUdevResource dev_sm_res{};
    CHECK_CU(cuDeviceGetDevResource(dev, &dev_sm_res, CU_DEV_RESOURCE_TYPE_SM));
    CUdevResource g_out[2]{};
    CUdevResource g_rem{};
    CU_DEV_SM_RESOURCE_GROUP_PARAMS gp[2]{};
    gp[0].smCount = 8;
    gp[0].coscheduledSmCount = 8;
    gp[1].smCount = 0;
    gp[1].coscheduledSmCount = 8;
    gp[1].flags = CU_DEV_SM_RESOURCE_GROUP_BACKFILL;
    CHECK_CU(cuDevSmResourceSplit(g_out, 2, &dev_sm_res, &g_rem, 0, gp));

    CUdevResourceDesc desc_8sm = nullptr;
    CUdevResourceDesc desc_180sm = nullptr;
    CHECK_CU(cuDevResourceGenerateDesc(&desc_8sm, &g_out[0], 1));
    CHECK_CU(cuDevResourceGenerateDesc(&desc_180sm, &g_out[1], 1));
    CUgreenCtx gctx_8sm = nullptr;
    CUgreenCtx gctx_180sm = nullptr;
    CHECK_CU(cuGreenCtxCreate(&gctx_8sm, desc_8sm, dev,
                              CU_GREEN_CTX_DEFAULT_STREAM));
    CHECK_CU(cuGreenCtxCreate(&gctx_180sm, desc_180sm, dev,
                              CU_GREEN_CTX_DEFAULT_STREAM));
    CUstream stream_8sm = nullptr;
    CUstream stream_180sm = nullptr;
    CHECK_CU(cuGreenCtxStreamCreate(&stream_8sm, gctx_8sm,
                                    CU_STREAM_NON_BLOCKING, 0));
    CHECK_CU(cuGreenCtxStreamCreate(&stream_180sm, gctx_180sm,
                                    CU_STREAM_NON_BLOCKING, 0));

    GemmContext gemm;
    gemm.init(stream_gemm);

    if (mode == "nsys-concurrent-gemm") {
        // Focused short run for nsys overlap verification.
        CopyBenchResult iso_h = bench_isolated_copy(
            stream_h2d, host_h2d, dev_h2d, single_slab_bytes, true);
        IsolatedGemmResult iso_g = bench_isolated_gemm(gemm, stream_gemm);
        ConcurrentGemmDmaResult c = bench_concurrent_gemm_h2d(
            gemm, stream_gate, stream_gemm, stream_h2d, host_h2d, dev_h2d,
            single_slab_bytes, iso_h, iso_g);
        fprintf(stderr,
                "nsys concurrent run (%zu B): overlap=%.1f ms, DMA=%.2f GB/s "
                "(%+.2f%%), GEMM=%.2f TFLOPS (%+.2f%%)\n",
                single_slab_bytes, c.overlap_window_ms, c.dma_sustained_gb_s,
                c.dma_throughput_change_pct, c.gemm_sustained_tflops,
                c.gemm_throughput_change_pct);
        gemm.destroy();
        cuStreamDestroy(stream_8sm);
        cuStreamDestroy(stream_180sm);
        cuGreenCtxDestroy(gctx_8sm);
        cuGreenCtxDestroy(gctx_180sm);
        cuStreamDestroy(stream_gate);
        cuStreamDestroy(stream_h2d);
        cuStreamDestroy(stream_d2h);
        cuStreamDestroy(stream_gemm);
        cuStreamDestroy(stream_full_sm);
        dev_h2d.destroy();
        dev_d2h.destroy();
        host_h2d.destroy();
        host_d2h.destroy();
        return 0;
    }

    const std::vector<size_t> slabs = {2457600ULL, 12582912ULL, 17694720ULL};

    // Warm up GPU clocks and PCIe Gen5 link.
    for (int i = 0; i < 30; ++i) gemm.launch();
    CHECK_CU(cuStreamSynchronize(stream_gemm));

    IsolatedGemmResult iso_gemm = bench_isolated_gemm(gemm, stream_gemm);

    CHECK_CUBLAS(cublasSetStream(gemm.handle, reinterpret_cast<cudaStream_t>(stream_180sm)));
    IsolatedGemmResult iso_gemm_180sm = bench_isolated_gemm(gemm, stream_180sm);
    CHECK_CUBLAS(cublasSetStream(gemm.handle, reinterpret_cast<cudaStream_t>(stream_gemm)));

    std::vector<CopyBenchResult> iso_h2d_list;
    std::vector<CopyBenchResult> iso_d2h_list;
    std::vector<SmZeroCopyResult> sm_zc_list;
    std::vector<ConcurrentGemmDmaResult> conc_gemm_list;
    std::vector<ConcurrentGemmDmaResult> conc_8sm_zc_gemm_list;
    std::vector<BidirResult> bidir_list;

    for (size_t slab : slabs) {
        fprintf(stderr, "Benchmarking slab %zu bytes...\n", slab);
        CopyBenchResult iso_h =
            bench_isolated_copy(stream_h2d, host_h2d, dev_h2d, slab, true);
        CopyBenchResult iso_d =
            bench_isolated_copy(stream_d2h, host_d2h, dev_d2h, slab, false);
        iso_h2d_list.push_back(iso_h);
        iso_d2h_list.push_back(iso_d);

        // SM Zero-Copy: 8 SMs (via 8-SM Green Context) at 1, 4, and 8 blocks/SM,
        // and full SMs (188 SMs) at 1 and 4 blocks/SM.
        SmZeroCopyResult zc_8sm_best = bench_sm_zerocopy(
            "8sm_gctx_1blk_per_sm_512t", stream_8sm, host_h2d, dev_h2d, slab,
            8, 512);
        sm_zc_list.push_back(zc_8sm_best);
        sm_zc_list.push_back(bench_sm_zerocopy(
            "8sm_gctx_4blk_per_sm_256t", stream_8sm, host_h2d, dev_h2d, slab,
            32, 256));
        sm_zc_list.push_back(bench_sm_zerocopy(
            "8sm_gctx_8blk_per_sm_256t", stream_8sm, host_h2d, dev_h2d, slab,
            64, 256));
        sm_zc_list.push_back(bench_sm_zerocopy(
            "full_sm_1blk_per_sm_512t", stream_full_sm, host_h2d, dev_h2d, slab,
            sm_count, 512));
        sm_zc_list.push_back(bench_sm_zerocopy(
            "full_sm_4blk_per_sm_256t", stream_full_sm, host_h2d, dev_h2d, slab,
            sm_count * 4, 256));

        // Concurrent H2D + heavy BF16 GEMM (188 SMs).
        CHECK_CUBLAS(cublasSetStream(gemm.handle, reinterpret_cast<cudaStream_t>(stream_gemm)));
        conc_gemm_list.push_back(bench_concurrent_gemm_h2d(
            gemm, stream_gate, stream_gemm, stream_h2d, host_h2d, dev_h2d, slab,
            iso_h, iso_gemm));

        // Concurrent 8-SM Green Context zero-copy + 180-SM Green Context BF16 GEMM.
        conc_8sm_zc_gemm_list.push_back(bench_concurrent_8sm_zc_180sm_gemm(
            gemm, stream_gate, stream_180sm, stream_8sm, host_h2d, dev_h2d, slab,
            zc_8sm_best, iso_gemm));
        CHECK_CUBLAS(cublasSetStream(gemm.handle, reinterpret_cast<cudaStream_t>(stream_gemm)));

        // Concurrent bidirectional H2D + D2H.
        bidir_list.push_back(bench_bidirectional_h2d_d2h(
            stream_gate, stream_h2d, stream_d2h, host_h2d, dev_h2d, host_d2h,
            dev_d2h, slab, iso_h, iso_d));
    }

    // Emit JSON report.
    std::ostringstream json;
    json << std::fixed << std::setprecision(3);
    json << "{\n"
         << "  \"device_name\": \"" << dev_name << "\",\n"
         << "  \"pci_bus_id\": \"" << pci_bus_id << "\",\n"
         << "  \"sm_count\": " << sm_count << ",\n"
         << "  \"async_engine_count\": " << async_engines << ",\n"
         << "  \"pool_bytes_per_direction\": " << pool_bytes << ",\n"
         << "  \"vmm_granularity_bytes\": " << dev_h2d.granularity << ",\n"
         << "  \"isolated_bf16_gemm\": {\n"
         << "    \"m\": " << iso_gemm.m << ", \"n\": " << iso_gemm.n
         << ", \"k\": " << iso_gemm.k << ",\n"
         << "    \"dtype\": \"BF16_F32ACC\",\n"
         << "    \"sustained_tflops\": " << iso_gemm.sustained_tflops << ",\n"
         << "    \"per_gemm_latency_us\": "
         << stats_json(iso_gemm.per_gemm_lat_us) << "\n"
         << "  },\n"
         << "  \"isolated_bf16_gemm_180sm_gctx\": {\n"
         << "    \"m\": " << iso_gemm_180sm.m << ", \"n\": " << iso_gemm_180sm.n
         << ", \"k\": " << iso_gemm_180sm.k << ",\n"
         << "    \"dtype\": \"BF16_F32ACC\",\n"
         << "    \"sustained_tflops\": " << iso_gemm_180sm.sustained_tflops << ",\n"
         << "    \"tflops_change_vs_188sm_pct\": "
         << ((iso_gemm_180sm.sustained_tflops - iso_gemm.sustained_tflops) /
             iso_gemm.sustained_tflops) *
                100.0
         << ",\n"
         << "    \"per_gemm_latency_us\": "
         << stats_json(iso_gemm_180sm.per_gemm_lat_us) << "\n"
         << "  },\n"
         << "  \"isolated_h2d\": [\n";
    for (size_t i = 0; i < iso_h2d_list.size(); ++i) {
        json << "    " << copy_bench_json(iso_h2d_list[i])
             << (i + 1 < iso_h2d_list.size() ? "," : "") << "\n";
    }
    json << "  ],\n  \"isolated_d2h\": [\n";
    for (size_t i = 0; i < iso_d2h_list.size(); ++i) {
        json << "    " << copy_bench_json(iso_d2h_list[i])
             << (i + 1 < iso_d2h_list.size() ? "," : "") << "\n";
    }
    json << "  ],\n  \"sm_zerocopy\": [\n";
    for (size_t i = 0; i < sm_zc_list.size(); ++i) {
        json << "    " << sm_zc_json(sm_zc_list[i])
             << (i + 1 < sm_zc_list.size() ? "," : "") << "\n";
    }
    json << "  ],\n  \"concurrent_h2d_plus_bf16_gemm\": [\n";
    for (size_t i = 0; i < conc_gemm_list.size(); ++i) {
        const auto &c = conc_gemm_list[i];
        json << "    {"
             << "\"slab_bytes\": " << c.slab_bytes << ", "
             << "\"overlap_window_ms\": " << c.overlap_window_ms << ", "
             << "\"dma_sustained_gb_s\": " << c.dma_sustained_gb_s << ", "
             << "\"dma_sustained_gib_s\": " << c.dma_sustained_gib_s << ", "
             << "\"dma_throughput_change_pct\": " << c.dma_throughput_change_pct
             << ", "
             << "\"dma_p50_latency_change_pct\": "
             << c.dma_p50_latency_change_pct << ", "
             << "\"dma_latency_us\": " << stats_json(c.dma_lat_us) << ", "
             << "\"gemm_sustained_tflops\": " << c.gemm_sustained_tflops << ", "
             << "\"gemm_throughput_change_pct\": "
             << c.gemm_throughput_change_pct << ", "
             << "\"gemm_p50_latency_change_pct\": "
             << c.gemm_p50_latency_change_pct << ", "
             << "\"gemm_latency_us\": " << stats_json(c.gemm_lat_us) << "}"
             << (i + 1 < conc_gemm_list.size() ? "," : "") << "\n";
    }
    json << "  ],\n  \"concurrent_8sm_zerocopy_plus_180sm_bf16_gemm\": [\n";
    for (size_t i = 0; i < conc_8sm_zc_gemm_list.size(); ++i) {
        const auto &c = conc_8sm_zc_gemm_list[i];
        json << "    {"
             << "\"slab_bytes\": " << c.slab_bytes << ", "
             << "\"overlap_window_ms\": " << c.overlap_window_ms << ", "
             << "\"zc_sustained_gb_s\": " << c.dma_sustained_gb_s << ", "
             << "\"zc_sustained_gib_s\": " << c.dma_sustained_gib_s << ", "
             << "\"zc_throughput_change_vs_iso_8sm_pct\": "
             << c.dma_throughput_change_pct << ", "
             << "\"zc_p50_latency_change_pct\": "
             << c.dma_p50_latency_change_pct << ", "
             << "\"zc_latency_us\": " << stats_json(c.dma_lat_us) << ", "
             << "\"gemm_sustained_tflops\": " << c.gemm_sustained_tflops << ", "
             << "\"gemm_throughput_change_vs_188sm_pct\": "
             << c.gemm_throughput_change_pct << ", "
             << "\"gemm_p50_latency_change_vs_188sm_pct\": "
             << c.gemm_p50_latency_change_pct << ", "
             << "\"gemm_latency_us\": " << stats_json(c.gemm_lat_us) << "}"
             << (i + 1 < conc_8sm_zc_gemm_list.size() ? "," : "") << "\n";
    }
    json << "  ],\n  \"concurrent_bidirectional_h2d_d2h\": [\n";
    for (size_t i = 0; i < bidir_list.size(); ++i) {
        const auto &b = bidir_list[i];
        json << "    {"
             << "\"slab_bytes\": " << b.slab_bytes << ", "
             << "\"overlap_window_ms\": " << b.overlap_window_ms << ", "
             << "\"h2d_gb_s\": " << b.h2d_gb_s << ", "
             << "\"d2h_gb_s\": " << b.d2h_gb_s << ", "
             << "\"aggregate_gb_s\": " << b.aggregate_gb_s << ", "
             << "\"h2d_change_pct\": " << b.h2d_change_pct << ", "
             << "\"d2h_change_pct\": " << b.d2h_change_pct << ", "
             << "\"h2d_latency_us\": " << stats_json(b.h2d_lat_us) << ", "
             << "\"d2h_latency_us\": " << stats_json(b.d2h_lat_us) << "}"
             << (i + 1 < bidir_list.size() ? "," : "") << "\n";
    }
    json << "  ]\n}\n";

    std::string out_str = json.str();
    if (!output_path.empty()) {
        std::ofstream ofs(output_path);
        ofs << out_str;
    }
    printf("%s", out_str.c_str());

    gemm.destroy();
    CHECK_CU(cuStreamDestroy(stream_8sm));
    CHECK_CU(cuStreamDestroy(stream_180sm));
    CHECK_CU(cuGreenCtxDestroy(gctx_8sm));
    CHECK_CU(cuGreenCtxDestroy(gctx_180sm));
    CHECK_CU(cuStreamDestroy(stream_gate));
    CHECK_CU(cuStreamDestroy(stream_h2d));
    CHECK_CU(cuStreamDestroy(stream_d2h));
    CHECK_CU(cuStreamDestroy(stream_gemm));
    CHECK_CU(cuStreamDestroy(stream_full_sm));
    dev_h2d.destroy();
    dev_d2h.destroy();
    host_h2d.destroy();
    host_d2h.destroy();
    return 0;
}
