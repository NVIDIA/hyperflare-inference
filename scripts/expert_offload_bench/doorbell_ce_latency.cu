// Mapped-Host Doorbell + Copy Engine Dispatch Round-Trip Latency Benchmark
// for SM120.
//
// Measures end-to-end GPU-observed round-trip latency (ns -> us):
//   GPU st.release.sys.global.u64 to mapped-host ring
//     -> pinned host polling thread observes doorbell
//     -> enqueues cuMemcpyHtoDAsync (0 B, 4 KiB, 2.34 MiB, 12.0 MiB, 16.875 MiB)
//     -> signals completion via:
//          (1) cuStreamWriteValue64 to device memory
//          (2) cuStreamWriteValue64 to mapped-host memory
//          (3) cuEventRecord + host cuEventQuery + host release store to mapped-host memory
//     -> GPU ld.acquire.sys.global.u64 observes completion and verifies transferred sentinel words.
//
// Builds with:
//   nvcc -O3 -arch=sm_120 doorbell_ce_latency.cu -o doorbell_ce_latency -lcuda -lpthread

#include <cuda.h>
#include <cuda_runtime.h>

#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <time.h>

#include <algorithm>
#include <atomic>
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
#include <thread>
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

#define CHECK_CUDA_RT(call)                                                    \
    do {                                                                       \
        cudaError_t _err = (call);                                             \
        if (_err != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA Runtime error at %s:%d: %s -> %s\n",         \
                    __FILE__, __LINE__, #call, cudaGetErrorString(_err));      \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

static constexpr int kRingSize = 64;
static constexpr uint64_t kMagicHead = 0xD00B000000000000ULL;
static constexpr uint64_t kMagicTail = 0xE00F000000000000ULL;

// Separate 64-byte cache lines for request doorbell and host completion slot
// avoid host/device cache-line false sharing.
struct alignas(128) HostRingSlot {
    uint64_t req_seq;
    uint64_t pad0[7];
    uint64_t host_ack_seq;
    uint64_t pad1[7];
};

struct alignas(128) DevAckSlot {
    uint64_t ack_seq;
    uint64_t pad[15];
};

static double now_mono_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return static_cast<double>(ts.tv_sec) * 1e9 + static_cast<double>(ts.tv_nsec);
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

__device__ __forceinline__ unsigned long long gpu_globaltimer_ns() {
    unsigned long long t = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__global__ void calibrate_globaltimer_kernel(unsigned long long target_ns,
                                             unsigned long long *out_delta_ns) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        unsigned long long t0 = gpu_globaltimer_ns();
        unsigned long long t1 = t0;
        while ((t1 - t0) < target_ns) {
            t1 = gpu_globaltimer_ns();
        }
        *out_delta_ns = t1 - t0;
    }
}

__global__ void doorbell_rtt_kernel(
    HostRingSlot *host_ring_dev, DevAckSlot *dev_ack_slots,
    int poll_device_ack, uint8_t *dst_vmm_base, size_t slot_stride,
    int num_data_slots, size_t payload_bytes, int warmup_iters,
    int measure_iters, unsigned long long *out_rtt_ns,
    unsigned long long *out_timeouts, unsigned long long *out_mismatches) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;

    unsigned long long timeouts = 0;
    unsigned long long mismatches = 0;
    const int total_iters = warmup_iters + measure_iters;
    const unsigned long long kTimeoutNs = 5ULL * 1000ULL * 1000ULL * 1000ULL;

    for (int iter = 0; iter < total_iters; ++iter) {
        const unsigned long long seq = static_cast<unsigned long long>(iter + 1);
        const int r = iter % kRingSize;
        const int s = iter % num_data_slots;

        uint64_t *dst_head = nullptr;
        uint64_t *dst_tail = nullptr;
        if (payload_bytes >= 16) {
            uint8_t *slot_ptr = dst_vmm_base + static_cast<size_t>(s) * slot_stride;
            dst_head = reinterpret_cast<uint64_t *>(slot_ptr);
            dst_tail = reinterpret_cast<uint64_t *>(slot_ptr + payload_bytes - 8);
            // Clear sentinel locations before ringing doorbell so post-ack verification
            // confirms DMA completion and L1/L2 coherence.
            asm volatile("st.release.sys.global.u64 [%0], %1;"
                         :: "l"(dst_head), "l"(0ULL) : "memory");
            asm volatile("st.release.sys.global.u64 [%0], %1;"
                         :: "l"(dst_tail), "l"(0ULL) : "memory");
        }

        unsigned long long *req_ptr =
            reinterpret_cast<unsigned long long *>(&host_ring_dev[r].req_seq);
        unsigned long long *ack_ptr =
            poll_device_ack
                ? reinterpret_cast<unsigned long long *>(&dev_ack_slots[r].ack_seq)
                : reinterpret_cast<unsigned long long *>(
                      &host_ring_dev[r].host_ack_seq);

        unsigned long long t0 = gpu_globaltimer_ns();

        // Ring mapped-host doorbell with system-scope release semantics.
        asm volatile("st.release.sys.global.u64 [%0], %1;"
                     :: "l"(req_ptr), "l"(seq) : "memory");

        // Poll completion slot with system-scope acquire semantics.
        unsigned long long observed = 0;
        bool timed_out = false;
        while (true) {
            asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                         : "=l"(observed)
                         : "l"(ack_ptr)
                         : "memory");
            if (observed == seq) break;
            if ((gpu_globaltimer_ns() - t0) > kTimeoutNs) {
                timed_out = true;
                ++timeouts;
                break;
            }
        }

        unsigned long long t1 = gpu_globaltimer_ns();

        if (timed_out) {
            break;
        }

        if (payload_bytes >= 16) {
            unsigned long long got_head = 0, got_tail = 0;
            // Plain global loads after ld.acquire.sys verify hardware acquire coherence.
            asm volatile("ld.global.u64 %0, [%1];" : "=l"(got_head) : "l"(dst_head) : "memory");
            asm volatile("ld.global.u64 %0, [%1];" : "=l"(got_tail) : "l"(dst_tail) : "memory");
            unsigned long long exp_head = kMagicHead | static_cast<unsigned long long>(s);
            unsigned long long exp_tail = kMagicTail | static_cast<unsigned long long>(s);
            if (got_head != exp_head || got_tail != exp_tail) {
                ++mismatches;
            }
        }

        if (iter >= warmup_iters) {
            out_rtt_ns[iter - warmup_iters] = t1 - t0;
        }
    }

    *out_timeouts = timeouts;
    *out_mismatches = mismatches;
}

enum class SignalMode {
    WriteValue64Dev,
    WriteValue64Host,
    EventQueryHostStore,
};

static const char *mode_name(SignalMode m) {
    switch (m) {
        case SignalMode::WriteValue64Dev:
            return "write_value64_dev";
        case SignalMode::WriteValue64Host:
            return "write_value64_host";
        case SignalMode::EventQueryHostStore:
            return "event_query_host_store";
    }
    return "unknown";
}

struct DoorbellRunResult {
    std::string mode;
    size_t payload_bytes = 0;
    Stats gpu_rtt_us;
    Stats host_enqueue_us;
    Stats host_event_wait_us;
    double effective_gb_s_at_p50 = 0.0;
    uint64_t timeouts = 0;
    uint64_t data_mismatches = 0;
    bool host_timed_out = false;
};

static void pin_current_thread_to_core(int core_id) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core_id, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

int main(int argc, char **argv) {
    std::string output_path;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--output") == 0 && i + 1 < argc) {
            output_path = argv[++i];
        }
    }

    CHECK_CU(cuInit(0));
    CHECK_CUDA_RT(cudaSetDevice(0));

    CUdevice dev = 0;
    CHECK_CU(cuDeviceGet(&dev, 0));
    CUcontext primary_ctx = nullptr;
    CHECK_CU(cuCtxGetCurrent(&primary_ctx));

    char dev_name[256] = {0};
    char pci_bus_id[64] = {0};
    CHECK_CU(cuDeviceGetName(dev_name, sizeof(dev_name), dev));
    CHECK_CU(cuDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), dev));

    int can_wv64_v2 = 0;
    CHECK_CU(cuDeviceGetAttribute(
        &can_wv64_v2, CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS, dev));

    // Calibrate %globaltimer against host CLOCK_MONOTONIC_RAW over 50 ms.
    CUstream stream_gpu = nullptr;
    CUstream stream_ce = nullptr;
    CHECK_CU(cuStreamCreate(&stream_gpu, CU_STREAM_NON_BLOCKING));
    CHECK_CU(cuStreamCreate(&stream_ce, CU_STREAM_NON_BLOCKING));

    CUdeviceptr d_cal = 0;
    CHECK_CU(cuMemAlloc(&d_cal, sizeof(uint64_t)));
    unsigned long long target_cal_ns = 50ULL * 1000ULL * 1000ULL;
    unsigned long long *cal_ptr = reinterpret_cast<unsigned long long *>(d_cal);
    void *cal_args[] = {&target_cal_ns, &cal_ptr};
    // Warmup launch
    CHECK_CUDA_RT(cudaLaunchKernel(
        reinterpret_cast<const void *>(calibrate_globaltimer_kernel), dim3(1),
        dim3(1), cal_args, 0, reinterpret_cast<cudaStream_t>(stream_gpu)));
    CHECK_CU(cuStreamSynchronize(stream_gpu));

    double host_cal_t0 = now_mono_ns();
    CHECK_CUDA_RT(cudaLaunchKernel(
        reinterpret_cast<const void *>(calibrate_globaltimer_kernel), dim3(1),
        dim3(1), cal_args, 0, reinterpret_cast<cudaStream_t>(stream_gpu)));
    CHECK_CU(cuStreamSynchronize(stream_gpu));
    double host_cal_dt_ns = now_mono_ns() - host_cal_t0;
    unsigned long long gpu_cal_dt_ns = 0;
    CHECK_CU(cuMemcpyDtoH(&gpu_cal_dt_ns, d_cal, sizeof(gpu_cal_dt_ns)));
    CHECK_CU(cuMemFree(d_cal));
    double timer_ratio = static_cast<double>(gpu_cal_dt_ns) / host_cal_dt_ns;

    // Allocate 2 MiB-aligned mmap mapped-host ring buffer.
    const size_t align_2m = 2ULL * 1024ULL * 1024ULL;
    size_t ring_raw_sz = 2 * align_2m;
    void *ring_raw = mmap(nullptr, ring_raw_sz, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ring_raw == MAP_FAILED) {
        perror("mmap ring");
        return 1;
    }
    uintptr_t ring_aligned =
        (reinterpret_cast<uintptr_t>(ring_raw) + align_2m - 1) & ~(align_2m - 1);
    HostRingSlot *host_ring = reinterpret_cast<HostRingSlot *>(ring_aligned);
    memset(host_ring, 0, align_2m);
    CHECK_CU(cuMemHostRegister(
        host_ring, align_2m,
        CU_MEMHOSTREGISTER_DEVICEMAP | CU_MEMHOSTREGISTER_PORTABLE));
    CUdeviceptr host_ring_devptr = 0;
    CHECK_CU(cuMemHostGetDevicePointer(&host_ring_devptr, host_ring, 0));

    // Allocate device-memory ack slots.
    CUdeviceptr d_ack_slots = 0;
    CHECK_CU(cuMemAlloc(&d_ack_slots, kRingSize * sizeof(DevAckSlot)));
    CHECK_CU(cuMemsetD8(d_ack_slots, 0, kRingSize * sizeof(DevAckSlot)));

    // Allocate 256 MiB host source pool (2 MiB-aligned mmap + cuMemHostRegister)
    // and 256 MiB device VMM destination pool.
    const size_t pool_bytes = 256ULL * 1024ULL * 1024ULL;
    const size_t slot_stride = 18ULL * 1024ULL * 1024ULL; // >= 17,694,720 B, multiple of 2 MiB
    const int num_data_slots = static_cast<int>(pool_bytes / slot_stride);

    size_t src_raw_sz = pool_bytes + align_2m;
    void *src_raw = mmap(nullptr, src_raw_sz, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (src_raw == MAP_FAILED) {
        perror("mmap src");
        return 1;
    }
    uintptr_t src_aligned =
        (reinterpret_cast<uintptr_t>(src_raw) + align_2m - 1) & ~(align_2m - 1);
    uint8_t *host_src = reinterpret_cast<uint8_t *>(src_aligned);
    // Touch all pages so physical DRAM is allocated before pinning.
    for (size_t off = 0; off < pool_bytes; off += 4096) {
        host_src[off] = static_cast<uint8_t>((off >> 12) ^ 0x5A);
    }
    CHECK_CU(cuMemHostRegister(
        host_src, pool_bytes,
        CU_MEMHOSTREGISTER_DEVICEMAP | CU_MEMHOSTREGISTER_PORTABLE));

    CUmemAllocationProp vmm_prop = {};
    vmm_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    vmm_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    vmm_prop.location.id = dev;
    size_t gran = 0;
    CHECK_CU(cuMemGetAllocationGranularity(&gran, &vmm_prop,
                                           CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    size_t vmm_bytes = align_up(pool_bytes, gran);
    CUdeviceptr d_vmm = 0;
    CUmemGenericAllocationHandle vmm_handle = 0;
    CHECK_CU(cuMemAddressReserve(&d_vmm, vmm_bytes, gran, 0, 0));
    CHECK_CU(cuMemCreate(&vmm_handle, vmm_bytes, &vmm_prop, 0));
    CHECK_CU(cuMemMap(d_vmm, vmm_bytes, 0, vmm_handle, 0));
    CUmemAccessDesc access = {};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = dev;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    CHECK_CU(cuMemSetAccess(d_vmm, vmm_bytes, &access, 1));

    const std::vector<size_t> payloads = {
        0ULL, 4096ULL, 2457600ULL, 12582912ULL, 17694720ULL};
    std::vector<SignalMode> modes;
    if (can_wv64_v2) {
        modes.push_back(SignalMode::WriteValue64Dev);
        modes.push_back(SignalMode::WriteValue64Host);
    }
    modes.push_back(SignalMode::EventQueryHostStore);

    std::vector<DoorbellRunResult> all_results;

    CUdeviceptr d_rtt_ns = 0, d_timeouts = 0, d_mismatches = 0;
    const int kMaxMeas = 1000;
    CHECK_CU(cuMemAlloc(&d_rtt_ns, kMaxMeas * sizeof(unsigned long long)));
    CHECK_CU(cuMemAlloc(&d_timeouts, sizeof(unsigned long long)));
    CHECK_CU(cuMemAlloc(&d_mismatches, sizeof(unsigned long long)));

    for (SignalMode m : modes) {
        for (size_t payload : payloads) {
            fprintf(stderr, "Running doorbell mode=%s payload=%zu bytes...\n",
                    mode_name(m), payload);

            // Stamp sentinels for this payload size at head and tail of every source slot.
            if (payload >= 16) {
                for (int s = 0; s < num_data_slots; ++s) {
                    uint8_t *sp = host_src + static_cast<size_t>(s) * slot_stride;
                    uint64_t h_val = kMagicHead | static_cast<uint64_t>(s);
                    uint64_t t_val = kMagicTail | static_cast<uint64_t>(s);
                    memcpy(sp, &h_val, sizeof(uint64_t));
                    memcpy(sp + payload - 8, &t_val, sizeof(uint64_t));
                }
            }

            // Reset ring and device ack slots.
            memset(host_ring, 0, kRingSize * sizeof(HostRingSlot));
            CHECK_CU(cuMemsetD8(d_ack_slots, 0, kRingSize * sizeof(DevAckSlot)));
            CHECK_CU(cuMemsetD8(d_timeouts, 0, sizeof(unsigned long long)));
            CHECK_CU(cuMemsetD8(d_mismatches, 0, sizeof(unsigned long long)));

            const int warmup_iters = (payload < 100000) ? 100 : 20;
            const int measure_iters = (payload < 100000) ? 1000 : (payload < 5000000 ? 400 : 200);
            const int total_iters = warmup_iters + measure_iters;
            const int poll_dev_ack = (m == SignalMode::WriteValue64Dev) ? 1 : 0;

            std::vector<double> host_enq_us;
            std::vector<double> host_ev_wait_us;
            host_enq_us.reserve(measure_iters);
            host_ev_wait_us.reserve(measure_iters);

            std::atomic<bool> poller_ready{false};
            std::atomic<bool> host_timed_out{false};

            std::thread poller([&]() {
                pin_current_thread_to_core(2);
                CHECK_CU(cuCtxSetCurrent(primary_ctx));

                CUevent ev_done = nullptr;
                CHECK_CU(cuEventCreate(&ev_done, CU_EVENT_DISABLE_TIMING));

                poller_ready.store(true, std::memory_order_release);

                for (int iter = 0; iter < total_iters; ++iter) {
                    const uint64_t seq = static_cast<uint64_t>(iter + 1);
                    const int r = iter % kRingSize;
                    const int s = iter % num_data_slots;

                    double spin_start = now_mono_ns();
                    while (__atomic_load_n(&host_ring[r].req_seq,
                                           __ATOMIC_ACQUIRE) != seq) {
                        _mm_pause();
                        if ((now_mono_ns() - spin_start) > 5e9) {
                            host_timed_out.store(true, std::memory_order_release);
                            cuEventDestroy(ev_done);
                            return;
                        }
                    }

                    double t_seen = now_mono_ns();

                    if (payload > 0) {
                        size_t off = static_cast<size_t>(s) * slot_stride;
                        CHECK_CU(cuMemcpyHtoDAsync(d_vmm + off, host_src + off,
                                                   payload, stream_ce));
                    }

                    if (m == SignalMode::WriteValue64Dev) {
                        CUdeviceptr ack_addr =
                            d_ack_slots + static_cast<size_t>(r) * sizeof(DevAckSlot);
                        CHECK_CU(cuStreamWriteValue64(
                            stream_ce, ack_addr, seq,
                            CU_STREAM_WRITE_VALUE_DEFAULT));
                        double t_enq = now_mono_ns();
                        if (iter >= warmup_iters) {
                            host_enq_us.push_back((t_enq - t_seen) * 1e-3);
                        }
                    } else if (m == SignalMode::WriteValue64Host) {
                        CUdeviceptr ack_addr =
                            host_ring_devptr +
                            static_cast<size_t>(r) * sizeof(HostRingSlot) +
                            offsetof(HostRingSlot, host_ack_seq);
                        CHECK_CU(cuStreamWriteValue64(
                            stream_ce, ack_addr, seq,
                            CU_STREAM_WRITE_VALUE_DEFAULT));
                        double t_enq = now_mono_ns();
                        if (iter >= warmup_iters) {
                            host_enq_us.push_back((t_enq - t_seen) * 1e-3);
                        }
                    } else {
                        CHECK_CU(cuEventRecord(ev_done, stream_ce));
                        double t_enq = now_mono_ns();
                        while (true) {
                            CUresult q = cuEventQuery(ev_done);
                            if (q == CUDA_SUCCESS) break;
                            if (q != CUDA_ERROR_NOT_READY) {
                                CHECK_CU(q);
                            }
                            _mm_pause();
                        }
                        double t_ev = now_mono_ns();
                        __atomic_store_n(&host_ring[r].host_ack_seq, seq,
                                         __ATOMIC_RELEASE);
                        if (iter >= warmup_iters) {
                            host_enq_us.push_back((t_enq - t_seen) * 1e-3);
                            host_ev_wait_us.push_back((t_ev - t_enq) * 1e-3);
                        }
                    }
                }

                CHECK_CU(cuStreamSynchronize(stream_ce));
                CHECK_CU(cuEventDestroy(ev_done));
            });

            while (!poller_ready.load(std::memory_order_acquire)) {
                _mm_pause();
            }

            HostRingSlot *arg_ring =
                reinterpret_cast<HostRingSlot *>(host_ring_devptr);
            DevAckSlot *arg_dev_ack = reinterpret_cast<DevAckSlot *>(d_ack_slots);
            int arg_poll_dev = poll_dev_ack;
            uint8_t *arg_dst = reinterpret_cast<uint8_t *>(d_vmm);
            size_t arg_stride = slot_stride;
            int arg_nslots = num_data_slots;
            size_t arg_payload = payload;
            int arg_warm = warmup_iters;
            int arg_meas = measure_iters;
            unsigned long long *arg_rtt =
                reinterpret_cast<unsigned long long *>(d_rtt_ns);
            unsigned long long *arg_to =
                reinterpret_cast<unsigned long long *>(d_timeouts);
            unsigned long long *arg_mm =
                reinterpret_cast<unsigned long long *>(d_mismatches);

            void *kargs[] = {&arg_ring,    &arg_dev_ack, &arg_poll_dev,
                             &arg_dst,     &arg_stride,  &arg_nslots,
                             &arg_payload, &arg_warm,    &arg_meas,
                             &arg_rtt,     &arg_to,      &arg_mm};

            CHECK_CUDA_RT(cudaLaunchKernel(
                reinterpret_cast<const void *>(doorbell_rtt_kernel), dim3(1),
                dim3(1), kargs, 0, reinterpret_cast<cudaStream_t>(stream_gpu)));

            poller.join();
            CHECK_CU(cuStreamSynchronize(stream_gpu));

            std::vector<unsigned long long> raw_rtt_ns(measure_iters, 0);
            unsigned long long timeouts = 0, mismatches = 0;
            CHECK_CU(cuMemcpyDtoH(raw_rtt_ns.data(), d_rtt_ns,
                                  measure_iters * sizeof(unsigned long long)));
            CHECK_CU(cuMemcpyDtoH(&timeouts, d_timeouts, sizeof(timeouts)));
            CHECK_CU(cuMemcpyDtoH(&mismatches, d_mismatches, sizeof(mismatches)));

            std::vector<double> rtt_us;
            rtt_us.reserve(measure_iters);
            for (int i = 0; i < measure_iters; ++i) {
                rtt_us.push_back(static_cast<double>(raw_rtt_ns[i]) * 1e-3);
            }

            DoorbellRunResult rr;
            rr.mode = mode_name(m);
            rr.payload_bytes = payload;
            rr.gpu_rtt_us = compute_stats(rtt_us);
            rr.host_enqueue_us = compute_stats(host_enq_us);
            rr.host_event_wait_us = compute_stats(host_ev_wait_us);
            rr.timeouts = timeouts;
            rr.data_mismatches = mismatches;
            rr.host_timed_out = host_timed_out.load();
            if (payload > 0 && rr.gpu_rtt_us.p50_us > 0.0) {
                rr.effective_gb_s_at_p50 =
                    (static_cast<double>(payload) / (rr.gpu_rtt_us.p50_us * 1e-6)) /
                    1e9;
            }
            all_results.push_back(rr);
        }
    }

    // Emit JSON.
    std::ostringstream json;
    json << std::fixed << std::setprecision(4);
    json << "{\n"
         << "  \"device_name\": \"" << dev_name << "\",\n"
         << "  \"pci_bus_id\": \"" << pci_bus_id << "\",\n"
         << "  \"can_use_64_bit_stream_mem_ops\": " << can_wv64_v2 << ",\n"
         << "  \"globaltimer_calibration\": {\n"
         << "    \"gpu_delta_ns\": " << gpu_cal_dt_ns << ",\n"
         << "    \"host_delta_ns\": " << host_cal_dt_ns << ",\n"
         << "    \"gpu_to_host_ratio\": " << timer_ratio << "\n"
         << "  },\n"
         << "  \"runs\": [\n";
    for (size_t i = 0; i < all_results.size(); ++i) {
        const auto &r = all_results[i];
        json << "    {"
             << "\"mode\": \"" << r.mode << "\", "
             << "\"payload_bytes\": " << r.payload_bytes << ", "
             << "\"timeouts\": " << r.timeouts << ", "
             << "\"host_timed_out\": " << (r.host_timed_out ? "true" : "false")
             << ", "
             << "\"data_mismatches\": " << r.data_mismatches << ", "
             << "\"effective_gb_s_at_p50\": " << r.effective_gb_s_at_p50 << ", "
             << "\"gpu_rtt_us\": " << stats_json(r.gpu_rtt_us) << ", "
             << "\"host_enqueue_us\": " << stats_json(r.host_enqueue_us) << ", "
             << "\"host_event_wait_us\": " << stats_json(r.host_event_wait_us)
             << "}" << (i + 1 < all_results.size() ? "," : "") << "\n";
    }
    json << "  ]\n}\n";

    std::string out_str = json.str();
    if (!output_path.empty()) {
        std::ofstream ofs(output_path);
        ofs << out_str;
    }
    printf("%s", out_str.c_str());

    CHECK_CU(cuMemFree(d_rtt_ns));
    CHECK_CU(cuMemFree(d_timeouts));
    CHECK_CU(cuMemFree(d_mismatches));
    CHECK_CU(cuMemFree(d_ack_slots));
    CHECK_CU(cuMemUnmap(d_vmm, vmm_bytes));
    CHECK_CU(cuMemRelease(vmm_handle));
    CHECK_CU(cuMemAddressFree(d_vmm, vmm_bytes));
    CHECK_CU(cuMemHostUnregister(host_src));
    munmap(src_raw, src_raw_sz);
    CHECK_CU(cuMemHostUnregister(host_ring));
    munmap(ring_raw, ring_raw_sz);
    CHECK_CU(cuStreamDestroy(stream_gpu));
    CHECK_CU(cuStreamDestroy(stream_ce));
    return 0;
}
