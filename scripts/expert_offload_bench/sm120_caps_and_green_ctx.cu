// SM120 device, driver, VMM, stream-memory-operation, and Green Context
// capability probe via the CUDA Driver API (libcuda.so.1).
//
// Builds with:
//   nvcc -O3 -arch=sm_120 sm120_caps_and_green_ctx.cu -o sm120_caps_and_green_ctx -lcuda

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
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

static const char *cu_err_name(CUresult err) {
    const char *name = nullptr;
    if (cuGetErrorName(err, &name) == CUDA_SUCCESS && name != nullptr) {
        return name;
    }
    return "CUDA_ERROR_UNKNOWN";
}

// Each block records its physical SM ID and holds the SM briefly so concurrent
// blocks spread across all SMs owned by the launching green context.
__global__ void collect_smids_kernel(unsigned int *out_smids, int hold_cycles) {
    if (threadIdx.x == 0) {
        unsigned int smid = 0;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
        out_smids[blockIdx.x] = smid;
    }
    // Brief busy-wait keeps blocks resident long enough to populate every SM
    // in the partition without delaying kernel completion materially.
    unsigned long long t0 = clock64();
    while ((clock64() - t0) < static_cast<unsigned long long>(hold_cycles)) {
        // spin
    }
}

__global__ void verify_u64_kernel(const unsigned long long *ptr,
                                  unsigned long long *out_val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        unsigned long long v = 0;
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];"
                     : "=l"(v)
                     : "l"(ptr)
                     : "memory");
        *out_val = v;
    }
}

static std::vector<unsigned int> probe_green_ctx_smids(CUgreenCtx gctx,
                                                       int num_blocks) {
    CUstream stream = nullptr;
    CHECK_CU(cuGreenCtxStreamCreate(&stream, gctx, CU_STREAM_NON_BLOCKING, 0));

    CUdeviceptr d_smids = 0;
    CHECK_CU(cuMemAlloc(&d_smids, num_blocks * sizeof(unsigned int)));
    CHECK_CU(cuMemsetD32(d_smids, 0xFFFFFFFFu, num_blocks));

    unsigned int *raw_ptr = reinterpret_cast<unsigned int *>(d_smids);
    int hold_cycles = 2000000;
    void *args[] = {&raw_ptr, &hold_cycles};

    // Launch via cudaLaunchKernel on the green-context CUstream.
    cudaError_t rt_err =
        cudaLaunchKernel(reinterpret_cast<const void *>(collect_smids_kernel),
                         dim3(num_blocks), dim3(32), args, 0,
                         reinterpret_cast<cudaStream_t>(stream));
    if (rt_err != cudaSuccess) {
        fprintf(stderr, "cudaLaunchKernel on green ctx stream failed: %s\n",
                cudaGetErrorString(rt_err));
        exit(1);
    }

    CHECK_CU(cuStreamSynchronize(stream));

    std::vector<unsigned int> host_smids(num_blocks, 0xFFFFFFFFu);
    CHECK_CU(cuMemcpyDtoH(host_smids.data(), d_smids,
                          num_blocks * sizeof(unsigned int)));

    CHECK_CU(cuMemFree(d_smids));
    CHECK_CU(cuStreamDestroy(stream));

    std::set<unsigned int> unique_set(host_smids.begin(), host_smids.end());
    return std::vector<unsigned int>(unique_set.begin(), unique_set.end());
}

static std::string vec_to_json(const std::vector<unsigned int> &v) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i > 0) oss << ", ";
        oss << v[i];
    }
    oss << "]";
    return oss.str();
}

static std::string sm_resource_json(const CUdevResource &res) {
    std::ostringstream oss;
    if (res.type != CU_DEV_RESOURCE_TYPE_SM) {
        oss << "{\"valid\": false, \"type\": " << static_cast<int>(res.type)
            << "}";
        return oss.str();
    }
    oss << "{"
        << "\"valid\": true, "
        << "\"sm_count\": " << res.sm.smCount << ", "
        << "\"min_sm_partition_size\": " << res.sm.minSmPartitionSize << ", "
        << "\"sm_coscheduled_alignment\": " << res.sm.smCoscheduledAlignment
        << ", "
        << "\"flags\": " << res.sm.flags << ", "
        << "\"locality_domain_id\": " << res.sm.localityDomainId << "}";
    return oss.str();
}

struct SplitExperimentResult {
    std::string name;
    CUresult split_status = CUDA_SUCCESS;
    CUdevResource worker{};
    CUdevResource compute{};
    CUdevResource remainder{};
    bool green_ctx_created = false;
    CUresult desc_status = CUDA_SUCCESS;
    CUresult create_status = CUDA_SUCCESS;
    CUdevResource worker_ctx_res{};
    CUdevResource compute_ctx_res{};
    std::vector<unsigned int> worker_observed_smids;
    std::vector<unsigned int> compute_observed_smids;
    bool smids_disjoint = false;
};

static SplitExperimentResult run_structured_split(
    const std::string &name, CUdevice dev, const CUdevResource &input_sm,
    CU_DEV_SM_RESOURCE_GROUP_PARAMS g0, CU_DEV_SM_RESOURCE_GROUP_PARAMS g1) {
    SplitExperimentResult r;
    r.name = name;

    CUdevResource out_groups[2];
    memset(out_groups, 0, sizeof(out_groups));
    memset(&r.remainder, 0, sizeof(r.remainder));
    CU_DEV_SM_RESOURCE_GROUP_PARAMS params[2] = {g0, g1};

    r.split_status = cuDevSmResourceSplit(out_groups, 2, &input_sm,
                                          &r.remainder, 0, params);
    if (r.split_status != CUDA_SUCCESS) {
        return r;
    }

    r.worker = out_groups[0];
    r.compute = out_groups[1];

    CUdevResourceDesc desc_w = nullptr;
    CUdevResourceDesc desc_c = nullptr;
    r.desc_status = cuDevResourceGenerateDesc(&desc_w, &r.worker, 1);
    if (r.desc_status != CUDA_SUCCESS) {
        return r;
    }
    r.desc_status = cuDevResourceGenerateDesc(&desc_c, &r.compute, 1);
    if (r.desc_status != CUDA_SUCCESS) {
        return r;
    }

    CUgreenCtx gctx_w = nullptr;
    CUgreenCtx gctx_c = nullptr;
    r.create_status = cuGreenCtxCreate(&gctx_w, desc_w, dev,
                                       CU_GREEN_CTX_DEFAULT_STREAM);
    if (r.create_status != CUDA_SUCCESS) {
        return r;
    }
    r.create_status = cuGreenCtxCreate(&gctx_c, desc_c, dev,
                                       CU_GREEN_CTX_DEFAULT_STREAM);
    if (r.create_status != CUDA_SUCCESS) {
        cuGreenCtxDestroy(gctx_w);
        return r;
    }
    r.green_ctx_created = true;

    CHECK_CU(cuGreenCtxGetDevResource(gctx_w, &r.worker_ctx_res,
                                      CU_DEV_RESOURCE_TYPE_SM));
    CHECK_CU(cuGreenCtxGetDevResource(gctx_c, &r.compute_ctx_res,
                                      CU_DEV_RESOURCE_TYPE_SM));

    // Launch enough concurrent blocks to occupy all SMs in each partition.
    r.worker_observed_smids =
        probe_green_ctx_smids(gctx_w, static_cast<int>(r.worker.sm.smCount * 8));
    r.compute_observed_smids = probe_green_ctx_smids(
        gctx_c, static_cast<int>(r.compute.sm.smCount * 8));

    std::set<unsigned int> w_set(r.worker_observed_smids.begin(),
                                 r.worker_observed_smids.end());
    r.smids_disjoint = true;
    for (unsigned int id : r.compute_observed_smids) {
        if (w_set.count(id)) {
            r.smids_disjoint = false;
            break;
        }
    }

    CHECK_CU(cuGreenCtxDestroy(gctx_w));
    CHECK_CU(cuGreenCtxDestroy(gctx_c));
    return r;
}

static std::string split_exp_to_json(const SplitExperimentResult &r) {
    std::ostringstream oss;
    oss << "{"
        << "\"name\": \"" << r.name << "\", "
        << "\"split_status\": \"" << cu_err_name(r.split_status) << "\", "
        << "\"succeeded\": " << (r.split_status == CUDA_SUCCESS ? "true" : "false");
    if (r.split_status == CUDA_SUCCESS) {
        oss << ", \"worker_resource\": " << sm_resource_json(r.worker)
            << ", \"compute_resource\": " << sm_resource_json(r.compute)
            << ", \"remainder_resource\": " << sm_resource_json(r.remainder)
            << ", \"desc_status\": \"" << cu_err_name(r.desc_status) << "\""
            << ", \"create_status\": \"" << cu_err_name(r.create_status) << "\""
            << ", \"green_ctx_created\": "
            << (r.green_ctx_created ? "true" : "false");
        if (r.green_ctx_created) {
            oss << ", \"worker_ctx_resource\": "
                << sm_resource_json(r.worker_ctx_res)
                << ", \"compute_ctx_resource\": "
                << sm_resource_json(r.compute_ctx_res)
                << ", \"worker_observed_smid_count\": "
                << r.worker_observed_smids.size()
                << ", \"compute_observed_smid_count\": "
                << r.compute_observed_smids.size()
                << ", \"worker_observed_smids\": "
                << vec_to_json(r.worker_observed_smids)
                << ", \"smids_disjoint\": "
                << (r.smids_disjoint ? "true" : "false");
        }
    }
    oss << "}";
    return oss.str();
}

int main(int argc, char **argv) {
    std::string output_path;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--output") == 0 && i + 1 < argc) {
            output_path = argv[++i];
        }
    }

    CHECK_CU(cuInit(0));

    int dev_count = 0;
    CHECK_CU(cuDeviceGetCount(&dev_count));
    if (dev_count < 1) {
        fprintf(stderr, "No CUDA devices visible.\n");
        return 1;
    }

    CUdevice dev = 0;
    CHECK_CU(cuDeviceGet(&dev, 0));

    CUcontext primary_ctx = nullptr;
    CHECK_CU(cuDevicePrimaryCtxRetain(&primary_ctx, dev));
    CHECK_CU(cuCtxSetCurrent(primary_ctx));

    int driver_version = 0;
    CHECK_CU(cuDriverGetVersion(&driver_version));

    char dev_name[256] = {0};
    CHECK_CU(cuDeviceGetName(dev_name, sizeof(dev_name), dev));

    char pci_bus_id[64] = {0};
    CHECK_CU(cuDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), dev));

    size_t total_mem_bytes = 0;
    CHECK_CU(cuDeviceTotalMem(&total_mem_bytes, dev));

    auto get_attr = [&](CUdevice_attribute attr) -> int {
        int val = 0;
        CHECK_CU(cuDeviceGetAttribute(&val, attr, dev));
        return val;
    };

    int cc_major = get_attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR);
    int cc_minor = get_attr(CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR);
    int sm_count = get_attr(CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT);
    int async_engine_count = get_attr(CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT);
    int stream_mem_ops_v1 =
        get_attr(CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1);
    int stream_mem_ops_64_v1 =
        get_attr(CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS_V1);
    int stream_mem_ops_64 =
        get_attr(CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS);
    int can_flush_remote_writes =
        get_attr(CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES);
    int unified_addressing = get_attr(CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING);
    int can_map_host_memory =
        get_attr(CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY);
    int host_register_supported =
        get_attr(CU_DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED);
    int vmm_supported =
        get_attr(CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED);
    int dma_buf_supported = get_attr(CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED);
    int l2_cache_bytes = get_attr(CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE);
    int mem_bus_width_bits =
        get_attr(CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH);
    int mem_clock_khz = get_attr(CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE);
    int max_threads_per_sm =
        get_attr(CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR);
    int max_blocks_per_sm =
        get_attr(CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR);

    // VMM allocation granularity (minimum and recommended).
    CUmemAllocationProp vmm_prop = {};
    vmm_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    vmm_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    vmm_prop.location.id = dev;

    size_t vmm_granularity_min = 0;
    size_t vmm_granularity_rec = 0;
    CHECK_CU(cuMemGetAllocationGranularity(&vmm_granularity_min, &vmm_prop,
                                           CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    CHECK_CU(cuMemGetAllocationGranularity(
        &vmm_granularity_rec, &vmm_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));

    // Functional probe of cuStreamWriteValue64 on device memory and mapped-host memory.
    CUstream probe_stream = nullptr;
    CHECK_CU(cuStreamCreate(&probe_stream, CU_STREAM_NON_BLOCKING));

    CUdeviceptr d_flag = 0;
    CUdeviceptr d_readback = 0;
    CHECK_CU(cuMemAlloc(&d_flag, sizeof(uint64_t)));
    CHECK_CU(cuMemAlloc(&d_readback, sizeof(uint64_t)));
    CHECK_CU(cuMemsetD8(d_flag, 0, sizeof(uint64_t)));
    CHECK_CU(cuMemsetD8(d_readback, 0, sizeof(uint64_t)));

    const uint64_t sentinel_dev = 0x1122334455667788ULL;
    CUresult wv64_dev_status = cuStreamWriteValue64(
        probe_stream, d_flag, sentinel_dev, CU_STREAM_WRITE_VALUE_DEFAULT);
    bool wv64_dev_verified = false;
    if (wv64_dev_status == CUDA_SUCCESS) {
        const unsigned long long *flag_ptr =
            reinterpret_cast<const unsigned long long *>(d_flag);
        unsigned long long *out_ptr =
            reinterpret_cast<unsigned long long *>(d_readback);
        void *args[] = {&flag_ptr, &out_ptr};
        cudaLaunchKernel(reinterpret_cast<const void *>(verify_u64_kernel),
                         dim3(1), dim3(1), args, 0,
                         reinterpret_cast<cudaStream_t>(probe_stream));
        CHECK_CU(cuStreamSynchronize(probe_stream));
        uint64_t got = 0;
        CHECK_CU(cuMemcpyDtoH(&got, d_readback, sizeof(uint64_t)));
        wv64_dev_verified = (got == sentinel_dev);
    }

    uint64_t *h_flag = nullptr;
    CHECK_CU(cuMemHostAlloc(reinterpret_cast<void **>(&h_flag), 4096,
                            CU_MEMHOSTALLOC_DEVICEMAP |
                                CU_MEMHOSTALLOC_PORTABLE));
    *h_flag = 0;
    CUdeviceptr h_flag_devptr = 0;
    CHECK_CU(cuMemHostGetDevicePointer(&h_flag_devptr, h_flag, 0));

    const uint64_t sentinel_host = 0x8877665544332211ULL;
    CUresult wv64_host_status = cuStreamWriteValue64(
        probe_stream, h_flag_devptr, sentinel_host,
        CU_STREAM_WRITE_VALUE_DEFAULT);
    bool wv64_host_verified = false;
    if (wv64_host_status == CUDA_SUCCESS) {
        CHECK_CU(cuStreamSynchronize(probe_stream));
        wv64_host_verified =
            (__atomic_load_n(h_flag, __ATOMIC_ACQUIRE) == sentinel_host);
    }

    CHECK_CU(cuMemFreeHost(h_flag));
    CHECK_CU(cuMemFree(d_flag));
    CHECK_CU(cuMemFree(d_readback));
    CHECK_CU(cuStreamDestroy(probe_stream));

    // Query device SM resource for Green Contexts.
    CUdevResource dev_sm_res;
    memset(&dev_sm_res, 0, sizeof(dev_sm_res));
    CUresult dev_res_status =
        cuDeviceGetDevResource(dev, &dev_sm_res, CU_DEV_RESOURCE_TYPE_SM);

    // Run Green Context SM split experiments.
    std::vector<SplitExperimentResult> splits;
    CUresult split_by_count_status = CUDA_ERROR_NOT_SUPPORTED;
    CUdevResource sbc_group{};
    CUdevResource sbc_rem{};
    unsigned int sbc_nb_groups = 1;

    if (dev_res_status == CUDA_SUCCESS) {
        // 1) Default coscheduling: 8-SM worker + discovery-mode structured compute.
        CU_DEV_SM_RESOURCE_GROUP_PARAMS g0_def{};
        g0_def.smCount = 8;
        g0_def.coscheduledSmCount = 0;
        CU_DEV_SM_RESOURCE_GROUP_PARAMS g1_def{};
        g1_def.smCount = 0;
        g1_def.coscheduledSmCount = 0;
        splits.push_back(run_structured_split(
            "structured_8sm_plus_remaining_default_cosched", dev, dev_sm_res,
            g0_def, g1_def));

        // 2) Default coscheduling + BACKFILL on compute group to reclaim any non-multiple remainder.
        CU_DEV_SM_RESOURCE_GROUP_PARAMS g1_backfill{};
        g1_backfill.smCount = 0;
        g1_backfill.coscheduledSmCount = 0;
        g1_backfill.flags = CU_DEV_SM_RESOURCE_GROUP_BACKFILL;
        splits.push_back(run_structured_split(
            "structured_8sm_plus_remaining_default_cosched_backfill", dev,
            dev_sm_res, g0_def, g1_backfill));

        // 3) Explicit coscheduledSmCount=8 (no backfill) -> checks strict 8-SM alignment on 188 SMs.
        CU_DEV_SM_RESOURCE_GROUP_PARAMS g0_c8{};
        g0_c8.smCount = 8;
        g0_c8.coscheduledSmCount = 8;
        CU_DEV_SM_RESOURCE_GROUP_PARAMS g1_c8{};
        g1_c8.smCount = 0;
        g1_c8.coscheduledSmCount = 8;
        splits.push_back(run_structured_split(
            "structured_8sm_plus_remaining_cosched8", dev, dev_sm_res, g0_c8,
            g1_c8));

        // 4) Explicit coscheduledSmCount=8 with BACKFILL on compute group.
        CU_DEV_SM_RESOURCE_GROUP_PARAMS g1_c8_bf{};
        g1_c8_bf.smCount = 0;
        g1_c8_bf.coscheduledSmCount = 8;
        g1_c8_bf.flags = CU_DEV_SM_RESOURCE_GROUP_BACKFILL;
        splits.push_back(run_structured_split(
            "structured_8sm_plus_remaining_cosched8_backfill", dev, dev_sm_res,
            g0_c8, g1_c8_bf));

        // 5) Explicit coscheduledSmCount=4 (180 % 4 == 0).
        CU_DEV_SM_RESOURCE_GROUP_PARAMS g0_c4{};
        g0_c4.smCount = 8;
        g0_c4.coscheduledSmCount = 4;
        CU_DEV_SM_RESOURCE_GROUP_PARAMS g1_c4{};
        g1_c4.smCount = 0;
        g1_c4.coscheduledSmCount = 4;
        splits.push_back(run_structured_split(
            "structured_8sm_plus_remaining_cosched4", dev, dev_sm_res, g0_c4,
            g1_c4));

        // 6) Explicit coscheduledSmCount=2 for both partitions.
        CU_DEV_SM_RESOURCE_GROUP_PARAMS g0_c2{};
        g0_c2.smCount = 8;
        g0_c2.coscheduledSmCount = 2;
        CU_DEV_SM_RESOURCE_GROUP_PARAMS g1_c2{};
        g1_c2.smCount = 0;
        g1_c2.coscheduledSmCount = 2;
        splits.push_back(run_structured_split(
            "structured_8sm_plus_remaining_cosched2", dev, dev_sm_res, g0_c2,
            g1_c2));

        // 7) Explicit target (sm_count - 8) on compute group with default coscheduling.
        if (dev_sm_res.sm.smCount > 8) {
            CU_DEV_SM_RESOURCE_GROUP_PARAMS g1_exact{};
            g1_exact.smCount = dev_sm_res.sm.smCount - 8;
            g1_exact.coscheduledSmCount = 0;
            splits.push_back(run_structured_split(
                "structured_8sm_plus_exact_remaining_default_cosched", dev,
                dev_sm_res, g0_def, g1_exact));
        }

        // 5) Legacy cuDevSmResourceSplitByCount(minCount=8, nbGroups=1) + remainder.
        memset(&sbc_group, 0, sizeof(sbc_group));
        memset(&sbc_rem, 0, sizeof(sbc_rem));
        sbc_nb_groups = 1;
        split_by_count_status = cuDevSmResourceSplitByCount(
            &sbc_group, &sbc_nb_groups, &dev_sm_res, &sbc_rem, 0, 8);
    }

    // Emit JSON report.
    std::ostringstream json;
    json << "{\n"
         << "  \"visible_device_count\": " << dev_count << ",\n"
         << "  \"driver_version\": " << driver_version << ",\n"
         << "  \"device_name\": \"" << dev_name << "\",\n"
         << "  \"pci_bus_id\": \"" << pci_bus_id << "\",\n"
         << "  \"compute_capability\": \"" << cc_major << "." << cc_minor
         << "\",\n"
         << "  \"total_memory_bytes\": " << total_mem_bytes << ",\n"
         << "  \"attributes\": {\n"
         << "    \"CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT\": " << sm_count
         << ",\n"
         << "    \"CU_DEVICE_ATTRIBUTE_ASYNC_ENGINE_COUNT\": "
         << async_engine_count << ",\n"
         << "    \"CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_MEM_OPS_V1\": "
         << stream_mem_ops_v1 << ",\n"
         << "    \"CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS_V1\": "
         << stream_mem_ops_64_v1 << ",\n"
         << "    \"CU_DEVICE_ATTRIBUTE_CAN_USE_64_BIT_STREAM_MEM_OPS\": "
         << stream_mem_ops_64 << ",\n"
         << "    \"CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES\": "
         << can_flush_remote_writes << ",\n"
         << "    \"CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING\": "
         << unified_addressing << ",\n"
         << "    \"CU_DEVICE_ATTRIBUTE_CAN_MAP_HOST_MEMORY\": "
         << can_map_host_memory << ",\n"
         << "    \"CU_DEVICE_ATTRIBUTE_HOST_REGISTER_SUPPORTED\": "
         << host_register_supported << ",\n"
         << "    \"CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED\": "
         << vmm_supported << ",\n"
         << "    \"CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED\": "
         << dma_buf_supported << ",\n"
         << "    \"CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE\": " << l2_cache_bytes
         << ",\n"
         << "    \"CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH\": "
         << mem_bus_width_bits << ",\n"
         << "    \"CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE_KHZ\": "
         << mem_clock_khz << ",\n"
         << "    \"CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR\": "
         << max_threads_per_sm << ",\n"
         << "    \"CU_DEVICE_ATTRIBUTE_MAX_BLOCKS_PER_MULTIPROCESSOR\": "
         << max_blocks_per_sm << "\n"
         << "  },\n"
         << "  \"vmm_allocation_granularity\": {\n"
         << "    \"minimum_bytes\": " << vmm_granularity_min << ",\n"
         << "    \"recommended_bytes\": " << vmm_granularity_rec << "\n"
         << "  },\n"
         << "  \"stream_write_value64_probe\": {\n"
         << "    \"device_memory_status\": \"" << cu_err_name(wv64_dev_status)
         << "\",\n"
         << "    \"device_memory_verified\": "
         << (wv64_dev_verified ? "true" : "false") << ",\n"
         << "    \"mapped_host_memory_status\": \""
         << cu_err_name(wv64_host_status) << "\",\n"
         << "    \"mapped_host_memory_verified\": "
         << (wv64_host_verified ? "true" : "false") << "\n"
         << "  },\n"
         << "  \"green_context\": {\n"
         << "    \"device_sm_resource_status\": \""
         << cu_err_name(dev_res_status) << "\",\n"
         << "    \"device_sm_resource\": " << sm_resource_json(dev_sm_res)
         << ",\n"
         << "    \"split_by_count_8sm\": {\n"
         << "      \"status\": \"" << cu_err_name(split_by_count_status)
         << "\",\n"
         << "      \"nb_groups_returned\": " << sbc_nb_groups << ",\n"
         << "      \"group0\": " << sm_resource_json(sbc_group) << ",\n"
         << "      \"remainder\": " << sm_resource_json(sbc_rem) << "\n"
         << "    },\n"
         << "    \"structured_splits\": [\n";
    for (size_t i = 0; i < splits.size(); ++i) {
        json << "      " << split_exp_to_json(splits[i])
             << (i + 1 < splits.size() ? "," : "") << "\n";
    }
    json << "    ]\n"
         << "  }\n"
         << "}\n";

    std::string out_str = json.str();
    if (!output_path.empty()) {
        std::ofstream ofs(output_path);
        ofs << out_str;
    }
    printf("%s", out_str.c_str());

    CHECK_CU(cuDevicePrimaryCtxRelease(dev));
    return 0;
}
