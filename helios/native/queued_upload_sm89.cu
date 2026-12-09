/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Rebuild from helios/native with CUDA 13.3:
// nvcc -std=c++17 -arch=sm_89 -O3 --cubin queued_upload_sm89.cu -o queued_upload_sm89.cubin
#include <cuda/atomic>
#include <stdint.h>

extern "C" __global__ void copy_mapped_bytes(unsigned char *dst, const unsigned char *src, uint64_t count) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i < count; i += (uint64_t)blockDim.x * gridDim.x) {
        dst[i] = src[i];
    }
}

// One thread leaves the rest of the GPU available to the graph publishing the row request.
extern "C" __global__ void wait_embedding_generation(uint32_t *flag, uint32_t expected) {
    cuda::atomic_ref<uint32_t, cuda::thread_scope_system> ready(*flag);
    while (ready.load(cuda::memory_order_acquire) != expected) {
        __nanosleep(256);
    }
}
