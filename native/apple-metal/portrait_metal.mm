#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>
#include <mach/mach.h>
#include <cstdint>
#include <cstring>

// Packed RGB, not float3 (16-byte array stride). Match the CPU's B -> G -> R order.
static const char *source = R"metal(
#include <metal_stdlib>
using namespace metal;

kernel void trilinear(device const float *rgb [[buffer(0)]],
                      device const float *table [[buffer(1)]],
                      device float *out [[buffer(2)]],
                      constant float *params [[buffer(3)]],
                      constant uint &size [[buffer(4)]],
                      uint pixel [[thread_position_in_grid]]) {
    uint i = pixel * 3;
    uint base = 0, stride = 3;
    uint step[3];
    float f[3];
    for (uint c = 0; c < 3; ++c) {
        float coord = clamp((rgb[i+c] - params[c]) * params[3+c], 0.0f, float(size-1));
        uint lower = uint(coord);
        base += lower * stride;
        step[c] = lower + 1 < size ? stride : 0;
        f[c] = coord - float(lower);
        stride *= size;
    }
    for (uint c = 0; c < 3; ++c) {
        uint a = base + c, b = a + step[1], d = a + step[0], e = d + step[1];
        float v00 = table[a] * (1-f[2]) + table[a+step[2]] * f[2];
        float v01 = table[b] * (1-f[2]) + table[b+step[2]] * f[2];
        float v10 = table[d] * (1-f[2]) + table[d+step[2]] * f[2];
        float v11 = table[e] * (1-f[2]) + table[e+step[2]] * f[2];
        float v0 = v00 * (1-f[1]) + v01 * f[1];
        float v1 = v10 * (1-f[1]) + v11 * f[1];
        float mapped = clamp(v0 * (1-f[0]) + v1 * f[0], 0.0f, 1.0f);
        out[i+c] = rgb[i+c] + (mapped-rgb[i+c]) * params[6];
    }
}
)metal";

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> pipeline;

// This is a per-task counter, not an estimate based on the Core ML compute plan.
// Some virtual GPUs never update it, even when Metal commands are completing.
extern "C" int pc_task_gpu_counter(uint64_t *value) {
    task_power_info_v2_data_t info = {};
    mach_msg_type_number_t count = TASK_POWER_INFO_V2_COUNT;
    if (!value || task_info(mach_task_self(), TASK_POWER_INFO_V2,
                            reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS) return 1;
    *value = info.gpu_energy.task_gpu_utilisation;
    return 0;
}

// Reclaimable RAM is an estimate. Include inactive pages, exclude compressed pages.
extern "C" int pc_memory_info(uint64_t *available, uint64_t *footprint, uint64_t *peak) {
    if (!available || !footprint || !peak) return 1;
    vm_statistics64_data_t vm = {};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    mach_port_t host = mach_host_self();
    kern_return_t status = host_statistics64(host, HOST_VM_INFO64,
                                             reinterpret_cast<host_info64_t>(&vm), &count);
    mach_port_deallocate(mach_task_self(), host);
    if (status != KERN_SUCCESS) return 2;
    *available = (uint64_t(vm.free_count) + vm.inactive_count) * vm_page_size;
    task_vm_info_data_t info = {};
    count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO,
                  reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS) return 3;
    *footprint = info.phys_footprint;
    *peak = info.ledger_phys_footprint_peak;
    return 0;
}

// Query the device without forcing shader compilation at startup.
extern "C" int pc_metal_device_info(uint64_t *workingSet, uint64_t *allocated, int *bf16) {
    @autoreleasepool {
        id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
        if (!gpu || !gpu.hasUnifiedMemory) return 1;
        *workingSet = gpu.recommendedMaxWorkingSetSize;
        *allocated = gpu.currentAllocatedSize;
        *bf16 = [gpu supportsFamily:MTLGPUFamilyApple9] ? 1 : 0;
        return 0;
    }
}

static bool initialize() {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        device = MTLCreateSystemDefaultDevice();
        if (!device || !device.hasUnifiedMemory) return;
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.fastMathEnabled = NO;
        NSError *error = nil;
        id<MTLLibrary> library = [device newLibraryWithSource:[NSString stringWithUTF8String:source]
                                                     options:options error:&error];
        id<MTLFunction> function = [library newFunctionWithName:@"trilinear"];
        if (function) pipeline = [device newComputePipelineStateWithFunction:function error:&error];
        if (!pipeline) {
            NSLog(@"Portrait Craft Metal LUT: %@", error);
            return;
        }
        queue = [device newCommandQueue];
    });
    return queue && pipeline;
}

// The caller validates array lengths and supplies clipped, finite, contiguous float32 pixels.
extern "C" int pc_metal_lut(const float *rgb, const float *table, float *out,
                             const float *params, uint32_t size, size_t pixels, double *gpuMs) {
    @autoreleasepool {
        if (!rgb || !table || !out || !params || !gpuMs || size < 2 || size > 64 || !pixels) return 1;
        if (!initialize()) return 2;
        *gpuMs = 0;
        // Reuse at most 24 MiB of input/output buffers even for 60 MP files.
        const size_t capacity = MIN(pixels, size_t(1024 * 1024));
        const size_t bytes = capacity * 3 * sizeof(float);
        const size_t tableBytes = size_t(size) * size * size * 3 * sizeof(float);
        id<MTLBuffer> lut = [device newBufferWithBytes:table length:tableBytes
                                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> input = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> output = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (!lut || !input || !output) return 3;
        for (size_t offset = 0; offset < pixels; offset += capacity) {
            @autoreleasepool {
                size_t count = MIN(pixels - offset, capacity);
                std::memcpy(input.contents, rgb + offset * 3, count * 3 * sizeof(float));
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                if (!enc) return 4;
                [enc setComputePipelineState:pipeline];
                [enc setBuffer:input offset:0 atIndex:0];
                [enc setBuffer:lut offset:0 atIndex:1];
                [enc setBuffer:output offset:0 atIndex:2];
                [enc setBytes:params length:7 * sizeof(float) atIndex:3];
                [enc setBytes:&size length:sizeof(size) atIndex:4];
                NSUInteger width = MIN(pipeline.maxTotalThreadsPerThreadgroup, 256u);
                [enc dispatchThreads:MTLSizeMake(count, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                if (cmd.status != MTLCommandBufferStatusCompleted) return 5;
                *gpuMs += (cmd.GPUEndTime - cmd.GPUStartTime) * 1000.0;
                std::memcpy(out + offset * 3, output.contents, count * 3 * sizeof(float));
            }
        }
        return 0;
    }
}
