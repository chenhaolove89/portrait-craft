// Independent final interpolation and requantization for the SCHP lab.
// Fixed NCHW input [1,18,128,128] and output [1,18,512,512].
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>
#include <cstdint>
#include <cstring>

static const char *shader = R"metal(
#include <metal_stdlib>
using namespace metal;
kernel void finish_logits(device const float *x [[buffer(0)]],
                          device float *result [[buffer(1)]],
                          constant float4 *axis [[buffer(2)]],
                          constant float *cut [[buffer(3)]],
                          constant float *values [[buffer(4)]],
                          constant uint &mode [[buffer(5)]],
                          uint i [[thread_position_in_grid]]) {
    uint row = (i >> 9) & 511, col = i & 511, start = (i >> 18) * 16384;
    float4 a = axis[col], b = axis[row];
    uint top = start + uint(b.x) * 128, bottom = start + uint(b.y) * 128;
    float4 p = float4(x[top + uint(a.x)], x[top + uint(a.y)], x[bottom + uint(a.x)], x[bottom + uint(a.y)]);
    float4 w = float4(a.z, a.w, a.z, a.w) * float4(b.z, b.z, b.w, b.w);
    // Plain addition and explicit fused multiply-add have different rounding
    // on a quantization boundary. The lab compares against the actual CPU.
    float sum;
    switch (mode & 3) {
        case 1: sum = fma(p.x, w.x, p.y * w.y); break;
        case 2: sum = fma(p.y, w.y, p.x * w.x); break;
        default: sum = p.x * w.x + p.y * w.y; break;
    }
    sum = (mode & 4) ? fma(p.z, w.z, sum) : sum + p.z * w.z;
    sum = (mode & 8) ? fma(p.w, w.w, sum) : sum + p.w * w.w;
    if (mode & 16) {
        result[i] = sum;
    } else {
        // Each threshold is the first float mapping to the higher INT8 code.
        uint q = 0;
        for (uint step = 128; step > 0; step >>= 1) {
            uint next = q + step;
            if (next <= 255 && sum >= cut[next - 1]) q = next;
        }
        result[i] = values[q];
    }
}
)metal";

static id<MTLDevice> gpu;
static id<MTLCommandQueue> commands;
static id<MTLComputePipelineState> pipeline;

static bool prepare() {
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        gpu = MTLCreateSystemDefaultDevice();
        if (!gpu || !gpu.hasUnifiedMemory) return;
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.fastMathEnabled = NO;
        NSError *error = nil;
        id<MTLLibrary> library = [gpu newLibraryWithSource:[NSString stringWithUTF8String:shader]
                                                  options:options error:&error];
        id<MTLFunction> kernel = [library newFunctionWithName:@"finish_logits"];
        if (kernel) pipeline = [gpu newComputePipelineStateWithFunction:kernel error:&error];
        if (!pipeline) {
            NSLog(@"SCHP lab Metal error: %@", error);
            return;
        }
        commands = [gpu newCommandQueue];
    });
    return pipeline && commands;
}

// Use shared buffers and return only after the submitted command completed.
extern "C" int pc_test_schp(const float *src, float *dst, const float *coords,
                            const float *thresholds, const float *levels, uint32_t mode) {
    @autoreleasepool {
        if (!src || !dst || !coords || !thresholds || !levels || mode > 31 || (mode & 3) == 3) return 1;
        if (!prepare()) return 2;
        constexpr size_t count = 18 * 512 * 512;
        id<MTLBuffer> input = [gpu newBufferWithBytes:src length:18 * 128 * 128 * sizeof(float)
                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> output = [gpu newBufferWithLength:count * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> axis = [gpu newBufferWithBytes:coords length:512 * 4 * sizeof(float)
                                              options:MTLResourceStorageModeShared];
        if (!input || !output || !axis) return 3;
        id<MTLCommandBuffer> cmd = [commands commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return 4;
        [enc setComputePipelineState:pipeline];
        [enc setBuffer:input offset:0 atIndex:0];
        [enc setBuffer:output offset:0 atIndex:1];
        [enc setBuffer:axis offset:0 atIndex:2];
        [enc setBytes:thresholds length:255 * sizeof(float) atIndex:3];
        [enc setBytes:levels length:256 * sizeof(float) atIndex:4];
        [enc setBytes:&mode length:sizeof(mode) atIndex:5];
        NSUInteger width = MIN(pipeline.maxTotalThreadsPerThreadgroup, 256u);
        [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted) return 5;
        std::memcpy(dst, output.contents, count * sizeof(float));
        return 0;
    }
}
