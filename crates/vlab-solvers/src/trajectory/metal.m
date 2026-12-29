// Synchronous Metal bridge with cached device, shader library, pipelines and command queue.
// All arrays belong to Rust and are copied into shared buffers before dispatch.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>

static int fail(char *message, size_t size, NSString *reason) {
    snprintf(message, size, "%s", reason.UTF8String ?: "Metal operation failed");
    return 1;
}

typedef struct {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> encode_pipe;
    id<MTLComputePipelineState> encode_ext_pipe;
    id<MTLComputePipelineState> ptx_pipe;
    NSString *init_error;
} MetalContext;

static MetalContext *get_context(const char *shader, size_t length) {
    static MetalContext ctx;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        ctx.device = MTLCreateSystemDefaultDevice();
        if (!ctx.device) {
            ctx.init_error = @"no Metal device";
            return;
        }
        NSString *code = [[NSString alloc] initWithBytes:shader length:length encoding:NSUTF8StringEncoding];
        MTLCompileOptions *options = [MTLCompileOptions new];
#if __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
        if (@available(macOS 15.0, *)) {
            options.mathMode = MTLMathModeSafe;
        } else
#endif
        {
            options.fastMathEnabled = NO;
        }
        NSError *error = nil;
        id<MTLLibrary> lib = [ctx.device newLibraryWithSource:code options:options error:&error];
        if (!lib) {
            ctx.init_error = error.localizedDescription ?: @"Metal shader compilation failed";
            return;
        }
        NSArray<NSString *> *names = @[@"encode", @"encode_extended", @"ptx_excite"];
        id<MTLComputePipelineState> pipes[3] = {nil, nil, nil};
        for (int i = 0; i < 3; ++i) {
            id<MTLFunction> fn = [lib newFunctionWithName:names[i]];
            if (!fn) {
                ctx.init_error = [NSString stringWithFormat:@"Metal function %@ is missing", names[i]];
                return;
            }
            pipes[i] = [ctx.device newComputePipelineStateWithFunction:fn error:&error];
            if (!pipes[i]) {
                ctx.init_error = error.localizedDescription ?: @"Metal pipeline creation failed";
                return;
            }
        }
        if (pipes[0].maxTotalThreadsPerThreadgroup < 128 || pipes[1].maxTotalThreadsPerThreadgroup < 128) {
            ctx.init_error = @"unsupported Metal threadgroup size";
            return;
        }
        ctx.encode_pipe = pipes[0];
        ctx.encode_ext_pipe = pipes[1];
        ctx.ptx_pipe = pipes[2];
        ctx.queue = [ctx.device newCommandQueue];
        if (!ctx.queue) {
            ctx.init_error = @"could not create Metal command queue";
        }
    });
    return &ctx;
}

static id<MTLBuffer> make_buf(id<MTLDevice> device, const void *ptr, size_t bytes) {
    if (bytes == 0) {
        // Metal requires nonzero buffer length; allocate a 16-byte dummy buffer.
        return [device newBufferWithLength:16 options:MTLResourceStorageModeShared];
    }
    return [device newBufferWithBytes:ptr length:bytes options:MTLResourceStorageModeShared];
}

int vlab_encode(const char *shader, size_t length, uint32_t n, uint32_t m, uint32_t channels,
                const float *points, const float *decay, const float *source,
                const float *samples, float *result, char *message, size_t size) {
    @autoreleasepool {
        MetalContext *ctx = get_context(shader, length);
        if (ctx->init_error) return fail(message, size, ctx->init_error);
        id<MTLCommandBuffer> command = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!encoder) return fail(message, size, @"failed to create Metal command encoder");
        [encoder setComputePipelineState:ctx->encode_pipe];
        const float *data[] = {points, decay, source, samples};
        const size_t counts[] = {4ul * n, n, 2ul * n * channels, 4ul * m};
        for (NSUInteger j = 0; j < 4; ++j) {
            id<MTLBuffer> buffer = make_buf(ctx->device, data[j], counts[j] * sizeof(float));
            if (!buffer) {
                [encoder endEncoding];
                return fail(message, size, @"could not allocate Metal input buffer");
            }
            [encoder setBuffer:buffer offset:0 atIndex:j];
        }
        const size_t bytes = 2ul * m * channels * sizeof(float);
        id<MTLBuffer> out = [ctx->device newBufferWithLength:bytes > 0 ? bytes : 16
                                                     options:MTLResourceStorageModeShared];
        if (!out) {
            [encoder endEncoding];
            return fail(message, size, @"could not allocate Metal output buffer");
        }
        [encoder setBuffer:out offset:0 atIndex:4];
        const uint32_t shape[2] = {n, channels};
        [encoder setBytes:shape length:sizeof(shape) atIndex:5];
        [encoder dispatchThreadgroups:MTLSizeMake(m, (channels + 7) / 8, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted)
            return fail(message, size, command.error.localizedDescription);
        memcpy(result, out.contents, bytes);
        return 0;
    }
}

typedef struct {
    uint32_t n;
    uint32_t channels;
    uint32_t m;
    uint32_t n_dyn;
    uint32_t has_maxwell;
    float maxwell_scale;
    float alpha;
    float alpha_comp;
} ExtendedParamsC;

int vlab_encode_extended(const char *shader, size_t length,
                         const ExtendedParamsC *params,
                         const float *mapped_b0,
                         const float *orig_r2,
                         const float *source,
                         const float *samples,
                         const float *b0_eddy,
                         const float *maxwell,
                         const float *dyn_sens,
                         const float *dyn_int,
                         float *result,
                         char *message, size_t size) {
    @autoreleasepool {
        MetalContext *ctx = get_context(shader, length);
        if (ctx->init_error) return fail(message, size, ctx->init_error);
        id<MTLCommandBuffer> command = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!encoder) return fail(message, size, @"failed to create Metal command encoder");
        [encoder setComputePipelineState:ctx->encode_ext_pipe];
        const size_t n = params->n, m = params->m, c = params->channels, nd = params->n_dyn;
        const void *ptrs[] = {mapped_b0, orig_r2, source, samples, b0_eddy, maxwell, dyn_sens, dyn_int};
        const size_t bytes_arr[] = {
            4ul * n * sizeof(float),
            4ul * n * sizeof(float),
            2ul * n * c * sizeof(float),
            4ul * m * sizeof(float),
            m * sizeof(float),
            (params->has_maxwell ? 6ul * m : 0ul) * sizeof(float),
            nd * n * sizeof(float),
            nd * m * sizeof(float),
        };
        for (NSUInteger j = 0; j < 8; ++j) {
            id<MTLBuffer> buf = make_buf(ctx->device, ptrs[j], bytes_arr[j]);
            if (!buf) {
                [encoder endEncoding];
                return fail(message, size, @"could not allocate Metal extended buffer");
            }
            [encoder setBuffer:buf offset:0 atIndex:j];
        }
        const size_t out_bytes = 2ul * m * c * sizeof(float);
        id<MTLBuffer> out = [ctx->device newBufferWithLength:out_bytes > 0 ? out_bytes : 16
                                                     options:MTLResourceStorageModeShared];
        if (!out) {
            [encoder endEncoding];
            return fail(message, size, @"could not allocate Metal output buffer");
        }
        [encoder setBuffer:out offset:0 atIndex:8];
        [encoder setBytes:params length:sizeof(ExtendedParamsC) atIndex:9];
        [encoder dispatchThreadgroups:MTLSizeMake(m, (c + 7) / 8, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted)
            return fail(message, size, command.error.localizedDescription);
        memcpy(result, out.contents, out_bytes);
        return 0;
    }
}

typedef struct {
    uint32_t n;
    uint32_t samples;
    uint32_t channels;
    uint32_t has_grad;
    uint32_t substeps;
    float dt_sub;
    float e1_half;
    float e2_half;
    float rec_half;
    float gamma_hz_per_t;
} PtxGpuParamsC;

int vlab_ptx_excite_gpu(const char *shader, size_t length,
                        const PtxGpuParamsC *params,
                        const float *xyz_b0,
                        const float *hz_per_volt,
                        const float *volts,
                        const float *grad_eddy,
                        float *out_m,
                        char *message, size_t size) {
    @autoreleasepool {
        MetalContext *ctx = get_context(shader, length);
        if (ctx->init_error) return fail(message, size, ctx->init_error);
        id<MTLCommandBuffer> command = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
        if (!encoder) return fail(message, size, @"failed to create Metal command encoder");
        [encoder setComputePipelineState:ctx->ptx_pipe];
        const size_t n = params->n, s = params->samples, c = params->channels;
        const void *ptrs[] = {xyz_b0, hz_per_volt, volts, grad_eddy};
        const size_t bytes_arr[] = {
            4ul * n * sizeof(float),
            2ul * n * c * sizeof(float),
            2ul * s * c * sizeof(float),
            (params->has_grad ? 4ul * s : 0ul) * sizeof(float),
        };
        for (NSUInteger j = 0; j < 4; ++j) {
            id<MTLBuffer> buf = make_buf(ctx->device, ptrs[j], bytes_arr[j]);
            if (!buf) {
                [encoder endEncoding];
                return fail(message, size, @"could not allocate Metal pTx buffer");
            }
            [encoder setBuffer:buf offset:0 atIndex:j];
        }
        const size_t out_bytes = 4ul * n * sizeof(float);
        id<MTLBuffer> out = [ctx->device newBufferWithLength:out_bytes > 0 ? out_bytes : 16
                                                     options:MTLResourceStorageModeShared];
        if (!out) {
            [encoder endEncoding];
            return fail(message, size, @"could not allocate Metal pTx output buffer");
        }
        [encoder setBuffer:out offset:0 atIndex:4];
        [encoder setBytes:params length:sizeof(PtxGpuParamsC) atIndex:5];
        const NSUInteger tg = MIN((NSUInteger)256, ctx->ptx_pipe.maxTotalThreadsPerThreadgroup);
        const NSUInteger groups = (n + tg - 1) / tg;
        [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [encoder endEncoding];
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted)
            return fail(message, size, command.error.localizedDescription);
        memcpy(out_m, out.contents, out_bytes);
        return 0;
    }
}
