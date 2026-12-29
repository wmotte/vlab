// Synchronous Apple Silicon Metal bridge for `vlab` GPU solvers:
// - `vlab_image_sim_gpu`: full 2D/3D 1-pool Bloch multi-coil k-space forward simulation
// - `vlab_mc_walk_gpu`: parallel 3D Monte-Carlo random-walk diffusion
// - `vlab_autodiff_bloch_vjp_gpu`: parallel 1-pool Bloch GRAPE forward + reverse-mode VJP
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdint.h>

static int fail_solver(char *message, size_t size, NSString *reason) {
    snprintf(message, size, "%s", reason.UTF8String ?: "Metal solver failed");
    return 1;
}

enum {
    PIPE_IMAGE = 0,
    PIPE_IMAGE_EXT,
    PIPE_MC,
    PIPE_MC_MESH,
    PIPE_MC_BLOCH,
    PIPE_AD,
    PIPE_AD_MT2,
    PIPE_AD_IMG3D,
    PIPE_FDTD_H,
    PIPE_FDTD_E,
    PIPE_FDTD_SRC,
    PIPE_FDTD_DFT,
    PIPE_PDG_BATCH,
    PIPE_MC_CYL,
    PIPE_CEST,
    PIPE_SIGNAL_BATCH,
    PIPE_RECON_ADJOINT,
    PIPE_MC_FLOW,
    PIPE_COUNT
};

typedef struct {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pipes[PIPE_COUNT];
    NSString *init_error;
} SolverMetalCtx;

static SolverMetalCtx *get_solver_ctx(const char *shader, size_t length) {
    static SolverMetalCtx ctx;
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
        ctx.lib = [ctx.device newLibraryWithSource:code options:options error:&error];
        if (!ctx.lib) {
            ctx.init_error = error.localizedDescription ?: @"Metal solver shader compilation failed";
            return;
        }
        ctx.queue = [ctx.device newCommandQueue];
        if (!ctx.queue) {
            ctx.init_error = @"could not create Metal command queue";
        }
    });
    return &ctx;
}

static id<MTLComputePipelineState> get_solver_pipe(
    SolverMetalCtx *ctx, int idx, NSString *name, NSUInteger min_tg, char *message, size_t size
) {
    @synchronized (ctx->lib) {
        if (!ctx->pipes[idx]) {
            id<MTLFunction> fn = [ctx->lib newFunctionWithName:name];
            if (!fn) {
                fail_solver(message, size, [NSString stringWithFormat:@"Metal solver function %@ missing", name]);
                return nil;
            }
            NSError *error = nil;
            id<MTLComputePipelineState> pipe = [ctx->device newComputePipelineStateWithFunction:fn error:&error];
            if (!pipe) {
                fail_solver(message, size, error.localizedDescription ?: @"Metal solver pipeline creation failed");
                return nil;
            }
            if (min_tg > 0 && pipe.maxTotalThreadsPerThreadgroup < min_tg) {
                fail_solver(message, size, @"unsupported Metal threadgroup size (< 128)");
                return nil;
            }
            ctx->pipes[idx] = pipe;
        }
        return ctx->pipes[idx];
    }
}

static id<MTLBuffer> make_solver_buf(id<MTLDevice> device, const void *ptr, size_t bytes) {
    if (bytes == 0 || ptr == NULL) {
        return [device newBufferWithLength:16 options:MTLResourceStorageModeShared];
    }
    return [device newBufferWithBytes:ptr length:bytes options:MTLResourceStorageModeShared];
}

typedef struct {
    uint32_t n_spins;
    uint32_t n_events;
    uint32_t n_samples;
    uint32_t n_coils;
    uint32_t rounds;
    uint32_t n_groups;
    float gamma_rad_s_t;
} ImageGpuParamsC;

int vlab_image_sim_gpu(const char *shader, size_t length,
                       const ImageGpuParamsC *params,
                       const void *spins, size_t spins_bytes,
                       const void *events, size_t events_bytes,
                       const void *rf_b1, size_t rf_b1_bytes,
                       const void *rf_grad_eddy, size_t rf_grad_bytes,
                       const void *coil_maps, size_t coil_bytes,
                       uint32_t n_voxels,
                       uint32_t max_groups_per_batch,
                       double *kspace_out,
                       char *message, size_t size) {
    @autoreleasepool {
        SolverMetalCtx *ctx = get_solver_ctx(shader, length);
        if (ctx->init_error) return fail_solver(message, size, ctx->init_error);
        id<MTLComputePipelineState> image_pipe = get_solver_pipe(ctx, PIPE_IMAGE, @"image_sim_1pool", 128, message, size);
        if (!image_pipe) return 1;

        // Allocate static sequence & coil buffers ONCE across all spin batches.
        id<MTLBuffer> ev_buf = make_solver_buf(ctx->device, events, events_bytes);
        id<MTLBuffer> rf_buf = make_solver_buf(ctx->device, rf_b1, rf_b1_bytes);
        id<MTLBuffer> rg_buf = make_solver_buf(ctx->device, rf_grad_eddy, rf_grad_bytes);
        id<MTLBuffer> cm_buf = make_solver_buf(ctx->device, coil_maps, coil_bytes);
        if (!ev_buf || !rf_buf || !rg_buf || !cm_buf) {
            return fail_solver(message, size, @"could not allocate Metal static image buffers");
        }

        const size_t total_spins = params->n_spins;
        const size_t spin_stride = total_spins > 0 ? spins_bytes / total_spins : 0;
        const size_t max_groups = max_groups_per_batch > 0 ? max_groups_per_batch : 1;
        const size_t spins_per_batch = max_groups * 128ul;
        const size_t batch_cap_spins = total_spins < spins_per_batch ? total_spins : spins_per_batch;
        const size_t buf_len = (size_t)params->n_samples * (size_t)params->n_coils;
        const size_t max_out_bytes = 2ul * max_groups * buf_len * sizeof(float);

        id<MTLBuffer> spin_buf = [ctx->device newBufferWithLength:(batch_cap_spins * spin_stride) > 0 ? (batch_cap_spins * spin_stride) : 16
                                                         options:MTLResourceStorageModeShared];
        id<MTLBuffer> out_buf = [ctx->device newBufferWithLength:max_out_bytes > 0 ? max_out_bytes : 16
                                                        options:MTLResourceStorageModeShared];
        if (!spin_buf || !out_buf) {
            return fail_solver(message, size, @"could not allocate Metal image batch buffers");
        }

        const uint8_t *spins_src = (const uint8_t *)spins;
        for (size_t start = 0; start < total_spins; start += spins_per_batch) {
            const size_t count = (total_spins - start) < spins_per_batch ? (total_spins - start) : spins_per_batch;
            const size_t n_groups = (count + 127ul) / 128ul;
            memcpy(spin_buf.contents, spins_src + start * spin_stride, count * spin_stride);

            ImageGpuParamsC batch = *params;
            batch.n_spins = (uint32_t)count;
            batch.n_groups = (uint32_t)n_groups;

            id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (!enc) return fail_solver(message, size, @"failed to create Metal command encoder");
            [enc setComputePipelineState:image_pipe];
            [enc setBuffer:spin_buf offset:0 atIndex:0];
            [enc setBuffer:ev_buf offset:0 atIndex:1];
            [enc setBuffer:rf_buf offset:0 atIndex:2];
            [enc setBuffer:rg_buf offset:0 atIndex:3];
            [enc setBuffer:cm_buf offset:0 atIndex:4];
            [enc setBuffer:out_buf offset:0 atIndex:5];
            [enc setBytes:&batch length:sizeof(ImageGpuParamsC) atIndex:6];
            [enc setBytes:&n_voxels length:sizeof(uint32_t) atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(n_groups, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted)
                return fail_solver(message, size, cmd.error.localizedDescription);

            const float *src = (const float *)out_buf.contents;
            for (size_t g = 0; g < n_groups; ++g) {
                const float *row = src + 2ul * g * buf_len;
                for (size_t i = 0; i < 2ul * buf_len; ++i) {
                    const float v = row[i];
                    if (!isfinite(v)) {
                        return fail_solver(message, size, @"nonfinite Metal image k-space output");
                    }
                    kspace_out[i] += (double)v;
                }
            }
        }
        return 0;
    }
}

typedef struct {
    uint32_t n_walkers;
    uint32_t n_steps;
    uint32_t geom_kind;
    uint32_t seed_lo;
    uint32_t seed_hi;
    float dt_s;
    float sigma;
    float geom_param;
    float step_keep;
    float surf_keep;
    float gamma_rad_s_t;
    float _pad;
    float axis[4];
    float basis_u[4];
    float basis_v[4];
} McGpuParamsC;

int vlab_mc_walk_gpu(const char *shader, size_t length,
                     const McGpuParamsC *params,
                     const float *grad_wave,
                     float *out_stats,
                     uint32_t *out_counts,
                     char *message, size_t size) {
    @autoreleasepool {
        SolverMetalCtx *ctx = get_solver_ctx(shader, length);
        if (ctx->init_error) return fail_solver(message, size, ctx->init_error);
        id<MTLComputePipelineState> mc_pipe = get_solver_pipe(ctx, PIPE_MC, @"mc_walk_gpu", 0, message, size);
        if (!mc_pipe) return 1;
        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return fail_solver(message, size, @"failed to create Metal command encoder");
        [enc setComputePipelineState:mc_pipe];
        id<MTLBuffer> gbuf = make_solver_buf(ctx->device, grad_wave, 4ul * params->n_steps * sizeof(float));
        const size_t stats_bytes = 4ul * params->n_walkers * sizeof(float);
        const size_t counts_bytes = 2ul * params->n_walkers * sizeof(uint32_t);
        id<MTLBuffer> sbuf = [ctx->device newBufferWithLength:stats_bytes > 0 ? stats_bytes : 16
                                                      options:MTLResourceStorageModeShared];
        id<MTLBuffer> cbuf = [ctx->device newBufferWithLength:counts_bytes > 0 ? counts_bytes : 16
                                                      options:MTLResourceStorageModeShared];
        if (!gbuf || !sbuf || !cbuf) {
            [enc endEncoding];
            return fail_solver(message, size, @"could not allocate Metal MC buffers");
        }
        [enc setBuffer:gbuf offset:0 atIndex:0];
        [enc setBuffer:sbuf offset:0 atIndex:1];
        [enc setBuffer:cbuf offset:0 atIndex:2];
        [enc setBytes:params length:sizeof(McGpuParamsC) atIndex:3];
        const NSUInteger tg = MIN((NSUInteger)256, mc_pipe.maxTotalThreadsPerThreadgroup);
        const NSUInteger groups = (params->n_walkers + tg - 1) / tg;
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted)
            return fail_solver(message, size, cmd.error.localizedDescription);
        memcpy(out_stats, sbuf.contents, stats_bytes);
        memcpy(out_counts, cbuf.contents, counts_bytes);
        return 0;
    }
}

typedef struct {
    uint32_t n_points;
    uint32_t n_steps;
    float dt_s;
    float e1;
    float e2;
    float gamma_rad_s_t;
} AdBlochParamsC;

int vlab_autodiff_bloch_vjp_gpu(const char *shader, size_t length,
                                const AdBlochParamsC *params,
                                const float *rf_b1,
                                const float *points,
                                float *loss_out,
                                float *grad_out,
                                char *message, size_t size) {
    @autoreleasepool {
        SolverMetalCtx *ctx = get_solver_ctx(shader, length);
        if (ctx->init_error) return fail_solver(message, size, ctx->init_error);
        id<MTLComputePipelineState> ad_pipe = get_solver_pipe(ctx, PIPE_AD, @"autodiff_bloch_vjp", 0, message, size);
        if (!ad_pipe) return 1;
        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return fail_solver(message, size, @"failed to create Metal command encoder");
        [enc setComputePipelineState:ad_pipe];
        const size_t np = params->n_points, ns = params->n_steps;
        id<MTLBuffer> rf_buf = make_solver_buf(ctx->device, rf_b1, 2ul * ns * sizeof(float));
        id<MTLBuffer> pt_buf = make_solver_buf(ctx->device, points, 8ul * np * sizeof(float));
        const size_t loss_bytes = np * sizeof(float);
        const size_t grad_bytes = 2ul * np * ns * sizeof(float);
        const size_t hist_bytes = 4ul * np * (ns + 1ul) * sizeof(float);
        id<MTLBuffer> lbuf = [ctx->device newBufferWithLength:loss_bytes > 0 ? loss_bytes : 16
                                                      options:MTLResourceStorageModeShared];
        id<MTLBuffer> gbuf = [ctx->device newBufferWithLength:grad_bytes > 0 ? grad_bytes : 16
                                                      options:MTLResourceStorageModeShared];
        id<MTLBuffer> hbuf = [ctx->device newBufferWithLength:hist_bytes > 0 ? hist_bytes : 16
                                                      options:MTLResourceStorageModePrivate];
        if (!rf_buf || !pt_buf || !lbuf || !gbuf || !hbuf) {
            [enc endEncoding];
            return fail_solver(message, size, @"could not allocate Metal autodiff buffers");
        }
        [enc setBuffer:rf_buf offset:0 atIndex:0];
        [enc setBuffer:pt_buf offset:0 atIndex:1];
        [enc setBuffer:lbuf offset:0 atIndex:2];
        [enc setBuffer:gbuf offset:0 atIndex:3];
        [enc setBuffer:hbuf offset:0 atIndex:4];
        [enc setBytes:params length:sizeof(AdBlochParamsC) atIndex:5];
        const NSUInteger tg = MIN((NSUInteger)256, ad_pipe.maxTotalThreadsPerThreadgroup);
        const NSUInteger groups = (np + tg - 1) / tg;
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted)
            return fail_solver(message, size, cmd.error.localizedDescription);
        memcpy(loss_out, lbuf.contents, loss_bytes);
        memcpy(grad_out, gbuf.contents, grad_bytes);
        return 0;
    }
}

typedef struct {
    uint32_t n_spins;
    uint32_t n_events;
    uint32_t n_samples;
    uint32_t n_coils;
    uint32_t n_voxels;
    uint32_t n_tx;
    uint32_t rounds;
    uint32_t n_groups;
    uint32_t dim_x;
    uint32_t dim_y;
    uint32_t dim_z;
    uint32_t flags;
    float gamma_rad_s_t;
    float b0_t;
    float mw_alpha;
    float gamma_ratio;
    float first_center_m[4];
    float voxel_size_m[4];
    float z0_m[4];
} ImageExtParamsC;

int vlab_image_sim_ext_gpu(const char *shader, size_t length,
                           const ImageExtParamsC *params,
                           const void *spins, size_t spins_bytes,
                           const void *events, size_t events_bytes,
                           const void *aux, size_t aux_bytes,
                           const void *rf_b1, size_t rf_b1_bytes,
                           const void *rf_grad_eddy, size_t rf_grad_bytes,
                           const void *coil_maps, size_t coil_bytes,
                           const void *tx_maps, size_t tx_bytes,
                           const void *ptx_shims, size_t ptx_shims_bytes,
                           const void *sl_table, size_t sl_bytes,
                           const void *b0_map, size_t b0_bytes,
                           const void *rot_dip6, size_t rot_dip6_bytes,
                           uint32_t max_groups_per_batch,
                           double *kspace_out,
                           char *message, size_t size) {
    @autoreleasepool {
        SolverMetalCtx *ctx = get_solver_ctx(shader, length);
        if (ctx->init_error) return fail_solver(message, size, ctx->init_error);
        id<MTLComputePipelineState> image_ext_pipe = get_solver_pipe(ctx, PIPE_IMAGE_EXT, @"image_sim_ext", 128, message, size);
        if (!image_ext_pipe) return 1;

        id<MTLBuffer> ev_buf = make_solver_buf(ctx->device, events, events_bytes);
        id<MTLBuffer> aux_buf = make_solver_buf(ctx->device, aux, aux_bytes);
        id<MTLBuffer> rf_buf = make_solver_buf(ctx->device, rf_b1, rf_b1_bytes);
        id<MTLBuffer> rg_buf = make_solver_buf(ctx->device, rf_grad_eddy, rf_grad_bytes);
        id<MTLBuffer> cm_buf = make_solver_buf(ctx->device, coil_maps, coil_bytes);
        id<MTLBuffer> tx_buf = make_solver_buf(ctx->device, tx_maps, tx_bytes);
        id<MTLBuffer> sh_buf = make_solver_buf(ctx->device, ptx_shims, ptx_shims_bytes);
        id<MTLBuffer> sl_buf = make_solver_buf(ctx->device, sl_table, sl_bytes);
        id<MTLBuffer> b0_buf = make_solver_buf(ctx->device, b0_map, b0_bytes);
        if (!ev_buf || !aux_buf || !rf_buf || !rg_buf || !cm_buf || !tx_buf || !sh_buf || !sl_buf || !b0_buf) {
            return fail_solver(message, size, @"could not allocate Metal extended image static buffers");
        }

        const size_t total_spins = params->n_spins;
        const size_t spin_stride = total_spins > 0 ? spins_bytes / total_spins : 0;
        const size_t dip_stride = (rot_dip6_bytes > 0 && total_spins > 0) ? (rot_dip6_bytes / total_spins) : 0;
        const size_t max_groups = max_groups_per_batch > 0 ? max_groups_per_batch : 1;
        const size_t spins_per_batch = max_groups * 128ul;
        const size_t batch_cap = total_spins < spins_per_batch ? total_spins : spins_per_batch;
        const size_t buf_len = (size_t)params->n_samples * (size_t)params->n_coils;
        const size_t max_out_bytes = 2ul * max_groups * buf_len * sizeof(float);

        id<MTLBuffer> spin_buf = [ctx->device newBufferWithLength:(batch_cap * spin_stride) > 0 ? (batch_cap * spin_stride) : 16
                                                         options:MTLResourceStorageModeShared];
        id<MTLBuffer> dip_buf = [ctx->device newBufferWithLength:(batch_cap * dip_stride) > 0 ? (batch_cap * dip_stride) : 16
                                                        options:MTLResourceStorageModeShared];
        id<MTLBuffer> out_buf = [ctx->device newBufferWithLength:max_out_bytes > 0 ? max_out_bytes : 16
                                                        options:MTLResourceStorageModeShared];
        if (!spin_buf || !dip_buf || !out_buf) {
            return fail_solver(message, size, @"could not allocate Metal extended image batch buffers");
        }

        const uint8_t *spins_src = (const uint8_t *)spins;
        const uint8_t *dip_src = (const uint8_t *)rot_dip6;
        for (size_t start = 0; start < total_spins; start += spins_per_batch) {
            const size_t count = (total_spins - start) < spins_per_batch ? (total_spins - start) : spins_per_batch;
            const size_t n_groups = (count + 127ul) / 128ul;
            memcpy(spin_buf.contents, spins_src + start * spin_stride, count * spin_stride);
            if (dip_stride > 0 && dip_src != NULL) {
                memcpy(dip_buf.contents, dip_src + start * dip_stride, count * dip_stride);
            }

            ImageExtParamsC batch = *params;
            batch.n_spins = (uint32_t)count;
            batch.n_groups = (uint32_t)n_groups;

            id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (!enc) return fail_solver(message, size, @"failed to create Metal command encoder");
            [enc setComputePipelineState:image_ext_pipe];
            [enc setBuffer:spin_buf offset:0 atIndex:0];
            [enc setBuffer:ev_buf offset:0 atIndex:1];
            [enc setBuffer:aux_buf offset:0 atIndex:2];
            [enc setBuffer:rf_buf offset:0 atIndex:3];
            [enc setBuffer:rg_buf offset:0 atIndex:4];
            [enc setBuffer:cm_buf offset:0 atIndex:5];
            [enc setBuffer:tx_buf offset:0 atIndex:6];
            [enc setBuffer:sh_buf offset:0 atIndex:7];
            [enc setBuffer:sl_buf offset:0 atIndex:8];
            [enc setBuffer:b0_buf offset:0 atIndex:9];
            [enc setBuffer:dip_buf offset:0 atIndex:10];
            [enc setBuffer:out_buf offset:0 atIndex:11];
            [enc setBytes:&batch length:sizeof(ImageExtParamsC) atIndex:12];
            [enc dispatchThreadgroups:MTLSizeMake(n_groups, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted)
                return fail_solver(message, size, cmd.error.localizedDescription);

            const float *src = (const float *)out_buf.contents;
            for (size_t g = 0; g < n_groups; ++g) {
                const float *row = src + 2ul * g * buf_len;
                for (size_t i = 0; i < 2ul * buf_len; ++i) {
                    const float v = row[i];
                    if (!isfinite(v)) {
                        return fail_solver(message, size, @"nonfinite Metal extended image output");
                    }
                    kspace_out[i] += (double)v;
                }
            }
        }
        return 0;
    }
}

typedef struct {
    uint32_t n_walkers;
    uint32_t n_steps;
    uint32_t seed_lo;
    uint32_t seed_hi;
    float dt_s;
    float sigma;
    float p_cross;
    float step_keep;
    float surf_keep;
    float gamma_rad_s_t;
    uint32_t n_nodes;
    uint32_t n_tris;
} McMeshGpuParamsC;

int vlab_mc_walk_mesh_gpu(const char *shader, size_t length,
                          const McMeshGpuParamsC *params,
                          const float *grad_wave,
                          const void *bvh_nodes, size_t nodes_bytes,
                          const void *tris, size_t tris_bytes,
                          const float *init_pos,
                          float *out_stats,
                          uint32_t *out_counts,
                          char *message, size_t size) {
    @autoreleasepool {
        SolverMetalCtx *ctx = get_solver_ctx(shader, length);
        if (ctx->init_error) return fail_solver(message, size, ctx->init_error);
        id<MTLComputePipelineState> mc_mesh_pipe = get_solver_pipe(ctx, PIPE_MC_MESH, @"mc_walk_mesh_gpu", 0, message, size);
        if (!mc_mesh_pipe) return 1;
        id<MTLBuffer> gbuf = make_solver_buf(ctx->device, grad_wave, 4ul * params->n_steps * sizeof(float));
        id<MTLBuffer> nbuf = make_solver_buf(ctx->device, bvh_nodes, nodes_bytes);
        id<MTLBuffer> tbuf = make_solver_buf(ctx->device, tris, tris_bytes);
        id<MTLBuffer> pbuf = make_solver_buf(ctx->device, init_pos, 4ul * params->n_walkers * sizeof(float));
        const size_t stats_bytes = 4ul * params->n_walkers * sizeof(float);
        const size_t counts_bytes = 4ul * params->n_walkers * sizeof(uint32_t);
        id<MTLBuffer> sbuf = [ctx->device newBufferWithLength:stats_bytes > 0 ? stats_bytes : 16
                                                      options:MTLResourceStorageModeShared];
        id<MTLBuffer> cbuf = [ctx->device newBufferWithLength:counts_bytes > 0 ? counts_bytes : 16
                                                      options:MTLResourceStorageModeShared];
        if (!gbuf || !nbuf || !tbuf || !pbuf || !sbuf || !cbuf) {
            return fail_solver(message, size, @"could not allocate Metal mesh MC buffers");
        }
        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return fail_solver(message, size, @"failed to create Metal command encoder");
        [enc setComputePipelineState:mc_mesh_pipe];
        [enc setBuffer:gbuf offset:0 atIndex:0];
        [enc setBuffer:nbuf offset:0 atIndex:1];
        [enc setBuffer:tbuf offset:0 atIndex:2];
        [enc setBuffer:pbuf offset:0 atIndex:3];
        [enc setBuffer:sbuf offset:0 atIndex:4];
        [enc setBuffer:cbuf offset:0 atIndex:5];
        [enc setBytes:params length:sizeof(McMeshGpuParamsC) atIndex:6];
        const NSUInteger tg = MIN((NSUInteger)256, mc_mesh_pipe.maxTotalThreadsPerThreadgroup);
        const NSUInteger groups = (params->n_walkers + tg - 1) / tg;
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted)
            return fail_solver(message, size, cmd.error.localizedDescription);
        memcpy(out_stats, sbuf.contents, stats_bytes);
        memcpy(out_counts, cbuf.contents, counts_bytes);
        return 0;
    }
}

typedef struct {
    uint32_t n_walkers;
    uint32_t n_steps;
    uint32_t n_cycles;
    uint32_t n_adcs;
    uint32_t n_readouts;
    uint32_t geom_kind;
    uint32_t seed_lo;
    uint32_t seed_hi;
    uint32_t n_nodes;
    uint32_t n_tris;
    uint32_t n_groups;
    uint32_t _pad0;
    float dt_s;
    float sigma;
    float geom_param;
    float p_cross;
    float e1;
    float e2;
    float surf_keep;
    float mt_sat;
    float gamma_rad_s_t;
    float _pad1;
    float _pad2;
    float _pad3;
    float axis[4];
    float basis_u[4];
    float basis_v[4];
} McBlochGpuParamsC;

int vlab_mc_bloch_seq_gpu(const char *shader, size_t length,
                          const McBlochGpuParamsC *params,
                          const void *steps, size_t steps_bytes,
                          const void *adcs, size_t adcs_bytes,
                          const float *init_pos,
                          const float *voxel_pos,
                          const void *bvh_nodes, size_t nodes_bytes,
                          const void *tris, size_t tris_bytes,
                          double *readout_accum,
                          uint64_t *count_accum,
                          char *message, size_t size) {
    @autoreleasepool {
        SolverMetalCtx *ctx = get_solver_ctx(shader, length);
        if (ctx->init_error) return fail_solver(message, size, ctx->init_error);
        id<MTLComputePipelineState> mc_bloch_pipe = get_solver_pipe(ctx, PIPE_MC_BLOCH, @"mc_bloch_seq_gpu", 128, message, size);
        if (!mc_bloch_pipe) return 1;
        const size_t n_groups = (params->n_walkers + 127ul) / 128ul;
        id<MTLBuffer> st_buf = make_solver_buf(ctx->device, steps, steps_bytes);
        id<MTLBuffer> ad_buf = make_solver_buf(ctx->device, adcs, adcs_bytes);
        id<MTLBuffer> ip_buf = make_solver_buf(ctx->device, init_pos, 4ul * params->n_walkers * sizeof(float));
        id<MTLBuffer> vp_buf = make_solver_buf(ctx->device, voxel_pos, 4ul * params->n_walkers * sizeof(float));
        id<MTLBuffer> nb_buf = make_solver_buf(ctx->device, bvh_nodes, nodes_bytes);
        id<MTLBuffer> tr_buf = make_solver_buf(ctx->device, tris, tris_bytes);
        const size_t out_bytes = 4ul * n_groups * (size_t)params->n_readouts * sizeof(float);
        const size_t cnt_bytes = 4ul * n_groups * sizeof(uint32_t);
        id<MTLBuffer> out_buf = [ctx->device newBufferWithLength:out_bytes > 0 ? out_bytes : 16
                                                        options:MTLResourceStorageModeShared];
        id<MTLBuffer> cnt_buf = [ctx->device newBufferWithLength:cnt_bytes > 0 ? cnt_bytes : 16
                                                        options:MTLResourceStorageModeShared];
        if (!st_buf || !ad_buf || !ip_buf || !vp_buf || !nb_buf || !tr_buf || !out_buf || !cnt_buf) {
            return fail_solver(message, size, @"could not allocate Metal Bloch-MC buffers");
        }
        McBlochGpuParamsC run_p = *params;
        run_p.n_groups = (uint32_t)n_groups;

        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return fail_solver(message, size, @"failed to create Metal command encoder");
        [enc setComputePipelineState:mc_bloch_pipe];
        [enc setBuffer:st_buf offset:0 atIndex:0];
        [enc setBuffer:ad_buf offset:0 atIndex:1];
        [enc setBuffer:ip_buf offset:0 atIndex:2];
        [enc setBuffer:vp_buf offset:0 atIndex:3];
        [enc setBuffer:nb_buf offset:0 atIndex:4];
        [enc setBuffer:tr_buf offset:0 atIndex:5];
        [enc setBuffer:out_buf offset:0 atIndex:6];
        [enc setBuffer:cnt_buf offset:0 atIndex:7];
        [enc setBytes:&run_p length:sizeof(McBlochGpuParamsC) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(n_groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted)
            return fail_solver(message, size, cmd.error.localizedDescription);

        const float *src = (const float *)out_buf.contents;
        const size_t nr = params->n_readouts;
        for (size_t g = 0; g < n_groups; ++g) {
            const float *row = src + 4ul * g * nr;
            for (size_t i = 0; i < 4ul * nr; ++i) {
                const float v = row[i];
                if (!isfinite(v)) return fail_solver(message, size, @"nonfinite Metal Bloch-MC output");
                readout_accum[i] += (double)v;
            }
        }
        const uint32_t *csrc = (const uint32_t *)cnt_buf.contents;
        for (size_t g = 0; g < n_groups; ++g) {
            count_accum[0] += (uint64_t)csrc[4ul * g + 0ul];
            count_accum[1] += (uint64_t)csrc[4ul * g + 1ul];
            count_accum[2] += (uint64_t)csrc[4ul * g + 2ul];
        }
        return 0;
    }
}

typedef struct {
    uint32_t n_points;
    uint32_t n_steps;
    uint32_t lineshape;
    uint32_t _pad0;
    float dt_s;
    float r1w;
    float r2w;
    float r1b;
    float r2b;
    float f_bound;
    float k_bw;
    float bound_offset_hz;
    float gamma_rad_s_t;
    float _p0;
    float _p1;
    float _p2;
} AdMt2ParamsC;

int vlab_autodiff_mt2_vjp_gpu(const char *shader, size_t length,
                              const AdMt2ParamsC *params,
                              const float *rf_b1,
                              const float *points,
                              const float *sl_table, size_t sl_bytes,
                              float *loss_out,
                              float *grad_out,
                              char *message, size_t size) {
    @autoreleasepool {
        SolverMetalCtx *ctx = get_solver_ctx(shader, length);
        if (ctx->init_error) return fail_solver(message, size, ctx->init_error);
        id<MTLComputePipelineState> ad_mt2_pipe = get_solver_pipe(ctx, PIPE_AD_MT2, @"autodiff_mt2_vjp", 0, message, size);
        if (!ad_mt2_pipe) return 1;
        const size_t np = params->n_points, ns = params->n_steps;
        id<MTLBuffer> rf_buf = make_solver_buf(ctx->device, rf_b1, 2ul * ns * sizeof(float));
        id<MTLBuffer> pt_buf = make_solver_buf(ctx->device, points, 8ul * np * sizeof(float));
        id<MTLBuffer> sl_buf = make_solver_buf(ctx->device, sl_table, sl_bytes);
        const size_t loss_bytes = np * sizeof(float);
        const size_t grad_bytes = 2ul * np * ns * sizeof(float);
        const size_t hist_bytes = 4ul * np * (ns + 1ul) * sizeof(float);
        id<MTLBuffer> lbuf = [ctx->device newBufferWithLength:loss_bytes > 0 ? loss_bytes : 16
                                                      options:MTLResourceStorageModeShared];
        id<MTLBuffer> gbuf = [ctx->device newBufferWithLength:grad_bytes > 0 ? grad_bytes : 16
                                                      options:MTLResourceStorageModeShared];
        id<MTLBuffer> hw = [ctx->device newBufferWithLength:hist_bytes > 0 ? hist_bytes : 16
                                                    options:MTLResourceStorageModePrivate];
        id<MTLBuffer> hb = [ctx->device newBufferWithLength:hist_bytes > 0 ? hist_bytes : 16
                                                    options:MTLResourceStorageModePrivate];
        if (!rf_buf || !pt_buf || !sl_buf || !lbuf || !gbuf || !hw || !hb) {
            return fail_solver(message, size, @"could not allocate Metal MT2 autodiff buffers");
        }
        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return fail_solver(message, size, @"failed to create Metal command encoder");
        [enc setComputePipelineState:ad_mt2_pipe];
        [enc setBuffer:rf_buf offset:0 atIndex:0];
        [enc setBuffer:pt_buf offset:0 atIndex:1];
        [enc setBuffer:sl_buf offset:0 atIndex:2];
        [enc setBuffer:lbuf offset:0 atIndex:3];
        [enc setBuffer:gbuf offset:0 atIndex:4];
        [enc setBuffer:hw offset:0 atIndex:5];
        [enc setBuffer:hb offset:0 atIndex:6];
        [enc setBytes:params length:sizeof(AdMt2ParamsC) atIndex:7];
        const NSUInteger tg = MIN((NSUInteger)256, ad_mt2_pipe.maxTotalThreadsPerThreadgroup);
        const NSUInteger groups = (np + tg - 1) / tg;
        [enc dispatchThreadgroups:MTLSizeMake(groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted)
            return fail_solver(message, size, cmd.error.localizedDescription);
        memcpy(loss_out, lbuf.contents, loss_bytes);
        memcpy(grad_out, gbuf.contents, grad_bytes);
        return 0;
    }
}

typedef struct {
    uint32_t n_voxels;
    uint32_t n_tr;
    uint32_t samples_per_tr;
    uint32_t n_coils;
    uint32_t n_phantom_voxels;
    uint32_t n_groups;
    uint32_t _pad0;
    uint32_t _pad1;
} AdImg3DParamsC;

int vlab_autodiff_img3d_vjp_gpu(const char *shader, size_t length,
                                const AdImg3DParamsC *params,
                                const void *voxels, size_t voxels_bytes,
                                const void *coil_maps, size_t coil_bytes,
                                const float *alpha_phi,
                                const float *k_and_t,
                                const float *bar_kspace,
                                uint32_t max_groups_per_batch,
                                double *kspace_out,
                                double *grad_tr_out,
                                double *grad_k_out,
                                char *message, size_t size) {
    @autoreleasepool {
        SolverMetalCtx *ctx = get_solver_ctx(shader, length);
        if (ctx->init_error) return fail_solver(message, size, ctx->init_error);
        id<MTLComputePipelineState> ad_img3d_pipe = get_solver_pipe(ctx, PIPE_AD_IMG3D, @"autodiff_img3d_vjp", 128, message, size);
        if (!ad_img3d_pipe) return 1;
        const size_t n_samples = (size_t)params->n_tr * (size_t)params->samples_per_tr;
        const size_t kc_len = n_samples * (size_t)params->n_coils;
        id<MTLBuffer> cm_buf = make_solver_buf(ctx->device, coil_maps, coil_bytes);
        id<MTLBuffer> ap_buf = make_solver_buf(ctx->device, alpha_phi, 2ul * params->n_tr * sizeof(float));
        id<MTLBuffer> kt_buf = make_solver_buf(ctx->device, k_and_t, 4ul * n_samples * sizeof(float));
        id<MTLBuffer> bk_buf = make_solver_buf(ctx->device, bar_kspace, 2ul * kc_len * sizeof(float));
        if (!cm_buf || !ap_buf || !kt_buf || !bk_buf) {
            return fail_solver(message, size, @"could not allocate Metal img3d static buffers");
        }

        const size_t total_v = params->n_voxels;
        const size_t v_stride = total_v > 0 ? voxels_bytes / total_v : 0;
        const size_t max_groups = max_groups_per_batch > 0 ? max_groups_per_batch : 1;
        const size_t v_per_batch = max_groups * 128ul;
        const size_t batch_cap = total_v < v_per_batch ? total_v : v_per_batch;

        id<MTLBuffer> v_buf = [ctx->device newBufferWithLength:(batch_cap * v_stride) > 0 ? (batch_cap * v_stride) : 16
                                                      options:MTLResourceStorageModeShared];
        id<MTLBuffer> gk_buf = [ctx->device newBufferWithLength:2ul * max_groups * kc_len * sizeof(float) + 16
                                                       options:MTLResourceStorageModeShared];
        id<MTLBuffer> gtr_buf = [ctx->device newBufferWithLength:2ul * max_groups * (size_t)params->n_tr * sizeof(float) + 16
                                                        options:MTLResourceStorageModeShared];
        id<MTLBuffer> gcoord_buf = [ctx->device newBufferWithLength:4ul * max_groups * n_samples * sizeof(float) + 16
                                                           options:MTLResourceStorageModeShared];
        if (!v_buf || !gk_buf || !gtr_buf || !gcoord_buf) {
            return fail_solver(message, size, @"could not allocate Metal img3d batch buffers");
        }

        const uint8_t *v_src = (const uint8_t *)voxels;
        for (size_t start = 0; start < total_v; start += v_per_batch) {
            const size_t count = (total_v - start) < v_per_batch ? (total_v - start) : v_per_batch;
            const size_t n_groups = (count + 127ul) / 128ul;
            memcpy(v_buf.contents, v_src + start * v_stride, count * v_stride);

            AdImg3DParamsC batch = *params;
            batch.n_voxels = (uint32_t)count;
            batch.n_groups = (uint32_t)n_groups;

            id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (!enc) return fail_solver(message, size, @"failed to create Metal command encoder");
            [enc setComputePipelineState:ad_img3d_pipe];
            [enc setBuffer:v_buf offset:0 atIndex:0];
            [enc setBuffer:cm_buf offset:0 atIndex:1];
            [enc setBuffer:ap_buf offset:0 atIndex:2];
            [enc setBuffer:kt_buf offset:0 atIndex:3];
            [enc setBuffer:bk_buf offset:0 atIndex:4];
            [enc setBuffer:gk_buf offset:0 atIndex:5];
            [enc setBuffer:gtr_buf offset:0 atIndex:6];
            [enc setBuffer:gcoord_buf offset:0 atIndex:7];
            [enc setBytes:&batch length:sizeof(AdImg3DParamsC) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(n_groups, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted)
                return fail_solver(message, size, cmd.error.localizedDescription);

            const float *ks = (const float *)gk_buf.contents;
            const float *gt = (const float *)gtr_buf.contents;
            const float *gc = (const float *)gcoord_buf.contents;
            for (size_t g = 0; g < n_groups; ++g) {
                const float *krow = ks + 2ul * g * kc_len;
                for (size_t i = 0; i < 2ul * kc_len; ++i) {
                    if (!isfinite(krow[i]))
                        return fail_solver(message, size, @"nonfinite Metal autodiff k-space output");
                    kspace_out[i] += (double)krow[i];
                }
                const float *trow = gt + 2ul * g * (size_t)params->n_tr;
                for (size_t i = 0; i < 2ul * (size_t)params->n_tr; ++i) {
                    if (!isfinite(trow[i]))
                        return fail_solver(message, size, @"nonfinite Metal autodiff grad_tr output");
                    grad_tr_out[i] += (double)trow[i];
                }
                const float *crow = gc + 4ul * g * n_samples;
                for (size_t i = 0; i < 4ul * n_samples; ++i) {
                    if (!isfinite(crow[i]))
                        return fail_solver(message, size, @"nonfinite Metal autodiff grad_k output");
                    grad_k_out[i] += (double)crow[i];
                }
            }
        }
        return 0;
    }
}

// ----------------------------------------------------------------------------
// 9. 3D Heterogeneous Maxwell Yee-FDTD Bridge (single command buffer)
// ----------------------------------------------------------------------------
typedef struct {
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    uint32_t n_sources;
    float inv_dx;
    float dt_s;
    float omega;
    float _pad;
} Fdtd3DGpuParamsC;

typedef struct {
    float t_e;
    float ramp;
    float ce;
    float se;
    float ch;
    float sh;
    uint32_t accumulate_dft;
    uint32_t _pad;
} Fdtd3DStepBytesC;

int vlab_fdtd_3d_gpu(const char *shader, size_t length,
                     const Fdtd3DGpuParamsC *params,
                     uint32_t n_steps,
                     uint32_t dft_start,
                     uint32_t ramp_steps,
                     const void *coeffs_f4,
                     const void *layer_f4,
                     const void *sources,
                     size_t sources_bytes,
                     float *e_acc_re_out,
                     float *e_acc_im_out,
                     float *h_acc_re_out,
                     float *h_acc_im_out,
                     char *message, size_t size) {
    @autoreleasepool {
        SolverMetalCtx *ctx = get_solver_ctx(shader, length);
        if (ctx->init_error) return fail_solver(message, size, ctx->init_error);
        id<MTLComputePipelineState> fdtd_h_pipe = get_solver_pipe(ctx, PIPE_FDTD_H, @"fdtd_3d_h_step", 0, message, size);
        if (!fdtd_h_pipe) return 1;
        id<MTLComputePipelineState> fdtd_e_pipe = get_solver_pipe(ctx, PIPE_FDTD_E, @"fdtd_3d_e_step", 0, message, size);
        if (!fdtd_e_pipe) return 1;
        id<MTLComputePipelineState> fdtd_src_pipe = get_solver_pipe(ctx, PIPE_FDTD_SRC, @"fdtd_3d_src_step", 0, message, size);
        if (!fdtd_src_pipe) return 1;
        id<MTLComputePipelineState> fdtd_dft_pipe = get_solver_pipe(ctx, PIPE_FDTD_DFT, @"fdtd_3d_dft_step", 0, message, size);
        if (!fdtd_dft_pipe) return 1;
        const size_t n = (size_t)params->nx * (size_t)params->ny * (size_t)params->nz;
        const size_t f4_bytes = n * 4ul * sizeof(float);

        // Internal working E/H buffers stay GPU-Private (zero CPU cache snooping + lossless GPU compression!)
        id<MTLBuffer> e_buf = [ctx->device newBufferWithLength:f4_bytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> h_buf = [ctx->device newBufferWithLength:f4_bytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> cf_buf = make_solver_buf(ctx->device, coeffs_f4, f4_bytes);
        const size_t layer_bytes = ((size_t)params->nx + params->ny + params->nz) * 4ul * sizeof(float);
        id<MTLBuffer> layer_buf = make_solver_buf(ctx->device, layer_f4, layer_bytes);
        // Memory of the absorbing layer: two float4 per voxel for each field.
        id<MTLBuffer> psi_h_buf = [ctx->device newBufferWithLength:2ul * f4_bytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> psi_e_buf = [ctx->device newBufferWithLength:2ul * f4_bytes options:MTLResourceStorageModePrivate];
        id<MTLBuffer> src_buf = make_solver_buf(ctx->device, sources, sources_bytes);
        id<MTLBuffer> e_re_buf = [ctx->device newBufferWithLength:f4_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> e_im_buf = [ctx->device newBufferWithLength:f4_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> h_re_buf = [ctx->device newBufferWithLength:f4_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> h_im_buf = [ctx->device newBufferWithLength:f4_bytes options:MTLResourceStorageModeShared];
        if (!e_buf || !h_buf || !cf_buf || !layer_buf || !psi_h_buf || !psi_e_buf || !src_buf || !e_re_buf || !e_im_buf || !h_re_buf || !h_im_buf) {
            return fail_solver(message, size, @"could not allocate Metal 3D FDTD buffers");
        }
        memset(e_re_buf.contents, 0, f4_bytes);
        memset(e_im_buf.contents, 0, f4_bytes);
        memset(h_re_buf.contents, 0, f4_bytes);
        memset(h_im_buf.contents, 0, f4_bytes);

        // Zero Private E/H buffers once on GPU via blit encoder.
        {
            id<MTLCommandBuffer> init_cmd = [ctx->queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [init_cmd blitCommandEncoder];
            [blit fillBuffer:e_buf range:NSMakeRange(0, f4_bytes) value:0];
            [blit fillBuffer:h_buf range:NSMakeRange(0, f4_bytes) value:0];
            [blit fillBuffer:psi_h_buf range:NSMakeRange(0, 2ul * f4_bytes) value:0];
            [blit fillBuffer:psi_e_buf range:NSMakeRange(0, 2ul * f4_bytes) value:0];
            [blit endEncoding];
            [init_cmd commit];
        }

        const MTLSize grid3 = MTLSizeMake(params->nx, params->ny, params->nz);
        const MTLSize tg3 = MTLSizeMake(8, 8, 4);
        const MTLSize grid1 = MTLSizeMake(n, 1, 1);
        const MTLSize tg1 = MTLSizeMake(256, 1, 1);
        const MTLSize src_g = MTLSizeMake(params->n_sources > 0 ? params->n_sources : 1, 1, 1);
        const MTLSize src_tg = MTLSizeMake(params->n_sources < 64 ? (params->n_sources > 0 ? params->n_sources : 1) : 64, 1, 1);

        const double dt = (double)params->dt_s;
        const double omega = (double)params->omega;
        // Chunk command buffers every 512 steps to avoid Apple Metal watchdog timeout on long runs.
        const uint32_t chunk_steps = 512u;
        for (uint32_t base_step = 0; base_step < n_steps; base_step += chunk_steps) {
            const uint32_t end_step = (base_step + chunk_steps < n_steps) ? (base_step + chunk_steps) : n_steps;
            id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            if (!enc) return fail_solver(message, size, @"failed to create Metal FDTD encoder");

            for (uint32_t step = base_step; step < end_step; ++step) {
                const double t_e = ((double)step + 1.0) * dt;
                const double ramp = (step < ramp_steps)
                    ? 0.5 * (1.0 - cos(M_PI * ((double)step + 1.0) / (double)ramp_steps))
                    : 1.0;
                const double ph_e = omega * t_e;
                const double ph_h = omega * (((double)step + 0.5) * dt);
                Fdtd3DStepBytesC st = {
                    .t_e = (float)t_e,
                    .ramp = (float)ramp,
                    .ce = (float)cos(ph_e),
                    .se = (float)sin(ph_e),
                    .ch = (float)cos(ph_h),
                    .sh = (float)sin(ph_h),
                    .accumulate_dft = (step >= dft_start) ? 1u : 0u,
                    ._pad = 0u,
                };

                // 1. Fused H update + H DFT accumulation
                [enc setComputePipelineState:fdtd_h_pipe];
                [enc setBuffer:e_buf offset:0 atIndex:0];
                [enc setBuffer:h_buf offset:0 atIndex:1];
                [enc setBuffer:cf_buf offset:0 atIndex:2];
                [enc setBuffer:h_re_buf offset:0 atIndex:3];
                [enc setBuffer:h_im_buf offset:0 atIndex:4];
                [enc setBytes:params length:sizeof(Fdtd3DGpuParamsC) atIndex:5];
                [enc setBytes:&st length:sizeof(Fdtd3DStepBytesC) atIndex:6];
                [enc setBuffer:layer_buf offset:0 atIndex:7];
                [enc setBuffer:psi_h_buf offset:0 atIndex:8];
                [enc dispatchThreads:grid3 threadsPerThreadgroup:tg3];

                // 2. E update
                [enc setComputePipelineState:fdtd_e_pipe];
                [enc setBuffer:e_buf offset:0 atIndex:0];
                [enc setBuffer:h_buf offset:0 atIndex:1];
                [enc setBuffer:cf_buf offset:0 atIndex:2];
                [enc setBytes:params length:sizeof(Fdtd3DGpuParamsC) atIndex:3];
                [enc setBuffer:layer_buf offset:0 atIndex:4];
                [enc setBuffer:psi_e_buf offset:0 atIndex:5];
                [enc dispatchThreads:grid3 threadsPerThreadgroup:tg3];

                // 3. Soft current sources
                if (params->n_sources > 0) {
                    [enc setComputePipelineState:fdtd_src_pipe];
                    [enc setBuffer:e_buf offset:0 atIndex:0];
                    [enc setBuffer:cf_buf offset:0 atIndex:1];
                    [enc setBuffer:src_buf offset:0 atIndex:2];
                    [enc setBytes:params length:sizeof(Fdtd3DGpuParamsC) atIndex:3];
                    [enc setBytes:&st length:sizeof(Fdtd3DStepBytesC) atIndex:4];
                    [enc dispatchThreads:src_g threadsPerThreadgroup:src_tg];
                }

                // 4. E-only DFT accumulation (H already fused in step 1!)
                if (step >= dft_start) {
                    [enc setComputePipelineState:fdtd_dft_pipe];
                    [enc setBuffer:e_buf offset:0 atIndex:0];
                    [enc setBuffer:e_re_buf offset:0 atIndex:1];
                    [enc setBuffer:e_im_buf offset:0 atIndex:2];
                    [enc setBytes:params length:sizeof(Fdtd3DGpuParamsC) atIndex:3];
                    [enc setBytes:&st length:sizeof(Fdtd3DStepBytesC) atIndex:4];
                    [enc dispatchThreads:grid1 threadsPerThreadgroup:tg1];
                }
            }
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status != MTLCommandBufferStatusCompleted)
                return fail_solver(message, size, cmd.error.localizedDescription);
        }

        memcpy(e_acc_re_out, e_re_buf.contents, f4_bytes);
        memcpy(e_acc_im_out, e_im_buf.contents, f4_bytes);
        memcpy(h_acc_re_out, h_re_buf.contents, f4_bytes);
        memcpy(h_acc_im_out, h_im_buf.contents, f4_bytes);
        return 0;
    }
}

// ----------------------------------------------------------------------------
// 10. Batched 3D PDG Imaging Bridge
// ----------------------------------------------------------------------------
typedef struct {
    uint32_t n_cells;
    uint32_t n_steps;
    uint32_t n_pulses;
    uint32_t n_readouts;
    uint32_t max_cycles;
    uint32_t fixed_cycles;
    float prune_tol;
    float steady_tol;
    float gamma_rad_s_t;
    float diffusion_m2_s;
    float r2_prime_gauss;
    float _pad;
    float voxel_m[4];
} PdgGpuParamsC;

int vlab_pdg_batch_gpu(const char *shader, size_t length,
                       const PdgGpuParamsC *params,
                       const void *cells, size_t cells_bytes,
                       const void *steps, size_t steps_bytes,
                       const void *pulses, size_t pulses_bytes,
                       const void *rf_b1, size_t rf_b1_bytes,
                       float *out_transverse,
                       char *message, size_t size) {
    @autoreleasepool {
        SolverMetalCtx *ctx = get_solver_ctx(shader, length);
        if (ctx->init_error) return fail_solver(message, size, ctx->init_error);
        id<MTLComputePipelineState> pdg_batch_pipe = get_solver_pipe(ctx, PIPE_PDG_BATCH, @"pdg_batch_gpu", 0, message, size);
        if (!pdg_batch_pipe) return 1;
        const size_t out_bytes = (size_t)params->n_cells * (size_t)params->n_readouts * 2ul * sizeof(float);
        id<MTLBuffer> c_buf = make_solver_buf(ctx->device, cells, cells_bytes);
        id<MTLBuffer> s_buf = make_solver_buf(ctx->device, steps, steps_bytes);
        id<MTLBuffer> p_buf = make_solver_buf(ctx->device, pulses, pulses_bytes);
        id<MTLBuffer> rf_buf = make_solver_buf(ctx->device, rf_b1, rf_b1_bytes);
        id<MTLBuffer> o_buf = [ctx->device newBufferWithLength:out_bytes > 0 ? out_bytes : 16
                                                      options:MTLResourceStorageModeShared];
        id<MTLBuffer> ovf_buf = [ctx->device newBufferWithLength:16 options:MTLResourceStorageModeShared];
        if (!c_buf || !s_buf || !p_buf || !rf_buf || !o_buf || !ovf_buf) {
            return fail_solver(message, size, @"could not allocate Metal PDG batch buffers");
        }
        *(uint32_t *)ovf_buf.contents = 0u;
        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return fail_solver(message, size, @"failed to create Metal PDG encoder");
        [enc setComputePipelineState:pdg_batch_pipe];
        [enc setBuffer:c_buf offset:0 atIndex:0];
        [enc setBuffer:s_buf offset:0 atIndex:1];
        [enc setBuffer:p_buf offset:0 atIndex:2];
        [enc setBuffer:rf_buf offset:0 atIndex:3];
        [enc setBuffer:o_buf offset:0 atIndex:4];
        [enc setBuffer:ovf_buf offset:0 atIndex:5];
        [enc setBytes:params length:sizeof(PdgGpuParamsC) atIndex:6];
        const NSUInteger tg = pdg_batch_pipe.maxTotalThreadsPerThreadgroup < 64
            ? pdg_batch_pipe.maxTotalThreadsPerThreadgroup : 64;
        [enc dispatchThreads:MTLSizeMake(params->n_cells, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted)
            return fail_solver(message, size, cmd.error.localizedDescription);
        if (*(uint32_t *)ovf_buf.contents != 0u)
            return fail_solver(message, size, @"Metal PDG exceeded 128 active coherence pathways; increase prune_tol or use CPU Prepared::simulate");
        memcpy(out_transverse, o_buf.contents, out_bytes);
        return 0;
    }
}

// ----------------------------------------------------------------------------
// 11. 2D-Periodic Cylinders + Hollow Myelin Sheaths + Wharton-Bowtell MC Bridge
// ----------------------------------------------------------------------------
typedef struct {
    uint32_t n_walkers;
    uint32_t n_steps;
    uint32_t n_cyls;
    uint32_t n_images;
    uint32_t grid_nx;
    uint32_t grid_ny;
    uint32_t seed_lo;
    uint32_t seed_hi;
    uint32_t refocus_step;
    uint32_t dipole_active;
    uint32_t ext_active;
    float inv_near_sq;
    float dt_s;
    float box_x;
    float box_y;
    float sigma_in;
    float sigma_myelin;
    float sigma_ex;
    float p_in_ex;
    float p_ex_in;
    float step_in;
    float step_myelin;
    float step_ex;
    float surf_in;
    float surf_myelin;
    float surf_ex;
    float gamma_rad_s_t;
    float int_coeff_rad_s;
    float ext_coeff_rad_s;
    float sheath_const_rad_s;
    float sheath_c1_rad_s;
    float sheath_c2_rad_s;
    float sheath_ln_rad_s;
    float b0_proj_u;
    float b0_proj_v;
    float lorentz_r2;
} McCylGpuParamsC;

int vlab_mc_walk_cylinders_gpu(const char *shader, size_t length,
                               const McCylGpuParamsC *params,
                               const void *grad_wave, size_t grad_bytes,
                               const void *cyls, size_t cyls_bytes,
                               const void *images, size_t images_bytes,
                               const void *far_grid, size_t far_bytes,
                               const void *init_pos, size_t init_pos_bytes,
                               const void *init_comp, size_t init_comp_bytes,
                               float *out_stats,
                               float *out_aux,
                               uint32_t *out_counts,
                               char *message, size_t size) {
    @autoreleasepool {
        SolverMetalCtx *ctx = get_solver_ctx(shader, length);
        if (ctx->init_error) return fail_solver(message, size, ctx->init_error);
        id<MTLComputePipelineState> mc_cyl_pipe = get_solver_pipe(ctx, PIPE_MC_CYL, @"mc_walk_cylinders_gpu", 0, message, size);
        if (!mc_cyl_pipe) return 1;
        const size_t nw = params->n_walkers;
        id<MTLBuffer> g_buf = make_solver_buf(ctx->device, grad_wave, grad_bytes);
        id<MTLBuffer> cy_buf = make_solver_buf(ctx->device, cyls, cyls_bytes);
        id<MTLBuffer> im_buf = make_solver_buf(ctx->device, images, images_bytes);
        id<MTLBuffer> fg_buf = make_solver_buf(ctx->device, far_grid, far_bytes);
        id<MTLBuffer> ip_buf = make_solver_buf(ctx->device, init_pos, init_pos_bytes);
        id<MTLBuffer> ic_buf = make_solver_buf(ctx->device, init_comp, init_comp_bytes);
        id<MTLBuffer> os_buf = [ctx->device newBufferWithLength:nw * 4ul * sizeof(float) + 16 options:MTLResourceStorageModeShared];
        id<MTLBuffer> oa_buf = [ctx->device newBufferWithLength:nw * 4ul * sizeof(float) + 16 options:MTLResourceStorageModeShared];
        id<MTLBuffer> oc_buf = [ctx->device newBufferWithLength:nw * 4ul * sizeof(uint32_t) + 16 options:MTLResourceStorageModeShared];
        if (!g_buf || !cy_buf || !im_buf || !fg_buf || !ip_buf || !ic_buf || !os_buf || !oa_buf || !oc_buf) {
            return fail_solver(message, size, @"could not allocate Metal periodic-cylinders MC buffers");
        }
        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return fail_solver(message, size, @"failed to create Metal MC cylinder encoder");
        [enc setComputePipelineState:mc_cyl_pipe];
        [enc setBuffer:g_buf offset:0 atIndex:0];
        [enc setBuffer:cy_buf offset:0 atIndex:1];
        [enc setBuffer:im_buf offset:0 atIndex:2];
        [enc setBuffer:fg_buf offset:0 atIndex:3];
        [enc setBuffer:ip_buf offset:0 atIndex:4];
        [enc setBuffer:ic_buf offset:0 atIndex:5];
        [enc setBuffer:os_buf offset:0 atIndex:6];
        [enc setBuffer:oa_buf offset:0 atIndex:7];
        [enc setBuffer:oc_buf offset:0 atIndex:8];
        [enc setBytes:params length:sizeof(McCylGpuParamsC) atIndex:9];
        const NSUInteger tg = mc_cyl_pipe.maxTotalThreadsPerThreadgroup < 128
            ? mc_cyl_pipe.maxTotalThreadsPerThreadgroup : 128;
        [enc dispatchThreads:MTLSizeMake(nw, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted)
            return fail_solver(message, size, cmd.error.localizedDescription);
        memcpy(out_stats, os_buf.contents, nw * 4ul * sizeof(float));
        memcpy(out_aux, oa_buf.contents, nw * 4ul * sizeof(float));
        memcpy(out_counts, oc_buf.contents, nw * 4ul * sizeof(uint32_t));
        return 0;
    }
}

typedef struct {
    uint32_t n_cells;
    uint32_t n_pools;
    uint32_t n_events;
    uint32_t sub_steps;
    float gamma_rad_s_t;
} CestGpuParamsC;

int vlab_cest_multipool_gpu(const char *shader, size_t length,
                            const CestGpuParamsC *params,
                            const void *pools, size_t pools_bytes,
                            const void *events, size_t events_bytes,
                            const void *rf_b1, size_t rf_bytes,
                            const void *cells, size_t cells_bytes,
                            float *out_water,
                            char *message, size_t size) {
    @autoreleasepool {
        SolverMetalCtx *ctx = get_solver_ctx(shader, length);
        if (ctx->init_error) return fail_solver(message, size, ctx->init_error);
        id<MTLComputePipelineState> cest_pipe = get_solver_pipe(ctx, PIPE_CEST, @"cest_multipool_gpu", 0, message, size);
        if (!cest_pipe) return 1;
        const size_t nc = params->n_cells;
        id<MTLBuffer> pl_buf = make_solver_buf(ctx->device, pools, pools_bytes);
        id<MTLBuffer> ev_buf = make_solver_buf(ctx->device, events, events_bytes);
        id<MTLBuffer> rf_buf = make_solver_buf(ctx->device, rf_b1, rf_bytes);
        id<MTLBuffer> cl_buf = make_solver_buf(ctx->device, cells, cells_bytes);
        id<MTLBuffer> out_buf = [ctx->device newBufferWithLength:nc * 4ul * sizeof(float) + 16 options:MTLResourceStorageModeShared];
        if (!pl_buf || !ev_buf || !rf_buf || !cl_buf || !out_buf)
            return fail_solver(message, size, @"could not allocate Metal CEST buffers");
        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:cest_pipe];
        [enc setBuffer:pl_buf offset:0 atIndex:0];
        [enc setBuffer:ev_buf offset:0 atIndex:1];
        [enc setBuffer:rf_buf offset:0 atIndex:2];
        [enc setBuffer:cl_buf offset:0 atIndex:3];
        [enc setBuffer:out_buf offset:0 atIndex:4];
        [enc setBytes:params length:sizeof(CestGpuParamsC) atIndex:5];
        const NSUInteger tg = cest_pipe.maxTotalThreadsPerThreadgroup < 64
            ? cest_pipe.maxTotalThreadsPerThreadgroup : 64;
        [enc dispatchThreads:MTLSizeMake(nc, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted)
            return fail_solver(message, size, cmd.error.localizedDescription);
        memcpy(out_water, out_buf.contents, nc * 4ul * sizeof(float));
        return 0;
    }
}

typedef struct {
    uint32_t n_cells;
    uint32_t spins_per_cell;
    uint32_t n_events;
    uint32_t n_readouts;
    uint32_t rounds;
    float gamma_rad_s_t;
} SignalBatchParamsC;

int vlab_signal_batch_gpu(const char *shader, size_t length,
                          const SignalBatchParamsC *params,
                          const void *cells, size_t cells_bytes,
                          const void *spin_offsets, size_t spins_bytes,
                          const void *events, size_t events_bytes,
                          const void *rf_b1, size_t rf_bytes,
                          const void *rf_grad_eddy, size_t rf_grad_bytes,
                          float *out_readouts,
                          char *message, size_t size) {
    @autoreleasepool {
        SolverMetalCtx *ctx = get_solver_ctx(shader, length);
        if (ctx->init_error) return fail_solver(message, size, ctx->init_error);
        id<MTLComputePipelineState> signal_batch_pipe = get_solver_pipe(ctx, PIPE_SIGNAL_BATCH, @"signal_batch_gpu", 0, message, size);
        if (!signal_batch_pipe) return 1;
        const size_t n_out = (size_t)params->n_cells * (size_t)params->n_readouts;
        id<MTLBuffer> cl_buf = make_solver_buf(ctx->device, cells, cells_bytes);
        id<MTLBuffer> sp_buf = make_solver_buf(ctx->device, spin_offsets, spins_bytes);
        id<MTLBuffer> ev_buf = make_solver_buf(ctx->device, events, events_bytes);
        id<MTLBuffer> rf_buf = make_solver_buf(ctx->device, rf_b1, rf_bytes);
        id<MTLBuffer> rg_buf = make_solver_buf(ctx->device, rf_grad_eddy, rf_grad_bytes);
        id<MTLBuffer> out_buf = [ctx->device newBufferWithLength:n_out * 4ul * sizeof(float) + 16 options:MTLResourceStorageModeShared];
        if (!cl_buf || !sp_buf || !ev_buf || !rf_buf || !rg_buf || !out_buf)
            return fail_solver(message, size, @"could not allocate Metal signal-batch buffers");
        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:signal_batch_pipe];
        [enc setBuffer:cl_buf offset:0 atIndex:0];
        [enc setBuffer:sp_buf offset:0 atIndex:1];
        [enc setBuffer:ev_buf offset:0 atIndex:2];
        [enc setBuffer:rf_buf offset:0 atIndex:3];
        [enc setBuffer:rg_buf offset:0 atIndex:4];
        [enc setBuffer:out_buf offset:0 atIndex:5];
        [enc setBytes:params length:sizeof(SignalBatchParamsC) atIndex:6];
        NSUInteger max_tg = signal_batch_pipe.maxTotalThreadsPerThreadgroup;
        NSUInteger tg = 128;
        while (tg > max_tg && tg > 1) tg >>= 1;
        [enc dispatchThreadgroups:MTLSizeMake(params->n_cells, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted)
            return fail_solver(message, size, cmd.error.localizedDescription);
        memcpy(out_readouts, out_buf.contents, n_out * 4ul * sizeof(float));
        return 0;
    }
}

typedef struct {
    uint32_t n_voxels;
    uint32_t n_samples;
    uint32_t n_coils;
    uint32_t _pad;
} ReconGpuParamsC;

int vlab_recon_adjoint_gpu(const char *shader, size_t length,
                           const ReconGpuParamsC *params,
                           const void *vox_pos, size_t vox_bytes,
                           const void *k_weight, size_t kw_bytes,
                           const void *kspace, size_t ks_bytes,
                           const void *coil_maps, size_t coil_bytes,
                           float *out_img,
                           char *message, size_t size) {
    @autoreleasepool {
        SolverMetalCtx *ctx = get_solver_ctx(shader, length);
        if (ctx->init_error) return fail_solver(message, size, ctx->init_error);
        id<MTLComputePipelineState> recon_adjoint_pipe = get_solver_pipe(ctx, PIPE_RECON_ADJOINT, @"recon_adjoint_gpu", 0, message, size);
        if (!recon_adjoint_pipe) return 1;
        const size_t nv = params->n_voxels;
        id<MTLBuffer> vp_buf = make_solver_buf(ctx->device, vox_pos, vox_bytes);
        id<MTLBuffer> kw_buf = make_solver_buf(ctx->device, k_weight, kw_bytes);
        id<MTLBuffer> ks_buf = make_solver_buf(ctx->device, kspace, ks_bytes);
        id<MTLBuffer> cm_buf = make_solver_buf(ctx->device, coil_maps, coil_bytes);
        id<MTLBuffer> out_buf = [ctx->device newBufferWithLength:nv * 2ul * sizeof(float) + 16 options:MTLResourceStorageModeShared];
        if (!vp_buf || !kw_buf || !ks_buf || !cm_buf || !out_buf)
            return fail_solver(message, size, @"could not allocate Metal recon buffers");
        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:recon_adjoint_pipe];
        [enc setBuffer:vp_buf offset:0 atIndex:0];
        [enc setBuffer:kw_buf offset:0 atIndex:1];
        [enc setBuffer:ks_buf offset:0 atIndex:2];
        [enc setBuffer:cm_buf offset:0 atIndex:3];
        [enc setBuffer:out_buf offset:0 atIndex:4];
        [enc setBytes:params length:sizeof(ReconGpuParamsC) atIndex:5];
        const NSUInteger tg = recon_adjoint_pipe.maxTotalThreadsPerThreadgroup < 128
            ? recon_adjoint_pipe.maxTotalThreadsPerThreadgroup : 128;
        [enc dispatchThreads:MTLSizeMake(nv, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted)
            return fail_solver(message, size, cmd.error.localizedDescription);
        memcpy(out_img, out_buf.contents, nv * 2ul * sizeof(float));
        return 0;
    }
}

typedef struct {
    uint32_t n_walkers;
    uint32_t n_steps;
    uint32_t geom_kind;
    uint32_t flow_kind;
    uint32_t seed_lo;
    uint32_t seed_hi;
    float dt_s;
    float sigma;
    float geom_param;
    float step_keep;
    float surf_keep;
    float gamma_rad_s_t;
    float flow_a[4];
    float flow_dir[4];
} McFlowGpuParamsC;

int vlab_mc_walk_flow_gpu(const char *shader, size_t length,
                          const McFlowGpuParamsC *params,
                          const void *grad_wave, size_t grad_bytes,
                          float *out_stats,
                          char *message, size_t size) {
    @autoreleasepool {
        SolverMetalCtx *ctx = get_solver_ctx(shader, length);
        if (ctx->init_error) return fail_solver(message, size, ctx->init_error);
        id<MTLComputePipelineState> mc_flow_pipe = get_solver_pipe(ctx, PIPE_MC_FLOW, @"mc_walk_flow_gpu", 0, message, size);
        if (!mc_flow_pipe) return 1;
        const size_t nw = params->n_walkers;
        id<MTLBuffer> g_buf = make_solver_buf(ctx->device, grad_wave, grad_bytes);
        id<MTLBuffer> os_buf = [ctx->device newBufferWithLength:nw * 4ul * sizeof(float) + 16 options:MTLResourceStorageModeShared];
        if (!g_buf || !os_buf)
            return fail_solver(message, size, @"could not allocate Metal MC flow buffers");
        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:mc_flow_pipe];
        [enc setBuffer:g_buf offset:0 atIndex:0];
        [enc setBuffer:os_buf offset:0 atIndex:1];
        [enc setBytes:params length:sizeof(McFlowGpuParamsC) atIndex:2];
        const NSUInteger tg = mc_flow_pipe.maxTotalThreadsPerThreadgroup < 128
            ? mc_flow_pipe.maxTotalThreadsPerThreadgroup : 128;
        [enc dispatchThreads:MTLSizeMake(nw, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status != MTLCommandBufferStatusCompleted)
            return fail_solver(message, size, cmd.error.localizedDescription);
        memcpy(out_stats, os_buf.contents, nw * 4ul * sizeof(float));
        return 0;
    }
}

