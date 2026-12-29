#include <metal_stdlib>
using namespace metal;

// One workgroup accumulates eight receive channels at a single ADC time.
// All lanes participate in the reduction, including a partial final tile.
kernel void encode(device const float4 *points [[buffer(0)]],
                   device const float *decay [[buffer(1)]],
                   device const float2 *source [[buffer(2)]],
                   device const float4 *samples [[buffer(3)]],
                   device float2 *out [[buffer(4)]],
                   constant uint2 &shape [[buffer(5)]],
                   uint2 group [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_threadgroup]]) {
    const uint n = shape.x, channels = shape.y;
    const uint first = 8 * group.y;
    const float4 q = samples[group.x];
    float2 accum[8] = {};
    for (uint i = lane; i < n; i += 128) {
        const float cyc = dot(q, points[i]);
        const float phase = -2.0f * M_PI_F * (cyc - rint(cyc));
        float c;
        const float s = sincos(phase, c);
        const float2 rotation = float2(c, s) * exp(-decay[i] * q.w);
        for (uint j = 0; j < 8 && first + j < channels; ++j) {
            const float2 value = source[i * channels + first + j];
            accum[j] += value.x * rotation + value.y * float2(-rotation.y, rotation.x);
        }
    }
    threadgroup float2 partial[8][128];
    for (uint j = 0; j < 8; ++j) partial[j][lane] = accum[j];
    for (uint stride = 64; stride > 0; stride >>= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < stride) {
            for (uint j = 0; j < 8; ++j) partial[j][lane] += partial[j][lane + stride];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < 8 && first + lane < channels)
        out[group.x * channels + first + lane] = partial[lane][0];
}

struct ExtendedParams {
    uint n;
    uint channels;
    uint m;
    uint n_dyn;
    uint has_maxwell;
    float maxwell_scale; // GAMMA_HZ_PER_T / (2 * B0_T)
    float alpha;
    float alpha_comp;    // 1 - alpha
};

// Extended receiver encoding kernel supporting nonlinear Phi(r), static & dynamic B0 shims,
// B0 eddy-current phase, and concomitant (Maxwell) Bernstein quadratic moments on Apple Silicon GPU.
kernel void encode_extended(device const float4 *mapped_b0 [[buffer(0)]],   // (phi_x, phi_y, phi_z, b0_eff)
                            device const float4 *orig_r2 [[buffer(1)]],     // (x, y, z, r2star)
                            device const float2 *source [[buffer(2)]],      // (N * C) pre-multiplied image*coil
                            device const float4 *samples [[buffer(3)]],     // (kx, ky, kz, t)
                            device const float *b0_eddy [[buffer(4)]],      // (M) cycles
                            device const float *maxwell [[buffer(5)]],      // (M * 6) [xx,yy,zz,xy,xz,yz]
                            device const float *dyn_sens [[buffer(6)]],     // (n_dyn * N)
                            device const float *dyn_int [[buffer(7)]],      // (n_dyn * M)
                            device float2 *out [[buffer(8)]],
                            constant ExtendedParams &p [[buffer(9)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_threadgroup]]) {
    const uint s_idx = group.x;
    const uint first = 8 * group.y;
    const float4 q = samples[s_idx];
    const float eddy = b0_eddy[s_idx];
    float mw0 = 0.0f, mw1 = 0.0f, mw2 = 0.0f, mw3 = 0.0f, mw4 = 0.0f, mw5 = 0.0f;
    if (p.has_maxwell != 0u) {
        const uint mb = s_idx * 6u;
        mw0 = maxwell[mb + 0u];
        mw1 = maxwell[mb + 1u];
        mw2 = maxwell[mb + 2u];
        mw3 = maxwell[mb + 3u];
        mw4 = maxwell[mb + 4u];
        mw5 = maxwell[mb + 5u];
    }
    const float a2 = p.alpha * p.alpha;
    const float b2 = p.alpha_comp * p.alpha_comp;
    float2 accum[8] = {};
    for (uint i = lane; i < p.n; i += 128) {
        const float4 mp = mapped_b0[i];
        const float4 xr = orig_r2[i];
        float cyc = dot(q, mp) + eddy;
        for (uint d = 0u; d < p.n_dyn; ++d) {
            cyc += dyn_sens[d * p.n + i] * dyn_int[d * p.m + s_idx];
        }
        if (p.has_maxwell != 0u) {
            const float x = xr.x, y = xr.y, z = xr.z;
            const float term = (mw0 + mw1) * (z * z)
                             + mw2 * (a2 * x * x + b2 * y * y)
                             - 2.0f * (p.alpha * mw4 * x * z + p.alpha_comp * mw5 * y * z);
            cyc += p.maxwell_scale * term;
        }
        const float phase = -2.0f * M_PI_F * (cyc - rint(cyc));
        float c;
        const float s = sincos(phase, c);
        const float2 rotation = float2(c, s) * exp(-xr.w * q.w);
        for (uint j = 0; j < 8 && first + j < p.channels; ++j) {
            const float2 value = source[i * p.channels + first + j];
            accum[j] += value.x * rotation + value.y * float2(-rotation.y, rotation.x);
        }
    }
    threadgroup float2 partial[8][128];
    for (uint j = 0; j < 8; ++j) partial[j][lane] = accum[j];
    for (uint stride = 64; stride > 0; stride >>= 1) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < stride) {
            for (uint j = 0; j < 8; ++j) partial[j][lane] += partial[j][lane + stride];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < 8 && first + lane < p.channels)
        out[s_idx * p.channels + first + lane] = partial[lane][0];
}

struct PtxGpuParams {
    uint n;
    uint samples;
    uint channels;
    uint has_grad;
    uint substeps;
    float dt_sub;
    float e1_half;
    float e2_half;
    float rec_half;
    float gamma_hz_per_t;
};

// Parallel 3D multi-channel pTx Bloch excitation kernel (one GPU thread per 3D voxel).
// Uses exact Strang-split T1/T2 relaxation + Rodrigues rotation in the rotating frame.
kernel void ptx_excite(device const float4 *xyz_b0 [[buffer(0)]],      // (x, y, z, b0_hz)
                       device const float2 *hz_per_volt [[buffer(1)]], // (N * C)
                       device const float2 *volts [[buffer(2)]],       // (T * C)
                       device const float4 *grad_eddy [[buffer(3)]],   // (T) (gx, gy, gz, b0_eddy_hz)
                       device float4 *out_m [[buffer(4)]],             // (N) (Mx, My, Mz, 1.0)
                       constant PtxGpuParams &p [[buffer(5)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= p.n) return;
    const float4 xb = xyz_b0[i];
    const float3 pos = xb.xyz;
    const float b0 = xb.w;
    // Cache per-voxel sensitivities in registers (C <= 16).
    float2 sens[16];
    for (uint c = 0u; c < p.channels; ++c) {
        sens[c] = hz_per_volt[i * p.channels + c];
    }
    float3 m = float3(0.0f, 0.0f, 1.0f);
    const float two_pi = 2.0f * M_PI_F;
    const float e1 = p.e1_half;
    const float e2 = p.e2_half;
    const float rec = p.rec_half;

    for (uint j = 0u; j < p.samples; ++j) {
        // Effective complex RF in Hz: sum_c sens[c] * volts[j, c].
        float bx_hz = 0.0f, by_hz = 0.0f;
        const uint vbase = j * p.channels;
        for (uint c = 0u; c < p.channels; ++c) {
            const float2 s = sens[c];
            const float2 v = volts[vbase + c];
            bx_hz += s.x * v.x - s.y * v.y;
            by_hz += s.x * v.y + s.y * v.x;
        }
        float off_hz = -b0;
        if (p.has_grad != 0u) {
            const float4 ge = grad_eddy[j];
            off_hz -= dot(pos, ge.xyz) * p.gamma_hz_per_t + ge.w;
        }
        // Rotation vector omega * dt_sub: dM/dt = gamma M x B = (-gamma B) x M, matching `vlab::bloch::rotation`.
        const float3 w = float3(-two_pi * bx_hz * p.dt_sub,
                                -two_pi * by_hz * p.dt_sub,
                                -two_pi * off_hz * p.dt_sub);
        const float theta2 = dot(w, w);
        float a_c = 1.0f, b_c = 0.5f;
        if (theta2 > 1e-4f) {
            const float theta = sqrt(theta2);
            const float sh = sin(0.5f * theta);
            a_c = sin(theta) / theta;
            b_c = 2.0f * (sh * sh) / theta2;
        } else {
            a_c = 1.0f - theta2 / 6.0f;
            b_c = 0.5f - theta2 / 24.0f;
        }
        for (uint s = 0u; s < p.substeps; ++s) {
            // Half relaxation
            m = float3(m.x * e2, m.y * e2, m.z * e1 + rec);
            // Rodrigues rotation: m' = m + a*(w x m) + b*(w x (w x m))
            const float3 wxm = cross(w, m);
            const float3 wxwxm = cross(w, wxm);
            m = m + a_c * wxm + b_c * wxwxm;
            // Half relaxation
            m = float3(m.x * e2, m.y * e2, m.z * e1 + rec);
        }
    }
    out_m[i] = float4(m.x, m.y, m.z, 1.0f);
}
