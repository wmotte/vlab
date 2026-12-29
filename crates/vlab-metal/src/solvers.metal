#include <metal_stdlib>
using namespace metal;

// ============================================================================
// 1. Complete 2D/3D MRI Image 1-Pool Bloch Forward Simulation Kernel
// ============================================================================

struct ImageGpuParams {
    uint n_spins;
    uint n_events;
    uint n_samples;
    uint n_coils;
    uint rounds;
    uint n_groups;
    float gamma_rad_s_t; // 2 * pi * gamma_hz_per_t (already scaled for nucleus)
};

// Packed flat event tape (32 bytes per event):
//   kind == 0: Wait  -> a = (mx, my, mz, dt),     b = (b0_eddy_c, 0, 0, 0)
//   kind == 1: Pulse -> a = (rf_off, rf_len, dt, carrier), b = (grad_off_plus1, 0, 0, 0)
//   kind == 2: Sample-> a = (sample_idx, cos_rx, sin_rx, 0), b = (0, 0, 0, 0)
struct GpuEvent {
    uint kind;
    uint u0;
    uint u1;
    uint u2;
    float4 a;
    float4 b;
};

struct GpuSpin {
    float4 pos_weight; // (x, y, z, weight)
    float4 b0_b1_t1_t2; // (b0_hz, b1_rel_scaled, inv_t1, inv_t2)
    uint voxel_idx;
    uint _pad0;
    uint _pad1;
    uint _pad2;
};

static inline float3 rodrigues_rotate(float3 m, float2 b1, float offset_hz, float dt, float gamma) {
    // Matches `vlab::bloch::rotation`: dM/dt = M x (gamma B) = (-gamma B) x M.
    const float wx = -gamma * b1.x;
    const float wy = -gamma * b1.y;
    const float wz = -2.0f * M_PI_F * offset_hz;
    const float w = sqrt(wx * wx + wy * wy + wz * wz);
    const float theta = w * dt;
    if (theta < 1e-12f) return m;
    const float inv_w = 1.0f / w;
    const float3 k = float3(wx, wy, wz) * inv_w;
    float c;
    const float s = sincos(theta, c);
    const float sh = sin(0.5f * theta);
    const float one_minus_c = 2.0f * sh * sh;
    const float kdm = dot(k, m);
    const float3 kxm = cross(k, m);
    return m * c + kxm * s + k * (kdm * one_minus_c);
}

// 128 threads per threadgroup execute the event tape in lockstep; at each Sample event,
// Accurate `1 - exp(-x)` for f32 avoiding catastrophic cancellation when `x << 1`
// (e.g. `dt = 10 us, T1 = 2 s => x = 5e-6`).
static inline float one_minus_exp_neg(float x) {
    if (x < 1.0e-3f) {
        return x * (1.0f - 0.5f * x * (1.0f - x * (1.0f / 3.0f)));
    }
    return 1.0f - exp(-x);
}

// threadgroup reduction sums all 128 spins per coil into `group_out[group * M * C + s * C + c]`.
kernel void image_sim_1pool(device const GpuSpin *spins [[buffer(0)]],
                            device const GpuEvent *events [[buffer(1)]],
                            device const float2 *rf_b1 [[buffer(2)]],
                            device const float4 *rf_grad_eddy [[buffer(3)]],
                            device const float2 *coil_maps [[buffer(4)]], // [coil * n_voxels + voxel]
                            device float2 *group_out [[buffer(5)]],
                            constant ImageGpuParams &p [[buffer(6)]],
                            constant uint &n_voxels [[buffer(7)]],
                            uint group_id [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_threadgroup]],
                            uint simd_lane [[thread_index_in_simdgroup]],
                            uint simd_id [[simdgroup_index_in_threadgroup]],
                            uint simd_groups [[simdgroups_per_threadgroup]]) {
    const uint spin_idx = group_id * 128u + lane;
    const bool active = spin_idx < p.n_spins;
    GpuSpin sp;
    if (active) {
        sp = spins[spin_idx];
    } else {
        sp.pos_weight = float4(0.0f);
        sp.b0_b1_t1_t2 = float4(0.0f);
        sp.voxel_idx = 0u;
    }

    float3 m = float3(0.0f, 0.0f, 1.0f);
    // Batch up to 4 coils per threadgroup reduction (4x fewer threadgroup barriers on 32-ch arrays).
    threadgroup float2 sg_sum[4][32];

    for (uint rnd = 0u; rnd < p.rounds; ++rnd) {
        const bool record = (rnd + 1u == p.rounds);
        for (uint ei = 0u; ei < p.n_events; ++ei) {
            const GpuEvent ev = events[ei];
            if (ev.kind == 0u) {
                if (active) {
                    const float dt = ev.a.w;
                    const float turn = sp.b0_b1_t1_t2.x * dt
                                     + dot(ev.a.xyz, sp.pos_weight.xyz)
                                     + ev.b.x;
                    // Reduce large spoiler/readout cycle counts to [-0.5, 0.5] before f32 sincos.
                    const float turn_red = turn - rint(turn);
                    float c;
                    const float s = sincos(2.0f * M_PI_F * turn_red, c);
                    const float rx = m.x * c - m.y * s;
                    const float ry = m.x * s + m.y * c;
                    if (dt > 0.0f) {
                        const float x1 = dt * sp.b0_b1_t1_t2.z;
                        const float e1 = exp(-x1);
                        const float e2 = exp(-dt * sp.b0_b1_t1_t2.w);
                        m = float3(rx * e2, ry * e2, m.z * e1 + one_minus_exp_neg(x1));
                    } else {
                        m = float3(rx, ry, m.z);
                    }
                }
            } else if (ev.kind == 1u) {
                if (active) {
                    const uint rf_off = ev.u0;
                    const uint rf_len = ev.u1;
                    const uint grad_off1 = ev.u2; // 0 = no grad/eddy, else 1-based offset
                    const float dt = ev.a.x;
                    const float carrier = ev.a.y;
                    // Match CPU 10 us Strang-splitting accuracy on long RF samples.
                    const uint sub = max(1u, uint(ceil(dt / 10.0e-6f)));
                    const float sub_dt = dt / float(sub);
                    const float x1_half = 0.5f * sub_dt * sp.b0_b1_t1_t2.z;
                    const float e1 = exp(-x1_half);
                    const float e2 = exp(-0.5f * sub_dt * sp.b0_b1_t1_t2.w);
                    const float rec = one_minus_exp_neg(x1_half);
                    const float b1_scale = sp.b0_b1_t1_t2.y;
                    for (uint j = 0u; j < rf_len; ++j) {
                        float f_pulseq = sp.b0_b1_t1_t2.x;
                        if (grad_off1 != 0u) {
                            const float4 ge = rf_grad_eddy[(grad_off1 - 1u) + j];
                            f_pulseq += dot(ge.xyz, sp.pos_weight.xyz) + ge.w;
                        }
                        const float2 b1 = rf_b1[rf_off + j] * b1_scale;
                        for (uint k = 0u; k < sub; ++k) {
                            m = float3(m.x * e2, m.y * e2, m.z * e1 + rec);
                            m = rodrigues_rotate(m, b1, -f_pulseq + carrier, sub_dt, p.gamma_rad_s_t);
                            m = float3(m.x * e2, m.y * e2, m.z * e1 + rec);
                        }
                    }
                    if (carrier != 0.0f) {
                        const float cturn = carrier * (dt * float(rf_len));
                        const float cturn_red = cturn - rint(cturn);
                        float c;
                        const float s = sincos(2.0f * M_PI_F * cturn_red, c);
                        m = float3(m.x * c - m.y * s, m.x * s + m.y * c, m.z);
                    }
                }
            } else if (ev.kind == 2u && record) {
                const uint s_idx = ev.u0;
                const float cos_rx = ev.a.x;
                const float sin_rx = ev.a.y;
                float2 base_sig = float2(0.0f);
                if (active) {
                    // Signal is (Mx - i My) * (cos_rx + i sin_rx) * weight
                    const float sr = m.x * cos_rx + m.y * sin_rx;
                    const float si = m.x * sin_rx - m.y * cos_rx;
                    base_sig = float2(sr, si) * sp.pos_weight.w;
                }
                const uint base_out = (group_id * p.n_samples + s_idx) * p.n_coils;
                for (uint c0 = 0u; c0 < p.n_coils; c0 += 4u) {
                    const uint count = min(4u, p.n_coils - c0);
                    for (uint k = 0u; k < count; ++k) {
                        const uint c = c0 + k;
                        float2 val = base_sig;
                        if (active && n_voxels > 0u) {
                            const float2 sc = coil_maps[c * n_voxels + sp.voxel_idx];
                            val = float2(base_sig.x * sc.x - base_sig.y * sc.y,
                                         base_sig.x * sc.y + base_sig.y * sc.x);
                        }
                        const float2 sg = float2(simd_sum(val.x), simd_sum(val.y));
                        if (simd_lane == 0u) {
                            sg_sum[k][simd_id] = sg;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (lane < count) {
                        float2 total = float2(0.0f);
                        for (uint g = 0u; g < simd_groups; ++g) {
                            total += sg_sum[lane][g];
                        }
                        group_out[base_out + c0 + lane] = total;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }
}

// ============================================================================
// 2. Massively Parallel 3D Monte-Carlo Diffusion Kernel (1 thread per walker)
// ============================================================================

struct McGpuParams {
    uint n_walkers;
    uint n_steps;
    uint geom_kind; // 0 = Free, 1 = ParallelPlates, 2 = ClosedSphere, 3 = ClosedCylinder
    uint seed_lo;
    uint seed_hi;
    float dt_s;
    float sigma;      // sqrt(2 * D * dt)
    float geom_param; // spacing (plates) or radius (sphere/cylinder)
    float step_keep;  // exp(-dt / T2)
    float surf_keep;  // Brownstein-Tarr + membrane MT attenuation per bounce
    float gamma_rad_s_t;
    float _pad;
    float4 axis;      // normal (plates) or axis (cylinder), unit vector in xyz
    float4 basis_u;   // orthonormal transverse u
    float4 basis_v;   // orthonormal transverse v
};

// Philox4x32-10 (Salmon et al. 2011, doi:10.1145/2063384.2063405): a keyed bijection of the
// counter, so distinct (walker, draw, purpose) never share a block and need no stored state.
static inline uint4 philox4x32(uint4 c, uint2 key) {
    for (uint round = 0u; round < 10u; ++round) {
        const uint lo0 = 0xD2511F53u * c.x, hi0 = mulhi(0xD2511F53u, c.x);
        const uint lo1 = 0xCD9E8D57u * c.z, hi1 = mulhi(0xCD9E8D57u, c.z);
        c = uint4(hi1 ^ c.y ^ key.x, lo1, hi0 ^ c.w ^ key.y, lo0);
        key += uint2(0x9E3779B9u, 0xBB67AE85u);
    }
    return c;
}

// Four uniform numbers in (0, 1].
static inline float4 uniform4(uint4 counter, uint2 key) {
    return (float4(philox4x32(counter, key)) + 0.5f) * 0x1p-32f;
}

// Three normal numbers from one block (Box-Muller).
static inline float3 normal3(float4 u) {
    const float2 r = sqrt(-2.0f * log(u.xz));
    float c1;
    const float s1 = sincos(2.0f * M_PI_F * u.y, c1);
    return float3(r.x * c1, r.x * s1, r.y * cos(2.0f * M_PI_F * u.w));
}

// Specular reflection of a step from `q` inside the unit ball, as on the CPU; lengths in radii, so
// that their squares stay far from the smallest float. Returns the end point and counts the hits.
static inline float3 reflect_in_ball(float3 q, float3 d, thread uint &hits) {
    for (uint k = 0u; k < 16u; ++k) {
        const float3 cand = q + d;
        if (dot(cand, cand) <= 1.0f) return cand;
        const float a = dot(d, d);
        if (a < 1e-20f) return q;
        const float b = dot(q, d);
        const float disc = sqrt(max(b * b - a * (dot(q, q) - 1.0f), 0.0f));
        const float t = clamp((disc - b) / a, 0.0f, 1.0f);
        const float3 n = normalize(q + d * t);
        const float3 rem = d * (1.0f - t);
        d = rem - n * (2.0f * dot(rem, n));
        q = n * (1.0f - 1e-6f);
        hits += 1u;
    }
    return q;
}

// Output per walker: float4(w*cos(phi), w*sin(phi), phi, msd) and uint2(crossings, reflections).
kernel void mc_walk_gpu(device const float4 *grad_wave [[buffer(0)]],
                        device float4 *out_stats [[buffer(1)]],
                        device uint2 *out_counts [[buffer(2)]],
                        constant McGpuParams &p [[buffer(3)]],
                        uint wid [[thread_position_in_grid]]) {
    if (wid >= p.n_walkers) return;
    // Counter: walker, step or try, purpose (0 = steps, 1 = starting place).
    const uint2 key = uint2(p.seed_lo, p.seed_hi);

    float3 pos = float3(0.0f);
    if (p.geom_kind == 1u) {
        // Uniform in [0, spacing) along axis
        pos = p.axis.xyz * (uniform4(uint4(wid, 0u, 1u, 0u), key).x * p.geom_param);
    } else if (p.geom_kind == 2u) {
        // Uniform inside closed sphere of radius R
        for (uint tries = 0u; tries < 64u; ++tries) {
            const float3 cand = uniform4(uint4(wid, tries, 1u, 0u), key).xyz * 2.0f - 1.0f;
            if (dot(cand, cand) <= 1.0f) {
                pos = cand * p.geom_param;
                break;
            }
        }
    } else if (p.geom_kind == 3u) {
        // Uniform inside closed cylinder disk of radius R
        for (uint tries = 0u; tries < 64u; ++tries) {
            const float2 q = uniform4(uint4(wid, tries, 1u, 0u), key).xy * 2.0f - 1.0f;
            if (dot(q, q) <= 1.0f) {
                pos = (p.basis_u.xyz * q.x + p.basis_v.xyz * q.y) * p.geom_param;
                break;
            }
        }
    }

    const float3 r0 = pos;
    // ClosedCylinder center offset packed into unused w-lanes (`basis_u.w`, `basis_v.w`).
    const float3 cyl_offset = (p.geom_kind == 3u)
        ? (p.basis_u.xyz * p.basis_u.w + p.basis_v.xyz * p.basis_v.w)
        : float3(0.0f);
    float phi = 0.0f;
    float phi_comp = 0.0f;
    float weight = 1.0f;
    uint reflections = 0u;
    uint bounce_cap_hits = 0u;
    const float g_dt = p.gamma_rad_s_t * p.dt_s;

    for (uint s = 0u; s < p.n_steps; ++s) {
        const float3 r_prev = pos;
        const float3 step = normal3(uniform4(uint4(wid, s, 0u, 0u), key)) * p.sigma;
        float3 cand = pos + step;

        if (p.geom_kind == 1u) {
            // Reflective parallel plates at 0 and L along axis
            const float L = p.geom_param;
            float u = dot(cand, p.axis.xyz);
            float3 perp = cand - p.axis.xyz * u;
            uint b = 0u;
            while ((u < 0.0f || u > L) && b < 16u) {
                if (u < 0.0f) {
                    u = -u;
                } else {
                    u = 2.0f * L - u;
                }
                reflections += 1u;
                weight *= p.surf_keep;
                b += 1u;
            }
            if (u < 0.0f || u > L) {
                bounce_cap_hits += 1u;
            }
            pos = perp + p.axis.xyz * clamp(u, 0.0f, L);
        } else if (p.geom_kind == 2u) {
            // Reflective closed sphere of radius R
            const float R = p.geom_param;
            uint hits = 0u;
            pos = reflect_in_ball(r_prev / R, step / R, hits) * R;
            if (hits >= 16u) bounce_cap_hits += 1u;
            reflections += hits;
            for (uint k = 0u; k < hits; ++k) weight *= p.surf_keep;
        } else if (p.geom_kind == 3u) {
            // Reflective closed cylinder of radius R: free along the axis, a disk across it
            const float R = p.geom_param;
            const float3 u = p.basis_u.xyz, v = p.basis_v.xyz;
            uint hits = 0u;
            const float3 q = reflect_in_ball(float3(dot(r_prev, u), dot(r_prev, v), 0.0f) / R,
                                             float3(dot(step, u), dot(step, v), 0.0f) / R, hits) * R;
            pos = p.axis.xyz * dot(cand, p.axis.xyz) + u * q.x + v * q.y;
            if (hits >= 16u) bounce_cap_hits += 1u;
            reflections += hits;
            for (uint k = 0u; k < hits; ++k) weight *= p.surf_keep;
        } else {
            pos = cand;
        }

        const float3 r_mid = 0.5f * (r_prev + pos) + cyl_offset;
        // Kahan-compensated phase accumulation reduces f32 drift over thousands of steps.
        const float y = g_dt * dot(grad_wave[s].xyz, r_mid) - phi_comp;
        const float t_phi = phi + y;
        phi_comp = (t_phi - phi) - y;
        phi = t_phi;
        weight *= p.step_keep;
    }

    const float turns = phi * (0.5f / M_PI_F);
    const float phi_red = 2.0f * M_PI_F * (turns - rint(turns));
    float c;
    const float sn = sincos(phi_red, c);
    const float3 disp = pos - r0;
    out_stats[wid] = float4(weight * c, weight * sn, phi, dot(disp, disp));
    // Metal MC only runs impermeable geometries (0 crossings), so lane x reports bounce_cap_hits.
    out_counts[wid] = uint2(bounce_cap_hits, reflections);
}

// ============================================================================
// 3. Massively Parallel 1-Pool Bloch GRAPE Forward + Reverse-Mode VJP Kernel
// ============================================================================

struct AdBlochParams {
    uint n_points;
    uint n_steps;
    float dt_s;
    float e1;
    float e2;
    float gamma_rad_s_t;
};

struct AdPoint {
    float4 b1_b0_w_pad;  // (b1_scale, b0_hz, weight, 0)
    float4 target_m;     // (tx, ty, tz, 0)
};

// Exact Rodrigues rotation + VJP for one time step on GPU:
// 1 thread per ensemble point computes its loss and writes per-point gradients to `grad_out[p * N + k]`
// (reduced deterministically across points on host).
kernel void autodiff_bloch_vjp(device const float2 *rf_b1 [[buffer(0)]],
                               device const AdPoint *points [[buffer(1)]],
                               device float *loss_out [[buffer(2)]],
                               device float2 *grad_out [[buffer(3)]], // [n_points * n_steps]
                               device float4 *state_hist [[buffer(4)]], // [n_points * (n_steps + 1)]
                               constant AdBlochParams &p [[buffer(5)]],
                               uint pid [[thread_position_in_grid]]) {
    if (pid >= p.n_points) return;
    const AdPoint pt = points[pid];
    const float b1_scale = pt.b1_b0_w_pad.x;
    const float b0_hz = pt.b1_b0_w_pad.y;
    const float weight = pt.b1_b0_w_pad.z;
    const float3 target = pt.target_m.xyz;
    const uint h_base = pid * (p.n_steps + 1u);
    const float rec = 1.0f - p.e1;

    // 1. Forward pass recording M[k] before each step.
    float3 m = float3(0.0f, 0.0f, 1.0f);
    state_hist[h_base] = float4(m, 0.0f);
    for (uint k = 0u; k < p.n_steps; ++k) {
        const float2 b1 = rf_b1[k] * b1_scale;
        m = rodrigues_rotate(m, b1, b0_hz, p.dt_s, p.gamma_rad_s_t);
        m = float3(m.x * p.e2, m.y * p.e2, m.z * p.e1 + rec);
        state_hist[h_base + k + 1u] = float4(m, 0.0f);
    }

    // MSE objective: weight * ||m - target||^2
    const float3 diff = m - target;
    loss_out[pid] = weight * dot(diff, diff);
    float3 adj = 2.0f * weight * diff;

    // 2. Exact reverse-mode adjoint pass.
    const uint g_base = pid * p.n_steps;
    for (int k = int(p.n_steps) - 1; k >= 0; --k) {
        const float3 m_in = state_hist[h_base + uint(k)].xyz;
        // Adjoint of relaxation `m_out = (rx*e2, ry*e2, rz*e1 + 1 - e1)`
        const float3 bar_rot = float3(adj.x * p.e2, adj.y * p.e2, adj.z * p.e1);
        const float2 b1 = rf_b1[uint(k)] * b1_scale;
        const float wx = -p.gamma_rad_s_t * b1.x;
        const float wy = -p.gamma_rad_s_t * b1.y;
        const float wz = -2.0f * M_PI_F * b0_hz;
        const float w2 = wx * wx + wy * wy + wz * wz;
        const float w = sqrt(w2);
        const float theta = w * p.dt_s;

        if (theta < 1e-6f) {
            // Small-angle exact linearization: R(w*dt) m ≈ m + dt * (w x m)
            const float3 wv = float3(wx, wy, wz);
            // d(bar . (w x m)) / dm = bar x w
            adj = bar_rot + p.dt_s * cross(bar_rot, wv);
            // d(bar . (w x m)) / dw = m x bar
            const float3 bw = p.dt_s * cross(m_in, bar_rot);
            grad_out[g_base + uint(k)] = float2(bw.x, bw.y) * (-p.gamma_rad_s_t * b1_scale);
        } else {
            const float inv_w = 1.0f / w;
            const float3 kv = float3(wx, wy, wz) * inv_w;
            float c;
            const float s = sincos(theta, c);
            const float omc = 1.0f - c;
            const float kdm = dot(kv, m_in);
            const float3 kxm = cross(kv, m_in);

            // Adjoint w.r.t. m_in: R^T bar_rot = R(-theta) bar_rot
            adj = bar_rot * c - cross(kv, bar_rot) * s + kv * (dot(kv, bar_rot) * omc);

            // Adjoint w.r.t. theta and unit axis kv:
            // dm_rot/dtheta = -m*s + kxm*c + k*(kdm*s)
            const float bar_theta = dot(bar_rot, -m_in * s + kxm * c + kv * (kdm * s));
            // dm_rot/dk = s * (m x bar) + omc * (kdm * bar + dot(bar, k) * m)
            const float3 bar_k = s * cross(m_in, bar_rot)
                               + omc * (kdm * bar_rot + dot(bar_rot, kv) * m_in);
            // Chain rule from (theta = w*dt, k = w_vec / w) to w_vec:
            const float3 bar_w = kv * (bar_theta * p.dt_s)
                               + (bar_k - kv * dot(bar_k, kv)) * inv_w;
            grad_out[g_base + uint(k)] = float2(bar_w.x, bar_w.y) * (-p.gamma_rad_s_t * b1_scale);
        }
    }
}

// ============================================================================
// 4. Shared Helpers for Extended Metal Kernels
// ============================================================================

// Log-spaced Super-Lorentzian absorption lookup:
// `sl_table` has 512 entries of `g(f, T2b=1)` on `log(u)` for `u = 2*pi*f*T2b in [1e-4, 100.0]`.
static inline float sl_lookup(device const float *sl_table, float f_abs_hz, float t2_bound) {
    const float f_eff = max(f_abs_hz, 1000.0f);
    const float u = 2.0f * M_PI_F * f_eff * t2_bound;
    const float log_min = -9.21034037f; // ln(1e-4)
    const float log_max =  4.60517019f; // ln(100.0)
    if (u <= 1.0e-4f) return t2_bound * sl_table[0];
    if (u >= 100.0f) return 0.0f;
    const float pos = (log(u) - log_min) * (511.0f / (log_max - log_min));
    const uint i0 = min(uint(pos), 510u);
    const float frac = pos - float(i0);
    return t2_bound * mix(sl_table[i0], sl_table[i0 + 1u], frac);
}

// Exact 2x2 longitudinal relaxation + exchange step for `[Wz, Bz]` (normalised to equilibrium 1)
// with optional Super-Lorentzian saturation rate `w_sat` on the bound pool.
static inline float2 mt_longitudinal_step(float2 zb, float dt, float r1w, float r1b,
                                          float k_wb, float k_bw, float w_sat) {
    // d(Wz)/dt = -r1w*(Wz - 1) - k_wb*Wz + k_wb*Bz   (since equilibrium Bz = 1, Wz = 1)
    // d(Bz)/dt = -r1b*(Bz - 1) - k_bw*Bz + k_bw*Wz - w_sat*Bz
    // Matrix A = [-(r1w + k_wb), k_wb; k_bw, -(r1b + k_bw + w_sat)], rhs b = [r1w; r1b].
    const float a00 = -(r1w + k_wb);
    const float a01 = k_wb;
    const float a10 = k_bw;
    const float a11 = -(r1b + k_bw + w_sat);
    const float tr = a00 + a11;
    const float det = a00 * a11 - a01 * a10;
    // Steady state z_ss = -A^{-1} b
    const float inv_det = (abs(det) > 1.0e-20f) ? (1.0f / det) : 0.0f;
    const float z_ss0 = (-a11 * r1w + a01 * r1b) * inv_det;
    const float z_ss1 = ( a10 * r1w - a00 * r1b) * inv_det;
    const float2 dz = zb - float2(z_ss0, z_ss1);
    const float half_tr = 0.5f * tr;
    const float disc = max(half_tr * half_tr - det, 0.0f);
    const float s = sqrt(disc);
    const float l1 = half_tr + s;
    const float l2 = half_tr - s;
    const float e1 = exp(l1 * dt);
    const float e2 = exp(l2 * dt);
    float c0, c1;
    if (2.0f * s * dt < 1.0e-4f) {
        const float em = exp(half_tr * dt);
        c0 = em * (1.0f - half_tr * dt);
        c1 = em * dt;
    } else {
        const float inv_2s = 1.0f / (2.0f * s);
        c0 = (l1 * e2 - l2 * e1) * inv_2s;
        c1 = (e1 - e2) * inv_2s;
    }
    // exp(A*dt) = c0 * I + c1 * A
    const float2 next_dz = float2(
        (c0 + c1 * a00) * dz.x + (c1 * a01) * dz.y,
        (c1 * a10) * dz.x + (c0 + c1 * a11) * dz.y
    );
    return float2(z_ss0, z_ss1) + next_dz;
}

// ============================================================================
// 5. Extended 2D/3D MRI Image Metal Kernel (2-pool MT, pTx, diffusion, motion,
//    concomitant fields, B0 drift, rotating susceptibility, triggered dummies)
// ============================================================================

struct ImageExtParams {
    uint n_spins;
    uint n_events;
    uint n_samples;
    uint n_coils;
    uint n_voxels;
    uint n_tx;
    uint rounds;
    uint n_groups;
    uint dim_x;
    uint dim_y;
    uint dim_z;
    uint flags; // bit0: motion, bit1: concomitant, bit2: ptx, bit3: b0_map, bit4: rot_dipole,
                // bit5: b1_map (after the B0 map in the same buffer)
    float gamma_rad_s_t;
    float b0_t;
    float mw_alpha;
    float gamma_ratio;
    float4 first_center_m; // (cx0, cy0, cz0, 0)
    float4 voxel_size_m;   // (dx, dy, dz, 0)
    float4 z0_m;           // (z0_x, z0_y, 0, 0)
};

struct GpuSpinExt {
    float4 pos_weight;  // (x_map, y_map, z_map, weight)
    float4 pos_raw_b0;  // (x_raw, y_raw, z_raw, base_b0_hz)
    float4 b1_relax;    // (b1_rel_scaled, r1_water, r2_water, bound_fraction)
    float4 mt_params;   // (k_bw, r1_bound, t2_bound, bound_offset_hz)
    float4 diff0;       // (dxx, dyy, dzz, dxy)
    float4 diff1_meta;  // (dxz, dyz, as_float(voxel_idx), as_float(spin_flags))
};

struct GpuEventExt {
    uint4 u; // kind, u1, u2, u3
    float4 a;
    float4 b;
};

struct GpuEventAux {
    float4 b_inc0;     // (bxx, byy, bzz, 2*bxy)
    float4 b_inc1;     // (2*bxz, 2*byz, mw_xx, mw_yy)
    float4 mw1;        // (mw_zz, mw_xy, mw_xz, mw_yz)
    float4 drift_grad; // (dgx, dgy, dgz, drift at the origin during a pulse in Hz)
    float4 mot_r0;     // (R00, R01, R02, tx)
    float4 mot_r1;     // (R10, R11, R12, ty)
    float4 mot_r2;     // (R20, R21, R22, tz)
    float4 b_mz0;      // stored along B0: (bxx, byy, bzz, 2*bxy)
    float4 b_mz1;      // (2*bxz, 2*byz, 0, 0)
};

static inline float b_dot_d(float4 b0, float4 b1, GpuSpinExt sp) {
    return dot(sp.diff0, b0) + sp.diff1_meta.x * b1.x + sp.diff1_meta.y * b1.y;
}

static inline float3 apply_affine(GpuEventAux aux, float3 p) {
    return float3(
        dot(aux.mot_r0.xyz, p) + aux.mot_r0.w,
        dot(aux.mot_r1.xyz, p) + aux.mot_r1.w,
        dot(aux.mot_r2.xyz, p) + aux.mot_r2.w
    );
}

static inline float sample_scalar_trilin(device const float *map, uint dx, uint dy, uint dz,
                                         float3 first_c, float3 vox, float3 pos) {
    const float ux = clamp((pos.x - first_c.x) / vox.x, 0.0f, float(dx - 1u));
    const float uy = clamp((pos.y - first_c.y) / vox.y, 0.0f, float(dy - 1u));
    const float uz = clamp((pos.z - first_c.z) / vox.z, 0.0f, float(dz - 1u));
    const uint x0 = min(uint(ux), dx > 1u ? dx - 2u : 0u);
    const uint y0 = min(uint(uy), dy > 1u ? dy - 2u : 0u);
    const uint z0 = min(uint(uz), dz > 1u ? dz - 2u : 0u);
    const uint x1 = min(x0 + 1u, dx - 1u);
    const uint y1 = min(y0 + 1u, dy - 1u);
    const uint z1 = min(z0 + 1u, dz - 1u);
    const float fx = ux - float(x0);
    const float fy = uy - float(y0);
    const float fz = uz - float(z0);
    float acc = 0.0f;
    for (uint cz = 0u; cz < 2u; ++cz) {
        const uint iz = cz == 0u ? z0 : z1;
        const float wz = cz == 0u ? (1.0f - fz) : fz;
        for (uint cy = 0u; cy < 2u; ++cy) {
            const uint iy = cy == 0u ? y0 : y1;
            const float wy = cy == 0u ? (1.0f - fy) : fy;
            for (uint cx = 0u; cx < 2u; ++cx) {
                const uint ix = cx == 0u ? x0 : x1;
                const float wx = cx == 0u ? (1.0f - fx) : fx;
                acc += (wx * wy * wz) * map[(iz * dy + iy) * dx + ix];
            }
        }
    }
    return acc;
}

static inline float2 sample_complex_trilin(device const float2 *map, uint offset,
                                           uint dx, uint dy, uint dz,
                                           float3 first_c, float3 vox, float3 pos) {
    const float ux = clamp((pos.x - first_c.x) / vox.x, 0.0f, float(dx - 1u));
    const float uy = clamp((pos.y - first_c.y) / vox.y, 0.0f, float(dy - 1u));
    const float uz = clamp((pos.z - first_c.z) / vox.z, 0.0f, float(dz - 1u));
    const uint x0 = min(uint(ux), dx > 1u ? dx - 2u : 0u);
    const uint y0 = min(uint(uy), dy > 1u ? dy - 2u : 0u);
    const uint z0 = min(uint(uz), dz > 1u ? dz - 2u : 0u);
    const uint x1 = min(x0 + 1u, dx - 1u);
    const uint y1 = min(y0 + 1u, dy - 1u);
    const uint z1 = min(z0 + 1u, dz - 1u);
    const float fx = ux - float(x0);
    const float fy = uy - float(y0);
    const float fz = uz - float(z0);
    float2 acc = float2(0.0f);
    for (uint cz = 0u; cz < 2u; ++cz) {
        const uint iz = cz == 0u ? z0 : z1;
        const float wz = cz == 0u ? (1.0f - fz) : fz;
        for (uint cy = 0u; cy < 2u; ++cy) {
            const uint iy = cy == 0u ? y0 : y1;
            const float wy = cy == 0u ? (1.0f - fy) : fy;
            for (uint cx = 0u; cx < 2u; ++cx) {
                const uint ix = cx == 0u ? x0 : x1;
                const float wx = cx == 0u ? (1.0f - fx) : fx;
                acc += (wx * wy * wz) * map[offset + (iz * dy + iy) * dx + ix];
            }
        }
    }
    return acc;
}

static inline float eval_concomitant_cycles(GpuEventAux aux, float3 pos, float b0_t,
                                            float alpha, float2 z0_m, float gamma_hz_per_t) {
    const float zx = pos.z + z0_m.x;
    const float zy = pos.z + z0_m.y;
    const float om = 1.0f - alpha;
    const float mx = aux.b_inc1.z; // xx
    const float my = aux.b_inc1.w; // yy
    const float mz = aux.mw1.x;    // zz
    const float mxz = aux.mw1.z;   // xz
    const float myz = aux.mw1.w;   // yz
    const float q = mx * zx * zx
                  - 2.0f * alpha * mxz * pos.x * zx
                  + alpha * alpha * mz * pos.x * pos.x
                  + my * zy * zy
                  - 2.0f * om * myz * pos.y * zy
                  + om * om * mz * pos.y * pos.y;
    return (gamma_hz_per_t / (2.0f * b0_t)) * q;
}

kernel void image_sim_ext(device const GpuSpinExt *spins [[buffer(0)]],
                          device const GpuEventExt *events [[buffer(1)]],
                          device const GpuEventAux *aux_buf [[buffer(2)]],
                          device const float2 *rf_b1 [[buffer(3)]],
                          device const float4 *rf_grad_eddy [[buffer(4)]],
                          device const float2 *coil_maps [[buffer(5)]],
                          device const float2 *tx_maps [[buffer(6)]],
                          device const float2 *ptx_shims [[buffer(7)]],
                          device const float *sl_table [[buffer(8)]],
                          device const float *b0_map [[buffer(9)]],
                          device const float *rot_dip6 [[buffer(10)]],
                          device float2 *group_out [[buffer(11)]],
                          constant ImageExtParams &p [[buffer(12)]],
                          uint group_id [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_threadgroup]],
                          uint simd_lane [[thread_index_in_simdgroup]],
                          uint simd_id [[simdgroup_index_in_threadgroup]],
                          uint simd_groups [[simdgroups_per_threadgroup]]) {
    const uint spin_idx = group_id * 128u + lane;
    const bool active = spin_idx < p.n_spins;
    GpuSpinExt sp;
    uint voxel_idx = 0u;
    uint spin_flags = 0u;
    if (active) {
        sp = spins[spin_idx];
        voxel_idx = as_type<uint>(sp.diff1_meta.z);
        spin_flags = as_type<uint>(sp.diff1_meta.w);
    } else {
        sp.pos_weight = float4(0.0f);
        sp.pos_raw_b0 = float4(0.0f);
        sp.b1_relax = float4(0.0f);
        sp.mt_params = float4(0.0f);
        sp.diff0 = float4(0.0f);
        sp.diff1_meta = float4(0.0f);
    }
    const bool two_pool = (spin_flags & 1u) != 0u;
    const bool super_lorentz = (spin_flags & 2u) != 0u;
    const bool has_diff = (spin_flags & 4u) != 0u;
    const bool has_motion = (p.flags & 1u) != 0u;
    const bool has_concomitant = (p.flags & 2u) != 0u;
    const bool has_b0_map = (p.flags & 8u) != 0u;
    const bool has_rot_dip = (p.flags & 16u) != 0u;
    const bool has_b1_map = (p.flags & 32u) != 0u;
    const float gamma_hz_per_t = p.gamma_rad_s_t / (2.0f * M_PI_F);

    const float f_b = sp.b1_relax.w;
    const float k_bw = sp.mt_params.x;
    const float k_wb = (f_b > 0.0f && f_b < 0.9999f) ? (k_bw * f_b / (1.0f - f_b)) : 0.0f;
    const float r1w = sp.b1_relax.y;
    const float r2w = sp.b1_relax.z;
    const float r1b = sp.mt_params.y;
    const float t2b = sp.mt_params.z;
    const float r2b = (t2b > 0.0f) ? (1.0f / t2b) : 0.0f;
    const float bound_off = sp.mt_params.w;

    float3 mw = float3(0.0f, 0.0f, 1.0f);
    float3 mb = float3(0.0f, 0.0f, 1.0f);
    threadgroup float2 sg_sum[4][32];

    for (uint rnd = 0u; rnd < p.rounds; ++rnd) {
        const bool is_last_round = (rnd + 1u == p.rounds);
        for (uint ei = 0u; ei < p.n_events; ++ei) {
            const GpuEventExt ev = events[ei];
            const uint kind = ev.u.x;
            if (kind == 0u) {
                if (active) {
                    const float dt = ev.a.w;
                    const uint aux_idx = ev.u.y;
                    float3 pos_cur = sp.pos_weight.xyz;
                    float3 pos_raw = sp.pos_raw_b0.xyz;
                    float turn = sp.pos_raw_b0.w * dt + ev.b.x + ev.b.y;
                    float diff_atten = 1.0f;
                    if (aux_idx != 0xFFFFFFFFu) {
                        const GpuEventAux aux = aux_buf[aux_idx];
                        if (has_motion) {
                            pos_raw = apply_affine(aux, sp.pos_raw_b0.xyz);
                            pos_cur = pos_raw;
                            if (has_b0_map) {
                                turn += sample_scalar_trilin(b0_map, p.dim_x, p.dim_y, p.dim_z,
                                                             p.first_center_m.xyz, p.voxel_size_m.xyz, pos_raw) * dt;
                            }
                            if (has_rot_dip) {
                                // b_obj = R^T * [0, 0, 1] = third row of R
                                const float3 bobj = float3(aux.mot_r2.x, aux.mot_r2.y, aux.mot_r2.z);
                                const uint db = spin_idx * 6u;
                                const float chi_hz = rot_dip6[db + 0u] * bobj.x * bobj.x
                                                   + rot_dip6[db + 1u] * bobj.y * bobj.y
                                                   + rot_dip6[db + 2u] * bobj.z * bobj.z
                                                   + rot_dip6[db + 3u] * bobj.x * bobj.y
                                                   + rot_dip6[db + 4u] * bobj.x * bobj.z
                                                   + rot_dip6[db + 5u] * bobj.y * bobj.z;
                                turn += chi_hz * dt;
                            }
                        }
                        // With motion the host integrates the gradient along the whole path, as a
                        // moment on the position at rest.
                        turn += dot(ev.a.xyz, has_motion ? sp.pos_raw_b0.xyz : pos_cur);
                        turn += dot(aux.drift_grad.xyz, pos_raw);
                        if (has_concomitant) {
                            turn += eval_concomitant_cycles(aux, pos_raw, p.b0_t, p.mw_alpha,
                                                            p.z0_m.xy, gamma_hz_per_t) * p.gamma_ratio;
                        }
                        if (has_diff) {
                            const float bd = b_dot_d(aux.b_inc0, aux.b_inc1, sp);
                            if (bd > 0.0f) diff_atten = exp(-bd);
                            // Before the recovery: what T1 brings back carries no encoding.
                            const float bz = b_dot_d(aux.b_mz0, aux.b_mz1, sp);
                            if (bz > 0.0f) mw.z *= exp(-bz);
                        }
                    } else {
                        turn += dot(ev.a.xyz, pos_cur);
                    }

                    const float turn_red = turn - rint(turn);
                    float s_c;
                    const float s_s = sincos(2.0f * M_PI_F * turn_red, s_c);
                    const float rx = (mw.x * s_c - mw.y * s_s) * diff_atten;
                    const float ry = (mw.x * s_s + mw.y * s_c) * diff_atten;
                    if (two_pool) {
                        if (dt > 0.0f) {
                            const float e2w = exp(-dt * r2w);
                            const float2 zb = mt_longitudinal_step(float2(mw.z, mb.z), dt,
                                                                   r1w, r1b, k_wb, k_bw, 0.0f);
                            mw = float3(rx * e2w, ry * e2w, zb.x);
                            if (super_lorentz) {
                                mb = float3(0.0f, 0.0f, zb.y);
                            } else {
                                const float bt = turn + bound_off * dt;
                                const float bt_red = bt - rint(bt);
                                float bc;
                                const float bs = sincos(2.0f * M_PI_F * bt_red, bc);
                                const float e2b = exp(-dt * r2b);
                                mb = float3((mb.x * bc - mb.y * bs) * e2b,
                                            (mb.x * bs + mb.y * bc) * e2b, zb.y);
                            }
                        } else {
                            mw = float3(rx, ry, mw.z);
                        }
                    } else {
                        if (dt > 0.0f) {
                            const float x1 = dt * r1w;
                            const float e1 = exp(-x1);
                            const float e2 = exp(-dt * r2w);
                            mw = float3(rx * e2, ry * e2, mw.z * e1 + one_minus_exp_neg(x1));
                        } else {
                            mw = float3(rx, ry, mw.z);
                        }
                    }
                }
            } else if (kind == 1u) {
                if (active) {
                    const uint rf_off = ev.u.y;
                    const uint rf_len = ev.u.z;
                    const uint grad_off1 = ev.u.w;
                    const float dt = ev.a.x;
                    const float carrier = ev.a.y;
                    const float max_sub_dt = ev.a.z;
                    const uint aux_idx = as_type<uint>(ev.a.w);
                    const float ahead_c = ev.b.x;
                    const float ahead_s = ev.b.y;
                    const uint shim_off1 = as_type<uint>(ev.b.w);

                    // Pre-rotation `ahead` for RF spoiling reuse
                    if (ahead_s != 0.0f || ahead_c != 1.0f) {
                        mw = float3(mw.x * ahead_c + mw.y * ahead_s,
                                   -mw.x * ahead_s + mw.y * ahead_c, mw.z);
                        if (two_pool && !super_lorentz) {
                            mb = float3(mb.x * ahead_c + mb.y * ahead_s,
                                       -mb.x * ahead_s + mb.y * ahead_c, mb.z);
                        }
                    }

                    // The place and the field at the centre of the pulse, and at its start and end
                    // for the samples in between.
                    float3 pos_raw = sp.pos_raw_b0.xyz;
                    float3 ends[2] = {pos_raw, pos_raw};
                    float extra_hz[2] = {0.0f, 0.0f};
                    if (aux_idx != 0xFFFFFFFFu) {
                        for (uint e = 0u; e < 2u; ++e) {
                            const GpuEventAux aux = aux_buf[aux_idx + 1u + e];
                            if (has_motion) {
                                ends[e] = apply_affine(aux, sp.pos_raw_b0.xyz);
                                if (has_b0_map) {
                                    extra_hz[e] += sample_scalar_trilin(b0_map, p.dim_x, p.dim_y, p.dim_z,
                                                                        p.first_center_m.xyz, p.voxel_size_m.xyz, ends[e]);
                                }
                                if (has_rot_dip) {
                                    const float3 bobj = aux.mot_r2.xyz;
                                    const uint db = spin_idx * 6u;
                                    extra_hz[e] += rot_dip6[db + 0u] * bobj.x * bobj.x
                                                 + rot_dip6[db + 1u] * bobj.y * bobj.y
                                                 + rot_dip6[db + 2u] * bobj.z * bobj.z
                                                 + rot_dip6[db + 3u] * bobj.x * bobj.y
                                                 + rot_dip6[db + 4u] * bobj.x * bobj.z
                                                 + rot_dip6[db + 5u] * bobj.y * bobj.z;
                                }
                            }
                            extra_hz[e] += dot(aux.drift_grad.xyz, ends[e]) + aux.drift_grad.w;
                        }
                        if (has_motion) pos_raw = apply_affine(aux_buf[aux_idx], sp.pos_raw_b0.xyz);
                    }

                    // Effective complex B1 multiplier (1-ch b1_rel, static pTx shim, or dynamic pTx)
                    const bool dyn_ptx = (shim_off1 == 0xFFFFFFFFu && p.n_tx > 0u);
                    float b1_local = sp.b1_relax.x;
                    if (has_motion && has_b1_map) {
                        const uint b1_at = has_b0_map ? p.dim_x * p.dim_y * p.dim_z : 0u;
                        b1_local = p.gamma_ratio * sample_scalar_trilin(b0_map + b1_at, p.dim_x, p.dim_y, p.dim_z,
                                                                        p.first_center_m.xyz, p.voxel_size_m.xyz, pos_raw);
                    }
                    float2 b1_mul = float2(b1_local, 0.0f);
                    if (!dyn_ptx && shim_off1 != 0u && p.n_tx > 0u) {
                        float2 sum_tx = float2(0.0f);
                        const uint soff = (shim_off1 - 1u) * p.n_tx;
                        for (uint ch = 0u; ch < p.n_tx; ++ch) {
                            const float2 w = ptx_shims[soff + ch];
                            float2 s_tx;
                            if (has_motion) {
                                s_tx = sample_complex_trilin(tx_maps, ch * p.n_voxels,
                                                             p.dim_x, p.dim_y, p.dim_z,
                                                             p.first_center_m.xyz, p.voxel_size_m.xyz, pos_raw);
                            } else {
                                s_tx = tx_maps[ch * p.n_voxels + voxel_idx];
                            }
                            sum_tx += float2(w.x * s_tx.x - w.y * s_tx.y,
                                             w.x * s_tx.y + w.y * s_tx.x);
                        }
                        b1_mul = sum_tx * b1_local;
                    }

                    const uint sub = max(1u, uint(ceil(dt / max_sub_dt)));
                    const float sub_dt = dt / float(sub);
                    const float half_dt = 0.5f * sub_dt;
                    const float x1_half = half_dt * r1w;
                    const float e1w_h = exp(-x1_half);
                    const float e2w_h = exp(-half_dt * r2w);
                    const float rec_w = one_minus_exp_neg(x1_half);
                    const float e2b_h = (two_pool && !super_lorentz) ? exp(-half_dt * r2b) : 0.0f;

                    for (uint j = 0u; j < rf_len; ++j) {
                        const float along = (float(j) + 0.5f) / float(rf_len);
                        const float3 pos_j = mix(ends[0], ends[1], along);
                        const float3 pos_g = has_motion ? pos_j : sp.pos_weight.xyz;
                        float f_pulseq = sp.pos_raw_b0.w + mix(extra_hz[0], extra_hz[1], along);
                        if (grad_off1 != 0u) {
                            const float4 ge = rf_grad_eddy[(grad_off1 - 1u) + j];
                            f_pulseq += dot(ge.xyz, pos_g) + ge.w;
                            if (has_concomitant) {
                                const float3 g_t = ge.xyz / (gamma_hz_per_t * p.gamma_ratio);
                                const float zx = pos_j.z + p.z0_m.x;
                                const float zy = pos_j.z + p.z0_m.y;
                                const float t1 = g_t.x * zx - p.mw_alpha * g_t.z * pos_j.x;
                                const float t2 = g_t.y * zy - (1.0f - p.mw_alpha) * g_t.z * pos_j.y;
                                f_pulseq += ((t1 * t1 + t2 * t2) / (2.0f * p.b0_t)) * gamma_hz_per_t * p.gamma_ratio;
                            }
                        }
                        float2 b1;
                        if (dyn_ptx) {
                            float2 sum_b1 = float2(0.0f);
                            for (uint ch = 0u; ch < p.n_tx; ++ch) {
                                const float2 raw_c = rf_b1[rf_off + ch * rf_len + j];
                                float2 s_tx;
                                if (has_motion) {
                                    s_tx = sample_complex_trilin(tx_maps, ch * p.n_voxels,
                                                                 p.dim_x, p.dim_y, p.dim_z,
                                                                 p.first_center_m.xyz, p.voxel_size_m.xyz, pos_raw);
                                } else {
                                    s_tx = tx_maps[ch * p.n_voxels + voxel_idx];
                                }
                                sum_b1 += float2(raw_c.x * s_tx.x - raw_c.y * s_tx.y,
                                                 raw_c.x * s_tx.y + raw_c.y * s_tx.x);
                            }
                            b1 = sum_b1 * b1_local;
                        } else {
                            const float2 raw_b1 = rf_b1[rf_off + j];
                            b1 = float2(raw_b1.x * b1_mul.x - raw_b1.y * b1_mul.y,
                                        raw_b1.x * b1_mul.y + raw_b1.y * b1_mul.x);
                        }
                        const float w_off = -f_pulseq + carrier;
                        if (two_pool) {
                            if (super_lorentz) {
                                const float b1_sq = dot(b1, b1);
                                const float g_sl = sl_lookup(sl_table, abs(-f_pulseq - bound_off + carrier), t2b);
                                const float w_sat = M_PI_F * p.gamma_rad_s_t * p.gamma_rad_s_t * b1_sq * g_sl;
                                for (uint k = 0u; k < sub; ++k) {
                                    const float2 zb1 = mt_longitudinal_step(float2(mw.z, mb.z), half_dt,
                                                                            r1w, r1b, k_wb, k_bw, w_sat);
                                    mw = float3(mw.x * e2w_h, mw.y * e2w_h, zb1.x);
                                    mw = rodrigues_rotate(mw, b1, w_off, sub_dt, p.gamma_rad_s_t);
                                    const float2 zb2 = mt_longitudinal_step(float2(mw.z, zb1.y), half_dt,
                                                                            r1w, r1b, k_wb, k_bw, w_sat);
                                    mw = float3(mw.x * e2w_h, mw.y * e2w_h, zb2.x);
                                    mb = float3(0.0f, 0.0f, zb2.y);
                                }
                            } else {
                                const float b_off = -(f_pulseq + bound_off) + carrier;
                                for (uint k = 0u; k < sub; ++k) {
                                    const float2 zb1 = mt_longitudinal_step(float2(mw.z, mb.z), half_dt,
                                                                            r1w, r1b, k_wb, k_bw, 0.0f);
                                    mw = float3(mw.x * e2w_h, mw.y * e2w_h, zb1.x);
                                    mb = float3(mb.x * e2b_h, mb.y * e2b_h, zb1.y);
                                    mw = rodrigues_rotate(mw, b1, w_off, sub_dt, p.gamma_rad_s_t);
                                    mb = rodrigues_rotate(mb, b1, b_off, sub_dt, p.gamma_rad_s_t);
                                    const float2 zb2 = mt_longitudinal_step(float2(mw.z, mb.z), half_dt,
                                                                            r1w, r1b, k_wb, k_bw, 0.0f);
                                    mw = float3(mw.x * e2w_h, mw.y * e2w_h, zb2.x);
                                    mb = float3(mb.x * e2b_h, mb.y * e2b_h, zb2.y);
                                }
                            }
                        } else {
                            for (uint k = 0u; k < sub; ++k) {
                                mw = float3(mw.x * e2w_h, mw.y * e2w_h, mw.z * e1w_h + rec_w);
                                mw = rodrigues_rotate(mw, b1, w_off, sub_dt, p.gamma_rad_s_t);
                                mw = float3(mw.x * e2w_h, mw.y * e2w_h, mw.z * e1w_h + rec_w);
                            }
                        }
                    }

                    if (carrier != 0.0f) {
                        const float cturn = carrier * (dt * float(rf_len));
                        const float cturn_red = cturn - rint(cturn);
                        float cc;
                        const float cs = sincos(2.0f * M_PI_F * cturn_red, cc);
                        mw = float3(mw.x * cc - mw.y * cs, mw.x * cs + mw.y * cc, mw.z);
                        if (two_pool && !super_lorentz) {
                            mb = float3(mb.x * cc - mb.y * cs, mb.x * cs + mb.y * cc, mb.z);
                        }
                    }
                    // Undo `ahead` phase shift
                    if (ahead_s != 0.0f || ahead_c != 1.0f) {
                        mw = float3(mw.x * ahead_c - mw.y * ahead_s,
                                    mw.x * ahead_s + mw.y * ahead_c, mw.z);
                        if (two_pool && !super_lorentz) {
                            mb = float3(mb.x * ahead_c - mb.y * ahead_s,
                                        mb.x * ahead_s + mb.y * ahead_c, mb.z);
                        }
                    }
                }
            } else if (kind == 2u && is_last_round && ev.u.z != 0u) {
                const uint s_idx = ev.u.y;
                const uint aux_idx = ev.u.w;
                const float cos_rx = ev.a.x;
                const float sin_rx = ev.a.y;
                float2 base_sig = float2(0.0f);
                float3 pos_rx = sp.pos_raw_b0.xyz;
                if (active) {
                    const float sr = mw.x * cos_rx + mw.y * sin_rx;
                    const float si = mw.x * sin_rx - mw.y * cos_rx;
                    base_sig = float2(sr, si) * sp.pos_weight.w;
                    if (has_motion && aux_idx != 0xFFFFFFFFu) {
                        pos_rx = apply_affine(aux_buf[aux_idx], sp.pos_raw_b0.xyz);
                    }
                }
                const uint base_out = (group_id * p.n_samples + s_idx) * p.n_coils;
                for (uint c0 = 0u; c0 < p.n_coils; c0 += 4u) {
                    const uint count = min(4u, p.n_coils - c0);
                    for (uint k = 0u; k < count; ++k) {
                        const uint c = c0 + k;
                        float2 val = base_sig;
                        if (active && p.n_voxels > 0u) {
                            float2 sc;
                            if (has_motion) {
                                sc = sample_complex_trilin(coil_maps, c * p.n_voxels,
                                                           p.dim_x, p.dim_y, p.dim_z,
                                                           p.first_center_m.xyz, p.voxel_size_m.xyz, pos_rx);
                            } else {
                                sc = coil_maps[c * p.n_voxels + voxel_idx];
                            }
                            val = float2(base_sig.x * sc.x - base_sig.y * sc.y,
                                         base_sig.x * sc.y + base_sig.y * sc.x);
                        }
                        const float2 sg = float2(simd_sum(val.x), simd_sum(val.y));
                        if (simd_lane == 0u) {
                            sg_sum[k][simd_id] = sg;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    if (lane < count) {
                        float2 total = float2(0.0f);
                        for (uint g = 0u; g < simd_groups; ++g) {
                            total += sg_sum[lane][g];
                        }
                        group_out[base_out + c0 + lane] = total;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }
}

// ============================================================================
// 6. Metal BVH Triangle-Mesh Monte-Carlo Diffusion Kernel
// ============================================================================

struct GpuBvhNode {
    float4 bmin_first; // xyz = min, w = as_float(first)
    float4 bmax_count; // xyz = max, w = as_float(count) (0 = interior)
};

struct GpuTri {
    float4 v0;
    float4 e1;
    float4 e2;
    float4 normal;
};

struct McMeshGpuParams {
    uint n_walkers;
    uint n_steps;
    uint seed_lo;
    uint seed_hi;
    float dt_s;
    float sigma;
    float p_cross;
    float step_keep;
    float surf_keep;
    float gamma_rad_s_t;
    uint n_nodes;
    uint n_tris;
};

static inline bool aabb_hit(float3 bmin, float3 bmax, float3 orig, float3 inv_d,
                            float t_min, float t_max) {
    const float3 t0 = (bmin - orig) * inv_d;
    const float3 t1 = (bmax - orig) * inv_d;
    const float3 tlo = min(t0, t1);
    const float3 thi = max(t0, t1);
    const float enter = max(t_min, max(tlo.x, max(tlo.y, tlo.z)));
    const float exit = min(t_max, min(thi.x, min(thi.y, thi.z)));
    return exit >= enter;
}

static inline bool bvh_intersect_segment(device const GpuBvhNode *nodes,
                                         device const GpuTri *tris,
                                         uint n_nodes,
                                         float3 orig, float3 dir,
                                         float t_min, float t_max,
                                         thread float &best_t,
                                         thread float3 &best_n) {
    if (n_nodes == 0u) return false;
    const float3 inv_d = float3(
        abs(dir.x) > 1e-30f ? (1.0f / dir.x) : 1e30f,
        abs(dir.y) > 1e-30f ? (1.0f / dir.y) : 1e30f,
        abs(dir.z) > 1e-30f ? (1.0f / dir.z) : 1e30f
    );
    best_t = t_max;
    bool hit = false;
    uint stack[64];
    int sp = 0;
    stack[sp++] = 0u;
    while (sp > 0) {
        const uint ni = stack[--sp];
        const GpuBvhNode nd = nodes[ni];
        if (!aabb_hit(nd.bmin_first.xyz, nd.bmax_count.xyz, orig, inv_d, t_min, best_t)) {
            continue;
        }
        const uint first = as_type<uint>(nd.bmin_first.w);
        const uint count = as_type<uint>(nd.bmax_count.w);
        if (count > 0u) {
            for (uint i = 0u; i < count; ++i) {
                const GpuTri tr = tris[first + i];
                const float3 pvec = cross(dir, tr.e2.xyz);
                const float det = dot(tr.e1.xyz, pvec);
                if (abs(det) < 1e-24f) continue;
                const float inv_det = 1.0f / det;
                const float3 tvec = orig - tr.v0.xyz;
                const float u = dot(tvec, pvec) * inv_det;
                if (u < -1e-6f || u > 1.0f + 1e-6f) continue;
                const float3 qvec = cross(tvec, tr.e1.xyz);
                const float v = dot(dir, qvec) * inv_det;
                if (v < -1e-6f || (u + v) > 1.0f + 1e-6f) continue;
                const float t = dot(tr.e2.xyz, qvec) * inv_det;
                if (t > t_min && t < best_t) {
                    best_t = t;
                    best_n = tr.normal.xyz;
                    hit = true;
                }
            }
        } else if (sp + 2 <= 64) {
            stack[sp++] = first;
            stack[sp++] = first + 1u;
        }
    }
    return hit;
}

static inline float3 step_mesh_gpu(device const GpuBvhNode *nodes,
                                   device const GpuTri *tris,
                                   uint n_nodes,
                                   float3 pos, float3 rem,
                                   float p_cross, float surf_keep,
                                   uint wid, uint step_idx, uint2 key,
                                   thread float &weight,
                                   thread uint &crossings,
                                   thread uint &reflections,
                                   thread uint &bounce_cap_hits) {
    const float eps = 1e-9f;
    for (uint b = 0u; b < 16u; ++b) {
        if (dot(rem, rem) < 1e-24f) break;
        float t_hit = 1.0f;
        float3 n_hit = float3(0.0f);
        if (!bvh_intersect_segment(nodes, tris, n_nodes, pos, rem, 1e-6f, 1.0f, t_hit, n_hit)) {
            return pos + rem;
        }
        weight *= surf_keep;
        const float3 hit_p = pos + rem * t_hit;
        const float dn = dot(rem, n_hit);
        const float3 n_out = (dn > 0.0f) ? n_hit : -n_hit;
        bool cross_wall = false;
        if (p_cross > 0.0f) {
            const float u = uniform4(uint4(wid, step_idx, 2u, b), key).x;
            cross_wall = (u < p_cross);
        }
        if (cross_wall) {
            crossings += 1u;
            pos = hit_p + n_out * eps;
            rem = rem * (1.0f - t_hit);
        } else {
            reflections += 1u;
            pos = hit_p - n_out * eps;
            const float3 rest = rem * (1.0f - t_hit);
            rem = rest - n_out * (2.0f * dot(rest, n_out));
        }
        if (b == 15u) bounce_cap_hits += 1u;
    }
    return pos;
}

kernel void mc_walk_mesh_gpu(device const float4 *grad_wave [[buffer(0)]],
                             device const GpuBvhNode *bvh_nodes [[buffer(1)]],
                             device const GpuTri *tris [[buffer(2)]],
                             device const float4 *init_pos [[buffer(3)]],
                             device float4 *out_stats [[buffer(4)]],
                             device uint4 *out_counts [[buffer(5)]],
                             constant McMeshGpuParams &p [[buffer(6)]],
                             uint wid [[thread_position_in_grid]]) {
    if (wid >= p.n_walkers) return;
    const uint2 key = uint2(p.seed_lo, p.seed_hi);
    float3 pos = init_pos[wid].xyz;
    const float3 r0 = pos;
    float phi = 0.0f;
    float phi_comp = 0.0f;
    float weight = 1.0f;
    uint crossings = 0u;
    uint reflections = 0u;
    uint bounce_cap_hits = 0u;
    const float g_dt = p.gamma_rad_s_t * p.dt_s;

    for (uint s = 0u; s < p.n_steps; ++s) {
        const float3 r_prev = pos;
        const float3 step = normal3(uniform4(uint4(wid, s, 0u, 0u), key)) * p.sigma;
        pos = step_mesh_gpu(bvh_nodes, tris, p.n_nodes, pos, step,
                            p.p_cross, p.surf_keep, wid, s, key,
                            weight, crossings, reflections, bounce_cap_hits);
        const float3 r_mid = 0.5f * (r_prev + pos);
        const float y = g_dt * dot(grad_wave[s].xyz, r_mid) - phi_comp;
        const float t_phi = phi + y;
        phi_comp = (t_phi - phi) - y;
        phi = t_phi;
        weight *= p.step_keep;
    }
    const float turns = phi * (0.5f / M_PI_F);
    const float phi_red = 2.0f * M_PI_F * (turns - rint(turns));
    float c;
    const float sn = sincos(phi_red, c);
    const float3 disp = pos - r0;
    out_stats[wid] = float4(weight * c, weight * sn, phi, dot(disp, disp));
    out_counts[wid] = uint4(crossings, reflections, bounce_cap_hits, 0u);
}

// ============================================================================
// 7. Full 3D Bloch-Torrey Pulseq Monte-Carlo Kernel (`--bloch --metal`)
// ============================================================================

struct GpuSeqStep {
    float4 g_eddy; // (gx, gy, gz [T/m], b0_eddy_rad_s)
    float4 rf;     // (bx_dt, by_dt [T*s], rf_start_s, rf_end_s)
};

struct GpuAdcPoint {
    uint4 meta;   // (step, readout, 0, 0)
    float4 p0;    // (early_s, phase_rad, kx_cyc_m, ky_cyc_m)
    float4 p1;    // (kz_cyc_m, 0, 0, 0)
};

struct McBlochGpuParams {
    uint n_walkers;
    uint n_steps;
    uint n_cycles;
    uint n_adcs;
    uint n_readouts;
    uint geom_kind; // 0: Free, 1: Plates, 2: Sphere, 3: Cylinder, 4: Mesh
    uint seed_lo;
    uint seed_hi;
    uint n_nodes;
    uint n_tris;
    uint n_groups;
    uint _pad0;
    float dt_s;
    float sigma;
    float geom_param;
    float p_cross;
    float e1;
    float e2;
    float surf_keep;
    float mt_sat;
    float gamma_rad_s_t;
    float surf_mt_frac; // share of the wall loss that exchanges Mz with the membrane
    float _pad2;
    float _pad3;
    float4 axis;
    float4 basis_u;
    float4 basis_v;
};

kernel void mc_bloch_seq_gpu(device const GpuSeqStep *steps [[buffer(0)]],
                             device const GpuAdcPoint *adcs [[buffer(1)]],
                             device const float4 *init_pos [[buffer(2)]],
                             device const float4 *voxel_pos [[buffer(3)]],
                             device const GpuBvhNode *bvh_nodes [[buffer(4)]],
                             device const GpuTri *tris [[buffer(5)]],
                             device float4 *group_out [[buffer(6)]],   // [group * n_readouts + r] -> (re, im, mz, mag2)
                             device uint4 *group_counts [[buffer(7)]], // [group] -> (crossings, reflections, bounce_cap, 0)
                             constant McBlochGpuParams &p [[buffer(8)]],
                             uint group_id [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_threadgroup]],
                             uint simd_lane [[thread_index_in_simdgroup]],
                             uint simd_id [[simdgroup_index_in_threadgroup]],
                             uint simd_groups [[simdgroups_per_threadgroup]]) {
    const uint wid = group_id * 128u + lane;
    const bool active = wid < p.n_walkers;
    const uint2 key = uint2(p.seed_lo, p.seed_hi);
    float3 pos = active ? init_pos[wid].xyz : float3(0.0f);
    const float3 vpos = active ? voxel_pos[wid].xyz : float3(0.0f);
    const float3 cyl_offset = (p.geom_kind == 3u)
        ? (p.basis_u.xyz * p.basis_u.w + p.basis_v.xyz * p.basis_v.w)
        : float3(0.0f);

    float3 m = float3(0.0f, 0.0f, 1.0f);
    uint crossings = 0u;
    uint reflections = 0u;
    uint bounce_cap_hits = 0u;
    const float rec = 1.0f - p.e1;
    const float mz_eq_surf = 1.0f - p.mt_sat;

    threadgroup float4 sg_buf[32];
    threadgroup uint4 sg_cnt[32];

    for (uint cyc = 0u; cyc < p.n_cycles; ++cyc) {
        const bool last_cyc = (cyc + 1u == p.n_cycles);
        uint adc_cursor = 0u;
        for (uint s = 0u; s < p.n_steps; ++s) {
            const GpuSeqStep st = steps[s];
            const uint global_step = cyc * p.n_steps + s;
            float3 r_prev = pos;
            if (active) {
                const float3 step_v = normal3(uniform4(uint4(wid, global_step, 0u, 0u), key)) * p.sigma;
                float surf_w = 1.0f;
                uint hits_this = 0u;
                if (p.geom_kind == 1u) {
                    const float L = p.geom_param;
                    float3 cand = pos + step_v;
                    float u = dot(cand, p.axis.xyz);
                    float3 perp = cand - p.axis.xyz * u;
                    uint b = 0u;
                    while ((u < 0.0f || u > L) && b < 16u) {
                        u = (u < 0.0f) ? -u : (2.0f * L - u);
                        hits_this += 1u;
                        b += 1u;
                    }
                    if (u < 0.0f || u > L) bounce_cap_hits += 1u;
                    reflections += hits_this;
                    pos = perp + p.axis.xyz * clamp(u, 0.0f, L);
                } else if (p.geom_kind == 2u) {
                    const float R = p.geom_param;
                    pos = reflect_in_ball(r_prev / R, step_v / R, hits_this) * R;
                    if (hits_this >= 16u) bounce_cap_hits += 1u;
                    reflections += hits_this;
                } else if (p.geom_kind == 3u) {
                    const float R = p.geom_param;
                    const float3 u = p.basis_u.xyz, v = p.basis_v.xyz;
                    const float3 cand = pos + step_v;
                    const float3 q = reflect_in_ball(float3(dot(r_prev, u), dot(r_prev, v), 0.0f) / R,
                                                     float3(dot(step_v, u), dot(step_v, v), 0.0f) / R,
                                                     hits_this) * R;
                    pos = p.axis.xyz * dot(cand, p.axis.xyz) + u * q.x + v * q.y;
                    if (hits_this >= 16u) bounce_cap_hits += 1u;
                    reflections += hits_this;
                } else if (p.geom_kind == 4u) {
                    const uint old_c = crossings;
                    const uint old_r = reflections;
                    pos = step_mesh_gpu(bvh_nodes, tris, p.n_nodes, pos, step_v,
                                        p.p_cross, p.surf_keep, wid, global_step, key,
                                        surf_w, crossings, reflections, bounce_cap_hits);
                    hits_this = (crossings - old_c) + (reflections - old_r);
                } else {
                    pos = pos + step_v;
                }

                // Wall relaxation & membrane MT
                if (hits_this > 0u && p.surf_keep < 1.0f) {
                    const float sk = pow(p.surf_keep, float(hits_this));
                    m.x *= sk;
                    m.y *= sk;
                    // Surface relaxivity leaves Mz alone, as on the CPU.
                    if (p.surf_mt_frac > 0.0f) {
                        m.z = mz_eq_surf + (m.z - mz_eq_surf) * pow(sk, p.surf_mt_frac);
                    }
                }

                const float3 r_mid = 0.5f * (r_prev + pos) + cyl_offset + vpos;
                const float omega_z = p.gamma_rad_s_t * dot(st.g_eddy.xyz, r_mid) + st.g_eddy.w;
                if (st.rf.w > st.rf.z) {
                    const float rf_dur = st.rf.w - st.rf.z;
                    const float pre = st.rf.z;
                    const float post = p.dt_s - st.rf.w;
                    if (pre > 0.0f) {
                        const float ang = omega_z * pre;
                        float c; const float sn = sincos(ang, c);
                        m = float3(m.x * c - m.y * sn, m.x * sn + m.y * c, m.z);
                    }
                    const float2 b1 = st.rf.xy / rf_dur;
                    const float f_hz = omega_z / (2.0f * M_PI_F);
                    m = rodrigues_rotate(m, b1, -f_hz, rf_dur, p.gamma_rad_s_t);
                    if (post > 0.0f) {
                        const float ang = omega_z * post;
                        float c; const float sn = sincos(ang, c);
                        m = float3(m.x * c - m.y * sn, m.x * sn + m.y * c, m.z);
                    }
                } else {
                    const float ang = omega_z * p.dt_s;
                    const float turns = ang * (0.5f / M_PI_F);
                    const float ang_red = 2.0f * M_PI_F * (turns - rint(turns));
                    float c; const float sn = sincos(ang_red, c);
                    m = float3(m.x * c - m.y * sn, m.x * sn + m.y * c, m.z);
                }
                m = float3(m.x * p.e2, m.y * p.e2, m.z * p.e1 + rec);
            }

            // Emit any readouts occurring in this step on the final cycle (lockstep across group).
            while (last_cyc && adc_cursor < p.n_adcs && adcs[adc_cursor].meta.x == s) {
                const GpuAdcPoint ap = adcs[adc_cursor++];
                float4 val = float4(0.0f);
                if (active) {
                    const float3 r_mid = 0.5f * (r_prev + pos) + cyl_offset + vpos;
                    const float omega_z = p.gamma_rad_s_t * dot(st.g_eddy.xyz, r_mid) + st.g_eddy.w;
                    const float back = -omega_z * ap.p0.x;
                    const float dem = ap.p0.y - 2.0f * M_PI_F * dot(float3(ap.p0.z, ap.p0.w, ap.p1.x), vpos);
                    const float ang = back + dem;
                    const float turns = ang * (0.5f / M_PI_F);
                    float c; const float sn = sincos(2.0f * M_PI_F * (turns - rint(turns)), c);
                    // Signal = (Mx + i My) * exp(i * ang), matching `bloch_seq.rs`
                    const float re = m.x * c - m.y * sn;
                    const float im = m.x * sn + m.y * c;
                    val = float4(re, im, m.z, re * re + im * im);
                }
                const float4 sg = float4(simd_sum(val.x), simd_sum(val.y),
                                         simd_sum(val.z), simd_sum(val.w));
                if (simd_lane == 0u) sg_buf[simd_id] = sg;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lane == 0u) {
                    float4 tot = float4(0.0f);
                    for (uint g = 0u; g < simd_groups; ++g) tot += sg_buf[g];
                    group_out[group_id * p.n_readouts + ap.meta.y] = tot;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    // Reduce walker collision counts once per threadgroup.
    const uint4 my_cnt = active ? uint4(crossings, reflections, bounce_cap_hits, 0u) : uint4(0u);
    const uint4 sg_c = uint4(simd_sum(my_cnt.x), simd_sum(my_cnt.y), simd_sum(my_cnt.z), 0u);
    if (simd_lane == 0u) sg_cnt[simd_id] = sg_c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) {
        uint4 tot_c = uint4(0u);
        for (uint g = 0u; g < simd_groups; ++g) tot_c += sg_cnt[g];
        group_counts[group_id] = tot_c;
    }
}

// ============================================================================
// 8. Two-Pool MT GRAPE Forward + Reverse-Mode VJP Kernel (`autodiff_mt2_vjp`)
// ============================================================================

struct AdMt2Params {
    uint n_points;
    uint n_steps;
    uint lineshape; // 0 = Lorentz, 1 = SuperLorentz
    uint _pad0;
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
};

static inline void rodrigues_vjp_helper(float3 m_in, float3 bar_rot, float2 b1, float off_hz,
                                        float dt, float gamma, float b1_scale,
                                        thread float3 &adj_out, thread float2 &grad_b1) {
    const float wx = -gamma * b1.x;
    const float wy = -gamma * b1.y;
    const float wz = -2.0f * M_PI_F * off_hz;
    const float w = sqrt(wx * wx + wy * wy + wz * wz);
    const float theta = w * dt;
    if (theta < 1e-6f) {
        const float3 wv = float3(wx, wy, wz);
        adj_out = bar_rot + dt * cross(bar_rot, wv);
        const float3 bw = dt * cross(m_in, bar_rot);
        grad_b1 = float2(bw.x, bw.y) * (-gamma * b1_scale);
    } else {
        const float inv_w = 1.0f / w;
        const float3 kv = float3(wx, wy, wz) * inv_w;
        float c;
        const float s = sincos(theta, c);
        const float omc = 1.0f - c;
        const float kdm = dot(kv, m_in);
        const float3 kxm = cross(kv, m_in);
        adj_out = bar_rot * c - cross(kv, bar_rot) * s + kv * (dot(kv, bar_rot) * omc);
        const float bar_theta = dot(bar_rot, -m_in * s + kxm * c + kv * (kdm * s));
        const float3 bar_k = s * cross(m_in, bar_rot)
                           + omc * (kdm * bar_rot + dot(bar_rot, kv) * m_in);
        const float3 bar_w = kv * (bar_theta * dt)
                           + (bar_k - kv * dot(bar_k, kv)) * inv_w;
        grad_b1 = float2(bar_w.x, bar_w.y) * (-gamma * b1_scale);
    }
}

// Compute exact 2x2 matrix exponential E = exp(A*dt) and steady-state shift for MT longitudinal step.
static inline void mt_expm_2x2(float dt, float r1w, float r1b, float k_wb, float k_bw, float w_sat,
                               thread float2 &row0, thread float2 &row1, thread float2 &rhs) {
    const float a00 = -(r1w + k_wb);
    const float a01 = k_wb;
    const float a10 = k_bw;
    const float a11 = -(r1b + k_bw + w_sat);
    const float tr = a00 + a11;
    const float det = a00 * a11 - a01 * a10;
    const float inv_det = (abs(det) > 1.0e-20f) ? (1.0f / det) : 0.0f;
    const float z_ss0 = (-a11 * r1w + a01 * r1b) * inv_det;
    const float z_ss1 = ( a10 * r1w - a00 * r1b) * inv_det;
    const float half_tr = 0.5f * tr;
    const float disc = max(half_tr * half_tr - det, 0.0f);
    const float s = sqrt(disc);
    const float l1 = half_tr + s;
    const float l2 = half_tr - s;
    const float e1 = exp(l1 * dt);
    const float e2 = exp(l2 * dt);
    float c0, c1;
    if (2.0f * s * dt < 1.0e-4f) {
        const float em = exp(half_tr * dt);
        c0 = em * (1.0f - half_tr * dt);
        c1 = em * dt;
    } else {
        const float inv_2s = 1.0f / (2.0f * s);
        c0 = (l1 * e2 - l2 * e1) * inv_2s;
        c1 = (e1 - e2) * inv_2s;
    }
    row0 = float2(c0 + c1 * a00, c1 * a01);
    row1 = float2(c1 * a10, c0 + c1 * a11);
    rhs = float2(z_ss0 - (row0.x * z_ss0 + row0.y * z_ss1),
                 z_ss1 - (row1.x * z_ss0 + row1.y * z_ss1));
}

kernel void autodiff_mt2_vjp(device const float2 *rf_b1 [[buffer(0)]],
                             device const AdPoint *points [[buffer(1)]],
                             device const float *sl_table [[buffer(2)]],
                             device float *loss_out [[buffer(3)]],
                             device float2 *grad_out [[buffer(4)]],
                             device float4 *hist_w [[buffer(5)]], // [n_points * (n_steps + 1)]
                             device float4 *hist_b [[buffer(6)]], // [n_points * (n_steps + 1)]
                             constant AdMt2Params &p [[buffer(7)]],
                             uint pid [[thread_position_in_grid]]) {
    if (pid >= p.n_points) return;
    const AdPoint pt = points[pid];
    const float b1_scale = pt.b1_b0_w_pad.x;
    const float b0_hz = pt.b1_b0_w_pad.y;
    const float weight = pt.b1_b0_w_pad.z;
    const float3 target = pt.target_m.xyz;
    const float k_wb = (p.f_bound > 0.0f && p.f_bound < 0.9999f)
                     ? (p.k_bw * p.f_bound / (1.0f - p.f_bound)) : 0.0f;
    const float e2w = exp(-p.dt_s * p.r2w);
    const float e2b = exp(-p.dt_s * p.r2b);
    const float t2b = (p.r2b > 0.0f) ? (1.0f / p.r2b) : 1.0e-5f;
    const uint h_base = pid * (p.n_steps + 1u);
    const bool is_sl = (p.lineshape == 1u);
    const float g_sl = is_sl ? sl_lookup(sl_table, abs(b0_hz - p.bound_offset_hz), t2b) : 0.0f;

    // Precompute constant zero-saturation 2x2 longitudinal propagator E0 once outside loops.
    float2 r0_0, r1_0, rhs_0;
    mt_expm_2x2(p.dt_s, p.r1w, p.r1b, k_wb, p.k_bw, 0.0f, r0_0, r1_0, rhs_0);

    float3 mw = float3(0.0f, 0.0f, 1.0f);
    float3 mb = float3(0.0f, 0.0f, 1.0f);
    hist_w[h_base] = float4(mw, 0.0f);
    hist_b[h_base] = float4(mb, 0.0f);

    // 1. Forward pass: rotation / SL saturation followed by coupled relaxation & exchange
    for (uint k = 0u; k < p.n_steps; ++k) {
        const float2 b1 = rf_b1[k] * b1_scale;
        const float3 mw_rot = rodrigues_rotate(mw, b1, b0_hz, p.dt_s, p.gamma_rad_s_t);
        float3 mb_rot = mb;
        if (is_sl) {
            const float w_sat = M_PI_F * p.gamma_rad_s_t * p.gamma_rad_s_t * dot(b1, b1) * g_sl;
            mb_rot = float3(0.0f, 0.0f, mb.z * exp(-w_sat * p.dt_s));
        } else {
            mb_rot = rodrigues_rotate(mb, b1, b0_hz - p.bound_offset_hz, p.dt_s, p.gamma_rad_s_t);
        }
        mw = float3(mw_rot.x * e2w, mw_rot.y * e2w, r0_0.x * mw_rot.z + r0_0.y * mb_rot.z + rhs_0.x);
        if (is_sl) {
            mb = float3(0.0f, 0.0f, r1_0.x * mw_rot.z + r1_0.y * mb_rot.z + rhs_0.y);
        } else {
            mb = float3(mb_rot.x * e2b, mb_rot.y * e2b, r1_0.x * mw_rot.z + r1_0.y * mb_rot.z + rhs_0.y);
        }
        hist_w[h_base + k + 1u] = float4(mw, 0.0f);
        hist_b[h_base + k + 1u] = float4(mb, 0.0f);
    }

    const float3 diff = mw - target;
    loss_out[pid] = weight * dot(diff, diff);
    float3 adj_w = 2.0f * weight * diff;
    float3 adj_b = float3(0.0f);

    // 2. Exact reverse-mode adjoint pass
    const uint g_base = pid * p.n_steps;
    for (int k = int(p.n_steps) - 1; k >= 0; --k) {
        const float3 mw_in = hist_w[h_base + uint(k)].xyz;
        const float3 mb_in = hist_b[h_base + uint(k)].xyz;
        const float2 b1 = rf_b1[uint(k)] * b1_scale;

        const float3 bar_mw_rot = float3(adj_w.x * e2w, adj_w.y * e2w, r0_0.x * adj_w.z + r1_0.x * adj_b.z);
        const float3 bar_mb_rot = is_sl
            ? float3(0.0f, 0.0f, r0_0.y * adj_w.z + r1_0.y * adj_b.z)
            : float3(adj_b.x * e2b, adj_b.y * e2b, r0_0.y * adj_w.z + r1_0.y * adj_b.z);

        float3 next_adj_w;
        float2 g_w;
        rodrigues_vjp_helper(mw_in, bar_mw_rot, b1, b0_hz, p.dt_s, p.gamma_rad_s_t, b1_scale,
                             next_adj_w, g_w);

        float3 next_adj_b;
        float2 g_b = float2(0.0f);
        if (is_sl) {
            const float w_sat = M_PI_F * p.gamma_rad_s_t * p.gamma_rad_s_t * dot(b1, b1) * g_sl;
            const float sat_decay = exp(-w_sat * p.dt_s);
            const float bz_sat = mb_in.z * sat_decay;
            const float bar_wsat = -p.dt_s * bz_sat * bar_mb_rot.z;
            const float scale_b1 = 2.0f * M_PI_F * p.gamma_rad_s_t * p.gamma_rad_s_t * g_sl * b1_scale;
            g_b = (bar_wsat * scale_b1) * b1;
            next_adj_b = float3(0.0f, 0.0f, bar_mb_rot.z * sat_decay);
        } else {
            rodrigues_vjp_helper(mb_in, bar_mb_rot, b1, b0_hz - p.bound_offset_hz, p.dt_s,
                                 p.gamma_rad_s_t, b1_scale, next_adj_b, g_b);
        }

        adj_w = next_adj_w;
        adj_b = next_adj_b;
        grad_out[g_base + uint(k)] = g_w + g_b;
    }
}

// ============================================================================
// 9. Differentiable 3D Spoiled-GRE Imaging Forward + VJP Kernel
// ============================================================================

struct AdImg3DParams {
    uint n_voxels;
    uint n_tr;
    uint samples_per_tr;
    uint n_coils;
    uint n_phantom_voxels; // 0 if uniform coil
    uint n_groups;
    uint _pad0;
    uint _pad1;
};

struct GpuAdVoxel {
    float4 pos_m0;         // (x, y, z, m0)
    float4 b0_b1_e1_it2s;  // (b0_hz, b1_rel, e1_tr, inv_t2star)
    uint4 meta;            // (voxel_idx, 0, 0, 0)
};

// One thread per active voxel; 128-thread threadgroup reductions produce:
// - `group_kspace[group * n_samples * n_coils + s * n_coils + c]`
// - `group_grad_tr[group * n_tr + tr]` -> (grad_alpha, grad_phi)
// - `group_grad_k[group * n_samples + s]` -> (grad_kx, grad_ky, grad_kz, 0)
kernel void autodiff_img3d_vjp(device const GpuAdVoxel *voxels [[buffer(0)]],
                               device const float2 *coil_maps [[buffer(1)]],
                               device const float2 *alpha_phi [[buffer(2)]],     // [n_tr]
                               device const float4 *k_and_t [[buffer(3)]],       // [n_samples] -> (kx, ky, kz, t_m)
                               device const float2 *bar_kspace [[buffer(4)]],    // [n_samples * n_coils]
                               device float2 *group_kspace [[buffer(5)]],        // [n_groups * n_samples * n_coils]
                               device float2 *group_grad_tr [[buffer(6)]],       // [n_groups * n_tr]
                               device float4 *group_grad_k [[buffer(7)]],        // [n_groups * n_samples]
                               constant AdImg3DParams &p [[buffer(8)]],
                               uint group_id [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_threadgroup]],
                               uint simd_lane [[thread_index_in_simdgroup]],
                               uint simd_id [[simdgroup_index_in_threadgroup]],
                               uint simd_groups [[simdgroups_per_threadgroup]]) {
    const uint vid = group_id * 128u + lane;
    const bool active = vid < p.n_voxels;
    GpuAdVoxel v;
    if (active) {
        v = voxels[vid];
    } else {
        v.pos_m0 = float4(0.0f);
        v.b0_b1_e1_it2s = float4(0.0f);
        v.meta = uint4(0u);
    }

    const uint n_samples = p.n_tr * p.samples_per_tr;
    threadgroup float4 sg_f4[32];

    // Forward pass over TRs to get steady-state / transient Mz trajectory (up to 4096 TRs in registers?
    // No: compute Mz on the fly in forward, and store only scalar Mz[tr] per voxel or recompute).
    // Because n_tr is typically <= 512, we run a 2-pass exact forward + reverse per TR with small local array.
    float mz_before[512];
    float mz = 1.0f;
    const uint n_tr_clamped = min(p.n_tr, 512u);

    for (uint tr = 0u; tr < n_tr_clamped; ++tr) {
        mz_before[tr] = mz;
        const float eff_a = alpha_phi[tr].x * v.b0_b1_e1_it2s.y;
        const float phi_tr = alpha_phi[tr].y;
        float ca;
        const float sa = sincos(eff_a, ca);
        float cphi;
        const float sphi = sincos(phi_tr, cphi);
        const float m_xy = v.pos_m0.w * mz * sa;
        const float2 m_tr = float2(m_xy * cphi, m_xy * sphi);

        for (uint m = 0u; m < p.samples_per_tr; ++m) {
            const uint s_idx = tr * p.samples_per_tr + m;
            const float4 kt = k_and_t[s_idx];
            float2 base_sig = float2(0.0f);
            float4 gk_val = float4(0.0f);
            if (active) {
                const float dec = exp(-kt.w * v.b0_b1_e1_it2s.w);
                const float ph = -2.0f * M_PI_F * (dot(kt.xyz, v.pos_m0.xyz) + v.b0_b1_e1_it2s.x * kt.w);
                const float turns = ph * (0.5f / M_PI_F);
                float cp;
                const float sp = sincos(2.0f * M_PI_F * (turns - rint(turns)), cp);
                const float2 eph = float2(cp, sp) * dec;
                base_sig = float2(m_tr.x * eph.x - m_tr.y * eph.y,
                                  m_tr.x * eph.y + m_tr.y * eph.x);
            }
            // Accumulate forward kspace & per-sample grad_k across coils
            float bar_phase = 0.0f;
            for (uint c = 0u; c < p.n_coils; ++c) {
                float2 val = float2(0.0f);
                if (active) {
                    const float2 sc = (p.n_phantom_voxels > 0u)
                        ? coil_maps[c * p.n_phantom_voxels + v.meta.x]
                        : float2(1.0f, 0.0f);
                    val = float2(base_sig.x * sc.x - base_sig.y * sc.y,
                                 base_sig.x * sc.y + base_sig.y * sc.x);
                    const float2 bk = bar_kspace[s_idx * p.n_coils + c];
                    // d(Re(conj(bk) * val)) / d(ph) = bk.x * (-val.y) + bk.y * val.x
                    bar_phase += bk.y * val.x - bk.x * val.y;
                }
                const float2 sg = float2(simd_sum(val.x), simd_sum(val.y));
                if (simd_lane == 0u) sg_f4[simd_id] = float4(sg, 0.0f, 0.0f);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lane == 0u) {
                    float2 tot = float2(0.0f);
                    for (uint g = 0u; g < simd_groups; ++g) tot += sg_f4[g].xy;
                    group_kspace[(group_id * n_samples + s_idx) * p.n_coils + c] = tot;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (active) {
                const float factor = -2.0f * M_PI_F * bar_phase;
                gk_val = float4(factor * v.pos_m0.xyz, 0.0f);
            }
            const float4 sg_k = float4(simd_sum(gk_val.x), simd_sum(gk_val.y),
                                       simd_sum(gk_val.z), 0.0f);
            if (simd_lane == 0u) sg_f4[simd_id] = sg_k;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (lane == 0u) {
                float4 tot_k = float4(0.0f);
                for (uint g = 0u; g < simd_groups; ++g) tot_k += sg_f4[g];
                group_grad_k[group_id * n_samples + s_idx] = tot_k;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        mz = mz * ca * v.b0_b1_e1_it2s.z + (1.0f - v.b0_b1_e1_it2s.z);
    }

    // Reverse pass over TRs for exact grad_alpha and grad_phi
    float bar_mz = 0.0f;
    for (int tr = int(n_tr_clamped) - 1; tr >= 0; --tr) {
        const float mz_in = mz_before[tr];
        const float eff_a = alpha_phi[tr].x * v.b0_b1_e1_it2s.y;
        const float phi_tr = alpha_phi[tr].y;
        float ca;
        const float sa = sincos(eff_a, ca);
        float cphi;
        const float sphi = sincos(phi_tr, cphi);

        float2 bar_m_tr = float2(0.0f);
        if (active) {
            for (uint m = 0u; m < p.samples_per_tr; ++m) {
                const uint s_idx = uint(tr) * p.samples_per_tr + m;
                const float4 kt = k_and_t[s_idx];
                const float dec = exp(-kt.w * v.b0_b1_e1_it2s.w);
                const float ph = -2.0f * M_PI_F * (dot(kt.xyz, v.pos_m0.xyz) + v.b0_b1_e1_it2s.x * kt.w);
                const float turns = ph * (0.5f / M_PI_F);
                float cp;
                const float sp = sincos(2.0f * M_PI_F * (turns - rint(turns)), cp);
                const float2 eph = float2(cp, sp) * dec;
                for (uint c = 0u; c < p.n_coils; ++c) {
                    const float2 sc = (p.n_phantom_voxels > 0u)
                        ? coil_maps[c * p.n_phantom_voxels + v.meta.x]
                        : float2(1.0f, 0.0f);
                    // coeff = eph * sc
                    const float2 cf = float2(eph.x * sc.x - eph.y * sc.y,
                                             eph.x * sc.y + eph.y * sc.x);
                    const float2 bk = bar_kspace[s_idx * p.n_coils + c];
                    // Re(conj(bk) * m_tr * cf) => bar_m_tr += bk * conj(cf)
                    bar_m_tr += float2(bk.x * cf.x + bk.y * cf.y,
                                       bk.y * cf.x - bk.x * cf.y);
                }
            }
        }

        float2 g_tr = float2(0.0f);
        if (active) {
            const float m_xy = v.pos_m0.w * mz_in * sa;
            const float bar_mxy = bar_m_tr.x * cphi + bar_m_tr.y * sphi;
            const float g_phi = m_xy * (-bar_m_tr.x * sphi + bar_m_tr.y * cphi);
            const float g_a = (bar_mxy * v.pos_m0.w * mz_in * ca
                              - bar_mz * mz_in * sa * v.b0_b1_e1_it2s.z) * v.b0_b1_e1_it2s.y;
            g_tr = float2(g_a, g_phi);
            bar_mz = bar_mxy * v.pos_m0.w * sa + bar_mz * ca * v.b0_b1_e1_it2s.z;
        }
        const float2 sg_tr = float2(simd_sum(g_tr.x), simd_sum(g_tr.y));
        if (simd_lane == 0u) sg_f4[simd_id] = float4(sg_tr, 0.0f, 0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            float2 tot_tr = float2(0.0f);
            for (uint g = 0u; g < simd_groups; ++g) tot_tr += sg_f4[g].xy;
            group_grad_tr[group_id * p.n_tr + uint(tr)] = tot_tr;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ============================================================================
// 9. 3D Heterogeneous Maxwell Yee-FDTD Kernels (single-command-buffer stepping)
// ============================================================================

struct Fdtd3DGpuParams {
    uint nx;
    uint ny;
    uint nz;
    uint n_sources;
    float inv_dx;
    float dt_s;
    float omega;
    float _pad;
};

struct Fdtd3DSource {
    uint idx;
    uint axis;
    float amp;
    float phase;
};

struct Fdtd3DStepBytes {
    float t_e;
    float ramp;
    float ce;
    float se;
    float ch;
    float sh;
    uint accumulate_dft;
    uint _pad;
};

// Memory of the absorbing layer (CPML). Rows (b, c) per axis: `layer[offset + i]` holds those for H
// in xy and those for E in zw; c is zero outside the layer. The six memories of one voxel belong to
// the derivatives of components (z, y) along x, (z, x) along y and (y, x) along z.
static inline float3 layer_curl(device float4 *psi, uint g, float2 lx, float2 ly, float2 lz,
                                float4 dxy, float2 dz) {
    if (lx.y == 0.0f && ly.y == 0.0f && lz.y == 0.0f) return float3(0.0f);
    const float4 a = float4(lx.xx, ly.xx) * psi[2u * g] + float4(lx.yy, ly.yy) * dxy;
    const float2 b = lz.x * psi[2u * g + 1u].xy + lz.y * dz;
    psi[2u * g] = a;
    psi[2u * g + 1u] = float4(b, 0.0f, 0.0f);
    return float3(a.z - b.x, b.y - a.x, a.y - a.w);
}

kernel void fdtd_3d_h_step(device const float4 *e_field [[buffer(0)]],
                           device float4 *h_field [[buffer(1)]],
                           device const float4 *coeffs [[buffer(2)]], // (ca, cb, da, db)
                           device float4 *h_acc_re [[buffer(3)]],
                           device float4 *h_acc_im [[buffer(4)]],
                           constant Fdtd3DGpuParams &p [[buffer(5)]],
                           constant Fdtd3DStepBytes &st [[buffer(6)]],
                           device const float4 *layer [[buffer(7)]],
                           device float4 *psi [[buffer(8)]],
                           uint3 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.nx || gid.y >= p.ny || gid.z >= p.nz) return;
    const uint stride_y = p.nx;
    const uint stride_z = p.nx * p.ny;
    const uint g = gid.z * stride_z + gid.y * stride_y + gid.x;
    const uint x_next = (gid.x + 1u < p.nx) ? (g + 1u) : g;
    const uint y_next = (gid.y + 1u < p.ny) ? (g + stride_y) : g;
    const uint z_next = (gid.z + 1u < p.nz) ? (g + stride_z) : g;

    const float4 ec = e_field[g];
    const float4 exn = e_field[x_next];
    const float4 eyn = e_field[y_next];
    const float4 ezn = e_field[z_next];
    const float4 cf = coeffs[g]; // z = da, w = db
    const float inv_dx = p.inv_dx;

    const float curl_x = (eyn.z - ec.z - (ezn.y - ec.y)) * inv_dx;
    const float curl_y = (ezn.x - ec.x - (exn.z - ec.z)) * inv_dx;
    const float curl_z = (exn.y - ec.y - (eyn.x - ec.x)) * inv_dx;
    const float3 extra = layer_curl(psi, g, layer[gid.x].xy, layer[p.nx + gid.y].xy,
                                    layer[p.nx + p.ny + gid.z].xy,
                                    float4(exn.zy - ec.zy, eyn.zx - ec.zx) * inv_dx,
                                    (ezn.yx - ec.yx) * inv_dx);
    float4 h = h_field[g];
    h.x = cf.z * h.x - cf.w * (curl_x + extra.x);
    h.y = cf.z * h.y - cf.w * (curl_y + extra.y);
    h.z = cf.z * h.z - cf.w * (curl_z + extra.z);
    h_field[g] = h;
    if (st.accumulate_dft != 0u) {
        h_acc_re[g] += h * st.ch;
        h_acc_im[g] -= h * st.sh;
    }
}

kernel void fdtd_3d_e_step(device float4 *e_field [[buffer(0)]],
                           device const float4 *h_field [[buffer(1)]],
                           device const float4 *coeffs [[buffer(2)]], // (ca, cb, da, db)
                           constant Fdtd3DGpuParams &p [[buffer(3)]],
                           device const float4 *layer [[buffer(4)]],
                           device float4 *psi [[buffer(5)]],
                           uint3 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.nx || gid.y >= p.ny || gid.z >= p.nz) return;
    const uint stride_y = p.nx;
    const uint stride_z = p.nx * p.ny;
    const uint g = gid.z * stride_z + gid.y * stride_y + gid.x;
    if (gid.x == 0u || gid.x + 1u == p.nx || gid.y == 0u || gid.y + 1u == p.ny ||
        gid.z == 0u || gid.z + 1u == p.nz) {
        e_field[g] = float4(0.0f);
        return;
    }
    const float4 hc = h_field[g];
    const float4 hxp = h_field[g - 1u];
    const float4 hyp = h_field[g - stride_y];
    const float4 hzp = h_field[g - stride_z];
    const float4 cf = coeffs[g]; // x = ca, y = cb
    const float inv_dx = p.inv_dx;

    const float curl_x = (hc.z - hyp.z - (hc.y - hzp.y)) * inv_dx;
    const float curl_y = (hc.x - hzp.x - (hc.z - hxp.z)) * inv_dx;
    const float curl_z = (hc.y - hxp.y - (hc.x - hyp.x)) * inv_dx;
    const float3 extra = layer_curl(psi, g, layer[gid.x].zw, layer[p.nx + gid.y].zw,
                                    layer[p.nx + p.ny + gid.z].zw,
                                    float4(hc.zy - hxp.zy, hc.zx - hyp.zx) * inv_dx,
                                    (hc.yx - hzp.yx) * inv_dx);
    float4 e = e_field[g];
    e.x = cf.x * e.x + cf.y * (curl_x + extra.x);
    e.y = cf.x * e.y + cf.y * (curl_y + extra.y);
    e.z = cf.x * e.z + cf.y * (curl_z + extra.z);
    e_field[g] = e;
}

kernel void fdtd_3d_src_step(device float4 *e_field [[buffer(0)]],
                             device const float4 *coeffs [[buffer(1)]],
                             device const Fdtd3DSource *sources [[buffer(2)]],
                             constant Fdtd3DGpuParams &p [[buffer(3)]],
                             constant Fdtd3DStepBytes &st [[buffer(4)]],
                             uint sid [[thread_position_in_grid]]) {
    if (sid >= p.n_sources) return;
    const Fdtd3DSource src = sources[sid];
    const float j_val = st.ramp * src.amp * cos(p.omega * st.t_e + src.phase);
    const float delta = -coeffs[src.idx].y * j_val;
    float4 e = e_field[src.idx];
    if (src.axis == 0u) e.x += delta;
    else if (src.axis == 1u) e.y += delta;
    else e.z += delta;
    e_field[src.idx] = e;
}

kernel void fdtd_3d_dft_step(device const float4 *e_field [[buffer(0)]],
                             device float4 *e_acc_re [[buffer(1)]],
                             device float4 *e_acc_im [[buffer(2)]],
                             constant Fdtd3DGpuParams &p [[buffer(3)]],
                             constant Fdtd3DStepBytes &st [[buffer(4)]],
                             uint idx [[thread_position_in_grid]]) {
    const uint n = p.nx * p.ny * p.nz;
    if (idx >= n) return;
    const float4 e = e_field[idx];
    e_acc_re[idx] += e * st.ce;
    e_acc_im[idx] -= e * st.se;
}

// ============================================================================
// 10. Batched 3D Phase Distribution Graph (PDG) Kernel (1 thread per voxel cell)
// ============================================================================

struct PdgGpuParams {
    uint n_cells;
    uint n_steps;
    uint n_pulses;
    uint n_readouts;
    uint max_cycles;
    uint fixed_cycles; // 0 = run until steady_tol, >0 = exact cycle count
    float prune_tol;
    float steady_tol;
    float gamma_rad_s_t;
    float diffusion_m2_s;
    float r2_prime_gauss;
    float _pad;
    float4 voxel_m; // (vx, vy, vz, 0)
};

// Packed sequence step for GPU PDG:
//   kind == 0: Pulse -> u0 = pulse_idx
//   kind == 1: Free  -> a = (mx, my, mz, dt), b = (b0_c, before_tau + after_tau, before_kx, before_ky), c = (before_kz, after_kx, after_ky, after_kz)
//   kind == 2: Read  -> u0 = read_idx, a = (k_demod_x, k_demod_y, k_demod_z, 0), b = (rx_re, rx_im, 0, 0)
struct GpuPdgStep {
    uint kind;
    uint u0;
    uint u1;
    uint u2;
    float4 a;
    float4 b;
    float4 c;
};

// Pulse template header referencing `rf_b1[offset .. offset + len]`.
struct GpuPdgPulse {
    uint offset;
    uint len;
    float dt_s;
    float carrier_hz;
};

// Per-cell physical parameters: (inv_t1, inv_t2, r2_prime, b1_rel), (b0_hz, 0, 0, 0)
struct GpuPdgCell {
    float4 relax_b1;
    float4 b0_pad;
};

static inline float sinc_cycles_f(float x) {
    if (fabs(x) < 1e-4f) {
        const float px = M_PI_F * x;
        return 1.0f - (px * px) * (1.0f / 6.0f);
    }
    const float px = M_PI_F * x;
    return sin(px) / px;
}

static inline float2 cmul_f(float2 a, float2 b) {
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

// Compact 40-byte PDG state (dropped redundant 16-byte int4 key -> 38% smaller thread-local footprint)
struct PdgState {
    float4 kt; // (kx, ky, kz, tau)
    float2 fp;
    float2 fm;
    float2 zw;
};

static inline bool pdg_is_zero_kt(float4 kt, float4 inv_tol) {
    return all(fabs(kt * inv_tol) < 0.5f);
}

static inline float4 pdg_canon_kt(float3 k, float tau, float4 inv_tol, thread bool &flipped) {
    const int4 q = int4(int(rint(k.x * inv_tol.x)),
                        int(rint(k.y * inv_tol.y)),
                        int(rint(k.z * inv_tol.z)),
                        int(rint(tau * inv_tol.w)));
    flipped = false;
    if (q.x < 0 || (q.x == 0 && (q.y < 0 || (q.y == 0 && (q.z < 0 || (q.z == 0 && q.w < 0)))))) {
        flipped = true;
        return float4(-k, -tau);
    }
    return float4(k, tau);
}

static inline void pdg_add_fp(thread PdgState *arr, thread uint &count, uint cap,
                              float4 kt, float4 inv_tol, bool flipped, float2 val,
                              uint hint_idx, thread bool &overflowed) {
    if (dot(val, val) < 1e-26f) return;
    const bool is_z = pdg_is_zero_kt(kt, inv_tol);
    // O(1) fast-path hint check (most shifted states land in adjacent slot)
    if (hint_idx < count && all(fabs((arr[hint_idx].kt - kt) * inv_tol) < 0.5f)) {
        if (is_z || !flipped) arr[hint_idx].fp += val;
        else arr[hint_idx].fm += val;
        return;
    }
    for (uint i = 0u; i < count; ++i) {
        if (all(fabs((arr[i].kt - kt) * inv_tol) < 0.5f)) {
            if (is_z || !flipped) arr[i].fp += val;
            else arr[i].fm += val;
            return;
        }
    }
    if (count < cap) {
        PdgState s;
        s.kt = kt;
        s.fp = (is_z || !flipped) ? val : float2(0.0f);
        s.fm = (is_z || !flipped) ? float2(0.0f) : val;
        s.zw = float2(0.0f);
        arr[count++] = s;
    } else {
        overflowed = true;
    }
}

kernel void pdg_batch_gpu(device const GpuPdgCell *cells [[buffer(0)]],
                          device const GpuPdgStep *steps [[buffer(1)]],
                          device const GpuPdgPulse *pulses [[buffer(2)]],
                          device const float2 *rf_b1 [[buffer(3)]],
                          device float2 *out_transverse [[buffer(4)]], // [n_cells * n_readouts]
                          device atomic_uint *overflow_flag [[buffer(5)]],
                          constant PdgGpuParams &p [[buffer(6)]],
                          uint cid [[thread_position_in_grid]]) {
    if (cid >= p.n_cells) return;
    const GpuPdgCell cell = cells[cid];
    const float inv_t1 = cell.relax_b1.x;
    const float inv_t2 = cell.relax_b1.y;
    const float r2p = cell.relax_b1.z;
    const float b1_rel = cell.relax_b1.w;
    const float b0_hz = cell.b0_pad.x;
    const bool has_deph = (r2p > 0.0f || p.r2_prime_gauss > 0.0f);

    // 1. Precompute exact 3x3 affine finite-pulse Bloch map (M3, c3) for each pulse template ONCE!
    const uint MAX_P = 16u;
    float3 p_col0[MAX_P], p_col1[MAX_P], p_col2[MAX_P], p_off[MAX_P];
    const uint n_p = min(p.n_pulses, MAX_P);
    for (uint pi = 0u; pi < n_p; ++pi) {
        const GpuPdgPulse tpl = pulses[pi];
        const uint sub = (tpl.len == 1u) ? 8u : 1u;
        const float dt = tpl.dt_s / float(sub);
        const float x1h = 0.5f * dt * inv_t1;
        const float e1h = exp(-x1h);
        const float e2h = exp(-0.5f * dt * inv_t2);
        const float rech = one_minus_exp_neg(x1h);
        const float freq_hz = -b0_hz + tpl.carrier_hz;
        // Propagate 4 basis states with 2nd-order Strang splitting (matching CPU TwoPool::pulse_map)
        float3 m0 = float3(0.0f);
        float3 mx = float3(1.0f, 0.0f, 0.0f);
        float3 my = float3(0.0f, 1.0f, 0.0f);
        float3 mz = float3(0.0f, 0.0f, 1.0f);
        for (uint j = 0u; j < tpl.len; ++j) {
            const float2 b1 = rf_b1[tpl.offset + j] * b1_rel;
            for (uint sb = 0u; sb < sub; ++sb) {
                m0 = float3(m0.x * e2h, m0.y * e2h, m0.z * e1h + rech);
                m0 = rodrigues_rotate(m0, b1, freq_hz, dt, p.gamma_rad_s_t);
                m0 = float3(m0.x * e2h, m0.y * e2h, m0.z * e1h + rech);

                mx = float3(mx.x * e2h, mx.y * e2h, mx.z * e1h + rech);
                mx = rodrigues_rotate(mx, b1, freq_hz, dt, p.gamma_rad_s_t);
                mx = float3(mx.x * e2h, mx.y * e2h, mx.z * e1h + rech);

                my = float3(my.x * e2h, my.y * e2h, my.z * e1h + rech);
                my = rodrigues_rotate(my, b1, freq_hz, dt, p.gamma_rad_s_t);
                my = float3(my.x * e2h, my.y * e2h, my.z * e1h + rech);

                mz = float3(mz.x * e2h, mz.y * e2h, mz.z * e1h + rech);
                mz = rodrigues_rotate(mz, b1, freq_hz, dt, p.gamma_rad_s_t);
                mz = float3(mz.x * e2h, mz.y * e2h, mz.z * e1h + rech);
            }
        }
        if (tpl.carrier_hz != 0.0f) {
            const float turn_c = tpl.carrier_hz * (float(tpl.len) * tpl.dt_s);
            float cc;
            const float sc = sincos(2.0f * M_PI_F * (turn_c - rint(turn_c)), cc);
            m0 = float3(cc * m0.x - sc * m0.y, sc * m0.x + cc * m0.y, m0.z);
            mx = float3(cc * mx.x - sc * mx.y, sc * mx.x + cc * mx.y, mx.z);
            my = float3(cc * my.x - sc * my.y, sc * my.x + cc * my.y, my.z);
            mz = float3(cc * mz.x - sc * mz.y, sc * mz.x + cc * mz.y, mz.z);
        }
        p_off[pi] = m0;
        p_col0[pi] = mx - m0;
        p_col1[pi] = my - m0;
        p_col2[pi] = mz - m0;
    }

    // 2. Run 3D PDG coherence-pathway graph over cycles.
    const uint CAP = 128u;
    PdgState cur[CAP];
    PdgState nxt[CAP];
    uint cur_n = 1u;
    cur[0].kt = float4(0.0f);
    cur[0].fp = float2(0.0f);
    cur[0].fm = float2(0.0f);
    cur[0].zw = float2(1.0f, 0.0f);

    const float4 inv_tol = float4(p.voxel_m.xyz * 1e4f, 1e6f);
    const float prune_sq = p.prune_tol * p.prune_tol;
    const uint n_iters = (p.fixed_cycles > 0u) ? p.fixed_cycles : p.max_cycles;
    const uint out_base = cid * p.n_readouts;
    const uint MAX_R = 64u;
    float2 prev_r[MAX_R];
    for (uint r = 0u; r < min(p.n_readouts, MAX_R); ++r) prev_r[r] = float2(0.0f);
    bool overflowed = false;

    for (uint cyc = 0u; cyc < n_iters; ++cyc) {
        float max_diff = 0.0f;
        for (uint si = 0u; si < p.n_steps; ++si) {
            const GpuPdgStep st = steps[si];
            if (st.kind == 0u) {
                const uint pi = min(st.u0, MAX_P - 1u);
                const float3 c0 = p_col0[pi], c1 = p_col1[pi], c2 = p_col2[pi], off = p_off[pi];
                for (uint i = 0u; i < cur_n; ++i) {
                    const bool is_z = pdg_is_zero_kt(cur[i].kt, inv_tol);
                    if (is_z) {
                        const float3 v = float3(cur[i].fp.x, cur[i].fp.y, cur[i].zw.x);
                        const float3 o = off + c0 * v.x + c1 * v.y + c2 * v.z;
                        cur[i].fp = float2(o.x, o.y);
                        cur[i].fm = float2(0.0f);
                        cur[i].zw = float2(o.z, 0.0f);
                    } else {
                        const float mx0 = 0.5f * (cur[i].fp.x + cur[i].fm.x);
                        const float mx1 = 0.5f * (cur[i].fp.y - cur[i].fm.y);
                        const float my0 = 0.5f * (cur[i].fp.y + cur[i].fm.y);
                        const float my1 = -0.5f * (cur[i].fp.x - cur[i].fm.x);
                        const float3 o0 = c0 * mx0 + c1 * my0 + c2 * cur[i].zw.x;
                        const float3 o1 = c0 * mx1 + c1 * my1 + c2 * cur[i].zw.y;
                        cur[i].fp = float2(o0.x - o1.y, o1.x + o0.y);
                        cur[i].fm = float2(o0.x + o1.y, o0.y - o1.x);
                        cur[i].zw = float2(o0.z, o1.z);
                    }
                }
            } else if (st.kind == 1u) {
                const float dt = st.a.w;
                const float x1 = dt * inv_t1;
                const float e1 = exp(-x1);
                const float rec = one_minus_exp_neg(x1);
                const float e2 = exp(-dt * inv_t2);
                const float turn = b0_hz * dt + st.b.x;
                const float tr = turn - rint(turn);
                float cp;
                const float sp = sincos(2.0f * M_PI_F * tr, cp);
                const float2 rot_e2 = float2(cp * e2, sp * e2);
                const float3 m0 = st.a.xyz;
                const float3 k_pre = float3(st.b.z, st.b.w, st.c.x);
                const float3 k_post = float3(st.c.y, st.c.z, st.c.w);
                const float dtau = has_deph ? (dt + st.b.y) : 0.0f;
                const float diff_sc = p.diffusion_m2_s * (4.0f * M_PI_F * M_PI_F);

                // Direct O(N) copy of longitudinal Z states (all existing cur[i] have distinct keys!).
                uint nxt_n = 0u;
                for (uint i = 0u; i < cur_n; ++i) {
                    const PdgState ds = cur[i];
                    const bool is_z = pdg_is_zero_kt(ds.kt, inv_tol);
                    const float k2 = dot(ds.kt.xyz, ds.kt.xyz);
                    float2 nzw;
                    if (is_z) {
                        nzw = float2(rec + e1 * ds.zw.x, 0.0f);
                    } else {
                        const float dz_d = (diff_sc > 0.0f) ? exp(-diff_sc * k2 * dt) : 1.0f;
                        nzw = ds.zw * (e1 * dz_d);
                    }
                    if (is_z || dot(nzw, nzw) >= 1e-26f) {
                        nxt[nxt_n].kt = ds.kt;
                        nxt[nxt_n].fp = float2(0.0f);
                        nxt[nxt_n].fm = float2(0.0f);
                        nxt[nxt_n].zw = nzw;
                        nxt_n += 1u;
                    }
                }
                // Advance transverse F+ and F- pathways with O(1) adjacent-slot hint.
                for (uint i = 0u; i < cur_n; ++i) {
                    const PdgState ds = cur[i];
                    const bool is_z = pdg_is_zero_kt(ds.kt, inv_tol);
                    const float k2 = dot(ds.kt.xyz, ds.kt.xyz);
                    if (dot(ds.fp, ds.fp) >= 1e-26f) {
                        const float3 k_new = ds.kt.xyz + k_pre + m0 + k_post;
                        const float damp = (diff_sc > 0.0f)
                            ? exp(-diff_sc * (k2 + dot(k_new, k_new)) * 0.5f * dt) : 1.0f;
                        bool fl;
                        const float4 nkt = pdg_canon_kt(k_new, ds.kt.w + dtau, inv_tol, fl);
                        pdg_add_fp(nxt, nxt_n, CAP, nkt, inv_tol, fl,
                                   cmul_f(ds.fp, rot_e2) * damp, i + 1u, overflowed);
                    }
                    if (!is_z && dot(ds.fm, ds.fm) >= 1e-26f) {
                        const float3 k_new = -ds.kt.xyz + k_pre + m0 + k_post;
                        const float damp = (diff_sc > 0.0f)
                            ? exp(-diff_sc * (k2 + dot(k_new, k_new)) * 0.5f * dt) : 1.0f;
                        bool fl;
                        const float4 nkt = pdg_canon_kt(k_new, -ds.kt.w + dtau, inv_tol, fl);
                        pdg_add_fp(nxt, nxt_n, CAP, nkt, inv_tol, fl,
                                   cmul_f(ds.fm, rot_e2) * damp, (i > 0u) ? (i - 1u) : 0u, overflowed);
                    }
                }
                // Prune negligible non-zero states
                cur_n = 0u;
                for (uint i = 0u; i < nxt_n; ++i) {
                    const bool is_z = pdg_is_zero_kt(nxt[i].kt, inv_tol);
                    const float nrm2 = dot(nxt[i].fp, nxt[i].fp) + dot(nxt[i].fm, nxt[i].fm)
                                     + dot(nxt[i].zw, nxt[i].zw);
                    if (is_z || nrm2 >= prune_sq) {
                        cur[cur_n++] = nxt[i];
                    }
                }
            } else if (st.kind == 2u) {
                const uint r_idx = st.u0;
                const float3 k_demod = st.a.xyz;
                const float2 rx_rot = st.b.xy;
                float2 sum = float2(0.0f);
                for (uint i = 0u; i < cur_n; ++i) {
                    const PdgState ds = cur[i];
                    const bool is_z = pdg_is_zero_kt(ds.kt, inv_tol);
                    float dec = 1.0f;
                    if (has_deph && ds.kt.w != 0.0f) {
                        const float gt = p.r2_prime_gauss * ds.kt.w;
                        dec = exp(-r2p * fabs(ds.kt.w) - 0.5f * gt * gt);
                    }
                    if (dec < 1e-12f) continue;
                    if (dot(ds.fp, ds.fp) >= 1e-26f) {
                        const float3 dk = (ds.kt.xyz - k_demod) * p.voxel_m.xyz;
                        const float w = dec * sinc_cycles_f(dk.x) * sinc_cycles_f(dk.y) * sinc_cycles_f(dk.z);
                        sum += ds.fp * w;
                    }
                    if (!is_z && dot(ds.fm, ds.fm) >= 1e-26f) {
                        const float3 dk = (-ds.kt.xyz - k_demod) * p.voxel_m.xyz;
                        const float w = dec * sinc_cycles_f(dk.x) * sinc_cycles_f(dk.y) * sinc_cycles_f(dk.z);
                        sum += ds.fm * w;
                    }
                }
                const float2 sig = cmul_f(sum, rx_rot);
                if (r_idx < p.n_readouts) {
                    out_transverse[out_base + r_idx] = sig;
                    if (p.fixed_cycles == 0u && r_idx < MAX_R) {
                        const float2 d = sig - prev_r[r_idx];
                        max_diff = max(max_diff, length(d));
                        prev_r[r_idx] = sig;
                    }
                }
            }
        }
        if (p.fixed_cycles == 0u && cyc > 0u && max_diff < p.steady_tol) {
            break;
        }
    }
    if (overflowed) {
        atomic_fetch_add_explicit(overflow_flag, 1u, memory_order_relaxed);
    }
}

// ============================================================================
// 11. 2D-Periodic Cylinders + Hollow Myelin Sheaths + Wharton-Bowtell Dipole MC
// ============================================================================

struct McCylGpuParams {
    uint n_walkers;
    uint n_steps;
    uint n_cyls;
    uint n_images;
    uint grid_nx;
    uint grid_ny;
    uint seed_lo;
    uint seed_hi;
    uint refocus_step; // 0 = no B0 refocus, else step index at which B0 phase sign flips
    uint dipole_active;
    uint ext_active;
    float inv_near_sq; // >0 when far_grid holds smooth-tapered complement of image (0,0)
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
    float lorentz_r2; // 0 = no sharp cutoff
};

static inline float wrap_pos_f(float x, float l) {
    float r = fmod(x, l);
    return (r < 0.0f) ? (r + l) : r;
}

static inline float wrap_delta_f(float d, float l) {
    return d - l * rint(d / l);
}

static inline float sheath_self_omega_f(float dx, float dy, float r_in_sq, float r_out_sq,
                                        constant McCylGpuParams &p) {
    const float r2 = max(dx * dx + dy * dy, r_in_sq);
    const float u = r_in_sq / r2;
    const float proj = dx * p.b0_proj_u + dy * p.b0_proj_v;
    const float cos2phi = 2.0f * (proj * proj) / r2 - 1.0f;
    const float ln_term = (p.sheath_ln_rad_s != 0.0f) ? 0.5f * log(max(r_out_sq / r2, 1.0f)) : 0.0f;
    return p.sheath_const_rad_s + (p.sheath_c1_rad_s + p.sheath_c2_rad_s * u) * cos2phi
         + p.sheath_ln_rad_s * ln_term;
}

static inline float eval_cyl_dipole_omega(float wx, float wy, int comp_code, int cyl_idx,
                                          device const float4 *cyls,
                                          device const float2 *images,
                                          device const float *far_grid,
                                          constant McCylGpuParams &p) {
    if (p.dipole_active == 0u) return 0.0f;
    float om = 0.0f;
    if (comp_code == 0 && cyl_idx >= 0) {
        const float4 c = cyls[cyl_idx];
        if (c.w > c.z) {
            om += p.int_coeff_rad_s * log(c.w / c.z);
        }
    } else if (comp_code == 1 && cyl_idx >= 0) {
        const float4 c = cyls[cyl_idx];
        const float dx = wrap_delta_f(wx - c.x, p.box_x);
        const float dy = wrap_delta_f(wy - c.y, p.box_y);
        om += sheath_self_omega_f(dx, dy, c.z * c.z, c.w * c.w, p);
    }
    if (p.ext_active == 0u) return om;

    // Near-field exact dipole sum over `images`
    for (uint ci = 0u; ci < p.n_cyls; ++ci) {
        const float4 c = cyls[ci];
        const float ring = c.w * c.w - c.z * c.z;
        if (ring <= 0.0f) continue;
        const float dx0 = wrap_delta_f(wx - c.x, p.box_x);
        const float dy0 = wrap_delta_f(wy - c.y, p.box_y);
        const bool is_self = (cyl_idx == int(ci));
        for (uint im = 0u; im < p.n_images; ++im) {
            if (is_self && im == 0u) continue; // image 0 is (0, 0) self cell
            const float2 sh = images[im];
            const float dx = dx0 - sh.x;
            const float dy = dy0 - sh.y;
            const float r2 = dx * dx + dy * dy;
            if (r2 < c.w * c.w) continue;
            if (p.lorentz_r2 > 0.0f && r2 > p.lorentz_r2) continue;
            const float proj = dx * p.b0_proj_u + dy * p.b0_proj_v;
            const float cos2phi = 2.0f * (proj * proj) / r2 - 1.0f;
            float w_near = 1.0f;
            if (im == 0u && p.inv_near_sq > 0.0f) {
                const float u = min(r2 * p.inv_near_sq, 1.0f);
                w_near = 1.0f - u * u * (3.0f - 2.0f * u);
            }
            om += w_near * p.ext_coeff_rad_s * (ring / r2) * cos2phi;
        }
    }
    // Optional bilinear periodic far-field grid
    if (p.grid_nx > 0u && p.grid_ny > 0u) {
        const float fx = wx * (float(p.grid_nx) / p.box_x);
        const float fy = wy * (float(p.grid_ny) / p.box_y);
        const uint ix0 = uint(floor(fx)) % p.grid_nx;
        const uint iy0 = uint(floor(fy)) % p.grid_ny;
        const uint ix1 = (ix0 + 1u) % p.grid_nx;
        const uint iy1 = (iy0 + 1u) % p.grid_ny;
        const float tx = fx - floor(fx);
        const float ty = fy - floor(fy);
        const float v00 = far_grid[iy0 * p.grid_nx + ix0];
        const float v10 = far_grid[iy0 * p.grid_nx + ix1];
        const float v01 = far_grid[iy1 * p.grid_nx + ix0];
        const float v11 = far_grid[iy1 * p.grid_nx + ix1];
        om += (1.0f - tx) * (1.0f - ty) * v00 + tx * (1.0f - ty) * v10
            + (1.0f - tx) * ty * v01 + tx * ty * v11;
    }
    return om;
}

kernel void mc_walk_cylinders_gpu(device const float4 *grad_wave [[buffer(0)]],
                                  device const float4 *cyls [[buffer(1)]],      // (cx, cy, r_in, r_out)
                                  device const float2 *images [[buffer(2)]],    // (ox, oy), images[0]=(0,0)
                                  device const float *far_grid [[buffer(3)]],
                                  device const float4 *init_pos [[buffer(4)]],  // (x, y, z, weight)
                                  device const int2 *init_comp [[buffer(5)]],   // (comp_code 0/1/2, cyl_idx)
                                  device float4 *out_stats [[buffer(6)]],       // (w*cos, w*sin, phi_grad, msd)
                                  device float4 *out_aux [[buffer(7)]],         // (w*cos0, w*sin0, omega_sum, final_comp)
                                  device uint4 *out_counts [[buffer(8)]],       // (cross, refl, cap, 0)
                                  constant McCylGpuParams &p [[buffer(9)]],
                                  uint wid [[thread_position_in_grid]]) {
    if (wid >= p.n_walkers) return;
    const uint2 key = uint2(p.seed_lo, p.seed_hi);
    const float4 ip = init_pos[wid];
    float3 pos = ip.xyz;
    const float3 r0 = pos;
    float weight = ip.w;
    int comp = init_comp[wid].x;    // 0 = intra, 1 = myelin, 2 = extra
    int cyl_idx = init_comp[wid].y; // >= 0 for intra/myelin, -1 for extra

    float phi_grad = 0.0f;
    float phi_g_comp = 0.0f;
    float phi_b0 = 0.0f;
    float phi_b_comp = 0.0f;
    float omega_sum = 0.0f;
    uint crossings = 0u, reflections = 0u, cap_hits = 0u;
    const float g_dt = p.gamma_rad_s_t * p.dt_s;

    for (uint s = 0u; s < p.n_steps; ++s) {
        const float3 prev = pos;
        const int prev_comp = comp;
        const int prev_cyl = cyl_idx;
        const float sig = (comp == 0) ? p.sigma_in : ((comp == 1) ? p.sigma_myelin : p.sigma_ex);

        if (sig > 0.0f) {
            const float4 u4 = uniform4(uint4(wid, s, 0u, 11u), key);
            const float3 step3 = normal3(u4) * sig;
            pos.z += step3.z;
            float2 cur = pos.xy;
            float2 rem = step3.xy;
            bool done = false;
            for (uint b = 0u; b < 16u; ++b) {
                const float rem2 = dot(rem, rem);
                if (rem2 < 1e-24f) {
                    done = true;
                    break;
                }
                if (comp == 0 && cyl_idx >= 0) {
                    const float4 c = cyls[cyl_idx];
                    const float r = c.z;
                    const float2 rel = float2(wrap_delta_f(cur.x - c.x, p.box_x),
                                              wrap_delta_f(cur.y - c.y, p.box_y));
                    const float2 cand = rel + rem;
                    if (dot(cand, cand) <= r * r) {
                        cur += rem;
                        done = true;
                        break;
                    }
                    const float b_q = dot(rel, rem);
                    const float disc = sqrt(max(b_q * b_q - rem2 * (dot(rel, rel) - r * r), 0.0f));
                    const float t = clamp((disc - b_q) / rem2, 0.0f, 1.0f);
                    const float2 hit_rel = rel + rem * t;
                    const float2 n = normalize(hit_rel);
                    const float2 tail = rem * (1.0f - t);
                    weight *= p.surf_in;
                    const bool can_cross = (c.w <= c.z) && (p.p_in_ex > 0.0f);
                    const float u_c = uniform4(uint4(wid, s, b, 19u), key).x;
                    if (can_cross && u_c < p.p_in_ex) {
                        cur += rem * t + n * (1e-5f * r);
                        rem = (p.sigma_in > 0.0f) ? (tail * (p.sigma_ex / p.sigma_in)) : tail;
                        comp = 2;
                        cyl_idx = -1;
                        crossings += 1u;
                    } else {
                        cur += rem * t - n * (1e-5f * r);
                        rem = tail - n * (2.0f * dot(tail, n));
                        reflections += 1u;
                    }
                } else if (comp == 1 && cyl_idx >= 0) {
                    // Impermeable hollow annulus [r_in, r_out]
                    const float4 c = cyls[cyl_idx];
                    const float r_in = c.z, r_out = c.w;
                    const float2 rel = float2(wrap_delta_f(cur.x - c.x, p.box_x),
                                              wrap_delta_f(cur.y - c.y, p.box_y));
                    const float b_q = dot(rel, rem);
                    const float rel2 = dot(rel, rel);
                    float best_t = 2.0f;
                    bool hit_inner = false;
                    // Outer wall exit
                    if (dot(rel + rem, rel + rem) > r_out * r_out) {
                        const float disc = sqrt(max(b_q * b_q - rem2 * (rel2 - r_out * r_out), 0.0f));
                        const float t_out = clamp((disc - b_q) / rem2, 0.0f, 1.0f);
                        if (t_out < best_t) { best_t = t_out; hit_inner = false; }
                    }
                    // Inner wall entry
                    const float disc_in = b_q * b_q - rem2 * (rel2 - r_in * r_in);
                    if (disc_in > 0.0f) {
                        const float t_in = (-b_q - sqrt(disc_in)) / rem2;
                        if (t_in >= 0.0f && t_in <= 1.0f && t_in < best_t) {
                            best_t = t_in;
                            hit_inner = true;
                        }
                    }
                    if (best_t > 1.0f) {
                        cur += rem;
                        done = true;
                        break;
                    }
                    const float2 n = normalize(rel + rem * best_t);
                    const float2 tail = rem * (1.0f - best_t);
                    const float sign_n = hit_inner ? 1.0f : -1.0f;
                    cur += rem * best_t + n * (sign_n * 1e-5f * (r_out - r_in));
                    rem = tail - n * (2.0f * dot(tail, n));
                    weight *= p.surf_myelin;
                    reflections += 1u;
                } else {
                    // Extracellular space: find earliest hit against any cylinder outer wall (nearest periodic copy)
                    float best_t = 2.0f;
                    int best_c = -1;
                    float2 best_n = float2(1.0f, 0.0f);
                    for (uint ci = 0u; ci < p.n_cyls; ++ci) {
                        const float4 c = cyls[ci];
                        const float r_wall = max(c.z, c.w);
                        const float2 rel = float2(wrap_delta_f(cur.x - c.x, p.box_x),
                                                  wrap_delta_f(cur.y - c.y, p.box_y));
                        const float b_q = dot(rel, rem);
                        if (b_q >= 0.0f) continue;
                        const float rel2 = dot(rel, rel);
                        const float disc = b_q * b_q - rem2 * (rel2 - r_wall * r_wall);
                        if (disc <= 0.0f) continue;
                        const float t = (-b_q - sqrt(disc)) / rem2;
                        if (t >= 0.0f && t <= 1.0f && t < best_t) {
                            best_t = t;
                            best_c = int(ci);
                            best_n = normalize(rel + rem * t);
                        }
                    }
                    if (best_c < 0) {
                        cur += rem;
                        done = true;
                        break;
                    }
                    const float4 c = cyls[best_c];
                    const float r_wall = max(c.z, c.w);
                    const float2 tail = rem * (1.0f - best_t);
                    weight *= p.surf_ex;
                    const bool can_cross = (c.w <= c.z) && (p.p_ex_in > 0.0f);
                    const float u_c = uniform4(uint4(wid, s, b, 23u), key).x;
                    if (can_cross && u_c < p.p_ex_in) {
                        cur += rem * best_t - best_n * (1e-5f * r_wall);
                        rem = (p.sigma_ex > 0.0f) ? (tail * (p.sigma_in / p.sigma_ex)) : tail;
                        comp = 0;
                        cyl_idx = best_c;
                        crossings += 1u;
                    } else {
                        cur += rem * best_t + best_n * (1e-5f * r_wall);
                        rem = tail - best_n * (2.0f * dot(tail, best_n));
                        reflections += 1u;
                    }
                }
            }
            if (!done) cap_hits += 1u;
            pos.xy = cur;
        }

        // Gradient phase (midpoint)
        const float3 r_mid = 0.5f * (prev + pos);
        const float yg = g_dt * dot(grad_wave[s].xyz, r_mid) - phi_g_comp;
        const float tg = phi_grad + yg;
        phi_g_comp = (tg - phi_grad) - yg;
        phi_grad = tg;

        // Wharton-Bowtell myelin susceptibility dipole phase (with optional spin-echo refocus)
        if (p.dipole_active != 0u) {
            float om;
            if (prev_comp == comp && prev_cyl == cyl_idx) {
                om = eval_cyl_dipole_omega(wrap_pos_f(r_mid.x, p.box_x), wrap_pos_f(r_mid.y, p.box_y),
                                           comp, cyl_idx, cyls, images, far_grid, p);
            } else {
                const float om0 = eval_cyl_dipole_omega(wrap_pos_f(prev.x, p.box_x), wrap_pos_f(prev.y, p.box_y),
                                                        prev_comp, prev_cyl, cyls, images, far_grid, p);
                const float om1 = eval_cyl_dipole_omega(wrap_pos_f(pos.x, p.box_x), wrap_pos_f(pos.y, p.box_y),
                                                        comp, cyl_idx, cyls, images, far_grid, p);
                om = 0.5f * (om0 + om1);
            }
            omega_sum += om * p.dt_s;
            const float sign_b0 = (p.refocus_step > 0u && s >= p.refocus_step) ? -1.0f : 1.0f;
            const float yb = (sign_b0 * om * p.dt_s) - phi_b_comp;
            const float tb = phi_b0 + yb;
            phi_b_comp = (tb - phi_b0) - yb;
            phi_b0 = tb;
        }

        // Transverse T2 relaxation (geometric mean when crossing between unequal T2 compartments)
        const float sk0 = (prev_comp == 0) ? p.step_in : ((prev_comp == 1) ? p.step_myelin : p.step_ex);
        const float sk1 = (comp == 0) ? p.step_in : ((comp == 1) ? p.step_myelin : p.step_ex);
        weight *= (prev_comp == comp) ? sk1 : sqrt(sk0 * sk1);
    }

    const float final_sign = (p.refocus_step > 0u) ? -1.0f : 1.0f;
    const float phi_tot = final_sign * (phi_grad + phi_b0);
    const float phi_b0_out = final_sign * phi_b0;
    const float tr_tot = phi_tot * (0.5f / M_PI_F);
    float ct;
    const float st = sincos(2.0f * M_PI_F * (tr_tot - rint(tr_tot)), ct);
    const float tr_b0 = phi_b0_out * (0.5f / M_PI_F);
    float c0;
    const float s0 = sincos(2.0f * M_PI_F * (tr_b0 - rint(tr_b0)), c0);
    const float3 disp = pos - r0;
    out_stats[wid] = float4(weight * ct, weight * st, phi_grad, dot(disp, disp));
    out_aux[wid] = float4(weight * c0, weight * s0, omega_sum, float(comp));
    out_counts[wid] = uint4(crossings, reflections, cap_hits, 0u);
}

// ============================================================================
// 12. Multi-Pool CEST / Bloch-McConnell Solute Exchange Kernel (up to 6 pools)
// ============================================================================

struct CestPoolGpu {
    float r1;          // 1/T1 (1/s)
    float r2;          // 1/T2 (1/s)
    float dw_hz;       // chemical shift offset relative to water (Hz)
    float m0;          // equilibrium pool fraction (water = 1.0)
    float k_to_water;  // exchange rate pool -> water (1/s), 0 for water
    float k_from_water;// exchange rate water -> pool (1/s) = m0 * k_to_water
    float _pad0;
    float _pad1;
};

struct CestEventGpu {
    uint kind;         // 0 = free delay (dt in a.x, spoil flag in u0), 1 = RF block (offset u0, len u1, dt a.x, carrier_hz a.y)
    uint u0;
    uint u1;
    uint _pad;
    float4 a;
};

struct CestGpuParams {
    uint n_cells;      // number of (b1_scale, b0_hz, rf_offset_hz) points
    uint n_pools;      // 1..=6 (pool 0 = water)
    uint n_events;
    uint sub_steps;    // subdivisions per RF sample for stiff exchange
    float gamma_rad_s_t;
};

struct CestCellGpu {
    float b1_scale;
    float b0_hz;
    float rf_freq_hz;  // saturation carrier offset (Hz)
    float _pad;
};

kernel void cest_multipool_gpu(device const CestPoolGpu *pools [[buffer(0)]],
                               device const CestEventGpu *events [[buffer(1)]],
                               device const float2 *rf_b1 [[buffer(2)]],
                               device const CestCellGpu *cells [[buffer(3)]],
                               device float4 *out_water [[buffer(4)]], // (Mx, My, Mz, Mz_pool1)
                               constant CestGpuParams &p [[buffer(5)]],
                               uint cid [[thread_position_in_grid]]) {
    if (cid >= p.n_cells) return;
    const uint np = min(p.n_pools, 6u);
    const CestCellGpu cell = cells[cid];
    CestPoolGpu pl[6];
    float3 m[6];
    for (uint i = 0u; i < np; ++i) {
        pl[i] = pools[i];
        m[i] = float3(0.0f, 0.0f, pl[i].m0);
    }

    const uint sub = max(p.sub_steps, 1u);
    for (uint ei = 0u; ei < p.n_events; ++ei) {
        const CestEventGpu ev = events[ei];
        if (ev.kind == 0u) {
            const float dt_tot = ev.a.x;
            const uint n_free = max(uint(ceil(dt_tot / 1e-4f)), 1u);
            const float dt = dt_tot / float(n_free);
            if (ev.u0 != 0u) {
                for (uint i = 0u; i < np; ++i) {
                    m[i].x = 0.0f;
                    m[i].y = 0.0f;
                }
            }
            // Hoist per-pool free-evolution trig & relaxation exponentials out of the substep loop.
            float cs_f[6], sn_f[6], e2_f[6], e1_f[6], rec_f[6];
            for (uint i = 0u; i < np; ++i) {
                const float turn = (cell.b0_hz + pl[i].dw_hz) * dt;
                float c;
                sn_f[i] = sincos(2.0f * M_PI_F * (turn - rint(turn)), c);
                cs_f[i] = c;
                e2_f[i] = exp(-pl[i].r2 * dt);
                e1_f[i] = exp(-pl[i].r1 * dt);
                rec_f[i] = pl[i].m0 * one_minus_exp_neg(pl[i].r1 * dt);
            }
            for (uint s = 0u; s < n_free; ++s) {
                // Free precession (+2*pi*(b0 + dw)*dt, PulseqB0Hz convention) + relaxation
                for (uint i = 0u; i < np; ++i) {
                    const float rx = (m[i].x * cs_f[i] - m[i].y * sn_f[i]) * e2_f[i];
                    const float ry = (m[i].x * sn_f[i] + m[i].y * cs_f[i]) * e2_f[i];
                    const float rz = m[i].z * e1_f[i] + rec_f[i];
                    m[i] = float3(rx, ry, rz);
                }
                // Semi-implicit exchange between water (pool 0) and solute pools 1..np-1
                float3 dw = float3(0.0f);
                for (uint i = 1u; i < np; ++i) {
                    const float f_in = pl[i].k_to_water * dt;
                    const float f_out = pl[i].k_from_water * dt;
                    const float denom = 1.0f + f_in + f_out;
                    const float3 delta = (f_in * m[i] - f_out * m[0]) / denom;
                    dw += delta;
                    m[i] -= delta;
                }
                m[0] += dw;
            }
        } else {
            const float dt = ev.a.x / float(sub);
            const float carrier = ev.a.y + cell.rf_freq_hz;
            // Hoist per-pool Strang half-step exponentials out of the sample & substep loops.
            float e2h[6], e1h[6], rech[6], bloch_off[6];
            for (uint i = 0u; i < np; ++i) {
                e2h[i] = exp(-0.5f * pl[i].r2 * dt);
                e1h[i] = exp(-0.5f * pl[i].r1 * dt);
                rech[i] = pl[i].m0 * one_minus_exp_neg(0.5f * pl[i].r1 * dt);
                // Match image_sim_1pool PulseqB0Hz sign: wz = -2*pi*bloch_off = +2*pi*(b0 + dw - carrier).
                bloch_off[i] = -(cell.b0_hz + pl[i].dw_hz) + carrier;
            }
            for (uint j = 0u; j < ev.u1; ++j) {
                const float2 b1 = rf_b1[ev.u0 + j] * cell.b1_scale;
                for (uint s = 0u; s < sub; ++s) {
                    for (uint i = 0u; i < np; ++i) {
                        float3 v = float3(m[i].x * e2h[i], m[i].y * e2h[i], m[i].z * e1h[i] + rech[i]);
                        v = rodrigues_rotate(v, b1, bloch_off[i], dt, p.gamma_rad_s_t);
                        m[i] = float3(v.x * e2h[i], v.y * e2h[i], v.z * e1h[i] + rech[i]);
                    }
                    float3 dw = float3(0.0f);
                    for (uint i = 1u; i < np; ++i) {
                        const float f_in = pl[i].k_to_water * dt;
                        const float f_out = pl[i].k_from_water * dt;
                        const float denom = 1.0f + f_in + f_out;
                        const float3 delta = (f_in * m[i] - f_out * m[0]) / denom;
                        dw += delta;
                        m[i] -= delta;
                    }
                    m[0] += dw;
                }
            }
            if (carrier != 0.0f) {
                const float turn = carrier * (ev.a.x * float(ev.u1));
                float c;
                const float sn = sincos(2.0f * M_PI_F * (turn - rint(turn)), c);
                for (uint i = 0u; i < np; ++i) {
                    m[i] = float3(m[i].x * c - m[i].y * sn, m[i].x * sn + m[i].y * c, m[i].z);
                }
            }
        }
    }
    const float mz1 = (np > 1u) ? m[1].z : 0.0f;
    out_water[cid] = float4(m[0].x, m[0].y, m[0].z, mz1);
}

// ============================================================================
// 13. Batched Single-Voxel Spin Ensemble Solver (`vlab signal` on Metal GPU)
// ============================================================================

struct SignalBatchParams {
    uint n_cells;
    uint spins_per_cell;
    uint n_events;
    uint n_readouts;
    uint rounds;
    float gamma_rad_s_t;
};

struct SignalCellGpu {
    float4 relax_b1_b0; // (inv_t1, inv_t2, b1_rel, b0_hz)
    float4 mt_params;   // (bound_frac, k_bw, r1_b, r2_b_or_r2p)
};

kernel void signal_batch_gpu(device const SignalCellGpu *cells [[buffer(0)]],
                             device const float4 *spin_offsets [[buffer(1)]], // [spins_per_cell]: (x, y, z, df_hz)
                             device const GpuEvent *events [[buffer(2)]],
                             device const float2 *rf_b1 [[buffer(3)]],
                             device const float4 *rf_grad_eddy [[buffer(4)]],
                             device float4 *out_readouts [[buffer(5)]], // [n_cells * n_readouts]: (Mx, My, Mz, 0)
                             constant SignalBatchParams &p [[buffer(6)]],
                             uint cid [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_threadgroup]],
                             uint tg_size [[threads_per_threadgroup]]) {
    if (cid >= p.n_cells) return;
    const SignalCellGpu cell = cells[cid];
    const float inv_t1 = cell.relax_b1_b0.x;
    const float inv_t2 = cell.relax_b1_b0.y;
    const float b1_rel = cell.relax_b1_b0.z;
    const float b0_hz = cell.relax_b1_b0.w;
    const float f_b = cell.mt_params.x;
    const float k_bw = cell.mt_params.y;
    const float r1_b = cell.mt_params.z;
    const float t2_b = cell.mt_params.w;
    const bool two_pool = (f_b > 0.0f && k_bw > 0.0f);
    const float k_wb = two_pool ? (f_b * k_bw) : 0.0f;

    threadgroup float3 tg_acc[128];

    // Zero output slots before accumulation
    for (uint r = lane; r < p.n_readouts; r += tg_size) {
        out_readouts[cid * p.n_readouts + r] = float4(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_device);

    const uint n_spins = p.spins_per_cell;
    const float inv_n = 1.0f / float(max(n_spins, 1u));
    // Stride spins across lanes in this threadgroup so each lane handles spins `lane, lane + tg_size, ...`
    for (uint base = 0u; base < n_spins; base += tg_size) {
        const uint s_idx = base + lane;
        const bool active = s_idx < n_spins;
        const float4 sp = active ? spin_offsets[s_idx] : float4(0.0f);
        float3 m = float3(0.0f, 0.0f, 1.0f);
        float bz = 1.0f;
        for (uint rnd = 0u; rnd < p.rounds; ++rnd) {
            const bool record = (rnd + 1u == p.rounds);
            for (uint ei = 0u; ei < p.n_events; ++ei) {
                const GpuEvent ev = events[ei];
                if (ev.kind == 0u) {
                    if (active) {
                        const float dt = ev.a.w;
                        const float turn = (b0_hz + sp.w) * dt + dot(ev.a.xyz, sp.xyz) + ev.b.x;
                        float c;
                        const float sn = sincos(2.0f * M_PI_F * (turn - rint(turn)), c);
                        const float e2 = exp(-dt * inv_t2);
                        const float e1 = exp(-dt * inv_t1);
                        const float rx = (m.x * c - m.y * sn) * e2;
                        const float ry = (m.x * sn + m.y * c) * e2;
                        float rz = m.z * e1 + one_minus_exp_neg(dt * inv_t1);
                        if (two_pool && dt > 0.0f) {
                            const float eb = exp(-dt * r1_b);
                            float b_next = bz * eb + one_minus_exp_neg(dt * r1_b);
                            const float ksum = k_wb + k_bw;
                            const float ek = exp(-dt * ksum);
                            const float eq_diff = (rz - b_next) * ek;
                            const float mix = (k_bw * rz + k_wb * b_next) / ksum;
                            rz = mix + (k_wb / ksum) * eq_diff;
                            b_next = mix - (k_bw / ksum) * eq_diff;
                            bz = b_next;
                        }
                        m = float3(rx, ry, rz);
                    }
                } else if (ev.kind == 1u) {
                    if (active) {
                        // Matches GpuEvent layout of image_sim_1pool: dt = a.x, carrier = a.y.
                        const uint rf_off = ev.u0;
                        const uint rf_len = ev.u1;
                        const float dt = ev.a.x;
                        const float carrier = ev.a.y;
                        const bool has_grad = (ev.u2 > 0u);
                        const uint g_off = ev.u2 - 1u;
                        const float e2h = exp(-0.5f * dt * inv_t2);
                        const float e1h = exp(-0.5f * dt * inv_t1);
                        const float rec = one_minus_exp_neg(0.5f * dt * inv_t1);
                        for (uint j = 0u; j < rf_len; ++j) {
                            const float2 b1 = rf_b1[rf_off + j] * b1_rel;
                            // PulseqB0Hz sign matching image_sim_1pool and ev.kind == 0.
                            float f_pulseq = b0_hz + sp.w;
                            if (has_grad) {
                                const float4 ge = rf_grad_eddy[g_off + j];
                                f_pulseq += dot(ge.xyz, sp.xyz) + ge.w;
                            }
                            const float bloch_off = -f_pulseq + carrier;
                            m = float3(m.x * e2h, m.y * e2h, m.z * e1h + rec);
                            m = rodrigues_rotate(m, b1, bloch_off, dt, p.gamma_rad_s_t);
                            m = float3(m.x * e2h, m.y * e2h, m.z * e1h + rec);
                            if (two_pool && t2_b > 0.0f) {
                                const float w1 = p.gamma_rad_s_t * length(b1);
                                const float dw = 2.0f * M_PI_F * bloch_off;
                                const float g_lor = (t2_b / M_PI_F) / (1.0f + (dw * t2_b) * (dw * t2_b));
                                const float r_rf = M_PI_F * w1 * w1 * g_lor;
                                bz *= exp(-r_rf * dt);
                                const float dz = dt * (k_wb * (bz - m.z));
                                const float db = dt * (r1_b * (1.0f - bz) + k_bw * (m.z - bz));
                                m.z += dz;
                                bz += db;
                            }
                        }
                        if (carrier != 0.0f) {
                            const float turn = carrier * (dt * float(rf_len));
                            float c;
                            const float sn = sincos(2.0f * M_PI_F * (turn - rint(turn)), c);
                            m = float3(m.x * c - m.y * sn, m.x * sn + m.y * c, m.z);
                        }
                    }
                } else if (ev.kind == 2u && record) {
                    // Matches GpuEvent layout of image_sim_1pool: cos_rx = a.x, sin_rx = a.y.
                    const uint r_idx = ev.u0;
                    const float cos_rx = ev.a.x;
                    const float sin_rx = ev.a.y;
                    float3 contrib = float3(0.0f);
                    if (active) {
                        const float sx = m.x * cos_rx + m.y * sin_rx;
                        const float sy = m.x * sin_rx - m.y * cos_rx;
                        contrib = float3(sx, sy, m.z);
                    }
                    tg_acc[lane] = contrib;
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint stride = tg_size >> 1; stride > 0u; stride >>= 1) {
                        if (lane < stride) {
                            tg_acc[lane] += tg_acc[lane + stride];
                        }
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                    if (lane == 0u && r_idx < p.n_readouts) {
                        float4 prev = out_readouts[cid * p.n_readouts + r_idx];
                        prev.xyz += tg_acc[0] * inv_n;
                        out_readouts[cid * p.n_readouts + r_idx] = prev;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }
}

// ============================================================================
// 14. Multi-Coil 2D/3D Adjoint DFT / Non-Cartesian Reconstruction on Metal GPU
// ============================================================================

struct ReconGpuParams {
    uint n_voxels;
    uint n_samples;
    uint n_coils;
    uint _pad;
};

kernel void recon_adjoint_gpu(device const float4 *vox_pos [[buffer(0)]],   // [n_voxels]: (x, y, z, 0)
                              device const float4 *k_weight [[buffer(1)]],  // [n_samples]: (kx, ky, kz, dcf)
                              device const float2 *kspace [[buffer(2)]],    // [n_samples * n_coils]
                              device const float2 *coil_maps [[buffer(3)]], // [n_coils * n_voxels]
                              device float2 *out_img [[buffer(4)]],         // [n_voxels]
                              constant ReconGpuParams &p [[buffer(5)]],
                              uint vid [[thread_position_in_grid]]) {
    if (vid >= p.n_voxels) return;
    const float3 pos = vox_pos[vid].xyz;
    float denom = 0.0f;
    for (uint c = 0u; c < p.n_coils; ++c) {
        const float2 sc = coil_maps[c * p.n_voxels + vid];
        denom += dot(sc, sc);
    }
    if (denom <= 1e-30f) {
        out_img[vid] = float2(0.0f);
        return;
    }
    // Factor out e^{+i 2*pi k_s . r} so sincos runs ONCE per k-space sample instead of n_coils times:
    // sum_c S_c*(r) * sum_s w_s y_{s,c} e^{+i phi_s} = sum_s (w_s e^{+i phi_s}) * (sum_c S_c*(r) y_{s,c}).
    float2 num = float2(0.0f);
    for (uint s = 0u; s < p.n_samples; ++s) {
        const float4 kw = k_weight[s];
        const float ph = dot(kw.xyz, pos);
        float cs;
        const float sn = sincos(2.0f * M_PI_F * (ph - rint(ph)), cs);
        float2 combined = float2(0.0f);
        const uint row = s * p.n_coils;
        for (uint c = 0u; c < p.n_coils; ++c) {
            const float2 sc = coil_maps[c * p.n_voxels + vid];
            const float2 y = kspace[row + c];
            combined.x += sc.x * y.x + sc.y * y.y;
            combined.y += sc.x * y.y - sc.y * y.x;
        }
        combined *= kw.w;
        num.x += combined.x * cs - combined.y * sn;
        num.y += combined.x * sn + combined.y * cs;
    }
    out_img[vid] = num / denom;
}

// ============================================================================
// 15. 3D MC Diffusion + Velocity-Field Flow Advection Kernel on Metal GPU
// ============================================================================

struct McFlowGpuParams {
    uint n_walkers;
    uint n_steps;
    uint geom_kind;    // 0=free, 1=plates, 2=sphere, 3=cylinder
    uint flow_kind;    // 0=none, 1=uniform, 2=poiseuille_tube, 3=shear, 4=pulsatile
    uint seed_lo;
    uint seed_hi;
    float dt_s;
    float sigma;
    float geom_param;
    float step_keep;
    float surf_keep;
    float gamma_rad_s_t;
    float4 flow_a;     // uniform: (vx,vy,vz,0); poiseuille: (v_max, R, 0, 0); shear: (rate, 0, 0, 0); pulsatile: (v_mean, v_amp, freq_hz, phase_rad)
    float4 flow_dir;   // unit flow axis (dx, dy, dz, 0)
};

static inline float3 eval_flow_velocity(float3 pos, float t_s, constant McFlowGpuParams &p) {
    if (p.flow_kind == 1u) {
        return p.flow_a.xyz;
    } else if (p.flow_kind == 2u) {
        const float r_max = max(p.flow_a.y, 1e-12f);
        const float3 dir = p.flow_dir.xyz;
        const float3 perp = pos - dir * dot(pos, dir);
        const float r2 = dot(perp, perp) / (r_max * r_max);
        return (r2 < 1.0f) ? (dir * (p.flow_a.x * (1.0f - r2))) : float3(0.0f);
    } else if (p.flow_kind == 3u) {
        return p.flow_dir.xyz * (p.flow_a.x * pos.y);
    } else if (p.flow_kind == 4u) {
        const float v = p.flow_a.x + p.flow_a.y * sin(2.0f * M_PI_F * p.flow_a.z * t_s + p.flow_a.w);
        return p.flow_dir.xyz * v;
    }
    return float3(0.0f);
}

kernel void mc_walk_flow_gpu(device const float4 *grad_wave [[buffer(0)]],
                             device float4 *out_stats [[buffer(1)]],
                             constant McFlowGpuParams &p [[buffer(2)]],
                             uint wid [[thread_position_in_grid]]) {
    if (wid >= p.n_walkers) return;
    const uint2 key = uint2(p.seed_lo, p.seed_hi);
    float3 pos = float3(0.0f);
    const float4 u0 = uniform4(uint4(wid, 0u, 0u, 1u), key);
    if (p.geom_kind == 1u) {
        pos = float3(0.0f, 0.0f, (u0.x - 0.5f) * p.geom_param);
    } else if (p.geom_kind == 2u) {
        const float rad = p.geom_param * pow(u0.x, 1.0f / 3.0f);
        const float z = 2.0f * u0.y - 1.0f;
        const float phi = 2.0f * M_PI_F * u0.z;
        const float xy = sqrt(max(1.0f - z * z, 0.0f));
        pos = float3(rad * xy * cos(phi), rad * xy * sin(phi), rad * z);
    } else if (p.geom_kind == 3u) {
        const float rad = p.geom_param * sqrt(u0.x);
        const float phi = 2.0f * M_PI_F * u0.y;
        pos = float3(rad * cos(phi), rad * sin(phi), 0.0f);
    }

    const float3 r0 = pos;
    float phi_acc = 0.0f;
    float phi_comp = 0.0f;
    float weight = 1.0f;
    const float g_dt = p.gamma_rad_s_t * p.dt_s;

    for (uint s = 0u; s < p.n_steps; ++s) {
        const float t_mid = (float(s) + 0.5f) * p.dt_s;
        const float4 u = uniform4(uint4(wid, s, 1u, 7u), key);
        const float r1 = sqrt(-2.0f * log(max(u.x, 1e-7f)));
        const float r2 = sqrt(-2.0f * log(max(u.z, 1e-7f)));
        float s1, c1, s2, c2;
        s1 = sincos(2.0f * M_PI_F * u.y, c1);
        s2 = sincos(2.0f * M_PI_F * u.w, c2);
        const float3 brown = float3(r1 * c1, r1 * s1, r2 * c2) * p.sigma;
        const float3 adv = eval_flow_velocity(pos, t_mid, p) * p.dt_s;
        const float3 prev = pos;
        const float3 disp_step = brown + adv;
        float3 next = pos + disp_step;

        if (p.geom_kind == 1u) {
            // Exact multi-bounce specular reflection between z = -L/2 and z = +L/2.
            const float half_l = 0.5f * p.geom_param;
            uint b = 0u;
            while ((next.z > half_l || next.z < -half_l) && b < 16u) {
                if (next.z > half_l) {
                    next.z = 2.0f * half_l - next.z;
                } else {
                    next.z = -2.0f * half_l - next.z;
                }
                weight *= p.surf_keep;
                b += 1u;
            }
            next.z = clamp(next.z, -half_l, half_l);
        } else if (p.geom_kind == 2u) {
            // Exact multi-bounce specular reflection inside sphere of radius R.
            const float R = max(p.geom_param, 1e-12f);
            uint hits = 0u;
            next = reflect_in_ball(prev / R, disp_step / R, hits) * R;
            for (uint k = 0u; k < hits; ++k) weight *= p.surf_keep;
        } else if (p.geom_kind == 3u) {
            // Exact multi-bounce specular reflection inside cylinder of radius R (axis = z).
            const float R = max(p.geom_param, 1e-12f);
            uint hits = 0u;
            const float3 q = reflect_in_ball(float3(prev.x, prev.y, 0.0f) / R,
                                             float3(disp_step.x, disp_step.y, 0.0f) / R, hits) * R;
            next = float3(q.x, q.y, next.z);
            for (uint k = 0u; k < hits; ++k) weight *= p.surf_keep;
        }
        pos = next;
        const float3 mid = 0.5f * (prev + pos);
        const float y = g_dt * dot(grad_wave[s].xyz, mid) - phi_comp;
        const float t = phi_acc + y;
        phi_comp = (t - phi_acc) - y;
        phi_acc = t;
        weight *= p.step_keep;
    }

    const float tr = phi_acc * (0.5f / M_PI_F);
    float ct;
    const float st = sincos(2.0f * M_PI_F * (tr - rint(tr)), ct);
    const float3 disp = pos - r0;
    out_stats[wid] = float4(weight * ct, weight * st, phi_acc, dot(disp, disp));
}



