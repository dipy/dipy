// WebGPU kernels of SuCor's fluid refinement (Stage 4), float32.
//
// A level's volumes are C-ordered (s0, s1, n) arrays with the PE axis last:
// voxel (i0, i1, k) of PE line ``i0 * s1 + i1`` is at index
// ``(i0 * s1 + i1) * n + k``. The arithmetic follows
// dipy/align/sucor_kernels.pyx, which documents it.

struct Params {
    s0: u32,
    s1: u32,
    n: u32,
    row: u32,       // invocations per row of the 2-D dispatch
    axis: u32,      // axis a Gaussian pass filters
    radius: u32,    // its kernel radius
    tap0: u32,      // index of its center weight in ``taps``
    n_axes: u32,    // axes the denoise diffuses along: ax_a, then ax_b
    ax_a: u32,
    ax_b: u32,
    pad0: u32,
    pad1: u32,
    g0: f32,        // 1 / normalization of the SSD
    momentum: f32,
    scale: f32,     // step length
    delta: f32,     // edge scale of the denoise
    dt: f32,        // its time step
    pad2: f32,
    pad3: f32,
    pad4: f32,
}

@group(0) @binding(0) var<uniform> p: Params;
// CDFs of the PE+ lines, then of the PE- lines: (2, s0 * s1, n + 1)
@group(0) @binding(1) var<storage, read> cdf: array<f32>;
@group(0) @binding(2) var<storage, read_write> u: array<f32>;
@group(0) @binding(3) var<storage, read_write> res: array<f32>;
@group(0) @binding(4) var<storage, read_write> ga: array<f32>;
@group(0) @binding(5) var<storage, read_write> gb: array<f32>;
@group(0) @binding(6) var<storage, read_write> mom: array<f32>;
@group(0) @binding(7) var<storage, read> src: array<f32>;
@group(0) @binding(8) var<storage, read_write> dst: array<f32>;
@group(0) @binding(9) var<storage, read> taps: array<f32>;
@group(0) @binding(10) var<storage, read_write> stats: array<f32>;

fn voxel_index(gid: vec3<u32>) -> u32 {
    return gid.x + gid.y * p.row;
}

// Displacement of voxel edge ``e`` of a line. The two end edges take the
// displacement of the interior edge next to them.
fn edge_u(line: u32, e: u32) -> f32 {
    let n = p.n;
    let base = line * n;
    if (n > 2u) {
        let ee = clamp(e, 1u, n - 1u);
        return (u[base + ee - 1u] + u[base + ee]) * 0.5;
    }
    if (e == 0u) {
        return u[base];
    }
    if (e == n) {
        return u[base + n - 1u];
    }
    return (u[base + e - 1u] + u[base + e]) * 0.5;
}

// One arm at edge ``e``: (CDF at the mapped edge, its slope there or 0 where
// the mapped edge left the field of view).
fn arm(which: u32, line: u32, e: u32, sgn: f32) -> vec2<f32> {
    let n = p.n;
    let raw = (f32(e) - 0.5) + sgn * edge_u(line, e);
    let me = clamp(raw, -0.5, f32(n) - 0.5);
    var f = floor(me);
    if (me > f + 0.5) {
        f = f + 1.0;
    }
    f = clamp(f, 0.0, f32(n) - 1.0);
    let w = me - (f - 0.5);
    let at = (which * p.s0 * p.s1 + line) * (n + 1u) + u32(f);
    let cl = cdf[at];
    let slope = cdf[at + 1u] - cl;
    return vec2<f32>(w * slope + cl, select(0.0, slope, raw == me));
}

// Difference of the two corrected images at each voxel, and the gradient of
// the SSD in the two pulled-back values.
@compute @workgroup_size(64)
fn ssd_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = voxel_index(gid);
    let n = p.n;
    if (idx >= p.s0 * p.s1 * n) {
        return;
    }
    let line = idx / n;
    let k = idx % n;
    let da = arm(0u, line, k + 1u, 1.0).x - arm(0u, line, k, 1.0).x;
    let db = arm(1u, line, k + 1u, -1.0).x - arm(1u, line, k, -1.0).x;
    let r = abs(da) - abs(db);
    let per = (r * 2.0) * p.g0;
    res[idx] = r;
    ga[idx] = sign(da) * per;
    gb[idx] = sign(db) * per;
}

// Gradient in the displacement of edge ``e``.
fn edge_grad(line: u32, e: u32) -> f32 {
    let n = p.n;
    let base = line * n;
    var gca = 0.0;
    var gcb = 0.0;
    if (e >= 1u) {
        gca = ga[base + e - 1u];
        gcb = gb[base + e - 1u];
    }
    if (e < n) {
        gca = gca - ga[base + e];
        gcb = gcb - gb[base + e];
    }
    return gca * arm(0u, line, e, 1.0).y + gcb * arm(1u, line, e, -1.0).y;
}

// The same with the adjoint of the two copied end edges.
fn inner_edge_grad(line: u32, e: u32) -> f32 {
    var v = edge_grad(line, e);
    if (p.n > 2u) {
        if (e == 1u) {
            v = v + edge_grad(line, 0u);
        }
        if (e == p.n - 1u) {
            v = v + edge_grad(line, p.n);
        }
    }
    return v;
}

// Gradient in the field, added to the heavy-ball average.
@compute @workgroup_size(64)
fn grad_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = voxel_index(gid);
    let n = p.n;
    if (idx >= p.s0 * p.s1 * n) {
        return;
    }
    let line = idx / n;
    let k = idx % n;
    var g = 0.0;
    if (k + 2u <= n) {
        g = inner_edge_grad(line, k + 1u) * 0.5;
    }
    if (k >= 1u) {
        g = g + inner_edge_grad(line, k) * 0.5;
    }
    if (n <= 2u) {
        if (k == 0u) {
            g = g + edge_grad(line, 0u);
        }
        if (k == n - 1u) {
            g = g + edge_grad(line, n);
        }
    }
    mom[idx] = p.momentum * mom[idx] + g;
}

// (position along ``axis``, length of the axis, index stride) of a voxel.
fn along(idx: u32, axis: u32) -> vec3<u32> {
    let n = p.n;
    if (axis == 0u) {
        return vec3<u32>(idx / (p.s1 * n), p.s0, p.s1 * n);
    }
    if (axis == 1u) {
        return vec3<u32>((idx / n) % p.s1, p.s1, n);
    }
    return vec3<u32>(idx % n, n, 1u);
}

// One axis of a Gaussian filter, edge values extended.
@compute @workgroup_size(64)
fn gauss_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = voxel_index(gid);
    if (idx >= p.s0 * p.s1 * p.n) {
        return;
    }
    let a = along(idx, p.axis);
    let pos = i32(a.x);
    let last = i32(a.y) - 1;
    let stride = i32(a.z);
    let first = i32(idx) - pos * stride;
    var acc = taps[p.tap0] * src[idx];
    for (var t = 1; t <= i32(p.radius); t = t + 1) {
        let lo = first + clamp(pos - t, 0, last) * stride;
        let hi = first + clamp(pos + t, 0, last) * stride;
        acc = acc + taps[p.tap0 + u32(t)] * (src[lo] + src[hi]);
    }
    dst[idx] = acc;
}

// Per line: sum of the squared differences, largest absolute step.
@compute @workgroup_size(64)
fn stats_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let line = voxel_index(gid);
    if (line >= p.s0 * p.s1) {
        return;
    }
    let base = line * p.n;
    var ssd = 0.0;
    var top = 0.0;
    for (var k = 0u; k < p.n; k = k + 1u) {
        let r = res[base + k];
        ssd = ssd + r * r;
        top = max(top, abs(src[base + k]));
    }
    stats[2u * line] = ssd;
    stats[2u * line + 1u] = top;
}

@compute @workgroup_size(64)
fn update_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = voxel_index(gid);
    if (idx >= p.s0 * p.s1 * p.n) {
        return;
    }
    u[idx] = u[idx] - src[idx] * p.scale;
}

fn flux(d: f32) -> f32 {
    let q = d / p.delta;
    return (1.0 / sqrt(1.0 + q * q)) * d;
}

fn diffuse(idx: u32, axis: u32) -> f32 {
    let a = along(idx, axis);
    var v = 0.0;
    if (a.x + 1u < a.y) {
        v = flux(src[idx + a.z] - src[idx]);
    }
    if (a.x > 0u) {
        v = v - flux(src[idx] - src[idx - a.z]);
    }
    return v;
}

// One step of the edge-aware diffusion of the field across PE.
@compute @workgroup_size(64)
fn denoise_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = voxel_index(gid);
    if (idx >= p.s0 * p.s1 * p.n) {
        return;
    }
    var upd = 0.0;
    if (p.n_axes > 0u) {
        upd = diffuse(idx, p.ax_a);
    }
    if (p.n_axes > 1u) {
        upd = upd + diffuse(idx, p.ax_b);
    }
    dst[idx] = src[idx] + p.dt * upd;
}
