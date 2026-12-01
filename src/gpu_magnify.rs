//! Motion magnification on the GPU: the same methods as `magnify.rs`
//! (phase-based with Riesz pyramids, also for the tremor bands, and linear
//! Eulerian), as WGSL compute shaders. The CPU code stays the reference;
//! the tests compare the two.
//!
//! Every frame is one submission: the luma goes up, the Laplacian pyramid,
//! the per-pixel phase and temporal filters (their state stays on the GPU),
//! the spatial smoothing and the collapse run as a fixed list of dispatches
//! built once, and the magnified luma of every band comes back.

use crate::gpu_view::{Gpu, Kind, Source};
use crate::magnify::{Band, LEVELS, LINEAR_WEIGHT, Plane, butter_band};
use eframe::egui_wgpu::wgpu;
use std::sync::Arc;

const HEADER: &str = r#"
struct P { w: u32, h: u32, sw: u32, sh: u32, a: f32, b: f32, c: f32, d: f32, k: array<vec4<f32>, 8> };
@group(0) @binding(0) var<uniform> p: P;
// OpenCV BORDER_REFLECT_101.
fn refl(i: i32, n: i32) -> i32 {
    if (n == 1) { return 0; }
    var j = i;
    if (j < 0) { j = -j; }
    if (j >= n) { j = 2 * n - 2 - j; }
    return clamp(j, 0, n - 1);
}
fn kw(i: u32) -> f32 { return p.k[i / 4u][i % 4u]; }
fn k5(i: i32) -> f32 {
    var k = array<f32, 5>(0.0625, 0.25, 0.375, 0.25, 0.0625);
    return k[i];
}
// cv2.pyrUp taps along one axis: index and weight of tap t (0..2).
fn up_tap(x: i32, t: i32, n: i32) -> vec2<f32> {
    let i = x / 2;
    if ((x & 1) == 0) {
        let w = select(0.125, 0.75, t == 1);
        return vec2<f32>(f32(refl(i - 1 + t, n)), w);
    }
    if (t == 2) { return vec2<f32>(0.0, 0.0); }
    return vec2<f32>(f32(refl(i + t, n)), 0.5);
}
"#;

/// Gaussian blur and 2x decimation (cv2.pyrDown): src sw×sh → out w×h;
/// z of the dispatch picks the plane.
const DOWN: &str = r#"
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= p.w || g.y >= p.h) { return; }
    let sw = i32(p.sw);
    let sh = i32(p.sh);
    let so = i32(g.z * p.sw * p.sh);
    var v = 0.0;
    for (var j = 0; j < 5; j++) {
        let r = refl(2 * i32(g.y) + j - 2, sh) * sw;
        var acc = 0.0;
        for (var i = 0; i < 5; i++) {
            acc += k5(i) * src[so + r + refl(2 * i32(g.x) + i - 2, sw)];
        }
        v += k5(j) * acc;
    }
    dst[g.z * p.w * p.h + g.y * p.w + g.x] = v;
}
"#;

/// Upsampled small (sw×sh) to w×h, `b` × big added: lap = big − up(small)
/// (b = 1, a = −1) or g = up(small) + level (a = 1, b = 1); z of the
/// dispatch picks the plane.
const UP: &str = r#"
@group(0) @binding(1) var<storage, read> small: array<f32>;
@group(0) @binding(2) var<storage, read> big: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= p.w || g.y >= p.h) { return; }
    let sw = i32(p.sw);
    let sh = i32(p.sh);
    let so = i32(g.z * p.sw * p.sh);
    var u = 0.0;
    for (var ty = 0; ty < 3; ty++) {
        let ry = up_tap(i32(g.y), ty, sh);
        if (ry.y == 0.0) { continue; }
        var acc = 0.0;
        for (var tx = 0; tx < 3; tx++) {
            let rx = up_tap(i32(g.x), tx, sw);
            acc += rx.y * small[so + i32(ry.x) * sw + i32(rx.x)];
        }
        u += ry.y * acc;
    }
    let i = g.z * p.w * p.h + g.y * p.w + g.x;
    dst[i] = p.a * u + p.b * big[i];
}
"#;

/// Riesz transform pair (3×3, reflect-101) into rr = [r1, r2].
const RIESZ: &str = r#"
@group(0) @binding(1) var<storage, read> re: array<f32>;
@group(0) @binding(2) var<storage, read_write> rr: array<f32>;
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= p.w || g.y >= p.h) { return; }
    let w = i32(p.w);
    let h = i32(p.h);
    var c = array<f32, 3>(0.12, 0.34, 0.12);
    var r1 = 0.0;
    var r2 = 0.0;
    for (var j = 0; j < 3; j++) {
        let y = refl(i32(g.y) + j - 1, h);
        for (var i = 0; i < 3; i++) {
            let x = refl(i32(g.x) + i - 1, w);
            let v = re[y * w + x];
            // RIESZ: columns −c, 0, +c; RIESZ_T: rows −c, 0, +c.
            r1 += f32(i - 1) * c[j] * v;
            r2 += f32(j - 1) * c[i] * v;
        }
    }
    let n = p.w * p.h;
    let k = g.y * p.w + g.x;
    rr[k] = r1;
    rr[n + k] = r2;
}
"#;

/// Quaternionic phase difference to the previous frame, leaky
/// integration (leak = a), amplitude; prev := current. First frame
/// (b = 1 in `frame`): prev is the current frame.
const STEP: &str = r#"
struct F { first: u32, _a: u32, _b: u32, _c: u32 };
@group(0) @binding(1) var<storage, read> re: array<f32>;
@group(0) @binding(2) var<storage, read> rr: array<f32>;
@group(0) @binding(3) var<storage, read_write> prev: array<f32>;
@group(0) @binding(4) var<storage, read_write> ph: array<f32>;
@group(0) @binding(5) var<storage, read_write> amp: array<f32>;
@group(0) @binding(6) var<storage, read_write> pcs: array<f32>;
@group(0) @binding(7) var<uniform> f: F;
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= p.w || g.y >= p.h) { return; }
    let n = p.w * p.h;
    let i = g.y * p.w + g.x;
    let a = re[i];
    let b = rr[i];
    let c = rr[n + i];
    if (f.first == 1u) {
        prev[i] = a;
        prev[n + i] = b;
        prev[2u * n + i] = c;
    }
    let pa = prev[i];
    let pb = prev[n + i];
    let pc = prev[2u * n + i];
    let qr = a * pa + b * pb + c * pc;
    let qx = -a * pb + pa * b;
    let qy = -a * pc + pa * c;
    let qamp = sqrt(qr * qr + qx * qx + qy * qy) + 1e-9;
    let v = sqrt(qx * qx + qy * qy);
    let dphi = atan2(v, qr);
    let nrm = v + 1e-9;
    let c0 = p.a * ph[2u * i] + dphi * qx / nrm;
    let s0 = p.a * ph[2u * i + 1u] + dphi * qy / nrm;
    ph[2u * i] = c0;
    ph[2u * i + 1u] = s0;
    amp[i] = sqrt(qamp);
    pcs[i] = c0;
    pcs[n + i] = s0;
    prev[i] = a;
    prev[n + i] = b;
    prev[2u * n + i] = c;
}
"#;

/// Two signals (cos, sin phase) through the band-pass (`sw` sections,
/// coefficients in k), times the amplitude.
const IIR2: &str = r#"
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read> amp: array<f32>;
@group(0) @binding(3) var<storage, read_write> z: array<f32>;
@group(0) @binding(4) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= p.w || g.y >= p.h) { return; }
    let n = p.w * p.h;
    let i = g.y * p.w + g.x;
    let ns = p.sw;
    for (var s = 0u; s < 2u; s++) {
        var v = x[s * n + i];
        let base = (s * n + i) * ns * 2u;
        for (var q = 0u; q < ns; q++) {
            let b0 = kw(q * 5u);
            let b1 = kw(q * 5u + 1u);
            let b2 = kw(q * 5u + 2u);
            let a1 = kw(q * 5u + 3u);
            let a2 = kw(q * 5u + 4u);
            let z0 = z[base + 2u * q];
            let z1 = z[base + 2u * q + 1u];
            let o = b0 * v + z0;
            z[base + 2u * q] = b1 * v - a1 * o + z1;
            z[base + 2u * q + 1u] = b2 * v - a2 * o;
            v = o;
        }
        y[s * n + i] = v * amp[i];
    }
}
"#;

/// One signal through the band-pass: y = b · x + a · bandpass(x) (added
/// back with b = 1); z of the dispatch picks the plane.
const IIR_ADD: &str = r#"
@group(0) @binding(1) var<storage, read> x: array<f32>;
@group(0) @binding(2) var<storage, read_write> z: array<f32>;
@group(0) @binding(3) var<storage, read_write> y: array<f32>;
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= p.w || g.y >= p.h) { return; }
    let i = g.z * p.w * p.h + g.y * p.w + g.x;
    let ns = p.sw;
    var v = x[i];
    for (var q = 0u; q < ns; q++) {
        let b0 = kw(q * 5u);
            let b1 = kw(q * 5u + 1u);
            let b2 = kw(q * 5u + 2u);
            let a1 = kw(q * 5u + 3u);
            let a2 = kw(q * 5u + 4u);
        let k = (i * ns + q) * 2u;
        let o = b0 * v + z[k];
        z[k] = b1 * v - a1 * o + z[k + 1u];
        z[k + 1u] = b2 * v - a2 * o;
        v = o;
    }
    y[i] = p.b * x[i] + p.a * v;
}
"#;

/// Separable Gaussian, one direction (sh = 0: along x, 1: along y), radius
/// sw, weights in k; z of the dispatch picks the plane.
const BLUR: &str = r#"
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= p.w || g.y >= p.h) { return; }
    let w = i32(p.w);
    let h = i32(p.h);
    let off = i32(g.z * p.w * p.h);
    let r = i32(p.sw);
    let x = i32(g.x);
    let y = i32(g.y);
    var v = 0.0;
    if (p.sh == 0u) {
        let row = off + y * w;
        if (x >= r && x + r < w) {
            for (var t = -r; t <= r; t++) {
                let i = u32(t + r);
                v += p.k[i >> 2u][i & 3u] * src[row + x + t];
            }
        } else {
            for (var t = -r; t <= r; t++) {
                let i = u32(t + r);
                v += p.k[i >> 2u][i & 3u] * src[row + refl(x + t, w)];
            }
        }
    } else {
        if (y >= r && y + r < h) {
            for (var t = -r; t <= r; t++) {
                let i = u32(t + r);
                v += p.k[i >> 2u][i & 3u] * src[off + (y + t) * w + x];
            }
        } else {
            for (var t = -r; t <= r; t++) {
                let i = u32(t + r);
                v += p.k[i >> 2u][i & 3u] * src[off + refl(y + t, h) * w + x];
            }
        }
    }
    dst[off + y * w + x] = v;
}
"#;

/// Magnified level: the smoothed phase (c, s weighted by amplitude, over
/// the smoothed amplitude) times alpha (a) turns re back.
const OUT: &str = r#"
@group(0) @binding(1) var<storage, read> re: array<f32>;
@group(0) @binding(2) var<storage, read> rr: array<f32>;
@group(0) @binding(3) var<storage, read> den: array<f32>;
@group(0) @binding(4) var<storage, read> cs: array<f32>;
@group(0) @binding(5) var<storage, read_write> o: array<f32>;
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= p.w || g.y >= p.h) { return; }
    let n = p.w * p.h;
    let i = g.y * p.w + g.x;
    let d = den[i] + 1e-9;
    let fc = cs[i] / d;
    let fs = cs[n + i] / d;
    let mag = p.a * sqrt(fc * fc + fs * fs) + 1e-9;
    let k = sin(mag) / mag * p.a;
    o[i] = cos(mag) * re[i] - k * fc * rr[i] - k * fs * rr[n + i];
}
"#;

/// 16-bit RGB from the decoder (rgb48le, two samples per word) into
/// R, G, B planes and luma on the 0..255 scale (as `export::read_frame` and
/// `magnify::luma`).
const UNPACK: &str = r#"
@group(0) @binding(1) var<storage, read> raw: array<u32>;
@group(0) @binding(2) var<storage, read_write> rgb: array<f32>;
@group(0) @binding(3) var<storage, read_write> luma: array<f32>;
fn sample(s: u32) -> f32 {
    let w = raw[s / 2u];
    return f32((w >> (16u * (s % 2u))) & 0xffffu) / 257.0;
}
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= p.w || g.y >= p.h) { return; }
    let n = p.w * p.h;
    let i = g.y * p.w + g.x;
    let r = sample(3u * i);
    let gg = sample(3u * i + 1u);
    let b = sample(3u * i + 2u);
    rgb[i] = r;
    rgb[n + i] = gg;
    rgb[2u * n + i] = b;
    luma[i] = 0.299 * r + 0.587 * gg + 0.114 * b;
}
"#;

/// The export grid (cols = sw, panels = sh) from the panels (R, G, B
/// planes each), as rgb0 bytes.
const COMPOSE: &str = r#"
@group(0) @binding(1) var<storage, read> panels: array<f32>;
@group(0) @binding(2) var<storage, read_write> grid: array<u32>;
fn byte(v: f32) -> u32 { return u32(clamp(round(v), 0.0, 255.0)); }
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let gw = p.w * p.sw;
    let gh = p.h * ((p.sh + p.sw - 1u) / p.sw);
    if (g.x >= gw || g.y >= gh) { return; }
    let panel = (g.y / p.h) * p.sw + g.x / p.w;
    let n = p.w * p.h;
    let i = (g.y % p.h) * p.w + g.x % p.w;
    var c = vec3<f32>(0.0);
    if (panel < p.sh) {
        let o = panel * 3u * n;
        c = vec3<f32>(panels[o + i], panels[o + n + i], panels[o + 2u * n + i]);
    }
    grid[g.y * gw + g.x] = byte(c.x) | (byte(c.y) << 8u) | (byte(c.z) << 16u);
}
"#;

/// Camera samples (8 or 16 bit, packed in words; `b` > 0.5: 16 bit) of a
/// grey (`sh` 0), RGGB Bayer (1) or planar RGB (2) picture of width `sw`
/// into R, G, B planes and luma on the 0..255 scale (× `a`), averaged over
/// `k[0].x`² source pixels per colour (`k[0].y`: source height). Bayer at
/// full size (step 1): bilinear demosaic.
const RAW: &str = r#"
@group(0) @binding(1) var<storage, read> raw: array<u32>;
@group(0) @binding(2) var<storage, read_write> rgb: array<f32>;
@group(0) @binding(3) var<storage, read_write> luma: array<f32>;
fn smp(i: u32) -> f32 {
    if (p.b > 0.5) { return f32((raw[i / 2u] >> (16u * (i % 2u))) & 0xffffu); }
    return f32((raw[i / 4u] >> (8u * (i % 4u))) & 0xffu);
}
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= p.w || g.y >= p.h) { return; }
    let s = u32(p.k[0].x);
    let sh = u32(p.k[0].y);
    let m = p.sw * sh;
    var acc = vec3<f32>(0.0);
    var cnt = vec3<f32>(0.0);
    if (p.sh == 1u && s == 1u) {
        // Bilinear: the pixel's own colour, the cross (2 or 4) and the
        // diagonals (4) of the 3×3 neighbourhood.
        let w = i32(p.sw);
        let h = i32(sh);
        let x = i32(g.x);
        let y = i32(g.y);
        let xl = u32(refl(x - 1, w));
        let xr = u32(refl(x + 1, w));
        let yu = u32(refl(y - 1, h)) * p.sw;
        let yd = u32(refl(y + 1, h)) * p.sw;
        let yc = u32(y) * p.sw;
        let c = smp(yc + u32(x));
        let hor = 0.5 * (smp(yc + xl) + smp(yc + xr));
        let ver = 0.5 * (smp(yu + u32(x)) + smp(yd + u32(x)));
        let diag = 0.25 * (smp(yu + xl) + smp(yu + xr) + smp(yd + xl) + smp(yd + xr));
        let cross = 0.5 * (hor + ver);
        let px = g.x & 1u;
        let py = g.y & 1u;
        if (px == 0u && py == 0u) {
            acc = vec3<f32>(c, cross, diag);
        } else if (px == 1u && py == 1u) {
            acc = vec3<f32>(diag, cross, c);
        } else if (py == 0u) {
            acc = vec3<f32>(hor, c, ver);
        } else {
            acc = vec3<f32>(ver, c, hor);
        }
        cnt = vec3<f32>(1.0);
    } else {
        for (var dy = 0u; dy < s; dy++) {
            for (var dx = 0u; dx < s; dx++) {
                let x = g.x * s + dx;
                let y = g.y * s + dy;
                let j = y * p.sw + x;
                if (p.sh == 0u) {
                    acc += vec3<f32>(smp(j));
                    cnt += vec3<f32>(1.0);
                } else if (p.sh == 1u) {
                    let c = (x & 1u) + (y & 1u);
                    let v = smp(j);
                    if (c == 0u) { acc.x += v; cnt.x += 1.0; } else if (c == 1u) { acc.y += v; cnt.y += 1.0; } else { acc.z += v; cnt.z += 1.0; }
                } else {
                    acc += vec3<f32>(smp(j), smp(m + j), smp(2u * m + j));
                    cnt += vec3<f32>(1.0);
                }
            }
        }
    }
    let c = acc / max(cnt, vec3<f32>(1.0)) * p.a;
    let n = p.w * p.h;
    let i = g.y * p.w + g.x;
    rgb[i] = c.x;
    rgb[n + i] = c.y;
    rgb[2u * n + i] = c.z;
    luma[i] = 0.299 * c.x + 0.587 * c.y + 0.114 * c.z;
}
"#;

/// Affine resampling of planes (z: plane), bilinear, edges clamped:
/// output (x, y) is read at (k0 x + k1 y + k2, k3 x + k4 y + k5) (pixel
/// centres at whole numbers). Head stabilisation; the identity copies.
const WARP: &str = r#"
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= p.w || g.y >= p.h) { return; }
    let n = p.w * p.h;
    let o = g.z * n;
    let fx = f32(g.x);
    let fy = f32(g.y);
    let x = clamp(kw(0u) * fx + kw(1u) * fy + kw(2u), 0.0, f32(p.w - 1u));
    let y = clamp(kw(3u) * fx + kw(4u) * fy + kw(5u), 0.0, f32(p.h - 1u));
    let x0 = u32(floor(x));
    let y0 = u32(floor(y));
    let x1 = min(x0 + 1u, p.w - 1u);
    let y1 = min(y0 + 1u, p.h - 1u);
    let tx = x - f32(x0);
    let ty = y - f32(y0);
    let a = mix(src[o + y0 * p.w + x0], src[o + y0 * p.w + x1], tx);
    let b = mix(src[o + y1 * p.w + x0], src[o + y1 * p.w + x1], tx);
    dst[o + g.y * p.w + g.x] = mix(a, b, ty);
}
"#;

/// Skin (YCrCb thresholds, as `magnify::skin_mask`): 1 or 0, × the face
/// mask (all 1 unless the face tracker's skin is asked for).
const SKIN: &str = r#"
@group(0) @binding(1) var<storage, read> rgb: array<f32>;
@group(0) @binding(2) var<storage, read_write> m: array<f32>;
@group(0) @binding(3) var<storage, read> face: array<f32>;
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= p.w || g.y >= p.h) { return; }
    let n = p.w * p.h;
    let i = g.y * p.w + g.x;
    let r = rgb[i];
    let gg = rgb[n + i];
    let b = rgb[2u * n + i];
    let y = 0.299 * r + 0.587 * gg + 0.114 * b;
    let cr = (r - y) * 0.713 + 128.0;
    let cb = (b - y) * 0.564 + 128.0;
    m[i] = select(0.0, 1.0, cr > 135.0 && cr < 173.0 && cb > 77.0 && cb < 127.0 && y > 50.0) * face[i];
}
"#;

/// 5-tap erosion (sw = 0) or dilation (1) along x (sh = 0) or y (1).
const MORPH: &str = r#"
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= p.w || g.y >= p.h) { return; }
    let w = i32(p.w);
    let h = i32(p.h);
    var v = src[g.y * p.w + g.x];
    for (var t = -2; t <= 2; t++) {
        var j = 0;
        if (p.sh == 0u) { j = i32(g.y) * w + refl(i32(g.x) + t, w); } else { j = refl(i32(g.y) + t, h) * w + i32(g.x); }
        if (p.sw == 0u) { v = min(v, src[j]); } else { v = max(v, src[j]); }
    }
    dst[g.y * p.w + g.x] = v;
}
"#;

/// Colour panel `sh`: rgb + d · mask (R, G, B planes).
const CMIX: &str = r#"
@group(0) @binding(1) var<storage, read> rgb: array<f32>;
@group(0) @binding(2) var<storage, read> d: array<f32>;
@group(0) @binding(3) var<storage, read> mask: array<f32>;
@group(0) @binding(4) var<storage, read_write> panels: array<f32>;
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= p.w || g.y >= p.h) { return; }
    let n = p.w * p.h;
    let i = g.y * p.w + g.x;
    let o = p.sh * 3u * n;
    for (var c = 0u; c < 3u; c++) {
        panels[o + c * n + i] = rgb[c * n + i] + d[c * n + i] * mask[i];
    }
}
"#;

/// Motion panel `sh`: the band's magnified luma applied to the colours
/// (c + new − luma; the frame itself with band = luma).
const PANEL: &str = r#"
@group(0) @binding(1) var<storage, read> rgb: array<f32>;
@group(0) @binding(2) var<storage, read> luma: array<f32>;
@group(0) @binding(3) var<storage, read> band: array<f32>;
@group(0) @binding(4) var<storage, read_write> panels: array<f32>;
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    if (g.x >= p.w || g.y >= p.h) { return; }
    let n = p.w * p.h;
    let i = g.y * p.w + g.x;
    let o = p.sh * 3u * n;
    let dv = band[i] - luma[i];
    for (var c = 0u; c < 3u; c++) {
        panels[o + c * n + i] = rgb[c * n + i] + dv;
    }
}
"#;

/// The live grid (panels w×h, `sh` columns, `k[0].x` panels) as 16-bit
/// R, G, B planes (× `a`), two samples per word, rows of `sw` words (the
/// texture copy's alignment).
const GRID16: &str = r#"
@group(0) @binding(1) var<storage, read> panels: array<f32>;
@group(0) @binding(2) var<storage, read_write> out: array<u32>;
@compute @workgroup_size(16, 16) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
    let np = u32(p.k[0].x);
    let gw = p.w * p.sh;
    let gh = p.h * ((np + p.sh - 1u) / p.sh);
    if (g.x >= (gw + 1u) / 2u || g.y >= 3u * gh) { return; }
    let plane = g.y / gh;
    let y = g.y % gh;
    let n = p.w * p.h;
    var word = 0u;
    for (var t = 0u; t < 2u; t++) {
        let x = 2u * g.x + t;
        let panel = (y / p.h) * p.sh + x / p.w;
        if (x < gw && panel < np) {
            let v = panels[(panel * 3u + plane) * n + (y % p.h) * p.w + x % p.w];
            word |= u32(clamp(round(v * p.a), 0.0, 65535.0)) << (16u * t);
        }
    }
    out[g.y * p.sw + g.x] = word;
}
"#;

#[derive(Clone, Copy)]
enum K {
    Down,
    Up,
    Riesz,
    Step,
    Iir2,
    IirAdd,
    Blur,
    Out,
    Unpack,
    Compose,
    Raw,
    Skin,
    Morph,
    Cmix,
    Panel,
    Grid16,
    Warp,
}

const KERNELS: [(K, &str); 17] = [
    (K::Down, DOWN),
    (K::Up, UP),
    (K::Riesz, RIESZ),
    (K::Step, STEP),
    (K::Iir2, IIR2),
    (K::IirAdd, IIR_ADD),
    (K::Blur, BLUR),
    (K::Out, OUT),
    (K::Unpack, UNPACK),
    (K::Compose, COMPOSE),
    (K::Raw, RAW),
    (K::Skin, SKIN),
    (K::Morph, MORPH),
    (K::Cmix, CMIX),
    (K::Panel, PANEL),
    (K::Grid16, GRID16),
    (K::Warp, WARP),
];

fn kernel_index(k: K) -> usize {
    KERNELS.iter().position(|(x, _)| std::mem::discriminant(x) == std::mem::discriminant(&k)).unwrap()
}

/// Parameters of one dispatch (the `P` struct).
#[derive(Clone, Copy, Default)]
struct Params {
    w: u32,
    h: u32,
    sw: u32,
    sh: u32,
    a: f32,
    b: f32,
    k: [f32; 32],
}

impl Params {
    fn bytes(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(160);
        for x in [self.w, self.h, self.sw, self.sh] {
            v.extend(x.to_le_bytes());
        }
        for x in [self.a, self.b, 0.0, 0.0].iter().chain(&self.k) {
            v.extend(x.to_le_bytes());
        }
        v
    }
}

struct Op {
    kernel: usize,
    bind: wgpu::BindGroup,
    groups: [u32; 3],
    uniform: wgpu::Buffer,
    p: Params,
}

/// Buffers and the fixed list of dispatches of one method.
struct Graph {
    gpu: Arc<Gpu>,
    pipes: Vec<wgpu::ComputePipeline>,
    bufs: Vec<wgpu::Buffer>,
    ops: Vec<Op>,
    frame: wgpu::Buffer,
    first: bool,
    input: usize,
    outputs: Vec<usize>,
    staging: wgpu::Buffer,
    w: usize,
    h: usize,
    /// The face mask (w×h, multiplies the skin), made by the first colour
    /// method; all 1 until set.
    face: Option<usize>,
}

/// Gaussian weights, radius 3 sigma (as `magnify::blur`).
fn gauss(sigma: f32) -> (u32, [f32; 32]) {
    let r = (3.0 * sigma).ceil() as i32;
    let mut k = [0f32; 32];
    let sum: f32 = (-r..=r).map(|i| (-(i * i) as f32 / (2.0 * sigma * sigma)).exp()).sum();
    for i in -r..=r {
        k[(i + r) as usize] = (-(i * i) as f32 / (2.0 * sigma * sigma)).exp() / sum;
    }
    (r as u32, k)
}

/// Band-pass sections into the parameter block.
fn sos_params(b: &Band, fps: f64) -> (u32, [f32; 32]) {
    let sos = butter_band(2, b.lo, b.hi, fps);
    let mut k = [0f32; 32];
    for (q, s) in sos.iter().enumerate() {
        for (j, v) in s.iter().enumerate() {
            k[q * 5 + j] = *v as f32;
        }
    }
    (sos.len() as u32, k)
}

impl Graph {
    fn new(gpu: Arc<Gpu>, w: usize, h: usize) -> Graph {
        let d = gpu.device();
        let pipes = KERNELS
            .iter()
            .map(|(_, body)| {
                let module = d.create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("magnify"),
                    source: wgpu::ShaderSource::Wgsl(format!("{HEADER}{body}").into()),
                });
                d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("magnify"),
                    layout: None,
                    module: &module,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .collect();
        let frame = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame"),
            size: 16,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let staging = d.create_buffer(&wgpu::BufferDescriptor { label: None, size: 4, usage: wgpu::BufferUsages::MAP_READ, mapped_at_creation: false });
        Graph { gpu, pipes, bufs: Vec::new(), ops: Vec::new(), frame, first: true, input: 0, outputs: Vec::new(), staging, w, h, face: None }
    }

    /// A zeroed buffer of `n` floats.
    fn buf(&mut self, n: usize) -> usize {
        self.bufs.push(self.gpu.device().create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (n.max(1) * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        self.bufs.len() - 1
    }

    /// One dispatch over w×h (×planes) with buffers bound at 1, 2, ….
    fn op(&mut self, k: K, p: Params, bufs: &[usize], planes: u32) {
        let op = self.make_op(k, p, bufs, planes);
        self.ops.push(op);
    }

    fn make_op(&mut self, k: K, p: Params, bufs: &[usize], planes: u32) -> Op {
        let d = self.gpu.device();
        let ub = d.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 160,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.gpu.queue().write_buffer(&ub, 0, &p.bytes());
        let kernel = kernel_index(k);
        let mut entries = vec![wgpu::BindGroupEntry { binding: 0, resource: ub.as_entire_binding() }];
        for (i, &b) in bufs.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry { binding: i as u32 + 1, resource: self.bufs[b].as_entire_binding() });
        }
        if matches!(k, K::Step) {
            entries.push(wgpu::BindGroupEntry { binding: 7, resource: self.frame.as_entire_binding() });
        }
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor { label: None, layout: &self.pipes[kernel].get_bind_group_layout(0), entries: &entries });
        Op { kernel, bind, groups: [p.w.div_ceil(16), p.h.div_ceil(16), planes], uniform: ub, p }
    }

    /// Laplacian pyramid of the input: (levels, sizes); level LEVELS is
    /// the low-pass residual.
    fn laplacian(&mut self, src: usize) -> (Vec<usize>, Vec<(u32, u32)>) {
        let mut sizes = vec![(self.w as u32, self.h as u32)];
        for _ in 0..LEVELS {
            let (w, h) = *sizes.last().unwrap();
            sizes.push((w.div_ceil(2), h.div_ceil(2)));
        }
        let mut gs = vec![src];
        for l in 0..LEVELS {
            let (w, h) = sizes[l + 1];
            let b = self.buf((w * h) as usize);
            self.op(K::Down, Params { w, h, sw: sizes[l].0, sh: sizes[l].1, ..Default::default() }, &[gs[l], b], 1);
            gs.push(b);
        }
        let mut lap = Vec::new();
        for l in 0..LEVELS {
            let (w, h) = sizes[l];
            let b = self.buf((w * h) as usize);
            let (sw, sh) = sizes[l + 1];
            self.op(K::Up, Params { w, h, sw, sh, a: -1.0, b: 1.0, ..Default::default() }, &[gs[l + 1], gs[l], b], 1);
            lap.push(b);
        }
        lap.push(gs[LEVELS]);
        (lap, sizes)
    }

    /// Collapse levels (finest first) into a new full-size buffer.
    fn collapse(&mut self, levels: &[usize], sizes: &[(u32, u32)]) -> usize {
        let mut g = levels[LEVELS];
        for l in (0..LEVELS).rev() {
            let (w, h) = sizes[l];
            let b = self.buf((w * h) as usize);
            let (sw, sh) = sizes[l + 1];
            self.op(K::Up, Params { w, h, sw, sh, a: 1.0, b: 1.0, ..Default::default() }, &[g, levels[l], b], 1);
            g = b;
        }
        g
    }

    /// Separable blur of `planes` planes of `src` (w×h each) into a new buffer.
    fn blur(&mut self, src: usize, (w, h): (u32, u32), planes: u32, sigma: f32) -> usize {
        let n = (w * h) as usize * planes as usize;
        let (t, o) = (self.buf(n), self.buf(n));
        let (r, k) = gauss(sigma);
        self.op(K::Blur, Params { w, h, sw: r, sh: 0, k, ..Default::default() }, &[src, t], planes);
        self.op(K::Blur, Params { w, h, sw: r, sh: 1, k, ..Default::default() }, &[t, o], planes);
        o
    }

    fn finish(&mut self) {
        let n = self.w * self.h * 4 * self.outputs.len();
        self.staging = self.gpu.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some("out"),
            size: n.max(4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
    }

    /// One frame: luma in, one plane per output out.
    fn run(&mut self, luma: &Plane) -> Vec<Plane> {
        assert_eq!((luma.w, luma.h), (self.w, self.h), "frame size changed");
        let (d, q) = (self.gpu.device(), self.gpu.queue());
        let bytes: Vec<u8> = luma.d.iter().flat_map(|v| v.to_le_bytes()).collect();
        q.write_buffer(&self.bufs[self.input], 0, &bytes);
        q.write_buffer(&self.frame, 0, &[self.first as u32, 0, 0, 0].map(u32::to_le_bytes).concat());
        self.first = false;
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for op in &self.ops {
                pass.set_pipeline(&self.pipes[op.kernel]);
                pass.set_bind_group(0, &op.bind, &[]);
                pass.dispatch_workgroups(op.groups[0], op.groups[1], op.groups[2]);
            }
        }
        let n = (self.w * self.h * 4) as u64;
        for (i, &o) in self.outputs.iter().enumerate() {
            enc.copy_buffer_to_buffer(&self.bufs[o], 0, &self.staging, i as u64 * n, n);
        }
        let index = q.submit([enc.finish()]);
        self.staging.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        d.poll(wgpu::PollType::Wait { submission_index: Some(index), timeout: None }).expect("GPU");
        let out = {
            let data = self.staging.slice(..).get_mapped_range().expect("GPU readback");
            (0..self.outputs.len())
                .map(|i| {
                    let s = &data[i * n as usize..(i + 1) * n as usize];
                    Plane { w: self.w, h: self.h, d: s.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() }
                })
                .collect()
        };
        self.staging.unmap();
        out
    }
}

/// Dispatches of the phase-based method on a Laplacian pyramid; the
/// collapsed luma of every band.
fn phase_ops(g: &mut Graph, lap: &[usize], sizes: &[(u32, u32)], bands: &[Band], fps: f64) -> Vec<usize> {
    let lo = bands.iter().map(|b| b.lo).fold(f64::MAX, f64::min);
    let leak = (-2.0 * std::f64::consts::PI * lo / 10.0 / fps).exp() as f32;
    // Per band: the levels to collapse (finest and coarsest unchanged).
    let mut levels: Vec<Vec<usize>> = bands.iter().map(|_| lap.to_vec()).collect();
    for l in 1..LEVELS {
        let (w, h) = sizes[l];
        let n = (w * h) as usize;
        let (rr, prev, ph, amp, pcs) = (g.buf(2 * n), g.buf(3 * n), g.buf(2 * n), g.buf(n), g.buf(2 * n));
        let p = Params { w, h, ..Default::default() };
        g.op(K::Riesz, p, &[lap[l], rr], 1);
        g.op(K::Step, Params { a: leak, ..p }, &[lap[l], rr, prev, ph, amp, pcs], 1);
        let den = g.blur(amp, (w, h), 1, 2.0);
        for (bi, band) in bands.iter().enumerate() {
            let (ns, k) = sos_params(band, fps);
            let (z, cs) = (g.buf(2 * n * ns as usize * 2), g.buf(2 * n));
            g.op(K::Iir2, Params { sw: ns, k, ..p }, &[pcs, amp, z, cs], 1);
            let csb = g.blur(cs, (w, h), 2, 2.0);
            let o = g.buf(n);
            g.op(K::Out, Params { a: band.alpha, ..p }, &[lap[l], rr, den, csb, o], 1);
            levels[bi][l] = o;
        }
    }
    levels.iter().map(|lv| g.collapse(lv, sizes)).collect()
}

/// Dispatches of the linear method; the collapsed luma of every band.
fn linear_ops(g: &mut Graph, lap: &[usize], sizes: &[(u32, u32)], bands: &[Band], fps: f64) -> Vec<usize> {
    let mut outs = Vec::new();
    for band in bands {
        let (ns, k) = sos_params(band, fps);
        let mut levels = lap.to_vec();
        for (l, &wt) in LINEAR_WEIGHT.iter().enumerate() {
            if wt == 0.0 {
                continue;
            }
            let (w, h) = sizes[l];
            let n = (w * h) as usize;
            let (z, o) = (g.buf(n * ns as usize * 2), g.buf(n));
            g.op(K::IirAdd, Params { w, h, sw: ns, a: band.alpha * wt, b: 1.0, k, ..Default::default() }, &[lap[l], z, o], 1);
            levels[l] = o;
        }
        outs.push(g.collapse(&levels, sizes));
    }
    outs
}

/// Phase-based motion magnification of luma on the GPU, one output per band
/// (as [`crate::magnify::Phase`]).
pub struct Phase {
    graph: Graph,
}

impl Phase {
    pub fn band_count(&self) -> usize {
        self.graph.outputs.len()
    }

    pub fn new(gpu: Arc<Gpu>, bands: &[Band], fps: f64, w: usize, h: usize) -> Phase {
        let mut g = Graph::new(gpu, w, h);
        g.input = g.buf(w * h);
        let (lap, sizes) = g.laplacian(g.input);
        g.outputs = phase_ops(&mut g, &lap, &sizes, bands, fps);
        g.finish();
        Phase { graph: g }
    }

    pub fn process(&mut self, luma: &Plane) -> Vec<Plane> {
        self.graph.run(luma)
    }
}

/// Linear Eulerian magnification on the GPU (as [`crate::magnify::Linear`]).
pub struct Linear {
    graph: Graph,
}

impl Linear {
    pub fn band_count(&self) -> usize {
        self.graph.outputs.len()
    }

    pub fn new(gpu: Arc<Gpu>, bands: &[Band], fps: f64, w: usize, h: usize) -> Linear {
        let mut g = Graph::new(gpu, w, h);
        g.input = g.buf(w * h);
        let (lap, sizes) = g.laplacian(g.input);
        g.outputs = linear_ops(&mut g, &lap, &sizes, bands, fps);
        g.finish();
        Linear { graph: g }
    }

    pub fn process(&mut self, luma: &Plane) -> Vec<Plane> {
        self.graph.run(luma)
    }
}

/// A magnification method on the GPU.
#[derive(Clone, PartialEq, Debug)]
pub enum Method {
    Phase(Vec<Band>),
    Linear(Vec<Band>),
    /// Colour change on skin (as [`crate::magnify::Colour`]).
    Colour(Band),
}

impl Method {
    /// Panels it makes (one per band).
    pub fn panels(&self) -> usize {
        match self {
            Method::Phase(b) | Method::Linear(b) => b.len(),
            Method::Colour(_) => 1,
        }
    }
}

/// Levels of the colour pyramid (as `magnify::Colour`).
const COLOUR_LEVELS: usize = 4;

/// Dispatches of the colour method on the R, G, B planes `rgb`: the
/// magnified colour change (full size, 3 planes) and the skin mask.
fn colour_ops(g: &mut Graph, rgb: usize, band: &Band, fps: f64) -> (usize, usize) {
    let (w, h) = (g.w as u32, g.h as u32);
    let n = (w * h) as usize;
    let p = Params { w, h, ..Default::default() };
    let m0 = g.buf(n);
    let face = match g.face {
        Some(f) => f,
        None => {
            let f = g.buf(n);
            g.gpu.queue().write_buffer(&g.bufs[f], 0, &vec![1f32; n].iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
            g.face = Some(f);
            f
        }
    };
    g.op(K::Skin, p, &[rgb, m0, face], 1);
    // Opening: erosion, then dilation, each along x and y.
    let mut m = m0;
    for (op, dir) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
        let o = g.buf(n);
        g.op(K::Morph, Params { sw: op, sh: dir, ..p }, &[m, o], 1);
        m = o;
    }
    let mask = g.blur(m, (w, h), 1, 4.0);
    let mut sizes = vec![(w, h)];
    let mut levels = vec![rgb];
    for l in 0..COLOUR_LEVELS {
        let (sw, sh) = sizes[l];
        let (nw, nh) = (sw.div_ceil(2), sh.div_ceil(2));
        let b = g.buf(3 * (nw * nh) as usize);
        g.op(K::Down, Params { w: nw, h: nh, sw, sh, ..Default::default() }, &[levels[l], b], 3);
        sizes.push((nw, nh));
        levels.push(b);
    }
    let (ns, k) = sos_params(band, fps);
    let (sw, sh) = sizes[COLOUR_LEVELS];
    let (z, mut d) = (g.buf(3 * (sw * sh) as usize * ns as usize * 2), g.buf(3 * (sw * sh) as usize));
    g.op(K::IirAdd, Params { w: sw, h: sh, sw: ns, a: band.alpha, b: 0.0, k, ..Default::default() }, &[levels[COLOUR_LEVELS], z, d], 3);
    for l in (0..COLOUR_LEVELS).rev() {
        let (bw, bh) = sizes[l];
        let (sw, sh) = sizes[l + 1];
        let o = g.buf(3 * (bw * bh) as usize);
        g.op(K::Up, Params { w: bw, h: bh, sw, sh, a: 1.0, b: 0.0, ..Default::default() }, &[d, levels[l], o], 3);
        d = o;
    }
    (d, mask)
}

/// Every method's dispatches on R, G, B (`rgb`) and luma, and the panels
/// they fill (R, G, B planes each, in one buffer): the frame itself first
/// if `original`, then every band. Returns the buffer and the panel count.
fn panel_ops(g: &mut Graph, rgb: usize, luma: usize, methods: &[Method], fps: f64, original: bool) -> (usize, usize) {
    enum Src {
        Luma(usize),
        Colour(usize, usize),
    }
    let mut srcs = Vec::new();
    if original {
        srcs.push(Src::Luma(luma));
    }
    let pyramid = methods.iter().any(|m| !matches!(m, Method::Colour(_))).then(|| g.laplacian(luma));
    for m in methods {
        match m {
            Method::Phase(b) => {
                let (lap, sizes) = pyramid.clone().unwrap();
                srcs.extend(phase_ops(g, &lap, &sizes, b, fps).into_iter().map(Src::Luma));
            }
            Method::Linear(b) => {
                let (lap, sizes) = pyramid.clone().unwrap();
                srcs.extend(linear_ops(g, &lap, &sizes, b, fps).into_iter().map(Src::Luma));
            }
            Method::Colour(b) => {
                let (d, mask) = colour_ops(g, rgb, b, fps);
                srcs.push(Src::Colour(d, mask));
            }
        }
    }
    let (w, h) = (g.w as u32, g.h as u32);
    let panels = g.buf(3 * g.w * g.h * srcs.len().max(1));
    for (i, s) in srcs.iter().enumerate() {
        let p = Params { w, h, sh: i as u32, ..Default::default() };
        match *s {
            Src::Luma(b) => g.op(K::Panel, p, &[rgb, luma, b, panels], 1),
            Src::Colour(d, mask) => g.op(K::Cmix, p, &[rgb, d, mask, panels], 1),
        }
    }
    (panels, srcs.len())
}

/// Columns of a grid of `n` panels.
pub fn grid_cols(n: usize) -> usize {
    (n as f64).sqrt().ceil().max(1.0) as usize
}

/// Live motion and colour magnification on the window's GPU: the camera
/// samples go up, become R, G, B and luma (`step`: reduced; Bayer at step 1
/// demosaicked), every method's bands are magnified, and the grid of
/// panels is written as 16-bit RGB planes into a buffer that the live view
/// copies into its texture (`Live::show`); nothing comes back to the CPU.
pub struct Live {
    g: Graph,
    raw: usize,
    raw_bytes: usize,
    out: usize,
    grid: Op,
    /// Words per output row.
    stride: u32,
    /// The magnification factor the ops now carry (relative to the bands').
    gain: f32,
    pub panels: usize,
    /// Size of one panel and of the whole grid.
    pub panel_size: (u32, u32),
    pub size: (u32, u32),
    /// The two resampling ops (R, G, B and luma) of the head stabilisation
    /// and their matrix now.
    warps: [usize; 2],
    warp: [f32; 6],
}

/// The identity of [`Live::set_warp`].
pub const NO_WARP: [f32; 6] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];

impl Live {
    /// The source's shape must stay the same (a new `Live` otherwise).
    pub fn new(gpu: Arc<Gpu>, src: &Source, step: u32, methods: &[Method], original: bool, fps: f64) -> Live {
        let (w, h) = (src.width / step, src.height / step);
        let mut g = Graph::new(gpu, w as usize, h as usize);
        let n = (w * h) as usize;
        let rows = if src.kind == Kind::Rgb { 3 * src.height } else { src.height };
        let raw_bytes = (src.width * rows) as usize * if src.wide { 2 } else { 1 };
        let raw = g.buf(raw_bytes.div_ceil(4));
        let (rgb, luma) = (g.buf(3 * n), g.buf(n));
        let mut k = [0f32; 32];
        (k[0], k[1]) = (step as f32, src.height as f32);
        let p = Params { w, h, sw: src.width, sh: src.kind as u32, a: 255.0 / src.max, b: if src.wide { 1.0 } else { 0.0 }, k };
        g.op(K::Raw, p, &[raw, rgb, luma], 1);
        // Head stabilisation (identity unless set): resampled planes.
        let (rgb2, luma2) = (g.buf(3 * n), g.buf(n));
        let mut k = [0f32; 32];
        k[..6].copy_from_slice(&NO_WARP);
        let wp = Params { w, h, k, ..Default::default() };
        g.op(K::Warp, wp, &[rgb, rgb2], 3);
        g.op(K::Warp, wp, &[luma, luma2], 1);
        let warps = [g.ops.len() - 2, g.ops.len() - 1];
        let (rgb, luma) = (rgb2, luma2);
        let (panels, count) = panel_ops(&mut g, rgb, luma, methods, fps, original);
        let cols = grid_cols(count) as u32;
        let (gw, gh) = (w * cols, h * (count as u32).div_ceil(cols));
        let stride = (gw * 2).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT / 4;
        let out = g.buf((stride * 3 * gh) as usize);
        let mut k = [0f32; 32];
        k[0] = count as f32;
        let grid = g.make_op(K::Grid16, Params { w, h, sw: stride, sh: cols, a: 65535.0 / 255.0, k, ..Default::default() }, &[panels, out], 1);
        let grid = Op { groups: [gw.div_ceil(2).div_ceil(16), (3 * gh).div_ceil(16), 1], ..grid };
        Live { g, raw, raw_bytes, out, grid, stride, gain: 1.0, panels: count, panel_size: (w, h), size: (gw, gh), warps, warp: NO_WARP }
    }

    /// The head stabilisation's matrix now: an output pixel reads the
    /// panel picture at `(k0 x + k1 y + k2, k3 x + k4 y + k5)`.
    pub fn warp(&self) -> [f32; 6] {
        self.warp
    }

    /// Magnification × the bands' own factors (the filters keep their state).
    pub fn set_gain(&mut self, gain: f32) {
        if gain == self.gain || gain <= 0.0 {
            return;
        }
        let f = gain / self.gain;
        let q = self.g.gpu.queue();
        let (out, add) = (kernel_index(K::Out), kernel_index(K::IirAdd));
        for op in self.g.ops.iter_mut().filter(|o| o.kernel == out || o.kernel == add) {
            op.p.a *= f;
            q.write_buffer(&op.uniform, 0, &op.p.bytes());
        }
        self.gain = gain;
    }

    /// Head stabilisation: every panel pixel (x, y) is read from the
    /// picture at (m0 x + m1 y + m2, m3 x + m4 y + m5), panel pixels.
    pub fn set_warp(&mut self, m: [f32; 6]) {
        if m == self.warp {
            return;
        }
        let q = self.g.gpu.queue();
        for &i in &self.warps {
            let op = &mut self.g.ops[i];
            op.p.k[..6].copy_from_slice(&m);
            q.write_buffer(&op.uniform, 0, &op.p.bytes());
        }
        self.warp = m;
    }

    /// The face mask for the colour methods' skin (panel size, 0..1);
    /// `None`: all 1 (the colour thresholds alone).
    pub fn set_face(&mut self, mask: Option<&[f32]>) {
        let Some(f) = self.g.face else { return };
        let n = self.g.w * self.g.h;
        let ones;
        let m = match mask {
            Some(m) if m.len() == n => m,
            _ => {
                ones = vec![1f32; n];
                &ones
            }
        };
        let bytes: Vec<u8> = m.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.g.gpu.queue().write_buffer(&self.g.bufs[f], 0, &bytes);
    }

    /// One picture: magnified into the output buffer (see [`Live::show`]).
    /// Queued on the GPU, no waiting; returns the submission.
    pub fn process(&mut self, src: &Source) -> wgpu::SubmissionIndex {
        let g = &mut self.g;
        let (d, q) = (g.gpu.device(), g.gpu.queue());
        let data = &src.data[..self.raw_bytes.min(src.data.len())];
        let cut = data.len() & !3;
        q.write_buffer(&g.bufs[self.raw], 0, &data[..cut]);
        if cut < data.len() {
            let mut tail = [0u8; 4];
            tail[..data.len() - cut].copy_from_slice(&data[cut..]);
            q.write_buffer(&g.bufs[self.raw], cut as u64, &tail);
        }
        q.write_buffer(&g.frame, 0, &[g.first as u32, 0, 0, 0].map(u32::to_le_bytes).concat());
        g.first = false;
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            for op in g.ops.iter().chain([&self.grid]) {
                pass.set_pipeline(&g.pipes[op.kernel]);
                pass.set_bind_group(0, &op.bind, &[]);
                pass.dispatch_workgroups(op.groups[0], op.groups[1], op.groups[2]);
            }
        }
        q.submit([enc.finish()])
    }

    /// The latest output into `target` (R16Uint, `size.0` × 3·`size.1`):
    /// one queued copy, after every picture processed so far.
    pub fn show(&self, target: &wgpu::Texture) {
        let g = &self.g;
        let (w, h) = self.size;
        let mut enc = g.gpu.device().create_command_encoder(&Default::default());
        enc.copy_buffer_to_texture(
            wgpu::TexelCopyBufferInfo {
                buffer: &g.bufs[self.out],
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(self.stride * 4), rows_per_image: Some(3 * h) },
            },
            wgpu::TexelCopyTextureInfo { texture: target, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::Extent3d { width: w, height: 3 * h, depth_or_array_layers: 1 },
        );
        g.gpu.queue().submit([enc.finish()]);
    }
}

/// Frames in flight in the GPU export.
const EXPORT_SLOTS: usize = 3;

/// The whole export frame on the GPU: the decoder's 16-bit RGB goes up,
/// the luma, one shared Laplacian pyramid, every method's bands, the
/// colours and the grid are computed there, and the grid comes back as rgb0
/// bytes for the encoder. Frames are pipelined (`submit` / `take`).
pub struct Export {
    g: Graph,
    raw: usize,
    grid: usize,
    compose: Op,
    slots: Vec<wgpu::Buffer>,
    /// Slot and submission of frames in flight; `None` slot: warm-up frame
    /// (no grid read back).
    pending: std::collections::VecDeque<(Option<usize>, wgpu::SubmissionIndex)>,
    next: usize,
    out: Vec<u8>,
    panels: usize,
    cols: usize,
}

impl Export {
    /// Grid of `cols` columns: the frame and then every band (`w`×`h` panels).
    pub fn new(gpu: Arc<Gpu>, methods: &[Method], fps: f64, w: usize, h: usize, cols: usize) -> Export {
        let mut g = Graph::new(gpu, w, h);
        let n = w * h;
        let raw = g.buf((3 * n).div_ceil(2));
        let (rgb, luma) = (g.buf(3 * n), g.buf(n));
        let p = Params { w: w as u32, h: h as u32, ..Default::default() };
        g.op(K::Unpack, p, &[raw, rgb, luma], 1);
        let (panel_buf, panels) = panel_ops(&mut g, rgb, luma, methods, fps, true);
        let rows = panels.div_ceil(cols);
        let grid = g.buf(cols * w * rows * h);
        let compose = g.make_op(K::Compose, Params { w: w as u32, h: h as u32, sw: cols as u32, sh: panels as u32, ..Default::default() }, &[panel_buf, grid], 1);
        let compose = Op { groups: [((cols * w) as u32).div_ceil(16), ((rows * h) as u32).div_ceil(16), 1], ..compose };
        let size = (cols * w * rows * h * 4) as u64;
        let slots = (0..EXPORT_SLOTS)
            .map(|_| {
                g.gpu.device().create_buffer(&wgpu::BufferDescriptor {
                    label: Some("grid"),
                    size,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
            .collect();
        Export { g, raw, grid, compose, slots, pending: Default::default(), next: 0, out: Vec::new(), panels, cols }
    }

    pub fn grid_size(&self) -> (usize, usize) {
        (self.cols * self.g.w, self.panels.div_ceil(self.cols) * self.g.h)
    }

    /// All slots busy: `take` before the next `submit`.
    pub fn full(&self) -> bool {
        self.pending.len() >= EXPORT_SLOTS
    }

    /// Frames in flight.
    pub fn pending(&self) -> usize {
        self.pending.len()
    }

    /// One decoded frame (rgb48le); `keep`: its grid is wanted (not warm-up).
    pub fn submit(&mut self, rgb48: &[u8], keep: bool) {
        let g = &mut self.g;
        let (d, q) = (g.gpu.device().clone(), g.gpu.queue().clone());
        let mut bytes = rgb48.to_vec();
        bytes.resize(bytes.len().next_multiple_of(4), 0);
        q.write_buffer(&g.bufs[self.raw], 0, &bytes);
        q.write_buffer(&g.frame, 0, &[g.first as u32, 0, 0, 0].map(u32::to_le_bytes).concat());
        g.first = false;
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_compute_pass(&Default::default());
            let compose = keep.then_some(&self.compose);
            for op in g.ops.iter().chain(compose) {
                pass.set_pipeline(&g.pipes[op.kernel]);
                pass.set_bind_group(0, &op.bind, &[]);
                pass.dispatch_workgroups(op.groups[0], op.groups[1], op.groups[2]);
            }
        }
        let slot = keep.then_some(self.next);
        if keep {
            let buf = &self.slots[self.next];
            enc.copy_buffer_to_buffer(&g.bufs[self.grid], 0, buf, 0, buf.size());
            self.next = (self.next + 1) % EXPORT_SLOTS;
        }
        let index = q.submit([enc.finish()]);
        if let Some(s) = slot {
            self.slots[s].slice(..).map_async(wgpu::MapMode::Read, |_| {});
        }
        self.pending.push_back((slot, index));
    }

    /// The oldest frame's grid (rgb0), waiting for the GPU; `Some(None)` for
    /// a warm-up frame, `None` when nothing is in flight.
    pub fn take(&mut self) -> Option<Option<&[u8]>> {
        let (slot, index) = self.pending.pop_front()?;
        let d = self.g.gpu.device();
        d.poll(wgpu::PollType::Wait { submission_index: Some(index), timeout: None }).expect("GPU");
        let Some(s) = slot else { return Some(None) };
        let buf = &self.slots[s];
        self.out.clear();
        self.out.extend_from_slice(&buf.slice(..).get_mapped_range().expect("GPU readback"));
        buf.unmap();
        Some(Some(&self.out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::magnify;

    /// A textured pattern that moves a little (sub-pixel) frame by frame.
    fn frame(w: usize, h: usize, t: usize) -> Plane {
        let dx = 0.6 * (t as f32 * 0.9).sin();
        let d = (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f32 + dx, (i / w) as f32);
                128.0 + 60.0 * (x * 0.31).sin() * (y * 0.23).cos() + 30.0 * ((x + y) * 0.11).sin()
            })
            .collect();
        Plane { w, h, d }
    }

    fn max_diff(a: &[Plane], b: &[Plane]) -> f32 {
        a.iter().zip(b).flat_map(|(a, b)| a.d.iter().zip(&b.d).map(|(x, y)| (x - y).abs())).fold(0.0, f32::max)
    }

    fn gpu() -> Option<Arc<Gpu>> {
        Gpu::headless().ok()
    }

    /// A live target texture that can be read back, and its samples.
    fn live_run(g: &Arc<Gpu>, live: &mut Live, src: &Source) -> Vec<u16> {
        let (w, h) = live.size;
        let tex = g.device().create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: w, height: 3 * h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R16Uint,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        live.process(src);
        live.show(&tex);
        let row = (w * 2).div_ceil(256) * 256;
        let buf = g.device().create_buffer(&wgpu::BufferDescriptor { label: None, size: (row * 3 * h) as u64, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = g.device().create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo { texture: &tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: Some(3 * h) } },
            tex.size(),
        );
        let index = g.queue().submit([enc.finish()]);
        buf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        g.device().poll(wgpu::PollType::Wait { submission_index: Some(index), timeout: None }).unwrap();
        let data = buf.slice(..).get_mapped_range().unwrap();
        (0..3 * h as usize).flat_map(|y| (0..w as usize).map(move |x| (y, x))).map(|(y, x)| {
            let i = y * row as usize + 2 * x;
            u16::from_le_bytes([data[i], data[i + 1]])
        }).collect()
    }

    #[test]
    fn gpu_live_bayer_colours() {
        let Some(g) = gpu() else { return };
        let (w, h) = (64u32, 48u32);
        let data: Vec<u8> = (0..w * h)
            .flat_map(|i| {
                let (x, y) = (i % w, i / w);
                let v: u16 = match (x % 2, y % 2) { (0, 0) => 1000, (1, 1) => 3000, _ => 2000 };
                v.to_le_bytes()
            })
            .collect();
        let src = Source { width: w, height: h, kind: Kind::Bayer, max: 4095.0, wide: true, data: data.into() };
        let mut live = Live::new(g.clone(), &src, 2, &[Method::Linear(vec![Band { lo: 0.8, hi: 1.5, alpha: 0.0 }])], false, 25.0);
        assert_eq!(live.size, (32, 24));
        let out = live_run(&g, &mut live, &src);
        let n = 32 * 24;
        for (c, v) in [1000.0, 2000.0, 3000.0].iter().enumerate() {
            let want = v / 4095.0 * 65535.0;
            let worst = out[c * n..(c + 1) * n].iter().map(|&s| (s as f32 - want).abs()).fold(0.0, f32::max);
            assert!(worst <= 2.0, "channel {c}: off by {worst}");
        }
    }

    #[test]
    fn gpu_live_bayer_full_size() {
        let Some(g) = gpu() else { return };
        let (w, h) = (40u32, 30u32);
        let data: Vec<u8> = (0..w * h)
            .flat_map(|i| {
                let v: u16 = match ((i % w) % 2, (i / w) % 2) { (0, 0) => 1000, (1, 1) => 3000, _ => 2000 };
                v.to_le_bytes()
            })
            .collect();
        let src = Source { width: w, height: h, kind: Kind::Bayer, max: 4095.0, wide: true, data: data.into() };
        // The original panel and a linear band without magnification.
        let mut live = Live::new(g.clone(), &src, 1, &[Method::Linear(vec![Band { lo: 0.8, hi: 1.5, alpha: 0.0 }])], true, 25.0);
        assert_eq!((live.panel_size, live.size, live.panels), ((40, 30), (80, 30), 2));
        let out = live_run(&g, &mut live, &src);
        for (c, v) in [1000.0, 2000.0, 3000.0].iter().enumerate() {
            let want = v / 4095.0 * 65535.0;
            let worst = out[c * 80 * 30..(c + 1) * 80 * 30].iter().map(|&s| (s as f32 - want).abs()).fold(0.0, f32::max);
            assert!(worst <= 2.0, "channel {c}: off by {worst}");
        }
    }

    #[test]
    fn gpu_colour_matches_cpu() {
        let Some(g) = gpu() else { return };
        let (w, h) = (64, 48);
        let band = Band { lo: 0.8, hi: 1.5, alpha: 80.0 };
        let mut cpu = magnify::Colour::new(band, 25.0);
        let mut ex = Export::new(g, &[Method::Colour(band)], 25.0, w, h, 2);
        assert_eq!(ex.grid_size(), (2 * w, h));
        let (mut worst, mut sum, mut n, mut moved) = (0i32, 0i64, 0i64, 0f32);
        for t in 0..60 {
            // Skin on the left (pulsing), grey on the right, some texture.
            let pulse = 3.0 * (2.0 * std::f32::consts::PI * 1.2 * t as f32 / 25.0).sin();
            let px: Vec<[f32; 3]> = (0..w * h)
                .map(|i| {
                    let (x, y) = (i % w, i / w);
                    let tex = 6.0 * ((x as f32 * 0.4).sin() + (y as f32 * 0.3).cos());
                    if x < w / 2 { [200.0 + pulse + tex, 150.0 + tex, 120.0 + tex] } else { [100.0 + tex; 3] }
                })
                .collect();
            let raw: Vec<u8> = px.iter().flat_map(|c| c.map(|v| ((v * 257.0).round() as u16).to_le_bytes())).flatten().collect();
            let px: Vec<[f32; 3]> = raw.chunks_exact(6).map(|c| std::array::from_fn(|k| u16::from_le_bytes([c[2 * k], c[2 * k + 1]]) as f32 / 257.0)).collect();
            let planes: Vec<Plane> = (0..3).map(|k| Plane { w, h, d: px.iter().map(|c| c[k]).collect() }).collect();
            let want = cpu.process(&planes);
            ex.submit(&raw, true);
            let grid = ex.take().unwrap().unwrap().to_vec();
            for y in 0..h {
                for x in 0..w {
                    let i = y * w + x;
                    let got = &grid[(y * 2 * w + w + x) * 4..][..3];
                    for k in 0..3 {
                        let d = (got[k] as i32 - want[k].d[i].round().clamp(0.0, 255.0) as i32).abs();
                        (worst, sum, n) = (worst.max(d), sum + d as i64, n + 1);
                        if t > 30 {
                            moved = moved.max((want[k].d[i] - planes[k].d[i]).abs());
                        }
                    }
                }
            }
        }
        assert!(moved > 20.0, "the colour change is magnified ({moved})");
        assert!(worst <= 2 && (sum as f64 / n as f64) < 0.1, "GPU vs CPU colour: max {worst}, mean {}", sum as f64 / n as f64);
    }

    /// Head stabilisation's resampling: a whole-pixel shift reads exactly
    /// the shifted picture, edges clamped.
    #[test]
    fn gpu_live_warp_shifts() {
        let Some(g) = gpu() else { return };
        let (w, h) = (40usize, 30usize);
        let data: Vec<u8> = (0..w * h).map(|i| ((i % w) * 5 + (i / w) * 3) as u8).collect();
        let src = Source { width: w as u32, height: h as u32, kind: Kind::Gray, max: 255.0, wide: false, data: data.clone().into() };
        let mut live = Live::new(g.clone(), &src, 1, &[Method::Linear(vec![Band { lo: 0.8, hi: 1.5, alpha: 0.0 }])], false, 25.0);
        live.set_warp([1.0, 0.0, 3.0, 0.0, 1.0, -2.0]);
        let out = live_run(&g, &mut live, &src);
        for y in 0..h {
            for x in 0..w {
                let (sx, sy) = ((x + 3).min(w - 1), (y as i64 - 2).max(0) as usize);
                let want = data[sy * w + sx] as f32 * 257.0;
                assert!((out[y * w + x] as f32 - want).abs() <= 2.0, "({x}, {y}): {} vs {want}", out[y * w + x]);
            }
        }
    }

    /// The face mask limits the colour change: skin outside it is left
    /// as it is, skin inside is magnified.
    #[test]
    fn gpu_live_face_mask() {
        let Some(g) = gpu() else { return };
        let (w, h) = (96usize, 64usize);
        let blank = Source { width: w as u32, height: h as u32, kind: Kind::Rgb, max: 255.0, wide: false, data: vec![0u8; 3 * w * h].into() };
        let mut live = Live::new(g.clone(), &blank, 1, &[Method::Colour(Band { lo: 0.8, hi: 1.5, alpha: 80.0 })], true, 25.0);
        assert_eq!(live.size, (2 * w as u32, h as u32));
        // The mask: the top half.
        live.set_face(Some(&(0..w * h).map(|i| if i / w < h / 2 { 1.0 } else { 0.0 }).collect::<Vec<f32>>()));
        let (mut inside, mut outside) = (0f32, 0f32);
        for t in 0..75 {
            // Skin everywhere, pulsing, with some texture.
            let pulse = 4.0 * (2.0 * std::f32::consts::PI * 1.2 * t as f32 / 25.0).sin();
            let mut raw = vec![0u8; 3 * w * h];
            for i in 0..w * h {
                let tex = 6.0 * ((i % w) as f32 * 0.4).sin();
                for (c, v) in [200.0 + pulse, 150.0, 120.0].iter().enumerate() {
                    raw[c * w * h + i] = (v + tex).round() as u8;
                }
            }
            let src = Source { width: w as u32, height: h as u32, kind: Kind::Rgb, max: 255.0, wide: false, data: raw.into() };
            let out = live_run(&g, &mut live, &src);
            if t < 50 {
                continue;
            }
            let gw = 2 * w;
            for y in 0..h {
                for x in 8..w - 8 {
                    let d = (out[y * gw + w + x] as f32 - out[y * gw + x] as f32).abs() / 257.0;
                    if y < h / 2 - 14 {
                        inside = inside.max(d);
                    } else if y > h / 2 + 14 {
                        outside = outside.max(d);
                    }
                }
            }
        }
        assert!(inside > 5.0 && outside < 0.01, "inside {inside}, outside {outside}");
    }

    #[test]
    fn gpu_live_matches_linear() {
        let Some(g) = gpu() else { return };
        let (w, h) = (97, 61);
        let band = Band { lo: 0.8, hi: 1.5, alpha: 25.0 };
        let mut lin = Linear::new(g.clone(), &[band], 25.0, w, h);
        let mut live = Live::new(g.clone(), &Source { width: w as u32, height: h as u32, kind: Kind::Gray, max: 255.0, wide: false, data: vec![0u8; w * h].into() }, 1, &[Method::Linear(vec![band])], false, 25.0);
        let mut worst = 0f32;
        for t in 0..20 {
            let f = frame(w, h, t);
            let bytes: Vec<u8> = f.d.iter().map(|v| v.round() as u8).collect();
            let rounded = Plane { w, h, d: bytes.iter().map(|&b| b as f32).collect() };
            let want = &lin.process(&rounded)[0];
            let src = Source { width: w as u32, height: h as u32, kind: Kind::Gray, max: 255.0, wide: false, data: bytes.into() };
            let out = live_run(&g, &mut live, &src);
            for c in 0..3 {
                for (i, &s) in out[c * w * h..(c + 1) * w * h].iter().enumerate() {
                    worst = worst.max((s as f32 / 257.0 - want.d[i].clamp(0.0, 255.0)).abs());
                }
            }
        }
        assert!(worst < 0.02, "live vs linear: {worst}");
    }

    #[test]
    fn gpu_phase_matches_cpu() {
        let Some(g) = gpu() else { return };
        let (w, h) = (97, 61);
        let bands = [Band { lo: 0.8, hi: 1.5, alpha: 30.0 }, Band { lo: 3.0, hi: 5.0, alpha: 20.0 }];
        let mut cpu = magnify::Phase::new(&bands, 25.0);
        let mut gp = Phase::new(g, &bands, 25.0, w, h);
        // The phase method is ill-conditioned at isolated weakly textured
        // pixels: the CPU itself differs there by up to ~15 levels with
        // 1e-4 of input noise (see `phase_sensitivity`). So: the mean
        // difference and the share of pixels off by more than one level.
        let (mut sum, mut off, mut n) = (0f64, 0usize, 0usize);
        for t in 0..60 {
            let f = frame(w, h, t);
            for (a, b) in cpu.process(&f).iter().zip(&gp.process(&f)) {
                for (x, y) in a.d.iter().zip(&b.d) {
                    let d = (x - y).abs();
                    sum += d as f64;
                    off += (d > 1.0) as usize;
                    n += 1;
                }
            }
        }
        let (mean, share) = (sum / n as f64, off as f64 / n as f64);
        // CPU against itself with 1e-4 of noise: mean 0.027, share 0.0061;
        // GPU against CPU: 0.032 and 0.0079 (2026-11-28). Allow about twice.
        assert!(mean < 0.06 && share < 0.015, "mean difference {mean:.4}, share over 1 level {share:.5}");
    }

    /// How sensitive the CPU method itself is: the same frames with 1e-4
    /// of noise (`--ignored --nocapture`).
    #[test]
    #[ignore]
    fn phase_sensitivity() {
        let (w, h) = (97, 61);
        let bands = [Band { lo: 0.8, hi: 1.5, alpha: 30.0 }, Band { lo: 3.0, hi: 5.0, alpha: 20.0 }];
        let mut a = magnify::Phase::new(&bands, 25.0);
        let mut b = magnify::Phase::new(&bands, 25.0);
        let (mut sum, mut off, mut n) = (0f64, 0usize, 0usize);
        for t in 0..60 {
            let f = frame(w, h, t);
            let mut g = f.clone();
            g.d.iter_mut().enumerate().for_each(|(i, v)| *v += 1e-4 * ((i * 7919 + t) % 13) as f32 / 13.0);
            let (x, y) = (a.process(&f), b.process(&g));
            for (p, q) in x.iter().zip(&y) {
                for (u, v) in p.d.iter().zip(&q.d) {
                    let d = (u - v).abs();
                    sum += d as f64;
                    off += (d > 1.0) as usize;
                    n += 1;
                }
            }
        }
        eprintln!("CPU vs CPU + 1e-4: mean {:.4}, share over 1 level {:.5}", sum / n as f64, off as f64 / n as f64);
    }

    #[test]
    fn gpu_linear_matches_cpu() {
        let Some(g) = gpu() else { return };
        let (w, h) = (97, 61);
        let bands = [Band { lo: 0.8, hi: 1.5, alpha: 25.0 }, Band { lo: 0.15, hi: 0.5, alpha: 15.0 }];
        let mut cpu = magnify::Linear::new(&bands, 25.0);
        let mut gp = Linear::new(g, &bands, 25.0, w, h);
        let mut worst = 0f32;
        for t in 0..60 {
            let f = frame(w, h, t);
            worst = worst.max(max_diff(&cpu.process(&f), &gp.process(&f)));
        }
        assert!(worst < 0.01, "max difference {worst}");
    }

    /// The whole-frame export grid equals the per-method path: the frame,
    /// then per band the colours with the magnified luma change.
    #[test]
    fn gpu_export_grid_matches_per_method_path() {
        let Some(g) = gpu() else { return };
        let (w, h) = (64, 40);
        let bands = vec![Band { lo: 0.8, hi: 1.5, alpha: 30.0 }, Band { lo: 3.0, hi: 5.0, alpha: 20.0 }];
        let mut reference = Phase::new(g.clone(), &bands, 25.0, w, h);
        let mut ex = Export::new(g, &[Method::Phase(bands)], 25.0, w, h, 2);
        assert_eq!(ex.grid_size(), (2 * w, 2 * h));
        // The luma is computed on the GPU here, on the CPU in the reference:
        // rounding differences, amplified at a few pixels by the phase
        // method (see `gpu_phase_matches_cpu`).
        let (mut off, mut n) = (0usize, 0usize);
        for t in 0..20 {
            // An RGB frame: luma pattern, colours offset.
            let y = frame(w, h, t);
            let rgb: Vec<[f32; 3]> = y.d.iter().map(|&v| [v * 0.9 + 10.0, v, v * 0.8 + 20.0]).collect();
            let raw: Vec<u8> = rgb.iter().flat_map(|c| c.map(|v| ((v * 257.0).round() as u16).to_le_bytes())).flatten().collect();
            // Reference: luma as the GPU unpacks it, per-method magnification.
            let px: Vec<[f32; 3]> = raw.chunks_exact(6).map(|c| std::array::from_fn(|k| u16::from_le_bytes([c[2 * k], c[2 * k + 1]]) as f32 / 257.0)).collect();
            let luma = Plane { w, h, d: px.iter().map(|c| 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]).collect() };
            let mags = reference.process(&luma);
            ex.submit(&raw, true);
            let grid = ex.take().unwrap().unwrap().to_vec();
            for gy in 0..2 * h {
                for gx in 0..2 * w {
                    let (panel, i) = ((gy / h) * 2 + gx / w, (gy % h) * w + gx % w);
                    let want: [f32; 3] = match panel {
                        0 => px[i],
                        1 | 2 => std::array::from_fn(|k| px[i][k] + mags[panel - 1].d[i] - luma.d[i]),
                        _ => [0.0; 3],
                    };
                    let got = &grid[(gy * 2 * w + gx) * 4..][..3];
                    for k in 0..3 {
                        let d = (got[k] as i32 - want[k].round().clamp(0.0, 255.0) as i32).abs();
                        // The frame itself and the empty panel exactly.
                        assert!(panel == 1 || panel == 2 || d == 0, "frame {t}, panel {panel}: {d}");
                        off += (d > 1) as usize;
                        n += 1;
                    }
                }
            }
        }
        assert!((off as f64) < n as f64 * 0.01, "{off} of {n} bytes off by more than 1");
    }

    /// Live magnification speed on a 1072×1074 BayerRG12 frame (`--ignored`).
    #[test]
    #[ignore]
    fn gpu_live_speed() {
        let Some(g) = gpu() else { return };
        let (w, h) = (1072u32, 1074u32);
        let data: Vec<u8> = (0..w * h).flat_map(|i| ((i * 7919 % 4096) as u16).to_le_bytes()).collect();
        let src = Source { width: w, height: h, kind: Kind::Bayer, max: 4095.0, wide: true, data: data.into() };
        let b = |lo, hi| Band { lo, hi, alpha: 30.0 };
        let one = vec![Method::Phase(vec![b(0.8, 1.5)])];
        let all = vec![
            Method::Phase(vec![b(0.8, 1.5), b(0.15, 0.5), b(3.0, 5.0), b(5.0, 8.0), b(8.0, 12.0)]),
            Method::Linear(vec![b(0.8, 1.5), b(0.15, 0.5)]),
            Method::Colour(b(0.8, 1.5)),
        ];
        let linear = vec![Method::Linear(vec![b(0.8, 1.5)])];
        let colour = vec![Method::Colour(b(0.8, 1.5))];
        for (name, m) in [("phase 1 band", &one), ("linear 1 band", &linear), ("colour", &colour), ("all 8 bands", &all)] {
            for step in [1, 2] {
                let mut live = Live::new(g.clone(), &src, step, m, true, 120.0);
                let i = live.process(&src);
                g.device().poll(wgpu::PollType::Wait { submission_index: Some(i), timeout: None }).unwrap();
                let t = std::time::Instant::now();
                let n = 120;
                let mut last = None;
                for _ in 0..n {
                    last = Some(live.process(&src));
                }
                g.device().poll(wgpu::PollType::Wait { submission_index: last, timeout: None }).unwrap();
                eprintln!("{name}, step {step} ({}×{}): {:.0} fps", live.panel_size.0, live.panel_size.1, n as f64 / t.elapsed().as_secs_f64());
            }
        }
    }

    /// Time per kernel of a live graph at 1072×1074 (`--ignored`).
    #[test]
    #[ignore]
    fn gpu_live_profile() {
        let Some(g) = gpu() else { return };
        let (w, h) = (1072u32, 1074u32);
        let data: Vec<u8> = (0..w * h).flat_map(|i| ((i * 7919 % 4096) as u16).to_le_bytes()).collect();
        let src = Source { width: w, height: h, kind: Kind::Bayer, max: 4095.0, wide: true, data: data.into() };
        let b = Band { lo: 0.8, hi: 1.5, alpha: 30.0 };
        for (name, m) in [("phase", Method::Phase(vec![b])), ("colour", Method::Colour(b))] {
            let mut live = Live::new(g.clone(), &src, 1, &[m], true, 120.0);
            live.process(&src);
            let mut per: std::collections::BTreeMap<String, f64> = Default::default();
            let names = ["Down", "Up", "Riesz", "Step", "Iir2", "IirAdd", "Blur", "Out", "Unpack", "Compose", "Raw", "Skin", "Morph", "Cmix", "Panel", "Grid16"];
            let ops: Vec<&Op> = live.g.ops.iter().chain([&live.grid]).collect();
            for op in ops {
                let t = std::time::Instant::now();
                let mut enc = g.device().create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    for _ in 0..20 {
                        pass.set_pipeline(&live.g.pipes[op.kernel]);
                        pass.set_bind_group(0, &op.bind, &[]);
                        pass.dispatch_workgroups(op.groups[0], op.groups[1], op.groups[2]);
                    }
                }
                let i = g.queue().submit([enc.finish()]);
                g.device().poll(wgpu::PollType::Wait { submission_index: Some(i), timeout: None }).unwrap();
                *per.entry(names[op.kernel].to_string()).or_default() += t.elapsed().as_secs_f64() / 20.0 * 1000.0;
            }
            let total: f64 = per.values().sum();
            eprintln!("{name}: {total:.2} ms: {}", per.iter().map(|(k, v)| format!("{k} {v:.2}")).collect::<Vec<_>>().join(", "));
        }
    }

    /// Time of single kernels on the level-1 size of 1072×1074 (`--ignored`).
    #[test]
    #[ignore]
    fn gpu_kernel_times() {
        let Some(gp) = gpu() else { return };
        let (w, h) = (536u32, 537u32);
        let n = (w * h) as usize;
        let time = |name: &str, build: &dyn Fn(&mut Graph)| {
            let mut g = Graph::new(gp.clone(), w as usize, h as usize);
            for _ in 0..50 {
                build(&mut g);
            }
            let (d, q) = (g.gpu.device().clone(), g.gpu.queue().clone());
            let run = |g: &Graph| {
                let mut enc = d.create_command_encoder(&Default::default());
                {
                    let mut pass = enc.begin_compute_pass(&Default::default());
                    for op in &g.ops {
                        pass.set_pipeline(&g.pipes[op.kernel]);
                        pass.set_bind_group(0, &op.bind, &[]);
                        pass.dispatch_workgroups(op.groups[0], op.groups[1], op.groups[2]);
                    }
                }
                let i = q.submit([enc.finish()]);
                d.poll(wgpu::PollType::Wait { submission_index: Some(i), timeout: None }).unwrap();
            };
            run(&g);
            let t = std::time::Instant::now();
            for _ in 0..5 {
                run(&g);
            }
            eprintln!("{name}: {:.3} ms / dispatch", t.elapsed().as_secs_f64() * 1000.0 / 250.0);
        };
        let p = Params { w, h, ..Default::default() };
        time("blur 2 planes, one direction", &|g| {
            let (a, b) = (g.buf(2 * n), g.buf(2 * n));
            let (r, k) = gauss(2.0);
            g.op(K::Blur, Params { sw: r, sh: 1, k, ..p }, &[a, b], 2);
        });
        time("iir2", &|g| {
            let (x, amp, z, y) = (g.buf(2 * n), g.buf(n), g.buf(8 * n), g.buf(2 * n));
            let (ns, k) = sos_params(&Band { lo: 3.0, hi: 5.0, alpha: 1.0 }, 120.0);
            g.op(K::Iir2, Params { sw: ns, k, ..p }, &[x, amp, z, y], 1);
        });
        time("out", &|g| {
            let (re, rr, den, cs, o) = (g.buf(n), g.buf(2 * n), g.buf(n), g.buf(2 * n), g.buf(n));
            g.op(K::Out, Params { a: 30.0, ..p }, &[re, rr, den, cs, o], 1);
        });
        time("step", &|g| {
            let (re, rr, prev, ph, amp, pcs) = (g.buf(n), g.buf(2 * n), g.buf(3 * n), g.buf(2 * n), g.buf(n), g.buf(2 * n));
            g.op(K::Step, Params { a: 0.99, ..p }, &[re, rr, prev, ph, amp, pcs], 1);
        });
        time("riesz", &|g| {
            let (re, rr) = (g.buf(n), g.buf(2 * n));
            g.op(K::Riesz, p, &[re, rr], 1);
        });
    }

    /// Frames per second at 1072×1074 (`--ignored`).
    #[test]
    #[ignore]
    fn gpu_magnify_speed() {
        let Some(g) = gpu() else { return };
        let (w, h) = (1072, 1074);
        let tremor: Vec<Band> = [(3.0, 5.0), (5.0, 8.0), (8.0, 12.0)].iter().map(|&(lo, hi)| Band { lo, hi, alpha: 30.0 }).collect();
        let pulse = [Band { lo: 0.8, hi: 1.5, alpha: 30.0 }, Band { lo: 0.15, hi: 0.5, alpha: 20.0 }];
        let f = frame(w, h, 0);
        let run = |name: &str, f: &Plane, m: &mut dyn FnMut(&Plane) -> Vec<Plane>| {
            m(f);
            let t = std::time::Instant::now();
            for _ in 0..60 {
                m(f);
            }
            eprintln!("{name}: {:.0} kép/s", 60.0 / t.elapsed().as_secs_f64());
        };
        let mut p = Phase::new(g.clone(), &pulse, 120.0, w, h);
        run("phase (2 sáv)", &f, &mut |f| p.process(f));
        let mut t3 = Phase::new(g.clone(), &tremor, 120.0, w, h);
        run("tremor (3 sáv)", &f, &mut |f| t3.process(f));
        let mut l = Linear::new(g, &pulse, 120.0, w, h);
        run("linear (2 sáv)", &f, &mut |f| l.process(f));
    }
}
