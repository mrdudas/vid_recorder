//! Face, eye and mouth tracking with the MediaPipe Face Landmarker models
//! (`models/`, run by `nn`): a face detector (BlazeFace, 128×128) finds
//! the face, the face mesh (256×256) gives 478 points on a crop turned
//! upright by the eyes: face oval, eyelids, irises, lips. The next frame's
//! crop comes from these points; the detector only runs again when the
//! mesh loses the face.
//!
//! Only on the screen and in a worker thread of its own, fed with the live
//! view's frames (at most 25 a second); the recording does not wait for it.

use crate::gpu_view::{Gpu, Kind, Source};
use crate::nn::{Model, Net};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex};
use std::time::Instant;

const DET: &[u8] = include_bytes!("../models/face_detector.tflite");
const MESH: &[u8] = include_bytes!("../models/face_landmarks_detector.tflite");

pub const POINTS: usize = 478;

/// Outline loops of the face mesh (MediaPipe's numbering).
pub const OVAL: [usize; 36] = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109];
pub const RIGHT_EYE: [usize; 16] = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246];
pub const LEFT_EYE: [usize; 16] = [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466];
pub const LIPS_OUTER: [usize; 20] = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185];
pub const LIPS_INNER: [usize; 20] = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191];
pub const RIGHT_BROW: [usize; 8] = [70, 63, 105, 66, 107, 55, 65, 52];
pub const LEFT_BROW: [usize; 8] = [300, 293, 334, 296, 336, 285, 295, 282];
/// Iris: centre, then four points on the rim.
pub const RIGHT_IRIS: [usize; 5] = [468, 469, 470, 471, 472];
pub const LEFT_IRIS: [usize; 5] = [473, 474, 475, 476, 477];

/// A rotated square of the picture, in pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Roi {
    pub cx: f32,
    pub cy: f32,
    pub size: f32,
    /// Radians: the crop's x axis is (cos, sin) in the picture (y down).
    pub angle: f32,
}

impl Roi {
    /// Picture position of a crop position (0..1 each way).
    pub fn to_image(&self, u: f32, v: f32) -> (f32, f32) {
        let (s, c) = self.angle.sin_cos();
        let (a, b) = ((u - 0.5) * self.size, (v - 0.5) * self.size);
        (self.cx + a * c - b * s, self.cy + a * s + b * c)
    }
}

/// One frame's result.
#[derive(Clone, Debug)]
pub struct Face {
    /// 478 points in picture pixels (x, y) and depth (z, same scale as x).
    pub points: Vec<[f32; 3]>,
    /// Face presence (0..1).
    pub score: f32,
    pub roi: Roi,
    pub width: u32,
    pub height: u32,
    /// Eye openness (lid gap over eye width), right and left eye.
    pub eyes: [f32; 2],
    /// Mouth opening over mouth width.
    pub mouth: f32,
    /// Head roll in degrees (the eye line against the horizontal).
    pub roll: f32,
    /// Head turn (yaw, + = towards the picture's right) and nod (pitch,
    /// + = chin down), degrees, approximate: from the mesh's depth across
    /// the cheeks (234–454) and from forehead to chin (10–152).
    pub yaw: f32,
    pub pitch: f32,
}

/// Timings of the last frame, ms.
#[derive(Clone, Copy, Debug, Default)]
pub struct Timing {
    pub prep: f32,
    pub detect: Option<f32>,
    pub mesh: f32,
    pub total: f32,
}

// ------------------------------------------------------------ detector

/// The detector's 896 anchor centres (SSD, strides 8 and 16, fixed size).
fn anchors() -> Vec<(f32, f32)> {
    let mut v = Vec::with_capacity(896);
    for (grid, per) in [(16, 2), (8, 6)] {
        for y in 0..grid {
            for x in 0..grid {
                for _ in 0..per {
                    v.push(((x as f32 + 0.5) / grid as f32, (y as f32 + 0.5) / grid as f32));
                }
            }
        }
    }
    v
}

#[derive(Clone, Copy, Debug)]
struct Detection {
    score: f32,
    /// Box centre and size, 0..1 of the detector's square.
    cx: f32,
    cy: f32,
    w: f32,
    h: f32,
    /// Right eye, left eye, nose tip, mouth, right ear, left ear.
    kp: [(f32, f32); 6],
}

fn iou(a: &Detection, b: &Detection) -> f32 {
    let (ax0, ay0, ax1, ay1) = (a.cx - a.w / 2.0, a.cy - a.h / 2.0, a.cx + a.w / 2.0, a.cy + a.h / 2.0);
    let (bx0, by0, bx1, by1) = (b.cx - b.w / 2.0, b.cy - b.h / 2.0, b.cx + b.w / 2.0, b.cy + b.h / 2.0);
    let iw = (ax1.min(bx1) - ax0.max(bx0)).max(0.0);
    let ih = (ay1.min(by1) - ay0.max(by0)).max(0.0);
    let inter = iw * ih;
    inter / (a.w * a.h + b.w * b.h - inter).max(1e-9)
}

/// Decode the raw outputs, then weighted non-maximum suppression; the
/// best face first.
fn decode(boxes: &[f32], scores: &[f32], anchors: &[(f32, f32)]) -> Vec<Detection> {
    let mut found: Vec<Detection> = Vec::new();
    for (i, &(ax, ay)) in anchors.iter().enumerate() {
        let score = 1.0 / (1.0 + (-scores[i].clamp(-100.0, 100.0)).exp());
        if score < 0.5 {
            continue;
        }
        let r = &boxes[i * 16..i * 16 + 16];
        let kp = std::array::from_fn(|k| (r[4 + 2 * k] / 128.0 + ax, r[5 + 2 * k] / 128.0 + ay));
        found.push(Detection { score, cx: r[0] / 128.0 + ax, cy: r[1] / 128.0 + ay, w: r[2] / 128.0, h: r[3] / 128.0, kp });
    }
    found.sort_by(|a, b| b.score.total_cmp(&a.score));
    let mut out = Vec::new();
    while let Some(best) = found.first().copied() {
        let (same, rest): (Vec<Detection>, Vec<Detection>) = found.into_iter().partition(|d| iou(&best, d) > 0.3);
        found = rest;
        // Weighted average of the overlapping ones.
        let total: f32 = same.iter().map(|d| d.score).sum();
        let avg = |f: &dyn Fn(&Detection) -> f32| same.iter().map(|d| f(d) * d.score).sum::<f32>() / total;
        let mut d = best;
        (d.cx, d.cy, d.w, d.h) = (avg(&|d| d.cx), avg(&|d| d.cy), avg(&|d| d.w), avg(&|d| d.h));
        for k in 0..6 {
            d.kp[k] = (avg(&|d| d.kp[k].0), avg(&|d| d.kp[k].1));
        }
        out.push(d);
    }
    out
}

// ------------------------------------------------------------ pictures

/// The picture as the network should see it: display colours (the live
/// view's 1D table: white balance, levels, brightness) from the linear
/// camera samples, bilinear.
struct Look<'a> {
    src: &'a Source<'a>,
    table: &'a [f32],
}

impl Look<'_> {
    fn lookup(&self, c: usize, v: f32) -> f32 {
        let n = crate::gpu_view::N1;
        let f = v.clamp(0.0, 1.0) * (n - 1) as f32;
        let i = f as usize;
        let j = (i + 1).min(n - 1);
        let t = &self.table[c * n..];
        t[i] + (t[j] - t[i]) * (f - i as f32)
    }

    /// An n×n tensor of the rotated square `roi`; `lo..hi` the value range.
    ///
    /// First the display colours of the square's bounding box, once, at a
    /// step of at least half an output pixel (Bayer: 2×2 cells, box
    /// averaged further when the face is large), then bilinear samples of
    /// that. On this thread only: spread over every core (rayon) the
    /// bursts starved the camera reading (16 frames lost in 30 s at
    /// 120 fps).
    fn crop(&self, roi: &Roi, n: usize, lo: f32, hi: f32) -> Vec<f32> {
        let src = self.src;
        let (w, h) = (src.width as usize, src.height as usize);
        let cell = if src.kind == Kind::Bayer { 2 } else { 1 };
        let box_ = ((roi.size / (2 * n * cell) as f32) as usize).max(1);
        let step = cell * box_;
        // Bounding box of the square, on the step's grid, inside the picture.
        let corners = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)].map(|(u, v)| roi.to_image(u, v));
        let fit = |v: f32, len: usize| ((v.max(0.0) as usize).min(len) / step) * step;
        let x0 = fit(corners.iter().map(|c| c.0).fold(f32::MAX, f32::min), w);
        let y0 = fit(corners.iter().map(|c| c.1).fold(f32::MAX, f32::min), h);
        let x1 = fit(corners.iter().map(|c| c.0).fold(f32::MIN, f32::max) + step as f32, w);
        let y1 = fit(corners.iter().map(|c| c.1).fold(f32::MIN, f32::max) + step as f32, h);
        let (pw, ph) = ((x1 - x0) / step, (y1 - y0) / step);
        let mut out = vec![0f32; n * n * 3];
        if pw < 2 || ph < 2 {
            return out;
        }
        // The display picture of the box: mean of the linear colours, then
        // the table.
        let mut pic = vec![[0f32; 3]; pw * ph];
        let k = 1.0 / (box_ * box_) as f32;
        for (j, row) in pic.chunks_mut(pw).enumerate() {
            for (i, p) in row.iter_mut().enumerate() {
                let (bx, by) = (x0 + i * step, y0 + j * step);
                let mut s = [0f32; 3];
                for dy in 0..box_ {
                    for dx in 0..box_ {
                        let c = src.rgb(bx + dx * cell, by + dy * cell);
                        (0..3).for_each(|q| s[q] += c[q]);
                    }
                }
                *p = std::array::from_fn(|q| self.lookup(q, s[q] * k));
            }
        }
        // Bilinear samples; outside the picture black.
        let at = |x: f32, y: f32| -> [f32; 3] {
            if x < 0.0 || y < 0.0 || x >= w as f32 || y >= h as f32 {
                return [0.0; 3];
            }
            let (fx, fy) = (((x - x0 as f32) / step as f32 - 0.5).clamp(0.0, (pw - 1) as f32 - 1e-3), ((y - y0 as f32) / step as f32 - 0.5).clamp(0.0, (ph - 1) as f32 - 1e-3));
            let (i, j) = (fx as usize, fy as usize);
            let (tx, ty) = (fx - i as f32, fy - j as f32);
            let (a, b, c, d) = (pic[j * pw + i], pic[j * pw + i + 1], pic[(j + 1) * pw + i], pic[(j + 1) * pw + i + 1]);
            std::array::from_fn(|q| (a[q] * (1.0 - tx) + b[q] * tx) * (1.0 - ty) + (c[q] * (1.0 - tx) + d[q] * tx) * ty)
        };
        // Enough samples per output pixel to see every box pixel.
        let taps = ((roi.size / (step * n) as f32).ceil() as usize).clamp(1, 3);
        let scale = (hi - lo) / (taps * taps) as f32;
        for (v, row) in out.chunks_mut(n * 3).enumerate() {
            for u in 0..n {
                let mut s = [0f32; 3];
                for ty in 0..taps {
                    for tx in 0..taps {
                        let (fu, fv) = ((u as f32 + (tx as f32 + 0.5) / taps as f32) / n as f32, (v as f32 + (ty as f32 + 0.5) / taps as f32) / n as f32);
                        let (x, y) = roi.to_image(fu, fv);
                        let p = at(x, y);
                        (0..3).for_each(|q| s[q] += p[q]);
                    }
                }
                for q in 0..3 {
                    row[u * 3 + q] = lo + s[q] * scale;
                }
            }
        }
        out
    }
}

// ------------------------------------------------------------ tracker

/// The crop for the mesh from 2 eye points and the face's extent: a square
/// 1.5 times the longer side, turned so that the eyes are level.
fn roi_of(eye_r: (f32, f32), eye_l: (f32, f32), min: (f32, f32), max: (f32, f32)) -> Roi {
    let angle = (eye_l.1 - eye_r.1).atan2(eye_l.0 - eye_r.0);
    let (cx, cy) = ((min.0 + max.0) / 2.0, (min.1 + max.1) / 2.0);
    let size = (max.0 - min.0).max(max.1 - min.1) * 1.5;
    Roi { cx, cy, size, angle }
}

pub struct Tracker {
    det: Net,
    mesh: Net,
    anchors: Vec<(f32, f32)>,
    roi: Option<Roi>,
}

impl Tracker {
    pub fn new(gpu: Arc<Gpu>) -> Result<Tracker, String> {
        let det = Net::new(gpu.clone(), &Model::load(DET)?)?;
        let mesh = Net::new(gpu, &Model::load(MESH)?)?;
        Ok(Tracker { det, mesh, anchors: anchors(), roi: None })
    }

    /// Forget the face (another scene or camera).
    pub fn reset(&mut self) {
        self.roi = None;
    }

    /// Find the face in a picture: the detector over the whole picture
    /// (kept square, padded), unless the last frame's mesh gives the crop.
    pub fn track(&mut self, src: &Source, table: &[f32]) -> Result<(Option<Face>, Timing), String> {
        let t0 = Instant::now();
        let look = Look { src, table };
        let (w, h) = (src.width as f32, src.height as f32);
        let mut timing = Timing::default();
        if self.roi.is_none() {
            let side = w.max(h);
            let whole = Roi { cx: w / 2.0, cy: h / 2.0, size: side, angle: 0.0 };
            let input = look.crop(&whole, 128, -1.0, 1.0);
            let t1 = Instant::now();
            let out = self.det.run(&input)?;
            timing.detect = Some(t1.elapsed().as_secs_f32() * 1000.0);
            let found = decode(&out[0], &out[1], &self.anchors);
            if let Some(d) = found.first() {
                let px = |(u, v): (f32, f32)| whole.to_image(u, v);
                let (a, b) = (px((d.cx - d.w / 2.0, d.cy - d.h / 2.0)), px((d.cx + d.w / 2.0, d.cy + d.h / 2.0)));
                self.roi = Some(roi_of(px(d.kp[0]), px(d.kp[1]), a, b));
            }
        }
        let Some(roi) = self.roi else {
            timing.total = t0.elapsed().as_secs_f32() * 1000.0;
            return Ok((None, timing));
        };
        let t2 = Instant::now();
        let input = look.crop(&roi, 256, 0.0, 1.0);
        timing.prep = (t2.elapsed().as_secs_f32()) * 1000.0;
        let t3 = Instant::now();
        let out = self.mesh.run(&input)?;
        timing.mesh = t3.elapsed().as_secs_f32() * 1000.0;
        if out[0].len() != POINTS * 3 {
            return Err("archáló: váratlan kimenet".into());
        }
        let score = 1.0 / (1.0 + (-out[1][0]).exp());
        if score < 0.5 {
            self.roi = None;
            timing.total = t0.elapsed().as_secs_f32() * 1000.0;
            return Ok((None, timing));
        }
        let points: Vec<[f32; 3]> = out[0]
            .chunks_exact(3)
            .map(|p| {
                let (x, y) = roi.to_image(p[0] / 256.0, p[1] / 256.0);
                [x, y, p[2] / 256.0 * roi.size]
            })
            .collect();
        // The next crop from these points.
        let (mut min, mut max) = ((f32::MAX, f32::MAX), (f32::MIN, f32::MIN));
        for p in &points[..468] {
            (min.0, min.1, max.0, max.1) = (min.0.min(p[0]), min.1.min(p[1]), max.0.max(p[0]), max.1.max(p[1]));
        }
        let xy = |i: usize| (points[i][0], points[i][1]);
        // Turned by the face's midline (forehead -> chin), not the eye
        // corners: with the head turned away (yaw ~35°) the far eye's corner
        // moves with the crop, and the turn fed back grew frame by frame
        // until the face was lost (eye openness jumping 0.16 <-> 0.40, a
        // "blink" every few frames at 120 fps).
        let mut next = roi_of(xy(33), xy(263), min, max);
        next.angle = -(xy(152).0 - xy(10).0).atan2(xy(152).1 - xy(10).1);
        self.roi = Some(next);
        let face = Face { eyes: [openness(&points, 159, 145, 33, 133), openness(&points, 386, 374, 362, 263)], mouth: openness(&points, 13, 14, 78, 308), roll: (points[263][1] - points[33][1]).atan2(points[263][0] - points[33][0]).to_degrees(), yaw: tilt(&points, 234, 454), pitch: tilt(&points, 10, 152), points, score, roi, width: src.width, height: src.height };
        timing.total = t0.elapsed().as_secs_f32() * 1000.0;
        Ok((Some(face), timing))
    }
}

/// The face's skin for the colour magnification, `w`×`h` with `step`
/// picture pixels per pixel: 1 inside the face oval, 0 on the eyes, brows
/// and lips (each widened around its centre, for lashes and lip edges)
/// and outside. The colour thresholds still take out hair, beard, glasses
/// and shadow.
pub fn skin_mask(face: &Face, w: usize, h: usize, step: f32) -> Vec<f32> {
    let poly = |idx: &[usize], grow: f32| -> Vec<(f32, f32)> {
        let n = idx.len() as f32;
        let (cx, cy) = idx.iter().fold((0.0, 0.0), |a, &i| (a.0 + face.points[i][0] / n, a.1 + face.points[i][1] / n));
        idx.iter().map(|&i| ((cx + (face.points[i][0] - cx) * grow) / step, (cy + (face.points[i][1] - cy) * grow) / step)).collect()
    };
    let oval = poly(&OVAL, 1.0);
    let holes = [poly(&RIGHT_EYE, 1.4), poly(&LEFT_EYE, 1.4), poly(&RIGHT_BROW, 1.25), poly(&LEFT_BROW, 1.25), poly(&LIPS_OUTER, 1.15)];
    let inside = |q: &[(f32, f32)], x: f32, y: f32| {
        let mut c = false;
        for i in 0..q.len() {
            let (a, b) = (q[i], q[(i + 1) % q.len()]);
            if (a.1 > y) != (b.1 > y) && x < a.0 + (y - a.1) / (b.1 - a.1) * (b.0 - a.0) {
                c = !c;
            }
        }
        c
    };
    let mut m = vec![0f32; w * h];
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for &(x, y) in &oval {
        (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
    }
    let span = |a: f32, b: f32, n: usize| (a.max(0.0) as usize).min(n)..((b + 1.0).max(0.0) as usize).min(n);
    for j in span(y0, y1, h) {
        for i in span(x0, x1, w) {
            let (x, y) = (i as f32 + 0.5, j as f32 + 0.5);
            if inside(&oval, x, y) && !holes.iter().any(|q| inside(q, x, y)) {
                m[j * w + i] = 1.0;
            }
        }
    }
    m
}

fn dist(p: &[[f32; 3]], a: usize, b: usize) -> f32 {
    ((p[a][0] - p[b][0]).powi(2) + (p[a][1] - p[b][1]).powi(2)).sqrt()
}

/// Angle of the line a→b out of the picture plane, degrees (+ = b nearer).
fn tilt(p: &[[f32; 3]], a: usize, b: usize) -> f32 {
    (p[a][2] - p[b][2]).atan2(dist(p, a, b)).to_degrees()
}

/// Gap between two points over the distance of two others.
fn openness(p: &[[f32; 3]], top: usize, bottom: usize, a: usize, b: usize) -> f32 {
    dist(p, top, bottom) / dist(p, a, b).max(1e-3)
}

// ------------------------------------------------------------ pulse

/// Mean linear colour (0..1) of the face's skin (`skin_mask`), about 96
/// samples across the face (Bayer: 2×2 cells); saturated and black
/// samples left out. `None` if too little skin shows.
pub fn skin_mean(src: &Source, face: &Face) -> Option<[f32; 3]> {
    let cell = if src.kind == Kind::Bayer { 2 } else { 1 };
    let step = ((face.roi.size / 1.5 / 96.0 / cell as f32) as usize).max(1) * cell;
    let (w, h) = (src.width as usize / step, src.height as usize / step);
    let m = skin_mask(face, w, h, step as f32);
    let (mut sum, mut n) = ([0f64; 3], 0usize);
    for (i, _) in m.iter().enumerate().filter(|(_, v)| **v > 0.5) {
        let c = src.rgb((i % w) * step, (i / w) * step);
        if c.iter().all(|&v| v < 0.98) && c.iter().sum::<f32>() > 0.02 {
            (0..3).for_each(|q| sum[q] += c[q] as f64);
            n += 1;
        }
    }
    (n >= 50).then(|| sum.map(|v| (v / n as f64) as f32))
}

/// Pulse from the skin colour (remote photoplethysmography): the last
/// `PULSE_WINDOW` s of mean skin colours, resampled at `PULSE_FS`, the
/// POS projection (Wang et al. 2017: per 1.6 s window the colours over
/// their mean, `G - B` and `G + B - 2R` mixed by their spread, overlap-
/// added), the strongest frequency in 42-210 per minute (Hann window,
/// 0.25 bpm steps, parabolic peak). The quality is the share of the band's
/// power around that peak (noise alone about 0.12).
#[derive(Default)]
pub struct Pulse {
    samples: std::collections::VecDeque<(u64, [f32; 3])>,
    /// Smoothed beats per minute (time constant 2 s), once there are
    /// `PULSE_MIN` s.
    pub bpm: Option<f32>,
    pub quality: f32,
    /// The colour shown so far (s).
    pub span: f32,
}

const PULSE_WINDOW: f64 = 12.0;
const PULSE_MIN: f64 = 6.0;
const PULSE_FS: f64 = 20.0;
/// The pulse is shown from this quality on.
pub const PULSE_GOOD: f32 = 0.3;

impl Pulse {
    /// One frame's skin colour (`None`: no face). A gap of more than 1 s
    /// starts afresh.
    pub fn push(&mut self, ts: u64, rgb: Option<[f32; 3]>) {
        if self.samples.back().is_some_and(|&(t, _)| ts.saturating_sub(t) > 1_000_000_000 || ts < t) {
            *self = Pulse::default();
        }
        let Some(rgb) = rgb else { return };
        if self.samples.back().is_some_and(|&(t, _)| ts == t) {
            return;
        }
        self.samples.push_back((ts, rgb));
        while self.samples.front().is_some_and(|&(t, _)| (ts - t) as f64 * 1e-9 > PULSE_WINDOW) {
            self.samples.pop_front();
        }
        let first = self.samples.front().unwrap().0;
        self.span = ((ts - first) as f64 * 1e-9) as f32;
        if (self.span as f64) < PULSE_MIN {
            return;
        }
        let Some((f, q)) = self.estimate() else { return };
        let bpm = f * 60.0;
        let prev = self.samples.get(self.samples.len().wrapping_sub(2)).map_or(ts, |s| s.0);
        let k = 1.0 - (-((ts - prev) as f32 * 1e-9) / 2.0).exp();
        self.bpm = Some(match self.bpm {
            // A jump (another peak won): at once.
            Some(b) if (b - bpm).abs() < 10.0 => b + k * (bpm - b),
            _ => bpm,
        });
        self.quality = self.quality + k * (q - self.quality);
    }

    /// Peak frequency (Hz) and quality.
    fn estimate(&self) -> Option<(f32, f32)> {
        let t0 = self.samples.front()?.0;
        let n = (self.span as f64 * PULSE_FS) as usize;
        // Uniform resampling (linear).
        let mut c = Vec::with_capacity(n);
        let mut j = 0;
        for i in 0..n {
            let t = t0 + (i as f64 / PULSE_FS * 1e9) as u64;
            while j + 2 < self.samples.len() && self.samples[j + 1].0 < t {
                j += 1;
            }
            let ((ta, a), (tb, b)) = (self.samples[j], self.samples[j + 1]);
            let u = ((t.saturating_sub(ta)) as f32 / (tb - ta).max(1) as f32).clamp(0.0, 1.0);
            c.push([0, 1, 2].map(|q| a[q] + (b[q] - a[q]) * u));
        }
        // POS.
        let l = (1.6 * PULSE_FS) as usize;
        let mut hsum = vec![0f32; n];
        for s in 0..=n.saturating_sub(l) {
            let win = &c[s..s + l];
            let mu = [0, 1, 2].map(|q| win.iter().map(|v| v[q]).sum::<f32>() / l as f32);
            if mu.iter().any(|&m| m <= 0.0) {
                return None;
            }
            let s1: Vec<f32> = win.iter().map(|v| v[1] / mu[1] - v[2] / mu[2]).collect();
            let s2: Vec<f32> = win.iter().map(|v| v[1] / mu[1] + v[2] / mu[2] - 2.0 * v[0] / mu[0]).collect();
            let sd = |x: &[f32]| {
                let m = x.iter().sum::<f32>() / x.len() as f32;
                (x.iter().map(|v| (v - m) * (v - m)).sum::<f32>() / x.len() as f32).sqrt()
            };
            let a = sd(&s1) / sd(&s2).max(1e-9);
            let hw: Vec<f32> = s1.iter().zip(&s2).map(|(x, y)| x + a * y).collect();
            let m = hw.iter().sum::<f32>() / l as f32;
            for (k, v) in hw.iter().enumerate() {
                hsum[s + k] += v - m;
            }
        }
        // Spectrum in the band.
        let m = hsum.iter().sum::<f32>() / n as f32;
        let x: Vec<f32> = hsum.iter().enumerate().map(|(i, v)| (v - m) * (0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / (n - 1) as f32).cos())).collect();
        let freqs: Vec<f32> = (0..).map(|i| (42.0 + 0.25 * i as f32) / 60.0).take_while(|f| *f <= 3.5).collect();
        let power: Vec<f32> = freqs
            .iter()
            .map(|f| {
                let w = std::f32::consts::TAU * f / PULSE_FS as f32;
                let (mut re, mut im) = (0f32, 0f32);
                for (i, v) in x.iter().enumerate() {
                    let (si, co) = (w * i as f32).sin_cos();
                    re += v * co;
                    im += v * si;
                }
                re * re + im * im
            })
            .collect();
        let total: f32 = power.iter().sum();
        if total <= 0.0 {
            return None;
        }
        let k = (0..power.len()).max_by(|&a, &b| power[a].total_cmp(&power[b]))?;
        // Parabolic refinement.
        let off = if k > 0 && k + 1 < power.len() {
            let (a, b, c) = (power[k - 1], power[k], power[k + 1]);
            let d = a - 2.0 * b + c;
            if d < 0.0 { 0.5 * (a - c) / d } else { 0.0 }
        } else {
            0.0
        };
        let f = freqs[k] + off * 0.25 / 60.0;
        let near: f32 = freqs.iter().zip(&power).filter(|(g, _)| (*g - f).abs() <= 1.0 / self.span).map(|(_, p)| p).sum();
        Some((f, near / total))
    }
}

// ------------------------------------------------------------ worker

/// Blinks from the mean eye openness: closed below 55% of the open level
/// (a slowly following upper envelope), open again above 75%. A blink is a
/// closing of at most `BLINK_MAX`, counted when the eyes open again
/// (longer: eyes shut, looking down). Frames without a face leave the state
/// as it is (the face comes and goes when looking down); a gap longer than
/// `BLINK_MAX` starts afresh. Times in camera time, so any frame rate.
#[derive(Default)]
pub struct Blinks {
    open: f32,
    pub closed: bool,
    pub count: u64,
    /// When the eyes closed, and the last frame with a face (ns).
    since: u64,
    last: Option<u64>,
    /// Camera timestamps (ns) of the blinks in the last minute.
    recent: std::collections::VecDeque<u64>,
}

/// The longest blink, and the shortest (one wrong frame at 120 fps is
/// not one) (ns).
const BLINK_MAX: u64 = 500_000_000;
const BLINK_MIN: u64 = 30_000_000;

impl Blinks {
    /// One frame (`None`: no face); `true` on the frame a blink ends.
    pub fn step(&mut self, eyes: Option<f32>, ts: u64) -> bool {
        while self.recent.front().is_some_and(|&t| ts.saturating_sub(t) > 60_000_000_000) {
            self.recent.pop_front();
        }
        let Some(e) = eyes else {
            if self.last.is_some_and(|t| ts.saturating_sub(t) > BLINK_MAX) {
                (self.closed, self.last) = (false, None);
            }
            return false;
        };
        let dt = match self.last {
            None => {
                self.closed = false;
                if self.open == 0.0 {
                    self.open = e;
                }
                0.0
            }
            Some(t) => (ts.saturating_sub(t) as f32 * 1e-9).min(1.0),
        };
        self.last = Some(ts);
        if !self.closed {
            // Up fast, down slowly: the open level, not the mean.
            let tau = if e > self.open { 0.11 } else { 4.0 };
            self.open += (e - self.open) * (1.0 - (-dt / tau).exp());
            if e < 0.55 * self.open {
                (self.closed, self.since) = (true, ts);
            }
            return false;
        }
        if e > 0.75 * self.open {
            self.closed = false;
            if (BLINK_MIN..=BLINK_MAX).contains(&(ts - self.since)) {
                self.count += 1;
                self.recent.push_back(ts);
                return true;
            }
        }
        false
    }

    /// Blinks in the last minute.
    pub fn per_minute(&self) -> usize {
        self.recent.len()
    }
}

/// What the worker shows the window.
#[derive(Default)]
pub struct Shared {
    pub face: Option<Arc<Face>>,
    pub timing: Timing,
    pub error: Option<String>,
    /// Frames worked on, and frames passed by because it was busy.
    pub done: u64,
    pub skipped: u64,
    pub blinks: Blinks,
    pub pulse: Pulse,
    /// The measures file being written and its rows so far.
    pub log: Option<(std::path::PathBuf, u64)>,
}

/// A frame to work on: picture, display table, camera frame id and
/// timestamp, and the measures file to add it to (while recording).
struct Job {
    src: Source<'static>,
    table: Arc<Vec<f32>>,
    id: u64,
    ts: u64,
    log: Option<std::path::PathBuf>,
}

/// The measures file of a recording: `<recording>.face.csv`.
pub fn log_path(video: &std::path::Path) -> std::path::PathBuf {
    video.with_extension("face.csv")
}

/// Columns of the measures file.
pub const HEADER: &str = "timestamp,frameID,face,eye_right,eye_left,mouth,roll,yaw,pitch,x,y,size,blink,skin_r,skin_g,skin_b,bpm,pulse_q";

/// The tracker in a thread of its own, on a GPU device of its own.
pub struct Worker {
    tx: Option<SyncSender<Job>>,
    thread: Option<std::thread::JoinHandle<()>>,
    pub shared: Arc<Mutex<Shared>>,
}

impl Worker {
    pub fn start() -> Worker {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Job>(1);
        let shared = Arc::new(Mutex::new(Shared::default()));
        let sh = shared.clone();
        let thread = std::thread::Builder::new().name("face".into()).spawn(move || run(rx, sh)).expect("thread");
        Worker { tx: Some(tx), thread: Some(thread), shared }
    }

    /// Offer a frame (camera frame `id`, timestamp `ts` in ns); passed by
    /// if the tracker is still busy. With `log`, its measures are added to
    /// that file.
    pub fn offer(&self, src: &Source, table: &Arc<Vec<f32>>, id: u64, ts: u64, log: Option<&std::path::Path>) {
        let src = Source { width: src.width, height: src.height, kind: src.kind, max: src.max, wide: src.wide, data: std::borrow::Cow::Owned(src.data.to_vec()) };
        let job = Job { src, table: table.clone(), id, ts, log: log.map(|p| p.to_path_buf()) };
        if let Some(Err(TrySendError::Full(_))) = self.tx.as_ref().map(|tx| tx.try_send(job)) {
            self.shared.lock().unwrap().skipped += 1;
        }
    }

    /// Work through what is queued, close the measures file, stop.
    pub fn finish(mut self) {
        self.tx = None;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// One row of the measures file: camera timestamp and frame id, the face,
/// its mean skin colour (linear) and the pulse so far.
pub fn row(ts: u64, id: u64, face: Option<&Face>, closed: bool, skin: Option<[f32; 3]>, pulse: &Pulse) -> String {
    let Some(f) = face else { return format!("{ts},{id},0,,,,,,,,,,,,,,,") };
    let skin = skin.map_or(",,".to_string(), |c| format!("{:.5},{:.5},{:.5}", c[0], c[1], c[2]));
    let bpm = pulse.bpm.map_or(",".to_string(), |b| format!("{b:.1},{:.2}", pulse.quality));
    format!(
        "{},{},{:.3},{:.4},{:.4},{:.4},{:.2},{:.1},{:.1},{:.1},{:.1},{:.1},{},{skin},{bpm}",
        ts, id, f.score, f.eyes[0], f.eyes[1], f.mouth, f.roll, f.yaw, f.pitch, f.roi.cx, f.roi.cy, f.roi.size / 1.5, closed as u8
    )
}

fn run(rx: Receiver<Job>, shared: Arc<Mutex<Shared>>) {
    use std::io::Write;
    let tracker = Gpu::separate().and_then(Tracker::new);
    let mut tracker = match tracker {
        Ok(t) => t,
        Err(e) => {
            shared.lock().unwrap().error = Some(e);
            return;
        }
    };
    let mut size = (0, 0);
    let mut file: Option<(std::path::PathBuf, std::io::BufWriter<std::fs::File>)> = None;
    while let Ok(job) = rx.recv() {
        let src = &job.src;
        if (src.width, src.height) != size {
            tracker.reset();
            size = (src.width, src.height);
        }
        let r = tracker.track(src, &job.table);
        // The measures file follows the job: opened, changed or closed.
        if file.as_ref().map(|f| &f.0) != job.log.as_ref() {
            file = None;
            shared.lock().unwrap().log = None;
            if let Some(p) = &job.log {
                let opened = std::fs::OpenOptions::new().create(true).append(true).open(p).and_then(|f| {
                    let fresh = f.metadata()?.len() == 0;
                    let mut w = std::io::BufWriter::new(f);
                    if fresh {
                        writeln!(w, "{HEADER}")?;
                    }
                    Ok(w)
                });
                match opened {
                    Ok(w) => {
                        file = Some((p.clone(), w));
                        shared.lock().unwrap().log = Some((p.clone(), 0));
                    }
                    Err(e) => shared.lock().unwrap().error = Some(format!("{}: {e}", p.display())),
                }
            }
        }
        let mut s = shared.lock().unwrap();
        match r {
            Ok((face, timing)) => {
                s.blinks.step(face.as_ref().map(|f| (f.eyes[0] + f.eyes[1]) / 2.0), job.ts);
                let skin = face.as_ref().and_then(|f| skin_mean(src, f));
                s.pulse.push(job.ts, skin);
                if let Some((_, w)) = file.as_mut() {
                    let line = row(job.ts, job.id, face.as_ref(), s.blinks.closed, skin, &s.pulse);
                    // Flushed at once: the file is complete whenever the
                    // recording stops (25 short lines a second).
                    match writeln!(w, "{line}").and_then(|()| w.flush()) {
                        Ok(()) => {
                            if let Some((_, n)) = s.log.as_mut() {
                                *n += 1;
                            }
                        }
                        Err(e) => s.error = Some(format!("arcmérések: {e}")),
                    }
                }
                (s.face, s.timing) = (face.map(Arc::new), timing);
                if !s.error.as_ref().is_some_and(|e| e.starts_with("arcmérések")) {
                    s.error = None;
                }
                s.done += 1;
            }
            Err(e) => s.error = Some(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_view::{Kind, N1};

    /// MediaPipe's own test picture and expected results (not in the
    /// repository): `FACE_TEST_DIR=<dir> cargo test -- --ignored mediapipe`,
    /// with `portrait.jpg`, `portrait_expected_detection.pbtxt` and
    /// `portrait_expected_face_landmarks.pbtxt` from
    /// https://storage.googleapis.com/mediapipe-assets/.
    #[test]
    #[ignore]
    fn mediapipe_portrait() {
        let dir = std::path::PathBuf::from(std::env::var("FACE_TEST_DIR").expect("FACE_TEST_DIR"));
        let jpg = std::fs::read(dir.join("portrait.jpg")).unwrap();
        let options = zune_jpeg::zune_core::options::DecoderOptions::default().jpeg_set_out_colorspace(zune_jpeg::zune_core::colorspace::ColorSpace::RGB);
        let mut dec = zune_jpeg::JpegDecoder::new_with_options(zune_jpeg::zune_core::bytestream::ZCursor::new(&jpg[..]), options);
        let rgb = dec.decode().unwrap();
        let info = dec.info().unwrap();
        let (w, h) = (info.width as usize, info.height as usize);
        // Planar RGB, shown as it is (identity table).
        let mut planar = vec![0u8; w * h * 3];
        for i in 0..w * h {
            for c in 0..3 {
                planar[c * w * h + i] = rgb[i * 3 + c];
            }
        }
        let src = Source { width: w as u32, height: h as u32, kind: Kind::Rgb, max: 255.0, wide: false, data: std::borrow::Cow::Owned(planar) };
        let table: Vec<f32> = (0..3 * N1).map(|i| (i % N1) as f32 / (N1 - 1) as f32).collect();
        let numbers = |name: &str, key: &str| -> Vec<f32> {
            std::fs::read_to_string(dir.join(name)).unwrap().lines().filter_map(|l| l.trim().strip_prefix(key)).map(|v| v.trim().parse().unwrap()).collect()
        };
        let gpu = Gpu::separate().unwrap();
        let mut t = Tracker::new(gpu).unwrap();

        // The detector's eye, nose, mouth and ear points.
        let look = Look { src: &src, table: &table };
        let side = w.max(h) as f32;
        let whole = Roi { cx: w as f32 / 2.0, cy: h as f32 / 2.0, size: side, angle: 0.0 };
        let out = t.det.run(&look.crop(&whole, 128, -1.0, 1.0)).unwrap();
        let d = decode(&out[0], &out[1], &t.anchors)[0];
        let (ex, ey) = (numbers("portrait_expected_detection.pbtxt", "x:"), numbers("portrait_expected_detection.pbtxt", "y:"));
        let mut worst = 0f32;
        for k in 0..6 {
            let (x, y) = whole.to_image(d.kp[k].0, d.kp[k].1);
            let err = ((x / w as f32 - ex[k]).powi(2) + (y / h as f32 - ey[k]).powi(2)).sqrt();
            eprintln!("  {k}: {:+.4} {:+.4}", x / w as f32 - ex[k], y / h as f32 - ey[k]);
            worst = worst.max(err);
        }
        eprintln!("detektor: pontszám {:.3}, legnagyobb eltérés {:.4} (a kép méretéhez)", d.score, worst);
        assert!(worst < 0.02);

        // The mesh, twice (the second from the first's points, as tracking).
        let (ex, ey) = (numbers("portrait_expected_face_landmarks.pbtxt", "x:"), numbers("portrait_expected_face_landmarks.pbtxt", "y:"));
        assert_eq!(ex.len(), POINTS);
        for pass in 0..3 {
            let (face, tm) = t.track(&src, &table).unwrap();
            let face = face.expect("arc");
            let errs: Vec<f32> = (0..POINTS).map(|i| ((face.points[i][0] / w as f32 - ex[i]).powi(2) + (face.points[i][1] / h as f32 - ey[i]).powi(2)).sqrt()).collect();
            let mean = errs.iter().sum::<f32>() / POINTS as f32;
            let max = errs.iter().fold(0f32, |m, &e| m.max(e));
            eprintln!(
                "{pass}. kör: arc {:.3}, átlagos eltérés {:.4}, legnagyobb {:.4} (a kép méretéhez; {:.1} / {:.1} px); szem {:.2} {:.2}, száj {:.2}; {:?}",
                face.score,
                mean,
                max,
                mean * w as f32,
                max * w as f32,
                face.eyes[0],
                face.eyes[1],
                face.mouth,
                tm
            );
            assert!(mean < 0.005 && max < 0.02);
            // The skin mask: cheeks, nose and forehead in; eyes, lips,
            // brows and the background out.
            let m = skin_mask(&face, w, h, 1.0);
            let at = |i: usize| m[face.points[i][1] as usize * w + face.points[i][0] as usize];
            for i in [50, 280, 1, 151, 4] {
                assert_eq!(at(i), 1.0, "point {i} should be skin");
            }
            for i in [468, 473, 13, 14, 159, 386, 105, 334] {
                assert_eq!(at(i), 0.0, "point {i} should not be skin");
            }
            assert_eq!((m[0], m[w * h - 1]), (0.0, 0.0));
            let share = m.iter().sum::<f32>() / (w * h) as f32;
            eprintln!("bőrmaszk: a kép {:.1}%-a", share * 100.0);
        }
    }

    /// Open eyes with noise, three blinks of two frames each at 25 Hz, a
    /// slow drift of the open level (head moving away): three blinks, no
    /// more, and none while the face is gone.
    #[test]
    fn blinks_are_counted_once_each() {
        // 25/s and 120/s: blinks of 2 frames (80 ms) at 200 and 700, a
        // 1-frame one at 1200 (25/s frames), eyes shut 2 s at 300, no face
        // 900-950 and, at 400-450, every other frame (looking down, eyes
        // low): 3 blinks.
        for per in [1u64, 5] {
            let mut b = Blinks::default();
            let mut n = 0;
            for j in 0..1500 * per {
                let i = j / per;
                let open = 0.32 - 0.08 * (i as f32 / 1500.0);
                let noise = 0.015 * ((j * 7919 % 13) as f32 / 6.0 - 1.0);
                let shut = [200, 201, 700, 701, 1200].contains(&i) || (300..350).contains(&i);
                let eyes = if (900..950).contains(&i) || ((400..450).contains(&i) && j % 2 == 0) {
                    None
                } else if shut {
                    Some(0.05)
                } else if (400..450).contains(&i) {
                    Some(0.1)
                } else {
                    Some(open + noise)
                };
                n += b.step(eyes, j * 40_000_000 / per) as u32;
            }
            assert_eq!((n, b.count), (3, 3), "{per}");
            assert_eq!(b.per_minute(), 3, "{per}");
        }
    }

    /// 72 per minute in the skin colour (mostly green, 0.3% of the level),
    /// noise 3 times as large, slow lighting drift, frames at irregular
    /// times around 25/s: 72 ± 2, good quality; noise alone: poor.
    #[test]
    fn pulse_from_skin_colour() {
        let mut rng = 12345u64;
        let mut rand = || {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (rng >> 33) as f32 / (1u64 << 31) as f32 - 0.5
        };
        for (amp, want_good) in [(0.003f32, true), (0.0, false)] {
            let mut p = Pulse::default();
            let mut t = 0u64;
            while t < 20_000_000_000 {
                let s = t as f32 * 1e-9;
                let beat = amp * (std::f32::consts::TAU * 1.2 * s).sin();
                let light = 1.0 + 0.05 * (0.1 * s).sin();
                let c = [0.5 * (1.0 + 0.3 * beat), 0.4 * (1.0 + beat), 0.3 * (1.0 + 0.6 * beat)].map(|v| v * light * (1.0 + 0.006 * rand()));
                p.push(t, Some(c));
                t += (40e6 + rand() * 16e6) as u64;
            }
            let bpm = p.bpm.unwrap();
            if want_good {
                assert!((bpm - 72.0).abs() < 2.0 && p.quality > PULSE_GOOD, "{bpm} {}", p.quality);
            } else {
                assert!(p.quality < PULSE_GOOD, "{bpm} {}", p.quality);
            }
        }
    }

    #[test]
    fn anchors_and_roi() {
        let a = anchors();
        assert_eq!(a.len(), 896);
        assert_eq!(a[0], (1.0 / 32.0, 1.0 / 32.0));
        assert_eq!(a[512], (1.0 / 16.0, 1.0 / 16.0));
        // Eyes level: no turn; the crop's corners map back.
        let r = roi_of((40.0, 50.0), (60.0, 50.0), (30.0, 30.0), (70.0, 90.0));
        assert_eq!((r.cx, r.cy, r.size, r.angle), (50.0, 60.0, 90.0, 0.0));
        assert_eq!(r.to_image(0.0, 0.0), (5.0, 15.0));
        // Tilted 90°: the crop's x axis points down.
        let r = Roi { cx: 0.0, cy: 0.0, size: 2.0, angle: std::f32::consts::FRAC_PI_2 };
        let (x, y) = r.to_image(1.0, 0.5);
        assert!(x.abs() < 1e-5 && (y - 1.0).abs() < 1e-5);
    }
}
