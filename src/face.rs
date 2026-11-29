//! Face, eye and mouth tracking with the MediaPipe Face Landmarker models
//! (`models/`, run by `nn`): a face detector (BlazeFace, 128×128) finds
//! the face, the face mesh (256×256) gives 478 points on a crop turned
//! upright by the eyes: face oval, eyelids, irises, lips. The next frame's
//! crop comes from these points; the detector only runs again when the
//! mesh loses the face.
//!
//! Only on the screen and in a worker thread of its own, fed with the live
//! view's frames (at most 25 a second); the recording does not wait for it.

use crate::gpu_view::{Gpu, Source};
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

    /// Display colour at a picture position (pixels, centres at +0.5).
    fn at(&self, x: f32, y: f32) -> [f32; 3] {
        let (w, h) = (self.src.width as usize, self.src.height as usize);
        let (x, y) = ((x - 0.5).clamp(0.0, (w - 2) as f32), (y - 0.5).clamp(0.0, (h - 2) as f32));
        let (x0, y0) = (x as usize, y as usize);
        let (fx, fy) = (x - x0 as f32, y - y0 as f32);
        let (a, b, c, d) = (self.src.rgb(x0, y0), self.src.rgb(x0 + 1, y0), self.src.rgb(x0, y0 + 1), self.src.rgb(x0 + 1, y0 + 1));
        std::array::from_fn(|k| {
            let v = (a[k] * (1.0 - fx) + b[k] * fx) * (1.0 - fy) + (c[k] * (1.0 - fx) + d[k] * fx) * fy;
            self.lookup(k, v)
        })
    }

    /// An n×n tensor of the rotated square `roi`, `taps`² samples per
    /// output pixel; `lo..hi` the value range.
    fn crop(&self, roi: &Roi, n: usize, taps: usize, lo: f32, hi: f32) -> Vec<f32> {
        use rayon::prelude::*;
        let mut out = vec![0f32; n * n * 3];
        out.par_chunks_mut(n * 3).enumerate().for_each(|(v, row)| {
            for u in 0..n {
                let mut s = [0f32; 3];
                for ty in 0..taps {
                    for tx in 0..taps {
                        let (fu, fv) = ((u as f32 + (tx as f32 + 0.5) / taps as f32) / n as f32, (v as f32 + (ty as f32 + 0.5) / taps as f32) / n as f32);
                        let (x, y) = roi.to_image(fu, fv);
                        let inside = x >= 0.0 && y >= 0.0 && x < self.src.width as f32 && y < self.src.height as f32;
                        let p = if inside { self.at(x, y) } else { [0.0; 3] };
                        (0..3).for_each(|k| s[k] += p[k]);
                    }
                }
                for k in 0..3 {
                    row[u * 3 + k] = lo + (hi - lo) * s[k] / (taps * taps) as f32;
                }
            }
        });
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
            let taps = ((side / 128.0 / 2.0).ceil() as usize).clamp(1, 4);
            let input = look.crop(&whole, 128, taps, -1.0, 1.0);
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
        let taps = ((roi.size / 256.0).ceil() as usize).clamp(1, 3);
        let input = look.crop(&roi, 256, taps, 0.0, 1.0);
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
        self.roi = Some(roi_of(xy(33), xy(263), min, max));
        let face = Face { eyes: [openness(&points, 159, 145, 33, 133), openness(&points, 386, 374, 362, 263)], mouth: openness(&points, 13, 14, 78, 308), roll: (points[263][1] - points[33][1]).atan2(points[263][0] - points[33][0]).to_degrees(), points, score, roi, width: src.width, height: src.height };
        timing.total = t0.elapsed().as_secs_f32() * 1000.0;
        Ok((Some(face), timing))
    }
}

fn dist(p: &[[f32; 3]], a: usize, b: usize) -> f32 {
    ((p[a][0] - p[b][0]).powi(2) + (p[a][1] - p[b][1]).powi(2)).sqrt()
}

/// Gap between two points over the distance of two others.
fn openness(p: &[[f32; 3]], top: usize, bottom: usize, a: usize, b: usize) -> f32 {
    dist(p, top, bottom) / dist(p, a, b).max(1e-3)
}

// ------------------------------------------------------------ worker

/// What the worker shows the window.
#[derive(Default)]
pub struct Shared {
    pub face: Option<Face>,
    pub timing: Timing,
    pub error: Option<String>,
    /// Frames worked on, and frames passed by because it was busy.
    pub done: u64,
    pub skipped: u64,
}

type Job = (Source<'static>, Arc<Vec<f32>>);

/// The tracker in a thread of its own, on a GPU device of its own.
pub struct Worker {
    tx: SyncSender<Job>,
    pub shared: Arc<Mutex<Shared>>,
}

impl Worker {
    pub fn start() -> Worker {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Job>(1);
        let shared = Arc::new(Mutex::new(Shared::default()));
        let sh = shared.clone();
        std::thread::Builder::new().name("face".into()).spawn(move || run(rx, sh)).expect("thread");
        Worker { tx, shared }
    }

    /// Offer a frame; passed by if the tracker is still busy.
    pub fn offer(&self, src: &Source, table: &Arc<Vec<f32>>) {
        let job = (Source { width: src.width, height: src.height, kind: src.kind, max: src.max, wide: src.wide, data: std::borrow::Cow::Owned(src.data.to_vec()) }, table.clone());
        if let Err(TrySendError::Full(_)) = self.tx.try_send(job) {
            self.shared.lock().unwrap().skipped += 1;
        }
    }
}

fn run(rx: Receiver<Job>, shared: Arc<Mutex<Shared>>) {
    let tracker = Gpu::separate().and_then(Tracker::new);
    let mut tracker = match tracker {
        Ok(t) => t,
        Err(e) => {
            shared.lock().unwrap().error = Some(e);
            return;
        }
    };
    let mut size = (0, 0);
    while let Ok((src, table)) = rx.recv() {
        if (src.width, src.height) != size {
            tracker.reset();
            size = (src.width, src.height);
        }
        let r = tracker.track(&src, &table);
        let mut s = shared.lock().unwrap();
        match r {
            Ok((face, timing)) => {
                (s.face, s.timing, s.error) = (face, timing, None);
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
        let out = t.det.run(&look.crop(&whole, 128, 2, -1.0, 1.0)).unwrap();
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
