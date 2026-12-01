//! Live motion and colour magnification of every camera frame, not only the live
//! view's 25 per second: the engine's tap hands a copy of each frame to a
//! worker thread, which queues it on the window's GPU (`gpu_magnify::Live`).
//! The live view copies the latest magnified picture into its texture.
//! Lagging frames are skipped by the tap; the recording never waits. When
//! the GPU cannot keep up (frames skipped), the magnifier takes every
//! k-th frame instead, regularly, so that the temporal filters stay right.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::sync_channel;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use eframe::egui_wgpu::wgpu;

use crate::engine::Tap;
use crate::frame::{BufferPool, Frame};
use crate::gpu_magnify::{Live, Method};
use crate::gpu_view::{Gpu, Kind, Picture, Source};

/// Largest side of a magnified panel (reduced by whole steps beyond).
const MAX_SIDE: u32 = 2048;
/// Frames on their way to the worker before the tap skips.
const DEPTH: usize = 4;
/// GPU submissions in flight before the worker waits.
const IN_FLIGHT: usize = 2;

/// What to magnify.
#[derive(Clone, PartialEq, Debug)]
pub struct Want {
    /// One panel per band.
    pub methods: Vec<Method>,
    /// The frame itself as the first panel.
    pub original: bool,
    /// × every band's own factor.
    pub gain: f32,
    /// Reduction: 1 full size (Bayer demosaicked), 2 half, 4 quarter.
    pub scale: u32,
    /// Colour change only on the face tracker's skin (`face::skin_mask`):
    /// none without a face.
    pub face_mask: bool,
    /// Head stabilisation: every frame turned, moved and scaled back to
    /// where the head was when it was switched on (`Stabiliser`).
    pub stabilise: bool,
}

/// Where the head is: centre, size (pixels), roll (radians).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub cx: f32,
    pub cy: f32,
    pub size: f32,
    pub angle: f32,
}

/// Head stabilisation from the face tracker's crops (about 25 a second,
/// late by a frame or two, with about a pixel of jitter): the pose is
/// low-passed (two first-order stages) at a quarter of the lowest band
/// edge, so that slow drift and sway are taken out but no jitter goes into
/// the bands (at 1 Hz 25 times weaker, `stabiliser_does_not_pass_the_jitter`);
/// faster head movement stays.
#[derive(Default)]
pub struct Stabiliser {
    /// The pose to hold (the first one seen), the first stage and the
    /// smoothed pose now.
    pub reference: Option<Pose>,
    first: Option<Pose>,
    pub smooth: Option<Pose>,
}

/// One first-order step of `s` towards `t` (the angle the short way).
fn follow(s: &mut Pose, t: Pose, a: f32) {
    let turn = (t.angle - s.angle).sin().atan2((t.angle - s.angle).cos());
    (s.cx, s.cy, s.size, s.angle) = (s.cx + (t.cx - s.cx) * a, s.cy + (t.cy - s.cy) * a, s.size + (t.size - s.size) * a, s.angle + turn * a);
}

impl Stabiliser {
    /// One magnified frame, `dt` s after the last; `target`: the latest
    /// pose if any. Returns the panel matrix (see `Live::set_warp`) for
    /// panels of `step` picture pixels.
    pub fn step(&mut self, target: Option<Pose>, dt: f64, cutoff: f64, step: f32) -> [f32; 6] {
        if let Some(t) = target {
            let a = (1.0 - (-std::f64::consts::TAU * cutoff * dt).exp()) as f32;
            let f = self.first.get_or_insert(t);
            follow(f, t, a);
            let f = *f;
            let s = self.smooth.get_or_insert(f);
            follow(s, f, a);
            self.reference.get_or_insert(*s);
        }
        let (Some(r), Some(s)) = (self.reference, self.smooth) else { return crate::gpu_magnify::NO_WARP };
        // Picture: X_src = c + k R(φ) (X_out − c0); panel x = X / step − ½.
        let (k, phi) = (s.size / r.size.max(1.0), s.angle - r.angle);
        let (sn, cs) = phi.sin_cos();
        let m = [k * cs, -k * sn, k * sn, k * cs];
        let t0 = s.cx - (m[0] * r.cx + m[1] * r.cy);
        let t1 = s.cy - (m[2] * r.cx + m[3] * r.cy);
        let half = 0.5;
        [m[0], m[1], m[0] * half + m[1] * half + t0 / step - half, m[2], m[3], m[2] * half + m[3] * half + t1 / step - half]
    }

    /// How far the held picture is from the camera's: shift (px), turn (°).
    pub fn offset(&self) -> Option<(f32, f32)> {
        let (r, s) = (self.reference?, self.smooth?);
        Some((((s.cx - r.cx).powi(2) + (s.cy - r.cy).powi(2)).sqrt(), (s.angle - r.angle).to_degrees()))
    }
}

impl Want {
    /// The highest band edge.
    fn top(&self) -> f64 {
        self.methods
            .iter()
            .flat_map(|m| match m {
                Method::Phase(b) | Method::Linear(b) => b.iter().map(|b| b.hi).collect::<Vec<_>>(),
                Method::Colour(b) => vec![b.hi],
            })
            .fold(0.0, f64::max)
    }

    /// The lowest band edge (how long the filters settle).
    fn bottom(&self) -> f64 {
        self.methods
            .iter()
            .flat_map(|m| match m {
                Method::Phase(b) | Method::Linear(b) => b.iter().map(|b| b.lo).collect::<Vec<_>>(),
                Method::Colour(b) => vec![b.lo],
            })
            .fold(f64::MAX, f64::min)
    }
}

#[derive(Default)]
struct State {
    want: Option<Want>,
    /// What it was built for, rate, when, the magnifier.
    live: Option<(String, f64, Instant, Live)>,
    /// Previous frame's id and time [ns]; mean frame interval [s]; count.
    last: Option<(u64, u64)>,
    dt: f64,
    count: u32,
    epoch: Option<Instant>,
    produced: u64,
    /// Skipped-frame count when the magnifier was built.
    skipped_at: u64,
    /// Every how many frames is magnified (1: all).
    every: u64,
    pending: VecDeque<wgpu::SubmissionIndex>,
    status: String,
    /// The latest face (its count, when it came) and what the magnifier's
    /// mask now holds: 0 all 1, `u64::MAX` none, n + 1 face n.
    face: Option<(u64, Instant, Arc<crate::face::Face>)>,
    mask_now: u64,
    stab: Stabiliser,
    /// Picture size the stabiliser's poses belong to.
    stab_size: (u32, u32),
}

pub struct Magnifier {
    state: Arc<Mutex<State>>,
    tap: Tap,
}

impl Magnifier {
    pub fn new(gpu: Arc<Gpu>, pool: BufferPool) -> Magnifier {
        let (tx, rx) = sync_channel::<Frame>(DEPTH);
        let tap = Tap { tx, in_flight: Arc::new(AtomicUsize::new(0)), skipped: Arc::new(AtomicU64::new(0)), depth: DEPTH };
        let state = Arc::new(Mutex::new(State::default()));
        let (st, in_flight, skipped) = (state.clone(), tap.in_flight.clone(), tap.skipped.clone());
        std::thread::Builder::new()
            .name("live-magnify".into())
            .spawn(move || {
                for f in rx {
                    let wait = st.lock().unwrap().frame(&gpu, &f, skipped.load(Relaxed));
                    if let Some(i) = wait {
                        let _ = gpu.device().poll(wgpu::PollType::Wait { submission_index: Some(i), timeout: None });
                    }
                    pool.put(f.data);
                    in_flight.fetch_sub(1, Relaxed);
                }
            })
            .expect("thread");
        Magnifier { state, tap }
    }

    /// For [`crate::engine::Engine::set_tap`].
    pub fn tap(&self) -> Tap {
        self.tap.clone()
    }

    pub fn set(&self, want: Option<Want>) {
        let mut st = self.state.lock().unwrap();
        if st.want != want {
            // Other bands: start over (a new factor alone keeps the filters).
            let same = matches!((&st.want, &want), (Some(a), Some(b)) if (&a.methods, a.original, a.scale) == (&b.methods, b.original, b.scale));
            if !same {
                (st.live, st.every) = (None, 1);
                st.status.clear();
            }
            // Switched on again: hold the head where it is then.
            if !st.want.as_ref().is_some_and(|w| w.stabilise) {
                st.stab = Stabiliser::default();
            }
            st.want = want;
        }
    }

    /// The latest magnified picture into `picture`; false: none yet.
    pub fn show(&self, picture: &mut Picture) -> bool {
        let st = self.state.lock().unwrap();
        match (&st.want, &st.live) {
            (Some(_), Some((_, _, _, live))) if st.produced > 0 => {
                let (w, h) = live.size;
                live.show(picture.rgb16(w, h));
                true
            }
            _ => false,
        }
    }

    /// The face tracker's latest face (`n` counts them; `None`: no face).
    pub fn set_face(&self, n: u64, face: Option<Arc<crate::face::Face>>) {
        let mut st = self.state.lock().unwrap();
        if st.face.as_ref().map(|f| f.0) != Some(n) || face.is_none() {
            st.face = face.map(|f| (n, Instant::now(), f));
        }
    }

    pub fn status(&self) -> String {
        self.state.lock().unwrap().status.clone()
    }

    /// Panels, panel size and head stabilisation matrix of the picture
    /// shown (`None`: none yet).
    pub fn geometry(&self) -> Option<(usize, (u32, u32), [f32; 6])> {
        let st = self.state.lock().unwrap();
        st.live.as_ref().filter(|_| st.want.is_some() && st.produced > 0).map(|l| (l.3.panels, l.3.panel_size, l.3.warp()))
    }

    /// Panels of the picture shown (0: none yet).
    pub fn panels(&self) -> usize {
        let st = self.state.lock().unwrap();
        st.live.as_ref().filter(|_| st.want.is_some() && st.produced > 0).map_or(0, |l| l.3.panels)
    }
}

impl State {
    /// One camera frame; returns a submission to wait for (queue depth).
    fn frame(&mut self, gpu: &Arc<Gpu>, f: &Frame, skipped: u64) -> Option<wgpu::SubmissionIndex> {
        let want = self.want.clone()?;
        // The camera's rate from ids and times (robust to skipped frames).
        let t = if f.timestamp_ns > 0 { f.timestamp_ns } else { self.epoch.get_or_insert_with(Instant::now).elapsed().as_nanos() as u64 };
        if let Some((id, l)) = self.last {
            let n = f.id.wrapping_sub(id);
            let dt = t.wrapping_sub(l) as f64 / 1e9 / n.max(1) as f64;
            if n > 0 && n < 1000 && dt > 0.0 && dt < 1.0 {
                self.dt = if self.count == 0 { dt } else { 0.95 * self.dt + 0.05 * dt };
                self.count += 1;
            } else {
                (self.count, self.live) = (0, None);
            }
        }
        self.last = Some((f.id, t));
        if self.count < 16 {
            self.status = "Nagyítás: a kamera ütemének mérése…".into();
            return None;
        }
        if want.methods.is_empty() {
            return None;
        }
        self.every = self.every.max(1);
        if f.id % self.every != 0 {
            return None;
        }
        let fps = 1.0 / self.dt / self.every as f64;
        if want.top() >= fps / 2.0 {
            self.live = None;
            self.status = if self.every > 1 {
                format!("A GPU csak minden {}. képet győzi ({fps:.1} kép/s), ehhez a {} Hz-es sávhatár túl magas. Kisebb felbontás vagy kevesebb sáv kell.", self.every, want.top())
            } else {
                format!("A {} Hz-es sávhatár ehhez a kamerához ({fps:.1} kép/s) túl magas: a képfrekvencia fele alatt kell lennie.", want.top())
            };
            return None;
        }
        let src = Source::from_frame(f)?;
        let bayer = src.kind == Kind::Bayer;
        let mut step = want.scale.clamp(1, 8);
        if bayer && step > 1 {
            step = step.next_multiple_of(2);
        }
        while src.width.max(src.height) / step > MAX_SIDE && step < 8 {
            step += if bayer { 2 } else { 1 };
        }
        let key = format!("{}x{}|{:?}|{}|{step}|{}", src.width, src.height, src.kind, src.wide, self.every);
        if !self.live.as_ref().is_some_and(|(k, r, _, _)| *k == key && (fps / r - 1.0).abs() < 0.1) {
            self.live = Some((key, fps, Instant::now(), Live::new(gpu.clone(), &src, step, &want.methods, want.original, fps)));
            (self.produced, self.skipped_at, self.mask_now) = (0, skipped, 0);
            self.pending.clear();
        }
        let (_, rate, since, live) = self.live.as_mut()?;
        live.set_gain(want.gain);
        // The face's skin: a recent face of this picture's size, else none.
        let face = self.face.as_ref().filter(|(_, t, f)| t.elapsed().as_secs_f32() < 0.5 && (f.width, f.height) == (src.width, src.height));
        let mask = match (want.face_mask, face) {
            (false, _) => 0,
            (true, None) => u64::MAX,
            (true, Some((n, _, _))) => n + 1,
        };
        // Head stabilisation, from the same face.
        if (src.width, src.height) != self.stab_size {
            (self.stab, self.stab_size) = (Stabiliser::default(), (src.width, src.height));
        }
        let warp = if want.stabilise {
            let pose = face.map(|(_, _, f)| Pose { cx: f.roi.cx, cy: f.roi.cy, size: f.roi.size, angle: f.roi.angle });
            let cutoff = (want.bottom() / 4.0).clamp(0.02, 0.5);
            self.stab.step(pose, 1.0 / fps, cutoff, step as f32)
        } else {
            crate::gpu_magnify::NO_WARP
        };
        live.set_warp(warp);
        if mask != self.mask_now {
            let (w, h) = live.panel_size;
            match (mask, face) {
                (0, _) => live.set_face(None),
                (_, Some((_, _, f))) => live.set_face(Some(&crate::face::skin_mask(f, w as usize, h as usize, step as f32))),
                _ => live.set_face(Some(&vec![0.0; (w * h) as usize])),
            }
            self.mask_now = mask;
        }
        self.pending.push_back(live.process(&src));
        self.produced += 1;
        let ((w, h), panels, rate) = (live.panel_size, live.panels, *rate);
        let secs = since.elapsed().as_secs_f64();
        let settle = (3.0 / want.bottom()).round();
        let lost = skipped - self.skipped_at;
        let stab = match (want.stabilise, self.stab.offset()) {
            (false, _) => String::new(),
            (true, None) => ", fejstabilizálás: nincs arc".into(),
            (true, Some((d, a))) => format!(", fejstabilizálás: {d:.0} px, {a:+.1}°"),
        };
        self.status = format!(
            "Nagyítás: {panels} panel, {w}×{h} képpont, {rate:.1} kép/s ({}){}{}{stab}",
            if self.every > 1 { format!("a kamera minden {}. képe, többet a GPU nem győz", self.every) } else { "a kamera minden képe".into() },
            if lost > 0 { format!(", {lost} kép kimaradt") } else { String::new() },
            if secs < settle { format!(", a szűrők beállnak ({secs:.0} / {settle:.0} s)") } else { String::new() }
        );
        // The GPU does not keep up: every k-th frame, regularly.
        if secs > 2.0 && lost * 100 > self.produced * self.every && self.every < 16 {
            self.every += 1;
            self.live = None;
        }
        if self.pending.len() > IN_FLIGHT { self.pending.pop_front() } else { None }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Panel position (`step` pixels each) of a picture point through the
    /// matrix: where the output pixel showing the point reads from.
    fn read_at(m: [f32; 6], x: f32, y: f32, step: f32) -> (f32, f32) {
        let (qx, qy) = (x / step - 0.5, y / step - 0.5);
        ((m[0] * qx + m[1] * qy + m[2] + 0.5) * step, (m[3] * qx + m[4] * qy + m[5] + 0.5) * step)
    }

    #[test]
    fn stabiliser_holds_the_head() {
        let mut st = Stabiliser::default();
        let r = Pose { cx: 500.0, cy: 400.0, size: 300.0, angle: 0.05 };
        st.step(Some(r), 1.0 / 120.0, 0.2, 2.0);
        // The head moves, turns 5° and comes nearer by 10%.
        let t = Pose { cx: 530.0, cy: 385.0, size: 330.0, angle: 0.05 + 5f32.to_radians() };
        let mut m = crate::gpu_magnify::NO_WARP;
        for _ in 0..120 * 30 {
            m = st.step(Some(t), 1.0 / 120.0, 0.2, 2.0);
        }
        // A point of the face (right eye, say) at the reference pose and
        // where it is now: the output shows it where it was.
        let (ux, uy) = (-0.2f32, -0.1f32);
        let at = |p: Pose| {
            let (s, c) = p.angle.sin_cos();
            let (a, b) = (ux * p.size, uy * p.size);
            (p.cx + a * c - b * s, p.cy + a * s + b * c)
        };
        let (then, now) = (at(r), at(t));
        let (x, y) = read_at(m, then.0, then.1, 2.0);
        assert!((x - now.0).abs() < 0.05 && (y - now.1).abs() < 0.05, "{x} {y} vs {now:?}");
    }

    #[test]
    fn stabiliser_does_not_pass_the_jitter() {
        // A still head, the tracker's centre jittering by ±1 px (new value
        // 25 times a second, held for the 120 fps frames in between).
        let mut st = Stabiliser::default();
        let (mut seed, mut target) = (12345u64, 0f32);
        let (mut xs, mut ins) = (Vec::new(), Vec::new());
        for i in 0..120 * 60 {
            if i % 5 == 0 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                target = (seed >> 33) as f32 / (1u64 << 31) as f32 * 2.0 - 1.0;
            }
            let m = st.step(Some(Pose { cx: 500.0 + target, cy: 400.0, size: 300.0, angle: 0.0 }), 1.0 / 120.0, 0.2, 1.0);
            if i >= 120 * 20 {
                (xs.push(m[2]), ins.push(target));
            }
        }
        // Power in the pulse band (0.8–1.5 Hz), output over input.
        let band = |v: &[f32]| {
            let n = v.len();
            let mut p = 0.0;
            for k in (0.8 * n as f32 / 120.0) as usize..=(1.5 * n as f32 / 120.0) as usize {
                let (mut re, mut im) = (0f32, 0f32);
                for (j, x) in v.iter().enumerate() {
                    let ph = std::f32::consts::TAU * (k * j) as f32 / n as f32;
                    (re, im) = (re + x * ph.cos(), im - x * ph.sin());
                }
                p += re * re + im * im;
            }
            p
        };
        let ratio = (band(&xs) / band(&ins)).sqrt();
        // Two stages at 0.2 Hz: about (0.2 / 1.15)² ≈ 1/33 in amplitude.
        assert!(ratio < 1.0 / 20.0, "in-band jitter passed: {ratio}");
        eprintln!("a sávba jutó remegés: {:.3}×", ratio);
    }
}
