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

    pub fn status(&self) -> String {
        self.state.lock().unwrap().status.clone()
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
            (self.produced, self.skipped_at) = (0, skipped);
            self.pending.clear();
        }
        let (_, rate, since, live) = self.live.as_mut()?;
        live.set_gain(want.gain);
        self.pending.push_back(live.process(&src));
        self.produced += 1;
        let ((w, h), panels, rate) = (live.panel_size, live.panels, *rate);
        let secs = since.elapsed().as_secs_f64();
        let settle = (3.0 / want.bottom()).round();
        let lost = skipped - self.skipped_at;
        self.status = format!(
            "Nagyítás: {panels} panel, {w}×{h} képpont, {rate:.1} kép/s ({}){}{}",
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
