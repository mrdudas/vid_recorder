//! Live motion magnification of every camera frame, not only the live
//! view's 25 per second: the engine's tap hands a copy of each frame to a
//! worker thread, which queues it on the window's GPU (`gpu_magnify::Live`).
//! The live view copies the latest magnified picture into its texture.
//! Lagging frames are skipped by the tap; the recording never waits.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::sync_channel;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use eframe::egui_wgpu::wgpu;

use crate::engine::Tap;
use crate::frame::{BufferPool, Frame};
use crate::gpu_magnify::Live;
use crate::gpu_view::{Gpu, Kind, Picture, Source};
use crate::magnify::Band;

/// Largest side of the magnified picture (reduced by whole steps).
const MAX_SIDE: u32 = 1024;
/// Frames on their way to the worker before the tap skips.
const DEPTH: usize = 4;
/// GPU submissions in flight before the worker waits.
const IN_FLIGHT: usize = 2;

/// What to magnify.
#[derive(Clone, PartialEq, Debug)]
pub struct Want {
    pub phase: bool,
    pub lo: f64,
    pub hi: f64,
    pub alpha: f32,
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
            // A new band: start over (a new factor alone keeps the filters).
            let same_band = matches!((&st.want, &want), (Some(a), Some(b)) if (a.phase, a.lo, a.hi) == (b.phase, b.lo, b.hi));
            if !same_band {
                st.live = None;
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
        let fps = 1.0 / self.dt;
        if want.hi >= fps / 2.0 {
            self.live = None;
            self.status = format!("A {}–{} Hz-es sáv ehhez a kamerához ({fps:.1} kép/s) túl gyors: a felső határnak a képfrekvencia fele alatt kell lennie.", want.lo, want.hi);
            return None;
        }
        let src = Source::from_frame(f)?;
        let bayer = src.kind == Kind::Bayer;
        let mut step = if bayer { 2 } else { 1 };
        while src.width.max(src.height) / step > MAX_SIDE && step < 8 {
            step += if bayer { 2 } else { 1 };
        }
        let key = format!("{}x{}|{:?}|{}|{step}", src.width, src.height, src.kind, src.wide);
        if !self.live.as_ref().is_some_and(|(k, r, _, _)| *k == key && (fps / r - 1.0).abs() < 0.1) {
            let band = Band { lo: want.lo, hi: want.hi, alpha: want.alpha };
            self.live = Some((key, fps, Instant::now(), Live::new(gpu.clone(), &src, step, want.phase, band, fps)));
            (self.produced, self.skipped_at) = (0, skipped);
            self.pending.clear();
        }
        let (_, rate, since, live) = self.live.as_mut()?;
        live.set_alpha(want.alpha);
        self.pending.push_back(live.process(&src));
        self.produced += 1;
        let (w, h) = live.size;
        let secs = since.elapsed().as_secs_f64();
        let settle = (3.0 / want.lo).round();
        let lost = skipped - self.skipped_at;
        self.status = format!(
            "Nagyítás: {w}×{h} képpont, {rate:.1} kép/s (a kamera minden képe){}{}",
            if lost > 0 { format!(", {lost} kép kimaradt (a GPU nem győzte)") } else { String::new() },
            if secs < settle { format!(", a szűrők beállnak ({secs:.0} / {settle:.0} s)") } else { String::new() }
        );
        if self.pending.len() > IN_FLIGHT { self.pending.pop_front() } else { None }
    }
}
