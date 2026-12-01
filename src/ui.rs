//! GUI: main page (scenario select, record start/end, preview) and settings
//! page (edit, try and save scenarios). Preview refreshes at most 25 fps.

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering::Relaxed;
use std::time::{Duration, Instant};

use eframe::egui;

use crate::camera::{self as cam, Geometry, Limits, Mode, Ranges};
use crate::encoder;
use crate::{gpu_magnify, live_magnify};
use crate::engine::{Engine, PREVIEW_INTERVAL, RecordingInfo};
use crate::probe::{self, Level, Verdict};
use crate::frame::{Frame, PixelFormat};
use crate::lut::{self, Lut};
use crate::recordings::{self, ExportSettings, Job, JobState, MediaInfo, Recording, Still};
use crate::scenario::{self, Device, Scenario, View};
use crate::dark::{self, Dark};
use crate::stack::{self, Stacker};
use crate::gpu_view;

/// Loaded preview LUT: file name and LUT.
struct PreviewLut {
    name: String,
    lut: std::sync::Arc<Lut>,
}

/// A decoded recording frame ready for the GPU: samples and 1D table.
struct Pic {
    src: gpu_view::Source<'static>,
    table: std::sync::Arc<Vec<f32>>,
}

/// Preview images are downscaled to at most this width.
const PREVIEW_MAX_WIDTH: usize = 960;

#[derive(Clone, Copy, PartialEq)]
enum Page {
    Main,
    /// The settings window is open (crops edit the edited scenario).
    Settings,
}

/// Magnification methods of `export` and their labels.
const MAGNIFY: [(&str, &str); 5] = [
    ("phase", "Fázisalapú mozgás (pulzus, légzés)"),
    ("tremor", "Tremor (3–5, 5–8, 8–12 Hz)"),
    ("linear", "Lineáris Euler-mozgás (pulzus, légzés)"),
    ("broadband", "Szélessávú mozgás (szűretlen)"),
    ("colour", "Színváltozás a bőrön (pulzus)"),
];

/// Live magnification (`View::live_magnify`): id, label, method (0 phase,
/// 1 linear, 2 colour), band [Hz] and factor (as `export`'s methods).
const LIVE_MAGNIFY: [(&str, &str, u8, f64, f64, f32); 8] = [
    ("phase-pulse", "Fázisalapú mozgás – pulzus (0,8–1,5 Hz)", 0, 0.8, 1.5, 30.0),
    ("phase-breath", "Fázisalapú mozgás – légzés (0,15–0,5 Hz)", 0, 0.15, 0.5, 20.0),
    ("tremor-3", "Tremor 3–5 Hz", 0, 3.0, 5.0, 30.0),
    ("tremor-5", "Tremor 5–8 Hz", 0, 5.0, 8.0, 30.0),
    ("tremor-8", "Tremor 8–12 Hz", 0, 8.0, 12.0, 30.0),
    ("linear-pulse", "Lineáris mozgás – pulzus (0,8–1,5 Hz)", 1, 0.8, 1.5, 25.0),
    ("linear-breath", "Lineáris mozgás – légzés (0,15–0,5 Hz)", 1, 0.15, 0.5, 15.0),
    ("colour-pulse", "Színváltozás a bőrön – pulzus (0,8–1,5 Hz)", 2, 0.8, 1.5, 80.0),
];

/// Focus peaking colours (`View::peaking_colour`).
const PEAKING_COLOURS: [(&str, [u8; 3]); 5] = [
    ("piros", [255, 40, 40]),
    ("sárga", [255, 230, 0]),
    ("kék", [40, 120, 255]),
    ("zöld", [40, 255, 80]),
    ("fehér", [255, 255, 255]),
];

/// Recordings list (left panel) and exports.
#[derive(Default)]
struct RecPage {
    list: Vec<Recording>,
    /// Waiting exports, the running one, and finished ones' results.
    queue: std::collections::VecDeque<(PathBuf, ExportSettings)>,
    job: Option<Job>,
    log: Vec<(bool, String)>,
    loaded: bool,
    refreshed: Option<Instant>,
    /// Folders added by hand (besides the scenarios' output folders).
    folders: Vec<PathBuf>,
    /// The open recording card, and the one waiting for delete confirmation.
    expanded: Option<PathBuf>,
    confirm_delete: Option<PathBuf>,
    viewer: Option<Viewer>,
    /// Opened while its file was still being closed: plays once closed
    /// (an unclosed file has no length yet).
    play_after_close: Option<PathBuf>,
}

/// Extra folders on the recordings page, one path per line.
const FOLDERS_FILE: &str = "recording_folders.txt";
/// Name of the active scenario, loaded again at the next start.
const ACTIVE_FILE: &str = "active_scenario.txt";

/// Browses one video: the frame at `t` is decoded on a worker thread.
struct Viewer {
    path: PathBuf,
    info: MediaInfo,
    t: f64,
    /// Time of the frame on screen / being decoded.
    shown: Option<f64>,
    busy: Option<std::sync::mpsc::Receiver<Result<Pic, String>>>,
    picture: Option<gpu_view::Picture>,
    error: Option<String>,
    /// Real frame rate from the timestamp CSV (the container's may differ).
    real_fps: Option<f64>,
    /// Running playback.
    player: Option<Player>,
    /// Tagged frames (from the CSV): frame index, tags.
    tags: Vec<(usize, Vec<String>)>,
}

/// Plays a video at 25 pictures per second of real time: ffmpeg decodes on
/// a worker thread, which paces the pictures.
struct Player {
    rx: std::sync::mpsc::Receiver<(f64, Result<Pic, String>)>,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
}

impl Player {
    /// From `t0` seconds of video; `speed`: real seconds per video second.
    fn start(path: PathBuf, info: MediaInfo, t0: f64, speed: f64) -> Player {
        // At most 25 pictures per real second: every frame of a slow
        // camera, a subset of a fast one (in video time: 25 · speed).
        let rate = (25.0 * speed).min(info.fps);
        let (tx, rx) = std::sync::mpsc::sync_channel(2);
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let quit = stop.clone();
        std::thread::spawn(move || {
            let mut d = match recordings::Decoder::open(&path, &info, t0, PREVIEW_MAX_WIDTH as u32, Some(rate), None) {
                Ok(d) => d,
                Err(e) => {
                    let _ = tx.send((t0, Err(e)));
                    return;
                }
            };
            let start = Instant::now();
            let mut n = 0u64;
            while !quit.load(Relaxed) {
                let Some(f) = d.next() else { break };
                let due = start + Duration::from_secs_f64(n as f64 / rate * speed);
                if let Some(w) = due.checked_duration_since(Instant::now()) {
                    std::thread::sleep(w);
                }
                if tx.send((t0 + n as f64 / rate, f.and_then(still_pic))).is_err() {
                    break;
                }
                n += 1;
            }
        });
        Player { rx, stop }
    }
}

impl Drop for Player {
    fn drop(&mut self) {
        self.stop.store(true, Relaxed);
    }
}

/// CPU, memory and disk, refreshed once a second.
struct SysInfo {
    sys: sysinfo::System,
    at: Option<Instant>,
    cpu: f32,
    mem: (u64, u64),
    /// Free and total bytes on the recording disk.
    disk: Option<(u64, u64)>,
}

pub struct App {
    engine: Engine,
    dir: PathBuf,
    scenarios: Vec<Scenario>,
    page: Page,
    /// Working copy on the settings page.
    edit: Scenario,
    extra_json: String,
    rec_name: String,
    recording: Option<Rec>,
    /// Running recording test (settings page) and its last result.
    test: Option<(probe::Test, Scenario)>,
    test_secs: f64,
    test_result: Option<Verdict>,
    /// Camera discovery: modes still to test, results so far, and the
    /// scenario to return to afterwards (`Some` while discovery runs).
    probe_queue: std::collections::VecDeque<Scenario>,
    probe_results: Vec<(Scenario, Verdict)>,
    probe_base: Option<Scenario>,
    message: String,
    /// The GPU pipeline (wgpu renderer) and the live picture on it.
    gpu: Option<std::sync::Arc<gpu_view::Gpu>>,
    picture: Option<gpu_view::Picture>,
    lut_dir: PathBuf,
    lut: Option<PreviewLut>,
    /// Cameras offered on the settings page (refreshed on request).
    devices: Vec<Device>,
    /// Camera limits for the device they were read from (or why not).
    limits: Option<(Device, Result<Limits, String>)>,
    /// Read the limits on the next frame (after the message is shown).
    limits_pending: bool,
    /// Modes the camera reported or accepted when opened (or why not).
    modes: Option<(Device, Result<Vec<Mode>, String>)>,
    /// Geometry of the camera last applied (kept while it is away).
    geometry: Option<(Device, Geometry)>,
    /// Size of the last preview frame (camera pixels).
    frame_size: (u32, u32),
    /// Its crop offset on the sensor.
    frame_pos: (u32, u32),
    /// Crop selection being dragged on the preview.
    crop_drag: Option<CropDrag>,
    /// Camera target brightness while its slider is dragged.
    light_drag: Option<f64>,
    /// Exposure and gain while their sliders are dragged (by hand).
    sensor_drag: Option<(f64, f64)>,
    rec: RecPage,
    /// Screenshot mode (`vid_recorder screenshots`).
    shots: Option<Shots>,
    sys: SysInfo,
    /// The last finished recording (closing state, losses).
    last_rec: Option<(PathBuf, std::sync::Arc<crate::recorder::RecStats>)>,
    /// Result of each export started in this session: output or error.
    export_result: std::collections::BTreeMap<PathBuf, Result<PathBuf, String>>,
    confirm_delete_scenario: bool,
    /// What the camera changed at the last apply to stay within its limits.
    fit_notes: Vec<String>,
    /// Settings the camera refused (not tried again until they change).
    failed: Option<Scenario>,
    /// Spacing set up (first frame).
    styled: bool,
    /// Preview averaging and the settings it runs with (a change restarts it).
    stacker: Stacker,
    stack_settings: Option<(String, stack::Settings)>,
    /// Live motion magnification (every camera frame) and whether the
    /// engine's tap feeds it.
    mag: Option<live_magnify::Magnifier>,
    mag_on: bool,
    /// Panels of the magnified picture shown (more than one: a grid, shown
    /// without the sensor canvas).
    mag_panels: usize,
    /// Panels, panel size and stabilisation of the magnified picture shown.
    mag_geom: Option<(usize, (u32, u32), [f32; 6])>,
    /// Focus aid: the point (0..1 of the picture), the measured square
    /// [picture pixels], the sharpness record and what it belongs to.
    focus_at: (f32, f32),
    focus_side: u32,
    focus: crate::focus::Meter,
    /// The face tracker's thread (started when first switched on).
    face: Option<crate::face::Worker>,
    focus_key: String,
    /// Dark frame of a scenario (loaded once per name; `None`: has none).
    dark: Option<(String, Option<std::sync::Arc<Dark>>)>,
    /// Dark frames being taken, and how many to take.
    dark_capture: Option<dark::Capture>,
    dark_frames: u32,
    /// The live view's settings in the right sidebar (hideable).
    right_open: bool,
    /// Tags known to the system (the tag bar, in order), the one being
    /// typed, and the moment tagged last (shown as feedback).
    tags: Vec<String>,
    tag_text: String,
    tag_note: String,
    /// Scopes under the live view: on, which (waveform, parade, histogram,
    /// vectorscope), the look on the CPU, the latest counts and their images.
    scopes_on: bool,
    scope_sel: [bool; 4],
    /// The waveforms and the histogram show the sensor's linear signal
    /// instead of the displayed picture.
    scope_sensor: bool,
    scope_grade: Option<crate::scopes::Grade>,
    scope_data: Option<crate::scopes::Data>,
    scope_new: bool,
    scope_tex: [Option<egui::TextureHandle>; 3],
}

/// A running recording on the main page.
struct Rec {
    info: RecordingInfo,
    started: Instant,
    paused_since: Option<Instant>,
    paused_total: Duration,
    /// Camera losses counted before the recording started.
    lost_before: u64,
}

impl Rec {
    /// Recorded time, pauses excluded.
    fn elapsed(&self) -> Duration {
        let paused = self.paused_total + self.paused_since.map_or(Duration::ZERO, |p| p.elapsed());
        self.started.elapsed().saturating_sub(paused)
    }

    fn set_paused(&mut self, pause: bool) {
        match (pause, self.paused_since) {
            (true, None) => self.paused_since = Some(Instant::now()),
            (false, Some(p)) => {
                self.paused_total += p.elapsed();
                self.paused_since = None;
            }
            _ => return,
        }
        self.info.stats.paused.store(pause, Relaxed);
    }
}

/// Camcorder-style mark in the preview's corner: blinking red "● REC" (or
/// "⏸ PAUSE") and the recorded time.
fn rec_badge(painter: &egui::Painter, rect: egui::Rect, r: &Rec) {
    let t = r.elapsed().as_secs();
    let time = format!("{:02}:{:02}:{:02}", t / 3600, t / 60 % 60, t % 60);
    let blink = r.started.elapsed().as_millis() % 1000 < 600;
    let font = egui::FontId::proportional(20.0);
    let at = rect.left_top() + egui::vec2(14.0, 12.0);
    let bg = egui::Rect::from_min_size(at - egui::vec2(8.0, 4.0), egui::vec2(190.0, 32.0));
    painter.rect_filled(bg, 6.0, egui::Color32::from_black_alpha(140));
    let (label, color) = if r.paused_since.is_some() {
        ("⏸ PAUSE", egui::Color32::from_rgb(255, 190, 0))
    } else {
        ("● REC", egui::Color32::from_rgb(255, 40, 40))
    };
    if blink {
        painter.text(at, egui::Align2::LEFT_TOP, label, font.clone(), color);
    }
    painter.text(at + egui::vec2(96.0, 0.0), egui::Align2::LEFT_TOP, time, font, egui::Color32::WHITE);
}

/// Edges of the crop selection held by the mouse (all four: moving it).
#[derive(Clone, Copy)]
struct Grab {
    l: bool,
    r: bool,
    t: bool,
    b: bool,
}

/// A crop selection being dragged, in sensor pixels.
struct CropDrag {
    /// `None`: a new selection drawn from `from`.
    grab: Option<Grab>,
    from: egui::Pos2,
    start: egui::Rect,
    sel: egui::Rect,
}

/// USB3 Vision (if one is connected), every UVC camera, and the simulator.
fn find_devices() -> Vec<Device> {
    let mut v = Vec::new();
    if crate::u3v::list().is_ok_and(|l| !l.is_empty()) {
        v.push(Device::U3v);
    }
    v.extend(crate::uvc::list().into_iter().map(|name| Device::Uvc { name }));
    v.push(Device::Sim);
    v
}

impl App {
    pub fn new(engine: Engine, dir: PathBuf, lut_dir: PathBuf) -> Self {
        let mut scenarios = scenario::load_all(&dir);
        if scenarios.is_empty() {
            let s = Scenario::default();
            let _ = scenario::save(&dir, &s);
            scenarios.push(s);
        }
        // The scenario that was active at the last exit.
        let last = std::fs::read_to_string(ACTIVE_FILE).unwrap_or_default();
        let edit = scenarios.iter().find(|s| s.name == last.trim()).unwrap_or(&scenarios[0]).clone();
        let mut app = App {
            engine,
            dir,
            extra_json: extra_to_json(&edit),
            edit,
            scenarios,
            page: Page::Main,
            rec_name: String::new(),
            recording: None,
            test: None,
            test_secs: 5.0,
            test_result: None,
            probe_queue: Default::default(),
            probe_results: Vec::new(),
            probe_base: None,
            message: String::new(),
            gpu: None,
            picture: None,
            lut_dir,
            lut: None,
            devices: find_devices(),
            limits: None,
            limits_pending: false,
            modes: None,
            geometry: None,
            frame_size: (0, 0),
            frame_pos: (0, 0),
            crop_drag: None,
            light_drag: None,
            sensor_drag: None,
            rec: RecPage::default(),
            shots: None,
            last_rec: None,
            sys: SysInfo { sys: sysinfo::System::new(), at: None, cpu: 0.0, mem: (0, 0), disk: None },
            export_result: Default::default(),
            confirm_delete_scenario: false,
            fit_notes: Vec::new(),
            failed: None,
            styled: false,
            stacker: Stacker::new(),
            stack_settings: None,
            mag: None,
            mag_on: false,
            mag_panels: 0,
            mag_geom: None,
            focus_at: (0.5, 0.5),
            focus_side: 256,
            focus: Default::default(),
            face: None,
            focus_key: String::new(),
            dark: None,
            dark_capture: None,
            dark_frames: 32,
            right_open: true,
            tags: crate::tags::load(),
            tag_text: String::new(),
            tag_note: String::new(),
            scopes_on: false,
            scope_sel: [true; 4],
            scope_sensor: false,
            scope_grade: None,
            scope_data: None,
            scope_new: false,
            scope_tex: Default::default(),
        };
        let first = app.edit.clone();
        app.apply(&first);
        app
    }

    /// Draw the pictures on the GPU (the wgpu renderer of eframe).
    pub fn with_gpu(mut self, rs: Option<&eframe::egui_wgpu::RenderState>) -> Self {
        self.gpu = rs.map(gpu_view::Gpu::new);
        self
    }

    /// Screenshot mode: every scenario runs on the simulated camera (not
    /// saved), the pages are walked through and saved as PNG into `dir`.
    /// With `camera` the scenarios' own cameras are used and a longer walk
    /// exercises crop, pause, limits, averaging and dark calibration; its
    /// recording and dark frame are left for checking.
    pub fn screenshots(mut self, dir: PathBuf, camera: bool, uvc: bool) -> Self {
        if !camera || uvc {
            for s in &mut self.scenarios {
                s.device = Device::Sim;
            }
            self.edit.device = Device::Sim;
        }
        let steps: &'static [Shot] = if uvc { &UVC_SHOTS } else if camera { &CAMERA_SHOTS } else { &SHOTS };
        // Set first: a walk must not change the active scenario on disk.
        self.shots = Some(Shots { dir, steps, cleanup: !camera && !uvc, step: 0, started: None, pending: None });
        let first = self.scenarios[0].clone();
        self.apply(&first);
        self
    }

    /// Crop the page's scenario to the centre `w`×`h` (screenshot walk).
    fn crop_centre(&mut self, w: f32, h: f32) {
        let Some(g) = self.geometry() else { return };
        let sensor = egui::vec2(g.sensor.0 as f32, g.sensor.1 as f32);
        let min = egui::vec2(g.min_size.0 as f32, g.min_size.1 as f32);
        let sel = egui::Rect::from_center_size((sensor / 2.0).to_pos2(), egui::vec2(w, h));
        self.crop_to(sel, g.step, min, sensor);
    }

    /// Make `s` the active scenario: the camera switches to it, the main
    /// and the settings page both show it, and it is loaded at the next start.
    fn apply(&mut self, s: &Scenario) {
        if self.edit.name != s.name {
            self.confirm_delete_scenario = false;
        }
        self.extra_json = extra_to_json(s);
        if self.shots.is_none() {
            let _ = std::fs::write(ACTIVE_FILE, &s.name);
        }
        self.message = match self.run(s.clone()) {
            Ok(()) if self.fit_notes.is_empty() => format!("Szcenárió aktív: {}", s.name),
            Ok(()) => format!("Szcenárió aktív: {} – a kamera határai miatt: {}", s.name, self.fit_notes.join("; ")),
            Err(e) if self.engine.waiting_for_camera() => format!("Nincs kamera ({e}). Várakozás a csatlakozásra…"),
            Err(e) => format!("Hiba: {e}"),
        };
    }

    /// Run `s` on the camera, fitted to what the camera allows. The edited
    /// scenario always mirrors what runs (two states: running and saved).
    /// Refused: back to what ran before.
    fn run(&mut self, mut s: Scenario) -> Result<(), String> {
        let before = self.engine.scenario.clone();
        let rec_note = fit_recording(&mut s);
        match self.engine.apply_fit(&mut s) {
            Ok(mut notes) => {
                notes.extend(rec_note);
                self.fit_notes = notes;
                self.edit = s;
                self.failed = None;
                Ok(())
            }
            Err(e) => {
                self.fit_notes.clear();
                if self.engine.waiting_for_camera() {
                    // Runs as soon as the camera is back.
                    self.edit = s.clone();
                } else if let Some(mut b) = before.filter(|b| *b != s) {
                    let _ = self.engine.apply_fit(&mut b);
                    self.edit = b;
                }
                self.failed = Some(s);
                Err(e)
            }
        }
    }

    /// Settings window: every change goes to the camera at once (after a
    /// drag is released); what the camera changed is shown.
    fn commit_edit(&mut self, ctx: &egui::Context) {
        if self.engine.is_recording() || self.test.is_some() || ctx.input(|i| i.pointer.any_down()) {
            return;
        }
        let mut s = self.edit.clone();
        // Extra features only when their JSON is complete.
        let text = self.extra_json.trim();
        match serde_json::from_str(if text.is_empty() { "{}" } else { text }) {
            Ok(m) => s.camera.extra = m,
            Err(_) => return,
        }
        if let Some(a) = &self.engine.scenario {
            s.view = a.view.clone();
        }
        // Exposure and gain by hand, or the program's loop settings: to the
        // streaming camera, no restart. Under the program's loop exposure
        // and gain are its own.
        if let Some(a) = self.engine.scenario.clone()
            && a.device == s.device
            && !a.camera.auto_exposure
            && !s.camera.auto_exposure
            && a.camera.program == s.camera.program
            && light_only(&a.camera, &s.camera)
        {
            if s.camera.program {
                (s.camera.exposure_us, s.camera.gain_db) = (a.camera.exposure_us, a.camera.gain_db);
            } else if (s.camera.exposure_us, s.camera.gain_db) != (a.camera.exposure_us, a.camera.gain_db) {
                match self.engine.live_light(Some(s.camera.exposure_us), Some(s.camera.gain_db), None) {
                    Ok((e, g, _)) => {
                        (s.camera.exposure_us, s.camera.gain_db) = (e, g);
                        self.message = format!("Szenzor: {e:.0} µs, {g:.1} dB");
                    }
                    Err(e) => self.message = format!("Szenzor: {e}"),
                }
            }
            if let Some(r) = self.engine.scenario.as_mut() {
                let c = &mut r.camera;
                (c.metering, c.program_target, c.program_rate) = (s.camera.metering, s.camera.program_target, s.camera.program_rate);
            }
            self.edit.camera = s.camera.clone();
        }
        // A UVC camera: one of its own modes. Its modes are read first
        // (on a device switch the old format and size rarely fit).
        let mut mode_note = None;
        if matches!(s.device, Device::Uvc { .. }) {
            match &self.modes {
                Some((d, Ok(m))) if *d == s.device => mode_note = fit_mode(&mut s, m),
                Some((d, Err(_))) if *d == s.device => {}
                _ => return,
            }
        }
        if s.name.trim().is_empty() || self.engine.scenario.as_ref() == Some(&s) || self.failed.as_ref() == Some(&s) {
            return;
        }
        // Only the auto exposure target: written to the streaming camera.
        if let Some(a) = &self.engine.scenario
            && a.device == s.device
            && a.camera.auto_exposure
            && a.camera != s.camera
            && (scenario::CameraSettings { auto_target: s.camera.auto_target, ..a.camera.clone() }) == s.camera
            && self.engine.live(Some(s.camera.auto_target), None).is_ok()
        {
            self.message = format!("Kamera célfényerő: {:.0}%", s.camera.auto_target);
        }
        if self.engine.scenario.as_ref().is_some_and(|a| a.device == s.device && a.camera == s.camera) {
            if let Some(n) = fit_recording(&mut s) {
                self.message = n;
            }
            self.engine.update_meta(&s);
            self.edit = s;
            return;
        }
        let result = self.run(s);
        if result.is_ok() {
            self.fit_notes.splice(0..0, mode_note);
        }
        self.message = match result {
            Ok(()) if self.fit_notes.is_empty() => "Beállítva.".into(),
            Ok(()) => format!("A kamera határai miatt: {}", self.fit_notes.join("; ")),
            Err(e) if self.engine.waiting_for_camera() => format!("Nincs kamera ({e}). Várakozás a csatlakozásra…"),
            Err(e) => format!("A kamera nem fogadta el: {e}. Visszaállítva."),
        };
    }

    /// What the edited camera allows (only while it is the running one).
    fn ranges(&self) -> Option<Ranges> {
        self.engine.scenario.as_ref().filter(|a| a.device == self.edit.device).and(self.engine.ranges())
    }

    /// Unplugged, hung or missing camera: the engine reopens it and keeps
    /// a running recording going; show what happened.
    fn watch_camera(&mut self) {
        if let Some(m) = self.engine.poll() {
            self.message = m;
        }
        // Gave up (settings fail after reconnect) and stopped the recording.
        if self.recording.is_some() && !self.engine.is_recording() {
            self.recording = None;
            self.rec_name.clear();
        }
    }

    fn reload(&mut self) {
        self.scenarios = scenario::load_all(&self.dir);
    }

    /// Load the active scenario's preview LUT if it changed.
    fn sync_lut(&mut self) {
        let wanted = self.engine.scenario.as_ref().and_then(|s| s.preview_lut.clone());
        if wanted.as_deref() == self.lut.as_ref().map(|l| l.name.as_str()) {
            return;
        }
        self.lut = None;
        if let Some(name) = wanted {
            match Lut::load(&self.lut_dir.join(&name)) {
                Ok(lut) => self.lut = Some(PreviewLut { name, lut: std::sync::Arc::new(lut) }),
                Err(e) => {
                    self.message = format!("LUT hiba: {e}");
                    // Remember the name so the failing load is not retried every frame.
                    if let Some(s) = self.engine.scenario.as_mut() {
                        s.preview_lut = None;
                    }
                }
            }
        }
    }

    fn update_preview(&mut self) {
        self.sync_lut();
        if let (Some(g), Some(s)) = (self.engine.geometry(), &self.engine.scenario) {
            self.geometry = Some((s.device.clone(), g));
        }
        let Some(frame) = self.engine.take_preview() else { return };
        self.frame_size = (frame.width, frame.height);
        let (frame_id, frame_ts) = (frame.id, frame.timestamp_ns);
        if let Some(s) = &self.engine.scenario {
            self.frame_pos = (s.camera.offset_x, s.camera.offset_y);
        }
        let view = self.engine.scenario.as_ref().map(|s| s.view.clone()).unwrap_or_default();
        let name = self.engine.scenario.as_ref().map_or(String::new(), |s| s.name.clone());
        self.take_dark(&frame);
        // The dark frame, if switched on and it fits these frames.
        let shape = Some((frame.format, frame.width, frame.height));
        let dark = self.dark_of(shape).filter(|d| view.dark && self.engine.scenario.as_ref().is_some_and(|s| d.check(&s.camera, shape).is_ok()));
        // A camera frame shown as it is: borrowed until it is on the GPU.
        let mut plain = None;
        let src = if view.average {
            // Restart on a new scenario or other averaging settings.
            let settings = stack::Settings { frames: view.average_frames, align: view.align, dark: dark.is_some() };
            if self.stack_settings.as_ref() != Some(&(name.clone(), settings)) {
                self.stacker.reset();
                self.stack_settings = Some((name.clone(), settings));
            }
            if let Some(f) = self.stacker.push(frame, settings, dark) {
                self.engine.recycle(f);
            }
            match self.stacker.take() {
                Some(avg) => Some(gpu_view::Source::from_image(&avg, false)),
                None => return,
            }
        } else if let Some(d) = dark {
            self.stack_settings = None;
            let src = stack::to_image(&frame, Some(&d)).map(|i| gpu_view::Source::from_image(&i, false));
            self.engine.recycle(frame);
            src
        } else {
            self.stack_settings = None;
            plain = Some(frame);
            plain.as_ref().and_then(gpu_view::Source::from_frame)
        };
        let Some(src) = src else { return };
        // The engine's look (shared with a corrected recording) follows
        // the picture: automatics, LUT and view settings in its tables.
        let (table, cube) = self.engine.observe(&src, self.lut.as_ref().map(|l| (l.name.clone(), l.lut.clone())));
        if view.focus_assist
            && let Some(v) = crate::focus::sharpness(&src, self.focus_at, self.focus_side)
        {
            let key = format!("{name}|{:?}|{}", self.focus_at, self.focus_side);
            if key != self.focus_key {
                self.focus.reset();
                self.focus_key = key;
            }
            self.focus.add(v);
        }
        if view.face || face_mask(&view) || stabilise(&view) {
            // While recording (not paused) the measures go next to it.
            let log = self.recording.as_ref().filter(|r| view.face && r.paused_since.is_none()).map(|r| crate::face::log_path(std::path::Path::new(&r.info.video)));
            self.face.get_or_insert_with(crate::face::Worker::start).offer(&src, &table, frame_id, frame_ts, log.as_deref());
        } else if let Some(w) = self.face.take() {
            // Switched off: the measures file is closed, the thread stops.
            w.finish();
        }
        if self.scopes_on {
            if !self.scope_grade.as_ref().is_some_and(|g| g.same(&table, cube.as_ref())) {
                self.scope_grade = Some(crate::scopes::Grade::new(&table, cube.as_ref()));
            }
            self.scope_data = crate::scopes::measure(&src, self.scope_grade.as_ref().unwrap(), self.scope_sensor);
            self.scope_new = true;
        }
        // The program's exposure control drives the sensor from the picture.
        if let Err(e) = self.engine.regulate(crate::control::Measure::of(&src)) {
            self.message = format!("Expozíció-szabályzás: {e}");
        }
        let Some(gpu) = self.gpu.clone() else { return };
        if self.picture.is_none() {
            self.picture = Some(gpu_view::Picture::new(gpu, &src));
        }
        let magnified = self.live_magnify(&view);
        let p = self.picture.as_mut().unwrap();
        if !magnified {
            p.upload(&src);
        }
        p.set_look(&table, cube.as_ref());
        drop(src);
        if let Some(f) = plain {
            self.engine.recycle(f);
        }
    }

    /// Live motion magnification (`View::magnify`) of every camera frame
    /// into the GPU picture; false: not on (or nothing yet), show the
    /// picture as it is.
    fn live_magnify(&mut self, view: &View) -> bool {
        // Phase bands share one method (one Riesz pyramid), linear too;
        // the panels follow the list's order.
        let (mut phase, mut linear, mut colour) = (Vec::new(), Vec::new(), Vec::new());
        for &(_, _, kind, lo, hi, alpha) in LIVE_MAGNIFY.iter().filter(|e| view.live_magnify.iter().any(|id| id == e.0)) {
            let band = crate::magnify::Band { lo, hi, alpha };
            match kind {
                0 => phase.push(band),
                1 => linear.push(band),
                _ => colour.push(gpu_magnify::Method::Colour(band)),
            }
        }
        let mut methods = Vec::new();
        if !phase.is_empty() {
            methods.push(gpu_magnify::Method::Phase(phase));
        }
        if !linear.is_empty() {
            methods.push(gpu_magnify::Method::Linear(linear));
        }
        methods.extend(colour);
        if methods.is_empty() {
            self.mag_panels = 0;
            self.mag_geom = None;
            if self.mag_on {
                self.engine.set_tap(None);
                self.mag_on = false;
            }
            if let Some(m) = &self.mag {
                m.set(None);
            }
            return false;
        }
        let want = live_magnify::Want { methods, original: view.live_original, gain: view.live_gain, scale: view.live_scale, face_mask: face_mask(view), stabilise: stabilise(view) };
        let Some(gpu) = self.gpu.clone() else { return false };
        let m = self.mag.get_or_insert_with(|| live_magnify::Magnifier::new(gpu, self.engine.pool()));
        m.set(Some(want));
        if (face_mask(view) || stabilise(view))
            && let Some(w) = &self.face
        {
            let sh = w.shared.lock().unwrap();
            m.set_face(sh.done, sh.face.clone());
        }
        if !self.mag_on {
            self.engine.set_tap(Some(m.tap()));
            self.mag_on = true;
        }
        self.mag_panels = m.panels();
        self.mag_geom = m.geometry();
        self.picture.as_mut().is_some_and(|p| m.show(p))
    }

    /// White balance, brightness and contrast of the active scenario's
    /// preview. Saved with the scenario on the settings page.
    /// The camera's dark frame that fits the running settings best
    /// (looked up again when the camera, settings or frames change).
    fn dark_of(&mut self, frames: Option<(PixelFormat, u32, u32)>) -> Option<std::sync::Arc<Dark>> {
        let s = self.engine.scenario.as_ref()?;
        let camera = self.engine.camera_name();
        let key = format!("{camera}|{:?}|{frames:?}", s.camera);
        if self.dark.as_ref().is_none_or(|(k, _)| *k != key) {
            let d = dark::find(&camera, &s.camera, frames).and_then(|p| Dark::load(&p).ok()).map(std::sync::Arc::new);
            self.dark = Some((key, d));
        }
        self.dark.as_ref().and_then(|(_, d)| d.clone())
    }

    /// While dark frames are being taken: add this one; save when done.
    fn take_dark(&mut self, f: &Frame) {
        let Some(cap) = self.dark_capture.as_mut() else { return };
        let Some(s) = self.engine.scenario.clone() else { return };
        if let Err(e) = cap.add(f) {
            self.message = format!("Sötétkép: {e}");
            self.dark_capture = None;
            return;
        }
        if !cap.done() {
            return;
        }
        let Some(d) = self.dark_capture.take().and_then(|c| c.finish(&s.camera)) else { return };
        let path = dark::path(&self.engine.camera_name(), &d.meta);
        self.message = match d.save(&path) {
            Ok(()) => format!(
                "Sötétkép kész: {} kép, átlagszint {:.2}%, {} forró pixel. Most vedd le a takarást az objektívről.",
                d.meta.frames,
                d.meta.mean * 100.0,
                d.meta.hot
            ),
            Err(e) => format!("A sötétkép nem menthető: {e}"),
        };
        self.dark = None;
        if let Some(a) = self.engine.scenario.as_mut() {
            a.view.dark = true;
        }
        self.edit.view.dark = true;
        self.stacker.reset();
    }

    /// Dark calibration of the camera: cover the lens, take, use as filter.
    fn dark_section(&mut self, ui: &mut egui::Ui) {
        let frames = (self.frame_size.0 > 0).then_some(()).and(self.engine.actual().format).map(|f| (f, self.frame_size.0, self.frame_size.1));
        let dark = self.dark_of(frames);
        let camera = self.engine.camera_name();
        let running = self.engine.scenario.clone();
        let mut delete = None;
        section(ui, "Sötétkalibráció", true, |ui| {
            let Some(s) = running else {
                ui.label("A kamera nem fut.");
                return;
            };
            if !dark::supported(s.camera.pixel_format) {
                ui.label(format!("{} képnél nem lehet: csak nyers (Mono, Bayer) formátumnál.", s.camera.pixel_format.name()));
                return;
            }
            ui.small("A szenzor minden pixele fény nélkül is ad egy alapértéket (sötétszint, mintázat, forró pixelek). A sötétkép ezt méri meg, és szűrőként levonja a képből. A kamerához tartozik, formátumonként, kivágásonként, expozíciónként és erősítésenként egy.");
            ui.add_space(4.0);
            match &self.dark_capture {
                Some(c) => {
                    let (n, target) = (c.n, c.target);
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label(egui::RichText::new(format!("Sötétkép felvétele: {n}/{target} – az objektív maradjon letakarva!")).strong());
                        if ui.button("Mégse").clicked() {
                            self.dark_capture = None;
                        }
                    });
                }
                None => {
                    ui.label("1. Takard le az objektívet, hogy ne érje fény.");
                    ui.horizontal(|ui| {
                        ui.label("2.");
                        if ui
                            .add(egui::Button::new(egui::RichText::new("◼  Sötétkép felvétele").strong()).min_size(egui::vec2(180.0, 30.0)))
                            .on_hover_text(format!(
                                "{} kép átlaga, a mostani beállításokkal: {} {}×{}, {} µs, {} dB.",
                                self.dark_frames, s.camera.pixel_format.name(), s.camera.width, s.camera.height, s.camera.exposure_us, s.camera.gain_db
                            ))
                            .clicked()
                        {
                            self.dark_capture = Some(dark::Capture::new(self.dark_frames));
                            self.message = "Sötétkép felvétele…".into();
                        }
                        ui.add(egui::DragValue::new(&mut self.dark_frames).range(4..=1000).suffix(" kép"));
                    });
                    ui.label("3. Vedd le a takarást; a sötétkép szűrőként levonódik.");
                }
            }
            ui.add_space(4.0);
            match &dark {
                Some(d) => {
                    let m = &d.meta;
                    let mut on = s.view.dark;
                    if ui
                        .checkbox(&mut on, egui::RichText::new("Sötétkép levonása (szűrő)").strong())
                        .on_hover_text("Az élőképre, az átlagolásra és a mentett képre hat, a felvételre (egyelőre) nem.")
                        .changed()
                    {
                        if let Some(a) = self.engine.scenario.as_mut() {
                            a.view.dark = on;
                        }
                        self.edit.view.dark = on;
                    }
                    ui.small(format!(
                        "Használt sötétkép: {} {}×{}, {} µs, {} dB · {} kép, {} · átlagszint {:.2}%, {} forró pixel",
                        m.format.name(), m.width, m.height, m.exposure_us, m.gain_db, m.frames, m.taken, m.mean * 100.0, m.hot
                    ));
                    if let Ok(w) = d.check(&s.camera, frames)
                        && !w.is_empty()
                    {
                        ui.colored_label(ORANGE, format!("{}: érdemes újat felvenni.", w.join("; ")));
                    }
                }
                None => {
                    ui.colored_label(ORANGE, "Ehhez a beállításhoz (formátum, méret, kivágás) még nincs sötétkép.");
                }
            }
            let all = dark::list(&camera);
            if !all.is_empty() {
                egui::CollapsingHeader::new(format!("A kamera sötétképei ({})", all.len())).show(ui, |ui| {
                    egui::Grid::new("darks").striped(true).show(ui, |ui| {
                        for (p, m) in &all {
                            ui.label(format!("{} {}×{} ({}, {})", m.format.name(), m.width, m.height, m.offset_x, m.offset_y));
                            ui.label(if m.auto_exposure { "auto".into() } else { format!("{} µs, {} dB", m.exposure_us, m.gain_db) });
                            ui.label(&m.taken);
                            if ui.small_button("Törlés").clicked() {
                                delete = Some(p.clone());
                            }
                            ui.end_row();
                        }
                    });
                });
            }
        });
        if let Some(p) = delete {
            let _ = std::fs::remove_file(&p);
            self.dark = None;
            self.stacker.reset();
        }
    }

    fn view_controls(&mut self, ui: &mut egui::Ui) {
        let Some(s) = self.engine.scenario.as_mut() else { return };
        let v = &mut s.view;
        let corrected = s.recording.corrected;
        ui.small(if corrected { "Az élőképre és a (korrigált) felvételre hat." } else { "Csak az élőképre hat, a felvétel nyers." });
        ui.checkbox(&mut v.auto_white_balance, "Automatikus fehéregyensúly");
        ui.checkbox(&mut v.auto_levels, "Automatikus szintek");
        if v.auto_white_balance || v.auto_levels {
            ui.horizontal(|ui| {
                ui.label("Automatika sebessége");
                ui.add(egui::Slider::new(&mut v.auto_rate, 0.01..=5.0).logarithmic(true).max_decimals(2).suffix(" Hz"))
                    .on_hover_text("Milyen gyorsan követi a fehéregyensúly és a szintek a képet. A korrigált felvételen ez a változás is látszik: a mozgás- és színnagyítás légzéssávja kb. 0,2–0,5 Hz, a pulzusé 1–2 Hz. Felvételhez 0,05 Hz alatt nem zavar.");
            });
        }
        ui.checkbox(&mut v.average, "Átlagolás (zajcsökkentés)")
            .on_hover_text("Az élőkép több kép átlaga, a felvételre nem hat; az átlagolt kép elmenthető.");
        if v.average {
            let mut restart = false;
            let mut save = false;
            ui.indent("average", |ui| {
                ui.horizontal(|ui| {
                    let mut auto = v.average_frames == 0;
                    if ui.checkbox(&mut auto, "automatikus képszám").on_hover_text("Addig vesz hozzá képet, amíg egy újabb már alig változtat az átlagon (0,2%).").changed() {
                        v.average_frames = if auto { 0 } else { 16 };
                    }
                    if !auto {
                        ui.add(egui::DragValue::new(&mut v.average_frames).range(2..=1000).suffix(" kép"));
                    }
                });
                ui.checkbox(&mut v.align, "Igazítás (elmozdulás és elfordulás kompenzálása)")
                    .on_hover_text("Minden képet az átlaghoz igazít eltolással és forgatással (pl. csillagos ég, rezgés). Lassabb.");
                let st = self.stacker.status();
                let depth = if v.average_frames == 0 && !st.settled { format!("{} kép, még nő", st.depth) } else { format!("{} kép", st.depth) };
                let mut line = format!("Átlag: {depth}");
                if v.align {
                    line += &format!(" · elmozdulás {:.1}, {:.1} px, {:.2}°", st.motion.0, st.motion.1, st.motion.2);
                    if st.rejected > 0 {
                        line += &format!(" · {} kép nem volt igazítható", st.rejected);
                    }
                }
                ui.small(line);
                ui.horizontal(|ui| {
                    restart = ui.button("Újrakezdés").clicked();
                    save = ui.button("Átlagolt kép mentése").on_hover_text("16 bites, lineáris PNG a teljes felbontásban (Bayer: fél felbontás), LUT, fehéregyensúly és szintek nélkül, a szcenárió mappájába.").clicked();
                });
                match &st.saved {
                    Some(Ok(p)) => {
                        ui.small(format!("Mentve: {p}"));
                    }
                    Some(Err(e)) => {
                        ui.colored_label(RED, format!("Mentési hiba: {e}"));
                    }
                    None => {}
                }
            });
            if restart {
                self.stacker.reset();
            }
            if save {
                let dir = PathBuf::from(&s.recording.output_dir);
                self.stacker.save(dir.join(chrono::Local::now().format("atlag_%Y%m%d_%H%M%S.png").to_string()));
            }
        }
        egui::Grid::new("view").num_columns(2).show(ui, |ui| {
            let row = |ui: &mut egui::Ui, label: &str, w: egui::Slider, tip: &str| {
                ui.label(label);
                ui.add(w).on_hover_text(tip);
                ui.end_row();
            };
            row(ui, "Expozíció", egui::Slider::new(&mut v.exposure_ev, -3.0..=3.0).fixed_decimals(2).suffix(" EV"), "Fényérték: +1 EV kétszer világosabb. A szintek után hat.");
            row(ui, "Színhőmérséklet", egui::Slider::new(&mut v.temperature, -1.0..=1.0).fixed_decimals(2), "Hidegebb (−) vagy melegebb (+), a fehéregyensúly után.");
            row(ui, "Árnyalat", egui::Slider::new(&mut v.tint, -1.0..=1.0).fixed_decimals(2), "Zöldebb (−) vagy bíborabb (+).");
            if !v.auto_levels {
                row(ui, "Fekete pont", egui::Slider::new(&mut v.black, 0.0..=0.5).fixed_decimals(3), "Ami ez alatt van, fekete lesz (a lineáris jel arányában).");
                row(ui, "Fehér pont", egui::Slider::new(&mut v.white, 0.05..=1.0).logarithmic(true).fixed_decimals(3), "Ami e fölött van, fehér lesz.");
            }
            row(ui, "Gamma", egui::Slider::new(&mut v.gamma, 0.5..=3.0).logarithmic(true).fixed_decimals(2), "1: lineáris (a szenzor jele), 2,2: olyan, mint az sRGB, világosabb árnyékok.");
            row(ui, "Árnyékok", egui::Slider::new(&mut v.shadows, -1.0..=1.0).fixed_decimals(2), "A sötét részek felhúzása (+) vagy mélyítése (−), a fekete és a fehér marad.");
            row(ui, "Csúcsfények", egui::Slider::new(&mut v.highlights, -1.0..=1.0).fixed_decimals(2), "A világos részek visszafogása (−) vagy kiemelése (+).");
            row(ui, "Kontraszt", egui::Slider::new(&mut v.contrast, 0.25..=4.0).logarithmic(true).fixed_decimals(2), "A középszürke körül.");
            row(ui, "Fényerő", egui::Slider::new(&mut v.brightness, -0.5..=0.5).fixed_decimals(2), "Hozzáadott fényerő a végén.");
            row(ui, "Telítettség", egui::Slider::new(&mut v.saturation, 0.0..=2.0).fixed_decimals(2), "0: szürke, 1: változatlan.");
            row(ui, "Vibrancia", egui::Slider::new(&mut v.vibrance, -1.0..=1.0).fixed_decimals(2), "A kevéssé telített színeket erősíti jobban, a már élénkeket kíméli.");
        });
        if ui.button("Alaphelyzet").on_hover_text("Az utófeldolgozás alapértékei; az automatikák és a sebességük marad.").clicked() {
            *v = View {
                auto_white_balance: v.auto_white_balance,
                auto_levels: v.auto_levels,
                auto_rate: v.auto_rate,
                average: v.average,
                average_frames: v.average_frames,
                align: v.align,
                dark: v.dark,
                live_magnify: v.live_magnify.clone(),
                live_gain: v.live_gain,
                live_original: v.live_original,
                live_scale: v.live_scale,
                live_face_mask: v.live_face_mask,
                live_stabilise: v.live_stabilise,
                ..View::default()
            };
        }
        ui.separator();
        ui.label("Mozgás- és színnagyítás (élőkép)").on_hover_text(
            "Csak az élőképen, valós időben, a GPU-n; a felvételre nem hat. A kamera minden képét feldolgozza; a sávok felső határa a képfrekvencia fele alatt lehet. Az átlagolás és a sötétkép-levonás nem hat rá. Több sáv rácsban jelenik meg.",
        );
        for e in LIVE_MAGNIFY {
            let mut on = v.live_magnify.iter().any(|id| id == e.0);
            if ui.checkbox(&mut on, e.1).changed() {
                v.live_magnify.retain(|id| id != e.0);
                if on {
                    v.live_magnify.push(e.0.to_string());
                }
            }
        }
        if !v.live_magnify.is_empty() {
            egui::Grid::new("live_magnify").num_columns(2).show(ui, |ui| {
                ui.label("Nagyítás");
                ui.add(egui::Slider::new(&mut v.live_gain, 0.1..=10.0).logarithmic(true).max_decimals(2).suffix("×"))
                    .on_hover_text("Minden sáv saját nagyításának szorzója; a szűrők állapota megmarad.");
                ui.end_row();
                ui.label("Felbontás");
                ui.horizontal(|ui| {
                    for (s, l) in [(1, "teljes"), (2, "fél"), (4, "negyed")] {
                        ui.radio_value(&mut v.live_scale, s, l);
                    }
                })
                .response
                .on_hover_text("Teljes felbontásban a Bayer-kép demozaikolva; nagyobb felbontás és több sáv több GPU-munka. Ha a GPU nem győzi, képek maradnak ki (kiírja).");
                ui.end_row();
            });
            ui.checkbox(&mut v.live_original, "Az eredeti kép is (első panel)");
            if colour_band(v) {
                ui.checkbox(&mut v.live_face_mask, "Színnagyítás csak az arc bőrén").on_hover_text(
                    "Az archáló pontjaiból: az arc körvonalán belül, a szemek, a szemöldök és az ajkak nélkül, és ezen belül is csak ott, ahol a szín bőrszín (a haj, a szakáll, a szemüveg és az árnyék így kimarad). A bőrszínű háttér nem kerül bele. Ha nincs arc a képen, nincs színnagyítás. Az arckövetést elindítja (a pontokat csak az „Arc, szem, száj” kártyán bekapcsolva rajzolja).",
                );
            }
            ui.checkbox(&mut v.live_stabilise, "Fejstabilizálás").on_hover_text(
                "Az archáló a fej helyzetét (közép, forgás, méret) adja, és a nagyítás előtt minden kép oda forgatódik és tolódik vissza, ahol a fej a bekapcsoláskor volt. A helyzet a legalsó sávhatár negyedénél lassabban követ: a lassú elmozdulás és sodródás kimarad, a sávba nem kerül zaj; a gyors fejmozgás megmarad. Újra bekapcsolva a fej mostani helyzetét tartja. Elindítja az arckövetést.",
            );
            let status = self.mag.as_ref().map(|m| m.status()).unwrap_or_default();
            if !status.is_empty() {
                ui.small(status);
            }
        }
        let frames = self.engine.actual().format.map(|f| (f, self.frame_size.0, self.frame_size.1));
        if self.dark_of(frames).is_some()
            && let Some(s) = self.engine.scenario.as_mut()
        {
            ui.checkbox(&mut s.view.dark, "Sötétkép levonása").on_hover_text("A kamera sötétképe (Beállítások → Sötétkalibráció).");
            self.edit.view.dark = s.view.dark;
        }
        let corrected = self.engine.scenario.as_ref().is_some_and(|s| s.recording.corrected);
        ui.small(if corrected {
            "Az utófeldolgozás és a LUT a felvételre is hat (korrigált felvétel); az átlagolás és a sötétkép nem."
        } else {
            "A megjelenítés csak az élőképre hat, a felvétel nyers marad."
        });
    }

    /// Focus aid: on/off, peaking and magnifier settings, the sharpness
    /// meter. Screen only, never on the recording.
    fn focus_controls(&mut self, ui: &mut egui::Ui) {
        let Some(s) = self.engine.scenario.as_mut() else { return };
        let v = &mut s.view;
        ui.checkbox(&mut v.focus_assist, "Bekapcsolva").on_hover_text("Csak a képernyőn, a felvételre nem kerül rá. Kattintás vagy húzás az élőképen: a fókuszpont (a kivágás ilyenkor nem húzható).");
        if !v.focus_assist {
            return;
        }
        ui.horizontal(|ui| {
            ui.checkbox(&mut v.peaking, "Élességkiemelés").on_hover_text("Az éles kontúrok színesek: minél élesebb, annál több és erősebb.");
            if v.peaking {
                let i = (v.peaking_colour as usize).min(PEAKING_COLOURS.len() - 1);
                egui::ComboBox::from_id_salt("peaking_colour").selected_text(PEAKING_COLOURS[i].0).width(70.0).show_ui(ui, |ui| {
                    for (k, (name, _)) in PEAKING_COLOURS.iter().enumerate() {
                        ui.selectable_value(&mut v.peaking_colour, k as u8, *name);
                    }
                });
            }
        });
        if v.peaking {
            ui.horizontal(|ui| {
                ui.label("Küszöb");
                ui.add(egui::Slider::new(&mut v.peaking_level, 0.02..=0.5).logarithmic(true).fixed_decimals(2))
                    .on_hover_text("Kisebb: több él színes (zajos képen a zaj is). Nagyobb: csak a legélesebb kontúrok.");
            });
        }
        ui.horizontal(|ui| {
            ui.checkbox(&mut v.magnifier, "Nagyító").on_hover_text("A fókuszpont környéke kinagyítva, az élőkép jobb alsó sarkában.");
            if v.magnifier {
                for z in [1, 2, 4, 8] {
                    ui.radio_value(&mut v.magnifier_zoom, z, format!("{z}×")).on_hover_text("Képernyőpixel képpixelenként (1×: 100%).");
                }
            }
        });
        let m = &self.focus;
        let trend = match m.trend() {
            1 => "▲ élesedik",
            -1 => "▼ romlik",
            _ => "– áll",
        };
        ui.horizontal(|ui| {
            ui.label("Élesség");
            ui.add(egui::ProgressBar::new(m.of_best() as f32).desired_width(140.0).text(format!("a legjobb {:.0}%-a", 100.0 * m.of_best())));
            ui.label(trend);
        })
        .response
        .on_hover_text("A fókuszpont környékének élessége (a fényerő-átmenetek ereje, az expozíciótól függetlenül), a mérés kezdete óta mért legjobbhoz képest. Tekerd a gyűrűt arra, amerre élesedik; ha romlani kezd, átment a legjobbon: vissza a 100%-hoz.");
        let line = format!("{:.4} · legjobb {:.4}", m.fast, m.best);
        ui.horizontal(|ui| {
            ui.small(line);
            if ui.small_button("Újramérés").on_hover_text("A legjobb érték törlése (pl. új téma).").clicked() {
                self.focus.reset();
            }
        });
        ui.small("Kattintás vagy húzás az élőképen: a fókuszpont (a kivágás ilyenkor nem húzható).");
    }

    /// The sensor, at the source: by hand, the camera's own automatics, or
    /// the program's control loop. Exposure and gain by hand and the loop's
    /// settings go to the streaming camera at once (also while recording);
    /// switching the mode restarts it.
    fn camera_light(&mut self, ui: &mut egui::Ui) {
        let (Some(r), Some(s)) = (self.engine.ranges(), self.engine.scenario.clone()) else { return };
        let mut c = s.camera.clone();
        if let Some(t) = self.light_drag {
            c.auto_target = t;
        }
        let recording = self.engine.is_recording();
        let mode = |c: &scenario::CameraSettings| if c.auto_exposure { 1 } else if c.program { 2 } else { 0 };
        let mut m = mode(&c);
        ui.add_enabled_ui(!recording, |ui| {
            ui.horizontal(|ui| {
                ui.radio_value(&mut m, 0, "kézi").on_hover_text("Expozíció és erősítés kézzel, élőben (felvétel közben is).");
                ui.radio_value(&mut m, 1, "kamera").on_hover_text("A kamera saját automatikája: átlagra állít, kontrasztos jelenetnél beégeti a világos részeket.");
                ui.radio_value(&mut m, 2, "program").on_hover_text("A program szabályzó köre: a beérkező képből méri a csúcsfényt, az átlagot és a beégést, és élőben állítja az expozíciót, majd ha kell, az erősítést.");
            })
            .response
            .on_disabled_hover_text("Felvétel közben a mód nem váltható.");
        });
        if m != mode(&c) {
            let mut s = s.clone();
            (s.camera.auto_exposure, s.camera.program) = (m == 1, m == 2);
            self.message = match self.run(s) {
                Ok(()) => ["Szenzor: kézi", "Szenzor: a kamera automatikája", "Szenzor: a program szabályzója"][m].into(),
                Err(e) => format!("A kamera nem fogadta el: {e}. Visszaállítva."),
            };
            return;
        }
        let cap = cam::exposure_cap(&r, c.frame_rate);
        match m {
            1 => {
                let mut commit = false;
                ui.horizontal(|ui| {
                    ui.label("Célfényerő");
                    let r = ui
                        .add(egui::Slider::new(&mut c.auto_target, 5.0..=80.0).fixed_decimals(0).suffix(" %"))
                        .on_hover_text("Erre az átlagos fényerőre állít a kamera. Ha a világos részek beégnek, csökkentsd.");
                    if r.dragged() {
                        self.light_drag = Some(c.auto_target);
                    }
                    commit |= r.drag_stopped() || (r.changed() && !r.dragged());
                });
                if commit {
                    self.light_drag = None;
                    self.set_camera_light(true, c.auto_target);
                }
            }
            0 => {
                let (mut e, mut g) = self.sensor_drag.unwrap_or((c.exposure_us, c.gain_db));
                let mut commit = false;
                egui::Grid::new("sensor").num_columns(2).show(ui, |ui| {
                    ui.label("Expozíció");
                    let re = ui.add(egui::Slider::new(&mut e, r.exposure_us.0..=cap).logarithmic(true).max_decimals(0).suffix(" µs"));
                    ui.end_row();
                    ui.label("Erősítés");
                    let rg = ui.add(egui::Slider::new(&mut g, r.gain_db.0..=r.gain_db.1).max_decimals(1).suffix(" dB"));
                    ui.end_row();
                    for r in [&re, &rg] {
                        if r.dragged() {
                            self.sensor_drag = Some((e, g));
                        }
                        commit |= r.drag_stopped() || (r.changed() && !r.dragged());
                    }
                });
                if commit {
                    self.sensor_drag = None;
                    match self.engine.live_light(Some(e), Some(g), None) {
                        Ok((e, g, _)) => {
                            (self.edit.camera.exposure_us, self.edit.camera.gain_db) = (e, g);
                            self.message = format!("Szenzor: {e:.0} µs, {g:.1} dB");
                        }
                        Err(err) => self.message = format!("Szenzor: {err}"),
                    }
                }
            }
            _ => {
                let mut p = (c.metering, c.program_target, c.program_rate);
                ui.horizontal(|ui| {
                    ui.label("Mérés");
                    for (v, label, tip) in [
                        (scenario::Metering::Balanced, "kiegyensúlyozott", "A középre súlyozott átlagos fényerő a cél (18%). A világos részek 95% alatt maradnak, kivéve a legvilágosabb 10%-ot (lámpa, ablak a háttérben): ez beéghet, hogy a kép többi része ne sötétedjen el."),
                        (scenario::Metering::Highlights, "csúcsfény", "A legvilágosabb részek (99,5%) a cél alá kerülnek: nem ég be semmi, a szenzor a lehető legtöbb fényt kapja (legkisebb zaj). A sötétebb részeket az utófeldolgozás húzza fel."),
                        (scenario::Metering::Mean, "átlag", "Az átlagos fényerő a cél, de a csúcsfény 95% alatt marad."),
                    ] {
                        if ui.radio(p.0 == v, label).on_hover_text(tip).clicked() && p.0 != v {
                            (p.0, p.1) = (v, v.default_target());
                        }
                    }
                });
                egui::Grid::new("program").num_columns(2).show(ui, |ui| {
                    ui.label("Cél");
                    let mut pct = p.1 * 100.0;
                    if ui.add(egui::Slider::new(&mut pct, 5.0..=95.0).fixed_decimals(0).suffix(" %")).changed() {
                        p.1 = pct / 100.0;
                    }
                    ui.end_row();
                    ui.label("Sebesség");
                    ui.add(egui::Slider::new(&mut p.2, 0.05..=5.0).logarithmic(true).max_decimals(2).suffix(" Hz"))
                        .on_hover_text("Milyen gyorsan követi a fényváltozást. A felvételen is látszik: nagyításhoz lassú (≤ 0,1 Hz) vagy rögzített beállítás ajánlott.");
                    ui.end_row();
                });
                if p != (c.metering, c.program_target, c.program_rate) {
                    for x in [self.engine.scenario.as_mut().map(|s| &mut s.camera), Some(&mut self.edit.camera)].into_iter().flatten() {
                        (x.metering, x.program_target, x.program_rate) = p;
                    }
                }
                ui.small(&self.engine.control.status);
            }
        }
        ui.small(format!("Most: {:.0} µs · {:.1} dB · {:.1} fps", c.exposure_us, c.gain_db, c.frame_rate));
    }

    /// Auto exposure on/off and its target, on the running scenario.
    fn set_camera_light(&mut self, auto: bool, target: f64) {
        // Only the target changes: written to the streaming camera (this
        // also works while recording), else a restart with the new settings.
        let running_auto = self.engine.scenario.as_ref().is_some_and(|s| s.camera.auto_exposure);
        let recording = self.engine.is_recording();
        if auto && running_auto {
            match self.engine.live(Some(target), None) {
                Ok(()) => {
                    self.edit.camera.auto_target = target;
                    self.message = format!("Kamera célfényerő: {target:.0}%");
                    return;
                }
                Err(e) if recording => {
                    self.message = format!("A fényerő most nem állítható: {e}");
                    return;
                }
                Err(_) => {}
            }
        }
        let Some(mut s) = self.engine.scenario.clone() else { return };
        (s.camera.auto_exposure, s.camera.auto_target) = (auto, target);
        self.message = match self.run(s) {
            Ok(()) if auto => format!("Kamera célfényerő: {target:.0}%"),
            Ok(()) => "Kézi expozíció".into(),
            Err(e) => format!("A kamera nem fogadta el: {e}. Visszaállítva."),
        };
    }

    /// The preview scaled to fill the available space. With `sensor_view`
    /// the canvas is the whole sensor, the (possibly cropped) frame sits at
    /// its offset, and the edited crop is drawn on it; with `crop` the
    /// selection can be moved, resized by its edges and corners, or drawn
    /// anew (see `crop_to`).
    fn preview(&mut self, ui: &mut egui::Ui, sensor_view: bool, crop: Crop) {
        let view = self.engine.scenario.as_ref().map(|s| s.view.clone()).unwrap_or_default();
        let aid = view.focus_assist;
        // Focus aid on: a click or drag on the picture moves the focus point,
        // not the crop.
        let crop = if aid { Crop::Off } else { crop };
        if let Some(p) = self.picture.as_mut() {
            p.peaking = (aid && view.peaking).then(|| (view.peaking_level, PEAKING_COLOURS[(view.peaking_colour as usize).min(PEAKING_COLOURS.len() - 1)].1));
        }
        let Some(t) = &self.picture else {
            ui.centered_and_justified(|ui| ui.label(egui::RichText::new("Nincs kép").size(18.0).weak()));
            return;
        };
        let ts = t.size();
        let area = ui.available_rect_before_wrap();
        let fs = egui::vec2(self.frame_size.0 as f32, self.frame_size.1 as f32);
        let geo = self.geometry();
        let sensor_view = sensor_view && fs.x > 0.0 && geo.is_some() && self.mag_panels <= 1;
        // Canvas size and where the frame lies on it, in camera pixels: the
        // sensor stays the canvas even while the camera is not running.
        let (canvas, img) = match geo {
            Some(g) if sensor_view => {
                let off = egui::pos2(self.frame_pos.0 as f32, self.frame_pos.1 as f32);
                let sensor = egui::vec2(g.sensor.0 as f32, g.sensor.1 as f32);
                (sensor, egui::Rect::from_min_size(off, fs).intersect(egui::Rect::from_min_size(egui::Pos2::ZERO, sensor)))
            }
            _ => (ts, egui::Rect::from_min_size(egui::Pos2::ZERO, ts)),
        };
        let scale = (area.width() / canvas.x).min(area.height() / canvas.y).max(1e-4);
        let rect = egui::Rect::from_center_size(area.center(), canvas * scale);
        let to_screen = |p: egui::Pos2| rect.min + p.to_vec2() * scale;
        let to_cam = |p: egui::Pos2| ((p - rect.min) / scale).to_pos2().clamp(egui::Pos2::ZERO, canvas.to_pos2());
        let sense = match (crop != Crop::Off, aid) {
            (true, true) => egui::Sense::click_and_drag(),
            (true, false) => egui::Sense::drag(),
            (false, true) => egui::Sense::click_and_drag(),
            (false, false) => egui::Sense::hover(),
        };
        let resp = ui.allocate_rect(rect, sense);
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, egui::Color32::from_gray(25));
        let pic_rect = egui::Rect::from_min_max(to_screen(img.min), to_screen(img.max));
        t.paint(&painter, pic_rect);
        if view.face
            && self.mag_panels <= 1
            && let Some(w) = &self.face
            && let Some(f) = w.shared.lock().unwrap().face.clone()
            && (f.width, f.height) == self.frame_size
        {
            draw_face(&painter, pic_rect, &f, view.face_points);
        }
        if (view.face || face_mask(&view))
            && let Some(w) = &self.face
        {
            let sh = w.shared.lock().unwrap();
            if let Some(f) = sh.face.clone().filter(|f| (f.width, f.height) == self.frame_size) {
                let geom = self.mag_geom.filter(|g| g.0 > 0 && self.mag_panels > 0);
                draw_pulse(&painter, pic_rect, &f, &sh.pulse, geom);
            }
        }
        if aid {
            // The focus point: a click (or drag) on the picture.
            if (resp.is_pointer_button_down_on() || resp.clicked() || resp.secondary_clicked())
                && let Some(pos) = resp.interact_pointer_pos()
                && pic_rect.contains(pos)
            {
                let f = (pos - pic_rect.min) / pic_rect.size();
                self.focus_at = (f.x, f.y);
            }
            if resp.hovered() {
                ui.ctx().set_cursor_icon(egui::CursorIcon::Crosshair);
            }
            let ppp = ui.ctx().pixels_per_point();
            let top = ui.ctx().layer_painter(egui::LayerId::new(egui::Order::Foreground, ui.scope_id().with("focus_aid"))).with_clip_rect(area);
            let yellow = egui::Color32::from_rgb(255, 210, 0);
            // The square measured (and magnified), in picture pixels.
            let (side_px, inset) = if view.magnifier {
                let side = (area.width().min(area.height()) * 0.42).max(120.0);
                let inset = egui::Rect::from_min_size(area.max - egui::vec2(side + 10.0, side + 10.0), egui::vec2(side, side));
                ((side * ppp / view.magnifier_zoom.max(1) as f32).max(16.0), Some(inset))
            } else {
                (256.0, None)
            };
            self.focus_side = side_px.round() as u32;
            let half = egui::vec2(side_px / ts.x, side_px / ts.y).min(egui::vec2(1.0, 1.0)) * 0.5;
            let c = egui::pos2(self.focus_at.0.clamp(half.x, 1.0 - half.x), self.focus_at.1.clamp(half.y, 1.0 - half.y));
            let uv = egui::Rect::from_center_size(c, half * 2.0);
            let mark = egui::Rect::from_min_max(pic_rect.min + uv.min.to_vec2() * pic_rect.size(), pic_rect.min + uv.max.to_vec2() * pic_rect.size());
            top.rect_stroke(mark, 0.0, egui::Stroke::new(1.5, yellow), egui::StrokeKind::Outside);
            if let Some(inset) = inset {
                t.paint_part(&top, inset, uv, 1);
                top.rect_stroke(inset, 0.0, egui::Stroke::new(2.0, yellow), egui::StrokeKind::Outside);
                top.text(inset.left_top() + egui::vec2(6.0, 4.0), egui::Align2::LEFT_TOP, format!("{}×", view.magnifier_zoom), egui::FontId::proportional(14.0), yellow);
            }
        }
        if let Some(r) = &self.recording {
            // Above the crop shading drawn later.
            let top = ui.ctx().layer_painter(egui::LayerId::new(egui::Order::Foreground, ui.scope_id().with("rec_badge")));
            rec_badge(&top.with_clip_rect(rect), rect, r);
        }
        if !sensor_view {
            return;
        }

        // The selection: the edited scenario's crop, or the one being dragged.
        let c = match (self.page, &self.engine.scenario) {
            (Page::Main, Some(a)) => &a.camera,
            _ => &self.edit.camera,
        };
        let roi = egui::Rect::from_min_size(
            egui::pos2(c.offset_x as f32, c.offset_y as f32),
            egui::vec2(c.width as f32, c.height as f32),
        )
        .intersect(egui::Rect::from_min_size(egui::Pos2::ZERO, canvas));
        let sel = self.crop_drag.as_ref().map_or(roi, |d| d.sel);
        let s = egui::Rect::from_min_max(to_screen(sel.min), to_screen(sel.max));
        let shade = egui::Color32::from_black_alpha(150);
        for r in [
            egui::Rect::from_min_max(rect.min, egui::pos2(rect.max.x, s.min.y)),
            egui::Rect::from_min_max(egui::pos2(rect.min.x, s.max.y), rect.max),
            egui::Rect::from_min_max(egui::pos2(rect.min.x, s.min.y), egui::pos2(s.min.x, s.max.y)),
            egui::Rect::from_min_max(egui::pos2(s.max.x, s.min.y), egui::pos2(rect.max.x, s.max.y)),
        ] {
            painter.rect_filled(r, 0.0, shade);
        }
        painter.rect_stroke(s, 0.0, (2.0, egui::Color32::YELLOW), egui::StrokeKind::Middle);
        for p in [s.left_top(), s.right_top(), s.left_bottom(), s.right_bottom()] {
            painter.rect_filled(egui::Rect::from_center_size(p, egui::vec2(9.0, 9.0)), 0.0, egui::Color32::YELLOW);
        }
        painter.text(
            s.left_top() + egui::vec2(6.0, 6.0),
            egui::Align2::LEFT_TOP,
            format!("{}×{}  ({}, {})", sel.width().round(), sel.height().round(), sel.min.x.round(), sel.min.y.round()),
            egui::FontId::proportional(14.0),
            egui::Color32::YELLOW,
        );
        if crop == Crop::Off {
            return;
        }

        // Smallest selection: the camera's minimum size, on its steps.
        let (step, min) = self.geometry().map_or(([8, 2, 8, 8], (8, 8)), |g| (g.step, g.min_size));
        let min = egui::vec2(min.0.div_ceil(step[0]) as f32 * step[0] as f32, min.1.div_ceil(step[1]) as f32 * step[1] as f32);
        // Which part of the selection is under the pointer (screen pixels).
        let hit = |p: egui::Pos2| -> Option<Grab> {
            const M: f32 = 8.0;
            if crop == Crop::Move {
                return s.contains(p).then_some(Grab { l: true, r: true, t: true, b: true });
            }
            if !s.expand(M).contains(p) {
                return None;
            }
            let (dl, dr, dt, db) = ((p.x - s.min.x).abs(), (p.x - s.max.x).abs(), (p.y - s.min.y).abs(), (p.y - s.max.y).abs());
            let g = Grab { l: dl <= M && dl <= dr, r: dr <= M && dr < dl, t: dt <= M && dt <= db, b: db <= M && db < dt };
            if g.l || g.r || g.t || g.b {
                Some(g)
            } else {
                s.contains(p).then_some(Grab { l: true, r: true, t: true, b: true })
            }
        };
        if let Some(p) = resp.hover_pos().filter(|_| self.crop_drag.is_none()) {
            ui.ctx().set_cursor_icon(match hit(p) {
                None if crop == Crop::Move => egui::CursorIcon::Default,
                None => egui::CursorIcon::Crosshair,
                Some(Grab { l: true, r: true, .. }) => egui::CursorIcon::Move,
                Some(Grab { l: true, t: true, .. } | Grab { r: true, b: true, .. }) => egui::CursorIcon::ResizeNwSe,
                Some(Grab { r: true, t: true, .. } | Grab { l: true, b: true, .. }) => egui::CursorIcon::ResizeNeSw,
                Some(Grab { l: true, .. } | Grab { r: true, .. }) => egui::CursorIcon::ResizeHorizontal,
                Some(_) => egui::CursorIcon::ResizeVertical,
            });
        }
        let Some(p) = resp.interact_pointer_pos() else { return };
        if resp.drag_started() && (crop == Crop::Full || hit(p).is_some()) {
            // Outside the selection: draw a new one.
            self.crop_drag = Some(CropDrag { grab: hit(p), from: to_cam(p), start: sel, sel });
        }
        let Some(d) = &mut self.crop_drag else { return };
        let q = to_cam(p);
        let delta = q - d.from;
        let a = d.start;
        d.sel = match d.grab {
            None => egui::Rect::from_two_pos(d.from, q),
            Some(Grab { l: true, r: true, .. }) => a.translate(egui::vec2(
                delta.x.clamp(-a.min.x, canvas.x - a.max.x),
                delta.y.clamp(-a.min.y, canvas.y - a.max.y),
            )),
            Some(g) => {
                let mut r = a;
                if g.l {
                    r.min.x = (a.min.x + delta.x).clamp(0.0, (a.max.x - min.x).max(0.0));
                }
                if g.r {
                    r.max.x = (a.max.x + delta.x).clamp(a.min.x + min.x, canvas.x);
                }
                if g.t {
                    r.min.y = (a.min.y + delta.y).clamp(0.0, (a.max.y - min.y).max(0.0));
                }
                if g.b {
                    r.max.y = (a.max.y + delta.y).clamp(a.min.y + min.y, canvas.y);
                }
                r
            }
        };
        if resp.drag_stopped() {
            let d = self.crop_drag.take().unwrap();
            // A click (no real drag) does not change the crop.
            if d.grab.is_some() || d.sel.width() * scale >= 5.0 && d.sel.height() * scale >= 5.0 {
                self.crop_to(d.sel, step, min, canvas);
            }
        }
    }

    /// Set the edited scenario's crop to `sel` (sensor pixels, after
    /// ReverseX/Y as SFNC counts offsets), snapped to the camera's steps and
    /// at least `min`, and try it right away.
    fn crop_to(&mut self, sel: egui::Rect, step: [u32; 4], min: egui::Vec2, sensor: egui::Vec2) {
        let snap = |v: f32, st: u32| ((v.max(0.0) / st as f32).round() as u32) * st;
        let down = |v: f32, st: u32| (v.max(0.0) as u32) / st * st;
        let (min_w, min_h) = (min.x as u32, min.y as u32);
        let (sw, sh) = (down(sensor.x, step[0]), down(sensor.y, step[1]));
        let w = snap(sel.width(), step[0]).clamp(min_w.min(sw), sw);
        let h = snap(sel.height(), step[1]).clamp(min_h.min(sh), sh);
        let x = snap(sel.min.x, step[2]).min(down(sensor.x - w as f32, step[2]));
        let y = snap(sel.min.y, step[3]).min(down(sensor.y - h as f32, step[3]));
        // Recording: move the camera's crop as it streams, size unchanged.
        if self.engine.is_recording() {
            let Some(c) = self.engine.scenario.as_ref().map(|s| s.camera.clone()) else { return };
            let x = snap(sel.min.x, step[2]).min(down(sensor.x - c.width as f32, step[2]));
            let y = snap(sel.min.y, step[3]).min(down(sensor.y - c.height as f32, step[3]));
            if (x, y) == (c.offset_x, c.offset_y) {
                return;
            }
            self.message = match self.engine.live(None, Some((x, y))) {
                Ok(()) => {
                    (self.edit.camera.offset_x, self.edit.camera.offset_y) = (x, y);
                    format!("Kivágás helye: ({x}, {y})")
                }
                Err(e) => format!("A kivágás most nem mozgatható: {e}"),
            };
            return;
        }
        // The running scenario (saved only with Mentés); the camera fits
        // the frame rate and exposure to the new size.
        let Some(mut s) = self.engine.scenario.clone() else { return };
        let c = &mut s.camera;
        if (c.width, c.height, c.offset_x, c.offset_y) == (w, h, x, y) {
            return;
        }
        (c.width, c.height, c.offset_x, c.offset_y) = (w, h, x, y);
        self.message = match self.run(s) {
            Ok(()) => {
                let c = &self.edit.camera;
                let mut m = format!("Kivágás: {}×{} ({}, {})", c.width, c.height, c.offset_x, c.offset_y);
                if !self.fit_notes.is_empty() {
                    m += &format!(" – {}", self.fit_notes.join("; "));
                }
                m
            }
            Err(e) => format!("A kamera nem fogadta el a {w}×{h} kivágást: {e}. Visszaállítva."),
        };
    }

    /// The camera the page works with: the running one on the main page,
    /// the edited scenario's on the settings page.
    fn page_device(&self) -> &Device {
        match (self.page, &self.engine.scenario) {
            (Page::Main, Some(a)) => &a.device,
            _ => &self.edit.device,
        }
    }

    /// Sensor size, smallest size and steps of the page's camera.
    fn geometry(&self) -> Option<Geometry> {
        match &self.geometry {
            Some((d, g)) if d == self.page_device() => Some(*g),
            _ => self.current_limits().map(|l| Geometry { sensor: l.sensor, min_size: l.min_size, step: l.step }),
        }
    }

    /// Limits read from the edited scenario's camera, if any.
    fn current_limits(&self) -> Option<&Limits> {
        self.limits.as_ref().filter(|(d, _)| d == self.page_device()).and_then(|(_, l)| l.as_ref().ok())
    }

    /// Read the limits (stops the camera ~2-3 s), then restart the camera
    /// with the scenario that ran before.
    fn read_limits(&mut self) {
        let Some(mut s) = self.edited() else { return };
        let before = self.engine.scenario.clone();
        let modes = self.engine.modes(&s);
        // Only USB3 Vision cameras tell their limits.
        let l = if s.device == Device::U3v { self.engine.limits(&s) } else { Err("a kamera nem adja meg a határait".into()) };
        self.message = match (&modes, &l) {
            (Err(e), _) => format!("A kamera nem kérdezhető le: {e}"),
            (Ok(m), _) if m.is_empty() => "A kamera nem adott rögzíthető módot.".into(),
            (Ok(m), Ok(_)) => format!("Kamera felmérve: {} mód, határok kiolvasva.", m.len()),
            (Ok(m), Err(_)) => format!("Kamera felmérve: {} mód.", m.len()),
        };
        let device = s.device.clone();
        if let Ok(m) = &modes {
            fit_mode(&mut s, m);
        }
        self.limits = Some((device.clone(), l));
        self.modes = Some((device, modes));
        // Restart what ran before (or the edited scenario, fitted to the
        // modes, if nothing ran). A switched device follows in commit_edit.
        if let Err(e) = self.engine.apply(&before.unwrap_or(s)) {
            self.message = format!("Hiba: {e}");
        }
    }

    /// Operator page: scenario, record / pause / stop, export of the last
    /// recording. Details and preview look are folded away.
    /// Left panel: cards for the scenario, the live view, the details, the
    /// system and the recordings.
    fn left_panel(&mut self, ui: &mut egui::Ui) {
        card(ui, "Szcenárió", |ui| self.scenario_card(ui));
        card(ui, "Felvételek", |ui| {
            egui::ScrollArea::vertical().id_salt("recordings").max_height(300.0).show(ui, |ui| self.recordings_list(ui));
        });
        card(ui, "Részletek", |ui| self.details(ui));
        card(ui, "", |ui| self.system_info(ui));
    }

    /// The live view's settings: sensor, post-processing, focus aid.
    fn right_panel(&mut self, ui: &mut egui::Ui) {
        if self.engine.ranges().is_some() {
            card(ui, "Szenzor (a kamerában)", |ui| self.camera_light(ui));
        }
        card(ui, "Utófeldolgozás (GPU)", |ui| self.view_controls(ui));
        card(ui, "Fókuszsegéd", |ui| self.focus_controls(ui));
        card(ui, "Arc, szem, száj", |ui| self.face_controls(ui));
    }

    /// Face tracking: on/off, what to draw, the measures.
    fn face_controls(&mut self, ui: &mut egui::Ui) {
        let Some(s) = self.engine.scenario.as_mut() else { return };
        let v = &mut s.view;
        ui.checkbox(&mut v.face, "Bekapcsolva").on_hover_text(
            "Archáló (MediaPipe Face Landmarker, 478 pont) a GPU-n, az élőkép képein (legfeljebb 25/s): arc körvonala, szemhéjak, írisz, ajkak. Csak a képernyőn, a felvételre nem kerül rá.",
        );
        if !v.face {
            return;
        }
        ui.horizontal(|ui| {
            ui.radio_value(&mut v.face_points, false, "Körvonalak");
            ui.radio_value(&mut v.face_points, true, "Minden pont");
        });
        let Some(w) = &self.face else { return };
        let sh = w.shared.lock().unwrap();
        if let Some(e) = &sh.error {
            ui.colored_label(egui::Color32::from_rgb(230, 80, 60), e);
            return;
        }
        match &sh.face {
            Some(f) => {
                egui::Grid::new("face_measures").num_columns(2).spacing([10.0, 2.0]).show(ui, |ui| {
                    ui.label("Szem (j / b)").on_hover_text("Nyitottság: a szemhéjak távolsága a szem szélességéhez (nyitva kb. 0,25–0,35, csukva 0,1 alatt). Jobb és bal: az alany saját oldala.");
                    ui.label(format!("{:.2} / {:.2}", f.eyes[0], f.eyes[1]));
                    ui.end_row();
                    ui.label("Száj").on_hover_text("Az ajkak belső távolsága a száj szélességéhez.");
                    ui.label(format!("{:.2}", f.mouth));
                    ui.end_row();
                    ui.label("Pislogás").on_hover_text("Csukott a szem, ha a két szem átlagos nyitottsága a nyitott szint 55%-a alá esik, újra nyitott 75% fölött. A nyitott szint lassan követi a szemet. Az élőkép képeiből (legfeljebb 25/s), így a nagyon rövid pislogás kimaradhat.");
                    ui.label(format!("{}{} · {}/perc", sh.blinks.count, if sh.blinks.closed { " · csukva" } else { "" }, sh.blinks.per_minute()));
                    ui.end_row();
                    ui.label("Pulzus").on_hover_text("Az arc bőrének színéből (POS-módszer): a bőr átlagszíne az utolsó 12 s-ban, a legerősebb frekvencia 42–210/perc között. A minőség a sáv teljesítményének a csúcs körüli része (csak zaj: kb. 12%); 30% alatt bizonytalan. Mozdulatlan fej és egyenletes fény kell hozzá.");
                    let p = &sh.pulse;
                    ui.label(match p.bpm {
                        Some(b) if p.quality >= crate::face::PULSE_GOOD => format!("{b:.0}/perc · {:.0}%", p.quality * 100.0),
                        _ if p.span < 6.0 => format!("mérés… {:.0}/6 s", p.span),
                        _ => format!("bizonytalan ({:.0}%)", p.quality * 100.0),
                    });
                    ui.end_row();
                    ui.label("Fejdőlés");
                    ui.label(format!("{:+.1}°", f.roll));
                    ui.end_row();
                    ui.label("Fordulás / bólintás").on_hover_text("Közelítő érték a háló mélységéből: fordulás (+ = a kép jobb oldala felé) az arc két széle, bólintás (+ = áll lefelé) a homlok és az áll között.");
                    ui.label(format!("{:+.0}° / {:+.0}°", f.yaw, f.pitch));
                    ui.end_row();
                    ui.label("Arc");
                    ui.label(format!("{:.0} px · {:.0}%", f.roi.size / 1.5, f.score * 100.0));
                    ui.end_row();
                });
            }
            None => {
                ui.weak("Nincs arc a képen.");
            }
        }
        let t = sh.timing;
        let det = t.detect.map_or(String::new(), |d| format!(" · arckereső {d:.0} ms"));
        ui.small(format!("GPU: archáló {:.1} ms{det} · összesen {:.0} ms · {} kép, {} kihagyva", t.mesh, t.total, sh.done, sh.skipped))
            .on_hover_text("Ha a követés lassabb az élőképnél, a közbülső képeket kihagyja. A felvételt nem érinti.");
        match &sh.log {
            Some((p, n)) => {
                ui.small(format!("Mérések: {} · {n} sor", p.file_name().map_or(String::new(), |n| n.to_string_lossy().into_owned())));
            }
            None => {
                ui.small("Felvétel közben a mérések a felvétel mellé kerülnek (<név>.face.csv).").on_hover_text(crate::face::HEADER);
            }
        }
    }

    /// Scenario picker and the settings window's cog.
    fn scenario_card(&mut self, ui: &mut egui::Ui) {
        let recording = self.recording.is_some();
        // The active scenario (also while its camera is away).
        let current = self.engine.scenario.as_ref().map_or(self.edit.name.clone(), |s| s.name.clone());
        let mut chosen = None;
        ui.add_enabled_ui(!recording, |ui| {
            ui.horizontal(|ui| {
                egui::ComboBox::from_id_salt("scenario")
                    .width(ui.available_width() - 48.0)
                    .selected_text(egui::RichText::new(&current).size(16.0))
                    .show_ui(ui, |ui| {
                        for s in &self.scenarios {
                            if ui.selectable_label(s.name == current, &s.name).clicked() && s.name != current {
                                chosen = Some(s.clone());
                            }
                        }
                    });
                let open = self.page == Page::Settings;
                let cog = egui::Button::new(egui::RichText::new("⚙").size(20.0)).selected(open).min_size(egui::vec2(40.0, 30.0));
                if ui.add(cog).on_hover_text("Beállítások").clicked() {
                    self.page = if open { Page::Main } else { Page::Settings };
                }
            });
        });
        // A crop made on the preview lasts until the scenario is reloaded.
        let saved = self.scenarios.iter().find(|s| s.name == current).cloned();
        if let (Some(a), Some(saved)) = (&self.engine.scenario, &saved) {
            let roi = |c: &crate::scenario::CameraSettings| (c.width, c.height, c.offset_x, c.offset_y);
            let other = a.device != saved.device || a.camera.pixel_format != saved.camera.pixel_format;
            if other || roi(&a.camera) != roi(&saved.camera) {
                let (cw, ch, x, y) = roi(&a.camera);
                ui.horizontal_wrapped(|ui| {
                    if other {
                        ui.small(format!("Nem mentett beállítás fut: {}, {}.", a.device.label(), a.camera.pixel_format.name()));
                    } else {
                        ui.small(format!("Kivágás: {cw}×{ch} ({x}, {y}), nincs mentve."));
                    }
                    if ui.add_enabled(!recording, egui::Button::new("Vissza").small()).clicked() {
                        chosen = Some(saved.clone());
                    }
                });
            }
        }
        if let Some(s) = chosen {
            self.apply(&s);
        }
    }

    /// CPU, memory and the recording disk as bars with numbers.
    fn system_info(&mut self, ui: &mut egui::Ui) {
        let si = &mut self.sys;
        if si.at.is_none_or(|t| t.elapsed() >= Duration::from_secs(1)) {
            si.at = Some(Instant::now());
            si.sys.refresh_cpu_usage();
            si.sys.refresh_memory();
            si.cpu = si.sys.global_cpu_usage();
            si.mem = (si.sys.used_memory(), si.sys.total_memory());
            let dir = self.engine.scenario.as_ref().map_or(self.edit.recording.output_dir.clone(), |s| s.recording.output_dir.clone());
            let base = dir.ancestors().find(|d| d.exists()).map(|d| d.to_path_buf());
            si.disk = base.and_then(|d| Some((fs4::available_space(&d).ok()?, fs4::total_space(&d).ok()?)));
        }
        let gb = |b: u64| b as f64 / 1e9;
        let cores = si.sys.cpus().len();
        bar(ui, "CPU", si.cpu / 100.0, format!("{:.0}% · {cores} mag", si.cpu));
        let (used, total) = si.mem;
        bar(ui, "Mem", used as f32 / total.max(1) as f32, format!("{:.1} / {:.0} GB", gb(used), gb(total)));
        if let Some((free, total)) = si.disk {
            let used = total.saturating_sub(free);
            bar(ui, "Lemez", used as f32 / total.max(1) as f32, format!("{:.0} GB szabad", gb(free)));
            // How long the free space lasts at the running recording's rate.
            if let Some(r) = &self.recording
                && let Ok(meta) = std::fs::metadata(&r.info.video)
                && r.elapsed().as_secs_f64() > 5.0
            {
                let rate = meta.len() as f64 / r.elapsed().as_secs_f64();
                ui.small(format!("{:.0} MB/s · kb. {:.0} perc fér még el", rate / 1e6, free as f64 / rate / 60.0));
            }
        }
        ui.ctx().request_repaint_after(Duration::from_secs(1));
    }

    /// Recordings newest first, one card each; the open card plays the
    /// recording and lists its exports.
    fn recordings_list(&mut self, ui: &mut egui::Ui) {
        if !self.rec.loaded {
            self.rec.folders = std::fs::read_to_string(FOLDERS_FILE)
                .unwrap_or_default()
                .lines()
                .filter(|l| !l.trim().is_empty())
                .map(|l| PathBuf::from(l.trim()))
                .collect();
        }
        if let Some(v) = self.rec.play_after_close.clone()
            && !self.closing(&v)
        {
            self.refresh_recordings(); // the closed file's size and CSV
            self.open_and_play(v);
        }
        if self.rec.refreshed.is_none_or(|t| t.elapsed() >= Duration::from_secs(10)) {
            self.refresh_recordings();
        }
        let recording = self.recording.is_some();
        let raw: Vec<usize> = (0..self.rec.list.len()).filter(|&i| !self.rec.list[i].export).collect();
        let exports_of = |video: &PathBuf, list: &[Recording]| -> Vec<usize> {
            let stem = video.file_stem().map(|s| format!("{}_", s.to_string_lossy())).unwrap_or_default();
            let dir = video.parent().map(|d| d.join(recordings::EXPORT_DIR));
            (0..list.len())
                .filter(|&i| list[i].export && list[i].video.parent() == dir.as_deref() && list[i].name().starts_with(&stem))
                .collect()
        };
        let mut claimed = std::collections::BTreeSet::new();
        let mut cards: Vec<(usize, Vec<usize>)> = raw
            .iter()
            .map(|&i| {
                let ex = exports_of(&self.rec.list[i].video, &self.rec.list);
                claimed.extend(ex.iter().copied());
                (i, ex)
            })
            .collect();
        // Exports whose recording is gone stand on their own.
        cards.extend((0..self.rec.list.len()).filter(|i| self.rec.list[*i].export && !claimed.contains(i)).map(|i| (i, vec![])));
        cards.sort_by(|a, b| self.rec.list[b.0].modified.cmp(&self.rec.list[a.0].modified));
        if cards.is_empty() {
            ui.weak("Még nincs felvétel.");
        }
        let viewing = self.rec.viewer.as_ref().map(|v| v.path.clone());
        let mut action = None;
        for (i, ex) in cards {
            let r = &self.rec.list[i];
            let (video, is_export, title) = (r.video.clone(), r.export, r.name());
            let when = chrono::DateTime::<chrono::Local>::from(r.modified).format("%m-%d %H:%M").to_string();
            let (len, more) = match (r.seconds, r.frames) {
                (Some(s), Some(f)) => (hms(s), format!(" · {f} kép · {:.0} fps", f as f64 / s)),
                (_, Some(f)) => (format!("{f} kép"), String::new()),
                _ => (String::new(), String::new()),
            };
            let sub = format!("{when} · {len} · {:.2} GB", r.bytes as f64 / 1e9);
            let full = format!("{title}\n{}{more}", chrono::DateTime::<chrono::Local>::from(r.modified).format("%Y-%m-%d %H:%M:%S"));
            let ex: Vec<(PathBuf, String)> =
                ex.iter().map(|&e| (self.rec.list[e].video.clone(), format!("{} · {:.2} GB", self.rec.list[e].name(), self.rec.list[e].bytes as f64 / 1e9))).collect();
            let open = self.rec.expanded.as_ref() == Some(&video);
            let fill = if open { ui.visuals().selection.bg_fill.gamma_multiply(0.35) } else { ui.visuals().faint_bg_color };
            egui::Frame::group(ui.style()).fill(fill).inner_margin(5.0).show(ui, |ui| {
                ui.set_width(ui.available_width());
                ui.spacing_mut().item_spacing.y = 2.0;
                let head = ui.add_enabled_ui(!recording, |ui| {
                    ui.vertical(|ui| {
                        ui.add(egui::Label::new(egui::RichText::new(short_name(&title)).strong()).truncate());
                        ui.add(egui::Label::new(egui::RichText::new(&sub).small()).truncate());
                    })
                    .response
                });
                let resp = ui.interact(head.response.rect, ui.scope_id().with(("rec_card", i)), egui::Sense::click()).on_hover_text(full);
                if !recording && resp.on_hover_cursor(egui::CursorIcon::PointingHand).clicked() {
                    action = Some(if open { CardAction::Close } else { CardAction::Open(video.clone()) });
                }
                if !open {
                    return;
                }
                ui.separator();
                for (x, label) in &ex {
                    let on = viewing.as_ref() == Some(x);
                    let shown = label.strip_prefix(&format!("{}_", title.rsplit_once('.').map_or(title.as_str(), |t| t.0))).unwrap_or(label);
                    if ui.add(egui::Button::selectable(on, format!("▶ {shown}")).truncate()).on_hover_text(format!("Lejátszás: {label}")).clicked() {
                        action = Some(CardAction::Play(x.clone()));
                    }
                }
                if !ex.is_empty() && viewing.as_ref() != Some(&video) && ui.small_button("▶ az eredeti felvétel").clicked() {
                    action = Some(CardAction::Play(video.clone()));
                }
                if !is_export {
                    self.export_controls(ui, &video, &mut action);
                }
            });
            ui.add_space(4.0);
        }
        match action {
            Some(CardAction::Open(v)) => {
                self.rec.expanded = Some(v.clone());
                self.rec.confirm_delete = None;
                self.open_and_play(v);
            }
            Some(CardAction::Play(v)) => self.open_and_play(v),
            Some(CardAction::Close) => {
                self.rec.expanded = None;
                self.rec.viewer = None;
                self.rec.play_after_close = None;
            }
            Some(CardAction::Export(v)) => {
                let export = self.engine.scenario.as_ref().map(|s| s.export.clone()).unwrap_or_default();
                self.export_result.remove(&v);
                self.rec.queue.push_back((v, export));
            }
            Some(CardAction::Face(v)) => {
                self.export_result.remove(&v);
                self.rec.queue.push_back((v, recordings::ExportSettings { method: "face".into(), ..Default::default() }));
            }
            Some(CardAction::Delete(v)) => {
                if self.rec.viewer.as_ref().is_some_and(|x| x.path == v) {
                    self.rec.viewer = None;
                }
                match recordings::delete(&v) {
                    Ok(()) => self.message = format!("Törölve: {}", v.display()),
                    Err(e) => self.message = format!("Törlés: {e}"),
                }
                self.rec.expanded = None;
                self.rec.confirm_delete = None;
                self.refresh_recordings();
            }
            None => {}
        }
    }

    /// The file is still being closed after the recording stopped.
    fn closing(&self, video: &Path) -> bool {
        self.last_rec.as_ref().is_some_and(|(v, st)| v == video && !st.finished.load(Relaxed))
    }

    /// Play `video` now, or once its file is closed.
    fn open_and_play(&mut self, video: PathBuf) {
        if self.closing(&video) {
            self.rec.viewer = None;
            self.rec.play_after_close = Some(video);
        } else {
            self.rec.play_after_close = None;
            self.open_viewer(video);
            self.play(true);
        }
    }

    /// Export state and buttons of an open recording card.
    fn export_controls(&mut self, ui: &mut egui::Ui, video: &PathBuf, action: &mut Option<CardAction>) {
        let export = self.engine.scenario.as_ref().map(|s| s.export.clone()).unwrap_or_default();
        if self.closing(video) {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label("A felvétel lezárása folyamatban…");
            });
            return;
        }
        if let Some((_, st)) = self.last_rec.as_ref().filter(|(v, _)| v == video) {
            let dropped = st.dropped.load(Relaxed);
            if dropped > 0 {
                ui.colored_label(RED, format!("{dropped} képkocka elveszett!"));
            }
        }
        if let Some(j) = self.rec.job.as_ref().filter(|j| j.video == *video) {
            ui.horizontal(|ui| {
                ui.spinner();
                ui.label(format!("Export folyamatban… {:.0} s", j.started.elapsed().as_secs_f64()));
            });
            ui.small(j.last_line.lock().unwrap().clone());
            if ui.button("Megszakítás").clicked() {
                self.cancel_export();
            }
            return;
        }
        if self.rec.queue.iter().any(|(v, _)| v == video) {
            ui.label("Export sorban…");
            return;
        }
        match self.export_result.get(video) {
            Some(Ok(out)) => {
                ui.colored_label(GREEN, format!("✔ Export kész: {}", file_name(&out.display().to_string())));
            }
            Some(Err(e)) => {
                ui.colored_label(RED, format!("Export hiba: {e}"));
            }
            None => {}
        }
        ui.horizontal(|ui| {
            let b = egui::Button::new(egui::RichText::new("⇪ Export").strong().color(egui::Color32::WHITE)).fill(BLUE).min_size(egui::vec2(84.0, 26.0));
            if ui.add_enabled(export.method != "magnify" && video.exists(), b).on_hover_text(export_label(&export)).clicked() {
                *action = Some(CardAction::Export(video.clone()));
            }
            let measured = crate::face::log_path(video).exists();
            if ui
                .add_enabled(video.exists(), egui::Button::new("Arcmérés").min_size(egui::vec2(60.0, 26.0)))
                .on_hover_text(format!(
                    "Az arc, a szemek és a száj mérése a felvétel minden képkockáján (a felvétel közbeni mérés csak kb. 25 képet mér másodpercenként), a pislogásokkal: {}.{}",
                    file_name(&crate::face::log_path(video).display().to_string()),
                    if measured { " A meglévő mérések helyére kerül." } else { "" }
                ))
                .clicked()
            {
                *action = Some(CardAction::Face(video.clone()));
            }
            if self.rec.confirm_delete.as_ref() == Some(video) {
                if ui.button(egui::RichText::new("Végleg törlöm").color(RED)).clicked() {
                    *action = Some(CardAction::Delete(video.clone()));
                }
                if ui.button("Mégse").clicked() {
                    self.rec.confirm_delete = None;
                }
            } else if ui.add_enabled(!self.busy(video), egui::Button::new("Törlés").min_size(egui::vec2(60.0, 26.0))).clicked() {
                self.rec.confirm_delete = Some(video.clone());
            }
        });
        ui.small(export_label(&export));
    }

    fn start_recording(&mut self) {
        let name = if self.rec_name.trim().is_empty() {
            chrono::Local::now().format("rec_%Y%m%d_%H%M%S").to_string()
        } else {
            self.rec_name.trim().to_string()
        };
        match self.engine.start_recording(&name) {
            Ok(info) => {
                self.message = format!("Felvétel: {}", info.video);
                let lost_before = self.engine.stats().lost_at_camera.load(Relaxed).max(self.engine.camera_errors());
                self.recording =
                    Some(Rec { info, started: Instant::now(), paused_since: None, paused_total: Duration::ZERO, lost_before });
            }
            Err(e) => self.message = format!("Hiba: {e}"),
        }
    }

    fn stop_recording(&mut self) {
        self.engine.stop_recording();
        if let Some(Rec { info, .. }) = self.recording.take() {
            self.message = format!(
                "Felvétel leállítva: {} – {} képkocka, {} eldobva",
                info.video,
                info.stats.queued.load(Relaxed),
                info.stats.dropped.load(Relaxed)
            );
            self.last_rec = Some((PathBuf::from(&info.video), info.stats.clone()));
            self.rec.expanded = Some(PathBuf::from(&info.video));
        }
        self.rec_name.clear();
        self.refresh_recordings();
    }

    /// Camera state in one colour and sentence.
    fn health(&self) -> (egui::Color32, String) {
        if self.engine.waiting_for_camera() {
            return (ORANGE, "Várakozás a kamerára…".into());
        }
        if self.engine.scenario.is_none() {
            return (RED, "A kamera nem fut".into());
        }
        // A discarded payload is also a gap in the frame IDs: count it once.
        let lost = self.engine.stats().lost_at_camera.load(Relaxed).max(self.engine.camera_errors());
        if let Some(r) = &self.recording {
            let st = &r.info.stats;
            if st.error.lock().unwrap().is_some() {
                return (RED, "Felvételi hiba!".into());
            }
            // Only what happened since the start (a pause is not a loss: the
            // camera keeps sending, the frames are just not written).
            if st.dropped.load(Relaxed) > 0 || lost > r.lost_before {
                return (RED, "Képkocka veszett el a felvételből!".into());
            }
            return (GREEN, format!("Felvétel rendben · {}", self.engine.camera_name()));
        }
        if lost > 0 {
            return (ORANGE, format!("A kamera {lost} képkockát vesztett · {}", self.engine.camera_name()));
        }
        (GREEN, format!("Kamera rendben · {}", self.engine.camera_name()))
    }

    /// Bottom bar: a tape recorder's REC, play, pause and stop, then the
    /// camera state and the last message.
    fn transport_bar(&mut self, ui: &mut egui::Ui) {
        let recording = self.recording.is_some();
        let paused = self.recording.as_ref().is_some_and(|r| r.paused_since.is_some());
        let viewer = !recording && self.rec.viewer.is_some();
        let playing = viewer && self.rec.viewer.as_ref().is_some_and(|v| v.player.is_some());
        ui.horizontal(|ui| {
            ui.add_enabled_ui(!recording, |ui| {
                ui.add(egui::TextEdit::singleline(&mut self.rec_name).hint_text("felvétel neve (üresen: dátum)").desired_width(200.0));
            });
            ui.add_space(6.0);
            let ready = self.engine.scenario.is_some();
            if transport(ui, Icon::Rec, ready && (!recording || paused), recording && !paused, "Felvétel").clicked() {
                if recording {
                    if let Some(r) = &mut self.recording {
                        r.set_paused(false);
                    }
                } else {
                    // From any mode: back to the live view and record.
                    self.rec.viewer = None;
                    self.rec.expanded = None;
                    self.page = Page::Main;
                    self.start_recording();
                }
            }
            if transport(ui, Icon::Play, viewer && !playing, playing, "Lejátszás").clicked() {
                self.play(true);
            }
            if transport(ui, Icon::Pause, (recording && !paused) || playing, paused, "Szünet").clicked() {
                if let Some(r) = &mut self.recording {
                    r.set_paused(true);
                } else {
                    self.play(false);
                }
            }
            if transport(ui, Icon::Stop, recording || viewer, false, "Stop").clicked() {
                if recording {
                    self.stop_recording();
                } else {
                    // Back to the live view.
                    self.rec.viewer = None;
                }
            }
            ui.add_space(10.0);
            if let Some(r) = &self.recording {
                let t = r.elapsed().as_secs_f64();
                let color = if paused { ORANGE } else { RED };
                ui.label(egui::RichText::new(format!("{} {}", if paused { "⏸" } else { "●" }, hms(t))).size(17.0).strong().color(color));
                ui.label(format!("{} · {} kép", file_name(&r.info.video), r.info.stats.written.load(Relaxed)));
            }
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.toggle_value(&mut self.right_open, "Élőkép-beállítások").on_hover_text("A jobb oldali sáv: szenzor, utófeldolgozás, fókuszsegéd.");
                ui.toggle_value(&mut self.scopes_on, "Görbék").on_hover_text("Hullámforma, RGB-parádé, hisztogram és vektorszkóp az élőkép alatt (csak a képernyőn).");
            });
        });
        ui.horizontal(|ui| self.tag_bar(ui));
        // Second line: camera state, last message, background work.
        ui.horizontal(|ui| {
            let (color, text) = self.health();
            let (rect, _) = ui.allocate_exact_size(egui::vec2(16.0, 16.0), egui::Sense::hover());
            ui.painter().circle_filled(rect.center(), 7.0, color);
            ui.label(egui::RichText::new(text).strong());
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.weak(concat!("v", env!("CARGO_PKG_VERSION")));
                if let Some(j) = &self.rec.job {
                    let more = if self.rec.queue.is_empty() { String::new() } else { format!(" (+{} vár)", self.rec.queue.len()) };
                    ui.label(format!("Export: {}{more}", file_name(&j.video.display().to_string())));
                    ui.spinner();
                }
                let fin = self.engine.finalizing();
                if fin > 0 {
                    ui.label(format!("Lezárás: {fin}"));
                    ui.spinner();
                }
                if !self.message.is_empty() {
                    ui.separator();
                    ui.add(egui::Label::new(&self.message).truncate());
                }
            });
        });
    }

    /// Scopes of the live picture, as displayed: luma waveform, RGB
    /// parade, histogram, vectorscope.
    fn scopes_panel(&mut self, ui: &mut egui::Ui) {
        use crate::scopes::LEVELS;
        const NAMES: [&str; 4] = ["Hullámforma", "RGB-parádé", "Hisztogram", "Vektorszkóp"];
        ui.horizontal_wrapped(|ui| {
            for (on, name) in self.scope_sel.iter_mut().zip(NAMES) {
                ui.checkbox(on, name);
            }
            ui.separator();
            ui.label("Fényerő és hisztogram:");
            ui.selectable_value(&mut self.scope_sensor, false, "megjelenített").on_hover_text("A képernyőn látható kép, az utófeldolgozással (fehéregyensúly, szintek, görbék, LUT).");
            ui.selectable_value(&mut self.scope_sensor, true, "szenzor").on_hover_text("A szenzorról lejövő jel, lineárisan, a teljes skála %-ában, utófeldolgozás nélkül: ez mutatja, mi ég be ténylegesen a szenzoron (bármely csatorna ≥ 98,5%) és mi bukik be (≤ 1%). A vektorszkóp mindig a megjelenített képet mutatja.");

        });
        if self.scope_new
            && let Some(d) = &self.scope_data
        {
            self.scope_new = false;
            let images = [crate::scopes::waveform(d), crate::scopes::parade(d), crate::scopes::vectorscope(d)];
            for (slot, (img, name)) in self.scope_tex.iter_mut().zip(images.into_iter().zip(["wave", "parade", "vector"])) {
                match slot {
                    Some(t) => t.set(img, egui::TextureOptions::LINEAR),
                    None => *slot = Some(ui.ctx().load_texture(format!("scope_{name}"), img, egui::TextureOptions::LINEAR)),
                }
            }
        }
        let area = ui.available_rect_before_wrap().shrink2(egui::vec2(4.0, 4.0));
        ui.allocate_rect(area, egui::Sense::hover());
        let Some(d) = &self.scope_data else {
            ui.painter().text(area.center(), egui::Align2::CENTER_CENTER, "Nincs kép", egui::FontId::proportional(16.0), ui.visuals().weak_text_color());
            return;
        };
        let h = area.height();
        let sel: Vec<usize> = (0..4).filter(|&i| self.scope_sel[i]).collect();
        if sel.is_empty() {
            return;
        }
        let gap = 8.0;
        let square = if self.scope_sel[3] { h } else { 0.0 };
        let others = sel.iter().filter(|&&i| i != 3).count() as f32;
        let free = area.width() - square - gap * (sel.len() as f32 - 1.0);
        let wide = if others > 0.0 { (free / others).max(40.0) } else { 0.0 };
        let p = ui.painter_at(area);
        let grid = egui::Stroke::new(1.0, egui::Color32::from_white_alpha(40));
        let label = egui::Color32::from_gray(150);
        let font = egui::FontId::proportional(11.0);
        let mut x = area.left();
        for i in sel {
            let w = if i == 3 { square } else { wide };
            let r = egui::Rect::from_min_size(egui::pos2(x, area.top()), egui::vec2(w, h));
            x += w + gap;
            p.rect_filled(r, 2.0, egui::Color32::from_gray(8));
            let levels = |p: &egui::Painter| {
                for k in 0..=4 {
                    let y = r.bottom() - r.height() * k as f32 / 4.0;
                    p.line_segment([egui::pos2(r.left(), y), egui::pos2(r.right(), y)], grid);
                    p.text(egui::pos2(r.left() + 2.0, y), if k == 4 { egui::Align2::LEFT_TOP } else { egui::Align2::LEFT_BOTTOM }, format!("{}", k * 25), font.clone(), label);
                }
            };
            let full = egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0));
            match i {
                0 | 1 => {
                    if let Some(t) = &self.scope_tex[i] {
                        p.image(t.id(), r, full, egui::Color32::WHITE);
                    }
                    if i == 1 {
                        for k in 1..3 {
                            let xs = r.left() + r.width() * k as f32 / 3.0;
                            p.line_segment([egui::pos2(xs, r.top()), egui::pos2(xs, r.bottom())], egui::Stroke::new(1.0, egui::Color32::from_gray(70)));
                        }
                    }
                    levels(&p);
                }
                2 => {
                    // R, G, B as lines, luma filled; scaled to the tallest
                    // bin inside (the clipped ends may tower).
                    let top = d.hist.iter().flat_map(|hh| hh[1..LEVELS - 1].iter()).copied().max().unwrap_or(1).max(1) as f32 * 1.05;
                    let pt = |b: usize, n: u32| egui::pos2(r.left() + r.width() * b as f32 / (LEVELS - 1) as f32, r.bottom() - r.height() * (n as f32 / top).min(1.0));
                    let mut mesh = egui::Mesh::default();
                    let fill = egui::Color32::from_white_alpha(60);
                    for b in 0..LEVELS {
                        let q = pt(b, d.hist[3][b]);
                        mesh.colored_vertex(q, fill);
                        mesh.colored_vertex(egui::pos2(q.x, r.bottom()), fill);
                        if b > 0 {
                            let k = (b * 2) as u32;
                            mesh.add_triangle(k - 2, k - 1, k);
                            mesh.add_triangle(k - 1, k, k + 1);
                        }
                    }
                    p.add(mesh);
                    for (c, col) in [egui::Color32::from_rgb(230, 60, 60), egui::Color32::from_rgb(60, 210, 60), egui::Color32::from_rgb(70, 120, 255)].into_iter().enumerate() {
                        let pts: Vec<_> = (0..LEVELS).map(|b| pt(b, d.hist[c][b])).collect();
                        p.add(egui::Shape::line(pts, egui::Stroke::new(1.2, col)));
                    }
                    for k in 1..4 {
                        let xs = r.left() + r.width() * k as f32 / 4.0;
                        p.line_segment([egui::pos2(xs, r.top()), egui::pos2(xs, r.bottom())], grid);
                    }
                    // Clipped: share of the samples at the ends.
                    let (lo, hi) = (d.crushed * 100.0, d.burnt * 100.0);
                    p.text(r.left_top() + egui::vec2(4.0, 2.0), egui::Align2::LEFT_TOP, format!("bebukott {lo:.1}% · beégett {hi:.1}%"), font.clone(), label);
                }
                _ => {
                    if let Some(t) = &self.scope_tex[2] {
                        p.image(t.id(), r, full, egui::Color32::WHITE);
                    }
                    let c = r.center();
                    let s = r.width();
                    let to = |u: f32, v: f32| egui::pos2(r.left() + u * s, r.top() + v * s);
                    p.circle_stroke(c, s * 0.5 * 0.98, grid);
                    p.line_segment([egui::pos2(r.left(), c.y), egui::pos2(r.right(), c.y)], grid);
                    p.line_segment([egui::pos2(c.x, r.top()), egui::pos2(c.x, r.bottom())], grid);
                    // Skin tone line (123°, between red and yellow).
                    let a = 123f32.to_radians();
                    p.line_segment([c, c + egui::vec2(a.cos(), -a.sin()) * s * 0.5], egui::Stroke::new(1.0, egui::Color32::from_rgba_unmultiplied(255, 190, 140, 90)));
                    // 75% colour bar targets.
                    for (name, rgb) in [("R", [0.75, 0.0, 0.0]), ("Yl", [0.75, 0.75, 0.0]), ("G", [0.0, 0.75, 0.0]), ("Cy", [0.0, 0.75, 0.75]), ("B", [0.0, 0.0, 0.75]), ("Mg", [0.75, 0.0, 0.75])] {
                        let (u, v) = crate::scopes::chroma(rgb);
                        let q = to(u, v);
                        p.rect_stroke(egui::Rect::from_center_size(q, egui::vec2(10.0, 10.0)), 0.0, egui::Stroke::new(1.0, egui::Color32::from_gray(140)), egui::StrokeKind::Middle);
                        let out = (q - c).normalized() * 12.0;
                        p.text(q + out, egui::Align2::CENTER_CENTER, name, font.clone(), label);
                    }
                }
            }
            let what = if d.sensor && i != 3 { format!("{} · szenzor", NAMES[i]) } else { NAMES[i].to_string() };
            p.text(r.right_top() + egui::vec2(-4.0, 2.0), egui::Align2::RIGHT_TOP, what, font.clone(), if d.sensor && i != 3 { egui::Color32::from_rgb(230, 170, 60) } else { label });
        }
    }

    /// Tags: a box to type one (completed from the known ones with Tab,
    /// Enter tags the moment), then the known tags in a scrolling row: a
    /// click tags the moment, × deletes the tag from the list, dragging
    /// reorders them.
    fn tag_bar(&mut self, ui: &mut egui::Ui) {
        let id = ui.make_persistent_id("tag_text");
        let out = egui::TextEdit::singleline(&mut self.tag_text)
            .id(id)
            .hint_text("címke (Tab: kiegészítés, Enter: hozzáadás)")
            .desired_width(260.0)
            .lock_focus(true)
            .show(ui);
        let focused = out.response.has_focus();
        let suggestion = crate::tags::complete(&self.tags, &self.tag_text).map(String::from);
        if let Some(sug) = &suggestion {
            if focused && ui.input(|i| i.key_pressed(egui::Key::Tab)) {
                self.tag_text = sug.clone();
                let mut st = out.state.clone();
                st.cursor.set_char_range(Some(egui::text::CCursorRange::one(egui::text::CCursor::new(sug.chars().count()))));
                st.store(ui.ctx(), id);
            } else {
                // The rest of a completion in grey after the typed text.
                let typed = self.tag_text.trim_start();
                let lower = typed.to_lowercase();
                let rest = sug.to_lowercase().starts_with(&lower).then(|| sug.chars().skip(typed.chars().count()).collect::<String>());
                match rest {
                    Some(rest) if focused => {
                        let pos = out.galley_pos + egui::vec2(out.galley.size().x, 0.0);
                        let font = egui::TextStyle::Body.resolve(ui.style());
                        ui.painter().with_clip_rect(out.text_clip_rect).text(pos, egui::Align2::LEFT_TOP, rest, font, ui.visuals().weak_text_color());
                    }
                    _ => {
                        ui.weak(format!("→ {sug} (Tab)"));
                    }
                }
            }
        }
        if out.response.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
            let t = crate::tags::clean(&self.tag_text);
            if !t.is_empty() {
                self.tag_moment(&t);
                self.tag_text.clear();
            }
            out.response.request_focus();
        }
        if !self.tag_note.is_empty() {
            ui.weak(&self.tag_note);
        }
        ui.separator();
        // The known tags.
        let mut action: Option<(usize, bool)> = None;
        let mut moved: Option<(usize, usize)> = None;
        egui::ScrollArea::horizontal().id_salt("tags").show(ui, |ui| {
            ui.horizontal(|ui| {
                let font = egui::FontId::proportional(14.0);
                for (i, tag) in self.tags.iter().enumerate() {
                    let v = ui.visuals().clone();
                    let galley = ui.painter().layout_no_wrap(tag.clone(), font.clone(), v.text_color());
                    let size = egui::vec2(galley.size().x + 32.0, 22.0);
                    let (rect, resp) = ui.allocate_exact_size(size, egui::Sense::click_and_drag());
                    let cross = egui::Rect::from_min_max(egui::pos2(rect.max.x - 20.0, rect.min.y), rect.max);
                    let on_cross = resp.hover_pos().is_some_and(|p| cross.contains(p));
                    if resp.dragged() {
                        resp.dnd_set_drag_payload(i);
                    }
                    if let Some(from) = resp.dnd_release_payload::<usize>() {
                        moved = Some((*from, i));
                    }
                    let target = resp.dnd_hover_payload::<usize>().is_some_and(|f| *f != i);
                    let fill = if resp.dragged() {
                        v.selection.bg_fill
                    } else if resp.hovered() && !on_cross {
                        v.widgets.hovered.bg_fill
                    } else {
                        v.widgets.inactive.bg_fill
                    };
                    let p = ui.painter();
                    p.rect_filled(rect, 11.0, fill);
                    if target {
                        p.rect_stroke(rect, 11.0, egui::Stroke::new(2.0, ORANGE), egui::StrokeKind::Outside);
                    }
                    p.galley(rect.min + egui::vec2(10.0, (rect.height() - galley.size().y) / 2.0), galley, v.text_color());
                    let ink = if on_cross { RED } else { v.weak_text_color() };
                    p.text(cross.center(), egui::Align2::CENTER_CENTER, "×", egui::FontId::proportional(15.0), ink);
                    let resp = resp.on_hover_text("Kattintás: a pillanat címkéje · ×: törlés a listából · húzás: átrendezés");
                    if resp.clicked() {
                        action = Some((i, on_cross));
                    }
                }
            });
        });
        if let Some((from, to)) = moved.filter(|(a, b)| a != b) {
            let t = self.tags.remove(from);
            self.tags.insert(to, t);
            self.save_tags();
        }
        match action {
            Some((i, true)) => {
                self.tags.remove(i);
                self.save_tags();
            }
            Some((i, false)) => {
                let t = self.tags[i].clone();
                self.tag_moment(&t);
            }
            None => {}
        }
    }

    fn save_tags(&mut self) {
        if let Err(e) = crate::tags::save(&self.tags) {
            self.message = e;
        }
    }

    /// Tag the moment: while recording the frame at the press, while
    /// playing back the frame shown. The tag joins the known ones.
    fn tag_moment(&mut self, tag: &str) {
        if !self.tags.iter().any(|t| t == tag) {
            self.tags.push(tag.to_string());
            self.save_tags();
        }
        if let Some(r) = &self.recording {
            r.info.stats.tag(tag);
            self.tag_note = format!("„{tag}” → felvétel, {}", hms(r.elapsed().as_secs_f64()));
        } else if let Some(v) = &mut self.rec.viewer {
            let row = (v.t * v.info.fps).round() as usize;
            let csv = v.path.with_extension("csv");
            match crate::tags::edit(&csv, row, tag, true) {
                Ok(()) => {
                    v.tags = crate::tags::read(&csv);
                    self.tag_note = format!("„{tag}” → {row}. képkocka");
                }
                Err(e) => self.message = format!("Címke: {e}"),
            }
        } else {
            self.tag_note = format!("„{tag}” a listába került (nincs felvétel vagy lejátszás)");
        }
    }

    /// Start (resume) or pause the playback of the open recording.
    fn play(&mut self, on: bool) {
        let Some(v) = &mut self.rec.viewer else { return };
        if !on {
            v.player = None;
            return;
        }
        if v.error.is_some() && v.picture.is_none() {
            return;
        }
        let end = (v.info.duration - 1.0 / v.info.fps).max(0.0);
        if v.t >= end - 0.05 {
            v.t = 0.0;
        }
        let speed = v.real_fps.map_or(1.0, |f| v.info.fps / f);
        v.player = Some(Player::start(v.path.clone(), v.info.clone(), v.t, speed));
    }

    /// Technical numbers of the camera and the running recording.
    fn details(&mut self, ui: &mut egui::Ui) {
        let st = self.engine.stats();
        ui.spacing_mut().item_spacing.y = 2.0;
        let row = |ui: &mut egui::Ui, v: String| {
            ui.add(egui::Label::new(egui::RichText::new(v).small()).wrap());
        };
        row(ui, self.engine.camera_name());
        if let Some(a) = self.engine.scenario.clone() {
            actual_mode(ui, &a, &self.engine.actual(), !self.engine.hw_crop());
        }
        let lost = st.lost_at_camera.load(Relaxed);
        let bad = self.engine.camera_errors();
        row(ui, format!("{} kép · {lost} elveszett{}", st.received.load(Relaxed), if bad > 0 { format!(" · {bad} hibás") } else { String::new() }));
        if let Some(r) = &self.recording {
            let s = &r.info.stats;
            row(ui, format!("{} írva · {} sorban · {} eldobva", s.written.load(Relaxed), s.queued.load(Relaxed) - s.written.load(Relaxed), s.dropped.load(Relaxed)));
            if let Some(enc) = *s.encoder.lock().unwrap() {
                row(ui, enc.to_string());
            }
            if let Some(n) = s.format_note.lock().unwrap().as_ref() {
                ui.colored_label(RED, n.clone());
            }
            if let Some(e) = s.error.lock().unwrap().as_ref() {
                ui.colored_label(RED, e.clone());
            }
        }
    }

    /// Settings page: scenario bar on top, then the settings in collapsible
    /// groups, tests at the end.
    fn settings_page(&mut self, ui: &mut egui::Ui) {
        let busy = self.recording.is_some() || self.test.is_some();
        ui.add_enabled_ui(!busy, |ui| self.scenario_bar(ui));
        ui.separator();
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.add_enabled_ui(!busy, |ui| {
                self.camera_section(ui);
                self.image_section(ui);
                self.exposure_section(ui);
                self.dark_section(ui);
                self.recording_section(ui);
                self.preview_section(ui);
                section(ui, "Haladó: további kamerabeállítások", false, |ui| {
                    ui.small("GenICam jellemzők JSON-ban, név → érték, pl. {\"DeviceLinkThroughputLimit\": 450000000}");
                    ui.add(egui::TextEdit::multiline(&mut self.extra_json).code_editor().desired_rows(3).desired_width(f32::INFINITY));
                });
            });
            self.tests_section(ui, busy);
        });
        self.commit_edit(ui.ctx());
    }

    /// Pick / create / save / delete / try the edited scenario.
    fn scenario_bar(&mut self, ui: &mut egui::Ui) {
        egui::Grid::new("scenario_bar").num_columns(2).min_col_width(LABEL_W).spacing([12.0, 8.0]).show(ui, |ui| {
            ui.label(egui::RichText::new("Szcenárió").strong());
            ui.horizontal(|ui| {
                let mut pick = None;
                egui::ComboBox::from_id_salt("edit_scenario").width(220.0).selected_text(&self.edit.name).show_ui(ui, |ui| {
                    for s in &self.scenarios {
                        if ui.selectable_label(s.name == self.edit.name, &s.name).clicked() {
                            pick = Some(s.clone());
                        }
                    }
                });
                // The chosen one becomes the active scenario everywhere.
                if let Some(s) = pick {
                    self.apply(&s);
                }
                if ui.button("Új").on_hover_text("Új szcenárió a mostani beállításokból").clicked() {
                    self.edit = Scenario { name: "uj_szcenario".into(), ..self.edit.clone() };
                }
            });
            ui.end_row();
            ui.label("Név");
            ui.add(egui::TextEdit::singleline(&mut self.edit.name).desired_width(f32::INFINITY));
            ui.end_row();
        });
        ui.horizontal(|ui| {
            if ui.button("Mentés").on_hover_text("A kamera most ezekkel a beállításokkal fut: így menti el.").clicked()
                && let Some(s) = self.edited()
            {
                let saved = scenario::save(&self.dir, &s);
                self.reload();
                // The saved version is the active one (new name or settings
                // not yet tried: the camera switches to it).
                if saved.is_ok() && self.engine.scenario.as_ref() != Some(&s) {
                    self.apply(&s);
                }
                self.message = match saved {
                    Ok(p) => format!("Mentve és aktív: {}", p.display()),
                    Err(e) => format!("Hiba mentéskor: {e}"),
                };
            }
            // Unsaved changes of the active scenario.
            let stored = self.scenarios.iter().find(|x| x.name == self.edit.name);
            let differs = stored.is_none_or(|x| camera_differs(&x.camera, &self.edit.camera) || x.recording != self.edit.recording || x.export != self.edit.export || x.preview_lut != self.edit.preview_lut || x.device != self.edit.device);
            if differs {
                if let Some(saved) = stored.cloned()
                    && ui.button("Visszaállítás").on_hover_text("A mentett beállítások vissza a kamerára.").clicked()
                {
                    self.apply(&saved);
                }
                ui.colored_label(ORANGE, "● nem mentett módosítás");
            }
            if !self.confirm_delete_scenario {
                if ui.button("Törlés").clicked() {
                    self.confirm_delete_scenario = true;
                }
            } else {
                ui.colored_label(RED, format!("Törlöd: {}?", self.edit.name));
                if ui.button("Igen").clicked() {
                    self.message = match scenario::delete(&self.dir, &self.edit.name) {
                        Ok(()) => format!("Törölve: {}", self.edit.name),
                        Err(e) => format!("Hiba törléskor: {e}"),
                    };
                    self.confirm_delete_scenario = false;
                    self.reload();
                    // Another scenario becomes active.
                    let next = self.scenarios.first().cloned().unwrap_or_default();
                    self.apply(&next);
                }
                if ui.button("Mégse").clicked() {
                    self.confirm_delete_scenario = false;
                }
            }
        });
    }

    /// Modes of the edited scenario's camera, if read.
    fn known_modes(&self) -> &[Mode] {
        match &self.modes {
            Some((d, Ok(m))) if *d == self.edit.device => m,
            _ => &[],
        }
    }

    /// Best discovery result for a format and size on the edited camera:
    /// `None` not tested.
    fn tested(&self, f: PixelFormat, w: u32, h: u32) -> Option<Level> {
        let rank = |l: Level| match l {
            Level::Ok => 2,
            Level::Short => 1,
            Level::Fail => 0,
        };
        self.probe_results
            .iter()
            .filter(|(s, _)| s.device == self.edit.device && (s.camera.pixel_format, s.camera.width, s.camera.height) == (f, w, h))
            .map(|(_, v)| v.level)
            .max_by_key(|&l| rank(l))
    }

    /// The edited camera crops in software (UVC, or a U3V camera without ROI).
    fn sw_crop(&self) -> bool {
        match &self.engine.scenario {
            Some(a) if a.device == self.edit.device => !self.engine.hw_crop(),
            _ => !self.edit.device.hw_crop(),
        }
    }

    /// The camera chain, top down in the order the settings depend on each
    /// other: device, format (or mode), then crop, frame rate and exposure
    /// in the next sections. Only what the camera offers is listed.
    fn camera_section(&mut self, ui: &mut egui::Ui) {
        let ranges = self.ranges();
        let modes = self.known_modes().to_vec();
        let status: Vec<Option<Level>> = modes.iter().map(|m| self.tested(m.format, m.width, m.height)).collect();
        let modes_err = match &self.modes {
            Some((d, Err(e))) if *d == self.edit.device => Some(e.clone()),
            _ => None,
        };
        let sw_crop = self.sw_crop();
        // What the running camera really sends, if it is the edited one.
        let actual = self.engine.scenario.as_ref().filter(|a| a.device == self.edit.device).map(|a| (a.clone(), self.engine.actual()));
        let notes = self.fit_notes.clone();
        let mut reread = false;
        section(ui, "Kamera", true, |ui| {
            grid(ui, "cam", |ui| {
                let e = &mut self.edit;
                ui.label("Eszköz");
                ui.horizontal(|ui| {
                    egui::ComboBox::from_id_salt("device").width(260.0).selected_text(e.device.label()).show_ui(ui, |ui| {
                        for d in &self.devices {
                            ui.selectable_value(&mut e.device, d.clone(), d.label());
                        }
                    });
                    if ui.button("⟳").on_hover_text("Kameralista frissítése, és a kamera módjainak újraolvasása").clicked() {
                        self.devices = find_devices();
                        reread = true;
                    }
                });
                ui.end_row();

                if let Some(r) = &ranges {
                    // USB3 Vision: the camera's own formats; size, frame rate
                    // and exposure below, within what it allows.
                    ui.label("Formátum");
                    egui::ComboBox::from_id_salt("pixfmt").width(260.0).selected_text(format_label(e.camera.pixel_format)).show_ui(ui, |ui| {
                        for &f in &r.formats {
                            ui.selectable_value(&mut e.camera.pixel_format, f, format_label(f));
                        }
                    });
                    ui.end_row();
                } else if !modes.is_empty() {
                    // UVC: the modes the camera lists (format, size, rates).
                    ui.label("Kameramód");
                    let cap = e.camera.capture_size.unwrap_or((e.camera.width, e.camera.height));
                    let current = modes.iter().position(|m| m.format == e.camera.pixel_format && (m.width, m.height) == cap);
                    let text = current.map_or_else(|| "válassz módot".to_string(), |i| mode_label(&modes[i]));
                    egui::ComboBox::from_id_salt("mode").width(260.0).selected_text(text).show_ui(ui, |ui| {
                        for (m, st) in modes.iter().zip(&status) {
                            let (mark, tip) = match (st, m.reported) {
                                (Some(Level::Ok), _) => ("✔ ", "A felvételi teszten átment."),
                                (Some(Level::Short), _) => ("⚠ ", "A kódoló lassabb a kameránál: rövid felvételre jó."),
                                (Some(Level::Fail), _) => ("✖ ", "A felvételi teszten nem ment át."),
                                (None, true) => ("", "A kamera megadta; felvételi teszttel még nincs kipróbálva."),
                                (None, false) => ("? ", "Megnyitáskor elfogadta; felvételi teszttel még nincs kipróbálva."),
                            };
                            if *st == Some(Level::Fail) {
                                continue; // never offer what failed
                            }
                            let label = format!("{mark}{}", mode_label(m));
                            if ui.add(egui::Button::selectable(Some(m) == current.map(|i| &modes[i]), label)).on_hover_text(tip).clicked() {
                                set_mode(e, m);
                                e.camera.frame_rate = best_rate(&self.probe_results, &e.device, m).unwrap_or(m.fps);
                            }
                        }
                    });
                    ui.end_row();
                    if let Some(m) = current.map(|i| &modes[i]) {
                        ui.label("Képfrekvencia");
                        ui.horizontal(|ui| {
                            if m.rates.is_empty() {
                                ui.add(egui::Slider::new(&mut e.camera.frame_rate, 1.0..=m.fps.max(1.0)).max_decimals(1).suffix(" fps").update_while_editing(false));
                            } else {
                                // A UVC camera takes only the rates it lists.
                                for &r in &m.rates {
                                    if ui.selectable_label((e.camera.frame_rate - r).abs() < 1e-3, format!("{r} fps")).clicked() {
                                        e.camera.frame_rate = r;
                                    }
                                }
                            }
                        });
                        ui.end_row();
                    }
                } else {
                    ui.label("Kameramód");
                    ui.weak(if modes_err.is_some() { "a kamera nem adta meg" } else { "beolvasás…" });
                    ui.end_row();
                }

                if let Some((a, act)) = &actual {
                    ui.label("A kamera most küld");
                    actual_mode(ui, a, act, sw_crop);
                    ui.end_row();
                }
            });
            if !notes.is_empty() {
                ui.add(egui::Label::new(egui::RichText::new(format!("A kamera határai miatt: {}", notes.join("; "))).color(ORANGE)).wrap());
            }
            if let Some(e) = &modes_err {
                ui.colored_label(ORANGE, format!("A kamera módjai nem olvashatók: {e}"));
            } else if ranges.is_none() && modes.iter().any(|m| !m.reported) {
                ui.small("A kamera nem sorolta fel a módjait: a rendszer megnyitással kitapogatta, mit fogad el (?). A Kamera felderítése felvétellel is kipróbálja őket.");
            }
        });
        if reread {
            self.modes = None;
            self.limits = None;
        }
    }

    fn image_section(&mut self, ui: &mut egui::Ui) {
        let sw_crop = self.sw_crop();
        let mut geo = self.geometry();
        if sw_crop {
            // Crop within the size the camera is opened with.
            let c = &mut self.edit.camera;
            let cap = *c.capture_size.get_or_insert((c.width, c.height));
            let step = frame_crop_step(c.pixel_format);
            geo = Some(Geometry { sensor: cap, min_size: (16, 16), step: [step; 4] });
        }
        section(ui, "Kép és kivágás", true, |ui| {
            if sw_crop {
                let c = &self.edit.camera;
                if c.pixel_format == PixelFormat::Mjpeg {
                    ui.colored_label(ORANGE, "A kamera nem tud vágni, és az MJPEG szoftveresen sem vágható: csak a teljes kép használható.");
                } else {
                    ui.small("A kamera nem tud vágni: a program vágja ki szoftveresen a képből, ugyanúgy, mint a kamera.");
                }
            }
            grid(ui, "img", |ui| {
                let c = &mut self.edit.camera;
                let (step, sensor, min) = geo.map_or(([1; 4], (16384, 16384), (8, 8)), |g| (g.step, g.sensor, g.min_size));
                ui.label("Méret");
                ui.horizontal(|ui| {
                    ui.add(egui::DragValue::new(&mut c.width).range(min.0..=sensor.0).update_while_editing(false).speed(step[0]));
                    ui.label("×");
                    ui.add(egui::DragValue::new(&mut c.height).range(min.1..=sensor.1).update_while_editing(false).speed(step[1]));
                    if geo.is_some() && ui.button("Teljes").on_hover_text(format!("{}×{}", sensor.0, sensor.1)).clicked() {
                        (c.width, c.height, c.offset_x, c.offset_y) = (sensor.0, sensor.1, 0, 0);
                    }
                });
                ui.end_row();

                ui.label("Eltolás (X, Y)");
                ui.horizontal(|ui| {
                    ui.add(egui::DragValue::new(&mut c.offset_x).range(0..=sensor.0.saturating_sub(c.width)).update_while_editing(false).speed(step[2]));
                    ui.add(egui::DragValue::new(&mut c.offset_y).range(0..=sensor.1.saturating_sub(c.height)).update_while_editing(false).speed(step[3]));
                    if geo.is_some() && ui.button("Középre").clicked() {
                        c.offset_x = sensor.0.saturating_sub(c.width) / 2;
                        c.offset_y = sensor.1.saturating_sub(c.height) / 2;
                    }
                });
                ui.end_row();
                // The camera only takes multiples of its steps.
                if geo.is_some() {
                    c.width = (c.width / step[0] * step[0]).min(sensor.0);
                    c.height = (c.height / step[1] * step[1]).min(sensor.1);
                    c.offset_x = (c.offset_x / step[2] * step[2]).min(sensor.0 - c.width);
                    c.offset_y = (c.offset_y / step[3] * step[3]).min(sensor.1 - c.height);
                }

                ui.label("Tükrözés");
                ui.horizontal(|ui| {
                    ui.checkbox(&mut c.reverse_x, "vízszintes");
                    ui.checkbox(&mut c.reverse_y, "függőleges");
                })
                .response
                .on_hover_text("A kamera tükröz, a felvételre is hat. Mindkettő: 180°-os forgatás.");
                ui.end_row();
            });
            ui.small("Kivágás egérrel: húzz ki egy téglalapot az élőképen, vagy fogd meg a szélét.");
        });
    }

    /// Frame rate, then exposure and gain within its frame period: the
    /// sliders reach exactly as far as the camera allows.
    fn exposure_section(&mut self, ui: &mut egui::Ui) {
        // UVC: the rate is part of the mode, exposure is not set.
        let Some(r) = self.ranges() else { return };
        section(ui, "Képfrekvencia és expozíció", true, |ui| {
            grid(ui, "exp", |ui| {
                let c = &mut self.edit.camera;
                ui.label("Képfrekvencia");
                ui.horizontal(|ui| {
                    ui.add(
                        egui::Slider::new(&mut c.frame_rate, 1.0..=r.max_fps.max(1.0))
                            .logarithmic(true)
                            .max_decimals(1)
                            .suffix(" fps")
                            .update_while_editing(false),
                    );
                    if ui.button("max").clicked() {
                        c.frame_rate = r.max_fps;
                    }
                })
                .response
                .on_hover_text(format!(
                    "Legfeljebb {:.1} fps ezzel a formátummal és kivágással (a USB-vel együtt). Kisebb magasság mellett több.",
                    r.max_fps
                ));
                ui.end_row();

                let cap = cam::exposure_cap(&r, c.frame_rate);
                let (g0, g1) = r.gain_db;
                ui.label("Vezérlés");
                ui.horizontal(|ui| {
                    let mut m = if c.auto_exposure { 1 } else if c.program { 2 } else { 0 };
                    ui.radio_value(&mut m, 0, "kézi").on_hover_text("Expozíció és erősítés kézzel; élőben, újraindítás nélkül.");
                    ui.radio_value(&mut m, 1, "kamera")
                        .on_hover_text("A kamera saját automatikája: a lehető leghosszabb expozíció, majd a legkisebb erősítés, az átlagos fényerőre. Kontrasztos jelenetnél beégeti a világos részeket.");
                    ui.radio_value(&mut m, 2, "program")
                        .on_hover_text("A program szabályzó köre: a beérkező képből méri a csúcsfényt, az átlagot és a beégést, és élőben (felvétel közben is) állítja az expozíciót, majd ha kell, az erősítést.");
                    (c.auto_exposure, c.program) = (m == 1, m == 2);
                });
                ui.end_row();
                if c.auto_exposure || c.program {
                    ui.label("Expozíció");
                    ui.horizontal(|ui| {
                        let (lo, hi) = &mut c.auto_exposure_range;
                        ui.add(egui::DragValue::new(lo).range(r.exposure_us.0..=*hi).speed(10.0).max_decimals(0).suffix(" µs").update_while_editing(false));
                        ui.label("–");
                        ui.add(egui::DragValue::new(hi).range(*lo..=cap).speed(10.0).max_decimals(0).suffix(" µs").update_while_editing(false));
                        if ui.button("teljes képkocka").on_hover_text(format!("{cap:.0} µs")).clicked() {
                            *hi = cap;
                        }
                    })
                    .response
                    .on_hover_text(format!("Ezen belül állít az automatika. Felső határ: {cap:.0} µs, egy képkocka ideje {:.1} fps-nél.", c.frame_rate));
                    ui.end_row();
                    if g1 > g0 {
                        ui.label("Erősítés");
                        ui.horizontal(|ui| {
                            let (lo, hi) = &mut c.auto_gain_range;
                            ui.add(egui::DragValue::new(lo).range(g0..=*hi).speed(0.1).suffix(" dB").update_while_editing(false));
                            ui.label("–");
                            ui.add(egui::DragValue::new(hi).range(*lo..=g1).speed(0.1).suffix(" dB").update_while_editing(false));
                        })
                        .response
                        .on_hover_text("Nagyobb erősítés: világosabb, de zajosabb kép.");
                        ui.end_row();
                    }
                    if c.auto_exposure {
                        ui.label("Célfényerő");
                        ui.add(egui::Slider::new(&mut c.auto_target, 5.0..=80.0).fixed_decimals(0).suffix(" %"))
                            .on_hover_text("Erre az átlagos fényerőre állít az automatika. Ha a világos részek beégnek, csökkentsd. A kamera alapértéke kb. 50%, ez világos ablakos jelenetnél a kép ötödét beégeti; 25%-nál kb. 1%-ot.");
                        ui.end_row();
                    } else {
                        ui.label("Mérés");
                        ui.horizontal(|ui| {
                            for (v, label) in [(scenario::Metering::Balanced, "kiegyensúlyozott"), (scenario::Metering::Highlights, "csúcsfény (nem ég be)"), (scenario::Metering::Mean, "átlag")] {
                                if ui.radio(c.metering == v, label).clicked() && c.metering != v {
                                    (c.metering, c.program_target) = (v, v.default_target());
                                }
                            }
                        });
                        ui.end_row();
                        ui.label("Cél");
                        let mut pct = c.program_target * 100.0;
                        if ui.add(egui::Slider::new(&mut pct, 5.0..=95.0).fixed_decimals(0).suffix(" %").update_while_editing(false)).changed() {
                            c.program_target = pct / 100.0;
                        }
                        ui.end_row();
                        ui.label("Sebesség");
                        ui.add(egui::Slider::new(&mut c.program_rate, 0.05..=5.0).logarithmic(true).max_decimals(2).suffix(" Hz").update_while_editing(false));
                        ui.end_row();
                        ui.label("Mérve");
                        ui.small(&self.engine.control.status);
                        ui.end_row();
                    }
                } else {
                    ui.label("Expozíció");
                    ui.add(egui::Slider::new(&mut c.exposure_us, r.exposure_us.0..=cap).logarithmic(true).max_decimals(0).suffix(" µs").update_while_editing(false))
                        .on_hover_text(format!("Legfeljebb {cap:.0} µs: egy képkocka ideje {:.1} fps-nél.", c.frame_rate));
                    ui.end_row();
                    if g1 > g0 {
                        ui.label("Erősítés");
                        ui.add(egui::Slider::new(&mut c.gain_db, g0..=g1).max_decimals(1).suffix(" dB").update_while_editing(false));
                        ui.end_row();
                    }
                }
            });
        });
    }

    fn recording_section(&mut self, ui: &mut egui::Ui) {
        section(ui, "Felvétel és export", true, |ui| {
            grid(ui, "rec", |ui| {
                let e = &mut self.edit;
                let f = e.camera.pixel_format;
                ui.label("Felvétel");
                ui.horizontal(|ui| {
                    ui.radio_value(&mut e.recording.corrected, true, "korrigált kép")
                        .on_hover_text("Amit az élőkép mutat: fehéregyensúly, szintek, LUT, fényerő, kontraszt, a GPU-n minden képre. 10 bites YUV 4:2:0, BT.709. A levágott sötét és világos rész elvész.");
                    ui.radio_value(&mut e.recording.corrected, false, "nyers szenzoradat")
                        .on_hover_text("A kamera képe változatlanul (Bayer/Mono, bitre pontosan, vagy a 8 bites zajgörbével).");
                });
                ui.end_row();
                let corrected = e.recording.corrected;
                ui.label("Kódoló");
                if f == PixelFormat::Mjpeg && !corrected {
                    ui.label("MJPEG: a kamera képe változatlanul kerül a fájlba");
                } else {
                    let label = encoder::PROFILES.iter().find(|p| p.id == e.recording.encoder).map_or("auto (veszteségmentes)", |p| p.label);
                    egui::ComboBox::from_id_salt("encoder").width(320.0).selected_text(label).show_ui(ui, |ui| {
                        ui.selectable_value(&mut e.recording.encoder, "auto".to_string(), "auto (veszteségmentes)");
                        // Only what can record this format.
                        for p in encoder::available().into_iter().filter(|p| corrected || encoder_fits(p, f)) {
                            ui.selectable_value(&mut e.recording.encoder, p.id.to_string(), p.label);
                        }
                    });
                }
                ui.end_row();

                if e.recording.encoder == "hevc_qsv" && (corrected || f != PixelFormat::Mjpeg) {
                    ui.label("GPU minőség");
                    ui.add(egui::Slider::new(&mut e.recording.gpu_q, 8..=30).text("q (kisebb = pontosabb)"))
                        .on_hover_text("Intel GPU HEVC minőség. q8: a legpontosabb, amit a low-power mód tud (12 bites görbés felvétel, 1080p, 120 fps: kb. 3–5 GB/perc, zaj +50–60%). Nagyobb q: kisebb fájl, nagyobb hiba.");
                    ui.end_row();
                }

                // Only 10/12-bit raw samples have a curve to choose.
                let deep = f.is_single_channel() && f.bits() > 8;
                if deep && !corrected {
                ui.label("8 bites görbe");
                // The GPU encodes at most 10 bit: 12-bit samples only on the curve.
                let forced = needs_curve(e);
                ui.add_enabled(!forced, egui::Checkbox::new(&mut e.recording.curve8, "10/12 bites kép 8 biten, a zajhoz illesztett görbével"))
                    .on_hover_text("A teljes dinamikatartomány megmarad 8 biten: a szinteket a szenzor zajához igazítja (sötétben sűrűn, világosban ritkán), a kerekítés a zajt kb. 5%-kal növeli. Az export és a lejátszó visszaalakítja lineárisra. Fele akkora adat, mint a 16 bites tárolás.")
                    .on_disabled_hover_text("A GPU-kódoló legfeljebb 10 bitet tud: 12 bites képet csak a görbével vesz fel.");
                ui.end_row();
                }

                ui.label("Mappa");
                let mut dir = e.recording.output_dir.display().to_string();
                if ui.add(egui::TextEdit::singleline(&mut dir).desired_width(320.0)).changed() {
                    e.recording.output_dir = dir.into();
                }
                ui.end_row();
            });
            ui.add_space(4.0);
            ui.label(egui::RichText::new("A főoldal Export gombja:").strong());
            export_editor(ui, &mut self.edit.export, "scenario_export");
        });
    }

    fn preview_section(&mut self, ui: &mut egui::Ui) {
        section(ui, "Élőkép", false, |ui| {
            grid(ui, "lut", |ui| {
                let e = &mut self.edit;
                ui.label("S-Log LUT");
                let current = e.preview_lut.clone().unwrap_or_else(|| "nincs".into());
                egui::ComboBox::from_id_salt("lut").width(320.0).selected_text(current).show_ui(ui, |ui| {
                    ui.selectable_value(&mut e.preview_lut, None, "nincs");
                    for name in lut::list(&self.lut_dir) {
                        ui.selectable_value(&mut e.preview_lut, Some(name.clone()), name);
                    }
                });
                ui.end_row();
            });
            self.view_controls(ui);
        });
    }

    /// Limits, recording test and camera discovery, with their results.
    fn tests_section(&mut self, ui: &mut egui::Ui, busy: bool) {
        let limits = self.current_limits().cloned();
        let mut load = None;
        section(ui, "Tesztek és felmérés", false, |ui| {
            ui.add_enabled_ui(!busy, |ui| {
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .button("Határok felmérése")
                        .on_hover_text("Felvétel nélkül, pár másodperc alatt kiolvassa a kamerából: szenzorméret, expozíció- és erősítéstartomány, legnagyobb fps formátumonként és magasságonként.")
                        .clicked()
                    {
                        self.message = "Kamera határainak felmérése…".into();
                        self.limits_pending = true;
                    }
                    if ui
                        .button("Felvételi teszt")
                        .on_hover_text("Rögzít a megadott ideig, és ellenőrzi, hogy nem veszett-e el képkocka, és bírja-e a kódoló a tempót. A tesztfájlokat utána törli.")
                        .clicked()
                        && let Some(s) = self.edited()
                    {
                        self.test_result = None;
                        match probe::Test::start(&mut self.engine, &s, self.test_secs) {
                            Ok(t) => self.test = Some((t, s)),
                            Err(v) => self.test_result = Some(v),
                        }
                    }
                    if ui
                        .button("Kamera felderítése")
                        .on_hover_text("Minden módot felvételi teszttel is kipróbál (lassú). Legtöbbször elég a Határok felmérése.")
                        .clicked()
                        && let Some(s) = self.edited()
                    {
                        self.start_probe(s);
                    }
                    ui.label("tesztidő");
                    ui.add(egui::DragValue::new(&mut self.test_secs).range(2.0..=600.0).suffix(" s"));
                });
            });
            if let Some((t, s)) = &self.test {
                ui.horizontal(|ui| {
                    ui.spinner();
                    let left = self.probe_queue.len();
                    let more = if left > 0 { format!(", még {left} van hátra") } else { String::new() };
                    ui.label(format!("Teszt: {} ({:.0}/{:.0} s){more}", s.name, t.elapsed(), self.test_secs));
                    if left > 0 && ui.button("Leállítás").on_hover_text("A futó teszt még befejeződik.").clicked() {
                        self.probe_queue.clear();
                    }
                });
            }
            if let Some(v) = &self.test_result {
                ui.colored_label(level_color(v.level), &v.text);
            }
            self.probe_table(ui);
            match self.limits.as_ref().filter(|(d, _)| *d == self.edit.device).map(|(_, l)| l) {
                Some(Ok(l)) => {
                    ui.add_space(4.0);
                    ui.label(egui::RichText::new("A kamera határai").strong());
                    ui.add_enabled_ui(!busy, |ui| load = limits_table(ui, l));
                }
                Some(Err(e)) => {
                    ui.label(e);
                }
                None => {}
            }
        });
        if let (Some((f, h, fps)), Some(l)) = (load, limits.as_ref()) {
            let c = &mut self.edit.camera;
            c.pixel_format = f;
            c.width = c.width.min(l.sensor.0) / l.step[0] * l.step[0];
            c.height = h;
            c.offset_x = (l.sensor.0 - c.width) / 2 / l.step[2] * l.step[2];
            c.offset_y = (l.sensor.1 - h) / 2 / l.step[3] * l.step[3];
            c.frame_rate = fps;
        }
    }

    /// Every scenario's output folder (once each).
    fn recording_dirs(&self) -> Vec<PathBuf> {
        let mut dirs: Vec<PathBuf> = self.scenarios.iter().map(|s| s.recording.output_dir.clone()).collect();
        dirs.extend(self.rec.folders.iter().cloned());
        dirs.sort();
        dirs.dedup();
        dirs
    }

    fn open_viewer(&mut self, path: PathBuf) {
        let real_fps = self.rec.list.iter().find(|r| r.video == path).and_then(|r| Some(r.frames? as f64 / r.seconds?));
        self.rec.viewer = Some(match recordings::media_info(&path) {
            Ok(info) => Viewer { tags: crate::tags::read(&path.with_extension("csv")), path, info, t: 0.0, shown: None, busy: None, picture: None, error: None, real_fps, player: None },
            Err(e) => Viewer {
                path,
                info: MediaInfo { width: 0, height: 0, duration: 0.0, fps: 25.0, pix_fmt: String::new(), format: None, curve: false },
                t: 0.0,
                shown: Some(0.0),
                busy: None,
                picture: None,
                error: Some(e),
                real_fps,
                player: None,
                tags: Vec::new(),
            },
        });
    }

    /// The browsed video: frame, time slider and step buttons.
    fn viewer(&mut self, ui: &mut egui::Ui) {
        let gpu = self.gpu.clone();
        let Some(v) = &mut self.rec.viewer else { return };
        // Pictures of the running playback; it ends at the end of the video.
        if let Some(p) = &v.player {
            let mut last = None;
            let mut ended = false;
            loop {
                match p.rx.try_recv() {
                    Ok(x) => last = Some(x),
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                    Err(_) => {
                        ended = true;
                        break;
                    }
                }
            }
            if let Some((t, img)) = last {
                match img {
                    Ok(pic) => {
                        show_pic(&mut v.picture, gpu.as_ref(), pic);
                        v.error = None;
                    }
                    Err(e) => v.error = Some(e),
                }
                v.t = t;
                v.shown = Some(t);
            }
            if ended {
                v.player = None;
            }
            ui.ctx().request_repaint_after(Duration::from_millis(15));
        }
        // Collect a finished decode, start the next if the time moved.
        if let Some(rx) = &v.busy {
            match rx.try_recv() {
                Ok(Ok(pic)) => {
                    show_pic(&mut v.picture, gpu.as_ref(), pic);
                    v.error = None;
                    v.busy = None;
                }
                Ok(Err(e)) => {
                    v.error = Some(e);
                    v.busy = None;
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
                Err(_) => v.busy = None,
            }
        }
        if v.player.is_none() && v.busy.is_none() && v.shown != Some(v.t) {
            let (tx, rx) = std::sync::mpsc::channel();
            let (path, info, t) = (v.path.clone(), v.info.clone(), v.t);
            std::thread::spawn(move || {
                let _ = tx.send(recordings::decode_frame(&path, &info, t, PREVIEW_MAX_WIDTH as u32).and_then(still_pic));
            });
            v.busy = Some(rx);
            v.shown = Some(v.t);
        }

        let name = v.path.file_name().unwrap_or_default().to_string_lossy().into_owned();
        let fmt = v.info.format.map_or(v.info.pix_fmt.clone(), |f| f.name().to_string());
        ui.horizontal_wrapped(|ui| {
            ui.strong(&name);
            ui.label(format!("{}×{} {fmt} · {:.1} s · {:.2} fps", v.info.width, v.info.height, v.info.duration, v.info.fps));
            if v.busy.is_some() {
                ui.spinner();
            }
        });
        let dt = 1.0 / v.info.fps;
        let end = (v.info.duration - dt).max(0.0);
        ui.horizontal(|ui| {
            let mut step = |ui: &mut egui::Ui, label: &str, d: f64| {
                if ui.add_enabled(v.player.is_none(), egui::Button::new(label)).clicked() {
                    v.t = (v.t + d).clamp(0.0, end);
                }
            };
            step(ui, "⏮ 1 s", -1.0);
            step(ui, "◀", -dt);
            step(ui, "▶", dt);
            step(ui, "1 s ⏭", 1.0);
            let n = (v.t * v.info.fps).round() as u64;
            match v.real_fps {
                Some(f) => ui.label(format!("képkocka {n} · valós idő {:.3} s ({f:.2} fps)", n as f64 / f)),
                None => ui.label(format!("képkocka {n}")),
            };
        });
        ui.spacing_mut().slider_width = ui.available_width() - 80.0;
        let before = v.t;
        // Clamp only the operator's edits: clamping the playback's own time
        // would count as a seek and restart the playback (with a missing
        // video length: the first two pictures over and over).
        let seek = ui.add(egui::Slider::new(&mut v.t, 0.0..=end).clamping(egui::SliderClamping::Edits).suffix(" s").fixed_decimals(2));
        // Seeking while playing: play on from there.
        if v.player.is_some() && seek.changed() && v.t != before {
            let speed = v.real_fps.map_or(1.0, |f| v.info.fps / f);
            v.player = Some(Player::start(v.path.clone(), v.info.clone(), v.t, speed));
        }
        if !v.tags.is_empty() && v.info.duration > 0.0 {
            // Tagged frames as ticks on the slider's rail.
            let r = seek.rect;
            let knob = r.height() / 2.5;
            let rail = ui.spacing().slider_width - 2.0 * knob;
            for (row, _) in &v.tags {
                let x = r.left() + knob + (*row as f64 / v.info.fps / end.max(1e-9)).min(1.0) as f32 * rail;
                ui.painter().line_segment([egui::pos2(x, r.bottom() - 6.0), egui::pos2(x, r.bottom() + 2.0)], egui::Stroke::new(2.0, ORANGE));
            }
            let now = (v.t * v.info.fps).round() as usize;
            let mut jump = None;
            let mut remove = None;
            egui::ScrollArea::horizontal().id_salt("viewer_tags").show(ui, |ui| {
                ui.horizontal(|ui| {
                    ui.label("Címkék:");
                    for (row, tags) in &v.tags {
                        let here = *row == now;
                        let text = format!("{:.2} s: {}", *row as f64 / v.info.fps, tags.join(", "));
                        if ui.add(egui::Button::new(text).small().selected(here)).on_hover_text(format!("{row}. képkocka; kattintás: ide ugrik")).clicked() {
                            jump = Some(*row);
                        }
                        if here {
                            for t in tags {
                                if ui.small_button(format!("× {t}")).on_hover_text("A címke törlése erről a képkockáról").clicked() {
                                    remove = Some(t.clone());
                                }
                            }
                        }
                    }
                });
            });
            if let Some(row) = jump {
                v.t = (row as f64 / v.info.fps).clamp(0.0, end);
                if v.player.is_some() {
                    let speed = v.real_fps.map_or(1.0, |f| v.info.fps / f);
                    v.player = Some(Player::start(v.path.clone(), v.info.clone(), v.t, speed));
                }
            }
            if let Some(t) = remove {
                let csv = v.path.with_extension("csv");
                match crate::tags::edit(&csv, now, &t, false) {
                    Ok(()) => v.tags = crate::tags::read(&csv),
                    Err(e) => v.error = Some(format!("Címke: {e}")),
                }
            }
        }
        if let Some(e) = &v.error {
            ui.colored_label(egui::Color32::from_rgb(200, 60, 50), e);
        }
        if let Some(t) = &v.picture {
            let area = ui.available_rect_before_wrap();
            let ts = t.size();
            let scale = (area.width() / ts.x).min(area.height() / ts.y).max(0.01);
            let rect = egui::Rect::from_center_size(area.center(), ts * scale);
            ui.allocate_rect(rect, egui::Sense::hover());
            t.paint(ui.painter(), rect);
        }
    }

    fn refresh_recordings(&mut self) {
        self.rec.list = recordings::list(&self.recording_dirs());
        self.rec.loaded = true;
        self.rec.refreshed = Some(Instant::now());
    }

    /// Recordings that must not be touched: being recorded or exported.
    fn busy(&self, video: &std::path::Path) -> bool {
        let recording = self.recording.as_ref().is_some_and(|r| std::path::Path::new(&r.info.video) == video);
        recording || self.rec.job.as_ref().is_some_and(|j| j.video == video) || self.rec.queue.iter().any(|(v, _)| v == video)
    }

    /// Advance the export queue: finish the running job, start the next.
    fn poll_export(&mut self) {
        if let Some(job) = &mut self.rec.job {
            let state = job.poll();
            let name = job.video.file_name().unwrap_or_default().to_string_lossy().into_owned();
            match state {
                JobState::Running => return,
                JobState::Done => {
                    let deleted = if job.settings.delete_after { ", nyers felvétel törölve" } else { "" };
                    let secs = job.started.elapsed().as_secs_f64();
                    self.rec.log.push((true, format!("{name} → {} ({secs:.0} s){deleted}", job.output.display())));
                    self.message = format!("Export kész: {}", job.output.display());
                    self.export_result.insert(job.video.clone(), Ok(job.output.clone()));
                }
                JobState::Failed(e) => {
                    self.rec.log.push((false, format!("{name}: {e}")));
                    self.message = format!("Export hiba: {name}: {e}");
                    self.export_result.insert(job.video.clone(), Err(e));
                }
            }
            self.rec.job = None;
            self.refresh_recordings();
        }
        while let Some((video, settings)) = self.rec.queue.pop_front() {
            match Job::start(&video, &settings) {
                Ok(j) => {
                    self.rec.job = Some(j);
                    break;
                }
                Err(e) => self.rec.log.push((false, format!("{}: {e}", video.display()))),
            }
        }
    }

    /// Stop the running export and drop the waiting ones.
    fn cancel_export(&mut self) {
        if let Some(mut j) = self.rec.job.take() {
            j.cancel();
            let name = file_name(&j.video.display().to_string());
            self.rec.log.push((false, format!("{name}: megszakítva")));
            self.export_result.insert(j.video.clone(), Err("megszakítva".into()));
        }
        self.rec.queue.clear();
    }

    fn start_probe(&mut self, base: Scenario) {
        self.test_result = None;
        self.probe_results.clear();
        let modes = self.engine.modes(&base);
        self.modes = Some((base.device.clone(), modes.clone()));
        match modes {
            Ok(modes) if !modes.is_empty() => {
                self.probe_queue = probe::plan(&base, &modes).into();
                self.probe_base = Some(base);
            }
            Ok(_) => self.test_result = Some(Verdict::fail("A kamera nem adott rögzíthető módot.".into())),
            Err(e) => self.test_result = Some(Verdict::fail(format!("A kamera nem kérdezhető le: {e}"))),
        }
    }

    /// Advance the running test; during discovery start the next one, and
    /// when all are done go back to the edited scenario.
    fn poll_test(&mut self) {
        if let Some((t, _)) = &mut self.test {
            let Some(v) = t.poll(&mut self.engine) else { return };
            let (_, s) = self.test.take().unwrap();
            if self.probe_base.is_some() {
                let modes = self.known_modes().to_vec();
                if let Some(r) = probe::raw_retry(&s, &v).or_else(|| probe::lower_rate(&s, &v, &modes)) {
                    self.probe_queue.push_front(r);
                }
                self.probe_results.push((s, v));
            } else {
                self.test_result = Some(v);
            }
        }
        if self.probe_base.is_none() {
            return;
        }
        match self.probe_queue.pop_front() {
            Some(s) => match probe::Test::start(&mut self.engine, &s, self.test_secs) {
                Ok(t) => self.test = Some((t, s)),
                Err(v) => self.probe_results.push((s, v)),
            },
            None => {
                let base = self.probe_base.take().unwrap();
                if let Err(e) = self.engine.apply(&base) {
                    self.message = format!("Vissza a szerkesztett szcenárióra: {e}");
                }
            }
        }
    }

    /// Discovery results; "Betöltés" puts a mode into the editor.
    fn probe_table(&mut self, ui: &mut egui::Ui) {
        if self.probe_results.is_empty() {
            return;
        }
        ui.label("Kamera felderítése – a Betöltés gombbal a szerkesztőbe kerül, aztán Mentés:");
        let mut load = None;
        egui::ScrollArea::vertical().id_salt("probe").max_height(220.0).show(ui, |ui| {
            egui::Grid::new("probe_grid").striped(true).show(ui, |ui| {
                for (i, (s, v)) in self.probe_results.iter().enumerate() {
                    let c = &s.camera;
                    ui.label(c.pixel_format.name());
                    ui.label(format!("{}x{}", c.width, c.height));
                    ui.label(format!("{} fps", c.frame_rate));
                    ui.label(&s.recording.encoder);
                    ui.colored_label(level_color(v.level), v.text.lines().next().unwrap_or("")).on_hover_text(&v.text);
                    if ui.button("Betöltés").clicked() {
                        load = Some(i);
                    }
                    ui.end_row();
                }
            });
        });
        if let Some(i) = load {
            let s = self.probe_results[i].0.clone();
            self.extra_json = extra_to_json(&s);
            self.edit = s;
        }
    }

    /// The edited scenario with the extra-features JSON parsed in.
    fn edited(&mut self) -> Option<Scenario> {
        let mut s = self.edit.clone();
        let text = self.extra_json.trim();
        if !text.is_empty() {
            match serde_json::from_str(text) {
                Ok(m) => s.camera.extra = m,
                Err(e) => {
                    self.message = format!("Hibás JSON a további beállításokban: {e}");
                    return None;
                }
            }
        } else {
            s.camera.extra.clear();
        }
        // The preview look is adjusted live on the active scenario.
        if let Some(active) = self.engine.scenario.as_ref().filter(|a| a.name == s.name) {
            s.view = active.view.clone();
        }
        if s.name.trim().is_empty() {
            self.message = "A névnek nem szabad üresnek lennie.".into();
            return None;
        }
        Some(s)
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        if let Some(mut sh) = self.shots.take() {
            if sh.tick(self, &ctx) {
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            } else {
                self.shots = Some(sh);
            }
        }
        self.watch_camera();
        self.update_preview();
        self.poll_test();
        // While recording: live view only, no settings window.
        let recording = self.recording.is_some();
        if recording {
            self.page = Page::Main;
            self.rec.viewer = None;
        }
        if !self.styled {
            self.styled = true;
            ctx.global_style_mut(|s| {
                s.spacing.item_spacing = egui::vec2(8.0, 6.0);
                s.spacing.button_padding = egui::vec2(10.0, 4.0);
                s.spacing.interact_size.y = 24.0;
            });
        }
        if self.page == Page::Settings {
            // A UVC camera's modes are its choices: read them once.
            if matches!(self.edit.device, Device::Uvc { .. })
                && self.modes.as_ref().is_none_or(|(d, _)| *d != self.edit.device)
                && !self.limits_pending
                && self.recording.is_none()
                && self.test.is_none()
            {
                self.message = "Kamera határainak felmérése…".into();
                self.limits_pending = true;
            } else if self.limits_pending {
                // A frame later, so the message is on screen during the wait.
                self.limits_pending = false;
                self.read_limits();
            }
        }
        self.poll_export();
        egui::Panel::bottom("transport").show(ui, |ui| {
            ui.add_space(6.0);
            self.transport_bar(ui);
            ui.add_space(4.0);
        });
        egui::Panel::left("left").resizable(false).exact_size(220.0).show(ui, |ui| {
            ui.add_space(8.0);
            egui::ScrollArea::vertical().show(ui, |ui| self.left_panel(ui));
        });
        let mut open = self.right_open;
        egui::Panel::right("right").resizable(false).exact_size(380.0).show_collapsible(ui, &mut open, |ui| {
            ui.add_space(8.0);
            egui::ScrollArea::vertical().id_salt("right").show(ui, |ui| self.right_panel(ui));
        });
        self.right_open = open;
        if self.scopes_on && self.rec.viewer.is_none() {
            egui::Panel::bottom("scopes").resizable(false).exact_size(260.0).show(ui, |ui| self.scopes_panel(ui));
        }
        if self.page == Page::Settings {
            let mut open = true;
            egui::Window::new("Beállítások")
                .open(&mut open)
                .default_pos([420.0, 40.0])
                .default_size([620.0, 820.0])
                .collapsible(false)
                .show(&ctx, |ui| self.settings_page(ui));
            if !open {
                self.page = Page::Main;
            }
        }
        // Recording: only the crop position may move (its size is fixed).
        let crop = if self.test.is_some() {
            Crop::Off
        } else if recording {
            if self.engine.hw_crop() { Crop::Move } else { Crop::Off }
        } else {
            Crop::Full
        };
        egui::CentralPanel::default().show(ui, |ui| {
            if self.rec.viewer.is_some() {
                self.viewer(ui);
            } else {
                self.preview(ui, true, crop);
            }
        });
        ctx.request_repaint_after(PREVIEW_INTERVAL);
    }

    fn on_exit(&mut self) {
        if let Some(j) = &mut self.rec.job {
            j.cancel();
        }
        self.engine.finish_recording();
    }
}

const GREEN: egui::Color32 = egui::Color32::from_rgb(40, 150, 70);
const ORANGE: egui::Color32 = egui::Color32::from_rgb(200, 130, 20);
const RED: egui::Color32 = egui::Color32::from_rgb(200, 40, 40);
const BLUE: egui::Color32 = egui::Color32::from_rgb(30, 100, 190);

/// Width of the label column in settings grids.
const LABEL_W: f32 = 150.0;

/// "YUYV 1280×720 · 30 fps" (largest rate).
/// Pixel format with what it means.
fn format_label(f: PixelFormat) -> String {
    let kind = if f.is_bayer() {
        "nyers színes"
    } else if f.is_single_channel() {
        "szürke"
    } else if f == PixelFormat::Mjpeg {
        "tömörített"
    } else {
        "színes"
    };
    format!("{} · {} bit, {kind}", f.name(), f.bits())
}

/// The encoder can record frames of format `f`.
fn encoder_fits(p: &encoder::Profile, f: PixelFormat) -> bool {
    // GPU: grey/Bayer up to 10 bit, deeper ones on the 8-bit curve.
    !p.hardware || f.bits() <= 10 || f.is_single_channel()
}

/// The two differ at most in what is set live: exposure and gain, and the
/// program's loop settings.
fn light_only(a: &scenario::CameraSettings, b: &scenario::CameraSettings) -> bool {
    let mut b = b.clone();
    (b.exposure_us, b.gain_db) = (a.exposure_us, a.gain_db);
    (b.metering, b.program_target, b.program_rate) = (a.metering, a.program_target, a.program_rate);
    *a == b
}

/// Camera settings as saved: under the program's loop exposure and gain
/// are not part of them.
fn camera_differs(saved: &scenario::CameraSettings, now: &scenario::CameraSettings) -> bool {
    let mut n = now.clone();
    if n.program && saved.program {
        (n.exposure_us, n.gain_db) = (saved.exposure_us, saved.gain_db);
    }
    *saved != n
}

/// A GPU encoder with raw 12-bit samples: only on the 8-bit curve.
fn needs_curve(s: &Scenario) -> bool {
    if s.recording.corrected {
        return false;
    }
    let f = s.camera.pixel_format;
    let gpu = encoder::PROFILES.iter().any(|p| p.id == s.recording.encoder && p.hardware);
    gpu && f.is_single_channel() && f.bits() > 10
}

/// Recording settings that follow the camera's: an encoder that cannot
/// take the format goes back to auto, the GPU at 12 bit uses the curve.
fn fit_recording(s: &mut Scenario) -> Option<String> {
    let f = s.camera.pixel_format;
    if let Some(p) = encoder::PROFILES.iter().find(|p| p.id == s.recording.encoder)
        && !s.recording.corrected
        && !encoder_fits(p, f)
    {
        s.recording.encoder = "auto".into();
        return Some(format!("{} nem tudja a {} formátumot: kódoló auto", p.label, f.name()));
    }
    if needs_curve(s) && !s.recording.curve8 {
        s.recording.curve8 = true;
        return Some("12 bites kép a GPU-val: a 8 bites görbe bekapcsolva".into());
    }
    None
}

fn mode_label(m: &Mode) -> String {
    format!("{} {}×{} · {} fps", m.format.name(), m.width, m.height, m.fps)
}

/// Put a camera mode into a scenario: format, frame rate, and the full
/// size (uncropped). Cameras that crop in software are opened at it.
fn set_mode(s: &mut Scenario, m: &Mode) {
    let c = &mut s.camera;
    c.pixel_format = m.format;
    (c.width, c.height, c.offset_x, c.offset_y) = (m.width, m.height, 0, 0);
    c.frame_rate = m.fps;
    c.capture_size = (!s.device.hw_crop()).then_some((m.width, m.height));
}

/// Fit `s` to one of a UVC camera's modes: the same format and size if
/// the camera has it (a listed frame rate), else the first mode of the
/// same format, else its first mode. Returns what changed.
fn fit_mode(s: &mut Scenario, modes: &[Mode]) -> Option<String> {
    let c = &s.camera;
    let cap = c.capture_size.unwrap_or((c.width, c.height));
    if let Some(m) = modes.iter().find(|m| m.format == c.pixel_format && (m.width, m.height) == cap) {
        let ok = if m.rates.is_empty() { c.frame_rate > 0.0 && c.frame_rate <= m.fps + 1e-3 } else { m.rates.iter().any(|r| (r - c.frame_rate).abs() < 1e-3) };
        if ok {
            return None;
        }
        let old = c.frame_rate;
        s.camera.frame_rate = m.fps;
        return Some(format!("{old} fps helyett {} fps (a kamera ezzel a móddal ezt adja)", m.fps));
    }
    let m = modes.iter().find(|m| m.format == c.pixel_format).or(modes.first())?;
    let old = format!("{} {}×{}", c.pixel_format.name(), cap.0, cap.1);
    set_mode(s, m);
    Some(format!("{old} helyett {} (a kamera saját módja)", mode_label(m)))
}

/// Highest frame rate that passed the recording test for this mode.
fn best_rate(results: &[(Scenario, Verdict)], device: &Device, m: &Mode) -> Option<f64> {
    results
        .iter()
        .filter(|(s, v)| s.device == *device && v.level != Level::Fail)
        .filter(|(s, _)| (s.camera.pixel_format, s.camera.width, s.camera.height) == (m.format, m.width, m.height))
        .map(|(s, _)| s.camera.frame_rate)
        .max_by(f64::total_cmp)
}

fn frame_crop_step(f: PixelFormat) -> u32 {
    crate::frame::crop_step(f).unwrap_or(1)
}

/// What the camera really sends, red where it differs from the request.
fn actual_mode(ui: &mut egui::Ui, s: &Scenario, a: &crate::engine::Actual, sw_crop: bool) {
    let c = &s.camera;
    let Some(f) = a.format else {
        ui.weak("még nem érkezett kép");
        return;
    };
    let want = if sw_crop { c.capture_size.unwrap_or((c.width, c.height)) } else { (c.width, c.height) };
    let fps = a.fps.map_or("…".into(), |v| format!("{v:.1} fps"));
    let text = format!("{} {}×{} · {fps}", f.name(), a.width, a.height);
    let mut problems = Vec::new();
    if f != c.pixel_format {
        problems.push(format!("{} helyett {}-t küld, a felvétel is ilyen lesz", c.pixel_format.name(), f.name()));
    }
    if (a.width, a.height) != want {
        problems.push(format!("{}×{} helyett", want.0, want.1));
    }
    if a.fps.is_some_and(|v| v < c.frame_rate * 0.95) && !c.extra.get("TriggerMode").is_some_and(|v| v == "On") {
        problems.push(format!("a kért {} fps helyett", c.frame_rate));
    }
    ui.vertical(|ui| {
        if problems.is_empty() {
            ui.colored_label(GREEN, text);
        } else {
            ui.colored_label(RED, text);
            ui.colored_label(RED, problems.join("; "));
        }
        if sw_crop && (c.width, c.height) != want {
            ui.small(format!("szoftveresen kivágva: {}×{} ({}, {})", c.width, c.height, c.offset_x, c.offset_y));
        }
    });
}

/// A collapsible group of settings.
/// A card of the left panel.
fn card(ui: &mut egui::Ui, title: &str, add: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::group(ui.style()).inner_margin(6.0).corner_radius(6.0).show(ui, |ui| {
        ui.set_width(ui.available_width());
        if !title.is_empty() {
            ui.label(egui::RichText::new(title).strong().size(15.0));
            ui.add_space(2.0);
        }
        add(ui);
    });
    ui.add_space(6.0);
}

/// A labelled bar: green, orange above 70%, red above 90%.
fn bar(ui: &mut egui::Ui, label: &str, frac: f32, text: String) {
    let frac = frac.clamp(0.0, 1.0);
    let (rect, _) = ui.allocate_exact_size(egui::vec2(ui.available_width(), 18.0), egui::Sense::hover());
    let p = ui.painter();
    p.rect_filled(rect, 3.0, ui.visuals().extreme_bg_color);
    let color = if frac > 0.9 { RED } else if frac > 0.7 { ORANGE } else { GREEN };
    p.rect_filled(egui::Rect::from_min_size(rect.min, egui::vec2(rect.width() * frac, rect.height())), 3.0, color.gamma_multiply(0.8));
    let ink = ui.visuals().strong_text_color();
    let font = egui::FontId::proportional(12.0);
    p.text(rect.left_center() + egui::vec2(5.0, 0.0), egui::Align2::LEFT_CENTER, label, font.clone(), ink);
    p.text(rect.right_center() - egui::vec2(5.0, 0.0), egui::Align2::RIGHT_CENTER, text, font, ink);
}

/// A recording's name for the narrow list: the date-time names
/// ("rec_20261128_101315.mkv") as "11-28 10:13:15", others without extension.
fn short_name(name: &str) -> String {
    let (stem, _) = name.rsplit_once('.').unwrap_or((name, ""));
    let d: Vec<char> = stem.strip_prefix("rec_").unwrap_or("").chars().collect();
    if d.len() == 15 && d[8] == '_' && d.iter().enumerate().all(|(i, c)| i == 8 || c.is_ascii_digit()) {
        let s = |a: usize, b: usize| d[a..b].iter().collect::<String>();
        return format!("{}-{} {}:{}:{}", s(4, 6), s(6, 8), s(9, 11), s(11, 13), s(13, 15));
    }
    stem.to_string()
}

/// "1:02:03" or "2:03.4".
fn hms(s: f64) -> String {
    let (h, m) = ((s / 3600.0) as u64, (s / 60.0) as u64 % 60);
    if h > 0 { format!("{h}:{m:02}:{:02}", s as u64 % 60) } else { format!("{m}:{:04.1}", s % 60.0) }
}

/// What a recording card asks for.
enum CardAction {
    Open(PathBuf),
    Play(PathBuf),
    Close,
    Export(PathBuf),
    /// Face measures of every frame.
    Face(PathBuf),
    Delete(PathBuf),
}

/// How the crop selection on the preview may be changed.
#[derive(Clone, Copy, PartialEq)]
enum Crop {
    Off,
    /// Moved only (while recording: the size is fixed).
    Move,
    Full,
}

#[derive(Clone, Copy)]
enum Icon {
    Rec,
    Play,
    Pause,
    Stop,
}

/// A tape recorder button: the symbol everyone knows, drawn, not a glyph.
fn transport(ui: &mut egui::Ui, icon: Icon, enabled: bool, active: bool, hint: &str) -> egui::Response {
    let size = egui::vec2(56.0, 26.0);
    let (rect, resp) = ui.allocate_exact_size(size, if enabled { egui::Sense::click() } else { egui::Sense::hover() });
    let v = ui.visuals();
    let fill = if active && matches!(icon, Icon::Rec) {
        egui::Color32::from_rgb(90, 20, 20)
    } else if active {
        v.selection.bg_fill
    } else if enabled && resp.hovered() {
        v.widgets.hovered.bg_fill
    } else {
        v.widgets.inactive.bg_fill
    };
    let p = ui.painter();
    p.rect_filled(rect, 6.0, fill);
    p.rect_stroke(rect, 6.0, v.widgets.inactive.bg_stroke, egui::StrokeKind::Inside);
    let ink = if matches!(icon, Icon::Rec) && active {
        egui::Color32::from_rgb(255, 40, 40)
    } else if !enabled {
        v.weak_text_color().gamma_multiply(0.5)
    } else if matches!(icon, Icon::Rec) {
        RED
    } else {
        v.strong_text_color()
    };
    let c = rect.center();
    let r = 7.0;
    match icon {
        Icon::Rec => {
            p.circle_filled(c, r, ink);
        }
        Icon::Play => {
            let pts = vec![c + egui::vec2(-r * 0.7, -r), c + egui::vec2(-r * 0.7, r), c + egui::vec2(r, 0.0)];
            p.add(egui::Shape::convex_polygon(pts, ink, egui::Stroke::NONE));
        }
        Icon::Pause => {
            for dx in [-r * 0.55, r * 0.55] {
                p.rect_filled(egui::Rect::from_center_size(c + egui::vec2(dx, 0.0), egui::vec2(r * 0.55, r * 2.0)), 1.0, ink);
            }
        }
        Icon::Stop => {
            p.rect_filled(egui::Rect::from_center_size(c, egui::vec2(r * 1.8, r * 1.8)), 2.0, ink);
        }
    }
    let resp = resp.on_hover_text(hint);
    if enabled { resp.on_hover_cursor(egui::CursorIcon::PointingHand) } else { resp }
}

fn section(ui: &mut egui::Ui, title: &str, open: bool, add: impl FnOnce(&mut egui::Ui)) {
    egui::CollapsingHeader::new(egui::RichText::new(title).strong().size(15.0)).default_open(open).show(ui, |ui| {
        add(ui);
        ui.add_space(4.0);
    });
}

/// Label | control rows with the same label width everywhere.
fn grid(ui: &mut egui::Ui, id: &str, add: impl FnOnce(&mut egui::Ui)) {
    egui::Grid::new(id).num_columns(2).min_col_width(LABEL_W).spacing([12.0, 8.0]).show(ui, add);
}

fn file_name(path: &str) -> String {
    std::path::Path::new(path).file_name().map_or(path.to_string(), |n| n.to_string_lossy().into_owned())
}

/// One line saying what an export makes.
fn export_label(x: &ExportSettings) -> String {
    let codec = |c: &str| CODECS.iter().find(|(id, _)| *id == c).map_or(c.to_string(), |(_, l)| l.to_string());
    let what = match x.method.as_str() {
        "archive" => "Archív: veszteségmentes FFV1, bitre pontos".to_string(),
        "native" => format!("Natív videó, {}", codec(&x.codec)),
        m => {
            let names: Vec<&str> = MAGNIFY.iter().filter(|(id, _)| m.split(',').any(|p| p == *id)).map(|(_, l)| *l).collect();
            format!("Nagyítás: {}, {}", names.join(", "), codec(&x.codec))
        }
    };
    if x.delete_after { format!("{what}; utána a nyers felvétel törlődik") } else { what }
}

const CODECS: [(&str, &str); 4] = [
    ("h264", "H.264 (kicsi, veszteséges)"),
    ("hevc", "HEVC 10 bit (kisebb, veszteséges)"),
    ("prores", "ProRes 422 HQ (vágáshoz)"),
    ("ffv1", "FFV1 (veszteségmentes, nagy)"),
];

/// Edit an export setting: kind, magnification methods, codec and options.
fn export_editor(ui: &mut egui::Ui, x: &mut ExportSettings, id: &str) {
    let magnify = x.method != "archive" && x.method != "native";
    ui.horizontal_wrapped(|ui| {
        ui.radio_value(&mut x.method, "archive".into(), "Archív")
            .on_hover_text("A nyers felvétel veszteségmentesen, FFV1-gyel (bitre pontos, kb. 20%-kal kisebb). Az időbélyeg-CSV is mellé kerül.");
        ui.radio_value(&mut x.method, "native".into(), "Natív videó")
            .on_hover_text("Demozaikolt (színes) videó, feldolgozás nélkül, a választott tömörítéssel.");
        if ui.radio(magnify, "Mozgás- és színnagyítás").clicked() && !magnify {
            x.method = "magnify".into();
        }
    });
    if x.method != "archive" && x.method != "native" {
        ui.indent((id, "magnify"), |ui| {
            let mut on: Vec<&str> = MAGNIFY.iter().map(|(m, _)| *m).filter(|m| x.method.split(',').any(|p| p == *m)).collect();
            for (m, label) in MAGNIFY {
                let mut c = on.contains(&m);
                if ui.checkbox(&mut c, label).changed() {
                    if c {
                        on.push(m);
                    } else {
                        on.retain(|o| *o != m);
                    }
                }
            }
            let joined: Vec<&str> = MAGNIFY.iter().map(|(m, _)| *m).filter(|m| on.contains(m)).collect();
            x.method = if joined.is_empty() { "magnify".into() } else { joined.join(",") };
            if joined.is_empty() {
                ui.colored_label(ORANGE, "Válassz legalább egy nagyítást.");
            }
            ui.small("A kimenet rács: az eredeti, majd sávonként egy panel. Lassú; kisebb feldolgozási szélességgel gyorsabb.");
        });
    }
    if x.method != "archive" {
        egui::Grid::new((id, "opts")).num_columns(2).min_col_width(LABEL_W).spacing([12.0, 8.0]).show(ui, |ui| {
            ui.label("Tömörítés");
            let current = CODECS.iter().find(|(c, _)| *c == x.codec).map_or(x.codec.as_str(), |(_, l)| *l);
            egui::ComboBox::from_id_salt((id, "codec")).width(260.0).selected_text(current).show_ui(ui, |ui| {
                for (c, l) in CODECS {
                    ui.selectable_value(&mut x.codec, c.to_string(), l);
                }
            });
            ui.end_row();
            ui.label("Lassítás");
            ui.checkbox(&mut x.slow, "minden képkocka, 25 fps-sel lejátszva");
            ui.end_row();
            ui.label("Feldolgozási szélesség");
            ui.add(egui::DragValue::new(&mut x.width).range(0..=8192).speed(16).custom_formatter(|v, _| {
                if v == 0.0 { "teljes".into() } else { format!("{v} px") }
            }));
            ui.end_row();
            ui.label("Kezdet, hossz");
            ui.horizontal(|ui| {
                ui.add(egui::DragValue::new(&mut x.start).range(0.0..=1e6).speed(0.5).suffix(" s"));
                ui.add(egui::DragValue::new(&mut x.dur).range(0.0..=1e6).speed(0.5).custom_formatter(|v, _| {
                    if v == 0.0 { "végig".into() } else { format!("{v} s") }
                }));
            });
            ui.end_row();
        });
    }
    ui.checkbox(&mut x.delete_after, "Sikeres export után a nyers felvétel törlése")
        .on_hover_text("Csak akkor töröl, ha az export hibátlanul elkészült. A nyers felvétel nem állítható vissza.");
    ui.small(format!("A kimenet a felvétel mappájának {}/ almappájába kerül.", recordings::EXPORT_DIR));
}

/// A screenshot step: file name and what to do before the picture.
type Shot = (&'static str, fn(&mut App));

/// Screenshot steps on the simulated camera.
const SHOTS: [Shot; 14] = [
    ("1_fooldal", |a| a.page = Page::Main),
    ("2_fooldal_felvetel", |a| {
        a.rec_name = "_kepernyokep".into();
        a.start_recording();
    }),
    // A tag on the recording (not into the known tags' file).
    ("3_fooldal_leallitva", |a| {
        if let Some(r) = &a.recording {
            r.info.stats.tag("_teszt");
        }
        a.tag_note = "„_teszt” → felvétel".into();
        a.stop_recording();
    }),
    ("4_fooldal_export", |a| {
        if let (Some((v, _)), Some(s)) = (a.last_rec.clone(), &a.engine.scenario) {
            a.rec.queue.push_back((v, s.export.clone()));
        }
    }),
    ("5_beallitasok", |a| a.page = Page::Settings),
    // More than the camera can: the window fits it and says so.
    ("5b_tul_nagy_fps", |a| a.edit.camera.frame_rate = 1000.0),
    // The program's control loop drives the (simulated) sensor.
    ("5c_szenzor_program", |a| {
        a.edit.camera.auto_exposure = false;
        a.edit.camera.program = true;
    }),
    ("5d_fooldal_program", |a| a.page = Page::Main),
    ("5e_utofeldolgozas", |a| {
        if let Some(s) = a.engine.scenario.as_mut() {
            (s.view.gamma, s.view.saturation, s.view.shadows) = (2.2, 1.6, 0.4);
        }
    }),
    // Live motion magnification of the (moving) test pattern.
    ("5f_elo_nagyitas", |a| {
        if let Some(s) = a.engine.scenario.as_mut() {
            s.view.live_magnify = vec!["linear-pulse".into(), "phase-pulse".into(), "colour-pulse".into()];
        }
    }),
    // Focus aid: peaking, magnifier, sharpness meter.
    ("5g_fokuszseged", |a| {
        if let Some(s) = a.engine.scenario.as_mut() {
            s.view.live_magnify.clear();
            (s.view.focus_assist, s.view.magnifier_zoom) = (true, 4);
        }
        a.focus_at = (0.3, 0.4);
    }),
    // Scopes under the live view (the focus aid off).
    ("5h_gorbek", |a| {
        if let Some(s) = a.engine.scenario.as_mut() {
            s.view.focus_assist = false;
        }
        a.scopes_on = true;
    }),
    // The same with the sensor's signal.
    ("5i_gorbek_szenzor", |a| a.scope_sensor = true),
    ("6_felvetel_lejatszasa", |a| {
        a.page = Page::Main;
        a.refresh_recordings();
        if let Some(r) = a.rec.list.iter().find(|r| !r.export) {
            let v = r.video.clone();
            a.rec.expanded = Some(v.clone());
            a.open_viewer(v);
            a.play(true);
        }
    }),
];

/// Walk on the real camera (`screenshots DIR camera`).
const CAMERA_SHOTS: [Shot; 20] = [
    ("01_fooldal", |a| a.page = Page::Main),
    ("02_fooldal_kivagas", |a| a.crop_centre(960.0, 540.0)),
    ("03_felvetel", |a| {
        a.rec_name = "_kamerateszt".into();
        a.start_recording();
    }),
    ("03b_felvetel_kozben_fenyero", |a| a.set_camera_light(true, 10.0)),
    ("03c_felvetel_kozben_kivagas_mozgatasa", |a| {
        // Move the crop by (64, 32) on the sensor, size unchanged.
        let (Some(g), Some(c)) = (a.geometry(), a.engine.scenario.as_ref().map(|s| s.camera.clone())) else { return };
        let sel = egui::Rect::from_min_size(egui::pos2((c.offset_x + 64) as f32, (c.offset_y + 32) as f32), egui::vec2(c.width as f32, c.height as f32));
        let (sensor, min) = (egui::vec2(g.sensor.0 as f32, g.sensor.1 as f32), egui::vec2(g.min_size.0 as f32, g.min_size.1 as f32));
        a.crop_to(sel, g.step, min, sensor);
    }),
    ("04_szunet", |a| {
        if let Some(r) = &mut a.recording {
            r.set_paused(true);
        }
    }),
    ("05_folytatas", |a| {
        if let Some(r) = &mut a.recording {
            r.set_paused(false);
        }
    }),
    ("06_leallitva", |a| a.stop_recording()),
    ("07_export", |a| {
        if let (Some((v, _)), Some(s)) = (a.last_rec.clone(), &a.engine.scenario) {
            a.rec.queue.push_back((v, s.export.clone()));
        }
    }),
    ("08_szcenario_kivagasa", |a| {
        if let Some(s) = a.scenarios.iter().find(|s| Some(&s.name) == a.engine.scenario.as_ref().map(|x| &x.name)).cloned() {
            a.apply(&s);
        }
    }),
    ("09_beallitasok_hatarok", |a| a.page = Page::Settings),
    // More than the camera can: fitted at once, with a note.
    ("09b_formatumvaltas_1000_fps", |a| {
        a.edit.camera.pixel_format = PixelFormat::BayerRG8;
        a.edit.camera.frame_rate = 1000.0;
    }),
    ("09c_kezi_expozicio_1_s", |a| {
        a.edit.camera.auto_exposure = false;
        a.edit.camera.exposure_us = 1_000_000.0;
    }),
    ("10_beallitasok_kivagas", |a| a.crop_centre(1920.0, 480.0)),
    ("11_atlagolas", |a| {
        if let Some(s) = a.engine.scenario.as_mut() {
            s.view.average = true;
            s.view.align = true;
        }
    }),
    ("12_sotetkep_felvetel", |a| a.dark_capture = Some(dark::Capture::new(32))),
    ("13_sotetkep_levonas", |a| {
        if let Some(s) = a.engine.scenario.as_mut() {
            s.view.dark = true;
            s.view.average = false;
        }
        a.edit.view.dark = true;
    }),
    ("14_teljes_kep", |a| a.crop_centre(1944.0, 1470.0)),
    ("15_felvetel_lejatszasa", |a| {
        a.page = Page::Main;
        a.refresh_recordings();
        if let Some(r) = a.rec.list.iter().find(|r| r.video.to_string_lossy().contains("_kamerateszt") && !r.export) {
            let v = r.video.clone();
            a.rec.expanded = Some(v.clone());
            a.open_viewer(v);
            a.play(true);
        }
    }),
    ("16_vege", |a| a.page = Page::Main),
];

/// Walk on the first UVC camera (`screenshots DIR uvc`): from the
/// simulated camera to the webcam in the settings window, its modes, a
/// recording and its playback. The recording (`_uvcteszt`) is kept.
const UVC_SHOTS: [Shot; 10] = [
    ("u01_beallitasok_sim", |a| a.page = Page::Settings),
    ("u02_eszkoz_uvc", |a| {
        if let Some(d) = a.devices.iter().find(|d| matches!(d, Device::Uvc { .. })).cloned() {
            a.edit.device = d;
        }
    }),
    ("u03_modok", |_| {}),
    ("u04_masik_mod", |a| {
        let modes = a.known_modes().to_vec();
        if let Some(m) = modes.iter().rev().find(|m| m.format != a.edit.camera.pixel_format || m.width != a.edit.camera.width) {
            set_mode(&mut a.edit, m);
        }
    }),
    ("u05_kisebb_fps", |a| {
        let cap = a.edit.camera.capture_size.unwrap_or((a.edit.camera.width, a.edit.camera.height));
        let fmt = a.edit.camera.pixel_format;
        if let Some(r) = a.known_modes().iter().find(|m| m.format == fmt && (m.width, m.height) == cap).and_then(|m| m.rates.iter().copied().reduce(f64::min)) {
            a.edit.camera.frame_rate = r;
        }
    }),
    ("u06_kivagas", |a| a.crop_centre(320.0, 240.0)),
    ("u07_felvetel", |a| {
        a.rec_name = "_uvcteszt".into();
        a.start_recording();
    }),
    ("u08_leallitva", |a| a.stop_recording()),
    ("u09_lejatszas", |a| {
        a.page = Page::Main;
        a.refresh_recordings();
        if let Some(r) = a.rec.list.iter().find(|r| r.video.to_string_lossy().contains("_uvcteszt") && !r.export) {
            let v = r.video.clone();
            a.rec.expanded = Some(v.clone());
            a.open_viewer(v);
            a.play(true);
        }
    }),
    ("u10_vege", |a| a.page = Page::Settings),
];

/// How long each screenshot step runs before the picture (preview, decode).
const SHOT_WAIT: Duration = Duration::from_millis(3000);

struct Shots {
    dir: PathBuf,
    steps: &'static [Shot],
    /// Delete the recording made for the pictures.
    cleanup: bool,
    step: usize,
    started: Option<Instant>,
    pending: Option<std::sync::mpsc::Receiver<std::sync::Arc<egui::ColorImage>>>,
}

impl Shots {
    /// Run the current step; returns true when all pictures are saved.
    fn tick(&mut self, app: &mut App, ctx: &egui::Context) -> bool {
        ctx.request_repaint();
        if let Some(rx) = &self.pending {
            let Ok(img) = rx.try_recv() else { return false };
            let path = self.dir.join(format!("{}.png", self.steps[self.step].0));
            if let Err(e) = save_png(&path, &img) {
                eprintln!("{}: {e}", path.display());
            } else {
                println!("{}", path.display());
            }
            self.pending = None;
            self.started = None;
            self.step += 1;
        }
        if self.step >= self.steps.len() {
            // The recording made for the pictures.
            if let Some(sc) = app.engine.scenario.as_ref().filter(|_| self.cleanup) {
                let dir = &sc.recording.output_dir;
                for d in [dir.clone(), dir.join(recordings::EXPORT_DIR)] {
                    for f in std::fs::read_dir(&d).into_iter().flatten().flatten() {
                        if f.file_name().to_string_lossy().starts_with("_kepernyokep") {
                            let _ = std::fs::remove_file(f.path());
                        }
                    }
                }
            }
            return true;
        }
        match self.started {
            None => {
                (self.steps[self.step].1)(app);
                self.started = Some(Instant::now());
            }
            Some(t) if t.elapsed() >= SHOT_WAIT => {
                let (tx, rx) = std::sync::mpsc::channel();
                ctx.request_screenshot(move |img| {
                    let _ = tx.send(img);
                });
                self.pending = Some(rx);
            }
            Some(_) => {}
        }
        false
    }
}

fn save_png(path: &std::path::Path, img: &egui::ColorImage) -> Result<(), String> {
    let file = std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| e.to_string())?);
    let mut enc = png::Encoder::new(file, img.size[0] as u32, img.size[1] as u32);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut w = enc.write_header().map_err(|e| e.to_string())?;
    let rgba: Vec<u8> = img.pixels.iter().flat_map(|c| c.to_srgba_unmultiplied()).collect();
    w.write_image_data(&rgba).map_err(|e| e.to_string())
}

fn level_color(l: Level) -> egui::Color32 {
    match l {
        Level::Ok => egui::Color32::from_rgb(40, 160, 70),
        Level::Short => egui::Color32::from_rgb(210, 140, 30),
        Level::Fail => egui::Color32::from_rgb(200, 60, 50),
    }
}

fn extra_to_json(s: &Scenario) -> String {
    if s.camera.extra.is_empty() {
        String::new()
    } else {
        serde_json::to_string_pretty(&s.camera.extra).unwrap_or_default()
    }
}

/// Camera limits; a click on a frame rate returns (format, height, fps) to
/// load into the editor.
fn limits_table(ui: &mut egui::Ui, l: &Limits) -> Option<(PixelFormat, u32, f64)> {
    ui.label(format!(
        "Szenzor {}×{} · lépés: szél. {}, mag. {}, eltolás {}/{} · expozíció {:.0}–{:.0} µs · erősítés {:.0}–{:.0} dB",
        l.sensor.0, l.sensor.1, l.step[0], l.step[1], l.step[2], l.step[3], l.exposure_us.0, l.exposure_us.1, l.gain_db.0, l.gain_db.1
    ));
    if let Some(m) = l.max_fps {
        ui.label(format!("A szerkesztett beállítással legfeljebb {m:.1} fps."));
    }
    ui.label("Legnagyobb fps magasság szerint (kattintás: betöltés, középre vágva):");
    let mut pick = None;
    egui::ScrollArea::horizontal().id_salt("limits").show(ui, |ui| {
        egui::Grid::new("limits_grid").striped(true).show(ui, |ui| {
            ui.label("");
            for h in &l.heights {
                ui.strong(h.to_string());
            }
            ui.end_row();
            for (f, row) in &l.table {
                ui.label(f.name());
                for (h, v) in l.heights.iter().zip(row) {
                    match v {
                        Some(v) if ui.small_button(format!("{v:.1}")).clicked() => pick = Some((*f, *h, *v)),
                        Some(_) => {}
                        None => {
                            ui.label("–");
                        }
                    }
                }
                ui.end_row();
            }
        });
    });
    pick
}

/// A decoded recording frame for the viewer: raw camera data like the live
/// preview, with one-shot grey-world white balance and auto-levels.
fn still_pic(still: Still) -> Result<Pic, String> {
    let f = match still {
        Still::Rgb { width, height, data } => {
            let src = gpu_view::Source::from_rgb8(width, height, &data);
            return Ok(Pic { src, table: std::sync::Arc::new(gpu_view::table(&View::default(), None, None, false)) });
        }
        Still::Raw(f) => f,
    };
    let src = owned(gpu_view::Source::from_frame(&f).ok_or("a képkocka nem dekódolható")?);
    let wb = src.stats(None).0.map(gpu_view::wb_of);
    let levels = gpu_view::levels_of(&src.stats(wb).1);
    Ok(Pic { table: std::sync::Arc::new(gpu_view::table(&View::default(), levels, wb, false)), src })
}

/// A copy of `src` that does not borrow the frame.
fn owned(src: gpu_view::Source) -> gpu_view::Source<'static> {
    gpu_view::Source { data: std::borrow::Cow::Owned(src.data.into_owned()), ..src }
}

/// Put a decoded frame on the viewer's GPU picture.
fn show_pic(picture: &mut Option<gpu_view::Picture>, gpu: Option<&std::sync::Arc<gpu_view::Gpu>>, pic: Pic) {
    let Some(gpu) = gpu else { return };
    let p = picture.get_or_insert_with(|| gpu_view::Picture::new(gpu.clone(), &pic.src));
    p.upload(&pic.src);
    p.set_look(&pic.table, None);
}

/// A colour band among the live magnification's.
fn colour_band(v: &View) -> bool {
    LIVE_MAGNIFY.iter().any(|e| e.2 == 2 && v.live_magnify.iter().any(|id| id == e.0))
}

/// The live colour magnification wants the face tracker's skin.
fn face_mask(v: &View) -> bool {
    v.live_face_mask && colour_band(v)
}

/// The live magnification wants the head held still.
fn stabilise(v: &View) -> bool {
    v.live_stabilise && !v.live_magnify.is_empty()
}

/// The face mesh on the live view: outlines of the face, brows, eyes and
/// lips and the irises, or every point.
/// The pulse on the forehead (point 151), on every panel of a magnified
/// grid (moved like the picture by the head stabilisation).
fn draw_pulse(p: &egui::Painter, pic: egui::Rect, f: &crate::face::Face, pulse: &crate::face::Pulse, grid: Option<(usize, (u32, u32), [f32; 6])>) {
    let text = match pulse.bpm {
        Some(b) if pulse.quality >= crate::face::PULSE_GOOD => format!("♥ {b:.0}"),
        _ if pulse.span < 6.0 => "♥ …".to_string(),
        _ => "♥ ?".to_string(),
    };
    let (w, h) = (f.width as f32, f.height as f32);
    let (fx, fy) = (f.points[151][0], f.points[151][1]);
    let mut at: Vec<(egui::Pos2, f32)> = Vec::new();
    match grid {
        None => at.push((pic.min + egui::vec2(fx / w * pic.width(), fy / h * pic.height()), pic.width() / w)),
        Some((n, (pw, ph), k)) => {
            let cols = gpu_magnify::grid_cols(n);
            let rows = n.div_ceil(cols);
            let cell = egui::vec2(pic.width() / cols as f32, pic.height() / rows as f32);
            // Panel pixels; the output pixel that reads the forehead.
            let (sx, sy) = (fx / w * pw as f32 - k[2], fy / h * ph as f32 - k[5]);
            let det = k[0] * k[4] - k[1] * k[3];
            if det.abs() < 1e-6 {
                return;
            }
            let (ox, oy) = ((k[4] * sx - k[1] * sy) / det, (k[0] * sy - k[3] * sx) / det);
            for i in 0..n {
                let o = pic.min + egui::vec2((i % cols) as f32 * cell.x, (i / cols) as f32 * cell.y);
                at.push((o + egui::vec2(ox / pw as f32 * cell.x, oy / ph as f32 * cell.y), cell.x / w));
            }
        }
    }
    for (pos, scale) in at {
        let size = (f.roi.size / 1.5 * scale * 0.16).clamp(12.0, 48.0);
        let galley = p.layout_no_wrap(text.clone(), egui::FontId::proportional(size), egui::Color32::from_rgb(255, 90, 100));
        let r = egui::Rect::from_center_size(pos, galley.size()).expand(size * 0.2);
        p.rect_filled(r, size * 0.3, egui::Color32::from_black_alpha(150));
        p.galley(r.min + egui::vec2(size * 0.2, size * 0.2), galley, egui::Color32::WHITE);
    }
}

fn draw_face(p: &egui::Painter, pic: egui::Rect, f: &crate::face::Face, all: bool) {
    use crate::face::*;
    let at = |i: usize| pic.min + egui::vec2(f.points[i][0] / f.width as f32 * pic.width(), f.points[i][1] / f.height as f32 * pic.height());
    if all {
        for i in 0..f.points.len() {
            let c = if i >= 468 { egui::Color32::from_rgb(0, 255, 160) } else { egui::Color32::from_rgba_unmultiplied(255, 220, 0, 200) };
            p.circle_filled(at(i), 1.3, c);
        }
        return;
    }
    let line = |idx: &[usize], closed: bool, c: egui::Color32| {
        let mut pts: Vec<egui::Pos2> = idx.iter().map(|&i| at(i)).collect();
        if closed {
            pts.push(pts[0]);
        }
        p.add(egui::Shape::line(pts, egui::Stroke::new(1.5, c)));
    };
    let face = egui::Color32::from_rgba_unmultiplied(255, 255, 255, 120);
    let eye = egui::Color32::from_rgb(60, 220, 255);
    let lips = egui::Color32::from_rgb(255, 90, 140);
    line(&OVAL, true, face);
    line(&RIGHT_BROW[..5], false, face);
    line(&LEFT_BROW[..5], false, face);
    line(&RIGHT_EYE, true, eye);
    line(&LEFT_EYE, true, eye);
    line(&LIPS_OUTER, true, lips);
    line(&LIPS_INNER, true, lips);
    for iris in [RIGHT_IRIS, LEFT_IRIS] {
        let c = at(iris[0]);
        let r = (1..5).map(|k| (at(iris[k]) - c).length()).sum::<f32>() / 4.0;
        p.circle_stroke(c, r, egui::Stroke::new(1.5, egui::Color32::from_rgb(0, 255, 160)));
        p.circle_filled(c, 1.5, egui::Color32::from_rgb(0, 255, 160));
    }
}
