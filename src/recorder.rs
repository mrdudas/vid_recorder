//! Recording: frames go through a queue to a writer thread that feeds ffmpeg
//! (MKV) and writes the timestamp CSV next to it.
//!
//! The acquisition thread never blocks on disk or encoder: it only pushes
//! into the queue. The queue is sized from a memory budget so that encoder or
//! disk stalls are absorbed. If it ever overflows, the encoder cannot keep
//! up: the recording stops with an error (`RecStats::overflow`, the engine
//! stops it) instead of losing frames silently; what was queued is still
//! written and the file is closed normally.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::mpsc::{Receiver, SyncSender, TrySendError, sync_channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use crate::encoder::{self, Profile};
use crate::frame::{BufferPool, Frame, PixelFormat};
use crate::gpu_view::{self, Converter, Gpu, Look};
use std::collections::VecDeque;

/// Memory the recording queue may hold before frames are dropped.
pub const QUEUE_BUDGET_BYTES: usize = 2 << 30;

#[derive(Default)]
pub struct RecStats {
    pub written: AtomicU64,
    pub dropped: AtomicU64,
    pub queued: AtomicU64,
    /// The queue overflowed: the encoder or the disk is too slow. The
    /// engine stops the recording.
    pub overflow: AtomicBool,
    pub finished: AtomicBool,
    /// Paused: frames are not written (the CSV shows the gap in frame IDs
    /// and timestamps).
    pub paused: AtomicBool,
    pub error: Mutex<Option<String>>,
    /// Encoder actually used (chosen from the first frame's format).
    pub encoder: Mutex<Option<&'static str>>,
    /// Set when the camera delivers another format than the scenario asked for.
    pub format_note: Mutex<Option<String>>,
    /// The newest frame handed to the writer, and tags waiting for their
    /// frame: (frame id at the press, tag); written on the first row from it.
    pub last_id: AtomicU64,
    pub tags: Mutex<Vec<(u64, String)>>,
}

impl RecStats {
    /// Tag the moment: the newest frame of the camera.
    pub fn tag(&self, tag: &str) {
        self.tags.lock().unwrap().push((self.last_id.load(Relaxed), tag.to_string()));
    }
}

pub struct Recorder {
    tx: Option<SyncSender<Frame>>,
    pub stats: Arc<RecStats>,
    pub video_path: PathBuf,
    pub csv_path: PathBuf,
    thread: Option<JoinHandle<()>>,
}

impl Recorder {
    /// Create `<dir>/<name>.mkv` (`.nut` for uncompressed) and `<dir>/<name>.csv`. ffmpeg starts with the
    /// first frame, so the stream format always matches the actual frames.
    /// With `look` the corrected picture is recorded (every frame through
    /// the live view's shader on the GPU), else the raw sensor data.
    pub fn start(
        dir: &Path,
        name: &str,
        encoder_id: &str,
        curve8: bool,
        gpu_q: u32,
        format: PixelFormat,
        frame_bytes: usize,
        fps: f64,
        pool: BufferPool,
        look: Option<Arc<Mutex<Look>>>,
    ) -> Result<Recorder, String> {
        // Fail early if nothing can encode the requested format; the encoder
        // is chosen again from the first frame's actual format.
        let gpu = if look.is_some() { Some(Gpu::headless()?) } else { None };
        let profile = if look.is_some() { encoder::resolve_corrected(encoder_id)? } else { encoder::resolve(encoder_id, format)? };
        let container = profile.container;
        // Corrected: NV12 for encoders without 10 bit (they would fall back
        // to 8 bit anyway, slower and with only a warning).
        let bits8 = look.is_some() && !encoder::ten_bit(profile);
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let video_path = dir.join(format!("{name}.{container}"));
        let csv_path = dir.join(format!("{name}.csv"));
        if video_path.exists() || csv_path.exists() {
            return Err(format!("{} already exists", video_path.display()));
        }
        let mut csv = BufWriter::with_capacity(1 << 20, File::create(&csv_path).map_err(|e| e.to_string())?);
        writeln!(csv, "{}", crate::tags::HEADER).map_err(|e| e.to_string())?;

        let capacity = (QUEUE_BUDGET_BYTES / frame_bytes.max(1)).clamp(16, 100_000);
        let (tx, rx) = sync_channel(capacity);
        let stats = Arc::new(RecStats::default());
        let w = Writer {
            rx,
            csv,
            pool,
            stats: stats.clone(),
            video_path: video_path.clone(),
            encoder_id: encoder_id.to_string(),
            requested: format,
            fps,
            ffmpeg: None,
            dead: false,
            gpu_q,
            bits8,
            curve: (look.is_none() && curve8 && format.bits() > 8).then(|| (crate::curve::encode_table(format.bits()), Vec::new())),
            look,
            gpu,
            conv: None,
            meta: VecDeque::new(),
        };
        let thread = std::thread::Builder::new()
            .name("recorder".into())
            .spawn(move || w.run())
            .map_err(|e| e.to_string())?;
        Ok(Recorder { tx: Some(tx), stats, video_path, csv_path, thread: Some(thread) })
    }

    /// Hand a frame to the writer. Never blocks.
    pub fn push(&self, frame: Frame, pool: &BufferPool) {
        let Some(tx) = &self.tx else { return };
        self.stats.last_id.store(frame.id, Relaxed);
        if self.stats.paused.load(Relaxed) {
            pool.put(frame.data);
            return;
        }
        match tx.try_send(frame) {
            Ok(()) => {
                self.stats.queued.fetch_add(1, Relaxed);
            }
            Err(TrySendError::Full(f) | TrySendError::Disconnected(f)) => {
                self.stats.dropped.fetch_add(1, Relaxed);
                if !self.stats.overflow.swap(true, Relaxed) {
                    let msg = format!(
                        "a kódoló nem győzi a tempót (a sor betelt, {} kép várt): a felvétel leállt. Gyorsabb kódoló, kisebb kép vagy fps kell.",
                        self.stats.queued.load(Relaxed) - self.stats.written.load(Relaxed)
                    );
                    eprintln!("recording error: {msg}");
                    self.stats.error.lock().unwrap().get_or_insert(msg);
                }
                pool.put(f.data);
            }
        }
    }

    /// Stop accepting frames. The writer drains the queue and finalizes the
    /// files in the background; `stats.finished` turns true when done.
    pub fn stop(&mut self) {
        self.tx = None;
    }

    /// Stop and wait until the files are complete.
    pub fn finish(mut self) {
        self.stop();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

struct Writer {
    rx: Receiver<Frame>,
    csv: BufWriter<File>,
    pool: BufferPool,
    stats: Arc<RecStats>,
    video_path: PathBuf,
    encoder_id: String,
    gpu_q: u32,
    /// Corrected recording in 8 bit (NV12) instead of P010.
    bits8: bool,
    requested: PixelFormat,
    fps: f64,
    ffmpeg: Option<(Child, ChildStdin)>,
    dead: bool,
    /// 10/12 -> 8 bit curve table and the converted frame.
    curve: Option<(Vec<u8>, Vec<u8>)>,
    /// Corrected recording: the look, the GPU, the frames in flight and
    /// their timestamps and IDs (written to the CSV when they come back).
    look: Option<Arc<Mutex<Look>>>,
    gpu: Option<Arc<Gpu>>,
    conv: Option<Converter>,
    meta: VecDeque<(u64, u64)>,
}

impl Writer {
    fn run(mut self) {
        while let Ok(frame) = self.rx.recv() {
            if let Err(e) = self.write(&frame) {
                self.fail(e);
            }
            self.pool.put(frame.data);
        }
        // Frames still on the GPU.
        if let Some(mut conv) = self.conv.take() {
            while let Some(r) = conv.take() {
                if let Err(e) = r.and_then(|d| self.emit(d)) {
                    self.fail(e);
                    break;
                }
            }
        }
        if let Err(e) = self.csv.flush() {
            self.fail(format!("csv: {e}"));
        }
        if let Some((child, stdin)) = self.ffmpeg.take() {
            drop(stdin);
            match child.wait_with_output() {
                Ok(out) if !out.status.success() => {
                    self.fail(format!("ffmpeg: {}", String::from_utf8_lossy(&out.stderr).trim()))
                }
                Err(e) => self.fail(format!("ffmpeg: {e}")),
                _ => {}
            }
        }
        self.stats.finished.store(true, Relaxed);
    }

    fn fail(&self, msg: String) {
        let mut err = self.stats.error.lock().unwrap();
        if err.is_none() {
            eprintln!("recording error: {msg}");
            *err = Some(msg);
        }
    }

    fn write(&mut self, f: &Frame) -> Result<(), String> {
        if self.dead {
            return Ok(()); // never restart ffmpeg over the same file
        }
        if let Some(gpu) = &self.gpu {
            if self.conv.is_none() {
                self.conv = Some(Converter::new(gpu.clone(), f, self.bits8).ok_or_else(|| format!("{} kép nem alakítható", f.format.name()))?);
            }
            if self.ffmpeg.is_none() {
                self.ffmpeg = Some(self.spawn_ffmpeg(f)?);
            }
            let mut conv = self.conv.take().unwrap();
            let r = self.convert(&mut conv, f);
            self.conv = Some(conv);
            return r;
        }
        if self.ffmpeg.is_none() {
            self.ffmpeg = Some(self.spawn_ffmpeg(f)?);
        }
        let data: &[u8] = match &mut self.curve {
            Some((table, out)) => {
                let mask = table.len() - 1;
                out.clear();
                out.extend(f.data.chunks_exact(2).map(|b| table[u16::from_le_bytes([b[0], b[1]]) as usize & mask]));
                out
            }
            None => &f.data,
        };
        let (_, stdin) = self.ffmpeg.as_mut().unwrap();
        if let Err(e) = stdin.write_all(data) {
            return Err(self.died(e));
        }
        let tags = self.tags_of(f.id);
        writeln!(self.csv, "{},{},{tags}", f.timestamp_ns, f.id).map_err(|e| format!("csv: {e}"))?;
        self.stats.written.fetch_add(1, Relaxed);
        Ok(())
    }

    /// Send `f` to the GPU; write out the oldest corrected frames first if
    /// all slots are busy.
    fn convert(&mut self, conv: &mut Converter, f: &Frame) -> Result<(), String> {
        while conv.full() {
            match conv.take() {
                Some(r) => self.emit(r?)?,
                None => break,
            }
        }
        let (table, cube) = self.look.as_ref().unwrap().lock().unwrap().tables();
        conv.submit(f, &table, cube.as_ref())?;
        self.meta.push_back((f.timestamp_ns, f.id));
        Ok(())
    }

    /// A corrected frame to ffmpeg, its line to the CSV.
    fn emit(&mut self, data: &[u8]) -> Result<(), String> {
        let (ts, id) = self.meta.pop_front().ok_or("GPU: több kép jött vissza, mint amennyi ment")?;
        if self.dead {
            return Ok(());
        }
        let (_, stdin) = self.ffmpeg.as_mut().ok_or("ffmpeg nem fut")?;
        if let Err(e) = stdin.write_all(data) {
            return Err(self.died(e));
        }
        let tags = self.tags_of(id);
        writeln!(self.csv, "{ts},{id},{tags}").map_err(|e| format!("csv: {e}"))?;
        self.stats.written.fetch_add(1, Relaxed);
        Ok(())
    }

    /// The tags due on frame `id` (pressed at or before it).
    fn tags_of(&self, id: u64) -> String {
        let mut pending = self.stats.tags.lock().unwrap();
        if pending.is_empty() {
            return String::new();
        }
        let mut due = Vec::new();
        pending.retain(|(at, t)| {
            let now = *at <= id;
            if now && !due.contains(t) {
                due.push(t.clone());
            }
            !now
        });
        due.join(";")
    }

    /// ffmpeg quit: its own message tells why.
    fn died(&mut self, e: std::io::Error) -> String {
        let (child, stdin) = self.ffmpeg.take().unwrap();
        drop(stdin);
        let why = child.wait_with_output().map(|o| String::from_utf8_lossy(&o.stderr).trim().to_string()).unwrap_or_default();
        self.dead = true;
        format!("ffmpeg input: {e}: {why}")
    }

    fn spawn_ffmpeg(&self, f: &Frame) -> Result<(Child, ChildStdin), String> {
        if f.format != self.requested {
            let note = format!("a kamera {}-t ad (kért: {})", f.format.name(), self.requested.name());
            eprintln!("note: {note}");
            *self.stats.format_note.lock().unwrap() = Some(note);
        }
        if let Some(conv) = &self.conv {
            return self.spawn_corrected(f, conv.size());
        }
        let encoder: &Profile = encoder::resolve(&self.encoder_id, f.format)?;
        *self.stats.encoder.lock().unwrap() = Some(encoder.label);
        let mut cmd = encoder::low_priority(&encoder::ffmpeg_path());
        cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
        if f.format == PixelFormat::Mjpeg {
            // Concatenated JPEG frames, copied into the MKV unchanged.
            cmd.args(["-f", "mjpeg"]);
        } else {
            // FFVHuff keeps >8-bit samples bit-exact only as plain 16-bit
            // words; the PIXEL_FORMAT tag tells the real depth.
            let pix_fmt = if self.curve.is_some() {
                if !f.format.is_single_channel() || f.format.bits() <= 8 {
                    return Err(format!("a 8 bites görbe 10/12 bites Bayer vagy Mono képhez való ({})", f.format.name()));
                }
                "gray"
            } else if encoder.id == "ffvhuff" && f.format.bits() > 8 {
                "gray16le"
            } else {
                f.format.ffmpeg_input()
            };
            cmd.args(["-f", "rawvideo", "-pix_fmt", pix_fmt])
                .args(["-video_size", &format!("{}x{}", f.width, f.height)]);
        }
        cmd.args(["-framerate", &format!("{}", self.fps)]).args(["-i", "pipe:0"]);
        if encoder.hardware && f.format.ffmpeg_input().starts_with("gray") {
            // GPU encoders take YUV only: the samples go into the luma plane
            // unchanged (full range, no 0-255 -> 16-235 scaling), chroma flat.
            let bits = if self.curve.is_some() { 8 } else { f.format.bits() };
            let (pix, profile) = match bits {
                8 => ("nv12", "main"),
                10 => ("p010le", "main10"),
                b => return Err(format!("{}: {b} bites képet nem tud kódolni (legfeljebb 10)", encoder.label)),
            };
            cmd.args(["-vf", &format!("scale=in_range=pc:out_range=pc,format={pix}")])
                .args(["-profile:v", profile, "-color_range", "pc"]);
        }
        let mut child = cmd
            // The scenario sets the GPU quality (`-q`, Intel QSV).
            .args(encoder.args.iter().enumerate().map(|(i, a)| {
                if i > 0 && encoder.args[i - 1] == "-q" { self.gpu_q.to_string() } else { a.to_string() }
            }))
            // Bayer is stored as grey; the tag tells the export what it is.
            .args(["-metadata:s:v:0", &format!("PIXEL_FORMAT={}", f.format.name())])
            .args(if self.curve.is_some() { vec!["-metadata:s:v:0".to_string(), format!("CURVE={}", crate::curve::TAG)] } else { vec![] })
            .arg("-y")
            .arg(&self.video_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("cannot start ffmpeg ({}): {e}", encoder::ffmpeg_path().display()))?;
        let stdin = child.stdin.take().unwrap();
        Ok((child, stdin))
    }

    /// ffmpeg for the corrected picture: P010 in (10-bit 4:2:0, BT.709,
    /// full range, sRGB curve), or NV12 (the same in 8 bit) for encoders
    /// without 10 bit; tagged `LOOK=corrected`.
    fn spawn_corrected(&self, f: &Frame, (w, h): (u32, u32)) -> Result<(Child, ChildStdin), String> {
        let encoder: &Profile = encoder::resolve_corrected(&self.encoder_id)?;
        *self.stats.encoder.lock().unwrap() = Some(encoder.label);
        let mut cmd = encoder::low_priority(&encoder::ffmpeg_path());
        cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin"])
            // The colour tags on the input: as output options ffmpeg would
            // insert a software conversion (~3 cores at 1072×1074, 120 fps).
            .args(["-f", "rawvideo", "-pix_fmt", if self.bits8 { "nv12" } else { "p010le" }, "-color_range", "pc", "-colorspace", "bt709"])
            .args(["-color_primaries", "bt709", "-color_trc", "iec61966-2-1"])
            .args(["-video_size", &format!("{w}x{h}"), "-framerate", &format!("{}", self.fps), "-i", "pipe:0"]);
        if encoder.hardware && !self.bits8 {
            cmd.args(["-profile:v", "main10"]);
        }
        let mut child = cmd
            .args(encoder.args.iter().enumerate().map(|(i, a)| {
                if i > 0 && encoder.args[i - 1] == "-q" { self.gpu_q.to_string() } else { a.to_string() }
            }))
            .args(["-metadata:s:v:0", &format!("LOOK={}", if self.bits8 { gpu_view::LOOK_TAG_8 } else { gpu_view::LOOK_TAG })])
            .args(["-metadata:s:v:0", &format!("SOURCE_FORMAT={}", f.format.name())])
            .arg("-y")
            .arg(&self.video_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("cannot start ffmpeg ({}): {e}", encoder::ffmpeg_path().display()))?;
        let stdin = child.stdin.take().unwrap();
        Ok((child, stdin))
    }
}
