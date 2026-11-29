//! ffmpeg discovery and encoder profiles.
//!
//! Encoding runs in a separate ffmpeg process fed with raw frames on stdin.
//! Which encoders work depends on the machine (GPU, drivers, ffmpeg build),
//! so every profile is probed by encoding a few test frames.

use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::OnceLock;

use crate::frame::PixelFormat;

pub struct Profile {
    pub id: &'static str,
    pub label: &'static str,
    pub hardware: bool,
    /// Highest bit depth verified to round-trip bit-exactly (0 = lossy).
    /// "auto" only picks a profile that is lossless for the frame format.
    pub lossless_bits: u32,
    /// Output codec arguments (everything after the input).
    pub args: &'static [&'static str],
    /// File extension / container: "mkv", or "nut" for uncompressed video
    /// (Matroska cannot hold raw 10-16 bit grey without mislabelling it).
    pub container: &'static str,
}

/// Recordings must be lossless (raw sensor data, no LUT), so "auto" only
/// picks a lossless profile. The lossy hardware profiles stay selectable.
/// MJPEG from UVC cameras is stored as received (no decode, no re-encode).
pub const MJPEG_COPY: Profile = Profile {
    id: "copy",
    label: "MJPEG (eredeti, újrakódolás nélkül)",
    hardware: false,
    lossless_bits: 8,
    args: &["-c:v", "copy"],
    container: "mkv",
};

pub const PROFILES: &[Profile] = &[
    Profile {
        id: "hevc_nvenc",
        // Not verified: NVENC takes no grey input, the YUV conversion may alter
        // values and it is limited to 10 bit.
        label: "NVIDIA NVENC HEVC (lossless tune, nem ellenőrzött)",
        hardware: true,
        lossless_bits: 0,
        args: &["-c:v", "hevc_nvenc", "-preset", "p7", "-tune", "lossless"],
        container: "mkv",
    },
    Profile {
        id: "hevc_qsv",
        // Low-power (VDENC) path: ~270 fps at 1080p on a Raptor Lake iGPU,
        // the normal path only ~80 fps. q14 error ~2 levels RMS (8 bit),
        // well under the sensor noise at high gain (2026-11). Max 10 bit.
        label: "Intel GPU HEVC (low-power, veszteséges, max. 10 bit)",
        hardware: true,
        lossless_bits: 0,
        args: &["-c:v", "hevc_qsv", "-low_power", "1", "-preset", "veryfast", "-q", "14", "-async_depth", "8"],
        container: "mkv",
    },
    Profile {
        id: "hevc_amf",
        label: "AMD AMF HEVC (veszteséges)",
        hardware: true,
        lossless_bits: 0,
        args: &["-c:v", "hevc_amf", "-quality", "quality", "-rc", "cqp", "-qp_i", "10", "-qp_p", "10"],
        container: "mkv",
    },
    // Corrected recording on Intel Macs: the 2016 MacBook Pro (Skylake)
    // encodes 1944×1470 at ~74 fps with it, HEVC only ~20 fps, neither in
    // 10 bit (2026-11-29). 8 bit only.
    Profile {
        id: "h264_videotoolbox",
        label: "VideoToolbox H.264 (macOS) (veszteséges, 8 bit)",
        hardware: true,
        lossless_bits: 0,
        args: &["-c:v", "h264_videotoolbox", "-b:v", "200M", "-allow_sw", "0"],
        container: "mkv",
    },
    Profile {
        id: "hevc_videotoolbox",
        label: "VideoToolbox HEVC (macOS) (veszteséges)",
        hardware: true,
        lossless_bits: 0,
        args: &["-c:v", "hevc_videotoolbox", "-b:v", "200M", "-allow_sw", "0"],
        container: "mkv",
    },
    // Fast and bit-exact at every depth: above 8 bit the samples go in as
    // 16-bit words unchanged (gray16le). 10-bit 1080p Bayer, 2026-11:
    // ~380 fps vs FFV1 ~66 fps, files ~1.5x the FFV1 size.
    Profile {
        id: "ffvhuff",
        label: "FFVHuff (veszteségmentes, szoftveres, gyors)",
        hardware: false,
        lossless_bits: 16,
        args: &["-c:v", "ffvhuff", "-pred", "left"],
        container: "mkv",
    },
    Profile {
        id: "ffv1",
        label: "FFV1 (veszteségmentes, kisebb fájl, lassú)",
        hardware: false,
        lossless_bits: 16,
        args: &["-c:v", "ffv1", "-level", "3", "-g", "1", "-slices", "16", "-slicecrc", "1"],
        container: "mkv",
    },
    // No compression: almost no CPU, but disk speed must keep up
    // (1920x1080 16-bit @ 155 fps ≈ 640 MB/s).
    Profile {
        id: "raw",
        label: "Tömörítetlen (NUT, minimális CPU, sok tárhely)",
        hardware: false,
        lossless_bits: 16,
        args: &["-c:v", "rawvideo"],
        container: "nut",
    },
];

/// Path of the ffmpeg binary: `VID_RECORDER_FFMPEG`, then PATH, then common
/// install locations (apps started from a GUI often have a minimal PATH).
pub fn ffmpeg_path() -> PathBuf {
    static PATH: OnceLock<PathBuf> = OnceLock::new();
    PATH.get_or_init(|| {
        if let Ok(p) = std::env::var("VID_RECORDER_FFMPEG") {
            return p.into();
        }
        let exe = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
        if let Some(paths) = std::env::var_os("PATH") {
            for dir in std::env::split_paths(&paths) {
                let p = dir.join(exe);
                if p.is_file() {
                    return p;
                }
            }
        }
        for p in ["/opt/local/bin/ffmpeg", "/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg"] {
            if std::path::Path::new(p).is_file() {
                return p.into();
            }
        }
        exe.into()
    })
    .clone()
}

/// ffprobe next to the ffmpeg binary.
/// Command for `program` at lower CPU priority, so it never takes time
/// from the camera's USB reading (the camera drops frames it cannot send).
pub fn low_priority(program: &std::path::Path) -> std::process::Command {
    #[cfg(unix)]
    {
        let mut c = std::process::Command::new("nice");
        c.args(["-n", "10"]).arg(program);
        c
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const BELOW_NORMAL_PRIORITY_CLASS: u32 = 0x4000;
        let mut c = std::process::Command::new(program);
        c.creation_flags(BELOW_NORMAL_PRIORITY_CLASS);
        c
    }
}

pub fn ffprobe_path() -> PathBuf {
    ffmpeg_path().with_file_name(if cfg!(windows) { "ffprobe.exe" } else { "ffprobe" })
}

fn probe(p: &Profile) -> bool {
    Command::new(ffmpeg_path())
        .args(["-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=s=640x480:r=25", "-frames:v", "5", "-pix_fmt", "yuv420p"])
        .args(p.args)
        .args(["-f", "null", "-"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

/// Profiles that work on this machine (probed once).
pub fn available() -> &'static [&'static Profile] {
    static AVAIL: OnceLock<Vec<&'static Profile>> = OnceLock::new();
    AVAIL.get_or_init(|| {
        let handles: Vec<_> = PROFILES.iter().map(|p| std::thread::spawn(move || (p, probe(p)))).collect();
        handles.into_iter().filter_map(|h| h.join().ok()).filter(|(_, ok)| *ok).map(|(p, _)| p).collect()
    })
}

/// Whether a hardware encoder really encodes 10 bit (Main10) here; some
/// (VideoToolbox on Intel Macs) fall back to 8 bit with only a warning.
/// Software encoders take 10 bit as it is.
pub fn ten_bit(p: &Profile) -> bool {
    static TEN: OnceLock<Vec<&'static str>> = OnceLock::new();
    if !p.hardware {
        return true;
    }
    TEN.get_or_init(|| {
        let probe = |p: &'static Profile| {
            let out = Command::new(ffmpeg_path())
                .args(["-hide_banner", "-loglevel", "warning", "-f", "lavfi", "-i", "testsrc2=s=640x480:r=25", "-frames:v", "5", "-pix_fmt", "p010le"])
                .args(p.args)
                .args(["-profile:v", "main10", "-f", "null", "-"])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .output();
            out.is_ok_and(|o| o.status.success() && !String::from_utf8_lossy(&o.stderr).to_lowercase().contains("profile"))
        };
        let handles: Vec<_> = available().iter().filter(|p| p.hardware).map(|&p| std::thread::spawn(move || (p.id, probe(p)))).collect();
        handles.into_iter().filter_map(|h| h.join().ok()).filter(|(_, ok)| *ok).map(|(id, _)| id).collect()
    })
    .contains(&p.id)
}

/// Encoder for the corrected picture (YUV 4:2:0, 10 bit where the encoder
/// can, else 8): "auto" takes the first hardware encoder that does 10 bit,
/// else a hardware H.264 (the fastest 8-bit one), else any hardware one,
/// else the first lossless 10-bit one.
pub fn resolve_corrected(id: &str) -> Result<&'static Profile, String> {
    let avail = available();
    if id == "auto" {
        let hw = || avail.iter().filter(|p| p.hardware);
        return hw()
            .find(|p| ten_bit(p))
            .or_else(|| hw().find(|p| p.id.starts_with("h264")))
            .or_else(|| hw().next())
            .or_else(|| avail.iter().find(|p| p.lossless_bits >= 10))
            .copied()
            .ok_or_else(|| format!("no working encoder (ffmpeg: {})", ffmpeg_path().display()));
    }
    avail.iter().find(|p| p.id == id).copied().ok_or_else(|| format!("encoder {id} is not available on this machine"))
}

/// Resolve "auto" or a profile id to a usable profile for `format`.
/// MJPEG is always copied unchanged.
pub fn resolve(id: &str, format: PixelFormat) -> Result<&'static Profile, String> {
    if format == PixelFormat::Mjpeg {
        return Ok(&MJPEG_COPY);
    }
    let bits = format.bits();
    let avail = available();
    if id == "auto" {
        return avail
            .iter()
            .find(|p| p.lossless_bits >= bits)
            .copied()
            .ok_or_else(|| format!("no working lossless {bits}-bit encoder (ffmpeg: {})", ffmpeg_path().display()));
    }
    avail
        .iter()
        .find(|p| p.id == id)
        .copied()
        .ok_or_else(|| format!("encoder {id} is not available on this machine"))
}
