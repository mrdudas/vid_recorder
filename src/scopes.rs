//! Video scopes of the live view, as in a grading program: luma waveform,
//! RGB parade, histogram and vectorscope. They show the picture as it is
//! displayed: the same 1D table and cube as the live view's shader
//! (`gpu_view`, `graded`), computed here on the CPU from about 64k points.

use std::sync::Arc;

use eframe::egui::{Color32, ColorImage};

use crate::gpu_view::{CUBE, N1, Source};

/// Levels of the waveform and the histogram, side of the vectorscope.
pub const LEVELS: usize = 256;
pub const VEC: usize = 256;
/// Columns of the waveform at most (sample columns of the picture).
const COLS: usize = 384;
const ROWS: usize = 192;

/// Rec. 709 luma.
pub fn luma(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// The look on the CPU: the 1D table and the cube (as f32 RGB).
pub struct Grade {
    table: Arc<Vec<f32>>,
    cube: Option<(Arc<Vec<u16>>, Vec<[f32; 3]>)>,
}

impl Grade {
    pub fn new(table: &Arc<Vec<f32>>, cube: Option<&Arc<Vec<u16>>>) -> Grade {
        let cube = cube.map(|c| {
            let rgb = c.chunks_exact(4).map(|p| std::array::from_fn(|i| half::f16::from_bits(p[i]).to_f32())).collect();
            (c.clone(), rgb)
        });
        Grade { table: table.clone(), cube }
    }

    /// Still the same tables (no rebuild needed).
    pub fn same(&self, table: &Arc<Vec<f32>>, cube: Option<&Arc<Vec<u16>>>) -> bool {
        Arc::ptr_eq(&self.table, table) && match (&self.cube, cube) {
            (None, None) => true,
            (Some((a, _)), Some(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    fn lookup(&self, c: usize, v: f32) -> f32 {
        let f = v.clamp(0.0, 1.0) * (N1 - 1) as f32;
        let i = f as usize;
        let j = (i + 1).min(N1 - 1);
        let t = &self.table[c * N1..];
        t[i] + (t[j] - t[i]) * (f - i as f32)
    }

    /// Display colour (0..1) of a linear camera colour (0..1), as the shader.
    pub fn apply(&self, x: [f32; 3]) -> [f32; 3] {
        let y: [f32; 3] = std::array::from_fn(|c| self.lookup(c, x[c]));
        let Some((_, cube)) = &self.cube else { return y };
        let n = CUBE;
        let f = y.map(|v| v.clamp(0.0, 1.0) * (n - 1) as f32);
        let i = f.map(|v| (v as usize).min(n - 2));
        let t: [f32; 3] = std::array::from_fn(|c| f[c] - i[c] as f32);
        let at = |r: usize, g: usize, b: usize| cube[(b * n + g) * n + r];
        let mut out = [0f32; 3];
        for (db, wb) in [(0, 1.0 - t[2]), (1, t[2])] {
            for (dg, wg) in [(0, 1.0 - t[1]), (1, t[1])] {
                for (dr, wr) in [(0, 1.0 - t[0]), (1, t[0])] {
                    let w = wr * wg * wb;
                    let p = at(i[0] + dr, i[1] + dg, i[2] + db);
                    for c in 0..3 {
                        out[c] += w * p[c];
                    }
                }
            }
        }
        out
    }
}

/// Counts of one picture.
pub struct Data {
    /// Sample columns.
    pub cols: usize,
    /// Rows of samples per column.
    pub rows: usize,
    /// Luma waveform and the R, G, B ones: `cols × LEVELS`, level 0 at the bottom.
    pub wave: [Vec<u32>; 4],
    /// Histograms of R, G, B and luma.
    pub hist: [Vec<u32>; 4],
    /// Vectorscope: Cb to the right, Cr up, `VEC × VEC`.
    pub vector: Vec<u32>,
    /// Waveforms and histograms of the sensor's signal (linear, before
    /// the look), not of the displayed picture.
    pub sensor: bool,
    /// Shares of the samples crushed and burnt out: displayed luma at the
    /// ends, or (sensor) the brightest channel at the control loop's limits.
    pub crushed: f32,
    pub burnt: f32,
}

fn level(v: f32) -> usize {
    ((v.clamp(0.0, 1.0) * (LEVELS - 1) as f32).round() as usize).min(LEVELS - 1)
}

/// The vectorscope position of a display colour (0..1 of the plane).
pub fn chroma(c: [f32; 3]) -> (f32, f32) {
    let y = luma(c);
    let cb = (c[2] - y) / 1.8556;
    let cr = (c[0] - y) / 1.5748;
    (0.5 + cb, 0.5 - cr)
}

/// Counts of the picture. The vectorscope is always of the displayed
/// colours; the waveforms and histograms of the displayed picture, or with
/// `sensor` of the sensor's linear signal (as it comes from the camera).
pub fn measure(src: &Source, grade: &Grade, sensor: bool) -> Option<Data> {
    let (w, h) = (src.width as usize, src.height as usize);
    if w < 4 || h < 4 {
        return None;
    }
    let cols = (w / 2).clamp(1, COLS);
    let rows = (h / 2).clamp(1, ROWS);
    let mut d = Data {
        cols,
        rows,
        wave: std::array::from_fn(|_| vec![0; cols * LEVELS]),
        hist: std::array::from_fn(|_| vec![0; LEVELS]),
        vector: vec![0; VEC * VEC],
        sensor,
        crushed: 0.0,
        burnt: 0.0,
    };
    let (mut crushed, mut burnt) = (0u32, 0u32);
    for r in 0..rows {
        let y = ((r * 2 + 1) * (h - 1) / (rows * 2)).min(h - 2);
        for col in 0..cols {
            let x = ((col * 2 + 1) * (w - 1) / (cols * 2)).min(w - 2);
            let raw = src.rgb(x, y);
            let c = grade.apply(raw);
            let m = if sensor { raw } else { c };
            let l = luma(m);
            if sensor {
                let top = m[0].max(m[1]).max(m[2]);
                crushed += (top <= crate::control::CRUSH) as u32;
                burnt += (top >= crate::control::CLIP) as u32;
            } else {
                crushed += (level(l) == 0) as u32;
                burnt += (level(l) == LEVELS - 1) as u32;
            }
            for (i, v) in [l, m[0], m[1], m[2]].into_iter().enumerate() {
                let lv = level(v);
                d.wave[i][(LEVELS - 1 - lv) * cols + col] += 1;
            }
            for (i, v) in [m[0], m[1], m[2], l].into_iter().enumerate() {
                d.hist[i][level(v)] += 1;
            }
            let (u, v) = chroma(c);
            let (px, py) = ((u * VEC as f32) as usize, (v * VEC as f32) as usize);
            if px < VEC && py < VEC {
                d.vector[py * VEC + px] += 1;
            }
        }
    }
    let n = (cols * rows) as f32;
    d.crushed = crushed as f32 / n;
    d.burnt = burnt as f32 / n;
    Some(d)
}

/// Brightness of a count: saturating, so single samples show and dense
/// areas do not burn out.
fn glow(n: u32, k: f32) -> f32 {
    1.0 - (-(n as f32) / k).exp()
}

/// The luma waveform.
pub fn waveform(d: &Data) -> ColorImage {
    let k = (d.rows as f32 / 48.0).max(0.5);
    let px = d.wave[0].iter().map(|&n| {
        let g = (glow(n, k) * 255.0) as u8;
        Color32::from_rgb(g / 3, g, g / 2)
    });
    ColorImage::new([d.cols, LEVELS], px.collect())
}

/// R, G and B waveforms side by side.
pub fn parade(d: &Data) -> ColorImage {
    let k = (d.rows as f32 / 48.0).max(0.5);
    let w = d.cols * 3;
    let mut px = vec![Color32::BLACK; w * LEVELS];
    for c in 0..3 {
        for y in 0..LEVELS {
            for x in 0..d.cols {
                let g = (glow(d.wave[c + 1][y * d.cols + x], k) * 255.0) as u8;
                let mut rgb = [g / 6; 3];
                rgb[c] = g;
                px[y * w + c * d.cols + x] = Color32::from_rgb(rgb[0], rgb[1], rgb[2]);
            }
        }
    }
    ColorImage::new([w, LEVELS], px)
}

/// The vectorscope, each point in its own hue.
pub fn vectorscope(d: &Data) -> ColorImage {
    let total = (d.cols * d.rows) as f32;
    let k = (total / (VEC * VEC) as f32 * 2.0).max(0.5);
    let px = d.vector.iter().enumerate().map(|(i, &n)| {
        if n == 0 {
            return Color32::BLACK;
        }
        let (x, y) = ((i % VEC) as f32 / VEC as f32 - 0.5, 0.5 - (i / VEC) as f32 / VEC as f32);
        // The colour at this chroma, at mid luma, to tint the trace.
        let (cb, cr) = (x * 1.8556, y * 1.5748);
        let yl = 0.5;
        let r = yl + cr;
        let b = yl + cb;
        let g = (yl - 0.2126 * r - 0.0722 * b) / 0.7152;
        let a = glow(n, k);
        let tint = [r, g, b].map(|v| ((0.35 + 0.65 * v.clamp(0.0, 1.0)) * a * 255.0) as u8);
        Color32::from_rgb(tint[0], tint[1], tint[2])
    });
    ColorImage::new([VEC, VEC], px.collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_view::{Kind, table};
    use crate::scenario::View;
    use std::borrow::Cow;

    fn ramp() -> Source<'static> {
        let (w, h) = (512u32, 64u32);
        let data = (0..w * h).map(|i| ((i % w) / 2) as u8).collect::<Vec<u8>>();
        Source { width: w, height: h, kind: Kind::Gray, max: 255.0, wide: false, data: Cow::Owned(data) }
    }

    #[test]
    fn ramp_is_a_rising_line_and_grey_is_the_centre() {
        let v = View::default();
        let t = Arc::new(table(&v, None, None, false));
        let g = Grade::new(&t, None);
        let d = measure(&ramp(), &g, false).unwrap();
        // Each column's samples all on one level, rising left to right.
        let top = |col: usize| (0..LEVELS).find(|&y| d.wave[0][y * d.cols + col] > 0).unwrap();
        assert!(top(d.cols - 1) < top(d.cols / 2) && top(d.cols / 2) < top(0));
        for col in [0, d.cols / 2, d.cols - 1] {
            assert_eq!((0..LEVELS).filter(|&y| d.wave[0][y * d.cols + col] > 0).count(), 1);
        }
        // Grey: everything in the vectorscope's centre.
        let c = VEC / 2;
        let near: u32 = (c - 2..c + 2).flat_map(|y| (c - 2..c + 2).map(move |x| (y, x))).map(|(y, x)| d.vector[y * VEC + x]).sum();
        assert_eq!(near as usize, d.cols * d.rows);
        assert_eq!(d.hist[3].iter().sum::<u32>() as usize, d.cols * d.rows);
    }

    #[test]
    fn sensor_histogram_is_the_linear_signal() {
        // A look that brightens a lot: the displayed picture burns out,
        // the sensor's signal (a flat ramp) does not.
        let t = Arc::new((0..3 * N1).map(|i| ((i % N1) as f32 / (N1 - 1) as f32 * 4.0).min(1.0)).collect::<Vec<f32>>());
        let g = Grade::new(&t, None);
        let shown = measure(&ramp(), &g, false).unwrap();
        let raw = measure(&ramp(), &g, true).unwrap();
        assert!(shown.burnt > 0.7, "{}", shown.burnt);
        assert!(raw.burnt < 0.03 && raw.crushed < 0.03, "{} {}", raw.burnt, raw.crushed);
        let h = &raw.hist[3];
        let (lo, hi) = (h[1..LEVELS - 1].iter().min().unwrap(), h[1..LEVELS - 1].iter().max().unwrap());
        assert!(*hi <= *lo * 3, "flat: {lo} {hi}");
    }

    #[test]
    fn primaries_sit_at_their_angles() {
        let (u, v) = chroma([1.0, 0.0, 0.0]);
        // Red: up and a little to the left (Cr high, Cb slightly negative).
        assert!(v < 0.1 && u < 0.5 && u > 0.3, "{u} {v}");
        let (u, v) = chroma([0.0, 0.0, 1.0]);
        assert!(u > 0.95 && v > 0.5, "{u} {v}");
    }
}
