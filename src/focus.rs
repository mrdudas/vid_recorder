//! Focus aid: a sharpness measure around a point of the picture, and its
//! running record (current, trend, best so far) for turning the lens ring.

use crate::gpu_view::{Kind, Source};

/// Sharpness of `src` in a square of about `side` pixels around `centre`
/// (0..1 of the picture): the mean squared brightness gradient (Tenengrad)
/// over the squared mean brightness, so that exposure and gain do not move
/// it. Bayer: on the 2×2 cells. `None`: the picture is too small.
pub fn sharpness(src: &Source, centre: (f32, f32), side: u32) -> Option<f64> {
    let (w, h) = (src.width as i64, src.height as i64);
    let s: i64 = if src.kind == Kind::Bayer { 2 } else { 1 };
    let half = (side as i64 / 2).min(w / 2 - 2 * s).min(h / 2 - 2 * s);
    if half < 4 * s {
        return None;
    }
    let cx = ((centre.0 as f64 * w as f64) as i64).clamp(half + s, w - half - s - 1) & !(s - 1);
    let cy = ((centre.1 as f64 * h as f64) as i64).clamp(half + s, h - half - s - 1) & !(s - 1);
    let lum = |x: i64, y: i64| {
        let c = src.rgb(x as usize, y as usize);
        (0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]) as f64
    };
    // At most about 128 × 128 points.
    let stride = s * ((2 * half / s) / 128).max(1);
    let (mut g2, mut sum, mut n) = (0.0, 0.0, 0.0);
    let mut y = cy - half;
    while y <= cy + half {
        let mut x = cx - half;
        while x <= cx + half {
            let gx = lum(x + s, y) - lum(x - s, y);
            let gy = lum(x, y + s) - lum(x, y - s);
            g2 += gx * gx + gy * gy;
            sum += lum(x, y);
            n += 1.0;
            x += stride;
        }
        y += stride;
    }
    let mean = sum / n;
    Some(g2 / n / (mean * mean).max(1e-9))
}

/// The measure over time: smoothed, its trend and the best value since the
/// last reset.
#[derive(Default)]
pub struct Meter {
    pub fast: f64,
    slow: f64,
    pub best: f64,
}

impl Meter {
    pub fn add(&mut self, v: f64) {
        if self.fast == 0.0 {
            (self.fast, self.slow) = (v, v);
        }
        self.fast = 0.6 * self.fast + 0.4 * v;
        self.slow = 0.92 * self.slow + 0.08 * v;
        self.best = self.best.max(self.fast);
    }

    pub fn reset(&mut self) {
        *self = Meter::default();
    }

    /// +1 sharper, −1 blurrier, 0 steady (the last fraction of a second
    /// against the last seconds).
    pub fn trend(&self) -> i32 {
        if self.fast > self.slow * 1.03 {
            1
        } else if self.fast < self.slow * 0.97 {
            -1
        } else {
            0
        }
    }

    /// The current value as a part of the best.
    pub fn of_best(&self) -> f64 {
        if self.best > 0.0 { self.fast / self.best } else { 0.0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A grey edge pattern, blurred by a box of `r` pixels.
    fn picture(r: usize) -> Source<'static> {
        let (w, h) = (200usize, 160usize);
        let sharp: Vec<f32> = (0..w * h).map(|i| if ((i % w) / 10 + (i / w) / 10) % 2 == 0 { 40.0 } else { 200.0 }).collect();
        let data: Vec<u8> = (0..w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w);
                let mut acc = 0.0;
                let mut n = 0.0;
                for dy in 0..=2 * r {
                    for dx in 0..=2 * r {
                        let (xx, yy) = ((x + dx).saturating_sub(r).min(w - 1), (y + dy).saturating_sub(r).min(h - 1));
                        acc += sharp[yy * w + xx];
                        n += 1.0;
                    }
                }
                (acc / n) as u8
            })
            .collect();
        Source { width: w as u32, height: h as u32, kind: Kind::Gray, max: 255.0, wide: false, data: data.into() }
    }

    #[test]
    fn sharper_scores_higher_and_brightness_does_not_matter() {
        let s: Vec<f64> = [0, 1, 3].iter().map(|&r| sharpness(&picture(r), (0.5, 0.5), 100).unwrap()).collect();
        assert!(s[0] > s[1] && s[1] > s[2], "{s:?}");
        // Half the brightness (exposure): the same.
        let p = picture(1);
        let dim = Source { data: p.data.iter().map(|v| v / 2).collect::<Vec<u8>>().into(), ..picture(1) };
        let (a, b) = (sharpness(&p, (0.5, 0.5), 100).unwrap(), sharpness(&dim, (0.5, 0.5), 100).unwrap());
        assert!((a / b - 1.0).abs() < 0.05, "{a} vs {b}");
    }

    #[test]
    fn meter_trend_and_best() {
        let mut m = Meter::default();
        for v in [1.0, 1.0, 1.0, 2.0, 3.0] {
            m.add(v);
        }
        assert_eq!(m.trend(), 1);
        for _ in 0..3 {
            m.add(0.5);
        }
        assert_eq!(m.trend(), -1);
        assert!(m.best > 2.0 && m.of_best() < 0.5);
    }
}
