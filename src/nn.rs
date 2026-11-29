//! A small neural network runner for the face models (`models/`): reads a
//! TFLite file (float16 weights) and runs it on the GPU with WGSL compute
//! shaders, or on the CPU (the reference for the tests).
//!
//! Only what the MediaPipe face detector and face mesh use: 2D and
//! depthwise convolution, addition, ReLU, PReLU, padding, max pooling,
//! reshape, concatenation and the logistic function. Tensors are NHWC with
//! a batch of one, all as f32.

use crate::gpu_view::Gpu;
use eframe::egui_wgpu::wgpu;
use std::sync::Arc;

// ---------------------------------------------------------------- TFLite

/// A FlatBuffers table.
#[derive(Clone, Copy)]
struct Table<'a> {
    b: &'a [u8],
    pos: usize,
    vt: usize,
    vlen: usize,
}

fn rd_u32(b: &[u8], p: usize) -> Result<u32, String> {
    b.get(p..p + 4).map(|s| u32::from_le_bytes(s.try_into().unwrap())).ok_or_else(|| "TFLite: rövid fájl".to_string())
}

impl<'a> Table<'a> {
    fn at(b: &'a [u8], pos: usize) -> Result<Table<'a>, String> {
        let soff = rd_u32(b, pos)? as i32;
        let vt = (pos as i64 - soff as i64) as usize;
        let vlen = b.get(vt..vt + 2).map(|s| u16::from_le_bytes([s[0], s[1]]) as usize).ok_or("TFLite: hibás tábla")?;
        Ok(Table { b, pos, vt, vlen })
    }

    fn field(&self, i: usize) -> Option<usize> {
        let o = 4 + 2 * i;
        if o + 2 > self.vlen {
            return None;
        }
        let off = u16::from_le_bytes([self.b[self.vt + o], self.b[self.vt + o + 1]]) as usize;
        (off != 0).then_some(self.pos + off)
    }

    fn int(&self, i: usize, size: usize, default: i64) -> i64 {
        match self.field(i) {
            None => default,
            Some(p) => match size {
                1 => self.b[p] as i8 as i64,
                4 => rd_u32(self.b, p).unwrap_or(0) as i32 as i64,
                _ => unreachable!(),
            },
        }
    }

    fn reference(&self, i: usize) -> Result<Option<usize>, String> {
        match self.field(i) {
            None => Ok(None),
            Some(p) => Ok(Some(p + rd_u32(self.b, p)? as usize)),
        }
    }

    fn table(&self, i: usize) -> Result<Option<Table<'a>>, String> {
        self.reference(i)?.map(|p| Table::at(self.b, p)).transpose()
    }

    /// A vector: (start of the elements, length).
    fn vector(&self, i: usize) -> Result<(usize, usize), String> {
        match self.reference(i)? {
            None => Ok((0, 0)),
            Some(p) => Ok((p + 4, rd_u32(self.b, p)? as usize)),
        }
    }

    fn tables(&self, i: usize) -> Result<Vec<Table<'a>>, String> {
        let (p, n) = self.vector(i)?;
        (0..n).map(|k| Table::at(self.b, p + 4 * k + rd_u32(self.b, p + 4 * k)? as usize)).collect()
    }

    fn ints(&self, i: usize) -> Result<Vec<i32>, String> {
        let (p, n) = self.vector(i)?;
        (0..n).map(|k| rd_u32(self.b, p + 4 * k).map(|v| v as i32)).collect()
    }

    fn bytes(&self, i: usize) -> Result<&'a [u8], String> {
        let (p, n) = self.vector(i)?;
        self.b.get(p..p + n).ok_or_else(|| "TFLite: rövid fájl".into())
    }
}

/// Activation after an operation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Act {
    None,
    Relu,
    /// PReLU with the slopes (one per channel) at this weight offset.
    Prelu(usize),
}

/// One operation, on tensor indices.
#[derive(Clone, Debug)]
pub enum Op {
    /// `w` is [O, KH, KW, I]; `wt` (weights) the same transposed to [KH, KW, I, O].
    /// `res`: a tensor added before the activation (a residual ADD folded in).
    Conv { x: usize, y: usize, w: usize, b: usize, stride: usize, same: bool, act: Act, res: Option<usize> },
    /// `w` is [1, KH, KW, C].
    Depthwise { x: usize, y: usize, w: usize, b: usize, stride: usize, same: bool, act: Act },
    Add { a: usize, b: usize, y: usize, act: Act },
    Act { x: usize, y: usize, act: Act },
    Logistic { x: usize, y: usize },
    /// Zero padding before/after of H, W, C.
    Pad { x: usize, y: usize, before: [usize; 3] },
    MaxPool { x: usize, y: usize, k: usize, stride: usize, same: bool },
    Concat { xs: Vec<usize>, y: usize, axis: usize },
}

pub struct Tensor {
    pub shape: Vec<usize>,
    /// Constant data (weights), as f32.
    pub data: Option<Vec<f32>>,
    /// Same storage as this other tensor (a reshape).
    pub alias: Option<usize>,
}

impl Tensor {
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    /// Height, width, channels (NHWC; fewer dimensions count as 1).
    fn hwc(&self) -> [usize; 3] {
        let s = &self.shape;
        match s.len() {
            4 => [s[1], s[2], s[3]],
            3 => [1, s[1], s[2]],
            2 => [1, 1, s[1]],
            1 => [1, 1, s[0]],
            _ => [1, 1, 1],
        }
    }
}

pub struct Model {
    pub tensors: Vec<Tensor>,
    pub ops: Vec<Op>,
    pub input: usize,
    pub outputs: Vec<usize>,
}

fn f16s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2).map(|c| half::f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32()).collect()
}

/// Output size and padding before (TFLite SAME / VALID).
fn out_dim(input: usize, k: usize, stride: usize, same: bool) -> (usize, usize) {
    if same {
        let out = input.div_ceil(stride);
        let total = ((out - 1) * stride + k).saturating_sub(input);
        (out, total / 2)
    } else {
        ((input - k) / stride + 1, 0)
    }
}

impl Model {
    pub fn load(bytes: &[u8]) -> Result<Model, String> {
        let m = Table::at(bytes, rd_u32(bytes, 0)? as usize)?;
        let mut codes = Vec::new();
        for c in m.tables(1)? {
            codes.push(c.int(3, 4, 0).max(c.int(0, 1, 0)));
        }
        let buffers = m.tables(4)?;
        let sg = m.tables(2)?.into_iter().next().ok_or("TFLite: nincs részgráf")?;
        let mut tensors = Vec::new();
        for t in sg.tables(0)? {
            let shape: Vec<usize> = t.ints(0)?.iter().map(|&d| d.max(1) as usize).collect();
            let kind = t.int(1, 1, 0);
            let buf = t.int(2, 4, 0) as usize;
            let raw = match buffers.get(buf) {
                Some(b) => b.bytes(0)?,
                None => &[],
            };
            let data = if raw.is_empty() {
                None
            } else {
                Some(match kind {
                    0 => raw.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
                    1 => f16s(raw),
                    2 => raw.chunks_exact(4).map(|c| i32::from_le_bytes(c.try_into().unwrap()) as f32).collect(),
                    k => return Err(format!("TFLite: nem kezelt típus ({k})")),
                })
            };
            tensors.push(Tensor { shape, data, alias: None });
        }
        let input = *sg.ints(1)?.first().ok_or("TFLite: nincs bemenet")? as usize;
        let outputs: Vec<usize> = sg.ints(2)?.iter().map(|&i| i as usize).collect();
        let mut ops = Vec::new();
        for o in sg.tables(3)? {
            let code = *codes.get(o.int(0, 4, 0) as usize).ok_or("TFLite: hibás művelet")?;
            let ins: Vec<usize> = o.ints(1)?.iter().filter(|&&i| i >= 0).map(|&i| i as usize).collect();
            let y = *o.ints(2)?.first().ok_or("TFLite: kimenet nélküli művelet")? as usize;
            let opt = o.table(4)?;
            let oi = |i: usize, size: usize, d: i64| opt.map_or(d, |t| t.int(i, size, d));
            let fused = |i: usize| -> Result<Act, String> {
                match oi(i, 1, 0) {
                    0 => Ok(Act::None),
                    1 => Ok(Act::Relu),
                    a => Err(format!("TFLite: nem kezelt aktiváció ({a})")),
                }
            };
            let op = match code {
                // DEQUANTIZE: a constant, converted now.
                6 => {
                    let d = tensors[ins[0]].data.clone().ok_or("TFLite: nem konstans DEQUANTIZE")?;
                    tensors[y].data = Some(d);
                    continue;
                }
                3 => {
                    if oi(4, 4, 1) != 1 || oi(5, 4, 1) != 1 || oi(1, 4, 1) != oi(2, 4, 1) {
                        return Err("TFLite: nem kezelt konvolúció".into());
                    }
                    Op::Conv { x: ins[0], y, w: ins[1], b: ins[2], stride: oi(1, 4, 1) as usize, same: oi(0, 1, 0) == 0, act: fused(3)?, res: None }
                }
                4 => {
                    if oi(5, 4, 1) != 1 || oi(6, 4, 1) != 1 || oi(1, 4, 1) != oi(2, 4, 1) || oi(3, 4, 1) != 1 {
                        return Err("TFLite: nem kezelt mélységi konvolúció".into());
                    }
                    Op::Depthwise { x: ins[0], y, w: ins[1], b: ins[2], stride: oi(1, 4, 1) as usize, same: oi(0, 1, 0) == 0, act: fused(4)? }
                }
                0 => {
                    if tensors[ins[0]].len() != tensors[ins[1]].len() {
                        return Err("TFLite: szórásos összeadás nem kezelt".into());
                    }
                    Op::Add { a: ins[0], b: ins[1], y, act: fused(0)? }
                }
                19 => Op::Act { x: ins[0], y, act: Act::Relu },
                54 => Op::Act { x: ins[0], y, act: Act::Prelu(ins[1]) },
                14 => Op::Logistic { x: ins[0], y },
                34 => {
                    let p = tensors[ins[1]].data.clone().ok_or("TFLite: nem konstans PAD")?;
                    if p[0] != 0.0 || p[1] != 0.0 {
                        return Err("TFLite: kötegpadding nem kezelt".into());
                    }
                    Op::Pad { x: ins[0], y, before: [p[2] as usize, p[4] as usize, p[6] as usize] }
                }
                17 => {
                    let (s, fw, fh) = (oi(1, 4, 1), oi(3, 4, 1), oi(4, 4, 1));
                    if fw != fh || oi(1, 4, 1) != oi(2, 4, 1) || fused(5)? != Act::None {
                        return Err("TFLite: nem kezelt max-pooling".into());
                    }
                    Op::MaxPool { x: ins[0], y, k: fw as usize, stride: s as usize, same: oi(0, 1, 0) == 0 }
                }
                22 => {
                    tensors[y].alias = Some(ins[0]);
                    continue;
                }
                2 => {
                    let rank = tensors[y].shape.len() as i64;
                    let axis = oi(0, 4, 0);
                    let axis = if axis < 0 { axis + rank } else { axis } as usize;
                    if fused(1)? != Act::None {
                        return Err("TFLite: nem kezelt összefűzés".into());
                    }
                    Op::Concat { xs: ins, y, axis }
                }
                c => return Err(format!("TFLite: nem kezelt művelet ({c})")),
            };
            ops.push(op);
        }
        // Aliases point at real storage.
        for i in 0..tensors.len() {
            let mut a = tensors[i].alias;
            while let Some(j) = a {
                tensors[i].alias = Some(j);
                a = tensors[j].alias;
            }
        }
        let mut model = Model { tensors, ops, input, outputs };
        model.fuse();
        Ok(model)
    }

    fn root(&self, t: usize) -> usize {
        self.tensors[t].alias.unwrap_or(t)
    }

    /// Fold an activation into the convolution or addition before it, when
    /// nothing else reads the intermediate result.
    fn fuse(&mut self) {
        let mut i = 0;
        while i + 1 < self.ops.len() {
            if let Op::Act { x, y, act } = self.ops[i + 1].clone() {
                let readers = self.ops.iter().filter(|o| self.inputs(o).contains(&x)).count();
                let free = readers == 1 && !self.outputs.contains(&x) && self.tensors[x].alias.is_none();
                let fused = match &mut self.ops[i] {
                    Op::Conv { y: oy, act: a, .. } | Op::Depthwise { y: oy, act: a, .. } | Op::Add { y: oy, act: a, .. } if *oy == x && *a == Act::None && free => {
                        *oy = y;
                        *a = act;
                        true
                    }
                    _ => false,
                };
                if fused {
                    self.ops.remove(i + 1);
                    continue;
                }
            }
            i += 1;
        }
        // A convolution whose only reader is the next ADD (the residual
        // of a block): the sum and its activation in the convolution.
        let mut i = 0;
        while i + 1 < self.ops.len() {
            if let (Op::Conv { y: cy, act: Act::None, res: None, .. }, Op::Add { a, b, y, act }) = (&self.ops[i], &self.ops[i + 1]) {
                let (cy, a, b, y, act) = (*cy, *a, *b, *y, *act);
                let readers = self.ops.iter().filter(|o| self.inputs(o).contains(&cy)).count();
                let other = if a == cy { b } else { a };
                if (a == cy) != (b == cy) && readers == 1 && !self.outputs.contains(&cy) && self.tensors[cy].alias.is_none() {
                    if let Op::Conv { y: oy, act: oa, res, .. } = &mut self.ops[i] {
                        (*oy, *oa, *res) = (y, act, Some(other));
                    }
                    self.ops.remove(i + 1);
                    continue;
                }
            }
            i += 1;
        }
    }

    fn inputs(&self, o: &Op) -> Vec<usize> {
        let v = match o {
            Op::Conv { x, res: Some(r), .. } => vec![*x, *r],
            Op::Conv { x, .. } | Op::Depthwise { x, .. } | Op::Act { x, .. } | Op::Logistic { x, .. } | Op::Pad { x, .. } | Op::MaxPool { x, .. } => vec![*x],
            Op::Add { a, b, .. } => vec![*a, *b],
            Op::Concat { xs, .. } => xs.clone(),
        };
        v
    }

    #[cfg(test)]
    pub fn input_shape(&self) -> [usize; 3] {
        self.tensors[self.input].hwc()
    }

    /// Multiply-adds of one run.
    #[cfg(test)]
    pub fn macs(&self) -> usize {
        self.ops
            .iter()
            .map(|o| match o {
                // Each output: KH × KW × I (conv) or KH × KW (depthwise).
                Op::Conv { y, w, .. } => self.tensors[*y].len() * (self.tensors[*w].len() / self.tensors[*w].shape[0]),
                Op::Depthwise { y, w, .. } => self.tensors[*y].len() * (self.tensors[*w].len() / self.tensors[*w].shape[3]),
                _ => 0,
            })
            .sum()
    }

    // ------------------------------------------------------------ CPU

    /// Run on the CPU (the reference). `input` is H×W×C. Returns the outputs.
    #[cfg(test)]
    pub fn run_cpu(&self, input: &[f32]) -> Vec<Vec<f32>> {
        use rayon::prelude::*;
        let mut v: Vec<Vec<f32>> = self.tensors.iter().map(|t| t.data.clone().unwrap_or_default()).collect();
        v[self.input] = input.to_vec();
        let act = |a: Act, s: f32, c: usize, w: &Vec<Vec<f32>>| match a {
            Act::None => s,
            Act::Relu => s.max(0.0),
            Act::Prelu(al) => {
                if s >= 0.0 {
                    s
                } else {
                    s * w[al][c % w[al].len()]
                }
            }
        };
        for op in &self.ops {
            let out = match op {
                Op::Conv { x, y, w, b, stride, same, act: a, res } => {
                    let [ih, iw, ic] = self.tensors[*x].hwc();
                    let [oh, ow, oc] = self.tensors[*y].hwc();
                    let ws = &self.tensors[*w].shape;
                    let (kh, kw) = (ws[1], ws[2]);
                    let (_, pt) = out_dim(ih, kh, *stride, *same);
                    let (_, pl) = out_dim(iw, kw, *stride, *same);
                    let (xi, wt, bi) = (&v[self.root(*x)], &v[*w], &v[*b]);
                    let mut out = vec![0f32; oh * ow * oc];
                    out.par_chunks_mut(ow * oc).enumerate().for_each(|(py, row)| {
                        for px in 0..ow {
                            for o in 0..oc {
                                let mut s = bi[o];
                                for ky in 0..kh {
                                    let iy = (py * stride + ky) as isize - pt as isize;
                                    if iy < 0 || iy >= ih as isize {
                                        continue;
                                    }
                                    for kx in 0..kw {
                                        let ix = (px * stride + kx) as isize - pl as isize;
                                        if ix < 0 || ix >= iw as isize {
                                            continue;
                                        }
                                        let xb = (iy as usize * iw + ix as usize) * ic;
                                        let wb = ((o * kh + ky) * kw + kx) * ic;
                                        for c in 0..ic {
                                            s += xi[xb + c] * wt[wb + c];
                                        }
                                    }
                                }
                                row[px * oc + o] = s;
                            }
                        }
                    });
                    if let Some(r) = res {
                        out.iter_mut().zip(&v[self.root(*r)]).for_each(|(s, r)| *s += r);
                    }
                    for (i, s) in out.iter_mut().enumerate() {
                        *s = act(*a, *s, i % oc, &v);
                    }
                    out
                }
                Op::Depthwise { x, y, w, b, stride, same, act: a } => {
                    let [ih, iw, c] = self.tensors[*x].hwc();
                    let [oh, ow, _] = self.tensors[*y].hwc();
                    let ws = &self.tensors[*w].shape;
                    let (kh, kw) = (ws[1], ws[2]);
                    let (_, pt) = out_dim(ih, kh, *stride, *same);
                    let (_, pl) = out_dim(iw, kw, *stride, *same);
                    let (xi, wt, bi) = (&v[self.root(*x)], &v[*w], &v[*b]);
                    let mut out = vec![0f32; oh * ow * c];
                    for py in 0..oh {
                        for px in 0..ow {
                            for ch in 0..c {
                                let mut s = bi[ch];
                                for ky in 0..kh {
                                    let iy = (py * stride + ky) as isize - pt as isize;
                                    for kx in 0..kw {
                                        let ix = (px * stride + kx) as isize - pl as isize;
                                        if iy >= 0 && iy < ih as isize && ix >= 0 && ix < iw as isize {
                                            s += xi[(iy as usize * iw + ix as usize) * c + ch] * wt[(ky * kw + kx) * c + ch];
                                        }
                                    }
                                }
                                out[(py * ow + px) * c + ch] = act(*a, s, ch, &v);
                            }
                        }
                    }
                    out
                }
                Op::Add { a, b, y, act: ac } => {
                    let c = self.tensors[*y].hwc()[2];
                    let (xa, xb) = (&v[self.root(*a)], &v[self.root(*b)]);
                    (0..xa.len()).map(|i| act(*ac, xa[i] + xb[i], i % c, &v)).collect()
                }
                Op::Act { x, y, act: ac } => {
                    let c = self.tensors[*y].hwc()[2];
                    v[self.root(*x)].iter().enumerate().map(|(i, &s)| act(*ac, s, i % c, &v)).collect()
                }
                Op::Logistic { x, .. } => v[self.root(*x)].iter().map(|&s| 1.0 / (1.0 + (-s).exp())).collect(),
                Op::Pad { x, y, before } => {
                    let [ih, iw, ic] = self.tensors[*x].hwc();
                    let [oh, ow, oc] = self.tensors[*y].hwc();
                    let xi = &v[self.root(*x)];
                    let mut out = vec![0f32; oh * ow * oc];
                    for h in 0..ih {
                        for w in 0..iw {
                            for c in 0..ic {
                                out[((h + before[0]) * ow + w + before[1]) * oc + c + before[2]] = xi[(h * iw + w) * ic + c];
                            }
                        }
                    }
                    out
                }
                Op::MaxPool { x, y, k, stride, same } => {
                    let [ih, iw, c] = self.tensors[*x].hwc();
                    let [oh, ow, _] = self.tensors[*y].hwc();
                    let (_, pt) = out_dim(ih, *k, *stride, *same);
                    let (_, pl) = out_dim(iw, *k, *stride, *same);
                    let xi = &v[self.root(*x)];
                    let mut out = vec![f32::NEG_INFINITY; oh * ow * c];
                    for py in 0..oh {
                        for px in 0..ow {
                            for ky in 0..*k {
                                for kx in 0..*k {
                                    let (iy, ix) = ((py * stride + ky) as isize - pt as isize, (px * stride + kx) as isize - pl as isize);
                                    if iy >= 0 && iy < ih as isize && ix >= 0 && ix < iw as isize {
                                        for ch in 0..c {
                                            let o = &mut out[(py * ow + px) * c + ch];
                                            *o = o.max(xi[(iy as usize * iw + ix as usize) * c + ch]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    out
                }
                Op::Concat { xs, y, axis } => {
                    let shape = &self.tensors[*y].shape;
                    let outer: usize = shape[..*axis].iter().product();
                    let mut out = Vec::with_capacity(self.tensors[*y].len());
                    for o in 0..outer {
                        for &x in xs {
                            let inner: usize = self.tensors[x].shape[*axis..].iter().product();
                            out.extend_from_slice(&v[self.root(x)][o * inner..(o + 1) * inner]);
                        }
                    }
                    out
                }
            };
            let y = match op {
                Op::Conv { y, .. } | Op::Depthwise { y, .. } | Op::Add { y, .. } | Op::Act { y, .. } | Op::Logistic { y, .. } | Op::Pad { y, .. } | Op::MaxPool { y, .. } | Op::Concat { y, .. } => *y,
            };
            v[y] = out;
        }
        self.outputs.iter().map(|&o| v[self.root(o)].clone()).collect()
    }
}

// ---------------------------------------------------------------- GPU

const SHADER: &str = r#"
struct P { a: array<vec4<u32>, 6> }
@group(0) @binding(0) var<uniform> p: P;
@group(0) @binding(1) var<storage, read_write> t: array<f32>;
@group(0) @binding(2) var<storage, read> wt: array<f32>;

fn u(i: u32) -> u32 { return p.a[i / 4u][i % 4u]; }

// Parameters: 0 x, 1 y, 2 w, 3 b, 4 ih, 5 iw, 6 ic, 7 oh, 8 ow, 9 oc,
// 10 kh, 11 kw, 12 stride, 13 pad top, 14 pad left, 15 act (0, 1 relu,
// 2 prelu), 16 slopes, 17 n, 18 second input, 19 pad channel / inner
// out, 20 destination column.

fn index(g: vec3<u32>, nw: vec3<u32>) -> u32 { return g.x + g.y * nw.x * 64u; }

// The residual (18) at output element i, if any (convolutions).
fn res(i: u32) -> f32 {
    if (u(18) == 0xffffffffu) { return 0.0; }
    return t[u(18) + i];
}

fn act(s: f32, c: u32) -> f32 {
    let a = u(15);
    if (a == 1u) { return max(s, 0.0); }
    if (a == 2u && s < 0.0) { return s * wt[u(16) + c]; }
    return s;
}

// A thread: 4 output channels of 2 neighbouring pixels (17 is the
// number of threads), so each input value serves 4 sums and each weight 2.
@compute @workgroup_size(64)
fn conv(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = index(g, nw);
    if (i >= u(17)) { return; }
    let oc = u(9); let ow = u(8); let ic = u(6); let iw = u(5); let ih = u(4);
    let kh = u(10); let kw = u(11); let st = u(12);
    let og = (oc + 3u) / 4u; let pw = (ow + 1u) / 2u;
    let o = (i % og) * 4u; let px = ((i / og) % pw) * 2u; let py = i / (og * pw);
    let two = px + 1u < ow;
    let b = u(3) + o;
    let bias = vec4<f32>(wt[b], wt[b + 1u], wt[b + 2u], wt[b + 3u]);
    var s0 = bias;
    var s1 = bias;
    for (var ky = 0u; ky < kh; ky++) {
        let iy = i32(py * st + ky) - i32(u(13));
        if (iy < 0 || iy >= i32(ih)) { continue; }
        for (var kx = 0u; kx < kw; kx++) {
            let ix0 = i32(px * st + kx) - i32(u(14));
            let ix1 = ix0 + i32(st);
            let in0 = ix0 >= 0 && ix0 < i32(iw);
            let in1 = two && ix1 >= 0 && ix1 < i32(iw);
            let xb0 = u(0) + (u32(iy) * iw + u32(max(ix0, 0))) * ic;
            let xb1 = u(0) + (u32(iy) * iw + u32(max(ix1, 0))) * ic;
            let wb = u(2) + ((ky * kw + kx) * ic) * oc + o;
            for (var c = 0u; c < ic; c++) {
                let k = wb + c * oc;
                let w = vec4<f32>(wt[k], wt[k + 1u], wt[k + 2u], wt[k + 3u]);
                s0 += select(0.0, t[xb0 + c], in0) * w;
                s1 += select(0.0, t[xb1 + c], in1) * w;
            }
        }
    }
    let y0 = u(1) + (py * ow + px) * oc + o;
    for (var k = 0u; k < 4u; k++) {
        if (o + k < oc) {
            t[y0 + k] = act(s0[k] + res(y0 - u(1) + k), o + k);
            if (two) { t[y0 + oc + k] = act(s1[k] + res(y0 - u(1) + oc + k), o + k); }
        }
    }
}

// 1×1 convolution as a matrix product, in tiles of 32 pixels × 32 output
// channels through workgroup memory, 16 input channels at a time; a
// thread sums 4 pixels × 4 channels. 17 is 64 × the number of tiles.
fn store4(px: u32, npx: u32, o: u32, oc: u32, v: vec4<f32>) {
    if (px >= npx) { return; }
    let e = px * oc;
    let base = u(1) + e;
    if (o < oc) { t[base + o] = act(v.x + wt[u(3) + o] + res(e + o), o); }
    if (o + 1u < oc) { t[base + o + 1u] = act(v.y + wt[u(3) + o + 1u] + res(e + o + 1u), o + 1u); }
    if (o + 2u < oc) { t[base + o + 2u] = act(v.z + wt[u(3) + o + 2u] + res(e + o + 2u), o + 2u); }
    if (o + 3u < oc) { t[base + o + 3u] = act(v.w + wt[u(3) + o + 3u] + res(e + o + 3u), o + 3u); }
}

var<workgroup> xs: array<f32, 512>;
var<workgroup> ws: array<f32, 512>;

@compute @workgroup_size(64)
fn pointwise(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let npx = u(7) * u(8); let oc = u(9); let ic = u(6);
    let tiles_o = (oc + 31u) / 32u;
    let tile = wg.x + wg.y * nw.x;
    if (tile * 64u >= u(17)) { return; }
    let to = (tile % tiles_o) * 32u; let tp = (tile / tiles_o) * 32u;
    let lo = (li % 8u) * 4u; let lp = (li / 8u) * 4u;
    var a0 = vec4<f32>(0.0);
    var a1 = vec4<f32>(0.0);
    var a2 = vec4<f32>(0.0);
    var a3 = vec4<f32>(0.0);
    for (var k0 = 0u; k0 < ic; k0 += 16u) {
        for (var j = 0u; j < 8u; j++) {
            let e = li + j * 64u;
            // Input: 16 channels of a pixel side by side in memory.
            let q = e / 16u; let kk = e % 16u;
            let px = tp + q; let c = k0 + kk;
            var v = 0.0;
            if (px < npx && c < ic) { v = t[u(0) + px * ic + c]; }
            xs[kk * 32u + q] = v;
            // Weights: 32 output channels of an input channel.
            let kw = e / 32u; let qo = e % 32u;
            let o = to + qo; let cw = k0 + kw;
            var w = 0.0;
            if (o < oc && cw < ic) { w = wt[u(2) + cw * oc + o]; }
            ws[e] = w;
        }
        workgroupBarrier();
        for (var kk = 0u; kk < 16u; kk++) {
            let b = kk * 32u;
            let w4 = vec4<f32>(ws[b + lo], ws[b + lo + 1u], ws[b + lo + 2u], ws[b + lo + 3u]);
            a0 += xs[b + lp] * w4;
            a1 += xs[b + lp + 1u] * w4;
            a2 += xs[b + lp + 2u] * w4;
            a3 += xs[b + lp + 3u] * w4;
        }
        workgroupBarrier();
    }
    store4(tp + lp, npx, to + lo, oc, a0);
    store4(tp + lp + 1u, npx, to + lo, oc, a1);
    store4(tp + lp + 2u, npx, to + lo, oc, a2);
    store4(tp + lp + 3u, npx, to + lo, oc, a3);
}

// Deep, narrow convolutions (few outputs, many inputs each): a workgroup
// per pixel and 4 output channels, its 64 threads share the KH × KW × I
// sum and add their parts up in workgroup memory. 17 is 64 × the number
// of workgroups.
var<workgroup> red: array<vec4<f32>, 64>;

@compute @workgroup_size(64)
fn reduce(@builtin(local_invocation_index) li: u32, @builtin(workgroup_id) wg: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let gid = wg.x + wg.y * nw.x;
    if (gid * 64u >= u(17)) { return; }
    let oc = u(9); let ow = u(8); let ic = u(6); let iw = u(5); let ih = u(4);
    let kh = u(10); let kw = u(11); let st = u(12);
    let og = (oc + 3u) / 4u;
    let o = (gid % og) * 4u; let pix = gid / og;
    let px = pix % ow; let py = pix / ow;
    var s = vec4<f32>(0.0);
    let n = kh * kw * ic;
    for (var j = li; j < n; j += 64u) {
        let c = j % ic; let kk = j / ic;
        let iy = i32(py * st + kk / kw) - i32(u(13));
        let ix = i32(px * st + kk % kw) - i32(u(14));
        if (iy >= 0 && iy < i32(ih) && ix >= 0 && ix < i32(iw)) {
            let x = t[u(0) + (u32(iy) * iw + u32(ix)) * ic + c];
            let k = u(2) + j * oc + o;
            s += x * vec4<f32>(wt[k], wt[k + 1u], wt[k + 2u], wt[k + 3u]);
        }
    }
    red[li] = s;
    workgroupBarrier();
    for (var h = 32u; h > 0u; h = h >> 1u) {
        if (li < h) { red[li] += red[li + h]; }
        workgroupBarrier();
    }
    if (li < 4u && o + li < oc) {
        let e = pix * oc + o + li;
        t[u(1) + e] = act(red[0][li] + wt[u(3) + o + li] + res(e), o + li);
    }
}

@compute @workgroup_size(64)
fn depthwise(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = index(g, nw);
    if (i >= u(17)) { return; }
    let c = u(9); let ow = u(8); let iw = u(5); let ih = u(4);
    let kh = u(10); let kw = u(11); let st = u(12);
    let ch = i % c; let px = (i / c) % ow; let py = i / (c * ow);
    var s = wt[u(3) + ch];
    for (var ky = 0u; ky < kh; ky++) {
        let iy = i32(py * st + ky) - i32(u(13));
        if (iy < 0 || iy >= i32(ih)) { continue; }
        for (var kx = 0u; kx < kw; kx++) {
            let ix = i32(px * st + kx) - i32(u(14));
            if (ix < 0 || ix >= i32(iw)) { continue; }
            s += t[u(0) + (u32(iy) * iw + u32(ix)) * c + ch] * wt[u(2) + (ky * kw + kx) * c + ch];
        }
    }
    t[u(1) + i] = act(s, ch);
}

@compute @workgroup_size(64)
fn add(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = index(g, nw);
    if (i >= u(17)) { return; }
    t[u(1) + i] = act(t[u(0) + i] + t[u(18) + i], i % u(9));
}

@compute @workgroup_size(64)
fn activate(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = index(g, nw);
    if (i >= u(17)) { return; }
    t[u(1) + i] = act(t[u(0) + i], i % u(9));
}

@compute @workgroup_size(64)
fn logistic(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = index(g, nw);
    if (i >= u(17)) { return; }
    t[u(1) + i] = 1.0 / (1.0 + exp(-t[u(0) + i]));
}

@compute @workgroup_size(64)
fn pad(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = index(g, nw);
    if (i >= u(17)) { return; }
    let oc = u(9); let ow = u(8);
    let c = i32(i % oc) - i32(u(19)); let x = i32((i / oc) % ow) - i32(u(14)); let y = i32(i / (oc * ow)) - i32(u(13));
    var v = 0.0;
    if (c >= 0 && c < i32(u(6)) && x >= 0 && x < i32(u(5)) && y >= 0 && y < i32(u(4))) {
        v = t[u(0) + (u32(y) * u(5) + u32(x)) * u(6) + u32(c)];
    }
    t[u(1) + i] = v;
}

@compute @workgroup_size(64)
fn maxpool(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = index(g, nw);
    if (i >= u(17)) { return; }
    let c = u(9); let ow = u(8); let iw = u(5); let ih = u(4); let k = u(10); let st = u(12);
    let ch = i % c; let px = (i / c) % ow; let py = i / (c * ow);
    var s = -3.4e38;
    for (var ky = 0u; ky < k; ky++) {
        let iy = i32(py * st + ky) - i32(u(13));
        for (var kx = 0u; kx < k; kx++) {
            let ix = i32(px * st + kx) - i32(u(14));
            if (iy >= 0 && iy < i32(ih) && ix >= 0 && ix < i32(iw)) {
                s = max(s, t[u(0) + (u32(iy) * iw + u32(ix)) * c + ch]);
            }
        }
    }
    t[u(1) + i] = s;
}

// Copy a block of `outer` rows of `inner` (9) values into rows of `inner
// out` (19), from column (20).
@compute @workgroup_size(64)
fn copy(@builtin(global_invocation_id) g: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>) {
    let i = index(g, nw);
    if (i >= u(17)) { return; }
    let inner = u(9);
    t[u(1) + (i / inner) * u(19) + u(20) + i % inner] = t[u(0) + i];
}
"#;

const ENTRIES: [&str; 10] = ["conv", "depthwise", "add", "activate", "logistic", "pad", "maxpool", "copy", "pointwise", "reduce"];
const PARAM: u64 = 256;
/// Convolutions summing at least this many products per output, in fewer
/// workgroups than this, use `reduce`.
/// Not with more workgroups of its own than `REDUCE_MAX` (measured on Intel
/// RPL-P: [4 px, 64 ch, 512] 0.157 → 0.043 ms, [1, 1, 512] 0.143 → 0.010,
/// but [64, 64, 512] with 1024 workgroups 0.20 → 0.55).
const REDUCE_DEPTH: usize = 128;
const REDUCE_GROUPS: usize = 64;
const REDUCE_MAX: usize = 512;

struct Dispatch {
    pipe: usize,
    groups: [u32; 2],
    /// Output height × width, channels × input channels × kernel (for the profile).
    #[allow(dead_code)]
    shape: [u32; 3],
}

/// A model on the GPU: weights uploaded, every activation at a fixed place
/// in one buffer, the dispatches prepared.
pub struct Net {
    gpu: Arc<Gpu>,
    pipes: Vec<wgpu::ComputePipeline>,
    bind: wgpu::BindGroup,
    acts: wgpu::Buffer,
    staging: wgpu::Buffer,
    dispatches: Vec<Dispatch>,
    input: (u64, usize),
    /// (offset in floats, length) of the outputs, packed one after the other in `staging`.
    outputs: Vec<(u64, usize)>,
}

impl Net {
    pub fn new(gpu: Arc<Gpu>, m: &Model) -> Result<Net, String> {
        let d = gpu.device();
        // Weights: every constant, convolution kernels transposed.
        let mut w: Vec<f32> = Vec::new();
        let mut woff = vec![0usize; m.tensors.len()];
        let conv_w: Vec<usize> = m.ops.iter().filter_map(|o| if let Op::Conv { w, .. } = o { Some(*w) } else { None }).collect();
        for (i, t) in m.tensors.iter().enumerate() {
            let Some(data) = &t.data else { continue };
            woff[i] = w.len();
            if conv_w.contains(&i) {
                let (o, kh, kw, ic) = (t.shape[0], t.shape[1], t.shape[2], t.shape[3]);
                let mut tr = vec![0f32; data.len()];
                for oo in 0..o {
                    for k in 0..kh * kw {
                        for c in 0..ic {
                            tr[(k * ic + c) * o + oo] = data[(oo * kh * kw + k) * ic + c];
                        }
                    }
                }
                w.extend(tr);
            } else {
                w.extend(data);
            }
        }
        // Slack for the 4-channel loads of the last weights.
        w.extend([0.0; 4]);
        // Activations.
        let mut aoff = vec![0usize; m.tensors.len()];
        let mut n = 0usize;
        for (i, t) in m.tensors.iter().enumerate() {
            if t.data.is_none() && t.alias.is_none() {
                aoff[i] = n;
                n += t.len().next_multiple_of(64);
            }
        }
        for (i, t) in m.tensors.iter().enumerate() {
            if let Some(a) = t.alias {
                aoff[i] = aoff[a];
            }
        }
        let limit = d.limits().max_storage_buffer_binding_size as usize;
        if n * 4 > limit || w.len() * 4 > limit {
            return Err(format!("GPU: a háló nem fér el ({} MB)", n * 4 >> 20));
        }
        let storage = |label: &str, size: usize, extra: wgpu::BufferUsages| {
            d.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (size.max(1) * 4) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | extra,
                mapped_at_creation: false,
            })
        };
        let acts = storage("nn acts", n, wgpu::BufferUsages::COPY_SRC);
        let weights = storage("nn weights", w.len(), wgpu::BufferUsages::empty());
        gpu.queue().write_buffer(&weights, 0, &w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());

        // Parameters of every dispatch.
        let mut params: Vec<[u32; 24]> = Vec::new();
        let mut dispatches = Vec::new();
        let mut push = |pipe: usize, p: [u32; 24], params: &mut Vec<[u32; 24]>| {
            let groups = (p[17] as usize).div_ceil(64) as u32;
            let gx = groups.min(65535);
            dispatches.push(Dispatch { pipe, groups: [gx, groups.div_ceil(gx)], shape: [p[7] * p[8], p[9], p[6] * p[10] * p[11]] });
            params.push(p);
        };
        let a32 = |t: usize| aoff[t] as u32;
        let actp = |a: Act| match a {
            Act::None => (0u32, 0u32),
            Act::Relu => (1, 0),
            Act::Prelu(s) => (2, woff[s] as u32),
        };
        for op in &m.ops {
            let mut p = [0u32; 24];
            match op {
                Op::Conv { x, y, w, b, stride, same, act, .. } | Op::Depthwise { x, y, w, b, stride, same, act } => {
                    let [ih, iw, ic] = m.tensors[*x].hwc();
                    let [oh, ow, oc] = m.tensors[*y].hwc();
                    let ws = &m.tensors[*w].shape;
                    let (kh, kw) = (ws[1], ws[2]);
                    let (_, pt) = out_dim(ih, kh, *stride, *same);
                    let (_, pl) = out_dim(iw, kw, *stride, *same);
                    let (a, s) = actp(*act);
                    p[..18].copy_from_slice(&[
                        a32(*x),
                        a32(*y),
                        woff[*w] as u32,
                        woff[*b] as u32,
                        ih as u32,
                        iw as u32,
                        ic as u32,
                        oh as u32,
                        ow as u32,
                        oc as u32,
                        kh as u32,
                        kw as u32,
                        *stride as u32,
                        pt as u32,
                        pl as u32,
                        a,
                        s,
                        (oh * ow * oc) as u32,
                    ]);
                    p[18] = match op {
                        Op::Conv { res: Some(r), .. } => a32(*r),
                        _ => u32::MAX,
                    };
                    let pointwise = kh == 1 && kw == 1 && *stride == 1 && (ih, iw) == (oh, ow);
                    // Workgroups of the usual kernel; too few for a long
                    // sum each (the GPU idles, one thread adds up hundreds):
                    // the sum shared by a workgroup (`reduce`).
                    let groups = if pointwise { (oh * ow).div_ceil(32) * oc.div_ceil(32) } else { (oh * ow.div_ceil(2) * oc.div_ceil(4)).div_ceil(64) };
                    let deep = kh * kw * ic >= REDUCE_DEPTH && groups < REDUCE_GROUPS && oh * ow * oc.div_ceil(4) <= REDUCE_MAX;
                    if !matches!(op, Op::Conv { .. }) {
                        push(1, p, &mut params);
                    } else if deep {
                        p[17] = (oh * ow * oc.div_ceil(4) * 64) as u32;
                        push(9, p, &mut params);
                    } else if pointwise {
                        p[17] = (groups * 64) as u32;
                        push(8, p, &mut params);
                    } else {
                        p[17] = (oh * ow.div_ceil(2) * oc.div_ceil(4)) as u32;
                        push(0, p, &mut params);
                    }
                }
                Op::Add { a, b, y, act } => {
                    let (ac, s) = actp(*act);
                    (p[0], p[1], p[18], p[9], p[15], p[16], p[17]) = (a32(*a), a32(*y), a32(*b), m.tensors[*y].hwc()[2] as u32, ac, s, m.tensors[*y].len() as u32);
                    push(2, p, &mut params);
                }
                Op::Act { x, y, act } => {
                    let (ac, s) = actp(*act);
                    (p[0], p[1], p[9], p[15], p[16], p[17]) = (a32(*x), a32(*y), m.tensors[*y].hwc()[2] as u32, ac, s, m.tensors[*y].len() as u32);
                    push(3, p, &mut params);
                }
                Op::Logistic { x, y } => {
                    (p[0], p[1], p[17]) = (a32(*x), a32(*y), m.tensors[*y].len() as u32);
                    push(4, p, &mut params);
                }
                Op::Pad { x, y, before } => {
                    let [ih, iw, ic] = m.tensors[*x].hwc();
                    let [oh, ow, oc] = m.tensors[*y].hwc();
                    p[..10].copy_from_slice(&[a32(*x), a32(*y), 0, 0, ih as u32, iw as u32, ic as u32, oh as u32, ow as u32, oc as u32]);
                    (p[13], p[14], p[19], p[17]) = (before[0] as u32, before[1] as u32, before[2] as u32, (oh * ow * oc) as u32);
                    push(5, p, &mut params);
                }
                Op::MaxPool { x, y, k, stride, same } => {
                    let [ih, iw, ic] = m.tensors[*x].hwc();
                    let [oh, ow, oc] = m.tensors[*y].hwc();
                    let (_, pt) = out_dim(ih, *k, *stride, *same);
                    let (_, pl) = out_dim(iw, *k, *stride, *same);
                    p[..10].copy_from_slice(&[a32(*x), a32(*y), 0, 0, ih as u32, iw as u32, ic as u32, oh as u32, ow as u32, oc as u32]);
                    (p[10], p[12], p[13], p[14], p[17]) = (*k as u32, *stride as u32, pt as u32, pl as u32, (oh * ow * oc) as u32);
                    push(6, p, &mut params);
                }
                Op::Concat { xs, y, axis } => {
                    let shape = &m.tensors[*y].shape;
                    let outer: usize = shape[..*axis].iter().product();
                    let inner_out: usize = shape[*axis..].iter().product();
                    let mut col = 0;
                    for &x in xs {
                        let inner: usize = m.tensors[x].shape[*axis..].iter().product();
                        let mut p = [0u32; 24];
                        (p[0], p[1], p[9], p[19], p[20], p[17]) = (a32(x), a32(*y), inner as u32, inner_out as u32, col as u32, (outer * inner) as u32);
                        push(7, p, &mut params);
                        col += inner;
                    }
                }
            }
        }
        let mut ubytes = vec![0u8; params.len().max(1) * PARAM as usize];
        for (k, p) in params.iter().enumerate() {
            for (j, v) in p.iter().enumerate() {
                ubytes[k * PARAM as usize + j * 4..][..4].copy_from_slice(&v.to_le_bytes());
            }
        }
        let uniform = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nn params"),
            size: ubytes.len() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue().write_buffer(&uniform, 0, &ubytes);

        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("nn"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: true, min_binding_size: wgpu::BufferSize::new(96) },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let bind = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("nn"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: &uniform, offset: 0, size: wgpu::BufferSize::new(96) }),
                },
                wgpu::BindGroupEntry { binding: 1, resource: acts.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: weights.as_entire_binding() },
            ],
        });
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor { label: Some("nn"), bind_group_layouts: &[Some(&layout)], immediate_size: 0 });
        let module = d.create_shader_module(wgpu::ShaderModuleDescriptor { label: Some("nn"), source: wgpu::ShaderSource::Wgsl(SHADER.into()) });
        let pipes = ENTRIES
            .iter()
            .map(|e| {
                d.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(e),
                    layout: Some(&pl),
                    module: &module,
                    entry_point: Some(e),
                    compilation_options: Default::default(),
                    cache: None,
                })
            })
            .collect();
        let mut outputs = Vec::new();
        let mut total = 0;
        for &o in &m.outputs {
            let len = m.tensors[o].len();
            outputs.push((aoff[m.root(o)] as u64, len));
            total += len;
        }
        let staging = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nn out"),
            size: (total * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Ok(Net { gpu, pipes, bind, acts, staging, dispatches, input: (aoff[m.input] as u64, m.tensors[m.input].len()), outputs })
    }

    /// Time of each dispatch alone (ms), with its parameters.
    #[cfg(test)]
    fn time_each(&self) -> Vec<(f64, usize, [u32; 3])> {
        let (d, q) = (self.gpu.device(), self.gpu.queue());
        (0..self.dispatches.len())
            .map(|k| {
                let ds = &self.dispatches[k];
                let t = std::time::Instant::now();
                let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
                    pass.set_pipeline(&self.pipes[ds.pipe]);
                    for _ in 0..50 {
                        pass.set_bind_group(0, &self.bind, &[(k as u64 * PARAM) as u32]);
                        pass.dispatch_workgroups(ds.groups[0], ds.groups[1], 1);
                    }
                }
                let i = q.submit([enc.finish()]);
                d.poll(wgpu::PollType::Wait { submission_index: Some(i), timeout: None }).unwrap();
                (t.elapsed().as_secs_f64() * 1000.0 / 50.0, ds.pipe, ds.shape)
            })
            .collect()
    }

    /// Time of the dispatches of one kernel alone (ms per run, 20 runs).
    #[cfg(test)]
    /// Probe: `reps` copies of the whole run in one submission; `one`:
    /// every dispatch with a single workgroup (the fixed cost alone).
    #[cfg(test)]
    fn time_probe(&self, reps: usize, one: bool) -> f64 {
        let (d, q) = (self.gpu.device(), self.gpu.queue());
        let t = std::time::Instant::now();
        for _ in 0..20 {
            let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
                for _ in 0..reps {
                    for (k, ds) in self.dispatches.iter().enumerate() {
                        pass.set_pipeline(&self.pipes[ds.pipe]);
                        pass.set_bind_group(0, &self.bind, &[(k as u64 * PARAM) as u32]);
                        if one { pass.dispatch_workgroups(1, 1, 1) } else { pass.dispatch_workgroups(ds.groups[0], ds.groups[1], 1) }
                    }
                }
            }
            let i = q.submit([enc.finish()]);
            d.poll(wgpu::PollType::Wait { submission_index: Some(i), timeout: None }).unwrap();
        }
        t.elapsed().as_secs_f64() * 1000.0 / 20.0
    }

    /// Per dispatch: (index, full ms, one-workgroup ms), each repeated.
    #[cfg(test)]
    fn time_one_group(&self) -> Vec<(usize, f64, f64)> {
        let (d, q) = (self.gpu.device(), self.gpu.queue());
        let time = |k: usize, one: bool| {
            let ds = &self.dispatches[k];
            let t = std::time::Instant::now();
            let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
                for _ in 0..100 {
                    pass.set_pipeline(&self.pipes[ds.pipe]);
                    pass.set_bind_group(0, &self.bind, &[(k as u64 * PARAM) as u32]);
                    if one { pass.dispatch_workgroups(1, 1, 1) } else { pass.dispatch_workgroups(ds.groups[0], ds.groups[1], 1) }
                }
            }
            let i = q.submit([enc.finish()]);
            d.poll(wgpu::PollType::Wait { submission_index: Some(i), timeout: None }).unwrap();
            t.elapsed().as_secs_f64() * 1000.0 / 100.0
        };
        (0..self.dispatches.len()).map(|k| (k, time(k, false), time(k, true))).collect()
    }

    #[cfg(test)]
    fn time_kernel(&self, pipe: usize) -> f64 {
        let (d, q) = (self.gpu.device(), self.gpu.queue());
        let t = std::time::Instant::now();
        for _ in 0..20 {
            let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
                for (k, ds) in self.dispatches.iter().enumerate().filter(|(_, ds)| ds.pipe == pipe) {
                    pass.set_pipeline(&self.pipes[ds.pipe]);
                    pass.set_bind_group(0, &self.bind, &[(k as u64 * PARAM) as u32]);
                    pass.dispatch_workgroups(ds.groups[0], ds.groups[1], 1);
                }
            }
            let i = q.submit([enc.finish()]);
            d.poll(wgpu::PollType::Wait { submission_index: Some(i), timeout: None }).unwrap();
        }
        t.elapsed().as_secs_f64() * 1000.0 / 20.0
    }

    /// Run once: `input` is H×W×C. Returns the outputs (blocks until done).
    pub fn run(&self, input: &[f32]) -> Result<Vec<Vec<f32>>, String> {
        assert_eq!(input.len(), self.input.1);
        let (d, q) = (self.gpu.device(), self.gpu.queue());
        q.write_buffer(&self.acts, self.input.0 * 4, &input.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>());
        let mut enc = d.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("nn") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("nn"), timestamp_writes: None });
            for (k, ds) in self.dispatches.iter().enumerate() {
                pass.set_pipeline(&self.pipes[ds.pipe]);
                pass.set_bind_group(0, &self.bind, &[(k as u64 * PARAM) as u32]);
                pass.dispatch_workgroups(ds.groups[0], ds.groups[1], 1);
            }
        }
        let mut at = 0;
        for &(off, len) in &self.outputs {
            enc.copy_buffer_to_buffer(&self.acts, off * 4, &self.staging, at, (len * 4) as u64);
            at += (len * 4) as u64;
        }
        let index = q.submit([enc.finish()]);
        self.staging.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        d.poll(wgpu::PollType::Wait { submission_index: Some(index), timeout: None }).map_err(|e| format!("GPU: {e}"))?;
        let out = {
            let data = self.staging.slice(..).get_mapped_range().map_err(|e| format!("GPU: {e:?}"))?;
            let all: Vec<f32> = data.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
            let mut at = 0;
            self.outputs
                .iter()
                .map(|&(_, len)| {
                    at += len;
                    all[at - len..at].to_vec()
                })
                .collect()
        };
        self.staging.unmap();
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub const DET: &[u8] = include_bytes!("../models/face_detector.tflite");
    pub const MESH: &[u8] = include_bytes!("../models/face_landmarks_detector.tflite");

    fn noise(n: usize) -> Vec<f32> {
        let mut s = 12345u32;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                (s >> 8) as f32 / (1 << 24) as f32
            })
            .collect()
    }

    #[test]
    fn models_load() {
        let d = Model::load(DET).unwrap();
        assert_eq!(d.input_shape(), [128, 128, 3]);
        assert_eq!(d.outputs.iter().map(|&o| d.tensors[o].len()).collect::<Vec<_>>(), vec![896 * 16, 896]);
        let m = Model::load(MESH).unwrap();
        assert_eq!(m.input_shape(), [256, 256, 3]);
        assert_eq!(m.tensors[m.outputs[0]].len(), 478 * 3);
    }

    /// The GPU gives what the CPU gives, on both models.
    #[test]
    fn gpu_matches_cpu() {
        let Ok(gpu) = Gpu::headless() else {
            eprintln!("nincs GPU, kihagyva");
            return;
        };
        for bytes in [DET, MESH] {
            let m = Model::load(bytes).unwrap();
            let [h, w, c] = m.input_shape();
            let x = noise(h * w * c);
            let cpu = m.run_cpu(&x);
            let net = Net::new(gpu.clone(), &m).unwrap();
            let g = net.run(&x).unwrap();
            for (a, b) in cpu.iter().zip(&g) {
                let scale = a.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-3);
                let err = a.iter().zip(b).fold(0f32, |m, (x, y)| m.max((x - y).abs()));
                assert!(err / scale < 1e-3, "eltérés {err} / {scale}");
            }
        }
    }
}

#[cfg(test)]
mod speed {
    use super::*;

    /// Time of each model on the GPU, and its size.
    #[test]
    #[ignore]
    fn nn_speed() {
        let gpu = Gpu::separate().unwrap();
        for (name, bytes) in [("detektor", tests::DET), ("archáló", tests::MESH)] {
            let m = Model::load(bytes).unwrap();
            let [h, w, c] = m.input_shape();
            let net = Net::new(gpu.clone(), &m).unwrap();
            let x = vec![0.5f32; h * w * c];
            for _ in 0..5 {
                net.run(&x).unwrap();
            }
            let t = std::time::Instant::now();
            for _ in 0..50 {
                net.run(&x).unwrap();
            }
            let ms = t.elapsed().as_secs_f64() * 1000.0 / 50.0;
            let acts: usize = m.tensors.iter().filter(|t| t.data.is_none() && t.alias.is_none()).map(|t| t.len()).sum();
            for (k, e) in ENTRIES.iter().enumerate() {
                let n = net.dispatches.iter().filter(|d| d.pipe == k).count();
                if n > 0 {
                    eprintln!("  {e}: {n}× {:.2} ms", net.time_kernel(k));
                }
            }
            eprintln!("  üres: {:.2} ms", net.time_kernel(99));
            if name == "archáló" {
                let mut e = net.time_one_group();
                eprintln!("  dispatchenként összesen {:.2} ms, egy munkacsoporttal {:.2} ms", e.iter().map(|x| x.1).sum::<f64>(), e.iter().map(|x| x.2).sum::<f64>());
                e.sort_by(|a, b| b.1.total_cmp(&a.1));
                for (k, full, one) in e.iter().take(15) {
                    let ds = &net.dispatches[*k];
                    eprintln!("    {:>3} {:<9} {:>6.3} ms (egy mcs. {:.3}) {:?} csoport {:?}", k, ENTRIES[ds.pipe], full, one, ds.shape, ds.groups);
                }
            }
            eprintln!("  próba: 1× {:.2} ms, 2× {:.2} ms, 4× {:.2} ms, egy munkacsoport {:.2} ms", net.time_probe(1, false), net.time_probe(2, false), net.time_probe(4, false), net.time_probe(1, true));
            let mut each = net.time_each();
            each.sort_by(|a, b| b.0.total_cmp(&a.0));
            for (ms, pipe, [hw, oc, k]) in each.iter().take(12) {
                eprintln!("    {ms:.3} ms {} {hw} px × {oc} csat. × {k} ({:.0} M)", ENTRIES[*pipe], (*hw as f64 * *oc as f64 * *k as f64) / 1e6);
            }
            eprintln!("{name}: {ms:.2} ms, {} dispatch, {:.0} M szorzás-összeadás, {:.1} MB aktiváció", net.dispatches.len(), m.macs() as f64 / 1e6, acts as f64 * 4.0 / 1e6);
        }
    }
}

#[cfg(test)]
mod load {
    use super::*;

    /// The face mesh 25 times a second for `FACE_LOAD_SECS` (default 30)
    /// seconds: a GPU load to run beside a recording.
    #[test]
    #[ignore]
    fn nn_load() {
        let secs: f64 = std::env::var("FACE_LOAD_SECS").ok().and_then(|s| s.parse().ok()).unwrap_or(30.0);
        let gpu = Gpu::separate().unwrap();
        let m = Model::load(tests::MESH).unwrap();
        let net = Net::new(gpu, &m).unwrap();
        let [h, w, c] = m.input_shape();
        let x = vec![0.5f32; h * w * c];
        let t = std::time::Instant::now();
        let (mut n, mut worst, mut sum) = (0, 0f64, 0f64);
        while t.elapsed().as_secs_f64() < secs {
            let s = std::time::Instant::now();
            net.run(&x).unwrap();
            let ms = s.elapsed().as_secs_f64() * 1000.0;
            (n, worst, sum) = (n + 1, worst.max(ms), sum + ms);
            std::thread::sleep(std::time::Duration::from_secs_f64((0.04 - ms / 1000.0).max(0.0)));
        }
        eprintln!("archáló {n}×, átlag {:.1} ms, legrosszabb {worst:.1} ms", sum / n as f64);
    }
}
