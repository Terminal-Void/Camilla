use crate::{CARDIAC, MIN_FPS};
use std::collections::VecDeque;
use std::f64::consts::TAU;

pub const FS: usize = 30;
pub const HISTORY: usize = 25;
pub const MAX_GAP: f64 = 0.25;
pub type Rgb = [f64; 3];

#[derive(Clone, Copy, Default)]
pub struct Cell {
    pub rgb: Rgb,
    pub coverage: f64,
}

// The canvas alpha channel carries the anatomical mask, including its soft edges.
pub fn sample(rgba: &[u8], width: usize, side: usize) -> Vec<Cell> {
    let mut cells = vec![Cell::default(); side * side];
    if width < side || width > rgba.len() / 4 || !rgba.len().is_multiple_of(4 * width) {
        return cells;
    }
    let height = rgba.len() / (4 * width);
    if height < side {
        return cells;
    }
    let mut area = vec![0; cells.len()];
    for (i, pixel) in rgba.chunks_exact(4).enumerate() {
        let idx = (i / width * side / height) * side + i % width * side / width;
        area[idx] += 1;
        let brightness = (pixel[0] as u16 + 2 * pixel[1] as u16 + pixel[2] as u16) / 4;
        if !(22..=246).contains(&brightness) {
            continue;
        }
        let weight = pixel[3] as f64 / 255.0;
        let cell = &mut cells[idx];
        cell.coverage += weight;
        for (sum, &v) in cell.rgb.iter_mut().zip(pixel) {
            *sum += weight * v as f64;
        }
    }
    for (cell, n) in cells.iter_mut().zip(area) {
        if cell.coverage >= 0.25 * n as f64 {
            cell.rgb = cell.rgb.map(|v| v / cell.coverage);
            cell.coverage /= n as f64;
        } else {
            *cell = Cell::default();
        }
    }
    cells
}

pub struct Frame {
    pub time: f64,
    pub motion: f64,
    pub cells: Vec<Cell>,
}

impl Frame {
    fn pool(&self, indices: &[usize]) -> Option<Rgb> {
        let mut sum = [0.0; 3];
        let mut weight = 0.0;
        for &i in indices {
            let cell = &self.cells[i];
            weight += cell.coverage;
            for (v, value) in sum.iter_mut().zip(cell.rgb) {
                *v += cell.coverage * value;
            }
        }
        (weight > 0.0).then(|| sum.map(|v| v / weight))
    }
}

#[derive(Default)]
pub struct History(VecDeque<Frame>);

impl History {
    pub fn push(&mut self, frame: Frame) -> bool {
        if !frame.time.is_finite() || !frame.cells.iter().any(|c| c.coverage > 0.0) {
            return false;
        }
        if let Some(last) = self.0.back() {
            let dt = frame.time - last.time;
            if dt <= 0.0 {
                return false;
            }
            if dt > MAX_GAP + 1e-8 {
                self.0.clear();
            }
        }
        // Keep one predecessor for interpolation across the left boundary.
        while self.0.len() > 1 && self.0[1].time <= frame.time - HISTORY as f64 {
            self.0.pop_front();
        }
        self.0.push_back(frame);
        true
    }

    pub fn latest(&self) -> Option<&Frame> {
        self.0.back()
    }

    pub fn span(&self) -> f64 {
        match (self.0.front(), self.0.back()) {
            (Some(a), Some(b)) => (b.time - a.time).min(HISTORY as f64),
            _ => 0.0,
        }
    }

    pub fn quality(&self, seconds: f64) -> (f64, f64) {
        let Some(last) = self.latest() else {
            return (0.0, 0.0);
        };
        let mut start = last.time;
        let mut intervals = 0;
        let mut motion = 0.0;
        let mut count = 0;
        for frame in self.0.iter().rev() {
            if last.time - frame.time <= 1.0 {
                motion += frame.motion;
                count += 1;
            }
            if start > frame.time {
                intervals += 1;
                start = frame.time;
            }
            if last.time - start >= seconds - 1e-8 {
                break;
            }
        }
        let fps = intervals as f64 / (last.time - start).max(1e-8);
        // Millisecond timestamp jitter should not toggle the gate at 12 fps.
        ((fps * 10.0).round() / 10.0, motion / count as f64)
    }

    // Pool only visible cells in each source frame. Bridge brief mask dropouts, never
    // substitute background RGB or extrapolate an old trace into a missing region.
    pub fn trace(&self, indices: &[usize], seconds: usize) -> Vec<Rgb> {
        let Some(last) = self.latest() else {
            return vec![];
        };
        let Some(rgb) = last.pool(indices) else {
            return vec![];
        };
        let n = ((self.span() * FS as f64 + 1e-7).floor() as usize + 1).min(seconds * FS);
        // 360 Hz is a common multiple of 60, 90 and 120 fps. A fixed
        // interpolation grid also keeps the filter stable at fractional rates.
        let span = last.time - self.0[0].time;
        let fps = (self.0.len() - 1) as f64 / span.max(1e-8);
        let step = if fps > FS as f64 + 0.5 { 12 } else { 1 };
        let rate = (step * FS) as f64;
        let n = n.saturating_sub(1) * step + 1;
        let mut trace = Vec::with_capacity(n);
        let mut right = (last.time, rgb);
        let mut intervals = 0;
        for frame in self.0.iter().rev().skip(1) {
            let Some(left) = frame.pool(indices) else {
                continue;
            };
            let gap = right.0 - frame.time;
            if gap > MAX_GAP + 1e-8 {
                break;
            }
            if trace.len() < CARDIAC * FS * step {
                intervals += 1;
            }
            while trace.len() < n {
                let t = last.time - trace.len() as f64 / rate;
                if t < frame.time - 1e-8 {
                    break;
                }
                let a = ((t - frame.time) / gap).clamp(0.0, 1.0);
                trace.push(std::array::from_fn(|k| {
                    left[k] + a * (right.1[k] - left[k])
                }));
            }
            if trace.len() == n {
                break;
            }
            right = (frame.time, left);
        }
        // Interpolated samples do not count towards the local frame rate.
        let samples = trace.len().div_ceil(step).min(CARDIAC * FS);
        if indices.len() < last.cells.len() && intervals * FS < samples.saturating_sub(1) * MIN_FPS
        {
            return vec![];
        }
        if step > 1 {
            trace = downsample(&trace, step);
        }
        trace.reverse();
        trace
    }
}

// A triangular low-pass filter puts zeros at multiples of 30 Hz. Align
// output samples to the latest frame and keep equal weights on both sides.
fn downsample(trace: &[Rgb], step: usize) -> Vec<Rgb> {
    let mut out = Vec::with_capacity(trace.len().div_ceil(step));
    for i in (0..trace.len()).step_by(step) {
        let mut sum = trace[i];
        let mut weight = 1.0;
        let radius = (step - 1).min(i).min(trace.len() - 1 - i);
        for d in 1..=radius {
            let w = 1.0 - d as f64 / step as f64;
            for (k, v) in sum.iter_mut().enumerate() {
                *v += w * (trace[i - d][k] + trace[i + d][k]);
            }
            weight += 2.0 * w;
        }
        out.push(sum.map(|v| v / weight));
    }
    out
}

// Modulate the masked portrait's measured RGB means. This is equivalent to
// applying the same additive optical change to every valid pixel of a cell.
pub fn phantom(base: &[Cell], side: usize, index: usize) -> Frame {
    let time = index as f64 / FS as f64;
    let resp = (TAU * 0.25 * time).sin();
    let slow = (TAU * 0.1 * time).sin();
    // Vary only the left cheek's pulse amplitude, leaving the right as a control.
    let modulation = 0.35 * (TAU * time / 20.0).sin();
    let cells = base
        .iter()
        .enumerate()
        .map(|(i, &cell)| {
            let x = (2 * (i % side) + 1) as f64 / side as f64 - 1.0;
            let y = (2 * (i / side) + 1) as f64 / side as f64 - 1.0;
            let spot = |cx: f64, cy: f64, rx: f64, ry: f64| {
                (-((x - cx) / rx).powi(2) - ((y - cy) / ry).powi(2)).exp()
            };
            let nose = spot(0.0, 0.18, 0.19, 0.18);
            let left_cheek = spot(-0.52, 0.18, 0.32, 0.25);
            let amp = 0.35
                + 0.85 * spot(0.0, -0.62, 0.56, 0.25)
                + 0.75 * (left_cheek + spot(0.52, 0.18, 0.32, 0.25))
                + 0.45 * nose;
            let lag = 0.15 * y + 0.16 * x.hypot(y) + 0.18 * nose;
            let angle = TAU * 1.2 * time + 0.1 * resp - lag;
            let pulse =
                (1.0 + left_cheek * modulation) * (angle.sin() + 0.32 * (2.0 * angle + 0.45).sin());
            let volume = amp * (1.85 * pulse + 0.55 * resp)
                + 0.7 * (0.3 + 0.9 * nose + 0.4 * x.hypot(y)) * slow;
            let mut rgb = cell.rgb;
            for (k, gain) in [0.18, 1.05, 0.42].iter().enumerate() {
                let seed = (index * 673 + i * 17 + k) as f64;
                let noise = (seed.sin() * 43758.5453).fract() * 0.08;
                rgb[k] += noise - gain * volume;
            }
            Cell { rgb, ..cell }
        })
        .collect();
    Frame {
        time,
        cells,
        motion: 0.0,
    }
}
