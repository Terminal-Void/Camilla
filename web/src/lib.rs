mod sampling;
mod signal;
#[cfg(test)]
mod tests;

use rustfft::num_complex::Complex64;
use sampling::{Cell, FS, Frame, HISTORY, History, Rgb};
use serde::Serialize;
use signal::{AMPLITUDE, DISPLAY, Filters, HEART, phase};
use wasm_bindgen::prelude::*;

const CARDIAC: usize = 10;
const MIN_HEART: usize = 8;
const MIN_SLOW: usize = 20;
const MIN_FPS: usize = 12;

#[derive(Default, Serialize)]
struct Metrics {
    amplitude: Option<f64>,
    snr: Option<f64>,
    plv: Option<f64>,
    lag: Option<f64>,
    bpm: Option<f64>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pulse: Vec<f64>,
}

impl Metrics {
    fn coherent(&self) -> bool {
        self.amplitude.is_some_and(|v| AMPLITUDE.contains(&v))
            && self.plv.is_some_and(|v| v >= 0.50)
            && self.snr.is_some_and(|v| v >= -3.0)
    }
}

#[derive(Default, Serialize)]
struct Channel {
    metrics: Metrics,
    pulse: Vec<f64>,
    resp: Vec<f64>,
    slow: Vec<f64>,
}

#[derive(Default, Serialize)]
struct Snapshot {
    seconds: f64,
    fps: f64,
    status: &'static str,
    bpm: Option<f64>,
    rpm: Option<f64>,
    snr: Option<f64>,
    cells: Vec<Metrics>,
    channels: Vec<Channel>,
}

struct Region {
    metrics: Metrics,
    local_hz: Option<f64>,
    analytic: Vec<Complex64>,
    rms: f64,
    weight: f64,
}

// An independent majority must support the pooled candidate within one
// frequency resolution element. Only then refine it with the patch median.
fn spatial_peak(regions: &[Option<Region>], f0: f64, tolerance: f64) -> Option<f64> {
    let mut peaks: Vec<_> = regions
        .iter()
        .flatten()
        .filter_map(|r| r.local_hz)
        .collect();
    if peaks.len() < 2 {
        // A weak pulse may only be detectable after spatial averaging.
        return Some(f0);
    }
    let matching = peaks
        .iter()
        .filter(|&&hz| (hz - f0).abs() <= tolerance)
        .count();
    if matching * 2 <= peaks.len() {
        return None;
    }
    peaks.sort_unstable_by(f64::total_cmp);
    Some((peaks[(peaks.len() - 1) / 2] + peaks[peaks.len() / 2]) / 2.0)
}

impl Region {
    fn measure(filters: &mut Filters, rgb: &[Rgb], chrom: bool, f0: f64, coverage: f64) -> Self {
        let amplitude = filters.amplitude(rgb);
        let valid_amplitude = amplitude.filter(|v| AMPLITUDE.contains(v));
        let raw = filters.extract(rgb, chrom);
        let spectrum = filters.spectrum(&raw);
        let snr = amplitude.and_then(|_| spectrum.snr(f0));
        // Find each patch's peak independently, before filtering around the
        // global candidate. Narrow-band phase agreement alone can be misleading.
        let local_hz = valid_amplitude
            .and_then(|_| spectrum.peak(HEART, true))
            .filter(|&hz| spectrum.snr(hz) >= Some(0.0));
        let mut analytic = filters.analytic(&raw, ((f0 - 0.35).max(0.55), f0 + 0.35));
        let rms = (analytic.iter().map(|z| z.norm_sqr()).sum::<f64>() / analytic.len() as f64)
            .sqrt()
            .max(1e-6);
        for z in &mut analytic {
            *z /= rms;
        }
        let weight = valid_amplitude
            .and(snr)
            .filter(|_| local_hz.is_none_or(|hz| (hz - f0).abs() <= FS as f64 / raw.len() as f64))
            .map_or(0.0, |v| coverage * (v + 5.0).clamp(0.15, 16.0));
        Self {
            metrics: Metrics {
                snr,
                amplitude,
                ..Metrics::default()
            },
            local_hz,
            analytic,
            rms,
            weight,
        }
    }

    fn compare(&mut self, reference: &[Complex64], f0: f64) {
        if let Some((plv, lag)) = phase(&self.analytic, reference, f0) {
            self.metrics.plv = Some(plv);
            if self.metrics.coherent() && self.metrics.snr >= Some(-2.5) {
                self.metrics.lag = Some(lag);
            }
        }
    }
}

// Sum normalized analytic signals once and subtract the complete selected
// region before comparing phases. A single cell cannot validate itself.
struct Reference {
    sum: Vec<Complex64>,
    weight: f64,
}

impl Reference {
    fn new(cells: &[Option<Region>], n: usize) -> Self {
        let mut sum = vec![Complex64::default(); n];
        let mut weight = 0.0;
        for cell in cells.iter().flatten() {
            weight += cell.weight;
            for (total, z) in sum.iter_mut().zip(&cell.analytic) {
                *total += z * cell.weight;
            }
        }
        Self { sum, weight }
    }

    fn excluding(&self, cells: &[Option<Region>], indices: &[usize]) -> Option<Vec<Complex64>> {
        let mut remaining = self.weight;
        let mut reference = self.sum.clone();
        for &idx in indices {
            if let Some(cell) = &cells[idx] {
                remaining -= cell.weight;
                for (total, z) in reference.iter_mut().zip(&cell.analytic) {
                    *total -= z * cell.weight;
                }
            }
        }
        (remaining > 0.08 * self.weight).then_some(reference)
    }
}

#[wasm_bindgen]
pub struct Monitor {
    side: usize,
    chrom: bool,
    history: History,
    filters: Filters,
    base: Vec<Cell>,
    index: usize,
    previous: Option<(f64, f64)>,
}

#[wasm_bindgen]
impl Monitor {
    #[wasm_bindgen(constructor)]
    pub fn new(side: usize, chrom: bool) -> Self {
        Self {
            side: side.clamp(2, 16),
            chrom,
            history: History::default(),
            filters: Filters::new(),
            base: vec![],
            index: 0,
            previous: None,
        }
    }

    pub fn clear(&mut self) {
        self.history = History::default();
        self.previous = None;
    }

    pub fn camera(&mut self, time: f64, rgba: &[u8], width: usize, motion: f64) -> bool {
        let cells = sampling::sample(rgba, width, self.side);
        self.history.push(Frame {
            time,
            motion,
            cells,
        })
    }

    pub fn demo(&mut self, rgba: &[u8], width: usize) {
        self.clear();
        self.base = sampling::sample(rgba, width, self.side);
        self.index = 0;
        self.advance(HISTORY * FS + 1);
    }

    pub fn advance(&mut self, count: usize) {
        for _ in 0..count {
            self.history
                .push(sampling::phantom(&self.base, self.side, self.index));
            self.index += 1;
        }
    }

    pub fn snapshot(&mut self, selection: &str) -> String {
        let mut groups = serde_json::from_str::<Vec<Vec<usize>>>(selection).unwrap_or_default();
        groups.truncate(4);
        for group in &mut groups {
            group.retain(|&i| i < self.side * self.side);
            group.sort_unstable();
            group.dedup();
        }
        serde_json::to_string(&self.analyze(&groups)).unwrap()
    }
}

impl Monitor {
    fn analyze(&mut self, groups: &[Vec<usize>]) -> Snapshot {
        let history = &self.history;
        let (fps, motion) = history.quality(CARDIAC as f64);
        let all: Vec<_> = (0..self.side * self.side).collect();
        let full = history.trace(&all, HISTORY);
        // Count only contiguous samples since the last gap, including for the UI.
        let seconds = (full.len().saturating_sub(1) as f64 / FS as f64).min(history.span());
        let mut result = Snapshot {
            seconds,
            fps,
            ..Snapshot::default()
        };
        let rgb = &full[full.len().saturating_sub(CARDIAC * FS)..];
        let filters = &mut self.filters;
        let slow_ready = full.len() > MIN_SLOW * FS;
        let mut frequency = None;
        result.status = if seconds + 1e-8 < MIN_HEART as f64 {
            "正在采集心搏信号"
        } else if fps < MIN_FPS as f64 {
            "采样帧率偏低"
        } else if motion > 0.045 {
            "运动干扰较大"
        } else if let Some(amplitude) = filters.amplitude(rgb).filter(|v| AMPLITUDE.contains(v)) {
            let raw = filters.extract(rgb, self.chrom);
            let spectrum = filters.spectrum(&raw);
            frequency = spectrum
                .peak(HEART, true)
                .filter(|&f| filters.colour_supports_pulse(rgb, f, amplitude));
            result.snr = frequency.and_then(|f| spectrum.snr(f));
            if frequency.is_none() {
                "心搏节律不明确"
            } else if result.snr.is_none_or(|v| v < 0.0) {
                "心搏信噪比较低"
            } else {
                ""
            }
        } else {
            "绿光调制幅度异常"
        };

        let mut regions = Vec::new();
        let mut pulse_scale = 1.0;
        if let Some(f0) = frequency {
            for &i in &all {
                let cell_rgb = history.trace(&[i], CARDIAC);
                let region = (cell_rgb.len() == rgb.len()).then(|| {
                    let coverage = history.latest().unwrap().cells[i].coverage;
                    Region::measure(filters, &cell_rgb, self.chrom, f0, coverage)
                });
                regions.push(region);
            }
        }
        let reference = Reference::new(&regions, rgb.len());
        if let Some(f0) = frequency {
            for &i in &all {
                if let Some(region) = &regions[i]
                    && region.weight > 0.0
                    && let Some(other) = reference.excluding(&regions, &[i])
                {
                    regions[i].as_mut().unwrap().compare(&other, f0);
                }
            }
            let visible = regions.iter().flatten().count();
            let mut levels: Vec<_> = regions
                .iter()
                .flatten()
                .filter(|r| r.metrics.coherent())
                .map(|r| r.rms)
                .collect();
            let coherent = levels.len();
            if result.status.is_empty() {
                if coherent < 2 || (coherent as f64) < 0.18 * visible as f64 {
                    result.status = "空间一致性不足";
                } else if let Some(hz) = spatial_peak(&regions, f0, FS as f64 / rgb.len() as f64) {
                    // A single noisy cell should not set the entire map's contrast.
                    levels.sort_unstable_by(f64::total_cmp);
                    pulse_scale = levels[(coherent - 1) * 9 / 10];
                    let now = history.latest().unwrap().time;
                    let bpm = hz * 60.0;
                    // Time-based smoothing keeps redraws and exports from moving the rate.
                    let value = match self.previous {
                        Some((t, last)) => bpm + (last - bpm) * (t - now).exp(),
                        None => bpm,
                    };
                    self.previous = Some((now, value));
                    result.bpm = Some(value);
                } else {
                    result.status = "分区心搏节律不一致";
                }
            }
        }
        if result.bpm.is_none() {
            self.previous = None;
        }
        let respiration_hz = if slow_ready && result.bpm.is_some() {
            frequency.and_then(|f| filters.respiration_hz(&full, f))
        } else {
            None
        };
        result.rpm = respiration_hz.map(|f| 60.0 * f);

        for indices in groups {
            let mut ch = Channel::default();
            let rgb_ch = history.trace(indices, HISTORY);
            let raw_ch = filters.extract(&rgb_ch, self.chrom);
            if !raw_ch.is_empty() {
                ch.pulse = filters.wave(&raw_ch, DISPLAY);
            }
            if rgb_ch.len() > MIN_SLOW * FS {
                (ch.resp, ch.slow) = filters.slow_bands(&rgb_ch, respiration_hz);
            }
            if let Some(f0) = frequency
                && rgb_ch.len() >= rgb.len()
            {
                let recent = &rgb_ch[rgb_ch.len() - rgb.len()..];
                let mut region = Region::measure(filters, recent, self.chrom, f0, 1.0);
                if result.bpm.is_some()
                    && region.weight > 0.0
                    && let Some(other) = reference.excluding(&regions, indices)
                {
                    region.compare(&other, f0);
                    if region.metrics.coherent() {
                        region.metrics.bpm = region.local_hz.map(|hz| hz * 60.0);
                    }
                }
                ch.metrics = region.metrics;
            }
            result.channels.push(ch);
        }
        for region in regions {
            let Some(mut region) = region else {
                result.cells.push(Metrics::default());
                continue;
            };
            if result.bpm.is_some() && region.metrics.coherent() {
                // Undo the per-cell normalization used for phase comparison.
                // The map plays the last second on a shared scale across cells.
                let start = region.analytic.len() - 1 - FS;
                region.metrics.pulse = region.analytic[start..]
                    .iter()
                    .map(|z| z.re * region.rms / pulse_scale)
                    .collect();
            } else {
                region.metrics.lag = None;
            }
            result.cells.push(region.metrics);
        }
        result
    }
}
