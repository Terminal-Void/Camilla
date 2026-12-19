use crate::sampling::{FS, Rgb};
use rustfft::{FftPlanner, num_complex::Complex64};
use std::f64::consts::TAU;

pub const HEART: (f64, f64) = (0.75, 2.50);
pub const DISPLAY: (f64, f64) = (0.70, 3.20);
pub const RESP: (f64, f64) = (0.15, 0.45);
pub const SLOW: (f64, f64) = (0.05, 0.15);
const NFFT: usize = 2048;
const DF: f64 = FS as f64 / NFFT as f64;
const PEAK_TO_PEAK_PERMILLE: f64 = 2.0 * std::f64::consts::SQRT_2 * 1000.0;
const MIN_AMPLITUDE: f64 = 0.25;
const WIN: usize = FS * 16 / 10;
pub const AMPLITUDE: std::ops::RangeInclusive<f64> = MIN_AMPLITUDE..=80.0;

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

fn stddev(x: &[f64]) -> f64 {
    let avg = mean(x);
    (x.iter().map(|v| (v - avg).powi(2)).sum::<f64>() / x.len() as f64).sqrt()
}

// Plane orthogonal to skin (POS) or chrominance difference (CHROM).
// Centering normalized RGB first also removes the window's DC component.
fn project(rgb: &[Rgb], chrom: bool, out: &mut [f64], axes: &mut [[f64; 2]]) {
    let mut dc = [0.0_f64; 3];
    for pixel in rgb {
        for (sum, value) in dc.iter_mut().zip(pixel) {
            *sum += value;
        }
    }
    let scale = dc.map(|v| rgb.len() as f64 / v.max(rgb.len() as f64));
    let (mut xx, mut yy) = (0.0, 0.0);
    for (pixel, axis) in rgb.iter().zip(axes.iter_mut()) {
        let [r, g, b] = std::array::from_fn(|k| pixel[k] * scale[k] - 1.0);
        *axis = if chrom {
            [3.0 * r - 2.0 * g, 1.5 * r + g - 1.5 * b]
        } else {
            [b - g, g + b - 2.0 * r]
        };
        xx += axis[0].powi(2);
        yy += axis[1].powi(2);
    }
    // A floor keeps identical axes cancelling exactly under uniform illumination.
    let alpha = xx.sqrt() / yy.sqrt().max(1e-7 * (rgb.len() as f64).sqrt());
    for (v, [x, y]) in out.iter_mut().zip(axes.iter()) {
        *v += (x - alpha * y) * 1000.0;
    }
}

fn project_windows(rgb: &[Rgb], chrom: bool) -> Vec<f64> {
    let mut out = vec![0.0; rgb.len()];
    let mut axes = [[0.0; 2]; WIN];
    for (start, window) in rgb.windows(WIN).enumerate() {
        project(window, chrom, &mut out[start..start + WIN], &mut axes);
    }
    let windows = rgb.len() - WIN + 1;
    for (i, v) in out.iter_mut().enumerate() {
        *v /= WIN.min(windows).min(i + 1).min(rgb.len() - i) as f64;
    }
    out
}

fn slow_projection(rgb: &[Rgb]) -> Vec<f64> {
    let mut slow = vec![0.0; rgb.len()];
    project(rgb, false, &mut slow, &mut vec![[0.0; 2]; rgb.len()]);
    slow
}

fn detrend(x: &[f64]) -> Vec<f64> {
    let center = (x.len() - 1) as f64 / 2.0;
    let avg = mean(x);
    let mut cov = 0.0;
    let mut var = 0.0;
    for (i, value) in x.iter().enumerate() {
        let t = i as f64 - center;
        cov += t * (value - avg);
        var += t * t;
    }
    x.iter()
        .enumerate()
        .map(|(i, v)| v - avg - cov / var * (i as f64 - center))
        .collect()
}

pub struct Filters(FftPlanner<f64>);

impl Filters {
    pub fn new() -> Self {
        Self(FftPlanner::new())
    }

    pub fn extract(&mut self, rgb: &[Rgb], chrom: bool) -> Vec<f64> {
        if rgb.len() < WIN {
            return vec![];
        }
        if !chrom {
            return project_windows(rgb, false);
        }
        // Band-limit before computing CHROM's adaptive axis ratio. Filter
        // each colour once over the whole trace to avoid short-window edges.
        let mut filtered = rgb.to_vec();
        for k in 0..3 {
            let channel: Vec<_> = rgb.iter().map(|pixel| pixel[k]).collect();
            let dc = mean(&channel);
            for (pixel, ac) in filtered.iter_mut().zip(self.wave(&channel, (0.70, 5.20))) {
                pixel[k] = dc + ac;
            }
        }
        project_windows(&filtered, true)
    }

    fn transform(&mut self, x: &[f64], n: usize, hann: bool) -> Vec<Complex64> {
        let mut z = vec![Complex64::default(); n];
        for (i, value) in detrend(x).into_iter().enumerate() {
            let w = if hann {
                0.5 - 0.5 * (TAU * i as f64 / (x.len() - 1) as f64).cos()
            } else {
                1.0
            };
            z[i].re = value * w;
        }
        self.0.plan_fft_forward(n).process(&mut z);
        z
    }

    // A real, even band response produces zero phase shift. Doubling only
    // positive frequencies gives the analytic signal for Hilbert phase.
    pub fn analytic(&mut self, x: &[f64], (lo, hi): (f64, f64)) -> Vec<Complex64> {
        let n = (2 * x.len()).next_power_of_two();
        let mut z = self.transform(x, n, false);
        z[0] = Complex64::default();
        z[n / 2..].fill(Complex64::default());
        for (i, bin) in z.iter_mut().enumerate().take(n / 2).skip(1) {
            let f = i as f64 * FS as f64 / n as f64;
            let ratio = (f * f - lo * hi) / ((hi - lo) * f);
            let order = if hi < 0.5 { 4 } else { 6 };
            *bin *= 2.0 / (n as f64 * (1.0 + ratio.powi(order)));
        }
        self.0.plan_fft_inverse(n).process(&mut z);
        z.truncate(x.len());
        z
    }

    pub fn wave(&mut self, x: &[f64], band: (f64, f64)) -> Vec<f64> {
        self.analytic(x, band).into_iter().map(|v| v.re).collect()
    }

    pub fn amplitude(&mut self, rgb: &[Rgb]) -> Option<f64> {
        let green: Vec<_> = rgb.iter().map(|p| p[1]).collect();
        let scale = PEAK_TO_PEAK_PERMILLE / mean(&green).max(1.0);
        // Reject frozen regions even if earlier frames contained a pulse.
        let recent = &green[green.len() - 2 * FS..];
        (stddev(recent) * scale >= MIN_AMPLITUDE)
            .then(|| scale * stddev(&self.wave(&green, DISPLAY)))
    }

    pub fn colour_supports_pulse(&mut self, rgb: &[Rgb], f0: f64, amplitude: f64) -> bool {
        // Check the fundamental before projection. Quantized exposure changes
        // can leave a highly periodic residual even when all RGB gains match.
        let bin = (f0 / DF).round() as usize;
        let [r, g, b] = [0, 1, 2].map(|k| {
            let samples: Vec<_> = rgb.iter().map(|p| p[k]).collect();
            self.transform(&samples, NFFT, true)[bin] / mean(&samples).max(1.0)
        });
        let power = r.norm_sqr() + g.norm_sqr() + b.norm_sqr();
        let common = (r + g + b).norm_sqr() / 3.0;
        let hann_sum = (rgb.len() - 1) as f64 / 2.0;
        let green_amplitude = 4000.0 * g.norm() / hann_sum;
        green_amplitude >= MIN_AMPLITUDE.max(0.1 * amplitude) && power - common >= 0.04 * power
    }

    pub fn spectrum(&mut self, x: &[f64]) -> Spectrum {
        let bins = self.transform(x, NFFT, true);
        Spectrum(bins[..=NFFT / 2].iter().map(|v| v.norm_sqr()).collect())
    }

    pub fn respiration_hz(&mut self, rgb: &[Rgb], heart_hz: f64) -> Option<f64> {
        let slow = slow_projection(rgb);
        let frequency = self.spectrum(&slow).resp_peak(slow.len())?;
        // An old rhythm can dominate the Hann window after breathing changes.
        let recent = &slow[slow.len() - 15 * FS..];
        let current = self.spectrum(recent).resp_peak(recent.len())?;
        if (current - frequency).abs() > FS as f64 / slow.len() as f64 {
            return None;
        }

        // Compare relative RGB changes at each frequency, allowing a phase
        // offset between rhythms. Reject colour changes unlike the pulse.
        let mut cross = Complex64::default();
        let (mut pulse_power, mut resp_power) = (0.0, 0.0);
        for k in 0..3 {
            let samples: Vec<_> = rgb.iter().map(|p| p[k]).collect();
            let dc = mean(&samples).max(1.0);
            let bins = self.transform(&samples, NFFT, true);
            let pulse = bins[(heart_hz / DF).round() as usize] / dc;
            let resp = bins[(frequency / DF).round() as usize] / dc;
            cross += pulse * resp.conj();
            pulse_power += pulse.norm_sqr();
            resp_power += resp.norm_sqr();
        }
        (cross.norm_sqr() > 0.90 * pulse_power * resp_power).then_some(frequency)
    }

    pub fn slow_bands(&mut self, rgb: &[Rgb], respiration_hz: Option<f64>) -> (Vec<f64>, Vec<f64>) {
        let slow = slow_projection(rgb);
        let mut resp = Vec::new();
        if let Some(global) = respiration_hz
            && let Some(local) = self.spectrum(&slow).resp_peak(slow.len())
            && (local - global).abs() <= FS as f64 / slow.len() as f64
        {
            resp = self.wave(&slow, RESP);
        }
        (resp, self.wave(&slow, SLOW))
    }
}

pub struct Spectrum(Vec<f64>);

impl Spectrum {
    fn resp_peak(&self, samples: usize) -> Option<f64> {
        let f = self.peak(RESP, false)?;
        let width = FS as f64 / samples as f64;
        let band = ((f - width).max(RESP.0), (f + width).min(RESP.1));
        let peak = self.band_rms(band, samples);
        let total = self.band_rms(RESP, samples);
        // Require the peak itself to clear the amplitude floor and contain
        // most of the respiratory-band power. These thresholds are heuristic.
        (peak >= 1.0 && peak * peak >= 0.60 * total * total).then_some(f)
    }

    fn band_rms(&self, (lo, hi): (f64, f64), samples: usize) -> f64 {
        // Parseval's identity for a one-sided spectrum with a symmetric Hann window.
        let window_energy = 3.0 * (samples - 1) as f64 / 8.0;
        let bins = (lo / DF).ceil() as usize..=(hi / DF).floor() as usize;
        let power: f64 = self.0[bins].iter().sum();
        (2.0 * power / (NFFT as f64 * window_energy)).sqrt()
    }

    pub fn peak(&self, (lo, hi): (f64, f64), harmonic: bool) -> Option<f64> {
        let p = &self.0;
        let mut best = None;
        let mut max_score = 0.0;
        let range = (lo / DF).round() as usize..=(hi / DF).round() as usize;
        // Compare against the wider spectrum so a sidelobe of a strong
        // out-of-band rhythm cannot win just by being inside the search band.
        let strongest = p[(RESP.0 / DF).round() as usize..=(5.20 / DF).round() as usize]
            .iter()
            .copied()
            .fold(0.0, f64::max);
        for i in range {
            if p[i] < 1e-10 || p[i] < p[i - 1] || p[i] < p[i + 1] {
                continue;
            }
            let mut score = p[i];
            if harmonic {
                // Require energy at the fundamental itself. A lone 3 Hz
                // component must not generate a fictional 90 BPM reading.
                if p[i] < 0.1 * strongest {
                    continue;
                }
                score += p[2 * i];
            }
            if score > max_score {
                max_score = score;
                best = Some(i);
            }
        }
        let i = best?;
        if harmonic {
            let mut candidates = (HEART.0 / DF).round() as usize..=(HEART.1 / DF).round() as usize;
            let competing = candidates.any(|j| {
                j.abs_diff(i) as f64 * DF > 0.15
                    && j.abs_diff(2 * i) as f64 * DF > 0.16
                    && p[j] > 0.8 * max_score
            });
            if competing {
                return None;
            }
        }
        let [a, b, c] = [p[i - 1], p[i], p[i + 1]].map(|v| v.max(1e-12).ln());
        let offset = 0.5 * (a - c) / (a - 2.0 * b + c).min(-1e-12);
        Some(((i as f64 + offset.clamp(-0.5, 0.5)) * DF).clamp(lo, hi))
    }

    pub fn snr(&self, f0: f64) -> Option<f64> {
        let (mut signal, mut noise) = (0.0, 0.0_f64);
        for (i, power) in self.0.iter().enumerate() {
            let f = i as f64 * DF;
            if !(0.65..=3.20).contains(&f) {
                continue;
            }
            if (f - f0).abs() <= 0.15 || (f - 2.0 * f0).abs() <= 0.16 {
                signal += power;
            } else {
                noise += power;
            }
        }
        (signal > 1e-10).then(|| 10.0 * (signal / noise.max(1e-12)).log10())
    }
}

pub fn phase(z: &[Complex64], reference: &[Complex64], f0: f64) -> Option<(f64, f64)> {
    let trim = z.len() / 10;
    let mut sum = Complex64::default();
    let mut n = 0;
    for i in trim..z.len() - trim {
        let cross = z[i] * reference[i].conj();
        if cross.norm() > 1e-10 {
            sum += cross / cross.norm();
            n += 1;
        }
    }
    (n > z.len() / 2).then(|| (sum.norm() / n as f64, -1000.0 * sum.arg() / (TAU * f0)))
}
