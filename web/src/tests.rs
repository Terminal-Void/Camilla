use super::*;
use std::f64::consts::TAU;

fn camera(seconds: usize, fps: usize, bpm: f64, rpm: f64) -> Monitor {
    let mut m = Monitor::new(2, false);
    for i in 0..=seconds * fps {
        let t = i as f64 / fps as f64;
        let cells = (0..4)
            .map(|k| {
                let a = TAU * bpm / 60.0 * (t - 0.01 * k as f64);
                let v = 1.6 * a.sin() + 0.5 * (2.0 * a).sin() + 0.6 * (TAU * rpm / 60.0 * t).sin();
                Cell {
                    rgb: [208.0 - 0.18 * v, 166.0 - 1.05 * v, 142.0 - 0.42 * v],
                    coverage: 1.0,
                }
            })
            .collect();
        m.history.push(Frame {
            time: t,
            motion: 0.0,
            cells,
        });
    }
    m
}

#[test]
fn demo_runs_through_both_extractors() {
    for chrom in [false, true] {
        let mut m = Monitor::new(8, chrom);
        m.demo(&[208, 166, 142, 255].repeat(64), 8);
        let s = m.analyze(&[vec![12], vec![33, 34]]);
        assert!((s.bpm.unwrap() - 72.0).abs() < 0.5);
        assert!((s.rpm.unwrap() - 15.0).abs() < 0.5);
        assert_eq!(s.channels[0].metrics.amplitude, s.cells[12].amplitude);
        assert!(s.channels[1].metrics.plv.unwrap() > 0.95);
        assert_eq!(s.channels[0].slow.len(), 750);
    }
}

#[test]
fn known_frequencies_and_phase() {
    for fps in [12, 20, 30] {
        let mut m = camera(25, fps, 81.0, 18.0);
        for chrom in [false, true] {
            m.chrom = chrom;
            let s = m.analyze(&[vec![0], vec![3]]);
            assert!((s.bpm.unwrap() - 81.0).abs() < 0.5);
            assert!((s.rpm.unwrap() - 18.0).abs() < 0.5);
            assert!((s.channels[0].metrics.lag.unwrap() + 20.0).abs() < 2.0);
            assert!((s.channels[1].metrics.lag.unwrap() - 20.0).abs() < 2.0);
        }
    }
}

#[test]
fn warmup_and_no_respiratory_modulation() {
    assert!(camera(7, 30, 72.0, 15.0).analyze(&[]).bpm.is_none());
    let s = camera(8, 30, 72.0, 15.0).analyze(&[vec![1]]);
    assert!(s.bpm.is_some() && s.rpm.is_none());
    assert!(s.channels[0].resp.is_empty());
    assert!(camera(20, 30, 72.0, 15.0).analyze(&[]).rpm.is_some());
    assert!(camera(25, 30, 72.0, 0.0).analyze(&[]).rpm.is_none());
}

#[test]
fn strong_heart_only_does_not_ring_into_respiration() {
    for bpm in [45.0, 56.0, 72.0, 120.0] {
        let mut m = Monitor::new(2, false);
        for i in 0..=750 {
            let time = i as f64 / 30.0;
            let green = 115.0 - 4.0 * (TAU * bpm / 60.0 * time).sin();
            let cell = Cell {
                rgb: [155.0, green, 60.0],
                coverage: 1.0,
            };
            m.history.push(Frame {
                time,
                motion: 0.0,
                cells: vec![cell; 4],
            });
        }
        let s = m.analyze(&[]);
        assert!((s.bpm.unwrap() - bpm).abs() < 0.5);
        assert!(s.rpm.is_none(), "{bpm} BPM produced {:?} RPM", s.rpm);
    }
}

#[test]
fn strict_leave_out_and_missing_values() {
    let mut m = camera(12, 30, 72.0, 0.0);
    let s = m.analyze(&[vec![0, 1, 2, 3]]);
    assert!(s.bpm.is_some());
    assert!(s.channels[0].metrics.lag.is_none());
    assert!(s.channels[0].metrics.plv.is_none());
    m.demo(&[208, 166, 142, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], 2);
    let s = m.analyze(&[vec![0]]);
    assert!(s.bpm.is_none() && s.cells[0].plv.is_none());
    assert!(s.channels[0].metrics.lag.is_none());
}

#[test]
fn no_signal_or_independent_noise() {
    let mut m = camera(10, 30, 0.0, 0.0);
    let s = m.analyze(&[]);
    assert!(s.snr.is_none() && s.bpm.is_none());
    let mut m = Monitor::new(8, false);
    let mut seed = 42_u32;
    for i in 0..=300 {
        let mut pixels = [208, 166, 142, 255].repeat(64);
        for pixel in pixels.chunks_exact_mut(4) {
            for v in &mut pixel[..3] {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                *v = *v - 3 + (seed >> 29) as u8;
            }
        }
        m.camera(i as f64 / 30.0, &pixels, 8, 0.0);
    }
    assert!(m.analyze(&[]).bpm.is_none());
}

#[test]
fn harmonic_and_search_edges() {
    for bpm in [45.0, 58.0, 150.0] {
        let wave: Vec<_> = (0..300)
            .map(|i| {
                let t = TAU * i as f64 / 30.0 * bpm / 60.0;
                t.sin() + 1.35 * (2.0 * t).sin()
            })
            .collect();
        let psd = Filters::new().spectrum(&wave);
        assert!((psd.peak(HEART, true).unwrap() * 60.0 - bpm).abs() < 0.5);
    }
}

#[test]
fn camera_timing_gates_and_reset() {
    assert!(camera(10, 10, 72.0, 0.0).analyze(&[]).bpm.is_none());
    let mut m = camera(12, 30, 72.0, 0.0);
    let pixels = [208, 166, 142, 255].repeat(4);
    assert!(!m.camera(12.0, &pixels, 2, 0.0));
    assert!(!m.camera(11.0, &pixels, 2, 0.0));
    assert!(m.camera(12.4, &pixels, 2, 0.0));
    let s = m.analyze(&[]);
    assert!(s.bpm.is_none());
    assert_eq!(s.seconds, 0.0);
    assert!(m.camera(14.0, &pixels, 2, 0.0));
    assert_eq!(m.history.span(), 0.0);
    m.clear();
    assert!(m.history.latest().is_none());
}

#[test]
fn movement_suppresses_readings_but_does_not_poison_the_next_window() {
    let mut m = camera(25, 30, 81.0, 18.0);
    let next = |m: &mut Monitor, motion: f64| {
        let last = m.history.latest().unwrap();
        m.history.push(Frame {
            time: last.time + 1.0 / 30.0,
            cells: last.cells.clone(),
            motion,
        })
    };
    for _ in 0..4 {
        next(&mut m, 0.5);
    }
    let s = m.analyze(&[vec![0]]);
    assert_eq!(s.status, "运动干扰较大");
    assert!(s.bpm.is_none() && s.rpm.is_none());
    assert!(s.channels[0].metrics.bpm.is_none());
    for _ in 0..32 {
        next(&mut m, 0.0);
    }
    assert!(m.analyze(&[]).bpm.is_some());
}

#[test]
fn pool_respects_each_frames_mask() {
    let mut m = Monitor::new(2, false);
    for i in 0..100 {
        let mut rgba = [100, 100, 100, 255].repeat(4);
        if i < 50 {
            rgba[..4].copy_from_slice(&[210, 200, 190, 0]);
        }
        assert!(m.camera(i as f64 / 30.0, &rgba, 2, 0.0));
    }
    let trace = m.history.trace(&[0, 1], CARDIAC);
    assert_eq!(trace, vec![[100.0; 3]; 100]);
    assert_eq!(m.history.trace(&[0], CARDIAC).len(), 50);
}
