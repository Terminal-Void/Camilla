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
fn pulse_map_tracks_local_samples_on_one_scale() {
    let mut m = Monitor::new(2, false);
    let push = |m: &mut Monitor, i: usize| {
        let time = i as f64 / FS as f64;
        let pulse = (TAU * 1.2 * time).sin();
        let cells = [1.0, 0.5, 1.0, 0.0]
            .map(|gain| Cell {
                rgb: [208.0, 166.0 - gain * pulse, 142.0],
                coverage: 1.0,
            })
            .to_vec();
        m.history.push(Frame {
            time,
            motion: 0.0,
            cells,
        });
    };
    for i in 0..=10 * FS {
        push(&mut m, i);
    }
    let s = m.analyze(&[]);
    let wave = &s.cells[0].pulse;
    assert_eq!(wave.len(), FS + 1);
    assert!(wave[0] < -0.6 && wave[12] > 0.6);
    assert!((s.cells[1].pulse[0] / wave[0] - 0.5).abs() < 0.01);
    assert!(s.cells[3].pulse.is_empty());

    for i in 1..=7 {
        push(&mut m, 10 * FS + i);
    }
    let next = m.analyze(&[]);
    assert!((next.cells[0].pulse[0] - wave[7]).abs() < 0.1);
}

#[test]
fn demo_modulates_the_left_cheek_without_changing_the_rate() {
    let mut m = Monitor::new(8, false);
    m.demo(&[208, 166, 142, 255].repeat(64), 8);
    m.advance(5 * FS);
    let high = m.analyze(&[]);
    m.advance(10 * FS);
    let low = m.analyze(&[]);
    for s in [&high, &low] {
        assert!((s.bpm.unwrap() - 72.0).abs() < 0.5);
        assert!((s.rpm.unwrap() - 15.0).abs() < 0.5);
    }
    let change = |i: usize| high.cells[i].amplitude.unwrap() / low.cells[i].amplitude.unwrap();
    assert!(change(33) > 1.3);
    assert!((change(38) - 1.0).abs() < 0.05);
}

#[test]
fn known_frequencies_and_phase() {
    for fps in [12, 20, 30, 60] {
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
    let s = camera(25, 30, 72.0, 0.0).analyze(&[vec![0]]);
    assert!(s.rpm.is_none() && s.channels[0].resp.is_empty());
    assert!(!s.channels[0].slow.is_empty());
}

#[test]
fn respiration_rejects_colour_interference_competing_peaks_and_faded_rhythm() {
    for case in ["green", "two_peaks", "ended"] {
        let mut m = Monitor::new(2, false);
        for i in 0..=750 {
            let time = i as f64 / 30.0;
            let pulse = 1.6 * (TAU * 1.2 * time).sin();
            let (base, light) = match case {
                "green" => (0.0, 0.55 * (TAU * 0.30 * time).sin()),
                "two_peaks" => (
                    0.5 * ((TAU * 0.20 * time).sin() + (TAU * 0.35 * time).sin()),
                    0.0,
                ),
                _ => (
                    if time < 15.0 {
                        0.6 * (TAU * 0.25 * time).sin()
                    } else {
                        0.0
                    },
                    0.0,
                ),
            };
            let v = pulse + base;
            let cell = Cell {
                rgb: [208.0 - 0.18 * v, 166.0 - 1.05 * v + light, 142.0 - 0.42 * v],
                coverage: 1.0,
            };
            m.history.push(Frame {
                time,
                motion: 0.0,
                cells: vec![cell; 4],
            });
        }
        let s = m.analyze(&[vec![0]]);
        assert!((s.bpm.unwrap() - 72.0).abs() < 0.5);
        assert!(s.rpm.is_none(), "{case} gave {:?} RPM", s.rpm);
        assert!(s.channels[0].resp.is_empty());
    }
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
    assert!(s.cells.iter().all(|cell| cell.pulse.is_empty()));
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
    let s = m.analyze(&[]);
    assert!(s.bpm.is_none());
    assert!(s.cells.iter().all(|cell| cell.pulse.is_empty()));
}

#[test]
fn harmonic_and_search_edges() {
    for bpm in [45.0, 58.0, 72.0, 150.0] {
        let wave: Vec<_> = (0..300)
            .map(|i| {
                let t = TAU * i as f64 / 30.0 * bpm / 60.0;
                t.sin() + 2.0 * (2.0 * t).sin()
            })
            .collect();
        let psd = Filters::new().spectrum(&wave);
        assert!((psd.peak(HEART, true).unwrap() * 60.0 - bpm).abs() < 0.5);
    }
}

#[test]
fn lighting_slow_waves_and_competing_peaks_do_not_set_the_heart_rate() {
    for case in ["grey", "exposure", "slow", "flicker", "two_peaks"] {
        let mut m = Monitor::new(2, false);
        let fps = if case == "flicker" { 60 } else { 30 };
        for i in 0..=10 * fps {
            let t = i as f64 / fps as f64;
            let wave = |hz: f64| (TAU * hz * t).sin();
            let rgb = match case {
                "grey" => [140.0 + 2.0 * wave(1.2); 3],
                "exposure" => [208.0, 166.0, 142.0].map(|v| (v * (1.0 + 0.01 * wave(1.2))).round()),
                "slow" => [208.0, 166.0 - 4.0 * wave(0.3), 142.0],
                "flicker" => [208.0, 166.0 - 2.0 * wave(28.8), 142.0],
                _ => [208.0, 166.0 - wave(1.0) - wave(1.52), 142.0],
            };
            m.history.push(Frame {
                time: t,
                motion: 0.0,
                cells: vec![Cell { rgb, coverage: 1.0 }; 4],
            });
        }
        for chrom in [false, true] {
            m.chrom = chrom;
            let s = m.analyze(&[vec![0]]);
            assert!(s.bpm.is_none(), "{case} chrom={chrom} gave {:?} BPM", s.bpm);
            assert!(s.channels[0].metrics.bpm.is_none());
            assert!(s.cells.iter().all(|cell| cell.pulse.is_empty()));
        }
    }
}

#[test]
fn patch_median_resists_a_louder_nearby_peak() {
    let mut m = Monitor::new(2, false);
    for i in 0..=10 * FS {
        let time = i as f64 / FS as f64;
        let cells = [(1.3, 2.5), (1.2, 1.0), (1.2, 1.0), (1.2, 1.0)]
            .map(|(hz, gain)| Cell {
                rgb: [208.0, 166.0 - gain * (TAU * hz * time).sin(), 142.0],
                coverage: 1.0,
            })
            .to_vec();
        m.history.push(Frame {
            time,
            motion: 0.0,
            cells,
        });
    }
    for chrom in [false, true] {
        m.chrom = chrom;
        m.previous = None;
        let s = m.analyze(&[vec![0], vec![1]]);
        assert!((s.bpm.unwrap() - 72.0).abs() < 0.5);
        assert!(s.channels[0].metrics.bpm.is_none());
        assert!((s.channels[1].metrics.bpm.unwrap() - 72.0).abs() < 0.5);
    }
}

#[test]
fn chrom_rejects_slow_colour_drift_before_mixing() {
    let mut filters = Filters::new();
    let snr = |filters: &mut Filters, drift: f64| {
        let rgb: Vec<_> = (0..10 * FS)
            .map(|i| {
                let t = TAU * i as f64 / FS as f64;
                let pulse = (1.2 * t).sin();
                [
                    208.0 - 0.18 * pulse,
                    166.0 - 1.05 * pulse,
                    142.0 - 0.42 * pulse + drift * (0.2 * t).sin(),
                ]
            })
            .collect();
        let wave = filters.extract(&rgb, true);
        filters.spectrum(&wave).snr(1.2).unwrap()
    };
    let clean = snr(&mut filters, 0.0);
    assert!(clean > 10.0);
    assert!(snr(&mut filters, 6.0) > clean - 1.0);
}

#[test]
fn strong_local_interference_cannot_overrule_the_other_patches() {
    for chrom in [false, true] {
        for affected in [2, 4] {
            let mut m = Monitor::new(4, chrom);
            for i in 0..=10 * FS {
                let time = i as f64 / FS as f64;
                let cells = (0..16)
                    .map(|k| {
                        let pulse = 0.8 * (TAU * 1.2 * time).sin();
                        let interference = if k < affected {
                            5.0 * (TAU * 1.8 * time).sin()
                        } else {
                            0.0
                        };
                        Cell {
                            rgb: [208.0, 166.0 - pulse - interference, 142.0],
                            coverage: 1.0,
                        }
                    })
                    .collect();
                m.history.push(Frame {
                    time,
                    motion: 0.0,
                    cells,
                });
            }
            let s = m.analyze(&[vec![0], vec![15]]);
            if affected == 4 {
                assert_eq!(s.status, "分区心搏节律不一致");
                assert!(s.bpm.is_none() && s.cells.iter().all(|c| c.pulse.is_empty()));
            } else {
                assert!((s.bpm.unwrap() - 72.0).abs() < 0.5);
                assert!(s.cells[0].pulse.is_empty());
                assert!(s.channels[0].metrics.bpm.is_none());
                assert!(s.channels[1].metrics.bpm.is_some());
            }
        }
    }
}

#[test]
fn downsampling_rejects_flicker_without_losing_a_real_pulse() {
    for fps in [45, 50, 60, 75, 90, 120] {
        for pulse in [0.0, 1.0] {
            let mut m = Monitor::new(2, false);
            for i in 0..=10 * fps {
                let time = i as f64 / fps as f64;
                let green =
                    166.0 - pulse * (TAU * 1.5 * time).sin() - 2.0 * (TAU * 28.8 * time).sin();
                let cell = Cell {
                    rgb: [208.0, green, 142.0],
                    coverage: 1.0,
                };
                m.history.push(Frame {
                    time,
                    motion: 0.0,
                    cells: vec![cell; 4],
                });
            }
            let s = m.analyze(&[]);
            if pulse == 0.0 {
                assert!(s.bpm.is_none(), "{fps} fps gave {:?}", s.bpm);
            } else {
                assert!((s.bpm.unwrap() - 90.0).abs() < 0.5);
            }
        }
    }
}

#[test]
fn frozen_and_sparse_cells_cannot_borrow_a_neighbours_pulse() {
    let mut m = Monitor::new(2, false);
    for i in 0..=300 {
        let t = i as f64 / 30.0;
        let mut cells = vec![
            Cell {
                rgb: [208.0, 166.0 - 1.6 * (TAU * 1.2 * t).sin(), 142.0],
                coverage: 1.0,
            };
            4
        ];
        if i >= 180 {
            cells[0].rgb[1] = 166.0;
        }
        if i % 6 != 0 {
            cells[1] = Cell::default();
        }
        m.history.push(Frame {
            time: t,
            motion: 0.0,
            cells,
        });
    }
    let s = m.analyze(&[vec![0], vec![1], vec![2]]);
    assert!((s.bpm.unwrap() - 72.0).abs() < 0.5);
    for i in 0..2 {
        assert!(s.cells[i].pulse.is_empty());
        assert!(s.channels[i].metrics.bpm.is_none());
        assert!(s.channels[i].metrics.plv.is_none());
    }
    assert!(s.channels[2].metrics.bpm.is_some());
}

#[test]
fn camera_timing_gates_and_reset() {
    assert!(camera(10, 10, 72.0, 0.0).analyze(&[]).bpm.is_none());
    let mut m = camera(12, 30, 72.0, 0.0);
    let pixels = [208, 166, 142, 255].repeat(4);
    assert!(!m.camera(12.0, &pixels, 2, 0.0));
    assert!(!m.camera(11.0, &pixels, 2, 0.0));
    assert!(m.camera(12.4, &pixels, 2, 0.0));
    assert_eq!(m.history.span(), 0.0);
    let s = m.analyze(&[]);
    assert!(s.bpm.is_none());
    assert_eq!(s.seconds, 0.0);
    assert!(m.camera(14.0, &pixels, 2, 0.0));
    assert_eq!(m.history.span(), 0.0);
    m.clear();
    assert!(m.history.latest().is_none());
}

#[test]
fn new_window_recovers_after_eight_seconds_with_timestamp_jitter() {
    let mut m = camera(10, 30, 72.0, 0.0);
    assert!(m.analyze(&[]).bpm.is_some());
    for i in 0..=96 {
        let time = 10.4 + i as f64 / 12.0 + (i % 5) as f64 * 0.001;
        let green = (166.0 - 2.0 * (TAU * 1.5 * time).sin()).round() as u8;
        assert!(m.camera(time, &[208, green, 142, 255].repeat(4), 2, 0.0));
        if i == 0 {
            assert!(m.analyze(&[]).bpm.is_none());
        }
    }
    let s = m.analyze(&[vec![0]]);
    assert!((s.bpm.unwrap() - 90.0).abs() < 0.5);
    assert!(s.channels[0].metrics.bpm.is_some());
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
