use num_complex::Complex;

use starlinkpnt::signal::detector::{
    classify_starlink, detect_signals, scan_for_starlink, track_signals_over_time, Track,
};

const FS: f64 = 2.4e6;

fn chirp(f0: f64, rate: f64, dur: f64, amp: f64) -> Vec<Complex<f64>> {
    let n = (dur * FS) as usize;
    (0..n)
        .map(|i| {
            let t = i as f64 / FS;
            let ph = 2.0 * std::f64::consts::PI * (f0 * t + 0.5 * rate * t * t);
            Complex::new(amp * ph.cos(), amp * ph.sin())
        })
        .collect()
}

fn tone(freq: f64, dur: f64, amp: f64) -> Vec<Complex<f64>> {
    chirp(freq, 0.0, dur, amp)
}

#[test]
fn detect_signals_returns_result() {
    let iq = tone(200e3, 0.02, 1.0);
    let r = detect_signals(&iq, FS, None, 6.0, 2048).unwrap();
    assert!(r.scan_bandwidth_hz > 0.0);
}

#[test]
fn detect_signals_finds_tone() {
    let iq = tone(200e3, 0.02, 1.0);
    let r = detect_signals(&iq, FS, None, 6.0, 2048).unwrap();
    assert!(!r.signals.is_empty());
    assert!(r
        .signals
        .iter()
        .any(|s| (s.center_freq_hz - 200e3).abs() < 5e3));
}

#[test]
fn detect_signals_fields_populated() {
    let iq = tone(200e3, 0.02, 1.0);
    let r = detect_signals(&iq, FS, None, 6.0, 2048).unwrap();
    let s = &r.signals[0];
    assert!(s.bandwidth_hz > 0.0);
    assert!(s.snr_db > 0.0);
    assert!(!s.is_starlink_candidate);
}

#[test]
fn detect_signals_short_errors() {
    let iq = vec![Complex::new(0.0, 0.0); 4];
    assert!(detect_signals(&iq, FS, None, 6.0, 256).is_err());
}

#[test]
fn track_signals_returns_tracks() {
    let iq = chirp(200e3, 50e3, 0.04, 1.0);
    let tracks = track_signals_over_time(&iq, FS, None, 512, 6.0).unwrap();
    assert!(!tracks.is_empty());
}

#[test]
fn track_signals_have_minimum_points() {
    let iq = chirp(200e3, 50e3, 0.04, 1.0);
    let tracks = track_signals_over_time(&iq, FS, None, 512, 6.0).unwrap();
    assert!(tracks.iter().all(|t| t.freq_trace.len() >= 3));
}

#[test]
fn track_signals_drift_matches_chirp() {
    // Ensure the chirp crosses several frequency bins over the observation,
    // otherwise peak quantisation makes the slope estimate unreliable.
    let iq = chirp(200e3, 1e6, 0.08, 1.0);
    let tracks = track_signals_over_time(&iq, FS, None, 512, 6.0).unwrap();
    let best = tracks
        .iter()
        .max_by(|a, b| a.freq_trace.len().cmp(&b.freq_trace.len()))
        .unwrap();
    assert!(
        (best.drift_hz_s - 1e6).abs() < 150e3,
        "drift={}",
        best.drift_hz_s
    );
}

#[test]
fn track_signals_time_monotonic() {
    let iq = chirp(200e3, 20e3, 0.03, 1.0);
    let tracks = track_signals_over_time(&iq, FS, None, 512, 6.0).unwrap();
    for t in &tracks {
        assert!(t.time_trace.windows(2).all(|w| w[1] >= w[0]));
    }
}

#[test]
fn classify_moving_track_is_candidate() {
    let iq = chirp(200e3, 50e3, 0.04, 1.0);
    let tracks = track_signals_over_time(&iq, FS, None, 512, 6.0).unwrap();
    let r = classify_starlink(&tracks, 150e3, 1e3, 0.01, 6.0);
    assert!(r.signals.iter().any(|s| s.is_starlink_candidate));
    assert!(r.n_candidates >= 1);
}

#[test]
fn classify_stationary_track_not_candidate() {
    let track = Track {
        freq_trace: vec![1.0e6; 6],
        time_trace: vec![0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
        power_trace: vec![-80.0; 6],
        drift_hz_s: 0.0,
    };
    let r = classify_starlink(&[track], 150e3, 1e3, 0.5, 6.0);
    assert!(r.signals.iter().all(|s| !s.is_starlink_candidate));
}

#[test]
fn classify_confidence_bounded() {
    let iq = chirp(200e3, 50e3, 0.04, 1.0);
    let tracks = track_signals_over_time(&iq, FS, None, 512, 6.0).unwrap();
    let r = classify_starlink(&tracks, 150e3, 1e3, 0.01, 6.0);
    assert!(r
        .signals
        .iter()
        .all(|s| (0.0..=1.0).contains(&s.confidence)));
}

#[test]
fn classify_notes_record_drift() {
    let iq = chirp(200e3, 50e3, 0.04, 1.0);
    let tracks = track_signals_over_time(&iq, FS, None, 512, 6.0).unwrap();
    let r = classify_starlink(&tracks, 150e3, 1e3, 0.01, 6.0);
    assert!(r.signals.iter().any(|s| s.notes.contains("drift")));
}

#[test]
fn classify_empty_tracks_returns_empty() {
    let r = classify_starlink(&[], 150e3, 1e3, 0.5, 6.0);
    assert!(r.signals.is_empty());
    assert_eq!(r.n_candidates, 0);
}

#[test]
fn scan_for_starlink_runs() {
    let iq = chirp(200e3, 50e3, 0.04, 1.0);
    let r = scan_for_starlink(&iq, FS, None, 512, 6.0).unwrap();
    assert_eq!(
        r.n_candidates,
        r.signals.iter().filter(|s| s.is_starlink_candidate).count()
    );
}

#[test]
fn scan_for_starlink_candidates_le_signals() {
    let iq = chirp(200e3, 50e3, 0.04, 1.0);
    let r = scan_for_starlink(&iq, FS, None, 512, 6.0).unwrap();
    assert!(r.n_candidates <= r.signals.len());
}
