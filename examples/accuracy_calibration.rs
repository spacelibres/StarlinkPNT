//! Accuracy calibration: coverage of the predicted horizontal sigma.
//!
//! This is the empirical check behind the conservative 95% radius (3.0 sigma)
//! and the formal covariance in the solver. For each SNR it runs the full
//! pipeline on many seeds and reports how often the true horizontal error
//! stays inside k * sigma_h, with a 95% Wilson interval, plus the number of
//! trials the pipeline refused to solve (too few usable measurements or a
//! non-converged solve).
//!
//! Run with: cargo run --release --example accuracy_calibration [-- TRIALS]

use starlinkpnt::pipeline::{run_e2e_pipeline, PipelineOptions};

fn quantile(mut xs: Vec<f64>, q: f64) -> f64 {
    if xs.is_empty() {
        return f64::NAN;
    }
    xs.sort_by(|a, b| a.total_cmp(b));
    xs[((xs.len() - 1) as f64 * q).round() as usize]
}

/// Wilson score interval for a proportion.
fn wilson(k: usize, n: usize) -> (f64, f64) {
    let z = 1.959964;
    let p = k as f64 / n as f64;
    let d = 1.0 + z * z / n as f64;
    let c = p + z * z / (2.0 * n as f64);
    let h = z * (p * (1.0 - p) / n as f64 + z * z / (4.0 * (n * n) as f64)).sqrt();
    ((c - h) / d, (c + h) / d)
}

fn main() {
    let trials: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(300);

    println!("trials per SNR: {trials}  (n_sats = 8, iq_duration = 0.2 ms)");
    println!(
        "{:>4} {:>6} {:>6} | {:>6} {:>6} {:>6} | {:>17} | {:>17}",
        "snr", "solved", "refus", "p50", "p90", "p95", "cov@2.45 [95% CI]", "cov@3.00 [95% CI]"
    );
    for &snr in &[0.0_f64, 5.0, 10.0, 15.0, 20.0] {
        let mut ratios = Vec::new();
        let mut refused = 0usize;
        for seed in 0..trials as u64 {
            let opts = PipelineOptions {
                n_satellites: 8,
                snr_db: snr,
                seed: 1000 + seed,
                iq_duration_s: 2e-4,
                ..Default::default()
            };
            match run_e2e_pipeline(&opts) {
                Ok(r) if r.accuracy_h_m.is_finite() && r.accuracy_h_m > 0.0 => {
                    ratios.push(r.error_h_m / r.accuracy_h_m);
                }
                _ => refused += 1,
            }
        }
        let n = ratios.len();
        let cov = |k: f64| -> String {
            if n == 0 {
                return "   -   ".to_string();
            }
            let hits = ratios.iter().filter(|&&r| r <= k).count();
            let (lo, hi) = wilson(hits, n);
            format!(
                "{:5.1}% [{:4.1},{:4.1}]",
                100.0 * hits as f64 / n as f64,
                100.0 * lo,
                100.0 * hi
            )
        };
        println!(
            "{:4.0} {:>6} {:>6} | {:6.2} {:6.2} {:6.2} | {:>17} | {:>17}",
            snr,
            n,
            refused,
            quantile(ratios.clone(), 0.50),
            quantile(ratios.clone(), 0.90),
            quantile(ratios.clone(), 0.95),
            cov(2.4477),
            cov(3.0),
        );
    }
}
