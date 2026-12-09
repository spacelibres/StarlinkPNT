//! Accuracy calibration: quantiles of |horizontal error| / predicted sigma.
//!
//! This is the empirical check behind the conservative 95% radius (3.0 sigma)
//! and the formal covariance in the solver.
//!
//! Run with: cargo run --release --example accuracy_calibration

use starlinkpnt::pipeline::{run_e2e_pipeline, PipelineOptions};

fn quantile(mut xs: Vec<f64>, q: f64) -> f64 {
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let idx = ((xs.len() - 1) as f64 * q).round() as usize;
    xs[idx]
}

fn main() {
    for &snr in &[0.0_f64, 10.0, 20.0] {
        let mut ratios = Vec::new();
        for seed in 0..120u64 {
            let opts = PipelineOptions {
                n_satellites: 8,
                snr_db: snr,
                seed: 1000 + seed,
                iq_duration_s: 2e-4,
                ..Default::default()
            };
            let r = run_e2e_pipeline(&opts).unwrap();
            if r.accuracy_h_m.is_finite() && r.accuracy_h_m > 0.0 {
                ratios.push(r.error_h_m / r.accuracy_h_m);
            }
        }
        println!(
            "snr {:4.1}: p50={:4.2} p90={:4.2} p95={:5.2} p99={:5.2} max={:6.2} | coverage@2.45={:3.0}% @3.0={:3.0}% @3.5={:3.0}%",
            snr,
            quantile(ratios.clone(), 0.50),
            quantile(ratios.clone(), 0.90),
            quantile(ratios.clone(), 0.95),
            quantile(ratios.clone(), 0.99),
            quantile(ratios.clone(), 1.0),
            100.0 * ratios.iter().filter(|&&r| r <= 2.4477).count() as f64 / ratios.len() as f64,
            100.0 * ratios.iter().filter(|&&r| r <= 3.0).count() as f64 / ratios.len() as f64,
            100.0 * ratios.iter().filter(|&&r| r <= 3.5).count() as f64 / ratios.len() as f64,
        );
    }
}
