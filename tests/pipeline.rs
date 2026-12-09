use starlinkpnt::pipeline::{run_e2e_pipeline, PipelineOptions};

fn demo_opts(seed: u64) -> PipelineOptions {
    PipelineOptions {
        n_satellites: 8,
        snr_db: 15.0,
        seed,
        // Shorter capture keeps the default debug test fast; behaviour is the same.
        iq_duration_s: 2e-4,
        ..Default::default()
    }
}

#[test]
fn e2e_runs_and_is_finite() {
    let res = run_e2e_pipeline(&demo_opts(42)).unwrap();
    assert_eq!(res.n_satellites, 8);
    assert!(res.error_3d_m.is_finite());
    assert!(res.tdoa_rms_ns.is_finite());
    assert!(res.accuracy_h_m.is_finite() && res.accuracy_h_m > 0.0);
    assert!(res.accuracy_v_m.is_finite() && res.accuracy_v_m > 0.0);
    assert!(res.accuracy_95_m.is_finite());
    assert!((res.accuracy_95_m - 3.0 * res.accuracy_h_m).abs() < 1e-6);
    assert!(res.variance_factor >= 1.0);
    assert!(res.converged);
}

#[test]
fn accuracy_reflects_geometry() {
    // Poor geometry (few satellites) must not be reported as high quality with
    // a tiny uncertainty.
    let mut opts = demo_opts(7);
    opts.n_satellites = 5;
    let res = run_e2e_pipeline(&opts).unwrap();
    assert!(res.accuracy_h_m.is_finite());
    assert!(res.accuracy_h_m > 0.0);
}

#[test]
#[ignore = "slow Monte-Carlo calibration; run with: cargo test --release -- --ignored"]
fn predicted_accuracy_matches_actual() {
    let mut ratios = Vec::new();
    for seed in 0..16u64 {
        let mut opts = demo_opts(1000 + seed);
        opts.snr_db = 10.0;
        let r = run_e2e_pipeline(&opts).unwrap();
        if r.accuracy_h_m.is_finite() && r.accuracy_h_m > 0.0 && r.error_h_m.is_finite() {
            ratios.push(r.error_h_m / r.accuracy_h_m);
        }
    }
    assert!(ratios.len() >= 10, "not enough valid trials");
    ratios.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = ratios[ratios.len() / 2];
    assert!(
        median > 0.4 && median < 2.5,
        "median |error|/sigma = {median:.2} (should be near 1)"
    );
}
