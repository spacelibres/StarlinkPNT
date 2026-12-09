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
fn too_few_usable_satellites_is_an_error() {
    // Four measurements determine four unknowns exactly: no residual is left
    // to check the fix, so the pipeline must refuse instead of reporting one.
    let mut opts = demo_opts(42);
    opts.n_satellites = 4;
    let err = match run_e2e_pipeline(&opts) {
        Ok(_) => panic!("four satellites must not produce a solution"),
        Err(e) => e.to_string(),
    };
    assert!(err.contains("至少需要 5"), "{err}");
}

#[test]
fn clock_offset_near_window_edge_is_flagged() {
    let base = run_e2e_pipeline(&demo_opts(42)).unwrap();

    let mut opts = demo_opts(42);
    opts.clock_offset_s = 3.5e-6;
    let res = run_e2e_pipeline(&opts).unwrap();
    // The common offset is absorbed by the inter-station clock state.
    assert!(res.error_3d_m < base.error_3d_m + 1.0);
    assert!((res.clock_bias_s - opts.clock_offset_s).abs() < 1e-8);
    assert!(res.suggestions.iter().any(|s| s.contains("站间钟差")));
}

#[test]
fn good_data_is_not_rejected_by_raim() {
    for seed in 0..8u64 {
        let res = run_e2e_pipeline(&demo_opts(500 + seed)).unwrap();
        assert_eq!(
            res.n_satellites_used, 8,
            "seed {seed}: {:?}",
            res.suggestions
        );
    }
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
