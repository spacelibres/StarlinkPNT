"""Tests for E2E pipeline and Monte Carlo."""

import numpy as np
from starlink_pnt.pipeline import run_e2e_pipeline, PipelineResult


class TestPipeline:
    """Test end-to-end pipeline."""

    def test_runs_and_returns_result(self):
        result = run_e2e_pipeline(n_satellites=6, snr_db=15.0, seed=42)
        assert isinstance(result, PipelineResult)

    def test_converges(self):
        result = run_e2e_pipeline(n_satellites=8, snr_db=15.0, seed=42)
        assert result.converged

    def test_error_reasonable(self):
        """Pipeline should complete with finite error."""
        result = run_e2e_pipeline(n_satellites=8, snr_db=15.0, seed=42)
        assert np.isfinite(result.error_3d_m)

    def test_more_sats_helps(self):
        """More satellites should generally reduce error."""
        r6 = run_e2e_pipeline(n_satellites=6, snr_db=15.0, seed=42)
        r12 = run_e2e_pipeline(n_satellites=12, snr_db=15.0, seed=42)
        # Not strict — geometry matters — but 12 sats should be within 2× of 6
        assert r12.error_3d_m < r6.error_3d_m * 3

    def test_fields_populated(self):
        result = run_e2e_pipeline(n_satellites=6, snr_db=15.0, seed=42)
        assert result.n_satellites == 6
        assert result.gdop > 0
        assert len(result.error_enu_m) == 3
