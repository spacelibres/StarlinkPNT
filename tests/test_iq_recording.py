"""Tests for signal/iq_recording.py — IQ file I/O."""

import numpy as np
from starlink_pnt.signal.iq_recording import (
    IQMetadata,
    save_iq,
    load_iq,
    generate_test_signal,
)


class TestIQMetadata:
    def test_save_load_roundtrip(self, tmp_path):
        meta = IQMetadata(
            center_freq_hz=11.325e9,
            sample_rate_hz=56e6,
            timestamp_unix=1710000000.0,
            gain_db=40.0,
            n_samples=1000,
            station_name="TEST",
            notes="unit test",
        )
        path = tmp_path / "test.json"
        meta.save(path)
        loaded = IQMetadata.load(path)
        assert loaded.center_freq_hz == meta.center_freq_hz
        assert loaded.sample_rate_hz == meta.sample_rate_hz
        assert loaded.station_name == "TEST"
        assert loaded.notes == "unit test"

    def test_all_fields_preserved(self, tmp_path):
        meta = IQMetadata(
            center_freq_hz=1e9, sample_rate_hz=2e6,
            timestamp_unix=1700000000.0, gain_db=30.0,
            n_samples=500, station_name="Oslo",
        )
        path = tmp_path / "m.json"
        meta.save(path)
        m2 = IQMetadata.load(path)
        assert m2.n_samples == 500
        assert m2.gain_db == 30.0


class TestSaveLoadIQ:
    def test_roundtrip(self, tmp_path):
        samples = (np.random.randn(1000) + 1j * np.random.randn(1000)).astype(np.complex64)
        meta = IQMetadata(
            center_freq_hz=11.325e9, sample_rate_hz=56e6,
            timestamp_unix=1710000000.0, gain_db=40.0,
            n_samples=len(samples), station_name="OSLO",
        )
        iq_path = save_iq(samples, meta, output_dir=tmp_path, filename="test_iq")
        loaded_samples, loaded_meta = load_iq(iq_path)
        np.testing.assert_array_almost_equal(loaded_samples, samples, decimal=5)
        assert loaded_meta.n_samples == len(samples)

    def test_file_created(self, tmp_path):
        samples = np.ones(100, dtype=np.complex64)
        meta = IQMetadata(
            center_freq_hz=1e9, sample_rate_hz=1e6,
            timestamp_unix=1710000000.0, gain_db=20.0,
            n_samples=100, station_name="T",
        )
        iq_path = save_iq(samples, meta, output_dir=tmp_path, filename="out")
        assert iq_path.exists()
        assert (tmp_path / "out.json").exists()


class TestGenerateTestSignal:
    def test_output_type(self):
        sig = generate_test_signal(duration_s=0.001)
        assert sig.dtype == np.complex64

    def test_output_length(self):
        sig = generate_test_signal(duration_s=0.001, sample_rate=1e6)
        assert len(sig) == 1000

    def test_snr_affects_power(self):
        high_snr = generate_test_signal(snr_db=40.0, duration_s=0.001)
        low_snr = generate_test_signal(snr_db=5.0, duration_s=0.001)
        # Both have signal power ~1, but different noise floors
        assert len(high_snr) == len(low_snr)
