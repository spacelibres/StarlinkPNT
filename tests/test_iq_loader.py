"""Tests for signal.iq_loader — multi-format IQ file loading."""

import json
import struct
import wave

import numpy as np
import pytest
from pathlib import Path

from starlink_pnt.signal.iq_loader import (
    IQFile,
    load_cf32,
    load_cu8,
    load_cs8,
    load_ci16,
    load_wav,
    load_npy,
    load_sigmf,
    save_sigmf,
    load_iq_file,
    convert_iq,
)


@pytest.fixture
def tmp_dir(tmp_path):
    return tmp_path


# ── Raw format loaders ────────────────────────────────────────────────

class TestLoadCf32:
    def test_roundtrip(self, tmp_dir):
        samples = (np.random.randn(1000) + 1j * np.random.randn(1000)).astype(np.complex64)
        path = tmp_dir / "test.raw"
        samples.tofile(str(path))
        loaded = load_cf32(path)
        np.testing.assert_array_equal(loaded, samples)

    def test_empty_file(self, tmp_dir):
        path = tmp_dir / "empty.raw"
        path.write_bytes(b"")
        loaded = load_cf32(path)
        assert len(loaded) == 0


class TestLoadCu8:
    def test_basic(self, tmp_dir):
        # 127=0, 0=-1, 255=+1
        raw = np.array([127, 127, 0, 0, 255, 255], dtype=np.uint8)
        path = tmp_dir / "test.cu8"
        raw.tofile(str(path))
        loaded = load_cu8(path)
        assert len(loaded) == 3
        assert loaded.dtype == np.complex64
        # Center value should be near 0
        assert abs(loaded[0].real) < 0.01
        assert abs(loaded[0].imag) < 0.01

    def test_odd_length(self, tmp_dir):
        # Odd number of bytes → last byte dropped
        raw = np.array([127, 127, 100], dtype=np.uint8)
        path = tmp_dir / "test.cu8"
        raw.tofile(str(path))
        loaded = load_cu8(path)
        assert len(loaded) == 1


class TestLoadCs8:
    def test_basic(self, tmp_dir):
        raw = np.array([0, 0, 64, -64, -128, 127], dtype=np.int8)
        path = tmp_dir / "test.cs8"
        raw.tofile(str(path))
        loaded = load_cs8(path)
        assert len(loaded) == 3
        assert loaded.dtype == np.complex64
        assert abs(loaded[0]) < 0.01  # (0,0) → near zero


class TestLoadCi16:
    def test_basic(self, tmp_dir):
        raw = np.array([0, 0, 16384, -16384, 32767, -32768], dtype=np.int16)
        path = tmp_dir / "test.ci16"
        raw.tofile(str(path))
        loaded = load_ci16(path)
        assert len(loaded) == 3
        assert abs(loaded[0]) < 0.01
        assert abs(loaded[1].real - 0.5) < 0.01
        assert abs(loaded[1].imag + 0.5) < 0.01


class TestLoadWav:
    def test_stereo_16bit(self, tmp_dir):
        path = tmp_dir / "test.wav"
        n = 100
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(48000)
            data = np.zeros((n, 2), dtype=np.int16)
            data[:, 0] = 16384  # I = 0.5
            data[:, 1] = -16384  # Q = -0.5
            wf.writeframes(data.tobytes())

        samples, sr = load_wav(path)
        assert sr == 48000
        assert len(samples) == n
        assert abs(samples[0].real - 0.5) < 0.01
        assert abs(samples[0].imag + 0.5) < 0.01

    def test_mono(self, tmp_dir):
        path = tmp_dir / "test_mono.wav"
        n = 50
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(22050)
            data = np.array([16384] * n, dtype=np.int16)
            wf.writeframes(data.tobytes())

        samples, sr = load_wav(path)
        assert sr == 22050
        assert len(samples) == n


class TestLoadNpy:
    def test_complex(self, tmp_dir):
        path = tmp_dir / "test.npy"
        data = (np.random.randn(200) + 1j * np.random.randn(200)).astype(np.complex64)
        np.save(str(path), data)
        loaded = load_npy(path)
        np.testing.assert_array_almost_equal(loaded, data)

    def test_real_2d(self, tmp_dir):
        path = tmp_dir / "test_2d.npy"
        data = np.random.randn(100, 2).astype(np.float32)
        np.save(str(path), data)
        loaded = load_npy(path)
        assert np.iscomplexobj(loaded)
        assert len(loaded) == 100


# ── SigMF ──────────────────────────────────────────────────────────────

class TestSigMF:
    def test_save_load_roundtrip(self, tmp_dir):
        samples = (np.random.randn(500) + 1j * np.random.randn(500)).astype(np.complex64)
        sr = 2.4e6
        cf = 1.55e9

        meta_path = save_sigmf(samples, sr, cf, tmp_dir / "recording")
        assert meta_path.exists()
        assert (tmp_dir / "recording.sigmf-data").exists()

        iq = load_sigmf(meta_path)
        assert iq.sample_rate == sr
        assert iq.center_freq == cf
        np.testing.assert_array_equal(iq.samples, samples)
        assert "SigMF" in iq.format_name

    def test_meta_content(self, tmp_dir):
        samples = np.zeros(100, dtype=np.complex64)
        meta_path = save_sigmf(samples, 1e6, 100e6, tmp_dir / "test")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta["global"]["core:sample_rate"] == 1e6
        assert meta["captures"][0]["core:frequency"] == 100e6
        assert meta["global"]["core:datatype"] == "cf32_le"

    def test_missing_data_file(self, tmp_dir):
        meta_path = tmp_dir / "missing.sigmf-meta"
        meta = {"global": {"core:datatype": "cf32_le"}, "captures": []}
        meta_path.write_text(json.dumps(meta))
        with pytest.raises(FileNotFoundError):
            load_sigmf(meta_path)


# ── Auto-detect loader ─────────────────────────────────────────────────

class TestLoadIqFile:
    def test_cf32_auto(self, tmp_dir):
        samples = np.ones(100, dtype=np.complex64)
        path = tmp_dir / "data.raw"
        samples.tofile(str(path))
        iq = load_iq_file(path, sample_rate=1e6)
        assert iq.n_samples == 100
        assert iq.sample_rate == 1e6

    def test_cu8_by_extension(self, tmp_dir):
        raw = np.array([127, 127] * 50, dtype=np.uint8)
        path = tmp_dir / "data.cu8"
        raw.tofile(str(path))
        iq = load_iq_file(path)
        assert iq.n_samples == 50
        assert "cu8" in iq.format_name.lower()

    def test_wav_auto(self, tmp_dir):
        path = tmp_dir / "iq.wav"
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(48000)
            wf.writeframes(np.zeros(200, dtype=np.int16).tobytes())
        iq = load_iq_file(path)
        assert iq.sample_rate == 48000
        assert iq.format_name == "WAV"

    def test_sigmf_auto(self, tmp_dir):
        samples = np.ones(50, dtype=np.complex64)
        save_sigmf(samples, 2e6, 100e6, tmp_dir / "rec")
        iq = load_iq_file(tmp_dir / "rec.sigmf-meta")
        assert iq.n_samples == 50
        assert iq.sample_rate == 2e6

    def test_companion_json_metadata(self, tmp_dir):
        samples = np.ones(100, dtype=np.complex64)
        path = tmp_dir / "cap.raw"
        samples.tofile(str(path))
        meta = {"sample_rate_hz": 5e6, "center_freq_hz": 1.2e9}
        (tmp_dir / "cap.json").write_text(json.dumps(meta))
        iq = load_iq_file(path)
        assert iq.sample_rate == 5e6
        assert iq.center_freq == 1.2e9

    def test_format_hint(self, tmp_dir):
        # Create ci16 data but save with generic extension
        raw = np.array([16384, -16384] * 50, dtype=np.int16)
        path = tmp_dir / "data.bin"
        raw.tofile(str(path))
        iq = load_iq_file(path, format_hint="ci16")
        assert iq.n_samples == 50

    def test_file_not_found(self, tmp_dir):
        with pytest.raises(FileNotFoundError):
            load_iq_file(tmp_dir / "nonexistent.raw")


# ── IQFile dataclass ───────────────────────────────────────────────────

class TestIQFile:
    def test_properties(self):
        samples = np.zeros(10000, dtype=np.complex64)
        iq = IQFile(samples=samples, sample_rate=1e6, format_name="test")
        assert iq.n_samples == 10000
        assert iq.duration_s == pytest.approx(0.01)
        assert iq.size_mb == pytest.approx(0.08)

    def test_summary(self):
        iq = IQFile(samples=np.zeros(100, dtype=np.complex64),
                    sample_rate=2.4e6, center_freq=1.55e9,
                    format_name="cu8", source_path="test.cu8")
        s = iq.summary()
        assert "cu8" in s
        assert "2.400" in s
        assert "1550.000" in s

    def test_no_sample_rate(self):
        iq = IQFile(samples=np.zeros(100, dtype=np.complex64))
        assert iq.duration_s is None


# ── Convert ────────────────────────────────────────────────────────────

class TestConvert:
    def test_cf32_to_sigmf(self, tmp_dir):
        samples = np.ones(100, dtype=np.complex64)
        src = tmp_dir / "input.raw"
        samples.tofile(str(src))
        dst = tmp_dir / "output"
        convert_iq(src, dst, output_format="sigmf", sample_rate=1e6, center_freq=100e6)
        assert (tmp_dir / "output.sigmf-meta").exists()
        assert (tmp_dir / "output.sigmf-data").exists()

    def test_cf32_to_npy(self, tmp_dir):
        samples = np.ones(50, dtype=np.complex64) * (1 + 2j)
        src = tmp_dir / "input.raw"
        samples.tofile(str(src))
        dst = tmp_dir / "output.npy"
        convert_iq(src, dst, output_format="npy")
        loaded = np.load(str(dst))
        np.testing.assert_array_equal(loaded, samples)

    def test_max_samples(self, tmp_dir):
        samples = np.ones(1000, dtype=np.complex64)
        src = tmp_dir / "big.raw"
        samples.tofile(str(src))
        dst = tmp_dir / "small.npy"
        convert_iq(src, dst, output_format="npy", max_samples=100)
        loaded = np.load(str(dst))
        assert len(loaded) == 100

    def test_cf32_to_wav(self, tmp_dir):
        samples = np.ones(100, dtype=np.complex64) * 0.5
        src = tmp_dir / "input.raw"
        samples.tofile(str(src))
        dst = tmp_dir / "output.wav"
        convert_iq(src, dst, output_format="wav", sample_rate=48000)
        assert dst.exists()
