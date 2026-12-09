use approx::assert_relative_eq;
use num_complex::Complex;

use starlinkpnt::signal::iq_loader::{load_bytes, IqData, IqFormat};

#[cfg(feature = "native")]
use starlinkpnt::signal::iq_loader::load_file;

fn f32le(v: f32) -> [u8; 4] {
    v.to_le_bytes()
}
fn i16le(v: i16) -> [u8; 2] {
    v.to_le_bytes()
}

fn cf32_bytes(values: &[f32]) -> Vec<u8> {
    let mut b = Vec::new();
    for v in values {
        b.extend_from_slice(&f32le(*v));
    }
    b
}

#[test]
fn format_from_name_cf32() {
    assert_eq!(IqFormat::from_name("cf32"), Some(IqFormat::Cf32));
    assert_eq!(IqFormat::from_name("fc32"), Some(IqFormat::Cf32));
    assert_eq!(IqFormat::from_name("raw"), Some(IqFormat::Cf32));
    assert_eq!(IqFormat::from_name("complex"), Some(IqFormat::Cf32));
}

#[test]
fn format_from_name_other() {
    assert_eq!(IqFormat::from_name("cf64"), Some(IqFormat::Cf64));
    assert_eq!(IqFormat::from_name("cu8"), Some(IqFormat::Cu8));
    assert_eq!(IqFormat::from_name("cs8"), Some(IqFormat::Cs8));
    assert_eq!(IqFormat::from_name("ci16"), Some(IqFormat::Ci16));
    assert_eq!(IqFormat::from_name("s16"), Some(IqFormat::Ci16));
    assert_eq!(IqFormat::from_name("f32"), Some(IqFormat::F32));
    assert_eq!(IqFormat::from_name("i16"), Some(IqFormat::I16));
    assert_eq!(IqFormat::from_name("sc16"), Some(IqFormat::Ci16));
    assert_eq!(IqFormat::from_name("ci8"), Some(IqFormat::Cs8));
}

#[test]
fn format_from_name_cf32_le_alias() {
    assert_eq!(IqFormat::from_name("cf32_le"), Some(IqFormat::Cf32));
}

#[test]
fn format_unknown_is_none() {
    assert_eq!(IqFormat::from_name("nope"), None);
    assert_eq!(IqFormat::from_name(""), None);
}

#[test]
fn format_name_roundtrip() {
    for f in [
        IqFormat::Cf32,
        IqFormat::Cf64,
        IqFormat::Cu8,
        IqFormat::Cs8,
        IqFormat::Ci16,
        IqFormat::F32,
        IqFormat::I16,
    ] {
        assert_eq!(IqFormat::from_name(f.name()), Some(f));
    }
}

#[test]
fn load_cf32() {
    let b = cf32_bytes(&[1.0, 2.0, 3.0, 4.0]);
    let s = load_bytes(&b, IqFormat::Cf32).unwrap();
    assert_eq!(s.len(), 2);
    assert_relative_eq!(s[0].re, 1.0, epsilon = 1e-6);
    assert_relative_eq!(s[0].im, 2.0, epsilon = 1e-6);
    assert_relative_eq!(s[1].re, 3.0, epsilon = 1e-6);
}

#[test]
fn load_cf64() {
    let mut b = Vec::new();
    for v in [1.0f64, 2.0, 3.0, 4.0] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    let s = load_bytes(&b, IqFormat::Cf64).unwrap();
    assert_eq!(s.len(), 2);
    assert_relative_eq!(s[0].re, 1.0, epsilon = 1e-9);
    assert_relative_eq!(s[1].im, 4.0, epsilon = 1e-9);
}

#[test]
fn load_cu8_maps_full_scale() {
    let s = load_bytes(&[255, 255, 0, 0], IqFormat::Cu8).unwrap();
    assert_relative_eq!(s[0].re, 1.0, epsilon = 1e-6);
    assert_relative_eq!(s[0].im, 1.0, epsilon = 1e-6);
    assert_relative_eq!(s[1].re, -1.0, epsilon = 1e-6);
}

#[test]
fn load_cs8_maps_signed() {
    let s = load_bytes(&[127u8, 127, 128, 128], IqFormat::Cs8).unwrap();
    assert_relative_eq!(s[0].re, 127.0 / 128.0, epsilon = 1e-6);
    assert_relative_eq!(s[1].re, -1.0, epsilon = 1e-6);
}

#[test]
fn load_ci16_maps_signed() {
    let mut b = Vec::new();
    for v in [32767i16, 32767, -32768, -32768] {
        b.extend_from_slice(&i16le(v));
    }
    let s = load_bytes(&b, IqFormat::Ci16).unwrap();
    assert_eq!(s.len(), 2);
    assert_relative_eq!(s[0].re, 32767.0 / 32768.0, epsilon = 1e-6);
    assert_relative_eq!(s[1].im, -1.0, epsilon = 1e-6);
}

#[test]
fn load_f32_real() {
    let b = cf32_bytes(&[1.0, 2.0]);
    let s = load_bytes(&b, IqFormat::F32).unwrap();
    assert_eq!(s.len(), 2);
    assert_relative_eq!(s[0].re, 1.0, epsilon = 1e-6);
    assert_relative_eq!(s[0].im, 0.0);
}

#[test]
fn load_i16_real() {
    let mut b = Vec::new();
    for v in [16384i16, -16384] {
        b.extend_from_slice(&i16le(v));
    }
    let s = load_bytes(&b, IqFormat::I16).unwrap();
    assert_eq!(s.len(), 2);
    assert_relative_eq!(s[0].re, 0.5, epsilon = 1e-6);
    assert_relative_eq!(s[1].re, -0.5, epsilon = 1e-6);
}

#[test]
fn empty_bytes_error() {
    assert!(load_bytes(&[], IqFormat::Cf32).is_err());
    assert!(load_bytes(&[], IqFormat::Cu8).is_err());
}

#[test]
fn truncated_cf32_error() {
    assert!(load_bytes(&[0u8; 7], IqFormat::Cf32).is_err());
}

#[test]
fn truncated_cf64_error() {
    assert!(load_bytes(&[0u8; 15], IqFormat::Cf64).is_err());
}

#[test]
fn truncated_ci16_error() {
    assert!(load_bytes(&[0u8; 3], IqFormat::Ci16).is_err());
}

#[test]
fn truncated_f32_error() {
    assert!(load_bytes(&[0u8; 3], IqFormat::F32).is_err());
}

#[test]
fn odd_cu8_drops_trailing_byte() {
    let s = load_bytes(&[255, 0, 128], IqFormat::Cu8).unwrap();
    assert_eq!(s.len(), 1);
}

#[test]
fn iqdata_basics() {
    let d = IqData {
        samples: vec![Complex::new(1.0, 2.0), Complex::new(3.0, 4.0)],
        sample_rate: Some(2.0),
        center_freq: Some(1e9),
        format: "cf32".to_string(),
    };
    assert_eq!(d.n_samples(), 2);
    assert_eq!(d.duration_s(), Some(1.0));
    assert_eq!(d.interleaved(), vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn iqdata_no_rate_has_no_duration() {
    let d = IqData {
        samples: vec![Complex::new(0.0, 0.0)],
        sample_rate: None,
        center_freq: None,
        format: "cf32".to_string(),
    };
    assert_eq!(d.duration_s(), None);
}

#[cfg(feature = "native")]
#[test]
fn load_file_infers_cf32_and_reads_companion_json() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("cap.raw");
    std::fs::write(&path, cf32_bytes(&[1.0, 2.0, 3.0, 4.0])).unwrap();
    std::fs::write(
        dir.path().join("cap.json"),
        r#"{"sample_rate_hz":1000000.0,"center_freq_hz":1200000000.0}"#,
    )
    .unwrap();

    let d = load_file(&path, None).unwrap();
    assert_eq!(d.samples.len(), 2);
    assert_eq!(d.sample_rate, Some(1_000_000.0));
    assert_eq!(d.center_freq, Some(1_200_000_000.0));
    assert_eq!(d.format, "cf32");
}

#[cfg(feature = "native")]
#[test]
fn load_file_without_metadata_has_none() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("cap.cf32");
    std::fs::write(&path, cf32_bytes(&[1.0, 0.0])).unwrap();
    let d = load_file(&path, None).unwrap();
    assert_eq!(d.samples.len(), 1);
    assert_eq!(d.sample_rate, None);
    assert_eq!(d.center_freq, None);
}

#[cfg(feature = "native")]
#[test]
fn load_file_explicit_format_overrides_extension() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("cap.bin");
    std::fs::write(&path, [255u8, 0, 128, 128]).unwrap();
    let d = load_file(&path, Some(IqFormat::Cu8)).unwrap();
    assert_eq!(d.samples.len(), 2);
    assert_eq!(d.format, "cu8");
}

#[cfg(feature = "native")]
#[test]
fn load_file_missing_errors() {
    let dir = tempfile::tempdir().unwrap();
    assert!(load_file(&dir.path().join("nope.cf32"), None).is_err());
}

#[test]
fn c_u8_midscale_is_zero() {
    let s = load_bytes(&[127u8, 128], IqFormat::Cu8).unwrap();
    assert_relative_eq!(s[0].re, (127.0 - 127.5) / 127.5, epsilon = 1e-6);
}

#[test]
fn load_cs8_negative_imag() {
    let s = load_bytes(&[0u8, 128], IqFormat::Cs8).unwrap();
    assert_relative_eq!(s[0].re, 0.0);
    assert_relative_eq!(s[0].im, -1.0, epsilon = 1e-6);
}

#[test]
fn iqdata_center_freq_preserved() {
    let d = IqData {
        samples: vec![Complex::new(0.0, 0.0)],
        sample_rate: Some(2.4e6),
        center_freq: Some(11.7e9),
        format: "cf32".to_string(),
    };
    assert_eq!(d.center_freq, Some(11.7e9));
    assert_eq!(d.sample_rate, Some(2.4e6));
}
