//! Multi-format IQ loader (bytes-based, WASM friendly).
//!

use anyhow::{bail, Result};
use num_complex::Complex;
#[cfg(feature = "native")]
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IqFormat {
    Cf32,
    Cf64,
    Cu8,
    Cs8,
    Ci16,
    Ci8,
    F32,
    I16,
}

impl IqFormat {
    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "cf32" | "fc32" | "raw" | "complex" | "cf32_le" => Some(Self::Cf32),
            "cf64" => Some(Self::Cf64),
            "cu8" => Some(Self::Cu8),
            "cs8" | "ci8" => Some(Self::Cs8),
            "ci16" | "s16" | "sc16" => Some(Self::Ci16),
            "f32" | "rf32" => Some(Self::F32),
            "i16" | "ri16" => Some(Self::I16),
            _ => None,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Cf32 => "cf32",
            Self::Cf64 => "cf64",
            Self::Cu8 => "cu8",
            Self::Cs8 => "cs8",
            Self::Ci16 => "ci16",
            Self::Ci8 => "ci8",
            Self::F32 => "f32",
            Self::I16 => "i16",
        }
    }
}

/// Loaded IQ with metadata.
pub struct IqData {
    pub samples: Vec<Complex<f64>>,
    pub sample_rate: Option<f64>,
    pub center_freq: Option<f64>,
    pub format: String,
}

impl IqData {
    pub fn n_samples(&self) -> usize {
        self.samples.len()
    }

    pub fn duration_s(&self) -> Option<f64> {
        self.sample_rate.map(|fs| self.samples.len() as f64 / fs)
    }

    /// Interleaved [re, im, re, im, ...] representation.
    pub fn interleaved(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.samples.len() * 2);
        for z in &self.samples {
            out.push(z.re);
            out.push(z.im);
        }
        out
    }
}

fn f32_at(b: &[u8], i: usize) -> f32 {
    f32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]])
}

fn f64_at(b: &[u8], i: usize) -> f64 {
    f64::from_le_bytes([
        b[i],
        b[i + 1],
        b[i + 2],
        b[i + 3],
        b[i + 4],
        b[i + 5],
        b[i + 6],
        b[i + 7],
    ])
}

fn i16_at(b: &[u8], i: usize) -> i16 {
    i16::from_le_bytes([b[i], b[i + 1]])
}

/// Decode raw IQ bytes into complex samples.
pub fn load_bytes(bytes: &[u8], format: IqFormat) -> Result<Vec<Complex<f64>>> {
    let out: Vec<Complex<f64>> = match format {
        IqFormat::Cf32 => bytes
            .chunks_exact(8)
            .map(|c| Complex::new(f32_at(c, 0) as f64, f32_at(c, 4) as f64))
            .collect(),
        IqFormat::Cf64 => bytes
            .chunks_exact(16)
            .map(|c| Complex::new(f64_at(c, 0), f64_at(c, 8)))
            .collect(),
        IqFormat::Cu8 => bytes
            .chunks_exact(2)
            .map(|c| Complex::new((c[0] as f64 - 127.5) / 127.5, (c[1] as f64 - 127.5) / 127.5))
            .collect(),
        IqFormat::Cs8 | IqFormat::Ci8 => bytes
            .chunks_exact(2)
            .map(|c| Complex::new(c[0] as i8 as f64 / 128.0, c[1] as i8 as f64 / 128.0))
            .collect(),
        IqFormat::Ci16 => bytes
            .chunks_exact(4)
            .map(|c| Complex::new(i16_at(c, 0) as f64 / 32768.0, i16_at(c, 2) as f64 / 32768.0))
            .collect(),
        IqFormat::F32 => bytes
            .chunks_exact(4)
            .map(|c| Complex::new(f32_at(c, 0) as f64, 0.0))
            .collect(),
        IqFormat::I16 => bytes
            .chunks_exact(2)
            .map(|c| Complex::new(i16_at(c, 0) as f64 / 32768.0, 0.0))
            .collect(),
    };

    if out.is_empty() {
        bail!("no complete samples for format {}", format.name());
    }
    Ok(out)
}

/// Load an IQ file from disk (native only).
#[cfg(feature = "native")]
pub fn load_file(path: &Path, format: Option<IqFormat>) -> Result<IqData> {
    let bytes = std::fs::read(path)?;
    let fmt = match format {
        Some(f) => f,
        None => path
            .extension()
            .and_then(|e| e.to_str())
            .and_then(IqFormat::from_name)
            .unwrap_or(IqFormat::Cf32),
    };
    let samples = load_bytes(&bytes, fmt)?;

    // Companion JSON metadata
    let mut sample_rate = None;
    let mut center_freq = None;
    let meta_path = path.with_extension("json");
    if let Ok(text) = std::fs::read_to_string(&meta_path) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
            sample_rate = v.get("sample_rate_hz").and_then(|x| x.as_f64());
            center_freq = v.get("center_freq_hz").and_then(|x| x.as_f64());
        }
    }

    Ok(IqData {
        samples,
        sample_rate,
        center_freq,
        format: fmt.name().to_string(),
    })
}
