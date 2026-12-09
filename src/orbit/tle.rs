//! TLE fetching, parsing and management.
//!

use anyhow::{bail, Context, Result};
use chrono::{DateTime, Duration, NaiveDate, TimeZone, Utc};
use std::fs;
use std::path::{Path, PathBuf};

use crate::core;

/// Parse 3-line TLE text. Returns (name, line1, line2) tuples.
pub fn parse_tle_text(text: &str) -> Vec<(String, String, String)> {
    let lines: Vec<&str> = text
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty())
        .collect();

    let mut entries = Vec::new();
    let mut i = 0usize;
    while i + 2 < lines.len() {
        if lines[i + 1].starts_with("1 ") && lines[i + 2].starts_with("2 ") {
            entries.push((
                lines[i].to_string(),
                lines[i + 1].to_string(),
                lines[i + 2].to_string(),
            ));
            i += 3;
        } else {
            i += 1;
        }
    }
    entries
}

/// Parse a 3-line TLE file. Returns (name, line1, line2) tuples.
pub fn parse_tle_file(filepath: &Path) -> Result<Vec<(String, String, String)>> {
    let text = fs::read_to_string(filepath)
        .with_context(|| format!("failed to read TLE file {}", filepath.display()))?;
    Ok(parse_tle_text(&text))
}

/// Find the most recent `starlink_*.tle` file in the TLE directory.
pub fn get_latest_tle(tle_dir: Option<&Path>) -> Option<PathBuf> {
    let dir = tle_dir.map(Path::to_path_buf).unwrap_or_else(core::tle_dir);
    let entries = fs::read_dir(dir).ok()?;

    let mut files: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(|n| n.starts_with("starlink_") && n.ends_with(".tle"))
                .unwrap_or(false)
        })
        .collect();
    files.sort();
    files.pop()
}

/// Extract NORAD catalog ID from TLE line 1.
pub fn extract_norad_id(line1: &str) -> Result<i32> {
    if line1.len() < 7 {
        bail!("TLE line 1 too short");
    }
    line1[2..7]
        .trim()
        .parse::<i32>()
        .context("invalid NORAD id in TLE line 1")
}

/// Extract Starlink number from name (e.g. `STARLINK-1234` -> 1234).
pub fn extract_starlink_number(name: &str) -> Option<i32> {
    let upper = name.to_uppercase();
    let idx = upper.find("STARLINK-")? + "STARLINK-".len();
    let digits: String = upper[idx..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse().ok()
}

/// Parse the TLE epoch from line 1 as a UTC datetime.
pub fn tle_epoch(line1: &str) -> Result<DateTime<Utc>> {
    if line1.len() < 32 {
        bail!("TLE line 1 too short to contain an epoch");
    }
    let yy: i32 = line1[18..20]
        .trim()
        .parse()
        .context("invalid TLE epoch year")?;
    let doy: f64 = line1[20..32]
        .trim()
        .parse()
        .context("invalid TLE epoch day")?;
    let year = if yy < 57 { 2000 + yy } else { 1900 + yy };

    let base = NaiveDate::from_ymd_opt(year, 1, 1)
        .context("invalid TLE epoch date")?
        .and_hms_opt(0, 0, 0)
        .unwrap();
    let seconds = (doy - 1.0) * 86_400.0;
    Ok(Utc.from_utc_datetime(&base) + Duration::milliseconds((seconds * 1000.0).round() as i64))
}

/// Fetch current Starlink TLE from CelesTrak. Returns path to saved file.
#[cfg(feature = "native")]
pub fn fetch_tle_celestrak(output_dir: Option<&Path>) -> Result<PathBuf> {
    let out_dir = output_dir
        .map(Path::to_path_buf)
        .unwrap_or_else(core::tle_dir);
    fs::create_dir_all(&out_dir)
        .with_context(|| format!("failed to create {}", out_dir.display()))?;

    eprintln!("Fetching Starlink TLE from CelesTrak...");
    let resp = ureq::get(core::TLE_CELESTRAK_URL)
        .call()
        .context("CelesTrak request failed")?;
    let text = resp
        .into_string()
        .context("failed to read CelesTrak response")?;

    let timestamp = Utc::now().format("%Y%m%d_%H%M%S").to_string();
    let filepath = out_dir.join(format!("starlink_{timestamp}.tle"));
    fs::write(&filepath, &text)
        .with_context(|| format!("failed to write {}", filepath.display()))?;

    let n_sats = text.matches("\n1 ").count();
    eprintln!(
        "Saved {n_sats} Starlink TLE entries to {}",
        filepath.display()
    );
    Ok(filepath)
}
