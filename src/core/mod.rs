//! Physical constants and system configuration.
//!

use std::path::PathBuf;

pub mod coordinates;

// --- Physical constants ---
pub const C: f64 = 299_792_458.0; // Speed of light [m/s]
pub const EARTH_RADIUS_M: f64 = 6_371_000.0; // Mean Earth radius [m]
pub const EARTH_MU: f64 = 3.986004418e14; // Earth gravitational parameter [m^3/s^2]
pub const EARTH_J2: f64 = 1.08263e-3; // Earth J2 oblateness coefficient
pub const EARTH_ROTATION_RATE: f64 = 7.2921159e-5; // Earth rotation rate [rad/s]

// --- Starlink constellation ---
pub const STARLINK_ALTITUDE_M: f64 = 550_000.0; // Nominal orbit altitude [m]
pub const STARLINK_ORBIT_RADIUS_M: f64 = EARTH_RADIUS_M + STARLINK_ALTITUDE_M;

/// Orbital period [s]. `f64::sqrt` is not const, so this is a function.
pub fn starlink_orbital_period_s() -> f64 {
    2.0 * std::f64::consts::PI * (STARLINK_ORBIT_RADIUS_M.powi(3) / EARTH_MU).sqrt()
}

/// Orbital velocity [m/s] (~7.59 km/s).
pub fn starlink_velocity_ms() -> f64 {
    (EARTH_MU / STARLINK_ORBIT_RADIUS_M).sqrt()
}

// --- RF parameters ---
pub const KU_BAND_MIN_HZ: f64 = 10.7e9;
pub const KU_BAND_MAX_HZ: f64 = 12.75e9;
pub const KU_BAND_CENTER_HZ: f64 = 11.7e9;
pub const KU_WAVELENGTH_M: f64 = C / KU_BAND_CENTER_HZ; // ~2.56 cm

// LNB parameters (Universal Ku-band LNB)
pub const LNB_LO_LOW_HZ: f64 = 9.75e9;
pub const LNB_LO_HIGH_HZ: f64 = 10.6e9;
pub const LNB_IF_MIN_HZ: f64 = 950e6;
pub const LNB_IF_MAX_HZ: f64 = 2150e6;

// --- USRP B210 parameters ---
pub const USRP_B210_BW_HZ: f64 = 56e6;
pub const USRP_B210_SAMPLE_RATE: f64 = 61.44e6;
pub const USRP_B210_FREQ_MIN_HZ: f64 = 70e6;
pub const USRP_B210_FREQ_MAX_HZ: f64 = 6e9;

// --- TLE sources ---
pub const TLE_CELESTRAK_URL: &str =
    "https://celestrak.org/NORAD/elements/gp.php?GROUP=starlink&FORMAT=tle";
pub const TLE_SPACETRACK_URL: &str = "https://www.space-track.org";

// --- Paths ---
/// Compile-time project root (Cargo manifest directory).
pub fn project_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

pub fn data_dir() -> PathBuf {
    project_root().join("data")
}

pub fn tle_dir() -> PathBuf {
    data_dir().join("tle")
}

pub fn iq_dir() -> PathBuf {
    data_dir().join("iq")
}

pub fn results_dir() -> PathBuf {
    data_dir().join("results")
}

/// Reference station configuration.
#[derive(Debug, Clone)]
pub struct StationConfig {
    pub name: String,
    pub lat_deg: f64,
    pub lon_deg: f64,
    pub alt_m: f64,
    pub has_gpsdo: bool,
    pub has_rtk: bool,
    pub usrp_center_freq_hz: f64,
    pub usrp_sample_rate: f64,
    pub usrp_gain_db: f64,
}

impl StationConfig {
    pub fn new(name: impl Into<String>, lat_deg: f64, lon_deg: f64) -> Self {
        Self {
            name: name.into(),
            lat_deg,
            lon_deg,
            alt_m: 0.0,
            has_gpsdo: true,
            has_rtk: true,
            usrp_center_freq_hz: 1.55e9,
            usrp_sample_rate: 56e6,
            usrp_gain_db: 40.0,
        }
    }
}

impl Default for StationConfig {
    fn default() -> Self {
        Self::new("station_a", 59.92, 10.79)
    }
}

/// Overall system configuration.
#[derive(Debug, Clone)]
pub struct SystemConfig {
    pub stations: Vec<StationConfig>,
    pub min_elevation_deg: f64,
    pub tdoa_correlation_window_s: f64,
    pub doppler_integration_s: f64,
    pub tle_max_age_hours: f64,
}

impl Default for SystemConfig {
    fn default() -> Self {
        Self {
            stations: Vec::new(),
            min_elevation_deg: 10.0,
            tdoa_correlation_window_s: 1e-3,
            doppler_integration_s: 1.0,
            tle_max_age_hours: 24.0,
        }
    }
}
