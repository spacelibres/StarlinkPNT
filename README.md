<p align="center">
  <img src="web/assets/leosop-horizontal-primary.svg?v=0.1.13" width="240" alt="LeoSOP" />
</p>

<h1 align="center">LeoSOP</h1>

<p align="center">
  A <a href="https://spacelibre.cn">spacelibre</a> project ·
  passive positioning using LEO downlink signals as signals of opportunity
  (TDOA + Doppler). All numerical work runs in Rust/WASM.
</p>

<p align="center">
  <a href="https://leosop.com">leosop.com</a> ·
  <a href="https://github.com/spacelibres/LeoSOP">GitHub</a>
</p>

## What it is

LeoSOP turns LEO downlink signals into a positioning solution:

- **Orbit** — TLE + SGP4 gives the satellite position and velocity.
- **Signal** — IQ analysis, OFDM structure, Doppler extraction and cross-correlation.
- **TDOA** — the arrival-time difference between two stations gives a range difference;
  several satellites intersect to give a position.
- **Accuracy** — data-driven measurement uncertainty is propagated through a weighted
  least-squares covariance to a formal horizontal/vertical 1-sigma.
- **Product** — a focused web page reports position, accuracy, quality and a short
  recommendation; algorithm diagnostics live on a separate page.

## Product web app

- **`web/index.html`** — end-user page: station coordinates + signal conditions →
  **position + accuracy + quality + recommendation** and a map. It calls one
  high-level WASM function, `localize_demo`.
- **`web/advanced.html`** — developer console (11 tabs: spectrum, EKF, carrier phase,
  tomography, 3D globe, …).
- **`web/selftest.html`** — WASM smoke test across the exported API.

The pipeline applies, entirely inside Rust/WASM:

1. **Doppler-difference compensation** before correlation (one FFT estimates
   `f_a - f_b` after a-priori delay alignment), removing gross TDOA outliers.
2. **Orbit-assisted ambiguity resolution** inside ±0.4 OFDM symbol periods of the
   TLE-predicted TDOA, suppressing cyclic-prefix ambiguity.
3. **Data-driven measurement uncertainty** from sub-window scatter (standard error
   of the per-window TDOA estimates).
4. **Robust gating** of weak-correlation and large-scatter measurements, plus
   residual-based (RAIM-style) fault rejection with studentized residuals.
   A fix is only reported when at least **five** measurements survive gating:
   four unknowns need four observations and the fifth leaves a residual to check.
5. **Weighted least-squares covariance** with `1/sigma^2` weights, rotated to ENU.
   The headline is a conservative **95% horizontal radius (3 sigma)**; the
   underlying horizontal/vertical 1-sigma values are shown in the details.

Calibration is validated empirically (`examples/accuracy_calibration.rs` and an
ignored Monte-Carlo test): the median of `|error| / sigma` is about 0.8 (the
estimate is deliberately conservative) and the 3-sigma radius covers about 98% of
trials, while the Gaussian 2.45-sigma radius covers about 94–95%. The estimate
covers measurement noise and residual mismatch **but not ephemeris error** — a
stale TLE will dominate real-world accuracy and must be refreshed before
deployment.

## Quick start

```bash
export PATH="$HOME/.cargo/bin:$PATH"

# native CLI
cargo test
cargo run -- info
cargo run -- sim-tdoa --lat 59.92 --lon 10.79 --ref-lat 59.66 --ref-lon 10.77 --n-sats 12
cargo run -- sim-e2e --n-sats 8 --snr-db 15

# WASM package + local server
./build-wasm.sh
npx --yes http-server web -p 8080 -a 127.0.0.1
# open http://127.0.0.1:8080
```

Prerequisites for WASM: `rustup target add wasm32-unknown-unknown` and `wasm-pack`.

## WASM API (`src/wasm_api.rs`)

| Function | Purpose |
|---|---|
| `version()` | crate version |
| `bundled_tle()` | embedded 10-satellite demo TLE |
| `ecef_to_latlon(x,y,z)` | ECEF → (lat, lon, alt) |
| `demo_tdoa_case(n, noise_ns, seed)` | generate satellite geometry + noisy TDOA |
| `solve_tdoa(sat_positions, reference, tdoa_ns)` | damped Gauss-Newton TDOA solver + DOP |
| `cross_correlate(iq_a, iq_b, fs, max_lag)` | FFT cross-correlation TDOA |
| `doppler_from_tle(...)` | SGP4 Doppler prediction |
| `visible_from_tle(...)` | visible satellites from TLE text |
| `passes_from_tle(...)` | pass prediction from TLE text |
| `simulate_e2e(n, snr_db, seed)` | full OFDM IQ → TDOA → position pipeline |
| `monte_carlo_snr(...)` | SNR sweep accuracy analysis |
| `iq_psd(iq, fs, nfft)` | Welch PSD (Hann, 50% overlap) |
| `decode_iq(bytes, format, max)` | decode cf32/cf64/cu8/cs8/ci16/f32/i16 bytes |
| `iq_waterfall(...)` | spectrogram (flat power matrix) |
| `iq_peaks(...)` | peak detection (3 dB BW, SNR) |
| `iq_quality(...)` | IQ stats, spectral quality, EVM |
| `iq_detect(...)` | spectral tracking + LEO classification |
| `iq_ofdm(...)` | CP autocorrelation, symbol/CP, subcarrier spacing |
| `iq_doppler_extract(...)` | sliding-FFT Doppler tracking |
| `simulate_full_ekf(...)` | full multi-state EKF (dynamic state layout) |
| `simulate_ambiguity(...)` | carrier-phase ambiguity resolution |
| `troposphere_delay`, `iono_delay` | atmosphere delay calculators |
| `ionex_summary`, `ionex_tec_at` | IONEX TEC map parsing/interpolation |
| `tomography_simulate(...)` | 3D wet-refractivity tomography |
| `constellation_frames(...)` | ECEF frames for the 3D globe |
| `localize_demo(...)` | **product API**: coordinates + scenario → position, accuracy, quality |

All arrays are copied into WASM linear memory; heavy loops (SGP4, FFT, least
squares, Monte Carlo) execute in Rust.

## Feature flags

| Feature | Enables |
|---|---|
| `native` (default) | CLI (`clap`), CelesTrak fetch (`ureq`) |
| `wasm` | `wasm-bindgen` exports, panic hook |

WASM builds use `--no-default-features --features wasm`, so no networking or
filesystem code is compiled in.

## Project layout

| Path | Contents |
|---|---|
| `src/` | Rust core: orbit, signal, TDOA, clock, GNSS, Kalman, pipeline |
| `tests/` | Rust integration tests |
| `web/` | Product page, developer console, WASM package, logo assets |
| `examples/` | Accuracy calibration tool |
| `data/` | Embedded demo TLE data |
| `docs/` | Algorithm and hardware notes |

## Versioning and releases

LeoSOP follows `MAJOR.MINOR.PATCH` (starting from `0.0.0`) and increments
the **smallest** component on every release. Every release must include:

1. an entry in [`CHANGELOG.md`](CHANGELOG.md), and
2. a Git tag named `vMAJOR.MINOR.PATCH` (for example `v0.1.13`).

Current version: **0.1.13**.

After committing the version bump and changelog entry, create and push the tag
with the release guard:

```bash
./scripts/release.sh 0.1.13
```

The script refuses to tag when the working tree is dirty, when the `Cargo.toml`
version or changelog entry does not match, or when `HEAD` is already tagged.

## Brand

The web app loads the vendored spacelibre VI stylesheet `web/vi.css`
(VI 1.5.34) and uses its topbar, rule-card, eyebrow, primary-button, table and
footer patterns. The LeoSOP lockup in `web/assets/leosop-horizontal-*.svg`
combines the official spacelibre planet/orbit icon (unchanged) with the LEOSOP
wordmark. Keep the 25% clear space, the 240 px (horizontal) / 48 px (icon)
minimum sizes and the electric-orbit palette, Arial/Consolas typography and
8 px spacing from [vi.spacelibre.cn](https://vi.spacelibre.cn/); do not stretch,
rotate, recolor or add effects to the mark.

### Themes

The header palette selector offers all six VI palettes: 01 电光轨道, 02 极光跃迁,
03 星云光谱, 04 太阳风暴, 05 深空绿洲 and 06 酸性未来. Each palette is generated
from the VI algorithm and updates the CSS tokens, the LeoSOP lockup, the map and
subsequently rendered charts. The selection is stored in `localStorage`.

## Disclaimer

LeoSOP is an independent research project. It is not affiliated with, endorsed
by, or sponsored by any satellite operator or device manufacturer.

## Links

- Website: [leosop.com](https://leosop.com)
- Repository: [github.com/spacelibres/LeoSOP](https://github.com/spacelibres/LeoSOP)
- Algorithm notes: [`docs/system-explained.md`](docs/system-explained.md)
- Hardware notes: [`docs/hardware-guide.md`](docs/hardware-guide.md)
