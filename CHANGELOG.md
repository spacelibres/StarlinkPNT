# Changelog

All notable changes to Starlink LEO-PNT are documented here.

## [0.1.0] — 2026-03-11

### Added

**Phase 1 — Core positioning engine**
- WGS84 coordinate transforms (geodetic ↔ ECEF ↔ ENU)
- CelesTrak TLE fetch & 3-line parser
- SGP4 propagation (TEME → ECEF via GMST)
- Satellite visibility & pass prediction
- Doppler shift prediction (Ku-band)
- FFT cross-correlation with sub-sample refinement
- Weighted least-squares TDOA solver + DOP metrics
- OFDM IQ simulator (QPSK, Doppler, delay, AWGN)
- Per-satellite clock fit & inverse-variance ensemble
- 7-state Extended Kalman Filter (pos + vel + clock)
- Doppler/range cross-validation module
- End-to-end pipeline (IQ → TDOA → position)
- Monte Carlo accuracy sweeps (SNR, n_sats, baseline)
- Matplotlib plots (skyplot, Doppler, spectrogram, scatter)
- Click CLI with 13 commands (`slpnt`)

**Phase 2 — Atmosphere & hardware**
- Niell troposphere mapping + IGS ZTD
- Klobuchar ionosphere model + dual-frequency TEC
- 3-D ionospheric voxel tomography
- Full-state EKF (9-state: pos + vel + clock + atmo)
- Carrier-phase ambiguity resolution (LAMBDA-style)
- NTRIP v1 client for Kartverket CPOS (RTCM3 parser)
- Space-Track API client (OMM, TLE history)
- RTL-SDR IQ capture interface
- Starlink dish gRPC monitor + JSONL telemetry logger

**Phase 3 — Visualization & integration**
- Plotly Dash web dashboard (7 tabs, KPI cards, dark theme)
- 3-D animated constellation globe (Natural Earth coastlines)
- 5 new CLI commands (dashboard, animation, iq-capture, spacetrack, sim-ekf-full)

**Phase 4 — Production readiness**
- README refresh (18 commands, 329 tests, dashboard/animation docs)
- `pyproject.toml`: added `[viz]` optional dependency group
- 106 new unit tests (orbit, signal, dish, GNSS, viz, Monte Carlo)
- This CHANGELOG
- GitHub Actions CI workflow
- Mermaid architecture diagram in README
