# Starlink LEO-PNT

Passive positioning system using Starlink LEO communication signals as signals of opportunity.
TDOA/Doppler-based approach with reference stations, constellation clock estimation,
ionospheric tomography, carrier-phase positioning, and real-time dashboard.

## System Diagram

```mermaid
flowchart LR
    subgraph Input
        SDR[RTL-SDR / USRP]
        DISH[Starlink Dish gRPC]
        TLE[CelesTrak / Space-Track]
        NTRIP[Kartverket CPOS NTRIP]
    end

    subgraph Signal Processing
        IQ[IQ Recording]
        OFDM[Blind OFDM Analysis]
        DOP_EX[Doppler Extraction]
        CORR[Cross-Correlation]
    end

    subgraph Positioning Engine
        TDOA[TDOA Solver + DOP]
        EKF[Extended Kalman Filter]
        CLK[Clock Ensemble]
        CP[Carrier Phase λ]
    end

    subgraph Corrections
        TROPO[Troposphere ZTD]
        IONO[Ionosphere TEC]
        TOMO[3-D Tomography]
    end

    subgraph Orbit
        PROP[SGP4 Propagator]
        PASS[Pass Prediction]
        DOP_P[Doppler Prediction]
    end

    subgraph Recording
        REC[Recording Manager]
        SCHED[Pass Scheduler]
        BATCH[Batch Processor]
        SDB[Signal Database]
    end

    subgraph Output
        DASH[Web Dashboard]
        ANIM[3-D Globe Animation]
        CLI[CLI 29 commands]
        MC[Monte Carlo Analysis]
    end

    SDR --> IQ --> CORR --> TDOA
    IQ --> OFDM
    IQ --> DOP_EX
    SDR --> REC --> SDB
    PASS --> SCHED --> REC
    BATCH --> SDB
    TLE --> PROP --> PASS
    PROP --> DOP_P
    DISH --> DASH
    NTRIP --> TROPO
    NTRIP --> IONO --> TOMO
    TDOA --> EKF
    DOP_EX --> EKF
    CLK --> EKF
    TROPO --> EKF
    TOMO --> EKF
    CP --> EKF
    EKF --> DASH
    EKF --> CLI
    MC --> DASH
    SDB --> DASH
```

## Architecture

```
starlink_pnt/
├── core/                    # Constants, WGS84 coordinates, configuration
│   ├── __init__.py          # Physical & RF constants, StationConfig, SystemConfig
│   └── coordinates.py       # Geodetic↔ECEF↔ENU transforms
├── orbit/                   # Orbital mechanics
│   ├── tle.py               # CelesTrak TLE fetch & parse
│   ├── spacetrack.py        # Space-Track API client (OMM, TLE history)
│   ├── propagator.py        # SGP4 propagation → ECEF
│   ├── passes.py            # Visibility & pass prediction
│   └── doppler.py           # Doppler shift prediction
├── signal/                  # RF signal processing
│   ├── iq_recording.py      # IQ metadata, save/load
│   ├── iq_simulator.py      # OFDM IQ generator (QPSK, Doppler, delay, AWGN)
│   ├── iq_loader.py         # Multi-format IQ loader (cu8/cs8/ci16/cf32/WAV/SigMF/npy)
│   ├── spectrum.py          # Spectrum analysis (Welch PSD, waterfall, peak detection)
│   ├── detector.py          # Starlink signal detector (Doppler tracking, classification)
│   ├── recording.py         # Recording manager (session capture + SigMF)
│   ├── scheduler.py         # Pass-based auto-recording scheduler
│   ├── signal_db.py         # SQLite signal detection database
│   ├── batch.py             # Batch IQ file analysis + DB storage
│   ├── doppler_extract.py   # FFT & PLL Doppler extraction
│   ├── ofdm_analysis.py     # Blind CP/subcarrier/frame detection
│   └── sdr_capture.py       # RTL-SDR IQ capture interface
├── tdoa/                    # Time-difference-of-arrival engine
│   ├── correlator.py        # FFT cross-correlation, sub-sample refinement
│   └── solver.py            # Weighted LSQ hyperboloid intersection + DOP
├── clock/                   # Constellation clock estimation
│   └── estimator.py         # Per-satellite fit, inverse-variance ensemble
├── kalman.py                # EKF: 7-state (pos+vel+clock), TDOA & Doppler
├── kalman_full.py           # Full-state EKF (atmo + clock augmented)
├── carrier_phase.py         # Carrier-phase ambiguity resolution (LAMBDA)
├── gnss/                    # GNSS corrections (Norwegian network)
│   ├── ntrip.py             # NTRIP v1 client for Kartverket CPOS, RTCM3
│   ├── troposphere.py       # IGS ZTD, Niell mapping, Ku-band scaling
│   ├── ionosphere.py        # Klobuchar model, dual-freq TEC estimation
│   └── tomography.py        # 3-D ionospheric voxel tomography
├── dish/                    # Starlink dish interface
│   ├── monitor.py           # gRPC telemetry via yagrc reflection
│   └── logger.py            # JSONL telemetry recorder & analysis
├── validation.py            # Doppler/range cross-validation, TLE freshness
├── pipeline.py              # End-to-end: IQ → TDOA → position
├── monte_carlo.py           # Parameter sweeps: SNR, n_sats, baseline
├── viz/                     # Visualization
│   ├── plots.py             # Skyplot, Doppler, spectrogram (matplotlib)
│   ├── dashboard.py         # Real-time Plotly Dash dashboard (8 tabs)
│   └── animation.py         # 3-D constellation globe animation
├── docs/                    # Documentation
│   └── hardware-guide.md    # Hardware purchasing guide (3-stage)
├── data/                    # Runtime data
│   ├── geo/                 # Natural Earth coastline GeoJSON
│   └── tle/                 # Cached TLE files
└── cli.py                   # Click CLI (29 commands)
```

## Quick Start

```bash
pip install -e ".[dev]"

# System info
slpnt info

# TLE management
slpnt fetch-tle

# Current sky (Oslo)
slpnt visible --lat 59.92 --lon 10.79
slpnt skyplot --lat 59.92 --lon 10.79

# Pass prediction
slpnt passes --lat 59.92 --lon 10.79 --hours 6

# Doppler prediction (highest visible satellite)
slpnt doppler --lat 59.92 --lon 10.79

# TDOA simulation (single-shot)
slpnt sim-tdoa --lat 59.92 --lon 10.79 --ref-lat 59.66 --ref-lon 10.77 --n-sats 12

# EKF convergence simulation
slpnt sim-ekf --n-sats 10 --n-epochs 60 --noise-ns 5

# Full-state EKF (ionosphere + troposphere + clock)
slpnt sim-ekf-full --n-sats 10 --n-epochs 60

# End-to-end pipeline (IQ → cross-correlation → TDOA → position)
slpnt sim-e2e --n-sats 8 --snr-db 15

# Monte Carlo accuracy analysis
slpnt monte-carlo --sweep snr --n-trials 50

# Constellation clock estimation
slpnt sim-clock --n-sats 100

# NTRIP connection test (requires CPOS credentials)
slpnt ntrip-test

# IQ file info & analysis
slpnt iq-info recording.raw
slpnt iq-spectrum recording.raw --rate 2.4e6
slpnt iq-detect recording.raw --rate 2.4e6
slpnt iq-convert recording.cu8 output.sigmf --rate 2.4e6

# IQ capture (SDR or simulated)
slpnt iq-capture --mode sim --duration 1.0

# Record single capture → SigMF
slpnt record --duration 2 --freq 1.55e9 --rate 2.4e6

# Multi-capture recording session
slpnt record-session --captures 10 --interval 5 --duration 1

# Auto-schedule recording based on pass predictions
slpnt schedule --lat 52.0 --lon 21.0 --hours 6 --dry-run

# Batch-analyze a folder of IQ files
slpnt batch-analyze recordings/ --sample-rate 2.4e6 --db recordings/signals.db

# Query the signal database
slpnt signal-db --stats
slpnt signal-db --list-recordings --starlink-only
slpnt signal-db --export-csv signals.csv

# List recording sessions
slpnt list-sessions --dir recordings/

# Dish telemetry (requires Starlink local network)
slpnt dish-log --duration 60

# Space-Track TLE query (requires credentials)
slpnt spacetrack --norad-id 44713

# Real-time dashboard (opens http://localhost:8050)
slpnt dashboard

# 3-D constellation animation
slpnt animation --planes 6 --sats-per-plane 8
```

## Dashboard

Interactive Plotly Dash dashboard with 8 tabs:

| Tab | Content |
|---|---|
| Overview | KPI cards (satellites, PDOP, 3D error, clock σ) |
| Sky View | Polar plot of visible Starlink satellites |
| TDOA | Positioning scatter, residual histogram |
| EKF | Convergence curves, state covariance |
| E2E Pipeline | IQ → correlation → position waterfall |
| Atmosphere | Troposphere ZTD, ionosphere TEC maps |
| Monte Carlo | SNR / n_sats / baseline sweep charts |
| Spectrum / IQ | PSD, waterfall, time domain, peak detection |

```bash
slpnt dashboard              # default port 8050
slpnt dashboard --port 8051  # custom port
```

## 3-D Constellation Animation

Animated Plotly globe with Natural Earth coastlines (110 m resolution),
48 Starlink satellites across 6 orbital planes, and ground coverage footprints.
Camera rotation is preserved during playback.

```bash
slpnt animation
slpnt animation --frames 240 --save constellation.html
```

## Test Results

| Simulation | Result |
|---|---|
| TDOA (12 sats, 5 ns noise) | **1.21 m** 3D error |
| Constellation clock (100 sats) | **σ = 0.101 ns** (3 cm) |
| EKF convergence (10 sats, 60 epochs) | **1.37 m** final error |
| Test suite | **449 tests**, all passing |

## Accuracy Chain (Theoretical)

```
TLE only:         ~30 m   (fresh, <6h)
+ TDOA network:   ~3 m    (2+ stations, Ku-band)
+ Clock ensemble: ~1 m    (100+ sat constellation)
+ Tomography:     ~0.5 m  (atmospheric correction)
+ RTK atmo:       ~0.3 m  (GNSS network corrections)
+ Carrier phase:  ~3 cm   (phase ambiguity resolution)
```

## Norwegian GNSS Network

- **Kartverket CPOS** — real-time corrections (~180 stations, NTRIP)
- **Kartverket SATREF** — RINEX archives for post-processing
- **IGS stations** — OSLS (Oslo), TRDS (Trondheim), TROM (Tromsø), NYAL (Svalbard)

## Dependencies

- Python ≥ 3.10
- numpy, scipy, sgp4, skyfield, matplotlib, rich, click, requests
- Visualization: dash, plotly, dash-bootstrap-components
- Optional: grpcio + yagrc (dish), pyrtlsdr (RTL-SDR)

## Hardware

See [docs/hardware-guide.md](docs/hardware-guide.md) for a 3-stage equipment purchasing
plan (PLN ~350 for first tests → ~15,000 for production TDOA), with full reusability
between stages.
