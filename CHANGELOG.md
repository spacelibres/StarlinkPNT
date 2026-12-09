# Changelog

All notable changes to **StarlinkPNT** are documented in this file.

Versioning follows `MAJOR.MINOR.PATCH` starting from `0.0.0`; every release
increments the smallest component. Each release ships with a Git tag
`vMAJOR.MINOR.PATCH`.

## [0.1.6] — 2026-12-09

### Fixed

- Cache-busting for the WASM package. `product.js`, `app.js`, `selftest.html`
  and the generated WASM URL now carry `?v=<version>`, and Caddy no longer marks
  `/pkg/*` as immutable. Browsers can no longer keep an old WASM build.

## [0.1.5] — 2026-12-09

### Fixed

- Kept the StarlinkPNT wordmark next to the logo in the header; only the
  "Signals of Opportunity" tagline and version moved to the footer.

## [0.1.4] — 2026-12-09

### Changed

- Moved the StarlinkPNT wordmark, subtitle and version from the header to the
  footer. The header now shows only the logo.

## [0.1.3] — 2026-12-09

### Added

- `scripts/release.sh`: release guard that refuses to tag an unchanged commit,
  checks the `Cargo.toml` version and `CHANGELOG.md` entry, then creates and
  pushes the `vX.Y.Z` tag.

### Changed

- No positioning algorithm changes in this release.

## [0.1.2] — 2026-12-09

### Changed

- Formalized the VPS deployment pipeline as 0.1.2. No positioning algorithm
  changes in this release.

### Added

- `deploy/` reference files: Caddy site config, systemd webhook service,
  deploy script and webhook receiver.
- GitHub push-to-deploy webhook for `starlinkpnt.com`.

## [0.1.1] — 2026-12-09

### Changed

- Rebranded the project as **StarlinkPNT** (https://starlinkpnt.com).
- Moved the Rust crate from `rust/` to the repository root.
- Renamed the crate, library and binary to `starlinkpnt`; the WASM package is
  now `starlinkpnt_wasm`.
- Unified the web UI with the spacelibre visual identity: midnight navy
  `#002044`, orbit blue `#007BFF`, deep background `#071424`, cloud white
  `#F2F6FC`, Arial Bold display type and Consolas metadata.
- Updated README, algorithm notes and hardware guide for the new layout, name
  and domain.

### Added

- StarlinkPNT logo and favicon assets under `web/assets/`.
- Repository and homepage metadata in `Cargo.toml`.
- Release policy: changelog entry plus `vX.Y.Z` tag for every release.
- Data-driven TDOA uncertainty from sub-window scatter.
- Weighted least-squares covariance with formal horizontal/vertical 1-sigma.
- Doppler-difference compensation before correlation.
- Orbit-assisted OFDM ambiguity resolution.
- RAIM-style measurement rejection and product-facing quality/recommendation.
- Accuracy calibration example and Monte-Carlo validation test.

### Removed

- The legacy implementation, its tests, CI workflow and related configuration.
