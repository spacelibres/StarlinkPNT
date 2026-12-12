# Changelog

All notable changes to **LeoSOP** are documented in this file.

Versioning follows `MAJOR.MINOR.PATCH` starting from `0.0.0`; every release
increments the smallest component. Each release ships with a Git tag
`vMAJOR.MINOR.PATCH`. Historical entries below keep their original dates; brand
references have been normalized to **LeoSOP**.

## [0.1.13] — 2026-12-12

### Added

- All six spacelibre VI palettes: 01 电光轨道, 02 极光跃迁, 03 星云光谱,
  04 太阳风暴, 05 深空绿洲 and 06 酸性未来. The token sets are generated from
  the VI palette algorithm and applied through a header selector.
- The LeoSOP lockup, footer mark and product map follow the selected palette;
  the choice persists in `localStorage`.
- Charts read their colors from the active CSS tokens when they are rendered.

### Changed

- Default dark tokens now match the exact electric-orbit dark roles:
  deep `#0D1721`, card `#1F2932`, line `#3F4851`, muted `#B1B7BD`,
  surface `#F1F5F9`, and black on-primary text.

## [0.1.12] — 2026-12-12

### Changed

- Result summaries now use the VI card surface and 24 px padding, matching the
  rule-card treatment used by the rest of the page.

## [0.1.11] — 2026-12-12

### Changed

- Vendored the spacelibre VI stylesheet (`web/vi.css`, VI 1.5.34) and rebuilt
  the web UI on its actual topbar, rule-card, eyebrow, primary-button, table and
  footer patterns instead of a hand-made approximation.
- The header now uses the VI topbar with brand version metadata and the VI
  responsive menu (48 px toggle plus nav sheet).
- Product cards use the VI 24 px rule-card surface with 32 px padding; sections
  use VI eyebrows and 32 px headings.
- Inputs, tables and footer follow the VI specs: 14 px controls, 16 px table
  body, spec-table cards, and the logo / metadata / back-to-top footer.
- Header, footer, README and Open Graph image keep the LeoSOP lockup introduced
  in 0.1.10.

## [0.1.10] — 2026-12-12

### Changed

- Replaced the spacelibre wordmark with a LeoSOP product lockup: the official
  planet/orbit icon is retained unchanged, while the wordmark reads `LEOSOP` in
  Arial Bold (`LEO` in the foreground color, `SOP` in the primary blue).
- Header, footer, README, Open Graph image and mobile icon now use the LeoSOP
  lockup.

## [0.1.9] — 2026-12-12

### Changed

- Adopted the spacelibre visual identity (vi.spacelibre.cn) across the web app.
  The official horizontal, reverse and icon logos replace the previous custom
  mark; the logo is never stretched, recolored, rotated or given effects.
- Logo sizing and clear space follow the manual: at least 240 px for the
  horizontal lockup, 48 px for the icon, and 25% of the logo height as clear
  space.
- Reworked the design tokens to the electric-orbit palette (`#007BFF` /
  `#FF3733` / `#F4F764` over `#071424`) and the 8 px spacing scale. Cards use
  a 24 px radius; controls use 12 px.
- Typography follows the manual: Arial Bold display type, 16 px Arial body text
  and Consolas metadata at 12–16 px.
- Chart and map series now use only the palette's primary, secondary, accent and
  success colors.
- Added the official SVG/PNG favicons, web-manifest icons and the VI primary as
  the browser theme color; added the footer logo and the LeoSOP product label.

### Fixed

- Each WASM build starts from a clean `web/pkg`, so a stale package with an old
  name can never be served alongside the current one.

## [0.1.8] — 2026-12-12

### Changed

- Renamed the project to **LeoSOP** and moved the public site to
  `https://leosop.com`.
- Renamed the crate, library, binary and WASM package to `leosop` /
  `leosop_wasm`; the CLI command is now `leosop`.
- Renamed the constellation constants and detector API: `LEO_ALTITUDE_M`,
  `LEO_ORBIT_RADIUS_M`, `leo_velocity_ms()`, `leo_orbital_period_s()`,
  `extract_leo_number()`, `classify_leo()`, `scan_for_leo()`,
  `is_leo_candidate`, `max_doppler_leo()`.
- Replaced the project logo and favicon with an original mark.
- Renamed TLE files and patterns (`leo_*.tle`), demo labels (`LEO-####`) and
  deployment paths (`/srv/leosop`, `/etc/leosop`, `leosop-webhook.service`,
  `leosop.caddy`).
- The TLE fetcher now uses CelesTrak's full active-satellite group instead of a
  vendor-specific group.
- Updated the documentation, web pages and package metadata for the new brand
  and domain.

### Fixed

- Removed all third-party constellation branding from the repository and the
  served site.

## [0.1.7] — 2026-12-09

### Added

- `TdoaSolution::leverage`: diagonal of the weighted hat matrix, used for
  studentized RAIM residuals.
- `PipelineResult::clock_bias_s` and `PipelineOptions::clock_offset_s`; a
  solved inter-station bias near the orbit-assisted search-window edge raises a
  synchronization warning instead of being trusted silently, and `sim-e2e`
  prints the solved bias.
- Regression tests: fewer than five usable measurements are refused, a known
  clock offset is recovered, RAIM keeps good measurements, leverage sums to the
  parameter count, Doppler compensation restores the correlation peak, and the
  windowed search rejects out-of-window ambiguity.
- The accuracy-calibration example reports Wilson 95% intervals and the number
  of refused trials.

### Changed

- The end-to-end pipeline now requires **at least five** measurements that pass
  the quality gates (four unknowns plus one redundancy) and fails with an
  actionable message instead of re-admitting rejected measurements.
- Reported quality is downgraded when the a-posteriori variance factor is above
  3, i.e. when residuals are larger than the measurement-noise model predicts.
- TDOA uncertainty is floored at a quarter of a sample period (was 1%) to cover
  the parabolic peak-interpolation bias that sub-window scatter cannot see.
- The solver only reports convergence when the relative step criterion is met;
  the pipeline refuses to publish a non-converged fix.
- The product page note and the advanced end-to-end control state the
  five-satellite minimum.
- Accuracy documentation now matches the calibration: the 3-sigma radius covers
  about 98% of trials (2.45 sigma about 94-95%), and the median
  `|error| / sigma` is about 0.8.

### Fixed

- Simulated two-station IQ applies only the differential delay and slices both
  recordings after the larger delay, so the circular wrap of the fractional-delay
  filter can no longer leak into the correlation window.
- The FFT planner is cached per thread instead of being rebuilt for every
  correlation.
- `web/pkg/` (wasm-pack output) is ignored by Git, and `Cargo.lock` now carries
  the real crate version.
- The product page loads the 4.5 MB Plotly bundle only when the result map is
  drawn, and dead `leosop.com` header links were removed.

## [0.1.6] — 2026-12-09

### Fixed

- Cache-busting for the WASM package. `product.js`, `app.js`, `selftest.html`
  and the generated WASM URL now carry `?v=<version>`, and Caddy no longer marks
  `/pkg/*` as immutable. Browsers can no longer keep an old WASM build.

## [0.1.5] — 2026-12-09

### Fixed

- Kept the LeoSOP wordmark next to the logo in the header; only the
  "Signals of Opportunity" tagline and version moved to the footer.

## [0.1.4] — 2026-12-09

### Changed

- Moved the LeoSOP wordmark, subtitle and version from the header to the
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
- GitHub push-to-deploy webhook for `leosop.com`.

## [0.1.1] — 2026-12-09

### Changed

- Rebranded the project as **LeoSOP** (https://leosop.com).
- Moved the Rust crate from `rust/` to the repository root.
- Renamed the crate, library and binary to `leosop`; the WASM package is
  now `leosop_wasm`.
- Unified the web UI with the spacelibre visual identity: midnight navy
  `#002044`, orbit blue `#007BFF`, deep background `#071424`, cloud white
  `#F2F6FC`, Arial Bold display type and Consolas metadata.
- Updated README, algorithm notes and hardware guide for the new layout, name
  and domain.

### Added

- LeoSOP logo and favicon assets under `web/assets/`.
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
