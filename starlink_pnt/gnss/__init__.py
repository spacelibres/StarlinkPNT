"""GNSS data sources: Kartverket CPOS/SATREF NTRIP, IGS, EUREF.

Kartverket CPOS — Norwegian CORS Network:
  - ~180 GNSS reference stations covering all of Norway
  - CPOS: cm-level RTK corrections (RTCM3.x)
  - SATREF: static/post-processing reference data (RINEX)
  - DPOS: dm-level DGNSS corrections
  - NTRIP caster: cpos.kartverket.no:2101
  - Registration: https://www.kartverket.no/en/on-land/posisjon/cpos

IGS (International GNSS Service):
  - Global GNSS products: orbits, clocks, troposphere, ionosphere
  - ZTD (Zenith Total Delay) at ~300 stations worldwide

EUREF Permanent GNSS Network:
  - European CORS network
  - Troposphere products (ZTD, gradients)

This module provides:
  1. NTRIP client for streaming RTCM3 corrections from CPOS
  2. SATREF RINEX data download
  3. ZTD download from Kartverket / IGS
  4. TEC (Total Electron Content) maps from IGS
"""
