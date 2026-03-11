"""Constellation clock estimation module.

Starlink satellites carry free-running clocks (not as stable as GNSS atomic clocks).
This module estimates and models individual satellite clock offsets using:
1. Statistical averaging of many satellites' clocks
2. Thermal orbital cycle model: δt(t) = a0 + a1·Δt + a2·Δt² + a3·sin(ω_T·t + φ_T)
3. Blind correction (Nalepa/AGH) — multi-channel self-calibration
"""
