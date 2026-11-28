"""Commissioning and measured-plant proportional tuning.

All model calculations use temperature differences in kelvin, hours and
percentage-point output. Convert to native temperature units at the boundary.
No legacy proportional gain is an input to this model.
"""

from __future__ import annotations

import math

# Explicit commissioning policy, not an inferred or measured plant property.
DEFAULT_BAND_K = 2.0
MIN_BAND_K = 2.0
MAX_BAND_K = 5.0

# Nominal effective thermal capacitance per unit floor area. This is a
# deliberately exposed model prior, not the thermal capacitance of a real zone.
NOMINAL_CAPACITANCE_J_M2_K = 80_000.0
# Design response times, chosen by actuator/thermal-system class (hours).
RESPONSE_HOURS = {
    "floor_hydronic": 2.0,
    "radiator": 0.75,
    "convector": 0.5,
    "forced_air": 0.5,
}


def gain_from_band(band_k: float, temperature_unit: str = "°C") -> float:
    """Convert a proportional band in kelvin to percentage points/native degree."""
    if not math.isfinite(band_k) or band_k <= 0:
        raise ValueError("Proportional band must be positive and finite")
    return 100.0 / band_k * (5.0 / 9.0 if temperature_unit == "°F" else 1.0)


def gain_from_plant(
    full_power_rate_k_h: float,
    delay_hours: float,
    response_hours: float,
    temperature_unit: str = "°C",
) -> float:
    """Integrating-plant IMC proportional gain; rate is incremental, not net rise."""
    if not all(math.isfinite(v) for v in (full_power_rate_k_h, delay_hours, response_hours)):
        raise ValueError("Plant parameters must be finite")
    if full_power_rate_k_h <= 0 or delay_hours < 0 or response_hours <= 0:
        raise ValueError("Invalid plant parameters")
    return gain_from_band(full_power_rate_k_h * (response_hours + delay_hours), temperature_unit)


def commissioning_kp(
    heating_type: str,
    area_m2: float | None = None,
    max_power_w: float | None = None,
    *,
    temperature_unit: str = "°C",
) -> float:
    """Initial P gain from an explicit band or a nominal thermal-capacitance model.

    Known area and delivered thermal power permit a nominal rate estimate
    P/C. Without both, use the documented fallback band. Bound the initial
    gain because the effective capacitance and delay are not yet identified.
    """
    band = DEFAULT_BAND_K
    if (
        area_m2 is not None
        and max_power_w is not None
        and math.isfinite(area_m2)
        and math.isfinite(max_power_w)
        and area_m2 > 0
        and max_power_w > 0
    ):
        capacitance = area_m2 * NOMINAL_CAPACITANCE_J_M2_K
        rate = 3600.0 * max_power_w / capacitance
        band = rate * RESPONSE_HOURS.get(heating_type, RESPONSE_HOURS["radiator"])
    band = min(MAX_BAND_K, max(MIN_BAND_K, band))
    return round(gain_from_band(band, temperature_unit), 4)
