"""Commissioning gains for the positional proportional controller."""

import pytest

from custom_components.adaptive_climate.adaptive.physics import (
    calculate_initial_control_pid,
    calculate_initial_pid,
    positional_initial_kp,
)


@pytest.mark.parametrize("relative", [0.01, 0.5, 0.99, 1.0, 2.0, 100.0])
def test_initial_kp_unit_equivalence_and_bounds(relative):
    kp_c = positional_initial_kp(relative, "°C")
    kp_f = positional_initial_kp(relative, "°F")
    assert 18 <= kp_c <= 90
    assert 10 <= kp_f <= 50
    assert kp_c == pytest.approx(kp_f * 1.8, abs=0.0001)


def test_bedroom_profile_has_useful_proportional_authority():
    kp = positional_initial_kp(0.99, "°F")
    assert kp == pytest.approx(19.8)
    assert kp * (71.5 - 69.4) == pytest.approx(41.58)


@pytest.mark.parametrize("heating_type", ["radiator", "convector", "floor_hydronic", "forced_air"])
def test_control_initialization_preserves_i_d_and_scales_p(heating_type):
    legacy_kp, ki, kd = calculate_initial_pid(2.0, heating_type)
    assert calculate_initial_control_pid(2.0, heating_type, temperature_unit="°F") == (
        positional_initial_kp(legacy_kp, "°F"), ki, kd
    )
