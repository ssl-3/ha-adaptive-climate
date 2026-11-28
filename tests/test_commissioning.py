"""Unit-invariant commissioning, independent of legacy proportional gains."""

import pytest

from custom_components.adaptive_climate.adaptive.commissioning import (
    commissioning_kp,
    gain_from_band,
    gain_from_plant,
)


@pytest.mark.parametrize("kind", ["floor_hydronic", "radiator", "convector", "forced_air"])
def test_fallback_proportional_band(kind):
    assert commissioning_kp(kind) == 50.0
    assert commissioning_kp(kind, temperature_unit="°F") == pytest.approx(100 / 3.6, abs=0.0001)


@pytest.mark.parametrize("kind", ["floor_hydronic", "radiator", "convector", "forced_air"])
def test_native_unit_equivalence(kind):
    c = commissioning_kp(kind, 20, 2000)
    f = commissioning_kp(kind, 20, 2000, temperature_unit="°F")
    assert c * 2 == pytest.approx(f * 3.6, abs=0.0003)


def test_nominal_power_density_model():
    # 20 m² × 80 kJ/(m² K) = 1.6 MJ/K; 2 kW gives 4.5 K/h.
    # Radiator response policy 0.75h gives band 3.375 K.
    assert commissioning_kp("radiator", 20, 2000) == pytest.approx(100 / 3.375, abs=0.0001)
    assert commissioning_kp("radiator", 20, 1000) > commissioning_kp("radiator", 20, 2000)
    assert commissioning_kp("radiator", 40, 4000) == commissioning_kp("radiator", 20, 2000)


def test_commissioning_bounds_and_incomplete_data():
    assert commissioning_kp("radiator", 20, 100) == 50
    assert commissioning_kp("radiator", 20, 100_000) == 20
    assert commissioning_kp("radiator", 20, None) == 50
    assert commissioning_kp("radiator", None, 2000) == 50


def test_identified_integrating_plant_gain():
    assert gain_from_plant(4, 0.25, 0.75) == 25
    assert gain_from_plant(4, 0.25, 0.75, "°F") == pytest.approx(25 / 1.8)
    assert gain_from_plant(8, 0.25, 0.75) == 12.5


@pytest.mark.parametrize("args", [(0, 0, 1), (1, -1, 1), (1, 0, 0), (float("nan"), 0, 1)])
def test_invalid_plant_parameters(args):
    with pytest.raises(ValueError):
        gain_from_plant(*args)


def test_invalid_proportional_band():
    with pytest.raises(ValueError):
        gain_from_band(0)
