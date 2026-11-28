"""Automatic, thermal-inertia-aware heating recovery."""

import pytest

from custom_components.adaptive_climate.pid_controller import PID, ThermalRecovery


def test_recovery_uses_full_output_without_waiting_for_integral():
    pid = PID(10, 2, 0, out_min=0, out_max=100, heater_thermal_time_constant=60, temperature_unit="°F")
    output, _ = pid.calc(69.4, 71.5, 0, None)
    assert output == 100
    assert pid.integral == 0
    output, _ = pid.calc(69.4, 71.5, 60, 0)
    assert output == 100
    assert pid.integral == 0


def test_recovery_tapers_and_does_not_force_heat_at_or_above_target():
    pid = PID(10, 0, 0, out_min=0, out_max=100, heater_thermal_time_constant=0)
    for i, (temp, expected) in enumerate([(19, 100), (19.5, 50), (19.9, 10), (20, 0), (20.1, 0)]):
        output, _ = pid.calc(temp, 20, i * 4, i * 4 - 4 if i else None)
        assert output == pytest.approx(expected)


def test_thermal_coast_reduces_recovery_demand():
    fast = ThermalRecovery(0)
    slow = ThermalRecovery(600)
    for model in (fast, slow):
        model.demand(18, 2, 0, 100)
    assert fast.demand(18.5, 1.5, 120, 100) == 100
    assert slow.demand(18.5, 1.5, 120, 100) < 100
    assert slow.demand(18.5, 1.5, 900, 100) == 100  # stale slope discarded


def test_unit_equivalence_and_output_limit():
    c = ThermalRecovery(180)
    f = ThermalRecovery(180, "°F")
    for t, temp in [(0, 18), (120, 18.2), (240, 18.4)]:
        assert c.demand(temp, 19 - temp, t, 70) == pytest.approx(
            f.demand(temp * 1.8 + 32, (19 - temp) * 1.8, t, 70)
        )


def test_ordinary_pid_unchanged_without_equipment_parameter():
    pid = PID(10, 0, 0, out_min=0, out_max=100)
    assert pid.calc(18, 20, 0, None)[0] == 20


def test_cooling_not_affected():
    pid = PID(10, 0, 0, out_min=-100, out_max=0, heater_thermal_time_constant=0)
    assert pid.calc(22, 20, 0, None)[0] == -20
