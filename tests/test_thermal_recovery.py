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
    for i, (temp, expected) in enumerate([(19, 100), (19.5, 100), (19.9, 100), (19.95, 50), (20, 0), (20.1, 0), (19.95, 0.5)]):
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


def test_recovery_does_not_throttle_a_stalled_room():
    model = ThermalRecovery(300, "°F", tolerance_k=0.3 * 5 / 9, pwm_seconds=120)
    assert model.demand(68.7, 2.6, 0, 100) == 100
    assert model.demand(70.8, 0.5, 900, 100) == 100
    for t in range(1020, 1860, 120):
        assert model.demand(70.8, 0.5, t, 100) == 100


def test_taper_uses_observed_rate_and_actuation_time():
    model = ThermalRecovery(300, "°F", tolerance_k=0.3 * 5 / 9, pwm_seconds=120)
    model.demand(70.0, 1.3, 0, 100)
    assert model.demand(70.1, 1.2, 120, 100) == 100
    assert 0 < model.demand(70.1, 0.25, 120, 100) < 100


def test_maintenance_ripple_does_not_reengage_recovery():
    model = ThermalRecovery(0, tolerance_k=0.3)
    assert model.demand(18, 2, 0, 100) == 100
    assert model.demand(20, 0, 60, 100) == 0
    assert model.demand(19.9, 0.1, 64, 100) == 0
    assert model.demand(19.6, 0.4, 68, 100) == 100
