"""Regression tests for positional proportional-on-error control."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "custom_components" / "adaptive_climate"))
from pid_controller import PID


@pytest.mark.parametrize("measurement,target,expected", [
    (69.4, 71.5, 42.0),
    (71.5, 71.5, 0.0),
    (72.5, 71.5, -20.0),
])
def test_proportional_term_at_constant_temperature(measurement, target, expected):
    pid = PID(kp=20, ki=0, kd=0, out_min=-100, out_max=100)
    for now, previous in [(0, None), (4, 0), (60, 4)]:
        output, updated = pid.calc(measurement, target, input_time=now, last_input_time=previous)
        assert updated
        assert pid.proportional == pytest.approx(expected)
        assert output == pytest.approx(expected)


def test_setpoint_step_changes_p_without_derivative_kick():
    pid = PID(kp=20, ki=0, kd=1, out_min=0, out_max=100)
    pid.calc(69.5, 69.5, input_time=0, last_input_time=None)
    output, _ = pid.calc(69.5, 71.5, input_time=60, last_input_time=0)
    assert pid.proportional == pytest.approx(40)
    assert pid.derivative == pytest.approx(0)
    assert output == pytest.approx(40)


def test_proportional_output_saturates():
    pid = PID(kp=20, ki=0, kd=0, out_min=0, out_max=100)
    output, _ = pid.calc(65, 71.5, input_time=0, last_input_time=None)
    assert pid.proportional == pytest.approx(130)
    assert output == 100
