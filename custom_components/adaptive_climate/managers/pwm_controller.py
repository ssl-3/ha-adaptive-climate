"""PWM (Pulse Width Modulation) controller for Adaptive Climate integration.

Tracks requested and delivered on-time across relay cycles.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any, Callable

# These imports are only needed when running in Home Assistant
try:
    from homeassistant.components.climate import HVACMode

    HAS_HOMEASSISTANT = True
except ImportError:
    HAS_HOMEASSISTANT = False
    HVACMode = Any

from .heat_pipeline import HeatPipeline

if TYPE_CHECKING:
    from ..climate import AdaptiveThermostat

_LOGGER = logging.getLogger(__name__)


class PWMController:
    """Schedule PWM against observed relay state and cycle limits."""

    def __init__(
        self,
        thermostat: AdaptiveThermostat,
        pwm_duration: int,
        difference: float,
        min_open_time: float,
        min_closed_time: float,
        valve_actuation_time: float = 0.0,
        heat_pipeline: HeatPipeline | None = None,
    ):
        """Initialize the PWMController.

        Args:
            thermostat: Reference to the parent thermostat entity
            pwm_duration: PWM period in seconds
            difference: Output range (max - min)
            min_open_time: Minimum open time in seconds
            min_closed_time: Minimum closed time in seconds
            valve_actuation_time: Valve actuation time in seconds (default: 0.0)
            heat_pipeline: Optional HeatPipeline for exponential committed-heat tracking.
                When provided, ``calculate_adjusted_on_time`` subtracts in-flight heat
                from the required on-time instead of blindly adding transport_delay.
        """
        self._thermostat = thermostat
        self._pwm = pwm_duration
        self._difference = difference
        self._min_open_time = min_open_time
        self._min_closed_time = min_closed_time
        self._valve_actuation_time = valve_actuation_time
        self._transport_delay: float = 0.0
        self._heat_pipeline: HeatPipeline | None = heat_pipeline

        self._duty_accumulator_seconds = 0.0
        self._last_accumulator_calc_time: float | None = None
        self._requested_duty = 0.0
        self._observed_on = False
        self._mode: HVACMode | None = None

    def update_open_closed_times(
        self,
        min_open_time: float,
        min_closed_time: float,
    ) -> None:
        """Update the minimum open/closed times.

        This is used when the PID mode changes, as different modes
        may have different minimum cycle requirements.

        Args:
            min_open_time: Minimum open time in seconds
            min_closed_time: Minimum closed time in seconds
        """
        self._min_open_time = min_open_time
        self._min_closed_time = min_closed_time

    def set_transport_delay(self, delay_seconds: float) -> None:
        """Set the manifold transport delay.

        Args:
            delay_seconds: Transport delay in seconds (0 if manifold warm)
        """
        self._transport_delay = delay_seconds

    @property
    def _max_accumulator(self) -> float:
        """Return maximum accumulator value (2x min_open_time)."""
        return 2.0 * self._min_open_time

    @property
    def duty_accumulator_seconds(self) -> float:
        """Return the current duty accumulator value in seconds."""
        return self._duty_accumulator_seconds

    @property
    def min_open_time(self) -> float:
        """Return the minimum open time in seconds."""
        return self._min_open_time

    def set_duty_accumulator(self, seconds: float) -> None:
        """Set the duty accumulator value (used during state restoration).

        Args:
            seconds: Accumulator value in seconds
        """
        self._duty_accumulator_seconds = min(seconds, self._max_accumulator)

    def reset_duty_accumulator(self) -> None:
        """Reset duty accumulator to zero.

        Called when:
        - Setpoint changes significantly (>0.5°C)
        - HVAC mode changes to OFF
        - Contact sensor opens (window/door)
        """
        self._duty_accumulator_seconds = 0.0
        self._last_accumulator_calc_time = None
        self._requested_duty = 0.0
        self._mode = None

    def observe_actuator(self, hvac_mode: HVACMode, active: bool) -> None:
        now = time.monotonic()
        if self._mode == hvac_mode and self._last_accumulator_calc_time is not None:
            elapsed = now - self._last_accumulator_calc_time
            self._duty_accumulator_seconds += elapsed * (self._requested_duty - self._observed_on)
        self._last_accumulator_calc_time = now
        self._observed_on = active
        self._mode = hvac_mode

    def _calculate_heat_duration(
        self,
        control_output: float,
        difference: float,
    ) -> float:
        """Calculate raw heat delivery duration from PID output.

        This is the heat delivery time without any valve actuation or minimum
        cycle adjustments. Used for accumulation logic.

        Args:
            control_output: Current PID control output
            difference: Output range (max - min)

        Returns:
            Raw heat duration in seconds
        """
        if difference == 0 or control_output == 0:
            return 0.0

        duty = control_output / difference
        return self._pwm * duty

    def set_heat_pipeline(self, pipeline: HeatPipeline) -> None:
        """Inject or replace the heat pipeline (used when pipeline is created lazily).

        Args:
            pipeline: HeatPipeline instance to use for committed-heat tracking.
        """
        self._heat_pipeline = pipeline

    def calculate_adjusted_on_time(
        self,
        control_output: float,
        difference: float,
    ) -> float:
        """Calculate valve-on duration accounting for actuation and transport delays.

        **Exponential model (when HeatPipeline is available):**
        Subtracts already-committed in-flight heat from the desired heat quantum.
        This eliminates the M05 asymmetry bug (transport_delay was added on open but
        not symmetrically removed on close) and adapts each burst to actual pipe state:

            needed = max(0, heat_duration - committed_heat_remaining)
            on_time = valve_actuation_time + max(needed, min_open_time)

        If ``needed == 0`` the valve stays closed — committed heat is already enough.

        **Legacy linear model (no HeatPipeline):**
        Preserves previous behaviour for backward compatibility:

            on_time = transport_delay + valve_actuation_time + max(heat_duration, min_open_time)

        Args:
            control_output: Current PID control output
            difference: Output range (max - min)

        Returns:
            Adjusted on-time in seconds.  Zero means "don't open valve this cycle".
        """
        heat_duration = self._calculate_heat_duration(control_output, difference)
        if heat_duration == 0:
            return 0.0

        if self._heat_pipeline is not None:
            # Exponential model: subtract in-flight heat so we don't over-deliver
            committed = self._heat_pipeline.committed_heat_remaining(time.monotonic())
            needed = max(0.0, heat_duration - committed)
            if needed == 0.0:
                return 0.0
            return self._valve_actuation_time + max(needed, self._min_open_time)

        # Legacy linear model: add full transport_delay + valve_actuation_time
        # (kept for backward compatibility with systems that have no pipeline)
        return self._transport_delay + self._valve_actuation_time + max(heat_duration, self._min_open_time)

    def get_close_command_offset(self) -> float:
        """Get offset in seconds to send close command early.

        Returns half the valve actuation time, since the valve will continue
        delivering heat while it closes.

        Returns:
            Offset in seconds
        """
        return self._valve_actuation_time / 2

    async def async_pwm_switch(
        self,
        control_output: float,
        hvac_mode: HVACMode,
        heater_controller,  # Import cycle prevention - pass controller
        get_cycle_start_time: Callable[[], float],
        set_is_heating: Callable[[bool], None],
        set_last_heat_cycle_time: Callable[[float], None],
        time_changed: float,
        set_time_changed: Callable[[float], None],
        force_on: bool,
        force_off: bool,
        set_force_on: Callable[[bool], None],
        set_force_off: Callable[[bool], None],
    ) -> None:
        """Turn off and on the heater proportionally to control_value.

        Args:
            control_output: Current PID control output
            hvac_mode: Current HVAC mode
            heater_controller: HeaterController instance for device operations
            get_cycle_start_time: Callable that returns cycle start time
            set_is_heating: Callback to set heating state
            set_last_heat_cycle_time: Callback to set last heat cycle time
            time_changed: Last time state changed
            set_time_changed: Callback to set time changed
            force_on: Force turn on flag
            force_off: Force turn off flag
            set_force_on: Callback to set force on flag
            set_force_off: Callback to set force off flag
        """
        active = heater_controller.is_active(hvac_mode)
        if self._mode is not None and self._mode != hvac_mode:
            self.reset_duty_accumulator()
        self.observe_actuator(hvac_mode, active)

        requested = abs(control_output)
        no_demand = (
            control_output == 0
            or (hvac_mode == HVACMode.HEAT and control_output < 0)
            or (hvac_mode == HVACMode.COOL and control_output > 0)
        )
        if no_demand:
            duty = 0.0
        elif requested >= self._difference:
            duty = 1.0
        else:
            # For a direct actuator the duty is exactly the requested power fraction.
            on_time = self._calculate_heat_duration(requested, self._difference)
            if self._heat_pipeline is not None:
                # Hydronic residual heat reduces the next required heat delivery.
                on_time = max(0.0, on_time - self._heat_pipeline.committed_heat_remaining(time.monotonic()))
                if on_time > 0:
                    on_time += self._valve_actuation_time
            elif self._transport_delay or self._valve_actuation_time:
                on_time += self._transport_delay + self._valve_actuation_time
            duty = min(1.0, on_time / self._pwm)
        self._requested_duty = duty

        # At a steady duty d, a full off interval builds d*(1-d)*period
        # seconds of credit. Minimum switching times can defer either edge.
        # Keep the residual so subsequent pulses correct for the deferral.
        credit = self._duty_accumulator_seconds
        if duty == 0:
            turn_on = False
        elif duty == 1:
            turn_on = True
        elif active:
            turn_on = credit > 0 and not force_off
        else:
            turn_on = (duty * (1 - duty) * self._pwm <= credit or force_on) and not force_off

        if turn_on != active:
            command = heater_controller.async_turn_on if turn_on else heater_controller.async_turn_off
            transitioned = await command(
                hvac_mode=hvac_mode,
                get_cycle_start_time=get_cycle_start_time,
                set_is_heating=set_is_heating,
                set_last_heat_cycle_time=set_last_heat_cycle_time,
            )
            if transitioned:
                set_time_changed(get_cycle_start_time())
            self.observe_actuator(hvac_mode, heater_controller.is_active(hvac_mode))

        set_force_on(False)
        set_force_off(False)
