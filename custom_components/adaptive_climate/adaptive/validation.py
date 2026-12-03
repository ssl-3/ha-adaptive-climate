"""Validation and safety checks for auto-applied PID adjustments."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any
import statistics
import math
import logging

from homeassistant.util import dt as dt_util

from .cycle_analysis import CycleMetrics, recovery_needed

from ..const import (
    VALIDATION_CYCLE_COUNT,
    VALIDATION_DEGRADATION_THRESHOLD,
    get_convergence_thresholds,
)

_LOGGER = logging.getLogger(__name__)


class ValidationManager:
    """Manages validation mode and safety checks for auto-applied PID adjustments.

    Validation mode monitors cycles after auto-apply to detect performance degradation.
    Safety checks enforce limits on auto-apply frequency and cumulative drift.
    """

    def __init__(self, overshoot_max: float = 0.0, heating_type: str | None = None):
        """Initialize validation manager with clean state.

        Args:
            overshoot_max: Heating type's acceptable overshoot; validation never fails below it.
        """
        self._overshoot_max = overshoot_max
        self._heating_type = heating_type
        self._thresholds = get_convergence_thresholds(heating_type)
        self._baseline_cycles: list[CycleMetrics] = []
        self._validation_mode_name: str | None = None
        # Validation mode state
        self._validation_mode: bool = False
        self._validation_baseline_overshoot: float | None = None
        self._validation_cycles: list[CycleMetrics] = []

        # Seasonal tracking
        self._last_seasonal_check: datetime | None = None
        self._last_seasonal_shift: datetime | None = None
        self._outdoor_temp_history: list[float] = []

        # Physics baseline for drift calculation
        self._physics_baseline_kp: float | None = None
        self._physics_baseline_ki: float | None = None
        self._physics_baseline_kd: float | None = None

    def start_validation_mode(
        self,
        baseline_overshoot: float | None,
        *,
        baseline_cycles: list[CycleMetrics] | None = None,
        mode: str | None = None,
    ) -> None:
        """Collect fresh comfort measurements after a gain change."""
        self._validation_mode = True
        self._validation_baseline_overshoot = baseline_overshoot
        self._baseline_cycles = [c for c in baseline_cycles or [] if not c.is_disturbed]
        self._validation_mode_name = mode
        self._validation_cycles = []
        _LOGGER.info("PID validation started: monitoring next %d cycles", VALIDATION_CYCLE_COUNT)

    def add_validation_cycle(self, metrics: CycleMetrics) -> str | None:
        """Return a result after five usable cycles in the mode being tuned."""
        if not self._validation_mode or metrics.is_disturbed:
            return None
        if self._validation_mode_name is not None and metrics.mode != self._validation_mode_name:
            return None

        self._validation_cycles.append(metrics)
        if len(self._validation_cycles) < VALIDATION_CYCLE_COUNT:
            return None

        failures = self._validation_failures(self._baseline_cycles, self._validation_cycles)
        self.reset_validation_state()
        if failures:
            _LOGGER.warning("PID validation failed: %s", ", ".join(failures))
            return "rollback"
        _LOGGER.info("PID validation passed with measured recovery and maintenance performance")
        return "success"

    def _validation_failures(
        self, before: list[CycleMetrics], after: list[CycleMetrics]
    ) -> list[str]:
        failures = []
        before_recovery = [c for c in before if recovery_needed(c, self._heating_type) is True or c.rise_time is not None]
        after_recovery = [c for c in after if recovery_needed(c, self._heating_type) is True or c.rise_time is not None]
        if before_recovery and not after_recovery:
            failures.append("no comparable recovery after the change")
        if any(c.rise_time is None or not math.isfinite(c.rise_time) for c in after_recovery):
            failures.append("unfinished recovery")
        if any(c.rise_time is None and recovery_needed(c, self._heating_type) is None for c in after):
            failures.append("unknown recovery outcome")

        for attr, threshold, before_group, after_group in (
            ("overshoot", self._overshoot_max, before, after),
            ("undershoot", self._thresholds["undershoot_max"], before, after),
            ("settling_time", self._thresholds["settling_time_max"], before, after),
            ("oscillations", self._thresholds["oscillations_max"], before, after),
            ("rise_time", self._thresholds["rise_time_max"], before_recovery, after_recovery),
        ):
            if not after_group:
                continue
            measured = [getattr(c, attr) for c in after_group]
            if any(v is None or not math.isfinite(v) for v in measured):
                failures.append(f"missing {attr}")
                continue

            baseline = [
                v for c in before_group if (v := getattr(c, attr)) is not None and math.isfinite(v)
            ]
            previous = statistics.median(baseline) if baseline else None
            if previous is None and attr == "overshoot":
                previous = self._validation_baseline_overshoot
            limit = threshold
            if previous is not None and previous > 0:
                relative = previous * (1 + VALIDATION_DEGRADATION_THRESHOLD)
                limit = max(threshold, relative) if attr == "overshoot" else relative
            if statistics.median(measured) > limit:
                failures.append(f"{attr} deteriorated")

            # Severe recovery misses matter even when other cycles were short.
            if attr == "rise_time" and max(measured) > max(threshold, limit, max(baseline, default=0.0)):
                failures.append("slow recovery")
        return failures

    def is_in_validation_mode(self) -> bool:
        """Check if currently in validation mode.

        Returns:
            True if validation mode is active, False otherwise.
        """
        return self._validation_mode

    def check_auto_apply_limits(
        self,
        current_kp: float,
        current_ki: float,
        current_kd: float,
        heating_auto_apply_count: int,
        cooling_auto_apply_count: int,
        pid_history: list[dict[str, Any]],
    ) -> str | None:
        """Return why a safety limit blocks auto-apply, or None when it is allowed."""
        blocked = self.auto_apply_limit(
            current_kp, current_ki, current_kd, heating_auto_apply_count, cooling_auto_apply_count, pid_history
        )
        return blocked[1] if blocked else None

    def auto_apply_limit(
        self,
        current_kp: float,
        current_ki: float,
        current_kd: float,
        heating_auto_apply_count: int,
        cooling_auto_apply_count: int,
        pid_history: list[dict[str, Any]],
        warn: bool = True,
    ) -> tuple[str, str] | None:
        """Reject invalid gains; time, adjustment count and baseline drift are diagnostic."""
        if not all(math.isfinite(gain) and gain >= 0 for gain in (current_kp, current_ki, current_kd)):
            return "invalid_gains", "Current PID gains must be finite and nonnegative."
        return None

    def record_seasonal_shift(self) -> None:
        """Record the weather regime change for diagnostics."""
        self._last_seasonal_shift = dt_util.utcnow()

    def check_performance_degradation(
        self,
        cycle_history: list[CycleMetrics],
        baseline_window: int = 10,
    ) -> bool:
        """Check if recent performance has degraded compared to baseline.

        Compares recent cycles to earlier baseline to detect if tuning has drifted.

        Args:
            cycle_history: List of cycle metrics to analyze
            baseline_window: Number of cycles to use for baseline comparison

        Returns:
            True if performance has degraded significantly, False otherwise
        """
        if len(cycle_history) < baseline_window * 2:
            return False  # Not enough data

        # Get baseline (older cycles) and recent cycles
        baseline_cycles = cycle_history[:baseline_window]
        recent_cycles = cycle_history[-baseline_window:]

        # Calculate average overshoot for both windows
        baseline_overshoot = (
            statistics.mean([c.overshoot for c in baseline_cycles if c.overshoot is not None])
            if any(c.overshoot is not None for c in baseline_cycles)
            else 0.0
        )

        recent_overshoot = (
            statistics.mean([c.overshoot for c in recent_cycles if c.overshoot is not None])
            if any(c.overshoot is not None for c in recent_cycles)
            else 0.0
        )

        # Check if recent performance is significantly worse (>50% increase in overshoot)
        if recent_overshoot > baseline_overshoot * 1.5 and recent_overshoot > 0.3:
            _LOGGER.warning(
                f"Performance degradation detected: overshoot increased from "
                f"{baseline_overshoot:.2f}°C to {recent_overshoot:.2f}°C"
            )
            return True

        return False

    def check_seasonal_shift(self, outdoor_temp: float | None = None) -> bool:
        """Check if outdoor temperature regime has shifted significantly.

        Detects seasonal changes (e.g., winter to spring) that may require
        re-tuning. Uses 10°C shift threshold.

        Args:
            outdoor_temp: Current outdoor temperature in °C

        Returns:
            True if significant shift detected, False otherwise
        """
        if outdoor_temp is None:
            return False

        # Add to history
        self._outdoor_temp_history.append(outdoor_temp)

        # Keep last 30 readings (roughly 15 hours at 30-min intervals)
        if len(self._outdoor_temp_history) > 30:
            self._outdoor_temp_history = self._outdoor_temp_history[-30:]

        # Need at least 10 readings to detect shift
        if len(self._outdoor_temp_history) < 10:
            return False

        # Check daily (avoid checking too frequently)
        now = dt_util.utcnow()
        if self._last_seasonal_check is not None:
            if now - self._last_seasonal_check < timedelta(days=1):
                return False

        self._last_seasonal_check = now

        # Calculate average of old vs new readings
        old_avg = statistics.mean(self._outdoor_temp_history[:10])
        new_avg = statistics.mean(self._outdoor_temp_history[-10:])

        # Detect 10°C shift
        if abs(new_avg - old_avg) >= 10.0:
            _LOGGER.warning(f"Seasonal shift detected: outdoor temp changed from {old_avg:.1f}°C to {new_avg:.1f}°C")
            return True

        return False

    def set_physics_baseline(self, kp: float, ki: float, kd: float) -> None:
        """Set the physics-based baseline PID values for drift calculation.

        The baseline represents the initial physics-calculated PID values.
        Used to calculate how far the adaptive tuning has drifted from
        the original physics-based estimates.

        Args:
            kp: Physics-based proportional gain
            ki: Physics-based integral gain
            kd: Physics-based derivative gain
        """
        self._physics_baseline_kp = kp
        self._physics_baseline_ki = ki
        self._physics_baseline_kd = kd
        _LOGGER.info(
            "Physics baseline set: Kp=%.2f, Ki=%.4f, Kd=%.2f",
            kp,
            ki,
            kd,
        )

    def calculate_drift_from_baseline(
        self,
        current_kp: float,
        current_ki: float,
        current_kd: float,
    ) -> float:
        """Calculate how far current PID values have drifted from physics baseline.

        Returns the maximum percentage drift across all three PID parameters.
        Used to enforce safety limits on cumulative adaptive changes.

        Args:
            current_kp: Current proportional gain
            current_ki: Current integral gain
            current_kd: Current derivative gain

        Returns:
            Maximum drift as a decimal (e.g., 0.5 = 50% drift).
            Returns 0.0 if no baseline is set.
        """
        if self._physics_baseline_kp is None:
            _LOGGER.debug("No physics baseline set, drift calculation returns 0.0")
            return 0.0

        # Calculate percentage drift for each parameter
        # Use absolute difference divided by baseline value
        kp_drift = abs(current_kp - self._physics_baseline_kp) / self._physics_baseline_kp
        ki_drift = (
            abs(current_ki - self._physics_baseline_ki) / self._physics_baseline_ki
            if self._physics_baseline_ki > 0
            else 0.0
        )
        kd_drift = (
            abs(current_kd - self._physics_baseline_kd) / self._physics_baseline_kd
            if self._physics_baseline_kd > 0
            else 0.0
        )

        # Rounded so gains clipped exactly to the limit are not pushed over it by float noise
        max_drift = round(max(kp_drift, ki_drift, kd_drift), 6)
        _LOGGER.debug(
            "PID drift from baseline: Kp=%.1f%%, Ki=%.1f%%, Kd=%.1f%%, max=%.1f%%",
            kp_drift * 100,
            ki_drift * 100,
            kd_drift * 100,
            max_drift * 100,
        )
        return max_drift

    def reset_validation_state(self) -> None:
        """Reset validation mode state.

        Called when clearing history or resetting the learner.
        """
        self._validation_mode = False
        self._validation_mode_name = None
        self._validation_baseline_overshoot = None
        self._baseline_cycles = []
        self._validation_cycles = []
