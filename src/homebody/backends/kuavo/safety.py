"""The Kuavo arm safety chain: authority ramp, rate clamp, URDF limits, not-following.

A wheel-arm gate, modeled on the G1 ArmGate but without the torque terms: the kuavo
controller owns the motor loop, so the gate's job is only to keep the commanded targets
smooth, in range and actually being followed.
"""
from __future__ import annotations

import numpy as np

from .profile import DEADMAN_S

__all__ = ["LIMIT_MARGIN_RAD", "MAX_JOINT_RATE_RAD_S", "ArmGate", "BaseDeadman"]

MAX_JOINT_RATE_RAD_S = 1.05  # rad/s; well under the controller's 6 rad/s joint cap
LIMIT_MARGIN_RAD = 0.05  # rad kept away from each URDF stop


class BaseDeadman:
    """The base command stream's watchdog: after DEADMAN_S of silence the next touch
    publishes one zero and latches until a command renews it. The controller's own 1 s
    stop is the backstop for a driver that never touches the backend again; this is for
    the one that does — a late command must not resume a stream that already died."""

    def __init__(self, deadman_s: float = DEADMAN_S):
        self.deadman_s = float(deadman_s)
        self._last: float | None = None

    def renew(self, now: float) -> None:
        self._last = float(now)

    def latch(self) -> None:
        """Nothing is moving any more (a stop went out): disarm until a new command."""
        self._last = None

    def due(self, now: float) -> bool:
        """Whether the stream went silent; latches, so the zero is published once."""
        if self._last is None or float(now) - self._last <= self.deadman_s:
            return False
        self._last = None
        return True


class ArmGate:
    """One arm's ordered clamps: authority ramp -> rate clamp -> limits -> not-following."""

    def __init__(self, lower, upper, max_rate: float = MAX_JOINT_RATE_RAD_S,
                 watchdog_s: float = DEADMAN_S):
        self.lower = np.asarray(lower, dtype=float)
        self.upper = np.asarray(upper, dtype=float)
        self.max_rate = float(max_rate)
        self.watchdog_s = float(watchdog_s)
        self._q_cmd = np.zeros(7)
        self._q_meas_prev: np.ndarray | None = None
        self._weight = 0.0
        self._weight_target = 0.0
        self._ramp_rate = 0.5  # weight per second
        self._best_gap = float("inf")
        self._last_gap = float("inf")

    def prime(self, q_arm) -> None:
        """Adopt the measured pose as the first command, so enabling never jumps. The
        not-following evidence is per stream: a freshly posed arm has no gaps to compare
        against, and a converged hold from another stream must not harden the judge."""
        self._q_cmd = np.asarray(q_arm, dtype=float).copy()
        self._best_gap = float("inf")
        self._last_gap = float("inf")

    def arm(self, weight_target: float = 1.0, ramp_s: float = 2.0) -> None:
        self._weight_target = float(weight_target)
        self._ramp_rate = 1.0 / max(ramp_s, 1e-3)

    def disarm(self) -> None:
        self._weight_target = 0.0

    @property
    def weight(self) -> float:
        return self._weight

    @property
    def last_gap(self) -> float:
        return self._last_gap

    def __call__(self, q_target, q_meas, dt: float) -> tuple[np.ndarray, bool]:
        """Returns (clamped command, following). A refused command leaves every internal
        value where it was: it never reached the arm, so it must not become the baseline
        the next command steps from. A stream resuming after DT > watchdog re-bases on the
        measured pose: the arm may have been moved while no commands arrived."""
        q_target = np.asarray(q_target, dtype=float)
        q_meas = np.asarray(q_meas, dtype=float)
        stale = dt > self.watchdog_s

        # 1. authority ramp: one value drives both the ramp and the reporting
        step_w = self._ramp_rate * max(dt, 0.0)
        if self._weight < self._weight_target:
            self._weight = min(self._weight_target, self._weight + step_w)
        elif self._weight > self._weight_target:
            self._weight = max(self._weight_target, self._weight - step_w)

        # 2. rate clamp: a resumed stream steps from where the arm stands, at most one
        # deadman-sized step; within a stream the baseline is the last emitted command
        if stale:
            self.prime(q_meas)
        max_delta = self.max_rate * min(max(dt, 0.0), self.watchdog_s)
        candidate = np.clip(q_target, self._q_cmd - max_delta, self._q_cmd + max_delta)

        # 3. URDF joint limits, with a margin off each stop
        candidate = np.clip(candidate, self.lower + LIMIT_MARGIN_RAD,
                            self.upper - LIMIT_MARGIN_RAD)

        # 4. not-following: the measured pose must keep converging on the commanded one.
        # The judge compares against the best gap seen, with divergence slack: a single
        # tick at the rate-clamp boundary (or the deadman-sized first step) is not
        # divergence — the arm has controller-side smoothing and sensor latency.
        gap = float(np.max(np.abs(candidate - q_meas)))
        slack = self.watchdog_s * self.max_rate  # half a rate-clamp step of slack
        following = gap <= self._best_gap + slack or gap < 0.15
        self._last_gap = gap
        if not following:
            return self._q_cmd.copy(), False
        self._q_cmd = candidate
        self._best_gap = min(self._best_gap, gap)
        return self._q_cmd.copy(), True
