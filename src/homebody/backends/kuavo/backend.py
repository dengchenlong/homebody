"""The Kuavo 5W backend: a full Robot implementation over KuavoPort.

One commander at a time: an epoch guards every command, a deadman stops the base, the
arm gates clamp every target before it reaches the wire. The deadman fires on the next
base_velocity/advance/stop after DEADMAN_S of silence — the controller's own 1 s stop
covers a driver that never touches the backend again. Observations translate at this
boundary into homebody-native records under the Kuavo joint layout. The torso and head
camera are placed by the URDF chain over the odometry's base pose; the camera images are
not wired for the sim, so snapshot() returns a valid blank frame (no depth, no labels)
and grip() refuses — the 5W v1 has no gripper channel.
"""
from __future__ import annotations

import math
import threading
import time as _time

import numpy as np

from homebody.primitives.actions import ActionRejected
from homebody.primitives.observations import (
    Frame,
    HandState,
    JointLayout,
    Measurement,
    NavigationMap,
    kuavo_layout,
)

from .frames import UpperBody
from .joints import from_sensor_radians
from .limits import arm_limits
from .port import KuavoPort
from .profile import (
    ARM_EXTERNAL,
    BASE_MAX_ANGULAR_RPS,
    BASE_MAX_LINEAR_MPS,
    DEADMAN_S,
    LEFT_ARM_JOINTS,
    MPC_BASE_ARM,
    RIGHT_ARM_JOINTS,
)
from .safety import ArmGate, BaseDeadman

__all__ = ["KuavoBackend"]

# The session reads this before touching the scorer's evaluation surface: a real-robot
# backend records its own sensors, never simulator-only physics state.
EVALUATES = False

_BLANK_INTRINSICS = np.diag([1.0, 1.0, 1.0]).astype(float)  # no camera: pixels carry no metric
# Until a scanned map is wired in (M2's on-site work), navigate plans over the same
# open fallback raster the MuJoCo backend uses when no scene package is given.
_BLANK_MAP = NavigationMap(np.zeros((200, 200), dtype=bool),
                           np.array([[.025, 0, -2.5], [0, -.025, 2.5], [0, 0, 1]]), .025)


def _blank_hand() -> HandState:
    """The gripper-less hand: closed-empty zero state; retention evidence never appears."""
    return HandState(np.zeros(7), 0.0, np.zeros(3), np.zeros(3))


class KuavoBackend:
    """One commander at a time: an epoch guards every command, a deadman stops the base,
    the arm gates clamp every target before it reaches the wire."""

    def __init__(self, port: KuavoPort | None = None, urdf=None, deadman_s: float = DEADMAN_S,
                 layout: JointLayout | None = None):
        if urdf is None:
            # The arm limits, the gates and the frame poses all read this one file; a
            # backend without it would accept every target and place the camera at the
            # origin, so refuse at construction instead of misbehaving at run time.
            raise ValueError("KuavoBackend needs the arm URDF (profile.urdf_path())")
        self._port = port if port is not None else KuavoPort()
        self._deadman_s = float(deadman_s)
        self._base_deadman = BaseDeadman(self._deadman_s)
        self.layout = kuavo_layout() if layout is None else layout
        self._upper_body = UpperBody(urdf)
        limits = arm_limits(urdf)
        self._limits: dict[str, tuple[tuple[float, ...], tuple[float, ...]]] = {}
        self._gates: dict[str, ArmGate] = {}
        self._last_arm_time: dict[str, float] = {}
        self._epoch = 0
        self._sequence = 0
        self._arm_active = False
        self._primed: set[str] = set()
        self._plan_watched: dict[str, bool] = {}
        self._stop_lock = threading.Lock()
        self._closed = False
        for side, pairs in limits.items():
            lower = tuple(lo for lo, _ in pairs)
            upper = tuple(hi for _, hi in pairs)
            self._limits[side] = (lower, upper)
            self._gates[side] = ArmGate(lower, upper)

    # --- the Robot protocol's observation surface
    @property
    def epoch(self) -> int:
        return self._epoch

    @property
    def time(self) -> float:
        """This backend runs in real time: the monotonic wall clock stamps every frame."""
        return _time.monotonic()

    def new_epoch(self) -> int:
        """An operator stop starts a new generation and refuses older commands."""
        self._epoch += 1
        self._sequence = 0
        self._stop_base()
        self._arm_active = False
        self._primed.clear()
        self._plan_watched.clear()
        return self._epoch

    def _check_epoch(self, requested: int) -> None:
        if type(requested) is not int or requested != self._epoch:
            raise ActionRejected("Command belongs to an expired execution generation")

    def _check_open(self) -> None:
        """Refuses the commands that move the robot once closed; stop() stays permitted,
        an emergency stop must never raise."""
        if self._closed:
            raise ActionRejected("The backend is closed")

    def base_velocity(self, epoch: int, forward: float, lateral: float,
                      yaw_rate: float) -> None:
        self._check_epoch(epoch)
        self._check_open()
        values = (float(forward), float(lateral), float(yaw_rate))
        caps = (BASE_MAX_LINEAR_MPS, BASE_MAX_LINEAR_MPS, BASE_MAX_ANGULAR_RPS)
        if any(not math.isfinite(v) for v in values) or any(
                abs(v) > cap for v, cap in zip(values, caps)):
            raise ActionRejected("Base velocity exceeds configured limits")
        # The silent stream's zero goes first: a command arriving after the gap starts a
        # new stream, and the controller must have seen the stop before it resumes.
        self._fire_base_deadman()
        self._port.publish_cmd_vel(*values)
        self._base_deadman.renew(_time.monotonic())

    def arm_target(self, epoch: int, side: str, joints) -> None:
        self._check_epoch(epoch)
        self._check_open()
        if side not in self._gates:
            raise ActionRejected("Hand must be left or right")
        values = np.asarray(joints, dtype=float)
        if values.shape != (7,) or not np.isfinite(values).all():
            raise ActionRejected("Command requires 7 finite numbers")
        lower, upper = self._limits[side]
        if np.any(values < lower) or np.any(values > upper):
            raise ActionRejected("Arm target exceeds joint limits")
        measured = self._measured_arm(side)
        self._prime_side(side)
        gate = self._gates[side]
        now = self._port.clock()
        dt = self._dt_since(side, now)
        q_cmd, following = gate(values, measured, dt)
        if not following:
            raise ActionRejected("The arm is not following its commands")
        self._send_arm(side, q_cmd)
        if dt > self._deadman_s:
            # A stream is everything from a resume (silent past the deadman) on; only
            # the resume causes a plan worth waiting for.
            self._plan_watched[side] = True
        self._last_arm_time[side] = now

    # --- reach time: post-stream waits the demos and the on-site scripts share
    def watch_reach(self) -> None:
        """Subscribe the controller's per-side plan durations (one Float32 per arm)."""
        self._port.watch_reach(LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS)

    def _watched(self) -> list[str]:
        return [s for s in ("left", "right") if self._plan_watched.get(s)]

    def arm_settle_time(self) -> float | None:
        """The longest plan of the streams not yet waited for, or None. The reach topics
        latch, so a side's duration outlives its stream; it is offered only while that
        stream is owed a wait and forgotten once waited for."""
        sides = self._watched()
        if not sides:
            return None
        heard = [self._port.arm_settle_time() for _ in sides]
        heard = [t for t in heard if t is not None and t > 0.0]
        return max(heard) if heard else None

    def wait_for_arm_settle(self, timeout_s: float = 8.0) -> bool:
        """Sleep the owed plan's duration once the controller reports it; False when no
        plan arrives within TIMEOUT_S (topic missing, controller unarmed) — never blocks
        on a contract that only promises a plan when one exists."""
        deadline = _time.monotonic() + float(timeout_s)
        settle = self.arm_settle_time()
        while settle is None:
            if _time.monotonic() >= deadline:
                return False
            _time.sleep(0.05)
            settle = self.arm_settle_time()
        _time.sleep(settle)
        for side in self._watched():
            self._plan_watched[side] = False
        return True

    def advance(self, epoch: int, seconds: float) -> None:
        self._check_epoch(epoch)
        result = float(seconds)
        if not 0 < result <= 1:
            raise ActionRejected("Advance duration must be between zero and one second")
        self._fire_base_deadman()
        _time.sleep(result)

    def snapshot(self) -> Frame:
        """One synchronized frame. Every call is a new observation (its own sequence), as
        on the MuJoCo backend: the session and the skills key frames by (epoch, sequence),
        so a repeated key would hand a decision a cached image and make evidence loops
        reject the fresh frame as not newer. When the port has a decoded camera frame —
        real rgb, depth and intrinsics, the aligned-depth-to-rgb pair camera.md pins — the
        images pass through; otherwise the images hold nothing (black rgb, no metric
        depth, no labels): navigation still routes, and any skill that needs a click is
        refused at its own argument check."""
        sensors = self._port.sensors()
        if sensors is None:
            raise ActionRejected("No sensor frame yet")
        self._sequence += 1
        joints = np.asarray(sensors["joint_q"], dtype=float)
        blank = np.full((8, 8), np.nan, dtype=float)
        camera_frame = self._camera_frame()
        if camera_frame is not None:
            rgb, depth, intrinsics = camera_frame
        else:
            rgb = np.zeros((*blank.shape, 3), dtype=np.uint8)
            depth, intrinsics = blank, _BLANK_INTRINSICS
        world_torso, world_camera = self._poses(joints)
        return Frame(self.epoch, self._sequence, self.time,
                     rgb, depth, intrinsics,
                     world_camera,
                     world_torso,
                     self._base_pose(), joints,
                     {side: _blank_hand() for side in ("left", "right")},
                     np.zeros(depth.shape, dtype=np.int32), _BLANK_MAP, layout=self.layout)

    def _camera_frame(self):
        """The port's camera dict as (rgb, depth, intrinsics), or None until the real
        triple is complete — a frame without depth has no click geometry."""
        camera = self._port.camera()
        if camera is None:
            return None
        rgb, depth, intrinsics = camera.get("rgb"), camera.get("depth"), camera.get("intrinsics")
        if rgb is None or depth is None or intrinsics is None:
            return None
        return rgb, depth, intrinsics

    def measure(self) -> Measurement:
        sensors = self._port.sensors()
        if sensors is None:
            raise ActionRejected("No sensor frame yet")
        self._sequence += 1
        joints = np.asarray(sensors["joint_q"], dtype=float)
        world_torso, world_camera = self._poses(joints)
        return Measurement(self.epoch, self._sequence, self.time,
                           world_camera, world_torso,
                           self._base_pose(), joints,
                           {side: _blank_hand() for side in ("left", "right")},
                           layout=self.layout)

    def _poses(self, joints):
        """(world_torso, world_camera): the URDF chain from the odometry's base_link pose."""
        return self._upper_body.poses(self._port.odom(), joints)

    def _base_pose(self):
        """[x, y, yaw] on the map from the odometry's position and orientation."""
        odom = self._port.odom()
        if odom is None:
            return np.zeros(3)
        qx, qy, qz, qw = (float(v) for v in odom["orientation"])
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        position = odom["position"]
        return np.array([float(position[0]), float(position[1]), yaw])

    def stop(self, epoch: int) -> None:
        self._check_epoch(epoch)
        self._stop_base()

    # --- internals
    def _fire_base_deadman(self) -> None:
        """The stream's zero, once, when it went silent: after it the base is told quiet
        and stays quiet until a command renews the stream. Never raises — it rides the
        emergency path, and close() already sent its own zero."""
        if self._closed:
            return
        if not self._base_deadman.due(_time.monotonic()):
            return
        with self._stop_lock:
            self._port.publish_cmd_vel(0.0, 0.0, 0.0)

    def _stop_base(self) -> None:
        with self._stop_lock:
            if not self._closed:
                self._port.publish_cmd_vel(0.0, 0.0, 0.0)
        self._base_deadman.latch()

    def _measured_arm(self, side: str) -> np.ndarray:
        sensors = self._port.sensors()
        if sensors is None:
            raise ActionRejected("No sensor frame yet")
        arms = from_sensor_radians(sensors["joint_q"])
        return np.asarray(arms[side], dtype=float)

    def _dt_since(self, side: str, now: float) -> float:
        """The raw interval since this side's last accepted command. A side that never
        commanded counts as a resume (inf): its gate has nothing to step from. It is not
        clamped to the deadman — the gate needs the unclamped value to know the stream
        went silent, and applies its own min(dt, watchdog) to the rate step."""
        last = self._last_arm_time.get(side)
        return math.inf if last is None else max(now - last, 0.0)

    def _send_arm(self, side: str, q_cmd: np.ndarray) -> None:
        """Send one side's clamped block; the wire takes both blocks, radians in, and
        the port converts to degrees at the only crossing. The side not commanded this
        tick holds its last command — primed from its measured pose the first time the
        wire carries it, and re-based on it whenever that side's own stream has been
        silent past the deadman (the arm may have been moved since): otherwise the stale
        block would drag that arm back."""
        other = "right" if side == "left" else "left"
        self._prime_side(other)
        if self._dt_since(other, self._port.clock()) > self._deadman_s:
            self._gates[other].prime(self._measured_arm(other))
        left = self._gates["left"]._q_cmd if side == "right" else q_cmd
        right = q_cmd if side == "right" else self._gates["right"]._q_cmd
        self._port.publish_arm_traj(left, right)

    # --- the protocol's reset/close pair
    def reset(self) -> None:
        self.new_epoch()

    def close(self) -> None:
        # The zero must go out before the flag lands: _stop_base() writes nothing once
        # closed, and the controller only stops the base 1 s after the last command.
        self._stop_base()
        self._closed = True
        self._port.close()

    def _prime_side(self, side: str) -> None:
        """Adopt the measured pose once per epoch, so the first command ramps from where
        the arm is instead of pulling it toward the gate's zero start."""
        if side in self._primed:
            return
        self._gates[side].prime(self._measured_arm(side))
        self._primed.add(side)

    def grip(self, epoch: int, side: str, closure: float) -> None:
        raise ActionRejected("The kuavo 5W v1 has no gripper channel")

    def ensure_arm_control(self) -> None:
        """The MPC mode and external-control switch, in the order the controller wants.

        BASE_ARM, not ARM_ONLY: the demo drives the base and the arms together, and a
        permission the controller lacks shows up as success with motionless arms.
        """
        if not self._port.set_mpc_ctrl_mode(MPC_BASE_ARM):
            raise ActionRejected("The controller refused the manipulation MPC mode")
        if not self._port.set_arm_ctrl_mode(ARM_EXTERNAL):
            raise ActionRejected("The controller refused the external-control mode")
        self._arm_active = True
