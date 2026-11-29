"""The upper body's pose on the map: odometry places base_link, the URDF chain the rest.

A Frame's world_torso and world_camera are what put a click, an arm solution and a
collision box in the world, so they are forward kinematics from the measured joints —
never a placeholder. The camera link's frame is swapped to homebody's convention here
(x right, y down, z ahead), the same swap helpers.kinematics.camera_mount applies to the
G1's d435_link.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from homebody.helpers.geometry import axis_rotation, joint_origin, skew, transform

from .profile import CAMERA_LINK, SENSOR_JOINTS, TORSO_LINK

__all__ = ["OPTICAL", "UpperBody"]

# URDF camera link (x ahead, y left, z up) -> optical (x right, y down, z ahead).
OPTICAL = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])


@dataclass(frozen=True)
class _Joint:
    """One chain joint: its origin transform and, when it moves, its name and axis."""

    origin: np.ndarray
    name: str
    cross: np.ndarray | None


class UpperBody:
    """Forward kinematics from base_link to the arms' root and to the head camera."""

    def __init__(self, urdf, root_link: str = "base_link"):
        by_child = {j.find("child").get("link"): j for j in ET.parse(urdf).getroot().findall("joint")}
        self.chains = {link: _read_chain(by_child, link, root_link)
                       for link in (TORSO_LINK, CAMERA_LINK)}

    def poses(self, odom, joint_q) -> tuple[np.ndarray, np.ndarray]:
        """(world_torso, world_camera) from the odometry and the 20-sensor joint vector.

        Without odometry the base is the map origin, so both poses sit in base_link.
        """
        angles = dict(zip(SENSOR_JOINTS, (float(value) for value in joint_q)))
        base = _base_transform(odom)
        camera = _forward(self.chains[CAMERA_LINK], angles)
        camera[:3, :3] = camera[:3, :3] @ OPTICAL
        return base @ _forward(self.chains[TORSO_LINK], angles), base @ camera


def _read_chain(by_child, link: str, root_link: str) -> tuple[_Joint, ...]:
    """One link's joints root-ward; only a moving joint carries an axis. A fixed joint
    often declares one anyway (base_to_joint does), so the type decides."""
    joints = []
    while link != root_link:
        joint = by_child[link]
        axis = joint.find("axis")
        cross = None
        if joint.get("type") != "fixed" and axis is not None:
            direction = np.fromstring(axis.get("xyz"), sep=" ")
            cross = skew(direction / np.linalg.norm(direction))
        joints.append(_Joint(joint_origin(joint), joint.get("name"), cross))
        link = joint.find("parent").get("link")
    return tuple(reversed(joints))


def _forward(chain: tuple[_Joint, ...], angles: dict[str, float]) -> np.ndarray:
    pose = np.eye(4)
    for joint in chain:
        pose = pose @ joint.origin
        if joint.cross is not None:
            pose = pose @ transform([0, 0, 0], axis_rotation(joint.cross, angles[joint.name]))
    return pose


def _base_transform(odom) -> np.ndarray:
    """base_link on the map: the odometry's position and full orientation, not yaw alone —
    a pitched or rolled base must tip the torso and the camera with it."""
    if odom is None:
        return np.eye(4)
    position = [float(value) for value in odom["position"]]
    rotation = Rotation.from_quat([float(value) for value in odom["orientation"]]).as_matrix()
    return transform(position, rotation)
