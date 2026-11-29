"""seam: the torso and head-camera poses on the map, from the URDF chain plus odometry.

A camera pixel has world geometry only when world_camera is the camera's true pose; the
identity placeholder it replaced put every clicked point on the world origin's axis, and
world_torso at the origin leaves every arm pose (and so every pick/place target) wrong.
"""
import numpy as np
import pytest
from test_backend_seam import FakePort

from homebody.backends.kuavo.backend import KuavoBackend
from homebody.backends.kuavo.profile import urdf_path

# Zero-pose facts from the vendored biped_s62 URDF, base_link frame (metres).
TORSO_ZERO = [0.11575, 0.0, 0.96316]  # waist_yaw_link, the arms' root
CAMERA_ZERO = [0.231192, 0.0475, 1.459929]  # head_camera_depth, the depth stream's frame
# The two head joints' indices in the 20-sensor order: waist_yaw, then zhead_2 (pitch).
WAIST_YAW, HEAD_PITCH = 3, 19


def make_backend(joint_q=None, odom=None):
    port = FakePort(joint_q=[0.0] * 20 if joint_q is None else joint_q)
    port.odom_value = odom
    return KuavoBackend(port=port, urdf=urdf_path()), port


def odom_at(position, yaw):
    return {
        "stamp": 100.0, "position": list(position),
        "orientation": [0.0, 0.0, np.sin(yaw / 2), np.cos(yaw / 2)],
        "linear": [0.0, 0.0, 0.0], "angular": [0.0, 0.0, 0.0],
    }


def test_torso_pose_is_the_arms_root_link_in_the_base_frame():
    backend, _ = make_backend()
    frame = backend.snapshot()
    assert frame.world_torso[:3, 3] == pytest.approx(TORSO_ZERO, abs=1e-4)


def test_camera_pose_is_the_depth_link_in_the_base_frame():
    backend, _ = make_backend()
    frame = backend.snapshot()
    assert frame.world_camera[:3, 3] == pytest.approx(CAMERA_ZERO, abs=1e-4)


def test_camera_optical_axis_looks_forward_and_slightly_down():
    """homebody's camera frame is x right, y down, z ahead; z is what clicks project on."""
    backend, _ = make_backend()
    axis = backend.snapshot().world_camera[:3, 2]
    assert axis == pytest.approx([0.9426, 0.0, -0.3341], abs=1e-4)


def test_head_pitch_moves_the_camera_but_not_the_torso():
    backend, _ = make_backend()
    still = backend.snapshot()
    joint_q = [0.0] * 20
    joint_q[HEAD_PITCH] = -0.3  # zhead_2: pitch down
    backend, _ = make_backend(joint_q=joint_q)
    moved = backend.snapshot()
    assert np.linalg.norm(moved.world_camera[:3, 3] - still.world_camera[:3, 3]) > 0.01
    assert moved.world_camera[:3, 2] != pytest.approx(still.world_camera[:3, 2], abs=1e-4)
    assert moved.world_torso[:3, 3] == pytest.approx(still.world_torso[:3, 3], abs=1e-9)


def test_waist_yaw_turns_the_whole_upper_body():
    joint_q = [0.0] * 20
    joint_q[WAIST_YAW] = 0.5  # waist_yaw: the torso and the camera above it turn together
    backend, _ = make_backend(joint_q=joint_q)
    frame = backend.snapshot()
    assert frame.world_torso[:3, 0] == pytest.approx([np.cos(0.5), np.sin(0.5), 0.0], abs=1e-6)
    # The camera's axes are optical: x is its right, y its down, z its forward. The 19.5
    # deg mount pitch tilts down and forward together, so y is not plain world -z.
    right, down = frame.world_camera[:3, 0], frame.world_camera[:3, 1]
    assert right == pytest.approx([np.sin(0.5), -np.cos(0.5), 0.0], abs=1e-6)  # base -y turned
    assert down[2] < -0.9  # down is mostly world -z, tilted by the mount pitch
    assert np.cross(right, down) == pytest.approx(frame.world_camera[:3, 2], abs=1e-9)
    forward = frame.world_camera[:3, 2]
    expected = np.array([0.9426, 0.0, -0.3341])  # the zero-yaw optical axis, base frame
    turned = np.array([[np.cos(0.5), -np.sin(0.5), 0.0],
                       [np.sin(0.5), np.cos(0.5), 0.0],
                       [0.0, 0.0, 1.0]])
    assert forward == pytest.approx(turned @ expected, abs=1e-4)


def test_odometry_places_the_poses_on_the_map():
    yaw = np.pi / 2
    backend, _ = make_backend(odom=odom_at([1.0, 2.0, 0.5], yaw))
    frame = backend.snapshot()
    turned = np.array([0.0, TORSO_ZERO[0], TORSO_ZERO[2]])
    assert frame.world_torso[:3, 3] == pytest.approx(turned + [1.0, 2.0, 0.5], abs=1e-6)
    assert frame.base_pose == pytest.approx([1.0, 2.0, yaw])


def test_measure_and_snapshot_share_the_poses():
    backend, _ = make_backend(odom=odom_at([0.3, -0.2, 0.0], 0.7))
    frame, measured = backend.snapshot(), backend.measure()
    assert measured.world_torso == pytest.approx(frame.world_torso)
    assert measured.world_camera == pytest.approx(frame.world_camera)


def test_a_click_projects_along_the_camera_ray():
    """The end this seam exists for: a pixel's depth lands on the optical ray in the world."""
    backend, port = make_backend()
    port.camera_value = {"rgb": np.zeros((3, 3, 3), np.uint8),
                         "depth": np.full((3, 3), 2.0),
                         "intrinsics": np.array([[100.0, 0.0, 1.0],
                                                 [0.0, 100.0, 1.0],
                                                 [0.0, 0.0, 1.0]])}
    frame = backend.snapshot()
    expected = frame.world_camera[:3, 3] + 2.0 * frame.world_camera[:3, 2]
    assert frame.point(1, 1) == pytest.approx(expected, abs=1e-9)


def test_a_tilted_base_carries_into_the_torso_pose():
    """Odometry's full orientation is used, not just yaw: a rolled base rolls the torso."""
    odom = odom_at([0.0, 0.0, 0.0], 0.0)
    odom["orientation"] = [np.sin(0.1 / 2), 0.0, 0.0, np.cos(0.1 / 2)]  # 0.1 rad roll
    backend, _ = make_backend(odom=odom)
    torso = backend.snapshot().world_torso
    assert torso[:3, 0] == pytest.approx([1.0, 0.0, 0.0], abs=1e-6)
    assert torso[:3, 1] == pytest.approx([0.0, np.cos(0.1), np.sin(0.1)], abs=1e-6)


def test_a_backend_without_the_urdf_is_refused_at_construction():
    """No URDF means no arm limits and no frame poses: a backend that accepted every
    target and put the camera at the origin must not exist, even briefly."""
    with pytest.raises(ValueError, match="URDF"):
        KuavoBackend(port=FakePort(joint_q=[0.0] * 20), urdf=None)
