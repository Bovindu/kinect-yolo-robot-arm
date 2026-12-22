"""Hardware-free tests: kinematics, tool offset and the calibration fit.

Run from the repo root:   pip install pytest && pytest
"""
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from config import TOOL_FORWARD, TOOL_DOWN          # noqa: E402
from robot_arm import RobotArm                      # noqa: E402
from calibrate_robot import fit_rigid               # noqa: E402

arm = RobotArm()


def reachable_targets(n=100, seed=0):
    """Random gripper-centre targets (cm) the arm can reach."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        r, a, z = rng.uniform(14, 24), rng.uniform(-60, 60), rng.uniform(-18, -6)
        p = np.array([r * np.cos(np.radians(a)), r * np.sin(np.radians(a)), z])
        try:
            arm.inverse_kinematics(*arm.tool_to_wrist(*p))
        except ValueError:
            continue
        out.append(p)
    return out


def test_ik_fk_round_trip():
    for p in reachable_targets():
        w = arm.tool_to_wrist(*p)
        angles = arm.inverse_kinematics(*w)
        assert np.allclose(arm.forward_kinematics(*angles), w, atol=1e-9)


def test_gripper_centre_lands_on_target():
    """The whole point of the offset: tool position == requested position."""
    for p in reachable_targets():
        angles = arm.inverse_kinematics(*arm.tool_to_wrist(*p))
        assert np.allclose(arm.tool_position(*angles), p, atol=1e-9)


def test_offset_is_forward_and_down():
    x, y, z = arm.tool_to_wrist(20.0, 0.0, -10.0)
    assert x == pytest.approx(20.0 - TOOL_FORWARD)   # wrist is closer to the base
    assert y == pytest.approx(0.0)
    assert z == pytest.approx(-10.0 + TOOL_DOWN)     # wrist is higher than the tool


def test_offset_keeps_azimuth():
    x, y, z = arm.tool_to_wrist(15.0, 15.0, -10.0)
    assert np.arctan2(y, x) == pytest.approx(np.pi / 4)


def test_target_too_close_to_base():
    with pytest.raises(ValueError):
        arm.tool_to_wrist(1.0, 0.0, -10.0)


def test_out_of_reach():
    with pytest.raises(ValueError):
        arm.inverse_kinematics(40.0, 0.0, 0.0)


def test_calibration_fit_recovers_transform():
    rng = np.random.default_rng(1)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    t_true = np.array([120.0, -800.0, -150.0])
    cam = rng.uniform(-300, 300, size=(12, 3)) + np.array([0, 0, 900])
    rob = cam @ q.T + t_true
    R_fit, t_fit, _ = fit_rigid(cam, rob)
    assert np.allclose(R_fit, q, atol=1e-9)
    assert np.allclose(t_fit, t_true, atol=1e-6)
