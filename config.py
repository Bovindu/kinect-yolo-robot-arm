"""Project configuration: model, camera intrinsics, arm geometry, calibration, tool offset.

Coordinate conventions
----------------------
Camera frame (what kinect_thread.py emits, millimetres):
    X to the right of the image, Y DOWN the image, Z forward (depth).
Robot frame (after R @ p + t, divided by 10 -> centimetres):
    origin on the arm's vertical axis at shoulder height, x forward, y left, z up
    (so a table below the shoulder has negative z).
"""
import os
import numpy as np

# --- YOLO model -------------------------------------------------------------
# Put your trained weights next to this file as my_model.pt, or set MODEL_PATH.
MODEL_PATH = os.environ.get(
    "MODEL_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "my_model.pt"),
)

# --- Kinect camera intrinsics (640x480 RGB, registered depth) ---------------
# Nominal values. For best accuracy run tools/calibrate_intrinsics.py and paste
# the FX/FY/CX/CY it prints here, then redo the robot calibration (R, t below).
FX = FY = 285.63 * 2
CX, CY = 320.0, 240.0

# --- Arm geometry -----------------------------------------------------------
L1, L2 = 14.0, 14.0   # link lengths (cm), pivot to pivot

# --- Camera -> robot calibration (rigid transform, mm) ----------------------
# p_robot = R @ p_camera + t
# THESE VALUES BELONG TO THE ORIGINAL SETUP. Camera and arm positions differ in
# every installation, so recompute them with tools/calibrate_robot.py.
R = np.array([
    [ 0.9954, -0.0952, 0.0091],
    [-0.0041,  0.0526,  0.9986],
    [-0.0955, -0.9941,  0.0519]
])
t = np.array([17.0, -970.7, -152.2])

# --- End effector (cm) ------------------------------------------------------
# Offset of the gripper centre from the END OF LINK 2 (the pivot the IK solves
# for). The parallelogram linkage keeps the gripper level, so this vector is
# constant: TOOL_FORWARD outward along the arm direction, TOOL_DOWN below it.
TOOL_FORWARD = 3.07
TOOL_DOWN = 6.57
HOVER = 4.0           # height above the target the arm stops at before descending
