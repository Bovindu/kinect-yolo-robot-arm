import numpy as np
import serial, time
from config import L1, L2, TOOL_FORWARD, TOOL_DOWN


class RobotArm:
    def __init__(self):
        self.ser = None

    def connect(self, port):
        if self.ser is not None and self.ser.is_open:
            self.ser.close()
        self.ser = serial.Serial(port, 19200, timeout=1)
        time.sleep(2)

    # ---------------- kinematics (all lengths in cm) ---------------- #
    def tool_to_wrist(self, x, y, z):
        """Gripper-centre target -> target for the end of link 2 (what the IK solves).

        The gripper stays level, so its offset is constant in the arm's vertical
        plane: TOOL_FORWARD outward and TOOL_DOWN below the end of link 2.
        """
        r = np.hypot(x, y)
        if r <= TOOL_FORWARD:
            raise ValueError("Target too close to the base for this tool offset")
        s = (r - TOOL_FORWARD) / r          # same azimuth, shorter radius
        return x * s, y * s, z + TOOL_DOWN

    def inverse_kinematics(self, x, y, z):
        """Position of the end of link 2 -> (theta0, theta1, theta2) in degrees."""
        theta0 = np.arctan2(y, x)
        r = np.sqrt(x**2 + y**2)
        D = (r**2 + z**2 - L1**2 - L2**2) / (2 * L1 * L2)

        if abs(D) > 1.0:
            raise ValueError("Target out of reach")

        theta2 = np.arctan2(-np.sqrt(1 - D**2), D)
        theta1 = np.arctan2(z, r) - np.arctan2(L2 * np.sin(theta2), L1 + L2 * np.cos(theta2))

        theta0_deg = np.degrees(theta0)
        theta1_deg = 90.0 - np.degrees(theta1)
        theta2_deg = 90.0 - (np.degrees(theta1) + np.degrees(theta2))

        elbow_angle = abs(theta1_deg - theta2_deg)
        if not 50 <= elbow_angle <= 130:
            raise ValueError(f"Elbow angle {elbow_angle:.1f}° out of range")

        return theta0_deg, theta1_deg, theta2_deg

    def forward_kinematics(self, theta0_deg, theta1_deg, theta2_deg):
        """Inverse of inverse_kinematics: command angles -> end of link 2 (x, y, z)."""
        e1 = np.radians(90.0 - theta1_deg)      # elevation of link 1
        e2 = np.radians(90.0 - theta2_deg)      # elevation of link 2
        r = L1 * np.cos(e1) + L2 * np.cos(e2)
        z = L1 * np.sin(e1) + L2 * np.sin(e2)
        a = np.radians(theta0_deg)
        return np.array([r * np.cos(a), r * np.sin(a), z])

    def tool_position(self, theta0_deg, theta1_deg, theta2_deg):
        """Where the gripper centre is for the given command angles."""
        wrist = self.forward_kinematics(theta0_deg, theta1_deg, theta2_deg)
        a = np.radians(theta0_deg)
        return wrist + np.array([TOOL_FORWARD * np.cos(a), TOOL_FORWARD * np.sin(a), -TOOL_DOWN])

    # ---------------- serial ---------------- #
    def send_command(self, theta0, theta1, theta2, gripper):
        cmd = f"0,0,{theta0:.1f},{theta1:.1f},{theta2:.1f},{gripper},800,600,"
        if self.ser and self.ser.writable():
            self.ser.write(cmd.encode())
