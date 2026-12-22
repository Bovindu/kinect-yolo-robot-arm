import numpy as np
import time
from collections import deque
from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QLabel,
    QPushButton, QComboBox, QLineEdit, QGroupBox, QSizePolicy
)
from PyQt5.QtGui import QFont, QPalette, QColor, QIntValidator, QPixmap
from PyQt5.QtCore import Qt

from signals import WorkerSignals
from kinect_thread import KinectThread
from robot_arm import RobotArm
from config import R, t, HOVER

# shared buffer for last coordinates
recent_coords = deque(maxlen=10)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.robot = RobotArm()
        self.signals = WorkerSignals()
        self.setup_ui()
        self.setup_threads()

    # ---------------- UI Setup ---------------- #
    def setup_ui(self):
        self.setWindowTitle("3D Coordinate Monitor")
        self.setGeometry(100, 100, 1100, 750)

        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)

        # --- Left Panel: Coordinate Monitoring --- #
        left_panel = QGroupBox("Coordinate Monitoring")
        left_panel.setMinimumWidth(400)
        left_layout = QVBoxLayout(left_panel)

        self.latest_label = QLabel("Latest: —")
        self.avg_label = QLabel("Average: —")
        self.transformed_label = QLabel("Transformed: —")

        for label in [self.latest_label, self.avg_label, self.transformed_label]:
            label.setFont(QFont("Arial", 12))
            label.setStyleSheet("QLabel { padding: 8px; }")
            left_layout.addWidget(label)

        btn_style = """
            QPushButton {
                background-color: #4CAF50;
                border: none;
                color: white;
                padding: 8px 16px;
                font-size: 14px;
                margin: 4px 2px;
                border-radius: 4px;
            }
            QPushButton:hover { background-color: #45a049; }
            QPushButton:pressed { background-color: #3e8e41; }
        """

        self.avg_btn = QPushButton("Compute Average (Last 10)")
        self.transform_btn = QPushButton("Transform Average")
        self.send_btn = QPushButton("Send to Robot Arm")

        for btn in [self.avg_btn, self.transform_btn, self.send_btn]:
            btn.setStyleSheet(btn_style)
            btn.setFont(QFont("Arial", 10))
            left_layout.addWidget(btn)

        self.avg_btn.clicked.connect(self.compute_average)
        self.transform_btn.clicked.connect(self.update_transformed_label)
        self.send_btn.clicked.connect(self.send_to_robot_arm)

        # --- Right Panel: Controls --- #
        right_panel = QGroupBox("Control Panel")
        right_layout = QVBoxLayout(right_panel)

        # Serial connection
        serial_group = QGroupBox("Serial Connection")
        serial_layout = QVBoxLayout(serial_group)

        self.com_port_combo = QComboBox()
        self.com_port_combo.addItems(["/dev/ttyUSB0", "/dev/ttyUSB1", "/dev/ttyACM0", "/dev/ttyACM1"])
        self.com_port_combo.setCurrentText("/dev/ttyUSB0")

        self.connect_btn = QPushButton("Connect")
        self.connect_btn.setStyleSheet(btn_style)
        self.connect_btn.clicked.connect(self.connect_serial)

        self.status_label = QLabel("Status: Not connected")
        self.status_label.setStyleSheet("QLabel { color: #666; font-style: italic; }")

        serial_layout.addWidget(QLabel("Port:"))
        serial_layout.addWidget(self.com_port_combo)
        serial_layout.addWidget(self.connect_btn)
        serial_layout.addWidget(self.status_label)

        # Gripper control
        gripper_group = QGroupBox("Gripper Control")
        gripper_layout = QVBoxLayout(gripper_group)

        self.grip_input = QLineEdit("90")
        self.grip_input.setValidator(QIntValidator(50, 90))
        self.grip_input.setStyleSheet("QLineEdit { padding: 6px; }")

        gripper_layout.addWidget(QLabel("Gripper Position (50-90):"))
        gripper_layout.addWidget(self.grip_input)

        # Video display (bottom right)
        video_group = QGroupBox("Kinect RGB")
        video_layout = QVBoxLayout(video_group)
        self.video_label = QLabel("Waiting for camera...")
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(320, 240)
        self.video_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.video_label.setStyleSheet("QLabel { background: #111; }")
        video_layout.addWidget(self.video_label)

        right_layout.addWidget(serial_group)
        right_layout.addWidget(gripper_group)
        right_layout.addWidget(video_group, 1)   # takes the remaining space

        main_layout.addWidget(left_panel)
        main_layout.addWidget(right_panel)

        self.set_dark_theme()

    def set_dark_theme(self):
        dark_palette = QPalette()
        dark_palette.setColor(QPalette.Window, QColor(53, 53, 53))
        dark_palette.setColor(QPalette.WindowText, Qt.white)
        dark_palette.setColor(QPalette.Base, QColor(25, 25, 25))
        dark_palette.setColor(QPalette.AlternateBase, QColor(53, 53, 53))
        dark_palette.setColor(QPalette.ToolTipBase, Qt.white)
        dark_palette.setColor(QPalette.ToolTipText, Qt.white)
        dark_palette.setColor(QPalette.Text, Qt.white)
        dark_palette.setColor(QPalette.Button, QColor(53, 53, 53))
        dark_palette.setColor(QPalette.ButtonText, Qt.white)
        dark_palette.setColor(QPalette.BrightText, Qt.red)
        dark_palette.setColor(QPalette.Link, QColor(42, 130, 218))
        dark_palette.setColor(QPalette.Highlight, QColor(42, 130, 218))
        dark_palette.setColor(QPalette.HighlightedText, Qt.black)
        self.setPalette(dark_palette)

        self.setStyleSheet("""
            QGroupBox {
                border: 1px solid gray;
                border-radius: 5px;
                margin-top: 10px;
                padding-top: 15px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 3px;
            }
            QLineEdit, QComboBox {
                background: #333;
                border: 1px solid #555;
                border-radius: 3px;
                padding: 3px;
            }
        """)

    # ---------------- Threads ---------------- #
    def setup_threads(self):
        self.signals.coord_received.connect(self.update_coord_display)
        self.signals.status_update.connect(self.update_status)
        self.signals.frame_ready.connect(self.update_frame)

        self.kinect_thread = KinectThread(self.signals)
        self.kinect_thread.start()

    # ---------------- Coordinate Handling ---------------- #
    def update_coord_display(self, x, y, z):
        self.latest_label.setText(f"Latest: X={x:.2f}, Y={y:.2f}, Z={z:.2f}")
        recent_coords.append((x, y, z))

    def update_frame(self, img):
        pix = QPixmap.fromImage(img).scaled(
            self.video_label.size(), Qt.KeepAspectRatio, Qt.FastTransformation)
        self.video_label.setPixmap(pix)

    def compute_average(self):
        if recent_coords:
            avg = np.mean(np.array(recent_coords), axis=0)
            self.avg_label.setText(
                f"Average: X={avg[0]:.2f}, Y={avg[1]:.2f}, Z={avg[2]:.2f}"
            )

    def get_transformed_avg(self):
        if not recent_coords:
            return None
        avg = np.mean(np.array(recent_coords), axis=0)
        return R @ avg + t

    def update_transformed_label(self):
        transformed = self.get_transformed_avg()
        if transformed is not None:
            self.transformed_label.setText(
                f"Transformed: X={transformed[0]:.2f}, Y={transformed[1]:.2f}, Z={transformed[2]:.2f}"
            )

    # ---------------- Serial & Robot Arm ---------------- #
    def connect_serial(self):
        try:
            port = self.com_port_combo.currentText()
            self.robot.connect(port)
            self.update_status(f"Connected to {port}", "green")
        except Exception as e:
            self.update_status(f"Failed to connect: {e}", "red")

    def send_to_robot_arm(self):
        if not self.robot.ser or not self.robot.ser.is_open:
            self.update_status("Serial not connected", "red")
            return

        transformed = self.get_transformed_avg()
        if transformed is None:
            self.update_status("No coordinates to send", "red")
            return

        x, y, z = transformed / 10.0          # gripper-centre target, mm -> cm
        try:
            # the IK solves for the end of link 2, so shift the target by the tool offset
            xw, yw, zw = self.robot.tool_to_wrist(x, y, z)

            a0, a1, a2 = self.robot.inverse_kinematics(xw, yw, zw + HOVER)
            self.robot.send_command(a0, a1, a2, 50)       # hover above the target
            time.sleep(3)

            theta0, theta1, theta2 = self.robot.inverse_kinematics(xw, yw, zw)
            gripper = int(self.grip_input.text())
            self.robot.send_command(theta0, theta1, theta2, gripper)
            self.update_status(
                f"Tool target ({x:.1f},{y:.1f},{z:.1f}) -> wrist ({xw:.1f},{yw:.1f},{zw:.1f}) cm",
                "green")
        except Exception as e:
            self.update_status(f"Error: {e}", "red")

    # ---------------- Status & Close ---------------- #
    def update_status(self, message, color):
        self.status_label.setText(f"Status: {message}")
        self.status_label.setStyleSheet(f"QLabel {{ color: {color}; font-style: italic; }}")

    def closeEvent(self, event):
        self.kinect_thread.stop()
        self.kinect_thread.wait(5000)
        if self.robot.ser and self.robot.ser.is_open:
            self.robot.ser.close()
        event.accept()
