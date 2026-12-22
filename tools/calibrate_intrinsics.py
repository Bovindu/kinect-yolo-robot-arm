"""
calibrate_intrinsics.py - Kinect v1 RGB camera intrinsic calibration (checkerboard).

1. Print a checkerboard, stick it on something flat and rigid.
2. Set COLS/ROWS (INNER corners) and SQUARE_MM (measured with a ruler) below.
3. Run:  python tools/calibrate_intrinsics.py
4. Move the board to 15-25 different poses, press Space when corners are drawn.
5. Click Calibrate. Results are printed and saved to kinect_rgb_intrinsics.npz

Close main.py / freenect-glview first: only one program can hold the Kinect.
"""
import os
os.environ["QT_QPA_PLATFORM"] = "xcb"

import sys
import cv2
import numpy as np
import freenect
from PyQt5.QtCore import QTimer
from PyQt5.QtGui import QImage, QKeySequence, QPixmap
from PyQt5.QtWidgets import (QApplication, QHBoxLayout, QLabel, QMainWindow,
                             QPushButton, QShortcut, QVBoxLayout, QWidget)

COLS, ROWS = 9, 6        # inner corners (a board with 10x7 squares has 9x6)
SQUARE_MM = 25.0         # side of one square, measured on the printed board
W, H = 640, 480
CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)


class Win(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Kinect RGB intrinsic calibration")

        # 3D corner positions of the board in its own frame (Z = 0 plane), in mm
        self.objp = np.zeros((ROWS * COLS, 3), np.float32)
        self.objp[:, :2] = np.mgrid[0:COLS, 0:ROWS].T.reshape(-1, 2) * SQUARE_MM
        self.obj_pts, self.img_pts = [], []
        self.corners = None

        self.video = QLabel()
        self.video.setFixedSize(W, H)
        self.info = QLabel("Show the board to the camera. Corners turn coloured when found.")
        self.info.setWordWrap(True)
        self.info.setStyleSheet("QLabel { font: 13px monospace; padding: 6px; }")
        self.cap_btn = QPushButton("Capture (Space)")
        self.cal_btn = QPushButton("Calibrate")
        self.reset_btn = QPushButton("Reset")

        row = QHBoxLayout()
        for b in (self.cap_btn, self.cal_btn, self.reset_btn):
            row.addWidget(b)
        central = QWidget()
        lay = QVBoxLayout(central)
        lay.addWidget(self.video)
        lay.addLayout(row)
        lay.addWidget(self.info)
        self.setCentralWidget(central)

        self.cap_btn.clicked.connect(self.capture)
        self.cal_btn.clicked.connect(self.calibrate)
        self.reset_btn.clicked.connect(self.reset)
        QShortcut(QKeySequence(Qt_Key_Space()), self, activated=self.capture)

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(40)

    def tick(self):
        res = freenect.sync_get_video()
        if res is None:
            return
        rgb = np.ascontiguousarray(res[0])
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        found, corners = cv2.findChessboardCorners(gray, (COLS, ROWS), cv2.CALIB_CB_FAST_CHECK)
        self.corners = None
        show = rgb.copy()
        if found:
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), CRITERIA)
            self.corners = corners
            cv2.drawChessboardCorners(show, (COLS, ROWS), corners, found)
        img = QImage(show.data, W, H, 3 * W, QImage.Format_RGB888).copy()
        self.video.setPixmap(QPixmap.fromImage(img))

    def capture(self):
        if self.corners is None:
            self.info.setText("No board detected - not captured. Improve lighting / keep the whole board visible.")
            return
        self.obj_pts.append(self.objp.copy())
        self.img_pts.append(self.corners.copy())
        self.info.setText(f"Captured {len(self.img_pts)} images (aim for 15-25, varied poses).")

    def reset(self):
        self.obj_pts, self.img_pts = [], []
        self.info.setText("Reset. 0 images captured.")

    def calibrate(self):
        n = len(self.img_pts)
        if n < 10:
            self.info.setText(f"Only {n} images. Capture at least 10 (15-25 is better).")
            return
        rms, K, dist, _, _ = cv2.calibrateCamera(self.obj_pts, self.img_pts, (W, H), None, None)
        np.savez("kinect_rgb_intrinsics.npz", K=K, dist=dist, rms=rms)
        text = (f"images: {n}   reprojection RMS: {rms:.3f} px "
                f"({'good' if rms < 0.5 else 'okay' if rms < 1.0 else 'poor - redo'})\n"
                f"FX = {K[0, 0]:.2f}\nFY = {K[1, 1]:.2f}\n"
                f"CX = {K[0, 2]:.2f}\nCY = {K[1, 2]:.2f}\n"
                f"dist (k1,k2,p1,p2,k3) = {np.round(dist.ravel(), 4)}\n"
                f"Saved to kinect_rgb_intrinsics.npz  -> copy FX/FY/CX/CY into config.py")
        print(text)
        self.info.setText(text)

    def closeEvent(self, e):
        self.timer.stop()
        freenect.sync_stop()
        e.accept()


def Qt_Key_Space():
    from PyQt5.QtCore import Qt
    return Qt.Key_Space


if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = Win()
    w.show()
    code = app.exec_()
    os._exit(code)
