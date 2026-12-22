"""
depth_probe.py - Kinect v1 RGB-D viewer.
Move the mouse over the video and read the depth (and X/Y/Z) at that pixel.

Run (from the repo root):  python tools/depth_probe.py
Close main.py / freenect-glview first: only one program can hold the Kinect.
"""
import os
os.environ["QT_QPA_PLATFORM"] = "xcb"

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import freenect
from config import FX, FY, CX, CY
from PyQt5.QtCore import QThread, Qt, pyqtSignal
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (QApplication, QCheckBox, QLabel, QMainWindow,
                             QVBoxLayout, QWidget)

W, H = 640, 480
WIN = 2                       # median window half-size (5x5)


class KinectThread(QThread):
    frame_ready = pyqtSignal(object, object)   # rgb (480x640x3), depth (480x640, mm)
    error = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self._running = True

    def stop(self):
        self._running = False

    def run(self):
        while self._running:
            video = freenect.sync_get_video()
            depth = freenect.sync_get_depth(format=freenect.DEPTH_REGISTERED)
            if video is None or depth is None:
                self.error.emit("No frame from Kinect (is it plugged in / used elsewhere?)")
                self.msleep(300)
                continue
            self.frame_ready.emit(np.ascontiguousarray(video[0]),
                                  np.ascontiguousarray(depth[0]))
        freenect.sync_stop()


class VideoLabel(QLabel):
    """Fixed 640x480 label so widget coordinates == image pixel coordinates."""
    moved = pyqtSignal(int, int)
    left = pyqtSignal()

    def __init__(self):
        super().__init__("Waiting for Kinect...")
        self.setFixedSize(W, H)
        self.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        self.setContentsMargins(0, 0, 0, 0)
        self.setMouseTracking(True)
        self.setStyleSheet("QLabel { background: #111; color: #ccc; }")

    def mouseMoveEvent(self, e):
        self.moved.emit(e.x(), e.y())

    def leaveEvent(self, e):
        self.left.emit()


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Kinect depth probe")
        self.rgb = None
        self.depth = None
        self.cursor = None            # (u, v) in image pixels

        self.video = VideoLabel()
        self.readout = QLabel("Move the mouse over the video")
        self.readout.setStyleSheet("QLabel { font: 14px monospace; padding: 6px; }")
        self.depth_cb = QCheckBox("Show depth colour map")

        central = QWidget()
        lay = QVBoxLayout(central)
        lay.addWidget(self.video)
        lay.addWidget(self.readout)
        lay.addWidget(self.depth_cb)
        self.setCentralWidget(central)

        self.video.moved.connect(self.on_move)
        self.video.left.connect(self.on_leave)
        self.depth_cb.stateChanged.connect(self.redraw)

        self.thread_k = KinectThread()
        self.thread_k.frame_ready.connect(self.on_frame)
        self.thread_k.error.connect(self.readout.setText)
        self.thread_k.start()

    # ---------- events ---------- #
    def on_frame(self, rgb, depth):
        self.rgb, self.depth = rgb, depth
        self.redraw()

    def on_move(self, x, y):
        self.cursor = (min(max(x, 0), W - 1), min(max(y, 0), H - 1))
        self.redraw()

    def on_leave(self):
        self.cursor = None
        self.readout.setText("Move the mouse over the video")
        self.redraw()

    # ---------- depth lookup ---------- #
    def depth_at(self, u, v):
        patch = self.depth[max(0, v - WIN):v + WIN + 1, max(0, u - WIN):u + WIN + 1]
        valid = patch[patch > 0]
        return float(np.median(valid)) if valid.size else 0.0

    # ---------- drawing ---------- #
    def redraw(self, *_):
        if self.rgb is None:
            return

        if self.depth_cb.isChecked():
            d8 = np.clip((self.depth.astype(np.float32) - 500) / 3500 * 255, 0, 255).astype(np.uint8)
            img = cv2.applyColorMap(d8, cv2.COLORMAP_JET)   # BGR
            img[self.depth == 0] = 0
            img = np.ascontiguousarray(img[:, :, ::-1])     # to RGB
        else:
            img = self.rgb.copy()

        if self.cursor is not None:
            u, v = self.cursor
            z = self.depth_at(u, v)
            cv2.drawMarker(img, (u, v), (255, 0, 0), cv2.MARKER_CROSS, 20, 2)

            if z > 0:
                x = (u - CX) * z / FX
                y = (v - CY) * z / FY          # Y down, same as kinect_thread.py
                label = f"{z:.0f} mm"
                self.readout.setText(
                    f"pixel ({u:3d},{v:3d})   depth {z:.0f} mm ({z / 1000:.3f} m)   "
                    f"X {x:.0f}  Y {y:.0f}  Z {z:.0f} mm")
            else:
                label = "no depth"
                self.readout.setText(f"pixel ({u:3d},{v:3d})   no valid depth here "
                                     f"(too close/far, shadow, or shiny surface)")

            tx = u + 12 if u < W - 110 else u - 110
            ty = v - 12 if v > 25 else v + 25
            cv2.putText(img, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
            cv2.putText(img, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)

        qimg = QImage(img.data, W, H, 3 * W, QImage.Format_RGB888).copy()
        self.video.setPixmap(QPixmap.fromImage(qimg))

    def closeEvent(self, event):
        self.thread_k.stop()
        self.thread_k.wait(5000)
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    code = app.exec_()
    os._exit(code)      # make sure the Kinect is released
