import cv2
import numpy as np
import freenect
from PyQt5.QtCore import QThread
from PyQt5.QtGui import QImage
from ultralytics import YOLO

from config import MODEL_PATH, FX, FY, CX, CY


def depth_at(depth, u, v, k=3):
    """Median depth (mm) in a small window; ignores invalid (0) pixels."""
    h, w = depth.shape
    patch = depth[max(0, v - k):min(h, v + k + 1), max(0, u - k):min(w, u + k + 1)]
    valid = patch[patch > 0]
    return float(np.median(valid)) if valid.size else 0.0


class KinectThread(QThread):
    def __init__(self, signals):
        super().__init__()
        self.signals = signals
        self._running = True

    def stop(self):
        self._running = False

    def run(self):
        try:
            self.signals.status_update.emit("Loading YOLO model...", "orange")
            model = YOLO(MODEL_PATH)
        except Exception as e:
            self.signals.status_update.emit(f"Model error: {e}", "red")
            return

        self.signals.status_update.emit("Kinect running", "green")

        while self._running:
            video = freenect.sync_get_video()
            depth_res = freenect.sync_get_depth(format=freenect.DEPTH_REGISTERED)
            if video is None or depth_res is None:
                self.signals.status_update.emit("No frame from Kinect", "red")
                self.msleep(200)
                continue

            rgb = np.ascontiguousarray(video[0])        # 480x640x3, RGB
            depth = depth_res[0]                        # 480x640, mm
            bgr = np.ascontiguousarray(rgb[:, :, ::-1]) # YOLO expects BGR (as with cv2)

            results = model.predict(bgr, imgsz=640, conf=0.5, verbose=False)

            for box in results[0].boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                label = model.names[int(box.cls)]
                cv2.rectangle(rgb, (x1, y1), (x2, y2), (0, 255, 0), 2)

                u, v = (x1 + x2) // 2, (y1 + y2) // 2
                if not (0 <= u < 640 and 0 <= v < 480):
                    continue
                z = depth_at(depth, u, v)
                if z <= 0:
                    continue

                x = (u - CX) * z / FX
                y = (v - CY) * z / FY
                self.signals.coord_received.emit(float(x), float(y), float(z))

                cv2.circle(rgb, (u, v), 4, (255, 0, 0), -1)
                cv2.putText(rgb, f"{label} X:{x:.0f} Y:{y:.0f} Z:{z:.0f}", (x1, max(15, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            h, w, _ = rgb.shape
            img = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
            self.signals.frame_ready.emit(img)

        freenect.sync_stop()
