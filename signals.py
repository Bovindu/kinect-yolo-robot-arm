from PyQt5.QtCore import QObject, pyqtSignal
from PyQt5.QtGui import QImage

class WorkerSignals(QObject):
    coord_received = pyqtSignal(float, float, float)
    status_update = pyqtSignal(str, str)
    frame_ready = pyqtSignal(QImage)
