import os
os.environ["QT_QPA_PLATFORM"] = "xcb"

import sys
from PyQt5.QtWidgets import QApplication
from ui_mainwindow import MainWindow

def main():
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    code = app.exec_()
    os._exit(code)   # make sure the Kinect is released on exit

if __name__ == "__main__":
    main()
