# Kinect + YOLO Robot Arm Picker

Detects objects with a **YOLO** model on a **Kinect v1** (model 1414), measures their 3D position from the depth image, converts it into the robot's coordinate frame, and drives a 3-DOF robot arm to the object over a serial port. Everything runs in one PyQt5 application on **Ubuntu** using `libfreenect`.

| Arm at one end of its elbow range | Arm at the other end |
|---|---|
| ![Arm, elbow limit 130°](docs/images/arm_elbow_130deg.jpg) | ![Arm, elbow limit 50°](docs/images/arm_elbow_50deg.jpg) |

The elbow angle is limited to 50°–130° in software (`robot_arm.py`). The gripper is mounted on a parallelogram linkage, so it stays level in every pose.

## How it works

```mermaid
flowchart LR
    K["Kinect v1<br/>RGB + registered depth"] --> T["KinectThread<br/>YOLO + depth lookup"]
    T -- "X, Y, Z (camera, mm)" --> G["GUI<br/>average of last 10"]
    T -- "annotated frame" --> G
    G -- "R·p + t" --> F["Robot frame (cm)"]
    F -- "minus tool offset" --> I["Inverse kinematics"]
    I -- "serial" --> A["Robot arm"]
```

1. **Detection.** `kinect_thread.py` grabs an RGB frame and a depth frame, runs YOLO on the RGB frame, and takes the centre of each bounding box.
2. **Depth alignment.** The depth frame is requested as `DEPTH_REGISTERED`, so libfreenect re-projects it into the RGB camera's view using the Kinect's factory calibration. Pixel `(u, v)` in the colour image is pixel `(u, v)` in the depth image. On Windows the Kinect SDK did this with `MapColorFrameToDepthFrame`.
3. **3D point.** The median depth around the box centre is back-projected with the pinhole model (`FX, FY, CX, CY` in `config.py`) to a camera-frame point in millimetres.
4. **Camera to robot.** The GUI averages the last 10 points and applies the rigid transform `p_robot = R · p_camera + t` (the extrinsic calibration in `config.py`).
5. **Tool offset.** The inverse kinematics (IK) solves for the end of link 2, not for the gripper. The gripper centre is `TOOL_FORWARD` cm ahead of and `TOOL_DOWN` cm below that point, so the target is shifted back by that vector before the IK runs.
6. **Motion.** The arm first moves `HOVER` cm above the target, waits 3 s, then descends.

### Coordinate frames

| Frame | Units | Axes |
|---|---|---|
| Camera | mm | X right, Y **down**, Z forward (depth) |
| Robot | cm | origin on the arm's vertical axis at shoulder height; x forward, y left, z up (a table below the shoulder has negative z) |

## Hardware

- Kinect for Xbox 360, **model 1414**, with its **own 12 V power adapter** (USB power alone is not enough)
- 3-DOF arm (base rotation, shoulder, elbow) with a gripper on a parallelogram linkage, controlled over a serial port at 19200 baud
- A PC running Ubuntu. Developed on Ubuntu 26.04 with Python 3.12

## Install (Ubuntu)

### 1. System packages

```bash
sudo apt update
sudo apt install -y git cmake build-essential pkg-config \
    libusb-1.0-0-dev freeglut3-dev libxmu-dev libxi-dev \
    python3-dev cython3 python3-numpy \
    libxcb-xinerama0 libxcb-cursor0
```

### 2. Python environment

Use Python 3.11 or 3.12. The newest system Python is often too new for PyTorch wheels.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc
uv venv --python 3.12 --system-site-packages ~/kinect_env
source ~/kinect_env/bin/activate

git clone https://github.com/<your-username>/kinect-yolo-robot-arm.git
cd kinect-yolo-robot-arm
uv pip install -r requirements.txt cython setuptools

# ultralytics installs the full OpenCV, which breaks PyQt5. Keep only the headless build:
uv pip uninstall opencv-python opencv-python-headless
uv pip install opencv-python-headless
```

Plain `pip` works the same way inside the venv.

### 3. Build libfreenect with the Python wrapper

The `freenect` module is not on PyPI. Build it **with the venv activated**, so the wrapper matches the venv's Python:

```bash
cd ~
git clone https://github.com/OpenKinect/libfreenect.git
cd libfreenect && mkdir build && cd build
cmake .. -DBUILD_PYTHON3=ON -DPython3_EXECUTABLE=$(which python) -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
sudo make install
sudo ldconfig
```

Check it:

```bash
python -c "import freenect; print('freenect OK')"
```

If you get `ModuleNotFoundError`, copy the built module into the venv:

```bash
cp ~/libfreenect/build/wrappers/python/python3/freenect.so \
   "$(python -c 'import site; print(site.getsitepackages()[0])')/"
```

### 4. USB permissions

```bash
sudo cp ~/libfreenect/platform/linux/udev/51-kinect.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules && sudo udevadm trigger
sudo usermod -aG video,plugdev,dialout $USER
```

`dialout` gives access to the robot's serial port. **Log out and back in**, plug in the Kinect (power adapter connected), and test:

```bash
lsusb | grep 045e      # expect three devices: 02b0 (motor), 02ad (audio), 02ae (camera)
freenect-glview        # RGB and depth windows
```

### 5. Add your model

Copy your trained weights to the repository root as `my_model.pt`, or set the path:

```bash
export MODEL_PATH=/path/to/weights.pt
```

Model files are ignored by git (see `.gitignore`).

## Run

```bash
source ~/kinect_env/bin/activate
python main.py
```

1. The status line shows "Loading YOLO model..." and then "Kinect running". The live video appears at the bottom right with boxes and X/Y/Z labels.
2. **Latest** updates whenever an object with valid depth is detected.
3. **Compute Average (Last 10)** and **Transform Average** show the averaged camera point and the robot-frame point.
4. Choose the serial port (`/dev/ttyUSB0`, `/dev/ttyACM0`, ...) and press **Connect**. `ls /dev/ttyUSB* /dev/ttyACM*` shows what is present.
5. **Send to Robot Arm** moves the arm above the target, waits 3 s, and descends. The gripper value comes from the text box.

Only one program can use the Kinect at a time. Close `main.py` before running `freenect-glview` or anything in `tools/`.

> **Safety.** The arm moves as soon as you press the button. Keep the workspace clear, keep a hand near the power switch, and test new calibrations with nothing breakable under the gripper.

## Calibrate for your setup

`config.py` contains the original author's calibration. **It will not fit your camera and arm positions.** Do these steps in order.

### 1. Camera intrinsics (recommended)

`FX, FY, CX, CY` in `config.py` are nominal values. Print a checkerboard, set `COLS`, `ROWS` and `SQUARE_MM` at the top of the script, then:

```bash
python tools/calibrate_intrinsics.py
```

Capture 15 to 25 poses, press **Calibrate**, and paste the printed `FX/FY/CX/CY` into `config.py`.

### 2. Camera to robot (`R`, `t`)

Place a marker at 8 to 15 positions spread through the workspace (not all on one line or one plane). For each, write down the Kinect X/Y/Z (the "Average" label) and the marker's position in the **robot frame**, measured with a ruler from the arm's vertical axis at shoulder height. Use the point the **gripper centre** will be sent to, because the tool offset is applied separately. Save them in millimetres:

```csv
cam_x,cam_y,cam_z,rob_x,rob_y,rob_z
-120.4,35.2,812.0,210.0,-35.0,-105.0
...
```

```bash
python tools/calibrate_robot.py pairs.csv
```

The script fits `R` and `t` by least squares (Kabsch/SVD), prints the per-point error, and prints a block to paste into `config.py`. Aim for an RMS error of a few millimetres. If one point has a much larger error than the rest, re-measure it.

### 3. Tool offset

`TOOL_FORWARD` and `TOOL_DOWN` in `config.py` are the distance (cm) from the end of link 2 to the gripper centre. Measure from the pivot that is exactly `L2` from the elbow pivot, along the arm direction and straight down.

### 4. Check the arm separately from the camera

With a ruler, command the arm to a known gripper-centre target and measure where it lands. If that is wrong, the tool offset, `L1`/`L2` or the position of the vertical axis is off. If it is right but the camera-driven target is wrong, the `R`/`t` calibration is the cause.

## Tests

The kinematics, tool offset and calibration fit have hardware-free tests:

```bash
pip install pytest
pytest
```

## Repository layout

```
main.py              entry point (Qt app)
ui_mainwindow.py     GUI: coordinate display, averaging, transform, serial, video
kinect_thread.py     Kinect capture + YOLO + depth lookup (QThread)
robot_arm.py         inverse/forward kinematics, tool offset, serial commands
signals.py           Qt signals between the thread and the GUI
config.py            model path, intrinsics, calibration, arm geometry, tool offset
tools/
  calibrate_intrinsics.py   checkerboard calibration of the Kinect RGB camera
  calibrate_robot.py        fits R and t from point pairs
  depth_probe.py            move the mouse over the video to read depth at a pixel
tests/               pytest tests (no hardware needed)
docs/images/         photos of the arm
```

## Serial protocol

`RobotArm.send_command` writes one ASCII line at 19200 baud:

```
0,0,<theta0>,<theta1>,<theta2>,<gripper>,800,600,
```

Angles are in degrees with one decimal. The fixed fields (`0,0` and `800,600`) are what the original firmware expects. If your controller differs, change `send_command` in `robot_arm.py`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `freenect-glview` says "Number of devices found: 0" | `lsusb` must list `02b0`, `02ad` and `02ae`. If only the motor shows, connect the 12 V adapter and replug the USB. |
| Camera drops out when the depth stream starts (`LIBUSB_ERROR_NO_DEVICE`) | Use a USB 2.0 port or a small powered USB 2.0 hub. On the author's laptop it also needed `usbcore.autosuspend=-1 pcie_aspm=off` added to `GRUB_CMDLINE_LINUX_DEFAULT` in `/etc/default/grub`, then `sudo update-grub` and a reboot. |
| `LIBUSB_ERROR_BUSY` or "Can't open device" | Another process holds the Kinect, often a suspended one (Ctrl+Z only suspends). Run `pkill -f freenect` and `pkill -f main.py`, then replug the USB. |
| `ModuleNotFoundError: freenect` | Build the wrapper with the venv active, or copy `freenect.so` into the venv (install step 3). |
| `Could not load the Qt platform plugin "xcb"` | The full `opencv-python` is installed. Run the uninstall and headless reinstall from install step 2. |
| `Permission denied: /dev/ttyUSB0` | Add yourself to `dialout` and log in again. |
| `Elbow angle ... out of range` / `Target out of reach` | The target is outside the arm's workspace. Move the object closer to the arm. |
| Gripper lands several centimetres away from the target | Check `TOOL_FORWARD`/`TOOL_DOWN`, then recalibrate `R`/`t` (see "Calibrate for your setup"). |

## Known limitations

- The "last 10" average mixes detections of all objects in view. Keep a single target in view while picking.
- The 3 s wait between the hover and descent blocks the GUI, so the video freezes briefly.
- Intrinsics are nominal until you run the intrinsic calibration.
- No collision checking or joint-limit feedback from the arm.

## Background

This project was first built on Windows with the Kinect SDK 1.8 and a C# program that sent frames and coordinates to a Python GUI over ZeroMQ. It was ported to Ubuntu with `libfreenect` and merged into a single Python application, so the Kinect SDK, Visual Studio and ZeroMQ are no longer needed.

## License

MIT. See [LICENSE](LICENSE).

## Acknowledgements

[libfreenect](https://github.com/OpenKinect/libfreenect) (OpenKinect), [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), [PyQt5](https://riverbankcomputing.com/software/pyqt/).
