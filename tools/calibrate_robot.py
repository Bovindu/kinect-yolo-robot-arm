"""
calibrate_robot.py - compute R and t (camera frame -> robot frame) from point pairs.

Input CSV (header required), all in millimetres:
    cam_x,cam_y,cam_z,rob_x,rob_y,rob_z
  cam_*  = Kinect X/Y/Z of the marker (the "Average" value in your GUI)
  rob_*  = where the same marker is in the ROBOT frame (the frame your
           inverse_kinematics uses: origin at the arm base/shoulder, x forward,
           y left, z up), measured with a ruler.

Run:  python tools/calibrate_robot.py pairs.csv
Then paste the printed R and t into config.py.
Use the point that the GRIPPER CENTRE will be sent to (the same point the camera
sees), not the end of link 2: the tool offset is applied separately.
Needs numpy only.  Use 8-15 points spread over the whole workspace,
NOT all on one line or one plane.
"""
import sys
import numpy as np


def fit_rigid(A, B):
    """Least-squares rotation R and translation t so that B ~ R @ A + t (Kabsch/SVD)."""
    ca, cb = A.mean(axis=0), B.mean(axis=0)
    H = (A - ca).T @ (B - cb)
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))          # avoid a mirror solution
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    t = cb - R @ ca
    return R, t, S


def main(path):
    data = np.genfromtxt(path, delimiter=",", names=True)
    A = np.column_stack([data["cam_x"], data["cam_y"], data["cam_z"]]).astype(float)
    B = np.column_stack([data["rob_x"], data["rob_y"], data["rob_z"]]).astype(float)
    n = len(A)
    if n < 4:
        sys.exit("Need at least 4 point pairs (8-15 recommended).")

    R, t, S = fit_rigid(A, B)
    pred = (R @ A.T).T + t
    err = np.linalg.norm(pred - B, axis=1)

    print(f"points: {n}")
    print("per-point error (mm):", np.round(err, 1))
    print(f"RMS error: {np.sqrt((err ** 2).mean()):.1f} mm   max: {err.max():.1f} mm")
    if S[2] < 1e-3 * S[0]:
        print("WARNING: points are nearly flat/collinear - add points at different heights/positions.")
    if np.sqrt((err ** 2).mean()) > 10:
        print("WARNING: RMS > 10 mm. Check for a mistyped point (look at the largest error), "
              "or re-measure.")

    print("\n# ---- paste into config.py ----")
    print("R = np.array([")
    for row in R:
        print("    [" + ", ".join(f"{v:.6f}" for v in row) + "],")
    print("])")
    print("t = np.array([" + ", ".join(f"{v:.6f}" for v in t) + "])")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python tools/calibrate_robot.py pairs.csv")
    main(sys.argv[1])
