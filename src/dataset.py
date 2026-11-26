"""Sequence loadinf (KITTI, EuRoC MAV).

    Every loader returns the same dictionary, so the pipeline is unaware of
    dataset is used:

    image_files : list[str]        image paths, in temporal order
    timestamps  : np.ndarray|None  timestamp in nanoseconds (int64), one per frame
    K           : np.ndarray (3,3) intrinsic matrix
    dist_coeffs : np.ndarray       distorsion coefficients (OpenCV format)
    image_size  : (w, h) | None
    T_B_C       : np.ndarray (4,4) | None   camera poses -> body/IMU (EuRoC)
    gt_T_W_C    : np.ndarray (N,4,4) | None ground truth camera -> world, per frame
    imu         : dict | None      IMU samples and noise model (EuRoC, if load_imu: true)
    gt_imu_bias : dict | None      ground-truth IMU biases at the first frame (only for checks)
"""

import glob
from pathlib import Path

import cv2
import numpy as np
import yaml


# --------------------------------------------------------------------------- #
# Dispatcher
# --------------------------------------------------------------------------- #
def load_sequence(cfg: dict) -> dict:
    name = cfg.get("name", "KITTI").lower()
    if name == "kitti":
        return _load_kitti(cfg)
    if name == "euroc":
        return _load_euroc(cfg)
    raise ValueError(f"Unsupported dataset: {cfg.get('name')}")


# --------------------------------------------------------------------------- #
# KITTI (baseline)
# --------------------------------------------------------------------------- #
def _load_kitti(cfg: dict) -> dict:
    image_files = sorted(glob.glob(cfg["images_glob"]))
    max_frames = cfg.get("max_frames")
    if max_frames is not None:
        image_files = image_files[:max_frames]

    if not image_files:
        raise RuntimeError(f"Images not find in : {cfg['images_glob']}")

    intr = cfg["intrinsics"]
    K = _make_K(intr["fx"], intr["fy"], intr["cx"], intr["cy"])
    dist_coeffs = np.array(cfg.get("dist_coeffs", [0, 0, 0, 0, 0]), dtype=np.float64)

    return {
        "image_files": image_files,
        "timestamps": None,
        "K": K,
        "dist_coeffs": dist_coeffs,
        "image_size": None,
        "T_B_C": None,
        "gt_T_W_C": None,
        "imu": None,
        "gt_imu_bias": None,
    }


# --------------------------------------------------------------------------- #
# EuRoC MAV (ASL format)
# --------------------------------------------------------------------------- #
def _load_euroc(cfg: dict) -> dict:
    """Reads an EuRoC sequence in ASL format.

    Expected Structure (cfg["root"] points to directory /mav0):
        mav0/<camera>/data.csv, sensor.yaml, data/*.png
        mav0/state_groundtruth_estimate0/data.csv
    """
    root = Path(cfg["root"])
    cam_dir = root / cfg.get("camera", "cam0")
    if not cam_dir.is_dir():
        raise RuntimeError(f"Camera directory NOT find: {cam_dir}")

    # --- Calibration: readed from sensor.yaml of the dataset ---
    calib = _read_euroc_camera_yaml(cam_dir / "sensor.yaml")

    # --- Frame list: data.csv is the right source (timestamp + file name) ---
    timestamps, image_files = _read_euroc_image_list(cam_dir)

    # --- Ground truth (optional but expected in EuRoC) ---
    gt_T_W_C = None
    gt_path = root / "state_groundtruth_estimate0" / "data.csv"
    if gt_path.is_file():
        gt_t, gt_T_W_B = _read_euroc_groundtruth(gt_path)
        gt_T_W_B_frames, valid = _associate_by_timestamp(
            timestamps, gt_t, gt_T_W_B, max_dt_ns=int(cfg.get("gt_max_dt_ms", 2.5) * 1e6)
        )

        # The Ground Truth start ~1.25 s after the first frame: we discard frames without GT
        # at the star, so each estimated pose has a reference for the evaluation!
        if cfg.get("trim_to_groundtruth", True):
            if not np.any(valid):
                raise RuntimeError("No frame has an associated ground truth sample")
            first, last = np.argmax(valid), len(valid) - np.argmax(valid[::-1]) - 1
            sl = slice(first, last + 1)
            timestamps, image_files = timestamps[sl], image_files[sl]
            gt_T_W_B_frames, valid = gt_T_W_B_frames[sl], valid[sl]

        # GT is the pose of the body (IMU): we trasform it on the camera coordinates system
        # T_W_C = T_W_B * T_B_C
        gt_T_W_C = gt_T_W_B_frames @ calib["T_B_C"]
        gt_T_W_C[~valid] = np.nan
    elif cfg.get("trim_to_groundtruth", True):
        print(f"[EuRoC] Attention: ground truth not find {gt_path}")

    # --- Subset of frames requested (from start to max) ---
    start = int(cfg.get("start_frame", 0))
    max_frames = cfg.get("max_frames")
    end = None if max_frames is None else start + int(max_frames)
    sl = slice(start, end)
    timestamps, image_files = timestamps[sl], image_files[sl]
    if gt_T_W_C is not None:
        gt_T_W_C = gt_T_W_C[sl]

    if len(image_files) == 0:
        raise RuntimeError("No frames selected: control start_frame / max_frames parameters")

    # --- IMU (optional): only the samples in the time span of the selected frames ---
    imu, gt_imu_bias = None, None
    if cfg.get("load_imu", False):
        imu = _read_euroc_imu(root / "imu0", timestamps[0], timestamps[-1])
        if gt_path.is_file():
            gt_imu_bias = _read_euroc_gt_bias(gt_path, timestamps[0])

    print(
        f"[EuRoC] {len(image_files)} frame from {root} "
        f"({(timestamps[-1] - timestamps[0]) * 1e-9:.1f} s), "
        f"GT {'present' if gt_T_W_C is not None else 'absent'}"
    )

    return {
        "image_files": image_files,
        "timestamps": timestamps,
        "K": calib["K"],
        "dist_coeffs": calib["dist_coeffs"],
        "image_size": calib["resolution"],
        "T_B_C": calib["T_B_C"],
        "gt_T_W_C": gt_T_W_C,
        "imu": imu,
        "gt_imu_bias": gt_imu_bias,
    }


def _read_euroc_camera_yaml(path: Path) -> dict:
    with open(path, "r") as f:
        y = yaml.safe_load(f)

    if y.get("camera_model") != "pinhole":
        raise NotImplementedError(f"Camera model not supported: {y.get('camera_model')}")
    if y.get("distortion_model") != "radial-tangential":
        # equidistant (fisheye) would require cv2.fisheye.*
        raise NotImplementedError(f"Distorsion model not supported: {y.get('distortion_model')}")

    fx, fy, cx, cy = y["intrinsics"]
    # radial-tangential of EuRoC = [k1, k2, p1, p2], same order of OpenCV
    dist = np.array(y["distortion_coefficients"], dtype=np.float64)
    T_B_C = np.array(y["T_BS"]["data"], dtype=np.float64).reshape(4, 4)

    return {
        "K": _make_K(fx, fy, cx, cy),
        "dist_coeffs": dist,
        "resolution": tuple(y["resolution"]),
        "T_B_C": T_B_C,
    }


def _read_euroc_image_list(cam_dir: Path):
    rows = np.genfromtxt(cam_dir / "data.csv", delimiter=",", comments="#", dtype=str)
    rows = np.atleast_2d(rows)
    timestamps = rows[:, 0].astype(np.int64)
    image_files = np.array([str(cam_dir / "data" / fn.strip()) for fn in rows[:, 1]])

    order = np.argsort(timestamps)
    timestamps, image_files = timestamps[order], image_files[order]

    missing = [p for p in image_files if not Path(p).is_file()]
    if missing:
        raise RuntimeError(
            f"{len(missing)} Images listed in data.csv don't exist! (es. {missing[0]})"
        )
    return timestamps, list(image_files)


def _read_euroc_imu(imu_dir: Path, t_start: int, t_end: int) -> dict:
    """IMU samples (EuRoC imu0, 200 Hz) with t_start <= t <= t_end [ns].

    data.csv columns: timestamp [ns], angular velocity w_x, w_y, w_z [rad/s],
    linear acceleration (specific force) a_x, a_y, a_z [m/s^2], all in the
    IMU frame. In EuRoC the IMU frame IS the body frame B (T_BS = identity),
    the same frame of T_B_C (camera -> body) and of the ground truth.
    sensor.yaml holds the noise model used later by the IMU factors:
      - *_noise_density: white noise of each measurement;
      - *_random_walk:   how fast the bias drifts over time.
    """
    data = np.loadtxt(imu_dir / "data.csv", delimiter=",", comments="#")
    t = data[:, 0].astype(np.int64)
    keep = (t >= t_start) & (t <= t_end)
    with open(imu_dir / "sensor.yaml", "r") as f:
        y = yaml.safe_load(f)
    T_B_S = np.array(y["T_BS"]["data"], dtype=np.float64).reshape(4, 4)
    if not np.allclose(T_B_S, np.eye(4)):
        raise NotImplementedError("IMU frame different from the body frame is not supported")
    return {
        "t": t[keep],
        "gyro": data[keep, 1:4],
        "acc": data[keep, 4:7],
        "rate_hz": float(y["rate_hz"]),
        "noise": {k: float(y[k]) for k in (
            "gyroscope_noise_density", "gyroscope_random_walk",
            "accelerometer_noise_density", "accelerometer_random_walk")},
    }


def _read_euroc_gt_bias(path: Path, t: int) -> dict:
    """IMU biases estimated in the EuRoC ground truth at the sample closest to
    time t (columns b_w_RS_S and b_a_RS_S). Used only to check our estimates."""
    data = np.loadtxt(path, delimiter=",", comments="#")
    i = int(np.argmin(np.abs(data[:, 0].astype(np.int64) - t)))
    return {"gyro": data[i, 11:14], "acc": data[i, 14:17]}


def _read_euroc_groundtruth(path: Path):
    """Returns timestamp (ns) and poses T_W_B (N,4,4) of the body/IMU."""
    data = np.loadtxt(path, delimiter=",", comments="#")
    t = data[:, 0].astype(np.int64)
    p = data[:, 1:4]
    q_wxyz = data[:, 4:8]

    T = np.tile(np.eye(4), (len(t), 1, 1))
    T[:, :3, :3] = _quat_wxyz_to_rotmat(q_wxyz)
    T[:, :3, 3] = p
    return t, T


def _associate_by_timestamp(query_t, ref_t, ref_values, max_dt_ns):
    """Associate at each query the nearest sample in the time
    GT is at 200 Hz and images at 20 Hz with coerent timestamps
    (gap < 1 µs in V2_01_easy). Out of max_dt_ns the frame is marked as NOT valid
    """
    idx = np.clip(np.searchsorted(ref_t, query_t), 1, len(ref_t) - 1)
    left, right = ref_t[idx - 1], ref_t[idx]
    idx = idx - ((query_t - left) < (right - query_t))
    dt = np.abs(ref_t[idx] - query_t)
    valid = dt <= max_dt_ns
    return ref_values[idx].copy(), valid


def _quat_wxyz_to_rotmat(q: np.ndarray) -> np.ndarray:
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q.T
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - z * w)
    R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w)
    R[:, 2, 1] = 2 * (y * z + x * w)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def _make_K(fx, fy, cx, cy) -> np.ndarray:
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


# --------------------------------------------------------------------------- #
# Reading of images
# --------------------------------------------------------------------------- #
# cv2.undistort recomputes the undistortion maps at every call. The maps only
# depend on (K, dist_coeffs, image size), so we compute them once with
# initUndistortRectifyMap and reuse them with cv2.remap for every frame.
# The output is identical to cv2.undistort (same K as new camera matrix).
_UNDISTORT_MAPS = {}


def _get_undistort_maps(K: np.ndarray, dist_coeffs: np.ndarray, size_wh: tuple):
    key = (K.tobytes(), dist_coeffs.tobytes(), size_wh)
    if key not in _UNDISTORT_MAPS:
        _UNDISTORT_MAPS[key] = cv2.initUndistortRectifyMap(
            K, dist_coeffs, None, K, size_wh, cv2.CV_16SC2
        )
    return _UNDISTORT_MAPS[key]


def undistorted_valid_mask(K: np.ndarray, dist_coeffs: np.ndarray, size_wh: tuple, erode_px: int = 5):
    """Mask (uint8, 255 = valid) of the pixels of the undistorted image that
    come from inside the original image, minus a band of erode_px pixels.
    Keeping the same K, some distortions (e.g. pincushion) leave black areas
    in the undistorted image whose edges would produce false corners; with
    EuRoC's barrel distortion the image is cropped instead and only the
    border band is removed."""
    w, h = size_wh
    ones = np.full((h, w), 255, dtype=np.uint8)
    if np.any(dist_coeffs != 0):
        map1, map2 = _get_undistort_maps(K, dist_coeffs, size_wh)
        ones = cv2.remap(ones, map1, map2, interpolation=cv2.INTER_NEAREST,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if erode_px > 0:
        ones = cv2.erode(ones, np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8),
                         borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return ones


def read_grayscale_undistorted(path: str, K: np.ndarray, dist_coeffs: np.ndarray) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise RuntimeError(f"Impossible to read the image: {path}")
    if np.any(dist_coeffs != 0):
        map1, map2 = _get_undistort_maps(K, dist_coeffs, (img.shape[1], img.shape[0]))
        img = cv2.remap(img, map1, map2, interpolation=cv2.INTER_LINEAR)
    return img
