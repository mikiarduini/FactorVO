"""IMU utilities (EuRoC ADIS16448, 200 Hz).

What an IMU measures, in its own frame B (body):
  - gyroscope:      angular velocity        w_meas = w_true + b_g + noise   [rad/s]
  - accelerometer:  specific force          a_meas = R_B_W (a_true - g) + b_a + noise   [m/s^2]
    i.e. the acceleration of the body MINUS gravity, expressed in B.
    When the body is static (a_true = 0) the accelerometer reads -R_B_W g:
    a vector of ~9.81 m/s^2 pointing "up" (opposite to gravity).
b_g and b_a are the sensor biases: slowly varying offsets that must be
estimated, otherwise integrating the measurements drifts very quickly.

This module estimates, from the initial static phase of the sequence:
  - the gyroscope bias b_g (static => w_true = 0 => mean(w_meas) = b_g);
  - the gravity direction in B (static => mean(a_meas) = -R_B_W g), which
    gives the roll and pitch of the body w.r.t. the horizontal plane.
The accelerometer bias cannot be separated from gravity in a static phase
(both are constant vectors); only its component along gravity shows up as
a difference between |mean(a_meas)| and 9.81 m/s^2.
"""

import numpy as np

GRAVITY = 9.81  # [m/s^2]


def detect_static_phase(imu: dict, window_s: float = 0.5, max_acc_std: float = 0.35) -> float:
    """Length [s] of the static phase at the beginning of the sequence.

    The IMU stream is cut into windows of window_s seconds. A window is
    "static" if the standard deviation of |a_meas| is below max_acc_std:
    when the drone moves, the specific force changes and its norm varies;
    when it is on the ground (motors on) only vibrations remain (~0.2 m/s^2
    on EuRoC V2_01). The static phase ends at the first non-static window.
    No ground truth is used: only the IMU itself.
    """
    t = (imu["t"] - imu["t"][0]) * 1e-9
    acc_norm = np.linalg.norm(imu["acc"], axis=1)
    end = 0.0
    while True:
        in_win = (t >= end) & (t < end + window_s)
        if in_win.sum() < 10 or acc_norm[in_win].std() > max_acc_std:
            return end
        end += window_s


def estimate_static_imu_state(imu: dict, static_s: float) -> dict:
    """Gyroscope bias and gravity direction from the static phase [0, static_s]."""
    t = (imu["t"] - imu["t"][0]) * 1e-9
    m = t < static_s
    if m.sum() < 50:
        raise RuntimeError(f"Static phase too short for IMU initialization ({static_s:.2f} s)")

    gyro_bias = imu["gyro"][m].mean(axis=0)      # static: true angular velocity = 0
    acc_mean = imu["acc"][m].mean(axis=0)        # static: = -R_B_W g (+ b_a)
    g_body_up = acc_mean / np.linalg.norm(acc_mean)  # unit vector "up" expressed in B

    # Tilt of the body w.r.t. the horizontal plane: angle between the body
    # axes and the "up" direction. For EuRoC the IMU x axis points roughly up
    # when the drone sits on the ground (the sensor is mounted rotated).
    return {
        "static_s": float(static_s),
        "n_samples": int(m.sum()),
        "gyro_bias": gyro_bias,
        "acc_mean": acc_mean,
        "gravity_norm": float(np.linalg.norm(acc_mean)),
        "up_in_body": g_body_up,
        "gyro_noise_std": imu["gyro"][m].std(axis=0),
        "acc_noise_std": imu["acc"][m].std(axis=0),
    }


def report_imu_initialization(state: dict, imu: dict, gt_bias: dict = None):
    """Print the static-phase estimates (and the ground-truth biases, if any)."""
    np.set_printoptions(precision=4, suppress=True)
    print(f"[IMU] {len(imu['t'])} samples at {imu['rate_hz']:.0f} Hz; "
          f"static phase detected: first {state['static_s']:.1f} s ({state['n_samples']} samples)")
    print(f"[IMU] gyroscope bias estimate   b_g = {state['gyro_bias']} rad/s")
    if gt_bias is not None:
        print(f"[IMU] gyroscope bias (GT)       b_g = {gt_bias['gyro']} rad/s")
    print(f"[IMU] |mean accelerometer| = {state['gravity_norm']:.3f} m/s^2 (gravity {GRAVITY}); "
          f"'up' direction in the IMU frame = {state['up_in_body']}")
    if gt_bias is not None:
        print(f"[IMU] accelerometer bias (GT)   b_a = {gt_bias['acc']} m/s^2")
    print(f"[IMU] noise in the static phase (std): gyro {state['gyro_noise_std']} rad/s, "
          f"acc {state['acc_noise_std']} m/s^2 "
          f"(datasheet white noise at 200 Hz: gyro {imu['noise']['gyroscope_noise_density'] * np.sqrt(imu['rate_hz']):.4f}, "
          f"acc {imu['noise']['accelerometer_noise_density'] * np.sqrt(imu['rate_hz']):.4f})")


# --------------------------------------------------------------------------- #
# IMU preintegration between two time instants
# --------------------------------------------------------------------------- #
def preintegrate(imu: dict, t_start: int, t_end: int, gyro_bias: np.ndarray,
                 acc_bias: np.ndarray = None, params=None):
    """Preintegrate the IMU samples between t_start and t_end [ns] (GTSAM).

    The ~10-100 IMU samples between two keyframes are summarized in a single
    "package" (Forster et al., "On-Manifold Preintegration", RSS 2015):
        dR_ij : rotation of the body from i to j
        dv_ij : velocity change, expressed in the body frame at i, WITHOUT gravity
        dp_ij : position change, expressed in the body frame at i, WITHOUT gravity
    They depend only on the IMU measurements (and on the biases), not on the
    unknown position / velocity / orientation at i: this is what makes them
    usable both in the linear initialization and as factors in the BA.
    Each sample is integrated over the interval up to the next sample (the
    first and last intervals are clipped to [t_start, t_end]).
    """
    import gtsam

    if params is None:
        params = gtsam.PreintegrationParams.MakeSharedU(GRAVITY)
        params.setAccelerometerCovariance(np.eye(3) * 1e-3)
        params.setGyroscopeCovariance(np.eye(3) * 1e-4)
        params.setIntegrationCovariance(np.eye(3) * 1e-8)
    if acc_bias is None:
        acc_bias = np.zeros(3)
    bias = gtsam.imuBias.ConstantBias(acc_bias, gyro_bias)
    pim = gtsam.PreintegratedImuMeasurements(params, bias)
    integrate_samples(pim, imu, t_start, t_end)
    return pim


def integrate_samples(pim, imu: dict, t_start: int, t_end: int):
    """Feed the IMU samples between t_start and t_end [ns] to a GTSAM
    preintegration object (PreintegratedImuMeasurements or the "Combined"
    version used by the bundle adjustment). Each sample is held constant until
    the next one; the first and last intervals are clipped to [t_start, t_end],
    so consecutive intervals do not overlap and no sample is lost."""
    t = imu["t"]
    i0 = max(int(np.searchsorted(t, t_start, side="right")) - 1, 0)   # sample active at t_start
    i1 = int(np.searchsorted(t, t_end, side="left"))                  # first sample at/after t_end
    for i in range(i0, i1):
        a = max(t[i], t_start)
        b = min(t[i + 1] if i + 1 < len(t) else t_end, t_end)
        dt = (b - a) * 1e-9
        if dt > 0:
            pim.integrateMeasurement(imu["acc"][i], imu["gyro"][i], dt)
    return pim


# --------------------------------------------------------------------------- #
# Visual-inertial initialization: scale, velocities (and gravity check)
# --------------------------------------------------------------------------- #
def visual_inertial_alignment(keyframes: list, timestamps: np.ndarray, poses: list,
                              T_B_C: np.ndarray, imu: dict, imu_state: dict,
                              t_from: int, t_to: int):
    """Linear estimate of the metric scale s and of the keyframe velocities.

    Inputs:
      poses      : (R_C_W, t_C_W) from the visual pipeline (arbitrary scale,
                   world frame Wv = first camera)
      T_B_C      : camera -> body (IMU) extrinsics (metric, from sensor.yaml)
      imu_state  : static-phase estimates (gyro bias, "up" direction in B)
      [t_from, t_to] : time window [ns] of the keyframes used

    Body (IMU) position of keyframe k in Wv, in meters:
        p_k = s * c_k + R_WC_k * t_CB
    c_k is the visual camera center (scaled by s); t_CB is the metric offset
    between camera and IMU. For two consecutive keyframes i, j (dt apart):
        p_j = p_i + v_i dt + 1/2 g dt^2 + R_WB_i dp_ij     (position)
        v_j = v_i + g dt + R_WB_i dv_ij                    (velocity)
    The rotations R come from vision (accurate), dp/dv from the IMU
    preintegration, g from the static phase. The unknowns (s and every v_k)
    appear LINEARLY: one least-squares problem A x = b gives all of them.

    As a check the same system is also solved with g as an unknown (3 more
    columns): if the data are consistent, the estimated |g| is ~9.81 m/s^2
    and the scale is close to the one obtained with g fixed.
    """
    R_BC, t_BC = T_B_C[:3, :3], T_B_C[:3, 3]
    R_CB, t_CB = R_BC.T, -R_BC.T @ t_BC                 # T_C_B = (T_B_C)^-1

    kfs = [k for k in keyframes if t_from <= timestamps[k] <= t_to]
    if len(kfs) < 4:
        raise RuntimeError("Too few keyframes in the visual-inertial initialization window")

    R_WC = [poses[k][0].T for k in kfs]                             # camera -> world (rotation)
    c = [(-poses[k][0].T @ poses[k][1]).ravel() for k in kfs]       # camera centers (visual units)
    R_WB = [R @ R_CB for R in R_WC]                                 # body -> world (rotation)

    # Gravity in Wv: during the static phase the camera is at frame 0, whose
    # pose is the identity, so R_WB(0) = R_CB. The accelerometer reads "up".
    g_W = -GRAVITY * (R_CB @ imu_state["up_in_body"])

    n = len(kfs)
    pims = [preintegrate(imu, timestamps[kfs[m]], timestamps[kfs[m + 1]], imu_state["gyro_bias"])
            for m in range(n - 1)]

    def build(g_unknown: bool):
        n_x = 1 + 3 * n + (3 if g_unknown else 0)    # [s, v_0 .. v_n-1, (g)]
        A = np.zeros((6 * (n - 1), n_x))
        b = np.zeros(6 * (n - 1))
        for m, pim in enumerate(pims):
            dt = pim.deltaTij()
            dp, dv = np.asarray(pim.deltaPij()), np.asarray(pim.deltaVij())
            r = 6 * m
            vi, vj = 1 + 3 * m, 1 + 3 * (m + 1)
            lever = R_WC[m + 1] @ t_CB - R_WC[m] @ t_CB        # metric camera-IMU offset change
            # position: s (c_j - c_i) - v_i dt [- 1/2 dt^2 g] = R_WB_i dp + lever-term [+ 1/2 g dt^2]
            A[r:r + 3, 0] = c[m + 1] - c[m]
            A[r:r + 3, vi:vi + 3] = -np.eye(3) * dt
            b[r:r + 3] = R_WB[m] @ dp - lever
            # velocity: v_j - v_i [- g dt] = R_WB_i dv [+ g dt]
            A[r + 3:r + 6, vj:vj + 3] = np.eye(3)
            A[r + 3:r + 6, vi:vi + 3] = -np.eye(3)
            b[r + 3:r + 6] = R_WB[m] @ dv
            if g_unknown:
                A[r:r + 3, -3:] = -0.5 * dt ** 2 * np.eye(3)
                A[r + 3:r + 6, -3:] = -dt * np.eye(3)
            else:
                b[r:r + 3] += 0.5 * dt ** 2 * g_W
                b[r + 3:r + 6] += dt * g_W
        return A, b

    A, b = build(g_unknown=False)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    residual = A @ x - b
    A2, b2 = build(g_unknown=True)
    x2, *_ = np.linalg.lstsq(A2, b2, rcond=None)

    return {
        "keyframes": kfs,
        "scale": float(x[0]),
        "velocities": x[1:].reshape(n, 3),
        "g_W": g_W,
        "residual_rms": float(np.sqrt(np.mean(residual ** 2))),
        "scale_free_g": float(x2[0]),
        "g_free": x2[-3:],
        "window_s": (timestamps[kfs[-1]] - timestamps[kfs[0]]) * 1e-9,
    }


def gravity_alignment_rotation(g_W: np.ndarray) -> np.ndarray:
    """Rotation R_G_W that maps the gravity direction of the visual world Wv
    onto -z of a new "gravity-aligned" world G (z pointing up). The rotation
    about the vertical (yaw) is not observable and is left at its minimum."""
    a = -g_W / np.linalg.norm(g_W)            # "up" in Wv
    z = np.array([0.0, 0.0, 1.0])
    v = np.cross(a, z)
    s, cth = np.linalg.norm(v), float(a @ z)
    if s < 1e-12:
        return np.eye(3) if cth > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - cth) / s ** 2)     # Rodrigues formula


def report_vi_alignment(res: dict, poses: list, timestamps: np.ndarray, gt_T_W_C=None):
    """Print the visual-inertial initialization. If the ground truth is
    available, the scale is compared with the Sim(3) alignment of the visual
    camera centers to the ground truth over the same frames (check only)."""
    np.set_printoptions(precision=3, suppress=True)
    g_free = res["g_free"]
    angle = np.degrees(np.arccos(np.clip(g_free @ res["g_W"] / (np.linalg.norm(g_free) * GRAVITY), -1, 1)))
    print(f"[VI-init] {len(res['keyframes'])} keyframes over {res['window_s']:.1f} s; "
          f"metric scale s = {res['scale']:.4f} (1 visual unit = {res['scale']:.3f} m), "
          f"residual RMS {res['residual_rms']:.3f}")
    print(f"[VI-init] check with gravity as unknown: |g| = {np.linalg.norm(g_free):.2f} m/s^2, "
          f"{angle:.1f} deg from the static-phase gravity, scale {res['scale_free_g']:.4f}")
    speeds = np.linalg.norm(res["velocities"], axis=1)
    print(f"[VI-init] keyframe speeds: median {np.median(speeds):.2f} m/s, max {speeds.max():.2f} m/s")
    if gt_T_W_C is not None:
        from src.metrics import umeyama_sim3
        frames = [k for k in range(len(timestamps)) if timestamps[k] <= timestamps[res["keyframes"][-1]]]
        c = np.array([(-poses[k][0].T @ poses[k][1]).ravel() for k in frames])
        s_gt, _, _ = umeyama_sim3(c, gt_T_W_C[frames, :3, 3])
        print(f"[VI-init] scale from the ground truth (Sim(3), same frames): {s_gt:.4f} -> "
              f"error of the IMU scale {100 * (res['scale'] / s_gt - 1):+.1f}%")

