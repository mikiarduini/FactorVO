"""Visual-inertial bundle adjustment (keyframes only) with GTSAM.

Same visual part as backend_gtsam.FactorGraphOptimizer (projection factors of
the keyframes, Cauchy loss), plus the IMU:

Variables, for every keyframe k:
    X(k) : Pose3    pose of the BODY (= IMU) in the world, T_G_B
    V(k) : Vector3  velocity of the body in the world [m/s]
    B(k) : imuBias  accelerometer and gyroscope biases
  and for every map point:  p(id) : Point3 [m]

World frame G: gravity-aligned (z up) and metric. It is obtained from the
visual world Wv (first camera, arbitrary scale) with the visual-inertial
initialization: scale s and rotation R_G_Wv that maps gravity onto -z.
The yaw (rotation about the vertical) stays arbitrary: it is not observable.

Factors:
  - projection factors: as before, but the pose variable is the BODY pose and
    the camera is obtained with body_P_sensor = T_B_C (camera -> body), so
    camera and IMU are rigidly linked;
  - CombinedImuFactor between consecutive keyframes i, j: the IMU
    preintegration between t_i and t_j constrains the relative rotation,
    velocity and position (in meters) of the two keyframes, and lets the
    biases change slowly (random walk) from B(i) to B(j);
  - priors on the first keyframe: pose (fixes the 4 unobservable degrees of
    freedom: position and yaw), velocity (the drone starts static) and biases
    (gyroscope bias from the static phase, accelerometer bias ~0).
The metric scale is no longer a free direction of the problem: it is fixed by
the accelerometer through the IMU factors.

Two ways to solve it (imu.ba_mode in the config):
  - optimize():             one batch Levenberg-Marquardt on all keyframes, with
                            initial values from the visual trajectory;
  - optimize_incremental(): keyframe by keyframe with iSAM2, initial values
                            predicted by the IMU (default: robust to the scale
                            and rotation drift of the visual trajectory).
"""

import time

import gtsam
import numpy as np
from gtsam.symbol_shorthand import B, V, X

from src.backend_gtsam import FactorGraphOptimizer
from src.imu import GRAVITY, gravity_alignment_rotation, integrate_samples


def to_metric_gravity_world(initial_poses: list, points_3d: np.ndarray, scale: float, g_Wv: np.ndarray):
    """Express the visual reconstruction in the metric, gravity-aligned world G.

    A point (or camera center) x in Wv becomes  x_G = R_G_Wv (s * x).
    A camera rotation R_C_Wv becomes             R_C_G = R_C_Wv R_G_Wv^T.
    Returns poses as (R_C_G, t_C_G), like the OpenCV poses of the geometry.
    """
    R_GW = gravity_alignment_rotation(g_Wv)
    poses_G = []
    for R_CW, t_CW in initial_poses:
        c_W = -R_CW.T @ t_CW.ravel()                 # camera center in Wv
        c_G = R_GW @ (scale * c_W)
        R_CG = R_CW @ R_GW.T
        poses_G.append((R_CG, (-R_CG @ c_G).reshape(3, 1)))
    points_G = (scale * points_3d) @ R_GW.T
    return poses_G, points_G, R_GW


class VisualInertialOptimizer:

    def __init__(self, backend_cfg: dict, imu_cfg: dict):
        self.cfg = backend_cfg
        self.imu_cfg = imu_cfg

    # ------------------------------------------------------------------ #
    def _preintegration_params(self, noise: dict):
        """Noise model of the IMU for GTSAM (continuous-time values).

        The datasheet values (sensor.yaml) describe the sensor in the lab.
        On the flying drone the motors make the measurements much noisier
        (5-13x measured in the static phase), so the WHITE NOISE is multiplied
        by noise_inflation: with the datasheet values the BA would trust each
        IMU measurement far too much.
        The bias RANDOM WALK (how fast the biases may change) is a property of
        the sensor, not of the vibrations: inflating it lets the optimizer use
        the biases to "explain" any mismatch between camera and IMU (e.g. a
        wrong scale) instead of correcting the trajectory. It is kept close to
        the datasheet (bias_rw_inflation, default 1).
        """
        k_w = self.imu_cfg.get("noise_inflation", 10.0)
        k_b = self.imu_cfg.get("bias_rw_inflation", 1.0)
        p = gtsam.PreintegrationCombinedParams.MakeSharedU(GRAVITY)     # gravity along -z of G
        p.setGyroscopeCovariance(np.eye(3) * (k_w * noise["gyroscope_noise_density"]) ** 2)
        p.setAccelerometerCovariance(np.eye(3) * (k_w * noise["accelerometer_noise_density"]) ** 2)
        p.setBiasOmegaCovariance(np.eye(3) * (k_b * noise["gyroscope_random_walk"]) ** 2)
        p.setBiasAccCovariance(np.eye(3) * (k_b * noise["accelerometer_random_walk"]) ** 2)
        p.setIntegrationCovariance(np.eye(3) * 1e-8)    # numerical integration error (small)
        return p

    # ------------------------------------------------------------------ #
    def optimize(self, tracks_per_frame: list, poses_G: list, points_G: np.ndarray,
                 points_3d_ids: np.ndarray, K: np.ndarray, keyframes: list,
                 timestamps: np.ndarray, T_B_C: np.ndarray, imu: dict, gyro_bias: np.ndarray):
        keyframes = sorted(keyframes)
        graph = gtsam.NonlinearFactorGraph()
        values = gtsam.Values()
        cal = gtsam.Cal3_S2(K[0, 0], K[1, 1], 0.0, K[0, 2], K[1, 2])
        body_P_cam = gtsam.Pose3(T_B_C)                      # camera -> body
        cam_P_body = body_P_cam.inverse()

        robust_noise = gtsam.noiseModel.Robust(
            gtsam.noiseModel.mEstimator.Cauchy(self.cfg["cauchy_k"]),
            gtsam.noiseModel.Isotropic.Sigma(2, self.cfg["pixel_sigma"]),
        )

        # --- Initial values of the keyframe states -------------------------
        # Body pose: T_G_B = T_G_C * T_C_B  (camera pose from the geometry)
        T_G_B = {}
        for k in keyframes:
            R, t = poses_G[k]
            T_G_C = gtsam.Pose3(gtsam.Rot3(R), t.ravel()).inverse()
            T_G_B[k] = T_G_C.compose(cam_P_body)
        # Velocity: finite differences of the body positions of the neighbouring
        # keyframes (central where possible). Only an initial guess: the IMU
        # factors then make the velocities consistent with the accelerometer.
        pos = np.array([T_G_B[k].translation() for k in keyframes])
        tsec = np.array([timestamps[k] * 1e-9 for k in keyframes])
        vel = np.gradient(pos, tsec, axis=0)
        init_bias = gtsam.imuBias.ConstantBias(np.zeros(3), gyro_bias)
        for m, k in enumerate(keyframes):
            values.insert(X(k), T_G_B[k])
            values.insert(V(k), vel[m])
            values.insert(B(k), init_bias)

        # --- Priors on the first keyframe ---------------------------------
        k0 = keyframes[0]
        graph.add(gtsam.PriorFactorPose3(X(k0), T_G_B[k0], gtsam.noiseModel.Isotropic.Sigma(6, 1e-4)))
        graph.add(gtsam.PriorFactorVector(V(k0), np.zeros(3),
                                          gtsam.noiseModel.Isotropic.Sigma(3, 0.01)))   # static start
        graph.add(gtsam.PriorFactorConstantBias(B(k0), init_bias, gtsam.noiseModel.Diagonal.Sigmas(
            np.array([self.imu_cfg.get("prior_acc_bias_sigma", 0.2)] * 3 +
                     [self.imu_cfg.get("prior_gyro_bias_sigma", 0.01)] * 3))))

        # --- IMU factors between consecutive keyframes --------------------
        params = self._preintegration_params(imu["noise"])
        for ki, kj in zip(keyframes[:-1], keyframes[1:]):
            pim = gtsam.PreintegratedCombinedMeasurements(params, init_bias)
            integrate_samples(pim, imu, timestamps[ki], timestamps[kj])
            graph.add(gtsam.CombinedImuFactor(X(ki), V(ki), X(kj), V(kj), B(ki), B(kj), pim))

        # --- Projection factors (keyframes only), as in the visual BA ------
        point_index = {int(pid): i for i, pid in enumerate(points_3d_ids)}
        observations = {}
        for k in keyframes:
            for pid, uv in tracks_per_frame[k].items():
                if pid in point_index:
                    observations.setdefault(pid, []).append((k, uv))
        points_ids, n_proj = [], 0
        for pid, obs in observations.items():
            if len(obs) < self.cfg["min_track_length"]:
                continue
            sym = gtsam.symbol("p", pid)
            values.insert(sym, points_G[point_index[pid]])
            points_ids.append(sym)
            for k, (u, v) in obs:
                # the pose variable is the body: the factor applies T_B_C internally
                graph.add(gtsam.GenericProjectionFactorCal3_S2(
                    gtsam.Point2(u, v), robust_noise, X(k), sym, cal, body_P_cam))
                n_proj += 1

        print(f"[VI-BA] {len(keyframes)} keyframes (pose + velocity + bias), {len(points_ids)} points, "
              f"{n_proj} projection factors, {len(keyframes) - 1} IMU factors")

        lm_params = gtsam.LevenbergMarquardtParams()
        lm_params.setVerbosity("TERMINATION")
        lm_params.setMaxIterations(self.cfg["max_iterations"])
        t0 = time.time()
        optimizer = gtsam.LevenbergMarquardtOptimizer(graph, values, lm_params)
        result = optimizer.optimize()
        print(f"[VI-BA] Levenberg-Marquardt: {optimizer.iterations()} iterations, {time.time() - t0:.1f} s, "
              f"error {graph.error(values):.0f} -> {graph.error(result):.0f}")

        b_last = result.atConstantBias(B(keyframes[-1]))
        np.set_printoptions(precision=4, suppress=True)
        print(f"[VI-BA] estimated biases at the last keyframe: gyro {b_last.gyroscope()} rad/s, "
              f"acc {b_last.accelerometer()} m/s^2")

        # --- Camera poses of the keyframes, in the same form as the visual BA,
        #     then the non-keyframes with the same PnP recovery ---------------
        cam_values, cam_init = gtsam.Values(), gtsam.Values()
        for k in keyframes:
            cam_values.insert(gtsam.symbol("c", k), result.atPose3(X(k)).compose(body_P_cam))
            cam_init.insert(gtsam.symbol("c", k), values.atPose3(X(k)).compose(body_P_cam))
        for sym in points_ids:
            cam_values.insert(sym, result.atPoint3(sym))
            cam_init.insert(sym, values.atPoint3(sym))
        visual = FactorGraphOptimizer(self.cfg)
        all_init, all_result, camera_ids = visual._recover_non_keyframes(
            tracks_per_frame, poses_G, keyframes, cam_init, cam_values, points_ids, K)
        return all_init, all_result, camera_ids, points_ids

    # ------------------------------------------------------------------ #
    # Incremental visual-inertial BA (iSAM2)
    # ------------------------------------------------------------------ #
    def optimize_incremental(self, tracks_per_frame: list, poses_G: list, points_G: np.ndarray,
                             points_3d_ids: np.ndarray, K: np.ndarray, keyframes: list,
                             timestamps: np.ndarray, T_B_C: np.ndarray, imu: dict,
                             gyro_bias: np.ndarray, t_init_end: int):
        """Build and optimize the visual-inertial graph keyframe by keyframe.

        Why: the visual trajectory drifts not only in SCALE but also in
        ROTATION (tens of degrees in the second half of V2_01). Any initial
        guess built from the whole visual trajectory is therefore far from the
        solution, and a batch BA (a local method) stops in a wrong minimum.

        How (standard visual-inertial odometry scheme):
          1. the first keyframes (initialization window, where the scale and
             gravity of the VI initialization are reliable) are optimized in
             batch with Levenberg-Marquardt, as in optimize();
          2. every following keyframe is added ONE AT A TIME:
             - its pose and velocity are PREDICTED with the IMU from the
               optimized state of the previous keyframe (<= 0.5 s apart: with
               the estimated biases the prediction is accurate). The visual
               trajectory is no longer used, only the 2D tracks;
             - IMU factor to the previous keyframe; projection factors for the
               points already in the map;
             - a new point enters the map when it has min_track_length keyframe
               observations: it is triangulated from the CURRENT metric poses
               (first and last observation), checked (in front of the cameras,
               small reprojection error, enough parallax), then added with all
               its observations;
             - iSAM2 updates the solution incrementally (it re-solves only the
               part of the problem affected by the new factors);
          3. optionally, a final batch Levenberg-Marquardt on the whole graph.
        """
        import cv2

        keyframes = sorted(keyframes)
        cal = gtsam.Cal3_S2(K[0, 0], K[1, 1], 0.0, K[0, 2], K[1, 2])
        body_P_cam = gtsam.Pose3(T_B_C)
        robust_noise = gtsam.noiseModel.Robust(
            gtsam.noiseModel.mEstimator.Cauchy(self.cfg["cauchy_k"]),
            gtsam.noiseModel.Isotropic.Sigma(2, self.cfg["pixel_sigma"]),
        )
        params = self._preintegration_params(imu["noise"])
        min_len = self.cfg["min_track_length"]
        max_reproj = self.imu_cfg.get("triangulation_max_reproj_px", 3.0)
        min_angle = np.radians(self.imu_cfg.get("triangulation_min_angle_deg", 1.0))

        first = [k for k in keyframes if timestamps[k] <= t_init_end]
        rest = [k for k in keyframes if timestamps[k] > t_init_end]
        first_set = set(first)

        # ---------------- 1. batch on the initialization window ----------------
        # Same graph as optimize(), restricted to the first keyframes: the
        # projection factors only use points with >= min_len observations there.
        graph, values = gtsam.NonlinearFactorGraph(), gtsam.Values()
        cam_P_body = body_P_cam.inverse()
        T_G_B = {}
        for k in first:
            R, t = poses_G[k]
            T_G_B[k] = gtsam.Pose3(gtsam.Rot3(R), t.ravel()).inverse().compose(cam_P_body)
        pos = np.array([T_G_B[k].translation() for k in first])
        vel = np.gradient(pos, np.array([timestamps[k] * 1e-9 for k in first]), axis=0)
        bias0 = gtsam.imuBias.ConstantBias(np.zeros(3), gyro_bias)
        for m, k in enumerate(first):
            values.insert(X(k), T_G_B[k])
            values.insert(V(k), vel[m])
            values.insert(B(k), bias0)
        k0 = first[0]
        graph.add(gtsam.PriorFactorPose3(X(k0), T_G_B[k0], gtsam.noiseModel.Isotropic.Sigma(6, 1e-4)))
        graph.add(gtsam.PriorFactorVector(V(k0), np.zeros(3), gtsam.noiseModel.Isotropic.Sigma(3, 0.01)))
        graph.add(gtsam.PriorFactorConstantBias(B(k0), bias0, gtsam.noiseModel.Diagonal.Sigmas(
            np.array([self.imu_cfg.get("prior_acc_bias_sigma", 0.2)] * 3 +
                     [self.imu_cfg.get("prior_gyro_bias_sigma", 0.01)] * 3))))
        for ki, kj in zip(first[:-1], first[1:]):
            pim = gtsam.PreintegratedCombinedMeasurements(params, bias0)
            integrate_samples(pim, imu, timestamps[ki], timestamps[kj])
            graph.add(gtsam.CombinedImuFactor(X(ki), V(ki), X(kj), V(kj), B(ki), B(kj), pim))

        point_index = {int(pid): i for i, pid in enumerate(points_3d_ids)}
        pending = {}                     # point id -> [(keyframe, (u, v)), ...] not yet in the graph
        for k in first:
            for pid, uv in tracks_per_frame[k].items():
                pending.setdefault(pid, []).append((k, uv))
        # Very weak prior on every point (sigma point_prior_sigma_m, a few meters):
        # it does not change the solution, but keeps the linear system determined
        # for points whose depth is poorly constrained (iSAM2, unlike LM, has no
        # damping and stops on an indeterminate system).
        point_prior = gtsam.noiseModel.Isotropic.Sigma(3, self.imu_cfg.get("point_prior_sigma_m", 5.0))

        def has_parallax(obs, Xw, pose_of):
            """Angle between the viewing rays of the first and last observation."""
            ca = np.asarray(pose_of(obs[0][0]).compose(body_P_cam).translation())
            cb = np.asarray(pose_of(obs[-1][0]).compose(body_P_cam).translation())
            ra, rb = Xw - ca, Xw - cb
            cosang = ra @ rb / (np.linalg.norm(ra) * np.linalg.norm(rb) + 1e-12)
            return np.arccos(np.clip(cosang, -1, 1)) >= min_angle

        in_map = set()
        for pid, obs in list(pending.items()):
            if len(obs) >= min_len and pid in point_index:
                Xw = points_G[point_index[pid]]
                if not has_parallax(obs, Xw, lambda k: T_G_B[k]):
                    continue        # e.g. seen only while the drone is static: stays pending
                sym = gtsam.symbol("p", pid)
                values.insert(sym, Xw)
                graph.add(gtsam.PriorFactorPoint3(sym, Xw, point_prior))
                for k, (u, v) in obs:
                    graph.add(gtsam.GenericProjectionFactorCal3_S2(
                        gtsam.Point2(u, v), robust_noise, X(k), sym, cal, body_P_cam))
                in_map.add(pid)
                del pending[pid]

        lm_params = gtsam.LevenbergMarquardtParams()
        lm_params.setMaxIterations(self.cfg["max_iterations"])
        t0 = time.time()
        init_result = gtsam.LevenbergMarquardtOptimizer(graph, values, lm_params).optimize()
        print(f"[VI-BA] initialization window: {len(first)} keyframes, {len(in_map)} points, "
              f"batch LM {time.time() - t0:.1f} s")

        # ---------------- 2. incremental part (iSAM2) ----------------
        isam_params = gtsam.ISAM2Params()
        isam_params.setRelinearizeThreshold(0.1)
        isam = gtsam.ISAM2(isam_params)
        isam.update(graph, init_result)
        initial_guess = gtsam.Values(init_result)        # initial values of the points (map of the "initial" output)

        def camera_matrix(T_G_Bk):
            """3x4 projection matrix P = K [R_C_G | t_C_G] of a keyframe."""
            T_C_G = T_G_Bk.compose(body_P_cam).inverse().matrix()
            return K @ T_C_G[:3, :]

        def camera_center(T_G_Bk):
            return np.asarray(T_G_Bk.compose(body_P_cam).translation())

        def try_triangulate(obs, poses_now):
            """DLT from the first and last observation, then checks on every one."""
            (ka, uva), (kb, uvb) = obs[0], obs[-1]
            Pa, Pb = camera_matrix(poses_now[ka]), camera_matrix(poses_now[kb])
            Xh = cv2.triangulatePoints(Pa, Pb, np.array(uva, float).reshape(2, 1),
                                       np.array(uvb, float).reshape(2, 1)).ravel()
            if abs(Xh[3]) < 1e-12:
                return None
            Xw = Xh[:3] / Xh[3]
            ra, rb = Xw - camera_center(poses_now[ka]), Xw - camera_center(poses_now[kb])
            cosang = ra @ rb / (np.linalg.norm(ra) * np.linalg.norm(rb) + 1e-12)
            if np.arccos(np.clip(cosang, -1, 1)) < min_angle:
                return None                            # too little parallax: unreliable depth
            for k, uv in obs:
                p = camera_matrix(poses_now[k]) @ np.append(Xw, 1.0)
                if p[2] <= 0 or np.linalg.norm(p[:2] / p[2] - np.asarray(uv)) > max_reproj:
                    return None                        # behind a camera or inconsistent
            return Xw

        def keyframe_state(k):
            """Current estimate (pose, velocity, bias) of keyframe k from iSAM2.
            Recent GTSAM versions can extract single variables (cheap); older
            ones (e.g. 4.2) lack calculateEstimateConstantBias, so the whole
            estimate is computed and the three variables are read from it."""
            try:
                return (isam.calculateEstimatePose3(X(k)), isam.calculateEstimateVector(V(k)),
                        isam.calculateEstimateConstantBias(B(k)))
            except AttributeError:
                est = isam.calculateEstimate()
                return est.atPose3(X(k)), est.atVector(V(k)), est.atConstantBias(B(k))

        est0 = isam.calculateEstimate()
        poses_now = {k: est0.atPose3(X(k)) for k in first}
        prev = first[-1]
        state = keyframe_state(prev)          # (pose, velocity, bias) of the previous keyframe
        t0 = time.time()
        for k in rest:
            new_f, new_v = gtsam.NonlinearFactorGraph(), gtsam.Values()
            bias_prev = state[2]
            state_prev = gtsam.NavState(state[0], state[1])
            pim = gtsam.PreintegratedCombinedMeasurements(params, bias_prev)
            integrate_samples(pim, imu, timestamps[prev], timestamps[k])
            pred = pim.predict(state_prev, bias_prev)            # IMU prediction of the new state
            new_v.insert(X(k), pred.pose())
            new_v.insert(V(k), pred.velocity())
            new_v.insert(B(k), bias_prev)
            new_f.add(gtsam.CombinedImuFactor(X(prev), V(prev), X(k), V(k), B(prev), B(k), pim))
            poses_now[k] = pred.pose()

            for pid, uv in tracks_per_frame[k].items():
                if pid in in_map:
                    new_f.add(gtsam.GenericProjectionFactorCal3_S2(
                        gtsam.Point2(*uv), robust_noise, X(k), gtsam.symbol("p", pid), cal, body_P_cam))
                    continue
                obs = pending.setdefault(pid, [])
                obs.append((k, uv))
                if len(obs) >= min_len:
                    Xw = try_triangulate(obs, poses_now)
                    if Xw is not None:
                        sym = gtsam.symbol("p", pid)
                        new_v.insert(sym, Xw)
                        new_f.add(gtsam.PriorFactorPoint3(sym, Xw, point_prior))
                        for kk, (u, v) in obs:
                            new_f.add(gtsam.GenericProjectionFactorCal3_S2(
                                gtsam.Point2(u, v), robust_noise, X(kk), sym, cal, body_P_cam))
                        in_map.add(pid)
                        del pending[pid]

            isam.update(new_f, new_v)
            initial_guess.insert(new_v)
            state = keyframe_state(k)
            poses_now[k] = state[0]
            prev = k
        result = isam.calculateEstimate()
        print(f"[VI-BA] incremental (iSAM2): {len(rest)} keyframes added in {time.time() - t0:.1f} s, "
              f"{len(in_map)} points in the map")

        # ---------------- 3. optional final batch refinement ----------------
        if self.imu_cfg.get("final_batch_iterations", 0) > 0:
            lm_params.setMaxIterations(int(self.imu_cfg["final_batch_iterations"]))
            full_graph = isam.getFactorsUnsafe()
            t0 = time.time()
            opt = gtsam.LevenbergMarquardtOptimizer(full_graph, result, lm_params)
            result = opt.optimize()
            print(f"[VI-BA] final batch LM: {opt.iterations()} iterations, {time.time() - t0:.1f} s")

        b_last = result.atConstantBias(B(keyframes[-1]))
        np.set_printoptions(precision=4, suppress=True)
        print(f"[VI-BA] estimated biases at the last keyframe: gyro {b_last.gyroscope()} rad/s, "
              f"acc {b_last.accelerometer()} m/s^2")

        # camera poses of the keyframes, then the non-keyframes (PnP recovery)
        points_ids = [gtsam.symbol("p", pid) for pid in in_map]
        cam_values, cam_init = gtsam.Values(), gtsam.Values()
        # "initial" trajectory for the evaluation: the visual trajectory brought to
        # meters by the VI initialization (poses_G), so that "initial vs optimized"
        # compares the visual-only estimate with the visual-inertial one.
        for k in keyframes:
            cam_values.insert(gtsam.symbol("c", k), result.atPose3(X(k)).compose(body_P_cam))
            R, t = poses_G[k]
            cam_init.insert(gtsam.symbol("c", k), gtsam.Pose3(gtsam.Rot3(R), t.ravel()).inverse())
        for sym in points_ids:
            cam_values.insert(sym, result.atPoint3(sym))
            cam_init.insert(sym, initial_guess.atPoint3(sym))
        # relative motions of the non-keyframes w.r.t. their keyframe: from the
        # visual poses brought to G (only used as initial guess of the PnP)
        visual = FactorGraphOptimizer(self.cfg)
        all_init, all_result, camera_ids = visual._recover_non_keyframes(
            tracks_per_frame, poses_G, keyframes, cam_init, cam_values, points_ids, K)
        return all_init, all_result, camera_ids, points_ids
