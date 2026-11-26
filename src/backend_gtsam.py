import time

import cv2
import gtsam
import numpy as np


class FactorGraphOptimizer:
    """Full bundle adjustment with GTSAM.

    Changes w.r.t. the baseline:
    - only keyframes enter the factor graph (if a keyframe list is given);
    - observations are collected with one pass over the tracks (index by
      point id) instead of scanning every frame for every point;
    - after the optimization, the poses of the non-keyframes are recovered
      with a motion-only PnP against the optimized points, so the output
      still contains one pose per frame.
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg

    def optimize(self, tracks_per_frame: list, initial_poses: list, points_3d: np.ndarray,
                 points_3d_ids: np.ndarray, K: np.ndarray, keyframes: list = None):
        n_frames = len(initial_poses)
        if keyframes is None:
            keyframes = list(range(n_frames))      # baseline behaviour: all frames
        keyframes = sorted(keyframes)

        graph = gtsam.NonlinearFactorGraph()
        initial_values = gtsam.Values()
        cal = gtsam.Cal3_S2(K[0, 0], K[1, 1], 0.0, K[0, 2], K[1, 2])

        base_noise = gtsam.noiseModel.Isotropic.Sigma(2, self.cfg["pixel_sigma"])
        cauchy_mest = gtsam.noiseModel.mEstimator.Cauchy(self.cfg["cauchy_k"])
        robust_noise = gtsam.noiseModel.Robust(cauchy_mest, base_noise)

        # --- Keyframe poses. initial_poses holds (R_C_W, t_C_W) from OpenCV;
        #     GTSAM wants the camera pose in the world, T_W_C = (T_C_W)^-1.
        for idx in keyframes:
            R, t = initial_poses[idx]
            initial_values.insert(gtsam.symbol("c", idx), gtsam.Pose3(gtsam.Rot3(R), t.ravel()).inverse())

        pose_prior_noise = gtsam.noiseModel.Diagonal.Sigmas(np.array([1e-6] * 6))
        graph.add(gtsam.PriorFactorPose3(gtsam.symbol("c", 0), gtsam.Pose3(), pose_prior_noise))

        # --- Observations, indexed by point id in a single pass over the
        #     keyframes. The baseline looped over all frames for every point:
        #     O(points x frames) dictionary lookups.
        point_index = {int(pid): i for i, pid in enumerate(points_3d_ids)}
        observations = {}
        for idx in keyframes:
            for pid, uv in tracks_per_frame[idx].items():
                if pid in point_index:
                    observations.setdefault(pid, []).append((idx, uv))

        points_ids = []
        n_factors = 0
        for pid, obs in observations.items():
            # min_track_length now counts keyframe observations
            if len(obs) < self.cfg["min_track_length"]:
                continue
            point_sym = gtsam.symbol("p", pid)
            initial_values.insert(point_sym, points_3d[point_index[pid]])
            points_ids.append(point_sym)
            for img_idx, (u, v) in obs:
                graph.add(gtsam.GenericProjectionFactorCal3_S2(
                    gtsam.Point2(u, v), robust_noise, gtsam.symbol("c", img_idx), point_sym, cal
                ))
                n_factors += 1

        print(f"[BA] {len(keyframes)} keyframe poses, {len(points_ids)} points, "
              f"{n_factors} projection factors")

        params = gtsam.LevenbergMarquardtParams()
        params.setVerbosity("TERMINATION")
        params.setMaxIterations(self.cfg["max_iterations"])

        t0 = time.time()
        optimizer = gtsam.LevenbergMarquardtOptimizer(graph, initial_values, params)
        result = optimizer.optimize()
        print(f"[BA] Levenberg-Marquardt: {optimizer.iterations()} iterations, "
              f"{time.time() - t0:.1f} s, error {graph.error(initial_values):.0f} -> {graph.error(result):.0f}")

        # --- Poses of the non-keyframes
        all_initial, all_result, camera_ids = self._recover_non_keyframes(
            tracks_per_frame, initial_poses, keyframes, initial_values, result, points_ids, K
        )
        return all_initial, all_result, camera_ids, points_ids

    # ------------------------------------------------------------------ #
    def _recover_non_keyframes(self, tracks_per_frame, initial_poses, keyframes,
                               initial_values, result, points_ids, K):
        """Motion-only PnP for every non-keyframe against the optimized points.

        Initial guess: the non-keyframe keeps its relative pose (from the
        initial PnP trajectory) w.r.t. the previous keyframe, applied to the
        optimized pose of that keyframe:
            T_W_Ck(guess) = T_W_Ca(opt) * T_Ca_W(init) * T_W_Ck(init)
        The guess is refined with PnP RANSAC + LM refinement on the inliers.
        If too few optimized points are visible, the guess is kept.
        """
        n_frames = len(initial_poses)
        kf_set = set(keyframes)
        all_initial = gtsam.Values()
        all_result = gtsam.Values()

        # optimized points, by point id
        opt_points = {gtsam.Symbol(s).index(): result.atPoint3(s) for s in points_ids}
        for s in points_ids:
            all_result.insert(s, result.atPoint3(s))
            all_initial.insert(s, initial_values.atPoint3(s))

        def init_T_W_C(idx):
            R, t = initial_poses[idx]
            return gtsam.Pose3(gtsam.Rot3(R), t.ravel()).inverse()

        n_refined = n_kept = 0
        prev_kf = 0
        min_pts = self.cfg.get("recover_min_points", 15)
        for idx in range(n_frames):
            sym = gtsam.symbol("c", idx)
            all_initial.insert(sym, init_T_W_C(idx))
            if idx in kf_set:
                all_result.insert(sym, result.atPose3(sym))
                prev_kf = idx
                continue

            T_W_Ca_opt = result.atPose3(gtsam.symbol("c", prev_kf))
            T_Ca_Ck = init_T_W_C(prev_kf).between(init_T_W_C(idx))
            T_W_Ck = T_W_Ca_opt.compose(T_Ca_Ck)

            obs = tracks_per_frame[idx]
            pids = [pid for pid in obs if pid in opt_points]
            if len(pids) >= min_pts:
                pts3d = np.array([opt_points[pid] for pid in pids], dtype=np.float64)
                pts2d = np.array([obs[pid] for pid in pids], dtype=np.float64)
                T_C_W = T_W_Ck.inverse()
                rvec, _ = cv2.Rodrigues(np.array(T_C_W.rotation().matrix()))
                tvec = np.array(T_C_W.translation(), dtype=np.float64).reshape(3, 1)  # writable copy
                ok, rvec, tvec, inliers = cv2.solvePnPRansac(
                    pts3d, pts2d, K, None, rvec=rvec, tvec=tvec, useExtrinsicGuess=True,
                    reprojectionError=self.cfg.get("recover_reproj_thresh", 2.0),
                    flags=cv2.SOLVEPNP_ITERATIVE,
                )
                if ok and inliers is not None and len(inliers) >= min_pts:
                    inl = inliers.ravel()
                    rvec, tvec = cv2.solvePnPRefineLM(pts3d[inl], pts2d[inl], K, None, rvec, tvec)
                    R_C_W, _ = cv2.Rodrigues(rvec)
                    T_W_Ck = gtsam.Pose3(gtsam.Rot3(R_C_W), tvec.ravel()).inverse()
                    n_refined += 1
                else:
                    n_kept += 1
            else:
                n_kept += 1
            all_result.insert(sym, T_W_Ck)

        print(f"[BA] non-keyframe poses: {n_refined} refined with PnP, "
              f"{n_kept} kept from the relative-motion guess")
        camera_ids = [gtsam.symbol("c", idx) for idx in range(n_frames)]
        return all_initial, all_result, camera_ids
