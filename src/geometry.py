"""Initial trajectory estimation: two-view initialization, PnP registration
and incremental (dynamic) triangulation of new map points.

Notation: T_A_B maps points from frame B to frame A (p_A = T_A_B * p_B).
OpenCV functions (recoverPose, solvePnP) return (R_C_W, t_C_W), i.e. the
world-to-camera transform; this is also what initial_poses contains.
"""

import cv2
import numpy as np
from tqdm import tqdm


# --------------------------------------------------------------------------- #
# Two-view geometry
# --------------------------------------------------------------------------- #
def compute_essential(tracks_per_frame: list, i: int, j: int, K: np.ndarray, cfg: dict):
    """Relative pose of frame j w.r.t. frame i from the essential matrix.

    Returns (R_j_i, t_j_i) with |t_j_i| = 1 (monocular: scale is unknown).
    """
    common_ids = list(set(tracks_per_frame[i].keys()) & set(tracks_per_frame[j].keys()))
    if len(common_ids) < 5:
        raise ValueError("Not enough matches to compute the essential matrix")

    pts_i = np.array([tracks_per_frame[i][pid] for pid in common_ids], dtype=np.float64)
    pts_j = np.array([tracks_per_frame[j][pid] for pid in common_ids], dtype=np.float64)

    E, ransac_mask = cv2.findEssentialMat(
        pts_i, pts_j, K, method=cv2.RANSAC, prob=cfg["ransac_prob"], threshold=cfg["ransac_thresh"]
    )
    if E is None or E.shape != (3, 3):
        # findEssentialMat may return several stacked solutions (3k x 3) or None
        raise ValueError(f"Essential matrix estimation failed between frames {i} and {j}")

    # Passing the RANSAC mask: recoverPose then only counts RANSAC inliers that
    # also pass the cheirality check (points in front of both cameras).
    _, R_j_i, t_j_i, pose_mask = cv2.recoverPose(E, pts_i, pts_j, K, mask=ransac_mask.copy())
    inlier_mask = pose_mask.ravel() > 0
    return R_j_i, t_j_i, inlier_mask, pts_i, pts_j, np.array(common_ids)


def triangulate_two_views(K, R0, t0, R1, t1, pts0, pts1, point_ids):
    """Linear (DLT) triangulation. (R, t) are world-to-camera transforms."""
    P0 = K @ np.hstack([R0, t0.reshape(3, 1)])
    P1 = K @ np.hstack([R1, t1.reshape(3, 1)])
    points_h = cv2.triangulatePoints(P0, P1, pts0.T, pts1.T)
    points_3d = (points_h[:3] / points_h[3]).T
    return points_3d, point_ids


def filter_triangulated(K, poses, pts2d_list, points_3d, cfg):
    """Keep only well-conditioned triangulated points.

    poses      : list of (R_C_W, t_C_W) for the views used in the triangulation
    pts2d_list : list of (N, 2) observations, one array per view
    A point is kept if, in every view, it lies in front of the camera
    (cheirality) and its reprojection error is below max_reproj_error_px,
    and if the triangulation angle between the first and last view is at
    least min_triangulation_angle_deg (small angles -> unreliable depth).
    """
    keep = np.isfinite(points_3d).all(axis=1)
    centers = []
    for (R, t), pts2d in zip(poses, pts2d_list):
        X_c = points_3d @ R.T + t.reshape(1, 3)          # points in camera frame
        z = X_c[:, 2]
        keep &= z > 1e-6
        proj = X_c @ K.T
        proj = proj[:, :2] / np.where(np.abs(proj[:, 2:3]) < 1e-12, 1e-12, proj[:, 2:3])
        err = np.linalg.norm(proj - pts2d, axis=1)
        keep &= err < cfg["max_reproj_error_px"]
        centers.append((-R.T @ t).ravel())                # camera center in world

    ray_a = points_3d - centers[0]
    ray_b = points_3d - centers[-1]
    cos_angle = np.sum(ray_a * ray_b, axis=1) / (
        np.linalg.norm(ray_a, axis=1) * np.linalg.norm(ray_b, axis=1) + 1e-12
    )
    angle_deg = np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))
    keep &= angle_deg >= cfg["min_triangulation_angle_deg"]
    return keep, angle_deg


# --------------------------------------------------------------------------- #
# Initialization with parallax-based selection of the second view
# --------------------------------------------------------------------------- #
def initialize_map(tracks_per_frame: list, K: np.ndarray, cfg: dict):
    """Choose the second initialization frame automatically.

    The baseline always used frames (0, 1). If the camera is not moving
    (e.g. EuRoC before take-off) the two views have no parallax and the
    essential matrix is degenerate. Here we look for the first frame j such that:
      1. the median optical flow w.r.t. frame 0 exceeds init_min_flow_px
         (cheap pre-check, skips E estimation on static frames);
      2. after triangulation, at least init_min_points points pass the
         cheirality / reprojection / angle checks;
      3. their median triangulation angle exceeds init_min_median_angle_deg
         (rejects pure rotations, which also produce flow but no parallax).
    """
    R0, t0 = np.eye(3), np.zeros((3, 1))
    max_j = min(len(tracks_per_frame) - 1, cfg["init_max_frame"])
    ids0 = set(tracks_per_frame[0].keys())

    for j in range(1, max_j + 1):
        common = ids0 & set(tracks_per_frame[j].keys())
        if len(common) < cfg["init_min_points"]:
            raise RuntimeError(
                f"Initialization failed: only {len(common)} tracks shared between frame 0 and {j}"
            )
        flow = np.array([
            np.subtract(tracks_per_frame[j][pid], tracks_per_frame[0][pid]) for pid in common
        ])
        median_flow = np.median(np.linalg.norm(flow, axis=1))
        if median_flow < cfg["init_min_flow_px"]:
            continue

        try:
            R1, t1, inl, pts0, pts1, ids = compute_essential(tracks_per_frame, 0, j, K, cfg)
        except ValueError:
            continue
        if inl.sum() < cfg["init_min_points"]:
            continue

        X, ids = triangulate_two_views(K, R0, t0, R1, t1, pts0[inl], pts1[inl], ids[inl])
        keep, angle = filter_triangulated(
            K, [(R0, t0), (R1, t1)], [pts0[inl], pts1[inl]], X, cfg
        )
        n_good = int(keep.sum())
        median_angle = float(np.median(angle[keep])) if n_good else 0.0

        if n_good >= cfg["init_min_points"] and median_angle >= cfg["init_min_median_angle_deg"]:
            print(
                f"[Init] frames (0, {j}): median flow {median_flow:.1f} px, "
                f"{n_good} points, median triangulation angle {median_angle:.2f} deg"
            )
            return j, (R1, t1), X[keep], ids[keep]

    raise RuntimeError(
        f"Initialization failed: no frame up to {max_j} has enough parallax w.r.t. frame 0"
    )


# --------------------------------------------------------------------------- #
# PnP registration
# --------------------------------------------------------------------------- #
def register_frame_pnp(tracks_per_frame: list, frame_idx: int, landmarks: dict, K: np.ndarray, cfg: dict):
    """Estimate (R_C_W, t_C_W) of a frame from 2D-3D correspondences.

    landmarks: dict {point_id: X_W (3,)}
    Returns (R, t, n_inliers, n_candidates, outlier_ids).
    """
    obs = tracks_per_frame[frame_idx]
    ids = [pid for pid in obs if pid in landmarks]
    if len(ids) < cfg["min_pnp_points"]:
        raise ValueError(f"Frame {frame_idx}: not enough 2D-3D matches for PnP ({len(ids)})")

    pts3d = np.array([landmarks[pid] for pid in ids], dtype=np.float64)
    pts2d = np.array([obs[pid] for pid in ids], dtype=np.float64)

    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        pts3d,
        pts2d,
        K,
        distCoeffs=None,                     # images are already undistorted
        reprojectionError=cfg["pnp_reproj_thresh"],
        confidence=0.999,
        iterationsCount=200,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success or inliers is None or len(inliers) < cfg["min_pnp_points"]:
        raise RuntimeError(f"PnP failed at frame {frame_idx}")

    R, _ = cv2.Rodrigues(rvec)
    inlier_set = set(inliers.ravel().tolist())
    outlier_ids = [pid for i, pid in enumerate(ids) if i not in inlier_set]
    return R, tvec.reshape(3, 1), len(inliers), len(ids), outlier_ids


def predict_constant_velocity(poses: list, k: int):
    """Predict (R_C_W, t_C_W) of frame k assuming the same relative motion as
    between frames k-2 and k-1 (constant velocity: at 20 Hz only 50 ms pass
    between two frames, so the motion changes little):
        T_Ck_W = T_Ck-1_Ck-2 * T_Ck-1_W,   with   T_Ck-1_Ck-2 = T_Ck-1_W * (T_Ck-2_W)^-1
    For k = 1 (no motion history) the previous pose is repeated."""
    def to_T(R, t):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, t.ravel()
        return T

    T_prev = to_T(*poses[k - 1])
    if k < 2 or poses[k - 2] is None:
        T_pred = T_prev
    else:
        T_rel = T_prev @ np.linalg.inv(to_T(*poses[k - 2]))
        T_pred = T_rel @ T_prev
    return T_pred[:3, :3], T_pred[:3, 3].reshape(3, 1)


# --------------------------------------------------------------------------- #
# Dynamic triangulation of new points
# --------------------------------------------------------------------------- #
def triangulate_new_points(tracks_per_frame, k, poses, first_seen, landmarks, K, cfg):
    """Triangulate tracks visible in frame k that are not yet in the map.

    For each candidate track we use its OLDEST registered observation as the
    second view: with KLT a track is continuous, so the oldest frame gives the
    widest baseline (largest triangulation angle) available for that track.
    Tracks younger than min_track_age_frames are skipped (too little parallax).
    Returns the number of points added to `landmarks`.
    """
    obs_k = tracks_per_frame[k]
    R_k, t_k = poses[k]

    # Group candidate tracks by the frame where they were first observed
    by_first = {}
    for pid in obs_k:
        if pid in landmarks:
            continue
        f = first_seen.get(pid)
        if f is None or k - f < cfg["min_track_age_frames"]:
            continue
        by_first.setdefault(f, []).append(pid)

    n_added = 0
    for f, pids in by_first.items():
        R_f, t_f = poses[f]
        pts_f = np.array([tracks_per_frame[f][pid] for pid in pids], dtype=np.float64)
        pts_k = np.array([obs_k[pid] for pid in pids], dtype=np.float64)
        X, _ = triangulate_two_views(K, R_f, t_f, R_k, t_k, pts_f, pts_k, None)
        keep, _ = filter_triangulated(K, [(R_f, t_f), (R_k, t_k)], [pts_f, pts_k], X, cfg)
        for pid, Xi in zip(np.array(pids)[keep], X[keep]):
            landmarks[int(pid)] = Xi
        n_added += int(keep.sum())
    return n_added


# --------------------------------------------------------------------------- #
# Full initial trajectory
# --------------------------------------------------------------------------- #
def estimate_initial_trajectory(tracks_per_frame: list, K: np.ndarray, cfg: dict):
    n_frames = len(tracks_per_frame)

    # 1) Initialization on (0, j_init)
    j_init, (R1, t1), X_init, ids_init = initialize_map(tracks_per_frame, K, cfg)
    landmarks = {int(pid): X for pid, X in zip(ids_init, X_init)}

    poses = [None] * n_frames
    poses[0] = (np.eye(3), np.zeros((3, 1)))
    poses[j_init] = (R1, t1)

    # first_seen[pid] = first registered frame in which the track appears
    first_seen = {}

    stats = {"pnp_inliers": [], "pnp_candidates": [], "retriangulations": [], "map_size": [],
             "j_init": j_init, "pnp_fallback_frames": []}

    # 2) Register every frame in temporal order. Frames between 0 and j_init
    #    are registered with PnP against the initial map as well.
    for k in tqdm(range(n_frames), desc="PnP registration"):
        if k in (0, j_init):
            # Poses fixed by the two-view initialization (they define the map)
            n_vis = sum(1 for pid in tracks_per_frame[k] if pid in landmarks)
            stats["pnp_inliers"].append(n_vis)
            stats["pnp_candidates"].append(n_vis)
        else:
            try:
                R, t, n_inl, n_cand, outlier_ids = register_frame_pnp(
                    tracks_per_frame, k, landmarks, K, cfg
                )
            except (ValueError, RuntimeError):
                if not cfg.get("pnp_fallback_motion_model", False):
                    raise
                # Recovery: PnP has too few 2D-3D matches. The tracks are still
                # there, but the map points visible in this frame are not enough
                # (the old points left the view and the new tracks could not be
                # triangulated yet). Instead of stopping, the pose is predicted
                # with a constant-velocity motion model; the dynamic triangulation
                # below then adds new points using this pose, so the next frames
                # can be registered with PnP again. The predicted pose is refined
                # later by the bundle adjustment.
                R, t = predict_constant_velocity(poses, k)
                n_inl = n_cand = 0
                outlier_ids = []
                stats["pnp_fallback_frames"].append(k)
            poses[k] = (R, t)
            stats["pnp_inliers"].append(n_inl)
            stats["pnp_candidates"].append(n_cand)
            # Map point culling: a point rejected by PnP RANSAC is either a bad
            # track or (more often) a point whose depth was poorly estimated
            # (small triangulation angle). It is removed from the map; since its
            # track is still alive it can be re-triangulated later with a wider
            # baseline by triangulate_new_points.
            for pid in outlier_ids:
                landmarks.pop(pid, None)
            stats["culled"] = stats.get("culled", 0) + len(outlier_ids)

        for pid in tracks_per_frame[k]:
            first_seen.setdefault(pid, k)

        # 3) Dynamic triangulation: if the points usable by PnP in the NEXT
        #    frame drop below the critical threshold, add new points now,
        #    triangulated from previous images, before PnP runs out of points.
        #    Only frames after j_init (the map is defined from there on).
        if k >= j_init and k + 1 < n_frames:
            n_next = sum(1 for pid in tracks_per_frame[k + 1] if pid in landmarks)
            if n_next < cfg["retriangulation_threshold"]:
                n_new = triangulate_new_points(
                    tracks_per_frame, k, poses, first_seen, landmarks, K, cfg
                )
                stats["retriangulations"].append((k, n_next, n_new))
        stats["map_size"].append(len(landmarks))

    n_retri = len(stats["retriangulations"])
    print(
        f"[Geometry] {n_frames} frames registered, {len(landmarks)} map points, "
        f"{n_retri} re-triangulation events, {stats.get('culled', 0)} points culled, "
        f"median PnP inliers {np.median(stats['pnp_inliers']):.0f}, "
        f"motion-model fallbacks: {len(stats['pnp_fallback_frames'])}"
    )

    initial_poses = poses
    points_3d_ids = np.array(list(landmarks.keys()), dtype=np.int64)
    points_3d = np.array([landmarks[pid] for pid in points_3d_ids], dtype=np.float64)
    return initial_poses, points_3d, points_3d_ids, stats
