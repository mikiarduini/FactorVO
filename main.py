import argparse
import time
from pathlib import Path
import yaml
import numpy as np
from src.dataset import load_sequence
from src.frontend import FrontendTracker
from src.geometry import estimate_initial_trajectory
from src.keyframes import select_keyframes
from src.imu import (detect_static_phase, estimate_static_imu_state, report_imu_initialization,
                     visual_inertial_alignment, report_vi_alignment)
from src.backend_gtsam import FactorGraphOptimizer
from src.backend_vi import VisualInertialOptimizer, to_metric_gravity_world
from src.evaluation import save_results, save_geometry_stats
from src.metrics import evaluate_trajectories, show_map_3d


def make_tracker(frontend_cfg: dict):
    """Frontend selected by frontend.type in the config:
    - "fast_klt": FAST corners + KLT optical flow (baseline, OpenCV only);
    - "superpoint_lightglue": SuperPoint keypoints + LightGlue matching
      (neural networks, needs torch and lightglue; imported only here)."""
    kind = frontend_cfg.get("type", "fast_klt")
    if kind == "fast_klt":
        return FrontendTracker(frontend_cfg)
    if kind == "superpoint_lightglue":
        from src.frontend_superpoint import SuperPointLightGlueTracker
        return SuperPointLightGlueTracker(frontend_cfg)
    raise ValueError(f"Unknown frontend type: {kind}")


def main():
    parser = argparse.ArgumentParser(description="FactorVO Pipeline")
    parser.add_argument("--config", type=str, default="config/default.yaml")
    parser.add_argument("--mode", type=str, choices=["all", "extract", "optimize"], default="all")
    parser.add_argument("--no-show", action="store_true", help="do not open map_3d.html in the browser at the end (the file is still saved)")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    timings = {}
    sequence = load_sequence(cfg["dataset"])

    # IMU: for now only analysed (static phase -> gyroscope bias, gravity direction;
    # visual-inertial initialization -> metric scale). It will be used in the
    # bundle adjustment in the next step.
    imu_state = None
    if sequence.get("imu") is not None:
        imu_cfg = cfg.get("imu", {})
        static_s = detect_static_phase(sequence["imu"], imu_cfg.get("static_window_s", 0.5),
                                       imu_cfg.get("static_max_acc_std", 0.35))
        imu_state = estimate_static_imu_state(sequence["imu"], static_s)
        report_imu_initialization(imu_state, sequence["imu"], sequence.get("gt_imu_bias"))
    cache_path = Path(cfg["paths"]["feature_cache"])

    t0 = time.time()
    if args.mode in ["all", "extract"]:
        tracker = make_tracker(cfg["frontend"])
        tracks_per_frame = tracker.extract_and_cache(sequence, cache_path)
    else:
        # Both frontends write the same cache format: no network needed here
        tracks_per_frame = FrontendTracker.load_cache(cache_path)
    timings["frontend"] = time.time() - t0

    if args.mode in ["all", "optimize"]:
        t0 = time.time()
        initial_poses, points_3d, points_3d_ids, geo_stats = estimate_initial_trajectory(
            tracks_per_frame, sequence["K"], cfg["geometry"]
        )
        save_geometry_stats(geo_stats, cfg["paths"]["output_dir"])
        timings["geometry"] = time.time() - t0

        # Keyframe selection: only keyframes enter the bundle adjustment
        kf_cfg = cfg.get("keyframes", {"enabled": False})
        keyframes = None
        if kf_cfg.get("enabled", False):
            keyframes = select_keyframes(tracks_per_frame, geo_stats["j_init"], kf_cfg)

        # Visual-inertial initialization: metric scale and keyframe velocities,
        # estimated on the first seconds of motion (see src/imu.py)
        vi_init, t_to = None, None
        if imu_state is not None and keyframes is not None:
            ts = sequence["timestamps"]
            t_to = ts[geo_stats["j_init"]] + int(cfg.get("imu", {}).get("vi_init_window_s", 10.0) * 1e9)
            vi_init = visual_inertial_alignment(keyframes, ts, initial_poses, sequence["T_B_C"],
                                                sequence["imu"], imu_state, ts[0], t_to)
            report_vi_alignment(vi_init, initial_poses, ts, sequence["gt_T_W_C"])

        t0 = time.time()
        use_vi_ba = vi_init is not None and cfg.get("imu", {}).get("use_in_ba", False)
        if use_vi_ba:
            # Visual-inertial BA: reconstruction moved to the metric, gravity-aligned
            # world (scale and gravity from the VI initialization), then optimized
            # with projection + IMU factors (see src/backend_vi.py)
            poses_G, points_G, _ = to_metric_gravity_world(
                initial_poses, points_3d, vi_init["scale"], vi_init["g_W"])
            optimizer = VisualInertialOptimizer(cfg["backend"], cfg["imu"])
            vi_args = (tracks_per_frame, poses_G, points_G, points_3d_ids, sequence["K"], keyframes,
                       sequence["timestamps"], sequence["T_B_C"], sequence["imu"], imu_state["gyro_bias"])
            if cfg["imu"].get("ba_mode", "incremental") == "incremental":
                # keyframe by keyframe with iSAM2, IMU-predicted initial values
                initial_values, result, camera_ids, points_ids = optimizer.optimize_incremental(
                    *vi_args, t_init_end=t_to)
            else:
                # one batch LM on all keyframes, initial values from the visual trajectory
                initial_values, result, camera_ids, points_ids = optimizer.optimize(*vi_args)
        else:
            # Visual-only BA (monocular: arbitrary scale)
            optimizer = FactorGraphOptimizer(cfg["backend"])
            initial_values, result, camera_ids, points_ids = optimizer.optimize(
                tracks_per_frame, initial_poses, points_3d, points_3d_ids, sequence["K"], keyframes
            )
        timings["backend"] = time.time() - t0

        if sequence["gt_T_W_C"] is not None:
            # EuRoC: metrics, trajectory and map plots in the ground-truth frame
            def to_matrices(values):
                return np.array([values.atPose3(c).matrix() for c in camera_ids])

            map_points = np.array([result.atPoint3(p) for p in points_ids]).reshape(-1, 3)
            evaluate_trajectories(
                {"initial": to_matrices(initial_values), "optimized": to_matrices(result)},
                sequence["gt_T_W_C"], cfg["paths"]["output_dir"],
                rpe_delta=cfg.get("evaluation", {}).get("rpe_delta_frames", 20),
                keyframes=keyframes,
                map_points=map_points,
                max_point_dist=cfg.get("evaluation", {}).get("max_point_dist_m", 5.0),
                # metric estimate -> rigid alignment: a wrong scale counts as error
                alignment="se3" if use_vi_ba else "sim3",
            )
        else:
            # No ground truth (KITTI baseline config): baseline 2D plot
            save_results(initial_values, result, camera_ids, points_ids, cfg["paths"]["output_dir"])

    print("[Timing] " + ", ".join(f"{k} {v:.1f} s" for k, v in timings.items()))

    # Interactive 3D view of the reconstructed map (EuRoC, after the optimization).
    # map_3d.html is ALWAYS written to the output folder, so every run produces the
    # complete set of results; "show_map: false" or --no-show only skip opening the
    # browser (useful for long unattended runs).
    if args.mode in ["all", "optimize"] and sequence["gt_T_W_C"] is not None:
        open_browser = cfg.get("evaluation", {}).get("show_map", False) and not args.no_show
        show_map_3d(cfg["paths"]["output_dir"], open_browser=open_browser)


if __name__ == "__main__":
    main()
