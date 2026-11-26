from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import gtsam



def save_results(initial_values, result, camera_ids: list, points_ids: list, output_dir: str):
    """Baseline output (2D plot in the first-camera frame, arbitrary scale).
    Used only when the dataset has no ground truth (KITTI config); with
    ground truth, src/metrics.py produces aligned plots and metrics instead."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    scale = np.linalg.norm(initial_values.atPose3(camera_ids[-1]).translation()) / max(
        np.linalg.norm(result.atPose3(camera_ids[-1]).translation()), 1e-8
    )

    init_poses, opt_poses = [], []
    for cam_sym in camera_ids:
        pi = initial_values.atPose3(cam_sym).translation()
        pf = result.atPose3(cam_sym).translation() * scale
        init_poses.append((pi[2], -pi[0]))
        opt_poses.append((pf[2], -pf[0]))

    init_poses = np.array(init_poses)
    opt_poses = np.array(opt_poses)

    opt_points, pts_3d_ply = [], []
    for point_sym in points_ids:
        pf = result.atPoint3(point_sym)
        if np.linalg.norm(pf) > 50 / scale or pf[2] < 0:
            continue
        opt_points.append((scale * pf[2], -scale * pf[0]))
        pts_3d_ply.append(pf * scale)

    opt_points = np.array(opt_points)

    plt.figure(figsize=(14, 7))
    if len(opt_points) > 0:
        plt.scatter(opt_points[:, 0], opt_points[:, 1], c="green", s=1, label="Optimized points")
    plt.scatter(init_poses[:, 0], init_poses[:, 1], c="red", s=15, label="Initial poses")
    plt.scatter(opt_poses[:, 0], opt_poses[:, 1], c="blue", s=15, label="Optimized poses")
    plt.legend()
    plt.axis("equal")
    plt.tight_layout()
    plt.savefig(out_path / "trajectory_2d.png", dpi=200)
    plt.close()

    np.savez(out_path / "trajectory_data.npz", init_poses=init_poses, opt_poses=opt_poses, points_3d=np.array(pts_3d_ply))
    print(f"Results saved in {out_path}")


def save_geometry_stats(stats: dict, output_dir: str):
    """Plot PnP inliers per frame and the dynamic re-triangulation events."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    inliers = np.array(stats["pnp_inliers"])
    candidates = np.array(stats["pnp_candidates"])
    map_size = np.array(stats["map_size"])
    retri = np.array(stats["retriangulations"]).reshape(-1, 3)  # (frame, n_visible_next, n_new)

    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    ax0.plot(candidates, lw=1, label="2D-3D matches (PnP candidates)")
    ax0.plot(inliers, lw=1, label="PnP RANSAC inliers")
    if len(retri) > 0:
        ax0.scatter(retri[:, 0], retri[:, 1], c="red", s=8, zorder=3,
                    label="re-triangulation triggered")
    ax0.set_ylabel("points")
    ax0.legend()
    ax0.grid(alpha=0.3)

    ax1.plot(map_size, lw=1, color="green")
    ax1.set_ylabel("map points (total)")
    ax1.set_xlabel("frame")
    ax1.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path / "pnp_stats.png", dpi=150)
    plt.close(fig)

    np.savez(out_path / "geometry_stats.npz", pnp_inliers=inliers, pnp_candidates=candidates,
             map_size=map_size, retriangulations=retri)
    print(f"Geometry statistics saved in {out_path}")


def visualize_open3d(initial_values, result, camera_ids: list, points_ids: list):
    import open3d as o3d
    scale = np.linalg.norm(initial_values.atPose3(camera_ids[-1]).translation()) / max(
        np.linalg.norm(result.atPose3(camera_ids[-1]).translation()), 1e-8
    )
    geometries = []

    pts = []
    for point_sym in points_ids:
        pt = result.atPoint3(point_sym)
        if np.linalg.norm(pt) > 100 / scale or pt[2] < 0:
            continue
        pts.append([pt[0] * scale, pt[1] * scale, pt[2] * scale])

    if pts:
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.array(pts))
        pcd.paint_uniform_color([0.1, 0.7, 0.1])
        geometries.append(pcd)

    for cam_sym in camera_ids:
        pose = result.atPose3(cam_sym)
        T = pose.matrix()
        T[0:3, 3] *= scale
        frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5)
        frame.transform(T)
        geometries.append(frame)

    o3d.visualization.draw_geometries(geometries)