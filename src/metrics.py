"""Trajectory evaluation against ground truth: ATE, RPE and plots.

Poses are T_W_C (camera -> world, 4x4). Monocular VO has no metric scale,
so the estimate is aligned to the ground truth with a similarity transform
Sim(3) (rotation, translation AND scale; Umeyama 1991) before computing errors.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

COLORS = {"gt": "#3d3d3d", "initial": "#e8871e", "optimized": "#2a6fdb"}


def umeyama_sim3(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
    """Least-squares (s, R, t) such that dst ~= s * R @ src + t. src, dst: (N, 3).
    with_scale=False gives the rigid SE(3) alignment (s = 1): used when the
    estimate is already metric (visual-inertial BA), so that a wrong scale is
    counted as an error instead of being absorbed by the alignment."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1                                  # avoid a reflection
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / (xs ** 2).sum(1).mean() if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def align_trajectory(est_T_W_C: np.ndarray, gt_T_W_C: np.ndarray, with_scale: bool = True):
    """Apply the Sim(3) (or SE(3) if with_scale=False) alignment, computed on
    positions, to full poses."""
    s, R, t = umeyama_sim3(est_T_W_C[:, :3, 3], gt_T_W_C[:, :3, 3], with_scale)
    aligned = est_T_W_C.copy()
    aligned[:, :3, :3] = R @ est_T_W_C[:, :3, :3]
    aligned[:, :3, 3] = s * est_T_W_C[:, :3, 3] @ R.T + t
    return aligned, (s, R, t)


def compute_ate(aligned: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Per-frame absolute position error [m] after alignment."""
    return np.linalg.norm(aligned[:, :3, 3] - gt[:, :3, 3], axis=1)


def compute_rpe(aligned: np.ndarray, gt: np.ndarray, delta: int):
    """Relative pose error over `delta` frames: compares the relative motion
    T_i^-1 * T_{i+delta} of estimate and ground truth (drift, independent of
    the error accumulated before frame i). Returns translation [m] and
    rotation [deg] errors."""
    trans, rot = [], []
    for i in range(len(gt) - delta):
        rel_gt = np.linalg.inv(gt[i]) @ gt[i + delta]
        rel_est = np.linalg.inv(aligned[i]) @ aligned[i + delta]
        E = np.linalg.inv(rel_gt) @ rel_est
        trans.append(np.linalg.norm(E[:3, 3]))
        rot.append(np.degrees(np.arccos(np.clip((np.trace(E[:3, :3]) - 1) / 2, -1, 1))))
    return np.array(trans), np.array(rot)


def _summary(ate, rpe_t, rpe_r, scale, path_len):
    rmse = float(np.sqrt(np.mean(ate ** 2)))
    return {
        "ate_rmse_m": rmse,
        "ate_mean_m": float(ate.mean()),
        "ate_median_m": float(np.median(ate)),
        "ate_max_m": float(ate.max()),
        "ate_rmse_percent_of_path": 100 * rmse / path_len,
        "rpe_trans_rmse_m": float(np.sqrt(np.mean(rpe_t ** 2))),
        "rpe_rot_rmse_deg": float(np.sqrt(np.mean(rpe_r ** 2))),
        "sim3_scale": float(scale),
    }


def evaluate_trajectories(estimates: dict, gt_T_W_C: np.ndarray, output_dir: str,
                          rpe_delta: int = 20, keyframes=None, map_points=None,
                          max_point_dist: float = 5.0, alignment: str = "sim3"):
    """estimates: {"initial": (N,4,4), "optimized": (N,4,4)}; GT may contain NaN rows.
    map_points: (M,3) optimized map points, in the same frame as estimates["optimized"].
    alignment: "sim3" (monocular, scale unknown) or "se3" (metric estimate, e.g.
    visual-inertial): with "se3" the Sim(3) scale is still reported, as a check
    of the metric scale (ideal value 1)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    valid = np.isfinite(gt_T_W_C).all(axis=(1, 2))
    gt = gt_T_W_C[valid]
    frames = np.flatnonzero(valid)
    path_len = float(np.linalg.norm(np.diff(gt[:, :3, 3], axis=0), axis=1).sum())

    with_scale = alignment != "se3"
    metrics = {"n_frames": int(valid.sum()), "gt_path_length_m": path_len,
               "rpe_delta_frames": rpe_delta, "alignment": alignment}
    aligned_all, ate_all, sim3 = {}, {}, {}
    for name, est in estimates.items():
        aligned, sim3[name] = align_trajectory(est[valid], gt, with_scale)
        # scale that a Sim(3) alignment would choose (= 1 for a perfectly metric estimate)
        s = umeyama_sim3(est[valid][:, :3, 3], gt[:, :3, 3])[0]
        ate = compute_ate(aligned, gt)
        rpe_t, rpe_r = compute_rpe(aligned, gt, rpe_delta)
        metrics[name] = _summary(ate, rpe_t, rpe_r, s, path_len)
        aligned_all[name], ate_all[name] = aligned, ate
        print(f"[Eval] {name:9s}: ATE RMSE {metrics[name]['ate_rmse_m']:.3f} m "
              f"({metrics[name]['ate_rmse_percent_of_path']:.2f}% of {path_len:.1f} m), "
              f"RPE({rpe_delta} fr) {metrics[name]['rpe_trans_rmse_m']:.3f} m / "
              f"{metrics[name]['rpe_rot_rmse_deg']:.2f} deg"
              + (f", Sim(3) scale {s:.3f}" if not with_scale else ""))

    with open(out / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    np.savez(out / "trajectories_aligned.npz", gt=gt, frames=frames,
             **{f"{k}_aligned": v for k, v in aligned_all.items()})

    _plot_trajectories(gt, aligned_all, out, keyframes, frames, alignment)
    _plot_errors(frames, ate_all, out)
    if map_points is not None and len(map_points) > 0 and "optimized" in sim3:
        _save_map(map_points, sim3["optimized"], aligned_all["optimized"], gt, out, max_point_dist)
    print(f"[Eval] metrics and plots saved in {out}")
    return metrics


def _plot_trajectories(gt, aligned_all, out, keyframes, frames, alignment="sim3"):
    """Top view (x-y) and side view (x-z) in the ground-truth world frame
    (EuRoC: z is aligned with gravity, so x-y is a true top view)."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, (i, j, lab) in zip(axes, [(0, 1, "top view (x-y)"), (0, 2, "side view (x-z)")]):
        ax.plot(gt[:, i, 3], gt[:, j, 3], color=COLORS["gt"], lw=2, label="ground truth")
        for name, al in aligned_all.items():
            ax.plot(al[:, i, 3], al[:, j, 3], color=COLORS.get(name), lw=1.2, label=name)
        if keyframes is not None and "optimized" in aligned_all:
            kf_rows = np.flatnonzero(np.isin(frames, keyframes))
            al = aligned_all["optimized"]
            ax.scatter(al[kf_rows, i, 3], al[kf_rows, j, 3], s=8, color=COLORS["optimized"],
                       zorder=3, label="keyframes")
        ax.plot(*gt[0, [i, j], 3], "o", color=COLORS["gt"], ms=8)
        ax.annotate("start", gt[0, [i, j], 3], textcoords="offset points", xytext=(6, 6))
        ax.set_xlabel("xyz"[i] + " [m]")
        ax.set_ylabel("xyz"[j] + " [m]")
        ax.set_title(lab)
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.25)
    axes[0].legend(loc="best", frameon=False)
    fig.suptitle(f"Estimated trajectory vs ground truth ({'SE(3)' if alignment == 'se3' else 'Sim(3)'}-aligned)")
    fig.tight_layout()
    fig.savefig(out / "trajectory_vs_gt.png", dpi=150)
    plt.close(fig)


def _plot_errors(frames, ate_all, out):
    fig, ax = plt.subplots(figsize=(12, 4))
    for name, ate in ate_all.items():
        ax.plot(frames, ate, color=COLORS.get(name), lw=1.2, label=name)
    ax.set_xlabel("frame")
    ax.set_ylabel("position error [m]")
    ax.set_title("Absolute trajectory error per frame (after alignment to the ground truth)")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "ate_per_frame.png", dpi=150)
    plt.close(fig)


def _save_map(points, sim3, aligned_traj, gt, out, max_dist):
    """Reconstructed environment: map points transformed with the same Sim(3)
    as the optimized trajectory, so points and trajectory are in meters in the
    ground-truth frame. Points farther than max_dist from every camera
    position are dropped (badly triangulated, almost-parallel rays)."""
    s, R, t = sim3
    P = s * points @ R.T + t
    cams = aligned_traj[:, :3, 3]
    d_min = np.full(len(P), np.inf)
    for i in range(0, len(cams), 200):                     # chunked nearest-camera distance
        d = np.linalg.norm(P[:, None, :] - cams[None, i:i + 200, :], axis=2)
        d_min = np.minimum(d_min, d.min(axis=1))
    keep = d_min < max_dist
    P = P[keep]
    print(f"[Eval] map: {keep.sum()} / {len(keep)} points within {max_dist} m of the trajectory")

    # PLY (ASCII): map points in gray, optimized camera positions in blue
    with open(out / "map_points.ply", "w") as f:
        n = len(P) + len(cams)
        f.write("ply\nformat ascii 1.0\n"
                f"element vertex {n}\n"
                "property float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                "end_header\n")
        for x, y, z in P:
            f.write(f"{x:.4f} {y:.4f} {z:.4f} 140 140 140\n")
        for x, y, z in cams:
            f.write(f"{x:.4f} {y:.4f} {z:.4f} 42 111 219\n")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, (i, j, lab) in zip(axes, [(0, 1, "top view (x-y)"), (0, 2, "side view (x-z)")]):
        ax.scatter(P[:, i], P[:, j], s=1, color="#9a9a9a", alpha=0.5, label="map points")
        ax.plot(gt[:, i, 3], gt[:, j, 3], color=COLORS["gt"], lw=1.5, label="ground truth")
        ax.plot(cams[:, i], cams[:, j], color=COLORS["optimized"], lw=1.2, label="optimized")
        ax.set_xlabel("xyz"[i] + " [m]")
        ax.set_ylabel("xyz"[j] + " [m]")
        ax.set_title(lab)
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(alpha=0.25)
    axes[0].legend(loc="best", frameon=False, markerscale=6)
    fig.suptitle("Reconstructed map and trajectory (aligned to the ground truth)")
    fig.tight_layout()
    fig.savefig(out / "map.png", dpi=150)
    plt.close(fig)



def show_map_3d(output_dir: str, open_browser: bool = True):
    """Interactive 3D view of the reconstructed map, in meters in the
    ground-truth frame: map points (gray), optimized trajectory (blue) and
    ground truth (black). Written as a self-contained HTML page (plotly) and
    opened in the web browser: no OpenGL window, so it works in VMs and on
    any desktop, and the file can be shared or attached to the report.
    Reads the files written by evaluate_trajectories."""
    out = Path(output_dir)
    try:
        import plotly.graph_objects as go
    except ImportError:
        print("[Viewer] plotly not installed (pip install plotly): open map_points.ply with MeshLab instead")
        return

    traj = np.load(out / "trajectories_aligned.npz")
    est = traj["optimized_aligned"][:, :3, 3]
    gt = traj["gt"][:, :3, 3]
    points = _read_ply_map_points(out / "map_points.ply")

    fig = go.Figure([
        go.Scatter3d(x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="markers",
                     marker=dict(size=1.5, color="#9a9a9a", opacity=0.6), name="map points"),
        go.Scatter3d(x=gt[:, 0], y=gt[:, 1], z=gt[:, 2], mode="lines",
                     line=dict(color=COLORS["gt"], width=4), name="ground truth"),
        go.Scatter3d(x=est[:, 0], y=est[:, 1], z=est[:, 2], mode="lines",
                     line=dict(color=COLORS["optimized"], width=4), name="optimized"),
    ])
    fig.update_layout(
        title="FactorVO - reconstructed map (aligned to the ground truth, meters)",
        scene=dict(aspectmode="data", xaxis_title="x [m]", yaxis_title="y [m]", zaxis_title="z [m]"),
        legend=dict(itemsizing="constant"),
        margin=dict(l=0, r=0, t=40, b=0),
    )
    html_path = out / "map_3d.html"
    fig.write_html(html_path, include_plotlyjs=True)     # self-contained, works offline
    print(f"[Viewer] 3D map saved in {html_path}")
    if open_browser:
        import webbrowser
        webbrowser.open(html_path.resolve().as_uri())


def _read_ply_map_points(path: Path) -> np.ndarray:
    """Map points (gray vertices) from the ASCII PLY written by _save_map;
    the blue vertices are the camera positions and are skipped."""
    with open(path) as f:
        lines = f.read().splitlines()
    start = lines.index("end_header") + 1
    data = np.array([l.split() for l in lines[start:] if l.strip()], dtype=np.float64)
    return data[data[:, 5] < 150, :3]                     # blue channel: 140 gray, 219 cameras
