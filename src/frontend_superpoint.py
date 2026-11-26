"""Neural-network frontend: SuperPoint keypoints matched with LightGlue.

Output format is identical to FrontendTracker (FAST+KLT): a list with one
dict {point_id: (u, v)} per frame, saved in the same .npz cache, so geometry,
keyframes and backend are unchanged.

How the tracks are built (the networks only match PAIRS of images):
  - SuperPoint detects keypoints + 256-D descriptors independently in every
    frame (no tracking: each frame gets a fresh set of keypoints);
  - LightGlue matches the keypoints of two frames; a geometric check (RANSAC
    on the fundamental matrix) removes matches inconsistent with a rigid motion;
  - a matched keypoint inherits the point id of its match (the track
    continues), an unmatched keypoint gets a new id.

Why an ANCHOR frame (and not only the previous frame):
  KLT follows the same pixel patch frame after frame, so a track lives as long
  as the point is visible. SuperPoint re-detects every frame and a point is not
  re-detected every time (it drops out of the top-N or below the threshold):
  with frame-to-frame matching only, ONE missed frame breaks the track and the
  point comes back with a new id. Measured on EuRoC V2_01 (first 150 frames):
  mean track length 2.8 frames, and only 10 tracks shared between frame 0 and
  frame 89 (KLT: ~100) -> the two-view initialization failed.
  Each frame k is therefore matched:
    1. with an anchor frame A (long-lived ids: a point missed in some frames
       is re-linked to its original id as long as it is matched with A);
    2. the keypoints still unmatched, with frame k-1 (continuity of the
       points that were born after A).
  A is moved to the current frame when fewer than anchor_min_match_ratio of
  its keypoints are found again (the view has changed too much).
  With this association: 140-280 tracks shared between frame 0 and 89.

torch / lightglue are imported lazily, so the FAST+KLT frontend does not
need them.
"""

from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from src.dataset import read_grayscale_undistorted, undistorted_valid_mask
from src.frontend import FrontendTracker


class SuperPointLightGlueTracker:

    def __init__(self, cfg: dict):
        import torch
        from lightglue import LightGlue, SuperPoint

        self.torch = torch
        sp_cfg = cfg.get("superpoint", {})
        lg_cfg = cfg.get("lightglue", {})

        # Device: "cpu" (default, reproducible), "cuda", or "auto" (cuda if available).
        # GPU and CPU do not give bit-identical results (different order of the
        # floating-point operations), so the reference results use the CPU.
        device = cfg.get("device", "cpu")
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        # Reproducibility: same output for the same input on the same machine.
        torch.manual_seed(0)
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.set_grad_enabled(False)                      # inference only

        # SuperPoint: a CNN that outputs, for every pixel, a "keypoint-ness"
        # score (detector head) and a descriptor (descriptor head).
        # - max_keypoints: keep the N highest scores (None = all above threshold);
        # - detection_threshold: minimum score of a keypoint;
        # - nms_radius: non-maximum suppression radius [px] (spacing of keypoints).
        self.extractor = SuperPoint(
            max_num_keypoints=sp_cfg.get("max_keypoints", 1024),
            detection_threshold=sp_cfg.get("detection_threshold", 0.0005),
            nms_radius=sp_cfg.get("nms_radius", 4),
        ).eval().to(self.device)

        # LightGlue: a transformer that matches two sets of keypoints using
        # their descriptors and positions (self- and cross-attention layers).
        # - depth_confidence / width_confidence: adaptive early stopping and
        #   point pruning (faster, -1 disables them);
        # - filter_threshold: minimum match confidence.
        self.matcher = LightGlue(
            features="superpoint",
            depth_confidence=lg_cfg.get("depth_confidence", 0.95),
            width_confidence=lg_cfg.get("width_confidence", 0.99),
            filter_threshold=lg_cfg.get("filter_threshold", 0.1),
            flash=False,                                   # plain attention: deterministic on CPU
        ).eval().to(self.device)

        self.ransac_thresh = cfg.get("ransac_thresh_px", 1.0)
        self.anchor_ratio = cfg.get("anchor_min_match_ratio", 0.3)
        self.border = cfg.get("border_px", 10)
        self.valid_mask = None
        self.next_feature_id = 0

    # ------------------------------------------------------------------ #
    def _extract(self, img: np.ndarray) -> dict:
        """SuperPoint on one undistorted grayscale image (full resolution:
        resize=None keeps keypoint coordinates consistent with K).
        Keypoints in the border band / invalid undistorted area are removed."""
        t = self.torch.from_numpy(img).float()[None, None].to(self.device) / 255.0
        feats = self.extractor.extract(t, resize=None)
        kp = feats["keypoints"][0].cpu().numpy()
        xi = np.clip(np.round(kp[:, 0]).astype(int), 0, img.shape[1] - 1)
        yi = np.clip(np.round(kp[:, 1]).astype(int), 0, img.shape[0] - 1)
        keep = self.valid_mask[yi, xi] > 0
        keep_t = self.torch.from_numpy(keep).to(self.device)
        # LightGlue expects batched tensors: keep the batch dimension
        return {
            "keypoints": feats["keypoints"][:, keep_t],
            "keypoint_scores": feats["keypoint_scores"][:, keep_t],
            "descriptors": feats["descriptors"][:, keep_t],
            "image_size": feats["image_size"],
        }

    def _match(self, feats0: dict, feats1: dict) -> np.ndarray:
        """LightGlue matches + RANSAC check. Returns (M, 2) index pairs (i0, i1)."""
        out = self.matcher({"image0": feats0, "image1": feats1})
        matches = out["matches"][0].cpu().numpy()          # (M, 2)
        if len(matches) < 8:
            return matches
        p0 = feats0["keypoints"][0].cpu().numpy()[matches[:, 0]]
        p1 = feats1["keypoints"][0].cpu().numpy()[matches[:, 1]]
        # Geometric verification: matches must satisfy the epipolar constraint
        # x1^T F x0 = 0 of a rigid motion. LightGlue rarely makes mistakes, but
        # repetitive textures (e.g. the checkerboard-like mattress in V2_01) can
        # still produce wrong matches that would corrupt PnP and triangulation.
        _, mask = cv2.findFundamentalMat(p0, p1, cv2.FM_RANSAC, self.ransac_thresh, 0.999)
        if mask is None:
            return matches
        return matches[mask.ravel() > 0]

    # ------------------------------------------------------------------ #
    def extract_and_cache(self, sequence: dict, save_path: Path):
        image_files = sequence["image_files"]
        K, dist_coeffs = sequence["K"], sequence["dist_coeffs"]
        tracks_per_frame = []

        img = read_grayscale_undistorted(image_files[0], K, dist_coeffs)
        h, w = img.shape[:2]
        self.valid_mask = undistorted_valid_mask(K, dist_coeffs, (w, h), erode_px=self.border)

        prev_feats = self._extract(img)
        n0 = prev_feats["keypoints"].shape[1]
        prev_ids = np.arange(n0)
        self.next_feature_id = n0
        tracks_per_frame.append(self._to_dict(prev_feats, prev_ids))

        # Anchor frame (see module docstring): features and ids
        anchor_feats, anchor_ids = prev_feats, prev_ids
        anchor_is_prev = True
        n_matches, n_anchor_changes = [], 0
        for fname in tqdm(image_files[1:], desc="SuperPoint+LightGlue"):
            img = read_grayscale_undistorted(fname, K, dist_coeffs)
            feats = self._extract(img)
            n = feats["keypoints"].shape[1]

            # Every keypoint starts with a new id ...
            ids = np.arange(self.next_feature_id, self.next_feature_id + n)
            self.next_feature_id += n
            assigned = np.zeros(n, dtype=bool)

            # 1) ... inherits the id of its match in the anchor frame
            if not anchor_is_prev:
                m = self._match(anchor_feats, feats)
                ids[m[:, 1]] = anchor_ids[m[:, 0]]
                assigned[m[:, 1]] = True

            # 2) the keypoints still unmatched are matched with the previous frame;
            #    previous-frame points whose id is already used are skipped
            #    (no duplicate ids in the same frame)
            free = np.flatnonzero(~assigned)
            if len(free) >= 8:
                m = self._match(prev_feats, self._subset(feats, free))
                m = m[~np.isin(prev_ids[m[:, 0]], ids[assigned])]
                ids[free[m[:, 1]]] = prev_ids[m[:, 0]]

            # Fraction of the anchor keypoints found again in this frame
            found = np.isin(anchor_ids, ids).mean()
            if found < self.anchor_ratio:
                anchor_feats, anchor_ids = feats, ids
                n_anchor_changes += 1
                anchor_is_prev = True          # next frame: anchor == previous frame
            else:
                anchor_is_prev = False
            n_matches.append(int(np.isin(ids, prev_ids).sum()))

            tracks_per_frame.append(self._to_dict(feats, ids))
            prev_feats, prev_ids = feats, ids

        print(f"[SuperPoint+LightGlue] keypoints/frame {np.mean([len(t) for t in tracks_per_frame]):.0f}, "
              f"tracks continued from the previous frame {np.mean(n_matches):.0f} (min {np.min(n_matches)}), "
              f"anchor changes {n_anchor_changes}, device {self.device}")
        FrontendTracker._save_cache(tracks_per_frame, save_path)
        return tracks_per_frame

    def _subset(self, feats: dict, idx: np.ndarray) -> dict:
        """Features restricted to the keypoints idx (batch dimension kept)."""
        i = self.torch.as_tensor(idx, dtype=self.torch.long, device=self.device)
        return {
            "keypoints": feats["keypoints"][:, i],
            "keypoint_scores": feats["keypoint_scores"][:, i],
            "descriptors": feats["descriptors"][:, i],
            "image_size": feats["image_size"],
        }

    @staticmethod
    def _to_dict(feats: dict, ids: np.ndarray) -> dict:
        kp = feats["keypoints"][0].cpu().numpy()
        return {int(pid): (float(u), float(v)) for pid, (u, v) in zip(ids, kp)}

    # Same cache format as FAST+KLT
    load_cache = staticmethod(FrontendTracker.load_cache)
