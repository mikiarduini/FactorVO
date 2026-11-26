from pathlib import Path
import cv2
import numpy as np
from tqdm import tqdm
from src.dataset import read_grayscale_undistorted, undistorted_valid_mask


class FrontendTracker:
    """FAST corners tracked with pyramidal KLT optical flow.

    Changes w.r.t. the baseline:
    - new corners are detected only away from the points already tracked
      (mask), so the same physical point does not get several IDs;
    - corners are selected by FAST response with a minimum distance between
      them, giving a spatially spread set, capped at max_features;
    - forward-backward KLT check and out-of-image rejection remove bad tracks;
    - no detection near the image border or in invalid (black) undistorted areas.
    """

    def __init__(self, cfg: dict):
        self.min_features = cfg["min_features"]
        self.max_features = cfg.get("max_features", 2 * cfg["min_features"])
        self.min_distance = cfg.get("min_distance_px", 10)
        self.fb_thresh = cfg.get("fb_thresh_px", 1.0)
        self.border = cfg.get("border_px", 10)
        self.valid_mask = None          # set in extract_and_cache (depends on K, dist)
        self.fast = cv2.FastFeatureDetector_create(
            threshold=cfg["fast_threshold"], nonmaxSuppression=True
        )
        self.lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        self.next_feature_id = 0

    # ------------------------------------------------------------------ #
    # Detection
    # ------------------------------------------------------------------ #
    def _detect_new_features(self, img: np.ndarray, existing_pts: np.ndarray, n_max: int):
        """Detect up to n_max FAST corners at least min_distance away from
        existing_pts and from each other (strongest response first)."""
        empty = (np.empty((0, 1, 2), dtype=np.float32), [])
        if n_max <= 0:
            return empty

        # start from the valid area of the undistorted image (no black corners,
        # no border_px-wide band along the edges)
        mask = self.valid_mask.copy()
        for x, y in existing_pts.reshape(-1, 2):
            cv2.circle(mask, (int(round(x)), int(round(y))), self.min_distance, 0, -1)

        keypoints = self.fast.detect(img, mask)
        keypoints = sorted(keypoints, key=lambda kp: kp.response, reverse=True)

        new_pts, new_ids = [], []
        for kp in keypoints:
            x, y = kp.pt
            xi, yi = int(round(x)), int(round(y))
            if mask[yi, xi] == 0:               # too close to an accepted/tracked point
                continue
            new_pts.append([x, y])
            new_ids.append(self.next_feature_id)
            self.next_feature_id += 1
            cv2.circle(mask, (xi, yi), self.min_distance, 0, -1)
            if len(new_pts) >= n_max:
                break

        if not new_pts:
            return empty
        return np.array(new_pts, dtype=np.float32).reshape(-1, 1, 2), new_ids

    # ------------------------------------------------------------------ #
    # Tracking
    # ------------------------------------------------------------------ #
    def _track(self, prev_img, img, prev_pts):
        """KLT forward + backward; keep tracks with consistent round trip."""
        if len(prev_pts) == 0:
            return prev_pts, np.zeros(0, dtype=bool)
        next_pts, st_fw, _ = cv2.calcOpticalFlowPyrLK(prev_img, img, prev_pts, None, **self.lk_params)
        back_pts, st_bw, _ = cv2.calcOpticalFlowPyrLK(img, prev_img, next_pts, None, **self.lk_params)

        fb_err = np.linalg.norm((prev_pts - back_pts).reshape(-1, 2), axis=1)
        h, w = img.shape[:2]
        x, y = next_pts.reshape(-1, 2).T
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        xi = np.clip(np.round(x).astype(int), 0, w - 1)
        yi = np.clip(np.round(y).astype(int), 0, h - 1)
        inside &= self.valid_mask[yi, xi] > 0          # not in the border band / invalid areas

        good = (st_fw.ravel() == 1) & (st_bw.ravel() == 1) & (fb_err < self.fb_thresh) & inside
        return next_pts, good

    def extract_and_cache(self, sequence: dict, save_path: Path):
        image_files = sequence["image_files"]
        K, dist_coeffs = sequence["K"], sequence["dist_coeffs"]
        tracks_per_frame = []

        prev_img = read_grayscale_undistorted(image_files[0], K, dist_coeffs)
        h, w = prev_img.shape[:2]
        self.valid_mask = undistorted_valid_mask(K, dist_coeffs, (w, h), erode_px=self.border)
        prev_pts, prev_ids = self._detect_new_features(
            prev_img, np.empty((0, 1, 2), np.float32), self.max_features
        )
        tracks_per_frame.append({pid: tuple(pt.ravel()) for pid, pt in zip(prev_ids, prev_pts)})

        for fname in tqdm(image_files[1:], desc="Frontend tracking"):
            frame = read_grayscale_undistorted(fname, K, dist_coeffs)
            next_pts, good = self._track(prev_img, frame, prev_pts)

            good_new = next_pts[good].reshape(-1, 1, 2)
            good_ids = [pid for pid, g in zip(prev_ids, good) if g]

            if len(good_new) < self.min_features:
                new_pts, new_ids = self._detect_new_features(
                    frame, good_new, self.max_features - len(good_new)
                )
                if len(new_pts) > 0:
                    good_new = np.vstack([good_new, new_pts])
                    good_ids.extend(new_ids)

            tracks_per_frame.append({pid: tuple(pt.ravel()) for pid, pt in zip(good_ids, good_new)})
            prev_img = frame
            prev_pts = good_new.reshape(-1, 1, 2).astype(np.float32)
            prev_ids = good_ids

        self._save_cache(tracks_per_frame, save_path)
        return tracks_per_frame

    @staticmethod
    def _save_cache(tracks_per_frame: list, save_path: Path):
        save_path.parent.mkdir(parents=True, exist_ok=True)
        frame_indices, point_ids, coords = [], [], []
        for f_idx, frame_dict in enumerate(tracks_per_frame):
            for pid, (u, v) in frame_dict.items():
                frame_indices.append(f_idx)
                point_ids.append(pid)
                coords.append([u, v])

        np.savez_compressed(
            save_path,
            num_frames=len(tracks_per_frame),
            frame_indices=np.array(frame_indices, dtype=np.int32),
            point_ids=np.array(point_ids, dtype=np.int32),
            coords=np.array(coords, dtype=np.float32),
        )
        print(f"Cache saved in {save_path}")

    @staticmethod
    def load_cache(cache_path: Path) -> list:
        data = np.load(cache_path)
        num_frames = int(data["num_frames"])
        tracks_per_frame = [{} for _ in range(num_frames)]
        for f_idx, pid, (u, v) in zip(data["frame_indices"], data["point_ids"], data["coords"]):
            tracks_per_frame[int(f_idx)][int(pid)] = (float(u), float(v))
        return tracks_per_frame
