"""Keyframe selection.

At 20 Hz consecutive frames are almost identical: optimizing all of them in
the bundle adjustment multiplies the size of the problem without adding
information. Only a subset of frames (keyframes) enters the BA; the poses of
the other frames are recovered afterwards (see backend_gtsam.py).

The selection only uses the 2D tracks, so it can run before the BA.
"""

from collections import Counter

import numpy as np


def select_keyframes(tracks_per_frame: list, j_init: int, cfg: dict) -> list:
    """Return the sorted list of keyframe indices.

    Frame k becomes a keyframe (w.r.t. the last keyframe L) when at least one
    of these holds:
      - median optical flow of the tracks shared with L > kf_max_flow_px
        (enough motion / parallax since L);
      - fraction of L's tracks still visible in k < kf_min_track_ratio
        (the view is changing: new points must be anchored to a keyframe);
      - k - L >= kf_max_gap (upper bound on the gap, e.g. slow motion).
    Frame 0, the initialization frame j_init and the last frame are always
    keyframes.

    kf_min_track_length (default 1 = original behaviour, every point counts):
    the fraction above is computed only on the tracks of L that last at least
    this many frames in total.
    - FAST+KLT: a corner is followed frame by frame until it is lost, so the
      tracks are long (median ~17 frames) and the original ratio works.
    - SuperPoint+LightGlue: every frame re-detects its keypoints; many are never
      matched (they appear in one frame only) and most of the matched ones live
      only 2-3 frames. Counted in L's tracks, these points "die" almost at once,
      the ratio falls below kf_min_track_ratio after 1-2 frames and almost every
      frame becomes a keyframe (2139 out of 2240 on V2_01). Counting only the
      long tracks makes the ratio measure, as intended, how much of the stable
      structure seen from L is still visible.
    The track length uses the whole cached sequence: the selection runs offline
    on the tracks produced by the frontend, before the bundle adjustment.
    """
    n = len(tracks_per_frame)
    min_len = int(cfg.get("kf_min_track_length", 1))
    if min_len > 1:
        # track length = number of frames in which each point id appears
        track_len = Counter(pid for frame in tracks_per_frame for pid in frame)
    keyframes = [0]
    last = 0
    for k in range(1, n):
        if k == j_init or k == n - 1:
            keyframes.append(k)
            last = k
            continue

        ids_last = tracks_per_frame[last]
        ids_k = tracks_per_frame[k]
        common = [pid for pid in ids_k if pid in ids_last]
        if min_len > 1:
            # only the long tracks of L, in the numerator and in the denominator
            n_last = sum(1 for pid in ids_last if track_len[pid] >= min_len)
            n_common = sum(1 for pid in common if track_len[pid] >= min_len)
        else:
            n_last, n_common = len(ids_last), len(common)
        ratio = n_common / max(n_last, 1)
        if common:
            flow = np.median([
                np.hypot(ids_k[pid][0] - ids_last[pid][0], ids_k[pid][1] - ids_last[pid][1])
                for pid in common
            ])
        else:
            flow = np.inf

        if (flow > cfg["kf_max_flow_px"]
                or ratio < cfg["kf_min_track_ratio"]
                or k - last >= cfg["kf_max_gap"]):
            keyframes.append(k)
            last = k

    print(f"[Keyframes] {len(keyframes)} keyframes out of {n} frames "
          f"(1 every {n / len(keyframes):.1f} frames on average)")
    return keyframes
