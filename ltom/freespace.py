"""
LiDAR Free-Space & Occlusion-Shadow Visibility Module (ltom/freespace.py).

Compresses raw KITTI Velodyne sweeps into a compact `(2, 24, 180)` float16 polar
range image (`ch0 = r_min`, `ch1 = r_max`, ~8.6 KB/frame) cached once per sequence
as `<det_cache>/<seq>_rimg.npz`.

At runtime (`query_boxes_freespace_torch`), evaluates 9 LiDAR rays per candidate
3D box on GPU in `< 0.2 ms/frame` via `F.grid_sample` and returns 4 learned-head
physics features:
    0. `frac_inside`:             rays terminating inside the box (weak LiDAR hits)
    1. `frac_occluded_in_front`:  rays blocked closer than the box (occlusion shadow)
    2. `frac_free_space_violation`: rays passing THROUGH the box to hit behind it (empty space!)
    3. `has_lidar`:               `1.0` when range image is valid, `0.0` fallback
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .detection_cache import DetectionCache
from .kitti_tracking import TrackingPaths, load_points

RIMG_H = 24
RIMG_W = 180
AZ_MIN = -math.pi / 2.0
AZ_MAX = math.pi / 2.0
EL_MIN = -0.42
EL_MAX = 0.08
R_EMPTY = 100.0


def empty_range_image() -> np.ndarray:
    """Return an empty `(2, RIMG_H, RIMG_W)` float32 range image (`r_min=100, r_max=0`)."""
    out = np.zeros((2, RIMG_H, RIMG_W), dtype=np.float32)
    out[0].fill(R_EMPTY)
    return out


def points_to_range_image(points: np.ndarray) -> np.ndarray:
    """Project raw LiDAR `(N, >=3)` points to compact `(2, 24, 180)` float16 `[r_min, r_max]`."""
    r_min = np.full((RIMG_H, RIMG_W), R_EMPTY, dtype=np.float32)
    r_max = np.zeros((RIMG_H, RIMG_W), dtype=np.float32)

    if points is not None and len(points) > 0:
        pts = np.asarray(points, dtype=np.float32)
        front = pts[:, 0] > 0.5
        if np.any(front):
            pts = pts[front]
            x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
            r = np.hypot(x, y)
            az = np.arctan2(y, x)
            el = np.arctan2(z, np.maximum(r, 1e-3))
            fov = (az >= AZ_MIN) & (az <= AZ_MAX) & (el >= EL_MIN) & (el <= EL_MAX)
            if np.any(fov):
                r_v, az_v, el_v = r[fov], az[fov], el[fov]
                ai = np.clip(np.round((az_v - AZ_MIN) / (AZ_MAX - AZ_MIN) * (RIMG_W - 1)).astype(np.int64), 0, RIMG_W - 1)
                ei = np.clip(np.round((el_v - EL_MIN) / (EL_MAX - EL_MIN) * (RIMG_H - 1)).astype(np.int64), 0, RIMG_H - 1)
                np.minimum.at(r_min, (ei, ai), r_v)
                np.maximum.at(r_max, (ei, ai), r_v)

    return np.stack([r_min, r_max], axis=0).astype(np.float16)


class RangeImageCache:
    """Fast per-sequence `.npz` cache of compact `(2, 24, 180)` float16 LiDAR range images."""

    def __init__(self, cache_dir: str):
        self.cache_dir = cache_dir
        self._mem: Dict[str, Tuple[Dict[int, int], np.ndarray]] = {}

    def path(self, seq: str) -> str:
        return os.path.join(self.cache_dir, f'{seq}_rimg.npz')

    def has(self, seq: str) -> bool:
        return os.path.exists(self.path(seq))

    def ensure_sequence(self, seq: str, paths: TrackingPaths, frames: Sequence[int]) -> bool:
        """Load `<seq>_rimg.npz` if present, or build once from `paths.velodyne` if available."""
        p = self.path(seq)
        if os.path.exists(p):
            return True
        if paths.velodyne is None:
            return False

        valid_frames = [int(f) for f in sorted(frames) if os.path.exists(paths.lidar_file(seq, int(f)))]
        if not valid_frames:
            return False

        rimgs = np.empty((len(valid_frames), 2, RIMG_H, RIMG_W), dtype=np.float16)
        for i, f in enumerate(valid_frames):
            rimgs[i] = points_to_range_image(load_points(paths.lidar_file(seq, f)))

        os.makedirs(self.cache_dir, exist_ok=True)
        tmp = f'{p}.{os.getpid()}.tmp.npz'
        np.savez_compressed(tmp, frames=np.asarray(valid_frames, dtype=np.int64), rimgs=rimgs)
        os.replace(tmp, p)
        return True

    def load_sequence(self, seq: str) -> Optional[Tuple[Dict[int, int], np.ndarray]]:
        if seq in self._mem:
            return self._mem[seq]
        p = self.path(seq)
        if not os.path.exists(p):
            return None
        with np.load(p, allow_pickle=False) as d:
            frames = d['frames']
            rimgs = d['rimgs']
        fmap = {int(f): idx for idx, f in enumerate(frames.tolist())}
        self._mem[seq] = (fmap, rimgs)
        return self._mem[seq]

    def get(self, seq: str, frame: int) -> Tuple[np.ndarray, bool]:
        entry = self.load_sequence(seq)
        if entry is None:
            return empty_range_image(), False
        fmap, rimgs = entry
        idx = fmap.get(int(frame))
        if idx is None:
            return empty_range_image(), False
        return rimgs[idx].astype(np.float32), True


def query_boxes_freespace_torch(
    boxes: torch.Tensor,
    range_img: torch.Tensor,
    range_valid: torch.Tensor,
) -> torch.Tensor:
    """
    GPU-vectorized LiDAR free-space & occlusion visibility query for `(B, M, 7)` boxes.

    Args:
        boxes:       `(B, M, 7)` `[x, y, z, l, w, h, yaw]` in current LiDAR frame
        range_img:   `(B, 2, 24, 180)` float32 `[r_min, r_max]`
        range_valid: `(B,)` bool

    Returns:
        `(B, M, 4)` float32 `[frac_inside, frac_occluded_in_front, frac_free_space_violation, has_lidar]`
    """
    B, M, _ = boxes.shape
    device, dtype = boxes.device, boxes.dtype
    if not bool(range_valid.any()):
        return torch.zeros((B, M, 4), dtype=dtype, device=device)

    # 3x3 grid across box width x height centered at center-x
    ly_off = boxes.new_tensor([-0.35, 0.0, 0.35, -0.35, 0.0, 0.35, -0.35, 0.0, 0.35]).view(1, 1, 9)
    lz_off = boxes.new_tensor([-0.25, -0.25, -0.25, 0.0, 0.0, 0.0, 0.25, 0.25, 0.25]).view(1, 1, 9)

    cx = boxes[..., 0:1]
    cy = boxes[..., 1:2]
    cz = boxes[..., 2:3]
    l = boxes[..., 3:4].clamp(min=0.5)
    w = boxes[..., 4:5].clamp(min=0.5)
    h = boxes[..., 5:6].clamp(min=0.5)
    yaw = boxes[..., 6:7]
    cyaw, syaw = torch.cos(yaw), torch.sin(yaw)

    dy_loc = ly_off * w
    px = cx - syaw * dy_loc
    py = cy + cyaw * dy_loc
    pz = cz + lz_off * h

    r_pt = torch.hypot(px, py)
    az = torch.atan2(py, torch.where(px >= 0.0, px.clamp(min=1e-3), px.clamp(max=-1e-3)))
    el = torch.atan2(pz, r_pt.clamp(min=1e-3))

    u_az = (2.0 * (az - AZ_MIN) / (AZ_MAX - AZ_MIN) - 1.0).clamp(-1.0, 1.0)
    u_el = (2.0 * (el - EL_MIN) / (EL_MAX - EL_MIN) - 1.0).clamp(-1.0, 1.0)
    grid = torch.stack([u_az, u_el], dim=-1)  # (B, M, 9, 2): grid_sample expects (x=W, y=H)

    sampled = F.grid_sample(range_img.to(dtype), grid, mode='nearest', padding_mode='zeros', align_corners=True)
    r_min_s = sampled[:, 0]  # (B, M, 9)
    r_max_s = sampled[:, 1]  # (B, M, 9)

    r_half = 0.5 * (torch.cos(yaw - az).abs() * l + torch.sin(yaw - az).abs() * w)
    in_fov = (px > 0.5) & (az >= AZ_MIN) & (az <= AZ_MAX) & (el >= EL_MIN) & (el <= EL_MAX)
    r_lo = (r_pt - r_half - 0.30).clamp(min=0.0)
    r_hi = r_pt + r_half + 0.30

    is_inside = in_fov & (((r_min_s >= r_lo) & (r_min_s <= r_hi)) | ((r_max_s >= r_lo) & (r_max_s <= r_hi)))
    is_occ_front = in_fov & (r_min_s < r_lo - 0.05)
    is_free_viol = in_fov & (r_min_s > r_hi + 0.15) & (r_min_s < 90.0)

    denom = in_fov.to(dtype).sum(dim=-1).clamp(min=1.0)
    frac_inside = is_inside.to(dtype).sum(dim=-1) / denom
    frac_occ_front = is_occ_front.to(dtype).sum(dim=-1) / denom
    frac_free_viol = is_free_viol.to(dtype).sum(dim=-1) / denom
    has_lidar = range_valid.view(B, 1).expand(B, M).to(dtype)

    feats = torch.stack([frac_inside, frac_occ_front, frac_free_viol, has_lidar], dim=-1)
    return feats * range_valid.view(B, 1, 1).to(dtype)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description='Pre-cache compact polar LiDAR range images (<seq>_rimg.npz).')
    ap.add_argument('--root', required=True)
    ap.add_argument('--det_cache', required=True)
    ap.add_argument('--split', default='training')
    ap.add_argument('--hf_upload', action='store_true')
    args = ap.parse_args(argv)

    paths = TrackingPaths.discover(args.root, split=args.split, require_velodyne=False)
    det_cache = DetectionCache(args.det_cache)
    rimg_cache = RangeImageCache(args.det_cache)

    autosave = None
    if args.hf_upload:
        try:
            sys.path.insert(0, '/kaggle/working')
            import kaggle_autosave as autosave
            autosave.setup()
            for rf in autosave.remote_files():
                if rf.startswith(f'ltom_cache/{args.split}/') and rf.endswith('_rimg.npz'):
                    dst = os.path.join(args.det_cache, os.path.basename(rf))
                    if not os.path.exists(dst):
                        autosave.download(rf, dst)
        except Exception as e:
            print(f'[FreeSpace] HF sync disabled: {e}', flush=True)
            autosave = None

    seqs = det_cache.sequences()
    built = 0
    for seq in seqs:
        existed = rimg_cache.has(seq)
        frames = sorted(det_cache.load(seq).keys())
        ok = rimg_cache.ensure_sequence(seq, paths, frames)
        if ok and not existed:
            built += 1
            if autosave is not None:
                autosave.upload(rimg_cache.path(seq), f'ltom_cache/{args.split}/{seq}_rimg.npz')
    print(f'[FreeSpace] Range-image cache ready for {sum(rimg_cache.has(s) for s in seqs)}/{len(seqs)} seqs (newly built={built}).', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
