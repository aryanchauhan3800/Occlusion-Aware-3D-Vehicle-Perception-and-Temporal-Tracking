"""
On-disk format for cached CenterPoint detections (one file per sequence):

    <cache_dir>/<seq>.npz
        dets         (M, 9) float32  [x, y, z, l, w, h, yaw, score, class_id]   (LiDAR frame of its own sweep)
        frame        (M,)   int32    frame index of each detection
        frames_run   (F,)   int32    every frame the detector was run on (frames with 0 dets are still listed)
    <cache_dir>/meta.json            checkpoint, thresholds, class names, ...

class_id is 0-based in CLASS_NAMES order (Car=0, Pedestrian=1, Cyclist=2).
"""
from __future__ import annotations

import json
import os
from typing import Dict, Optional

import numpy as np

DET_COLUMNS = ('x', 'y', 'z', 'l', 'w', 'h', 'yaw', 'score', 'class_id')
EMPTY_DETS = np.zeros((0, 9), dtype=np.float32)


def save_sequence(cache_dir: str, seq: str, per_frame: Dict[int, np.ndarray]) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    frames = sorted(per_frame)
    dets = [per_frame[f] for f in frames]
    frame_col = [np.full(len(d), f, dtype=np.int32) for f, d in zip(frames, dets)]
    out = os.path.join(cache_dir, f'{seq}.npz')
    tmp = out + '.tmp.npz'
    np.savez_compressed(
        tmp,
        dets=np.concatenate(dets).astype(np.float32) if dets else EMPTY_DETS,
        frame=np.concatenate(frame_col) if frame_col else np.zeros(0, np.int32),
        frames_run=np.asarray(frames, dtype=np.int32),
    )
    os.replace(tmp, out)  # atomic: a killed session never leaves a half-written cache
    return out


def save_meta(cache_dir: str, meta: dict):
    os.makedirs(cache_dir, exist_ok=True)
    with open(os.path.join(cache_dir, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)


def load_meta(cache_dir: str) -> dict:
    p = os.path.join(cache_dir, 'meta.json')
    return json.load(open(p)) if os.path.exists(p) else {}


class DetectionCache:
    """Random access to cached detections: cache[seq][frame] -> (N, 9) float32."""

    def __init__(self, cache_dir: str):
        self.cache_dir = cache_dir
        self.meta = load_meta(cache_dir)
        self._seqs: Dict[str, Dict[int, np.ndarray]] = {}

    def sequences(self):
        return sorted(
            f[:-4]
            for f in os.listdir(self.cache_dir)
            if f.endswith('.npz') and not f.endswith('.tmp.npz') and not f.endswith('_rimg.npz')
        )

    def has(self, seq: str) -> bool:
        return os.path.exists(os.path.join(self.cache_dir, f'{seq}.npz'))

    def load(self, seq: str) -> Dict[int, np.ndarray]:
        if seq not in self._seqs:
            z = np.load(os.path.join(self.cache_dir, f'{seq}.npz'))
            dets, frame = z['dets'], z['frame']
            order = np.argsort(frame, kind='stable')
            dets, frame = dets[order], frame[order]
            per = {int(f): EMPTY_DETS for f in z['frames_run']}
            if len(frame):
                uniq, starts = np.unique(frame, return_index=True)
                ends = np.append(starts[1:], len(frame))
                for f, a, b in zip(uniq, starts, ends):
                    per[int(f)] = dets[a:b]
            self._seqs[seq] = per
        return self._seqs[seq]

    def __getitem__(self, seq: str) -> Dict[int, np.ndarray]:
        return self.load(seq)

    def get(self, seq: str, frame: int) -> Optional[np.ndarray]:
        """None if the frame was never run (missing sweep / outside sequence)."""
        return self.load(seq).get(int(frame))
