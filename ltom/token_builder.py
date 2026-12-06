"""
Step 1c — Temporal token builder for the Learned Temporal Occlusion Module (LTOM).

For a target frame t and window K, every cached detection from frames
    online : s in [t-K, ..., t]       (T = K + 1 frames by default; K if include_current_in_memory=False)
    offline: s in [t-K, ..., t+K]     (T = 2K + 1 frames by default; 2K if include_current_in_memory=False)
is ego-motion-aligned into LiDAR frame t and encoded as one normalized 13-D token:

    [x, y, z, log l, log w, log h, sin(yaw), cos(yaw), score, onehot(class) (3), dt]   -> D = 13

    x, y, z  : aligned centre, scaled to ~[-1, 1] by the detector point-cloud range
    l, w, h  : log(dim / reference), ~0 for a typical car
    dt       : (s - t) / K   in [-1, 0] online, [-1, 1] offline

Output of `TokenBuilder.build(seq, t)` (NumPy; `collate` stacks to batch / torch tensors):

    query           (Nq, D)      tokens of frame t                (Cross-Attention queries Q)
    query_mask      (Nq,)  bool  True = valid token, False = pad
    query_pad_mask  (Nq,)  bool  True = pad (PyTorch MultiheadAttention convention)
    query_raw       (Nq, 9)      raw [x,y,z,l,w,h,yaw,score,cls] of frame t (frame-t LiDAR coords)
    memory          (T, Nm, D)   aligned window tokens (t-K..t online, t-K..t+K offline)
    memory_mask     (T, Nm) bool True = valid token, False = pad / missing sweep / out-of-bounds frame
    memory_pad_mask (T, Nm) bool True = pad (flatten via `flatten_memory()` for Cross-Attention K/V)
    memory_raw      (T, Nm, 9)   raw aligned boxes in frame-t LiDAR coords (for MoDAR-lite / losses)
    frame_offsets   (T,)   int   s - t for each window slot
    frame_valid     (T,)  bool   whether sweep s existed in the sequence
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from .detection_cache import DetectionCache
from .ego_pose_align import SequencePoses, align_boxes
from .kitti_tracking import CLASS_NAMES, TrackingPaths

RAW_DIM = 9
TOKEN_FIELDS = (
    'x_norm', 'y_norm', 'z_norm',
    'log_l', 'log_w', 'log_h',
    'sin_yaw', 'cos_yaw',
    'score',
    'is_car', 'is_pedestrian', 'is_cyclist',
    'dt_norm',
)


@dataclass
class TokenConfig:
    K: int = 5
    offline: bool = False                     # True -> t-K..t+K; False -> t-K..t
    include_current_in_memory: bool = True    # True -> window includes frame t (t-K..t / t-K..t+K)
    max_query: int = 100                      # = cache max_dets
    max_per_frame: int = 100                  # tokens kept per window frame (top-score)
    min_score: float = 0.05
    frame_dt: float = 0.1                     # KITTI 10 Hz
    pc_range: Sequence[float] = (0.0, -40.0, -3.0, 70.4, 40.0, 1.0)
    range_margin: float = 10.0                # drop aligned boxes > margin metres outside range
    dim_ref: Sequence[float] = (3.9, 1.6, 1.56)  # log(dim/ref); car-sized boxes -> ~0
    num_classes: int = len(CLASS_NAMES)

    @property
    def token_dim(self) -> int:
        return 3 + 3 + 2 + 1 + self.num_classes + 1

    def offsets(self) -> List[int]:
        past = list(range(-self.K, 0))
        cur = [0] if self.include_current_in_memory else []
        fut = list(range(1, self.K + 1)) if self.offline else []
        return past + cur + fut


def encode_tokens(dets: np.ndarray, dt_norm: float, cfg: TokenConfig) -> np.ndarray:
    """(N, 9) raw [x,y,z,l,w,h,yaw,score,cls] (already in target frame) -> (N, D) float32 tokens."""
    n = len(dets)
    out = np.zeros((n, cfg.token_dim), dtype=np.float32)
    if n == 0:
        return out
    r = np.asarray(cfg.pc_range, dtype=np.float32)
    lo, hi = r[:3], r[3:]
    out[:, 0:3] = (dets[:, 0:3] - lo) / (hi - lo) * 2.0 - 1.0
    out[:, 3:6] = np.log(np.clip(dets[:, 3:6], 1e-3, None) / np.asarray(cfg.dim_ref, dtype=np.float32))
    out[:, 6] = np.sin(dets[:, 6])
    out[:, 7] = np.cos(dets[:, 6])
    out[:, 8] = dets[:, 7]
    cls = np.clip(dets[:, 8].astype(np.int64), 0, cfg.num_classes - 1)
    out[np.arange(n), 9 + cls] = 1.0
    out[:, 9 + cfg.num_classes] = dt_norm
    return out


def _select(dets: np.ndarray, cfg: TokenConfig, limit: int, apply_range: bool) -> np.ndarray:
    if len(dets) == 0:
        return dets
    keep = dets[:, 7] >= cfg.min_score
    if apply_range:
        r, m = cfg.pc_range, cfg.range_margin
        keep &= (dets[:, 0] > r[0] - m) & (dets[:, 0] < r[3] + m) & (dets[:, 1] > r[1] - m) & (dets[:, 1] < r[4] + m)
    dets = dets[keep]
    return dets[np.argsort(-dets[:, 7], kind='stable')[:limit]]


class TokenBuilder:
    def __init__(self, cache: DetectionCache, poses: SequencePoses, cfg: Optional[TokenConfig] = None):
        self.cache, self.poses, self.cfg = cache, poses, cfg or TokenConfig()

    def frames(self, seq: str) -> List[int]:
        return sorted(self.cache[seq].keys())

    def build(self, seq: str, t: int) -> Dict[str, np.ndarray]:
        cfg = self.cfg
        D = cfg.token_dim
        per = self.cache[seq]
        P = self.poses(seq)
        if t not in per:
            raise KeyError(f'frame {t} of seq {seq} is not in the detection cache')

        q_raw = _select(per[t], cfg, cfg.max_query, apply_range=False).astype(np.float32)
        query = np.zeros((cfg.max_query, D), np.float32)
        query_raw = np.zeros((cfg.max_query, RAW_DIM), np.float32)
        query_mask = np.zeros(cfg.max_query, bool)
        query[:len(q_raw)] = encode_tokens(q_raw, 0.0, cfg)
        query_raw[:len(q_raw)] = q_raw
        query_mask[:len(q_raw)] = True

        offs = cfg.offsets()
        T, Nm = len(offs), cfg.max_per_frame
        memory = np.zeros((T, Nm, D), np.float32)
        memory_raw = np.zeros((T, Nm, RAW_DIM), np.float32)
        memory_mask = np.zeros((T, Nm), bool)
        frame_valid = np.zeros(T, bool)
        span = max(cfg.K * cfg.frame_dt, 1e-6)
        for i, o in enumerate(offs):
            s = t + o
            if s not in per or s < 0 or s >= len(P):
                continue  # before sequence start / beyond end / missing sweep -> fully padded slot
            frame_valid[i] = True
            dets = per[s]
            if len(dets) == 0:
                continue
            al = align_boxes(dets, np.linalg.inv(P[t]) @ P[s]).astype(np.float32) if s != t else dets.astype(np.float32)
            al = _select(al, cfg, Nm, apply_range=(s != t))
            n = len(al)
            memory[i, :n] = encode_tokens(al, (o * cfg.frame_dt) / span, cfg)
            memory_raw[i, :n] = al
            memory_mask[i, :n] = True

        return {
            'seq': seq,
            'frame': t,
            'query': query,
            'query_mask': query_mask,
            'query_pad_mask': ~query_mask,
            'query_raw': query_raw,
            'memory': memory,
            'memory_mask': memory_mask,
            'memory_pad_mask': ~memory_mask,
            'memory_raw': memory_raw,
            'frame_offsets': np.asarray(offs, np.int32),
            'frame_valid': frame_valid,
        }


def flatten_memory(sample_or_batch: Dict):
    """
    Flatten `(T, Nm, ...)` (single sample) or `(B, T, Nm, ...)` (batch) memory into
    `(T*Nm, ...)` or `(B, T*Nm, ...)` for 2-layer Cross-Attention `(K, V, key_padding_mask)`.
    Returns `(kv_tokens, kv_pad_mask, kv_raw)`.
    """
    mem = sample_or_batch['memory']
    pad = sample_or_batch['memory_pad_mask']
    raw = sample_or_batch['memory_raw']
    if mem.ndim == 3:
        T, Nm, D = mem.shape
        return mem.reshape(T * Nm, D), pad.reshape(T * Nm), raw.reshape(T * Nm, RAW_DIM)
    B, T, Nm, D = mem.shape
    return mem.reshape(B, T * Nm, D), pad.reshape(B, T * Nm), raw.reshape(B, T * Nm, RAW_DIM)


def collate(samples: List[Dict[str, np.ndarray]], to_torch: bool = False) -> Dict:
    """Stack a list of `build()` outputs into batch arrays (optionally torch tensors)."""
    keys = (
        'query', 'query_mask', 'query_pad_mask', 'query_raw',
        'memory', 'memory_mask', 'memory_pad_mask', 'memory_raw',
        'frame_offsets', 'frame_valid',
    )
    out = {'seq': [s['seq'] for s in samples], 'frame': np.array([s['frame'] for s in samples])}
    for k in keys:
        out[k] = np.stack([s[k] for s in samples])
    if to_torch:
        import torch
        out = {k: (torch.from_numpy(v) if isinstance(v, np.ndarray) else v) for k, v in out.items()}
    return out


def make_torch_dataset(builder: TokenBuilder, seqs: Optional[Sequence[str]] = None, min_history: int = 0):
    """torch Dataset over (seq, frame) pairs. `min_history` skips frames with fewer valid past frames."""
    from torch.utils.data import Dataset

    items = []
    for seq in (seqs or builder.cache.sequences()):
        fr = builder.frames(seq)
        frs = set(fr)
        for t in fr:
            if sum((t - k) in frs for k in range(1, builder.cfg.K + 1)) >= min_history:
                items.append((seq, t))

    class _TokenDataset(Dataset):
        def __len__(self):
            return len(items)

        def __getitem__(self, i):
            return builder.build(*items[i])

    ds = _TokenDataset()
    ds.items = items
    ds.collate_fn = lambda b: collate(b, to_torch=True)
    return ds


def main(argv=None):
    ap = argparse.ArgumentParser(description='Inspect temporal tokens for a cached sequence/frame.')
    ap.add_argument('--root', required=True, help='KITTI Tracking root')
    ap.add_argument('--det_cache', required=True, help='Directory of <seq>.npz cached detections')
    ap.add_argument('--split', default='training')
    ap.add_argument('--seq', default=None)
    ap.add_argument('--frame', type=int, default=10)
    ap.add_argument('--K', type=int, default=5)
    ap.add_argument('--offline', action='store_true')
    args = ap.parse_args(argv)

    paths = TrackingPaths.discover(args.root, args.split)
    cache = DetectionCache(args.det_cache)
    poses = SequencePoses(paths)
    seq = args.seq or cache.sequences()[0]
    tb = TokenBuilder(cache, poses, TokenConfig(K=args.K, offline=args.offline))
    s = tb.build(seq, args.frame)
    kv, kv_pad, _ = flatten_memory(s)
    print(f"seq={seq} frame={args.frame} | query valid={s['query_mask'].sum()}/{len(s['query_mask'])} "
          f"| memory shape={s['memory'].shape} valid={s['memory_mask'].sum()} | flat KV={kv.shape} pad={kv_pad.sum()}")
    print(f"offsets={s['frame_offsets'].tolist()} | frame_valid={s['frame_valid'].tolist()}")


if __name__ == '__main__':
    main()
