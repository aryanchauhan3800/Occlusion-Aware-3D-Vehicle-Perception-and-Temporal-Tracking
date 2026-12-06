"""
Sequence-split KITTI Tracking Dataset, Chronological Clip Dataset & Streaming Iterator (ltom/dataset.py).

Zero-leakage split across the 21 official KITTI Tracking training sequences:
    TRAIN_SEQS (16): 0000, 0002, 0003, 0004, 0005, 0007, 0009, 0010,
                     0012, 0013, 0014, 0015, 0016, 0017, 0019, 0020
    VAL_SEQS   ( 5): 0001, 0006, 0008, 0011, 0018

No hand-written ghost spawner is used anywhere:
  - `LTOMClipDataset` yields chronological sequences of raw frame-t CenterPoint
    detections (top-100, score >= 0.05), exact OXTS `T_cur_from_prev` relative
    transforms, `dt_prev`, and frame GT targets (plus oracle `vis_gt_track_ids`
    used ONLY by `RecurrentLTOMLoss`, NEVER passed into `LTOMFormer`).
  - Training augmentation drops selected GT tracks across contiguous 1..5 frame
    streaks inside a clip so `LTOMFormer` learns multi-step occlusion coasting,
    ghost emission, duplicate suppression, and post-occlusion re-association.
  - `iter_streaming_sequences(dataset)` yields frames 0..max_f chronologically for
    streaming causal evaluation & diagnostics.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .detection_cache import EMPTY_DETS, DetectionCache
from .ego_pose_align import SequencePoses, align_boxes
from .freespace import RangeImageCache
from .ghosts import GhostConfig, default_ltom_token_config
from .kitti_tracking import (
    CLASS_TO_ID,
    TrackingPaths,
    detector_class,
    read_calib,
    read_labels,
    wrap_angle,
)
from .token_builder import RAW_DIM, TokenConfig, _select, encode_tokens

TRAIN_SEQS = (
    '0000', '0002', '0003', '0004', '0005', '0007', '0009', '0010',
    '0012', '0013', '0014', '0015', '0016', '0017', '0019', '0020',
)
VAL_SEQS = ('0001', '0006', '0008', '0011', '0018')


def get_split_sequences(split: str, available_seqs: Optional[Sequence[str]] = None) -> List[str]:
    if split == 'train':
        base = list(TRAIN_SEQS)
    elif split == 'val':
        base = list(VAL_SEQS)
    elif split == 'all':
        base = sorted(TRAIN_SEQS + VAL_SEQS)
    else:
        raise ValueError(f'Unknown split {split!r}; expected train, val, or all')
    if available_seqs is None:
        return base
    avail = set(available_seqs)
    return [s for s in base if s in avail]


@dataclass
class AugmentConfig:
    syn_occ_drop_prob: float = 0.25
    syn_occ_min_len: int = 1
    syn_occ_max_len: int = 8
    vis_xyz_jitter_std: float = 0.015
    vis_dim_jitter_std: float = 0.01
    vis_yaw_jitter_std: float = 0.01
    vis_score_jitter_std: float = 0.02


class SequenceGT:
    """GT tracks, ego-compensated BEV velocities, and future waypoints for one sequence."""

    def __init__(
        self,
        label_path: str,
        calib_path: str,
        poses_arr: np.ndarray,
        pc_range: Sequence[float] = (0.0, -40.0, -3.0, 70.4, 40.0, 1.0),
        frame_dt: float = 0.1,
        future_steps: int = 5,
    ):
        self.poses = poses_arr
        self.pc_range = tuple(float(v) for v in pc_range)
        self.frame_dt = float(frame_dt)
        self.future_steps = int(future_steps)

        calib = read_calib(calib_path)
        labels = read_labels(label_path, calib)

        self.by_frame: Dict[int, Dict[str, np.ndarray]] = {}
        self.by_frame_tid: Dict[int, Dict[int, Tuple[np.ndarray, int, int]]] = {}

        cls_ids = np.array([CLASS_TO_ID.get(detector_class(str(c)) or '', -1) for c in labels.cls], dtype=np.int64)
        valid = cls_ids >= 0
        frames = labels.frame[valid]
        tids = labels.track_id[valid]
        cids = cls_ids[valid]
        occs = labels.occluded[valid]
        boxes = labels.boxes_lidar[valid].astype(np.float32)

        for f in np.unique(frames):
            fi = int(f)
            m = frames == fi
            self.by_frame[fi] = {
                'boxes': boxes[m],
                'classes': cids[m],
                'track_ids': tids[m].astype(np.int64),
                'occluded': occs[m].astype(np.int64),
            }
            self.by_frame_tid[fi] = {
                int(tid): (b, int(cid), int(occ))
                for b, tid, cid, occ in zip(boxes[m], tids[m], cids[m], occs[m])
            }

    def frame_targets(self, t: int) -> Dict[str, np.ndarray]:
        """Return range-filtered GT at frame t with ego-compensated BEV velocity and future waypoints."""
        H = self.future_steps
        empty = {
            'gt_boxes': np.zeros((0, 7), dtype=np.float32),
            'gt_classes': np.zeros((0,), dtype=np.int64),
            'gt_track_ids': np.zeros((0,), dtype=np.int64),
            'gt_occluded': np.zeros((0,), dtype=np.int64),
            'gt_vel': np.zeros((0, 2), dtype=np.float32),
            'gt_vel_valid': np.zeros((0,), dtype=bool),
            'gt_future_xy': np.zeros((0, H, 2), dtype=np.float32),
            'gt_future_valid': np.zeros((0, H), dtype=bool),
        }
        entry = self.by_frame.get(int(t))
        if entry is None or len(entry['boxes']) == 0:
            return empty

        b = entry['boxes']
        r = self.pc_range
        in_range = (
            (b[:, 0] >= r[0]) & (b[:, 0] <= r[3]) &
            (b[:, 1] >= r[1]) & (b[:, 1] <= r[4]) &
            (b[:, 2] >= r[2] - 1.0) & (b[:, 2] <= r[5] + 1.0)
        )
        if not np.any(in_range):
            return empty

        gt_boxes = b[in_range]
        gt_classes = entry['classes'][in_range]
        gt_track_ids = entry['track_ids'][in_range]
        gt_occluded = entry['occluded'][in_range]

        G = len(gt_boxes)
        gt_vel = np.zeros((G, 2), dtype=np.float32)
        gt_vel_valid = np.zeros((G,), dtype=bool)
        gt_future_xy = np.zeros((G, H, 2), dtype=np.float32)
        gt_future_valid = np.zeros((G, H), dtype=bool)

        P = self.poses
        if 0 <= t < len(P):
            P_t_inv = np.linalg.inv(P[t])
            needed = [o for o in ([-1] + list(range(1, H + 1))) if 0 <= t + o < len(P) and (t + o) in self.by_frame_tid]
            aligned_tids: Dict[int, Dict[int, np.ndarray]] = {}
            for o in needed:
                s = t + o
                T_t_s = P_t_inv @ P[s]
                tmap = self.by_frame_tid[s]
                tids_s = list(tmap.keys())
                if tids_s:
                    arr = np.stack([tmap[k][0] for k in tids_s])
                    al = align_boxes(arr, T_t_s)
                    aligned_tids[o] = {k: al[idx, :2] for idx, k in enumerate(tids_s)}
                else:
                    aligned_tids[o] = {}

            for g, tid in enumerate(gt_track_ids):
                tid_int = int(tid)
                if tid_int < 0:
                    continue
                p_prev = aligned_tids.get(-1, {}).get(tid_int)
                p_next = aligned_tids.get(1, {}).get(tid_int)
                p_cur = gt_boxes[g, :2]
                if p_prev is not None and p_next is not None:
                    gt_vel[g] = (p_next - p_prev) / (2.0 * self.frame_dt)
                    gt_vel_valid[g] = True
                elif p_prev is not None:
                    gt_vel[g] = (p_cur - p_prev) / self.frame_dt
                    gt_vel_valid[g] = True
                elif p_next is not None:
                    gt_vel[g] = (p_next - p_cur) / self.frame_dt
                    gt_vel_valid[g] = True

                for h in range(1, H + 1):
                    p_fut = aligned_tids.get(h, {}).get(tid_int)
                    if p_fut is not None:
                        gt_future_xy[g, h - 1] = p_fut
                        gt_future_valid[g, h - 1] = True

        return {
            'gt_boxes': gt_boxes,
            'gt_classes': gt_classes,
            'gt_track_ids': gt_track_ids,
            'gt_occluded': gt_occluded,
            'gt_vel': gt_vel,
            'gt_vel_valid': gt_vel_valid,
            'gt_future_xy': gt_future_xy,
            'gt_future_valid': gt_future_valid,
        }


def _match_dets_to_gt_tids(
    dets_raw: np.ndarray,
    gt_boxes: np.ndarray,
    gt_classes: np.ndarray,
    gt_tids: np.ndarray,
    max_dist: float = 2.0,
) -> np.ndarray:
    """Tag each frame-t detection with its matched GT track ID (`-1` if unmatched; training loss use only)."""
    out = np.full(len(dets_raw), -1, dtype=np.int64)
    if len(dets_raw) == 0 or len(gt_boxes) == 0:
        return out
    for i, det in enumerate(dets_raw):
        c_d = int(round(float(det[8])))
        same = gt_classes == c_d
        if not np.any(same):
            continue
        dists = np.linalg.norm(gt_boxes[same, :2] - det[:2], axis=-1)
        best = int(np.argmin(dists))
        if dists[best] <= max_dist:
            tid = int(gt_tids[same][best])
            if tid >= 0:
                out[i] = tid
    return out


def _apply_vis_jitter(boxes: np.ndarray, rng: np.random.Generator, aug: AugmentConfig, min_score: float) -> np.ndarray:
    out = boxes.copy()
    if len(out) == 0:
        return out
    if aug.vis_xyz_jitter_std > 0:
        out[:, :3] += rng.normal(0.0, aug.vis_xyz_jitter_std, size=(len(out), 3)).astype(np.float32)
    if aug.vis_dim_jitter_std > 0:
        scale = np.exp(rng.normal(0.0, aug.vis_dim_jitter_std, size=(len(out), 3))).astype(np.float32)
        out[:, 3:6] = np.clip(out[:, 3:6] * scale, 0.2, None)
    if aug.vis_yaw_jitter_std > 0:
        out[:, 6] = wrap_angle(out[:, 6] + rng.normal(0.0, aug.vis_yaw_jitter_std, size=len(out))).astype(np.float32)
    if aug.vis_score_jitter_std > 0:
        out[:, 7] = np.clip(out[:, 7] + rng.normal(0.0, aug.vis_score_jitter_std, size=len(out)), min_score, 0.999).astype(np.float32)
    return out


def _encode_frame_detections(
    dets_raw: np.ndarray,
    gt_tids_per_det: Optional[np.ndarray],
    token_cfg: TokenConfig,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack valid frame detections into `(Nv, D)`, `(Nv, 9)`, `(Nv,)`, `(Nv,)` fixed arrays."""
    Nv = token_cfg.max_query
    D = token_cfg.token_dim
    vis_tokens = np.zeros((Nv, D), dtype=np.float32)
    vis_raw = np.zeros((Nv, RAW_DIM), dtype=np.float32)
    vis_mask = np.zeros((Nv,), dtype=bool)
    vis_gt_tids = np.full((Nv,), -1, dtype=np.int64)

    n = min(len(dets_raw), Nv)
    if n > 0:
        vis_raw[:n] = dets_raw[:n]
        vis_mask[:n] = True
        vis_tokens[:n] = encode_tokens(dets_raw[:n], 0.0, token_cfg)
        if gt_tids_per_det is not None:
            vis_gt_tids[:n] = gt_tids_per_det[:n]
    return vis_tokens, vis_raw, vis_mask, vis_gt_tids


class LTOMDataset(Dataset):
    """
    Sequence-indexed frame dataset on KITTI Tracking (used for listing `VAL_SEQS`/`TRAIN_SEQS`
    target evaluation frames, MoDAR baselines, and `iter_streaming_sequences`).
    """

    def __init__(
        self,
        root: str,
        det_cache: str,
        split: str = 'train',
        seqs: Optional[Sequence[str]] = None,
        token_cfg: Optional[TokenConfig] = None,
        ghost_cfg: Optional[GhostConfig] = None,
        aug_cfg: Optional[AugmentConfig] = None,
        training: bool = False,
        min_history: int = 1,
        future_steps: int = 5,
        seed: int = 42,
        require_velodyne: bool = False,
    ):
        self.paths = TrackingPaths.discover(root, split='training', require_velodyne=require_velodyne)
        assert self.paths.label_02 is not None, f'label_02 directory not found under {root}'
        self.cache = DetectionCache(det_cache)
        self.rimg_cache = RangeImageCache(det_cache)
        self.poses = SequencePoses(self.paths)
        self.token_cfg = token_cfg or default_ltom_token_config()
        self.ghost_cfg = ghost_cfg or GhostConfig(frame_dt=self.token_cfg.frame_dt)
        self.aug_cfg = aug_cfg or AugmentConfig()
        self.training = bool(training)
        self.future_steps = int(future_steps)
        self.rng = np.random.default_rng(seed)

        avail = [s for s in self.cache.sequences() if os.path.exists(os.path.join(self.paths.label_02, f'{s}.txt'))]
        self.seqs = list(seqs) if seqs is not None else get_split_sequences(split, avail)

        self.seq_gt: Dict[str, SequenceGT] = {}
        self.items: List[Tuple[str, int]] = []
        self.seq_frames: Dict[str, List[int]] = {}
        for s in self.seqs:
            if not self.cache.has(s):
                continue
            self.seq_gt[s] = SequenceGT(
                os.path.join(self.paths.label_02, f'{s}.txt'),
                os.path.join(self.paths.calib, f'{s}.txt'),
                self.poses(s),
                pc_range=self.token_cfg.pc_range,
                frame_dt=self.token_cfg.frame_dt,
                future_steps=self.future_steps,
            )
            P = self.poses(s)
            fr = [f for f in sorted(self.cache.load(s).keys()) if f < len(P)]
            if self.paths.velodyne is not None:
                self.rimg_cache.ensure_sequence(s, self.paths, fr)
            self.seq_frames[s] = fr
            frs = set(fr)
            for t in fr:
                hist = sum((t - k) in frs for k in range(1, self.token_cfg.K + 1))
                if hist >= min_history:
                    self.items.append((s, t))

    def __len__(self) -> int:
        return len(self.items)

    def _build_frame_sample(
        self,
        seq: str,
        t: int,
        prev_t: Optional[int],
        drop_tids: Optional[set] = None,
    ) -> Dict:
        tcfg = self.token_cfg
        per = self.cache.load(seq)
        P = self.poses(seq)
        sgt = self.seq_gt[seq]
        gt = sgt.frame_targets(t)

        raw_dets = _select(per.get(t, EMPTY_DETS), tcfg, tcfg.max_query, apply_range=False).astype(np.float32)
        vis_tids_all = _match_dets_to_gt_tids(raw_dets, gt['gt_boxes'], gt['gt_classes'], gt['gt_track_ids'])

        vis_tokens_orig, vis_raw_orig, vis_mask_orig, _ = _encode_frame_detections(raw_dets, vis_tids_all, tcfg)

        if self.training and drop_tids and len(raw_dets) > 0:
            keep = np.array([int(tid) not in drop_tids for tid in vis_tids_all], dtype=bool)
            dets_in = raw_dets[keep]
            tids_in = vis_tids_all[keep]
            if len(dets_in) > 0:
                dets_in = _apply_vis_jitter(dets_in, self.rng, self.aug_cfg, tcfg.min_score)
        elif self.training and len(raw_dets) > 0:
            dets_in = _apply_vis_jitter(raw_dets, self.rng, self.aug_cfg, tcfg.min_score)
            tids_in = vis_tids_all
        else:
            dets_in = raw_dets
            tids_in = vis_tids_all

        vis_tokens, vis_raw, vis_mask, vis_gt_tids = _encode_frame_detections(dets_in, tids_in, tcfg)

        if prev_t is not None and 0 <= prev_t < len(P) and 0 <= t < len(P):
            T_cur_from_prev = (np.linalg.inv(P[t]) @ P[prev_t]).astype(np.float32)
            dt_prev = float(max(1, t - prev_t) * tcfg.frame_dt)
        else:
            T_cur_from_prev = np.eye(4, dtype=np.float32)
            dt_prev = float(tcfg.frame_dt)

        rimg, rimg_valid = self.rimg_cache.get(seq, t)

        return {
            'seq': seq,
            'frame': int(t),
            'vis_tokens': vis_tokens,
            'vis_raw': vis_raw,
            'vis_mask': vis_mask,
            'vis_gt_track_ids': vis_gt_tids,
            'vis_raw_orig': vis_raw_orig,
            'vis_mask_orig': vis_mask_orig,
            'T_cur_from_prev': T_cur_from_prev,
            'dt_prev': np.float32(dt_prev),
            'range_img': rimg,
            'range_img_valid': np.bool_(rimg_valid),
            **gt,
        }

    def __getitem__(self, idx: int) -> Dict:
        seq, t = self.items[idx]
        frs = self.seq_frames[seq]
        pos = frs.index(t)
        prev_t = frs[pos - 1] if pos > 0 else None
        drop_tids: Optional[set] = None
        sample = self._build_frame_sample(seq, t, prev_t, drop_tids=drop_tids)
        return sample


def iter_streaming_sequences(dataset: LTOMDataset) -> Iterator[Tuple[str, int, bool, Dict, Dict]]:
    """
    Yield `(seq, frame_idx, is_eval_target, step_batch_1, frame_dict)` causally from
    first frame to last frame for each sequence in `dataset.seqs`.
    """
    prev_tr = dataset.training
    dataset.training = False
    target_set = set(dataset.items)
    try:
        for seq in dataset.seqs:
            frs = dataset.seq_frames.get(seq, [])
            prev_f: Optional[int] = None
            for f in frs:
                sample = dataset._build_frame_sample(seq, f, prev_f, drop_tids=None)
                prev_f = f
                is_eval = (seq, f) in target_set
                step_batch = ltom_collate([sample])
                yield seq, f, is_eval, step_batch, sample
    finally:
        dataset.training = prev_tr


class LTOMClipDataset(Dataset):
    """
    Chronological video-clip dataset for recurrent training of `LTOMFormer`.
    Each item is a contiguous `clip_len`-frame window `[f_0, ..., f_{L-1}]` from one drive.
    """

    def __init__(
        self,
        root: str,
        det_cache: str,
        split: str = 'train',
        seqs: Optional[Sequence[str]] = None,
        token_cfg: Optional[TokenConfig] = None,
        ghost_cfg: Optional[GhostConfig] = None,
        aug_cfg: Optional[AugmentConfig] = None,
        clip_len: int = 12,
        stride: int = 4,
        training: bool = True,
        future_steps: int = 5,
        seed: int = 42,
        require_velodyne: bool = False,
    ):
        self.base = LTOMDataset(
            root=root,
            det_cache=det_cache,
            split=split,
            seqs=seqs,
            token_cfg=token_cfg,
            ghost_cfg=ghost_cfg,
            aug_cfg=aug_cfg,
            training=training,
            min_history=1,
            future_steps=future_steps,
            seed=seed,
            require_velodyne=require_velodyne,
        )
        self.clip_len = int(clip_len)
        self.stride = int(stride)
        self.training = bool(training)
        self.clips: List[Tuple[str, List[int]]] = []
        for s in self.base.seqs:
            frs = self.base.seq_frames.get(s, [])
            if len(frs) < 2:
                continue
            if len(frs) <= self.clip_len:
                self.clips.append((s, frs))
            else:
                for start in range(0, len(frs) - self.clip_len + 1, self.stride):
                    self.clips.append((s, frs[start:start + self.clip_len]))
                # Ensure tail of sequence is covered
                tail_start = len(frs) - self.clip_len
                if tail_start > 0 and tail_start % self.stride != 0:
                    self.clips.append((s, frs[tail_start:]))

    @property
    def seqs(self) -> List[str]:
        return self.base.seqs

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, idx: int) -> Dict:
        seq, frames = self.clips[idx]
        self.base.training = self.training
        L = len(frames)

        # Pick multi-frame contiguous synthetic occlusion streaks across the clip
        drop_per_step: List[set] = [set() for _ in range(L)]
        if self.training and self.base.aug_cfg.syn_occ_drop_prob > 0 and L >= 3:
            sgt = self.base.seq_gt[seq]
            all_tids = set()
            for tau in range(1, L):
                entry = sgt.by_frame.get(frames[tau])
                if entry is not None:
                    all_tids.update(int(tid) for tid in entry['track_ids'] if int(tid) >= 0)
            rng = self.base.rng
            lo_len = max(1, self.base.aug_cfg.syn_occ_min_len)
            min_start = 2 if L >= 4 else 1
            hi_len = min(self.base.aug_cfg.syn_occ_max_len, max(lo_len, L - min_start))
            for tid in all_tids:
                if rng.random() < self.base.aug_cfg.syn_occ_drop_prob:
                    dur = int(rng.integers(lo_len, hi_len + 1))
                    start_tau = int(rng.integers(min_start, max(min_start + 1, L - dur + 1)))
                    for tau in range(start_tau, min(L, start_tau + dur)):
                        drop_per_step[tau].add(tid)

        steps = []
        prev_f: Optional[int] = None
        for tau, f in enumerate(frames):
            st = self.base._build_frame_sample(seq, f, prev_f, drop_tids=drop_per_step[tau])
            prev_f = f
            steps.append(st)

        return {'seq': seq, 'steps': steps}


def _pad_and_stack_gt(samples: List[Dict]) -> Dict[str, torch.Tensor]:
    B = len(samples)
    G_max = max(max(len(s['gt_boxes']) for s in samples), 1)
    H = samples[0]['gt_future_xy'].shape[1]

    gt_boxes = np.zeros((B, G_max, 7), dtype=np.float32)
    gt_classes = np.full((B, G_max), -1, dtype=np.int64)
    gt_track_ids = np.full((B, G_max), -1, dtype=np.int64)
    gt_occluded = np.full((B, G_max), -1, dtype=np.int64)
    gt_vel = np.zeros((B, G_max, 2), dtype=np.float32)
    gt_vel_valid = np.zeros((B, G_max), dtype=bool)
    gt_future_xy = np.zeros((B, G_max, H, 2), dtype=np.float32)
    gt_future_valid = np.zeros((B, G_max, H), dtype=bool)
    gt_mask = np.zeros((B, G_max), dtype=bool)

    for b, s in enumerate(samples):
        g = len(s['gt_boxes'])
        if g == 0:
            continue
        gt_boxes[b, :g] = s['gt_boxes']
        gt_classes[b, :g] = s['gt_classes']
        gt_track_ids[b, :g] = s['gt_track_ids']
        gt_occluded[b, :g] = s['gt_occluded']
        gt_vel[b, :g] = s['gt_vel']
        gt_vel_valid[b, :g] = s['gt_vel_valid']
        gt_future_xy[b, :g] = s['gt_future_xy']
        gt_future_valid[b, :g] = s['gt_future_valid']
        gt_mask[b, :g] = True

    return {
        'gt_boxes': torch.from_numpy(gt_boxes),
        'gt_classes': torch.from_numpy(gt_classes),
        'gt_track_ids': torch.from_numpy(gt_track_ids),
        'gt_occluded': torch.from_numpy(gt_occluded),
        'gt_vel': torch.from_numpy(gt_vel),
        'gt_vel_valid': torch.from_numpy(gt_vel_valid),
        'gt_future_xy': torch.from_numpy(gt_future_xy),
        'gt_future_valid': torch.from_numpy(gt_future_valid),
        'gt_mask': torch.from_numpy(gt_mask),
    }


def ltom_collate(samples: List[Dict]) -> Dict:
    """Collate single-step samples `(B, ...)`."""
    fixed_keys = (
        'vis_tokens', 'vis_raw', 'vis_mask', 'vis_gt_track_ids',
        'vis_raw_orig', 'vis_mask_orig', 'T_cur_from_prev', 'dt_prev',
        'range_img', 'range_img_valid',
    )
    out: Dict = {
        'seq': [s['seq'] for s in samples],
        'frame': torch.tensor([s['frame'] for s in samples], dtype=torch.long),
    }
    for k in fixed_keys:
        out[k] = torch.from_numpy(np.stack([s[k] for s in samples]))
    out.update(_pad_and_stack_gt(samples))
    return out


def ltom_clip_collate(clips: List[Dict]) -> Dict:
    """Collate a batch of `L`-step clips into `{'seq': ..., 'steps': [step_0_batch, ..., step_{L-1}_batch]}`."""
    min_len = min(len(c['steps']) for c in clips)
    steps = [ltom_collate([c['steps'][tau] for c in clips]) for tau in range(min_len)]
    return {'seq': [c['seq'] for c in clips], 'clip_len': min_len, 'steps': steps}
