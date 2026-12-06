"""
Stage-2 MoDAR Baseline Suite: AB3DMOT 3D Kalman Filter + Table-2 Predictors (ltom/modar_baselines.py).

Implements MoDAR's exact 3-step temporal forecasting pipeline (Li et al., CVPR 2023,
Sec. 3.1, Sec. 4.1, and Table 2) on the exact same cached CenterPoint detections,
OXTS ego-poses, and KITTI Tracking splits used by `LTOMFormer`:

    1. `AB3DMOTKalmanTracker` (Weng & Kitani 2019 [47] in ego-compensated world frame):
       10-D Kalman state `[x, y, z, yaw, l, w, h, vx, vy, vz]`, 1-to-1 Hungarian association,
       up to `max_age = 15` (1.5 s) coasting horizon, 11-frame tracklet history buffer.
    2. Three MoDAR Table-2 trajectory predictors for coasted/future predictions:
       - `stationary` : keeps last observed world box (`v = 0`)
       - `const_vel`  : extrapolates using KF velocity `[vx, vy, vz]` (clamped to 30 m/s)
       - `mp3`        : `MultiPathLiteForecaster` (11-frame tracklet GRU + cross-agent
                        context attention -> J=3 multimodal future trajectories `t+1..t+20`)

Produces the exact same `{'ltom': ..., 'diagnostics': ...}` evaluation schema as `eval_ltom.py`.
"""
from __future__ import annotations

import os
import time
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from .dataset import LTOMDataset, SequenceGT
from .ego_pose_align import align_boxes
from .iou3d import bev_nms
from .kitti_tracking import wrap_angle


def _wrap_pi_flip(meas_yaw: float, pred_yaw: float) -> Tuple[float, float]:
    """Disambiguate 180-deg heading flips from LiDAR detectors before KF update."""
    diff = float(wrap_angle(meas_yaw - pred_yaw))
    if abs(diff) > 0.5 * np.pi:
        meas_yaw = float(wrap_angle(meas_yaw + np.pi))
        diff = float(wrap_angle(meas_yaw - pred_yaw))
    return meas_yaw, diff


def _world_xy_to_local(xy_w: np.ndarray, origin_xy: np.ndarray, yaw_w: float) -> np.ndarray:
    d = xy_w - origin_xy
    c, s = np.cos(yaw_w), np.sin(yaw_w)
    if d.ndim == 1:
        return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]], dtype=np.float32)
    return np.stack([c * d[..., 0] + s * d[..., 1], -s * d[..., 0] + c * d[..., 1]], axis=-1).astype(np.float32)


def _local_xy_to_world(xy_loc: np.ndarray, origin_xy: np.ndarray, yaw_w: float) -> np.ndarray:
    c, s = np.cos(yaw_w), np.sin(yaw_w)
    if xy_loc.ndim == 1:
        return np.array([origin_xy[0] + c * xy_loc[0] - s * xy_loc[1],
                         origin_xy[1] + s * xy_loc[0] + c * xy_loc[1]], dtype=np.float64)
    wx = origin_xy[0] + c * xy_loc[..., 0] - s * xy_loc[..., 1]
    wy = origin_xy[1] + s * xy_loc[..., 0] + c * xy_loc[..., 1]
    return np.stack([wx, wy], axis=-1).astype(np.float64)


@dataclass
class MoDARKFConfig:
    birth_min_score: float = 0.15
    assoc_min_score: float = 0.05
    match_dist: float = 2.5
    max_age: int = 15
    min_hits: int = 2
    hist_len: int = 11
    max_visible: int = 100
    max_ghosts: int = 20
    visible_suppress_dist: float = 1.5
    ghost_dedup_dist: float = 1.5
    frame_dt: float = 0.1
    v_max: float = 30.0
    score_decay: float = 0.92


class KFTrack:
    """AB3DMOT 10-D constant-velocity 3D Kalman Filter track in world coordinates."""

    def __init__(self, track_uid: int, frame_idx: int, box_w: np.ndarray, score: float, cls_id: int,
                 hist_len: int = 11, matched_gt_tid: int = -1):
        self.uid = int(track_uid)
        self.cls_id = int(cls_id)
        self.last_frame = int(frame_idx)
        self.hits = 1
        self.time_since_update = 0
        self.last_world_box7 = box_w[:7].astype(np.float64, copy=True)
        self.last_score = float(score)
        self.matched_gt_tid = int(matched_gt_tid)
        self.prev_matched_gt_tid = int(matched_gt_tid)

        # State x = [x, y, z, yaw, l, w, h, vx, vy, vz]
        self.x = np.zeros(10, dtype=np.float64)
        self.x[:3] = box_w[:3]
        self.x[3] = float(box_w[6])
        self.x[4:7] = box_w[3:6]

        self.P = np.diag([1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5, 25.0, 25.0, 4.0]).astype(np.float64)
        self.scores: deque = deque([float(score)], maxlen=hist_len)
        # Tuple: (frame_idx, box_w (7,), vel_w (3,), score)
        self.history: deque = deque([(int(frame_idx), self.last_world_box7.copy(), np.zeros(3, dtype=np.float64), float(score))],
                                    maxlen=hist_len)

    @property
    def avg_score(self) -> float:
        return float(np.mean(self.scores)) if self.scores else self.last_score

    @property
    def vel_world_xy(self) -> np.ndarray:
        vx, vy = float(self.x[7]), float(self.x[8])
        sp = float(np.hypot(vx, vy))
        if sp > 30.0:
            s = 30.0 / sp
            vx, vy = vx * s, vy * s
        return np.array([vx, vy], dtype=np.float64)

    def predict(self, dt: float) -> np.ndarray:
        F_mat = np.eye(10, dtype=np.float64)
        F_mat[0, 7] = dt
        F_mat[1, 8] = dt
        F_mat[2, 9] = dt
        self.x = F_mat @ self.x
        self.x[3] = float(wrap_angle(self.x[3]))

        scale = max(dt / 0.1, 0.1)
        q_diag = np.array([0.05 * scale, 0.05 * scale, 0.02 * scale, 0.01, 0.01, 0.01, 0.01,
                           1.0 * scale, 1.0 * scale, 0.2 * scale], dtype=np.float64)
        self.P = F_mat @ self.P @ F_mat.T + np.diag(q_diag)
        self.time_since_update += 1
        return self.predicted_box7()

    def predicted_box7(self) -> np.ndarray:
        return np.array([self.x[0], self.x[1], self.x[2], self.x[4], self.x[5], self.x[6], self.x[3]], dtype=np.float64)

    def update(self, frame_idx: int, box_w: np.ndarray, score: float, matched_gt_tid: int = -1):
        self.prev_matched_gt_tid = self.matched_gt_tid
        self.matched_gt_tid = int(matched_gt_tid)

        yaw_meas, dyaw = _wrap_pi_flip(float(box_w[6]), float(self.x[3]))
        z = np.array([box_w[0], box_w[1], box_w[2], yaw_meas, box_w[3], box_w[4], box_w[5]], dtype=np.float64)

        H = np.zeros((7, 10), dtype=np.float64)
        H[np.arange(7), np.arange(7)] = 1.0
        R = np.diag([0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1]).astype(np.float64)

        y_innov = z - H @ self.x
        y_innov[3] = dyaw
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)

        # On second observation, initialize velocity cleanly if previous estimate was near-zero prior
        if self.hits == 1 and frame_idx > self.last_frame:
            dt = (frame_idx - self.last_frame) * 0.1
            self.x[7:10] = (box_w[:3] - self.last_world_box7[:3]) / max(dt, 1e-3)
        self.x = self.x + K @ y_innov
        self.x[3] = float(wrap_angle(self.x[3]))
        self.P = (np.eye(10) - K @ H) @ self.P

        self.last_frame = int(frame_idx)
        self.last_world_box7 = box_w[:7].astype(np.float64, copy=True)
        self.last_score = float(score)
        self.hits += 1
        self.time_since_update = 0
        self.scores.append(float(score))
        self.history.append((int(frame_idx), self.last_world_box7.copy(), self.x[7:10].copy(), float(score)))


def encode_track_history_tensor(track: KFTrack, hist_len: int = 11, frame_dt: float = 0.1) -> np.ndarray:
    """
    Encode a track's up to `hist_len` past observations into its last-observed local heading frame:
        `(hist_len, 11)` [dx_loc, dy_loc, dz, vx_loc, vy_loc, l, w, h, score, dt_rel, valid]
    """
    feat = np.zeros((hist_len, 11), dtype=np.float32)
    origin_box = track.last_world_box7
    origin_xy = origin_box[:2]
    origin_z = float(origin_box[2])
    yaw_w = float(origin_box[6])
    last_f = track.last_frame

    items = list(track.history)[-hist_len:]
    start = hist_len - len(items)
    for idx, (f_i, box_i, vel_i, sc_i) in enumerate(items):
        row = start + idx
        dloc = _world_xy_to_local(box_i[:2], origin_xy, yaw_w)
        vloc = _world_xy_to_local(origin_xy + vel_i[:2], origin_xy, yaw_w)
        feat[row, 0:2] = dloc
        feat[row, 2] = float(box_i[2] - origin_z)
        feat[row, 3:5] = vloc
        feat[row, 5:8] = box_i[3:6].astype(np.float32)
        feat[row, 8] = float(sc_i)
        feat[row, 9] = float((f_i - last_f) * frame_dt)
        feat[row, 10] = 1.0
    return feat


class MultiPathLiteForecaster(nn.Module):
    """
    Roadgraph-free MultiPath++-style multi-modal forecaster on KF track histories (11 steps -> J modes x 20 steps).
    """

    def __init__(self, in_dim: int = 11, hidden_dim: int = 128, num_modes: int = 3, horizon: int = 20):
        super().__init__()
        self.num_modes = int(num_modes)
        self.horizon = int(horizon)
        self.enc_mlp = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=2, batch_first=True, dropout=0.1)
        self.agent_attn = nn.MultiheadAttention(hidden_dim, num_heads=4, dropout=0.1, batch_first=True)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)

        self.mode_head = nn.Sequential(nn.Linear(hidden_dim, 64), nn.GELU(), nn.Linear(64, self.num_modes))
        self.vel_head = nn.Sequential(nn.Linear(hidden_dim, 64), nn.GELU(), nn.Linear(64, 2))
        self.traj_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, self.num_modes * self.horizon * 2),
        )

    def forward(self, hist_feats: torch.Tensor, agent_mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        hist_feats: (B, N, L, 11) or (N, L, 11)
        Returns: mode_logits, vel_local, traj_xy_local (..., J, horizon, 2)
        """
        unbatched = hist_feats.dim() == 3
        if unbatched:
            hist_feats = hist_feats.unsqueeze(0)
        B, N, L, _ = hist_feats.shape
        x = self.enc_mlp(hist_feats.view(B * N, L, -1))
        _, h_n = self.gru(x)
        h = h_n[-1].view(B, N, -1)

        if N > 0:
            key_pad = ~agent_mask if agent_mask is not None else None
            attn_out, _ = self.agent_attn(h, h, h, key_padding_mask=key_pad)
            h = self.norm1(h + attn_out)
        h = self.norm2(h)

        mode_logits = self.mode_head(h)
        vel_local = self.vel_head(h)
        traj = self.traj_head(h).view(B, N, self.num_modes, self.horizon, 2)
        if unbatched:
            return {
                'mode_logits': mode_logits[0],
                'vel_local': vel_local[0],
                'traj_xy_local': traj[0],
            }
        return {'mode_logits': mode_logits, 'vel_local': vel_local, 'traj_xy_local': traj}


class AB3DMOTKalmanTracker:
    """Causal multi-object 3D Kalman tracker per sequence."""

    def __init__(self, cfg: Optional[MoDARKFConfig] = None):
        self.cfg = cfg or MoDARKFConfig()
        self.tracks: List[KFTrack] = []
        self._next_uid = 1
        self._prev_frame: Optional[int] = None

    def step(
        self,
        frame_idx: int,
        dets_lidar: np.ndarray,
        T_world_from_lidar: np.ndarray,
        gt_boxes_lidar: Optional[np.ndarray] = None,
        gt_classes: Optional[np.ndarray] = None,
        gt_track_ids: Optional[np.ndarray] = None,
    ) -> Tuple[List[Dict], List[KFTrack]]:
        """
        Advance KF to `frame_idx` and associate frame-`t` detections (score >= assoc_min_score).
        Returns:
            visible_records: list of dicts per frame-t Car detection (`raw_box`, `score`, `track`, `matched_gt_tid`)
            coasted_tracks:  active non-updated tracks (`1 <= t - last_frame <= max_age`, `hits >= min_hits`)
        """
        dt = self.cfg.frame_dt if self._prev_frame is None else max((frame_idx - self._prev_frame) * self.cfg.frame_dt, self.cfg.frame_dt)
        self._prev_frame = frame_idx

        for tr in self.tracks:
            tr.predict(dt)

        if len(dets_lidar) > 0:
            dets_lidar = dets_lidar[dets_lidar[:, 7] >= self.cfg.assoc_min_score]
            dets_lidar = dets_lidar[np.argsort(-dets_lidar[:, 7], kind='stable')[:self.cfg.max_visible]]
        dets_world = align_boxes(dets_lidar, T_world_from_lidar) if len(dets_lidar) > 0 else np.zeros((0, 9), dtype=np.float32)

        # Match each detection to same-frame GT ID (only used for assoc_acc diagnostic)
        det_gt_tids = np.full(len(dets_lidar), -1, dtype=np.int64)
        if gt_boxes_lidar is not None and len(gt_boxes_lidar) > 0 and len(dets_lidar) > 0:
            assert gt_classes is not None and gt_track_ids is not None
            for di, det in enumerate(dets_lidar):
                cls_d = int(round(float(det[8])))
                same = gt_classes == cls_d
                if np.any(same):
                    dists = np.linalg.norm(gt_boxes_lidar[same, :2] - det[:2], axis=-1)
                    b = int(np.argmin(dists))
                    if dists[b] <= 2.0:
                        det_gt_tids[di] = int(gt_track_ids[same][b])

        # Associate detections to tracks per class via Hungarian algorithm
        det_to_track: Dict[int, KFTrack] = {}
        matched_tr_indices = set()
        for cls_id in (0, 1, 2):
            d_idx = np.flatnonzero(np.round(dets_lidar[:, 8]).astype(np.int64) == cls_id) if len(dets_lidar) else np.zeros(0, np.int64)
            t_idx = np.array([i for i, tr in enumerate(self.tracks) if tr.cls_id == cls_id], dtype=np.int64)
            if len(d_idx) > 0 and len(t_idx) > 0:
                tr_xy = np.stack([self.tracks[i].x[:2] for i in t_idx])
                dt_xy = dets_world[d_idx, :2]
                dists = np.linalg.norm(tr_xy[:, None, :] - dt_xy[None, :, :], axis=-1)
                cost = np.where(dists <= self.cfg.match_dist, dists, 1e6)
                r_ind, c_ind = linear_sum_assignment(cost)
                for r, c in zip(r_ind, c_ind):
                    if dists[r, c] <= self.cfg.match_dist:
                        ti, di = int(t_idx[r]), int(d_idx[c])
                        tr = self.tracks[ti]
                        tr.update(frame_idx, dets_world[di], float(dets_lidar[di, 7]), int(det_gt_tids[di]))
                        det_to_track[di] = tr
                        matched_tr_indices.add(ti)

        # Birth new tracks on unmatched high-confidence detections (>= 0.15)
        for di in range(len(dets_lidar)):
            if di in det_to_track:
                continue
            sc = float(dets_lidar[di, 7])
            if sc >= self.cfg.birth_min_score:
                tr = KFTrack(
                    track_uid=self._next_uid,
                    frame_idx=frame_idx,
                    box_w=dets_world[di],
                    score=sc,
                    cls_id=int(round(float(dets_lidar[di, 8]))),
                    hist_len=self.cfg.hist_len,
                    matched_gt_tid=int(det_gt_tids[di]),
                )
                self._next_uid += 1
                self.tracks.append(tr)
                det_to_track[di] = tr

        # Prune dead tracks (> max_age)
        self.tracks = [tr for tr in self.tracks if (frame_idx - tr.last_frame) <= self.cfg.max_age]

        visible_records = []
        for di, det in enumerate(dets_lidar):
            if int(round(float(det[8]))) == 0:
                visible_records.append({
                    'raw_box': det[:7].astype(np.float32),
                    'score': float(det[7]),
                    'track': det_to_track.get(di),
                    'matched_gt_tid': int(det_gt_tids[di]),
                })

        coasted = [
            tr for tr in self.tracks
            if tr.cls_id == 0 and 1 <= (frame_idx - tr.last_frame) <= self.cfg.max_age and tr.hits >= self.cfg.min_hits
        ]
        return visible_records, coasted


def _extract_mp3_training_scenes(root: str, det_cache: str, seqs: Sequence[str], cfg: Optional[MoDARKFConfig] = None) -> List[Dict]:
    """Run causal KF tracker on TRAIN_SEQS to build tracklet history -> future GT training scenes."""
    from .detection_cache import DetectionCache
    from .ego_pose_align import SequencePoses
    from .kitti_tracking import TrackingPaths

    kcfg = cfg or MoDARKFConfig()
    paths = TrackingPaths.discover(root, split='training', require_velodyne=False)
    cache = DetectionCache(det_cache)
    poses = SequencePoses(paths)
    samples = []

    for seq in seqs:
        if not cache.has(seq):
            continue
        sgt = SequenceGT(
            os.path.join(paths.label_02, f'{seq}.txt'),
            os.path.join(paths.calib, f'{seq}.txt'),
            poses(seq),
            future_steps=20,
        )
        per = cache.load(seq)
        P = poses(seq)
        tracker = AB3DMOTKalmanTracker(kcfg)
        for f in sorted(per.keys()):
            if f >= len(P):
                continue
            gt_f = sgt.by_frame.get(f)
            gb = gt_f['boxes'] if gt_f is not None else None
            gc = gt_f['classes'] if gt_f is not None else None
            gt_tids = gt_f['track_ids'] if gt_f is not None else None
            tracker.step(f, per[f], P[f], gb, gc, gt_tids)

            if f < 1:
                continue
            # All tracks observed >= 2 times with a valid Car GT match within 2.0 m at frame f
            car_tracks = [tr for tr in tracker.tracks if tr.cls_id == 0 and tr.last_frame == f and tr.hits >= 2]
            if not car_tracks:
                continue
            gt_t = sgt.frame_targets(f)
            if len(gt_t['gt_boxes']) == 0:
                continue

            P_w_l = P[f]
            hists, fut_locs, fut_valids, vel_locs = [], [], [], []
            for tr in car_tracks:
                pos_l = align_boxes(tr.last_world_box7[None], np.linalg.inv(P_w_l))[0, :2]
                car_m = gt_t['gt_classes'] == 0
                if not np.any(car_m):
                    continue
                g_boxes = gt_t['gt_boxes'][car_m]
                dists = np.linalg.norm(g_boxes[:, :2] - pos_l, axis=-1)
                best_g = int(np.argmin(dists))
                if dists[best_g] > 2.0:
                    continue

                # Transform 20 future lidar waypoints into world then into track local frame
                f_xy_l = gt_t['gt_future_xy'][car_m][best_g]       # (20, 2)
                f_val = gt_t['gt_future_valid'][car_m][best_g]     # (20,)
                v_l = gt_t['gt_vel'][car_m][best_g]
                v_val = bool(gt_t['gt_vel_valid'][car_m][best_g])
                if not (np.any(f_val) or v_val):
                    continue

                f_xyz_l = np.zeros((20, 7), dtype=np.float64)
                f_xyz_l[:, :2] = f_xy_l
                f_xyz_w = align_boxes(f_xyz_l, P_w_l)[:, :2]
                yaw_w = float(tr.last_world_box7[6])
                orig_w = tr.last_world_box7[:2]
                f_loc = _world_xy_to_local(f_xyz_w, orig_w, yaw_w)

                v_world = P_w_l[:2, :2] @ v_l
                v_loc = _world_xy_to_local(orig_w + v_world, orig_w, yaw_w) if v_val else np.zeros(2, np.float32)

                hists.append(encode_track_history_tensor(tr, hist_len=kcfg.hist_len, frame_dt=kcfg.frame_dt))
                fut_locs.append(f_loc)
                fut_valids.append(f_val)
                vel_locs.append(v_loc if v_val else np.array([np.nan, np.nan], np.float32))

            if hists:
                samples.append({
                    'hist': np.stack(hists),
                    'fut': np.stack(fut_locs),
                    'fut_valid': np.stack(fut_valids),
                    'vel': np.stack(vel_locs),
                })
    return samples


def train_modar_mp3(
    root: str,
    det_cache: str,
    save_path: Optional[str] = None,
    train_seqs: Optional[Sequence[str]] = None,
    epochs: int = 12,
    lr: float = 5e-4,
    num_modes: int = 3,
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> MultiPathLiteForecaster:
    """Train MultiPath-lite (J=3) roadgraph-free forecaster on causal KF tracklets from TRAIN_SEQS."""
    from .dataset import get_split_sequences
    from .detection_cache import DetectionCache

    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(seed)
    np.random.seed(seed)

    if train_seqs is None:
        avail = DetectionCache(det_cache).sequences()
        train_seqs = get_split_sequences('train', avail)

    scenes = _extract_mp3_training_scenes(root, det_cache, train_seqs)
    model = MultiPathLiteForecaster(num_modes=num_modes).to(device)
    if not scenes:
        if save_path:
            os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
            torch.save({'state_dict': model.state_dict(), 'num_modes': num_modes}, save_path)
        return model

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    rng = np.random.default_rng(seed)

    model.train()
    for _ in range(epochs):
        perm = rng.permutation(len(scenes))
        for start in range(0, len(perm), 16):
            batch_idx = perm[start:start + 16]
            N_max = max(len(scenes[i]['hist']) for i in batch_idx)
            B = len(batch_idx)
            h_np = np.zeros((B, N_max, 11, 11), dtype=np.float32)
            a_np = np.zeros((B, N_max), dtype=bool)
            f_np = np.zeros((B, N_max, 20, 2), dtype=np.float32)
            fv_np = np.zeros((B, N_max, 20), dtype=bool)
            v_np = np.zeros((B, N_max, 2), dtype=np.float32)
            vv_np = np.zeros((B, N_max), dtype=bool)

            for bi, si in enumerate(batch_idx):
                sc = scenes[si]
                n = len(sc['hist'])
                h_np[bi, :n] = sc['hist']
                a_np[bi, :n] = True
                f_np[bi, :n] = sc['fut']
                fv_np[bi, :n] = sc['fut_valid']
                vv = np.isfinite(sc['vel'][:, 0])
                vv_np[bi, :n] = vv
                v_np[bi, :n] = np.nan_to_num(sc['vel'], nan=0.0)

            h_t = torch.from_numpy(h_np).to(device)
            a_m = torch.from_numpy(a_np).to(device)
            f_t = torch.from_numpy(f_np).to(device)
            fv_t = torch.from_numpy(fv_np).to(device)
            v_t = torch.from_numpy(v_np).to(device)
            vv_t = torch.from_numpy(vv_np).to(device)

            out = model(h_t, agent_mask=a_m)
            # WTA Smooth-L1 loss over valid agent trajectories
            traj = out['traj_xy_local'][a_m]         # (A, J, 20, 2)
            mlog = out['mode_logits'][a_m]           # (A, J)
            pvel = out['vel_local'][a_m]             # (A, 2)
            gt_f = f_t[a_m]
            gt_fv = fv_t[a_m]
            gt_v = v_t[a_m]
            gt_vv = vv_t[a_m]

            loss = traj.sum() * 0.0
            any_f = gt_fv.any(dim=-1)
            if bool(any_f.any()):
                err = torch.linalg.norm(traj[any_f] - gt_f[any_f].unsqueeze(1), dim=-1)  # (A', J, 20)
                v_f = gt_fv[any_f].unsqueeze(1).float()
                mode_ade = (err * v_f).sum(dim=-1) / v_f.sum(dim=-1).clamp(min=1.0)
                best_m = mode_ade.detach().argmin(dim=-1)
                ar = torch.arange(len(best_m), device=device)
                best_traj = traj[any_f][ar, best_m]
                loss = loss + F.smooth_l1_loss(best_traj[gt_fv[any_f]], gt_f[any_f][gt_fv[any_f]], beta=0.2)
                loss = loss + 0.3 * F.cross_entropy(mlog[any_f], best_m)
            if bool(gt_vv.any()):
                loss = loss + 0.5 * F.smooth_l1_loss(pvel[gt_vv], gt_v[gt_vv], beta=0.5)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

    model.eval()
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        torch.save({'state_dict': model.state_dict(), 'num_modes': num_modes}, save_path)
    return model


@torch.no_grad()
def evaluate_modar_baseline(
    dataset: LTOMDataset,
    predictor_mode: str = 'const_vel',
    mp_model: Optional[MultiPathLiteForecaster] = None,
    device: Optional[torch.device] = None,
    score_thresh: float = 0.05,
    ghost_ap_thresh: float = 0.25,
    ghost_thresh: float = 0.30,
    nms_iou: float = 0.10,
) -> Dict:
    """
    Evaluate a Stage-2 MoDAR temporal baseline (`stationary`, `const_vel`, `mp3`)
    on the exact `LTOMDataset` validation split with the identical metrics as `eval_ltom.evaluate_model`.
    """
    from .eval_ltom import _car_slice_suite

    assert predictor_mode in ('stationary', 'const_vel', 'mp3')
    if predictor_mode == 'mp3':
        assert mp_model is not None, 'mp_model required for predictor_mode="mp3"'
        mp_model.eval()
        if device is None:
            device = next(mp_model.parameters()).device

    kcfg = MoDARKFConfig(max_age=dataset.token_cfg.K, max_ghosts=dataset.ghost_cfg.max_ghosts)
    target_frames = set(dataset.items)
    H = dataset.future_steps

    ltom_preds: List[Tuple[np.ndarray, np.ndarray]] = []
    gts_car: List[Dict[str, np.ndarray]] = []

    occ_gt_total = 0
    occ_gt_recalled_by_ghost = 0
    missed_occ_total = 0
    missed_occ_recalled = 0
    ghost_trig_total = 0
    ghost_trig_tp_any = 0
    ghost_trig_tp_occ = 0
    ghost_trig_occ_denom = 0
    assoc_correct = 0
    assoc_total = 0
    vel_abs_errs: List[np.ndarray] = []
    ades: List[float] = []
    fdes: List[float] = []

    t_wall_start = time.perf_counter()
    eval_frames = 0

    for seq in dataset.seqs:
        if not dataset.cache.has(seq) or seq not in dataset.seq_gt:
            continue
        per_cache = dataset.cache.load(seq)
        sgt = dataset.seq_gt[seq]
        P = dataset.poses(seq)
        tracker = AB3DMOTKalmanTracker(kcfg)

        for f in sorted(per_cache.keys()):
            if f >= len(P):
                continue
            gt_f = sgt.by_frame.get(f)
            gb = gt_f['boxes'] if gt_f is not None else None
            gc = gt_f['classes'] if gt_f is not None else None
            gt_tids_f = gt_f['track_ids'] if gt_f is not None else None
            vis_recs, coasted = tracker.step(f, per_cache[f], P[f], gb, gc, gt_tids_f)

            if (seq, f) not in target_frames:
                continue
            eval_frames += 1

            gt_t = sgt.frame_targets(f)
            car_gm = gt_t['gt_classes'] == 0
            gt_b = gt_t['gt_boxes'][car_gm]
            gt_o = gt_t['gt_occluded'][car_gm]
            gt_tid = gt_t['gt_track_ids'][car_gm]
            gt_v = gt_t['gt_vel'][car_gm]
            gt_vv = gt_t['gt_vel_valid'][car_gm]
            gt_fut = gt_t['gt_future_xy'][car_gm]
            gt_futv = gt_t['gt_future_valid'][car_gm]
            gts_car.append({'boxes': gt_b, 'occluded': gt_o})

            P_w_l = P[f]
            P_l_w = np.linalg.inv(P_w_l)

            # Optional batch MP3 inference across all active frame-t + coasted Car tracks
            track_mp_out: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
            all_tr = [r['track'] for r in vis_recs if r['track'] is not None] + coasted
            if predictor_mode == 'mp3' and all_tr:
                uniq_tr = list({tr.uid: tr for tr in all_tr}.values())
                feats = np.stack([encode_track_history_tensor(tr, kcfg.hist_len, kcfg.frame_dt) for tr in uniq_tr])
                mp_out = mp_model(torch.from_numpy(feats).to(device))
                m_probs = torch.softmax(mp_out['mode_logits'], dim=-1).cpu().numpy()
                m_vel = mp_out['vel_local'].cpu().numpy()
                m_traj = mp_out['traj_xy_local'].cpu().numpy()
                for idx_t, tr in enumerate(uniq_tr):
                    track_mp_out[tr.uid] = (m_probs[idx_t], m_vel[idx_t], m_traj[idx_t])

            # Build visible predictions + per-track velocity / future forecast
            vis_boxes, vis_scores, vis_vels, vis_futs, vis_tr_ids = [], [], [], [], []
            for r in vis_recs:
                sc = r['score']
                tr = r['track']
                if tr is not None and tr.hits >= 2:
                    sc = float(np.clip(0.85 * sc + 0.20 * tr.avg_score, 0.05, 0.99))
                vis_boxes.append(r['raw_box'])
                vis_scores.append(sc)
                if predictor_mode == 'stationary':
                    vel_l = np.zeros(2, dtype=np.float32)
                    fut_l = np.tile(r['raw_box'][:2], (1, H, 1))
                elif predictor_mode == 'const_vel' or tr is None or tr.uid not in track_mp_out:
                    vw = tr.vel_world_xy if tr is not None else np.zeros(2, np.float64)
                    vel_l = (P_l_w[:2, :2] @ vw).astype(np.float32)
                    steps = np.arange(1, H + 1, dtype=np.float32)[:, None] * kcfg.frame_dt
                    fut_l = (r['raw_box'][:2][None, :] + steps * vel_l[None, :])[None, ...]
                else:
                    _, vloc, tloc = track_mp_out[tr.uid]
                    orig_w = tr.last_world_box7[:2]
                    yaw_w = float(tr.last_world_box7[6])
                    vw = _local_xy_to_world(vloc, orig_w, yaw_w) - orig_w
                    vel_l = (P_l_w[:2, :2] @ vw).astype(np.float32)
                    # tloc[:, 0:H, :] -> world -> lidar frame t
                    J_m = tloc.shape[0]
                    fut_l = np.zeros((J_m, H, 2), dtype=np.float32)
                    for jm in range(J_m):
                        fw = _local_xy_to_world(tloc[jm, :H], orig_w, yaw_w)
                        fb = np.zeros((H, 7), dtype=np.float64)
                        fb[:, :2] = fw
                        fut_l[jm] = align_boxes(fb, P_l_w)[:, :2].astype(np.float32)
                vis_vels.append(vel_l)
                vis_futs.append(fut_l)
                vis_tr_ids.append(tr.prev_matched_gt_tid if tr is not None else -1)

            vis_xy = np.stack([b[:2] for b in vis_boxes]) if vis_boxes else np.zeros((0, 2), np.float32)

            # Coasted MoDAR virtual predictions (suppressed <=1.5m of visible, deduped <=1.5m, capped to max_ghosts=20)
            gh_cands = []
            for tr in coasted:
                age = f - tr.last_frame
                dt_coast = age * kcfg.frame_dt
                base_w = tr.last_world_box7.copy()
                if predictor_mode == 'stationary':
                    pred_w = base_w
                    vw = np.zeros(2, dtype=np.float64)
                    pred_l = align_boxes(pred_w[None], P_l_w)[0]
                    vel_l = np.zeros(2, dtype=np.float32)
                    fut_l = np.tile(pred_l[:2], (1, H, 1))
                    sc_gh = float(np.clip(tr.avg_score * (kcfg.score_decay ** age), 0.01, 0.95))
                elif predictor_mode == 'const_vel':
                    pred_w = base_w.copy()
                    vw = tr.vel_world_xy
                    pred_w[:2] += vw * dt_coast
                    pred_l = align_boxes(pred_w[None], P_l_w)[0]
                    vel_l = (P_l_w[:2, :2] @ vw).astype(np.float32)
                    steps = np.arange(1, H + 1, dtype=np.float32)[:, None] * kcfg.frame_dt
                    fut_l = (pred_l[:2][None, :] + steps * vel_l[None, :])[None, ...]
                    sc_gh = float(np.clip(tr.avg_score * (kcfg.score_decay ** age), 0.01, 0.95))
                else:
                    mprobs, vloc, tloc = track_mp_out[tr.uid]
                    best_m = int(np.argmax(mprobs))
                    orig_w = base_w[:2]
                    yaw_w = float(base_w[6])
                    pred_w = base_w.copy()
                    pred_w[:2] = _local_xy_to_world(tloc[best_m, age - 1], orig_w, yaw_w)
                    pred_l = align_boxes(pred_w[None], P_l_w)[0]
                    vw = _local_xy_to_world(vloc, orig_w, yaw_w) - orig_w
                    vel_l = (P_l_w[:2, :2] @ vw).astype(np.float32)
                    J_m = tloc.shape[0]
                    fut_l = np.zeros((J_m, H, 2), dtype=np.float32)
                    for jm in range(J_m):
                        fw = _local_xy_to_world(tloc[jm, age:age + H], orig_w, yaw_w)
                        fb = np.zeros((H, 7), dtype=np.float64)
                        fb[:, :2] = fw
                        fut_l[jm] = align_boxes(fb, P_l_w)[:, :2].astype(np.float32)
                    sc_gh = float(np.clip(tr.avg_score * (kcfg.score_decay ** age) * (0.65 + 0.50 * float(mprobs[best_m])), 0.01, 0.95))

                if len(vis_xy) > 0 and float(np.min(np.linalg.norm(vis_xy - pred_l[:2], axis=-1))) <= kcfg.visible_suppress_dist:
                    continue
                gh_cands.append((age, -sc_gh, pred_l.astype(np.float32), sc_gh, vel_l, fut_l, tr.matched_gt_tid))

            gh_cands.sort(key=lambda it: (it[0], it[1]))
            gh_boxes, gh_scores, gh_vels, gh_futs, gh_tr_ids = [], [], [], [], []
            kept_gh_xy: List[np.ndarray] = []
            for _, _, pb, sc_g, vg, fg, prev_gt in gh_cands:
                if len(gh_boxes) >= kcfg.max_ghosts:
                    break
                if kept_gh_xy and float(np.min(np.linalg.norm(np.stack(kept_gh_xy) - pb[:2], axis=-1))) <= kcfg.ghost_dedup_dist:
                    continue
                kept_gh_xy.append(pb[:2])
                gh_boxes.append(pb)
                gh_scores.append(sc_g)
                gh_vels.append(vg)
                gh_futs.append(fg)
                gh_tr_ids.append(prev_gt)

            # Combine visible (>= score_thresh) + coasted ghosts (>= ghost_ap_thresh) + NMS
            comb_b, comb_s = [], []
            for b_, s_ in zip(vis_boxes, vis_scores):
                if s_ >= score_thresh:
                    comb_b.append(b_)
                    comb_s.append(s_)
            for b_, s_ in zip(gh_boxes, gh_scores):
                if s_ >= ghost_ap_thresh:
                    comb_b.append(b_)
                    comb_s.append(s_)
            if comb_b:
                pb_arr = np.stack(comb_b)
                ps_arr = np.asarray(comb_s, dtype=np.float32)
                keep = bev_nms(pb_arr, ps_arr, iou_thresh=nms_iou)
                ltom_preds.append((pb_arr[keep], ps_arr[keep]))
            else:
                ltom_preds.append((np.zeros((0, 7), np.float32), np.zeros((0,), np.float32)))

            # Diagnostics matching eval_ltom.py identically
            occ_car_b = gt_b[gt_o >= 1]
            vis_car_b = gt_b[gt_o == 0]
            occ_gt_total += len(occ_car_b)

            gh_eval_b = [b_ for b_, s_ in zip(gh_boxes, gh_scores) if s_ >= ghost_thresh]
            gh_arr = np.stack(gh_eval_b) if gh_eval_b else np.zeros((0, 7), np.float32)
            ghost_trig_total += len(gh_arr)
            if len(gh_arr) > 0 and len(occ_car_b) > 0:
                d_occ = np.linalg.norm(occ_car_b[:, None, :2] - gh_arr[None, :, :2], axis=-1)
                occ_gt_recalled_by_ghost += int((d_occ.min(axis=1) <= 2.0).sum())
            if len(occ_car_b) > 0:
                if len(vis_xy) > 0:
                    miss_m = np.linalg.norm(occ_car_b[:, None, :2] - vis_xy[None, :, :2], axis=-1).min(axis=1) > 1.5
                else:
                    miss_m = np.ones(len(occ_car_b), dtype=bool)
                missed_occ_total += int(miss_m.sum())
                if len(gh_arr) > 0 and miss_m.any():
                    d_m = np.linalg.norm(occ_car_b[miss_m][:, None, :2] - gh_arr[None, :, :2], axis=-1)
                    missed_occ_recalled += int((d_m.min(axis=1) <= 2.0).sum())
            if len(gh_arr) > 0 and len(gt_b) > 0:
                d_all = np.linalg.norm(gh_arr[:, None, :2] - gt_b[None, :, :2], axis=-1)
                ghost_trig_tp_any += int((d_all.min(axis=1) <= 2.0).sum())
                for gi in range(len(gh_arr)):
                    hit_o = len(occ_car_b) > 0 and np.min(np.linalg.norm(occ_car_b[:, :2] - gh_arr[gi, :2], axis=-1)) <= 2.0
                    hit_v = len(vis_car_b) > 0 and np.min(np.linalg.norm(vis_car_b[:, :2] - gh_arr[gi, :2], axis=-1)) <= 2.0
                    if hit_o:
                        ghost_trig_tp_occ += 1
                        ghost_trig_occ_denom += 1
                    elif not hit_v:
                        ghost_trig_occ_denom += 1

            # Match combined visible + coasted queries to Car GTs for vel_MAE, minADE/minFDE, and assoc_acc
            all_qb = vis_boxes + gh_boxes
            all_qv = vis_vels + gh_vels
            all_qf = vis_futs + gh_futs
            all_qtids = vis_tr_ids + gh_tr_ids
            all_is_gh = [False] * len(vis_boxes) + [True] * len(gh_boxes)
            if all_qb and len(gt_b) > 0:
                q_arr = np.stack(all_qb)
                dists_gq = np.linalg.norm(gt_b[:, None, :2] - q_arr[None, :, :2], axis=-1)
                m_rad = np.array([2.5 if ig else 2.0 for ig in all_is_gh])[None, :]
                valid_p = dists_gq <= m_rad
                cost_gq = np.where(valid_p, dists_gq, 1e6)
                rg, cq = linear_sum_assignment(cost_gq)
                for gi, qi in zip(rg, cq):
                    if not valid_p[gi, qi]:
                        continue
                    if gt_vv[gi]:
                        vel_abs_errs.append(np.abs(all_qv[qi] - gt_v[gi])[None, :])
                    f_pred = all_qf[qi]  # (J, H, 2)
                    disp = np.linalg.norm(f_pred - gt_fut[gi][None, :, :], axis=-1)
                    if np.any(gt_futv[gi]):
                        ade_m = (disp[:, gt_futv[gi]].mean(axis=-1)).min()
                        ades.append(float(ade_m))
                    if gt_futv[gi, -1]:
                        fdes.append(float(disp[:, -1].min()))
                    # True KF identity preservation check: track's prior matched GT ID == current GT ID
                    if gt_tid[gi] >= 0 and all_qtids[qi] >= 0:
                        assoc_total += 1
                        if all_qtids[qi] == int(gt_tid[gi]):
                            assoc_correct += 1

    elapsed_ms = (time.perf_counter() - t_wall_start) * 1000.0
    n_params = sum(p.numel() for p in mp_model.parameters()) if (predictor_mode == 'mp3' and mp_model is not None) else 0

    return {
        'ltom': _car_slice_suite(ltom_preds, gts_car),
        'diagnostics': {
            'occ_car_gt_total': int(occ_gt_total),
            'ghost_occ_recall': round(occ_gt_recalled_by_ghost / max(occ_gt_total, 1), 4),
            'ghost_missed_occ_total': int(missed_occ_total),
            'ghost_recall_on_missed': round(missed_occ_recalled / max(missed_occ_total, 1), 4),
            'ghost_precision_any': round(ghost_trig_tp_any / max(ghost_trig_total, 1), 4),
            'ghost_precision_occ': round(ghost_trig_tp_occ / max(ghost_trig_occ_denom, 1), 4),
            'ghost_triggered_total': int(ghost_trig_total),
            'assoc_acc': round(assoc_correct / max(assoc_total, 1), 4),
            'assoc_same_track_mass': round(assoc_correct / max(assoc_total, 1), 4),
            'assoc_samples': int(assoc_total),
            'vel_mae_mps': round(float(np.concatenate(vel_abs_errs).mean()), 4) if vel_abs_errs else None,
            'minADE_m': round(float(np.mean(ades)), 4) if ades else None,
            'minFDE_m': round(float(np.mean(fdes)), 4) if fdes else None,
            'params': int(n_params),
            'latency_ms_per_frame': round(elapsed_ms / max(eval_frames, 1), 3),
        },
    }
