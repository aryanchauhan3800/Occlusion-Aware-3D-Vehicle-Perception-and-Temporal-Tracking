"""
Ego-pose alignment for KITTI Tracking.

    oxts/<seq>.txt  --Mercator-->  T_world_from_imu   (4x4, one per frame)
    calib/<seq>.txt (Tr_imu_velo = velo <- imu)
    T_world_from_lidar = T_world_from_imu @ inv(Tr_imu_velo)

    T_t_from_s = inv(T_world_from_lidar[t]) @ T_world_from_lidar[s]
    align_boxes(boxes_s, T_t_from_s) -> boxes expressed in LiDAR frame t

The world frame is the IMU pose of frame 0 (same as the KITTI devkit
`convertOxtsToPose`), which keeps translations small and float32-safe.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from .kitti_tracking import read_calib, read_oxts, wrap_angle

EARTH_RADIUS = 6378137.0  # metres (WGS84 equatorial, as in the KITTI devkit)


def _rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def oxts_to_poses(oxts: np.ndarray, relative_to_first: bool = True) -> np.ndarray:
    """
    KITTI devkit `convertOxtsToPose`: (N, >=6) [lat, lon, alt, roll, pitch, yaw, ...] -> (N, 4, 4) T_world_from_imu.
    Uses a Mercator projection with the scale fixed by the first frame's latitude.
    """
    oxts = np.atleast_2d(oxts)
    lat, lon, alt = oxts[:, 0], oxts[:, 1], oxts[:, 2]
    roll, pitch, yaw = oxts[:, 3], oxts[:, 4], oxts[:, 5]
    scale = np.cos(lat[0] * np.pi / 180.0)

    tx = scale * lon * np.pi * EARTH_RADIUS / 180.0
    ty = scale * EARTH_RADIUS * np.log(np.tan((90.0 + lat) * np.pi / 360.0))
    tz = alt

    poses = np.tile(np.eye(4), (len(oxts), 1, 1))
    for i in range(len(oxts)):
        poses[i, :3, :3] = _rot_z(yaw[i]) @ _rot_y(pitch[i]) @ _rot_x(roll[i])
        poses[i, :3, 3] = (tx[i], ty[i], tz[i])

    if relative_to_first:
        poses = np.linalg.inv(poses[0])[None] @ poses
    return poses


def lidar_poses(oxts: np.ndarray, Tr_imu_velo: np.ndarray) -> np.ndarray:
    """(N, 4, 4) T_world_from_lidar = T_world_from_imu @ T_imu_from_velo."""
    return oxts_to_poses(oxts) @ np.linalg.inv(Tr_imu_velo)[None]


def load_sequence_poses(oxts_path: str, calib_path: str) -> np.ndarray:
    calib = read_calib(calib_path)
    return lidar_poses(read_oxts(oxts_path), calib['Tr_imu_velo'])


def relative_transform(poses: np.ndarray, t: int, s: int) -> np.ndarray:
    """T_t_from_s: maps points in LiDAR frame s into LiDAR frame t."""
    return np.linalg.inv(poses[t]) @ poses[s]


def align_boxes(boxes_s: np.ndarray, T_t_from_s: np.ndarray) -> np.ndarray:
    """
    Project boxes from frame s into frame t.
    boxes_s: (N, >=7) [x, y, z, l, w, h, yaw, ...extra columns kept untouched (score, class, ...)]
    The heading is rotated by the yaw component of T (roll/pitch between nearby frames are < 1 deg,
    and boxes are gravity-aligned, so only the z-rotation is meaningful for the box heading).
    """
    boxes_s = np.asarray(boxes_s)
    out = boxes_s.astype(np.float64, copy=True)
    if len(out) == 0:
        return out.astype(boxes_s.dtype if boxes_s.dtype.kind == 'f' else np.float64)
    R, trans = T_t_from_s[:3, :3], T_t_from_s[:3, 3]
    out[:, :3] = boxes_s[:, :3] @ R.T + trans
    dyaw = np.arctan2(R[1, 0], R[0, 0])
    out[:, 6] = wrap_angle(boxes_s[:, 6] + dyaw)
    return out.astype(boxes_s.dtype if boxes_s.dtype.kind == 'f' else np.float64)


class SequencePoses:
    """Convenience wrapper: lazily loads poses for every sequence of a TrackingPaths."""

    def __init__(self, paths):
        self.paths = paths
        self._cache: Dict[str, np.ndarray] = {}

    def __call__(self, seq: str) -> np.ndarray:
        if seq not in self._cache:
            import os
            self._cache[seq] = load_sequence_poses(os.path.join(self.paths.oxts, f'{seq}.txt'),
                                                   os.path.join(self.paths.calib, f'{seq}.txt'))
        return self._cache[seq]

    def T(self, seq: str, t: int, s: int) -> np.ndarray:
        return relative_transform(self(seq), t, s)

    def ego_speed(self, seq: str, t: int, dt: float = 0.1) -> Optional[float]:
        P = self(seq)
        if t <= 0 or t >= len(P):
            return None
        return float(np.linalg.norm(P[t, :3, 3] - P[t - 1, :3, 3]) / dt)
