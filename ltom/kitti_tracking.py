"""
KITTI Tracking I/O helpers (pure NumPy, no torch / pcdet needed).

Expected layout (the official `data_tracking_*` zips, split = training | testing):

    <root>/<split>/velodyne/<seq>/<frame:06d>.bin
    <root>/<split>/oxts/<seq>.txt
    <root>/<split>/calib/<seq>.txt
    <root>/<split>/label_02/<seq>.txt          (training only)
    <root>/<split>/image_02/<seq>/<frame:06d>.png  (optional, only used for FOV crop size)

On Kaggle the zips are often unpacked into different parent folders, so every
sub-folder can also be located independently with `TrackingPaths.discover(...)`.

Coordinate conventions (identical to OpenPCDet):
    LiDAR box = [x, y, z_center, l(dx), w(dy), h(dz), yaw]   (yaw around +z, 0 = +x)
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

CLASS_NAMES = ('Car', 'Pedestrian', 'Cyclist')           # CenterPoint-KITTI class order
CLASS_TO_ID = {n: i for i, n in enumerate(CLASS_NAMES)}  # 0-based ids used in the cache
DEFAULT_IMAGE_SHAPE = (375, 1242)                        # (H, W) fallback for FOV crop

# Tracking label columns
# frame track_id type truncated occluded alpha x1 y1 x2 y2 h w l x y z ry [score]
_LABEL_TYPES_TO_DETECTOR = {'Car': 'Car', 'Van': 'Car', 'Pedestrian': 'Pedestrian',
                            'Person': 'Pedestrian', 'Cyclist': 'Cyclist'}


# ──────────────────────────────── Paths ────────────────────────────────
@dataclass
class TrackingPaths:
    velodyne: Optional[str]
    oxts: str
    calib: str
    label_02: Optional[str] = None
    image_02: Optional[str] = None

    @staticmethod
    def discover(root: str, split: str = 'training', require_velodyne: bool = True) -> 'TrackingPaths':
        """
        Find each sub-folder under `root` (recursively), preferring `<split>/<name>`.
        Keep `require_velodyne=True` for detection caching and Stage 3 real+virtual LiDAR fusion;
        pass `require_velodyne=False` only when training/evaluating LTOM from cached `.npz` detections.
        """
        found: Dict[str, Optional[str]] = {}
        names = ('velodyne', 'oxts', 'calib', 'label_02', 'image_02')
        for name in names:
            direct = os.path.join(root, split, name)
            if os.path.isdir(direct):
                found[name] = direct
                continue
            cands = [p for p in glob.glob(os.path.join(root, '**', name), recursive=True) if os.path.isdir(p)]
            in_split = [p for p in cands if f'{os.sep}{split}{os.sep}' in p + os.sep]
            cands = in_split or cands
            found[name] = sorted(cands, key=len)[0] if cands else None
        required = ('velodyne', 'oxts', 'calib') if require_velodyne else ('oxts', 'calib')
        missing = [k for k in required if not found[k]]
        if missing:
            raise FileNotFoundError(f'Could not find {missing} under {root} (split={split}). Found: {found}')
        return TrackingPaths(**found)

    def sequences(self) -> List[str]:
        if self.velodyne is not None:
            seqs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(self.velodyne, '*')) if os.path.isdir(p))
            return [s for s in seqs if os.path.exists(os.path.join(self.oxts, f'{s}.txt'))]
        seqs = sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(self.oxts, '*.txt')))
        return [s for s in seqs if os.path.exists(os.path.join(self.calib, f'{s}.txt'))]

    def frames(self, seq: str) -> List[int]:
        """Frame indices with an existing LiDAR sweep (some sequences have gaps, e.g. 0001)."""
        if self.velodyne is None:
            raise ValueError('velodyne directory is required for LiDAR frame access')
        files = glob.glob(os.path.join(self.velodyne, seq, '*.bin'))
        return sorted(int(os.path.splitext(os.path.basename(f))[0]) for f in files)

    def lidar_file(self, seq: str, frame: int) -> str:
        if self.velodyne is None:
            raise ValueError('velodyne directory is required for LiDAR frame access')
        return os.path.join(self.velodyne, seq, f'{frame:06d}.bin')

    def image_shape(self, seq: str) -> tuple:
        """(H, W) of the left colour camera for this sequence (sizes differ slightly per drive)."""
        if self.image_02:
            imgs = sorted(glob.glob(os.path.join(self.image_02, seq, '*.png')))
            if imgs:
                try:
                    from PIL import Image
                    w, h = Image.open(imgs[0]).size
                    return (h, w)
                except Exception:
                    pass
        return DEFAULT_IMAGE_SHAPE


# ──────────────────────────────── Raw readers ────────────────────────────────
def load_points(path: str) -> np.ndarray:
    return np.fromfile(path, dtype=np.float32).reshape(-1, 4)


def read_calib(path: str) -> Dict[str, np.ndarray]:
    """
    Parse a KITTI Tracking calib file. Lines look like
        P2: ...          R_rect ...        Tr_velo_cam ...        Tr_imu_velo ...
    (keys sometimes carry a trailing ':'). Returns 4x4 homogeneous matrices.
    """
    raw = {}
    with open(path) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            raw[parts[0].rstrip(':')] = np.array([float(v) for v in parts[1:]], dtype=np.float64)

    def get(*keys):
        for k in keys:
            if k in raw:
                return raw[k]
        raise KeyError(f'None of {keys} found in {path}: {list(raw)}')

    def hom(m34):
        out = np.eye(4)
        out[:3, :] = m34.reshape(3, 4)
        return out

    R0 = np.eye(4)
    R0[:3, :3] = get('R_rect', 'R0_rect', 'R0').reshape(3, 3)
    return {
        'P2': get('P2').reshape(3, 4),
        'R0_rect': R0,                                      # 4x4
        'Tr_velo_cam': hom(get('Tr_velo_cam', 'Tr_velo_to_cam')),  # cam <- velo
        'Tr_imu_velo': hom(get('Tr_imu_velo', 'Tr_imu_to_velo')),  # velo <- imu
    }


def read_oxts(path: str) -> np.ndarray:
    """(N, 30) float64 array, one row per frame."""
    return np.loadtxt(path, dtype=np.float64, ndmin=2)


# ──────────────────────────────── Geometry helpers ────────────────────────────────
def wrap_angle(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def rect_to_lidar(pts_rect: np.ndarray, calib: Dict[str, np.ndarray]) -> np.ndarray:
    T = np.linalg.inv(calib['R0_rect'] @ calib['Tr_velo_cam'])  # velo <- rect
    pts = np.hstack([pts_rect, np.ones((len(pts_rect), 1))])
    return (pts @ T.T)[:, :3]


def lidar_to_rect(pts_lidar: np.ndarray, calib: Dict[str, np.ndarray]) -> np.ndarray:
    T = calib['R0_rect'] @ calib['Tr_velo_cam']
    pts = np.hstack([pts_lidar, np.ones((len(pts_lidar), 1))])
    return (pts @ T.T)[:, :3]


def fov_mask(points_xyz: np.ndarray, calib: Dict[str, np.ndarray], image_shape) -> np.ndarray:
    """Keep only points that project into the left camera image (CenterPoint was trained with FOV_POINTS_ONLY)."""
    rect = lidar_to_rect(points_xyz, calib)
    hom = np.hstack([rect, np.ones((len(rect), 1))]) @ calib['P2'].T
    depth = hom[:, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        u, v = hom[:, 0] / depth, hom[:, 1] / depth
    h, w = image_shape
    return (depth > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)


# ──────────────────────────────── Labels ────────────────────────────────
@dataclass
class TrackLabels:
    """GT for one sequence, boxes already converted to LiDAR frame."""
    frame: np.ndarray       # (M,) int
    track_id: np.ndarray    # (M,) int
    cls: np.ndarray         # (M,) str, raw KITTI type (Car, Van, ...)
    occluded: np.ndarray    # (M,) int  0..3
    truncated: np.ndarray   # (M,) float
    boxes_lidar: np.ndarray = field(default_factory=lambda: np.zeros((0, 7)))  # (M, 7)

    def at(self, frame: int, classes=None) -> 'TrackLabels':
        m = self.frame == frame
        if classes is not None:
            m &= np.isin(self.cls, list(classes))
        return TrackLabels(self.frame[m], self.track_id[m], self.cls[m], self.occluded[m],
                           self.truncated[m], self.boxes_lidar[m])


def read_labels(path: str, calib: Dict[str, np.ndarray]) -> TrackLabels:
    rows = []
    with open(path) as f:
        for line in f:
            p = line.split()
            if len(p) >= 17 and p[2] != 'DontCare':
                rows.append(p)
    if not rows:
        z = np.zeros(0)
        return TrackLabels(z.astype(int), z.astype(int), z.astype(str), z.astype(int), z, np.zeros((0, 7)))
    frame = np.array([int(r[0]) for r in rows])
    tid = np.array([int(r[1]) for r in rows])
    cls = np.array([r[2] for r in rows])
    trunc = np.array([float(r[3]) for r in rows])
    occ = np.array([int(float(r[4])) for r in rows])
    hwl = np.array([[float(v) for v in r[10:13]] for r in rows])
    loc = np.array([[float(v) for v in r[13:16]] for r in rows])  # camera rect, bottom centre
    ry = np.array([float(r[16]) for r in rows])

    h, w, l = hwl[:, 0], hwl[:, 1], hwl[:, 2]
    xyz = rect_to_lidar(loc, calib)
    xyz[:, 2] += h / 2.0                                   # bottom centre -> gravity centre
    yaw = wrap_angle(-(np.pi / 2 + ry))                    # same as OpenPCDet kitti_dataset
    boxes = np.column_stack([xyz, l, w, h, yaw])
    return TrackLabels(frame, tid, cls, occ, trunc, boxes)


def detector_class(kitti_type: str) -> Optional[str]:
    return _LABEL_TYPES_TO_DETECTOR.get(kitti_type)
