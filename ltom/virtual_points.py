"""
MoDAR Virtual Point Synthesis & CenterPoint Voxelization Interface (ltom/virtual_points.py).

Inspected CenterPoint-KITTI pipeline:
    1. `tools/cfgs/dataset_configs/kitti_dataset.yaml`:
       POINT_FEATURE_ENCODING.used_feature_list = ['x', 'y', 'z', 'intensity'] (4 channels)
       POINT_CLOUD_RANGE = [0, -40, -3, 70.4, 40, 1]
       VOXEL_SIZE = [0.05, 0.05, 0.1], MAX_POINTS_PER_VOXEL = 5
    2. `pcdet/datasets/processor/point_feature_encoder.py`:
       `PointFeatureEncoder.absolute_coordinates_encoding` asserts src_feature_list[:3] ==
       ['x', 'y', 'z'], gathers all `used_feature_list` columns, and sets `use_lead_xyz=True`.
    3. `pcdet/models/backbones_3d/vfe/mean_vfe.py`:
       `MeanVFE(num_point_features=C)` averages all C channels per non-empty voxel.
    4. `pcdet/models/backbones_3d/spconv_backbone.py`:
       `VoxelBackBone8x.conv_input` uses `SubMConv3d(input_channels=C, out_channels=16, ...)`.

Stage 3 MoDAR Fusion Schema (15 channels, `FUSED_NUM_POINT_FEATURES = 15`):
    0..3   : x, y, z, intensity        (real LiDAR uses raw intensity; virtual points set intensity=0.0)
    4      : modality_flag             (0.0 = real LiDAR, 1.0 = MoDAR virtual point)
    5      : exist_prob                (sigmoid(exist_logits) in [0, 1])
    6..8   : cls_car, cls_ped, cls_cyc (1-hot class indicator)
    9..11  : box_l, box_w, box_h       (predicted 3D box extents in metres)
    12..13 : vx, vy                    (predicted ego-compensated BEV velocity m/s)
    14     : is_ghost                  (0.0 = refined visible query, 1.0 = spawned occlusion ghost)
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from .kitti_tracking import CLASS_NAMES

FUSED_FEATURE_LIST = (
    'x', 'y', 'z', 'intensity',
    'modality_flag', 'exist_prob',
    'cls_car', 'cls_ped', 'cls_cyc',
    'box_l', 'box_w', 'box_h',
    'vx', 'vy',
    'is_ghost',
)
FUSED_NUM_POINT_FEATURES = len(FUSED_FEATURE_LIST)  # 15
KITTI_PC_RANGE = (0.0, -40.0, -3.0, 70.4, 40.0, 1.0)


def oriented_box_corners(box: np.ndarray) -> np.ndarray:
    """(7,) [x, y, z, l, w, h, yaw] -> (8, 3) corners in LiDAR coordinates."""
    x, y, z, l, w, h, yaw = [float(v) for v in box[:7]]
    hl, hw, hh = 0.5 * l, 0.5 * w, 0.5 * h
    local = np.array([
        [ hl,  hw, -hh],
        [ hl, -hw, -hh],
        [-hl, -hw, -hh],
        [-hl,  hw, -hh],
        [ hl,  hw,  hh],
        [ hl, -hw,  hh],
        [-hl, -hw,  hh],
        [-hl,  hw,  hh],
    ], dtype=np.float32)
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return local @ R.T + np.array([x, y, z], dtype=np.float32)


def boxes_to_virtual_points(
    boxes: np.ndarray,
    exist_probs: np.ndarray,
    classes: np.ndarray,
    velocities: np.ndarray | None = None,
    is_ghost: np.ndarray | None = None,
    min_prob: float = 0.10,
    include_corners: bool = True,
    pc_range: Sequence[float] = KITTI_PC_RANGE,
) -> np.ndarray:
    """
    Convert LTOM predicted 3D boxes into MoDAR virtual points `(M, 15)` float32.
    Emits box center (+ 8 oriented corners if `include_corners=True`) with `modality_flag=1.0`.
    """
    if len(boxes) == 0:
        return np.zeros((0, FUSED_NUM_POINT_FEATURES), dtype=np.float32)

    boxes = np.asarray(boxes, dtype=np.float32)
    exist_probs = np.asarray(exist_probs, dtype=np.float32)
    classes = np.asarray(classes, dtype=np.int64)
    if velocities is None:
        velocities = np.zeros((len(boxes), 2), dtype=np.float32)
    else:
        velocities = np.asarray(velocities, dtype=np.float32)
    if is_ghost is None:
        is_ghost = np.zeros((len(boxes),), dtype=np.float32)
    else:
        is_ghost = np.asarray(is_ghost, dtype=np.float32)

    pts_list = []
    r = pc_range
    for b, prob, cls_id, vel, gh in zip(boxes, exist_probs, classes, velocities, is_ghost):
        if float(prob) < min_prob:
            continue
        xyz_pts = [b[:3][None, :]]
        if include_corners:
            xyz_pts.append(oriented_box_corners(b))
        xyz = np.concatenate(xyz_pts, axis=0)  # (K_pts, 3), K_pts = 9 or 1

        k = len(xyz)
        feat = np.zeros((k, FUSED_NUM_POINT_FEATURES), dtype=np.float32)
        feat[:, 0:3] = xyz
        feat[:, 3] = 0.0                 # virtual point intensity = 0
        feat[:, 4] = 1.0                 # modality_flag = 1 (MoDAR)
        feat[:, 5] = float(prob)
        cid = int(np.clip(cls_id, 0, len(CLASS_NAMES) - 1))
        feat[:, 6 + cid] = 1.0
        feat[:, 9:12] = b[3:6]           # l, w, h
        feat[:, 12:14] = vel[:2]         # vx, vy
        feat[:, 14] = float(gh)
        pts_list.append(feat)

    if not pts_list:
        return np.zeros((0, FUSED_NUM_POINT_FEATURES), dtype=np.float32)

    out = np.concatenate(pts_list, axis=0)
    in_range = (
        (out[:, 0] >= r[0]) & (out[:, 0] < r[3]) &
        (out[:, 1] >= r[1]) & (out[:, 1] < r[4]) &
        (out[:, 2] >= r[2]) & (out[:, 2] < r[5])
    )
    return out[in_range]


def fuse_lidar_and_virtual_points(lidar_pts: np.ndarray, virtual_pts: np.ndarray) -> np.ndarray:
    """
    Pad real LiDAR `(N, >=4)` to 15 channels (`modality_flag=0.0`, channels 4..14 zeroed)
    and concatenate with MoDAR virtual points `(M, 15)`.
    """
    lidar_pts = np.asarray(lidar_pts, dtype=np.float32)
    n = len(lidar_pts)
    real = np.zeros((n, FUSED_NUM_POINT_FEATURES), dtype=np.float32)
    if n > 0:
        c_copy = min(lidar_pts.shape[1], 4)
        real[:, :c_copy] = lidar_pts[:, :c_copy]
        # real[:, 4] == 0.0 -> modality_flag = 0 (real LiDAR)

    if virtual_pts is None or len(virtual_pts) == 0:
        return real
    virtual_pts = np.asarray(virtual_pts, dtype=np.float32)
    assert virtual_pts.shape[1] == FUSED_NUM_POINT_FEATURES
    if n == 0:
        return virtual_pts
    return np.concatenate([real, virtual_pts], axis=0)


def centerpoint_modar_config_patch() -> Dict:
    """
    Exact OpenPCDet dataset/model config overrides needed for Stage 3 voxelization of
    15-channel LiDAR + MoDAR virtual point clouds.
    """
    feats = list(FUSED_FEATURE_LIST)
    return {
        'POINT_FEATURE_ENCODING': {
            'encoding_type': 'absolute_coordinates_encoding',
            'used_feature_list': feats,
            'src_feature_list': feats,
        },
        'NUM_POINT_FEATURES': FUSED_NUM_POINT_FEATURES,
        'CHECKPOINT_WARMSTART': (
            'Copy `backbone_3d.conv_input.0.weight[:, :4]` from clean 4-channel CenterPoint '
            'and zero-initialize channels `[:, 4:15]` so frozen Stage-1 geometry is preserved at step 0.'
        ),
    }


def expand_conv_input_weights(model_state: Dict, in_channels: int = FUSED_NUM_POINT_FEATURES) -> Dict:
    """Zero-pad 4-channel `backbone_3d.conv_input.0.weight` to `in_channels` for Stage-3 warm-start."""
    import torch

    out = dict(model_state)
    for k, v in model_state.items():
        if k.endswith('conv_input.0.weight') and v.ndim == 5:
            # Handle spconv weight layout: either (out_C, kD, kH, kW, in_C) or (kD, kH, kW, in_C, out_C)
            if v.shape[-1] == 4:
                pad_shape = list(v.shape[:-1]) + [in_channels - 4]
                out[k] = torch.cat([v, torch.zeros(pad_shape, dtype=v.dtype, device=v.device)], dim=-1)
            elif v.shape[1] == 4:
                pad_shape = [v.shape[0], in_channels - 4] + list(v.shape[2:])
                out[k] = torch.cat([v, torch.zeros(pad_shape, dtype=v.dtype, device=v.device)], dim=1)
    return out
