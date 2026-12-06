"""
MoDAR-style Learned Temporal Occlusion Module (LTOM).

    kitti_tracking          KITTI Tracking paths / calib / oxts / label readers (NumPy only)
    ego_pose_align          OXTS -> T_world_from_lidar, align_boxes(boxes_s, T_t_from_s)
    detection_cache         on-disk format for cached CenterPoint detections
    cache_detections        run frozen CenterPoint-KITTI on every tracking frame (needs pcdet + GPU)
    token_builder           normalized temporal tokens + padding masks for frame t, window K
    ghosts                  motion-aware occlusion ghost query spawner
    dataset                 16/5 sequence-split dataset & synthetic occlusion augmentation
    model                   LTOMFormer (2-layer geometry-biased spatio-temporal decoder)
    losses                  2-step target assignment & multi-task LTOMLoss
    virtual_points          15-channel MoDAR virtual point generator & CenterPoint fusion schema
    train_ltom / eval_ltom  training & occlusion/distance/ghost/trajectory evaluation
    sanity_check_alignment  static-car check of the ego-pose alignment
"""
from .detection_cache import DetectionCache
from .ego_pose_align import SequencePoses, align_boxes, lidar_poses, oxts_to_poses, relative_transform
from .ghosts import GhostConfig, default_ltom_token_config
from .kitti_tracking import CLASS_NAMES, TrackingPaths
from .token_builder import TOKEN_FIELDS, TokenBuilder, TokenConfig, collate, encode_tokens, flatten_memory
from .virtual_points import (
    FUSED_FEATURE_LIST,
    FUSED_NUM_POINT_FEATURES,
    boxes_to_virtual_points,
    centerpoint_modar_config_patch,
    fuse_lidar_and_virtual_points,
)

__all__ = [
    'CLASS_NAMES', 'TOKEN_FIELDS', 'TrackingPaths', 'DetectionCache',
    'SequencePoses', 'align_boxes', 'lidar_poses', 'oxts_to_poses', 'relative_transform',
    'TokenBuilder', 'TokenConfig', 'collate', 'encode_tokens', 'flatten_memory',
    'GhostConfig', 'default_ltom_token_config',
    'FUSED_FEATURE_LIST', 'FUSED_NUM_POINT_FEATURES',
    'boxes_to_virtual_points', 'centerpoint_modar_config_patch', 'fuse_lidar_and_virtual_points',
]

try:
    from .dataset import (
        TRAIN_SEQS,
        VAL_SEQS,
        AugmentConfig,
        LTOMClipDataset,
        LTOMDataset,
        get_split_sequences,
        iter_streaming_sequences,
        ltom_clip_collate,
        ltom_collate,
    )
    from .losses import LTOMLoss, RecurrentLTOMLoss, assign_targets
    from .model import LTOMConfig, LTOMFormer, TrackMemoryState

    __all__ += [
        'TRAIN_SEQS', 'VAL_SEQS', 'AugmentConfig', 'LTOMDataset', 'LTOMClipDataset',
        'get_split_sequences', 'iter_streaming_sequences', 'ltom_collate', 'ltom_clip_collate',
        'LTOMConfig', 'LTOMFormer', 'TrackMemoryState', 'LTOMLoss', 'RecurrentLTOMLoss', 'assign_targets',
    ]
except ImportError:
    pass
