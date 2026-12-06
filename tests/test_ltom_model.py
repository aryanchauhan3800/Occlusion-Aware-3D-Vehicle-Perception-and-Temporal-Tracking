"""
Unit & Integration Tests for Step 2 LTOM (tests/test_ltom_model.py).

Run with:
    /usr/bin/python3 -m pytest -v tests/test_ltom_model.py
"""
import ast
import glob
import inspect
import json
import os
import re
import sys
import tempfile
import textwrap

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import ltom.ghosts as ghosts_mod
from ltom import kitti_tracking as kt
from ltom.cache_detections import shard_sequences
from ltom.dataset import (
    TRAIN_SEQS,
    VAL_SEQS,
    AugmentConfig,
    LTOMClipDataset,
    LTOMDataset,
    get_split_sequences,
    ltom_clip_collate,
    ltom_collate,
)
from ltom.detection_cache import DetectionCache, save_sequence
from ltom.ego_pose_align import EARTH_RADIUS, SequencePoses
from ltom.eval_ltom import evaluate_ap_slice, evaluate_model, format_comparison_table
from ltom.freespace import points_to_range_image, query_boxes_freespace_torch
from ltom.ghosts import GhostConfig, default_ltom_token_config
from ltom.iou3d import bev_and_3d_iou_matrix
from ltom.live_plot import save_training_plot
from ltom.losses import RecurrentLTOMLoss, assign_targets
from ltom.model import LTOMConfig, LTOMFormer
from ltom.train_ltom import train_ltom
from ltom.visualize_demo import generate_demo
from ltom.virtual_points import (
    FUSED_NUM_POINT_FEATURES,
    boxes_to_virtual_points,
    centerpoint_modar_config_patch,
    expand_conv_input_weights,
    fuse_lidar_and_virtual_points,
)


# ─────────────────────── Synthetic Tracking World Fixture ───────────────────────
P2 = np.array([[721.5377, 0, 609.5593, 44.85728], [0, 721.5377, 172.854, 0.2163791], [0, 0, 1, 0.002745884]])
TR_VELO_CAM = np.array([
    [7.533745e-03, -9.999714e-01, -6.166020e-04, -4.069766e-03],
    [1.480249e-02, 7.280733e-04, -9.998902e-01, -7.631618e-02],
    [9.998621e-01, 7.523790e-03, 1.480755e-02, -2.717806e-01],
])
TR_IMU_VELO = np.array([
    [9.999976e-01, 7.553071e-04, -2.035826e-03, -8.086759e-01],
    [-7.854027e-04, 9.998898e-01, -1.482298e-02, 3.195559e-01],
    [2.024406e-03, 1.482454e-02, 9.998881e-01, -7.997231e-01],
])
R_RECT = np.array([
    [9.999239e-01, 9.837760e-03, -7.445048e-03],
    [-9.869795e-03, 9.999421e-01, -4.278459e-03],
    [7.402527e-03, 4.351614e-03, 9.999631e-01],
])


def _hom(m34):
    T = np.eye(4)
    T[:3] = m34
    return T


def _build_synthetic_tracking_dataset(root: str, seqs=('0000', '0001'), n_frames: int = 24):
    """Create a cache-only tracking root (oxts, calib, label_02 — NO velodyne) + detection cache."""
    split = os.path.join(root, 'training')
    for d in ('oxts', 'calib', 'label_02'):
        os.makedirs(os.path.join(split, d), exist_ok=True)
    cache_dir = os.path.join(root, 'det_cache')
    os.makedirs(cache_dir, exist_ok=True)

    lat0, lon0 = 49.011, 8.4237
    scale = np.cos(np.radians(lat0))
    tx0 = scale * lon0 * np.pi * EARTH_RADIUS / 180.0
    ty0 = scale * EARTH_RADIUS * np.log(np.tan((90.0 + lat0) * np.pi / 360.0))

    for seq in seqs:
        with open(os.path.join(split, 'calib', f'{seq}.txt'), 'w') as f:
            for nm in ('P0:', 'P1:', 'P2:', 'P3:'):
                f.write(nm + ' ' + ' '.join(f'{v:e}' for v in P2.ravel()) + '\n')
            f.write('R_rect ' + ' '.join(f'{v:e}' for v in R_RECT.ravel()) + '\n')
            f.write('Tr_velo_cam ' + ' '.join(f'{v:e}' for v in TR_VELO_CAM.ravel()) + '\n')
            f.write('Tr_imu_velo ' + ' '.join(f'{v:e}' for v in TR_IMU_VELO.ravel()) + '\n')

        # Ego drives +x at 8 m/s
        T_w_imu = np.tile(np.eye(4), (n_frames, 1, 1))
        for i in range(n_frames):
            T_w_imu[i, 0, 3] = 0.8 * i
        T_w_lidar = T_w_imu @ np.linalg.inv(_hom(TR_IMU_VELO))[None]

        with open(os.path.join(split, 'oxts', f'{seq}.txt'), 'w') as f:
            for i in range(n_frames):
                tx, ty, tz = T_w_imu[i, :3, 3] + [tx0, ty0, 115.0]
                lon = tx / (scale * EARTH_RADIUS) * 180.0 / np.pi
                lat = 360.0 / np.pi * np.arctan(np.exp(ty / (scale * EARTH_RADIUS))) - 90.0
                vals = [lat, lon, tz, 0.0, 0.0, 0.0] + [0.0] * 24
                f.write(' '.join(f'{v:.12f}' for v in vals) + '\n')

        calib = kt.read_calib(os.path.join(split, 'calib', f'{seq}.txt'))
        per_frame = {}
        # Two moving vehicles: track 1 (occ=0 always visible), track 2 (occ=2 dropped in frames 12..14)
        with open(os.path.join(split, 'label_02', f'{seq}.txt'), 'w') as f:
            for i in range(n_frames):
                objs = [
                    (1, 'Car', 0, np.array([20.0 + 1.2 * i, 2.0, -1.0, 4.0, 1.7, 1.5, 0.0])),    # +12 m/s world
                    (2, 'Car', 2 if 12 <= i <= 14 else 0, np.array([15.0 + 1.4 * i, -2.5, -1.0, 4.2, 1.8, 1.6, 0.0])),
                ]
                dets = []
                for tid, typ, occ, box_w in objs:
                    T_l_w = np.linalg.inv(T_w_lidar[i])
                    c_l = T_l_w[:3, :3] @ box_w[:3] + T_l_w[:3, 3]
                    b_l = np.array([c_l[0], c_l[1], c_l[2], box_w[3], box_w[4], box_w[5], box_w[6]], dtype=np.float32)
                    bottom = kt.lidar_to_rect(b_l[None, :3] - [0, 0, b_l[5] / 2.0], calib)[0]
                    ry = kt.wrap_angle(-b_l[6] - np.pi / 2.0)
                    f.write(f'{i} {tid} {typ} 0 {occ} -10 0 0 50 50 {b_l[5]:.6f} {b_l[4]:.6f} {b_l[3]:.6f} '
                            f'{bottom[0]:.6f} {bottom[1]:.6f} {bottom[2]:.6f} {ry:.6f}\n')
                    if not (tid == 2 and 12 <= i <= 14):
                        dets.append([*b_l, 0.85 if occ == 0 else 0.25, 0.0])
                # Add a background false positive far from GT
                dets.append([48.0, 18.0, -1.0, 4.0, 1.7, 1.5, 0.0, 0.12, 0.0])
                per_frame[i] = np.array(dets, dtype=np.float32)
        save_sequence(cache_dir, seq, per_frame)
    return split, cache_dir


# ─────────────────────── 1. kitti_tracking require_velodyne ───────────────────────
def test_tracking_paths_require_velodyne():
    with tempfile.TemporaryDirectory() as root:
        _build_synthetic_tracking_dataset(root, seqs=('0000',), n_frames=8)
        with pytest.raises(FileNotFoundError):
            kt.TrackingPaths.discover(root, split='training')  # default require_velodyne=True
        paths = kt.TrackingPaths.discover(root, split='training', require_velodyne=False)
        assert paths.velodyne is None
        assert paths.sequences() == ['0000']
        with pytest.raises(ValueError):
            paths.frames('0000')
        with pytest.raises(ValueError):
            paths.lidar_file('0000', 0)


# ─────────────────────── 2. ghosts.py pure-config tests ───────────────────────
def test_no_hand_written_ghost_spawner_exists():
    """Verify all hand-written ghost generation rules have been removed."""
    assert not hasattr(ghosts_mod, 'spawn_ghost_queries')
    assert not hasattr(ghosts_mod, '_estimate_velocity')
    tcfg = default_ltom_token_config()
    gcfg = GhostConfig()
    assert tcfg.K == 15 and gcfg.total_queries == 140


# ─────────────────────── 3. dataset.py clip & streaming tests ───────────────────────
def test_dataset_split_clip_and_streak_syn_occlusion():
    assert len(TRAIN_SEQS) == 16 and len(VAL_SEQS) == 5
    assert set(TRAIN_SEQS).isdisjoint(set(VAL_SEQS))
    assert len(get_split_sequences('all')) == 21

    with tempfile.TemporaryDirectory() as root:
        _, cache_dir = _build_synthetic_tracking_dataset(root, seqs=('0000', '0001'), n_frames=24)

        val_ds = LTOMDataset(root, cache_dir, split='val', training=False, min_history=1)
        assert val_ds.seqs == ['0001']
        sample_13 = next(val_ds[i] for i, (_, f) in enumerate(val_ds.items) if f == 13)
        assert sample_13['vis_tokens'].shape == (100, 13)
        assert sample_13['vis_raw'].shape == (100, 9)
        assert sample_13['T_cur_from_prev'].shape == (4, 4)

        tid1_idx = int(np.where(sample_13['gt_track_ids'] == 1)[0][0])
        assert sample_13['gt_vel_valid'][tid1_idx]
        assert np.allclose(sample_13['gt_vel'][tid1_idx], [12.0, 0.0], atol=5e-2)
        assert sample_13['gt_future_valid'][tid1_idx].all()
        cur_x = sample_13['gt_boxes'][tid1_idx, 0]
        assert np.allclose(sample_13['gt_future_xy'][tid1_idx, :, 0], [cur_x + 1.2 * h for h in range(1, 6)], atol=5e-2)

        # Clip dataset with 100% synthetic streak occlusion drop: drops track dets on steps tau>=1
        clip_ds = LTOMClipDataset(
            root, cache_dir, split='train', clip_len=6, stride=4, training=True,
            aug_cfg=AugmentConfig(syn_occ_drop_prob=1.0, syn_occ_min_len=2, syn_occ_max_len=3,
                                  vis_xyz_jitter_std=0.0, vis_dim_jitter_std=0.0,
                                  vis_yaw_jitter_std=0.0, vis_score_jitter_std=0.0),
        )
        assert len(clip_ds) >= 1
        clip0 = clip_ds[0]
        assert len(clip0['steps']) == 6
        # Step 0 keeps detections intact; at least one later step dropped a GT track
        assert int(clip0['steps'][0]['vis_mask'].sum()) >= 2
        later_counts = [int(st['vis_mask'].sum()) for st in clip0['steps'][1:]]
        assert min(later_counts) < int(clip0['steps'][0]['vis_mask'].sum())


def test_real_label02_if_available():
    label_dir = os.path.expanduser('~/Downloads/training/label_02')
    if not os.path.isdir(label_dir):
        pytest.skip('Local ~/Downloads/training/label_02 not present')
    dummy_calib = {
        'P2': P2,
        'R0_rect': _hom(np.hstack([R_RECT, np.zeros((3, 1))])),
        'Tr_velo_cam': _hom(TR_VELO_CAM),
        'Tr_imu_velo': _hom(TR_IMU_VELO),
    }
    lbls = kt.read_labels(os.path.join(label_dir, '0000.txt'), dummy_calib)
    assert len(lbls.frame) > 0


# ─────────────────────── 4. model.py & losses.py tests ───────────────────────
@pytest.mark.parametrize('num_modes', [1, 3])
def test_ltom_former_forward_backward_and_null_safety(num_modes):
    with tempfile.TemporaryDirectory() as root:
        _, cache_dir = _build_synthetic_tracking_dataset(root, seqs=('0000',), n_frames=12)
        ds = LTOMClipDataset(root, cache_dir, split='train', clip_len=4, stride=2, training=True)
        clip_batch = ltom_clip_collate([ds[0], ds[1]])

        model = LTOMFormer(LTOMConfig(num_modes=num_modes))
        criterion = RecurrentLTOMLoss()
        out = model(clip_batch)
        assert 'step_outputs' in out and len(out['step_outputs']) == 4

        st_last = out['step_outputs'][-1]
        assert st_last['exist_logits'].shape == (2, 140)
        assert st_last['pred_boxes'].shape == (2, 140, num_modes, 7)
        assert st_last['mode_logits'].shape == (2, 140, num_modes)
        assert st_last['pred_future_xy'].shape == (2, 140, num_modes, 5, 2)
        assert st_last['pred_vel'].shape == (2, 140, 2)
        assert st_last['attn_trk_to_vis'].shape == (2, 40, 101)
        assert st_last['trk_in_mask'].any()

        losses = criterion(out, clip_batch)
        losses['loss'].backward()
        assert torch.isfinite(losses['loss'])
        for name, p in model.named_parameters():
            if p.requires_grad:
                assert p.grad is not None, f'Missing grad for {name}'
                assert torch.isfinite(p.grad).all(), f'Non-finite grad for {name}'

        # Zero-NaN check when frame has zero visible detections (only [NULL] unmasked in trk_to_vis)
        empty_step = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in clip_batch['steps'][0].items()}
        empty_step['vis_mask'][:] = False
        empty_step['vis_raw'][:] = 0.0
        empty_step['vis_tokens'][:] = 0.0
        st_in = model.init_state(2, torch.device('cpu'))
        st_in.mask[:, 0] = True
        st_in.boxes[:, 0] = torch.tensor([15.0, 0.0, -1.0, 4.0, 1.7, 1.5, 0.0])
        out_empty, _ = model.forward_step(empty_step, st_in)
        for k, v in out_empty.items():
            if isinstance(v, torch.Tensor):
                assert torch.isfinite(v).all(), f'NaN/Inf in {k} with zero detections'
        # 100% attention placed on [NULL] token (index 100) when zero visible detections exist
        assert torch.allclose(out_empty['attn_trk_to_vis'][:, 0, 100], torch.ones(2))


def test_kinematic_gate_blocks_unreachable_memory():
    model = LTOMFormer(LTOMConfig(num_modes=1, v_max=30.0, gate_margin=2.5))
    model.eval()
    st = model.init_state(1, torch.device('cpu'))
    st.mask[0, 0] = True
    st.boxes[0, 0] = torch.tensor([10.0, 0.0, -1.0, 4.0, 1.7, 1.5, 0.0])
    st.alive_prob[0, 0] = 0.9

    step = {
        'vis_tokens': torch.zeros((1, 100, 13)),
        'vis_raw': torch.zeros((1, 100, 9)),
        'vis_mask': torch.zeros((1, 100), dtype=torch.bool),
    }
    step['vis_mask'][0, 0] = True
    step['vis_raw'][0, 0, :8] = torch.tensor([11.0, 0.0, -1.0, 4.0, 1.7, 1.5, 0.0, 0.8])   # reachable (1m <= 5.5m)
    step['vis_mask'][0, 1] = True
    step['vis_raw'][0, 1, :8] = torch.tensor([40.0, 0.0, -1.0, 4.0, 1.7, 1.5, 0.0, 0.9])   # unreachable (30m > 5.5m)

    with torch.no_grad():
        out, _ = model.forward_step(step, st)
    for layer_attn in out['layer_attn_t2v']:
        assert float(layer_attn[0, 0, 1].item()) == 0.0
        assert float(layer_attn[0, 0, 0].item()) > 0.0


def test_mutually_exclusive_two_step_assignment_and_edge_losses():
    B, Q = 1, 5
    q_raw = torch.zeros(B, Q, 9)
    q_mask = torch.tensor([[True, True, True, True, False]])
    q_raw[0, 0] = torch.tensor([10.5, 0.0, -1.0, 4.0, 1.7, 1.5, 0.0, 0.9, 0.0])
    q_raw[0, 1] = torch.tensor([11.2, 0.0, -1.0, 4.0, 1.7, 1.5, 0.0, 0.6, 0.0])
    q_raw[0, 2] = torch.tensor([12.3, 0.0, -1.0, 4.0, 1.7, 1.5, 0.0, 0.4, 0.0])
    q_raw[0, 3] = torch.tensor([14.0, 0.0, -1.0, 4.0, 1.7, 1.5, 0.0, 0.3, 0.0])

    gt_boxes = torch.tensor([[[10.0, 0.0, -1.0, 4.0, 1.7, 1.5, 0.0]]])
    gt_classes = torch.tensor([[0]])
    gt_mask = torch.tensor([[True]])

    res = assign_targets(q_raw, q_mask, gt_boxes, gt_classes, gt_mask, match_dist=2.0, ignore_dist=2.5)
    assert res['target'][0].tolist() == [1, -1, -1, 0, -1]
    assert res['matched_gt_idx'][0, 0].item() == 0

    # Zero-GT edge case in RecurrentLTOMLoss (verifies DDP zero_touch gives finite non-None grads on ALL params)
    with tempfile.TemporaryDirectory() as root:
        _, cache_dir = _build_synthetic_tracking_dataset(root, seqs=('0000',), n_frames=8)
        ds = LTOMClipDataset(root, cache_dir, split='train', clip_len=3, stride=2, training=False)
        clip_z = ltom_clip_collate([ds[0]])
        for st in clip_z['steps']:
            st['gt_mask'][:] = False
        for jm in (1, 3):
            model_z = LTOMFormer(LTOMConfig(num_modes=jm))
            loss_dict = RecurrentLTOMLoss()(model_z(clip_z), clip_z)
            assert torch.isfinite(loss_dict['loss'])
            loss_dict['loss'].backward()
            for name, p in model_z.named_parameters():
                if p.requires_grad:
                    assert p.grad is not None and torch.isfinite(p.grad).all(), f'Zero-GT DDP grad failed for {name}'


def test_recurrent_birth_coast_and_vis_ap_protection():
    # Step-0 residual score preservation & low initial ghost emit prior (< 0.25)
    model = LTOMFormer(LTOMConfig(num_modes=1))
    model.eval()
    st = model.init_state(1, torch.device('cpu'))
    st.mask[0, 0] = True
    st.boxes[0, 0] = torch.tensor([25.0, 2.0, -1.0, 4.0, 1.7, 1.5, 0.0])
    st.alive_prob[0, 0] = 0.90
    st.track_ids[0, 0] = 7

    step = {
        'vis_tokens': torch.zeros((1, 100, 13)),
        'vis_raw': torch.zeros((1, 100, 9)),
        'vis_mask': torch.zeros((1, 100), dtype=torch.bool),
    }
    step['vis_mask'][0, 0] = True
    step['vis_raw'][0, 0] = torch.tensor([15.0, 0.0, -1.0, 4.0, 1.7, 1.5, 0.0, 0.92, 0.0])
    with torch.no_grad():
        out, next_st = model.forward_step(step, st)
    p_vis = float(torch.sigmoid(out['vis_exist_logits'][0, 0]).item())
    p_emit = float(torch.sigmoid(out['trk_emit_logits'][0, 0]).item())
    assert abs(p_vis - 0.92) < 0.03
    assert p_emit < 0.25
    # Track ID 7 survived & vis[0] gave birth to track ID 1 or kept pool active
    assert 7 in next_st.track_ids[0][next_st.mask[0]].tolist()

    # Visible AP protection: 0.85-score visible box shifts < 1 cm while track box shifts > 1.5 m freely
    v_raw = torch.tensor([[[20.0, 0.0, -1.0, 4.0, 1.7, 1.5, 0.0, 0.85, 0.0]]])
    t_prior = torch.tensor([[[20.0, 0.0, -1.0, 4.0, 1.7, 1.5, 0.0]]])
    dec_v = LTOMFormer._decode_vis_boxes(v_raw, torch.ones(1, 1, 1, 7) * 2.0)
    dec_t = LTOMFormer._decode_trk_boxes_local(t_prior, torch.ones(1, 1, 1, 7) * 2.0)
    assert abs(float(dec_v[0, 0, 0, 0].item()) - 20.0) < 0.01
    assert abs(float(dec_t[0, 0, 0, 0].item()) - 20.0) > 1.5


def test_shard_sequences_and_live_plot_and_early_stop():
    seqs = [f'{i:04d}' for i in range(21)]
    shards = shard_sequences(seqs, 2)
    assert len(shards) == 2 and len(shards[0]) == 11 and len(shards[1]) == 10
    assert sorted(shards[0] + shards[1]) == seqs

    with tempfile.TemporaryDirectory() as root:
        _, cache_dir = _build_synthetic_tracking_dataset(root, seqs=('0000', '0001'), n_frames=16)
        save_dir = os.path.join(root, 'ckpts')
        res = train_ltom(
            root=root, det_cache=cache_dir, save_dir=save_dir,
            num_modes=1, epochs=10, batch_size=4, workers=0,
            eval_every=1, patience=2, max_steps_per_epoch=2,
        )
        assert os.path.exists(res['plot_path']) and os.path.getsize(res['plot_path']) > 1000
        # Epoch 0 pre-train eval is always included
        assert res['history'][0]['epoch'] == 0
        # Smoke test direct plot call with synthetic non-improving curve
        png2 = os.path.join(root, 'test_plot.png')
        save_training_plot(res['history'], png2, patience=2, wait_epochs=1)
        assert os.path.exists(png2) and os.path.getsize(png2) > 1000


# ─────────────────────── 5. virtual_points.py tests ───────────────────────
def test_virtual_points_schema_and_fusion():
    boxes = np.array([[15.0, 2.0, -0.9, 4.0, 1.8, 1.5, 0.2]], dtype=np.float32)
    probs = np.array([0.85], dtype=np.float32)
    classes = np.array([0], dtype=np.int64)
    vels = np.array([[5.0, -1.0]], dtype=np.float32)
    is_ghost = np.array([1.0], dtype=np.float32)

    vp = boxes_to_virtual_points(boxes, probs, classes, vels, is_ghost, include_corners=True)
    assert vp.shape == (9, FUSED_NUM_POINT_FEATURES)  # 1 center + 8 corners, 15 channels
    assert np.all(vp[:, 3] == 0.0)                    # virtual intensity = 0
    assert np.all(vp[:, 4] == 1.0)                    # modality_flag = 1
    assert np.allclose(vp[:, 5], 0.85)
    assert np.all(vp[:, 6:9] == np.array([1.0, 0.0, 0.0]))
    assert np.allclose(vp[:, 12:14], [5.0, -1.0])
    assert np.all(vp[:, 14] == 1.0)

    lidar = np.array([[10.0, -1.0, -0.5, 0.42], [12.0, 0.5, -0.6, 0.77]], dtype=np.float32)
    fused = fuse_lidar_and_virtual_points(lidar, vp)
    assert fused.shape == (11, 15)
    assert np.all(fused[:2, 4:] == 0.0)               # real LiDAR modality_flag = 0
    assert np.allclose(fused[:2, :4], lidar)

    patch = centerpoint_modar_config_patch()
    assert patch['NUM_POINT_FEATURES'] == 15 and len(patch['POINT_FEATURE_ENCODING']['used_feature_list']) == 15

    expanded = expand_conv_input_weights({'backbone_3d.conv_input.0.weight': torch.ones(16, 3, 3, 3, 4)})
    w = expanded['backbone_3d.conv_input.0.weight']
    assert w.shape == (16, 3, 3, 3, 15)
    assert torch.all(w[..., :4] == 1.0) and torch.all(w[..., 4:] == 0.0)


# ─────────────────────── 6. train_ltom & eval_ltom smoke tests ───────────────────────
def test_iou_ap_and_train_eval_smoke():
    box = np.array([[20.0, 1.0, -1.0, 4.0, 1.8, 1.5, 0.3]], dtype=np.float32)
    ib, i3 = bev_and_3d_iou_matrix(box, box)
    assert np.isclose(ib[0, 0], 1.0, atol=1e-5) and np.isclose(i3[0, 0], 1.0, atol=1e-5)

    # Ignore-masking test: detection hitting occ=0 should NOT count as FP when evaluating occ=2+
    preds = [(np.array([[10.0, 0.0, -1.0, 4.0, 1.8, 1.5, 0.0],
                        [20.0, 0.0, -1.0, 4.0, 1.8, 1.5, 0.0]], np.float32),
              np.array([0.95, 0.80], np.float32))]
    gts = [{'boxes': np.array([[10.0, 0.0, -1.0, 4.0, 1.8, 1.5, 0.0],
                               [20.0, 0.0, -1.0, 4.0, 1.8, 1.5, 0.0]], np.float32),
            'occluded': np.array([0, 2], np.int64)}]
    r_occ2 = evaluate_ap_slice(preds, gts, iou_thresh=0.70, metric='3d', gt_filter_fn=lambda g: g['occluded'] >= 2)
    assert r_occ2['ap_r40'] == 100.0 and r_occ2['num_gt'] == 1

    with tempfile.TemporaryDirectory() as root:
        _, cache_dir = _build_synthetic_tracking_dataset(root, seqs=('0000', '0001'), n_frames=18)
        save_dir = os.path.join(root, 'ckpts')
        res = train_ltom(
            root=root, det_cache=cache_dir, save_dir=save_dir,
            num_modes=3, epochs=2, batch_size=4, workers=0, eval_every=2, max_steps_per_epoch=2,
        )
        assert os.path.exists(res['best_ckpt']) and os.path.exists(res['last_ckpt'])

        # Run eval_ltom CLI-level check
        from ltom.eval_ltom import load_ltom_checkpoint
        from torch.utils.data import DataLoader
        ds_val = LTOMDataset(root, cache_dir, split='val', training=False)
        dl_val = DataLoader(ds_val, batch_size=4, shuffle=False, collate_fn=ltom_collate)
        model, _ = load_ltom_checkpoint(res['best_ckpt'], torch.device('cpu'))
        eval_out = evaluate_model(model, dl_val, torch.device('cpu'))
        table = format_comparison_table({
            'baseline': eval_out['baseline_centerpoint'],
            'models': {'J3': {'ltom': eval_out['ltom'], 'diagnostics': eval_out['diagnostics']}},
        })
        assert 'Car 3D AP@0.70 Occ=2+' in table
        assert eval_out['diagnostics']['minADE_m'] is not None


def test_v7_velocity_innovation_decoupled_emission_and_gpu_slots():
    # 1. Pure-GPU vectorized _manage_track_slots must contain zero CPU .item() syncs or Python loops
    src_manage = textwrap.dedent(inspect.getsource(LTOMFormer._manage_track_slots))
    tree_m = ast.parse(src_manage)
    attr_calls = [n.func.attr for n in ast.walk(tree_m) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
    assert 'item' not in attr_calls and 'tolist' not in attr_calls
    assert not any(isinstance(n, (ast.For, ast.While)) for n in ast.walk(tree_m))

    # 2. Empty-detection + zero-GT 1-step clip must give finite non-None grads on ALL params (DDP safety)
    with tempfile.TemporaryDirectory() as root:
        _, cache_dir = _build_synthetic_tracking_dataset(root, seqs=('0000',), n_frames=16)
        ds = LTOMClipDataset(root, cache_dir, split='train', clip_len=1, stride=1, training=False)
        empty_clip = ltom_clip_collate([ds[0]])
        for st in empty_clip['steps']:
            st['vis_mask'][:] = False
            st['vis_raw'][:] = 0.0
            st['vis_tokens'][:] = 0.0
            st['gt_mask'][:] = False

        devices = [torch.device('cpu')]
        if torch.backends.mps.is_available():
            devices.append(torch.device('mps'))
        for dev in devices:
            for jm in (1, 3):
                m_e = LTOMFormer(LTOMConfig(num_modes=jm)).to(dev)
                crit_e = RecurrentLTOMLoss()
                batch_dev = {
                    'seq': empty_clip['seq'],
                    'clip_len': empty_clip['clip_len'],
                    'steps': [{k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in st.items()} for st in empty_clip['steps']],
                }
                loss_e = crit_e(m_e(batch_dev), batch_dev)
                assert torch.isfinite(loss_e['loss'])
                loss_e['loss'].backward()
                for name, p in m_e.named_parameters():
                    if p.requires_grad:
                        assert p.grad is not None and torch.isfinite(p.grad).all(), f'Grad failed on {dev} for {name}'

        # 3. Synthetic multi-frame occlusion convergence: decoupled p_obj/p_unobs + 2-frame velocity
        torch.manual_seed(7)
        base_ds = LTOMDataset(root, cache_dir, split='train', seqs=['0000'], training=False, min_history=1)
        frames_9_15 = list(range(9, 16))
        clip_steps = []
        prev_f = None
        for f_idx in frames_9_15:
            clip_steps.append(base_ds._build_frame_sample('0000', f_idx, prev_f, drop_tids=None))
            prev_f = f_idx
        clip = ltom_clip_collate([{'seq': '0000', 'steps': clip_steps}])

        model = LTOMFormer(LTOMConfig(num_modes=1))
        crit = RecurrentLTOMLoss()
        opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=1e-4)

        for it in range(60):
            opt.zero_grad()
            out = model(clip)
            loss_d = crit(out, clip)
            loss_d['loss'].backward()
            if it == 0:
                for mod_name in ('post_gru', 'birth_proj', 'vel_gain_head', 'pos_gain_head', 'trk_vel_res_head', 'trk_obj_head', 'trk_unobs_head', 'vis_vel_fuse_head', 'propagator'):
                    mod = getattr(model, mod_name)
                    gnorm = sum(float(p.grad.abs().sum().item()) for p in mod.parameters() if p.grad is not None)
                    assert gnorm > 0.0, f'Zero gradient on {mod_name}'
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            out_eval = model(clip)
        st13 = out_eval['step_outputs'][4]  # frame 13: Track 2 is completely missed, Track 1 is visible
        gt13 = clip['steps'][4]
        gm13 = gt13['gt_mask'][0]
        g_tids = gt13['gt_track_ids'][0][gm13].tolist()
        g_boxes = gt13['gt_boxes'][0][gm13]

        trk_m = st13['trk_in_mask'][0]
        trk_gt = st13['trk_in_gt_tids'][0][trk_m]
        trk_boxes = st13['pred_boxes'][0, 100:, 0][trk_m]
        p_emit = torch.sigmoid(st13['trk_emit_logits'][0])[trk_m]
        p_obj = torch.sigmoid(st13['trk_obj_logits'][0])[trk_m]
        p_unobs = torch.sigmoid(st13['trk_unobs_logits'][0])[trk_m]

        i_t1 = g_tids.index(1)
        i_t2 = g_tids.index(2)
        s_t2 = torch.where(trk_gt == 2)[0]
        s_t1 = torch.where(trk_gt == 1)[0]
        assert len(s_t2) == 1 and len(s_t1) == 1

        k2 = int(s_t2[0].item())
        k1 = int(s_t1[0].item())
        err_t2 = float(torch.norm(trk_boxes[k2, :2] - g_boxes[i_t2, :2]).item())
        assert err_t2 < 1.5, f'Coasted Track 2 BEV err too high: {err_t2:.2f}m'
        assert float(p_obj[k2].item()) > 0.45 and float(p_unobs[k2].item()) > 0.60
        assert float(p_emit[k2].item()) > 0.35, f'Occluded Track 2 emit too low: {p_emit[k2].item():.3f}'

        # Visible Track 1 must keep high objectness while automatically suppressing duplicate ghost emission!
        assert float(p_obj[k1].item()) > 0.45, f'Visible Track 1 objectness crushed: {p_obj[k1].item():.3f}'
        assert float(p_emit[k1].item()) < 0.20, f'Visible Track 1 duplicate emit not suppressed: {p_emit[k1].item():.3f}'

        # Tracked metric velocity inherited cleanly on visible Track 1
        vis_m = gt13['vis_mask'][0]
        vis_pos = st13['pred_boxes'][0, :100, 0][vis_m]
        j1 = int(torch.norm(vis_pos[:, :2] - g_boxes[i_t1, :2], dim=-1).argmin().item())
        vx_t1 = float(st13['pred_vel'][0, :100][vis_m][j1, 0].item())
        assert abs(vx_t1 - 12.0) < 1.5, f'Track 1 velocity inaccuracy: {vx_t1:.2f} vs 12.0 m/s'


def test_v8_freespace_visibility_ctra_and_history():
    # 1. Synthetic LiDAR ray visibility verification:
    #    - Box A at (18, 0, -1): dense points inside it
    #    - Wall W at (15, 6, -1): blocks rays in front of Box B at (26, 10.4, -1) [same azimuth, further range]
    #    - Box C at (14, -6, -1): empty space in front of Wall W2 at (28, -12, -1) -> free-space violation!
    pts = []
    # Points inside Box A (18, 0, -1, 4x1.8x1.5)
    for dx in (-0.8, 0.0, 0.8):
        for dy in (-0.6, 0.0, 0.6):
            for dz in (-0.3, 0.0, 0.3):
                pts.append([18.0 + dx, dy, -1.0 + dz, 0.5])
    # Occluder wall at x=15, y=6 (az = atan2(6, 15)) blocking Box B at (25, 10)
    for dy in np.linspace(-1.5, 1.5, 25):
        for dz in np.linspace(-0.8, 0.8, 13):
            r_scale = 1.0
            pts.append([15.0 * r_scale, 6.0 + dy, -1.0 + dz, 0.7])
    # Far background wall behind empty-space ghost Box C (14, -6) along ray (28, -12)
    for dy in np.linspace(-2.5, 2.5, 35):
        for dz in np.linspace(-1.2, 1.2, 15):
            pts.append([28.0, -12.0 + dy, -1.6 + dz, 0.4])

    rimg_np = points_to_range_image(np.asarray(pts, dtype=np.float32)).astype(np.float32)
    assert rimg_np.shape == (2, 24, 180)

    boxes = torch.tensor([[
        [18.0, 0.0, -1.0, 4.0, 1.8, 1.5, 0.0],    # A: inside hits
        [25.0, 10.0, -1.3, 4.0, 1.8, 1.5, 0.0],   # B: behind wall (15, 6)
        [14.0, -6.0, -0.8, 4.0, 1.8, 1.5, 0.0],   # C: empty space in front of (28, -12)
    ]], dtype=torch.float32)

    devices = [torch.device('cpu')]
    if torch.backends.mps.is_available():
        devices.append(torch.device('mps'))
    for dev in devices:
        rimg_t = torch.from_numpy(rimg_np).unsqueeze(0).to(dev)
        feats = query_boxes_freespace_torch(boxes.to(dev), rimg_t, torch.tensor([True], device=dev))
        assert feats.shape == (1, 3, 4)
        f_np = feats[0].cpu().numpy()
        assert f_np[0, 0] > 0.50 and f_np[0, 3] == 1.0, f'Expected hits inside Box A, got {f_np[0]}'
        assert f_np[1, 1] > 0.65 and f_np[1, 2] < 0.05, f'Expected occluded front for Box B, got {f_np[1]}'
        assert f_np[2, 2] > 0.65 and f_np[2, 0] < 0.05, f'Expected free-space violation for Box C, got {f_np[2]}'

        # Range invalid -> strictly zeroed
        feats_inv = query_boxes_freespace_torch(boxes.to(dev), rimg_t, torch.tensor([False], device=dev))
        assert torch.all(feats_inv == 0.0)

    # 2. Verify range_img flows end-to-end through LTOMFormer (J=1, J=3) + 6-frame history + CTRA rollout
    with tempfile.TemporaryDirectory() as root:
        _, cache_dir = _build_synthetic_tracking_dataset(root, seqs=('0000',), n_frames=16)
        ds = LTOMClipDataset(root, cache_dir, split='train', clip_len=6, stride=2, training=False)
        clip = ltom_clip_collate([ds[0]])
        for st in clip['steps']:
            st['range_img'][:] = torch.from_numpy(rimg_np)
            st['range_img_valid'][:] = True

        for jm in (1, 3):
            model = LTOMFormer(LTOMConfig(num_modes=jm))
            assert model.cfg.arch_version == 5 and model.cfg.hist_len == 6
            out = model(clip)
            loss_d = RecurrentLTOMLoss()(out, clip)
            assert torch.isfinite(loss_d['loss'])
            loss_d['loss'].backward()
            for mod_name in ('kin_head', 'vel_smooth_gate_head', 'post_gru', 'trk_obj_head', 'trk_unobs_head'):
                mod = getattr(model, mod_name)
                gnorm = sum(float(p.grad.abs().sum().item()) for p in mod.parameters() if p.grad is not None)
                assert gnorm > 0.0, f'Zero grad on {mod_name}'
            st_last = out['step_outputs'][-1]
            assert st_last['trk_freespace'].shape == (1, 40, 4)
            assert st_last['pred_kin'].shape == (1, 140, 2)
            assert st_last['trk_in_hits'].shape == (1, 40)


def test_visualize_demo_and_rimg_cache_filter():
    with tempfile.TemporaryDirectory() as root:
        _, cache_dir = _build_synthetic_tracking_dataset(root, seqs=('0001',), n_frames=12)
        # Verify DetectionCache.sequences() ignores *_rimg.npz archives
        np.savez_compressed(os.path.join(cache_dir, '0001_rimg.npz'), frames=np.array([0]), rimgs=np.zeros((1, 2, 24, 180), np.float16))
        dc = DetectionCache(cache_dir)
        assert dc.sequences() == ['0001']

        ckpt_p = os.path.join(root, 'ckpt_demo.pth')
        model = LTOMFormer(LTOMConfig(num_modes=1))
        torch.save({'model_cfg': vars(model.cfg), 'model_state': model.state_dict()}, ckpt_p)

        out_dir = os.path.join(root, 'demo_out')
        res = generate_demo(
            root=root, det_cache=cache_dir, ckpt_path=ckpt_p, out_dir=out_dir,
            seq='0001', clip_frames=6, fps=4, ghost_thresh=0.05, device=torch.device('cpu'),
        )
        assert res['seq'] == '0001' and res['num_frames'] == 6
        assert os.path.exists(res['video_path']) and os.path.getsize(res['video_path']) > 1000
        assert len(res['keyframe_paths']) >= 1
        assert all(os.path.exists(kp) and os.path.getsize(kp) > 1000 for kp in res['keyframe_paths'])


# ─────────────────────── 7. Kaggle LTOM bundle notebook AST check ───────────────────────
def test_kaggle_ltom_bundle_notebook_valid():
    nb_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           'kaggle_ltom_bundle/ltom_kitti_tracking_kaggle.ipynb')
    nb = json.load(open(nb_path))
    assert len(nb['cells']) > 10
    for c in nb['cells']:
        if c['cell_type'] != 'code':
            continue
        s = ''.join(c['source'])
        if s.startswith('%%writefile'):
            s = s.split('\n', 1)[1]
        s = '\n'.join(re.sub(r'^(\s*)!.*$', r'\1pass', l) for l in s.split('\n'))
        ast.parse(s)
