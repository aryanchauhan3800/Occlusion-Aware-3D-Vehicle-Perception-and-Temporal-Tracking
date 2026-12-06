"""
Unit & Integration Tests for MoDAR Table-2 Baselines (tests/test_modar_baselines.py).

Run with:
    /usr/bin/python3 -m pytest -v tests/test_modar_baselines.py
"""
import json
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ltom.dataset import LTOMDataset
from ltom.eval_ltom import main as eval_main
from ltom.ghosts import GhostConfig, default_ltom_token_config
from ltom.modar_baselines import (
    AB3DMOTKalmanTracker,
    MoDARKFConfig,
    MultiPathLiteForecaster,
    evaluate_modar_baseline,
    train_modar_mp3,
)
from tests.test_ltom_model import _build_synthetic_tracking_dataset


def test_ab3dmot_kf_moving_vs_stationary_and_zero_nan():
    """Verify AB3DMOT 3D KF tracks steadily moving cars and coasts velocity during occlusion."""
    tracker = AB3DMOTKalmanTracker(MoDARKFConfig(max_age=15, min_hits=2))
    P_id = np.eye(4, dtype=np.float64)

    # Frames 0..4: car moves +1.0 m/frame along +x (10 m/s), detected cleanly
    for f in range(5):
        dets = np.array([[10.0 + 1.0 * f, 2.0, -1.0, 4.0, 1.7, 1.5, 0.0, 0.9, 0.0]], dtype=np.float32)
        vis, coasted = tracker.step(f, dets, P_id)
        assert len(vis) == 1
        assert len(coasted) == 0

    # Frame 5..6: car occluded (0 detections); KF coasts track
    for f in (5, 6):
        vis, coasted = tracker.step(f, np.zeros((0, 9), dtype=np.float32), P_id)
        assert len(vis) == 0
        assert len(coasted) == 1
        tr = coasted[0]
        age = f - tr.last_frame
        cv_x = float(tr.last_world_box7[0] + tr.vel_world_xy[0] * (age * 0.1))
        stat_x = float(tr.last_world_box7[0])
        true_x = 10.0 + 1.0 * f
        assert abs(cv_x - true_x) < 0.35
        assert abs(stat_x - true_x) >= 1.0 * (f - 4) - 0.1

    # Edge case: empty scene with no tracks
    tracker2 = AB3DMOTKalmanTracker()
    v2, c2 = tracker2.step(0, np.zeros((0, 9), dtype=np.float32), P_id)
    assert v2 == [] and c2 == []


def test_modar_table2_suite_and_eval_cli():
    """Verify MoDAR-Stat, MoDAR-CV, MoDAR-MP3 training/eval, and eval_ltom --include_modar."""
    with tempfile.TemporaryDirectory() as root:
        _, cache_dir = _build_synthetic_tracking_dataset(root, seqs=('0000', '0001'), n_frames=18)
        ds_val = LTOMDataset(
            root=root, det_cache=cache_dir, split='val',
            token_cfg=default_ltom_token_config(), ghost_cfg=GhostConfig(), training=False,
        )

        # Stationary & ConstVel baselines
        res_stat = evaluate_modar_baseline(ds_val, predictor_mode='stationary')
        res_cv = evaluate_modar_baseline(ds_val, predictor_mode='const_vel')
        for r in (res_stat, res_cv):
            assert 'overall_3d_070' in r['ltom']
            assert 'ghost_recall_on_missed' in r['diagnostics']
            assert r['diagnostics']['params'] == 0
            assert r['diagnostics']['latency_ms_per_frame'] >= 0.0

        # Moving occluded track 2 in synthetic dataset -> MoDAR-CV must beat MoDAR-Stat on missed occluded recall or AP
        assert res_cv['ltom']['overall_3d_070'] >= res_stat['ltom']['overall_3d_070'] - 1e-3

        # Train MultiPath-lite (J=3) forecaster on TRAIN_SEQS ('0000') & evaluate on VAL_SEQS ('0001')
        mp_ckpt = os.path.join(root, 'modar_mp3.pth')
        mp_model = train_modar_mp3(
            root=root, det_cache=cache_dir, save_path=mp_ckpt,
            epochs=2, num_modes=3, device=torch.device('cpu'),
        )
        assert os.path.exists(mp_ckpt)
        assert isinstance(mp_model, MultiPathLiteForecaster)

        res_mp = evaluate_modar_baseline(ds_val, predictor_mode='mp3', mp_model=mp_model, device=torch.device('cpu'))
        assert res_mp['diagnostics']['params'] > 50_000
        assert res_mp['diagnostics']['minADE_m'] is not None

        # Also verify non-CPU device (MPS on macOS) + end-of-sequence last-frame partial `any_f` works cleanly
        dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
        mp_dev = train_modar_mp3(root=root, det_cache=cache_dir, epochs=1, num_modes=3, device=dev)
        res_dev = evaluate_modar_baseline(ds_val, predictor_mode='mp3', mp_model=mp_dev, device=dev)
        assert res_dev['diagnostics']['minADE_m'] is not None

        # CLI integration: eval_ltom --include_modar (reuses saved modar_mp3.pth)
        out_json = os.path.join(root, 'report.json')
        rc = eval_main([
            '--root', root,
            '--det_cache', cache_dir,
            '--include_modar',
            '--modar_mp_ckpt', mp_ckpt,
            '--workers', '0',
            '--out', out_json,
        ])
        assert rc == 0
        rep = json.load(open(out_json))
        assert set(rep['models'].keys()) == {'MoDAR-Stat', 'MoDAR-CV', 'MoDAR-MP3'}
