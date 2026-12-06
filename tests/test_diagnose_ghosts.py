"""
Unit & Integration Tests for Recurrent LTOM Diagnostics (`tests/test_diagnose_ghosts.py`).

Run with:
    /usr/bin/python3 -m pytest -v tests/test_diagnose_ghosts.py
"""
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ltom import kitti_tracking as kt
from ltom.dataset import LTOMDataset
from ltom.detection_cache import save_sequence
from ltom.diagnose_ghosts import format_diagnostic_report, main as diag_main, run_ghost_diagnostics
from ltom.ego_pose_align import EARTH_RADIUS
from ltom.eval_ltom import evaluate_model
from ltom.ghosts import GhostConfig, default_ltom_token_config
from ltom.model import LTOMConfig, LTOMFormer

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


def _build_diagnostic_fixture(root: str, n_frames: int = 16):
    split = os.path.join(root, 'training')
    for d in ('oxts', 'calib', 'label_02'):
        os.makedirs(os.path.join(split, d), exist_ok=True)
    cache_dir = os.path.join(root, 'det_cache')
    os.makedirs(cache_dir, exist_ok=True)

    seq = '0001'
    with open(os.path.join(split, 'calib', f'{seq}.txt'), 'w') as f:
        for nm in ('P0:', 'P1:', 'P2:', 'P3:'):
            f.write(nm + ' ' + ' '.join(f'{v:e}' for v in P2.ravel()) + '\n')
        f.write('R_rect ' + ' '.join(f'{v:e}' for v in R_RECT.ravel()) + '\n')
        f.write('Tr_velo_cam ' + ' '.join(f'{v:e}' for v in TR_VELO_CAM.ravel()) + '\n')
        f.write('Tr_imu_velo ' + ' '.join(f'{v:e}' for v in TR_IMU_VELO.ravel()) + '\n')

    lat0, lon0 = 49.011, 8.4237
    scale = np.cos(np.radians(lat0))
    tx0 = scale * lon0 * np.pi * EARTH_RADIUS / 180.0
    ty0 = scale * EARTH_RADIUS * np.log(np.tan((90.0 + lat0) * np.pi / 360.0))
    T_w_imu = np.tile(np.eye(4), (n_frames, 1, 1))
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
    with open(os.path.join(split, 'label_02', f'{seq}.txt'), 'w') as f:
        for i in range(n_frames):
            objs = [
                (1, 0, np.array([15.0 + 0.5 * i, 0.0, -1.0, 4.0, 1.7, 1.5, 0.0]), 0.90),
                (2, 1, np.array([22.0, 8.0, -1.0, 4.0, 1.7, 1.5, 0.0]), 0.60),
                (3, 2 if 6 <= i <= 7 else 0, np.array([28.0, -6.0, -1.0, 4.2, 1.8, 1.6, 0.0]), None if 6 <= i <= 7 else 0.85),
                (4, 2 if 6 <= i <= 13 else 0, np.array([35.0, 12.0, -1.0, 4.1, 1.7, 1.5, 0.0]), None if 6 <= i <= 13 else 0.85),
            ]
            dets = []
            T_l_w = np.linalg.inv(T_w_lidar[i])
            for tid, occ, box_w, sc in objs:
                c_l = T_l_w[:3, :3] @ box_w[:3] + T_l_w[:3, 3]
                b_l = np.array([c_l[0], c_l[1], c_l[2], box_w[3], box_w[4], box_w[5], box_w[6]], dtype=np.float32)
                bottom = kt.lidar_to_rect(b_l[None, :3] - [0, 0, b_l[5] / 2.0], calib)[0]
                ry = kt.wrap_angle(-b_l[6] - np.pi / 2.0)
                f.write(
                    f'{i} {tid} Car 0 {occ} -10 0 0 50 50 {b_l[5]:.6f} {b_l[4]:.6f} {b_l[3]:.6f} '
                    f'{bottom[0]:.6f} {bottom[1]:.6f} {bottom[2]:.6f} {ry:.6f}\n'
                )
                if sc is not None:
                    dets.append(np.array([b_l[0], b_l[1], b_l[2], b_l[3], b_l[4], b_l[5], b_l[6], sc, 0.0], dtype=np.float32))
            per_frame[i] = np.stack(dets) if dets else np.zeros((0, 9), dtype=np.float32)
    save_sequence(cache_dir, seq, per_frame)
    return cache_dir


def test_recurrent_diagnose_ghosts_all_checks():
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as tmp:
        cache_dir = _build_diagnostic_fixture(tmp, n_frames=16)
        ds = LTOMDataset(
            root=tmp, det_cache=cache_dir, seqs=['0001'],
            token_cfg=default_ltom_token_config(), ghost_cfg=GhostConfig(), training=False,
        )
        model = LTOMFormer(LTOMConfig(num_modes=1))
        rep = run_ghost_diagnostics(ds, model=model, device=torch.device('cpu'))

        c = rep['counts']
        pre = rep['pre_decoder_track_recall']
        assert c['num_frames'] == 15
        assert pre['occ_ge1']['den'] == c['occ_ge1']
        assert sum(v['count'] for v in rep['duration_breakdown'].values()) == c['occ_ge1']
        # Track 3 & 4 coasted via recurrent state cleanly within <= 2m prior
        assert pre['det_missed_occ_ge1']['prior_2m'] >= 2

        # Must agree identically with evaluate_model's ghost_occ_recall numerator
        eval_res = evaluate_model(model, ds, torch.device('cpu'))
        fn = rep['prediction_funnel']
        assert fn['emit_ge_0p30_occ_le_2m'] == round(
            eval_res['diagnostics']['ghost_occ_recall'] * eval_res['diagnostics']['occ_car_gt_total']
        )

        text = format_diagnostic_report(rep)
        assert 'RECURRENT LTOM DIAGNOSTIC' in text

        out_json = os.path.join(tmp, 'diag.json')
        ckpt_p = os.path.join(tmp, 'ckpt.pth')
        torch.save({'model_cfg': vars(model.cfg), 'model_state': model.state_dict()}, ckpt_p)
        rc = diag_main(['--root', tmp, '--det_cache', cache_dir, '--ckpt', ckpt_p, '--split', 'val', '--out', out_json])
        assert rc == 0 and os.path.exists(out_json)
