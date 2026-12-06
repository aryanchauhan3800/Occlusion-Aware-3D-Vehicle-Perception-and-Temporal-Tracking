"""
End-to-end test of the LTOM data pipeline on a SYNTHETIC KITTI Tracking sequence
(no dataset / GPU / torch needed). Run:  python -m tests.test_ltom_pipeline

The generator builds a real-format sequence folder (oxts via inverse Mercator,
calib with realistic KITTI matrices, label_02 in camera coords, dummy velodyne
files, a detection cache with noise / false positives / a missing sweep) from a
known ground-truth world, then checks every module against that ground truth.
"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ltom import kitti_tracking as kt                                     # noqa: E402
from ltom.detection_cache import DetectionCache, save_sequence             # noqa: E402
from ltom.ego_pose_align import EARTH_RADIUS, SequencePoses, align_boxes  # noqa: E402
from ltom.sanity_check_alignment import main as sanity_main                # noqa: E402
from ltom.token_builder import TokenBuilder, TokenConfig, collate, flatten_memory  # noqa: E402

RNG = np.random.default_rng(0)
SEQ, N_FRAMES, MISSING = '0007', 60, 33
P2 = np.array([[721.5377, 0, 609.5593, 44.85728], [0, 721.5377, 172.854, 0.2163791], [0, 0, 1, 0.002745884]])
TR_VELO_CAM = np.array([[7.533745e-03, -9.999714e-01, -6.166020e-04, -4.069766e-03],
                        [1.480249e-02, 7.280733e-04, -9.998902e-01, -7.631618e-02],
                        [9.998621e-01, 7.523790e-03, 1.480755e-02, -2.717806e-01]])
TR_IMU_VELO = np.array([[9.999976e-01, 7.553071e-04, -2.035826e-03, -8.086759e-01],
                        [-7.854027e-04, 9.998898e-01, -1.482298e-02, 3.195559e-01],
                        [2.024406e-03, 1.482454e-02, 9.998881e-01, -7.997231e-01]])
R_RECT = np.array([[9.999239e-01, 9.837760e-03, -7.445048e-03],
                   [-9.869795e-03, 9.999421e-01, -4.278459e-03],
                   [7.402527e-03, 4.351614e-03, 9.999631e-01]])


def rot(r, p, y):
    cx, sx, cy, sy, cz, sz = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def hom(m34):
    T = np.eye(4)
    T[:3] = m34
    return T


def make_world():
    """Ego drives a gentle curve at ~8 m/s with small roll/pitch; 6 parked cars + 2 moving cars."""
    t = np.arange(N_FRAMES) * 0.1
    yaw = 0.3 + 0.08 * t
    pos = np.zeros((N_FRAMES, 3))
    for i in range(1, N_FRAMES):
        pos[i] = pos[i - 1] + 0.8 * np.array([np.cos(yaw[i - 1]), np.sin(yaw[i - 1]), 0.002])
    roll = 0.01 * np.sin(t * 3)
    pitch = 0.015 * np.cos(t * 2)
    T_w_imu = np.tile(np.eye(4), (N_FRAMES, 1, 1))
    for i in range(N_FRAMES):
        T_w_imu[i, :3, :3] = rot(roll[i], pitch[i], yaw[i])
        T_w_imu[i, :3, 3] = pos[i]
    T_w_lidar = T_w_imu @ np.linalg.inv(hom(TR_IMU_VELO))[None]

    # objects in world coords: (track_id, type, l, w, h, path(frame)->(x,y,z,yaw))
    objs = []
    for k in range(6):  # parked along the road, visible ahead of the ego
        d = 8 + 7 * k
        side = 1 if k % 2 else -1
        base = pos[0] + d * np.array([np.cos(0.45), np.sin(0.45), 0]) + side * 4.5 * np.array([-np.sin(0.45), np.cos(0.45), 0])
        yaw_o = 0.45 + RNG.normal(0, 0.1)
        objs.append((k, 'Car', 4.2, 1.7, 1.5, lambda f, b=base.copy(), y=yaw_o: (b[0], b[1], -1.0, y)))
    for k in range(2):  # moving cars (same direction, faster than ego)
        start = pos[0] + (15 + 10 * k) * np.array([np.cos(0.4), np.sin(0.4), 0])
        objs.append((10 + k, 'Van' if k else 'Car', 4.8, 1.9, 1.8,
                     lambda f, s=start.copy(): (s[0] + 1.2 * f * np.cos(0.4), s[1] + 1.2 * f * np.sin(0.4), -1.0, 0.4)))
    return T_w_imu, T_w_lidar, objs


def world_to_lidar_box(T_w_lidar_i, x, y, z, yaw_w, l, w, h):
    T = np.linalg.inv(T_w_lidar_i)
    c = T[:3, :3] @ np.array([x, y, z]) + T[:3, 3]
    hv = T[:3, :3] @ np.array([np.cos(yaw_w), np.sin(yaw_w), 0.0])  # independent of align_boxes
    return np.array([*c, l, w, h, np.arctan2(hv[1], hv[0])])


def write_sequence(root, T_w_imu, T_w_lidar, objs):
    split = os.path.join(root, 'nested', 'training')  # nested on purpose: tests discover()
    for d in ('oxts', 'calib', 'label_02'):
        os.makedirs(os.path.join(split, d), exist_ok=True)
    os.makedirs(os.path.join(split, 'velodyne', SEQ), exist_ok=True)

    # calib (tracking style, some keys with ':' some without)
    with open(os.path.join(split, 'calib', f'{SEQ}.txt'), 'w') as f:
        for name in ('P0:', 'P1:'):
            f.write(name + ' ' + ' '.join(f'{v:e}' for v in P2.ravel()) + '\n')
        f.write('P2: ' + ' '.join(f'{v:e}' for v in P2.ravel()) + '\n')
        f.write('P3: ' + ' '.join(f'{v:e}' for v in P2.ravel()) + '\n')
        f.write('R_rect ' + ' '.join(f'{v:e}' for v in R_RECT.ravel()) + '\n')
        f.write('Tr_velo_cam ' + ' '.join(f'{v:e}' for v in TR_VELO_CAM.ravel()) + '\n')
        f.write('Tr_imu_velo ' + ' '.join(f'{v:e}' for v in TR_IMU_VELO.ravel()) + '\n')

    # oxts via inverse Mercator (absolute frame = world shifted to lat0/lon0)
    lat0, lon0 = 49.011, 8.4237
    scale = np.cos(np.radians(lat0))
    tx0 = scale * lon0 * np.pi * EARTH_RADIUS / 180
    ty0 = scale * EARTH_RADIUS * np.log(np.tan((90 + lat0) * np.pi / 360))
    with open(os.path.join(split, 'oxts', f'{SEQ}.txt'), 'w') as f:
        for i in range(N_FRAMES):
            R = T_w_imu[i, :3, :3]
            tx, ty, tz = T_w_imu[i, :3, 3] + [tx0, ty0, 115.0]
            lon = tx / (scale * EARTH_RADIUS) * 180 / np.pi
            lat = 360 / np.pi * np.arctan(np.exp(ty / (scale * EARTH_RADIUS))) - 90
            yaw = np.arctan2(R[1, 0], R[0, 0])
            pitch = -np.arcsin(R[2, 0])
            roll = np.arctan2(R[2, 1], R[2, 2])
            vals = [lat, lon, tz, roll, pitch, yaw] + [0.0] * 24
            f.write(' '.join(f'{v:.12f}' for v in vals) + '\n')

    calib = kt.read_calib(os.path.join(split, 'calib', f'{SEQ}.txt'))
    gt = {}
    with open(os.path.join(split, 'label_02', f'{SEQ}.txt'), 'w') as f:
        for i in range(N_FRAMES):
            if i != MISSING:
                pts = RNG.normal(0, 10, (500, 4)).astype(np.float32)
                pts.tofile(os.path.join(split, 'velodyne', SEQ, f'{i:06d}.bin'))
            for tid, typ, l, w, h, path in objs:
                x, y, z, yw = path(i)
                b = world_to_lidar_box(T_w_lidar[i], x, y, z, yw, l, w, h)
                if not (0 < b[0] < 70):
                    continue
                gt[(i, tid)] = (b, typ)
                bottom = kt.lidar_to_rect(b[None, :3] - [0, 0, h / 2], calib)[0]
                ry = kt.wrap_angle(-b[6] - np.pi / 2)
                f.write(f'{i} {tid} {typ} 0 0 -10 0 0 50 50 {h:.6f} {w:.6f} {l:.6f} '
                        f'{bottom[0]:.6f} {bottom[1]:.6f} {bottom[2]:.6f} {ry:.6f}\n')
            f.write(f'{i} -1 DontCare -1 -1 -10 0 0 1 1 -1 -1 -1 -1000 -1000 -1000 -10\n')
    return split, gt


def make_cache(cache_dir, gt):
    per = {}
    for i in range(N_FRAMES):
        if i == MISSING:
            continue
        rows = []
        for (f, tid), (b, typ) in gt.items():
            if f != i:
                continue
            noisy = b.copy()
            noisy[:3] += RNG.normal(0, 0.05, 3)
            rows.append([*noisy, RNG.uniform(0.3, 0.95), 0])
        rows.append([RNG.uniform(5, 60), RNG.uniform(-30, 30), -1, 0.8, 0.6, 1.7, 0.1, 0.07, 1])  # low-score FP ped
        per[i] = np.array(rows, dtype=np.float32)
    save_sequence(cache_dir, SEQ, per)


def check(name, cond, detail=''):
    print(f"  [{'OK' if cond else 'FAIL'}] {name} {detail}")
    assert cond, name


def main():
    T_w_imu, T_w_lidar, objs = make_world()
    with tempfile.TemporaryDirectory() as root:
        split, gt = write_sequence(root, T_w_imu, T_w_lidar, objs)
        print('1) kitti_tracking')
        paths = kt.TrackingPaths.discover(root)
        check('discover nested layout', paths.velodyne.endswith('training/velodyne'))
        check('sequence listing', paths.sequences() == [SEQ])
        check('missing sweep skipped', MISSING not in paths.frames(SEQ) and len(paths.frames(SEQ)) == N_FRAMES - 1)
        calib = kt.read_calib(os.path.join(paths.calib, f'{SEQ}.txt'))
        labels = kt.read_labels(os.path.join(paths.label_02, f'{SEQ}.txt'), calib)
        err = max(np.abs(labels.boxes_lidar[(labels.frame == f) & (labels.track_id == tid)][0, :6] - b[:6]).max()
                  for (f, tid), (b, _) in gt.items())
        yaw_err = max(abs(kt.wrap_angle(labels.boxes_lidar[(labels.frame == f) & (labels.track_id == tid)][0, 6] - b[6]))
                      for (f, tid), (b, _) in gt.items())
        check('label camera->lidar round trip', err < 1e-4 and yaw_err < 1e-4, f'(max xyz/dim err {err:.2e}, yaw {yaw_err:.2e})')
        pts = np.array([[10, 0, -1], [10, 20, -1], [-5, 0, 0]], dtype=np.float64)
        check('FOV mask (front in, side out, behind out)', kt.fov_mask(pts, calib, (375, 1242)).tolist() == [True, False, False])

        print('2) ego_pose_align')
        poses = SequencePoses(paths)
        P = poses(SEQ)
        P_true = np.linalg.inv(T_w_lidar[0])[None] @ T_w_lidar
        # world frame = IMU pose of frame 0, so compare relative lidar poses
        P_rel = np.linalg.inv(P[0])[None] @ P
        check('OXTS->Mercator->pose matches GT trajectory', np.abs(P_rel - P_true).max() < 1e-3,
              f'(max err {np.abs(P_rel - P_true).max():.1e})')
        t, s = 40, 37
        static = [(tid) for tid, typ, *_ in objs if tid < 10 and (t, tid) in gt and (s, tid) in gt]
        res = [np.linalg.norm(align_boxes(gt[(s, k)][0][None], poses.T(SEQ, t, s))[0, :3] - gt[(t, k)][0][:3]) for k in static]
        dyaw = [abs(kt.wrap_angle(align_boxes(gt[(s, k)][0][None], poses.T(SEQ, t, s))[0, 6] - gt[(t, k)][0][6])) for k in static]
        raw = [np.linalg.norm(gt[(s, k)][0][:3] - gt[(t, k)][0][:3]) for k in static]
        check('parked cars align t-3 -> t', max(res) < 0.02 and max(dyaw) < 0.01,
              f'(aligned max {max(res):.4f} m vs raw {np.mean(raw):.2f} m, dyaw {np.degrees(max(dyaw)):.3f} deg)')
        extra = align_boxes(np.array([[1, 2, 3, 4, 5, 6, 0.1, 0.42, 2]], np.float32), np.eye(4))
        check('extra columns (score, class) untouched', np.allclose(extra[0, 7:], [0.42, 2]))

        print('3) sanity_check_alignment (CLI, GT mode)')
        rc = sanity_main(['--root', root, '--seqs', SEQ])
        check('sanity check PASS', rc == 0)

        print('4) detection cache + token_builder')
        cache_dir = os.path.join(root, 'cache')
        make_cache(cache_dir, gt)
        cache = DetectionCache(cache_dir)
        check('cache round trip', cache.get(SEQ, MISSING) is None and len(cache.get(SEQ, 10)) > 0)
        rc = sanity_main(['--root', root, '--seqs', SEQ, '--det_cache', cache_dir])
        check('sanity check PASS (detection mode)', rc == 0)

        cfg = TokenConfig(K=5, max_query=20, max_per_frame=20)
        tb = TokenBuilder(cache, poses, cfg)
        sample = tb.build(SEQ, 36)  # window t-5..t = 31..36 contains missing sweep 33 at index 2
        check('token dim = 13', sample['query'].shape == (20, 13) and cfg.token_dim == 13)
        check('online window t-K..t shape (K+1, N, D)', sample['memory'].shape == (6, 20, 13))
        check('frame offsets t-K..t', sample['frame_offsets'].tolist() == [-5, -4, -3, -2, -1, 0])
        check('missing sweep -> padded slot', sample['frame_valid'].tolist() == [True, True, False, True, True, True]
              and not sample['memory_mask'][2].any() and sample['memory_pad_mask'][2].all())
        v = sample['memory'][0][sample['memory_mask'][0]]
        v_cur = sample['memory'][5][sample['memory_mask'][5]]
        check('dt normalised (-1 at t-K, 0 at t)', np.allclose(v[:, -1], -1.0) and np.allclose(v_cur[:, -1], 0.0))
        check('one-hot classes', np.allclose(v[:, 9:12].sum(1), 1))
        check('sin^2+cos^2 = 1', np.allclose(v[:, 6] ** 2 + v[:, 7] ** 2, 1, atol=1e-5))
        # static cars from t-1 (slot 4) align onto their frame-t detections
        q = sample['query_raw'][sample['query_mask']]
        m = sample['memory_raw'][4][sample['memory_mask'][4]]
        q_car, m_car = q[q[:, 8] == 0], m[(m[:, 8] == 0) & (m[:, 7] > 0.2)]
        d = np.linalg.norm(m_car[:, None, :2] - q_car[None, :, :2], axis=-1).min(1)
        check('aligned t-1 memory matches query', np.median(d) < 0.3, f'(median NN dist {np.median(d):.3f} m)')
        early = tb.build(SEQ, 2)
        check('sequence start -> padding', early['frame_valid'].tolist() == [False, False, False, True, True, True])
        off = TokenBuilder(cache, poses, TokenConfig(K=5, offline=True)).build(SEQ, 57)
        check('offline window t-K..t+K (2K+1=11)',
              off['frame_offsets'].tolist() == [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5]
              and off['frame_valid'][-5:].tolist() == [True, True, False, False, False])
        hist_only = TokenBuilder(cache, poses, TokenConfig(K=5, max_per_frame=20, include_current_in_memory=False)).build(SEQ, 36)
        check('history-only option t-K..t-1 (K=5)', hist_only['memory'].shape == (5, 20, 13))
        b = collate([sample, tb.build(SEQ, 40)])
        kv, kv_pad, kv_raw = flatten_memory(b)
        check('collate + flatten_memory batch',
              b['memory'].shape == (2, 6, 20, 13) and kv.shape == (2, 120, 13)
              and kv_pad.shape == (2, 120) and kv_raw.shape == (2, 120, 9))

        print('5) cache_detections.postprocess (mocked tensors)')
        from ltom.cache_detections import postprocess

        class FakeT(np.ndarray):
            def detach(self): return self
            def cpu(self): return self
            def numpy(self): return np.asarray(self)
        pred = {'pred_boxes': np.random.rand(150, 7).view(FakeT), 'pred_scores': np.linspace(0, 1, 150).view(FakeT),
                'pred_labels': np.full(150, 2).view(FakeT)}
        out = postprocess(pred, 0.05, 100)
        check('score>=0.05, top-100, 0-based class, sorted', out.shape == (100, 9) and out[:, 7].min() >= 0.05
              and np.all(np.diff(out[:, 7]) <= 0) and np.all(out[:, 8] == 1))
    print('\nALL LTOM PIPELINE TESTS PASSED')


if __name__ == '__main__':
    main()
