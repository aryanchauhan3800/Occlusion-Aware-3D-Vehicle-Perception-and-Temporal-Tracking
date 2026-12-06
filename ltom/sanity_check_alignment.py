"""
Sanity check for ego-pose alignment on KITTI Tracking.

Idea: when the ego car is moving, a parked car shifts by metres in raw LiDAR
coordinates between frames, but after `align_boxes` it should land on itself.
For every Car/Van GT track visible in frames s in {t-3, t-2, t-1} and t:

    raw residual     = || box_s.xy - box_t.xy ||
    aligned residual = || align(box_s, T_t_from_s).xy - box_t.xy ||

A pair is counted as "static" when its aligned residual over the full window is
small (< --static_gate, default 1.0 m) while the ego moved > --min_ego_motion.
PASS  <=>  median aligned residual of static pairs < --tol (0.3 m)
           and the same pairs have a large raw residual (proves alignment did real work).
An identity-transform negative control is printed alongside.

Usage:
    python -m ltom.sanity_check_alignment --root /kaggle/input/kitti-tracking --seqs 0000 0005 0010
    python -m ltom.sanity_check_alignment --root ... --det_cache /kaggle/working/ltom_cache  # detection mode
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

from .ego_pose_align import SequencePoses, align_boxes
from .kitti_tracking import TrackingPaths, read_calib, read_labels, wrap_angle

STATIC_CLASSES = ('Car', 'Van')


def _gt_pairs(paths, poses, seq, offsets, min_ego_motion):
    calib = read_calib(os.path.join(paths.calib, f'{seq}.txt'))
    labels = read_labels(os.path.join(paths.label_02, f'{seq}.txt'), calib)
    P = poses(seq)
    rows = []
    max_off = max(offsets)
    for t in np.unique(labels.frame):
        if t - max_off < 0 or t >= len(P):
            continue
        cur = labels.at(t, STATIC_CLASSES)
        # long-gap aligned residual decides "static" (independent of the shorter gaps we report)
        far = labels.at(t - max_off, STATIC_CLASSES)
        if np.linalg.norm(P[t, :3, 3] - P[t - max_off, :3, 3]) < min_ego_motion:
            continue
        far_al = align_boxes(far.boxes_lidar, poses.T(seq, t, t - max_off))
        far_res = {tid: np.linalg.norm(b[:2] - cur.boxes_lidar[cur.track_id == tid][0, :2])
                   for tid, b in zip(far.track_id, far_al) if tid in cur.track_id}
        for k in offsets:
            prev = labels.at(t - k, STATIC_CLASSES)
            T = poses.T(seq, t, t - k)
            al = align_boxes(prev.boxes_lidar, T)
            for tid, b_raw, b_al in zip(prev.track_id, prev.boxes_lidar, al):
                m = cur.track_id == tid
                if not m.any() or tid not in far_res:
                    continue
                bt = cur.boxes_lidar[m][0]
                rows.append((seq, t, k, tid, far_res[tid],
                             np.linalg.norm(b_raw[:2] - bt[:2]),
                             np.linalg.norm(b_al[:2] - bt[:2]),
                             abs(wrap_angle(b_al[6] - bt[6])),
                             np.linalg.norm(b_al[:3] - bt[:3])))
    return rows


def _det_pairs(paths, poses, cache, seq, offsets, min_ego_motion, min_score=0.5):
    """Detection mode: nearest same-class detection in frame t after alignment (no GT ids needed)."""
    per = cache[seq]
    P = poses(seq)
    rows = []
    max_off = max(offsets)
    for t in sorted(per):
        if t - max_off not in per or t >= len(P):
            continue
        if np.linalg.norm(P[t, :3, 3] - P[t - max_off, :3, 3]) < min_ego_motion:
            continue
        cur = per[t][(per[t][:, 7] >= min_score) & (per[t][:, 8] == 0)]
        if not len(cur):
            continue
        for k in offsets:
            if t - k not in per:
                continue
            prev = per[t - k][(per[t - k][:, 7] >= min_score) & (per[t - k][:, 8] == 0)]
            if not len(prev):
                continue
            al = align_boxes(prev, poses.T(seq, t, t - k))
            d_al = np.linalg.norm(al[:, None, :2] - cur[None, :, :2], axis=-1)
            d_raw = np.linalg.norm(prev[:, None, :2] - cur[None, :, :2], axis=-1)
            j = d_al.argmin(1)
            for i in range(len(prev)):
                rows.append((seq, t, k, i, d_al[i, j[i]], d_raw[i].min(), d_al[i, j[i]],
                             abs(wrap_angle(al[i, 6] - cur[j[i], 6])), d_al[i, j[i]]))
    return rows


def summarize(rows, static_gate, tol, label='GT'):
    if not rows:
        print('No valid pairs found (need labels + ego motion).')
        return False
    a = np.array([r[4:] for r in rows], dtype=float)  # far_res, raw, aligned_xy, dyaw, aligned_xyz
    static = a[:, 0] < static_gate
    print(f'\n=== Ego-pose alignment sanity check ({label}) ===')
    print(f'pairs total: {len(a)}   static (window residual < {static_gate} m): {static.sum()}')
    if static.sum() == 0:
        print('No static cars found — try other sequences (e.g. 0000, 0003, 0005, 0010, 0011).')
        return False
    s = a[static]
    med_al, p90_al, med_raw = np.median(s[:, 2]), np.percentile(s[:, 2], 90), np.median(s[:, 1])
    print(f'static pairs  raw     residual  median {med_raw:7.3f} m   (identity transform = negative control)')
    print(f'static pairs  aligned residual  median {med_al:7.3f} m   p90 {p90_al:.3f} m   '
          f'xyz median {np.median(s[:, 4]):.3f} m')
    print(f'static pairs  aligned |dyaw|    median {np.degrees(np.median(s[:, 3])):6.2f} deg')
    print(f'fraction of static pairs within {tol} m: {(s[:, 2] < tol).mean() * 100:.1f}%')
    for k in sorted(set(r[2] for r in rows)):
        mk = static & (np.array([r[2] for r in rows]) == k)
        if mk.any():
            print(f'  offset t-{k}:  n={mk.sum():5d}  raw {np.median(a[mk, 1]):6.3f} m  ->  aligned {np.median(a[mk, 2]):6.3f} m')
    ok = med_al < tol and med_raw > 3 * tol
    print('RESULT:', 'PASS ✅' if ok else 'FAIL ❌')
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', required=True, help='KITTI Tracking root (searched recursively)')
    ap.add_argument('--split', default='training')
    ap.add_argument('--seqs', nargs='*', default=None)
    ap.add_argument('--offsets', nargs='*', type=int, default=[1, 2, 3])
    ap.add_argument('--tol', type=float, default=0.3)
    ap.add_argument('--static_gate', type=float, default=1.0)
    ap.add_argument('--min_ego_motion', type=float, default=1.0, help='metres between t-max_off and t')
    ap.add_argument('--det_cache', default=None, help='use cached detections instead of GT labels')
    args = ap.parse_args(argv)

    paths = TrackingPaths.discover(args.root, args.split)
    poses = SequencePoses(paths)
    seqs = args.seqs or paths.sequences()
    rows = []
    if args.det_cache:
        from .detection_cache import DetectionCache
        cache = DetectionCache(args.det_cache)
        for seq in seqs:
            if cache.has(seq):
                rows += _det_pairs(paths, poses, cache, seq, args.offsets, args.min_ego_motion)
        label = 'detections'
    else:
        assert paths.label_02, 'label_02 not found; pass --det_cache to use detections instead.'
        for seq in seqs:
            if os.path.exists(os.path.join(paths.label_02, f'{seq}.txt')):
                rows += _gt_pairs(paths, poses, seq, args.offsets, args.min_ego_motion)
        label = 'GT tracks'
    ok = summarize(rows, args.static_gate, args.tol, label)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
