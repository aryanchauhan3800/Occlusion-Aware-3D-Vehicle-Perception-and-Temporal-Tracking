"""
Exact Rotated BEV & 3D Box IoU + BEV NMS in Pure NumPy (ltom/iou3d.py).
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np


def box_corners_2d(box: np.ndarray) -> np.ndarray:
    """(7,) [x,y,z,l,w,h,yaw] -> (4, 2) CCW corners in XY plane."""
    x, y, _, l, w, _, yaw = [float(v) for v in box[:7]]
    hl, hw = 0.5 * l, 0.5 * w
    local = np.array([[hl, hw], [-hl, hw], [-hl, -hw], [hl, -hw]], dtype=np.float64)
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s], [s, c]], dtype=np.float64)
    return local @ R.T + np.array([x, y], dtype=np.float64)


def _poly_area(pts: np.ndarray) -> float:
    if len(pts) < 3:
        return 0.0
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _clip_polygon(subject: np.ndarray, clip: np.ndarray) -> np.ndarray:
    """Sutherland-Hodgman polygon clipping (clip polygon must be CCW convex)."""
    poly = subject
    for i in range(len(clip)):
        if len(poly) == 0:
            return poly
        a = clip[i]
        b = clip[(i + 1) % len(clip)]
        ab = b - a

        def inside(p):
            return ab[0] * (p[1] - a[1]) - ab[1] * (p[0] - a[0]) >= -1e-9

        def intersect(p1, p2):
            d = p2 - p1
            denom = ab[0] * d[1] - ab[1] * d[0]
            if abs(denom) < 1e-12:
                return 0.5 * (p1 + p2)
            t = (ab[1] * (p1[0] - a[0]) - ab[0] * (p1[1] - a[1])) / denom
            return p1 + t * d

        out = []
        prev = poly[-1]
        prev_in = inside(prev)
        for cur in poly:
            cur_in = inside(cur)
            if cur_in:
                if not prev_in:
                    out.append(intersect(prev, cur))
                out.append(cur)
            elif prev_in:
                out.append(intersect(prev, cur))
            prev, prev_in = cur, cur_in
        poly = np.asarray(out, dtype=np.float64) if out else np.zeros((0, 2), dtype=np.float64)
    return poly


def _single_pair_iou(ba: np.ndarray, bb: np.ndarray, ca: np.ndarray, cb: np.ndarray) -> Tuple[float, float]:
    inter_2d = _poly_area(_clip_polygon(ca, cb))
    if inter_2d <= 0.0:
        return 0.0, 0.0
    area_a = max(float(ba[3] * ba[4]), 1e-8)
    area_b = max(float(bb[3] * bb[4]), 1e-8)
    iou_bev = inter_2d / max(area_a + area_b - inter_2d, 1e-8)

    za_min, za_max = float(ba[2] - 0.5 * ba[5]), float(ba[2] + 0.5 * ba[5])
    zb_min, zb_max = float(bb[2] - 0.5 * bb[5]), float(bb[2] + 0.5 * bb[5])
    z_ov = max(0.0, min(za_max, zb_max) - max(za_min, zb_min))
    if z_ov <= 0.0:
        return iou_bev, 0.0
    inter_3d = inter_2d * z_ov
    vol_a = area_a * max(float(ba[5]), 1e-3)
    vol_b = area_b * max(float(bb[5]), 1e-3)
    iou_3d = inter_3d / max(vol_a + vol_b - inter_3d, 1e-8)
    return iou_bev, iou_3d


def pairwise_bev_and_3d_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Paired diagonal IoU between boxes_a[i] and boxes_b[i] for i in 0..P-1."""
    P = len(boxes_a)
    iou_bev = np.zeros(P, dtype=np.float32)
    iou_3d = np.zeros(P, dtype=np.float32)
    if P == 0:
        return iou_bev, iou_3d
    dist = np.linalg.norm(boxes_a[:, :2] - boxes_b[:, :2], axis=-1)
    rad = 0.5 * (np.hypot(boxes_a[:, 3], boxes_a[:, 4]) + np.hypot(boxes_b[:, 3], boxes_b[:, 4]))
    for i in np.flatnonzero(dist <= rad + 1e-4):
        ib, i3 = _single_pair_iou(boxes_a[i], boxes_b[i], box_corners_2d(boxes_a[i]), box_corners_2d(boxes_b[i]))
        iou_bev[i] = ib
        iou_3d[i] = i3
    return iou_bev, iou_3d


def bev_and_3d_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact rotated BEV and 3D IoU matrices between boxes_a (N, 7) and boxes_b (M, 7)."""
    N, M = len(boxes_a), len(boxes_b)
    if N == 0 or M == 0:
        return np.zeros((N, M), dtype=np.float64), np.zeros((N, M), dtype=np.float64)

    iou_bev = np.zeros((N, M), dtype=np.float64)
    iou_3d = np.zeros((N, M), dtype=np.float64)
    corners_a = [box_corners_2d(b) for b in boxes_a]
    corners_b = [box_corners_2d(b) for b in boxes_b]

    rad_a = 0.5 * np.hypot(boxes_a[:, 3], boxes_a[:, 4])
    rad_b = 0.5 * np.hypot(boxes_b[:, 3], boxes_b[:, 4])
    dist_mat = np.linalg.norm(boxes_a[:, None, :2] - boxes_b[None, :, :2], axis=-1)
    cand_i, cand_j = np.where(dist_mat <= (rad_a[:, None] + rad_b[None, :] + 1e-4))
    for i, j in zip(cand_i, cand_j):
        iou_bev[i, j], iou_3d[i, j] = _single_pair_iou(boxes_a[i], boxes_b[j], corners_a[i], corners_b[j])
    return iou_bev, iou_3d


def bev_nms(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.1) -> np.ndarray:
    """Greedy rotated BEV NMS; returns indices kept in descending score order."""
    if len(boxes) == 0:
        return np.zeros(0, dtype=np.int64)
    order = np.argsort(-scores, kind='stable')
    keep: List[int] = []
    while len(order) > 0:
        cur = int(order[0])
        keep.append(cur)
        if len(order) == 1:
            break
        rest = order[1:]
        ious, _ = bev_and_3d_iou_matrix(boxes[cur:cur + 1], boxes[rest])
        order = rest[ious[0] <= iou_thresh]
    return np.array(keep, dtype=np.int64)
