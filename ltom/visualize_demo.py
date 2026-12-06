"""
BEV + Camera 3D Occlusion Recovery Demo Video & Keyframe Generator (ltom/visualize_demo.py).

Streams a KITTI Tracking validation drive causally with a trained `LTOMFormer`
checkpoint, compares Single-Frame `CenterPoint` vs. `LTOMFormer` (including recovered
occluded `[GHOST]` predictions + `0.5s` CTRA future trajectories), automatically finds
the strongest occlusion-recovery clip, and renders:
  - Side-by-side 2-panel Camera 3D wireframe + LiDAR BEV video (`.mp4` or `.gif` fallback)
  - Top-4 distinct occlusion-recovery keyframe PNGs in `<out_dir>/keyframes/`

Usage:
    python -m ltom.visualize_demo \
        --root /kaggle/input \
        --det_cache /kaggle/working/ltom_cache/training \
        --ckpt /kaggle/working/ltom_ckpts/best_ltom_J1.pth \
        --clip_frames 60 --out_dir /kaggle/working/demo_out --hf_upload
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Polygon
import numpy as np
import torch

from .dataset import LTOMDataset, iter_streaming_sequences
from .eval_ltom import load_ltom_checkpoint
from .ghosts import GhostConfig, default_ltom_token_config
from .iou3d import bev_and_3d_iou_matrix, bev_nms
from .kitti_tracking import DEFAULT_IMAGE_SHAPE, lidar_to_rect, load_points, read_calib
from .model import LTOMFormer, TrackMemoryState

_BOX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def boxes_to_corners_3d(boxes: np.ndarray) -> np.ndarray:
    """Convert `(N, >=7)` LiDAR boxes `[x, y, z, l, w, h, yaw]` to `(N, 8, 3)` 3D corners."""
    if len(boxes) == 0:
        return np.zeros((0, 8, 3), dtype=np.float32)
    b = np.asarray(boxes, dtype=np.float32)
    l, w, h, yaw = b[:, 3], b[:, 4], b[:, 5], b[:, 6]

    dx = np.stack([l / 2, l / 2, -l / 2, -l / 2, l / 2, l / 2, -l / 2, -l / 2], axis=1)
    dy = np.stack([w / 2, -w / 2, -w / 2, w / 2, w / 2, -w / 2, -w / 2, w / 2], axis=1)
    dz = np.stack([h / 2, h / 2, h / 2, h / 2, -h / 2, -h / 2, -h / 2, -h / 2], axis=1)

    c = np.cos(yaw)[:, None]
    s = np.sin(yaw)[:, None]
    x = b[:, 0:1] + c * dx - s * dy
    y = b[:, 1:2] + s * dx + c * dy
    z = b[:, 2:3] + dz
    return np.stack([x, y, z], axis=-1)


def project_boxes_to_image(
    boxes: np.ndarray,
    calib: Dict[str, np.ndarray],
    img_shape: Tuple[int, int],
) -> List[Optional[np.ndarray]]:
    """Project `(N, 7)` LiDAR boxes into camera pixels `(8, 2)` or `None` if behind camera / outside FOV."""
    corners = boxes_to_corners_3d(boxes)
    if len(corners) == 0:
        return []
    H, W = img_shape
    flat = corners.reshape(-1, 3)
    rect = lidar_to_rect(flat, calib)
    hom = np.hstack([rect, np.ones((len(rect), 1))]) @ calib['P2'].T
    depth = hom[:, 2].reshape(len(boxes), 8)
    with np.errstate(divide='ignore', invalid='ignore'):
        uv = (hom[:, :2] / hom[:, 2:3]).reshape(len(boxes), 8, 2)

    out: List[Optional[np.ndarray]] = []
    for i in range(len(boxes)):
        if float(np.min(depth[i])) <= 0.5 or not np.all(np.isfinite(uv[i])):
            out.append(None)
            continue
        u_min, u_max = float(np.min(uv[i, :, 0])), float(np.max(uv[i, :, 0]))
        v_min, v_max = float(np.min(uv[i, :, 1])), float(np.max(uv[i, :, 1]))
        if u_max < 0 or u_min >= W or v_max < 0 or v_min >= H:
            out.append(None)
            continue
        out.append(uv[i])
    return out


def draw_box_3d_on_ax(ax, corners_2d: np.ndarray, color: str, lw: float = 1.6, ls: str = '-', label: Optional[str] = None):
    for a, b in _BOX_EDGES:
        ax.plot([corners_2d[a, 0], corners_2d[b, 0]], [corners_2d[a, 1], corners_2d[b, 1]], color=color, linewidth=lw, linestyle=ls)
    if label:
        tx = float(np.clip(np.min(corners_2d[:, 0]), 4, ax.get_xlim()[1] - 40))
        ty = float(max(12.0, np.min(corners_2d[:, 1]) - 4.0))
        ax.text(
            tx, ty, label, color=color, fontsize=7.5, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.15', facecolor='#0B0F17', alpha=0.75, edgecolor=color, linewidth=0.7),
        )


def draw_bev_box(ax, box7: np.ndarray, color: str, lw: float = 1.6, ls: str = '-', fill_alpha: float = 0.0, text: Optional[str] = None):
    cx, cy, _, l, w, _, yaw = [float(v) for v in box7[:7]]
    dx = np.array([l / 2, l / 2, -l / 2, -l / 2], dtype=np.float32)
    dy = np.array([w / 2, -w / 2, -w / 2, w / 2], dtype=np.float32)
    c, s = np.cos(yaw), np.sin(yaw)
    # Plot y left (horizontal axis = -y) and x forward (vertical axis = +x) for intuitive driving BEV
    wx = cx + c * dx - s * dy
    wy = cy + s * dx + c * dy
    pts_xy = np.column_stack([-wy, wx])
    poly = Polygon(pts_xy, closed=True, edgecolor=color, facecolor=color if fill_alpha > 0 else 'none',
                   alpha=fill_alpha if fill_alpha > 0 else 1.0, linewidth=lw, linestyle=ls)
    ax.add_patch(poly)
    if fill_alpha > 0:
        border = Polygon(pts_xy, closed=True, edgecolor=color, facecolor='none', linewidth=lw, linestyle=ls)
        ax.add_patch(border)
    # Heading tick
    hx = cx + 0.55 * l * c
    hy = cy + 0.55 * l * s
    ax.plot([-cy, -hy], [cx, hx], color=color, linewidth=max(1.0, lw * 0.8))
    if text:
        ax.text(-cy + 0.4, cx + 0.4, text, color=color, fontsize=7.5, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.15', facecolor='#0B0F17', alpha=0.75, edgecolor='none'))


@torch.no_grad()
def collect_demo_frames(
    dataset: LTOMDataset,
    model: LTOMFormer,
    device: torch.device,
    seq: Optional[str] = None,
    score_thresh: float = 0.05,
    ghost_thresh: float = 0.30,
    nms_iou: float = 0.10,
) -> Dict[str, List[Dict]]:
    """Stream `dataset` causally and collect frame records grouped by sequence."""
    model.eval()
    Nv = model.cfg.max_visible
    orig_seqs = list(dataset.seqs)
    if seq is not None:
        dataset.seqs = [seq]

    by_seq: Dict[str, List[Dict]] = {}
    cur_seq = None
    state: Optional[TrackMemoryState] = None

    try:
        for s, f, _, step_batch, _ in iter_streaming_sequences(dataset):
            if s != cur_seq:
                cur_seq = s
                state = None
                by_seq[s] = []

            step_dev = {
                k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                for k, v in step_batch.items()
                if k != 'vis_gt_track_ids'
            }
            out, state = model.forward_step(step_dev, state)

            gm = step_batch['gt_mask'][0].numpy()
            gc = step_batch['gt_classes'][0].numpy()[gm]
            car_m = gc == 0
            gt_b = step_batch['gt_boxes'][0].numpy()[gm][car_m]
            gt_o = step_batch['gt_occluded'][0].numpy()[gm][car_m]

            vm_orig = step_batch['vis_mask_orig'][0].numpy()
            vr_orig = step_batch['vis_raw_orig'][0].numpy()[vm_orig]
            cp_car = vr_orig[(np.round(vr_orig[:, 8]).astype(np.int64) == 0) & (vr_orig[:, 7] >= score_thresh)]
            if len(cp_car) > 0:
                cp_keep = bev_nms(cp_car[:, :7], cp_car[:, 7], iou_thresh=nms_iou)
                cp_b = cp_car[cp_keep, :7]
                cp_s = cp_car[cp_keep, 7]
            else:
                cp_b = np.zeros((0, 7), np.float32)
                cp_s = np.zeros((0,), np.float32)

            vis_prob = torch.sigmoid(out['vis_exist_logits'][0]).cpu().numpy()
            trk_emit_prob = torch.sigmoid(out['trk_emit_logits'][0]).cpu().numpy()
            trk_in_mask = out['trk_in_mask'][0].cpu().numpy()
            trk_in_cls = out['trk_in_cls'][0].cpu().numpy()
            trk_in_hits = out['trk_in_hits'][0].cpu().numpy() if 'trk_in_hits' in out else np.full_like(trk_in_cls, 2, dtype=np.float32)
            trk_in_tids = out['trk_in_tids'][0].cpu().numpy()
            vis_mask_np = step_batch['vis_mask'][0].numpy()
            vis_cls_np = np.round(step_batch['vis_raw'][0, :, 8].numpy()).astype(np.int64)

            mode_best = out['mode_logits'][0].argmax(dim=-1)
            q_ar = torch.arange(out['pred_boxes'].shape[1], device=device)
            best_boxes = out['pred_boxes'][0, q_ar, mode_best].cpu().numpy()
            best_fut = out['pred_future_xy'][0, q_ar, mode_best].cpu().numpy()

            vis_sel = vis_mask_np & (vis_cls_np == 0) & (vis_prob >= max(score_thresh, 0.20))
            vb_kept = np.zeros((0, 7), np.float32)
            vs_kept = np.zeros((0,), np.float32)
            vf_kept = np.zeros((0, best_fut.shape[1], 2), np.float32)
            if vis_sel.any():
                vb, vs, vf = best_boxes[:Nv][vis_sel], vis_prob[vis_sel], best_fut[:Nv][vis_sel]
                kv = bev_nms(vb, vs, iou_thresh=nms_iou)
                vb_kept, vs_kept, vf_kept = vb[kv], vs[kv], vf[kv]

            gh_sel = trk_in_mask & (trk_in_cls == 0) & (trk_in_hits >= 2.0) & (trk_emit_prob >= ghost_thresh)
            gb_kept = np.zeros((0, 7), np.float32)
            gs_kept = np.zeros((0,), np.float32)
            gtid_kept = np.zeros((0,), np.int64)
            gf_kept = np.zeros((0, best_fut.shape[1], 2), np.float32)
            if gh_sel.any():
                gb, gs, gtid, gf = best_boxes[Nv:][gh_sel], trk_emit_prob[gh_sel], trk_in_tids[gh_sel], best_fut[Nv:][gh_sel]
                kg = bev_nms(gb, gs, iou_thresh=nms_iou)
                gb_kept, gs_kept, gtid_kept, gf_kept = gb[kg], gs[kg], gtid[kg], gf[kg]
                if len(vb_kept) > 0 and len(gb_kept) > 0:
                    iou_gv, _ = bev_and_3d_iou_matrix(gb_kept, vb_kept)
                    non_ov = iou_gv.max(axis=1) < nms_iou
                    gb_kept, gs_kept, gtid_kept, gf_kept = gb_kept[non_ov], gs_kept[non_ov], gtid_kept[non_ov], gf_kept[non_ov]

            occ_b = gt_b[gt_o >= 1]
            missed_mask = np.zeros(len(occ_b), dtype=bool)
            rec_count = 0
            if len(occ_b) > 0:
                if len(cp_b) > 0:
                    missed_mask = np.linalg.norm(occ_b[:, None, :2] - cp_b[None, :, :2], axis=-1).min(axis=1) > 1.5
                else:
                    missed_mask = np.ones(len(occ_b), dtype=bool)
                if missed_mask.any() and len(gb_kept) > 0:
                    rec_count = int((np.linalg.norm(occ_b[missed_mask][:, None, :2] - gb_kept[None, :, :2], axis=-1).min(axis=1) <= 2.0).sum())

            by_seq[s].append({
                'seq': s,
                'frame': int(f),
                'gt_boxes': gt_b,
                'gt_occ': gt_o,
                'missed_occ_boxes': occ_b[missed_mask] if len(occ_b) > 0 else np.zeros((0, 7), np.float32),
                'cp_boxes': cp_b,
                'cp_scores': cp_s,
                'vis_boxes': vb_kept,
                'vis_scores': vs_kept,
                'vis_fut': vf_kept,
                'ghost_boxes': gb_kept,
                'ghost_scores': gs_kept,
                'ghost_tids': gtid_kept,
                'ghost_fut': gf_kept,
                'recovered_missed': rec_count,
            })
    finally:
        dataset.seqs = orig_seqs
    return by_seq


def select_best_window(by_seq: Dict[str, List[Dict]], clip_frames: int = 60) -> Tuple[str, List[Dict]]:
    """Select the `(seq, frames)` window maximizing recovered occluded missed vehicles."""
    best_score = -1.0
    best_seq = next(iter(by_seq))
    best_slice = by_seq[best_seq][:clip_frames]

    for seq, records in by_seq.items():
        if not records:
            continue
        w = min(clip_frames, len(records))
        vals = np.array([r['recovered_missed'] * 10.0 + len(r['ghost_boxes']) * 0.25 for r in records], dtype=np.float64)
        csum = np.concatenate([[0.0], np.cumsum(vals)])
        win_scores = csum[w:] - csum[:-w]
        idx = int(np.argmax(win_scores))
        if float(win_scores[idx]) > best_score:
            best_score = float(win_scores[idx])
            best_seq = seq
            best_slice = records[idx:idx + w]
    return best_seq, best_slice


def render_demo_frame(
    fig: plt.Figure,
    rec: Dict,
    dataset: LTOMDataset,
    calib: Dict[str, np.ndarray],
) -> None:
    """Render one 2-panel (Left Camera 3D + LiDAR BEV) comparison frame onto `fig`."""
    fig.clear()
    fig.patch.set_facecolor('#0B0F17')
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1.0], wspace=0.06, top=0.86, bottom=0.07, left=0.03, right=0.98)
    ax_cam = fig.add_subplot(gs[0, 0])
    ax_bev = fig.add_subplot(gs[0, 1])

    seq, f = rec['seq'], rec['frame']
    img_arr = None
    img_shape = DEFAULT_IMAGE_SHAPE
    if dataset.paths.image_02 is not None:
        img_p = os.path.join(dataset.paths.image_02, seq, f'{f:06d}.png')
        if os.path.exists(img_p):
            img_arr = plt.imread(img_p)
            img_shape = (int(img_arr.shape[0]), int(img_arr.shape[1]))

    H, W = img_shape
    ax_cam.set_facecolor('#111827')
    if img_arr is not None:
        ax_cam.imshow(img_arr)
    else:
        ax_cam.set_xlim(0, W)
        ax_cam.set_ylim(H, 0)
        ax_cam.text(W * 0.5, H * 0.5, f'Camera Frame {seq}/{f:06d}\n(image_02 omitted in cache-only mode)',
                    color='#9CA3AF', ha='center', va='center', fontsize=10)
    ax_cam.set_xlim(0, W)
    ax_cam.set_ylim(H, 0)
    ax_cam.set_xticks([])
    ax_cam.set_yticks([])
    ax_cam.set_title('Camera 3D View: Missed GT (Green Dashed) vs. LTOM Ghost (Orange)', color='#E5E7EB', fontsize=10, pad=6)

    for c2 in project_boxes_to_image(rec['missed_occ_boxes'], calib, img_shape):
        if c2 is not None:
            draw_box_3d_on_ax(ax_cam, c2, color='#22C55E', lw=1.4, ls='--')
    for idx_v, c2 in enumerate(project_boxes_to_image(rec['vis_boxes'], calib, img_shape)):
        if c2 is not None and rec['vis_scores'][idx_v] >= 0.30:
            draw_box_3d_on_ax(ax_cam, c2, color='#38BDF8', lw=1.3, ls='-')
    for idx_g, c2 in enumerate(project_boxes_to_image(rec['ghost_boxes'], calib, img_shape)):
        if c2 is not None:
            lbl = f"GHOST #{int(rec['ghost_tids'][idx_g])} ({rec['ghost_scores'][idx_g]:.2f})"
            draw_box_3d_on_ax(ax_cam, c2, color='#F97316', lw=2.3, ls='-', label=lbl)

    # Right panel: Bird's-Eye View
    ax_bev.set_facecolor('#0F172A')
    if dataset.paths.velodyne is not None:
        bin_p = dataset.paths.lidar_file(seq, f)
        if os.path.exists(bin_p):
            pts = load_points(bin_p)
            m_pts = (pts[:, 0] >= 0.0) & (pts[:, 0] <= 60.0) & (np.abs(pts[:, 1]) <= 25.0) & (pts[:, 2] >= -2.5) & (pts[:, 2] <= 2.5)
            p_sub = pts[m_pts][::3]
            ax_bev.scatter(-p_sub[:, 1], p_sub[:, 0], s=0.6, c='#475569', alpha=0.55)

    for g_b, occ_g in zip(rec['gt_boxes'], rec['gt_occ']):
        draw_bev_box(ax_bev, g_b, color='#94A3B8' if occ_g == 0 else '#E2E8F0', lw=1.0, ls='--')
    for m_b in rec['missed_occ_boxes']:
        draw_bev_box(ax_bev, m_b, color='#22C55E', lw=1.8, ls='--')
    for cp_b in rec['cp_boxes']:
        draw_bev_box(ax_bev, cp_b, color='#3B82F6', lw=1.1, ls=':')
    for vb, vs, vf in zip(rec['vis_boxes'], rec['vis_scores'], rec['vis_fut']):
        draw_bev_box(ax_bev, vb, color='#38BDF8', lw=1.5, ls='-', fill_alpha=0.10)
        if vs >= 0.30 and len(vf) > 0:
            ax_bev.plot([-vb[1], *(-vf[:, 1])], [vb[0], *vf[:, 0]], color='#38BDF8', linewidth=1.1, alpha=0.7)
    for gb, gs, gtid, gf in zip(rec['ghost_boxes'], rec['ghost_scores'], rec['ghost_tids'], rec['ghost_fut']):
        draw_bev_box(ax_bev, gb, color='#F97316', lw=2.4, ls='-', fill_alpha=0.22, text=f'G#{int(gtid)} {gs:.2f}')
        if len(gf) > 0:
            ax_bev.plot([-gb[1], *(-gf[:, 1])], [gb[0], *gf[:, 0]], color='#FDBA74', linewidth=1.8, linestyle='-')

    ax_bev.plot(0.0, 0.0, marker='^', markersize=8, color='#FACC15')
    ax_bev.set_xlim(25.0, -25.0)
    ax_bev.set_ylim(0.0, 60.0)
    ax_bev.set_xlabel('Lateral Y (m)  [Left <--> Right]', color='#CBD5E1', fontsize=9)
    ax_bev.set_ylabel('Forward Range X (m)', color='#CBD5E1', fontsize=9)
    ax_bev.tick_params(colors='#94A3B8', labelsize=8)
    ax_bev.grid(True, color='#1E293B', linewidth=0.6)
    ax_bev.set_title('LiDAR BEV: CenterPoint (Blue) vs. LTOM Vis (Cyan) & Ghost (Orange)', color='#E5E7EB', fontsize=10, pad=6)

    rec_n = int(rec['recovered_missed'])
    badge = f"   |   OCCLUSION RECOVERED (+{rec_n} missed car)" if rec_n > 0 else f"   |   Active Ghosts: {len(rec['ghost_boxes'])}"
    title_col = '#FB923C' if rec_n > 0 else '#F8FAFC'
    fig.suptitle(
        f"LTOMFormer Occlusion Recovery Demo   |   KITTI Seq {seq} Frame {f:04d}   |   CenterPoint Missed Occ: {len(rec['missed_occ_boxes'])}{badge}",
        color=title_col, fontsize=12, fontweight='bold', y=0.955,
    )


def generate_demo(
    root: str,
    det_cache: str,
    ckpt_path: str,
    out_dir: str,
    seq: Optional[str] = None,
    split: str = 'val',
    clip_frames: int = 60,
    fps: int = 8,
    ghost_thresh: float = 0.30,
    device: Optional[torch.device] = None,
) -> Dict:
    """Stream `VAL_SEQS`, pick best occlusion-recovery clip, and render video + keyframe PNGs."""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ds = LTOMDataset(
        root=root, det_cache=det_cache, split=split,
        token_cfg=default_ltom_token_config(), ghost_cfg=GhostConfig(), training=False,
    )
    model, _ = load_ltom_checkpoint(ckpt_path, device)
    by_seq = collect_demo_frames(ds, model, device, seq=seq, ghost_thresh=ghost_thresh)
    chosen_seq, clip_recs = select_best_window(by_seq, clip_frames=clip_frames)
    calib = read_calib(os.path.join(ds.paths.calib, f'{chosen_seq}.txt'))

    os.makedirs(out_dir, exist_ok=True)
    kf_dir = os.path.join(out_dir, 'keyframes')
    os.makedirs(kf_dir, exist_ok=True)

    # Save top-4 distinct occlusion-recovery keyframes
    ranked = sorted(range(len(clip_recs)), key=lambda i: (clip_recs[i]['recovered_missed'], len(clip_recs[i]['ghost_boxes'])), reverse=True)
    picked: List[int] = []
    for idx in ranked:
        if all(abs(idx - p) >= 3 for p in picked):
            picked.append(idx)
        if len(picked) == 4:
            break
    if not picked and clip_recs:
        picked = [0]

    fig = plt.figure(figsize=(15, 5.4), dpi=130)
    keyframe_paths: List[str] = []
    for rank_i, rec_i in enumerate(picked, start=1):
        render_demo_frame(fig, clip_recs[rec_i], ds, calib)
        kp = os.path.join(kf_dir, f'keyframe_r{rank_i}_{chosen_seq}_f{clip_recs[rec_i]["frame"]:04d}.png')
        fig.savefig(kp, facecolor=fig.get_facecolor())
        keyframe_paths.append(kp)

    # Render animation (MP4 if ffmpeg is present, else GIF)
    def _update(i: int):
        render_demo_frame(fig, clip_recs[i], ds, calib)
        return []

    anim = animation.FuncAnimation(fig, _update, frames=len(clip_recs), interval=1000 // max(fps, 1), blit=False)
    has_ffmpeg = shutil.which('ffmpeg') is not None
    if has_ffmpeg:
        video_path = os.path.join(out_dir, f'ltom_occlusion_demo_{chosen_seq}.mp4')
        anim.save(video_path, writer=animation.FFMpegWriter(fps=fps, bitrate=2400))
    else:
        video_path = os.path.join(out_dir, f'ltom_occlusion_demo_{chosen_seq}.gif')
        anim.save(video_path, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)

    return {
        'seq': chosen_seq,
        'num_frames': len(clip_recs),
        'total_recovered_missed': int(sum(r['recovered_missed'] for r in clip_recs)),
        'video_path': video_path,
        'keyframe_paths': keyframe_paths,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', required=True)
    ap.add_argument('--det_cache', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--seq', default=None)
    ap.add_argument('--split', default='val')
    ap.add_argument('--clip_frames', type=int, default=60)
    ap.add_argument('--fps', type=int, default=8)
    ap.add_argument('--ghost_thresh', type=float, default=0.30)
    ap.add_argument('--out_dir', default='/kaggle/working/demo_out')
    ap.add_argument('--hf_upload', action='store_true')
    args = ap.parse_args(argv)

    res = generate_demo(
        root=args.root, det_cache=args.det_cache, ckpt_path=args.ckpt,
        out_dir=args.out_dir, seq=args.seq, split=args.split,
        clip_frames=args.clip_frames, fps=args.fps, ghost_thresh=args.ghost_thresh,
    )
    print(f"[Demo] Seq={res['seq']} | frames={res['num_frames']} | missed_occ_recalled={res['total_recovered_missed']} -> {res['video_path']}", flush=True)
    for kp in res['keyframe_paths']:
        print(f'  Keyframe -> {kp}', flush=True)

    if args.hf_upload:
        try:
            sys.path.insert(0, '/kaggle/working')
            import kaggle_autosave as autosave
            autosave.setup()
            autosave.upload(res['video_path'], f"demo_out/{os.path.basename(res['video_path'])}")
            for kp in res['keyframe_paths']:
                autosave.upload(kp, f"demo_out/keyframes/{os.path.basename(kp)}")
        except Exception as e:
            print(f'[Demo] HF upload skipped: {e}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
