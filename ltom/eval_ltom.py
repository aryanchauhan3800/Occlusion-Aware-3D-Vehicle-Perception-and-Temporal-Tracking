"""
Streaming Evaluation Suite for Recurrent Track-Query LTOMFormer vs. CenterPoint & MoDAR (ltom/eval_ltom.py).

Computes exact rotated BEV & 3D IoU and KITTI AP_R40 in pure NumPy across the exact
`VAL_SEQS` target frames (`1,810` frames):
  - Single-Frame Cached CenterPoint baseline
  - MoDAR Stage-2 baselines (`MoDAR-Stat`, `MoDAR-CV`, `MoDAR-MP3`)
  - Recurrent Track-Query `LTOMFormer` (`J=1` and `J=3`) streamed causally per drive

Usage:
    python -m ltom.eval_ltom \
        --root /kaggle/input \
        --det_cache /kaggle/working/ltom_cache/training \
        --include_modar --modar_mp_ckpt /kaggle/working/ltom_ckpts/modar_mp3.pth \
        --ckpts LTOM-J1:/kaggle/working/ltom_ckpts/best_ltom_J1.pth LTOM-J3:/kaggle/working/ltom_ckpts/best_ltom_J3.pth \
        --out /kaggle/working/ltom_eval_report.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader

from .dataset import LTOMDataset, iter_streaming_sequences
from .ghosts import GhostConfig, default_ltom_token_config
from .iou3d import bev_and_3d_iou_matrix, bev_nms
from .model import LTOMConfig, LTOMFormer, TrackMemoryState


# ─────────────────────────── KITTI R40 AP Calculation ─────────────────────────
def ap_r40(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Standard KITTI 40-point AP_R40 in [0, 100]."""
    if len(recalls) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    recall_pts = np.linspace(1.0 / 40.0, 1.0, 40)
    ap_sum = 0.0
    for r in recall_pts:
        idx = np.where(recalls >= r)[0]
        if len(idx) > 0:
            ap_sum += float(np.max(mpre[idx + 1]))
    return (ap_sum / 40.0) * 100.0


def evaluate_ap_slice(
    preds_by_frame: List[Tuple[np.ndarray, np.ndarray]],
    gts_by_frame: List[Dict[str, np.ndarray]],
    iou_thresh: float = 0.70,
    metric: str = '3d',
    gt_filter_fn: Optional[Callable[[Dict[str, np.ndarray]], np.ndarray]] = None,
) -> Dict[str, float]:
    """Evaluate Car AP_R40 across frames with proper ignore-masking for out-of-slice GTs."""
    all_records: List[Tuple[float, int, int]] = []
    total_target_gts = 0

    for (p_boxes, p_scores), gt_entry in zip(preds_by_frame, gts_by_frame):
        g_boxes = gt_entry['boxes']
        if len(g_boxes) == 0:
            target_mask = np.zeros(0, dtype=bool)
        elif gt_filter_fn is None:
            target_mask = np.ones(len(g_boxes), dtype=bool)
        else:
            target_mask = gt_filter_fn(gt_entry)

        total_target_gts += int(target_mask.sum())
        if len(p_boxes) == 0:
            continue

        order = np.argsort(-p_scores, kind='stable')
        p_boxes_s = p_boxes[order]
        p_scores_s = p_scores[order]

        if len(g_boxes) == 0:
            for sc in p_scores_s:
                all_records.append((float(sc), 0, 1))
            continue

        iou_bev, iou_3d = bev_and_3d_iou_matrix(p_boxes_s, g_boxes)
        ious = iou_3d if metric == '3d' else iou_bev

        target_idx = np.flatnonzero(target_mask)
        ignore_idx = np.flatnonzero(~target_mask)
        used_targets = set()

        for pi, sc in enumerate(p_scores_s):
            best_t = -1
            best_iou = iou_thresh
            for ti in target_idx:
                if ti in used_targets:
                    continue
                if ious[pi, ti] >= best_iou:
                    best_iou = float(ious[pi, ti])
                    best_t = int(ti)
            if best_t >= 0:
                used_targets.add(best_t)
                all_records.append((float(sc), 1, 0))
                continue
            if len(ignore_idx) > 0 and float(np.max(ious[pi, ignore_idx])) >= iou_thresh:
                continue
            all_records.append((float(sc), 0, 1))

    if total_target_gts == 0:
        return {'ap_r40': 0.0, 'num_gt': 0, 'max_recall': 0.0}
    if not all_records:
        return {'ap_r40': 0.0, 'num_gt': int(total_target_gts), 'max_recall': 0.0}

    all_records.sort(key=lambda r: -r[0])
    tp = np.cumsum([r[1] for r in all_records], dtype=np.float64)
    fp = np.cumsum([r[2] for r in all_records], dtype=np.float64)
    recalls = tp / float(total_target_gts)
    precisions = tp / np.maximum(tp + fp, 1e-8)
    return {
        'ap_r40': round(ap_r40(recalls, precisions), 4),
        'num_gt': int(total_target_gts),
        'max_recall': round(float(recalls[-1]), 4),
    }


def _car_slice_suite(
    preds_by_frame: List[Tuple[np.ndarray, np.ndarray]],
    gts_by_frame: List[Dict[str, np.ndarray]],
) -> Dict[str, float]:
    def dist_fn(lo, hi):
        def _f(g):
            d = np.linalg.norm(g['boxes'][:, :2], axis=-1)
            return (d >= lo) & (d < hi)
        return _f

    slices = {
        'overall': None,
        'occ_0': lambda g: g['occluded'] == 0,
        'occ_1': lambda g: g['occluded'] == 1,
        'occ_2plus': lambda g: g['occluded'] >= 2,
        'dist_0_30': dist_fn(0.0, 30.0),
        'dist_30_50': dist_fn(30.0, 50.0),
        'dist_50_plus': dist_fn(50.0, 1e9),
    }
    out = {}
    for sname, fn in slices.items():
        for iou_thr, tag in ((0.70, '070'), (0.50, '050')):
            r_bev = evaluate_ap_slice(preds_by_frame, gts_by_frame, iou_thresh=iou_thr, metric='bev', gt_filter_fn=fn)
            r_3d = evaluate_ap_slice(preds_by_frame, gts_by_frame, iou_thresh=iou_thr, metric='3d', gt_filter_fn=fn)
            out[f'{sname}_bev_{tag}'] = r_bev['ap_r40']
            out[f'{sname}_3d_{tag}'] = r_3d['ap_r40']
            out[f'{sname}_gt'] = r_3d['num_gt']
            out[f'{sname}_recall_{tag}'] = r_3d['max_recall']
    return out


# ─────────────────────────── Streaming Model Evaluation ───────────────────────
@torch.no_grad()
def evaluate_model(
    model: Optional[LTOMFormer],
    dataset_or_loader: Union[LTOMDataset, DataLoader],
    device: torch.device,
    score_thresh: float = 0.05,
    nms_iou: float = 0.1,
    ghost_thresh: float = 0.3,
    ghost_ap_thresh: float = 0.25,
) -> Dict:
    """
    Causally stream `dataset` frame-by-frame per sequence and evaluate Single-Frame
    Cached CenterPoint vs. Recurrent Track-Query `LTOMFormer`.
    """
    dataset = dataset_or_loader.dataset if isinstance(dataset_or_loader, DataLoader) else dataset_or_loader
    assert isinstance(dataset, LTOMDataset)

    base_preds: List[Tuple[np.ndarray, np.ndarray]] = []
    ltom_preds: List[Tuple[np.ndarray, np.ndarray]] = []
    gts_car: List[Dict[str, np.ndarray]] = []

    occ_gt_total = 0
    occ_gt_recalled_by_ghost = 0
    missed_occ_total = 0
    missed_occ_recalled = 0
    ghost_trig_total = 0
    ghost_trig_tp_any = 0
    ghost_trig_tp_occ = 0
    ghost_trig_occ_denom = 0

    assoc_correct = 0
    assoc_total = 0
    vel_abs_errs: List[np.ndarray] = []
    ades: List[float] = []
    fdes: List[float] = []
    infer_ms = 0.0
    frames_seen = 0

    if model is not None:
        model.eval()
        Nv = model.cfg.max_visible

    cur_seq: Optional[str] = None
    state: Optional[TrackMemoryState] = None
    last_gt_to_pred_tid: Dict[int, int] = {}

    for seq, _, is_eval, step_batch, raw_sample in iter_streaming_sequences(dataset):
        if seq != cur_seq:
            cur_seq = seq
            state = None
            last_gt_to_pred_tid = {}

        out = None
        state_in_tids = None
        if model is not None:
            # Never leak ground-truth track IDs during evaluation!
            step_dev = {
                k: (v.to(device) if isinstance(v, torch.Tensor) else v)
                for k, v in step_batch.items()
                if k != 'vis_gt_track_ids'
            }
            state_in_tids = state.track_ids[0].cpu().numpy().copy() if state is not None else np.zeros(model.cfg.max_tracks, dtype=np.int64)
            t0 = time.perf_counter()
            out, state = model.forward_step(step_dev, state)
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            infer_ms += (time.perf_counter() - t0) * 1000.0
            frames_seen += 1

        if not is_eval:
            continue

        # Target frame Car GT
        gm = step_batch['gt_mask'][0].numpy()
        gc = step_batch['gt_classes'][0].numpy()[gm]
        car_m = gc == 0
        gt_b = step_batch['gt_boxes'][0].numpy()[gm][car_m]
        gt_o = step_batch['gt_occluded'][0].numpy()[gm][car_m]
        gt_tid = step_batch['gt_track_ids'][0].numpy()[gm][car_m]
        gt_v = step_batch['gt_vel'][0].numpy()[gm][car_m]
        gt_vv = step_batch['gt_vel_valid'][0].numpy()[gm][car_m]
        gt_fut = step_batch['gt_future_xy'][0].numpy()[gm][car_m]
        gt_futv = step_batch['gt_future_valid'][0].numpy()[gm][car_m]
        gts_car.append({'boxes': gt_b, 'occluded': gt_o})

        # Baseline CenterPoint
        vm = step_batch['vis_mask_orig'][0].numpy()
        vr = step_batch['vis_raw_orig'][0].numpy()[vm]
        vr_car = vr[np.round(vr[:, 8]).astype(np.int64) == 0]
        vr_car = vr_car[vr_car[:, 7] >= score_thresh]
        if len(vr_car) > 0:
            keep = bev_nms(vr_car[:, :7], vr_car[:, 7], iou_thresh=nms_iou)
            base_preds.append((vr_car[keep, :7], vr_car[keep, 7]))
        else:
            base_preds.append((np.zeros((0, 7), np.float32), np.zeros((0,), np.float32)))

        if model is None or out is None:
            continue

        vis_prob = torch.sigmoid(out['vis_exist_logits'][0]).cpu().numpy()
        trk_emit_prob = torch.sigmoid(out['trk_emit_logits'][0]).cpu().numpy()
        trk_in_mask = out['trk_in_mask'][0].cpu().numpy()
        trk_in_cls = out['trk_in_cls'][0].cpu().numpy()
        vis_mask_np = step_batch['vis_mask'][0].numpy()
        vis_cls_np = np.round(step_batch['vis_raw'][0, :, 8].numpy()).astype(np.int64)

        mode_best = out['mode_logits'][0].argmax(dim=-1)
        q_ar = torch.arange(out['pred_boxes'].shape[1], device=device)
        best_boxes = out['pred_boxes'][0, q_ar, mode_best].cpu().numpy()
        pred_vel = out['pred_vel'][0].cpu().numpy()
        pred_fut = out['pred_future_xy'][0].cpu().numpy()
        attn_t2v = out['attn_trk_to_vis'][0].cpu().numpy()  # (Mt, Nv+1)
        vis_assigned_tids = out['vis_assigned_tids'][0].cpu().numpy() if 'vis_assigned_tids' in out else None

        # Visible-Priority NMS: real LiDAR-supported visible boxes are never suppressed by blind ghosts
        trk_in_hits = out['trk_in_hits'][0].cpu().numpy() if 'trk_in_hits' in out else np.full_like(trk_in_cls, 2, dtype=np.float32)
        hits_ok = trk_in_hits >= 2.0
        vis_car_sel = vis_mask_np & (vis_cls_np == 0) & (vis_prob >= score_thresh)
        gh_car_sel = trk_in_mask & (trk_in_cls == 0) & hits_ok & (trk_emit_prob >= ghost_ap_thresh)

        vb_kept = np.zeros((0, 7), np.float32)
        vs_kept = np.zeros((0,), np.float32)
        if vis_car_sel.any():
            vb = best_boxes[:Nv][vis_car_sel]
            vs = vis_prob[vis_car_sel]
            kv = bev_nms(vb, vs, iou_thresh=nms_iou)
            vb_kept, vs_kept = vb[kv], vs[kv]

        gb_kept = np.zeros((0, 7), np.float32)
        gs_kept = np.zeros((0,), np.float32)
        if gh_car_sel.any():
            gb = best_boxes[Nv:][gh_car_sel]
            gs = trk_emit_prob[gh_car_sel]
            kg = bev_nms(gb, gs, iou_thresh=nms_iou)
            gb_kept, gs_kept = gb[kg], gs[kg]
            if len(vb_kept) > 0 and len(gb_kept) > 0:
                iou_gv, _ = bev_and_3d_iou_matrix(gb_kept, vb_kept)
                non_ov = iou_gv.max(axis=1) < nms_iou
                gb_kept, gs_kept = gb_kept[non_ov], gs_kept[non_ov]

        if len(vb_kept) > 0 and len(gb_kept) > 0:
            ltom_preds.append((np.concatenate([vb_kept, gb_kept], axis=0), np.concatenate([vs_kept, gs_kept], axis=0)))
        elif len(vb_kept) > 0:
            ltom_preds.append((vb_kept, vs_kept))
        else:
            ltom_preds.append((gb_kept, gs_kept))

        # Ghost recall & precision on occluded cars
        occ_car_b = gt_b[gt_o >= 1]
        vis_car_b = gt_b[gt_o == 0]
        occ_gt_total += len(occ_car_b)

        gh_eval_sel = trk_in_mask & (trk_in_cls == 0) & hits_ok & (trk_emit_prob >= ghost_thresh)
        gh_boxes = best_boxes[Nv:][gh_eval_sel]
        ghost_trig_total += len(gh_boxes)
        if len(gh_boxes) > 0 and len(occ_car_b) > 0:
            d_occ = np.linalg.norm(occ_car_b[:, None, :2] - gh_boxes[None, :, :2], axis=-1)
            occ_gt_recalled_by_ghost += int((d_occ.min(axis=1) <= 2.0).sum())

        vis_all_car_xy = step_batch['vis_raw'][0, vis_mask_np & (vis_cls_np == 0), :2].numpy()
        if len(occ_car_b) > 0:
            if len(vis_all_car_xy) > 0:
                miss_m = np.linalg.norm(occ_car_b[:, None, :2] - vis_all_car_xy[None, :, :2], axis=-1).min(axis=1) > 1.5
            else:
                miss_m = np.ones(len(occ_car_b), dtype=bool)
            missed_occ_total += int(miss_m.sum())
            if len(gh_boxes) > 0 and miss_m.any():
                d_m = np.linalg.norm(occ_car_b[miss_m][:, None, :2] - gh_boxes[None, :, :2], axis=-1)
                missed_occ_recalled += int((d_m.min(axis=1) <= 2.0).sum())

        if len(gh_boxes) > 0 and len(gt_b) > 0:
            d_all = np.linalg.norm(gh_boxes[:, None, :2] - gt_b[None, :, :2], axis=-1)
            ghost_trig_tp_any += int((d_all.min(axis=1) <= 2.0).sum())
            for gi in range(len(gh_boxes)):
                hit_o = len(occ_car_b) > 0 and np.min(np.linalg.norm(occ_car_b[:, :2] - gh_boxes[gi, :2], axis=-1)) <= 2.0
                hit_v = len(vis_car_b) > 0 and np.min(np.linalg.norm(vis_car_b[:, :2] - gh_boxes[gi, :2], axis=-1)) <= 2.0
                if hit_o:
                    ghost_trig_tp_occ += 1
                    ghost_trig_occ_denom += 1
                elif not hit_v:
                    ghost_trig_occ_denom += 1

        # Match Car GTs against visible + active track predictions for vel_MAE, minADE/minFDE, & true ID assoc_acc
        v_idx = np.flatnonzero(vis_mask_np & (vis_cls_np == 0))
        t_idx = np.flatnonzero(trk_in_mask & (trk_in_cls == 0))
        cand_boxes, cand_vels, cand_futs, cand_tids, cand_rad = [], [], [], [], []
        matched_tk_set = set()
        for vj in v_idx:
            cand_boxes.append(best_boxes[vj])
            cand_vels.append(pred_vel[vj])
            cand_futs.append(pred_fut[vj])
            cand_rad.append(2.0)
            best_k = int(np.argmax(attn_t2v[:, vj] * trk_in_mask.astype(np.float32))) if trk_in_mask.any() else -1
            if best_k >= 0 and attn_t2v[best_k, vj] >= 0.30 and trk_in_mask[best_k]:
                cand_tids.append(int(state_in_tids[best_k]))
                if attn_t2v[best_k, vj] >= 0.50 and np.linalg.norm(best_boxes[Nv + best_k, :2] - best_boxes[vj, :2]) <= 1.5:
                    matched_tk_set.add(best_k)
            elif vis_assigned_tids is not None and int(vis_assigned_tids[vj]) > 0:
                cand_tids.append(int(vis_assigned_tids[vj]))
            else:
                cand_tids.append(-1)
        for tk in t_idx:
            if int(tk) in matched_tk_set:
                continue
            cand_boxes.append(best_boxes[Nv + tk])
            cand_vels.append(pred_vel[Nv + tk])
            cand_futs.append(pred_fut[Nv + tk])
            cand_rad.append(2.5)
            cand_tids.append(int(state_in_tids[tk]))

        if cand_boxes and len(gt_b) > 0:
            cb_arr = np.stack(cand_boxes)
            dists_gq = np.linalg.norm(gt_b[:, None, :2] - cb_arr[None, :, :2], axis=-1)
            valid_p = dists_gq <= np.asarray(cand_rad)[None, :]
            rg, cq = linear_sum_assignment(np.where(valid_p, dists_gq, 1e6))
            for gi, ci in zip(rg, cq):
                if not valid_p[gi, ci]:
                    continue
                if gt_vv[gi]:
                    vel_abs_errs.append(np.abs(cand_vels[ci] - gt_v[gi])[None, :])
                disp = np.linalg.norm(cand_futs[ci] - gt_fut[gi][None, :, :], axis=-1)
                if np.any(gt_futv[gi]):
                    ades.append(float((disp[:, gt_futv[gi]].mean(axis=-1)).min()))
                if gt_futv[gi, -1]:
                    fdes.append(float(disp[:, -1].min()))

                tid_g = int(gt_tid[gi])
                pred_tid_c = cand_tids[ci]
                if tid_g >= 0:
                    if tid_g in last_gt_to_pred_tid and pred_tid_c > 0:
                        assoc_total += 1
                        if pred_tid_c == last_gt_to_pred_tid[tid_g]:
                            assoc_correct += 1
                    if pred_tid_c > 0:
                        last_gt_to_pred_tid[tid_g] = pred_tid_c

    results: Dict = {'baseline_centerpoint': _car_slice_suite(base_preds, gts_car)}
    if model is not None:
        results['ltom'] = _car_slice_suite(ltom_preds, gts_car)
        results['diagnostics'] = {
            'occ_car_gt_total': int(occ_gt_total),
            'ghost_occ_recall': round(occ_gt_recalled_by_ghost / max(occ_gt_total, 1), 4),
            'ghost_missed_occ_total': int(missed_occ_total),
            'ghost_recall_on_missed': round(missed_occ_recalled / max(missed_occ_total, 1), 4),
            'ghost_precision_any': round(ghost_trig_tp_any / max(ghost_trig_total, 1), 4),
            'ghost_precision_occ': round(ghost_trig_tp_occ / max(ghost_trig_occ_denom, 1), 4),
            'ghost_triggered_total': int(ghost_trig_total),
            'assoc_acc': round(assoc_correct / max(assoc_total, 1), 4),
            'assoc_same_track_mass': round(assoc_correct / max(assoc_total, 1), 4),
            'assoc_samples': int(assoc_total),
            'vel_mae_mps': round(float(np.concatenate(vel_abs_errs).mean()), 4) if vel_abs_errs else None,
            'minADE_m': round(float(np.mean(ades)), 4) if ades else None,
            'minFDE_m': round(float(np.mean(fdes)), 4) if fdes else None,
            'params': int(sum(p.numel() for p in model.parameters())),
            'latency_ms_per_frame': round(infer_ms / max(frames_seen, 1), 3),
        }
    return results


def load_ltom_checkpoint(ckpt_path: str, device: torch.device) -> Tuple[LTOMFormer, dict]:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = LTOMConfig(**ck['model_cfg'])
    model = LTOMFormer(cfg).to(device)
    model.load_state_dict(ck['model_state'])
    model.eval()
    return model, ck


def format_comparison_table(report: Dict[str, Dict]) -> str:
    """Pretty-print Single-Frame CenterPoint vs. MoDAR Baselines vs. LTOM (J=1 / J=3)."""
    cols = [('CenterPoint', report['baseline'])]
    for name, res in report['models'].items():
        cols.append((name, res['ltom']))

    col_w = max(14, *(len(c[0]) + 1 for c in cols))
    header = f"{'Metric':<28} | " + ' | '.join(f'{c[0]:>{col_w}}' for c in cols)
    sep = '=' * len(header)
    lines = [sep, 'LTOM vs. MoDAR BENCHMARK REPORT (Car AP_R40 on KITTI Tracking Val Split)', sep, header, '-' * len(header)]

    keys = [
        ('Car 3D AP@0.70 Overall', 'overall_3d_070'),
        ('Car BEV AP@0.70 Overall', 'overall_bev_070'),
        ('Car 3D AP@0.50 Overall', 'overall_3d_050'),
        ('Car 3D AP@0.70 Occ=0', 'occ_0_3d_070'),
        ('Car 3D AP@0.70 Occ=1', 'occ_1_3d_070'),
        ('Car 3D AP@0.70 Occ=2+', 'occ_2plus_3d_070'),
        ('Car BEV AP@0.50 Occ=2+', 'occ_2plus_bev_050'),
        ('Car 3D AP@0.70 0-30m', 'dist_0_30_3d_070'),
        ('Car 3D AP@0.70 30-50m', 'dist_30_50_3d_070'),
        ('Car 3D AP@0.70 50m+', 'dist_50_plus_3d_070'),
    ]
    for label, k in keys:
        vals = ' | '.join(f"{c[1].get(k, 0.0):>{col_w - 1}.2f}%" for c in cols)
        lines.append(f'{label:<28} | {vals}')

    if report['models']:
        m_names = list(report['models'].keys())
        d_hdr = f"{'Temporal / Forecast Metric':<28} | " + ' | '.join(f'{n:>{col_w}}' for n in m_names)
        lines.append('\n' + '-' * len(d_hdr))
        lines.append(d_hdr)
        lines.append('-' * len(d_hdr))

        def _fmt(d, k, fmt_str):
            v = d.get(k)
            return f"{'--':>{col_w}}" if v is None else f"{format(v, fmt_str):>{col_w}}"

        diag_rows = [
            ('ghost_recall_on_missed', 'ghost_recall_on_missed', '.3f'),
            ('ghost_occ_recall (all)', 'ghost_occ_recall', '.3f'),
            ('ghost_precision_any', 'ghost_precision_any', '.3f'),
            ('assoc_acc', 'assoc_acc', '.3f'),
            ('vel_MAE (m/s)', 'vel_mae_mps', '.4f'),
            ('minADE (m)', 'minADE_m', '.4f'),
            ('minFDE (m)', 'minFDE_m', '.4f'),
            ('params', 'params', ',d'),
            ('latency (ms/frame)', 'latency_ms_per_frame', '.3f'),
        ]
        for label, key, fstr in diag_rows:
            vals = ' | '.join(_fmt(report['models'][n]['diagnostics'], key, fstr) for n in m_names)
            lines.append(f'{label:<28} | {vals}')

    return '\n'.join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', required=True, help='KITTI Tracking root (needs oxts, calib, label_02)')
    ap.add_argument('--det_cache', required=True)
    ap.add_argument('--ckpts', nargs='*', default=[], help='name:path pairs, e.g. LTOM-J1:best_J1.pth LTOM-J3:best_J3.pth')
    ap.add_argument('--include_modar', action='store_true',
                    help='Include MoDAR Table-2 baselines (AB3DMOT 3D KF + Stationary / CV / MP3)')
    ap.add_argument('--modar_mp_ckpt', default=None, help='Path to load/save MultiPathLiteForecaster checkpoint')
    ap.add_argument('--split', default='val')
    ap.add_argument('--batch_size', type=int, default=16, help='Unused in streaming mode (CLI compat)')
    ap.add_argument('--workers', type=int, default=2, help='Unused in streaming mode (CLI compat)')
    ap.add_argument('--score_thresh', type=float, default=0.05)
    ap.add_argument('--ghost_ap_thresh', type=float, default=0.25)
    ap.add_argument('--nms_iou', type=float, default=0.1)
    ap.add_argument('--ghost_thresh', type=float, default=0.3)
    ap.add_argument('--out', default=None)
    args = ap.parse_args(argv)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ds = LTOMDataset(
        root=args.root,
        det_cache=args.det_cache,
        split=args.split,
        token_cfg=default_ltom_token_config(),
        ghost_cfg=GhostConfig(),
        training=False,
    )

    baseline_res = evaluate_model(None, ds, device, score_thresh=args.score_thresh, nms_iou=args.nms_iou)
    report: Dict = {'baseline': baseline_res['baseline_centerpoint'], 'models': {}}

    if args.include_modar:
        from .modar_baselines import MultiPathLiteForecaster, evaluate_modar_baseline, train_modar_mp3
        for mname, mode in (('MoDAR-Stat', 'stationary'), ('MoDAR-CV', 'const_vel')):
            res_m = evaluate_modar_baseline(
                ds, predictor_mode=mode, device=device,
                score_thresh=args.score_thresh, ghost_ap_thresh=args.ghost_ap_thresh,
                ghost_thresh=args.ghost_thresh, nms_iou=args.nms_iou,
            )
            report['models'][mname] = {'ltom': res_m['ltom'], 'diagnostics': res_m['diagnostics']}

        if args.modar_mp_ckpt and os.path.exists(args.modar_mp_ckpt):
            ck_mp = torch.load(args.modar_mp_ckpt, map_location=device, weights_only=False)
            mp_model = MultiPathLiteForecaster(num_modes=ck_mp.get('num_modes', 3)).to(device)
            mp_model.load_state_dict(ck_mp['state_dict'])
        else:
            mp_model = train_modar_mp3(args.root, args.det_cache, save_path=args.modar_mp_ckpt, device=device)
        res_mp = evaluate_modar_baseline(
            ds, predictor_mode='mp3', mp_model=mp_model, device=device,
            score_thresh=args.score_thresh, ghost_ap_thresh=args.ghost_ap_thresh,
            ghost_thresh=args.ghost_thresh, nms_iou=args.nms_iou,
        )
        report['models']['MoDAR-MP3'] = {'ltom': res_mp['ltom'], 'diagnostics': res_mp['diagnostics']}

    for spec in args.ckpts:
        if ':' in spec:
            name, path = spec.split(':', 1)
        else:
            name, path = os.path.splitext(os.path.basename(spec))[0], spec
        model, _ = load_ltom_checkpoint(path, device)
        res = evaluate_model(
            model, ds, device,
            score_thresh=args.score_thresh, nms_iou=args.nms_iou,
            ghost_thresh=args.ghost_thresh, ghost_ap_thresh=args.ghost_ap_thresh,
        )
        report['models'][name] = {'ltom': res['ltom'], 'diagnostics': res['diagnostics']}

    print(format_comparison_table(report))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w') as f:
            json.dump(report, f, indent=2)
        print(f'Saved evaluation report -> {args.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
