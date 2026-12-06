"""
Diagnostic Suite for Recurrent Track-Query LTOMFormer (ltom/diagnose_ghosts.py).

Audits how well the learned Recurrent Track-Query Transformer remembers, propagates,
emits, and associates occluded vehicles across driving sequences without any
hand-written ghost generation rules:
    1. Pre-Decoder NeuralTrackPropagator active-slot recall (1m / 2m / 3m BEV).
    2. Exact GT, detector-missed, active-slot, and miss-cause attribution counts.
    3. Occlusion-duration breakdown (`1`, `2-3`, `4-5`, `6-10`, `11+` frames).
    4. Track survival (`p_alive`), learned ghost emission (`p_emit`), and duplicate suppression.
    5. End-to-end prediction funnel (`prior -> decoder -> thresh -> BEV NMS -> final TP/FP`).
    6. Persistent track ID continuity (`assoc_acc`) across visible & post-occlusion re-emergence.

Usage:
    python -m ltom.diagnose_ghosts \
        --root /kaggle/input \
        --det_cache /kaggle/working/ltom_cache/training \
        --ckpt /kaggle/working/ltom_ckpts/best_ltom_J1.pth \
        --split val \
        --out /kaggle/working/ghost_diagnostic_report.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from typing import Dict, List, Optional

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from .dataset import LTOMDataset, iter_streaming_sequences
from .eval_ltom import evaluate_model, load_ltom_checkpoint
from .ghosts import GhostConfig, default_ltom_token_config
from .iou3d import bev_and_3d_iou_matrix
from .model import LTOMFormer, TrackMemoryState

OCC_DURATION_BUCKETS = ('1', '2-3', '4-5', '6-10', '11+')


def _bucket_occ_streak(streak: int) -> str:
    if streak <= 1:
        return '1'
    if streak <= 3:
        return '2-3'
    if streak <= 5:
        return '4-5'
    if streak <= 10:
        return '6-10'
    return '11+'


def _safe_rate(num: int, den: int) -> float:
    return round(float(num) / max(int(den), 1), 4)


def _summary_stats(vals: List[float]) -> Dict[str, Optional[float]]:
    if not vals:
        return {'count': 0, 'min': None, 'p25': None, 'median': None, 'mean': None, 'p75': None, 'p90': None, 'max': None}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        'count': int(len(arr)),
        'min': round(float(np.min(arr)), 4),
        'p25': round(float(np.percentile(arr, 25)), 4),
        'median': round(float(np.median(arr)), 4),
        'mean': round(float(np.mean(arr)), 4),
        'p75': round(float(np.percentile(arr, 75)), 4),
        'p90': round(float(np.percentile(arr, 90)), 4),
        'max': round(float(np.max(arr)), 4),
    }


def _compute_sequence_histories(dataset: LTOMDataset) -> Dict:
    histories: Dict = {}
    min_score = float(dataset.token_cfg.min_score)
    for seq in dataset.seqs:
        if seq not in dataset.seq_gt or not dataset.cache.has(seq):
            continue
        sgt = dataset.seq_gt[seq]
        per_cache = dataset.cache.load(seq)
        all_frames = sorted(set(sgt.by_frame.keys()) | set(per_cache.keys()))
        if not all_frames:
            continue
        occ_streak: Dict[int, int] = {}
        miss_streak: Dict[int, int] = {}
        for f in range(0, max(all_frames) + 1):
            gt_f = sgt.by_frame.get(f)
            dets_f = per_cache.get(f)
            car_det_xy = None
            if dets_f is not None and len(dets_f) > 0:
                cm = (np.round(dets_f[:, 8]).astype(np.int64) == 0) & (dets_f[:, 7] >= min_score)
                if np.any(cm):
                    car_det_xy = dets_f[cm, :2]
            new_occ, new_miss = {}, {}
            if gt_f is not None and len(gt_f['boxes']) > 0:
                for box, cid, tid, occ in zip(gt_f['boxes'], gt_f['classes'], gt_f['track_ids'], gt_f['occluded']):
                    tid_i = int(tid)
                    if int(cid) != 0 or tid_i < 0:
                        continue
                    prev_o = occ_streak.get(tid_i, 0)
                    cur_o = (prev_o + 1) if int(occ) >= 1 else 0
                    new_occ[tid_i] = cur_o
                    has_det = car_det_xy is not None and float(np.min(np.linalg.norm(car_det_xy - box[:2], axis=-1))) <= 1.5
                    prev_m = miss_streak.get(tid_i, 0)
                    cur_m = 0 if has_det else (prev_m + 1)
                    new_miss[tid_i] = cur_m
                    histories[(seq, f, tid_i)] = {
                        'occ_streak': cur_o,
                        'prev_occ_streak': prev_o,
                        'det_miss_streak': cur_m,
                        'prev_det_miss_streak': prev_m,
                    }
            occ_streak, miss_streak = new_occ, new_miss
    return histories


@torch.no_grad()
def run_ghost_diagnostics(
    dataset: LTOMDataset,
    model: Optional[LTOMFormer] = None,
    device: Optional[torch.device] = None,
    score_thresh: float = 0.05,
    ghost_thresh: float = 0.30,
    ghost_ap_thresh: float = 0.25,
    nms_iou: float = 0.10,
) -> Dict:
    """Stream `dataset` causally and audit all 6 track/ghost diagnostic dimensions."""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    histories = _compute_sequence_histories(dataset)
    if model is not None:
        model.eval()
        Nv = model.cfg.max_visible

    num_frames = 0
    occ_counts = Counter()
    cov_stats = {
        'occ_ge1_vis_car_1p5m': 0, 'occ_ge1_det_missed_car': 0,
        'occ_ge2_vis_car_1p5m': 0, 'occ_ge2_det_missed_car': 0,
    }
    slot_stats = {'total_active_car_slots': 0, 'per_frame_active': []}
    pre_recall = {
        'occ_ge1': {'den': 0, 'prior_1m': 0, 'prior_2m': 0, 'prior_3m': 0},
        'occ_ge2': {'den': 0, 'prior_1m': 0, 'prior_2m': 0, 'prior_3m': 0},
        'det_missed_occ_ge1': {'den': 0, 'prior_1m': 0, 'prior_2m': 0, 'prior_3m': 0},
    }
    miss_reasons_2m = {
        'already_has_vis_car_le_1p5m': 0,
        'det_missed_gt_2m_from_active_track_prior': 0,
    }

    dur_occ_stats = {
        b: {
            'count': 0, 'det_missed': 0, 'pre_prior_2m': 0, 'pre_prior_2m_det_missed': 0,
            'post_emit_2m_0p05': 0, 'post_emit_2m_0p30': 0, 'post_emit_2m_0p30_det_missed': 0,
        }
        for b in OCC_DURATION_BUCKETS
    }
    funnel = {
        'active_car_slots': 0,
        'prior_occ_ge1_le_2m': 0,
        'post_raw_occ_ge1_le_2m': 0,
        'emit_ge_0p05_count': 0, 'emit_ge_0p05_occ_le_2m': 0,
        'emit_ge_0p25_count': 0, 'emit_ge_0p25_occ_le_2m': 0,
        'emit_ge_0p30_count': 0, 'emit_ge_0p30_occ_le_2m': 0,
        'emit_ge_0p30_det_missed_le_2m': 0,
    }
    pos_missed_probs: List[float] = []
    pos_vis_cov_probs: List[float] = []
    neg_slot_probs: List[float] = []
    pos_missed_obj: List[float] = []
    pos_vis_cov_obj: List[float] = []
    neg_slot_obj: List[float] = []
    pos_missed_unobs: List[float] = []
    pos_vis_cov_unobs: List[float] = []
    neg_slot_unobs: List[float] = []

    assoc_audit = {
        'total_gt_checked': 0, 'correct_id': 0,
        'continuous_t1_checked': 0, 'continuous_t1_correct': 0,
        'reemerge_checked': 0, 'reemerge_correct': 0,
        'coasted_checked': 0, 'coasted_correct': 0,
    }

    cur_seq = None
    state: Optional[TrackMemoryState] = None
    last_gt_to_pred_tid: Dict[int, int] = {}

    for seq, f, is_eval, step_batch, _ in iter_streaming_sequences(dataset):
        if seq != cur_seq:
            cur_seq = seq
            state = None
            last_gt_to_pred_tid = {}

        out = None
        state_in_tids = None
        if model is not None:
            step_dev = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in step_batch.items() if k != 'vis_gt_track_ids'}
            state_in_tids = state.track_ids[0].cpu().numpy().copy() if state is not None else np.zeros(model.cfg.max_tracks, dtype=np.int64)
            out, state = model.forward_step(step_dev, state)

        if not is_eval:
            continue

        num_frames += 1
        gm = step_batch['gt_mask'][0].numpy()
        gc = step_batch['gt_classes'][0].numpy()[gm]
        car_m = gc == 0
        gt_b = step_batch['gt_boxes'][0].numpy()[gm][car_m]
        gt_o = step_batch['gt_occluded'][0].numpy()[gm][car_m]
        gt_tid = step_batch['gt_track_ids'][0].numpy()[gm][car_m]

        vm = step_batch['vis_mask'][0].numpy()
        vcls = np.round(step_batch['vis_raw'][0, :, 8].numpy()).astype(np.int64)
        vis_car_xy = step_batch['vis_raw'][0, vm & (vcls == 0), :2].numpy()

        prior_car_xy = np.zeros((0, 2), dtype=np.float32)
        emit_05_xy = np.zeros((0, 2), dtype=np.float32)
        emit_25_xy = np.zeros((0, 2), dtype=np.float32)
        emit_30_xy = np.zeros((0, 2), dtype=np.float32)
        post_all_xy = np.zeros((0, 2), dtype=np.float32)

        if out is not None:
            trk_m = out['trk_in_mask'][0].cpu().numpy()
            trk_c = out['trk_in_cls'][0].cpu().numpy()
            trk_hits = out['trk_in_hits'][0].cpu().numpy() if 'trk_in_hits' in out else np.full_like(trk_c, 2, dtype=np.float32)
            trk_car = trk_m & (trk_c == 0)
            hits_car_ok = (trk_hits >= 2.0)[trk_car]
            n_tc = int(trk_car.sum())
            slot_stats['total_active_car_slots'] += n_tc
            slot_stats['per_frame_active'].append(n_tc)
            funnel['active_car_slots'] += n_tc

            prior_boxes = out['trk_boxes_prior'][0].cpu().numpy()[trk_car]
            prior_car_xy = prior_boxes[:, :2]

            mode_best = out['mode_logits'][0].argmax(dim=-1)
            q_ar = torch.arange(out['pred_boxes'].shape[1], device=device)
            best_boxes = out['pred_boxes'][0, q_ar, mode_best].cpu().numpy()
            emit_probs = torch.sigmoid(out['trk_emit_logits'][0]).cpu().numpy()[trk_car]
            obj_probs = torch.sigmoid(out['trk_obj_logits'][0]).cpu().numpy()[trk_car] if 'trk_obj_logits' in out else emit_probs
            unobs_probs = torch.sigmoid(out['trk_unobs_logits'][0]).cpu().numpy()[trk_car] if 'trk_unobs_logits' in out else emit_probs
            post_car_boxes = best_boxes[Nv:][trk_car]
            post_all_xy = post_car_boxes[:, :2]
            emit_05_xy = post_all_xy[hits_car_ok & (emit_probs >= score_thresh)]
            emit_25_xy = post_all_xy[hits_car_ok & (emit_probs >= ghost_ap_thresh)]
            emit_30_xy = post_all_xy[hits_car_ok & (emit_probs >= ghost_thresh)]

            funnel['emit_ge_0p05_count'] += len(emit_05_xy)
            funnel['emit_ge_0p25_count'] += len(emit_25_xy)
            funnel['emit_ge_0p30_count'] += len(emit_30_xy)

            occ_car_b = gt_b[gt_o >= 1]
            if len(occ_car_b) > 0:
                if len(prior_car_xy) > 0:
                    funnel['prior_occ_ge1_le_2m'] += int((np.linalg.norm(occ_car_b[:, None, :2] - prior_car_xy[None, :, :2], axis=-1).min(axis=1) <= 2.0).sum())
                if len(post_all_xy) > 0:
                    funnel['post_raw_occ_ge1_le_2m'] += int((np.linalg.norm(occ_car_b[:, None, :2] - post_all_xy[None, :, :2], axis=-1).min(axis=1) <= 2.0).sum())
                if len(emit_05_xy) > 0:
                    funnel['emit_ge_0p05_occ_le_2m'] += int((np.linalg.norm(occ_car_b[:, None, :2] - emit_05_xy[None, :, :2], axis=-1).min(axis=1) <= 2.0).sum())
                if len(emit_25_xy) > 0:
                    funnel['emit_ge_0p25_occ_le_2m'] += int((np.linalg.norm(occ_car_b[:, None, :2] - emit_25_xy[None, :, :2], axis=-1).min(axis=1) <= 2.0).sum())
                if len(emit_30_xy) > 0:
                    funnel['emit_ge_0p30_occ_le_2m'] += int((np.linalg.norm(occ_car_b[:, None, :2] - emit_30_xy[None, :, :2], axis=-1).min(axis=1) <= 2.0).sum())

            for ti_s, xy_s in enumerate(post_all_xy):
                pr = float(emit_probs[ti_s])
                po = float(obj_probs[ti_s])
                pu = float(unobs_probs[ti_s])
                hit_gt = len(gt_b) > 0 and float(np.min(np.linalg.norm(gt_b[:, :2] - xy_s, axis=-1))) <= 2.5
                if not hit_gt:
                    neg_slot_probs.append(pr)
                    neg_slot_obj.append(po)
                    neg_slot_unobs.append(pu)
                elif len(occ_car_b) > 0 and float(np.min(np.linalg.norm(occ_car_b[:, :2] - xy_s, axis=-1))) <= 2.5:
                    has_vis = len(vis_car_xy) > 0 and float(np.min(np.linalg.norm(vis_car_xy - xy_s, axis=-1))) <= 1.5
                    if has_vis:
                        pos_vis_cov_probs.append(pr)
                        pos_vis_cov_obj.append(po)
                        pos_vis_cov_unobs.append(pu)
                    else:
                        pos_missed_probs.append(pr)
                        pos_missed_obj.append(po)
                        pos_missed_unobs.append(pu)

            # Association tracking ID audit
            attn_t2v = out['attn_trk_to_vis'][0].cpu().numpy()
            v_idx = np.flatnonzero(vm & (vcls == 0))
            t_idx = np.flatnonzero(trk_car)
            cb, cid_t, crad, ckind = [], [], [], []
            for vj in v_idx:
                cb.append(best_boxes[vj])
                crad.append(2.0)
                bk = int(np.argmax(attn_t2v[:, vj] * trk_m.astype(np.float32))) if trk_m.any() else -1
                if bk >= 0 and attn_t2v[bk, vj] >= 0.30:
                    cid_t.append(int(state_in_tids[bk]))
                    ckind.append('vis')
                else:
                    cid_t.append(-1)
                    ckind.append('vis')
            for tk in t_idx:
                cb.append(best_boxes[Nv + tk])
                crad.append(2.5)
                cid_t.append(int(state_in_tids[tk]))
                ckind.append('ghost')
            if cb and len(gt_b) > 0:
                cb_a = np.stack(cb)
                dgq = np.linalg.norm(gt_b[:, None, :2] - cb_a[None, :, :2], axis=-1)
                vp = dgq <= np.asarray(crad)[None, :]
                rg, cq = linear_sum_assignment(np.where(vp, dgq, 1e6))
                for gi, ci in zip(rg, cq):
                    if not vp[gi, ci]:
                        continue
                    tg = int(gt_tid[gi])
                    pt = cid_t[ci]
                    if tg < 0 or pt <= 0:
                        continue
                    h_g = histories.get((seq, f, tg), {})
                    reem = int(h_g.get('prev_det_miss_streak', 0)) >= 1
                    if tg in last_gt_to_pred_tid:
                        ok = (pt == last_gt_to_pred_tid[tg])
                        assoc_audit['total_gt_checked'] += 1
                        if ok: assoc_audit['correct_id'] += 1
                        if ckind[ci] == 'ghost':
                            assoc_audit['coasted_checked'] += 1
                            if ok: assoc_audit['coasted_correct'] += 1
                        elif reem:
                            assoc_audit['reemerge_checked'] += 1
                            if ok: assoc_audit['reemerge_correct'] += 1
                        else:
                            assoc_audit['continuous_t1_checked'] += 1
                            if ok: assoc_audit['continuous_t1_correct'] += 1
                    last_gt_to_pred_tid[tg] = pt

        # Per-GT stats & duration buckets
        for ci in range(len(gt_b)):
            occ_i = int(gt_o[ci])
            occ_counts[occ_i] += 1
            if occ_i < 1:
                continue

            d_vis = float(np.min(np.linalg.norm(vis_car_xy - gt_b[ci, :2], axis=-1))) if len(vis_car_xy) > 0 else np.inf
            d_prior = float(np.min(np.linalg.norm(prior_car_xy - gt_b[ci, :2], axis=-1))) if len(prior_car_xy) > 0 else np.inf
            d_e05 = float(np.min(np.linalg.norm(emit_05_xy - gt_b[ci, :2], axis=-1))) if len(emit_05_xy) > 0 else np.inf
            d_e30 = float(np.min(np.linalg.norm(emit_30_xy - gt_b[ci, :2], axis=-1))) if len(emit_30_xy) > 0 else np.inf
            det_missed = d_vis > 1.5

            if not det_missed:
                cov_stats['occ_ge1_vis_car_1p5m'] += 1
            else:
                cov_stats['occ_ge1_det_missed_car'] += 1
                if d_e30 <= 2.0:
                    funnel['emit_ge_0p30_det_missed_le_2m'] += 1
            if occ_i >= 2:
                if not det_missed:
                    cov_stats['occ_ge2_vis_car_1p5m'] += 1
                else:
                    cov_stats['occ_ge2_det_missed_car'] += 1

            for sk in (['occ_ge1'] + (['occ_ge2'] if occ_i >= 2 else []) + (['det_missed_occ_ge1'] if det_missed else [])):
                pre_recall[sk]['den'] += 1
                if d_prior <= 1.0: pre_recall[sk]['prior_1m'] += 1
                if d_prior <= 2.0: pre_recall[sk]['prior_2m'] += 1
                if d_prior <= 3.0: pre_recall[sk]['prior_3m'] += 1

            if d_prior > 2.0:
                if not det_missed:
                    miss_reasons_2m['already_has_vis_car_le_1p5m'] += 1
                else:
                    miss_reasons_2m['det_missed_gt_2m_from_active_track_prior'] += 1

            hist = histories.get((seq, f, int(gt_tid[ci])), {})
            bk = _bucket_occ_streak(int(hist.get('occ_streak', 1)))
            bd = dur_occ_stats[bk]
            bd['count'] += 1
            if det_missed:
                bd['det_missed'] += 1
                if d_prior <= 2.0: bd['pre_prior_2m_det_missed'] += 1
                if d_e30 <= 2.0: bd['post_emit_2m_0p30_det_missed'] += 1
            if d_prior <= 2.0: bd['pre_prior_2m'] += 1
            if d_e05 <= 2.0: bd['post_emit_2m_0p05'] += 1
            if d_e30 <= 2.0: bd['post_emit_2m_0p30'] += 1

    occ_den = pre_recall['occ_ge1']['den']
    dm_den = pre_recall['det_missed_occ_ge1']['den']
    report: Dict = {
        'config': {
            'seqs': list(dataset.seqs),
            'num_frames': int(num_frames),
            'score_thresh': float(score_thresh),
            'ghost_thresh': float(ghost_thresh),
            'ghost_ap_thresh': float(ghost_ap_thresh),
            'nms_iou': float(nms_iou),
        },
        'counts': {
            'num_frames': int(num_frames),
            'total_car_gt': int(sum(occ_counts.values())),
            'occ_0': int(occ_counts.get(0, 0)),
            'occ_1': int(occ_counts.get(1, 0)),
            'occ_2': int(occ_counts.get(2, 0)),
            'occ_3': int(occ_counts.get(3, 0)),
            'occ_ge1': int(occ_den),
            'occ_ge2': int(pre_recall['occ_ge2']['den']),
            'coverage': cov_stats,
            'active_car_tracks': {
                'total': slot_stats['total_active_car_slots'],
                'mean_per_frame': round(float(np.mean(slot_stats['per_frame_active'])), 2) if slot_stats['per_frame_active'] else 0.0,
            },
        },
        'pre_decoder_track_recall': {
            k: {
                **v,
                'prior_1m_rate': _safe_rate(v['prior_1m'], v['den']),
                'prior_2m_rate': _safe_rate(v['prior_2m'], v['den']),
                'prior_3m_rate': _safe_rate(v['prior_3m'], v['den']),
            }
            for k, v in pre_recall.items()
        },
        'miss_attribution_at_2m': miss_reasons_2m,
        'duration_breakdown': {
            bk: {
                **v,
                'pre_prior_2m_rate': _safe_rate(v['pre_prior_2m'], v['count']),
                'pre_prior_2m_det_missed_rate': _safe_rate(v['pre_prior_2m_det_missed'], v['det_missed']),
                'post_emit_2m_0p30_det_missed_rate': _safe_rate(v['post_emit_2m_0p30_det_missed'], v['det_missed']),
            }
            for bk, v in dur_occ_stats.items()
        },
        'prediction_funnel': {
            **funnel,
            'prior_occ_ge1_rate': _safe_rate(funnel['prior_occ_ge1_le_2m'], occ_den),
            'emit_0p30_occ_ge1_rate': _safe_rate(funnel['emit_ge_0p30_occ_le_2m'], occ_den),
            'emit_0p30_det_missed_rate': _safe_rate(funnel['emit_ge_0p30_det_missed_le_2m'], dm_den),
            'emit_prob_missed_occ_gt': _summary_stats(pos_missed_probs),
            'emit_prob_vis_covered_occ_gt': _summary_stats(pos_vis_cov_probs),
            'emit_prob_background_slots': _summary_stats(neg_slot_probs),
            'obj_prob_missed_occ_gt': _summary_stats(pos_missed_obj),
            'obj_prob_vis_covered_occ_gt': _summary_stats(pos_vis_cov_obj),
            'obj_prob_background_slots': _summary_stats(neg_slot_obj),
            'unobs_prob_missed_occ_gt': _summary_stats(pos_missed_unobs),
            'unobs_prob_vis_covered_occ_gt': _summary_stats(pos_vis_cov_unobs),
            'unobs_prob_background_slots': _summary_stats(neg_slot_unobs),
        },
        'association_audit': {
            **assoc_audit,
            'overall_id_acc': _safe_rate(assoc_audit['correct_id'], assoc_audit['total_gt_checked']),
            'continuous_t1_acc': _safe_rate(assoc_audit['continuous_t1_correct'], assoc_audit['continuous_t1_checked']),
            'reemerge_acc': _safe_rate(assoc_audit['reemerge_correct'], assoc_audit['reemerge_checked']),
            'coasted_acc': _safe_rate(assoc_audit['coasted_correct'], assoc_audit['coasted_checked']),
        },
    }
    return report


def format_diagnostic_report(report: Dict) -> str:
    c = report['counts']
    pre = report['pre_decoder_track_recall']
    fn = report['prediction_funnel']
    aa = report['association_audit']
    lines = [
        '=' * 88,
        f"RECURRENT LTOM DIAGNOSTIC ({len(report['config']['seqs'])} seqs, {c['num_frames']} frames)",
        '=' * 88,
        f"[1-2] Car GTs={c['total_car_gt']} | occ>=1={c['occ_ge1']} (det-missed={c['coverage']['occ_ge1_det_missed_car']}) | "
        f"mean active track slots/frame={c['active_car_tracks']['mean_per_frame']}",
    ]
    for sname in ('occ_ge1', 'occ_ge2', 'det_missed_occ_ge1'):
        r = pre[sname]
        lines.append(f"  Pre-Decoder {sname:<20} (n={r['den']:>4}): 1m={r['prior_1m_rate']*100:5.1f}% | 2m={r['prior_2m_rate']*100:5.1f}% | 3m={r['prior_3m_rate']*100:5.1f}%")
    lines.append('\n[3] Occlusion Duration Breakdown:')
    for bk in OCC_DURATION_BUCKETS:
        d = report['duration_breakdown'][bk]
        lines.append(f"  {bk:<6} | n={d['count']:>4} | detMiss={d['det_missed']:>3} | pre2m(DM)={d['pre_prior_2m_det_missed_rate']*100:5.1f}% | emit>=.30(DM)={d['post_emit_2m_0p30_det_missed_rate']*100:5.1f}%")
    lines.append(
        f"\n[4-5] Funnel: active_slots={fn['active_car_slots']} -> emit>=0.30={fn['emit_ge_0p30_count']} "
        f"(det-missed recalled={fn['emit_ge_0p30_det_missed_le_2m']} [{fn['emit_0p30_det_missed_rate']*100:.1f}%])\n"
        f"  emit_prob medians : missed_occ_GT={fn['emit_prob_missed_occ_gt']['median']} | "
        f"vis_covered_occ_GT(suppressed)={fn['emit_prob_vis_covered_occ_gt']['median']} | bg={fn['emit_prob_background_slots']['median']}\n"
        f"  obj/unobs medians : obj(missed/vis/bg)={fn['obj_prob_missed_occ_gt']['median']}/{fn['obj_prob_vis_covered_occ_gt']['median']}/{fn['obj_prob_background_slots']['median']} | "
        f"unobs(missed/vis)={fn['unobs_prob_missed_occ_gt']['median']}/{fn['unobs_prob_vis_covered_occ_gt']['median']}"
    )
    lines.append(
        f"\n[6] Track Continuity: overall={aa['overall_id_acc']*100:.1f}% (n={aa['total_gt_checked']}) | "
        f"continuous={aa['continuous_t1_acc']*100:.1f}% | reemerge={aa['reemerge_acc']*100:.1f}% | coasted={aa['coasted_acc']*100:.1f}%"
    )
    lines.append('=' * 88)
    return '\n'.join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', required=True)
    ap.add_argument('--det_cache', required=True)
    ap.add_argument('--ckpt', default=None)
    ap.add_argument('--split', default='val')
    ap.add_argument('--score_thresh', type=float, default=0.05)
    ap.add_argument('--ghost_thresh', type=float, default=0.30)
    ap.add_argument('--ghost_ap_thresh', type=float, default=0.25)
    ap.add_argument('--nms_iou', type=float, default=0.10)
    ap.add_argument('--out', default=None)
    args = ap.parse_args(argv)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ds = LTOMDataset(
        root=args.root, det_cache=args.det_cache, split=args.split,
        token_cfg=default_ltom_token_config(), ghost_cfg=GhostConfig(), training=False,
    )
    model = load_ltom_checkpoint(args.ckpt, device)[0] if args.ckpt else None
    report = run_ghost_diagnostics(
        ds, model=model, device=device, score_thresh=args.score_thresh,
        ghost_thresh=args.ghost_thresh, ghost_ap_thresh=args.ghost_ap_thresh, nms_iou=args.nms_iou,
    )
    if model is not None:
        report['eval_ltom'] = evaluate_model(
            model, ds, device, score_thresh=args.score_thresh, nms_iou=args.nms_iou,
            ghost_thresh=args.ghost_thresh, ghost_ap_thresh=args.ghost_ap_thresh,
        )
    print(format_diagnostic_report(report))
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w') as f:
            json.dump(report, f, indent=2)
        print(f'Saved diagnostic report -> {args.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
