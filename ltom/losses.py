"""
Target Assignment & Multi-Task Recurrent Loss for Track-Query LTOMFormer (ltom/losses.py).

Trains `LTOMFormer` end-to-end across multi-frame clips without hand-written ghost rules:
    1. `L_exist` : 3D-IoU QFL on visible detections + learned track-slot ghost emission
                   (`y_emit = quality in [0.45, 1.0]` when vehicle is occluded/missed at t,
                    `y_emit = 0.0` when a visible detection already covers it -> learned dedup).
    2. `L_alive` : Learned track survival loss (`1.0` if tracked GT still exists in frame t, `0.0` otherwise).
    3. `L_box`   : Propagator prior Smooth-L1 + Winner-Takes-All decoded 3D box Smooth-L1 (+ mode CE).
    4. `L_traj`  : Masked Smooth-L1 across H=5 future waypoints (both visible and occluded tracks).
    5. `L_state` : Ego-compensated velocity Smooth-L1 + Laplace NLL spatial uncertainty.
    6. `L_assoc` : Track-to-detection cross-attention NLL (`det_j` when visible, `[NULL]` when occluded).
    7. `L_occ`   : 4-class occlusion state cross-entropy.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .iou3d import pairwise_bev_and_3d_iou

try:
    from scipy.optimize import linear_sum_assignment
except ImportError:
    linear_sum_assignment = None


def _match_one_to_one(dists: np.ndarray, valid_pairs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    G, Q = dists.shape
    if G == 0 or Q == 0 or not np.any(valid_pairs):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)

    if linear_sum_assignment is not None:
        cost = np.where(valid_pairs, dists, 1e6)
        r_ind, c_ind = linear_sum_assignment(cost)
        ok = valid_pairs[r_ind, c_ind]
        return r_ind[ok].astype(np.int64), c_ind[ok].astype(np.int64)

    cand_g, cand_q = np.where(valid_pairs)
    order = np.argsort(dists[cand_g, cand_q])
    used_g, used_q, mg, mq = set(), set(), [], []
    for k in order:
        g, q = int(cand_g[k]), int(cand_q[k])
        if g not in used_g and q not in used_q:
            used_g.add(g)
            used_q.add(q)
            mg.append(g)
            mq.append(q)
    return np.array(mg, dtype=np.int64), np.array(mq, dtype=np.int64)


@torch.no_grad()
def assign_targets(
    queries_raw: torch.Tensor,
    queries_mask: torch.Tensor,
    gt_boxes: torch.Tensor,
    gt_classes: torch.Tensor,
    gt_mask: torch.Tensor,
    match_dist: float = 2.0,
    ignore_dist: float = 2.5,
    queries_type: Optional[torch.Tensor] = None,
    ghost_match_dist: float = 2.5,
    ghost_ignore_dist: float = 3.0,
) -> Dict[str, torch.Tensor]:
    """Mutually exclusive 2-step 1-to-1 Hungarian assignment."""
    assert ignore_dist >= match_dist
    device = queries_raw.device
    B, Q, _ = queries_raw.shape

    q_xy_np = queries_raw[..., :2].detach().cpu().numpy()
    q_cls_np = np.round(queries_raw[..., 8].detach().cpu().numpy()).astype(np.int64)
    q_mask_np = queries_mask.detach().cpu().numpy()
    q_type_np = queries_type.detach().cpu().numpy() if queries_type is not None else np.zeros(q_mask_np.shape, np.int64)

    g_xy_np = gt_boxes[..., :2].detach().cpu().numpy()
    g_cls_np = gt_classes.detach().cpu().numpy()
    g_mask_np = gt_mask.detach().cpu().numpy()

    targets = np.full((B, Q), -1, dtype=np.int64)
    matched_gt = np.full((B, Q), -1, dtype=np.int64)

    for b in range(B):
        v_q = np.flatnonzero(q_mask_np[b])
        v_g = np.flatnonzero(g_mask_np[b])
        if len(v_q) == 0:
            continue
        if len(v_g) == 0:
            targets[b, v_q] = 0
            continue

        g_xy, q_xy = g_xy_np[b, v_g], q_xy_np[b, v_q]
        g_c, q_c = g_cls_np[b, v_g], q_cls_np[b, v_q]
        dists = np.linalg.norm(g_xy[:, None, :] - q_xy[None, :, :], axis=-1)
        same_cls = g_c[:, None] == q_c[None, :]

        is_gh = q_type_np[b, v_q] == 1
        m_rad = np.where(is_gh, ghost_match_dist, match_dist)[None, :]
        i_rad = np.where(is_gh, ghost_ignore_dist, ignore_dist)
        mg, mq = _match_one_to_one(dists, same_cls & (dists <= m_rad))
        matched_q_local = set(mq.tolist())
        for gi, qi in zip(mg, mq):
            q_abs, g_abs = int(v_q[qi]), int(v_g[gi])
            targets[b, q_abs] = 1
            matched_gt[b, q_abs] = g_abs

        for qi, q_abs in enumerate(v_q):
            if qi in matched_q_local:
                continue
            same_q = same_cls[:, qi]
            if not np.any(same_q):
                targets[b, q_abs] = 0
            else:
                d_min = float(np.min(dists[same_q, qi]))
                targets[b, q_abs] = -1 if d_min <= i_rad[qi] else 0

    return {
        'target': torch.from_numpy(targets).to(device),
        'matched_gt_idx': torch.from_numpy(matched_gt).to(device),
    }


def _quality_focal_loss_with_logits(
    logits: torch.Tensor,
    soft_targets: torch.Tensor,
    weights: Optional[torch.Tensor] = None,
    beta: float = 2.0,
) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, soft_targets, reduction='none')
    prob = torch.sigmoid(logits)
    scale = (soft_targets - prob).abs().pow(beta)
    loss = scale * bce
    return loss * weights if weights is not None else loss


def _box_diff_smooth_l1(pred_b: torch.Tensor, gt_b: torch.Tensor) -> torch.Tensor:
    diff_xyz = pred_b[..., :3] - gt_b[..., :3]
    diff_lwh = torch.log(pred_b[..., 3:6].clamp(min=1e-3) / gt_b[..., 3:6].clamp(min=1e-3))
    dyaw = torch.atan2(
        torch.sin(pred_b[..., 6] - gt_b[..., 6]),
        torch.cos(pred_b[..., 6] - gt_b[..., 6]),
    ).unsqueeze(-1)
    err = torch.cat([diff_xyz, diff_lwh, dyaw], dim=-1)
    return F.smooth_l1_loss(err, torch.zeros_like(err), beta=0.1, reduction='none').sum(dim=-1)


def _weighted_traj_loss(pred_xy: torch.Tensor, gt_xy: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    if not bool(valid_mask.any()):
        return pred_xy.sum() * 0.0
    H = pred_xy.shape[1]
    w_h = torch.linspace(0.8, 1.5, steps=H, dtype=pred_xy.dtype, device=pred_xy.device).view(1, H, 1)
    diff = F.smooth_l1_loss(pred_xy, gt_xy, beta=0.2, reduction='none') * w_h
    m = valid_mask.unsqueeze(-1).to(pred_xy.dtype).expand_as(diff)
    return (diff * m).sum() / m.sum().clamp(min=1.0)


class RecurrentLTOMLoss(nn.Module):
    """Multi-step recurrent multi-task objective for Track-Query LTOMFormer."""

    def __init__(
        self,
        match_dist: float = 2.0,
        ignore_dist: float = 2.5,
        w_exist: float = 1.0,
        w_alive: float = 0.5,
        w_box: float = 2.0,
        w_traj: float = 1.0,
        w_state: float = 0.8,
        w_assoc: float = 0.5,
        w_occ: float = 0.2,
    ):
        super().__init__()
        self.match_dist = match_dist
        self.ignore_dist = ignore_dist
        self.w_exist = w_exist
        self.w_alive = w_alive
        self.w_box = w_box
        self.w_traj = w_traj
        self.w_state = w_state
        self.w_assoc = w_assoc
        self.w_occ = w_occ

    def forward_single_step(self, out: Dict[str, torch.Tensor], step: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        vis_logits = out['vis_exist_logits']
        device = vis_logits.device
        zero = vis_logits.sum() * 0.0
        zero_touch = sum(
            (v.sum() * 0.0 for v in out.values() if isinstance(v, torch.Tensor) and v.requires_grad),
            zero,
        )

        B, Nv = vis_logits.shape
        Mt = out['trk_emit_logits'].shape[1]
        G_max = step['gt_boxes'].shape[1]
        J = out['pred_boxes'].shape[2]

        # 1. Visible detections 1-to-1 Hungarian assignment
        assign = assign_targets(
            queries_raw=step['vis_raw'],
            queries_mask=step['vis_mask'],
            gt_boxes=step['gt_boxes'],
            gt_classes=step['gt_classes'],
            gt_mask=step['gt_mask'],
            match_dist=self.match_dist,
            ignore_dist=self.ignore_dist,
        )
        v_targ = assign['target']               # (B, Nv)
        v_gt_idx = assign['matched_gt_idx']     # (B, Nv)
        v_pos = v_targ == 1
        v_neg = v_targ == 0
        v_exist_m = v_pos | v_neg

        vis_matched_gt = torch.zeros((B, G_max), dtype=torch.bool, device=device)
        if bool(v_pos.any()):
            bv, qv = torch.where(v_pos)
            vis_matched_gt[bv, v_gt_idx[bv, qv]] = True

        l_exist = zero
        l_box = zero
        l_traj = zero
        l_state = zero
        l_occ = zero
        l_alive = zero
        l_assoc = zero

        # Visible supervision
        n_vpos = int(v_pos.sum().item())
        if n_vpos > 0:
            bv, qv = torch.where(v_pos)
            gv = v_gt_idx[bv, qv]
            gt_bv = step['gt_boxes'][bv, gv]
            pboxes_v = out['pred_boxes'][bv, qv]          # (Pv, J, 7)
            mlog_v = out['mode_logits'][bv, qv]
            m_l1_v = _box_diff_smooth_l1(pboxes_v, gt_bv.unsqueeze(1))
            bm_v = m_l1_v.detach().argmin(dim=-1)
            pv_ar = torch.arange(n_vpos, device=device)
            best_pv = pboxes_v[pv_ar, bm_v]

            l_box = l_box + 0.15 * (m_l1_v[pv_ar, bm_v].mean() / 7.0)
            if J > 1:
                l_box = l_box + 0.03 * F.cross_entropy(mlog_v, bm_v)

            _, i3_v = pairwise_bev_and_3d_iou(best_pv.detach().cpu().numpy(), gt_bv.detach().cpu().numpy())
            vis_q = torch.clamp((torch.from_numpy(i3_v).to(device) - 0.15) / 0.55, 0.10, 1.0)
            vq_t = torch.zeros_like(vis_logits)
            vw_t = torch.full_like(vis_logits, 0.75)
            vq_t[bv, qv] = vis_q
            vw_t[bv, qv] = 1.5
            l_exist = l_exist + _quality_focal_loss_with_logits(vis_logits[v_exist_m], vq_t[v_exist_m], weights=vw_t[v_exist_m]).sum() / max(n_vpos, 1)

            # Future, state, occ for visible matched queries
            if bool(step['gt_future_valid'][bv, gv].any()):
                pfut_v = out['pred_future_xy'][bv, qv, bm_v]
                fv_m = step['gt_future_valid'][bv, gv]
                l_traj = l_traj + _weighted_traj_loss(pfut_v, step['gt_future_xy'][bv, gv], fv_m)
            if bool(step['gt_vel_valid'][bv, gv].any()):
                vv_m = step['gt_vel_valid'][bv, gv]
                l_state = l_state + F.smooth_l1_loss(out['pred_vel'][bv, qv][vv_m], step['gt_vel'][bv, gv][vv_m], beta=0.5)
                l_state = l_state + 0.05 * out['pred_vel_loc'][bv, qv, 1][vv_m].abs().mean()
            pls_v = torch.clamp(out['pred_log_sigma'][bv, qv], -2.5, 2.5)
            xy_err_v = (best_pv[:, :2] - gt_bv[:, :2]).abs().detach()
            l_state = l_state + 0.5 * (xy_err_v * torch.exp(-pls_v) + pls_v).mean()
            occ_vv = (step['gt_occluded'][bv, gv] >= 0) & (step['gt_occluded'][bv, gv] <= 3)
            if bool(occ_vv.any()):
                l_occ = l_occ + F.cross_entropy(out['occ_logits'][bv, qv][occ_vv], step['gt_occluded'][bv, gv][occ_vv])

            if 'attn_vis_to_trk' in out:
                gt_tid_v = step['gt_track_ids'][bv, gv]
                valid_vtid = gt_tid_v >= 0
                if bool(valid_vtid.any()):
                    trk_in_m_v = out['trk_in_mask'][bv][valid_vtid]
                    trk_gt_v = out['trk_in_gt_tids'][bv][valid_vtid]
                    same_trk = trk_in_m_v & (trk_gt_v >= 0) & (trk_gt_v == gt_tid_v[valid_vtid].unsqueeze(1))
                    has_trk = same_trk.any(dim=-1)
                    attn_v2t = out['attn_vis_to_trk'][bv, qv][valid_vtid]
                    p_trk = (attn_v2t[:, :Mt] * same_trk.to(attn_v2t.dtype)).sum(dim=-1)
                    p_v2t_null = attn_v2t[:, Mt]
                    p_v2t_target = torch.where(has_trk, p_trk, p_v2t_null)
                    l_assoc = l_assoc + 0.5 * (-torch.log(p_v2t_target.clamp(min=1e-6))).mean()
        elif bool(v_neg.any()):
            l_exist = l_exist + _quality_focal_loss_with_logits(
                vis_logits[v_neg], torch.zeros_like(vis_logits[v_neg]), weights=torch.full_like(vis_logits[v_neg], 0.75)
            ).sum()

        # 2. Recurrent Track-Slot Supervision (active incoming tracks)
        trk_mask = out['trk_in_mask']  # (B, Mt)
        if bool(trk_mask.any()):
            trk_gt_tids = out['trk_in_gt_tids']
            gt_tids = step['gt_track_ids']
            gt_mask = step['gt_mask']

            # Match each active track slot by its persistent GT track ID (never distance heuristic leakage)
            same_gt = (
                trk_mask.unsqueeze(2)
                & gt_mask.unsqueeze(1)
                & (trk_gt_tids.unsqueeze(2) >= 0)
                & (trk_gt_tids.unsqueeze(2) == gt_tids.unsqueeze(1))
            )  # (B, Mt, G_max)
            trk_pos = same_gt.any(dim=-1)          # (B, Mt)
            trk_neg = trk_mask & (~trk_pos)
            matched_g_trk = same_gt.to(torch.int64).argmax(dim=-1)

            # Survival (alive) supervision
            alive_targ = trk_pos.float()
            alive_w = torch.where(trk_pos, torch.ones_like(alive_targ), torch.full_like(alive_targ, 1.25))
            alive_logits = out['trk_alive_logits'][trk_mask]
            l_alive = _quality_focal_loss_with_logits(alive_logits, alive_targ[trk_mask], weights=alive_w[trk_mask]).mean()

            # Decoupled track objectness (all real tracked cars) + unobserved emission gate
            obj_logits = out['trk_obj_logits']
            unobs_logits = out['trk_unobs_logits']
            obj_q = torch.zeros_like(obj_logits)
            obj_w = torch.full_like(obj_logits, 2.2)
            l_unobs = zero

            n_tpos = int(trk_pos.sum().item())
            if n_tpos > 0:
                bt, kt = torch.where(trk_pos)
                gt_i = matched_g_trk[bt, kt]
                qt_abs = Nv + kt
                gt_bt = step['gt_boxes'][bt, gt_i]

                # Prior propagator loss + refined decoder box loss
                l_prior = _box_diff_smooth_l1(out['trk_boxes_prior'][bt, kt], gt_bt).mean() / 7.0
                pboxes_t = out['pred_boxes'][bt, qt_abs]
                mlog_t = out['mode_logits'][bt, qt_abs]
                m_l1_t = _box_diff_smooth_l1(pboxes_t, gt_bt.unsqueeze(1))
                bm_t = m_l1_t.detach().argmin(dim=-1)
                pt_ar = torch.arange(n_tpos, device=device)
                best_pt = pboxes_t[pt_ar, bm_t]
                l_box = l_box + 0.5 * l_prior + 1.5 * (m_l1_t[pt_ar, bm_t].mean() / 7.0)
                if J > 1:
                    l_box = l_box + 0.25 * F.cross_entropy(mlog_t, bm_t)

                ib_t, i3_t = pairwise_bev_and_3d_iou(best_pt.detach().cpu().numpy(), gt_bt.detach().cpu().numpy())
                ib_tt = torch.from_numpy(ib_t).to(device)
                i3_tt = torch.from_numpy(i3_t).to(device)
                center_err = torch.norm(best_pt[:, :2].detach() - gt_bt[:, :2], dim=-1)
                iou_q = torch.clamp(torch.maximum(ib_tt, (i3_tt - 0.15) / 0.55), 0.0, 1.0)
                prox_q = torch.clamp(1.0 - center_err / 2.0, 0.0, 1.0)
                valid_loc = (center_err <= 2.0) & (ib_tt >= 0.15)
                pos_q = torch.where(
                    valid_loc,
                    torch.clamp(0.75 * iou_q + 0.25 * prox_q, 0.15, 1.0),
                    torch.zeros_like(iou_q),
                )

                is_missed_vis = ~vis_matched_gt[bt, gt_i]
                obj_q[bt, kt] = pos_q
                pos_w = torch.where(is_missed_vis, torch.full_like(pos_q, 1.75), torch.full_like(pos_q, 1.25))
                obj_w[bt, kt] = torch.where(
                    valid_loc,
                    pos_w,
                    torch.where(center_err <= 2.5, torch.full_like(pos_q, 0.5), obj_w[bt, kt]),
                )

                u_targ = is_missed_vis.float()
                u_w = torch.where(is_missed_vis, torch.full_like(u_targ, 2.5), torch.ones_like(u_targ))
                l_unobs = _quality_focal_loss_with_logits(unobs_logits[bt, kt], u_targ, weights=u_w).mean()

                # Future, state, occ supervision on tracked vehicles (including occluded ones!)
                if bool(step['gt_future_valid'][bt, gt_i].any()):
                    pfut_t = out['pred_future_xy'][bt, qt_abs, bm_t]
                    ft_m = step['gt_future_valid'][bt, gt_i]
                    l_traj = l_traj + _weighted_traj_loss(pfut_t, step['gt_future_xy'][bt, gt_i], ft_m)
                if bool(step['gt_vel_valid'][bt, gt_i].any()):
                    vt_m = step['gt_vel_valid'][bt, gt_i]
                    l_state = l_state + F.smooth_l1_loss(out['pred_vel'][bt, qt_abs][vt_m], step['gt_vel'][bt, gt_i][vt_m], beta=0.5)
                    l_state = l_state + 0.05 * out['pred_vel_loc'][bt, qt_abs, 1][vt_m].abs().mean()
                    if 'trk_vel_prior' in out:
                        l_state = l_state + 0.30 * F.smooth_l1_loss(out['trk_vel_prior'][bt, kt][vt_m], step['gt_vel'][bt, gt_i][vt_m], beta=0.5)
                pls_t = torch.clamp(out['pred_log_sigma'][bt, qt_abs], -2.5, 2.5)
                xy_err_t = (best_pt[:, :2] - gt_bt[:, :2]).abs().detach()
                l_state = l_state + 0.5 * (xy_err_t * torch.exp(-pls_t) + pls_t).mean()
                occ_vt = (step['gt_occluded'][bt, gt_i] >= 0) & (step['gt_occluded'][bt, gt_i] <= 3)
                if bool(occ_vt.any()):
                    l_occ = l_occ + F.cross_entropy(out['occ_logits'][bt, qt_abs][occ_vt], step['gt_occluded'][bt, gt_i][occ_vt])

                # Attention association loss: visible det when detected, [NULL] slot Nv when occluded!
                vis_tids = step['vis_gt_track_ids'][bt]        # (Pt, Nv)
                vis_m_b = step['vis_mask'][bt]
                same_det = vis_m_b & (vis_tids == step['gt_track_ids'][bt, gt_i].unsqueeze(1))
                has_det = same_det.any(dim=-1)
                attn_t2v = out['attn_trk_to_vis'][bt, kt]      # (Pt, Nv + 1)
                p_det = (attn_t2v[:, :Nv] * same_det.float()).sum(dim=-1)
                p_null = attn_t2v[:, Nv]
                p_target = torch.where(has_det, p_det, p_null)
                l_assoc = l_assoc + (-torch.log(p_target.clamp(min=1e-6))).mean()

            l_obj = _quality_focal_loss_with_logits(obj_logits[trk_mask], obj_q[trk_mask], weights=obj_w[trk_mask]).sum() / max(n_tpos, 1)
            l_exist = l_exist + l_obj + (0.75 * l_unobs if n_tpos > 0 else zero)

        total = (
            self.w_exist * l_exist
            + self.w_alive * l_alive
            + self.w_box * l_box
            + self.w_traj * l_traj
            + self.w_state * l_state
            + self.w_assoc * l_assoc
            + self.w_occ * l_occ
            + zero_touch
        )
        return {
            'loss': total,
            'loss_exist': l_exist,
            'loss_alive': l_alive,
            'loss_box': l_box,
            'loss_traj': l_traj,
            'loss_state': l_state,
            'loss_assoc': l_assoc,
            'loss_occ': l_occ,
        }

    def forward(self, out: Dict, batch: Dict) -> Dict[str, torch.Tensor]:
        if 'step_outputs' in out:
            step_outs: List[Dict] = out['step_outputs']
            steps: List[Dict] = batch['steps']
            L = len(step_outs)
            acc = None
            for st_out, st_in in zip(step_outs, steps):
                res = self.forward_single_step(st_out, st_in)
                if acc is None:
                    acc = res
                else:
                    acc = {k: acc[k] + res[k] for k in acc}
            assert acc is not None
            return {k: v / float(L) for k, v in acc.items()}
        return self.forward_single_step(out, batch)


# Alias kept for clean imports
LTOMLoss = RecurrentLTOMLoss
