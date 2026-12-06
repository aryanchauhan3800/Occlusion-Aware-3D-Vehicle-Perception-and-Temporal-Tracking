"""
Recurrent Track-Query LTOMFormer (ltom/model.py).

Zero hand-written ghost generation rules. Maintains up to `max_tracks = 40` recurrent
track queries across time and learns end-to-end to:
    1. Propagate track 3D boxes and latent state via OXTS ego-alignment +
       `NeuralTrackPropagator` (GRU + local-heading `[v_fwd, v_lat]` residual).
    2. Associate active track queries against frame-t visible detections (and `[NULL]`
       when occluded) via `KinematicCrossAttention`.
    3. Reason jointly across visible foreground occluders and occluded track queries
       via `140 x 140` `DistanceBiasedSelfAttention`.
    4. Decide `alive` survival, `ghost_emit` emission (automatically suppressing
       duplicates when a visible detection explains the vehicle), refined 3D box,
       velocity, uncertainty, occlusion state, and `J`-mode future trajectory.
    5. Birth new track queries from unexplained visible detections (`p_vis * (1 - max_attn)`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .freespace import query_boxes_freespace_torch


@dataclass
class LTOMConfig:
    in_dim: int = 13
    d_model: int = 128
    num_layers: int = 2
    num_heads: int = 4
    ffn_dim: int = 256
    dropout: float = 0.15
    num_modes: int = 1          # J=1 default; J=3 multi-hypothesis
    future_steps: int = 5       # H=5 future BEV waypoints
    max_visible: int = 100
    max_tracks: int = 40
    v_max: float = 30.0
    gate_margin: float = 2.5
    birth_thresh: float = 0.35
    alive_min_prob: float = 0.20
    max_miss_age: int = 15
    hist_len: int = 6
    pc_range: Tuple[float, ...] = (0.0, -40.0, -3.0, 70.4, 40.0, 1.0)
    dim_ref: Tuple[float, float, float] = (3.9, 1.6, 1.56)
    arch_version: int = 5


@dataclass
class TrackMemoryState:
    """Recurrent object-level memory carried across frames in current frame's LiDAR coords."""
    feat: torch.Tensor          # (B, Mt, D)
    boxes: torch.Tensor         # (B, Mt, 7) [x, y, z, l, w, h, yaw]
    cls_id: torch.Tensor        # (B, Mt) int64
    vel_loc: torch.Tensor       # (B, Mt, 2) [v_fwd, v_lat] in track local heading frame
    alive_prob: torch.Tensor    # (B, Mt) float32
    miss_age: torch.Tensor      # (B, Mt) float32
    hits: torch.Tensor          # (B, Mt) float32 observation hit count
    hist_xy: torch.Tensor       # (B, Mt, H_hist, 2) aligned recent observed BEV centers
    hist_valid: torch.Tensor    # (B, Mt, H_hist) bool
    mask: torch.Tensor          # (B, Mt) bool
    track_ids: torch.Tensor     # (B, Mt) int64 persistent predicted IDs (1, 2, ...)
    gt_track_ids: torch.Tensor  # (B, Mt) int64 training-only GT tags (-1 at inference)
    next_tid: torch.Tensor      # (B,) int64 monotonic per-clip track ID counter


def align_points_xy_torch(pts_xy: torch.Tensor, T_dst_from_src: torch.Tensor) -> torch.Tensor:
    """Transform `(B, Mt, H, 2)` BEV XY coordinates by `(B, 4, 4)` rigid transform."""
    B, Mt, H, _ = pts_xy.shape
    R2 = T_dst_from_src[:, :2, :2]
    t2 = T_dst_from_src[:, :2, 3].view(B, 1, 1, 2)
    return torch.bmm(pts_xy.reshape(B, Mt * H, 2), R2.transpose(1, 2)).view(B, Mt, H, 2) + t2


def align_boxes_torch(boxes: torch.Tensor, T_dst_from_src: torch.Tensor) -> torch.Tensor:
    """Transform `(B, N, >=7)` boxes by `(B, 4, 4)` rigid transform in pure PyTorch."""
    out = boxes.clone()
    R = T_dst_from_src[:, :3, :3]                      # (B, 3, 3)
    trans = T_dst_from_src[:, :3, 3].unsqueeze(1)      # (B, 1, 3)
    out[..., :3] = torch.bmm(boxes[..., :3], R.transpose(1, 2)) + trans
    dyaw = torch.atan2(R[:, 1, 0], R[:, 0, 0]).unsqueeze(1)
    yaw_new = boxes[..., 6] + dyaw
    out[..., 6] = torch.atan2(torch.sin(yaw_new), torch.cos(yaw_new))
    return out


def encode_boxes_to_tokens_torch(
    boxes: torch.Tensor,
    cls_id: torch.Tensor,
    score: torch.Tensor,
    dt_norm: torch.Tensor,
    cfg: LTOMConfig,
) -> torch.Tensor:
    """Differentiable / pure-PyTorch encoder matching 13-D token layout."""
    B, N, _ = boxes.shape
    lo = boxes.new_tensor(cfg.pc_range[:3])
    hi = boxes.new_tensor(cfg.pc_range[3:6])
    dim_ref = boxes.new_tensor(cfg.dim_ref)

    xyz_n = (boxes[..., :3] - lo) / (hi - lo) * 2.0 - 1.0
    lwh_n = torch.log(boxes[..., 3:6].clamp(min=1e-3) / dim_ref)
    syaw = torch.sin(boxes[..., 6]).unsqueeze(-1)
    cyaw = torch.cos(boxes[..., 6]).unsqueeze(-1)
    sc = score.unsqueeze(-1)
    cls_oh = F.one_hot(cls_id.clamp(0, 2), num_classes=3).to(boxes.dtype)
    dt_col = dt_norm.unsqueeze(-1)
    return torch.cat([xyz_n, lwh_n, syaw, cyaw, sc, cls_oh, dt_col], dim=-1)


class SinusoidalDtEncoding(nn.Module):
    """Sinusoidal embedding of time offset in seconds (0.1 s -> 1.0 rad scale)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.d_model = d_model
        half = d_model // 2
        freq = torch.exp(torch.arange(half, dtype=torch.float32) * (-math.log(10000.0) / max(half, 1)))
        self.register_buffer('freq', freq, persistent=False)

    def forward(self, dt_sec: torch.Tensor) -> torch.Tensor:
        ang = (dt_sec.unsqueeze(-1) * 10.0) * self.freq
        emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        if emb.shape[-1] < self.d_model:
            emb = F.pad(emb, (0, self.d_model - emb.shape[-1]))
        return emb


def _local_rel_geometry(q_boxes: torch.Tensor, k_boxes: torch.Tensor) -> torch.Tensor:
    """Compute 6-D local relative geometry `[dx_loc, dy_loc, dz, dist_bev, sin(dyaw), cos(dyaw)]`."""
    dx = k_boxes[:, None, :, 0] - q_boxes[:, :, None, 0]
    dy = k_boxes[:, None, :, 1] - q_boxes[:, :, None, 1]
    dz = k_boxes[:, None, :, 2] - q_boxes[:, :, None, 2]
    dist_bev = torch.sqrt(dx * dx + dy * dy + 1e-6)

    q_yaw = q_boxes[:, :, None, 6]
    c, s = torch.cos(q_yaw), torch.sin(q_yaw)
    dx_local = c * dx + s * dy
    dy_local = -s * dx + c * dy
    dyaw = k_boxes[:, None, :, 6] - q_yaw
    return torch.stack([dx_local, dy_local, dz, dist_bev, torch.sin(dyaw), torch.cos(dyaw)], dim=-1)


class KinematicCrossAttention(nn.Module):
    """Pre-LN Cross-Attention with 8-D local geometry bias, kinematic gate, and always-unmasked `[NULL]`."""

    def __init__(self, cfg: LTOMConfig):
        super().__init__()
        self.cfg = cfg
        self.d_model = cfg.d_model
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.d_model // cfg.num_heads

        self.norm_q = nn.LayerNorm(cfg.d_model)
        self.norm_kv = nn.LayerNorm(cfg.d_model)
        self.q_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.k_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.v_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.geom_mlp = nn.Sequential(nn.Linear(8, 32), nn.GELU(), nn.Linear(32, cfg.num_heads))
        self.dist_decay = nn.Parameter(torch.full((1, cfg.num_heads, 1, 1), -1.5))
        self.null_bias = nn.Parameter(torch.full((1, cfg.num_heads, 1, 1), -1.2))
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(
        self,
        q: torch.Tensor,
        kv_with_null: torch.Tensor,
        q_boxes: torch.Tensor,
        q_mask: torch.Tensor,
        k_boxes: torch.Tensor,
        k_mask: torch.Tensor,
        k_scores: torch.Tensor,
        pair_dt_sec: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            out: `(B, Q, D)`
            attn_probs_mean: `(B, Q, K + 1)` (last slot `K` is `[NULL]`)
        """
        B, Q, D = q.shape
        K = k_boxes.shape[1]
        H, Hd = self.num_heads, self.head_dim

        qn = self.norm_q(q)
        kvn = self.norm_kv(kv_with_null)

        qh = self.q_proj(qn).view(B, Q, H, Hd).transpose(1, 2)
        kh = self.k_proj(kvn).view(B, K + 1, H, Hd).transpose(1, 2)
        vh = self.v_proj(kvn).view(B, K + 1, H, Hd).transpose(1, 2)

        logits = torch.matmul(qh, kh.transpose(-2, -1)) / math.sqrt(Hd)

        rel6 = _local_rel_geometry(q_boxes, k_boxes)
        sc_grid = k_scores.unsqueeze(1).expand(B, Q, K).unsqueeze(-1)
        dt_grid = pair_dt_sec.unsqueeze(-1)
        geom8 = torch.cat([rel6, dt_grid, sc_grid], dim=-1)
        pair_valid = q_mask.unsqueeze(2) & k_mask.unsqueeze(1)
        dist_bev = rel6[..., 3]
        bias_real = self.geom_mlp(geom8 * pair_valid.unsqueeze(-1).to(geom8.dtype)).permute(0, 3, 1, 2)
        bias_real = bias_real - F.softplus(self.dist_decay) * dist_bev.unsqueeze(1)
        bias_null = self.null_bias.expand(B, H, Q, 1)
        logits = logits + torch.cat([bias_real, bias_null], dim=-1)

        max_reach = self.cfg.v_max * pair_dt_sec.abs() + self.cfg.gate_margin
        mask_real = (~k_mask.unsqueeze(1)) | (dist_bev > max_reach)
        mask_null = torch.zeros((B, Q, 1), dtype=torch.bool, device=q.device)
        full_mask = torch.cat([mask_real, mask_null], dim=-1).unsqueeze(1)

        logits = logits.masked_fill(full_mask, float('-inf'))
        attn_probs = F.softmax(logits, dim=-1)
        ctx = torch.matmul(self.attn_drop(attn_probs), vh).transpose(1, 2).contiguous().view(B, Q, D)
        out = (q + self.resid_drop(self.out_proj(ctx))) * q_mask.unsqueeze(-1).to(q.dtype)
        return out, attn_probs.mean(dim=1)


class DistanceBiasedSelfAttention(nn.Module):
    """Pre-LN joint Query Self-Attention (`140 x 140`) with 6-D local geometry bias."""

    def __init__(self, cfg: LTOMConfig):
        super().__init__()
        self.d_model = cfg.d_model
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.d_model // cfg.num_heads

        self.norm = nn.LayerNorm(cfg.d_model)
        self.qkv_proj = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.geom_mlp = nn.Sequential(nn.Linear(6, 32), nn.GELU(), nn.Linear(32, cfg.num_heads))
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)

    def forward(self, q: torch.Tensor, q_boxes: torch.Tensor, q_mask: torch.Tensor) -> torch.Tensor:
        B, Q, D = q.shape
        H, Hd = self.num_heads, self.head_dim

        qkv = self.qkv_proj(self.norm(q)).view(B, Q, 3, H, Hd)
        qh, kh, vh = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        logits = torch.matmul(qh, kh.transpose(-2, -1)) / math.sqrt(Hd)

        geom6 = _local_rel_geometry(q_boxes, q_boxes)
        pair_valid = q_mask.unsqueeze(2) & q_mask.unsqueeze(1)
        logits = logits + self.geom_mlp(geom6 * pair_valid.unsqueeze(-1).to(geom6.dtype)).permute(0, 3, 1, 2)

        eye = torch.eye(Q, dtype=torch.bool, device=q.device).unsqueeze(0)
        key_mask = (~q_mask.unsqueeze(1)) & (~eye)
        logits = logits.masked_fill(key_mask.unsqueeze(1), float('-inf'))

        attn = self.attn_drop(F.softmax(logits, dim=-1))
        ctx = torch.matmul(attn, vh).transpose(1, 2).contiguous().view(B, Q, D)
        return (q + self.resid_drop(self.out_proj(ctx))) * q_mask.unsqueeze(-1).to(q.dtype)


class NeuralTrackPropagator(nn.Module):
    """Learns motion propagation in track-local heading coordinates after exact OXTS ego-alignment."""

    def __init__(self, cfg: LTOMConfig, token_mlp: nn.Module, dt_enc: SinusoidalDtEncoding):
        super().__init__()
        self.cfg = cfg
        self.token_mlp = token_mlp
        self.dt_enc = dt_enc
        D = cfg.d_model
        self.hist_enc = nn.Sequential(nn.Linear(3 * cfg.hist_len, D // 2), nn.LayerNorm(D // 2), nn.GELU())
        self.in_proj = nn.Sequential(nn.Linear(D + 5 + D // 2, D), nn.LayerNorm(D), nn.GELU())
        self.gru = nn.GRUCell(D, D)
        self.step_head = nn.Sequential(nn.Linear(D, D // 2), nn.GELU(), nn.Linear(D // 2, 4))
        nn.init.normal_(self.step_head[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.step_head[-1].bias)
        self.q_proj = nn.Linear(2 * D, D)

    def forward(
        self,
        state: TrackMemoryState,
        T_cur_from_prev: torch.Tensor,
        dt_prev: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns `(prop_feat, trk_boxes_prior, trk_q_init, boxes_al, trk_vel_prior, hist_xy_al)`."""
        B, Mt, D = state.feat.shape
        boxes_al = align_boxes_torch(state.boxes, T_cur_from_prev)
        hist_xy_al = align_points_xy_torch(state.hist_xy, T_cur_from_prev) * state.hist_valid.unsqueeze(-1).to(state.feat.dtype)
        dt_age_norm = -torch.clamp(state.miss_age + 1.0, max=20.0) / 20.0
        tok_prev = encode_boxes_to_tokens_torch(boxes_al, state.cls_id, state.alive_prob, dt_age_norm, self.cfg)
        tok_emb = self.token_mlp(tok_prev)

        yaw_al = boxes_al[..., 6]
        c, s = torch.cos(yaw_al), torch.sin(yaw_al)
        rel_h = (hist_xy_al - boxes_al[..., :2].unsqueeze(2)) * state.hist_valid.unsqueeze(-1).to(state.feat.dtype)
        h_fwd = (c.unsqueeze(-1) * rel_h[..., 0] + s.unsqueeze(-1) * rel_h[..., 1]) / 10.0
        h_lat = (-s.unsqueeze(-1) * rel_h[..., 0] + c.unsqueeze(-1) * rel_h[..., 1]) / 10.0
        h_flat = torch.cat([h_fwd, h_lat, state.hist_valid.to(state.feat.dtype)], dim=-1)
        hist_emb = self.hist_enc(h_flat)

        dt_col = dt_prev.view(B, 1, 1).expand(B, Mt, 1)
        hits_log = torch.log1p(state.hits).unsqueeze(-1)
        miss_log = torch.log1p(state.miss_age).unsqueeze(-1)
        x_in = self.in_proj(torch.cat([tok_emb, state.vel_loc / 20.0, dt_col, hits_log, miss_log, hist_emb], dim=-1))
        feat_next = self.gru(x_in.reshape(B * Mt, D), state.feat.reshape(B * Mt, D)).view(B, Mt, D)

        step = self.step_head(feat_next)  # [dv_fwd, dv_lat, dz_step, dyaw_step]
        dv_fwd = 4.0 * torch.tanh(0.25 * step[..., 0])
        dv_lat = 2.0 * torch.tanh(0.50 * step[..., 1])
        dz_step = 0.5 * torch.tanh(step[..., 2])
        dyaw_step = 0.35 * torch.tanh(step[..., 3])

        v_fwd = state.vel_loc[..., 0] + dv_fwd
        v_lat = state.vel_loc[..., 1] + dv_lat
        dx_loc = v_fwd * dt_col.squeeze(-1)
        dy_loc = v_lat * dt_col.squeeze(-1)

        dx_w = c * dx_loc - s * dy_loc
        dy_w = s * dx_loc + c * dy_loc
        vx_prior = c * v_fwd - s * v_lat
        vy_prior = s * v_fwd + c * v_lat
        trk_vel_prior = torch.stack([vx_prior, vy_prior], dim=-1)

        yaw_next = yaw_al + dyaw_step
        yaw_next = torch.atan2(torch.sin(yaw_next), torch.cos(yaw_next))
        boxes_prior = torch.stack([
            boxes_al[..., 0] + dx_w,
            boxes_al[..., 1] + dy_w,
            boxes_al[..., 2] + dz_step * dt_col.squeeze(-1),
            boxes_al[..., 3], boxes_al[..., 4], boxes_al[..., 5],
            yaw_next,
        ], dim=-1)

        tok_prior = encode_boxes_to_tokens_torch(boxes_prior, state.cls_id, state.alive_prob, dt_age_norm, self.cfg)
        dt_sec = -(state.miss_age + 1.0) * 0.1
        q_init = self.q_proj(torch.cat([self.token_mlp(tok_prior), feat_next], dim=-1)) + self.dt_enc(dt_sec)
        mask_f = state.mask.unsqueeze(-1).to(feat_next.dtype)
        return (
            feat_next * mask_f,
            boxes_prior * mask_f,
            q_init * mask_f,
            boxes_al * mask_f,
            trk_vel_prior * mask_f,
            hist_xy_al,
        )


class LTOMRecurrentLayer(nn.Module):
    """Bidirectional Track<->Detection Cross-Attention + Joint 140x140 Self-Attention + FFN."""

    def __init__(self, cfg: LTOMConfig):
        super().__init__()
        self.vis_to_trk = KinematicCrossAttention(cfg)
        self.trk_to_vis = KinematicCrossAttention(cfg)
        self.self_attn = DistanceBiasedSelfAttention(cfg)
        self.ffn_norm = nn.LayerNorm(cfg.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.ffn_dim),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.ffn_dim, cfg.d_model),
            nn.Dropout(cfg.dropout),
        )

    def forward(
        self,
        vis_q: torch.Tensor,
        trk_q: torch.Tensor,
        null_vis_key: torch.Tensor,
        null_trk_key: torch.Tensor,
        vis_boxes: torch.Tensor,
        vis_mask: torch.Tensor,
        vis_scores: torch.Tensor,
        trk_boxes: torch.Tensor,
        trk_mask: torch.Tensor,
        trk_scores: torch.Tensor,
        dt_prev: torch.Tensor,
        trk_miss_age: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, Nv, D = vis_q.shape
        Mt = trk_q.shape[1]

        kv_trk = torch.cat([trk_q, null_vis_key.expand(B, 1, D)], dim=1)
        dt_v2t = dt_prev.view(B, 1, 1).expand(B, Nv, Mt)
        vis_upd, attn_v2t = self.vis_to_trk(vis_q, kv_trk, vis_boxes, vis_mask, trk_boxes, trk_mask, trk_scores, dt_v2t)

        kv_vis = torch.cat([vis_q, null_trk_key.expand(B, 1, D)], dim=1)
        dt_t2v = -(dt_prev.view(B, 1, 1) + (trk_miss_age * 0.1).unsqueeze(2)).expand(B, Mt, Nv)
        trk_upd, attn_t2v = self.trk_to_vis(trk_q, kv_vis, trk_boxes, trk_mask, vis_boxes, vis_mask, vis_scores, dt_t2v)

        all_q = torch.cat([vis_upd, trk_upd], dim=1)
        all_boxes = torch.cat([vis_boxes, trk_boxes], dim=1)
        all_mask = torch.cat([vis_mask, trk_mask], dim=1)
        all_q = self.self_attn(all_q, all_boxes, all_mask)
        all_q = (all_q + self.ffn(self.ffn_norm(all_q))) * all_mask.unsqueeze(-1).to(all_q.dtype)
        return all_q[:, :Nv], all_q[:, Nv:], attn_t2v, attn_v2t


class LTOMFormer(nn.Module):
    """Streaming Recurrent Track-Query Transformer replacing MoDAR KF + MultiPath++."""

    def __init__(self, cfg: Optional[LTOMConfig] = None):
        super().__init__()
        self.cfg = cfg or LTOMConfig()
        D, J, H_fut = self.cfg.d_model, self.cfg.num_modes, self.cfg.future_steps

        self.token_mlp = nn.Sequential(
            nn.Linear(self.cfg.in_dim, D),
            nn.LayerNorm(D),
            nn.GELU(),
            nn.Linear(D, D),
        )
        self.dt_enc = SinusoidalDtEncoding(D)
        self.type_embed = nn.Embedding(2, D)  # 0=visible detection, 1=recurrent track slot
        self.embed_drop = nn.Dropout(self.cfg.dropout)

        self.null_vis_token = nn.Parameter(torch.randn(1, 1, D) * 0.02)
        self.null_trk_token = nn.Parameter(torch.randn(1, 1, D) * 0.02)

        self.propagator = NeuralTrackPropagator(self.cfg, self.token_mlp, self.dt_enc)
        self.layers = nn.ModuleList([LTOMRecurrentLayer(self.cfg) for _ in range(self.cfg.num_layers)])
        self.final_norm = nn.LayerNorm(D)
        self.birth_proj = nn.Sequential(nn.Linear(D, D), nn.LayerNorm(D), nn.GELU())
        self.post_in_proj = nn.Sequential(nn.Linear(D + 11, D), nn.LayerNorm(D), nn.GELU())
        self.post_gru = nn.GRUCell(D, D)

        # Prediction heads
        self.exist_head = nn.Sequential(nn.Linear(D, D // 2), nn.GELU(), nn.Linear(D // 2, 1))
        nn.init.normal_(self.exist_head[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.exist_head[-1].bias)

        self.alive_head = nn.Sequential(nn.Linear(D + 8, D // 2), nn.GELU(), nn.Linear(D // 2, 1))
        nn.init.normal_(self.alive_head[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.alive_head[-1].bias)

        self.trk_obj_head = nn.Sequential(nn.Linear(D + 7, D // 2), nn.GELU(), nn.Linear(D // 2, 1))
        nn.init.normal_(self.trk_obj_head[-1].weight, mean=0.0, std=1e-3)
        nn.init.constant_(self.trk_obj_head[-1].bias, -1.6)

        self.trk_unobs_head = nn.Sequential(nn.Linear(D + 9, D // 2), nn.GELU(), nn.Linear(D // 2, 1))
        nn.init.normal_(self.trk_unobs_head[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.trk_unobs_head[-1].bias)

        self.vel_gain_head = nn.Sequential(nn.Linear(D + 4, D // 2), nn.GELU(), nn.Linear(D // 2, 2))
        nn.init.normal_(self.vel_gain_head[-1].weight, mean=0.0, std=1e-3)
        nn.init.constant_(self.vel_gain_head[-1].bias, 1.5)

        self.vel_smooth_gate_head = nn.Sequential(nn.Linear(D + 2, D // 2), nn.GELU(), nn.Linear(D // 2, 1))
        nn.init.normal_(self.vel_smooth_gate_head[-1].weight, mean=0.0, std=1e-3)
        nn.init.constant_(self.vel_smooth_gate_head[-1].bias, 0.5)

        self.pos_gain_head = nn.Sequential(nn.Linear(D + 3, D // 2), nn.GELU(), nn.Linear(D // 2, 3))
        nn.init.normal_(self.pos_gain_head[-1].weight, mean=0.0, std=1e-3)
        nn.init.constant_(self.pos_gain_head[-1].bias, 1.0)

        self.trk_vel_res_head = nn.Sequential(nn.Linear(D, D // 2), nn.GELU(), nn.Linear(D // 2, 2))
        nn.init.normal_(self.trk_vel_res_head[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.trk_vel_res_head[-1].bias)

        self.vis_vel_fuse_head = nn.Sequential(nn.Linear(D + 1, D // 2), nn.GELU(), nn.Linear(D // 2, 1))
        nn.init.normal_(self.vis_vel_fuse_head[-1].weight, mean=0.0, std=1e-3)
        nn.init.constant_(self.vis_vel_fuse_head[-1].bias, 1.0)

        self.kin_head = nn.Sequential(nn.Linear(D, D // 2), nn.GELU(), nn.Linear(D // 2, 2))
        nn.init.normal_(self.kin_head[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.kin_head[-1].bias)

        self.target_box_head = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, J * 7))
        nn.init.normal_(self.target_box_head[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.target_box_head[-1].bias)

        if J > 1:
            self.mode_head: Optional[nn.Module] = nn.Sequential(nn.Linear(D, D // 2), nn.GELU(), nn.Linear(D // 2, J))
            nn.init.normal_(self.mode_head[-1].weight, mean=0.0, std=1e-3)
            nn.init.zeros_(self.mode_head[-1].bias)
        else:
            self.mode_head = None

        self.future_traj_head = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, J * H_fut * 2))
        nn.init.normal_(self.future_traj_head[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.future_traj_head[-1].bias)

        self.state_head = nn.Sequential(nn.Linear(D, D // 2), nn.GELU(), nn.Linear(D // 2, 4))
        nn.init.normal_(self.state_head[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.state_head[-1].bias)

        self.occ_head = nn.Sequential(nn.Linear(D, D // 2), nn.GELU(), nn.Linear(D // 2, 4))

    def init_state(self, batch_size: int, device: torch.device) -> TrackMemoryState:
        Mt, D, Hh = self.cfg.max_tracks, self.cfg.d_model, self.cfg.hist_len
        return TrackMemoryState(
            feat=torch.zeros((batch_size, Mt, D), dtype=torch.float32, device=device),
            boxes=torch.zeros((batch_size, Mt, 7), dtype=torch.float32, device=device),
            cls_id=torch.zeros((batch_size, Mt), dtype=torch.long, device=device),
            vel_loc=torch.zeros((batch_size, Mt, 2), dtype=torch.float32, device=device),
            alive_prob=torch.zeros((batch_size, Mt), dtype=torch.float32, device=device),
            miss_age=torch.zeros((batch_size, Mt), dtype=torch.float32, device=device),
            hits=torch.zeros((batch_size, Mt), dtype=torch.float32, device=device),
            hist_xy=torch.zeros((batch_size, Mt, Hh, 2), dtype=torch.float32, device=device),
            hist_valid=torch.zeros((batch_size, Mt, Hh), dtype=torch.bool, device=device),
            mask=torch.zeros((batch_size, Mt), dtype=torch.bool, device=device),
            track_ids=torch.zeros((batch_size, Mt), dtype=torch.long, device=device),
            gt_track_ids=torch.full((batch_size, Mt), -1, dtype=torch.long, device=device),
            next_tid=torch.ones((batch_size,), dtype=torch.long, device=device),
        )

    @staticmethod
    def _decode_vis_boxes(vis_raw: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
        bounded = torch.cat([
            0.30 * torch.tanh(res[..., :2]),
            0.15 * torch.tanh(res[..., 2:3]),
            0.10 * torch.tanh(res[..., 3:6]),
            0.12 * torch.tanh(res[..., 6:7]),
        ], dim=-1)
        gate = (0.25 * (1.0 - torch.clamp(vis_raw[..., 7], 0.0, 0.98)).pow(2)).unsqueeze(-1).unsqueeze(-1)
        r = bounded * gate
        base = vis_raw[:, :, :7].unsqueeze(2)
        lwh = torch.clamp(base[..., 3:6], min=1e-3) * torch.exp(r[..., 3:6])
        yaw = base[..., 6] + r[..., 6]
        yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
        return torch.stack([base[..., 0] + r[..., 0], base[..., 1] + r[..., 1], base[..., 2] + r[..., 2],
                            lwh[..., 0], lwh[..., 1], lwh[..., 2], yaw], dim=-1)

    @staticmethod
    def _decode_trk_boxes_local(prior_boxes: torch.Tensor, res: torch.Tensor) -> torch.Tensor:
        """Decode `(B, Mt, J, 7)` track residuals `[dfwd, dlat, dz, dlog_lwh, dyaw]` in prior local heading frame."""
        base = prior_boxes.unsqueeze(2)
        dfwd = 4.0 * torch.tanh(0.25 * res[..., 0])
        dlat = 3.0 * torch.tanh(0.33 * res[..., 1])
        dz = 0.8 * torch.tanh(res[..., 2])
        dlog = torch.clamp(res[..., 3:6], -0.6, 0.6)
        dyaw = torch.atan2(torch.sin(res[..., 6]), torch.cos(res[..., 6]))

        c, s = torch.cos(base[..., 6]), torch.sin(base[..., 6])
        x = base[..., 0] + c * dfwd - s * dlat
        y = base[..., 1] + s * dfwd + c * dlat
        z = base[..., 2] + dz
        lwh = torch.clamp(base[..., 3:6], min=1e-3) * torch.exp(dlog)
        yaw = base[..., 6] + dyaw
        yaw = torch.atan2(torch.sin(yaw), torch.cos(yaw))
        return torch.stack([x, y, z, lwh[..., 0], lwh[..., 1], lwh[..., 2], yaw], dim=-1)

    def _manage_track_slots(
        self,
        state_in: TrackMemoryState,
        hist_xy_al: torch.Tensor,
        updated_feat: torch.Tensor,
        birth_feat: torch.Tensor,
        trk_pred_box_best: torch.Tensor,
        trk_vel_loc: torch.Tensor,
        trk_alive_prob: torch.Tensor,
        attn_t2v: torch.Tensor,
        vis_raw: torch.Tensor,
        vis_mask: torch.Tensor,
        vis_exist_prob: torch.Tensor,
        vis_pred_box_best: torch.Tensor,
        vis_vel_loc: torch.Tensor,
        vis_gt_track_ids: Optional[torch.Tensor],
        attn_v2t: Optional[torch.Tensor] = None,
    ) -> Tuple[TrackMemoryState, torch.Tensor]:
        """
        Pure-GPU vectorized slot update (zero `.item()` CPU syncs, differentiable
        across `updated_feat`, `birth_feat`, `trk_vel_loc`, and `vis_vel_loc`).
        """
        B, Nv, _ = vis_raw.shape
        Mt, D, Hh = self.cfg.max_tracks, self.cfg.d_model, self.cfg.hist_len
        device = vis_raw.device

        in_mask = state_in.mask
        attn_det = attn_t2v[..., :Nv].detach()
        vis_p = (vis_exist_prob.detach() * vis_mask.to(vis_exist_prob.dtype))
        trk_p_al = (trk_alive_prob.detach() * in_mask.to(trk_alive_prob.dtype))

        vis_mass = attn_det.sum(dim=-1)                                    # (B, Mt)
        hit = in_mask & (vis_mass >= 0.50)
        miss_next = torch.where(hit, torch.zeros_like(state_in.miss_age), state_in.miss_age + 1.0)
        hits_next = torch.where(hit, state_in.hits + 1.0, state_in.hits)
        surv_mask = in_mask & (trk_p_al >= self.cfg.alive_min_prob) & (miss_next <= float(self.cfg.max_miss_age))
        surv_rank = torch.where(
            surv_mask,
            trk_p_al * torch.pow(torch.full_like(miss_next, 0.97), miss_next) + 0.15,
            torch.full_like(trk_p_al, -1e9),
        )

        # Shift 6-frame aligned BEV position history left by 1; append observed hit position
        surv_obs_xy = torch.where(
            hit.unsqueeze(-1),
            trk_pred_box_best[..., :2].detach(),
            torch.zeros((B, Mt, 2), dtype=hist_xy_al.dtype, device=device),
        ).unsqueeze(2)
        surv_hist_xy = torch.cat([hist_xy_al[:, :, 1:, :].detach(), surv_obs_xy], dim=2)
        surv_hist_valid = torch.cat([state_in.hist_valid[:, :, 1:], hit.unsqueeze(-1)], dim=2)

        top_det_j = attn_det.argmax(dim=-1)                                # (B, Mt)
        if vis_gt_track_ids is not None:
            matched_vis_valid = torch.gather(vis_mask, 1, top_det_j)
            matched_vis_gt = torch.gather(vis_gt_track_ids, 1, top_det_j)
            upd_gt = hit & matched_vis_valid & (matched_vis_gt >= 0)
            surv_gt_tids = torch.where(upd_gt, matched_vis_gt, state_in.gt_track_ids)
            birth_gt_tids = vis_gt_track_ids
        else:
            surv_gt_tids = state_in.gt_track_ids
            birth_gt_tids = torch.full((B, Nv), -1, dtype=torch.long, device=device)

        claimed_counts = torch.zeros((B, Nv), dtype=torch.long, device=device)
        claimed_counts.scatter_add_(1, top_det_j, (hit & surv_mask).to(torch.long))
        trk_active_attn = attn_det * in_mask.unsqueeze(-1).to(attn_det.dtype)
        t2v_unexplained = (1.0 - trk_active_attn.sum(dim=1).clamp(max=1.0)).clamp(min=0.0)
        if attn_v2t is not None:
            v2t_unexplained = attn_v2t[..., Mt].detach()
            unexplained = torch.minimum(t2v_unexplained, v2t_unexplained)
        else:
            unexplained = t2v_unexplained
        newborn_sc = vis_p * unexplained
        birth_mask = vis_mask & (claimed_counts == 0) & (newborn_sc >= self.cfg.birth_thresh)  # (B, Nv)

        birth_hist_xy = F.pad(vis_pred_box_best[..., :2].detach().unsqueeze(2), (0, 0, Hh - 1, 0))
        birth_hist_valid = F.pad(birth_mask.unsqueeze(2), (Hh - 1, 0), value=False)

        birth_rank_idx = birth_mask.to(torch.long).cumsum(dim=1) - 1
        birth_tids = state_in.next_tid.unsqueeze(1) + birth_rank_idx
        next_tid_out = state_in.next_tid + birth_mask.to(torch.long).sum(dim=1)
        birth_sort_sc = torch.where(birth_mask, newborn_sc, torch.full_like(newborn_sc, -1e9))
        birth_cls = torch.round(vis_raw[..., 8]).to(torch.long).clamp(0, 2)

        # Persistent track ID assigned to each visible detection j at frame t (eval continuity helper)
        max_k_attn = trk_active_attn.max(dim=1).values
        best_k_per_vis = trk_active_attn.argmax(dim=1)
        matched_in_tid = torch.gather(state_in.track_ids, 1, best_k_per_vis)
        vis_assigned_tids = torch.where(
            vis_mask & (max_k_attn >= 0.30),
            matched_in_tid,
            torch.where(birth_mask, birth_tids, torch.full_like(birth_tids, -1)),
        )

        pool_scores = torch.cat([surv_rank, birth_sort_sc], dim=1)          # (B, Mt + Nv)
        pool_mask = torch.cat([surv_mask, birth_mask], dim=1)
        pool_feat = torch.cat([updated_feat, birth_feat], dim=1)
        pool_vel = torch.cat([trk_vel_loc, vis_vel_loc], dim=1)
        pool_boxes = torch.cat([trk_pred_box_best.detach(), vis_pred_box_best.detach()], dim=1)
        pool_cls = torch.cat([state_in.cls_id, birth_cls], dim=1)
        pool_alive = torch.cat([trk_p_al, vis_p], dim=1)
        pool_miss = torch.cat([miss_next, torch.zeros((B, Nv), dtype=miss_next.dtype, device=device)], dim=1)
        pool_hits = torch.cat([hits_next, torch.ones((B, Nv), dtype=hits_next.dtype, device=device)], dim=1)
        pool_hist_xy = torch.cat([surv_hist_xy, birth_hist_xy], dim=1)
        pool_hist_valid = torch.cat([surv_hist_valid, birth_hist_valid], dim=1)
        pool_tids = torch.cat([state_in.track_ids, birth_tids], dim=1)
        pool_gt_tids = torch.cat([surv_gt_tids, birth_gt_tids], dim=1)

        _, top_idx = torch.topk(pool_scores, k=Mt, dim=1, largest=True, sorted=True)
        out_mask = torch.gather(pool_mask, 1, top_idx)
        mf = out_mask.unsqueeze(-1).to(pool_feat.dtype)

        out_feat = torch.gather(pool_feat, 1, top_idx.unsqueeze(-1).expand(-1, -1, D)) * mf
        out_boxes = torch.gather(pool_boxes, 1, top_idx.unsqueeze(-1).expand(-1, -1, 7)) * mf
        out_vel = torch.gather(pool_vel, 1, top_idx.unsqueeze(-1).expand(-1, -1, 2)) * mf
        out_cls = torch.where(out_mask, torch.gather(pool_cls, 1, top_idx), torch.zeros((B, Mt), dtype=torch.long, device=device))
        out_alive = torch.where(out_mask, torch.gather(pool_alive, 1, top_idx), torch.zeros((B, Mt), dtype=pool_alive.dtype, device=device))
        out_miss = torch.where(out_mask, torch.gather(pool_miss, 1, top_idx), torch.zeros((B, Mt), dtype=pool_miss.dtype, device=device))
        out_hits = torch.where(out_mask, torch.gather(pool_hits, 1, top_idx), torch.zeros((B, Mt), dtype=pool_hits.dtype, device=device))
        out_hist_xy = torch.gather(pool_hist_xy, 1, top_idx.view(B, Mt, 1, 1).expand(-1, -1, Hh, 2)) * mf.unsqueeze(-1)
        out_hist_valid = torch.gather(pool_hist_valid, 1, top_idx.unsqueeze(-1).expand(-1, -1, Hh)) & out_mask.unsqueeze(-1)
        out_tids = torch.where(out_mask, torch.gather(pool_tids, 1, top_idx), torch.zeros((B, Mt), dtype=torch.long, device=device))
        out_gt_tids = torch.where(out_mask, torch.gather(pool_gt_tids, 1, top_idx), torch.full((B, Mt), -1, dtype=torch.long, device=device))

        next_state = TrackMemoryState(
            feat=out_feat, boxes=out_boxes, cls_id=out_cls, vel_loc=out_vel,
            alive_prob=out_alive, miss_age=out_miss, hits=out_hits,
            hist_xy=out_hist_xy, hist_valid=out_hist_valid, mask=out_mask,
            track_ids=out_tids, gt_track_ids=out_gt_tids, next_tid=next_tid_out,
        )
        return next_state, vis_assigned_tids

    def forward_step(self, step_batch: Dict[str, torch.Tensor], state: Optional[TrackMemoryState] = None) -> Tuple[Dict, TrackMemoryState]:
        vis_tok = step_batch['vis_tokens']
        vis_raw = step_batch['vis_raw']
        vis_mask = step_batch['vis_mask']
        B, Nv, _ = vis_tok.shape
        Mt, J, H_fut, Hh = self.cfg.max_tracks, self.cfg.num_modes, self.cfg.future_steps, self.cfg.hist_len

        if state is None:
            state = self.init_state(B, vis_tok.device)

        T_cur_prev = step_batch.get('T_cur_from_prev')
        if T_cur_prev is None:
            T_cur_prev = torch.eye(4, device=vis_tok.device, dtype=vis_tok.dtype).unsqueeze(0).expand(B, 4, 4)
        dt_prev = step_batch.get('dt_prev')
        if dt_prev is None:
            dt_prev = torch.full((B,), 0.1, device=vis_tok.device, dtype=vis_tok.dtype)

        # 1. Neural Track Propagation (with 6-frame aligned history)
        prop_feat, trk_boxes_prior, trk_q_init, boxes_al, trk_vel_prior, hist_xy_al = self.propagator(state, T_cur_prev, dt_prev)
        vis_mask_f = vis_mask.unsqueeze(-1).to(vis_tok.dtype)
        trk_mask_f = state.mask.unsqueeze(-1).to(vis_tok.dtype)

        # LiDAR Free-Space Visibility Check on track priors
        if 'range_img' in step_batch and 'range_img_valid' in step_batch:
            fs_feats = query_boxes_freespace_torch(trk_boxes_prior, step_batch['range_img'], step_batch['range_img_valid']) * trk_mask_f
        else:
            fs_feats = torch.zeros((B, Mt, 4), dtype=vis_tok.dtype, device=vis_tok.device)

        vis_q_in = self.token_mlp(vis_tok) + self.type_embed(torch.zeros((B, Nv), dtype=torch.long, device=vis_tok.device))
        vis_q = self.embed_drop(vis_q_in) * vis_mask_f
        trk_q = self.embed_drop(trk_q_init + self.type_embed(torch.ones((B, Mt), dtype=torch.long, device=vis_tok.device))) * trk_mask_f

        # 2. Bidirectional Cross-Attention + Joint 140x140 Self-Attention
        attn_t2v = None
        attn_v2t = None
        all_attn_t2v = []
        for layer in self.layers:
            vis_q, trk_q, attn_t2v, attn_v2t = layer(
                vis_q, trk_q, self.null_vis_token, self.null_trk_token,
                vis_raw[..., :7], vis_mask, vis_raw[..., 7],
                trk_boxes_prior, state.mask, state.alive_prob,
                dt_prev, state.miss_age,
            )
            all_attn_t2v.append(attn_t2v)

        h_vis = self.final_norm(vis_q) * vis_mask_f
        h_trk_pre = self.final_norm(trk_q) * trk_mask_f

        # 3. Neural Measurement Innovation + Multi-Frame Smoothed Displacement -> Post-GRU
        attn_vis = attn_t2v[..., :Nv]
        p_null = attn_t2v[..., Nv]
        vis_mass = attn_vis.sum(dim=-1)
        attn_vis_sharp = attn_vis * attn_vis
        w_vis = attn_vis_sharp / attn_vis_sharp.sum(dim=-1, keepdim=True).clamp(min=1e-8)

        vis_xyz_det = vis_raw[..., :3].detach()
        vis_yaw_det = vis_raw[..., 6].detach()
        vis_sc_det = vis_raw[..., 7:8].detach()
        matched_xyz = torch.bmm(w_vis, vis_xyz_det)
        matched_sin = torch.bmm(w_vis, torch.sin(vis_yaw_det).unsqueeze(-1)).squeeze(-1)
        matched_cos = torch.bmm(w_vis, torch.cos(vis_yaw_det).unsqueeze(-1)).squeeze(-1)

        dt_safe = dt_prev.view(B, 1).clamp(min=1e-2)
        obs_vx = (matched_xyz[..., 0] - boxes_al[..., 0]) / dt_safe
        obs_vy = (matched_xyz[..., 1] - boxes_al[..., 1]) / dt_safe
        ca, sa = torch.cos(boxes_al[..., 6]), torch.sin(boxes_al[..., 6])
        obs_vfwd_al = torch.clamp(ca * obs_vx + sa * obs_vy, -self.cfg.v_max, self.cfg.v_max) * vis_mass
        obs_vlat_al = torch.clamp(-sa * obs_vx + ca * obs_vy, -self.cfg.v_max, self.cfg.v_max) * vis_mass

        has_hist = state.hist_valid.any(dim=-1)
        oldest_idx = state.hist_valid.to(torch.long).argmax(dim=-1)       # (B, Mt)
        oldest_xy = torch.gather(hist_xy_al, 2, oldest_idx.view(B, Mt, 1, 1).expand(-1, -1, 1, 2)).squeeze(2)
        span_steps = (Hh - oldest_idx).clamp(min=1).to(vis_tok.dtype)
        dt_span = span_steps * dt_safe
        obs_vx_sm = ((matched_xyz[..., 0] - oldest_xy[..., 0]) / dt_span) * has_hist.to(vis_tok.dtype)
        obs_vy_sm = ((matched_xyz[..., 1] - oldest_xy[..., 1]) / dt_span) * has_hist.to(vis_tok.dtype)
        obs_vfwd_sm_al = torch.clamp(ca * obs_vx_sm + sa * obs_vy_sm, -self.cfg.v_max, self.cfg.v_max) * vis_mass
        obs_vlat_sm_al = torch.clamp(-sa * obs_vx_sm + ca * obs_vy_sm, -self.cfg.v_max, self.cfg.v_max) * vis_mass

        cp, sp = torch.cos(trk_boxes_prior[..., 6]), torch.sin(trk_boxes_prior[..., 6])
        err_x = (matched_xyz[..., 0] - trk_boxes_prior[..., 0]) * vis_mass
        err_y = (matched_xyz[..., 1] - trk_boxes_prior[..., 1]) * vis_mass
        err_z = torch.clamp((matched_xyz[..., 2] - trk_boxes_prior[..., 2]) * vis_mass, -3.0, 3.0)
        innov_fwd = torch.clamp(cp * err_x + sp * err_y, -10.0, 10.0)
        innov_lat = torch.clamp(-sp * err_x + cp * err_y, -10.0, 10.0)
        sin_dyaw = (matched_sin * cp - matched_cos * sp) * vis_mass
        cos_dyaw_m1 = ((matched_cos * cp + matched_sin * sp) - 1.0) * vis_mass

        meas_vec = torch.stack([
            obs_vfwd_al / 20.0,
            obs_vlat_al / 20.0,
            obs_vfwd_sm_al / 20.0,
            obs_vlat_sm_al / 20.0,
            innov_fwd / 5.0,
            innov_lat / 5.0,
            err_z,
            sin_dyaw,
            cos_dyaw_m1,
            vis_mass,
            p_null,
        ], dim=-1) * trk_mask_f

        D = self.cfg.d_model
        post_in = self.post_in_proj(torch.cat([h_trk_pre, meas_vec], dim=-1))
        raw_updated_feat = self.post_gru(post_in.reshape(B * Mt, D), prop_feat.reshape(B * Mt, D)).view(B, Mt, D)
        h_trk = raw_updated_feat * trk_mask_f
        h_all = torch.cat([h_vis, h_trk], dim=1)  # (B, 140, D)

        # 4. Prediction Heads (with LiDAR Free-Space Features + Decoupled Objectness & Unobserved Gating)
        s_raw = torch.clamp(vis_raw[..., 7], 1e-4, 1.0 - 1e-4)
        vis_exist_logits = torch.logit(s_raw) + 2.0 * torch.tanh(0.5 * self.exist_head(h_vis).squeeze(-1))

        hits_log = torch.log1p(state.hits).unsqueeze(-1)
        miss_log = torch.log1p(state.miss_age).unsqueeze(-1)
        alv_col = state.alive_prob.unsqueeze(-1)
        trk_alive_logits = self.alive_head(
            torch.cat([h_trk, vis_mass.unsqueeze(-1), hits_log, miss_log, alv_col, fs_feats], dim=-1)
        ).squeeze(-1)
        trk_obj_logits = self.trk_obj_head(torch.cat([h_trk, hits_log, miss_log, alv_col, fs_feats], dim=-1)).squeeze(-1)

        max_vis_attn = attn_vis.max(dim=-1).values
        att_vis_sc = torch.bmm(w_vis, vis_sc_det).squeeze(-1) * vis_mass
        unobs_res = 3.0 * torch.tanh(0.33 * self.trk_unobs_head(
            torch.cat([h_trk, p_null.unsqueeze(-1), vis_mass.unsqueeze(-1), max_vis_attn.unsqueeze(-1), att_vis_sc.unsqueeze(-1), miss_log, fs_feats], dim=-1)
        ).squeeze(-1))
        trk_unobs_logits = torch.logit(p_null.clamp(1e-4, 1.0 - 1e-4)) + unobs_res
        p_emit = (torch.sigmoid(trk_obj_logits) * torch.sigmoid(trk_unobs_logits)).clamp(1e-6, 1.0 - 1e-6)
        trk_emit_logits = torch.logit(p_emit)

        box_res = self.target_box_head(h_all).view(B, Nv + Mt, J, 7)
        vis_pred_boxes = self._decode_vis_boxes(vis_raw, box_res[:, :Nv])
        pos_gain = torch.sigmoid(self.pos_gain_head(
            torch.cat([h_trk, vis_mass.unsqueeze(-1), p_null.unsqueeze(-1), miss_log], dim=-1)
        )) * vis_mass.unsqueeze(-1)
        trk_base_xyz = (1.0 - pos_gain) * trk_boxes_prior[..., :3] + pos_gain * matched_xyz
        trk_base_boxes = torch.cat([trk_base_xyz, trk_boxes_prior[..., 3:]], dim=-1) * trk_mask_f
        trk_pred_boxes = self._decode_trk_boxes_local(trk_base_boxes, box_res[:, Nv:])
        pred_boxes = torch.cat([vis_pred_boxes, trk_pred_boxes], dim=1)

        mode_logits = self.mode_head(h_all) if self.mode_head is not None else torch.zeros((B, Nv + Mt, 1), dtype=h_all.dtype, device=h_all.device)
        best_mode = mode_logits.argmax(dim=-1)
        b_ar = torch.arange(B, device=h_all.device).unsqueeze(1)
        q_ar = torch.arange(Nv + Mt, device=h_all.device).unsqueeze(0)
        best_boxes = pred_boxes[b_ar, q_ar, best_mode]  # (B, 140, 7)

        # Neural Kalman velocity update with 6-frame smoothing + visible inheritance
        state_out = self.state_head(h_all)
        trk_vel_res = self.trk_vel_res_head(h_trk)
        ct, st = torch.cos(best_boxes[:, Nv:, 6]), torch.sin(best_boxes[:, Nv:, 6])
        obs_vel_best = torch.stack([
            torch.clamp(ct * obs_vx + st * obs_vy, -self.cfg.v_max, self.cfg.v_max) * vis_mass,
            torch.clamp(-st * obs_vx + ct * obs_vy, -self.cfg.v_max, self.cfg.v_max) * vis_mass,
        ], dim=-1)
        obs_vel_sm_best = torch.stack([
            torch.clamp(ct * obs_vx_sm + st * obs_vy_sm, -self.cfg.v_max, self.cfg.v_max) * vis_mass,
            torch.clamp(-st * obs_vx_sm + ct * obs_vy_sm, -self.cfg.v_max, self.cfg.v_max) * vis_mass,
        ], dim=-1)
        vel_sm_gate = has_hist.unsqueeze(-1).to(vis_tok.dtype) * torch.sigmoid(
            self.vel_smooth_gate_head(torch.cat([h_trk, vis_mass.unsqueeze(-1), hits_log], dim=-1))
        )
        obs_vel_comb = (1.0 - vel_sm_gate) * obs_vel_best + vel_sm_gate * obs_vel_sm_best

        prior_vel_best = torch.stack([
            ct * trk_vel_prior[..., 0] + st * trk_vel_prior[..., 1],
            -st * trk_vel_prior[..., 0] + ct * trk_vel_prior[..., 1],
        ], dim=-1)
        eff_gain = torch.sigmoid(self.vel_gain_head(
            torch.cat([h_trk, vis_mass.unsqueeze(-1), p_null.unsqueeze(-1), hits_log, miss_log], dim=-1)
        )) * vis_mass.unsqueeze(-1)
        trk_vel_loc = ((1.0 - eff_gain) * prior_vel_best + eff_gain * obs_vel_comb + trk_vel_res) * trk_mask_f
        trk_vel_lidar = torch.stack([
            ct * trk_vel_loc[..., 0] - st * trk_vel_loc[..., 1],
            st * trk_vel_loc[..., 0] + ct * trk_vel_loc[..., 1],
        ], dim=-1) * trk_mask_f

        cv, sv = torch.cos(best_boxes[:, :Nv, 6]), torch.sin(best_boxes[:, :Nv, 6])
        vis_vel_loc_single = state_out[:, :Nv, :2] * vis_mask_f
        vis_vel_lidar_single = torch.stack([
            cv * vis_vel_loc_single[..., 0] - sv * vis_vel_loc_single[..., 1],
            sv * vis_vel_loc_single[..., 0] + cv * vis_vel_loc_single[..., 1],
        ], dim=-1)
        v2t_real = attn_v2t[..., :Mt] * state.mask.unsqueeze(1).to(attn_v2t.dtype)
        v2t_mass = v2t_real.sum(dim=-1, keepdim=True)
        v2t_w = v2t_real / v2t_mass.clamp(min=1e-6)
        inherited_vel_lidar = torch.bmm(v2t_w, trk_vel_lidar)
        vis_fuse_gate = v2t_mass * torch.sigmoid(self.vis_vel_fuse_head(torch.cat([h_vis, v2t_mass], dim=-1)))
        vis_vel_lidar = ((1.0 - vis_fuse_gate) * vis_vel_lidar_single + vis_fuse_gate * inherited_vel_lidar) * vis_mask_f
        vis_vel_loc = torch.stack([
            cv * vis_vel_lidar[..., 0] + sv * vis_vel_lidar[..., 1],
            -sv * vis_vel_lidar[..., 0] + cv * vis_vel_lidar[..., 1],
        ], dim=-1) * vis_mask_f

        pred_vel = torch.cat([vis_vel_lidar, trk_vel_lidar], dim=1)
        vel_loc_all = torch.cat([vis_vel_loc, trk_vel_loc], dim=1)
        pred_log_sigma = torch.clamp(state_out[..., 2:4], -3.0, 3.0)

        # Physics-guided CTRA midpoint trajectory rollout + J-mode curved residual
        kin = self.kin_head(h_all)
        a_fwd = 6.0 * torch.tanh(0.25 * kin[..., 0])   # bounded m/s^2
        omega = 0.8 * torch.tanh(0.50 * kin[..., 1])   # bounded rad/s
        steps_t = (torch.arange(1, H_fut + 1, device=h_all.device, dtype=h_all.dtype) * 0.1).view(1, 1, 1, H_fut)
        disp_fwd = vel_loc_all[..., 0].unsqueeze(-1).unsqueeze(-1) * steps_t + 0.5 * a_fwd[:, :, None, None] * (steps_t * steps_t)
        disp_lat = vel_loc_all[..., 1].unsqueeze(-1).unsqueeze(-1) * steps_t
        theta_mid = pred_boxes[..., 6].unsqueeze(-1) + 0.5 * omega[:, :, None, None] * steps_t
        cm, sm = torch.cos(theta_mid), torch.sin(theta_mid)
        ctra_dx = cm * disp_fwd - sm * disp_lat
        ctra_dy = sm * disp_fwd + cm * disp_lat

        fut_res_loc = self.future_traj_head(h_all).view(B, Nv + Mt, J, H_fut, 2)
        yaw_j = pred_boxes[..., 6].unsqueeze(-1)
        cj, sj = torch.cos(yaw_j), torch.sin(yaw_j)
        fut_res_lidar = torch.stack([
            cj * fut_res_loc[..., 0] - sj * fut_res_loc[..., 1],
            sj * fut_res_loc[..., 0] + cj * fut_res_loc[..., 1],
        ], dim=-1)
        pred_future_xy = pred_boxes[:, :, :, :2].unsqueeze(-2) + torch.stack([ctra_dx, ctra_dy], dim=-1) + fut_res_lidar

        occ_logits = self.occ_head(h_all)

        # 5. GPU-Vectorized Slot Lifecycle Management (differentiable across updated_feat, birth_feat, vel)
        birth_feat = self.birth_proj(h_vis) * vis_mask_f
        vis_p = torch.sigmoid(vis_exist_logits) * vis_mask.to(vis_exist_logits.dtype)
        trk_p_al = torch.sigmoid(trk_alive_logits) * state.mask.to(trk_alive_logits.dtype)
        next_state, vis_assigned_tids = self._manage_track_slots(
            state, hist_xy_al, h_trk, birth_feat, best_boxes[:, Nv:], trk_vel_loc,
            trk_p_al, attn_t2v, vis_raw, vis_mask, vis_p,
            best_boxes[:, :Nv], vis_vel_loc, step_batch.get('vis_gt_track_ids'),
            attn_v2t=attn_v2t,
        )

        out = {
            'vis_exist_logits': vis_exist_logits,
            'trk_alive_logits': trk_alive_logits,
            'trk_obj_logits': trk_obj_logits,
            'trk_unobs_logits': trk_unobs_logits,
            'trk_emit_logits': trk_emit_logits,
            'exist_logits': torch.cat([vis_exist_logits, trk_emit_logits], dim=1),
            'trk_boxes_prior': trk_boxes_prior,
            'trk_vel_prior': trk_vel_prior,
            'pred_boxes': pred_boxes,
            'mode_logits': mode_logits,
            'pred_future_xy': pred_future_xy,
            'pred_vel': pred_vel,
            'pred_vel_loc': vel_loc_all,
            'pred_kin': torch.stack([a_fwd, omega], dim=-1),
            'pred_log_sigma': pred_log_sigma,
            'occ_logits': occ_logits,
            'attn_trk_to_vis': attn_t2v,        # (B, 40, 101) incl. [NULL]
            'attn_vis_to_trk': attn_v2t,        # (B, 100, 41) incl. [NULL]
            'layer_attn_t2v': all_attn_t2v,
            'vis_assigned_tids': vis_assigned_tids,
            'trk_freespace': fs_feats,
            'trk_in_mask': state.mask,
            'trk_in_cls': state.cls_id,
            'trk_in_hits': state.hits,
            'trk_in_gt_tids': state.gt_track_ids,
            'trk_in_tids': state.track_ids,
            'trk_in_miss_age': state.miss_age,
            'aux_grad_touch': (raw_updated_feat.sum() + birth_feat.sum()) * 0.0,
        }
        return out, next_state

    def forward_clip(self, clip_batch: Dict) -> List[Dict]:
        """Unroll `forward_step` chronologically over all steps of a batched clip."""
        steps = clip_batch['steps']
        B = steps[0]['vis_tokens'].shape[0]
        state = self.init_state(B, steps[0]['vis_tokens'].device)
        outs: List[Dict] = []
        for st in steps:
            out_t, state = self.forward_step(st, state)
            outs.append(out_t)
        return outs

    def forward(self, batch: Dict) -> Dict:
        if 'steps' in batch:
            return {'step_outputs': self.forward_clip(batch)}
        out, _ = self.forward_step(batch, None)
        return out
