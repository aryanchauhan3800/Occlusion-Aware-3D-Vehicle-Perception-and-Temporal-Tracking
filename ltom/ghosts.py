"""
LTOM Query & Track Slot Configuration (ltom/ghosts.py).

All hand-written ghost generation rules (heuristic velocity finite-differencing,
age-ramped score cutoffs, 1.5 m visible-suppression, 1.5 m dedup, and 0.93^age
ranking) have been removed. Instead, `LTOMFormer` maintains recurrent learned
track slots (`max_tracks` = 40) across frames via cross-attention, neural motion
propagation, self-attention duplicate suppression, and learned alive/emit heads.
"""
from __future__ import annotations

from dataclasses import dataclass

from .token_builder import TokenConfig


def default_ltom_token_config(
    K: int = 15,
    max_query: int = 100,
    max_per_frame: int = 50,
    min_score: float = 0.05,
) -> TokenConfig:
    """Standard Step-2 TokenConfig: visible detections (score >= 0.05, top 100)."""
    return TokenConfig(
        K=K,
        offline=False,
        include_current_in_memory=False,
        max_query=max_query,
        max_per_frame=max_per_frame,
        min_score=min_score,
    )


@dataclass
class GhostConfig:
    """Structural query capacity & kinematics config (no hand-crafted ghost heuristics)."""
    max_visible: int = 100
    max_ghosts: int = 40    # = LTOMConfig.max_tracks recurrent learned track slots
    v_max: float = 30.0
    frame_dt: float = 0.1

    @property
    def total_queries(self) -> int:
        return self.max_visible + self.max_ghosts
