"""
Live Anti-Overfitting Training Graph & Jupyter Runner (ltom/live_plot.py).

- `save_training_plot(...)`: renders a 3-panel PNG (Train Losses, Overall Car 3D AP@0.70
  vs. Single-Frame Baseline with [BEST] marker & Early-Stop patience, and Occlusion
  Slices + Ghost Recall) atomically using matplotlib's Agg backend.
- `run_with_live_plot(...)`: launches a subprocess (e.g. `torchrun` across 2 GPUs)
  and updates the live PNG inside a Jupyter/Kaggle cell while streaming stdout logs.
"""
from __future__ import annotations

import os
import subprocess
import time
from typing import Dict, List, Optional


def save_training_plot(
    history: List[Dict],
    out_png: str,
    title: str = 'LTOMFormer Training',
    patience: Optional[int] = None,
    wait_epochs: int = 0,
) -> str:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6), dpi=130)

    # Panel 1: Train Losses (skip epoch 0 which is pre-train eval)
    tr_rows = [r for r in history if r.get('train')]
    ax = axes[0]
    if tr_rows:
        ep_tr = [r['epoch'] for r in tr_rows]
        ax.plot(ep_tr, [r['train']['loss'] for r in tr_rows], label='total', lw=2.0, color='#1f77b4')
        ax.plot(ep_tr, [r['train']['loss_exist'] for r in tr_rows], label='exist(QFL)', lw=1.4, color='#ff7f0e')
        ax.plot(ep_tr, [r['train']['loss_box'] for r in tr_rows], label='box', lw=1.4, color='#2ca02c')
        ax.plot(ep_tr, [r['train']['loss_traj'] for r in tr_rows], label='traj', lw=1.4, color='#9467bd')
        ax.plot(ep_tr, [r['train']['loss_assoc'] for r in tr_rows], label='assoc', lw=1.4, color='#8c564b')
        ax.legend(fontsize=8, loc='upper right')
    ax.set_title('Train Losses')
    ax.set_xlabel('Epoch')
    ax.grid(True, alpha=0.3)

    # Panel 2: Overall Car 3D AP@0.70 vs Baseline + [BEST] marker
    val_rows = [r for r in history if r.get('val') and r['val'].get('ltom')]
    ax = axes[1]
    if val_rows:
        ep_v = [r['epoch'] for r in val_rows]
        ap_ltom = [r['val']['ltom']['overall_3d_070'] for r in val_rows]
        ap_base = val_rows[0]['val']['baseline']['overall_3d_070']
        sel_scores = [r['val'].get('sel_score', r['val']['ltom']['overall_3d_070']) for r in val_rows]
        best_i = max(range(len(val_rows)), key=lambda i: sel_scores[i])

        ax.axhline(ap_base, ls='--', color='#444444', lw=1.5, label=f'CenterPoint Base ({ap_base:.2f}%)')
        ax.plot(ep_v, ap_ltom, marker='o', ms=4, lw=2.0, color='#d62728', label='LTOM Car 3D@0.70')
        ax.scatter([ep_v[best_i]], [ap_ltom[best_i]], s=140, marker='*', color='#f1c40f',
                   edgecolors='black', zorder=5, label=f'Best Ep {ep_v[best_i]} ({ap_ltom[best_i]:.2f}%)')
        ax.legend(fontsize=8, loc='lower right')
    pat_str = f' | Patience {wait_epochs}/{patience}' if patience is not None else ''
    ax.set_title(f'Overall Val Car 3D AP@0.70{pat_str}')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('AP_R40 (%)')
    ax.grid(True, alpha=0.3)

    # Panel 3: Occlusion Slices & Ghost Recall
    ax = axes[2]
    if val_rows:
        ep_v = [r['epoch'] for r in val_rows]
        occ1 = [r['val']['ltom']['occ_1_3d_070'] for r in val_rows]
        occ2 = [r['val']['ltom']['occ_2plus_3d_070'] for r in val_rows]
        base_occ2 = val_rows[0]['val']['baseline']['occ_2plus_3d_070']
        gh_rec = [100.0 * r['val']['diagnostics']['ghost_occ_recall'] for r in val_rows]

        ax.axhline(base_occ2, ls='--', color='#7f7f7f', lw=1.4, label=f'Base Occ2+ ({base_occ2:.2f}%)')
        ax.plot(ep_v, occ1, marker='s', ms=3.5, lw=1.6, color='#17becf', label='LTOM Occ=1 3D@0.70')
        ax.plot(ep_v, occ2, marker='^', ms=4.0, lw=2.0, color='#e377c2', label='LTOM Occ=2+ 3D@0.70')
        ax.plot(ep_v, gh_rec, marker='.', lw=1.6, ls='-.', color='#2ca02c', label='Ghost Occ Recall (%)')
        ax.legend(fontsize=8, loc='best')
    ax.set_title('Occlusion AP & Ghost Recall')
    ax.set_xlabel('Epoch')
    ax.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=11, fontweight='bold')
    fig.tight_layout()
    base_dir = os.path.dirname(os.path.abspath(out_png))
    tmp = os.path.join(base_dir, f'.tmp_{os.path.basename(out_png)}')
    fig.savefig(tmp)
    plt.close(fig)
    os.replace(tmp, out_png)
    return out_png


def run_with_live_plot(cmd: List[str], png_path: str, env: Optional[Dict[str, str]] = None) -> int:
    """
    Run `cmd` (e.g. `torchrun ...`) in a Jupyter cell, updating `png_path` live above
    streamed stdout logs via IPython display handles (safe no-op if IPython is absent).
    """
    handle = None
    try:
        from IPython.display import Image, display
        handle = display(f'Starting: {" ".join(cmd)}', display_id=True)
    except Exception:
        pass

    merged_env = {**os.environ, **(env or {}), 'PYTHONUNBUFFERED': '1'}
    last_mtime = 0.0

    def _refresh_img():
        nonlocal last_mtime
        if handle is not None and os.path.exists(png_path):
            mt = os.path.getmtime(png_path)
            if mt > last_mtime:
                last_mtime = mt
                try:
                    from IPython.display import Image
                    handle.update(Image(filename=png_path))
                except Exception:
                    pass

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=merged_env, bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end='', flush=True)
        _refresh_img()
    rc = proc.wait()
    time.sleep(0.1)
    _refresh_img()
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)
    return rc
