"""
Training Script for Recurrent Track-Query LTOMFormer (ltom/train_ltom.py).

Trains end-to-end on chronological video clips (`LTOMClipDataset`, `clip_len=8`)
so `LTOMFormer` learns birth, motion propagation, occlusion ghost emission,
duplicate suppression, and post-occlusion identity recovery directly from data.

Usage (Dual-GPU T4 x2):
    torchrun --nproc_per_node=2 --rdzv_backend=c10d --rdzv_endpoint=127.0.0.1:29501 \
        -m ltom.train_ltom --root /kaggle/input --det_cache /kaggle/working/ltom_cache/training \
        --num_modes 1 --epochs 20 --batch_size 16 --lr 2e-4 --eval_every 1 --patience 6 \
        --save_dir /kaggle/working/ltom_ckpts --hf_upload
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from dataclasses import asdict
from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from .dataset import (
    AugmentConfig,
    LTOMClipDataset,
    LTOMDataset,
    ltom_clip_collate,
)
from .eval_ltom import evaluate_model
from .ghosts import GhostConfig, default_ltom_token_config
from .live_plot import save_training_plot
from .losses import RecurrentLTOMLoss
from .model import LTOMConfig, LTOMFormer


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _save_ckpt(path: str, model: LTOMFormer, optimizer, scheduler, epoch: int, metrics: Dict):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.tmp'
    torch.save({
        'epoch': epoch,
        'model_cfg': asdict(model.cfg),
        'model_state': model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'scheduler_state': scheduler.state_dict() if scheduler is not None else None,
        'metrics': metrics,
    }, tmp)
    os.replace(tmp, path)


def _unwrap(model: torch.nn.Module) -> LTOMFormer:
    return model.module if hasattr(model, 'module') else model  # type: ignore[return-value]


def _compute_sel_score(lt: Dict, dg: Dict, base: Dict) -> float:
    """Protect baseline Car 3D AP while rewarding Occ2+ AP and balanced Ghost F1."""
    if lt.get('occ_2plus_gt', 0) <= 0:
        return float(lt['overall_3d_070'])
    ap_drop = max(0.0, float(base['overall_3d_070']) - float(lt['overall_3d_070']))
    g_rec = float(dg.get('ghost_recall_on_missed', 0.0))
    g_prec = float(dg.get('ghost_precision_any', 0.0))
    g_f1 = (2.0 * g_rec * g_prec) / max(g_rec + g_prec, 1e-6)
    return (
        0.55 * float(lt['overall_3d_070'])
        + 0.35 * float(lt['occ_2plus_3d_070'])
        + 8.0 * g_f1
        - 1.50 * ap_drop
    )


def _move_clip_to_device(clip_batch: Dict, device: torch.device) -> Dict:
    return {
        'seq': clip_batch['seq'],
        'clip_len': clip_batch['clip_len'],
        'steps': [
            {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in st.items()}
            for st in clip_batch['steps']
        ],
    }


def train_ltom(
    root: str,
    det_cache: str,
    save_dir: str,
    num_modes: int = 1,
    epochs: int = 24,
    batch_size: int = 16,
    clip_len: int = 12,
    stride: int = 4,
    lr: float = 2e-4,
    weight_decay: float = 2e-2,
    grad_clip: float = 5.0,
    workers: int = 2,
    eval_every: int = 1,
    patience: int = 7,
    seed: int = 42,
    syn_occ_drop_prob: float = 0.25,
    train_seqs: Optional[Sequence[str]] = None,
    val_seqs: Optional[Sequence[str]] = None,
    max_steps_per_epoch: Optional[int] = None,
    hf_upload: bool = False,
    plot_live: bool = True,
) -> Dict:
    world_env = int(os.environ.get('WORLD_SIZE', '1'))
    is_ddp = ('LOCAL_RANK' in os.environ) and (world_env > 1)
    we_init_pg = False

    if is_ddp:
        local_rank = int(os.environ['LOCAL_RANK'])
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device('cuda', local_rank)
            backend = 'nccl'
        else:
            device = torch.device('cpu')
            backend = 'gloo'
        if not dist.is_initialized():
            dist.init_process_group(backend=backend, init_method='env://')
            we_init_pg = True
        rank = dist.get_rank()
        world_size = dist.get_world_size()
    else:
        local_rank = 0
        rank = 0
        world_size = 1
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    is_main = (rank == 0)

    try:
        tcfg = default_ltom_token_config()
        gcfg = GhostConfig(frame_dt=tcfg.frame_dt)
        aug = AugmentConfig(syn_occ_drop_prob=syn_occ_drop_prob)

        train_ds = LTOMClipDataset(
            root=root, det_cache=det_cache, split='train', seqs=train_seqs,
            token_cfg=tcfg, ghost_cfg=gcfg, aug_cfg=aug,
            clip_len=clip_len, stride=stride, training=True, seed=seed + rank,
        )
        val_ds = LTOMDataset(
            root=root, det_cache=det_cache, split='val', seqs=val_seqs,
            token_cfg=tcfg, ghost_cfg=gcfg, training=False, seed=seed,
        )
        assert len(train_ds) > 0, 'Empty LTOM clip training dataset!'
        assert len(val_ds) > 0, 'Empty LTOM validation dataset!'

        pin = torch.cuda.is_available()
        per_gpu_bs = max(1, batch_size // world_size) if is_ddp else batch_size
        train_sampler = (
            DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=seed)
            if is_ddp else None
        )
        train_dl = DataLoader(
            train_ds, batch_size=per_gpu_bs, shuffle=(train_sampler is None),
            sampler=train_sampler, num_workers=workers, collate_fn=ltom_clip_collate, pin_memory=pin,
        )

        set_seed(seed)
        mcfg = LTOMConfig(num_modes=num_modes)
        base_model = LTOMFormer(mcfg).to(device)
        if is_ddp:
            model: torch.nn.Module = torch.nn.parallel.DistributedDataParallel(
                base_model,
                device_ids=[local_rank] if device.type == 'cuda' else None,
            )
        else:
            model = base_model

        raw_model = _unwrap(model)
        criterion = RecurrentLTOMLoss()
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.05)

        autosave = None
        if hf_upload and is_main:
            try:
                sys.path.insert(0, '/kaggle/working')
                import kaggle_autosave as autosave
                autosave.setup()
            except Exception as e:
                print(f'[LTOM] HF upload disabled: {e}', flush=True)
                autosave = None

        os.makedirs(save_dir, exist_ok=True)
        best_path = os.path.join(save_dir, f'best_ltom_J{num_modes}.pth')
        last_path = os.path.join(save_dir, f'last_ltom_J{num_modes}.pth')
        plot_path = os.path.join(save_dir, f'training_curves_J{num_modes}.png')

        history = []
        best_score = -1.0
        best_epoch = 0
        wait_epochs = 0
        display_handle = None

        if is_main:
            n_params = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
            gpu_desc = f'DDP x{world_size}' if is_ddp else str(device)
            print(
                f'[LTOM-Recurrent] Mode={gpu_desc} | J={num_modes} | params={n_params:,} | '
                f'clips={len(train_ds)} (len={clip_len}, stride={stride}) | '
                f'global_bs={per_gpu_bs * world_size} | val={len(val_ds)} frames ({len(val_ds.seqs)} seqs) | patience={patience}',
                flush=True,
            )

            eval0 = evaluate_model(raw_model, val_ds, device)
            lt0, dg0, base0 = eval0['ltom'], eval0['diagnostics'], eval0['baseline_centerpoint']
            sel0 = _compute_sel_score(lt0, dg0, base0)
            best_score = sel0
            best_epoch = 0
            val0 = {'ltom': lt0, 'diagnostics': dg0, 'baseline': base0, 'sel_score': round(sel0, 4)}
            _save_ckpt(best_path, raw_model, optimizer, scheduler, 0, val0)
            history.append({'epoch': 0, 'train': {}, 'val': val0})
            print(
                f"[Epoch 00/{epochs:02d}] Pre-train Val Car3D@0.70={lt0['overall_3d_070']:.2f}% "
                f"(base {base0['overall_3d_070']:.2f}%) | Occ2+={lt0['occ_2plus_3d_070']:.2f}% | "
                f"ghostRec={dg0['ghost_occ_recall']:.3f}  [INIT]",
                flush=True,
            )
            if plot_live:
                save_training_plot(history, plot_path, title=f'LTOMFormer Recurrent J={num_modes}', patience=patience, wait_epochs=0)
                try:
                    from IPython import get_ipython
                    if get_ipython() is not None:
                        from IPython.display import Image, display
                        display_handle = display(Image(filename=plot_path), display_id=True)
                except Exception:
                    pass

        if is_ddp:
            dist.barrier()

        loss_keys = ('loss', 'loss_exist', 'loss_alive', 'loss_box', 'loss_traj', 'loss_state', 'loss_assoc', 'loss_occ')
        for epoch in range(1, epochs + 1):
            t0 = time.time()
            if train_sampler is not None:
                train_sampler.set_epoch(epoch)

            model.train()
            loss_sums = {k: 0.0 for k in loss_keys}
            steps = 0

            for step, clip_batch in enumerate(train_dl, start=1):
                clip_dev = _move_clip_to_device(clip_batch, device)
                optimizer.zero_grad(set_to_none=True)
                out = model(clip_dev)
                losses = criterion(out, clip_dev)
                losses['loss'].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

                for k in loss_keys:
                    loss_sums[k] += float(losses[k].item())
                steps += 1
                if max_steps_per_epoch is not None and step >= max_steps_per_epoch:
                    break

            scheduler.step()

            if is_ddp:
                vec = torch.tensor([loss_sums[k] for k in loss_keys] + [float(steps)], dtype=torch.float64, device=device)
                dist.all_reduce(vec, op=dist.ReduceOp.SUM)
                tot_steps = max(float(vec[-1].item()), 1.0)
                avg = {k: round(float(vec[i].item()) / tot_steps, 4) for i, k in enumerate(loss_keys)}
            else:
                avg = {k: round(v / max(steps, 1), 4) for k, v in loss_sums.items()}

            stop_flag = torch.tensor(0, dtype=torch.int32, device=device)

            if is_main:
                dt = time.time() - t0
                msg = (
                    f"[Epoch {epoch:02d}/{epochs:02d}] {dt:.1f}s | lr={optimizer.param_groups[0]['lr']:.2e} | "
                    f"loss={avg['loss']:.4f} (ex={avg['loss_exist']:.3f} alv={avg['loss_alive']:.3f} "
                    f"box={avg['loss_box']:.3f} trj={avg['loss_traj']:.3f} st={avg['loss_state']:.3f} "
                    f"asc={avg['loss_assoc']:.3f})"
                )

                val_metrics = {}
                if epoch % eval_every == 0 or epoch == epochs:
                    eval_res = evaluate_model(raw_model, val_ds, device)
                    lt, dg, base = eval_res['ltom'], eval_res['diagnostics'], eval_res['baseline_centerpoint']
                    sel_score = _compute_sel_score(lt, dg, base)
                    val_metrics = {'ltom': lt, 'diagnostics': dg, 'baseline': base, 'sel_score': round(sel_score, 4)}
                    msg += (
                        f" || Val Car3D@0.70={lt['overall_3d_070']:.2f}% (base {base['overall_3d_070']:.2f}%) | "
                        f"Occ2+={lt['occ_2plus_3d_070']:.2f}% | ghostRec={dg['ghost_occ_recall']:.3f} | "
                        f"ghostRecMissed={dg.get('ghost_recall_on_missed', 0.0):.3f} | assoc={dg['assoc_acc']:.3f}"
                    )
                    if sel_score >= best_score + 0.01:
                        best_score = sel_score
                        best_epoch = epoch
                        wait_epochs = 0
                        _save_ckpt(best_path, raw_model, optimizer, scheduler, epoch, val_metrics)
                        msg += '  [BEST]'
                        if autosave is not None:
                            autosave.upload(best_path, f'ltom_ckpts/best_ltom_J{num_modes}.pth')
                    elif epoch > 3:
                        wait_epochs += 1

                    if patience > 0 and wait_epochs >= patience and epoch > 3:
                        stop_flag.fill_(1)

                print(msg, flush=True)
                _save_ckpt(last_path, raw_model, optimizer, scheduler, epoch, val_metrics)
                if autosave is not None and (epoch % 5 == 0 or epoch == epochs):
                    autosave.upload(last_path, f'ltom_ckpts/last_ltom_J{num_modes}.pth')
                history.append({'epoch': epoch, 'train': avg, 'val': val_metrics})

                if plot_live and val_metrics:
                    save_training_plot(
                        history, plot_path,
                        title=f'LTOMFormer Recurrent J={num_modes} (Best Ep {best_epoch}: score={best_score:.2f})',
                        patience=patience, wait_epochs=wait_epochs,
                    )
                    if display_handle is not None:
                        try:
                            from IPython.display import Image
                            display_handle.update(Image(filename=plot_path))
                        except Exception:
                            pass

            if is_ddp:
                dist.broadcast(stop_flag, src=0)
            if int(stop_flag.item()) == 1:
                if is_main:
                    print(
                        f'[EarlyStop] No val improvement for {patience} epochs — '
                        f'stopping at epoch {epoch} (best epoch {best_epoch}: score={best_score:.2f})',
                        flush=True,
                    )
                break

        if is_main:
            hist_path = os.path.join(save_dir, f'train_history_J{num_modes}.json')
            with open(hist_path, 'w') as f:
                json.dump(history, f, indent=2)
            if plot_live:
                save_training_plot(
                    history, plot_path,
                    title=f'LTOMFormer Recurrent J={num_modes} (Best Ep {best_epoch}: score={best_score:.2f})',
                    patience=patience, wait_epochs=wait_epochs,
                )
            if autosave is not None:
                autosave.upload(hist_path, f'ltom_ckpts/train_history_J{num_modes}.json')
                if os.path.exists(plot_path):
                    autosave.upload(plot_path, f'ltom_ckpts/training_curves_J{num_modes}.png')

        return {
            'best_ckpt': best_path,
            'last_ckpt': last_path,
            'plot_path': plot_path,
            'best_score': best_score,
            'best_epoch': best_epoch,
            'history': history,
        }
    finally:
        if we_init_pg and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', required=True, help='KITTI Tracking root (needs oxts, calib, label_02)')
    ap.add_argument('--det_cache', required=True)
    ap.add_argument('--save_dir', required=True)
    ap.add_argument('--num_modes', type=int, default=1, help='J=1 default, J=3 multi-hypothesis')
    ap.add_argument('--epochs', type=int, default=24)
    ap.add_argument('--batch_size', type=int, default=16, help='Global clip batch size across GPUs')
    ap.add_argument('--clip_len', type=int, default=12)
    ap.add_argument('--stride', type=int, default=4)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--weight_decay', type=float, default=2e-2)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--eval_every', type=int, default=1)
    ap.add_argument('--patience', type=int, default=7, help='Early stopping patience (0 disables)')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--syn_occ_drop', type=float, default=0.25)
    ap.add_argument('--mem_drop', type=float, default=0.10, help='Unused legacy arg (kept for CLI compat)')
    ap.add_argument('--hf_upload', action='store_true')
    ap.add_argument('--no_plot', action='store_true')
    args = ap.parse_args(argv)

    train_ltom(
        root=args.root,
        det_cache=args.det_cache,
        save_dir=args.save_dir,
        num_modes=args.num_modes,
        epochs=args.epochs,
        batch_size=args.batch_size,
        clip_len=args.clip_len,
        stride=args.stride,
        lr=args.lr,
        weight_decay=args.weight_decay,
        workers=args.workers,
        eval_every=args.eval_every,
        patience=args.patience,
        seed=args.seed,
        syn_occ_drop_prob=args.syn_occ_drop,
        hf_upload=args.hf_upload,
        plot_live=not args.no_plot,
    )
    return 0


if __name__ == '__main__':
    sys.exit(main())
