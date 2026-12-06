"""
Step 1a — Cache frozen CenterPoint-KITTI detections on every KITTI Tracking frame.

For each sequence, writes <out>/<seq>.npz (see ltom/detection_cache.py) with per-frame
    [x, y, z, l, w, h, yaw, score, class_id]   in that sweep's own LiDAR frame
keeping LOW-confidence boxes (score >= 0.05, top-100 per frame) so partially occluded
objects survive for the temporal module. Already-finished sequences are skipped, so a
dead Kaggle session can simply re-run the cell.

Run (from anywhere; needs a GPU build of CenterPoint-KITTI / pcdet):
    python -m ltom.cache_detections \
        --root /kaggle/input/kitti-tracking \
        --ckpt /kaggle/working/checkpoint_epoch_80.pth \
        --out  /kaggle/working/ltom_cache/centerpoint_trk_training
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import List

import numpy as np

from .detection_cache import EMPTY_DETS, save_meta, save_sequence
from .kitti_tracking import CLASS_NAMES, TrackingPaths, fov_mask, load_points, read_calib

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PCDET = (
    REPO_ROOT / 'CenterPoint-KITTI'
    if (REPO_ROOT / 'CenterPoint-KITTI').exists()
    else Path('/kaggle/working/CenterPoint-KITTI')
)


def shard_sequences(seqs: List[str], num_gpus: int) -> List[List[str]]:
    """Split sequences round-robin across `num_gpus` workers (non-empty shards only)."""
    if num_gpus <= 1 or len(seqs) <= 1:
        return [list(seqs)] if seqs else []
    shards = [list(seqs[g::num_gpus]) for g in range(num_gpus)]
    return [s for s in shards if s]


def postprocess(pred: dict, score_thresh: float, max_dets: int) -> np.ndarray:
    """pcdet pred_dict -> (N, 9) float32 [x,y,z,l,w,h,yaw,score,class_id(0-based)] sorted by score."""
    boxes = pred['pred_boxes'].detach().cpu().numpy()
    scores = pred['pred_scores'].detach().cpu().numpy()
    labels = pred['pred_labels'].detach().cpu().numpy().astype(np.int64) - 1  # pcdet labels are 1-based
    keep = scores >= score_thresh
    boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
    order = np.argsort(-scores)[:max_dets]
    if len(order) == 0:
        return EMPTY_DETS
    return np.column_stack([boxes[order, :7], scores[order], labels[order]]).astype(np.float32)


def build_dataset_cls():
    from pcdet.datasets import DatasetTemplate

    class KittiTrackingSequence(DatasetTemplate):
        """All LiDAR sweeps of one tracking sequence, preprocessed exactly like KITTI val."""

        def __init__(self, dataset_cfg, class_names, paths: TrackingPaths, seq: str, use_fov=True, logger=None):
            super().__init__(dataset_cfg=dataset_cfg, class_names=class_names, training=False,
                             root_path=Path(paths.velodyne), logger=logger)
            self.paths, self.seq, self.use_fov = paths, seq, use_fov
            self.frames = paths.frames(seq)
            self.calib = read_calib(os.path.join(paths.calib, f'{seq}.txt'))
            self.img_shape = paths.image_shape(seq)

        def __len__(self):
            return len(self.frames)

        def __getitem__(self, index):
            frame = self.frames[index]
            points = load_points(self.paths.lidar_file(self.seq, frame))
            if self.use_fov:
                points = points[fov_mask(points[:, :3], self.calib, self.img_shape)]
            if len(points) == 0:
                points = np.zeros((1, 4), dtype=np.float32)
            data = self.prepare_data({'points': points, 'frame_id': f'{self.seq}_{frame:06d}'})
            data['trk_frame'] = frame
            return data

    return KittiTrackingSequence


def load_model(cfg_file: str, ckpt: str, score_thresh: float, nms_thresh=None, pcdet_root=DEFAULT_PCDET):
    import torch
    sys.path.insert(0, str(pcdet_root))
    from pcdet.config import cfg, cfg_from_yaml_file
    from pcdet.models import build_network
    from pcdet.utils import common_utils

    cwd = os.getcwd()
    os.chdir(pcdet_root / 'tools')  # _BASE_CONFIG_ paths in the yaml are relative to tools/
    try:
        cfg_from_yaml_file(cfg_file, cfg)
    finally:
        os.chdir(cwd)
    cfg.MODEL.POST_PROCESSING.SCORE_THRESH = score_thresh
    if nms_thresh is not None:
        cfg.MODEL.POST_PROCESSING.NMS_CONFIG.NMS_THRESH = nms_thresh
    assert list(cfg.CLASS_NAMES) == list(CLASS_NAMES), cfg.CLASS_NAMES

    logger = common_utils.create_logger()
    return cfg, logger, (lambda dataset: _build(cfg, dataset, ckpt, logger, torch, build_network))


def _build(cfg, dataset, ckpt, logger, torch, build_network):
    model = build_network(model_cfg=cfg.MODEL, num_class=len(cfg.CLASS_NAMES), dataset=dataset)
    model.load_params_from_file(filename=ckpt, logger=logger, to_cpu=True)
    return model.cuda().eval()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', required=True, help='KITTI Tracking root (searched recursively)')
    ap.add_argument('--split', default='training')
    ap.add_argument('--ckpt', required=True, help='CLEAN checkpoint_epoch_80.pth (HF: centerpoint-kitti-checkpoints-clean)')
    ap.add_argument('--cfg_file', default='cfgs/kitti_models/centerpoint.yaml', help='relative to CenterPoint-KITTI/tools')
    ap.add_argument('--pcdet_root', default=str(DEFAULT_PCDET))
    ap.add_argument('--out', required=True)
    ap.add_argument('--seqs', nargs='*', default=None)
    ap.add_argument('--score_thresh', type=float, default=0.05)
    ap.add_argument('--max_dets', type=int, default=100)
    ap.add_argument('--nms_thresh', type=float, default=None, help='override BEV NMS IoU (trained cfg: 0.01)')
    ap.add_argument('--batch_size', type=int, default=4)
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--no_fov', action='store_true', help='do NOT crop to camera FOV (model was trained with FOV crop)')
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--hf_upload', action='store_true', help='upload each finished <seq>.npz via kaggle_autosave')
    ap.add_argument('--num_gpus', type=int, default=0, help='0 = auto-use all visible GPUs in parallel')
    ap.add_argument('--_worker_id', type=int, default=-1, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    import torch
    from torch.utils.data import DataLoader

    paths = TrackingPaths.discover(args.root, args.split)
    seqs = args.seqs or paths.sequences()
    pcdet_root = Path(args.pcdet_root)

    pending_seqs = [s for s in seqs if args.overwrite or not os.path.exists(os.path.join(args.out, f'{s}.npz'))]
    n_gpus = args.num_gpus if args.num_gpus > 0 else torch.cuda.device_count()
    if args._worker_id < 0 and n_gpus >= 2 and len(pending_seqs) >= 2:
        cfg, logger, _ = load_model(args.cfg_file, args.ckpt, args.score_thresh, args.nms_thresh, pcdet_root)
        ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
        save_meta(args.out, {
            'ckpt': os.path.abspath(args.ckpt), 'ckpt_epoch': ck.get('epoch'), 'cfg_file': args.cfg_file,
            'split': args.split, 'score_thresh': args.score_thresh, 'max_dets': args.max_dets,
            'nms_thresh': float(cfg.MODEL.POST_PROCESSING.NMS_CONFIG.NMS_THRESH), 'fov_crop': not args.no_fov,
            'class_names': list(CLASS_NAMES), 'columns': ['x', 'y', 'z', 'l', 'w', 'h', 'yaw', 'score', 'class_id'],
            'frame': 'lidar (own sweep)', 'paths': vars(paths),
        })
        del ck

        shards = shard_sequences(pending_seqs, n_gpus)
        logger.info(f'Sharding {len(pending_seqs)} sequences across {len(shards)} GPUs: {shards}')
        procs = []
        for g, shard in enumerate(shards):
            cmd = [
                sys.executable, '-m', 'ltom.cache_detections',
                '--root', args.root, '--split', args.split, '--ckpt', args.ckpt,
                '--cfg_file', args.cfg_file, '--pcdet_root', args.pcdet_root, '--out', args.out,
                '--score_thresh', str(args.score_thresh), '--max_dets', str(args.max_dets),
                '--batch_size', str(args.batch_size), '--workers', str(args.workers),
                '--num_gpus', '1', '--_worker_id', str(g), '--seqs', *shard,
            ]
            if args.nms_thresh is not None:
                cmd += ['--nms_thresh', str(args.nms_thresh)]
            if args.no_fov:
                cmd.append('--no_fov')
            if args.overwrite:
                cmd.append('--overwrite')
            if args.hf_upload:
                cmd.append('--hf_upload')
            procs.append((g, subprocess.Popen(cmd, env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(g)})))

        for g, p in procs:
            rc = p.wait()
            if rc != 0:
                raise RuntimeError(f'GPU worker {g} failed with exit code {rc}')

        if args.hf_upload:
            try:
                sys.path.insert(0, '/kaggle/working')
                import kaggle_autosave as autosave
                autosave.setup()
                autosave.upload(os.path.join(args.out, 'meta.json'), f'ltom_cache/{args.split}/meta.json')
            except Exception as e:
                logger.warning(f'HF meta upload skipped: {e}')
        return

    cfg, logger, make_model = load_model(args.cfg_file, args.ckpt, args.score_thresh, args.nms_thresh, pcdet_root)
    from pcdet.models import load_data_to_gpu
    SeqDataset = build_dataset_cls()

    if args._worker_id < 0:
        ck = torch.load(args.ckpt, map_location='cpu', weights_only=False)
        logger.info(f"Checkpoint epoch={ck.get('epoch')} version={ck.get('version')}")
        save_meta(args.out, {
            'ckpt': os.path.abspath(args.ckpt), 'ckpt_epoch': ck.get('epoch'), 'cfg_file': args.cfg_file,
            'split': args.split, 'score_thresh': args.score_thresh, 'max_dets': args.max_dets,
            'nms_thresh': float(cfg.MODEL.POST_PROCESSING.NMS_CONFIG.NMS_THRESH), 'fov_crop': not args.no_fov,
            'class_names': list(CLASS_NAMES), 'columns': ['x', 'y', 'z', 'l', 'w', 'h', 'yaw', 'score', 'class_id'],
            'frame': 'lidar (own sweep)', 'paths': vars(paths),
        })
        del ck

    autosave = None
    if args.hf_upload:
        try:
            sys.path.insert(0, '/kaggle/working')
            import kaggle_autosave as autosave
            autosave.setup()
        except Exception as e:
            logger.warning(f'HF upload disabled: {e}')
            autosave = None

    model = None
    total_t0 = time.time()
    for si, seq in enumerate(seqs):
        out_file = os.path.join(args.out, f'{seq}.npz')
        if os.path.exists(out_file) and not args.overwrite:
            logger.info(f'[{si + 1}/{len(seqs)}] seq {seq}: cached, skipping')
            continue
        ds = SeqDataset(cfg.DATA_CONFIG, cfg.CLASS_NAMES, paths, seq, use_fov=not args.no_fov, logger=logger)
        if model is None:
            model = make_model(ds)
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers,
                        collate_fn=ds.collate_batch, pin_memory=True)
        per_frame, n_dets, t0 = {}, 0, time.time()
        with torch.no_grad():
            for batch in dl:
                frames = list(batch.pop('trk_frame'))
                load_data_to_gpu(batch)
                preds, _ = model(batch)
                for f, p in zip(frames, preds):
                    per_frame[int(f)] = postprocess(p, args.score_thresh, args.max_dets)
                    n_dets += len(per_frame[int(f)])
        save_sequence(args.out, seq, per_frame)
        dt = time.time() - t0
        logger.info(f'[{si + 1}/{len(seqs)}] seq {seq}: {len(ds)} frames, {n_dets} dets '
                    f'({n_dets / max(len(ds), 1):.1f}/frame), {len(ds) / dt:.1f} FPS -> {out_file}')
        if autosave is not None:
            autosave.upload(out_file, f'ltom_cache/{args.split}/{seq}.npz')
    if autosave is not None and args._worker_id < 0:
        autosave.upload(os.path.join(args.out, 'meta.json'), f'ltom_cache/{args.split}/meta.json')
    logger.info(f'Done in {(time.time() - total_t0) / 60:.1f} min')


if __name__ == '__main__':
    main()
