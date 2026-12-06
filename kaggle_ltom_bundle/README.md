# Kaggle LTOM Bundle (`ltom_kitti_tracking_kaggle.ipynb`)

End-to-end Kaggle runner for **Step 1 (Dual-GPU Detection Caching + Ego-Pose Alignment + Tokenization)** and **Step 2 (`LTOMFormer` v2 Dual-GPU DDP Training + Live Anti-Overfitting Graph + Early Stopping + Evaluation)** on **KITTI Tracking (`leducnhuan/kitti-tracking`)**.

## Prerequisites on Kaggle
1. Attach dataset: `leducnhuan/kitti-tracking` (listed in `kernel-metadata.json`).
2. In **Notebook options**: set **Accelerator → GPU T4 x2** and **Internet → ON**.
3. Attach Kaggle Secret: **`HF_TOKEN`** (Hugging Face **write** token) under **Add-ons → Secrets** so:
   - Clean CenterPoint checkpoint **`aryan3800/centerpoint-kitti-checkpoints-clean/checkpoint_epoch_80.pth`** (`88.78% / 78.38% / 75.55%` Car 3D AP) is pulled automatically. *(Never use the old Nov 24 checkpoint.)*
   - Cached detections (`ltom_cache/training/<seq>.npz`), `LTOMFormer` checkpoints (`best_ltom_J1.pth`, `best_ltom_J3.pth`), live plots (`training_curves_J*.png`), and `ltom_eval_report.json` auto-save via `kaggle_autosave.py`.

## Exact Commands Executed by the Notebook

```bash
# 1. Cache frozen CenterPoint detections (auto-shards across both T4 GPUs)
python -m ltom.cache_detections \
    --root /kaggle/input/kitti-tracking \
    --ckpt /kaggle/working/checkpoint_epoch_80.pth \
    --out  /kaggle/working/ltom_cache/training \
    --hf_upload

# 2. Verify ego-pose alignment (< 0.3m median residual on static cars from t-3..t-1)
python -m ltom.sanity_check_alignment --root /kaggle/input/kitti-tracking --seqs 0000 0005 0010
python -m ltom.sanity_check_alignment --root /kaggle/input/kitti-tracking --det_cache /kaggle/working/ltom_cache/training

# 3. Train LTOMFormer J=1 (default) and J=3 (multi-hypothesis ablation) on Dual-T4 DDP
torchrun --nproc_per_node=2 --rdzv_backend=c10d --rdzv_endpoint=127.0.0.1:29501 \
    -m ltom.train_ltom --root /kaggle/input --det_cache /kaggle/working/ltom_cache/training \
    --num_modes 1 --epochs 20 --batch_size 32 --eval_every 1 --patience 6 \
    --save_dir /kaggle/working/ltom_ckpts --hf_upload

torchrun --nproc_per_node=2 --rdzv_backend=c10d --rdzv_endpoint=127.0.0.1:29501 \
    -m ltom.train_ltom --root /kaggle/input --det_cache /kaggle/working/ltom_cache/training \
    --num_modes 3 --epochs 20 --batch_size 32 --eval_every 1 --patience 6 \
    --save_dir /kaggle/working/ltom_ckpts --hf_upload

# 4. Evaluate Single-Frame Cached CenterPoint vs. LTOM (J=1 and J=3)
python -m ltom.eval_ltom \
    --root /kaggle/input --det_cache /kaggle/working/ltom_cache/training \
    --ckpts J1:/kaggle/working/ltom_ckpts/best_ltom_J1.pth \
            J3:/kaggle/working/ltom_ckpts/best_ltom_J3.pth \
    --out /kaggle/working/ltom_eval_report.json
```
