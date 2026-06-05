# Cloud-GPU training notebooks

Turnkey free-GPU training for our **original** HNeRV submission. The M4 can't train it
(RAM-thrash), so run the *same* validated recipe (Muon eval-aware, `work/train_eval_aware.py`
+ `work/muon.py`) on a free T4.

## Which notebook
- **`kaggle_train.ipynb`** — best free quota (T4, 30 GPU-hr/week, 12hr/session). Recommended.
- **`colab_train.ipynb`** — Colab T4; mounts Drive so the checkpoint survives idle-disconnects.

## How it works
1. Clone **upstream** `commaai/...` for the LFS data + eval models + `evaluate.sh`
   (forks don't carry LFS objects, so data must come from upstream).
2. Overlay **our** `work/` from the fork branch `cloud-train` (trainer, Muon, codec, resume driver).
3. Train on CUDA via `work/cloud_train.py` — **resumable**: checkpoints every chunk, re-run to
   continue after a session kill (`--target-steps` cumulative, `--max-hours` wall-clock budget).
4. `work/pack_submission.py` assembles a complete eval-ready dir (archive.zip + inflate + runtime).
5. **Validate on the CPU axis**: `bash evaluate.sh --submission-dir <dir> --device cpu`.
   The leaderboard scores the **CPU** decode path (CPU 0.192 vs CUDA-T4 0.226 for #1) — so train
   on CUDA but always score the final archive on CPU.

## Recipe (T4)
```
python work/cloud_train.py --tag muon_cloud --target-steps 40000 \
    --chunk-steps 12000 --batch 16 --device cuda --max-hours 11
```
- `--batch 16` is T4-safe (16GB). Raise to 24-32 on L4/A100; drop to 8 on CUDA OOM.
- Muon (orthogonalized momentum) converges HNeRV far faster than Adam — validated: recon
  110->38 in 16 steps locally.
- Lower score = more steps: bump `--target-steps` (80000+) and re-run across sessions.

## Submit
Download the lower-scoring `goal003_*.zip`, unzip, and submit that dir (it has `archive.zip`
+ `inflate.sh` + runtime) per the challenge's submission process. Confirm with the user before
opening any public PR to the comma upstream.

## Honest expectations
T4 ~5-10x the M4. 40k Muon steps → ~top-third of-your-own. Top-5 of-your-own needs ~50 GPU-hr
(the full convergence) — feasible over ~2 weeks of Kaggle's 30hr/week quota.
