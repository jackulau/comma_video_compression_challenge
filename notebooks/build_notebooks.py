#!/usr/bin/env python
"""Generate the turnkey cloud-GPU training notebooks (valid .ipynb JSON) + README.

Emits:
  notebooks/kaggle_train.ipynb   — Kaggle T4 (best free quota: 30 GPU-hr/week, 12hr/session)
  notebooks/colab_train.ipynb    — Colab T4 (Drive-mounted ckpt to survive idle-disconnect)
  notebooks/README.md            — recipe, resume flow, CPU-axis caveat, submit steps

Design: clone UPSTREAM (commaai) for LFS data+models+eval harness, overlay OUR work/ from the
fork (forks don't carry LFS), train on CUDA via the resumable cloud_train.py, package, then
validate the archive on the CPU axis (the leaderboard scores CPU decode, not CUDA).
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
UPSTREAM = "https://github.com/commaai/comma_video_compression_challenge.git"
FORK = "https://github.com/jackulau/comma_video_compression_challenge.git"
FORK_BRANCH = "cloud-train"


def md(*lines):
    return {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in lines]}


def code(*lines):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": [l + "\n" for l in lines]}


NB_META = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
           "language_info": {"name": "python"}, "accelerator": "GPU"}


def kaggle_cells():
    return [
        md("# Original HNeRV — free cloud-GPU training (Kaggle T4)",
           "",
           "Trains **our own** HNeRV decoder (no reused archives) on a free T4, then packages a",
           "submission and validates it on the **CPU leaderboard axis**. Resumable across Kaggle's",
           "12hr session / 30hr-week limits — just re-run the **Train** cell if the session dies.",
           "",
           "**Setup:** Notebook → Settings → Accelerator = **GPU T4 x2** (uses 1), Internet = **On**."),
        md("## 1. Clone upstream (data + models + eval harness via Git-LFS)"),
        code("%cd /kaggle/working",
             "!rm -rf repo",
             f"!git clone --depth 1 {UPSTREAM} repo",
             "%cd /kaggle/working/repo",
             "!git lfs install && git lfs pull",
             "!du -sh videos/0.mkv && ls videos/"),
        md("## 2. Overlay our training code from the fork",
           "(Forks don't carry LFS, so data comes from upstream above; only `work/` comes from the fork.)"),
        code(f"!git clone --depth 1 -b {FORK_BRANCH} {FORK} /tmp/fork",
             "!cp -rf /tmp/fork/work /kaggle/working/repo/work",
             "!ls /kaggle/working/repo/work | head"),
        md("## 3. Install deps + confirm CUDA"),
        code("!pip install -q constriction brotli pyppmd av",
             "import torch",
             "print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU — set Accelerator=GPU')"),
        md("## 4. Train (resumable, Muon eval-aware)",
           "",
           "`cloud_train.py` runs in checkpointed chunks; a mid-run kill loses at most the current",
           "chunk's tail. **Re-run this cell** after a session dies — it resumes from the last checkpoint.",
           "`--batch 16` is T4-safe; raise to 24-32 on L4/A100, drop to 8 if you hit CUDA OOM."),
        code("%cd /kaggle/working/repo",
             "!python work/cloud_train.py --tag muon_cloud --target-steps 40000 \\",
             "    --chunk-steps 12000 --batch 16 --device cuda --max-hours 11"),
        md("## 5. Package the submission + validate on the CPU axis",
           "",
           "The leaderboard scores the **CPU** decode path, so we eval on CPU even though we trained on",
           "CUDA. (CPU eval is slow — a few minutes.) Try a couple weight bit-widths for the rate term."),
        code("%cd /kaggle/working/repo",
             "!python work/pack_submission.py --ckpt work/ckpt/muon_cloud.pt --name goal003_8b --bits-w 8 --bits-l 8",
             "!python work/pack_submission.py --ckpt work/ckpt/muon_cloud.pt --name goal003_6b --bits-w 6 --bits-l 8"),
        code("%cd /kaggle/working/repo",
             "!bash evaluate.sh --submission-dir submissions/goal003_8b --device cpu || true",
             "!echo '=== 8-bit report ==='; cat submissions/goal003_8b/report.txt"),
        code("%cd /kaggle/working/repo",
             "!bash evaluate.sh --submission-dir submissions/goal003_6b --device cpu || true",
             "!echo '=== 6-bit report ==='; cat submissions/goal003_6b/report.txt"),
        md("## 6. Download the submission",
           "Pick whichever bit-width scored lower. The zip has the full eval-ready dir (archive + inflate)."),
        code("%cd /kaggle/working/repo",
             "!cd submissions && zip -qr /kaggle/working/goal003_8b.zip goal003_8b && zip -qr /kaggle/working/goal003_6b.zip goal003_6b",
             "from IPython.display import FileLink",
             "display(FileLink('/kaggle/working/goal003_8b.zip'), FileLink('/kaggle/working/goal003_6b.zip'))",
             "print('also in the Output panel (right). Checkpoint persists in /kaggle/working/repo/work/ckpt across re-runs.')"),
        md("---",
           "### Resume / longer training",
           "- Session died mid-run? Re-run **cell 4** — it resumes from `work/ckpt/muon_cloud.pt`.",
           "- Want a lower score? Raise `--target-steps` (e.g. 80000) and re-run cell 4 across sessions.",
           "- Kaggle persists `/kaggle/working` between runs of the *same* notebook, so the checkpoint survives.",
           "",
           "### What you'll get (honest)",
           "T4 ~5-10x the M4. 40k Muon steps lands ~top-third of-your-own; push `--target-steps` for lower.",
           "Top-5 needs the full ~50 GPU-hr — spread over Kaggle's 30hr/week quota."),
    ]


def colab_cells():
    return [
        md("# Original HNeRV — free cloud-GPU training (Google Colab T4)",
           "",
           "Same as the Kaggle notebook but mounts **Google Drive** to persist the checkpoint across",
           "Colab's idle-disconnects (Colab's local disk is wiped on disconnect; Drive is not).",
           "",
           "**Setup:** Runtime → Change runtime type → **T4 GPU**."),
        md("## 1. Mount Drive (persists the checkpoint across disconnects)"),
        code("from google.colab import drive",
             "drive.mount('/content/drive')",
             "import os; os.makedirs('/content/drive/MyDrive/hnerv_ckpt', exist_ok=True)"),
        md("## 2. Clone upstream (data+models via LFS) + overlay fork work/"),
        code("%cd /content",
             "!rm -rf repo",
             f"!git clone --depth 1 {UPSTREAM} repo",
             "%cd /content/repo",
             "!git lfs install && git lfs pull",
             f"!git clone --depth 1 -b {FORK_BRANCH} {FORK} /tmp/fork && cp -rf /tmp/fork/work /content/repo/work",
             "# symlink ckpt dir to Drive so checkpoints survive disconnects",
             "!mkdir -p /content/repo/work && rm -rf /content/repo/work/ckpt && ln -s /content/drive/MyDrive/hnerv_ckpt /content/repo/work/ckpt",
             "!du -sh videos/0.mkv"),
        md("## 3. Install deps + confirm CUDA"),
        code("!pip install -q constriction brotli pyppmd av",
             "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO GPU')"),
        md("## 4. Train (resumable — checkpoint lives on Drive)",
           "Re-run after a disconnect; it resumes from Drive. `--max-hours 3` keeps under Colab-free limits."),
        code("%cd /content/repo",
             "!python work/cloud_train.py --tag muon_cloud --target-steps 40000 \\",
             "    --chunk-steps 8000 --batch 16 --device cuda --max-hours 3"),
        md("## 5. Package + CPU-axis eval + download"),
        code("%cd /content/repo",
             "!python work/pack_submission.py --ckpt work/ckpt/muon_cloud.pt --name goal003_8b --bits-w 8 --bits-l 8",
             "!bash evaluate.sh --submission-dir submissions/goal003_8b --device cpu || true",
             "!cat submissions/goal003_8b/report.txt"),
        code("%cd /content/repo",
             "!cd submissions && zip -qr /content/goal003_8b.zip goal003_8b",
             "from google.colab import files; files.download('/content/goal003_8b.zip')"),
    ]


def readme():
    return f"""# Cloud-GPU training notebooks

Turnkey free-GPU training for our **original** HNeRV submission. The M4 can't train it
(RAM-thrash), so run the *same* validated recipe (Muon eval-aware, `work/train_eval_aware.py`
+ `work/muon.py`) on a free T4.

## Which notebook
- **`kaggle_train.ipynb`** — best free quota (T4, 30 GPU-hr/week, 12hr/session). Recommended.
- **`colab_train.ipynb`** — Colab T4; mounts Drive so the checkpoint survives idle-disconnects.

## How it works
1. Clone **upstream** `commaai/...` for the LFS data + eval models + `evaluate.sh`
   (forks don't carry LFS objects, so data must come from upstream).
2. Overlay **our** `work/` from the fork branch `{FORK_BRANCH}` (trainer, Muon, codec, resume driver).
3. Train on CUDA via `work/cloud_train.py` — **resumable**: checkpoints every chunk, re-run to
   continue after a session kill (`--target-steps` cumulative, `--max-hours` wall-clock budget).
4. `work/pack_submission.py` assembles a complete eval-ready dir (archive.zip + inflate + runtime).
5. **Validate on the CPU axis**: `bash evaluate.sh --submission-dir <dir> --device cpu`.
   The leaderboard scores the **CPU** decode path (CPU 0.192 vs CUDA-T4 0.226 for #1) — so train
   on CUDA but always score the final archive on CPU.

## Recipe (T4)
```
python work/cloud_train.py --tag muon_cloud --target-steps 40000 \\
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
"""


def main():
    (HERE / "kaggle_train.ipynb").write_text(json.dumps(
        {"cells": kaggle_cells(), "metadata": NB_META, "nbformat": 4, "nbformat_minor": 5}, indent=1))
    (HERE / "colab_train.ipynb").write_text(json.dumps(
        {"cells": colab_cells(), "metadata": NB_META, "nbformat": 4, "nbformat_minor": 5}, indent=1))
    (HERE / "README.md").write_text(readme())
    print("wrote kaggle_train.ipynb, colab_train.ipynb, README.md")


if __name__ == "__main__":
    main()
