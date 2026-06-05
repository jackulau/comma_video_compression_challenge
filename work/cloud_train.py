#!/usr/bin/env python
"""Resumable cloud training driver — survives Kaggle/Colab session kills.

Free cloud GPUs time out (Kaggle ~12hr/session, 30hr/week; Colab idle-disconnect).
A long HNeRV run must checkpoint and resume across sessions. This driver:

  1. Looks for the latest checkpoint for --tag (work/ckpt/<tag>.pt + a progress sidecar).
  2. Resumes from it (--init) or starts fresh, tracking CUMULATIVE steps toward --target-steps.
  3. Runs the eval-aware Muon trainer in chunks of --chunk-steps, re-checkpointing after each,
     until either --target-steps is reached or the --max-hours wall-clock budget is spent.
  4. Each chunk's own --save-every means a mid-chunk kill still leaves a usable checkpoint
     (next session resumes from it; at worst one chunk's tail is repeated).

Run it again after a session dies — it picks up where it left off (0 re-work past the last
checkpoint). LR note: each chunk runs its own cosine (sawtooth across chunks) — fine for
HNeRV overfit; prefer a single large --chunk-steps when the session length allows it.

  python work/cloud_train.py --tag muon_cloud --target-steps 40000 --chunk-steps 12000 \
    --batch 32 --device cuda --max-hours 11

Final packaging + the CPU-axis eval (the leaderboard scores CPU, not CUDA) happen in the
notebook after this returns — train on CUDA, validate the archive on CPU.
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent          # work/
CKPT = HERE / "ckpt"


def latest_ckpt(tag):
    p = CKPT / f"{tag}.pt"
    return p if p.exists() else None


def progress_path(tag):
    return CKPT / f"{tag}_progress.json"


def load_progress(tag):
    p = progress_path(tag)
    if p.exists():
        return json.loads(p.read_text())
    return {"steps_done": 0}


def save_progress(tag, steps_done, target):
    progress_path(tag).write_text(json.dumps({"steps_done": steps_done, "target": target}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="muon_cloud")
    ap.add_argument("--target-steps", type=int, default=40000, help="cumulative steps across all sessions")
    ap.add_argument("--chunk-steps", type=int, default=12000, help="steps per chunk (re-checkpoint between)")
    ap.add_argument("--max-hours", type=float, default=11.0, help="wall-clock budget this invocation")
    ap.add_argument("--batch", type=int, default=32, help="T4 16GB fits ~32; drop if OOM")
    ap.add_argument("--warmup", type=int, default=300, help="recon warmup (fresh start only)")
    ap.add_argument("--muon-lr", type=float, default=0.02)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--save-every", type=int, default=1500)
    ap.add_argument("--dry-run", action="store_true", help="print the resume/fresh decision and exit")
    args = ap.parse_args()

    CKPT.mkdir(parents=True, exist_ok=True)
    prog = load_progress(args.tag)
    steps_done = prog.get("steps_done", 0)
    ckpt = latest_ckpt(args.tag)
    resuming = ckpt is not None and steps_done > 0
    remaining = max(0, args.target_steps - steps_done)

    decision = "RESUME" if resuming else "FRESH"
    print(f"[cloud_train] {decision}: tag={args.tag} steps_done={steps_done}/{args.target_steps} "
          f"remaining={remaining} init={ckpt if resuming else '(none)'} "
          f"chunk={args.chunk_steps} max_hours={args.max_hours}", flush=True)
    if args.dry_run:
        return
    if remaining == 0:
        print(f"[cloud_train] target reached ({steps_done} steps) — nothing to do. "
              f"checkpoint: {ckpt}", flush=True)
        return

    t0 = time.time()
    while steps_done < args.target_steps and (time.time() - t0) / 3600.0 < args.max_hours:
        chunk = min(args.chunk_steps, args.target_steps - steps_done)
        init = latest_ckpt(args.tag)
        is_resume = init is not None and steps_done > 0
        cmd = [sys.executable, "-u", str(HERE / "train_eval_aware.py"),
               "--steps", str(chunk), "--batch", str(args.batch), "--bf16",
               "--muon", "--muon-lr", str(args.muon_lr),
               "--warmup", str(0 if is_resume else args.warmup),
               "--save-every", str(args.save_every), "--tag", args.tag,
               "--device", args.device]
        if is_resume:
            cmd += ["--init", str(init)]
        print(f"[cloud_train] chunk: +{chunk} steps ({steps_done}->{steps_done + chunk}) "
              f"{'resume' if is_resume else 'fresh'}", flush=True)
        r = subprocess.run(cmd)
        if r.returncode != 0:
            print(f"[cloud_train] trainer exited {r.returncode} — checkpoint preserved at "
                  f"{latest_ckpt(args.tag)}; re-run to resume.", flush=True)
            sys.exit(r.returncode)
        steps_done += chunk
        save_progress(args.tag, steps_done, args.target_steps)
        print(f"[cloud_train] checkpoint saved: {steps_done}/{args.target_steps} steps", flush=True)

    elapsed = (time.time() - t0) / 3600.0
    if steps_done >= args.target_steps:
        print(f"[cloud_train] DONE: {steps_done} steps in {elapsed:.2f}h. ckpt={latest_ckpt(args.tag)}", flush=True)
    else:
        print(f"[cloud_train] budget hit ({elapsed:.2f}h, {steps_done}/{args.target_steps}). "
              f"Re-run to continue from checkpoint.", flush=True)


if __name__ == "__main__":
    main()
