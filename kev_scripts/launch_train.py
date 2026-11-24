"""Start one Kev fine-tune on GameTox and log every hyperparameter it uses (run on the GPU machine, from the kev repo).

The architecture flags come from the --init_from checkpoint, as kev's own kev-finetune Modal app builds them
(skills/kev-finetune/scripts/kev_modal.py::run_train); the training knobs are this experiment's. Writes
<out>/hyperparameters.json, then runs kev.train with <out>/checkpoint as its output directory.

    uv run python ../GameTox/kev_scripts/launch_train.py --data_dir ~/kev_data --out ~/runs/gametox-kev4b-v1
    uv run python ../GameTox/kev_scripts/launch_train.py ... --max_steps 30 --eval_data ~/kev_data/dev_small.jsonl   # smoke test
"""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

SUITE = "evals/v7/decision-v7"   # the public recipe the released checkpoints trained on: the replay source


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data_dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--init_from", default="jaredpalmer/kev-4b")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--replay", type=int, default=2000)
    ap.add_argument("--p_none_pair", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval_data", type=Path, default=None, help="default: <data_dir>/development.jsonl")
    ap.add_argument("--eval_every_steps", type=int, default=250)
    ap.add_argument("--max_steps", type=int, default=0, help="0 = the whole epoch (smoke tests set it)")
    ap.add_argument("--instance", default="", help="recorded in hyperparameters.json")
    a = ap.parse_args()

    import torch
    from kev.checkpoint import Checkpoint

    init = Checkpoint(a.init_from)
    meta, init_args = init.meta, init.meta.extra["args"]
    eval_data = a.eval_data or a.data_dir / "development.jsonl"
    run = a.out / "checkpoint"
    a.out.mkdir(parents=True, exist_ok=False)

    cmd = [sys.executable, "-m", "kev.train", "--data", a.data_dir / "train.jsonl", "--init_from", a.init_from, "--out", run,
           "--device", "cuda", "--dtype", "bf16", "--checkpointing", 1,
           "--base", meta.base, "--lora", meta.lora, "--head_dim", meta.head_dim, "--lora_targets", init_args["lora_targets"],
           "--option_isolation", int(meta.option_isolation), "--special_embeddings", int(meta.special_embeddings),
           "--weights_dtype", meta.weights_dtype,
           "--epochs", a.epochs, "--lr", a.lr, "--batch", a.batch, "--accum", a.accum, "--weight_decay", a.weight_decay,
           "--seed", a.seed, "--p_none_pair", a.p_none_pair,
           "--eval_data", eval_data, "--eval_every_steps", a.eval_every_steps]
    if meta.base_revision: cmd += ["--base_revision", meta.base_revision]
    if a.replay: cmd += ["--suite", SUITE, "--replay", a.replay]
    if a.max_steps: cmd += ["--max_steps", a.max_steps]
    cmd = [str(c) for c in cmd]

    from importlib.metadata import PackageNotFoundError, version
    def pkg(name):
        try: return version(name)
        except PackageNotFoundError: return None
    kev_commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    kev_diff = subprocess.run(["git", "diff", "--stat"], capture_output=True, text=True).stdout.strip()
    hyper = {
        "experiment": a.out.name, "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "init_from": a.init_from, "init_resolved": str(init.path),
        "architecture (fixed by init_from)": {"base": meta.base, "base_revision": meta.base_revision, "lora_rank": meta.lora,
                                              "lora_targets": init_args["lora_targets"], "head_dim": meta.head_dim,
                                              "option_isolation": meta.option_isolation, "special_embeddings": meta.special_embeddings,
                                              "weights_dtype": meta.weights_dtype, "init_temperature": meta.temperature},
        "training": {"epochs": a.epochs, "lr": a.lr, "head_lr": a.lr, "batch": a.batch, "accum": a.accum, "effective_batch": a.batch * a.accum,
                     "weight_decay": a.weight_decay, "optimizer": "AdamW", "lr_schedule": "OneCycleLR (10% warmup, cosine decay)",
                     "grad_clip_norm": 1.0, "dtype": "bf16 autocast", "gradient_checkpointing": True, "seed": a.seed,
                     "replay_records": a.replay, "replay_suite": SUITE if a.replay else None, "p_none_pair": a.p_none_pair,
                     "loss": "cross-entropy (no focal, smoothing or Brier term)", "max_steps": a.max_steps or None},
        "init_checkpoint_own_args": {k: init_args.get(k) for k in ("lr", "batch", "accum", "epochs", "checkpointing", "p_none_pair")},
        "validation": {"data": str(eval_data), "every_steps": a.eval_every_steps, "also": "before the first and after the last step"},
        "data": {name: {"path": str(a.data_dir / f"{name}.jsonl"), "records": sum(1 for _ in (a.data_dir / f"{name}.jsonl").open()),
                        "sha256": sha256(a.data_dir / f"{name}.jsonl")}
                 for name in ("train", "calibration", "development", "test") if (a.data_dir / f"{name}.jsonl").exists()},
        "environment": {"kev_commit": kev_commit, "kev_local_changes": kev_diff, "python": platform.python_version(),
                        "torch": torch.__version__, "transformers": pkg("transformers"), "peft": pkg("peft"),
                        "flash-linear-attention": pkg("flash-linear-attention"), "triton": pkg("triton"), "causal-conv1d": pkg("causal-conv1d"),
                        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                        "instance": a.instance},
        "command": " ".join(cmd),
    }
    (a.out / "hyperparameters.json").write_text(json.dumps(hyper, indent=2) + "\n")
    print(json.dumps(hyper, indent=2), flush=True)

    started = time.time()
    with (a.out / "train.log").open("w") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    hyper["finished"] = time.strftime("%Y-%m-%d %H:%M:%S %Z"); hyper["train_wall_seconds"] = round(time.time() - started, 1)
    hyper["exit_code"] = proc.returncode
    (a.out / "hyperparameters.json").write_text(json.dumps(hyper, indent=2) + "\n")
    # kev.train writes its logs next to the checkpoint; keep them at the top of the run directory too
    for name in ("train_loss.jsonl", "val_loss.jsonl", "training_config.json", "training_metrics.json"):
        if (run / name).exists(): (a.out / name).write_bytes((run / name).read_bytes())
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
