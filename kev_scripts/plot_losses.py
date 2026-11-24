"""Plot Kev training and validation loss from train_loss.jsonl / val_loss.jsonl (written by the patched kev.train).

    uv run --no-project --with matplotlib python GameTox/kev_scripts/plot_losses.py GameTox/runs/gametox-kev4b-v1/live            # writes loss_curves.png there
    uv run --no-project --with matplotlib python GameTox/kev_scripts/plot_losses.py GameTox/runs/gametox-kev4b-v1/live --watch    # live window, redrawn every 60 s

Training loss is noisy per step (8 messages), so it is drawn faintly with a moving average on top.
"""
import argparse
import json
from pathlib import Path

import matplotlib


def read_jsonl(path):
    if not path.exists(): return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try: rows.append(json.loads(line))
        except json.JSONDecodeError: pass   # a line still being copied
    return rows


def moving_average(values, window):
    out, total, buf = [], 0.0, []
    for v in values:
        buf.append(v); total += v
        if len(buf) > window: total -= buf.pop(0)
        out.append(total / len(buf))
    return out


def draw(fig, run_dir, window):
    train, val = read_jsonl(run_dir / "train_loss.jsonl"), read_jsonl(run_dir / "val_loss.jsonl")
    fig.clf()
    ax_loss, ax_acc = fig.subplots(1, 2)
    if train:
        steps = [r["step"] for r in train]
        ax_loss.plot(steps, [r["loss"] for r in train], color="tab:blue", alpha=0.15, linewidth=0.8)
        ax_loss.plot(steps, moving_average([r["loss"] for r in train], window), color="tab:blue", label=f"train, all records ({window}-step avg)")
        g = [(r["step"], r["loss_gametox"]) for r in train if r.get("loss_gametox") is not None]
        if g: ax_loss.plot([s for s, _ in g], moving_average([v for _, v in g], window), color="tab:green", label=f"train, GameTox only ({window}-step avg)")
    if val:
        ax_loss.plot([r["step"] for r in val], [r["loss"] for r in val], "o-", color="tab:red", label="validation (development.jsonl)")
        ax_acc.plot([r["step"] for r in val], [r["accuracy"] for r in val], "o-", color="tab:red")
    last = f"step {train[-1]['step']}, epoch {train[-1]['epoch']:.3f}" if train else "no steps yet"
    ax_loss.set(title=f"Loss ({last})", xlabel="optimizer step", ylabel="cross-entropy"); ax_loss.legend(fontsize=8); ax_loss.grid(alpha=0.3)
    ax_acc.set(title="Validation accuracy (threshold 0.5, raw)", xlabel="optimizer step", ylabel="accuracy"); ax_acc.grid(alpha=0.3)
    fig.suptitle(run_dir.parent.name if run_dir.name == "live" else run_dir.name)
    fig.tight_layout()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir", type=Path, help="folder holding train_loss.jsonl and val_loss.jsonl")
    ap.add_argument("--watch", action="store_true", help="keep a window open and redraw every --every seconds")
    ap.add_argument("--every", type=int, default=60)
    ap.add_argument("--window", type=int, default=50, help="moving-average window in steps")
    a = ap.parse_args()
    if not a.watch: matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(12, 4.5))
    if a.watch:
        plt.ion()
        while plt.fignum_exists(fig.number):
            draw(fig, a.run_dir, a.window); fig.canvas.draw_idle(); plt.pause(a.every)
    else:
        draw(fig, a.run_dir, a.window)
        out = a.run_dir / "loss_curves.png"; fig.savefig(out, dpi=130); print(f"wrote {out}")


if __name__ == "__main__":
    main()
