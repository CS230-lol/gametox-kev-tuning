"""Metrics and report for a finished GameTox x Kev run, computed locally from the raw logits (no GPU needed).

Reads <run>/scores/<model>/<split>/rows.json (kev.benchmark rows with raw logits) and calibration_fit.json for the
fine-tuned model and the baseline, plus GameTox/kev_data/<split>_index.csv to map rows back to GameTox indices.
Writes into <run>/analysis/:
  predictions/<model>_<split>.csv   one row per message: GameTox index, text, label, logits, raw and calibrated p(toxic)
  metrics.json                      accuracy, precision, recall, F1 (toxic / non-toxic), macro-F1, NLL, Brier, ECE,
                                    ROC-AUC and average precision, per model x split x {raw, calibrated} x threshold
  reliability.json                  10-bin reliability diagram data (calibrated) per model x split
  report.md                         the tables, with loss curves from train_loss.jsonl / val_loss.jsonl

    python3 GameTox/kev_scripts/analyze.py GameTox/runs/gametox-kev4b-v1

The decision threshold is 0.5, and also the one that maximizes macro-F1 on development (calibrated), applied unchanged
to test. Standard library only.
"""
import argparse
import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = ("finetuned", "baseline")


def p_toxic(logits, keys, temperature):
    """Probability of "true" (toxic) from the raw [false, true] logits at a temperature."""
    z = {k: v / temperature for k, v in zip(keys, logits)}
    m = max(z.values())
    return math.exp(z["true"] - m) / sum(math.exp(v - m) for v in z.values())


def load_rows(path, index_csv, data_jsonl):
    """[(gametox index, message, label 0/1, logit_false, logit_true)] in file order."""
    rows = json.loads(path.read_text())
    with index_csv.open(newline="") as f: index = {int(r["line"]): r["index"] for r in csv.DictReader(f)}
    texts = [json.loads(l)["state"] for l in data_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]
    out = []
    for r in rows:
        n = int(r["id"].split("/")[-1])   # kev.data.load_records: id = custom/<0-based line>
        lg = dict(zip(r["keys"], r["logits"]))
        label = r["keys"][r["label"]] == "true"
        out.append((index[n + 1], texts[n], int(label), lg["false"], lg["true"]))
    return out


def roc_auc(y, s):
    pairs = sorted(zip(s, y))
    ranks, i = [0.0] * len(pairs), 0
    while i < len(pairs):   # average ranks over ties
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]: j += 1
        for k in range(i, j + 1): ranks[k] = (i + j) / 2 + 1
        i = j + 1
    pos = sum(y); neg = len(y) - pos
    if not pos or not neg: return None
    return (sum(r for r, (_, label) in zip(ranks, pairs) if label) - pos * (pos + 1) / 2) / (pos * neg)


def average_precision(y, s):
    order = sorted(range(len(y)), key=lambda i: -s[i])
    tp = 0; total = sum(y); ap = 0.0
    for rank, i in enumerate(order, 1):
        if y[i]: tp += 1; ap += tp / rank
    return ap / total if total else None


def ece(y, p, bins=10):
    """Expected calibration error of the predicted class's confidence, plus the reliability bins (by p(toxic))."""
    conf = [max(q, 1 - q) for q in p]; correct = [int((q >= 0.5) == bool(t)) for q, t in zip(p, y)]
    total, err = len(y), 0.0
    for b in range(bins):
        idx = [i for i, c in enumerate(conf) if (0.5 + b * 0.5 / bins) <= c < (0.5 + (b + 1) * 0.5 / bins) or (b == bins - 1 and c == 1.0)]
        if idx: err += len(idx) / total * abs(sum(conf[i] for i in idx) / len(idx) - sum(correct[i] for i in idx) / len(idx))
    reliability = []
    for b in range(bins):
        idx = [i for i, q in enumerate(p) if b / bins <= q < (b + 1) / bins or (b == bins - 1 and q == 1.0)]
        reliability.append({"bin": [b / bins, (b + 1) / bins], "n": len(idx),
                            "mean_p_toxic": sum(p[i] for i in idx) / len(idx) if idx else None,
                            "frac_toxic": sum(y[i] for i in idx) / len(idx) if idx else None})
    return err, reliability


def metrics(y, p, threshold):
    pred = [int(q >= threshold) for q in p]
    tp = sum(1 for a, b in zip(y, pred) if a and b); fp = sum(1 for a, b in zip(y, pred) if not a and b)
    fn = sum(1 for a, b in zip(y, pred) if a and not b); tn = len(y) - tp - fp - fn
    f1 = lambda tp_, fp_, fn_: 2 * tp_ / (2 * tp_ + fp_ + fn_) if tp_ else 0.0
    eps = 1e-12
    return {"n": len(y), "threshold": threshold, "accuracy": (tp + tn) / len(y),
            "precision_toxic": tp / (tp + fp) if tp + fp else 0.0, "recall_toxic": tp / (tp + fn) if tp + fn else 0.0,
            "f1_toxic": f1(tp, fp, fn), "f1_non_toxic": f1(tn, fn, fp), "macro_f1": (f1(tp, fp, fn) + f1(tn, fn, fp)) / 2,
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "nll": -sum(math.log(max(q if t else 1 - q, eps)) for q, t in zip(p, y)) / len(y),
            "brier": sum((q - t) ** 2 for q, t in zip(p, y)) / len(y),
            "ece": ece(y, p)[0], "roc_auc": roc_auc(y, p), "average_precision": average_precision(y, p)}


def best_threshold(y, p):
    """Threshold maximizing macro-F1 (grid 0.05..0.95)."""
    return max((round(0.05 + 0.01 * i, 2) for i in range(91)), key=lambda t: metrics(y, p, t)["macro_f1"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("--kev_data", type=Path, default=HERE.parent / "kev_data")
    a = ap.parse_args()
    out = a.run / "analysis"; (out / "predictions").mkdir(parents=True, exist_ok=True)

    results, reliability, thresholds, temps = {}, {}, {}, {}
    for model in MODELS:
        base = a.run / "scores" / model
        if not base.exists(): continue
        temps[model] = json.loads((base / "calibration_fit.json").read_text())["temperature"]
        data = {}
        for split_dir in sorted(p for p in base.iterdir() if (p / "rows.json").exists()):
            split = split_dir.name
            data[split] = load_rows(split_dir / "rows.json", a.kev_data / f"{split}_index.csv", a.kev_data / f"{split}.jsonl")
        if "development" in data:
            y = [r[2] for r in data["development"]]
            thresholds[model] = best_threshold(y, [p_toxic([r[3], r[4]], ["false", "true"], temps[model]) for r in data["development"]])
        for split, rows in data.items():
            y = [r[2] for r in rows]
            p_raw = [p_toxic([r[3], r[4]], ["false", "true"], 1.0) for r in rows]
            p_cal = [p_toxic([r[3], r[4]], ["false", "true"], temps[model]) for r in rows]
            with (out / "predictions" / f"{model}_{split}.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f); w.writerow(["index", "message", "label_toxic", "logit_false", "logit_true", "p_toxic_raw", "p_toxic_calibrated", "pred_0.5"])
                for r, pr, pc in zip(rows, p_raw, p_cal): w.writerow([r[0], r[1], r[2], r[3], r[4], round(pr, 6), round(pc, 6), int(pc >= 0.5)])
            block = {"raw@0.5": metrics(y, p_raw, 0.5), "calibrated@0.5": metrics(y, p_cal, 0.5)}
            if model in thresholds: block[f"calibrated@dev_tuned({thresholds[model]})"] = metrics(y, p_cal, thresholds[model])
            results.setdefault(model, {})[split] = block
            reliability.setdefault(model, {})[split] = ece(y, p_cal)[1]

    summary = {"temperature": temps, "dev_tuned_threshold": thresholds, "results": results}
    (out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "reliability.json").write_text(json.dumps(reliability, indent=2) + "\n")

    keys = ["accuracy", "precision_toxic", "recall_toxic", "f1_toxic", "macro_f1", "nll", "brier", "ece", "roc_auc"]
    lines = [f"# {a.run.name}: results", "", f"Temperatures: {json.dumps({k: round(v, 3) for k, v in temps.items()})}. "
             f"Dev-tuned thresholds (max macro-F1 on development): {json.dumps(thresholds)}.", ""]
    for split in ("test", "development", "calibration", "train"):
        rows = [(model, setting, m) for model in MODELS for setting, m in results.get(model, {}).get(split, {}).items()]
        if not rows: continue
        lines += [f"## {split} ({rows[0][2]['n']} messages)", "", "| model | setting | " + " | ".join(keys) + " |", "|" + "---|" * (len(keys) + 2)]
        lines += [f"| {model} | {setting} | " + " | ".join(f"{m[k]:.4f}" if m[k] is not None else "-" for k in keys) + " |" for model, setting, m in rows]
        lines.append("")
    hyper = a.run / "hyperparameters.json"
    if hyper.exists():
        h = json.loads(hyper.read_text())
        lines += ["## Run", "", f"- init: {h['init_from']}; training: {json.dumps(h['training'])}",
                  f"- wall time: {h.get('train_wall_seconds')} s; environment: {json.dumps(h['environment'])}", ""]
    if (a.run / "loss_curves.png").exists(): lines += ["![loss curves](../loss_curves.png)", ""]
    (out / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
