"""Score a Kev checkpoint on the GameTox splits with raw logits, fit the temperature, and write calibrated reports
(run on the GPU machine, from the kev repo). Mirrors kev's kev-finetune recipe (kev_modal.py::score): a raw predictor
(temperature 1.0), the temperature fitted on calibration.jsonl by min NLL (kev.metrics.fit_temperature, micro).

For each split, <out>/<split>/ gets kev.benchmark's predictions.jsonl, rows.json (with raw logits) and report.json
(raw), plus report_calibrated.json. <out>/calibration_fit.json holds the temperature and the NLL before and after.

    uv run python ../GameTox/kev_scripts/score_splits.py --run ~/runs/x/checkpoint --data_dir ~/kev_data --out ~/runs/x/scores/finetuned --write_temperature
    uv run python ../GameTox/kev_scripts/score_splits.py --run jaredpalmer/kev-4b --data_dir ~/kev_data --out ~/runs/x/scores/baseline --splits calibration,development,test
"""
import argparse
import json
import math
import time
from pathlib import Path


def nll(rows, temperature):
    """Mean negative log-likelihood of the labels at a temperature, from the raw logits."""
    total = 0.0
    for r in rows:
        z = [v / temperature for v in r["logits"]]
        m = max(z); log_norm = m + math.log(sum(math.exp(v - m) for v in z))
        total += log_norm - z[r["label"]]
    return total / len(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run", required=True, help="checkpoint directory or Hub id")
    ap.add_argument("--data_dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits", default="calibration,development,test,train", help="calibration must be first: it fits the temperature")
    ap.add_argument("--write_temperature", action="store_true", help="store the fitted temperature in the checkpoint, so it serves calibrated")
    a = ap.parse_args()

    from kev.benchmark import evaluate_records, summarize
    from kev.checkpoint import LoadOptions, read_meta, write_meta
    from kev.data import load_records
    from kev.metrics import fit_temperature
    from kev.predictors import LocalPredictor
    from kev.suite import write_json

    splits = a.splits.split(",")
    assert splits[0] == "calibration", "--splits must start with calibration"
    predictor = LocalPredictor(a.run, "cuda", LoadOptions(temperature=1.0))   # raw logits
    a.out.mkdir(parents=True, exist_ok=True)
    temperature, summary = None, {"run": a.run, "splits": {}}
    for split in splits:
        records = load_records(a.data_dir / f"{split}.jsonl")
        started = time.time()
        report, rows = evaluate_records(records, predictor, a.out / split)
        seconds = round(time.time() - started, 1)
        if split == "calibration":
            temperature = fit_temperature(rows, aggregation="micro")
            write_json(a.out / "calibration_fit.json", {"temperature": temperature, "method": "min NLL over raw logits, micro (kev.metrics.fit_temperature)",
                                                        "records": len(rows), "nll_raw": nll(rows, 1.0), "nll_calibrated": nll(rows, temperature)})
            print(f"temperature {temperature:.3f}: calibration NLL {nll(rows, 1.0):.4f} -> {nll(rows, temperature):.4f}", flush=True)
        calibrated = summarize(rows, temperature)
        write_json(a.out / split / "report_calibrated.json", calibrated)
        summary["splits"][split] = {"records": len(rows), "seconds": seconds, "raw": report["clean"], "calibrated": calibrated["calibrated_clean"]}
        print(f"{split}: {len(rows)} records in {seconds}s; raw acc {report['clean'].get('acc')}, calibrated {calibrated['calibrated_clean'].get('acc')}", flush=True)
    summary["temperature"] = temperature
    write_json(a.out / "summary.json", summary)
    if a.write_temperature:
        m = read_meta(a.run); m.temperature = temperature
        m.extra["temperature_fit"] = {"rows": "calibration.jsonl", "n": summary["splits"]["calibration"]["records"],
                                      "method": "min NLL, micro, kev.metrics.fit_temperature", "value": temperature}
        write_meta(a.run, m)
        print(f"wrote temperature {temperature:.3f} into {a.run}", flush=True)


if __name__ == "__main__":
    main()
