"""Turn GameTox into Kev training records for binary toxicity (toxic vs non-toxic).

GameTox classes 1-5 (insults/flaming, other offensive, hate/harassment, threats, extremism) become toxic;
class 0 is non-toxic. Each record asks one `noul` (yes/no) question about one chat message.

Outputs in --out (default GameTox/kev_data/):
  train.jsonl        GameTox train, one record per distinct message (see "Train" below)
  calibration.jsonl  half of GameTox val: Kev fits the probability temperature on it
  development.jsonl  other half of GameTox val: Kev scores the baseline and fine-tuned model on it
  test.jsonl         all of GameTox test, every row in original order (for the final macro-F1)
  <name>_index.csv   line number -> GameTox index for each file above
  summary.json       counts and what was removed

Train: exact duplicate messages are written once ("gg" appears 2,674 times). Messages that differ only in case or
spacing share one label, the majority vote over all their rows; ties are dropped.
Val: every row is kept. It is split in half by message, so identical messages never land in both halves, and
stratified so both halves have the same toxic share.

    python GameTox/prepare_kev.py
    python GameTox/prepare_kev.py --data_dir GameTox/Data --out GameTox/kev_data --kev_dir kev

Standard library only. Records are checked with Kev's own validator (kev/skills/kev-finetune/scripts/split_data.py).
"""
import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent

# The question exactly as it will be asked at prediction time. Keep it identical for training and serving.
QUESTION = {
    "type": "noul",
    "instructions": "Is this World of Tanks in-game chat message toxic?",
    "criteria": {
        "true": "Toxic: insults or flaming, other offensive language, hate or harassment, threats, or extremism",
        "false": "Non-toxic: normal, neutral or positive game communication",
    },
}
QID = "toxic"
CLASSES = {0: "non-toxic", 1: "insults and flaming", 2: "other offensive", 3: "hate and harassment",
           4: "threats", 5: "extremism"}


def read_split(data_dir, split):
    """[(index, message, class)] in file order, joined from <split>_index_text.csv and <split>_index_label.csv."""
    def rows(name):
        with (data_dir / split / f"{split}_index_{name}.csv").open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    texts, labels = rows("text"), rows("label")
    label_of = {r["index"]: r["label"] for r in labels}
    assert len(label_of) == len(labels) == len(texts), f"{split}: text and label files differ in length or repeat an index"
    out = []
    for r in texts:
        cls = float(label_of[r["index"]])
        assert cls.is_integer() and int(cls) in CLASSES, f"{split}: unexpected label {label_of[r['index']]!r}"
        out.append((r["index"], r["message"], int(cls)))
    return out


def normalized(message):
    """Same key Kev's split_data.py uses: case-folded, whitespace collapsed."""
    return " ".join(message.casefold().split())


def record(message, toxic):
    return {"state": message, "questions": {QID: {**QUESTION, "label": toxic}}}


def build_train(rows):
    """One record per distinct message; label = majority vote over its normalized group; ties dropped."""
    votes = defaultdict(Counter)
    for _, msg, cls in rows:
        votes[normalized(msg)][cls > 0] += 1
    label_of, ties = {}, 0
    for key, c in votes.items():
        if c[True] == c[False]: ties += 1
        else: label_of[key] = c[True] > c[False]
    out, seen = [], set()
    for idx, msg, _ in rows:
        key = normalized(msg)
        if msg in seen or key not in label_of: continue
        seen.add(msg)
        out.append((idx, msg, label_of[key]))
    stats = {"rows": len(rows), "records": len(out), "exact_duplicates_dropped": len(rows) - len(set(m for _, m, _ in rows)),
             "conflicting_messages": sum(len(c) > 1 for c in votes.values()), "tied_messages_dropped": ties}
    return out, stats


def split_val(rows, seed):
    """Split rows in half by normalized message, stratified by the group's majority label."""
    groups = defaultdict(list)
    for row in rows:
        groups[normalized(row[1])].append(row)
    buckets = {True: [], False: []}
    for key, members in groups.items():
        buckets[sum(cls > 0 for _, _, cls in members) * 2 > len(members)].append(key)
    rng = random.Random(seed)
    halves = {"calibration": set(), "development": set()}
    for keys in buckets.values():
        keys.sort()   # deterministic before shuffling
        rng.shuffle(keys)
        # Largest groups first, each to the half that currently has fewer rows, so the halves come out equal in size.
        size = {"calibration": 0, "development": 0}
        for key in sorted(keys, key=lambda k: -len(groups[k])):
            half = min(size, key=size.get)
            halves[half].add(key); size[half] += len(groups[key])
    return {name: [r for r in rows if normalized(r[1]) in keys] for name, keys in halves.items()}


def write(out_dir, name, items, check_record):
    """items: [(gametox index, message, toxic bool)]. Writes <name>.jsonl and <name>_index.csv; returns counts."""
    with (out_dir / f"{name}.jsonl").open("w", encoding="utf-8", newline="\n") as f, \
         (out_dir / f"{name}_index.csv").open("w", encoding="utf-8", newline="") as g:
        w = csv.writer(g); w.writerow(["line", "index", "toxic"])
        for line, (idx, msg, toxic) in enumerate(items, 1):
            rec = record(msg, toxic)
            problems = check_record(rec)
            assert not problems, f"{name} line {line} (index {idx}): {problems}"
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            w.writerow([line, idx, int(toxic)])
    n_toxic = sum(t for _, _, t in items)
    print(f"{name:12s} {len(items):6d} records  toxic {n_toxic:5d} ({n_toxic / len(items):.1%})  -> {out_dir / (name + '.jsonl')}")
    return {"records": len(items), "toxic": n_toxic, "non_toxic": len(items) - n_toxic}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data_dir", type=Path, default=HERE / "Data")
    ap.add_argument("--out", type=Path, default=HERE / "kev_data")
    ap.add_argument("--kev_dir", type=Path, default=HERE.parent / "kev", help="local clone of jaredpalmer/kev, for its record validator")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    sys.path.insert(0, str(a.kev_dir / "skills" / "kev-finetune" / "scripts"))
    from split_data import check_record

    splits = {s: read_split(a.data_dir, s) for s in ("train", "val", "test")}
    for s, rows in splits.items():
        print(f"GameTox {s}: {len(rows)} rows, classes {dict(sorted(Counter(c for _, _, c in rows).items()))}")

    train, train_stats = build_train(splits["train"])
    val = split_val(splits["val"], a.seed)
    files = {"train": train,
             "calibration": [(i, m, c > 0) for i, m, c in val["calibration"]],
             "development": [(i, m, c > 0) for i, m, c in val["development"]],
             "test": [(i, m, c > 0) for i, m, c in splits["test"]]}

    a.out.mkdir(parents=True, exist_ok=True)
    print()
    summary = {"question": {QID: QUESTION}, "toxic_classes": {k: v for k, v in CLASSES.items() if k},
               "seed": a.seed, "train_dedupe": train_stats, "files": {}}
    for name, items in files.items():
        summary["files"][name] = write(a.out, name, items, check_record)
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    t = train_stats
    print(f"\ntrain: {t['rows']} rows -> {t['records']} records ({t['exact_duplicates_dropped']} exact duplicates, "
          f"{t['conflicting_messages']} messages with conflicting labels resolved by majority, {t['tied_messages_dropped']} ties dropped)")
    shared = {normalized(m) for _, m, _ in files["calibration"]} & {normalized(m) for _, m, _ in files["development"]}
    assert not shared, f"{len(shared)} messages appear in both calibration and development"
    print(f"summary -> {a.out / 'summary.json'}")


if __name__ == "__main__":
    main()
