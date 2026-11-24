# Kev × GameTox: binary toxicity fine-tune

Fine-tunes [Kev](https://github.com/jaredpalmer/kev)-4B on GameTox (Naseem et al., NAACL 2025) World of Tanks chat
(classes 1-5 merged as toxic) and compares it with the released `jaredpalmer/kev-4b`. CS230 project, GameTox part.

| What | Where |
| --- | --- |
| Code, data prep, logs, predictions, metrics | this repo |
| Fine-tuned model (calibrated, T = 1.52) | [CS230-lol/kev-4b-gametox-toxicity](https://huggingface.co/CS230-lol/kev-4b-gametox-toxicity) (private) |

## Results (GameTox test, 5,375 messages, threshold 0.5, calibrated)

| | accuracy | macro-F1 | toxic F1 | brier | ece |
| --- | --- | --- | --- | --- | --- |
| jaredpalmer/kev-4b | 0.859 | 0.785 | 0.660 | 0.122 | 0.078 |
| kev-4b-gametox-toxicity | **0.928** | **0.883** | **0.810** | **0.056** | **0.019** |

Full tables: [runs/gametox-kev4b-v1/analysis/report.md](runs/gametox-kev4b-v1/analysis/report.md); loss curves:
[runs/gametox-kev4b-v1/loss_curves.png](runs/gametox-kev4b-v1/loss_curves.png).

## Layout

- `prepare_kev.py`: GameTox CSVs (`raw_data/`) to Kev records (`kev_data/`): de-duplicated train, val split in half
  into calibration / development, test kept whole.
- `kev_patches/`: patch to `kev/train.py` (per-step train loss and periodic validation loss) and the kev commit it applies to.
- `kev_scripts/`: `launch_train.py` (logs every hyperparameter), `run_experiment.sh` (train, then score fine-tuned and
  baseline), `score_splits.py` (raw logits + temperature fit), `analyze.py` (metrics and report), `plot_losses.py`,
  `dashboard.py` (live training page).
- `runs/gametox-kev4b-v1/`: hyperparameters, training and validation loss, kev's scores per split, per-message
  prediction CSVs and metrics. Weights are on Hugging Face, not in git.

## Use the model

Log in with `hf auth login` (CS230-lol member), then with the kev repo at the commit in `kev_patches/KEV_COMMIT`:

```bash
python kev_scripts/score_splits.py --run CS230-lol/kev-4b-gametox-toxicity --data_dir kev_data --out scores --splits test
```
