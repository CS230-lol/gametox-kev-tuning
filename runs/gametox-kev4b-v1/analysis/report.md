# gametox-kev4b-v1: results

Temperatures: {"finetuned": 1.516, "baseline": 1.464}. Dev-tuned thresholds (max macro-F1 on development): {"finetuned": 0.66, "baseline": 0.74}.

## test (5375 messages)

| model | setting | accuracy | precision_toxic | recall_toxic | f1_toxic | macro_f1 | nll | brier | ece | roc_auc |
|---|---|---|---|---|---|---|---|---|---|---|
| finetuned | raw@0.5 | 0.9284 | 0.8192 | 0.8008 | 0.8099 | 0.8829 | 0.2187 | 0.0598 | 0.0407 | 0.9593 |
| finetuned | calibrated@0.5 | 0.9284 | 0.8192 | 0.8008 | 0.8099 | 0.8829 | 0.1968 | 0.0563 | 0.0192 | 0.9593 |
| finetuned | calibrated@dev_tuned(0.66) | 0.9289 | 0.8489 | 0.7627 | 0.8035 | 0.8801 | 0.1968 | 0.0563 | 0.0192 | 0.9593 |
| baseline | raw@0.5 | 0.8586 | 0.6091 | 0.7197 | 0.6598 | 0.7853 | 0.4129 | 0.1163 | 0.0562 | 0.8765 |
| baseline | calibrated@0.5 | 0.8586 | 0.6091 | 0.7197 | 0.6598 | 0.7853 | 0.4078 | 0.1221 | 0.0780 | 0.8765 |
| baseline | calibrated@dev_tuned(0.74) | 0.8895 | 0.7661 | 0.6045 | 0.6758 | 0.8046 | 0.4078 | 0.1221 | 0.0780 | 0.8765 |

## development (2683 messages)

| model | setting | accuracy | precision_toxic | recall_toxic | f1_toxic | macro_f1 | nll | brier | ece | roc_auc |
|---|---|---|---|---|---|---|---|---|---|---|
| finetuned | raw@0.5 | 0.9258 | 0.7985 | 0.8157 | 0.8070 | 0.8805 | 0.2290 | 0.0620 | 0.0438 | 0.9544 |
| finetuned | calibrated@0.5 | 0.9258 | 0.7985 | 0.8157 | 0.8070 | 0.8805 | 0.2034 | 0.0583 | 0.0213 | 0.9544 |
| finetuned | calibrated@dev_tuned(0.66) | 0.9292 | 0.8252 | 0.7961 | 0.8104 | 0.8834 | 0.2034 | 0.0583 | 0.0213 | 0.9544 |
| baseline | raw@0.5 | 0.8535 | 0.5907 | 0.7471 | 0.6597 | 0.7832 | 0.4424 | 0.1205 | 0.0568 | 0.8789 |
| baseline | calibrated@0.5 | 0.8535 | 0.5907 | 0.7471 | 0.6597 | 0.7832 | 0.4216 | 0.1247 | 0.0763 | 0.8789 |
| baseline | calibrated@dev_tuned(0.74) | 0.8949 | 0.7556 | 0.6608 | 0.7050 | 0.8205 | 0.4216 | 0.1247 | 0.0763 | 0.8789 |

## calibration (2684 messages)

| model | setting | accuracy | precision_toxic | recall_toxic | f1_toxic | macro_f1 | nll | brier | ece | roc_auc |
|---|---|---|---|---|---|---|---|---|---|---|
| finetuned | raw@0.5 | 0.9232 | 0.8044 | 0.7854 | 0.7948 | 0.8738 | 0.2372 | 0.0639 | 0.0448 | 0.9514 |
| finetuned | calibrated@0.5 | 0.9232 | 0.8044 | 0.7854 | 0.7948 | 0.8738 | 0.2088 | 0.0600 | 0.0153 | 0.9514 |
| finetuned | calibrated@dev_tuned(0.66) | 0.9214 | 0.8249 | 0.7421 | 0.7813 | 0.8667 | 0.2088 | 0.0600 | 0.0153 | 0.9514 |
| baseline | raw@0.5 | 0.8450 | 0.5737 | 0.7047 | 0.6325 | 0.7672 | 0.4631 | 0.1272 | 0.0716 | 0.8509 |
| baseline | calibrated@0.5 | 0.8450 | 0.5737 | 0.7047 | 0.6325 | 0.7672 | 0.4432 | 0.1320 | 0.0769 | 0.8509 |
| baseline | calibrated@dev_tuned(0.74) | 0.8782 | 0.7202 | 0.5827 | 0.6442 | 0.7853 | 0.4432 | 0.1320 | 0.0769 | 0.8509 |

## train (28100 messages)

| model | setting | accuracy | precision_toxic | recall_toxic | f1_toxic | macro_f1 | nll | brier | ece | roc_auc |
|---|---|---|---|---|---|---|---|---|---|---|
| finetuned | raw@0.5 | 0.9269 | 0.8664 | 0.8251 | 0.8452 | 0.8987 | 0.2169 | 0.0600 | 0.0330 | 0.9629 |
| finetuned | calibrated@0.5 | 0.9269 | 0.8664 | 0.8251 | 0.8452 | 0.8987 | 0.2074 | 0.0579 | 0.0203 | 0.9629 |
| finetuned | calibrated@dev_tuned(0.66) | 0.9235 | 0.8848 | 0.7861 | 0.8325 | 0.8915 | 0.2074 | 0.0579 | 0.0203 | 0.9629 |

## Run

- init: jaredpalmer/kev-4b; training: {"epochs": 1, "lr": 2e-05, "head_lr": 2e-05, "batch": 2, "accum": 4, "effective_batch": 8, "weight_decay": 0.01, "optimizer": "AdamW", "lr_schedule": "OneCycleLR (10% warmup, cosine decay)", "grad_clip_norm": 1.0, "dtype": "bf16 autocast", "gradient_checkpointing": true, "seed": 0, "replay_records": 2000, "replay_suite": "evals/v7/decision-v7", "p_none_pair": 0.25, "loss": "cross-entropy (no focal, smoothing or Brier term)", "max_steps": null}
- wall time: 7442.6 s; environment: {"kev_commit": "2074cc44256200bb37540103fa4572901faa10f3", "kev_local_changes": "kev/train.py | 56 ++++++++++++++++++++++++++++++++++++++++++++++++++++++--\n 1 file changed, 54 insertions(+), 2 deletions(-)", "python": "3.13.18", "torch": "2.8.0+cu128", "transformers": "5.17.0", "peft": "0.21.0", "flash-linear-attention": "0.5.2", "triton": "3.7.1", "causal-conv1d": "1.7.0", "gpu": "NVIDIA L40S", "instance": "g6e.xlarge"}

![loss curves](../loss_curves.png)
