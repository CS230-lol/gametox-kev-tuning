#!/usr/bin/env bash
# One GameTox x Kev experiment on the GPU machine: fine-tune, then score the fine-tuned model and the untouched
# baseline on every split with raw logits. Run from anywhere; survives a dropped SSH session when started with setsid.
#
#   setsid nohup bash ~/kev_scripts/run_experiment.sh gametox-kev4b-v1 > ~/runs/gametox-kev4b-v1.log 2>&1 < /dev/null &
set -euo pipefail
NAME=${1:?usage: run_experiment.sh <name>}
RUN=~/runs/$NAME
DATA=~/kev_data
PY=~/kev/.venv/bin/python
cd ~/kev

stage() { echo "=== $(date '+%H:%M:%S') $*"; }

stage "train"
$PY ~/kev_scripts/launch_train.py --data_dir $DATA --out $RUN --epochs 1 --lr 2e-5 --batch 2 --accum 4 \
    --replay 2000 --eval_every_steps 250 --instance g6e.xlarge

stage "score fine-tuned model (calibration, development, test, train)"
$PY ~/kev_scripts/score_splits.py --run $RUN/checkpoint --data_dir $DATA --out $RUN/scores/finetuned \
    --splits calibration,development,test,train --write_temperature

stage "score baseline jaredpalmer/kev-4b (calibration, development, test)"
$PY ~/kev_scripts/score_splits.py --run jaredpalmer/kev-4b --data_dir $DATA --out $RUN/scores/baseline \
    --splits calibration,development,test

stage "done"
touch $RUN/DONE
