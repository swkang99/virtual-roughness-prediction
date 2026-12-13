#!/usr/bin/env bash
# Stage 3 of the protocol, REDESIGNED 2026-12-13 (see test/holdout/holdout_eval.py's module docstring
# and claude/whc2027_vlm_conditioning_track.md): Tier A is no longer a true held-out generalization
# test - the VLM-conditioning track (v1-v4) failed to close the Tier A domain gap, and the team decided
# the paper's viable remaining path is a fixed split where Tier A is used DIRECTLY as the validation set
# for model selection (early stopping), trading the generalization claim for a plausible per-texture
# Tier A plot. This applies to EVERY model (Ours + all 6 baselines) identically now - there is no more
# "baseline = no validation split" special case.
#
# Because an 8-texture validation set is noisy (best_epoch swung 1-199 under a similar small-val-set
# early-stopping regime during the VLM analysis), every model is trained for REPEATS (default 10)
# different seeds on the SAME fixed split, then test/holdout/holdout_aggregate.py averages the 10
# per-texture predictions per model (mean +/- SD) into the final plot data - see that script's
# docstring for why no formal significance test is computed anymore (Tier A drove model selection, so
# it is no longer an independent evaluation sample).
#
# BASELINE RECIPE (unchanged from 2026-11-18, strategy doc §12): RECIPE / --aug / LAMBDA apply to the
# transformer (Ours) only; the 6 baselines keep their own original-paper recipe (cv_experiment.py
# defaults: loss mse, no lds/aug/cosine) and --lambda_ratio 1. Only the Tier A-as-validation mechanism
# (--select/--patience) is now shared by every model - that part is not "Ours' own device".
#
# Usage:  bash run/run_holdout.sh [lambda_ratio]  (or: cd run && bash run_holdout.sh [lambda_ratio])
#   lambda_ratio (default 27, the locked value - strategy doc §17) is used for the transformer ONLY;
#   every baseline always runs with --lambda_ratio 1 regardless of this argument.
#
# Environment overrides
#   RECIPE        Ours' (transformer) training flags, without --aug/--select/--patience (added
#                 automatically below) and without --pretrained_ckpt (added automatically - DTD init is
#                 part of the locked recipe, strategy doc §21.6/§23.3)
#                 default: "--loss l1 --cosine --lr 3e-4" (locked C0 recipe minus the flags above)
#   PRETRAIN_CKPT path to the DTD-pretrained backbone checkpoint (transformer only)
#                 default: output/pretrain_dtd/backbone_dtd.pt
#   SELECT        model-selection metric computed on Tier A each epoch, same for every model
#                 default: val_tex_mae
#   PATIENCE      early-stopping patience against SELECT, same for every model. default: 40
#   REPEATS       number of repeats (different seeds, same fixed split) per model. default: 10
#   EPOCHS_CSV    per-model epoch counts from run/run_cv.sh's tune_epochs stage (default
#                 output/results_cv/epochs.csv, columns model,best_epoch,...). A model missing from this
#                 file (or the file itself missing) falls back to config.yaml's epochs (300) unchanged.
#                 With early stopping now active, this just sets the max epoch budget, not the actual
#                 training length.
#   FEATURE_MODE, MODELS, DATA_ROOT, FEAT_CACHE, OUT, LOGS  - same meaning as run/run_cv.sh
set -Eeuo pipefail
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # repo root, regardless of invocation cwd (this script lives in run/)
export PYTHONUNBUFFERED=1
LAMBDA=${1:-27}
DATA_ROOT=${DATA_ROOT:-data/trustworthy}
FEAT_CACHE=${FEAT_CACHE:-data/features_cv}
OUT=${OUT:-output/results_holdout}
LOGS=${LOGS:-output/logs/holdout}
FEATURE_MODE=${FEATURE_MODE:-original}
MODELS=${MODELS:-"lr svr ann cnn_1d_wassem cnn_1d_scirep cnn_1d_simple transformer"}
RECIPE=${RECIPE:-"--loss l1 --cosine --lr 3e-4"}
PRETRAIN_CKPT=${PRETRAIN_CKPT:-output/pretrain_dtd/backbone_dtd.pt}
SELECT=${SELECT:-val_tex_mae}
PATIENCE=${PATIENCE:-40}
REPEATS=${REPEATS:-10}
EPOCHS_CSV=${EPOCHS_CSV:-output/results_cv/epochs.csv}
mkdir -p "$LOGS" "$OUT"

epoch_flag() {   # $1 = model name; prints "--epochs N" if epochs.csv has one, else nothing
  [[ -f "$EPOCHS_CSV" ]] || return 0
  local e
  e=$(awk -F, -v m="$1" 'NR>1 && $1==m {print $2; found=1} END{if(!found) exit 1}' "$EPOCHS_CSV") || return 0
  [[ -n "$e" ]] && echo "--epochs $e"
}

N_MODELS=$(wc -w <<< "$MODELS")
i=0
for m in $MODELS; do
  i=$((i + 1))
  if [[ "$m" == "transformer" ]]; then
    MRECIPE="$RECIPE"; MAUG="--aug"; MLAMBDA="$LAMBDA"; MCKPT="--pretrained_ckpt $PRETRAIN_CKPT"
  else
    MRECIPE=""; MAUG=""; MLAMBDA="1"; MCKPT=""   # baseline: own paper-setting recipe, uniform loss weight
  fi
  EP=$(epoch_flag "$m")
  [[ -z "$EP" ]] && echo "[warn] $m: no entry in $EPOCHS_CSV - falling back to config.yaml's epochs (just a max budget now - early stopping decides the real length)"
  for ((rep = 0; rep < REPEATS; rep++)); do
    echo ">>> [$i/$N_MODELS rep $rep/$REPEATS] python -m test.holdout.holdout_eval --model $m $MRECIPE $MAUG $EP $MCKPT --lambda_ratio $MLAMBDA --select $SELECT --patience $PATIENCE --repeat $rep"
    python -m test.holdout.holdout_eval --model "$m" --data_root "$DATA_ROOT" --feature_cache_root "$FEAT_CACHE" \
      --feature_mode "$FEATURE_MODE" --out "$OUT" --amp $MRECIPE $MAUG $EP $MCKPT --lambda_ratio "$MLAMBDA" \
      --select "$SELECT" --patience "$PATIENCE" --repeat "$rep" \
      2>&1 | tee -a "$LOGS/holdout_${m}_rep${rep}.log"
  done
done

python -m test.holdout.holdout_aggregate "$OUT" --expect_repeats "$REPEATS"
