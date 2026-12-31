#!/usr/bin/env bash

# DIVER-1-1s (Tiny), full finetuning, with the learning rate and weight decay given in the paper's appendix.
BASE_MODEL_DIR="/your/path/to/save/modelstate"

subjects=(1 2 3 4 5 6 7 8)
seed_list=(41 42 43)

for seed in "${seed_list[@]}"; do
  for s in "${subjects[@]}"; do
  echo "=== Mayo subject ${s} ==="
  python finetune_main.py \
      --seed $seed \
      --cuda 0 \
      --batch_size 32 \
      --lr 1.19e-03 \
      --weight_decay 6.18e-01 \
      --downstream_dataset mayo \
      --datasets_dir /your/path/to/preprocessed/mayo \
      --model_dir "${BASE_MODEL_DIR}/mayo_sub_${s}/seed_${seed}" \
      --foundation_dir ./weights/ieeg_1s_pretrained_weights.pt \
      --width 256 \
      --depth 12 \
      --patch_size 500 \
      --mayo_patchsize 500 \
      --num_workers 8 \
      --label_smoothing 0.1 \
      --ft_config flatten_linear \
      --early_stop_criteria val_auroc \
      --early_stop_patience 10 \
      --mup_weights True \
      --ft_mup False \
      --use_amp True \
      --deepspeed_pth_format True \
      --frozen False \
      --mayo_subject "${s}" \
      --mayo_eval_name "overlaps_traintestchange" \
      --mayo_split paper \
      --mayo_model_type DIVER
  done
done