#!/usr/bin/env bash
# scripts/run_sweep.sh - Q3 compression sweep. Every run is logged to wandb
# (project cs6886w-a2-mobilenetv2) and saved to results/compression/<run>.json.
#
#   bash scripts/run_sweep.sh ptq   # 18 runs: W{8,6,5,4,3,2} x A{8,6,4}, post-training only (~15 min)
#   bash scripts/run_sweep.sh qat   # 10 runs: W{4,3,2} x A{8,4} (+ depthwise kept at 8 bits
#                                   #          for W3/W2), 10 QAT epochs each (~1.5 h)
#   bash scripts/run_sweep.sh all   # both
set -euo pipefail
cd "$(dirname "$0")/.."
MODE=${1:-all}
QAT_EPOCHS=${QAT_EPOCHS:-10}

if [[ $MODE == ptq || $MODE == all ]]; then
  for W in 8 6 5 4 3 2; do
    for A in 8 6 4; do
      python test.py --weight_quant_bits "$W" --activation_quant_bits "$A" \
        --qat_epochs 0 --wandb_group ptq_grid
    done
  done
fi

if [[ $MODE == qat || $MODE == all ]]; then
  for W in 4 3 2; do
    for A in 8 4; do
      DW_LIST="0"
      [[ $W -lt 4 ]] && DW_LIST="0 8"   # mixed precision: depthwise at 8 bits
      for DW in $DW_LIST; do
        python test.py --weight_quant_bits "$W" --activation_quant_bits "$A" \
          --dw_bits "$DW" --qat_epochs "$QAT_EPOCHS" --wandb_group qat_grid
      done
    done
  done
fi
