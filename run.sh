#!/usr/bin/env bash
# ============================================================
# RMMDRP 多随机种子训练 + 汇总 + TCGA 外部评估脚本
# 用法:
#   bash run.sh                     # 默认种子列表，评估自动选择 GPU（config cuda_id）
#   SEEDS="42 7 123" bash run.sh    # 通过环境变量覆盖种子列表
#   CUDA_DEVICE="cuda:1" bash run.sh  # 指定 TCGA 评估使用的设备
# ============================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

source /opt/conda/etc/profile.d/conda.sh
conda activate bandrp

SEED_LIST="${SEEDS:-42 67 114 514 1919}"

for seed in $SEED_LIST; do
    echo "============================================================"
    echo "== Running main.py with seed tag: ${seed}"
    echo "============================================================"
    python main.py --seed "${seed}"
done

echo "============================================================"
echo "== Summarizing best epoch per seed (aggregated statistics)"
echo "============================================================"
python -m rmmdrp.utils.summarize

echo "============================================================"
echo "== TCGA external evaluation (ROC / PR curves)"
echo "============================================================"
if [ -n "${CUDA_DEVICE:-}" ]; then
    python evaluate_tcga.py --seeds $SEED_LIST --cuda "$CUDA_DEVICE"
else
    python evaluate_tcga.py --seeds $SEED_LIST
fi