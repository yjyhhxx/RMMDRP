#!/usr/bin/env bash
# ============================================================
# RMMDRP 多随机种子训练脚本
# 用法:
#   bash run.sh                  # 使用默认种子列表
#   SEEDS="42 7 123" bash run.sh # 通过环境变量覆盖种子列表
# 训练结束后自动汇总每个 seed 的最优 epoch，并打印统计表
# ============================================================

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