#!/usr/bin/env bash
# ============================================================
# RMMDRP 全功能冒烟测试
# 用法: conda activate bandrp && bash run_tests.sh
# 内容:
#   1. 包导入冒烟测试（config / data / models / training / utils）
#   2. 回归五折交叉验证快速测试（--task regression --folds 2 --epochs 2）
#   3. 二分类快速测试（--task classification --epochs 2）
#   4. 输出产物与结果抽查
# 说明: 仅检查文件是否生成，不删除任何已有结果，非破坏性。
# ============================================================
set -e
cd "$(dirname "$0")"

# 激活 conda 环境（如已激活可跳过）
if [ -f /opt/conda/etc/profile.d/conda.sh ]; then
    source /opt/conda/etc/profile.d/conda.sh
fi
conda activate bandrp

PASS=0
FAIL=0

check_file() {
    if [ -f "$1" ]; then
        echo "[PASS] $1"
        PASS=$((PASS + 1))
    else
        echo "[FAIL] $1 (missing)"
        FAIL=$((FAIL + 1))
    fi
}

echo "==================== 1. 包导入冒烟测试 ===================="
python - <<'EOF'
import rmmdrp
from rmmdrp.config import get_cfg_defaults
from rmmdrp.data import load_data, build_dataloaders, build_fold_loaders, prepare_data
from rmmdrp.models import RMMDRP, BANLayer
from rmmdrp.training import Trainer
from rmmdrp.utils import setup_logger, set_seed, plot_results
from rmmdrp.utils.plotting import plot_cv_val_rmse
from rmmdrp.utils.metrics import regression_metrics
print("imports ok, rmmdrp version:", rmmdrp.__version__)
cfg = get_cfg_defaults()
print("cfg ok: task=%s epoch=%s folds=%s batch_size=%s" % (
    cfg.model.task, cfg.model.epoch, cfg.cv.n_folds, cfg.data.batch_size))
EOF

echo "==================== 2. 回归五折 CV（快速） ===================="
python main.py --task regression --folds 2 --epochs 2
check_file output_dir/cv_results.csv
check_file output_dir/cv_history.csv
check_file output_dir/cv_val_rmse.png
check_file output_dir/best_model_fold0.pth
check_file output_dir/best_model_fold1.pth

echo "==================== 3. 二分类（快速） ===================="
python main.py --task classification --epochs 2
check_file output_dir/results.csv
check_file output_dir/training_curves.png
check_file output_dir/best_model.pth
check_file log/train.log

echo "==================== 4. 结果抽查 ===================="
echo "--- cv_results.csv ---"
cat output_dir/cv_results.csv
echo "--- results.csv (前 4 行) ---"
head -4 output_dir/results.csv

echo
echo "==================== 测试完成: PASS=$PASS FAIL=$FAIL ===================="
if [ "$FAIL" -ne 0 ]; then
    exit 1
fi
