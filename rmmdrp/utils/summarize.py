"""跨随机种子结果汇总：挑选每个 seed 的最优 epoch 并制表。

用法::

    python -m rmmdrp.utils.summarize                # 默认读取 output_dir，按 val rmse 选最优
    python -m rmmdrp.utils.summarize --metric acc   # 按 val acc 选最优
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

# 越小越好的指标（其余指标越大越好）
LOWER_IS_BETTER = {"rmse", "mae"}

TEST_METRICS = ("test_rmse", "test_mae", "test_r2", "test_pcc", "test_acc")


def _collect(results_dir, select_metric):
    """从 results_seed_*.csv 中为每个 seed 挑选 val 集最优 epoch，取该 epoch 的 test 指标。"""
    files = sorted(glob.glob(os.path.join(results_dir, "results_seed_*.csv")))
    if not files:
        raise SystemExit(f"No results_seed_*.csv found in {results_dir}")

    rows = []
    for path in files:
        df = pd.read_csv(path)
        seed = int(df["seed"].iloc[0])
        val = df[df["dataset"] == "val"]

        best_idx = (val[select_metric].idxmin()
                    if select_metric in LOWER_IS_BETTER
                    else val[select_metric].idxmax())
        best_epoch = int(val.loc[best_idx, "epoch"])
        test = df[(df["dataset"] == "test") & (df["epoch"] == best_epoch)].iloc[0]

        rows.append({
            "seed": seed,
            "best_epoch": best_epoch,
            "val_rmse": val.loc[best_idx, "rmse"],
            "test_rmse": test["rmse"],
            "test_mae": test["mae"],
            "test_r2": test["r2"],
            "test_pcc": test["pcc"],
            "test_acc": test["acc"],
        })

    return pd.DataFrame(rows).sort_values("seed").reset_index(drop=True)


def summarize(results_dir="output_dir", select_metric="rmse"):
    """打印每个 seed 的最优 epoch 指标，以及跨 seed 的 mean ± std 统计表。"""
    table = _collect(results_dir, select_metric)

    print(f"=== Per-seed best epoch (selected by val {select_metric}) ===")
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    print("\n=== Mean ± Std across seeds (test set) ===")
    summary_rows = []
    for col in TEST_METRICS:
        vals = table[col].to_numpy()
        summary_rows.append({"metric": col, "mean": vals.mean(), "std": vals.std(ddof=1)})
    print(pd.DataFrame(summary_rows).to_string(index=False,
                                               float_format=lambda v: f"{v:.4f}"))
    return table


def main():
    parser = argparse.ArgumentParser(description="Summarize results across random seeds")
    parser.add_argument("--dir", default="output_dir", help="结果文件目录")
    parser.add_argument("--metric", default="rmse", choices=["rmse", "mae", "acc", "r2", "pcc"],
                        help="在 val 集上挑选最优 epoch 的指标（rmse/mae 取最小，其余取最大）")
    args = parser.parse_args()
    summarize(args.dir, args.metric)


if __name__ == "__main__":
    main()
