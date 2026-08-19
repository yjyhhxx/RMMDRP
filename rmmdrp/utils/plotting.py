"""训练曲线绘图。"""
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


def plot_results(csv_path, save_dir):
    """读取评估结果 csv，绘制损失与准确率曲线。

    Args:
        csv_path: results.csv 路径（列：epoch, dataset, loss, loss_kl, acc）。
        save_dir: 图片保存目录。
    Returns:
        输出图片路径。
    """
    df = pd.read_csv(csv_path)
    os.makedirs(save_dir, exist_ok=True)

    train = df[df["dataset"] == "train"]
    test = df[df["dataset"] == "test"]
    val = df[df["dataset"] == "val"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(train["epoch"], train["loss"], label="train loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training Loss")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(train["epoch"], train["acc"], label="train acc")
    axes[1].plot(test["epoch"], test["acc"], label="test acc")
    axes[1].plot(val["epoch"], val["acc"], label="val acc")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy")
    axes[1].legend()
    axes[1].grid(True)

    fig.tight_layout()
    out_path = os.path.join(save_dir, "training_curves.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_cv_val_rmse(history_csv, save_dir):
    """绘制五折交叉验证各折的验证 RMSE 曲线。

    Args:
        history_csv: cv_history.csv 路径（列：fold, epoch, train_loss, val_rmse）。
        save_dir: 图片保存目录。
    Returns:
        输出图片路径。
    """
    df = pd.read_csv(history_csv)
    os.makedirs(save_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    for fold, group in df.groupby("fold"):
        ax.plot(group["epoch"], group["val_rmse"], label=f"fold {int(fold) + 1}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation RMSE")
    ax.set_title("5-Fold Cross-Validation: Validation RMSE")
    ax.legend()
    ax.grid(True)

    fig.tight_layout()
    out_path = os.path.join(save_dir, "cv_val_rmse.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
