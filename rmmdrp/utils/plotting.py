"""训练曲线绘图。"""
import os

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


def plot_results(csv_path, save_dir, filename="training_curves.png"):
    """读取评估结果 csv，绘制损失与准确率曲线。

    Args:
        csv_path: results csv 路径（列：epoch, dataset, loss, loss_kl, acc）。
        save_dir: 图片保存目录。
        filename: 输出图片文件名。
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
    out_path = os.path.join(save_dir, filename)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
