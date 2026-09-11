"""RMMDRP 训练入口。

用法::

    conda activate bandrp
    python main.py                 # 使用 config 中默认 seed
    python main.py --seed 42       # 以 tag 方式指定随机种子

输出:
    - log/train_<seed>.log                  训练日志
    - output_dir/results_seed_<seed>.csv    每 epoch 评估结果（含 seed 列）
    - output_dir/seed.txt                   本次运行使用的随机种子
    - output_dir/training_curves_seed_<seed>.png   训练曲线
    - output_dir/best_model_seed_<seed>.pth        本 seed 最优模型（覆盖保存）
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from rmmdrp.config import get_cfg_defaults
from rmmdrp.data.dataset import build_dataloaders
from rmmdrp.data.loader import load_data
from rmmdrp.models import RMMDRP
from rmmdrp.training.trainer import Trainer
from rmmdrp.utils.logging import setup_logger
from rmmdrp.utils.metrics import set_seed
from rmmdrp.utils.plotting import plot_results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RMMDRP training")
    parser.add_argument("--seed", type=int, default=None,
                        help="随机种子 tag；缺省使用 config 中的 model.seed")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_cfg_defaults()
    os.makedirs(cfg.path.savedir, exist_ok=True)
    seed = cfg.model.seed if args.seed is None else args.seed
    logger = setup_logger(os.path.join(os.getcwd(), "log"), filename=f"train_{seed}.log")
    set_seed(seed)

    # 在 results_csv 保存目录记录本次使用的 seed，便于跨 seed 统计
    seed_file = os.path.join(cfg.path.savedir, "seed.txt")
    with open(seed_file, "w", encoding="utf-8") as f:
        f.write(f"{seed}\n")
    logger.info("Seed %d saved to %s", seed, seed_file)

    # ---- 数据加载与划分
    drug_feature, mut_feature, exp_feature, meth_feature, pairs, cell_ids, drug_ids = load_data(cfg)
    logger.info("load %s drugs and %s cell lines. total %s pairs",
                len(drug_ids), len(cell_ids), len(pairs))

    train_loader, test_loader, val_loader = build_dataloaders(
        drug_feature, mut_feature, exp_feature, meth_feature, pairs, cell_ids, drug_ids,
        split_method=cfg.data.split_method, batch_size=cfg.data.batch_size)

    # ---- 模型与优化器
    device = torch.device(f"cuda:{cfg.model.cuda_id}" if torch.cuda.is_available() else "cpu")
    model = RMMDRP(cell_exp_dim=exp_feature.shape[-1],
                   cell_mut_dim=mut_feature.shape[-1],
                   cell_meth_dim=meth_feature.shape[-1],
                   out_dim=2 if cfg.model.task == "classification" else 1,
                   **cfg).to(device)

    optimizer = torch.optim.SGD(model.parameters(), lr=cfg.model.lr,
                                momentum=cfg.model.momentum,
                                weight_decay=cfg.model.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, cfg.model.lr_decay_step, cfg.model.lr_decay_ratio)
    trainer = Trainer(model, device, optimizer, scheduler, cfg.model.alpha, cfg.model.beta,
                      task=cfg.model.task)

    # ---- 训练循环
    best_acc = 0.0
    best_model_path = os.path.join(cfg.path.savedir, f"best_model_seed_{seed}.pth")
    results = []

    for epoch in tqdm(range(cfg.model.epoch), desc="Training"):
        epoch_loss, epoch_loss_kl = trainer.train_epoch(epoch, train_loader)
        train_metrics = trainer.evaluate(train_loader)
        test_metrics = trainer.evaluate(test_loader)
        val_metrics = trainer.evaluate(val_loader)

        results.append({"epoch": epoch, "dataset": "train", "seed": seed,
                        "loss": epoch_loss, "loss_kl": epoch_loss_kl, **train_metrics})
        results.append({"epoch": epoch, "dataset": "test", "seed": seed,
                        "loss": np.nan, "loss_kl": np.nan, **test_metrics})
        results.append({"epoch": epoch, "dataset": "val", "seed": seed,
                        "loss": np.nan, "loss_kl": np.nan, **val_metrics})

        # 仅保存性能最优的模型（覆盖存储）
        if test_metrics["acc"] > best_acc and epoch:
            best_acc = float(test_metrics["acc"])
            torch.save({"acc": best_acc, "epoch": epoch,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict()}, best_model_path)
            logger.info("Epoch %d: best model saved -> %s (test_acc=%.4f)",
                        epoch, best_model_path, best_acc)

        logger.info(
            "Epoch %d: train(rmse=%.4f r2=%.4f pcc=%.4f mae=%.4f) "
            "test(rmse=%.4f r2=%.4f pcc=%.4f mae=%.4f) "
            "val(rmse=%.4f r2=%.4f pcc=%.4f mae=%.4f)",
            epoch,
            train_metrics["rmse"], train_metrics["r2"], train_metrics["pcc"], train_metrics["mae"],
            test_metrics["rmse"], test_metrics["r2"], test_metrics["pcc"], test_metrics["mae"],
            val_metrics["rmse"], val_metrics["r2"], val_metrics["pcc"], val_metrics["mae"])

    # ---- 结果保存与绘图
    results_csv = os.path.join(cfg.path.savedir, f"results_seed_{seed}.csv")
    pd.DataFrame(results).to_csv(results_csv, index=False)
    plot_results(results_csv, cfg.path.savedir, filename=f"training_curves_seed_{seed}.png")
    logger.info("Results saved to %s", results_csv)
    logger.info("Training finished.")


if __name__ == "__main__":
    main()
