"""RMMDRP 训练入口。

用法::

    # 回归（稿件结果）：五折交叉验证，指标 RMSE / MAE / R² / PCC（mean ± std）
    python main.py --task regression --folds 5

    # 分类（敏感/耐药）：单次运行，随机划分 train/test/val
    python main.py --task classification

输出见 README。
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold
from tqdm import tqdm

from rmmdrp.config import get_cfg_defaults
from rmmdrp.data.dataset import build_dataloaders, build_fold_loaders, prepare_data
from rmmdrp.data.loader import load_data
from rmmdrp.models import RMMDRP
from rmmdrp.training.trainer import Trainer
from rmmdrp.utils.logging import setup_logger
from rmmdrp.utils.metrics import set_seed
from rmmdrp.utils.plotting import plot_cv_val_rmse, plot_results

REGRESSION_METRICS = ("rmse", "mae", "r2", "pcc")


def parse_args():
    parser = argparse.ArgumentParser(description="RMMDRP 药物响应预测")
    parser.add_argument("--task", type=str, default="regression",
                        choices=["regression", "classification"],
                        help="训练任务：regression（回归，默认）/ classification（二分类）")
    parser.add_argument("--folds", type=int, default=None,
                        help="交叉验证折数（仅回归任务使用，默认取配置值）")
    parser.add_argument("--epochs", type=int, default=None,
                        help="覆盖配置中的 epoch 数（便于快速测试）")
    return parser.parse_args()


def get_device(cfg):
    return torch.device(f"cuda:{cfg.model.cuda_id}" if torch.cuda.is_available() else "cpu")


def build_model(cfg, exp_dim, mut_dim, meth_dim, device):
    out_dim = 2 if cfg.model.task == "classification" else 1
    return RMMDRP(cell_exp_dim=exp_dim, cell_mut_dim=mut_dim, cell_meth_dim=meth_dim,
                  out_dim=out_dim, **cfg).to(device)


def build_optimizer_scheduler(cfg, model):
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg.model.lr,
                                momentum=cfg.model.momentum,
                                weight_decay=cfg.model.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, cfg.model.lr_decay_step, cfg.model.lr_decay_ratio)
    return optimizer, scheduler


def run_classification(cfg, logger, file_logger, data):
    """二分类单次运行：随机划分 train/test/val，按准确率择优保存模型。"""
    drug_feature, mut_feature, exp_feature, meth_feature, pairs, cell_ids, drug_ids = data
    train_loader, test_loader, val_loader = build_dataloaders(
        drug_feature, mut_feature, exp_feature, meth_feature, pairs, cell_ids, drug_ids,
        split_method=cfg.data.split_method, batch_size=cfg.data.batch_size,
        label_dtype=torch.long)

    device = get_device(cfg)
    model = build_model(cfg, exp_feature.shape[-1], mut_feature.shape[-1],
                        meth_feature.shape[-1], device)
    optimizer, scheduler = build_optimizer_scheduler(cfg, model)
    trainer = Trainer(model, device, optimizer, scheduler,
                      cfg.model.alpha, cfg.model.beta, task="classification")

    best_acc = 0.0
    best_model_path = os.path.join(cfg.path.savedir, "best_model.pth")
    results = []

    for epoch in tqdm(range(cfg.model.epoch), desc="Training"):
        epoch_loss, epoch_loss_kl = trainer.train_epoch(epoch, train_loader)
        train_acc = trainer.evaluate(train_loader)["acc"]
        test_acc = trainer.evaluate(test_loader)["acc"]
        val_acc = trainer.evaluate(val_loader)["acc"]

        results.append({"epoch": epoch, "dataset": "train", "loss": epoch_loss,
                        "loss_kl": epoch_loss_kl, "acc": train_acc})
        results.append({"epoch": epoch, "dataset": "test", "loss": np.nan,
                        "loss_kl": np.nan, "acc": test_acc})
        results.append({"epoch": epoch, "dataset": "val", "loss": np.nan,
                        "loss_kl": np.nan, "acc": val_acc})

        # 仅保存性能最优的模型（覆盖存储）
        if test_acc > best_acc and epoch:
            best_acc = float(test_acc)
            torch.save({"acc": best_acc, "epoch": epoch,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict()}, best_model_path)
            file_logger.info("Epoch %d: best model saved -> %s (test_acc=%.4f)",
                             epoch, best_model_path, best_acc)

        file_logger.info("Epoch %d: train_loss=%.4f train_kl=%.4f train_acc=%.4f test_acc=%.4f val_acc=%.4f best_acc=%.4f",
                         epoch, epoch_loss, epoch_loss_kl, train_acc, test_acc, val_acc, best_acc)

    results_csv = os.path.join(cfg.path.savedir, "results.csv")
    pd.DataFrame(results).to_csv(results_csv, index=False)
    plot_results(results_csv, cfg.path.savedir)
    logger.info("Results saved to %s", results_csv)


def run_regression_cv(cfg, logger, file_logger, data, n_folds):
    """回归五折交叉验证：指标 RMSE / MAE / R² / PCC，汇总为 mean ± std。"""
    drug_feature, mut_feature, exp_feature, meth_feature, pairs, cell_ids, drug_ids = data
    prepared = prepare_data(drug_feature, mut_feature, exp_feature, meth_feature,
                            pairs, cell_ids, drug_ids)
    device = get_device(cfg)
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=cfg.model.seed)

    fold_metrics = []
    history_rows = []
    os.makedirs(cfg.path.savedir, exist_ok=True)

    for fold, (train_idx, val_idx) in enumerate(kf.split(prepared.all_pairs)):
        train_loader, val_loader = build_fold_loaders(
            prepared, train_idx, val_idx,
            batch_size=cfg.data.batch_size, label_dtype=torch.float32)

        model = build_model(cfg, exp_feature.shape[-1], mut_feature.shape[-1],
                            meth_feature.shape[-1], device)
        optimizer, scheduler = build_optimizer_scheduler(cfg, model)
        trainer = Trainer(model, device, optimizer, scheduler,
                          cfg.model.alpha, cfg.model.beta, task="regression")

        best_rmse = float("inf")
        best_metrics = {m: float("nan") for m in REGRESSION_METRICS}
        best_model_path = os.path.join(cfg.path.savedir, f"best_model_fold{fold}.pth")

        for epoch in tqdm(range(cfg.model.epoch), desc=f"Fold {fold + 1}/{n_folds}", leave=False):
            epoch_loss, _ = trainer.train_epoch(epoch, train_loader)
            metrics = trainer.evaluate(val_loader)
            history_rows.append({"fold": fold, "epoch": epoch,
                                 "train_loss": epoch_loss, "val_rmse": metrics["rmse"]})

            if metrics["rmse"] < best_rmse:
                best_rmse = metrics["rmse"]
                best_metrics = {m: metrics[m] for m in REGRESSION_METRICS}
                torch.save({"fold": fold, "epoch": epoch, "metrics": metrics,
                            "model": model.state_dict()}, best_model_path)

            file_logger.info("Fold %d Epoch %d: train_loss=%.4f val_rmse=%.4f", fold, epoch, epoch_loss, metrics["rmse"])

        fold_metrics.append({"fold": fold, **best_metrics})
        logger.info("Fold %d best: RMSE=%.4f MAE=%.4f R2=%.4f PCC=%.4f",
                    fold, best_metrics["rmse"], best_metrics["mae"],
                    best_metrics["r2"], best_metrics["pcc"])

    # 汇总 mean ± std
    df = pd.DataFrame(fold_metrics)
    means = df[list(REGRESSION_METRICS)].mean()
    stds = df[list(REGRESSION_METRICS)].std()
    summary_rows = [{"fold": "mean", **{m: float(means[m]) for m in REGRESSION_METRICS}}]
    summary_rows.append({"fold": "std", **{m: float(stds[m]) for m in REGRESSION_METRICS}})

    cv_results_csv = os.path.join(cfg.path.savedir, "cv_results.csv")
    cv_history_csv = os.path.join(cfg.path.savedir, "cv_history.csv")
    pd.DataFrame(fold_metrics + summary_rows).to_csv(cv_results_csv, index=False)
    pd.DataFrame(history_rows).to_csv(cv_history_csv, index=False)
    plot_cv_val_rmse(cv_history_csv, cfg.path.savedir)

    logger.info("CV summary: RMSE=%.4f±%.4f MAE=%.4f±%.4f R2=%.4f±%.4f PCC=%.4f±%.4f",
                means["rmse"], stds["rmse"], means["mae"], stds["mae"],
                means["r2"], stds["r2"], means["pcc"], stds["pcc"])
    logger.info("CV results saved to %s", cv_results_csv)


def main():
    args = parse_args()
    cfg = get_cfg_defaults()
    cfg.model.task = args.task
    cfg.data.binarize = (args.task == "classification")
    if args.epochs is not None:
        cfg.model.epoch = args.epochs

    os.makedirs(cfg.path.savedir, exist_ok=True)
    logger, file_logger = setup_logger(os.path.join(os.getcwd(), "log"))
    set_seed(cfg.model.seed)

    data = load_data(cfg)
    _, _, _, _, pairs, cell_ids, drug_ids = data
    logger.info("task=%s, load %s drugs and %s cell lines. total %s pairs",
                args.task, len(drug_ids), len(cell_ids), len(pairs))

    if args.task == "classification":
        run_classification(cfg, logger, file_logger, data)
    else:
        n_folds = args.folds if args.folds is not None else cfg.cv.n_folds
        run_regression_cv(cfg, logger, file_logger, data, n_folds)
    logger.info("Done.")


if __name__ == "__main__":
    main()
