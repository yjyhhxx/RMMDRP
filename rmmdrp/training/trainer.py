"""训练器：封装单轮训练与评估逻辑，支持回归与二分类两种任务。"""
import numpy as np
import torch
import torch.nn as nn

from rmmdrp.utils.metrics import regression_metrics


class Trainer:
    """训练器：分类（交叉熵 + HCR + KL）或回归（MSE + HCR + KL）。"""

    NUM_CLASSES = 2

    def __init__(self, model, device, optimizer, scheduler, alpha, beta, task="regression"):
        self.model = model
        self.device = device
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.alpha = alpha
        self.beta = beta
        self.task = task

        if task == "classification":
            self.criterion = nn.CrossEntropyLoss()
            self.auxi_criterion = nn.CrossEntropyLoss(reduction="none")
            self.softmax = nn.Softmax(dim=1)
        elif task == "regression":
            self.criterion = nn.MSELoss()
            self.auxi_criterion = nn.MSELoss(reduction="none")
            self.softmax = None
        else:
            raise ValueError(f"Unknown task: {task}")

    def _forward_batch(self, drug_fp, exp, mut, meth):
        out, mu, std, p = self.model(drug_fp, [exp, mut, meth], mask="None")
        return out, mu, std, p.squeeze(-1)  # p: [N, 3]

    def train_epoch(self, epoch, loader):
        """训练一个 epoch，返回 (平均总损失, 平均 KL 损失)。"""
        self.model.train()
        total_loss = 0.0
        total_kl = 0.0

        for drug_fp, exp, mut, meth, label in loader:
            drug_fp = drug_fp.to(self.device)
            exp = exp.to(self.device)
            mut = mut.to(self.device)
            meth = meth.to(self.device)
            label = label.to(self.device)

            self.optimizer.zero_grad()
            out, mu, std, p = self._forward_batch(drug_fp, exp, mut, meth)
            if self.task == "regression":
                out = out.squeeze(-1)
                label = label.float()

            loss_cls = self.criterion(out, label)

            # Loss HCR：各单模态的辅助损失
            auxi_exp = self.auxi_criterion(out, label)
            loss_exp = torch.sum(auxi_exp * (p[:, 0] * (1 - p[:, 1]) * (1 - p[:, 2]))) / p.shape[0]
            auxi_mut = self.auxi_criterion(out, label)
            loss_mut = torch.sum(auxi_mut * (p[:, 0] * (1 - p[:, 1]) * p[:, 2])) / p.shape[0]
            auxi_meth = self.auxi_criterion(out, label)
            loss_meth = torch.sum(auxi_meth * (p[:, 2] * (1 - p[:, 0]) * (1 - p[:, 1]))) / p.shape[0]

            if epoch > 5:
                loss_fusion = loss_cls + self.beta * (loss_exp + loss_mut + loss_meth)
            else:
                loss_fusion = loss_cls

            # Loss DR：VAE 的 KL 散度
            variance = std ** 2
            variance = variance.view(variance.shape[0], -1)
            mu = mu.view(mu.shape[0], -1)
            loss_kl = torch.mean(
                torch.sum((variance + mu ** 2 - torch.log(variance) - 1) * 0.5, dim=1))

            loss = loss_fusion + self.alpha * loss_kl
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            total_kl += loss_kl.item()

        self.scheduler.step()
        return total_loss / len(loader), total_kl / len(loader)

    @torch.no_grad()
    def evaluate(self, loader) -> dict:
        """评估：分类返回 {"acc": 准确率}，回归返回 {mse, rmse, mae, r2, pcc}。"""
        self.model.eval()
        if self.task == "classification":
            return {"acc": self._evaluate_classification(loader)}
        return self._evaluate_regression(loader)

    def _evaluate_classification(self, loader):
        num = np.zeros(self.NUM_CLASSES)
        correct = np.zeros(self.NUM_CLASSES)

        for drug_fp, exp, mut, meth, label in loader:
            drug_fp = drug_fp.to(self.device)
            exp = exp.to(self.device)
            mut = mut.to(self.device)
            meth = meth.to(self.device)
            label = label.to(self.device)

            out, _, _, _ = self._forward_batch(drug_fp, exp, mut, meth)
            pred = torch.argmax(self.softmax(out), dim=1)

            for true, p in zip(label.tolist(), pred.tolist()):
                num[true] += 1.0
                if true == p:
                    correct[true] += 1.0

        return float(correct.sum() / num.sum())

    def _evaluate_regression(self, loader):
        preds, labels = [], []

        for drug_fp, exp, mut, meth, label in loader:
            drug_fp = drug_fp.to(self.device)
            exp = exp.to(self.device)
            mut = mut.to(self.device)
            meth = meth.to(self.device)

            out, _, _, _ = self._forward_batch(drug_fp, exp, mut, meth)
            preds.append(out.squeeze(-1).cpu())
            labels.append(label.cpu())

        preds = torch.cat(preds).numpy()
        labels = torch.cat(labels).numpy()
        return regression_metrics(labels, preds)
