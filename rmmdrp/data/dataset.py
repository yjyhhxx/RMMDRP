"""样本数据集与训练/验证/测试 DataLoader 构建。"""
from typing import NamedTuple

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset


class PairDataset(Dataset):
    """细胞系-药物样本对数据集。"""

    def __init__(self, drug_features, expression, mutation, methylation, pairs, indices):
        self.drug_features = drug_features
        self.expression = expression
        self.mutation = mutation
        self.methylation = methylation
        self.pairs = pairs      # 全部样本（已映射为 (cell_idx, drug_idx, label)）
        self.indices = indices  # 本集合使用的样本下标

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        cell_idx, drug_idx, label = self.pairs[self.indices[index]]
        return (self.drug_features[drug_idx],
                self.expression[cell_idx],
                self.mutation[cell_idx],
                self.methylation[cell_idx],
                label)


def make_collate_fn(label_dtype):
    """按任务构造 collate 函数：分类用 long，回归用 float32。"""

    def collate_fn(batch):
        drug_fp = torch.stack([item[0] for item in batch], 0)
        exp = torch.stack([item[1] for item in batch], 0)
        mut = torch.stack([item[2] for item in batch], 0)
        meth = torch.stack([item[3] for item in batch], 0)
        label = torch.tensor([item[4] for item in batch], dtype=label_dtype)
        return drug_fp, exp, mut, meth, label

    return collate_fn


class PreparedData(NamedTuple):
    """整理后的数据：特征张量与样本对索引。"""
    drug_features: torch.Tensor
    expression: torch.Tensor
    mutation: torch.Tensor
    methylation: torch.Tensor
    all_pairs: list          # [[cell_idx, drug_idx, label], ...]
    cell_dict: dict
    drug_dict: dict


def prepare_data(drug_feature, mut_feature, exp_feature, meth_feature,
                 pairs, cell_ids, drug_ids):
    """整理原始数据：样本对映射为索引，特征转换为张量。"""
    cell_ids = sorted(cell_ids)
    drug_ids = sorted(drug_ids)
    cell_dict = {cid: i for i, cid in enumerate(cell_ids)}
    drug_dict = {did: i for i, did in enumerate(drug_ids)}

    all_pairs = [[cell_dict[c], drug_dict[d], label] for c, d, label in pairs]

    drug_data = torch.tensor(np.array([drug_feature[int(did)] for did in drug_ids]),
                             dtype=torch.float32)
    mutation = torch.from_numpy(np.array(mut_feature.loc[cell_ids], dtype="float32"))
    expression = torch.from_numpy(np.array(exp_feature.loc[cell_ids], dtype="float32"))
    methylation = torch.from_numpy(np.array(meth_feature.loc[cell_ids], dtype="float32"))
    return PreparedData(drug_data, expression, mutation, methylation,
                        all_pairs, cell_dict, drug_dict)


def _make_loader(prepared, indices, batch_size, shuffle, label_dtype, drop_last):
    dataset = PairDataset(prepared.drug_features, prepared.expression,
                          prepared.mutation, prepared.methylation,
                          prepared.all_pairs, list(indices))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      drop_last=drop_last, collate_fn=make_collate_fn(label_dtype))


def build_fold_loaders(prepared, train_indices, val_indices,
                       batch_size=128, label_dtype=torch.float32):
    """构建某一折的 train/val 加载器（用于交叉验证）。"""
    train_loader = _make_loader(prepared, train_indices, batch_size,
                                shuffle=True, label_dtype=label_dtype, drop_last=True)
    val_loader = _make_loader(prepared, val_indices, batch_size,
                              shuffle=False, label_dtype=label_dtype, drop_last=False)
    return train_loader, val_loader


def _split_indices(all_pairs, cell_dict, drug_dict, split_method):
    """按指定策略划分 train/val/test 样本下标。"""
    num_pairs = len(all_pairs)

    if split_method in ("random", "warmstart"):
        train_idx, temp_idx = train_test_split(range(num_pairs), test_size=0.2)
        val_idx, test_idx = train_test_split(temp_idx, test_size=0.5)
        return train_idx, val_idx, test_idx

    if split_method in ("cellcoldstart", "drugcoldstart"):
        axis = 0 if split_method == "cellcoldstart" else 1
        id_map = cell_dict if split_method == "cellcoldstart" else drug_dict
        train_ids, temp_ids = train_test_split(range(len(id_map)), test_size=0.2)
        val_ids, test_ids = train_test_split(temp_ids, test_size=0.5)
        train_idx, val_idx, test_idx = [], [], []
        for i, pair in enumerate(all_pairs):
            if pair[axis] in train_ids:
                train_idx.append(i)
            elif pair[axis] in val_ids:
                val_idx.append(i)
            elif pair[axis] in test_ids:
                test_idx.append(i)
        return train_idx, val_idx, test_idx

    if split_method == "drugcellcoldstart":
        train_cells, temp_cells = train_test_split(range(len(cell_dict)), test_size=0.2)
        val_cells, test_cells = train_test_split(temp_cells, test_size=0.5)
        train_drugs, temp_drugs = train_test_split(range(len(drug_dict)), test_size=0.2)
        val_drugs, test_drugs = train_test_split(temp_drugs, test_size=0.5)
        train_idx, val_idx, test_idx = [], [], []
        for i, (cell_idx, drug_idx, _) in enumerate(all_pairs):
            if cell_idx in train_cells and drug_idx in train_drugs:
                train_idx.append(i)
            elif cell_idx in val_cells and drug_idx in val_drugs:
                val_idx.append(i)
            elif cell_idx in test_cells and drug_idx in test_drugs:
                test_idx.append(i)
        return train_idx, val_idx, test_idx

    raise ValueError(f"Unknown split_method: {split_method}")


def build_dataloaders(drug_feature, mut_feature, exp_feature, meth_feature,
                      pairs, cell_ids, drug_ids, split_method="random",
                      batch_size=128, label_dtype=torch.long):
    """按策略构建 train/test/val（或 independent 单集）加载器。"""
    prepared = prepare_data(drug_feature, mut_feature, exp_feature, meth_feature,
                            pairs, cell_ids, drug_ids)

    if split_method == "independent":
        return _make_loader(prepared, range(len(prepared.all_pairs)), batch_size,
                            shuffle=False, label_dtype=label_dtype, drop_last=False)

    train_idx, val_idx, test_idx = _split_indices(
        prepared.all_pairs, prepared.cell_dict, prepared.drug_dict, split_method)

    train_loader = _make_loader(prepared, train_idx, batch_size,
                                shuffle=True, label_dtype=label_dtype, drop_last=True)
    test_loader = _make_loader(prepared, test_idx, batch_size,
                               shuffle=False, label_dtype=label_dtype, drop_last=False)
    val_loader = _make_loader(prepared, val_idx, batch_size,
                              shuffle=False, label_dtype=label_dtype, drop_last=False)
    return train_loader, test_loader, val_loader
