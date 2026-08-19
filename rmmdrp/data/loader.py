"""原始数据加载：药敏矩阵、细胞系多组学特征与药物指纹。"""
import pickle

import numpy as np
import pandas as pd
from yacs.config import CfgNode


def _binarize_ic50(response: pd.DataFrame) -> list:
    """以 IC50 中位数为阈值二值化标签。

    <= 中位数记为敏感(1)，否则耐药(0)，用于二分类任务。
    """
    values = response.values
    values = values[~np.isnan(values)]
    threshold = np.median(values)

    pairs = []
    for cell_id, row in response.iterrows():
        for drug_id in response.columns:
            if not np.isnan(row[drug_id]):
                pairs.append([cell_id, drug_id, int(row[drug_id] <= threshold)])
    return pairs


def load_data(cfg: CfgNode):
    """加载全部训练数据。

    Returns:
        drug_feature: {pubchem_id(int): 指纹向量}
        mut_feature/exp_feature/meth_feature: 细胞系组学特征 DataFrame
        pairs: [[cell_id, drug_id, label], ...]
        cell_ids/drug_ids: 药敏矩阵的行/列索引
    """
    response = pd.read_csv(cfg.path.response, index_col=0)
    if cfg.data.binarize:
        pairs = _binarize_ic50(response)
    else:
        # 回归任务：保留连续 IC50 值作为标签
        pairs = [[cell_id, drug_id, float(row[drug_id])]
                 for cell_id, row in response.iterrows()
                 for drug_id in response.columns
                 if not np.isnan(row[drug_id])]

    mut_feature = pd.read_csv(cfg.path.mutation, index_col=0)
    exp_feature = pd.read_csv(cfg.path.expression, index_col=0)
    meth_feature = pd.read_csv(cfg.path.methylation, index_col=0)

    with open(cfg.path.morgan, "rb") as f:
        drug_feature = pickle.load(f)

    return (drug_feature, mut_feature, exp_feature, meth_feature,
            pairs, response.index.values, response.columns.values)
