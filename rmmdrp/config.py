"""项目配置（yacs）。

- 所有路径均相对于项目根目录计算，无需手工修改绝对路径。
- 模型与训练超参集中在 MODEL / DRUG / CELL / BAN / MLP 节点。
"""
from pathlib import Path

from yacs.config import CfgNode as CN

_C = CN()

# 项目根目录（本文件位于 rmmdrp/ 下，上一级即项目根）
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# ------------------------------------------------------------------ 路径
_C.path = CN()
_C.path.savedir = str(PROJECT_ROOT / "output_dir")
_C.path.response = str(PROJECT_ROOT / "data/gdsc_preprocessed/GDSC2_IC50.csv")
_C.path.mutation = str(PROJECT_ROOT / "data/gdsc_preprocessed/geo_mutation_cosmic.csv")
_C.path.methylation = str(PROJECT_ROOT / "data/gdsc_preprocessed/geo_methylation_cosmic.csv")
_C.path.expression = str(PROJECT_ROOT / "data/gdsc_preprocessed/geo_expression_cosmic.csv")
_C.path.morgan = str(PROJECT_ROOT / "data/gdsc_preprocessed/morgan_encoding.pkl")

# ------------------------------------------------------------------ 数据
_C.data = CN()
# 划分方式: random / warmstart / cellcoldstart / drugcoldstart / drugcellcoldstart / independent
_C.data.split_method = "random"
_C.data.batch_size = 128
_C.data.binarize = False   # True: 二分类（敏感/耐药）；False: 回归（连续 IC50）

# ------------------------------------------------------------------ 训练
_C.model = CN()
_C.model.task = "regression"  # regression（回归）/ classification（二分类）
_C.model.seed = 2020
_C.model.epoch = 150
_C.model.cuda_id = 0
_C.model.lr = 0.001
_C.model.momentum = 0.9
_C.model.weight_decay = 1e-4
_C.model.lr_decay_step = 70
_C.model.lr_decay_ratio = 0.1
_C.model.alpha = 1e-3   # KL 散度损失权重
_C.model.beta = 0.5     # HCR 辅助损失权重

# ------------------------------------------------------------------ 交叉验证（回归任务）
_C.cv = CN()
_C.cv.n_folds = 5

# ------------------------------------------------------------------ 模型结构
_C.drug = CN()
_C.drug.drug_in_dim = 2048   # 药物指纹输入维度（Morgan 2048 / Uni-Mol 512）
_C.drug.drug_out_dim = 256

_C.cell = CN()
_C.cell.cell_out_dim = 512
_C.cell.cell_fused_dim = 256

_C.ban = CN()
_C.ban.ban_heads = 1
_C.ban.dropout_rate = 0.3

_C.mlp = CN()
_C.mlp.mlp_in_dim = 256
_C.mlp.mlp_hidden_dim = [256]


def get_cfg_defaults() -> CN:
    """返回一份配置副本。"""
    return _C.clone()
