from yacs.config import CfgNode as CN

_C = CN()

# data path
_C.path = CN()
rootpath = r"E:\1.硕士课题\Baseline\myBANDRP"
_C.path.savedir = rootpath + "/output_dir"
# # # # 转录组、蛋白组、代谢组、miRNA
# _C.path.response = rootpath + "/data/data_clean/ic50_filtered.csv"
# _C.path.expression = rootpath + "/data/data_clean/ccle/exp_filtered.csv"
# _C.path.mutation = rootpath + "/data/data_clean/ccle/metabo_filtered.csv"
# _C.path.methylation = rootpath + "/data/data_clean/ccle/RPPA_filtered.csv"
# _C.path.pathway = rootpath + "/data/data_clean/ccle/mirna_filtered.csv"
# _C.path.response = rootpath + "/data/GDSC/GDSC2_IC50.csv"
#
# GDSC
# 细胞系组学特征
_C.path.mutation = rootpath + "/data/gdsc_preprocessed/geo_mutation_cosmic.csv"
_C.path.methylation = rootpath + "/data/gdsc_preprocessed/geo_methylation_cosmic.csv"
## _C.path.expression = rootpath + "/data/gdsc_preprocessed/geo_expression_cosmic.csv"
_C.path.expression = rootpath + "/data/gdsc_preprocessed/exp_scfoudation.csv"
## _C.path.expression = rootpath + "/data/gdsc_preprocessed/exp_scfoudation_bulk.csv"
_C.path.response = rootpath + "/data/gdsc_preprocessed/gdsc2_matrix.csv"
# #
# # 药物表征
# _C.path.morgan = rootpath + "/data/gdsc_preprocessed/GDSC_drug_unimol2.pkl"
_C.path.morgan = rootpath + "/data/gdsc_preprocessed/gdsc_drug_unimol.pkl"
# _C.path.morgan = rootpath + "/data/gdsc_preprocessed/morgan_encoding.pkl"
# _C.path.morgan = rootpath + "/data/gdsc_preprocessed/espf_encoding.pkl"
# _C.path.morgan = rootpath + "/data/gdsc_preprocessed/pubchem_encoding.pkl"

# # PRISM标签
# _C.path.response = rootpath + "/data/prism_preprocessed/prism_matrix.csv"
# _C.path.morgan = rootpath + "/data/prism_preprocessed/prism_morgan_encoding.pkl"
#
# _C.path.smiles = rootpath + "/data/data_preprocessed/drug_smiles_filtered.csv"

# # Independet
# _C.path.response = rootpath + "/data/independent/independent_ic50_filter.csv"
# _C.path.mutation = rootpath + "/data/independent/geo_mutation_cosmic.csv"
# _C.path.methylation = rootpath + "/data/independent/geo_methylation_cosmic.csv"
# _C.path.expression = rootpath + "/data/gdsc_preprocessed/exp_scfoudation.csv"
# _C.path.morgan = rootpath + "/data/independent/morgan_encoding.pkl"
# _C.path.morgan = rootpath + "/data/independent/independent_drug_unimol.pkl"


# model params
_C.model = CN()

# 学习率
_C.model.lr = 0.0005

_C.model.lr_decay_step = 90
_C.model.lr_decay_ratio = 0.64
_C.model.weight_decay = 0.0005

# α
_C.model.alpha = 0.0005

# β
_C.model.beta = 0.4

_C.model.epoch = 150
_C.model.cuda_id = 0


# Drug
_C.drug = CN()

_C.drug.drug_out_dim = 256

# Cell
_C.cell = CN()
_C.cell.cell_out_dim = 512
_C.cell.cell_fused_dim = 256

# Ban
_C.ban = CN()
_C.ban.ban_heads = 1
_C.ban.dropout_rate = 0.3

# Mlp
_C.mlp = CN()
_C.mlp.mlp_in_dim = 256
_C.mlp.mlp_hidden_dim = [256]


def get_cfg_defaults():
    return _C.clone()
