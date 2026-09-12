"""RMMDRP 模型：药物指纹编码 + 细胞系多组学 VAE 融合 + 双向注意力。"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.weight_norm import weight_norm

from .ban import BANLayer


def modality_drop(x_rgb, x_ir, x_depth, mask):
    """按掩码组合对三种模态做 dropout，返回掩码向量 p。"""
    modality_combination = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]]
    index_list = list(range(7))

    if mask == 'Random':
        prob = np.full(7, 1 / 7)
        p = np.array([modality_combination[np.random.choice(index_list, p=prob)[0]]
                      for _ in range(x_rgb.shape[0])])
        p = torch.from_numpy(p)
    elif mask == 'None':
        p = torch.ones(x_rgb.shape[0], 3)
    elif mask in ('Exp', 'Mut', 'Meth'):
        col = {'Exp': 0, 'Mut': 1, 'Meth': 2}[mask]
        p = torch.zeros(x_rgb.shape[0], 3)
        p[:, col] = 1
    elif mask == 'Fixed':
        np.random.seed(42)
        prob = np.full(7, 1 / 7)
        p = np.array([modality_combination[np.random.choice(index_list, p=prob)[0]]
                      for _ in range(x_rgb.shape[0])])
        p = torch.from_numpy(p)
    else:
        raise ValueError(f"Unknown mask: {mask}")

    p = p.float().to(x_rgb.device).unsqueeze(2)  # [N, 3, 1]，便于广播
    x_rgb = x_rgb * p[:, 0]
    x_ir = x_ir * p[:, 1]
    x_depth = x_depth * p[:, 2]
    return x_rgb, x_ir, x_depth, p


class CellFeatureFusion(nn.Module):
    """三模态细胞系特征 VAE 融合模块。"""

    def __init__(self, cell_out_dim, cell_fused_dim=100):
        super(CellFeatureFusion, self).__init__()
        hidden_dim = cell_out_dim * 3
        self.mu_dul_backbone = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
        )
        self.logvar_dul_backbone = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
        )
        self.fc_out = nn.Linear(hidden_dim, cell_fused_dim)

    def forward(self, x, y, z):
        output = torch.cat((x, y, z), dim=1)
        mu = self.mu_dul_backbone(output)
        logvar = self.logvar_dul_backbone(output)
        std = (logvar * 0.5).exp()

        epsilon = torch.randn_like(std)
        if self.training:
            output = mu + epsilon * std
        else:
            output = mu

        out = self.fc_out(output)
        return out, mu, std


class DrugEmbedding(nn.Module):
    """药物指纹编码（输入维度可配置，兼容 Morgan / Uni-Mol 等表征）。"""

    def __init__(self, in_dim, out_dim):
        super(DrugEmbedding, self).__init__()
        self.fp = nn.Sequential(
            nn.Linear(in_dim, 1024),
            nn.ReLU(),
            nn.Linear(1024, out_dim),
        )

    def forward(self, finger_print):
        return self.fp(finger_print)


class CellEmbedding(nn.Module):
    """细胞系三组学特征独立编码。"""

    def __init__(self, exp_in_dim, mut_in_dim, meth_in_dim, out_dim):
        super(CellEmbedding, self).__init__()
        self.gexp_fc1 = nn.Linear(exp_in_dim, 256)
        self.gexp_bn = nn.BatchNorm1d(256)
        self.gexp_fc2 = nn.Linear(256, out_dim)

        self.mut_fc1 = nn.Linear(mut_in_dim, 256)
        self.mut_bn = nn.BatchNorm1d(256)
        self.mut_fc2 = nn.Linear(256, out_dim)

        self.methylation_fc1 = nn.Linear(meth_in_dim, 256)
        self.methylation_bn = nn.BatchNorm1d(256)
        self.methylation_fc2 = nn.Linear(256, out_dim)

    def forward(self, expression_data, mutation_data, methylation_data):
        x_exp = self.gexp_fc1(expression_data)
        x_exp = F.relu(self.gexp_bn(x_exp))
        x_exp = F.relu(self.gexp_fc2(x_exp))

        x_mut = self.mut_fc1(mutation_data)
        x_mut = F.relu(self.mut_bn(x_mut))
        x_mut = F.relu(self.mut_fc2(x_mut))

        x_meth = self.methylation_fc1(methylation_data)
        x_meth = F.relu(self.methylation_bn(x_meth))
        x_meth = F.relu(self.methylation_fc2(x_meth))

        return x_exp, x_mut, x_meth


class MLP(nn.Module):
    """预测头 MLP。"""

    def __init__(self, in_dim, hidden_dim, out_dim):
        super(MLP, self).__init__()
        layers = []
        for i in range(len(hidden_dim) - 1):
            layers.append(nn.Linear(hidden_dim[i], hidden_dim[i + 1]))
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm1d(hidden_dim[i + 1]))
        self.fc1 = nn.Linear(in_dim, hidden_dim[0])
        self.bn1 = nn.BatchNorm1d(hidden_dim[0])
        self.hidden = nn.Sequential(*layers)
        self.fc2 = nn.Linear(hidden_dim[-1], out_dim)

    def forward(self, x):
        x = self.bn1(F.relu(self.fc1(x)))
        x = self.hidden(x)
        x = self.fc2(x)
        return x


class RMMDRP(nn.Module):
    """RMMDRP 主模型：药物指纹 + 三模态细胞特征 + BAN 交叉注意力 + 预测头。

    Args:
        cell_exp_dim/cell_mut_dim/cell_meth_dim: 细胞系各模态特征维度。
        out_dim: 预测头输出维度（回归=1，二分类=2）。
        config: yacs 配置（drug/cell/ban/mlp 各节）。
    """

    def __init__(self, cell_exp_dim, cell_mut_dim, cell_meth_dim, out_dim=1, **config):
        super(RMMDRP, self).__init__()
        drug_in_dim = config['drug']['drug_in_dim']
        drug_out_dim = config['drug']['drug_out_dim']
        cell_out_dim = config['cell']['cell_out_dim']
        ban_heads = config['ban']['ban_heads']
        mlp_in_dim = config['mlp']['mlp_in_dim']
        mlp_hidden_dim = config['mlp']['mlp_hidden_dim']

        self.drug_embedding = DrugEmbedding(drug_in_dim, drug_out_dim)
        self.cell_embedding = CellEmbedding(cell_exp_dim, cell_mut_dim, cell_meth_dim, cell_out_dim)
        self.cell_fused_dim = config['cell']['cell_fused_dim']
        self.cell_fusion_module = CellFeatureFusion(cell_out_dim, self.cell_fused_dim)
        self.ban = weight_norm(
            BANLayer(v_dim=drug_out_dim, q_dim=self.cell_fused_dim, h_dim=mlp_in_dim,
                     h_out=ban_heads, dropout=config['ban']['dropout_rate']),
            name='h_mat', dim=None)
        self.mlp = MLP(mlp_in_dim, mlp_hidden_dim, out_dim=out_dim)

    def forward(self, drug_data, cell_data, mask='None'):
        v_drug = self.drug_embedding(drug_data)
        v_exp, v_mut, v_meth = self.cell_embedding(cell_data[0], cell_data[1], cell_data[2])
        exp, mut, meth, p = modality_drop(v_exp, v_mut, v_meth, mask=mask)
        cell_out, mu, std = self.cell_fusion_module(exp, mut, meth)
        f, att = self.ban(v_drug.unsqueeze(1), cell_out.unsqueeze(1))
        predict = self.mlp(f)
        return predict, mu, std, p
