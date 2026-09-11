"""TCGA 外部验证：用各随机 seed 训练出的最优模型评估 TCGA 临床响应。

数据来源与对齐规则（详见 /workspace/KDRUG/TCGA_DATASET.md）：
  - 表达：TCGA_EXP.csv，跨患者 z-score 后映射到本模型训练用的基因顺序（缺失基因填 0）
  - 突变：TCGA_MUT.csv 0/1 矩阵，映射到本模型突变基因顺序
  - 甲基化：TCGA 无甲基化数据，按文档以全 0 占位
  - 药物指纹：训练用 morgan_encoding.pkl；缺失药物（Vinblastine）用 rdkit
    以相同参数（Morgan radius=2, 2048bit）从 SMILES 现算
  - 标签：Response=1（敏感，正类），Non-response=0；预测分数 = softmax 正类概率

用法::

    conda activate bandrp
    python evaluate_tcga.py --seeds 42 67 114 514 1919

输出（默认到 output_dir）:
    - tcga_roc_seed_<seed>.png / tcga_pr_seed_<seed>.png   每个 seed 的 ROC / PR 曲线
    - tcga_roc_all_seeds.png / tcga_pr_all_seeds.png       全部 seed 曲线叠加
    - tcga_metrics.csv                                     每个 seed 的 pooled 与逐药物 AUC/PR-AUC
"""
import argparse
import os
import pickle

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (average_precision_score, precision_recall_curve,
                             roc_auc_score, roc_curve)

from rmmdrp.config import get_cfg_defaults
from rmmdrp.models import RMMDRP

DRUG_LIST = ['Doxorubicin', 'Vinblastine', 'Etoposide', 'Gemcitabine',
             'Temozolomide', 'Bicalutamide', '5-Fluorouracil', 'Bleomycin',
             'Docetaxel', 'Paclitaxel', 'Sorafenib', 'Tamoxifen']

RESPONSE_POSITIVE = {'Response': 1, 'Non-response': 0}

TCGA_RAW_DIR = '/workspace/KDRUG/data/tcga'
DRUG_SMILES_CSV = '/workspace/KDRUG/data/global_data/drug_smiles.csv'


def load_tcga_bundles(cfg):
    """按本模型的特征基因顺序构建 12 个药物的 TCGA 特征张量。"""
    exp = pd.read_csv(os.path.join(TCGA_RAW_DIR, 'TCGA_EXP.csv'), index_col=0)
    exp = exp.apply(pd.to_numeric, errors='coerce')
    # 与 KDRUG 构建 .pt 一致：每个基因跨患者 z-score
    mu = exp.mean(axis=0)
    sd = exp.std(axis=0)
    exp = (exp - mu) / (sd + 1e-8)

    mut = pd.read_csv(os.path.join(TCGA_RAW_DIR, 'TCGA_MUT.csv'), index_col=0)
    mut = mut.apply(pd.to_numeric, errors='coerce').fillna(0)

    # 本模型训练时的特征顺序
    exp_genes = list(pd.read_csv(cfg.path.expression, index_col=0, nrows=0).columns)
    mut_genes = list(pd.read_csv(cfg.path.mutation, index_col=0, nrows=0).columns)
    meth_dim = pd.read_csv(cfg.path.methylation, index_col=0, nrows=0).shape[1]

    exp_df = exp.reindex(columns=exp_genes, fill_value=0.0)
    mut_df = mut.reindex(columns=mut_genes, fill_value=0.0)
    print(f'[data] exp genes: {len(exp_genes)} (matched {sum(g in exp.columns for g in exp_genes)}), '
          f'mut genes: {len(mut_genes)} (matched {sum(g in mut.columns for g in mut_genes)}), '
          f'meth dim: {meth_dim} (all zeros)')

    dr = pd.read_csv(os.path.join(TCGA_RAW_DIR, 'TCGA_DR.csv'))
    dr = dr[dr['response_RS'].isin(RESPONSE_POSITIVE)]

    bundles = {}
    for drug in DRUG_LIST:
        sub = dr[dr['drug.name'] == drug]
        patients = [p for p in sub['patient.arr'] if p in exp_df.index]
        sub = sub[sub['patient.arr'].isin(patients)]
        if len(sub) == 0:
            print(f'[skip] {drug}: no patients')
            continue
        patients = sub['patient.arr'].tolist()
        bundles[drug] = {
            'ge': exp_df.loc[patients].values.astype(np.float32),
            'mut': mut_df.reindex(index=patients, fill_value=0.0).values.astype(np.float32),
            'meth': np.zeros((len(sub), meth_dim), dtype=np.float32),
            'y': np.array([RESPONSE_POSITIVE[r] for r in sub['response_RS']], dtype=np.float32),
        }
        n_pos = int(bundles[drug]['y'].sum())
        print(f'[data] {drug}: {len(sub)} samples (Response={n_pos})')
    return bundles


def load_drug_fps(cfg):
    """药物 2048 维 Morgan 指纹：优先训练用 pkl，缺失药物用 rdkit 现算。"""
    with open(cfg.path.morgan, 'rb') as f:
        morgan = pickle.load(f)

    smiles = pd.read_csv(DRUG_SMILES_CSV)
    name2smi = dict(zip(smiles['name'], smiles['CanonicalSMILES']))
    name2cid = dict(zip(smiles['name'], smiles['CID']))

    fps = {}
    for drug in DRUG_LIST:
        cid = name2cid.get(drug)
        if cid in morgan:
            fps[drug] = np.asarray(morgan[cid], dtype=np.float32)
        else:
            from rdkit import Chem
            from rdkit.Chem import AllChem
            mol = Chem.MolFromSmiles(name2smi[drug])
            fp = AllChem.GetMorganGenerator(radius=2).GetFingerprintAsNumPy(mol)
            fps[drug] = fp.astype(np.float32)
            print(f'[drug] {drug} not in morgan pkl, computed via rdkit')
    return fps


@torch.no_grad()
def predict(model, bundles, fps, device):
    ys, scores, drugs = [], [], []
    model.eval()
    for drug, b in bundles.items():
        n = len(b['y'])
        fp_t = torch.from_numpy(fps[drug]).to(device).unsqueeze(0).repeat(n, 1)
        ge_t = torch.from_numpy(b['ge']).to(device)
        mut_t = torch.from_numpy(b['mut']).to(device)
        meth_t = torch.from_numpy(b['meth']).to(device)
        out, _, _, _ = model(fp_t, [ge_t, mut_t, meth_t], mask='None')
        score = torch.softmax(out, dim=1)[:, 1].cpu().numpy()
        ys.append(b['y'])
        scores.append(score)
        drugs += [drug] * n
    return np.concatenate(ys), np.concatenate(scores), drugs


def plot_roc_pr(y, score, seed, out_dir, all_roc=None, all_pr=None):
    """保存单个 seed 的 ROC / PR 曲线，并把曲线追加到汇总列表。"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fpr, tpr, _ = roc_curve(y, score)
    auc = roc_auc_score(y, score)
    prec, rec, _ = precision_recall_curve(y, score)
    ap = average_precision_score(y, score)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, 'b-', lw=2, label=f'AUC = {auc:.3f}')
    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(f'TCGA ROC (seed {seed}, n={len(y)})')
    ax.legend(loc='lower right', frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    roc_path = os.path.join(out_dir, f'tcga_roc_seed_{seed}.png')
    fig.savefig(roc_path, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(rec, prec, 'r-', lw=2, label=f'PR-AUC = {ap:.3f}')
    ax.axhline(y.mean(), color='k', ls='--', lw=1, alpha=0.5,
               label=f'baseline = {y.mean():.2f}')
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title(f'TCGA PR (seed {seed}, n={len(y)})')
    ax.legend(loc='upper right', frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    pr_path = os.path.join(out_dir, f'tcga_pr_seed_{seed}.png')
    fig.savefig(pr_path, dpi=150)
    plt.close(fig)

    if all_roc is not None:
        all_roc.append((seed, fpr, tpr, auc))
        all_pr.append((seed, rec, prec, ap))
    print(f'[seed {seed}] pooled AUC={auc:.4f}  PR-AUC={ap:.4f}  -> {roc_path}, {pr_path}')
    return auc, ap


def plot_all_seeds(all_roc, all_pr, out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 6))
    for seed, fpr, tpr, auc in all_roc:
        ax.plot(fpr, tpr, lw=2, label=f'seed {seed} (AUC={auc:.3f})')
    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('TCGA ROC (all seeds)')
    ax.legend(loc='lower right', frameon=False, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'tcga_roc_all_seeds.png'), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 6))
    for seed, rec, prec, ap in all_pr:
        ax.plot(rec, prec, lw=2, label=f'seed {seed} (AP={ap:.3f})')
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('TCGA Precision-Recall (all seeds)')
    ax.legend(loc='upper right', frameon=False, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'tcga_pr_all_seeds.png'), dpi=150)
    plt.close(fig)


def _mean_pr_at_grid(rec, prec, grid):
    """把一条 PR 曲线插值到统一 recall 网格。

    sklearn 返回的 recall 是降序且含重复值：先按 recall 升序排序，再做标准
    插值包络（后缀最大值，使 precision 随 recall 单调），最后去重后 np.interp。
    """
    order = np.argsort(rec)
    rec = rec[order]
    prec = prec[order]
    # 标准 PR 插值包络：precision[i] = max(precision[i:])，保证单调递减
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    # 同一 recall 保留首个（即包络最大值）
    uniq_rec, idx = np.unique(rec, return_index=True)
    return np.interp(grid, uniq_rec, prec[idx])


def save_tcga_coords(all_roc, all_pr, pooled_rows, out_dir):
    """输出 R 绘图所需的坐标与指标 CSV（seed 曲线 + 垂直平均 mean 曲线）。"""
    grid = np.linspace(0, 1, 501)

    roc_rows, pr_rows = [], []
    roc_mean_tpr, pr_mean_prec = [], []
    for seed, fpr, tpr, _ in all_roc:
        for x, y in zip(fpr, tpr):
            roc_rows.append({'curve': f'seed_{seed}', 'FPR': x, 'TPR': y})
        roc_mean_tpr.append(np.interp(grid, fpr, tpr))
    for seed, rec, prec, _ in all_pr:
        for x, y in zip(rec, prec):
            pr_rows.append({'curve': f'seed_{seed}', 'Recall': x, 'Precision': y})
        pr_mean_prec.append(_mean_pr_at_grid(rec, prec, grid))

    for x, y in zip(grid, np.mean(roc_mean_tpr, axis=0)):
        roc_rows.append({'curve': 'mean', 'FPR': x, 'TPR': y})
    for x, y in zip(grid, np.mean(pr_mean_prec, axis=0)):
        pr_rows.append({'curve': 'mean', 'Recall': x, 'Precision': y})

    pd.DataFrame(roc_rows).to_csv(os.path.join(out_dir, 'tcga_roc_coords.csv'), index=False)
    pd.DataFrame(pr_rows).to_csv(os.path.join(out_dir, 'tcga_pr_coords.csv'), index=False)

    pool = pd.DataFrame(pooled_rows)
    summary = pd.DataFrame({
        'seed': pool['seed'],
        'auc': pool['auc'],
        'pr_auc': pool['pr_auc'],
        'pos_rate': pool['n_pos'] / pool['n'],
    })
    summary.to_csv(os.path.join(out_dir, 'tcga_auc_summary.csv'), index=False)
    print(f'[R] coords saved to {out_dir} (tcga_roc_coords.csv, tcga_pr_coords.csv, tcga_auc_summary.csv)')


def parse_args():
    parser = argparse.ArgumentParser(description='Evaluate RMMDRP on TCGA data')
    parser.add_argument('--seeds', type=int, nargs='+', default=[42, 67, 114, 514, 1919],
                        help='随机种子列表（对应 best_model_seed_<seed>.pth）')
    parser.add_argument('--models-dir', default='output_dir', help='模型目录')
    parser.add_argument('--out', default='output_dir', help='曲线与指标输出目录')
    parser.add_argument('--cuda', default=None,
                        help='设备，如 cuda:0 / cuda:1 / cpu；缺省按 config 的 cuda_id 自动选择')
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = get_cfg_defaults()
    os.makedirs(args.out, exist_ok=True)
    if args.cuda:
        device = torch.device(args.cuda)
    else:
        device = torch.device(f'cuda:{cfg.model.cuda_id}' if torch.cuda.is_available() else 'cpu')
    print(f'device: {device}')

    bundles = load_tcga_bundles(cfg)
    fps = load_drug_fps(cfg)
    total = sum(len(b['y']) for b in bundles.values())
    print(f'[data] pooled TCGA samples: {total}')

    all_roc, all_pr = [], []
    metric_rows = []
    pooled_rows = []

    for seed in args.seeds:
        path = os.path.join(args.models_dir, f'best_model_seed_{seed}.pth')
        if not os.path.exists(path):
            print(f'[skip] seed {seed}: {path} not found')
            continue
        ckpt = torch.load(path, map_location='cpu')  # CPU 反序列化，避免显存被其他进程占满时加载失败
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        model = RMMDRP(
            cell_exp_dim=bundles[DRUG_LIST[0]]['ge'].shape[1],
            cell_mut_dim=bundles[DRUG_LIST[0]]['mut'].shape[1],
            cell_meth_dim=bundles[DRUG_LIST[0]]['meth'].shape[1],
            out_dim=2, **cfg).to(device)
        model.load_state_dict(ckpt['model'])
        model.eval()

        y, score, drugs = predict(model, bundles, fps, device)
        auc, ap = plot_roc_pr(y, score, seed, args.out, all_roc, all_pr)
        pooled_rows.append({'seed': seed, 'drug': 'POOLED', 'n': len(y),
                            'n_pos': int(y.sum()), 'auc': auc, 'pr_auc': ap})

        # 逐药物指标
        y_arr, s_arr, d_arr = np.asarray(y), np.asarray(score), np.asarray(drugs)
        for drug in DRUG_LIST:
            m = d_arr == drug
            yy, ss = y_arr[m], s_arr[m]
            if len(np.unique(yy)) < 2:
                metric_rows.append({'seed': seed, 'drug': drug, 'n': int(m.sum()),
                                    'n_pos': int(yy.sum()), 'auc': np.nan, 'pr_auc': np.nan})
                continue
            metric_rows.append({'seed': seed, 'drug': drug, 'n': int(m.sum()),
                                'n_pos': int(yy.sum()),
                                'auc': roc_auc_score(yy, ss),
                                'pr_auc': average_precision_score(yy, ss)})

    if all_roc:
        plot_all_seeds(all_roc, all_pr, args.out)
        save_tcga_coords(all_roc, all_pr, pooled_rows, args.out)

    metric_df = pd.DataFrame(metric_rows + pooled_rows)
    metric_df.to_csv(os.path.join(args.out, 'tcga_metrics.csv'), index=False)

    if pooled_rows:
        pool = pd.DataFrame(pooled_rows)
        print('\n=== TCGA pooled metrics per seed ===')
        print(pool[['seed', 'n', 'n_pos', 'auc', 'pr_auc']].to_string(
            index=False, float_format=lambda v: f'{v:.4f}'))
        print('\n=== Mean ± Std across seeds ===')
        print(f"AUC     : {pool['auc'].mean():.4f} ± {pool['auc'].std(ddof=1):.4f}")
        print(f"PR-AUC  : {pool['pr_auc'].mean():.4f} ± {pool['pr_auc'].std(ddof=1):.4f}")

    print(f'\nmetrics saved to {os.path.join(args.out, "tcga_metrics.csv")}')


if __name__ == '__main__':
    main()
