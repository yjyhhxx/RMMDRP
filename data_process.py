import numpy as np
import pandas as pd
import torch.utils.data as Data
import torch
from pandas.tests.io.json.test_ujson import orient
from sklearn.model_selection import KFold
from sklearn.model_selection import train_test_split
import random

class my_dataloader(Data.Dataset):
    def __init__(self, drug_data, expression, mutation, methylation, pair, position,missing_ratio):
        'Initialization'
        self.pair = pair
        self.drug_data = drug_data
        self.expression = expression
        self.mutation = mutation
        self.methylation = methylation
        self.position = position

    def __len__(self):
        'Denotes the total number of samples'
        return len(self.position)

    # def __getitem__(self, index):
    #     'Generates one sample of data'
    #     index = self.pair[self.position[index]]
    #     drug_data = [self.drug_data[index[1]]]
    #     expression = self.expression[index[0]]
    #     mutation = self.mutation[index[0]]
    #     methylation = self.methylation[index[0]]
    #     label = index[2]
    #     return drug_data, expression, mutation, methylation,label
    def __getitem__(self, index):
        'Generates one sample of data'
        pos = self.position[index]
        pair_item = self.pair[pos]
        drug_data = [self.drug_data[pair_item[1]]]
        expression = self.expression[pair_item[0]]
        mutation = self.mutation[pair_item[0]]
        methylation = self.methylation[pair_item[0]]
        label = pair_item[2]

        return drug_data, expression, mutation, methylation, label

def collate_fn(batch):

    fp1 = torch.stack([i[0][0]  for i in batch], 0)
    drug_data = fp1
    exp = torch.stack([i[1] for i in batch], 0)
    mut = torch.stack([i[2] for i in batch], 0)
    methy = torch.stack([i[3] for i in batch], 0)
    label = torch.tensor([i[4] for i in batch], dtype=torch.float32)
    return [drug_data, exp, mut, methy,label]


def data_process(drug_feature, mut_feature, exp_feature, methy_feature, pair, cellline_id, drug_id,split_method = 'warmstart'):
    # cell_line drug ic50 pairs
    cellline_id.sort()
    drug_id.sort()
    # 生成字典cell和drug的index字典，形如{'ACH-000001':0,'ACH-000002':1},{'864':0}
    cell_map = list(zip(cellline_id, list(range(len(cellline_id)))))
    drug_map = list(zip(drug_id, list(range(len(drug_id)))))
    cell_dict = {i[0]: i[1] for i in cell_map}
    drug_dict = {i[0]: i[1] for i in drug_map}

    # 生成样本的index all_pairs = [cell_index,drug_index,label],pairs = [cell,drug,label]
    all_pairs = []
    for i in pair:
        all_pairs.append([cell_dict[i[0]], drug_dict[i[1]], i[2]])

    # drug_data {cid:[emb]}
    ordered_drug_feature = {cid: drug_feature[int(cid)] for cid in drug_id}
    # ordered_drug_feature = {cid: drug_feature[int(float(cid))] for cid in drug_id}
    drug_data = torch.tensor(np.array(list(ordered_drug_feature.values())), dtype=torch.float32)

    # # drug_smiles
    # ordered_drug_smiles = {cid: drug_smiles[float(cid)] for cid in drug_id}

    # cell lines feature
    # mutation expression methylation
    mutation = mut_feature.loc[cellline_id]
    expression = exp_feature.loc[cellline_id]
    methylation = methy_feature.loc[cellline_id]

    mutation = torch.from_numpy(np.array(mutation, dtype='float32'))
    expression = torch.from_numpy(np.array(expression, dtype='float32'))
    methylation = torch.from_numpy(np.array(methylation, dtype='float32'))

    # compile train and test
    params = {'batch_size': 128,
              'shuffle': True,
              'num_workers': 0,
              'drop_last': False,
              'collate_fn': collate_fn}
    # index 分割方式
    if split_method == 'warmstart':
        train_index, temp_index = train_test_split(range(len(pair)), test_size=0.2)
        val_index, test_index = train_test_split(temp_index, test_size=0.5)
    if split_method == 'independent':
        indepedent_index = range(len(pair))
        indepedent_set = Data.DataLoader(
            my_dataloader(drug_data, expression, mutation, methylation, all_pairs, indepedent_index,missing_ratio = 0),
            **params)
        return indepedent_set

    if split_method == 'cellcoldstart':
        cell_index = list(cell_dict.values())
        train_cell_index,temp_cell_index = train_test_split(range(len(cell_index)),test_size=0.2)
        val_cell_index, test_cell_index = train_test_split(temp_cell_index, test_size=0.5)
        train_index = []
        val_index = []
        test_index = []
        for i in range(len(all_pairs)):
            if all_pairs[i][0] in train_cell_index:
                train_index.append(i)
            if all_pairs[i][0] in val_cell_index:
                val_index.append(i)
            if all_pairs[i][0] in test_cell_index:
                test_index.append(i)

    if split_method == 'drugcoldstart':
        drug_index = list(drug_dict.values())
        train_drug_index,temp_drug_index = train_test_split(range(len(drug_index)),test_size=0.2)
        val_drug_index, test_drug_index = train_test_split(temp_drug_index, test_size=0.5)
        train_index = []
        val_index = []
        test_index = []
        for i in range(len(all_pairs)):
            if all_pairs[i][1] in train_drug_index:
                train_index.append(i)
            if all_pairs[i][1] in val_drug_index:
                val_index.append(i)
            if all_pairs[i][1] in test_drug_index:
                test_index.append(i)
    if split_method == 'drugcellcoldstart':
        # 获取所有细胞系和药物的唯一ID
        cell_index = list(cell_dict.values())
        drug_index = list(drug_dict.values())

        # 划分细胞系：train(80%), val(10%), test(10%)
        train_cell_index, temp_cell_index = train_test_split(range(len(cell_index)), test_size=0.2)
        val_cell_index, test_cell_index = train_test_split(temp_cell_index, test_size=0.5)

        # 划分药物：train(80%), val(10%), test(10%)
        train_drug_index, temp_drug_index = train_test_split(range(len(drug_index)), test_size=0.2)
        val_drug_index, test_drug_index = train_test_split(temp_drug_index, test_size=0.5)

        # 初始化索引列表
        train_index = []
        val_index = []
        test_index = []

        # 遍历所有药物-细胞系对
        for i in range(len(all_pairs)):
            cell_id = all_pairs[i][0]  # 细胞系ID
            drug_id = all_pairs[i][1]  # 药物ID
            if cell_id in train_cell_index and drug_id in train_drug_index:
                train_index.append(i)

            elif cell_id in val_cell_index and drug_id in val_drug_index:
                val_index.append(i)

            elif cell_id in test_cell_index and drug_id in test_drug_index:
                test_index.append(i)

    train_set=Data.DataLoader(my_dataloader(drug_data, expression, mutation, methylation,all_pairs, train_index,missing_ratio = 0),
            **params)
    test_set= Data.DataLoader(my_dataloader(drug_data, expression, mutation, methylation, all_pairs, test_index,missing_ratio=0),
            **params)
    val_set= Data.DataLoader(my_dataloader(drug_data, expression, mutation, methylation,all_pairs, val_index,missing_ratio=0),
            **params)
    return train_set, test_set, val_set

