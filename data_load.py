import pickle
import numpy as np
import pandas as pd

def dataload(**cfg):
    response = cfg['path']['response']
    mutation = cfg['path']['mutation']
    methylation = cfg['path']['methylation']
    expression = cfg['path']['expression']
    drug_fpFile_morgan = cfg['path']['morgan']

    # response load cell_line-drug pairs
    response = pd.read_csv(response, index_col=0)
    drug_key = response.columns.values
    # pair [depmap_id pubchem_id Ln_ic50]
    pair = []
    for index, row in response.iterrows():
        for i in drug_key:
            if np.isnan(row[i]) == False:
                pair.append([index, i, row[i]])

    # cell_lines load
    mut_feature = pd.read_csv(mutation, index_col=0)
    exp_feature = pd.read_csv(expression, index_col=0)
    methy_feature = pd.read_csv(methylation, index_col=0)

    # drug
    with open(drug_fpFile_morgan, 'rb') as f:
        morgan_fp = pickle.load(f)
    drug_feature = morgan_fp
    return drug_feature, mut_feature, exp_feature, methy_feature,pair, response.index.values, response.columns.values

