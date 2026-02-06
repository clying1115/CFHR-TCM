import pandas as pd
import torch
import numpy as np
from sklearn.model_selection import train_test_split
from script.tools import *


def process_dataset_tcm(dev_ratio, test_ratio, batch_size):
    tcm = pd.read_csv('data/TCM1.csv')
    data_amount = tcm.shape[0]

    sym_dim = 390
    herb_dim = max([max(eval(row)) if eval(row) else 0 for row in tcm["草药"]]) + 1

    index_list = list(range(data_amount))
    x_train, x_test = train_test_split(
        index_list,
        test_size=(dev_ratio + test_ratio),
        shuffle=False,
        random_state=2022
    )

    sym_array = np.zeros((data_amount, sym_dim))
    herb_array = np.zeros((data_amount, herb_dim))

    for i in range(data_amount):
        sym_idx = [x for x in eval(tcm.iloc[i, 0]) if x < sym_dim]
        herb_idx = eval(tcm.iloc[i, 1])

        sym_array[i, sym_idx] = 1
        herb_array[i, herb_idx] = 1

    x_train = [i for i in x_train if herb_array[i].sum() > 0]
    x_test  = [i for i in x_test  if herb_array[i].sum() > 0]

    sym_train = sym_array[x_train]
    herb_train = herb_array[x_train]

    co_matrix = np.dot(sym_train.T, herb_train)

    N = sym_train.shape[0]

    p_ij = co_matrix / N + 1e-10
    p_i = (sym_train.sum(axis=0) / N).reshape(-1, 1) + 1e-10
    p_j = (herb_train.sum(axis=0) / N).reshape(1, -1) + 1e-10

    PMI = np.log(p_ij) - np.log(p_i) - np.log(p_j)
    PMI = np.maximum(PMI, 0)
    PMI = np.log1p(PMI)
    PMI = (PMI - PMI.min()) / (PMI.max() - PMI.min() + 1e-10)

    np.save("data/sym_herb_pmi.npy", PMI)

    sym_interact_feature = np.dot(sym_array, PMI)
    sym_array_aug = np.concatenate([sym_array, sym_interact_feature], axis=1)

    train_dataset = PreDatasetPTM2(sym_array_aug[x_train], herb_array[x_train])
    test_dataset  = PreDatasetPTM2(sym_array_aug[x_test],  herb_array[x_test])

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size)
    test_loader  = torch.utils.data.DataLoader(test_dataset,  batch_size=batch_size)

    return x_train, x_test, train_loader, test_loader, [sym_array_aug.shape[1], herb_dim]
