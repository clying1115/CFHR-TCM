from script.tools import *
from script.model import CFHRTCM
from script.dataloader import process_dataset_tcm
from script.training_and_testing import training_and_testing
import torch
import numpy as np
import sys
import time


def main():
    params = Para(lr=1e-4, rec=7e-3, drop=0.0, batch_size=32, epoch=100, dev_ratio=0.0, test_ratio=0.2, embedding_dim=64,
        alpha1=1.0, alpha2=1.0, alpha3=1.0)
    out_name = 'CFHRTCM'
    sys.stdout = Logger(f'log/{out_name}_log.txt')

    seed = 2022
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)

    x_train, x_test, train_loader, test_loader, data_len = process_dataset_tcm(params.dev_ratio, params.test_ratio, params.batch_size)
    model = CFHRTCM(params.batch_size, params.embedding_dim, data_len)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    criterion = torch.nn.BCEWithLogitsLoss(reduction="sum")
    optimizer = torch.optim.Adam(model.parameters(), lr=params.lr, weight_decay=params.rec)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.8)

    test_result = training_and_testing(
        model, x_train, x_test, train_loader, test_loader, params, optimizer, criterion, scheduler)
    test_result.to_excel(f"result/{out_name}_result.xlsx", index=False)

    print(time.strftime("%Y-%m-%d-%H_%M_%S", time.localtime()))
    print(f'-- {out_name} Finished! --')


if __name__ == '__main__':
    main()

