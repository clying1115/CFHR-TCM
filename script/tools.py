import sys
import numpy as np
import torch

class Para(object):
    def __init__(self, lr, rec, drop, batch_size, epoch, dev_ratio, test_ratio, embedding_dim, alpha1, alpha2, alpha3):
        self.lr = lr
        self.rec = rec
        self.drop = drop
        self.batch_size = batch_size
        self.epoch = epoch
        self.dev_ratio = dev_ratio
        self.test_ratio = test_ratio
        self.embedding_dim = embedding_dim
        self.alpha1 = alpha1
        self.alpha2 = alpha2
        self.alpha3 = alpha3

class Logger(object):
    def __init__(self, filename="Default.log"):
        self.terminal = sys.stdout
        self.log = open(filename, "w")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        pass

class EarlyStopping:
    def __init__(self, patience=7, verbose=False, delta=0, path='checkpoint.pt', trace_func=print):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.val_loss_min = np.Inf
        self.delta = delta
        self.path = path
        self.trace_func = trace_func

    def __call__(self, val_loss, model):
        score = -val_loss
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            self.trace_func(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(val_loss, model)
            self.counter = 0

    def save_checkpoint(self, val_loss, model):
        if self.verbose:
            self.trace_func(
                f'Validation loss decreased ({self.val_loss_min:.6f} --> {val_loss:.6f}).  Saving model ...')
        torch.save(model.state_dict(), self.path)
        self.val_loss_min = val_loss

class PreDatasetPTM2(torch.utils.data.Dataset):
    def __init__(self, a, b):
        self.S_array, self.H_array = a, b

    def __getitem__(self, idx):
        sid = self.S_array[idx]
        hid = self.H_array[idx]
        return sid, hid

    def __len__(self):
        return self.S_array.shape[0]

