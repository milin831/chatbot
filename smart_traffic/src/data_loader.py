import numpy as np
import torch
from torch.utils.data import Dataset

class TrafficDataset(Dataset):
    def __init__(self, data, in_len=12, out_len=12):
        self.data = data
        self.in_len = in_len
        self.out_len = out_len
        self.total_len = in_len + out_len

    def __len__(self):
        return len(self.data) - self.total_len

    def __getitem__(self, idx):
        X = self.data[idx : idx + self.in_len]
        Y = self.data[idx + self.in_len : idx + self.total_len]
        return torch.tensor(X, dtype=torch.float32), torch.tensor(Y, dtype=torch.float32)
