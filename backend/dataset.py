import numpy as np
import torch

data = np.memmap("cifar-10-batches-bin/test_batch.bin", "uint8", "r").reshape(-1, 3073)
mean = torch.tensor([0.4914, 0.4822, 0.4465])[:, None, None]
std = torch.tensor([0.2023, 0.1994, 0.2010])[:, None, None]


def inputs(ids):
    return (torch.tensor(data[ids, 1:].reshape(-1, 3, 32, 32)) / 255 - mean) / std
