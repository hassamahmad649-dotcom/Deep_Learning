import torch


def dataset():
    weight = 0.7
    bias = 0.3

    start = 0
    end = 1
    step = 0.02

    X = torch.arange(start, end, step).unsqueeze(dim=1)

    y = weight * X + bias

    return X, y