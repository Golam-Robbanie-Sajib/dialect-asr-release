"""The variety gate: a linear classifier on pooled hidden states of the frozen encoder."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def fit_linear(X, y, n_classes, epochs=400, lr=1e-2, wd=1e-3, seed=0):
    """Class-weighted softmax regression on standardised features. Returns (linear layer, mean, std)."""
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(y)
    weight = torch.tensor(len(y) / (n_classes * np.bincount(y, minlength=n_classes)), dtype=torch.float32)
    lin = nn.Linear(X.shape[1], n_classes)
    opt = torch.optim.Adam(lin.parameters(), lr=lr, weight_decay=wd)
    for _ in range(epochs):
        opt.zero_grad()
        F.cross_entropy(lin(Xt), yt, weight=weight).backward()
        opt.step()
    return lin, mu, sd


@torch.no_grad()
def proba(clf, X):
    lin, mu, sd = clf
    return lin(torch.tensor((X - mu) / sd, dtype=torch.float32)).softmax(-1).numpy()


def balanced_accuracy(y, p, n_classes):
    return float(np.mean([(p[y == c] == c).mean() for c in range(n_classes)]))


def confusion(y, p, n_classes):
    return [[int(((y == a) & (p == b)).sum()) for b in range(n_classes)] for a in range(n_classes)]


def summary(y, p, n_classes):
    return {
        "acc": float((p == y).mean()),
        "balanced": balanced_accuracy(y, p, n_classes),
        "confusion": confusion(y, p, n_classes),
    }


def save_gate(path, clf, labels, layer, pooling="mean+std"):
    """layer is counted from 1, as in the paper."""
    lin, mu, sd = clf
    torch.save(
        {
            "labels": labels,
            "layer": layer,
            "pooling": pooling,
            "state": lin.state_dict(),
            "mu": torch.as_tensor(mu),
            "sd": torch.as_tensor(sd),
        },
        path,
    )


def load_gate(path):
    g = torch.load(path, weights_only=True)
    lin = nn.Linear(len(g["mu"]), len(g["labels"]))
    lin.load_state_dict(g["state"])
    return (lin, g["mu"].numpy(), g["sd"].numpy()), g
