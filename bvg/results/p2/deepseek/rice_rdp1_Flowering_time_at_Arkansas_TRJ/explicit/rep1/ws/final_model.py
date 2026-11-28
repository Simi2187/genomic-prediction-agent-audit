import numpy as np
from scipy.linalg import cho_factor, cho_solve


def fit_predict(X_train, y_train, X_new):
    """GBLUP genomic prediction (ridge regression on standardized dosages)."""
    X_train = np.asarray(X_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)
    y_train = np.asarray(y_train, dtype=float).ravel()

    mu = X_train.mean(axis=0)
    Xtr = X_train - mu
    Xte = X_new - mu
    sd = Xtr.std(axis=0)
    sd[sd == 0] = 1.0
    Xtr = Xtr / sd
    Xte = Xte / sd

    p = Xtr.shape[1]
    ymu = y_train.mean()
    ytr = y_train - ymu

    lam = 1.0
    K = Xtr @ Xtr.T / p
    n = K.shape[0]
    A = K + lam * np.eye(n)
    alpha = cho_solve(cho_factor(A), ytr)

    Kte = Xte @ Xtr.T / p
    return Kte @ alpha + ymu
