import numpy as np


def fit_predict(X_train, y_train, X_new):
    """GBLUP genomic prediction for hybrid yield.

    X_train / X_new: (n x p) arrays of 0/1/2 SNP marker genotypes.
    y_train: (n,) environment-adjusted yield values.
    Trains a fresh model on (X_train, y_train) and returns predictions for X_new.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    mu = X_train.mean(axis=0)
    Xtr = X_train - mu
    Xte = X_new - mu

    p = Xtr.shape[1]
    # Genomic relationship matrices (VanRaden-style, marker-scaled)
    Gtr = Xtr @ Xtr.T / p
    Gte = Xte @ Xtr.T / p

    # Ridge penalty on the training G matrix (GBLUP)
    lam = 0.1
    n = Xtr.shape[0]
    A = Gtr + lam * np.eye(n)

    ybar = y_train.mean()
    alpha = np.linalg.solve(A, y_train - ybar)
    return ybar + Gte @ alpha
