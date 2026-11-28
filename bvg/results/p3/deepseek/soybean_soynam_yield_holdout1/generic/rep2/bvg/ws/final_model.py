import numpy as np


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction via GBLUP for predicting lines from new biparental families.

    Markers are standardized, a genomic relationship matrix is built on the
    training set, and a ridge-regularized (GBLUP) mixed model is fit. A
    relatively strong regularization (lambda=0.5) is used because prediction
    is intended for individuals from families not represented in training,
    where only broadly shared additive effects generalize.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    lam = 0.5

    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd == 0] = 1.0

    Xtr = (X_train - mu) / sd
    Xte = (X_new - mu) / sd

    p = Xtr.shape[1]
    G = (Xtr @ Xtr.T) / p
    K = G + lam * np.eye(G.shape[0])

    ybar = y_train.mean()
    alpha = np.linalg.solve(K, y_train - ybar)

    Gcross = (Xte @ Xtr.T) / p
    return ybar + Gcross @ alpha
