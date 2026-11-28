import numpy as np


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction via GBLUP (marker-based genomic relationship).

    Standardizes markers, builds a genomic relationship matrix on the
    training set, fits a ridge-regularized (GBLUP) mixed model, and
    predicts new individuals using the cross-kernel to the training set.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    lam = 0.035  # ridge / noise-to-signal ratio

    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd == 0] = 1.0

    Xtr = (X_train - mu) / sd
    Xte = (X_new - mu) / sd

    p = Xtr.shape[1]
    G = (Xtr @ Xtr.T) / p
    n = G.shape[0]
    K = G + lam * np.eye(n)

    ybar = y_train.mean()
    alpha = np.linalg.solve(K, y_train - ybar)

    Gcross = (Xte @ Xtr.T) / p
    return ybar + Gcross @ alpha
