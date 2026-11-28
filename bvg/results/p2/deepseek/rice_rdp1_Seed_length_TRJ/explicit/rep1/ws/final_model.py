import numpy as np


def fit_predict(X_train, y_train, X_new):
    """GBLUP genomic prediction using a vanRaden genomic relationship matrix.

    X_train, X_new: genotype matrices coded 0/1/2 (n x m).
    y_train: phenotype vector for X_train.
    Returns predictions for X_new. Trains a fresh model on each call.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()
    X_new = np.asarray(X_new, dtype=np.float64)

    p = X_train.mean(axis=0) / 2.0
    Z = X_train - 2.0 * p
    Zn = X_new - 2.0 * p

    denom = 2.0 * np.sum(p * (1.0 - p))
    ybar = y_train.mean()
    if not np.isfinite(denom) or denom <= 0:
        return np.full(X_new.shape[0], ybar)

    K = (Z @ Z.T) / denom
    Kne = (Zn @ Z.T) / denom

    n = len(y_train)
    lam = 1.0
    A = K + lam * np.eye(n)
    try:
        alpha = np.linalg.solve(A, y_train - ybar)
    except np.linalg.LinAlgError:
        alpha = np.linalg.lstsq(A, y_train - ybar, rcond=None)[0]
    return ybar + Kne @ alpha
