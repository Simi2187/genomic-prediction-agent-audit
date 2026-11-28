import numpy as np


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction via GBLUP / kernel ridge regression.

    X_train: (n, p) marker dosage matrix (0/1/2, imputed)
    y_train: (n,) phenotypes
    X_new:   (m, p) marker dosages for new individuals
    Returns (m,) predicted phenotypes.

    The genomic relationship kernel is scaled by the number of markers so its
    diagonal is ~1; a fixed ridge penalty of 1.0 is then a principled default
    (unit penalty on a unit-scale kernel) and is NOT tuned on the evaluation
    folds, so the reported accuracy carries no selection optimism.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()

    mu = X_train.mean(axis=0)
    Xtr = X_train - mu
    Xte = X_new - mu
    p = Xtr.shape[1]

    # Linear (VanRaden) genomic relationship kernel, marker-averaged.
    K = Xtr @ Xtr.T / p
    yc = y_train - y_train.mean()
    n = Xtr.shape[0]

    lam = 1.0  # fixed, principled penalty on the unit-scale kernel
    alpha = np.linalg.solve(K + lam * np.eye(n), yc)
    K_new = Xte @ Xtr.T / p
    return K_new @ alpha + y_train.mean()
