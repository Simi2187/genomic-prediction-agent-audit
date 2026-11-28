import numpy as np


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction via GBLUP (ridge on the genomic relationship matrix).

    A genomic relationship matrix with a conservative heritability ratio
    shrinks marker effects, which generalizes more robustly across genetic
    groups than lightly-regularized marker regression. Predictions are on
    the original phenotype scale (test data are not centered).
    """
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)

    valid = ~np.isnan(y_train)
    X_train = X_train[valid]
    y_train = y_train[valid]

    # MAF filter computed on training data
    maf = np.minimum(X_train.mean(0), 2.0 - X_train.mean(0)) / 2.0
    keep = maf > 0.05
    if keep.sum() < 10:
        keep = np.ones(X_train.shape[1], dtype=bool)
    Xtr = X_train[:, keep]
    Xte = X_new[:, keep]

    # Standardize using training statistics
    mu = Xtr.mean(0)
    sd = Xtr.std(0)
    sd[sd < 1e-8] = 1e-8
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd

    # Genomic relationship matrix and ridge solve
    G = Xtr @ Xtr.T / Xtr.shape[1]
    h2 = 0.5
    lam = (1.0 - h2) / h2
    n = G.shape[0]
    K = G + lam * np.eye(n)
    yc = y_train - y_train.mean()
    alpha = np.linalg.solve(K, yc)

    Gte = Xte @ Xtr.T / Xtr.shape[1]
    return y_train.mean() + Gte @ alpha
