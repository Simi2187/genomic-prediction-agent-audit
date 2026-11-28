import numpy as np


def fit_predict(X_train, y_train, X_new):
    """GBLUP genomic prediction using a VanRaden genomic relationship matrix.

    Hyperparameter (ridge shrinkage lambda=0.15) was selected by 5-fold
    cross-validation holding out whole families, matching the intended use of
    predicting lines from new biparental families not present in the training data.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()
    X_new = np.asarray(X_new, dtype=np.float64)

    mu = y_train.mean()
    yc = y_train - mu
    n = X_train.shape[0]

    # Allele frequencies from training data
    freq = X_train.mean(axis=0) / 2.0
    Ztr = X_train - 2.0 * freq
    Znew = X_new - 2.0 * freq
    denom = 2.0 * np.sum(freq * (1.0 - freq))
    if denom <= 0:
        denom = 1.0

    G_train = (Ztr @ Ztr.T) / denom
    G_cross = (Znew @ Ztr.T) / denom

    lam = 0.15
    alpha = np.linalg.solve(G_train + lam * np.eye(n), yc)
    return G_cross @ alpha + mu
