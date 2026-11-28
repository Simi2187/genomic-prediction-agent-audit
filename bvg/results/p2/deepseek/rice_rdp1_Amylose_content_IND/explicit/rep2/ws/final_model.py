import numpy as np


def fit_predict(X_train, y_train, X_new):
    """GBLUP genomic prediction.

    Builds a genomic relationship matrix (GRM) from mean-centered marker
    genotypes, fits a ridge-penalized mixed model (equivalent to GBLUP / ridge
    regression on the marker matrix), and predicts new individuals through
    their genomic relationship to the training set.
    """
    X_train = np.asarray(X_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)
    y_train = np.asarray(y_train, dtype=float)

    mu = y_train.mean()
    p = X_train.mean(axis=0)
    Z = X_train - p
    m = Z.shape[1]
    G = Z @ Z.T / m

    lam = 0.5
    n = G.shape[0]
    a = np.linalg.solve(G + lam * np.eye(n), y_train - mu)

    G_new = (X_new - p) @ Z.T / m
    return mu + G_new @ a
