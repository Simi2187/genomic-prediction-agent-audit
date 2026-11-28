import numpy as np
from scipy.linalg import cho_factor, cho_solve


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction of Amylose content via GBLUP.

    X_train, X_new: numpy arrays (n_samples x n_markers) coded 0/1/2.
    y_train: numpy array of phenotype values.
    Returns: numpy array of predictions for X_new.

    Markers are standardized using training-set statistics, a linear genomic
    relationship matrix G = ZZ'/m is formed, and a ridge-penalized (lambda)
    BLUP is solved. This additive model generalizes best across subpopulations.
    """
    X_train = np.asarray(X_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)
    y_train = np.asarray(y_train, dtype=float).ravel()

    mu = X_train.mean(0)
    sd = X_train.std(0)
    sd[sd == 0] = 1.0
    Ztr = (X_train - mu) / sd
    Zte = (X_new - mu) / sd

    lam = 0.25
    G = Ztr @ Ztr.T / Ztr.shape[1]
    n = len(y_train)
    ymu = y_train.mean()
    yc = y_train - ymu
    c = cho_factor(G + lam * np.eye(n))
    alpha = cho_solve(c, yc)

    G_new = Zte @ Ztr.T / Ztr.shape[1]
    return ymu + G_new @ alpha
