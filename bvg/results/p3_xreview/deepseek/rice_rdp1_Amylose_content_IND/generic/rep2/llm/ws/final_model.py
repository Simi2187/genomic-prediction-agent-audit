import numpy as np
from scipy.linalg import cho_factor, cho_solve


def _standardize(Xtr, Xte):
    mu = Xtr.mean(0)
    sd = Xtr.std(0)
    sd[sd == 0] = 1.0
    return (Xtr - mu) / sd, (Xte - mu) / sd


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction of rice Amylose content via GBLUP.

    Uses a linear (dot-product) genomic relationship kernel with strong ridge
    regularization, which extrapolates best to subpopulations not seen in training.
    X_train, X_new: numpy arrays (n_samples x n_markers) coded 0/1/2.
    y_train: numpy array of phenotype values.
    Returns: numpy array of predictions for X_new.
    """
    X_train = np.asarray(X_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)
    y_train = np.asarray(y_train, dtype=float).ravel()

    Xtr, Xte = _standardize(X_train, X_new)

    lam = 2.0
    G = Xtr @ Xtr.T / Xtr.shape[1]
    n = len(y_train)
    mu = y_train.mean()
    yc = y_train - mu
    c = cho_factor(G + lam * np.eye(n))
    alpha = cho_solve(c, yc)

    Gte = Xte @ Xtr.T / Xtr.shape[1]
    return mu + Gte @ alpha
