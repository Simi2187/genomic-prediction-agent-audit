
import numpy as np
from scipy.linalg import eigh

def fit_predict(X_train, y_train, X_new):
    """GBLUP genomic prediction.

    Builds a genomic relationship matrix from standardized SNP markers and
    fits a ridge-regression (BLUP) model with the shrinkage parameter chosen
    by maximizing the (restricted) Gaussian log-likelihood on the training set.
    Returns predictions for X_new.
    """
    X_train = np.asarray(X_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)
    y_train = np.asarray(y_train, dtype=float)

    # Standardize markers using training allele frequencies
    p = X_train.mean(axis=0)
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    scale = np.sqrt(2.0 * p * (1.0 - p))
    Ztr = (X_train - 2.0 * p) / scale
    Znew = (X_new - 2.0 * p) / scale

    M = Ztr.shape[1]
    # Genomic relationship matrices
    Gtr = (Ztr @ Ztr.T) / M
    Gnew = (Znew @ Ztr.T) / M

    mu = y_train.mean()
    yc = y_train - mu
    n = len(y_train)

    # Eigendecomposition for fast lambda search (G is symmetric PSD)
    w, V = eigh(Gtr)
    w = np.clip(w, 1e-8, None)
    Vty = V.T @ yc

    lam_grid = np.logspace(-2, 3, 50)
    best_ll = -np.inf
    best_lam = 1.0
    for lam in lam_grid:
        d = w + lam
        a = Vty / d
        ll = -0.5 * (np.sum(np.log(d)) + np.sum(Vty * a))
        if ll > best_ll:
            best_ll = ll
            best_lam = lam

    alpha = V @ (Vty / (w + best_lam))
    pred = mu + Gnew @ alpha
    return pred
