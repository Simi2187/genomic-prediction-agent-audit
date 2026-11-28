import numpy as np


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction via GBLUP (ridge regression on the genomic relationship matrix).

    Parameters
    ----------
    X_train : (n_train, n_markers) genotype matrix, coded 0/1/2.
    y_train : (n_train,) phenotype vector.
    X_new   : (n_new, n_markers) genotype matrix for new material.

    Returns
    -------
    numpy array of predictions for X_new.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Standardize markers using TRAIN statistics only (avoid leakage)
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd == 0] = 1.0
    Ztr = (X_train - mu) / sd
    Zte = (X_new - mu) / sd

    n, p = Ztr.shape
    y_mean = y_train.mean()
    yc = y_train - y_mean

    # Genomic relationship matrix (linear kernel) and GBLUP dual solution.
    # lambda tuned for cross-population transferability (leave-one-subpopulation-out CV).
    G = (Ztr @ Ztr.T) / p
    lam = 0.75
    alpha = np.linalg.solve(G + lam * np.eye(n), yc)

    # Cross-covariance between test and train individuals
    Gte = (Zte @ Ztr.T) / p
    pred = y_mean + Gte @ alpha
    return pred
