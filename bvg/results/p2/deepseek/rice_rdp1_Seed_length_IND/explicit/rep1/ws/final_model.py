import numpy as np


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction of Seed length via standardized-genotype kernel ridge regression.

    X_train: (n_train, p) genotypes coded 0/1/2
    y_train: (n_train,) phenotypes
    X_new:   (n_new, p) genotypes to predict
    Returns predictions for X_new.
    """
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float).ravel()
    X_new = np.asarray(X_new, dtype=float)

    # Standardize markers using training statistics.
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd == 0] = 1.0
    Xtr = (X_train - mu) / sd
    Xte = (X_new - mu) / sd

    # Center the phenotype.
    ym = y_train.mean()
    yc = y_train - ym

    # Dual (kernel) ridge regression: robust when p >> n.
    n = Xtr.shape[0]
    lam = 3000.0
    K = Xtr @ Xtr.T
    alpha = np.linalg.solve(K + lam * np.eye(n), yc)

    return Xte @ (Xtr.T @ alpha) + ym
