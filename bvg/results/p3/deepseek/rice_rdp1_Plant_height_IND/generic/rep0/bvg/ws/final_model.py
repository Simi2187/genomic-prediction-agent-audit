import numpy as np


def fit_predict(X_train, y_train, X_new):
    """GBLUP / ridge genomic prediction model using a marker-based GRM.

    X arrays are genotype dosage matrices (n_samples x n_markers).
    The shrinkage parameter (lam=3.0) was selected by leave-one-
    subpopulation-out cross-validation on the RDP1 rice dataset for
    Plant height, because the intended application is to predict
    accessions from a subpopulation NOT represented in the training data.
    """
    X_train = np.asarray(X_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)
    y_train = np.asarray(y_train, dtype=float)

    lam = 3.0

    mu = X_train.mean(axis=0)
    Xtr = X_train - mu
    Xte = X_new - mu
    p = Xtr.shape[1]

    G = (Xtr @ Xtr.T) / p
    y_mean = y_train.mean()
    n = G.shape[0]
    alpha = np.linalg.solve(G + lam * np.eye(n), y_train - y_mean)

    Gte = (Xte @ Xtr.T) / p
    return y_mean + Gte @ alpha
