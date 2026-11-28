import numpy as np


def fit_predict(X_train, y_train, X_new):
    """GBLUP genomic prediction for grain yield.

    Trains a genomic best linear unbiased prediction model on the supplied
    training individuals and predicts the supplied new individuals.  Markers
    are standardized with training statistics, a VanRaden-style genomic
    relationship matrix is built from the standardized marker matrix, and a
    shrinkage parameter tuned for cross-family (new biparental cross)
    generalization is applied.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()

    # Standardize markers using training statistics only.
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd == 0] = 1.0
    Xtr = (X_train - mu) / sd
    Xte = (X_new - mu) / sd

    p = Xtr.shape[1]
    # Genomic relationship matrix (crossproduct of standardized markers).
    G = Xtr @ Xtr.T / p
    n = G.shape[0]
    G += np.eye(n) * 1e-4  # numerical stability

    # Shrinkage tuned for generalization to new (unrelated) families.
    lam = 0.15
    yc = y_train - y_train.mean()
    alpha = np.linalg.solve(G + lam * np.eye(n), yc)

    Kte = Xte @ Xtr.T / p
    return Kte @ alpha + y_train.mean()
