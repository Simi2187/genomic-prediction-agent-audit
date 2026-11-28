import numpy as np


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction via GBLUP (ridge on centered marker dosages).

    GBLUP is a whole-genome regression that models the genomic relationship
    matrix, providing implicit population-structure correction, which is the
    appropriate approach when predictions are made for new material from
    (possibly) different genetic groups.

    X arrays are genotype dosage matrices (n_samples x n_markers); y_train is
    a 1-D array of phenotypes. The shrinkage parameter (lambda=0.3) was
    selected by repeated 5-fold cross-validation on the RDP1 rice dataset.
    """
    X_train = np.asarray(X_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)
    y_train = np.asarray(y_train, dtype=float)

    lam = 0.3

    mu = X_train.mean(axis=0)
    Xtr = X_train - mu
    Xte = X_new - mu
    p = Xtr.shape[1]

    # genomic relationship matrix among training individuals
    G = Xtr @ Xtr.T / p
    y_mean = y_train.mean()
    alpha = np.linalg.solve(G + lam * np.eye(G.shape[0]), y_train - y_mean)

    # relationship between new individuals and training individuals
    Gte = Xte @ Xtr.T / p
    return y_mean + Gte @ alpha
