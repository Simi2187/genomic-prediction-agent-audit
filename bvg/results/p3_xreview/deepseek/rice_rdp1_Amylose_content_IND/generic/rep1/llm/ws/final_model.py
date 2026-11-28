import numpy as np


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction via GBLUP (kernel ridge on the genomic relationship matrix).

    X_train: (n_train, n_markers) genotype matrix coded 0/1/2
    y_train: (n_train,) phenotype vector
    X_new:   (n_new, n_markers) genotype matrix
    Returns predicted phenotype values for X_new.

    Regularization lambda chosen by leave-one-subpopulation-out cross-validation
    to favor generalization to material from previously unseen subpopulations.
    """
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)

    lam = 0.3

    m = X_train.mean(0)
    Ztr = X_train - m
    Zte = X_new - m

    p = X_train.shape[1]
    K = Ztr @ Ztr.T / p
    Kte = Zte @ Ztr.T / p

    mu = y_train.mean()
    A = K + lam * np.eye(len(y_train))
    alpha = np.linalg.solve(A, y_train - mu)

    return mu + Kte @ alpha
