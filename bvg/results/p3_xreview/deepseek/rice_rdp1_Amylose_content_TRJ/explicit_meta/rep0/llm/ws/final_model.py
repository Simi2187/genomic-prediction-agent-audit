import numpy as np


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction via GBLUP (kernel ridge with a linear/GRM kernel).

    SNPs are centered using training means; the genomic relationship matrix
    K = X X^T / p is used as the kernel. Regularization lambda=0.2 was chosen
    by nested leave-one-subpopulation-out cross-validation on the rice RDP1
    dataset (lambda 0.05-0.2 performed comparably).
    """
    X_train = np.asarray(X_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)
    y_train = np.asarray(y_train, dtype=float)

    mu = X_train.mean(axis=0)
    Xtr_c = X_train - mu
    Xte_c = X_new - mu
    p = X_train.shape[1]

    K = Xtr_c @ Xtr_c.T / p
    Kte = Xte_c @ Xtr_c.T / p

    n = K.shape[0]
    lam = 0.2
    A = K + lam * np.eye(n)
    ym = y_train.mean()
    alpha = np.linalg.solve(A, y_train - ym)
    return ym + Kte @ alpha
