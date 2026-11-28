import numpy as np


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction of Amylose content via GBLUP (kernel ridge with a
    linear / genomic-relationship-matrix kernel).

    Designed for cross-population prediction: the model predicts an unseen
    genetic group through its genomic relatedness to the training individuals.
    SNPs are centered using training means; K = X X^T / p. Regularization
    lambda was tuned by leave-one-subpopulation-out cross-validation on the
    rice RDP1 dataset (per-held-out-subpopulation correlation).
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

    lam = 1.0
    A = K + lam * np.eye(K.shape[0])
    ym = y_train.mean()
    alpha = np.linalg.solve(A, y_train - ym)
    return ym + Kte @ alpha
