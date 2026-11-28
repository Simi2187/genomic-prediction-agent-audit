
import numpy as np

def fit_predict(X_train, y_train, X_new):
    """gBLUP / kernel-ridge genomic prediction.

    X_train, X_new: (n, p) arrays of SNP genotypes coded 0/1/2.
    y_train: (n,) phenotype values.
    Returns predictions for X_new.
    """
    X_train = np.asarray(X_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)
    y_train = np.asarray(y_train, dtype=float)

    # Center markers using training means (also applied to X_new)
    mu = X_train.mean(axis=0, keepdims=True)
    Xtr = X_train - mu
    Xne = X_new - mu

    p = Xtr.shape[1]

    # Genomic relationship matrices
    G_tr = Xtr @ Xtr.T / p          # train x train
    G_ne = Xne @ Xtr.T / p          # new x train

    # Center phenotype
    y_mean = y_train.mean()
    yc = y_train - y_mean

    # Ridge penalty (chosen via leave-one-subpopulation-out validation)
    lam = 0.5
    n = G_tr.shape[0]
    A = G_tr + lam * np.eye(n)
    alpha = np.linalg.solve(A, yc)

    pred = G_ne @ alpha + y_mean
    return pred
