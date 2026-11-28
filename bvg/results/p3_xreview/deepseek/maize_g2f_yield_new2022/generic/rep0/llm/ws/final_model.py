
import numpy as np


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction via GBLUP (genomic BLUP) using a VanRaden-style GRM.

    X_train, X_new: numpy arrays (n_samples, n_markers) coded 0/1/2.
    y_train: numpy array of phenotypes.
    Returns predictions for X_new.

    Marker centering/scaling use training statistics; the genomic relationship
    matrix is built from standardized markers and a ridge penalty (lambda) is
    applied on its diagonal (GBLUP = ridge regression on SNP effects).
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    mu = X_train.mean(axis=0, keepdims=True)
    sd = X_train.std(axis=0, keepdims=True)
    sd[sd == 0] = 1.0
    Ztr = (X_train - mu) / sd
    Znew = (X_new - mu) / sd

    p = Ztr.shape[1]
    GRM_tr = (Ztr @ Ztr.T) / p
    GRM_new = (Znew @ Ztr.T) / p

    lam = 0.3
    ytr_mean = y_train.mean()
    yc = y_train - ytr_mean

    A = GRM_tr + lam * np.eye(GRM_tr.shape[0])
    try:
        alpha = np.linalg.solve(A, yc)
    except np.linalg.LinAlgError:
        alpha = np.linalg.lstsq(A, yc, rcond=None)[0]

    return GRM_new @ alpha + ytr_mean
