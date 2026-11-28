
import numpy as np


def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # VanRaden genomic relationship matrix using training allele frequencies
    p = X_train.mean(axis=0) / 2.0
    Ztr = X_train - 2.0 * p
    Znew = X_new - 2.0 * p
    denom = 2.0 * np.sum(p * (1.0 - p))
    if denom <= 0:
        denom = 1.0
    Gtr = (Ztr @ Ztr.T) / denom
    Gnew = (Znew @ Ztr.T) / denom

    # Fixed moderate ridge penalty (robust for cross-population extrapolation)
    lam = 0.5
    K = Gtr + lam * np.eye(len(y_train))
    alpha = np.linalg.solve(K, y_train - y_train.mean())
    return Gnew @ alpha + y_train.mean()
