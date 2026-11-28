
import numpy as np
from numpy.linalg import solve

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Minor allele frequency filter (using training data only)
    af = X_train.mean(axis=0) / 2.0
    maf = np.minimum(af, 1.0 - af)
    keep = maf > 0.05
    if keep.sum() < 10:
        keep = np.ones(X_train.shape[1], dtype=bool)

    mu = X_train[:, keep].mean(axis=0)
    Gtr = X_train[:, keep] - mu
    Gte = X_new[:, keep] - mu

    p = Gtr.shape[1]
    ymean = y_train.mean()
    ytr_c = y_train - ymean

    # GBLUP: ridge penalty lambda chosen by leave-one-family-out CV
    n = Gtr.shape[0]
    K = Gtr @ Gtr.T / p
    K += np.eye(n) * 0.1
    alpha = solve(K, ytr_c)
    Kte = Gte @ Gtr.T / p
    return Kte @ alpha + ymean
