import numpy as np
from numpy.linalg import solve

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Additive GBLUP: center markers by allele frequency, scale columns
    p = X_train.mean(axis=0) / 2.0
    Ztr = X_train - 2.0 * p
    Zne = X_new - 2.0 * p
    sd = Ztr.std(axis=0)
    sd[sd == 0] = 1.0
    Ztr = Ztr / sd
    Zne = Zne / sd

    m = Ztr.shape[1]
    Ktr = (Ztr @ Ztr.T) / m
    Kte = (Zne @ Ztr.T) / m

    # Ridge penalty chosen for robustness under forward-in-time (new-cohort) prediction
    lam = 1.0
    mu = y_train.mean()
    A = Ktr + lam * np.eye(Ktr.shape[0])
    alpha = solve(A, y_train - mu)
    return mu + Kte @ alpha
