import numpy as np
from numpy.linalg import solve
from scipy.optimize import minimize_scalar

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    n = X_train.shape[0]

    p = X_train.mean(axis=0) / 2.0
    denom = 2.0 * np.sum(p * (1.0 - p))
    if denom <= 0:
        denom = 1.0

    Ztr = X_train - 2.0 * p
    Znew = X_new - 2.0 * p
    G = (Ztr @ Ztr.T) / denom
    scale = np.diag(G).mean()
    if scale <= 0:
        scale = 1.0
    G = G / scale

    def prof_negll(loglam):
        lam = np.exp(loglam)
        A = G + lam * np.eye(n)
        sign, logdet = np.linalg.slogdet(A)
        if sign <= 0:
            return 1e10
        Ainv_y = solve(A, y_train)
        s2g = (y_train @ Ainv_y) / n
        if s2g <= 0:
            return 1e10
        return 0.5 * (n * np.log(s2g) + logdet + n)

    try:
        res = minimize_scalar(prof_negll, bounds=(np.log(0.01), np.log(100)), method="bounded")
        lam = float(np.exp(res.x))
    except Exception:
        lam = 1.0

    alpha = solve(G + lam * np.eye(n), y_train)
    G_new_tr = (Znew @ Ztr.T) / denom / scale
    return G_new_tr @ alpha
