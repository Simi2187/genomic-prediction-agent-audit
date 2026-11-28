import numpy as np
from sklearn.linear_model import RidgeCV

def _gblup(Xtr, ytr, Xte):
    Xtr_c = Xtr - Xtr.mean(axis=0)
    p = Xtr_c.shape[1]
    G = Xtr_c @ Xtr_c.T / p
    n = G.shape[0]
    ytr_c = ytr - ytr.mean()
    best = None
    for l in [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0]:
        A = G + l * np.eye(n)
        inv = np.linalg.inv(A)
        alpha = inv @ ytr_c
        res = ytr_c - G @ alpha
        trH = np.trace(G @ inv)
        gcv = np.mean(res ** 2) / (1 - trH / n) ** 2
        if best is None or gcv < best[0]:
            best = (gcv, l)
    lam = best[1]
    A = G + lam * np.eye(n)
    alpha = np.linalg.solve(A, ytr_c)
    Gte = (Xte - Xtr.mean(axis=0)) @ Xtr_c.T / p
    return Gte @ alpha + ytr.mean()

def _ridge(Xtr, ytr, Xte):
    m = RidgeCV(alphas=[100, 300, 1000, 3000, 10000, 30000])
    m.fit(Xtr, ytr)
    return m.predict(Xte)

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()
    X_new = np.asarray(X_new, dtype=np.float64)
    return 0.5 * _ridge(X_train, y_train, X_new) + 0.5 * _gblup(X_train, y_train, X_new)
