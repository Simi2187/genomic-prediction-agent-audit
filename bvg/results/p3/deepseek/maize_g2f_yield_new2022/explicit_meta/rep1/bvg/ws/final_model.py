
import numpy as np
from numpy.linalg import eigh

def _grm(X):
    X = np.asarray(X, dtype=np.float64)
    Xc = X - X.mean(0)
    sd = Xc.std(0)
    sd[sd == 0] = 1.0
    Xs = Xc / sd
    return Xs @ Xs.T / X.shape[1]

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.float64).ravel()

    # Build GRM on combined set so test individuals relate to training set
    Xall = np.vstack([X_train, X_new])
    Xc = Xall - Xall.mean(0)
    sd = Xc.std(0); sd[sd == 0] = 1.0
    Xs = Xc / sd
    G = Xs @ Xs.T / Xall.shape[1]

    n = X_train.shape[0]
    G_tr = G[:n, :n]
    G_te_tr = G[n:, :n]

    mu = y.mean()
    yc = y - mu

    # GBLUP solved via eigendecomposition of G_tr; lambda chosen by GCV
    w, V = eigh(G_tr)
    Vty = V.T @ yc
    best = None
    for lam in np.logspace(-3, 2, 40):
        alpha = V @ (Vty / (w + lam))
        resid = yc - G_tr @ alpha
        dof = np.sum(w / (w + lam))
        gcv = np.sum(resid ** 2) / n / (1.0 - dof / n) ** 2
        if best is None or gcv < best[0]:
            best = (gcv, alpha)

    alpha = best[1]
    pred = mu + G_te_tr @ alpha
    return pred
