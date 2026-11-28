
import numpy as np

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)
    y_train = np.asarray(y_train, dtype=float)

    p = X_train.mean(axis=0) / 2.0
    denom = 2.0 * np.sum(p * (1.0 - p))
    if denom <= 0:
        denom = 1.0

    Ztr = X_train - 2.0 * p
    Znew = X_new - 2.0 * p

    Ktr = Ztr @ Ztr.T / denom
    Kcross = Znew @ Ztr.T / denom

    mu = y_train.mean()
    yc = y_train - mu
    lam = 0.3
    A = Ktr + lam * np.eye(Ktr.shape[0])
    alpha = np.linalg.solve(A, yc)
    return mu + Kcross @ alpha
