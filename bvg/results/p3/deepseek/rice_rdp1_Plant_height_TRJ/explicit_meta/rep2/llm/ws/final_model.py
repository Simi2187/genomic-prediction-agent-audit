import numpy as np

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)
    lam = 2.0
    p = X_train.mean(axis=0)
    Ac = X_train - p
    Bc = X_new - p
    Gtr = Ac @ Ac.T
    Gte = Bc @ Ac.T
    ymu = y_train.mean()
    n = Gtr.shape[0]
    alpha = np.linalg.solve(Gtr + lam * np.eye(n), y_train - ymu)
    return Gte @ alpha + ymu
