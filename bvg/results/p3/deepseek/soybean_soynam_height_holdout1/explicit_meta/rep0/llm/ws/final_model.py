import numpy as np

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    af = np.clip(X_train.mean(axis=0) / 2.0, 0, 1)
    maf = np.minimum(af, 1 - af)
    keep = maf > 0.05
    if keep.sum() < 10:
        keep = np.ones(X_train.shape[1], dtype=bool)

    Xtr = X_train[:, keep]
    Xte = X_new[:, keep]

    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd[sd < 1e-8] = 1.0
    Xtr = (Xtr - mu) / sd
    Xte = (Xte - mu) / sd

    M = Xtr.shape[1]
    G = Xtr @ Xtr.T / M

    lam = 0.25
    n = G.shape[0]
    A = G + lam * np.eye(n)
    ymean = y_train.mean()
    alpha = np.linalg.solve(A, y_train - ymean)

    Gte = Xte @ Xtr.T / M
    return ymean + Gte @ alpha
