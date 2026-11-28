
import numpy as np
from sklearn.linear_model import Ridge

def _prep(Xtr, Xte):
    p = Xtr.mean(0) / 2.0
    maf = np.minimum(p, 1.0 - p)
    keep = maf > 0.05
    if keep.sum() < 10:
        keep = np.ones(Xtr.shape[1], dtype=bool)
    Xtr = Xtr[:, keep]; Xte = Xte[:, keep]
    mu = Xtr.mean(0); sd = Xtr.std(0) + 1e-8
    return (Xtr - mu) / sd, (Xte - mu) / sd

def _gblup(Xtr, ytr, Xte, alpha=1.0):
    K = Xtr @ Xtr.T / Xtr.shape[1]
    Kte = Xte @ Xtr.T / Xtr.shape[1]
    n = len(ytr)
    A = K + alpha * np.eye(n)
    coef = np.linalg.solve(A, ytr - ytr.mean())
    return ytr.mean() + Kte @ coef

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    Xtr, Xte = _prep(X_train, X_new)
    p1 = Ridge(alpha=2000.0).fit(Xtr, y_train).predict(Xte)
    p2 = _gblup(Xtr, y_train, Xte, alpha=1.0)
    z1 = (p1 - p1.mean()) / (p1.std() + 1e-8)
    z2 = (p2 - p2.mean()) / (p2.std() + 1e-8)
    return 0.5 * z1 + 0.5 * z2
