
import numpy as np
from sklearn.linear_model import Ridge

def _gblup(Xtr, ytr, Xte, lam=0.1):
    p = Xtr.shape[1]
    Gtr = Xtr @ Xtr.T / p
    Gte = Xte @ Xtr.T / p
    n = Gtr.shape[0]
    alpha = np.linalg.solve(Gtr + lam * np.eye(n), ytr - ytr.mean())
    return ytr.mean() + Gte @ alpha

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()
    X_new = np.asarray(X_new, dtype=np.float64)

    # Center markers using training means
    mu = X_train.mean(axis=0)
    Xtr = X_train - mu
    Xte = X_new - mu

    # GBLUP prediction
    p1 = _gblup(Xtr, y_train, Xte, lam=0.1)

    # Ridge prediction
    p2 = Ridge(alpha=400.0).fit(Xtr, y_train).predict(Xte)

    # Ensemble (equal weight)
    return 0.5 * p1 + 0.5 * p2
