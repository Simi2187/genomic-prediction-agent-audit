import numpy as np
from sklearn.linear_model import Ridge


def _ridge(Xtr, ytr, Xte, alpha=10000.0):
    m = Xtr.mean(0)
    s = Xtr.std(0) + 1e-8
    Ztr = (Xtr - m) / s
    Zte = (Xte - m) / s
    model = Ridge(alpha=alpha)
    model.fit(Ztr, ytr)
    return model.predict(Zte)


def _gblup(Xtr, ytr, Xte, lam=0.1):
    m = Xtr.mean(0)
    Ztr = Xtr - m
    Zte = Xte - m
    p = Xtr.shape[1]
    K = Ztr @ Ztr.T / p
    Kte = Zte @ Ztr.T / p
    mu = ytr.mean()
    A = K + lam * np.eye(len(ytr))
    alpha = np.linalg.solve(A, ytr - mu)
    return mu + Kte @ alpha


def _z(p):
    return (p - p.mean()) / (p.std() + 1e-8)


def fit_predict(X_train, y_train, X_new):
    """Ensemble of strongly-regularized ridge and GBLUP for genomic prediction.

    Both components are standardized (z-scored) before averaging so they
    contribute equally. This combination is robust when predicting a genetic
    group not represented in the training data.
    """
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)

    p_ridge = _ridge(X_train, y_train, X_new, 10000.0)
    p_gblup = _gblup(X_train, y_train, X_new, 0.1)
    return 0.5 * _z(p_ridge) + 0.5 * _z(p_gblup)
