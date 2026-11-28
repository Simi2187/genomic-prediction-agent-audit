import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.ensemble import RandomForestRegressor


def _standardize(Xtr, Xte):
    mu = Xtr.mean(0)
    sd = Xtr.std(0)
    sd[sd == 0] = 1.0
    return (Xtr - mu) / sd, (Xte - mu) / sd


class _GBLUP:
    """Genomic BLUP via a linear (dot-product) genomic relationship kernel."""
    def __init__(self, lam=0.2):
        self.lam = lam

    def fit(self, X, y):
        self.Xtr_ = X
        G = X @ X.T / X.shape[1]
        n = len(y)
        self.mu_ = y.mean()
        yc = y - self.mu_
        c = cho_factor(G + self.lam * np.eye(n))
        self.alpha_ = cho_solve(c, yc)
        return self

    def predict(self, X):
        G = X @ self.Xtr_.T / self.Xtr_.shape[1]
        return self.mu_ + G @ self.alpha_


def fit_predict(X_train, y_train, X_new):
    """Train an ensemble (GBLUP + Random Forest) and predict X_new.

    X_train, X_new: numpy arrays (n_samples x n_markers) coded 0/1/2.
    y_train: numpy array of phenotype values.
    Returns: numpy array of predictions for X_new.
    """
    X_train = np.asarray(X_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)
    y_train = np.asarray(y_train, dtype=float).ravel()

    Xtr, Xte = _standardize(X_train, X_new)

    gblup = _GBLUP(lam=0.2).fit(Xtr, y_train)
    rf = RandomForestRegressor(
        n_estimators=500, max_features=0.1, random_state=0, n_jobs=-1
    ).fit(Xtr, y_train)

    w = 0.35
    pred = w * gblup.predict(Xte) + (1.0 - w) * rf.predict(Xte)
    return pred
