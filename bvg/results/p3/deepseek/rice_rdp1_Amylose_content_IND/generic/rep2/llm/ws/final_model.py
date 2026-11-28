import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.ensemble import RandomForestRegressor


class _GBLUP:
    """Genomic BLUP using a linear (dot-product) genomic relationship kernel."""
    def __init__(self, lam=0.2):
        self.lam = lam

    def fit(self, X, y):
        self.mu_ = X.mean(0)
        self.sd_ = X.std(0)
        self.sd_[self.sd_ == 0] = 1.0
        Xz = (X - self.mu_) / self.sd_
        self.Xtr_ = Xz
        G = Xz @ Xz.T / Xz.shape[1]
        n = len(y)
        self.ymean_ = y.mean()
        yc = y - self.ymean_
        c = cho_factor(G + self.lam * np.eye(n))
        self.alpha_ = cho_solve(c, yc)
        return self

    def predict(self, X):
        Xz = (X - self.mu_) / self.sd_
        G = Xz @ self.Xtr_.T / self.Xtr_.shape[1]
        return self.ymean_ + G @ self.alpha_


def fit_predict(X_train, y_train, X_new):
    """Train an ensemble (GBLUP + Random Forest) and predict X_new.

    X_train, X_new: numpy arrays (n_samples x n_markers) coded 0/1/2.
    y_train: numpy array of phenotype values.
    Returns: numpy array of predictions for X_new.
    """
    X_train = np.asarray(X_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)
    y_train = np.asarray(y_train, dtype=float).ravel()

    mu = X_train.mean(0)
    sd = X_train.std(0)
    sd[sd == 0] = 1.0
    Xtr = (X_train - mu) / sd
    Xte = (X_new - mu) / sd

    gblup = _GBLUP(lam=0.2).fit(Xtr, y_train)
    rf = RandomForestRegressor(
        n_estimators=500, max_features=0.1, random_state=0, n_jobs=-1
    ).fit(Xtr, y_train)

    w = 0.5
    return w * gblup.predict(Xte) + (1.0 - w) * rf.predict(Xte)
