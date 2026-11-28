
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

def _grm(Xtr, Xte=None):
    p = Xtr.mean(0) / 2.0
    Ztr = Xtr - 2.0 * p
    if Xte is None:
        return Ztr @ Ztr.T
    return (Xte - 2.0 * p) @ Ztr.T

def _gblup(Xtr, ytr, Xte, lam=1.0):
    Gtr = _grm(Xtr)
    n = Gtr.shape[0]
    ym = ytr.mean()
    alpha = np.linalg.solve(Gtr + lam * np.eye(n), ytr - ym)
    return _grm(Xtr, Xte) @ alpha + ym

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # GBLUP (kernel ridge on the VanRaden genomic relationship matrix)
    p_gblup = _gblup(X_train, y_train, X_new, lam=1.0)

    # Histogram gradient boosting on raw 0/1/2 markers
    hgb = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
        max_features=0.1, l2_regularization=1.0, random_state=0)
    hgb.fit(X_train, y_train)
    p_hgb = hgb.predict(X_new)

    # Weighted ensemble: tree ensemble carries most signal, GBLUP adds a
    # genomic-relationship-based regularizer. Weight chosen for robustness.
    return 0.7 * p_hgb + 0.3 * p_gblup
