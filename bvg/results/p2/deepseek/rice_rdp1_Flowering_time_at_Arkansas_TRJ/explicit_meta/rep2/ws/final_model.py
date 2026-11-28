import numpy as np
from sklearn.model_selection import KFold
from scipy.stats import pearsonr


def _gblup_predict(Xtr, ytr, Xte, lam):
    p = Xtr.mean(axis=0)
    Ztr = Xtr - p
    Zte = Xte - p
    G = Ztr @ Ztr.T / Ztr.shape[1]
    n = G.shape[0]
    alpha = np.linalg.solve(G + lam * np.eye(n), ytr - ytr.mean())
    G_te = Zte @ Ztr.T / Ztr.shape[1]
    return G_te @ alpha + ytr.mean()


def _select_lam(Xtr, ytr):
    kf = KFold(5, shuffle=True, random_state=0)
    best_lam, best_r = 1.0, -np.inf
    for lam in [0.05, 0.1, 0.3, 1.0, 3.0, 10.0]:
        try:
            rs = []
            for tri, tei in kf.split(Xtr):
                pred = _gblup_predict(Xtr[tri], ytr[tri], Xtr[tei], lam)
                rs.append(pearsonr(ytr[tei], pred)[0])
            m = np.mean(rs)
        except Exception:
            m = -np.inf
        if m > best_r:
            best_r, best_lam = m, lam
    return best_lam


def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)
    lam = _select_lam(X_train, y_train)
    return _gblup_predict(X_train, y_train, X_new, lam)
