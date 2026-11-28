
import numpy as np

def _gblup(Xtr, ytr, Xte, lam):
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd[sd == 0] = 1.0
    Ztr = (Xtr - mu) / sd
    Zte = (Xte - mu) / sd
    p = Ztr.shape[1]
    G = Ztr @ Ztr.T / p
    ym = ytr.mean()
    alpha = np.linalg.solve(G + lam * np.eye(G.shape[0]), ytr - ym)
    return ym + (Zte @ Ztr.T / p) @ alpha

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    lam = 3.0
    nbag = 20
    frac = 0.5
    rng = np.random.RandomState(0)
    n_markers = X_train.shape[1]
    preds = []
    for _ in range(nbag):
        idx = rng.choice(n_markers, int(n_markers * frac), replace=False)
        preds.append(_gblup(X_train[:, idx], y_train, X_new[:, idx], lam))
    return np.mean(preds, axis=0)
