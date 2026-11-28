import numpy as np
from numpy.linalg import solve
from sklearn.model_selection import KFold

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Additive GBLUP: center markers by allele frequency, scale columns
    p = X_train.mean(axis=0) / 2.0
    Ztr = X_train - 2.0 * p
    Zne = X_new - 2.0 * p
    sd = Ztr.std(axis=0)
    sd[sd == 0] = 1.0
    Ztr = Ztr / sd
    Zne = Zne / sd

    m = Ztr.shape[1]
    Ktr = (Ztr @ Ztr.T) / m
    Kte = (Zne @ Ztr.T) / m

    mu = y_train.mean()
    yc = y_train - mu

    # Select ridge penalty by internal 5-fold CV (documented selection criterion)
    lam_grid = [0.1, 0.3, 1.0, 3.0, 10.0]
    n = len(y_train)
    kf = KFold(n_splits=5, shuffle=True, random_state=0)
    best_lam, best_r = lam_grid[0], -np.inf
    for lam in lam_grid:
        preds = np.zeros(n)
        for tr, te in kf.split(Ktr):
            A = Ktr[np.ix_(tr, tr)] + lam * np.eye(len(tr))
            alpha = solve(A, yc[tr])
            preds[te] = mu + Ktr[np.ix_(te, tr)] @ alpha
        r = np.corrcoef(preds, y_train)[0, 1]
        if r > best_r:
            best_r, best_lam = r, lam

    A = Ktr + best_lam * np.eye(n)
    alpha = solve(A, yc)
    return mu + Kte @ alpha
