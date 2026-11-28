
import numpy as np
from sklearn.model_selection import KFold
from scipy.stats import pearsonr


def _build_G(X, p):
    Z = X - 2.0 * p
    denom = 2.0 * np.sum(p * (1.0 - p))
    if denom <= 0:
        denom = 1.0
    return (Z @ Z.T) / denom


def _select_lambda(Gtr, ytr, lambdas):
    n = len(ytr)
    if n < 20:
        return lambdas[len(lambdas) // 2]
    best_lam, best_r = lambdas[0], -2.0
    kf = KFold(n_splits=5, shuffle=True, random_state=3)
    for lam in lambdas:
        preds = np.zeros(n)
        for tr_i, te_i in kf.split(Gtr):
            Ktr = Gtr[np.ix_(tr_i, tr_i)] + lam * np.eye(len(tr_i))
            alpha = np.linalg.solve(Ktr, ytr[tr_i] - ytr[tr_i].mean())
            preds[te_i] = Gtr[np.ix_(te_i, tr_i)] @ alpha + ytr[tr_i].mean()
        r = pearsonr(preds, ytr)[0]
        if r > best_r:
            best_r, best_lam = r, lam
    return best_lam


def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Center markers on training allele frequencies (VanRaden G)
    p = X_train.mean(axis=0) / 2.0
    Gtr = _build_G(X_train, p)
    Znew = X_new - 2.0 * p
    denom = 2.0 * np.sum(p * (1.0 - p))
    if denom <= 0:
        denom = 1.0
    Gnew = (Znew @ (X_train - 2.0 * p).T) / denom

    # Ridge penalty selected by internal CV
    lambdas = np.logspace(-3, 1, 25)
    lam = _select_lambda(Gtr, y_train, lambdas)

    Ktr = Gtr + lam * np.eye(len(y_train))
    alpha = np.linalg.solve(Ktr, y_train - y_train.mean())
    return Gnew @ alpha + y_train.mean()
