import numpy as np
from scipy.linalg import eigh

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)
    y_train = np.asarray(y_train, dtype=float).ravel()

    # VanRaden genomic relationship matrix; center markers using training stats
    p = X_train.mean(0) / 2.0
    Ztr = X_train - 2.0 * p
    Zte = X_new - 2.0 * p
    denom = 2.0 * np.sum(p * (1.0 - p))
    if denom <= 0:
        denom = 1.0
    Gtr = (Ztr @ Ztr.T) / denom
    Gte_tr = (Zte @ Ztr.T) / denom

    n = len(y_train)
    mu = y_train.mean()
    yc = y_train - mu

    # GBLUP via eigendecomposition; shrinkage chosen by marginal likelihood
    w, V = eigh(Gtr)
    Vty = V.T @ yc
    best_ll = -np.inf
    best_alpha = None
    for lam in np.logspace(-2, 2, 25):
        d = w + lam
        alpha = V @ (Vty / d)
        rss = float(yc @ alpha)
        if rss <= 0 or not np.all(np.isfinite(alpha)):
            continue
        ll = -0.5 * (np.sum(np.log(d)) + n * np.log(rss / n) + n)
        if ll > best_ll:
            best_ll = ll
            best_alpha = alpha
    if best_alpha is None:
        best_alpha = yc / (1.0 + np.diag(Gtr))
    return mu + Gte_tr @ best_alpha
