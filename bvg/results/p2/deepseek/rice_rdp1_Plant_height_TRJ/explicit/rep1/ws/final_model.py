import numpy as np

def fit_predict(X_train, y_train, X_new):
    """GBLUP genomic prediction with strong ridge shrinkage (robust for
    cross-population generalization)."""
    X_train = np.asarray(X_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)
    y_train = np.asarray(y_train, dtype=float)
    lam = 15.0

    p = X_train.mean(axis=0) / 2.0
    Z = X_train - 2.0 * p
    denom = 2.0 * np.sum(p * (1.0 - p))
    if denom <= 0:
        denom = 1.0
    G = (Z @ Z.T) / denom

    ym = y_train.mean()
    n = len(y_train)
    alpha = np.linalg.solve(G + lam * np.eye(n), y_train - ym)

    Z_new = X_new - 2.0 * p
    G_new = (Z_new @ Z.T) / denom
    return G_new @ alpha + ym
