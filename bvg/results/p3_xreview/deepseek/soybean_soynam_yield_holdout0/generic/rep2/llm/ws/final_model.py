
import numpy as np

def fit_predict(X_train, y_train, X_new):
    """Genomic prediction via GBLUP.

    Standardizes markers, builds the genomic relationship matrix from the
    training individuals, and predicts new individuals using the BLUP of
    additive genetic effects. No family labels are required, so the model is
    valid for new (unseen) biparental families.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd == 0] = 1.0
    Xtr = (X_train - mu) / sd
    Xte = (X_new - mu) / sd

    m = Xtr.shape[1]
    n = Xtr.shape[0]

    # Genomic relationship matrix (VanRaden-style, scaled by number of markers)
    G = Xtr @ Xtr.T / m
    G = G + np.eye(n) * 1e-6

    lam = 0.1  # shrinkage (residual-to-genetic variance ratio)
    ybar = y_train.mean()
    alpha = np.linalg.solve(G + lam * np.eye(n), y_train - ybar)

    Gte = Xte @ Xtr.T / m
    return ybar + Gte @ alpha
