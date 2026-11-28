import numpy as np


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction via GBLUP (ridge on the genomic relationship matrix).

    All preprocessing uses ONLY training-fold statistics (leak-free under
    leave-one-subpopulation-out evaluation). A conservative heritability
    shrinks marker effects, which is the most robust choice when the target
    genetic group is absent from the training data.
    """
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)

    valid = ~np.isnan(y_train)
    X_train = X_train[valid]
    y_train = y_train[valid]

    # Standardize using training statistics only (leak-free)
    mu = X_train.mean(0)
    sd = X_train.std(0)
    sd[sd < 1e-8] = 1e-8
    Xtr = (X_train - mu) / sd
    Xte = (X_new - mu) / sd

    # Genomic relationship matrix and ridge solve
    G = Xtr @ Xtr.T / Xtr.shape[1]
    h2 = 0.5
    lam = (1.0 - h2) / h2
    n = G.shape[0]
    K = G + lam * np.eye(n)
    alpha = np.linalg.solve(K, y_train - y_train.mean())

    Gte = Xte @ Xtr.T / Xtr.shape[1]
    return y_train.mean() + Gte @ alpha
