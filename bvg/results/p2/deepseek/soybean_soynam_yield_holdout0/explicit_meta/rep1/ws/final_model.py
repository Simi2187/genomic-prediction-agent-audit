import numpy as np


def fit_predict(X_train, y_train, X_new):
    """GBLUP genomic prediction using a linear genomic relationship kernel.

    Markers are standardized with training statistics; a genomic relationship
    matrix G = ZZ'/p is formed and ridge-shrunk (lambda=0.15), then used to
    predict new individuals. Trains fresh on every call.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    m = X_train.mean(axis=0)
    s = X_train.std(axis=0)
    s[s == 0] = 1.0
    Ztr = (X_train - m) / s
    Zte = (X_new - m) / s

    p = Ztr.shape[1]
    G = Ztr @ Ztr.T / p
    n = G.shape[0]
    lam = 0.15
    mu = y_train.mean()
    alpha = np.linalg.solve(G + lam * np.eye(n), y_train - mu)
    Gte = Zte @ Ztr.T / p
    return mu + Gte @ alpha
