import numpy as np

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()
    X_new = np.asarray(X_new, dtype=np.float64)
    p = X_train.shape[1]
    mu_x = X_train.mean(axis=0)
    Xtr = X_train - mu_x
    Xte = X_new - mu_x
    # Additive genomic relationship matrix (VanRaden) -> GBLUP / kernel ridge
    G = Xtr @ Xtr.T / p
    mu = y_train.mean()
    lam = 0.12
    n = G.shape[0]
    alpha = np.linalg.solve(G + lam * np.eye(n), y_train - mu)
    Gte = Xte @ Xtr.T / p
    return mu + Gte @ alpha
