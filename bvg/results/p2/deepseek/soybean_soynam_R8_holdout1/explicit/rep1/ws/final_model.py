
import numpy as np

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()
    X_new = np.asarray(X_new, dtype=np.float64)

    mu_m = X_train.mean(0)
    sd_m = X_train.std(0) + 1e-8
    Xtr = (X_train - mu_m) / sd_m
    Xte = (X_new - mu_m) / sd_m

    # GBLUP: genomic relationship kernel with ridge regularization
    G = Xtr @ Xtr.T / Xtr.shape[1]
    n = Xtr.shape[0]
    mu = y_train.mean()
    lam = 0.3
    alpha = np.linalg.solve(G + lam * np.eye(n), y_train - mu)
    Gte = Xte @ Xtr.T / Xtr.shape[1]
    return mu + Gte @ alpha
