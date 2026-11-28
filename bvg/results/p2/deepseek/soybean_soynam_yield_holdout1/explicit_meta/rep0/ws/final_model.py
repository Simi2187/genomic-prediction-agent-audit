
import numpy as np

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()
    X_new = np.asarray(X_new, dtype=np.float64)

    # GBLUP: genomic relationship matrix G = Xc Xc^T / p
    mu = X_train.mean(axis=0)
    Xtr = X_train - mu
    Xte = X_new - mu
    p = Xtr.shape[1]

    G = Xtr @ Xtr.T / p
    n = G.shape[0]
    lam = 0.1  # sigma_e^2/sigma_g^2, chosen by family-holdout CV
    A = G + lam * np.eye(n)

    yc = y_train - y_train.mean()
    alpha = np.linalg.solve(A, yc)

    K = Xte @ Xtr.T / p
    return K @ alpha + y_train.mean()
