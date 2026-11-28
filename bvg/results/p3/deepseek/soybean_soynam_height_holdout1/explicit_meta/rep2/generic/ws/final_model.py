
import numpy as np

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    mu = X_train.mean(axis=0)
    Xtr = X_train - mu
    Xte = X_new - mu
    p = Xtr.shape[1]

    G_train = Xtr @ Xtr.T / p
    G_cross = Xte @ Xtr.T / p

    lam = 0.15
    alpha = np.linalg.solve(G_train + lam * np.eye(G_train.shape[0]), y_train)
    return G_cross @ alpha
