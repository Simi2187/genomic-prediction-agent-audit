
import numpy as np
from numpy.linalg import solve

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()
    X_new = np.asarray(X_new, dtype=np.float64)

    # Center markers using training means
    mu_m = X_train.mean(axis=0)
    Xtr = X_train - mu_m
    Xte = X_new - mu_m
    m = Xtr.shape[1]

    # GBLUP via linear (marker) kernel
    mu_y = y_train.mean()
    yc = y_train - mu_y

    Gtr = Xtr @ Xtr.T / m
    Gte = Xte @ Xtr.T / m

    lam = 0.05
    A = Gtr + lam * np.eye(Gtr.shape[0])
    alpha = solve(A, yc)
    pred = Gte @ alpha + mu_y
    return pred
