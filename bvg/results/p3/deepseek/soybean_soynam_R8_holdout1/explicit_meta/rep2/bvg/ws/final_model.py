
import numpy as np
from scipy.linalg import cho_factor, cho_solve

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Standardize markers using training statistics
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd == 0] = 1.0
    Ztr = (X_train - mu) / sd
    Zte = (X_new - mu) / sd

    # GBLUP via genomic relationship matrix
    m = Ztr.shape[1]
    G = Ztr @ Ztr.T / m
    lam = 0.2
    A = G + lam * np.eye(G.shape[0])
    c = cho_factor(A, lower=True)
    alpha = cho_solve(c, y_train)

    Gte = Zte @ Ztr.T / m
    return Gte @ alpha
