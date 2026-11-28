
import numpy as np

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()
    X_new = np.asarray(X_new, dtype=np.float64)

    # Center markers using training means
    mu_mk = X_train.mean(axis=0)
    Xtr = X_train - mu_mk
    Xte = X_new - mu_mk

    # Genomic relationship (linear kernel) among training individuals
    G = Xtr @ Xtr.T
    d = np.mean(np.diag(G))
    if d <= 0:
        d = 1.0
    G /= d

    lam = 0.2
    mu = y_train.mean()
    yc = y_train - mu
    n = len(y_train)
    u = np.linalg.solve(G + lam * np.eye(n), yc)

    # Predict new individuals
    Gte = (Xte @ Xtr.T) / d
    preds = mu + Gte @ u
    return preds
