import numpy as np

def fit_predict(X_train, y_train, X_new):
    """GBLUP genomic prediction for grain yield.
    X_train, X_new: 0/1/2 SNP marker matrices (n x p). y_train: phenotypes.
    Trains a new model on (X_train, y_train) each call; returns predictions for X_new.
    Genomic relationship matrix with ridge penalty lambda=0.1."""
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    mu = X_train.mean(0)
    Xtr = X_train - mu
    Xte = X_new - mu
    p = Xtr.shape[1]
    Gtr = Xtr @ Xtr.T / p
    Gte = Xte @ Xtr.T / p
    lam = 0.1
    n = len(y_train)
    A = Gtr + lam * np.eye(n)
    ybar = y_train.mean()
    alpha = np.linalg.solve(A, y_train - ybar)
    return ybar + Gte @ alpha
