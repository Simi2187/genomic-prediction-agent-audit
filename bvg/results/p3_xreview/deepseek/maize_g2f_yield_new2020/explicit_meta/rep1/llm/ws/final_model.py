
import numpy as np

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()

    # Standardize markers using TRAINING statistics only (no leakage)
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd < 1e-8] = 1.0
    Xtr = (X_train - mu) / sd
    Xte = (X_new - mu) / sd

    # Center y
    ymean = y_train.mean()
    yc = y_train - ymean

    # GBLUP via genomic relationship matrix (kernel ridge regression)
    p = Xtr.shape[1]
    G = (Xtr @ Xtr.T) / p
    n = G.shape[0]
    alpha = 0.3
    A = G + alpha * np.eye(n)
    a = np.linalg.solve(A, yc)
    Gte = (Xte @ Xtr.T) / p
    pred = Gte @ a + ymean
    return pred
