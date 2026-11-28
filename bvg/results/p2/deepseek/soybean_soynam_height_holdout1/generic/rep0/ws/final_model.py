
import numpy as np

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    p = X_train.shape[1]
    mu = X_train.mean(axis=0)
    Xtr = X_train - mu
    Xte = X_new - mu

    # Genomic relationship matrix (VanRaden G)
    G = Xtr @ Xtr.T / p
    n = G.shape[0]

    # Ridge (GBLUP) penalty. Tuned via internal CV on this dataset.
    lam = 0.1

    yc = y_train - y_train.mean()
    A = G + lam * np.eye(n)
    alpha = np.linalg.solve(A, yc)

    Gte = Xte @ Xtr.T / p
    pred = y_train.mean() + Gte @ alpha
    return pred
