import numpy as np

def fit_predict(X_train, y_train, X_new):
    """Ridge regression genomic prediction (cross-family robust).

    X_train, X_new: (n, m) arrays of 0/1/2 genotypes.
    Returns predictions for X_new.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Center markers using training means; center phenotypes
    mu_x = X_train.mean(axis=0)
    Xtr = X_train - mu_x
    Xte = X_new - mu_x
    mu_y = y_train.mean()
    yc = y_train - mu_y

    alpha = 500.0
    m = Xtr.shape[1]
    A = Xtr.T @ Xtr + alpha * np.eye(m)
    w = np.linalg.solve(A, Xtr.T @ yc)
    return Xte @ w + mu_y
