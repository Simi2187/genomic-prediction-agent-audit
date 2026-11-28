import numpy as np

def fit_predict(X_train, y_train, X_new):
    """Genomic prediction via GBLUP (RR-BLUP equivalent) with tuned ridge penalty."""
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0) + 1e-9
    Xtr = (X_train - mu) / sd
    Xn = (X_new - mu) / sd

    m = Xtr.shape[1]
    Gtr = (Xtr @ Xtr.T) / m
    Gte = (Xn @ Xtr.T) / m

    lam = 0.3
    A = Gtr + lam * np.eye(len(y_train))
    alpha = np.linalg.solve(A, y_train)
    return Gte @ alpha
