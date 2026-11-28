import numpy as np

def fit_predict(X_train, y_train, X_new):
    """Genomic prediction via GBLUP (RR-BLUP equivalent) with mild ridge penalty (lam=0.1).
    Tuned for forward validation (predicting new hybrids in a future year)."""
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0) + 1e-9
    A = (X_train - mu) / sd
    B = (X_new - mu) / sd
    m = A.shape[1]
    Gtr = (A @ A.T) / m
    Gte = (B @ A.T) / m

    lam = 0.1
    alpha = np.linalg.solve(Gtr + lam * np.eye(len(y_train)), y_train)
    return Gte @ alpha
