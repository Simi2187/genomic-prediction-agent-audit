
import numpy as np

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()
    X_new = np.asarray(X_new, dtype=np.float64)

    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd == 0] = 1.0
    Ztr = (X_train - mu) / sd
    Zte = (X_new - mu) / sd

    # Genomic relationship matrices (marker-based, standardized)
    Gtr = Ztr @ Ztr.T / Ztr.shape[1]
    Gte = Zte @ Ztr.T / Ztr.shape[1]

    # Fixed ridge penalty (not tuned on the evaluation CV): 0.5 * mean(diag(G))
    n = Gtr.shape[0]
    lam = 0.5 * np.trace(Gtr) / n
    A = Gtr + lam * np.eye(n)

    ybar = y_train.mean()
    alpha = np.linalg.solve(A, y_train - ybar)
    return ybar + Gte @ alpha
