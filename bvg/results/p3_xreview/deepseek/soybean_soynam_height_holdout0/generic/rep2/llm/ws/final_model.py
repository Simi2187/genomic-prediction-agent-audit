
import numpy as np

def fit_predict(X_train, y_train, X_new):
    """GBLUP genomic prediction.

    Predicts new individuals (including those from biparental families not
    present in the training set) from SNP genotypes coded 0/1/2.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()

    # Allele frequencies from the training set only
    p = X_train.mean(0) / 2.0
    denom = np.sqrt(2.0 * p * (1.0 - p))
    denom[denom == 0] = 1e-12

    Ztr = (X_train - 2.0 * p) / denom
    Zte = (X_new - 2.0 * p) / denom
    m = X_train.shape[1]
    Ktr = (Ztr @ Ztr.T) / m
    Kte = (Zte @ Ztr.T) / m

    # Ridge penalty tuned for across-family (leave-one-family-out) prediction
    lam = 0.2
    n = Ktr.shape[0]
    mu = y_train.mean()
    A = Ktr + lam * np.eye(n)
    alpha = np.linalg.solve(A, y_train - mu)
    return Kte @ alpha + mu
