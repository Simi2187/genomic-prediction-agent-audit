
import numpy as np

def _grm(G):
    G = G.astype(np.float64)
    p = G.mean(0) / 2.0
    denom = np.sqrt(2.0 * p * (1.0 - p))
    denom[denom == 0] = 1e-12
    Z = (G - 2.0 * p) / denom
    Z /= Z.shape[1]
    return Z @ Z.T

def fit_predict(X_train, y_train, X_new):
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()

    # Genomic relationship matrices using training allele frequencies
    p = X_train.mean(0) / 2.0
    denom = np.sqrt(2.0 * p * (1.0 - p))
    denom[denom == 0] = 1e-12

    Ztr = (X_train - 2.0 * p) / denom
    Zte = (X_new - 2.0 * p) / denom
    m = X_train.shape[1]
    Ktr = (Ztr @ Ztr.T) / m
    Kte = (Zte @ Ztr.T) / m

    # GBLUP with ridge penalty lambda (chosen via within-family CV)
    lam = 0.4
    n = Ktr.shape[0]
    mu = y_train.mean()
    A = Ktr + lam * np.eye(n)
    alpha = np.linalg.solve(A, y_train - mu)
    return Kte @ alpha + mu
