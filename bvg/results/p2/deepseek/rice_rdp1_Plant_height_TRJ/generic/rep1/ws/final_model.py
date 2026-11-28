
import numpy as np

def fit_predict(X_train, y_train, X_new):
    """
    Genomic prediction via G-BLUP / rrBLUP.
    X_train: (n, p) genotype matrix coded 0/1/2
    y_train: (n,) phenotype
    X_new:   (m, p) genotype matrix
    Returns predictions for X_new.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Center markers using training means
    mu_marker = X_train.mean(axis=0)
    Ztr = X_train - mu_marker
    Zte = X_new - mu_marker

    p = Ztr.shape[1]
    n = Ztr.shape[0]

    # Genomic relationship matrix (train vs train) and (test vs train)
    G = Ztr @ Ztr.T / p
    Gte = Zte @ Ztr.T / p

    # Ridge penalty on the random genotype effects (G-BLUP)
    lam = 0.1

    y_mean = y_train.mean()
    yc = y_train - y_mean

    # Solve (G + lam*I) alpha = yc
    A = G + lam * np.eye(n)
    alpha = np.linalg.solve(A, yc)

    pred = y_mean + Gte @ alpha
    return pred
