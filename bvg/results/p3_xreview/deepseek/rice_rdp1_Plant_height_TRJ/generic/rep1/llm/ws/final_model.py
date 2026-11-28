
import numpy as np

def fit_predict(X_train, y_train, X_new):
    """
    G-BLUP / rrBLUP genomic prediction.

    Designed for application to new plant material that may belong to a
    subpopulation not represented in the training data. A relatively strong
    ridge penalty (lambda=8) is used so that predictions rely mainly on
    within-group additive marker effects rather than on between-population
    mean differences, which cannot be learned for an unseen group.

    X_train: (n, p) genotype matrix coded 0/1/2
    y_train: (n,) phenotype vector
    X_new:   (m, p) genotype matrix
    Returns: (m,) predicted phenotype values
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

    # Genomic relationship matrices
    G = Ztr @ Ztr.T / p
    Gte = Zte @ Ztr.T / p

    lam = 8.0
    y_mean = y_train.mean()
    yc = y_train - y_mean

    A = G + lam * np.eye(n)
    alpha = np.linalg.solve(A, yc)

    pred = y_mean + Gte @ alpha
    return pred
