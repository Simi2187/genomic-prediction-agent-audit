
import numpy as np

def fit_predict(X_train, y_train, X_new):
    """GBLUP genomic prediction using a genomic relationship matrix.

    X_train, X_new: numpy arrays (n x m) of SNP genotypes coded 0/1/2.
    y_train: numpy array of phenotypes.
    Returns predictions for X_new.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Center markers on training means
    mu = X_train.mean(axis=0)
    Ztr = X_train - mu
    Zte = X_new - mu

    # Allele frequencies for scaling (VanRaden G matrix)
    p = X_train.mean(axis=0) / 2.0
    denom = 2.0 * np.sum(p * (1.0 - p))
    if denom <= 0:
        denom = 1.0

    Gtr = (Ztr @ Ztr.T) / denom      # n_train x n_train
    Gte = (Zte @ Ztr.T) / denom      # n_new x n_train

    n = Gtr.shape[0]
    lam = 0.3                        # ridge/regularization, tuned by LOFO CV
    A = Gtr + lam * np.eye(n)

    y_mean = y_train.mean()
    alpha = np.linalg.solve(A, y_train - y_mean)
    return Gte @ alpha + y_mean
