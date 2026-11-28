
import numpy as np

def fit_predict(X_train, y_train, X_new):
    """GBLUP genomic prediction via genomic relationship matrix (VanRaden method).

    X_train, X_new: numpy arrays (n x m) of genotypes coded 0/1/2.
    y_train: numpy array of phenotypes.
    Returns predicted values for X_new.

    Suitable for predicting new hybrids with low relatedness to the training
    set (forward-in-time validation). Uses a ridge penalty of 0.5 on the
    genomic relationship matrix.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Allele frequencies estimated from TRAINING data only
    p = X_train.mean(axis=0)
    denom = 2.0 * np.sum(p * (1.0 - p))
    if denom <= 0:
        denom = 1.0

    # Center both sets using training allele frequencies
    Xtr_c = X_train - p
    Xnew_c = X_new - p

    # Genomic relationship matrices (VanRaden)
    K_train = (Xtr_c @ Xtr_c.T) / denom
    K_cross = (Xnew_c @ Xtr_c.T) / denom

    # GBLUP with ridge penalty
    lam = 0.5
    n = K_train.shape[0]
    A = K_train + lam * np.eye(n)
    y_mean = y_train.mean()
    alpha = np.linalg.solve(A, y_train - y_mean)
    pred = K_cross @ alpha + y_mean
    return pred
