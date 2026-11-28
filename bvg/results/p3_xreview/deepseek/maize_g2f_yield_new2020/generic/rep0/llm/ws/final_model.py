
import numpy as np

def fit_predict(X_train, y_train, X_new):
    """GBLUP genomic prediction via VanRaden genomic relationship matrix.

    X_train, X_new: numpy arrays (n x m) of genotypes coded 0/1/2.
    y_train: numpy array of phenotypes.
    Returns predicted values for X_new.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Allele frequencies from training data only
    p = X_train.mean(axis=0)
    denom = 2.0 * np.sum(p * (1.0 - p))
    if denom <= 0:
        denom = 1.0

    Xtr_c = X_train - p
    Xnew_c = X_new - p

    K_train = (Xtr_c @ Xtr_c.T) / denom
    K_cross = (Xnew_c @ Xtr_c.T) / denom

    # GBLUP ridge penalty; lambda=1.0 is robust and near-optimal under the
    # stricter (temporal / leave-parent-out) validation regimes.
    lam = 1.0
    n = K_train.shape[0]
    A = K_train + lam * np.eye(n)
    y_mean = y_train.mean()
    alpha = np.linalg.solve(A, y_train - y_mean)
    pred = K_cross @ alpha + y_mean
    return pred
