
import numpy as np

def fit_predict(X_train, y_train, X_new):
    """
    GBLUP / kernel ridge regression on the genomic relationship matrix.
    X_* are numpy arrays coded 0/1/2, shape (n_individuals, n_markers).
    Trains a new model on X_train, y_train and predicts X_new.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()

    # Center markers using training means
    mu = X_train.mean(axis=0)
    Xtr = X_train - mu
    Xte = X_new - mu

    p = X_train.shape[1]
    # Genomic relationship matrices
    Gtr = (Xtr @ Xtr.T) / p            # (n_tr, n_tr)
    Gte = (Xte @ Xtr.T) / p            # (n_te, n_tr)

    lam = 0.12                          # ridge penalty on the kernel
    n = Gtr.shape[0]
    A = Gtr + lam * np.eye(n)
    alpha = np.linalg.solve(A, y_train)
    preds = Gte @ alpha
    return preds
