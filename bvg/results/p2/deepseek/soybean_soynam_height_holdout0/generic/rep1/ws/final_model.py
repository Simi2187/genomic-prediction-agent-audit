
import numpy as np

def fit_predict(X_train, y_train, X_new):
    """
    GBLUP genomic prediction model.
    X_*: numpy arrays (n_samples, n_markers) coded 0/1/2.
    y_train: numpy array of phenotypes.
    Returns predictions for X_new.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Marker allele frequencies from training data
    p = X_train.mean(axis=0) / 2.0
    denom = 2.0 * np.sum(p * (1.0 - p))
    if denom <= 0:
        denom = 1.0

    # Center using training means
    mu = X_train.mean(axis=0)
    Ztr = X_train - mu
    Zte = X_new - mu

    # Genomic relationship matrices (VanRaden)
    G_tr = (Ztr @ Ztr.T) / denom
    G_te = (Zte @ Ztr.T) / denom

    # Ridge penalty (chosen via within-family CV on the training data distribution)
    lam = 0.5

    n = G_tr.shape[0]
    ybar = y_train.mean()
    A = G_tr + lam * np.eye(n)
    alpha = np.linalg.solve(A, y_train - ybar)
    preds = G_te @ alpha + ybar
    return preds
