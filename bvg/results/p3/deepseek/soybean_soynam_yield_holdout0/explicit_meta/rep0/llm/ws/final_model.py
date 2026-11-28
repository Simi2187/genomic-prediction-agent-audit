import numpy as np


def fit_predict(X_train, y_train, X_new):
    """GBLUP (genomic BLUP) via a marker-based genomic relationship matrix.

    X_train, X_new: numpy arrays (n_samples, n_markers) coded 0/1/2.
    y_train: numpy array of phenotypes.
    Returns predictions for X_new.

    A new model is trained on every call; no files are loaded.
    """
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train, dtype=float).ravel()
    X_new = np.asarray(X_new, dtype=float)

    # Center markers using training means; impute NaNs with training mean.
    col_mean = np.nanmean(X_train, axis=0)
    col_mean = np.where(np.isnan(col_mean), 0.0, col_mean)
    Xtr = np.where(np.isnan(X_train), col_mean, X_train) - col_mean
    Xte = np.where(np.isnan(X_new), col_mean, X_new) - col_mean

    y_mean = y_train.mean()
    y_c = y_train - y_mean

    p = Xtr.shape[1]
    G = (Xtr @ Xtr.T) / p
    n = G.shape[0]
    lam = 0.03
    alpha = np.linalg.solve(G + lam * np.eye(n), y_c)
    Gte = (Xte @ Xtr.T) / p
    return Gte @ alpha + y_mean
