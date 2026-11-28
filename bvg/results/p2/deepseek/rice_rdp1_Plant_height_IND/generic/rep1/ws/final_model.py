import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction of plant height via ridge regression on SNP markers.

    Parameters
    ----------
    X_train : np.ndarray, shape (n_train, n_markers)  genotype matrix (0/1/2-coded, imputed)
    y_train : np.ndarray, shape (n_train,)            phenotype values
    X_new   : np.ndarray, shape (n_new, n_markers)    genotypes to predict

    Returns
    -------
    np.ndarray of predictions for X_new.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()

    # Center markers using training statistics (no scaling: preserves additive coding scale)
    mu = X_train.mean(axis=0)
    Xtr = X_train - mu
    Xte = X_new - mu

    # Ridge regression (L2). alpha tuned by repeated 5-fold CV on the RDP1 dataset.
    y_mean = y_train.mean()
    model = Ridge(alpha=1000.0)
    model.fit(Xtr, y_train - y_mean)

    return model.predict(Xte) + y_mean
