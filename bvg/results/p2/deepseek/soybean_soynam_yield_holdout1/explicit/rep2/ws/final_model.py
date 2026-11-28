
import numpy as np
from scipy.linalg import cho_factor, cho_solve

def fit_predict(X_train, y_train, X_new):
    """
    Genomic prediction via GBLUP (genomic best linear unbiased prediction).
    Trains a new model on (X_train, y_train) and predicts X_new.

    X_train, X_new: numpy arrays of genotypes coded 0/1/2 (individuals x markers).
    y_train: numpy array of phenotypes.
    Returns: numpy array of predictions for X_new.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()

    # --- Marker quality control: keep markers with MAF in (0.05, 0.95) ---
    p = X_train.mean(axis=0) / 2.0
    keep = (p > 0.05) & (p < 1.0 - 0.05)
    if keep.sum() < 10:  # fallback if too few markers pass
        keep = np.ones(X_train.shape[1], dtype=bool)
    Xtr = X_train[:, keep]
    Xte = X_new[:, keep]

    # --- Standardize markers using training statistics ---
    mu = Xtr.mean(axis=0)
    sd = Xtr.std(axis=0)
    sd[sd == 0] = 1.0
    Ztr = (Xtr - mu) / sd
    Zte = (Xte - mu) / sd

    m = Ztr.shape[1]
    # --- Genomic relationship matrices ---
    Gtr = Ztr @ Ztr.T / m          # train x train
    Gte = Zte @ Ztr.T / m          # new x train

    # --- Solve GBLUP mixed model equations ---
    # (G + lambda I) alpha = y - mean(y) ; lambda = var_e / var_g
    lam = 0.2
    ym = y_train.mean()
    A = Gtr + lam * np.eye(Gtr.shape[0])
    c = cho_factor(A, lower=True)
    alpha = cho_solve(c, y_train - ym)

    return Gte @ alpha + ym
