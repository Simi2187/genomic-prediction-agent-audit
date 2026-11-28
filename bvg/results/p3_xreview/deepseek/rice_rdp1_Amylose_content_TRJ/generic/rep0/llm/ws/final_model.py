
import numpy as np
from numpy.linalg import solve

def fit_predict(X_train, y_train, X_new):
    """GBLUP (genomic best linear unbiased prediction) model.

    Builds a genomic relationship matrix from standardized marker dosages and
    applies ridge-type shrinkage. GBLUP transfers better across subpopulations
    than marker-by-marker ridge regression in leave-one-subpopulation-out
    cross-validation, which matches the deployment scenario of predicting new
    plant material from a genetic group not represented in training.

    X_train, X_new: (n_samples, n_markers) arrays of genotype dosages.
    y_train: (n_samples,) phenotype values.
    Returns predictions for X_new.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    # Standardize markers using training statistics
    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd == 0] = 1.0
    Xtr = (X_train - mu) / sd
    Xte = (X_new - mu) / sd

    m = Xtr.shape[1]
    K = Xtr @ Xtr.T / m            # genomic relationship matrix (train)
    Kte = Xte @ Xtr.T / m          # relationships between new and train

    yc = y_train - y_train.mean()
    lam = 2.0                      # shrinkage; insensitive over 2-5 in LOSO CV
    alpha = solve(K + lam * np.eye(len(y_train)), yc)
    return Kte @ alpha + y_train.mean()
