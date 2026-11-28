
import numpy as np
from sklearn.linear_model import RidgeCV

def fit_predict(X_train, y_train, X_new):
    """Ridge regression genomic prediction model.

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

    model = RidgeCV(alphas=np.logspace(0, 7, 40))
    model.fit(Xtr, y_train)
    return model.predict(Xte)
