import numpy as np
from sklearn.linear_model import Ridge


def fit_predict(X_train, y_train, X_new):
    """Ridge regression genomic prediction on standardized SNP dosages.

    Designed for cross-population / cross-group generalization: markers are
    standardized with training statistics and a strong ridge penalty shrinks
    marker effects so that predictions rely on broadly shared additive signal
    rather than group-specific structure.

    X_train/X_new: (n, m) arrays of SNP dosages coded 0/1/2.
    y_train: (n,) phenotype vector.
    Returns predicted phenotype values for X_new.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()

    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd == 0] = 1.0
    Xtr = (X_train - mu) / sd
    Xte = (X_new - mu) / sd

    # Strong, a-priori fixed ridge penalty favoring transferable additive signal.
    alpha = 5000.0
    model = Ridge(alpha=alpha)
    model.fit(Xtr, y_train)
    return model.predict(Xte)
