import numpy as np
from sklearn.linear_model import Ridge


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction of hybrid yield.

    Trains a ridge regression (equivalent to GBLUP) on standardized SNP
    markers using only the provided training data, and returns predictions
    for X_new (genotypes coded 0/1/2, same marker order as X_train).
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()
    X_new = np.asarray(X_new, dtype=np.float64)

    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd == 0] = 1.0
    Xtr = (X_train - mu) / sd
    Xte = (X_new - mu) / sd

    model = Ridge(alpha=200.0)
    model.fit(Xtr, y_train)
    return model.predict(Xte)
