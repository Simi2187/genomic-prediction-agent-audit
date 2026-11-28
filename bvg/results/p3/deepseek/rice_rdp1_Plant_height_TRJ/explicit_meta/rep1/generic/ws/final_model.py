import numpy as np
from sklearn.linear_model import Ridge


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction of plant height.

    Ridge regression on standardized SNP markers. Markers are standardized using
    training-set statistics and the phenotype is mean-centered. Regularization
    (alpha=1000) controls model complexity so predictions generalize well to new
    individuals.
    """
    X_train = np.asarray(X_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)
    y_train = np.asarray(y_train, dtype=float)

    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd == 0] = 1.0
    Xtr = (X_train - mu) / sd
    Xn = (X_new - mu) / sd

    ym = y_train.mean()
    model = Ridge(alpha=1000.0)
    model.fit(Xtr, y_train - ym)
    return model.predict(Xn) + ym
