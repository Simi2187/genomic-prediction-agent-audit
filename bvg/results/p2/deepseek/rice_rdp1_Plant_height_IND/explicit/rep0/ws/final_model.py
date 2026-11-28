import numpy as np
from sklearn.linear_model import Ridge


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction via ridge regression (RR-BLUP) on standardized SNP markers.

    Markers are standardized using training-set statistics, then a ridge
    regression with a strong L2 penalty (appropriate for p >> n and for
    generalizing across genetic groups) is fit and used to predict X_new.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    mu = X_train.mean(axis=0)
    sd = X_train.std(axis=0)
    sd[sd == 0] = 1.0

    Xtr = (X_train - mu) / sd
    Xte = (X_new - mu) / sd

    model = Ridge(alpha=1000.0)
    model.fit(Xtr, y_train)
    return model.predict(Xte)
