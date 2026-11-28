import numpy as np
from sklearn.linear_model import Ridge


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction via ridge regression on SNP markers.

    Appropriate for predicting new plant material (including new biparental
    families), since it relies only on marker genotypes and does not use any
    family identity or family means.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    model = Ridge(alpha=200.0)
    model.fit(X_train, y_train)
    return model.predict(X_new)
