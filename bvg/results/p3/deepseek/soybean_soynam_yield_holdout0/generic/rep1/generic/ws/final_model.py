import numpy as np
from sklearn.linear_model import Ridge


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction of soybean yield using ridge regression on SNP markers.

    Trained on all provided individuals. Ridge with a strong L2 penalty is
    well suited to this high-dimensional (p >> n) marker setting and gives
    robust predictions for new plant material from new biparental families.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()

    model = Ridge(alpha=200.0)
    model.fit(X_train, y_train)
    return model.predict(X_new)
