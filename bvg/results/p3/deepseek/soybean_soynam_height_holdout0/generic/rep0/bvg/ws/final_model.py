import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction via ridge regression on standardized SNP markers.

    Equivalent to GBLUP: ridge on centered/scaled markers. The penalty was
    selected by cross-validation grouped by biparental family, matching the
    intended use case of predicting lines from new (unseen) crosses.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64).ravel()

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train)
    Xte = scaler.transform(X_new)

    model = Ridge(alpha=1000.0)
    model.fit(Xtr, y_train)
    return model.predict(Xte)
