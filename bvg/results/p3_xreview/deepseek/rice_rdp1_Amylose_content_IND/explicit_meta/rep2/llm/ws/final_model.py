import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction via ridge regression on standardized SNP markers.

    An ensemble over several strong regularization strengths is used because
    heavy shrinkage maximizes cross-population ranking accuracy.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)

    sc = StandardScaler()
    Xtr = sc.fit_transform(X_train)
    Xte = sc.transform(X_new)

    preds = []
    for alpha in (50000.0, 100000.0, 200000.0):
        m = Ridge(alpha=alpha)
        m.fit(Xtr, y_train)
        preds.append(m.predict(Xte))
    return np.mean(preds, axis=0)
