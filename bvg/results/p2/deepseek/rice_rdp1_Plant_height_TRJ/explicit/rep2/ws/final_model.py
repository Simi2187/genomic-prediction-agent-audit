
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """Genomic prediction for plant height.

    Standardizes SNP markers, then fits a ridge regression. Ridge with a
    relatively strong penalty is used because the marker matrix is very wide
    (14,782 markers) and the effective signal is polygenic and weak; strong
    shrinkage gives the most stable predictions when transferring to a new
    genetic group.
    """
    X_train = np.asarray(X_train, dtype=float)
    X_new = np.asarray(X_new, dtype=float)
    y_train = np.asarray(y_train, dtype=float)

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train)
    Xte = scaler.transform(X_new)

    model = Ridge(alpha=1000.0)
    model.fit(Xtr, y_train)
    return model.predict(Xte)
