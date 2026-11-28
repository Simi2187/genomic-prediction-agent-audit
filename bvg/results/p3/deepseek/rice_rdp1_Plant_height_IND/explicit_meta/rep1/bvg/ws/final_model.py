
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction for a novel genetic group.

    Standardized-ridge regression on SNP genotypes (0/1/2). Ridge with strong
    L2 regularization is robust when the test group is genetically distinct:
    it shrinks marker effects and avoids overfitting to population structure.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train)
    Xnw = scaler.transform(X_new)

    model = Ridge(alpha=10000.0)
    model.fit(Xtr, y_train)
    return model.predict(Xnw)
