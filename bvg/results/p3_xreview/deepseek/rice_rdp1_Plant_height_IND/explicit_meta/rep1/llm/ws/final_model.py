
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction of plant height for a novel rice genetic group.

    Strongly regularized ridge regression (alpha=10000) on standardized SNP
    dosages. Heavy L2 shrinkage limits overfitting to population structure so the
    model can transfer, albeit weakly, to a subpopulation not seen in training.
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
