
import numpy as np
from sklearn.linear_model import Ridge


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction for rice Seed length (mm), intended for predicting
    accessions from genetic groups not represented in the training data.

    Uses ridge regression (RR-BLUP / GBLUP-equivalent) on the raw 0/1/2-coded
    markers without per-marker standardization. This additive, heavily-regularized
    linear model is robust and transfers better to novel genetic backgrounds than
    standardized features or tree ensembles. Trained fresh on the provided data
    on every call.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    ym = y_train.mean()
    model = Ridge(alpha=1000.0)
    model.fit(X_train, y_train - ym)
    return model.predict(X_new) + ym
