
import numpy as np
from sklearn.linear_model import Ridge


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction for rice Seed length (mm).

    Strongly-regularized Ridge regression (RR-BLUP / GBLUP-equivalent).
    Heavy L2 regularization is used because the intended application is
    predicting accessions from a subpopulation not represented in the
    training data: weak regularization overfits population-specific
    allele-frequency patterns and generalizes poorly across
    subpopulations. This model is trained fresh on the provided data.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    ym = y_train.mean()
    model = Ridge(alpha=5000.0)
    model.fit(X_train, y_train - ym)
    return model.predict(X_new) + ym
