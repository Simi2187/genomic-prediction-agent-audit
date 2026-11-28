
import numpy as np
from sklearn.linear_model import Ridge


def fit_predict(X_train, y_train, X_new):
    """Genomic prediction for rice Seed length (mm).

    Ridge regression (RR-BLUP-style) on the marker matrix. Ridge was chosen
    over ensembles / gradient boosting because, under leave-one-subpopulation-out
    cross-validation (the intended use: predicting a new, unseen subpopulation),
    the additive ridge model transfers best, whereas tree-based models overfit to
    the training subpopulations and degrade on unseen groups.
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)

    ym = y_train.mean()
    model = Ridge(alpha=1000.0)
    model.fit(X_train, y_train - ym)
    return model.predict(X_new) + ym
