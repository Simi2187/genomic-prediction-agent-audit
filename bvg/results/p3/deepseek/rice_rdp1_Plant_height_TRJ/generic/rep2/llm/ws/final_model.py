
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """Genomic prediction via ridge regression on SNP dosages.
    Markers are centered using training means. Alpha chosen by
    leave-one-subpopulation-out evaluation (within-group metric) to
    balance cross-population transfer without over-shrinkage."""
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    mu = X_train.mean(axis=0)
    model = Ridge(alpha=20000.0)
    model.fit(X_train - mu, y_train)
    return model.predict(X_new - mu)
