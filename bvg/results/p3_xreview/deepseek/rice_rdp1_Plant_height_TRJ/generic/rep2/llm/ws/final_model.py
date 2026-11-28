
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """Genomic prediction of plant height via ridge regression on centered SNP dosages.
    Strong regularization (alpha=30000) is used so the model generalizes to new
    subpopulations rather than overfitting within-population structure."""
    X_train = np.asarray(X_train, dtype=np.float64)
    X_new = np.asarray(X_new, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.float64)
    mu = X_train.mean(axis=0)
    model = Ridge(alpha=30000.0)
    model.fit(X_train - mu, y_train)
    return model.predict(X_new - mu)
