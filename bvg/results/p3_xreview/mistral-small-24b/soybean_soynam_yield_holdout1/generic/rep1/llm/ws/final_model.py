
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_new):
    \"\"\"Train a Ridge Regression model on X_train and y_train, and predict on X_new.

    Parameters:
    X_train (numpy.ndarray): Training genotypes (n_samples, n_markers)
    y_train (numpy.ndarray): Training phenotypes (n_samples,)
    X_new (numpy.ndarray): New genotypes to predict (n_samples, n_markers)

    Returns:
    numpy.ndarray: Predicted phenotypes for X_new
    \"\"\"\
    model = make_pipeline(StandardScaler(), Ridge(alpha=100.0))
    model.fit(X_train, y_train)
    return model.predict(X_new)
