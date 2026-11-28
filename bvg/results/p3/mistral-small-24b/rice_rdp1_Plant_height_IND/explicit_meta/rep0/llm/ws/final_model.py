
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_new):
    """
    Train a Ridge Regression model and make predictions on new data.

    Parameters:
    X_train (numpy.ndarray): Training genotype data (n_samples, n_features)
    y_train (numpy.ndarray): Training phenotype values (n_samples,)
    X_new (numpy.ndarray): New genotype data to predict (n_samples, n_features)

    Returns:
    numpy.ndarray: Predicted phenotype values for the new data
    """
    # Create and fit the model pipeline
    model = make_pipeline(
        StandardScaler(),
        Ridge(alpha=1.0)
    )
    model.fit(X_train, y_train)
    return model.predict(X_new)
