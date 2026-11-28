import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_new):
    """Fit a ridge regression model with a fixed alpha parameter
    and predict new samples.

    Parameters:
    X_train : numpy array of shape (n_samples, n_features)
        Training data
    y_train : numpy array of shape (n_samples,)
        Target values
    X_new : numpy array of shape (n_samples, n_features)
        Data to predict

    Returns:
    numpy array of shape (n_samples,)
        Predicted values
    """
    # Create and fit the model with a fixed alpha value
    model = make_pipeline(StandardScaler(),
                         Ridge(alpha=1.0))  # Fixed alpha value
    model.fit(X_train, y_train)

    # Make predictions
    return model.predict(X_new)
