import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def fit_predict(X_train, y_train, X_new):
    """
    Train a ridge regression model on the training data and make predictions for new genotypes.

    Parameters:
    X_train (numpy array): Training genotypes, shape (n_samples, n_features)
    y_train (numpy array): Training phenotypes, shape (n_samples,)
    X_new (numpy array): New genotypes to predict, shape (n_samples, n_features)

    Returns:
    numpy array: Predicted phenotypes for the new genotypes
    """
    # Create and fit the model
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    model.fit(X_train, y_train)

    # Make predictions
    y_pred = model.predict(X_new)

    return y_pred
