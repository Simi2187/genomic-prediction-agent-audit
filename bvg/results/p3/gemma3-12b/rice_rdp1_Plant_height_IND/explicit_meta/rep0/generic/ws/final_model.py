import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge regression model and makes predictions.

    Args:
        X_train (numpy array): Genotype data for training.
        y_train (numpy array): Phenotype data for training.
        X_new (numpy array): Genotype data for prediction.

    Returns:
        numpy array: Predictions for X_new.
    """
    print("Warning: Data issues may be present. Previous attempts failed.")

    model = Ridge(alpha=0.1)  # Reduced alpha and removed StandardScaler
    model.fit(X_train, y_train)
    predictions = model.predict(X_new)
    return predictions
