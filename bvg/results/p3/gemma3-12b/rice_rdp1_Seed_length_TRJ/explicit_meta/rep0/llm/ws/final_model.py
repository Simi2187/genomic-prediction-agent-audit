import numpy as np
from sklearn.linear_model import Lasso
from sklearn.preprocessing import StandardScaler
import pandas as pd

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Lasso regression model to the training data and predicts on the new data.

    Args:
        X_train (numpy.ndarray): Training data (genotypes).
        y_train (numpy.ndarray): Training data (phenotypes).
        X_new (numpy.ndarray): New data (genotypes) to predict on.

    Returns:
        numpy.ndarray: Predicted phenotypes for the new data.
    """
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_new = scaler.transform(X_new)

    model = Lasso(alpha=0.01, random_state=42)  # Adjust alpha as needed
    model.fit(X_train, y_train)
    predictions = model.predict(X_new)
    return predictions
