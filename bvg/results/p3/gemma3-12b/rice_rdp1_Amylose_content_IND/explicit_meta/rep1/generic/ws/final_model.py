import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

def fit_predict(X_train, y_train, X_new):
    """
    Trains a linear regression model on X_train and y_train and predicts
    on X_new.

    Args:
        X_train (numpy array): Training data (genotypes).
        y_train (numpy array): Training data (Amylose content).
        X_new (numpy array): New data (genotypes) to predict on.

    Returns:
        numpy array: Predictions for X_new.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_new)
    return y_pred

# Example usage (for demonstration - not executed when the function is called)
if __name__ == '__main__':
    # Create dummy data for testing
    np.random.seed(42)
    X_train = np.random.rand(100, 10)
    y_train = np.random.rand(100)
    X_new = np.random.rand(50, 10)

    predictions = fit_predict(X_train, y_train, X_new)
    print("Example Predictions:", predictions)
