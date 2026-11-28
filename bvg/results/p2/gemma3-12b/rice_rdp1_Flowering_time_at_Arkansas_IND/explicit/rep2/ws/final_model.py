
import numpy as np
from sklearn.linear_model import LinearRegression

def fit_predict(X_train, y_train, X_new):
    """
    Trains a linear regression model on the training data and makes predictions for the new data.

    Args:
        X_train (numpy array): Training data genotypes.
        y_train (numpy array): Training data phenotypes.
        X_new (numpy array): New data genotypes.

    Returns:
        numpy array: Predictions for the new data.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_new)
    return y_pred

if __name__ == '__main__':
    # Example usage (replace with actual data)
    X_train = np.random.rand(100, 10)
    y_train = np.random.rand(100)
    X_new = np.random.rand(50, 10)
    predictions = fit_predict(X_train, y_train, X_new)
    print(predictions)
