import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor

def fit_predict(X_train, y_train, X_new):
    """
    Trains a Random Forest Regressor on the training data and predicts
    the yield for new hybrids.

    Args:
        X_train (numpy array): Genotype data for training.
        y_train (numpy array): Yield data for training.
        X_new (numpy array): Genotype data for new hybrids.

    Returns:
        numpy array: Predicted yield values for the new hybrids.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_new_scaled)
    return y_pred

if __name__ == '__main__':
    # Example usage (replace with your actual data)
    # This part is just for demonstration purposes and will not run
    # when the file is imported as a module.
    print("This is a demo.  To use, import this module and call fit_predict.")
    # You would replace the following lines with your actual data loading
    # and prediction calls.
    # X_train = np.random.rand(100, 5)
    # y_train = np.random.rand(100)
    # X_new = np.random.rand(10, 5)
    # predictions = fit_predict(X_train, y_train, X_new)
    # print(predictions)
