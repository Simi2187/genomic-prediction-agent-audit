import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """
    Fits a Ridge regression model to the training data and predicts
    height for the new data.

    Args:
        X_train (numpy array): Genotype data for the training set.
        y_train (numpy array): Height values for the training set.
        X_new (numpy array): Genotype data for the new samples.

    Returns:
        numpy array: Predicted height values for the new samples.
    """
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_new = scaler.transform(X_new)

    model = Ridge(alpha=0.00001)  # Very low regularization
    model.fit(X_train, y_train)

    y_pred = model.predict(X_new)
    return y_pred
