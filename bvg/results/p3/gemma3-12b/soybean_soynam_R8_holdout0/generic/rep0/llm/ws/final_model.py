
import numpy as np
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """
    Fits an Elastic Net model to the training data and predicts on the new data.

    Args:
        X_train (numpy array): Training data (genotypes).
        y_train (numpy array): Training data (R8 values).
        X_new (numpy array): New data (genotypes) to predict on.

    Returns:
        numpy array: Predictions for the new data.
    """
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_new = scaler.transform(X_new)
    model = ElasticNet(alpha=0.01, l1_ratio=0.9, max_iter=1000)
    model.fit(X_train, y_train)
    return model.predict(X_new)
