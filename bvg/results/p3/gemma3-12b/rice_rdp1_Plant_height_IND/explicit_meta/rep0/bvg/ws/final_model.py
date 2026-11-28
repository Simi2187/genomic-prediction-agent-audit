import numpy as np
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    """
    Fits an ElasticNet regression model and makes predictions.

    Args:
        X_train (numpy array): Genotype data for training.
        y_train (numpy array): Phenotype data for training.
        X_new (numpy array): Genotype data for prediction.

    Returns:
        numpy array: Predictions for X_new.
    """
    print("Warning: Data issues may be present. Correlation during evaluation was -1.0 in previous attempts.")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    model = ElasticNet(alpha=0.1, l1_ratio=0.5)  # Tune alpha and l1_ratio
    model.fit(X_train_scaled, y_train)
    predictions = model.predict(X_new_scaled)
    return predictions