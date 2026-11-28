import numpy as np
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize the data
    scaler = StandardScaler(with_mean=True)
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Initialize and fit Bayesian Ridge Regression model
    model = BayesianRidge()
    model.fit(X_train_scaled, y_train)

    # Make predictions
    return model.predict(X_new_scaled)
