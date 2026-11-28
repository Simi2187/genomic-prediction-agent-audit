
import numpy as np
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotypes
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Train a Bayesian Ridge Regression model
    bayesian_ridge_model = BayesianRidge()
    bayesian_ridge_model.fit(X_train_scaled, y_train)

    # Make predictions on new data
    predictions = bayesian_ridge_model.predict(X_new_scaled)

    return predictions
