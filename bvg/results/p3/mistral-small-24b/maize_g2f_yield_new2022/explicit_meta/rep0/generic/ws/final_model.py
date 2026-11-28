
import numpy as np
from sklearn.linear_model import BayesianRidge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotypes
    scaler = StandardScaler(with_mean=False)
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Initialize and fit the model with optimized hyperparameters
    model = BayesianRidge(tol=1e-4, alpha_1=1e-5, alpha_2=1e-5, lambda_1=1e-5, lambda_2=1e-5)
    model.fit(X_train_scaled, y_train)

    # Predict
    return model.predict(X_new_scaled)
