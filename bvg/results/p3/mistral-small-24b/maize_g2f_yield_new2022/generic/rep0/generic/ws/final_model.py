import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotype data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Train a Ridge Regression model with the best alpha
    model = Ridge(alpha=100.0)
    model.fit(X_train_scaled, y_train)

    # Make predictions on the new data
    return model.predict(X_new_scaled)
