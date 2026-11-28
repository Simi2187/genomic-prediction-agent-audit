import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotype data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Train a Ridge Regression model
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train_scaled, y_train)

    # Make predictions on the new data
    return ridge.predict(X_new_scaled)
