
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Train a Ridge Regression model with optimal alpha
    ridge = Ridge(alpha=10.0)
    ridge.fit(X_train_scaled, y_train)

    # Make predictions on the new data
    y_pred = ridge.predict(X_new_scaled)
    return y_pred
