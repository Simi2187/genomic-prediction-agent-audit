
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    # Scale the training data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Train a Ridge Regression model
    ridge = Ridge(alpha=10.0)
    ridge.fit(X_train_scaled, y_train)

    # Scale the new data
    X_new_scaled = scaler.transform(X_new)

    # Make predictions
    y_pred = ridge.predict(X_new_scaled)

    return y_pred
