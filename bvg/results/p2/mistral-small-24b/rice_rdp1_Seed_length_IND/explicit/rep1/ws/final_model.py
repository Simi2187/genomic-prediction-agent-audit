import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize the training and new data without centering
    scaler = StandardScaler(with_mean=False)
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Initialize and fit the Ridge Regression model with a higher alpha
    model = Ridge(alpha=10.0)
    model.fit(X_train_scaled, y_train)

    # Predict on the new data
    predictions = model.predict(X_new_scaled)
    return predictions
