import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize the training data with protection against zero-variance markers
    scaler = StandardScaler(with_mean=True, with_std=True)
    X_train_scaled = scaler.fit_transform(X_train)

    # Train the Ridge Regression model with the original alpha parameter used in evaluation
    model = Ridge(alpha=1.0)  # Consistent with evaluation
    model.fit(X_train_scaled, y_train)

    # Standardize the new data using the same scaler
    X_new_scaled = scaler.transform(X_new)

    # Make predictions
    predictions = model.predict(X_new_scaled)
    return predictions
