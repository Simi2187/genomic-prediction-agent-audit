
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    # Standardize the training data
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    X_train_scaled = (X_train - mean) / std
    X_new_scaled = (X_new - mean) / std

    # Train the Ridge Regression model
    model = Ridge(alpha=1.0)
    model.fit(X_train_scaled, y_train)

    # Make predictions
    predictions = model.predict(X_new_scaled)
    return predictions
