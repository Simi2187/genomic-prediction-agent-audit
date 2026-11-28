
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Define and train the Ridge Regression model
    model = Ridge(alpha=10.0)
    model.fit(X_train_scaled, y_train)

    # Predict on new data
    predictions = model.predict(X_new_scaled)

    return predictions
