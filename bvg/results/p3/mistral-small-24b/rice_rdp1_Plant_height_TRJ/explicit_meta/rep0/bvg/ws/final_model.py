
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize the training and new data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Initialize and fit the Linear Regression model
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    # Predict on the new data
    predictions = model.predict(X_new_scaled)
    return predictions
