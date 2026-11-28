
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Initialize the scaler and model
    scaler = StandardScaler()
    model = Ridge(alpha=1.0)

    # Fit the scaler and model on the training data
    X_train_scaled = scaler.fit_transform(X_train)
    model.fit(X_train_scaled, y_train)

    # Scale the new data and make predictions
    X_new_scaled = scaler.transform(X_new)
    predictions = model.predict(X_new_scaled)

    return predictions
