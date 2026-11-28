
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize the training and new data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Train the HistGradientBoostingRegressor model
    model = HistGradientBoostingRegressor(max_iter=100, random_state=42)
    model.fit(X_train_scaled, y_train)

    # Predict the new data
    predictions = model.predict(X_new_scaled)
    return predictions
