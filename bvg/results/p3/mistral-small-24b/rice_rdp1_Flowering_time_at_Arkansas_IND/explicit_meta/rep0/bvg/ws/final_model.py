
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Standardize the phenotypes
    scaler = StandardScaler()
    y_train_scaled = scaler.fit_transform(y_train.reshape(-1, 1))

    # Train a Random Forest Regressor model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train_scaled.ravel())

    # Predict on the new data
    y_pred_scaled = model.predict(X_new)

    # Inverse transform the predictions
    y_pred = scaler.inverse_transform(y_pred_scaled.reshape(-1, 1))

    return y_pred
