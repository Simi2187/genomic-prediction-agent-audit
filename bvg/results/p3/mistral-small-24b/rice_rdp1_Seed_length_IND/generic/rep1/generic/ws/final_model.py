
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    # Convert genotype codes to numeric values (0 -> -1, 1 -> 0, 2 -> 1)
    X_train_numeric = np.where(X_train == 0, -1, X_train)
    X_train_numeric = np.where(X_train_numeric == 2, 1, X_train_numeric)
    X_new_numeric = np.where(X_new == 0, -1, X_new)
    X_new_numeric = np.where(X_new_numeric == 2, 1, X_new_numeric)

    # Standardize the phenotype data
    scaler = StandardScaler()
    y_train_scaled = scaler.fit_transform(y_train.reshape(-1, 1)).flatten()

    # Train a Random Forest Regressor
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train_numeric, y_train_scaled)

    # Make predictions on the new data
    y_pred_scaled = rf.predict(X_new_numeric)

    # Inverse transform the predictions to the original scale
    y_pred = scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()

    return y_pred
