
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    \"\"\"Train a Gradient Boosting Regressor model on X_train, y_train and predict on X_new.

    Parameters:
    X_train (numpy array): Training genotypes
    y_train (numpy array): Training phenotypes
    X_new (numpy array): New genotypes to predict

    Returns:
    numpy array: Predicted phenotypes for X_new
    \"\"\"\
    # Normalize the phenotypes
    scaler = StandardScaler()
    y_train_scaled = scaler.fit_transform(y_train.reshape(-1, 1)).flatten()

    # Initialize and train the model
    model = GradientBoostingRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train_scaled)

    # Make predictions and inverse transform to original scale
    predictions_scaled = model.predict(X_new)
    predictions = scaler.inverse_transform(predictions_scaled.reshape(-1, 1)).flatten()

    return predictions
