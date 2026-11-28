
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    \"\"\"Train a Random Forest model on the training data and predict on new data.\n
    Parameters:\n
    X_train (numpy array): Training genotype data\n
    y_train (numpy array): Training phenotype data (R8 values)\n
    X_new (numpy array): New genotype data to predict\n
    \n
    Returns:\n
    numpy array: Predicted R8 values for the new data\n
    \"\"\""
    # Standardize the genotype data
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Initialize and train Random Forest model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train_scaled, y_train)

    # Make predictions on new data
    return model.predict(X_new_scaled)
