
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

def fit_predict(X_train, y_train, X_new):
    \"\"\"Train a Ridge Regression model and make predictions on new data.

    Parameters:
    X_train (numpy array): Training genotype data
    y_train (numpy array): Training phenotype data
    X_new (numpy array): New genotype data to predict

    Returns:
    numpy array: Predicted phenotypes for the new data
    \"\"\"    # Scale genotypes
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_new_scaled = scaler.transform(X_new)

    # Train Ridge Regression model
    model = Ridge(alpha=1.0)
    model.fit(X_train_scaled, y_train)

    # Make predictions
    return model.predict(X_new_scaled)
