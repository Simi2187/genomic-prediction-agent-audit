
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotype data
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    X_train = (X_train - mean) / std
    X_new = (X_new - mean) / std

    # Fit Gradient Boosting Regressor model
    model = GradientBoostingRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Make predictions on new data
    return model.predict(X_new)
