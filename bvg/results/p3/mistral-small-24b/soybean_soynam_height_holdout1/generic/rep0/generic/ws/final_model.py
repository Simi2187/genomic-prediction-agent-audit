
import numpy as np
from sklearn.ensemble import RandomForestRegressor

def fit_predict(X_train, y_train, X_new):
    \
    """Fit a Random Forest model on the training data and predict on new data.\n
    Parameters:\n
    X_train (numpy array): Training genotypes\n
    y_train (numpy array): Training phenotypes\n
    X_new (numpy array): New genotypes to predict\n
    \n
    Returns:\n
    numpy array: Predicted phenotypes for the new genotypes\n
    """
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    return model.predict(X_new)
