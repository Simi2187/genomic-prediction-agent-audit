
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    \"\"\"Train a Ridge Regression model on X_train, y_train and predict on X_new.

    Parameters:
    X_train (numpy array): Training genotypes
    y_train (numpy array): Training phenotypes
    X_new (numpy array): New genotypes to predict

    Returns:
    numpy array: Predicted phenotypes for X_new
    \"\"\"\
    # Initialize and train the model with a more appropriate alpha value
    model = Ridge(alpha=0.1)
    model.fit(X_train, y_train)

    # Make predictions
    predictions = model.predict(X_new)

    return predictions
