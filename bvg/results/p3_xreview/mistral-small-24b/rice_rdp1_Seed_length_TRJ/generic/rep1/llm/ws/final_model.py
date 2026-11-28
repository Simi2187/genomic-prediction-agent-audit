
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    # Standardize the genotype data
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    X_train = (X_train - mean) / std
    X_new = (X_new - mean) / std

    # Fit ridge regression model
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)

    # Make predictions on new data
    return model.predict(X_new)
