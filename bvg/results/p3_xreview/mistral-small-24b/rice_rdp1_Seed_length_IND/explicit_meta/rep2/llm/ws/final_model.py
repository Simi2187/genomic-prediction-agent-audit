
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    # Handle missing values by imputing with mean
    X_train_mean = np.nanmean(X_train, axis=0)
    X_train_std = np.nanstd(X_train, axis=0)
    # Avoid division by zero by adding a small epsilon
    epsilon = 1e-8
    X_train_std[X_train_std == 0] = epsilon

    X_train = (X_train - X_train_mean) / X_train_std
    X_train = np.nan_to_num(X_train, nan=0.0)

    # Standardize new data using training set statistics
    X_new = (X_new - X_train_mean) / X_train_std
    X_new = np.nan_to_num(X_new, nan=0.0)

    # Fit the model
    model = Ridge(alpha=1.0)
    model.fit(X_train, y_train)
    return model.predict(X_new)
