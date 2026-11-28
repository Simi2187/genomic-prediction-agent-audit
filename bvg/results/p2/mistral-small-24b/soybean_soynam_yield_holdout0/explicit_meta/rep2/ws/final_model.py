
import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    # Standardize the training data
    X_mean = X_train.mean(axis=0)
    X_std = X_train.std(axis=0)
    X_train_std = (X_train - X_mean) / X_std

    # Remove markers with zero variance
    valid_markers = X_std > 0
    X_train_std = X_train_std[:, valid_markers]

    # Standardize the new data using the same mean and std
    X_new_std = (X_new - X_mean) / X_std
    X_new_std = X_new_std[:, valid_markers]

    # Fit the model with increased alpha
    model = Ridge(alpha=10.0)
    model.fit(X_train_std, y_train)

    # Predict
    return model.predict(X_new_std)
