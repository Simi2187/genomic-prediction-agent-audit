import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    # Standardize the training data
    mean = np.nanmean(X_train, axis=0)
    std = np.nanstd(X_train, axis=0)
    X_train_std = (X_train - mean) / std

    # Remove columns with NaN values
    mask = ~np.isnan(X_train_std).any(axis=0)
    X_train_std = X_train_std[:, mask]

    # Train the ridge regression model
    model = Ridge(alpha=1.0)
    model.fit(X_train_std, y_train)

    # Standardize the new data
    X_new_std = (X_new - mean) / std

    # Remove the same columns as in the training data
    X_new_std = X_new_std[:, mask]

    # Predict on the new data
    return model.predict(X_new_std)
