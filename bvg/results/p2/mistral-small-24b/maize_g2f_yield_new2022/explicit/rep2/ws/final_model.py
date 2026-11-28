import numpy as np
from sklearn.linear_model import Ridge

def fit_predict(X_train, y_train, X_new):
    # Load standardization parameters
    X_mean = np.load('X_mean.npy')
    X_std = np.load('X_std.npy')

    # Standardize the new genotypes using the same parameters as the training data
    X_new = (X_new - X_mean) / X_std

    # Impute missing values with column means
    X_new = np.nan_to_num(X_new, nan=np.nanmean(X_new, axis=0))

    # Fit Ridge Regression model
    model = Ridge(alpha=100.0, solver='cholesky')
    model.fit(X_train, y_train)

    # Make predictions
    return model.predict(X_new)
